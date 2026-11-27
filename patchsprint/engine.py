"""Greedy speculative decoding for code edits on Hugging Face Transformers.

Tokens are committed by the target model's greedy rule only. A proposer supplies
candidate tokens; one forward pass verifies all of them, the matching prefix is
kept, and the KV-cache entries of rejected candidates are dropped.

State between steps (lengths in tokens):
    cache     keys/values of every committed token except the last one
    pending   committed tokens not yet fed to the model: the whole prompt on the
              first step, afterwards exactly the last committed token
    draft     uncommitted candidates, fed after `pending` for verification
Invariant after every non-final step:
    cache length == len(prompt) + len(output) - 1
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from proposers import PROPOSERS

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
FENCE = "```"
SYSTEM_PROMPT = (
    "You are a code editing assistant. Apply the requested change to the given Python file "
    "and reply with the complete updated file in a single Python code block. Keep everything "
    "that the change does not affect exactly as it is."
)


@dataclass
class Step:
    """One forward pass of the target model."""

    new_tokens: list[int]  # tokens committed by this pass
    drafted: int           # candidates verified
    accepted: int          # candidates committed; they are the first `accepted` new tokens
    elapsed: float         # seconds since decoding started, measured after this pass
    cache_len: int         # KV-cache length after dropping rejected candidates
    stopped: bool          # the last new token ended the output


def decode_steps(
    model,
    prompt_ids: list[int],
    proposer,
    *,
    k: int,
    max_new_tokens: int,
    is_stop: Callable[[int], bool],
) -> Iterator[Step]:
    """Greedy decoding with draft verification. Yields one Step per forward pass.

    `is_stop` is called once per committed token, in order, and returns True when
    that token ends the output. With k == 0 this is ordinary greedy decoding.
    """
    cache = DynamicCache(config=model.config)
    pending, out = list(prompt_ids), []
    start = time.perf_counter()
    while len(out) < max_new_tokens:
        # A pass commits accepted + 1 tokens, so the draft must leave room for one.
        room = min(k, max_new_tokens - len(out) - 1)
        draft = list(proposer.propose(out, room))[:room] if room > 0 else []

        ids = torch.tensor([pending + draft], device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids, cache=cache, use_cache=True).logits
            # pred[j] is the target's greedy token after pending + draft[:j].
            pred = logits[0, len(pending) - 1 :].argmax(dim=-1).tolist()

        accepted = 0
        while accepted < len(draft) and draft[accepted] == pred[accepted]:
            accepted += 1
        # pred[:accepted] equals the accepted candidates; pred[accepted] is the
        # target's own token (a correction, or a bonus if the whole draft matched).
        new = pred[: accepted + 1]
        if accepted < len(draft):
            cache.crop(accepted - len(draft))  # negative: number of entries to remove

        stopped = False
        for j, token in enumerate(new):
            if is_stop(token):
                new, stopped = new[: j + 1], True
                break
        out.extend(new)
        pending = [new[-1]]
        proposer.update(out, accepted, len(draft))
        yield Step(
            new_tokens=new,
            drafted=len(draft),
            accepted=min(accepted, len(new)),
            elapsed=time.perf_counter() - start,
            cache_len=cache.get_seq_length(),
            stopped=stopped,
        )
        if stopped:
            return


@dataclass
class EditResult:
    code: str                       # edited file (text before the closing fence)
    tokens: list[int]               # committed output tokens, including the stop token
    steps: list[Step] = field(repr=False)
    prompt_tokens: int
    method: str
    k: int

    @property
    def complete(self) -> bool:
        """False when the output hit the length limit; such a result must not be applied."""
        return bool(self.steps) and self.steps[-1].stopped

    @property
    def seconds(self) -> float:
        return self.steps[-1].elapsed if self.steps else 0.0

    @property
    def prefill_seconds(self) -> float:
        return self.steps[0].elapsed if self.steps else 0.0

    @property
    def forward_passes(self) -> int:
        return len(self.steps)

    @property
    def drafted(self) -> int:
        return sum(s.drafted for s in self.steps)

    @property
    def accepted(self) -> int:
        return sum(s.accepted for s in self.steps)

    @property
    def tokens_per_second(self) -> float:
        return len(self.tokens) / self.seconds if self.seconds else 0.0

    def copied_mask(self) -> list[bool]:
        """Per output token: True if it came from an accepted candidate."""
        mask: list[bool] = []
        for s in self.steps:
            mask += [i < s.accepted for i in range(len(s.new_tokens))]
        return mask


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Editor:
    """Loads a code model once and serves single-file edit requests."""

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, dtype=None, revision=None):
        self.model_id = model_id
        self.device = device or pick_device()
        self.dtype = dtype or (torch.float32 if self.device == "cpu" else torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=self.dtype)
        self.model.to(self.device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = frozenset(eos if isinstance(eos, list) else [eos])

    # -- prompt and stop rule ------------------------------------------------

    def prompt_ids(self, code: str, instruction: str) -> list[int]:
        """Chat prompt whose assistant turn already opens the code block, so the
        first generated token is the first token of the edited file."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{FENCE}python\n{code.rstrip()}\n{FENCE}\n\n{instruction.strip()}"},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer.encode(text + f"{FENCE}python\n", add_special_tokens=False)

    def source_ids(self, code: str) -> list[int]:
        return self.tokenizer.encode(code.rstrip() + "\n", add_special_tokens=False)

    def stopper(self) -> Callable[[int], bool]:
        """Stop at an end-of-turn token or at the token that completes the closing fence."""
        tail = ""

        def is_stop(token: int) -> bool:
            nonlocal tail
            if token in self.eos_ids:
                return True
            tail = tail[-(len(FENCE) - 1) :] + self.tokenizer.decode([token])
            return FENCE in tail

        return is_stop

    def extract_code(self, tokens: list[int]) -> str:
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return text.split(FENCE)[0].rstrip() + "\n"

    def default_max_new_tokens(self, code: str) -> int:
        return 2 * len(self.source_ids(code)) + 256

    # -- editing -------------------------------------------------------------

    def stream(
        self, code: str, instruction: str, method: str = "hybrid", k: int = 16, max_new_tokens: int | None = None
    ) -> Iterator[EditResult]:
        """Yield the growing EditResult after every forward pass.

        `code` is filled in once decoding ends; call `extract_code(result.tokens)`
        for a partial preview. Time spent by the consumer between steps counts
        toward `elapsed`, so keep per-step work small when timing matters.
        """
        prompt = self.prompt_ids(code, instruction)
        proposer = PROPOSERS[method](self.source_ids(code))
        k = 0 if method == "plain" else k
        result = EditResult(code="", tokens=[], steps=[], prompt_tokens=len(prompt), method=method, k=k)
        for step in decode_steps(
            self.model,
            prompt,
            proposer,
            k=k,
            max_new_tokens=max_new_tokens or self.default_max_new_tokens(code),
            is_stop=self.stopper(),
        ):
            result.steps.append(step)
            result.tokens.extend(step.new_tokens)
            yield result
        result.code = self.extract_code(result.tokens)

    def edit(self, code: str, instruction: str, **kwargs) -> EditResult:
        result = None
        for result in self.stream(code, instruction, **kwargs):
            pass
        return result
