"""Token-equivalence and state tests for engine.decode_steps.

These checks are about decoding and KV-cache state, not model quality, so they
run on a small randomly initialised Qwen2 architecture and need no download.
Float64 keeps batched and one-token forward passes far from argmax ties.
"""

import math
import random
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import decode_steps  # noqa: E402
from proposers import HybridProposer, NgramProposer, NoSpecProposer, PointerProposer  # noqa: E402

VOCAB = 97
PROMPT = [5, 17, 3, 42, 8, 8, 61, 2, 30, 11, 77, 4]
N = 60  # tokens generated in most tests


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = AutoModelForCausalLM.from_config(config)
    # The default init makes greedy output collapse to one token; larger weights
    # give a varied sequence, which makes the equivalence checks meaningful.
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.4)
    return model.double().eval()


def never_stop(token):
    return False


def run(model, proposer, k, max_new_tokens=N, is_stop=never_stop):
    steps = list(decode_steps(model, PROMPT, proposer, k=k, max_new_tokens=max_new_tokens, is_stop=is_stop))
    return [t for s in steps for t in s.new_tokens], steps


@pytest.fixture(scope="module")
def plain(model):
    tokens, steps = run(model, NoSpecProposer(), k=0)
    assert len(tokens) == len(steps) == N
    assert len(set(tokens)) > 10, "test model output is degenerate"
    return tokens


class Draft:
    """Drafts the true continuation, wrong at the positions in `bad`; length may vary."""

    def __init__(self, target, bad=(), lengths=None):
        self.target, self.bad, self.lengths = target, set(bad), lengths

    def propose(self, generated, k):
        i = len(generated)
        if self.lengths is not None:
            k = min(k, self.lengths.randint(0, k))
        return [(t + 1) % VOCAB if i + j in self.bad else t for j, t in enumerate(self.target[i : i + k])]

    def update(self, generated, accepted, drafted):
        pass


def test_plain_matches_transformers_generate(model, plain):
    ids = torch.tensor([PROMPT])
    ref = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=N, pad_token_id=0)
    assert ref[0, len(PROMPT) :].tolist() == plain


@pytest.mark.parametrize("k", [1, 4, 16])
def test_correct_draft_is_fully_accepted(model, plain, k):
    tokens, steps = run(model, Draft(plain), k)
    assert tokens == plain
    assert len(steps) == math.ceil(N / (k + 1))
    assert all(s.accepted == s.drafted for s in steps)


@pytest.mark.parametrize("k", [1, 4, 16])
def test_wrong_draft_is_fully_rejected(model, plain, k):
    tokens, steps = run(model, Draft(plain, bad=range(N)), k)
    assert tokens == plain
    assert len(steps) == N
    assert sum(s.accepted for s in steps) == 0 and sum(s.drafted for s in steps) > 0


@pytest.mark.parametrize("bad", [[0], [1], [7], [3, 4, 5], [15, 16, 31], list(range(0, N, 5))])
def test_partial_acceptance(model, plain, bad):
    tokens, steps = run(model, Draft(plain, bad=bad), k=8)
    assert tokens == plain
    assert 0 < sum(s.accepted for s in steps) < sum(s.drafted for s in steps)


@pytest.mark.parametrize("seed", range(8))
def test_random_drafts_keep_output_and_cache_state(model, plain, seed):
    rng = random.Random(seed)
    bad = [i for i in range(N) if rng.random() < 0.2]
    tokens, steps = run(model, Draft(plain, bad=bad, lengths=rng), k=rng.choice([2, 5, 12]))
    assert tokens == plain
    committed = 0
    for s in steps:
        committed += len(s.new_tokens)
        assert s.accepted <= s.drafted
        assert len(s.new_tokens) == s.accepted + 1
        # Every committed token except the last one is in the cache, and nothing else.
        assert s.cache_len == len(PROMPT) + committed - 1


@pytest.mark.parametrize("limit", [1, 2, 3, 8, 9, 10, 17, 18, 19])
@pytest.mark.parametrize("bad", [(), range(N), [4, 9]])
def test_length_limit(model, plain, limit, bad):
    tokens, steps = run(model, Draft(plain, bad=bad), k=8, max_new_tokens=limit)
    assert tokens == plain[:limit]
    assert not steps[-1].stopped


@pytest.mark.parametrize("stop_index", [0, 1, 5, 8, 9, 20, N - 1])
@pytest.mark.parametrize("bad", [(), range(N), [4, 9]])
def test_stop_token(model, plain, stop_index, bad):
    stop = plain[stop_index]
    expected = plain[: plain.index(stop) + 1]
    reference, _ = run(model, NoSpecProposer(), k=0, is_stop=lambda t: t == stop)
    assert reference == expected
    tokens, steps = run(model, Draft(plain, bad=bad), k=8, is_stop=lambda t: t == stop)
    assert tokens == expected
    assert steps[-1].stopped and steps[-1].new_tokens[-1] == stop
    assert sum(s.accepted for s in steps) <= len(tokens)


@pytest.mark.parametrize("make", [NgramProposer, PointerProposer, HybridProposer])
@pytest.mark.parametrize("k", [4, 16])
def test_real_proposers_keep_output(model, plain, make, k):
    # A "source file" that shares long spans with the output but differs in places.
    source = plain[:20] + [1, 2, 3] + plain[24:40] + plain[45:]
    tokens, steps = run(model, make(source), k)
    assert tokens == plain
    assert len(steps) < N, "copying from the source should save forward passes"
