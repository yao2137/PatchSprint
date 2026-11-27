"""Online draft proposers for greedy speculative decoding of code edits.

A proposer only supplies candidate tokens. The decoding loop verifies every
candidate against the target model and commits tokens by the target's greedy
rule, so a proposer can change speed but never the output.

Interface:
    propose(generated, k) -> list[int]
        Up to k candidate tokens that may follow the committed output `generated`.
    update(generated, accepted, drafted) -> None
        Called after each step with the new committed output. The last token of
        `generated` is the target model's own token (correction or bonus).

The same classes drive the trace replay in analysis/copy_upper_bound.py and the
real decoding loop in engine.py.
"""

from __future__ import annotations

from collections import defaultdict


class NoSpecProposer:
    def propose(self, generated: list[int], k: int) -> list[int]:
        return []

    def update(self, generated: list[int], accepted: int, drafted: int) -> None:
        pass


class NgramProposer:
    """vLLM-style prompt lookup: stateless, longest suffix match, earliest wins.

    The context it searches is input + generated output, like vLLM's n-gram
    proposer (which also sees the instruction text; we omit it here, which can
    only help this baseline).
    """

    def __init__(self, source: list[int], min_n: int = 2, max_n: int = 5):
        self.ctx = list(source)
        self.n_source = len(source)
        self.min_n, self.max_n = min_n, max_n
        # Incremental cache of the earliest end position (exclusive) of every n-gram.
        # It only speeds up the search; the proposer's decisions stay stateless.
        self.earliest: dict[int, dict[tuple[int, ...], int]] = {
            n: {} for n in range(min_n, max_n + 1)
        }
        self.indexed_upto = 0

    def _extend_index(self) -> None:
        for e in range(self.indexed_upto + 1, len(self.ctx) + 1):
            for n, table in self.earliest.items():
                if e >= n:
                    table.setdefault(tuple(self.ctx[e - n : e]), e)
        self.indexed_upto = len(self.ctx)

    def propose(self, generated: list[int], k: int) -> list[int]:
        self.ctx.extend(generated[len(self.ctx) - self.n_source :])
        self._extend_index()
        L = len(self.ctx)
        for n in range(min(self.max_n, L - 1), self.min_n - 1, -1):
            e = self.earliest[n].get(tuple(self.ctx[L - n :]))
            if e is not None and e < L:  # e == L is the suffix itself
                return self.ctx[e : e + k]
        return []

    def update(self, generated: list[int], accepted: int, drafted: int) -> None:
        pass


class PointerProposer:
    """PatchSprint alignment pointer into the source file.

    COPY:   draft source[ptr : ptr + k].
    EDIT:   after a rejection, the model is writing new code. Each step we try to
            RESYNC by matching the last n generated tokens (n from max_n down to
            min_n) against the source, preferring the closest match at or after
            ptr (edits usually move forward through the file). If nothing
            matches we draft nothing and fall back to plain decoding.
    """

    def __init__(self, source: list[int], min_n: int = 3, max_n: int = 8):
        self.source = source
        self.min_n, self.max_n = min_n, max_n
        self.ptr = 0
        self.mode = "COPY"
        # n-gram -> sorted list of end positions (exclusive) in source
        self.index: dict[int, dict[tuple[int, ...], list[int]]] = {}
        for n in range(min_n, max_n + 1):
            idx: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for e in range(n, len(source) + 1):
                idx[tuple(source[e - n : e])].append(e)
            self.index[n] = idx

    def _resync(self, generated: list[int]) -> int | None:
        for n in range(self.max_n, self.min_n - 1, -1):
            if len(generated) < n:
                continue
            cands = self.index[n].get(tuple(generated[-n:]))
            if not cands:
                continue
            forward = [e for e in cands if e >= self.ptr]
            if forward:
                return min(forward)
            return max(cands)  # closest backward match (e.g. moved code)
        return None

    def propose(self, generated: list[int], k: int) -> list[int]:
        if self.mode == "EDIT":
            pos = self._resync(generated)
            if pos is None:
                return []
            self.ptr, self.mode = pos, "COPY"
        return self.source[self.ptr : self.ptr + k]

    def update(self, generated: list[int], accepted: int, drafted: int) -> None:
        if self.mode != "COPY":
            return
        self.ptr += accepted
        bonus = generated[-1]
        # The bonus token continues the copy only if it equals the next source token.
        if accepted == drafted and self.ptr < len(self.source) and self.source[self.ptr] == bonus:
            self.ptr += 1
        else:
            self.mode = "EDIT"


class HybridProposer(PointerProposer):
    """Pointer proposer that falls back to n-gram lookup over source + output.

    Inside newly written code the pointer has nothing to copy, but new code often
    reuses fragments from elsewhere in the file or from earlier generated lines.
    """

    def __init__(self, source: list[int], **kw):
        super().__init__(source, **kw)
        self.ngram = NgramProposer(source)

    def propose(self, generated: list[int], k: int) -> list[int]:
        draft = super().propose(generated, k)
        if self.mode == "EDIT":  # resync failed
            return self.ngram.propose(generated, k)
        return draft


PROPOSERS = {
    "plain": lambda source: NoSpecProposer(),
    "ngram": lambda source: NgramProposer(source),
    "pointer": lambda source: PointerProposer(source),
    "hybrid": lambda source: HybridProposer(source),
}
