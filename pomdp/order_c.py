"""The order of T13 with another factor (thesis phase T15; ADR
`docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 2 and 15.4, subtask S3).

T13's decision 3 calls a model x better than y when it leaves fewer records contradicted, or as
many and W(x) > c W(y), where W is the marginal likelihood divided by the price of the elements
the model adds. `pomdp.score.better` and `pomdp.learn.learn` take c from {1, 19}. Here c is any
positive integer:

    order(x, y, c)      the sign of that comparison
    better(x, y, c)     whether x is better than y
    learn(D, E, name)   T13's search, step by step, with that order: the best candidate of a sweep
                        that is better than the current model, the smallest canonical key among
                        exact ties, until none is better or after `limit` patches

At c = 1 and c = 19 they are the frozen rule and the frozen search, which the tests compare; the
frozen modules are read and not changed. As there, c applies to the comparison with the current
model, and two candidates are compared at c = 1.

This is the historical rule, for arm S0 and for its operating characteristics beside R-AV's. c is
a factor between two weights at one time. It is not a level, and it bounds no probability over
repeated looks. Standard library, `shared` and `pomdp` only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence, Tuple

from pomdp.candidates import Candidate, candidates
from pomdp.learn import LIMIT
from pomdp.patch import Lineage, PatchStamp, apply, commit, open_lineage
from pomdp.score import (
    Evidence,
    Score,
    ScoreError,
    Scorer,
    exact_order,
    float_order,
    start_model,
)

#: Up to this factor its logarithm is exact enough for the float comparison; above it the
#: fractions decide.
FLOAT_FACTOR = 10 ** 6


def _factor(c: int) -> int:
    if type(c) is not int or c < 1:
        raise ValueError(f"the factor of the order is a positive integer, not {c!r}")
    return c


def order(x: Score, y: Score, factor: int) -> int:
    """1 when x is better than y at the factor, -1 when it is worse, 0 when W(x) = factor * W(y)
    with as many contradicted records. The sign is that of the rational comparison: logarithms
    decide only what they decide safely."""
    _factor(factor)
    if x.evidence is not y.evidence:
        raise ScoreError("two scores on different evidence sets are not compared")
    if x.contradictions != y.contradictions:
        return 1 if x.contradictions < y.contradictions else -1
    found = float_order(x, y, factor) if factor <= FLOAT_FACTOR else None
    return exact_order(x, y, factor) if found is None else found


def better(x: Score, y: Score, factor: int) -> bool:
    return order(x, y, factor) > 0


def best(scores: Sequence[Score], current: Score, factor: int) -> Tuple[int, ...]:
    """The positions of the best of the scores that are better than the current model at the
    factor, more than one when they tie exactly; none when no score is better."""
    _factor(factor)
    found: List[int] = []
    for i, score in enumerate(scores):
        if better(score, current, factor):
            sign = order(score, scores[found[0]], 1) if found else 1
            if sign >= 0:
                found = [i] if sign else [*found, i]
    return tuple(found)


@dataclass(frozen=True)
class Found:
    """A run: the patches in order and the lineage they make. `better_left`: the limit stopped it
    while a candidate was still better."""
    factor: int
    lineage: Lineage
    patches: Tuple[Candidate, ...]
    better_left: bool


def learn(document: Mapping[str, Any], evidence: Evidence, name: str, *, factor: int,
          limit: int = LIMIT) -> Found:
    """The search from a document on the evidence that `name` names in the stamps."""
    _factor(factor)
    if limit < 0:
        raise ValueError(f"the limit is a number of patches, not {limit}")
    start, lineage = start_model(document), open_lineage(document)
    patches: List[Candidate] = []
    while True:
        scorer = Scorer(start, evidence, lineage)
        pool = tuple(candidates(lineage))
        scores = [scorer.score(c.operations) for c in pool]
        tied = best(scores, scorer.current, factor)
        if not tied or len(patches) == limit:
            return Found(factor, lineage, tuple(patches), bool(tied))
        patch = pool[min(tied, key=lambda i: pool[i].key)]
        patches.append(patch)
        lineage = commit(lineage, apply(lineage, patch.operations), PatchStamp(
            f"learned-{len(patches)}", f"pomdp.order_c, factor {factor}", evidence=name))


__all__ = ["FLOAT_FACTOR", "Found", "better", "best", "learn", "order"]
