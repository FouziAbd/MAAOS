"""Revision 1 of two functions of `tests.t14_eval` (not a test module). ADR
`docs/decisions/T14_HYBRID_PROPOSALS.md`, Amendment 6, defect D4.

    sharing_patch(before, after)   a document may leave out `domain.parameters`: it declares none
    run_of(...)                    `tests.t14_eval.run_of`, its only caller, with this function

An evaluation that is built on T14 uses these; `tests.t14_eval` is frozen for the replay of T14.
Where the key is there the two versions say the same.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from tests import t13_eval as E
from tests import t14_eval as T

Json = Dict[str, Any]


def sharing_patch(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    """Decision 8: a parameter that `before` declares is named at more sites in `after`."""
    return bool(before["domain"].get("parameters")) and T.sharing_patch(before, after)


def run_of(truth: E.Truth, start: E.Start, documents: Sequence[Json], *, unit: str, evidence: str,
           size: int, arm: str, records: FrozenSet[E.Record], measure: T.Measure,
           proposed: Sequence[Tuple[Tuple[str, ...], Optional[str]]] = (), rounds: int = 0,
           end: str = "", quiet_at_end: Optional[bool] = None, incomplete: Optional[str] = None,
           said: Optional[E.Said] = None) -> T.Run:
    """`tests.t14_eval.run_of` with the function above."""
    if len(proposed) != len(documents) - 1:
        raise ValueError(f"{len(documents) - 1} patches and {len(proposed)} records of a proposer")
    facts = E.facts(truth, start, documents[0], documents[-1], unit=unit, evidence=evidence,
                    size=size, arm=arm, records=records, fit=measure.fit, measure=measure,
                    said=said)
    patches = tuple(T.Patch(tuple(who), chose, sharing_patch(x, y)) for (who, chose), x, y in
                    zip(proposed, documents, documents[1:]))
    return T.Run(facts, start, patches, rounds, end, quiet_at_end, incomplete)
