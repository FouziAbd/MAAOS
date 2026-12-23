"""Revision 1 of the search over the proposals of a language model and the statistical ones (thesis
phase T14; ADR `docs/decisions/T14_HYBRID_PROPOSALS.md`, Amendment 6, defect D3).

    unpriced(start, document)     the added elements whose A is 0
    score_or_refusal(bench, text) the score of a document, or why it has none
    search(bench, name, ...)      `pomdp.hybrid.search`, with the refusal before the selection

The structure prior divides by A for every element that a document adds to the start model, and A is
the number of well-typed candidates of the element's kind for its skill (ADR T13, decision 3). These
candidates hold no wildcard, but an LLM can delete with one. For a skill without a well-typed effect
A is 0: W is not defined, and `pomdp.hybrid.search` raises. Here such an alternative is refused with
the kind `UNDEFINED_PRICE` before anything is chosen, under the rules that score. It is recorded in
the run and not said to the LLM. `FIRST_VALID` scores nothing and refuses nothing.

No weight changes. A wildcard effect of a skill with A > 0 is charged that A as before, although it
is not among the counted. Whether that is the right price is not decided here: it is
DEBT-T14-WILDCARD-PRICE.

A model that is built on T14 uses this module. `pomdp.hybrid` is frozen for the replay of T14, and
where no A is 0 the two are one function. Standard library, `shared` and `pomdp` only.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple, Union

from pomdp.candidates import DependencyElement, Element, decision_lists, written_elements
from pomdp.generation import accept
from pomdp.hybrid import (
    FACTOR,
    FIRST_VALID,
    INCOMPLETE,
    LLM,
    NO_REPAIR,
    NOTHING_BETTER,
    PATCH_LIMIT,
    PATCHES,
    REFUSALS,
    ROUNDS,
    ROUNDS_USED,
    RULES,
    TESTS_QUIET,
    Alternative,
    Bench,
    HybridRound,
    HybridRun,
    HybridStep,
    Refusal,
    _ask,
    _picked,
)
from pomdp.patch import LOAD_STAMP, PatchStamp, apply, commit
from pomdp.repair import RepairWriter
from pomdp.score import FACTORS, Score, StartModel

#: An added element has no price: the kind of a refusal, beside `pomdp.hybrid.REFUSALS`.
UNDEFINED_PRICE = "undefined-price"


@dataclass(frozen=True)
class PriceRefusal(Refusal):
    """A refusal of the kind `UNDEFINED_PRICE`; it is about the whole alternative."""

    def __post_init__(self) -> None:
        if self.kind != UNDEFINED_PRICE:
            raise ValueError(f"the kind is {UNDEFINED_PRICE!r}, not {self.kind!r}; the others are "
                             f"of `pomdp.hybrid.Refusal`: {REFUSALS}")


def unpriced(start: StartModel, document: Mapping[str, Any]) -> Tuple[Element, ...]:
    """The elements that the document holds and the start model lacks whose A is 0, sorted."""
    domain = accept(document, LOAD_STAMP)[0]
    skill_of = {d.node: d.skill for d in decision_lists(domain)}

    def price(element: Element) -> int:
        if isinstance(element, DependencyElement):
            return start.atoms[skill_of[element.node]]
        return start.effects[element.skill]
    return tuple(sorted((e for e in written_elements(domain) - start.elements if not price(e)),
                        key=repr))


def score_or_refusal(bench: Bench, text: str) -> Union[Score, Refusal]:
    """The score of a document given as its canonical text, or the refusal when W is not defined
    for it. An evaluation that asks whether the order accepts an alternative uses this function."""
    found = unpriced(bench.start, json.loads(text))
    if found:
        return PriceRefusal(UNDEFINED_PRICE, None, "no well-typed candidate of the kind, so the "
                            f"structure prior is not defined for {', '.join(map(repr, found))}")
    return bench.score(text)


@dataclass(frozen=True)
class RefusedAlternative:
    """A valid alternative that did not enter the pool: its round, its position and why."""
    round: int
    position: int
    refusal: Refusal


@dataclass(frozen=True)
class HybridRunR1(HybridRun):
    """`pomdp.hybrid.HybridRun` with the alternatives refused before the selection, in order."""
    refused: Tuple[RefusedAlternative, ...]


def search(bench: Bench, name: str, *, rule: str, statistical: bool, writer: Optional[RepairWriter],
           sample: int, factor: int = FACTOR, limit: int = PATCHES, rounds: int = ROUNDS
           ) -> HybridRunR1:
    """`pomdp.hybrid.search` with one change: under a rule that scores, an alternative without a
    score is refused and does not enter the pool. The stamps are the same."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; one of {RULES}")
    if rule == FIRST_VALID and statistical:
        raise ValueError(f"the rule {rule!r} is for an LLM's alternatives alone")
    if factor not in FACTORS or limit < 0:
        raise ValueError(f"the factor is one of {FACTORS}, not {factor!r}, and the limit is a "
                         f"number of patches, not {limit!r}")
    lineage = bench.lineage
    steps: List[HybridStep] = []
    asked: List[HybridRound] = []
    refused: List[RefusedAlternative] = []
    declined: Optional[str] = None               # the document of the last "no repair"
    first, end = True, PATCH_LIMIT
    incomplete: Optional[str] = None

    def silent() -> Optional[str]:
        """Why the LLM is not asked on the current model; None: it is."""
        if writer is None:
            return NOTHING_BETTER
        if declined == lineage.text:
            return NO_REPAIR
        if not first and bench.tests(lineage) is None:
            return TESTS_QUIET
        return ROUNDS_USED if len(asked) >= rounds else None

    while len(steps) < limit:
        alternatives: Tuple[Alternative, ...] = ()
        if writer is not None and silent() is None:
            answered, incomplete = _ask(bench, lineage, asked, writer, sample)
            asked.append(answered)
            if incomplete is not None:
                end = INCOMPLETE
                break
            alternatives = answered.readings[-1].valid
            if answered.readings[-1].no_repair:
                declined = lineage.text
            if rule != FIRST_VALID:              # the one change
                said = [(a, score_or_refusal(bench, a.document or "")) for a in alternatives]
                refused += [RefusedAlternative(len(asked), a.position, x) for a, x in said
                            if isinstance(x, Refusal)]
                alternatives = tuple(a for a, x in said if not isinstance(x, Refusal))
        first = False
        picked = _picked(bench, lineage, rule, factor, statistical, alternatives, len(asked))
        if picked is None:
            why = silent()
            if why is not None:
                end = why
                break
            continue
        step, validation = picked
        if step.alternative is not None:
            asked[-1] = dataclasses.replace(asked[-1], applied=step.alternative[1])
        applied = apply(lineage, step.operations)
        steps.append(dataclasses.replace(step, entry=applied.entry))
        by = " and ".join(p if p != LLM or step.alternative is None else
                          f"{p} (round {step.alternative[0]}, patches[{step.alternative[1]}])"
                          for p in step.proposers)
        lineage = commit(lineage, applied, PatchStamp(
            f"hybrid-{len(steps)}", f"pomdp.hybrid, rule {rule}, factor {factor}, proposed by {by}",
            evidence=name, validation=validation))
    return HybridRunR1(name, rule, factor, statistical, sample, lineage, tuple(steps), tuple(asked),
                       end, None if writer is None else bench.tests(lineage) is not None,
                       incomplete, tuple(refused))


__all__ = [
    "HybridRunR1", "PriceRefusal", "RefusedAlternative", "UNDEFINED_PRICE", "score_or_refusal",
    "search", "unpriced",
]
