"""The structure learner and its evidence report (thesis phase T13; ADR
`docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decisions 5 to 8).

    learn(document, evidence, name, ...)   the greedy search; `Learned`
    report(start, evidence, lineage)       what the evidence says of every candidate dependency
                                           and effect of the final model; `EvidenceReport`
    applicability(start, evidence)         one reading per literal a precondition could be

The search. At each sweep every candidate of `pomdp.candidates` is scored. Of those better than
the current model the one with the fewest contradicted records, then the largest weight (or, for
the two baseline selections, the highest rounded score) is applied and committed; an exact tie
goes to the smallest canonical JSON of the patch. The factor c of decision 3 applies to the
comparison with the current model and to the selection `marginal` only. The search ends when no
candidate is better, or after `limit` patches.

The report, for an element x (a decision-list node with an atom, or an effect) and the final
model M. M0 is M when M does not hold x, else the best of the candidates of M that remove x and
add nothing. Two explanations are compared:

    X0   the best of M0 and its patches that change one distribution on the node of x
    X1   the best of the candidates of M0 that add x and nothing else and, when M holds x, of M
         and its patches that change one distribution on that node

best meaning the fewest contradicted records, then the largest MARGINAL LIKELIHOOD, then the
smallest canonical JSON. For an effect the node is the outcome list of its skill, if it has one.

Coverage. A record concerns a dependency x when flipping the truth value of x alone, every other
atom fixed, changes the distribution that X1's list selects, and the record is informative; its
side is the actual value of x. A record concerns an effect when the case X1 selects can give its
outcome. Not informative is a record that both explanations contradict, a record whose outcome
is unidentified under X1 and, at an outcome node, one whose recorded post-state every label of
the two distributions compared gives: such a record has probability 1 with x and without it. A
side without a record gives "not enough evidence", whatever the ratio, so no label comes from a
prior alone.

The class of x, for a supported x, is x with every element written by a candidate whose result is
evidence-equivalent to X1, or to M when M holds x (M is then itself a way to write x, also where
X1 is M with another distribution), over the sweeps of every model that lacks x and is one patch from M: M
itself when it does not hold x, else the result of every candidate of M that removes x, not of the
best one alone. A candidate writes the atom its split or its narrowing puts into a case, also when
the node tests that atom elsewhere, or the effect it adds. A twin of x that no such candidate
writes is not in the class: the comparison is of one sweep (decision 6, "What the claim covers").
The one kind found on development data: x stands alone in a case with a conditional case after it.
The case can only be removed as a whole, and no single split writes a case of one atom in front of
a conditional one.

The labels are those of decision 7. They compare explanations under stated priors; they are not
error rates.

Standard library, `shared` and `pomdp` only. No true model and no injection is read, nothing here
reads a clock, and no result depends on the order of a set. The refused flag and the offered
calls are read by `applicability` alone.
"""
from __future__ import annotations

import copy
import itertools
import math
from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from shared.skill_ir import (
    WILDCARD,
    Atom,
    Bernoulli,
    Distribution,
    DomainIR,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
    SkillIR,
)

from pomdp.candidates import (
    CONTRADICTORY,
    POSSIBLE,
    SHADOWED,
    Candidate,
    Case,
    DecisionList,
    DependencyElement,
    EffectElement,
    Element,
    activity,
    candidates,
    decision_lists,
    unsigned,
    well_typed_atoms,
    well_typed_effects,
    written_effects,
    written_elements,
)
from pomdp.generation import canonical_key
from pomdp.graph import Unsigned, node_id
from pomdp.ground import GroundAction, Grounding, State, resolve
from pomdp.patch import (
    AddEffect,
    AddParameter,
    Document,
    Lineage,
    MergeCases,
    NarrowCase,
    Operation,
    PatchStamp,
    RemoveCase,
    RemoveEffect,
    RemoveParameter,
    SetDistribution,
    SplitCase,
    WidenCase,
    apply,
    commit,
    open_lineage,
)
from pomdp.score import (
    FACTORS,
    AttemptEpisode,
    Evidence,
    Score,
    Scorer,
    StartModel,
    bic_score,
    evidence_equivalent,
    exact_order,
    float_order,
    likelihood_score,
    start_model,
    weight_order,
)

#: The selections: the weight of decision 3, and the scores of the two baseline searches.
MARGINAL, BIC, LIKELIHOOD = "marginal", "bic", "likelihood"
SELECTIONS = (MARGINAL, BIC, LIKELIHOOD)
#: The most patches a run applies (decision 5).
LIMIT = 12


# ── the search (decision 5) ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Measure:
    """A model on the evidence: its contradicted records, with multiplicities and by kind; the
    logarithms of its marginal likelihood and of its weight; the product of A over its added
    elements; and, for a baseline selection, its rounded score."""
    contradictions: int
    kinds: Tuple[Tuple[str, int], ...]
    log_marginal: float
    log_weight: float
    cost: int
    selection: Optional[float]


@dataclass(frozen=True)
class Tie:
    """The candidates whose scores tie exactly for the first place, by their canonical JSON, the
    applied one first; and the same grouped into evidence-equivalent classes. One group: they are
    one class; more: equal by coincidence."""
    candidates: Tuple[str, ...]
    classes: Tuple[Tuple[str, ...], ...]

    @property
    def one_class(self) -> bool:
        return len(self.classes) == 1


@dataclass(frozen=True)
class Step:
    """An applied patch: the candidate, the entry id it has in the lineage, the model before and
    after, the size of the sweep, the tie (None when it was alone) and its class: every candidate
    of the sweep whose result is evidence-equivalent to its result, itself included."""
    patch: Candidate
    entry: str
    before: Measure
    after: Measure
    candidates: int
    tie: Optional[Tie]
    equivalent: Tuple[Candidate, ...]


@dataclass(frozen=True)
class InactiveElement:
    """A dependency that is written and not effective, with T12's label (`contradictory`,
    `shadowed` or `redundant`)."""
    element: DependencyElement
    label: str


@dataclass(frozen=True)
class Learned:
    """A run. `sweeps` holds the number of candidates of each sweep; `limit_reached` says that
    the run applied as many patches as it may, `better_left` that its last sweep still had a
    better candidate. `inherited` lists the elements of the start model that do nothing and are
    still written. `contradicted` lists the records left contradicted: (position in
    `Evidence.records`, multiplicity, kind)."""
    evidence: str
    selection: str
    factor: int
    start: StartModel
    lineage: Lineage
    steps: Tuple[Step, ...]
    first: Measure
    last: Measure
    sweeps: Tuple[int, ...]
    limit_reached: bool
    better_left: bool
    inherited: Tuple[InactiveElement, ...]
    contradicted: Tuple[Tuple[int, int, str], ...]

    @property
    def document(self) -> Document:
        return self.lineage.document()


_BASELINES: Mapping[str, Callable[[Score], float]] = {BIC: bic_score,
                                                      LIKELIHOOD: likelihood_score}


class _Rule:
    """The order of a selection."""

    def __init__(self, selection: str, factor: int) -> None:
        if selection not in SELECTIONS:
            raise ValueError(f"unknown selection {selection!r}; one of {SELECTIONS}")
        if factor not in FACTORS or (selection != MARGINAL and factor != 1):
            raise ValueError(f"no factor {factor!r} for the selection {selection}")
        self.selection, self.factor = selection, factor
        self._baseline = _BASELINES.get(selection)

    def value(self, score: Score) -> Optional[float]:
        return None if self._baseline is None else self._baseline(score)

    def best(self, scores: Sequence[Score], current: Score) -> List[int]:
        """The positions of the best of the scores that are better than the current model, more than
        one when they tie exactly; empty when none is better."""
        best: List[int] = []
        if self._baseline is not None:
            keys = [(-s.contradictions, self._baseline(s)) for s in scores]
            top = max(keys, default=(0, 0.0))
            if keys and top > (-current.contradictions, self._baseline(current)):
                best = [i for i, key in enumerate(keys) if key == top]
            return best
        for i, score in enumerate(scores):
            if self._order(score, current, self.factor) > 0:
                sign = self._order(score, scores[best[0]]) if best else 1
                if sign >= 0:
                    best = [i] if sign else [*best, i]
        return best

    @staticmethod
    def _order(x: Score, y: Score, factor: int = 1) -> int:
        """Decision 3's order: positive when x is better than y."""
        if x.contradictions != y.contradictions:
            return 1 if x.contradictions < y.contradictions else -1
        return weight_order(x, y, factor)


def _log_marginal(score: Score) -> float:
    value, size = score.log_weight()
    if math.isinf(size):                              # a prior too small for a float
        ml = score.marginal_likelihood
        return math.log(ml.numerator) - math.log(ml.denominator)
    return value + math.log(score.cost)


def _measure(score: Score, rule: _Rule) -> Measure:
    weight = score.evidence.weight
    log = _log_marginal(score)
    return Measure(score.contradictions,
                   tuple((k, weight(m)) for k, m in score.contradicted_by_kind().items()),
                   log, log - math.log(score.cost), score.cost, rule.value(score))


class _Model:
    """A lineage's document on the evidence, with its candidates and their scores."""

    def __init__(self, start: StartModel, evidence: Evidence, lineage: Lineage) -> None:
        self.start, self.evidence, self.lineage = start, evidence, lineage
        self.scorer = Scorer(start, evidence, lineage)
        self.score = self.scorer.current
        self.candidates = tuple(candidates(lineage))
        self._scores: Dict[int, Score] = {}

    @cached_property
    def lists(self) -> Dict[str, DecisionList]:
        return {x.node: x for x in decision_lists(self.scorer.domain)}

    @cached_property
    def adding(self) -> Dict[Tuple[Element, ...], List[int]]:
        """The candidates that remove nothing, by what they add."""
        found: Dict[Tuple[Element, ...], List[int]] = {}
        for i, c in enumerate(self.candidates):
            if c.adds and not c.removes:
                found.setdefault(c.adds, []).append(i)
        return found

    @cached_property
    def refits(self) -> Dict[str, List[int]]:
        """The candidates that change one distribution and nothing else, by node."""
        found: Dict[str, List[int]] = {}
        for i, c in enumerate(self.candidates):
            if c.node is not None and isinstance(_change(c), SetDistribution):
                found.setdefault(c.node, []).append(i)
        return found

    def of(self, i: int) -> Score:
        """The score of the document candidate i gives."""
        found = self._scores.get(i)
        if found is None:
            found = self._scores[i] = self.scorer.score(self.candidates[i].operations)
        return found

    def equivalent_to(self, score: Score) -> List[int]:
        """The candidates whose results are evidence-equivalent to a model (decision 6). Such a
        model has the same terms of the marginal likelihood, which are cheaper to compare."""
        terms = sorted(score.terms())
        return [i for i in range(len(self.candidates))
                if self.of(i).contradicted == score.contradicted
                and sorted(self.of(i).terms()) == terms
                and evidence_equivalent(self.of(i), score)]


def _tie(model: _Model, tied: List[int]) -> Optional[Tie]:
    if len(tied) < 2:
        return None
    groups: List[List[int]] = []
    for i in tied:
        for group in groups:
            if evidence_equivalent(model.of(i), model.of(group[0])):
                group.append(i)
                break
        else:
            groups.append([i])
    return Tie(tuple(model.candidates[i].key for i in tied),
               tuple(tuple(model.candidates[i].key for i in group) for group in groups))


def inactive_elements(domain: DomainIR) -> Tuple[InactiveElement, ...]:
    """The written dependencies that are not effective, with the label
    `pomdp.graph.dependencies` gives them (ADR T12, decision 6)."""
    out = []
    for x in decision_lists(domain):
        status, effective = activity(x.cases)
        for atom, does in effective.items():
            if does:
                continue
            kinds = {s for s, (own, _) in zip(status, x.cases)
                     if atom in {unsigned(a) for a in own}}
            label = (CONTRADICTORY if kinds == {CONTRADICTORY} else
                     "redundant" if POSSIBLE in kinds else SHADOWED)
            out.append(InactiveElement(DependencyElement(x.node, atom), label))
    return tuple(out)


def learn(document: Mapping[str, Any], evidence: Evidence, name: str, *, factor: int = 1,
          selection: str = MARGINAL, limit: int = LIMIT) -> Learned:
    """The search from a start document. `name` names the evidence set in the stamps. The evidence
    is not changed: one object serves any number of runs of its interface."""
    rule = _Rule(selection, factor)
    if limit < 0:
        raise ValueError(f"the limit is a number of patches, not {limit}")
    start = start_model(document)
    lineage = open_lineage(document)
    steps: List[Step] = []
    sweeps: List[int] = []
    first: Optional[Measure] = None
    while True:
        model = _Model(start, evidence, lineage)
        before = _measure(model.score, rule)
        first = first or before
        sweeps.append(len(model.candidates))
        tied = sorted(rule.best([model.of(i) for i in range(len(model.candidates))], model.score),
                      key=lambda i: model.candidates[i].key)
        if not tied or len(steps) == limit:
            break
        chosen = tied[0]
        patch, score = model.candidates[chosen], model.of(chosen)
        after = _measure(score, rule)
        applied = apply(lineage, patch.operations)
        lineage = commit(lineage, applied, _stamp(rule, name, len(steps) + 1, before, after))
        steps.append(Step(patch, applied.entry, before, after, len(model.candidates),
                          _tie(model, tied),
                          tuple(model.candidates[i] for i in model.equivalent_to(score))))
    still = {i.element for i in inactive_elements(model.scorer.domain)}
    return Learned(
        evidence=name, selection=selection, factor=factor, start=start, lineage=lineage,
        steps=tuple(steps), first=first, last=before, sweeps=tuple(sweeps),
        limit_reached=len(steps) == limit, better_left=bool(tied),
        inherited=tuple(i for i in inactive_elements(start.domain) if i.element in still),
        contradicted=model.score.contradicted_records())


def _stamp(rule: _Rule, name: str, n: int, before: Measure, after: Measure) -> PatchStamp:
    """The stamp of a patch: the learner, the evidence set and the two weights."""
    def text(x: Measure) -> str:
        chosen = "" if x.selection is None else f"; {rule.selection} {x.selection:.6f}"
        return f"contradicted {x.contradictions}; ln weight {x.log_weight:.6f}{chosen}"
    return PatchStamp(f"learned-{n}", f"pomdp.learn, selection {rule.selection}, factor "
                                      f"{rule.factor}", evidence=name,
                      validation=(("before", text(before)), ("after", text(after))))


# ── the evidence report (decision 7) ────────────────────────────────────────────────────────
SUPPORTED, NOT_SUPPORTED = "supported", "contradicted"
NOT_ENOUGH = "not enough evidence"
NOT_DISTINGUISHABLE = "not distinguishable"
LABELS = (SUPPORTED, NOT_SUPPORTED, NOT_ENOUGH, NOT_DISTINGUISHABLE)
#: Why a label is "not enough evidence".
NO_REMOVAL = "no single patch removes it"
NO_ADDITION = "no candidate writes it"
NO_RECORD = "a side has no record"
OTHER_RECORDS = "different contradicted records"
UNDECIDED = "the ratio is between the bounds"
#: The ratio of a label (a convention of wording: decision 7, "What 19 means").
RATIO = 19
#: How many models without one element a report keeps at a time (a matter of memory only).
KEPT_MODELS = 4


@dataclass(frozen=True)
class Explanation:
    """One of the two explanations compared: the patches that lead to it from M, by their
    canonical JSON (none: M itself), and the records it contradicts, with multiplicities."""
    patches: Tuple[str, ...]
    contradictions: int


@dataclass(frozen=True)
class ElementReport:
    """What the evidence says of one element. `held`: the final model writes it; `inherited`: the
    start model does; `price`: its A (1 for an element of the start model); `records`: the
    concerned records with multiplicities, (atom true, atom false) for a dependency and one
    number for an effect, None when there is nothing to compare; `log_ratio`: ln(ML(X1) / ML(X0)),
    given only when both contradict the same records; `members`: the class, for "not
    distinguishable"."""
    element: Element
    held: bool
    inherited: bool
    price: int
    label: str
    note: str = ""
    records: Optional[Tuple[int, ...]] = None
    with_it: Optional[Explanation] = None
    without_it: Optional[Explanation] = None
    log_ratio: Optional[float] = None
    members: Tuple[Element, ...] = ()


@dataclass(frozen=True)
class DistributionChange:
    """A patch of one case's distribution alone that explains what the final model does not. Two
    kinds, judged apart, so a case may have one of each: the best patch among those that
    contradict fewer records (`log_ratio` None); the best among those that contradict the same
    records, when its ratio is at least 19."""
    node: str
    case: str
    patch: str
    contradictions: Tuple[int, int]              # of the final model, of the patched one
    log_ratio: Optional[float]


@dataclass(frozen=True)
class Contexts:
    """The contexts of a node that have records: the truth values of its written atoms, in order,
    with the number of steps of the skill (for an observation node: on the state after them)."""
    node: str
    skill: str
    atoms: Tuple[Unsigned, ...]
    rows: Tuple[Tuple[Tuple[bool, ...], int], ...]


@dataclass(frozen=True)
class EvidenceReport:
    """The report of one evidence set, collected under one exploration policy."""
    elements: Tuple[ElementReport, ...]
    distribution_changes: Tuple[DistributionChange, ...]
    contexts: Tuple[Contexts, ...]

    def of(self, element: Element) -> ElementReport:
        for x in self.elements:
            if x.element == element:
                return x
        raise KeyError(element)


def _change(patch: Candidate) -> Operation:
    """The one change of a candidate besides its parameters."""
    return next(op for op in patch.operations
                if not isinstance(op, (AddParameter, RemoveParameter)))


@dataclass(frozen=True)
class _Explained:
    """An explanation with its score and the model and patch it comes from."""
    model: _Model
    patch: Optional[Candidate]
    path: Tuple[str, ...]
    score: Score

    def shown(self) -> Explanation:
        return Explanation(self.path, self.score.contradictions)


def _likelihood_only(score: Score) -> Score:
    """The same score without a structure prior: its weight is the marginal likelihood."""
    if score.cost == 1:
        return score
    out = copy.copy(score)
    out.cost = 1
    return out


def _likelihood_order(x: Score, y: Score, factor: int = 1) -> int:
    """The sign of ML(x) - factor * ML(y), that of the exact comparison."""
    x, y = _likelihood_only(x), _likelihood_only(y)
    found = float_order(x, y, factor)
    return exact_order(x, y, factor) if found is None else found


def _best(found: Iterable[_Explained]) -> Optional[_Explained]:
    """The fewest contradicted records, then the largest marginal likelihood, then the smallest
    canonical JSON."""
    best: Optional[_Explained] = None
    for x in found:
        if best is None:
            best = x
            continue
        sign = best.score.contradictions - x.score.contradictions
        if not sign:
            sign = _likelihood_order(x.score, best.score)
        if sign > 0 or (sign == 0 and x.path < best.path):
            best = x
    return best


def _written_by(patch: Candidate) -> Optional[Element]:
    """The element a candidate writes: the atom it puts into a case, which the node may test
    already, or the effect it adds."""
    change = _change(patch)
    if isinstance(change, (SplitCase, NarrowCase)):
        return DependencyElement(change.node, unsigned(change.atom))
    if isinstance(change, AddEffect):
        return EffectElement(change.skill, change.outcome, change.positive, change.literal)
    return None


def _cases_after(x: DecisionList, ids: Sequence[str], change: Optional[Operation]
                 ) -> List[Case]:
    """The cases of a list after a change; a change elsewhere leaves them."""
    cases = list(x.cases)
    if isinstance(change, (SplitCase, NarrowCase, WidenCase, SetDistribution, RemoveCase,
                           MergeCases)) and change.node == x.node:
        i = ids.index(change.drop if isinstance(change, MergeCases) else change.case)
        own, distribution = cases[i]
        if isinstance(change, SplitCase):
            cases.insert(i, ((*own, change.atom), change.distribution))
        elif isinstance(change, NarrowCase):
            cases[i] = ((*own, change.atom), distribution)
        elif isinstance(change, WidenCase):
            cases[i] = (tuple(a for a in own if a != change.atom), distribution)
        elif isinstance(change, SetDistribution):
            cases[i] = (own, change.distribution)
        else:
            del cases[i]
    return cases


def _positive(atom: Atom) -> bool:
    return not isinstance(atom, LiftedLiteral) or atom.positive


class _Reporter:
    """The report on one final model."""

    def __init__(self, start: StartModel, evidence: Evidence, lineage: Lineage) -> None:
        self.start, self.evidence = start, evidence
        self.model = _Model(start, evidence, lineage)
        self.held = written_elements(self.model.scorer.domain)
        self._bases: Dict[int, _Model] = {}

    # the two explanations
    def _own(self, model: _Model, path: Tuple[str, ...], which: Iterable[int]
             ) -> List[_Explained]:
        return [_Explained(model, model.candidates[i], (*path, model.candidates[i].key),
                           model.of(i)) for i in which]

    def _removals(self, x: Element) -> List[int]:
        """The candidates of M whose result does not hold x and that add nothing."""
        return [i for i, c in enumerate(self.model.candidates) if x in c.removes and not c.adds]

    def _base(self, i: int) -> _Model:
        """The final model after its candidate i, a removal. The last few are kept: the removal of
        a case is the removal of each of its atoms."""
        found = self._bases.pop(i, None)
        if found is None:
            lineage = self.model.lineage
            stamp = PatchStamp("report", "pomdp.learn, the final model without one element")
            lineage = commit(lineage, apply(lineage, self.model.candidates[i].operations), stamp)
            found = _Model(self.start, self.evidence, lineage)
            while len(self._bases) >= KEPT_MODELS:
                del self._bases[next(iter(self._bases))]
        self._bases[i] = found
        return found

    def _members(self, x: Element, removals: Sequence[int], ways: Sequence[Score]
                 ) -> Tuple[Element, ...]:
        """The class of x, given the scores of the models that count as a way to write it: every
        model without x that is one patch from M is swept (the module docstring)."""
        members = {x}
        for model in (map(self._base, removals) if removals else (self.model,)):
            members |= {e for score in ways for i in model.equivalent_to(score)
                        if (e := _written_by(model.candidates[i])) is not None}
        return tuple(sorted(members, key=element_text))

    def element(self, x: Element) -> ElementReport:
        inherited, held = x in self.start.elements, x in self.held
        skill, node = self._place(x)
        price = 1 if inherited else (self.start.effects if isinstance(x, EffectElement)
                                     else self.start.atoms)[skill]
        blank = ElementReport(x, held, inherited, price, NOT_ENOUGH)
        model = self.model
        path: Tuple[str, ...] = ()
        removals = self._removals(x) if held else []
        if held:
            best = _best(self._own(self.model, (), removals))
            if best is None:
                return replace(blank, note=NO_REMOVAL)
            model, path = self._base(next(i for i in removals if self.model.candidates[i].key
                                          == best.path[0])), best.path
        without = _best([_Explained(model, None, path, model.score),
                         *self._own(model, path, model.refits.get(node, ()))])
        assert without is not None
        found = self._own(model, path, model.adding.get((x,), ()))
        if held:
            found += [_Explained(self.model, None, (), self.model.score),
                      *self._own(self.model, (), self.model.refits.get(node, ()))]
        with_it = _best(found)
        if with_it is None:
            return replace(blank, note=NO_ADDITION)
        x1, x0 = with_it.score, without.score
        records = self._records(x, skill, node, with_it, x1.contradicted & x0.contradicted)
        same = x1.contradicted == x0.contradicted
        out = replace(blank, records=records, with_it=with_it.shown(), without_it=without.shown(),
                    log_ratio=_log_marginal(x1) - _log_marginal(x0) if same else None)
        if not all(records):
            return replace(out, note=NO_RECORD)
        if x1.contradictions != x0.contradictions:
            if x1.contradictions > x0.contradictions:
                return replace(out, label=NOT_SUPPORTED)
        elif not same:
            return replace(out, note=OTHER_RECORDS)
        elif _likelihood_order(x0, x1, RATIO) >= 0:              # R <= 1/19
            return replace(out, label=NOT_SUPPORTED)
        elif _likelihood_order(x1, x0, RATIO * price) < 0:       # R < 19 A
            return replace(out, note=UNDECIDED)
        ways = [x1] if not held or x1 is self.model.score else [x1, self.model.score]
        members = self._members(x, removals, ways)
        if len(members) == 1:
            return replace(out, label=SUPPORTED)
        return replace(out, label=NOT_DISTINGUISHABLE, members=members)

    def _place(self, x: Element) -> Tuple[str, str]:
        """The skill and the node of an element."""
        if isinstance(x, DependencyElement):
            return self.model.lists[x.node].skill, x.node
        return x.skill, node_id(x.skill, "outcome")

    # coverage
    def _records(self, x: Element, skill: str, node: str, found: _Explained, neither: int
                 ) -> Tuple[int, ...]:
        """The records that concern x under the explanation that holds it, per side."""
        e, change = self.evidence, None if found.patch is None else _change(found.patch)
        explained = e.of_skill[skill] & ~neither
        written = found.model.lists.get(node)
        gives = self._gives(found.model, skill, change)
        if written is None:                              # one outcome: it always applies
            return (e.weight(explained),)
        cases = _cases_after(written, found.model.lineage.ids(node), change)
        after = written.channel is not None
        if isinstance(x, EffectElement):
            mask = 0
            for reach, d in self._selected(skill, after, cases):
                if x.outcome in d.labels:
                    mask |= reach & ~_unidentified(d, gives)
            return (e.weight(mask & explained),)
        assert isinstance(x, DependencyElement)
        holds = e.atom_mask(skill, after, x.atom)
        yes = self._selected(skill, after, cases, x.atom, True)
        no = self._selected(skill, after, cases, x.atom, False)
        mask = 0
        for (reach, d), (other, d0) in itertools.product(yes, no):
            region = reach & other
            if not region or d == d0:
                continue
            if not after:                                # every label gives the post-state, or
                region &= ~_all_give((*d.labels, *d0.labels), gives)
                region &= ~(holds & _unidentified(d, gives))          # the selected ones do
                region &= ~(~holds & _unidentified(d0, gives))
            mask |= region
        mask &= explained
        return e.weight(mask & holds), e.weight(mask & ~holds)

    def _gives(self, model: _Model, skill: str, change: Optional[Operation]) -> Dict[str, int]:
        """The steps whose post-state each outcome of the skill gives, after the change."""
        ir = model.scorer.domain.skill(skill)
        effects = set(written_effects(ir))
        if isinstance(change, (AddEffect, RemoveEffect)) and change.skill == skill:
            one = EffectElement(skill, change.outcome, change.positive, change.literal)
            effects = effects | {one} if isinstance(change, AddEffect) else effects - {one}
        labels = [o.label for o in ir.outcomes] or [ir.outcome_label]
        return {x: self.evidence.effect_mask(skill, frozenset(f for f in effects
                                                              if f.outcome == x))
                for x in labels}

    def _selected(self, skill: str, after: bool, cases: Sequence[Case],
                  fixed: Optional[Unsigned] = None, value: bool = True
                  ) -> List[Tuple[int, Distribution]]:
        """The records each case selects; with `fixed`, as if that atom had `value`."""
        left, out = self.evidence.of_skill[skill], []
        for own, distribution in cases:
            mask = left
            for a in own:
                bare = unsigned(a)
                if bare == fixed:
                    mask = mask if _positive(a) == value else 0
                else:
                    holds = self.evidence.atom_mask(skill, after, bare)
                    mask &= holds if _positive(a) else ~holds
            out.append((mask, distribution))
            left &= ~mask
        return out

    # the rest of the report
    def distribution_changes(self) -> Tuple[DistributionChange, ...]:
        m, out = self.model, []
        by_case: Dict[Tuple[str, str], List[int]] = {}
        for node, listed in m.refits.items():
            for i in listed:
                by_case.setdefault((node, str(m.candidates[i].case)), []).append(i)
        for (node, case), which in by_case.items():
            refits = self._own(m, (), which)
            now = m.score
            fewer = _best(x for x in refits if x.score.contradictions < now.contradictions)
            if fewer is not None:
                out.append(DistributionChange(node, case, fewer.path[0], (
                    now.contradictions, fewer.score.contradictions), None))
            same = _best(x for x in refits if x.score.contradicted == now.contradicted)
            if same is not None and _likelihood_order(same.score, now, RATIO) >= 0:
                out.append(DistributionChange(
                    node, case, same.path[0], (now.contradictions, now.contradictions),
                    _log_marginal(same.score) - _log_marginal(now)))
        return tuple(out)

    def contexts(self) -> Tuple[Contexts, ...]:
        out = []
        lists = self.model.lists
        for s in self.model.scorer.domain.skills:
            name = str(s.name)
            nodes = [node_id(name, "outcome")] + [x.node for x in lists.values()
                                                  if x.skill == name and x.channel is not None]
            for node in nodes:
                x = lists.get(node)
                atoms = tuple(dict.fromkeys(unsigned(a) for own, _ in (x.cases if x else ())
                                            for a in own))
                rows: List[Tuple[Tuple[bool, ...], int]] = [((), self.evidence.of_skill[name])]
                for atom in atoms:
                    assert x is not None
                    holds = self.evidence.atom_mask(name, x.channel is not None, atom)
                    rows = [((*values, v), mask & (holds if v else ~holds))
                            for values, mask in rows for v in (True, False)
                            if mask & (holds if v else ~holds)]
                out.append(Contexts(node, name, atoms, tuple(
                    (values, self.evidence.weight(mask)) for values, mask in rows if mask)))
        return tuple(out)


def _all_give(labels: Iterable[str], gives: Mapping[str, int]) -> int:
    out = -1
    for label in labels:
        out &= gives[label]
    return out


def _unidentified(distribution: Distribution, gives: Mapping[str, int]) -> int:
    """The records on which both labels of a distribution give the post-state."""
    return _all_give(distribution.labels, gives) if isinstance(distribution, Bernoulli) else 0


def element_text(x: Element) -> str:
    """The canonical JSON of an element: a fixed order."""
    if isinstance(x, DependencyElement):
        atom = (x.atom.canonical() if isinstance(x.atom, ParameterEquals)
                else {"literal": x.atom.canonical()})
        return canonical_key(["dependency", x.node, atom])
    outcome = [x.outcome] if isinstance(x, EffectElement) else []
    kind = "effect" if outcome else "precondition"
    return canonical_key([kind, x.skill, *outcome, x.positive, x.literal.canonical()])


def report(start: StartModel, evidence: Evidence, lineage: Lineage) -> EvidenceReport:
    """The report of decision 7 on a final model: every well-typed atom of every decision list,
    then every well-typed effect of every skill and the written effects with a wildcard."""
    r = _Reporter(start, evidence, lineage)
    domain = r.model.scorer.domain
    skills = {str(s.name): s for s in domain.skills}
    elements: List[Element] = [
        DependencyElement(x.node, atom) for x in decision_lists(domain)
        for atom in well_typed_atoms(domain, skills[x.skill])]
    for s in domain.skills:
        elements += dict.fromkeys([*well_typed_effects(domain, s), *written_effects(s)])
    return EvidenceReport(tuple(r.element(x) for x in elements), r.distribution_changes(),
                          r.contexts())


# ── applicability (decision 8) ──────────────────────────────────────────────────────────────
NEVER_REACHED = "never reached"
WITHHELD = "withheld by the explorer's gate"
NOT_ATTEMPTED = "offered, not attempted"
NO_REFUSAL = "no refusal"
SOME_REFUSED = "refused in some"
ALL_REFUSED = "refused in all"
OFFERS_UNKNOWN = "offers unknown"
READINGS = (NEVER_REACHED, WITHHELD, NOT_ATTEMPTED, NO_REFUSAL, SOME_REFUSED, ALL_REFUSED,
            OFFERS_UNKNOWN)
#: One minus the confidence of the bounds.
ALPHA = 0.05


@dataclass(frozen=True)
class SignedLiteral:
    """A literal a precondition could be: `positive` for a precondition, else a negative one."""
    positive: bool
    literal: Predicate


@dataclass(frozen=True)
class ApplicabilityReading:
    """The reading of one literal of a skill, over the calls of the skill in the visited states
    where the literal is false. `written`: the start model has it as a precondition. `attempts`
    and `refused`: n and k. `lower` and `upper`: the 95% bounds of the refusal probability that
    decision 8 gives for the reading, None where it gives none. `alike`: the other literals of the
    skill with the same attempts, which this evidence cannot tell from it."""
    skill: str
    literal: SignedLiteral
    written: bool
    reading: str
    attempts: int = 0
    refused: int = 0
    lower: Optional[float] = None
    upper: Optional[float] = None
    alike: Tuple[SignedLiteral, ...] = ()


def _binomial_tail(k: int, n: int, p: float, step: int) -> float:
    """P(X >= k) for step 1, P(X <= k) for step -1, for X binomial (n, p). Summed from k outward:
    on the side of the mean where the interval is looked for the terms only fall."""
    log = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
           + k * math.log(p) + (n - k) * math.log1p(-p))
    term = total = 1.0
    odds = p / (1 - p)
    i = k
    while 0 <= i + step <= n and term > total * 1e-17:
        term *= (n - i) / (i + 1) * odds if step > 0 else i / (n - i + 1) / odds
        i += step
        total += term
    return math.exp(log) * total


def clopper_pearson(k: int, n: int) -> Tuple[float, float]:
    """The exact two-sided 95% interval of a probability from k of n, 0 < k < n."""
    if not 0 < k < n:
        raise ValueError(f"the two-sided interval needs 0 < k < n, got {k} of {n}")

    def solve(low: float, high: float, step: int) -> float:
        for _ in range(200):                             # the tail is monotone in p
            middle = (low + high) / 2
            if middle in (low, high):
                break
            if (_binomial_tail(k, n, middle, step) < ALPHA / 2) == (step > 0):
                low = middle
            else:
                high = middle
        return (low + high) / 2
    return solve(0.0, k / n, 1), solve(k / n, 1.0, -1)


def refusal_bounds(k: int, n: int) -> Tuple[Optional[float], Optional[float]]:
    """The bounds of decision 8 for a refusal in k of n attempts: one-sided when k is 0 or n."""
    if k == 0:
        return None, 1 - ALPHA ** (1 / n)
    if k == n:
        return ALPHA ** (1 / n), None
    return clopper_pearson(k, n)


def precondition_literals(domain: DomainIR, skill: SkillIR) -> Tuple[SignedLiteral, ...]:
    """Every literal the IR lets a precondition be: an observable predicate over the parameters
    and constants of the right type; in a negative one also the wildcard, which needs no
    parameter or constant of its type."""
    observable = [p for p in domain.predicates if p.observable]
    names = {p.name for p in observable}
    out = [SignedLiteral(True, a) for a in well_typed_atoms(domain, skill)
           if isinstance(a, Predicate) and a.name in names]
    terms = list(zip(skill.parameters, skill.parameter_types))
    terms += [(c.name, c.type) for c in domain.constants if c.name not in skill.parameters]
    for p in observable:
        pools = [[WILDCARD, *(n for n, t in terms if t == want)] for want in p.param_types]
        out += [SignedLiteral(False, Predicate(p.name, args)) for args in itertools.product(*pools)]
    return tuple(out)


def applicability(start: StartModel, evidence: Evidence) -> Tuple[ApplicabilityReading, ...]:
    """The readings of decision 8, per skill and literal. Only states where the explorer's gate was
    consulted count: the pre-states of the attempts."""
    g = Grounding(start.domain, start.problem)
    known = all(isinstance(e, AttemptEpisode) for e in evidence.episodes)
    # the distinct visits (a pre-state with what the gate offered in it) and the distinct attempts
    visits: Dict[Tuple[State, Tuple[str, ...]], int] = {}
    attempts: Dict[str, Counter[Tuple[int, bool]]] = {}
    for episode in evidence.episodes:
        if isinstance(episode, AttemptEpisode) and known:
            for t, offered, refused in zip(episode.transitions, episode.offered,
                                           episode.refused):
                v = visits.setdefault((t.pre, offered), len(visits))
                attempts.setdefault(t.action, Counter())[v, refused] += 1
    offers: Dict[str, int] = {}
    for (_, names), v in visits.items():
        for name in names:
            offers[name] = offers.get(name, 0) | 1 << v
    everywhere = (1 << len(visits)) - 1
    truth: Dict[Tuple[str, Tuple[str, ...]], int] = {}

    def true_in(name: str, args: Tuple[str, ...]) -> int:
        """The visits where some grounding of a literal holds."""
        if (name, args) not in truth:
            truth[name, args] = sum(1 << v for (state, _), v in visits.items()
                                    if g.any_holds(state, name, args))
        return truth[name, args]
    out: List[ApplicabilityReading] = []
    for skill in start.domain.skills:
        calls = [GroundAction(str(skill.name), args)
                 for args in itertools.product(*(g.by_type[t] for t in skill.parameter_types))]
        written = ({SignedLiteral(True, p) for p in skill.preconditions}
                   | {SignedLiteral(False, p) for p in skill.negative_preconditions})
        rows: List[ApplicabilityReading] = []
        sets: Dict[Tuple[Tuple[str, int, bool], ...], List[SignedLiteral]] = {}
        keys: List[Tuple[Tuple[str, int, bool], ...]] = []
        for literal in precondition_literals(start.domain, skill):
            name = str(literal.literal.name)
            reached = offered_there = False
            made: List[Tuple[str, int, bool]] = []
            n = k = 0
            for call in calls if known else ():
                holds = true_in(name, resolve(literal.literal, g.binding(call)))
                false = everywhere & ~holds if literal.positive else holds
                reached |= bool(false)
                offered_there |= bool(false & offers.get(call.name, 0))
                for (v, refused), count in attempts.get(call.name, {}).items():
                    if false >> v & 1:
                        made.append((call.name, v, refused))
                        n, k = n + count, k + count * refused
            reading = (OFFERS_UNKNOWN if not known else NEVER_REACHED if not reached else
                       (NOT_ATTEMPTED if offered_there else WITHHELD) if not n else
                       NO_REFUSAL if not k else ALL_REFUSED if k == n else SOME_REFUSED)
            lower, upper = refusal_bounds(k, n) if n else (None, None)
            key = tuple(sorted(made))
            keys.append(key)
            if made:
                sets.setdefault(key, []).append(literal)
            rows.append(ApplicabilityReading(str(skill.name), literal, literal in written, reading,
                                             n, k, lower, upper))
        out += [replace(row, alike=tuple(x for x in sets.get(key, ()) if x != row.literal))
                for row, key in zip(rows, keys)]
    return tuple(out)


__all__ = [
    "ALL_REFUSED", "ApplicabilityReading", "BIC", "Contexts", "DistributionChange",
    "ElementReport", "EvidenceReport", "Explanation", "InactiveElement", "LABELS", "LIKELIHOOD",
    "LIMIT", "Learned", "MARGINAL", "Measure", "NEVER_REACHED", "NOT_ATTEMPTED",
    "NOT_DISTINGUISHABLE", "NOT_ENOUGH", "NOT_SUPPORTED", "NO_ADDITION", "NO_RECORD", "NO_REFUSAL",
    "NO_REMOVAL", "OFFERS_UNKNOWN", "OTHER_RECORDS", "RATIO", "READINGS", "SELECTIONS",
    "SOME_REFUSED", "SUPPORTED", "SignedLiteral", "Step", "Tie", "UNDECIDED", "WITHHELD",
    "applicability", "clopper_pearson", "element_text", "inactive_elements", "learn",
    "precondition_literals", "refusal_bounds", "report",
]
