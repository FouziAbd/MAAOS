"""The structure view of a model: its edge set, the scores against a true model, and the
selection among an injection's repairs (ADR `docs/decisions/T11_STRUCTURE_LEARNING.md`,
decisions 1, 2 and 5; thesis phase T11).

Standard library, `shared` and `pomdp` only; no LLM library.

    edge_set(domain, problem, states, actions)
                    the edges (ground action name, target, parent literal) of a model read from
                    its meaning over the literal states `states` and the ground action names
                    `actions`, with the stand-in parameter values (decision 1)
    scores(edges, true_edges), trajectory_scores(injection, final, true_edges)
                    precision, recall, recovered; target and added edges (decision 2)
    selection_score, top_set, changed_edges, select
                    the selection among the final models of one injection (decision 5), pure
                    functions over numbers and edge sets the caller supplies
    pooled_share, quorum
                    a share pooled as sums; a share of a count rounded up (gate G-S item 5)
    written_edges(domain)
                    the written view (Amendment 4): the parent sets of the DBN view
                    (`pomdp.dbn.dbn_view`, ADR T1 decision 5) as triples (skill, `outcome`,
                    literal), (skill, `obs:<channel>`, literal), (skill, `child`, predicate);
                    scored with `scores` and `trajectory_scores` like the edge view

Targets, for one ground action and one state (`ReferenceModel.applicable`, `.outcomes`,
`.apply`, `.symbols`; a goal state is evaluated like any other, no absorption):

- `applicable`: whether the model allows the action (False when it has no such ground action);
- `change:<literal>`: the probability that the call changes the truth of the literal (0 when
  the call is not applicable), for every ground literal of the model's fluent predicates;
- `obs:<channel>`: the channel's symbol distribution with the state read as the state after the
  call, symbols of probability 0 left out (a constant when the model has no such action).

A literal is a parent of a target when it belongs to a minimal set among the sets of literals in
which two states with different target values differ. Every number is an exact `Fraction`.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import (
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from shared.skill_ir import WILDCARD, DomainIR, LiftedLiteral, Predicate, ProblemIR
from shared.versioning import ModelVersion

from pomdp.fit import fitted_domain
from pomdp.ground import GroundAction, GroundLiteral, Grounding, State, literal_text
from pomdp.reference import ReferenceModel
from pomdp.repair import penalty

#: (ground action name, target, parent literal text)
Edge = Tuple[str, str, str]
EdgeSet = FrozenSet[Edge]

APPLICABLE = "applicable"
CHANGE = "change:"
OBSERVATION = "obs:"
#: Decimals of the selection score (decision 5).
SCORE_DECIMALS = 6

_STAND_IN_VERSION = ModelVersion(0, "structure-stand-ins")


# ── decision 1: the stand-in values ─────────────────────────────────────────────────────────
def odd_primes(count: int) -> List[int]:
    """The first `count` odd primes: 3, 5, 7, 11, ..."""
    out: List[int] = []
    n = 3
    while len(out) < count:
        if all(n % p for p in out if p * p <= n):
            out.append(n)
        n += 2
    return out


def stand_in_values(names: Iterable[str]) -> Dict[str, Fraction]:
    """The parameters sorted by name get 1/3, 1/5, 1/7, 1/11, ... (one over the odd primes)."""
    ordered = sorted(set(names))
    return {name: Fraction(1, p) for name, p in zip(ordered, odd_primes(len(ordered)))}


def probability_constants(domain: DomainIR) -> List[str]:
    """Where the skills write a probability as a constant other than 0 or 1 (outcome and
    observation cases): such a value gets no stand-in, so decision 1's equality rule fails."""
    out = []
    for skill in domain.skills:
        places = [("outcome case", i, c.distribution) for i, c in enumerate(skill.outcome_cases)]
        places += [(f"observation case of {co.channel}", i, c.distribution)
                   for co in skill.observation_cases for i, c in enumerate(co.cases)]
        for where, i, dist in places:
            p = getattr(dist, "p", None)
            if isinstance(p, Fraction) and p not in (0, 1):
                out.append(f"{skill.name}: {where} {i}: p = {p}")
    return out


def stand_in_domain(domain: DomainIR) -> DomainIR:
    """`domain` with every parameter valued by its stand-in; declared values are not read.
    Raises `ValueError` when a skill writes a probability as a constant (other than 0 or 1)."""
    constants = probability_constants(domain)
    if constants:
        raise ValueError("the structure view needs named parameters, not probability constants: "
                         + "; ".join(constants))
    values = stand_in_values(p.name for p in domain.parameters)
    return fitted_domain(domain, values, _STAND_IN_VERSION)


# ── decision 1: the edge set ────────────────────────────────────────────────────────────────
Value = Hashable


class _View:
    """The target values of one model, per ground action name and state."""

    def __init__(self, domain: DomainIR, problem: ProblemIR) -> None:
        self.g = Grounding(stand_in_domain(domain), problem)
        self.m = ReferenceModel(self.g)
        self.actions: Dict[str, GroundAction] = {a.name: a for a in self.g.actions}
        literals: List[GroundLiteral] = []
        for decl in self.g.domain.predicates:
            if decl.fluent:
                literals += self.g.all_groundings(str(decl.name), (WILDCARD,) * len(decl.param_types))
        self.literals: Tuple[GroundLiteral, ...] = tuple(sorted(set(literals)))
        self.channels: Tuple[str, ...] = tuple(c.name for c in self.m.channels)

    def targets(self) -> List[str]:
        return ([APPLICABLE] + [CHANGE + literal_text(lit) for lit in self.literals]
                + [OBSERVATION + c for c in self.channels])

    def values(self, state: State, name: str) -> Dict[str, Value]:
        """Every target's value for the ground action `name` in `state`."""
        action = self.actions.get(name)
        out: Dict[str, Value] = {}
        applicable = action is not None and self.m.applicable(state, action)
        out[APPLICABLE] = applicable
        changes: Dict[GroundLiteral, Fraction] = defaultdict(Fraction)
        if applicable:
            assert action is not None
            for label, p in self.m.outcomes(state, action):
                if p == 0:
                    continue
                post = self.m.apply(state, action, label)
                for lit in self.literals:
                    if (lit in state) != (lit in post):
                        changes[lit] += p
        for lit in self.literals:
            out[CHANGE + literal_text(lit)] = changes.get(lit, Fraction(0))
        if action is None:
            for c in self.channels:
                out[OBSERVATION + c] = None
        else:
            per_channel = self.m.symbols(action, state)
            if len(per_channel) != len(self.channels):
                raise ValueError(f"{name}: an observation decision list has no matching case")
            for c, options in zip(self.channels, per_channel):
                merged: Dict[str, Fraction] = defaultdict(Fraction)
                for symbol, q in options:
                    merged[symbol] += q
                out[OBSERVATION + c] = tuple(sorted((s, q) for s, q in merged.items() if q != 0))
        return out


def minimal_sets(sets: Iterable[FrozenSet[str]]) -> List[FrozenSet[str]]:
    """The sets of the collection that contain no other set of it strictly."""
    distinct = set(sets)
    return sorted((s for s in distinct if not any(t < s for t in distinct)), key=sorted)


def parents(values: Sequence[Value], literals: Sequence[FrozenSet[str]]) -> FrozenSet[str]:
    """The literals of the minimal difference sets over the pairs whose values differ;
    `values[i]` and `literals[i]` belong to the same state."""
    differences: Set[FrozenSet[str]] = set()
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[i] != values[j]:
                differences.add(literals[i] ^ literals[j])
    return frozenset(lit for s in minimal_sets(differences) for lit in s)


def edge_set(domain: DomainIR, problem: ProblemIR, states: Sequence[State],
             actions: Sequence[str]) -> EdgeSet:
    """The edges of a model over the literal states `states` and the ground action names
    `actions` (ADR T11, decision 1)."""
    view = _View(domain, problem)
    texts = [frozenset(literal_text(lit) for lit in s) for s in states]
    out: Set[Edge] = set()
    for name in actions:
        rows = [view.values(s, name) for s in states]
        for target in view.targets():
            for parent in parents([r[target] for r in rows], texts):
                out.add((name, target, parent))
    return frozenset(out)


def sorted_edges(edges: Iterable[Edge]) -> List[Edge]:
    return sorted(edges)


def is_applicability(edge: Edge) -> bool:
    return edge[1] == APPLICABLE


def applicability_edges(edges: Iterable[Edge]) -> List[Edge]:
    """The edges whose target is `applicable`, sorted."""
    return sorted(e for e in edges if is_applicability(e))


# ── decision 2: scores ──────────────────────────────────────────────────────────────────────
def _share(part: int, whole: int) -> Optional[Fraction]:
    return Fraction(part, whole) if whole else None


@dataclass(frozen=True)
class Scores:
    """A model's edges against the true model's."""
    edges: int
    true_edges: int
    precision: Optional[Fraction]
    recall: Optional[Fraction]
    missing: Tuple[Edge, ...]
    extra: Tuple[Edge, ...]
    recovered: bool

    @property
    def missing_applicability(self) -> Tuple[Edge, ...]:
        return tuple(applicability_edges(self.missing))


def scores(edges: EdgeSet, true_edges: EdgeSet) -> Scores:
    both = edges & true_edges
    return Scores(len(edges), len(true_edges), _share(len(both), len(edges)),
                  _share(len(both), len(true_edges)), tuple(sorted(true_edges - edges)),
                  tuple(sorted(edges - true_edges)), edges == true_edges)


@dataclass(frozen=True)
class TrajectoryScores:
    """A final model against its injection and the true model. `target_recall`: the share of
    the target edges that were added (None without target edges); `added_precision`: the share
    of the added edges that are true (None when nothing was added: "no change")."""
    target: Tuple[Edge, ...]
    added: Tuple[Edge, ...]
    removed: Tuple[Edge, ...]
    target_recall: Optional[Fraction]
    added_precision: Optional[Fraction]
    missing_applicability: Tuple[Edge, ...]
    recovered: bool


def trajectory_scores(injection: EdgeSet, final: EdgeSet, true_edges: EdgeSet
                      ) -> TrajectoryScores:
    target = true_edges - injection
    added = final - injection
    removed = injection - final
    return TrajectoryScores(
        tuple(sorted(target)), tuple(sorted(added)), tuple(sorted(removed)),
        _share(len(target & added), len(target)), _share(len(added & true_edges), len(added)),
        tuple(applicability_edges(true_edges - final)), final == true_edges)


# ── decision 5: selection ───────────────────────────────────────────────────────────────────
def pooled_share(parts: Iterable[Tuple[int, int]]) -> Optional[Fraction]:
    """A share pooled as sums: the sum of the parts over the sum of the wholes of the
    (part, whole) pairs; None when the wholes sum to 0."""
    pairs = list(parts)
    return _share(sum(p for p, _ in pairs), sum(w for _, w in pairs))


def quorum(count: int, share: Fraction) -> int:
    """The smallest whole number at least `share * count` (a share of a count, rounded up)."""
    return -(-share.numerator * count // share.denominator)


def selection_score(log_likelihood: float, k: int, n: int) -> float:
    """`LL - 1/2 k ln n` (`pomdp.repair.penalty` from 0 parameters), rounded to 6 decimals."""
    return round(log_likelihood - penalty(0, k, n), SCORE_DECIMALS)


def top_set(scores_by_sample: Mapping[int, float]) -> Tuple[int, ...]:
    """The samples with the highest score, sorted."""
    if not scores_by_sample:
        return ()
    best = max(scores_by_sample.values())
    return tuple(sorted(s for s, v in scores_by_sample.items() if v == best))


def changed_edges(injection: EdgeSet, final: EdgeSet) -> int:
    """Edges added plus edges removed."""
    return len(injection ^ final)


def select(scores_by_sample: Mapping[int, float], changed: Mapping[int, int]) -> Optional[int]:
    """In the top set, the sample with the fewest changed edges, then the lowest sample."""
    top = top_set(scores_by_sample)
    if not top:
        return None
    return min(top, key=lambda s: (changed[s], s))


# ── Amendment 4: the written view ───────────────────────────────────────────────────────────
#: The targets of a written edge besides `obs:<channel>`.
OUTCOME = "outcome"
CHILD = "child"


def _written(predicate: Predicate) -> str:
    """A literal as written, sign dropped: `pomdp.dbn`'s text of a positive literal."""
    return f"{predicate.name}({','.join(predicate.args)})"


def written_edges(domain: DomainIR) -> EdgeSet:
    """The written edges of a model (ADR T11, Amendment 4), from the IR fields that
    `pomdp.dbn.dbn_view` reads: (skill, `outcome`, literal) for every literal of the
    preconditions, the negative preconditions and the outcome cases' conditions; (skill,
    `obs:<channel>`, literal) for every literal of the channel's case conditions; (skill,
    `child`, predicate) for every predicate an effect touches. The sign of a literal is dropped
    and parameter equalities are not counted. A default test checks the set against
    `dbn_view`'s atoms."""
    out: Set[Edge] = set()
    for skill in domain.skills:
        name = str(skill.name)
        written = list(skill.preconditions) + list(skill.negative_preconditions)
        written += [a.predicate for case in skill.outcome_cases for a in case.when
                    if isinstance(a, LiftedLiteral)]
        out.update((name, OUTCOME, _written(p)) for p in written)
        for co in skill.observation_cases:
            out.update((name, OBSERVATION + co.channel, _written(a.predicate))
                       for case in co.cases for a in case.when if isinstance(a, LiftedLiteral))
        out.update((name, CHILD, str(e.predicate.name))
                   for _, effects in skill._effect_groups() for e in effects)
    return frozenset(out)


__all__ = [
    "APPLICABLE", "CHANGE", "CHILD", "Edge", "EdgeSet", "OBSERVATION", "OUTCOME",
    "SCORE_DECIMALS", "Scores",
    "TrajectoryScores", "applicability_edges", "changed_edges", "edge_set", "is_applicability",
    "minimal_sets", "odd_primes", "parents", "pooled_share", "probability_constants", "quorum",
    "scores", "select",
    "selection_score",
    "sorted_edges", "stand_in_domain", "stand_in_values", "top_set", "trajectory_scores",
    "written_edges",
]
