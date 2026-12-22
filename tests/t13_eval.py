"""Phase T13 evaluation: what is compared with the truth (not a test module).

ADR `docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decision 11. It reads the true model
and shares no code with the learner: nothing here imports `pomdp.score`, `pomdp.candidates` or
`pomdp.learn`. This file holds the exact family equivalence and the prior equivalence of two
written documents; the measures of the runs are added to it by a later subtask.

    family_table(document, states)   the full table of a document as functions of its parameters
    compare_families(true, other)    `FamilyComparison`: family-equivalent or the first
                                     difference, the matching, prior-equivalent

The table. For every reachable state of the TRUE model and every well-typed ground call: whether
the call is applicable, and for an applicable call in a state that is not a goal the joint of next
state and symbols; and the initial distribution. An entry that is absent is zero for every value
of the parameters.

Why an entry is a monomial with coefficient 1. By G3 every probability names a parameter, and a
case gives one label, or two different labels with probabilities p and 1 - p. An entry (s', o) of
the joint is the sum, over the labels whose effects give s', of the label's probability, times the
probability of each channel's symbol given s' and the call. The channel factors do not depend on
the label, so they come out of the sum; two different symbols never fall into one entry, so each
is p, 1 - p or 1. The sum over the labels has one term, p or 1 - p or 1, or both terms of one case,
p + (1 - p) = 1. So the entry is a product of powers of p and 1 - p. `family_table` builds it that
way, and the tests compare it with the reference evaluator at rational values. The initial
distribution is a product over the hidden prior.
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, FrozenSet, Hashable, List, Mapping, Optional, Sequence, Tuple

from pomdp.generation import accept, canonical_key, interface_of
from pomdp.ground import GroundAction, Grounding, State, state_text
from pomdp.patch import LOAD_STAMP
from pomdp.reference import ReferenceModel
from shared.skill_ir import Bernoulli, Deterministic, Distribution

#: A product of powers: (parameter, exponent of p, exponent of 1 - p), sorted by name.
Monomial = Tuple[Tuple[str, int, int], ...]
ONE: Monomial = ()

INITIAL, APPLICABLE, JOINT = "initial", "applicable", "joint"
#: The keys of an entry: ("initial", state) or ("joint", state, call, next state, symbols).
Entry = Tuple[Hashable, ...]


def times(x: Monomial, y: Monomial) -> Monomial:
    out: Dict[str, List[int]] = {}
    for name, u, v in x + y:
        pair = out.setdefault(name, [0, 0])
        pair[0] += u
        pair[1] += v
    return tuple((name, u, v) for name, (u, v) in sorted(out.items()))


def _branches(distribution: Distribution) -> List[Tuple[str, Monomial]]:
    if isinstance(distribution, Deterministic):
        return [(distribution.label, ONE)]
    assert isinstance(distribution, Bernoulli) and isinstance(distribution.p, str)     # G3
    return [(distribution.then_label, ((distribution.p, 1, 0),)),
            (distribution.else_label, ((distribution.p, 0, 1),))]


@dataclass(frozen=True)
class FamilyTable:
    """The table of a document over a set of states: the applicable (state, call) pairs and the
    entries that are not zero, each a monomial."""
    applicable: FrozenSet[Tuple[State, str]]
    entries: Mapping[Entry, Monomial]
    priors: Mapping[str, Tuple[Fraction, Fraction]]


def typed_calls(g: Grounding) -> List[GroundAction]:
    """Every well-typed call of the interface; `g.actions` lacks those a static precondition of
    the document excludes."""
    return [GroundAction(str(s.name), args) for s in g.domain.skills
            for args in itertools.product(*(g.by_type[t] for t in s.parameter_types))]


def family_table(document: Mapping[str, Any], states: Sequence[State]) -> FamilyTable:
    domain, problem = accept(document, LOAD_STAMP)
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    entries: Dict[Entry, Monomial] = {}
    literals = [(str(h.literal.name), tuple(h.literal.args)) for h in problem.hidden_prior]
    for held in itertools.product((True, False), repeat=len(literals)):
        weight = ONE
        for h, yes in zip(problem.hidden_prior, held):
            assert isinstance(h.p, str)                                                # G3
            weight = times(weight, ((h.p, int(yes), int(not yes)),))
        state = g.init_fluents | {x for x, yes in zip(literals, held) if yes}
        entries[INITIAL, state] = weight
    applicable = set()
    for state, action in itertools.product(states, typed_calls(g)):
        if not m.applicable(state, action):
            continue
        applicable.add((state, action.name))
        if g.is_goal(state):
            continue                                          # absorbing: no call is executed
        skill, binding = g.skill_of(action), g.binding(action)
        labels = (_branches(m.first_case(state, skill.outcome_cases, binding).distribution)
                  if skill.outcome_cases else
                  [(skill.outcomes[0].label if skill.outcomes else skill.outcome_label, ONE)])
        outcomes: Dict[State, Monomial] = {}
        for label, p in labels:
            post = m.apply(state, action, label)
            outcomes[post] = ONE if post in outcomes else p             # p + (1 - p) = 1
        listed = {c.channel: c.cases for c in skill.observation_cases}
        for post, p in outcomes.items():
            channels = [_branches(m.first_case(post, listed[c.name], binding).distribution)
                        if c.name in listed else [(c.default, ONE)] for c in m.channels]
            for symbols in itertools.product(*channels):
                weight = p
                for _, q in symbols:
                    weight = times(weight, q)
                key = (JOINT, state, action.name, post, tuple(s for s, _ in symbols))
                entries[key] = weight
    return FamilyTable(frozenset(applicable), entries,
                       {p.name: (p.prior.a, p.prior.b) for p in domain.parameters})


def reachable_states(document: Mapping[str, Any]) -> Tuple[State, ...]:
    """The states a document reaches with positive probability, from its initial support, sorted by
    text. A parameter lies strictly between 0 and 1, so its value does not matter."""
    g = Grounding(*accept(document, LOAD_STAMP))
    m = ReferenceModel(g)
    found = {s for s, _ in g.initial_support()}
    left = list(found)
    while left:
        state = left.pop()
        for action in g.actions:
            for post, _ in m.step(state, action):
                if post not in found:
                    found.add(post)
                    left.append(post)
    return tuple(sorted(found, key=state_text))


@dataclass(frozen=True)
class FamilyComparison:
    """Whether two documents are family-equivalent and prior-equivalent. `matching` holds
    (parameter of the first, parameter of the second, reversed) for the parameters that occur in
    an entry, None when the families differ; it respects the priors when one matching does.
    `difference` names the first difference, "" when there is none."""
    family: bool
    priors: bool
    matching: Optional[Tuple[Tuple[str, str, bool], ...]]
    difference: str


#: A parameter's exponents over the entries it occurs in.
_Use = FrozenSet[Tuple[Entry, int, int]]


@dataclass(frozen=True)
class _Oriented:
    """A parameter the way round its use fixes: `key` is equal for two parameters exactly when
    they can be matched; `way` is False when the parameter is written the first way round of its
    key; `free` when both ways are the same; `prior` is the prior that way round."""
    name: str
    key: FrozenSet[_Use]
    way: bool
    free: bool
    prior: Tuple[Fraction, Fraction]


def _oriented(table: FamilyTable, order: Dict[FrozenSet[_Use], _Use]) -> List[_Oriented]:
    """Every parameter that occurs in an entry. `order` remembers, for the two tables together,
    which of the two uses of a key counts as the first."""
    uses: Dict[str, List[Tuple[Entry, int, int]]] = {}
    for entry, monomial in table.entries.items():
        for name, u, v in monomial:
            uses.setdefault(name, []).append((entry, u, v))
    out = []
    for name in sorted(uses):
        use = frozenset(uses[name])
        other = frozenset((e, v, u) for e, u, v in uses[name])
        key = frozenset({use, other})
        way = order.setdefault(key, use) != use
        a, b = table.priors[name]
        free = use == other
        prior = (min(a, b), max(a, b)) if free else (b, a) if way else (a, b)
        out.append(_Oriented(name, key, way, free, prior))
    return out


def _first_difference(x: FamilyTable, y: FamilyTable) -> str:
    """The first applicability or zero entry the tables differ in, by text."""
    def text(state: Any) -> str:
        return state_text(state)
    for (state, call) in sorted(x.applicable ^ y.applicable, key=lambda p: (text(p[0]), p[1])):
        which = "first" if (state, call) in x.applicable else "second"
        return f"applicable: {call} in {text(state)} only in the {which}"
    odd = [k for k in x.entries.keys() ^ y.entries.keys()]
    names = sorted(" ".join(text(p) if isinstance(p, frozenset) else str(p) for p in k)
                   + (" is zero in the second" if k in x.entries else " is zero in the first")
                   for k in odd)
    return names[0] if names else ""


def compare_tables(x: FamilyTable, y: FamilyTable) -> FamilyComparison:
    """Family equivalence of two tables over the same states. The entries that are zero must be the
    same. Then two monomials with coefficient 1 are the same function under a one-to-one matching
    exactly when the exponents of every matched pair are equal, so the tables are the same function
    under a matching exactly when every matched pair has the same use, one of them reversed where
    the matching reverses it."""
    difference = _first_difference(x, y)
    if difference:
        return FamilyComparison(False, False, None, difference)
    order: Dict[FrozenSet[_Use], _Use] = {}
    mine, other = _oriented(x, order), _oriented(y, order)
    counts, others = Counter(p.key for p in mine), Counter(p.key for p in other)
    if counts != others:
        lone = sorted({p.name for p in mine if counts[p.key] != others[p.key]}
                      | {p.name for p in other if counts[p.key] != others[p.key]})
        return FamilyComparison(False, False, None, f"parameters: no matching for {lone}")
    index = {key: i for i, key in enumerate(order)}

    def rank(p: _Oriented) -> Tuple[int, Tuple[Fraction, Fraction], str]:
        return (index[p.key], p.prior, p.name)
    pairs = list(zip(sorted(mine, key=rank), sorted(other, key=rank)))
    # Matched in the order of the priors, two groups have equal priors when any matching does.
    priors = all(p.prior == q.prior for p, q in pairs)
    matching = []
    for p, q in pairs:
        reverse = p.way != q.way
        if p.free:                           # both ways hold: the way round that fits the priors
            reverse = x.priors[p.name] != y.priors[q.name]
        matching.append((p.name, q.name, reverse))
    return FamilyComparison(True, priors, tuple(sorted(matching)), "")


def compare_families(true: Mapping[str, Any], other: Mapping[str, Any]) -> FamilyComparison:
    """Decision 11 on two documents of one interface, over the reachable states of the first."""
    if canonical_key(interface_of(*accept(true, LOAD_STAMP))) != canonical_key(
            interface_of(*accept(other, LOAD_STAMP))):
        raise ValueError("the two documents are not of one interface")
    states = reachable_states(true)
    return compare_tables(family_table(true, states), family_table(other, states))
