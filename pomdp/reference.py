"""Slow reference evaluator of the declared-domain semantics (ADR T1 decision 5).

It interprets the LIFTED IR at query time, per (state, action), with exact `Fraction`
arithmetic, and shares no evaluation code with the table compiler (`pomdp.compile`); only the
grounding (objects, action list, static facts, initial support) is common. The compiled tables
must reproduce it on every row.

Semantics, for a state s and an action a:

- inapplicable (a precondition fails in s): s' = s, every channel reports its default symbol,
  reward `step`;
- applicable: the first matching outcome case (on s) gives a distribution over outcomes; each
  outcome applies its deletes, then its adds; every channel draws from its first matching
  observation case on s' (a channel the skill does not list reports its default); reward
  `step + skills[a] + goal * P(s' satisfies the goal)`;
- goal states are absorbing: s' = s, default symbols, reward 0.

An observation is the pair (observable fluent literals of s', one symbol per declared channel in
declaration order).
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Dict, FrozenSet, List, Mapping, Sequence, Tuple, TypeVar

from shared.skill_ir import (
    WILDCARD,
    Atom,
    Bernoulli,
    Deterministic,
    Distribution,
    LiftedLiteral,
    ObservationCase,
    OutcomeCase,
    ParameterEquals,
    Predicate,
)

from pomdp.ground import GroundAction, GroundLiteral, Grounding, State, resolve

#: (observable fluent literals of s', channel symbols in declaration order)
Observation = Tuple[FrozenSet[GroundLiteral], Tuple[str, ...]]
#: An entry of an outcome or observation decision list.
CaseT = TypeVar("CaseT", OutcomeCase, ObservationCase)


class ReferenceModel:
    def __init__(self, grounding: Grounding) -> None:
        self.g = grounding
        self.channels = grounding.domain.observation_channels

    # ── atoms ─────────────────────────────────────────────────────────────────────

    def _literal(self, state: State, predicate: Predicate, binding: Mapping[str, str]) -> bool:
        name = str(predicate.name)
        args = resolve(predicate, binding)
        if WILDCARD in args:
            return self.g.any_holds(state, name, args)
        return self.g.holds(state, (name, args))

    def _atom(self, state: State, atom: Atom, binding: Mapping[str, str]) -> bool:
        if isinstance(atom, ParameterEquals):
            return binding[atom.parameter] == atom.constant
        assert isinstance(atom, LiftedLiteral)
        return self._literal(state, atom.predicate, binding) == atom.positive

    def first_case(self, state: State, cases: Sequence[CaseT],
                   binding: Mapping[str, str]) -> CaseT:
        """The first case of a decision list whose `when` holds in `state` (used by the
        parameter fitter, `pomdp.fit`, to find which rule a sample belongs to)."""
        for case in cases:
            if all(self._atom(state, atom, binding) for atom in case.when):
                return case
        raise AssertionError("an outcome decision list ends in an unconditional case")

    def _distribution(self, distribution: Distribution) -> List[Tuple[str, Fraction]]:
        if isinstance(distribution, Deterministic):
            return [(distribution.label, Fraction(1))]
        assert isinstance(distribution, Bernoulli)
        p = self.g.probability(distribution.p)
        return [(distribution.then_label, p), (distribution.else_label, 1 - p)]

    # ── the model ─────────────────────────────────────────────────────────────────

    def applicable(self, state: State, action: GroundAction) -> bool:
        skill = self.g.skill_of(action)
        binding = self.g.binding(action)
        if not all(self._literal(state, p, binding) for p in skill.preconditions):
            return False
        # `not p(*, x)`: no grounding holds; `not p(x)`: the literal is false
        return not any(self._literal(state, p, binding) for p in skill.negative_preconditions)

    def outcomes(self, state: State, action: GroundAction) -> List[Tuple[str, Fraction]]:
        skill = self.g.skill_of(action)
        if not skill.outcomes:
            return [(skill.outcome_label, Fraction(1))]
        if len(skill.outcomes) == 1:
            return [(skill.outcomes[0].label, Fraction(1))]
        binding = self.g.binding(action)
        for case in skill.outcome_cases:
            if all(self._atom(state, atom, binding) for atom in case.when):
                return self._distribution(case.distribution)
        raise AssertionError("an outcome decision list ends in an unconditional case")

    def apply(self, state: State, action: GroundAction, label: str) -> State:
        skill = self.g.skill_of(action)
        binding = self.g.binding(action)
        if skill.outcomes:
            effects = next(o.effects for o in skill.outcomes if o.label == label)
        else:
            effects = skill.effects
        result = set(state)
        for effect in effects:                     # deletes first ...
            if not effect.positive:
                name = str(effect.predicate.name)
                pattern = resolve(effect.predicate, binding)
                result -= set(self.g.all_groundings(name, pattern))
        for effect in effects:                     # ... then adds
            if effect.positive:
                result.add((str(effect.predicate.name), resolve(effect.predicate, binding)))
        return frozenset(result)

    def default_symbols(self) -> Tuple[str, ...]:
        return tuple(ch.default for ch in self.channels)

    def visible(self, state: State) -> FrozenSet[GroundLiteral]:
        return frozenset(lit for lit in state
                         if self.g.is_observable(lit[0]) and self.g.predicates[lit[0]].fluent)

    def symbols(self, action: GroundAction, post: State) -> List[List[Tuple[str, Fraction]]]:
        """Per declared channel, the symbol distribution after an APPLICABLE action."""
        skill = self.g.skill_of(action)
        binding = self.g.binding(action)
        listed = {co.channel: co for co in skill.observation_cases}
        out = []
        for channel in self.channels:
            co = listed.get(channel.name)
            if co is None:
                out.append([(channel.default, Fraction(1))])
                continue
            for case in co.cases:
                if all(self._atom(post, atom, binding) for atom in case.when):
                    out.append(self._distribution(case.distribution))
                    break
        return out

    def step(self, state: State, action: GroundAction) -> Dict[Tuple[State, Observation], Fraction]:
        """The joint distribution P(s', o | s, a)."""
        if self.g.is_goal(state) or not self.applicable(state, action):
            return {(state, (self.visible(state), self.default_symbols())): Fraction(1)}
        joint: Dict[Tuple[State, Observation], Fraction] = defaultdict(Fraction)
        for label, p in self.outcomes(state, action):
            if p == 0:
                continue
            post = self.apply(state, action, label)
            for symbols, q in _product(self.symbols(action, post)):
                joint[(post, (self.visible(post), symbols))] += p * q
        return dict(joint)

    def reward(self, state: State, action: GroundAction) -> Fraction:
        if self.g.is_goal(state):
            return Fraction(0)
        rewards = self.g.problem.rewards
        if not self.applicable(state, action):
            return rewards.step
        arrive = sum((p for label, p in self.outcomes(state, action)
                      if self.g.is_goal(self.apply(state, action, label))), Fraction(0))
        return rewards.step + rewards.skill_reward(action.skill) + rewards.goal * arrive


def _product(per_channel: List[List[Tuple[str, Fraction]]]) -> List[Tuple[Tuple[str, ...], Fraction]]:
    combos: List[Tuple[Tuple[str, ...], Fraction]] = [((), Fraction(1))]
    for options in per_channel:
        combos = [(syms + (s,), p * q) for syms, p in combos for s, q in options if q != 0]
    return combos
