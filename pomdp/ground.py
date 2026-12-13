"""Grounding of a declared-domain IR and its problem (ADR T1 decision 5, "State and actions").

Shared by the table compiler (`pomdp.compile`) and the reference evaluator (`pomdp.reference`):
the object universe, the ground action list in its deterministic order, the static facts, the
parameter values and the initial-state support. Everything that EVALUATES a skill lives in those
two modules, separately, so that comparing them is a real check.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, FrozenSet, List, Mapping, Sequence, Tuple

from shared.skill_ir import (
    WILDCARD,
    DomainIR,
    Predicate,
    PredicateDecl,
    Probability,
    ProblemIR,
    SkillIR,
)

#: A ground literal: predicate name and object names.
GroundLiteral = Tuple[str, Tuple[str, ...]]
#: A state: the set of true ground literals of every state predicate (ADR T1 decision 5).
State = FrozenSet[GroundLiteral]


def literal_text(literal: GroundLiteral) -> str:
    name, args = literal
    return f"{name}({','.join(args)})"


def state_text(state: State) -> str:
    """A state's stable name: its true literals, sorted, space-separated; `{}` when empty."""
    return " ".join(sorted(literal_text(lit) for lit in state)) or "{}"


def matches(pattern: Tuple[str, ...], args: Tuple[str, ...]) -> bool:
    """Whether ground `args` match `pattern`, where `WILDCARD` matches any object."""
    return len(pattern) == len(args) and all(p == WILDCARD or p == a for p, a in zip(pattern, args))


@dataclass(frozen=True, order=True)
class GroundAction:
    """One grounding of a skill: the skill name and one object per lifted parameter."""
    skill: str
    args: Tuple[str, ...]

    @property
    def name(self) -> str:
        return f"{self.skill}({','.join(self.args)})"


class Grounding:
    """The finite universe a (domain, problem) pair denotes."""

    def __init__(self, domain: DomainIR, problem: ProblemIR) -> None:
        if domain.is_registry_domain:
            raise ValueError("the POMDP compiler reads declared domains only")
        problem.validate(domain)
        self.domain = domain
        self.problem = problem
        self.objects: Dict[str, str] = {c.name: c.type for c in domain.constants}
        self.objects.update({o.name: o.type for o in problem.objects})
        self.by_type: Dict[str, Tuple[str, ...]] = {
            t: tuple(sorted(n for n, k in self.objects.items() if k == t)) for t in domain.types
        }
        self.predicates: Dict[str, PredicateDecl] = {str(p.name): p for p in domain.predicates}
        self.skills: Dict[str, SkillIR] = {str(s.name): s for s in domain.skills}
        self.parameter_values: Dict[str, Fraction] = {
            p.name: p.effective_value for p in domain.parameters
        }
        init = {_ground(lit) for lit in problem.init}
        #: Observable static literals true at reset; they never change and are not state.
        self.static_facts: FrozenSet[GroundLiteral] = frozenset(
            lit for lit in init if not self.is_state_predicate(lit[0])
        )
        #: Observable fluent literals true at reset.
        self.init_fluents: FrozenSet[GroundLiteral] = frozenset(
            lit for lit in init if self.is_state_predicate(lit[0])
        )
        self.goal: Tuple[GroundLiteral, ...] = tuple(_ground(lit) for lit in problem.goal)
        self.actions: Tuple[GroundAction, ...] = tuple(self._ground_actions())

    # ── vocabulary ────────────────────────────────────────────────────────────────

    def is_state_predicate(self, name: str) -> bool:
        """Fluents (observable or hidden) and hidden statics are state; observable statics are
        not."""
        decl = self.predicates[name]
        return decl.fluent or not decl.observable

    def is_observable(self, name: str) -> bool:
        return self.predicates[name].observable

    def holds(self, state: State, literal: GroundLiteral) -> bool:
        if self.is_state_predicate(literal[0]):
            return literal in state
        return literal in self.static_facts

    def any_holds(self, state: State, name: str, pattern: Tuple[str, ...]) -> bool:
        """Whether some grounding of `name(pattern)` holds (`pattern` may contain wildcards)."""
        pool = state if self.is_state_predicate(name) else self.static_facts
        return any(lit[0] == name and matches(pattern, lit[1]) for lit in pool)

    def all_groundings(self, name: str, pattern: Tuple[str, ...]) -> List[GroundLiteral]:
        """Every ground literal of `name` matching `pattern`, over the typed objects."""
        decl = self.predicates[name]
        choices = [self.by_type[t] if p == WILDCARD else (p,)
                   for p, t in zip(pattern, decl.param_types)]
        return [(name, args) for args in itertools.product(*choices)]

    def probability(self, p: Probability) -> Fraction:
        return self.parameter_values[p] if isinstance(p, str) else p

    def skill_of(self, action: GroundAction) -> SkillIR:
        return self.skills[action.skill]

    def binding(self, action: GroundAction) -> Dict[str, str]:
        return self.skill_of(action).bind_values(action.args)

    def is_goal(self, state: State) -> bool:
        return all(self.holds(state, lit) for lit in self.goal)

    # ── initial state ─────────────────────────────────────────────────────────────

    def initial_support(self) -> List[Tuple[State, Fraction]]:
        """Every assignment of the hidden literals with a prior, with its probability."""
        priors = [(_ground(h.literal), self.probability(h.p)) for h in self.problem.hidden_prior]
        support = []
        for values in itertools.product((True, False), repeat=len(priors)):
            state = set(self.init_fluents)
            weight = Fraction(1)
            for (literal, p), value in zip(priors, values):
                if value:
                    state.add(literal)
                weight *= p if value else 1 - p
            support.append((frozenset(state), weight))
        return support

    # ── actions ───────────────────────────────────────────────────────────────────

    def _ground_actions(self):
        """Skill order, then argument tuples in lexicographic order of object names; a grounding
        is dropped only when one of its STATIC preconditions fails (IR and `init` alone)."""
        for skill in self.domain.skills:
            pools = [self.by_type[t] for t in skill.parameter_types]
            for args in itertools.product(*pools):
                action = GroundAction(str(skill.name), tuple(args))
                if self._static_preconditions_hold(skill, action):
                    yield action

    def _static_preconditions_hold(self, skill: SkillIR, action: GroundAction) -> bool:
        binding = skill.bind_values(action.args)
        for predicate, positive in ([(p, True) for p in skill.preconditions]
                                    + [(p, False) for p in skill.negative_preconditions]):
            name = str(predicate.name)
            if self.is_state_predicate(name):
                continue
            pattern = resolve(predicate, binding)
            if self.any_holds(frozenset(), name, pattern) != positive:
                return False
        return True


def resolve(predicate: Predicate, binding: Mapping[str, str]) -> Tuple[str, ...]:
    """Lifted arguments to objects: a skill parameter shadows a constant; `WILDCARD` stays."""
    return tuple(binding.get(arg, arg) if arg != WILDCARD else WILDCARD for arg in predicate.args)


def _ground(literal: Predicate) -> GroundLiteral:
    return (str(literal.name), tuple(literal.args))


def sorted_states(states: Sequence[State]) -> List[State]:
    """The deterministic state order: by sorted literal text."""
    return sorted(states, key=lambda s: tuple(sorted(literal_text(lit) for lit in s)))
