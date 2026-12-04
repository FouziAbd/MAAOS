"""The derived DBN view of a declared domain (ADR T1 decision 5). A function of the IR, never
stored.

Per skill: the outcome's parents are the literals and equalities in its outcome cases and
preconditions; its children are the predicates its effects touch; the observation parents are
the literals in its observation cases, read on the post state. Observation cases read only s'
and the action by construction, and effects may change only fluents, so a two-slice model built
from these rules has no intra-slice edges between state variables and is acyclic by
construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from shared.skill_ir import WILDCARD, DomainIR, LiftedLiteral, ParameterEquals, Predicate


@dataclass(frozen=True)
class SkillDBN:
    skill: str
    outcome_parents: Tuple[str, ...]
    children: Tuple[str, ...]
    observation_parents: Tuple[Tuple[str, Tuple[str, ...]], ...]   # (channel, literals)


def _text(predicate: Predicate, positive: bool = True) -> str:
    return f"{'' if positive else 'not '}{predicate.name}({','.join(predicate.args)})"


def _atoms(when) -> Tuple[str, ...]:
    out = []
    for atom in when:
        if isinstance(atom, ParameterEquals):
            out.append(f"{atom.parameter} = {atom.constant}")
        else:
            assert isinstance(atom, LiftedLiteral)
            out.append(_text(atom.predicate, atom.positive))
    return tuple(out)


def dbn_view(domain: DomainIR) -> Tuple[SkillDBN, ...]:
    view = []
    for skill in domain.skills:
        parents = [_text(p) for p in skill.preconditions]
        parents += [_text(p, False) for p in skill.negative_preconditions]
        for case in skill.outcome_cases:
            parents += _atoms(case.when)
        children = sorted({str(e.predicate.name) for _, effects in skill._effect_groups()
                           for e in effects})
        observation = tuple(
            (co.channel, tuple(dict.fromkeys(a for case in co.cases for a in _atoms(case.when))))
            for co in skill.observation_cases
        )
        view.append(SkillDBN(str(skill.name), tuple(dict.fromkeys(parents)), tuple(children),
                             observation))
    return tuple(view)


def check_dbn(domain: DomainIR) -> None:
    """Raise `ValueError` unless the DBN view's three rules hold."""
    decls = {str(p.name): p for p in domain.predicates}
    for skill in domain.skills:
        for p in tuple(skill.preconditions) + tuple(skill.negative_preconditions):
            if not decls[str(p.name)].observable:
                raise ValueError(f"{skill.name}: hidden predicate {p.name} in a precondition")
        for where, effects in skill._effect_groups():
            if not all(decls[str(e.predicate.name)].fluent for e in effects):
                raise ValueError(f"{skill.name} {where}: an effect changes a static predicate")
            added = {(str(e.predicate.name), e.predicate.args) for e in effects if e.positive}
            # A wildcard delete followed by an add is the "move" pattern, which the
            # deletes-then-adds order defines; an explicit delete of the same literal is not.
            deleted = {(str(e.predicate.name), e.predicate.args) for e in effects
                       if not e.positive and WILDCARD not in e.predicate.args}
            both = added & deleted
            if both:
                raise ValueError(f"{skill.name} {where}: literal both added and deleted: "
                                 f"{sorted(both)}")
