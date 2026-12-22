"""The candidate patches of one sweep of the structure learner (thesis phase T13; ADR
`docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decision 4).

    well_typed_atoms(domain, skill)     the unsigned atoms a case of the skill may test: every
                                        declared predicate (static and hidden ones included) over
                                        the skill's parameters and the declared constants of the
                                        right type, and `parameter = constant`; no wildcard
    well_typed_effects(domain, skill)   the (outcome, sign, literal) triples an effect may be
    candidates(lineage)                 the patches the learner may propose on the lineage's
                                        document, each a tuple of T12 operations
    activity(cases)                     T12's activity of a decision list (`pomdp.graph`'s
                                        `case_status` and `effective`), computed on bit sets

The patches. On every EXISTING decision list: `split_case`, `narrow_case`, `widen_case`,
`merge_cases`, `remove_case`, `set_distribution`; on every skill: `add_effect`, `remove_effect`,
`remove_precondition`. A split and a new distribution take each declared label, each ordered pair
of labels with each declared parameter, and each unordered pair with one new parameter, prior
Beta(1, 1), whose `add_parameter` comes first in the patch (the other label order is the same
family under theta -> 1 - theta). A parameter whose last use the patch removes, over the cases of
every list and the hidden prior, is removed at the end of the patch.

Not proposed: every other operation of T12; a patch `pomdp.patch.apply` refuses; a patch that
changes nothing; and a patch after which a case or a test is inactive (contradictory, shadowed or
not effective) that was not inactive before it. The cases of a patch keep their identity (a split
makes a new one); a test is an atom of the node, its sign dropped, as in
`pomdp.graph.dependencies`. So an inactive element the document already holds excludes nothing.

Two patches with the same resulting document (a merge is always also a removal) are given once,
the one with the smaller canonical JSON.

Standard library, `shared` and `pomdp` only. The order of the candidates is that of the document
and of its declarations; no set order enters it.
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Dict, FrozenSet, Hashable, Iterator, List, Optional, Sequence, Tuple, Union

from shared.skill_ir import (
    Atom,
    Bernoulli,
    BetaPrior,
    Deterministic,
    Distribution,
    DomainIR,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
    SkillIR,
)

from pomdp.generation import accept, canonical_key
from pomdp.graph import Unsigned, covers, node_id
from pomdp.patch import (
    AddEffect,
    AddParameter,
    Lineage,
    MergeCases,
    NarrowCase,
    Operation,
    RemoveCase,
    RemoveEffect,
    RemoveParameter,
    RemovePrecondition,
    SetDistribution,
    SplitCase,
    WidenCase,
    operation_to_json,
)

#: The prior of a new parameter (ADR T13, decision 3).
NEW_PRIOR = BetaPrior(Fraction(1), Fraction(1))
#: The names of new parameters: this and the smallest positive number not declared.
NEW_PARAMETER = "learned_"

POSSIBLE, SHADOWED, CONTRADICTORY = "possible", "shadowed", "contradictory"


# ── the elements of a model ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class DependencyElement:
    """A dependency: a decision-list node and an atom one of its cases tests, sign dropped."""
    node: str
    atom: Unsigned


@dataclass(frozen=True, slots=True)
class EffectElement:
    """An effect: a skill, an outcome label (the nominal one for a skill without outcomes), a
    sign and a literal."""
    skill: str
    outcome: str
    positive: bool
    literal: Predicate


@dataclass(frozen=True, slots=True)
class PreconditionElement:
    """A written precondition (`positive`) or negative precondition of a skill."""
    skill: str
    positive: bool
    literal: Predicate


Element = Union[DependencyElement, EffectElement, PreconditionElement]


def unsigned(atom: Atom) -> Unsigned:
    """The atom with its sign dropped."""
    return atom if isinstance(atom, ParameterEquals) else atom.predicate


def _arguments(domain: DomainIR, skill: SkillIR) -> List[Tuple[str, str]]:
    """(name, type) of what an argument may name: the parameters, then the constants that no
    parameter shadows, in declaration order."""
    out = list(zip(skill.parameters, skill.parameter_types))
    return out + [(c.name, c.type) for c in domain.constants if c.name not in skill.parameters]


def _literals(domain: DomainIR, skill: SkillIR, fluents_only: bool) -> List[Predicate]:
    names = _arguments(domain, skill)
    out: List[Predicate] = []
    for p in domain.predicates:
        if p.fluent or not fluents_only:
            pools = [[n for n, t in names if t == want] for want in p.param_types]
            out += [Predicate(p.name, args) for args in itertools.product(*pools)]
    return out


def well_typed_atoms(domain: DomainIR, skill: SkillIR) -> Tuple[Unsigned, ...]:
    """The unsigned atoms a case of `skill` may test, in declaration order."""
    out: List[Unsigned] = list(_literals(domain, skill, fluents_only=False))
    out += [ParameterEquals(p, c.name) for p, t in zip(skill.parameters, skill.parameter_types)
            for c in domain.constants if c.type == t]
    return tuple(out)


def outcome_labels(skill: SkillIR) -> Tuple[str, ...]:
    """The declared outcome labels, or the nominal one of a skill that declares none."""
    return tuple(o.label for o in skill.outcomes) or (skill.outcome_label,)


def well_typed_effects(domain: DomainIR, skill: SkillIR) -> Tuple[EffectElement, ...]:
    """The effects `skill` may have: every outcome, both signs, every literal of a fluent
    predicate without a wildcard."""
    literals = _literals(domain, skill, fluents_only=True)
    return tuple(EffectElement(str(skill.name), label, positive, literal)
                 for label in outcome_labels(skill) for literal in literals
                 for positive in (True, False))


def written_effects(skill: SkillIR) -> Tuple[EffectElement, ...]:
    """The effects a skill holds, in written order."""
    groups = ([(o.label, o.effects) for o in skill.outcomes]
              or [(skill.outcome_label, skill.effects)])
    return tuple(EffectElement(str(skill.name), label, e.positive, e.predicate)
                 for label, effects in groups for e in effects)


Case = Tuple[Tuple[Atom, ...], Distribution]


@dataclass(frozen=True)
class DecisionList:
    """A written decision list: its node id, its skill, its channel (None: the outcomes), the
    labels a case may name and the cases."""
    node: str
    skill: str
    channel: Optional[str]
    labels: Tuple[str, ...]
    cases: Tuple[Case, ...]


def decision_lists(domain: DomainIR) -> Tuple[DecisionList, ...]:
    """Every decision list the document writes, in document order."""
    symbols = {ch.name: ch.symbols for ch in domain.observation_channels}
    out = []
    for s in domain.skills:
        name = str(s.name)
        if s.outcome_cases:
            out.append(DecisionList(node_id(name, "outcome"), name, None, outcome_labels(s),
                                    tuple((c.when, c.distribution) for c in s.outcome_cases)))
        for co in s.observation_cases:
            out.append(DecisionList(node_id(name, "observation", co.channel), name, co.channel,
                                    tuple(symbols[co.channel]),
                                    tuple((c.when, c.distribution) for c in co.cases)))
    return tuple(out)


def written_elements(domain: DomainIR) -> FrozenSet[Element]:
    """The dependencies and the effects a model holds (what decision 3 counts; a precondition is
    not one of them)."""
    out: List[Element] = [DependencyElement(d.node, unsigned(a)) for d in decision_lists(domain)
                          for atoms, _ in d.cases for a in atoms]
    for s in domain.skills:
        out += written_effects(s)
    return frozenset(out)


# ── the activity of a decision list ─────────────────────────────────────────────────────────
def activity(cases: Sequence[Tuple[Sequence[Atom], Hashable]]
             ) -> Tuple[Tuple[str, ...], Dict[Unsigned, bool]]:
    """Per case `possible`, `shadowed` or `contradictory`, and per distinct unsigned atom whether
    it is effective: `pomdp.graph.case_status` and `Dependency.effective` of ADR T12, decisions 4
    and 6, over the assignments the node's own atoms allow (a parameter equals at most one
    constant). The second member of a case is anything that is equal for equal distributions.

    An assignment of the m atoms is a bit position of an integer of 2^m bits; bit i of the
    position is the value of atom i. T12 refuses more than 16 atoms; this needs no limit."""
    atoms: List[Unsigned] = list(dict.fromkeys(unsigned(a) for own, _ in cases for a in own))
    everything = (1 << (1 << len(atoms))) - 1
    false = [everything // ((1 << (1 << i)) + 1) for i in range(len(atoms))]
    index = {a: i for i, a in enumerate(atoms)}
    allowed = everything
    equalities = [(i, a.parameter) for i, a in enumerate(atoms) if isinstance(a, ParameterEquals)]
    for (i, p), (j, q) in itertools.combinations(equalities, 2):
        if p == q:
            allowed &= false[i] | false[j]
    left = allowed
    status = []
    results: Dict[Hashable, int] = {}
    for own, distribution in cases:
        holds = allowed
        for a in own:
            f = false[index[unsigned(a)]]
            negative = isinstance(a, LiftedLiteral) and not a.positive
            holds &= f if negative else ~f
        reached = holds & left
        left &= ~holds
        status.append(POSSIBLE if reached else SHADOWED if holds else CONTRADICTORY)
        results[distribution] = results.get(distribution, 0) | reached
    effective = {}
    for i, atom in enumerate(atoms):
        shift = 1 << i
        both = allowed & false[i] & (allowed >> shift)       # both values of the atom allowed
        effective[atom] = any((r ^ (r >> shift)) & both for r in results.values())
    return tuple(status), effective


# ── a candidate ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Candidate:
    """A patch the learner may propose: its operations, the elements the document gains and
    loses by it (an atom another case of the node still tests is not lost), and the node and the
    case id it is about (None for a patch of effects or preconditions; the case a split is made
    from, the case a merge or a removal deletes)."""
    operations: Tuple[Operation, ...]
    adds: Tuple[Element, ...] = ()
    removes: Tuple[Element, ...] = ()
    node: Optional[str] = None
    case: Optional[str] = None

    @cached_property
    def key(self) -> str:
        """The canonical JSON of the operations: the tie order."""
        return canonical_key([operation_to_json(op) for op in self.operations])


def new_parameter(domain: DomainIR) -> str:
    """The name of a parameter a patch of this document creates."""
    declared = {p.name for p in domain.parameters}
    n = 1
    while f"{NEW_PARAMETER}{n}" in declared:
        n += 1
    return f"{NEW_PARAMETER}{n}"


def distributions(labels: Sequence[str], parameters: Sequence[str], fresh: str
                  ) -> Tuple[Distribution, ...]:
    """The distributions a candidate may write over `labels`: one label; an ordered pair with a
    declared parameter; an unordered pair, in declaration order, with the new one."""
    out: List[Distribution] = [Deterministic(x) for x in labels]
    out += [Bernoulli(p, x, y) for x, y in itertools.permutations(labels, 2) for p in parameters]
    out += [Bernoulli(fresh, x, y) for x, y in itertools.combinations(labels, 2)]
    return tuple(out)


class _Uses:
    """How often each parameter is named, and what a patch must add and remove."""

    def __init__(self, hidden: Sequence[str], lists: Sequence[DecisionList], fresh: str) -> None:
        self.fresh = fresh
        self.add = AddParameter(fresh, NEW_PRIOR)
        self.count = Counter(hidden)
        self.count.update(d.p for x in lists for _, d in x.cases
                          if isinstance(d, Bernoulli) and isinstance(d.p, str))

    def wrap(self, operation: Operation, new: Optional[Distribution],
             old: Optional[Distribution]) -> Tuple[Operation, ...]:
        """The patch of `operation`, which writes `new` and deletes `old`."""
        p = new.p if isinstance(new, Bernoulli) else None
        q = old.p if isinstance(old, Bernoulli) else None
        out: Tuple[Operation, ...] = (operation,)
        if p == self.fresh:
            out = (self.add,) + out
        if isinstance(q, str) and q != p and self.count[q] == 1:
            out += (RemoveParameter(q),)
        return out


_OTHER = object()          # a distribution that no case of the list has


class _ListCandidates:
    """The candidates on one decision list."""

    def __init__(self, listed: DecisionList, ids: Tuple[str, ...], atoms: Sequence[Atom],
                 choices: Sequence[Distribution], uses: _Uses) -> None:
        self.x, self.ids, self.atoms, self.choices, self.uses = listed, ids, atoms, choices, uses
        self.cases = listed.cases
        self.held = Counter(a for own, _ in self.cases for a in {unsigned(b) for b in own})
        status, effective = activity(self.cases)
        self.idle_cases = frozenset(i for i, s in enumerate(status) if s != POSSIBLE)
        self.idle_atoms = frozenset(a for a, e in effective.items() if not e)
        present = {d: d for _, d in self.cases}
        self.kinds: List[Hashable] = [present.get(d, _OTHER) for d in choices]

    def admitted(self, cases: Sequence[Tuple[Sequence[Atom], Hashable]],
                 before: Sequence[Optional[int]]) -> bool:
        """No case and no test of `cases` is inactive that was not inactive before the patch;
        `before[i]` is the position the case i had (None for a new one)."""
        status, effective = activity(cases)
        return (all(s == POSSIBLE or before[i] in self.idle_cases for i, s in enumerate(status))
                and all(e or a in self.idle_atoms for a, e in effective.items()))

    def _elements(self, atoms: Sequence[Unsigned]) -> Tuple[Element, ...]:
        return tuple(DependencyElement(self.x.node, a) for a in atoms)

    def candidates(self) -> Iterator[Candidate]:
        node, cases, ids = self.x.node, self.cases, self.ids
        same = list(range(len(cases)))
        for i, (own, old) in enumerate(cases):
            for atom in self.atoms:
                if atom in own:
                    continue
                bare = unsigned(atom)
                adds = () if bare in self.held else self._elements([bare])
                order: List[Optional[int]] = [*same[:i], None, *same[i:]]
                extended = (*own, atom)
                verdict: Dict[Hashable, bool] = {}
                for new, kind in zip(self.choices, self.kinds):
                    ok = verdict.get(kind)
                    if ok is None:
                        ok = verdict[kind] = self.admitted(
                            [*cases[:i], (extended, kind), *cases[i:]], order)
                    if ok:
                        yield Candidate(self.uses.wrap(SplitCase(node, ids[i], atom, new), new,
                                                       None), adds, (), node, ids[i])
                if i + 1 < len(cases) and self.admitted(
                        [*cases[:i], (extended, old), *cases[i + 1:]], same):
                    yield Candidate((NarrowCase(node, ids[i], atom),), adds, (), node, ids[i])
            for atom in dict.fromkeys(own):
                if own.count(atom) > 1:
                    continue                             # `apply` refuses it: held twice
                rest = tuple(a for a in own if a != atom)
                bare = unsigned(atom)
                lost = self.held[bare] == 1 and bare not in {unsigned(a) for a in rest}
                if self.admitted([*cases[:i], (rest, old), *cases[i + 1:]], same):
                    yield Candidate((WidenCase(node, ids[i], atom),), (),
                                    self._elements([bare]) if lost else (), node, ids[i])
            for new in self.choices:
                if new != old and self.admitted([*cases[:i], (own, new), *cases[i + 1:]], same):
                    yield Candidate(self.uses.wrap(SetDistribution(node, ids[i], new), new, old),
                                    (), (), node, ids[i])
        yield from self._removals()

    def _removals(self) -> Iterator[Candidate]:
        """The removals and the merges, one per resulting list."""
        node, cases, ids = self.x.node, self.cases, self.ids
        best: Dict[Tuple[Case, ...], Candidate] = {}
        for i, (own, old) in enumerate(cases):
            rest = (*cases[:i], *cases[i + 1:])
            if not rest or rest[-1][0]:
                continue                                 # no list, or no unconditional last case
            order = [k for k in range(len(cases)) if k != i]
            if not self.admitted(rest, order):
                continue
            lost = [a for a in dict.fromkeys(unsigned(b) for b in own) if self.held[a] == 1]
            made: List[Operation] = [RemoveCase(node, ids[i])]
            if i + 1 < len(cases) and all(a in own for a in cases[i + 1][0]):
                made.append(MergeCases(node, ids[i + 1], ids[i]))
            for operation in made:
                found = Candidate(self.uses.wrap(operation, None, old), (),
                                  self._elements(lost), node, ids[i])
                if rest not in best or found.key < best[rest].key:
                    best[rest] = found
        yield from best.values()


def _skill_candidates(domain: DomainIR, skill: SkillIR) -> Iterator[Candidate]:
    """The candidates on the effects and on the preconditions of a skill."""
    name = str(skill.name)
    held = Counter(written_effects(skill))
    for e in well_typed_effects(domain, skill):
        if e not in held and EffectElement(name, e.outcome, not e.positive, e.literal) not in held:
            yield Candidate((AddEffect(name, e.outcome, e.positive, e.literal),), (e,), ())
    for e, n in held.items():
        if n == 1:
            yield Candidate((RemoveEffect(name, e.outcome, e.positive, e.literal),), (), (e,))
    for positive, literals in ((True, skill.preconditions), (False, skill.negative_preconditions)):
        for literal, n in Counter(literals).items():
            if n == 1:
                yield Candidate((RemovePrecondition(name, positive, literal),), (),
                                (PreconditionElement(name, positive, literal),))


def _signed_atoms(domain: DomainIR, skill: SkillIR) -> Tuple[Atom, ...]:
    """The atoms a candidate may add to a case of the skill: both signs of a literal, and only
    what a declared `depends_on` covers (`apply` refuses the others)."""
    out: List[Atom] = []
    for a in well_typed_atoms(domain, skill):
        if isinstance(a, ParameterEquals):
            out.append(a)
        elif skill.depends_on is None or any(covers(p, a) for p in skill.depends_on):
            out += [LiftedLiteral(a, True), LiftedLiteral(a, False)]
    return tuple(out)


def candidates(lineage: Lineage) -> Iterator[Candidate]:
    """Every patch of decision 4 on the lineage's document, in a fixed order: the decision lists
    in document order (per case its splits and narrowings atom by atom, its widenings, its
    distributions; then the removals of the list), then per skill its effects and
    preconditions."""
    domain, problem = accept(lineage.document(), lineage.stamp)
    lists = decision_lists(domain)
    fresh = new_parameter(domain)
    names = tuple(p.name for p in domain.parameters)
    uses = _Uses([h.p for h in problem.hidden_prior if isinstance(h.p, str)], lists, fresh)
    atoms = {str(s.name): _signed_atoms(domain, s) for s in domain.skills}
    for x in lists:
        yield from _ListCandidates(x, lineage.ids(x.node), atoms[x.skill],
                                   distributions(x.labels, names, fresh), uses).candidates()
    for s in domain.skills:
        yield from _skill_candidates(domain, s)


__all__ = [
    "Candidate", "DecisionList", "DependencyElement", "EffectElement", "Element", "NEW_PARAMETER",
    "NEW_PRIOR", "PreconditionElement", "activity", "candidates", "decision_lists",
    "distributions", "new_parameter", "outcome_labels", "unsigned", "well_typed_atoms",
    "well_typed_effects", "written_effects", "written_elements",
]
