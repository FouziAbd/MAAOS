"""The exact score of a model on execution records (thesis phase T13; ADR
`docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decisions 1 to 3 and 6).

    AttemptEpisode          an episode with, per attempt, the offered calls and the refused flag
    start_model(document)   the start model of a run, checked against the grammar (`StartModel`)
    Evidence(start, episodes)
                            the records of an evidence set, checked against the interface: equal
                            initial states and equal steps are one record with a multiplicity
    Scorer(start, evidence, lineage)
                            the statistics of the lineage's document; `current` is its score,
                            `score(operations)` the score of the document a candidate patch of
                            `pomdp.candidates` gives, without applying the patch
    score_document(start, evidence, document)
    Score                   contradicted records with their kinds, unidentified records, pooled
                            exponents, signatures, marginal likelihood, weight
    better, weight_order    the order of decision 3
    maximum_log_likelihood, likelihood_score, bic_score
                            the selection scores of the two baseline searches

The likelihood (decision 2). A record is an episode's initial state or an executed step. Its
probability under a model is 0 for every value of the parameters (the record is CONTRADICTED, and
its kind is the fitter's, `pomdp.fit.REASON_KINDS`), or a product of powers of the parameters and
of their complements with coefficient 1. A contradicted record contributes no exponent at all,
also not those of its factors that are fine on their own. (U, V) of a parameter are its exponents
summed over every site that names it: outcome cases, observation cases, the hidden prior, either
label order. The marginal likelihood is the product over the parameters of the rising factorials
(a)_U (b)_V / (a + b)_(U + V), an exact rational.

An action that is a well-typed call of the interface but not an action of a model (a static
precondition fails: `pomdp.ground.Grounding` drops the grounding) is contradicted by that model,
kind `unknown_action`: a candidate that removes the precondition explains it. A call of no skill,
or with an argument that is not an object of the right type, is a record of another interface and
is refused.

The weight (decision 3) is the marginal likelihood times 1/A for every element the model holds
and the start model does not. Two readings are fixed here. An added DEPENDENCY is an element
(node, unsigned atom) present in the model and absent in the start model, counted once however
many cases test it; its A is the number of unsigned well-typed atoms of that skill
(`pomdp.candidates.well_typed_atoms`). An added EFFECT is a (skill, outcome, sign, literal); its
A is the number of well-typed (outcome, sign, literal) triples of that skill
(`pomdp.candidates.well_typed_effects`). An element of the start model costs nothing, its removal
gains nothing, and a new parameter has its prior and no other cost.

Sets of records are bit masks: bit r stands for `Evidence.records[r]`. Every factor of a record
(applicability, the outcome, one per channel) gives the mask of the records it makes impossible;
the contradicted records are their union.

Standard library, `shared` and `pomdp` only. Nothing here reads the refused flag or the offered
calls; they are kept in `Evidence.episodes`. No number depends on the order of a set.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from shared.skill_ir import (
    WILDCARD,
    Atom,
    Bernoulli,
    BetaPrior,
    Deterministic,
    Distribution,
    DomainIR,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
    ProblemIR,
)

from pomdp.candidates import (
    DependencyElement,
    EffectElement,
    Element,
    decision_lists,
    unsigned,
    well_typed_atoms,
    well_typed_effects,
    written_effects,
    written_elements,
)
from pomdp.compile import observation_text
from pomdp.fit import (
    GOAL_STATE,
    INITIAL_STATE,
    NO_OBSERVATION,
    NO_OUTCOME,
    NOT_APPLICABLE,
    UNKNOWN_ACTION,
    Episode,
    Transition,
)
from pomdp.generation import accept, canonical_key, generation_problems, interface_of, rule_problems
from pomdp.graph import Unsigned
from pomdp.ground import (
    GroundAction,
    GroundLiteral,
    Grounding,
    State,
    matches,
    resolve,
    state_text,
)
from pomdp.patch import (
    LOAD_STAMP,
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
    open_lineage,
)
from pomdp.reference import ReferenceModel
from pomdp.structure import SCORE_DECIMALS, selection_score


# ── refusals ────────────────────────────────────────────────────────────────────────────────
class ScoreError(ValueError):
    """What the learner refuses to score."""


class GrammarRefused(ScoreError):
    """A document outside the grammar of decision 2 (the IR's rules, G1 to G3)."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = tuple(problems)


UNKNOWN_LITERAL = "unknown_literal"
UNKNOWN_OBSERVATION = "unknown_observation"


class RecordRefused(ScoreError):
    """A record of another interface: its `kind` (`unknown_action`, `unknown_literal`,
    `unknown_observation`), its episode and its step (None for the initial state)."""

    def __init__(self, kind: str, episode: int, step: Optional[int], message: str) -> None:
        super().__init__(f"{kind} (episode {episode}, step {step}): {message}")
        self.kind, self.episode, self.step = kind, episode, step


class InterfaceMismatch(ScoreError):
    """An evidence set, a start model and a lineage that are not of one interface."""


class UnsupportedPatch(ScoreError):
    """A patch that is not of the forms `pomdp.candidates` gives."""


# ── the evidence (decision 1) ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AttemptEpisode(Episode):
    """An episode of attempts. Beside each transition: the names of the calls the explorer's
    gate offered in its pre-state, and whether the backend refused the call before any
    transition. There is no field for a status, a failure class or a detail text."""
    offered: Tuple[Tuple[str, ...], ...]
    refused: Tuple[bool, ...]

    def __post_init__(self) -> None:
        if not len(self.offered) == len(self.refused) == len(self.transitions):
            raise ValueError(f"{len(self.transitions)} transitions, {len(self.offered)} offers "
                             f"and {len(self.refused)} flags")
        if not all(isinstance(r, bool) for r in self.refused):
            raise ValueError("the refused flag is a bool")


@dataclass(frozen=True)
class StartModel:
    """The committed model a run starts from: what the weight is relative to, and the interface
    every candidate shares."""
    domain: DomainIR
    problem: ProblemIR
    interface: str                               # canonical JSON
    elements: FrozenSet[Element]                 # its dependencies and effects
    atoms: Mapping[str, int]                     # skill -> A of an added dependency
    effects: Mapping[str, int]                   # skill -> A of an added effect


def start_model(document: Mapping[str, Any]) -> StartModel:
    """The start model of a written document; `GrammarRefused` outside the grammar."""
    problems = rule_problems(document) + generation_problems(document)
    if problems:
        raise GrammarRefused(problems)
    try:
        domain, problem = accept(document, LOAD_STAMP)
    except Exception as e:                       # whatever the IR raises is its verdict
        raise GrammarRefused([f"{type(e).__name__}: {e}"]) from None
    return StartModel(
        domain, problem, canonical_key(interface_of(domain, problem)), written_elements(domain),
        {str(s.name): len(well_typed_atoms(domain, s)) for s in domain.skills},
        {str(s.name): len(well_typed_effects(domain, s)) for s in domain.skills})


class _Step(NamedTuple):
    bit: int
    pre: State
    post: State
    binding: Dict[str, str]


#: A record: an episode's initial state or an executed step.
Record = Union[State, Transition]


class Evidence:
    """The records of an evidence set. `records` holds the distinct ones, the initial states
    first, each part sorted by its text; `multiplicity[r]` says how often record r occurs;
    `episodes` are the episodes as given. The masks a model's factors are made of depend on the
    interface only: they are remembered here and serve every model of the interface."""

    def __init__(self, start: StartModel, episodes: Iterable[Episode]) -> None:
        self.interface = start.interface
        self.episodes: Tuple[Episode, ...] = tuple(episodes)
        self._g = Grounding(start.domain, start.problem)
        self._literals = frozenset(
            literal for name, decl in self._g.predicates.items()
            if self._g.is_state_predicate(name)
            for literal in self._g.all_groundings(name, (WILDCARD,) * len(decl.param_types)))
        self._calls: Dict[str, GroundAction] = {}
        for skill in start.domain.skills:
            for args in itertools.product(*(self._g.by_type[t] for t in skill.parameter_types)):
                action = GroundAction(str(skill.name), tuple(args))
                self._calls[action.name] = action
        self._channels = start.domain.observation_channels
        self._visible = ReferenceModel(self._g).visible
        self._names: Dict[State, Dict[str, Tuple[str, ...]]] = {}
        self._known: Set[State] = set()
        self._collect()
        self._masks: Dict[Tuple[str, bool, Unsigned], int] = {}
        self._literal_masks: Dict[Tuple[str, Predicate], int] = {}
        self._effect_masks: Dict[Tuple[str, FrozenSet[EffectElement]], int] = {}

    # the entry checks and the aggregation
    def _check_state(self, state: State, ei: int, ti: Optional[int]) -> None:
        if state in self._known:
            return
        unknown = [str(x) for x in state - self._literals]
        if unknown:
            raise RecordRefused(UNKNOWN_LITERAL, ei, ti, f"not literals of the interface: "
                                                         f"{sorted(unknown)}")
        self._known.add(state)

    def _symbols(self, post: State, observation: str) -> Optional[Tuple[str, ...]]:
        """The channel symbols of an observation name on `post`; None when no combination of the
        declared symbols gives it."""
        names = self._names.get(post)
        if names is None:
            seen = self._visible(post)
            channels = [c.name for c in self._channels]
            names = self._names[post] = {
                observation_text(seen, combo, channels): combo
                for combo in itertools.product(*(c.symbols for c in self._channels))}
        return names.get(observation)

    def _collect(self) -> None:
        initial: Counter[State] = Counter()
        steps: Counter[Transition] = Counter()
        for ei, episode in enumerate(self.episodes):
            self._check_state(episode.initial, ei, None)
            initial[episode.initial] += 1
            for ti, t in enumerate(episode.transitions):
                if t not in steps:
                    if t.action not in self._calls:
                        raise RecordRefused(UNKNOWN_ACTION, ei, ti, f"{t.action!r} is no call "
                                                                    f"of the interface")
                    self._check_state(t.pre, ei, ti)
                    self._check_state(t.post, ei, ti)
                    if self._symbols(t.post, t.observation) is None:
                        raise RecordRefused(UNKNOWN_OBSERVATION, ei, ti,
                                            f"no channel symbols give {t.observation!r}")
                steps[t] += 1
            if isinstance(episode, AttemptEpisode):
                for ti, offered in enumerate(episode.offered):
                    for name in offered:
                        if name not in self._calls:
                            raise RecordRefused(UNKNOWN_ACTION, ei, ti, f"offered {name!r} is "
                                                                        f"no call of the "
                                                                        f"interface")
        states = sorted(initial, key=state_text)
        moves = sorted(steps, key=lambda t: (state_text(t.pre), t.action, state_text(t.post),
                                             t.observation))
        self.records: Tuple[Record, ...] = (*states, *moves)
        self.multiplicity: Tuple[int, ...] = (*(initial[s] for s in states),
                                              *(steps[t] for t in moves))
        self.everything = (1 << len(self.records)) - 1
        self.initial = (1 << len(states)) - 1
        self.steps = self.everything ^ self.initial
        width = max(self.multiplicity, default=0).bit_length()
        self._planes = [sum(1 << r for r, n in enumerate(self.multiplicity) if n >> k & 1)
                        for k in range(width)]
        self._initial_states = [(1 << r, s) for r, s in enumerate(states)]
        self._by_skill: Dict[str, List[_Step]] = {name: [] for name in self._g.skills}
        self._symbol_masks: Dict[Tuple[str, str, str], int] = {}
        self.of_skill: Dict[str, int] = dict.fromkeys(self._g.skills, 0)
        self.goal = 0
        for r, t in enumerate(moves, start=len(states)):
            bit, action = 1 << r, self._calls[t.action]
            self._by_skill[action.skill].append(_Step(bit, t.pre, t.post,
                                                      self._g.binding(action)))
            self.of_skill[action.skill] |= bit
            if self._g.is_goal(t.pre):
                self.goal |= bit
            symbols = self._symbols(t.post, t.observation)
            assert symbols is not None
            for channel, symbol in zip(self._channels, symbols):
                key = (action.skill, channel.name, symbol)
                self._symbol_masks[key] = self._symbol_masks.get(key, 0) | bit

    def weight(self, mask: int) -> int:
        """How many records, with their multiplicities, a mask holds."""
        return sum((mask & plane).bit_count() << k for k, plane in enumerate(self._planes))

    def indices(self, mask: int) -> Tuple[int, ...]:
        """The records of a mask, as positions in `records`."""
        return tuple(r for r in range(len(self.records)) if mask >> r & 1)

    # the masks a model's factors are made of
    def atom_mask(self, skill: str, after: bool, atom: Unsigned) -> int:
        """The steps of the skill on whose pre-state (post-state when `after`) the atom holds."""
        key = (skill, after, atom)
        mask = self._masks.get(key)
        if mask is None:
            mask = 0
            for s in self._by_skill[skill]:
                if isinstance(atom, ParameterEquals):
                    holds = s.binding[atom.parameter] == atom.constant
                else:
                    holds = self._g.holds(s.post if after else s.pre,
                                          (str(atom.name), resolve(atom, s.binding)))
                if holds:
                    mask |= s.bit
            self._masks[key] = mask
        return mask

    def literal_mask(self, skill: str, literal: Predicate) -> int:
        """The steps of the skill on whose pre-state some grounding of a precondition's literal
        holds (it may have a wildcard)."""
        key = (skill, literal)
        mask = self._literal_masks.get(key)
        if mask is None:
            mask = 0
            for s in self._by_skill[skill]:
                if self._g.any_holds(s.pre, str(literal.name), resolve(literal, s.binding)):
                    mask |= s.bit
            self._literal_masks[key] = mask
        return mask

    def is_static(self, literal: Predicate) -> bool:
        return not self._g.is_state_predicate(str(literal.name))

    def effect_mask(self, skill: str, effects: FrozenSet[EffectElement]) -> int:
        """The steps of the skill whose post-state the effects give: the deletes, then the
        adds (ADR T1, decision 5)."""
        key = (skill, effects)
        mask = self._effect_masks.get(key)
        if mask is None:
            mask = 0
            deletes = [e.literal for e in effects if not e.positive]
            adds = [e.literal for e in effects if e.positive]
            for s in self._by_skill[skill]:
                state = set(s.pre)
                for d in deletes:
                    name, pattern = str(d.name), resolve(d, s.binding)
                    if WILDCARD in pattern:
                        state = {x for x in state if x[0] != name or not matches(pattern, x[1])}
                    else:
                        state.discard((name, pattern))
                state.update((str(a.name), resolve(a, s.binding)) for a in adds)
                if state == s.post:
                    mask |= s.bit
            self._effect_masks[key] = mask
        return mask

    def symbol_mask(self, skill: str, channel: str, symbol: str) -> int:
        return self._symbol_masks.get((skill, channel, symbol), 0)

    def initial_mask(self, held: FrozenSet[GroundLiteral], free: FrozenSet[GroundLiteral]) -> int:
        """The initial states that hold exactly `held` outside the literals `free`."""
        return sum(bit for bit, s in self._initial_states if s - free == held)

    def initial_holds(self, literal: GroundLiteral) -> int:
        return sum(bit for bit, s in self._initial_states if literal in s)


# ── the Beta integral ───────────────────────────────────────────────────────────────────────
#: A prior and its exponents: a's numerator and denominator, U, then the same of b and V.
Term = Tuple[int, int, int, int, int, int]
#: A prior as (a's numerator, a's denominator, b's numerator, b's denominator).
Prior = Tuple[int, int, int, int]


def _prior(prior: BetaPrior) -> Prior:
    return (prior.a.numerator, prior.a.denominator, prior.b.numerator, prior.b.denominator)


def _term(prior: Prior, u: int, v: int) -> Term:
    """A parameter's term, written the way round that is smaller (the integral is symmetric)."""
    a, b = (prior[0], prior[1], u), (prior[2], prior[3], v)
    return (*a, *b) if a <= b else (*b, *a)


def _rising(p: int, q: int, n: int) -> int:
    """p (p + q) (p + 2q) ... of n factors: q^n times the rising factorial of p/q."""
    if q == 1:
        return math.factorial(p + n - 1) // math.factorial(p - 1)
    if n <= 16:
        return math.prod(p + i * q for i in range(n))
    half = n // 2
    return _rising(p, q, half) * _rising(p + half * q, q, n - half)


@lru_cache(maxsize=512)
def _exact(term: Term) -> Tuple[int, int]:
    """(a)_U (b)_V / (a + b)_(U + V) as a numerator and a denominator, not reduced."""
    pa, qa, u, pb, qb, v = term
    total = Fraction(pa, qa) + Fraction(pb, qb)
    n = u + v
    return (_rising(pa, qa, u) * _rising(pb, qb, v) * total.denominator ** n,
            qa ** u * qb ** v * _rising(total.numerator, total.denominator, n))


@lru_cache(maxsize=1 << 16)
def _log(term: Term) -> Tuple[float, float]:
    """The logarithm of the term, and the sum of the sizes of the numbers it is made of (the
    bound of its rounding error is a multiple of it): infinite when a prior is too small for a
    float, so that `float_order` leaves the comparison to the rationals."""
    pa, qa, u, pb, qb, v = term
    if not u + v:
        return 0.0, 0.0
    a, b = pa / qa, pb / qb
    if not a or not b:                    # too small for a float: no logarithm, no decision
        return 0.0, math.inf
    parts = (math.lgamma(a + u), -math.lgamma(a), math.lgamma(b + v), -math.lgamma(b),
             -math.lgamma(a + b + u + v), math.lgamma(a + b))
    return math.fsum(parts), math.fsum(abs(x) for x in parts)


def beta_ratio(prior: BetaPrior, successes: int, failures: int) -> Fraction:
    """B(a + U, b + V) / B(a, b), exact."""
    return Fraction(*_exact(_term(_prior(prior), successes, failures)))


# ── signatures (decision 6) ─────────────────────────────────────────────────────────────────
class Signature(NamedTuple):
    """A parameter with a trial: its prior and its exponents per distinct record, written the
    way round that is smaller. `successes[k]` is the mask of the records on which the exponent
    of theta is above k, `failures[k]` the same for 1 - theta; so two signatures on one evidence
    set are equal exactly when the priors and the maps from record to exponent pair are."""
    prior: Prior
    successes: Tuple[int, ...]
    failures: Tuple[int, ...]

    def exponents(self) -> Tuple[Tuple[int, int, int], ...]:
        """(record, u, v) for every record with an exponent, in record order."""
        width = max((m.bit_length() for m in self.successes + self.failures), default=0)
        rows = ((r, sum(m >> r & 1 for m in self.successes), sum(m >> r & 1 for m in self.failures))
                for r in range(width))
        return tuple(row for row in rows if row[1] or row[2])


def _levels(masks: Iterable[int]) -> Tuple[int, ...]:
    """The masks of the records that at least 1, 2, ... of `masks` hold."""
    levels: List[int] = []
    for carry in masks:
        for i, level in enumerate(levels):
            levels[i], carry = level | carry, level & carry
        if carry:
            levels.append(carry)
    return tuple(levels)


def _signature(prior: Prior, successes: Iterable[int], failures: Iterable[int]) -> Signature:
    s, f = _levels(successes), _levels(failures)
    return min(Signature(prior, s, f), Signature((prior[2], prior[3], prior[0], prior[1]), f, s))


# ── the statistics of a model ───────────────────────────────────────────────────────────────
#: The kinds of a contradicted record in the fitter's order; the first that applies is the kind.
KINDS = (INITIAL_STATE, UNKNOWN_ACTION, GOAL_STATE, NOT_APPLICABLE, NO_OUTCOME, NO_OBSERVATION)
_INITIAL, _ACTION, _GOAL, _APPLICABLE, _OUTCOME, _OBSERVATION = range(6)
Fails = Tuple[int, int, int, int, int, int]
_NO_FAILS: Fails = (0, 0, 0, 0, 0, 0)

#: A counting site: the parameter's position, the successes, the failures.
Site = Tuple[int, int, int]


def _joined(fails: Fails, kind: int, mask: int) -> Fails:
    return (*fails[:kind], fails[kind] | mask, *fails[kind + 1:])  # type: ignore[return-value]


def _merged(x: Fails, y: Fails) -> Fails:
    return (x[0] | y[0], x[1] | y[1], x[2] | y[2], x[3] | y[3], x[4] | y[4], x[5] | y[5])


def _union(fails: Fails) -> int:
    return fails[0] | fails[1] | fails[2] | fails[3] | fails[4] | fails[5]


class _Part:
    """The factors of a model, or of a part of it: per kind the records they make impossible,
    the counting sites, the records with an unidentified outcome. A part may extend another."""
    __slots__ = ("base", "fails", "impossible", "sites", "unidentified", "_counts", "splits")

    def __init__(self, base: Optional["_Part"], fails: Fails, sites: Tuple[Site, ...],
                 unidentified: int) -> None:
        self.base = base
        self.fails: Fails = fails if base is None else _merged(base.fails, fails)
        self.impossible: int = _union(self.fails)
        self.sites = sites
        self.unidentified: int = unidentified | (0 if base is None else base.unidentified)
        self._counts: Dict[int, Tuple[int, ...]] = {}
        #: The parts of a set of records by a pair of labels (the caller's memo).
        self.splits: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}

    def all_sites(self) -> Tuple[Site, ...]:
        return self.sites if self.base is None else self.base.all_sites() + self.sites

    def counts(self, scorer: "Scorer", explained: int) -> Tuple[int, ...]:
        """U and V of the model's parameters, in turn, over the records of `explained`."""
        got = self._counts.get(explained)
        if got is None:
            out = ([0] * (2 * len(scorer.names)) if self.base is None
                   else list(self.base.counts(scorer, explained)))
            for p, s, f in self.sites:
                out[2 * p] += scorer.weigh(s & explained)
                out[2 * p + 1] += scorer.weigh(f & explained)
            got = self._counts[explained] = tuple(out)
        return got


class Score:
    """The score of one model on one evidence set. Not changed after it is made."""
    __slots__ = ("evidence", "contradicted", "contradictions", "unidentified", "cost",
                 "_names", "_priors", "_counts", "_part", "_own", "_sites")

    def __init__(self, evidence: Evidence, contradicted: int, contradictions: int,
                 unidentified: int, cost: int, names: Tuple[str, ...], priors: Tuple[Prior, ...],
                 counts: Tuple[int, ...], part: _Part, own: Tuple[Tuple[int, int], ...],
                 sites: Tuple[Site, ...]) -> None:
        self.evidence = evidence
        #: The mask of the contradicted records, and their number with multiplicities.
        self.contradicted = contradicted
        self.contradictions = contradictions
        #: The records, with multiplicities, whose outcome both labels give.
        self.unidentified = unidentified
        #: The product of A over the added elements: the structure prior is 1 / cost.
        self.cost = cost
        self._names, self._priors, self._counts = names, priors, counts
        self._part, self._own, self._sites = part, own, sites

    # the parameters: `None` stands in `_names` for one the patch removed
    def exponents(self) -> Dict[str, Tuple[int, int]]:
        """Declared parameter -> (U, V)."""
        return {n: (self._counts[2 * i], self._counts[2 * i + 1])
                for i, n in enumerate(self._names) if n}

    @property
    def declared(self) -> int:
        """The number of declared parameters."""
        return sum(1 for n in self._names if n)

    @property
    def steps(self) -> int:
        """The steps, with multiplicities, that are not contradicted."""
        return self.evidence.weight(self.evidence.steps & ~self.contradicted)

    def terms(self) -> List[Term]:
        """The terms of the marginal likelihood that are not 1 by having no trial."""
        c = self._counts
        return [_term(p, c[2 * i], c[2 * i + 1]) for i, p in enumerate(self._priors)
                if c[2 * i] or c[2 * i + 1]]

    @property
    def marginal_likelihood(self) -> Fraction:
        """ML(M; D) of decision 2."""
        return Fraction(*_product(self.terms()))

    @property
    def weight(self) -> Fraction:
        """W(M; D) of decision 3."""
        return self.marginal_likelihood / self.cost

    def log_weight(self) -> Tuple[float, float]:
        """ln W, and the size its rounding error is a multiple of."""
        logs = [_log(t) for t in self.terms()]
        prior = math.log(self.cost)
        return math.fsum(x for x, _ in logs) - prior, math.fsum(y for _, y in logs) + prior

    def contradicted_by_kind(self) -> Dict[str, int]:
        """Kind -> the mask of the contradicted records of that kind (the first that applies in
        the fitter's order), for the kinds that occur."""
        fails = self._part.fails
        for kind, mask in self._own:
            fails = _joined(fails, kind, mask)
        out, seen = {}, 0
        for name, mask in zip(KINDS, fails):
            if mask & ~seen:
                out[name] = mask & ~seen
            seen |= mask
        return out

    def contradicted_records(self) -> Tuple[Tuple[int, int, str], ...]:
        """(record, multiplicity, kind) of every contradicted record, in record order."""
        return tuple(sorted((r, self.evidence.multiplicity[r], kind)
                            for kind, mask in self.contradicted_by_kind().items()
                            for r in self.evidence.indices(mask)))

    def signatures(self) -> Tuple[Signature, ...]:
        """The signatures of the parameters that have a trial, sorted (decision 6)."""
        explained = self.evidence.everything & ~self.contradicted
        found: Dict[int, List[Site]] = {}
        for site in self._part.all_sites() + self._sites:
            found.setdefault(site[0], []).append(site)
        return tuple(sorted(
            _signature(self._priors[p], [s & explained for _, s, _ in sites],
                       [f & explained for _, _, f in sites])
            for p, sites in found.items() if any((s | f) & explained for _, s, f in sites)))


class _List:
    """A decision list on the evidence."""

    def __init__(self, scorer: "Scorer", node: str, skill: str, channel: Optional[str],
                 gives: Dict[str, int], cases: Sequence[Tuple[Tuple[Atom, ...], Distribution]],
                 ids: Tuple[str, ...]) -> None:
        self.node, self.skill, self.after = node, skill, channel is not None
        self.kind = _OUTCOME if channel is None else _OBSERVATION
        self.gives = gives
        self.cases = list(cases)
        self.position = {c: i for i, c in enumerate(ids)}
        self.records = scorer.evidence.of_skill[skill]
        self.masks = [scorer.case_mask(self, own) for own, _ in self.cases]
        self.reaches = _reaches(self.records, self.masks)
        self.held = {unsigned(a) for own, _ in self.cases for a in own}
        self.started = {e.atom for e in scorer.start.elements
                        if isinstance(e, DependencyElement) and e.node == node}


def _reaches(records: int, masks: Sequence[int]) -> List[int]:
    """Per case the records it is the first to match."""
    out = []
    for m in masks:
        out.append(records & m)
        records &= ~m
    return out


def _divide(reach: int, then: int, else_: int) -> Tuple[int, int, int, int]:
    """The records of `reach` that neither label gives, only the first, only the second, both."""
    return (reach & ~(then | else_), reach & then & ~else_, reach & else_ & ~then,
            reach & then & else_)


def _site(distribution: Bernoulli, position: Mapping[str, int]) -> int:
    """The position of the parameter a distribution names."""
    if not isinstance(distribution.p, str) or distribution.p not in position:
        raise UnsupportedPatch(f"undeclared parameter: {distribution!r}")
    return position[distribution.p]


#: The operations of a candidate besides those on parameters.
Change = Union[SplitCase, NarrowCase, WidenCase, MergeCases, RemoveCase, SetDistribution,
               AddEffect, RemoveEffect, RemovePrecondition]


class Scorer:
    """The statistics of a lineage's document on an evidence set, and from them the score of
    every candidate patch: a patch changes one decision list, the effects of one outcome or the
    preconditions of one skill, so only that part is computed again."""

    def __init__(self, start: StartModel, evidence: Evidence, lineage: Lineage) -> None:
        if not start.interface == evidence.interface == lineage.interface_text:
            raise InterfaceMismatch("the start model, the evidence and the lineage are not of "
                                    "one interface")
        self.start, self.evidence = start, evidence
        self.domain, problem = accept(lineage.document(), lineage.stamp)
        self.names: Tuple[str, ...] = tuple(p.name for p in self.domain.parameters)
        self._position = {n: i for i, n in enumerate(self.names)}
        self._own_priors = tuple(_prior(p.prior) for p in self.domain.parameters)
        self._declarations: Dict[Tuple[Operation, ...], Tuple[
            Dict[str, int], Tuple[str, ...], Tuple[Prior, ...]]] = {}
        self._weights: Dict[int, int] = {}
        self._parts: Dict[Tuple[Any, ...], _Part] = {}
        self._factors: List[Tuple[Tuple[str, Any], Fails, Tuple[Site, ...], int]] = []
        self._lists: Dict[str, _List] = {}
        self._outcome_node: Dict[str, str] = {}
        self._effects = {str(s.name): frozenset(written_effects(s)) for s in self.domain.skills}
        self._read_initial(problem)
        self._add(("goal", None), _joined(_NO_FAILS, _GOAL, evidence.goal), (), 0)
        for s in self.domain.skills:
            self._add(("applicable", str(s.name)),
                      self._applicability(str(s.name), s.preconditions, s.negative_preconditions),
                      (), 0)
        self._read_lists(lineage)
        self.cost = math.prod(self._price(e)
                              for e in written_elements(self.domain) - start.elements)
        self._whole = self._without(None)
        self.current = self._finish(self._whole, (), (), 0, self.cost, ())

    def _price(self, element: Element) -> int:
        """A of an added element."""
        if isinstance(element, DependencyElement):
            return self.start.atoms[self._lists[element.node].skill]
        return self.start.effects[element.skill]

    # the factors of the document
    def _add(self, owner: Tuple[str, Any], fails: Fails, sites: Tuple[Site, ...],
             unidentified: int) -> None:
        self._factors.append((owner, fails, sites, unidentified))

    def _read_initial(self, problem: ProblemIR) -> None:
        e = self.evidence
        literals = [(str(h.literal.name), tuple(h.literal.args)) for h in problem.hidden_prior]
        fluents = Grounding(self.domain, problem).init_fluents
        support = e.initial_mask(fluents, frozenset(literals))
        sites = []
        for h, literal in zip(problem.hidden_prior, literals):
            assert isinstance(h.p, str)                          # G3
            holds = e.initial_holds(literal)
            sites.append((self._position[h.p], holds, e.initial & ~holds))
        self._add(("initial", None), _joined(_NO_FAILS, _INITIAL, e.initial & ~support),
                  tuple(sites), 0)

    def _applicability(self, skill: str, positive: Sequence[Predicate],
                       negative: Sequence[Predicate]) -> Fails:
        e, records = self.evidence, self.evidence.of_skill[skill]
        static = other = 0
        for literals, sign in ((positive, True), (negative, False)):
            for literal in literals:
                holds = e.literal_mask(skill, literal)
                fails = records & ~holds if sign else holds
                if e.is_static(literal):
                    static |= fails
                else:
                    other |= fails
        return (0, static, 0, other, 0, 0)

    def _read_lists(self, lineage: Lineage) -> None:
        e = self.evidence
        written = {(x.skill, x.channel): x for x in decision_lists(self.domain)}
        for s in self.domain.skills:
            name = str(s.name)
            records = e.of_skill[name]
            x = written.get((name, None))
            if x is None:                                        # one outcome: it always applies
                self._add(("effects", name),
                          _joined(_NO_FAILS, _OUTCOME,
                                  records & ~e.effect_mask(name, self._effects[name])), (), 0)
            else:
                self._outcome_node[name] = x.node
                self._add_list(x.node, name, None, {
                    label: e.effect_mask(name, self._effects_of(name, label))
                    for label in x.labels}, x.cases, lineage.ids(x.node))
            for channel in self.domain.observation_channels:
                x = written.get((name, channel.name))
                if x is None:                                    # not listed: the default symbol
                    shown = e.symbol_mask(name, channel.name, channel.default)
                    self._add(("silent", (name, channel.name)),
                              _joined(_NO_FAILS, _OBSERVATION, records & ~shown), (), 0)
                else:
                    self._add_list(x.node, name, channel.name, {
                        symbol: e.symbol_mask(name, channel.name, symbol)
                        for symbol in x.labels}, x.cases, lineage.ids(x.node))

    def _effects_of(self, skill: str, label: str) -> FrozenSet[EffectElement]:
        return frozenset(f for f in self._effects[skill] if f.outcome == label)

    def _add_list(self, node: str, skill: str, channel: Optional[str], gives: Dict[str, int],
                  cases: Sequence[Tuple[Tuple[Atom, ...], Distribution]],
                  ids: Tuple[str, ...]) -> None:
        x = self._lists[node] = _List(self, node, skill, channel, gives, cases, ids)
        for i, (reach, (_, distribution)) in enumerate(zip(x.reaches, x.cases)):
            fail, sites, both = self._piece(reach, distribution, gives, self._position)
            self._add((node, i), _joined(_NO_FAILS, x.kind, fail), sites, both)

    def case_mask(self, x: _List, atoms: Sequence[Atom]) -> int:
        """The records of the list's skill on which the atoms hold."""
        mask = x.records
        for a in atoms:
            holds = self.evidence.atom_mask(x.skill, x.after, unsigned(a))
            mask &= ~holds if isinstance(a, LiftedLiteral) and not a.positive else holds
        return mask

    @staticmethod
    def _piece(reach: int, distribution: Distribution, gives: Mapping[str, int],
               position: Mapping[str, int]) -> Tuple[int, Tuple[Site, ...], int]:
        """What a case with this distribution does to the records it selects: those it makes
        impossible, its counting site, those with an unidentified outcome."""
        if isinstance(distribution, Deterministic):
            return reach & ~gives[distribution.label], (), 0
        fail, then, else_, both = _divide(reach, gives[distribution.then_label],
                                          gives[distribution.else_label])
        return fail, ((_site(distribution, position), then, else_),), both

    # the parts a patch leaves as they are
    def _without(self, owner: Optional[Tuple[str, Any]]) -> _Part:
        """Every factor but those of `owner`; ("<node>", None) names a whole list."""
        part = self._parts.get(("without", owner))
        if part is None:
            fails, both = _NO_FAILS, 0
            sites: List[Site] = []
            for own, f, s, b in self._factors:
                if owner is not None and (own == owner or owner == (own[0], None)):
                    continue
                fails = _merged(fails, f)
                sites += s
                both |= b
            part = self._parts["without", owner] = _Part(None, fails, tuple(sites), both)
        return part

    def weigh(self, mask: int) -> int:
        """`Evidence.weight`, remembered for the sweep."""
        w = self._weights.get(mask)
        if w is None:
            w = self._weights[mask] = self.evidence.weight(mask)
        return w

    # the score of a patch
    def score(self, operations: Sequence[Operation]) -> Score:
        """The score of the document the patch gives. The patch is one `pomdp.candidates` may
        give: one change of a list or a skill, before it at most the parameters it adds, after
        it those it removes; anything else is refused with `UnsupportedPatch`. It is not checked
        for what `pomdp.patch.apply` refuses."""
        change: Optional[Operation] = None
        declarations: Tuple[Operation, ...] = ()
        for op in operations:
            if isinstance(op, (AddParameter, RemoveParameter)):
                declarations += (op,)
            elif change is None:
                change = op
            else:
                raise UnsupportedPatch(f"two changes in one patch: {change!r}, {op!r}")
        if isinstance(change, SplitCase):
            return self._split(change, declarations)
        if isinstance(change, SetDistribution):
            x, i = self._case(change.node, change.case)
            part = self._without((x.node, i))
            return self._one_piece(x, part, x.reaches[i], change.distribution, self.cost,
                                   declarations)
        if isinstance(change, (NarrowCase, WidenCase, MergeCases, RemoveCase)):
            return self._relist(change, declarations)
        if isinstance(change, (AddEffect, RemoveEffect)):
            return self._effect(change, declarations)
        if isinstance(change, RemovePrecondition):
            return self._precondition(change, declarations)
        raise UnsupportedPatch(f"not a change of a candidate: {change!r}")

    def _case(self, node: str, case: str) -> Tuple[_List, int]:
        x = self._lists.get(node)
        if x is None or case not in x.position:
            raise UnsupportedPatch(f"no case {case!r} in {node!r}")
        return x, x.position[case]

    def _declared(self, declarations: Tuple[Operation, ...]
                  ) -> Tuple[Dict[str, int], Tuple[str, ...], Tuple[Prior, ...]]:
        """The positions, the names ("" for a removed one) and the priors after the patch."""
        if not declarations:
            return self._position, self.names, self._own_priors
        got = self._declarations.get(declarations)
        if got is None:
            names, priors = list(self.names), list(self._own_priors)
            for op in declarations:
                assert isinstance(op, (AddParameter, RemoveParameter))
                if isinstance(op, AddParameter) == (op.name in names):
                    raise UnsupportedPatch(f"the parameter of {op!r} is "
                                           f"{'declared' if op.name in names else 'undeclared'}")
                if isinstance(op, AddParameter):
                    names.append(op.name)
                    priors.append(_prior(op.prior))
                else:
                    names[names.index(op.name)] = ""
            got = self._declarations[declarations] = (
                {n: i for i, n in enumerate(names) if n}, tuple(names), tuple(priors))
        return got

    def _split(self, op: SplitCase, declarations: Tuple[Operation, ...]) -> Score:
        x, i = self._case(op.node, op.case)
        bare = unsigned(op.atom)
        holds = self.evidence.atom_mask(x.skill, x.after, bare)
        if isinstance(op.atom, LiftedLiteral) and not op.atom.positive:
            holds = ~holds
        reach = x.reaches[i] & holds
        key = ("split", op.node, i, op.atom)
        part = self._parts.get(key)
        if part is None:                          # the case keeps the records the atom leaves it
            fail, sites, both = self._piece(x.reaches[i] & ~holds, x.cases[i][1], x.gives,
                                            self._position)
            part = self._parts[key] = _Part(self._without((x.node, i)),
                                            _joined(_NO_FAILS, x.kind, fail), sites, both)
        cost = (self.cost if bare in x.held or bare in x.started
                else self.cost * self.start.atoms[x.skill])
        return self._one_piece(x, part, reach, op.distribution, cost, declarations)

    def _one_piece(self, x: _List, part: _Part, reach: int, distribution: Distribution,
                   cost: int, declarations: Tuple[Operation, ...]) -> Score:
        """The score when `part` is all but one case, which selects `reach`. The parts of
        `reach` by two labels are shared by the parameters of the pair."""
        if isinstance(distribution, Deterministic):
            fail = reach & ~x.gives[distribution.label]
            return self._finish(part, ((x.kind, fail),), (), 0, cost, declarations)
        then, else_ = distribution.then_label, distribution.else_label
        pieces = part.splits.get((then, else_))
        if pieces is None:
            fail, s, f, both = _divide(reach, x.gives[then], x.gives[else_])
            pieces = part.splits[then, else_] = (fail, s, f, both)
            part.splits[else_, then] = (fail, f, s, both)
        fail, s, f, both = pieces
        p = _site(distribution, self._declared(declarations)[0])
        return self._finish(part, ((x.kind, fail),), ((p, s, f),), both, cost, declarations)

    def _relist(self, op: Union[NarrowCase, WidenCase, MergeCases, RemoveCase],
                declarations: Tuple[Operation, ...]) -> Score:
        x, i = self._case(op.node, op.drop if isinstance(op, MergeCases) else op.case)
        cases, masks = list(x.cases), list(x.masks)
        if isinstance(op, (MergeCases, RemoveCase)):
            del cases[i], masks[i]
        else:
            own, distribution = cases[i]
            own = ((*own, op.atom) if isinstance(op, NarrowCase)
                   else tuple(a for a in own if a != op.atom))
            cases[i], masks[i] = (own, distribution), self.case_mask(x, own)
        held = {unsigned(a) for own, _ in cases for a in own}
        a = self.start.atoms[x.skill]
        cost = (self.cost // a ** len(x.held - x.started)) * a ** len(held - x.started)
        return self._whole_list(x, x.gives, _reaches(x.records, masks), [d for _, d in cases],
                                cost, declarations)

    def _whole_list(self, x: _List, gives: Mapping[str, int], reaches: Sequence[int],
                    distributions: Sequence[Distribution], cost: int,
                    declarations: Tuple[Operation, ...]) -> Score:
        position = self._declared(declarations)[0]
        fail = both = 0
        sites: Tuple[Site, ...] = ()
        for reach, distribution in zip(reaches, distributions):
            f, s, b = self._piece(reach, distribution, gives, position)
            fail, sites, both = fail | f, sites + s, both | b
        return self._finish(self._without((x.node, None)), ((x.kind, fail),), sites, both, cost,
                            declarations)

    def _effect(self, op: Union[AddEffect, RemoveEffect],
                declarations: Tuple[Operation, ...]) -> Score:
        e = EffectElement(op.skill, op.outcome, op.positive, op.literal)
        adding = isinstance(op, AddEffect)
        if op.skill not in self._effects or adding == (e in self._effects[op.skill]):
            raise UnsupportedPatch(f"the effect is {'already' if adding else 'not'} there: {op!r}")
        before = self._effects_of(op.skill, op.outcome)
        mask = self.evidence.effect_mask(op.skill, before | {e} if adding else before - {e})
        cost, n = self.cost, self.start.effects[op.skill]
        if e not in self.start.elements:
            cost = cost * n if adding else cost // n
        node = self._outcome_node.get(op.skill)
        if node is None:
            fail = self.evidence.of_skill[op.skill] & ~mask
            return self._finish(self._without(("effects", op.skill)), ((_OUTCOME, fail),), (), 0,
                                cost, declarations)
        x = self._lists[node]
        return self._whole_list(x, {**x.gives, op.outcome: mask}, x.reaches,
                                [d for _, d in x.cases], cost, declarations)

    def _precondition(self, op: RemovePrecondition,
                      declarations: Tuple[Operation, ...]) -> Score:
        skill = self.domain.skill(op.skill)
        positive, negative = list(skill.preconditions), list(skill.negative_preconditions)
        listed = positive if op.positive else negative
        if op.literal not in listed:
            raise UnsupportedPatch(f"no such precondition: {op!r}")
        listed.remove(op.literal)
        fails = self._applicability(op.skill, positive, negative)
        return self._finish(self._without(("applicable", op.skill)),
                            ((_ACTION, fails[_ACTION]), (_APPLICABLE, fails[_APPLICABLE])), (), 0,
                            self.cost, declarations)

    def _finish(self, part: _Part, own: Tuple[Tuple[int, int], ...], sites: Tuple[Site, ...],
                both: int, cost: int, declarations: Tuple[Operation, ...]) -> Score:
        """The score of `part` with the factors of the change: a contradicted record is the
        union over the factors of a record, and leaves every site."""
        contradicted = part.impossible
        for _, mask in own:
            contradicted |= mask
        explained = self.evidence.everything & ~contradicted
        _, names, priors = self._declared(declarations)
        counts = part.counts(self, explained)
        if sites or len(names) > len(self.names):
            grown = [*counts, *(0,) * (2 * (len(names) - len(self.names)))]
            for p, s, f in sites:
                grown[2 * p] += self.weigh(s & explained)
                grown[2 * p + 1] += self.weigh(f & explained)
            counts = tuple(grown)
        return Score(self.evidence, contradicted, self.weigh(contradicted),
                     self.weigh((part.unidentified | both) & explained), cost, names, priors,
                     counts, part, own, sites)


def score_document(start: StartModel, evidence: Evidence, document: Mapping[str, Any]) -> Score:
    """The score of a written document of the start model's interface."""
    return Scorer(start, evidence, open_lineage(document)).current


# ── the order between models (decision 3) ───────────────────────────────────────────────────
#: The values the factor c may take (chosen once on validation data).
FACTORS = (1, 19)
#: The float comparison decides only above this share of the size of the numbers it sums: some
#: thousand times the error of `math.lgamma` and of the sums.
TOLERANCE = 1e-12


def _product(terms: Iterable[Term]) -> Tuple[int, int]:
    numerator = denominator = 1
    for t in terms:
        n, d = _exact(t)
        numerator, denominator = numerator * n, denominator * d
    return numerator, denominator


def _same_evidence(x: Score, y: Score) -> None:
    if x.evidence is not y.evidence:
        raise ScoreError("two scores on different evidence sets are not compared")


def exact_order(x: Score, y: Score, factor: int = 1) -> int:
    """The sign of W(x) - factor * W(y), by rational arithmetic; the terms the two share
    cancel."""
    _same_evidence(x, y)
    mine, other = Counter(x.terms()), Counter(y.terms())
    xn, xd = _product((mine - other).elements())
    yn, yd = _product((other - mine).elements())
    left, right = xn * yd * y.cost, factor * yn * xd * x.cost
    return (left > right) - (left < right)


def float_order(x: Score, y: Score, factor: int = 1) -> Optional[int]:
    """The sign of W(x) - factor * W(y) by logarithms, or None when their difference is not
    safely larger than the error of the floats."""
    _same_evidence(x, y)
    (lx, sx), (ly, sy) = x.log_weight(), y.log_weight()
    difference = lx - ly - math.log(factor)
    if abs(difference) <= TOLERANCE * (1.0 + sx + sy):
        return None
    return 1 if difference > 0 else -1


def weight_order(x: Score, y: Score, factor: int = 1) -> int:
    """The sign of W(x) - factor * W(y). Always that of the rational comparison: the logarithms
    decide only what they decide safely."""
    if factor not in FACTORS:
        raise ValueError(f"the factor of the order is one of {FACTORS}, not {factor!r}")
    found = float_order(x, y, factor)
    return exact_order(x, y, factor) if found is None else found


def better(x: Score, y: Score, factor: int = 1) -> bool:
    """Whether x is better than y in the order of decision 3: fewer contradicted records, or as
    many and W(x) > factor * W(y)."""
    _same_evidence(x, y)
    if x.contradictions != y.contradictions:
        return x.contradictions < y.contradictions
    return weight_order(x, y, factor) > 0


def evidence_equivalent(x: Score, y: Score) -> bool:
    """Decision 6: the same contradicted records and the same signatures."""
    _same_evidence(x, y)
    return x.contradicted == y.contradicted and x.signatures() == y.signatures()


# ── the scores of the baseline searches (the ADR's table "Arms") ────────────────────────────
def maximum_log_likelihood(score: Score) -> float:
    """ln L at the maximum-likelihood values U / (U + V) of the parameters, over the records not
    contradicted (0 ln 0 = 0; a parameter without a trial adds 0)."""
    return math.fsum(k * math.log(k / (u + v)) for u, v in score.exponents().values()
                     for k in (u, v) if k)


def likelihood_score(score: Score) -> float:
    """The score of the arm "likelihood only", rounded like the other float score."""
    return round(maximum_log_likelihood(score), SCORE_DECIMALS)


def bic_score(score: Score) -> float:
    """The score of the arm "BIC": `pomdp.structure.selection_score` with k the declared
    parameters and n the steps not contradicted."""
    return selection_score(maximum_log_likelihood(score), score.declared, score.steps)


__all__ = [
    "AttemptEpisode", "Evidence", "FACTORS", "GrammarRefused", "InterfaceMismatch", "KINDS",
    "RecordRefused", "Score", "ScoreError", "Scorer", "Signature", "StartModel", "TOLERANCE",
    "UNKNOWN_LITERAL", "UNKNOWN_OBSERVATION", "UnsupportedPatch", "beta_ratio", "better",
    "bic_score", "evidence_equivalent", "exact_order", "float_order", "likelihood_score",
    "maximum_log_likelihood", "score_document", "start_model", "weight_order",
]
