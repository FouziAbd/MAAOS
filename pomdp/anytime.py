"""The anytime-valid statistic and its ledger (thesis phase T15; ADR
`docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 1 to 5).

    structure(document)     what the statistic reads of a written document: its parameters with
                            their priors, and per item (a skill or the hidden prior) the written
                            definition and the parameters it names (`Structure`)
    touched(x, m)           Theta(X, M): the parameters the two documents do not share the use of
    likelihood              L15: the marginal likelihood, and 0 as soon as one record is impossible
    law                     the probability of the records at fixed parameter values
    predictor, maximised    Pred_X^r(E; Theta) and Lmax_M(E; Theta), each a `Quantity`
    statistic               their ratio, a `Ratio`
    crosses, wealth         the sum of w * lambda over the entries of a document against 1 / alpha
    Shares, Ledger, Ledgers the weights of one head's ledger, and the ledgers of one unit
    FirstAdoption           the record of the one event the bound alpha / 20 covers

A document's law. A record is an initial state or a step (pre-state, call, post-state,
observation). Its probability under a document X at the values theta is the one of the IR
(`pomdp.score`, ADR T13, decision 2), and 0 when the pre-state is a goal state or the call is
unknown or not applicable: there the reference model and the compiled tables give a no-op or an
absorbing step, because a planner needs a total function, and the evidence law does not. A
backend refusal of an applicable call is an outcome like any other: it has the probability X
gives to an unchanged state with that observation.

The bound. Fix the structure M of a head and one entry (X, w, r) of its ledger: a document, its
weight, the boundary after which its evidence starts. E is the evidence after r. Assume M is
correct at some theta* (P1), the evidence is every record the backend drew, in order (P2), the
session's own choices are functions of the past and of independent randomness (P3), the entry was
fixed by the past at its registration and the weights sum to at most 1 (P4), and nothing is
evaluated once a record may be missing (P5).

 1. The touched factors alone are not a law over complete records. So write the probability of a
    record as T(z; the touched parameters) * R(z; the others): on a record both documents allow,
    X and M have the same R (Lemma 1, `touched`). Restore the untouched factors at their TRUE
    values and let Q(z | past) = R(z; theta*) times the integral of T_X(z; phi) over X's predictor
    of the touched parameters, updated on the records after r. Q is a mixture of laws of X, so its
    mass over complete records is at most 1.
 2. S(n) = the product over the records after r of Q(z | past) / p_M(z; theta*), and S = 1 up to
    r, is a nonnegative supermartingale under M at theta*: given the past, its factor has the
    expectation sum of Q(z | past) over the z that M allows, at most 1.
 3. Only now R cancels, in every ratio: S(n) = Pred_X^r(E; Theta) / (product of T_M(z; theta*)).
 4. The maximum over the touched parameters of M is not smaller than their value at theta*, so
    lambda = Pred_X^r(E; Theta) / Lmax_M(E; Theta) <= S(n).
 5. The weighted sum over the ledger, with the unregistered weight at 1, is a nonnegative
    supermartingale from 1; an entry enters at S = 1. By Ville's inequality the probability that
    the sum ever reaches 1 / alpha is at most alpha, so the probability that some document of M's
    ledger ever crosses is at most alpha.

What this bounds: for a CORRECT head, that its ledger crosses at some look of the unit. It does
not bound that probability given that the session has reached the head, and it says nothing of a
change made from an incorrect head.

The first adoption. If the initial model is correct and the first structural transaction adopts
exactly one tested change X at tau, the confirmation statistic of X against the initial model on
the segment after tau is one entry of weight 1 with evidence start tau. So the probability that X
is adopted and then confirmed on that one segment is at most alpha times 1 / `CONFIRMATION`
(0.0005 at the phase's values). The bound is for that event only: a transaction with several
changes, a segment that was restarted, a later adoption, a rollback or a retry is outside it.
`FirstAdoption` records which case a unit is in.

Exactness. Every quantity is an exact rational. `Ratio.at_least` and `crosses` give the verdict of
the rational comparison: logarithms decide only what they decide with a margin of
`pomdp.score.TOLERANCE` times the size that bounds the rounding of what they sum, and everything
else is decided by fractions.

The scorer is read and not changed: a document's exponents come from `pomdp.score.Score`. They are
not read from a segment that holds a record the document makes impossible: there the numerator is
0 whatever the exponents are. The counts a predictor starts from are the exponents over the
records before r that the document can explain.

Standard library, `shared` and `pomdp` only. No number depends on the order of a set.
"""
from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from typing import (
    AbstractSet,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from shared.skill_ir import Bernoulli, BetaPrior

from pomdp.fit import Episode
from pomdp.generation import canonical_key
from pomdp.patch import distribution_from_json
from pomdp.score import TOLERANCE, Evidence, Score, StartModel, beta_ratio

#: The level of the phase (decision 5), and the factor of a confirmation and of a reverse test.
ALPHA = Fraction(1, 100)
CONFIRMATION = Fraction(20)


class AnytimeError(ValueError):
    """A misuse of the statistic or of the ledger."""


# ── 1. a document as the statistic reads it ─────────────────────────────────────────────────
#: An item: ("skill", its name) or ("hidden_prior", ""). A record belongs to one item.
Item = Tuple[str, str]
HIDDEN_PRIOR: Item = ("hidden_prior", "")


def skill_item(name: str) -> Item:
    return ("skill", name)


def _named(probability: Any) -> List[str]:
    return [probability] if isinstance(probability, str) else []


@dataclass(frozen=True)
class Structure:
    """A written document as decisions 1.4 to 1.6 read it. `definitions` holds the canonical text
    of every item, `names` the parameters each item names."""
    text: str
    sha256: str
    priors: Mapping[str, BetaPrior] = field(compare=False)
    definitions: Mapping[Item, str] = field(compare=False)
    names: Mapping[Item, FrozenSet[str]] = field(compare=False)

    @property
    def parameters(self) -> Tuple[str, ...]:
        """The declared parameters, in declaration order."""
        return tuple(self.priors)


def document_text(document: Mapping[str, Any]) -> str:
    """The canonical text of a written document."""
    return canonical_key(document)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def structure(document: Mapping[str, Any]) -> Structure:
    """The structure of a written document (`pomdp.patch.written_document`'s form)."""
    text = document_text(document)
    domain, problem = document["domain"], document["problem"]
    priors: Dict[str, BetaPrior] = {}
    for p in domain.get("parameters") or []:
        a, b = p["prior"]["beta"]
        priors[p["name"]] = BetaPrior(Fraction(a), Fraction(b))
    definitions: Dict[Item, str] = {}
    names: Dict[Item, FrozenSet[str]] = {}
    for s in domain["skills"]:
        lists = [s.get("outcome_cases") or [], *(s.get("observation_cases") or {}).values()]
        found: List[str] = []
        for case in (c for cases in lists for c in cases):
            d = distribution_from_json(case["distribution"])
            found += _named(d.p) if isinstance(d, Bernoulli) else []
        definitions[skill_item(s["name"])] = canonical_key(s)
        names[skill_item(s["name"])] = frozenset(found)
    hidden = problem.get("hidden_prior") or []
    definitions[HIDDEN_PRIOR] = canonical_key(hidden)
    names[HIDDEN_PRIOR] = frozenset(h["p"]["parameter"] for h in hidden if "parameter" in h["p"])
    return Structure(text, text_sha256(text), priors, definitions, names)


def differing_items(x: Structure, m: Structure) -> Tuple[Item, ...]:
    """K(X, M): the items whose written definition differs, sorted."""
    if set(x.definitions) != set(m.definitions):
        raise AnytimeError("the two documents do not have the same skills")
    return tuple(sorted(k for k, text in x.definitions.items() if m.definitions[k] != text))


def touched(x: Structure, m: Structure) -> FrozenSet[str]:
    """Theta(X, M): the parameters an item of K(X, M) names in either document, and those only one
    document declares. On records neither document contradicts, a parameter outside it has the
    same exponents in both (Lemma 1)."""
    out = set(x.priors) ^ set(m.priors)
    for item in differing_items(x, m):
        out |= x.names[item] | m.names[item]
    return frozenset(out)


# ── 2. the evidence of a unit and its segments ──────────────────────────────────────────────
class History:
    """The episodes of a unit in the order collected, and the evidence of any segment between two
    episode boundaries. A boundary is a number of episodes; `records` gives the record count
    before it (an episode has one initial record and one per step)."""

    def __init__(self, start: StartModel, episodes: Sequence[Episode]) -> None:
        self.start = start
        self.episodes: Tuple[Episode, ...] = tuple(episodes)
        self._segments: Dict[Tuple[int, int], Evidence] = {}

    @property
    def end(self) -> int:
        return len(self.episodes)

    def records(self, boundary: int) -> int:
        self._check(boundary)
        return sum(1 + len(e.transitions) for e in self.episodes[:boundary])

    def segment(self, first: int, last: Optional[int] = None) -> Evidence:
        """The evidence of the episodes `first` to `last` - 1 (to the end when None)."""
        stop = self.end if last is None else last
        self._check(first)
        self._check(stop)
        if first > stop:
            raise AnytimeError(f"a segment from {first} to {stop}")
        found = self._segments.get((first, stop))
        if found is None:
            found = self._segments[first, stop] = Evidence(self.start, self.episodes[first:stop])
        return found

    def _check(self, boundary: int) -> None:
        if not 0 <= boundary <= self.end:
            raise AnytimeError(f"boundary {boundary}: the unit has {self.end} episodes")


# ── 3. products of exact factors, and their ratio ───────────────────────────────────────────
class BetaFactor(NamedTuple):
    """B(a + u, b + v) / B(a, b): a parameter integrated over Beta(a, b)."""
    prior: BetaPrior
    u: int
    v: int

    def value(self) -> Fraction:
        return beta_ratio(self.prior, self.u, self.v)

    def log(self) -> Tuple[float, float]:
        return _log_beta(self.prior.a, self.prior.b, self.u, self.v)


class MaximumFactor(NamedTuple):
    """(u/n)^u (v/n)^v with n = u + v: a parameter at its maximum. 0^0 = 1, so a parameter with no
    trial has the factor 1."""
    u: int
    v: int

    def value(self) -> Fraction:
        n = self.u + self.v
        return Fraction(self.u ** self.u * self.v ** self.v, n ** n)

    def log(self) -> Tuple[float, float]:
        n = self.u + self.v
        parts = [k * math.log(k / n) for k in (self.u, self.v) if k]
        # the rounding of k / n is multiplied by k, however small the logarithm is
        return math.fsum(parts), math.fsum(abs(x) for x in parts) + n


Factor = Union[BetaFactor, MaximumFactor]


@lru_cache(maxsize=1 << 16)
def _log_beta(a: Fraction, b: Fraction, u: int, v: int) -> Tuple[float, float]:
    """The logarithm of the ratio, and the size its rounding error is a multiple of: infinite
    when a prior is outside the range where a float has its full precision, so that nothing is
    decided by it."""
    if not u + v:
        return 0.0, 0.0
    if not all(sys.float_info.min <= z <= 1e300 for z in (a, b)):
        return 0.0, math.inf
    x, y = float(a), float(b)
    parts = (math.lgamma(x + u), -math.lgamma(x), math.lgamma(y + v), -math.lgamma(y),
             -math.lgamma(x + y + u + v), math.lgamma(x + y))
    return math.fsum(parts), math.fsum(abs(p) for p in parts) + (x + y + u + v)


@dataclass(frozen=True)
class Quantity:
    """An exact product of factors, or 0 (`impossible`: the document contradicts a record)."""
    impossible: bool
    factors: Tuple[Factor, ...] = ()

    @property
    def value(self) -> Fraction:
        if self.impossible:
            return Fraction(0)
        numerator = denominator = 1
        for f in self.factors:
            x = f.value()
            numerator, denominator = numerator * x.numerator, denominator * x.denominator
        return Fraction(numerator, denominator)

    def log(self) -> Tuple[float, float]:
        """ln of a quantity that is not 0, and the size of the numbers summed."""
        if self.impossible:
            raise AnytimeError("the logarithm of 0")
        logs = [f.log() for f in self.factors]
        return math.fsum(x for x, _ in logs), math.fsum(s for _, s in logs)


IMPOSSIBLE = Quantity(True)


@dataclass(frozen=True)
class Ratio:
    """numerator / denominator. It is infinite when only the denominator is 0; 0 / 0 is refused
    with `AnytimeError` wherever a value is asked."""
    numerator: Quantity
    denominator: Quantity

    def _defined(self) -> None:
        if self.numerator.impossible and self.denominator.impossible:
            raise AnytimeError("0 / 0: both documents contradict the segment")

    @property
    def zero(self) -> bool:
        self._defined()
        return self.numerator.impossible

    @property
    def infinite(self) -> bool:
        self._defined()
        return self.denominator.impossible

    @property
    def value(self) -> Fraction:
        if self.infinite:
            raise AnytimeError("the ratio is infinite")
        return self.numerator.value / self.denominator.value

    def log(self) -> Tuple[float, float]:
        (x, sx), (y, sy) = self.numerator.log(), self.denominator.log()
        return x - y, sx + sy

    def at_least(self, threshold: Fraction) -> bool:
        """Whether the ratio reaches a positive threshold: the verdict of the exact comparison."""
        if threshold <= 0:
            raise AnytimeError(f"a threshold is positive, not {threshold}")
        if self.infinite:
            return True
        return _reaches([(Fraction(1), self)], threshold)


def _log_fraction(x: Fraction) -> Tuple[float, float]:
    """ln x, and the size of the two logarithms it is the difference of."""
    a, b = math.log(x.numerator), math.log(x.denominator)
    return a - b, abs(a) + abs(b)


def _reaches(pairs: Sequence[Tuple[Fraction, Ratio]], threshold: Fraction) -> bool:
    """Whether the sum of weight * ratio is at least the threshold (finite ratios). A sum of k
    nonnegative terms lies between its largest term and k times it: logarithms decide where that
    is enough with the margin of the module docstring, fractions everywhere else."""
    live = [(w, r) for w, r in pairs if w and not r.zero]
    if not live:
        return False
    bar, bar_size = _log_fraction(threshold)
    low = high = -math.inf
    for w, r in live:
        x, size = r.log()
        y, weight_size = _log_fraction(w)
        margin = TOLERANCE * (1.0 + size + weight_size + bar_size)
        low, high = max(low, x + y - margin), max(high, x + y + margin)
    if high + math.log(len(live)) + TOLERANCE < bar:
        return False
    if low > bar:
        return True
    return sum((w * r.value for w, r in live), Fraction(0)) >= threshold


# ── 4. the likelihood, the predictor and the statistic ──────────────────────────────────────
def likelihood(x: Structure, score: Score) -> Fraction:
    """L15(X; D): 0 when X makes a record of D impossible, else the marginal likelihood: the
    product over X's parameters of B(a + U, b + V) / B(a, b)."""
    return predictor(x, None, score, frozenset(x.priors)).value


def law(score: Score, values: Mapping[str, Fraction]) -> Fraction:
    """The probability of the records of a score's evidence at fixed parameter values: 0 when the
    document makes one impossible, else the product of theta^U (1 - theta)^V."""
    if score.contradictions:
        return Fraction(0)
    out = Fraction(1)
    for name, (u, v) in score.exponents().items():
        out *= values[name] ** u * (1 - values[name]) ** v
    return out


def predictor(x: Structure, before: Optional[Score], segment: Score,
              parameters: AbstractSet[str]) -> Quantity:
    """Pred_X^r(E; Theta): the probability X's prospective predictor gives the segment on the
    parameters of Theta. `before` is X's score on the records before r (None: there are none):
    the predictor starts from the priors and the counts of the records X can explain there.
    `segment` is X's score on E; when X contradicts a record of E the predictor is 0, and no
    exponent is read."""
    if segment.contradictions:
        return IMPOSSIBLE
    trials = segment.exponents()
    usable = {} if before is None else before.exponents()
    factors = []
    for name, prior in x.priors.items():
        if name in parameters and trials[name] != (0, 0):
            u, v = usable.get(name, (0, 0))
            factors.append(BetaFactor(BetaPrior(prior.a + u, prior.b + v), *trials[name]))
    return Quantity(False, tuple(factors))


def maximised(m: Structure, segment: Score, parameters: AbstractSet[str]) -> Quantity:
    """Lmax_M(E; Theta): the largest probability M gives the segment over the values of its
    parameters of Theta (their factors only); 0 when M contradicts a record of E."""
    if segment.contradictions:
        return IMPOSSIBLE
    trials = segment.exponents()
    return Quantity(False, tuple(MaximumFactor(*trials[name]) for name in m.priors
                                 if name in parameters and trials[name] != (0, 0)))


def statistic(x: Structure, before: Optional[Score], on_segment: Score, m: Structure,
              m_on_segment: Score, parameters: Optional[AbstractSet[str]] = None) -> Ratio:
    """lambda = Pred_X^r(E; Theta) / Lmax_M(E; Theta), with Theta = Theta(X, M) (or the set a
    caller has computed from the patch). The two scores of the segment are on one evidence set."""
    if on_segment.evidence is not m_on_segment.evidence:
        raise AnytimeError("the two scores of a segment are on different evidence sets")
    theta = touched(x, m) if parameters is None else parameters
    return Ratio(predictor(x, before, on_segment, theta), maximised(m, m_on_segment, theta))


Weighted = Tuple[Fraction, Ratio]


def wealth(pairs: Iterable[Weighted]) -> Fraction:
    """The sum of w * lambda over the entries of one document, exact."""
    return sum((w * r.value for w, r in pairs), Fraction(0))


def crosses(pairs: Sequence[Weighted], alpha: Fraction = ALPHA) -> bool:
    """Whether a document's wealth reaches 1 / alpha. A ratio with a denominator of 0 is refused:
    a tested change is asked for only on a head that contradicts no record."""
    if not 0 < alpha < 1:
        raise AnytimeError(f"alpha is between 0 and 1, not {alpha}")
    if any(r.infinite for _, r in pairs):
        raise AnytimeError("the head contradicts a record of the segment: nothing is tested")
    return _reaches(pairs, 1 / alpha)


# ── 5. the ledger of a head (decision 2) ────────────────────────────────────────────────────
#: Rounds of a unit and alternatives of a round.
ROUNDS = 3
ALTERNATIVES = 3
SWEEP, PROPOSAL = "sweep", "proposal"


class LedgerError(AnytimeError):
    """A registration the ledger refuses: a slot spent twice, a slot out of range, a weight above
    the reserve, a round beyond the last."""


@dataclass(frozen=True)
class Shares:
    """How the weight 1 of a ledger is divided: the sweep's share and the reserve of the LLM."""
    sweep: Fraction
    proposals: Fraction

    def __post_init__(self) -> None:
        if min(self.sweep, self.proposals) < 0 or self.sweep + self.proposals > 1:
            raise LedgerError(f"the shares {self.sweep} and {self.proposals} are not weights "
                              f"that sum to at most 1")

    @property
    def alternative(self) -> Fraction:
        """The share of one alternative of one round."""
        return self.proposals / (ROUNDS * ALTERNATIVES)


#: The arms of decision 2.
S1 = Shares(Fraction(1), Fraction(0))
S1H = Shares(Fraction(1, 2), Fraction(0))
H1 = Shares(Fraction(1, 2), Fraction(1, 2))


class Slot(NamedTuple):
    """An alternative's place in the reserve: its round (0 to 2) and its position (0 to 2)."""
    round: int
    alternative: int


@dataclass(frozen=True)
class Provenance:
    """Where an entry comes from: the sweep, or a round of proposals with its look, slot and the
    groups of the alternative the document is the union of."""
    source: str
    look: Optional[int] = None
    slot: Optional[Slot] = None
    groups: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Entry:
    """An entry: a document (its key: the sha256 of its canonical text), a weight, the boundary
    its evidence starts after, and its provenance. It is not changed after it is made."""
    document: str
    weight: Fraction
    start: int
    provenance: Provenance


@dataclass(frozen=True)
class UnionOf:
    """An admissible union of an alternative's groups and the document it gives."""
    document: str
    groups: Tuple[int, ...]


@dataclass(frozen=True)
class Ledger:
    """The ledger of one head structure. The sweep's members share its weight equally and start at
    boundary 0; they are counted (`pool`) and not listed. `entries` are the registered proposals,
    `spent` the slots used, with an entry or without. A value: `register` returns a new one, and
    nothing removes, raises or moves what is registered. A slot or a share that is not used is
    void."""
    head: str
    shares: Shares
    pool: int
    entries: Tuple[Entry, ...] = ()
    spent: Tuple[Slot, ...] = ()

    def __post_init__(self) -> None:
        if self.pool < 0:
            raise LedgerError(f"a pool of {self.pool}")
        if self.total > 1:
            raise LedgerError(f"the weights sum to {self.total}")

    @property
    def total(self) -> Fraction:
        """The registered weight."""
        return ((self.shares.sweep if self.pool else Fraction(0))
                + sum((e.weight for e in self.entries), Fraction(0)))

    def swept(self, document: str) -> Entry:
        """The entry of a member of the pool. An empty pool has none."""
        if not self.pool:
            raise LedgerError("the pool is empty: it has no entry")
        return Entry(document, self.shares.sweep / self.pool, 0, Provenance(SWEEP))

    def entries_of(self, document: str, in_pool: bool) -> Tuple[Entry, ...]:
        """The entries of a document: the sweep's when it is in the pool, then the registered
        ones in order. A document registered twice has two."""
        own = tuple(e for e in self.entries if e.document == document)
        return ((self.swept(document),) if in_pool else ()) + own

    def register(self, slot: Slot, look: int, start: int, union: Optional[UnionOf],
                 others: Sequence[Optional[UnionOf]]) -> "Ledger":
        """Spend a slot: half of its share goes to `union`, the union of all the alternative's
        remaining groups, and half is divided evenly among `others`, its other admissible unions.
        A None among them is one that was refused at registration: its share is void and goes to
        no other. None for the union, or no other, leaves that half void; both leave the whole
        slot void (a refused or an absent alternative). A slot is spent once."""
        self._free(slot)
        if start < 0:
            raise LedgerError(f"an evidence start of {start}")
        half = self.shares.alternative / 2
        made = [] if union is None else [(union, half)]
        made += [(u, half / len(others)) for u in others if u is not None]
        entries = tuple(Entry(u.document, w, start, Provenance(PROPOSAL, look, slot, u.groups))
                        for u, w in made if w)
        return replace(self, entries=self.entries + entries, spent=self.spent + (slot,))

    def _free(self, slot: Slot) -> None:
        if not (0 <= slot.round < ROUNDS and 0 <= slot.alternative < ALTERNATIVES):
            raise LedgerError(f"no such slot: {slot}")
        if slot in self.spent:
            raise LedgerError(f"{slot} is spent")


@dataclass(frozen=True)
class Ledgers:
    """The ledgers of one unit, keyed by the structure digest of the head, the number of rounds
    asked, and whether the unit is closed to tests. A head that is left keeps its ledger, and the
    ledger resumes when the head is reached again. The rounds are the unit's: a round asked is
    spent on whatever head it was asked. `closed` is set once, after a fault that may hide a draw,
    and is not taken back (P5)."""
    shares: Shares
    ledgers: Tuple[Ledger, ...] = ()
    rounds: int = 0
    closed: bool = False

    def __post_init__(self) -> None:
        heads = [x.head for x in self.ledgers]
        if len(set(heads)) != len(heads):
            raise LedgerError("two ledgers of one head")
        if not 0 <= self.rounds <= ROUNDS:
            raise LedgerError(f"{self.rounds} rounds asked")

    def of(self, head: str) -> Optional[Ledger]:
        return next((x for x in self.ledgers if x.head == head), None)

    def opened(self, head: str, pool: int) -> "Ledgers":
        """With a ledger for the head: the one it has, or a new one."""
        found = self.of(head)
        if found is not None:
            if found.pool != pool:
                raise LedgerError(f"the pool of a head is a function of its document: {pool} "
                                  f"members, and the ledger has {found.pool}")
            return self
        return replace(self, ledgers=self.ledgers + (Ledger(head, self.shares, pool),))

    def ask(self) -> Tuple[int, "Ledgers"]:
        """Spend a round: its number, and the ledgers after it."""
        if self.rounds == ROUNDS:
            raise LedgerError(f"the unit has asked its {ROUNDS} rounds")
        return self.rounds, replace(self, rounds=self.rounds + 1)

    def register(self, head: str, slot: Slot, look: int, start: int, union: Optional[UnionOf],
                 others: Sequence[Optional[UnionOf]]) -> "Ledgers":
        """Register an alternative of a round that was asked, on the ledger of the head."""
        if slot.round >= self.rounds:
            raise LedgerError(f"round {slot.round} was not asked")
        if any(slot in x.spent for x in self.ledgers):
            raise LedgerError(f"{slot} is spent")
        found = self.of(head)
        if found is None:
            raise LedgerError("no ledger is open for the head")
        new = found.register(slot, look, start, union, others)
        return replace(self, ledgers=tuple(new if x is found else x for x in self.ledgers))

    def close(self) -> "Ledgers":
        return replace(self, closed=True)

    def crosses(self, pairs: Sequence[Weighted], alpha: Fraction = ALPHA) -> bool:
        """`crosses` of a document's entries, and False for ever once the unit is closed: after a
        censored record no crossing is evaluated."""
        return not self.closed and crosses(pairs, alpha)


# ── 6. the event of the first-adoption bound (decision 3) ───────────────────────────────────
@dataclass(frozen=True)
class FirstAdoption:
    """The first structural transaction of a unit and what became of its change. It is logged and
    reported apart from every other confirmation. The bound alpha / `CONFIRMATION` is for the
    event `confirmed` of a unit that is `inside`, when the initial model is correct; whether it
    is, no learner knows."""
    head: str                                    # the initial model, by its structure digest
    changes: Tuple[str, ...]                     # the changes of the transaction, by event
    tested: bool                                 # its change crossed (stage T), and was not forced
    boundary: int                                # tau: where the confirmation segment starts
    restarted: bool = False                      # the segment moved before a verdict
    retried: bool = False                        # an earlier such transaction was aborted
    confirmed: Optional[bool] = None             # None: no verdict yet

    @property
    def outside(self) -> Tuple[str, ...]:
        """Why the unit is outside the bound; empty when it is inside."""
        reasons = []
        if len(self.changes) != 1:
            reasons.append(f"the transaction holds {len(self.changes)} changes")
        if not self.tested:
            reasons.append("the change was forced and not tested")
        if self.restarted:
            reasons.append("the confirmation segment was restarted")
        if self.retried:
            reasons.append("the transaction is a retry of an aborted one")
        return tuple(reasons)

    @property
    def inside(self) -> bool:
        return not self.outside

    def to_json(self) -> Dict[str, Any]:
        return {"head": self.head, "changes": list(self.changes), "tested": self.tested,
                "boundary": self.boundary, "restarted": self.restarted,
                "retried": self.retried, "confirmed": self.confirmed, "inside": self.inside,
                "outside": list(self.outside)}


__all__ = [
    "ALPHA", "ALTERNATIVES", "AnytimeError", "BetaFactor", "CONFIRMATION", "Entry",
    "FirstAdoption", "H1", "HIDDEN_PRIOR", "History", "IMPOSSIBLE", "Item", "Ledger",
    "LedgerError", "Ledgers", "MaximumFactor", "PROPOSAL", "Provenance", "Quantity", "ROUNDS",
    "Ratio", "S1", "S1H", "SWEEP", "Shares", "Slot", "Structure", "UnionOf", "Weighted",
    "crosses", "differing_items", "document_text", "law", "likelihood", "maximised", "predictor",
    "skill_item", "statistic", "structure", "text_sha256", "touched", "wealth",
]
