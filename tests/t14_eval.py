"""Phase T14 evaluation: gate items 5 to 11 and what is reported beside them (not a test module).

ADR `docs/decisions/T14_HYBRID_PROPOSALS.md`, decisions 6 and 8 and "Gate G-H". It reads the true
model and shares no code with the search: nothing here imports `pomdp.hybrid`, `pomdp.score`,
`pomdp.candidates` or `pomdp.learn`. What the search said of itself (that the order accepts an
alternative, a tie group, a preference, a proposer, that an answer is valid) comes in as data and is
no evidence that a model is right. That evidence is `tests/t13_eval.py`'s, unchanged.

    sign_flip_p, holm, ratio_interval, delta_interval        the statistics of the ADR
    Measure, run_of, sharing_patch, decision_of, first_patch_of, tie_of
                             the facts, from documents and the truth
    Run, Request, Decision, FirstPatch, Tie, Found           the facts of a set
    evaluate(sets, given)    the gate, the secondary items and the report, as JSON

Sets. The items are judged on the sets `A` and `B` (`Found.name`). Known cases are in no item, and
the null starts at 500 episodes are in none: a run is mandatory when its start is a new injection or
a null start and its size is 20 or 100.

Numbers. A verdict is decided on integers and fractions; a stored float is rounded to six decimals.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

from pomdp.fit import Episode
from tests import t13_eval as E
# Private to T13's evaluation, imported and not copied: the decision lists of a document, the
# percentiles, the block of measures of one arm and size and the gap to the oracle are computed by
# the same code in both phases.
from tests.t13_eval import _case_lists, _ends, _summary, _to_the_oracle

Json = Dict[str, Any]
K = TypeVar("K", bound=Hashable)

ARMS = ("S", "L", "LS", "H", "HT")
SIZES = (20, 100)                                     # of the mandatory runs
SETS = ("A", "B")
MET, MISSED, NO_CASE = E.MET, E.MISSED, E.NO_CASE
BETTER, WORSE, NOT_SEPARATED, NOT_EVALUATED = "better", "worse", "not separated", "not evaluated"
NO_VERDICT = "no verdict"
#: The two ends of a run that decision 5 counts, by the names of `pomdp.hybrid` (a test compares).
ROUNDS_USED, PATCH_LIMIT = "rounds used", "patch limit"


def shown(x: Any) -> Any:
    return None if x is None else round(float(x), E.DECIMALS)


# ── statistics ──────────────────────────────────────────────────────────────────────────────
RESAMPLES, SEED = 10_000, 14
LEVEL = Fraction(1, 20)


def sign_flip_p(d: Iterable[int]) -> Fraction:
    """The exact two-sided p of the paired test: the share of the 2^m assignments of signs to the m
    nonzero d for which |sum of ± d| >= |sum of d|; 1 when m = 0."""
    values = [x for x in d if x]
    ways = {0: 1}                                     # a sum -> the assignments that give it
    for x in values:
        after: Dict[int, int] = {}
        for total, n in ways.items():
            for new in (total + x, total - x):
                after[new] = after.get(new, 0) + n
        ways = after
    observed = abs(sum(values))
    return Fraction(sum(n for total, n in ways.items() if abs(total) >= observed),
                    2 ** len(values))


def holm(p_values: Mapping[K, Fraction], level: Fraction = LEVEL) -> FrozenSet[K]:
    """What Holm's procedure rejects: in increasing order the i-th of k p-values (from 0) is
    compared with level / (k - i), up to the first that is above. Equal p-values share one verdict:
    when the first of them passes, the others are compared with larger levels."""
    ordered = sorted(p_values.values())
    k, passed = len(ordered), 0
    while passed < k and ordered[passed] <= level / (k - passed):
        passed += 1
    limit = ordered[passed - 1] if passed else None
    return frozenset(key for key, p in p_values.items() if limit is not None and p <= limit)


@functools.lru_cache(maxsize=4)
def _resamples(n: int) -> Tuple[Tuple[int, ...], ...]:
    """The resamples of n units, each as how often a unit is drawn, from a fresh generator with the
    registered seed: the same for every interval over n units."""
    rng = random.Random(SEED)
    out = []
    for _ in range(RESAMPLES):
        drawn = [0] * n
        for i in rng.choices(range(n), k=n):
            drawn[i] += 1
        out.append(tuple(drawn))
    return tuple(out)


Ends = Optional[Tuple[Fraction, Fraction]]


def ratio_interval(units: Sequence[Tuple[int, int]]) -> Ends:
    """The 95% percentile interval of a ratio of sums, over whole units given as (numerator,
    denominator), its ends as fractions. A resample whose denominator is 0 has no ratio and is left
    out; None when all are."""
    values = []
    for drawn in _resamples(len(units)):
        den = sum(k * y for k, (_, y) in zip(drawn, units))
        if den:
            num = sum(k * x for k, (x, _) in zip(drawn, units))
            values.append((num / den, num, den))       # equal ratios are equal as floats
    if not values:
        return None
    (_, a, b), (_, c, d) = _ends(sorted(values))
    return Fraction(a, b), Fraction(c, d)


def delta_interval(d: Mapping[str, int], runs: Mapping[str, int]) -> Ends:
    """The same of Δ = Σ d_u / runs, with the runs of the units drawn."""
    return ratio_interval([(d[u], runs[u]) for u in sorted(runs)])


def _ends_shown(ends: Ends) -> Optional[List[float]]:
    return None if ends is None else [shown(x) for x in ends]


# ── the facts of a run ──────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Patch:
    """An applied patch: its proposers and what chose it in its tie group, as the search recorded
    them (None where the rule reads no score), and whether it is a sharing patch."""
    proposers: Tuple[str, ...]
    preference: Optional[str]
    sharing: bool


@dataclass(frozen=True)
class Run:
    """A run: T13's facts (which name its start, unit, evidence set, size and arm), its start with
    the role, its patches, its LLM rounds, how it ended, whether T10's tests are quiet on its last
    model (None without an LLM), and why it is incomplete (None: it is not). The facts of an
    incomplete run are those of its lineage up to its last patch."""
    facts: E.Facts
    start: E.Start
    patches: Tuple[Patch, ...] = ()
    rounds: int = 0
    end: str = ""
    quiet_at_end: Optional[bool] = None
    incomplete: Optional[str] = None

    @property
    def key(self) -> Tuple[str, str, int]:
        """What the arms have in common: the start, the evidence set and the size."""
        return self.facts.start, self.facts.evidence, self.facts.size

    @property
    def mandatory(self) -> bool:
        return _mandatory(self.start.role, self.facts.size)


def _mandatory(role: str, size: int) -> bool:
    return role in (E.NEW, E.NULL) and size in SIZES


@dataclass(frozen=True)
class Request:
    """A repair request, or a revise request, that a run used: the run (`arm`, `start`, `role`,
    `unit`, `evidence`, `size`), the round, the sha256 and the sample number it was asked with,
    whether it has an answer, whether that holds a valid alternative or says "no repair", the kinds
    of its refusals, and what it cost, retries included (`calls`). A request that several runs share
    has a row for each of them with the same answer."""
    arm: str
    start: str
    role: str
    unit: str
    evidence: str
    size: int
    round: int
    revise: bool
    sha256: str
    sample: int
    answered: bool
    valid: bool
    no_repair: bool
    refusals: Tuple[str, ...] = ()
    calls: int = 1
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0

    @property
    def id(self) -> Tuple[str, int]:
        return self.sha256, self.sample

    @property
    def run(self) -> Tuple[str, str, str, int]:
        return self.arm, self.start, self.evidence, self.size


@dataclass(frozen=True)
class Decision:
    """A valid alternative that a run was offered: the evidence set and size (D), the sha256 of the
    current document (M) and of the alternative's (M'), whether the order accepts it in this run (M'
    better than M on D, as the search says; it charges what the run's start model lacks, so two runs
    can differ) and its test verdict. `role` is that of the run's start."""
    role: str
    unit: str
    evidence: str
    size: int
    before: str
    after: str
    accepted: bool
    no_worse: bool

    @property
    def id(self) -> Tuple[str, int, str, str]:
        return self.evidence, self.size, self.before, self.after


@dataclass(frozen=True)
class FirstPatch:
    """The answer of a first round (the revised one when there is one): whether its first valid
    alternative gives a document family-equivalent to the true one, and whether that writes the
    removed element back. Both are false without a valid alternative."""
    start: str
    role: str
    unit: str
    evidence: str
    size: int
    family: bool
    written_back: bool


@dataclass(frozen=True)
class Tie:
    """The tie group of a patch of HT: whether it holds an LLM alternative, per candidate whether
    its result writes the removed element back, the applied one's place, and whether the model
    before the patch writes it already."""
    start: str
    role: str
    unit: str
    evidence: str
    size: int
    holds_llm: bool
    recovers: Tuple[bool, ...]
    applied: int
    before: bool


@dataclass(frozen=True)
class Found:
    """The facts of a set. `units` are all its units (the training streams of A, the models of B)
    and `unit` their name; `registered` the keys (start, evidence set, size) of its mandatory runs,
    from the protocol: each of `arms` has exactly one run for each, or the facts are refused. So
    they are when a run of an LLM arm has no first request, when a request is of no run, or when the
    runs with an unanswered request are not the incomplete ones. `oracle` is the held-out measure of
    the true document per (evidence set, size); `known` the names of the known cases per start;
    `arms` all five but on validation, which has the four LLM arms."""
    name: str
    unit: str
    units: Tuple[str, ...]
    registered: FrozenSet[Tuple[str, str, int]]
    runs: Tuple[Run, ...]
    requests: Tuple[Request, ...]
    decisions: Tuple[Decision, ...]
    first_patches: Tuple[FirstPatch, ...]
    ties: Tuple[Tie, ...]
    oracle: Mapping[Tuple[str, int], E.HeldOut]
    known: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    arms: Tuple[str, ...] = ARMS

    def __post_init__(self) -> None:
        named = {(r.facts.arm, *r.key): r for r in self.runs}
        if len(named) != len(self.runs):
            raise ValueError(f"{self.name}: a run is given twice")
        for arm in self.arms:
            found = {r.key for r in self.runs if r.facts.arm == arm and r.mandatory}
            if found != self.registered:
                raise ValueError(f"{self.name}: arm {arm} has not the registered mandatory runs: "
                                 f"{len(self.registered - found)} missing, "
                                 f"{len(found - self.registered)} not registered")
        rows: Tuple[Any, ...] = (*self.requests, *self.decisions, *self.first_patches, *self.ties)
        for unit in (*(r.facts.unit for r in self.runs), *(x.unit for x in rows)):
            if unit not in self.units:
                raise ValueError(f"{self.name}: unknown unit {unit!r}")
        for r in self.runs:
            if r.start.id != r.facts.start or r.facts.arm not in self.arms:
                raise ValueError(f"{self.name}: the run {r.facts.arm}, {r.key} is not named right")
        for q in self.requests:
            if q.run not in named or (q.role, q.unit) != (named[q.run].start.role,
                                                          named[q.run].facts.unit):
                raise ValueError(f"{self.name}: a request of no run: {q.run}")
        asked = {q.run for q in self.requests if q.round == 1 and not q.revise}
        silent = {q.run for q in self.requests if not q.answered}
        if silent != {k for k, r in named.items() if r.incomplete is not None}:
            raise ValueError(f"{self.name}: the runs with an unanswered request are not the "
                             f"incomplete ones")
        if asked != {k for k in named if k[0] != "S"}:
            raise ValueError(f"{self.name}: the runs with a first request are not those of the "
                             f"LLM arms")

    def of(self, arm: str, sizes: Iterable[int], roles: Iterable[str]) -> List[Run]:
        listed, said = tuple(sizes), tuple(roles)
        return [r for r in self.runs if r.facts.arm == arm and r.facts.size in listed
                and r.start.role in said]

    @property
    def sizes(self) -> List[int]:
        return sorted({r.facts.size for r in self.runs})


# ── from documents and the truth to the facts ───────────────────────────────────────────────
def _sites(document: Mapping[str, Any]) -> "Counter[str]":
    """How many sites name each parameter: cases of a decision list, entries of the hidden prior."""
    named = [h["p"] for h in document["problem"].get("hidden_prior", [])]
    named += [c["distribution"]["bernoulli"]["p"] for cases in _case_lists(document).values()
              for c in cases if "bernoulli" in c["distribution"]]
    return Counter(p["parameter"] for p in named if "parameter" in p)


def sharing_patch(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    """Decision 8: a parameter that `before` declares is named at more sites in `after`."""
    was, now = _sites(before), _sites(after)
    return any(now[q["name"]] > was[q["name"]] for q in before["domain"]["parameters"])


class Measure:
    """Documents on one evidence set and one test set: their posterior means on the evidence
    (`pomdp.fit.fit_parameters`) and their held-out measure, each computed once."""

    def __init__(self, episodes: Sequence[Episode], test: Mapping[E.Record, int]) -> None:
        self.episodes, self.test = episodes, test
        self._fits: Dict[str, Dict[str, Fraction]] = {}
        self._held: Dict[str, E.HeldOut] = {}

    def fit(self, document: Json) -> Dict[str, Fraction]:
        key = E.digest(document)
        if key not in self._fits:
            self._fits[key] = E.fitted_values(document, self.episodes)
        return self._fits[key]

    def __call__(self, document: Json) -> E.HeldOut:
        key = E.digest(document)
        if key not in self._held:
            self._held[key] = E.held_out(document, self.fit(document), self.test)
        return self._held[key]

    def no_worse(self, after: Json, before: Json) -> bool:
        """The test verdict of a decision: M' is no worse than M on the test records."""
        return self(after).no_worse_than(self(before))


def run_of(truth: E.Truth, start: E.Start, documents: Sequence[Json], *, unit: str, evidence: str,
           size: int, arm: str, records: FrozenSet[E.Record], measure: Measure,
           proposed: Sequence[Tuple[Tuple[str, ...], Optional[str]]] = (), rounds: int = 0,
           end: str = "", quiet_at_end: Optional[bool] = None, incomplete: Optional[str] = None,
           said: Optional[E.Said] = None) -> Run:
    """The facts of a run from the documents of its lineage, the start first and then the one after
    each patch; `proposed` gives (proposers, preference) per patch, `records` the distinct records
    of the evidence (`tests.t13_eval.records_of`) and `said` T13's report on the final document
    where one was made (item 5b of G-L reads it)."""
    if len(proposed) != len(documents) - 1:
        raise ValueError(f"{len(documents) - 1} patches and {len(proposed)} records of a proposer")
    facts = E.facts(truth, start, documents[0], documents[-1], unit=unit, evidence=evidence,
                    size=size, arm=arm, records=records, fit=measure.fit, measure=measure,
                    said=said)
    patches = tuple(Patch(tuple(who), chose, sharing_patch(x, y)) for (who, chose), x, y in
                    zip(proposed, documents, documents[1:]))
    return Run(facts, start, patches, rounds, end, quiet_at_end, incomplete)


def decision_of(measure: Measure, before: Json, after: Json, *, role: str, unit: str, evidence: str,
                size: int, accepted: bool) -> Decision:
    """A decision with its test verdict; `measure` is that of its evidence set and size."""
    return Decision(role, unit, evidence, size, E.digest(before), E.digest(after), accepted,
                    measure.no_worse(after, before))


def _writes(document: Json, start: E.Start) -> bool:
    return start.target is not None and start.target in E.elements(document)


def first_patch_of(truth: E.Truth, start: E.Start, document: Optional[Json], *, unit: str,
                   evidence: str, size: int) -> FirstPatch:
    """From the document of the first valid alternative (None: the answer has none)."""
    return FirstPatch(start.id, start.role, unit, evidence, size,
                      document is not None and truth.family(document).family,
                      document is not None and _writes(document, start))


def tie_of(start: E.Start, before: Json, members: Sequence[Json], applied: int, holds_llm: bool, *,
           unit: str, evidence: str, size: int) -> Tie:
    """From the document before the patch and the results of the tie group's candidates."""
    return Tie(start.id, start.role, unit, evidence, size, holds_llm,
               tuple(_writes(m, start) for m in members), applied, _writes(before, start))


# ── items 5, 6 and 11: thresholds on a ratio of sums ────────────────────────────────────────
def threshold_clause(rows: Iterable[Tuple[str, int, int]], found: Found, threshold: Fraction,
                     sense: str) -> Json:
    """A clause from (unit, numerator, denominator) rows: the ratio of sums judged on its point
    estimate. The interval is beside it and changes no verdict."""
    if sense not in (">=", "<="):
        raise ValueError(f"unknown sense {sense!r}")
    sums = {u: [0, 0] for u in found.units}
    for unit, x, y in rows:
        sums[unit][0] += x
        sums[unit][1] += y
    num, den = (sum(s[i] for s in sums.values()) for i in (0, 1))
    out: Json = {"numerator": num, "denominator": den, "threshold": str(threshold), "sense": sense,
                 "unit": found.unit, "units": len(found.units)}
    if not den:
        return {**out, "value": None, "interval": None, "verdict": NO_CASE}
    value = Fraction(num, den)
    good = value >= threshold if sense == ">=" else value <= threshold
    ends = ratio_interval([(sums[u][0], sums[u][1]) for u in sorted(sums)])
    out.update(value=shown(value), interval=_ends_shown(ends), verdict=MET if good else MISSED)
    if ends is not None and ends[0] <= threshold <= ends[1]:
        out["words"] = E.NOT_SEPARATED
    return out


R = TypeVar("R", Request, Decision)


def distinct(rows: Iterable[R], said: Callable[[R], Any]) -> List[R]:
    """One row per id, in the order they come; equal ids that say different things are refused."""
    out: Dict[Any, R] = {}
    for x in rows:
        first = out.setdefault(x.id, x)
        if (said(first), first.unit) != (said(x), x.unit):
            raise ValueError(f"two different rows of {x.id}")
    return list(out.values())


def _answer(q: Request) -> Any:
    return (q.answered, q.valid, q.no_repair, q.refusals, q.calls, q.tokens_in, q.tokens_out,
            q.seconds)


def first_answers(found: Found, sizes: Iterable[int]) -> List[Request]:
    """The distinct repair requests of the runs on new injections and null starts, of any round: a
    revise request asks for no first answer."""
    listed = tuple(sizes)
    return distinct((q for q in found.requests if not q.revise and q.size in listed
                     and q.role in (E.NEW, E.NULL)), _answer)


def item_5(found: Found, sizes: Iterable[int] = SIZES) -> Json:
    """The first answers with a valid alternative or "no repair", of the mandatory runs at the sizes
    20 and 100. One without an answer is not valid."""
    return threshold_clause(((q.unit, int(q.answered and (q.valid or q.no_repair)), 1)
                             for q in first_answers(found, sizes)), found, Fraction(4, 5), ">=")


#: The name under which `decisions`' second number is stored.
DIFFER = "accepted in one run and refused in another"


def decisions(found: Found, size: int) -> Tuple[List[Decision], int]:
    """The distinct decisions at a size, of the runs on new injections and null starts, and on how
    many of them two runs differ. A decision is accepted when the order accepts it in at least one
    run in which it was proposed (Amendment 2). Its test verdict is one for all runs."""
    rows = [d for d in found.decisions if d.size == size and d.role in (E.NEW, E.NULL)]
    said: Dict[Any, List[bool]] = {}
    for d in rows:
        said.setdefault(d.id, []).append(d.accepted)
    return ([dataclasses.replace(d, accepted=any(said[d.id]))
             for d in distinct(rows, lambda d: d.no_worse)],
            sum(len(set(x)) > 1 for x in said.values()))


def item_6(found: Found) -> Json:
    """The accepted decisions at 100 episodes whose test verdict is "no worse". Each incomplete
    mandatory run at that size adds an accepted decision that is worse. Beside it, per size: the
    decisions on which two runs differ."""
    rows = [(d.unit, int(d.no_worse), 1) for d in decisions(found, 100)[0] if d.accepted]
    rows += [(r.facts.unit, 0, 1) for r in found.runs
             if r.mandatory and r.facts.size == 100 and r.incomplete is not None]
    return {**threshold_clause(rows, found, Fraction(19, 20), ">="),
            DIFFER: {str(n): decisions(found, n)[1] for n in found.sizes}}


def false_change(r: Run) -> bool:
    """A null run whose final document is not family-equivalent to the true one, or that is
    incomplete."""
    return r.incomplete is not None or not r.facts.family


def item_11(found: Found) -> Json:
    return threshold_clause(((r.facts.unit, int(false_change(r)), 1) for r in
                             found.of("H", SIZES, (E.NULL,))), found, Fraction(1, 20), "<=")


# ── items 7 to 10: the paired test ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Difference:
    """Arm X against arm Y: per unit the difference of the counts, d_u, and the number of runs. The
    estimate, its direction and p come from the same d."""
    d: Mapping[str, int]
    runs: Mapping[str, int]

    @property
    def total(self) -> int:
        return sum(self.d.values())

    @property
    def m(self) -> int:
        """The units that differ."""
        return sum(1 for x in self.d.values() if x)

    @functools.cached_property
    def p(self) -> Fraction:
        return sign_flip_p(self.d.values())

    def described(self, interval: bool) -> Json:
        runs = sum(self.runs.values())
        out: Json = {"delta": shown(Fraction(self.total, runs)) if runs else None,
                     "difference of counts": self.total, "runs": runs, "units that differ": self.m,
                     "p": shown(self.p), "p exact": str(self.p)}
        if interval:
            out["interval"] = _ends_shown(delta_interval(self.d, self.runs))
        return out


def _good_family(r: Run) -> bool:
    return r.facts.family


def _good_written(r: Run) -> bool:
    return bool(r.facts.written_back)


def _every(r: Run) -> bool:
    return True


def _not_identifiable(r: Run) -> bool:
    return not r.facts.identifiable


@dataclass(frozen=True)
class Pairs:
    """Two arms over the same runs: with each incomplete pair counted -1 in its unit's d, and on the
    completed pairs alone."""
    counted: Difference
    completed: Difference
    incomplete: int


def pairs(found: Found, x: str, y: str, sizes: Iterable[int], roles: Iterable[str],
          good: Callable[[Run], bool], of: Callable[[Run], bool] = _every) -> Pairs:
    """The runs of arm x with those of arm y on the same start, evidence set and size. A run without
    its partner is an error."""
    listed, said = tuple(sizes), tuple(roles)
    first, second = ({r.key: r for r in found.of(arm, listed, said) if of(r)} for arm in (x, y))
    if set(first) != set(second):
        raise ValueError(f"{found.name}: {x} and {y} are not on the same runs: "
                         f"{sorted(set(first) ^ set(second))[:3]}")
    d, runs, d_done, runs_done = ({u: 0 for u in found.units} for _ in range(4))
    incomplete = 0
    for key, r in first.items():
        s, u = second[key], r.facts.unit
        runs[u] += 1
        if r.incomplete is not None or s.incomplete is not None:
            incomplete += 1
            d[u] -= 1
            continue
        runs_done[u] += 1
        d[u] += int(good(r)) - int(good(s))
        d_done[u] += int(good(r)) - int(good(s))
    return Pairs(Difference(d, runs), Difference(d_done, runs_done), incomplete)


@dataclass(frozen=True)
class Comparison:
    """A registered comparison of two arms on the injected starts."""
    item: str
    x: str
    y: str
    good: Callable[[Run], bool]
    of: Callable[[Run], bool]
    text: str


_FAMILY = "final document family-equivalent to the true one"
COMPARISONS = (
    Comparison("7", "LS", "L", _good_family, _every, _FAMILY),
    Comparison("8", "H", "S", _good_family, _every, _FAMILY),
    Comparison("9", "H", "LS", _good_family, _every, _FAMILY),
    Comparison("10", "HT", "H", _good_written, _not_identifiable,
               "removed element written back, over the targets that are not identifiable"))
PRIMARY, SECONDARY = ("8",), ("7", "9", "10")


def units_needed(clauses: int, level: Fraction = LEVEL) -> int:
    """The fewest units that differ with which a first rejection in a family of so many clauses is
    possible: the smallest p of m units is 2 / 2^m."""
    m = 1
    while Fraction(2, 2 ** m) > level / clauses:
        m += 1
    return m


def judge_family(family: Mapping[K, Pairs], level: Fraction = LEVEL) -> Dict[K, Json]:
    """The clauses of one family under Holm's procedure. A clause without a run is `no case` and
    leaves the family before the correction. A clause that holds an incomplete pair is `not
    evaluated`; it stays in the family with p = 1, so that it never makes the correction of the
    others milder. The direction of a rejected clause is the sign of the sum that p tests."""
    cases = {k: x for k, x in family.items() if any(x.counted.runs.values())}
    rejected = holm({k: Fraction(1) if x.incomplete else x.counted.p for k, x in cases.items()},
                    level)
    needed = units_needed(len(cases), level) if cases else 0
    out: Dict[K, Json] = {}
    for k, x in family.items():
        shows = x.counted.described(interval=True)
        if k not in cases:
            out[k] = {**shows, "verdict": NO_CASE}
            continue
        if x.incomplete:
            out[k] = {**shows, "verdict": NOT_EVALUATED, "incomplete pairs": x.incomplete,
                      "completed pairs alone": x.completed.described(interval=True)}
            continue
        verdict = (NOT_SEPARATED if k not in rejected else
                   BETTER if x.counted.total > 0 else WORSE)
        out[k] = {**shows, "verdict": verdict, "clauses in the family": len(cases)}
        if verdict == NOT_SEPARATED and x.counted.m < needed:
            # a clause after others that are rejected is compared with a larger level
            none = Fraction(2, 2 ** x.counted.m) > level / (len(cases) - len(rejected))
            out[k]["words"] = (
                f"units that differ: {x.counted.m}; a first rejection in this family needs at "
                f"least {needed}" + (": not separated by construction" if none else ""))
    return out


def paired_items(sets: Mapping[str, Found], items: Sequence[str]) -> Json:
    """The items of one family: each is met when a clause reads better and none reads worse. An item
    with a clause that is not evaluated has no verdict."""
    chosen = [c for c in COMPARISONS if c.item in items]
    judged = judge_family({
        (c.item, name): pairs(sets[name], c.x, c.y, SIZES, (E.NEW,), c.good, c.of)
        for c in chosen for name in sorted(sets)})
    out: Json = {}
    for c in chosen:
        clauses = {name: judged[c.item, name] for name in sorted(sets)}
        by = {v: [n for n, x in clauses.items() if x["verdict"] == v] for v in (
            BETTER, WORSE, NOT_EVALUATED)}
        out[c.item] = {
            "text": f"{c.x} - {c.y}: {c.text}", "clauses": clauses, "shown on": by[BETTER],
            "verdict": NO_VERDICT if by[NOT_EVALUATED] else
            MET if by[BETTER] and not by[WORSE] else MISSED}
    return out


# ── the gate ────────────────────────────────────────────────────────────────────────────────
GIVEN = ("1", "2", "3", "4")
TEXTS = {"5": "first answers with a valid alternative or \"no repair\"",
         "6": "decisions the order accepts at 100 episodes that are no worse on the test episodes",
         "11": "arm H, null starts: final document not family-equivalent to the true one"}


def _threshold_item(item: str, clauses: Json) -> Json:
    """Met when both clauses are; for item 6 a set without a case leaves the decision to the
    other."""
    verdicts = [x["verdict"] for x in clauses.values()]
    if item == "6":
        verdicts = [v for v in verdicts if v != NO_CASE]
    met = bool(verdicts) and all(v == MET for v in verdicts)
    return {"text": TEXTS[item], "clauses": clauses, "verdict": MET if met else MISSED}


def gate(sets: Mapping[str, Found], given: Mapping[str, str]) -> Json:
    """Gate G-H on the sets A and B, with the verdicts of items 1 to 4 as they are given: met when
    items 1 to 6, 8 and 11 are met and no mandatory run is incomplete. Items 7, 9 and 10 stand
    beside it and do not enter it."""
    if tuple(sorted(sets)) != SETS or any(f.name != n or f.arms != ARMS for n, f in sets.items()):
        raise ValueError(f"the gate is judged on the sets {SETS} with the arms {ARMS}, not on "
                         f"{[(n, f.name, f.arms) for n, f in sorted(sets.items())]}")
    if set(given) != set(GIVEN) or not set(given.values()) <= {MET, MISSED}:
        raise ValueError(f"the verdicts of the items {GIVEN} are {MET!r} or {MISSED!r}: {given}")
    items: Json = {i: {"verdict": given[i]} for i in GIVEN}
    for item, clause in (("5", item_5), ("6", item_6), ("11", item_11)):
        items[item] = _threshold_item(item, {n: clause(sets[n]) for n in SETS})
    items.update(paired_items(sets, PRIMARY))
    reasons = {n: Counter(r.incomplete for r in sets[n].runs
                          if r.mandatory and r.incomplete is not None) for n in SETS}
    count = sum(sum(c.values()) for c in reasons.values())
    met = not count and all(x["verdict"] == MET for x in items.values())
    return {"verdict": MET if met else MISSED, "items": items,
            "incomplete mandatory runs": {
                "count": count,
                "reasons": {n: dict(sorted(c.items())) for n, c in reasons.items()}},
            "secondary": paired_items(sets, SECONDARY)}


# ── what is reported beside the gate ────────────────────────────────────────────────────────
#: The measures of gate G-L that the ADR reports for every arm.
MEASURES = tuple(E.BY_NAME[n] for n in ("5a recall", "5a precision", "5b", "6", "7", "9"))
TOGETHER = "20 and 100"
EXPLORATORY = "exploratory"


def _share(rows: Sequence[Any], good: Callable[[Any], bool]) -> Json:
    n = sum(1 for x in rows if good(x))
    return {"n": n, "of": len(rows), "value": shown(Fraction(n, len(rows))) if rows else None}


def _without_verdict(clause: Json) -> Json:
    return {k: clause[k] for k in ("numerator", "denominator", "value", "interval", "threshold",
                                   "sense")}


def _counts(names: Iterable[str]) -> Dict[str, int]:
    return dict(sorted(Counter(names).items()))


def _by(patch: Patch) -> str:
    return " and ".join(patch.proposers)


def _groups(found: Found) -> Dict[str, Tuple[int, ...]]:
    return {TOGETHER: SIZES, **{str(n): (n,) for n in found.sizes}}


def measures(found: Found) -> Json:
    """Every arm at every size in T13's measures, over the new injections and the null starts, with
    the thresholds of gate G-L for reference and no verdict. An incomplete run counts as it stands,
    and their number is beside it. 5b reads T13's report: it is `not applicable` for an arm without
    one."""
    starts = list({r.start.id: r.start for r in found.runs}.values())
    table = E.Table([r.facts for r in found.runs], starts, found.units, found.unit)
    out: Json = {}
    for arm, n in itertools.product(ARMS, found.sizes):
        runs = found.of(arm, (n,), (E.NEW, E.NULL))
        if not runs:
            continue
        x: Json = {"runs": len(runs), "incomplete": sum(r.incomplete is not None for r in runs)}
        for item in MEASURES:
            rows = table.of(arm, n, lambda s, item=item: s.role in item.roles)  # type: ignore[misc]
            if item.reads_report and any(f.said is None for f in rows):
                x[item.name] = {"value": None, "verdict": E.NOT_APPLICABLE}
                continue
            x[item.name] = _without_verdict(threshold_clause(
                ((f.unit, *item.count(f)) for f in rows if item.of(f)), found, item.threshold,
                item.sense))
        x["new injections"] = _summary(table, arm, n, table.of(arm, n, lambda s: s.role == E.NEW))
        null = [r for r in runs if r.start.role == E.NULL]
        x["null starts"] = {
            "runs": len(null), "with an applied patch": sum(bool(r.patches) for r in null),
            "not family-equivalent": sum(not r.facts.family for r in null),
            "elements added": sum(r.facts.added for r in null),
            "true elements removed": sum(r.facts.removed_true for r in null),
            "no worse than the start": sum(r.facts.no_worse for r in null)}
        out.setdefault(arm, {})[str(n)] = x
    out["to the oracle"] = {n: {k: v for k, v in gaps.items() if k != "tabular"}
                            for n, gaps in _to_the_oracle(table, found.oracle, {}).items()}
    return out


def exploratory(found: Found) -> Json:
    """The comparisons that are in no family: the arms against S, each registered comparison at each
    size apart, every two arms on the null starts. Uncorrected and without a verdict; the completed
    pairs alone, with the number of the incomplete ones."""
    def row(x: str, y: str, sizes: Sequence[int], role: str, good: Callable[[Run], bool],
            of: Callable[[Run], bool] = _every) -> Json:
        p = pairs(found, x, y, sizes, (role,), good, of)
        return {**p.completed.described(interval=True), "incomplete pairs": p.incomplete,
                "standing": EXPLORATORY}
    injected: Json = {}
    for c in (*(Comparison("", x, "S", _good_family, _every, _FAMILY) for x in ("L", "LS", "HT")),
              *COMPARISONS):
        if not {c.x, c.y} <= set(found.arms):
            continue
        sizes: Dict[str, Tuple[int, ...]] = {str(n): (n,) for n in SIZES}
        for n, group in (sizes if c.item else {TOGETHER: SIZES, **sizes}).items():
            injected.setdefault(f"{c.x} - {c.y}: {c.text}", {})[n] = row(
                c.x, c.y, group, E.NEW, c.good, c.of)
    null: Json = {}
    for y, x in itertools.combinations(found.arms, 2):
        for n, group in _groups(found).items():
            if found.of(x, group, (E.NULL,)) or found.of(y, group, (E.NULL,)):
                null.setdefault(f"{x} - {y}: {_FAMILY}", {})[n] = row(x, y, group, E.NULL,
                                                                      _good_family)
    return {"injected starts": injected, "null starts": null}


def valid_first_answers(found: Found) -> Json:
    """Item 5's ratio at each size apart, and over every size with the exploratory null runs; no
    verdict."""
    groups = {**{str(n): (n,) for n in found.sizes}, "every size": tuple(found.sizes)}
    return {n: _without_verdict(item_5(found, group)) for n, group in groups.items()}


def patch_accuracy(found: Found) -> Json:
    """Semantic model-patch accuracy of the first round, on the new injections; one row per start,
    evidence set and size, whose first request is one for all arms."""
    rows = [x for x in dict.fromkeys(found.first_patches) if x.role == E.NEW]
    if len({(x.start, x.evidence, x.size) for x in rows}) != len(rows):
        raise ValueError(f"{found.name}: two first answers of one start")
    return {n: {"family-equivalent": _share(own, lambda x: x.family),
                "removed element written back": _share(own, lambda x: x.written_back)}
            for n, group in _groups(found).items() if (own := [x for x in rows if x.size in group])}


def preference_row(found: Found) -> Json:
    """The patches of HT on the new injections whose tie group has two or more candidates and holds
    an LLM alternative: how often the applied one writes the removed element back, beside the sum
    of the probabilities that a uniform choice from the group does."""
    out: Json = {}
    for n, group in _groups(found).items():
        rows = [t for t in found.ties if t.role == E.NEW and t.size in group and t.holds_llm
                and len(t.recovers) > 1]
        expected = sum((Fraction(sum(t.recovers), len(t.recovers)) for t in rows), Fraction(0))
        out[n] = {"written back": sum(t.recovers[t.applied] for t in rows), "patches": len(rows),
                  "expected of a uniform choice": shown(expected), "expected exact": str(expected),
                  "patches on a model that writes it already": sum(t.before for t in rows)}
    return out


def proposers(found: Found) -> Json:
    """Who proposed the applied patches and what chose them, per arm, role and size."""
    out: Json = {}
    for arm, role, n in itertools.product(ARMS, (E.NEW, E.NULL, E.KNOWN), found.sizes):
        patches = [p for r in found.of(arm, (n,), (role,)) for p in r.patches]
        if patches:
            out.setdefault(arm, {}).setdefault(role, {})[str(n)] = {
                "proposers": _counts(map(_by, patches)),
                "preference": _counts(p.preference or "not scored" for p in patches)}
    return out


def decision_table(found: Found) -> Json:
    """The distinct decisions by size, accepted or refused by the order, with their test verdict,
    and the number on which two runs differ."""
    out: Json = {}
    for n in found.sizes:
        rows, differ = decisions(found, n)
        out[str(n)] = {**{name: _share([d for d in rows if d.accepted == accepted],
                                       lambda d: d.no_worse)
                          for name, accepted in (("accepted, no worse", True),
                                                 ("refused, no worse", False))}, DIFFER: differ}
    return out


def null_starts(found: Found) -> Json:
    """Per arm and size the null runs that changed the family, and the answers of their first round
    (the revised one when there is one) that are "no repair"."""
    last: Dict[Any, Request] = {}
    for q in found.requests:
        if q.role == E.NULL and q.round == 1 and (q.revise or q.run not in last):
            last[q.run] = q
    out: Json = {}
    for arm, n in itertools.product(ARMS, found.sizes):
        runs = found.of(arm, (n,), (E.NULL,))
        if runs:
            answers = [q for q in last.values() if q.arm == arm and q.size == n and q.answered]
            out.setdefault(arm, {})[str(n)] = {
                "not family-equivalent": _share(runs, lambda r: not r.facts.family),
                "incomplete": sum(r.incomplete is not None for r in runs),
                "first round \"no repair\"": _share(answers, lambda q: q.no_repair)}
    return out


def sharing(found: Found) -> Json:
    """Decision 8: the null runs per arm and size with a false structural change, those whose
    lineage holds a sharing patch, and the proposers of these patches."""
    out: Json = {}
    for arm, n in itertools.product(ARMS, found.sizes):
        runs = found.of(arm, (n,), (E.NULL,))
        if runs:
            held = [r for r in runs if any(p.sharing for p in r.patches)]
            out.setdefault(arm, {})[str(n)] = {
                "runs": len(runs), "with a false structural change": sum(
                    not r.facts.family for r in runs),
                "with a sharing patch": len(held),
                "with both": sum(not r.facts.family for r in held),
                "proposers of the sharing patches": _counts(
                    _by(p) for r in held for p in r.patches if p.sharing)}
    return out


def _usage(rows: Iterable[Request]) -> Json:
    """The requests of some rows, each once, and what they cost."""
    asked = distinct(rows, _answer)
    return {"requests": len(asked), "revise requests": sum(q.revise for q in asked),
            "calls, retries included": sum(q.calls for q in asked),
            "without an answer": sum(not q.answered for q in asked),
            "tokens in": sum(q.tokens_in for q in asked),
            "tokens out": sum(q.tokens_out for q in asked),
            "seconds": shown(math.fsum(q.seconds for q in asked))}


def usage(found: Found) -> Json:
    """Decision 5, "as used": per arm over all its runs, and the distinct requests of the set."""
    out: Json = {}
    for arm in found.arms:
        runs = [r for r in found.runs if r.facts.arm == arm]
        out[arm] = {
            "runs": len(runs), **_usage(q for q in found.requests if q.arm == arm),
            "rounds": sum(r.rounds for r in runs),
            "patches by proposer": _counts(_by(p) for r in runs for p in r.patches),
            "ended by the limit of rounds": sum(r.end == ROUNDS_USED for r in runs),
            "ended by the limit of patches": sum(r.end == PATCH_LIMIT for r in runs),
            "incomplete": sum(r.incomplete is not None for r in runs)}
    out["L"]["tests quiet at the end and not family-equivalent"] = sum(
        bool(r.quiet_at_end) and not r.facts.family for r in found.runs
        if r.facts.arm == "L" and r.incomplete is None)
    out["distinct"] = _usage(found.requests)
    return out


def refusals(found: Found) -> Json:
    """The refusals by kind over the distinct requests, of the first answers and of the revised
    ones."""
    asked = distinct(found.requests, _answer)
    return {name: _counts(k for q in asked if q.revise == revise for k in q.refusals)
            for name, revise in (("first answers", False), ("revised answers", True))}


def regression_rows(found: Found) -> Json:
    """The known cases by start, with their names: rows, no evidence."""
    out: Json = {}
    for arm in ARMS:
        for r in found.of(arm, found.sizes, (E.KNOWN,)):
            x = out.setdefault(r.start.id, {"names": list(found.known.get(r.start.id, ())),
                                            "arms": {}})
            y = x["arms"].setdefault(arm, {}).setdefault(str(r.facts.size), Counter())
            y.update({"runs": 1, "written back": int(bool(r.facts.written_back)),
                      "family-equivalent": int(r.facts.family),
                      "identifiable": int(r.facts.identifiable), "elements added": r.facts.added,
                      "incomplete": int(r.incomplete is not None)})
    for x in out.values():
        x["arms"] = {arm: {n: dict(y) for n, y in by.items()} for arm, by in x["arms"].items()}
    return out


def report(found: Found) -> Json:
    """What the ADR reports of a set beside the gate."""
    return {"measures": measures(found), "exploratory": exploratory(found),
            "valid first answers": valid_first_answers(found),
            "patch accuracy of the first round": patch_accuracy(found),
            "preference": preference_row(found), "proposers": proposers(found),
            "decisions": decision_table(found), "null starts": null_starts(found),
            "parameter sharing": sharing(found), "usage": usage(found),
            "refusals": refusals(found), "regression rows": regression_rows(found)}


def evaluate(sets: Mapping[str, Found], given: Mapping[str, str]) -> Json:
    """The gate on A and B, and the report of each set."""
    return {"gate": gate(sets, given), "reported": {n: report(sets[n]) for n in SETS}}
