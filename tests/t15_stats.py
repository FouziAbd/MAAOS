"""Phase T15 statistics: the procedure, its verification, its calibration, its power (not a test).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 13 and 14.3. Synthetic data
only: nothing here reads a model, a trace, a validation set or a final set.

    Sample, sample_of          unit differences as integers of 10^-9, start by start
    t_star, resampled, enumerated
                               the kernel: t* of given resamples; random ones; every one
    Reference, Statistic, decide, analyse
                               the decision: ranks, p-values, evaluability, interval
    ENDPOINTS, holm, sensitivity
                               the endpoints of 14.3, the family of seven, the analyses of 13.4
    candidates, select_design, loss_free_bound
                               the designs of 13.6: exclusion, order, fallback; the bound under C5
    NULLS, MAP, STANDARD, run_cells
                               the calibration: C1 to C9 and the nulls of the secondary endpoints
    power_study                13.7, on validation-shaped input that the caller supplies

The Monte Carlo procedure, the enumeration and the tests of the ranks go through one `decide`. The
kernel only turns resamples into values of t*.

Seeds. Every random stream is `generator(label)`: the sha256 of a text that names the stage, the
endpoint, the null, the design, the block of replications and the use. No function takes a seed for
a calibration cell and none runs a cell again with another one; a second run repeats the first.

What is claimed. The procedure is valid approximately. A calibration gives rejection rates under the
nulls it names and under no other.

    OPENBLAS_NUM_THREADS=1 python -B -m tests.t15_stats --benchmark
    OPENBLAS_NUM_THREADS=1 python -B -m tests.t15_stats --map --workers 3 [--out DIR]
    python -B -m tests.t15_stats --analysis
    python -B -m tests.t15_stats --regeneration DIR DIR

Stage 2 (`STANDARD`) is code and has no command: it belongs to the protocol freeze.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import pathlib
import platform
import pwd
import re
import resource
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from multiprocessing.connection import Connection, wait
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

Json = Dict[str, Any]
Number = Union[int, float, Fraction]
Design = Tuple[int, ...]                              # the units of each start

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "docs/thesis/results/t15/calibration"

SCALE = 10 ** 9                                       # a unit difference is an integer of 10^-9
TAIL = Fraction(1, 40)                                # one-sided 0.025
B_REGISTERED, B_MAP = 9_999, 999
UPPER, LOWER, TWO = "upper", "lower", "two-sided"

EXACT_DOUBLE = 2 ** 53                                # every integer up to here is a double
INT64 = 2 ** 63 - 1


def generator(*label: str) -> np.random.Generator:
    """The one source of randomness: a PCG64 stream whose seed is the digest of its label."""
    text = "|".join(("t15",) + label)
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(seed))


SEED_RULE = ("PCG64 seeded with the first 16 bytes of sha256('t15|calibration|stage=<stage>|"
             "item=<item>|null=<null>|design=<starts>x<units>|block=<k>|use=<use>'), a block being "
             "100 replications; uses: data, resample-<B>")


def bounded(size: int, limit: int, what: str) -> None:
    """Asserted before a fixed-width intermediate is formed: its largest possible size fits."""
    if size > limit:
        raise OverflowError(f"{what}: up to {size}, above {limit}")


# ── samples ─────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class Sample:
    """The differences of every start, one start after another, as integers of 1/scale."""
    values: np.ndarray                                # int64
    units: Design
    scale: int = SCALE

    def __post_init__(self) -> None:
        if self.values.dtype != np.int64 or self.values.shape != (sum(self.units),):
            raise ValueError("a sample is a flat int64 array with one value for each unit")

    @property
    def offsets(self) -> List[int]:
        return [0, *itertools.accumulate(self.units)][:-1]

    @property
    def largest(self) -> int:
        """The largest magnitude of a value."""
        return max(abs(int(self.values.max())), abs(int(self.values.min())))

    def of_start(self, s: int) -> List[int]:
        at = self.offsets[s]
        return [int(x) for x in self.values[at:at + self.units[s]]]


def sample_of(starts: Sequence[Sequence[Number]]) -> Sample:
    """Each difference rounded to 10^-9 from its exact value (a float is the fraction it is)."""
    flat = [round(Fraction(x) * SCALE) for start in starts for x in start]
    bounded(max((abs(x) for x in flat), default=0), INT64, "a unit difference")
    return Sample(np.array(flat, np.int64), tuple(len(start) for start in starts))


# ── the kernel ──────────────────────────────────────────────────────────────────────────────
class Digits:
    """A sample prepared so that every sum of a resample is exact, in any order of summation.

    A value is centred on the first value of its start, c = x - x_1, and written c = h·2^k + m with
    0 <= m < 2^k. A resample of a start that draws unit i w_i times has the sums Σw·h, Σw·m, Σw·h²,
    Σw·h·m and Σw·m², which are integers, and

        n·Σw·c² - (Σw·c)² = 4^k·P1 + 2^(k+1)·P2 + P3,
        P1 = n·Σw·h² - (Σw·h)²,  P2 = n·Σw·h·m - Σw·h·Σw·m,  P3 = n·Σw·m² - (Σw·m)².

    All of them are held in doubles and are at most n²·max(|h|, m)², which is checked to be at most
    2^53: no square is accumulated in a fixed-width integer and no sum is rounded. Only the last
    line, the quotients and the root round. P1 = P3 = 0 exactly when all drawn values are equal, so
    the variance of a resampled start is zero exactly when its largest and smallest values agree.
    """

    def __init__(self, sample: Sample) -> None:
        units, x = sample.units, sample.values
        n, starts, largest = max(units), len(units), sample.largest
        bounded(2 * largest, INT64, "a centred value")
        c = x - np.repeat(x[sample.offsets], units)
        spread = max(abs(int(c.max())), abs(int(c.min())))
        self.k = (spread.bit_length() + 1) // 2
        high, low = c >> self.k, c & ((1 << self.k) - 1)
        digit = max(abs(int(high.max())), abs(int(high.min())), int(low.max()))
        bounded(n * n * digit * digit, EXACT_DOUBLE, "a sum of products of digits")
        bounded(n * spread, EXACT_DOUBLE, "a sum of centred values")
        self.common = math.lcm(*units)
        self.weight = [self.common // m for m in units]
        bounded(2 * starts * self.common * spread, INT64, "the difference of two estimates")
        bounded(starts * self.common * largest, INT64, "an estimate")
        h, m = high.astype(float), low.astype(float)
        self.table = np.stack([h, m, h * h, h * m, m * m], axis=1)
        self.units, self.offsets = units, sample.offsets
        self.observed = [int(v) for v in np.add.reduceat(c, sample.offsets)]
        self.total = sum(w * int(v) for w, v in
                         zip(self.weight, np.add.reduceat(x, sample.offsets)))

    def sums(self, s: int, index: np.ndarray) -> Tuple[np.ndarray, ...]:
        """For the resamples of start s given as rows of unit numbers: Σw·h, Σw·m, P1, P2 and P3,
        all exact."""
        n = self.units[s]
        table = self.table[self.offsets[s]:self.offsets[s] + n]
        parts = []
        for at in range(0, len(index), ROWS):         # slices that fit the cache; same result
            rows = index[at:at + ROWS]
            cell = rows + (np.arange(len(rows)) * n)[:, None]
            drawn = np.bincount(cell.ravel(), minlength=len(rows) * n)
            parts.append(drawn.reshape(len(rows), n).astype(float) @ table)
        h, m, hh, hm, mm = (np.concatenate(parts) if len(parts) > 1 else parts[0]).T
        return h, m, n * hh - h * h, n * hm - h * m, n * mm - m * m

    def start(self, s: int, index: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For the resamples of start s: the sum of the centred values (exact), n·Σc² - (Σc)², and
        whether all drawn values are equal."""
        h, m, p1, p2, p3 = self.sums(s, index)
        square = (p1 * 4.0 ** self.k + p2 * 2.0 ** (self.k + 1)) + p3
        return (h * 2.0 ** self.k + m).astype(np.int64), square, (p1 == 0) & (p3 == 0)

    def exactly(self, resamples: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """For each resample, in arbitrary-precision integers: the numerator of D* - D, and V* times
        one positive number that is the same for every resample."""
        def whole(x: np.ndarray) -> np.ndarray:
            return x.astype(np.int64).astype(object)
        scales = [n * n * (n - 1) for n in self.units]
        common = math.lcm(*scales)
        shift: Any = 0
        spread: Any = 0
        for s, index in enumerate(resamples):
            h, m, p1, p2, p3 = map(whole, self.sums(s, index))
            shift = shift + self.weight[s] * (h * 2 ** self.k + m - self.observed[s])
            spread = spread + common // scales[s] * (
                p1 * 4 ** self.k + p2 * 2 ** (self.k + 1) + p3)
        return shift, spread


ROWS = 1_000


def studentized(numerator: np.ndarray, common: int, spread: np.ndarray) -> np.ndarray:
    """(numerator / common) / √spread: one path for the statistic and for its resamples, so that
    equal numbers give equal results."""
    return numerator.astype(float) / common / np.sqrt(spread)


def t_star(digits: Digits, resamples: Sequence[np.ndarray]) -> np.ndarray:
    """t* = (D* - D)/√V* of each resample; `resamples[s]` has a row of unit numbers of start s for
    each. Where V* = 0 it is +∞, 0 or -∞ by the sign of D* - D in arbitrary-precision integers."""
    count = len(resamples[0])
    shift, spread = np.zeros(count, np.int64), np.zeros(count)
    flat, sums = np.ones(count, bool), []
    for s, index in enumerate(resamples):
        n = digits.units[s]
        total, square, constant = digits.start(s, index)
        shift += digits.weight[s] * (total - digits.observed[s])
        spread += square / (n * n * (n - 1))
        flat &= constant
        sums.append(total)
    out = np.empty(count)
    out[~flat] = studentized(shift[~flat], digits.common, spread[~flat])
    for r in np.flatnonzero(flat):
        exact = sum(w * (int(total[r]) - seen)
                    for w, total, seen in zip(digits.weight, sums, digits.observed))
        out[r] = math.copysign(math.inf, exact) if exact else 0.0
    return out


def drawn(digits: Digits, rng: np.random.Generator, count: int) -> List[np.ndarray]:
    """`count` resamples of the units within each start."""
    return [rng.integers(0, n, size=(count, n), dtype=np.uint16) for n in digits.units]


def resampled(digits: Digits, rng: np.random.Generator, count: int) -> np.ndarray:
    """t* of `count` resamples of the units within each start."""
    return t_star(digits, drawn(digits, rng, count))


ENUMERATION_LIMIT = 2 ** 20


def every_resample(digits: Digits) -> List[np.ndarray]:
    """Every resample of a small design, one row for each of the Π n^n equally likely ways to draw
    the units."""
    ways = [n ** n for n in digits.units]
    if math.prod(ways) > ENUMERATION_LIMIT:
        raise ValueError(f"{math.prod(ways)} resamples are too many to enumerate")
    rows = np.indices(ways).reshape(len(ways), -1)
    return [np.array(list(itertools.product(range(n), repeat=n)), np.int64)[row]
            for n, row in zip(digits.units, rows)]


def enumerated(digits: Digits) -> np.ndarray:
    """t* of every resample of a small design: its exact distribution."""
    return t_star(digits, every_resample(digits))


# ── the decision ────────────────────────────────────────────────────────────────────────────
def ranks(count: int, tail: Fraction = TAIL) -> Tuple[int, int]:
    """The ranks of q_lo and q_hi among `count` ordered values, from the smallest: tail·(count + 1)
    and (1 - tail)·(count + 1), and where these are not integers the next rank outwards."""
    low = math.floor(tail * (count + 1))
    if low < 1:
        raise ValueError(f"{count} resamples are too few for a tail of {tail}")
    return low, count + 1 - low


@dataclass(frozen=True, eq=False)
class Reference:
    """The values of t* in the order of the extended reals, infinite ones in their place."""
    ordered: np.ndarray

    @staticmethod
    def of(values: Iterable[float]) -> "Reference":
        ordered = np.sort(np.asarray(values, float))
        if np.isnan(ordered).any():
            raise ValueError("a value of t* is undefined")
        return Reference(ordered)

    def quantiles(self, tail: Fraction = TAIL) -> Tuple[float, float]:
        low, high = ranks(len(self.ordered), tail)
        return float(self.ordered[low - 1]), float(self.ordered[high - 1])

    def p_upper(self, t: float) -> Fraction:
        """(1 + #{t* >= t})/(B + 1)."""
        above = len(self.ordered) - int(np.searchsorted(self.ordered, t, "left"))
        return Fraction(1 + above, len(self.ordered) + 1)

    def p_lower(self, t: float) -> Fraction:
        """(1 + #{t* <= t})/(B + 1)."""
        below = int(np.searchsorted(self.ordered, t, "right"))
        return Fraction(1 + below, len(self.ordered) + 1)

    def infinite(self) -> Tuple[int, int]:
        """How many values are -∞ and how many are +∞."""
        return int((self.ordered == -math.inf).sum()), int((self.ordered == math.inf).sum())


@dataclass(frozen=True)
class Statistic:
    """D = (1/S) Σ_s mean_s and V = (1/S²) Σ_s var_s/n_s of a sample with V > 0."""
    numerator: int                                    # D = numerator/denominator, exact
    denominator: int
    common: int
    spread: float                                     # V = spread/(S·scale)²

    @staticmethod
    def of(sample: Sample, digits: Digits) -> "Statistic":
        spread = np.zeros(1)
        for s, n in enumerate(sample.units):
            spread += digits.start(s, np.arange(n)[None, :])[1] / (n * n * (n - 1))
        return Statistic(digits.total, len(sample.units) * digits.common * sample.scale,
                         digits.common, float(spread[0]))

    @property
    def estimate(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    @property
    def root(self) -> float:                          # √V
        return math.sqrt(self.spread) * self.common / self.denominator

    def t(self, null: Fraction) -> float:
        """(D - δ0)/√V."""
        exact = self.numerator - null * self.denominator
        if exact.denominator != 1:
            raise ValueError(f"the null value {null} is not a multiple of the unit of the data")
        bounded(abs(int(exact)), INT64, "D - δ0")
        return float(studentized(np.array([int(exact)], np.int64), self.common,
                                 np.array([self.spread]))[0])


#: Two values of t closer than this, relative to their size, are compared in integers. The rounding
#: of the kernel is far below it.
NEAR = 1e-9


def reference_for(digits: Digits, statistic: Statistic, null: Fraction,
                  resamples: Sequence[np.ndarray]) -> Reference:
    """The values of t* that t is compared with. Equal variances of different samples can round to
    different doubles, so every t* close to t is compared with it in integers: one that is equal to
    t is entered as t, and one that is not stands on its own side of it. A tie is then a tie in the
    p-value and in the quantile alike."""
    values, t = t_star(digits, resamples), statistic.t(null)
    near = np.flatnonzero(np.abs(values - t) <= NEAR * abs(t))
    if t and near.size:                               # t* = 0 is exact: D* = D
        shift, spread = digits.exactly([index[near] for index in resamples])
        _, own = digits.exactly([np.arange(n)[None, :] for n in digits.units])
        exact = int(statistic.numerator - null * statistic.denominator)
        ahead = shift * shift * own[0] - exact * exact * spread          # |t*| against |t|
        above, below = ahead * (1 if t > 0 else -1) > 0, ahead * (1 if t > 0 else -1) < 0
        values[near] = np.where(
            above, np.maximum(values[near], np.nextafter(t, math.inf)),
            np.where(below, np.minimum(values[near], np.nextafter(t, -math.inf)), t))
    return Reference.of(values)


@dataclass(frozen=True)
class Endpoint:
    """One row of 14.3. `null` is δ0 and `direction` the side on which H0 is rejected."""
    item: str
    null: Fraction
    direction: str
    holm: bool = False                                # enters the family through its p-value
    discordant: int = 0                               # the least number of nonzero differences
    live: bool = False                                # judged only with at most 5% incomplete

    @property
    def tails(self) -> Tuple[str, ...]:
        return (UPPER, LOWER) if self.direction == TWO else (self.direction,)


ZERO = Fraction(0)
ENDPOINTS: Dict[str, Endpoint] = {e.item: e for e in (
    Endpoint("4", ZERO, UPPER),
    Endpoint("5", Fraction(-1, 20), UPPER, holm=True),
    Endpoint("6", ZERO, UPPER),
    Endpoint("7", Fraction(-1, 10), UPPER, holm=True, discordant=10),
    Endpoint("8", ZERO, LOWER, holm=True, discordant=10),
    Endpoint("9", ZERO, UPPER, holm=True),
    Endpoint("11a", ZERO, TWO, holm=True, live=True),
    Endpoint("11b", ZERO, TWO, holm=True, live=True),
    Endpoint("12", ZERO, UPPER, holm=True),
)}
FAMILY = tuple(item for item, e in ENDPOINTS.items() if e.holm)
INCOMPLETE_LIMIT = Fraction(1, 20)

TOO_FEW_PAIRS = "a start has fewer than two complete pairs"
NO_VARIANCE = "the variance is zero"
INFINITE = "the quantile of the test is infinite"
FEW_DISCORDANT = "fewer than 10 discordant units"
MANY_INCOMPLETE = "more than 5 percent of the units are incomplete"
NO_DESIGN = "the sample does not have a design selected under 13.6"


@dataclass(frozen=True)
class Outcome:
    """What the procedure gives for one endpoint on one sample. `tails` are the sides of the test on
    which its one-sided p is at most 0.025; the decision of a member of the family is `holm`'s. An
    outcome that is not evaluable says why, rejects nothing, and has no numbers it cannot have.
    `infinite` are the sides of the test on which the quantile is infinite."""
    endpoint: Endpoint
    not_evaluable: Optional[str]
    tails: Tuple[str, ...] = ()
    estimate: Optional[Fraction] = None
    root: Optional[float] = None
    t: Optional[float] = None
    p: Optional[Fraction] = None                      # of the endpoint's own direction
    quantiles: Optional[Tuple[float, float]] = None
    infinite: Tuple[str, ...] = ()
    reference: Optional[Reference] = None

    @property
    def rejects(self) -> bool:
        return bool(self.tails)

    def interval(self, tail: Fraction = TAIL) -> Tuple[float, float]:
        """[D - √V·q_hi, D - √V·q_lo], written δ0 + √V·(t - q) so that with δ0 = 0 the sign of an
        end is the sign of t - q. An infinite quantile gives an unbounded end."""
        if self.reference is None or self.t is None or self.root is None:
            raise ValueError(f"no interval: {self.not_evaluable}")
        low, high = self.reference.quantiles(tail)
        null = float(self.endpoint.null)
        return null + self.root * (self.t - high), null + self.root * (self.t - low)


BONFERRONI_TAIL = Fraction(1, 20) / len(FAMILY) / 2
UNADJUSTED_LABEL = "unadjusted 95 percent interval"
BONFERRONI_LABEL = ("Bonferroni interval at level 1 - 0.05/7, simultaneous over the seven "
                    "endpoints; it need not agree with the Holm decision")


def intervals(outcome: Outcome) -> Json:
    """The unadjusted interval of an endpoint and, for a member of the family, the simultaneous
    one, each under its name."""
    out: Json = {UNADJUSTED_LABEL: outcome.interval()}
    if outcome.endpoint.holm:
        out[BONFERRONI_LABEL] = outcome.interval(BONFERRONI_TAIL)
    return out


def decide(statistic: Statistic, reference: Reference, endpoint: Endpoint) -> Outcome:
    """The registered decision, on a statistic with V > 0 and its reference values. H0 is rejected
    on the upper side when p <= 0.025, which is the event t > q_hi, and on the lower side when
    p_low <= 0.025, the event t < q_lo; a tie rejects nothing. An endpoint decided at the fixed
    level is not evaluable when a quantile its decision uses is infinite in the direction of the
    test. A member of the family is judged through its p-value, which counts infinite values by
    their place."""
    t = statistic.t(endpoint.null)
    p = {UPPER: reference.p_upper(t), LOWER: reference.p_lower(t)}
    low, high = reference.quantiles()
    unbounded = {UPPER: high == math.inf, LOWER: low == -math.inf}
    infinite = tuple(tail for tail in endpoint.tails if unbounded[tail])
    reason = INFINITE if infinite and not endpoint.holm else None
    tails = tuple(tail for tail in endpoint.tails if p[tail] <= TAIL)
    own = min(p[tail] for tail in endpoint.tails)
    return Outcome(endpoint, reason, () if reason else tails, statistic.estimate, statistic.root,
                   t, min(Fraction(1), 2 * own) if endpoint.direction == TWO else own,
                   (low, high), infinite, reference)


def zero_variance(sample: Sample) -> bool:
    """V = 0: the largest and the smallest value of every start are equal, as integers."""
    highest = np.maximum.reduceat(sample.values, sample.offsets)
    return bool((highest == np.minimum.reduceat(sample.values, sample.offsets)).all())


def shortfall(endpoint: Endpoint, sample: Sample, *, incomplete: int = 0) -> Optional[str]:
    """The minimum of the endpoint that the sample does not meet. `incomplete` counts the units left
    out because an arm of theirs is incomplete. A start is never dropped or reweighted for it: one
    with fewer than two pairs makes the endpoint not evaluable."""
    if not sample.units or min(sample.units) < 2:
        return TOO_FEW_PAIRS
    if int(np.count_nonzero(sample.values)) < endpoint.discordant:
        return FEW_DISCORDANT
    if endpoint.live and incomplete > INCOMPLETE_LIMIT * (len(sample.values) + incomplete):
        return MANY_INCOMPLETE
    return None


def analyse(sample: Sample, endpoint: Endpoint, rng: np.random.Generator, count: int, *,
            incomplete: int = 0) -> Outcome:
    """The procedure of 13.2 with `count` random resamples. What fails 13.3 before a resample is
    needed is returned without one."""
    reason = shortfall(endpoint, sample, incomplete=incomplete)
    if reason is None and zero_variance(sample):
        reason = NO_VARIANCE
    if reason is not None:
        return Outcome(endpoint, reason)
    digits = Digits(sample)
    statistic = Statistic.of(sample, digits)
    return decide(statistic, reference_for(digits, statistic, endpoint.null,
                                           drawn(digits, rng, count)), endpoint)


def analyse_exactly(sample: Sample, endpoint: Endpoint) -> Outcome:
    """The same decision with every resample of a small design in the place of random ones."""
    reason = shortfall(endpoint, sample) or (NO_VARIANCE if zero_variance(sample) else None)
    if reason is not None:
        return Outcome(endpoint, reason)
    digits = Digits(sample)
    statistic = Statistic.of(sample, digits)
    return decide(statistic, reference_for(digits, statistic, endpoint.null,
                                           every_resample(digits)), endpoint)


# ── the family of seven and the sensitivity analyses ────────────────────────────────────────
FAMILY_LEVEL = Fraction(1, 20)


@dataclass(frozen=True)
class HolmRow:
    """`reason`: why a member entered with 1 without a p-value of its own that could be read."""
    item: str
    p: Fraction                                       # as entered
    threshold: Fraction
    rejected: bool
    reason: Optional[str] = None


def entered_p(outcome: Outcome, reason: Optional[str] = None) -> Fraction:
    """What a member brings to the family: 1 when it is not evaluable or has no calibration, for
    this `reason`; min(1, 2p) when it is one-sided, its two-sided p otherwise."""
    if reason is not None or outcome.not_evaluable is not None or outcome.p is None:
        return Fraction(1)
    return outcome.p if outcome.endpoint.direction == TWO else min(Fraction(1), 2 * outcome.p)


def holm(outcomes: Mapping[str, Outcome], uncalibrated: Mapping[str, str] = {}
         ) -> Tuple[HolmRow, ...]:
    """Holm's procedure over the seven members, each present: the k-th smallest p is compared with
    0.05/(8 - k) up to the first that is larger. Equal p-values are taken in item order. A member
    without a calibration that met the standard is named in `uncalibrated` with its reason. It keeps
    its place with p = 1: the family is not made smaller for it (A.8, 5)."""
    if set(outcomes) != set(FAMILY):
        raise ValueError(f"the family is {', '.join(FAMILY)}")
    enter = {item: entered_p(outcomes[item], uncalibrated.get(item)) for item in FAMILY}
    ordered = sorted(FAMILY, key=lambda item: (enter[item], FAMILY.index(item)))
    rows, still = [], True
    for k, item in enumerate(ordered, 1):
        p, threshold = enter[item], FAMILY_LEVEL / (len(FAMILY) + 1 - k)
        still = still and p <= threshold
        rows.append(HolmRow(item, p, threshold, still,
                            uncalibrated.get(item) or outcomes[item].not_evaluable))
    return tuple(rows)


SIGNS_ENUMERATED = 14


def sign_flip(sample: Sample, rng: np.random.Generator, count: int = B_REGISTERED) -> Json:
    """The one-sided sign-flip test of the equal-weight mean, valid under symmetry about 0: the
    share of the assignments of signs to the m nonzero differences whose mean is at least the
    observed one. Exact up to 14 nonzero differences, by `count` random assignments above."""
    common = math.lcm(*sample.units)
    weights = np.repeat([common // n for n in sample.units], sample.units)
    bounded(2 * len(sample.units) * common * sample.largest, EXACT_DOUBLE, "a sum of signed values")
    values = (sample.values * weights)[sample.values != 0].astype(float)
    m, size, observed = len(values), np.abs(values), float(values.sum())
    if m <= SIGNS_ENUMERATED:
        signs = np.array(list(itertools.product((0, 1), repeat=m)), float).reshape(2 ** m, m)
        reached = int((2 * (signs @ size) - size.sum() >= observed).sum())
        p, exact = Fraction(reached, 2 ** m), True
    else:
        reached = 0
        for at in range(0, count, ROWS):
            signs = rng.integers(0, 2, size=(min(ROWS, count - at), m), dtype=np.uint8)
            reached += int((2 * (signs.astype(float) @ size) - size.sum() >= observed).sum())
        p, exact = Fraction(1 + reached, count + 1), False
    return {"p": p, "nonzero": m, "smallest possible p": Fraction(1, 2 ** m), "exact": exact}


def start_means(sample: Sample) -> Sample:
    """The start as the unit: the S start means as one sample of S values. D is their mean and V
    their variance over S; no variance within a start enters."""
    common = math.lcm(*sample.units)
    means = [sum(sample.of_start(s)) * (common // n) for s, n in enumerate(sample.units)]
    bounded(max(map(abs, means)), INT64, "a start mean")
    return Sample(np.array(means, np.int64), (len(means),), sample.scale * common)


ALLOWANCE_LABEL = ("sensitivity analysis: one bound joined with one assumed loss size, not a joint "
                   "confidence statement")
LOSS_LINE = Fraction(-1, 20)


def allowance(sample: Sample, low: float) -> Json:
    """The exact one-sided 95 percent upper bound u on the share of units whose difference is below
    -0.05, and the loss size low/u at which an unseen loss at that rate would lower the interval's
    lower end `low` to zero. There is no such size when the lower end is not above zero."""
    below = int((sample.values < int(LOSS_LINE * sample.scale)).sum())
    bound = upper_bound(below, len(sample.values))
    return {"what": ALLOWANCE_LABEL, "units below -0.05": below, "units": len(sample.values),
            "upper bound of the share": bound, "loss size": low / bound if low > 0 else None}


def sensitivity(sample: Sample, outcome: Outcome, rng: np.random.Generator,
                count: int = B_REGISTERED) -> Json:
    """The three analyses of 13.4 beside a primary result; none enters a gate."""
    by_start = analyse(start_means(sample), Endpoint(outcome.endpoint.item, outcome.endpoint.null,
                                                     outcome.endpoint.direction), rng, count)
    low = outcome.interval()[0] if outcome.reference is not None else -math.inf
    return {"what": "sensitivity analyses, no gate", "sign flip": sign_flip(sample, rng, count),
            "start as the unit": by_start, "allowance": allowance(sample, low)}


# ── exact binomial bounds ───────────────────────────────────────────────────────────────────
def binomial_cdf(k: int, n: int, p: float) -> float:
    if k >= n:
        return 1.0
    if k < 0 or p >= 1.0:
        return 0.0
    if p <= 0.0:
        return 1.0
    whole, a, b = math.lgamma(n + 1), math.log(p), math.log1p(-p)
    return min(1.0, math.fsum(math.exp(whole - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                       + i * a + (n - i) * b) for i in range(k + 1)))


def upper_bound(k: int, n: int) -> float:
    """The exact one-sided 95 percent upper confidence bound of a probability after k events in n
    trials: the p with P(Bin(n, p) <= k) = 0.05."""
    if k >= n:
        return 1.0
    low, high = k / n, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if binomial_cdf(k, n, middle) > 0.05 else (low, middle)
    return high


@functools.lru_cache(maxsize=None)
def largest_count(n: int, bound: Fraction) -> int:
    """The largest number of events in n trials whose exact upper bound is at most `bound` (-1 when
    there is none), in integers: P(Bin(n, bound) <= k) <= 1/20."""
    a, b = bound.numerator, bound.denominator
    term, total, k = (b - a) ** n, 0, 0
    while True:
        total += term
        if 20 * total > b ** n:
            return k - 1
        term = term * (n - k) * a // ((k + 1) * (b - a))
        k += 1


# ── designs (13.6) ──────────────────────────────────────────────────────────────────────────
STARTS, UNITS = (5, 7, 10, 15, 20, 30), (10, 15, 20, 30, 40)
MAP_DESIGNS = tuple((s, n) for s in STARTS for n in UNITS if s * n >= 100)
STARTS_OF_E = 30
TOLERANCE = Fraction(3, 80)                           # 0.0375, one and a half times 0.025
VERY_CONSERVATIVE = Fraction(1, 80)
Q_REF = Fraction(1, 100)

#: Excluded by analysis under null C5: units per start -> (first, last number of starts, the lower
#: bound of the independent review). No Monte Carlo result readmits one.
EXCLUDED: Dict[int, Tuple[int, int, Fraction]] = {
    15: (25, 30, Fraction(980, 10_000)),
    20: (19, 30, Fraction(436, 10_000)),
    30: (13, 21, Fraction(422, 10_000)),
    40: (10, 16, Fraction(403, 10_000)),
}


class ExcludedDesign(ValueError):
    """A design that 13.6 does not admit to confirmatory selection."""


def exposure_floor(q: Fraction) -> int:
    """The least number of units N with (1 - q)^N <= 0.025. Necessary, not sufficient."""
    n = 0
    while (1 - q) ** n > TAIL:
        n += 1
    return n


FLOOR = exposure_floor(Q_REF)


def excluded(starts: int, units: int) -> bool:
    first, last, _ = EXCLUDED.get(units, (1, 0, ZERO))
    return first <= starts <= last


def candidates(starts: int) -> Tuple[int, ...]:
    """The units per start that remain for S_rel planning-relevant starts, ascending: at or above
    the exposure floor and not excluded by analysis."""
    if not 0 <= starts <= STARTS_OF_E:
        raise ValueError(f"stratum E has {STARTS_OF_E} starts, not {starts}")
    return tuple(n for n in UNITS if starts * n >= FLOOR and not excluded(starts, n))


def admitted(starts: int, units: int) -> None:
    if units not in candidates(starts):
        raise ExcludedDesign(f"{starts} starts of {units} units are not a candidate of 13.6")


FALLBACK = ("no confirmatory design for item 4; the planning-relevant starts keep 10 units each; "
            "the owner chooses between planning reported as exploratory, with G-CP recorded as not "
            "evaluable as a confirmatory gate, and a conservative bounded-mean procedure, "
            "separately justified, with its own calibration and power, approved before the final "
            "run")


@dataclass(frozen=True)
class Selection:
    starts: int
    units: int                                        # of each planning-relevant start
    confirmatory: bool
    tried: Tuple[int, ...]
    note: str


#: The units of a planning-relevant start when no design is selected (13.6, 4).
FALLBACK_UNITS = 10


def select_design(starts: int, calibrated: Callable[[int], bool],
                  powered: Callable[[int], bool]) -> Selection:
    """The order of 13.6: the candidates for S_rel in ascending units per start, the first whose
    final calibration meets the standard for every null and whose power rule holds; none, the
    fallback. Only a candidate is ever asked about, so a result of an excluded design is not read.
    `calibrated` is `meets_standard` on the cells of stage 2 and `powered` the rule of 13.7."""
    tried: List[int] = []
    for units in candidates(starts):
        tried.append(units)
        if calibrated(units) and powered(units):
            return Selection(starts, units, True, tuple(tried), "selected under 13.6")
    return Selection(starts, FALLBACK_UNITS, False, tuple(tried), FALLBACK)


def analysis_stream(item: str, data: str = "final") -> np.random.Generator:
    """The registered stream of the final analysis of an item. Not to be drawn from before the
    calibration has passed (13.6): an analysis of other data has a stream of that data's name."""
    of = () if data == "final" else (f"data={data}",)
    return generator("analysis", f"item={item}", *of, f"use=resample-{B_REGISTERED}")


def analyse_item(item: str, sample: Sample, selection: Selection, *,
                 incomplete: int = 0, data: str = "final") -> Outcome:
    """The final analysis of one item, at 9,999 resamples from its registered stream. The minimum
    of item 4 is the design selected under 13.6."""
    endpoint = ENDPOINTS[item]
    if item == "4" and (not selection.confirmatory
                        or selection.units not in candidates(selection.starts)
                        or sample.units != (selection.units,) * selection.starts):
        return Outcome(endpoint, shortfall(endpoint, sample) or NO_DESIGN)
    return analyse(sample, endpoint, analysis_stream(item, data), B_REGISTERED,
                   incomplete=incomplete)


def _binomial(n: int, p: float) -> np.ndarray:
    return np.array([math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


@functools.lru_cache(maxsize=None)
def loss_free_bound(starts: int, units: int) -> float:
    """A lower bound of the false-rejection probability of 13.2 under null C5, by analysis.

    C5: 0 with probability 0.900, g = 9/190 with 0.095, a loss with 0.005. S starts of n units.

    1. A sample has no loss with probability 0.995^(S·n). Given that, the numbers of gains K_s are
       independent binomials with n trials and probability 0.095/0.995. Let T = Σ K_s.
    2. For values 0 and g, mean_s = g·K_s/n and var_s = g²·K_s(n - K_s)/(n(n - 1)). With
       u = Σ K_s(n - K_s): t = T·√((n - 1)/u), and for a resample with K*_s gains
       t* = (T* - T)·√((n - 1)/u*). K_s(n - K_s) <= (n - 1)·K_s, so u <= (n - 1)·T.
    3. Suppose t* >= t and that every K*_s <= m, with m < n. Then u* >= (n - m)·T*, T* > T, and
       (T* - T)²·u >= T²·u*, which also holds for V* = 0. So with r = T*/T and
       a = (n - m)/(n - 1), (r - 1)² >= a·r, that is r >= r_a = 1 + a/2 + √(a + a²/4).
    4. T* is a sum of independent 0/1 variables with mean T, so by Chernoff's bound
       P*(T* >= r_a·T) <= exp(-T·h), h = r_a·ln r_a - r_a + 1. If every K_s <= k then, K*_s being
       binomial with n trials and probability K_s/n, P*(some K*_s > m) <= S·P(Bin(n, k/n) > m).
       Hence on the event {no loss, every K_s <= k, T >= T0}, with 1 <= T0 and k < n (so V > 0),
       P*(t* >= t) <= x = exp(-T0·h) + S·P(Bin(n, k/n) > m).
    5. The procedure rejects when at most 249 of its 9,999 resamples have t* >= t, which has
       probability at least P(Bin(9999, x) <= 249).

    The bound is the product of the probability of the event in 4 and of 5. It holds for each choice
    of k, m and T0; the largest over a grid is returned. No simulation enters.
    """
    n, best = units, 0.0
    no_loss = 0.995 ** (starts * n)
    gains = _binomial(n, 0.095 / 0.995)
    allowed = ranks(B_REGISTERED)[0] - 1
    for k in range(1, n):
        total = functools.reduce(np.convolve, [gains[:k + 1]] * starts)
        at_least = np.cumsum(total[::-1])[::-1]       # P(every K_s <= k and T >= T0)
        if at_least[0] <= best / no_loss:
            continue
        redrawn = _binomial(n, k / n)
        for m in range(k, n):
            crowded = starts * float(redrawn[m + 1:].sum())
            if crowded >= float(TAIL):
                continue
            a = (n - m) / (n - 1)
            r = 1 + a / 2 + math.sqrt(a + a * a / 4)
            h = r * math.log(r) - r + 1
            for t0 in range(1, len(at_least)):
                x = crowded + math.exp(-t0 * h)
                if x >= float(TAIL):
                    continue
                if no_loss * at_least[t0] <= best:    # smaller for every larger T0
                    break
                best = max(best, no_loss * float(at_least[t0]) * binomial_cdf(
                    allowed, B_REGISTERED, x))
    return best


# ── distributions: the nulls of the calibration and the populations of the power study ──────
@dataclass(frozen=True)
class Law:
    """The distribution of a unit: values with integer weights and, when `normal` is given as
    (weight, mean, standard deviation), a normal part."""
    atoms: Tuple[Tuple[Fraction, int], ...]
    normal: Optional[Tuple[int, Fraction, Fraction]] = None

    @property
    def total(self) -> int:
        return sum(w for _, w in self.atoms) + (self.normal[0] if self.normal else 0)

    def mean(self) -> Fraction:
        part = self.normal[0] * self.normal[1] if self.normal else ZERO
        return (sum((v * w for v, w in self.atoms), ZERO) + part) / self.total

    def shifted(self, by: Fraction) -> "Law":
        return Law(tuple((v + by, w) for v, w in self.atoms),
                   (self.normal[0], self.normal[1] + by, self.normal[2]) if self.normal else None)

    def draw(self, rng: np.random.Generator, shape: Union[int, Tuple[int, int]]) -> np.ndarray:
        """Independent units, rounded to 10^-9 like data. The weights are met exactly."""
        weights = [w for _, w in self.atoms] + ([self.normal[0]] if self.normal else [])
        part = np.searchsorted(np.cumsum(weights), rng.integers(0, self.total, shape), "right")
        table = np.array([round(v * SCALE) for v, _ in self.atoms] + [0], np.int64)
        if self.normal is None:
            return table[part]
        _, mean, sd = self.normal
        noise = np.rint((float(mean) + float(sd) * rng.standard_normal(shape)) * SCALE)
        return np.where(part == len(self.atoms), noise.astype(np.int64), table[part])


def _law(*atoms: Tuple[str, int]) -> Law:
    return Law(tuple((Fraction(v), w) for v, w in atoms))


def _alike(law: Law) -> Callable[[int], Tuple[Law, ...]]:
    return lambda starts: (law,) * starts


def _c7(starts: int) -> Tuple[Law, ...]:
    some = -(-starts // 4)
    return (_law(("1/20", 9), ("-9/20", 1)),) * some + (_law(("0", 1)),) * (starts - some)


def _c8(starts: int) -> Tuple[Law, ...]:
    half, sd = starts // 2, Fraction(1, 4)
    return tuple(Law((), (1, Fraction(m, 20), sd))
                 for m in [1] * half + [-1] * half + [0] * (starts % 2))


@dataclass(frozen=True)
class Null:
    name: str
    text: str
    laws: Callable[[int], Tuple[Law, ...]]            # the distribution of each start
    loss: Optional[Fraction] = None                   # the rare large loss, where there is one
    shifts: bool = False                              # moved by the null value of a return endpoint


SD = Fraction(1, 4)
NULLS: Dict[str, Null] = {null.name: null for null in (
    Null("C1", "0 with probability 0.70; otherwise normal, mean 0, standard deviation 0.25",
         _alike(Law(((ZERO, 7),), (3, ZERO, SD))), shifts=True),
    Null("C2", "+0.01 with probability 0.99; -0.99 with 0.01",
         _alike(_law(("1/100", 99), ("-99/100", 1))), Fraction(-99, 100)),
    Null("C3", "+0.009 with probability 0.495; +0.011 with 0.495; -0.99 with 0.01",
         _alike(_law(("9/1000", 495), ("11/1000", 495), ("-99/100", 10))), Fraction(-99, 100)),
    Null("C4", "0 with probability 0.90; +0.10 with 0.09; -0.90 with 0.01",
         _alike(_law(("0", 90), ("1/10", 9), ("-9/10", 1))), Fraction(-9, 10), shifts=True),
    Null("C5", "0 with probability 0.900; +9/190 with 0.095; -0.90 with 0.005",
         _alike(_law(("0", 900), ("9/190", 95), ("-9/10", 5))), Fraction(-9, 10)),
    Null("C6", "0 with probability 0.90; +9/40 with 0.08; -0.90 with 0.02",
         _alike(_law(("0", 90), ("9/40", 8), ("-9/10", 2))), Fraction(-9, 10)),
    Null("C7", "in the first ceil(S/4) starts +0.05 with probability 0.90 and -0.45 with 0.10; "
         "in every other start 0", _c7),
    Null("C8", "normal, standard deviation 0.25, start mean +0.05 in the first floor(S/2) starts, "
         "-0.05 in the next floor(S/2), 0 in the last when S is odd", _c8),
    Null("C9", "0 with probability 0.95; +0.20 with 0.025; -0.20 with 0.025",
         _alike(_law(("0", 38), ("1/5", 1), ("-1/5", 1)))),
    Null("P05", "+1 and -1 with probability 0.05 each, otherwise 0",
         _alike(_law(("0", 18), ("1", 1), ("-1", 1)))),
    Null("P25", "+1 and -1 with probability 0.25 each, otherwise 0",
         _alike(_law(("0", 2), ("1", 1), ("-1", 1)))),
    Null("M10", "+1 with probability 0.05, -1 with 0.15, otherwise 0",
         _alike(_law(("0", 16), ("1", 1), ("-1", 3)))),
    Null("TIME", "0 with probability 0.6, otherwise ten times an integer uniform on -32 to 32",
         _alike(Law(((ZERO, 6 * 65),) + tuple((Fraction(10 * i), 4) for i in range(-32, 33))))),
)}
PRIMARY_NULLS = tuple(f"C{i}" for i in range(1, 10))
#: The nulls of 14.3 for the secondary endpoints, at the boundary of each hypothesis.
SECONDARY_NULLS: Dict[str, Tuple[str, ...]] = {
    "5": ("C1", "C4"), "6": ("C1", "C4"), "7": ("M10",), "8": ("P05", "P25"),
    "9": ("P05", "P25"), "11a": ("C1", "C4"), "11b": ("TIME",), "12": ("C1", "C4"),
}


def shift_of(item: str, null: str) -> Fraction:
    """How far a null is moved for an item: to the null value of a return endpoint."""
    return ENDPOINTS[item].null if NULLS[null].shifts else ZERO


def laws_of(item: str, null: str, starts: int) -> Tuple[Law, ...]:
    """The distribution of each start under a null, at the null value of the item."""
    return tuple(law.shifted(shift_of(item, null)) for law in NULLS[null].laws(starts))


def draw_sample(laws: Sequence[Law], design: Design, rng: np.random.Generator) -> Sample:
    """One data set. Neighbouring starts with one distribution are drawn together."""
    parts, s = [], 0
    for law, group in itertools.groupby(laws):
        size = len(list(group))
        parts.append(law.draw(rng, sum(design[s:s + size])))
        s += size
    return Sample(np.concatenate(parts), design)


# ── calibration ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Stage:
    """The size of a calibration. The two registered stages are `MAP` and `STANDARD`; any other has
    another name, so other seeds, is at most `TRIAL` replications and judges nothing."""
    name: str
    replications: int
    resamples: int
    checked: int = 0                                  # first replications also decided at 9,999

    def __post_init__(self) -> None:
        mine = (self.replications, self.resamples, self.checked)
        if self.name in REGISTERED_SIZES:
            if mine != REGISTERED_SIZES[self.name]:
                raise ValueError(f"stage {self.name} has one registered size")
        elif self.replications > TRIAL:
            raise ValueError(f"a stage that is not registered has at most {TRIAL} replications")

    @property
    def registered(self) -> bool:
        return self.name in REGISTERED_SIZES


TRIAL = 200
REGISTERED_SIZES = {"map": (2_000, B_MAP, 50), "standard": (10_000, B_REGISTERED, 0)}
MAP = Stage("map", *REGISTERED_SIZES["map"])
STANDARD = Stage("standard", *REGISTERED_SIZES["standard"])
BLOCK = 100


@dataclass(frozen=True)
class Cell:
    item: str
    null: str
    design: Design


def design_name(design: Design) -> str:
    return "+".join(f"{len(list(group))}x{n}" for n, group in itertools.groupby(design))


Job = Tuple[Stage, Cell, int]


def run_block(job: Job) -> "Counter[str]":
    """The counts of one block of replications, a function of the job alone. A replication that is
    not evaluable counts as a failure to reject."""
    stage, cell, block = job
    endpoint = ENDPOINTS[cell.item]
    label = ("calibration", f"stage={stage.name}", f"item={cell.item}", f"null={cell.null}",
             f"design={design_name(cell.design)}", f"block={block}")
    data = generator(*label, "use=data")
    draws = generator(*label, f"use=resample-{stage.resamples}")
    again = generator(*label, f"use=resample-{B_REGISTERED}")
    laws = laws_of(cell.item, cell.null, len(cell.design))
    loss = NULLS[cell.null].loss
    lost = None if loss is None else round((loss + shift_of(cell.item, cell.null)) * SCALE)
    out: "Counter[str]" = Counter()
    for r in range(block * BLOCK, min((block + 1) * BLOCK, stage.replications)):
        sample = draw_sample(laws, cell.design, data)
        outcome = analyse(sample, endpoint, draws, stage.resamples)
        out["replications"] += 1
        out.update(f"rejections {tail}" for tail in outcome.tails)
        if outcome.not_evaluable is not None:
            out[outcome.not_evaluable] += 1
        elif endpoint.holm and outcome.infinite:
            out["infinite in its direction"] += 1
            out["infinite in its direction, rejected"] += outcome.rejects
        if lost is not None and not (sample.values == lost).any():
            out["without a loss"] += 1
            out["without a loss, rejected"] += outcome.rejects
        if r < stage.checked:
            finer = analyse(sample, endpoint, again, B_REGISTERED)
            out["checked"] += 1
            out["checked, differ"] += finer.tails != outcome.tails
    return out


def cell_row(stage: Stage, cell: Cell, count: Mapping[str, int]) -> Json:
    """A cell as it is stored. The standard is applied to each side of the endpoint's test, at one-
    sided 0.025. A member of the family rejects by its p-value, as in the final analysis; the
    samples with an infinite quantile in the direction of its test are counted beside it, and those
    of them that reject. A one-sided test rejects none of them. A two-sided one would lose these
    rejections under the fixed-level rule of 13.3, so what meets the standard here meets it under
    that rule too."""
    n, endpoint = count["replications"], ENDPOINTS[cell.item]
    rejections = {tail: count.get(f"rejections {tail}", 0) for tail in endpoint.tails}
    row: Json = {
        "item": cell.item, "null": cell.null, "design": design_name(cell.design),
        "units": sum(cell.design), "stage": stage.name, "replications": n,
        "resamples": stage.resamples, "rejections": rejections,
        "rate": {tail: k / n for tail, k in rejections.items()},
        "upper bound": {tail: round(upper_bound(k, n), 6) for tail, k in rejections.items()},
        "at most 0.0375": all(k <= largest_count(n, TOLERANCE) for k in rejections.values()),
        "very conservative": all(k <= largest_count(n, VERY_CONSERVATIVE)
                                 for k in rejections.values()),
        "not evaluable": {reason: count[reason] for reason in
                          (TOO_FEW_PAIRS, NO_VARIANCE, INFINITE, FEW_DISCORDANT)
                          if count.get(reason)},
    }
    if endpoint.holm:
        for name in ("infinite in its direction", "infinite in its direction, rejected"):
            row[name] = count.get(name, 0)
    if NULLS[cell.null].loss is not None:
        row["without a loss"] = count.get("without a loss", 0)
        row["without a loss, rejected"] = count.get("without a loss, rejected", 0)
    if stage.checked:
        row["checked at 9,999"] = count["checked"]
        row["checked, differ"] = count.get("checked, differ", 0)
    return row


#: How a list of jobs is done: a function of one job, the jobs, and their counts in the order of the
#: jobs. Without another one it is `_mapped`; a study gives the one of its account.
Doing = Callable[[Callable[[Any], "Counter[str]"], Sequence[Any]], List["Counter[str]"]]


def run_cells(stage: Stage, cells: Sequence[Cell], workers: int = 1, do: Optional[Doing] = None
              ) -> List[Json]:
    """The rows of the cells, in their order. A block is a function of its label and counts are
    added, so the number of workers and the order of completion change nothing."""
    blocks = -(-stage.replications // BLOCK)
    jobs = [(stage, cell, b) for cell in cells for b in range(blocks)]
    counts: Dict[Cell, "Counter[str]"] = {cell: Counter() for cell in cells}
    done = _mapped(run_block, jobs, workers) if do is None else do(run_block, jobs)
    for job, count in zip(jobs, done):
        counts[job[1]].update(count)
    return [cell_row(stage, cell, counts[cell]) for cell in cells]


def map_cells() -> List[Cell]:
    """Stage 1: item 4 under the nine nulls at all 27 designs, the excluded ones included."""
    return [Cell("4", null, (n,) * s) for s, n in MAP_DESIGNS for null in PRIMARY_NULLS]


def standard_cells(starts: int, units: int) -> List[Cell]:
    """Stage 2 for one design, which must be a candidate of 13.6 at S_rel itself."""
    admitted(starts, units)
    return [Cell("4", null, (units,) * starts) for null in PRIMARY_NULLS]


def secondary_cells(designs: Mapping[str, Design]) -> List[Cell]:
    """Stage 2 for the secondary endpoints, each at its own starts and units, in their order. An
    endpoint whose population has no start has an empty design and no cell."""
    if set(designs) != set(SECONDARY_NULLS):
        raise ValueError(f"the secondary endpoints are {', '.join(SECONDARY_NULLS)}")
    return [Cell(item, null, designs[item])
            for item, nulls in SECONDARY_NULLS.items() for null in nulls if designs[item]]


class Malformed(ValueError):
    """Evidence of a calibration or of a power study that is missing, incomplete, inconsistent or
    not in its form. It is a failure of integrity (A.8, 5): no statement that a calibration failed,
    and nothing is concluded from it."""


def whole(ok: bool, what: str) -> None:
    if not ok:
        raise Malformed(what)


def same(stated: Any, due: Any) -> bool:
    """As JSON, where 1, 1.0 and true are three values, and a number that is not finite is none."""
    try:
        mine, other = (json.dumps(x, sort_keys=True, allow_nan=False) for x in (stated, due))
    except (ValueError, RecursionError) as error:
        raise Malformed(f"a number that is not finite, or a value too deep: {error}") from error
    return mine == other


def counted(row: Json, cell: Cell, stage: Stage) -> "Counter[str]":
    """The counts of a stored row, each a whole number between 0 and what it is a count of."""
    where = f"{cell.item}, {cell.null}, {design_name(cell.design)}"
    tails, lost = ENDPOINTS[cell.item].tails, NULLS[cell.null].loss is not None

    def number(name: str, value: Any, most: int) -> int:
        whole(type(value) is int and 0 <= value <= most, f"{where}: {name} is {value!r}")
        return int(value)
    causes = possible_causes(cell)
    out: "Counter[str]" = Counter(replications=number(
        "the number of replications", row["replications"], stage.replications))
    whole(out["replications"] == stage.replications,
          f"{where}: {row['replications']} replications and not {stage.replications}")
    whole(isinstance(row["not evaluable"], dict) and isinstance(row["rejections"], dict)
          and set(row["rejections"]) == set(tails), f"{where}: not the sides {', '.join(tails)}")
    left = stage.replications
    for reason, value in row["not evaluable"].items():
        whole(reason in causes, f"{where}: {reason!r} is no cause there")
        out[reason] = number(reason, value, left)
        left -= out[reason]
    due = every_time(cell)
    whole(due is None or out[due] == stage.replications, f"{where}: {due}, in every replication")
    rejecting = 0                                     # a replication rejects on one side at most
    for tail in tails:
        out[f"rejections {tail}"] = number(f"rejections {tail}", row["rejections"][tail],
                                           left - rejecting)
        rejecting += out[f"rejections {tail}"]
    for name, there, most in (
            ("infinite in its direction", ENDPOINTS[cell.item].holm, left),
            ("without a loss", lost, stage.replications),
            ("checked at 9,999", bool(stage.checked), stage.checked)):
        rest = "checked, differ" if name.startswith("checked") else f"{name}, rejected"
        if there:
            out[name.removesuffix(" at 9,999")] = number(name, row[name], most)
            total = row[name] if name.startswith("checked") else rejecting
            out[rest] = number(rest, row[rest], min(row[name], total))
    fits(cell, out, left, rejecting, where)
    return out


def possible_causes(cell: Cell) -> Tuple[str, ...]:
    """Why a replication of a cell can be not evaluable (A.13, 5): the minimum of an endpoint and the
    rule of the fixed level belong to those that have them. No variance is possible under every null
    (A.16, 3): every law gives values on the grid of 10^-9, a normal one too, so each start has a
    value of positive probability, and with it a sample that is that value alone."""
    if min(cell.design) < 2:
        return (TOO_FEW_PAIRS,)
    endpoint = ENDPOINTS[cell.item]
    return tuple(cause for cause, there in (
        (NO_VARIANCE, True), (INFINITE, not endpoint.holm),
        (FEW_DISCORDANT, endpoint.discordant > 0)) if there)


def every_time(cell: Cell) -> Optional[str]:
    """The cause that every replication of a cell has, since its design is too small."""
    if min(cell.design) < 2:
        return TOO_FEW_PAIRS
    return FEW_DISCORDANT if sum(cell.design) < ENDPOINTS[cell.item].discordant else None


def fits(cell: Cell, count: Mapping[str, int], evaluable: int, rejecting: int, where: str) -> None:
    """The replications with and without a condition that is counted apart make up all of them, and
    the rejections among them fit in each part (A.13, 5)."""
    apart, name = count["infinite in its direction"], "infinite in its direction, rejected"
    whole(rejecting - count[name] <= evaluable - apart,
          f"{where}: more rejections than replications with finite quantiles")
    whole(len(ENDPOINTS[cell.item].tails) == 2 or not count[name],
          f"{where}: a one-sided rejection with an infinite quantile")
    if NULLS[cell.null].loss is None:
        return
    without, name = count["without a loss"], "without a loss, rejected"
    idle = count["replications"] - evaluable
    # evaluable ones without a loss: those that reject, and all that the idle ones leave
    whole(rejecting - count[name] <= evaluable - max(count[name], without - idle),
          f"{where}: more rejections than evaluable replications with a loss")
    if all(len(law.atoms) == 2 and law.normal is None
           for law in laws_of(cell.item, cell.null, len(cell.design))):
        # every start has one value besides the loss, so without a loss nothing varies
        whole(without <= idle - count[INFINITE] and not count[name],
              f"{where}: a sample without a loss that has a variance")


def stored_cells(rows: Any, cells: Sequence[Cell], stage: Stage = STANDARD) -> List[Json]:
    """The stored rows of these cells: one for each, in their order, and every one what `cell_row`
    makes of its counts at the registered size. So a row has its item, null, design, stage and
    sizes, the sides of its test, and no derived field that its counts do not give."""
    whole(isinstance(rows, list) and len(rows) == len(cells),
          f"{len(rows) if isinstance(rows, list) else 'no'} rows for {len(cells)} cells")
    for row, cell in zip(rows, cells):
        where = f"{cell.item}, {cell.null}, {design_name(cell.design)}"
        try:
            due = cell_row(stage, cell, counted(row, cell, stage))
        except (KeyError, TypeError, AttributeError) as error:
            raise Malformed(f"{where}: not a row of the calibration: {error!r}") from error
        whole(same(row, due), f"{where}: the row is not what its counts give")
    return list(rows)


NO_START = "no start is in its population"


def shortcoming(rows: Sequence[Json]) -> Optional[str]:
    """Why an endpoint with these cells of stage 2 is not calibrated, or None: a null with a side
    that rejects too often, or one on which no replication was evaluable, which shows nothing."""
    limit = largest_count(STANDARD.replications, TOLERANCE)
    over = [f"{row['null']} {tail}: {k} of {STANDARD.replications}" for row in rows
            for tail, k in sorted(row["rejections"].items()) if k > limit]
    idle = [row["null"] for row in rows
            if sum(row["not evaluable"].values()) >= STANDARD.replications]
    if not rows:
        return NO_START
    if over:
        return f"the calibration does not meet the standard ({'; '.join(over)})"
    return f"no evaluable replication under {', '.join(idle)}" if idle else None


def meets_standard(rows: Any, starts: int, units: int) -> bool:
    """Whether the rows of stage 2 meet the standard at a design: the nine nulls once each, at that
    design, at the registered size. A row of the map is refused: the map selects nothing."""
    return shortcoming(stored_cells(rows, standard_cells(starts, units))) is None


def uncalibrated(rows: Any, designs: Mapping[str, Design]) -> Dict[str, str]:
    """Every secondary endpoint, item 6 among them, that is not calibrated, with the reason: from
    the rows of stage 2 at its own design. It is reported as exploratory and is not confirmatory."""
    cells = secondary_cells(designs)
    checked_ = list(zip(cells, stored_cells(rows, cells)))
    found = {item: shortcoming([row for cell, row in checked_ if cell.item == item])
             for item in SECONDARY_NULLS}
    return {item: reason for item, reason in found.items() if reason is not None}


# ── power (13.7) ────────────────────────────────────────────────────────────────────────────
TARGET = Fraction(1, 20)
SCALE_FROM = Fraction(1, 200)                         # (a) is used from this estimate on
Start = Tuple[Fraction, ...]
LOSS_RATES = (Fraction(1, 200), Fraction(1, 100), Fraction(1, 50))


@dataclass(frozen=True)
class Validation:
    """The input: five validation differences of each planning-relevant start, L_floor of each and
    L_max. A difference is rounded to 10^-9; an exact zero stays one."""
    differences: Tuple[Start, ...]
    floors: Tuple[Fraction, ...]
    largest: Fraction

    @staticmethod
    def of(differences: Sequence[Sequence[Number]], floors: Sequence[Number],
           largest: Number) -> "Validation":
        if len(differences) != len(floors) or any(len(d) != 5 for d in differences):
            raise ValueError("five differences and one floor for each start")
        return Validation(tuple(tuple(Fraction(round(Fraction(x) * SCALE), SCALE) for x in d)
                                for d in differences),
                          tuple(Fraction(x) for x in floors), Fraction(largest))


@dataclass(frozen=True)
class Population:
    """What the samples of one outer draw come from, or why there is none."""
    kind: str
    laws: Optional[Tuple[Law, ...]] = None
    values: Tuple[Start, ...] = ()


ALL_ZERO, INFEASIBLE = "only zeros", "infeasible"
SCALED, SHIFTED, MIXED = "scale", "shift", "mixture"


def mean_of(starts: Sequence[Start]) -> Fraction:
    return sum((sum(d, ZERO) / len(d) for d in starts), ZERO) / len(starts)


def checked(kind: str, laws: Tuple[Law, ...], target: Fraction, largest: Fraction,
            values: Tuple[Start, ...] = ()) -> Population:
    """The two checks made after every construction: the equal-weight mean is the target as an exact
    fraction and every value lies in [-L_max, L_max]. A population that fails one is not used."""
    mean = sum((law.mean() for law in laws), ZERO) / len(laws)
    inside = all(abs(v) <= largest for law in laws for v, w in law.atoms if w)
    return Population(kind, laws, values) if mean == target and inside else Population(INFEASIBLE)


def _equally(starts: Sequence[Start]) -> Tuple[Law, ...]:
    return tuple(Law(tuple((v, 1) for v in d)) for d in starts)


def by_scale(starts: Sequence[Start], target: Fraction, largest: Fraction) -> Population:
    """(a): the nonzero values times target/m, for a positive m."""
    m = mean_of(starts)
    if m <= 0:
        return Population(INFEASIBLE)
    values = tuple(tuple(v * target / m for v in d) for d in starts)
    return checked(SCALED, _equally(values), target, largest, values)


def by_shift(starts: Sequence[Start], target: Fraction, largest: Fraction) -> Population:
    """(b): one constant added to every nonzero value."""
    share = mean_of([tuple(Fraction(v != 0) for v in d) for d in starts])
    if not share:
        return Population(ALL_ZERO)
    by = (target - mean_of(starts)) / share
    values = tuple(tuple(v + by if v else v for v in d) for d in starts)
    return checked(SHIFTED, _equally(values), target, largest, values)


def rule_population(starts: Sequence[Start], target: Fraction, largest: Fraction) -> Population:
    """(a*): (a) when the draw's estimate is at least 0.005 and no scaled value leaves the range,
    otherwise (b). The limit of 0.005 is of this construction alone (A.11)."""
    if not any(v for d in starts for v in d):
        return Population(ALL_ZERO)
    if mean_of(starts) >= SCALE_FROM:
        found = by_scale(starts, target, largest)
        if found.laws is not None:
            return found
    return by_shift(starts, target, largest)


def sparse_population(starts: Sequence[Start], target: Fraction, largest: Fraction) -> Population:
    """(c): of the starts with a nonzero value the quarter with the largest means (rounded up, equal
    means in the order of the starts) keep their values, scaled to the target from any positive
    mean, however small (A.11), or moved to it by (b) where the mean is not positive or a scaled
    value leaves the range; the other starts are zero."""
    effective = [s for s, d in enumerate(starts) if any(d)]
    if not effective:
        return Population(ALL_ZERO)
    kept = set(sorted(effective, key=lambda s: (-sum(starts[s]), s))[:-(-len(effective) // 4)])
    some = [d if s in kept else (ZERO,) * len(d) for s, d in enumerate(starts)]
    found = by_scale(some, target, largest)
    return found if found.laws is not None else by_shift(some, target, largest)


def rare_loss_population(rule: Population, q: Fraction, losses: Sequence[Fraction],
                         target: Fraction, largest: Fraction) -> Population:
    """(d): a probability mixture on the (a*) population. In a start with a nonzero value and a
    positive loss size L a unit is -L with probability q, zero with the start's share z of zeros and
    otherwise one of its nonzero values, equally likely, with 1 - z - q together. All nonzero values
    are scaled by one positive factor that brings the mean to the target; when there is none the
    draw is infeasible. A start with no nonzero value, or with L <= 0, takes no loss. The values are
    those of (a*): one that its shift moved to exactly 0 is a zero here, in z and for the loss
    (A.11)."""
    if rule.laws is None:
        return Population(rule.kind)
    parts = []                                        # nonzero values, share of zeros, loss rate
    for d, size in zip(rule.values, losses):
        nonzero = [v for v in d if v]
        parts.append((nonzero, Fraction(len(d) - len(nonzero), len(d)),
                      q if nonzero and size > 0 else ZERO))
    lost = sum((rate * size for (_, _, rate), size in zip(parts, losses)), ZERO)
    gained = sum(((1 - z - rate) * sum(nonzero, ZERO) / len(nonzero)
                  for nonzero, z, rate in parts if nonzero), ZERO)
    if gained <= 0 or target * len(parts) + lost <= 0:
        return Population(INFEASIBLE)
    factor = (target * len(parts) + lost) / gained
    laws = []
    for (nonzero, z, rate), size in zip(parts, losses):
        shares = [(ZERO, z), (-size, rate)]
        shares += [(factor * v, (1 - z - rate) / len(nonzero)) for v in nonzero]
        whole = math.lcm(*(share.denominator for _, share in shares))
        laws.append(Law(tuple((v, int(share * whole)) for v, share in shares if share)))
    return checked(MIXED, tuple(laws), target, largest)


@dataclass(frozen=True)
class Plan:
    """The size of a power study. `REGISTERED` is the one of 13.7."""
    name: str
    draws: int
    rule_samples: int
    other_samples: int
    agreement: int
    resamples: int = B_MAP


REGISTERED = Plan("registered", 200, 400, 200, 2_000)
AGREEMENT_LIMIT = Fraction(1, 100)
RULE, SPARSE, NULL_CHECK = "a*", "sparse", "null check"
FLOOR_LOSS, LARGEST_LOSS = "L_floor", "L_max"
RARE = tuple(f"rare loss q={float(q)} L={size}" for q in LOSS_RATES
             for size in (FLOOR_LOSS, LARGEST_LOSS))
CONSTRUCTIONS = (RULE, SPARSE) + RARE + (NULL_CHECK,)


def outer_draw(plan: Plan, given: Validation, draw: int) -> Tuple[Start, ...]:
    """Five units of each start, drawn from its five with replacement."""
    rng = generator("power", f"plan={plan.name}", f"starts={len(given.differences)}",
                    f"draw={draw}", "use=outer")
    return tuple(tuple(d[int(i)] for i in rng.integers(0, len(d), len(d)))
                 for d in given.differences)


def population(name: str, starts: Sequence[Start], given: Validation) -> Population:
    if name == SPARSE:
        return sparse_population(starts, TARGET, given.largest)
    if name == NULL_CHECK:
        return by_shift(starts, ZERO, given.largest)
    rule = rule_population(starts, TARGET, given.largest)
    if name == RULE:
        return rule
    q, size = [(q, size) for q in LOSS_RATES for size in (FLOOR_LOSS, LARGEST_LOSS)][
        RARE.index(name)]
    losses = given.floors if size == FLOOR_LOSS else (given.largest,) * len(starts)
    return rare_loss_population(rule, q, losses, TARGET, given.largest)


@dataclass(frozen=True)
class PowerJob:
    plan: Plan
    given: Validation
    units: int
    name: str
    draw: int
    samples: int
    resamples: int
    checked: int = 0                                  # first samples also decided at 9,999


def power_draw(job: PowerJob) -> "Counter[str]":
    """The rejections among the samples of one outer draw under one construction. A draw without a
    population has none."""
    found = population(job.name, outer_draw(job.plan, job.given, job.draw), job.given)
    out: "Counter[str]" = Counter({f"kind {found.kind}": 1})
    if found.laws is None:
        return out
    label = ("power", f"plan={job.plan.name}",
             f"design={len(found.laws)}x{job.units}", f"construction={job.name}",
             f"draw={job.draw}")
    data = generator(*label, "use=data")
    draws = generator(*label, f"use=resample-{job.resamples}")
    again = generator(*label, "use=agreement")
    each = np.stack([law.draw(data, (job.samples, job.units)) for law in found.laws], axis=1)
    for j in range(job.samples):
        sample = Sample(each[j].ravel(), (job.units,) * len(found.laws))
        outcome = analyse(sample, ENDPOINTS["4"], draws, job.resamples)
        out["rejections"] += outcome.rejects
        out["not evaluable"] += outcome.not_evaluable is not None
        if j < job.checked:
            finer = analyse(sample, ENDPOINTS["4"], again, B_REGISTERED)
            out["checked"] += 1
            out["checked, differ"] += finer.rejects != outcome.rejects
    return out


def percentile(powers: Sequence[Fraction], share: Fraction) -> Fraction:
    """The value of rank share·N among N ordered draws: the 100th smallest of 200 at the median, the
    20th and the 180th at 10 and 90 percent."""
    rank = share * len(powers)
    if rank.denominator != 1:
        raise ValueError(f"{len(powers)} draws have no value of rank {rank}")
    return sorted(powers)[int(rank) - 1]


def holds(powers: Sequence[Fraction]) -> bool:
    """The rule of 13.7: the median power at least 0.80 and the 10th percentile at least 0.50."""
    return (percentile(powers, Fraction(1, 2)) >= Fraction(4, 5)
            and percentile(powers, Fraction(1, 10)) >= Fraction(1, 2))


def _mapped(work: Callable[[Any], "Counter[str]"], jobs: Sequence[Any],
            workers: int) -> List["Counter[str]"]:
    if workers == 1:
        return [work(job) for job in jobs]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        done = pool.map(work, jobs, chunksize=1)
        pool.close()
        pool.join()
    return done


def agreement_samples(feasible: Sequence[bool], samples: int, wanted: int) -> List[int]:
    """How many samples of each draw are also decided at 9,999: `wanted` in all, taken as evenly as
    possible from the draws that have a population."""
    order = [i for _ in range(samples) for i, ok in enumerate(feasible) if ok][:wanted]
    count = Counter(order)
    return [count[i] for i in range(len(feasible))]


def summary(samples: int, counts: Sequence[Mapping[str, int]]) -> Json:
    """A construction: the rejections of every draw, in order, and what follows from them."""
    kinds = sorted({key for count in counts for key in count if key.startswith("kind ")})
    rejections = [count.get("rejections", 0) for count in counts]
    powers = [Fraction(k, samples) for k in rejections]
    return {"samples of a draw": samples, "rejections": rejections, "median": percentile(powers, Fraction(1, 2)),
            "10th percentile": percentile(powers, Fraction(1, 10)),
            "90th percentile": percentile(powers, Fraction(9, 10)),
            "draws": {kind[5:]: sum(count.get(kind, 0) for count in counts) for kind in kinds},
            "not evaluable samples": sum(count.get("not evaluable", 0) for count in counts)}


def power_study(given: Validation, units: int, plan: Plan = REGISTERED, workers: int = 1,
                do: Optional[Doing] = None) -> Json:
    """The power of a design under every construction, the agreement of the cheaper setting with the
    registered one, and the rule. A draw that gives no population has power 0. When more than one
    percent of the compared decisions differ, the rule's power is computed again, on the same
    samples, with 9,999 resamples. The registered plan runs at a candidate of 13.6 only."""
    starts = len(given.differences)
    if plan == REGISTERED:
        admitted(starts, units)
    if do is None:
        do = functools.partial(_mapped, workers=workers)
    draws = range(plan.draws)
    ready = [population(RULE, outer_draw(plan, given, i), given).laws is not None for i in draws]
    also = agreement_samples(ready, plan.rule_samples, plan.agreement)
    out: Json = {"design": f"{starts}x{units}", "plan": plan.name, "target": TARGET,
                 "resamples": plan.resamples,
                 "starts without a loss at L_floor": sum(size <= 0 for size in given.floors),
                 "constructions": {}}
    for name in CONSTRUCTIONS:
        samples = plan.rule_samples if name == RULE else plan.other_samples
        counts = do(power_draw, [PowerJob(plan, given, units, name, i, samples, plan.resamples,
                                          also[i] if name == RULE else 0) for i in draws])
        out["constructions"][name] = summary(samples, counts)
        if name == RULE:
            compared = sum(count["checked"] for count in counts)
            differ = sum(count["checked, differ"] for count in counts)
            again = bool(compared) and Fraction(differ, compared) > AGREEMENT_LIMIT
            if again:
                counts = do(power_draw, [PowerJob(plan, given, units, name, i, samples,
                                                  B_REGISTERED) for i in draws])
                out["constructions"][name] = summary(samples, counts)
            out["agreement"] = {"compared": compared, "differ": differ,
                                "computed again at 9,999": again}
            out["meets the power rule"] = holds(
                [Fraction(k, samples) for k in out["constructions"][name]["rejections"]])
    return out


def as_stored(value: Any) -> Any:
    """A result as its JSON file gives it back, a fraction as its text."""
    return json.loads(json.dumps(value, default=str))


@functools.lru_cache(maxsize=None)
def _outer(given: Validation, plan: Plan, name: str) -> Tuple[Tuple[str, bool], ...]:
    found = [population(name, outer_draw(plan, given, draw), given) for draw in range(plan.draws)]
    return tuple((x.kind, x.laws is not None and all(
        law.normal is None and len({round(v * SCALE) for v, w in law.atoms if w}) == 1
        for law in x.laws)) for x in found)


def kinds_of(given: Validation, plan: Plan, name: str) -> Tuple[str, ...]:
    """What the population of every outer draw is under a construction. No sample is drawn."""
    return tuple(kind for kind, _ in _outer(given, plan, name))


def still_of(given: Validation, plan: Plan, name: str) -> Tuple[bool, ...]:
    """Which outer draws have a population with one value in every start, on the grid of the samples.
    None of their samples has a variance (A.13, 5 (f))."""
    return tuple(still for _, still in _outer(given, plan, name))


def stored_power(row: Any, given: Validation, units: int, plan: Plan = REGISTERED) -> bool:
    """Whether a stored power study meets the rule of 13.7. It has to be a study of this input and
    design at the registered plan, with every construction and draw. Which draws have no population
    follows from the input and is computed again; every other figure has to be the one that the
    rejections of the draws give."""
    starts = len(given.differences)
    where = f"the power study of {starts}x{units}"
    try:
        made = row["constructions"]
        whole(isinstance(made, dict) and set(made) == set(CONSTRUCTIONS), f"{where}: constructions")
        for name, x in made.items():
            samples = plan.rule_samples if name == RULE else plan.other_samples
            counts, kinds = x["rejections"], kinds_of(given, plan, name)
            whole(isinstance(counts, list) and len(counts) == plan.draws and all(
                type(k) is int and 0 <= k <= samples for k in counts), f"{where}: {name}, draws")
            whole(all(k == 0 for k, kind in zip(counts, kinds) if kind in (ALL_ZERO, INFEASIBLE)),
                  f"{where}: {name}, a rejection of a draw without a population")
            still = still_of(given, plan, name)
            whole(not any(k for k, one in zip(counts, still) if one),
                  f"{where}: {name}, a rejection of a draw without a variance")
            idle = x["not evaluable samples"]
            drawn = sum(kind not in (ALL_ZERO, INFEASIBLE) for kind in kinds)
            whole(type(idle) is int
                  and sum(still) * samples <= idle <= drawn * samples - sum(counts),
                  f"{where}: {name}, samples that are not evaluable")
            due = summary(samples, [{"rejections": k, f"kind {kind}": 1}
                                    for k, kind in zip(counts, kinds)])
            whole(same(x, as_stored({**due, "not evaluable samples": idle})),
                  f"{where}: {name} is not what its draws give")
        seen, differ = row["agreement"]["compared"], row["agreement"]["differ"]
        empty = sum(kind in (ALL_ZERO, INFEASIBLE) for kind in kinds_of(given, plan, RULE))
        whole(type(seen) is int and type(differ) is int and 0 <= differ <= seen
              and seen == min(plan.agreement, (plan.draws - empty) * plan.rule_samples),
              f"{where}: the comparison with 9,999 resamples")
        ready = [kind not in (ALL_ZERO, INFEASIBLE) for kind in kinds_of(given, plan, RULE)]
        whole(differ <= seen - sum(n for n, one in zip(agreement_samples(
            ready, plan.rule_samples, plan.agreement), still_of(given, plan, RULE)) if one),
            f"{where}: a sample without a variance that the comparison decided in two ways")
        meets = holds([Fraction(k, plan.rule_samples) for k in made[RULE]["rejections"]])
        whole(same(row, as_stored({
            "design": f"{starts}x{units}", "plan": plan.name, "target": TARGET,
            "resamples": plan.resamples,
            "starts without a loss at L_floor": sum(size <= 0 for size in given.floors),
            "constructions": made, "agreement": {
                "compared": seen, "differ": differ, "computed again at 9,999":
                bool(seen) and Fraction(differ, seen) > AGREEMENT_LIMIT},
            "meets the power rule": meets})), f"{where}: fields that do not agree")
    except (KeyError, TypeError, AttributeError) as error:
        raise Malformed(f"{where}: not a power study: {error!r}") from error
    return meets


# ── the evidence of a protocol (13.6; A.8, 5 and 6) ─────────────────────────────────────────
EVIDENCE = "maaos-t15-calibration/4"
#: The passes of the study (A.11, 10). There is no other one.
PASSES = ("original", "regeneration 1", "regeneration 2")


def source() -> str:
    """The procedure that made the evidence: the sha256 of this file."""
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


def environment() -> Json:
    """The versions that made the evidence. A study is made again with the same (A.11, 10)."""
    return {"python": platform.python_version(), "numpy": np.__version__}


def is_environment(stated: Any) -> bool:
    return isinstance(stated, dict) and set(stated) == {"python", "numpy"} and all(
        type(x) is str and re.fullmatch(r"[0-9]+(\.[0-9A-Za-z+]+)+", x) for x in stated.values())


def is_digest(stated: Any) -> bool:
    return type(stated) is str and re.fullmatch("[0-9a-f]{64}", stated) is not None


def input_json(given: Validation) -> Json:
    """The validation input of the power study, as the evidence holds it."""
    return {"differences": [[str(x) for x in d] for d in given.differences],
            "floors": [str(x) for x in given.floors], "largest": str(given.largest)}


def input_of(stated: Any) -> Validation:
    given = Validation.of([[Fraction(x) for x in d] for d in stated["differences"]],
                          [Fraction(x) for x in stated["floors"]], Fraction(stated["largest"]))
    whole(same(stated, input_json(given)), "the validation input is not in its form")
    return given


#: The designs of the secondary endpoints when a planning-relevant start has so many units.
Designs = Callable[[int], Mapping[str, Design]]


@dataclass(frozen=True)
class Judged:
    """What the evidence gives: the design of item 4, and the secondary endpoints that are not
    calibrated, each with its reason."""
    selection: Selection
    uncalibrated: Mapping[str, str]


def hours_of_study(evidence: Json) -> float:
    """What the whole study had used when this pass ended, by its evidence."""
    hours = evidence["processor-hours"]
    whole(type(hours) is float and before_the_account() <= hours <= CEILING_HOURS,
          f"a study of {hours!r} processor-hours, and the ceiling is {CEILING_HOURS}")
    return float(hours)


def judged(evidence: Any, starts: int, designs: Designs, which: str = PASSES[0]) -> Judged:
    """The order of 13.6 applied again to the stored evidence. `starts` is S_rel of the screen and
    `designs` what the units give; neither is taken from the evidence. It holds the candidates that
    were tried, in ascending order: the nine cells of each, the power study of each that met the
    standard, and none after the one that is selected. It names the pass that it is of, which has
    to be `which` (A.12, 5), the file of its input and the versions it was made with, and says what
    the whole study used, which is not above the ceiling."""
    try:
        whole(set(evidence) == {"format", "pass", "source", "environment", "input", "prepared",
                                "candidates", "designs", "secondary", "processor-hours"}
              and evidence["format"] == EVIDENCE, f"not {EVIDENCE}")
        whole(evidence["pass"] == which, f"evidence of the pass {evidence['pass']!r}, and not of "
                                         f"{which!r}")
        whole(evidence["source"] == source(), "evidence of another procedure than this one")
        whole(is_environment(evidence["environment"]), "the versions of Python and numpy")
        whole(is_digest(evidence["prepared"]), "the file of the input has no sha256")
        hours_of_study(evidence)
        given = input_of(evidence["input"])
        whole(len(given.differences) == starts,
              f"evidence for {len(given.differences)} starts, and the screen gives {starts}")
        whole(type(evidence["candidates"]) is list, "the candidates are no list")
        tried = {c["units"]: c for c in evidence["candidates"]}
        whole(all(set(c) == {"units", "cells", "power"} and type(c["units"]) is int
                  for c in evidence["candidates"]), "other fields of a candidate")
    except Malformed:
        raise
    except (KeyError, TypeError, AttributeError, ValueError, ArithmeticError) as error:
        raise Malformed(f"not {EVIDENCE}: {error!r}") from error

    def of(units: int) -> Json:
        whole(units in tried, f"no evidence for the candidate of {units} units")
        return dict(tried[units])

    def calibrated(units: int) -> bool:
        ok = meets_standard(of(units)["cells"], starts, units)
        whole(ok or of(units)["power"] is None, f"a power study of {units} units, which failed")
        return ok
    chosen = select_design(starts, calibrated,
                           lambda units: stored_power(of(units)["power"], given, units))
    whole([c["units"] for c in evidence["candidates"]] == list(chosen.tried),
          f"evidence for other candidates than {list(chosen.tried)}")
    due = designs(chosen.units)
    whole(same(evidence["designs"], {item: list(d) for item, d in due.items()}),
          "the secondary endpoints at other designs than their units give")
    return Judged(chosen, uncalibrated(evidence["secondary"], due))


#: What two passes can differ in: which one it is, and the total of the one account, which only grows.
LEFT_OUT = ("pass", "processor-hours")
#: The last charge of a pass, after which its evidence says the total.
LAST = "between the batches"


def parts_of(evidence: Json) -> Json:
    """The evidence of a pass by the parts that are compared. The last one is all of it but what
    `LEFT_OUT` names, so that a difference in no other part is found too."""
    tried = evidence["candidates"]
    studies = [(c["units"], c["power"]) for c in tried if c["power"] is not None]

    def drawn(*fields: str) -> Json:
        """These fields of every construction of every power study."""
        return {f"{units} units, {name}": [x[field] for field in fields] for units, power in studies
                for name, x in power["constructions"].items()}
    return {
        "the cells of stage 2": [[c["units"], c["cells"]] for c in tried],
        "the kinds of the outer draws": drawn("draws"),
        "the simulated rejections": drawn("samples of a draw", "rejections",
                                          "not evaluable samples"),
        "the agreement with 9,999 resamples": [[n, power["agreement"]] for n, power in studies],
        "the selection of the design": [                  # no power study where the standard failed
            [c["units"], c["power"] and c["power"]["meets the power rule"]] for c in tried],
        "the designs of the secondary endpoints": evidence["designs"],
        "the cells of the secondary endpoints": evidence["secondary"],
        **{name: evidence[name] for name in (
            "input", "prepared", "source", "environment", "format")},
        "all but what is left out": {k: v for k, v in evidence.items() if k not in LEFT_OUT}}


def compared(first: Json, second: Json) -> Dict[str, bool]:
    """Of every part whether two passes of the study have the same, as JSON."""
    mine, other = parts_of(first), parts_of(second)
    return {name: same(mine[name], other[name]) for name in mine}


# ── the commands of S7a ─────────────────────────────────────────────────────────────────────
#: Processor-hours of the whole statistical study, of every worker and every run (A.8, 4; A.16, 1;
#: first 8, then 10). New work is admitted against it. What an earlier line of the account says is
#: judged by the ceiling that the line of its batch states.
CEILING_HOURS = 20
#: What was used before the account was kept, in processor-hours: the running record for the first
#: and the third (a run of stage 0 takes 54.3 processor seconds), `regeneration.json` for the second.
CHARGED = (("stage 0: two runs of the timing", 0.030),
           ("stage 1: the map and its two regenerations", 0.914),
           ("three runs of stage 1 before a correction of the kernel", 0.863))
#: What stage 1 took over what was forecast for it, 0.9140 against 0.7971 processor-hours, rounded up:
#: later work is reserved at its forecast times this.
EXCESS = 1.147
#: The one account of the study: outside of the repository, in the home directory that the system
#: has for the user, whatever the environment says. Every launch of every checkout spends from it.
ACCOUNT = (pathlib.Path(pwd.getpwuid(os.getuid()).pw_dir) / ".local" / "state" / "maaos-t15"
           / "study" / "account.jsonl")
#: The most that a batch of the study is forecast to take, in processor-hours.
BATCH_HOURS = 0.05
#: Seconds from one reading of a running batch to the next, and what writing a reading down and
#: stopping the workers can take.
POLL, STOP = 1.0, 1.0
#: The largest sizes the populations of decision 15.5 allow, for the forecast only.
E_LARGEST, B_STRATUM = (40,) * 30, (10,) * 8 + (5,) * 10
FORECAST_DESIGNS: Dict[str, Design] = {
    "5": E_LARGEST + B_STRATUM, "6": E_LARGEST + B_STRATUM, "7": E_LARGEST,
    "8": E_LARGEST + B_STRATUM, "9": E_LARGEST + B_STRATUM, "11a": (4,) * 48, "11b": (4,) * 30,
    "12": B_STRATUM,
}


def written(path: pathlib.Path, value: Json) -> None:
    """A result file is written once; an existing one is not replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def processor_seconds() -> float:
    """Of this process and of its workers that have ended."""
    used = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(u.ru_utime + u.ru_stime for u in used)


def running_seconds() -> float:
    """Of the live descendants of this process, and of the children that those waited for."""
    up: Dict[int, int] = {}
    ticks: Dict[int, int] = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat", "rb") as f:
                    said = f.read().rpartition(b")")[2].split()
            except OSError:                               # it ended in the meantime
                continue
            up[int(name)], ticks[int(name)] = int(said[1]), sum(map(int, said[11:15]))
    total, these = 0, {os.getpid()}
    while these:
        these = {pid for pid, parent in up.items() if parent in these}
        total += sum(ticks[pid] for pid in these)
    return total / os.sysconf("SC_CLK_TCK")


def consumed() -> float:
    """The processor seconds of this process and of all its workers, ended or not."""
    return processor_seconds() + running_seconds()


def counts_digest(gave: Sequence[Mapping[str, int]]) -> str:
    return hashlib.sha256(json.dumps([dict(each) for each in gave], sort_keys=True).encode()
                          ).hexdigest()


def before_the_account() -> float:
    return sum(hours for _, hours in CHARGED)


def unseen(workers: int) -> float:
    """The most processor-hours between two readings and until the workers are stopped: this process
    and each worker, with one thread each, at work all that time."""
    return (workers + 1) * (POLL + STOP) / 3600


class OverBudget(RuntimeError):
    """Work that does not fit in what is left of the ceiling, and is not begun; or a study that is
    over, since its total is above the ceiling or was about to be. The phase stops for the owner."""


class AnotherLaunch(RuntimeError):
    """The account is in the hands of another process."""


#: Of the study as of every other work of the phase ("Workload and budgets").
MOST_WORKERS, ADDRESSES = 3, 4_000_000 * 1024


def _labour(pipe: Connection, work: Callable[[Any], Any], jobs: Sequence[Any]) -> None:
    """A worker: its jobs one after the other, then what they gave, or the text of what failed. It
    does not outlive the process that reads its time, and has the address space of a worker."""
    main = multiprocessing.parent_process()
    most = resource.getrlimit(resource.RLIMIT_AS)[1]
    limit = ADDRESSES if most == resource.RLIM_INFINITY else min(most, ADDRESSES)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    def end() -> None:
        assert main is not None
        main.join()
        os._exit(1)
    if main is not None:
        threading.Thread(target=end, daemon=True).start()
    try:
        pipe.send([work(job) for job in jobs])
    except Exception:
        pipe.send(traceback.format_exc())


class Account:
    """The processor time of the study: one file of JSON lines, only appended to (A.10, 10).

        reserved  a batch may begin: its forecast with the measured excess, the margin of it, and the
                  ceiling under which it was admitted
        seen      what the batch has used until now, by this process and its workers
        used      the batch is over, or it failed: what it used
        overrun   the study is over: its total. No launch does anything after it

    An account works for one of the `PASSES`, and every line says which. The file, its total, its
    lock and the ceiling are those of all passes, and an overrun ends them all (A.11, 10).

    A batch without its `used` was interrupted. It is charged the larger of its reservation and its
    last reading with the margin.

    Everything of a batch, its readings with the margin and the total after it, is judged by the
    ceiling of its own line, and not by the constant of the code that reads it. So a study that was
    stopped under a lower ceiling stays stopped after the ceiling is raised, with or without its
    `overrun`, and one that was not stopped goes on with all that it was charged (A.16, 1).

    The ceiling is not a physical limit. While a batch runs, the processor time is read every `POLL`
    seconds, and the workers are stopped when the total comes closer to the ceiling than the margin.
    Between two readings and until the workers are stopped nobody sees what they use: it is at most
    one processor for this process and for each worker, `unseen`, and that is the margin. If this
    process is held up for longer than that, the total can pass the ceiling before it is read. It is
    then written down and the study is over all the same; it is found late, and not prevented.

    What a finished batch gave is kept in a file beside the account, in a folder of its pass, its
    procedure, its versions and its input, under the digest of its jobs. A launch after a cut takes
    it from there and spends nothing on it (A.10, 14). Another pass has another folder: it finds
    nothing there and computes everything again.

    A process holds the account alone. The files protect against accidents, and not against somebody
    who removes them, sets them back or writes one."""

    def __init__(self, path: Optional[pathlib.Path] = None, prepared: str = "",
                 which: str = PASSES[0], watch: Callable[[], object] = lambda: None) -> None:
        whole(which in PASSES, f"{which!r} is no pass of the study")
        self.path = ACCOUNT if path is None else path
        self.prepared = prepared                          # the input that the batches are of
        self.which = which                                # the pass that they are of
        self.watch = watch                                # asked at every reading: it raises
        self._since: Optional[float] = None               # of a launch: charged up to here
        self._before = self._seen = 0.0                   # of a batch: the total, its last reading

    def lines(self) -> List[Json]:
        """What the file says. A line that a cut left unfinished, or that its past does not give, is
        refused, and nothing is begun on such a file until somebody has looked at it."""
        if not self.path.exists():
            return []
        try:
            text = self.path.read_text(encoding="utf-8")
            out = [json.loads(line) for line in text.split("\n")[:-1]]
        except (OSError, ValueError, RecursionError) as error:
            raise Malformed(f"{self.path.name}: {error}") from error
        whole(not text or text.endswith("\n"), f"{self.path.name}: its last line has no end")
        whole(all(isinstance(line, dict) for line in out), f"{self.path.name}: a line is no entry")
        last: Json = {"kind": "used", "what": None}
        for i, line in enumerate(out):
            kind, hours = line.get("kind"), line.get("processor-hours")
            running = last["kind"] in ("reserved", "seen") and (last["pass"], last["what"]) == (
                line.get("pass"), line.get("what"))
            whole(set(line) == {"kind", "pass", "what", "processor-hours", *(
                ("margin", "ceiling") if kind == "reserved" else ())} and line["pass"] in PASSES
                and type(hours) is float and 0 <= hours < math.inf
                and last["kind"] != "overrun" and (
                    kind == "reserved" and type(line["margin"]) is float
                    and 0 <= line["margin"] < math.inf
                    and type(line["ceiling"]) is float and 0 < line["ceiling"] <= CEILING_HOURS
                    or kind in ("seen", "used") and running and (
                        last["kind"] == "reserved" or hours >= last["processor-hours"])
                    or kind == "overrun"), f"line {i + 1} of {self.path.name}")
            last = line
        return out

    def _totals(self) -> Iterator[Tuple[Json, float]]:
        """Every line with the total after it."""
        total, reserved, margin, batch = before_the_account(), 0.0, 0.0, 0.0
        for line in self.lines():
            kind, hours = line["kind"], line["processor-hours"]
            if kind == "reserved":
                total, reserved, margin = total + batch, hours, line["margin"]
                batch = max(reserved, margin)
            elif kind == "seen":
                batch = max(reserved, hours + margin)
            elif kind == "used":
                total, batch = total + hours, 0.0
            yield line, total + batch

    def used(self) -> float:
        *_, total = before_the_account(), *(total for _, total in self._totals())
        return total

    def finished(self, hours: Any) -> bool:
        """Whether evidence with these processor-hours was made at an end of this pass."""
        return any((line["pass"], line["what"], line["kind"]) == (self.which, LAST, "used")
                   and total == hours for line, total in self._totals())

    def _append(self, kind: str, what: str, hours: float, margin: float = 0.0) -> None:
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "pass": self.which, "what": what,
                                "processor-hours": float(hours), **(
                {"margin": float(margin), "ceiling": float(CEILING_HOURS)}
                if kind == "reserved" else {})}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if new:
            place = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(place)
            finally:
                os.close(place)

    @contextlib.contextmanager
    def alone(self) -> Iterator[None]:
        """A launch of the study: no other process has the account until it is over. A second launch
        is refused, and so is one after the study is over."""
        if self._since is not None:
            yield
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        place = os.open(self.path.parent, os.O_RDONLY)
        try:
            try:
                fcntl.flock(place, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise AnotherLaunch(f"another launch of the study has {self.path.name}") from error
            self._settle()
            self._since = consumed()
            try:
                yield
            finally:
                self._since = None
        finally:
            os.close(place)

    def _ended(self) -> bool:
        lines = self.lines()
        return bool(lines) and lines[-1]["kind"] == "overrun"

    def _stopped(self) -> bool:
        """Whether a reading of a batch, with the margin that was kept free for it, or the total after
        a batch was above the ceiling of that batch. The study is stopped then, also when a cut left
        no line after the reading or none after the charge (A.13, 10), and it stays so when the
        ceiling is raised (A.16, 1)."""
        before = total = before_the_account()
        margin, ceiling = 0.0, float(CEILING_HOURS)
        for line, after in self._totals():
            if line["kind"] == "reserved":
                if total > ceiling:                       # after the batch that is over now
                    return True
                before, margin, ceiling = total, line["margin"], line["ceiling"]
            elif line["kind"] == "seen" and before + line["processor-hours"] > ceiling - margin:
                return True
            total = after
        return total > ceiling

    def over(self) -> bool:
        """Whether the study is over without a result, for every pass of it. Nothing is written."""
        return self._ended() or self._stopped()

    def _settle(self, stopped: bool = False) -> None:
        """Refuse to go on once the total is above the ceiling, or a batch was stopped before it. It
        is written down once, and holds for every later launch."""
        used = self.used()
        if (stopped or self._stopped()) and not self._ended():
            self._append("overrun", "the study", used)
        if self.over():
            last = [line["ceiling"] for line in self.lines() if line["kind"] == "reserved"][-1:]
            raise OverBudget(f"the study is over: {used:.3f} of {(last or [CEILING_HOURS])[0]:g} "
                             f"processor-hours used, and it has no result")

    def fits(self, what: str, hours: float, workers: int = 0) -> None:
        """Refuse work whose forecast does not fit in what is left."""
        used, reserved, margin = self.used(), hours * EXCESS, unseen(workers)
        if used + reserved + margin > CEILING_HOURS:
            raise OverBudget(f"{what}: {reserved:.2f} processor-hours reserved, {used:.2f} of "
                             f"{CEILING_HOURS} used, {margin:.4f} kept free")

    def run(self, what: str, hours: float, work: Callable[[], Any], workers: int = 0) -> Any:
        """One batch: reserved before it begins, charged with what was used since the last one."""
        with self.alone():
            self.fits(what, hours, workers)
            self._before, self._seen = self.used(), 0.0
            self._append("reserved", what, hours * EXCESS, unseen(workers))
            try:
                done = work()
            except Exception as error:
                self._charge(what, isinstance(error, OverBudget))
                raise
            self._charge(what)
            return done

    def _charge(self, what: str, stopped: bool = False) -> None:
        assert self._since is not None
        now = consumed()
        self._append("used", what, max((now - self._since) / 3600, self._seen))
        self._since = now
        self._settle(stopped)

    def total(self) -> float:
        """What the study used in all, with what this launch used since its last batch. None once the
        study is over."""
        self._settle()
        self._before, self._seen = self.used(), 0.0
        self._append("reserved", LAST, 0.0)
        self._charge(LAST)
        return self.used()

    def _kept(self) -> pathlib.Path:
        """The folder of the finished batches of this pass, by this procedure on this input."""
        name = "|".join((self.which, source(), *environment().values(), self.prepared))
        return self.path.with_name("batches") / hashlib.sha256(name.encode()).hexdigest()

    def left(self, what: str, hours: float, perhaps: float = 0.0) -> float:
        """The forecast of a piece of the study less that of its batches that are finished. What it
        needs `perhaps` counts before it begins, and not after a cut, when it may be known already
        that it is not needed; its batches are admitted one by one in any case."""
        batches = [self._batch(path) for path in sorted(self._kept().glob("*.json"))]
        done = [batch["forecast"] for batch in batches if batch["of"]["what"] == what]
        return max(hours - sum(done), 0.0) if done else hours + perhaps

    def _of(self, name: str, what: str, said: str) -> Json:
        """Of what a batch is that is kept (A.13, 12)."""
        return {"pass": self.which, "source": source(), "environment": environment(),
                "input": self.prepared, "batch": name, "what": what,
                "work": hashlib.sha256(said.encode()).hexdigest()}

    def _batch(self, path: pathlib.Path) -> Json:
        """A batch that is kept, whole, of this pass and paid for: the account has a reservation of
        this pass for it."""
        try:
            batch: Json = json.loads(path.read_text(encoding="utf-8"))
            of, gave = batch["of"], batch["gave"]
            whole(set(batch) == {"of", "forecast", "gave", "sha256"} and all(
                type(n) is int and n >= 0 for each in gave for n in each.values())
                and type(batch["forecast"]) is float and 0 <= batch["forecast"] < math.inf
                and batch["sha256"] == counts_digest(gave) and path.stem == of["work"],
                f"{path.name}: a batch that is kept, and is not whole")
            due = self._of(of["batch"], of["what"], "")
        except (KeyError, TypeError, AttributeError, ValueError, RecursionError) as error:
            raise Malformed(f"{path.name}: what is kept of a batch: {error!r}") from error
        whole(of == {**due, "work": of["work"]}, f"{path.name}: a batch of another pass, procedure "
                                                 f"or input")
        whole(any((line["kind"], line["pass"], line["what"]) == ("reserved", self.which, of["batch"])
                  for line in self.lines()), f"{path.name}: the account has no reservation of the "
                                             f"pass {self.which!r} for this batch")
        return batch

    def _once(self, name: str, what: str, hours: float, work: Callable[[Any], "Counter[str]"],
              jobs: Sequence[Any], workers: int) -> List["Counter[str]"]:
        """A batch, computed now or finished before, while the study is not over."""
        self._settle()
        said = f"{work.__module__}.{work.__qualname__}|{list(jobs)!r}"
        of = self._of(name, what, said)
        path = self._kept() / f"{of['work']}.json"
        if path.is_file():
            batch = self._batch(path)
            whole(batch["of"] == of and len(batch["gave"]) == len(jobs), f"{name}: what is kept of it")
            return [Counter(each) for each in batch["gave"]]

        def kept() -> List["Counter[str]"]:
            """What the batch gave, in its file before it is charged: a cut in between leaves the
            reservation charged and nothing to compute again."""
            done = self._watched(name, work, jobs, workers)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            with open(part, "w", encoding="utf-8") as f:
                f.write(json.dumps({"of": of, "forecast": float(hours), "gave": done,
                                    "sha256": counts_digest(done)}))
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, path)                        # whole, or not there
            return done
        gave: List["Counter[str]"] = self.run(name, hours, kept, workers)
        return gave

    def batches(self, what: str, hours: Callable[[Any], float], workers: int) -> Doing:
        """How a study does its jobs: in batches of at most `BATCH_HOURS` by the forecast of each
        job, one after the other, each in its own worker processes. What a job gives does not depend
        on the batch or the worker."""
        if not 1 <= workers <= MOST_WORKERS:
            raise ValueError(f"a batch runs in one to {MOST_WORKERS} worker processes")

        def do(work: Callable[[Any], "Counter[str]"], jobs: Sequence[Any]) -> List["Counter[str]"]:
            cut: List[List[Any]] = []
            free, out = 0.0, []
            for job in jobs:
                each = hours(job)
                whole(each <= BATCH_HOURS, f"{what}: a job of {each:.3f} processor-hours")
                if not cut or each > free:
                    cut.append([])
                    free = BATCH_HOURS
                cut[-1].append(job)
                free -= each
            for i, batch in enumerate(cut):
                out += self._once(f"{what}, batch {i + 1} of {len(cut)}", what, sum(
                    map(hours, batch)), work, batch, workers)
            return out
        return do

    def _watched(self, what: str, work: Callable[[Any], Any], jobs: Sequence[Any], workers: int
                 ) -> List[Any]:
        """The jobs in worker processes, whose time is read while they run."""
        os.environ["OPENBLAS_NUM_THREADS"] = "1"          # one thread, as the margin assumes
        start, count = multiprocessing.get_context("spawn"), min(workers, len(jobs))
        out: List[Any] = [None] * len(jobs)
        hired: Dict[Connection, Tuple[int, Any]] = {}
        try:
            for i in range(count):
                mine, theirs = start.Pipe(duplex=False)
                process = start.Process(target=_labour, args=(theirs, work, jobs[i::count]),
                                        daemon=True)
                process.start()
                theirs.close()
                hired[mine] = i, process
            waiting = list(hired)
            while waiting:
                for pipe in wait(waiting, POLL):
                    assert isinstance(pipe, Connection)
                    waiting.remove(pipe)
                    try:
                        said = pipe.recv()
                    except (EOFError, OSError) as error:
                        raise RuntimeError(f"{what}: a worker died") from error
                    if isinstance(said, str):
                        raise RuntimeError(f"{what}: {said}")
                    out[hired[pipe][0]::count] = said
                self._read(what, workers)
            return out
        finally:
            for pipe, (_, process) in hired.items():
                process.kill()
                process.join()
                pipe.close()

    def _read(self, what: str, workers: int) -> None:
        """Write down what the batch used until now, and stop it before the ceiling, or when the
        memory of the machine is short."""
        assert self._since is not None
        self._seen = max((consumed() - self._since) / 3600, self._seen)
        self._append("seen", what, self._seen)
        if self._before + self._seen > CEILING_HOURS - unseen(workers):
            raise OverBudget(f"{what}: stopped")
        self.watch()


def machine() -> Json:
    model = "unknown"
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            model = next((line.split(":", 1)[1].strip() for line in f
                          if line.startswith("model name")), model)
    return {"processor": model, "logical processors": os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__}


def timed(starts: int, units: int, count: int, seconds: float) -> Json:
    """Data sets resampled in a second of processor time by `analyse`, the whole procedure, on
    samples of null C8, in which every start varies."""
    label = ("benchmark", f"design={starts}x{units}", f"resamples={count}")
    data, draws = generator(*label, "use=data"), generator(*label, "use=resample")
    laws, design = laws_of("4", "C8", starts), (units,) * starts
    begun, done = time.process_time(), 0
    while time.process_time() - begun < seconds or not done:
        analyse(draw_sample(laws, design, data), ENDPOINTS["4"], draws, count)
        done += 1
    used = time.process_time() - begun
    return {"resamples": count, "samples": done, "processor seconds": round(used, 3),
            "resampled data sets per second": round(done * count / used)}


#: The data sets of a design that are resampled in a second at a number of resamples.
Rate = Callable[[Design, int], float]


def hours_of(rate: Rate, design: Design, samples: int, count: int) -> float:
    return samples * count / rate(design, count) / 3600


def hours_of_cells(rate: Rate, cells: Sequence[Cell]) -> float:
    """Stage 2 on these cells."""
    return sum(hours_of(rate, cell.design, STANDARD.replications, B_REGISTERED) for cell in cells)


def hours_of_power(rate: Rate, design: Design) -> Tuple[float, float]:
    """The power study of a design, and its rule computed again at 9,999."""
    ruled = REGISTERED.draws * REGISTERED.rule_samples
    rest = REGISTERED.draws * REGISTERED.other_samples * (len(CONSTRUCTIONS) - 1)
    return (hours_of(rate, design, ruled + rest, B_MAP)
            + hours_of(rate, design, REGISTERED.agreement, B_REGISTERED),
            hours_of(rate, design, ruled, B_REGISTERED))


def hours_of_block(rate: Rate, job: Job) -> float:
    """A block of a cell of stage 2."""
    return hours_of(rate, job[1].design, BLOCK, B_REGISTERED)


def hours_of_draw(rate: Rate, job: PowerJob) -> float:
    """An outer draw of a power study under one construction."""
    design = (job.units,) * len(job.given.differences)
    return (hours_of(rate, design, job.samples, job.resamples)
            + hours_of(rate, design, job.checked, B_REGISTERED))


def rate_of(rows: Sequence[Json]) -> Rate:
    """From the rows of stage 0. The rate of a design that is not timed is the rate per resampled
    unit of the timed design nearest in units, at the same B."""
    def rate(design: Design, count: int) -> float:
        near = min((row for row in rows if row["resamples"] == count),
                   key=lambda row: (row["design"] != design_name(design),
                                    abs(row["units"] - sum(design))))
        return float(near["resampled data sets per second"] * near["units"] / sum(design))
    return rate


def study(given: Validation, designs: Designs, account: Account, rate: Rate, prepared: str,
          workers: int = 1) -> Json:
    """Stage 2 and the power study, in the order of 13.6, as the evidence that `judged` reads; then
    the secondary endpoints, at the units that the selected design gives them. `prepared` is the
    sha256 of the committed file that `given` was read from. A piece whose forecast does not
    fit in what is left of the ceiling is not begun; one that is begun is done in batches of the
    account, each admitted by itself, and a batch that an earlier launch of this pass finished is
    not done again. When the total is above the ceiling there is no result, also when nothing is
    left to do. It is run after the owner's approval of this input and before the protocol freeze,
    whose manifest holds its result (A.10, 8), and never on data that is not the registered
    validation run."""
    whole(is_digest(prepared), "the file of the input has no sha256")
    account.prepared = prepared

    def cells_of(what: str, cells: Sequence[Cell]) -> Any:
        account.fits(what, account.left(what, hours_of_cells(rate, cells)), workers)
        return as_stored(run_cells(STANDARD, cells, workers, account.batches(
            what, functools.partial(hours_of_block, rate), workers)))
    with account.alone():
        starts, tried, chosen = len(given.differences), [], FALLBACK_UNITS
        for units in candidates(starts):
            design = (units,) * starts
            name = design_name(design)
            rows, power = cells_of(f"stage 2, item 4, {name}", standard_cells(starts, units)), None
            if meets_standard(rows, starts, units):
                account.fits(f"power, {name}", account.left(
                    f"power, {name}", *hours_of_power(rate, design)), workers)
                power = as_stored(power_study(given, units, workers=workers, do=account.batches(
                    f"power, {name}", functools.partial(hours_of_draw, rate), workers)))
            tried.append({"units": units, "cells": rows, "power": power})
            if power is not None and stored_power(power, given, units):
                chosen = units
                break
        others = designs(chosen)
        evidence = {
            "format": EVIDENCE, "pass": account.which, "source": source(),
            "environment": environment(),
            "input": input_json(given), "prepared": prepared, "candidates": tried,
            "designs": {item: list(d) for item, d in others.items()},
            "secondary": cells_of("stage 2, the secondary endpoints", secondary_cells(others))}
        return {**evidence, "processor-hours": account.total()}


def forecast(rate: Rate) -> Json:
    """Processor-hours of the statistical study from `rate(design, B)`, data sets a second. Stage 2
    and the power study are taken at their largest: 30 starts, both candidates, the largest sizes
    of the secondary endpoints, and the power of the rule computed again at 9,999."""
    one = sum(hours_of(rate, cell.design, MAP.replications, MAP.resamples)
              + hours_of(rate, cell.design, MAP.checked, B_REGISTERED) for cell in map_cells())
    pair = [(n,) * STARTS_OF_E for n in candidates(STARTS_OF_E)]
    second = sum(hours_of_cells(rate, standard_cells(STARTS_OF_E, d[0])) for d in pair)
    others = hours_of_cells(rate, secondary_cells(FORECAST_DESIGNS))
    parts_of = [hours_of_power(rate, d) for d in pair]
    power, again = (sum(x) for x in zip(*parts_of))
    parts = {"stage 1, the run and two regenerations": 3 * one,
             "stage 2, item 4, both candidates at 30 starts": second,
             "stage 2, the secondary endpoints at their largest sizes": others,
             "power, both candidates": power,
             "power of the rule at 9,999, if the agreement check asks for it": again}
    return {"parts": {name: round(value, 2) for name, value in parts.items()},
            "total": round(sum(parts.values()), 2), "ceiling": CEILING_HOURS,
            "within the ceiling": sum(parts.values()) <= CEILING_HOURS}


def prices(rate: Rate, starts: int, designs: Designs, used: float) -> Json:
    """Processor-hours of one pass of the study and of the three (A.11, 10) for this number of
    planning-relevant starts, at worst: both candidates of 13.6 where there are two, the rule
    computed again at 9,999, and the secondary endpoints at the largest designs that the units can
    give. Every pass costs all of it, since none takes anything from another. `used` is what the
    account says; a pass fits by the forecast with the measured excess."""
    pair = candidates(starts)
    one = max(hours_of_cells(rate, secondary_cells(designs(n))) for n in (*pair, FALLBACK_UNITS))
    for n in pair:
        one += hours_of_cells(rate, standard_cells(starts, n)) + sum(
            hours_of_power(rate, (n,) * starts))

    def cost(passes: int) -> Json:
        plain, more = passes * one, passes * one * EXCESS
        return {"forecast": round(plain, 3), "with the excess": round(more, 3),
                "cumulative": round(used + plain, 3),
                "cumulative with the excess": round(used + more, 3),
                "fits": used + more <= CEILING_HOURS}
    return {"planning-relevant starts": starts, "candidates": list(pair), "used": round(used, 3),
            "ceiling": CEILING_HOURS, "one pass": cost(1), "three passes": cost(len(PASSES))}


def benchmark(seconds: float = 1.0) -> Json:
    """Stage 0. The rate of a design that is not timed is the rate per resampled unit of the timed
    design nearest in units, at the same B."""
    rows = [{"design": f"{s}x{n}", "units": s * n, **timed(s, n, count, seconds)}
            for s, n in MAP_DESIGNS for count in (B_MAP, B_REGISTERED)]
    return {"what": "stage 0: the integer implementation itself, one process; measured once on "
                    "this machine, not part of the byte-for-byte regeneration",
            "seeds": "PCG64 seeded with the first 16 bytes of sha256('t15|benchmark|design=<starts>"
                     "x<units>|resamples=<B>|use=<use>'); uses: data, resample",
            "machine": machine(), "rows": rows, "forecast in processor-hours": forecast(rate_of(rows))}


def calibration_map(workers: int) -> Json:
    return {"what": "stage 1 of ADR T15, decision 13.5: a diagnostic map; it selects nothing and "
                    "the standard is judged on stage 2",
            "seeds": SEED_RULE, "numpy": np.__version__,
            "nulls": {name: NULLS[name].text for name in PRIMARY_NULLS},
            "largest count within 0.0375": largest_count(MAP.replications, TOLERANCE),
            "cells": run_cells(MAP, map_cells(), workers)}


#: The table of A.4: the probability of a sample without a loss, by loss rate and number of units.
A4 = {"C3": (Fraction(1, 100), {100: 0.366, 300: 0.049, 368: 0.0248, 450: 0.011, 600: 0.0024}),
      "C5": (Fraction(1, 200), {100: 0.606, 300: 0.222, 450: 0.105, 600: 0.049, 736: 0.025})}
BOUNDS_NOTE = ("the ADR gives its bounds without their derivation; those here are derived in "
               "`loss_free_bound`, another calculation with other figures; both are lower bounds "
               "of one probability")
A4_NOTE = ("the row at 0.01 is null C3 itself; the row at 0.005 is read against C5, which has that "
           "loss rate and other gains; 368 and 736 units are no design of the map")


def analysis(stored: Json) -> Json:
    """What follows without a run: the bounds under C5 beside those of the ADR, the floors and the
    candidates; and the map read against A.3 and A.4 and against the bounds."""
    cells = {(row["null"], row["design"]): row for row in stored["cells"]}
    bounds = []
    for n, (first, last, given) in EXCLUDED.items():
        mine = {s: loss_free_bound(s, n) for s in range(first, last + 1)}
        bounds.append({
            "units per start": n, "starts": f"{first} to {last}", "lower bound in the ADR":
            float(given), "lower bound here, by starts": {s: round(b, 4) for s, b in mine.items()},
            "smallest here": round(min(mine.values()), 4),
            "no smaller than the ADR's": min(mine.values()) >= given,
            "above 0.0375": min(mine.values()) > TOLERANCE,
            "measured on the map, B = 999": {
                design: cells["C5", design]["rate"][UPPER] for design in
                (f"{s}x{n}" for s in STARTS) if ("C5", design) in cells
                and excluded(int(design.split("x")[0]), n)}})
    null = cells["C2", "30x10"]
    a3 = {"expected": "no sample is rejected (analysis)", "rejections": null["rejections"][UPPER],
          "replications": null["replications"], "without a loss": null["without a loss"],
          "expected share without a loss": round(0.99 ** 300, 4),
          "not evaluable": null["not evaluable"]}
    a4 = [{"null": name, "loss rate": float(q), "units": units, "design": row["design"],
           "expected in A.4": expected, "exact (1 - q)^N": round(float((1 - q) ** units), 4),
           "share without a loss": row["without a loss"] / row["replications"],
           "rejected among those": row["without a loss, rejected"],
           "rejected with a loss": row["rejections"][UPPER] - row["without a loss, rejected"],
           "rejections": row["rejections"][UPPER], "rate": row["rate"][UPPER]}
          for name, (q, table) in A4.items() for units, expected in table.items()
          for row in stored["cells"] if row["null"] == name and row["units"] == units]
    compared = sum(row["checked at 9,999"] for row in stored["cells"])
    differ = sum(row["checked, differ"] for row in stored["cells"])
    return {
        "what": "calculations of ADR T15, decision 13.6 and part A.3 to A.4; the map is diagnostic",
        "seeds": "no random stream is drawn here; those of the map are in map.json",
        "exposure floor": {str(float(q)): exposure_floor(q) for q in (Q_REF, Fraction(1, 200))},
        "lower bounds under C5": {"note": BOUNDS_NOTE, "rows": bounds},
        "loss-free probability of the smallest candidates": {
            "22x30": round(0.995 ** 660, 4), "17x40": round(0.995 ** 680, 4)},
        "candidates by planning-relevant starts": {
            str(s): list(candidates(s)) for s in range(1, STARTS_OF_E + 1)},
        "A.3, null C2 at 30 x 10": a3, "A.4": {"note": A4_NOTE, "rows": a4},
        "above 0.0375 on the map, by null": {
            name: [design for (null, design), row in cells.items()
                   if null == name and not row["at most 0.0375"]] for name in PRIMARY_NULLS},
        "very conservative on the map, by null": {
            name: [design for (null, design), row in cells.items()
                   if null == name and row["very conservative"]] for name in PRIMARY_NULLS},
        "decisions at 999 against 9,999": {
            "compared": compared, "differ": differ, "share": round(differ / compared, 5),
            "cells with a difference": [f"{row['null']} {row['design']}: {row['checked, differ']}"
                                        for row in stored["cells"] if row["checked, differ"]]},
    }


MAP_FILE, TIMES_FILE = "map.json", "map_times.json"


def regeneration(folders: Sequence[pathlib.Path]) -> Json:
    """The committed map against its independent regenerations, byte for byte, and the processor
    time of every run."""
    runs = []
    for folder in folders:
        with open(folder / TIMES_FILE, encoding="utf-8") as f:
            times = json.load(f)
        runs.append({"sha256": hashlib.sha256((folder / MAP_FILE).read_bytes()).hexdigest(),
                     **times})
    return {"what": "stage 1 and its regenerations; times measured on this machine, not part of "
                    "the byte-for-byte comparison",
            "seeds": SEED_RULE, "runs": runs,
            "identical bytes": len({run["sha256"] for run in runs}) == 1,
            "processor-hours of all runs": round(
                sum(run["processor seconds"] for run in runs) / 3600, 3)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="the statistical study of phase T15, S7a")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--benchmark", action="store_true", help="stage 0")
    what.add_argument("--map", action="store_true", help="stage 1")
    what.add_argument("--analysis", action="store_true", help="the calculations and the reading")
    what.add_argument("--regeneration", nargs="+", type=pathlib.Path, metavar="DIR",
                      help="compare the map with the maps of these folders")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS)
    parser.add_argument("--outside-the-account", action="store_true",
                        help="stage 0 or 1 again: its time is in no account, and the owner knows")
    given = parser.parse_args(argv)
    if (given.benchmark or given.map) and not given.outside_the_account:
        parser.error("stages 0 and 1 are finished, and what they used is charged: a further run uses "
                     "time that the account of the study does not hold (--outside-the-account)")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")            # for the workers
    if given.benchmark:
        written(given.out / "benchmark.json", benchmark())
    elif given.map:
        begun = time.time()
        written(given.out / MAP_FILE, calibration_map(given.workers))
        written(given.out / TIMES_FILE, {
            "workers": given.workers, "processor seconds": round(processor_seconds(), 1),
            "elapsed seconds": round(time.time() - begun, 1), "machine": machine()})
    elif given.analysis:
        with open(given.out / MAP_FILE, encoding="utf-8") as f:
            written(given.out / "analysis.json", analysis(json.load(f)))
    else:
        written(given.out / "regeneration.json",
                regeneration([given.out, *given.regeneration]))


if __name__ == "__main__":
    main(sys.argv[1:])
