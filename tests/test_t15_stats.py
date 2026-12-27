"""T15 S7a: the statistical procedure, its calibration map and the power machinery
(`tests.t15_stats`; ADR T15, decisions 13 and 14.3).

The independent sides: the fixtures of 13.5 by hand; every resample of a small design in fractions,
grouped by what it draws; resamples recomputed unit by unit; the binomial distribution in integers.
All data is synthetic. The labels of the random streams used here begin with "test" or name a stage
that is not registered, so no registered seed is used outside the committed map.

`MAAOS_T15_FULL=1` regenerates the whole map (about a quarter of an hour of processor time)."""
from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import math
import multiprocessing
import os
import pathlib
import pwd
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from fractions import Fraction
from typing import Any, Callable, Dict, List, Sequence, Tuple
from unittest import mock

import numpy as np

from tests import t15_integrity as I
from tests import t15_stats as T

F = Fraction
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
PRIMARY = T.ENDPOINTS["4"]
#: Endpoints that no item registers, for the two rules that only a fixed-level test has.
LOWER_FIXED = T.Endpoint("test lower", F(0), T.LOWER)
TWO_FIXED = T.Endpoint("test two-sided", F(0), T.TWO)
GAIN, LOSS = F(1, 100), F(-99, 100)
B = T.B_REGISTERED


def rng(*label: str) -> np.random.Generator:
    return T.generator("test", *label)


def losses(*where: Tuple[int, int]) -> T.Sample:
    """30 starts of 10 units with gains 0.01, and `k` losses of -0.99 in start s for each (s, k)."""
    rows = [[GAIN] * 10 for _ in range(30)]
    for s, k in where:
        rows[s][:k] = [LOSS] * k
    return T.sample_of(rows)


def run(sample: T.Sample, endpoint: T.Endpoint = PRIMARY, count: int = B,
        label: str = "run") -> T.Outcome:
    return T.analyse(sample, endpoint, rng(label), count)


def infinite_share(outcome: T.Outcome) -> Tuple[float, float]:
    assert outcome.reference is not None
    below, above = outcome.reference.infinite()
    count = len(outcome.reference.ordered)
    return below / count, above / count


def by_fractions(sample: T.Sample, drawn: Sequence[Sequence[int]]) -> Tuple[Fraction, Fraction]:
    """D and V of the values drawn from each start, by the definitions, in fractions."""
    estimate = variance = F(0)
    starts = len(sample.units)
    for values in drawn:
        n = len(values)
        mean = F(sum(values), n)
        estimate += mean / starts
        variance += sum((v - mean) ** 2 for v in values) / (n - 1) / n / starts ** 2
    return estimate / sample.scale, variance / sample.scale ** 2


def reference_t(estimate: Fraction, variance: Fraction, centre: Fraction) -> float:
    shift = estimate - centre
    if variance == 0:
        return math.copysign(math.inf, shift) if shift else 0.0
    return math.copysign(math.sqrt(shift * shift / variance), shift) if shift else 0.0


# ── 13.5: the fixtures ──────────────────────────────────────────────────────────────────────
class Fixtures(unittest.TestCase):
    """Criterion 1: each fixture gives its hand-computed output."""

    def near(self, share: float, expected: float) -> None:
        """Within five standard errors of a share of B resamples."""
        self.assertLess(abs(share - expected), 5 * math.sqrt(expected * (1 - expected) / B))

    def test_no_loss_has_zero_variance_and_does_not_pass(self) -> None:
        got = run(losses())
        self.assertEqual((got.not_evaluable, got.rejects), (T.NO_VARIANCE, False))

    def test_one_loss_is_not_evaluable(self) -> None:
        got = run(losses((0, 1)))
        # one start with deviations 0.1 (nine) and -0.9: var = 0.9/9; V = 0.1/10/900
        self.assertEqual(got.estimate, F(1, 100) - F(1, 300))
        self.assertAlmostEqual(got.root, math.sqrt(0.1 / 10 / 900), places=15)
        self.assertAlmostEqual(got.t, 2.0, places=12)
        self.near(infinite_share(got)[1], 0.9 ** 10)
        self.assertAlmostEqual(0.9 ** 10, 0.34868, places=5)
        self.assertEqual(got.quantiles[1], math.inf)
        self.assertEqual((got.not_evaluable, got.rejects), (T.INFINITE, False))
        self.assertEqual(got.interval()[0], -math.inf)

    def test_two_losses_in_one_start(self) -> None:
        got = run(losses((3, 2)))
        self.assertAlmostEqual(got.root, math.sqrt(1.6 / 9 / 10 / 900), places=15)
        self.near(infinite_share(got)[1], 0.8 ** 10)
        self.assertAlmostEqual(0.8 ** 10, 0.10737, places=5)
        self.assertEqual((got.quantiles[1], got.not_evaluable), (math.inf, T.INFINITE))

    def test_two_losses_in_two_starts(self) -> None:
        got = run(losses((0, 1), (29, 1)))
        self.assertEqual(got.estimate, F(1, 300))
        self.assertAlmostEqual(got.root, math.sqrt(2 * 0.1 / 10 / 900), places=15)
        self.near(infinite_share(got)[1], 0.9 ** 20)
        self.assertAlmostEqual(0.9 ** 20, 0.12158, places=5)
        self.assertEqual((got.quantiles[1], got.not_evaluable), (math.inf, T.INFINITE))

    def test_three_losses_reject_nothing(self) -> None:
        for name, where in (("apart", ((0, 1), (1, 1), (2, 1))), ("together", ((5, 3),)),
                            ("two and one", ((5, 2), (9, 1)))):
            with self.subTest(name):
                got = run(losses(*where))
                self.assertEqual((got.estimate, got.t, got.rejects), (0, 0.0, False))
                self.assertGreater(got.p, F(1, 4))

    def test_a_constant_vector_of_floats_has_exactly_zero_variance(self) -> None:
        """The regression case of A.3: in floating point the variance of ten equal values 0.01 is
        not zero, and the sample counted as evaluable with a huge statistic."""
        sample = T.sample_of([[0.01] * 10 for _ in range(30)])
        floats = np.full(10, 0.01)
        self.assertGreater(float(np.mean((floats - floats.sum() / 10) ** 2)), 0.0)
        self.assertTrue(T.zero_variance(sample))
        self.assertEqual(run(sample).not_evaluable, T.NO_VARIANCE)
        digits = T.Digits(sample)
        self.assertEqual(T.Statistic.of(sample, digits).spread, 0.0)
        self.assertTrue((T.resampled(digits, rng("floats"), 99) == 0).all())

    def test_a_loss_free_sample_of_the_stress_null_is_a_clear_gain(self) -> None:
        """A.4: 300 values of 0.009 and 0.011 have t = 0.01·√300/0.001, about 170, and reject."""
        draw = rng("stress")
        got = run(T.sample_of([(0.01 + 0.001 * draw.choice([-1, 1], 10)).tolist()
                               for _ in range(30)]))
        self.assertTrue(150 < got.t < 200)
        self.assertEqual((got.not_evaluable, got.rejects), (None, True))

    def test_a_residue_far_below_the_unit_of_the_data_is_no_variance(self) -> None:
        """0.1 + 0.2 and 0.3 differ as floats and are one difference at 10^-9."""
        self.assertNotEqual(0.1 + 0.2, 0.3)
        self.assertEqual(run(T.sample_of([[0.1 + 0.2, 0.3] * 5] * 5)).not_evaluable, T.NO_VARIANCE)

    def test_mass_at_minus_infinity(self) -> None:
        """Two starts of ten units, all 1 but one unit of 2. A resample without that unit is
        constant and below the estimate: probability 0.9^10. The upper-tail decision stands, the
        interval has no upper end, and a lower-tail endpoint is not evaluable on this sample."""
        sample = T.sample_of([[1] * 9 + [2], [1] * 10])
        got = run(sample)
        self.near(infinite_share(got)[0], 0.9 ** 10)
        self.assertEqual(got.quantiles[0], -math.inf)
        self.assertEqual((got.not_evaluable, got.tails), (None, (T.UPPER,)))
        low, high = got.interval()
        self.assertGreater(low, 0)
        self.assertEqual(high, math.inf)
        lower = run(sample, LOWER_FIXED)
        self.assertEqual((lower.not_evaluable, lower.rejects), (T.INFINITE, False))
        self.assertEqual(run(sample, TWO_FIXED).not_evaluable, T.INFINITE)

    def test_a_constant_sample_of_magnitude_one(self) -> None:
        """Ten scaled values of 10^9, whose squares add up to 10^19 and leave 64 bits."""
        self.assertGreater(10 * T.SCALE ** 2, T.INT64)
        for value in (1, -1):
            sample = T.sample_of([[value] * 10 for _ in range(30)])
            with np.errstate(all="raise"):
                self.assertEqual(run(sample).not_evaluable, T.NO_VARIANCE)
                digits = T.Digits(sample)
            self.assertEqual(T.Statistic.of(sample, digits).estimate, value)
            self.assertTrue((T.resampled(digits, rng("ones"), 99) == 0).all())

    def test_plus_and_minus_one_in_equal_numbers(self) -> None:
        """var_s = 10/9, so V = 30·(10/9)/10/900 = 1/270; D = 0; no rejection on either side."""
        sample = T.sample_of([[1, -1] * 5 for _ in range(30)])
        for endpoint in (PRIMARY, LOWER_FIXED, TWO_FIXED):
            with np.errstate(all="raise"):
                got = run(sample, endpoint)
            self.assertEqual((got.estimate, got.t, got.not_evaluable), (0, 0.0, None))
            self.assertAlmostEqual(got.root ** 2, 1 / 270, places=15)
            self.assertFalse(got.rejects)
            low, high = got.interval()
            self.assertLess(low, 0)
            self.assertGreater(high, 0)


class Ranks(unittest.TestCase):
    """Criterion 13: the ranks at both sizes, with ties, infinite values and the lower tail."""
    SIZES = ((999, 25, 975), (9_999, 250, 9_750))

    def statistic(self, t: int) -> T.Statistic:
        """A statistic whose t against 0 is the integer t."""
        return T.Statistic(t, 1, 1, 1.0)

    def test_the_pinned_ranks(self) -> None:
        for count, low, high in self.SIZES:
            self.assertEqual(T.ranks(count), (low, high))
            values = np.arange(1.0, count + 1)
            self.assertEqual(T.Reference.of(values[::-1]).quantiles(), (low, high))

    def test_too_few_resamples_have_no_quantile(self) -> None:
        self.assertEqual(T.ranks(39), (1, 39))
        self.assertRaises(ValueError, T.ranks, 38)

    def test_infinite_values_keep_their_place(self) -> None:
        for count, low, high in self.SIZES:
            for infinite in (low - 1, low):           # the rank of q_hi has `low` values from it up
                top = np.arange(1.0, count + 1)
                top[count - infinite:] = math.inf
                q = T.Reference.of(top).quantiles()
                self.assertEqual(q[1], math.inf if infinite == low else count - low + 1)
                bottom = np.arange(1.0, count + 1)
                bottom[:infinite] = -math.inf
                q = T.Reference.of(bottom).quantiles()
                self.assertEqual(q[0], -math.inf if infinite == low else low)

    def test_the_decision_at_the_ranks_and_at_ties(self) -> None:
        """At q_hi there is a tie and no rejection, above it a rejection; the mirror at q_lo."""
        for count, low, high in self.SIZES:
            values = np.arange(1.0, count + 1)
            tied = values.copy()
            tied[high - 4:high + 3] = high            # seven equal values around the rank
            for name, reference in (("apart", values), ("tied", tied)):
                with self.subTest(count=count, values=name):
                    ref = T.Reference.of(reference)
                    self.assertEqual(ref.quantiles()[1], high)
                    self.assertFalse(T.decide(self.statistic(high), ref, PRIMARY).rejects)
                    self.assertTrue(T.decide(self.statistic(high + 4), ref, PRIMARY).rejects)
            self.assertTrue(T.decide(self.statistic(high + 1), T.Reference.of(values),
                                     PRIMARY).rejects)
            ref = T.Reference.of(values)
            self.assertFalse(T.decide(self.statistic(low), ref, LOWER_FIXED).rejects)
            self.assertTrue(T.decide(self.statistic(low - 1), ref, LOWER_FIXED).rejects)
            self.assertEqual(T.decide(self.statistic(low - 1), ref, LOWER_FIXED).p,
                             F(low, count + 1))

    def test_infinite_values_count_in_the_p_values(self) -> None:
        ref = T.Reference.of([-math.inf] * 3 + [0.0] * 90 + [math.inf] * 6)
        self.assertEqual((ref.p_upper(5.0), ref.p_lower(-5.0)), (F(7, 100), F(4, 100)))
        self.assertEqual((ref.p_upper(0.0), ref.p_lower(0.0)), (F(97, 100), F(94, 100)))

    def test_an_undefined_value_is_refused(self) -> None:
        self.assertRaises(ValueError, T.Reference.of, [0.0, math.nan])


# ── the kernel against the definitions ──────────────────────────────────────────────────────
def small_samples(count: int, label: str) -> List[T.Sample]:
    """Samples of 2 starts of 4 units: continuous, on a grid with many ties, and two-valued."""
    draw, out = rng("small", label), []
    for i in range(count):
        shift = float(draw.choice([0.0, 0.2, 0.8]))
        x = (draw.normal(shift, 0.3, 8), draw.integers(-2, 4, 8) / 8 + shift,
             draw.choice([0.0, 0.25], 8))[i % 3]
        out.append(T.sample_of([list(map(float, x[:4])), list(map(float, x[4:]))]))
    return out


class Kernel(unittest.TestCase):
    """Criteria 2 and 12: t* is what the definitions give, and no intermediate overflows."""

    def test_random_resamples_against_the_definitions(self) -> None:
        draw = rng("kernel")
        samples = [T.sample_of([draw.normal(0, 0.3, n) for n in (4, 10, 7)]),
                   T.sample_of([draw.choice([0, 0.1, -0.9], n, p=[.6, .3, .1]) for n in (5, 5, 3)]),
                   T.sample_of([10 * draw.integers(-64, 65, 10) for _ in range(6)]),
                   T.sample_of([[1, -1, 1, -1], [2, 2, 2, 2], [0, 0, 0, 1]])]
        for i, sample in enumerate(samples):
            digits, rows = T.Digits(sample), 200
            index = [draw.integers(0, n, (rows, n)) for n in sample.units]
            centre, spread = by_fractions(sample, [sample.of_start(s) for s in
                                                   range(len(sample.units))])
            stat = T.Statistic.of(sample, digits)
            self.assertEqual(stat.estimate, centre)
            self.assertAlmostEqual(stat.root ** 2 / float(spread), 1, places=13)
            for r, got in enumerate(T.t_star(digits, index)):
                drawn = [[sample.of_start(s)[j] for j in index[s][r]] for s in range(len(index))]
                want = reference_t(*by_fractions(sample, drawn), centre)
                with self.subTest(sample=i, row=r):
                    if math.isinf(want) or want == 0:
                        self.assertEqual(got, want)
                        constant = all(max(d) == min(d) for d in drawn)
                        self.assertEqual(math.isinf(got), constant and want != 0)
                    else:
                        self.assertAlmostEqual(got / want, 1, places=12)

    def test_a_small_spread_far_from_the_first_value(self) -> None:
        """The first value is the loss; a resample of the others varies in the ninth decimal only,
        where squares of centred values rounded to doubles would lose the variance."""
        sample = T.Sample(np.array([-990_000_000, 10_000_000, 10_000_001, 10_000_002]), (4,))
        got = T.t_star(T.Digits(sample), [np.array([[1, 1, 2, 2], [1, 1, 1, 1]])])
        drawn = [[10_000_000, 10_000_000, 10_000_001, 10_000_001]]
        centre = by_fractions(sample, [sample.of_start(0)])[0]
        self.assertAlmostEqual(got[0] / reference_t(*by_fractions(sample, drawn), centre), 1,
                               places=12)
        self.assertEqual(got[1], math.inf)

    def test_the_order_of_the_draws_does_not_matter(self) -> None:
        """Equal resamples have equal t*, to the last bit: a tie is a tie."""
        sample = T.sample_of([rng("order").normal(0, 0.3, 12)])
        row = rng("rows").integers(0, 12, 12)
        rows = np.array([rng("permute", str(i)).permutation(row) for i in range(50)])
        self.assertEqual(len(set(T.t_star(T.Digits(sample), [rows]))), 1)

    def test_slices_do_not_change_the_result(self) -> None:
        sample = small_samples(1, "slices")[0]
        index = [rng("slices").integers(0, 4, (257, 4)) for _ in range(2)]
        whole = T.t_star(T.Digits(sample), index)
        with mock.patch.object(T, "ROWS", 10):
            np.testing.assert_array_equal(T.t_star(T.Digits(sample), index), whole)

    def test_overflow_is_refused_before_it_happens(self) -> None:
        """Each bound is asserted on its own, in the order in which the intermediates are formed."""
        far = 2 ** 60
        for what, values, units in (
                ("a centred value", [2 ** 62, -2 ** 62], (2,)),
                ("a sum of products of digits", [10 ** 9, -10 ** 9] * 2_000, (4_000,)),
                ("a sum of centred values", [2 ** 52 + 2 ** 27, 0], (2,)),
                ("the difference of two estimates", [2 ** 44] + [0] * 47, (7, 8, 9, 11, 13)),
                ("an estimate", [far, far, far, far + 1, far, far, far, far], (2,) * 4)):
            with self.subTest(what):
                with self.assertRaisesRegex(OverflowError, "^" + what):
                    T.Digits(T.Sample(np.array(values, np.int64), units))
        self.assertRaises(OverflowError, T.sample_of, [[10.0 ** 10, 0]])

    def test_the_largest_differences_of_every_endpoint_fit(self) -> None:
        """Returns up to 2 in magnitude at 30 x 40 with 48 mixed starts; times up to 640."""
        for size, design in ((2, (40,) * 30), (2, (40,) * 30 + (10,) * 8 + (5,) * 10),
                             (640, (4,) * 48), (640, (40,) * 30)):
            values = np.array([(-1) ** i * size * T.SCALE for i in range(sum(design))], np.int64)
            with np.errstate(all="raise"):
                digits = T.Digits(T.Sample(values, design))
                self.assertTrue(np.isfinite(T.resampled(digits, rng("large"), 50)).all())

    def test_the_sums_are_exact_integers(self) -> None:
        """With the largest digits a sample of 40 units can have, against Python integers."""
        draw = rng("digits")
        values = draw.integers(-2 * 10 ** 9, 2 * 10 ** 9 + 1, 40)
        sample = T.Sample(values, (40,))
        digits, index = T.Digits(sample), draw.integers(0, 40, (50, 40))
        total, square, constant = digits.start(0, index)
        for r in range(50):
            c = [int(values[j]) - int(values[0]) for j in index[r]]
            exact = 40 * sum(v * v for v in c) - sum(c) ** 2
            self.assertEqual(int(total[r]), sum(c))
            self.assertLess(abs(square[r] - exact), 4 * math.ulp(float(exact)))
        self.assertFalse(constant.any())


class ExactMode(unittest.TestCase):
    """Criterion 2: every resample of a small design."""

    def grouped(self, sample: T.Sample) -> Dict[float, Fraction]:
        """The distribution of t* from the multisets of each start with their probabilities."""
        starts = []
        for s in range(2):
            values, ways = sample.of_start(s), []
            for some in itertools.combinations_with_replacement(range(4), 4):
                orders = math.factorial(4)
                for k in Counter(some).values():
                    orders //= math.factorial(k)
                ways.append(([values[i] for i in some], F(orders, 4 ** 4)))
            self.assertEqual(sum(p for _, p in ways), 1)
            starts.append(ways)
        centre = by_fractions(sample, [sample.of_start(0), sample.of_start(1)])[0]
        out: Dict[float, Fraction] = {}
        for (a, p), (b, q) in itertools.product(*starts):
            t = reference_t(*by_fractions(sample, [a, b]), centre)
            out[t] = out.get(t, F(0)) + p * q
        return out

    def test_the_enumeration_is_the_exact_distribution(self) -> None:
        for sample in small_samples(3, "distribution"):
            got = T.enumerated(T.Digits(sample))
            self.assertEqual(len(got), 4 ** 8)
            want = self.grouped(sample)
            for t in (-math.inf, math.inf):
                self.assertEqual(F(int((got == t).sum()), len(got)), want.get(t, F(0)))
            for t in (-3.0, -1.01, -0.5, 0.013, 0.7, 1.9, 4.0):
                self.assertEqual(F(int((got <= t).sum()), len(got)),
                                 sum((p for v, p in want.items() if v <= t), F(0)))

    def test_the_random_procedure_gives_the_same_decision(self) -> None:
        """On 60 samples. One whose exact p is within four standard errors of 0.025 has no decision
        that 9,999 resamples settle; there are few and they are counted."""
        close, seen = 0, Counter()
        for i, sample in enumerate(small_samples(60, "agree")):
            exact = T.analyse_exactly(sample, PRIMARY)
            random = run(sample, label=f"agree {i}")
            if exact.p is not None and abs(float(exact.p) - 0.025) < 4 * math.sqrt(
                    0.025 * 0.975 / B):
                close += 1
                continue
            self.assertEqual((exact.not_evaluable, exact.tails), (random.not_evaluable,
                                                                  random.tails), i)
            seen[exact.not_evaluable or exact.tails] += 1
        self.assertLessEqual(close, 6)
        self.assertGreaterEqual(seen[(T.UPPER,)], 5)
        self.assertGreaterEqual(seen[()], 5)
        self.assertGreaterEqual(seen[T.INFINITE], 5)

    @staticmethod
    def counted(rows: Sequence[Sequence[int]], shift: int) -> Tuple[int, int, int]:
        """How many resamples have t* >= t, t* <= t and t* = t, for starts of one size and a t whose
        numerator is `shift`: in integers, by the definitions."""
        tables = []
        for row in rows:
            n = len(row)
            tables.append(Counter((sum(d) - sum(row), n * sum(v * v for v in d) - sum(d) ** 2)
                                  for d in itertools.product(row, repeat=n)))
        own = sum(len(row) * sum(v * v for v in row) - sum(row) ** 2 for row in rows)
        up = down = tied = 0
        for (one, k), (two, m) in itertools.product(*(t.items() for t in tables)):
            by, spread = one[0] + two[0], one[1] + two[1]
            left, right = by * abs(by) * own, shift * abs(shift) * spread
            if spread == 0:                            # t* is infinite, or 0
                left, right = by, 0 if by else shift
            up += k * m * (left >= right)
            down += k * m * (left <= right)
            tied += k * m * (left == right)
        return up, down, tied

    def test_a_tie_with_another_variance_is_a_tie(self) -> None:
        """The two samples of the review: t* = t for resamples whose variance is another one, and
        the two doubles differ in the last bit. The first is not rejected in the exact arithmetic
        and was before the values were compared in integers."""
        for rows, tied, up in (([[-5, 85, 65, -5], [75, 85, 35, 65]], 48, 1_651),
                               ([[35, 105, 95, 5], [-5, 95, 95, 55]], 192, 1_824)):
            shift = sum(map(sum, rows))
            self.assertEqual(self.counted(rows, shift)[::2], (up, tied))
            for sign, endpoint in ((1, PRIMARY), (-1, LOWER_FIXED)):
                got = T.analyse_exactly(T.sample_of([[sign * x for x in r] for r in rows]),
                                        endpoint)
                self.assertEqual((got.p, got.tails), (F(up + 1, 4 ** 8 + 1), ()))

    def test_every_tie_is_a_tie(self) -> None:
        """Samples of two starts of three units with a null value that puts t on a value of t*:
        both one-sided p-values are the counts made in integers."""
        source, seen, broken = rng("ties"), 0, 0
        while seen < 150:
            rows = [[int(v) * 5 for v in source.integers(-9, 10, 3)] for _ in range(2)]
            sample = T.Sample(np.array(rows, np.int64).ravel(), (3, 3))
            if T.zero_variance(sample):
                continue
            digits = T.Digits(sample)
            statistic = T.Statistic.of(sample, digits)
            every = T.every_resample(digits)
            shifts, spreads = digits.exactly(every)
            own = int(digits.exactly([np.arange(3)[None, :]] * 2)[1][0])
            for r in source.integers(0, 3 ** 6, 12):
                by, spread = int(shifts[r]), int(spreads[r])
                if not by or not spread:
                    continue
                root = math.isqrt(own * spread)
                if root * root != own * spread or by * root % spread:
                    continue                           # t would not be a multiple of the unit
                shift = by * root // spread
                null = F(statistic.numerator - shift, statistic.denominator)
                got = T.reference_for(digits, statistic, null, every)
                t = statistic.t(null)
                up, down, tied = self.counted(rows, shift)
                self.assertGreater(tied, 0)
                self.assertEqual((got.p_upper(t), got.p_lower(t)),
                                 (F(up + 1, 3 ** 6 + 1), F(down + 1, 3 ** 6 + 1)))
                broken += int((T.enumerated(digits) == t).sum()) != tied
                seen += 1
        self.assertGreater(broken, 0)                  # the doubles alone lose some of them

    def test_values_close_to_t_and_not_equal_keep_their_side(self) -> None:
        """A t within the tolerance of values of t* and on none of them: nothing is made a tie."""
        rows = [[0, 10 ** 9, 3 * 10 ** 9], [10 ** 9, 2 * 10 ** 9, 5 * 10 ** 9]]
        sample = T.Sample(np.array(rows, np.int64).ravel(), (3, 3))
        digits = T.Digits(sample)
        statistic, every = T.Statistic.of(sample, digits), T.every_resample(digits)
        shifts, spreads = digits.exactly(every)
        own, seen = int(digits.exactly([np.arange(3)[None, :]] * 2)[1][0]), 0
        for r in range(3 ** 6):
            by, spread = int(shifts[r]), int(spreads[r])
            below = math.isqrt(by * by * own // spread) if spread and by > 0 else 0
            if below < 2 * 10 ** 9 or below ** 2 * spread == by * by * own:
                continue
            for shift in (below, below + 1):           # the whole numbers around that value of t*
                null = F(statistic.numerator - shift, statistic.denominator)
                got, t = T.reference_for(digits, statistic, null, every), statistic.t(null)
                up, down, tied = self.counted(rows, shift)
                self.assertGreater(int((abs(got.ordered / t - 1) < T.NEAR).sum()), 0)
                self.assertEqual((got.p_upper(t), got.p_lower(t)),
                                 (F(up + 1, 3 ** 6 + 1), F(down + 1, 3 ** 6 + 1)))
                seen += tied == 0
        self.assertGreater(seen, 20)

    def test_the_infinite_share_of_a_two_valued_sample(self) -> None:
        """One unit of four differs in each start: V* = 0 when each start draws only the three equal
        units, (3/4)^8, or only the other one in a start, with D* - D of the matching sign."""
        sample = T.sample_of([[0, 0, 0, -1], [0, 0, 0, -1]])
        got = T.enumerated(T.Digits(sample))
        a, b = F(3, 4) ** 4, F(1, 4) ** 4              # a start constant at 0, at -1
        self.assertEqual(F(int((got == math.inf).sum()), len(got)), a * a)
        self.assertEqual(F(int((got == -math.inf).sum()), len(got)), 2 * a * b + b * b)
        share = infinite_share(run(sample))[1]
        self.assertLess(abs(share - float(a * a)), 5 * math.sqrt(float(a * a * (1 - a * a)) / B))

    def test_a_large_design_is_not_enumerated(self) -> None:
        self.assertRaises(ValueError, T.enumerated, T.Digits(losses((0, 1))))


# ── the decision ────────────────────────────────────────────────────────────────────────────
class Decision(unittest.TestCase):

    def generated(self) -> List[T.Outcome]:
        """Outcomes at B = 999 on samples with and without ties, with infinite values, at three null
        values and in every direction."""
        ends = [PRIMARY, LOWER_FIXED, TWO_FIXED, T.ENDPOINTS["5"], T.ENDPOINTS["8"]]
        out = []
        for i in range(120):
            draw = rng("generated", str(i))
            level = float(draw.choice([-0.15, 0.0, 0.15]))
            x = draw.normal(level, 0.3, (5, 8)) if i % 2 else draw.integers(-1, 2, (5, 8)) + level
            endpoint = ends[i % 5]
            if endpoint.discordant and np.count_nonzero(x) < 10:
                continue
            out.append(T.analyse(T.sample_of(x.tolist()), endpoint, draw, 999))
        return [o for o in out if o.reference is not None]

    def test_p_value_and_quantile_are_one_event(self) -> None:
        """Criterion 3: p <= 0.025 exactly when t > q_hi, and p_low <= 0.025 when t < q_lo."""
        outcomes, sides = self.generated(), Counter()
        self.assertGreater(len(outcomes), 100)
        for o in outcomes:
            low, high = o.quantiles
            self.assertEqual(o.reference.p_upper(o.t) <= T.TAIL, o.t > high)
            self.assertEqual(o.reference.p_lower(o.t) <= T.TAIL, o.t < low)
            if o.not_evaluable is None:
                want = {T.UPPER: o.t > high, T.LOWER: o.t < low}
                self.assertEqual(o.tails, tuple(s for s in o.endpoint.tails if want[s]))
                sides.update(o.tails)
        self.assertGreater(min(sides[T.UPPER], sides[T.LOWER]), 5)

    def test_the_test_rejects_when_the_interval_leaves_the_null(self) -> None:
        for o in self.generated():
            low, high = o.interval()
            null = float(o.endpoint.null)
            self.assertEqual(low > null, o.t > o.quantiles[1])
            self.assertEqual(high < null, o.t < o.quantiles[0])
            self.assertAlmostEqual(low, float(o.estimate) - o.root * o.quantiles[1], places=12)

    def test_the_two_sided_p(self) -> None:
        for o in self.generated():
            if o.endpoint.direction == T.TWO:
                p = min(o.reference.p_upper(o.t), o.reference.p_lower(o.t))
                self.assertEqual(o.p, min(F(1), 2 * p))

    def test_the_null_value_moves_the_statistic_only(self) -> None:
        """H0: Δ <= δ0 uses t = (D - δ0)/√V with the same t*."""
        sample = T.sample_of(rng("null value").normal(0, 0.2, (6, 10)).tolist())
        zero = run(sample)
        moved = run(sample, T.ENDPOINTS["5"])
        np.testing.assert_array_equal(zero.reference.ordered, moved.reference.ordered)
        self.assertAlmostEqual(moved.t, float(zero.estimate + F(1, 20)) / zero.root, places=12)
        self.assertRaises(ValueError, T.Statistic.of(sample, T.Digits(sample)).t, F(1, 7))

    def test_the_endpoints_are_those_of_the_table(self) -> None:
        rows = {e.item: (e.null, e.direction, e.holm) for e in T.ENDPOINTS.values()}
        self.assertEqual(rows, {
            "4": (0, "upper", False), "5": (F(-1, 20), "upper", True), "6": (0, "upper", False),
            "7": (F(-1, 10), "upper", True), "8": (0, "lower", True), "9": (0, "upper", True),
            "11a": (0, "two-sided", True), "11b": (0, "two-sided", True),
            "12": (0, "upper", True)})


class Evaluability(unittest.TestCase):
    """Criterion 4: the rules of 13.3."""

    def test_a_start_with_fewer_than_two_pairs(self) -> None:
        """The endpoint is not evaluable; the start is neither left out nor given another weight."""
        clear = [[1.0, 1.1, 0.9, 1.2]] * 6
        self.assertTrue(run(T.sample_of(clear)).rejects)
        for short in ([], [1.0]):
            got = run(T.sample_of(clear + [short]))
            self.assertEqual((got.not_evaluable, got.rejects, got.estimate),
                             (T.TOO_FEW_PAIRS, False, None))

    def test_starts_weigh_the_same_whatever_their_units(self) -> None:
        got = run(T.sample_of([[0, 2], [10] * 9 + [12]]))
        self.assertEqual(got.estimate, (F(1) + F(102, 10)) / 2)

    def test_an_infinite_quantile_in_the_direction_of_the_test(self) -> None:
        up = run(losses((0, 1)))                      # q_hi = +∞, q_lo finite
        self.assertEqual(up.not_evaluable, T.INFINITE)
        self.assertGreater(up.quantiles[0], -math.inf)
        self.assertIsNone(run(losses((0, 1)), LOWER_FIXED).not_evaluable)
        self.assertEqual(run(losses((0, 1)), TWO_FIXED).not_evaluable, T.INFINITE)

    def test_a_member_of_the_family_needs_variance_and_its_minimum_only(self) -> None:
        """An infinite quantile leaves a p-value, in which the infinite values are counted."""
        got = run(losses((0, 1)), T.ENDPOINTS["9"])
        self.assertEqual((got.not_evaluable, got.infinite), (None, (T.UPPER,)))
        self.assertGreater(got.p, F(1, 4))
        self.assertEqual(run(losses(), T.ENDPOINTS["9"]).not_evaluable, T.NO_VARIANCE)

    def test_ten_discordant_units(self) -> None:
        for item in ("7", "8"):
            for count, reason in ((9, T.FEW_DISCORDANT), (10, None)):
                flat = [1] * (count - 1) + [-1] + [0] * (60 - count)
                sample = T.sample_of([flat[s::6] for s in range(6)])
                self.assertEqual(run(sample, T.ENDPOINTS[item]).not_evaluable, reason)

    def test_five_percent_incomplete_units(self) -> None:
        sample = T.sample_of(rng("live").normal(0.5, 0.3, (19, 5)).tolist())      # 95 complete
        for item in ("11a", "11b"):
            for incomplete, reason in ((5, None), (6, T.MANY_INCOMPLETE)):
                got = T.analyse(sample, T.ENDPOINTS[item], rng("live"), 999, incomplete=incomplete)
                self.assertEqual(got.not_evaluable, reason)

    def test_other_data_has_another_stream(self) -> None:
        """An evaluation of validation or development data draws nothing from the registered stream
        of the final analysis. The states are compared and nothing is drawn."""
        states = [str(T.analysis_stream("4", data).bit_generator.state)
                  for data in ("final", "validation", "development", "synthetic")]
        self.assertEqual(len(set(states)), 4)
        self.assertEqual(states[0], str(T.analysis_stream("4").bit_generator.state))
        self.assertEqual(states[0], str(T.generator(
            "analysis", "item=4", "use=resample-9999").bit_generator.state))

    def test_item_4_needs_a_selected_design(self) -> None:
        """The registered stream of the final analysis is not drawn from: a test stream stands in
        for it."""
        sample = T.sample_of(rng("item 4").normal(0.5, 0.3, (17, 40)).tolist())
        chosen = T.select_design(17, lambda n: True, lambda n: True)
        with mock.patch.object(T, "analysis_stream", lambda item, data: rng("final", item)):
            got = T.analyse_item("4", sample, chosen)
            self.assertEqual((got.rejects, len(got.reference.ordered)), (True, B))
            self.assertTrue(T.analyse_item("12", sample, chosen).rejects)
        self.assertEqual(set(inspect.signature(T.analyse_item).parameters),
                         {"item", "sample", "selection", "incomplete", "data"})
        none = T.select_design(17, lambda n: False, lambda n: True)
        other = T.select_design(18, lambda n: True, lambda n: True)
        forged = T.Selection(17, 30, True, (), "")     # an excluded design declared selected
        short = T.sample_of(rng("item 4").normal(0.5, 0.3, (17, 30)).tolist())
        for selection, data in ((none, sample), (other, sample), (forged, short)):
            got = T.analyse_item("4", data, selection)
            self.assertEqual((got.not_evaluable, got.rejects), (T.NO_DESIGN, False))


class Family(unittest.TestCase):
    """Criterion 6: Holm over seven members, and the Bonferroni intervals."""

    def outcomes(self, p: Dict[str, Fraction], without: Sequence[str] = ()) -> Dict[str, Any]:
        """Outcomes whose p, in the endpoint's own direction, are given; the others have p = 1/2."""
        return {item: T.Outcome(T.ENDPOINTS[item], T.NO_VARIANCE) if item in without else
                T.Outcome(T.ENDPOINTS[item], None, p=p.get(item, F(1, 2))) for item in T.FAMILY}

    def test_seven_members(self) -> None:
        self.assertEqual(T.FAMILY, ("5", "7", "8", "9", "11a", "11b", "12"))
        six = self.outcomes({})
        del six["12"]
        self.assertRaises(ValueError, T.holm, six)
        self.assertRaises(ValueError, T.holm, {**self.outcomes({}), "4": None})

    def test_what_a_member_enters_with(self) -> None:
        rows = {r.item: r.p for r in T.holm(self.outcomes({"5": F(1, 100), "8": F(3, 4),
                                                          "11a": F(1, 50)}, without=("9",)))}
        self.assertEqual((rows["5"], rows["8"], rows["11a"], rows["9"]),
                         (F(1, 50), 1, F(1, 50), 1))

    def test_the_steps(self) -> None:
        """0.05/7, 0.05/6, ... in order, stopping at the first that is larger."""
        p = {"5": F(1, 1000), "7": F(1, 280), "8": F(1, 239), "9": F(1, 1000)}
        rows = T.holm(self.outcomes(p))
        self.assertEqual([r.threshold for r in rows], [F(1, 20) / k for k in range(7, 0, -1)])
        self.assertEqual([(r.item, r.rejected) for r in rows[:4]],
                         [("5", True), ("9", True), ("7", True), ("8", True)])
        stopped = T.holm(self.outcomes({**p, "7": F(1, 100), "8": F(101, 10_000)}))
        self.assertEqual([(r.item, r.p, r.rejected) for r in stopped[2:4]],
                         [("7", F(1, 50), False), ("8", F(101, 5000), False)])

    def test_nothing_is_rejected_after_a_stop(self) -> None:
        """The last p is below 0.05 and the first above 0.05/7."""
        rows = T.holm(self.outcomes({item: F(1, 50) for item in T.FAMILY}))
        self.assertFalse(any(r.rejected for r in rows))

    def test_a_member_that_is_not_evaluable_does_not_shrink_the_family(self) -> None:
        p = {"5": F(1, 270)}                          # 2p is above 0.05/7 and below 0.05/6
        for without in ((), ("11a", "11b")):
            rows = T.holm(self.outcomes(p, without))
            self.assertEqual((len(rows), rows[0].item, rows[0].rejected), (7, "5", False))

    def test_equal_p_values_are_taken_in_item_order(self) -> None:
        rows = T.holm(self.outcomes({"12": F(1, 1000), "7": F(1, 1000)}))
        self.assertEqual([r.item for r in rows[:2]], ["7", "12"])

    def test_both_intervals_with_their_names(self) -> None:
        sample = T.sample_of(rng("intervals").normal(0.1, 0.3, (6, 10)).tolist())
        got = T.intervals(run(sample, T.ENDPOINTS["12"]))
        self.assertEqual(list(got), [T.UNADJUSTED_LABEL, T.BONFERRONI_LABEL])
        self.assertIn("Bonferroni", T.BONFERRONI_LABEL)
        (a, b), (c, d) = got.values()
        self.assertTrue(c < a < b < d)
        self.assertEqual(T.BONFERRONI_TAIL, F(1, 280))
        self.assertEqual(T.ranks(B, T.BONFERRONI_TAIL), (35, 9_965))
        self.assertEqual(list(T.intervals(run(sample))), [T.UNADJUSTED_LABEL])


class Sensitivity(unittest.TestCase):
    """Criteria 5 and 16: the analyses that stand beside the primary and enter no gate."""

    def test_the_start_as_the_unit(self) -> None:
        """The start means are one sample: D is their mean, V their variance over S. Changing the
        spread within the starts with the means kept changes nothing."""
        wide = T.sample_of([[m - 1, m + 1, m] for m in (0.1, 0.2, 0.4, 0.5)])
        tight = T.sample_of([[m, m, m] for m in (0.1, 0.2, 0.4, 0.5)])
        means = T.start_means(wide)
        self.assertEqual(means.units, (4,))
        got = [T.analyse(T.start_means(s), PRIMARY, rng("starts"), 999) for s in (wide, tight)]
        self.assertEqual(got[0].estimate, F(3, 10))
        self.assertAlmostEqual(got[0].root ** 2, 0.1 / 3 / 4, places=12)       # Σ(m - 0.3)² = 0.1
        self.assertEqual((got[0].t, got[0].p), (got[1].t, got[1].p))
        self.assertNotAlmostEqual(run(wide).root, got[0].root)

    def test_start_means_of_unequal_starts(self) -> None:
        means = T.start_means(T.sample_of([[1, 2], [1, 1, 4]]))
        self.assertEqual([F(int(v), means.scale) for v in means.values], [F(3, 2), 2])

    def test_sign_flip_against_every_assignment(self) -> None:
        draw = rng("signs")
        for m in (1, 5, 8):
            x = np.zeros(12)
            x[:m] = draw.normal(0.2, 0.4, m)
            sample = T.sample_of([x[:4].tolist(), x[4:].tolist()])
            weighted = [F(v, 4) for v in sample.of_start(0)] + [F(v, 8) for v in sample.of_start(1)]
            nonzero = [v for v in weighted if v]
            sums = [sum(s * abs(v) for s, v in zip(signs, nonzero))
                    for signs in itertools.product((1, -1), repeat=m)]
            got = T.sign_flip(sample, draw)
            self.assertEqual(got["p"], F(sum(s >= sum(nonzero) for s in sums), 2 ** m))
            self.assertEqual((got["nonzero"], got["exact"]), (m, True))

    def test_the_smallest_sign_flip_p(self) -> None:
        """2^-m: six nonzero differences are necessary at 0.025, five cannot reach it."""
        for m, reached in ((5, False), (6, True)):
            got = T.sign_flip(T.sample_of([[0.3] * m + [0.0] * 4]), rng("six"))
            self.assertEqual(got["p"], F(1, 2 ** m))
            self.assertEqual(got["p"] <= T.TAIL, reached)

    def test_random_signs_agree_with_every_assignment(self) -> None:
        sample = T.sample_of([rng("many").normal(0.15, 0.3, 14).tolist()])
        exact = T.sign_flip(sample, rng("many"))
        with mock.patch.object(T, "SIGNS_ENUMERATED", 0):
            random = T.sign_flip(sample, rng("many signs"))
        self.assertEqual((exact["exact"], random["exact"]), (True, False))
        self.assertLess(abs(float(random["p"] - exact["p"])), 0.02)

    def test_the_allowance_is_labelled_and_brings_the_lower_end_to_zero(self) -> None:
        sample = T.sample_of([[0.5] * 9 + [-0.06], [0.5] * 9 + [-0.05]] * 5)
        got = T.allowance(sample, 0.3)
        self.assertIn("sensitivity analysis", got["what"])
        self.assertIn("not a joint confidence statement", got["what"])
        self.assertEqual(got["units below -0.05"], 5)
        self.assertAlmostEqual(0.3 - got["upper bound of the share"] * got["loss size"], 0)
        self.assertIsNone(T.allowance(sample, -0.1)["loss size"])
        whole = T.sensitivity(sample, run(sample), rng("whole"), 999)
        self.assertIn("sensitivity", whole["what"])
        self.assertEqual(whole["allowance"]["what"], T.ALLOWANCE_LABEL)
        self.assertEqual(whole["start as the unit"].estimate, run(sample).estimate)


class Binomial(unittest.TestCase):

    def test_the_upper_bound(self) -> None:
        for n in (20, 2_000):
            self.assertAlmostEqual(T.upper_bound(0, n), 1 - 0.05 ** (1 / n), places=10)
        self.assertEqual(T.upper_bound(5, 5), 1.0)
        p = T.upper_bound(3, 50)
        self.assertAlmostEqual(sum(math.comb(50, i) * p ** i * (1 - p) ** (50 - i)
                                   for i in range(4)), 0.05, places=10)

    def test_the_largest_count_is_that_of_the_bound(self) -> None:
        """In integers against the bound found by bisection; 38 of 1,000 at 0.05 is the ADR's."""
        self.assertEqual(T.largest_count(1_000, F(1, 20)), 38)
        for n in (T.MAP.replications, T.STANDARD.replications):
            for limit in (T.TOLERANCE, T.VERY_CONSERVATIVE):
                k = T.largest_count(n, limit)
                self.assertLessEqual(T.upper_bound(k, n), limit)
                self.assertGreater(T.upper_bound(k + 1, n), limit)
        self.assertEqual(T.largest_count(10, T.TOLERANCE), -1)


# ── 13.6: designs ───────────────────────────────────────────────────────────────────────────
class Designs(unittest.TestCase):
    """Criteria 10 and 11."""

    def test_the_exposure_floor(self) -> None:
        self.assertEqual((T.exposure_floor(F(1, 100)), T.exposure_floor(F(1, 200))), (368, 736))
        self.assertEqual(T.FLOOR, math.ceil(math.log(0.025) / math.log(0.99)))

    def test_the_candidates_of_every_number_of_starts(self) -> None:
        table = {**{s: () for s in range(1, 17)}, **{s: (40,) for s in range(17, 22)},
                 **{s: (30, 40) for s in range(22, 31)}}
        self.assertEqual({s: T.candidates(s) for s in range(1, 31)}, table)
        self.assertRaises(ValueError, T.candidates, 31)

    def test_the_bounds_under_c5(self) -> None:
        """The calculation of `loss_free_bound` gives at least the bound of the ADR at every design
        the ADR excludes, so more than the tolerance, and at most P(no loss)."""
        for units, (first, last, given) in T.EXCLUDED.items():
            for starts in range(first, last + 1):
                got = T.loss_free_bound(starts, units)
                self.assertGreaterEqual(got, given)
                self.assertGreater(got, T.TOLERANCE)
                self.assertLessEqual(got, 0.995 ** (starts * units))

    def test_the_analysis_excludes_what_the_table_excludes(self) -> None:
        """Among the designs at the floor or above, the bound is over 0.0375 at the excluded ones
        and at no candidate."""
        for units in T.UNITS:
            for starts in range(1, 31):
                if starts * units >= T.FLOOR and (T.excluded(starts, units)
                                                  or starts * units <= 720):
                    self.assertEqual(T.loss_free_bound(starts, units) > T.TOLERANCE,
                                     T.excluded(starts, units), (starts, units))

    def test_the_bound_is_below_a_direct_simulation(self) -> None:
        """At 10 x 40 the bound and the share of rejections in 200 samples of C5 (B = 999)."""
        stage = T.Stage("test bound", 200, 999)
        row = T.run_cells(stage, [T.Cell("4", "C5", (40,) * 10)])[0]
        got, rate = T.loss_free_bound(10, 40), row["rate"][T.UPPER]
        self.assertGreater(got, 0.13)
        self.assertLess(got, rate + 4 * math.sqrt(rate * (1 - rate) / 200))

    def test_an_excluded_design_is_refused_whatever_its_result(self) -> None:
        """No result of it is read: the callables fail when asked about one."""
        def passes(units: int) -> bool:
            if units not in T.candidates(starts):
                raise AssertionError(f"asked about {starts} x {units}")
            return True

        for starts in range(0, 31):
            got = T.select_design(starts, passes, passes)
            self.assertEqual(got.confirmatory, starts >= 17)
            self.assertFalse(T.excluded(starts, got.units) and got.confirmatory)
        for starts, units in ((30, 15), (30, 20), (21, 30), (16, 40), (30, 10), (17, 30)):
            self.assertRaises(T.ExcludedDesign, T.standard_cells, starts, units)
            self.assertRaises(T.ExcludedDesign, T.meets_standard, [], starts, units)

    def test_the_order_of_selection(self) -> None:
        asked: List[Tuple[str, int]] = []

        def says(name: str, yes: Sequence[int]) -> Any:
            return lambda n: asked.append((name, n)) or n in yes

        first = T.select_design(25, says("c", (30, 40)), says("p", (30, 40)))
        self.assertEqual((first.units, first.confirmatory, asked), (30, True, [("c", 30),
                                                                              ("p", 30)]))
        asked.clear()
        second = T.select_design(25, says("c", (30, 40)), says("p", (40,)))
        self.assertEqual((second.units, second.tried), (40, (30, 40)))
        self.assertEqual(asked, [("c", 30), ("p", 30), ("c", 40), ("p", 40)])

    def test_the_fallback(self) -> None:
        for starts, calibrated in ((25, False), (12, True)):
            got = T.select_design(starts, lambda n: calibrated, lambda n: False)
            self.assertEqual((got.units, got.confirmatory, got.note), (10, False, T.FALLBACK))
        for text in ("exploratory", "bounded-mean", "10 units"):
            self.assertIn(text, T.FALLBACK)

    def rows(self, stage: T.Stage, starts: int, units: int, rejections: int) -> List[Dict]:
        return [T.cell_row(stage, cell, Counter({"replications": stage.replications, "checked": 50,
                                                 "rejections upper": rejections}))
                for cell in (T.Cell("4", null, (units,) * starts) for null in T.PRIMARY_NULLS)]

    def test_the_standard_is_judged_on_the_nine_cells_of_stage_2(self) -> None:
        most = T.largest_count(10_000, T.TOLERANCE)
        good = self.rows(T.STANDARD, 22, 30, most)
        self.assertTrue(T.meets_standard(good, 22, 30))
        one = good[:-1] + [self.rows(T.STANDARD, 22, 30, most + 1)[-1]]
        self.assertFalse(T.meets_standard(one, 22, 30))
        for wrong in (good[:-1], good + good[:1], self.rows(T.STANDARD, 23, 30, 0),
                      self.rows(T.MAP, 22, 30, 0)):
            self.assertRaises(ValueError, T.meets_standard, wrong, 22, 30)


# ── the nulls ───────────────────────────────────────────────────────────────────────────────
class Nulls(unittest.TestCase):
    """Criteria 14 and 16: the distributions as written, each at its null value."""

    def test_the_mean_of_every_null(self) -> None:
        for starts in T.STARTS + (6, 9, 17, 29):
            for null in T.PRIMARY_NULLS:
                laws = T.laws_of("4", null, starts)
                self.assertEqual(len(laws), starts)
                self.assertEqual(sum(law.mean() for law in laws) / starts, 0, (null, starts))
        for item, nulls in T.SECONDARY_NULLS.items():
            for null in nulls:
                laws = T.laws_of(item, null, 7)
                self.assertEqual(sum(law.mean() for law in laws) / 7, T.ENDPOINTS[item].null)

    def test_the_two_valued_and_three_valued_nulls(self) -> None:
        """Value to probability, as in the table of 13.5."""
        table = {
            "C2": {"1/100": "99/100", "-99/100": "1/100"},
            "C3": {"9/1000": "495/1000", "11/1000": "495/1000", "-99/100": "1/100"},
            "C4": {"0": "9/10", "1/10": "9/100", "-9/10": "1/100"},
            "C5": {"0": "9/10", "9/190": "95/1000", "-9/10": "5/1000"},
            "C6": {"0": "9/10", "9/40": "8/100", "-9/10": "2/100"},
            "C9": {"0": "95/100", "1/5": "25/1000", "-1/5": "25/1000"},
            "P05": {"0": "9/10", "1": "1/20", "-1": "1/20"},
            "P25": {"0": "1/2", "1": "1/4", "-1": "1/4"},
            "M10": {"0": "8/10", "1": "1/20", "-1": "3/20"},
        }
        for name, want in table.items():
            law = T.NULLS[name].laws(3)[2]
            self.assertEqual({v: F(w, law.total) for v, w in law.atoms},
                             {F(v): F(p) for v, p in want.items()}, name)

    def test_c1_and_the_null_of_the_time(self) -> None:
        law = T.NULLS["C1"].laws(1)[0]
        self.assertEqual((law.atoms, law.normal), (((0, 7),), (3, 0, F(1, 4))))
        law = T.NULLS["TIME"].laws(1)[0]
        chance: Dict[Fraction, Fraction] = {}
        for v, w in law.atoms:
            chance[v] = chance.get(v, F(0)) + F(w, law.total)
        self.assertEqual(chance, {F(10 * i): F(4, 650) + (F(6, 10) if i == 0 else 0)
                                  for i in range(-32, 33)})

    def test_c7_and_c8_at_odd_and_even_numbers_of_starts(self) -> None:
        for starts, some in ((5, 2), (7, 2), (8, 2), (15, 4), (30, 8)):
            laws = T.NULLS["C7"].laws(starts)
            self.assertEqual([law.atoms for law in laws],
                             [((F(1, 20), 9), (F(-9, 20), 1))] * some
                             + [((0, 1),)] * (starts - some))
        for starts, half, last in ((5, 2, 1), (7, 3, 1), (15, 7, 1), (10, 5, 0), (30, 15, 0)):
            laws = T.NULLS["C8"].laws(starts)
            self.assertEqual([law.normal for law in laws],
                             [(1, F(1, 20), F(1, 4))] * half + [(1, F(-1, 20), F(1, 4))] * half
                             + [(1, 0, F(1, 4))] * last)

    def test_the_shift_of_a_return_endpoint_moves_every_unit(self) -> None:
        """Item 5 has its null value at -0.05: the zeros move too."""
        self.assertEqual(T.laws_of("5", "C4", 1)[0].atoms,
                         ((F(-1, 20), 90), (F(1, 20), 9), (F(-19, 20), 1)))
        law = T.laws_of("5", "C1", 1)[0]
        self.assertEqual((law.atoms, law.normal), (((F(-1, 20), 7),), (3, F(-1, 20), F(1, 4))))
        self.assertEqual(T.laws_of("12", "C1", 2), T.NULLS["C1"].laws(2))

    def test_draws_follow_the_distribution(self) -> None:
        """Frequencies of 200,000 units within five standard errors, mean and spread of the normal
        part, and every start from its own distribution."""
        size = 200_000
        for name in ("C1", "C3", "C5", "C9", "M10"):
            law = T.NULLS[name].laws(1)[0]
            x = law.draw(rng("draws", name), size)
            for v, w in law.atoms:
                p = w / law.total
                self.assertLess(abs((x == round(v * T.SCALE)).mean() - p),
                                5 * math.sqrt(p * (1 - p) / size), (name, v))
        x = T.NULLS["C1"].laws(1)[0].draw(rng("draws", "normal"), size)
        part = x[x != 0] / T.SCALE
        self.assertLess(abs(part.mean()), 5 * 0.25 / math.sqrt(len(part)))
        self.assertLess(abs(part.std() - 0.25), 5 * 0.25 / math.sqrt(2 * len(part)))
        sample = T.draw_sample(T.NULLS["C8"].laws(5), (20_000,) * 5, rng("draws", "C8"))
        means = [np.mean(sample.of_start(s)) / T.SCALE for s in range(5)]
        np.testing.assert_allclose(means, [0.05, 0.05, -0.05, -0.05, 0], atol=0.01)
        sample = T.draw_sample(T.NULLS["C7"].laws(5), (50,) * 5, rng("draws", "C7"))
        self.assertEqual([any(sample.of_start(s)) for s in range(5)], [True] * 2 + [False] * 3)

    def test_each_secondary_endpoint_has_its_nulls_and_its_direction(self) -> None:
        self.assertEqual(T.SECONDARY_NULLS, {
            "5": ("C1", "C4"), "6": ("C1", "C4"), "7": ("M10",), "8": ("P05", "P25"),
            "9": ("P05", "P25"), "11a": ("C1", "C4"), "11b": ("TIME",), "12": ("C1", "C4")})
        self.assertEqual(set(T.SECONDARY_NULLS) | {"4"}, set(T.ENDPOINTS))


# ── the calibration ─────────────────────────────────────────────────────────────────────────
class Calibration(unittest.TestCase):
    """Criterion 11, and the counting rules of a calibration."""
    TINY = T.Stage("test", 12, 39, 3)

    def test_the_registered_stages(self) -> None:
        self.assertEqual((T.MAP.replications, T.MAP.resamples, T.MAP.checked), (2_000, 999, 50))
        self.assertEqual((T.STANDARD.replications, T.STANDARD.resamples), (10_000, 9_999))
        self.assertEqual((len(T.MAP_DESIGNS), len(T.map_cells())), (27, 243))
        self.assertEqual({s * n >= 100 for s, n in T.MAP_DESIGNS}, {True})
        self.assertRaises(ValueError, T.Stage, "map", 100, 999, 50)
        self.assertRaises(ValueError, T.Stage, "map again", 2_000, 999, 50)
        self.assertFalse(self.TINY.registered)

    def test_no_function_of_the_calibration_takes_a_seed(self) -> None:
        for function in (T.run_block, T.run_cells, T.calibration_map, T.map_cells, T.standard_cells,
                         T.secondary_cells, T.main):
            names = set(inspect.signature(function).parameters)
            self.assertLessEqual(names, {"job", "stage", "cells", "workers", "starts", "units",
                                         "designs", "argv", "do"})
        self.assertEqual({f for f in T.Stage.__dataclass_fields__},
                         {"name", "replications", "resamples", "checked"})

    def labels(self, cells: Sequence[T.Cell]) -> List[Tuple[str, ...]]:
        seen: List[Tuple[str, ...]] = []
        real = T.generator

        def record(*label: str) -> np.random.Generator:
            seen.append(label)
            return real(*label)

        with mock.patch.object(T, "generator", record):
            T.run_cells(T.Stage("test", 101, 39), cells)
        return seen

    def test_every_stream_has_its_own_label(self) -> None:
        cells = [T.Cell("4", "C4", (4,) * 3), T.Cell("4", "C5", (4,) * 3),
                 T.Cell("4", "C5", (3,) * 4), T.Cell("9", "P25", (4,) * 3)]
        seen = self.labels(cells)
        self.assertEqual(len(seen), len(cells) * 2 * 3)
        self.assertEqual(len(set(seen)), len(seen))
        self.assertEqual(self.labels(cells), seen)
        self.assertIn(("calibration", "stage=test", "item=4", "null=C5", "design=4x3", "block=1",
                       "use=resample-39"), seen)

    def test_the_seed_is_the_digest_of_the_label(self) -> None:
        text = b"t15|calibration|stage=map|item=4|null=C1|design=5x20|block=0|use=data"
        seed = int.from_bytes(hashlib.sha256(text).digest()[:16], "big")
        want = np.random.Generator(np.random.PCG64(seed)).integers(0, 2 ** 62, 5)
        got = T.generator(*text.decode().split("|")[1:]).integers(0, 2 ** 62, 5)
        np.testing.assert_array_equal(got, want)

    def test_the_result_does_not_depend_on_the_workers_or_on_the_other_cells(self) -> None:
        cells = [T.Cell("4", "C8", (4,) * 5), T.Cell("4", "C4", (5,) * 4),
                 T.Cell("8", "P25", (6,) * 4)]
        alone = [T.run_cells(self.TINY, [cell])[0] for cell in cells]
        self.assertEqual(T.run_cells(self.TINY, cells, workers=2), alone)
        self.assertEqual(T.run_cells(self.TINY, cells[::-1])[::-1], alone)

    def test_a_sample_that_is_not_evaluable_is_a_failure_to_reject(self) -> None:
        """Under C2 at 5 x 4 most samples have no loss: they stay in the denominator."""
        row = T.run_cells(T.Stage("test", 100, 99), [T.Cell("4", "C2", (4,) * 5)])[0]
        self.assertEqual((row["replications"], row["rejections"]), (100, {T.UPPER: 0}))
        self.assertGreater(row["not evaluable"][T.NO_VARIANCE], 60)
        self.assertEqual(row["without a loss"], row["not evaluable"][T.NO_VARIANCE])
        self.assertEqual(row["rate"], {T.UPPER: 0.0})

    def test_a_loss_is_recognised_where_the_null_is_moved(self) -> None:
        """C4 at item 5 has its loss at -0.95: P(no loss in 40 units) = 0.669."""
        for item in ("4", "5"):
            row = T.run_cells(T.Stage("test", 200, 39), [T.Cell(item, "C4", (8,) * 5)])[0]
            self.assertLess(abs(row["without a loss"] / 200 - 0.99 ** 40), 0.17)

    def test_a_row_is_judged_from_its_counts(self) -> None:
        cell = T.Cell("11a", "C1", (4,) * 6)
        for upper, lower, meets, low in ((60, 60, True, False), (61, 0, False, False),
                                         (0, 61, False, False), (16, 16, True, True),
                                         (17, 0, True, False)):
            row = T.cell_row(T.MAP, cell, Counter({
                "replications": 2_000, "checked": 50, "rejections upper": upper,
                "rejections lower": lower}))
            self.assertEqual((row["at most 0.0375"], row["very conservative"]), (meets, low))
        self.assertAlmostEqual(row["upper bound"][T.LOWER], 1 - 0.05 ** (1 / 2_000), places=6)

    def test_stage_2_on_small_sizes(self) -> None:
        """The cells of a candidate and of the secondary endpoints, run on a stage that is not
        registered, each in the direction of its own test."""
        stage = T.Stage("test two", 4, 199)
        cells = T.standard_cells(22, 30)
        self.assertEqual([c.null for c in cells], list(T.PRIMARY_NULLS))
        self.assertEqual({c.design for c in cells}, {(30,) * 22})
        rows = T.run_cells(stage, [T.Cell("4", c.null, (6,) * 5) for c in cells])
        self.assertEqual([r["replications"] for r in rows], [4] * 9)
        self.assertRaises(ValueError, T.meets_standard, rows, 22, 30)
        designs = {item: (12, 12, 10) for item in T.SECONDARY_NULLS}
        cells = T.secondary_cells(designs)
        self.assertEqual(len(cells), 14)
        for row in T.run_cells(stage, cells):
            self.assertEqual(tuple(row["rejections"]), T.ENDPOINTS[row["item"]].tails)
            self.assertEqual(row["design"], "2x12+1x10")
        self.assertRaises(ValueError, T.secondary_cells, {"5": (4, 4)})

    def test_the_infinite_quantiles_of_a_secondary_endpoint(self) -> None:
        """Each endpoint on a sample with an infinite quantile on one side only: it is counted for
        the endpoints that test on that side, and nothing is rejected on that side. A two-sided
        member of the family can still reject on the other."""
        up, down = losses((0, 1)), T.sample_of([[-GAIN] * 10 for _ in range(29)]
                                               + [[-LOSS] + [-GAIN] * 9])
        for item in ("8", "9", "11a", "11b", "12"):
            for sample, side in ((up, T.UPPER), (down, T.LOWER)):
                got = run(sample, T.ENDPOINTS[item])
                self.assertEqual(got.infinite, (side,) if side in got.endpoint.tails else (), item)
                self.assertNotIn(side, got.tails)
        both = run(T.sample_of([[1] * 9 + [2], [1] * 10]), T.ENDPOINTS["11a"])
        self.assertEqual((both.not_evaluable, both.infinite, both.tails),
                         (None, (T.LOWER,), (T.UPPER,)))
        cell = T.Cell("8", "P25", (2,) * 12)
        row = T.run_cells(T.Stage("test", 100, 39), [cell])[0]
        self.assertGreater(row["infinite in its direction"], 0)
        self.assertEqual(row["infinite in its direction, rejected"], 0)

    def test_the_standard_of_the_secondary_endpoints(self) -> None:
        """All nulls of an endpoint, both sides of a two-sided one, at stage 2 and its design."""
        most, designs = T.largest_count(10_000, T.TOLERANCE), {i: (9, 9) for i in T.SECONDARY_NULLS}

        def rows(over: Tuple[str, str, str], stage: T.Stage = T.STANDARD) -> List[Dict[str, Any]]:
            return [T.cell_row(stage, c, Counter({"replications": stage.replications, "checked": 50,
                    **{f"rejections {side}": most + ((c.item, c.null, side) == over)
                       for side in (T.UPPER, T.LOWER)}})) for c in T.secondary_cells(designs)]

        self.assertEqual(T.uncalibrated(rows(("", "", "")), designs), {})
        for over in (("8", "P25", T.LOWER), ("11a", "C4", T.UPPER), ("11b", "TIME", T.LOWER),
                     ("6", "C1", T.UPPER)):
            self.assertEqual(T.uncalibrated(rows(over), designs), {
                over[0]: f"the calibration does not meet the standard ({over[1]} {over[2]}: "
                         f"{most + 1} of 10000)"})
        for wrong in (rows(("", "", ""))[1:], rows(("", "", ""), T.MAP)):
            self.assertRaises(T.Malformed, T.uncalibrated, wrong, designs)

    def test_each_secondary_endpoint_rejects_in_its_own_direction(self) -> None:
        """Its null moved to one side or the other: item 8 rejects below 0, the one-sided items
        above their null value, items 11a and 11b on both sides."""
        for item, nulls in T.SECONDARY_NULLS.items():
            endpoint = T.ENDPOINTS[item]
            size = F(200) if item == "11b" else F(1)
            for side, by in ((T.UPPER, size), (T.LOWER, -size)):
                laws = [law.shifted(by) for law in T.laws_of(item, nulls[0], 5)]
                sample = T.draw_sample(laws, (20,) * 5, rng("direction", item, side))
                got = run(sample, endpoint)
                self.assertEqual(got.tails, (side,) if side in endpoint.tails else (), item)

    def test_the_minimum_of_a_binary_endpoint_enters_its_calibration(self) -> None:
        row = T.run_cells(T.Stage("test", 50, 39), [T.Cell("8", "P05", (10,) * 5)])[0]
        self.assertGreater(row["not evaluable"][T.FEW_DISCORDANT], 25)


# ── 13.7: power ─────────────────────────────────────────────────────────────────────────────
def given(rows: Sequence[Sequence[Any]], floors: Any = None, largest: Any = 2) -> T.Validation:
    return T.Validation.of(rows, floors or [F(1, 2)] * len(rows), largest)


GOOD = given([[0.1, 0.2, 0, 0.1, 0.15], [0, 0, 0, 0, 0], [0.05, 0, 0.1, 0.02, 0.1],
              [0.3, -0.1, 0.2, 0, 0.1]])
TARGET, TWO_UNITS = F(1, 20), F(2)


def mean(found: T.Population) -> Fraction:
    assert found.laws is not None
    return sum((law.mean() for law in found.laws), F(0)) / len(found.laws)


class Constructions(unittest.TestCase):
    """Criteria 8 and 15: one test for each edge rule of 13.7."""
    starts = GOOD.differences

    def zeros(self, found: T.Population) -> List[List[int]]:
        return [[i for i, v in enumerate(d) if not v] for d in found.values]

    def test_a_scales_the_nonzero_values(self) -> None:
        found = T.rule_population(self.starts, TARGET, TWO_UNITS)
        m = T.mean_of(self.starts)
        self.assertEqual((found.kind, mean(found)), (T.SCALED, TARGET))
        self.assertEqual(found.values[0][1], self.starts[0][1] * TARGET / m)
        self.assertEqual(self.zeros(found), [[2], [0, 1, 2, 3, 4], [1], [3]])

    def test_a_is_used_from_an_estimate_of_0_005(self) -> None:
        for m, kind in ((F(1, 200), T.SCALED), (F(499, 100_000), T.SHIFTED)):
            found = T.rule_population([(m,) * 5, (m,) * 5], TARGET, TWO_UNITS)
            self.assertEqual((found.kind, mean(found)), (kind, TARGET))

    def test_a_nonpositive_mean_is_shifted(self) -> None:
        rows = [(F(-1, 10), F(0), F(0), F(-1, 5), F(1, 10)), (F(1, 20),) + (F(0),) * 4]
        found = T.rule_population(rows, TARGET, TWO_UNITS)
        self.assertEqual((found.kind, mean(found)), (T.SHIFTED, TARGET))
        self.assertEqual(self.zeros(found), [[1, 2], [1, 2, 3, 4]])
        by = found.values[0][0] - rows[0][0]
        moved = {v - u for d, e in zip(found.values, rows) for v, u in zip(d, e) if u}
        self.assertEqual(moved, {by})

    def test_scaling_out_of_range_is_shifted(self) -> None:
        rows = [(F(1), F(-9, 10), F(0), F(0), F(0)), (F(0),) * 5]                 # m = 0.01
        found = T.rule_population(rows, TARGET, F(2))
        self.assertEqual((found.kind, mean(found)), (T.SHIFTED, TARGET))
        self.assertEqual(T.rule_population(rows, TARGET, F(5)).kind, T.SCALED)

    def test_out_of_range_both_ways_is_infeasible_and_has_power_0(self) -> None:
        rows = [[1, -0.9, 0, 0, 0], [0] * 5]
        self.assertEqual(T.rule_population(given(rows).differences, TARGET, F(1)),
                         T.Population(T.INFEASIBLE))
        only = given([[1, 1, 1, 1, 1], [-1, -1, -1, -1, -1]], largest=1)
        got = T.power_draw(T.PowerJob(T.Plan("test", 10, 4, 2, 0, 39), only, 6, T.RULE, 0, 4, 39))
        self.assertEqual((got["rejections"], got[f"kind {T.INFEASIBLE}"]), (0, 1))

    def test_a_draw_with_only_zeros_has_power_0_everywhere(self) -> None:
        none = given([[0] * 5] * 3)
        for name in T.CONSTRUCTIONS:
            got = T.power_draw(T.PowerJob(T.Plan("test", 10, 4, 2, 0, 39), none, 6, name, 0, 4, 39))
            self.assertEqual((got["rejections"], got[f"kind {T.ALL_ZERO}"]), (0, 1), name)

    def test_sparse_keeps_the_quarter_with_the_largest_means(self) -> None:
        def rows(*means: str) -> List[Tuple[Fraction, ...]]:
            return [(5 * F(m),) + (F(0),) * 4 for m in means]

        five = rows("1/10", "3/10", "0", "2/10", "3/10", "1/100")
        found = T.sparse_population(five, TARGET, F(9))                           # ceil(5/4) = 2
        self.assertEqual([any(d) for d in found.values], [False, True, False, False, True, False])
        self.assertEqual((found.kind, mean(found)), (T.SCALED, TARGET))
        equal = T.sparse_population(rows("1/10", "1/10", "1/10"), TARGET, F(9))
        self.assertEqual([any(d) for d in equal.values], [True, False, False])

    def test_an_empty_sparse_subset(self) -> None:
        self.assertEqual(T.sparse_population([(F(0),) * 5] * 3, TARGET, F(1)).kind, T.ALL_ZERO)

    def test_sparse_with_a_nonpositive_mean_or_out_of_range(self) -> None:
        low = [(F(-1, 10), F(1, 20), F(0), F(0), F(0)), (F(-1, 2),) * 5]
        found = T.sparse_population(low, TARGET, F(1))
        self.assertEqual((found.kind, mean(found)), (T.SHIFTED, TARGET))
        self.assertEqual([any(d) for d in found.values], [True, False])
        one = [(F(1, 10),) + (F(0),) * 4] + [(F(0),) * 5] * 9                     # needs 5/2 there
        self.assertEqual(T.sparse_population(one, TARGET, F(1)).kind, T.INFEASIBLE)

    def rare(self, q: Fraction, sizes: Sequence[Fraction], rows: Any = None) -> T.Population:
        rule = T.rule_population(rows or self.starts, TARGET, TWO_UNITS)
        return T.rare_loss_population(rule, q, sizes, TARGET, TWO_UNITS)

    def test_the_rare_loss_is_a_probability_mixture(self) -> None:
        """-L has probability q exactly, whatever the number of units; the mass at zero is that of
        the start; the rest is shared equally; one factor scales every nonzero value."""
        rule = T.rule_population(self.starts, TARGET, TWO_UNITS)
        for q in T.LOSS_RATES:
            sizes = [F(1, 2), F(1, 2), F(3, 4), F(2)]
            found = self.rare(q, sizes)
            self.assertEqual((found.kind, mean(found)), (T.MIXED, TARGET))
            factors = set()
            for s, (law, size) in enumerate(zip(found.laws, sizes)):
                chance: Dict[Fraction, Fraction] = {}
                for v, w in law.atoms:
                    chance[v] = chance.get(v, F(0)) + F(w, law.total)
                nonzero = [v for v in rule.values[s] if v]
                self.assertEqual(chance.get(F(0), F(0)), F(5 - len(nonzero), 5))
                self.assertEqual(chance.get(-size, F(0)), q if nonzero else 0)
                kept = [v for v, _ in law.atoms if v and v != -size]
                factors |= {b / a for a, b in zip(nonzero, kept)}
                for v in set(kept):
                    times = kept.count(v)
                    self.assertEqual(chance[v], times * (F(len(nonzero), 5) - q) / len(nonzero))
            self.assertEqual(len(factors), 1)
            self.assertGreater(factors.pop(), 1)

    def test_a_nonpositive_floor_takes_no_loss(self) -> None:
        """Neither a loss nor its probability: the start keeps its share of zeros and all the rest
        of the mass on its nonzero values."""
        found = self.rare(F(1, 50), [F(0), F(1, 2), F(-1, 4), F(1, 2)])
        self.assertEqual(mean(found), TARGET)
        for s, loss in ((0, 0), (2, 0), (3, F(1, 50))):
            law, nonzero = found.laws[s], [v for v in self.starts[s] if v]
            weight = {v: F(w, law.total) for v, w in law.atoms}
            self.assertEqual(weight[F(0)], F(5 - len(nonzero), 5))
            self.assertEqual(sum(w for v, w in law.atoms if v > 0), law.total * (
                1 - weight[F(0)] - loss) * F(sum(v > 0 for v in nonzero), len(nonzero)))
            self.assertNotIn(F(1, 4), weight)
            self.assertEqual(weight.get(F(-1, 2), 0), loss)
        report = T.power_study(given([[0.1] * 5, [0.1, 0, 0, 0, 0]], [F(0), F(-1)]), 4,
                               T.Plan("test", 10, 2, 2, 0, 39))
        self.assertEqual(report["starts without a loss at L_floor"], 2)

    def test_a_start_without_a_nonzero_value_takes_no_loss(self) -> None:
        found = self.rare(F(1, 50), [F(1, 2)] * 4)
        self.assertEqual([v for v, _ in found.laws[1].atoms], [0])

    def test_no_positive_factor_is_infeasible_and_not_replaced(self) -> None:
        """The gains sit in a start of few nonzero values, of which the loss takes a tenth of the
        mass; the losses in a start that is all nonzero. The mixture's nonzero mean is negative."""
        rows = [(F(1), F(0), F(0), F(0), F(0)), (F(-1, 6),) * 5]
        rule = T.Population(T.SHIFTED, T._equally(rows), tuple(rows))
        self.assertGreater(T.mean_of(rows), 0)
        found = T.rare_loss_population(rule, F(1, 25), [F(2), F(0)], TARGET, TWO_UNITS)
        self.assertEqual(found, T.Population(T.INFEASIBLE))
        out = T.rare_loss_population(T.Population(T.INFEASIBLE), F(1, 50), [F(1)] * 2, TARGET, F(1))
        self.assertEqual(out.kind, T.INFEASIBLE)

    def test_the_mean_and_the_range_are_checked_after_every_construction(self) -> None:
        law = (T.Law(((F(1, 10), 1), (F(0), 1))),)
        self.assertEqual(T.checked("x", law, F(1, 20), F(1)).laws, law)
        for target, largest in ((F(1, 20) + F(1, 10 ** 12), F(1)), (F(1, 20), F(99, 1000))):
            self.assertEqual(T.checked("x", law, target, largest), T.Population(T.INFEASIBLE))
        calls = []
        real = T.checked
        with mock.patch.object(T, "checked", lambda *a: calls.append(a[0]) or real(*a)):
            for name in T.CONSTRUCTIONS:
                calls.clear()
                T.population(name, self.starts, GOOD)
                self.assertTrue(calls, name)

    def test_a_mixture_out_of_range_is_not_used(self) -> None:
        rows = [(F(19, 10), F(-18, 10), F(1, 10), F(0), F(0)), (F(1, 100),) * 5]
        found = self.rare(F(1, 50), [F(2), F(2)], rows)
        self.assertEqual(found, T.Population(T.INFEASIBLE))

    def test_the_null_check_has_mean_0_and_keeps_the_zeros(self) -> None:
        found = T.population(T.NULL_CHECK, self.starts, GOOD)
        self.assertEqual((found.kind, mean(found)), (T.SHIFTED, 0))
        self.assertEqual(self.zeros(found), [[2], [0, 1, 2, 3, 4], [1], [3]])


TINY = F(1, 10 ** 9)                                  # what a difference is rounded to


class Boundaries(unittest.TestCase):
    """The accepted readings of 13.7 (A.11), at their edges. The runner's code (`tests.t15_stats`)
    and the verifier's (`tests.t15_integrity`) are each compared with numbers worked out by hand,
    and not with each other. The verifier gives the kind of a mixture alone, so its losses are cases
    in which the other reading gives another kind: the range is the largest value of the mixture,
    exactly."""
    LEAST = {"a*": F(1, 200), "sparse": F(0), "null check": None}

    def both(self, name: str, rows: Any, kind: str, values: Any = None, limit: Any = 2,
             floors: Any = None) -> T.Population:
        """The kind under both codes and, of a scale or a shift, all values under both."""
        starts = tuple(tuple(map(F, d)) for d in rows)
        sizes, limit = tuple(map(F, floors or [1] * len(rows))), F(limit)
        found = T.population(name, starts, T.Validation(starts, sizes, limit))
        with self.subTest(name, rows=rows, limit=limit, floors=sizes):
            self.assertEqual((found.kind, I.kind_of(name, starts, sizes, limit)[0]), (kind, kind))
            if values is not None:
                due = tuple(tuple(map(F, d)) for d in values)
                self.assertEqual(found.values, due)
                kept = starts if name != "sparse" else tuple(
                    d if any(e) else (F(0),) * 5 for d, e in zip(starts, due))
                self.assertEqual(I.adjusted(kept, F(0) if name == "null check" else F(1, 20), limit,
                                            self.LEAST[name]), (kind, due))
        return found

    def mixture(self, q: str, size: str, rows: Any, laws: Any, limit: Any, floors: Any = None
                ) -> None:
        """Both codes give a mixture at this range, and the runner's these probabilities."""
        found = self.both(f"rare loss q={q} L={size}", rows, "mixture", None, limit, floors)
        got: List[Dict[Fraction, Fraction]] = []
        for law in found.laws or ():
            got.append({})
            for v, w in law.atoms:
                got[-1][v] = got[-1].get(v, F(0)) + F(w, law.total)
        self.assertEqual(got, [{F(v): F(w) for v, w in law.items()} for law in laws])

    def test_the_limit_of_0_005_is_of_the_rule_alone(self) -> None:
        """The estimate 10^-9 / 5 above 0.005, at it and below it. (a*) is scaled down to 0.005 and
        shifted below; (c) is scaled in all three. By hand: the five values have to sum to 1/4."""
        above, at, below = ([[F(3, 100) + e, "-1/200", 0, 0, 0]] for e in (TINY, F(0), -TINY))
        for name in ("a*", "sparse"):
            self.both(name, above, "scale", [["30000001/100000004", "-1250000/25000001", 0, 0, 0]])
            self.both(name, at, "scale", [["3/10", "-1/20", 0, 0, 0]])
        self.both("a*", below, "shift", [["0.1424999995", "0.1075000005", 0, 0, 0]])
        self.both("sparse", below, "scale", [["29999999/99999996", "-1250000/24999999", 0, 0, 0]])

    def test_a_mean_of_exactly_0(self) -> None:
        """No factor brings it to the target: (a*) and (c) are both shifted. The null check is at
        its target already, and moves nothing."""
        zero = [["1/10", "-1/10", 0, 0, 0]]
        for name in ("a*", "sparse"):
            self.both(name, zero, "shift", [["9/40", "1/40", 0, 0, 0]])
        self.both("null check", zero, "shift", zero)

    def test_a_very_small_positive_retained_mean(self) -> None:
        """The two values sum to 10^-9. (c) is scaled by 25 * 10^7, whatever the start that is not
        kept says; (a*) is shifted. When a scaled value of (c) leaves the range it is shifted too,
        and when that leaves the range as well the draw is infeasible."""
        small, moved = [2 * TINY, -TINY, 0, 0, 0], ["0.1250000015", "0.1249999985", 0, 0, 0]
        self.both("a*", [small], "shift", [moved])
        self.both("sparse", [small], "scale", [["1/2", "-1/4", 0, 0, 0]])
        # the quarter of two starts is one; the mean of what is kept is over both
        self.both("sparse", [["-1/2"] * 5, small], "scale", [[0] * 5, [1, "-1/2", 0, 0, 0]])
        self.both("sparse", [[TINY, 0, 0, 0, 0]], "scale", [["1/4", 0, 0, 0, 0]])
        self.both("sparse", [small], "scale", [["1/2", "-1/4", 0, 0, 0]], limit="1/2")
        self.both("sparse", [small], "shift", [moved], limit=F(1, 2) - TINY)
        self.both("sparse", [small], "shift", [moved], limit="0.1250000015")
        self.both("sparse", [small], "infeasible", limit=F("0.1250000015") - TINY)

    def test_the_range(self) -> None:
        """An estimate of 0.01, scaled by 5 or shifted by 1/5, and the same for every construction:
        in the range, out of it for the scale alone, and for both."""
        rows = [[1, "-9/10", 0, 0, 0], [0] * 5]
        scaled, shifted = [[5, "-9/2", 0, 0, 0], [0] * 5], [["6/5", "-7/10", 0, 0, 0], [0] * 5]
        for name in ("a*", "sparse"):
            self.both(name, rows, "scale", scaled, limit=5)
            self.both(name, rows, "shift", shifted, limit=5 - TINY)
            self.both(name, rows, "shift", shifted, limit="6/5")
            self.both(name, rows, "infeasible", limit=F(6, 5) - TINY)
        for q in ("0.005", "0.01", "0.02"):                  # nothing takes the place of the rule
            for size in ("L_floor", "L_max"):
                self.both(f"rare loss q={q} L={size}", rows, "infeasible", limit=F(6, 5) - TINY)
        self.both("null check", rows, "shift", [["19/20", "-19/20", 0, 0, 0], [0] * 5],
                  limit="19/20")
        self.both("null check", rows, "infeasible", limit=F(19, 20) - TINY)

    def test_a_value_that_the_shift_moves_to_0(self) -> None:
        """The estimate is 0 and the shift 1/16, so two of four nonzero values become 0. In (d) the
        mass at zero is then 3/5 and not 1/5, and what is left of 2/5 falls on 1/8 alone: with a
        loss of 1/10 the value v has (2/5 - q) v = 1/20 + q/10. With the mass at 1/5 it would be
        smaller, and in the range where v is not."""
        rows = [["-1/16", "1/16", "-1/16", "1/16", 0]]
        self.both("a*", rows, "shift", [[0, "1/8", 0, "1/8", 0]])
        for q, v, at_a_fifth in (("0.005", F(101, 790), F(101, 795)),
                                 ("0.01", F(17, 130), F(51, 395)), ("0.02", F(13, 95), F(2, 15))):
            self.mixture(q, "L_floor", rows, [{0: "3/5", "-1/10": q, v: F(2, 5) - F(q)}], v,
                         ["1/10"])
            self.assertLess(at_a_fifth, v - TINY)
            self.both(f"rare loss q={q} L=L_floor", rows, "infeasible", None, v - TINY, ["1/10"])

    def test_a_start_whose_values_the_shift_moves_to_0(self) -> None:
        """The shift is 9/100, and the first start has nothing but zeros after it: it takes no loss.
        The second one has 1/10 five times. With the loss at the range, 5/48, its value is 5/48 as
        well; if the first start took the loss too, it would be more."""
        rows = [["-9/100", 0, 0, 0, 0], ["1/100"] * 5]
        self.both("a*", rows, "shift", [[0] * 5, ["1/10"] * 5])
        self.mixture("0.02", "L_max", rows, [{0: 1}, {"-5/48": "1/50", "5/48": "49/50"}], "5/48")
        self.both("rare loss q=0.02 L=L_max", rows, "infeasible", None, F(5, 48) - TINY)

    def test_the_size_of_a_loss(self) -> None:
        """A start of 1/20 five times, scaled by 1. A positive size is a loss, however small; with a
        size of 0 or below it the start keeps all of its mass; a loss beyond the range is no
        population."""
        rows, name = [["1/20"] * 5], "rare loss q=0.02 L=L_floor"
        self.both("a*", rows, "scale", rows)
        self.mixture("0.02", "L_floor", rows, [{"-1/50": "1/50", "9/175": "49/50"}], "9/175",
                     ["1/50"])
        self.both(name, rows, "infeasible", None, F(9, 175) - TINY, ["1/50"])
        for size in (F(0), -TINY, F(-5)):
            self.mixture("0.02", "L_floor", rows, [{"1/20": 1}], "1/20", [size])
        self.both(name, rows, "infeasible", None, "1/20", [TINY])
        self.mixture("0.02", "L_floor", rows, [{-TINY: "1/50", F(2_500_000_001, 49_000_000_000):
                                                "49/50"}], 1, [TINY])
        self.mixture("0.02", "L_floor", rows, [{"-1/10": "1/50", "13/245": "49/50"}], "1/10",
                     ["1/10"])
        self.both(name, rows, "infeasible", None, "1/10", [F(1, 10) + TINY])
        # a start without a nonzero value takes none, whatever its size
        self.mixture("0.02", "L_floor", [["1/20"] * 5, [0] * 5], [{"1/10": 1}, {0: 1}], "1/10",
                     [0, "1/10"])

    def test_a_mixture_without_a_positive_factor(self) -> None:
        """The first start has one nonzero value, 5, and takes a loss of 1; the second has -9/10
        five times and takes none. What the losses leave has the sum (1/5 - q) 5 - 9/10 over the
        means of the two starts: 0 at q = 1/50, and then no factor gives the target."""
        rows, floors = [[5, 0, 0, 0, 0], ["-9/10"] * 5], [1, 0]
        self.both("a*", rows, "scale", rows, 11, floors)
        self.both("rare loss q=0.02 L=L_floor", rows, "infeasible", None, 1_000, floors)
        self.mixture("0.01", "L_floor", rows, [{0: "4/5", -1: "1/100", 11: "19/100"},
                                               {"-99/50": 1}], 11, floors)
        self.both("rare loss q=0.01 L=L_floor", rows, "infeasible", None, 11 - TINY, floors)
        self.mixture("0.005", "L_floor", rows, [{0: "4/5", -1: "1/200", 7: "39/200"},
                                                {"-63/50": 1}], 7, floors)


class Power(unittest.TestCase):
    """Criterion 8: the machinery on synthetic input, and the rule."""
    PLAN = T.Plan("test", 10, 8, 4, 30, 199)

    def test_the_ranks_of_the_draws(self) -> None:
        powers = [F(i, 400) for i in range(200, 0, -1)]
        self.assertEqual([T.percentile(powers, q) * 400 for q in (F(1, 2), F(1, 10), F(9, 10))],
                         [100, 20, 180])
        self.assertRaises(ValueError, T.percentile, powers[:7], F(1, 2))

    def test_the_rule_at_its_edges(self) -> None:
        """At least 0.80 is 320 rejections of 400, at least 0.50 is 200 of 400."""
        def powers(tenth: int, median: int) -> List[Fraction]:
            return [F(k, 400) for k in [0] * 19 + [tenth] * 80 + [median] * 101]

        self.assertTrue(T.holds(powers(200, 320)))
        self.assertFalse(T.holds(powers(200, 319)))
        self.assertFalse(T.holds(powers(199, 320)))

    def test_the_registered_plan(self) -> None:
        self.assertEqual(T.REGISTERED, T.Plan("registered", 200, 400, 200, 2_000, 999))
        self.assertEqual(T.LOSS_RATES, (F(1, 200), F(1, 100), F(1, 50)))
        self.assertEqual(len(T.CONSTRUCTIONS), 9)
        self.assertRaises(T.ExcludedDesign, T.power_study, GOOD, 40)

    def test_the_agreement_samples(self) -> None:
        self.assertEqual(T.agreement_samples([True] * 200, 400, 2_000), [10] * 200)
        self.assertEqual(T.agreement_samples([True, False, True, True], 400, 8), [3, 0, 3, 2])
        self.assertEqual(T.agreement_samples([False, True], 5, 8), [0, 5])

    def test_a_study(self) -> None:
        got = T.power_study(GOOD, 10, self.PLAN)
        self.assertEqual(set(got["constructions"]), set(T.CONSTRUCTIONS))
        for name, row in got["constructions"].items():
            self.assertLessEqual(row["10th percentile"], row["median"])
            self.assertLessEqual(row["median"], row["90th percentile"])
            self.assertEqual(sum(row["draws"].values()), self.PLAN.draws, name)
        self.assertEqual(got["agreement"]["compared"], 30)
        self.assertEqual(got, T.power_study(GOOD, 10, self.PLAN, workers=2))

    def test_a_clear_gain_has_power_and_a_null_has_little(self) -> None:
        strong = given([[0.05, 0.06, 0.04, 0.05, 0.07]] * 6)
        got = T.power_study(strong, 10, self.PLAN)
        self.assertEqual(got["constructions"][T.RULE]["median"], 1)
        self.assertTrue(got["meets the power rule"])
        self.assertLess(got["constructions"][T.NULL_CHECK]["median"], F(1, 2))

    def test_the_power_is_computed_again_when_the_settings_disagree(self) -> None:
        """More than one percent of the compared decisions: the rule's power at 9,999, on the same
        samples."""
        sizes: List[Tuple[str, int]] = []
        real = T.power_draw

        def record(job: T.PowerJob) -> Any:
            sizes.append((job.name, job.resamples))
            out = real(job)
            if job.checked:
                out["checked, differ"] = differ if job.draw == 0 else 0
            return out

        plan = T.Plan("test", 10, 10, 2, 100, 39)
        for differ, again in ((1, False), (2, True)):
            sizes.clear()
            with mock.patch.object(T, "power_draw", record):
                got = T.power_study(GOOD, 6, plan)
            self.assertEqual(got["agreement"], {"compared": 100, "differ": differ,
                                                "computed again at 9,999": again})
            self.assertEqual(sizes.count((T.RULE, B)), 10 if again else 0)

    def test_the_finer_setting_reads_the_same_samples(self) -> None:
        seen: Dict[int, List[bytes]] = {}
        real = T.analyse
        for count in (39, B):
            def record(sample: T.Sample, *rest: Any) -> T.Outcome:
                seen.setdefault(count, []).append(sample.values.tobytes())
                return real(sample, *rest)

            with mock.patch.object(T, "analyse", record):
                T.power_draw(T.PowerJob(self.PLAN, GOOD, 6, T.RULE, 3, 4, count))
        self.assertEqual(seen[39], seen[B])

    def test_the_outer_draws_resample_within_a_start(self) -> None:
        for i in range(5):
            drawn = T.outer_draw(self.PLAN, GOOD, i)
            for d, e in zip(drawn, GOOD.differences):
                self.assertEqual(len(d), 5)
                self.assertLessEqual(set(d), set(e))
        self.assertNotEqual(T.outer_draw(self.PLAN, GOOD, 0), T.outer_draw(self.PLAN, GOOD, 1))

    def test_validation_input_is_checked_and_rounded(self) -> None:
        self.assertRaises(ValueError, T.Validation.of, [[0.1] * 4], [1], 1)
        got = T.Validation.of([[0.1, 0.0, 1e-12, 0.3, 0.2]], [1], 1)
        self.assertEqual(got.differences[0][:3], (F(1, 10), 0, 0))


# ── the evidence of a protocol (13.6; A.8, 4 to 6) ──────────────────────────────────────────
MOST = T.largest_count(10_000, T.TOLERANCE)


def stage_two(cells: Any, over: Any = (), **fields: int) -> List[Dict[str, Any]]:
    """Made-up rows of stage 2 as a file gives them back: nothing is run. `over` are the cells
    (item, null, side) with one rejection more than the standard allows. A design that is too small
    for its endpoint has no evaluable replication."""
    return T.as_stored([T.cell_row(T.STANDARD, c, Counter({"replications": 10_000, **fields, **(
        {f"rejections {side}": MOST + ((c.item, c.null, side) in over)
         for side in T.ENDPOINTS[c.item].tails} if T.every_time(c) is None else
        {T.every_time(c): 10_000})})) for c in cells])


def validation(starts: int = 25) -> T.Validation:
    """Made-up validation differences; one start has only zeros and one no positive L_floor."""
    return T.Validation.of([[F(i % 4, 10), 0, F(1, 5), F(1, 10), F(-1, 20)] if i else [0] * 5
                            for i in range(starts)],
                           ([F(-1, 9)] + [F(1, 2)] * starts)[:starts], 1)


def study_of(starts: int, units: int, rejections: int = 400, compared: int = 2_000,
             differ: int = 0, given: Any = None) -> Dict[str, Any]:
    """A made-up power study of `given`, else of `validation`, at the registered plan, as a file gives
    it back."""
    given = given or validation(starts)
    made = {name: T.summary(T.REGISTERED.rule_samples if name == T.RULE else 200, [
        {"rejections": 0 if still or kind in (T.ALL_ZERO, T.INFEASIBLE) else
         rejections if name == T.RULE else 100, f"kind {kind}": 1,
         "not evaluable": still * (T.REGISTERED.rule_samples if name == T.RULE else 200)}
        for kind, still in zip(T.kinds_of(given, T.REGISTERED, name),
                               T.still_of(given, T.REGISTERED, name))]) for name in T.CONSTRUCTIONS}
    return T.as_stored({
        "design": f"{starts}x{units}", "plan": "registered", "target": T.TARGET, "resamples": 999,
        "starts without a loss at L_floor": sum(size <= 0 for size in given.floors),
        "constructions": made, "agreement": {
            "compared": compared, "differ": differ, "computed again at 9,999": differ > 20},
        "meets the power rule": rejections >= 320})


FORK = multiprocessing.get_context("fork")


def in_another_process(work: Callable[[], object]) -> str:
    """What `work` came to in a process of its own: nothing, or the name of what it raised."""
    mine, theirs = FORK.Pipe(duplex=False)

    def run() -> None:
        said = ""
        try:
            work()
        except BaseException as error:
            said = f"{type(error).__name__}: {error}"
        theirs.send(said)
        theirs.close()
        os._exit(0)
    process = FORK.Process(target=run)
    process.start()
    said: str = mine.recv() if mine.poll(60) else "it hangs"
    process.join(5)
    if process.is_alive():
        process.kill()
    return said


def evidence_with(starts: int, tried: Any, designs: T.Designs, over: Any = (), **fields: Any
                  ) -> Any:
    """Made-up evidence of a design. `tried`: of every candidate the units, the nulls that fail, and
    the rejections of every draw of its power study. `over`: the cells of the secondary endpoints
    that fail. `input`: the validation input, else the made-up one."""
    given = T.input_of(fields["input"]) if "input" in fields else validation(starts)
    chosen = next((units for units, failed, power in tried if not failed and power >= 320), 10)
    return {"format": T.EVIDENCE, "pass": "original", "source": T.source(),
            "environment": T.environment(),
            "input": T.input_json(validation(starts)), "prepared": "1" * 64,
            "processor-hours": 7.64, "candidates": [{
                "units": units, "cells": stage_two(T.standard_cells(starts, units), [
                    ("4", null, T.UPPER) for null in failed]),
                "power": None if failed else study_of(starts, units, power, given=given)}
                for units, failed, power in tried],
            "designs": {item: list(d) for item, d in designs(chosen).items()},
            "secondary": stage_two(T.secondary_cells(designs(chosen)), over), **fields}


class Evidence(unittest.TestCase):
    """What a protocol says of its calibration and power is read strictly and judged again."""
    DESIGNS = {**{item: (30,) * 25 + (10,) * 3 for item in T.SECONDARY_NULLS},
               "11a": (4,) * 28, "11b": (4,) * 25, "12": (10,) * 3}
    def evidence(self, tried: Any = ((30, (), 400),), over: Any = (), **fields: Any) -> Any:
        """25 planning-relevant starts, whose candidates are 30 and 40 units."""
        return evidence_with(25, tried, self.designs, over, **fields)

    def judged(self, evidence: Any) -> T.Judged:
        return T.judged(evidence, 25, self.designs)

    def designs(self, units: int) -> Dict[str, T.Design]:
        """The secondary endpoints, where the units of a planning-relevant start are of some."""
        return {**self.DESIGNS, "5": (units,) * 25 + (10,) * 3}

    def refused(self, evidence: Any, reason: str) -> None:
        with self.assertRaisesRegex(T.Malformed, reason):
            self.judged(evidence)

    def test_the_first_candidate_that_passes_is_the_design(self) -> None:
        for tried, units, confirmatory in (
                (((30, (), 400),), 30, True), (((30, (), 320),), 30, True),
                (((30, ("C5",), 0), (40, (), 400)), 40, True),
                (((30, (), 319), (40, (), 400)), 40, True),
                (((30, ("C5",), 0), (40, ("C2",), 0)), 10, False),
                (((30, (), 10), (40, (), 10)), 10, False)):
            got = self.judged(self.evidence(tried)).selection
            self.assertEqual((got.units, got.confirmatory, got.tried),
                             (units, confirmatory, tuple(u for u, *_ in tried)))
        # a later candidate that passes too, a failed one without its successor, another order
        self.refused(self.evidence(((30, (), 400), (40, (), 400))), r"other candidates than \[30\]")
        self.refused(self.evidence(((30, ("C5",), 0),)), "no evidence for the candidate of 40")
        self.refused(self.evidence(((40, (), 400),)), "no evidence for the candidate of 30")
        self.refused(self.evidence(((40, (), 400), (30, ("C1",), 0))), "other candidates")
        self.refused(self.evidence(()), "no evidence for the candidate of 30")
        # membership in the table of candidates selects nothing: no evidence, no design
        self.assertIn(30, T.candidates(25))
        self.refused({}, "not maaos-t15-calibration/4")
        self.refused(None, "not maaos-t15-calibration/4")
        # starts for which the table has no candidate: the fallback, and nothing may have been tried
        none = {**self.evidence(()), "input": T.input_json(validation(16))}
        got = T.judged(none, 16, self.designs).selection
        self.assertEqual((got.units, got.confirmatory, got.note), (10, False, T.FALLBACK))

    def test_the_evidence_is_of_this_protocol(self) -> None:
        good = self.evidence()
        self.assertEqual(self.judged(good).uncalibrated, {})
        for reason, fields in (
                ("another procedure", {"source": "0" * 64}),
                ("for 24 starts", {"input": T.input_json(validation(24))}),
                ("not maaos", {"input": "8" * 64}), ("not maaos", {"input": {
                    **good["input"], "largest": "x"}}),
                ("not in its form", {"input": {**good["input"], "largest": "2/2"}}),
                ("not in its form", {"input": {**good["input"], "more": 1}}),
                # another input gives other populations to some draws
                ("a draw without a population", {"input": T.input_json(T.Validation.of(
                    [[0] * 5] * 24 + [[F(1, 10), 0, 0, 0, 0]], [F(1, 2)] * 25, 1))}),
                ("other designs", {"designs": {**good["designs"], "5": [40] * 25 + [10] * 3}}),
                ("other designs", {"designs": {**good["designs"], "6": [30] * 28}}),
                ("other designs", {"designs": {**good["designs"],
                                               "6": good["designs"]["6"][::-1]}}),
                ("not maaos", {"format": "x"}), ("not maaos", {"note": 1}),
                ("other fields", {"candidates": [{**good["candidates"][0], "x": 1}]}),
                ("not maaos", {"candidates": [{}]}), ("no rows", {"secondary": None}),
                ("has no sha256", {"prepared": None}), ("has no sha256", {"prepared": "1" * 63}),
                ("and the ceiling is 20", {"processor-hours": 20.000001}),
                ("and the ceiling is 20", {"processor-hours": None}),
                ("13 rows for 14", {"secondary": good["secondary"][1:]}),
                ("which failed", {"candidates": [{**self.evidence(((30, ("C1",), 0),))[
                    "candidates"][0], "power": study_of(25, 30)}]}),
                ("not a power study", {"candidates": [{**good["candidates"][0], "power": None}]})):
            with self.subTest(reason, fields=str(fields)[:60]):
                self.refused({**good, **fields}, reason)

    def test_every_field_of_a_row(self) -> None:
        """The counterexamples of the review and the rest of its list, on a primary cell, on a
        two-sided one and on one that tests on the lower side."""
        cells = {"primary": T.standard_cells(22, 30), "secondary": T.secondary_cells(self.DESIGNS)}
        rows = {name: stage_two(x) for name, x in cells.items()}
        both = next(i for i, c in enumerate(cells["secondary"]) if c.item == "11a")
        low = next(i for i, c in enumerate(cells["secondary"]) if c.item == "8")
        for name in cells:
            self.assertEqual(T.stored_cells(rows[name], cells[name]), rows[name])

        def refused(name: str, at: int, **fields: Any) -> None:
            wrong = json.loads(json.dumps(rows[name]))
            wrong[at].update(fields)
            with self.subTest(name, at=at, fields=fields), self.assertRaises(T.Malformed):
                T.stored_cells(wrong, cells[name])
        for name, at, sides in (("primary", 0, ("upper",)), ("secondary", both, ("upper", "lower")),
                                ("secondary", low, ("lower",))):
            whole = dict.fromkeys(sides, 0)
            wrong: List[Any] = [{}, None, [], 0, {**whole, "both": 0}, {"both": 0},
                                {T.LOWER if sides == ("upper",) else T.UPPER: 0},
                                *({k: v for k, v in whole.items() if k != side} for side in sides)]
            for value in (-1, 10_001, True, False, 0.0, "0", None, float("nan")):
                wrong += [{**whole, side: value} for side in sides]
            for rejections in wrong:
                if rejections != whole or type(next(iter(rejections.values()))) is not int:
                    refused(name, at, rejections=rejections)
            for fields in (
                    {"item": "5"}, {"null": "C3"}, {"design": "30x22"}, {"units": 1},
                    {"stage": "map"}, {"replications": 9_999}, {"replications": True},
                    {"resamples": 999}, {"rate": dict.fromkeys(sides, 0.5)}, {"rate": {}},
                    {"upper bound": dict.fromkeys(sides, 0.0)}, {"at most 0.0375": 1},
                    {"at most 0.0375": False}, {"very conservative": True}, {"more": 1},
                    {"not evaluable": {T.NO_VARIANCE: -1}}, {"not evaluable": {T.NO_VARIANCE: 0}},
                    {"not evaluable": {T.NO_VARIANCE: 9_999}}, {"not evaluable": {"another": 1}},
                    {"not evaluable": None}):
                refused(name, at, **fields)
            for key in rows[name][at]:
                wrong_ = json.loads(json.dumps(rows[name]))
                del wrong_[at][key]
                with self.subTest(name, missing=key), self.assertRaises(T.Malformed):
                    T.stored_cells(wrong_, cells[name])
        for name, x in rows.items():        # missing, doubled, in another order, of no list
            for wrong_ in (x[1:], x[:-1], x + x[:1], [x[1], *x[1:]], x[::-1], [], None, {}, [None]):
                with self.assertRaises(T.Malformed):
                    T.stored_cells(wrong_, cells[name])
        for n in (1, 9_999):                # whole rows of another size than registered
            with self.assertRaisesRegex(T.Malformed, f"{n} replications and not 10000"):
                T.stored_cells(T.as_stored([T.cell_row(T.STANDARD, c, Counter(replications=n))
                                            for c in cells["primary"]]), cells["primary"])
        self.assertRaises(ValueError, T.meets_standard, rows["primary"], 21, 30)  # excluded

    def test_a_cell_on_which_nothing_was_evaluable_is_not_calibrated(self) -> None:
        cells = T.standard_cells(22, 30)
        for idle, meets in ((9_999, True), (10_000, False)):
            rows = T.as_stored([T.cell_row(T.STANDARD, c, Counter({
                "replications": 10_000, T.NO_VARIANCE: idle * (c.null == "C2")})) for c in cells])
            self.assertEqual(T.meets_standard(rows, 22, 30), meets)
        self.assertIn("no evaluable replication under C2", T.shortcoming(rows) or "")

    def test_each_side_of_a_two_sided_endpoint_counts(self) -> None:
        cells = T.secondary_cells(self.DESIGNS)
        two = [c for c in cells if len(T.ENDPOINTS[c.item].tails) == 2]
        self.assertTrue(two)
        for c in two:
            for side in ("lower", "upper"):
                found = T.uncalibrated(stage_two(cells, [(c.item, c.null, side)]), self.DESIGNS)
                self.assertEqual(set(found), {c.item})
                self.assertIn(f"{c.null} {side}: {MOST + 1} of 10000", found[c.item])

    def test_a_population_without_a_start(self) -> None:
        """When the screen puts no start into stratum B, item 12 has no design and no cell: it is not
        calibrated, for that reason, and keeps its place in the family."""
        designs = {**self.DESIGNS, "12": ()}
        cells = T.secondary_cells(designs)
        self.assertEqual({c.item for c in cells}, set(T.SECONDARY_NULLS) - {"12"})
        self.assertEqual(T.uncalibrated(stage_two(cells), designs), {"12": T.NO_START})
        with self.assertRaises(T.Malformed):
            T.uncalibrated(stage_two(T.secondary_cells(self.DESIGNS)), designs)

    def test_every_figure_of_a_power_study(self) -> None:
        good, given_ = study_of(25, 30), validation()
        self.assertTrue(T.stored_power(good, given_, 30))
        self.assertFalse(T.stored_power(study_of(25, 30, 319), given_, 30))
        self.assertTrue(T.stored_power(study_of(25, 30, 400, 2_000, 21), given_, 30))

        def put(value: Any, *path: Any) -> Any:
            out = json.loads(json.dumps(good))
            at = out
            for key in path[:-1]:
                at = at[key]
            at[path[-1]] = value
            return out
        rule = ("constructions", T.RULE)
        wrong = [put(value, *rule, "rejections", 0) for value in (-1, 401, True, 1.0, None)]
        # 399 in the place of 400 in one draw is another whole study with the same percentiles
        self.assertTrue(T.stored_power(put(399, *rule, "rejections", 0), given_, 30))
        wrong += [put([400] * n, *rule, "rejections") for n in (0, 199, 201)]
        wrong += [put(x, *rule, key) for key, x in (
            ("median", "9/10"), ("10th percentile", 1), ("samples of a draw", 200),
            ("draws", {"scale": 199}), ("draws", {"x": 200}), ("draws", {T.INFEASIBLE: 200}),
            ("not evaluable samples", 1), ("more", 1))]
        wrong += [put(x, "constructions", name, key) for name in T.CONSTRUCTIONS for key, x in (
            ("median", "9/10"), ("90th percentile", "1/7"), ("draws", {"scale": 199}))]
        wrong += [put("22x30", "design"), put("small", "plan"), put("1/10", "target"),
                  put(99, "resamples"), put(0, "agreement", "compared"),
                  put(False, "meets the power rule"), put(1, "meets the power rule"),
                  put({}, "constructions"), put(1_999, "agreement", "compared"),
                  put(2_001, "agreement", "differ"), put(21, "agreement", "differ"),
                  put(True, "agreement", "computed again at 9,999"),
                  put(0, "starts without a loss at L_floor"), put(1, "more"), None, {}, []]
        for row in wrong:
            with self.subTest(str(row)[:80]), self.assertRaises(T.Malformed):
                T.stored_power(row, given_, 30)

    def test_a_member_without_its_calibration_keeps_its_place(self) -> None:
        """A.8, 5: it enters with p = 1 whatever its sample says; the thresholds of the others are
        those of seven members; item 6 is no member and is judged beside them."""
        sample = T.sample_of([[F(1, 5), F(1, 4), F(3, 10), F(1, 5)] * 5] * 4)
        outcomes = {item: run(sample if item != "8" else T.sample_of(
            [[-F(1, 5), -F(1, 4), -F(3, 10), -F(1, 5)] * 5] * 4), T.ENDPOINTS[item])
            for item in T.FAMILY}
        plain = {r.item: r for r in T.holm(outcomes)}
        self.assertTrue(all(r.rejected and r.reason is None for r in plain.values()))
        for item in T.FAMILY:
            got = {r.item: r for r in T.holm(outcomes, {item: "why"})}
            self.assertEqual((got[item].p, got[item].rejected, got[item].reason), (1, False, "why"))
            self.assertEqual(got[item].threshold, F(1, 20))                 # the last of seven
            self.assertEqual(sorted(r.threshold for r in got.values()),
                             [F(1, 20) / k for k in range(7, 0, -1)])
            self.assertTrue(all(r.rejected for i, r in got.items() if i != item))
        every = T.holm(outcomes, dict.fromkeys(T.FAMILY, "why"))
        self.assertFalse(any(r.rejected for r in every))
        self.assertEqual(len(every), 7)


class Comparison(unittest.TestCase):
    """Two passes of the study (A.11, 10): the runner's comparison and the verifier's, each by its
    own code, on made-up evidence of two candidates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.first = json.loads(I.canonical(Evidence().evidence(((30, (), 319), (40, (), 400)))))
        cls.again = {**cls.first, "pass": "regeneration 1", "processor-hours": 8.5}

    def verified(self, again: Any, original: Any = None, which: str = "regeneration 1") -> None:
        with tempfile.TemporaryDirectory() as folder:
            paths = [pathlib.Path(folder) / f"{name}.json" for name in ("original", "again")]
            for path, stated in zip(paths, (self.first if original is None else original, again)):
                path.write_bytes(stated if isinstance(stated, bytes) else
                                 I.canonical(stated) + b"\n")
            I.check_regeneration(paths[0], paths[1], which)

    def test_what_agrees(self) -> None:
        """All of it but the name of the pass and the hours, which are left out and nothing else."""
        self.assertEqual((T.LEFT_OUT, I.PASS_ALONE), (("pass", "processor-hours"),) * 2)
        found = T.compared(self.first, self.again)
        self.assertTrue(all(found.values()))
        self.assertEqual(list(found), [
            "the cells of stage 2", "the kinds of the outer draws", "the simulated rejections",
            "the agreement with 9,999 resamples", "the selection of the design",
            "the designs of the secondary endpoints", "the cells of the secondary endpoints",
            "input", "prepared", "source", "environment", "format", "all but what is left out"])
        self.assertEqual(tuple(found), I.STUDY_PARTS)
        self.verified(self.again)

    def test_the_pass_that_evidence_is_of(self) -> None:
        """Both of two files say it, and each is taken as what it says and as nothing else."""
        self.verified({**self.again, "pass": "regeneration 2"}, which="regeneration 2")
        for again, original, which, what in (
                ({"pass": "regeneration 2"}, {}, "regeneration 1",
                 "again.json is of the pass 'regeneration 2', and not of 'regeneration 1'"),
                ({}, {}, "regeneration 2",
                 "again.json is of the pass 'regeneration 1', and not of 'regeneration 2'"),
                ({"pass": "original"}, {}, "regeneration 1", "again.json is of the pass 'original'"),
                ({}, {"pass": "regeneration 1"}, "regeneration 1",
                 "original.json is of the pass 'regeneration 1', and not of 'original'"),
                ({"pass": None}, {}, "regeneration 1", "of the pass None"),
                ({"pass": 1}, {}, "regeneration 1", "of the pass 1")):
            with self.subTest(what), self.assertRaisesRegex(I.IntegrityError, what):
                self.verified({**self.again, **again}, {**self.first, **original}, which)
        for name in ("regeneration 1", "original ", "Original", None, 0, ["original"]):
            wrong = Evidence().evidence(**{"pass": name})
            with self.subTest(name):
                with self.assertRaisesRegex(T.Malformed, "evidence of the pass .*not of 'original'"):
                    Evidence().judged(wrong)
                with self.assertRaisesRegex(I.IntegrityError, "is of the pass .*not of the origin"):
                    I.selected(wrong, 25)
        first = Evidence().evidence(**{"pass": "regeneration 1"})
        self.assertEqual(T.judged(first, 25, Evidence().designs, "regeneration 1").selection.units,
                         30)
        for which in ("original", "regeneration 2"):
            with self.assertRaisesRegex(T.Malformed, f"and not of '{which}'"):
                T.judged(first, 25, Evidence().designs, which)

    def test_a_difference_in_any_part(self) -> None:
        """One value changed at a time: the parts that are named, and the place that the verifier
        names."""
        cells, kinds, rejections, agreement, selection, designs, secondary, *_ = T.parts_of(
            self.first)
        first, second = ("candidates", 0), ("candidates", 1, "power")
        rule, sparse = (*second, "constructions", T.RULE), (*second, "constructions", T.SPARSE)
        for path, value, parts in (
                ((*first, "cells", 0, "rejections", "upper"), MOST - 1, [cells]),
                ((*first, "cells", 8, "rate", "upper"), 0.5, [cells]),
                ((*sparse, "draws"), {"scale": 199, "shift": 1}, [kinds]),
                ((*rule, "rejections", 199), 399, [rejections]),
                ((*first, "power", "constructions", T.NULL_CHECK, "rejections", 0), 99,
                 [rejections]),
                ((*sparse, "not evaluable samples"), 1, [rejections]),
                ((*sparse, "samples of a draw"), 400, [rejections]),
                ((*second, "agreement", "differ"), 1, [agreement]),
                ((*first, "power", "agreement", "compared"), 1_999, [agreement]),
                ((*second, "meets the power rule"), False, [selection]),
                ((*first, "units"), 31, [cells, kinds, rejections, agreement, selection]),
                ((*first, "power"), None, [kinds, rejections, agreement, selection]),
                (("designs", "5", 0), 39, [designs]),
                (("secondary", 3, "rejections", "upper"), 0, [secondary]),
                (("input", "floors", 0), "0", ["input"]), (("prepared",), "2" * 64, ["prepared"]),
                (("source",), "0" * 64, ["source"]),
                (("environment", "python"), "3.12.0", ["environment"]),
                (("environment", "numpy"), "2.4.1", ["environment"]),
                (("format",), "maaos-t15-calibration/2", ["format"]),
                # what no other part has
                ((*rule, "median"), "399/400", []), ((*first, "power", "plan"), "another", []),
                (("another field",), 1, []),
                # the same number in another type
                ((*sparse, "not evaluable samples"), 0.0, [rejections]),
                ((*sparse, "not evaluable samples"), False, [rejections])):
            wrong = json.loads(json.dumps(self.again))
            at = wrong
            for key in path[:-1]:
                at = at[key]
            at[path[-1]] = value
            with self.subTest(path=path, value=str(value)[:20]):
                self.assertEqual([part for part, same in T.compared(self.first, wrong).items()
                                  if not same], [*parts, "all but what is left out"])
                place = re.escape("/".join(map(str, path)))
                with self.assertRaisesRegex(I.IntegrityError, f"differ at .* places.*'{place}"):
                    self.verified(wrong)
        for name in set(self.first) - {"candidates", "designs", "secondary", "processor-hours",
                                       "pass"}:
            wrong = {k: v for k, v in self.again.items() if k != name}
            with self.subTest(missing=name), self.assertRaisesRegex(
                    I.IntegrityError, f"differ at 1 places.*'{name}'"):
                self.verified(wrong)
        fewer = {**self.again, "candidates": self.again["candidates"][:1]}
        with self.assertRaisesRegex(I.IntegrityError, "differ at 1 places.*'candidates'"):
            self.verified(fewer)

    def test_the_hours_of_a_regeneration(self) -> None:
        """They are of the one account, so they are more than those of the original pass, and within
        the ceiling. The original evidence under another name is no regeneration."""
        for hours, what in ((7.64, "no later pass"), (7.6, "no later pass"),
                            (20.1, "the study used 20.1"), (None, "the study used None"),
                            (True, "the study used True")):
            with self.subTest(hours=hours), self.assertRaisesRegex(I.IntegrityError, what):
                self.verified({**self.again, "processor-hours": hours})
        for one in (0, 1):
            pair = [self.again, self.first]
            pair[one] = {k: v for k, v in pair[one].items() if k != "processor-hours"}
            with self.assertRaisesRegex(I.IntegrityError, "does not have its form"):
                self.verified(*pair)

    def test_a_file_that_is_not_in_its_form(self) -> None:
        good = I.canonical(self.again) + b"\n"
        self.verified(good)
        for wrong in (good[:-1], json.dumps(self.again, indent=1).encode(),
                      good.replace(b'"format"', b'"format":"x","format"', 1), good + b"\n"):
            with self.assertRaisesRegex(I.IntegrityError, "again.json is not in its form"):
                self.verified(wrong)
            with self.assertRaisesRegex(I.IntegrityError, "original.json is not in its form"):
                self.verified(good, wrong)
        for wrong in (b"", b"[]\n", good[:99]):
            with self.assertRaises(I.IntegrityError):
                self.verified(wrong)

    def test_the_versions_that_the_evidence_says(self) -> None:
        """Both readers take the versions of Python and of numpy and nothing else, and ask nothing
        of them but the form: the evidence is also read after an update."""
        good = Evidence().evidence()
        now = T.environment()
        self.assertEqual(now, {"python": ".".join(map(str, sys.version_info[:3])),
                               "numpy": np.__version__})
        for stated in (now, {"python": "3.13.0rc1", "numpy": "2.5.0.dev0+git20260101.abcdef"}):
            evidence = {**good, "environment": stated}
            self.assertEqual(Evidence().judged(evidence).selection.units, 30)
            self.assertEqual(I.selected(evidence, 25), (30, True))
        for stated in (None, {}, [], "3.12.3", {"python": now["python"]}, {**now, "more": "1.0"},
                       {**now, "numpy": None}, {**now, "numpy": 2.4}, {**now, "numpy": ""},
                       {**now, "python": "3"}, {**now, "python": "3.12.3 "},
                       {**now, "python": "3.12.3\n"}, {**now, "python": "3..1"},
                       {**now, "python": "x.1"}):
            evidence = {**good, "environment": stated}
            with self.subTest(stated):
                with self.assertRaisesRegex(T.Malformed, "the versions of Python and numpy"):
                    Evidence().judged(evidence)
                with self.assertRaisesRegex(I.IntegrityError, "names no version of Python and of"):
                    I.selected(evidence, 25)
        evidence = {k: v for k, v in good.items() if k != "environment"}
        with self.assertRaisesRegex(T.Malformed, "not maaos-t15-calibration/4"):
            Evidence().judged(evidence)
        with self.assertRaisesRegex(I.IntegrityError, "other fields"):
            I.selected(evidence, 25)


class Budget(unittest.TestCase):
    """The ceiling of 20 processor-hours (A.8, 4; A.16, 1)."""

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.account = T.Account(pathlib.Path(held.name) / "usage.jsonl")

    def test_the_forecast_is_the_committed_one_and_fits(self) -> None:
        rate = T.rate_of(stored("benchmark.json")["rows"])
        got, old = T.forecast(rate), stored("benchmark.json")["forecast in processor-hours"]
        self.assertEqual((got["parts"], got["total"]), (old["parts"], old["total"]))
        self.assertEqual(T.CEILING_HOURS, 20)
        # what is used, what is left to run without a rounding on the way, and the measured excess
        runs = stored("regeneration.json")["runs"]
        first = sum(run["processor seconds"] for run in runs) / 3600
        self.assertAlmostEqual(dict(T.CHARGED)["stage 1: the map and its two regenerations"], first,
                               places=3)
        used = self.account.used()
        self.assertAlmostEqual(used, 0.030 + 0.914 + 0.863)
        mapped = 3 * sum(T.hours_of(rate, c.design, T.MAP.replications, T.MAP.resamples)
                         + T.hours_of(rate, c.design, T.MAP.checked, T.B_REGISTERED)
                         for c in T.map_cells())
        self.assertTrue(first / mapped <= T.EXCESS < first / mapped + 0.001, first / mapped)
        pair = [(units,) * 30 for units in T.candidates(30)]
        later = (sum(T.hours_of_cells(rate, T.standard_cells(30, d[0])) for d in pair)
                 + T.hours_of_cells(rate, T.secondary_cells(T.FORECAST_DESIGNS))
                 + sum(sum(T.hours_of_power(rate, d)) for d in pair))
        self.assertEqual([round(x, 2) for x in (used, later, used + later, used + later * T.EXCESS)],
                         [1.81, 5.84, 7.64, 8.50])

    def test_what_one_pass_and_three_cost(self) -> None:
        """At 30 planning-relevant starts the forecast above, for one pass and for three. The
        figures that were quoted before are sums of the forecasts rounded to hundredths, 5.84 and
        6.70."""
        rate = T.rate_of(stored("benchmark.json")["rows"])
        got = T.prices(rate, 30, lambda units: T.FORECAST_DESIGNS, self.account.used())
        self.assertEqual(got, {
            "planning-relevant starts": 30, "candidates": [30, 40], "used": 1.807, "ceiling": 20,
            "one pass": {"forecast": 5.837, "with the excess": 6.695, "cumulative": 7.644,
                         "cumulative with the excess": 8.502, "fits": True},
            "three passes": {"forecast": 17.511, "with the excess": 20.085, "cumulative": 19.318,
                             "cumulative with the excess": 21.892, "fits": False}})
        one, more = (round(got["one pass"][name], 2) for name in ("forecast", "with the excess"))
        self.assertEqual((one, more), (5.84, 6.7))
        self.assertEqual([round(1.807 + n * x, 3) for n in (1, 3) for x in (one, more)],
                         [7.647, 8.507, 19.327, 21.907])
        self.assertEqual(self.account.lines(), [])                # it is read, and that is all

    def test_the_price_of_a_smaller_study(self) -> None:
        """One candidate at 17 to 21 starts, none at 16; the secondary endpoints at the units that
        make them largest; and three passes fit up to the ceiling exactly."""
        rate = T.rate_of(stored("benchmark.json")["rows"])

        def designs(units: int) -> Dict[str, T.Design]:
            return {**{item: () for item in T.SECONDARY_NULLS}, "5": (units,) * 12}
        for starts, pair, largest in ((16, (), 10), (17, (40,), 40), (22, (30, 40), 40)):
            due = 2 * T.hours_of(rate, (largest,) * 12, 10_000, B)
            for n in pair:
                design = (n,) * starts
                due += (9 * T.hours_of(rate, design, 10_000, B)
                        + T.hours_of(rate, design, 200 * (400 + 8 * 200), 999)
                        + T.hours_of(rate, design, 2_000, B) + T.hours_of(rate, design, 80_000, B))
            got = T.prices(rate, starts, designs, 2.0)
            with self.subTest(starts):
                self.assertEqual((got["candidates"], got["one pass"]["forecast"],
                                  got["three passes"]["cumulative with the excess"]),
                                 (list(pair), round(due, 3), round(2 + 3 * due * 1.147, 3)))
                most = 20 - 3 * due * 1.147
                for used, fits in ((most - 1e-9, True), (most + 1e-9, False)):
                    self.assertIs(T.prices(rate, starts, designs, used)["three passes"]["fits"],
                                  fits)

    def test_work_that_does_not_fit_is_not_begun(self) -> None:
        begun: List[int] = []
        left = (T.CEILING_HOURS - self.account.used()) / T.EXCESS
        with self.assertRaisesRegex(T.OverBudget, "of 20 used"):
            self.account.run("too much", left + 0.001, lambda: begun.append(1))
        self.assertEqual((begun, self.account.lines()), ([], []))
        self.account.run("fits", left - 0.001, lambda: begun.append(1))
        self.assertEqual(begun, [1])
        self.assertLess(self.account.used(), 1.81)              # charged with what it used

    def test_interrupted_work_stays_charged(self) -> None:
        def cut() -> None:
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.account.run("cut", 2.0, cut)
        self.assertAlmostEqual(self.account.used(), 1.807 + 2.0 * T.EXCESS)
        again = T.Account(self.account.path)                    # another process reads the same
        again.run("after it", 0.5, lambda: None)
        self.assertAlmostEqual(again.used(), 1.807 + 2.0 * T.EXCESS, places=2)
        with self.assertRaises(T.OverBudget):
            again.run("more", 15.0, lambda: None)

    def test_the_time_of_the_workers_counts(self) -> None:
        cells = [T.Cell("4", null, (6,) * 5) for null in T.PRIMARY_NULLS]
        self.account.run("two workers", 0.1, lambda: T.run_cells(T.Stage("t", 200, 199), cells, 2))
        line = self.account.lines()[-1]
        self.assertEqual(line["kind"], "used")
        self.assertGreater(line["processor-hours"] * 3600, 0.2)

    def test_a_changed_account_is_refused(self) -> None:
        self.account.run("a", 0.1, lambda: None)
        good = self.account.path.read_text()
        for bad in (good + "{", good.replace("used", "free"), good.split("\n", 1)[1],
                    good.replace("0.", "-0."), good + good.splitlines()[1] + "\n"):
            self.account.path.write_text(bad)
            self.assertRaises(ValueError, self.account.used)

    def test_the_study_is_the_evidence_that_is_judged(self) -> None:
        """The order of the study with its parts replaced: no cell of stage 2 is run."""
        given_ = validation()
        rate = T.rate_of(stored("benchmark.json")["rows"])
        asked: List[Any] = []

        def cells_(stage: T.Stage, cells: Any, workers: int, do: T.Doing) -> Any:
            asked.append((stage.name, cells[0].item, cells[0].design[0]))
            return stage_two(cells, {("4", "C5", T.UPPER)} if cells[0].design[0] == 30 else ())

        def power(given: T.Validation, units: int, workers: int, do: T.Doing) -> Any:
            asked.append(("power", units))
            return study_of(25, units)
        with mock.patch.object(T, "run_cells", cells_), mock.patch.object(T, "power_study", power):
            got = json.loads(json.dumps(T.study(given_, Evidence().designs, self.account, rate,
                                                "2" * 64)))
            self.assertEqual(asked, [("standard", "4", 30), ("standard", "4", 40), ("power", 40),
                                     ("standard", "5", 40)])
            said = T.judged(got, 25, Evidence().designs)
            self.assertEqual((said.selection.units, said.uncalibrated), (40, {}))
            self.assertEqual((got["prepared"], got["processor-hours"]),
                             ("2" * 64, self.account.used()))
            self.assertEqual(got["environment"], {
                "python": ".".join(map(str, sys.version_info[:3])), "numpy": np.__version__})
            # the pieces have no batch here; what is left is the time of the study itself
            self.assertEqual([line["kind"] for line in self.account.lines()], ["reserved", "used"])
            tight = T.Account(self.account.path.with_name("tight.jsonl"))
            tight._append("reserved", "another", T.CEILING_HOURS - 2.0)
            with self.assertRaises(T.OverBudget):
                T.study(given_, Evidence().designs, tight, rate, "2" * 64)
            with self.assertRaisesRegex(T.Malformed, "no sha256"):
                T.study(given_, Evidence().designs, self.account, rate, "2" * 63)


# ── the account of the study (A.10, 10) ─────────────────────────────────────────────────────
def burn(seconds: float) -> "Counter[str]":
    """A job that uses so many processor seconds, in a worker."""
    began = time.process_time()
    while time.process_time() - began < seconds:
        pass
    return Counter({"done": 1})


def nap(seconds: float) -> "Counter[str]":
    time.sleep(seconds)
    return Counter({"done": 1})


def threads(job: int) -> "Counter[str]":
    return Counter({os.environ.get("OPENBLAS_NUM_THREADS", "as many as it likes"): 1})


def broken(job: int) -> "Counter[str]":
    if job == 3:
        raise ZeroDivisionError("the fourth job")
    return Counter({"done": job})


def leaves(job: int) -> "Counter[str]":
    os._exit(7)


def largest(high: float, holds: Callable[[float], bool]) -> float:
    """The largest number at which something holds, between 0, where it does, and `high`, where it
    does not. The next number above it is the first at which it does not hold."""
    low = 0.0
    while math.nextafter(low, high) < high:
        middle = (low + high) / 2
        low, high = (middle, high) if holds(middle) else (low, middle)
    return low


class Accounting(unittest.TestCase):
    """What the study used, with a clock of the tests: `self.now` is the processor time of this
    process and its workers, in seconds. Real workers sleep, and the last tests let them work."""
    START, REAL = 1.807, staticmethod(T.consumed)

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.path = pathlib.Path(held.name) / "study" / "account.jsonl"
        self.now = 0.0
        self.clock(lambda: self.now)
        for name, value in (("POLL", 0.02), ("STOP", 0.4)):
            self.patched(T, name, value)
        self.patched(T.os, "fsync", lambda place: None)

    def patched(self, target: Any, name: str, value: Any) -> None:
        patch = mock.patch.object(target, name, value)
        patch.start()
        self.addCleanup(patch.stop)

    def clock(self, read: Callable[[], float]) -> None:
        self.patched(T, "consumed", read)

    def account(self, which: str = T.PASSES[0]) -> T.Account:
        """As another process opens it."""
        return T.Account(self.path, which=which)

    def works(self, hours: float, gives: Any = "ok") -> Callable[[], Any]:
        def work() -> Any:
            self.now += hours * 3600
            return gives
        return work

    def kinds(self) -> List[str]:
        return [line["kind"] for line in self.account().lines()]

    def over(self) -> None:
        """The account is over, once and for every launch of every pass; nothing more is done."""
        before = self.path.read_bytes()
        self.assertEqual(self.kinds().count("overrun"), 1)
        rate = T.rate_of(stored("benchmark.json")["rows"])
        for which in T.PASSES:
            for launch in (
                    lambda: self.account(which).run("nothing", 0.0, self.fail),
                    lambda: self.account(which).total(),
                    lambda: self.account(which).batches("nothing", lambda job: 0.0, 1)(nap, [0.0]),
                    lambda: T.study(validation(), Evidence().designs, self.account(which), rate,
                                    "2" * 64)):
                with self.assertRaisesRegex(T.OverBudget, "the study is over"):
                    launch()
        self.assertEqual(self.path.read_bytes(), before)

    def test_there_is_one_account(self) -> None:
        """In the home of the user as the system has it, whatever the environment says."""
        home = pathlib.Path(pwd.getpwuid(os.getuid()).pw_dir)
        self.assertEqual(T.ACCOUNT, home / ".local/state/maaos-t15/study/account.jsonl")
        elsewhere = {**os.environ, "HOME": str(self.path.parent), "XDG_STATE_HOME": "/nowhere"}
        self.assertEqual(subprocess.run(
            [sys.executable, "-B", "-c", "from tests import t15_stats as T; print(T.ACCOUNT)"],
            cwd=pathlib.Path(T.__file__).parents[1], env=elsewhere, capture_output=True, text=True,
            check=True).stdout.strip(), str(T.ACCOUNT))
        self.patched(T, "ACCOUNT", self.path)
        self.assertEqual(T.Account().path, self.path)

    def test_ordinary_batches(self) -> None:
        """Reserved with the excess and the margin before the work, charged with what was used."""
        account, seen = self.account(), []

        def work() -> str:
            seen.append(self.account().lines())
            self.now += 720
            return "ok"
        self.assertEqual(account.run("a", 0.1, work, workers=3), "ok")
        margin = 4 * (0.02 + 0.4) / 3600
        reserved = {"kind": "reserved", "pass": "original", "what": "a",
                    "processor-hours": 0.1 * 1.147, "margin": margin, "ceiling": 20.0}
        self.assertEqual(seen, [[reserved]])
        self.assertEqual(account.lines(), [reserved, {
            "kind": "used", "pass": "original", "what": "a", "processor-hours": 0.2}])
        self.assertAlmostEqual(account.used(), self.START + 0.2)
        # what this process does between two batches is of the next one, and of the total at the end
        with account.alone():
            self.now += 36
            account.run("b", 0.0, lambda: None)
            self.now += 72
            self.assertAlmostEqual(account.total(), self.START + 0.2 + 0.01 + 0.02)
        self.assertEqual(self.kinds(), ["reserved", "used"] * 3)

    def test_an_account_with_charges(self) -> None:
        """What earlier launches used counts, and is added to what was used before the account."""
        self.account().run("a", 1.0, self.works(12.0))
        self.account().run("b", 1.0, self.works(1.5))
        self.assertAlmostEqual(self.account().used(), self.START + 13.5)
        with self.assertRaisesRegex(T.OverBudget, "15.31 of 20 used"):
            self.account().run("c", 4.2, self.fail)
        self.assertEqual(self.kinds(), ["reserved", "used"] * 2)
        self.account().run("c", 4.0, self.works(4.0))
        self.assertAlmostEqual(self.account().used(), self.START + 17.5)

    def test_the_last_batch_above_the_ceiling(self) -> None:
        """The counterexample of the review: one hour is forecast, nineteen are used, and nothing
        comes after it. The result is not returned, and the account is over."""
        self.clock(self.REAL)
        with mock.patch.object(T, "processor_seconds", side_effect=[0, 19 * 3600]), \
                mock.patch.object(T, "running_seconds", return_value=0.0), \
                self.assertRaisesRegex(T.OverBudget, "20.807 of 20 processor-hours used"):
            self.account().run("fake", 1, lambda: "ok")
        self.assertEqual([(line["kind"], round(line["processor-hours"], 3))
                          for line in self.account().lines()],
                         [("reserved", 1.147), ("used", 19.0), ("overrun", 20.807)])
        self.over()

    def test_an_overrun_that_nobody_wrote_down(self) -> None:
        """The process dies between the charge and the line of the overrun: the next launch finds
        it, also when it has nothing to do, writes it and is refused."""
        real = T.Account._append

        def cut(account: T.Account, kind: str, *given: Any) -> None:
            if kind == "overrun":
                raise KeyboardInterrupt
            real(account, kind, *given)
        with mock.patch.object(T.Account, "_append", cut), self.assertRaises(KeyboardInterrupt):
            self.account().run("a", 1.0, self.works(19.0))
        self.assertEqual(self.kinds(), ["reserved", "used"])
        with self.assertRaises(T.OverBudget), self.account().alone():
            self.fail("a launch began")
        self.assertEqual(self.kinds(), ["reserved", "used", "overrun"])
        self.over()

    def test_the_exact_ceiling(self) -> None:
        """A total of exactly the ceiling is within it; the next number above is not. The same for
        what is admitted, and for a reading against the ceiling less the margin."""
        most = largest(72_000, lambda x: self.START + x / 3600 <= 20)
        for name, seconds, fits in (("at", most, True),
                                    ("above", math.nextafter(most, 1e9), False)):
            self.path, self.now = self.path.parents[1] / name / "a.jsonl", 0.0
            if fits:
                self.assertEqual(self.account().run("a", 1.0, self.works(0.0)), "ok")
                self.path = self.path.with_name("b.jsonl")
            hours: List[float] = []

            def work() -> str:
                self.now = seconds
                hours.append(1.0)
                return "ok"
            if fits:
                self.assertEqual(self.account().run("a", 1.0, work), "ok")
                self.assertEqual(self.account().used(), 20.0)
                self.assertEqual(self.kinds(), ["reserved", "used"])
            else:
                with self.assertRaises(T.OverBudget):
                    self.account().run("a", 1.0, work)
                self.over()
        margin = T.unseen(2)
        most = largest(20, lambda x: self.START + x * T.EXCESS + margin <= 20)
        self.path = self.path.parents[1] / "admitted" / "a.jsonl"
        with self.assertRaises(T.OverBudget):
            self.account().run("a", math.nextafter(most, 20), self.fail, workers=2)
        self.assertFalse(self.path.exists())
        self.account().run("a", most, lambda: None, workers=2)
        for workers in (1, 2):                            # one worker more has a larger margin
            limit = 20 - T.unseen(workers)
            most = largest(72_000, lambda x: self.START + x / 3600 <= limit)
            for seconds, fits in ((most, True), (math.nextafter(most, 1e9), False)):
                self.path, self.now = self.path.parents[1] / f"{workers}{fits}" / "a.jsonl", 0.0
                account = self.account()

                def reading() -> None:
                    self.now = seconds
                    account._read("a", workers)
                if fits:
                    account.run("a", 1.0, reading, workers=workers)
                    self.assertEqual(self.kinds(), ["reserved", "seen", "used"])
                else:
                    with self.assertRaises(T.OverBudget):
                        account.run("a", 1.0, reading, workers=workers)
                    self.assertLessEqual(self.account().used(), 20)
                    self.assertEqual(self.kinds(), ["reserved", "seen", "used", "overrun"])
                    self.over()

    def test_what_earlier_launches_used_counts_in_a_reading(self) -> None:
        """Two hours are charged. A batch that comes between the ceiling less the margin and the
        ceiling is stopped by its reading, and not by the total at its end."""
        self.account().run("a", 1.0, self.works(2.0))
        account, margin = self.account(), T.unseen(2)

        def work() -> None:
            self.now += (20 - self.START - 2.0 - margin / 2) * 3600
            account._read("b", 2)
            self.fail("it was not stopped")
        with self.assertRaisesRegex(T.OverBudget, "the study is over"):
            account.run("b", 1.0, work, workers=2)
        self.assertLess(self.account().used(), 20)
        self.over()

    def test_a_clock_that_goes_back(self) -> None:
        """The system counts a worker that runs and one that ended with two clocks, which can differ
        by a tick. No reading and no charge is below the one before it."""
        account = self.account()

        def work() -> None:
            for seconds in (50.0, 49.99):
                self.now = seconds
                account._read("a", 1)
        account.run("a", 0.0, work, workers=1)
        self.assertEqual([x["processor-hours"] for x in self.account().lines()[1:]],
                         [50 / 3600] * 3)

    def test_a_batch_is_stopped_while_it_runs(self) -> None:
        """Two workers that sleep, and a clock that runs a quarter of an hour at every reading. They
        are stopped at the reading that comes too close to the ceiling, and not when they end."""
        def read() -> float:
            self.now += 900
            return self.now
        self.clock(read)
        account, began = self.account(), time.monotonic()
        with self.assertRaisesRegex(T.OverBudget, "the study is over: 20.307 of 20"):
            account.batches("naps", lambda job: 0.01, 2)(nap, [60.0, 60.0])
        self.assertLess(time.monotonic() - began, 20)
        self.assertEqual(multiprocessing.active_children(), [])
        lines = self.account().lines()
        # 1.807 and 72 readings are 19.807; the one after it is above 20 less the margin, and what is
        # charged is read once more when the workers are stopped
        self.assertEqual([line["kind"] for line in lines],
                         ["reserved"] + ["seen"] * 73 + ["used", "overrun"])
        self.assertEqual([line["processor-hours"] for line in lines[1:74]],
                         [k / 4 for k in range(1, 74)])
        self.over()

    def test_interrupted_work(self) -> None:
        """A launch that ended within a batch is charged the larger of the reservation and the last
        reading with the margin, by every reader; and it stays so when the next launch goes on."""
        margin = T.unseen(3)
        for seen, due in (((), 0.1 * T.EXCESS), ((0.01,), 0.1 * T.EXCESS),
                          ((0.2, 0.5), 0.5 + margin),
                          ((0.1 * T.EXCESS - margin / 2,), 0.1 * T.EXCESS + margin / 2)):
            self.path, self.now = self.path.parents[1] / f"{len(seen)}{due}" / "a.jsonl", 0.0
            account = self.account()

            def work() -> None:
                for hours in seen:
                    self.now = hours * 3600
                    account._read("a", 3)
                raise KeyboardInterrupt
            with self.subTest(seen=seen), self.assertRaises(KeyboardInterrupt):
                account.run("a", 0.1, work, workers=3)
            self.assertAlmostEqual(self.account().used(), self.START + due, places=12)
            self.account().run("b", 0.1, self.works(0.3))
            self.assertAlmostEqual(self.account().used(), self.START + due + 0.3, places=12)
            self.assertEqual(self.kinds(), ["reserved", *["seen"] * len(seen), "reserved", "used"])

    def test_an_interrupted_batch_that_ends_the_study(self) -> None:
        """Its last reading was within the ceiling, and with what nobody saw it may not be."""
        T.Account(self.path)._append("reserved", "a", 1.0, margin=0.01)
        T.Account(self.path)._append("seen", "a", 18.19)
        self.assertGreater(self.account().used(), 20)
        with self.assertRaises(T.OverBudget):
            self.account().run("b", 0.0, self.fail)
        self.assertEqual(self.kinds(), ["reserved", "seen", "overrun"])
        self.over()

    def test_failed_work(self) -> None:
        """It is charged what it used, and what failed is raised; above the ceiling it is over."""
        def fails(hours: float) -> Callable[[], None]:
            def work() -> None:
                self.now += hours * 3600
                raise ZeroDivisionError("x")
            return work
        with self.assertRaises(ZeroDivisionError):
            self.account().run("a", 0.1, fails(0.5))
        self.assertAlmostEqual(self.account().used(), self.START + 0.5)
        do = self.account().batches("in a worker", lambda job: 0.01, 2)
        with self.assertRaisesRegex(RuntimeError, "(?s)in a worker, batch 1 of 2.*the fourth job"):
            do(broken, range(6))
        with self.assertRaisesRegex(RuntimeError, "a worker died"):
            do(leaves, [1])
        self.assertEqual(multiprocessing.active_children(), [])
        self.assertAlmostEqual(self.account().used(), self.START + 0.5)
        self.assertEqual([k for k in self.kinds() if k != "seen"], ["reserved", "used"] * 3)
        with self.assertRaises(T.OverBudget):
            self.account().run("b", 0.1, fails(19.0))
        self.over()

    def test_a_second_launch_is_refused(self) -> None:
        """While one has the account, also between two of its batches, and also a launch of another
        pass; it does not wait, and writes nothing."""
        first = self.account()
        with first.alone():
            for _ in range(2):
                before = self.path.read_bytes() if self.path.exists() else b""
                for launch in (lambda: self.account().run("b", 0.1, self.fail),
                               lambda: self.account(T.PASSES[1]).run("b", 0.1, self.fail),
                               lambda: T.study(validation(), Evidence().designs, self.account(),
                                               lambda *_: 1.0, "2" * 64)):
                    with self.assertRaises(T.AnotherLaunch):
                        launch()
                self.assertEqual(self.path.read_bytes() if self.path.exists() else b"", before)
                first.run("a", 0.1, lambda: self.assertRaises(
                    T.AnotherLaunch, self.account().run, "b", 0.1, self.fail))
        self.account().run("b", 0.1, lambda: None)
        self.assertEqual(self.kinds(), ["reserved", "used"] * 3)

    def test_what_a_file_of_the_account_can_say(self) -> None:
        """A line that its past does not give is refused, and so is every launch on such a file."""
        def line(kind: str, what: str, hours: Any, **more: Any) -> Dict[str, Any]:
            return {"kind": kind, "pass": "original", "what": what, "processor-hours": hours, **(
                {"margin": 0.1, "ceiling": 20.0} if kind == "reserved" else {}), **more}
        reserved, seen, used = (line(k, "a", 0.5) for k in ("reserved", "seen", "used"))
        over = line("overrun", "the study", 9.0)
        self.path.parent.mkdir()
        for listed in ([reserved, seen, seen, used, over], [reserved, over], [reserved, seen, over],
                       [reserved, seen, reserved, used], [over],
                       [line("reserved", "a", 0.5, ceiling=10.0), used, reserved, used],
                       [reserved, line("reserved", "a", 0.5, **{"pass": "regeneration 2"}),
                        line("used", "a", 0.5, **{"pass": "regeneration 2"})]):
            self.path.write_text("".join(json.dumps(x) + "\n" for x in listed))
            self.assertEqual(self.account().lines(), listed)
        for name, bad in {
                "a reading of nothing": [seen], "used after used": [reserved, used, used],
                "a reading after its end": [reserved, used, seen],
                "a reading of another batch": [reserved, line("seen", "b", 0.5)],
                "a reading of another pass": [reserved, line("seen", "a", 0.5, **{
                    "pass": "regeneration 1"})],
                "the end of a batch of another pass": [reserved, line("used", "a", 0.5, **{
                    "pass": "regeneration 1"})],
                "a pass that there is not": [line("reserved", "a", 0.5, **{
                    "pass": "regeneration 3"})],
                "no pass": [{k: v for k, v in reserved.items() if k != "pass"}],
                "a reading that goes back": [reserved, seen, line("seen", "a", 0.4)],
                "less than was read": [reserved, seen, line("used", "a", 0.4)],
                "work after the end": [reserved, used, over, reserved],
                "over twice": [over, over], "no margin": [{k: v for k, v in reserved.items()
                                                           if k != "margin"}],
                "a margin of a reading": [reserved, line("seen", "a", 0.5, margin=0.1)],
                "a negative margin": [line("reserved", "a", 0.5, margin=-0.1)],
                "no ceiling": [{k: v for k, v in reserved.items() if k != "ceiling"}],
                "a ceiling of a reading": [reserved, line("seen", "a", 0.5, ceiling=20.0)],
                "a ceiling of an end": [reserved, line("used", "a", 0.5, ceiling=20.0)],
                **{f"a ceiling of {x!r}": [line("reserved", "a", 0.5, ceiling=x)] for x in (
                    20, 0.0, -10.0, math.nextafter(20, 21), float("nan"), float("inf"), True, None,
                    "20.0")},
                "negative hours": [reserved, line("used", "a", -0.5)],
                "hours that are none": [reserved, line("used", "a", float("nan"))],
                "a whole number": [reserved, line("used", "a", 1)],
                "another kind": [reserved, line("free", "a", 0.5)]}.items():
            with self.subTest(name):
                self.path.write_text("".join(json.dumps(x) + "\n" for x in bad))
                with self.assertRaises(T.Malformed):
                    self.account().run("b", 0.0, self.fail)
        whole = json.dumps(reserved) + "\n"
        for cut in (whole + whole[:30], whole[:-1], whole + "\n"):
            with self.subTest(cut=cut[-10:]):
                self.path.write_text(cut)
                with self.assertRaises(T.Malformed):
                    self.account().run("b", 0.0, self.fail)
                self.assertEqual(self.path.read_text(), cut)

    def test_the_batches_change_no_result(self) -> None:
        """Small calibrations and a small power study, in batches of several sizes and with one to
        three workers: the bytes of the plain run. No batch is forecast above the bound."""
        tiny = T.Stage("test", 150, 39, 3)
        cells = [T.Cell("4", "C8", (4,) * 5), T.Cell("4", "C4", (5,) * 4),
                 T.Cell("8", "P25", (6,) * 4)]
        plan = T.Plan("test", 10, 2, 1, 4, 39)

        def both(do: Any, workers: int = 1) -> bytes:
            return json.dumps(T.as_stored([T.run_cells(tiny, cells, workers, do),
                                           T.power_study(GOOD, 6, plan, workers, do)])).encode()
        due = both(None)
        self.assertEqual(both(None, 2), due)
        for bound, workers, count in ((1.0, 1, 1), (0.05, 3, 1), (0.03, 2, 2)):
            with self.subTest(bound=bound, workers=workers), \
                    mock.patch.object(T, "BATCH_HOURS", bound):
                self.path = self.path.parents[1] / f"{bound}" / "a.jsonl"
                do = self.account().batches("small", lambda job: 0.007, workers)
                self.assertEqual(both(do), due)
                reserved = [x for x in self.account().lines() if x["kind"] == "reserved"]
                self.assertTrue(all(x["processor-hours"] <= bound * T.EXCESS for x in reserved))
                self.assertEqual(sum(x["what"].endswith(f" of {count}") for x in reserved[:count]),
                                 count)
        with self.assertRaisesRegex(T.Malformed, "a job of 0.060"):
            self.account().batches("large", lambda job: 0.06, 1)(nap, [0.0])
        with self.assertRaises(ValueError):
            self.account().batches("nobody", lambda job: 0.0, 0)
        with mock.patch.dict(os.environ):                  # the margin counts one thread for each
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
            self.assertEqual(self.account().batches("threads", lambda job: 0.0, 2)(
                threads, [0, 1]), [Counter({"1": 1})] * 2)

    def whole_study(self, after: Callable[[Any], None] = lambda job: None, workers: int = 3,
                    drawn: Callable[[Any], None] = lambda job: None, which: str = T.PASSES[0]
                    ) -> Any:
        """A study at its registered sizes whose jobs do nothing: each gives made-up counts here, in
        the place of a worker. The candidate of 30 units fails under C5, and that of 40 passes."""
        given_, self.done = validation(), []

        def block(job: T.Job) -> "Counter[str]":
            self.done.append(job)
            after(job)
            fails = job[1].null == "C5" and job[1].design[0] == 30
            return Counter({"replications": T.BLOCK, "rejections upper": 5 * fails})

        def draw(job: T.PowerJob) -> "Counter[str]":
            self.done.append((job.name, job.draw, job.resamples))
            drawn(job)
            kind = T.kinds_of(job.given, job.plan, job.name)[job.draw]
            return Counter({f"kind {kind}": 1, "checked": job.checked, "checked, differ": 0,
                            "rejections": 0 if kind in (T.ALL_ZERO, T.INFEASIBLE) else job.samples})
        with mock.patch.object(T, "run_block", block), mock.patch.object(T, "power_draw", draw), \
                mock.patch.object(T.Account, "_watched", lambda account, what, work, jobs, count: [
                    work(job) for job in jobs]):
            return T.as_stored(T.study(given_, Evidence().designs, self.account(which), self.rate(),
                                       "2" * 64, workers))

    @staticmethod
    def rate() -> T.Rate:
        return T.rate_of(stored("benchmark.json")["rows"])

    def test_a_whole_study_in_batches(self) -> None:
        """Every job of the registered procedure is done once, in batches within the bound whose
        forecasts add up to that of the study, and the evidence is the one that is judged."""
        got = self.whole_study()
        said = T.judged(got, 25, Evidence().designs)
        self.assertEqual((said.selection.units, said.uncalibrated), (40, {}))
        others = T.secondary_cells(Evidence().designs(40))
        self.assertEqual(self.done, [
            *((T.STANDARD, cell, b) for units in (30, 40) for cell in T.standard_cells(25, units)
              for b in range(100)),
            *((name, draw, 999) for name in T.CONSTRUCTIONS for draw in range(200)),
            *((T.STANDARD, cell, b) for cell in others for b in range(100))])
        lines = self.account().lines()
        reserved = [x["processor-hours"] for x in lines if x["kind"] == "reserved"]
        self.assertGreater(len(reserved), 50)
        self.assertLessEqual(max(reserved), T.BATCH_HOURS * T.EXCESS)
        rate = self.rate()
        self.assertAlmostEqual(sum(reserved) / T.EXCESS, sum(
            T.hours_of_cells(rate, cells) for cells in (
                T.standard_cells(25, 30), T.standard_cells(25, 40), others))
            + T.hours_of_power(rate, (40,) * 25)[0], places=9)
        self.assertEqual((got["processor-hours"], self.kinds()[-1]), (self.START, "used"))

    def test_an_overrun_of_the_last_batch_of_a_study(self) -> None:
        """Nothing is left to do after it, and there is no evidence."""
        last = T.secondary_cells(Evidence().designs(40))[-1]

        def after(job: Any) -> None:
            self.now += 19 * 3600 * (job[1:] == (last, 99))
        with self.assertRaisesRegex(T.OverBudget, "the study is over"):
            self.whole_study(after)
        self.assertEqual(self.done[-1][1:], (last, 99))
        self.over()

    def test_a_piece_that_does_not_fit_is_not_begun(self) -> None:
        """What is left holds the first candidate and not the second, or the second and not its
        power study: no batch of that piece begins. The account is not over by that."""
        rate = self.rate()

        def after(job: T.Job) -> None:
            self.now += T.hours_of_block(rate, job) * T.EXCESS * 3600
        for held, refused in (((30,), "stage 2, item 4, 25x40"), ((30, 40), "power, 25x40")):
            with self.subTest(refused):
                self.path, self.now = self.path.parents[1] / refused / "a.jsonl", 0.0
                due = sum(T.hours_of_cells(rate, T.standard_cells(25, n)) for n in held) * T.EXCESS
                self.account().run("before", 0.0, self.works(20 - self.START - due - 0.05))
                with self.assertRaisesRegex(T.OverBudget, f"^{refused}: .* reserved"):
                    self.whole_study(after)
                self.assertEqual([job[1].design[0] for job in self.done],
                                 [n for n in held for _ in range(900)])
                self.assertNotIn("overrun", self.kinds())

    def kept(self) -> List[pathlib.Path]:
        return sorted(self.path.with_name("batches").rglob("*.json"))

    def test_a_study_that_was_cut(self) -> None:
        """Cut in a batch of the calibration, in one of the power study and in one of the last piece,
        with an account that has room for one study: every finished batch is computed once, the last
        piece is admitted by what is left of it, and the evidence is that of a study without a cut,
        but for the hours."""
        whole_, every = self.whole_study(), list(self.done)
        self.path = self.path.parents[1] / "cut" / "a.jsonl"
        rate, cuts, done = self.rate(), [1_700, 2_400, len(every) - 150], []
        self.account().run("before", 0.0, self.works(14.5))

        def cut() -> None:
            if cuts and len(done) + len(self.done) == cuts[0]:
                cuts.pop(0)
                raise KeyboardInterrupt                            # nobody writes that it is over

        def after(job: T.Job) -> None:
            self.now += T.hours_of_block(rate, job) * T.EXCESS * 3600
            cut()

        def drawn(job: T.PowerJob) -> None:
            self.now += T.hours_of_draw(rate, job) * T.EXCESS * 3600
            cut()
        for _ in range(3):
            with self.assertRaises(KeyboardInterrupt):
                self.whole_study(after, drawn=drawn)
            done += self.done
            self.assertIn(self.kinds()[-1], ("reserved", "seen"))
        got = self.whole_study(after, drawn=drawn)
        done += self.done
        hours = got.pop("processor-hours")
        whole_.pop("processor-hours")
        self.assertEqual(got, whole_)
        self.assertEqual(hours, self.account().used())
        self.assertLess(hours, T.CEILING_HOURS)
        self.assertEqual({str(job) for job in done}, {str(job) for job in every})
        again = len(done) - len(every)                    # the three batches that were cut
        self.assertGreater(again, 0)
        self.assertLess(again, 3 * max(len(json.loads(p.read_bytes())["gave"]) for p in self.kept()))
        last = sum(T.hours_of_cells(rate, [cell]) for cell in T.secondary_cells(
            Evidence().designs(40))) * T.EXCESS
        self.assertGreater(hours + last - 0.2, T.CEILING_HOURS)      # it would not be begun again

    def test_there_are_three_passes(self) -> None:
        """An account of any other one is refused, and nothing is read or written for it."""
        self.assertEqual(T.PASSES, ("original", "regeneration 1", "regeneration 2"))
        self.assertEqual(I.REGENERATIONS, T.PASSES[1:])
        self.assertEqual(self.account().which, "original")
        wrong: Tuple[Any, ...] = (
            "regeneration 3", "regeneration", "", "Original", "regeneration 1 ",
            "../regeneration 1", "original|", None, 1, ("original",))
        for which in wrong:
            with self.subTest(which), self.assertRaisesRegex(T.Malformed, "no pass of the study"), \
                    mock.patch.object(pathlib.Path, "exists", side_effect=AssertionError):
                T.Account(self.path, which=which)
        self.assertFalse(self.path.parent.exists())

    def test_a_batch_in_two_passes(self) -> None:
        """The example of the review: the same batch twice in every pass. It is computed the first
        time in each pass, and taken from what is kept the second time."""
        calls = []
        for which in T.PASSES:
            for _ in range(2):
                with mock.patch.object(T.Account, "_watched", return_value=[Counter(example=1)]
                                       ) as called:
                    self.assertEqual(self.account(which)._once(
                        "probe", "label", 0.01, nap, [-1], 1), [Counter(example=1)])
                calls.append(called.call_count)
        self.assertEqual(calls, [1, 0] * 3)
        folders = {path.parent for path in self.kept()}
        self.assertEqual((len(self.kept()), len(folders)), (3, 3))
        self.assertEqual([line["pass"] for line in self.account().lines()
                          if line["kind"] == "used"], list(T.PASSES))
        self.assertEqual({p.name for p in self.path.parent.iterdir()}, {self.path.name, "batches"})

    def test_three_passes_of_a_study(self) -> None:
        """Every pass computes every job of the study again, finds nothing of another one, and gives
        its evidence but for the hours, which are those of all passes until then. A second launch of
        a finished pass computes nothing."""
        def second(job: Any) -> None:
            self.now += 1
        every: List[Any] = []
        evidence: List[Any] = []
        for k, which in enumerate(T.PASSES, 1):
            evidence.append(self.whole_study(second, drawn=second, which=which))
            every = every or self.done
            self.assertEqual(self.done, every, which)
            self.assertAlmostEqual(evidence[-1]["processor-hours"],
                                   self.START + k * len(every) / 3600)
            before = self.path.read_bytes()
            again = self.whole_study(second, drawn=second, which=which)
            self.assertEqual({**again, "processor-hours": evidence[-1]["processor-hours"]},
                             evidence[-1])
            self.assertEqual(self.done, [])
            self.assertEqual({json.loads(line)["what"] for line in self.path.read_bytes()[
                len(before):].splitlines()}, {"between the batches"})
        with tempfile.TemporaryDirectory() as folder:
            paths = [pathlib.Path(folder) / f"{k}.json" for k in range(3)]
            for path, stated in zip(paths, evidence):
                path.write_bytes(I.canonical(stated) + b"\n")
            for path, stated, which in zip(paths[1:], evidence[1:], T.PASSES[1:]):
                self.assertTrue(all(T.compared(evidence[0], stated).values()))
                I.check_regeneration(paths[0], path, which)
        self.assertEqual([x["pass"] for x in evidence], list(T.PASSES))
        # the account says at which totals each pass ended, and at no other one
        for which in T.PASSES:
            for stated in evidence:
                self.assertEqual(self.account(which).finished(stated["processor-hours"]),
                                 which == stated["pass"])
        for hours in (evidence[0]["processor-hours"] + 1e-9, self.START, None):
            self.assertFalse(self.account().finished(hours))
        after, ends = [total for line, total in self.account()._totals() if line["kind"] == "used"], {
            x["processor-hours"] for x in evidence}
        self.assertEqual({x for x in after if any(self.account(which).finished(x)
                                                  for which in T.PASSES)}, ends)
        self.assertGreater(len(set(after)), 2 * len(ends))                   # of batches as well
        # the end is after the last charge, and not where that charge began
        account = self.account("regeneration 2")
        began = account.used()
        account._append("reserved", T.LAST, 0.0)
        account._append("used", T.LAST, 0.25)
        self.assertEqual([self.account("regeneration 2").finished(x) for x in (
            began + 0.25, began + 0.125)], [True, False])
        account._append("reserved", T.LAST, 0.0)
        account._append("seen", T.LAST, 0.5)                                 # and was cut
        self.assertFalse(self.account("regeneration 2").finished(began + 0.75))
        self.assertEqual(len({path.parent for path in self.kept()}), 3)

    def test_a_regeneration_that_was_cut(self) -> None:
        """The original pass is whole and the second regeneration has a part when the first one is
        cut: it goes on from its own batches, and from none of the others."""
        whole_ = self.whole_study()
        every, cuts = list(self.done), [0]

        def cut(job: Any) -> None:
            if len(self.done) == cuts[0]:
                raise KeyboardInterrupt
        done: Dict[str, List[Any]] = {}
        for which, at in (("regeneration 2", 900), ("regeneration 1", 2_500)):
            cuts[0] = at
            with self.assertRaises(KeyboardInterrupt):
                self.whole_study(cut, drawn=cut, which=which)
            done[which] = self.done
            self.assertEqual(done[which], every[:at])
        most = max(len(json.loads(p.read_bytes())["gave"]) for p in self.kept())
        for which in ("regeneration 1", "regeneration 2"):
            got = self.whole_study(which=which)
            again = len(done[which]) + len(self.done) - len(every)     # the batch that was cut
            self.assertTrue(0 < again <= most, again)
            self.assertEqual(self.done, every[len(every) - len(self.done):])
            self.assertTrue(all(T.compared(whole_, got).values()))

    def test_one_ceiling_for_all_passes(self) -> None:
        """What one pass used is missing in the next, and an overrun in any pass ends all three."""
        for which in T.PASSES:
            self.account(which).run("a", 1.0, self.works(5.0))
        self.assertAlmostEqual(self.account().used(), self.START + 15.0)
        for which in T.PASSES:
            with self.assertRaisesRegex(T.OverBudget, "16.81 of 20 used"):
                self.account(which).run("b", 3.0, self.fail)
        self.assertEqual(self.kinds(), ["reserved", "used"] * 3)
        # a study of which the first piece fits and the second does not: with an account of its own
        # the pass would have twelve hours more
        due = T.hours_of_cells(self.rate(), T.standard_cells(25, 30)) * T.EXCESS
        self.account("original").run("more", 0.0, self.works(5 - self.START - due - 0.05))
        with self.assertRaisesRegex(T.OverBudget, "^stage 2, item 4, 25x40: .* reserved"):
            self.whole_study(which="regeneration 2")
        for which in T.PASSES:
            self.path, self.now = self.path.parents[1] / which / "a.jsonl", 0.0
            self.account(T.PASSES[0]).run("a", 1.0, self.works(1.0))
            with self.assertRaisesRegex(T.OverBudget, "the study is over"):
                self.account(which).run("b", 1.0, self.works(18.0))
            self.assertEqual(self.account().lines()[-1]["pass"], which)
            self.over()

    def test_a_stop_under_a_lower_ceiling_stays_a_stop(self) -> None:
        """A.16, 1. Accounts that were written when the ceiling was 10 processor-hours, and are read
        now that it is 20. One is over by its last line; the others by the last reading of a batch,
        at every line after it, and by the total after a batch, where a cut left no `overrun`. The
        next launch writes it, with the ceiling under which it was."""
        margin = T.unseen(2)

        old: Dict[str, bytes] = {}
        with mock.patch.object(T, "CEILING_HOURS", 10):
            for name, hours in (("a reading", 8 - self.START - margin / 2), ("a total", 7.0)):
                self.path, self.now = self.path.parents[1] / name / "a.jsonl", 0.0
                self.account().run("a", 1.0, self.works(2.0))
                account = self.account()

                def work() -> None:
                    self.now += hours * 3600
                    if name == "a reading":
                        account._read("b", 2)
                with self.assertRaisesRegex(T.OverBudget, " of 10 processor-hours used"):
                    account.run("b", 1.0, work, workers=2)
                self.over()
                old[name] = self.path.read_bytes()
        reading, total = (old[x].splitlines(keepends=True) for x in ("a reading", "a total"))
        self.assertEqual([json.loads(x)["kind"] for x in reading],
                         ["reserved", "used", "reserved", "seen", "used", "overrun"])
        self.assertEqual({json.loads(x).get("ceiling") for x in reading + total}, {10.0, None})
        self.assertLess(self.START + 2.0 + json.loads(reading[4])["processor-hours"], 10)
        for name, lines, cut in (
                ("its last line", reading, 0), ("a reading and its charge", reading, 1),
                ("a reading alone", reading, 2), ("a total and its last line", total, 0),
                ("a total alone", total, 1)):
            self.path = self.path.parents[1] / name / "a.jsonl"
            self.path.parent.mkdir()
            self.path.write_bytes(b"".join(lines[:len(lines) - cut]))
            with self.subTest(name):
                self.assertTrue(self.account().over())
                self.assertLess(self.account().used(), 11)                     # far below 20
                with self.assertRaisesRegex(T.OverBudget, " of 10 processor-hours used"):
                    self.account(T.PASSES[1]).run("c", 0.1, self.fail)
                self.assertEqual(self.kinds()[-1], "overrun")
                self.over()

    def test_an_open_account_under_a_lower_ceiling_goes_on(self) -> None:
        """What was charged under 10 stays charged under 20. Each batch is judged by its own ceiling:
        one that ended just below 10 is no stop, and neither is the total of a later one above 10."""
        with mock.patch.object(T, "CEILING_HOURS", 10):
            self.account().run("a", 1.0, self.works(2.0))
            self.account().run("b", 1.0, self.works(6.0))
            with self.assertRaisesRegex(T.OverBudget, "9.81 of 10 used"):
                self.account().run("c", 1.0, self.fail)
        before = self.path.read_bytes()
        self.assertFalse(self.account().over())
        self.assertAlmostEqual(self.account().used(), self.START + 8.0)
        with self.assertRaisesRegex(T.OverBudget, "9.81 of 20 used"):         # not another twenty
            self.account().run("c", 10.0, self.fail)
        self.assertEqual(self.path.read_bytes(), before)
        self.account().run("c", 1.0, self.works(5.0), workers=2)
        self.assertAlmostEqual(self.account().used(), self.START + 13.0)
        self.assertFalse(self.account().over())
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual([x["ceiling"] for x in self.account().lines() if x["kind"] == "reserved"],
                         [10.0, 10.0, 20.0])
        with self.assertRaisesRegex(T.OverBudget, "the study is over: 20.807 of 20"):
            self.account().run("d", 1.0, self.works(6.0))
        self.over()
        # the same lines under the lower ceiling are none that its code can have written
        with mock.patch.object(T, "CEILING_HOURS", 10), self.assertRaises(T.Malformed):
            self.account().over()

    def test_what_is_kept_of_a_batch(self) -> None:
        """It is of these jobs, of this work, of this procedure and of this input; it is whole; and a
        batch that failed keeps nothing."""
        worked: List[int] = []

        def work(job: int) -> "Counter[str]":
            worked.append(job)
            return Counter({"job": job, "none": 0})

        def other(job: int) -> "Counter[str]":
            return work(job)

        def do(jobs: Sequence[int], prepared: str = "", what: str = "a", doing: Any = work) -> Any:
            account = T.Account(self.path, prepared)
            worked.clear()
            return account.batches(what, lambda job: 0.02, 1)(doing, jobs)
        self.patched(T.Account, "_watched", lambda account, what, work, jobs, count: [
            work(job) for job in jobs])
        first = do([1, 2, 3])
        self.assertEqual((first, worked), ([Counter({"job": k, "none": 0}) for k in (1, 2, 3)],
                                           [1, 2, 3]))
        before = self.path.read_bytes()
        self.assertEqual((do([1, 2, 3]), worked), (first, []))
        self.assertEqual(self.path.read_bytes(), before)            # nothing is reserved for it
        self.assertEqual((do([1, 2, 4])[2]["job"], worked), (4, [4]))
        for again in (lambda: do([1, 2], prepared="1" * 64), lambda: do([1, 2], doing=other)):
            again()
            self.assertEqual(worked, [1, 2])
        for name, value in (("source", lambda: "another procedure"), ("np", mock.Mock(
                __version__="0"))):
            with mock.patch.object(T, name, value):
                do([1, 2])
            self.assertEqual(worked, [1, 2], name)
        with mock.patch.object(T.platform, "python_version", lambda: "0"):
            do([1, 2])
        self.assertEqual(worked, [1, 2])

        account = T.Account(self.path)                      # three batches of "a" are of this study
        self.assertAlmostEqual(account.left("a", 1.0), 1 - 0.04 - 0.02 - 0.02 - 0.04)
        self.assertEqual((account.left("b", 1.0), account.left("a", 0.05)), (1.0, 0.0))
        self.assertEqual((account.left("b", 1.0, 0.5), account.left("a", 0.12, 0.5)), (1.5, 0.0))

        def fails(job: int) -> "Counter[str]":
            raise ValueError("it fails")
        count = len(self.kept())
        with self.assertRaises(ValueError):
            do([9], doing=fails)
        self.assertEqual(len(self.kept()), count)
        path = next(p for p in self.kept() if json.loads(p.read_bytes())["gave"] == [
            {"job": 3, "none": 0}])
        whole_ = json.loads(path.read_bytes())

        def gave(*counts: Any) -> Dict[str, Any]:             # with the digest of these counts
            return {**whole_, "gave": list(counts), "sha256": T.counts_digest(counts)}
        for name, wrong, why in (
                ("a result less", gave(), "what is kept of it"),
                ("a result more", gave({"job": 3}, {"job": 3}), "what is kept of it"),
                ("a count that is none", gave({"job": -3}), "is not whole"),
                ("a fraction", gave({"job": 0.5}), "is not whole"),
                ("a truth value", gave({"job": True}), "is not whole"),
                ("other counts", {**whole_, "gave": [{"job": 3, "none": 1}]}, "is not whole"),
                ("another piece", {**whole_, "of": {**whole_["of"], "what": "b"}},
                 "what is kept of it"),
                ("a field more", {**whole_, "more": 1}, "is not whole")):
            path.write_text(json.dumps(wrong))
            with self.subTest(name), self.assertRaisesRegex(T.Malformed, why):
                do([1, 2, 3])
        path.write_text(json.dumps(whole_)[:-9])
        with self.assertRaises(ValueError):
            do([1, 2, 3])

    def test_a_cut_before_a_batch_is_charged(self) -> None:
        """What a batch gave is in its file before its processor time is in the account: a cut in
        between leaves the reservation charged, or the last reading when a batch took more, and
        nothing to compute again."""
        worked: List[int] = []

        def work(job: int) -> "Counter[str]":
            worked.append(job)
            self.now += 360                                  # more than twice what is reserved
            return Counter({"job": job})

        def watched(account: T.Account, what: str, work: Any, jobs: Any, count: int) -> List[Any]:
            done = [work(job) for job in jobs]
            account._read(what, count)                       # as after the last of the workers
            return done

        def do() -> Any:
            return self.account().batches("a", lambda job: 0.04, 1)(work, [1, 2, 3])
        self.patched(T.Account, "_watched", watched)
        charge, cuts = T.Account._charge, [2]

        def cut(account: T.Account, what: str, stopped: bool = False) -> None:
            cuts[0] -= 1
            if not cuts[0]:
                raise KeyboardInterrupt
            charge(account, what, stopped)
        with mock.patch.object(T.Account, "_charge", cut), self.assertRaises(KeyboardInterrupt):
            do()
        self.assertEqual((worked, len(self.kept()), self.kinds()[-1]), ([1, 2], 2, "seen"))
        self.assertEqual([each["job"] for each in do()], [1, 2, 3])
        self.assertEqual(worked, [1, 2, 3])
        self.assertGreaterEqual(self.account().used(), T.before_the_account() + 0.3)
        self.assertLess(self.account().used(), T.before_the_account() + 0.31)

    def test_a_batch_that_ends_the_study(self) -> None:
        """Its file is there and opens nothing: the study is over."""
        def work(job: int) -> "Counter[str]":
            self.now += 19 * 3600
            return Counter({"job": job})
        self.patched(T.Account, "_watched", lambda account, what, work, jobs, count: [
            work(job) for job in jobs])
        with self.assertRaisesRegex(T.OverBudget, "the study is over"):
            self.account().batches("a", lambda job: 0.01, 1)(work, [1])
        self.assertEqual(len(self.kept()), 1)
        self.over()
        self.now = 0.0
        account = self.account()
        with self.assertRaisesRegex(T.OverBudget, "the study is over"):
            account.batches("a", lambda job: 0.01, 1)(work, [1])
        self.assertEqual(self.now, 0.0)

    def test_the_time_of_live_and_ended_workers(self) -> None:
        """A worker is counted while it runs, and counted once after it ended."""
        self.clock(self.REAL)
        before = T.consumed()
        worker = multiprocessing.get_context("spawn").Process(target=burn, args=(1.0,))
        worker.start()
        live, ended = 0.0, T.processor_seconds()
        while worker.is_alive() and live < 0.5:
            time.sleep(0.02)
            live = T.running_seconds()
        self.assertGreaterEqual(live, 0.5)                # seen before it ended
        # /proc counts in ticks and this process in microseconds: they differ by a tick for each count
        self.assertGreaterEqual(T.consumed() - before, 0.5 - 4 / os.sysconf("SC_CLK_TCK"))
        self.assertLess(T.processor_seconds() - ended, 0.5)
        worker.join()
        after = T.consumed() - before
        self.assertGreaterEqual(after, 1.0 - 4 / os.sysconf("SC_CLK_TCK"))
        self.assertLess(after, 4.0)

    def test_workers_that_work_are_stopped_below_the_ceiling(self) -> None:
        """Real ones: two workers for a minute each, and eight processor seconds are left. They are
        stopped, and what they used in all, by the count of the system, is below the ceiling."""
        self.clock(self.REAL)
        self.patched(T, "POLL", 0.1)
        self.patched(T, "CEILING_HOURS", self.START + 8 / 3600)
        before = T.consumed()
        with self.assertRaisesRegex(T.OverBudget, "the study is over"):
            self.account().batches("burning", lambda job: 1e-6, 2)(burn, [60.0, 60.0])
        self.assertEqual(multiprocessing.active_children(), [])
        used = T.consumed() - before
        self.assertLessEqual(used, 8)
        self.assertGreater(used, 8 - 3600 * T.unseen(2) - 1)
        charged = self.account().lines()[-2]
        self.assertAlmostEqual(charged["processor-hours"] * 3600, used, delta=0.5)
        self.over()

    def test_a_launch_that_is_killed(self) -> None:
        """The process of a study is killed. Its workers end with it, the next launch gets the
        account, and what was used is charged by the last reading."""
        code = ("import pathlib, sys\nfrom tests import t15_stats as T, test_t15_stats as X\n"
                "T.POLL = 0.1\n"
                "T.Account(pathlib.Path(sys.argv[1])).batches('killed', lambda job: 1e-6, 2)("
                "X.burn, [150.0, 150.0])")                       # longer than `until` waits
        launch = subprocess.Popen([sys.executable, "-B", "-c", code, str(self.path)],
                                  cwd=pathlib.Path(T.__file__).parents[1])
        self.addCleanup(launch.wait)
        self.addCleanup(launch.kill)

        def children() -> List[int]:
            out = []
            for place in pathlib.Path("/proc").glob("[0-9]*/stat"):
                try:
                    said = place.read_bytes().rpartition(b")")[2].split()
                except OSError:
                    continue
                if int(said[1]) == launch.pid:
                    out.append(int(place.parent.name))
            return out

        def lines() -> int:
            return len(self.path.read_bytes().splitlines()) if self.path.exists() else 0
        self.until(lambda: lines() > 8)
        with self.assertRaises(T.AnotherLaunch):
            self.account().run("b", 0.0, self.fail)
        workers = children()
        self.assertGreaterEqual(len(workers), 2)
        launch.send_signal(signal.SIGKILL)
        launch.wait()
        self.until(lambda: not any(pathlib.Path(f"/proc/{pid}").exists() for pid in workers))
        reserved, *_, last = self.account().lines()
        self.assertEqual(last["kind"], "seen")
        self.assertEqual(self.account().used(), self.START + max(
            reserved["processor-hours"], last["processor-hours"] + reserved["margin"]))
        self.account().run("b", 0.0, lambda: None)

    def until(self, holds: Callable[[], bool]) -> None:
        end = time.monotonic() + 60
        while not holds():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.05)

    def test_a_result_above_the_ceiling_is_refused_by_both_readers(self) -> None:
        """`judged` and the verifier, each by its own code; what a study within it states passes. The
        account gives a sum of decimal numbers, so a whole one is not its total (A.13, 6)."""
        self.assertEqual((I.STUDY_USED, I.STUDY_CEILING), (T.before_the_account(), T.CEILING_HOURS))
        good = Evidence().evidence()
        for hours in (1.807, 7.0, 7.64, 10.0, 10.807, 20.0):
            stated = {**good, "processor-hours": hours}
            self.assertEqual(Evidence().judged(stated).selection.units, 30)
            self.assertEqual(I.selected(stated, 25), (30, True))
        for hours in (math.nextafter(20, 21), 20.807, 21, 7, 20, math.inf, -math.inf, math.nan, 0, 1.8069,
                      -5.0, True, "7.64", None, [7.64]):
            stated = {**good, "processor-hours": hours}
            with self.subTest(hours=hours):
                with self.assertRaisesRegex(T.Malformed, "processor-hours, and the ceiling"):
                    Evidence().judged(stated)
                with self.assertRaisesRegex(I.IntegrityError, "processor-hours, of 1.807 to 20"):
                    I.selected(stated, 25)
        for prepared in ("1" * 63, "1" * 65, "G" * 64, "1" * 64 + "\n", 5, None, ""):
            stated = {**good, "prepared": prepared}
            with self.subTest(prepared=prepared):
                with self.assertRaisesRegex(T.Malformed, "no sha256"):
                    Evidence().judged(stated)
                with self.assertRaisesRegex(I.IntegrityError, "does not name the file"):
                    I.selected(stated, 25)
        for name in ("processor-hours", "prepared"):
            stated = {k: v for k, v in good.items() if k != name}
            self.assertRaises(T.Malformed, Evidence().judged, stated)
            with self.assertRaises(I.IntegrityError), I.well_formed():
                I.selected(stated, 25)


# ── the committed results ───────────────────────────────────────────────────────────────────
def stored(name: str) -> Any:
    with open(T.RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


class Results(unittest.TestCase):
    """Criteria 7 and 9: the benchmark, the map, its regenerations and its reading."""

    def test_the_benchmark_covers_every_design_and_stays_under_the_ceiling(self) -> None:
        got = stored("benchmark.json")
        self.assertEqual({(row["design"], row["resamples"]) for row in got["rows"]},
                         {(f"{s}x{n}", b) for s, n in T.MAP_DESIGNS for b in (999, 9_999)})
        self.assertIn("30x40", {row["design"] for row in got["rows"]})
        self.assertIn("measured once on this machine", got["what"])
        forecast = got["forecast in processor-hours"]
        self.assertAlmostEqual(sum(forecast["parts"].values()), forecast["total"], places=1)
        self.assertLessEqual(forecast["total"], T.CEILING_HOURS)

    def test_the_map_follows_from_its_counts(self) -> None:
        got = stored("map.json")
        cells = T.map_cells()
        self.assertEqual(len(got["cells"]), 243)
        for cell, row in zip(cells, got["cells"]):
            count = Counter({"replications": row["replications"],
                             "checked": row["checked at 9,999"],
                             "checked, differ": row["checked, differ"],
                             "rejections upper": row["rejections"]["upper"],
                             "without a loss": row.get("without a loss", 0),
                             "without a loss, rejected": row.get("without a loss, rejected", 0),
                             **row["not evaluable"]})
            self.assertEqual(T.cell_row(T.MAP, cell, count), row)
        self.assertEqual({row["replications"] for row in got["cells"]}, {2_000})
        self.assertEqual({row["checked at 9,999"] for row in got["cells"]}, {50})
        self.assertIn("it selects nothing", got["what"])

    def test_two_cells_of_the_map_regenerate(self) -> None:
        got = {(row["null"], row["design"]): row for row in stored("map.json")["cells"]}
        for null, design in (("C2", "5x20"), ("C7", "7x15")):
            starts, units = map(int, design.split("x"))
            self.assertEqual(T.run_cells(T.MAP, [T.Cell("4", null, (units,) * starts)])[0],
                             got[null, design])

    def test_the_regenerations_have_the_bytes_of_the_map(self) -> None:
        got = stored("regeneration.json")
        digest = hashlib.sha256((T.RESULTS / "map.json").read_bytes()).hexdigest()
        self.assertEqual([run["sha256"] for run in got["runs"]], [digest] * 3)
        self.assertTrue(got["identical bytes"])
        used = got["processor-hours of all runs"]
        rest = stored("benchmark.json")["forecast in processor-hours"]["parts"]
        later = sum(v for name, v in rest.items() if not name.startswith("stage 1"))
        self.assertLessEqual(used + later, T.CEILING_HOURS)

    def test_the_analysis_is_that_of_the_map(self) -> None:
        got = json.loads(json.dumps(T.analysis(stored("map.json"))))
        self.assertEqual(got, stored("analysis.json"))

    def test_a_result_file_is_not_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "map.json"
            T.written(path, {"a": 1})
            self.assertRaises(FileExistsError, T.written, path, {"a": 2})

    @unittest.skipUnless(FULL, "MAAOS_T15_FULL=1: the whole map, 15 minutes of processor time")
    def test_the_whole_map_regenerates(self) -> None:
        self.assertEqual(json.loads(json.dumps(T.calibration_map(workers=3))), stored("map.json"))


if __name__ == "__main__":
    unittest.main()
