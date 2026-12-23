"""T14 S3a: the evaluation (`tests.t14_eval`; ADR T14, decisions 6 and 8, "Gate G-H").

The independent sides: every assignment of signs written out for the paired test, the closed
Bonferroni test for Holm's procedure, one unit drawn at a time for the bootstrap, and
`pomdp.repair.held_out` for the test verdict. The items are read on constructed facts (`World`), the
relations to the truth on development data (G0, G1, Jam, Wedge). No test opens a validation or a
final set."""
from __future__ import annotations

import ast
import copy
import dataclasses
import itertools
import json
import math
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple
from unittest import mock

from pomdp import candidates as K
from pomdp import hybrid as H
from pomdp import patch as P
from pomdp import score as S
from pomdp.fit import fit_parameters
from pomdp.generation import accept, canonical_key
from pomdp.patch import LOAD_STAMP
from pomdp.repair import held_out as repair_held_out
from shared.versioning import ModelVersion
from tests import t12_corpus as C
from tests import t13_data as D
from tests import t13_eval as E
from tests import t14_eval as T
from tests.t13_injections import removals
from tests.test_t14_proposals import as_text, as_written
from tests.test_t14_search import Writer, always, written_back

Json = Dict[str, Any]
Key = Tuple[str, str, str, int]                       # arm, start, unit, size
SEARCH = ("pomdp.hybrid", "pomdp.score", "pomdp.candidates", "pomdp.learn")
HALF, FIVE = Fraction(1, 2), Fraction(1, 20)


# ── the statistics ──────────────────────────────────────────────────────────────────────────
def by_hand(d: Sequence[int]) -> Fraction:
    """Every assignment of signs, written out."""
    units = [x for x in d if x]
    signs = list(itertools.product((1, -1), repeat=len(units)))
    reached = sum(abs(sum(s * x for s, x in zip(row, units))) >= abs(sum(units)) for row in signs)
    return Fraction(reached, len(signs))


def closed_test(p: Mapping[Any, Fraction], level: Fraction) -> FrozenSet[Any]:
    """Holm's procedure by its definition as a closed test: a hypothesis is rejected when Bonferroni
    rejects every intersection that holds it."""
    sets = [s for n in range(1, len(p) + 1) for s in itertools.combinations(p, n)]
    return frozenset(k for k in p if all(min(p[j] for j in s) * len(s) <= level
                                         for s in sets if k in s))


def naive_interval(units: Sequence[Tuple[int, int]]) -> Optional[List[float]]:
    """The percentile interval again, one unit drawn at a time, with a generator of its own."""
    rng, values = random.Random(14), []
    for _ in range(10_000):
        drawn = [units[i] for i in rng.choices(range(len(units)), k=len(units))]
        if sum(y for _, y in drawn):
            values.append(sum(x for x, _ in drawn) / sum(y for _, y in drawn))
    values.sort()
    n = len(values)
    return [round(values[int(0.025 * n)], 6), round(values[math.ceil(0.975 * n) - 1], 6)] if n \
        else None


def difference(d: Sequence[int], runs: int = 4) -> T.Difference:
    return T.Difference({f"u{i:02d}": x for i, x in enumerate(d)},
                        {f"u{i:02d}": runs for i in range(len(d))})


def clause(d: Sequence[int], incomplete: int = 0, runs: int = 4) -> T.Pairs:
    x = difference(d, runs)
    return T.Pairs(x, x, incomplete)


def few(test: unittest.TestCase) -> None:
    """Two hundred of the resamples: enough where a test does not read an interval."""
    whole = T._resamples
    patcher = mock.patch.object(T, "_resamples", lambda n: whole(n)[:200])
    patcher.start()
    test.addCleanup(patcher.stop)


class TestStatistics(unittest.TestCase):

    def test_p_against_every_assignment_of_signs(self) -> None:
        rng = random.Random(1401)
        seen: Set[int] = set()
        for i in range(120):
            m = i % 13
            d = [rng.choice((-1, 1)) * rng.choice((1, 1, 2, 3, 7)) for _ in range(m)]
            d += [0] * rng.randrange(4)
            rng.shuffle(d)
            seen.add(m)
            p = T.sign_flip_p(d)
            self.assertIsInstance(p, Fraction)
            self.assertEqual(p, by_hand(d), d)
            self.assertEqual(p, T.sign_flip_p([-x for x in reversed(d)]))
        self.assertEqual(seen, set(range(13)))

    def test_p_by_hand(self) -> None:
        for d, p in (((1,) * 7, Fraction(2, 128)), ((-1,) * 8, Fraction(2, 256)), ((), 1),
                     ((0, 0, 0), 1), ((1, -1), 1), ((3, 1), HALF), ((3, -1), 1), ((5,), 1),
                     ((1,) * 6 + (-6,), 1), ((2, 1, 1), Fraction(1, 4)),
                     # sums of 1, 1, 1, -1 of at least 2: all but the six with two of each sign
                     ((1, 1, 1, -1), Fraction(10, 16)), ((1,) * 20, Fraction(2, 2 ** 20))):
            self.assertEqual(T.sign_flip_p(d), p, d)

    def test_the_direction_is_the_sign_of_what_is_tested(self) -> None:
        """Better needs a positive sum, worse a negative one, and either a p at or below the level;
        also where most units point the other way."""
        few(self)
        rng = random.Random(1402)
        cases = [[1] * 7 + [-10] * 6, [-1] * 7 + [10] * 6, [1] * 9 + [-3] * 3]
        cases += [[rng.choice((-6, -4, -1, 0, 1, 1, 2)) for _ in range(rng.randrange(1, 14))]
                  for _ in range(150)]
        cases += [[rng.choice((5, 1, -1)) for _ in range(12)] for _ in range(50)]
        found: Set[Tuple[str, bool]] = set()
        for d in cases:
            x = T.judge_family({"one": clause(d)})["one"]
            total, against = sum(d), sum(v > 0 for v in d) - sum(v < 0 for v in d)
            self.assertEqual(x["delta"], round(total / (4 * len(d)), 6))
            self.assertEqual(x["verdict"], T.NOT_SEPARATED if by_hand(d) > FIVE else
                             T.BETTER if total > 0 else T.WORSE)
            if x["verdict"] != T.NOT_SEPARATED:
                self.assertNotEqual(total, 0)
                self.assertEqual(x["verdict"] == T.BETTER, x["delta"] > 0)
            found.add((x["verdict"], total * against < 0))
        self.assertEqual(found, {(v, b) for v in (T.BETTER, T.WORSE, T.NOT_SEPARATED)
                                 for b in (True, False)})

    def test_holm_is_the_closed_test(self) -> None:
        rng = random.Random(1403)
        values = [Fraction(1, n) for n in (20, 40, 60, 80, 100, 120, 121, 128, 256, 2)]
        sizes, ties = set(), 0
        for _ in range(400):
            p = {f"h{i}": rng.choice(values) for i in range(rng.randrange(0, 7))}
            rejected = T.holm(p)
            self.assertEqual(rejected, closed_test(p, FIVE), p)
            keys = list(p)
            rng.shuffle(keys)
            self.assertEqual(rejected, T.holm({k: p[k] for k in keys}))
            self.assertEqual(len({k in rejected for k in p if p[k] == min(p.values())}), bool(p))
            sizes.add(len(rejected))
            ties += len(set(p.values())) < len(p)
        self.assertEqual(sizes, set(range(7)))
        self.assertGreater(ties, 50)
        # an exact rational: 1/40 of two is at the level, a little more is above it
        self.assertEqual(T.holm({"a": Fraction(1, 40), "b": Fraction(1)}), {"a"})
        self.assertEqual(T.holm({"a": Fraction(1, 40) + Fraction(1, 10 ** 30), "b": Fraction(1)}),
                         frozenset())

    def test_the_intervals(self) -> None:
        self.assertEqual((T.RESAMPLES, T.SEED), (10_000, 14))
        self.assertEqual(len(T._resamples(3)), 10_000)
        for units in ([(9, 10), (1, 2), (4, 4)], [(3, 4), (0, 0), (2, 5), (0, 0)], [(0, 5)] * 4,
                      [(i % 3, 3) for i in range(20)]):
            self.assertEqual(T._ends_shown(T.ratio_interval(units)), naive_interval(units))
        self.assertIsNone(T.ratio_interval([(0, 0)] * 3))
        d, runs = {"b": -2, "a": 1, "c": 0, "e": 3}, {"e": 4, "c": 4, "b": 6, "a": 2}
        ends = T.delta_interval(d, runs)
        self.assertEqual(T._ends_shown(ends), naive_interval([(1, 2), (-2, 6), (0, 4), (3, 4)]))
        assert ends is not None
        self.assertLess(ends[0], 0)
        self.assertIsInstance(ends[0], Fraction)


# ── the families ────────────────────────────────────────────────────────────────────────────
class TestFamilies(unittest.TestCase):

    def setUp(self) -> None:
        few(self)

    def verdicts(self, family: Mapping[Any, T.Pairs]) -> List[str]:
        return [x["verdict"] for x in T.judge_family(family).values()]

    def test_what_a_first_rejection_needs(self) -> None:
        """The ADR's seven units in the primary family and eight in the secondary one."""
        self.assertEqual((T.units_needed(2), T.units_needed(6)), (7, 8))
        for clauses, m in ((2, 7), (6, 8)):
            others = {i: clause([0] * 10) for i in range(clauses - 1)}
            for units, verdict in ((m, T.BETTER), (m - 1, T.NOT_SEPARATED)):
                x = T.judge_family({"x": clause([1] * units), **others})["x"]
                self.assertEqual((x["verdict"], x["units that differ"]), (verdict, units))
                self.assertEqual("words" in x, verdict == T.NOT_SEPARATED)
            self.assertEqual(x["words"], (
                f"units that differ: {m - 1}; a first rejection in this family needs at least {m}: "
                f"not separated by construction"))
        # enough units that point both ways: not separated, and not by construction
        self.assertNotIn("words", T.judge_family({"x": clause([1, -1] * 5)})["x"])
        # after a rejection the second clause meets 0.05: six units can be enough
        x = T.judge_family({"a": clause([1] * 9), "b": clause([1] * 6)})
        self.assertEqual([y["verdict"] for y in x.values()], [T.BETTER] * 2)
        x = T.judge_family({"a": clause([1] * 9), "b": clause([1] * 5 + [-1])})
        self.assertTrue(x["b"]["words"].endswith("needs at least 7"))

    def test_a_clause_without_a_run_leaves_its_family(self) -> None:
        """Seven units pass 0.05/3 and not 0.05/6."""
        seven = clause([1] * 7)
        empty = clause([0] * 7, runs=0)
        full = {i: clause([0] * 7) for i in range(5)}
        self.assertEqual(self.verdicts({"x": seven, **full})[0], T.NOT_SEPARATED)
        left = {**{i: full[i] for i in range(2)}, **{i: empty for i in range(2, 5)}}
        self.assertEqual(self.verdicts({"x": seven, **left}),
                         [T.BETTER, *[T.NOT_SEPARATED] * 2, *[T.NO_CASE] * 3])
        self.assertEqual(self.verdicts({i: empty for i in range(3)}), [T.NO_CASE] * 3)

    def test_a_clause_that_is_not_evaluated_stays_with_p_1(self) -> None:
        """It gets no verdict however small its p, and the others are corrected as if it were
        there."""
        seven, held = clause([1] * 7), clause([1] * 12, incomplete=1)
        quiet = {i: clause([0] * 7) for i in range(2)}
        x = T.judge_family({"x": seven, **quiet, **{i: held for i in range(2, 5)}})
        self.assertEqual([y["verdict"] for y in x.values()],
                         [*[T.NOT_SEPARATED] * 3, *[T.NOT_EVALUATED] * 3])
        self.assertEqual(x[2]["p exact"], "1/2048")
        self.assertEqual(x[2]["incomplete pairs"], 1)
        self.assertEqual(x["x"]["clauses in the family"], 6)
        # as the only other clause it leaves the level of the first at 0.05/2
        self.assertEqual(self.verdicts({"x": clause([1] * 6), "y": held})[0], T.NOT_SEPARATED)
        self.assertEqual(self.verdicts({"x": clause([1] * 6)})[0], T.BETTER)


# ── constructed facts ───────────────────────────────────────────────────────────────────────
X, Y = ("dependency", "N/outcome", "x(a)"), ("dependency", "N/outcome", "y(a)")
TRUE, ONE, TWO = E.Start("true", E.NULL, None), E.Start("one", E.NEW, X), E.Start("two", E.NEW, X)
OLD = E.Start("old", E.KNOWN, X)
STARTS = {s.id: s for s in (TRUE, ONE, TWO, OLD)}
UNITS = tuple(f"u{i}" for i in range(10))
LLM_ARMS = ("L", "LS", "H", "HT")


def fact(arm: str, start: E.Start, unit: str, size: int, **more: Any) -> E.Facts:
    """A perfect run but for what is given; the target of `two` is not identifiable."""
    target = start.target is not None
    members = () if not target else (X,) if start is not TWO else (X, Y)
    base: Json = dict(
        start=start.id, unit=unit, evidence=f"stream {unit}", size=size, arm=arm, changed=target,
        written_back=True if target else None, members=members,
        in_class=True if target else None, new_in_class=True if target else None, said=None,
        added=int(target), added_true=int(target), removed_true=0, family=True, priors=True,
        error=0.0, held=E.HeldOut(0, -5.0), start_held=E.HeldOut(3 if target else 0, -5.0),
        labels=None)
    return E.Facts(**{**base, **more})


class World:
    """A set of ten units with the starts `true`, `one` and `two` at 20 and 100 episodes, `true` at
    500 and `old` at 100, in every arm: perfect runs, one valid first answer for the four LLM arms
    of each start, and twenty accepted decisions at 100 that are no worse. A test spoils it."""

    def __init__(self, name: str = "A") -> None:
        self.name = name
        self.runs: Dict[Key, T.Run] = {}
        self.requests: List[T.Request] = []
        for unit, arm in itertools.product(UNITS, T.ARMS):
            for start, sizes in ((TRUE, (20, 100, 500)), (ONE, (20, 100)), (TWO, (20, 100)),
                                 (OLD, (100,))):
                for n in sizes:
                    self.runs[arm, start.id, unit, n] = T.Run(
                        fact(arm, start, unit, n), start, rounds=int(arm != "S"), end="tests quiet",
                        quiet_at_end=None if arm == "S" else True)
                    if arm != "S":
                        self.requests.append(self.request(arm, start, unit, n))
        self.decisions = [self.decision(i) for i in range(20)]
        self.first_patches: List[T.FirstPatch] = []
        self.ties: List[T.Tie] = []

    @staticmethod
    def request(arm: str, start: E.Start, unit: str, n: int, **more: Any) -> T.Request:
        base: Json = dict(
            arm=arm, start=start.id, role=start.role, unit=unit, evidence=f"stream {unit}", size=n,
            round=1, revise=False, sha256=f"{start.id}-{unit}-{n}", sample=UNITS.index(unit),
            answered=True, valid=True, no_repair=False, tokens_in=100, tokens_out=10, seconds=1.5)
        return T.Request(**{**base, **more})

    @staticmethod
    def decision(i: int, **more: Any) -> T.Decision:
        unit = UNITS[i % 10]
        base: Json = dict(role=E.NEW, unit=unit, evidence=f"stream {unit}", size=100,
                          before=f"m{i}", after=f"n{i}", accepted=True, no_worse=True)
        return T.Decision(**{**base, **more})

    def spoil(self, arm: str, start: E.Start, n: int, units: int = 1, incomplete: str = "",
              **more: Any) -> "World":
        """The runs of the first `units` units get other facts, or a later request without an
        answer."""
        for unit in UNITS[:units]:
            r = self.runs[arm, start.id, unit, n]
            self.runs[arm, start.id, unit, n] = dataclasses.replace(
                r, facts=dataclasses.replace(r.facts, **more), incomplete=incomplete or None)
            if incomplete:
                self.requests.append(self.request(
                    arm, start, unit, n, round=2, sha256=f"{arm}-{start.id}-{unit}-{n}-2",
                    answered=False, valid=False, calls=3))
        return self

    def answers(self, invalid: int, start: E.Start = ONE, n: int = 100, **more: Any) -> "World":
        """The first answers of that start hold nothing valid in the first `invalid` units."""
        bad = {f"{start.id}-{u}-{n}" for u in UNITS[:invalid]}
        self.requests = [dataclasses.replace(q, **{"valid": False, **more})
                         if q.sha256 in bad else q for q in self.requests]
        return self

    def found(self, **more: Any) -> T.Found:
        base: Json = dict(
            name=self.name, unit="stream", units=UNITS,
            registered=frozenset((s, f"stream {u}", n) for s in ("true", "one", "two")
                                 for u in UNITS for n in (20, 100)),
            runs=tuple(self.runs.values()), requests=tuple(self.requests),
            decisions=tuple(self.decisions), first_patches=tuple(self.first_patches),
            ties=tuple(self.ties), known={"old": ("W4",)},
            oracle={(f"stream {u}", n): E.HeldOut(0, -4.0) for u in UNITS for n in (20, 100, 500)})
        return T.Found(**{**base, **more})


def primary(world: World, units: int = 8, arm: str = "S") -> World:
    """Item 8 reads better: S misses `one` at 20 episodes in so many units (worse: H does)."""
    return world.spoil(arm, ONE, 20, units, family=False)


GIVEN = {i: T.MET for i in T.GIVEN}


class Items(unittest.TestCase):

    def setUp(self) -> None:
        few(self)

    def gate(self, a: World, b: World, given: Mapping[str, str] = GIVEN) -> Json:
        return T.gate({"A": a.found(), "B": b.found()}, given)

    def verdicts(self, gate: Json) -> Dict[str, str]:
        return {i: x["verdict"] for i, x in {**gate["items"], **gate["secondary"]}.items()}


class TestThresholdItems(Items):

    def test_a_world_where_the_gate_is_met(self) -> None:
        x = self.gate(primary(World()), World("B"))
        self.assertEqual(x["verdict"], T.MET)
        self.assertEqual(x["incomplete mandatory runs"],
                         {"count": 0, "reasons": {"A": {}, "B": {}}})
        self.assertEqual(self.verdicts(x), {
            **GIVEN, "5": T.MET, "6": T.MET, "11": T.MET, "8": T.MET, "7": T.MISSED,
            "9": T.MISSED, "10": T.MISSED})
        self.assertEqual(x["items"]["8"]["shown on"], ["A"])
        self.assertEqual(set(x["items"]), {"1", "2", "3", "4", "5", "6", "8", "11"})
        # each request once: 6 starts and sizes in ten units, not four times as many
        for name, size in (("5", 60), ("6", 20), ("11", 20)):
            for c in x["items"][name]["clauses"].values():
                self.assertEqual(c["denominator"], size)

    def test_each_part_of_the_gate_is_needed(self) -> None:
        def a() -> World:
            return primary(World())
        for item in T.GIVEN:
            x = self.gate(a(), World("B"), {**GIVEN, item: T.MISSED})
            self.assertEqual((x["verdict"], self.verdicts(x)[item]), (T.MISSED, T.MISSED))
        worse = World("B")
        worse.decisions = [worse.decision(i, no_worse=i > 1) for i in range(20)]
        for item, b in (("5", World("B").answers(10).answers(3, TWO)), ("6", worse),
                        ("8", primary(World("B"), arm="H")),
                        ("11", World("B").spoil("H", TRUE, 20, 2, family=False))):
            x = self.gate(a(), b)
            self.assertEqual([i for i, v in self.verdicts(x).items() if v == T.MISSED
                              and i not in T.SECONDARY], [item])
            self.assertEqual(x["verdict"], T.MISSED)
        self.assertEqual(self.gate(World(), World("B"))["verdict"], T.MISSED)

    def test_item_5(self) -> None:
        """48 of 60 is 0.80, met exactly; on the point estimate, not on the interval."""
        x = T.item_5(World().answers(10).answers(2, TWO).found())
        self.assertEqual((x["numerator"], x["denominator"], x["value"], x["verdict"]),
                         (48, 60, 0.8, T.MET))
        self.assertEqual((x["words"], x["threshold"], x["unit"]),
                         (E.NOT_SEPARATED, "4/5", "stream"))
        x = T.item_5(World().answers(10).answers(3, TWO).found())
        self.assertEqual((x["numerator"], x["verdict"]), (47, T.MISSED))
        # "no repair" is valid, also where the answer holds nothing else
        self.assertEqual(T.item_5(World().answers(10, no_repair=True).found())["numerator"], 60)
        # the known cases and the sizes that are not mandatory count nothing
        x = T.item_5(World().answers(10, OLD).answers(10, TRUE, 500).found())
        self.assertEqual((x["numerator"], x["denominator"]), (60, 60))
        # the requests of later rounds count, a revise request does not
        w = World()
        w.requests += [w.request("H", ONE, "u0", 100, round=2, sha256="later", valid=False),
                       w.request("H", ONE, "u0", 100, round=2, sha256="again", revise=True),
                       w.request("HT", ONE, "u0", 100, round=2, sha256="later", valid=False)]
        x = T.item_5(w.found())
        self.assertEqual((x["numerator"], x["denominator"]), (60, 61))
        # equal text with another sample number is another request
        w.requests.append(w.request("HT", ONE, "u1", 100, round=3, sha256="later", sample=1))
        self.assertEqual(T.item_5(w.found())["denominator"], 62)
        # one request that says two things is refused
        w.requests.append(w.request("L", ONE, "u0", 100, round=2, sha256="later", valid=True))
        with self.assertRaises(ValueError):
            T.item_5(w.found())

    def test_a_first_request_without_an_answer_is_not_valid(self) -> None:
        w = World().spoil("H", ONE, 20, 1, incomplete="cap")
        x = T.item_5(w.found())
        self.assertEqual((x["numerator"], x["denominator"]), (60, 61))
        # as when the first request of all four arms has none
        w = World()
        w.answers(1, ONE, 100, answered=False)
        w.runs = {k: dataclasses.replace(r, incomplete="cap")
                  if k[1:] == ("one", "u0", 100) and k[0] != "S" else r for k, r in w.runs.items()}
        x = T.item_5(w.found())
        self.assertEqual((x["numerator"], x["denominator"]), (59, 60))

    def test_item_6(self) -> None:
        w = World()
        w.decisions = [w.decision(i, no_worse=i > 0) for i in range(20)]
        x = T.item_6(w.found())
        self.assertEqual((x["numerator"], x["denominator"], x["verdict"], x["words"]),
                         (19, 20, T.MET, E.NOT_SEPARATED))
        # refused, at another size, of a known case, or the same triple of another arm: not counted
        more = [w.decision(1), w.decision(2, role=E.NULL), w.decision(30, accepted=False,
                                                                     no_worse=False),
                w.decision(31, size=20, no_worse=False), w.decision(32, size=500, no_worse=False),
                w.decision(33, role=E.KNOWN, no_worse=False)]
        w.decisions += more
        self.assertEqual(T.item_6(w.found()), x)
        # the same documents on other evidence are another decision, also of a null start
        w.decisions += [w.decision(2, evidence="stream u5", unit="u5"),
                        w.decision(40, role=E.NULL, no_worse=False)]
        x = T.item_6(w.found())
        self.assertEqual((x["numerator"], x["denominator"], x["verdict"]), (20, 22, T.MISSED))
        w.decisions.append(w.decision(1, no_worse=False))
        with self.assertRaises(ValueError):
            T.item_6(w.found())

    def test_a_decision_that_two_runs_judge_differently(self) -> None:
        """Amendment 2: accepted when the order accepts it in one run, counted once, and the number
        of such decisions beside the item per size; whichever run comes first."""
        for first in (True, False):
            for good in (True, False):
                w = World()
                w.decisions += [w.decision(60, accepted=a, role=r, no_worse=good) for a, r in (
                    (first, E.NEW), (not first, E.NULL), (first, E.NEW))]
                w.decisions += [w.decision(61, accepted=a, size=20) for a in (first, not first)]
                # both runs refuse it; and an acceptance in the run of a known case alone
                w.decisions += [w.decision(62, accepted=False)] * 2
                w.decisions += [w.decision(63, accepted=a, role=E.NEW if not a else E.KNOWN)
                                for a in (first, not first)]
                found = w.found()
                x = T.item_6(found)
                self.assertEqual((x["numerator"], x["denominator"]), (20 + good, 21))
                self.assertEqual(x[T.DIFFER], {"20": 1, "100": 1, "500": 0})
                table = T.decision_table(found)
                self.assertEqual({n: y[T.DIFFER] for n, y in table.items()}, x[T.DIFFER])
                self.assertEqual([table["100"][k]["of"] for k in (
                    "accepted, no worse", "refused, no worse")], [21, 2])
                self.assertEqual([table["20"][k]["of"] for k in (
                    "accepted, no worse", "refused, no worse")], [1, 0])
        self.assertEqual(T.item_6(World().found())[T.DIFFER], {"20": 0, "100": 0, "500": 0})
        # the test verdict and the unit are functions of the triple
        for more in ({"no_worse": False}, {"unit": "u5"}):
            w = World()
            w.decisions.append(w.decision(1, accepted=False, **more))
            with self.assertRaises(ValueError):
                T.item_6(w.found())
            with self.assertRaises(ValueError):
                T.decision_table(w.found())

    def test_item_6_without_a_case(self) -> None:
        empty, other = World("B"), World("B")
        empty.decisions = [empty.decision(0, accepted=False)]
        x = self.gate(primary(World()), empty)
        self.assertEqual(x["items"]["6"]["clauses"]["B"]["verdict"], T.NO_CASE)
        self.assertEqual((x["items"]["6"]["verdict"], x["verdict"]), (T.MET, T.MET))
        none = primary(World())
        none.decisions = []
        x = self.gate(none, empty)
        self.assertEqual((x["items"]["6"]["verdict"], x["verdict"]), (T.MISSED, T.MISSED))
        x = self.gate(none, other)
        self.assertEqual(x["verdict"], T.MET)
        other.decisions = [other.decision(i, no_worse=i > 1) for i in range(20)]
        self.assertEqual(self.gate(none, other)["items"]["6"]["verdict"], T.MISSED)
        # an incomplete run at 100 episodes is a case, and it is worse
        x = T.item_6(empty.spoil("HT", ONE, 100, 2, incomplete="cap").found())
        self.assertEqual((x["numerator"], x["denominator"], x["verdict"]), (0, 2, T.MISSED))

    def test_item_11(self) -> None:
        """One false change in 20 null runs is 0.05, met exactly; the other arms, sizes and starts
        do not enter."""
        w = World().spoil("H", TRUE, 20, 1, family=False)
        x = T.item_11(w.found())
        self.assertEqual((x["numerator"], x["denominator"], x["value"], x["verdict"]),
                         (1, 20, 0.05, T.MET))
        for arm in ("S", "L", "LS", "HT"):
            w.spoil(arm, TRUE, 100, 10, family=False)
        w.spoil("H", TRUE, 500, 10, family=False).spoil("H", ONE, 100, 10, family=False)
        w.spoil("H", OLD, 100, 10, family=False)
        self.assertEqual(T.item_11(w.found()), x)
        w.spoil("H", TRUE, 100, 1, incomplete="cap")
        x = T.item_11(w.found())
        self.assertEqual((x["numerator"], x["verdict"]), (2, T.MISSED))
        # only item 6 leaves the decision to the other set
        b = World("B")
        b.runs = {k: r for k, r in b.runs.items() if k[1] != "true"}
        b.requests = [q for q in b.requests if q.start != "true"]
        found = b.found(registered=frozenset(r.key for r in b.runs.values() if r.mandatory))
        x = T.gate({"A": primary(World()).found(), "B": found}, GIVEN)
        self.assertEqual(x["items"]["11"]["clauses"]["B"]["verdict"], T.NO_CASE)
        self.assertEqual((x["items"]["11"]["verdict"], x["verdict"]), (T.MISSED, T.MISSED))


class TestPairedItems(Items):

    def test_each_comparison(self) -> None:
        """The arm that is named first is better when only the second one misses; the property and
        the runs that count are the item's own."""
        for item, x, y in (("7", "LS", "L"), ("8", "H", "S"), ("9", "H", "LS"), ("10", "HT", "H")):
            for arm, verdict in ((y, T.BETTER), (x, T.WORSE)):
                miss = {"written_back": False} if item == "10" else {"family": False}
                w = World().spoil(arm, TWO, 20, 5, **miss).spoil(arm, TWO, 100, 9, **miss)
                got = {**self.gate(w, World("B"))["items"],
                       **self.gate(w, World("B"))["secondary"]}[item]
                a, b = got["clauses"]["A"], got["clauses"]["B"]
                runs = 20 if item == "10" else 40
                self.assertEqual((a["verdict"], a["runs"], a["units that differ"]),
                                 (verdict, runs, 9))
                self.assertEqual((abs(a["difference of counts"]), a["p exact"]), (14, "1/256"))
                self.assertEqual(abs(a["delta"]), round(14 / runs, 6))
                self.assertEqual((b["verdict"], b["p exact"]), (T.NOT_SEPARATED, "1"))
                self.assertEqual(got["shown on"], ["A"] if verdict == T.BETTER else [])
                self.assertEqual(got["verdict"], T.MET if verdict == T.BETTER else T.MISSED)

    def test_the_runs_that_do_not_count(self) -> None:
        """Null starts and known cases in no paired item, an identifiable target not in item 10, and
        what is written back only there."""
        w = World().spoil("H", TRUE, 20, 10, family=False).spoil("H", OLD, 100, 10, family=False)
        w.spoil("H", ONE, 100, 10, written_back=False)
        base, got = self.gate(World(), World("B")), self.gate(w, World("B"))
        self.assertEqual(got["secondary"], base["secondary"])
        self.assertEqual(got["items"]["8"], base["items"]["8"])

    def test_better_on_one_set_and_worse_on_the_other(self) -> None:
        x = self.gate(primary(World()), primary(World("B"), arm="H"))["items"]["8"]
        self.assertEqual([c["verdict"] for c in x["clauses"].values()], [T.BETTER, T.WORSE])
        self.assertEqual((x["verdict"], x["shown on"]), (T.MISSED, ["A"]))
        x = self.gate(primary(World()), primary(World("B")))["items"]["8"]
        self.assertEqual((x["verdict"], x["shown on"]), (T.MET, ["A", "B"]))

    def test_the_families_do_not_touch_each_other(self) -> None:
        """Seven units: enough for the first clause of two, not of six or of eight."""
        w = primary(World(), 7)
        x = self.gate(w, World("B"))
        self.assertEqual(x["items"]["8"]["verdict"], T.MET)
        self.assertEqual(x["items"]["8"]["clauses"]["A"]["clauses in the family"], 2)
        before = x["secondary"]
        w.spoil("L", ONE, 20, 7, family=False)
        y = self.gate(w, World("B"))
        self.assertEqual(y["items"]["8"], x["items"]["8"])
        self.assertEqual(y["secondary"]["7"]["clauses"]["A"]["verdict"], T.NOT_SEPARATED)
        self.assertEqual(y["secondary"]["9"], before["9"])
        w.spoil("L", ONE, 20, 8, family=False)
        z = self.gate(w, World("B"))
        self.assertEqual(z["secondary"]["7"]["clauses"]["A"]["verdict"], T.BETTER)
        self.assertEqual(z["secondary"]["7"]["clauses"]["A"]["clauses in the family"], 6)
        self.assertEqual((z["items"]["8"], z["verdict"]), (x["items"]["8"], x["verdict"]))

    def test_item_10_without_a_case(self) -> None:
        """Every target identifiable: its two clauses leave the family of the others."""
        def all_known(w: World) -> World:
            for arm, n in itertools.product(T.ARMS, (20, 100)):
                w.spoil(arm, TWO, n, 10, members=(X,))
            return w
        x = self.gate(all_known(World().spoil("L", ONE, 20, 8, family=False)),
                      all_known(World("B")))["secondary"]
        self.assertEqual([c["verdict"] for c in x["10"]["clauses"].values()], [T.NO_CASE] * 2)
        self.assertIsNone(x["10"]["clauses"]["A"]["delta"])
        self.assertEqual((x["10"]["verdict"], x["7"]["verdict"]), (T.MISSED, T.MET))
        self.assertEqual(x["7"]["clauses"]["A"]["clauses in the family"], 4)


class TestIncompleteRuns(Items):

    HOLDS = {"L": {"7"}, "LS": {"7", "9"}, "H": {"8", "9", "10"}, "HT": {"10"}}

    def test_one_incomplete_run_anywhere(self) -> None:
        """In every LLM arm, on every mandatory start and size, on either set: the gate is not met,
        and exactly the clauses that hold the run are not evaluated."""
        whole = self.gate(primary(World()), primary(World("B")))
        self.assertEqual(whole["verdict"], T.MET)
        cases = list(itertools.product(LLM_ARMS, (TRUE, ONE, TWO), (20, 100), "AB"))
        for arm, start, n, name in cases:
            with self.subTest(arm=arm, start=start.id, size=n, set=name):
                worlds = {s: primary(World(s)) for s in "AB"}
                worlds[name].spoil(arm, start, n, 1, incomplete="cap")
                x = self.gate(worlds["A"], worlds["B"])
                self.assertEqual(x["verdict"], T.MISSED)
                self.assertEqual(x["incomplete mandatory runs"]["count"], 1)
                self.assertEqual(x["incomplete mandatory runs"]["reasons"][name], {"cap": 1})
                paired = {**x["secondary"], "8": x["items"]["8"]}
                held = {(i, s) for i, y in paired.items() for s, c in y["clauses"].items()
                        if c["verdict"] == T.NOT_EVALUATED}
                expected = self.HOLDS[arm] if start.role == E.NEW else set()
                if start is ONE:
                    expected = expected - {"10"}
                self.assertEqual(held, {(i, name) for i in expected})
                for i, y in paired.items():
                    self.assertEqual(y["verdict"] == T.NO_VERDICT, i in expected, i)
                six = x["items"]["6"]["clauses"][name]
                self.assertEqual((six["numerator"], six["denominator"]),
                                 (20, 21) if n == 100 else (20, 20))
                eleven = x["items"]["11"]["clauses"][name]
                self.assertEqual(eleven["numerator"], int(arm == "H" and start is TRUE))
                self.assertEqual(x["items"]["5"]["clauses"][name]["denominator"], 61)

    def test_the_accounting_of_a_pair(self) -> None:
        """-1 in the unit's d in whichever arm the run is, even where the arm named first would be
        the better one; the completed pairs alone are beside it."""
        for arm in ("LS", "L"):
            w = World().spoil("L", ONE, 100, 9, family=False).spoil(arm, ONE, 100, 1,
                                                                    incomplete="cap")
            x = self.gate(w, World("B"))["secondary"]["7"]
            a = x["clauses"]["A"]
            self.assertEqual((a["verdict"], a["difference of counts"], a["runs"],
                              a["units that differ"], a["incomplete pairs"]),
                             (T.NOT_EVALUATED, 7, 40, 9, 1))
            self.assertEqual(a["p"], round(float(by_hand([-1] + [1] * 8)), 6))
            done = a["completed pairs alone"]
            self.assertEqual((done["difference of counts"], done["runs"], done["p exact"]),
                             (8, 39, "1/128"))
            self.assertNotIn("verdict", done)
            self.assertNotIn("words", a)
            self.assertEqual((x["verdict"], x["shown on"]), (T.NO_VERDICT, []))

    def test_an_item_with_a_clause_that_is_better_has_no_verdict_either(self) -> None:
        x = self.gate(primary(World()), World("B").spoil("H", ONE, 20, 1, incomplete="cap"))
        self.assertEqual([c["verdict"] for c in x["items"]["8"]["clauses"].values()],
                         [T.BETTER, T.NOT_EVALUATED])
        self.assertEqual((x["items"]["8"]["verdict"], x["verdict"]), (T.NO_VERDICT, T.MISSED))

    def test_a_run_that_is_not_mandatory(self) -> None:
        """An incomplete run at 500 episodes or of a known case changes nothing of the gate."""
        base = self.gate(primary(World()), World("B"))
        w = primary(World()).spoil("H", TRUE, 500, 3, incomplete="cap")
        w.spoil("L", OLD, 100, 3, incomplete="cap")
        self.assertEqual(self.gate(w, World("B")), base)

    def test_the_reasons_are_counted(self) -> None:
        w = World().spoil("H", ONE, 20, 2, incomplete="cap")
        w.spoil("L", TRUE, 100, 3, incomplete="transport error")
        x = self.gate(w, World("B"))["incomplete mandatory runs"]
        self.assertEqual(x, {"count": 5, "reasons": {
            "A": {"cap": 2, "transport error": 3}, "B": {}}})


class TestRefusedFacts(Items):

    def test_the_facts_of_a_set(self) -> None:
        def without(key: Key) -> World:
            w = World()
            del w.runs[key]
            w.requests = [q for q in w.requests if (q.arm, q.start, q.unit, q.size) != key]
            return w
        World().found()
        # a missing partner is an error for every arm, and so is a run that is not registered
        for arm in T.ARMS:
            with self.assertRaisesRegex(ValueError, f"arm {arm} has not the registered"):
                without((arm, "one", "u3", 20)).found()
        with self.assertRaisesRegex(ValueError, "0 missing, 1 not registered"):
            w = World()
            w.found(registered=w.found().registered - {("one", "stream u3", 20)})
        w = World()
        for change, words in (
                ({"runs": (*w.runs.values(), w.runs["S", "one", "u0", 20])}, "given twice"),
                ({"units": UNITS[:9]}, "unknown unit"),
                ({"requests": w.requests[1:]}, "with a first request"),
                ({"requests": [*w.requests, w.request("S", ONE, "u0", 20)]}, "LLM arms"),
                ({"requests": [*w.requests, w.request("H", ONE, "u0", 500)]}, "of no run"),
                ({"requests": [*w.requests, w.request("H", ONE, "u0", 20, role=E.NULL)]},
                 "of no run"),
                ({"requests": w.answers(1, answered=False).requests}, "incomplete ones"),
                ({"arms": LLM_ARMS}, "not named right")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                World().found(**{k: tuple(v) for k, v in change.items()})
        w = World()
        key = ("H", "one", "u0", 20)
        w.runs[key] = dataclasses.replace(w.runs[key], incomplete="cap")
        with self.assertRaisesRegex(ValueError, "incomplete ones"):
            w.found()
        # the exploratory runs of two arms are paired as well
        with self.assertRaisesRegex(ValueError, "not on the same runs"):
            T.exploratory(without(("HT", "true", "u3", 500)).found())

    def test_the_gate_is_judged_on_a_and_b_alone(self) -> None:
        a, b = World().found(), World("B").found()
        for sets in ({"A": a}, {"A": b, "B": a}, {"A": a, "C": b}):
            with self.assertRaises(ValueError):
                T.gate(sets, GIVEN)
        for given in ({}, {**GIVEN, "5": T.MET}, {**GIVEN, "3": T.NO_CASE}):
            with self.assertRaises(ValueError):
                T.gate({"A": a, "B": b}, given)
        w = World()
        w.runs = {k: r for k, r in w.runs.items() if k[0] != "S"}
        four = w.found(arms=LLM_ARMS)
        with self.assertRaises(ValueError):
            T.gate({"A": four, "B": b}, GIVEN)
        # validation has no arm S: it has a report
        report = T.report(four)
        self.assertEqual(report["valid first answers"]["100"]["numerator"], 30)
        self.assertFalse([k for k in report["exploratory"]["injected starts"] if "S:" in k.split()])
        self.assertNotIn("S", report["usage"])


# ── beside the gate ─────────────────────────────────────────────────────────────────────────
class TestReported(Items):

    def test_the_preference_row(self) -> None:
        """A tie group of three, of which two write the removed element back: 2/3 expected."""
        def tie(recovers: Tuple[bool, ...], applied: int, **more: Any) -> T.Tie:
            base: Json = dict(start="two", role=E.NEW, unit="u0", evidence="stream u0", size=100,
                              holds_llm=True, recovers=recovers, applied=applied, before=False)
            return T.Tie(**{**base, **more})
        w = World()
        w.ties = [tie((True, False, True), 2)]
        x = T.preference_row(w.found())
        self.assertEqual(x["100"], {
            "written back": 1, "patches": 1, "expected of a uniform choice": 0.666667,
            "expected exact": "2/3", "patches on a model that writes it already": 0})
        self.assertEqual((x["20"]["patches"], x["20"]["expected exact"]), (0, "0"))
        # not counted: one candidate, no LLM alternative, a null start, a known case
        w.ties += [tie((False, True), 0, size=20), tie((True,), 0),
                   tie((True, True), 0, holds_llm=False), tie((True, True), 0, role=E.NULL),
                   tie((True, True), 0, role=E.KNOWN)]
        x = T.preference_row(w.found())[T.TOGETHER]
        self.assertEqual((x["written back"], x["patches"], x["expected exact"]), (1, 2, "7/6"))

    def test_the_rows_of_the_answers(self) -> None:
        w = World()
        revised = [w.request(arm, TRUE, "u0", 20, sha256="r", revise=True, valid=False,
                             no_repair=True, refusals=("no JSON",)) for arm in LLM_ARMS]
        w.answers(1, TRUE, 20, refusals=("unknown alias", "no JSON")).answers(
            3, TRUE, 100, no_repair=True)
        w.requests += revised
        w.first_patches = [T.FirstPatch("one", E.NEW, u, f"stream {u}", n, i < 3, i < 5)
                           for n in (20, 100) for i, u in enumerate(UNITS)]
        w.first_patches += [w.first_patches[0],
                            T.FirstPatch("old", E.KNOWN, "u0", "stream u0", 100, True, True)]
        w.decisions += [w.decision(50, accepted=False), w.decision(51, accepted=False,
                                                                  no_worse=False)]
        found = w.found()
        self.assertEqual(T.refusals(found), {
            "first answers": {"no JSON": 1, "unknown alias": 1}, "revised answers": {"no JSON": 1}})
        nulls = T.null_starts(found)
        for arm in LLM_ARMS:
            self.assertEqual([nulls[arm][n]["first round \"no repair\""]["n"]
                              for n in ("20", "100", "500")], [1, 3, 0])
            self.assertEqual(nulls[arm]["20"]["first round \"no repair\""]["of"], 10)
        self.assertEqual(nulls["S"]["20"]["first round \"no repair\""]["of"], 0)
        x = T.patch_accuracy(found)
        self.assertEqual({n: (y["family-equivalent"]["n"], y["removed element written back"]["n"],
                              y["family-equivalent"]["of"]) for n, y in x.items()},
                         {T.TOGETHER: (6, 10, 20), "20": (3, 5, 10), "100": (3, 5, 10)})
        with self.assertRaises(ValueError):
            T.patch_accuracy(dataclasses.replace(found, first_patches=(
                *found.first_patches, dataclasses.replace(found.first_patches[0], family=False))))
        self.assertEqual(T.decision_table(found)["100"], {
            "accepted, no worse": {"n": 20, "of": 20, "value": 1.0},
            "refused, no worse": {"n": 1, "of": 2, "value": 0.5}, T.DIFFER: 0})
        self.assertIsNone(T.decision_table(found)["500"]["refused, no worse"]["value"])
        y = T.valid_first_answers(w.answers(10, TRUE, 500).found())
        self.assertEqual({n: (z["numerator"], z["denominator"]) for n, z in y.items()},
                         {"20": (29, 30), "100": (30, 30), "500": (0, 10), "every size": (59, 70)})
        self.assertNotIn("verdict", y["20"])

    def test_the_patches_and_the_usage(self) -> None:
        both, llm = ("statistical", "LLM"), ("LLM",)
        w = World()
        for arm, n, family, patches in (
                ("H", 500, False, (T.Patch(both, "canonical JSON", True),
                                   T.Patch(llm, "LLM", False))),
                ("H", 100, True, (T.Patch(llm, "LLM", True),)),
                ("L", 500, False, (T.Patch(llm, None, False),))):
            key = (arm, "true", "u0", n)
            w.runs[key] = dataclasses.replace(
                w.runs[key], patches=patches, rounds=3, end=T.ROUNDS_USED if arm == "L" else
                T.PATCH_LIMIT, facts=dataclasses.replace(w.runs[key].facts, family=family))
        w.spoil("L", ONE, 100, 2, family=False)
        w.spoil("L", TWO, 100, 1, family=False, incomplete="cap")
        found = w.found()
        x = T.sharing(found)
        self.assertEqual(x["H"]["500"], {
            "runs": 10, "with a false structural change": 1, "with a sharing patch": 1,
            "with both": 1, "proposers of the sharing patches": {"statistical and LLM": 1}})
        self.assertEqual((x["H"]["100"]["with a sharing patch"], x["H"]["100"]["with both"]),
                         (1, 0))
        self.assertEqual((x["L"]["500"]["with a false structural change"],
                          x["L"]["500"]["with a sharing patch"]), (1, 0))
        self.assertEqual(T.proposers(found)["H"]["null"]["500"], {
            "proposers": {"LLM": 1, "statistical and LLM": 1},
            "preference": {"LLM": 1, "canonical JSON": 1}})
        self.assertEqual(T.proposers(found)["L"]["null"]["500"]["preference"], {"not scored": 1})
        u = T.usage(found)
        self.assertEqual((u["S"]["requests"], u["S"]["runs"], u["S"]["tokens in"]), (0, 80, 0))
        # 80 runs an arm, 80 first requests that the four arms share, and L's unanswered one
        self.assertEqual((u["H"]["requests"], u["L"]["requests"], u["distinct"]["requests"]),
                         (80, 81, 81))
        self.assertEqual((u["distinct"]["calls, retries included"],
                          u["distinct"]["without an answer"], u["distinct"]["seconds"]),
                         (83, 1, 121.5))
        self.assertEqual((u["L"]["ended by the limit of rounds"],
                          u["H"]["ended by the limit of patches"], u["L"]["incomplete"]), (1, 2, 1))
        self.assertEqual(u["H"]["patches by proposer"], {"LLM": 2, "statistical and LLM": 1})
        # the incomplete run did not stop with quiet tests
        self.assertEqual(u["L"]["tests quiet at the end and not family-equivalent"], 3)
        self.assertEqual((H.ROUNDS_USED, H.PATCH_LIMIT), (T.ROUNDS_USED, T.PATCH_LIMIT))

    def test_the_measures_are_those_of_t13(self) -> None:
        """The counts of T13's own items on the same facts; known cases apart."""
        w = World().spoil("H", ONE, 100, 4, written_back=False, family=False, added=2, added_true=0)
        w.spoil("H", TWO, 100, 3, held=E.HeldOut(9, -1.0)).spoil("H", TRUE, 500, 2, family=False)
        w.spoil("H", OLD, 100, 10, family=False, written_back=False, incomplete="cap")
        found = w.found()
        table = E.Table([r.facts for r in found.runs], list(STARTS.values()), UNITS, "stream")
        x = T.measures(found)
        for arm, n, name in itertools.product(T.ARMS, (20, 100, 500), (
                "5a recall", "5a precision", "6", "7", "9")):
            theirs, mine = table.item(E.BY_NAME[name], arm, n), x[arm][str(n)][name]
            for k in ("numerator", "denominator", "value", "threshold"):
                self.assertEqual(mine[k], theirs[k], (arm, n, name, k))
        self.assertEqual(x["H"]["100"]["5a recall"]["value"], 0.6)
        self.assertEqual(x["H"]["100"]["5b"], {"value": None, "verdict": E.NOT_APPLICABLE})
        self.assertEqual((x["H"]["100"]["runs"], x["H"]["100"]["incomplete"]), (30, 0))
        self.assertEqual(x["H"]["100"]["new injections"]["family-equivalent"],
                         {"n": 16, "of": 20, "value": 0.8})
        gap = x["to the oracle"]["100"]
        self.assertEqual(set(gap), {*T.ARMS, "start model"})
        self.assertEqual(gap["S"]["log-likelihood, mean difference"], -1.0)
        self.assertEqual(gap["start model"]["contradicted test records, mean difference"], 3.0)
        rows = T.regression_rows(found)
        self.assertEqual((set(rows), rows["old"]["names"]), ({"old"}, ["W4"]))
        self.assertEqual(rows["old"]["arms"]["H"]["100"], {
            "runs": 10, "written back": 0, "family-equivalent": 0, "identifiable": 10,
            "elements added": 10, "incomplete": 10})
        # T13's report on the final document, where one was made, is read by 5b
        w = World()
        for start, n in itertools.product((ONE, TWO), (20, 100)):
            w.spoil("S", start, n, 10, said=True)
        self.assertEqual(T.measures(w.found())["S"]["100"]["5b"]["numerator"], 10)

    def test_the_exploratory_comparisons(self) -> None:
        w = World().spoil("S", ONE, 20, 4, family=False).spoil("HT", TRUE, 500, 2, family=False)
        w.spoil("L", TWO, 100, 1, incomplete="cap")
        x = T.exploratory(w.found())
        injected, null = x["injected starts"], x["null starts"]
        self.assertEqual({k.split(":")[0]: set(v) for k, v in injected.items()}, {
            **{f"{a} - S": {T.TOGETHER, "20", "100"} for a in ("L", "LS", "HT")},
            **{k: {"20", "100"} for k in ("LS - L", "H - S", "H - LS", "HT - H")}})
        row = injected[f"LS - S: {T._FAMILY}"]
        self.assertEqual([row[n]["difference of counts"] for n in (T.TOGETHER, "20", "100")],
                         [4, 4, 0])
        self.assertEqual((row["20"]["p exact"], row["20"]["standing"]), ("1/8", "exploratory"))
        self.assertEqual(injected[f"L - S: {T._FAMILY}"]["100"]["incomplete pairs"], 1)
        self.assertEqual(injected[f"L - S: {T._FAMILY}"]["100"]["runs"], 19)
        self.assertEqual(len(null), 10)
        self.assertEqual(null[f"HT - H: {T._FAMILY}"]["500"]["difference of counts"], -2)

        def keys(value: Any) -> Set[str]:
            return set() if not isinstance(value, dict) else set(value).union(
                *map(keys, value.values()))
        self.assertNotIn("verdict", keys(x))

    def test_the_whole_is_json_and_reads_no_order(self) -> None:
        """Six decimals, and the same text for the facts in another order."""
        def text(seed: Optional[int]) -> str:
            sets = {}
            for name in ("B", "A"):
                w = primary(World(name)).spoil("H", TWO, 20, 1, incomplete="cap")
                w.ties = [T.Tie("two", E.NEW, "u0", "stream u0", 20, True, (True, False, True),
                                0, False)]
                rows = [list(w.runs.values()), w.requests, w.decisions]
                if seed is not None:
                    for listed in rows:
                        random.Random(seed).shuffle(listed)
                sets[name] = w.found(**dict(zip(("runs", "requests", "decisions"),
                                                map(tuple, rows))))
            return json.dumps(T.evaluate(sets, GIVEN), sort_keys=True)
        plain = text(None)
        self.assertEqual(plain, text(1))
        self.assertEqual(plain, text(2))

        def floats(value: Any) -> List[float]:
            if isinstance(value, dict):
                return [f for v in value.values() for f in floats(v)]
            if isinstance(value, list):
                return [f for v in value for f in floats(v)]
            return [value] if isinstance(value, float) else []
        found = floats(json.loads(plain))
        self.assertGreater(len(found), 100)
        self.assertTrue(all(f == round(f, 6) for f in found))


# ── the facts, from documents and the truth ─────────────────────────────────────────────────
class TestFacts(unittest.TestCase):

    def test_the_evaluation_shares_no_code_with_the_search(self) -> None:
        """Neither in its own imports nor in what they load."""
        tree = ast.parse((C.ROOT / "tests" / "t14_eval.py").read_text(encoding="utf-8"))
        named = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        named |= {f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                  for a in n.names}
        named |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse(named & {*SEARCH, "importlib"})
        self.assertFalse(named & {"tests.t13_runs", "tests.t14_data", "tests.t13_injections"})
        out = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; import tests.t14_eval; print([m for m in "
             f"{SEARCH!r} if m in sys.modules])"], cwd=C.ROOT, capture_output=True, text=True)
        self.assertEqual((out.stdout.strip(), out.returncode), ("[]", 0), out.stderr)

    def test_the_sharing_patch(self) -> None:
        """T13's failure on Wedge: a ClearJam case is split on an atom that the node tests, with
        the unrelated parameter `pull_success`, reversed."""
        before = C.base_document("wedge")

        def cases(doc: Json) -> List[Json]:
            return next(s for s in doc["domain"]["skills"] if s["name"] == "ClearJam")[
                "outcome_cases"]

        def named(parameter: str) -> Json:
            return {"bernoulli": {"p": {"parameter": parameter}, "then": "unchanged",
                                  "else": "freed"}}
        failure = copy.deepcopy(before)
        cases(failure).insert(0, {"when": cases(before)[1]["when"] + cases(before)[0]["when"],
                                  "distribution": named("pull_success")})
        self.assertTrue(T.sharing_patch(before, failure))
        self.assertFalse(T.sharing_patch(failure, before))
        self.assertFalse(T.sharing_patch(before, before))
        # a new parameter, used twice
        fresh = copy.deepcopy(before)
        fresh["domain"]["parameters"].append({**fresh["domain"]["parameters"][1], "name": "q"})
        cases(fresh)[0]["distribution"] = named("q")
        cases(fresh)[2]["distribution"] = named("q")
        self.assertFalse(T.sharing_patch(before, fresh))
        # and named once more by the next patch, when it is declared
        again = copy.deepcopy(fresh)
        cases(again)[1]["distribution"] = named("q")
        self.assertTrue(T.sharing_patch(fresh, again))
        # a use that moves to another case, or that leaves
        moved = copy.deepcopy(before)
        cases(moved)[2]["distribution"] = cases(before)[1]["distribution"]
        cases(moved)[1]["distribution"] = cases(before)[2]["distribution"]
        self.assertFalse(T.sharing_patch(before, moved))
        # an observation's case and the hidden prior are sites
        for site in ("observation", "prior"):
            doc = copy.deepcopy(before)
            if site == "prior":
                doc["problem"]["hidden_prior"][0]["p"] = {"parameter": "pull_success"}
            else:
                inspect = next(s for s in doc["domain"]["skills"] if s["name"] == "Inspect")
                inspect["observation_cases"]["indicator"][0]["distribution"]["bernoulli"]["p"] = {
                    "parameter": "pull_success"}
            self.assertTrue(T.sharing_patch(before, doc), site)

    def development(self) -> List[Tuple[str, Json, Dict[str, Fraction], Any, Any]]:
        """G0 and G1 with 20 training and 60 test episodes, and Jam's stream 0 with stream 1."""
        out = []
        for i in (0, 1):
            true = D.generated_model(i)
            out.append((f"G{i}", dict(true.document),
                        {p.name: p.value for p in true.domain.parameters},
                        D.generated_training(i, 0, 20), D.generated_test(i, 60)))
        doc = C.base_document("jam")
        domain, _ = accept(doc, LOAD_STAMP)
        out.append(("jam", doc, {p.name: p.value for p in domain.parameters},
                    D.stream(D.DEVELOPMENT, "jam", 0, 20), D.stream(D.DEVELOPMENT, "jam", 1, 40)))
        return out

    def test_the_test_verdict_against_a_direct_computation(self) -> None:
        """Fitted on the evidence with `pomdp.fit` and measured with `pomdp.repair.held_out`: fewer
        unexplained test records, then a likelihood at least as high. Both ways round."""
        found: Set[Tuple[str, bool]] = set()
        for name, true, _, train, test in self.development():
            documents = [true, *(r.document for r in removals(true)[0])]
            documents = documents[::3 if name == "jam" else 1]
            measure = T.Measure(train, E.records_of(true, test))
            direct = []
            for doc in documents:
                domain, problem = accept(doc, LOAD_STAMP)
                fitted = fit_parameters(domain, problem, train, version=ModelVersion(0, "x"))
                x = repair_held_out(fitted.domain, problem, test)
                direct.append((x.unexplained, x.log_likelihood))
            for (doc, mine), (other, theirs) in itertools.product(zip(documents, direct), repeat=2):
                near = mine[0] == theirs[0] and abs(mine[1] - theirs[1]) < 1e-5
                expected = near or (mine[0], -mine[1]) < (theirs[0], -theirs[1])
                x = T.decision_of(measure, other, doc, role=E.NEW, unit="u", evidence="e", size=20,
                                  accepted=not expected)
                self.assertEqual(x.no_worse, expected, (name, mine, theirs))
                # what the search says of the decision is not what the verdict reads
                self.assertEqual(x.accepted, not expected)
                self.assertEqual((x.before, x.after), (E.digest(other), E.digest(doc)))
                found.add((name, expected))
        self.assertEqual(found, {(n, v) for n in ("G0", "G1", "jam") for v in (True, False)})

    def test_two_runs_that_judge_one_decision_differently(self) -> None:
        """G1, training seed 11, 20 episodes. The start without the atom and the true start reach
        the true document; from there the LLM proposes to remove the atom. The order charges the
        atom to the run whose start lacks it, so that this run alone accepts the removal."""
        model = D.generated_model(1)
        true = dict(model.document)
        evidence, size = "G1 seed 11", 20
        episodes = D.generated_training(1, 11, size)
        injected = next(r for r in removals(true)[0]
                        if r.id == "R1:Peek/observation/chime:vey(u)").document
        starts = {"true": (E.Start("true", E.NULL, None), true),
                  "x": (E.Start("x", E.NEW, next(iter(E.elements(true) - E.elements(injected)))),
                        injected)}
        lineage = P.open_lineage(true)
        away = next(as_written(c, lineage, random.Random(0)) for c in K.candidates(lineage)
                    if isinstance(c.operations[0], P.RemoveCase)
                    and P.apply(lineage, c.operations).text == canonical_key(injected))
        back = written_back(true, injected)
        assert back is not None
        truth = E.Truth(true, {p.name: p.value for p in model.domain.parameters})
        measure = T.Measure(episodes, E.records_of(true, D.generated_test(1, 60)))
        records = frozenset(E.records_of(true, episodes))
        where: Json = dict(unit="G1", evidence=evidence, size=size)
        runs, requests, judged = [], [], []
        for name, (start, document) in starts.items():
            bench = H.Bench(document, S.Evidence(S.start_model(document), episodes))
            say = always(as_text([away])) if name == "true" else always(
                as_text([back]), as_text([away]))
            run = H.search(bench, "x", rule=H.FIRST_VALID, statistical=False, writer=Writer(say),
                           sample=1, limit=2 if name == "x" else 1)
            documents = [document]
            for r in run.rounds:
                before = json.loads(r.document)
                for a in r.readings[-1].valid:
                    assert a.document is not None
                    judged.append(T.decision_of(
                        measure, before, json.loads(a.document), role=start.role, **where,
                        accepted=S.better(bench.score(a.document), bench.score(r.document), 19)))
                    documents.append(json.loads(a.document))
                requests.append(T.Request("L", name, start.role, "G1", evidence, size, r.number,
                                          False, r.requests[0], 1, True, True, False))
            runs.append(T.run_of(truth, start, documents, arm="L", records=records,
                                 measure=measure, proposed=[(("LLM",), None)] * len(run.steps),
                                 **where))
        self.assertEqual([len(r.patches) for r in runs], [1, 2])
        one, _, other = judged
        self.assertEqual((one.id, one.no_worse), (other.id, other.no_worse))
        self.assertNotEqual(one.accepted, other.accepted)
        for order in (judged, judged[::-1]):
            found = T.Found("B", "model", ("G1",), frozenset(r.key for r in runs), tuple(runs),
                            tuple(requests), tuple(order), (), (), {}, arms=("L",))
            row = T.decision_table(found)["20"]
            self.assertEqual(row[T.DIFFER], 1)
            self.assertEqual(sum(row[k]["of"] for k in ("accepted, no worse", "refused, no worse")),
                             2)
            self.assertIn(one.id, {d.id for d in T.decisions(found, 20)[0] if d.accepted})
            self.assertEqual(T.item_6(found)[T.DIFFER], {"20": 1})

    def test_the_facts_of_a_run(self) -> None:
        """A run that writes the removed element back, one that applies nothing, one that takes a
        detour, against the truth of G0."""
        name, true, values, train, test = self.development()[0]
        truth = E.Truth(true, values)
        removed = [r for r in removals(true)[0] if r.rule in ("R1", "R3")]
        injected = removed[0].document
        target = next(iter(E.elements(true) - E.elements(injected)))
        start = E.Start("G0:x", E.NEW, target)
        records = frozenset(E.records_of(true, train))
        measure = T.Measure(train, E.records_of(true, test))

        def run(documents: List[Json], **more: Any) -> T.Run:
            return T.run_of(truth, start, documents, unit="G0", evidence="G0 seed 0", size=20,
                            arm="H", records=records, measure=measure, **more)
        x = run([injected, true], proposed=[(("LLM",), "LLM")], rounds=2, end="tests quiet",
                quiet_at_end=True)
        self.assertEqual((x.facts.written_back, x.facts.family, x.facts.no_worse, x.mandatory),
                         (True, True, True, True))
        self.assertEqual(x.patches, (T.Patch(("LLM",), "LLM", T.sharing_patch(injected, true)),))
        self.assertEqual(x.key, ("G0:x", "G0 seed 0", 20))
        y = run([injected], incomplete="cap")
        self.assertEqual((y.facts.written_back, y.facts.family, y.patches, y.incomplete),
                         (False, False, (), "cap"))
        self.assertEqual(y.facts.members, x.facts.members)
        z = run([injected, true, injected], proposed=[(("LLM",), None)] * 2)
        self.assertEqual((z.facts, len(z.patches)), (y.facts, 2))
        with self.assertRaises(ValueError):
            run([injected, true])
        # the first answer and the tie group, against the same target
        for doc, seen in ((true, (True, True)), (injected, (False, False)), (None, (False, False))):
            p = T.first_patch_of(truth, start, doc, unit="G0", evidence="e", size=20)
            self.assertEqual((p.family, p.written_back), seen)
        tie = T.tie_of(start, injected, [injected, true, true], 1, True, unit="G0", evidence="e",
                       size=20)
        self.assertEqual((tie.recovers, tie.applied, tie.before, tie.holds_llm),
                         ((False, True, True), 1, False, True))
        null = T.tie_of(E.Start("true", E.NULL, None), true, [true], 0, False, unit="G0",
                        evidence="e", size=20)
        self.assertEqual(null.recovers, (False,))


if __name__ == "__main__":
    unittest.main()
