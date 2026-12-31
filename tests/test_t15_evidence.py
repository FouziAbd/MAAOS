"""T15 S7, amendment A.13, rows 5 and 6: what the evidence of the study can say, and its form.

The runner's reader (`tests.t15_stats`) and the verifier's (`tests.t15_integrity`), each by itself,
on the same made-up rows. Rows that a run can give are made in two ways, by the procedure itself on
small stages and by adding up kinds of replications, and both readers have to take them; a changed
row is refused by both or taken by both. No seed of the study is used and nothing is tested.
"""
from __future__ import annotations

import copy
import functools
import itertools
import json
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, cast
from unittest import mock

import numpy as np

from tests import t15_data as D
from tests import t15_integrity as I
from tests import t15_runs as R
from tests import t15_stats as T
from tests.test_t15_screen import DP, TestHandoff as Handoff
from tests.test_t15_stats import evidence_with, stage_two

Json = Dict[str, Any]
N = T.STANDARD.replications
MOST = 343                                                # the largest number that meets 0.0375
APART, WITHOUT = "infinite in its direction", "without a loss"
NAN, INF = float("nan"), float("inf")


def setUpModule() -> None:
    known = mock.patch.object(T, "upper_bound", functools.lru_cache(maxsize=None)(T.upper_bound))
    known.start()                                         # the same few bounds, thousands of times
    unittest.addModuleCleanup(known.stop)


def counts(cell: T.Cell, count: Dict[str, int]) -> Json:
    return dict(json.loads(json.dumps(T.cell_row(T.STANDARD, cell, Counter(
        {"replications": N, **count})))))


def runner(x: Any, cell: T.Cell) -> Optional[str]:
    try:
        T.stored_cells([x], [cell])
    except T.Malformed as error:
        return str(error)
    return None


def verifier(x: Any, cell: T.Cell) -> Optional[str]:
    try:
        I.cell_counts(x, cell.item, cell.null, cell.design)
    except I.IntegrityError as error:
        return str(error)
    return None


CELLS = [T.Cell("4", null, (30,) * 22) for null in T.PRIMARY_NULLS] + [
    T.Cell(item, null, (30,) * 22 + (10,) * 3) for item, nulls in T.SECONDARY_NULLS.items()
    for null in nulls]


class Both(unittest.TestCase):

    def taken(self, x: Any, cell: T.Cell) -> None:
        self.assertEqual((runner(x, cell), verifier(x, cell)), (None, None))

    def refused(self, x: Any, cell: T.Cell) -> None:
        """For what its counts say, and not since a figure beside them is another one."""
        for said in (runner(x, cell), verifier(x, cell)):
            self.assertIsNotNone(said)
            self.assertNotRegex(said or "", "what its counts give|than its counts give|not a row|"
                                            "does not have its form")


class TestWhatCountsCanBe(Both):

    def test_what_the_procedure_gives(self) -> None:
        """Small stages of the procedure on small designs, where every cause comes up, taken a
        hundred times."""
        stage, seen = T.Stage("evidence-test", 100, 199), Counter[str]()
        designs = ((2, 2), (3, 2, 2), (4,) * 3, (1, 5), (2,) * 5, (3,) * 4, (10,) * 10)
        for item, nulls in {"4": T.PRIMARY_NULLS, **T.SECONDARY_NULLS}.items():
            for null, design in itertools.product(nulls, designs):
                cell = T.Cell(item, null, design)
                found = T.run_block((stage, cell, 0))
                seen.update(k for k, v in found.items() if v)
                if len(T.ENDPOINTS[item].tails) == 2 and found[f"{APART}, rejected"]:
                    seen["a two-sided rejection with an infinite quantile"] += 1
                with self.subTest(cell=cell):
                    self.taken(counts(cell, {k: v * 100 for k, v in found.items()}), cell)
        self.assertLessEqual({
            T.TOO_FEW_PAIRS, T.NO_VARIANCE, T.INFINITE, T.FEW_DISCORDANT, APART, WITHOUT,
            f"{WITHOUT}, rejected", "rejections upper", "rejections lower",
            "a two-sided rejection with an infinite quantile"}, set(seen))

    @staticmethod
    def kinds(cell: T.Cell) -> List[Dict[str, int]]:
        """Every kind of replication that the cell can have, by what it adds to the counts."""
        endpoint, loss = T.ENDPOINTS[cell.item], cell.null in ("C2", "C3", "C4", "C5", "C6")
        out: List[Dict[str, int]] = []
        for lossless in (False, True) if loss else (False,):
            base = {WITHOUT: 1} if lossless else {}
            out.append({**base, T.NO_VARIANCE: 1})
            if endpoint.discordant:
                out.append({**base, T.FEW_DISCORDANT: 1})
            if cell.null == "C2" and lossless:
                continue                                  # it has one value
            out.append(base)
            if not endpoint.holm:
                out.append({**base, T.INFINITE: 1})
            for tail in endpoint.tails:
                rejects = {**base, f"rejections {tail}": 1,
                           **({f"{WITHOUT}, rejected": 1} if lossless else {})}
                out.append(rejects)
                if endpoint.direction == T.TWO:           # infinite on the other side
                    out.append({**rejects, APART: 1, f"{APART}, rejected": 1})
            if endpoint.holm:
                out.append({**base, APART: 1})
        return out

    def test_the_readers_take_the_possible_counts_and_no_others(self) -> None:
        """Stages of two and of three replications, the larger one for a cell with few counts: every
        vector of counts is taken by both readers when replications of the kinds above add up to it,
        and refused by both when none do."""
        for cell in CELLS:
            kinds, loss = self.kinds(cell), T.NULLS[cell.null].loss is not None
            names = sorted({k for kind in kinds for k in kind} | (
                {f"{APART}, rejected"} if T.ENDPOINTS[cell.item].holm else set()) | (
                {WITHOUT, f"{WITHOUT}, rejected"} if loss else set()))
            n = 2 if len(names) > 5 else 3
            stage = T.Stage("evidence-test", n, 9_999)
            due = {tuple(sum(kind.get(k, 0) for kind in some) for k in names)
                   for some in itertools.combinations_with_replacement(kinds, n)}
            found, tried = set(), 0
            with self.subTest(cell=cell), mock.patch.object(I, "REPLICATIONS", n), mock.patch.dict(
                    I.STAGE_2, {"stage": stage.name, "replications": n}), mock.patch.object(
                    I, "most_rejections", lambda n=0, rate=0.0: -1):
                for vector in itertools.product(range(n + 1), repeat=len(names)):
                    x = T.cell_row(stage, cell, Counter({"replications": n,
                                                         **dict(zip(names, vector))}))
                    try:
                        T.stored_cells([x], [cell], stage)
                        found.add(vector)
                    except T.Malformed:
                        pass
                    self.assertEqual(verifier(x, cell) is None, vector in found, (names, vector))
                    tried += 1
                self.assertEqual(found, due)
                self.assertLess(len(due), tried)

    def test_the_cases_of_the_review(self) -> None:
        """Each is one the readers took before (A.13, 5), beside the nearest one that can be."""
        four = {null: T.Cell("4", null, (30,) * 22) for null in T.PRIMARY_NULLS}
        other = {(c.item, c.null): c for c in CELLS}
        few, one = T.FEW_DISCORDANT, "rejections upper"
        for cell, wrong, right in (
                (four["C1"], {few: 1}, {T.NO_VARIANCE: 1}), (four["C1"], {few: N}, {T.INFINITE: N}),
                (other["6", "C1"], {few: N}, {T.NO_VARIANCE: N}),
                (other["5", "C1"], {T.INFINITE: 1}, {APART: 1}),
                (other["9", "P05"], {few: 1}, {T.NO_VARIANCE: 1}),
                (other["7", "M10"], {T.INFINITE: 1}, {few: 1}),
                (four["C8"], {few: 1}, {T.INFINITE: 1}),
                (other["11a", "C1"], {T.NO_VARIANCE: N - 1, one: 1, "rejections lower": 1},
                 {T.NO_VARIANCE: N - 2, one: 1, "rejections lower": 1}),
                (other["11b", "TIME"], {one: 200, "rejections lower": N - 199},
                 {one: 200, "rejections lower": N - 200}),
                (four["C2"], {WITHOUT: 1}, {WITHOUT: 1, T.NO_VARIANCE: 1}),
                (four["C2"], {WITHOUT: 1, T.NO_VARIANCE: 1, one: 1, f"{WITHOUT}, rejected": 1},
                 {WITHOUT: 1, T.NO_VARIANCE: 1, one: 1}),
                (four["C2"], {WITHOUT: 2, T.NO_VARIANCE: 1, T.INFINITE: 1},
                 {WITHOUT: 1, T.NO_VARIANCE: 1, T.INFINITE: 1}),
                (four["C3"], {WITHOUT: N, one: 1}, {WITHOUT: N, one: 1, f"{WITHOUT}, rejected": 1}),
                (four["C4"], {WITHOUT: N - 5, one: 6}, {WITHOUT: N - 5, one: 5}),
                (four["C4"], {WITHOUT: N - 5, T.NO_VARIANCE: N - 4, one: 5},
                 {WITHOUT: N - 5, T.NO_VARIANCE: N - 4, one: 4}),
                (other["5", "C1"], {APART: 1, one: 1, f"{APART}, rejected": 1}, {APART: 1, one: 1}),
                (other["12", "C1"], {APART: N, one: 1}, {APART: N - 1, one: 1}),
                (other["11a", "C1"], {APART: N, one: 1}, {APART: N, one: 1, f"{APART}, rejected": 1}),
        ):
            with self.subTest(cell=cell, wrong=wrong):
                self.refused(counts(cell, wrong), cell)
                self.taken(counts(cell, right), cell)

    def test_a_design_that_is_too_small(self) -> None:
        """Fewer than ten units have fewer than ten discordant ones, always; and a start with one unit
        has no two pairs. Such a cell shows nothing, so its endpoint is not calibrated."""
        for cell, cause in ((T.Cell("7", "M10", (3, 3, 3)), T.FEW_DISCORDANT),
                            (T.Cell("8", "P05", (4, 5)), T.FEW_DISCORDANT),
                            (T.Cell("5", "C4", (10, 1)), T.TOO_FEW_PAIRS),
                            (T.Cell("7", "M10", (3, 1)), T.TOO_FEW_PAIRS)):
            with self.subTest(cell=cell):
                x = counts(cell, {cause: N})
                self.taken(x, cell)
                self.assertRegex(T.shortcoming([x]) or "", "no evaluable replication")
                self.assertEqual(list(I.failures([x], [(cell.item, cell.null, cell.design)])),
                                 [cell.item])
                self.refused(counts(cell, {}), cell)
                self.refused(counts(cell, {cause: N - 1}), cell)
                self.refused(counts(cell, {T.NO_VARIANCE: N}), cell)
        ten = T.Cell("7", "M10", (5, 5))
        for count in ({}, {T.FEW_DISCORDANT: N}, {T.FEW_DISCORDANT: 3, "rejections upper": N - 3}):
            self.taken(counts(ten, count), ten)

    def test_the_boundary_of_the_standard(self) -> None:
        """343 rejections of a side meet it and 344 do not, with the least number of evaluable
        replications beside them; and nothing evaluable shows nothing."""
        self.assertEqual((T.largest_count(N, T.TOLERANCE), I.most_rejections()), (MOST, MOST))
        self.assertEqual(I.most_rejections(rate=0.0125), T.largest_count(N, T.VERY_CONSERVATIVE))
        cell = CELLS[0]
        for k, meets in ((MOST, True), (MOST + 1, False)):
            for idle in (0, N - k):
                x = counts(cell, {"rejections upper": k, T.NO_VARIANCE: idle})
                self.taken(x, cell)
                self.assertIs(T.shortcoming([x]) is None, meets)
                self.assertIs(not I.failures([x], [("4", "C1", cell.design)]), meets)
            self.refused(counts(cell, {"rejections upper": k, T.NO_VARIANCE: N - k + 1}), cell)

    def test_the_upper_bound_is_computed_twice(self) -> None:
        """Those of the second line are near to the edge of a rounding, down to 3.1e-11."""
        for k in (0, 1, 2, 90, MOST, MOST + 1, 5_000, N - 1, N,
                  50, 824, 2_396, 5_753, 8_033, 9_725):
            bound = round(T.upper_bound(k, N), 6)
            self.assertTrue(I.bounded(bound, k, N), k)
            for wrong in (round(bound + 1e-6, 6), round(bound - 1e-6, 6), bound + 1e-9, 0.0,
                          1.0 if k < N else 0.999999, NAN, INF, -INF, True, "0", None):
                self.assertFalse(I.bounded(wrong, k, N), (k, wrong))

    def test_the_rows_of_stage_1(self) -> None:
        """The committed map, which the procedure made: no row of it is refused."""
        stated = json.loads((D.PROTOCOL.parent / "calibration" / "map.json").read_bytes())
        cells = T.map_cells()
        self.assertEqual(len(T.stored_cells(stated["cells"], cells, T.MAP)), len(cells))


class Equal:
    """A generator whose units are all of the first part of a law, and whose normal values are those
    of `cycle`, one after another."""

    def __init__(self, *cycle: float) -> None:
        self.cycle = cycle

    def integers(self, low: int, high: int, size: Any = None) -> Any:
        return np.zeros(size, np.int64)

    def standard_normal(self, size: Any) -> Any:
        return np.resize(np.array(self.cycle), size)


class TestNoVarianceUnderC8(Both):
    """A.16, 3. The one null of normal values alone has values on the grid of 10^-9, so a sample of it
    can be constant in every start. The readers refused such a count before."""
    C8 = T.Cell("4", "C8", (30,) * 22)

    def test_a_cell_with_such_replications(self) -> None:
        for k in (0, 1, N - 1, N):
            x = counts(self.C8, {T.NO_VARIANCE: k})
            with self.subTest(k=k):
                self.taken(x, self.C8)
                self.assertEqual(x["not evaluable"], {T.NO_VARIANCE: k} if k else {})
                said = "no evaluable replication under C8" if k == N else None
                self.assertEqual(T.shortcoming([x]), said)
                self.assertEqual(I.failures([x], [("4", "C8", self.C8.design)]),
                                 {"4": said} if said else {})
        for count in ({T.NO_VARIANCE: 3, T.INFINITE: 5, "rejections upper": MOST},
                      {T.NO_VARIANCE: N - MOST, "rejections upper": MOST}):
            self.taken(counts(self.C8, count), self.C8)
            self.assertIsNone(T.shortcoming([counts(self.C8, count)]))

    def test_the_nine_nulls_with_and_without_it(self) -> None:
        """A primary cell in which nothing is evaluable fails the design, and one in which one
        replication is evaluable does not."""
        cells = T.standard_cells(22, 30)
        for k, meets in ((N - 1, True), (N, False)):
            rows = [counts(c, {T.NO_VARIANCE: k * (c.null == "C8")}) for c in cells]
            self.assertIs(T.meets_standard(rows, 22, 30), meets)
            self.assertIs(not I.failures(rows, [(c.item, c.null, c.design) for c in cells]), meets)

    def test_counts_that_cannot_be(self) -> None:
        one = "rejections upper"
        for wrong in ({T.FEW_DISCORDANT: 1}, {T.TOO_FEW_PAIRS: 1}, {T.TOO_FEW_PAIRS: N},
                      {T.MANY_INCOMPLETE: 1}, {T.NO_VARIANCE: 1, "another": 1},
                      {T.NO_VARIANCE: N, T.INFINITE: 1}, {T.NO_VARIANCE: N + 1},
                      {T.NO_VARIANCE: N - 5, one: 6}, {T.NO_VARIANCE: N, one: 1},
                      {T.NO_VARIANCE: 4, T.INFINITE: N - 5, one: 2}):
            x = counts(self.C8, {one: wrong.get(one, 0)})
            x["not evaluable"] = {k: v for k, v in wrong.items() if k != one}
            with self.subTest(wrong=wrong):
                self.refused(x, self.C8)
        for value in (True, False, 1.0, 0.0, 0.5, -1, 0, NAN, INF, -INF, "1", None, [1]):
            x = counts(self.C8, {T.NO_VARIANCE: 1})
            x["not evaluable"][T.NO_VARIANCE] = value
            with self.subTest(value=value):
                self.assertIsNotNone(runner(x, self.C8))
                self.assertIsNotNone(verifier(x, self.C8))

    def test_nothing_else_is_judged_otherwise(self) -> None:
        """Every null of both tables on small and large designs with every cause: the readers give one
        answer, and it is that of the rule before A.16, written out here, but for C8 without a
        variance."""
        few, causes = ("7", "8"), (T.TOO_FEW_PAIRS, T.NO_VARIANCE, T.INFINITE, T.FEW_DISCORDANT,
                                   T.MANY_INCOMPLETE, T.NO_DESIGN, "another")

        def before(cell: T.Cell, cause: str) -> bool:
            if min(cell.design) < 2:
                return cause == T.TOO_FEW_PAIRS
            if cell.item in few and sum(cell.design) < 10:
                return cause == T.FEW_DISCORDANT
            return cause in {*([] if cell.null == "C8" else [T.NO_VARIANCE]),
                             *([T.INFINITE] if cell.item in ("4", "6") else []),
                             *([T.FEW_DISCORDANT] if cell.item in few else [])}
        designs = ((2, 2), (3, 2, 2), (1, 5), (1,), (4, 5), (5, 5), (30,) * 22, (2,) * 3 + (1,),
                   (30,) * 22 + (10,) * 3)
        other, tried = set(), 0
        for item, nulls in {"4": T.PRIMARY_NULLS, **T.SECONDARY_NULLS}.items():
            for null, design, cause in itertools.product(nulls, designs, causes):
                cell, answers = T.Cell(item, null, design), []
                for read in (runner, verifier):
                    said = []
                    for k in (1, N):                      # some causes are of all or of none
                        x = counts(cell, {})
                        x["not evaluable"] = {cause: k}
                        said.append(read(x, cell) is None)
                    answers.append(any(said))
                with self.subTest(cell=cell, cause=cause):
                    self.assertEqual(answers[0], answers[1])
                if answers[0] != before(cell, cause):
                    other.add((item, null, design, cause))
                tried += 1
        self.assertEqual(tried, (9 + 14) * len(designs) * len(causes))
        self.assertEqual(other, {("4", "C8", design, T.NO_VARIANCE) for design in designs
                                 if min(design) >= 2})

    def test_the_law_can_give_such_a_sample(self) -> None:
        """One normal value for all units: each start is constant at its own mean, the procedure
        finds no variance, and a block of the calibration counts it, which both readers take."""
        for z in (0.0, 0.3, -1.7, 4.0):
            sample = T.draw_sample(T.NULLS["C8"].laws(5), (6,) * 5, cast(Any, Equal(z)))
            self.assertEqual(len(set(sample.values.tolist())), 3)          # of three means
            self.assertTrue(T.zero_variance(sample))
            got = T.analyse(sample, T.ENDPOINTS["4"], cast(Any, None), T.B_REGISTERED)
            self.assertEqual((got.not_evaluable, got.rejects, got.reference),
                             (T.NO_VARIANCE, False, None))
        cell = T.Cell("4", "C8", (6,) * 5)
        with mock.patch.object(T, "generator", lambda *label: Equal(0.3)):
            found = T.run_block((T.Stage("evidence-test", 100, 199), cell, 0))
        self.assertEqual({k: v for k, v in found.items() if v},
                         {"replications": 100, T.NO_VARIANCE: 100})
        self.taken(counts(cell, {k: v * 100 for k, v in found.items()}), cell)

    def test_the_grid_of_the_values(self) -> None:
        """Values that differ by less than half of 10^-9 and stand on one side of the middle of the
        grid are one value; a step of the grid makes two."""
        step = 4e-9                                       # of the normal, at 0.25: 10^-9 of the value
        laws = (T.NULLS["C8"].laws(3)[2],) * 3            # of mean 0
        for apart, still in ((0.0, True), (0.2 * step, True), (0.45 * step, True), (step, False),
                             (3 * step, False)):
            sample = T.draw_sample(laws, (6,) * 3, cast(Any, Equal(0.4, 0.4 + apart)))
            exact = T.sample_of([[Fraction(1, 10), Fraction(1, 10) + Fraction(apart / 4)] * 3] * 3)
            with self.subTest(apart=apart):
                self.assertEqual(sample.values.tolist(), exact.values.tolist())
                self.assertIs(T.zero_variance(sample), still)
                got = T.analyse(sample, T.ENDPOINTS["4"], T.generator("evidence-test"), 199)
                self.assertIs(got.not_evaluable == T.NO_VARIANCE, still)


class TestSamplesWithoutAVariance(unittest.TestCase):
    """A.13, 5 (f). Inputs whose starts have one value each, equal or not, and values that fall
    together on the grid of the samples."""
    STARTS = 25

    def evidence(self, given: T.Validation) -> Json:
        designs = {item: (30,) * 25 for item in T.SECONDARY_NULLS}
        self.designs = lambda units: designs
        out: Json = json.loads(json.dumps(evidence_with(
            self.STARTS, ((30, (), 400),), self.designs, input=T.input_json(given))))
        return out

    def said(self, x: Json) -> Tuple[Optional[int], Optional[int]]:
        out: List[Optional[int]] = []
        for read in (lambda: T.judged(x, self.STARTS, self.designs).selection.units,
                     lambda: I.selected(x, self.STARTS)[0]):
            try:
                out.append(read())
            except (T.Malformed, I.IntegrityError) as error:
                self.assertRegex(str(error), "variance|not evaluable")
                out.append(None)
        return out[0], out[1]

    def test_both_readers_find_the_same_draws(self) -> None:
        """Against a count by brute force: every value that a start can give, rounded as the samples
        round it."""
        F, seen = Fraction, Counter[Tuple[str, bool]]()
        given = [
            [[F(1, 20)] * 5] * 25, [[F(i, 100)] * 5 for i in range(1, 26)], [[F(0)] * 5] * 25,
            [[F(1, 20)] * 5] * 24 + [[F(0)] * 4 + [F(1, 4)]],
            [[F(1, 10)] * 5] * 12 + [[F(0)] * 5] * 13,
            [[F(1), F(1), F(1), F(1), F(1) + F(1, 10 ** 9)]] + [[F(10)] * 5] * 24,
            [[F(-1, 20)] * 5] * 25]
        for differences in given:
            for floors in ([F(1)] * 25, [F(-1)] * 25):
                v = T.Validation.of(differences, floors, F(100))
                theirs = I.kinds_of(DP.canonical(T.input_json(v)))
                for name in T.CONSTRUCTIONS:
                    due = []
                    for draw in range(0, 200, 20):
                        found = T.population(name, T.outer_draw(T.REGISTERED, v, draw), v)
                        due.append((found.kind, found.laws is not None and all(len(set(law.draw(
                            T.generator("t", f"{draw}"), 20_000).tolist())) == 1 for law in found.laws)))
                    mine = list(zip(T.kinds_of(v, T.REGISTERED, name), T.still_of(
                        v, T.REGISTERED, name)))
                    self.assertEqual((mine[::20], mine), (due, list(theirs[name])), name)
                    seen.update((name, still) for _, still in mine)
        self.assertEqual({still for _, still in seen}, {True, False})
        self.assertTrue(seen["null check", True] and seen["sparse", True] and seen["a*", True])

    def without_a_design(self, x: Json) -> Json:
        """The same with a second candidate, and with both power studies below their rule."""
        first = copy.deepcopy(x["candidates"][0])
        first["power"]["meets the power rule"] = False
        out: Json = json.loads(json.dumps({**x, "candidates": [first, {
            **first, "units": 40, "cells": stage_two(T.standard_cells(25, 40)),
            "power": {**first["power"], "design": "25x40"}}]}))
        return out

    def test_a_draw_without_a_variance_among_others(self) -> None:
        """The rejection has to be of a draw that can have one, also when every sum is possible; and
        the comparison can differ in every sample but those of such a draw."""
        given = T.Validation.of([[Fraction(1, 20)] * 5] * 24 + [[Fraction(0)] * 4 + [Fraction(1, 4)]],
                                [Fraction(1)] * 25, Fraction(2))
        x = self.without_a_design(self.evidence(given))
        still = T.still_of(given, T.REGISTERED, T.RULE)
        self.assertIn(sum(still), range(40, 90))
        for one, says in ((still.index(True), (None, None)), (
                [i for i, s in enumerate(still) if not s][1], (10, 0))):
            counts = [400 * (not s) for s in still]
            counts[still.index(False)] = 399
            counts[one] = 1
            wrong = put(x, ("candidates", 0, "power", "constructions", T.RULE, "rejections"), counts)
            with self.subTest(still=still[one]):
                self.assertEqual(self.said(wrong), says)
        sure = sum(still[i % 200] for i in range(2_000))
        for differ, says in ((2_000 - sure, (10, 0)), (2_001 - sure, (None, None))):
            wrong = put(x, ("candidates", 0, "power", "agreement"), {
                "compared": 2_000, "differ": differ, "computed again at 9,999": True})
            with self.subTest(differ=differ):
                self.assertEqual(self.said(wrong), says)

    def test_what_such_a_draw_can_say(self) -> None:
        """Every sample idle, no rejection, no comparison that differs; one off in each is refused by
        both. So is the study that rejects in every sample, which both readers took before."""
        x = self.evidence(T.Validation.of([[Fraction(1, 20)] * 5] * 25, [Fraction(1)] * 25, Fraction(2)))
        power = x["candidates"][0]["power"]
        self.assertEqual({name: part["not evaluable samples"] == 200 * part["samples of a draw"]
                          for name, part in power["constructions"].items()},
                         {name: not name.startswith("rare loss") for name in power["constructions"]})
        x = self.without_a_design(x)
        self.assertEqual(self.said(x), (10, 0))            # no design: the verifier says 0 for it
        rule, sparse = (("constructions", name) for name in (T.RULE, T.SPARSE))
        for at, value in (((*rule, "not evaluable samples"), 79_999),
                          ((*sparse, "not evaluable samples"), 39_999),
                          ((*rule, "rejections"), [1] + [0] * 199),
                          ((*sparse, "rejections"), [1] + [0] * 199), (("agreement", "differ"), 1)):
            wrong = put(x, ("candidates", 0, "power", *at), value)
            with self.subTest(at):
                self.assertEqual(self.said(wrong), (None, None))
        every = {**power["constructions"][T.RULE], "rejections": [400] * 200, "median": "1",
                 "10th percentile": "1", "90th percentile": "1", "not evaluable samples": 0}
        wrong = put(x, ("candidates", 0, "power", *rule), every)
        wrong["candidates"][0]["power"]["meets the power rule"] = True
        self.assertEqual(self.said({**wrong, "candidates": wrong["candidates"][:1]}), (None, None))


# ── the form ────────────────────────────────────────────────────────────────────────────────
def leaves(x: Any, at: Tuple[Any, ...] = ()) -> Iterator[Tuple[Any, ...]]:
    """The places of a JSON value: of a list the first and the last."""
    yield at
    if isinstance(x, dict):
        for k in x:
            yield from leaves(x[k], (*at, k))
    elif isinstance(x, list) and x:
        for i in sorted({0, len(x) - 1}):
            yield from leaves(x[i], (*at, i))


def put(x: Json, at: Sequence[Any], value: Any) -> Json:
    out = copy.deepcopy(x)
    place = out
    for k in at[:-1]:
        place = place[k]
    place[at[-1]] = value
    return out


class TestTheForm(unittest.TestCase):
    """Every value of the evidence of a pass, one at a time."""
    STARTS = 25

    def designs(self, units: int) -> Dict[str, T.Design]:
        return {**{item: (30,) * 25 + (10,) * 3 for item in T.SECONDARY_NULLS},
                "5": (units,) * 25 + (10,) * 3, "11a": (4,) * 28, "11b": (4,) * 25, "12": (10,) * 3}

    def setUp(self) -> None:
        self.good = json.loads(json.dumps(evidence_with(self.STARTS, ((30, ("C5",), 0), (
            40, (), 400)), self.designs)))

    def runner(self, x: Any) -> Optional[str]:
        try:
            T.judged(x, self.STARTS, self.designs)
        except T.Malformed as error:
            return str(error)
        return None

    def verifier(self, x: Any) -> Optional[str]:
        """What the verifier reads of it: the design, and the secondary cells at their designs."""
        cells = [(item, null, d) for item, d in self.designs(40).items() for null in I.NULLS[item]]
        try:
            I.selected(x, self.STARTS)
            with I.well_formed():
                I.failures(x["secondary"], cells)
        except I.IntegrityError as error:
            return str(error)
        return None

    def test_every_value_in_another_form(self) -> None:
        """A value of another type, one that is not finite, a field too many and one too few, at every
        place. What a reader of a kind does not read, the designs of the secondary endpoints, the
        verifier compares with the run (`exploratory`), which has a test of its own."""
        self.assertEqual((self.runner(self.good), self.verifier(self.good)), (None, None))
        tried, other = 0, []
        for at in list(leaves(self.good))[1:]:
            here: Any = self.good
            for k in at:
                here = here[k]
            wrong: List[Any] = [NAN, INF, -INF, None, str(here) + " ", [here], {"x": here}]
            if type(here) in (int, float, bool):
                wrong += [str(here), not here if type(here) is bool else bool(here)]
            if type(here) is int:
                wrong += [float(here), -1]
                x = put(self.good, at, here + 1)
                if self.runner(x) is None:                 # a count that could be: it is another one
                    self.assertIsNone(self.verifier(x))
                    self.assertFalse(all(T.compared(self.good, x).values()))
                    other.append(at)
            if type(here) is float:
                wrong += [here + 1e-6] if at != ("processor-hours",) else []
            if type(here) is dict:
                wrong = [NAN, None, [], {**here, "more": 1}, *(
                    {k: v for k, v in here.items() if k != name} for name in list(here)[:3])]
            if type(here) is list:                         # and what has as many parts
                wrong = [NAN, None, {}, "", "0" * len(here), {str(i): x for i, x in enumerate(here)},
                         [*here, here[-1]] if here else [0], here[1:]]
            for value in wrong:
                if value == here and type(value) is type(here):
                    continue
                x = put(self.good, at, value)
                with self.subTest(at=at, value=str(value)[:60]):
                    self.assertIsNotNone(self.runner(x))
                    if at[0] != "designs":
                        self.assertIsNotNone(self.verifier(x))
                tried += 1
        self.assertGreater(tried, 1_500)
        self.assertTrue(all(at[-1] in ("differ", "not evaluable samples", APART, WITHOUT)
                            or at[-2] == "rejections" for at in other), other)

    def test_two_passes_with_the_same_wrong_value_do_not_agree(self) -> None:
        for value in (NAN, INF, -INF):
            x = put(self.good, ("candidates", 0, "cells", 0, "upper bound", "upper"), value)
            with self.assertRaisesRegex(T.Malformed, "not finite"):
                T.compared(x, copy.deepcopy(x))
            with self.assertRaisesRegex(I.IntegrityError, "no value of a file"):
                list(I.differences(x, copy.deepcopy(x)))
        for one, other in itertools.permutations((0, 0.0, False, "0", None), 2):
            x, y = (put(self.good, ("candidates", 0, "units"), v) for v in (one, other))
            self.assertFalse(all(T.compared(x, y).values()))
            self.assertEqual([*I.differences(x, y)], [("candidates", 0, "units")])

    def test_the_hours_are_no_whole_number(self) -> None:
        for value, taken in ((5.0, True), (5, False), (True, False), ("5.0", False)):
            x = put(self.good, ("processor-hours",), value)
            with self.subTest(value=value):
                self.assertEqual((self.runner(x) is None, self.verifier(x) is None), (taken, taken))

    def test_no_rows_in_another_form(self) -> None:
        """Without a candidate, without a secondary endpoint and without a start an empty list is the
        one value. An empty object or text is as long."""
        def nothing(units: int) -> Dict[str, T.Design]:
            return {item: () for item in T.SECONDARY_NULLS}
        for starts in (0, 10):
            good = json.loads(json.dumps(evidence_with(starts, (), nothing)))
            both: Tuple[Callable[[Json], object], ...] = (
                lambda x: T.judged(x, starts, nothing).selection.units,
                lambda x: (I.selected(x, starts), I.failures(x["secondary"], [])))
            self.assertEqual([read(good) for read in both], [10, ((0, False), {})])
            places = [("candidates",), ("secondary",)] + [
                ("input", name) for name in ("differences", "floors") if not starts]
            for at, value, read in itertools.product(places, ({}, ""), both):
                with self.subTest(starts=starts, at=at, value=value), \
                        self.assertRaises((T.Malformed, I.IntegrityError)):
                    read(put(good, at, value))

    def test_a_value_that_is_too_deep(self) -> None:
        deep: List[Any] = []
        for _ in range(200_000):
            deep = [deep]
        with self.assertRaisesRegex(T.Malformed, "too deep"):
            T.same(deep, [])
        with self.assertRaises(I.IntegrityError), I.well_formed():
            I.canonical(deep)

    def test_what_is_no_json(self) -> None:
        """The verifier and the runner read a file that has them, and refuse it."""
        for text in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999", "1.5e400", "[1", "",
                     "[" * 100_000, "\ud800"):
            with self.subTest(text=text[:20]):
                with self.assertRaises(I.IntegrityError):
                    I.loaded(text)
                with self.assertRaises(R.Refused):
                    R.loaded(text.encode("utf-8", "surrogatepass"), "a file")
        for text, value in (("1e308", 1e308), ("0.0", 0.0), ("1", 1), ("null", None)):
            self.assertEqual((I.loaded(text), R.loaded(text.encode(), "a file")), (value, value))


# ── three passes that agree ─────────────────────────────────────────────────────────────────
class TestThreePasses(Handoff):
    """The original and two regenerations with the same impossible or malformed row, each beside its
    record: neither the runner makes a manifest of them nor does the verifier take one."""

    def copies(self, name: str, evidence: Json) -> Tuple[Path, bytes]:
        design = self.screen(name=name)
        original = json.dumps(evidence, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False).encode() + b"\n"
        (design / D.STUDY_EVIDENCE).write_bytes(original)
        self.approve(original)
        with mock.patch.object(DP, "canonical", lambda x: json.dumps(
                x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()):
            self.regenerated(design, evidence)
        return design, original

    def test_the_same_wrong_row_three_times(self) -> None:
        cells = T.secondary_cells({k: tuple(v) for k, v in self.evidence["designs"].items()})
        at = {(c.item, c.null): i for i, c in enumerate(cells)}

        def secondary(key: Tuple[str, str], count: Dict[str, int]) -> Callable[[Json], None]:
            def change(x: Json) -> None:
                x["secondary"][at[key]] = counts(cells[at[key]], count)
            return change

        def first(**fields: Any) -> Callable[[Json], None]:
            return lambda x: x["candidates"][0]["cells"][0].update(fields)
        cases: Sequence[Tuple[str, Callable[[Json], None], bool]] = (
            ("nothing", lambda x: None, True),
            ("all idle", secondary(("6", "C1"), {T.NO_VARIANCE: N}), True),
            ("344", secondary(("6", "C1"), {"rejections upper": MOST + 1}), True),
            ("few", secondary(("6", "C1"), {T.FEW_DISCORDANT: N}), False),
            ("both tails", secondary(("11a", "C1"), {T.NO_VARIANCE: N - 1, "rejections upper": 1,
                                                     "rejections lower": 1}), False),
            ("bound", first(**{"upper bound": {"upper": NAN}}), False),
            ("bound 0", first(**{"upper bound": {"upper": 0}}), False),
            ("more", first(more=1), False),
            ("float", lambda x: x["candidates"][0]["power"].update(resamples=999.0), False))
        for name, change, whole in cases:
            with self.subTest(name):
                evidence = copy.deepcopy(self.evidence)
                change(evidence)
                design, original = self.copies(name, evidence)
                approval = self.approval(original)
                if whole:
                    made = R.designed(self.manifest, design, self.input, original, approval)
                    self.checked(json.loads(made), design)
                    continue
                with self.assertRaises(R.Refused):
                    R.designed(self.manifest, design, self.input, original, approval)
                # a manifest with this evidence that somebody else made
                b = json.loads(self.final)
                b["after the screen"]["calibration"] = evidence
                with self.assertRaises(I.IntegrityError):
                    self.checked(b, design)
                with self.assertRaises(I.IntegrityError):
                    I.expected(b, "final")


for _name in [n for n in vars(Handoff) if n.startswith("test_")]:
    setattr(TestThreePasses, _name, None)                 # they are run once, by `TestHandoff`
del Handoff
