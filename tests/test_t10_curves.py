"""Phase T10, subtask S3: the evaluation harness `tests/t10_curves.py` (ADR
`docs/decisions/T10_REPAIR.md`, decisions 7, 9 and 10; gate G2 items 2-7).

Offline (no Julia, no LLM):

- the pure parts with hand-made numbers: U, R and its fallback to B, the curve intervals, the
  window cutting, the percentile rule, the flagged shares, the time to the alarm (ADR T10,
  Amendment 2), each gate item both ways, the paired table, the thresholds pinned;
- the whole gate wired from `document()` on hand-made parts (`TestWholeGate`): a passing case,
  an incomplete summary, the CI bound, difference and N that items 2 and 5 read, the gated
  window W = 50, unsolved members and incomplete rows, item 7 over all three arms;
- alarm_t9.json: its document, `load_alarm`'s checks, and `alarm_t9` with the fits, the solve
  and the evaluation injected (every mismatch raises);
- T9's alarm points read from T9's committed result file;
- the stand-in sets: the hand-written patch A+B gives T8's fit model at every point of a reduced
  grid, patch A is numerically `one_shake`;
- a miniature pipeline on the S2 miniature run (`tests.test_t10_harness`): the candidate sets
  from the replayed summary, the grid with no data check, the distinct models, and the document
  assembled with injected solved records (as `tests/test_t9_curves.py` does), written and read
  back by the report.

Opt-in (`MAAOS_JULIA=1`, `MAAOS_JULIA_BIN`): the stand-ins end to end on a reduced grid; their
alarm test needs an alarm_t9.json (`MAAOS_T10_ALARM` or the committed one) and is skipped
without it.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import statistics
import tempfile
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

from pomdp import repair as rp
from tests import t8_data, t8_learning
from tests import t9_curves as t9c
from tests import t10_curves as tc
from tests import t10_repair as h

JULIA = os.environ.get("MAAOS_JULIA") == "1"
GATED = "gemma4:31b-cloud"


class TestThresholds(unittest.TestCase):
    def test_the_gate_constants(self):
        self.assertEqual((tc.GATE_USABLE, tc.GATE_REJECTED_SHARE, tc.GATE_F_MINUS_U),
                         (16, 0.8, 0.30))
        self.assertEqual(tc.GATE_REPAIRED_TYPED, 10)
        self.assertEqual((tc.GATE_TYPED_MINUS_PUBLIC, tc.GATE_SIGN_P), (5, Fraction(1, 20)))
        self.assertEqual((tc.GATE_R_MINUS_F, tc.GATE_R_MINUS_U), (-0.05, 0.30))
        self.assertEqual((tc.GATE_DETECTION, tc.GATE_FALSE_ALARMS), (0.80, 0.10))
        # ADR T10, Amendment 2: gate item 6 reads the windows of 50 episodes.
        self.assertEqual((tc.WINDOW_SIZES, tc.GATE_WINDOW, tc.PERCENTILE), ((10, 20, 50), 50, 95))
        self.assertEqual((tc.RUNS, tc.RUN_LENGTH, tc.RUN_STEP, tc.RING_PERCENTILE),
                         (10, 200, 10, 90))
        self.assertEqual(tc.STEPS, tuple(range(10, 201, 10)))
        self.assertEqual(tc.WINDOW_MEAN_TOLERANCE, 1e-9)
        self.assertEqual((tc.GATED, tc.T9_RUN, tc.T9_GATED, tc.GATE_N),
                         (GATED, "test1", GATED, 100))
        self.assertEqual(tc.NS, (5, 10, 20, 50, 100, 200, 500))
        self.assertEqual(tc.DATASETS, tuple(range(20)))


# ── the alarm statistics ────────────────────────────────────────────────────────────────────
class TestAlarmStatistics(unittest.TestCase):
    def test_windows_are_consecutive_blocks(self):
        returns = [float(i) for i in range(2000)]
        for w, count in ((10, 200), (20, 100), (50, 40)):
            means = tc.window_means(returns, w)
            self.assertEqual(len(means), count)
            self.assertEqual(means[0], statistics.fmean(range(w)))
            self.assertEqual(means[-1], statistics.fmean(range(2000 - w, 2000)))
        self.assertEqual(tc.window_means([1.0, 3.0, 5.0, 7.0], 2), [2.0, 6.0])
        with self.assertRaises(ValueError):
            tc.window_means([1.0, 2.0, 3.0], 2)
        with self.assertRaises(ValueError):
            tc.window_means([], 2)

    def test_the_percentile_rule(self):
        self.assertEqual(tc.tau([float(i) for i in range(1, 21)]), 19.0)    # k = 19 of 20
        self.assertEqual(tc.tau([float(i) for i in range(1, 101)]), 95.0)   # k = 95 of 100
        self.assertEqual(tc.tau([float(i) for i in range(1, 102)]), 96.0)   # k = ceil(95.95)
        self.assertEqual(tc.tau([3.0]), 3.0)
        self.assertEqual(tc.tau([1.0, 1.0, 1.0, 2.0]), 2.0)                 # k = ceil(3.8) = 4
        self.assertEqual(tc.tau([2.0] * 19 + [9.0]), 2.0)                   # ties: k = 19
        self.assertEqual(tc.tau([5.0, 1.0, 4.0, 2.0, 3.0], percentile=60), 3.0)
        with self.assertRaises(ValueError):
            tc.tau([])

    def test_flagged_share_is_strict_and_counts_points(self):
        windows = {"a": {"value_b0": 1.0, "windows": {"20": [0.5, 0.9, 1.0, 0.8]}},
                   "b": {"value_b0": 2.0, "windows": {"20": [1.0, 1.9, 2.0, 2.5]}}}
        # gaps: a 0.5, 0.1, 0.0, 0.2; b 1.0, 0.1, 0.0, -0.5
        out = tc.flagged_share(["a", "b", "a", None], windows, 20, 0.2)
        self.assertEqual((out["points"], out["unsolved_points"], out["windows"], out["flagged"]),
                         (3, 1, 12, 3))                  # a twice: 0.5 (x2), b: 1.0; 0.2 is not
        self.assertEqual(out["share"], 3 / 12)
        none = tc.flagged_share(["a"], windows, 20, None)
        self.assertIsNone(none["share"])
        self.assertEqual(tc.gaps(1.0, [0.25, 1.5]), [0.75, -0.5])


# ── the time to the alarm (ADR T10, Amendment 2) ────────────────────────────────────────────
class TestTimeToAlarm(unittest.TestCase):
    def test_the_cut_into_runs(self):
        returns = [float(i) for i in range(2000)]
        runs = tc.run_prefix_means(returns)
        self.assertEqual((len(runs), {len(r) for r in runs}), (10, {20}))
        self.assertEqual(runs[0][0], statistics.fmean(range(10)))         # run 0, t = 10
        self.assertEqual(runs[0][-1], statistics.fmean(range(200)))       # run 0, t = 200
        self.assertEqual(runs[3][1], statistics.fmean(range(600, 620)))   # run 3, t = 20
        self.assertEqual(runs[9][-1], statistics.fmean(range(1800, 2000)))
        with self.assertRaises(ValueError):
            tc.run_prefix_means(returns[:1999])

    def test_s_t_and_the_first_ring(self):
        prefix = [0.5] * 20                                 # value_b0 1.0: gap 0.5 at every t
        scores = tc.run_scores(1.0, prefix)
        self.assertEqual(scores[9], 5.0)                    # t = 100: sqrt(100) * 0.5
        self.assertAlmostEqual(scores[0], 0.5 * 10 ** 0.5)
        self.assertEqual(tc.first_ring(1.0, prefix, 2.0), 20)     # sqrt(t) > 4: t > 16
        self.assertEqual(tc.first_ring(1.0, prefix, 5.0), 110)    # strict: not at t = 100
        self.assertIsNone(tc.first_ring(1.0, prefix, 100.0))
        # A run whose prefix mean comes back: the FIRST t counts.
        varying = [0.0] + [1.0] * 19                        # s_10 = sqrt(10), then 0
        self.assertEqual(tc.first_ring(1.0, varying, 3.0), 10)
        with self.assertRaises(ValueError):
            tc.run_scores(1.0, [0.5] * 19)

    def test_c_is_the_nearest_rank_95th_percentile_of_the_run_maxima(self):
        # 2 models x 10 runs = 20 runs; run maxima sqrt(200) * gap (the gap is constant).
        def model(gaps: List[float]) -> Dict[str, Any]:
            return {"value_b0": 1.0, "runs": [[1.0 - g] * 20 for g in gaps]}
        windows = {"a": model([0.1 * i for i in range(1, 11)]),
                   "b": model([0.1 * i for i in range(11, 21)])}
        c, runs = tc.ring_threshold(["a", "b"], windows)
        self.assertEqual(runs, 20)
        maxima = sorted(200 ** 0.5 * 0.1 * i for i in range(1, 21))
        self.assertAlmostEqual(c, maxima[18])               # k = ceil(0.95 * 20) = 19
        c2, runs2 = tc.ring_threshold(["a", "a", "b"], windows)    # a point counts per point
        self.assertEqual(runs2, 30)
        with self.assertRaises(RuntimeError):
            tc.ring_threshold(["a", "x"], windows)

    def test_the_three_reported_numbers(self):
        # Runs of one model: gap 0.5 rings at t = 20 under C = 2 (sqrt(t) > 4); gap 0.25 at
        # t = 70 (sqrt(t) > 8); gap 0.1 never (0.1 sqrt(200) = 1.41 < 2).
        gaps = [0.5, 0.5, 0.5, 0.25, 0.25, 0.1, 0.1, 0.1, 0.1, 0.1]
        windows = {"a": {"value_b0": 1.0, "runs": [[1.0 - g] * 20 for g in gaps]}}
        out = tc.ringing(["a", None], windows, 2.0)
        self.assertEqual((out["points"], out["unsolved_points"], out["runs"], out["ring"]),
                         (1, 1, 10, 5))
        self.assertEqual(out["share"], 0.5)
        self.assertEqual(out["median"], 20)                 # 20, 20, 20, 70, 70
        self.assertEqual(out["p90"], 70)                    # k = ceil(0.9 * 5) = 5
        # C = 4: gap 0.5 rings at t = 70 (sqrt(t) > 8), gap 0.25 never (sqrt(t) > 16).
        self.assertEqual(tc.ringing(["a"], windows, 4.0)["ring"], 3)
        none = tc.ringing(["a"], windows, 100.0)
        self.assertEqual((none["share"], none["median"], none["p90"]), (0.0, None, None))
        unknown = tc.ringing(["a"], windows, None)
        self.assertEqual((unknown["share"], unknown["ring"]), (None, None))
        self.assertEqual(tc.ringing([], windows, 2.0)["share"], None)

    def test_twenty_distinct_ringing_times(self):
        """Runs ringing at t = 10, 20, ..., 200 (one each): the median is 105 and the 90th
        percentile the 18th time, 180 (the 95th would be 190)."""
        c = 2.0
        runs = [[1.0 - c / (t - 5) ** 0.5] * 20 for t in tc.STEPS]   # gap g: rings at t
        windows = {"a": {"value_b0": 1.0, "runs": runs[:10]},
                   "b": {"value_b0": 1.0, "runs": runs[10:]}}
        self.assertEqual([tc.first_ring(1.0, r, c) for r in runs], list(tc.STEPS))
        out = tc.ringing(["a", "b"], windows, c)
        self.assertEqual((out["runs"], out["ring"], out["share"]), (20, 20, 1.0))
        self.assertEqual((out["median"], out["p90"]), (105, 180))


# ── U, R and the curves ─────────────────────────────────────────────────────────────────────
class TestCurves(unittest.TestCase):
    """Two streams, two N; start members a, a2 (the same candidate twice) and b; typed members
    c; prose empty."""
    DS, NS = (0, 1), (10, 100)
    F = {(0, 10): 1.0, (1, 10): 1.1, (0, 100): 1.3, (1, 100): 1.4}
    B = {(0, 10): 0.5, (1, 10): 0.6, (0, 100): 1.0, (1, 100): 1.2}
    VALUES: Dict[Tuple[str, int, int], Any] = {
        ("a", 0, 10): 0.2, ("b", 0, 10): 0.5, ("c", 0, 10): 1.0,
        ("a", 1, 10): tc.UNSOLVED, ("b", 1, 10): tc.UNSOLVED, ("c", 1, 10): tc.UNSOLVED,
        ("a", 0, 100): 0.8, ("b", 0, 100): 0.5, ("c", 0, 100): 1.3,
        ("a", 1, 100): 0.6, ("b", 1, 100): 0.9, ("c", 1, 100): 1.5,
    }
    START = tc.SetSpec("start:s", "s", None, (tc.Member("s1", "a"), tc.Member("s2", "a"),
                                               tc.Member("s3", "b")))
    TYPED = tc.SetSpec("s/typed", "s", "typed", (tc.Member("s1-typed", "c"),))
    PROSE = tc.SetSpec("s/prose", "s", "prose", ())

    def curves(self) -> Dict[str, Any]:
        return tc.start_curves(self.START, [self.TYPED, self.PROSE], self.VALUES, self.F,
                               self.B, self.DS, self.NS)

    def test_points(self):
        self.assertEqual(tc.u_point([0.2, 0.2, 0.5])["U"], 0.3)       # per sample
        self.assertEqual(tc.u_point([tc.UNSOLVED]), {"U": None, "solved": 0, "unsolved": 1})
        self.assertEqual(tc.u_point([]), {"U": None, "solved": 0, "unsolved": 0})
        self.assertEqual(tc.r_point([1.0, tc.UNSOLVED], 0.5),
                         {"R": 1.0, "solved": 1, "unsolved": 1, "fallback": False})
        self.assertEqual(tc.r_point([], 0.5)["R"], 0.5)
        self.assertTrue(tc.r_point([tc.UNSOLVED], 0.5)["fallback"])

    def test_the_curve(self):
        c = self.curves()
        at = {(p["d"], p["n"]): p for p in c["points"]}
        self.assertAlmostEqual(at[(0, 100)]["U"], (0.8 + 0.8 + 0.5) / 3)
        self.assertIsNone(at[(1, 10)]["U"])
        self.assertEqual(at[(1, 10)]["arms"]["typed"]["R"], 0.6)           # fallback to B
        self.assertEqual(at[(0, 10)]["arms"]["prose"]["R"], 0.5)           # empty set: B
        n10, n100 = c["curve"]
        # U is missing on stream 1 at N = 10: no U interval, no F - U, no R - U.
        self.assertIsNone(n10["U"])
        self.assertIsNone(n10["F_minus_U"])
        self.assertEqual(n10["streams_without_U"], 1)
        self.assertIsNone(n10["arms"]["typed"]["R_minus_U"])
        self.assertEqual(n10["arms"]["typed"]["fallbacks"], 1)
        # Two streams: the bootstrap interval's ends are the two values.
        u0, u1 = (0.8 + 0.8 + 0.5) / 3, (0.6 + 0.6 + 0.9) / 3
        self.assertAlmostEqual(n100["U"]["mean"], (u0 + u1) / 2)
        self.assertEqual([round(x, 9) for x in n100["F_minus_U"]["ci"]],
                         sorted([round(1.3 - u0, 9), round(1.4 - u1, 9)]))
        typed = n100["arms"]["typed"]
        self.assertEqual([round(x, 9) for x in typed["R_minus_F"]["ci"]], [0.0, 0.1])
        self.assertEqual([round(x, 9) for x in typed["R_minus_U"]["ci"]],
                         sorted([round(1.3 - u0, 9), round(1.5 - u1, 9)]))
        self.assertEqual([round(x, 9) for x in typed["R_minus_B"]["ci"]], [0.3, 0.3])
        prose = n100["arms"]["prose"]
        self.assertEqual(prose["fallbacks"], 2)
        self.assertEqual([round(x, 9) for x in prose["R_minus_B"]["ci"]], [0.0, 0.0])


# ── gate G2 items ───────────────────────────────────────────────────────────────────────────
class TestGateItems(unittest.TestCase):
    def test_item_2(self):
        def item(usable, rejected, lower, unsolved=0, incomplete=(), flagged=0):
            return tc.item_2(usable, rejected, lower, unsolved=unsolved, incomplete=incomplete,
                             clean_but_flagged=flagged)
        self.assertTrue(item(16, 13, 0.31)["passes"])
        self.assertEqual(item(16, 13, 0.31)["rejected_share"], 13 / 16)
        self.assertFalse(item(15, 15, 0.5)["passes"])               # usable
        self.assertFalse(item(20, 15, 0.5)["passes"])               # 0.75 < 0.8
        self.assertTrue(item(20, 16, 0.5)["passes"])                # 0.8 is enough
        self.assertFalse(item(20, 20, 0.30)["passes"])              # strictly above
        self.assertFalse(item(20, 20, None)["passes"])
        self.assertFalse(item(None, None, 0.5)["passes"])
        self.assertFalse(item(0, 0, 0.5)["passes"])
        # Every model solved and the row complete (ADR T10, decision 9).
        unsolved = item(20, 20, 0.5, unsolved=1)
        self.assertFalse(unsolved["passes"])
        self.assertEqual((unsolved["unsolved_points"], unsolved["reasons"]),
                         (1, ["1 points not solved"]))
        pending = item(20, 20, 0.5, incomplete=["s"])
        self.assertFalse(pending["passes"])
        self.assertEqual(pending["reasons"], ["rows not complete: s"])
        # Reported beside "rejected", which stays unexplained > 0 on the pool.
        self.assertEqual(item(20, 16, 0.5, flagged=3)["not_rejected_but_flagged"], 3)
        self.assertTrue(item(20, 16, 0.5, flagged=3)["passes"])

    def test_item_3(self):
        self.assertTrue(tc.item_3(10, incomplete=())["passes"])
        self.assertFalse(tc.item_3(9, incomplete=())["passes"])
        self.assertFalse(tc.item_3(None, incomplete=())["passes"])
        self.assertFalse(tc.item_3(12, incomplete=["s/typed"])["passes"])

    def test_item_4(self):
        def paired(typed_only: int, public_only: int, p: str) -> Dict[str, Any]:
            return {"comparison": {"typed_only": typed_only, "public_log_only": public_only,
                                   "sign_test_p_exact": p}, "reason": None}
        self.assertTrue(tc.item_4(paired(5, 0, "1/32"))["passes"])
        self.assertFalse(tc.item_4(paired(6, 1, "1/16"))["passes"])        # p = 0.0625
        self.assertFalse(tc.item_4(paired(4, 0, "1/16"))["passes"])        # difference 4
        self.assertFalse(tc.item_4(paired(5, 0, "1/20"))["passes"])        # p < 0.05 strictly
        item = tc.item_4({"comparison": None, "reason": "not every row is complete"})
        self.assertFalse(item["passes"])
        self.assertEqual(item["reason"], "not every row is complete")
        self.assertFalse(tc.item_4(None)["passes"])

    def test_item_5(self):
        def item(rf, ru, uu=0, ur=0, incomplete=(), repaired=12):
            return tc.item_5(rf, ru, unsolved_u=uu, unsolved_r=ur, fallbacks=0,
                             incomplete=incomplete, repaired=repaired)
        self.assertTrue(item(-0.04, 0.31)["passes"])
        self.assertFalse(item(-0.05, 0.31)["passes"])
        self.assertFalse(item(-0.04, 0.30)["passes"])
        self.assertFalse(item(None, 0.5)["passes"])
        self.assertFalse(item(0.0, 0.5, uu=1)["passes"])
        self.assertFalse(item(0.0, 0.5, ur=2)["passes"])
        self.assertEqual(item(0.0, 0.5, uu=1, ur=2)["reasons"], ["3 points not solved"])
        self.assertFalse(item(0.0, 0.5, incomplete=["s/typed"])["passes"])
        self.assertEqual(tc.item_5(0.0, 0.5, unsolved_u=0, unsolved_r=0, fallbacks=4,
                                   incomplete=(), repaired=1)["fallbacks"], 4)
        # No repaired model: R is T8's tabular return everywhere, and the item does not pass.
        empty = item(0.0, 0.5, repaired=0)
        self.assertFalse(empty["passes"])
        self.assertEqual(empty["reasons"], ["no repaired model"])

    def test_item_6(self):
        def share(x, unsolved=0):
            return {"share": x, "unsolved_points": unsolved}
        def item(d, f, du=0, fu=0, incomplete=()):
            return tc.item_6(share(d, du), share(f, fu), incomplete=incomplete,
                             detection_not_repaired=share(0.7))
        self.assertTrue(item(0.80, 0.10)["passes"])
        self.assertFalse(item(0.79, 0.05)["passes"])
        self.assertFalse(item(0.9, 0.11)["passes"])
        self.assertFalse(item(None, 0.0)["passes"])
        self.assertFalse(item(0.9, 0.0, du=1)["passes"])
        self.assertFalse(item(0.9, 0.0, fu=1)["passes"])
        self.assertFalse(item(0.9, 0.0, incomplete=["s"])["passes"])
        self.assertEqual(item(0.9, 0.0)["detection_not_repaired_as_written"], 0.7)
        self.assertEqual(item(0.9, 0.0)["window"], 50)
        self.assertFalse(tc.item_6(share(0.9), None, incomplete=())["passes"])

    def test_item_7(self):
        # The record shape `solved_records` gives (T9's `_audit` plus the evaluation): no "file".
        good = {"tables_sha256": "t", "policy_sha256": "p", "alpha_vectors": 3, "value_b0": 1.0,
                "audit": {"passes": True}, "solver": {}, "evaluation": {"faults": 0}}
        records = {"a": good, "b": good, "c": dict(good, audit={"passes": False}),
                   "d": dict(good, evaluation={"faults": 2})}             # "e": not solved
        def item(keys, incomplete=()):
            return tc.item_7(keys, records, incomplete=incomplete)
        ok = item(["a", "b", "a"])
        self.assertTrue(ok["passes"])
        self.assertEqual((ok["points"], ok["models"], ok["solved_models"]), (3, 2, 2))
        self.assertEqual(item(["a", "c"])["audits_failed"], ["m-c"])
        self.assertFalse(item(["a", "c"])["passes"])
        self.assertFalse(item(["a", "d"])["passes"])
        self.assertEqual(item(["a", "d", "d"])["faults"], 2)                # per model
        self.assertFalse(item(["a", "e"])["passes"])       # not solved
        self.assertEqual(item(["a", "e", "e"])["unsolved_points"], 2)
        self.assertFalse(item(["a", None])["passes"])      # not compiled
        self.assertFalse(item([])["passes"])               # no repaired model
        self.assertFalse(item(["a"], incomplete=["s/prose"])["passes"])

    def test_the_paired_table(self):
        a = [{"sample": i, "repaired": i <= 6} for i in range(1, 9)]
        b = [{"sample": i, "repaired": i in (1, 7)} for i in range(1, 9)]
        t = tc.paired_table(a, b)
        self.assertEqual((t["first_only"], t["second_only"], t["difference"], t["first"],
                          t["second"]), (5, 1, 4, 6, 2))
        self.assertEqual(t["sign_test_p_exact"], "7/64")


# ── T9's alarm points (the committed T9 file) ───────────────────────────────────────────────
class TestT9AlarmPoints(unittest.TestCase):
    def test_the_points(self):
        doc = json.loads(tc.t9_file().read_text(encoding="utf-8"))
        points = tc.t9_alarm_points(doc)
        # From T9's file, not from the code under test: the consistent candidates of the gated
        # set (11), each on the 20 streams at N = 100 (220 points), and their distinct models.
        consistent = [c["candidate"] for c in doc["candidates"]
                      if c["set"] == GATED and c["pool"]["consistent"]]
        self.assertEqual(len(consistent), 11)
        mine = [(e["candidate"], e["d"], e["model"]) for e in doc["index"]
                if e["candidate"] in consistent and e["n"] == 100]
        self.assertEqual(len(mine), 11 * 20)
        self.assertEqual(len(points), 220)
        self.assertEqual(sorted(points), sorted(mine))
        distinct = {k for _, _, k in mine}
        self.assertEqual(len(distinct), 140)
        self.assertEqual({k for _, _, k in points}, distinct)
        candidates = list(dict.fromkeys(c for c, _, _ in points))
        self.assertEqual(len(candidates), 11)
        self.assertEqual(candidates[0], "gemma4-31b-cloud-s01")
        self.assertEqual([d for c, d, _ in points if c == candidates[0]], list(range(20)))
        records = {m["key"]: m for m in doc["models"]}
        self.assertTrue(all("evaluation" in records[k] for _, _, k in points))


# ── the stand-ins ───────────────────────────────────────────────────────────────────────────
REDUCED_DS = (0, 1, 2, 3, 4)
REDUCED_NS = (20, 100)


class TestStandInSets(unittest.TestCase):
    def test_the_sets(self):
        sets = tc.stand_in_sets()
        self.assertEqual([s.name for s in sets.sets],
                         ["start:stand-in", "stand-in/typed", "stand-in/prose"])
        info = {i["candidate"]: i for i in sets.info}
        self.assertEqual(sorted(info), ["control", "patch-a", "patch-a-b"])
        self.assertEqual((info["patch-a-b"]["true_structure"], info["patch-a-b"]["one_shake"]),
                         (True, False))
        self.assertEqual((info["patch-a"]["true_structure"], info["patch-a"]["one_shake"]),
                         (False, True))
        self.assertEqual((info["control"]["true_structure"], info["control"]["one_shake"]),
                         (False, False))
        self.assertEqual(tc.replay_choice(sets), tc.Member("patch-a-b", "patch-a-b"))

    def test_patch_a_b_is_t8s_fit_model_on_the_reduced_grid(self):
        c = {x.id: x for x in tc.stand_in_sets().candidates}["patch-a-b"]
        for d in REDUCED_DS:
            stream = t8_data.stream(d, max(REDUCED_NS))
            for n in REDUCED_NS:
                with self.subTest(d=d, n=n):
                    _, entry = t9c.compiled(tc.fit_at(c, d, n, stream), c)
                    _, t8_tables = t8_learning.fit_model(d, n)
                    self.assertEqual(entry["model"], t9c.model_key(t8_tables))


# ── the miniature pipeline (no Julia) ───────────────────────────────────────────────────────
MINI_DS = (0, 1)
MINI_NS = (20, 100)
TAU = {10: 0.4, 20: 0.3, 50: 0.2}
RING_C = 2.0


def fake_solved(models: Dict[str, Dict[str, Any]], grids: List[Dict[str, Any]],
                bad: Tuple[str, ...]) -> Dict[str, Dict[str, Any]]:
    """Injected solve and evaluation: the models of the candidates in `bad` return 0.5 (their
    windows 0.5, value_b0 1.4), the others 1.3 (windows 1.3); windows at N = 100 only, as
    `evaluate` keeps them."""
    owner = {r["model"]: g["candidate"] for g in grids for r in g["rows"]}
    at_gate = {r["model"] for g in grids for r in g["rows"] if r["n"] == tc.GATE_N}
    out = {}
    for key in models:
        mean = 0.5 if owner[key] in bad else 1.3
        out[key] = {"tables_sha256": "t" * 64, "policy_sha256": "p" * 64, "alpha_vectors": 3,
                    "value_b0": 1.4, "audit": {"passes": True},
                    "evaluation": {"mean_return": mean, "outcomes": {"halted": 0},
                                   "faults": 0, "discrepancies": 0},
                    "solver": {"name": "fake"},
                    "replay": {"seeds": [0, 199], "mean_return": mean}}
        if key in at_gate:
            out[key]["windows"] = {str(w): [mean] * (2000 // w) for w in tc.WINDOW_SIZES}
            out[key]["runs"] = [[mean] * len(tc.STEPS) for _ in range(tc.RUNS)]
    return out


class TestMiniPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import test_t10_harness as mini
        cls.mini = mini
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        h.prepare(mini.RUN, mini.PLAN, mini.SETUP, root=cls.root)
        mini.run_mini(cls.root, [])
        cls.summary = h.summary(mini.RUN, mini.PLAN, mini.SETUP, root=cls.root)
        (h.summary_path(mini.RUN, cls.root)).write_text(h.dumps(cls.summary), encoding="utf-8")
        starts = {r.row: h.start_models(mini.RUN, mini.PLAN, mini.SETUP, r.row, cls.root)
                  for r in mini.PLAN.start_rows}
        cls.sets = tc.build_sets(cls.summary, starts, mini.PLAN, h.control_document(),
                                 mini.SETUP.data().evidence)
        cls.streams = t9c.streams()
        cls.grids = tc.grid(list(cls.sets.candidates), cls.streams, MINI_DS, MINI_NS)
        cls.models = tc.distinct_models(cls.grids)
        cls.solved = fake_solved(cls.models, cls.grids, ("gemma4-31b-cloud-s01",))
        F, B = t9c.t8_points(t8_learning.load())
        cls.F, cls.B = F, B
        cls.doc, cls.windows = tc.document(
            cls.sets, cls.grids, cls.models, cls.solved, F, B, tau=TAU,
            provenance={"run": mini.RUN}, summary=cls.summary, ring_c=RING_C, ds=MINI_DS,
            ns=MINI_NS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_sets(self):
        members = {s.name: [(m.sample, m.candidate) for m in s.members] for s in self.sets.sets}
        start = "gemma4-31b-cloud-s01"
        # The start sample 1 wrote the control model: one candidate for both; s02 is unusable.
        self.assertEqual(members, {
            f"start:{GATED}": [(start, start)],
            f"{GATED}/typed": [("gemma4-31b-cloud-s01-typed", "gemma4-31b-cloud-s01-typed")],
            "control:start": [("control", start)],
            "control/typed": [("control-s01-typed", "gemma4-31b-cloud-s01-typed")],
            "control/prose": [], "control/public_log": []})
        info = {i["candidate"]: i for i in self.sets.info}
        self.assertTrue(info["gemma4-31b-cloud-s01-typed"]["true_structure"])
        self.assertFalse(info[start]["true_structure"])
        self.assertEqual(len(self.sets.candidates), 2)

    def test_the_grid_has_every_point(self):
        self.assertEqual(len(self.grids), 2 * len(MINI_DS))
        self.assertEqual(len(self.doc["index"]), 2 * len(MINI_DS) * len(MINI_NS))
        start = [g for g in self.grids if g["candidate"] == "gemma4-31b-cloud-s01"]
        # No data check: the control model leaves transitions unexplained and is compiled anyway.
        self.assertTrue(all(r["unexplained"] > 0 and r["status"] == "ok"
                            for g in start for r in g["rows"]))
        tc.check_repaired_explain_everything(self.sets, self.grids)
        self.assertEqual(sum(m["points"] for m in self.models.values()), 8)
        bad = [dict(g, rows=[dict(r, unexplained=1) for r in g["rows"]]) for g in self.grids]
        with self.assertRaises(AssertionError):
            tc.check_repaired_explain_everything(self.sets, bad)

    def test_the_curves_and_the_alarm(self):
        gated = self.doc["curves"][GATED]["curve"][1]
        self.assertEqual(gated["n"], 100)
        self.assertAlmostEqual(gated["U"]["mean"], 0.5)
        self.assertAlmostEqual(gated["arms"]["typed"]["R"]["mean"], 1.3)
        control = self.doc["curves"]["control"]["curve"][1]
        self.assertEqual(control["arms"]["prose"]["fallbacks"], len(MINI_DS))     # empty: B
        self.assertAlmostEqual(control["arms"]["prose"]["R"]["mean"],
                               statistics.fmean(self.B[(d, 100)] for d in MINI_DS))
        alarm = self.doc["alarm"]["sets"]
        # Start: gap 0.9 > TAU everywhere; typed: gap 0.1 below every TAU.
        self.assertEqual(alarm[f"start:{GATED}"]["20"],
                         {"w": 20, "points": 2, "unsolved_points": 0, "windows": 200,
                          "flagged": 200, "share": 1.0})
        self.assertEqual(alarm[f"{GATED}/typed"]["20"]["share"], 0.0)
        self.assertEqual(alarm["control/prose"]["20"]["windows"], 0)
        self.assertIsNone(alarm["control/prose"]["20"]["share"])
        self.assertEqual(sorted(self.windows["models"]),
                         sorted({r["model"] for g in self.grids for r in g["rows"]
                                 if r["n"] == 100}))
        self.assertEqual(self.doc["alarm"]["tau"], {"10": 0.4, "20": 0.3, "50": 0.2})

    def test_the_gate_block(self):
        g = self.doc["gate"][GATED]
        self.assertTrue(g["gated"])
        self.assertTrue(g["summary_complete"])
        self.assertEqual((g["item_2"]["usable"], g["item_2"]["rejected"]), (1, 1))
        self.assertFalse(g["item_2"]["passes"])                  # 1 of 16
        self.assertEqual(g["item_3"]["repaired"], 1)
        self.assertEqual(g["item_4"]["reason"], "no paired comparison")    # typed row only
        self.assertTrue(g["item_6"]["passes"])
        self.assertEqual((g["item_6"]["detection"], g["item_6"]["false_alarms"]), (1.0, 0.0))
        # Item 7 reads all three arms; the mini run has the typed row only.
        self.assertFalse(g["item_7"]["passes"])
        self.assertEqual(g["item_7"]["incomplete_rows"],
                         [f"{GATED}/prose", f"{GATED}/public_log"])
        self.assertEqual(g["item_7"]["points"], len(MINI_DS) * len(MINI_NS))
        self.assertEqual(g["item_7"]["unsolved_points"], 0)
        # The time to the alarm (Amendment 2): start gap 0.9, s_t = 0.9 sqrt(t) > 2 from t = 10
        # on; typed gap 0.1: at most 0.1 sqrt(200) = 1.41, never rings.
        ring = self.doc["alarm"]["ring"]
        self.assertEqual(ring["C"], RING_C)
        self.assertEqual(ring["sets"][f"start:{GATED}"],
                         {"points": 2, "unsolved_points": 0, "runs": 20, "ring": 20,
                          "share": 1.0, "median": 10, "p90": 10})
        self.assertEqual(ring["sets"][f"{GATED}/typed"]["share"], 0.0)
        self.assertIsNone(ring["sets"][f"{GATED}/typed"]["median"])
        self.assertFalse(g["passes"])
        self.assertFalse(self.doc["gate"]["control"]["gated"])
        self.assertEqual(self.doc["gate"]["control"]["item_4"]["typed_only"], 1)
        repair = self.doc["repair"]["control"]
        self.assertEqual(repair["arms"]["typed"]["true_structure"], 1)
        self.assertEqual(repair["arms"]["prose"]["repaired"], 0)
        self.assertEqual(repair["typed_minus_prose"]["comparison"]["first_only"], 1)
        self.assertEqual(self.doc["alarm"]["start_models_not_repaired_as_written"]
                         [f"start:{GATED}"]["20"]["share"], 1.0)

    def test_the_document_is_deterministic_and_written(self):
        again, windows = tc.document(
            self.sets, self.grids, self.models, self.solved, self.F, self.B, tau=TAU,
            provenance={"run": self.mini.RUN}, summary=self.summary, ring_c=RING_C, ds=MINI_DS,
            ns=MINI_NS)
        self.assertEqual(tc.dumps(again), tc.dumps(self.doc))
        self.assertEqual(tc.dumps(windows), tc.dumps(self.windows))
        self.assertEqual(self.doc["format"], "maaos-t10-repair-curves/1")
        self.assertEqual(list(self.doc), ["format", "settings", "sets", "candidates", "models",
                                          "index", "curves", "alarm", "gate", "repair",
                                          "replay"])
        replay = self.doc["replay"]
        self.assertEqual(replay["sample"], "gemma4-31b-cloud-s01-typed")
        self.assertEqual([p["n"] for p in replay["points"]], list(MINI_NS))
        with tempfile.TemporaryDirectory() as tmp:
            work, out = pathlib.Path(tmp) / "work", pathlib.Path(tmp) / "out"
            (work / tc.TABLES_DIR).mkdir(parents=True)
            for p in replay["points"]:
                (work / tc.TABLES_DIR / (t9c.model_stem(p["model"])
                                         + t8_learning.POLICY_SUFFIX)).write_text("{}\n")
            names = tc.write_results(self.doc, self.windows, work, out)
            self.assertEqual(names, [f"gemma4-31b-cloud-s01-typed-d00-n{n:03d}.policy.json"
                                     for n in MINI_NS])
            self.assertEqual((out / tc.RESULT_FILE).read_text(encoding="utf-8"),
                             tc.dumps(self.doc))
            lines: List[str] = []
            self.assertEqual(tc.main(["--report", str(out / tc.RESULT_FILE)], out=lines.append),
                             0)
        self.assertIn("Gate G2 on gemma4:31b-cloud (gated", "\n".join(lines))
        self.assertIn("- overall (items 2-7 and a complete summary): FAIL", lines)

    def test_the_every_arm_share_of_item_6(self):
        """ADR T10, Amendment 6, point 5: item 6 over the repaired models of every arm, in the
        result file only for a run that declares it (v3), in the report for any run; the gated
        numbers and every other byte unchanged."""
        every, _ = tc.document(
            self.sets, self.grids, self.models, self.solved, self.F, self.B, tau=TAU,
            provenance={"run": self.mini.RUN}, summary=self.summary, ring_c=RING_C, ds=MINI_DS,
            ns=MINI_NS, every_arm=True)
        for start in self.doc["gate"]:
            item, plain = every["gate"][start]["item_6"], self.doc["gate"][start]["item_6"]
            self.assertNotIn("false_alarms_every_arm", plain)
            added = item.pop("false_alarms_every_arm")
            self.assertEqual(item, plain)
            flagged, windows, share = tc.every_arm_share(self.doc, start)
            self.assertEqual((added["flagged"], added["windows"], added["share"]),
                             (flagged, windows, share))
            self.assertEqual(sorted(added), ["flagged", "share", "unsolved_points", "windows"])
        self.assertEqual(tc.dumps(every["gate"]), tc.dumps(self.doc["gate"]))
        # control/typed: one member, two streams, 2000 / 50 = 40 windows each.
        self.assertEqual(tc.every_arm_share(self.doc, "control")[:2], (0, 80))
        self.assertEqual([tc.declares_every_arm(h.plan_of(r)) for r in sorted(h.PLANS)],
                         [False, False, False, True])
        self.assertEqual(tc.plan_samples_of(h.plan_of("t10test2")),
                         {GATED: 20, f"{GATED}/typed": 20, f"{GATED}/prose": 20,
                          f"{GATED}/public_log": 20})
        lines: List[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / tc.RESULT_FILE
            path.write_text(tc.dumps(self.doc), encoding="utf-8")
            self.assertEqual(tc.main(["--report", str(path)], out=lines.append), 0)
        self.assertIn("  item 6 over the repaired models of every arm (reported, not gated): "
                      "0.0000 (0/80)", "\n".join(lines).splitlines())

    def test_run_sets_replays_the_summary(self):
        mini = self.mini
        with mock.patch.object(h, "plan_of", lambda run: mini.PLAN), \
                mock.patch.dict(h.SETUPS, {"wedge_incomplete": mini.SETUP}):
            sets, summary, sha = tc.run_sets(mini.RUN, self.root)
            self.assertEqual(tc.dumps(summary), tc.dumps(self.summary))
            self.assertEqual([s.members for s in sets.sets], [s.members for s in self.sets.sets])
            self.assertEqual(sha, t8_learning.sha256(
                h.summary_path(mini.RUN, self.root).read_bytes()))
            with tempfile.TemporaryDirectory() as tmp:
                other = pathlib.Path(tmp) / mini.RUN
                import shutil
                shutil.copytree(self.root / mini.RUN, other)
                path = h.summary_path(mini.RUN, pathlib.Path(tmp))
                path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    tc.run_sets(mini.RUN, pathlib.Path(tmp))

    def test_a_run_off_the_wedge_is_refused_before_any_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(h, "summary_path",
                                   side_effect=AssertionError("read")):
                with self.assertRaises(SystemExit) as caught:
                    tc.run_sets("t10dev1", pathlib.Path(tmp))
        self.assertIn("CoopGrid-Wedge-PO", str(caught.exception))

    def test_a_fresh_tables_directory_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "x.tables.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                tc.write_tables(d, {}, {}, ())


# ── a run with an unusable start sample (offline, scripted answers) ─────────────────────────

class TestOneStartPipeline(unittest.TestCase):
    """A run shaped as t10test2 (ADR T10, Amendment 6): one start row and its three arms on
    samples 21-22, prompt v3, no control rows; the evaluation document, its every-arm share and
    the report (injected solves, no Julia). Both start samples write the control model; typed
    repairs both (A then B), prose repairs sample 21 only, public_log none: two arms with
    repaired members (2 and 1). The injected windows flag 3 windows of 50 per point of the
    repaired model, at a gap of 0.3 (above TAU W=50 0.2, below TAU W=10 0.4)."""

    def test_the_document_and_the_report(self):
        from tests import test_t10_harness as mini
        from tests.test_t10_repair import A, B

        class Start(mini.StartWriter):
            def complete(self, request: Any, sample: int, /) -> str:
                return super().complete(request, 1)

        class Writer(mini.RepairWriter):
            def complete(self, request: Any, sample: int, /) -> str:
                if self.row.arm == rp.PROSE and sample == 22:
                    self.SCRIPTS = {rp.PROSE: [mini.INVALID] * (2 * rp.ROUNDS_V2)}
                elif self.row.arm != rp.PUBLIC_LOG:
                    self.SCRIPTS = {self.row.arm: [A, B]}
                else:
                    self.SCRIPTS = {rp.PUBLIC_LOG: [mini.INVALID] * (2 * rp.ROUNDS_V2)}
                return super().complete(request, sample)
        plan = h.RunPlan("wedge_incomplete", (
            h.StartRow(GATED, GATED, (21, 22), "start"),
            *(h.RepairRow(GATED, GATED, arm, (21, 22), "repair") for arm in rp.ARMS),
        ), prompt="v3")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(mini.RUN, plan, mini.SETUP, root=root)
            h.run_plan(mini.RUN, plan, mini.SETUP,
                       start_writer=lambda row: Start(row.model),
                       repair_writer=lambda row: Writer(row, []), root=root,
                       log=lambda s: None)
            summary = h.summary(mini.RUN, plan, mini.SETUP, root=root)
            starts = {r.row: h.start_models(mini.RUN, plan, mini.SETUP, r.row, root)
                      for r in plan.start_rows}
        sets = tc.build_sets(summary, starts, plan, None, mini.SETUP.data().evidence)
        self.assertEqual([s.name for s in sets.sets],
                         [f"start:{GATED}", *(f"{GATED}/{arm}" for arm in rp.ARMS)])
        self.assertEqual([[m.sample for m in s.members] for s in sets.sets],
                         [["gemma4-31b-cloud-s21", "gemma4-31b-cloud-s22"],
                          ["gemma4-31b-cloud-s21-typed", "gemma4-31b-cloud-s22-typed"],
                          ["gemma4-31b-cloud-s21-prose"], []])
        grids = tc.grid(list(sets.candidates), t9c.streams(), MINI_DS, MINI_NS)
        models = tc.distinct_models(grids)
        solved = fake_solved(models, grids, ("gemma4-31b-cloud-s21",))
        repaired = {m.candidate for s in sets.sets[1:] for m in s.members}
        owner = {r["model"]: g["candidate"] for g in grids for r in g["rows"]}
        for key, entry in solved.items():
            if owner[key] in repaired and "windows" in entry:
                fifty = entry["windows"][str(tc.GATE_WINDOW)]
                entry["windows"][str(tc.GATE_WINDOW)] = [1.1] * 3 + fifty[3:]
        F, B_ = t9c.t8_points(t8_learning.load())
        doc, _ = tc.document(sets, grids, models, solved, F, B_, tau=TAU,
                             provenance={"run": "t10test2-shaped"}, summary=summary,
                             ring_c=RING_C, plan_samples=tc.plan_samples_of(plan), ds=MINI_DS,
                             ns=MINI_NS, every_arm=tc.declares_every_arm(plan))
        self.assertEqual(sorted(doc["gate"]), [GATED])
        item = doc["gate"][GATED]["item_6"]
        fifty = str(tc.GATE_WINDOW)
        # 40 windows of 50 per point, two points (streams) per member, 3 flagged per point:
        # typed 12 of 160, prose 6 of 80, public_log none.
        self.assertEqual([(doc["alarm"]["sets"][f"{GATED}/{arm}"][fifty]["flagged"],
                           doc["alarm"]["sets"][f"{GATED}/{arm}"][fifty]["windows"])
                          for arm in rp.ARMS], [(12, 160), (6, 80), (0, 0)])
        self.assertEqual(item["false_alarms"], 12 / 160)
        self.assertEqual(item["false_alarms_every_arm"],
                         {"flagged": 18, "windows": 240, "share": 0.075, "unsolved_points": 0})
        self.assertEqual(tc.every_arm_share(doc, GATED), (18, 240, 0.075))
        lines = tc.report(doc)
        self.assertIn(f"Gate G2 on {GATED} (gated; summary complete: True):", lines)
        self.assertEqual([x for x in lines if "every arm (reported, not gated)" in x],
                         ["  item 6 over the repaired models of every arm (reported, not gated): "
                          "0.0750 (18/240)"])

    def test_the_stored_t10test1_file(self):
        """The committed t10test1 result file (read only): the gated start's every-arm share."""
        doc = json.loads((tc.RESULTS / tc.RESULT_FILE).read_text(encoding="utf-8"))
        self.assertEqual(tc.every_arm_share(doc, GATED)[:2], (2040, 23200))
        self.assertNotIn("false_alarms_every_arm", doc["gate"][GATED]["item_6"])


class TestUnusableStartSamples(unittest.TestCase):
    """Four gated samples on the S2 miniature setup: sample 2 writes no JSON twice (unusable:
    no start model after the feedback round); samples 1, 3 and 4 write the control model. The
    typed arm repairs 1 and 3 (patches A then B); the public log repairs 3 only; prose and
    sample 4 get invalid answers. Through the real `h.run_plan`, `h.summary`, `tc.run_sets`,
    `tc.check_sets_against_summary` with `tc.plan_samples_of(plan)` and `tc.document`."""
    RUN = "unusable"
    SAMPLES = (1, 2, 3, 4)
    REPAIRED = {"typed": (1, 3), "public_log": (3,), "prose": ()}
    summary: Dict[str, Any]

    @classmethod
    def setUpClass(cls):
        from tests import test_t10_harness as mini
        from tests.test_t10_repair import A, B
        cls.mini = mini
        cls.plan = h.RunPlan("wedge_incomplete", (
            h.StartRow(GATED, GATED, cls.SAMPLES, "start"),
            *(h.RepairRow(GATED, GATED, arm, cls.SAMPLES, "repair") for arm in tc.ARMS),
        ), prompt="v2")
        repaired = cls.REPAIRED

        class StartWriter:
            def __init__(self, model: str) -> None:
                self.model = model
                self.records: List[Any] = []

            def complete(self, request: Any, sample: int, /) -> str:
                kind = "revise" if isinstance(request, mini.ReviseRequest) else "write"
                answer = "no JSON here" if sample == 2 else json.dumps(h.control_document())
                self.records.append(mini._record(request, sample, kind, self.model, answer))
                return answer

        class RepairWriter:
            def __init__(self, row: Any) -> None:
                self.row = row
                self.model = row.model
                self.asked: Dict[int, int] = {}
                self.records: List[Any] = []

            def complete(self, request: Any, sample: int, /) -> str:
                i = self.asked.get(sample, 0)
                self.asked[sample] = i + 1
                script = [A, B] if sample in repaired[self.row.arm] else []
                answer = script[i] if i < len(script) else mini.INVALID
                kind = ("repair_revise" if isinstance(request, rp.RepairReviseRequest)
                        else "repair")
                self.records.append(mini._record(request, sample, kind, self.model, answer))
                return answer

        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        h.prepare(cls.RUN, cls.plan, mini.SETUP, root=cls.root)
        h.run_plan(cls.RUN, cls.plan, mini.SETUP, start_writer=lambda row: StartWriter(row.model),
                   repair_writer=lambda row: RepairWriter(row), root=cls.root,
                   log=lambda s: None)
        cls.summary = h.summary(cls.RUN, cls.plan, mini.SETUP, root=cls.root)
        h.summary_path(cls.RUN, cls.root).write_text(h.dumps(cls.summary), encoding="utf-8")
        with mock.patch.object(h, "plan_of", lambda run: cls.plan), \
                mock.patch.dict(h.SETUPS, {"wedge_incomplete": mini.SETUP}):
            cls.sets, replayed, _ = tc.run_sets(cls.RUN, cls.root)
        assert tc.dumps(replayed) == tc.dumps(cls.summary)
        grids = tc.grid(list(cls.sets.candidates), t9c.streams(), MINI_DS, MINI_NS)
        models = tc.distinct_models(grids)
        solved = fake_solved(models, grids, ("gemma4-31b-cloud-s01",))
        F, B_ = t9c.t8_points(t8_learning.load())
        cls.doc, _ = tc.document(cls.sets, grids, models, solved, F, B_, tau=TAU,
                                 provenance={}, summary=cls.summary, ring_c=RING_C,
                                 plan_samples=tc.plan_samples_of(cls.plan), ds=MINI_DS,
                                 ns=MINI_NS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def row(self, name: str) -> Dict[str, Any]:
        return self.summary["rows"][name]

    def test_1_the_summary_and_the_guard(self):
        self.assertTrue(self.summary["complete"])
        self.assertEqual(self.summary["missing"], [])
        start = self.row(GATED)
        self.assertEqual([x["sample"] for x in start["samples"]], list(self.SAMPLES))
        unusable = start["samples"][1]
        self.assertEqual(unusable["sample"], 2)
        self.assertEqual(unusable["verdict"], "rejected")       # no model after the revise
        self.assertNotIn("pool", unusable)                  # no model, no pool verdict
        self.assertEqual(start["totals"]["usable"], 3)
        # Each arm row holds the unusable sample: "no start model", not repaired, no rounds.
        for arm in tc.ARMS:
            arm_row = self.row(f"{GATED}/{arm}")
            self.assertTrue(arm_row["complete"], arm)
            self.assertEqual([x["sample"] for x in arm_row["samples"]], list(self.SAMPLES))
            s2 = arm_row["samples"][1]
            self.assertEqual((s2["state"], s2["verdict"], s2["start"], s2["repaired"]),
                             (h.NO_START, h.NO_START, None, False))
            self.assertNotIn("rounds", s2)
            self.assertEqual(arm_row["totals"]["with_start_model"], 3)
            self.assertEqual(arm_row["totals"]["repaired"], len(self.REPAIRED[arm]))
        # The guard agrees: no HarnessFault on this legitimate run.
        tc.check_sets_against_summary(self.sets, self.summary, tc.plan_samples_of(self.plan))
        self.assertEqual(tc.plan_samples_of(self.plan),
                         {name: 4 for name in [GATED] + [f"{GATED}/{a}" for a in tc.ARMS]})

    def test_2_item_2_counts_usable_of_the_plan(self):
        item = self.doc["gate"][GATED]["item_2"]
        self.assertEqual((item["usable"], item["rejected"], item["rejected_share"]),
                         (3, 3, 1.0))                     # 3 of the plan's 4; over the 3 usable
        self.assertEqual(item["not_rejected_but_flagged"], 0)

    def test_3_item_3_counts_repaired_samples(self):
        item = self.doc["gate"][GATED]["item_3"]
        self.assertEqual(item["repaired"], 2)               # samples 1 and 3; 2 is not repaired
        typed = self.row(f"{GATED}/typed")
        self.assertEqual(len(typed["samples"]), 4)          # the denominator is the plan's N
        self.assertEqual([x["repaired"] for x in typed["samples"]], [True, False, True, False])

    def test_4_the_pairing_ignores_the_unusable_sample(self):
        comparison = self.summary["paired"][GATED]["comparison"]
        self.assertEqual(comparison["samples"][1],
                         {"sample": 2, "typed": False, "public_log": False})
        # By hand: typed {1, 3}, public log {3}: typed-only 1 (sample 1), public-only 0; the
        # sign test has n = 1 (samples 2, 3 and 4 are not discordant): p = 1/2.
        self.assertEqual((comparison["typed"], comparison["public_log"],
                          comparison["typed_only"], comparison["public_log_only"],
                          comparison["sign_test_p_exact"]), (2, 1, 1, 0, "1/2"))
        item = self.doc["gate"][GATED]["item_4"]
        self.assertEqual((item["typed_only"], item["public_log_only"], item["difference"],
                          item["p"]), (1, 0, 1, "1/2"))

    def test_5_the_start_set_and_the_detection_population(self):
        start = self.sets.by_name()[f"start:{GATED}"]
        self.assertEqual([m.sample for m in start.members],
                         ["gemma4-31b-cloud-s01", "gemma4-31b-cloud-s03",
                          "gemma4-31b-cloud-s04"])
        typed = self.sets.by_name()[f"{GATED}/typed"]
        self.assertEqual([m.sample for m in typed.members],
                         ["gemma4-31b-cloud-s01-typed", "gemma4-31b-cloud-s03-typed"])
        alarm = self.doc["alarm"]["sets"][f"start:{GATED}"][str(tc.GATE_WINDOW)]
        self.assertEqual((alarm["points"], alarm["unsolved_points"]), (3 * len(MINI_DS), 0))
        point = {(p["d"], p["n"]): p for p in self.doc["curves"][GATED]["points"]}
        self.assertEqual(point[(0, 100)]["solved"] + point[(0, 100)]["unsolved"], 3)

    def test_6_a_start_sample_not_asked_yet_leaves_the_summary_incomplete(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shutil.copytree(self.root / self.RUN, root / self.RUN)
            stored = root / self.RUN / "gemma4-31b-cloud" / "s04.json"
            self.assertTrue(stored.exists())
            stored.unlink()                                 # sample 4 never asked
            out = h.summary(self.RUN, self.plan, self.mini.SETUP, root=root)
        self.assertFalse(out["complete"])
        self.assertFalse(out["rows"][GATED]["complete"])
        self.assertEqual(out["rows"][GATED]["samples"][3]["verdict"], "missing")
        self.assertIn({"row": GATED, "sample": 4, "state": "missing"}, out["missing"])
        for arm in tc.ARMS:
            self.assertIn({"row": f"{GATED}/{arm}", "sample": 4, "state": "start not stored"},
                          out["missing"])
        # The asked-and-unusable sample 2 is final, not missing.
        self.assertFalse(any(m["sample"] == 2 for m in out["missing"]))
        self.assertIsNone(out["paired"][GATED]["comparison"])


# ── the whole gate on hand-made parts ───────────────────────────────────────────────────────
def _key(*parts: Any) -> str:
    return hashlib.sha256("-".join(map(str, parts)).encode("utf-8")).hexdigest()


def _windows(mean: float, flagged_at: Tuple[int, ...]) -> Dict[str, List[float]]:
    """Window means averaging `mean`: constant for W not in `flagged_at`; for W in it, half the
    windows 0.5 above and half 0.5 below (so their shares differ per W)."""
    out = {}
    for w in tc.WINDOW_SIZES:
        k = 2000 // w
        out[str(w)] = ([mean + 0.5] * (k // 2) + [mean - 0.5] * (k // 2)
                       if w in flagged_at else [mean] * k)
    return out


def _record(mean: float, value_b0: float) -> Dict[str, Any]:
    """A solved record in the shape `solved_records` gives (no "file")."""
    return {"tables_sha256": "t" * 64, "policy_sha256": "p" * 64, "alpha_vectors": 3,
            "value_b0": value_b0, "audit": {"passes": True}, "solver": {"name": "fake"},
            "evaluation": {"mean_return": mean, "outcomes": {}, "faults": 0,
                           "discrepancies": 0},
            "replay": {"mean_return": mean}}


class TestWholeGate(unittest.TestCase):
    """Gate items 2-7 wired from `document()` on hand-made parts. 20 usable start samples:
    1-18 and 20 wrote candidate `start` (wrong; sample 20 explains the pool but keeps a flagged
    pair), sample 19 wrote `startok` (repaired as written). The typed arm repairs samples 1-12
    (candidate `rep`), prose 1-10 (`rep2`), public log 1-2 (`rep3`), each with its own returns.
    Streams 0-2, N = 20 and 100. At N = 100, with TAU 0.4 / 0.3 / 0.2: `start` is flagged in all
    its windows of 50 and in half of those of 10 and 20 (gap 0.6, or 0.1 / 1.1); `startok`,
    `rep2` and `rep3` never (gap 0.1); `rep` in half of its windows of 20 only."""
    DS, NS = (0, 1, 2), (20, 100)
    U = {(0, 20): 0.3, (1, 20): 0.35, (2, 20): 0.4, (0, 100): 0.50, (1, 100): 0.55,
         (2, 100): 0.45}
    R = {(0, 20): 1.0, (1, 20): 1.05, (2, 20): 1.1, (0, 100): 1.30, (1, 100): 1.32,
         (2, 100): 1.28}
    R2 = {p: v - 0.2 for p, v in R.items()}
    R3 = {p: v - 0.4 for p, v in R.items()}
    OK = {p: v + 0.01 for p, v in R.items()}
    F = {(0, 20): 1.2, (1, 20): 1.2, (2, 20): 1.25, (0, 100): 1.31, (1, 100): 1.30,
         (2, 100): 1.30}
    B = {p: 1.0 for p in F}
    TAU = {10: 0.4, 20: 0.3, 50: 0.2}
    SLUG = "gemma4-31b-cloud"
    REPAIRED = {"typed": range(1, 13), "prose": range(1, 11), "public_log": range(1, 3)}
    ARM_CANDIDATE = {"typed": "rep", "prose": "rep2", "public_log": "rep3"}

    def values(self, cid: str) -> Dict[Tuple[int, int], float]:
        return {"start": self.U, "startok": self.OK, "rep": self.R, "rep2": self.R2,
                "rep3": self.R3}[cid]

    def u(self, d: int, n: int) -> float:
        return statistics.fmean([self.U[(d, n)]] * 19 + [self.OK[(d, n)]])

    def parts(self) -> Dict[str, Any]:
        import types
        from shared.versioning import ModelVersion
        ids = ("start", "startok", "rep", "rep2", "rep3")

        def candidate(cid: str) -> Any:
            domain: Any = types.SimpleNamespace(model_version=ModelVersion(0, cid))
            problem: Any = None                  # `document()` reads only the version
            return t9c.Candidate(cid, cid, domain, problem)
        cands = tuple(candidate(c) for c in ids)
        info = tuple({"candidate": c.id, "document_sha256": _key(c.id), "first_sample": c.id,
                      "first_set": c.id, "evidence_key": None,
                      "true_structure": c.id == "rep", "one_shake": False} for c in cands)
        sets = [tc.SetSpec(f"start:{GATED}", GATED, None, tuple(
            tc.Member(f"{self.SLUG}-s{n:02d}", "startok" if n == 19 else "start")
            for n in range(1, 21)))]
        sets += [tc.SetSpec(f"{GATED}/{arm}", GATED, arm, tuple(
            tc.Member(f"{self.SLUG}-s{n:02d}-{arm}", self.ARM_CANDIDATE[arm])
            for n in self.REPAIRED[arm])) for arm in tc.ARMS]
        grids: List[Dict[str, Any]] = [{"candidate": cid, "d": d, "rows": [
            {"n": n, "unexplained": 5 if cid == "start" else 0, "model": _key(cid, d, n),
             "states": 10, "status": "ok"} for n in self.NS]} for cid in ids for d in self.DS]
        solved = {}
        for g in grids:
            for row in g["rows"]:
                cid = g["candidate"]
                mean = self.values(cid)[(g["d"], row["n"])]
                rec = _record(mean, mean + (0.6 if cid == "start" else 0.1))
                if row["n"] == 100:
                    rec["windows"] = _windows(mean, {"start": (10, 20), "rep": (20,)}.get(
                        cid, ()))
                    rec["runs"] = [[mean] * 20 for _ in range(10)]
                solved[row["model"]] = rec
        start_samples = [{"sample": n, "verdict": "usable", "pool": {
            "unexplained": 0 if n in (19, 20) else 7,
            "flagged": [{"literal": "wedged(door)"}] if n == 20 else [],
            "repaired": n == 19}} for n in range(1, 21)]
        rows: Dict[str, Any] = {GATED: {"complete": True, "totals": {"usable": 20},
                                        "samples": start_samples}}
        for arm in tc.ARMS:
            rows[f"{GATED}/{arm}"] = {
                "complete": True,
                "totals": {"repaired": len(self.REPAIRED[arm]), "with_start_model": 20},
                "samples": [{"sample": n, "repaired": n in self.REPAIRED[arm], "rounds": [{}],
                             "stop": "no_evidence"} for n in range(1, 21)]}
        summary = {"complete": True, "rows": rows, "paired": {GATED: {"comparison": {
            "typed_only": 10, "public_log_only": 0, "sign_test_p_exact": "1/1024"},
            "reason": None}}}
        plan_samples = {name: 20 for name in rows}
        return {"sets": tc.Sets(cands, tuple(sets), info), "grids": grids, "solved": solved,
                "summary": summary, "plan_samples": plan_samples}

    def gate(self, parts: Dict[str, Any]) -> Dict[str, Any]:
        models = tc.distinct_models(parts["grids"])
        doc, _ = tc.document(parts["sets"], parts["grids"], models, parts["solved"], self.F,
                             self.B, tau=self.TAU, provenance={}, summary=parts["summary"],
                             ring_c=2.0, plan_samples=parts["plan_samples"], ds=self.DS,
                             ns=self.NS)
        return doc

    def items(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in doc["gate"][GATED].items() if k.startswith("item_")}

    def test_the_gate_passes(self):
        doc = self.gate(self.parts())
        g = doc["gate"][GATED]
        self.assertEqual({k: v["passes"] for k, v in self.items(doc).items()},
                         {f"item_{i}": True for i in range(2, 8)})
        self.assertTrue(g["passes"])
        self.assertEqual((g["item_2"]["rejected"], g["item_2"]["not_rejected_but_flagged"]),
                         (18, 1))
        # Item 7: the three arms' candidates (rep, rep2, rep3) x 3 streams x 2 N.
        self.assertEqual((g["item_7"]["points"], g["item_7"]["models"]), (18, 18))
        self.assertEqual((g["item_5"]["fallbacks"], g["item_5"]["repaired_models"]), (0, 12))

    def test_an_incomplete_summary_does_not_pass(self):
        parts = self.parts()
        parts["summary"]["complete"] = False          # every row complete, a call missing
        doc = self.gate(parts)
        self.assertTrue(all(v["passes"] for v in self.items(doc).values()))
        self.assertFalse(doc["gate"][GATED]["summary_complete"])
        self.assertFalse(doc["gate"][GATED]["passes"])

    def test_items_2_and_5_read_the_lower_bound_at_n_100(self):
        g = self.gate(self.parts())["gate"][GATED]

        def lower(values: List[float], end: int = 0) -> float:
            return t8_learning.interval(values)["ci"][end]
        f_u = [self.F[(d, 100)] - self.u(d, 100) for d in self.DS]
        r_f = [self.R[(d, 100)] - self.F[(d, 100)] for d in self.DS]
        r_u = [self.R[(d, 100)] - self.u(d, 100) for d in self.DS]
        self.assertEqual(g["item_2"]["lower_bound_f_minus_u"], lower(f_u))
        self.assertEqual(g["item_5"]["lower_bound_r_minus_f"], lower(r_f))
        self.assertEqual(g["item_5"]["lower_bound_r_minus_u"], lower(r_u))
        # The mutations these values exclude: the upper bound, R - F and R - U swapped, N = 20,
        # and another arm's R (prose: rep2).
        for v in (f_u, r_f, r_u):
            self.assertNotEqual(lower(v), lower(v, 1))
        self.assertNotEqual(lower(r_f), lower(r_u))
        self.assertNotEqual(lower(r_f), lower([self.R[(d, 20)] - self.F[(d, 20)]
                                               for d in self.DS]))
        self.assertNotEqual(lower(f_u), lower([self.F[(d, 20)] - self.u(d, 20)
                                               for d in self.DS]))
        self.assertNotEqual(lower(r_f), lower([self.R2[(d, 100)] - self.F[(d, 100)]
                                               for d in self.DS]))

    def test_item_6_reads_the_windows_of_50_of_all_usable_start_models(self):
        doc = self.gate(self.parts())
        alarm = doc["alarm"]["sets"]
        # Start: `start` (19 members) flagged in all windows of 50, half of those of 10 and 20;
        # `startok` (1 member) never.
        self.assertEqual({w: alarm[f"start:{GATED}"][w]["share"] for w in ("10", "20", "50")},
                         {"10": 0.475, "20": 0.475, "50": 0.95})
        # Typed: flagged in half of its windows of 20 only.
        self.assertEqual({w: alarm[f"{GATED}/typed"][w]["share"] for w in ("10", "20", "50")},
                         {"10": 0.0, "20": 0.5, "50": 0.0})
        item = doc["gate"][GATED]["item_6"]
        self.assertEqual((item["window"], item["detection"], item["false_alarms"]),
                         (50, 0.95, 0.0))
        # Not repaired as written: sample 19 left out, the 19 `start` members remain.
        self.assertEqual(item["detection_not_repaired_as_written"], 1.0)
        self.assertEqual(doc["alarm"]["start_models_not_repaired_as_written"]
                         [f"start:{GATED}"]["50"]["points"], 19 * len(self.DS))
        self.assertTrue(item["passes"])

    def test_an_unsolved_member_fails_the_items_that_read_it(self):
        parts = self.parts()
        del parts["solved"][_key("start", 1, 100)]     # the start candidate, stream 1, N = 100
        g = self.gate(parts)["gate"][GATED]
        for item in ("item_2", "item_5", "item_6"):
            self.assertFalse(g[item]["passes"], item)
            self.assertIn("19 points not solved", g[item]["reasons"], item)   # 19 members
        self.assertTrue(g["item_7"]["passes"])                                # not repaired
        parts = self.parts()
        del parts["solved"][_key("rep", 2, 20)]        # a repaired model, N = 20
        g = self.gate(parts)["gate"][GATED]
        self.assertTrue(g["item_5"]["passes"])          # N = 100 only
        self.assertFalse(g["item_7"]["passes"])
        self.assertEqual(g["item_7"]["unsolved_points"], 1)

    def test_an_incomplete_row_fails_the_items_that_read_it(self):
        def passes(row: str) -> Dict[str, bool]:
            parts = self.parts()
            parts["summary"]["rows"][row]["complete"] = False
            g = self.gate(parts)["gate"][GATED]
            return {k: g[k]["passes"] for k in ("item_2", "item_3", "item_5", "item_6",
                                                 "item_7")}
        self.assertEqual(passes(GATED), {"item_2": False, "item_3": True, "item_5": False,
                                         "item_6": False, "item_7": True})
        self.assertEqual(passes(f"{GATED}/typed"),
                         {"item_2": True, "item_3": False, "item_5": False, "item_6": False,
                          "item_7": False})
        self.assertEqual(passes(f"{GATED}/prose"),        # item 7 reads all three arms
                         {"item_2": True, "item_3": True, "item_5": True, "item_6": True,
                          "item_7": False})

    def test_item_7_fails_on_a_failed_audit_and_names_the_model(self):
        parts = self.parts()
        key = _key("rep2", 0, 100)                       # the prose arm's model
        parts["solved"][key] = dict(parts["solved"][key], audit={"passes": False})
        g = self.gate(parts)["gate"][GATED]
        self.assertFalse(g["item_7"]["passes"])
        self.assertEqual(g["item_7"]["audits_failed"], [t9c.model_stem(key)])
        self.assertTrue(g["item_5"]["passes"])             # typed is clean

    def test_item_5_needs_a_repaired_model(self):
        parts = self.parts()
        sets = parts["sets"]
        parts["sets"] = tc.Sets(sets.candidates, tuple(
            tc.SetSpec(s.name, s.start, s.arm, ()) if s.arm == "typed" else s
            for s in sets.sets), sets.info)
        for x in parts["summary"]["rows"][f"{GATED}/typed"]["samples"]:
            x["repaired"] = False
        g = self.gate(parts)["gate"][GATED]
        self.assertFalse(g["item_5"]["passes"])
        self.assertIn("no repaired model", g["item_5"]["reasons"])
        self.assertEqual(g["item_5"]["fallbacks"], 3)    # R is B on the three streams

    def test_the_sets_must_match_the_summary_and_the_plan(self):
        def fault(change: Any) -> str:
            parts = self.parts()
            change(parts)
            with self.assertRaises(tc.HarnessFault) as caught:
                self.gate(parts)
            return str(caught.exception)

        def cut(name: str) -> Any:
            def change(parts: Dict[str, Any]) -> None:
                sets = parts["sets"]
                parts["sets"] = tc.Sets(sets.candidates, tuple(
                    tc.SetSpec(s.name, s.start, s.arm, s.members[:1]) if s.name == name else s
                    for s in sets.sets), sets.info)
            return change

        def rows_cut(parts: Dict[str, Any]) -> None:
            for arm in tc.ARMS:
                row = parts["summary"]["rows"][f"{GATED}/{arm}"]
                row["samples"] = row["samples"][:12]
        self.assertIn(f"start:{GATED}", fault(cut(f"start:{GATED}")))
        self.assertIn(f"{GATED}/typed", fault(cut(f"{GATED}/typed")))
        text = fault(rows_cut)
        self.assertIn("12 samples, the plan has 20", text)


def alarm_parts(c_gap: float = 0.3) -> Tuple[List[Tuple[str, int, str]], Dict[str, Any]]:
    """Two points of two models with windows and runs that average their mean returns."""
    points = [("g-s01", 0, _key("t9", 0)), ("g-s01", 1, _key("t9", 1))]
    solved = {}
    for i, (_, _, k) in enumerate(points):
        mean = 1.0 + 0.1 * i
        solved[k] = {"policy_sha256": f"p{i}", "value_b0": mean + c_gap, "alpha_vectors": 3,
                     "evaluation": {"mean_return": mean, "faults": 0},
                     "windows": _windows(mean, (10,)), "runs": [
                         [mean - 0.2] * 19 + [mean - 0.1] if r % 2 else
                         [mean + 0.2] * 19 + [mean + 0.1] for r in range(10)],
                     "solver": {"name": "fake"}}
    return points, solved


def fake_t9(points: List[Tuple[str, int, str]], solved: Dict[str, Any],
            tables: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """A T9 result file whose consistent gated candidate g-s01 gives `points` (g-s02 is not
    consistent), with the models' policy, value_b0 and mean return."""
    return {"candidates": [{"candidate": "g-s01", "set": GATED, "pool": {"consistent": True}},
                           {"candidate": "g-s02", "set": GATED,
                            "pool": {"consistent": False}}],
            "index": [{"candidate": c, "d": d, "n": 100, "model": k} for c, d, k in points]
            + [{"candidate": "g-s02", "d": 0, "n": 100, "model": _key("x")}],
            "models": [{"key": k, "status": "ok",
                        "tables_sha256": (tables or {}).get(k, "t"),
                        "policy_sha256": solved[k]["policy_sha256"],
                        "value_b0": solved[k]["value_b0"], "alpha_vectors": 3,
                        "evaluation": {"mean_return": solved[k]["evaluation"]["mean_return"]}}
                       for k in dict.fromkeys(k for _, _, k in points)]}


class FakeAlarm:
    """A fake T9 file and the alarm document computed from it, written in a directory."""

    def __init__(self, directory: pathlib.Path) -> None:
        self.points, self.solved = alarm_parts()
        self.t9 = directory / "t9.json"
        self.t9.write_text(json.dumps(fake_t9(self.points, self.solved)), encoding="utf-8")
        self.doc = tc.alarm_document("t9.json", t8_learning.sha256(self.t9.read_bytes()),
                                     self.points, self.solved)
        self.path = directory / tc.ALARM_T9_FILE
        self.write(self.doc)

    def write(self, doc: Dict[str, Any]) -> None:
        self.path.write_text(tc.dumps(doc), encoding="utf-8")


def recomputed(doc: Dict[str, Any]) -> Dict[str, Any]:
    """TAU, C and the counts of an alarm document recomputed from its points and models."""
    windows = {m["key"]: m for m in doc["models"]}
    keys = [p["model"] for p in doc["points"]]
    for w in tc.WINDOW_SIZES:
        values, _ = tc.point_gaps(keys, windows, w)
        doc["tau"][str(w)] = tc.tau(values)
        doc["counts"]["windows"][str(w)] = len(values)
    doc["ring"]["C"], doc["counts"]["runs"] = tc.ring_threshold(keys, windows)
    doc["counts"]["points"], doc["counts"]["models"] = len(keys), len(windows)
    return doc


COMMITTED_ALARM = tc.RESULTS / tc.ALARM_T9_FILE


class TestAlarmFile(unittest.TestCase):
    def test_the_committed_file_loads_through_every_check(self):
        """docs/thesis/results/t10/alarm_t9.json (ADR T10, Amendment 4) against T9's committed
        result file."""
        taus, c, sha = tc.load_alarm(COMMITTED_ALARM)
        self.assertEqual(taus[50], 0.24214649577350533)
        self.assertEqual(c, 2.927468005052886)
        self.assertEqual((taus[10], taus[20]), (0.42202585126057746, 0.3419493035424004))
        self.assertEqual(sha, t8_learning.sha256(COMMITTED_ALARM.read_bytes()))
        tc.check_alarm_source(COMMITTED_ALARM)

    def test_a_reduced_self_consistent_file_is_refused(self):
        doc = json.loads(COMMITTED_ALARM.read_text(encoding="utf-8"))
        doc["points"] = doc["points"][:20]
        kept = {p["model"] for p in doc["points"]}
        doc["models"] = [m for m in doc["models"] if m["key"] in kept]
        recomputed(doc)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / tc.ALARM_T9_FILE
            path.write_text(tc.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                tc.load_alarm(path)
        text = str(caught.exception)
        self.assertIn("points: 20 stored, T9's file gives 220", text)
        self.assertIn("models: not the distinct models", text)
        self.assertNotIn("tau.", text)                   # it is self-consistent

    def test_the_document_and_its_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAlarm(pathlib.Path(tmp))
            doc = fake.doc
            self.assertEqual(doc["counts"], {"points": 2, "models": 2,
                                             "windows": {"10": 400, "20": 200, "50": 80},
                                             "runs": 20})
            self.assertEqual(doc["source"]["evaluation_version"],
                             "coopgrid-wedge-po-t9-m-{key[:16]}.r1 (tests.t9_curves."
                             "model_version, as T9 evaluated them)")
            taus, c, sha = tc.load_alarm(fake.path, fake.t9)
            self.assertEqual(taus, {int(w): v for w, v in doc["tau"].items()})
            self.assertEqual(c, doc["ring"]["C"])
            self.assertEqual(sha, t8_learning.sha256(fake.path.read_bytes()))
            self.assertEqual(tc.load_tau(fake.path, fake.t9), (taus, sha))

            def broken(change: Any, recompute: bool = False) -> str:
                d = json.loads(tc.dumps(doc))
                change(d)
                fake.write(recomputed(d) if recompute else d)
                with self.assertRaises(ValueError) as caught:
                    tc.load_alarm(fake.path, fake.t9)
                return str(caught.exception)
            self.assertIn("tau.20", broken(lambda d: d["tau"].update({"20": 0.31})))
            self.assertIn("ring.C", broken(lambda d: d["ring"].update(C=d["ring"]["C"] + 1)))
            self.assertIn("percentile", broken(lambda d: d.update(percentile=90)))
            self.assertIn("window_sizes", broken(lambda d: d.update(window_sizes=[10, 20])))
            self.assertIn("rule", broken(lambda d: d.update(rule="another")))
            self.assertIn("ring.runs", broken(lambda d: d["ring"].update(runs=5)))
            self.assertIn("counts", broken(lambda d: d["counts"].update(points=3)))
            self.assertIn("not an alarm_t9 file", broken(lambda d: d.update(format="other")))
            # Against T9's file, even when TAU, C and the counts are recomputed.
            self.assertIn("source.sha256", broken(
                lambda d: d["source"].update(sha256="0" * 64), True))
            self.assertIn("source.n", broken(lambda d: d["source"].update(n=50), True))
            self.assertIn("source.run", broken(lambda d: d["source"].update(run="pilot"), True))
            self.assertIn("evaluation_seeds", broken(
                lambda d: d.update(evaluation_seeds=[0, 999]), True))
            self.assertIn("policy_sha256", broken(
                lambda d: d["models"][0].update(policy_sha256="x"), True))
            self.assertIn("value_b0", broken(lambda d: d["models"][0].update(
                value_b0=d["models"][0]["value_b0"] + 0.5), True))
            self.assertIn("windows are not 2000 seeds", broken(
                lambda d: d["models"][0]["windows"].update(
                    {"50": d["models"][0]["windows"]["50"] * 2}), True))
            self.assertIn("runs are not 10 x 20", broken(
                lambda d: d["models"][0].update(runs=d["models"][0]["runs"][:5] * 2
                                                + [d["models"][0]["runs"][0][:19]])))

            # A run's full-length mean changed and C recomputed: only `check_run_means` sees it
            # (the maximum of s_t of that run is at t = 10, t = 200 does not move C).
            def run_mean(d: Dict[str, Any]) -> None:
                d["models"][0]["runs"][1][-1] += 0.05
            self.assertIn("runs average", broken(run_mean, True))
            # A window mean changed: the window means no longer average the mean return.
            self.assertIn("window means", broken(
                lambda d: d["models"][0]["windows"]["50"].__setitem__(0, 9.0), True))

    def test_alarm_t9_offline(self):
        """`alarm_t9` with the fits and tables, the solve and the evaluation injected."""
        points, solved = alarm_parts()
        tables = {k: f"t{i}" for i, (_, _, k) in enumerate(points)}
        t9doc = fake_t9(points, solved, tables)

        def run(theirs: Dict[str, Any], mine: Dict[str, Any], tables_: Dict[str, str]) -> Any:
            with tempfile.TemporaryDirectory() as tmp:
                t9 = pathlib.Path(tmp) / "t9.json"
                t9.write_text(json.dumps(theirs), encoding="utf-8")
                with mock.patch.object(tc, "alarm_tables", return_value=tables_), \
                        mock.patch.object(t9c, "solve") as solve, \
                        mock.patch.object(tc, "solved_records", return_value=mine) as rec:
                    try:
                        doc = tc.alarm_t9(pathlib.Path(tmp) / "w", "J", 1, log=lambda s: None,
                                          t9_path=t9)
                    except RuntimeError as e:
                        return e, solve.call_count, rec
                    # Its own output loads against its own T9 file.
                    path = pathlib.Path(tmp) / tc.ALARM_T9_FILE
                    path.write_text(tc.dumps(doc), encoding="utf-8")
                    tc.load_alarm(path, t9)
                    return doc, solve.call_count, rec

        doc, solves, rec = run(t9doc, solved, tables)
        self.assertEqual(solves, 1)
        # T9's models are evaluated under T9's own version (`t9_curves.model_version`).
        label = rec.call_args.args[2]
        k0 = points[0][2]
        self.assertEqual(label(k0), t9c.model_version(k0))
        self.assertNotEqual(label(k0), tc.evaluation_version(k0))
        self.assertEqual(doc["source"]["sha256"],
                         t8_learning.sha256(json.dumps(t9doc).encode("utf-8")))
        self.assertEqual(doc["source"]["file"], "t9.json")     # outside the repo: the name
        self.assertEqual(doc["points"], [{"candidate": c, "d": d, "model": k}
                                         for c, d, k in points])
        # Each mismatch raises; a tables mismatch before the solve.
        error, solves, _ = run(t9doc, solved, dict(tables, **{k0: "other"}))
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("tables files differ", str(error))
        self.assertEqual(solves, 0)
        for field, value in (("policy_sha256", "other"), ("value_b0", 9.0),
                             ("alpha_vectors", 4)):
            mine = dict(solved, **{k0: dict(solved[k0], **{field: value})})
            error, _, _ = run(t9doc, mine, tables)
            self.assertIsInstance(error, RuntimeError, field)
            self.assertIn(field, str(error))
        mine = dict(solved, **{k0: dict(solved[k0], evaluation={"mean_return": 1.5,
                                                                "faults": 0})})
        error, _, _ = run(t9doc, mine, tables)
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("mean_return", str(error))
        self.assertIn("window means", str(error))       # the windows average 1.0, not 1.5


class TestSolvedRecords(unittest.TestCase):
    """`solved_records` with T9's audit and the evaluation injected through `_map`: its own
    post-processing (the version passed, the window and run means checked) runs."""

    def run_it(self, windows: Dict[str, List[float]], runs: List[List[float]]) -> Any:
        keys = [_key("a"), _key("b")]
        tasks: List[Any] = []

        def fake_map(fn: Any, items: List[Any], workers: int) -> List[Any]:
            if fn is t9c._audit:
                return [{"policy_sha256": "p", "audit": {"passes": True}} for _ in items]
            tasks.extend(items)
            return [{"evaluation": {"mean_return": 1.0, "faults": 0}, "windows": windows,
                     "runs": runs} for _ in items]
        with mock.patch.object(t8_learning, "_map", side_effect=fake_map):
            out = tc.solved_records(keys, pathlib.Path("/nowhere"), tc.evaluation_version,
                                    keys, [], 1, lambda s: None)
        return out, tasks, keys

    def test_the_version_and_the_checks(self):
        good_runs = [[1.0] * 20 for _ in range(10)]
        out, tasks, keys = self.run_it(_windows(1.0, (20,)), good_runs)
        self.assertEqual(sorted(out), sorted(keys))
        self.assertEqual([t[2] for t in tasks], [tc.evaluation_version(k) for k in keys])
        bad = _windows(1.0, ())
        bad["50"][0] = 2.0
        with self.assertRaises(RuntimeError):
            self.run_it(bad, good_runs)
        with self.assertRaises(RuntimeError):
            self.run_it(_windows(1.0, ()), [[1.0] * 19 + [1.5] for _ in range(10)])

    def test_the_evaluation_version_is_pinned(self):
        key = _key("m")
        self.assertEqual(str(tc.evaluation_version(key)),
                         f"coopgrid-wedge-po-t10-m-{key[:16]}.r1")
        self.assertEqual(tc.EVALUATION_VERSION.replace("<first 16 hex of the model key>",
                                                       key[:16]),
                         str(tc.evaluation_version(key)))
        self.assertEqual(tc.T9_EVALUATION_VERSION.replace("{key[:16]}", key[:16]),
                         str(t9c.model_version(key)))


class TestRegenerateWiring(unittest.TestCase):
    """`--regenerate` offline: the committed alarm file checked and passed on (TAU and C), the
    plan's sample counts, the provenance; the run, the grid and the writing injected."""

    def test_the_wiring(self):
        from tests import test_t10_harness as mini
        captured: Dict[str, Any] = {}

        def fake_evaluate(sets: Any, workdir: Any, julia: Any, workers: Any,
                          **kwargs: Any) -> Any:
            captured.update(kwargs, julia=julia, workers=workers)
            return {"doc": 1}, {"windows": 1}
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with mock.patch.object(tc, "run_sets", return_value=("SETS", {"s": 1}, "r" * 64)), \
                    mock.patch.object(tc, "evaluate", side_effect=fake_evaluate), \
                    mock.patch.object(tc, "write_results") as write, \
                    mock.patch.object(h, "plan_of", lambda run: mini.PLAN):
                doc = tc.regenerate("mini", root, root / "w", root / "o", COMMITTED_ALARM, "J",
                                    3, lambda s: None)
        taus, c, sha = tc.load_alarm(COMMITTED_ALARM)
        self.assertEqual(doc, {"doc": 1})
        self.assertEqual(captured["tau"], taus)
        self.assertEqual(captured["ring_c"], c)
        self.assertEqual(captured["summary"], {"s": 1})
        self.assertEqual(captured["plan_samples"], tc.plan_samples_of(mini.PLAN))
        self.assertEqual((captured["julia"], captured["workers"]), ("J", 3))
        prov = captured["provenance"]
        self.assertEqual(prov["alarm_t9"], {"file": "docs/thesis/results/t10/alarm_t9.json",
                                            "sha256": sha})
        self.assertEqual(prov["t9_reference"]["file"],
                         "docs/thesis/results/t9/generation_curves.json")
        self.assertEqual(prov["repair"], {"file": "repair.json", "sha256": "r" * 64})
        self.assertEqual(write.call_args.args[:2], ({"doc": 1}, {"windows": 1}))


class TestCommandLine(unittest.TestCase):
    def test_alarm_t9_writes_its_file_where_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAlarm(pathlib.Path(tmp))
            work, out = pathlib.Path(tmp) / "w", pathlib.Path(tmp) / "o"
            lines: List[str] = []
            with mock.patch.object(tc, "alarm_t9", return_value=fake.doc) as called:
                self.assertEqual(tc.main(["--alarm-t9", str(work), "--out", str(out),
                                          "--julia", "J", "--workers", "3"],
                                         out=lines.append), 0)
            self.assertEqual(called.call_args.args[1:3], ("J", 3))
            path = out / tc.ALARM_T9_FILE
            self.assertEqual(path.read_text(encoding="utf-8"), tc.dumps(fake.doc))
            self.assertEqual(tc.load_tau(path, fake.t9)[0],
                             {int(w): v for w, v in fake.doc["tau"].items()})
            self.assertFalse((work / tc.ALARM_T9_FILE).exists())

    def test_regenerate_needs_a_run(self):
        with self.assertRaises(SystemExit):
            tc.main(["--regenerate", "/nonexistent-work"])

    def test_the_alarm_file_must_come_from_the_current_t9_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeAlarm(pathlib.Path(tmp))
            self.assertIsNone(tc.check_alarm_source(fake.path, fake.t9))
            other = pathlib.Path(tmp) / "other.json"
            other.write_bytes(fake.t9.read_bytes() + b" ")
            with self.assertRaises(SystemExit) as caught:
                tc.check_alarm_source(fake.path, other)
            self.assertIn("run --alarm-t9 again", str(caught.exception))
            # --regenerate refuses before it reads the run (against the real T9 file).
            with mock.patch.object(tc, "run_sets") as run_sets:
                with self.assertRaises(SystemExit):
                    tc.main(["--regenerate", str(pathlib.Path(tmp) / "w"), "--run", "t10x",
                             "--alarm", str(fake.path)])
            run_sets.assert_not_called()
            self.assertFalse((pathlib.Path(tmp) / "w").exists())

    def test_provenance_names_the_file_read(self):
        self.assertEqual(tc.provenance_file(tc.t9_file()),
                         "docs/thesis/results/t9/generation_curves.json")
        self.assertEqual(tc.provenance_file(tc.REPO / "docs" / ".." / "docs" / "x.json"),
                         "docs/x.json")
        self.assertEqual(tc.provenance_file(pathlib.Path("/elsewhere/alarm.json")),
                         "alarm.json")                  # outside: the file name, never a path

    def test_write_results_refuses_other_policies(self):
        doc = {"replay": {"points": []}}
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            (out / tc.POLICY_DIR).mkdir(parents=True)
            (out / tc.POLICY_DIR / ("foreign" + t8_learning.POLICY_SUFFIX)).write_text("{}")
            with self.assertRaises(RuntimeError):
                tc.write_results(doc, {}, pathlib.Path(tmp) / "work", out)
            self.assertFalse((out / tc.RESULT_FILE).exists())

    def test_load_tau_refuses_another_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "x.json"
            path.write_text(json.dumps({"format": "other", "tau": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.load_tau(path)


# ── opt-in: the stand-ins end to end with Julia ─────────────────────────────────────────────
@unittest.skipUnless(JULIA, "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) for the stand-in "
                            "grid with Julia")
class TestStandInsWithJulia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        julia = os.environ.get("MAAOS_JULIA_BIN", "julia")
        sets = tc.stand_in_sets()
        with tempfile.TemporaryDirectory() as work:
            cls.doc, cls.windows = tc.evaluate(sets, pathlib.Path(work), julia,
                                               min(16, os.cpu_count() or 1), tau=None,
                                               provenance={"run": "stand-ins"}, ds=REDUCED_DS,
                                               ns=REDUCED_NS, log=lambda s: None)
        cls.models = {m["key"]: m for m in cls.doc["models"]}
        cls.keys: Dict[str, List[str]] = {e["candidate"]: [] for e in cls.doc["index"]}
        for e in cls.doc["index"]:
            if e["n"] == 100:
                cls.keys[e["candidate"]].append(e["model"])

    def test_the_stand_ins_end_to_end(self):
        F, _ = t9c.t8_points(t8_learning.load())
        values = {(e["candidate"], e["d"], e["n"]):
                  self.models[e["model"]]["evaluation"]["mean_return"] for e in self.doc["index"]}
        for d in REDUCED_DS:
            for n in REDUCED_NS:
                with self.subTest(d=d, n=n):
                    self.assertEqual(values[("patch-a-b", d, n)], F[(d, n)])
        control = statistics.fmean(values[("control", d, 100)] for d in REDUCED_DS)
        f100 = statistics.fmean(F[(d, 100)] for d in REDUCED_DS)
        self.assertGreater(f100 - control, 0.30)
        self.assertTrue(all(self.models[k]["audit"]["passes"] for k in self.keys["patch-a-b"]))

    def test_the_alarm_separates_them(self):
        """TAU and C come from alarm_t9.json (T9's models), never from the model tested here:
        without the file (`MAAOS_T10_ALARM` or the committed one) this test is skipped."""
        path = pathlib.Path(os.environ.get("MAAOS_T10_ALARM", tc.RESULTS / tc.ALARM_T9_FILE))
        if not path.exists():
            self.skipTest(f"no alarm file at {path} (run --alarm-t9, set MAAOS_T10_ALARM)")
        taus, c, _ = tc.load_alarm(path)
        w = str(tc.GATE_WINDOW)
        share = tc.flagged_share(self.keys["control"], self.windows["models"], tc.GATE_WINDOW,
                                 taus[tc.GATE_WINDOW])["share"]
        false = tc.flagged_share(self.keys["patch-a-b"], self.windows["models"],
                                 tc.GATE_WINDOW, taus[tc.GATE_WINDOW])["share"]
        ring = tc.ringing(self.keys["control"], self.windows["models"], c)
        print(f"\nstand-ins: TAU({w}) {taus[tc.GATE_WINDOW]:.4f}, C {c:.4f}; flagged: control "
              f"{share}, patch A+B {false}; control rings {ring['share']} (median "
              f"{ring['median']}, p90 {ring['p90']}), patch A+B rings "
              f"{tc.ringing(self.keys['patch-a-b'], self.windows['models'], c)['share']}")
        # Gate item 6's thresholds on W = 50 (measured on 5 streams: control 0.92, A+B 0.0).
        self.assertGreaterEqual(share, tc.GATE_DETECTION)
        self.assertLessEqual(false, tc.GATE_FALSE_ALARMS)


if __name__ == "__main__":
    unittest.main()
