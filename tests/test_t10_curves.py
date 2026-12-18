"""Phase T10, subtask S3: the evaluation harness `tests/t10_curves.py` (ADR
`docs/decisions/T10_REPAIR.md`, decisions 7, 9 and 10; gate G2 items 2-7).

Offline (no Julia, no LLM):

- the pure parts with hand-made numbers: U, R and its fallback to B, the curve intervals, the
  window cutting, the percentile rule, the flagged shares, each gate item both ways, the paired
  table, the thresholds pinned;
- T9's alarm points read from T9's committed result file;
- the stand-in sets: the hand-written patch A+B gives T8's fit model at every point of a reduced
  grid, patch A is numerically `one_shake`;
- a miniature pipeline on the S2 miniature run (`tests.test_t10_harness`): the candidate sets
  from the replayed summary, the grid with no data check, the distinct models, and the document
  assembled with injected solved records (as `tests/test_t9_curves.py` does), written and read
  back by the report.

Opt-in (`MAAOS_JULIA=1`, `MAAOS_JULIA_BIN`): the stand-ins end to end on a reduced grid.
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
from typing import Any, Dict, List, Tuple
from unittest import mock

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
        self.assertEqual((tc.WINDOW_SIZES, tc.GATED_WINDOW, tc.PERCENTILE), ((10, 20, 50), 20, 95))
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
        self.assertTrue(tc.item_2(16, 13, 0.31)["passes"])
        self.assertEqual(tc.item_2(16, 13, 0.31)["rejected_share"], 13 / 16)
        self.assertFalse(tc.item_2(15, 15, 0.5)["passes"])               # usable
        self.assertFalse(tc.item_2(20, 15, 0.5)["passes"])               # 0.75 < 0.8
        self.assertTrue(tc.item_2(20, 16, 0.5)["passes"])                # 0.8 is enough
        self.assertFalse(tc.item_2(20, 20, 0.30)["passes"])              # strictly above
        self.assertFalse(tc.item_2(20, 20, None)["passes"])
        self.assertFalse(tc.item_2(None, None, 0.5)["passes"])
        self.assertFalse(tc.item_2(0, 0, 0.5)["passes"])

    def test_item_3(self):
        self.assertTrue(tc.item_3(10)["passes"])
        self.assertFalse(tc.item_3(9)["passes"])
        self.assertFalse(tc.item_3(None)["passes"])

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
        self.assertTrue(tc.item_5(-0.04, 0.31)["passes"])
        self.assertFalse(tc.item_5(-0.05, 0.31)["passes"])
        self.assertFalse(tc.item_5(-0.04, 0.30)["passes"])
        self.assertFalse(tc.item_5(None, 0.5)["passes"])

    def test_item_6(self):
        self.assertTrue(tc.item_6(0.80, 0.10)["passes"])
        self.assertFalse(tc.item_6(0.79, 0.05)["passes"])
        self.assertFalse(tc.item_6(0.9, 0.11)["passes"])
        self.assertFalse(tc.item_6(None, 0.0)["passes"])

    def test_item_7(self):
        good = {"audit": {"passes": True}, "evaluation": {"faults": 0}, "file": "m-a"}
        records = {"a": good, "b": dict(good, file="m-b"),
                   "c": {"audit": {"passes": False}, "evaluation": {"faults": 0}, "file": "m-c"},
                   "d": dict(good, evaluation={"faults": 2}, file="m-d"),
                   "e": {"file": "m-e", "status": "too_large"}}
        self.assertTrue(tc.item_7(["a", "b", "a"], records)["passes"])
        self.assertEqual(tc.item_7(["a", "c"], records)["audits_failed"], ["m-c"])
        self.assertFalse(tc.item_7(["a", "c"], records)["passes"])
        self.assertFalse(tc.item_7(["a", "d"], records)["passes"])
        self.assertFalse(tc.item_7(["a", "e"], records)["passes"])       # not solved
        self.assertFalse(tc.item_7(["a", None], records)["passes"])      # not compiled
        self.assertFalse(tc.item_7([], records)["passes"])               # no repaired model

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
        self.assertEqual(len(points), 220)                # 11 consistent candidates x 20
        self.assertEqual(len({k for _, _, k in points}), 140)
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
            provenance={"run": mini.RUN}, summary=cls.summary, ds=MINI_DS, ns=MINI_NS)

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
        self.assertTrue(g["item_7"]["passes"])
        self.assertEqual(g["item_7"]["policies"], len(MINI_DS) * len(MINI_NS))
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
            provenance={"run": self.mini.RUN}, summary=self.summary, ds=MINI_DS, ns=MINI_NS)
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


class TestCommandLine(unittest.TestCase):
    def test_alarm_t9_writes_its_file_where_asked(self):
        fake = {"format": tc.ALARM_T9_FORMAT, "tau": {"10": 0.4, "20": 0.3, "50": 0.2},
                "counts": {"points": 1}}
        with tempfile.TemporaryDirectory() as tmp:
            work, out = pathlib.Path(tmp) / "w", pathlib.Path(tmp) / "o"
            lines: List[str] = []
            with mock.patch.object(tc, "alarm_t9", return_value=fake) as called:
                self.assertEqual(tc.main(["--alarm-t9", str(work), "--out", str(out),
                                          "--julia", "J", "--workers", "3"],
                                         out=lines.append), 0)
            self.assertEqual(called.call_args.args[1:3], ("J", 3))
            path = out / tc.ALARM_T9_FILE
            self.assertEqual(path.read_text(encoding="utf-8"), tc.dumps(fake))
            self.assertEqual(tc.load_tau(path)[0], {10: 0.4, 20: 0.3, 50: 0.2})
            self.assertFalse((work / tc.ALARM_T9_FILE).exists())

    def test_regenerate_needs_a_run(self):
        with self.assertRaises(SystemExit):
            tc.main(["--regenerate", "/nonexistent-work"])

    def test_the_alarm_file_must_come_from_the_current_t9_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            t9 = pathlib.Path(tmp) / "t9.json"
            t9.write_bytes(b'{"t9": 1}')
            alarm = pathlib.Path(tmp) / tc.ALARM_T9_FILE

            def write(sha: str) -> None:
                alarm.write_text(json.dumps({"format": tc.ALARM_T9_FORMAT, "tau": {"20": 0.3},
                                             "source": {"sha256": sha}}), encoding="utf-8")
            write(hashlib.sha256(b'{"t9": 1}').hexdigest())
            self.assertIsNone(tc.check_alarm_source(alarm, t9))
            write("0" * 64)
            with self.assertRaises(SystemExit) as caught:
                tc.check_alarm_source(alarm, t9)
            self.assertIn("run --alarm-t9 again", str(caught.exception))
            # --regenerate refuses before it reads the run (t9_file() is the real T9 file).
            with mock.patch.object(tc, "run_sets") as run_sets:
                with self.assertRaises(SystemExit):
                    tc.main(["--regenerate", str(pathlib.Path(tmp) / "w"), "--run", "t10x",
                             "--alarm", str(alarm)])
            run_sets.assert_not_called()
            self.assertFalse((pathlib.Path(tmp) / "w").exists())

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
    def test_the_stand_ins_end_to_end(self):
        julia = os.environ.get("MAAOS_JULIA_BIN", "julia")
        sets = tc.stand_in_sets()
        with tempfile.TemporaryDirectory() as work:
            doc, windows = tc.evaluate(sets, pathlib.Path(work), julia,
                                       min(16, os.cpu_count() or 1), tau=None,
                                       provenance={"run": "stand-ins"}, ds=REDUCED_DS,
                                       ns=REDUCED_NS, log=lambda s: None)
        models = {m["key"]: m for m in doc["models"]}
        F, _ = t9c.t8_points(t8_learning.load())
        values = {(e["candidate"], e["d"], e["n"]): models[e["model"]]["evaluation"]["mean_return"]
                  for e in doc["index"]}
        for d in REDUCED_DS:
            for n in REDUCED_NS:
                with self.subTest(d=d, n=n):
                    self.assertEqual(values[("patch-a-b", d, n)], F[(d, n)])
        control = statistics.fmean(values[("control", d, 100)] for d in REDUCED_DS)
        f100 = statistics.fmean(F[(d, 100)] for d in REDUCED_DS)
        self.assertGreater(f100 - control, 0.30)
        # TAU: the committed alarm_t9.json when it exists, else the 95th percentile of the
        # A+B model's own W = 20 gaps (as T9's consistent models would give it).
        path = pathlib.Path(os.environ.get("MAAOS_T10_ALARM", tc.RESULTS / tc.ALARM_T9_FILE))
        keys = {e["candidate"]: [] for e in doc["index"]}
        for e in doc["index"]:
            if e["n"] == 100:
                keys[e["candidate"]].append(e["model"])
        if path.exists():
            taus, _ = tc.load_tau(path)
            threshold = taus[20]
        else:
            threshold = tc.tau(tc.point_gaps(keys["patch-a-b"], windows["models"], 20)[0])
        share = tc.flagged_share(keys["control"], windows["models"], 20, threshold)["share"]
        false = tc.flagged_share(keys["patch-a-b"], windows["models"], 20, threshold)["share"]
        print(f"\nstand-ins: U(control) at N=100 {control:.4f}, F {f100:.4f}, TAU(20) "
              f"{threshold:.4f} ({'file' if path.exists() else 'A+B'}), flagged: control "
              f"{share}, patch A+B {false}")
        # The alarm separates the control from the correct structure: the control's flagged
        # share is above the false-alarm bound of gate item 6 and above the A+B model's share.
        # (Gate item 6's detection threshold, 0.80, is the gate's business, not this test's.)
        self.assertGreater(share, tc.GATE_FALSE_ALARMS)
        self.assertGreater(share, false)
        self.assertTrue(all(models[k]["audit"]["passes"] for k in keys["patch-a-b"]))


if __name__ == "__main__":
    unittest.main()
