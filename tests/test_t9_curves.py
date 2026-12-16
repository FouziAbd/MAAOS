"""Thesis phase T9, subtask S3: the evaluation harness (`tests/t9_curves.py`) on the stand-ins.
ADR `docs/decisions/T9_GENERATION.md`, decisions 7, 9 and 10; gate G-G items 2-6.

Offline and deterministic (no Julia, no LLM):

- each stand-in takes its expected path: the pool count, consistent or not, the smallest
  rejecting N on stream 0, rejection monotone in N;
- the numeric key: for the true structure the fitted tables have the key of T8's fit model at
  the affordable grid points (all 140 with `MAAOS_T9_FULL=1`); the key ignores provenance;
- the structure metrics: the true structure scores 1, 1, 0, 0; each variant in its direction;
- `A`, `G`, the fallback, the curve and the bootstrap on a synthetic table with a
  hand-computed answer; the monotone rejection rule.

Opt-in (`MAAOS_JULIA=1` and `MAAOS_T9_FULL=1`): the stand-in grid end to end with Julia; the true
structure gives T8's `fit` record (value at b0, alpha vectors, mean return) at all 140 points.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import tempfile
import unittest

from tests import t8_data, t8_learning
from tests import t9_curves as curves
from tests.t9_curves import REJECTED, UNSOLVED

FULL = os.environ.get("MAAOS_T9_FULL") == "1"
JULIA = os.environ.get("MAAOS_JULIA") == "1"

#: name: (pool unexplained, consistent, smallest rejecting N on stream 0)
EXPECTED = {
    "true": (0, True, None),
    "never_wedges": (791, False, 5),
    "one_shake": (0, True, None),
    "inspect_anywhere": (0, True, None),
    "inspect_at_handle": (29893, False, 5),
}


def _by_name():
    return {c.id[len("standin-"):]: c for c in curves.stand_ins()}


class TestStandInPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = curves.pool(curves.streams())
        cls.stream0 = t8_data.stream(0, t8_data.EPISODES)

    def test_the_set(self):
        s = curves.stand_in_set()
        self.assertEqual(s.name, curves.STAND_INS)
        self.assertFalse(s.gated)
        self.assertEqual(list(_by_name()), list(EXPECTED))
        self.assertEqual(len(s.samples), 5)
        self.assertEqual(len(self.pool), 10_000)

    def test_each_stand_in_takes_its_expected_path(self):
        for name, c in _by_name().items():
            unexplained, consistent, smallest = EXPECTED[name]
            with self.subTest(name):
                pool = curves.pool_check(c, self.pool)
                self.assertEqual(pool["unexplained"], unexplained)
                self.assertEqual(pool["consistent"], consistent)
                self.assertEqual(len(pool["examples"]), 0 if consistent else curves.EXAMPLES)
                g = curves.stream_grid(c, 0, self.stream0)
                self.assertEqual(g["smallest_rejecting_n"], smallest)
                # Monotone: the unexplained counts never fall as N grows (supersets).
                counts = [r["unexplained"] for r in g["rows"]]
                self.assertEqual(counts, sorted(counts))
                if consistent:
                    self.assertTrue(all(r["status"] == "ok" and r["states"] <= curves.MAX_STATES
                                        for r in g["rows"]))
                # The unchecked fit at N = 100 compiles whatever the check says.
                self.assertEqual(g["unchecked"]["status"], "ok")
                self.assertEqual(g["unchecked"]["unexplained"] > 0, smallest is not None)

    def test_rejection_reasons(self):
        c = _by_name()
        never = curves.pool_check(c["never_wedges"], self.pool)["examples"][0]["reason"]
        self.assertIn("no outcome of CooperateOpen", never)
        handle = curves.pool_check(c["inspect_at_handle"], self.pool)["examples"][0]["reason"]
        self.assertIn("Inspect(A,door) is not applicable", handle)


class TestNumericKey(unittest.TestCase):
    def points(self):
        if FULL:
            return [(d, n) for d in t8_learning.DATASETS for n in t8_learning.NS]
        return ([(0, n) for n in t8_learning.NS] + [(19, n) for n in t8_learning.NS]
                + [(d, 100) for d in t8_learning.DATASETS if d not in (0, 19)])

    def test_true_structure_gives_t8_fit_model(self):
        true = _by_name()["true"]
        for d, n in self.points():
            with self.subTest(d=d, n=n):
                stream = t8_data.stream(d, n)
                fit = curves.fit_point(true, d, n, stream)
                self.assertEqual(fit.unexplained, 0)
                tables, entry = curves.compiled(fit, true)
                _, t8_tables = t8_learning.fit_model(d, n)
                self.assertEqual(entry["model"], curves.model_key(t8_tables))
                self.assertEqual(entry["states"], 40)
                assert tables is not None
                self.assertNotEqual(dict(tables.model), dict(t8_tables.model))

    def test_key_reads_numbers_only(self):
        _, tables = t8_learning.fit_model(0, 20)
        key = curves.model_key(tables)
        other = dataclasses.replace(tables, model={"domain": "x", "domain_digest": "y"})
        self.assertEqual(curves.model_key(other), key)
        discount = dataclasses.replace(tables, discount=0.5)
        self.assertNotEqual(curves.model_key(discount), key)
        one = _by_name()["one_shake"]
        _, entry = curves.compiled(curves.fit_point(one, 0, 20, t8_data.stream(0, 20)), one)
        self.assertNotEqual(entry["model"], key)


class TestStructure(unittest.TestCase):
    def test_universe(self):
        states, actions = curves.true_universe()
        self.assertEqual((len(states), len(actions)), (20, 16))

    def test_metrics(self):
        expected = {
            # name: (parameters, precision, recall, missing edges, stricter, looser)
            "true": (5, 1.0, 1.0, [], 0, 0),
            "never_wedges": (5, 1.0, 1.0, [], 0, 0),
            "one_shake": (4, 1.0, 1.0, [], 0, 0),
            "inspect_anywhere": (5, 1.0, 22 / 23, [["Inspect", "reads", "at"]], 0, 14),
            "inspect_at_handle": (5, 1.0, 1.0, [], 12, 7),
        }
        for name, c in _by_name().items():
            with self.subTest(name):
                s = curves.structure(c)
                self.assertEqual((s["parameters"], s["dbn"]["precision"], s["dbn"]["recall"],
                                  s["dbn"]["missing"], s["preconditions"]["stricter"],
                                  s["preconditions"]["looser"]), expected[name])
                self.assertEqual(s["dbn"]["true_edges"], 23)
                self.assertEqual(s["dbn"]["extra"], [])

    def test_edges_reduce_literals_to_predicates(self):
        e = curves.edges(_by_name()["true"].domain)
        self.assertIn(("Goto", "reads", "at"), e)
        self.assertIn(("Goto", "observes:status", "at"), e)
        self.assertIn(("Inspect", "observes:indicator", "jammed"), e)
        self.assertIn(("ClearJam", "changes", "wedged"), e)
        self.assertFalse(any(name in ("agent", "place", "equals") for _, _, name in e))


class TestCurves(unittest.TestCase):
    """Two streams, two N, three candidates; every number by hand."""
    DS, NS = (0, 1), (10, 100)
    F = {(0, 10): 1.0, (1, 10): 1.1, (0, 100): 1.3, (1, 100): 1.4}
    B = {(0, 10): 0.5, (1, 10): 0.6, (0, 100): 1.0, (1, 100): 1.2}
    VALUES = {
        ("a", 0, 10): 0.8, ("b", 0, 10): REJECTED, ("c", 0, 10): 1.0,
        ("a", 1, 10): REJECTED, ("b", 1, 10): REJECTED, ("c", 1, 10): UNSOLVED,
        ("a", 0, 100): 1.2, ("b", 0, 100): REJECTED, ("c", 0, 100): 1.4,
        ("a", 1, 100): 1.3, ("b", 1, 100): REJECTED, ("c", 1, 100): 1.3,
    }

    def points(self):
        return curves.set_points(self.VALUES, ["a", "b", "c"], self.B, self.DS, self.NS)

    def test_a_and_g(self):
        p = self.points()
        self.assertEqual(p[(0, 10)]["accepted"], ["a", "c"])
        self.assertAlmostEqual(p[(0, 10)]["G"], 0.9)
        self.assertFalse(p[(0, 10)]["fallback"])
        # Nobody accepted and solved: the tabular return, flagged.
        self.assertEqual(p[(1, 10)]["accepted"], [])
        self.assertEqual(p[(1, 10)]["unsolved"], ["c"])
        self.assertEqual(p[(1, 10)]["G"], 0.6)
        self.assertTrue(p[(1, 10)]["fallback"])
        self.assertAlmostEqual(p[(0, 100)]["G"], 1.3)
        self.assertAlmostEqual(p[(1, 100)]["G"], 1.3)

    def test_curve_and_bootstrap(self):
        c = curves.set_curve(self.points(), self.F, self.B, self.DS, self.NS)
        at10, at100 = c
        self.assertEqual((at10["n"], at10["fallbacks"], at100["fallbacks"]), (10, 1, 0))
        # Two streams: the bootstrap means are x0, (x0 + x1) / 2 or x1 with weights 1/4, 1/2,
        # 1/4, so the 2.5% and 97.5% points of 2000 resamples are the two values themselves.
        self.assertAlmostEqual(at10["G"]["mean"], 0.75)
        self.assertEqual([round(x, 9) for x in at10["G"]["ci"]], [0.6, 0.9])
        self.assertAlmostEqual(at10["G_minus_F"]["mean"], -0.3)
        self.assertEqual([round(x, 9) for x in at10["G_minus_F"]["ci"]], [-0.5, -0.1])
        self.assertAlmostEqual(at10["G_minus_B"]["mean"], 0.2)
        self.assertEqual([round(x, 9) for x in at10["G_minus_B"]["ci"]], [0.0, 0.4])
        self.assertAlmostEqual(at100["G_minus_F"]["mean"], -0.05)
        self.assertEqual([round(x, 9) for x in at100["G_minus_F"]["ci"]], [-0.1, 0.0])
        self.assertAlmostEqual(at100["G_minus_B"]["mean"], 0.2)
        self.assertEqual([round(x, 9) for x in at100["G_minus_B"]["ci"]], [0.1, 0.3])

    def test_candidate_curve(self):
        c = curves.candidate_curve(self.VALUES, "c", self.F, self.DS, self.NS)
        self.assertEqual((c[0]["streams"], c[0]["rejected"]), (1, 0))
        self.assertAlmostEqual(c[0]["mean_return"], 1.0)
        self.assertAlmostEqual(c[0]["minus_F"], 0.0)
        b = curves.candidate_curve(self.VALUES, "b", self.F, self.DS, self.NS)
        self.assertEqual((b[1]["streams"], b[1]["rejected"], b[1]["mean_return"]), (0, 2, None))

    def test_t8_points_are_read_from_the_result_file(self):
        F, B = curves.t8_points(t8_learning.load())
        self.assertEqual(len(F), 140)
        self.assertEqual(len(B), 140)
        fit100 = t8_learning._at(t8_learning.load()["curves"]["fit"], 100)["mean_return"]["mean"]
        self.assertAlmostEqual(sum(F[(d, 100)] for d in range(20)) / 20, fit100, places=12)


class TestMonotone(unittest.TestCase):
    def test_profile(self):
        ns = (5, 10, 20, 50)
        self.assertIsNone(curves.rejection_profile([False] * 4, ns))
        self.assertEqual(curves.rejection_profile([False, False, True, True], ns), 20)
        self.assertEqual(curves.rejection_profile([True] * 4, ns), 5)
        with self.assertRaises(curves.NotMonotone):
            curves.rejection_profile([False, True, False, True], ns)


@unittest.skipUnless(JULIA and FULL, "opt-in: set MAAOS_JULIA=1 and MAAOS_T9_FULL=1 for the "
                                      "stand-in grid with Julia")
class TestStandInGridWithJulia(unittest.TestCase):
    def test_true_structure_reproduces_t8(self):
        julia = os.environ.get("MAAOS_JULIA_BIN", "julia")
        with tempfile.TemporaryDirectory() as work:
            doc = curves.evaluate([curves.stand_in_set()], pathlib.Path(work), julia,
                                  os.cpu_count() or 1, log=lambda s: None)
        models = {m["key"]: m for m in doc["models"]}
        t8 = t8_learning.load()["points"]
        for entry in doc["index"]:
            if entry["candidate"] != "standin-true":
                continue
            ref = t8_learning.find(t8, "fit", entry["d"], entry["n"])
            m = models[entry["model"]]
            with self.subTest(d=entry["d"], n=entry["n"]):
                self.assertEqual(m["value_b0"], ref["value_b0"])
                self.assertEqual(m["alpha_vectors"], ref["alpha_vectors"])
                self.assertEqual(m["evaluation"]["mean_return"],
                                 ref["evaluation"]["mean_return"])
        self.assertTrue(doc["gate"][curves.STAND_INS]["item_6"]["passes"])


if __name__ == "__main__":
    unittest.main()
