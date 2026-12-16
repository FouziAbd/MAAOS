"""Thesis phase T8, subtask S4: the stage-A learning curves and gate G-F items 3-6.

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md` (decision 6: `julia/solve_many.jl`, alpha
pruning off); gate G-F in `docs/thesis/THESIS_IMPLEMENTATION.md`. The harness is
`tests/t8_learning.py`; the committed results are `docs/thesis/results/t8/learning_curves.json`
and the 14 dataset-0 policies under `docs/thesis/results/t8/policies/`.

Default suite, offline, no Julia, from the committed file and the seeds:

1. the shape: every (learner, d, N) exactly once, the fixed settings;
2. gate items 1/6: the 140 fits regenerated from the seeds give the recorded counts, values
   and flags, with 0 unexplained and 0 unidentified samples;
3. the 140 tabular points: the recorded episodes digest and coverage regenerated;
4. dataset 0: the regenerated tables have the recorded sha256 and each committed policy
   `check`s against them;
5. dataset 0: each committed policy's audit reproduces the recorded numbers;
6. dataset 0: the replay on seeds 0-199 through the real loop reproduces the recorded record;
7. the curves, fit − true and fit − tabular with their intervals, recomputed from the points;
8. gate items 3, 4 and 5 recomputed from the points, with the verdict as measured;
9. the references equal T7's recorded returns;
10. the solver setting is recorded and `julia/solve_tables.jl` is unchanged; `solve_many.jl`
    holds the live-belief rule (decision 6, amendment 1) and no committed policy was stopped;
11. the offline CLI prints the gate lines.

Opt-in: `MAAOS_JULIA=1` (and `MAAOS_JULIA_BIN`): `solve_many.jl` re-solves the 14 dataset-0
tables to the committed policies byte for byte; with `MAAOS_T8_FULL=1` as well, the whole
regeneration gives `learning_curves.json` byte for byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import tempfile
import unittest
from typing import Any, Dict, List

from pomdp import AlphaVectorPolicy, Tables, compile_tables
from pomdp.fit import fit_parameters
from pomdp.ground import Grounding, state_text
from pomdp.simulate import audit_policy
from pomdp.tabular import episodes_digest, reward_rule, tabular_tables
from shared.versioning import ModelVersion
from tests import t8_data, t8_learning
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED
from tests.t6_evaluation import bootstrap_ci

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t8"
NS = (5, 10, 20, 50, 100, 200, 500)
DATASETS = range(20)
#: T7, real loop, seeds 0-1999 (`docs/thesis/THESIS_IMPLEMENTATION.md`, phase T7).
T7_RETURNS = {"pomdp": 1.3648, "qmdp": 1.2767, "untrained": 0.7516}
#: `julia/solve_tables.jl` as committed before T8 (pruning on; DEBT-T8-PRUNING).
SOLVE_TABLES_SHA256 = "faf2ad0bed364bf6bd150d6aa53eeb7edcbcda6c72aab5e73fab8bd80377d2b9"
SOLVER = {"name": "NativeSARSOP", "version": "0.1.4", "max_steps": 500, "precision": 1e-6,
          "prunethresh": "Inf", "julia": "1.10.13"}

DOC: Dict[str, Any] = json.loads((RESULTS / "learning_curves.json").read_text(encoding="utf-8"))
POINTS: List[Dict[str, Any]] = DOC["points"]
BY_KEY = {(p["learner"], p["d"], p["n"]): p for p in POINTS}
PREFIX = {"fit": "fit", "tabular": "tab"}


def stem(learner: str, d: int, n: int) -> str:
    return f"{PREFIX[learner]}-u-d{d:02d}-n{n:03d}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def committed_policy(learner: str, n: int) -> AlphaVectorPolicy:
    path = RESULTS / "policies" / f"{stem(learner, 0, n)}.policy.json"
    return AlphaVectorPolicy.from_json(json.loads(path.read_text(encoding="utf-8")))


def regenerated_text(learner: str, d: int, n: int) -> str:
    """The tables file of one model, regenerated from the seeds (not by the harness)."""
    episodes = t8_data.stream(d, n)
    label = f"coopgrid-wedge-po-{stem(learner, d, n)}"
    if learner == "fit":
        fit = fit_parameters(UNTRAINED, PROBLEM, episodes, version=ModelVersion(1, label))
        return compile_tables(fit.domain, PROBLEM).dumps()
    return tabular_tables(compile_tables(DOMAIN, PROBLEM), reward_rule(Grounding(DOMAIN, PROBLEM)),
                          episodes, label=label).dumps()


_TABLES: Dict[tuple, Tables] = {}


def dataset0_tables(learner: str, n: int) -> Tables:
    """Dataset 0's tables as the harness reads them back from the file."""
    if (learner, n) not in _TABLES:
        _TABLES[(learner, n)] = Tables.from_json(json.loads(regenerated_text(learner, 0, n)))
    return _TABLES[(learner, n)]


def interval(values: List[float]) -> Dict[str, Any]:
    lo, hi = bootstrap_ci(values)
    return {"mean": statistics.fmean(values), "ci": [lo, hi]}


# ── 1. the shape ────────────────────────────────────────────────────────────────────────────
class TestTheShape(unittest.TestCase):
    def test_every_point_exactly_once(self):
        keys = [(p["learner"], p["d"], p["n"]) for p in POINTS]
        expected = [(learner, d, n) for learner in ("fit", "tabular") for d in DATASETS
                    for n in NS]
        self.assertEqual(len(keys), 280)
        self.assertEqual(keys, expected)
        for (learner, d, n), p in BY_KEY.items():
            self.assertEqual(p["label"], f"coopgrid-wedge-po-{stem(learner, d, n)}")
            self.assertEqual(("replay" in p), d == 0, (learner, d, n))

    def test_the_settings(self):
        self.assertEqual(DOC["format"], "maaos-t8-learning-curves/1")
        s = DOC["settings"]
        self.assertEqual(s["grid"]["ns"], list(NS))
        self.assertEqual(s["grid"]["datasets"], [0, 19])
        self.assertEqual(s["grid"]["learners"], ["fit", "tabular"])
        self.assertEqual(s["grid"]["fit_input"], "coopgrid-wedge-po-untrained")
        self.assertEqual(s["evaluation_seeds"], [0, 1999])
        self.assertEqual(s["replay"], {"dataset": 0, "seeds": [0, 199]})
        self.assertEqual(s["bootstrap"], {"level": 0.95, "seed": 2026, "resamples": 2000})
        self.assertEqual(s["audit"], {"episodes": 2000, "max_calls": 50, "seed": 0,
                                      "se_factor": 3, "slack": 0.01})
        self.assertEqual(s["exploration"]["streams"], 20)
        self.assertEqual(s["exploration"]["episodes"], 500)
        self.assertEqual(s["exploration"]["backend_seed"], "100000 + 10000 * d + e")
        self.assertEqual(s["exploration"]["planner_seed"], "backend seed + 1000000")
        self.assertEqual(s["solver"], SOLVER)
        self.assertEqual(set(DOC["references"]),
                         {"pomdp", "qmdp", "untrained", "blind-k1", "blind-k2", "blind-k3"})

    def test_the_file_is_small_and_byte_stable(self):
        text = (RESULTS / "learning_curves.json").read_text(encoding="utf-8")
        self.assertLess(len(text.encode("utf-8")), 1_000_000)
        self.assertEqual(t8_learning.dumps(json.loads(text)), text)
        committed = sorted(p.name for p in (RESULTS / "policies").iterdir())
        self.assertEqual(committed, sorted(f"{stem(learner, 0, n)}.policy.json"
                                           for learner in ("fit", "tabular") for n in NS))


# ── 2. gate items 1/6: every fit regenerated ───────────────────────────────────────────────
class TestTheFitsRegenerate(unittest.TestCase):
    def test_all_140_fit_points(self):
        for d in DATASETS:
            for n in NS:
                p = BY_KEY[("fit", d, n)]
                fit = fit_parameters(UNTRAINED, PROBLEM, t8_data.stream(d, n),
                                     version=ModelVersion(1, p["label"]))
                recorded = [(q["name"], q["successes"], q["trials"], q["value"],
                             q["value_float"], q["flags"]) for q in p["parameters"]]
                measured = [(q.name, q.successes, q.trials, str(q.value), float(q.value),
                             list(q.flags)) for q in fit.parameters]
                self.assertEqual(recorded, measured, (d, n))
                self.assertEqual((p["unexplained"], p["unidentified"]), (0, 0), (d, n))
                self.assertEqual((fit.unexplained, fit.unidentified), (0, 0), (d, n))


# ── 3. the tabular points ──────────────────────────────────────────────────────────────────
class TestTheTabularPointsRegenerate(unittest.TestCase):
    def test_all_140_episode_digests_and_coverage(self):
        structure = compile_tables(DOMAIN, PROBLEM)
        executable = set(t8_learning.executable_pairs(structure))
        self.assertEqual(len(executable), 69)
        for d in DATASETS:
            for n in NS:
                p = BY_KEY[("tabular", d, n)]
                episodes = t8_data.stream(d, n)
                self.assertEqual(p["episodes_digest"], episodes_digest(episodes), (d, n))
                visited = {(state_text(t.pre), t.action) for e in episodes
                           for t in e.transitions}
                self.assertEqual(p["visited_pairs"], len(visited & executable), (d, n))
                self.assertEqual(p["executable_pairs"], 69)
                self.assertEqual(p["visited_outside"], 0)

    def test_the_digest_binds_the_data(self):
        self.assertNotEqual(BY_KEY[("tabular", 0, 5)]["episodes_digest"],
                            episodes_digest(t8_data.stream(0, 6)))


# ── 4.-6. dataset 0: tables, committed policies, audit, replay ─────────────────────────────
class TestDatasetZero(unittest.TestCase):
    def test_4_the_tables_and_the_committed_policies(self):
        for learner in ("fit", "tabular"):
            for n in NS:
                p = BY_KEY[(learner, 0, n)]
                text = regenerated_text(learner, 0, n)
                self.assertEqual(sha256(text.encode("utf-8")), p["tables_sha256"], (learner, n))
                path = RESULTS / "policies" / f"{stem(learner, 0, n)}.policy.json"
                self.assertEqual(sha256(path.read_bytes()), p["policy_sha256"], (learner, n))
                policy = committed_policy(learner, n)
                policy.check(dataset0_tables(learner, n))
                self.assertEqual(len(policy.alphas), p["alpha_vectors"])
                self.assertEqual(policy.value_b0, p["value_b0"])

    def test_4_a_policy_is_refused_on_another_models_tables(self):
        with self.assertRaises(ValueError):
            committed_policy("fit", 100).check(dataset0_tables("fit", 200))
        with self.assertRaises(ValueError):
            committed_policy("tabular", 100).check(dataset0_tables("fit", 100))

    def test_5_the_audits_reproduce(self):
        for learner in ("fit", "tabular"):
            for n in NS:
                recorded = BY_KEY[(learner, 0, n)]["audit"]
                a = audit_policy(dataset0_tables(learner, n), committed_policy(learner, n))
                self.assertEqual(
                    {"mean": a.mean, "standard_error": a.standard_error,
                     "difference": a.difference, "planner_failures": a.simulation.planner_failures,
                     "capped": a.simulation.capped, "passes": a.passes},
                    recorded, (learner, n))
                self.assertTrue(a.passes, (learner, n))

    def test_6_the_replay_through_the_real_loop(self):
        for learner in ("fit", "tabular"):
            for n in NS:
                p = BY_KEY[(learner, 0, n)]
                rows = t8_learning.evaluate_model(
                    dataset0_tables(learner, n), committed_policy(learner, n),
                    ModelVersion(1, p["label"]), range(200))
                self.assertEqual(t8_learning.replay_record(rows), p["replay"], (learner, n))


# ── 7. the statistics ──────────────────────────────────────────────────────────────────────
class TestTheStatistics(unittest.TestCase):
    def test_the_curves(self):
        for learner in ("fit", "tabular"):
            rows = DOC["curves"][learner]
            self.assertEqual([r["n"] for r in rows], list(NS))
            for r in rows:
                pts = [BY_KEY[(learner, d, r["n"])]["evaluation"] for d in DATASETS]
                self.assertEqual(r["mean_return"], interval([p["mean_return"] for p in pts]))
                self.assertEqual(r["diff_true"], interval([p["diff_true"] for p in pts]))

    def test_fit_minus_tabular(self):
        rows = DOC["curves"]["fit_minus_tabular"]
        self.assertEqual([r["n"] for r in rows], list(NS))
        for r in rows:
            values = [BY_KEY[("fit", d, r["n"])]["evaluation"]["mean_return"]
                      - BY_KEY[("tabular", d, r["n"])]["evaluation"]["mean_return"]
                      for d in DATASETS]
            self.assertEqual({"mean": r["mean"], "ci": r["ci"]}, interval(values))

    def test_the_reported_items(self):
        rep = DOC["reported"]
        for learner in ("fit", "tabular"):
            means = {r["n"]: r["diff_true"]["mean"] for r in DOC["curves"][learner]}
            smallest = next((n for i, n in enumerate(NS)
                             if all(means[m] > -0.05 for m in NS[i:])), None)
            self.assertEqual(rep["smallest_n_diff_true_above"]["learners"][learner], smallest)
        for row in rep["no_data"]:
            for name, count in row["datasets"].items():
                self.assertEqual(count, sum(
                    "no_data" in next(q for q in BY_KEY[("fit", d, row["n"])]["parameters"]
                                      if q["name"] == name)["flags"] for d in DATASETS))
        for row in rep["tabular_halts"]:
            self.assertEqual(row["halted_episodes"], sum(
                BY_KEY[("tabular", d, row["n"])]["evaluation"]["outcomes"]["halted"]
                for d in DATASETS))


# ── 8. the gate as measured ────────────────────────────────────────────────────────────────
class TestGateAsMeasured(unittest.TestCase):
    def fit_minus_true(self, n: int) -> List[float]:
        return [BY_KEY[("fit", d, n)]["evaluation"]["diff_true"] for d in DATASETS]

    def test_item_3_fitting_closes_the_gap(self):
        lower = bootstrap_ci(self.fit_minus_true(100))[0]
        self.assertEqual(DOC["gate"]["item_3"]["lower_bound"], lower)
        self.assertEqual(DOC["gate"]["item_3"]["passes"], lower > -0.05)
        self.assertGreater(lower, -0.05)                          # measured: holds

    def test_item_4_structure_beats_tabular(self):
        values = [BY_KEY[("fit", d, 100)]["evaluation"]["mean_return"]
                  - BY_KEY[("tabular", d, 100)]["evaluation"]["mean_return"] for d in DATASETS]
        lower = bootstrap_ci(values)[0]
        self.assertEqual(DOC["gate"]["item_4"]["lower_bound"], lower)
        self.assertEqual(DOC["gate"]["item_4"]["passes"], lower > 0.05)
        self.assertGreater(lower, 0.05)                           # measured: holds

    def test_item_5_the_solver_output_is_sound(self):
        failed = [p["label"] for p in POINTS if not p["audit"]["passes"]]
        fits = [p for p in POINTS if p["learner"] == "fit"]
        faults = sum(p["evaluation"]["faults"] for p in fits)
        discrepancies = sum(p["evaluation"]["discrepancies"] for p in fits)
        g = DOC["gate"]["item_5"]
        self.assertEqual((g["audits_failed"], g["fit_faults"], g["fit_discrepancies"]),
                         (failed, faults, discrepancies))
        self.assertEqual(g["passes"], not failed and faults == 0 and discrepancies == 0)
        for p in POINTS:                                          # the audit rule, re-applied
            a = p["audit"]
            self.assertEqual(a["passes"], a["planner_failures"] == 0
                             and abs(a["difference"]) <= 3 * a["standard_error"] + 0.01)
            self.assertEqual(a["difference"], a["mean"] - p["value_b0"])
        self.assertEqual(failed, [])                              # measured: holds
        self.assertEqual((faults, discrepancies), (0, 0))         # measured: holds


# ── 9. the references ──────────────────────────────────────────────────────────────────────
class TestTheReferences(unittest.TestCase):
    def test_they_equal_t7s_recorded_returns(self):
        for name, value in T7_RETURNS.items():
            self.assertEqual(round(DOC["references"][name]["mean_return"], 4), value, name)

    def test_diff_true_is_paired_on_the_true_model(self):
        """A reference's paired difference to the true model has the difference of the means
        as its mean (up to rounding)."""
        true = DOC["references"]["pomdp"]["mean_return"]
        for k in (1, 2, 3):
            r = DOC["references"][f"blind-k{k}"]
            self.assertAlmostEqual(r["minus_true"]["mean"], r["mean_return"] - true, places=9)
        for p in POINTS:
            e = p["evaluation"]
            self.assertAlmostEqual(e["diff_true"], e["mean_return"] - true, places=9)
            self.assertEqual(sum(e["outcomes"].values()), 2000)


# ── 10. the solver setting ─────────────────────────────────────────────────────────────────
class TestTheSolverSetting(unittest.TestCase):
    def test_every_committed_policy_records_it(self):
        for path in sorted((RESULTS / "policies").iterdir()):
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["solver"], SOLVER,
                             path.name)

    def test_solve_many_sets_it_and_solve_tables_is_unchanged(self):
        many = (REPO / "julia" / "solve_many.jl").read_text(encoding="utf-8")
        self.assertIn("prunethresh=PRUNETHRESH", many)
        self.assertIn("const PRUNETHRESH = Inf", many)
        single = (REPO / "julia" / "solve_tables.jl").read_bytes()
        self.assertNotIn(b"prunethresh", single)
        self.assertEqual(sha256(single), SOLVE_TABLES_SHA256)

    def test_solve_many_has_the_live_belief_rule(self):
        """ADR T8, decision 6, amendment 1: the solver's own loop, written out, with the rule."""
        many = (REPO / "julia" / "solve_many.jl").read_text(encoding="utf-8")
        self.assertIn("const MAX_LIVE_BELIEFS = 2000", many)
        self.assertIn("live(tree) = length(tree.b_pruned) - sum(tree.b_pruned)", many)
        self.assertIn("while iter <= solver.max_steps && NativeSARSOP.root_diff(tree) > "
                      "solver.precision &&\n          live(tree) <= MAX_LIVE_BELIEFS", many)
        for call in ("NativeSARSOP.SARSOPTree(solver, m)", "NativeSARSOP.sample!(solver, tree)",
                     "NativeSARSOP.backup!(tree)", "NativeSARSOP.prune!(solver, tree)",
                     'rule="live_beliefs"'):
            self.assertIn(call, many)
        self.assertNotIn("solve(budgeted_solver(), m)", many)

    def test_no_committed_stage_a_policy_was_stopped(self):
        """The rule does not fire in stage A: no committed dataset-0 policy has a `stopped` key."""
        paths = sorted((RESULTS / "policies").iterdir())
        self.assertEqual(len(paths), 14)
        for path in paths:
            self.assertNotIn("stopped", json.loads(path.read_text(encoding="utf-8")), path.name)


# ── 11. the offline CLI ────────────────────────────────────────────────────────────────────
class TestTheOfflineCli(unittest.TestCase):
    def test_it_prints_the_curves_and_the_gate(self):
        lines: List[str] = []
        self.assertEqual(t8_learning.main([], out=lines.append), 0)
        text = "\n".join(lines)
        g = DOC["gate"]
        verdict = {True: "PASS", False: "FAIL"}
        self.assertIn(f"- item 3: lower bound of fit − true at N = 100: "
                      f"{g['item_3']['lower_bound']:+.4f} (must be > -0.05): "
                      f"{verdict[g['item_3']['passes']]}", text)
        self.assertIn(f"- item 4: lower bound of fit − tabular at N = 100: "
                      f"{g['item_4']['lower_bound']:+.4f} (must be > +0.05): "
                      f"{verdict[g['item_4']['passes']]}", text)
        self.assertIn(f"- item 5: audits failed 0 of 280; fit faults 0, fit discrepancies 0: "
                      f"{verdict[g['item_5']['passes']]}", text)
        self.assertIn("Learner fit:", text)
        self.assertIn("Learner tabular:", text)
        self.assertIn("| blind-k1 |", text)


# ── 12.-13. opt-in: Julia ──────────────────────────────────────────────────────────────────
def julia() -> str:
    return os.environ.get("MAAOS_JULIA_BIN", "julia")


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to re-solve with Julia")
class TestJuliaResolvesDatasetZero(unittest.TestCase):
    def test_the_14_policies_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            for learner in ("fit", "tabular"):
                for n in NS:
                    (work / f"{stem(learner, 0, n)}.tables.json").write_text(
                        regenerated_text(learner, 0, n), encoding="utf-8")
            subprocess.run([julia(), "--project=julia", "julia/solve_many.jl", str(work)],
                           cwd=REPO, check=True, capture_output=True, text=True)
            for learner in ("fit", "tabular"):
                for n in NS:
                    name = f"{stem(learner, 0, n)}.policy.json"
                    self.assertEqual((work / name).read_bytes(),
                                     (RESULTS / "policies" / name).read_bytes(), name)


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1"
                     and os.environ.get("MAAOS_T8_FULL") == "1",
                     "opt-in: set MAAOS_JULIA=1 and MAAOS_T8_FULL=1 for the whole regeneration")
class TestTheWholeRegeneration(unittest.TestCase):
    def test_learning_curves_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, out = pathlib.Path(tmp) / "work", pathlib.Path(tmp) / "out"
            t8_learning.regenerate(work, out, os.cpu_count() or 1, julia(), log=lambda s: None)
            self.assertEqual((out / "learning_curves.json").read_bytes(),
                             (RESULTS / "learning_curves.json").read_bytes())
            for path in sorted((RESULTS / "policies").iterdir()):
                self.assertEqual((out / "policies" / path.name).read_bytes(), path.read_bytes(),
                                 path.name)


if __name__ == "__main__":
    unittest.main()
