"""Thesis phase T8, subtask S5: the stage-B (on-policy) learning curve, reported and not gated.

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 10 ("Stage B"). The harness is
`tests/t8_on_policy.py`; the committed results are `docs/thesis/results/t8/on_policy_curves.json`
and the 7 stream-0 policies under `docs/thesis/results/t8/on_policy_policies/`.

Default suite, offline, no Julia, from the committed file, the committed policies and the seeds:

1. the shape, the labels, the settings and the seed rule; the collection seeds are disjoint
   from the evaluation seeds and from every stage-A exploration seed;
2. stream 0's whole data chain regenerated through the real loop, round by round, from the
   committed untrained policy and the 7 committed stream-0 policies: episodes digest, fit,
   collection record and tables sha256 at every grid point; each policy `check`s;
3. stream 0: each committed policy's audit reproduces the recorded audit;
4. stream 0: the replay on seeds 0-199 reproduces the recorded replay record;
5. the curve and its intervals recomputed from the points; the stage-A curve in the file equals
   the committed `learning_curves.json`;
6. the reported items recomputed from the points;
7. the greedy collector is deterministic and the stream index changes the data;
8. the offline CLI: `--on-policy` prints both curves; stage A's report is unchanged.

Opt-in: `MAAOS_JULIA=1` (and `MAAOS_JULIA_BIN`): stream 0's chain re-solved round by round with
`solve_many.jl` gives the 7 committed policies byte for byte; stream 19's first model is stopped
by the live-belief rule (ADR T8, decision 6, amendment 1) and passes its audit; with `MAAOS_T8_FULL=1` as well,
the whole stage-B regeneration gives `on_policy_curves.json` byte for byte.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

from domains.cooperative_grid_wedge_po import UNTRAINED_VERSION, untrained_policy, untrained_tables
from domains.cooperative_grid_wedge_po.environment import make_environment
from pomdp import AlphaVectorPolicy, Tables, compile_tables
from pomdp.fit import Episode, fit_parameters
from pomdp.ground import Grounding
from pomdp.simulate import audit_policy
from pomdp.tabular import episodes_digest
from shared.versioning import ModelVersion
from tests import t7_evaluation, t8_data, t8_learning, t8_on_policy
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED
from tests.t6_evaluation import bootstrap_ci

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t8"
POLICIES = RESULTS / "on_policy_policies"
NS = (5, 10, 20, 50, 100, 200, 500)
STREAMS = range(20)
STAGE_A_SHA256 = "20dc1ba788333115e33a443f1350fc81b1a18e0baa3f1f0bfc943bc7be44c43f"
SOLVER = {"name": "NativeSARSOP", "version": "0.1.4", "max_steps": 500, "precision": 1e-6,
          "prunethresh": "Inf", "julia": "1.10.13"}
PARAMETERS = ["jam_prior", "pull_success", "shake_success", "wedged_shake_success",
              "inspect_accuracy"]

DOC: Dict[str, Any] = json.loads((RESULTS / "on_policy_curves.json").read_text(encoding="utf-8"))
POINTS: List[Dict[str, Any]] = DOC["points"]
BY_KEY = {(p["d"], p["n"]): p for p in POINTS}
SKILL = {a.name: a.skill for a in Grounding(DOMAIN, PROBLEM).actions}


def stem(d: int, n: int) -> str:
    return f"fit-p-d{d:02d}-n{n:03d}"


def label(d: int, n: int) -> str:
    return f"coopgrid-wedge-po-{stem(d, n)}"


def seed(d: int, e: int) -> int:
    return 500_000 + 10_000 * d + e


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def committed_policy(n: int) -> AlphaVectorPolicy:
    path = POLICIES / f"{stem(0, n)}.policy.json"
    return AlphaVectorPolicy.from_json(json.loads(path.read_text(encoding="utf-8")))


def batch(r: int) -> Tuple[int, int]:
    return (0 if r == 0 else NS[r - 1]), NS[r]


def interval(values: List[float]) -> Dict[str, Any]:
    lo, hi = bootstrap_ci(values)
    return {"mean": statistics.fmean(values), "ci": [lo, hi]}


def tables_text(d: int, n: int, episodes: Tuple[Episode, ...]) -> Tuple[Any, str]:
    """The fit and its tables file, regenerated here (not by the harness's `fit_point`)."""
    fit = fit_parameters(UNTRAINED, PROBLEM, episodes, version=ModelVersion(1, label(d, n)))
    return fit, compile_tables(fit.domain, PROBLEM).dumps()


@functools.lru_cache(maxsize=None)
def stream0_chain() -> Tuple[Tuple[Any, ...], ...]:
    """Stream 0 regenerated round by round through the real loop. Round 0 collects with the
    committed untrained model; round r with the COMMITTED policy at NS[r-1] on the tables
    regenerated here, as read back from their text. Per grid point: (n, the runs of the batch
    the data ends with, all episodes so far, the fit, the tables text)."""
    tables, policy, model = untrained_tables(), untrained_policy(), UNTRAINED_VERSION
    episodes: Tuple[Episode, ...] = ()
    out = []
    for r, n in enumerate(NS):
        start, stop = batch(r)
        runs = t8_on_policy.collect(tables, policy, model, 0, start, stop)
        episodes = episodes + tuple(c.episode for c in runs)
        fit, text = tables_text(0, n, episodes)
        out.append((n, runs, episodes, fit, text, model.label))
        tables = Tables.from_json(json.loads(text))
        policy, model = committed_policy(n), ModelVersion(1, label(0, n))
    return tuple(out)


def stream0_tables(n: int) -> Tables:
    text = next(item[4] for item in stream0_chain() if item[0] == n)
    return Tables.from_json(json.loads(text))


# ── 1. the shape, the settings, the seeds ──────────────────────────────────────────────────
class TestTheShape(unittest.TestCase):
    def test_every_point_exactly_once(self):
        keys = [(p["d"], p["n"]) for p in POINTS]
        self.assertEqual(len(keys), 140)
        self.assertEqual(keys, [(d, n) for d in STREAMS for n in NS])
        for (d, n), p in BY_KEY.items():
            self.assertEqual(p["label"], label(d, n))
            self.assertEqual("replay" in p, d == 0, (d, n))
            self.assertEqual(sum(p["evaluation"]["outcomes"].values()), 2000)

    def test_the_settings(self):
        self.assertEqual(DOC["format"], "maaos-t8-on-policy-curves/1")
        s = DOC["settings"]
        self.assertEqual(s["grid"], {"streams": [0, 19], "ns": list(NS), "learner": "fit",
                                     "label": "coopgrid-wedge-po-fit-p-d{dd}-n{nnn}",
                                     "fit_input": "coopgrid-wedge-po-untrained"})
        self.assertEqual(s["collection"]["backend_seed"], "500000 + 10000 * d + e")
        self.assertIsNone(s["collection"]["planner_seed"])
        self.assertEqual([(r["collector"], r["episodes"]) for r in s["collection"]["rounds"]],
                         [("coopgrid-wedge-po-untrained", [0, 4])]
                         + [(f"coopgrid-wedge-po-fit-p-d{{dd}}-n{NS[r - 1]:03d}",
                             [NS[r - 1], NS[r] - 1]) for r in range(1, 7)])
        self.assertEqual(s["evaluation_seeds"], [0, 1999])
        self.assertEqual(s["replay"], {"stream": 0, "seeds": [0, 199]})
        self.assertEqual(s["bootstrap"], {"level": 0.95, "seed": 2026, "resamples": 2000})
        self.assertEqual(s["audit"], {"episodes": 2000, "max_calls": 50, "seed": 0,
                                      "se_factor": 3, "slack": 0.01})
        self.assertEqual(s["solver"], SOLVER)
        self.assertEqual(s["max_live_beliefs"], 2000)
        artifacts = REPO / "domains" / "cooperative_grid_wedge_po" / "artifacts"
        self.assertEqual(s["start_model"], {
            "label": "coopgrid-wedge-po-untrained", "tables": "untrained_tables.json",
            "tables_sha256": sha256((artifacts / "untrained_tables.json").read_bytes()),
            "policy": "untrained_pomdp_policy.json",
            "policy_sha256": sha256((artifacts / "untrained_pomdp_policy.json").read_bytes())})
        self.assertEqual(list(DOC["references"]), ["pomdp", "untrained"])

    def test_the_file_and_the_policies(self):
        text = (RESULTS / "on_policy_curves.json").read_text(encoding="utf-8")
        self.assertLess(len(text.encode("utf-8")), 1_000_000)
        self.assertEqual(t8_learning.dumps(json.loads(text)), text)
        self.assertEqual(sorted(p.name for p in POLICIES.iterdir()),
                         [f"{stem(0, n)}.policy.json" for n in NS])
        for n in NS:
            raw = (POLICIES / f"{stem(0, n)}.policy.json").read_bytes()
            self.assertEqual(sha256(raw), BY_KEY[(0, n)]["policy_sha256"], n)
            self.assertEqual(json.loads(raw)["solver"], SOLVER, n)
            self.assertEqual(json.loads(raw).get("stopped"), BY_KEY[(0, n)]["stopped"], n)

    def test_every_stop_record_is_the_rules(self):
        """A recorded stop is the rule's: the limit exceeded, the step cap and the precision
        condition still open (ADR T8, decision 6, amendment 1)."""
        for key, p in BY_KEY.items():
            st = p["stopped"]
            if st is None:
                continue
            self.assertEqual(list(st), ["rule", "limit", "live_beliefs", "iterations", "lower",
                                        "upper"], key)
            self.assertEqual((st["rule"], st["limit"]), ("live_beliefs", 2000), key)
            self.assertGreater(st["live_beliefs"], 2000, key)
            self.assertLessEqual(st["iterations"], 500, key)
            self.assertGreater(st["upper"] - st["lower"], 1e-6, key)

    def test_the_collection_records_chain_the_batches(self):
        for d in STREAMS:
            for r, n in enumerate(NS):
                c = BY_KEY[(d, n)]["collection"]
                start, stop = batch(r)
                self.assertEqual(c["episodes"], [start, stop - 1], (d, n))
                self.assertEqual(c["collector"], "coopgrid-wedge-po-untrained" if r == 0
                                 else label(d, NS[r - 1]), (d, n))
                self.assertEqual(sum(c["outcomes"].values()), stop - start, (d, n))

    def test_the_seed_rule_and_its_disjointness(self):
        collection = {seed(d, e) for d in STREAMS for e in range(500)}
        self.assertEqual(len(collection), 10_000)
        self.assertEqual([t8_on_policy.backend_seed(d, e) for d in (0, 7, 19) for e in (0, 499)],
                         [seed(d, e) for d in (0, 7, 19) for e in (0, 499)])
        self.assertFalse(collection & set(range(2000)))
        stage_a = set()
        for setup in (t8_data.WEDGE, t8_data.JAM):
            for d in range(t8_data.STREAMS):
                for e in range(t8_data.EPISODES):
                    stage_a.add(setup.backend_seed(d, e))
                    stage_a.add(setup.planner_seed(d, e))
        self.assertEqual(len(stage_a), 40_000)
        self.assertFalse(collection & stage_a)

    def test_the_backend_runs_on_the_collection_seed(self):
        """The recorded initial state of every stream-0 episode is the backend's reset state
        on seed 500000 + e."""
        episodes = stream0_chain()[-1][2]
        self.assertEqual(len(episodes), 500)
        for e, episode in enumerate(episodes):
            env = make_environment(seed=seed(0, e))
            self.assertEqual(t7_evaluation.literal_state(env.reset()), episode.initial, e)


# ── 2. stream 0's chain ────────────────────────────────────────────────────────────────────
class TestStreamZeroChain(unittest.TestCase):
    def test_every_grid_point_regenerates(self):
        for n, runs, episodes, fit, text, collector in stream0_chain():
            p = BY_KEY[(0, n)]
            self.assertEqual(len(episodes), n)
            self.assertEqual(episodes_digest(episodes), p["episodes_digest"], n)
            self.assertEqual([(q["name"], q["successes"], q["trials"], q["value"],
                               q["value_float"], q["flags"]) for q in p["parameters"]],
                             [(q.name, q.successes, q.trials, str(q.value), float(q.value),
                               list(q.flags)) for q in fit.parameters], n)
            self.assertEqual((fit.unexplained, fit.unidentified), (0, 0), n)
            self.assertEqual((p["unexplained"], p["unidentified"]), (0, 0), n)
            skills = [SKILL[t.action] for c in runs for t in c.episode.transitions]
            outcomes = [c.outcome for c in runs]
            self.assertEqual(p["collection"], {
                "collector": collector, "episodes": [n - len(runs), n - 1],
                "outcomes": {"goal": outcomes.count("goal_reached"),
                             "halted": outcomes.count("halted_no_plan")
                             + outcomes.count("halted_repeated_failure"),
                             "faulted": outcomes.count("faulted"),
                             "budget": outcomes.count("budget_exhausted")},
                "faults": sum(c.faults for c in runs),
                "discrepancies": sum(c.discrepancies for c in runs),
                "executed_calls": len(skills), "inspect_calls": skills.count("Inspect"),
                "clear_jam_calls": skills.count("ClearJam")}, n)
            self.assertEqual(sha256(text.encode("utf-8")), p["tables_sha256"], n)
            policy = committed_policy(n)
            policy.check(stream0_tables(n))
            self.assertEqual(len(policy.alphas), p["alpha_vectors"])
            self.assertEqual(policy.value_b0, p["value_b0"])

    def test_a_policy_is_refused_on_another_rounds_tables(self):
        with self.assertRaises(ValueError):
            committed_policy(100).check(stream0_tables(200))


# ── 3.-4. stream 0: audits, replay ─────────────────────────────────────────────────────────
class TestStreamZeroPolicies(unittest.TestCase):
    def test_3_the_audits_reproduce(self):
        for n in NS:
            a = audit_policy(stream0_tables(n), committed_policy(n))
            self.assertEqual(
                {"mean": a.mean, "standard_error": a.standard_error, "difference": a.difference,
                 "planner_failures": a.simulation.planner_failures,
                 "capped": a.simulation.capped, "passes": a.passes},
                BY_KEY[(0, n)]["audit"], n)

    def test_4_the_replay_through_the_real_loop(self):
        for n in NS:
            rows = t8_learning.evaluate_model(stream0_tables(n), committed_policy(n),
                                              ModelVersion(1, label(0, n)), range(200))
            self.assertEqual(t8_learning.replay_record(rows), BY_KEY[(0, n)]["replay"], n)


# ── 5. the statistics ──────────────────────────────────────────────────────────────────────
class TestTheStatistics(unittest.TestCase):
    def test_the_curve(self):
        rows = DOC["curve"]
        self.assertEqual([r["n"] for r in rows], list(NS))
        for r in rows:
            pts = [BY_KEY[(d, r["n"])]["evaluation"] for d in STREAMS]
            self.assertEqual(r["mean_return"], interval([p["mean_return"] for p in pts]))
            self.assertEqual(r["diff_true"], interval([p["diff_true"] for p in pts]))

    def test_diff_true_is_paired_on_the_true_model(self):
        true = DOC["references"]["pomdp"]["mean_return"]
        for p in POINTS:
            e = p["evaluation"]
            self.assertAlmostEqual(e["diff_true"], e["mean_return"] - true, places=9)

    def test_the_references_equal_stage_a(self):
        stage_a = json.loads((RESULTS / "learning_curves.json").read_text(encoding="utf-8"))
        for name in ("pomdp", "untrained"):
            self.assertEqual(DOC["references"][name], stage_a["references"][name], name)

    def test_the_stage_a_curve_is_the_committed_one(self):
        raw = (RESULTS / "learning_curves.json").read_bytes()
        self.assertEqual(sha256(raw), STAGE_A_SHA256)
        a = DOC["stage_a"]
        self.assertEqual(a["file"], "learning_curves.json")
        self.assertEqual(a["sha256"], STAGE_A_SHA256)
        self.assertEqual(a["learner"], "fit")
        self.assertEqual(a["curve"], json.loads(raw)["curves"]["fit"])


# ── 6. the reported items ──────────────────────────────────────────────────────────────────
class TestTheReportedItems(unittest.TestCase):
    def param(self, d: int, n: int, name: str) -> Dict[str, Any]:
        return next(q for q in BY_KEY[(d, n)]["parameters"] if q["name"] == name)

    def test_trials_and_no_data(self):
        rows = DOC["reported"]["trials"]
        self.assertEqual([r["n"] for r in rows], list(NS))
        for r in rows:
            self.assertEqual(list(r["parameters"]), PARAMETERS)
            for name, got in r["parameters"].items():
                trials = [self.param(d, r["n"], name)["trials"] for d in STREAMS]
                self.assertEqual(got, {
                    "mean_trials": statistics.fmean(trials), "min_trials": min(trials),
                    "no_data_streams": sum("no_data" in self.param(d, r["n"], name)["flags"]
                                           for d in STREAMS)}, (r["n"], name))

    def test_the_inspecting_streams(self):
        rep = DOC["reported"]["inspect"]
        for d, st in zip(STREAMS, rep["streams"]):
            self.assertEqual(st["d"], d)
            rounds = [r for r, n in enumerate(NS)
                      if BY_KEY[(d, n)]["collection"]["inspect_calls"]]
            if not rounds:
                self.assertIsNone(st["first_inspect"], d)
                continue
            c = BY_KEY[(d, NS[rounds[0]])]["collection"]
            self.assertEqual(st["first_inspect"], {
                "round": rounds[0], "collector": c["collector"], "episodes": c["episodes"],
                "inspect_calls": c["inspect_calls"]}, d)
        self.assertEqual(rep["streams_ever"],
                         sum(st["first_inspect"] is not None for st in rep["streams"]))

    def test_the_stopped_solves(self):
        rows = DOC["reported"]["stopped_solves"]
        self.assertEqual([(r["round"], r["n"]) for r in rows], list(enumerate(NS)))
        for r in rows:
            stopped = [d for d in STREAMS if BY_KEY[(d, r["n"])]["stopped"] is not None]
            gaps = [BY_KEY[(d, r["n"])]["stopped"]["upper"] - BY_KEY[(d, r["n"])]["stopped"]
                    ["lower"] for d in stopped]
            self.assertEqual(r, {"round": r["round"], "n": r["n"], "stopped": len(stopped),
                                 "streams": stopped,
                                 "largest_gap": max(gaps) if gaps else None})

    def test_audits_faults_and_discrepancies(self):
        rep = DOC["reported"]
        failed = [p["label"] for p in POINTS if not p["audit"]["passes"]]
        self.assertEqual(rep["audits"], {"passed": 140 - len(failed), "policies": 140,
                                         "failed": failed})
        for p in POINTS:                                          # the audit rule, re-applied
            a = p["audit"]
            self.assertEqual(a["passes"], a["planner_failures"] == 0
                             and abs(a["difference"]) <= 3 * a["standard_error"] + 0.01)
        self.assertEqual(rep["evaluation"], {
            "faults": sum(p["evaluation"]["faults"] for p in POINTS),
            "discrepancies": sum(p["evaluation"]["discrepancies"] for p in POINTS),
            "points_with_faults_or_discrepancies": [
                p["label"] for p in POINTS
                if p["evaluation"]["faults"] or p["evaluation"]["discrepancies"]]})
        cs = [p["collection"] for p in POINTS]
        self.assertEqual(rep["collection"], {
            "episodes": 10_000, "faults": sum(c["faults"] for c in cs),
            "discrepancies": sum(c["discrepancies"] for c in cs),
            "executed_calls": sum(c["executed_calls"] for c in cs),
            "inspect_calls": sum(c["inspect_calls"] for c in cs),
            "clear_jam_calls": sum(c["clear_jam_calls"] for c in cs)})
        self.assertEqual(rep["collection"]["faults"], 0)          # a fault stops the run


# ── 6b. the measured result (stage B, run of 2026-12-16; reported, not gated) ──────────────
class TestTheMeasuredResult(unittest.TestCase):
    """Facts of the committed run, asserted so that a regeneration that changes them fails."""

    def test_no_stream_ever_inspects_and_inspect_accuracy_never_gets_data(self):
        """0 `Inspect` calls in the 10,000 collection episodes; `inspect_accuracy` is `no_data`
        in all 20 streams at every N (its value stays the prior mean 1/2)."""
        rep = DOC["reported"]
        self.assertEqual(rep["inspect"]["streams_ever"], 0)
        self.assertEqual(rep["collection"]["inspect_calls"], 0)
        for row in rep["trials"]:
            self.assertEqual(row["parameters"]["inspect_accuracy"],
                             {"mean_trials": 0, "min_trials": 0, "no_data_streams": 20})
        for p in POINTS:
            q = next(q for q in p["parameters"] if q["name"] == "inspect_accuracy")
            self.assertEqual((q["value"], q["flags"]), ("1/2", ["no_data"]))

    def test_the_stops_the_audits_and_the_soundness(self):
        """The rule stopped 1, 1, 1, 3, 2, 2, 2 solves per round (streams 3, 16, 19); one audit
        fails (stream 19 at N = 200, upward: mean above value_b0 by more than 3 SE + 0.01); 0
        faults and 0 discrepancies in collection and in evaluation."""
        rep = DOC["reported"]
        self.assertEqual([r["stopped"] for r in rep["stopped_solves"]], [1, 1, 1, 3, 2, 2, 2])
        self.assertEqual(sorted({d for r in rep["stopped_solves"] for d in r["streams"]}),
                         [3, 16, 19])
        self.assertEqual(rep["audits"]["failed"], ["coopgrid-wedge-po-fit-p-d19-n200"])
        a = BY_KEY[(19, 200)]["audit"]
        self.assertEqual(a["planner_failures"], 0)
        self.assertGreater(a["difference"], 3 * a["standard_error"] + 0.01)
        self.assertIsNotNone(BY_KEY[(19, 200)]["stopped"])
        self.assertEqual((rep["evaluation"]["faults"], rep["evaluation"]["discrepancies"]),
                         (0, 0))
        self.assertEqual((rep["collection"]["faults"], rep["collection"]["discrepancies"]),
                         (0, 0))
        self.assertTrue(all(BY_KEY[(0, n)]["stopped"] is None for n in NS))

    def test_the_curve_stays_below_stage_a_from_50_on(self):
        """Measured: the stream-mean return minus the true model stays between -0.0968 and
        -0.0987 from N = 100 on (upper CI bounds below -0.09); stage A's fit curve is above it at
        every N from 50 on."""
        b = {r["n"]: r for r in DOC["curve"]}
        a = {r["n"]: r for r in DOC["stage_a"]["curve"]}
        for n in (100, 200, 500):
            self.assertLess(b[n]["diff_true"]["ci"][1], -0.09, n)
        for n in (50, 100, 200, 500):
            self.assertGreater(a[n]["mean_return"]["mean"], b[n]["mean_return"]["mean"], n)


# ── 7. the collector ───────────────────────────────────────────────────────────────────────
class TestTheGreedyCollector(unittest.TestCase):
    def test_it_is_deterministic_and_the_stream_matters(self):
        start = (untrained_tables(), untrained_policy(), UNTRAINED_VERSION)
        first = t8_on_policy.collect(*start, 0, 0, 5)
        again = t8_on_policy.collect(*start, 0, 0, 5)
        self.assertEqual(first, again)
        self.assertEqual([c.episode for c in first], list(stream0_chain()[0][2]))
        other = t8_on_policy.collect(*start, 1, 0, 5)
        self.assertNotEqual([c.episode for c in first], [c.episode for c in other])
        self.assertEqual(episodes_digest([c.episode for c in other]),
                         BY_KEY[(1, 5)]["episodes_digest"])


# ── 8. the offline CLI ─────────────────────────────────────────────────────────────────────
class TestTheOfflineCli(unittest.TestCase):
    def test_on_policy_prints_both_curves(self):
        lines: List[str] = []
        self.assertEqual(t8_learning.main(["--on-policy"], out=lines.append), 0)
        self.assertEqual(lines, t8_on_policy.report(DOC))
        stage_a = {r["n"]: r for r in DOC["stage_a"]["curve"]}
        for r in DOC["curve"]:
            a = stage_a[r["n"]]
            row = next(line for line in lines if line.startswith(f"| {r['n']} | "))
            self.assertIn(f"| {t8_learning._ci(r['mean_return'])} "
                          f"| {t8_learning._ci(r['diff_true'], '+')} "
                          f"| {t8_learning._ci(a['mean_return'])} "
                          f"| {t8_learning._ci(a['diff_true'], '+')} |", row)

    def test_stage_a_report_is_unchanged(self):
        lines: List[str] = []
        self.assertEqual(t8_learning.main([], out=lines.append), 0)
        self.assertEqual(lines, t8_learning.report(t8_learning.load()))
        self.assertTrue(lines[0].startswith("T8 stage A"))


# ── 9.-10. opt-in: Julia ───────────────────────────────────────────────────────────────────
def julia() -> str:
    return os.environ.get("MAAOS_JULIA_BIN", "julia")


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to re-solve with Julia")
class TestJuliaResolvesStreamZero(unittest.TestCase):
    def test_the_7_policies_byte_for_byte(self):
        """Each round collects with the policy JUST solved here, not the committed one."""
        with tempfile.TemporaryDirectory() as tmp:
            tables, policy, model = untrained_tables(), untrained_policy(), UNTRAINED_VERSION
            episodes: Tuple[Episode, ...] = ()
            for r, n in enumerate(NS):
                start, stop = batch(r)
                runs = t8_on_policy.collect(tables, policy, model, 0, start, stop)
                episodes = episodes + tuple(c.episode for c in runs)
                _, text = tables_text(0, n, episodes)
                work = pathlib.Path(tmp) / f"n{n:03d}"
                work.mkdir()
                (work / f"{stem(0, n)}.tables.json").write_text(text, encoding="utf-8")
                subprocess.run([julia(), "--project=julia", "julia/solve_many.jl", str(work)],
                               cwd=REPO, check=True, capture_output=True, text=True)
                raw = (work / f"{stem(0, n)}.policy.json").read_bytes()
                self.assertEqual(raw, (POLICIES / f"{stem(0, n)}.policy.json").read_bytes(), n)
                tables = Tables.from_json(json.loads(text))
                policy = AlphaVectorPolicy.from_json(json.loads(raw))
                model = ModelVersion(1, label(0, n))


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to solve with Julia")
class TestTheLiveBeliefRule(unittest.TestCase):
    """ADR T8, decision 6, amendment 1. The first model of stream 19 (the untrained policy on
    backend seeds 690000-690004, fitted, compiled) is the one that ran the first stage-B run out
    of memory; under the rule its solve stops."""

    def test_stream_19_first_model_is_stopped_and_passes_its_audit(self):
        runs = t8_on_policy.collect(untrained_tables(), untrained_policy(), UNTRAINED_VERSION,
                                    19, 0, 5)
        self.assertEqual([seed(19, e) for e in range(5)], list(range(690_000, 690_005)))
        _, text = tables_text(19, 5, tuple(c.episode for c in runs))
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            (work / f"{stem(19, 5)}.tables.json").write_text(text, encoding="utf-8")
            subprocess.run([julia(), "--project=julia", "julia/solve_many.jl", str(work)],
                           cwd=REPO, check=True, capture_output=True, text=True)
            raw = json.loads((work / f"{stem(19, 5)}.policy.json").read_text(encoding="utf-8"))
        self.assertEqual(list(raw)[-2:], ["solver", "stopped"])
        self.assertEqual(raw["solver"], SOLVER)
        stopped = raw["stopped"]
        self.assertEqual((stopped["rule"], stopped["limit"]), ("live_beliefs", 2000))
        self.assertGreater(stopped["live_beliefs"], 2000)
        self.assertLess(stopped["iterations"], 501)
        self.assertGreater(stopped["upper"] - stopped["lower"], 1e-6)
        tables = Tables.from_json(json.loads(text))
        policy = AlphaVectorPolicy.from_json(raw)
        policy.check(tables)
        self.assertTrue(audit_policy(tables, policy).passes)


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1"
                     and os.environ.get("MAAOS_T8_FULL") == "1",
                     "opt-in: set MAAOS_JULIA=1 and MAAOS_T8_FULL=1 for the whole regeneration")
class TestTheWholeRegeneration(unittest.TestCase):
    def test_on_policy_curves_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, out = pathlib.Path(tmp) / "work", pathlib.Path(tmp) / "out"
            t8_on_policy.regenerate(work, out, os.cpu_count() or 1, julia(), log=lambda s: None)
            self.assertEqual((out / "on_policy_curves.json").read_bytes(),
                             (RESULTS / "on_policy_curves.json").read_bytes())
            for n in NS:
                name = f"{stem(0, n)}.policy.json"
                self.assertEqual((out / "on_policy_policies" / name).read_bytes(),
                                 (POLICIES / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
