"""Thesis phase T9, subtask S5: the test-domain results and gate G-G items 1 and 7.

ADR `docs/decisions/T9_GENERATION.md`, decision 10; gate G-G in
`docs/thesis/THESIS_IMPLEMENTATION.md`. The harness is `tests/t9_curves.py`; the committed results
are `docs/thesis/results/t9/generation_curves.json` and the replay candidate's stream-0 policies
under `docs/thesis/results/t9/policies/`, regenerated (opt-in Julia, no LLM) by

    python -B -m tests.t9_curves --regenerate WORKDIR --run test1 --out docs/thesis/results/t9

Default suite, offline, no Julia, from the committed files (each class SKIPS while the result
file does not exist yet):

1. every row of the plan (`tests.t9_generation.TEST_PLAN`) is in the document with every
   planned sample (this one FAILS when the file exists and a row or a sample is missing);
2. gate item 1: the committed replies replayed through the pipeline give the document's
   samples, verdicts and candidate versions exactly;
3. gate item 1: the replay candidate's tables fitted on stream 0 at N = 100 equal the reference
   evaluator row for row (`tests/test_t4_pomdp.py`, the T4 gate check);
4. gate item 7: the fits regenerated from the seeds give the document's unexplained counts and
   model keys at (stream 0, N = 100) for every candidate; with `MAAOS_T9_FULL=1` at every
   (candidate, stream, N), the unchecked point and the pool;
5. gate item 7: the committed policies `check` against the regenerated tables and replay on seeds
   0-199 through the real loop to the recorded records;
6. the curves, the gate block and the per-set N = 100 blocks recomputed from the document's own
   points equal the stored ones (statistics only), and the offline report prints the gate.

Always (offline, no committed file needed): the generation records and the plan-sized sets of a
fake run built from the stand-ins; the replay-candidate rule; a synthetic document through
`document`, `recomputed`, `write_results` and `report`.

`MAAOS_T9_RESULTS`, `MAAOS_T9_REPLIES` and `MAAOS_T9_RUN` point the committed-file checks at
another result directory, replies root and run (used to exercise them on a stand-in run).
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pomdp import AlphaVectorPolicy, Tables, compile_tables
from pomdp.generation import ReviseRequest
from tests import t8_data, t8_learning
from tests import t9_curves as curves
from tests import t9_generation as harness
from tests.t9_live import CallRecord, TransportError
from tests import test_t4_pomdp as t4   # a module, so its test classes are not collected twice

FULL = os.environ.get("MAAOS_T9_FULL") == "1"
RESULTS = pathlib.Path(os.environ.get("MAAOS_T9_RESULTS") or curves.RESULTS)
REPLIES = pathlib.Path(os.environ.get("MAAOS_T9_REPLIES") or harness.REPLIES)
RUN = os.environ.get("MAAOS_T9_RUN") or harness.TEST_RUN
DOC_FILE = RESULTS / curves.RESULT_FILE


def _load() -> Optional[Dict[str, Any]]:
    if not DOC_FILE.exists():
        return None
    return json.loads(DOC_FILE.read_text(encoding="utf-8"))


DOC = _load()
needs_doc = unittest.skipIf(DOC is None, f"{DOC_FILE.name} is not committed yet (S5 stage B)")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_SETS: Dict[str, Any] = {}


def stored_sets() -> List[curves.CandidateSet]:
    """The committed run's candidate sets, replayed once per process."""
    if "sets" not in _SETS:
        _SETS["sets"] = curves.llm_sets(RUN, REPLIES)
    return list(_SETS["sets"])


def by_id() -> Dict[str, curves.Candidate]:
    return {c.id: c for s in stored_sets() for c in s.candidates}


# ── a fake run from the stand-ins (no LLM) ──────────────────────────────────────────────────
NOT_JSON = "I cannot write JSON today."


class ScriptedWriter:
    """Answers by sample: a stand-in name, NOT_JSON, ("revise", first, second) for a first answer
    and a revised one, or "transport" (every attempt fails). Records calls as `LiveWriter`."""

    def __init__(self, model: str, script: Mapping[int, Any]) -> None:
        self.model = model
        self.script = script
        self.records: List[CallRecord] = []
        self.docs = {k: json.dumps(v) for k, v in curves.stand_in_documents().items()}

    def _text(self, what: str) -> str:
        return self.docs.get(what, what)

    def complete(self, request: Any, sample: int, /) -> str:
        kind = "revise" if isinstance(request, ReviseRequest) else "write"
        what = self.script[sample]
        record = CallRecord(sha256(request.key().encode("utf-8")), kind, sample, self.model, {},
                            problems=request.problems if kind == "revise" else None,
                            messages=[{"role": "user", "content": kind}], thinking_chars=0,
                            seconds=0.0, prompt_tokens=0, completion_tokens=0, cut=False)
        if what == "transport":
            record.attempts = [{"attempt": 0, "seconds": 0.0, "error": "ConnectionError: x"}]
            record.error = "ConnectionError: x"
            self.records.append(record)
            raise TransportError(record)
        if isinstance(what, tuple):
            answer = self._text(what[1] if kind == "write" else what[2])
        else:
            answer = self._text(what)
        record.attempts = [{"attempt": 0, "seconds": 0.0, "error": None}]
        record.raw_completion = record.answer = answer
        self.records.append(record)
        return answer


def default_script(row: harness.PlanRow) -> Dict[int, Any]:
    """A plan-shaped stand-in run: every structure, a revised sample, an unusable one and one
    lost at the transport level in the gated row."""
    names = list(curves.stand_in_documents())
    script: Dict[int, Any] = {s: names[s % len(names)] for s in row.samples}
    if row.row == curves.GATED:
        script[1] = "never_wedges"
        script[2] = "inspect_at_handle"
        script[3] = ("revise", NOT_JSON, "one_shake")
        script[4] = ("revise", NOT_JSON, NOT_JSON)
        script[5] = "transport"
        script[6] = "true"
    if row.row == "gemma4:e4b":
        script[1] = ("revise", NOT_JSON, NOT_JSON)
    return script


def build_fake_run(root: pathlib.Path, run: str = "t",
                   script_of: Any = default_script) -> None:
    def options_of(row: harness.PlanRow) -> Dict[str, Any]:
        return {"temperature": row.temperature}

    harness.prepare(run, harness.SETUPS["wedge"], harness.TEST_PLAN, options_of=options_of,
                    versions={"dspy": "x", "ollama": "y"}, root=root)
    harness.run_plan(run, harness.SETUPS["wedge"], harness.TEST_PLAN,
                     lambda row: ScriptedWriter(row.model, script_of(row)),
                     options_of=options_of, root=root, log=lambda s: None)


# ── always: the fake run, the rule, a synthetic document ───────────────────────────────────
class TestFakeRunGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls._tmp.name)
        build_fake_run(cls.root)
        cls.sets = {s.name: s for s in curves.llm_sets("t", cls.root)}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_k_is_the_plan_and_a_lost_sample_stays_in_it(self):
        for row in harness.TEST_PLAN:
            s = self.sets[row.row]
            self.assertEqual(len(s.samples), len(row.samples))
            self.assertEqual([r["sample"] for r in s.generation], list(s.samples))
        gated = self.sets[curves.GATED]
        lost = gated.generation[4]
        self.assertEqual((lost["sample"], lost["verdict"], lost["usable"]),
                         ("gemma4-31b-cloud-s05", curves.MISSING, False))
        self.assertNotIn("gemma4-31b-cloud-s05", [c.id for c in gated.candidates])
        self.assertEqual(len(gated.candidates), 18)          # s04 unusable, s05 lost

    def test_the_generation_records(self):
        g = self.sets[curves.GATED].generation
        self.assertEqual({k: g[0][k] for k in ("verdict", "first_verdict", "problems_fed_back",
                                               "rounds")}, {"verdict": "usable",
                                                            "first_verdict": "usable",
                                                            "problems_fed_back": 0,
                                                            "rounds": 1})
        self.assertNotIn("final_problems", g[0])
        self.assertEqual(g[0]["version"],
                         "coopgrid-wedge-po-gen-gemma4-31b-cloud-s01.r0")
        revised = g[2]
        self.assertEqual((revised["first_verdict"], revised["rounds"], revised["usable"]),
                         ("rejected", 2, True))
        self.assertGreater(revised["problems_fed_back"], 0)
        unusable = g[3]
        self.assertEqual((unusable["verdict"], unusable["rounds"]), ("rejected", 2))
        self.assertTrue(unusable["final_problems"])
        self.assertIsNone(unusable["version"])
        t0 = self.sets["gemma4:31b-cloud@t0"]
        self.assertEqual(t0.samples, ("gemma4-31b-cloud-t0-s42",))

    def test_the_replay_rule_on_the_fake_run(self):
        # s01 never wedges (inconsistent), s02 inspects at the handle (inconsistent), s03 is
        # consistent: the gated set's lowest consistent sample.
        consistent = {c.id: c.id.endswith(("s03", "s06", "s42")) for s in self.sets.values()
                      for c in s.candidates}
        chosen = curves.replay_candidate(list(self.sets.values()), consistent)
        self.assertEqual(chosen.id if chosen else None, "gemma4-31b-cloud-s03")
        nothing_gated = {k: v and "t0" in k for k, v in consistent.items()}
        chosen = curves.replay_candidate(list(self.sets.values()), nothing_gated)
        self.assertEqual(chosen.id if chosen else None, "gemma4-31b-cloud-t0-s42")
        self.assertIsNone(curves.replay_candidate(list(self.sets.values()), {}))


def synthetic_parts(cands: Sequence[curves.Candidate]):
    """Grids, pools and model records without a fit or a solve: candidate i is rejected from
    N = 50 on odd streams when i is odd; every accepted point of candidate i at N maps to model
    "k<i>-<N>", whose return is 1 + i / 10 + N / 1000; one model is too large."""
    grids, records = [], {}
    for i, c in enumerate(cands):
        for d in curves.DATASETS:
            rows = []
            for n in curves.NS:
                bad = i % 2 == 1 and d % 2 == 1 and n >= 50
                key = f"k{i}-{n:03d}"
                row: Dict[str, Any] = {"n": n, "unexplained": 3 if bad else 0}
                if not bad:
                    row.update({"model": key, "states": 40,
                                "status": "too_large" if (i, n) == (0, 5) else "ok"})
                rows.append(row)
                records.setdefault(key, {
                    "key": key, "file": f"m-{key}", "states": 40,
                    "status": "too_large" if (i, n) == (0, 5) else "ok",
                    "first": {"candidate": c.id, "d": d, "n": n}, "grid_points": 1,
                    "unchecked_points": 0})
            grids.append({"candidate": c.id, "d": d, "rows": rows,
                          "smallest_rejecting_n": 50 if i % 2 == 1 and d % 2 == 1 else None,
                          "unchecked": {"n": 100, "unexplained": 0, "model": f"k{i}-100",
                                        "states": 40, "status": "ok"}})
    for key, r in records.items():
        if r["status"] != "ok":
            continue
        i, n = (int(x) for x in key[1:].split("-"))
        r.update({"tables_sha256": "t" + key, "policy_sha256": "p" + key, "alpha_vectors": 3,
                  "value_b0": 1.0, "audit": {"passes": i != 2},
                  "evaluation": {"mean_return": 1 + i / 10 + n / 1000,
                                 "outcomes": {"accepted": 1990, "halted": 10},
                                 "faults": 0, "discrepancies": 2},
                  "solver": {"name": "fake"}})
    pools = [{"episodes": 10_000, "unexplained": i % 2, "examples": [],
              "consistent": i % 2 == 0} for i in range(len(cands))]
    return grids, pools, [records[k] for k in sorted(records)]


class TestSyntheticDocument(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cands = curves.stand_ins()
        s = curves.stand_in_set()
        cls.grids, cls.pools, cls.records = synthetic_parts(cands)
        chosen = curves.replay_candidate([s], {c.id: p["consistent"]
                                               for c, p in zip(cands, cls.pools)})
        keys = curves.replay_keys(chosen.id, cls.grids)
        replays = {k: {"seeds": [0, 199], "mean_return": 1.0} for k in keys.values()
                   if k is not None}
        cls.doc = json.loads(curves.dumps(curves.document(
            [s], cls.grids, cls.pools, cls.records, t8_learning.load(), "sha", replays)))

    def test_the_new_fields(self):
        doc = self.doc
        s = doc["sets"][curves.STAND_INS]
        self.assertEqual(len(s["generation"]), 5)
        self.assertEqual(s["at_gate_n"]["points"], 5 * 20 - 2 * 10)
        self.assertEqual(s["at_gate_n"]["discrepancies"], 2 * 80)
        self.assertEqual(s["at_gate_n"]["halted"], 10 * 80)
        self.assertEqual(s["at_gate_n"]["episodes"], 80 * 2000)
        self.assertEqual(s["unchecked"]["streams"], 100)
        r = doc["candidates"][0]
        self.assertEqual(r["generation"]["first_verdict"], "usable")
        self.assertEqual(r["structure"]["parameters"], 5)
        rp = doc["replay"]
        self.assertEqual((rp["candidate"], rp["set"]), ("standin-true", curves.STAND_INS))
        self.assertEqual([p["n"] for p in rp["points"]], list(curves.NS))
        self.assertEqual(rp["points"][0]["status"], "too_large")      # (0, 5) is too large
        self.assertIsNone(rp["points"][0]["file"])
        self.assertEqual(rp["points"][1]["file"], "standin-true-d00-n010.policy.json")

    def test_recomputed_equals_stored(self):
        again = curves.recomputed(self.doc)
        self.assertEqual(again["curves"], self.doc["curves"])
        self.assertEqual(again["gate"], self.doc["gate"])
        for name, s in self.doc["sets"].items():
            self.assertEqual(again["sets"][name], {"at_gate_n": s["at_gate_n"],
                                                   "unchecked": s["unchecked"]})
        # A changed point is seen.
        broken = json.loads(json.dumps(self.doc))
        broken["models"][1]["evaluation"]["mean_return"] += 1.0
        self.assertNotEqual(curves.recomputed(broken)["curves"], self.doc["curves"])

    def test_write_results_and_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, out = pathlib.Path(tmp) / "work", pathlib.Path(tmp) / "out"
            (work / curves.TABLES_DIR).mkdir(parents=True)
            for p in self.doc["replay"]["points"]:
                if p["file"]:
                    (work / curves.TABLES_DIR / (curves.model_stem(p["model"])
                                                 + t8_learning.POLICY_SUFFIX)).write_text(p["model"])
            written = curves.write_results(self.doc, work, out)
            self.assertEqual(len(written), 6)
            self.assertEqual((out / curves.POLICY_DIR / written[0]).read_text(),
                             "k0-010")
            self.assertEqual((out / curves.RESULT_FILE).read_text(encoding="utf-8"),
                             curves.dumps(self.doc))
            (out / curves.POLICY_DIR / "stale.policy.json").write_text("x")
            with self.assertRaises(RuntimeError):
                curves.write_results(self.doc, work, out)
            lines: List[str] = []
            self.assertEqual(curves.main(["--report", str(out / curves.RESULT_FILE)],
                                         out=lines.append), 0)
        text = "\n".join(lines)
        self.assertIn("Set stand-ins (reported): usable 5 of 5, consistent 3 of 5", text)
        self.assertIn("- item 2: usable 5 of 5 (threshold 4): reported", text)
        self.assertIn("| standin-true | usable | 0 | 5 |", text)
        self.assertIn("Models not solved (over 200 states or not compiled): 1", text)
        self.assertIn("Replay candidate: standin-true (stand-ins)", text)


# ── the committed results ───────────────────────────────────────────────────────────────────
@needs_doc
class TestThePlanIsInTheDocument(unittest.TestCase):
    def test_every_row_and_every_planned_sample(self):
        assert DOC is not None
        self.assertEqual(DOC["format"], curves.FORMAT)
        for row in harness.TEST_PLAN:
            with self.subTest(row=row.row):
                self.assertIn(row.row, DOC["sets"], "a row of the plan is missing")
                s = DOC["sets"][row.row]
                slug = harness.model_slug(row.row)
                self.assertEqual(s["samples"], [f"{slug}-s{n:02d}" for n in row.samples])
                self.assertEqual(s["k"], len(row.samples))
                self.assertEqual([r["sample"] for r in s["generation"]], s["samples"])
        self.assertEqual(list(DOC["sets"]), [r.row for r in harness.TEST_PLAN])


@needs_doc
class TestTheRepliesReplay(unittest.TestCase):
    """Gate item 1: the committed replies through the pipeline, no LLM."""

    def test_samples_verdicts_and_versions(self):
        assert DOC is not None
        reports = {r["candidate"]: r for r in DOC["candidates"]}
        for s in stored_sets():
            with self.subTest(set=s.name):
                stored = DOC["sets"][s.name]
                self.assertEqual(list(s.samples), stored["samples"])
                self.assertEqual(list(s.generation), stored["generation"])
                self.assertEqual([c.id for c in s.candidates], stored["candidates"])
                for c in s.candidates:
                    self.assertEqual(str(c.domain.model_version), reports[c.id]["version"])
                    self.assertEqual(reports[c.id]["structure"], curves.structure(c))


@functools.lru_cache(maxsize=None)
def full_stream(d: int):
    """Stream d's 500 episodes, as the grid fits them (`fit_point` takes the first N)."""
    return t8_data.stream(d, t8_data.EPISODES)


def _fit_tables(c: curves.Candidate, d: int, n: int):
    fit = curves.fit_point(c, d, n, full_stream(d))
    return fit, compile_tables(fit.domain, c.problem)


@needs_doc
class TestTheReplayCandidate(unittest.TestCase):
    def setUp(self):
        assert DOC is not None
        if DOC["replay"]["candidate"] is None:
            self.skipTest(DOC["replay"]["note"])
        self.cand = by_id()[DOC["replay"]["candidate"]]

    def test_it_is_the_rule(self):
        assert DOC is not None
        consistent = {r["candidate"]: r["pool"]["consistent"] for r in DOC["candidates"]}
        chosen = curves.replay_candidate(stored_sets(), consistent)
        self.assertEqual(chosen.id if chosen else None, DOC["replay"]["candidate"])

    def test_the_tables_at_n100_equal_the_reference_evaluator(self):
        """Gate item 1: the fitted candidate's tables, row by row (the T4 gate check)."""
        fit, tables = _fit_tables(self.cand, t8_learning.REPLAY_DATASET, curves.GATE_N)
        self.assertEqual(fit.unexplained, 0)
        checked = t4.TestTheCompiledTablesEqualTheReferenceEvaluator._check(
            self, fit.domain, self.cand.problem)   # type: ignore[arg-type]
        self.assertEqual(checked.dumps(), tables.dumps())


@needs_doc
class TestTheFitsRegenerate(unittest.TestCase):
    """Gate item 7: the unexplained counts and the model keys from the seeds."""

    def _points(self):
        assert DOC is not None
        if FULL:
            return list(DOC["index"])
        return [e for e in DOC["index"] if e["d"] == 0 and e["n"] == curves.GATE_N]

    def test_the_grid_points(self):
        cands = by_id()
        for e in self._points():
            c = cands[e["candidate"]]
            fit = curves.fit_point(c, e["d"], e["n"], full_stream(e["d"]))
            with self.subTest(candidate=c.id, d=e["d"], n=e["n"]):
                self.assertEqual(fit.unexplained, e["unexplained"])
                if fit.unexplained == 0:
                    _, entry = curves.compiled(fit, c)
                    self.assertEqual(entry["model"] or entry["status"], e["model"])

    @unittest.skipUnless(FULL, "MAAOS_T9_FULL=1: the unchecked points and the pool")
    def test_the_unchecked_points_and_the_pool(self):
        assert DOC is not None
        cands = by_id()
        all_streams = [full_stream(d) for d in curves.DATASETS]
        for u in DOC["unchecked"]:
            c = cands[u["candidate"]]
            fit = curves.fit_point(c, u["d"], u["n"], all_streams[u["d"]])
            _, entry = curves.compiled(fit, c)
            self.assertEqual((fit.unexplained, entry["model"] or entry["status"]),
                             (u["unexplained"], u["model"]))
        everything = curves.pool(all_streams)
        for r in DOC["candidates"]:
            self.assertEqual(curves.pool_check(cands[r["candidate"]], everything), r["pool"])


@needs_doc
class TestTheCommittedPolicies(unittest.TestCase):
    """Gate item 7: each committed policy against its regenerated tables, and its replay on
    seeds 0-199 through the real loop."""

    def test_check_and_replay(self):
        assert DOC is not None
        records = {m["key"]: m for m in DOC["models"]}
        cands = by_id()
        points = [p for p in DOC["replay"]["points"] if p["file"]]
        present = sorted(x.name for x in (RESULTS / curves.POLICY_DIR).glob("*.policy.json"))
        self.assertEqual(present, sorted(p["file"] for p in points))
        for p in points:
            with self.subTest(n=p["n"]):
                rec = records[p["model"]]
                first = rec["first"]
                c = cands[first["candidate"]]
                fit = curves.fit_point(c, first["d"], first["n"], full_stream(first["d"]))
                tables, entry = curves.compiled(fit, c)
                assert tables is not None
                self.assertEqual(entry["model"], p["model"])
                text = tables.dumps()
                self.assertEqual(sha256(text.encode("utf-8")), p["tables_sha256"])
                path = RESULTS / curves.POLICY_DIR / p["file"]
                self.assertEqual(sha256(path.read_bytes()), p["policy_sha256"])
                policy = AlphaVectorPolicy.from_json(json.loads(path.read_text("utf-8")))
                readback = Tables.from_json(json.loads(text))
                policy.check(readback)
                rows = t8_learning.evaluate_model(readback, policy,
                                                  curves.model_version(p["model"]),
                                                  t8_learning.REPLAY_SEEDS)
                self.assertEqual(t8_learning.replay_record(rows), p["replay"])


@needs_doc
class TestTheStatistics(unittest.TestCase):
    def test_recomputed_from_the_points(self):
        assert DOC is not None
        again = curves.recomputed(DOC)
        self.assertEqual(again["curves"], DOC["curves"])
        self.assertEqual(again["gate"], DOC["gate"])
        for name, s in DOC["sets"].items():
            self.assertEqual(again["sets"][name], {"at_gate_n": s["at_gate_n"],
                                                   "unchecked": s["unchecked"]})

    def test_the_report_prints_the_gate(self):
        assert DOC is not None
        lines: List[str] = []
        self.assertEqual(curves.main(["--report", str(DOC_FILE)], out=lines.append), 0)
        text = "\n".join(lines)
        g = DOC["gate"][curves.GATED]
        verdict = {True: "PASS", False: "FAIL"}
        self.assertIn(f"- item 4: lower CI bound of G - F at N = 100: "
                      f"{g['item_4']['lower_bound']:+.4f} (must be > -0.05): "
                      f"{verdict[g['item_4']['passes']]}", text)
        self.assertIn(f"Set {curves.GATED} (gated)", text)


if __name__ == "__main__":
    unittest.main()
