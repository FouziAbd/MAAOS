"""Thesis phase T9, subtask S5: the test-domain results and gate G-G items 1 and 7.

ADR `docs/decisions/T9_GENERATION.md`, decision 10; gate G-G in
`docs/thesis/THESIS_IMPLEMENTATION.md`. The harness is `tests/t9_curves.py`; the committed results
are `docs/thesis/results/t9/generation_curves.json` and the replay candidate's stream-0 policies
under `docs/thesis/results/t9/policies/`, regenerated (opt-in Julia, no LLM) by

    python -B -m tests.t9_curves --regenerate WORKDIR --run test1 --out docs/thesis/results/t9

Default suite, offline, no Julia, from the committed files of each run in `TARGETS` (`test1`,
and `test1b` of Amendment 7 under `docs/thesis/results/t9/test1b/`); a run's classes SKIP while
its result file does not exist:

1. every row of the run's plan (`tests.t9_generation.PLANS`) is in the document with every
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
fake run built from the stand-ins; the replay-candidate rule; a fake `test1b` (no gated row, a
row with nothing usable, and a run with no usable sample at all, which writes a valid document
without starting Julia); a synthetic document through `document`, `recomputed`,
`write_results` and `report`.

`MAAOS_T9_RESULTS`, `MAAOS_T9_REPLIES` and `MAAOS_T9_RUN` point the `test1` checks at another
result directory, replies root and run (used to exercise them on a stand-in run; the plan is
`PLANS[RUN]`, `TEST_PLAN` for a run name with no plan).
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import pathlib
import tempfile
import unittest
import unittest.mock
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
                   script_of: Any = default_script,
                   plan: Sequence[harness.PlanRow] = harness.TEST_PLAN) -> None:
    def options_of(row: harness.PlanRow) -> Dict[str, Any]:
        return {"temperature": row.temperature, "num_ctx": row.num_ctx}

    harness.prepare(run, harness.SETUPS["wedge"], plan, options_of=options_of,
                    versions={"dspy": "x", "ollama": "y"}, root=root)
    harness.run_plan(run, harness.SETUPS["wedge"], plan,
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


def size_script(row: harness.PlanRow) -> Dict[int, Any]:
    """test1b: the 12b row writes nothing usable; the 26b row writes two inconsistent stand-ins
    first, then consistent ones."""
    if row.row == "gemma4:12b":
        return {s: ("revise", NOT_JSON, NOT_JSON) for s in row.samples}
    names = ["never_wedges", "inspect_at_handle", "true", "one_shake", "inspect_anywhere"]
    return {s: names[min(s - 1, 2) if s <= 3 else (s - 1) % 5] for s in row.samples}


class TestSizeRun(unittest.TestCase):
    """A fake `test1b` (Amendment 7): no gated row, one row with nothing usable, and a run with
    no usable sample at all; through `llm_sets`, the document, `evaluate` and the report."""

    def test_sets_document_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            build_fake_run(root, harness.SIZE_RUN, size_script, harness.SIZE_PLAN)
            sets = curves.llm_sets(harness.SIZE_RUN, root)
            self.assertEqual([s.name for s in sets], ["gemma4:12b", "gemma4:26b"])
            self.assertFalse(any(s.gated for s in sets))
            self.assertEqual([len(s.candidates) for s in sets], [0, 10])
            self.assertEqual(harness.manifest(harness.SIZE_RUN, root)["plan"],
                             harness.plan_canonical(harness.SIZE_PLAN))
            cands = [c for s in sets for c in s.candidates]
            grids, pools, records = synthetic_parts(cands)
            pools = [dict(p, consistent=c.id.endswith(("s03", "s04", "s05")))
                     for c, p in zip(cands, pools)]
            chosen = curves.replay_candidate(sets, {c.id: p["consistent"]
                                                    for c, p in zip(cands, pools)})
            self.assertEqual(chosen.id if chosen else None, "gemma4-26b-s03")
            assert chosen is not None
            replays = {k: {"seeds": [0, 199], "mean_return": 1.0}
                       for k in curves.replay_keys(chosen.id, grids).values() if k}
            doc = json.loads(curves.dumps(curves.document(
                sets, grids, pools, records, t8_learning.load(), "sha", replays)))
        self.assertFalse(any(g["gated"] for g in doc["gate"].values()))
        self.assertEqual(doc["sets"]["gemma4:12b"]["usable"], 0)
        self.assertTrue(all(row["fallbacks"] == 20
                            for row in doc["curves"]["gemma4:12b"]["curve"]))
        self.assertEqual(curves.recomputed(doc)["gate"], doc["gate"])
        text = "\n".join(curves.report(doc))
        self.assertIn("Set gemma4:12b (reported): usable 0 of 10, consistent 0 of 10", text)
        self.assertIn("- item 2: usable 10 of 10 (threshold 8): reported", text)
        self.assertNotIn("PASS", text)
        self.assertNotIn("FAIL", text)

    def test_a_run_with_no_usable_sample_writes_a_valid_document(self):
        def nothing(row: harness.PlanRow) -> Dict[int, Any]:
            return {s: ("revise", NOT_JSON, NOT_JSON) for s in row.samples}

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            build_fake_run(root, harness.SIZE_RUN, nothing, harness.SIZE_PLAN)
            sets = curves.llm_sets(harness.SIZE_RUN, root / "")
            self.assertEqual(sum(len(s.candidates) for s in sets), 0)
            logs: List[str] = []
            # No candidate: no stream is fitted and Julia is never started (a missing binary).
            with unittest.mock.patch.object(curves, "streams", lambda workers=1: ()):
                doc = curves.evaluate(sets, root / "work", "/nonexistent/julia", 1,
                                      log=logs.append)
            written = curves.write_results(doc, root / "work", root / "out")
            stored = json.loads((root / "out" / curves.RESULT_FILE).read_text("utf-8"))
            lines: List[str] = []
            self.assertEqual(curves.main(["--report", str(root / "out" / curves.RESULT_FILE)],
                                         out=lines.append), 0)
        self.assertEqual(written, [])
        self.assertIn("solve: nothing to solve (no accepted model)", logs)
        self.assertEqual(stored["models"], [])
        self.assertIsNone(stored["replay"]["candidate"])
        for name, c in stored["curves"].items():
            self.assertTrue(all(p["fallback"] and p["G"] == p["B"] for p in c["points"]), name)
            self.assertTrue(all(row["fallbacks"] == 20 for row in c["curve"]), name)
        self.assertEqual(curves.recomputed(stored)["curves"], stored["curves"])
        text = "\n".join(lines)
        self.assertIn("Replay candidate: none (no set has a consistent candidate", text)
        self.assertIn("Set gemma4:26b (reported): usable 0 of 10", text)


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
@dataclass(frozen=True)
class Target:
    """One committed run: its result directory, its replies and its plan."""
    run: str
    results: pathlib.Path
    replies: pathlib.Path
    plan: Tuple[harness.PlanRow, ...]

    @property
    def doc_file(self) -> pathlib.Path:
        return self.results / curves.RESULT_FILE

    def doc(self) -> Optional[Dict[str, Any]]:
        if self.doc_file not in _DOCS:
            _DOCS[self.doc_file] = (json.loads(self.doc_file.read_text(encoding="utf-8"))
                                    if self.doc_file.exists() else None)
        return _DOCS[self.doc_file]

    def sets(self) -> List[curves.CandidateSet]:
        """The run's candidate sets, replayed once per process."""
        key = (self.run, str(self.replies))
        if key not in _SETS:
            _SETS[key] = curves.llm_sets(self.run, self.replies)
        return list(_SETS[key])

    def by_id(self) -> Dict[str, curves.Candidate]:
        return {c.id: c for s in self.sets() for c in s.candidates}


_DOCS: Dict[pathlib.Path, Optional[Dict[str, Any]]] = {}
_SETS: Dict[Tuple[str, str], List[curves.CandidateSet]] = {}

#: The committed runs, each checked when its result file exists (`test1`: the gate run, which
#: the MAAOS_T9_* variables may point elsewhere; `test1b`: the size rows of Amendment 7).
TARGETS: Dict[str, Target] = {
    "test1": Target(RUN, RESULTS, REPLIES, harness.PLANS.get(RUN, harness.TEST_PLAN)),
    harness.SIZE_RUN: Target(harness.SIZE_RUN, curves.RESULTS / harness.SIZE_RUN,
                             harness.REPLIES, harness.SIZE_PLAN),
}


class _Committed:
    """The checks of one committed run (`target`), bound to a TestCase below."""
    target: Target

    @property
    def doc(self) -> Dict[str, Any]:
        doc = self.target.doc()
        assert doc is not None
        return doc


class _ThePlanIsInTheDocument(_Committed):
    def test_every_row_and_every_planned_sample(self):
        self.assertEqual(self.doc["format"], curves.FORMAT)
        for row in self.target.plan:
            with self.subTest(row=row.row):
                self.assertIn(row.row, self.doc["sets"], "a row of the plan is missing")
                s = self.doc["sets"][row.row]
                slug = harness.model_slug(row.row)
                self.assertEqual(s["samples"], [f"{slug}-s{n:02d}" for n in row.samples])
                self.assertEqual(s["k"], len(row.samples))
                self.assertEqual([r["sample"] for r in s["generation"]], s["samples"])
        self.assertEqual(list(self.doc["sets"]), [r.row for r in self.target.plan])


class _TheRepliesReplay(_Committed):
    """Gate item 1: the committed replies through the pipeline, no LLM."""

    def test_samples_verdicts_and_versions(self):
        reports = {r["candidate"]: r for r in self.doc["candidates"]}
        for s in self.target.sets():
            with self.subTest(set=s.name):
                stored = self.doc["sets"][s.name]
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


class _TheReplayCandidate(_Committed):
    def setUp(self):
        if self.doc["replay"]["candidate"] is None:
            self.skipTest(self.doc["replay"]["note"])
        self.cand = self.target.by_id()[self.doc["replay"]["candidate"]]

    def test_it_is_the_rule(self):
        consistent = {r["candidate"]: r["pool"]["consistent"] for r in self.doc["candidates"]}
        chosen = curves.replay_candidate(self.target.sets(), consistent)
        self.assertEqual(chosen.id if chosen else None, self.doc["replay"]["candidate"])

    def test_the_tables_at_n100_equal_the_reference_evaluator(self):
        """Gate item 1: the fitted candidate's tables, row by row (the T4 gate check)."""
        fit, tables = _fit_tables(self.cand, t8_learning.REPLAY_DATASET, curves.GATE_N)
        self.assertEqual(fit.unexplained, 0)
        checked = t4.TestTheCompiledTablesEqualTheReferenceEvaluator._check(
            self, fit.domain, self.cand.problem)   # type: ignore[arg-type]
        self.assertEqual(checked.dumps(), tables.dumps())


class _TheFitsRegenerate(_Committed):
    """Gate item 7: the unexplained counts and the model keys from the seeds."""

    def _points(self):
        if FULL:
            return list(self.doc["index"])
        return [e for e in self.doc["index"] if e["d"] == 0 and e["n"] == curves.GATE_N]

    def test_the_grid_points(self):
        cands = self.target.by_id()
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
        cands = self.target.by_id()
        all_streams = [full_stream(d) for d in curves.DATASETS]
        for u in self.doc["unchecked"]:
            c = cands[u["candidate"]]
            fit = curves.fit_point(c, u["d"], u["n"], all_streams[u["d"]])
            _, entry = curves.compiled(fit, c)
            self.assertEqual((fit.unexplained, entry["model"] or entry["status"]),
                             (u["unexplained"], u["model"]))
        everything = curves.pool(all_streams)
        for r in self.doc["candidates"]:
            self.assertEqual(curves.pool_check(cands[r["candidate"]], everything), r["pool"])


class _TheCommittedPolicies(_Committed):
    """Gate item 7: each committed policy against its regenerated tables, and its replay on
    seeds 0-199 through the real loop."""

    def test_check_and_replay(self):
        records = {m["key"]: m for m in self.doc["models"]}
        cands = self.target.by_id()
        points = [p for p in self.doc["replay"]["points"] if p["file"]]
        present = sorted(x.name for x in (self.target.results / curves.POLICY_DIR).glob("*.policy.json"))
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
                path = self.target.results / curves.POLICY_DIR / p["file"]
                self.assertEqual(sha256(path.read_bytes()), p["policy_sha256"])
                policy = AlphaVectorPolicy.from_json(json.loads(path.read_text("utf-8")))
                readback = Tables.from_json(json.loads(text))
                policy.check(readback)
                rows = t8_learning.evaluate_model(readback, policy,
                                                  curves.model_version(p["model"]),
                                                  t8_learning.REPLAY_SEEDS)
                self.assertEqual(t8_learning.replay_record(rows), p["replay"])


class _TheStatistics(_Committed):
    def test_recomputed_from_the_points(self):
        again = curves.recomputed(self.doc)
        self.assertEqual(again["curves"], self.doc["curves"])
        self.assertEqual(again["gate"], self.doc["gate"])
        for name, s in self.doc["sets"].items():
            self.assertEqual(again["sets"][name], {"at_gate_n": s["at_gate_n"],
                                                   "unchecked": s["unchecked"]})

    def test_the_report_prints_the_gate(self):
        lines: List[str] = []
        self.assertEqual(curves.main(["--report", str(self.target.doc_file)], out=lines.append), 0)
        text = "\n".join(lines)
        for name, g in self.doc["gate"].items():
            verdict = ({True: "PASS", False: "FAIL"}[g["item_4"]["passes"]] if g["gated"]
                       else "reported")
            self.assertIn(f"Set {name} ({'gated' if g['gated'] else 'reported'})", text)
            self.assertIn(f"- item 4: lower CI bound of G - F at N = 100: "
                          f"{g['item_4']['lower_bound']:+.4f} (must be > -0.05): {verdict}",
                          text)
        # The gated set is the plan's gated row, and only a plan with that row has one.
        self.assertEqual([n for n, g in self.doc["gate"].items() if g["gated"]],
                         [r.row for r in self.target.plan if r.row == curves.GATED])


# One TestCase per check and committed run: `test1` keeps the class names it had, `test1b`'s
# carry its run name. A class skips while its run's result file does not exist.
for _key, _target in TARGETS.items():
    for _mixin in (_ThePlanIsInTheDocument, _TheRepliesReplay, _TheReplayCandidate, _TheFitsRegenerate, _TheCommittedPolicies, _TheStatistics,):
        _name = "Test" + _mixin.__name__[1:] + ("" if _key == "test1" else "_" + _key)
        globals()[_name] = unittest.skipIf(
            _target.doc() is None,
            f"{_target.doc_file} is not committed yet")(
                type(_name, (_mixin, unittest.TestCase), {"target": _target}))
del _key, _target, _mixin, _name


if __name__ == "__main__":
    unittest.main()
