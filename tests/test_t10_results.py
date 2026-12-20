"""Thesis phase T10, subtask S5: the committed results of the test run `t10test1` and gate G2
item 8 (ADR `docs/decisions/T10_REPAIR.md`, decisions 9 and 10).

The harness is `tests/t10_curves.py`; the committed results are, under
`docs/thesis/results/t10/`, `repair_curves.json`, `alarm_windows.json`, `alarm_t9.json` and
`policies/` (the stream-0 policies of the replay model), regenerated (opt-in Julia, no LLM) by

    python -B -m tests.t10_curves --regenerate WORKDIR --run t10test1 --out docs/thesis/results/t10

The literals that describe the STATE of the committed files (which rows are complete, the
missing samples, the gated verdicts and numbers) sit in ONE block below the imports, "THE STATE
OF THE COMMITTED FILES"; everything else is computed from the files and holds for any state.

Default suite, offline, no Julia, no LLM; nothing skips: a missing committed result file FAILS
the suite (gate item 8 is that these tests run; `TestTheFiles.test_the_committed_files_exist`
names the missing one). `MAAOS_T10_RESULTS` points every check at a copy of the results
directory (used for the mutation checks). What each test compares, and with what:

1. `TestTheFiles`: the sha256 of every file the provenance names, recomputed; the window and
   run means of `alarm_windows.json` against `repair_curves.json`'s mean returns (the harness's
   checks); TAU and C of `alarm_t9.json` against T9's file (`load_alarm`).
2. `TestTheManifests`: each run's manifest as `--prepare` writes it now (`check_prepared`, the
   replay's ignores); `t10dev2` replayed byte for byte.
3. `TestTheRepairReplay` (gate item 1, first half): a fixed sample of the test run's stored
   repair answers replayed through the real repair loop (no LLM): rounds, verdicts, numbers,
   final document, pool verdict and structure check equal repair.json's entry exactly.
4. `TestTheCandidates`: every candidate recomputed from its source (start models from the
   replayed generation replies, arm models from repair.json's final documents, the control from
   the harness): the set members, the distinct documents in first-seen order, each candidate's
   `document_sha256`, `version`, `evidence_key`, `true_structure` and `one_shake` (fit on the
   evidence episodes, key compared with the true and the one-shake structures), and the
   summary's per-sample structure check; every index point of a repaired candidate explains
   every transition (unexplained 0).
5. `TestTheGate`: (a) the harness's `document()` on the file's own parts (index, models,
   candidates, windows, TAU and C, repair.json, T8's F and B) equals the document as data (the
   windows file byte for byte); a statistics re-derivation only, it reads the solved numbers
   back; (b) recomputed here without the harness: U and R per arm, F - U, R - F and R - U at
   N = 100, the flagged shares per W, the ringing numbers, and for the gated start items 2-7's
   counts and every item's `passes` from the gate thresholds written as literals; (c) the
   gated verdicts and numbers as literals (the state block).
6. `TestTheFits`: a fixed sample of points refitted from the seeds: at EVERY point the
   unexplained count and the model key equal the index; at a model's FIRST point (the model
   record's `first`) also the tables sha256 equals the stored `tables_sha256` (the tables text
   carries the fit version, which names the candidate and the point, so a later point of the
   same model has other bytes). The sample covers the replay candidate and the first gated
   start model (stream 0 at every N, N = 100 on streams 1-3), a point whose model is first seen
   at another candidate (s01-prose, d = 0, N = 100), the control model (stream 0, every N) and
   the first repaired control candidate when the file has one (d = 0, N = 100).
7. `TestPatchedTablesEqualTheReferenceEvaluator` (gate item 1, second half): three patched
   models' tables equal the reference evaluator row for row.
8. `TestThePolicies`: the 7 committed policies: tables and policy sha256, `value_b0`,
   `alpha_vectors` and `solver` from the policy file itself, the audit recomputed in pure
   Python, the replay on seeds 0-199 through the real loop equal to the stored record, and for
   N = 100 the replayed returns equal to the first 200 seeds behind the stored windows and runs.
9. `TestTheSummary`: the paired sign test (exact Fraction) and the row totals of repair.json
   from its per-sample entries; the incomplete state (the state block).
10. `TestNoPersonalDetail`: no local path, no mail address, no account name in any file.

Opt-in `MAAOS_T10_FULL=1`: the replay of `t10test1` in a temporary copy equals the committed
`repair.json` byte for byte (about 14 minutes), and every point of the index refits (the same
comparison as 6; about 95 minutes single-process).
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import statistics
import tempfile
import time
import types
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pomdp import AlphaVectorPolicy, Tables, compile_tables
from pomdp.fit import fit_parameters
from pomdp.generation import accept, model_slug
from shared.versioning import ModelVersion
from tests import t8_data, t8_learning
from tests import t9_curves as t9c
from tests import t10_curves as tc
from tests import t10_repair as h

# ═══ THE STATE OF THE COMMITTED FILES ══════════════════════════════════════════════════════════
# The only literals that change when the run's rows are completed and the results regenerated
# (ADR T10, Amendment 5: the control rows). Everything outside this block is computed from the
# files.
#
# repair.json
EXPECTED_SUMMARY_COMPLETE = False
EXPECTED_MISSING = 13
#: The rows that are not complete, each with the state of every sample in plan order.
EXPECTED_INCOMPLETE_ROWS: Dict[str, Tuple[str, ...]] = {
    # samples 1-7 done, 8 stored but incomplete (the usage limit came within it), 9-20 never
    # stored
    "kimi-k3:cloud/public_log": ("done",) * 7 + ("incomplete",) + ("missing",) * 12,
}
# repair_curves.json: the gate (G2 items 2-7) of every start
EXPECTED_GATE_PASSES: Dict[str, Dict[str, bool]] = {
    "gemma4:31b-cloud": {"item_2": True, "item_3": True, "item_4": True, "item_5": False,
                         "item_6": False, "item_7": True, "overall": False},
    "kimi-k3:cloud": {"item_2": True, "item_3": True, "item_4": False, "item_5": True,
                      "item_6": True, "item_7": False, "overall": False},
    # item 2 has no start row to read (the control is the fixed model)
    "control": {"item_2": False, "item_3": True, "item_4": True, "item_5": True,
                "item_6": True, "item_7": True, "overall": False},
}
EXPECTED_ITEM_7_INCOMPLETE_ROWS: Dict[str, List[str]] = {
    "gemma4:31b-cloud": [],
    "kimi-k3:cloud": ["kimi-k3:cloud/public_log"],
    "control": [],
}
#: The control's paired comparison (reported): typed repaired, public log repaired, p.
CONTROL_NUMBERS: Dict[str, Any] = {"repaired_typed": 20, "repaired_prose": 20,
                                   "repaired_public_log": 0, "p": "1/1048576"}
#: The gated start's numbers.
GATED_NUMBERS: Dict[str, Any] = {
    "usable": 18, "rejected": 18,                                  # item 2
    "repaired_typed": 14, "repaired_public_log": 0,                # items 3 and 4
    "difference": 14, "p": "1/16384",                              # item 4
    "lower_bound_r_minus_f": -0.15607668815935147,                 # item 5
    "lower_bound_r_minus_u": 0.4211879789245893,
    "detection": 0.8877777777777778, "false_alarms": 0.12107142857142857,   # item 6, W = 50
    "item_7_models": 1820, "item_7_points": 4060, "item_7_faults": 0,       # item 7
}
#: sha256 of the JSON of the sorted (row, sample, round, the round's whole stored content) of
#: every stored round of repair.json (`stored_rounds`; DEBT-T10-ROUND-VERDICTS, ADR T10
#: Amendment 7): 662 rounds.
EXPECTED_ROUNDS_SHA = "97ce07088519caaa93011aa2e0d43634f7c67e02c5b6cab24b2271fceb5ae569"
#: sha256 of the committed repair.json file itself (every byte: the content outside the rounds,
#: the order of the stored lists; the full replay, `TestTheFullReplay`, gives these bytes).
EXPECTED_REPAIR_SHA = "7581e03a4ada38f1dc636c72a8132afb194088ef50382643d017703b46010e77"
# ═══ end of the state block ════════════════════════════════════════════════════════════════════

FULL = os.environ.get("MAAOS_T10_FULL") == "1"
RUN = "t10test1"
RESULTS = pathlib.Path(os.environ.get("MAAOS_T10_RESULTS") or tc.RESULTS)
REPLIES = RESULTS / "replies"
CURVES = RESULTS / tc.RESULT_FILE
WINDOWS = RESULTS / tc.WINDOWS_FILE
ALARM = RESULTS / tc.ALARM_T9_FILE
GATED = "gemma4:31b-cloud"
LABEL = "coopgrid-wedge-po-t10"

#: Gate G2's thresholds (THESIS_IMPLEMENTATION.md, gate G2; ADR T10 decision 9), written here
#: rather than read from the harness.
THRESHOLDS: Dict[str, Any] = {
    "usable": 16, "rejected_share": 0.8, "f_minus_u": 0.30, "repaired_typed": 10,
    "difference": 5, "p": Fraction(1, 20), "r_minus_f": -0.05, "r_minus_u": 0.30,
    "window": 50, "detection": 0.80, "false_alarms": 0.10}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def document_sha(document: Any) -> str:
    return sha256(json.dumps(document, sort_keys=True).encode("utf-8"))


def repo_file(name: str) -> pathlib.Path:
    """A provenance file: under the results directory in use, else under the repository."""
    prefix = "docs/thesis/results/t10/"
    return RESULTS / name[len(prefix):] if name.startswith(prefix) else tc.REPO / name


@functools.lru_cache(maxsize=None)
def full_stream(d: int) -> Tuple[t8_data.Episode, ...]:
    return tuple(t8_data.stream(d, t8_data.EPISODES))


def _sample_number(label: str) -> int:
    m = re.search(r"-s(\d\d)(?:-[a-z_]+)?$", label)
    if m is None:
        raise AssertionError(f"{label}: no sample number")
    return int(m.group(1))


class RunFiles:
    """The committed files of one test run: its replies (`replies/<run>/`) and its results
    directory `out` (`repair_curves.json`, `alarm_windows.json`, `policies/`); every reader is
    cached. The checks below take one, so a second run is a second `RunFiles` and a state
    block (`tests/test_t10_results2.py`)."""

    def __init__(self, run: str, out: pathlib.Path, replies: pathlib.Path,
                 alarm: pathlib.Path) -> None:
        self.run, self.out, self.replies, self.alarm = run, out, replies, alarm
        self.curves = out / tc.RESULT_FILE
        self.windows_file = out / tc.WINDOWS_FILE
        self.policies = out / tc.POLICY_DIR
        self._cache: Dict[Any, Any] = {}

    def _get(self, key: Any, make: Any) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def doc(self) -> Dict[str, Any]:
        return self._get("doc", lambda: json.loads(self.curves.read_text(encoding="utf-8")))

    def windows(self) -> Dict[str, Any]:
        return self._get("windows",
                         lambda: json.loads(self.windows_file.read_text(encoding="utf-8")))

    def summary(self) -> Dict[str, Any]:
        return self._get("summary", lambda: json.loads(
            h.summary_path(self.run, self.replies).read_text(encoding="utf-8")))

    def models(self) -> Dict[str, Dict[str, Any]]:
        return {m["key"]: m for m in self.doc()["models"]}

    def index(self) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
        return {(e["candidate"], e["d"], e["n"]): e for e in self.doc()["index"]}

    def plan(self) -> h.RunPlan:
        return h.plan_of(self.run)

    def setup(self) -> h.RepairSetup:
        return h.SETUPS[self.plan().setup]

    def start_models(self, start: str) -> Dict[int, Optional[h.StartModel]]:
        return self._get(("start", start), lambda: h.start_models(
            self.run, self.plan(), self.setup(), start, self.replies))

    def member_document(self, set_name: str, label: str) -> Dict[str, Any]:
        """The written document of a set member: the control model; a start model from the
        replayed generation replies; a repaired model from repair.json's final document."""
        if set_name == "control:start":
            return h.control_document()
        n = _sample_number(label)
        if set_name.startswith("start:"):
            start = self.start_models(set_name[len("start:"):])[n]
            if start is None:
                raise AssertionError(f"{label}: no usable start model")
            return start.document
        entry = next(s for s in self.summary()["rows"][set_name]["samples"]
                     if s["sample"] == n)
        return entry["document"]

    def candidate(self, cid: str) -> t9c.Candidate:
        """Candidate `cid` from its first sample's written document; its document hash and
        version must be the recorded ones."""
        def make() -> t9c.Candidate:
            info = next(c for c in self.doc()["candidates"] if c["candidate"] == cid)
            document = self.member_document(info["first_set"], info["first_sample"])
            if document_sha(document) != info["document_sha256"]:
                raise AssertionError(f"{cid}: the document is not the recorded one")
            domain, problem = accept(document, tc.candidate_stamp(cid))
            if str(domain.model_version) != info["version"]:
                raise AssertionError(f"{cid}: version {domain.model_version} is not "
                                     f"{info['version']}")
            return t9c.Candidate(cid, info["first_set"], domain, problem)
        return self._get(("candidate", cid), make)

    def keys_at(self, set_name: str, n: int = tc.GATE_N) -> List[str]:
        ix = self.index()
        return [ix[(m["candidate"], d, n)]["model"]
                for m in self.doc()["sets"][set_name]["members"] for d in tc.DATASETS]

    def solved(self, key: str) -> bool:
        return "evaluation" in self.models().get(key, {})

    def rebuilt(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """The harness's `document()` on the committed parts (no fit, no solve)."""
        d = self.doc()
        info = []
        cands = []
        for c in d["candidates"]:
            domain: Any = types.SimpleNamespace(model_version=c["version"])
            problem: Any = None                        # `document()` reads only the version
            cands.append(t9c.Candidate(c["candidate"], c["first_set"], domain, problem))
            info.append({k: v for k, v in c.items() if k != "version"})
        sets = tc.Sets(tuple(cands), tuple(
            tc.SetSpec(name, s["start"], s["arm"], tuple(tc.Member(m["sample"], m["candidate"])
                                                         for m in s["members"]))
            for name, s in d["sets"].items()), tuple(info))
        records = self.models()
        grids: List[Dict[str, Any]] = []
        for e in d["index"]:
            if not grids or (grids[-1]["candidate"], grids[-1]["d"]) != (e["candidate"], e["d"]):
                grids.append({"candidate": e["candidate"], "d": e["d"], "rows": []})
            rec = records[e["model"]]
            grids[-1]["rows"].append({"n": e["n"], "unexplained": e["unexplained"],
                                      "model": e["model"], "states": rec["states"],
                                      "status": rec["status"]})
        model_info = {k: {f: r[f] for f in ("key", "states", "status", "first", "points")}
                      for k, r in records.items()}
        solved = {k: {f: r[f] for f in tc.MODEL_FIELDS if f in r} for k, r in records.items()}
        for k, entry in self.windows()["models"].items():
            solved[k].update(windows=entry["windows"], runs=entry["runs"])
        for p in d["replay"]["points"]:
            if p["file"]:
                solved[p["model"]]["replay"] = p["replay"]
        F, B = t9c.t8_points(t8_learning.load())
        taus, c, _ = tc.load_alarm(self.alarm)
        plan = self.plan()
        return tc.document(sets, grids, model_info, solved, F, B, tau=taus,
                           provenance=d["settings"]["provenance"], summary=self.summary(),
                           ring_c=c, plan_samples=tc.plan_samples_of(plan),
                           every_arm=tc.declares_every_arm(plan))


#: The run of this module.
T1 = RunFiles(RUN, RESULTS, REPLIES, ALARM)


def doc() -> Dict[str, Any]:
    return T1.doc()


def summary() -> Dict[str, Any]:
    return T1.summary()


def evidence_key(domain: Any, problem: Any) -> Optional[str]:
    """The numeric key of the model fitted on the evidence episodes (stream 0, first 100);
    None when the compiler refuses it."""
    fit = fit_parameters(domain, problem, full_stream(0)[:100],
                         version=ModelVersion(1, "t10-results-key"))
    try:
        return t9c.model_key(compile_tables(fit.domain, problem))
    except Exception:  # a refused model has no key (as the summary reports it)
        return None


# ── 1. the files and their chain ────────────────────────────────────────────────────────────
def check_provenance(case: unittest.TestCase, r: RunFiles, files: Dict[str, str]) -> None:
    prov = r.doc()["settings"]["provenance"]
    case.assertEqual(prov["run"], r.run)
    case.assertEqual({k: v["file"] for k, v in prov.items() if k != "run"}, files)
    for name, entry in prov.items():
        if name == "run":
            continue
        with case.subTest(file=entry["file"]):
            case.assertEqual(sha256(repo_file(entry["file"]).read_bytes()), entry["sha256"])


def check_alarm_file(case: unittest.TestCase, r: RunFiles) -> None:
    taus, c, sha = tc.load_alarm(r.alarm)
    tc.check_alarm_source(r.alarm)
    case.assertEqual(r.doc()["alarm"]["tau"], {str(w): v for w, v in taus.items()})
    case.assertEqual(r.doc()["alarm"]["ring"]["C"], c)
    case.assertEqual(sha, r.doc()["settings"]["provenance"]["alarm_t9"]["sha256"])


def check_alarm_windows(case: unittest.TestCase, r: RunFiles) -> None:
    w = r.windows()
    case.assertEqual((w["format"], w["n"], w["window_sizes"]),
                     (tc.WINDOWS_FORMAT, 100, list(tc.WINDOW_SIZES)))
    at_100 = {e["model"] for e in r.doc()["index"] if e["n"] == tc.GATE_N}
    case.assertEqual(set(w["models"]), at_100)
    records = r.models()
    for key, entry in w["models"].items():
        mean = records[key]["evaluation"]["mean_return"]
        case.assertEqual(entry["value_b0"], records[key]["value_b0"])
        tc.check_window_means(key, entry["windows"], mean)        # raises on a mismatch
        tc.check_run_means(key, entry["runs"], mean)
        case.assertEqual([len(entry["windows"][str(x)]) for x in tc.WINDOW_SIZES],
                         [200, 100, 40])
        case.assertEqual((len(entry["runs"]), {len(x) for x in entry["runs"]}), (10, {20}))


def check_policy_files(case: unittest.TestCase, r: RunFiles) -> None:
    present = sorted(x.name for x in r.policies.iterdir())
    points = r.doc()["replay"]["points"]
    case.assertEqual(present, sorted(x["file"] for x in points if x["file"]))
    case.assertEqual(len(present), 7)


class TestTheFiles(unittest.TestCase):
    def test_the_committed_files_exist(self):
        for path in (CURVES, WINDOWS, ALARM, h.summary_path(RUN, REPLIES),
                     RESULTS / tc.POLICY_DIR):
            self.assertTrue(path.exists(), f"{path} is not committed: gate item 8 needs it")

    def test_the_provenance_names_the_current_files(self):
        check_provenance(self, T1, {
            "repair": "docs/thesis/results/t10/replies/t10test1/repair.json",
            "alarm_t9": "docs/thesis/results/t10/alarm_t9.json",
            "t9_reference": "docs/thesis/results/t9/generation_curves.json",
            "t8_reference": "docs/thesis/results/t8/learning_curves.json"})

    def test_the_alarm_file_loads_and_is_the_documents(self):
        check_alarm_file(self, T1)

    def test_the_alarm_windows_belong_to_the_document(self):
        check_alarm_windows(self, T1)

    def test_the_policies_are_the_replay_points(self):
        check_policy_files(self, T1)


# ── 2. the manifests ────────────────────────────────────────────────────────────────────────
def check_manifest(case: unittest.TestCase, run: str) -> None:
    """Every key but `hashes.sources` (the replay's ignores: a source may change after a run,
    as t10dev1's `pomdp/repair.py` did with Amendment 1) equals what `--prepare` writes;
    `check_prepared` raises otherwise."""
    plan = h.plan_of(run)
    ignored = h.check_prepared(run, plan, h.SETUPS[plan.setup], root=REPLIES,
                               ignore=h.REPLAY_IGNORES)
    case.assertTrue(all(k.startswith("hashes.sources.") for k in ignored), ignored)


class TestTheManifests(unittest.TestCase):
    def test_every_run_is_what_prepare_writes(self):
        for run in ("t10dev1", "t10dev2", RUN):
            with self.subTest(run=run):
                check_manifest(self, run)

    def test_t10dev2_replays_byte_for_byte(self):
        plan = h.plan_of("t10dev2")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shutil.copytree(REPLIES / "t10dev2", root / "t10dev2")
            document = h.summary("t10dev2", plan, h.SETUPS[plan.setup], root=root)
        self.assertEqual(h.dumps(document).encode("utf-8"),
                         h.summary_path("t10dev2", REPLIES).read_bytes())


# ── 3. gate item 1, first half: the stored repair answers through the real loop ─────────────
#: (row, sample) replayed; the first control repair of the typed arm is added when the file has
#: it final.
REPLAYED: Tuple[Tuple[str, int], ...] = (
    (f"{GATED}/typed", 1), (f"{GATED}/typed", 4), (f"{GATED}/prose", 5),
    (f"{GATED}/public_log", 1), ("kimi-k3:cloud/typed", 1))


def replayed_samples() -> List[Tuple[str, int]]:
    out = list(REPLAYED)
    control = summary()["rows"].get("control/typed", {"samples": []})["samples"]
    done = [s["sample"] for s in control if s["state"] == "done"]
    if done:
        out.append(("control/typed", done[0]))
    return out


def check_repair_replay(case: unittest.TestCase, r: RunFiles,
                        samples: Sequence[Tuple[str, int]]) -> None:
    """Each (row, sample) through the real repair loop from the stored calls: its summary entry
    rebuilt equals repair.json's exactly, and every stored call is consumed."""
    plan = r.plan()
    s = r.setup()
    data = s.data()
    true_key = h._true_key(s)
    rows = {x.name: x for x in plan.rows if isinstance(x, h.RepairRow)}
    for name, n in samples:
        with case.subTest(row=name, sample=n):
            row = rows[name]
            stored = next(x for x in r.summary()["rows"][name]["samples"] if x["sample"] == n)
            case.assertEqual(stored["state"], "done")
            start = r.start_models(row.start)[n]
            if start is None:
                raise AssertionError(f"{name} s{n:02d}: no start model")
            writer = h.CachingWriter(r.run, row, n, root=r.replies)
            result = h.repair_sample(r.run, row, n, start, s, writer, plan.prompt)
            case.assertEqual(writer.used, set(range(len(writer.data["calls"]))))
            key = h._tables_key(result.domain, result.problem, data.evidence)
            pool = h._verdict(result.domain, result.problem, data.pool)
            again: Dict[str, Any] = {
                "sample": n, "start": start.version, "state": "done",
                "complete": writer.data["complete"],
                "rounds": [h._round(x) for x in result.rounds], "stop": result.stop,
                "document": result.document, "version": str(result.domain.model_version),
                "pool": pool, "repaired": pool["repaired"],
                "true_structure": key is not None and key == true_key,
                "calls": len(writer.data["calls"])}
            errors = [{"call": i, "error": c["harness_error"]}
                      for i, c in enumerate(writer.data["calls"]) if c.get("harness_error")]
            if errors:
                again["harness_errors"] = errors
            case.assertEqual(json.loads(json.dumps(again)), stored)


class TestTheRepairReplay(unittest.TestCase):
    def test_a_fixed_sample(self):
        samples = replayed_samples()
        self.assertGreaterEqual(len(samples), 5)
        check_repair_replay(self, T1, samples)


# ── 4. the candidates ───────────────────────────────────────────────────────────────────────
def expected_members(r: Optional[RunFiles] = None) -> Dict[str, List[str]]:
    """Every set's member labels from their sources: the usable start samples, the repaired
    samples of each arm row, the control model."""
    r = T1 if r is None else r
    out: Dict[str, List[str]] = {}
    for name, spec in r.doc()["sets"].items():
        start, arm = spec["start"], spec["arm"]
        slug = model_slug(start)
        if name == "control:start":
            out[name] = ["control"]
        elif arm is None:
            out[name] = [f"{slug}-s{s['sample']:02d}"
                         for s in r.summary()["rows"][start]["samples"]
                         if s["verdict"] == "usable"]
        else:
            out[name] = [f"{slug}-s{s['sample']:02d}-{arm}"
                         for s in r.summary()["rows"][f"{start}/{arm}"]["samples"]
                         if s["repaired"]]
    return out


def check_members_and_documents(case: unittest.TestCase, r: RunFiles,
                                starts: Sequence[str]) -> None:
    members = expected_members(r)
    stored_sets = r.doc()["sets"]
    case.assertEqual(list(stored_sets), [
        name for start in starts
        for name in ([f"start:{start}" if start != "control" else "control:start"]
                     + [f"{start}/{arm}" for arm in ("typed", "prose", "public_log")])])
    first_of: Dict[str, str] = {}
    order: List[Tuple[str, str, str]] = []            # (candidate, set, sha)
    for name, labels in members.items():
        with case.subTest(set=name):
            case.assertEqual([m["sample"] for m in stored_sets[name]["members"]], labels)
            # The start models the replayed replies give are exactly the usable samples.
            if name.startswith("start:"):
                usable = [n for n, m in r.start_models(name[len("start:"):]).items()
                          if m is not None]
                case.assertEqual(sorted(usable), [_sample_number(x) for x in labels])
            for m, label in zip(stored_sets[name]["members"], labels):
                sha = document_sha(r.member_document(name, label))
                if sha not in first_of:
                    first_of[sha] = label
                    order.append((label, name, sha))
                case.assertEqual(m["candidate"], first_of[sha], label)
    stored = r.doc()["candidates"]
    case.assertEqual([(c["candidate"], c["first_set"], c["document_sha256"])
                      for c in stored], order)
    case.assertTrue(all(c["first_sample"] == c["candidate"] for c in stored))


def check_every_candidate(case: unittest.TestCase, r: RunFiles) -> None:
    s = r.setup()
    true_key = evidence_key(s.true_domain(), s.problem)
    shake = accept(h.one_shake_document(), tc.candidate_stamp("reference-one_shake"))
    shake_key = evidence_key(*shake)
    info = {c["candidate"]: c for c in r.doc()["candidates"]}
    case.assertGreater(len(info), 0)
    for cid, c in info.items():
        with case.subTest(candidate=cid):
            document = r.member_document(c["first_set"], c["first_sample"])
            case.assertEqual(document_sha(document), c["document_sha256"])
            domain, problem = accept(document, tc.candidate_stamp(cid))
            case.assertEqual(str(domain.model_version), f"{LABEL}-{cid}.r0")
            case.assertEqual(c["version"], f"{LABEL}-{cid}.r0")
            key = evidence_key(domain, problem)
            case.assertEqual(c["evidence_key"], key)
            case.assertEqual(c["true_structure"], key is not None and key == true_key)
            case.assertEqual(c["one_shake"], key is not None and key == shake_key)
    # The summary's own structure check of every member's sample agrees.
    for name, spec in r.doc()["sets"].items():
        if name == "control:start":
            continue
        row = (r.summary()["rows"][spec["start"]] if spec["arm"] is None
               else r.summary()["rows"][f"{spec['start']}/{spec['arm']}"])
        by_n = {x["sample"]: x for x in row["samples"]}
        for m in spec["members"]:
            with case.subTest(member=m["sample"]):
                case.assertEqual(by_n[_sample_number(m["sample"])]["true_structure"],
                                 info[m["candidate"]]["true_structure"])


def check_repaired_explain(case: unittest.TestCase, r: RunFiles) -> None:
    repaired = {m["candidate"] for x in r.doc()["sets"].values() if x["arm"] is not None
                for m in x["members"]}
    points = [e for e in r.doc()["index"] if e["candidate"] in repaired]
    case.assertEqual(len(points), len(repaired) * len(tc.DATASETS) * len(tc.NS))
    bad = [(e["candidate"], e["d"], e["n"]) for e in points if e["unexplained"] != 0]
    case.assertEqual(bad, [])


class TestTheCandidates(unittest.TestCase):
    def test_the_members_and_the_distinct_documents(self):
        check_members_and_documents(self, T1, ("gemma4:31b-cloud", "kimi-k3:cloud", "control"))

    def test_every_candidate_recomputed(self):
        check_every_candidate(self, T1)

    def test_a_repaired_candidate_explains_every_transition_at_every_point(self):
        check_repaired_explain(self, T1)


# ── 5. the gate ─────────────────────────────────────────────────────────────────────────────
def check_rebuilt(case: unittest.TestCase, r: RunFiles) -> None:
    """The windows file byte for byte; the result document as data (every value and every list
    order equal). Its bytes differ only in the key order of the paired block that
    `repair_block` quotes from the summary: the regeneration quoted the replayed summary
    (insertion order), this test reads repair.json (stored with sorted keys)."""
    again, windows_doc = r.rebuilt()
    case.assertEqual(tc.dumps(windows_doc), r.windows_file.read_text(encoding="utf-8"))
    case.assertEqual(again, r.doc())
    stored = r.doc()
    for start in stored["repair"]:
        again["repair"][start]["typed_minus_public_log"] = \
            stored["repair"][start]["typed_minus_public_log"]
    case.assertEqual(tc.dumps(again), r.curves.read_text(encoding="utf-8"))


def set_values(r: RunFiles, set_name: str, n: int = tc.GATE_N) -> List[float]:
    """The per-stream mean over the set's members (a member per sample) at N."""
    records = r.models()
    ix = r.index()
    members = r.doc()["sets"][set_name]["members"]
    return [statistics.fmean(records[ix[(m["candidate"], d, n)]["model"]]["evaluation"]
                             ["mean_return"] for m in members) for d in tc.DATASETS]


def lower_bounds(r: RunFiles, gated: str) -> Dict[str, float]:
    F, _ = t9c.t8_points(t8_learning.load())
    f = [F[(d, tc.GATE_N)] for d in tc.DATASETS]
    u = set_values(r, f"start:{gated}")
    x = set_values(r, f"{gated}/typed")
    return {name: t8_learning.interval(v)["ci"][0] for name, v in (
        ("f_u", [a - b for a, b in zip(f, u)]), ("r_f", [a - b for a, b in zip(x, f)]),
        ("r_u", [a - b for a, b in zip(x, u)]))}


def flagged_share(r: RunFiles, keys: Sequence[str], w: int) -> Tuple[int, int, Optional[float]]:
    """(windows, flagged, share) of the points' W-windows, TAU from the alarm file."""
    taus = {int(x): v for x, v in json.loads(r.alarm.read_text("utf-8"))["tau"].items()}
    wm = r.windows()["models"]
    gaps = [wm[k]["value_b0"] - m for k in keys for m in wm[k]["windows"][str(w)]]
    flagged = sum(1 for g in gaps if g > taus[w])
    return len(gaps), flagged, (flagged / len(gaps) if gaps else None)


def check_bounds(case: unittest.TestCase, r: RunFiles, gated: str) -> None:
    lower = lower_bounds(r, gated)
    gate = r.doc()["gate"][gated]
    case.assertEqual(gate["item_2"]["lower_bound_f_minus_u"], lower["f_u"])
    case.assertEqual(gate["item_5"]["lower_bound_r_minus_f"], lower["r_f"])
    case.assertEqual(gate["item_5"]["lower_bound_r_minus_u"], lower["r_u"])
    row = next(x for x in r.doc()["curves"][gated]["curve"] if x["n"] == tc.GATE_N)
    case.assertEqual(row["U"]["mean"], statistics.fmean(set_values(r, f"start:{gated}")))
    for arm in tc.ARMS:
        if r.doc()["sets"][f"{gated}/{arm}"]["members"]:
            case.assertEqual(row["arms"][arm]["R"]["mean"],
                             statistics.fmean(set_values(r, f"{gated}/{arm}")), arm)


def check_flagged_shares(case: unittest.TestCase, r: RunFiles) -> None:
    for name, by_w in r.doc()["alarm"]["sets"].items():
        keys = r.keys_at(name)
        for size in tc.WINDOW_SIZES:
            n, flagged, share = flagged_share(r, keys, size)
            with case.subTest(set=name, w=size):
                case.assertEqual((by_w[str(size)]["windows"], by_w[str(size)]["flagged"],
                                  by_w[str(size)]["share"]), (n, flagged, share))


def check_ringing(case: unittest.TestCase, r: RunFiles) -> None:
    c = json.loads(r.alarm.read_text("utf-8"))["ring"]["C"]
    w = r.windows()["models"]
    steps = range(10, 201, 10)
    for name, stored in r.doc()["alarm"]["ring"]["sets"].items():
        times: List[int] = []
        runs = 0
        for k in r.keys_at(name):
            for prefix in w[k]["runs"]:
                runs += 1
                s = [math.sqrt(t) * (w[k]["value_b0"] - m) for t, m in zip(steps, prefix)]
                first = next((t for t, x in zip(steps, s) if x > c), None)
                if first is not None:
                    times.append(first)
        times.sort()
        with case.subTest(set=name):
            case.assertEqual((stored["runs"], stored["ring"]), (runs, len(times)))
            case.assertEqual(stored["share"], len(times) / runs if runs else None)
            case.assertEqual(stored["median"], statistics.median(times) if times else None)
            p90 = times[(90 * len(times) + 99) // 100 - 1] if times else None
            case.assertEqual(stored["p90"], p90)


def check_gated_items(case: unittest.TestCase, r: RunFiles, gated: str) -> None:
    """Items 2-7 of the gated start: the counts from repair.json and the document's own parts,
    every `passes` from the thresholds above. Item 6's every-arm share (Amendment 6, point 5)
    is recomputed when the file carries it (`check_every_arm`)."""
    S = r.summary()
    rows = S["rows"]
    g = r.doc()["gate"][gated]
    sets = r.doc()["sets"]
    T = THRESHOLDS

    def complete(*names: str) -> List[str]:
        return [n for n in names if not rows[n]["complete"]]
    typed, arms = f"{gated}/typed", [f"{gated}/{a}" for a in ("typed", "prose", "public_log")]
    lower = lower_bounds(r, gated)
    u_keys, r_keys = r.keys_at(f"start:{gated}"), r.keys_at(typed)
    unsolved_u = sum(1 for k in u_keys if not r.solved(k))
    unsolved_r = sum(1 for k in r_keys if not r.solved(k))
    # item 2
    usable = [s for s in rows[gated]["samples"] if s["verdict"] == "usable"]
    rejected = sum(1 for s in usable if s["pool"]["unexplained"] > 0)
    flagged_clean = sum(1 for s in usable if s["pool"]["unexplained"] == 0
                        and s["pool"]["flagged"])
    share = rejected / len(usable) if usable else None
    item_2 = (not unsolved_u and not complete(gated) and len(usable) >= T["usable"]
              and share is not None and share >= T["rejected_share"]
              and lower["f_u"] > T["f_minus_u"])
    case.assertEqual((g["item_2"]["usable"], g["item_2"]["rejected"],
                      g["item_2"]["rejected_share"], g["item_2"]["not_rejected_but_flagged"],
                      g["item_2"]["unsolved_points"]),
                     (len(usable), rejected, share, flagged_clean, unsolved_u))
    # item 3
    repaired = sum(1 for s in rows[typed]["samples"] if s["repaired"])
    item_3 = not complete(typed) and repaired >= T["repaired_typed"]
    case.assertEqual(g["item_3"]["repaired"], repaired)
    # item 4
    comparison = S["paired"][gated]["comparison"]
    if comparison is None:
        item_4 = False
    else:
        diff = comparison["typed_only"] - comparison["public_log_only"]
        item_4 = (diff >= T["difference"]
                  and Fraction(comparison["sign_test_p_exact"]) < T["p"])
        case.assertEqual(g["item_4"]["difference"], diff)
    # item 5
    typed_members = sets[typed]["members"]
    fallbacks = sum(1 for d in tc.DATASETS
                    if not any(r.solved(r.index()[(m["candidate"], d, tc.GATE_N)]["model"])
                               for m in typed_members))
    item_5 = (not unsolved_u and not unsolved_r and not complete(gated, typed)
              and len(typed_members) > 0 and lower["r_f"] > T["r_minus_f"]
              and lower["r_u"] > T["r_minus_u"])
    case.assertEqual((g["item_5"]["fallbacks"], g["item_5"]["repaired_models"],
                      g["item_5"]["unsolved_points_u"], g["item_5"]["unsolved_points_r"]),
                     (fallbacks, len(typed_members), unsolved_u, unsolved_r))
    # item 6
    w = T["window"]
    _, _, detection = flagged_share(r, u_keys, w)
    _, _, false_alarms = flagged_share(r, r_keys, w)
    pools = {f"{model_slug(gated)}-s{s['sample']:02d}": s["pool"] for s in usable}
    not_repaired = [ix for ix in ({"candidate": m["candidate"], "sample": m["sample"]}
                                  for m in sets[f"start:{gated}"]["members"])
                    if not pools[ix["sample"]]["repaired"]]
    ixs = r.index()
    nr_keys = [ixs[(m["candidate"], d, tc.GATE_N)]["model"] for m in not_repaired
               for d in tc.DATASETS]
    _, _, detection_nr = flagged_share(r, nr_keys, w)
    item_6 = (not unsolved_u and not unsolved_r and not complete(gated, typed)
              and detection is not None and detection >= T["detection"]
              and false_alarms is not None and false_alarms <= T["false_alarms"])
    case.assertEqual((g["item_6"]["window"], g["item_6"]["detection"],
                      g["item_6"]["false_alarms"],
                      g["item_6"]["detection_not_repaired_as_written"]),
                     (w, detection, false_alarms, detection_nr))
    # item 7
    repaired_ids = {m["candidate"] for a in arms for m in sets[a]["members"]}
    keys = [e["model"] for e in r.doc()["index"] if e["candidate"] in repaired_ids]
    distinct = sorted(set(keys))
    records = r.models()
    faults = sum(records[k]["evaluation"]["faults"] for k in distinct if r.solved(k))
    failed = sorted(f"m-{k[:16]}" for k in distinct
                    if r.solved(k) and not records[k]["audit"]["passes"])
    unsolved_7 = sum(1 for k in keys if not r.solved(k))
    item_7 = (bool(keys) and not unsolved_7 and not complete(*arms) and not failed
              and faults == 0)
    case.assertEqual((g["item_7"]["points"], g["item_7"]["models"],
                      g["item_7"]["solved_models"], g["item_7"]["faults"],
                      g["item_7"]["audits_failed"], g["item_7"]["unsolved_points"]),
                     (len(keys), len(distinct), sum(1 for k in distinct if r.solved(k)),
                      faults, failed, unsolved_7))
    # every verdict
    verdicts = {"item_2": item_2, "item_3": item_3, "item_4": item_4, "item_5": item_5,
                "item_6": item_6, "item_7": item_7}
    case.assertEqual({k: g[k]["passes"] for k in verdicts}, verdicts)
    case.assertEqual(g["passes"], bool(S["complete"]) and all(verdicts.values()))


def check_every_arm(case: unittest.TestCase, r: RunFiles, gated: str) -> None:
    """Item 6's share over the repaired models of every arm (Amendment 6, point 5), recomputed
    from the windows file: in the file as `false_alarms_every_arm`, reported, not gated."""
    keys = [k for arm in tc.ARMS for k in r.keys_at(f"{gated}/{arm}")]
    windows_n, flagged, share = flagged_share(r, keys, THRESHOLDS["window"])
    unsolved = sum(1 for k in keys if not r.solved(k))
    case.assertEqual(r.doc()["gate"][gated]["item_6"]["false_alarms_every_arm"],
                     {"flagged": flagged, "windows": windows_n, "share": share,
                      "unsolved_points": unsolved})
    case.assertEqual(tc.every_arm_share(r.doc(), gated), (flagged, windows_n, share))


class TestTheGate(unittest.TestCase):
    def test_the_harness_rebuilds_the_document(self):
        check_rebuilt(self, T1)

    # (b) independent of the harness ─────────────────────────────────────────────────────────
    def test_items_2_and_5_bounds_recomputed(self):
        check_bounds(self, T1, GATED)

    def test_the_flagged_shares_recomputed(self):
        check_flagged_shares(self, T1)

    def test_the_ringing_numbers_recomputed(self):
        check_ringing(self, T1)

    def test_the_gated_items_recomputed(self):
        check_gated_items(self, T1, GATED)

    # (c) the state, as literals ─────────────────────────────────────────────────────────────
    def test_the_gate_verdicts_are_the_state(self):
        gate = doc()["gate"]
        self.assertEqual({s: x["gated"] for s, x in gate.items()},
                         {s: s == GATED for s in EXPECTED_GATE_PASSES})
        for start, expected in EXPECTED_GATE_PASSES.items():
            with self.subTest(start=start):
                g = gate[start]
                got = {k: g[k]["passes"] for k in g if k.startswith("item_")}
                self.assertEqual(dict(got, overall=g["passes"]), expected)
                self.assertEqual(g["summary_complete"], EXPECTED_SUMMARY_COMPLETE)
                self.assertEqual(g["item_7"]["incomplete_rows"],
                                 EXPECTED_ITEM_7_INCOMPLETE_ROWS[start])

    def test_the_gated_numbers_are_the_state(self):
        check_gated_numbers(self, T1, GATED, GATED_NUMBERS)


def check_gated_numbers(case: unittest.TestCase, r: RunFiles, gated: str,
                        N: Dict[str, Any]) -> None:
    g = r.doc()["gate"][gated]
    case.assertEqual((g["item_2"]["usable"], g["item_2"]["rejected"]),
                     (N["usable"], N["rejected"]))
    case.assertEqual(g["item_3"]["repaired"], N["repaired_typed"])
    case.assertEqual((g["item_4"]["difference"], g["item_4"]["p"]), (N["difference"], N["p"]))
    case.assertEqual((g["item_5"]["lower_bound_r_minus_f"],
                      g["item_5"]["lower_bound_r_minus_u"]),
                     (N["lower_bound_r_minus_f"], N["lower_bound_r_minus_u"]))
    case.assertEqual((g["item_6"]["detection"], g["item_6"]["false_alarms"],
                      g["item_6"]["window"]), (N["detection"], N["false_alarms"], 50))
    case.assertEqual((g["item_7"]["models"], g["item_7"]["points"], g["item_7"]["faults"],
                      g["item_7"]["audits_failed"]),
                     (N["item_7_models"], N["item_7_points"], N["item_7_faults"], []))


# ── 6. the fits ─────────────────────────────────────────────────────────────────────────────
def sample_points() -> List[Tuple[str, int, int]]:
    """The replay candidate and the first gated start model (stream 0 at every N, N = 100 on
    streams 1-3); s01-prose at (0, 100), whose model is first seen at s01-typed; the control
    model at stream 0, every N; the first repaired control candidate at (0, 100) if any."""
    sets = doc()["sets"]
    out = base_points(T1, GATED)
    out.append(("gemma4-31b-cloud-s01-prose", 0, tc.GATE_N))
    out += [(sets["control:start"]["members"][0]["candidate"], 0, n) for n in tc.NS]
    control = [m["candidate"] for arm in tc.ARMS for m in sets[f"control/{arm}"]["members"]]
    if control:
        out.append((control[0], 0, tc.GATE_N))
    return out


def base_points(r: RunFiles, gated: str) -> List[Tuple[str, int, int]]:
    """The first typed candidate and the first start model of `gated`: stream 0 at every N,
    N = 100 on streams 1-3."""
    sets = r.doc()["sets"]
    out: List[Tuple[str, int, int]] = []
    for cid in (sets[f"{gated}/typed"]["members"][0]["candidate"],
                sets[f"start:{gated}"]["members"][0]["candidate"]):
        out += [(cid, 0, n) for n in tc.NS] + [(cid, d, tc.GATE_N) for d in (1, 2, 3)]
    return out


def check_fits(case: unittest.TestCase, r: RunFiles,
               points: Sequence[Tuple[str, int, int]]) -> Tuple[int, int]:
    """(points checked at their model's first point, at a later point)."""
    ix = r.index()
    records = r.models()
    first = later = 0
    for cid, d, n in points:
        c = r.candidate(cid)
        fit = tc.fit_at(c, d, n, full_stream(d))
        tables, entry = t9c.compiled(fit, c)
        e = ix[(cid, d, n)]
        with case.subTest(candidate=cid, d=d, n=n):
            case.assertEqual(fit.unexplained, e["unexplained"])
            case.assertEqual(entry["model"], e["model"])
            if records[e["model"]]["first"] == {"candidate": cid, "d": d, "n": n}:
                first += 1
                if tables is None:
                    raise AssertionError("no tables")
                case.assertEqual(sha256(tables.dumps().encode("utf-8")),
                                 records[e["model"]]["tables_sha256"])
            else:
                later += 1
    return first, later


class TestTheFits(unittest.TestCase):
    def check(self, points: Sequence[Tuple[str, int, int]]) -> Tuple[int, int]:
        return check_fits(self, T1, points)

    def test_a_fixed_sample_of_points(self):
        points = sample_points()
        self.assertGreaterEqual(len(points), 28)
        self.assertEqual(points[0][0], "gemma4-31b-cloud-s01-typed")
        first, later = self.check(points)
        self.assertGreater(first, 0)
        self.assertGreater(later, 0)
        self.assertEqual(first + later, len(points))

    @unittest.skipUnless(FULL, "MAAOS_T10_FULL=1: every point of the index")
    def test_every_point(self):
        self.check([(e["candidate"], e["d"], e["n"]) for e in doc()["index"]])


class TestPatchedTablesEqualTheReferenceEvaluator(unittest.TestCase):
    """Gate item 1, second half: a patched model's tables equal the reference evaluator row for
    row (the T4 gate check, as `tests/test_t9_results.py` does for T9's replay candidate), at
    d = 0, N = 100; the tables' sha256 is the stored one. The replay candidate (three accepted
    patches), the repaired typed model with the negative return (s04) and a repaired prose one.

    The stored `tables_sha256` is that of the model's FIRST point (the tables text carries the
    fit version, which names the candidate), so the prose candidate is the first one whose
    d = 0, N = 100 model is first seen at its own point (s05; s01-prose shares s01-typed's)."""

    CANDIDATES = ("gemma4-31b-cloud-s01-typed", "gemma4-31b-cloud-s04-typed",
                  "gemma4-31b-cloud-s05-prose")

    def test_row_for_row(self):
        check_tables_row_for_row(self, T1, self.CANDIDATES)


def check_tables_row_for_row(case: unittest.TestCase, r: RunFiles,
                             candidates: Sequence[str]) -> None:
    """Each candidate at d = 0, N = 100: no unexplained transition, the model key of the index,
    its own FIRST point, the stored tables sha256, and the tables equal the reference evaluator
    row for row (the T4 gate check)."""
    from tests import test_t4_pomdp as t4   # a module: its classes are not collected twice
    ix = r.index()
    records = r.models()
    for cid in candidates:
        with case.subTest(candidate=cid):
            c = r.candidate(cid)
            fit = tc.fit_at(c, t8_learning.REPLAY_DATASET, tc.GATE_N,
                            full_stream(t8_learning.REPLAY_DATASET))
            case.assertEqual(fit.unexplained, 0)
            tables, entry = t9c.compiled(fit, c)
            if tables is None:
                raise AssertionError(f"{cid}: no tables")
            e = ix[(cid, t8_learning.REPLAY_DATASET, tc.GATE_N)]
            case.assertEqual(entry["model"], e["model"])
            case.assertEqual(records[e["model"]]["first"],
                             {"candidate": cid, "d": t8_learning.REPLAY_DATASET,
                              "n": tc.GATE_N})
            case.assertEqual(sha256(tables.dumps().encode("utf-8")),
                             records[e["model"]]["tables_sha256"])
            checked = t4.TestTheCompiledTablesEqualTheReferenceEvaluator._check(
                case, fit.domain, c.problem)   # type: ignore[arg-type]
            case.assertEqual(checked.dumps(), tables.dumps())


# ── 8. the policies ─────────────────────────────────────────────────────────────────────────
def check_policies(case: unittest.TestCase, r: RunFiles, replay_candidate: str) -> None:
    rp = r.doc()["replay"]
    case.assertEqual((rp["candidate"], rp["dataset"], rp["seeds"]),
                     (replay_candidate, 0, [0, 199]))
    c = r.candidate(rp["candidate"])
    records = r.models()
    case.assertEqual([p["n"] for p in rp["points"]], list(tc.NS))
    for p in rp["points"]:
        with case.subTest(n=p["n"]):
            rec = records[p["model"]]
            fit = tc.fit_at(c, 0, p["n"], full_stream(0))
            tables, entry = t9c.compiled(fit, c)
            if tables is None:
                raise AssertionError("no tables")
            case.assertEqual(entry["model"], p["model"])
            text = tables.dumps()
            case.assertEqual(sha256(text.encode("utf-8")), p["tables_sha256"])
            case.assertEqual(p["tables_sha256"], rec["tables_sha256"])
            path = r.policies / p["file"]
            case.assertEqual(sha256(path.read_bytes()), p["policy_sha256"])
            case.assertEqual(p["policy_sha256"], rec["policy_sha256"])
            policy = AlphaVectorPolicy.from_json(json.loads(path.read_text("utf-8")))
            case.assertEqual((rec["value_b0"], rec["alpha_vectors"], rec["solver"]),
                             (policy.value_b0, len(policy.alphas), dict(policy.solver)))
            readback = Tables.from_json(json.loads(text))
            policy.check(readback)
            case.assertEqual(t8_learning.audit_record(readback, policy), rec["audit"])
            version = tc.evaluation_version(p["model"])
            case.assertEqual(str(version), p["evaluation_version"])
            rows = t8_learning.evaluate_model(readback, policy, version,
                                              t8_learning.REPLAY_SEEDS)
            case.assertEqual(t8_learning.replay_record(rows), p["replay"])
            if p["n"] != tc.GATE_N:
                continue
            # The first 200 evaluation seeds are the replay seeds: the stored windows and the
            # first run are these returns' means.
            returns = [x[0] for x in rows]
            w = r.windows()["models"][p["model"]]
            case.assertEqual(w["value_b0"], policy.value_b0)
            case.assertEqual(w["runs"][0],
                             [statistics.fmean(returns[:t]) for t in range(10, 201, 10)])
            case.assertEqual(p["replay"]["mean_return"], w["runs"][0][19])
            for size in tc.WINDOW_SIZES:
                case.assertEqual(w["windows"][str(size)][:200 // size],
                                 [statistics.fmean(returns[i:i + size])
                                  for i in range(0, 200, size)])


class TestThePolicies(unittest.TestCase):
    def test_the_seven_policies(self):
        check_policies(self, T1, "gemma4-31b-cloud-s01-typed")


# ── 9. the summary's own numbers ────────────────────────────────────────────────────────────
def one_sided_sign_p(wins: int, losses: int) -> Fraction:
    n = wins + losses
    return sum((Fraction(math.comb(n, k), 2 ** n) for k in range(wins, n + 1)), Fraction(0))


def check_sign_test(case: unittest.TestCase, r: RunFiles, gated: str,
                    N: Dict[str, Any]) -> None:
    rows = r.summary()["rows"]
    typed = {s["sample"]: s["repaired"] for s in rows[f"{gated}/typed"]["samples"]}
    public = {s["sample"]: s["repaired"] for s in rows[f"{gated}/public_log"]["samples"]}
    wins = sum(1 for s in typed if typed[s] and not public[s])
    losses = sum(1 for s in typed if public[s] and not typed[s])
    case.assertEqual((sum(typed.values()), sum(public.values())),
                     (N["repaired_typed"], N["repaired_public_log"]))
    p = one_sided_sign_p(wins, losses)
    case.assertEqual((wins - losses, f"{p.numerator}/{p.denominator}"),
                     (N["difference"], N["p"]))
    stored = r.summary()["paired"][gated]["comparison"]
    case.assertEqual((stored["typed_only"], stored["public_log_only"],
                      Fraction(stored["sign_test_p_exact"])), (wins, losses, p))


def stored_rounds(r: RunFiles) -> List[Tuple[str, int, int, Dict[str, Any]]]:
    """Every stored round of repair.json: (row, sample, round, the round's whole stored
    content), sorted by (row, sample, round)."""
    return sorted(((row, x["sample"], rnd["round"], rnd)
                   for row, entry in r.summary()["rows"].items() for x in entry["samples"]
                   for rnd in x.get("rounds", [])), key=lambda t: t[:3])


def rounds_sha(r: RunFiles) -> str:
    """The sha256 over `stored_rounds`, built as the digest of the guard lines is."""
    return sha256(json.dumps(stored_rounds(r)).encode("utf-8"))


def check_row_totals(case: unittest.TestCase, r: RunFiles) -> None:
    for name, row in r.summary()["rows"].items():
        samples = row["samples"]
        t = row["totals"]
        with case.subTest(row=name):
            if "usable" in t:
                case.assertEqual(t["usable"],
                                 sum(1 for s in samples if s["verdict"] == "usable"))
                case.assertEqual(t["repaired_as_written"], sum(
                    1 for s in samples if s.get("pool", {}).get("repaired")))
                case.assertEqual(row["complete"],
                                 all(s["verdict"] != "missing" for s in samples))
                continue
            case.assertEqual(t["repaired"], sum(1 for s in samples if s["repaired"]))
            case.assertEqual(t["with_start_model"],
                             sum(1 for s in samples if s["start"] is not None))
            case.assertEqual(t["rounds"], sum(len(s.get("rounds", [])) for s in samples))
            case.assertEqual(t["calls"], sum(s.get("calls", 0) for s in samples))
            case.assertEqual(t["true_structure"],
                             sum(1 for s in samples if s.get("true_structure")))
            case.assertEqual(row["complete"],
                             all(s["state"] not in h.PENDING for s in samples))


def check_missing_list(case: unittest.TestCase, r: RunFiles) -> None:
    s = r.summary()

    def order(e: Dict[str, Any]) -> Tuple[str, int]:
        return e["row"], e["sample"]
    case.assertEqual(sorted(s["missing"], key=order), sorted((
        {"row": name, "sample": x["sample"], "state": x["state"]}
        for name, row in s["rows"].items() if "usable" not in row["totals"]
        for x in row["samples"] if x["state"] in h.PENDING), key=order))
    case.assertEqual(s["complete"], not s["missing"])


class TestTheSummary(unittest.TestCase):
    def test_the_sign_test(self):
        check_sign_test(self, T1, GATED, GATED_NUMBERS)

    def test_the_control_comparison_is_the_state(self):
        rows = summary()["rows"]
        repaired = {arm: {s["sample"]: s["repaired"] for s in rows[f"control/{arm}"]["samples"]}
                    for arm in ("typed", "prose", "public_log")}
        self.assertEqual({f"repaired_{arm}": sum(v.values()) for arm, v in repaired.items()},
                         {k: v for k, v in CONTROL_NUMBERS.items() if k != "p"})
        typed, public = repaired["typed"], repaired["public_log"]
        wins = sum(1 for s in typed if typed[s] and not public[s])
        losses = sum(1 for s in typed if public[s] and not typed[s])
        p = one_sided_sign_p(wins, losses)
        self.assertEqual(f"{p.numerator}/{p.denominator}", CONTROL_NUMBERS["p"])
        stored = summary()["paired"]["control"]["comparison"]
        self.assertEqual((stored["typed_only"], stored["public_log_only"],
                          Fraction(stored["sign_test_p_exact"])), (wins, losses, p))

    def test_the_row_totals(self):
        check_row_totals(self, T1)

    def test_every_stored_round_is_the_state(self):
        """The content of every stored round (verdicts, numbers, patches, problems), also of
        the samples the default suite does not replay (DEBT-T10-ROUND-VERDICTS)."""
        self.assertEqual(rounds_sha(T1), EXPECTED_ROUNDS_SHA)

    def test_the_repair_file_is_the_state(self):
        """Every byte of repair.json, independently of the result file's provenance tie."""
        self.assertEqual(sha256(h.summary_path(RUN, REPLIES).read_bytes()), EXPECTED_REPAIR_SHA)

    def test_the_missing_list_is_the_pending_samples(self):
        check_missing_list(self, T1)

    def test_the_completeness_is_the_state(self):
        s = summary()
        self.assertEqual(s["complete"], EXPECTED_SUMMARY_COMPLETE)
        self.assertEqual(len(s["missing"]), EXPECTED_MISSING)
        self.assertEqual(sorted(n for n, r in s["rows"].items() if not r["complete"]),
                         sorted(EXPECTED_INCOMPLETE_ROWS))
        for name, states in EXPECTED_INCOMPLETE_ROWS.items():
            self.assertEqual(tuple(x["state"] for x in s["rows"][name]["samples"]), states,
                             name)
        for arm in ("typed", "prose", "public_log"):
            self.assertTrue(s["rows"][f"{GATED}/{arm}"]["complete"])
        self.assertTrue(s["rows"][GATED]["complete"])


# ── 10. no personal detail ──────────────────────────────────────────────────────────────────
def check_no_personal_detail(case: unittest.TestCase, files: Sequence[pathlib.Path],
                             base: pathlib.Path) -> None:
    for p in files:
        data = p.read_bytes()
        for name, pattern, _ in TestNoPersonalDetail.PATTERNS:
            m = pattern.search(data)
            case.assertIsNone(m, f"{p.relative_to(base)}: a {name}: "
                                 f"{data[max(0, m.start() - 30):m.end() + 30]!r}"
                              if m else "")


class TestNoPersonalDetail(unittest.TestCase):
    PLACEHOLDER = "<account name removed>"
    #: (name, pattern, samples it must match)
    PATTERNS: Tuple[Tuple[str, "re.Pattern[bytes]", Tuple[bytes, ...]], ...] = (
        ("local path", re.compile(rb"/home/|/tmp/|/mnt/|/Users/|/root/|[A-Za-z]:(\\\\|\\)+Users"
                                  rb"|~/"),
         (b"/home/x", b"/tmp/y", b"/mnt/c", b"/Users/x", b"/root/.x", b"C:\\Users\\x",
          b'"C:\\\\Users\\\\x"', b"~/x")),
        ("mail address", re.compile(rb"\w@\w|\\u0040", re.IGNORECASE),
         (b"x@example.com", b"me@localhost", b"a.b@host", b"x\\u0040example.com")),
        ("account name", re.compile(rb"you \((?!<account name removed>\))"),
         (b"you (someone) have reached", b"you (<account name removed) x")),
    )

    def test_the_patterns_can_match(self):
        for name, pattern, samples in self.PATTERNS:
            for sample in samples:
                self.assertIsNotNone(pattern.search(sample), (name, sample))
        self.assertIsNone(self.PATTERNS[2][1].search(
            f"you ({self.PLACEHOLDER}) have reached".encode("utf-8")))

    def test_no_file_carries_one(self):
        files = [p for p in RESULTS.rglob("*") if p.is_file()]
        self.assertGreater(len(files), 100)
        check_no_personal_detail(self, files, RESULTS)

    def test_the_provider_message_carries_the_placeholder(self):
        path = REPLIES / RUN / "repair" / "transport_failures.json"
        text = path.read_text(encoding="utf-8")
        self.assertIn(f"you ({self.PLACEHOLDER})", text)


# ── opt-in: the full replay ─────────────────────────────────────────────────────────────────
def check_full_replay(case: unittest.TestCase, r: RunFiles) -> None:
    plan = r.plan()
    clock = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        shutil.copytree(r.replies / r.run, root / r.run)
        document = h.summary(r.run, plan, h.SETUPS[plan.setup], root=root)
    print(f"\n{r.run} replay: {time.monotonic() - clock:.0f} s")
    case.assertEqual(h.dumps(document).encode("utf-8"),
                     h.summary_path(r.run, r.replies).read_bytes())


@unittest.skipUnless(FULL, "MAAOS_T10_FULL=1: the full replay of t10test1 (about 14 minutes)")
class TestTheFullReplay(unittest.TestCase):
    def test_repair_json_byte_for_byte(self):
        check_full_replay(self, T1)


if __name__ == "__main__":
    unittest.main()
