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
def doc() -> Dict[str, Any]:
    return json.loads(CURVES.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def windows() -> Dict[str, Any]:
    return json.loads(WINDOWS.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def summary() -> Dict[str, Any]:
    return json.loads(h.summary_path(RUN, REPLIES).read_text(encoding="utf-8"))


def models() -> Dict[str, Dict[str, Any]]:
    return {m["key"]: m for m in doc()["models"]}


def index() -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    return {(e["candidate"], e["d"], e["n"]): e for e in doc()["index"]}


@functools.lru_cache(maxsize=None)
def full_stream(d: int) -> Tuple[t8_data.Episode, ...]:
    return tuple(t8_data.stream(d, t8_data.EPISODES))


def setup() -> h.RepairSetup:
    return h.SETUPS[h.plan_of(RUN).setup]


@functools.lru_cache(maxsize=None)
def start_models(start: str) -> Dict[int, Optional[h.StartModel]]:
    return h.start_models(RUN, h.plan_of(RUN), setup(), start, REPLIES)


# ── the candidates from their sources (no replay of the whole run) ──────────────────────────
def _sample_number(label: str) -> int:
    m = re.search(r"-s(\d\d)(?:-[a-z_]+)?$", label)
    if m is None:
        raise AssertionError(f"{label}: no sample number")
    return int(m.group(1))


def member_document(set_name: str, label: str) -> Dict[str, Any]:
    """The written document of a set member: the control model; a start model from the replayed
    generation replies; a repaired model from repair.json's final document."""
    if set_name == "control:start":
        return h.control_document()
    n = _sample_number(label)
    if set_name.startswith("start:"):
        start = start_models(set_name[len("start:"):])[n]
        if start is None:
            raise AssertionError(f"{label}: no usable start model")
        return start.document
    entry = next(s for s in summary()["rows"][set_name]["samples"] if s["sample"] == n)
    return entry["document"]


@functools.lru_cache(maxsize=None)
def candidate(cid: str) -> t9c.Candidate:
    """Candidate `cid` from its first sample's written document; its document hash and version
    must be the recorded ones."""
    info = next(c for c in doc()["candidates"] if c["candidate"] == cid)
    document = member_document(info["first_set"], info["first_sample"])
    if document_sha(document) != info["document_sha256"]:
        raise AssertionError(f"{cid}: the document is not the recorded one")
    domain, problem = accept(document, tc.candidate_stamp(cid))
    if str(domain.model_version) != info["version"]:
        raise AssertionError(f"{cid}: version {domain.model_version} is not {info['version']}")
    return t9c.Candidate(cid, info["first_set"], domain, problem)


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
class TestTheFiles(unittest.TestCase):
    def test_the_committed_files_exist(self):
        for path in (CURVES, WINDOWS, ALARM, h.summary_path(RUN, REPLIES),
                     RESULTS / tc.POLICY_DIR):
            self.assertTrue(path.exists(), f"{path} is not committed: gate item 8 needs it")

    def test_the_provenance_names_the_current_files(self):
        prov = doc()["settings"]["provenance"]
        self.assertEqual(prov["run"], RUN)
        self.assertEqual({k: v["file"] for k, v in prov.items() if k != "run"}, {
            "repair": "docs/thesis/results/t10/replies/t10test1/repair.json",
            "alarm_t9": "docs/thesis/results/t10/alarm_t9.json",
            "t9_reference": "docs/thesis/results/t9/generation_curves.json",
            "t8_reference": "docs/thesis/results/t8/learning_curves.json"})
        for name, entry in prov.items():
            if name == "run":
                continue
            with self.subTest(file=entry["file"]):
                self.assertEqual(sha256(repo_file(entry["file"]).read_bytes()), entry["sha256"])

    def test_the_alarm_file_loads_and_is_the_documents(self):
        taus, c, sha = tc.load_alarm(ALARM)
        tc.check_alarm_source(ALARM)
        self.assertEqual(doc()["alarm"]["tau"], {str(w): v for w, v in taus.items()})
        self.assertEqual(doc()["alarm"]["ring"]["C"], c)
        self.assertEqual(sha, doc()["settings"]["provenance"]["alarm_t9"]["sha256"])

    def test_the_alarm_windows_belong_to_the_document(self):
        w = windows()
        self.assertEqual((w["format"], w["n"], w["window_sizes"]),
                         (tc.WINDOWS_FORMAT, 100, list(tc.WINDOW_SIZES)))
        at_100 = {e["model"] for e in doc()["index"] if e["n"] == tc.GATE_N}
        self.assertEqual(set(w["models"]), at_100)
        records = models()
        for key, entry in w["models"].items():
            mean = records[key]["evaluation"]["mean_return"]
            self.assertEqual(entry["value_b0"], records[key]["value_b0"])
            tc.check_window_means(key, entry["windows"], mean)        # raises on a mismatch
            tc.check_run_means(key, entry["runs"], mean)
            self.assertEqual([len(entry["windows"][str(x)]) for x in tc.WINDOW_SIZES],
                             [200, 100, 40])
            self.assertEqual((len(entry["runs"]), {len(r) for r in entry["runs"]}), (10, {20}))

    def test_the_policies_are_the_replay_points(self):
        present = sorted(p.name for p in (RESULTS / tc.POLICY_DIR).iterdir())
        points = doc()["replay"]["points"]
        self.assertEqual(present, sorted(p["file"] for p in points if p["file"]))
        self.assertEqual(len(present), 7)


# ── 2. the manifests ────────────────────────────────────────────────────────────────────────
class TestTheManifests(unittest.TestCase):
    def test_every_run_is_what_prepare_writes(self):
        """Every key but `hashes.sources` (the replay's ignores: a source may change after a
        run, as t10dev1's `pomdp/repair.py` did with Amendment 1) equals what `--prepare`
        writes; `check_prepared` raises otherwise."""
        for run in ("t10dev1", "t10dev2", RUN):
            plan = h.plan_of(run)
            with self.subTest(run=run):
                ignored = h.check_prepared(run, plan, h.SETUPS[plan.setup], root=REPLIES,
                                           ignore=h.REPLAY_IGNORES)
                self.assertTrue(all(k.startswith("hashes.sources.") for k in ignored), ignored)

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


class TestTheRepairReplay(unittest.TestCase):
    def test_a_fixed_sample(self):
        plan = h.plan_of(RUN)
        s = setup()
        data = s.data()
        true_key = h._true_key(s)
        rows = {r.name: r for r in plan.rows if isinstance(r, h.RepairRow)}
        samples = replayed_samples()
        self.assertGreaterEqual(len(samples), 5)
        for name, n in samples:
            with self.subTest(row=name, sample=n):
                row = rows[name]
                stored = next(x for x in summary()["rows"][name]["samples"] if x["sample"] == n)
                self.assertEqual(stored["state"], "done")
                start = start_models(row.start)[n]
                if start is None:
                    raise AssertionError(f"{name} s{n:02d}: no start model")
                writer = h.CachingWriter(RUN, row, n, root=REPLIES)
                result = h.repair_sample(RUN, row, n, start, s, writer, plan.prompt)
                self.assertEqual(writer.used, set(range(len(writer.data["calls"]))))
                key = h._tables_key(result.domain, result.problem, data.evidence)
                pool = h._verdict(result.domain, result.problem, data.pool)
                again: Dict[str, Any] = {
                    "sample": n, "start": start.version, "state": "done",
                    "complete": writer.data["complete"],
                    "rounds": [h._round(r) for r in result.rounds], "stop": result.stop,
                    "document": result.document, "version": str(result.domain.model_version),
                    "pool": pool, "repaired": pool["repaired"],
                    "true_structure": key is not None and key == true_key,
                    "calls": len(writer.data["calls"])}
                errors = [{"call": i, "error": c["harness_error"]}
                          for i, c in enumerate(writer.data["calls"]) if c.get("harness_error")]
                if errors:
                    again["harness_errors"] = errors
                self.assertEqual(json.loads(json.dumps(again)), stored)


# ── 4. the candidates ───────────────────────────────────────────────────────────────────────
def expected_members() -> Dict[str, List[str]]:
    """Every set's member labels from their sources: the usable start samples, the repaired
    samples of each arm row, the control model."""
    out: Dict[str, List[str]] = {}
    for name, spec in doc()["sets"].items():
        start, arm = spec["start"], spec["arm"]
        slug = model_slug(start)
        if name == "control:start":
            out[name] = ["control"]
        elif arm is None:
            out[name] = [f"{slug}-s{s['sample']:02d}"
                         for s in summary()["rows"][start]["samples"]
                         if s["verdict"] == "usable"]
        else:
            out[name] = [f"{slug}-s{s['sample']:02d}-{arm}"
                         for s in summary()["rows"][f"{start}/{arm}"]["samples"]
                         if s["repaired"]]
    return out


class TestTheCandidates(unittest.TestCase):
    def test_the_members_and_the_distinct_documents(self):
        members = expected_members()
        stored_sets = doc()["sets"]
        self.assertEqual(list(stored_sets), [
            name for start in ("gemma4:31b-cloud", "kimi-k3:cloud", "control")
            for name in ([f"start:{start}" if start != "control" else "control:start"]
                         + [f"{start}/{arm}" for arm in ("typed", "prose", "public_log")])])
        first_of: Dict[str, str] = {}
        order: List[Tuple[str, str, str]] = []            # (candidate, set, sha)
        for name, labels in members.items():
            with self.subTest(set=name):
                self.assertEqual([m["sample"] for m in stored_sets[name]["members"]], labels)
                # The start models the replayed replies give are exactly the usable samples.
                if name.startswith("start:"):
                    usable = [n for n, m in start_models(name[len("start:"):]).items()
                              if m is not None]
                    self.assertEqual(sorted(usable), [_sample_number(x) for x in labels])
                for m, label in zip(stored_sets[name]["members"], labels):
                    sha = document_sha(member_document(name, label))
                    if sha not in first_of:
                        first_of[sha] = label
                        order.append((label, name, sha))
                    self.assertEqual(m["candidate"], first_of[sha], label)
        stored = doc()["candidates"]
        self.assertEqual([(c["candidate"], c["first_set"], c["document_sha256"])
                          for c in stored], order)
        self.assertTrue(all(c["first_sample"] == c["candidate"] for c in stored))

    def test_every_candidate_recomputed(self):
        s = setup()
        true_key = evidence_key(s.true_domain(), s.problem)
        shake = accept(h.one_shake_document(), tc.candidate_stamp("reference-one_shake"))
        shake_key = evidence_key(*shake)
        info = {c["candidate"]: c for c in doc()["candidates"]}
        self.assertGreater(len(info), 0)
        for cid, c in info.items():
            with self.subTest(candidate=cid):
                document = member_document(c["first_set"], c["first_sample"])
                self.assertEqual(document_sha(document), c["document_sha256"])
                domain, problem = accept(document, tc.candidate_stamp(cid))
                self.assertEqual(str(domain.model_version), f"{LABEL}-{cid}.r0")
                self.assertEqual(c["version"], f"{LABEL}-{cid}.r0")
                key = evidence_key(domain, problem)
                self.assertEqual(c["evidence_key"], key)
                self.assertEqual(c["true_structure"], key is not None and key == true_key)
                self.assertEqual(c["one_shake"], key is not None and key == shake_key)
        # The summary's own structure check of every member's sample agrees.
        for name, spec in doc()["sets"].items():
            if name == "control:start":
                continue
            row = (summary()["rows"][spec["start"]] if spec["arm"] is None
                   else summary()["rows"][f"{spec['start']}/{spec['arm']}"])
            by_n = {x["sample"]: x for x in row["samples"]}
            for m in spec["members"]:
                with self.subTest(member=m["sample"]):
                    self.assertEqual(by_n[_sample_number(m["sample"])]["true_structure"],
                                     info[m["candidate"]]["true_structure"])

    def test_a_repaired_candidate_explains_every_transition_at_every_point(self):
        repaired = {m["candidate"] for s in doc()["sets"].values() if s["arm"] is not None
                    for m in s["members"]}
        points = [e for e in doc()["index"] if e["candidate"] in repaired]
        self.assertEqual(len(points), len(repaired) * len(tc.DATASETS) * len(tc.NS))
        bad = [(e["candidate"], e["d"], e["n"]) for e in points if e["unexplained"] != 0]
        self.assertEqual(bad, [])


# ── 5. the gate ─────────────────────────────────────────────────────────────────────────────
def rebuilt() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The harness's `document()` on the committed parts (no fit, no solve)."""
    d = doc()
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
    records = models()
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
    for k, entry in windows()["models"].items():
        solved[k].update(windows=entry["windows"], runs=entry["runs"])
    for p in d["replay"]["points"]:
        if p["file"]:
            solved[p["model"]]["replay"] = p["replay"]
    F, B = t9c.t8_points(t8_learning.load())
    taus, c, _ = tc.load_alarm(ALARM)
    return tc.document(sets, grids, model_info, solved, F, B, tau=taus,
                       provenance=d["settings"]["provenance"], summary=summary(), ring_c=c,
                       plan_samples=tc.plan_samples_of(h.plan_of(RUN)))


def keys_at(set_name: str, n: int = tc.GATE_N) -> List[str]:
    ix = index()
    return [ix[(m["candidate"], d, n)]["model"] for m in doc()["sets"][set_name]["members"]
            for d in tc.DATASETS]


def solved(key: str) -> bool:
    return "evaluation" in models().get(key, {})


class TestTheGate(unittest.TestCase):
    def test_the_harness_rebuilds_the_document(self):
        """The windows file byte for byte; the result document as data (every value and every
        list order equal). Its bytes differ only in the key order of the paired block that
        `repair_block` quotes from the summary: the regeneration quoted the replayed summary
        (insertion order), this test reads repair.json (stored with sorted keys)."""
        again, windows_doc = rebuilt()
        self.assertEqual(tc.dumps(windows_doc), WINDOWS.read_text(encoding="utf-8"))
        self.assertEqual(again, doc())
        stored = doc()
        for start in stored["repair"]:
            again["repair"][start]["typed_minus_public_log"] = \
                stored["repair"][start]["typed_minus_public_log"]
        self.assertEqual(tc.dumps(again), CURVES.read_text(encoding="utf-8"))

    # (b) independent of the harness ─────────────────────────────────────────────────────────
    def values(self, set_name: str, n: int = tc.GATE_N) -> List[float]:
        """The per-stream mean over the set's members (a member per sample) at N."""
        records = models()
        ix = index()
        members = doc()["sets"][set_name]["members"]
        return [statistics.fmean(records[ix[(m["candidate"], d, n)]["model"]]["evaluation"]
                                 ["mean_return"] for m in members) for d in tc.DATASETS]

    def lower_bounds(self) -> Dict[str, float]:
        F, _ = t9c.t8_points(t8_learning.load())
        f = [F[(d, tc.GATE_N)] for d in tc.DATASETS]
        u = self.values(f"start:{GATED}")
        r = self.values(f"{GATED}/typed")
        return {name: t8_learning.interval(v)["ci"][0] for name, v in (
            ("f_u", [a - b for a, b in zip(f, u)]), ("r_f", [a - b for a, b in zip(r, f)]),
            ("r_u", [a - b for a, b in zip(r, u)]))}

    def test_items_2_and_5_bounds_recomputed(self):
        lower = self.lower_bounds()
        gate = doc()["gate"][GATED]
        self.assertEqual(gate["item_2"]["lower_bound_f_minus_u"], lower["f_u"])
        self.assertEqual(gate["item_5"]["lower_bound_r_minus_f"], lower["r_f"])
        self.assertEqual(gate["item_5"]["lower_bound_r_minus_u"], lower["r_u"])
        row = next(x for x in doc()["curves"][GATED]["curve"] if x["n"] == tc.GATE_N)
        self.assertEqual(row["U"]["mean"], statistics.fmean(self.values(f"start:{GATED}")))
        for arm in tc.ARMS:
            if doc()["sets"][f"{GATED}/{arm}"]["members"]:
                self.assertEqual(row["arms"][arm]["R"]["mean"],
                                 statistics.fmean(self.values(f"{GATED}/{arm}")), arm)

    def share(self, keys: Sequence[str], w: int) -> Tuple[int, int, Optional[float]]:
        taus = {int(x): v for x, v in json.loads(ALARM.read_text("utf-8"))["tau"].items()}
        wm = windows()["models"]
        gaps = [wm[k]["value_b0"] - m for k in keys for m in wm[k]["windows"][str(w)]]
        flagged = sum(1 for g in gaps if g > taus[w])
        return len(gaps), flagged, (flagged / len(gaps) if gaps else None)

    def test_the_flagged_shares_recomputed(self):
        for name, by_w in doc()["alarm"]["sets"].items():
            keys = keys_at(name)
            for size in tc.WINDOW_SIZES:
                n, flagged, share = self.share(keys, size)
                with self.subTest(set=name, w=size):
                    self.assertEqual((by_w[str(size)]["windows"], by_w[str(size)]["flagged"],
                                      by_w[str(size)]["share"]), (n, flagged, share))

    def test_the_ringing_numbers_recomputed(self):
        c = json.loads(ALARM.read_text("utf-8"))["ring"]["C"]
        w = windows()["models"]
        steps = range(10, 201, 10)
        for name, stored in doc()["alarm"]["ring"]["sets"].items():
            times: List[int] = []
            runs = 0
            for k in keys_at(name):
                for prefix in w[k]["runs"]:
                    runs += 1
                    s = [math.sqrt(t) * (w[k]["value_b0"] - m) for t, m in zip(steps, prefix)]
                    first = next((t for t, x in zip(steps, s) if x > c), None)
                    if first is not None:
                        times.append(first)
            times.sort()
            with self.subTest(set=name):
                self.assertEqual((stored["runs"], stored["ring"]), (runs, len(times)))
                self.assertEqual(stored["share"], len(times) / runs if runs else None)
                self.assertEqual(stored["median"], statistics.median(times) if times else None)
                p90 = times[(90 * len(times) + 99) // 100 - 1] if times else None
                self.assertEqual(stored["p90"], p90)

    def test_the_gated_items_recomputed(self):
        """Items 2-7 of the gated start: the counts from repair.json and the document's own
        parts, every `passes` from the thresholds above."""
        S = summary()
        rows = S["rows"]
        g = doc()["gate"][GATED]
        sets = doc()["sets"]
        T = THRESHOLDS

        def complete(*names: str) -> List[str]:
            return [n for n in names if not rows[n]["complete"]]
        typed, arms = f"{GATED}/typed", [f"{GATED}/{a}" for a in ("typed", "prose", "public_log")]
        lower = self.lower_bounds()
        u_keys, r_keys = keys_at(f"start:{GATED}"), keys_at(typed)
        unsolved_u = sum(1 for k in u_keys if not solved(k))
        unsolved_r = sum(1 for k in r_keys if not solved(k))
        # item 2
        usable = [s for s in rows[GATED]["samples"] if s["verdict"] == "usable"]
        rejected = sum(1 for s in usable if s["pool"]["unexplained"] > 0)
        flagged_clean = sum(1 for s in usable if s["pool"]["unexplained"] == 0
                            and s["pool"]["flagged"])
        share = rejected / len(usable) if usable else None
        item_2 = (not unsolved_u and not complete(GATED) and len(usable) >= T["usable"]
                  and share is not None and share >= T["rejected_share"]
                  and lower["f_u"] > T["f_minus_u"])
        self.assertEqual((g["item_2"]["usable"], g["item_2"]["rejected"],
                          g["item_2"]["rejected_share"], g["item_2"]["not_rejected_but_flagged"],
                          g["item_2"]["unsolved_points"]),
                         (len(usable), rejected, share, flagged_clean, unsolved_u))
        # item 3
        repaired = sum(1 for s in rows[typed]["samples"] if s["repaired"])
        item_3 = not complete(typed) and repaired >= T["repaired_typed"]
        self.assertEqual(g["item_3"]["repaired"], repaired)
        # item 4
        comparison = S["paired"][GATED]["comparison"]
        if comparison is None:
            item_4 = False
        else:
            diff = comparison["typed_only"] - comparison["public_log_only"]
            item_4 = (diff >= T["difference"]
                      and Fraction(comparison["sign_test_p_exact"]) < T["p"])
            self.assertEqual(g["item_4"]["difference"], diff)
        # item 5
        typed_members = sets[typed]["members"]
        fallbacks = sum(1 for d in tc.DATASETS
                        if not any(solved(index()[(m["candidate"], d, tc.GATE_N)]["model"])
                                   for m in typed_members))
        item_5 = (not unsolved_u and not unsolved_r and not complete(GATED, typed)
                  and len(typed_members) > 0 and lower["r_f"] > T["r_minus_f"]
                  and lower["r_u"] > T["r_minus_u"])
        self.assertEqual((g["item_5"]["fallbacks"], g["item_5"]["repaired_models"],
                          g["item_5"]["unsolved_points_u"], g["item_5"]["unsolved_points_r"]),
                         (fallbacks, len(typed_members), unsolved_u, unsolved_r))
        # item 6
        w = T["window"]
        _, _, detection = self.share(u_keys, w)
        _, _, false_alarms = self.share(r_keys, w)
        pools = {f"{model_slug(GATED)}-s{s['sample']:02d}": s["pool"] for s in usable}
        not_repaired = [ix for ix in ({"candidate": m["candidate"], "sample": m["sample"]}
                                      for m in sets[f"start:{GATED}"]["members"])
                        if not pools[ix["sample"]]["repaired"]]
        ixs = index()
        nr_keys = [ixs[(m["candidate"], d, tc.GATE_N)]["model"] for m in not_repaired
                   for d in tc.DATASETS]
        _, _, detection_nr = self.share(nr_keys, w)
        item_6 = (not unsolved_u and not unsolved_r and not complete(GATED, typed)
                  and detection is not None and detection >= T["detection"]
                  and false_alarms is not None and false_alarms <= T["false_alarms"])
        self.assertEqual((g["item_6"]["window"], g["item_6"]["detection"],
                          g["item_6"]["false_alarms"],
                          g["item_6"]["detection_not_repaired_as_written"]),
                         (w, detection, false_alarms, detection_nr))
        # item 7
        repaired_ids = {m["candidate"] for a in arms for m in sets[a]["members"]}
        keys = [e["model"] for e in doc()["index"] if e["candidate"] in repaired_ids]
        distinct = sorted(set(keys))
        records = models()
        faults = sum(records[k]["evaluation"]["faults"] for k in distinct if solved(k))
        failed = sorted(f"m-{k[:16]}" for k in distinct
                        if solved(k) and not records[k]["audit"]["passes"])
        unsolved_7 = sum(1 for k in keys if not solved(k))
        item_7 = (bool(keys) and not unsolved_7 and not complete(*arms) and not failed
                  and faults == 0)
        self.assertEqual((g["item_7"]["points"], g["item_7"]["models"],
                          g["item_7"]["solved_models"], g["item_7"]["faults"],
                          g["item_7"]["audits_failed"], g["item_7"]["unsolved_points"]),
                         (len(keys), len(distinct), sum(1 for k in distinct if solved(k)),
                          faults, failed, unsolved_7))
        # every verdict
        verdicts = {"item_2": item_2, "item_3": item_3, "item_4": item_4, "item_5": item_5,
                    "item_6": item_6, "item_7": item_7}
        self.assertEqual({k: g[k]["passes"] for k in verdicts}, verdicts)
        self.assertEqual(g["passes"], bool(S["complete"]) and all(verdicts.values()))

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
        g = doc()["gate"][GATED]
        N = GATED_NUMBERS
        self.assertEqual((g["item_2"]["usable"], g["item_2"]["rejected"]),
                         (N["usable"], N["rejected"]))
        self.assertEqual(g["item_3"]["repaired"], N["repaired_typed"])
        self.assertEqual((g["item_4"]["difference"], g["item_4"]["p"]), (N["difference"], N["p"]))
        self.assertEqual((g["item_5"]["lower_bound_r_minus_f"],
                          g["item_5"]["lower_bound_r_minus_u"]),
                         (N["lower_bound_r_minus_f"], N["lower_bound_r_minus_u"]))
        self.assertEqual((g["item_6"]["detection"], g["item_6"]["false_alarms"],
                          g["item_6"]["window"]), (N["detection"], N["false_alarms"], 50))
        self.assertEqual((g["item_7"]["models"], g["item_7"]["points"], g["item_7"]["faults"],
                          g["item_7"]["audits_failed"]),
                         (N["item_7_models"], N["item_7_points"], N["item_7_faults"], []))


# ── 6. the fits ─────────────────────────────────────────────────────────────────────────────
def sample_points() -> List[Tuple[str, int, int]]:
    """The replay candidate and the first gated start model (stream 0 at every N, N = 100 on
    streams 1-3); s01-prose at (0, 100), whose model is first seen at s01-typed; the control
    model at stream 0, every N; the first repaired control candidate at (0, 100) if any."""
    sets = doc()["sets"]
    out: List[Tuple[str, int, int]] = []
    for cid in (sets[f"{GATED}/typed"]["members"][0]["candidate"],
                sets[f"start:{GATED}"]["members"][0]["candidate"]):
        out += [(cid, 0, n) for n in tc.NS] + [(cid, d, tc.GATE_N) for d in (1, 2, 3)]
    out.append(("gemma4-31b-cloud-s01-prose", 0, tc.GATE_N))
    out += [(sets["control:start"]["members"][0]["candidate"], 0, n) for n in tc.NS]
    control = [m["candidate"] for arm in tc.ARMS for m in sets[f"control/{arm}"]["members"]]
    if control:
        out.append((control[0], 0, tc.GATE_N))
    return out


class TestTheFits(unittest.TestCase):
    def check(self, points: Sequence[Tuple[str, int, int]]) -> Tuple[int, int]:
        """(points checked at their model's first point, at a later point)."""
        ix = index()
        records = models()
        first = later = 0
        for cid, d, n in points:
            c = candidate(cid)
            fit = tc.fit_at(c, d, n, full_stream(d))
            tables, entry = t9c.compiled(fit, c)
            e = ix[(cid, d, n)]
            with self.subTest(candidate=cid, d=d, n=n):
                self.assertEqual(fit.unexplained, e["unexplained"])
                self.assertEqual(entry["model"], e["model"])
                if records[e["model"]]["first"] == {"candidate": cid, "d": d, "n": n}:
                    first += 1
                    if tables is None:
                        raise AssertionError("no tables")
                    self.assertEqual(sha256(tables.dumps().encode("utf-8")),
                                     records[e["model"]]["tables_sha256"])
                else:
                    later += 1
        return first, later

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
        from tests import test_t4_pomdp as t4   # a module: its classes are not collected twice
        ix = index()
        records = models()
        for cid in self.CANDIDATES:
            with self.subTest(candidate=cid):
                c = candidate(cid)
                fit = tc.fit_at(c, t8_learning.REPLAY_DATASET, tc.GATE_N,
                                full_stream(t8_learning.REPLAY_DATASET))
                self.assertEqual(fit.unexplained, 0)
                tables, entry = t9c.compiled(fit, c)
                if tables is None:
                    raise AssertionError(f"{cid}: no tables")
                e = ix[(cid, t8_learning.REPLAY_DATASET, tc.GATE_N)]
                self.assertEqual(entry["model"], e["model"])
                self.assertEqual(records[e["model"]]["first"],
                                 {"candidate": cid, "d": t8_learning.REPLAY_DATASET,
                                  "n": tc.GATE_N})
                self.assertEqual(sha256(tables.dumps().encode("utf-8")),
                                 records[e["model"]]["tables_sha256"])
                checked = t4.TestTheCompiledTablesEqualTheReferenceEvaluator._check(
                    self, fit.domain, c.problem)   # type: ignore[arg-type]
                self.assertEqual(checked.dumps(), tables.dumps())


# ── 8. the policies ─────────────────────────────────────────────────────────────────────────
class TestThePolicies(unittest.TestCase):
    def test_the_seven_policies(self):
        rp = doc()["replay"]
        self.assertEqual((rp["candidate"], rp["dataset"], rp["seeds"]),
                         ("gemma4-31b-cloud-s01-typed", 0, [0, 199]))
        c = candidate(rp["candidate"])
        records = models()
        self.assertEqual([p["n"] for p in rp["points"]], list(tc.NS))
        for p in rp["points"]:
            with self.subTest(n=p["n"]):
                rec = records[p["model"]]
                fit = tc.fit_at(c, 0, p["n"], full_stream(0))
                tables, entry = t9c.compiled(fit, c)
                if tables is None:
                    raise AssertionError("no tables")
                self.assertEqual(entry["model"], p["model"])
                text = tables.dumps()
                self.assertEqual(sha256(text.encode("utf-8")), p["tables_sha256"])
                self.assertEqual(p["tables_sha256"], rec["tables_sha256"])
                path = RESULTS / tc.POLICY_DIR / p["file"]
                self.assertEqual(sha256(path.read_bytes()), p["policy_sha256"])
                self.assertEqual(p["policy_sha256"], rec["policy_sha256"])
                policy = AlphaVectorPolicy.from_json(json.loads(path.read_text("utf-8")))
                self.assertEqual((rec["value_b0"], rec["alpha_vectors"], rec["solver"]),
                                 (policy.value_b0, len(policy.alphas), dict(policy.solver)))
                readback = Tables.from_json(json.loads(text))
                policy.check(readback)
                self.assertEqual(t8_learning.audit_record(readback, policy), rec["audit"])
                version = tc.evaluation_version(p["model"])
                self.assertEqual(str(version), p["evaluation_version"])
                rows = t8_learning.evaluate_model(readback, policy, version,
                                                  t8_learning.REPLAY_SEEDS)
                self.assertEqual(t8_learning.replay_record(rows), p["replay"])
                if p["n"] != tc.GATE_N:
                    continue
                # The first 200 evaluation seeds are the replay seeds: the stored windows and
                # the first run are these returns' means.
                returns = [r[0] for r in rows]
                w = windows()["models"][p["model"]]
                self.assertEqual(w["value_b0"], policy.value_b0)
                self.assertEqual(w["runs"][0],
                                 [statistics.fmean(returns[:t]) for t in range(10, 201, 10)])
                self.assertEqual(p["replay"]["mean_return"], w["runs"][0][19])
                for size in tc.WINDOW_SIZES:
                    self.assertEqual(w["windows"][str(size)][:200 // size],
                                     [statistics.fmean(returns[i:i + size])
                                      for i in range(0, 200, size)])


# ── 9. the summary's own numbers ────────────────────────────────────────────────────────────
def one_sided_sign_p(wins: int, losses: int) -> Fraction:
    n = wins + losses
    return sum((Fraction(math.comb(n, k), 2 ** n) for k in range(wins, n + 1)), Fraction(0))


class TestTheSummary(unittest.TestCase):
    def test_the_sign_test(self):
        rows = summary()["rows"]
        typed = {s["sample"]: s["repaired"] for s in rows[f"{GATED}/typed"]["samples"]}
        public = {s["sample"]: s["repaired"] for s in rows[f"{GATED}/public_log"]["samples"]}
        wins = sum(1 for s in typed if typed[s] and not public[s])
        losses = sum(1 for s in typed if public[s] and not typed[s])
        self.assertEqual((sum(typed.values()), sum(public.values())),
                         (GATED_NUMBERS["repaired_typed"], GATED_NUMBERS["repaired_public_log"]))
        p = one_sided_sign_p(wins, losses)
        self.assertEqual((wins - losses, f"{p.numerator}/{p.denominator}"),
                         (GATED_NUMBERS["difference"], GATED_NUMBERS["p"]))
        stored = summary()["paired"][GATED]["comparison"]
        self.assertEqual((stored["typed_only"], stored["public_log_only"],
                          Fraction(stored["sign_test_p_exact"])), (wins, losses, p))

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
        for name, row in summary()["rows"].items():
            samples = row["samples"]
            t = row["totals"]
            with self.subTest(row=name):
                if "usable" in t:
                    self.assertEqual(t["usable"],
                                     sum(1 for s in samples if s["verdict"] == "usable"))
                    self.assertEqual(t["repaired_as_written"], sum(
                        1 for s in samples if s.get("pool", {}).get("repaired")))
                    self.assertEqual(row["complete"],
                                     all(s["verdict"] != "missing" for s in samples))
                    continue
                self.assertEqual(t["repaired"], sum(1 for s in samples if s["repaired"]))
                self.assertEqual(t["with_start_model"],
                                 sum(1 for s in samples if s["start"] is not None))
                self.assertEqual(t["rounds"], sum(len(s.get("rounds", [])) for s in samples))
                self.assertEqual(t["calls"], sum(s.get("calls", 0) for s in samples))
                self.assertEqual(t["true_structure"],
                                 sum(1 for s in samples if s.get("true_structure")))
                self.assertEqual(row["complete"],
                                 all(s["state"] not in h.PENDING for s in samples))

    def test_the_missing_list_is_the_pending_samples(self):
        s = summary()

        def order(e: Dict[str, Any]) -> Tuple[str, int]:
            return e["row"], e["sample"]
        self.assertEqual(sorted(s["missing"], key=order), sorted((
            {"row": name, "sample": x["sample"], "state": x["state"]}
            for name, row in s["rows"].items() if "usable" not in row["totals"]
            for x in row["samples"] if x["state"] in h.PENDING), key=order))
        self.assertEqual(s["complete"], not s["missing"])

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
        for p in files:
            data = p.read_bytes()
            for name, pattern, _ in self.PATTERNS:
                m = pattern.search(data)
                self.assertIsNone(m, f"{p.relative_to(RESULTS)}: a {name}: "
                                     f"{data[max(0, m.start() - 30):m.end() + 30]!r}"
                                  if m else "")

    def test_the_provider_message_carries_the_placeholder(self):
        path = REPLIES / RUN / "repair" / "transport_failures.json"
        text = path.read_text(encoding="utf-8")
        self.assertIn(f"you ({self.PLACEHOLDER})", text)


# ── opt-in: the full replay ─────────────────────────────────────────────────────────────────
@unittest.skipUnless(FULL, "MAAOS_T10_FULL=1: the full replay of t10test1 (about 14 minutes)")
class TestTheFullReplay(unittest.TestCase):
    def test_repair_json_byte_for_byte(self):
        plan = h.plan_of(RUN)
        clock = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shutil.copytree(REPLIES / RUN, root / RUN)
            document = h.summary(RUN, plan, h.SETUPS[plan.setup], root=root)
        print(f"\nt10test1 replay: {time.monotonic() - clock:.0f} s")
        self.assertEqual(h.dumps(document).encode("utf-8"),
                         h.summary_path(RUN, REPLIES).read_bytes())


if __name__ == "__main__":
    unittest.main()
