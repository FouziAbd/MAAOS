"""Phase T10, subtask S2: the repair binding in `tests/t9_live.py` and the run harness
`tests/t10_repair.py` (ADR `docs/decisions/T10_REPAIR.md`, decisions 2, 5, 6, 8, 10). Offline:
no LLM, no dspy (the binding runs on a fake framework), no Julia.

The miniature run is on the test setup `wedge_incomplete` with small data (evidence: stream 0,
100 episodes; held-out and pool: streams 1-2 and 0-2, 100 episodes each) and scripted writers:
a start row (sample 1 writes the fixed wrong model, sample 2 never writes JSON), its typed
repairs, and the control row in the three arms (typed: patch A then B; prose: only A;
public_log: never a valid answer).
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple
from unittest import mock

from pomdp import repair as rp
from pomdp.generation import ReviseRequest, UnrecordedRequestError, check_document, render
from tests import t8_data
from tests import t9_live
from tests import t10_repair as h
from tests.t9_live import CallRecord
from tests.test_t10_repair import A, B, accepted, patch_a, removing, true_doc

GATED = "gemma4:31b-cloud"


# ── scripted writers ────────────────────────────────────────────────────────────────────────
def _record(request: Any, sample: int, kind: str, model: str, answer: str) -> CallRecord:
    return CallRecord(hashlib.sha256(request.key().encode("utf-8")).hexdigest(), kind, sample,
                      model, {}, problems=getattr(request, "problems", None),
                      attempts=[{"attempt": 0, "seconds": 1.0, "error": None}],
                      messages=[{"role": "user", "content": f"{kind} {sample}"}],
                      raw_completion=answer, answer=answer, thinking_chars=0, seconds=1.0,
                      prompt_tokens=10, completion_tokens=5, cut=False)


class StartWriter:
    """Sample 1 writes the control model; any other sample answers no JSON."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        kind = "revise" if isinstance(request, ReviseRequest) else "write"
        answer = json.dumps(h.control_document()) if sample == 1 else "no JSON here"
        self.records.append(_record(request, sample, kind, self.model, answer))
        return answer


INVALID = "I would add a wedge."


class RepairWriter:
    """Scripted answers per arm, in call order per sample; counts every call."""
    SCRIPTS = {rp.TYPED: [A, B], rp.PROSE: [A] * rp.ROUNDS,
               rp.PUBLIC_LOG: [INVALID] * (2 * rp.ROUNDS)}

    def __init__(self, row: Any, calls: List[Tuple[str, int]]) -> None:
        self.row = row
        self.model = row.model
        self.calls = calls
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        script = self.SCRIPTS[self.row.arm]
        i = self.calls.count((self.row.name, sample))     # across invocations (a resume)
        answer = script[i] if i < len(script) else INVALID
        kind = "repair_revise" if isinstance(request, rp.RepairReviseRequest) else "repair"
        self.calls.append((self.row.name, sample))
        self.records.append(_record(request, sample, kind, self.model, answer))
        return answer


class Refusing:
    """A writer that must never be asked."""

    def __init__(self, *_: Any) -> None:
        self.records: List[CallRecord] = []
        self.model = "none"

    def complete(self, request: Any, sample: int, /) -> str:
        raise AssertionError(f"asked again: sample {sample}")


@dataclasses.dataclass
class Mini:
    root: pathlib.Path
    calls: List[Tuple[str, int]]


def _mini_data() -> h.Data:
    s = [t8_data.stream(d, 100) for d in (0, 1, 2)]
    return h.Data(tuple(s[0]), tuple(s[1]) + tuple(s[2]), tuple(s[0]) + tuple(s[1]) + tuple(s[2]))


SETUP = dataclasses.replace(h.SETUPS["wedge_incomplete"], data=_mini_data)
PLAN = h.RunPlan("wedge_incomplete", (
    h.StartRow(GATED, GATED, (1, 2), "start"),
    h.RepairRow(GATED, GATED, rp.TYPED, (1, 2), "repair"),
    *(h.RepairRow(h.CONTROL, GATED, arm, (1,), "control") for arm in rp.ARMS),
), prompt="v1")
RUN = "mini"


def run_mini(root: pathlib.Path, calls: List[Tuple[str, int]], **kwargs: Any) -> h.RunCounts:
    return h.run_plan(RUN, PLAN, SETUP, start_writer=lambda row: StartWriter(row.model),
                      repair_writer=lambda row: RepairWriter(row, calls), root=root,
                      log=lambda s: None, **kwargs)


def first_request(arm: str, document: Any = None, prompt: str = "v1") -> rp.RepairRequest:
    """The request round 1 of the loop sends for `document` (default: the control model) on
    the mini data."""
    data = SETUP.data()
    document = h.control_document() if document is None else document
    domain, problem = h.accept(document, h.control_stamp(SETUP.label))
    sent: List[Any] = []

    class Once:
        def complete(self, request: Any, sample: int, /) -> str:
            sent.append(request)
            return '{"diagnosis": [], "patch": []}'

    rp.repair(Once(), domain, problem, document, arm=arm, sample=1, model=GATED,
              domain_label=SETUP.label, interface=SETUP.interface(),
              evidence_episodes=data.evidence, held_out_episodes=data.held_out, prompt=prompt,
              rounds=1)
    return sent[0]


# ── the plans and the manifest ──────────────────────────────────────────────────────────────
class TestPlans(unittest.TestCase):
    def test_the_plans_are_decision_8(self):
        dev = h.plan_of("t10dev1")
        self.assertEqual(dev.setup, "jam_incomplete")
        self.assertEqual(dev.canonical()["rows"], [
            {"kind": "start", "row": GATED, "model": GATED, "samples": list(range(1, 11)),
             "temperature": 0.7, "role": "development start models"},
            *({"kind": "repair", "start": GATED, "model": GATED, "arm": arm,
               "samples": list(range(1, 11)), "temperature": 0.7,
               "role": "development repair"} for arm in ("typed", "prose", "public_log"))])
        test = h.plan_of("t10test1")
        self.assertEqual(test.setup, "wedge_incomplete")
        self.assertEqual([r.name for r in test.rows], [
            GATED, "kimi-k3:cloud",
            f"{GATED}/typed", f"{GATED}/prose", f"{GATED}/public_log",
            "kimi-k3:cloud/typed", "kimi-k3:cloud/prose", "kimi-k3:cloud/public_log",
            "control/typed", "control/prose", "control/public_log"])
        self.assertEqual([r.model for r in test.rows],
                         [GATED, "kimi-k3:cloud"] + [GATED] * 3 + ["kimi-k3:cloud"] * 3
                         + [GATED] * 3)
        self.assertTrue(all(r.samples == tuple(range(1, 21)) for r in test.rows))
        # S6 (ADR T10, Amendment 6): t10test2 added.
        self.assertEqual(sorted(h.PLANS), ["t10dev1", "t10dev2", "t10test1", "t10test2"])
        with self.assertRaises(SystemExit):
            h.plan_of("t10dev3")
        # ADR T10, Amendment 1: t10dev1 is v1; t10dev2 is v2 with t10dev1's setup and rows.
        self.assertEqual({run: plan.prompt for run, plan in h.PLANS.items()},
                         {"t10dev1": "v1", "t10dev2": "v2", "t10test1": "v2",
                          "t10test2": "v3"})
        dev1, dev2 = h.plan_of("t10dev1"), h.plan_of("t10dev2")
        self.assertEqual((dev2.setup, dev2.rows), (dev1.setup, dev1.rows))
        self.assertEqual(h.RunPlan("x", ()).prompt, rp.LATEST_PROMPT)

    def test_the_second_test_run_is_amendment_6(self):
        """t10test2: the wedge setup, v3, the gated model only, a start row and the three arms
        on samples 21-40, a run budget of 400 requests; the other plans have no run budget."""
        plan = h.plan_of("t10test2")
        self.assertEqual((plan.setup, plan.prompt, plan.max_calls), ("wedge_incomplete", "v3", 400))
        self.assertEqual([r.name for r in plan.rows],
                         [GATED, f"{GATED}/typed", f"{GATED}/prose", f"{GATED}/public_log"])
        self.assertEqual({r.model for r in plan.rows}, {GATED})
        repairs = [r for r in plan.rows if isinstance(r, h.RepairRow)]
        self.assertEqual({r.start for r in repairs}, {GATED})
        self.assertTrue(all(r.samples == tuple(range(21, 41)) for r in plan.rows))
        self.assertEqual([r.arm for r in repairs], list(rp.ARMS))
        test1 = h.plan_of("t10test1")
        self.assertEqual([r.temperature for r in plan.rows],
                         [r.temperature for r in test1.rows[:1] + test1.rows[2:5]])
        self.assertEqual(plan.canonical()["rows"][0]["role"],
                         "gated start models; second test run")
        self.assertEqual({run: p.max_calls for run, p in h.PLANS.items()},
                         {"t10dev1": None, "t10dev2": None, "t10test1": None, "t10test2": 400})
        self.assertNotIn("max_calls", plan.canonical())

    def test_the_budget_of_a_run(self):
        """`--max-calls` without a plan budget: per invocation, MAX_CALLS by default. With one:
        what is left of the run's budget after the stored requests, lowered by --max-calls,
        never raised."""
        test1, test2 = h.plan_of("t10test1"), h.plan_of("t10test2")
        self.assertEqual([h.plan_budget(test1), h.plan_budget(test1, 900),
                          h.plan_budget(test1, 50, stored=500)], [600, 900, 50])
        self.assertEqual([h.plan_budget(test2), h.plan_budget(test2, 50),
                          h.plan_budget(test2, 900), h.plan_budget(test2, stored=315),
                          h.plan_budget(test2, 50, stored=380),
                          h.plan_budget(test2, stored=420)], [400, 50, 400, 85, 20, 0])
        # The gated rows of t10test1 recorded 23 + 72 + 68 + 152 = 315 requests (Amendment 6).
        gated = dataclasses.replace(test1, rows=test1.rows[:1] + test1.rows[2:5])
        self.assertEqual(h.stored_requests("t10test1", gated), 315)
        # t10test2 is committed (its exact count is pinned by tests/test_t10_results2.py):
        # inside its budget, so a resume would be given what is left.
        used = h.stored_requests("t10test2", test2)
        self.assertLessEqual(used, 400)
        self.assertEqual(h.plan_budget(test2, stored=used), 400 - used)

    def test_the_setups(self):
        jam, wedge = h.SETUPS["jam_incomplete"], h.SETUPS["wedge_incomplete"]
        self.assertEqual((jam.label, wedge.label), ("coopgrid-jam-po-inc",
                                                    "coopgrid-wedge-po-inc"))
        self.assertEqual(jam.generation.description_file.name,
                         "description_jam_r2_incomplete.md")
        self.assertEqual(wedge.generation.description_file.name,
                         "description_wedge_incomplete.md")
        self.assertIsNone(jam.control)
        self.assertIs(wedge.control, h.control_document)
        self.assertIs(wedge.reference, h.control_document)
        self.assertIs(wedge.split_reference, h.one_shake_document)
        self.assertIs(jam.reference, h.jam_reference_document)
        self.assertIsNone(jam.split_reference)
        self.assertNotEqual(wedge.generation.request(),
                            h.t9g.SETUPS["wedge"].request())           # the description only
        self.assertEqual(wedge.generation.request().instructions,
                         h.t9g.SETUPS["wedge"].request().instructions)

    def test_the_jam_data(self):
        data = h.SETUPS["jam_incomplete"].data()
        self.assertEqual((len(data.evidence), len(data.held_out), len(data.pool)),
                         (100, 300, 400))
        self.assertEqual(data.pool[:100], data.evidence)
        self.assertEqual(data.pool[100:], data.held_out)

    def test_the_control_model(self):
        doc = h.control_document()
        domain, _ = h.accept(doc, h.control_stamp("x"))
        self.assertEqual([p.name for p in domain.parameters],
                         ["jam_prior", "pull_success", "shake_success", "inspect_accuracy"])
        self.assertEqual(str(domain.model_version), "x-control.r0")
        skills = {s["name"]: s for s in doc["domain"]["skills"]}
        co, cj = skills["CooperateOpen"], skills["ClearJam"]
        # CooperateOpen: no `wedge` outcome; its jammed case is deterministic `stuck`.
        self.assertNotIn("wedge", [o["label"] for o in co["outcomes"]])
        self.assertEqual(co["outcome_cases"][0]["when"][0]["literal"]["name"], "jammed")
        self.assertEqual(co["outcome_cases"][0]["distribution"], {"deterministic": "stuck"})
        # ClearJam: `freed` deletes only `jammed`; one jammed case, none on `wedged`.
        [freed] = [o for o in cj["outcomes"] if o["label"] == "freed"]
        self.assertEqual([(e["predicate"]["name"], e["positive"]) for e in freed["effects"]],
                         [("jammed", False)])
        self.assertEqual([[a["literal"]["name"] for a in c["when"]]
                          for c in cj["outcome_cases"]], [["jammed"], []])
        self.assertNotIn("wedged_shake_success", json.dumps(doc))
        # Everything else is the true wedge structure, as written.
        true = h._written(h.wedge_fixture.DOMAIN, h.wedge_fixture.PROBLEM)
        self.assertEqual({k: v for k, v in skills.items() if k not in ("CooperateOpen",
                                                                        "ClearJam")},
                         {s["name"]: s for s in true["domain"]["skills"]
                          if s["name"] not in ("CooperateOpen", "ClearJam")})
        self.assertEqual(doc["problem"], true["problem"])

    def test_the_jam_reference_model(self):
        setup = h.SETUPS["jam_incomplete"]
        doc = h.jam_reference_document()
        self.assertEqual(check_document(doc, setup.interface()), [])
        domain, problem = h.accept(doc, h.control_stamp("x"))
        self.assertEqual([p.name for p in domain.parameters],
                         ["jam_prior", "pull_success", "rattle_accuracy"])
        [cj] = [s for s in doc["domain"]["skills"] if s["name"] == "ClearJam"]
        self.assertEqual(cj["outcomes"], [{"label": "unchanged", "effects": []}])
        self.assertNotIn("outcome_cases", cj)
        self.assertIn("rattle", cj["observation_cases"])
        true = h._written(h.t5_artifacts.true_model_r2(), h.jam_fixture.PROBLEM)
        self.assertEqual([s for s in doc["domain"]["skills"] if s["name"] != "ClearJam"],
                         [s for s in true["domain"]["skills"] if s["name"] != "ClearJam"])
        evidence = rp.evidence_for(domain, problem, setup.data().evidence)
        self.assertEqual(evidence.kind, rp.IMPOSSIBLE_STEPS)
        self.assertEqual([(c.skill, c.reason) for c in evidence.conditions],
                         [("ClearJam", "no_outcome")])

    def test_the_wedge_data(self):
        from tests import t9_curves
        data = h.SETUPS["wedge_incomplete"].data()
        self.assertEqual((len(data.evidence), len(data.held_out), len(data.pool)),
                         (100, 9_500, 10_000))
        self.assertEqual(data.pool[:100], data.evidence)
        self.assertEqual(data.pool[500:], data.held_out)
        self.assertEqual(data.pool, t9_curves.pool(t9_curves.streams()))   # T9's cached pool
        self.assertIs(h.SETUPS["wedge_incomplete"].data(), data)

    def test_the_budget_constants(self):
        self.assertEqual(h.MAX_CALLS, 600)
        self.assertEqual(h.REQUESTS_PER_CALL, 3)
        self.assertEqual(h.START_CALLS, 2)


class TestPrepare(unittest.TestCase):
    def test_prepare_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            h.check_prepared(RUN, PLAN, SETUP, root=root)
            m = json.loads((root / RUN / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["plan"], PLAN.canonical())
            self.assertEqual(m["hashes"]["repair_instructions"],
                             hashlib.sha256(rp.REPAIR_INSTRUCTIONS.encode()).hexdigest())
            self.assertEqual(m["hashes"]["t9_prompt"],
                             h.prompt_hash(SETUP.generation.request()))
            self.assertEqual(m["constants"]["EPSILON"], 1e-6)
            self.assertEqual(m["options"][f"{GATED}/typed"], t9_live.repair_options())
            self.assertEqual(m["options"][GATED], t9_live.options())
            h.prepare(RUN, PLAN, SETUP, root=root)                 # the same: kept
            other = h.RunPlan(PLAN.setup, PLAN.rows[:1])
            with self.assertRaises(SystemExit):
                h.prepare(RUN, other, SETUP, root=root)
            with self.assertRaises(SystemExit):
                h.check_prepared(RUN, other, SETUP, root=root)
            with mock.patch.object(rp, "REPAIR_INSTRUCTIONS", rp.REPAIR_INSTRUCTIONS + " "):
                with self.assertRaises(SystemExit):
                    h.check_prepared(RUN, PLAN, SETUP, root=root)
            with self.assertRaises(SystemExit):
                h.check_prepared("other", PLAN, SETUP, root=root)

    def test_the_real_runs_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for run in h.PLANS:
                plan = h.plan_of(run)
                h.prepare(run, plan, h.SETUPS[plan.setup], root=root)
                h.check_prepared(run, plan, h.SETUPS[plan.setup], root=root)
                m = json.loads((root / run / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(m["domain"], plan.setup)
                self.assertEqual(m["models"], [r.row for r in plan.start_rows])
            dev, test = (json.loads((root / run / "manifest.json").read_text(encoding="utf-8"))
                         for run in ("t10dev1", "t10test1"))
            self.assertIsNone(dev["hashes"]["control"])
            self.assertIsNone(dev["hashes"]["split_reference"])
            self.assertEqual({arm: sorted(v) for arm, v in
                              dev["hashes"]["prompt_fixture"].items()},
                             {arm: ["request", "revise", "second_round"] for arm in rp.ARMS})
            self.assertEqual({arm: sorted(v) for arm, v in
                              test["hashes"]["prompt_fixture"].items()},
                             {arm: ["request", "revise", "second_round", "split"]
                              for arm in rp.ARMS})
            for m in (dev, test):
                self.assertEqual(sorted(m["hashes"]["data"]), ["evidence", "held_out", "pool"])
                self.assertEqual(sorted(m["hashes"]["sources"]), sorted(h.SOURCES))
                self.assertEqual(sorted(m["package_versions"]), ["dspy", "litellm"])
                hashes = [v for arm in m["hashes"]["prompt_fixture"].values()
                          for v in arm.values()]
                self.assertEqual(len(hashes), len(set(hashes)))      # every fixture differs
            # Amendment 1: t10dev2 is t10dev1 with prompt version v2; v1 records no `prompt`
            # (t10dev1 was prepared before the versions existed).
            dev2 = json.loads((root / "t10dev2" / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("prompt", dev)
            self.assertEqual((dev2["prompt"], test["prompt"]), ("v2", "v2"))
            self.assertEqual((dev["constants"]["ROUNDS"], dev2["constants"]["ROUNDS"],
                              test["constants"]["ROUNDS"]), (4, 6, 6))
            self.assertEqual((dev["hashes"]["repair_instructions"],
                              dev2["hashes"]["repair_instructions"]),
                             (hashlib.sha256(rp.REPAIR_INSTRUCTIONS.encode()).hexdigest(),
                              hashlib.sha256(rp.REPAIR_INSTRUCTIONS_V2.encode()).hexdigest()))
            fixtures = [f"hashes.prompt_fixture.{arm}.{name}" for arm in rp.ARMS
                        for name in ("request", "revise", "second_round")]
            self.assertEqual(h.manifest_differences(dev, dev2),
                             sorted(["constants.ROUNDS", "hashes.repair_instructions", "prompt",
                                     "run", *fixtures]))
            self.assertNotIn("dspy", sys.modules)

    def test_the_committed_t10dev1_replays_byte_for_byte(self):
        """ADR T10, Amendment 1: the committed t10dev1 (prompt v1) still checks against its
        manifest except for `hashes.sources`, and its replay from a copy of the committed
        replies gives the committed repair.json byte for byte."""
        committed = h.REPLIES / "t10dev1"
        plan = h.plan_of("t10dev1")
        setup = h.SETUPS[plan.setup]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shutil.copytree(committed, root / "t10dev1")
            skipped = h.check_prepared("t10dev1", plan, setup, root=root,
                                       ignore=h.REPLAY_IGNORES)
            self.assertTrue(all(k.startswith("hashes.sources.") for k in skipped), skipped)
            document = h.summary("t10dev1", plan, setup, root=root)
        self.assertEqual(h.dumps(document).encode("utf-8"),
                         (committed / h.SUMMARY).read_bytes())

    def test_the_control_model_shows_no_bookkeeping_of_the_true_model(self):
        text = render(h.control_document())
        self.assertNotIn("true model", text)
        self.assertNotIn("T7_COOPGRID", text)
        self.assertEqual(h.control_document()["domain"]["model_version"],
                         h.PLACEHOLDER_VERSION)

    def test_the_true_jam_structure_needs_no_repair(self):
        setup = h.SETUPS["jam_incomplete"]
        data = setup.data()
        self.assertIsNone(rp.evidence_for(setup.true_domain(), setup.problem, data.evidence))
        verdict = rp.repaired(setup.true_domain(), setup.problem, data.pool)
        self.assertEqual((verdict["unexplained"], verdict["flagged"], verdict["repaired"]),
                         (0, [], True))

    def test_a_changed_description_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            text = root / "description.md"
            shutil.copy(SETUP.generation.description_file, text)
            setup = dataclasses.replace(SETUP, generation=dataclasses.replace(
                SETUP.generation, description_file=text))
            h.prepare(RUN, PLAN, setup, root=root)
            text.write_text(text.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                h.check_prepared(RUN, PLAN, setup, root=root)

    def test_live_refuses_without_the_opt_in(self):
        out: List[str] = []
        with mock.patch.dict(os.environ, {"MAAOS_LIVE_LM": "0"}), \
                mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            self.assertEqual(h.main(["--live", "t10dev1"]), 2)
        self.assertIn("refused", out[0])
        self.assertNotIn("dspy", sys.modules)


# ── the manifest pins (review round 1, B1) ──────────────────────────────────────────────────
def _changed(fn: Any) -> Any:
    """`fn` with a space appended to its text (the real output, altered)."""
    return lambda *a, **k: fn(*a, **k) + " "


class TestManifestPins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        h.prepare(RUN, PLAN, SETUP, root=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def refusal(self, setup: Any = SETUP) -> str:
        with self.assertRaises(SystemExit) as caught:
            h.check_prepared(RUN, PLAN, setup, root=self.root)
        return str(caught.exception)

    def test_the_prepared_run_checks(self):
        h.check_prepared(RUN, PLAN, SETUP, root=self.root)

    def test_the_evidence_heading(self):
        with mock.patch.object(rp, "EVIDENCE_HEADING", "EVIDENCE:"):
            text = self.refusal()
        for arm in rp.ARMS:
            for name in ("request", "revise", "second_round", "split"):
                self.assertIn(f"hashes.prompt_fixture.{arm}.{name}", text)

    def test_the_evidence_rendering(self):
        with mock.patch.object(rp, "render_evidence", _changed(rp.render_evidence)):
            text = self.refusal()
        self.assertIn("hashes.prompt_fixture.typed.request", text)
        self.assertIn("hashes.prompt_fixture.public_log.split", text)

    def test_the_feedback_text(self):
        with mock.patch.object(rp, "repair_feedback_text", _changed(rp.repair_feedback_text)):
            text = self.refusal()
        self.assertIn("hashes.prompt_fixture.typed.revise", text)
        self.assertNotIn("hashes.prompt_fixture.typed.request", text)
        self.assertNotIn("second_round", text)

    def test_the_history_text(self):
        real = rp.history_text
        with mock.patch.object(rp, "history_text",
                               lambda entries: real(entries) + (" " if entries else "")):
            text = self.refusal()
        self.assertIn("hashes.prompt_fixture.prose.second_round", text)
        self.assertNotIn("hashes.prompt_fixture.prose.request", text)

    def test_the_v2_history_text_leaves_a_v1_run_alone(self):
        real = rp.history_text_v2
        with mock.patch.object(rp, "history_text_v2",
                               lambda entries: real(entries) + (" " if entries else "")):
            h.check_prepared(RUN, PLAN, SETUP, root=self.root)        # PLAN is v1

    def test_the_v2_manifest(self):
        """A v2 run pins the v2 texts: a change of the v2 history text or of R4_V2's text
        refuses it; a change of the v1 history text does not."""
        plan = dataclasses.replace(PLAN, prompt="v2")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, plan, SETUP, root=root)
            h.check_prepared(RUN, plan, SETUP, root=root)
            m = json.loads((root / RUN / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((m["prompt"], m["constants"]["ROUNDS"]), ("v2", 6))
            with self.assertRaises(SystemExit) as caught:
                h.check_prepared(RUN, PLAN, SETUP, root=root)             # the v1 plan
            self.assertIn("prompt", str(caught.exception))
            real1, real2 = rp.history_text, rp.history_text_v2
            with mock.patch.object(rp, "history_text",
                                   lambda entries: real1(entries) + (" " if entries else "")):
                h.check_prepared(RUN, plan, SETUP, root=root)
            with mock.patch.object(rp, "history_text_v2",
                                   lambda entries: real2(entries) + (" " if entries else "")):
                with self.assertRaises(SystemExit) as caught:
                    h.check_prepared(RUN, plan, SETUP, root=root)
            text = str(caught.exception)
            self.assertIn("hashes.prompt_fixture.prose.second_round", text)
            self.assertNotIn("hashes.prompt_fixture.prose.request", text)
            with mock.patch.object(rp, "REPAIR_INSTRUCTIONS_V2",
                                   rp.REPAIR_INSTRUCTIONS_V2 + " "):
                with self.assertRaises(SystemExit) as caught:
                    h.check_prepared(RUN, plan, SETUP, root=root)
            self.assertIn("hashes.repair_instructions", str(caught.exception))
            for wording in ("ACCEPTED", "REJECTED", "INVALID", "no change proposed",
                            "Do not send this patch again."):
                self.assertIn(wording, rp.history_text_v2(list(h.FIXTURE_HISTORY_V2)))

    def test_the_v3_manifest(self):
        """A v3 run pins the guard: its version, its two sentences and its lines on the fixed
        micro input; a change of either sentence refuses it, and leaves v1 and v2 alone."""
        plan = dataclasses.replace(PLAN, prompt="v3")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, plan, SETUP, root=root)
            h.check_prepared(RUN, plan, SETUP, root=root)
            m = json.loads((root / RUN / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((m["prompt"], m["constants"]["ROUNDS"]), ("v3", 6))
            self.assertEqual(m["guard"], {
                "version": "v3", "positive": rp.GUARD_POSITIVE, "negative": rp.GUARD_NEGATIVE,
                "fixture": [rp.GUARD_POSITIVE.format(S="Goto", L="handle(place)"),
                            rp.GUARD_NEGATIVE.format(S="Goto", L="at(*, place)")]})
            self.assertEqual(m["hashes"]["repair_instructions"],
                             hashlib.sha256(rp.REPAIR_INSTRUCTIONS_V2.encode()).hexdigest())
            for name, key in (("GUARD_POSITIVE", "guard.positive"),
                              ("GUARD_NEGATIVE", "guard.negative")):
                with mock.patch.object(rp, name, getattr(rp, name).replace("Keep", "Kept")):
                    with self.assertRaises(SystemExit) as caught:
                        h.check_prepared(RUN, plan, SETUP, root=root)
                    for other in (PLAN, dataclasses.replace(PLAN, prompt="v2")):
                        self.assertNotIn("guard", h.manifest_of(RUN, other, SETUP))
                self.assertIn(key, str(caught.exception))
                self.assertIn("guard.fixture", str(caught.exception))
            v2 = dataclasses.replace(PLAN, prompt="v2")
            v2_manifest = h.manifest_of(RUN, v2, SETUP)
            self.assertEqual(h.manifest_differences(v2_manifest, m),
                             ["guard", "prompt"])

    def test_m4_a_replay_checks_the_prompt_and_the_rounds(self):
        """`REPLAY_IGNORES` skips only the sources: a stored manifest with another prompt
        version or round limit is refused by the replay's check."""
        plan = dataclasses.replace(PLAN, prompt="v2")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, plan, SETUP, root=root)
            path = root / RUN / "manifest.json"
            good = json.loads(path.read_text(encoding="utf-8"))
            sources = copy.deepcopy(good)
            name = sorted(sources["hashes"]["sources"])[0]
            sources["hashes"]["sources"][name] = "0" * 64
            path.write_text(json.dumps(sources), encoding="utf-8")
            self.assertEqual(h.check_prepared(RUN, plan, SETUP, root=root,
                                              ignore=h.REPLAY_IGNORES),
                             [f"hashes.sources.{name}"])
            for key, value in (("prompt", "v1"), ("constants.ROUNDS", 4)):
                changed = copy.deepcopy(good)
                if key == "prompt":
                    changed["prompt"] = value
                else:
                    changed["constants"]["ROUNDS"] = value
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaises(SystemExit) as caught:
                    h.check_prepared(RUN, plan, SETUP, root=root, ignore=h.REPLAY_IGNORES)
                self.assertIn(key, str(caught.exception))

    def test_m5_a_live_run_checks_the_sources(self):
        """`run_plan` and `--live` check the whole manifest: a changed source refuses them
        before any call."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            path = root / RUN / "manifest.json"
            m = json.loads(path.read_text(encoding="utf-8"))
            name = sorted(m["hashes"]["sources"])[0]
            m["hashes"]["sources"][name] = "0" * 64
            path.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                h.run_plan(RUN, PLAN, SETUP, start_writer=Refusing, repair_writer=Refusing,
                           root=root, log=lambda s: None)
            self.assertIn(f"hashes.sources.{name}", str(caught.exception))
            with mock.patch.dict(os.environ, {"MAAOS_LIVE_LM": "1"}), \
                    mock.patch.object(h, "REPLIES", root), \
                    mock.patch.dict(h.PLANS, {RUN: PLAN}), \
                    mock.patch.dict(h.SETUPS, {PLAN.setup: SETUP}), \
                    mock.patch.object(h, "run_plan",
                                      side_effect=AssertionError("asked")) as running:
                with self.assertRaises(SystemExit) as caught:
                    h.main(["--live", RUN])
            self.assertIn(f"hashes.sources.{name}", str(caught.exception))
            running.assert_not_called()
            self.assertFalse((root / RUN / "versions.json").exists())

    def test_the_fit_report(self):
        with mock.patch.object(rp, "fit_report_text", _changed(rp.fit_report_text)):
            text = self.refusal()
        self.assertIn("hashes.prompt_fixture.typed.request", text)
        self.assertIn("hashes.prompt_fixture.typed.split", text)

    def test_one_episode_of_the_data(self):
        def data() -> h.Data:
            d = _mini_data()
            return h.Data(d.evidence, d.held_out[1:] + d.held_out[:1], d.pool)
        text = self.refusal(dataclasses.replace(SETUP, data=data))
        self.assertIn("hashes.data.held_out", text)
        self.assertNotIn("hashes.data.pool", text)
        self.assertNotIn("prompt_fixture", text)          # the evidence episodes are the same

        def evidence() -> h.Data:
            d = _mini_data()
            changed = (d.evidence[1],) + d.evidence[1:]
            return h.Data(changed, d.held_out, changed + d.held_out)
        text = self.refusal(dataclasses.replace(SETUP, data=evidence))
        self.assertIn("hashes.data.evidence", text)
        self.assertIn("hashes.data.pool", text)

    def test_the_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            for name in h.SOURCES:
                (repo / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(h.REPO / name, repo / name)
            with mock.patch.object(h, "REPO", repo):
                h.check_prepared(RUN, PLAN, SETUP, root=self.root)
                with open(repo / "pomdp" / "fit.py", "a", encoding="utf-8") as f:
                    f.write("# changed\n")
                text = self.refusal()
        self.assertIn("hashes.sources.pomdp/fit.py", text)
        self.assertNotIn("pomdp/repair.py", text)

    def test_the_package_versions_are_recorded_not_checked(self):
        path = self.root / RUN / "manifest.json"
        m = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(m["package_versions"], h.package_versions())
        with tempfile.TemporaryDirectory() as tmp:
            other = pathlib.Path(tmp)
            shutil.copytree(self.root / RUN, other / RUN)
            m.update(package_versions={"dspy": "0.0", "litellm": None}, date="2000-01-01")
            (other / RUN / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            h.check_prepared(RUN, PLAN, SETUP, root=other)
            h.prepare(RUN, PLAN, SETUP, root=other)            # kept as it is
            self.assertEqual(json.loads((other / RUN / "manifest.json").read_text(
                encoding="utf-8"))["date"], "2000-01-01")
        with mock.patch.object(h.importlib.metadata, "version",
                               side_effect=h.importlib.metadata.PackageNotFoundError("x")):
            self.assertEqual(h.package_versions(), {"dspy": None, "litellm": None})

    def test_the_fixtures_are_the_requests_the_loop_sends(self):
        """Round 1 of the loop on the reference model (and on one_shake) sends exactly the
        fixture's request, in every arm and for each prompt version."""
        for prompt in rp.PROMPTS:
            fixtures = h.prompt_fixtures(SETUP, prompt)
            for name, document in (("request", h.control_document()),
                                   ("split", h.one_shake_document())):
                for arm in rp.ARMS:
                    request = first_request(arm, document, prompt)
                    self.assertEqual(
                        hashlib.sha256(json.dumps(rp.repair_messages_of(request),
                                                  sort_keys=True).encode("utf-8")).hexdigest(),
                        fixtures[arm][name], (prompt, name, arm))
        self.assertNotEqual(h.prompt_fixtures(SETUP, "v1")[rp.TYPED]["request"],
                            h.prompt_fixtures(SETUP, "v2")[rp.TYPED]["request"])


class TestWriteAtomic(unittest.TestCase):
    def test_replaces_and_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "a" / "f.json"
            h.write_atomic(path, "one")
            h.write_atomic(path, "two")
            self.assertEqual(path.read_text(encoding="utf-8"), "two")
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["f.json"])

    def test_a_failed_write_keeps_the_old_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "f.json"
            h.write_atomic(path, "old")
            with mock.patch.object(h.os, "replace", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    h.write_atomic(path, "new")
            self.assertEqual(path.read_text(encoding="utf-8"), "old")
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["f.json"])


# ── the miniature run ───────────────────────────────────────────────────────────────────────
class TestMiniRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        cls.calls: List[Tuple[str, int]] = []
        h.prepare(RUN, PLAN, SETUP, root=cls.root)
        cls.used = run_mini(cls.root, cls.calls)
        cls.document = h.summary(RUN, PLAN, SETUP, root=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_stored_files(self):
        r = self.root / RUN
        self.assertTrue((r / "gemma4-31b-cloud" / "s01.json").exists())
        typed = json.loads((r / "repair" / "control" / "typed" / "s01.json").read_text(
            encoding="utf-8"))
        self.assertTrue(typed["complete"])
        self.assertEqual([c["kind"] for c in typed["calls"]], ["repair", "repair"])
        self.assertEqual([c["answer"] for c in typed["calls"]], [A, B])
        for c in typed["calls"]:
            self.assertTrue((r / "repair" / "messages" / f"{c['messages_sha256']}.json")
                            .exists())
            self.assertNotIn("messages", c)
        public = json.loads((r / "repair" / "control" / "public_log" / "s01.json").read_text(
            encoding="utf-8"))
        self.assertEqual(len(public["calls"]), 2 * rp.ROUNDS)
        self.assertEqual(public["calls"][1]["kind"], "repair_revise")
        # An unusable start sample has no repair.
        self.assertFalse((r / "repair" / "gemma4-31b-cloud" / "typed" / "s02.json").exists())
        # Start: 1 write (s01) + 2 (s02); repair: typed 2 + 2 (s01 of the start row), prose 4,
        # public_log 8.
        # One attempt per call: requests == calls == answers.
        self.assertEqual(self.used, h.RunCounts(3 + 2 + 2 + 4 + 8, 19, 0))
        self.assertEqual(len(self.calls), 2 + 2 + 4 + 8)

    def test_the_summary(self):
        rows = self.document["rows"]
        self.assertEqual(rows[GATED]["totals"]["usable"], 1)
        self.assertFalse(rows[GATED]["samples"][0]["pool"]["repaired"])
        typed = rows[f"{GATED}/typed"]
        self.assertEqual([s["verdict"] if "verdict" in s else s["stop"]
                          for s in typed["samples"]], ["no_evidence", "no start model"])
        control = {arm: rows[f"control/{arm}"]["samples"][0] for arm in rp.ARMS}
        self.assertEqual([r["verdict"] for r in control["typed"]["rounds"]],
                         ["committed", "committed"])
        self.assertTrue(control["typed"]["repaired"])
        self.assertTrue(control["typed"]["true_structure"])
        self.assertEqual(control["typed"]["version"],
                         "coopgrid-wedge-po-inc-control-rep-gemma4-31b-cloud-s01-typed-r2.r0")
        self.assertEqual(typed["samples"][0]["version"],
                         "coopgrid-wedge-po-inc-rep-gemma4-31b-cloud-s01-typed-r2.r0")
        versions = [s["version"] for r in rows.values() for s in r["samples"]
                    if s.get("rounds")]
        self.assertEqual(len(versions), len(set(versions)))
        self.assertEqual([r["verdict"] for r in control["prose"]["rounds"]],
                         ["committed", "rolled_back", "rolled_back", "rolled_back"])
        self.assertFalse(control["prose"]["repaired"])
        self.assertEqual(control["prose"]["stop"], rp.ROUNDS_SPENT)
        self.assertEqual([r["verdict"] for r in control["public_log"]["rounds"]],
                         ["invalid"] * rp.ROUNDS)
        self.assertEqual(control["public_log"]["document"], h.control_document())
        first = control["typed"]["rounds"][0]
        self.assertEqual(len(first["request_sha256"]), 64)
        self.assertEqual(first["patch"], patch_a()["patch"])
        paired = self.document["paired"]["control"]["comparison"]
        self.assertEqual(paired["typed_only"], 1)
        self.assertEqual((paired["sign_test_p"], paired["sign_test_p_exact"]), (0.5, "1/2"))
        self.assertEqual(rows["control/typed"]["totals"]["mean_seconds"], 1.0)
        self.assertTrue(self.document["complete"])
        self.assertEqual((self.document["missing"], self.document["harness_errors"]), ([], []))
        self.assertTrue(all(r["complete"] for r in rows.values()))
        # The gated start: only typed is in the plan, so no paired comparison for it.
        self.assertEqual(sorted(self.document["paired"]), ["control"])

    def test_resume_asks_nothing_twice(self):
        again = h.run_plan(RUN, PLAN, SETUP, start_writer=Refusing, repair_writer=Refusing,
                           root=self.root, log=lambda s: None)
        self.assertEqual(again, h.RunCounts(0, 0, 0))
        # An interrupted sample (not marked complete) resumes from its stored calls.
        path = self.root / RUN / "repair" / "control" / "prose" / "s01.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["complete"] = False
        path.write_text(json.dumps(data), encoding="utf-8")
        again = h.run_plan(RUN, PLAN, SETUP, start_writer=Refusing, repair_writer=Refusing,
                           root=self.root, log=lambda s: None)
        self.assertEqual(again, h.RunCounts(0, 0, 0))
        self.assertTrue(json.loads(path.read_text(encoding="utf-8"))["complete"])

    def test_the_replay_is_byte_identical(self):
        first = h.dumps(self.document)
        self.assertEqual(h.dumps(h.summary(RUN, PLAN, SETUP, root=self.root)), first)
        self.assertEqual(first, h.dumps(json.loads(first)))       # sorted keys, stable
        out: List[str] = []
        # REPO points at the temporary root (for the printed paths), where no source file is:
        # SOURCES = () shows that --replay does not check `hashes.sources` (Amendment 1).
        with mock.patch.object(h, "SOURCES", ()), \
                mock.patch.object(h, "REPLIES", self.root), \
                mock.patch.object(h, "plan_of", lambda run: PLAN), \
                mock.patch.dict(h.SETUPS, {"wedge_incomplete": SETUP}), \
                mock.patch.object(h, "REPO", self.root), \
                mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            self.assertEqual(h.main(["--replay", RUN]), 0)
            self.assertEqual(h.main(["--summary", RUN]), 0)
        written = (self.root / RUN / h.SUMMARY).read_bytes()
        self.assertEqual(written, first.encode("utf-8"))
        self.assertIn("control/typed", out[-1])
        self.assertTrue(out[0].startswith("not checked by the replay (changed by design): "
                                          "hashes.sources.pomdp/"), out[0])

    def test_the_replay_refuses_another_prepared_run(self):
        """--replay checks the stored manifest (all but `hashes.sources`): a changed prompt
        text refuses before any summary is written."""
        with mock.patch.object(h, "REPLIES", self.root), \
                mock.patch.object(h, "plan_of", lambda run: PLAN), \
                mock.patch.dict(h.SETUPS, {"wedge_incomplete": SETUP}), \
                mock.patch.object(rp, "REPAIR_INSTRUCTIONS", rp.REPAIR_INSTRUCTIONS + " "):
            with self.assertRaises(SystemExit) as caught:
                h.main(["--replay", RUN])
        self.assertIn("hashes.repair_instructions", str(caught.exception))
        self.assertNotIn("hashes.sources", str(caught.exception))

    def test_the_cache_is_per_sample_and_per_row(self):
        typed = PLAN.rows[2]
        request = first_request(rp.TYPED)
        writer = h.CachingWriter(RUN, typed, 1, root=self.root)
        self.assertEqual(writer.complete(request, 1), A)          # the stored call
        with self.assertRaises(UnrecordedRequestError):
            writer.complete(request, 2)                           # another sample: a miss
        stored = (self.root / RUN / "repair" / "control" / "typed" / "s01.json").read_text(
            encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for row, sample in ((PLAN.rows[3], 1), (typed, 2), (PLAN.rows[1], 1)):
                path = h.repair_path(RUN, row, sample, root)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(stored, encoding="utf-8")         # another row's file
                with self.assertRaises(ValueError):
                    h.CachingWriter(RUN, row, sample, root=root)

    def test_each_document_is_judged_once(self):
        judged: List[Any] = []
        real = h._verdict

        def counting(domain: Any, problem: Any, pool: Any) -> Any:
            judged.append(domain)
            return real(domain, problem, pool)

        with mock.patch.object(h, "_verdict", counting):
            document = h.summary(RUN, PLAN, SETUP, root=self.root)
        rows = document["rows"]
        finals = [s["document"] for r in rows.values() for s in r["samples"] if "document" in s]
        self.assertEqual(len(finals), 4)
        # The start sample's model is the control; public_log ends at it (nothing committed).
        self.assertEqual(rows["control/public_log"]["samples"][0]["document"],
                         h.control_document())
        distinct = {hashlib.sha256(render(d).encode("utf-8")).hexdigest()
                    for d in finals + [h.control_document()]}
        self.assertEqual(len(judged), len(distinct))
        self.assertLess(len(judged), 1 + len(finals))
        self.assertEqual(h.dumps(document), h.dumps(self.document))

    def test_a_missing_answer_raises_in_the_replay(self):
        row = PLAN.rows[2]
        writer = h.CachingWriter(RUN, row, 1, root=self.root)
        request = rp.RepairRequest("i", "f", "m", rp.TYPED, "e", "r", "")
        with self.assertRaises(UnrecordedRequestError):
            writer.complete(request, 1)


PLAN_ALL = h.RunPlan("wedge_incomplete", (
    h.StartRow(GATED, GATED, (1, 2), "start"),
    *(h.RepairRow(GATED, GATED, arm, (1, 2), "repair") for arm in rp.ARMS),
), prompt="v1")


# ── the miniature run under v2 and v3 on samples 21-22 (S6) ─────────────────────────────────
#: Patch A with CooperateOpen's `at(partner, handle_right)` dropped (no witness in the data).
REMOVING = json.dumps(removing())
REMOVED_LINE = rp.GUARD_POSITIVE.format(S="CooperateOpen", L="at(partner, handle_right)")


class LateStartWriter(StartWriter):
    """Sample 21 writes the control model; any other sample answers no JSON."""

    def complete(self, request: Any, sample: int, /) -> str:
        return super().complete(request, 1 if sample == 21 else 0)


class RemovingWriter(RepairWriter):
    SCRIPTS = {rp.TYPED: [REMOVING, A, B], rp.PROSE: [A] * rp.ROUNDS_V2,
               rp.PUBLIC_LOG: [INVALID] * (2 * rp.ROUNDS_V2)}


def late_plan(prompt: str) -> h.RunPlan:
    return h.RunPlan("wedge_incomplete", (
        h.StartRow(GATED, GATED, (21, 22), "start"),
        h.RepairRow(GATED, GATED, rp.TYPED, (21, 22), "repair"),
        *(h.RepairRow(h.CONTROL, GATED, arm, (21,), "control") for arm in rp.ARMS),
    ), prompt=prompt)


class TestMiniRunVersions(unittest.TestCase):
    """The mini run on samples 21-22 (as t10test2's samples are not 1-20) under v2 and v3: the
    typed arm first sends a patch that removes a precondition without a witness."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.runs: Dict[str, Any] = {}
        for prompt in ("v2", "v3"):
            root = pathlib.Path(cls.tmp.name) / prompt
            plan = late_plan(prompt)
            calls: List[Tuple[str, int]] = []
            h.prepare(RUN, plan, SETUP, root=root)
            used = h.run_plan(RUN, plan, SETUP,
                              start_writer=lambda row: LateStartWriter(row.model),
                              repair_writer=lambda row: RemovingWriter(row, calls), root=root,
                              log=lambda s: None)
            document = h.summary(RUN, plan, SETUP, root=root)
            cls.runs[prompt] = (root, plan, used, document)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def typed_rounds(self, prompt: str) -> List[Dict[str, Any]]:
        return self.runs[prompt][3]["rows"]["control/typed"]["samples"][0]["rounds"]

    def test_the_files_and_the_summary_follow_the_samples(self):
        for prompt in ("v2", "v3"):
            root, plan, used, document = self.runs[prompt]
            r = root / RUN
            self.assertTrue((r / "gemma4-31b-cloud" / "s21.json").exists())
            self.assertTrue((r / "repair" / "gemma4-31b-cloud" / "typed" / "s21.json").exists())
            self.assertTrue((r / "repair" / "control" / "prose" / "s21.json").exists())
            self.assertEqual([x["sample"] for x in document["rows"][GATED]["samples"]], [21, 22])
            self.assertEqual([x["sample"] for x in
                              document["rows"][f"{GATED}/typed"]["samples"]], [21, 22])
            self.assertTrue(document["complete"])
            self.assertEqual(document["missing"], [])
            self.assertEqual(sorted(document["paired"]), ["control"])
            self.assertIn("control", h.table(document))
            self.assertEqual(h.stored_requests(RUN, plan, root), used.requests)
            self.assertEqual(h.dumps(h.summary(RUN, plan, SETUP, root=root)), h.dumps(document))

    def test_v2_applies_the_removal_and_v3_revises_it(self):
        v2, v3 = self.typed_rounds("v2"), self.typed_rounds("v3")
        self.assertEqual(v2[0]["problems"], [[]])                   # one answer, applied
        self.assertIn(v2[0]["verdict"], ("committed", "rolled_back"))
        self.assertEqual(v3[0]["problems"], [[REMOVED_LINE], []])
        root = self.runs["v3"][0]
        stored = json.loads((root / RUN / "repair" / "control" / "typed" / "s21.json")
                            .read_text(encoding="utf-8"))
        self.assertEqual([c["answer"] for c in stored["calls"]][:3], [REMOVING, A, B])
        self.assertEqual([c["kind"] for c in stored["calls"]][:2], ["repair", "repair_revise"])
        self.assertEqual(v3[0]["verdict"], "committed")
        self.assertTrue(self.runs["v3"][3]["rows"]["control/typed"]["samples"][0]["repaired"])

    def test_the_guard_reading(self):
        """The reading names the removal in every typed sample, under the run's own version,
        and writes nothing unless asked."""
        for prompt in ("v2", "v3"):
            root, plan, _, document = self.runs[prompt]
            before = sorted(p for p in root.rglob("*"))
            reading = h.guard_reading(RUN, plan, SETUP, root=root)
            self.assertEqual(sorted(p for p in root.rglob("*")), before)
            self.assertEqual([(f["row"], f["sample"], f["round"], f["answer"], f["skill"],
                               f["literal"], f["kind"]) for f in reading["findings"]],
                             [(row, 21, 1, "first", "CooperateOpen", "at(partner, handle_right)",
                               "positive") for row in (f"{GATED}/typed", "control/typed")])
            verdict = self.typed_rounds(prompt)[0]["verdict"]
            self.assertEqual(reading["totals"], {f"{GATED}/typed": {verdict: 1},
                                                 "control/typed": {verdict: 1}})
            self.assertEqual(reading["skipped"], {"no start model": 1})
            stored = sum(len(x["problems"]) for r in plan.rows
                         if isinstance(r, h.RepairRow)
                         for smp in document["rows"][r.name]["samples"]
                         for x in smp.get("rounds", []))
            self.assertEqual(reading["answers"], stored)
            lines = h.guard_reading_lines(reading)
            self.assertIn("answers the guard gives a problem: 2; problem lines: 2", lines)
        out: List[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / "reading.txt"
            root, plan, _, _ = self.runs["v2"]
            with mock.patch.object(h, "REPLIES", root), \
                    mock.patch.dict(h.PLANS, {RUN: plan}), \
                    mock.patch.dict(h.SETUPS, {plan.setup: SETUP}), \
                    mock.patch("builtins.print",
                               lambda *a, **k: out.append(" ".join(map(str, a)))):
                self.assertEqual(h.main(["--guard-reading", RUN, "--out", str(target)]), 0)
            self.assertEqual(target.read_text(encoding="utf-8"), out[0])
        self.assertIn("control/typed s21 round 1 first answer: skill CooperateOpen, positive "
                      "precondition at(partner, handle_right)", out[0])


class RevisedRemovingWriter(RepairWriter):
    """Every typed sample: an invalid first answer, then the removal as the revised answer."""
    SCRIPTS = {rp.TYPED: [INVALID, REMOVING, B], rp.PROSE: [A] * rp.ROUNDS_V2,
               rp.PUBLIC_LOG: [INVALID] * (2 * rp.ROUNDS_V2)}


class TestGuardReadingOfRevisedAnswers(unittest.TestCase):
    """Review round 2: the reading checks revised answers, and its witnesses are the evidence
    and the held-out episodes."""

    def test_a_revised_answer_and_the_witnesses(self):
        plan = late_plan("v2")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, plan, SETUP, root=root)
            h.run_plan(RUN, plan, SETUP, start_writer=lambda row: LateStartWriter(row.model),
                       repair_writer=lambda row: RevisedRemovingWriter(row, []), root=root,
                       log=lambda s: None)
            with mock.patch.object(rp, "recorded_calls", wraps=rp.recorded_calls) as read:
                reading = h.guard_reading(RUN, plan, SETUP, root=root)
        self.assertEqual([(f["row"], f["sample"], f["round"], f["answer"], f["literal"])
                          for f in reading["findings"]],
                         [(row, 21, 1, "revised", "at(partner, handle_right)")
                          for row in (f"{GATED}/typed", "control/typed")])
        data = SETUP.data()
        [(args, _)] = read.call_args_list
        self.assertEqual(args, (tuple(data.evidence) + tuple(data.held_out),))


class TestPartialRuns(unittest.TestCase):
    def test_a_partial_run_then_the_complete_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN_ALL, SETUP, root=root)
            calls: List[Tuple[str, int]] = []

            def run(rows: Any) -> h.RunCounts:
                return h.run_plan(RUN, PLAN_ALL, SETUP, rows=rows,
                                  start_writer=lambda row: StartWriter(row.model),
                                  repair_writer=lambda row: RepairWriter(row, calls),
                                  root=root, log=lambda s: None)

            run([GATED, f"{GATED}/typed", f"{GATED}/prose"])
            document = h.summary(RUN, PLAN_ALL, SETUP, root=root)
            self.assertFalse(document["complete"])
            self.assertEqual(document["missing"], [
                {"row": f"{GATED}/public_log", "sample": 1, "state": "missing"}])
            self.assertTrue(document["rows"][f"{GATED}/typed"]["complete"])
            self.assertFalse(document["rows"][f"{GATED}/public_log"]["complete"])
            entry = document["paired"][GATED]
            self.assertIsNone(entry["comparison"])
            self.assertIn(f"{GATED}/public_log", entry["reason"])
            self.assertIn("none (not every row", h.table(document))

            run(None)
            document = h.summary(RUN, PLAN_ALL, SETUP, root=root)
            self.assertTrue(document["complete"])
            self.assertEqual(document["missing"], [])
            comparison = document["paired"][GATED]["comparison"]
            self.assertEqual((comparison["typed_only"], comparison["sign_test_p_exact"]),
                             (1, "1/2"))
            # The unusable start sample 2: final in every arm, never repaired.
            for arm in rp.ARMS:
                s02 = document["rows"][f"{GATED}/{arm}"]["samples"][1]
                self.assertEqual((s02["sample"], s02["state"], s02["repaired"]),
                                 (2, "no start model", False))
            self.assertEqual([r["sample"] for r in comparison["samples"]
                              if not r["typed"] and not r["public_log"]], [2])


class AnswersThenRaises(RepairWriter):
    """Its first call answers, records, then raises a layout error (the live writer's order)."""

    def complete(self, request: Any, sample: int, /) -> str:
        answer = super().complete(request, sample)
        if len(self.records) == 1:
            raise t9_live.LayoutMismatch("the messages the LM received are not the layout's")
        return answer


class FailsOnce(RepairWriter):
    """The first call of control/typed fails at the transport level (three attempts)."""
    failed: List[bool] = []

    def complete(self, request: Any, sample: int, /) -> str:
        if self.row.name == "control/typed" and not self.failed:
            self.failed.append(True)
            record = CallRecord(hashlib.sha256(request.key().encode("utf-8")).hexdigest(),
                                "repair", sample, self.model, {},
                                attempts=[{"attempt": i, "seconds": 0.5, "error": "down"}
                                          for i in range(3)], error="down")
            self.records.append(record)
            raise t9_live.TransportError(record)
        return super().complete(request, sample)


class Down(RepairWriter):
    """Every repair call fails at the transport level (three attempts)."""

    def complete(self, request: Any, sample: int, /) -> str:
        record = CallRecord(hashlib.sha256(request.key().encode("utf-8")).hexdigest(),
                            "repair", sample, self.model, {},
                            attempts=[{"attempt": i, "seconds": 0.5, "error": "down"}
                                      for i in range(3)], error="down")
        self.records.append(record)
        raise t9_live.TransportError(record)


class StartFailsOnce(StartWriter):
    """The first call of start sample 2 fails at the transport level (three attempts)."""
    failed: List[bool] = []

    def complete(self, request: Any, sample: int, /) -> str:
        if sample == 2 and not self.failed:
            self.failed.append(True)
            record = CallRecord(hashlib.sha256(request.key().encode("utf-8")).hexdigest(),
                                "write", sample, self.model, {},
                                attempts=[{"attempt": i, "seconds": 0.5, "error": "down"}
                                          for i in range(3)], error="down")
            self.records.append(record)
            raise t9_live.TransportError(record)
        return super().complete(request, sample)


class TestFailures(unittest.TestCase):
    def test_a_reply_is_stored_before_the_error_and_served_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            calls: List[Tuple[str, int]] = []
            logged: List[str] = []
            with self.assertRaises(t9_live.LayoutMismatch):
                h.run_plan(RUN, PLAN, SETUP, start_writer=lambda row: StartWriter(row.model),
                           repair_writer=lambda row: AnswersThenRaises(row, calls),
                           root=root, log=logged.append)
            self.assertEqual(logged[-1], "ended by an error; 4 LM requests, 4 answers stored, "
                                         "0 transport failures")
            path = h.repair_path(RUN, PLAN.rows[1], 1, root)
            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(stored["complete"])
            [call] = stored["calls"]
            self.assertEqual(call["answer"], A)
            self.assertTrue(call["harness_error"].startswith("LayoutMismatch: "))
            document = h.summary(RUN, PLAN, SETUP, root=root)     # reported before the resume
            sample = document["rows"][f"{GATED}/typed"]["samples"][0]
            self.assertEqual((sample["state"], sample["harness_errors"]),
                             ("incomplete", [{"call": 0, "error": call["harness_error"]}]))
            self.assertEqual(len(document["harness_errors"]), 1)
            self.assertIn("harness error: ", h.table(document))
            counts = run_mini(root, calls)                  # the resume
            self.assertEqual(calls.count((f"{GATED}/typed", 1)), 2)  # A once, then B
            self.assertEqual(counts, h.RunCounts(1 + 2 + 4 + 8, 15, 0))
            document = h.summary(RUN, PLAN, SETUP, root=root)
            sample = document["rows"][f"{GATED}/typed"]["samples"][0]
            self.assertEqual([r["verdict"] for r in sample["rounds"]],
                             ["committed", "committed"])
            self.assertEqual(sample["harness_errors"], [{"call": 0, "error": call["harness_error"]}])
            self.assertEqual(document["harness_errors"], [
                {"row": f"{GATED}/typed", "sample": 1, "call": 0,
                 "error": call["harness_error"]}])
            self.assertTrue(document["complete"])

    def test_a_transport_failure_is_kept_and_the_run_goes_on(self):
        FailsOnce.failed = []
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            calls: List[Tuple[str, int]] = []
            logged: List[str] = []
            counts = h.run_plan(RUN, PLAN, SETUP,
                                start_writer=lambda row: StartWriter(row.model),
                                repair_writer=lambda row: FailsOnce(row, calls),
                                root=root, log=logged.append)
            # 3 start + 2 gated typed + 3 failed attempts + 4 prose + 8 public_log.
            self.assertEqual(counts, h.RunCounts(20, 17, 1))
            self.assertTrue(any("control/typed s01: transport failure" in line
                                for line in logged))
            [failure] = json.loads((root / RUN / "repair" / "transport_failures.json")
                                   .read_text(encoding="utf-8"))
            self.assertEqual((failure["row"], failure["sample"]), ("control/typed", 1))
            [call] = failure["calls"]
            self.assertEqual((len(call["attempts"]), call["answer"], call["messages_sha256"]),
                             (3, None, None))
            self.assertFalse(h.repair_path(RUN, PLAN.rows[2], 1, root).exists())
            self.assertTrue(json.loads(h.repair_path(RUN, PLAN.rows[3], 1, root).read_text(
                encoding="utf-8"))["complete"])
            document = h.summary(RUN, PLAN, SETUP, root=root)
            self.assertEqual(document["missing"], [
                {"row": "control/typed", "sample": 1, "state": "missing"}])
            self.assertIsNone(document["paired"]["control"]["comparison"])
            self.assertEqual(run_mini(root, calls), h.RunCounts(2, 2, 0))     # asked again
            self.assertTrue(h.summary(RUN, PLAN, SETUP, root=root)["complete"])


class TestBudget(unittest.TestCase):
    """`--max-calls` counts LM requests; a call starts only with REQUESTS_PER_CALL (3) left and
    is charged its attempts (one each here)."""

    def test_the_budget_stops_and_the_run_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            calls: List[Tuple[str, int]] = []
            # Start: 1 + 2 requests (9 left); gated typed 2, control typed 2 (5 left); control
            # prose: 3 calls, then 2 left < 3: stop.
            counts = run_mini(root, calls, max_calls=12)
            self.assertEqual(counts, h.RunCounts(10, 10, 0))
            self.assertEqual(len(calls), 7)
            stored = json.loads((root / RUN / "repair" / "gemma4-31b-cloud" / "typed"
                                 / "s01.json").read_text(encoding="utf-8"))
            self.assertEqual(len(stored["calls"]), 2)
            self.assertTrue(stored["complete"])
            prose = json.loads((root / RUN / "repair" / "control" / "prose"
                                / "s01.json").read_text(encoding="utf-8"))
            self.assertEqual((len(prose["calls"]), prose["complete"]), (3, False))
            counts = run_mini(root, calls)
            self.assertEqual(counts, h.RunCounts(9, 9, 0))   # the rest, nothing twice
            self.assertEqual(len(calls), 16)

    def test_a_run_budget_counts_the_stored_requests(self):
        """A plan with a run budget (t10test2's kind): `run_plan` by default and `--live` give
        an invocation what is left after the stored requests; `--max-calls` only lowers it."""
        plan = dataclasses.replace(PLAN, max_calls=12)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, plan, SETUP, root=root)
            calls: List[Tuple[str, int]] = []

            def go(**kwargs: Any) -> h.RunCounts:
                return h.run_plan(RUN, plan, SETUP,
                                  start_writer=lambda row: StartWriter(row.model),
                                  repair_writer=lambda row: RepairWriter(row, calls), root=root,
                                  log=lambda s: None, **kwargs)
            self.assertEqual(go(), h.RunCounts(10, 10, 0))      # as max_calls=12 above
            self.assertEqual(h.stored_requests(RUN, plan, root), 10)
            self.assertEqual(go(), h.RunCounts(0, 0, 0))        # 2 left < 3: nothing asked
            seen: List[Any] = []
            with mock.patch.dict(os.environ, {"MAAOS_LIVE_LM": "1"}), \
                    mock.patch.object(h, "REPLIES", root), \
                    mock.patch.dict(h.PLANS, {RUN: plan}), \
                    mock.patch.dict(h.SETUPS, {plan.setup: SETUP}), \
                    mock.patch.object(t9_live, "versions", lambda: {"dspy": "x", "ollama": "y"}), \
                    mock.patch("builtins.print", lambda *a, **k: None), \
                    mock.patch.object(h, "run_plan", lambda *a, **k: seen.append(k["max_calls"])
                                      or h.RunCounts(0, 0, 0)):
                for argv in (["--live", RUN], ["--live", RUN, "--max-calls", "1"],
                             ["--live", RUN, "--max-calls", "50"]):
                    self.assertEqual(h.main(argv), 0)
            self.assertEqual(seen, [2, 1, 2])
            self.assertNotIn("dspy", sys.modules)

    def test_failed_requests_count_on_a_resume(self):
        """Review round 2: with the provider down for the repair rows, invocation 1 spends the
        whole run budget (15) on 3 start requests and four failed calls of 3 attempts; the
        resume finds nothing left. The run never exceeds its budget."""
        plan = dataclasses.replace(PLAN, max_calls=15)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, plan, SETUP, root=root)
            calls: List[Tuple[str, int]] = []
            first = h.run_plan(RUN, plan, SETUP,
                               start_writer=lambda row: StartWriter(row.model),
                               repair_writer=lambda row: Down(row, calls), root=root,
                               log=lambda s: None)
            self.assertEqual(first, h.RunCounts(15, 3, 4))
            self.assertEqual(h.stored_requests(RUN, plan, root), 15)
            second = h.run_plan(RUN, plan, SETUP,
                                start_writer=lambda row: StartWriter(row.model),
                                repair_writer=lambda row: RepairWriter(row, calls), root=root,
                                log=lambda s: None)
            self.assertEqual(second, h.RunCounts(0, 0, 0))
            self.assertLessEqual(first.requests + second.requests, plan.max_calls)

    def test_a_failure_then_its_retry_count_once_each(self):
        """A failed repair call (3 attempts) and its later answered retry are two records in two
        files; a failed start sample's calls stay in the start failures file and its resume is
        stored in the sample file. `stored_requests` equals the requests of all invocations."""
        FailsOnce.failed = []
        StartFailsOnce.failed = []
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            calls: List[Tuple[str, int]] = []
            used = []
            for _ in range(2):
                used.append(h.run_plan(
                    RUN, PLAN, SETUP, start_writer=lambda row: StartFailsOnce(row.model),
                    repair_writer=lambda row: FailsOnce(row, calls), root=root,
                    log=lambda s: None).requests)
                self.assertEqual(h.stored_requests(RUN, PLAN, root), sum(used))
            start_failures = json.loads((root / RUN / "gemma4-31b-cloud"
                                         / "transport_failures.json").read_text("utf-8"))
            self.assertEqual([(e["sample"], len(e["calls"])) for e in start_failures], [(2, 1)])
            self.assertTrue((root / RUN / "gemma4-31b-cloud" / "s02.json").exists())
            # 1 + 3 (start: s01, s02's failed call) + 2 + 3 + 4 + 8, then 2 (s02 asked again
            # from its first call) + 2 (control/typed again).
            self.assertEqual(used, [21, 4])

    def test_a_start_sample_needs_six_requests_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            h.prepare(RUN, PLAN, SETUP, root=root)
            self.assertEqual(run_mini(root, [], max_calls=5), h.RunCounts(0, 0, 0))
            # s01: 1 request; s02 (two calls, three requests each) needs 6, 5 are left.
            self.assertEqual(run_mini(root, [], max_calls=6), h.RunCounts(1, 1, 0))
            self.assertTrue((root / RUN / "gemma4-31b-cloud" / "s01.json").exists())
            self.assertFalse((root / RUN / "gemma4-31b-cloud" / "s02.json").exists())

    def test_a_call_is_charged_its_attempts(self):
        budget = h.Budget(7)
        budget.charge([{"attempts": [1, 2, 3], "answer": None},
                       {"attempts": [1, 2], "answer": "x"}])
        self.assertEqual(budget.counts(), h.RunCounts(5, 1, 1))
        with self.assertRaises(h.BudgetExhausted):
            budget.reserve()                                  # 2 left
        budget = h.Budget(3)
        budget.reserve()
        budget.charge([])                                     # no record: the reservation
        self.assertEqual(budget.left, 0)


class TestSignTest(unittest.TestCase):
    def document(self, typed: Any, public: Any, n: int = 8,
                 complete: Tuple[bool, bool, bool] = (True, True, True)) -> Dict[str, Any]:
        return {"rows": {
            f"s/{arm}": {"complete": c, "samples": [{"sample": i, "repaired": f(i)}
                                                    for i in range(1, n + 1)]}
            for arm, f, c in zip(rp.ARMS, (typed, lambda i: False, public), complete)}}

    def plan(self, n: int = 8) -> h.RunPlan:
        return h.RunPlan("wedge_incomplete", tuple(
            h.RepairRow("s", GATED, arm, tuple(range(1, n + 1)), "r") for arm in rp.ARMS))

    def test_hand_made(self):
        self.assertEqual(h.sign_test(0, 0), 1.0)
        self.assertEqual(h.sign_test(8, 0), 1 / 256)
        self.assertEqual(h.sign_test(5, 2), 29 / 128)
        self.assertEqual(h.sign_test(0, 3), 1.0)
        p = h.paired(self.document(lambda i: i <= 6, lambda i: i in (1, 7)),
                     self.plan())["s"]["comparison"]
        self.assertEqual((p["typed"], p["public_log"], p["typed_only"], p["public_log_only"]),
                         (6, 2, 5, 1))
        self.assertEqual((p["sign_test_p"], p["sign_test_p_exact"]), (7 / 64, "7/64"))

    def test_twenty_to_none_is_exact(self):
        p = h.paired(self.document(lambda i: True, lambda i: False, n=20),
                     self.plan(20))["s"]["comparison"]
        self.assertEqual(p["sign_test_p_exact"], "1/1048576")
        self.assertEqual(p["sign_test_p"], 2.0 ** -20)
        self.assertNotEqual(p["sign_test_p"], 1e-06)
        self.assertIn("9.5367431640625e-07", h.dumps({"p": p["sign_test_p"]}))
        self.assertEqual(h.fraction_text(h.sign_test_exact(0, 0)), "1/1")

    def test_no_comparison_while_a_row_is_incomplete(self):
        for complete in ((True, True, False), (True, False, True), (False, True, True)):
            entry = h.paired(self.document(lambda i: True, lambda i: False,
                                           complete=complete), self.plan())["s"]
            self.assertIsNone(entry["comparison"])
            self.assertIn("not every row of this start is complete", entry["reason"])


# ── the live repair writer on a fake framework ──────────────────────────────────────────────
class _FakeDspy:
    """The few names `tests.t9_live.LiveRepairWriter` uses, behaving as dspy 3.1.0's
    `Predict` -> `Adapter` -> `LM` path does for a str output field: format once, call the LM
    once, parse."""

    def __init__(self, completions: List[Any]) -> None:
        self.completions = completions
        self.stack: List[Dict[str, Any]] = []
        self.called: List[Dict[str, Any]] = []      # the kwargs of the LM of every call
        fake = self

        class Signature:
            instructions = ""

            @classmethod
            def with_instructions(cls, text: str) -> Any:
                return type(cls.__name__, (cls,), {"instructions": text})

        class Module:
            def __init__(self) -> None:
                pass

            def __call__(self, **kwargs: Any) -> Any:
                return self.forward(**kwargs)

        class Prediction:
            def __init__(self, **kwargs: Any) -> None:
                self.__dict__.update(kwargs)

        class Predict:
            def __init__(self, signature: Any) -> None:
                self.signature = signature

            def __call__(self, **inputs: Any) -> Any:
                ctx = fake.stack[-1]
                messages = ctx["adapter"].format(self.signature, [], inputs)
                [text] = ctx["lm"](messages=messages)
                return Prediction(**ctx["adapter"].parse(self.signature, text))

        class LM:
            def __init__(self, name: str, **kwargs: Any) -> None:
                self.name, self.kwargs, self.history = name, kwargs, []

            def copy(self, **kwargs: Any) -> Any:
                return LM(self.name, **dict(self.kwargs, **kwargs))

            def __call__(self, messages: Any) -> List[str]:
                fake.called.append(dict(self.kwargs))
                result = fake.completions.pop(0)
                if isinstance(result, Exception):
                    raise result
                after = False
                if isinstance(result, tuple):          # ("extra", text): a message is added
                    after = result[0] == "after"       # ("after", text): raises once answered
                    if not after:
                        messages = [{"role": "system", "content": "x"}] + list(messages)
                    result = result[1]
                self.history.append({"messages": messages,
                                     "outputs": [{"text": result, "reasoning_content": "hm"}],
                                     "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
                if after:
                    raise RuntimeError("after the answer")
                return [result]

        @contextlib.contextmanager
        def context(**kwargs: Any) -> Any:
            fake.stack.append(kwargs)
            try:
                yield
            finally:
                fake.stack.pop()

        self.Signature, self.Module, self.Predict, self.LM = Signature, Module, Predict, LM
        self.Adapter = object
        self.context = context

    @staticmethod
    def InputField(**_: Any) -> None:
        return None

    @staticmethod
    def OutputField(**_: Any) -> None:
        return None


def live_writer(fake: _FakeDspy) -> Any:
    with mock.patch.object(t9_live, "_dspy", lambda: fake):
        return t9_live.LiveRepairWriter(GATED)


class TestLiveRepairWriter(unittest.TestCase):
    def request(self) -> rp.RepairRequest:
        return rp.RepairRequest(rp.REPAIR_INSTRUCTIONS, "IFACE", "MODEL", rp.PUBLIC_LOG,
                                "EVID", "FIT", "")

    def test_messages_and_records(self):
        fake = _FakeDspy([A, "  ", B])
        writer = live_writer(fake)
        request = self.request()
        self.assertEqual(writer.complete(request, 3), A)
        revise = rp.RepairReviseRequest(request, A, "PROBS")
        self.assertEqual(writer.complete(revise, 3), "  ")        # the whole completion
        first, second = writer.records
        self.assertEqual(first.messages, rp.repair_messages_of(request))
        self.assertEqual(second.messages, rp.repair_messages_of(revise))
        self.assertEqual((first.kind, second.kind), ("repair", "repair_revise"))
        self.assertEqual(second.problems, "PROBS")
        self.assertEqual(first.request_sha256,
                         hashlib.sha256(request.key().encode("utf-8")).hexdigest())
        self.assertEqual(first.options, t9_live.repair_options())
        self.assertEqual((first.prompt_tokens, first.completion_tokens, first.thinking_chars),
                         (7, 3, 2))
        self.assertEqual(len(first.attempts), 1)
        self.assertEqual(fake.completions, [B])                  # one LM call per round
        self.assertIn("repair_messages_of", first.options["adapter"])
        self.assertIn("think: true", first.options["thinking"])

    def test_transport_retries_and_the_layout_check(self):
        fake = _FakeDspy([ConnectionError("down"), A])
        writer = live_writer(fake)
        self.assertEqual(writer.complete(self.request(), 1), A)
        self.assertEqual([a["error"] is None for a in writer.records[0].attempts],
                         [False, True])
        fake = _FakeDspy([ConnectionError("down")] * 3)
        writer = live_writer(fake)
        with self.assertRaises(t9_live.TransportError):
            writer.complete(self.request(), 1)
        fake = _FakeDspy([("extra", A)])
        writer = live_writer(fake)
        with self.assertRaises(t9_live.LayoutMismatch):
            writer.complete(self.request(), 1)

    def test_the_lm_options(self):
        fake = _FakeDspy([A, B])
        writer = live_writer(fake)
        base = {"api_base": "http://localhost:11434", "api_key": "ollama", "temperature": 0.7,
                "max_tokens": 32768, "cache": False, "num_retries": 0, "num_ctx": 65536,
                "reasoning_effort": "high"}
        self.assertEqual(writer.lm.name, f"ollama_chat/{GATED}")
        self.assertEqual(writer.lm.kwargs, base)
        writer.complete(self.request(), 7)
        writer.complete(self.request(), 12)
        self.assertEqual(fake.called, [dict(base, seed=7), dict(base, seed=12)])

    def test_the_reply_is_recorded_before_a_layout_error(self):
        fake = _FakeDspy([("extra", A)])
        writer = live_writer(fake)
        with self.assertRaises(t9_live.LayoutMismatch):
            writer.complete(self.request(), 1)
        [record] = writer.records
        self.assertEqual((record.raw_completion, record.answer), (A, A))
        self.assertEqual(record.messages[0], {"role": "system", "content": "x"})
        self.assertEqual(len(record.attempts), 1)
        # An exception after the LM answered is not retried: the reply is kept, then raised.
        fake = _FakeDspy([("after", A), B])
        writer = live_writer(fake)
        with self.assertRaises(t9_live.LayoutMismatch):
            writer.complete(self.request(), 1)
        [record] = writer.records
        self.assertEqual((record.raw_completion, record.answer), (A, A))
        self.assertEqual(fake.completions, [B])                  # no retry

    def test_refuses_without_the_opt_in(self):
        with mock.patch.dict(os.environ, {"MAAOS_LIVE_LM": "0"}):
            with self.assertRaises(t9_live.LiveDisabled):
                t9_live.build_repair_writer(GATED)
            with self.assertRaises(t9_live.LiveDisabled):
                t9_live.LiveRepairWriter(GATED)
        self.assertNotIn("dspy", sys.modules)

    def test_the_t9_options_are_unchanged(self):
        self.assertEqual(t9_live.options()["adapter"], t9_live.LAYOUTS["one_message"])
        self.assertEqual(sorted(t9_live.LAYOUTS), ["chat", "one_message"])
        self.assertEqual(t9_live.repair_options()["adapter"], t9_live.REPAIR_LAYOUT)
        self.assertEqual({k: v for k, v in t9_live.repair_options().items() if k != "adapter"},
                         {k: v for k, v in t9_live.options().items() if k != "adapter"})

    def test_the_harness_has_no_dspy_import(self):
        import ast
        for path in (h.__file__, __file__):
            tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
            names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                     for a in n.names}
            names |= {n.module.split(".")[0] for n in ast.walk(tree)
                      if isinstance(n, ast.ImportFrom) and n.module}
            self.assertNotIn("dspy", names)


class TestTrueStructureKey(unittest.TestCase):
    def test_the_true_document_is_the_true_structure(self):
        domain, problem = accepted(true_doc())
        data = SETUP.data()
        self.assertEqual(h._tables_key(domain, problem, data.evidence), h._true_key(SETUP))


if __name__ == "__main__":
    unittest.main()
