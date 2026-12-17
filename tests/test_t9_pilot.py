"""Thesis phase T9, subtask S2: the DSPy writer seam, the generation runs and the pilot on the
development domain CoopGrid-Jam-PO r2. ADR `docs/decisions/T9_GENERATION.md`, decisions 3, 8, 9
and 11.

- `tests/t9_live.py` has no dspy import statement and refuses to build a writer without
  MAAOS_LIVE_LM=1, before dspy is loaded.
- The committed pilot run `pilot1` replays with no LLM: the replay reproduces the committed
  `pilot.json` exactly, and every stored answer is the one the pipeline consumed.
- The stored write request of `pilot2` (the last pilot, ADR Amendment 3) equals the request
  built from the current sources: the prompt is frozen; every stored call of `pilot2` sent
  exactly `messages_of` of its request. `pilot1` keeps its own stored request and options.
- `messages_of` (the layout of Amendment 3): pilot1's request gives exactly `diag1`'s
  `one_message` prompt; a revise request gives three messages; no system message.
- The recorded-writer rebuild: a changed problems text makes the revise lookup miss.
- Opt-in (MAAOS_LIVE_LM=1): one live write call to the gated model.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import unittest
from typing import Any, Dict, List
from unittest import mock

from pomdp.generation import (
    ReviseRequest,
    messages_of,
    UnrecordedRequestError,
    WriteRequest,
    feedback_text,
)
from tests import t9_generation as harness
from tests import t9_live
from tests.t9_live import CallRecord

PILOT_RUN = "pilot1"
LAST_PILOT = "pilot2"
GATED = "gemma4:31b-cloud"
#: The options `pilot1` (and `diag1`) ran with, before Amendment 3.
PILOT1_OPTIONS = {"temperature": 0.7, "max_tokens": 16384, "num_ctx": 32768, "cache": False,
                  "num_retries": 0, "transport_retries": 2, "seed": "the sample number",
                  "adapter": "ChatAdapter(use_json_adapter_fallback=False)",
                  "thinking": "service default"}
#: The options `pilot2` ran with (Amendment 3, before thinking was switched on by Amendment 5).
PILOT2_OPTIONS = dict(PILOT1_OPTIONS, max_tokens=32768, num_ctx=65536,
                      adapter="OneMessageAdapter (tests/t9_live.py): pomdp.generation."
                              "messages_of, the whole completion is the answer")


def _module_scope(body: List[ast.stmt]) -> List[ast.AST]:
    """The statements executed on import: top level, and inside `if`, `try` and `with` blocks
    (not inside function or class bodies)."""
    out: List[ast.AST] = []
    for node in body:
        out.append(node)
        if isinstance(node, (ast.If, ast.For, ast.While)):
            out += _module_scope(node.body) + _module_scope(node.orelse)
        elif isinstance(node, ast.Try):
            out += _module_scope(node.body) + _module_scope(node.orelse)
            out += _module_scope(node.finalbody)
            for handler in node.handlers:
                out += _module_scope(handler.body)
        elif isinstance(node, ast.With):
            out += _module_scope(node.body)
    return out


def _roots(nodes: List[ast.AST]) -> set:
    found = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


class TestLiveSeamIsOptIn(unittest.TestCase):
    # `tests/t9_live.py` is exempt from the AST guard of `tests/test_p3_nl.py`; these two tests
    # pin what that guard no longer checks for it.
    def test_no_dspy_import_at_module_scope(self):
        tree = ast.parse(pathlib.Path(t9_live.__file__).read_text(encoding="utf-8"))
        self.assertNotIn("dspy", _roots(_module_scope(tree.body)))
        self.assertIn("dspy", _roots(list(ast.walk(tree))))      # the lazy import exists
        self.assertNotIn("dspy", sys.modules)

    def test_no_other_banned_name_anywhere(self):
        tree = ast.parse(pathlib.Path(t9_live.__file__).read_text(encoding="utf-8"))
        roots = _roots(list(ast.walk(tree)))
        for name in ("legacy", "model_layer", "box_push_v1_nl_live"):
            self.assertNotIn(name, roots)

    def test_refuses_without_the_opt_in(self):
        with mock.patch.dict(os.environ, {"MAAOS_LIVE_LM": "0"}):
            with self.assertRaises(t9_live.LiveDisabled):
                t9_live.build_writer(GATED)
            with self.assertRaises(t9_live.LiveDisabled):
                t9_live.versions()
        self.assertNotIn("dspy", sys.modules)

    def test_the_options_are_the_adr_options(self):
        o = t9_live.options()
        self.assertEqual((o["temperature"], o["max_tokens"], o["num_ctx"], o["cache"]),
                         (0.7, 32768, 65536, False))
        self.assertEqual((o["num_retries"], o["transport_retries"]), (0, 2))
        self.assertEqual(o["adapter"], t9_live.LAYOUTS["one_message"])
        # Amendment 5: thinking on for every model; the temperature is a parameter.
        self.assertEqual(o["thinking"], "on: reasoning_effort='high', sent to Ollama as "
                                        "think: true")
        self.assertEqual(t9_live.options(temperature=0.0)["temperature"], 0.0)
        self.assertEqual(dict(o, thinking="service default"), PILOT2_OPTIONS)
        self.assertIn("messages_of", o["adapter"])
        self.assertEqual(t9_live.options("chat")["adapter"], PILOT1_OPTIONS["adapter"])


# ── the committed pilot ─────────────────────────────────────────────────────────────────────
class TestPilotReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = harness.manifest(PILOT_RUN)
        cls.committed = json.loads(harness.PILOT.read_text(encoding="utf-8"))[PILOT_RUN]
        cls.summary = harness.summary(PILOT_RUN)

    def test_the_replay_reproduces_pilot_json(self):
        self.assertEqual(self.summary, self.committed)

    def test_every_stored_answer_is_the_one_the_pipeline_consumed(self):
        for model in self.manifest["models"]:
            stored = {s["sample"]: s for s in harness.stored_samples(PILOT_RUN, model)}
            replayed = harness.replay(PILOT_RUN, model)
            self.assertEqual([g.sample for g in replayed], sorted(stored))
            for g in replayed:
                data = stored[g.sample]
                self.assertEqual([r.answer for r in g.rounds],
                                 [c["answer"] for c in data["calls"]], (model, g.sample))
                self.assertEqual([r.answer for r in g.rounds],
                                 [r["answer"] for r in data["rounds"]], (model, g.sample))
                self.assertEqual([list(r.problems) for r in g.rounds],
                                 [r["problems"] for r in data["rounds"]], (model, g.sample))
                self.assertEqual(g.verdict, data["verdict"])

    def test_pilot1_keeps_its_own_request(self):
        stored = harness.load_request(PILOT_RUN)
        self.assertEqual(self.manifest["hashes"], harness.part_hashes(stored))
        self.assertEqual(self.manifest["domain"], "jam")
        current = harness.SETUPS["jam"].request()
        self.assertNotEqual(stored.instructions, current.instructions)     # Amendment 3
        self.assertEqual((stored.example_interface, stored.example_model, stored.interface,
                          stored.description),
                         (current.example_interface, current.example_model, current.interface,
                          current.description))

    def test_the_manifest(self):
        m = self.manifest
        self.assertEqual(m["options"], PILOT1_OPTIONS)
        self.assertEqual(set(m["versions"]), {"dspy", "ollama"})
        self.assertEqual(m["versions"]["dspy"], "3.1.0")
        self.assertIn(GATED, m["models"])


# ── the layout (Amendment 3) and the last pilot ─────────────────────────────────────────────
class TestLayout(unittest.TestCase):
    def test_pilot1_request_gives_the_one_message_prompt_of_diag1(self):
        from tests import t9_diagnostic
        prompts = json.loads((t9_diagnostic.ROOT / "prompts.json").read_text(encoding="utf-8"))
        request = harness.load_request(PILOT_RUN)
        self.assertEqual(messages_of(request), prompts["one_message"])
        self.assertEqual(t9_diagnostic.one_message(request), prompts["one_message"])

    def test_write_and_revise_forms(self):
        request = harness.SETUPS["jam"].request()
        [user] = messages_of(request)
        self.assertEqual(user["role"], "user")
        blocks = user["content"].split("\n\n")
        self.assertEqual(blocks[0], request.instructions.split("\n\n")[0])
        self.assertTrue(user["content"].startswith(request.instructions + "\n\n"
                                                   "EXAMPLE INTERFACE (a different domain)\n"
                                                   + request.example_interface + "\n\n"))
        self.assertTrue(user["content"].endswith("\n\nENVIRONMENT DESCRIPTION\n"
                                                 + request.description))
        self.assertIn("\n\nINTERFACE\n" + request.interface + "\n\n", user["content"])
        self.assertIn("\n\nEXAMPLE MODEL (written for the example's INTERFACE)\n"
                      + request.example_model + "\n\n", user["content"])
        revise = messages_of(ReviseRequest(request, "previous", "- problem"))
        self.assertEqual(revise, [user, {"role": "assistant", "content": "previous"},
                                  {"role": "user", "content": "- problem"}])
        self.assertNotIn("system", {m["role"] for m in revise})


class TestLastPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = harness.manifest(LAST_PILOT)

    def test_the_prompt_is_frozen(self):
        request = harness.SETUPS["jam"].request()
        self.assertEqual(harness.load_request(LAST_PILOT), request)
        self.assertEqual(self.manifest["hashes"], harness.part_hashes(request))
        self.assertEqual(self.manifest["domain"], "jam")
        self.assertEqual(self.manifest["options"], PILOT2_OPTIONS)

    def test_the_test_run_request_is_the_amendment_3_prompt_on_the_wedge(self):
        from pomdp.generation import interface_of, render
        pilot = harness.load_request(LAST_PILOT)
        wedge = harness.SETUPS["wedge"]
        expected = WriteRequest(
            instructions=pilot.instructions, example_interface=pilot.example_interface,
            example_model=pilot.example_model,
            interface=render(interface_of(wedge.domain(), wedge.problem)),
            description=(harness.STIMULI / "description_wedge.md").read_text(encoding="utf-8"))
        self.assertEqual(wedge.request(), expected)

    def test_every_call_sent_messages_of_its_request(self):
        store = json.loads((harness.run_dir(LAST_PILOT) / "messages.json").read_text(
            encoding="utf-8"))
        request = harness.load_request(LAST_PILOT)
        calls = 0
        for model in self.manifest["models"]:
            for data in harness.stored_samples(LAST_PILOT, model):
                previous = None
                for call in data["calls"]:
                    if call["kind"] == "write":
                        r = request
                    else:
                        assert previous is not None
                        r = ReviseRequest(request, previous, call["problems"])
                    self.assertEqual(store[call["messages_sha256"]], messages_of(r),
                                     (model, data["sample"], call["kind"]))
                    previous = call["answer"]
                    calls += 1
        self.assertGreaterEqual(calls, 20)

    def test_the_replay_reproduces_pilot_json(self):
        committed = json.loads(harness.PILOT.read_text(encoding="utf-8"))[LAST_PILOT]
        self.assertEqual(harness.summary(LAST_PILOT), committed)


# ── the test-domain run: the plan, prepare, run, replay (no LLM, temporary directories) ─────
class TestTestRunPlan(unittest.TestCase):
    def test_the_plan_is_decision_8(self):
        self.assertEqual(harness.TEST_RUN, "test1")
        self.assertEqual(harness.plan_canonical(), [
            {"row": "gemma4:31b-cloud", "model": "gemma4:31b-cloud",
             "samples": list(range(1, 21)), "temperature": 0.7, "role": "gated"},
            {"row": "gemma4:31b-cloud@t0", "model": "gemma4:31b-cloud", "samples": [42],
             "temperature": 0.0, "role": "temperature 0, seed 42; reported"},
            {"row": "kimi-k3:cloud", "model": "kimi-k3:cloud", "samples": list(range(1, 21)),
             "temperature": 0.7, "role": "stronger; reported"},
            {"row": "gemma4:e4b", "model": "gemma4:e4b", "samples": list(range(1, 11)),
             "temperature": 0.7, "role": "small (local); reported"}])
        self.assertEqual(harness.model_slug(harness.TEMPERATURE_ZERO_ROW), "gemma4-31b-cloud-t0")
        self.assertEqual(harness.GATED, GATED)

    def test_the_cli_refuses_models_and_samples_on_the_test_domain(self):
        with mock.patch("builtins.print"), self.assertRaises(SystemExit):
            harness.main(["--live", "wedge", "--run", "x", "--test-domain-run", "--models",
                          GATED])
        with mock.patch("builtins.print"), self.assertRaises(SystemExit):
            harness.main(["--live", "wedge", "--run", "x", "--test-domain-run", "--samples",
                          "3"])
        with mock.patch("builtins.print"), self.assertRaises(SystemExit):
            harness.main(["--prepare", "wedge", "--run", "x", "--models", GATED])

    def test_the_size_plan_is_amendment_7(self):
        self.assertEqual(harness.SIZE_RUN, "test1b")
        self.assertEqual(harness.plan_canonical(harness.SIZE_PLAN), [
            {"row": "gemma4:12b", "model": "gemma4:12b", "samples": list(range(1, 11)),
             "temperature": 0.7, "role": "size row; reported"},
            {"row": "gemma4:26b", "model": "gemma4:26b", "samples": list(range(1, 11)),
             "temperature": 0.7, "role": "size row; reported"}])
        self.assertEqual([r.num_ctx for r in harness.SIZE_PLAN], [65536, 65536])
        self.assertNotIn(GATED, [r.row for r in harness.SIZE_PLAN])
        self.assertEqual(harness.PLANS, {"test1": harness.TEST_PLAN,
                                         "test1b": harness.SIZE_PLAN})
        self.assertIs(harness.plan_of("test1"), harness.TEST_PLAN)
        self.assertIs(harness.plan_of("test1b"), harness.SIZE_PLAN)
        with self.assertRaises(SystemExit):
            harness.plan_of("test2")

    def test_test1s_committed_manifest_still_equals_the_sources(self):
        m = harness.manifest(harness.TEST_RUN)
        self.assertEqual(m["plan"], harness.plan_canonical(harness.TEST_PLAN))
        self.assertTrue(all("num_ctx" not in r for r in m["plan"]))
        harness.check_prepared(harness.TEST_RUN, harness.SETUPS["wedge"],
                               harness.plan_of(harness.TEST_RUN),
                               options_of=harness._plan_options)

    def test_a_rows_num_ctx(self):
        row = harness.PlanRow("m:x", "m:x", (1,), 0.7, "r")
        self.assertEqual(row.num_ctx, t9_live.NUM_CTX)
        self.assertNotIn("num_ctx", row.canonical())           # the default stays implicit
        small = dataclasses.replace(row, num_ctx=32768)
        self.assertEqual(small.canonical()["num_ctx"], 32768)
        self.assertEqual(harness._plan_options(small)["num_ctx"], 32768)
        self.assertEqual(harness._plan_options(row)["num_ctx"], 65536)
        self.assertEqual(harness._plan_options(row), t9_live.options())
        with mock.patch.object(t9_live, "build_writer") as build:
            harness._plan_writer(small)
        build.assert_called_once_with("m:x", temperature=0.7, num_ctx=32768)

    def test_a_run_name_with_no_plan_is_refused(self):
        with mock.patch("builtins.print"), self.assertRaises(SystemExit):
            harness.main(["--prepare", "wedge", "--run", "test2"])
        with mock.patch("builtins.print"), self.assertRaises(SystemExit):
            harness.main(["--live", "wedge", "--run", "test2", "--test-domain-run"])


def _options_of(row: Any) -> Dict[str, Any]:
    return t9_live.options(temperature=row.temperature)


class TestTestRunOffline(unittest.TestCase):
    """A fake test run built offline: every row answers with the true wedge structure as the
    LLM would write it (`tests.t9_curves.written`), through the pipeline's `run_live`."""

    def run_fake(self, root: pathlib.Path) -> List[Any]:
        from tests.t9_curves import stand_in_documents
        answer = json.dumps(stand_in_documents()["true"])
        made: List[Any] = []

        def factory(row: Any) -> Any:
            writer = _Writer(row.model, {"write": answer, "revise": answer})
            made.append(writer)
            return writer

        harness.prepare("t", harness.SETUPS["wedge"], harness.TEST_PLAN,
                        options_of=_options_of, versions={"dspy": "x", "ollama": "y"},
                        root=root)
        harness.run_plan("t", harness.SETUPS["wedge"], harness.TEST_PLAN, factory,
                         options_of=_options_of, root=root, log=lambda s: None)
        return made

    def test_prepare_run_resume_and_candidate_sets(self):
        from tests import t9_curves
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            made = self.run_fake(root)
            self.assertEqual(sum(len(w.records) for w in made), 51)
            m = harness.manifest("t", root)
            self.assertEqual(m["models"], [r.row for r in harness.TEST_PLAN])
            self.assertEqual(m["options"]["gemma4:31b-cloud@t0"]["temperature"], 0.0)
            self.assertEqual(m["plan"], harness.plan_canonical())
            # Resume: nothing is asked again.
            again: List[_Writer] = []

            def asked_again(row: Any) -> _Writer:
                again.append(_Writer(row.model, {}))
                return again[-1]

            harness.run_plan("t", harness.SETUPS["wedge"], harness.TEST_PLAN, asked_again,
                             options_of=_options_of, root=root, log=lambda s: None)
            self.assertEqual(sum(len(w.records) for w in again), 0)
            # A prepared run with replies is not prepared again.
            with self.assertRaises(SystemExit):
                harness.prepare("t", harness.SETUPS["wedge"], harness.TEST_PLAN,
                                options_of=_options_of, versions={}, root=root)
            # The candidate sets: one per row; the gated set is its 20 samples only.
            sets = {s.name: s for s in t9_curves.llm_sets("t", root)}
            self.assertEqual(list(sets), [r.row for r in harness.TEST_PLAN])
            self.assertEqual([s.name for s in sets.values() if s.gated], [GATED])
            self.assertEqual(len(sets[GATED].samples), 20)
            self.assertEqual(len(sets[GATED].candidates), 20)
            self.assertEqual(sets["gemma4:31b-cloud@t0"].samples, ("gemma4-31b-cloud-t0-s42",))
            self.assertEqual((len(sets["kimi-k3:cloud"].samples),
                              len(sets["gemma4:e4b"].samples)), (20, 10))
            t0 = sets["gemma4:31b-cloud@t0"].candidates[0]
            self.assertEqual(t0.domain.model_version.label,
                             "coopgrid-wedge-po-gen-gemma4-31b-cloud-t0-s42")
            # The summary: no data check, no structure markers, no consistent count.
            s = harness.summary("t", root)
            row = s["models"][GATED]["samples"][0]
            self.assertNotIn("data_check", row)
            self.assertNotIn("markers", row)
            self.assertNotIn("consistent", s["models"][GATED]["totals"])
            self.assertEqual(s["models"][GATED]["totals"]["usable_after_revise"], 20)

    def test_a_changed_source_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            harness.prepare("t", harness.SETUPS["wedge"], harness.TEST_PLAN,
                            options_of=_options_of, versions={}, root=root)
            with self.assertRaises(SystemExit):       # other options than the prepared ones
                harness.check_prepared("t", harness.SETUPS["wedge"], harness.TEST_PLAN,
                                       options_of=lambda r: {}, root=root)
            with self.assertRaises(SystemExit):       # another plan
                harness.check_prepared("t", harness.SETUPS["wedge"], harness.TEST_PLAN[:1],
                                       options_of=_options_of, root=root)
            with self.assertRaises(SystemExit):       # not prepared
                harness.check_prepared("u", harness.SETUPS["wedge"], harness.TEST_PLAN,
                                       options_of=_options_of, root=root)


# ── the recorded-writer rebuild ─────────────────────────────────────────────────────────────
GOOD = {"domain": {}, "problem": {}}


class _Writer:
    """A test double that records calls the way `LiveWriter` does."""

    def __init__(self, model: str, answers: Dict[str, str]) -> None:
        self.model = model
        self.answers = answers
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        kind = "revise" if isinstance(request, ReviseRequest) else "write"
        answer = self.answers[kind]
        self.records.append(CallRecord(
            hashlib.sha256(request.key().encode("utf-8")).hexdigest(), kind, sample, self.model,
            {}, problems=request.problems if kind == "revise" else None,
            attempts=[{"attempt": 0, "seconds": 0.0, "error": None}],
            messages=[{"role": "user", "content": kind}], raw_completion=answer, answer=answer,
            thinking_chars=0, seconds=0.0, prompt_tokens=0, completion_tokens=0, cut=False))
        return answer


class TestRecordedRebuild(unittest.TestCase):
    def test_a_changed_problems_text_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            writer = _Writer("m:x", {"write": "not json", "revise": "still not json"})
            harness.run_live("t", harness.SETUPS["jam"], ["m:x"], [1], lambda m: writer,
                             live_options={}, versions={}, root=root, log=lambda s: None)
            stored = harness.stored_samples("t", "m:x", root)[0]
            self.assertEqual([c["kind"] for c in stored["calls"]], ["write", "revise"])
            self.assertTrue(all(c["messages_sha256"] for c in stored["calls"]))
            recorded = harness.recorded_writer("t", "m:x", root)
            request = harness.load_request("t", root)
            problems = stored["calls"][1]["problems"]
            self.assertEqual(problems, feedback_text(list(stored["rounds"][0]["problems"]),
                                                     interface=True))
            self.assertEqual(recorded.complete(ReviseRequest(request, "not json", problems), 1),
                             "still not json")
            with self.assertRaises(UnrecordedRequestError):
                recorded.complete(ReviseRequest(request, "not json", problems + " "), 1)
            replayed = harness.replay("t", "m:x", root)
            self.assertEqual([r.answer for r in replayed[0].rounds],
                             ["not json", "still not json"])
            # A recorded sample is never asked again.
            again = _Writer("m:x", {"write": "{}", "revise": "{}"})
            harness.run_live("t", harness.SETUPS["jam"], ["m:x"], [1], lambda m: again,
                             live_options={}, versions={}, root=root, log=lambda s: None)
            self.assertEqual(again.records, [])

    def test_only_a_transport_error_is_recorded_as_one(self):
        class Failing(_Writer):
            def __init__(self, error: Exception) -> None:
                super().__init__("m:x", {})
                self.error = error

            def complete(self, request: Any, sample: int, /) -> str:
                record = CallRecord("0" * 64, "write", sample, self.model, {},
                                    attempts=[{"attempt": 0, "seconds": 0.0, "error": "down"}],
                                    error="down")
                self.records.append(record)
                if isinstance(self.error, t9_live.TransportError):
                    raise t9_live.TransportError(record)
                raise self.error

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            down = Failing(t9_live.TransportError(CallRecord("0" * 64, "write", 1, "m:x", {})))
            harness.run_live("t", harness.SETUPS["jam"], ["m:x"], [1], lambda m: down,
                             live_options={}, versions={}, root=root, log=lambda s: None)
            failures = json.loads((root / "t" / "m-x" / "transport_failures.json").read_text(
                encoding="utf-8"))
            self.assertEqual([f["sample"] for f in failures], [1])
            self.assertEqual(harness.stored_samples("t", "m:x", root), [])
            with self.assertRaises(KeyError):
                harness.run_live("t", harness.SETUPS["jam"], ["m:x"], [2],
                                 lambda m: Failing(KeyError("a bug")), live_options={},
                                 versions={}, root=root, log=lambda s: None)

    def test_a_changed_prompt_needs_a_new_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            writer = _Writer("m:x", {"write": json.dumps(GOOD), "revise": "x"})
            harness.run_live("t", harness.SETUPS["jam"], ["m:x"], [1], lambda m: writer,
                             live_options={}, versions={}, root=root, log=lambda s: None)
            request_file = root / "t" / "request.json"
            data = json.loads(request_file.read_text(encoding="utf-8"))
            data["description"] += " "
            request_file.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(SystemExit):
                harness.run_live("t", harness.SETUPS["jam"], ["m:x"], [2], lambda m: writer,
                                 live_options={}, versions={}, root=root, log=lambda s: None)

    def test_the_wedge_run_refuses_without_the_flag(self):
        out: List[str] = []
        with mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            code = harness.main(["--live", "wedge", "--run", "x", "--models", GATED])
        self.assertEqual(code, 2)
        self.assertIn(harness.prompt_hash(harness.SETUPS["wedge"].request()), out[0])
        self.assertIn("refused", out[1])
        self.assertFalse((harness.REPLIES / "x").exists())


# ── the diagnostic run diag1 ────────────────────────────────────────────────────────────────
class TestDiagnostic(unittest.TestCase):
    def test_the_summary_is_recomputed_from_the_stored_answers(self):
        from tests import t9_diagnostic
        stored = json.loads((t9_diagnostic.ROOT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(t9_diagnostic.summary(), stored)
        self.assertEqual([a["totals"]["samples"] for a in stored["arms"].values()], [5] * 4)


# ── the diagnostic run diag2 (ADR T9 Amendment 5) ───────────────────────────────────────────
class TestDiag2Layout(unittest.TestCase):
    """The arms' texts and layouts, offline (no dspy)."""

    @classmethod
    def setUpClass(cls):
        from tests import t9_diagnostic
        cls.d = t9_diagnostic
        cls.request = harness.SETUPS["jam"].request()

    def test_the_block_is_the_adr_text(self):
        adr = (harness.REPO / "docs" / "decisions" / "T9_GENERATION.md").read_text(
            encoding="utf-8")
        section = adr[adr.index("### Amendment 5"):]
        block = section[section.index("```text\n") + len("```text\n"):]
        block = block[:block.index("```")].rstrip("\n")
        self.assertEqual(self.d.ANSWER_FORMAT, block)
        for heading in (self.d.SECOND_INTERFACE_HEADING, self.d.SECOND_DESCRIPTION_HEADING,
                        self.d.SECOND_MODEL_HEADING):
            self.assertIn(f"`{heading}`", section.replace("\n   ", " "))

    def test_the_demo_rule_gives_lift_24_and_it_passes_the_checker(self):
        from pomdp.generation import check_document, interface_of
        from shared.skill_ir import DomainIR, ProblemIR
        item = self.d.choose_demo(self.d.corpus())
        self.assertEqual(item["id"], "lift-24")
        model = item["model"]
        interface = interface_of(DomainIR.from_canonical(model["domain"]),
                                 ProblemIR.from_canonical(model["problem"]))
        self.assertEqual(check_document(model, interface), [])
        self.assertEqual(set(self.d.the_demo()), {"interface", "description", "model"})

    def test_think_is_messages_of(self):
        r = self.request
        rev = ReviseRequest(r, "previous", "- problem")
        self.assertEqual(self.d.diag2_messages(r, "think"), messages_of(r))
        self.assertEqual(self.d.diag2_messages(rev, "think"), messages_of(rev))

    def test_cot_adds_the_block_last(self):
        r = self.request
        [base] = messages_of(r)
        [cot] = self.d.diag2_messages(r, "cot")
        self.assertEqual(cot["content"], base["content"] + "\n\n" + self.d.ANSWER_FORMAT)
        rev = self.d.diag2_messages(ReviseRequest(r, "previous", "- problem"), "cot")
        self.assertEqual(rev, [cot, {"role": "assistant", "content": "previous"},
                               {"role": "user", "content": "- problem"}])

    def test_demo_adds_three_blocks_before_the_interface(self):
        r = self.request
        [base] = messages_of(r)
        [demo] = self.d.diag2_messages(r, "demo")
        parts = self.d.the_demo()
        added = "\n\n".join([self.d.SECOND_INTERFACE_HEADING + "\n" + parts["interface"],
                              self.d.SECOND_DESCRIPTION_HEADING + "\n" + parts["description"],
                              self.d.SECOND_MODEL_HEADING + "\n" + parts["model"]])
        cut = "\n\nINTERFACE\n" + r.interface
        self.assertEqual(demo["content"],
                         base["content"].replace(cut, "\n\n" + added + cut, 1))
        self.assertEqual(demo["content"].count(added), 1)

    def test_split_at_the_model_line(self):
        s = self.d.split_answer
        self.assertEqual(s('REASONING\nfirst\nMODEL\n{"a": 1}'),
                         {"reasoning": "first", "model": '{"a": 1}', "model_line": True})
        self.assertEqual(s('{"a": 1}'), {"reasoning": None, "model": '{"a": 1}',
                                         "model_line": False})
        # The word inside the reasoning, or a line that only starts with it, does not split.
        self.assertEqual(s('REASONING\nthe MODEL is\nMODEL:\nMODEL\n{}'),
                         {"reasoning": "the MODEL is\nMODEL:", "model": "{}",
                          "model_line": True})
        # The LAST such line counts.
        self.assertEqual(s("MODEL\nx\nMODEL\n{}")["model"], "{}")


class TestDiag2Stored(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import t9_diagnostic
        cls.d = t9_diagnostic

    def test_every_call_sent_its_arms_messages(self):
        calls = 0
        for arm in self.d.DIAG2_ARMS:
            run = self.d.diag2_run(arm)
            store = json.loads((harness.run_dir(run) / "messages.json").read_text(
                encoding="utf-8"))
            request = harness.load_request(run)
            self.assertEqual(request, harness.SETUPS["jam"].request())
            for data in harness.stored_samples(run, self.d.MODEL):
                previous = None
                for call in data["calls"]:
                    if call["kind"] == "write":
                        r: Any = request
                    else:
                        assert previous is not None
                        r = ReviseRequest(request, previous, call["problems"])
                    self.assertEqual(store[call["messages_sha256"]],
                                     self.d.diag2_messages(r, arm),
                                     (arm, data["sample"], call["kind"]))
                    self.assertEqual(call["options"], harness.manifest(run)["options"])
                    previous = call["answer"]
                    calls += 1
        self.assertGreaterEqual(calls, 30)

    def test_the_manifest(self):
        stored = json.loads((self.d.DIAG2_ROOT / "manifest.json").read_text(encoding="utf-8"))
        fixed = self.d.diag2_manifest()
        self.assertEqual({k: stored[k] for k in fixed}, fixed)
        self.assertIn("think: true", stored["options"]["think"]["thinking"])
        self.assertEqual(stored["options"]["cot"]["module"], "dspy.ChainOfThought")
        self.assertEqual(stored["options"]["demo"]["demo"], "lift-24")

    def test_the_replay_reproduces_summary_json(self):
        stored = json.loads((self.d.DIAG2_ROOT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(self.d.diag2_summary(), stored)
        self.assertEqual(list(stored["arms"]), list(self.d.DIAG2_ARMS))


# ── opt-in: one live call ───────────────────────────────────────────────────────────────────
@unittest.skipUnless(os.environ.get("MAAOS_LIVE_LM") == "1",
                     "live LM: set MAAOS_LIVE_LM=1 with a local, signed-in Ollama daemon")
class TestLiveWrite(unittest.TestCase):
    def test_one_write_call_to_the_gated_model(self):
        writer = t9_live.build_writer(GATED)
        request: WriteRequest = harness.SETUPS["jam"].request()
        answer = writer.complete(request, 99)
        self.assertTrue(answer.strip())
        self.assertEqual(len(writer.records), 1)
        self.assertEqual(len(writer.records[0].attempts), 1)


if __name__ == "__main__":
    unittest.main()
