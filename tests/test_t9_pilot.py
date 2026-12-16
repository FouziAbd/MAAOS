"""Thesis phase T9, subtask S2: the DSPy writer seam, the generation runs and the pilot on the
development domain CoopGrid-Jam-PO r2. ADR `docs/decisions/T9_GENERATION.md`, decisions 3, 8, 9
and 11.

- `tests/t9_live.py` has no dspy import statement and refuses to build a writer without
  MAAOS_LIVE_LM=1, before dspy is loaded.
- The committed pilot run `pilot1` replays with no LLM: the replay reproduces the committed
  `pilot.json` exactly, and every stored answer is the one the pipeline consumed.
- The stored write request of `pilot1` equals the request built from the current sources: the
  prompt is frozen.
- The recorded-writer rebuild: a changed problems text makes the revise lookup miss.
- Opt-in (MAAOS_LIVE_LM=1): one live write call to the gated model.
"""
from __future__ import annotations

import ast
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
    UnrecordedRequestError,
    WriteRequest,
    feedback_text,
)
from tests import t9_generation as harness
from tests import t9_live
from tests.t9_live import CallRecord

PILOT_RUN = "pilot1"
GATED = "gemma4:31b-cloud"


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
                         (0.7, 16384, 32768, False))
        self.assertEqual((o["num_retries"], o["transport_retries"]), (0, 2))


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

    def test_the_prompt_is_frozen(self):
        request = harness.SETUPS["jam"].request()
        self.assertEqual(harness.load_request(PILOT_RUN), request)
        self.assertEqual(self.manifest["hashes"], harness.part_hashes(request))
        self.assertEqual(self.manifest["domain"], "jam")

    def test_the_manifest(self):
        m = self.manifest
        self.assertEqual(m["options"], t9_live.options())
        self.assertEqual(set(m["versions"]), {"dspy", "ollama"})
        self.assertEqual(m["versions"]["dspy"], "3.1.0")
        self.assertIn(GATED, m["models"])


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
