"""T15, A.20: `tests.t15_diagnostics`, the metadata of the live requests. Every reply here is made up.

The default tests load no language-model library and open no connection. `MAAOS_T15_FULL=1` adds the
installed DSPy and LiteLLM in a process of their own, against a server of this test on 127.0.0.1; a
guard there refuses every other address.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import http.server
import importlib.util
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from unittest import mock

from pomdp.repair import RepairRequest, repair_prompt_hash
from tests import t9_live
from tests import t15_data as D
from tests import t15_diagnostics as X
from tests import t15_runs as R
from tests import test_t15_runs as W

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
#: What may not be in the file, wherever it comes from.
MARK = "PLANTED"
NOTHING = {**{name: None for name, *_ in X.TAKEN}, "thinking length": None}
#: One attempt of a made-up provider: the raw reply that is seen, and how the attempt ends.
Attempt = Tuple[Optional[str], Optional[BaseException]]


def setUpModule() -> None:
    W.setUpModule()                                       # its guard of the closed sets, its accounts


def reply(message: Any = None, **fields: Any) -> str:
    return json.dumps({"message": {"content": f"{MARK} answer"} if message is None else message,
                       **fields})


def request(n: Any = 0) -> RepairRequest:
    return RepairRequest(f"{MARK} i", "n", "m", "a", "e", "f", str(n))


class Failed(RuntimeError):
    """The error of a call whose attempts all failed."""


class Speaker:
    """A stand-in for the binding: it tells the diary of its attempts in the order in which the two
    libraries do. `plan` has the attempts of each call."""

    def __init__(self, diary: X.Diary, plan: Sequence[Sequence[Attempt]]) -> None:
        self.diary, self.plan, self.records = diary, list(plan), []         # type: ignore[var-annotated]

    def complete(self, given: Any, sample: int, /) -> str:
        self.records.append((given, sample))
        for text, error in self.plan.pop(0):
            self.diary.begin()
            if text is not None:
                self.diary.reply(text)
            if error is not None and not isinstance(error, Exception):
                self.diary.end(interrupted=True)
                raise error
            self.diary.end(error)
            if error is None:
                return f"answer {len(self.records)}"
        raise Failed("every attempt failed")


class Lost(ConnectionError):
    """An error of the client library, which has a number of its own."""
    status_code = 500


GOOD: Attempt = (reply(model="m"), None)
LOST: Attempt = (None, Lost(f"{MARK} https://someone:key@example.org"))


class Case(unittest.TestCase):

    def setUp(self) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-diagnostics-")
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.path = self.root / "diagnostics" / "requests.jsonl"

    def observed(self, *plan: Sequence[Attempt], path: Optional[Path] = None) -> X.Observed:
        diary = X.Diary(path or self.path, 3)
        self.addCleanup(diary.close)
        return X.Observed(Speaker(diary, plan), diary)

    def lines(self) -> List[Json]:
        return [json.loads(line) for line in self.path.read_text().splitlines()]


class TestWhatAReplySays(unittest.TestCase):

    def test_a_full_block(self) -> None:
        said = X.stated(json.dumps({
            "model": "m:cloud", "remote_model": "m", "created_at": "2026-12-27T20:00:00Z", "done": True,
            "done_reason": "length", "prompt_eval_count": 7, "eval_count": 0, "model_version": "v2",
            "reasoning_tokens": 3, "cost": 0.0125, "eval_duration": 12_345,
            "message": {"role": "assistant", "content": "c", "thinking": "añ€"}}))
        self.assertEqual(said, {
            "model": "m:cloud", "remote model": "m", "created at": "2026-12-27T20:00:00Z",
            "done reason": "length", "input tokens": 7, "output tokens": 0, "version": "v2",
            "reasoning tokens": 3, "cost": 0.0125, "thinking length": 3,
            "fields": ["cost", "created_at", "done", "done_reason", "eval_count", "eval_duration",
                       "message", "message.content", "message.role", "message.thinking", "model",
                       "model_version", "prompt_eval_count", "reasoning_tokens", "remote_model"]})

    def test_a_sparse_and_an_empty_block(self) -> None:
        self.assertEqual(X.stated(reply({"content": ""}, eval_count=0)), {
            **NOTHING, "output tokens": 0, "fields": ["eval_count", "message", "message.content"]})
        self.assertEqual(X.stated("{}"), {**NOTHING, "fields": []})

    def test_a_reply_that_is_no_object(self) -> None:
        """Nothing is known of it, its fields included."""
        for text in ("", "<html>", "{", "[1]", "null", "7", '"model"', "[" * 200_000, None, 7,
                     b'{"model": "m"}', {"model": "m"}):
            with self.subTest(str(text)[:20]):
                self.assertEqual(X.stated(text), {**NOTHING, "fields": None})

    def test_a_value_of_another_type_is_no_value(self) -> None:
        texts, counts = (None, 7, True, ["m"], {}), (None, True, False, -1, 1.0, "7", [7], {})
        amounts = (None, True, -0.5, "0.5", [1], float("nan"), float("inf"))
        for name, given, kind in X.TAKEN:
            wrong = {X._text: texts, X._count: counts, X._amount: amounts}[kind]
            for value in wrong:
                with self.subTest(name, value=value):
                    said = X.stated(json.dumps({given: value}))
                    self.assertEqual(said, {**NOTHING, "fields": [given]})
            for value in {X._text: ("", "x"), X._count: (0, 5), X._amount: (0, 0.0, 2, 0.5)}[kind]:
                with self.subTest(name, value=value):
                    self.assertEqual(X.stated(json.dumps({given: value}))[name], value)

    def test_the_length_of_the_thinking(self) -> None:
        """An empty one has the length 0, and one that is not there has none. A thinking inside of the
        answer did not come apart from it."""
        for message, length in (({"thinking": ""}, 0), ({"thinking": "ab"}, 2), ({"content": "x"}, None),
                                ({"thinking": None}, None), ({"thinking": ["ab"]}, None), ("ab", None),
                                ({"content": "<think>ab</think>"}, None), ([], None)):
            with self.subTest(str(message)):
                said = X.stated(json.dumps({"thinking": "abc", "message": message}))
                self.assertEqual(said["thinking length"], length)

    def test_nothing_is_derived(self) -> None:
        """Other names of the same things give their names and no value."""
        said = X.stated(json.dumps({
            "usage": {"completion_tokens_details": {"reasoning_tokens": 4}}, "version": "0.1",
            "prompt_tokens": 1, "completion_tokens": 2, "finish_reason": "stop", "created": 5,
            "total_cost": 1, "message": {"reasoning_content": "abc"}}))
        self.assertEqual({k: v for k, v in said.items() if k != "fields"}, NOTHING)
        self.assertIn("total_cost", said["fields"])

    def test_a_name_that_can_be_a_text(self) -> None:
        said = X.stated(json.dumps({f"{MARK} is a text": 1, "x" * 65: 2, "\ud800": 3, "a": 4}))
        self.assertEqual(said["fields"], ["a", "another name"])


class TestTheStatus(unittest.TestCase):

    def test_only_that_of_a_reply(self) -> None:
        """The number of the library's own error is not one that the provider sent."""
        client = type("HTTPStatusError", (Exception,), {"__module__": "httpx"})
        masked = type("Masked", (client,), {"__module__": "somewhere"})
        for kind in (client, masked):
            cause, own = kind(), RuntimeError()
            cause.response = types.SimpleNamespace(status_code=503)        # type: ignore[attr-defined]
            own.status_code, own.__context__ = 500, cause                  # type: ignore[attr-defined]
            self.assertEqual((X.http_status(own), X.http_status(cause)), (503, 503))
        own.__context__ = ConnectionError()
        self.assertIsNone(X.http_status(own))
        own.__context__.__context__ = own                 # in a circle
        self.assertIsNone(X.http_status(own))
        self.assertIsNone(X.http_status(None))


class TestTheFile(Case):

    def test_one_answered_request(self) -> None:
        x = self.observed([GOOD])
        self.assertFalse(self.path.parent.exists())       # nothing before the first request
        self.assertEqual(x.complete(request(), 4), "answer 1")
        opened, begin, end = self.lines()
        sha, now = repair_prompt_hash(request()), re.compile(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00").fullmatch
        self.assertTrue(now(opened.pop("at")) and now(begin.pop("began")) and now(end.pop("ended")))
        self.assertEqual(opened, {"event": "opened", "format": X.FORMAT, "opening": 1,
                                  "code": D.sha256(Path(X.__file__).read_bytes())})
        self.assertEqual(begin, {"event": "begin", "id": f"4/{sha}/1/0", "request": sha, "unit": 4,
                                 "call": 1, "attempt": 0})
        self.assertGreaterEqual(end.pop("seconds"), 0)
        self.assertEqual(end, {
            "event": "end", "id": f"4/{sha}/1/0", "status": "answered", "error": None,
            "http status": None, "attempts allowed": 3, "another follows": False, "provider": {
                **NOTHING, "model": "m", "fields": ["message", "message.content", "model"]}})
        for line in self.path.read_bytes().splitlines():
            self.assertEqual(line, DUMPED(json.loads(line)))

    def test_attempts_that_fail(self) -> None:
        """Failed, failed, answered; then three that fail."""
        x = self.observed([LOST, (reply(eval_count=2), ValueError()), GOOD], [LOST, LOST, LOST])
        x.complete(request(1), 0)
        with self.assertRaises(Failed):
            x.complete(request(2), 0)
        ends = [line for line in self.lines() if line["event"] == "end"]
        self.assertEqual(
            [(e["status"], e["error"], e["another follows"]) for e in ends],
            [("failed", "Lost", True), ("failed", "ValueError", True),
             ("answered", None, False), ("failed", "Lost", True),
             ("failed", "Lost", True), ("failed", "Lost", False)])
        self.assertEqual({e["http status"] for e in ends}, {None})
        self.assertIsNone(ends[0]["provider"])            # no reply was seen
        self.assertEqual(ends[1]["provider"]["output tokens"], 2)
        self.assertIsNone(ends[3]["provider"])            # the reply before it is not its own

    def test_the_numbers_go_on_after_a_restart(self) -> None:
        """The calls of a request are counted over the file, each request and unit for itself."""
        x = self.observed([GOOD], [LOST, GOOD], [GOOD], [GOOD])
        for n, unit in ((1, 0), (1, 0), (1, 5), (2, 0)):
            x.complete(request(n), unit)
        x.close()
        before = self.path.read_bytes()
        x = self.observed([GOOD], [GOOD])
        x.complete(request(1), 0)
        x.complete(request(3), 0)
        self.assertTrue(self.path.read_bytes().startswith(before))
        found = X.read(self.path)
        self.assertEqual([(a["unit"], a["call"], a["attempt"]) for a in found["attempts"]], [
            (0, 1, 0), (0, 2, 0), (0, 2, 1), (5, 1, 0), (0, 1, 0), (0, 3, 0), (0, 1, 0)])
        self.assertEqual(len({a["id"] for a in found["attempts"]}), 7)
        self.assertEqual([o["opening"] for o in found["openings"]], [1, 2])

    def test_an_interruption_that_python_sees(self) -> None:
        x = self.observed([(None, W.Cut())])
        with self.assertRaises(W.Cut):
            x.complete(request(), 0)
        end = self.lines()[-1]
        self.assertEqual((end["status"], end["error"], end["another follows"], end["provider"]),
                         ("interrupted", None, False, None))

    def test_a_kill_between_the_two_lines_and_after_them(self) -> None:
        """A real process each time. The first line was on the disk before the request; the next
        process adds to what is there."""
        child = ("import sys, time; from pathlib import Path; from tests import t15_diagnostics as X\n"
                 "from pomdp.repair import RepairRequest\n"
                 "class Stand:\n"
                 "    def complete(self, request, sample, /):\n"
                 "        diary.begin()\n"
                 "        if sys.argv[2] == 'after':\n"
                 "            diary.reply('{\"eval_count\": 0}'); diary.end()\n"
                 "        print('now', flush=True); time.sleep(600)\n"
                 "diary = X.Diary(Path(sys.argv[1]), 3)\n"
                 "X.Observed(Stand(), diary).complete(RepairRequest(*'inmaef', sys.argv[2]), 0)\n")
        for when, status, tokens in (("between", "interrupted", None), ("after", "answered", 0)):
            with self.subTest(when):
                path = self.root / when / "requests.jsonl"
                with subprocess.Popen([sys.executable, "-B", "-c", child, str(path), when], cwd=D.ROOT,
                                      stdout=subprocess.PIPE) as process:
                    assert process.stdout is not None
                    self.assertEqual(process.stdout.readline(), b"now\n")
                    process.send_signal(signal.SIGKILL)
                self.assertEqual(process.returncode, -signal.SIGKILL)
                before = path.read_bytes()
                self.observed([GOOD], path=path).complete(RepairRequest(*"inmaef", when), 0)
                self.assertTrue(path.read_bytes().startswith(before))
                one, two = X.read(path)["attempts"]
                self.assertEqual((one["status"], (one.get("provider") or {}).get("output tokens")),
                                 (status, tokens))
                self.assertEqual((one["ended"] is None, two["status"], one["call"], two["call"]),
                                 (status == "interrupted", "answered", 1, 2))
                self.assertNotEqual(one["id"], two["id"])

    def test_a_line_that_was_cut(self) -> None:
        """At every byte of a first and of a second line. The old bytes stay, the next line begins
        after them, and nothing whole is lost."""
        x = self.observed([GOOD], [GOOD])
        x.complete(request(1), 0)
        x.complete(request(2), 0)
        x.close()
        whole = self.path.read_bytes().splitlines(keepends=True)
        for lines in (4, 5):
            start, last = b"".join(whole[:lines - 1]), whole[lines - 1]
            for n in {*range(0, len(last), 7), 1, len(last) - 2, len(last) - 1}:
                with self.subTest(lines=lines, bytes=n):
                    self.path.write_bytes(start + last[:n])
                    self.observed([GOOD]).complete(request(1), 0)
                    self.assertTrue(self.path.read_bytes().startswith(start + last[:n]))
                    found = X.read(self.path)
                    self.assertEqual(found["cut lines"], 0 < n < len(last) - 1)
                    self.assertEqual([o["opening"] for o in found["openings"]], [1, 2])
                    ids = [a["id"] for a in found["attempts"]]
                    self.assertEqual(len(set(ids)), len(ids))
                    self.assertEqual([a["call"] for a in found["attempts"]], [
                        1, *[1] * (lines == 5 or n == len(last) - 1), 2])


def DUMPED(line: Json) -> bytes:
    return json.dumps(line, sort_keys=True, separators=(",", ":")).encode("ascii")


class TestItNeverStopsARequest(Case):

    def passes(self, x: X.Observed) -> str:
        """An answer, a call that fails and an interruption come through; gives the error stream."""
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            self.assertEqual(x.complete(request(1), 0), "answer 1")
            with self.assertRaisesRegex(Failed, "every attempt failed"):
                x.complete(request(2), 0)
            with self.assertRaises(W.Cut):
                x.complete(request(3), 0)
        self.assertEqual(len(x.records), 3)
        return said.getvalue()

    PLAN = [LOST, GOOD], [LOST, LOST, LOST], [(None, W.Cut())]

    def test_a_path_that_cannot_be_opened(self) -> None:
        (self.root / "file").write_bytes(b"")
        (self.root / "folder").mkdir()
        os.mkfifo(self.root / "pipe")
        (self.root / "full").symlink_to("/dev/full")
        for path in (self.root / "file" / "x", self.root / "folder", self.root / "pipe",
                     self.root / "full", Path("/proc/none/x"), Path("a\0b")):
            with self.subTest(path.name):
                said = self.passes(self.observed(*self.PLAN, path=path))
                self.assertEqual(said.count("the diagnostic file of the requests ends here"), 1)
                self.assertNotIn(MARK, said)

    def test_a_write_that_fails(self) -> None:
        """At every write, with an error and with half of a line. The lines before it stay, and the
        next process goes on after them."""
        real = os.write
        for at in range(13):
            for half in (False, True):
                with self.subTest(at=at, half=half):
                    path, count = self.root / f"{at}-{half}" / "requests.jsonl", [0]

                    def write(file: int, data: bytes) -> int:
                        count[0] += 1
                        if count[0] <= at:
                            return real(file, data)
                        if half and count[0] == at + 1:
                            return real(file, data[:len(data) // 2])
                        raise OSError(28, f"{MARK} no space")
                    x = self.observed(*self.PLAN, path=path)
                    with mock.patch.object(X.os, "write", write):
                        said = self.passes(x)
                    self.assertEqual(said.count("OSError ENOSPC"), 1)
                    self.assertEqual(count[0], at + 1)     # off is off
                    found = X._lines(path.read_bytes())
                    self.assertEqual((len(found[0]), found[1]), (at, half))
                    self.observed([GOOD], path=path).complete(request(1), 0)
                    self.assertEqual(X.read(path)["cut lines"], half)

    def test_any_error_of_its_own(self) -> None:
        for target, name in ((X, "stated"), (X, "repair_prompt_hash"), (X, "http_status"),
                             (X.json, "dumps"), (X.time, "monotonic")):
            with self.subTest(name):
                x = self.observed(*self.PLAN, path=self.root / name)
                with mock.patch.object(target, name, side_effect=MemoryError(MARK)):
                    said = self.passes(x)
                self.assertEqual((said.count("MemoryError"), said.count(MARK)), (1, 0))

    def test_without_an_error_stream(self) -> None:
        closed, out = io.StringIO(), io.StringIO()
        closed.close()
        for stream in (None, closed):
            x = self.observed([GOOD], path=self.root)
            with mock.patch.object(sys, "stderr", stream), contextlib.redirect_stdout(out):
                self.assertEqual(x.complete(request(), 0), "answer 1")
        self.assertEqual(out.getvalue(), "")              # which is for what the command says

    def test_it_passes_the_same_things_on(self) -> None:
        """The very objects, in both directions."""
        given, answer, error, records = request(), "x" * 50, Failed("x"), [object()]
        writer = mock.Mock(spec=["complete", "records"], records=records)
        writer.complete.side_effect = [answer, error]
        x = X.Observed(writer, X.Diary(self.path, 3))
        self.addCleanup(x.close)
        self.assertIs(x.complete(given, 9), answer)
        with self.assertRaises(Failed) as caught:
            x.complete(given, 9)
        self.assertIs(caught.exception, error)
        self.assertIs(x.records, records)
        self.assertEqual([c.args for c in writer.complete.call_args_list], [(given, 9)] * 2)
        self.assertIs(writer.complete.call_args.args[0], given)


# ── the two libraries, played ───────────────────────────────────────────────────────────────
@contextlib.contextmanager
def played_libraries() -> Iterator[Any]:
    """LiteLLM as far as the observer touches it."""
    root = types.ModuleType("litellm")
    logger = types.ModuleType("litellm.integrations.custom_logger")
    logger.CustomLogger = type("CustomLogger", (), {})                     # type: ignore[attr-defined]
    root.input_callback = ["theirs"]                                       # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {
            "litellm": root, "litellm.integrations": types.ModuleType("litellm.integrations"),
            "litellm.integrations.custom_logger": logger}):
        yield root


class PlayedLM:
    """An LM of DSPy as the binding uses it: each attempt has a deep copy."""

    def __init__(self) -> None:
        self.callbacks: List[Any] = []


class PlayedWriter:
    def __init__(self, library: Any) -> None:
        self.library, self.lm, self.records = library, PlayedLM(), [0]

    def complete(self, given: Any, sample: int, /) -> str:
        for lost in (True, False):
            lm = copy.deepcopy(self.lm)
            for c in lm.callbacks:
                c.on_lm_start(call_id="1", instance=lm, inputs={"messages": MARK})
            for c in self.library.input_callback:
                if not lost and not isinstance(c, str):
                    c.log_post_api_call(kwargs={
                        "api_key": MARK, "messages": [MARK], "original_response": reply(eval_count=0)},
                        response_obj=None, start_time=None, end_time=None)
            for c in lm.callbacks:
                c.on_lm_end(call_id="1", outputs=None if lost else ["x"],
                            exception=ConnectionError(MARK) if lost else None)
        return "answer"


class TestTheObservers(Case):

    def test_they_come_and_go(self) -> None:
        with played_libraries() as library:
            writer = PlayedWriter(library)
            with X.Observed(writer, X.Diary(self.path, 3)) as x:
                self.assertEqual(x.complete(request(), 0), "answer")
                self.assertEqual((len(library.input_callback), len(writer.lm.callbacks)), (2, 1))
            self.assertEqual((library.input_callback, writer.lm.callbacks), (["theirs"], []))
            before = self.path.read_bytes()
            self.assertEqual(writer.complete(request(), 0), "answer")      # alone again
            self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual([(a["status"], a["attempt"], a["provider"] and a["provider"]["output tokens"])
                          for a in X.read(self.path)["attempts"]],
                         [("failed", 0, None), ("answered", 1, 0)])
        self.assertNotIn(MARK.encode(), before)

    def test_a_library_that_is_another_one(self) -> None:
        """Without what the observer needs the request is made as without it."""
        for broken in ("input_callback", "callbacks"):
            with self.subTest(broken), played_libraries() as library:
                writer, said = PlayedWriter(library), io.StringIO()
                complete = mock.Mock(return_value="answer")
                writer.complete = complete                                 # type: ignore[method-assign]
                delattr(library if broken == "input_callback" else writer.lm, broken)
                with contextlib.redirect_stderr(said), \
                        X.Observed(writer, X.Diary(self.path, 3)) as x:
                    self.assertEqual(x.complete(request(), 0), "answer")
                self.assertEqual(said.getvalue().count("AttributeError"), 1)
                self.assertEqual(getattr(library, "input_callback", ["theirs"]), ["theirs"])
                self.assertFalse(self.path.exists())


# ── the live pass with it, without it and with a broken one ─────────────────────────────────
class Telling(W.Provider):
    """The stand-in of `tests.test_t15_runs`, which tells the diary of each attempt."""
    diary: X.Diary

    def _answer(self, given: Any, sample: int) -> str:
        self.diary.begin()
        try:
            text = super()._answer(given, sample)
        except t9_live.TransportError:
            for n in range(R.CYCLE):
                if n:
                    self.diary.begin()
                self.diary.end(ConnectionError(MARK))
            raise
        except BaseException:
            self.diary.end(interrupted=True)
            raise
        self.diary.reply(reply({"content": text, "thinking": f"{MARK} thinking"}, model=MARK.lower(),
                               prompt_eval_count=7, unknown=f"{MARK} value"))
        self.diary.end()
        return text


class TestTheLivePass(Case):

    def new(self, name: str, live: bool = True) -> R.Run:
        return R.Run(self.root / name, self.protocol, R.qmdp(), live=live)

    def passed(self, name: str, path: Optional[Path], cut_at: int = -1) -> None:
        """A pass whose first request never has an answer, with a diary at the path or without one.
        With `cut_at` the process dies at this call and another one goes on."""
        clock, lost = W.Clock(), []                       # type: ignore[var-annotated]

        def say(given: Any, n: int) -> Any:
            if n == cut_at and not restarted:
                raise W.Cut
            asked = stand.samples[-1], repair_prompt_hash(given)
            lost[:] = lost or [asked]
            return None if asked in lost else W.repaired(given)
        for restarted in (False, True) if cut_at >= 0 else (False,):
            stand = W.Provider(say) if path is None else Telling(say)
            writer: Any = stand
            if path is not None:
                stand.diary = X.Diary(path, R.CYCLE)                       # type: ignore[attr-defined]
                writer = X.Observed(stand, stand.diary)                    # type: ignore[attr-defined]
                self.addCleanup(writer.close)
            with self.assertRaises(W.Cut) if cut_at >= 0 and not restarted else contextlib.nullcontext():
                R.collect(self.new(f"{name}-work"), R.Live(self.root / f"{name}-live"), writer, {},
                          clock=clock, sleep=clock.sleep)

    def test_the_evidence_is_the_same(self) -> None:
        """Byte for byte: the live folder, the parts of the pass and the raw files of its replay; and
        again when the pass was cut. The file has every attempt of the ledger under its number."""
        (self.root / "file").write_bytes(b"")
        for kind, arms, cut_at in (("cut", (("L",), ("L",)), 2), ("whole", (("L", "H1"),), -1)):
            self.protocol = W.small(arms)
            paths = {"without": None, "with": self.root / f"{kind}.jsonl",
                     "broken": self.root / "file" / "x"}
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                for name, path in paths.items():
                    self.passed(f"{kind}-{name}", path, cut_at)
            self.assertEqual(said.getvalue().count("ends here"), 1 + (kind == "cut"))
            live = {name: W.files(self.root / f"{kind}-{name}-live") for name in paths}
            self.assertGreaterEqual(len(live["without"]), 3)
            for name in ("with", "broken"):
                self.assertEqual(live[name], live["without"])
                for part in ("parts", "blobs", "cache"):
                    self.assertEqual(*(W.files(self.root / f"{kind}-{n}-work" / part)
                                       for n in (name, "without")))
            path = self.root / f"{kind}.jsonl"
            ledger = R.Live(self.root / f"{kind}-with-live").read(
                self.new("x").sha256, W.CODE, False)[0]
            attempts = X.read(path)["attempts"]
            for key, cycles in ledger.cycles.items():
                for cycle in cycles:
                    mine = [a for a in attempts if (a["unit"], a["request"]) == key
                            and a["call"] == cycle["cycle"]]
                    self.assertEqual([a["attempt"] for a in mine],
                                     [0] if cycle["interrupted"] else [a["attempt"] for a in cycle["log"]])
                    self.assertEqual(mine[-1]["status"], "answered" if cycle["ok"] else
                                     "interrupted" if cycle["interrupted"] else "failed")
            self.assertEqual(sum(c["interrupted"] for cs in ledger.cycles.values() for c in cs),
                             kind == "cut")
            self.assertNotIn(MARK.encode(), path.read_bytes())
            self.assertIn(b'"thinking length":16', path.read_bytes())
        for name in ("without", "with"):
            R.replay(self.new(name, live=False), R.Live(self.root / f"whole-{name}-live"))
        self.assertEqual(*(W.files(self.root / name / "raw") for name in ("without", "with")))

    def test_the_command_attaches_it(self) -> None:
        """`_collect` itself, with what opens a registered set out of the way: the file is in the
        folder of the pass, is closed at the end, and the live folder is the one without it."""
        self.protocol = W.small((("L",),))
        collect, writer, opened = R.collect, Telling(W.repaired), []       # type: ignore[var-annotated]

        def diary(*given: Any) -> X.Diary:
            writer.diary = X.Diary(*given)
            opened.append(writer.diary)
            return writer.diary

        def alone(run: R.Run, live: R.Live, binding: Any, versions: Any, *, authorization: Any,
                  **how: Any) -> Json:
            self.assertIsInstance(binding, X.Observed)
            self.assertFalse((self.root / "out" / "diagnostics").exists())
            return collect(run, live, binding, versions, **how)
        given = argparse.Namespace(out=self.root / "out", set=D.DEVELOPMENT, approval="x", meanwhile=None,
                                   workers=0, team=4)
        module = types.SimpleNamespace(Observed=X.Observed, Diary=diary)
        with mock.patch.multiple(
                R, _registered=lambda *_: (None, b""), _protocol=lambda *_: self.protocol,
                permit_live=lambda *_: {}, live_of=lambda *_: R.Live(self.root / "live"), collect=alone), \
                mock.patch.multiple(t9_live, build_repair_writer=lambda model: writer,
                                    versions=lambda: {}), \
                mock.patch("tests.t15_diagnostics", module):
            said = R._collect(given, R.qmdp(), mock.Mock())
        found = X.read(self.root / "out" / "diagnostics" / "requests.jsonl")
        self.assertEqual(len(found["attempts"]), said["provider attempts"])
        self.assertGreater(said["provider attempts"], 0)
        self.assertEqual([(d.attempts, d.off, d._file) for d in opened], [(R.CYCLE, True, None)])
        plain = R.Live(self.root / "plain")
        collect(self.new("plain-work"), plain, W.Provider(W.repaired), {})
        self.assertEqual(W.files(self.root / "live"), W.files(plain.folder))


class TestNobodyReadsIt(unittest.TestCase):

    def test_who_names_it(self) -> None:
        """The command of the live pass, which does not name the reader, and the benchmark, whose live
        pass with invented answers checks this file. No program that evaluates or verifies a run."""
        name, root = "t15_diagnostics", D.ROOT
        there = {p.relative_to(root).as_posix() for files in (
            "tests/*.py", "pomdp/**/*.py", "shared/**/*.py", "runtime/**/*.py", "domains/**/*.py",
            "app/**/*.py", "kit/**/*.py") for p in root.glob(files) if name in p.read_text("utf-8")}
        self.assertEqual(there, {"tests/test_t15_diagnostics.py", "tests/t15_runs.py",
                                 "tests/t15_benchmark.py"})
        text = (root / "tests" / "t15_runs.py").read_text("utf-8")
        begin = text.index("\ndef _collect(")
        inside = text[begin:text.index("\ndef ", begin + 1)]
        self.assertEqual(text.count(name), inside.count(name))
        self.assertEqual(set(re.findall(rf"{name}\.(\w+)", text)), {"Observed", "Diary"})

    def test_what_it_loads(self) -> None:
        """The standard library and the hash of a request: neither the harness nor a library of a
        language model, before a binding that has loaded one is given to it."""
        tree = ast.parse(Path(X.__file__).read_text("utf-8"))

        def named(nodes: Iterable[ast.AST]) -> Set[str]:
            found = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names} | {
                str(n.module) for n in nodes if isinstance(n, ast.ImportFrom)}
            return {n for n in found if n.partition(".")[0] not in sys.stdlib_module_names}
        self.assertEqual(named(tree.body), {"pomdp.repair"})
        self.assertEqual(named(list(ast.walk(tree))), {
            "pomdp.repair", "litellm", "litellm.integrations.custom_logger"})


# ── the installed libraries, against a server of this test ──────────────────────────────────
FULL_REPLY = {"model": "said-by-the-server", "created_at": "2026-12-27T20:00:00Z", "done": True,
              "done_reason": "length", "prompt_eval_count": 5, "eval_count": 0,
              "message": {"role": "assistant", "content": f"{MARK} answer", "thinking": "hmm"}}
SPARSE_REPLY = {"message": {"role": "assistant", "content": f"{MARK} answer"}}
#: By the call: what the server does with each attempt. None: it cuts the connection.
SERVED: Dict[str, List[Optional[Tuple[int, str]]]] = {
    "full": [(200, json.dumps(FULL_REPLY))], "sparse": [(200, json.dumps(SPARSE_REPLY))],
    "errors": [(500, f'{{"error": "{MARK}"}}'), (429, "slow"), (200, json.dumps(FULL_REPLY))],
    "cut": [None, None, None], "no message": [(200, "{}"), (200, "<html>"), (200, json.dumps(FULL_REPLY))]}


def play(place: str) -> None:
    """In a process of its own: the real binding with the real libraries, first without the observer
    and then with it. No address but that of the server here can be reached."""
    from tests import t9_live as binding
    sent: List[Any] = []
    refused: List[Any] = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            sent.append([self.path, sorted(self.headers.items()), body.decode()])
            served = plan.pop(0) if self.path == "/api/chat" else (200, "{}")
            if served is None:
                self.connection.shutdown(socket.SHUT_RDWR)
                self.close_connection = True
                return
            self.send_response(served[0])
            self.send_header("Content-Length", str(len(served[1].encode())))
            self.end_headers()
            self.wfile.write(served[1].encode())

        def log_message(self, *_: Any) -> None:
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    here = server.server_address[:2]

    def guarded(real: Callable[..., Any]) -> Callable[..., Any]:
        def connect(self: socket.socket, address: Any) -> Any:
            if address != here:
                refused.append(str(address))
                raise OSError("another address")
            return real(self, address)
        return connect
    look_up: Callable[..., Any] = socket.getaddrinfo

    def looked_up(host: Any, *given: Any, **named: Any) -> Any:
        if host != here[0]:
            refused.append(str(host))
            raise OSError("another name")
        return look_up(host, *given, **named)
    os.environ["OLLAMA_API_BASE"] = f"http://127.0.0.1:{here[1]}"          # where LiteLLM asks for a model
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = []
    with mock.patch.object(socket.socket, "connect", guarded(socket.socket.connect)), \
            mock.patch.object(socket.socket, "connect_ex", guarded(socket.socket.connect_ex)), \
            mock.patch.object(socket, "getaddrinfo", looked_up):
        for watched in (False, True):
            writer: Any = binding.build_repair_writer("asked-for", api_base=f"http://127.0.0.1:{here[1]}")
            if watched:
                writer = X.Observed(writer, X.Diary(Path(place) / "requests.jsonl", R.CYCLE))
            sent.clear()
            told: List[Any] = []
            for name, served in SERVED.items():
                plan = list(served)
                try:
                    told.append(writer.complete(request(name), 3))
                except binding.TransportError:
                    told.append(None)
                record = writer.records[-1]
                told.append([record.answer, record.prompt_tokens, record.completion_tokens,
                             record.finish_reason, [a["error"] for a in record.attempts], len(plan)])
            seen = -1
            while seen != len(sent):                      # a thread of LiteLLM still asks for the model
                seen = len(sent)
                time.sleep(0.5)
            out.append({"told": told, "sent": [x for x in sent if x[0] == "/api/chat"],
                        "others": sorted(x for x in sent if x[0] != "/api/chat")})
            if watched:
                writer.close()
    (Path(place) / "out.json").write_text(json.dumps({"passes": out, "refused": refused}))


@unittest.skipUnless(FULL and all(importlib.util.find_spec(n) for n in ("dspy", "litellm")),
                     "MAAOS_T15_FULL=1 with DSPy and LiteLLM: the real binding, a server of this test")
class TestTheRealLibraries(Case):

    def test_against_a_server_of_this_test(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith(("_proxy", "_api_key"))}
        library = importlib.util.find_spec("litellm")
        assert library is not None and library.origin is not None
        env.update({t9_live.LIVE_ENV: "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                    "DSPY_CACHEDIR": str(self.root / "cache"),
                    "TIKTOKEN_CACHE_DIR": str(  # its own copy, which it does not find by itself
                        Path(library.origin).parent / "litellm_core_utils" / "tokenizers")})
        subprocess.run([sys.executable, "-B", "-c", "import sys; from tests import test_t15_diagnostics as x\n"
                        "x.play(sys.argv[1])", str(self.root)], env=env, cwd=D.ROOT, check=True, timeout=300)
        out = json.loads((self.root / "out.json").read_text())
        without, with_ = out["passes"]
        self.assertEqual(out["refused"], [])
        self.assertEqual(with_, without)                  # every byte and header, in this order
        self.assertEqual(len(with_["sent"]), sum(map(len, SERVED.values())))
        self.assertEqual({path for path, *_ in with_["others"]}, {"/api/show"})
        found = X.read(self.root / "requests.jsonl")["attempts"]
        nothing = {**NOTHING, "fields": ["message", "message.content", "message.role"]}
        full = {**NOTHING, "model": "said-by-the-server", "created at": "2026-12-27T20:00:00Z",
                "done reason": "length", "input tokens": 5, "output tokens": 0, "thinking length": 3,
                "fields": sorted([*FULL_REPLY, *(f"message.{k}" for k in ("role", "content", "thinking"))])}
        by = [[a for a in found if a["request"] == repair_prompt_hash(request(name))] for name in SERVED]
        self.assertEqual([[(a["status"], a["http status"], a["another follows"], a["provider"]) for a in x]
                          for x in by], [
            [("answered", None, False, full)], [("answered", None, False, nothing)],
            [("failed", 500, True, None), ("failed", 429, True, None), ("answered", None, False, full)],
            [("failed", None, True, None), ("failed", None, True, None), ("failed", None, False, None)],
            [("failed", None, True, {**NOTHING, "fields": []}),
             ("failed", None, True, {**NOTHING, "fields": None}), ("answered", None, False, full)]])
        # the library has filled in what the sparse reply did not say
        sparse = with_["told"][3]
        self.assertTrue(sparse[1] > 0 and sparse[2] > 0 and sparse[3] == "stop")
        self.assertNotIn(MARK.encode(), (self.root / "requests.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
