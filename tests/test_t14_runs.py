"""T14 S3b: the runs, the stored answers and the protocol (`tests/t14_runs.py`; ADR T14, decision 5
and "Incomplete runs and the cap"; gate item 3).

Three things are tested by breaking them: the cap is never passed and an equal request is sent once;
what was sent is on the disk before the search goes on; the live path and the replay are one path.
The writers count what reaches them, apart from the code under test. Development data only: no test
opens a set of `tests.t14_data`, sets `MAAOS_LIVE_LM` or writes outside a temporary directory. The
report of T13's learner on a door model takes seconds, so the default run leaves it out on the door
domain; `MAAOS_T14_FULL=1` makes the larger stand-in with it.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import io
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from fractions import Fraction
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence
from unittest import mock

from pomdp import hybrid as H
from pomdp import patch as P
from pomdp import score as S
from pomdp.repair import RepairReviseRequest, repair_messages_of
from tests import t9_live
from tests import t13_data as D
from tests import t13_eval as E
from tests import t13_runs as T13
from tests import t14_data as X
from tests import t14_eval as T
from tests import t14_runs as R
from tests import test_t10_harness as T10
from tests.test_t14_proposals import as_text

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T14_FULL") == "1"
FACTS: Json = {"modules": {}, "versions": {}}
OPEN = R.Source(D.DEVELOPMENT, test_episodes=20)
RETRIES = t9_live.TRANSPORT_RETRIES
DATE = "2026-12-24"


def toy(cap: int = 200, starts: Sequence[str] = ("G8:R1:Nudge/outcome:vey(w,zel1)",
                                                 "G8:R3:Nudge:took:+:tusk(w)"),
        sizes: Sequence[int] = (20, 100), name: str = "toy") -> R.Plan:
    """A few rows of G8: a tenth of a second each."""
    return R.Plan(name, cap, ((R.GENERATED, OPEN),), tuple(R.Stage(f"size {n}", False, (
        R.Part(R.GENERATED, (8,), ((0, R.EVERY),), n, tuple(starts)),)) for n in sizes))


real_bench = R.bench_of
_BENCHES: Dict[Any, H.Bench] = {}
_episodes_of = functools.lru_cache(maxsize=None)(R.episodes_of)


def shared_bench(plan: R.Plan, row: R.Row, opened: Any) -> H.Bench:
    """One bench for a start on an evidence set in every plan. A bench holds memos of pure
    functions, and the tests here walk the same rows many times."""
    source = plan.source(row.set)
    key = source.data, source.domain, row.key
    if key not in _BENCHES:
        with mock.patch.object(R, "episodes_of", _episodes_of):
            _BENCHES[key] = real_bench(plan, row, opened)
    return _BENCHES[key]


class Counting(R.Scripted):
    """The scripted writer with its own account of what reached it."""

    def __init__(self, plan: R.Plan, seed: int = 0, kinds: Sequence[str] = R.Scripted.KINDS
                 ) -> None:
        super().__init__(R.oracle_of(plan), seed, kinds)
        self.made: List[Any] = []

    def complete(self, request: Any, sample: int, /) -> str:
        try:
            return super().complete(request, sample)
        finally:
            self.made.append(self.records[-1])

    @property
    def calls(self) -> int:
        return sum(len(r.attempts) for r in self.made)


class Acting(Counting):
    """At the requests that `acts` names (from 0) it does something else."""

    def __init__(self, plan: R.Plan, acts: Dict[int, Callable[[Any, Any], str]], **kwargs: Any
                 ) -> None:
        super().__init__(plan, **kwargs)
        self.acts = acts

    def complete(self, request: Any, sample: int, /) -> str:
        act = self.acts.get(len(self.made))
        if act is None:
            return super().complete(request, sample)
        self.requests.append((R.repair_prompt_hash(request), sample))
        record = t9_live.CallRecord(self.requests[-1][0], "repair", sample, "x", {})
        self.records.append(record)
        self.made.append(record)
        return act(record, request)


def Breaking(plan: R.Plan, at: int, act: Callable[[Any, Any], str], **kwargs: Any) -> Acting:
    return Acting(plan, {at: act}, **kwargs)


def attempt(record: Any, error: Optional[str] = None) -> None:
    record.attempts.append({"attempt": len(record.attempts), "seconds": 1.0, "error": error})


def transport(record: Any, request: Any, text: str = "ConnectionError: x") -> str:
    for _ in range(1 + RETRIES):
        attempt(record, text)
    raise t9_live.TransportError(record)


def raising(error: BaseException) -> Callable[[Any, Any], str]:
    def act(record: Any, request: Any) -> str:
        attempt(record, "half an answer")
        raise error
    return act


def layout(own: bool, text: str = "the program raised after the LM answered: x",
           answer: Optional[str] = "") -> Callable[[Any, Any], str]:
    def act(record: Any, request: Any) -> str:
        attempt(record, "x")
        record.messages = repair_messages_of(request) if own else [{"role": "user"}]
        record.answer = record.raw_completion = answer
        raise t9_live.LayoutMismatch(text)
    return act


#: What a file says of `ConnectionError: x`.
CLOSED = {"type": "ConnectionError", "kind": "connection", "status": None}


class InDirectory(unittest.TestCase):
    """A test in its own directory. It does not wait for the disk: that every line is synced has its
    own test."""

    def setUp(self) -> None:
        self.directory = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(R, "bench_of", shared_bench))
        self.enterContext(mock.patch.object(os, "fsync"))
        self.waited: List[float] = []

    @property
    def replies(self) -> pathlib.Path:
        return self.directory / R.REPLIES

    def run_plan(self, plan: R.Plan, writer: Any, run: str = "toy") -> None:
        R.make_run(self.replies, run, plan, frozenset(), writer, FACTS, wait=self.waited.append,
                   show=lambda text: None)

    def stored(self, run: str = "toy") -> R.Stored:
        return R.stored_run(run, lambda name: (self.directory / name).read_text(encoding="utf-8"))

    def replayed(self, plan: R.Plan, run: str = "toy") -> List[R.Replayed]:
        return R.replay(self.stored(run), plan, R.rows_of(plan, R.listed(plan, frozenset())),
                        frozenset(), 1)

    def lines(self, end: str, run: str = "toy") -> List[Json]:
        return R.lines_of((self.replies / f"{run}{end}").read_text(encoding="utf-8"))

    def check_files(self, plan: R.Plan, writer: Counting, run: str = "toy") -> List[R.Replayed]:
        """What holds after every run, however it ended: nothing was sent twice, the count is at
        least what was sent and at most the cap, every request that reached the writer is in the
        files, and the replay gives every row in every arm."""
        self.assertEqual(len(set(writer.requests)), len(writer.requests), "a request sent twice")
        sent = self.lines(R.SENT, run)
        self.assertEqual([(x["request_sha256"], x["sample"]) for x in sent], writer.requests)
        stored = self.stored(run)
        self.assertLessEqual(writer.calls, stored.calls)
        self.assertLessEqual(stored.calls, plan.cap)
        for x in self.lines(R.REPLY, run):
            for error in (x.get("error"), *(a["error"] for a in x["attempts"])):
                self.assertTrue(error is None or (set(error) == set(CLOSED)
                                                  and error["kind"] in R.ERROR_KINDS), error)
        replayed = self.replayed(plan, run)
        rows = R.rows_of(plan, R.listed(plan, frozenset()))
        self.assertEqual([(x.row, [run["arm"] for run in x.runs]) for x in replayed],
                         [(row, list(R.LLM_ARMS)) for row in rows])
        return replayed


# ── the cap ─────────────────────────────────────────────────────────────────────────────────
class TestTheCap(InDirectory):
    def test_every_cap_from_nothing_to_enough(self) -> None:
        """With every cap: at most that many calls, every request once, every row and arm in the
        files; what is not sent is stored with that reason, and the runs that need it are the
        incomplete ones."""
        whole = toy(sizes=(20,))
        writer = Counting(whole)
        self.run_plan(whole, writer, "whole")
        need, cut = self.stored("whole").calls, collections.Counter[str]()
        self.assertGreater(need, 8)
        for cap in range(need + RETRIES + 1):
            plan, run = toy(cap, sizes=(20,)), f"cap-{cap}"
            writer = Counting(plan)
            self.run_plan(plan, writer, run)
            replayed = self.check_files(plan, writer, run)
            stored = self.stored(run)
            self.assertTrue(stored.finished)
            self.assertEqual(writer.calls, stored.calls)
            self.assertLess(cap - stored.calls, 1 + RETRIES + (cap >= need + RETRIES) * cap)
            unsent = {(x["request_sha256"], x["sample"]) for x in stored.requests
                      if x["no answer"] == R.NOT_SENT}
            for found, (k, made) in itertools.product(replayed, enumerate(R.LLM_ARMS)):
                line = found.lines[k]
                needs = {(q, found.row.sample) for q in line["requests"]} & unsent
                self.assertEqual(bool(needs), line["incomplete"] == R.NOT_SENT, (cap, made))
            if not unsent:
                continue
            first = next(x for x in stored.requests if x["no answer"] == R.NOT_SENT)
            self.assertEqual((first["calls"], first["attempts"]), (0, []))
            cut[first["kind"]] += 1
            cut["a later arm"] += first["arm"] != "L"
            ends = [line["incomplete"] for x in stored.runs for line in [x]]
            done = [k for k, x in enumerate(ends) if x is None]
            cut["a run completes after it"] += bool(done) and done[-1] > ends.index(R.NOT_SENT)
        self.assertGreater(min(cut[k] for k in ("repair", "repair_revise", "a later arm",
                                                "a run completes after it")), 0, cut)

    def test_a_failed_request_is_not_asked_again(self) -> None:
        """Every request fails: the four arms share the one failure, which costs all its calls."""
        plan = toy(100, sizes=(20,))
        writer = Counting(plan, kinds=("transport",))
        self.run_plan(plan, writer)
        replayed = self.check_files(plan, writer)
        self.assertEqual(len(writer.requests), len(replayed))
        self.assertEqual(self.stored().calls, len(replayed) * (1 + RETRIES))
        self.assertEqual({x["incomplete"] for x in self.lines(R.RUNS)[:-1]}, {R.NO_TRANSPORT})
        for x in self.lines(R.REPLY):
            self.assertEqual([a["error"] for a in x["attempts"]], [CLOSED] * 3)
        for cap in range(1, 9):                          # the retries count against the cap
            plan = toy(cap)
            writer = Counting(plan, kinds=("transport",))
            self.run_plan(plan, writer, f"cap-{cap}")
            self.check_files(plan, writer, f"cap-{cap}")
            self.assertEqual(writer.calls, cap // 3 * 3)

    def test_one_cap_for_all_development_runs(self) -> None:
        """The calls of every stored development run count, a request in flight with its reserve."""
        cap, made = 14, 0
        for k in range(6):
            plan = toy(cap, name="development")
            writer = Counting(plan, seed=k)
            run = f"development_run-{k}"
            self.run_plan(plan, writer, run)
            self.check_files(plan, writer, run)
            made += writer.calls
            self.assertLessEqual(made, cap)
            self.assertEqual(sum(R.development_runs(self.replies).values()), made)
        self.assertGreater(made, cap - 1 - RETRIES)
        path = self.replies / f"development_run-0{R.REPLY}"
        text = path.read_text(encoding="utf-8")
        path.write_text(text[:-5], encoding="utf-8")              # the last line is torn
        last = json.loads(text.splitlines()[-1])
        self.assertEqual(R.development_runs(self.replies)["development_run-0"],
                         sum(json.loads(x)["calls"] for x in text.splitlines()[:-1])
                         + (1 + RETRIES if last["no answer"] != R.NOT_SENT else 0))

    def test_two_runs_do_not_write_at_a_time(self) -> None:
        with R.alone(self.replies), self.assertRaisesRegex(R.Refused, "another run"):
            self.run_plan(toy(), Counting(toy()))
        self.assertEqual(list(self.replies.iterdir()), [])


# ── failures ────────────────────────────────────────────────────────────────────────────────
class TestFailures(InDirectory):
    """At every request of a small plan, everything that can go wrong with it."""
    PLAN = toy(starts=("G8:R1:Nudge/outcome:vey(w,zel1)",), sizes=(20,))

    def requests(self) -> int:
        writer = Counting(self.PLAN, seed=39)
        self.run_plan(self.PLAN, writer, "whole")
        self.assertGreater(len(writer.requests), 4)
        kinds = {(x["kind"], x["arm"]) for x in self.lines(R.REPLY, "whole")}
        self.assertLessEqual({("repair", "L"), ("repair_revise", "L"), ("repair", "LS")}, kinds)
        return len(writer.requests)

    def test_what_stops_the_command(self) -> None:
        """An unknown error, an interrupt, messages that are not the request's, several LM calls in
        one round, an answer that is no text: the command stops, the request is stored with every
        call it may have made, and the replay gives the rest as incomplete."""
        acts = {"error": (raising(RuntimeError("x")), RuntimeError),
                "interrupt": (raising(KeyboardInterrupt()), KeyboardInterrupt),
                "foreign": (layout(False), t9_live.LayoutMismatch),
                "several": (layout(True, "2 LM calls in one round"), t9_live.LayoutMismatch),
                "none": (lambda record, request: attempt(record), TypeError)}
        n = self.requests()
        for name, at in (*(("error", k) for k in range(n)), *itertools.product(
                ("interrupt", "foreign", "several", "none"), (0, n - 1))):
            run, (act, error) = f"{name}-{at}", acts[name]
            writer = Breaking(self.PLAN, at, act, seed=39)
            with self.assertRaises(error):
                self.run_plan(self.PLAN, writer, run)
            replayed = self.check_files(self.PLAN, writer, run)
            stored, last = self.stored(run), self.lines(R.REPLY, run)[-1]
            self.assertEqual((stored.finished, last["number"]), (False, at + 1))
            self.assertEqual((last["answer"], last["no answer"], last["calls"]),
                             (None, R.STOPPED, 1 + RETRIES))
            self.assertTrue(last["error"])
            lines = [x for found in replayed for x in found.lines]
            self.assertEqual(lines[:len(stored.runs)], list(stored.runs))
            self.assertEqual(lines[len(stored.runs)]["incomplete"], R.STOPPED)

    def test_what_does_not_stop_it(self) -> None:
        """A transport error ends the runs that need the request. A reply behind an error of the
        binding is an answer when the messages were the request's own, an empty one included."""
        acts = {"transport": (transport, None), "empty": (layout(True), ""),
                "no text": (layout(True, answer=None), ""),
                "answer": (layout(True, answer='{"patches": []}'), '{"patches": []}'),
                "surrogate": (lambda record, request: attempt(record) or "I \ud800 do", "I ? do")}
        n = self.requests()
        for name, at in (*(("transport", k) for k in range(n)), ("empty", 0), ("empty", n - 1),
                         ("no text", 0), ("answer", 1), ("surrogate", 0), ("surrogate", n - 1)):
            run, (act, answer) = f"{name}-{at}", acts[name]
            writer = Breaking(self.PLAN, at, act, seed=39)
            self.run_plan(self.PLAN, writer, run)
            self.check_files(self.PLAN, writer, run)
            line = self.lines(R.REPLY, run)[at]
            self.assertTrue(self.stored(run).finished)
            self.assertEqual(line["answer"], answer)
            self.assertEqual(line["answer changed"], name == "surrogate")
            self.assertEqual(line["no answer"], R.NO_TRANSPORT if answer is None else None)
            self.assertEqual(line["calls"], 3 if answer is None else 1)
            self.assertEqual(bool(line["error"]), name != "surrogate")

    def test_a_crash_at_every_write(self) -> None:
        """The process dies before a line is written, in the middle of it, or after the last one:
        what reached the writer is on the disk, at most one request has no reply, and it counts
        with its reserve."""
        add, seen = R.Files.add, collections.Counter[str]()

        class Crash(Exception):
            pass

        def count(files: Any, end: str, line: Json) -> Json:
            seen[end] += 1
            return add(files, end, line)
        with mock.patch.object(R.Files, "add", count):
            self.requests()
        last = sum(seen.values()) - 1
        for at, how in (*((k, "torn") for k in range(last + 1)), *((k, "before") for k in range(3)),
                        (last, "after")):
            run, left = f"crash-{at}-{how}", [at]

            def dying(files: Any, end: str, line: Json) -> Json:
                left[0] -= 1
                if left[0] >= 0:
                    return add(files, end, line)
                if how == "after":
                    add(files, end, line)
                if how == "torn":
                    files._open[end].write(json.dumps(line)[:40])
                raise Crash
            writer = Counting(self.PLAN, seed=39)
            with mock.patch.object(R.Files, "add", dying), self.assertRaises(Crash):
                self.run_plan(self.PLAN, writer, run)
            sent = {x["number"]: x for x in self.lines(R.SENT, run)}
            replies = {x["number"]: x for x in self.lines(R.REPLY, run)}
            asked = [(x["request_sha256"], x["sample"]) for x in sent.values()]
            self.assertEqual(asked[:len(writer.requests)], writer.requests)
            self.assertLessEqual(len(asked) - len(writer.requests), 1)
            flying = [x for k, x in sent.items() if k not in replies]
            self.assertLessEqual(len(flying), 1)
            stored = self.stored(run)
            self.assertEqual(stored.calls, sum(x["calls"] for x in replies.values())
                             + (1 + RETRIES) * len(flying))
            self.assertLessEqual(writer.calls, stored.calls)
            self.assertEqual(stored.finished, how == "after")
            made = [x for found in self.replayed(self.PLAN, run) for x in found.lines]
            self.assertEqual(len(made), 4)
            if flying:
                self.assertEqual(stored.requests[-1]["no answer"], R.IN_FLIGHT)
                self.assertIn(R.IN_FLIGHT, {x["incomplete"] for x in made})

    def test_what_was_sent_is_on_the_disk_before_the_search_goes_on(self) -> None:
        """Read by another handle while the writer works: the request it has, the replies to all
        the earlier ones, and the runs that are complete."""
        test, synced = self, []

        class Reading(Counting):
            def complete(self, request: Any, sample: int, /) -> str:
                sent = test.lines(R.SENT)
                test.assertEqual([x["number"] for x in sent], list(range(1, len(self.made) + 2)))
                test.assertEqual((sent[-1]["request_sha256"], sent[-1]["sample"]),
                                 (R.repair_prompt_hash(request), sample))
                replies = test.lines(R.REPLY)
                test.assertEqual([x["answer"] for x in replies], [r.answer for r in self.made])
                made = {arm: k for k, arm in enumerate(R.LLM_ARMS)}[sent[-1]["arm"]]
                test.assertEqual(len(test.lines(R.RUNS)), made)
                test.assertEqual(len(synced), len(sent) + len(replies) + made)
                return super().complete(request, sample)
        with mock.patch.object(os, "fsync", side_effect=synced.append):
            self.run_plan(self.PLAN, Reading(self.PLAN, kinds=("candidate", "invalid")))
        self.assertGreater(len(self.lines(R.REPLY)), 3)

    def test_a_run_is_made_once(self) -> None:
        self.run_plan(self.PLAN, Counting(self.PLAN))
        before = {p.name: p.read_bytes() for p in self.replies.iterdir()}
        for name in (R.HEADER, R.SENT, R.REPLY, R.RUNS):
            others = [n for n in before if n != f"toy{name}"]
            for n in others:
                (self.replies / n).unlink()
            writer = Counting(self.PLAN)
            with self.assertRaisesRegex(R.Refused, "a run is made once"):
                self.run_plan(self.PLAN, writer)
            self.assertEqual(writer.requests, [])
            for n in before:
                (self.replies / n).write_bytes(before[n])
            with self.assertRaisesRegex(R.Refused, "exists"):
                R.check_absent(R.Place(self.directory, "small"), "toy")


# ── a provider that does not answer (Amendment 3) ───────────────────────────────────────────
class Patterned(Counting):
    """Its k-th request fails in transport where the pattern has a T; every other one, those after
    the pattern too, is answered."""

    def __init__(self, plan: R.Plan, pattern: str, answer: str = "candidate") -> None:
        super().__init__(plan)
        self.pattern, self.answered = pattern, answer

    def complete(self, request: Any, sample: int, /) -> str:
        failed = self.pattern[len(self.made):][:1] == "T"
        self.kinds = ("transport",) if failed else (self.answered,)
        return super().complete(request, sample)


class TestNoAnswerFromTheProvider(InDirectory):
    A, B, C = ("G8:R1:Nudge/outcome:vey(w,zel1)", "G8:R3:Nudge:took:+:tusk(w)",
               "G8:R3:Swap:shifted:+:vey(w,r)")

    def test_the_waits_of_the_live_binding(self) -> None:
        """`LiveRepairWriter.complete` itself, over T10's stand-in for dspy: before the second and
        the third attempt of a request, never after an answer, and in no measured second."""
        plan, no_repair = toy(starts=("G8:true",), sizes=(20,)), as_text([])
        down, after = ConnectionError("down"), ("after", no_repair)
        clock = [0.0]

        class Slow(List[Any]):
            def pop(self, k: Any = -1) -> Any:
                clock[0] += 2
                return super().pop(k)

        def wait(seconds: float) -> None:
            self.waited.append(seconds)
            clock[0] += seconds
        cases: Dict[str, Any] = {
            "ok": ([no_repair], []), "one failure": ([down, no_repair], [60]),
            "two failures": ([down, down, no_repair], [60, 600]),
            "three failures": ([down] * 3, [60, 600]), "after the answer": ([after], []),
            "a failure, then after the answer": ([down, after], [60])}
        for name, (completions, waits) in cases.items():
            self.waited.clear()
            n, fake = len(completions), T10._FakeDspy(Slow(completions))
            writer = T10.live_writer(fake)
            with mock.patch.object(t9_live, "time", types.SimpleNamespace(
                    time=lambda: clock[0])):
                R.make_run(self.replies, name, plan, frozenset(), writer, FACTS, wait=wait,
                           show=lambda text: None)
            [line] = self.lines(R.REPLY, name)
            self.assertEqual((self.waited, line["waits"]), (waits, waits), name)
            self.assertEqual([x["seed"] for x in fake.called], [8] * n)
            self.assertEqual([a["seconds"] for a in line["attempts"]], [2] * n)
            self.assertEqual((line["calls"], R.spent(line)), (n, 2 * n))
            self.assertEqual((line["answer"], line["no answer"]), (
                (None, R.NO_TRANSPORT) if name == "three failures" else (no_repair, None)))
            self.replayed(plan, name)
        self.assertEqual(R.WAITS, (60, 600))
        self.assertEqual(len(R.WAITS), RETRIES)

    def test_an_interrupted_wait(self) -> None:
        plan = toy(starts=("G8:true",), sizes=(20,))
        writer = T10.live_writer(T10._FakeDspy([ConnectionError("down")]))
        with self.assertRaises(KeyboardInterrupt):
            R.make_run(self.replies, "toy", plan, frozenset(), writer, FACTS,
                       wait=mock.Mock(side_effect=KeyboardInterrupt), show=lambda text: None)
        [line] = self.lines(R.REPLY)
        self.assertEqual((line["waits"], len(line["attempts"]), line["calls"], line["no answer"]),
                         ([60], 1, 1 + RETRIES, R.STOPPED))
        self.assertEqual(self.stored().stopped, R.STOPPED)

    def test_three_in_a_row_stop_the_run(self) -> None:
        """At the third and not before; an answer between them starts the count again, a request
        served from the store does not touch it."""
        plan = toy(starts=("G8:true", self.A, self.B, self.C))
        for pattern, sent in (("TTT", 3), ("TT.TTT", 6), ("T.TT.TTT", 8), (".TTT", 4), ("TT", None),
                              ("TT.TT.T", None)):
            writer, run = Patterned(plan, pattern), pattern.replace(".", "-")
            self.waited.clear()
            self.run_plan(plan, writer, run)
            replayed = self.check_files(plan, writer, run)
            stored, lines = self.stored(run), self.lines(R.REPLY, run)
            stops = R.OUTAGE if sent else None
            self.assertEqual((stored.finished, stored.stopped), (True, stops), pattern)
            self.assertEqual(self.lines(R.RUNS, run)[-1], {"finished": 8, "stopped": stops})
            self.assertEqual(len(writer.made), sent or len(lines))
            self.assertEqual(stored.calls, writer.calls)
            self.assertEqual(self.waited, [w for x in lines for w in x.get("waits", ())])
            for x in lines[:len(writer.made)]:
                self.assertEqual(x["waits"], [60, 600][:len(x["attempts"]) - 1])
            for x in lines[len(writer.made):]:
                self.assertEqual((x["no answer"], x["calls"], x["attempts"]),
                                 (R.NOT_ASKED, 0, []))
            unsent = {(x["request_sha256"], x["sample"]) for x in lines[len(writer.made):]}
            for found in replayed:
                for line in found.lines:
                    needs = {(q, found.row.sample) for q in line["requests"]} & unsent
                    self.assertEqual(bool(needs), line["incomplete"] == R.NOT_ASKED)
            self.assertEqual([x for found in replayed for x in found.lines], list(stored.runs))
            self.assertEqual(bool(unsent), sent is not None)

    def test_an_error_of_the_binding_is_no_failure_of_the_provider(self) -> None:
        """An exception after the LM answered: the request has its answer."""
        plan = toy(starts=("G8:true", self.A, self.B, self.C), sizes=(20,))
        writer = Acting(plan, dict.fromkeys(range(99), layout(True)))
        self.run_plan(plan, writer)
        self.check_files(plan, writer)
        self.assertGreater(len(writer.made), 3)
        self.assertEqual((self.stored().stopped, self.waited), (None, []))

    def test_a_stored_answer_between_two_failures(self) -> None:
        """The true model asks the same at both sizes: its second row is served from the store,
        between the second and the third failure."""
        plan = toy(starts=("G8:true", self.A, self.B))
        writer = Patterned(plan, ".TTT", "no repair")
        self.run_plan(plan, writer)
        true, _, _, again, *rest = self.check_files(plan, writer)
        self.assertEqual((true.row.size, again.row.size, again.row.start), (20, 100, "G8:true"))
        self.assertEqual([x["requests"] for x in again.lines], [x["requests"] for x in true.lines])
        self.assertEqual({x["incomplete"] for x in again.lines}, {None})
        self.assertEqual([{x["incomplete"] for x in found.lines} for found in rest],
                         [{R.NO_TRANSPORT}, {R.NOT_ASKED}])
        self.assertEqual((len(writer.made), self.stored().stopped), (4, R.OUTAGE))

    def test_the_cap_and_the_stop_have_their_own_reasons(self) -> None:
        plan = toy(8, starts=(self.A, self.B, self.C), sizes=(20,))
        writer = Patterned(plan, "TTT")                      # the third no longer fits
        self.run_plan(plan, writer, "cap")
        self.check_files(plan, writer, "cap")
        self.assertEqual((self.stored("cap").stopped, len(writer.made)), (None, 2))
        self.assertEqual([x["no answer"] for x in self.lines(R.REPLY, "cap")],
                         [R.NO_TRANSPORT] * 2 + [R.NOT_SENT])

    def test_a_stop_that_was_changed_is_refused(self) -> None:
        plan = toy(starts=("G8:true", self.A, self.B, self.C), sizes=(20,))
        self.run_plan(plan, Patterned(plan, "TTT"))
        self.replayed(plan)
        for end, at, change in ((R.RUNS, -1, {"stopped": None}), (R.RUNS, -1, {"stopped": "x"}),
                                (R.REPLY, -1, {"no answer": R.NOT_SENT}),
                                (R.REPLY, 0, {"no answer": R.STOPPED})):
            path = self.replies / f"toy{end}"
            text = path.read_text(encoding="utf-8")
            lines = R.lines_of(text)
            lines[at].update(change)
            path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
            with self.assertRaises(R.Refused):
                self.stored()
            path.write_text(text, encoding="utf-8")

    def test_the_rule_is_in_the_header(self) -> None:
        plan = toy(starts=("G8:true",), sizes=(20,))
        self.run_plan(plan, Counting(plan))
        self.assertEqual(self.stored().header["transport"], {
            "attempts a request": 3, "seconds waited after a failed attempt": [60, 600],
            "requests in a row without an answer that stop a run": 3})


# ── what a file says of an error, and the progress output ───────────────────────────────────
#: Stands for the name of the account, in the real form of the provider's message (T10).
NAME = "acct_zqx"
LIMIT = ('APIConnectionError: litellm.APIConnectionError: Ollama_chatException - {"error":"you '
         f'({NAME}) have reached your monthly usage limit, upgrade for higher limits: '
         'https://ollama.com/upgrade or add usage credits: https://ollama.com/settings (ref: '
         'c6c74cb1-7236-471c-98be-d1310a54d611)"}\n')


def connection(versions: Any, writer: Any) -> Any:
    """`tests.t9_live` with other `versions` and `build_repair_writer`."""
    return types.SimpleNamespace(**{**vars(t9_live), "versions": versions,
                                    "build_repair_writer": writer})


class TestNoTextOfAnError(InDirectory):
    def test_the_closed_form(self) -> None:
        for text, kind, status in (
                (LIMIT, "usage limit", None),
                (f"RateLimitError: status 429, {NAME} reached the usage limit", "usage limit", 429),
                (f"HTTPStatusError: Client error '429 Too Many Requests' for {NAME}", "HTTP status",
                 429),
                (f"APIError: litellm.APIError: {NAME} (status code: 503)", "HTTP status", 503),
                (f"InternalServerError: HTTP/1.1 502 Bad Gateway {NAME}", "HTTP status", 502),
                (f"Timeout: litellm.Timeout: {NAME}", "timeout", None),
                (f"APIConnectionError: Ollama timed out, {NAME}", "timeout", None),
                (f"ConnectionRefusedError: [Errno 111] {NAME}", "connection", None),
                (f"URLError: <urlopen error cannot connect to {NAME}>", "connection", None),
                (f"APIConnectionError: litellm.APIConnectionError: no model {NAME}", "other", None),
                (f"LayoutMismatch: the program raised after the LM answered: {LIMIT}", "layout",
                 None),
                (f"KeyboardInterrupt: {NAME}", "interrupted", None),
                (f"KeyError: '{NAME} 429 200'", "other", None)):
            self.assertEqual(R.error_said(text), {"type": text.partition(":")[0], "kind": kind,
                                                  "status": status}, text)
            self.assertIn(kind, R.ERROR_KINDS)
        self.assertEqual(R.error_said(f"you ({NAME}) have"),
                         {"type": None, "kind": "other", "status": None})
        self.assertIsNone(R.error_said(None))

    def nowhere(self, shown: Sequence[str] = ()) -> None:
        """The name is in no file of the directory; the progress output had it."""
        files = [x for x in self.directory.rglob("*") if x.is_file()]
        self.assertGreater(len(files), 0)
        for x in files:
            self.assertNotIn(NAME.encode("utf-8"), x.read_bytes(), x)
            self.assertNotIn(b"ref: ", x.read_bytes(), x)
        self.assertGreater(len([x for x in shown if NAME in x]), 0)

    def test_the_name_is_in_no_file_of_a_run(self) -> None:
        """Every way a request can fail, at the first request and at a later one."""
        plan = toy(starts=("G8:R1:Nudge/outcome:vey(w,zel1)",), sizes=(20,))
        fail = f"the program raised after the LM answered: {LIMIT}"

        def before(record: Any, request: Any) -> str:
            raise ValueError(LIMIT)                                # not even an attempt
        acts: Dict[str, Any] = {
            "transport": (lambda record, request: transport(record, request, LIMIT), None),
            "after the answer": (layout(True, fail), None),
            "foreign messages": (layout(False, fail), t9_live.LayoutMismatch),
            "before the answer": (layout(False, LIMIT, None), t9_live.LayoutMismatch),
            "another": (raising(RuntimeError(LIMIT)), RuntimeError),
            "before an attempt": (before, ValueError),
            "an unknown object": (lambda record, request: setattr(
                record, "finish_reason", RuntimeError(LIMIT)) or attempt(record) or "I do", None),
            "interrupt": (raising(KeyboardInterrupt(NAME)), KeyboardInterrupt)}
        for (name, (act, error)), at in itertools.product(acts.items(), (0, 1)):
            run, shown = f"{name.replace(' ', '-')}-{at}", [NAME] * (name == "an unknown object")
            writer = Acting(plan, {at: act}, seed=39)
            with self.assertRaises(error) if error else contextlib.nullcontext():
                R.make_run(self.replies, run, plan, frozenset(), writer, FACTS,
                           wait=lambda seconds: None, show=shown.append)
            self.check_files(plan, writer, run)
            self.nowhere(shown)
            line = self.lines(R.REPLY, run)[at]
            if name != "an unknown object":
                self.assertEqual(line["error"]["kind"], {
                    "transport": "usage limit", "another": "usage limit",
                    "before an attempt": "usage limit", "interrupt": "interrupted"}.get(
                        name, "layout"))

    def test_the_name_is_in_no_file_of_the_pipeline(self) -> None:
        """From the versions to the gate and `development.json`, with errors in every run."""
        def failing(plan: R.Plan, **more: Any) -> Acting:
            return Acting(plan, {0: lambda record, request: transport(record, request, LIMIT),
                                 2: layout(True, LIMIT), **more}, kinds=("candidate", "inverse"))
        final = R.final_plan("f", 90, OPEN, OPEN, streams=(8,), models=(1,), seeds=(0,),
                             null_size=50, regression=(), a_starts=("G8:true",),
                             b_starts=("G1:true", "G1:R3:Coax:took:+:brim(u)"))
        plans = {"final": final, "validation": R.validation_plan("v", 60, OPEN, OPEN, (1,), (
            "G0:true", "G1:true", "G1:R3:Coax:took:+:brim(u)"))}
        shown: List[str] = []
        with mock.patch.object(R, "STAND_INS", {"small": plans}), \
                mock.patch.object(T, "_resamples", lambda n: ((1,) * n,)), \
                mock.patch.object(R.L, "report", lambda *a: types.SimpleNamespace(elements=())):
            place = R.Place(self.directory, "small")
            R.scripted_run("validation", place, shown.append, failing(plans["validation"]))
            R.validate(place, 1, (Fraction(1), Fraction(1)))
            found = place.read(R.VALIDATION_FILE)
            R.write_protocol(place, DATE, R.against(found, final.cap))
            with self.assertRaises(RuntimeError):
                R.scripted_run("final", place, shown.append, Acting(final, {
                    0: lambda record, request: transport(record, request, LIMIT),
                    3: raising(RuntimeError(LIMIT))}, kinds=("candidate",)))
            for which in R.RAW:
                R.write_raw(which, place, 1, True)
                R.evaluate(which, place, 1, True)
            R.gate(place, {i: T.MET for i in T.GIVEN})
        plan = R.development_plan(["G8/0/20/0,1,2"])
        self.run_plan(plan, failing(plan), "development_one")
        self.run_plan(plan, failing(plan), "development_two")
        self.replies.joinpath(f"development_two{R.SENT}").unlink()          # it cannot be read
        with mock.patch.object(R.Place, "path", lambda place, name: self.directory / name):
            R.development(R.Place(), 1)
        self.nowhere(shown)
        data = json.loads((self.directory / R.DEVELOPMENT_FILE).read_text(encoding="utf-8"))
        self.assertEqual(data["runs"]["development_two"]["reason"],
                         "a file cannot be read: FileNotFoundError")
        self.assertTrue(data["runs"]["development_one"]["replays"])

    def test_the_connection(self) -> None:
        """`connect`, over T10's stand-in for dspy: an exception of `versions()` or of the writer's
        making leaves no file; then the run, with real waits asked for."""
        plan, place = R.development_plan(["G8/0/20/0"]), R.Place(self.directory)

        def fail(*args: Any) -> Any:
            raise OSError(LIMIT)
        shown: List[str] = []

        def connect(versions: Any, writer: Any) -> None:
            with mock.patch.object(R, "_t9", lambda: connection(versions, writer)):
                R.connect(place, "development_x", plan, frozenset(), {"m": "0"}, shown.append)
        for versions, writer in ((fail, fail), (lambda: {"dspy": "0"}, fail)):
            with self.assertRaises(OSError):
                connect(versions, writer)
            self.assertEqual([x for x in self.directory.rglob("*") if x.is_file()], [])
        live = T10.live_writer(T10._FakeDspy([RuntimeError(LIMIT), RuntimeError(LIMIT),
                                              as_text([])]))
        with mock.patch.object(R.time, "sleep") as sleep:
            connect(lambda: {"dspy": "0"}, lambda model: live if model == R.MODEL else None)
        self.assertEqual([x.args for x in sleep.call_args_list], [(60,), (600,)])
        stored = self.stored("development_x")
        self.assertEqual((stored.header["versions"], stored.header["modules"], stored.finished),
                         ({"dspy": "0"}, {"m": "0"}, True))
        self.assertEqual([a["error"] for a in self.lines(R.REPLY, "development_x")[0]["attempts"]],
                         [{"type": "RuntimeError", "kind": "usage limit", "status": None}] * 2
                         + [None])
        self.nowhere(shown)


class TestTheProgressOutput(InDirectory):
    THREE = TestNoAnswerFromTheProvider.A, TestNoAnswerFromTheProvider.B, \
        TestNoAnswerFromTheProvider.C
    PLAN = toy(starts=THREE[:1], sizes=(20, 100))

    def make(self, run: str, show: Any, acts: Any = None, plan: R.Plan = PLAN) -> Dict[str, bytes]:
        """The files of a run; all runs have the same name, each in a directory of its own."""
        writer = Acting(plan, acts or {1: transport, 2: layout(True)}, seed=39)
        directory = self.directory / run
        with contextlib.suppress(RuntimeError):
            R.make_run(directory, "toy", plan, frozenset(), writer, FACTS,
                       wait=lambda seconds: None, show=show)
        return {x.name: x.read_bytes() for x in directory.iterdir()}

    def test_a_failure_of_it_changes_nothing(self) -> None:
        """Every file of a run whose `show` raises at every call, byte for byte the same as with
        one that works: a whole run, one the provider stops, one the cap cuts, one that an error
        ends."""
        several = toy(starts=("G8:true", *self.THREE), sizes=(20,))
        cases: Dict[str, Any] = {
            "whole": (None, self.PLAN), "stops": (dict.fromkeys(range(9), transport), several),
            "cut": (None, dataclasses.replace(self.PLAN, cap=6)),
            "ends": ({1: raising(RuntimeError("x"))}, self.PLAN)}
        errors = itertools.cycle((BrokenPipeError(), ValueError("I/O operation on closed file"),
                                  UnicodeEncodeError("ascii", "x", 0, 1, "x"), KeyError("x")))
        ends = {}
        for name, (acts, plan) in cases.items():
            shown: List[str] = []
            files = self.make(name, shown.append, acts, plan)
            last = files[f"toy{R.RUNS}"].splitlines()[-1:]
            ends[name] = json.loads(last[0]).get("stopped", "none") if last else "none"
            self.assertEqual(set(files), set(R.names_of("toy")[k].rpartition("/")[2]
                                             for k in range(4)))
            show = mock.Mock(side_effect=errors)
            self.assertEqual(self.make(f"{name}, closed", show, acts, plan), files)
            calls = [x.args[0].rpartition(",")[0] or x.args[0] for x in show.call_args_list]
            self.assertEqual(calls, [x.rpartition(",")[0] or x for x in shown])
            self.assertGreater(len(shown), 0)
        self.assertEqual(ends, {"whole": None, "stops": R.OUTAGE, "cut": None, "ends": "none"})

    def test_an_interrupt_in_it_stops_the_run(self) -> None:
        shown: List[str] = []
        self.make("whole", shown.append)
        for at, what in ((0, "an attempt failed"), (1, "request 2: "), (len(shown) - 1, "2 of 2")):
            self.assertTrue(shown[at].startswith(what), shown[at])
            writer = Acting(self.PLAN, {1: transport, 2: layout(True)}, seed=39)
            with self.assertRaises(KeyboardInterrupt):
                R.make_run(self.replies, f"run-{at}", self.PLAN, frozenset(), writer, FACTS,
                           wait=lambda seconds: None,
                           show=mock.Mock(side_effect=[None] * at + [KeyboardInterrupt]))
            self.check_files(self.PLAN, writer, f"run-{at}")


# ── the replay ──────────────────────────────────────────────────────────────────────────────
class TestTheReplay(InDirectory):
    PLAN = toy(starts=("G8:R1:Nudge/outcome:vey(w,zel1)", "G8:true"), sizes=(20,))

    def setUp(self) -> None:
        super().setUp()
        self.run_plan(self.PLAN, Counting(self.PLAN))
        self.replayed(self.PLAN)

    def change(self, end: str, act: Callable[[List[Json]], Any]) -> None:
        """The replay is refused when the lines of a file are changed."""
        path = self.replies / f"toy{end}"
        text = path.read_text(encoding="utf-8")
        lines = R.lines_of(text)
        act(lines)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        with self.assertRaises(R.Refused):
            self.replayed(self.PLAN)
        path.write_text(text, encoding="utf-8")

    def test_a_changed_file_is_refused(self) -> None:
        n = len(self.lines(R.REPLY))
        self.assertGreater(n, 2)
        for k in range(n):
            self.change(R.REPLY, lambda x: x[k].update(answer=x[k]["answer"] + " "))
            self.change(R.REPLY, lambda x: x[k].update(request_sha256="0" * 64))
            self.change(R.REPLY, lambda x: x[k].update(calls=0))
            self.change(R.REPLY, lambda x: x.pop(k))
        self.change(R.REPLY, lambda x: x.append(dict(x[-1], number=n + 1)))
        for k, name in enumerate(("requests", "answers", "operations", "entries", "document", "end",
                                  "incomplete", "arm")):
            self.change(R.RUNS, lambda x: x[k].update({name: "other"}))
            self.change(R.RUNS, lambda x: x[7 - k].update({name: "other"}))
        for end in (R.SENT, R.REPLY):
            self.change(end, lambda x: x[1].update(arm="HT"))
            self.change(end, lambda x: x[1].update(number=9))
            self.change(end, lambda x: x.append(x[-1]))
        self.change(R.RUNS, lambda x: x.pop(3))
        self.change(R.RUNS, lambda x: x.pop(-2))
        self.change(R.RUNS, lambda x: x.insert(3, x[3]))
        self.replayed(self.PLAN)

    def test_files_changed_alike_are_refused(self) -> None:
        """The request files agree with each other and not with the runs."""
        paths = [self.replies / f"toy{end}" for end in (R.SENT, R.REPLY)]
        texts = [p.read_text(encoding="utf-8") for p in paths]

        def swapped(x: List[Json]) -> None:
            a, b = ({k: v for k, v in y.items() if k != "number"} for y in x[:2])
            x[0].update(b)
            x[1].update(a)
        n = len(self.lines(R.REPLY))
        cases: List[Callable[[List[Json]], Any]] = [
            swapped, lambda x: x[1].update(arm="HT"), lambda x: x[-1].update(number=n + 1),
            lambda x: x.append(dict(x[0], number=n + 1)), lambda x: x.pop()]
        for act in cases:
            for path, text in zip(paths, texts):
                lines = R.lines_of(text)
                act(lines)
                path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
            with self.assertRaises(R.Refused):
                self.replayed(self.PLAN)
        for path, text in zip(paths, texts):
            path.write_text(text, encoding="utf-8")
        path = self.replies / f"toy{R.HEADER}"
        header = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**header, "calls before": self.PLAN.cap}), encoding="utf-8")
        with self.assertRaisesRegex(R.Refused, "more than its cap"):
            self.replayed(self.PLAN)

    def test_every_arm_is_judged_with_the_same_factor(self) -> None:
        """The order's verdict on a valid alternative, L's included, at c = 19."""
        rows = R.rows_of(self.PLAN, R.listed(self.PLAN, frozenset()))
        with mock.patch.object(S, "better", side_effect=S.better) as better:
            found = R.replay(self.stored(), self.PLAN, rows, frozenset(), 1, judged=True)
        self.assertEqual(R.FACTOR, 19)
        self.assertEqual({call.args[2] for call in better.call_args_list}, {19})
        self.assertGreater(sum(len(r["alternatives"]) for x in found for run in x.runs
                               if run["arm"] == "L" for r in run["rounds"]), 0)

    def test_a_header_of_another_run_is_refused(self) -> None:
        place = R.Place(self.directory, "small")
        R.stored_for(place, "toy", self.PLAN, frozenset(), {})
        path = self.replies / f"toy{R.HEADER}"
        header = json.loads(path.read_text(encoding="utf-8"))
        for name in ("plan", "starts", "modules", "model", "options", "prompt", "prompt sha256",
                     "transport"):
            other = {**header["plan"], "cap": 10 ** 6} if name == "plan" else "other"
            path.write_text(json.dumps({**header, name: other}), encoding="utf-8")
            with self.assertRaisesRegex(R.Refused, name):
                R.stored_for(place, "toy", self.PLAN, frozenset(), {})

    def test_the_live_run_and_the_replay_are_one_path(self) -> None:
        """Both go through `llm_runs`, and only what `Answers` asks differs."""
        rows = R.rows_of(self.PLAN, R.listed(self.PLAN, frozenset()))
        with mock.patch.object(R, "llm_runs", side_effect=RuntimeError("the one path")):
            with self.assertRaisesRegex(RuntimeError, "the one path"):
                self.replayed(self.PLAN)
            with self.assertRaisesRegex(RuntimeError, "the one path"):
                self.run_plan(self.PLAN, Counting(self.PLAN), "again")
        self.assertEqual([x["arm"] for x in self.lines(R.RUNS)[:-1]], list(R.LLM_ARMS) * len(rows))

    def test_the_search_gets_the_start_the_evidence_and_the_answers(self) -> None:
        """What a live run hands over: nothing of the row's role, target or true model."""
        rows = R.rows_of(self.PLAN, R.listed(self.PLAN, frozenset()))
        with mock.patch.object(H, "search", side_effect=H.search) as search:
            self.run_plan(self.PLAN, Counting(self.PLAN), "again")
        for call, (row, _) in zip(search.call_args_list, itertools.product(rows, R.LLM_ARMS),
                                  strict=True):
            bench, name = call.args
            self.assertEqual(name, f"{row.evidence}, {row.size} episodes")
            self.assertEqual(set(call.kwargs), {"rule", "statistical", "writer", "sample",
                                                "factor"})
            self.assertEqual((call.kwargs["sample"], call.kwargs["factor"]), (8, 19))
            self.assertEqual((type(bench), len(bench.evidence.episodes)), (H.Bench, row.size))


# ── the stand-in, end to end ────────────────────────────────────────────────────────────────
def _light_report(start: Any, evidence: Any, lineage: Any, real: Any = R.L.report) -> Any:
    """T13's report, and nothing on a door model."""
    door = any(str(s.name) == "ClearJam" for s in start.domain.skills)
    return types.SimpleNamespace(elements=()) if door else real(start, evidence, lineage)


@contextlib.contextmanager
def truth_closed() -> Iterator[None]:
    """Every way to the true model, the test episodes and T14's report raises."""
    def closed(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("opened")
    with contextlib.ExitStack() as stack:
        for place, name in ((R, "_truth"), (R, "_model_test"), (R, "_test_stream"),
                            (D, "generated_test"), (E, "Truth"), (T, "report")):
            stack.enter_context(mock.patch.object(place, name, closed))
        yield


class TestStandIn(unittest.TestCase):
    place: R.Place
    second: R.Place
    raw_only: str

    @classmethod
    def setUpClass(cls) -> None:
        directory = pathlib.Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(mock.patch.object(R.L, "report", _light_report))
        cls.enterClassContext(mock.patch.object(R, "bench_of", shared_bench))
        cls.enterClassContext(mock.patch.object(os, "fsync"))
        # no value of an interval is read here (`test_t14_eval` does): a tenth of the resamples
        resamples = T._resamples
        cls.enterClassContext(mock.patch.object(T, "_resamples", lambda n: resamples(n)[::10]))
        cls.place = R.Place(directory / "one", "small")
        cls.second = R.Place(directory / "two", "small")
        plan = cls.place.plans["validation"]   # this seed: retries, on a null start as well
        R.scripted_run("validation", cls.place, writer=R.Scripted(R.oracle_of(plan), seed=11))
        R.validate(cls.place, 1, (Fraction(1, 2), Fraction(3)))
        R.write_protocol(cls.place, DATE)
        final = cls.place.plans["final"]       # this seed: ties, revises, a transport error
        R.scripted_run("final", cls.place, writer=R.Scripted(R.oracle_of(final), seed=11))
        shutil.copytree(directory / "one", directory / "two")
        for which, workers in (("b", 8), ("a", 7)):
            R.write_raw(which, cls.place, workers)
            R.evaluate(which, cls.place, workers)
        # again from the stored answers: other processes, nothing remembered, the truth closed
        for name in (R.VALIDATION_FILE, R.PROTOCOL_FILE):
            cls.second.path(name).unlink()
        with truth_closed():
            R.validate(cls.second, 2, (Fraction(1, 2), Fraction(3)))
            R.write_protocol(cls.second, DATE)
            with mock.patch.object(R, "bench_of", real_bench):
                R.write_raw("b", cls.second, 3)
            cls.raw_only = cls.second.text(R.RAW["b"])
        R.evaluate("b", cls.second, 1)
        cls.plan = cls.place.plans["final"]
        cls.protocol = json.loads(cls.place.text(R.PROTOCOL_FILE))
        cls.rows = R.rows_of(cls.plan, cls.protocol["starts"])

    def data(self, which: str) -> Json:
        return self.place.read(R.RAW[which])

    def judged(self, which: str) -> R.Judged:
        found: R.Judged = R.decoded(R.Judged, self.data(which)["evaluation"]["facts"])
        return found

    def of(self, which: str) -> List[R.Row]:
        return [r for r in self.rows if r.set == which.upper()]

    def test_the_files_do_not_depend_on_the_processes(self) -> None:
        for name in (R.VALIDATION_FILE, R.PROTOCOL_FILE, R.RAW["b"]):
            self.assertEqual(self.place.text(name), self.second.text(name), name)

    def test_only_the_evaluation_opens_the_truth_and_the_test_episodes(self) -> None:
        """`setUpClass` made the other steps with them closed."""
        self.assertNotIn("evaluation", json.loads(self.raw_only))
        path, text = self.second.path(R.RAW["b"]), self.second.text(R.RAW["b"])
        path.write_text(self.raw_only, encoding="utf-8")
        try:
            with truth_closed(), self.assertRaisesRegex(AssertionError, "opened"):
                R.evaluate("b", self.second, 1)
            self.assertEqual(self.second.text(R.RAW["b"]), self.raw_only)
        finally:
            path.write_text(text, encoding="utf-8")

    def test_every_row_and_arm_is_in_the_raw_files(self) -> None:
        for which in R.RAW:
            raw = self.data(which)["raw"]
            runs = R.read_raw(raw)
            self.assertEqual([(run["row"], run["arm"]) for run in runs],
                             [(k, arm) for k in range(len(self.of(which))) for arm in T.ARMS])
            self.assertEqual({r.stage for r in self.of(which)}, {
                *R.STAGES[:2], R.STAGES[3 if which == "a" else 2]})
            self.assertTrue(raw["live run"]["finished"])
        with self.assertRaises(R.Refused):                       # nothing is written over
            R.write_raw("a", self.place, 1)
        with self.assertRaisesRegex(R.Refused, "holds an evaluation"):
            R.evaluate("a", self.place, 1)

    def test_the_facts_are_those_of_the_runs(self) -> None:
        """The runs are made again here and read directly: documents, decisions with the order's
        verdict from documents scored alone, ties, refusals, costs."""
        replies = {(x["request_sha256"], x["sample"]): x for x in R.lines_of(
            self.place.text(f"{R.REPLIES}/final{R.REPLY}"))}
        found, runs = self.judged("b"), {}
        starts = {i.start.id: i.start for unit in self.plan.units("B")
                  for i in R.starts_of(self.plan.source("B"), unit, None)}
        decisions, ties, requests = (collections.Counter[Any]() for _ in range(3))
        for row in self.of("b"):
            bench = R.bench_of(self.plan, row, frozenset())
            start = S.start_model(json.loads(bench.lineage.text))

            def score(text: str) -> S.Score:
                return S.score_document(start, bench.evidence, json.loads(text))
            for arm, (rule, statistical) in {"S": (H.ORDER, True), **R.LLM_ARMS}.items():
                writer = None if arm == "S" else types.SimpleNamespace(
                    complete=lambda request, sample: self.answer(replies, request, sample))
                run = H.search(bench, "x", rule=rule, statistical=statistical, writer=writer,
                               sample=row.sample)
                runs[arm, *row.key] = E.digest(run.lineage.document()), len(run.steps), run.end
                where = row.evidence, row.size
                lineage = P.open_lineage(json.loads(bench.lineage.text))
                for step in run.steps:
                    group = step.identification.group if step.identification else ()
                    if arm == "HT" and len(group) > 1 and step.preference:
                        members = [P.apply(lineage, [P.operation_from_json(op) for op in
                                                     json.loads(key)]) for key in group]
                        ties[T.tie_of(starts[row.start], lineage.document(), [
                            json.loads(x.text) for x in members], group.index(step.key),
                            step.preference.by == H.LLM, unit=row.unit, evidence=row.evidence,
                            size=row.size)] += 1
                    lineage = P.commit(lineage, P.apply(lineage, step.operations),
                                       P.PatchStamp("x", "x"))
                for r in run.rounds:
                    for a in r.readings[-1].valid if r.readings else ():
                        decisions[(*where, E.digest(json.loads(r.document)),
                                   E.digest(json.loads(a.document or "")),
                                   S.better(score(a.document or ""), score(r.document), 19))] += 1
                    for k, q in enumerate(r.requests):
                        line = replies[q, row.sample]
                        kinds = [] if k >= len(r.readings) else [x.kind for x in (
                            r.readings[k].refusal,
                            *(a.refusal for a in r.readings[k].alternatives)) if x]
                        requests[(arm, *row.key, r.number, k == 1, q, line["answer"] is not None,
                                  tuple(kinds), len(line["attempts"]),
                                  round(sum(a["seconds"] for a in line["attempts"]), 2),
                                  line.get("prompt_tokens") or 0)] += 1
        stored = {(r.facts.arm, *r.key): (len(r.patches), r.end) for r in found.runs}
        self.assertEqual(stored, {k: v[1:] for k, v in runs.items()})
        documents = {(run["arm"], *self.of("b")[run["row"]].key): run["documents"]
                     for run in R.read_raw(self.data("b")["raw"])}
        self.assertEqual({k: v[-1] for k, v in documents.items() if v},
                         {k: v[0] for k, v in runs.items() if v[1]})
        self.assertEqual(collections.Counter((d.evidence, d.size, d.before, d.after, d.accepted)
                                             for d in found.decisions), decisions)
        self.assertEqual({d.accepted for d in found.decisions}, {True, False})
        self.assertEqual(collections.Counter(found.ties), ties)
        self.assertEqual(({t.holds_llm for t in ties}, {t.applied > 0 for t in ties}),
                         ({True, False}, {True, False}))
        revised = [r for x in R.read_raw(self.data("b")["raw"]) for r in x["rounds"]
                   if len(r["readings"]) == 2 and r["alternatives"]]
        self.assertGreater(len(revised), 0)
        self.assertEqual(collections.Counter(
            (q.arm, q.start, q.evidence, q.size, q.round, q.revise, q.sha256, q.answered,
             q.refusals, q.calls, q.seconds, q.tokens_in) for q in found.requests), requests)
        self.assertGreater(len([q for q in found.requests if not q.answered]), 0)

    @staticmethod
    def answer(replies: Json, request: Any, sample: int) -> str:
        line = replies[R.repair_prompt_hash(request), sample]
        if line["answer"] is None:
            raise H.NoAnswer(line["no answer"])
        return str(line["answer"])

    def test_the_gate_is_read_from_the_files(self) -> None:
        """The stored facts give the facts back, and the gate computed from them is that of the
        evaluation on the same facts."""
        sets = {}
        for which in R.RAW:
            judged = self.judged(which)
            self.assertEqual(R.decoded(R.Judged, json.loads(json.dumps(R.coded(judged)))), judged)
            name, rows = which.upper(), self.of(which)
            sets[name] = R.found_of(judged, self.plan, name, self.protocol["starts"][name], rows)
            self.assertEqual(self.data(which)["evaluation"]["reported"],
                             json.loads(json.dumps(T.report(sets[name]))))
        given = {i: T.MET for i in T.GIVEN}
        gate = R.gate(self.place, given)
        self.assertEqual(gate, T.gate(sets, given))
        self.assertEqual(sets["A"].units, ("stream 0",))
        self.assertEqual(sets["B"].units, ("G8", "G26"))
        self.assertEqual({len(s.registered) for s in sets.values()}, {2, 12})
        self.assertEqual((len(sets["A"].known), len(sets["B"].known)), (9, 0))
        self.assertEqual(sets["A"].known["R1:Goto/outcome:at(agent,goal)"], ("W4",))
        for item, (sense, threshold) in R.THRESHOLDS.items():
            for clause in gate["items"][item]["clauses"].values():
                self.assertEqual((clause["sense"], clause["threshold"]), (sense, threshold))
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            code = R.main(["--gate", "--given", "1=met", "2=met", "3=met", "4=met", "--stand-in",
                           "--out", str(self.place.out), "--workers", "1"])
        self.assertEqual((code, json.loads(shown.getvalue().split("\n", 1)[1])), (0, gate))

    def test_what_the_evaluation_cannot_see_is_refused(self) -> None:
        """Closing read of S3a: each guarantee of the runner, broken."""
        raw, x, rows = self.data("b")["raw"], self.judged("b"), self.of("b")
        runs = R.read_raw(raw)
        R.guaranteed(rows, raw, runs, x)

        def without(name: str, k: int) -> R.Judged:
            own = getattr(x, name)
            return dataclasses.replace(x, **{name: own[:k] + own[k + 1:]})

        def with_one(name: str, k: int, **changes: Any) -> R.Judged:
            own = list(getattr(x, name))
            own[k] = dataclasses.replace(own[k], **changes)
            return dataclasses.replace(x, **{name: tuple(own)})
        later = next(k for k, r in enumerate(x.runs) if r.facts.size == 50)
        first = next(k for k, q in enumerate(x.requests) if q.round == 1 and q.arm == "LS")
        cases = {
            "every row in every arm": [without("runs", 0), without("runs", later),
                                       dataclasses.replace(x, runs=x.runs + x.runs[-1:])],
            "one unit and one role": [
                with_one("runs", 1, facts=dataclasses.replace(x.runs[1].facts, unit="G11")),
                with_one("runs", 1, start=dataclasses.replace(x.runs[1].start, role=E.KNOWN))],
            "one decision per valid": [without("decisions", 0), dataclasses.replace(
                x, decisions=x.decisions + x.decisions[:1])],
            "every request": [without("requests", 0), with_one("requests", 0, round=2)],
            "no call of a request": [with_one("requests", 0, calls=0)],
            "the sample number": [with_one("requests", 0, sample=1)],
            "one first request": [with_one("requests", first, sha256="0" * 64)],
            "a first patch": [without("first_patches", 0)],
            "every tie group": [dataclasses.replace(x, ties=x.ties + (T.Tie(
                "G8:true", E.NULL, "G8", "G8 seed 0", 20, True, (True, False), 0, False),))]}
        for what, broken in cases.items():
            for judged in broken:
                with self.assertRaisesRegex(R.Refused, what):
                    R.guaranteed(rows, raw, runs, judged)
        short = dict(raw, rows=[[*r[:-1], r[-1] - 1] for r in raw["rows"]])
        with self.assertRaisesRegex(R.Refused, "number of training episodes"):
            R.guaranteed(rows, short, runs, x)
        for why in (R.NOT_SENT, R.NOT_ASKED):
            unsent = copy.deepcopy(runs)
            unsent[1]["rounds"][0]["requests"][0].update({"no answer": why, "calls": 1})
            with self.assertRaisesRegex(R.Refused, "no call of a request"):
                R.guaranteed(rows, raw, unsent, x)
        with mock.patch.object(R, "guaranteed", side_effect=R.Refused("broken")):
            out = R.Place(self.place.out, "small")
            path, text = out.path(R.RAW["b"]), out.text(R.RAW["b"])
            data = json.loads(text)
            del data["evaluation"]
            path.write_text(json.dumps(data), encoding="utf-8")
            try:
                with self.assertRaises(R.Refused):
                    R.evaluate("b", out, 1)
                self.assertNotIn("evaluation", json.loads(path.read_text(encoding="utf-8")))
            finally:
                path.write_text(text, encoding="utf-8")

    def test_validation_projects_from_what_was_measured(self) -> None:
        """The costs and the shared requests counted again from the lines of the files, and both
        numbers of the projection from them."""
        found = self.place.read(R.VALIDATION_FILE)
        projected = found["projection"]
        lines, runs = (R.lines_of(self.place.text(f"{R.REPLIES}/validation{end}"))
                       for end in (R.REPLY, R.RUNS))
        groups = {"Jam, injected": ["R3:Enter:arrived:+:at(agent,goal)"],
                  "generated, null": ["G1:true"],
                  "generated, injected": ["G1:R1:Coax/outcome:vey(u)", "G1:R3:Coax:took:+:brim(u)"]}
        upper: Dict[str, Fraction] = collections.defaultdict(Fraction)
        rows = {"Jam, injected": 1 + 1 + 1, "generated, null": 4 + 4 + 2,
                "generated, injected": 2 + 2}
        for name, starts in groups.items():
            own = [x for x in lines if x["start"] in starts]
            times = Fraction(rows[name], len(starts))
            upper["requests"] += times * len(own)
            upper["calls"] += times * sum(len(x["attempts"]) for x in own)
            upper["tokens in"] += times * sum(x.get("prompt_tokens") or 0 for x in own)
            upper["tokens out"] += times * sum(x.get("completion_tokens") or 0 for x in own)
            upper["seconds"] += times * sum(Fraction(str(a["seconds"]))
                                            for x in own for a in x["attempts"])
            upper["last"] += times * sum(Fraction(str(x["attempts"][-1]["seconds"])) for x in own)
            x = projected["measured on validation"][name]
            asked = {start: [q for run in runs[:-1] if run["start"] == start
                             for q in run["requests"]] for start in starts}
            used, distinct = (sum(len(f(q)) for q in asked.values()) for f in (list, set))
            self.assertEqual(x["sharing"], {
                "used by the four arms": used, "asked once": len(own),
                "shared by the arms of a row": used - distinct, "shared by rows": 0})
            self.assertGreater(used, distinct)
            self.assertEqual((x["rows"], x["requests a row"], x["calls a row"], x["retries"]), (
                len(starts), len(own) / len(starts),
                sum(len(x["attempts"]) for x in own) / len(starts),
                sum(len(x["attempts"]) - 1 for x in own)))
            self.assertGreater(x["retries"], -(name == "Jam, injected"))
        self.assertGreater(upper["calls"], upper["requests"])
        # G8 and G26 have one null start each: their 10 rows ask 2 first requests, one call each
        first, = (x for x in lines if x["start"] == "G1:true" and x["round"] == 1
                  and x["kind"] == "repair")
        lower = {"requests": upper["requests"] - 8, "calls": upper["requests"] - 8,
                 "tokens in": upper["tokens in"] - 8 * first["prompt_tokens"],
                 "tokens out": upper["tokens out"] - 8 * first["completion_tokens"],
                 "seconds": upper["last"] - 8 * Fraction(str(first["attempts"][-1]["seconds"]))}
        for name, x in (("upper", upper), ("lower", lower)):
            for k in R.QUANTITIES:
                self.assertEqual(projected[name][k], -(-x[k] // 1), (name, k))
            self.assertAlmostEqual(projected[name]["USD"], float(
                x["tokens in"] / 2 + 3 * x["tokens out"]) / 1e6, places=2)
        self.assertEqual({k: v for k, v in projected.items()
                          if k not in ("rows of", "incomplete runs")}, self.protocol["projection"])
        self.assertEqual((projected["what the numbers are"], projected["rows"]),
                         (R.ESTIMATES, len(self.rows)))
        # what the lower number rests on: over sizes and training seeds, one first request
        final = R.lines_of(self.place.text(f"{R.REPLIES}/final{R.REPLY}"))
        for start in ("G8:true", "G26:true"):
            self.assertEqual(len([x for x in final if (x["start"], x["round"], x["kind"]) == (
                start, 1, "repair")]), 1)
            self.assertEqual(len([r for r in self.rows if r.start == start]), 5)
        firsts = [x for x in lines if x["kind"] == "repair"]
        self.assertEqual((found["stop rule"]["of"], found["stop rule"]["reading"]),
                         (len(firsts), R.GO_ON))
        self.assertEqual(set(found), {
            "format", "status", "modules", "versions", *R.asked_with(), "live run", "measured",
            "stop rule", "projection"})
        self.assertEqual(set(found["measured"]), {
            "first answers with a valid alternative or \"no repair\"", "requests",
            "an answered request", "refusals", "ends", "incomplete runs"})

    def test_a_changed_protocol_or_module_is_refused(self) -> None:
        text = self.place.text(R.PROTOCOL_FILE)
        path, protocol = self.place.path(R.PROTOCOL_FILE), json.loads(text)
        try:
            for name in protocol:
                path.write_text(json.dumps({**protocol, name: "other"}), encoding="utf-8")
                with self.assertRaises((R.Refused, AttributeError, TypeError)):
                    R.opened_for("replay", self.place)
        finally:
            path.write_text(text, encoding="utf-8")
        real = R._here
        with mock.patch.object(R, "_here", lambda p: real(p) + b"#" * (p.name == "hybrid.py")), \
                self.assertRaisesRegex(R.Refused, "changed since the protocol.*pomdp/hybrid.py"):
            R.opened_for("replay", self.place)


class TestAnIncompleteFinalRun(InDirectory):
    """The whole pipeline when the cap cuts the final run, on generated models in the place of A."""

    def test_the_gate_is_missed_and_nothing_is_left_out(self) -> None:
        final = R.final_plan("cut", 9, OPEN, OPEN, streams=(8,), models=(1,), seeds=(0,),
                             null_size=50, regression=(),
                             a_starts=("G8:true", "G8:R3:Nudge:took:+:tusk(w)"),
                             b_starts=("G1:true", "G1:R3:Coax:took:+:brim(u)"))
        plans = {"final": final, "validation": R.validation_plan("validation", 60, OPEN, OPEN, (
            1,), ("G0:true", "G0:R1:Tweak/outcome:u=mor2", "G1:true", "G1:R3:Coax:took:+:brim(u)"))}
        with mock.patch.object(R, "STAND_INS", {"small": plans}), \
                mock.patch.object(T, "_resamples", lambda n: ((1,) * n,)), \
                mock.patch.object(R.L, "report", lambda *a: types.SimpleNamespace(elements=())):
            place = R.Place(self.directory, "small")
            R.scripted_run("validation", place)
            R.validate(place, 1, (Fraction(1), Fraction(1)))
            self.assertEqual(place.read(R.VALIDATION_FILE)["projection"]["reading"], R.ABOVE)
            R.write_protocol(place, DATE, [R.ABOVE])
            for name in ("broken off", "stopped"):
                shutil.copytree(self.directory / R.REPLIES, self.directory / name / R.REPLIES)
                for file in (R.VALIDATION_FILE, R.PROTOCOL_FILE):
                    shutil.copy(place.path(file), self.directory / name / file)
            kinds = ("invalid",)
            R.scripted_run("final", place, writer=Counting(final, kinds=kinds))
            self.check(place, final, {R.NOT_SENT})
            place = R.Place(self.directory / "stopped", "small")
            R.scripted_run("final", place, writer=Patterned(final, "TTT"))
            self.check(place, final, {R.NO_TRANSPORT, R.NOT_ASKED})
            place = R.Place(self.directory / "broken off", "small")
            with self.assertRaises(KeyboardInterrupt):
                R.scripted_run("final", place, writer=Breaking(final, 2, raising(
                    KeyboardInterrupt()), kinds=kinds))
            self.check(place, final, {R.STOPPED})

    def check(self, place: R.Place, final: R.Plan, why: Any) -> None:
        """Raw, evaluation and gate of a run that is not whole."""
        stopped = R.NOT_SENT not in why
        for which, step in itertools.product(R.RAW, ("--raw", "--evaluate")):
            argv = [step, which, "--stand-in", "--out", str(place.out), "--workers", "1"]
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as error:
                if stopped:                      # the owner decides first
                    before = {x: x.read_bytes() for x in place.path("").glob("*.json")}
                    self.assertEqual(R.main(argv), 2)
                    self.assertIn("reported to the project owner", error.getvalue())
                    self.assertEqual({x: x.read_bytes() for x in before}, before)
                self.assertEqual(R.main([*argv, *["--stopped-run"] * stopped]), 0)
        gate = R.gate(place, {i: T.MET for i in T.GIVEN})
        data = {w: place.read(R.RAW[w]) for w in R.RAW}
        facts = [R.decoded(R.Judged, x["evaluation"]["facts"]) for x in data.values()]
        self.assertEqual({x["raw"]["live run"]["finished"] for x in data.values()},
                         {R.STOPPED not in why})
        self.assertEqual({x["raw"]["live run"]["stopped"] for x in data.values()},
                         {R.STOPPED if R.STOPPED in why else R.OUTAGE if stopped else None})
        self.assertEqual(gate["verdict"], T.MISSED)
        self.assertGreater(gate["incomplete mandatory runs"]["count"], 0)
        self.assertEqual({k for x in gate["incomplete mandatory runs"]["reasons"].values()
                          for k in x}, why)
        rows = R.rows_of(final, R.listed(final, frozenset()))
        self.assertEqual(sum(len(x.runs) for x in facts), len(rows) * len(T.ARMS))
        self.assertGreater(len([q for x in facts for q in x.requests
                                if not q.answered and not q.calls]), 0)
        self.assertLessEqual(data["a"]["raw"]["live run"]["calls"], final.cap)
        firsts = {(q.start, q.evidence, q.size) for x in facts for q in x.requests
                  if q.round == 1 and not q.answered}
        self.assertFalse(firsts & {(f.start, f.evidence, f.size) for x in facts
                                   for f in x.first_patches})


class TestTheStopRule(InDirectory):
    def test_it_is_read_from_the_first_answers(self) -> None:
        """No first answer is valid, in a run that the cap cuts as well; then exactly half are."""
        plans = {"final": R.final_plan("f", 99, OPEN, OPEN, streams=(8,), models=(1,), seeds=(0,),
                                       null_size=50, regression=(), a_starts=("G8:true",),
                                       b_starts=("G1:true",)),
                 "validation": R.validation_plan("v", 5, OPEN, OPEN, (8,),
                                                 ("G0:true", "G8:true"))}
        self.enterContext(mock.patch.object(R, "STAND_INS", {"small": plans}))
        for name, declined, reading in (("none", (), R.STOP), ("half", (8,), R.GO_ON)):
            place = R.Place(self.directory / name, "small")
            kinds = {k: "no repair" if k in declined else "invalid" for k in (0, 8)}

            class Told(Counting):
                def answer(self, request: Any, kind: str, rng: Any) -> str:
                    told = kinds[self.requests[-1][1]]
                    return super().answer(request, told, rng)
            writer = Told(plans["validation"], kinds=("invalid",))
            R.scripted_run("validation", place, writer=writer)
            R.validate(place, 1, (Fraction(1), Fraction(1)))
            found = place.read(R.VALIDATION_FILE)
            self.assertEqual(
                {k: found["stop rule"][k] for k in ("valid", "of", "reading")},
                {"valid": len(declined), "of": 2, "reading": reading})
            self.assertEqual((found["projection"]["validation was cut"],
                              found["projection"]["what the numbers are"]),
                             (not declined, R.ESTIMATES if declined else R.NO_ESTIMATE))
            for x in found["projection"]["measured on validation"].values():
                self.assertGreaterEqual(x["calls"], x["requests"])     # an unsent one is one call
            against = [] if declined else [R.STOP, R.UNKNOWN]
            self.assertEqual(found["projection"]["reading"], R.FITS if declined else R.UNKNOWN)
            self.way_on(place, against)
        place, usd = R.Place(self.directory / "stopped", "small"), (Fraction(1), Fraction(1))
        with self.assertRaises(KeyboardInterrupt):
            R.scripted_run("validation", place, writer=Breaking(
                plans["validation"], 1, raising(KeyboardInterrupt())))
        with self.assertRaisesRegex(R.Refused, "reported to the project owner"):
            R.validate(place, 1, usd)
        self.assertFalse(place.path(R.VALIDATION_FILE).exists())
        found = json.loads(R.validate(place, 1, usd, True).read_text(encoding="utf-8"))
        self.assertEqual((found["live run"]["stopped"], found["projection"]["validation was cut"],
                          found["projection"]["reading"]), (R.STOPPED, True, R.UNKNOWN))
        self.assertNotIn("estimate of the total", json.dumps(found["projection"]).replace(
            R.NO_ESTIMATE, ""))

    def way_on(self, place: R.Place, against: List[str]) -> None:
        """`--protocol` with the date and exactly the readings it goes against, and with nothing
        else; then the final run, with the same modules and no further question."""
        argv = ["--protocol", "--stand-in", "--out", str(place.out), "--workers", "1"]

        def refused(why: str, *flags: str) -> None:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(R.main([*argv, *flags]), 2)
            self.assertIn(why, error.getvalue())
            self.assertFalse(place.path(R.PROTOCOL_FILE).exists())
        said = ["--despite", *against] if against else []
        for date in ([], ["--approved", "2026-13-01"], ["--approved", "20261224"],
                     ["--approved", "yes"]):
            refused("--approved YYYY-MM-DD", *date, *said)
        wrong = [["--despite", R.ABOVE], ["--despite", *against, R.ABOVE],
                 ["--despite", "Stop", R.UNKNOWN]]
        wrong += [[], ["--despite", R.STOP], ["--despite", *against, R.STOP]] if against else []
        for flags in wrong:
            refused(f"goes against the readings {against}", "--approved", DATE, *flags)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main([*argv, "--approved", DATE, *said]), 0)
        validation, protocol = place.read(R.VALIDATION_FILE), place.read(R.PROTOCOL_FILE)
        self.assertEqual(protocol["approval"], {"approved": DATE, "despite": against})
        self.assertEqual(protocol["modules"], validation["modules"])
        self.assertEqual(protocol["modules"], R.module_hashes(R._here))
        self.assertEqual(protocol["caps"]["final"], 99)
        R.scripted_run("final", place)
        self.assertTrue(R.stored_run("final", place.text).finished)

    def test_a_larger_cap(self) -> None:
        """The cap of the final run is the registered one or a larger one; two protocols with other
        caps differ in the cap alone, and every later step takes it from the protocol."""
        plans = {"final": R.final_plan("f", 3, OPEN, OPEN, streams=(8,), models=(1,), seeds=(0,),
                                       null_size=50, regression=(), a_starts=("G8:true",),
                                       b_starts=("G1:true", "G1:R3:Coax:took:+:brim(u)")),
                 "validation": R.validation_plan("v", 60, OPEN, OPEN, (8,), (
                     "G0:true", "G8:true", "G8:R3:Nudge:took:+:tusk(w)"))}
        self.enterContext(mock.patch.object(R, "STAND_INS", {"small": plans}))
        self.enterContext(mock.patch.object(R.L, "report", lambda *a: types.SimpleNamespace(
            elements=())))
        place = R.Place(self.directory / "one", "small")
        R.scripted_run("validation", place, writer=Counting(plans["validation"], kinds=(
            "no repair",)))
        R.validate(place, 1, (Fraction(1), Fraction(1)))
        validation = place.text(R.VALIDATION_FILE)
        self.assertEqual(json.loads(validation)["projection"]["reading"], R.ABOVE)
        found: Dict[str, Json] = {}

        def protocol(*flags: str, code: int = 0, why: str = "") -> Json:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(R.main(["--protocol", "--stand-in", "--out", str(place.out),
                                         "--workers", "1", *flags]), code, error)
            self.assertIn(why, error.getvalue())
            path = place.path(R.PROTOCOL_FILE)
            self.assertEqual(path.exists(), not code)
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        said = ["--approved", DATE]
        protocol("--final-cap", "300", code=2, why="--approved YYYY-MM-DD")
        for cap in ("2", "0", "-300"):
            protocol(*said, "--final-cap", cap, "--despite", R.ABOVE, code=2, why="3 or more")
        for flags in ([], ["--final-cap", "3"], ["--final-cap", "7"]):
            protocol(*said, *flags, code=2, why="goes against the readings ['above the cap']")
        protocol(*said, "--final-cap", "300", "--despite", R.ABOVE, code=2,
                 why="goes against the readings []")
        for name, flags in (("own", ["--despite", R.ABOVE]), ("300", ["--final-cap", "300"]),
                            ("301", ["--final-cap", "301"])):
            found[name] = protocol(*said, *flags)
            place.path(R.PROTOCOL_FILE).unlink()

        def differ(x: Any, y: Any, at: str = "") -> List[str]:
            if isinstance(x, dict) and isinstance(y, dict) and set(x) == set(y):
                return [k for name in x for k in differ(x[name], y[name], f"{at}/{name}")]
            return [at] * (x != y)
        cap = ["/caps/final", "/plans/final/cap", "/projection/cap"]
        self.assertEqual(sorted(differ(found["300"], found["301"])), cap)
        self.assertEqual(sorted(differ(found["own"], found["300"])), [
            "/approval/despite", *cap, "/projection/reading"])
        for name, n in (("own", 3), ("300", 300), ("301", 301)):
            x = found[name]
            self.assertEqual((x["caps"]["final"], x["caps"]["final, registered"],
                              x["plans"]["final"]["cap"], x["approval"]["approved"]),
                             (n, 3, n, DATE))
        self.assertEqual(place.text(R.VALIDATION_FILE), validation)
        # B's own list can add a reading that validation's estimate of it does not have
        fits = json.loads(validation)
        fits["projection"]["upper"]["calls"] = 1
        place.path(R.VALIDATION_FILE).write_text(json.dumps(fits), encoding="utf-8")
        protocol(*said, code=2, why="goes against the readings ['above the cap']")
        protocol(*said, "--despite", R.ABOVE)
        place.path(R.PROTOCOL_FILE).unlink()
        place.path(R.VALIDATION_FILE).write_text(validation, encoding="utf-8")
        place.write_new(R.PROTOCOL_FILE, found["300"])
        R.scripted_run("final", place, writer=Counting(plans["final"], kinds=("no repair",)))
        stored = R.stored_run("final", place.text)
        self.assertGreater(stored.calls, 3)
        self.assertEqual(stored.header["plan"], found["300"]["plans"]["final"])
        self.assertNotIn(R.NOT_SENT, {x["no answer"] for x in stored.requests})
        place.path(R.PROTOCOL_FILE).write_text(json.dumps(found["301"]), encoding="utf-8")
        with self.assertRaisesRegex(R.Refused, "the header of final is of another run: .'plan'"):
            R.write_raw("b", place, 1)
        for wrong in (2, "300", None, True, 300.0):
            changed = {**found["300"], "caps": {**found["300"]["caps"], "final": wrong}}
            place.path(R.PROTOCOL_FILE).write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(R.Refused, "the cap of the final run"):
                R.write_raw("b", place, 1)
        place.path(R.PROTOCOL_FILE).write_text(json.dumps(found["300"]), encoding="utf-8")
        with mock.patch.object(T, "_resamples", lambda n: ((1,) * n,)):
            R.write_raw("b", place, 1)
            R.evaluate("b", place, 1)
        self.assertTrue(place.read(R.RAW["b"])["raw"]["live run"]["finished"])


# ── the plans, the conditions and the refusals ──────────────────────────────────────────────
def fake_starts(models: Sequence[int], new: int, null: int) -> List[Json]:
    """Lists in the place of B's, which no test opens."""
    return [{"id": f"G{i}:{role}{k}", "role": role, "known by": []}
            for i in models for role, n in ((E.NULL, null), (E.NEW, new)) for k in range(n)]


class TestPlans(unittest.TestCase):
    def test_the_final_plan(self) -> None:
        """The rows of the ADR's table, with Wedge's list of starts and an invented one for B."""
        wedge = [i.listed() for i in T13.door_injections("wedge")]
        rows = R.rows_of(R.FINAL, {"A": wedge, "B": fake_starts(range(400, 420), 6, 2)})
        self.assertEqual([k for k, _ in itertools.groupby((r.stage, r.set) for r in rows)], [
            (R.STAGES[0], "B"), (R.STAGES[0], "A"), (R.STAGES[1], "B"), (R.STAGES[1], "A"),
            (R.STAGES[2], "B"), (R.STAGES[2], "A"), (R.STAGES[3], "A")])
        counted = collections.Counter((r.stage, r.set, r.role, r.size, r.mandatory) for r in rows)
        self.assertEqual(counted, {
            (R.STAGES[0], "B", E.NEW, 100, True): 120, (R.STAGES[0], "B", E.NULL, 100, True): 120,
            (R.STAGES[0], "A", E.NEW, 100, True): 200, (R.STAGES[0], "A", E.NULL, 100, True): 60,
            (R.STAGES[1], "B", E.NEW, 20, True): 120, (R.STAGES[1], "B", E.NULL, 20, True): 120,
            (R.STAGES[1], "A", E.NEW, 20, True): 200, (R.STAGES[1], "A", E.NULL, 20, True): 60,
            (R.STAGES[2], "B", E.NULL, 500, False): 40, (R.STAGES[2], "A", E.NULL, 500, False): 60,
            (R.STAGES[3], "A", E.KNOWN, 100, False): 45})
        for r in rows:
            if r.set == "A":
                self.assertEqual((r.unit, r.evidence, r.sample), (
                    f"stream {r.sample}", f"stream {r.sample}", r.unit_number))
                self.assertIn(r.sample, range(5 if r.role == E.KNOWN else 20))
            else:
                self.assertEqual((r.unit, r.evidence), (f"G{r.sample}",
                                                        f"G{r.sample} seed {r.seed}"))
                self.assertTrue(r.start.startswith(f"{r.unit}:"))
                self.assertIn(r.seed, (0,) if r.role == E.NEW or r.size == 500 else (0, 1, 2))
        b = [r for r in rows if r.stage == R.STAGES[0] and r.set == "B"]
        self.assertEqual(b, sorted(b, key=lambda r: (r.unit_number, r.seed)))
        self.assertEqual((R.FINAL.cap, R.VALIDATION.cap, R.DEVELOPMENT_CAP), (2200, 110, 50))
        self.assertEqual(R.FINAL.source("A").test, tuple(range(20, 30)))
        self.assertEqual({s.test_episodes for _, s in R.FINAL.sources}, {500})
        self.assertEqual(R.stage_counts(R.FINAL, {"A": wedge}), [
            (R.STAGES[0], "B", "injected", 130, 130), (R.STAGES[0], "B", "null", 72, 24),
            (R.STAGES[0], "A", "injected", 200, 200), (R.STAGES[0], "A", "null", 60, 60),
            (R.STAGES[1], "B", "injected", 130, 130), (R.STAGES[1], "B", "null", 72, 0),
            (R.STAGES[1], "A", "injected", 200, 200), (R.STAGES[1], "A", "null", 60, 0),
            (R.STAGES[2], "B", "null", 24, 0), (R.STAGES[2], "A", "null", 60, 0),
            (R.STAGES[3], "A", "injected", 45, 45)])
        b = [x for x in R.stage_counts(R.FINAL, {"A": wedge, "B": fake_starts(
            range(400, 420), 6, 2)}) if x[1] == "B"]
        self.assertEqual(b, [
            (R.STAGES[0], "B", "injected", 120, 120), (R.STAGES[0], "B", "null", 120, 40),
            (R.STAGES[1], "B", "injected", 120, 120), (R.STAGES[1], "B", "null", 120, 0),
            (R.STAGES[2], "B", "null", 40, 0)])

    def test_the_validation_plan(self) -> None:
        jam = [i.listed() for i in T13.door_injections("jam", False)]
        rows = R.rows_of(R.VALIDATION, {R.JAM: jam, R.GENERATED: fake_starts((300, 301, 302), 4,
                                                                             1)})
        self.assertEqual(collections.Counter((r.set, r.role) for r in rows), {
            (R.JAM, E.NULL): 1, (R.JAM, E.NEW): 14, (R.JAM, E.KNOWN): 2,
            (R.GENERATED, E.NULL): 3, (R.GENERATED, E.NEW): 12})
        self.assertEqual({(r.size, r.seed, r.evidence) for r in rows}, {
            (100, 0, "stream 0"), *((100, 0, f"G{i} seed 0") for i in (300, 301, 302))})

    def test_development_rows(self) -> None:
        plan = R.development_plan(["jam/3/100/0,8", "G12/2/20", "G239/1/50/0"])
        rows = R.rows_of(plan, R.listed(plan, frozenset()))
        self.assertEqual([(r.start, r.evidence, r.size, r.sample) for r in rows[:3]], [
            ("true", "stream 3", 100, 3),
            ("R1:Goto/observation/status:at(agent,place)", "stream 3", 100, 3),
            ("G12:true", "G12 seed 2", 20, 12)])
        self.assertEqual((rows[-1].start, rows[-1].evidence), ("G239:true", "G239 seed 1"))
        self.assertEqual(len(R.bench_of(plan, rows[-1], frozenset()).evidence.episodes), 50)
        self.assertEqual(R.decoded(R.Plan, R.as_json(plan)), plan)
        R.check_live(plan)
        for spec in ("wedge/0/100", "Wedge/0/100", "jam/20/100", "jam/0/501", "jam/0/0",
                     "G300/0/100", "G400/0/20", "G40/0/20", "G12/10/20", "G100/5/20", "G12/0/20/99",
                     "G12/0", "jam/0/100/"):
            with self.assertRaises(R.Refused, msg=spec):
                R.development_plan([spec])

    def test_no_live_run_on_a_stand_in(self) -> None:
        for plans in R.STAND_INS.values():
            for plan in plans.values():
                with self.assertRaisesRegex(R.Refused, "not for a live run"):
                    R.check_live(plan)
                self.assertEqual(R.closed_sets(plan), frozenset())
        own, wedge = R.development_plan(["jam/0/20/0"]), R.STAND_INS["small"]["final"]
        for plan in (dataclasses.replace(own, cap=51), dataclasses.replace(own, name="other"),
                     dataclasses.replace(wedge, name="development", cap=R.DEVELOPMENT_CAP)):
            with self.assertRaisesRegex(R.Refused, "not for a live run"):
                R.check_live(plan)

    def test_a_closed_set_needs_its_token_and_a_registered_plan(self) -> None:
        for plan in R.REGISTERED.values():
            self.assertEqual(R.closed_sets(plan), {s.data for _, s in plan.sources})
            with self.assertRaises(X.SetClosed):
                R.listed(plan, frozenset())
            R.check_plan(plan)
            stage = plan.stages[0]
            for changes in ({"cap": plan.cap - 1}, {"cap": 9999, "stages": plan.stages[1:]},
                            {"cap": 9999, "name": "other"}, {"cap": 9999, "stages": (
                                dataclasses.replace(stage, parts=stage.parts[:1]),
                                *plan.stages[1:])}):
                changed = dataclasses.replace(plan, **changes)
                with self.assertRaises(ValueError):
                    R.check_plan(changed)
                with self.assertRaisesRegex(R.Refused, "not for a live run"):
                    R.check_live(changed)
            with self.assertRaises(R.Refused):
                R.oracle_of(plan)


    def test_only_the_cap_of_the_final_run_can_be_larger(self) -> None:
        larger = R.capped(R.Place(), 2600)
        self.assertEqual(larger, dataclasses.replace(R.FINAL, cap=2600))
        R.check_plan(larger)
        R.check_live(larger)
        self.assertEqual(R.capped(R.Place(), 2200), R.FINAL)
        for cap in (2199, 0, None, "2600", True):
            with self.assertRaisesRegex(R.Refused, "2200 or more"):
                R.capped(R.Place(), cap)
        with self.assertRaises(ValueError):
            R.check_plan(dataclasses.replace(R.VALIDATION, cap=111))
        with self.assertRaises(R.Refused):
            R.check_live(dataclasses.replace(R.development_plan(["G8/0/20/0"]), cap=51))


def committed_with(files: Dict[str, Json], differs: str = "") -> Callable[[pathlib.Path], bytes]:
    """`committed` on a repository whose HEAD has the frozen modules as they are, one that `differs`
    apart, and `files` in the results directory."""
    def committed(path: pathlib.Path) -> bytes:
        if str(path) == differs:
            raise R.Refused(f"{path} differs from HEAD")
        if path.name in files:
            return json.dumps(files[path.name]).encode("utf-8")
        if path.parts[0] == "docs":
            raise R.Refused(f"{path} is not committed")
        return R._here(path)
    return committed


class TestRefusals(unittest.TestCase):
    """The conditions of a live run and of a closed set. Nothing here opens one: `check_open` is
    replaced by an error."""

    def setUp(self) -> None:
        self.enterContext(mock.patch.object(X, "check_open", side_effect=AssertionError("opened")))

    def test_live_needs_the_variable(self) -> None:
        """Without it nothing is read, no writer is built and dspy is not imported."""
        code = ("import sys\n"
                "from tests import t14_runs as R\n"
                "for argv in (['development', '--name', 'x', '--rows', 'jam/0/20/0'],\n"
                "             ['validation'], ['final']):\n"
                "    assert R.main(['--live', *argv]) == 2\n"
                "assert not {'dspy', 'litellm'} & set(sys.modules)\n")
        env = {k: v for k, v in os.environ.items() if k != R.LIVE_ENV}
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=R.ROOT, env=env, check=False,
                              capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stderr.count("opt-in")), (0, 3), done.stderr)

    def test_live_asks_for_the_variable_first(self) -> None:
        with mock.patch.dict(os.environ), mock.patch.object(R, "_t9", side_effect=AssertionError):
            os.environ.pop(R.LIVE_ENV, None)
            for run in ("development", "validation", "final"):
                with self.assertRaisesRegex(R.Refused, "opt-in"):
                    R.live(run, "x", ["jam/0/20/0"])

    def test_a_step_opens_the_set_it_is_for(self) -> None:
        """`--raw a` has no token of B, nor `--evaluate a`."""
        opened = []

        def stop(*args: Any, **kwargs: Any) -> None:
            opened.append([x for x in args if isinstance(x, frozenset)])
            raise R.Refused("stop")
        with mock.patch.object(R, "opened_for", return_value=(
                R.FINAL, R.closed_sets(R.FINAL), {"modules": {}, "starts": {}})), \
                mock.patch.object(R, "stored_for"), \
                mock.patch.object(R, "rows_of", return_value=[]), \
                mock.patch.object(T13, "committed", return_value=json.dumps(
                    {"raw": {"live run": {"stopped": None}}}).encode("utf-8")), \
                mock.patch.object(R, "RESULTS", pathlib.Path("docs/thesis/results/t14-none")), \
                mock.patch.object(R, "replay", stop), mock.patch.object(R, "judged_set", stop):
            for act, which in itertools.product((R.write_raw, R.evaluate), "ab"):
                with self.assertRaisesRegex(R.Refused, "stop"):
                    act(which, R.Place(), 1)
        self.assertEqual(opened, [[{X.FINAL_A}], [{X.FINAL_B}]] * 2)

    def test_the_command_line_of_a_live_run(self) -> None:
        for argv in (["--live", "final", "--out", "x"], ["--live", "validation", "--stand-in"],
                     ["--live", "validation", "--rows", "jam/0/20"], ["--live", "stand-in"],
                     ["--stand-in", "--raw", "a"], ["--protocol", "--stopped-run"],
                     ["--validate", "--usd-in", "1", "--usd-out", "1", "--approved", DATE],
                     ["--raw", "a", "--despite", "stop"],
                     ["--live", "final", "--final-cap", "2600"], ["--gate", "--final-cap", "2600"],
                     ["--protocol", "--approved", DATE, "--final-cap", "many"],
                     ["--validate"], ["--gate"],
                     ["--gate", "--given", "1=met", "2=met", "3=met", "4=yes"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                R.main(argv)

    def test_the_modules_must_be_committed(self) -> None:
        place = R.Place()
        for step in ("validation", "validate"):
            with mock.patch.object(T13, "committed", side_effect=R.Refused("differs from HEAD")), \
                    self.assertRaisesRegex(R.Refused, "differs from HEAD"):
                R.opened_for(step, place)
            with mock.patch.object(T13, "committed", R._here):
                self.assertEqual(R.opened_for(step, place),
                                 (R.VALIDATION, frozenset({X.VALIDATION}), {}))
        self.assertLessEqual({"pomdp/hybrid.py", "pomdp/repair.py", "tests/t14_data.py",
                              "tests/t14_eval.py", "tests/t14_runs.py", "tests/t9_live.py",
                              *T13.FROZEN}, set(R.FROZEN))

    def test_the_final_run_needs_its_files(self) -> None:
        """A protocol and a validation that are committed, made with these modules, with both
        readings in favour: each condition, broken, stops before a set opens."""
        place = R.Place()
        modules = R.module_hashes(R._here)
        usd = {"USD per million tokens": {"in": "1", "out": "1"}}
        fits, above = ({**usd, "upper": {"calls": n}, "validation was cut": False,
                        "measured on validation": {}} for n in (2198, 2199))
        protocol = {**R.fixed(place, R.FINAL), "projection": fits,
                    "approval": {"approved": DATE, "despite": []}}
        validation = {"modules": modules, "stop rule": {"reading": R.GO_ON}, "projection": fits}
        other = {**modules, "tests/t14_runs.py": "0"}

        def refused(why: str, step: str = "final", **files: Json) -> None:
            with mock.patch.object(T13, "committed", committed_with(
                    {f"{k}.json": v for k, v in files.items()})), \
                    self.assertRaisesRegex(R.Refused, why):
                R.opened_for(step, place)
        for step in ("final", "validation"):
            with mock.patch.object(T13, "committed", committed_with(
                    {"protocol.json": protocol, "validation.json": validation},
                    differs="pomdp/hybrid.py")), \
                    self.assertRaisesRegex(R.Refused, "hybrid.py differs from HEAD"):
                R.opened_for(step, place)
        refused("protocol.json is not committed", validation=validation)
        refused("protocol.json is not committed", "replay", validation=validation)
        refused("changed since the protocol", protocol={**protocol, "modules": other},
                validation=validation)
        refused("2200 or more", protocol={**protocol, "caps": {}}, validation=validation)
        refused("not what the protocol fixes.*caps", validation=validation, protocol={
            **protocol, "caps": {**protocol["caps"], "validation": 111}})
        refused("not what the protocol fixes.*plans", validation=validation, protocol={
            **protocol, "caps": {**protocol["caps"], "final": 2600}})
        refused("not what the protocol fixes.*transport", protocol={
            **protocol, "transport": {}}, validation=validation)
        refused("not what the protocol fixes.*prompt sha256", protocol={
            **protocol, "prompt sha256": "0"}, validation=validation)
        refused("validation.json is not committed", protocol=protocol)
        refused("changed since the validation", protocol=protocol,
                validation={**validation, "modules": other})
        stop = {**validation, "stop rule": {"reading": R.STOP}}
        refused("readings \\['stop'\\], and the approval names \\[\\]", protocol=protocol,
                validation=stop)
        refused("readings \\['above the cap'\\]", protocol=protocol,
                validation={**validation, "projection": above})
        refused("readings \\['above the cap'\\]", validation=validation,
                protocol={**protocol, "projection": above})
        refused("readings \\[\\], and the approval names \\['stop'\\]", validation=validation,
                protocol={**protocol, "approval": {"approved": DATE, "despite": [R.STOP]}})
        refused("--approved", validation=validation, protocol={
            **protocol, "approval": {"approved": None, "despite": []}})
        # with all of them in order the set is asked for, and only then; so it is when the approval
        # names the readings it goes against, and with a larger cap that the upper number fits
        larger = {**protocol, **R.fixed(place, R.capped(place, 2201))}
        for own, base, despite in (
                (validation, protocol, []), ({**validation, "projection": above}, larger, []),
                ({**stop, "projection": above}, protocol, [R.STOP, R.ABOVE])):
            with mock.patch.object(T13, "committed", committed_with({
                    "validation.json": own, "protocol.json": {
                        **base, "approval": {"approved": DATE, "despite": despite}}})), \
                    self.assertRaisesRegex(AssertionError, "opened"):
                R.opened_for("final", place)
        for own, date, despite, why in (
                ({**validation, "modules": other}, DATE, [], "since the validation"),
                (validation, None, [], "--approved"), (stop, DATE, [], "goes against"),
                (stop, DATE, [R.ABOVE], "goes against"),
                ({**stop, "projection": above}, DATE, [R.STOP], "goes against")):
            with mock.patch.object(T13, "committed", committed_with({"validation.json": own})), \
                    mock.patch.object(R, "RESULTS", pathlib.Path("docs/thesis/results/t14-none")), \
                    self.assertRaisesRegex(R.Refused, why):
                R.write_protocol(place, date, despite)

    def test_a_second_run_is_refused(self) -> None:
        """Whether its file is there or only in HEAD, before a condition is read."""
        with mock.patch.object(T13, "head_bytes", return_value=b"x"), \
                mock.patch.object(R, "RESULTS", pathlib.Path("docs/thesis/results/t14-none")):
            for run in ("validation", "final", "development_x"):
                with self.assertRaisesRegex(R.Refused, "the run was made"):
                    R.check_absent(R.Place(), run)

    def test_what_a_row_costs(self) -> None:
        """`rates` by hand: two null rows share their first request, one of them goes on with a
        revise and a second round; an injected row has a request that no arm shares."""
        def row(start: str, role: str, size: int) -> R.Row:
            return R.Row("s", True, R.GENERATED, start, role, "G8", "G8 seed 0", size, 8, 0)
        null, other, new = (row("G8:true", E.NULL, 100), row("G8:true", E.NULL, 20),
                            row("G8:x", E.NEW, 100))

        def replayed(own: R.Row, *arms: Any) -> R.Replayed:
            return R.Replayed(own, (), (), (), own.size, tuple(
                {"rounds": [{"requests": r} for r in rounds]} for rounds in arms))

        def request(own: R.Row, number: int, kind: str, *seconds: int) -> Json:
            return {"start": own.start, "evidence": own.evidence, "size": own.size,
                    "round": number, "kind": kind, "calls": len(seconds), "prompt_tokens": 10,
                    "completion_tokens": 1, "attempts": [{"seconds": s} for s in seconds]}

        def cost(*x: Any) -> Json:
            return dict(zip(R.QUANTITIES, x))
        found = R.rates([
            replayed(null, [["a", "b"], ["c"]], [["a", "b"]], [["a"]], [["a"]]),
            replayed(other, [["a"]], [["a"]], [["a"]], [["a"]]),
            replayed(new, [["d"]], [["d"]], [["d"]], [["e"]])], [
            request(null, 1, "repair", 4, 5, 6), request(null, 1, "repair_revise", 7),
            request(null, 2, "repair", 1, 8), request(new, 1, "repair", 9),
            request(new, 1, "repair", 2, 3)])
        self.assertEqual(found, {
            "generated, null": {
                "rows": 2, **cost(3, 6, 30, 3, "31.00"), "requests a row": 1.5, "calls a row": 3.0,
                "retries": 3, "without retries": cost(3, 3, 30, 3, "21.00"),
                "first requests, without retries": cost(1, 1, 10, 1, "6.00"),
                "sharing": {"used by the four arms": 11, "asked once": 3,
                            "shared by the arms of a row": 7, "shared by rows": 1}},
            "generated, injected": {
                "rows": 1, **cost(2, 3, 20, 2, "14.00"), "requests a row": 2.0, "calls a row": 3.0,
                "retries": 1, "without retries": cost(2, 2, 20, 2, "12.00"),
                "first requests, without retries": cost(2, 2, 20, 2, "12.00"),
                "sharing": {"used by the four arms": 4, "asked once": 2,
                            "shared by the arms of a row": 2, "shared by rows": 0}}})

    def test_the_projection(self) -> None:
        """By hand: 8 rows and 2 rows at the cost of a row; in the lower number no retry, and 4 of
        the 5 null rows without a first request of their own."""
        def cost(*x: Any) -> Json:
            return dict(zip(R.QUANTITIES, x))
        rate = {f"{name}, {group}": {
            "rows": 2, **cost(3, 4, 2000, 1000, "7.5"),
            "without retries": cost(3, 3, 2000, 1000, "6.0"),
            "first requests, without retries": cost(2, 2, 800, 400, "3.0")}
            for name in (R.JAM, R.GENERATED) for group in ("injected", "null")}
        counts = [("one", "A", "injected", 5, 5), ("one", "B", "null", 3, 1),
                  ("two", "B", "null", 2, 0)]
        usd = Fraction(50), Fraction(200)
        found = R.projection(rate, counts, 22, usd, False)

        def total(*x: Any) -> Json:
            return {**cost(*x[:5]), "hours": x[5], "USD": x[6]}
        self.assertEqual((found["rows"], found["upper"], found["lower"]), (
            10, total(15, 20, 10000, 5000, 38, 0.01, 1.5),
            total(11, 11, 8400, 4200, 24, 0.01, 1.26)))
        self.assertEqual([(x["stage"], x["rows"], x["upper"], x["lower"])
                          for x in found["stages"]], [
            ("one", 8, total(12, 16, 8000, 4000, 30, 0.01, 1.2),
             total(10, 10, 7200, 3600, 21, 0.01, 1.08)),
            ("two", 2, total(3, 4, 2000, 1000, 8, 0.0, 0.3), total(1, 1, 1200, 600, 3, 0.0, 0.18))])
        self.assertEqual(found["stages"][0]["parts"], [
            {"set": "A", "starts": "injected", "rows": 5,
             "first requests of their own": {"upper": 5, "lower": 5},
             "upper": cost(7.5, 10.0, 5000.0, 2500.0, 18.8),
             "lower": cost(7.5, 7.5, 5000.0, 2500.0, 15.0)},
            {"set": "B", "starts": "null", "rows": 3,
             "first requests of their own": {"upper": 3, "lower": 1},
             "upper": cost(4.5, 6.0, 3000.0, 1500.0, 11.2),
             "lower": cost(2.5, 2.5, 2200.0, 1100.0, 6.0)}])
        for cap, cut, expected in ((22, False, "fits"), (21, False, "above the cap"),
                                   (22, True, "not known: lower bound"),
                                   (21, True, "not known: lower bound")):
            x = R.projection(rate, counts, cap, usd, cut)
            self.assertEqual((x["reading"], x["cap"]), (expected, cap))
            self.assertEqual(x["what the numbers are"].startswith("no estimate"), cut)
            self.assertEqual(R.reading(x, 22), "not known: lower bound" if cut else "fits")
        with self.assertRaisesRegex(R.Refused, "no null row of Jam"):
            R.projection({k: v for k, v in rate.items() if k != "Jam, null"},
                         [("one", "A", "null", 1, 1)], 22, usd, False)

    def test_the_binding_says_what_is_read(self) -> None:
        """The two facts of `tests/t9_live.py` that the store rests on: the words of its error on a
        round with another number of LM calls, and that a call has at most the reserved attempts."""
        import inspect
        text = inspect.getsource(t9_live.LiveRepairWriter.complete)
        self.assertIn(R._SEVERAL_CALLS, text)
        self.assertIn("range(1 + TRANSPORT_RETRIES)", text)
        self.assertIn("connect", R.live.__code__.co_names)       # which its own tests run
        self.assertIsInstance(RepairReviseRequest, type)


class TestDevelopmentFile(InDirectory):
    def test_every_run_is_measured_or_says_why_not(self) -> None:
        plan = dataclasses.replace(R.development_plan(["G8/0/20/0,1"]))
        self.run_plan(plan, Counting(plan), "development_one")
        self.run_plan(plan, Counting(plan, seed=1), "development_two")
        path = self.replies / f"development_two{R.REPLY}"
        path.write_text(path.read_text(encoding="utf-8").replace('"calls":1', '"calls":2', 1),
                        encoding="utf-8")
        with mock.patch.object(R.Place, "path", lambda place, name: self.directory / name):
            R.development(R.Place(), 1)
        found = json.loads((self.directory / R.DEVELOPMENT_FILE).read_text(encoding="utf-8"))
        one, two = found["runs"]["development_one"], found["runs"]["development_two"]
        self.assertEqual((one["replays"], one["finished"], two["replays"]), (True, True, False))
        self.assertEqual(found["calls"], one["calls"] + two["calls"])
        self.assertIn("contradicts itself", two["reason"])


@unittest.skipUnless(FULL, "MAAOS_T14_FULL=1: the larger stand-in, with every report")
class TestLargeStandIn(unittest.TestCase):
    def test_two_regenerations(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            one, two = (R.Place(pathlib.Path(work) / n, "large") for n in ("one", "two"))
            most = T13.workers_of("auto")[0]
            R.scripted(one, most, lambda text: None if " of " in text[:12] else print(text))
            shutil.copytree(one.path(R.REPLIES), two.path(R.REPLIES))
            R.validate(two, 2, (Fraction(1), Fraction(1)))
            R.write_protocol(two, "2000-01-01")
            for which in R.RAW:
                R.write_raw(which, two, max(2, most // 2))
                R.evaluate(which, two, max(2, most // 2))
            for name in (R.VALIDATION_FILE, R.PROTOCOL_FILE, *R.RAW.values()):
                self.assertEqual(one.path(name).read_bytes(), two.path(name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
