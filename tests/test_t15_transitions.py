"""T15, amendment A.13, rows 9 to 13: one owner of a run, a stop that lasts, one writer of a file,
batches that say of what they are, and the limits of the study.

Small runs of the development domain, synthetic jobs, accounts in temporary folders, and processes
of the operating system where two of them have to meet. Nothing of the study is computed.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import resource
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any
from unittest import mock

from pomdp import deployment as DP
from tests import t15_data as D
from tests import t15_integrity as I
from tests import t15_runs as R
from tests import t15_stats as T
from tests.test_t15_runs import files, small
from tests.test_t15_stats import FORK, in_another_process

class Cut(BaseException):
    """The process is lost here."""


class Folder(unittest.TestCase):

    def setUp(self) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-transitions-")
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)


class TestOneOwnerOfARun(Folder):

    def new(self, name: str = "run") -> R.Run:
        return R.Run(self.root / name, small([("S1",)], horizon=10), R.qmdp())

    def test_a_second_replay_at_every_step_of_the_first(self) -> None:
        """Between the steps of a replay, and before each of its files, another process begins the same
        run: it is refused, it changes nothing, and what the first one makes is what one alone makes."""
        R.replay(self.new("alone"))
        run, said = self.new(), []

        def second() -> None:
            there = files(self.root / "run" / "raw")
            said.append(in_another_process(lambda: R.replay(self.new())))
            said.append(in_another_process(lambda: self.new().run()))
            self.assertEqual(files(self.root / "run" / "raw"), there)
        with contextlib.ExitStack() as stack:
            for name in ("begin", "_run", "run_open_loop", "assemble"):
                def step(*a: Any, real: Any = getattr(run, name), **k: Any) -> Any:
                    second()
                    out = real(*a, **k)
                    second()
                    return out
                stack.enter_context(mock.patch.object(run, name, step))
            R.replay(run)
        self.assertEqual(len(said), 16)
        self.assertEqual({x.split(":")[1] for x in said}, {" another process works in run"})
        self.assertEqual(files(run.raw), files(self.root / "alone" / "raw"))
        self.assertIn("the run is finished", in_another_process(lambda: R.replay(self.new())))
        R.evaluate(run.raw)
        published = files(run.raw)
        self.assertIn("the run is finished", in_another_process(lambda: R.replay(self.new())))
        with self.assertRaisesRegex(R.Refused, "the run is finished"):
            run.assemble([])
        self.assertEqual(files(run.raw), published)
        I.verify(run.raw, fixture=True)

    def test_a_cut_between_the_last_seals(self) -> None:
        """The raw files are sealed and the deployments are not. The next replay writes the one seal,
        and no file that is sealed; one that was changed in between stops it."""
        R.replay(self.new("alone"))
        real = I.seal

        def seal(folder: Path, kind: str) -> None:
            if kind == "deployments":
                raise Cut
            real(folder, kind)
        with mock.patch.object(I, "seal", seal), self.assertRaises(Cut):
            R.replay(self.new())
        raw = self.root / "run" / "raw"
        before = {p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns)
                  for p in raw.iterdir()}
        shutil.copytree(raw.parent, self.root / "changed" / "run")
        R.replay(self.new())
        after = {p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns)
                 for p in raw.iterdir()}
        self.assertEqual(set(after) - set(before), {I.manifest_name("deployments")})
        self.assertEqual({n: after[n] for n in before}, before)
        self.assertEqual(files(raw), files(self.root / "alone" / "raw"))
        row = self.root / "changed" / "run" / "raw" / "unit_arms.jsonl.gz"
        row.write_bytes(row.read_bytes() + b" ")
        with self.assertRaisesRegex(I.IntegrityError, "unit_arms.jsonl.gz is not the file"):
            R.replay(self.new("changed/run"))
        self.assertFalse((row.parent / I.manifest_name("deployments")).exists())


class TestAProtocolThatIsNone(Folder):

    def test_it_is_refused_and_nothing_is_made(self) -> None:
        """A.13, 6. `protocol.json` that is no value, or a value of another kind: the command refuses it
        by its own error and the folder stays as it is."""
        run = R.Run(self.root / "run", small([("P",)], horizon=10), R.qmdp())
        R.replay(run)
        path = run.raw / "protocol.json"
        good = path.read_bytes()
        value = json.loads(good)
        for data in (b"", b"[]\n", b"1\n", b"null\n", b"{}\n", b"[" * 100_000, b"\xff", b"NaN\n",
                     good[:-9], b'{"set":[]}\n', b'{"set":null}\n', b'{"set":{"a":1}}\n',
                     *(DP.canonical({k: v for k, v in value.items() if k != name}) + b"\n"
                       for name in value),
                     *(DP.canonical({**value, name: wrong}) + b"\n" for name in value
                       for wrong in ([], 1.5, None) if wrong != value[name])):
            path.write_bytes(data)
            before = {p.relative_to(self.root): p.read_bytes()
                      for p in self.root.rglob("*") if p.is_file()}
            with self.subTest(data[:60]), self.assertRaises((R.Refused, I.IntegrityError)):
                R.main(["evaluate", "--fixture", "--solver", "qmdp", "--out", str(self.root / "run")])
            self.assertEqual({p.relative_to(self.root): p.read_bytes()
                              for p in self.root.rglob("*") if p.is_file()}, before)
        path.write_bytes(good)
        with contextlib.redirect_stdout(io.StringIO()):
            R.main(["evaluate", "--fixture", "--solver", "qmdp", "--out", str(self.root / "run")])


class TestOneWriter(Folder):

    def test_two_writers_who_meet(self) -> None:
        """Each comes to the last step while the other one is there. Of other bytes one is refused and
        the file is that of the first; the same bytes are no conflict."""
        for mine, theirs in ((b"A", b"B"), (b"A", b"A")):
            path, real = self.root / f"out-{theirs.decode()}", os.link

            def write() -> None:
                with mock.patch.object(os, "link", real):
                    D.write_once(path, theirs)

            def link(a: Any, b: Any) -> None:
                self.assertEqual(in_another_process(write), "")
                real(a, b)
            with self.subTest(theirs=theirs), mock.patch.object(os, "link", link):
                if mine == theirs:
                    D.write_once(path, mine)
                else:
                    with self.assertRaisesRegex(FileExistsError, "there with other bytes"):
                        D.write_once(path, mine)
                self.assertEqual(path.read_bytes(), theirs)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"out-A", "out-B"})

    def test_many_writers_at_once(self) -> None:
        for round_ in range(10):
            path, gate = self.root / f"out-{round_}", FORK.Barrier(4)
            said: Any = FORK.Queue()

            def write(k: int) -> None:
                gate.wait()
                try:
                    D.write_once(path, bytes([k]) * 1000)
                    said.put(k)
                except FileExistsError:
                    said.put(None)
            all_ = [FORK.Process(target=write, args=(k,)) for k in range(4)]
            for p in all_:
                p.start()
            won = [said.get(timeout=30) for _ in all_]
            for p in all_:
                p.join()
            one, = (k for k in won if k is not None)
            self.assertEqual(path.read_bytes(), bytes([one]) * 1000)
        self.assertEqual(len(list(self.root.iterdir())), 10)


def counted(x: int) -> "Counter[str]":
    return Counter(ok=x)


class TestTheAccount(Folder):

    def setUp(self) -> None:
        super().setUp()
        self.path = self.root / "account.jsonl"

    def spent(self, to: float) -> None:
        """Batches that ended, up to this total."""
        account = T.Account(self.path)
        account._append("reserved", "before", 1.0, T.unseen(3))
        account._append("used", "before", to - T.before_the_account())

    def batch(self, begin: float, reading: float, hours: float = 0.001) -> str:
        """A batch with one reading of the clock, by the code of the account."""
        self.spent(begin)
        clock = iter((0.0, reading * 3600, reading * 3600))
        account = T.Account(self.path)
        with mock.patch.object(T, "consumed", lambda: next(clock)):
            try:
                account.run("x", hours, lambda: account._read("x", 3), 3)
            except T.OverBudget as error:
                return str(error)
        return ""

    def test_a_stop_holds_after_a_cut_at_every_line(self) -> None:
        """The reading that stops a batch is below the ceiling by less than the margin. Whichever of
        its lines was the last one, no pass goes on, and the next launch says that the study is over.
        A batch that ends below that line leaves the study open at every line."""
        margin = T.unseen(3)
        for reading, over in ((20 - margin - 19.9 + 1e-6, True), (20 - margin - 19.9 - 1e-6, False),
                              (0.05, False)):
            self.path.unlink(missing_ok=True)
            said = self.batch(19.9, reading)
            self.assertEqual(bool(said), over)
            lines = self.path.read_bytes().splitlines(keepends=True)
            kinds = [json.loads(x)["kind"] for x in lines]
            self.assertEqual(kinds, ["reserved", "used", "reserved", "seen", "used", *(
                ["overrun"] if over else [])])
            for n in range(3, len(lines) + 1):
                for which in T.PASSES:
                    self.path.write_bytes(b"".join(lines[:n]))
                    with self.subTest(reading=reading, lines=kinds[:n], which=which):
                        due, account = over and n >= 4, T.Account(self.path, which=which)
                        self.assertIs(account.over(), due)
                        if not due:
                            with account.alone():
                                pass
                            continue
                        with self.assertRaisesRegex(T.OverBudget, "the study is over"):
                            with account.alone():
                                self.fail("a pass went on")
                        self.assertEqual(account.lines()[-1]["kind"], "overrun")
                        ended = self.path.read_bytes()
                        with self.assertRaises(T.OverBudget), account.alone():
                            pass
                        self.assertEqual(self.path.read_bytes(), ended)       # it is said once

    def test_a_refused_forecast_is_no_stop(self) -> None:
        self.spent(19.9)
        with self.assertRaisesRegex(T.OverBudget, "reserved"):
            T.Account(self.path).run("x", 0.5, self.fail, 3)
        self.assertFalse(T.Account(self.path).over())
        self.assertEqual(len(T.Account(self.path).lines()), 2)

    def test_lines_that_are_none(self) -> None:
        self.spent(3.0)
        good = self.path.read_bytes()
        line = json.loads(good.splitlines()[0])
        for bad in (b"[]", b"1", b"null", b'"x"', b"{}", b"\xff\xfe", b"[" * 100_000, b"NaN", b"",
                    json.dumps({**line, "processor-hours": float("inf")}).encode(),
                    json.dumps({**line, "margin": float("inf")}).encode(),
                    json.dumps({**line, "margin": float("nan")}).encode(),
                    json.dumps({**line, "ceiling": float("nan")}).encode(),
                    json.dumps({**line, "ceiling": 20.5}).encode(),
                    json.dumps({k: v for k, v in line.items() if k != "ceiling"}).encode(),
                    json.dumps({**line, "processor-hours": 1}).encode(),
                    json.dumps({**line, "pass": ["original"]}).encode(),
                    json.dumps({**line, "more": 1}).encode()):
            self.path.write_bytes(good + bad + b"\n")
            for use in (lambda: T.Account(self.path).over(), lambda: T.Account(self.path).used(),
                        lambda: T.Account(self.path).alone().__enter__()):
                with self.subTest(bad[:40]), self.assertRaises(T.Malformed):
                    use()
            self.assertEqual(self.path.read_bytes(), good + bad + b"\n")
        self.path.unlink()
        self.path.mkdir()                                 # a folder in its place
        for use in (lambda: T.Account(self.path).over(), lambda: T.Account(self.path).used()):
            with self.assertRaises(T.Malformed):
                use()

    def account(self, which: str = T.PASSES[0], prepared: str = "1" * 64) -> T.Account:
        return T.Account(self.path, prepared, which)

    def test_a_batch_of_another_pass(self) -> None:
        """What a pass kept, in the folder of another one; with its name changed; without the line of
        the account; and damaged. None is counted, and nothing is computed for it."""
        first = self.account()
        with mock.patch.object(first, "_watched", return_value=[counted(4)]):
            self.assertEqual(first._once("batch", "demo", 0.0, counted, [4], 1), [counted(4)])
        path, = first._kept().glob("*.json")
        good, kept = path.read_bytes(), json.loads(path.read_bytes())

        def refused(account: T.Account, why: str) -> None:
            with mock.patch.object(account, "_watched", side_effect=AssertionError):
                with self.assertRaisesRegex(T.Malformed, why):
                    account._once("batch", "demo", 0.0, counted, [4], 1)
                with self.assertRaisesRegex(T.Malformed, why):
                    account.left("demo", 1.0)
        for which in T.PASSES[1:]:
            other = self.account(which)
            other._kept().mkdir(parents=True)
            place = other._kept() / path.name
            place.write_bytes(good)
            refused(other, "of another pass, procedure or input")
            place.write_text(json.dumps({**kept, "of": {**kept["of"], "pass": which}}))
            refused(other, f"no reservation of the pass {which!r}")
        none = [{"ok": True}]
        damaged, another = "is not whole", "of another pass, procedure or input"
        for name, change, why in (
                ("a count", {"gave": [{"ok": 5}]}, damaged),
                ("a count that is none", {"gave": none, "sha256": T.counts_digest(none)}, damaged),
                ("a forecast", {"forecast": float("inf")}, damaged),
                ("no forecast", {"forecast": None}, damaged), ("more", {"more": 1}, damaged),
                ("its work", {"of": {**kept["of"], "work": "0" * 64}}, damaged),
                ("its versions", {"of": {**kept["of"], "environment": {}}}, another),
                ("its procedure", {"of": {**kept["of"], "source": "0" * 64}}, another),
                ("its input", {"of": {**kept["of"], "input": "2" * 64}}, another),
                ("one more in its name", {"of": {**kept["of"], "more": 1}}, another),
                ("nothing", {"of": None}, "what is kept of a batch")):
            path.write_text(json.dumps({**kept, **change}))
            with self.subTest(name):
                refused(self.account(), why)
        for data in (b"", b"[]", b"[" * 100_000, b"\xff", good[:-9]):
            path.write_bytes(data)
            refused(self.account(), "what is kept of a batch")
        path.write_bytes(good)
        with mock.patch.object(T, "consumed", lambda: 0.0):
            self.assertEqual(self.account()._once("batch", "demo", 0.0, counted, [4], 1), [counted(4)])

    def test_the_limits_of_a_pass(self) -> None:
        """At most three workers, each with the address space of a worker, and the watchdog asked at
        every reading: when the memory is short the batch ends and is charged, and the study goes on."""
        for workers in (0, 4, 24):
            with self.assertRaisesRegex(ValueError, "one to 3 worker"):
                self.account().batches("x", lambda job: 0.001, workers)
        limits, pipe = [], mock.Mock()                        # not from outside: a test can have one
        with mock.patch.object(T.resource, "setrlimit", lambda which, x: limits.append((which, x))):
            for most, due in ((resource.RLIM_INFINITY, 4_000_000 * 1024), (2 ** 30, 2 ** 30)):
                with mock.patch.object(T.resource, "getrlimit", lambda _, most=most: (0, most)):
                    T._labour(pipe, counted, [1])
                self.assertEqual(limits.pop(), (resource.RLIMIT_AS, (due, due)))

        def short() -> None:
            raise MemoryError("the memory is short")
        tight = T.Account(self.path, "1" * 64, watch=short)
        with self.assertRaisesRegex(MemoryError, "short"), tight.alone():
            tight.batches("y", lambda job: 0.001, 1)(counted, [1])
        self.assertEqual((tight.lines()[-1]["kind"], tight.over()), ("used", False))

    def test_the_finished_stages_are_not_begun_again(self) -> None:
        for flag in ("--map", "--benchmark"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as said, \
                    mock.patch.object(T, "calibration_map", self.fail), mock.patch.object(
                    T, "benchmark", self.fail):
                T.main([flag, "--out", str(self.root / "no")])
            self.assertIn("--outside-the-account", said.getvalue())
        self.assertFalse((self.root / "no").exists())


if __name__ == "__main__":
    unittest.main()
