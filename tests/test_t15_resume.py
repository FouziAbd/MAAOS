"""T15 S8, amendment A.13, rows 1 to 4: a run that loses its process goes on from what it recorded.

Every cut here is the loss of a process: a child that is forked for the run ends with `os._exit`
before or after one of its writes to the disk, or is killed from outside with its workers. What is
expected is the run without the cut. When a fault or a failed look does not come again (the fault is
given once over all the processes of a case), the end is the run that has it. It is the run without
it at one cut alone: before the first write after what failed, which has to be the one that says so.

Development data and the policies of the tests, under the guard of `tests.test_t15_runs`.
`MAAOS_T15_FULL=1` takes the state of the disk at every write of the run in the place of a loss.
"""
from __future__ import annotations

import collections
import contextlib
import functools
import json
import os
import re
import shutil
import signal
import time
import traceback
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple
from unittest import mock

from pomdp import deployment as DP
from pomdp import session as N
from pomdp import store as S
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_runs as R
from tests import test_t15_runs as base
from tests.test_t15_loop import MonitorFails, PlannerFails
from tests.test_t15_runs import (
    JAM,
    TWICE,
    WRONG,
    Clock,
    Provider,
    evaluated,
    files,
    repaired,
    small,
    stream,
)

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
CUT, WRONG_END, COPIES = 9, 3, 100
setUpModule = base.setUpModule
Inject = Callable[[Path], Any]


# ── a process that is lost ──────────────────────────────────────────────────────────────────
class Write(NamedTuple):
    """A write to the disk: the name of the file and which one of the writes to that name it is."""
    name: str
    nth: int


@contextlib.contextmanager
def watched(at: Callable[[Write, str], None]) -> Iterator[None]:
    """Tell `at` of every write, before and after it: a line of a journal is written, a file or a
    directory is synchronized, a file gets its name, or a file or a directory is removed."""
    counts: Dict[str, int] = collections.Counter()
    append, moves, removals = S.Journal.append, ("replace", "rename", "link"), ("unlink", "rmdir")

    def told(kind: str, path: Any, act: Callable[[], None]) -> None:
        name = f"{kind}: " + re.sub(r"^\.tmp-.*|^[0-9a-f]{64}$|^raw-.*", "a file",
                                    os.path.basename(path))
        write = Write(name, counts[name])
        counts[name] += 1
        at(write, "before")
        act()
        at(write, "after")

    def fsync(f: int) -> None:
        told("on disk", os.readlink(f"/proc/self/fd/{f}"), lambda: None)

    def appended(journal: S.Journal, record: Any, durable: bool = True) -> None:
        told("written", journal.path, lambda: append(journal, record, durable))

    def moved(real: Any, source: Any, target: Any, **more: Any) -> None:
        told("named", target, lambda: real(source, target, **more))

    def removed(real: Any, path: Any, **more: Any) -> None:
        told("removed", path, lambda: real(path, **more))
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch("os.fsync", fsync))
        stack.enter_context(mock.patch.object(S.Journal, "append", appended))
        for names, act in ((moves, moved), (removals, removed)):
            for name in names:
                stack.enter_context(mock.patch(f"os.{name}", functools.partial(
                    act, getattr(os, name))))
        yield


def forked(work: Callable[[], None]) -> int:
    """The process id of a child that does the work. It never comes back from here."""
    child = os.fork()
    if child == 0:
        code = WRONG_END
        try:
            work()
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(code)
    return child


def lost_at(work: Callable[[], None], write: Write, side: str) -> bool:
    """Whether the process that does the work was lost at the write; else the work was done."""
    def at(here: Write, when: str) -> None:
        if (here, when) == (write, side):
            os._exit(CUT)

    def child() -> None:
        with watched(at):
            work()
    code = os.waitstatus_to_exitcode(os.waitpid(forked(child), 0)[1])
    assert code in (0, CUT), f"the process ended with {code}"
    return code == CUT


def writes_of(work: Callable[[], None]) -> List[Write]:
    out: List[Write] = []
    with watched(lambda write, when: out.append(write) if when == "before" else None):
        work()
    return out


# ── what does not come again ────────────────────────────────────────────────────────────────
def once(root: Path, name: str) -> bool:
    """True for the first process and time that comes here, over all the processes of a case."""
    try:
        (root / name).open("x").close()
    except FileExistsError:
        return False
    return True


def episode_fault(which: Callable[[Dict[str, Any]], bool], loop_class: Any = MonitorFails) -> Inject:
    """The episode that `which` picks ends with a fault, the first time that it runs."""
    def inject(root: Path) -> Any:
        real = L.run_episode

        def run(*given: Any, **named: Any) -> L.Ran:
            if which(named) and once(root, "fired"):
                named["loop_class"] = loop_class
            return real(*given, **named)
        return mock.patch.object(L, "run_episode", run)
    return inject


def learning(arm: str, position: int) -> Callable[[Dict[str, Any]], bool]:
    return lambda named: str(named.get("unit")).endswith(f"/{arm}") and named["position"] == position


def stage_fault(root: Path) -> Any:
    """The first transaction with a change cannot be staged, the first time."""
    real = DP.DeploymentStore.stage

    def stage(store: Any, bodies: Any, **named: Any) -> Any:
        if any(b["kind"] == "change" for b in bodies) and once(root, "fired"):
            raise OSError("transient")
        return real(store, bodies, **named)
    return mock.patch.object(DP.DeploymentStore, "stage", stage)


def solver_fault(model: str) -> Inject:
    """The model with this digest gets no policy, with others and then alone, once. It is named by
    itself, because after a cut the arms ask for their models in another order."""
    def inject(root: Path) -> Any:
        real, tried = R.qmdp(), [0]

        def batch(tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
            out: List[Optional[bytes]] = []
            for t, policy in zip(tables, real.batch(tables, settings)):
                if DP.sha256(t) == model and not (root / "fired").exists():
                    tried[0] += 1
                    policy = None
                    if tried[0] == 2:
                        once(root, "fired")
                out.append(policy)
            return out
        return mock.patch.object(R, "qmdp", lambda: real.__class__(real.kind, real.settings, batch))
    return inject


def nothing_fails(root: Path) -> Any:
    return contextlib.nullcontext()


def written_down(folder: Path) -> bool:
    """Whether the disk had what failed once: a unit that is over has it in its part, and one that is
    under way in one of its files."""
    if any(folder.glob("work/*/part.json")) or any(folder.glob("parts/*.json")) or (
            folder / "unsolved.jsonl").exists():
        return True
    said = b"".join(p.read_bytes() for p in folder.rglob("*.jsonl"))
    return any(x in said for x in (b'"fault":"A"', b'"fault":"B"', b'"kind":"failed"'))


# ── one unit, cut at its writes ─────────────────────────────────────────────────────────────
LONG = small([("P", "S1")], horizon=20, episodes=(1, 2), held_out=2)
SHORT = small([("P", "S1")], episodes=(1, 3), held_out=2)


class Case(base.Case):

    def first_model(self, arm: str) -> str:
        """The digest of the model that the first look of an arm of `LONG` deploys."""
        R.replay(R.Run(self.root / "models", LONG, R.qmdp()))
        return next(str(x["record"]["tables_sha256"])
                    for x in V.RawRun.load(self.root / "models" / "raw").deployments
                    if (x["arm"], x["receipt"]["sequence"]) == (arm, 2))


class TestEveryWrite(Case):
    """A run of one unit with two arms, evaluated and with held-out episodes, is lost at a write and
    is opened again. The default suite takes some of the kinds of writes, one occurrence of each,
    before or after it, and the first writes after what fails; `MAAOS_T15_FULL=1` takes every write,
    from copies of the disk."""

    def replayed(self, folder: Path, inject: Inject, protocol: Json,
                 live: Optional[R.Live] = None) -> None:
        with inject(folder.parent):
            R.replay(R.Run(folder, protocol, R.qmdp()), live)

    def place(self, name: str) -> Path:
        (self.root / name).mkdir()
        return self.root / name / "run"

    def case(self, name: str, write: Write, side: str, inject: Inject, protocol: Json,
             live: Optional[R.Live] = None) -> Tuple[Dict[str, bytes], bool]:
        """The raw files of a run that was lost at a write, and whether what fails once had failed
        and nothing on the disk says so."""
        folder = self.root / name / "run"
        if not folder.parent.is_dir():                   # else it is a copy that was made there
            folder.parent.mkdir()
            self.assertTrue(lost_at(lambda: self.replayed(folder, inject, protocol, live), write,
                                    side))
        gone = (folder.parent / "fired").exists() and not written_down(folder)
        try:
            self.replayed(folder, inject, protocol, live)
        except R.Refused as error:                       # what was cut was the last write of all
            self.assertRegex(str(error), "the run is finished")
        self.assertFalse((folder / "work").is_dir() and any((folder / "work").iterdir()))
        out = files(folder / "raw")
        shutil.rmtree(folder.parent)
        return out, gone

    def every(self, inject: Inject, protocol: Json, live: Optional[R.Live] = None, step: int = 1
              ) -> None:
        """Cut at the writes, go on, and compare with the run that was not cut."""
        whole, clean = self.place("whole"), self.place("clean")
        writes: List[Write] = []
        since: List[Write] = []                           # what failed

        def at(write: Write, side: str) -> None:
            if side == "before":
                writes.append(write)
                if (whole.parent / "fired").exists():
                    since.append(write)
        with watched(at):
            self.replayed(whole, inject, protocol, live)
        self.replayed(clean, nothing_fails, protocol, live)
        first = [(w, "before") for w in since[:1]]
        due, without = files(whole / "raw"), files(clean / "raw")
        self.assertEqual(due != without, inject is not nothing_fails)
        if FULL:
            chosen = first + [(w, side) for w in writes for side in ("before", "after")
                              if side == "after" or w.name.startswith("named")]
        else:
            last = {w.name: w.nth for w in writes if w.name.startswith(("on disk", "named"))}
            part = next(w for w in writes[::-1] if w.name == "named: unit_0.json")
            chosen = first + [(w, "after") for w in since[1:4]] + [(part, "before")] * bool(since) + [
                (Write(name, last[name] * (i % 3) // 2), ("before", "after")[i // 3 % 2])
                for i, name in enumerate(sorted(last))][::step]
        for begin in range(0, len(chosen), COPIES):
            some = {cut: f"cut-{begin + i}" for i, cut in enumerate(chosen[begin:begin + COPIES])}
            if FULL:
                self.copies(some, inject, protocol, live)
            for (write, side), name in some.items():
                with self.subTest(write=write, side=side):
                    found, gone = self.case(name, write, side, inject, protocol, live)
                    self.assertEqual(gone, [(write, side)] == first)
                    self.assertEqual(found, without if gone else due)

    def copies(self, some: Dict[Tuple[Write, str], str], inject: Inject, protocol: Json,
               live: Optional[R.Live]) -> None:
        """One run, and what the disk has at each of these writes. For the files it is the same as
        the loss of the process there: what was written is in them, what was not is not."""
        folder = self.place("running")

        def at(write: Write, side: str) -> None:
            if (write, side) in some:
                shutil.copytree(folder.parent, self.root / some[write, side])
        with watched(at):
            self.replayed(folder, inject, protocol, live)
        shutil.rmtree(folder.parent)

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_nothing_fails(self) -> None:
        self.every(nothing_fails, LONG)

    def test_a_learning_episode_with_a_fault_of_class_b(self) -> None:
        self.every(episode_fault(learning("S1", 6)), LONG, step=2)

    def test_a_learning_episode_with_a_fault_of_class_a(self) -> None:
        self.every(episode_fault(learning("P", 2), PlannerFails), SHORT, step=5)

    def test_an_evaluation_episode_with_a_fault(self) -> None:
        seed = D.evaluation_seed(D.DEVELOPMENT, 0, D.EVALUATED[N.HORIZON][0] + 1)
        self.every(episode_fault(lambda named: named["seed"] == seed), SHORT, step=5)

    def test_a_held_out_episode_with_a_fault(self) -> None:
        seed = D.held_out_seed(D.DEVELOPMENT, 0, 1)
        self.every(episode_fault(lambda named: named["seed"] == seed), SHORT, step=5)

    def test_a_look_that_could_not_be_staged(self) -> None:
        self.every(stage_fault, SHORT, step=5)

    def test_a_model_without_a_policy(self) -> None:
        """The model of S1. Between what the solver said and S1, which is told of it, P deploys."""
        self.every(solver_fault(self.first_model("S1")), LONG, step=5)


# ── requests ────────────────────────────────────────────────────────────────────────────────
ASKING = small([("L", "H1")], horizon=20, episodes=(1, 2), held_out=2)


class TestRequests(TestEveryWrite):
    """The same with two arms that ask: replays of a live pass, and the live pass itself, with a
    made-up provider whose answer is a function of the request."""

    def live(self, folder: Path, provider: Any, name: str = "work") -> Json:
        clock = Clock()
        return R.collect(R.Run(folder.parent / name, ASKING, R.qmdp(), live=True),
                         R.Live(folder.parent / "live"), provider, {}, clock=clock,
                         sleep=clock.sleep)

    def test_a_replay(self) -> None:
        self.live(self.place("asked"), Provider(repaired))
        live = R.Live(self.root / "asked" / "live")
        self.every(nothing_fails, ASKING, live, step=3)

    def test_a_replay_with_a_fault(self) -> None:
        """Of a run whose live pass had the same fault. Between the round of L and its deployment the
        work of H1 is lost: what L had been answered is not lost with it."""
        inject = episode_fault(learning("H1", 13))
        asked = self.place("asked")
        with inject(asked.parent):
            self.live(asked, Provider(repaired))
        folder, whole = self.place("cut"), self.place("whole")
        live = R.Live(asked.parent / "live")
        self.replayed(whole, inject, ASKING, live)
        self.assertTrue(lost_at(lambda: self.replayed(folder, inject, ASKING, live),
                                Write("on disk: requests.jsonl", 1), "after"))
        self.replayed(folder, inject, ASKING, live)
        self.assertEqual(files(folder / "raw"), files(whole / "raw"))

    def test_a_live_pass(self) -> None:
        """Lost at a write of the ledger, of an answer and of a journal: the pass that goes on sends
        what was not answered and nothing else, and its answers and its requests are the same."""
        whole = self.place("whole")
        asked = Provider(repaired)
        writes = writes_of(lambda: self.live(whole, asked) and None)
        every = R.Answers(whole.parent / "live" / "answers")
        kinds = {w.name: w.nth for w in writes}
        self.assertLessEqual({"on disk: ledger.jsonl", "on disk: unit_0.jsonl",
                              "on disk: requests.jsonl", "on disk: unit.jsonl"}, set(kinds))
        chosen = [(w, side) for w in writes for side in ("before", "after")
                  if w.name.startswith("on disk: ") and w.name.endswith(".jsonl")]
        if not FULL:
            chosen = [(Write(f"on disk: {name}.jsonl", n), side) for name, n, side in (
                ("ledger", 1, "after"), ("unit_0", 0, "before"), ("unit_0", 1, "after"),
                ("requests", 0, "after"), ("unit", 1, "after"), ("episodes", 14, "after"))]
        for i, (write, side) in enumerate(chosen):
            with self.subTest(write=write, side=side):
                folder = self.place(f"live-{i}")
                self.assertTrue(lost_at(lambda: self.live(folder, Provider(repaired)) and None,
                                        write, side))
                before = R.Answers(folder.parent / "live" / "answers")
                there = len(before.of(0)) if 0 in before.units() else 0
                rest = Provider(repaired)
                said = self.live(folder, rest)
                self.assertEqual(there + len(rest.records), len(asked.records))
                found = R.Answers(folder.parent / "live" / "answers")
                self.assertEqual({k: x["answer"] for k, x in found.of(0).items()},
                                 {k: x["answer"] for k, x in every.of(0).items()})
                self.assertEqual(said["logical requests"], len(asked.records))
                R.replay(R.Run(folder.parent / "replay", ASKING, R.qmdp()),
                         R.Live(folder.parent / "live"))
                shutil.rmtree(folder.parent)
        self.assertGreater(len(asked.records), 1)


for _name in [n for n in vars(TestEveryWrite) if n.startswith("test_")]:
    setattr(TestRequests, _name, None)                    # they are run once, by `TestEveryWrite`


# ── workers ─────────────────────────────────────────────────────────────────────────────────
TWO = small([("P", "S1"), ("S1", "P")], (WRONG, TWICE), horizon=40, episodes=(1, 1, 1, 2),
            held_out=2)


class TestWorkers(base.Case):

    def run_(self, name: str) -> R.Run:
        return R.Run(self.root / name, TWO, R.qmdp())

    def test_killed_with_its_workers_and_on_with_another_number_of_them(self) -> None:
        """The main process is killed at an episode; its workers end by themselves. Then the run
        goes on with none, one and two workers, twice."""
        R.replay(self.run_("whole"))
        due = files(self.root / "whole" / "raw")
        for workers, then in ((2, (0, 1)), (1, (2, 0))):
            with self.subTest(workers=workers):
                folder = self.root / f"killed-{workers}"

                def lines() -> int:
                    return sum(p.read_bytes().count(b"\n")
                               for p in folder.glob("work/*/*/harness/episodes.jsonl"))
                for n, hands in enumerate((workers, then[0])):
                    child = forked(lambda: R.replay(self.run_(folder.name), workers=hands))
                    until = time.monotonic() + 60
                    while lines() < 30 * (n + 1) and time.monotonic() < until:
                        time.sleep(0.005)
                    os.kill(child, signal.SIGKILL)
                    self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]),
                                     -signal.SIGKILL)
                    self.free(folder)
                self.assertLess(lines(), 160)
                R.replay(self.run_(folder.name), workers=then[1])
                self.assertEqual(files(folder / "raw"), due)
                times = json.loads((folder / "raw" / "times_raw.json").read_bytes())["units"]
                opened = [a["opened at"] for u in times.values() for a in u.values()]
                self.assertTrue(all(x[0] == 0 and x == sorted(x) for x in opened))
                self.assertGreater(max(map(len, opened)), 1)

    def test_a_worker_that_outlives_its_run(self) -> None:
        """The main process is killed while its workers stand still in a unit. A run that begins then
        is refused at that unit and changes nothing of it; the workers go on, write, and end. After
        them the run goes on, to the files of a run without a cut."""
        R.replay(self.run_("whole"))
        folder = self.root / "outlived"
        child = forked(lambda: R.replay(self.run_(folder.name), workers=2))
        workers: List[int] = []
        until = time.monotonic() + 60
        try:
            while time.monotonic() < until:
                if len([*folder.glob("work/*/*/harness/episodes.jsonl")]) >= 2:
                    workers = [pid for pid in map(int, Path(
                        f"/proc/{child}/task/{child}/children").read_text().split())
                        if b"spawn_main" in Path(f"/proc/{pid}/cmdline").read_bytes()]
                    for pid in workers:
                        os.kill(pid, signal.SIGSTOP)
                    if self.held(folder):
                        break
                    for pid in workers:
                        os.kill(pid, signal.SIGCONT)
                time.sleep(0.005)
            else:
                self.fail("no worker was in a unit")
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            held = self.held(folder)
            there = {name: files(folder / "work" / name) for name in held}
            for hands in (0, 1):
                with self.assertRaisesRegex(
                        (R.Refused, R.WorkerFailed), "another process works in development-"):  # type: ignore[arg-type]
                    R.replay(self.run_(folder.name), workers=hands)
            self.assertEqual({name: files(folder / "work" / name) for name in held}, there)
            self.assertFalse((folder / "raw" / I.manifest_name("raw")).exists())
        finally:
            for pid in workers:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGCONT)
        self.free(folder)
        R.replay(self.run_(folder.name))
        self.assertEqual(files(folder / "raw"), files(self.root / "whole" / "raw"))

    def held(self, folder: Path) -> List[str]:
        """The directories of units that a process has."""
        out = []
        for work in folder.glob("work/*"):
            try:
                os.close(R.locked(work))
            except R.Refused:
                out.append(work.name)
        return out

    def free(self, folder: Path) -> None:
        """Wait until no worker of a killed run has the directory of a unit."""
        until = time.monotonic() + 60
        for work in folder.glob("work/*"):
            while time.monotonic() < until:
                try:
                    os.close(R.locked(work))
                    break
                except R.Refused:
                    time.sleep(0.02)
            else:
                self.fail("a worker outlived its run")

    def test_two_processes_do_not_work_on_one_unit(self) -> None:
        run = self.run_("a")
        first = R.Working(run.job, run.units[0], R._nobody, lambda: None)
        said = files(run.job.work)
        child = forked(lambda: self.assertRaises(R.Refused, R.replay, self.run_("a")))
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 0)
        self.assertEqual({k: v for k, v in files(run.job.work).items() if k.startswith(
            "development-0/")}, said)
        first.close()
        R.replay(self.run_("a"))


# ── what cannot go on ───────────────────────────────────────────────────────────────────────
class TestRefused(Case):
    """The directory of a unit whose files do not agree stays as it is, and the run does not end."""

    def cut(self, name: str = "a", at: Write = Write("on disk: episodes.jsonl", 33)) -> Path:
        """A run that was lost in the 14th learning episode of its second arm."""
        folder = self.root / name
        self.assertTrue(lost_at(lambda: R.replay(R.Run(folder, LONG, R.qmdp())), at, "after"))
        return folder

    def refused(self, folder: Path, what: str) -> None:
        before = files(folder)
        for workers in (0, 1):
            with self.assertRaisesRegex((R.Refused, R.WorkerFailed), what):
                R.replay(R.Run(folder, LONG, R.qmdp()), workers=workers)
        self.assertEqual(files(folder), before)
        self.assertEqual((list(folder.glob("parts/*")), (folder / "raw" / "manifest_raw.json"
                                                         ).exists()), ([], False))

    def test_files_that_do_not_agree(self) -> None:
        def without_last(path: Path) -> None:
            lines = path.read_bytes().splitlines(keepends=True)
            path.write_bytes(b"".join(lines[:-1]))

        def changed(old: bytes, new: bytes) -> Callable[[Path], None]:
            def change(path: Path) -> None:
                self.assertIn(old, path.read_bytes())
                path.write_bytes(path.read_bytes().replace(old, new, 1))
            return change
        unit = "work/development-0/"
        cases: List[Tuple[str, Callable[[Path], None], str]] = [
            (unit + "S1/harness/episodes.jsonl", lambda p: p.write_bytes(b""), "0 episodes were kept"),
            (unit + "P/harness/episodes.jsonl", without_last, "19 episodes were kept"),
            (unit + "S1/harness/episodes.jsonl", changed(b'"end":"goal_reached"', b'"end":"faulted"'),
             "is another one in another store"),
            (unit + "P/harness/episodes.jsonl", changed(b'"fault":null', b'"fault":"A"'),
             "the faults"),
            (unit + "S1/replay/replay.jsonl", lambda p: p.unlink(), "0 can be replayed"),
            (unit + "S1/learner/observations.jsonl", without_last, "unit 0 cannot go on"),
            (unit + "S1/unit.jsonl", without_last, "the journal of the unit had 2 records and has 1"),
            (unit + "P/unit.jsonl", lambda p: p.write_bytes(b"left"), "unit 0 cannot go on"),
            (unit + "evaluation.jsonl", without_last, "1 episodes of the evaluation from 0 are"),
            (unit + "evaluation.jsonl", lambda p: p.write_bytes(b"{}\n"), "unit 0 cannot go on"),
            (unit + "openings.jsonl", lambda p: p.write_bytes(b'{"opened":{"P":0,"S1":40}}\n'),
             "fewer episodes than when it was opened before"),
            (unit + "unit.json", lambda p: p.unlink(), "of no unit"),
            (unit + "unit.json", changed(b"development", b"other"), "of another unit"),
            (unit + "part.json", lambda p: p.write_bytes(b"{}"), "unit 0 cannot go on")]
        for i, (name, change, what) in enumerate(cases):
            with self.subTest(name=name, what=what):
                folder = self.cut(f"case-{i}")
                change(folder / name)
                self.refused(folder, what)

    def test_a_fault_of_another_class(self) -> None:
        """The session has the class of a fault, by which a unit is closed or not. The episode that
        was kept has to have the same one."""
        (self.root / "a").mkdir()
        folder = self.root / "a" / "run"

        def replay() -> None:
            with episode_fault(learning("P", 2), PlannerFails)(folder.parent):
                R.replay(R.Run(folder, LONG, R.qmdp()))
        self.assertTrue(lost_at(replay, Write("on disk: episodes.jsonl", 33), "after"))
        path = folder / "work" / "development-0" / "P" / "harness" / "episodes.jsonl"
        self.assertEqual(path.read_bytes().count(b'"fault":"A"'), 1)
        path.write_bytes(path.read_bytes().replace(b'"fault":"A"', b'"fault":"B"'))
        self.refused(folder, "the faults")

    def test_a_request_that_comes_again_as_another(self) -> None:
        """Of a round that was cut the rows that are written have to come again (A.13, 3)."""
        clock = Clock()
        R.collect(R.Run(self.root / "asked", ASKING, R.qmdp(), live=True), R.Live(self.root / "live"),
                  Provider(repaired), {}, clock=clock, sleep=clock.sleep)
        folder = self.root / "a"

        def replay() -> None:
            R.replay(R.Run(folder, ASKING, R.qmdp()), R.Live(self.root / "live"))
        self.assertTrue(lost_at(replay, Write("on disk: requests.jsonl", 0), "after"))
        path = next(folder.glob("work/*/*/harness/requests.jsonl"))
        whole = path.read_bytes()
        said = json.loads(whole)["request"].encode()
        path.write_bytes(whole.replace(said, b"0" * 64))
        with self.assertRaisesRegex(S.StoreError, "asked again after an interruption, and is another"):
            replay()
        self.assertFalse((folder / "raw" / I.manifest_name("raw")).exists())

    def test_an_error_of_the_program_stops_the_unit_for_good(self) -> None:
        """And a stop from outside does not. The error is a check that fails once."""
        real = V.attempts_of
        for i, (error, again) in enumerate(((L.HarnessError("x"), False), (MemoryError(), True),
                                            (OSError(28, "no space"), True))):
            with self.subTest(error=error):
                folder, count = self.root / f"e{i}", [0]

                def failing(*given: Any) -> Any:
                    count[0] += 1
                    if count[0] == 3:
                        raise error
                    return real(*given)
                with mock.patch.object(V, "attempts_of", failing), self.assertRaises(type(error)):
                    R.replay(R.Run(folder, SHORT, R.qmdp()))
                if again:
                    R.replay(R.Run(folder, SHORT, R.qmdp()))
                    self.assertFalse((folder / "work" / "development-0").exists())
                    continue
                before = files(folder)
                with self.assertRaisesRegex(R.Refused, "had stopped with an error.*HarnessError: x"):
                    R.replay(R.Run(folder, SHORT, R.qmdp()))
                self.assertEqual(files(folder), before)

    def test_other_answers_are_of_another_unit(self) -> None:
        """A replay that was cut does not go on with other stored answers."""
        for name, say in (("one", repaired), ("other", base.nothing)):
            clock = Clock()
            R.collect(R.Run(self.root / f"{name}-work", ASKING, R.qmdp(), live=True),
                      R.Live(self.root / name), Provider(say), {}, clock=clock, sleep=clock.sleep)

        def replay(name: str) -> None:
            R.replay(R.Run(self.root / "a", ASKING, R.qmdp()), R.Live(self.root / name))
        self.assertTrue(lost_at(lambda: replay("one"), Write("on disk: requests.jsonl", 1), "after"))
        before = files(self.root / "a")
        with self.assertRaisesRegex(R.Refused, "other answers or other code"):
            replay("other")
        self.assertEqual(files(self.root / "a"), before)
        replay("one")

    def test_a_live_pass_and_a_replay_in_the_folder_of_the_other(self) -> None:
        """The live pass does not go on with a unit of the replay, and removes none that it has no part
        of: the fault that is written down there stays (A.13, 1)."""
        mixed = small([("P", "S1"), ("L", "H1")], horizon=20, episodes=(1, 2), held_out=2)

        def live(work: Path) -> None:
            clock = Clock()
            R.collect(R.Run(work, mixed, R.qmdp(), live=True), R.Live(self.root / "live"),
                      Provider(repaired), {}, clock=clock, sleep=clock.sleep)

        def replay(folder: Path) -> None:
            with episode_fault(lambda named: str(named.get("unit")) == "development-0/S1"
                               and named["position"] == 6)(folder.parent):
                R.replay(R.Run(folder, mixed, R.qmdp()), R.Live(self.root / "live"))
        live(self.root / "asked")
        for name in ("whole", "cut"):
            (self.root / name).mkdir()
        replay(self.root / "whole" / "run")
        folder = self.root / "cut" / "run"
        self.assertTrue(lost_at(lambda: replay(folder), Write("on disk: observations.jsonl", 28),
                                "after"))
        there = files(folder)
        with self.assertRaisesRegex(R.Refused, "development-1 is of another unit"):
            live(folder)
        self.assertEqual(files(folder), there)
        replay(folder)
        self.assertEqual(files(folder / "raw"), files(self.root / "whole" / "run" / "raw"))
        stamps = [run.job.stamp(run.units[0]) for run in (
            R.Run(self.root / "x", mixed, R.qmdp(), live=mode) for mode in (True, False))]
        self.assertNotEqual(*stamps)                      # also of a unit without an answer

    def test_files_of_another_unit_with_the_same_start(self) -> None:
        """Two units that have the same arm, the same start and the same stamp fields but one. What is
        of the one is not gone on with in the place of the other (A.13, 2)."""
        twins = small([("S1",), ("S1",)], horizon=20, episodes=(1, 2), held_out=2)
        for i, (name, at, what) in enumerate((
                ("S1", Write("on disk: observations.jsonl", 17), "of another unit"),
                ("S1", Write("written: evaluation.jsonl", 2), "of another unit"),
                ("evaluation.jsonl", Write("written: evaluation.jsonl", 2), "evaluation"))):
            with self.subTest(name=name, at=at):
                folder = self.root / f"twins-{i}"
                self.assertTrue(lost_at(lambda: R.replay(R.Run(folder, twins, R.qmdp())), at,
                                        "after"))
                one, other = (folder / "work" / f"development-{u}" / name for u in (0, 1))
                if other.exists():
                    other.rename(folder / "x")
                one.rename(other)
                if (folder / "x").exists():
                    (folder / "x").rename(one)
                blobs = [folder / "work" / f"development-{u}" / "blobs" for u in (0, 1)]
                for here, there_too in (blobs, blobs[::-1]):         # none is missing
                    shutil.copytree(here, there_too, dirs_exist_ok=True)
                there = files(folder)
                with self.assertRaisesRegex(R.Refused, what):
                    R.replay(R.Run(folder, twins, R.qmdp()))
                self.assertEqual(files(folder), there)

    def test_an_outcome_that_was_written_after_the_run_was_made(self) -> None:
        """The outcomes of the solver are read when the run has its folder: a run that was made
        before another process wrote one does not give the model another try (A.13, 4 and 9)."""
        for name in ("whole", "cut"):
            (self.root / name).mkdir()
        inject = solver_fault(self.first_model("P"))

        def replay(folder: Path) -> None:
            with inject(folder.parent):
                R.replay(R.Run(folder, LONG, R.qmdp()))
        replay(self.root / "whole" / "run")
        folder = self.root / "cut" / "run"
        early = R.Run(folder, LONG, R.qmdp())
        self.assertTrue(lost_at(lambda: replay(folder), Write("on disk: unsolved.jsonl", 0), "after"))
        self.assertNotIn(b'"kind":"failed"', b"".join(p.read_bytes()
                                                      for p in folder.rglob("unit.jsonl")))
        R.replay(early)
        self.assertEqual(files(folder / "raw"), files(self.root / "whole" / "run" / "raw"))


# ── what the result says ────────────────────────────────────────────────────────────────────
class TestWhatIsReported(base.Case):

    def test_the_review_and_the_metrics_are_those_of_the_run_without_a_cut(self) -> None:
        """A fault of class B in one unit of two is above one percent: the item needs the owner's
        review and is not qualified by itself. It is so with a cut after the fault as well."""
        protocol = small([("P", "S1"), ("P", "S1")], horizon=20, episodes=(1, 2), held_out=2)
        inject = episode_fault(lambda named: str(named.get("unit")) == "development-0/S1"
                               and named["position"] == 6)
        said = []
        for name in ("whole", "cut", "clean"):
            (self.root / name).mkdir()
            folder = self.root / name / "run"

            def replay() -> None:
                with (nothing_fails if name == "clean" else inject)(folder.parent):
                    R.replay(R.Run(folder, protocol, R.qmdp()))
            if name == "cut":
                self.assertTrue(lost_at(replay, Write("on disk: observations.jsonl", 30), "after"))
            replay()
            evaluated(folder / "raw")
            I.verify(folder / "raw", stream, fixture=True)
            row = next(r for r in V.RawRun.load(folder / "raw").unit_arms
                       if (r["unit"], r["arm"]) == (0, "S1"))
            said.append((files(folder / "raw"), row["fault_affected"],
                         (folder / "raw" / "metrics.jsonl").read_bytes()))
        self.assertEqual(said[0], said[1])
        self.assertEqual([x[1] for x in said], [True, True, False])
        self.assertNotEqual(said[0][2], said[2][2])


# ── a start of the screen ───────────────────────────────────────────────────────────────────
class TestScreen(base.Case):
    """A start of the screen on development data goes on from the episodes that ran."""

    def test_a_start_that_was_cut(self) -> None:
        start, sizes = JAM[TWICE], {"collected": range(4), "evaluated_on": range(500, 502)}
        of = D.screen_identity("b", 3, start, ("test", "s"), range(4), range(500, 502),
                               D.DEVELOPMENT)
        faulty = {D.screen_seed(D.DEVELOPMENT, 3, *x) for x in ((1, 1), (1, 3), (2, 500))}

        def row(root: Path, fault: bool = True) -> D.Screened:
            real = L.run_episode

            def run(*given: Any, **named: Any) -> L.Ran:
                if fault and named["seed"] in faulty and once(
                        root, f"fired-{named['seed']}-{named['kind']}"):
                    named["loop_class"] = MonitorFails
                return real(*given, **named)
            with mock.patch.object(L, "run_episode", run):
                return R.resumable_start(root / "work", of, start, 3,
                                         R.Policies(R.qmdp(), root), D.DEVELOPMENT, **sizes)

        def place(name: str) -> Path:
            (self.root / name).mkdir()
            return self.root / name
        due, clean = row(place("whole")), row(place("clean"), False)
        self.assertNotEqual(due.to_json(), clean.to_json())
        ran: List[int] = []
        for i, (write, side) in enumerate((
                (Write("on disk: episodes.jsonl", 0), "before"),
                (Write("on disk: episodes.jsonl", 1), "after"), (Write("named: a file", 3), "after"))):
            with self.subTest(write=write):
                root = place(f"cut-{i}")
                self.assertTrue(lost_at(lambda: row(root) and None, write, side))
                there = len((root / "work" / "episodes.jsonl").read_bytes().splitlines())
                real = L.run_episode
                ran.clear()

                def counted(*given: Any, **named: Any) -> L.Ran:
                    ran.append(named["seed"])
                    return real(*given, **named)
                with mock.patch.object(L, "run_episode", counted):
                    self.assertEqual(row(root).to_json(), due.to_json())
                self.assertEqual(there + len(ran), 5 * 4 + 10 * 2)
        with self.assertRaisesRegex(R.Refused, "of another unit"):
            R.resumable_start(root / "work", {**of, "place": 4}, start, 3,
                              R.Policies(R.qmdp(), root), D.DEVELOPMENT, **sizes)

    def test_a_start_with_a_model_without_a_policy(self) -> None:
        """It stops there, its episodes stay, and with a policy it goes on from them (A.13, 2)."""
        start, sizes = JAM[TWICE], {"collected": range(4), "evaluated_on": range(500, 502)}
        of = D.screen_identity("b", 3, start, ("test", "s"), range(4), range(500, 502),
                               D.DEVELOPMENT)
        real = R.qmdp()
        none = real.__class__(real.kind, real.settings, lambda tables, settings: [None] * len(tables))

        def row(name: str, solver: Any) -> D.Screened:
            return R.resumable_start(self.root / name / "work", of, start, 3,
                                     R.Policies(solver, self.root / name), D.DEVELOPMENT, **sizes)
        due = row("whole", real)
        with self.assertRaisesRegex(R.NoPolicy, "no policy"):
            row("a", none)
        kept = (self.root / "a" / "work" / "episodes.jsonl").read_bytes()
        self.assertEqual(kept.count(b"\n"), 5 * 4)
        self.assertEqual(row("a", real).to_json(), due.to_json())
        self.assertTrue((self.root / "a" / "work" / "episodes.jsonl").read_bytes().startswith(kept))
