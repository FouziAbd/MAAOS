"""T15, amendment A.19: the limits of a run, its watchdog, what a failed solve is and the order of the
work (P4, P5, P13 to P15; the criteria B5 and K15 on short units).

Development data, a stub in the place of the provider and two stand-ins for the pinned solver, which work
through a batch in order and end at the first model that fails, as it does: `StandIn` in this process, and
`PROGRAM`, a program that `solve_batch` starts. The workers are real processes. A process that is lost is a
child that is forked for the run and killed.

`MAAOS_T15_FULL=1` takes longer units, every arrangement of the work, every broken batch, every moment of
a stop in both orders and of a loss, the writes of units with 14 arms, and the comparison with the code
before A.19.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import fcntl
import functools
import io
import json
import multiprocessing
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from unittest import mock

from pomdp import deployment as DP
from pomdp import store as S
from tests import t15_data as D
from tests import t15_loop as L
from tests import t15_runs as R
from tests import test_t15_runs as base
from tests.test_t15_resume import forked
from tests.test_t15_runs import JAM, TWICE, WRONG, Clock, Provider, files, repaired, small

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
GIB, MIB = 1024 ** 3, 1024 ** 2
setUpModule = base.setUpModule


# ── the two stand-ins for the solver ────────────────────────────────────────────────────────
class StandIn:
    """`plan` says of a model, by the digest of its file, what fails: `once` and `refused once` at its
    first try, `fails` and `refused` at every one. A second batch beside the first is an error."""

    def __init__(self, plan: Optional[Mapping[str, str]] = None, seconds: float = 0.0) -> None:
        self.plan, self.seconds = dict(plan or {}), seconds
        self.batches: List[Tuple[str, ...]] = []
        self._tried: Set[str] = set()
        self._one = threading.Lock()
        self.solver = dataclasses.replace(R.qmdp(), batch=self.batch, stop=threading.Event())

    def batch(self, tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
        if not self._one.acquire(blocking=False):
            raise AssertionError("a second solver beside the first")
        try:
            names = tuple(map(DP.sha256, tables))
            self.batches.append(names)
            out: List[Optional[bytes]] = []
            for digest, policy in zip(names, solved(tables)):
                if self.solver.stop.wait(self.seconds):
                    raise R.SolverStopped("with its run")
                said, first = self.plan.get(digest, ""), digest not in self._tried
                self._tried.add(digest)
                if said == "fails" or said == "once" and first:
                    return out + [None] * (len(names) - len(out))
                refused = said == "refused" or said == "refused once" and first
                out.append(some_policy() if refused else policy)
            return out
        finally:
            self._one.release()


def solved(tables: Sequence[bytes]) -> List[bytes]:
    return [policy for policy in R.qmdp().batch(tables, b"") if policy is not None]


def some_policy() -> bytes:
    """A whole policy file of a model that no run here has."""
    return solved([models(6)[5]])[0]


@functools.lru_cache(maxsize=None)
def models(count: int) -> Tuple[bytes, ...]:
    """The tables files of the first development starts, in the order of their digests."""
    found = {DP.solver_input(DP.deployment_tables(s.document, DP.prior_values(s.document)))
             for s in list(JAM.values())[:3 * count]}
    return tuple(sorted(found, key=DP.sha256)[:count])


#: The program. `plan.json` beside it has what fails, `known/` the policies; `asked.jsonl` gets a line for
#: every process of it. It holds a lock as long as it is there, so that a second one is seen. Like the
#: pinned solver it ends a policy file with the end of the line; the policies of the tests have none.
PROGRAM = """#!%s -IS
import fcntl, hashlib, json, os, signal, sys, time
from pathlib import Path
place, folder = Path(sys.argv[0]).resolve().parent, Path(sys.argv[-1])
plan = json.loads((place / "plan.json").read_text())
tables = sorted(folder.glob("*.tables.json"))
names = [hashlib.sha256(t.read_bytes()).hexdigest() for t in tables]
lock, second = open(place / "lock", "a"), False
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    second = True
with open(place / "asked.jsonl", "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "names": names, "second": second}) + "\\n")
for path, name in zip(tables, names):
    said, out = plan.get(name, ""), path.with_name(path.name.replace(".tables.", ".policy."))
    if said == "wait":
        (place / "began").touch()
        until = time.monotonic() + 60
        while not (place / "go").exists():
            if time.monotonic() > until:
                sys.exit(1)
            time.sleep(0.005)
    if said == "fails" or said == "once" and len(names) > 1:
        sys.exit(1)
    if said == "grows":
        taken = bytearray(200 * 2 ** 20)
        time.sleep(60)
    if said.startswith("signal "):
        os.kill(os.getpid(), int(said[7:]))
    if said == "refused":
        name = "another"
    policy = (place / "known" / name).read_bytes()
    out.write_bytes(policy[:len(policy) // 2] if said == "cut" else policy + b"\\n")
    if said == "cut":
        sys.exit(1)
""" % sys.executable


class Program:
    """`PROGRAM` in a folder, with the policies of these tables files; patched in the place of Julia."""

    def __init__(self, place: Path, known: Mapping[str, bytes]) -> None:
        self.place, self.julia = place, place / "stand-in"
        (place / "known").mkdir(parents=True)
        for name, policy in {**known, "another": some_policy()}.items():
            (place / "known" / name).write_bytes(policy)
        self.julia.write_text(PROGRAM)
        self.julia.chmod(0o755)
        self.plans({})

    def plans(self, plan: Mapping[str, str]) -> None:
        (self.place / "plan.json").write_text(json.dumps(dict(plan)))
        for name in ("began", "go"):
            (self.place / name).unlink(missing_ok=True)

    def asked(self) -> List[Json]:
        path = self.place / "asked.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def began(self) -> bool:
        return (self.place / "began").exists()

    def gone(self, seconds: float) -> bool:
        """Whether no process of it is there any more, at the latest after so many seconds."""
        until = time.monotonic() + seconds
        with open(self.place / "lock", "a") as lock:
            while time.monotonic() < until:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except OSError:
                    time.sleep(0.01)
        return False

    @contextlib.contextmanager
    def instead(self, memory: int = 120 * MIB) -> Iterator[None]:
        with mock.patch.dict(os.environ, {"MAAOS_JULIA": "1"}), \
                mock.patch.multiple(R, JULIA=str(self.julia), JULIA_MEMORY=memory):
            yield

    @staticmethod
    def solver() -> R.Solver:
        stop = threading.Event()

        def batch(tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
            made = R.solve_batch(tables, settings, stop)
            made[:] = [None if policy is None else policy[:-1] for policy in made]
            return made
        return R.Solver(DP.TEST_QMDP, DP.QMDP_SETTINGS, batch, stop)


def left_over() -> List[str]:
    """The threads and processes of a run that are still there."""
    return [t.name for t in threading.enumerate() if t.name in ("solver", "watchdog")] + [
        p.role for p in L.memory_use().processes.values() if p.role not in (L.MAIN, L.HELPER)]


# ── one run, without a cut and in the present order ─────────────────────────────────────────
UNITS = small((("P", "S1"), ("L", "H1"), ("S1h",), ("START", "P"), ("S1",)),
              (WRONG, TWICE, TWICE, TWICE, WRONG), episodes=(1, 2), horizon=40 if FULL else 10,
              held_out=2)


class Whole(NamedTuple):
    root: Path
    raw: Dict[str, bytes]
    batches: Tuple[Tuple[str, ...], ...]
    sent: int


@functools.lru_cache(maxsize=None)
def whole() -> Whole:
    """The live pass of `UNITS` and its replay in this process, made once."""
    place = tempfile.TemporaryDirectory(prefix="t15-order-")
    unittest.addModuleCleanup(place.cleanup)
    root, provider, stand_in = Path(place.name), Provider(repaired), StandIn()
    R.collect(R.Run(root / "work", UNITS, R.qmdp(), live=True), R.Live(root / "live"), provider, {})
    run = R.Run(root / "run", UNITS, stand_in.solver)
    R.replay(run, R.Live(root / "live"))
    return Whole(root, files(run.raw), tuple(stand_in.batches), len(provider.records))


def later() -> List[str]:
    """The models that the looks of the run deploy: those that are not a first deployment."""
    first, *rest = whole().batches
    return [d for batch in rest for d in batch if d not in first]


def policies_of(folder: Path) -> Dict[str, bytes]:
    """The policies in the folder of a run, by their tables files."""
    out = {}
    for path in (folder / "cache").iterdir():
        entry = json.loads(path.read_bytes())
        out[entry["tables_sha256"]] = (folder / "blobs" / entry["policy_sha256"]).read_bytes()
    return out


class Case(base.Case):

    def run_(self, name: str, solver: Optional[R.Solver] = None) -> R.Run:
        return R.Run(self.root / name, UNITS, solver or StandIn().solver)

    def replay(self, name: str, solver: Optional[R.Solver] = None, **how: Any) -> Dict[str, bytes]:
        run = self.run_(name, solver)
        R.replay(run, R.Live(whole().root / "live"), **how)
        return files(run.raw)

    def program(self, plan: Mapping[str, str]) -> Program:
        made = Program(self.root / "program", policies_of(whole().root / "run"))
        made.plans(plan)
        return made


# ── 1. what is tried, and what has an outcome ───────────────────────────────────────────────
def found(**said: str) -> Dict[str, R.Solved]:
    return {d: R.Solved(b"x") if why == "" else R.Solved(None, why) for d, why in said.items()}


class TestAttempts(unittest.TestCase):
    NONE, REFUSED = R.NO_POLICY, "the policy was refused: policy"

    def test_the_models_after_the_break_were_not_tried(self) -> None:
        rule = R.Attempts()
        rule.want("cabd")
        asked = rule.next()
        assert asked is not None
        self.assertEqual(asked, R.Asked(tuple("abcd"), R.BATCH))
        rule.want("bz")                                   # b is under way, z is new
        self.assertEqual(rule.over(asked, found(a="", b=self.NONE, c=self.NONE, d=self.NONE)), ["a"])
        rule.want("bcda0")                                # a: whoever asks again does not know it
        alone = rule.next()
        assert alone is not None
        self.assertEqual(alone, R.Asked(("b",), R.AFTER_BREAK))
        self.assertEqual(rule.over(alone, found(b=self.NONE)), ["b"])     # the outcome
        self.assertEqual(rule.next(), R.Asked(("c", "d", "0", "a", "z"), R.BATCH))
        self.assertIsNone(rule.next())

    def test_a_refused_policy_is_an_attempt(self) -> None:
        rule = R.Attempts()
        rule.want("abcde")
        asked = rule.next()
        assert asked is not None
        self.assertEqual(rule.over(asked, found(a=self.REFUSED, b="", c=self.NONE, d=self.NONE,
                                                e=self.NONE)), ["b"])
        one, two, rest = rule.next(), rule.next(), rule.next()
        self.assertEqual((one, two, rest), (
            R.Asked(("a",), R.AFTER_REFUSAL), R.Asked(("c",), R.AFTER_BREAK),
            R.Asked(("d", "e"), R.BATCH)))

    def test_a_batch_of_one_is_no_attempt_alone(self) -> None:
        """As before: an outcome needs an attempt that is one after the first."""
        for why, name in ((self.NONE, R.AFTER_BREAK), (self.REFUSED, R.AFTER_REFUSAL)):
            rule = R.Attempts()
            rule.want("a")
            asked = rule.next()
            assert asked is not None
            self.assertEqual(rule.over(asked, found(a=why)), [])
            self.assertEqual(rule.next(), R.Asked(("a",), name))


#: Broken batches of five models: what fails, by the place in the batch; the processes that are started, by
#: the places of their models; the outcomes; and the models that the code before A.19 tried alone as well,
#: which are all those after the first break.
BROKEN: Mapping[str, Tuple[Dict[int, str], List[Tuple[int, ...]], Dict[int, str], List[int]]] = {
    "none": ({}, [(0, 1, 2, 3, 4)], {}, []),
    "first": ({0: "once"}, [(0, 1, 2, 3, 4), (0,), (1, 2, 3, 4)], {}, [1, 2, 3, 4]),
    "middle": ({2: "once"}, [(0, 1, 2, 3, 4), (2,), (3, 4)], {}, [3, 4]),
    "last": ({4: "once"}, [(0, 1, 2, 3, 4), (4,)], {}, []),
    "two": ({1: "once", 3: "once"}, [(0, 1, 2, 3, 4), (1,), (2, 3, 4), (3,), (4,)], {}, [2, 4]),
    "alone too": ({2: "fails"}, [(0, 1, 2, 3, 4), (2,), (3, 4)], {2: "gave no policy"}, [3, 4]),
    "refused": ({1: "refused"}, [(0, 1, 2, 3, 4), (1,)], {1: "was refused: bound"}, []),
    "refused, and a break": ({0: "refused", 2: "fails"}, [(0, 1, 2, 3, 4), (0,), (2,), (3, 4)],
                             {0: "was refused: bound", 2: "gave no policy"}, [3, 4]),
    "its limit": ({2: "grows"}, [(0, 1, 2, 3, 4), (2,), (3, 4)], {2: "gave no policy"}, [3, 4]),
    "a crash": ({3: f"signal {int(signal.SIGUSR2)}"}, [(0, 1, 2, 3, 4), (3,), (4,)],
                {3: "gave no policy"}, [4])}


class Batches(Case):

    def five(self) -> Tuple[Program, Dict[str, bytes], List[str]]:
        tables = models(5)
        names = [DP.sha256(t) for t in tables]
        return (Program(self.root / "program", dict(zip(names, solved(tables)))),
                dict(zip(names, tables)), names)

    def places(self, program: Program, names: List[str]) -> List[Tuple[int, ...]]:
        return [tuple(names.index(d) for d in x["names"]) for x in program.asked()]


class TestBrokenBatches(Batches):

    def test_which_models_are_tried_alone(self) -> None:
        for name, (plan, asked, outcomes, _) in BROKEN.items():
            if not FULL and name in ("none", "first", "last", "two", "refused"):
                continue
            with self.subTest(name):
                self.root = self.root.parent / f"{self.root.name}-{name}"
                self.addCleanup(shutil.rmtree, self.root)
                program, wants, names = self.five()
                program.plans({names[i]: said for i, said in plan.items()})
                x = R.Policies(program.solver(), self.root / "run")
                with program.instead():
                    given = x.of(wants, True)
                self.assertEqual(self.places(program, names), asked)
                self.assertEqual({names.index(d): s.reason for d, s in given.items()
                                  if s.policy is None},
                                 {i: f"the {'solver' if 'gave' in why else 'policy'} {why}"
                                  for i, why in outcomes.items()})
                self.assertEqual({d for d, s in given.items() if s.policy is not None},
                                 set(names) - {names[i] for i in outcomes})
                self.assertEqual({json.loads(line)["tables"] for line in S.Journal(
                    self.root / "run" / "unsolved.jsonl").lines()}, {names[i] for i in outcomes})
                self.assertEqual((x.batches, x.solves), (len(asked), sum(map(len, asked))))
                self.logged(S.Journal(self.root / "run" / "batches.jsonl").read(), names, asked,
                            name)

    def logged(self, lines: Sequence[Json], names: List[str], asked: List[Tuple[int, ...]], name: str
               ) -> None:
        """The line of every process."""
        self.assertEqual([[names.index(d) for d in x["digests"]] for x in lines],
                         [list(x) for x in asked])
        self.assertEqual([x["models"] for x in lines], [len(x) for x in asked])
        self.assertEqual({x["why"] for x in lines if x["models"] > 1}, {R.BATCH})
        for x in lines:
            self.assertLessEqual(x["begin"], x["end"])
            made = [s for s in x["seconds"] if s is not None]
            self.assertEqual((len(x["seconds"]), len(made), made[:1]),
                             (x["models"], x["policies"], [x["first policy"]] * bool(made)))
            self.assertGreaterEqual(x["peak"], 0)
        if name == "its limit":
            stopped = [x for x in lines if x["ended"].startswith("stopped at its limit")]
            self.assertEqual([x["why"] for x in stopped], [R.BATCH, R.AFTER_BREAK])
            self.assertTrue(all(x["peak"] > 120 * MIB for x in stopped))
        if name in ("none", "refused"):
            self.assertEqual({x["ended"] for x in lines}, {"exit code 0"})
        if name == "refused, and a break":
            self.assertEqual([x["why"] for x in lines],
                             [R.BATCH, R.AFTER_REFUSAL, R.AFTER_BREAK, R.BATCH])

    def test_a_policy_file_that_was_not_finished_is_none(self) -> None:
        """So the model at the break is the one whose file it is, and not the next one; and the reason
        of an outcome does not depend on the moment at which the solver ended."""
        program, wants, names = self.five()
        program.plans({names[1]: "cut"})
        with program.instead():
            given = R.Policies(program.solver(), self.root / "run").of(wants, True)
        self.assertEqual(self.places(program, names), [(0, 1, 2, 3, 4), (1,), (2, 3, 4)])
        self.assertEqual({names.index(d): x.reason for d, x in given.items() if x.policy is None},
                         {1: R.NO_POLICY})

    def test_a_stop_from_outside_is_no_attempt(self) -> None:
        """Nothing is written of it, and the models are asked for again after the restart."""
        for number in R.FROM_OUTSIDE:
            with self.subTest(number):
                self.root = self.root.parent / f"{self.root.name}-{int(number)}"
                self.addCleanup(shutil.rmtree, self.root)
                program, wants, names = self.five()
                for place in (2, 0):                      # after two policies, and before the first
                    program.plans({names[place]: f"signal {int(number)}"})
                    x = R.Policies(program.solver(), self.root / "run")
                    with program.instead(), self.assertRaisesRegex(R.SolverStopped, number.name):
                        x.of(wants, True)
                    self.assertFalse((self.root / "run" / "unsolved.jsonl").exists())
                    self.assertFalse((self.root / "run" / "cache").exists())
                    self.assertEqual((x.batches, x.solves), (0, 0))
                lines = S.Journal(self.root / "run" / "batches.jsonl").read()
                self.assertEqual([x["ended"].split(":")[0] for x in lines], ["SolverStopped"] * 2)
                program.plans({})
                with program.instead():
                    given = R.Policies(program.solver(), self.root / "run").of(wants, True)
                self.assertTrue(all(x.policy is not None for x in given.values()))

    def test_how_a_process_ended(self) -> None:
        kill = -signal.SIGKILL
        self.assertIn("at its limit", R.how_it_ended(kill, True, False))
        self.assertEqual(R.how_it_ended(0, True, False), "exit code 0")   # it was over before the KILL
        self.assertEqual(R.how_it_ended(-signal.SIGSEGV, False, False), "signal 11")
        for code in (kill, -signal.SIGHUP, 128 + signal.SIGTERM, 128 + signal.SIGINT):
            with self.assertRaisesRegex(R.SolverStopped, "from outside"):
                R.how_it_ended(code, False, False)
        with self.assertRaisesRegex(R.SolverStopped, "from outside"):     # above, and ended by another
            R.how_it_ended(-signal.SIGTERM, True, False)
        with self.assertRaisesRegex(R.SolverStopped, "with its run"):
            R.how_it_ended(0, False, True)

    def test_a_solver_that_does_not_start_gives_no_outcome(self) -> None:
        program, wants, names = self.five()
        program.julia.unlink()
        for wrapped in (R.WITH_ITS_RUN, ()):
            with program.instead(), mock.patch.object(R, "WITH_ITS_RUN", wrapped), \
                    self.assertRaises(OSError):
                R.Policies(program.solver(), self.root / "run").of(wants, True)
        self.assertFalse((self.root / "run" / "unsolved.jsonl").exists())

    def test_another_thread_ends_a_batch(self) -> None:
        program, wants, names = self.five()
        program.plans({names[0]: "wait"})
        solver, raised = program.solver(), []

        def work() -> None:
            try:
                solver.batch(list(wants.values()), b"")
            except R.SolverStopped as error:
                raised.append(error)
        thread = threading.Thread(target=work)
        with program.instead():
            thread.start()
            until = time.monotonic() + 30
            while not program.began() and time.monotonic() < until:
                time.sleep(0.005)
            solver.stop.set()
            thread.join(30)
        self.assertEqual(len(raised), 1)
        self.assertTrue(program.gone(5))

    def test_what_stops_a_solve_is_not_written_down_as_an_error_of_the_work(self) -> None:
        """A start of the screen or a unit goes on after it."""
        for error in (R.SolverStopped("x"), L.OutOfMemoryBudget("x"), L.Stopped("x")):
            place = R.Checkpoint(self.root / type(error).__name__, b"x")
            with contextlib.closing(place), self.assertRaises(type(error)), place.noted():
                raise error
            R.Checkpoint(place.folder, b"x").close()      # and not "had stopped with an error"

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_against_the_code_before_a_19(self) -> None:
        """The same broken batches through the unchanged `tests/t15_runs.py`. The policies, the outcomes
        and their reasons are the same; the only difference is that the models which the solver never
        reached are no longer started one by one."""
        with tempfile.TemporaryDirectory(prefix="t15-before-") as tree:
            packed = subprocess.run(
                ["git", "-C", str(D.ROOT), "archive", BEFORE, "--", *CODE_BEFORE],
                check=True, stdout=subprocess.PIPE).stdout
            with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
                tar.extractall(tree, filter="data")
            for name, (plan, asked, outcomes, once_more) in BROKEN.items():
                with self.subTest(name):
                    said: List[Any] = []
                    tried: List[List[Tuple[int, ...]]] = []
                    for code in (Path(tree), D.ROOT):
                        self.root = self.root.parent / f"{self.root.name}-{name}-{len(said)}"
                        self.addCleanup(shutil.rmtree, self.root)
                        program, wants, names = self.five()
                        program.plans({names[i]: x for i, x in plan.items()})
                        (self.root / "tables").mkdir()
                        for digest, data in wants.items():
                            (self.root / "tables" / digest).write_bytes(data)
                        done = subprocess.run(
                            [sys.executable, "-B", "-c", EITHER_CODE, str(self.root)], cwd=code,
                            env={**os.environ, "MAAOS_JULIA": "1"}, capture_output=True, text=True)
                        self.assertEqual(done.returncode, 0, done.stderr)
                        said.append((json.loads(done.stdout),
                                     (self.root / "run" / "unsolved.jsonl").read_bytes()
                                     if outcomes else b""))
                        tried.append(self.places(program, names))
                    self.assertEqual(said[0], said[1])
                    self.assertEqual(tried[1], asked)
                    self.assertEqual(tried[0][0], asked[0])
                    alone = [{x[0] for x in t[1:] if len(x) == 1} for t in tried]
                    self.assertEqual(alone[0] - alone[1], set(once_more) - alone[1])
                    self.assertEqual(alone[0], set(plan) | set(once_more))


#: The code before A.19, what it takes to load its runner, and what is done with either of the two.
BEFORE = "9b56758248945fbebad9aecbafdc68f31813afce"
CODE_BEFORE = ("tests", "pomdp", "shared", "runtime", "app", "kit", "domains", "domain", "symbolic", "nl",
               "maaos", "functional_layer", "julia", "docs/thesis/results/t15")
EITHER_CODE = """
import json, sys
from pathlib import Path
from pomdp import deployment as DP
from tests import t15_runs as R
place = Path(sys.argv[1])
R.JULIA, R.JULIA_MEMORY = str(place / "program" / "stand-in"), 120 * 2 ** 20
if hasattr(R, "address_limit"):
    R.address_limit = lambda: None
wants = {p.name: p.read_bytes() for p in sorted((place / "tables").iterdir())}
def batch(tables, settings):
    return [None if policy is None else policy[:-1] for policy in R.solve_batch(tables, settings)]
solver = R.Solver(DP.TEST_QMDP, DP.QMDP_SETTINGS, batch)
found = R.Policies(solver, place / "run").of(wants, True)
print(json.dumps({d: [None if x.policy is None else DP.sha256(x.policy), x.reason]
                  for d, x in sorted(found.items())}))
"""


# ── 2. the limits ───────────────────────────────────────────────────────────────────────────
class TestLimits(Batches):

    def test_a_worker_has_exactly_its_limit(self) -> None:
        """Read from the running process."""
        self.assertEqual(R.WORKER_MEMORY, 4_096_000_000)
        crew: List[R.Crew] = []
        seen: Set[str] = set()

        def read() -> None:
            for worker in crew[0].hired:
                if worker.unit is not None and worker.process.is_alive():
                    seen.update(x for x in Path(f"/proc/{worker.process.pid}/limits").read_text()
                                .splitlines() if x.startswith("Max address space"))
        run = R.Run(self.root / "a", small((("P",),), episodes=(1, 1)), StandIn().solver)
        run.run(workers=1, watch=read, hired=crew.append)
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        due = 4_096_000_000 if hard == resource.RLIM_INFINITY else min(4_096_000_000, hard)
        self.assertEqual({tuple(re.findall(r"\d+", x)) for x in seen}, {(str(due), str(due))})

    def test_the_pinned_solver_does_not_start_under_a_limit(self) -> None:
        program, wants, names = self.five()
        for limits, due in (((-1, -1), None), ((5, -1), 5), ((-1, 7), 7), ((5, 7), 5)):
            with mock.patch.object(R.resource, "getrlimit", lambda _, x=limits: x):
                self.assertEqual(ADDRESS_LIMIT(), due)
        with program.instead(), mock.patch.object(R, "address_limit", lambda: 4_096_000_000), \
                self.assertRaisesRegex(R.Refused, "has a limit: this one has 4096000000 bytes"):
            R.solve_batch(list(wants.values()), b"")
        self.assertEqual(program.asked(), [])

    def test_a_command_refuses_before_its_first_unit(self) -> None:
        def fired(*_: Any, **__: Any) -> Any:
            raise base.Fired
        given = mock.Mock(set=D.VALIDATION, meanwhile=None, domain=D.JAM, open_loop=0, starts=1,
                          horizon=10, streams=1, episodes=1, out=self.root)
        solver = dataclasses.replace(R.julia(), batch=fired)
        with contextlib.ExitStack() as stack:
            for name in ("replay", "collect", "run_screen", "open_loop_control", "reference",
                         "source_of"):
                stack.enter_context(mock.patch.object(R, name, fired))
            stack.enter_context(mock.patch.object(R, "_registered", lambda *_: (D.VALIDATION, b"")))
            for name in ("_protocol", "permit_live", "Run", "live_of", "Policies"):
                stack.enter_context(mock.patch.object(R, name))
            stack.enter_context(mock.patch.object(R.t9_live, "build_repair_writer"))
            stack.enter_context(mock.patch.object(R.t9_live, "versions"))
            for command in ("development", "collect", "replay", "screen", "open-loop-control",
                            "reference"):
                with self.subTest(command):
                    with mock.patch.object(R, "address_limit", lambda: 1), \
                            self.assertRaisesRegex(R.Refused, "address space has a limit"):
                        R.COMMANDS[command][0](given, solver, L.Watchdog())
                    with self.assertRaises(base.Fired):   # without one it begins
                        R.COMMANDS[command][0](given, solver, L.Watchdog())

    def test_the_commands_without_a_solver_limit_themselves(self) -> None:
        seen: List[Tuple[int, int]] = []

        def look(*_: Any) -> Json:
            seen.append(resource.getrlimit(resource.RLIMIT_AS))
            return {}
        before = resource.getrlimit(resource.RLIMIT_AS)
        due = min(x for x in (4_096_000_000, *before) if x != resource.RLIM_INFINITY)
        words = ["--out", str(self.root), "--solver", "qmdp"]
        with mock.patch.dict(R.COMMANDS, {k: (look, "") for k in R.COMMANDS}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            R.main(["evaluate", *words])
            R.main(["study-input", *words, "--policies", "x"])
            R.main(["open-loop-control", *words])
        self.assertEqual(seen, [(due, before[1])] * 2 + [before])
        self.assertEqual(resource.getrlimit(resource.RLIMIT_AS), before)
        self.assertIn("in use", json.loads(said.getvalue().splitlines()[0])["memory"])
        with R.limited(3 * GIB), R.limited():             # a lower one is not raised
            self.assertEqual(resource.getrlimit(resource.RLIMIT_AS)[0], 3 * GIB)

    def test_the_words_of_the_commands(self) -> None:
        at = ["--out", "x", "--set", "validation"]
        for command, words, due in (
                ("replay", [], (R.TEAM, R.PRESENT)),
                ("replay", ["--team", "2", "--order", "beside"], (2, R.BESIDE)),
                ("collect", ["--team", "2"], (2, None)), ("collect", [], (R.TEAM, None))):
            given = R.parsed([command, *at, *words])
            self.assertEqual((given.team, getattr(given, "order", None)), due)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            R.parsed(["collect", *at, "--order", "beside"])
        given, run = R.parsed(["replay", *at, "--workers", "3", "--team", "2", "--order", "beside"]), \
            mock.Mock(units=())
        with mock.patch.multiple(R, _registered=mock.Mock(return_value=("validation", b"")),
                                 _protocol=mock.DEFAULT, Run=mock.Mock(return_value=run),
                                 live_of=mock.DEFAULT, replay=mock.DEFAULT) as patched:
            R._replay(given, R.qmdp(), L.Watchdog())
        named = patched["replay"].call_args.kwargs
        self.assertEqual({k: named[k] for k in ("workers", "team", "beside")},
                         {"workers": 3, "team": 2, "beside": True})


#: The real reading, which `setUpModule` replaces.
ADDRESS_LIMIT = R.address_limit


# ── 3. the watchdog ─────────────────────────────────────────────────────────────────────────
CALM = L.Use(GIB, 9 * GIB, 6 * GIB, 0)
OVER = dataclasses.replace(CALM, in_use=9 * GIB + 1)


class Breach:
    """A measure that is calm until `when` holds, and above a limit once from then on."""

    def __init__(self, when: Callable[[], bool]) -> None:
        self.when = when
        self.dog = L.Watchdog(self)

    def __call__(self) -> L.Use:
        return OVER if self.when() else CALM


class TestWatchdog(Case):

    def test_every_limit(self) -> None:
        for use, words in (
                (dataclasses.replace(CALM, resident=8 * GIB + 1), "8.0 GiB resident"),
                (dataclasses.replace(CALM, available=4 * GIB - 1), "4.0 GiB available"),
                (OVER, r"9.0 GiB of the machine in use \(at most 9\)"),
                (dataclasses.replace(CALM, swap=256 * MIB + 1), r"256 MiB of swap \(at most 256\)")):
            with self.assertRaisesRegex(L.OutOfMemoryBudget, words):
                L.Watchdog(lambda: use).check()
        L.Watchdog(lambda: L.Use(8 * GIB, 4 * GIB, 9 * GIB, 256 * MIB)).check()

    def test_the_most_of_everything(self) -> None:
        def use(solver: int, worker: int, **more: int) -> L.Use:
            found = {1: L.Process(L.MAIN, 10, 100), 2: L.Process(L.WORKER, worker, 7 * worker),
                     3: L.Process(L.WORKER, 5, 50), 4: L.Process(L.SOLVER, solver, 1000)}
            return L.Use(sum(p.resident for p in found.values()), 5 * GIB - more.get("swap", 0),
                         processes=found, **more)
        uses = [use(70, 20, in_use=3), use(0, 40, swap=2, cache=9)]
        dog = L.Watchdog(lambda: uses.pop(0))
        self.assertEqual((dog.check().others, dog.check().others), (35, 55))
        self.assertEqual(dog.peaks(), {
            "resident": 105, "available": 5 * GIB - 2, "in use": 3, "swap": 2, "cache": 9,
            "solver": 70, "all but the solver": 55, "processes": {
                "main": [10, 100], "solver": [70, 1000], "worker 2": [40, 280], "worker 3": [5, 50]}})

    def test_what_the_processes_are(self) -> None:
        """From a folder in the form of /proc: a run with a worker, the helper of its workers and a
        solver that has started a program; one that ended; and one of somebody else."""
        proc, page = self.root / "proc", os.sysconf("SC_PAGE_SIZE")

        def put(pid: int, parent: int, words: str, pages: int, state: str = "S") -> None:
            (proc / str(pid)).mkdir(parents=True)
            (proc / str(pid) / "stat").write_text(f"{pid} (a (b) c) {state} {parent} 1 1")
            (proc / str(pid) / "statm").write_text(f"{10 * pages} {pages} 1 1 0 1 0")
            (proc / str(pid) / "cmdline").write_text(words.replace(" ", "\0"))
        put(10, 1, "python -m x", 1)
        put(11, 10, "python -c spawn_main --multiprocessing-fork", 2)
        put(12, 10, "python -c from_multiprocessing.resource_tracker_import_main", 3)
        put(13, 10, "/bin/julia --project=julia julia/solve_bound.jl a b", 4)
        put(14, 13, "ld", 5)
        put(15, 10, "git status", 6)
        put(16, 10, "", 7, "Z")
        put(17, 1, "/bin/julia julia/solve_bound.jl a b", 8)
        (proc / "self").mkdir()
        (proc / "meminfo").write_text("".join(f"{k}: {v} kB\n" for k, v in {
            "MemTotal": 100, "MemAvailable": 60, "Buffers": 3, "Cached": 4, "SwapTotal": 9,
            "SwapFree": 7, "Huge": 0}.items()))
        found = L.memory_use(10, proc)
        self.assertEqual({pid: p.role for pid, p in found.processes.items()}, {
            10: L.MAIN, 11: L.WORKER, 12: L.HELPER, 13: L.SOLVER, 14: L.SOLVER, 15: "a (b) c"})
        self.assertEqual(found.processes[11], L.Process(L.WORKER, 2 * page, 20 * page))
        self.assertEqual((found.resident, found.solver, found.others),
                         (21 * page, 9 * page, 12 * page))
        self.assertEqual((found.available, found.in_use, found.swap, found.cache),
                         (60 * 1024, 40 * 1024, 2 * 1024, 7 * 1024))
        self.assertEqual(L.memory_use().processes[os.getpid()].role, L.MAIN)

    def test_it_stops_what_this_process_has_started_and_nothing_else(self) -> None:
        """While the main thread waits for a program. One that is no descendant stays."""
        said = subprocess.run(["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"], capture_output=True)
        other = int(said.stdout)
        children: List[subprocess.Popen[bytes]] = []
        breach = Breach(lambda: len(children) == 2)
        began = time.monotonic()
        try:
            with self.assertRaisesRegex(L.OutOfMemoryBudget, "9.0 GiB of the machine in use"), \
                    breach.dog.looking(0.02):
                for _ in range(2):
                    children.append(subprocess.Popen(["sleep", "60"]))
                time.sleep(60)
            self.assertLess(time.monotonic() - began, 30)
            self.assertEqual([c.wait(5) for c in children], [-signal.SIGKILL] * 2)
            self.assertIn(Path(f"/proc/{other}/stat").read_text().split()[2], "SR")
            self.assertEqual(left_over(), [])
        finally:
            os.kill(other, signal.SIGKILL)

    def test_the_log_has_a_line_for_every_look(self) -> None:
        log, looks = self.root / "log.jsonl", [0]

        def measure() -> L.Use:
            looks[0] += 1
            return dataclasses.replace(CALM, processes={7: L.Process(L.WORKER, 1, 2)})
        with L.Watchdog(measure, log=log).looking(0.01):
            until = time.monotonic() + 30
            while looks[0] < 5 and time.monotonic() < until:
                time.sleep(0.01)
        lines = [json.loads(x) for x in log.read_text().splitlines()]
        self.assertEqual(len(lines), looks[0])
        at = [x.pop("at") for x in lines]
        self.assertEqual(at, sorted(at))
        self.assertEqual(lines[0], {"resident": GIB, "available": 9 * GIB, "in use": 6 * GIB,
                                    "swap": 0, "cache": 0, "processes": {"7": [L.WORKER, 1, 2]}})
        self.assertEqual(L.EVERY, 1.0)

    def test_a_watchdog_that_cannot_look_stops_the_run(self) -> None:
        def measure() -> L.Use:
            raise OSError("no /proc")
        with self.assertRaisesRegex(L.OutOfMemoryBudget, "cannot look: OSError: no /proc"), \
                L.Watchdog(measure).looking(0.01):
            time.sleep(60)

    def test_an_error_of_the_work_stays_what_it_is(self) -> None:
        before = signal.getsignal(L.HALT)
        with self.assertRaisesRegex(R.Refused, "^x$"), L.Watchdog(lambda: CALM).looking(0.01):
            subprocess.Popen(["sleep", "60"])             # and nothing that it started goes on
            raise R.Refused("x")
        self.assertEqual((left_over(), signal.getsignal(L.HALT)), ([], before))

    def test_what_is_not_broken_off(self) -> None:
        breach = Breach(lambda: True)
        order: List[str] = []
        with self.assertRaises(L.OutOfMemoryBudget), breach.dog.looking(0.01):
            with L.unbroken():
                until = time.monotonic() + 30
                while breach.dog.passed is None and time.monotonic() < until:
                    time.sleep(0.01)
                time.sleep(0.05)
                order.append("whole")
            order.append("after it")
        self.assertEqual(order, ["whole"])

    # a run, stopped at different moments
    def stopped(self, name: str, breach: Breach, solver: Optional[R.Solver] = None, **how: Any) -> None:
        """The run ends with the limit, whatever the stop did to its solver and its workers, and with
        nothing left. No model has an outcome, and no unit an error of its own. Then it goes on."""
        with self.assertRaisesRegex(L.OutOfMemoryBudget, "of the machine in use"), \
                breach.dog.looking(0.01):
            self.replay(name, solver, watch=breach.dog.check, **how)
        self.assertEqual(left_over(), [])
        self.assertFalse((self.root / name / "unsolved.jsonl").exists())
        for path in (self.root / name).glob("work/*/openings.jsonl"):
            self.assertNotIn(b"stopped", path.read_bytes())
        again: Json = {"workers": 2, "beside": True} if FULL else {}
        self.assertEqual(self.replay(name, **again), whole().raw)

    def test_while_the_solver_works(self) -> None:
        """In both orders. The solver is a process, and its KILL is not taken for a failed attempt."""
        for beside, workers in ((True, 2), (False, 0)) if FULL else ((True, 2),):
            with self.subTest(beside=beside):
                self.root = self.root.parent / f"{self.root.name}-{beside}"
                self.addCleanup(shutil.rmtree, self.root)
                program = self.program({later()[0]: "wait"})
                with program.instead():
                    self.stopped("a", Breach(program.began), program.solver(), beside=beside,
                                 workers=workers)
                self.assertTrue(program.gone(5))

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_while_hands_work(self) -> None:
        """With workers, that are killed: the reason is the limit, and not a worker that died."""
        for beside in (True, False) if FULL else (True,):
            crews: List[R.Crew] = []

            def work() -> bool:
                return bool(crews) and any(self.root.glob(f"{beside}/work/*/*/harness/episodes.jsonl"))
            self.stopped(str(beside), Breach(work), workers=2, beside=beside, hired=crews.append)

    def test_in_an_episode_and_in_a_write(self) -> None:
        """In this process, at whatever it does then: the unit goes on after it."""
        path = self.root / "a" / "work" / "development-0" / "P" / "harness" / "episodes.jsonl"
        if FULL:
            self.stopped("a", Breach(lambda: path.is_file() and path.read_bytes().count(b"\n") > 3))
        inside, real = [False], os.replace

        def slow(source: Any, target: Any) -> None:
            if Path(target).name == "unit_0.json" and not inside[0]:
                inside[0] = True
                time.sleep(30)                            # the thread breaks it off
            real(source, target)
        with mock.patch("os.replace", slow):
            self.stopped("b", Breach(lambda: inside[0]))

    def test_while_a_request_is_open(self) -> None:
        """The answer that then arrives is stored, and its cycle is counted, before the pass stops. The
        next pass asks for nothing twice, and what is replayed is the same."""
        last = whole().sent - 1                           # the request that is broken off
        for workers in (2, 0) if FULL else (0,):
            with self.subTest(workers=workers):
                at = f"{workers}"
                limit: List[bool] = []

                def say(request: Any, n: int) -> str:
                    if n == last:
                        limit.append(True)
                        until = time.monotonic() + 30
                        while breach.dog.passed is None and time.monotonic() < until:
                            time.sleep(0.01)
                        time.sleep(0.05)
                    return repaired(request)
                breach, first, second = Breach(lambda: bool(limit)), Provider(say), Provider(repaired)
                live, clock = R.Live(self.root / f"live-{at}"), Clock()

                def collect(provider: Provider, **how: Any) -> Json:
                    return R.collect(
                        R.Run(self.root / f"work-{at}", UNITS, R.qmdp(), live=True), live, provider, {},
                        workers=workers, clock=clock, sleep=clock.sleep, **how)
                with self.assertRaisesRegex(L.OutOfMemoryBudget, "of the machine in use"), \
                        breach.dog.looking(0.01):
                    collect(first, watch=breach.dog.check)
                self.assertEqual(left_over(), [])
                answers = R.Answers(live.folder / "answers")
                self.assertEqual(sum(len(answers.of(u)) for u in answers.units()), last + 1)
                self.assertEqual(S.Journal(live.folder / "ledger.jsonl").read()[-1]["event"], "cycle")
                said = collect(second)
                self.assertEqual((said["interrupted cycles"], said["pauses"]), (0, 0))
                self.assertEqual(len(first.records) + len(second.records), whole().sent)
                run = self.run_(f"run-{at}")
                R.replay(run, live)
                self.assertEqual(files(run.raw), whole().raw)


# ── 4. the order of the work ────────────────────────────────────────────────────────────────
#: Workers and units for each. The default suite has the first one, which is that of the final run.
ARRANGEMENTS = [(3, 2, True), (2, 2, True), (3, 4, True), (1, 2, True), (2, 2, False), (1, 4, True),
                (2, 4, True), (1, 2, False), (1, 4, False), (2, 4, False), (3, 2, False), (3, 4, False)]


class TestOrder(Case):

    def test_the_same_files(self) -> None:
        """Whatever the order of the work, the workers and the units for each. The times say which."""
        for workers, team, beside in ARRANGEMENTS if FULL else ARRANGEMENTS[:1]:
            with self.subTest(workers=workers, team=team, beside=beside):
                name, stand_in = f"{workers}-{team}-{beside}", StandIn(seconds=0.02)
                made = self.replay(name, stand_in.solver, workers=workers, team=team, beside=beside)
                self.assertEqual(made, whole().raw)
                self.assertEqual(files(self.root / name / "blobs"), files(whole().root / "run/blobs"))
                self.assertEqual({d for b in stand_in.batches for d in b},
                                 {d for b in whole().batches for d in b})
                self.assertEqual(sum(map(len, stand_in.batches)), sum(map(len, whole().batches)))
                self.assertEqual(left_over(), [])
                times = json.loads((self.root / name / "raw" / "times_raw.json").read_bytes())
                self.assertEqual({k: times[k] for k in ("order", "workers", "team")}, {
                    "order": R.BESIDE if beside else R.PRESENT, "workers": workers, "team": team})

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_without_a_worker_the_order_is_the_present_one(self) -> None:
        stand_in = StandIn()
        with mock.patch.object(R, "Solving", side_effect=base.Fired):
            made = self.replay("a", stand_in.solver, beside=True)
        self.assertEqual((made, tuple(stand_in.batches)), (whole().raw, whole().batches))

    def watched_units(self, plan: Mapping[str, str], use: Callable[[], L.Use],
                      go_on: Callable[[Program, int], bool]) -> Tuple[List[str], Program]:
        """Two units, each with a worker. The second worker stands still until `go_on`, so that it works
        while the first one waits for the solver. What happened, in its order."""
        protocol = small((("P",), ("START", "P")), (WRONG, TWICE), episodes=(1, 2))
        R.replay(R.Run(self.root / "whole", protocol, StandIn().solver))
        program = Program(self.root / "program", policies_of(self.root / "whole"))
        run = R.Run(self.root / "a", protocol, program.solver())
        # the policies of the second unit are there before the run
        x = R.Run(self.root / "whole", protocol, StandIn().solver)
        own = {a["deployments"][-1]["record"]["tables_sha256"]
               for a in (x.part(x.units[1]) or {})["arms"]}
        first = {a["deployments"][-1]["record"]["tables_sha256"]
                 for a in (x.part(x.units[0]) or {})["arms"]}
        self.assertFalse(own & first)
        for digest in own:
            run.policies._cache.store(DP.QMDP_SETTINGS.digest(), digest,
                                      (program.place / "known" / digest).read_bytes(), DP.TEST_QMDP,
                                      "a solve")
        program.plans({d: plan.get("first", "") for d in first})
        crews: List[R.Crew] = []
        events: List[str] = []
        rounds, still, real_keep, real_start = [0], [False], R.Run.keep, R.Solving.start

        def hired(crew: R.Crew) -> None:
            crews.append(crew)
            os.kill(crew.hired[1].process.pid or 0, signal.SIGSTOP)
            still[0] = True

        def watch() -> None:
            rounds[0] += 1
            if still[0] and go_on(program, rounds[0]):
                still[0] = False
                events.append("the second hand goes on")
                os.kill(crews[0].hired[1].process.pid or 0, signal.SIGCONT)

        def keep(run_: R.Run, part: Json) -> None:
            events.append(f"unit {part['unit']}")
            real_keep(run_, part)
            if part["unit"] == 1:
                (program.place / "go").touch()

        def start(solving: R.Solving, asked: R.Asked, tables: Mapping[str, bytes]) -> None:
            events.append("the solver")
            real_start(solving, asked, tables)
        with program.instead(), mock.patch.object(R.Run, "keep", keep), \
                mock.patch.object(R.Solving, "start", start), \
                mock.patch.object(R, "LOOK_ROUND", 0.02), mock.patch.object(L, "memory_use", use):
            R.replay(run, workers=2, team=1, beside=True, watch=watch, hired=hired)
        self.assertEqual(files(run.raw), files(self.root / "whole" / "raw"))
        self.assertFalse(any(x["second"] for x in program.asked()))
        return events, program

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_a_hand_goes_on_while_the_solver_works(self) -> None:
        """The solver does not end before the second unit is stored; only then the first goes on."""
        events, _ = self.watched_units({"first": "wait"}, lambda: CALM,
                                       lambda program, n: program.began())
        self.assertEqual(events, ["the solver", "the second hand goes on", "unit 1", "unit 0"])

    def test_the_solver_waits_when_the_others_take_too_much(self) -> None:
        """More than 4 GiB resident in the others: it starts when every hand waits, and not before."""
        room = [L.Use(R.BESIDE_A_SOLVER + 1, 9 * GIB)]
        events, program = self.watched_units({"first": ""}, lambda: room[0], lambda _, n: n > 40)
        self.assertEqual(events, ["the second hand goes on", "unit 1", "the solver", "unit 0"])
        # what the solver itself has does not count, and 4 GiB are not too much
        self.assertEqual(R.BESIDE_A_SOLVER, 4 * GIB)
        if not FULL:
            return
        self.root = self.root / "again"
        room[0] = L.Use(7 * GIB, 9 * GIB, processes={1: L.Process(L.SOLVER, 3 * GIB, 0)})
        events, _ = self.watched_units({"first": "wait"}, lambda: room[0],
                                       lambda program, n: program.began())
        self.assertEqual(events[0], "the solver")

    def test_what_the_solver_does_not_give_is_the_same_in_both_orders(self) -> None:
        """Batches that break off, refused policies, and models without a policy."""
        one, two, three, four = later()[:4]
        plan = {one: "once", two: "refused once", three: "fails", four: "refused"}
        made, outcomes = [], []
        for name, how in (("present", {}), ("beside", {"workers": 2, "team": 1, "beside": True})):
            stand_in = StandIn(plan)
            made.append(self.replay(name, stand_in.solver, **how))
            tried = collections.Counter(d for b in stand_in.batches for d in b if d in (three, four))
            self.assertGreaterEqual(min(tried.values()), 2)
            self.assertIn((three,), stand_in.batches)     # an outcome needs an attempt alone
            outcomes.append(sorted((x["tables"], x["reason"]) for x in S.Journal(
                self.root / name / "unsolved.jsonl").read()))
        self.assertEqual(made[0], made[1])
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(dict(outcomes[0]), {three: R.NO_POLICY, four: "the policy was refused: bound"})
        self.assertNotEqual(made[0], whole().raw)

    def test_a_live_pass_keeps_its_order(self) -> None:
        run = R.Run(self.root / "work", UNITS, R.qmdp(), live=True)
        with self.assertRaisesRegex(R.Refused, "take turns"):
            R.collect(run, R.Live(self.root / "live"), mock.Mock(), {}, workers=2, beside=True)
        self.assertFalse((self.root / "live").exists())
        with self.assertRaisesRegex(R.Refused, "take turns"):
            run.run(workers=2, beside=True)

    def test_every_way_out_leaves_nothing_behind(self) -> None:
        """An error of the solver, of the storing, of a worker, and an interruption, while a solver and
        hands are there; and the run goes on after each."""
        def broken(*_: Any) -> Any:
            raise ValueError("a defect")

        def interrupted() -> None:
            if (self.root / "watch" / "batches.jsonl").exists() and len(S.Journal(
                    self.root / "watch" / "batches.jsonl")) > 1:
                raise KeyboardInterrupt

        def lost() -> None:
            worker = crews[-1].hired[0]
            if worker.unit is not None and worker.process.is_alive():
                worker.process.kill()
        crews: List[R.Crew] = []
        calls, stand_in = [0], StandIn(seconds=0.02)

        def second(tables: Sequence[bytes], settings: bytes) -> Sequence[Optional[bytes]]:
            calls[0] += 1
            return stand_in.batch(tables, settings) if calls[0] == 1 else broken()
        ways: List[Tuple[str, Any, Json]] = [
            ("solver", ValueError, {}), ("watch", KeyboardInterrupt, {"watch": interrupted}),
            ("keep", ValueError, {}), ("worker", R.WorkerFailed, {"watch": lost})]
        for name, error, how in ways if FULL else ways[1:2]:
            with self.subTest(name):
                solver = dataclasses.replace(stand_in.solver, batch=second if name == "solver" else
                                             stand_in.batch)
                with mock.patch.object(R.Run, "keep", broken if name == "keep" else R.Run.keep), \
                        self.assertRaises(error):
                    self.replay(name, solver, workers=2, team=1, beside=True, hired=crews.append,
                                **how)
                self.assertEqual(left_over(), [])
                self.assertEqual(multiprocessing.active_children(), [])
                self.assertFalse(solver.stop.is_set())    # another run can use it
        self.assertEqual(self.replay("solver"), whole().raw)


# ── 5. a process that is lost ───────────────────────────────────────────────────────────────
class TestLost(Case):

    def free(self, folder: Path) -> None:
        """Wait until the workers of a killed run have ended."""
        until = time.monotonic() + 60
        for work in folder.glob("work/*"):
            while True:
                try:
                    os.close(R.locked(work))
                    break
                except R.Refused:
                    self.assertLess(time.monotonic(), until)
                    time.sleep(0.02)

    def killed(self, name: str, work: Callable[[], object], when: Callable[[], bool] = lambda: False
               ) -> None:
        """A child of its own does the work, and is killed: by itself, or from here at `when`."""
        child, until = forked(lambda: (work(), None)[1]), time.monotonic() + 60
        while (done := os.waitpid(child, os.WNOHANG))[0] == 0:
            if when() or time.monotonic() > until:
                os.kill(child, signal.SIGKILL)
                done = os.waitpid(child, 0)
                break
            time.sleep(0.005)
        self.assertEqual(os.waitstatus_to_exitcode(done[1]), -signal.SIGKILL)
        self.free(self.root / name)

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_while_the_solver_works(self) -> None:
        """The solver ends with the run. The next run is not beside it."""
        program = self.program({later()[0]: "wait"})
        with program.instead():
            self.killed("a", lambda: self.replay("a", program.solver(), workers=2, beside=True),
                        program.began)
            self.assertTrue(program.gone(5))
            program.plans({})
            self.assertEqual(self.replay("a", program.solver()), whole().raw)
        self.assertFalse(any(x["second"] for x in program.asked()))

    def test_between_a_policy_and_its_entry_and_before_the_hand_is_told(self) -> None:
        def at(count: int, act: Callable[..., Any], here: Callable[..., Any]) -> Callable[..., Any]:
            """`act`, before whose call number `count` the process is lost."""
            calls = [0]

            def call(*given: Any) -> Any:
                calls[0] += bool(here(*given))
                if calls[0] == count and here(*given):
                    os.kill(os.getpid(), signal.SIGKILL)
                return act(*given)
            return call

        def entry(path: Path, data: bytes) -> bool:
            return path.parent.name == "cache"
        preflight = set(whole().batches[0])               # those are not solved beside anything
        first = len(preflight)
        moments: List[Tuple[str, Any, str, int, Callable[..., Any]]] = [
            ("entry", DP, "_write_durably", first + 1, entry),
            ("answer", R.Crew, "give", 1, lambda crew, hand, given, kind: set(given) - preflight)]
        for name, owner, what, count, here in moments if FULL else moments[:1]:
            with self.subTest(name):
                def work() -> None:
                    with mock.patch.object(owner, what, at(count, getattr(owner, what), here)):
                        self.replay(name, workers=2, team=1, beside=True)
                self.killed(name, work)
                there = len(list((self.root / name / "blobs").iterdir()))
                entries = len(list((self.root / name / "cache").iterdir()))
                if name == "entry":
                    self.assertEqual((there, entries), (first + 1, first))
                else:
                    self.assertGreater(entries, first)
                self.assertEqual(self.replay(name), whole().raw)

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_in_a_worker(self) -> None:
        crews: List[R.Crew] = []

        def lost() -> None:
            worker = crews[-1].hired[1]
            if any(self.root.glob("a/work/*/*/harness/episodes.jsonl")) and worker.process.is_alive():
                worker.process.kill()
        with self.assertRaisesRegex(R.WorkerFailed, "its worker died"):
            self.replay("a", workers=2, beside=True, watch=lost, hired=crews.append)
        self.assertEqual(left_over(), [])
        self.assertEqual(self.replay("a", workers=3, beside=True), whole().raw)


# ── 6. the synchronised writes of a unit (K15) ──────────────────────────────────────────────
NINE = ("START", "P", "S0", "S1", "S1h", "T", "S0-100", "S0-1000", "S0-10000")
ALL = (*NINE, "P-nx", "S1-nx", "L", "H0", "H1")
#: Of a run with one unit, by the kind of the file, without `raw/`: with nine arms and with all 14 to 20
#: episodes, and with both to 40. Counted with the code before A.19 (`BEFORE`).
WRITES: Mapping[str, Tuple[int, int, int, int]] = {
    "blobs": (8, 10, 11, 14), "blobs/#": (8, 10, 11, 14), "cache": (8, 10, 11, 14), "cache/#": (8, 10, 11, 14),
    "parts": (1, 1, 1, 1), "parts/unit_0.json": (1, 1, 1, 1), "times": (1, 1, 1, 1),
    "times/unit_0.json": (1, 1, 1, 1), "work/development-0": (2, 2, 2, 2),
    "work/development-0/ARM/deployments": (23, 38, 30, 50), "work/development-0/ARM/deployments/#": (46, 76, 60, 100),
    "work/development-0/ARM/deployments/deployments": (23, 38, 30, 50),
    "work/development-0/ARM/deployments/deployments/#": (23, 38, 30, 50),
    "work/development-0/ARM/deployments/events": (26, 42, 33, 54),
    "work/development-0/ARM/deployments/events/#": (26, 42, 33, 54),
    "work/development-0/ARM/deployments/receipts/#": (23, 38, 30, 50),
    "work/development-0/ARM/harness/episodes.jsonl": (140, 240, 280, 480),
    "work/development-0/ARM/harness/requests.jsonl": (0, 3, 0, 3),
    "work/development-0/ARM/learner/looks.jsonl": (14, 24, 21, 36),
    "work/development-0/ARM/learner/observations.jsonl": (140, 240, 280, 480),
    "work/development-0/ARM/learner/states.jsonl": (140, 240, 280, 480),
    "work/development-0/ARM/replay/replay.jsonl": (140, 240, 280, 480),
    "work/development-0/ARM/unit.jsonl": (11, 23, 11, 23), "work/development-0/blobs": (17, 21, 23, 29),
    "work/development-0/blobs/#": (17, 21, 23, 29), "work/development-0/evaluation.jsonl": (10, 20, 15, 30),
    "work/development-0/openings.jsonl": (1, 1, 1, 1), "work/development-0/part.json": (1, 1, 1, 1),
    "work/development-0/unit.json": (1, 1, 1, 1)}


def kind_of(path: str, root: Path) -> str:
    """The name of a file in the folder of a run, without a digest, a temporary name and the arm."""
    parts = [re.sub(r"^\.tmp-", "", x) for x in Path(path).relative_to(root).parts]
    parts = [re.sub(r"^[0-9a-f]{64}(-[0-9a-f]{64}\.json)?$", "#", x) for x in parts]
    parts[-1] = "#" if len(parts) > 1 and re.fullmatch(r"[a-z0-9_]{8}", parts[-1]) else parts[-1]
    return "/".join("ARM" if x in ALL else x for x in parts)


class TestSynchronisedWrites(base.Case):

    def test_a_unit_writes_what_it_wrote(self) -> None:
        root = self.root.resolve()
        cases = [(NINE, 20), (ALL, 20), (NINE, 40), (ALL, 40)]
        for place in range(4) if FULL else (0,):
            arms, horizon = cases[place]
            protocol = small((arms,), (WRONG,), horizon=horizon, episodes=(1, 2), held_out=3)
            run, live = R.Run(root / f"{place}", protocol, StandIn().solver), None
            if set(arms) & set(R.LIVE):
                live = R.Live(root / f"live-{place}")
                R.collect(R.Run(root / f"work-{place}", protocol, R.qmdp(), live=True), live,
                          Provider(repaired), {})
            counts: Dict[str, int] = collections.Counter()

            def fsync(f: int) -> None:
                counts[kind_of(os.readlink(f"/proc/self/fd/{f}"), run.folder)] += 1
            with mock.patch("os.fsync", fsync):
                R.replay(run, live)
            self.assertEqual({k: n for k, n in counts.items() if k.split("/")[0] != "raw"},
                             {k: n[place] for k, n in WRITES.items() if n[place]})


if __name__ == "__main__":
    unittest.main()
