"""T15 S6: `tests.t15_loop`, one episode of the real executive for the session (ADR T15, subtask S6;
decisions 4, 9 and 10).

Development data only: backend seeds 20,000,000 and up, and 25,990,000 to 25,990,199 for the search
of the paired executions. Policies are QMDP: no Julia.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import random
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Collection, Dict, List, Optional, Sequence, Set, Tuple, Type
from unittest import mock

from pomdp import anytime as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import session as N
from pomdp import store as S
from runtime.loop import ExecutiveLoopManager
from shared.execution import ExecutionResult
from shared.faults import FaultKind, InfrastructureFault, InfrastructureFaultError
from shared.orchestration_config import OrchestrationConfig
from shared.planner_result import PlannerFailure
from shared.skills import MalformedCall, UngroundedCall
from tests import t12_corpus as C
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests.t13_injections import removals
from tests.t8_data import SETUPS, RandomPlanner

Json = Dict[str, Any]
SEED = 20_000_000
PAIRS = range(25_990_000, 25_990_200)
ALONE = N.Arm("S1", A.S1, H.look, True)
UNCHANGED = N.Arm("START", A.S1, None, False)


@lru_cache(maxsize=None)
def start(model: str, removal: str) -> str:
    """The document of a removal of T13's rules, by its id; the true document for ''."""
    true = C.base_document(model)
    if not removal:
        return json.dumps(true)
    return json.dumps(next(r for r in removals(true)[0] if r.id == removal).document)


def table_actions(document: Json) -> Set[str]:
    written = DP.written_form(document)
    return set(DP.deployment_tables(written, DP.prior_values(written)).actions)


def read_from_the_record(model: str, ran: L.Ran) -> Tuple[Tuple[str, bool, bool], ...]:
    """The attempts of an episode as the evaluator reads them from its record."""
    rules = V.Rules.of(C.base_document(model), 50)
    return tuple((a.skill, a.refused, a.arrived) for a in V.attempts_of(rules, ran.recorded))


class Case(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.root = Path(held.name)
        self.replays: List[S.ReplayRecord] = []

    def session(self, model: str, removal: str = "", arm: N.Arm = ALONE, horizon: int = 40,
                name: str = "unit") -> N.Session:
        root = self.root / name
        return N.Session(json.loads(start(model, removal)), arm, S.EvidenceStore(root / "learner"),
                         DP.DeploymentStore(root / "deployments", DP.BlobStore(root / "blobs")),
                         S.Journal(root / "unit.jsonl"), DP.QMDP_SETTINGS, final=False,
                         horizon=horizon)

    def deployed(self, model: str, removal: str = "") -> N.InForce:
        x = self.session(model, removal, UNCHANGED, name=f"{model}-{removal}")
        if isinstance(x.next(), N.PolicyWanted):         # else it was deployed before
            self.solve(x)
        return x.in_force()

    def solve(self, x: N.Session) -> None:
        self.assertIsInstance(x.next(), N.PolicyWanted)
        pending = x._pending
        assert pending is not None
        self.assertTrue(x.deploy(DP.qmdp_policy(pending.tables), DP.TEST_QMDP), x.failures)

    def unit(self, x: N.Session, model: str, seed: int = SEED,
             faults: Optional[Dict[int, Type[ExecutiveLoopManager]]] = None) -> List[L.Ran]:
        """A whole unit through the real loop, with a faulty loop at some positions."""
        ran: List[L.Ran] = []

        def run(wanted: N.EpisodeWanted, here: N.InForce) -> L.Ran:
            got = L.run_episode(SETUPS[model], here, position=wanted.position, kind=wanted.kind,
                                seed=seed + wanted.position,
                                loop_class=(faults or {}).get(wanted.position,
                                                              ExecutiveLoopManager))
            self.assertEqual(got.witnessed, read_from_the_record(model, got))
            return got
        while L.advance(x, run, ran.append) is not None:
            self.solve(x)
        return ran


# ── loops with a fault ──────────────────────────────────────────────────────────────────────
class Failing:
    """An environment whose method `where` raises at its call number `at`, counted from 1."""

    def __init__(self, env: Any, where: str, at: int) -> None:
        self._env, self._where, self._left = env, where, at

    def __getattr__(self, name: str) -> Any:
        found = getattr(self._env, name)
        if name != self._where:
            return found

        def call(*given: Any, **named: Any) -> Any:
            self._left -= 1
            if self._left == 0:
                raise ConnectionError("the backend went away")
            return found(*given, **named)
        return call


def backend_fails(where: str, at: int) -> Type[ExecutiveLoopManager]:
    class Loop(ExecutiveLoopManager):
        def __init__(self, env: Any, *given: Any, **named: Any) -> None:
            env._env = Failing(env._env, where, at)
            super().__init__(env, *given, **named)
    return Loop


class Third:
    """An environment that gives something else than the result of its third attempt: `answer` is
    called with the call and the real attempt."""

    def __init__(self, env: Any, answer: Any) -> None:
        self._env, self._answer, self._calls = env, answer, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def execute_skill(self, call: Any) -> Any:
        self._calls += 1
        if self._calls == 3:
            return self._answer(lambda: self._env.execute_skill(call))
        return self._env.execute_skill(call)


def third(answer: Any) -> Type[ExecutiveLoopManager]:
    class Loop(ExecutiveLoopManager):
        def __init__(self, env: Any, *given: Any, **named: Any) -> None:
            env._env = Third(env._env, answer)
            super().__init__(env, *given, **named)
    return Loop


def ran(attempt: Any) -> None:
    if not isinstance(attempt(), ExecutionResult):
        raise AssertionError("the attempt did not run")


def outcome_replaced(other: Any) -> Type[ExecutiveLoopManager]:
    """The attempt runs, and something else is returned in the place of its result."""
    def answer(attempt: Any) -> Any:
        ran(attempt)
        return other
    return third(answer)


def outcome_lost(fault: InfrastructureFault) -> Type[ExecutiveLoopManager]:
    """The attempt runs, and the fault is raised in the place of its result."""
    def answer(attempt: Any) -> Any:
        ran(attempt)
        raise InfrastructureFaultError(fault)
    return third(answer)


def answers(value: Any) -> Type[ExecutiveLoopManager]:
    """The backend attempts nothing and says so."""
    return third(lambda attempt: value)


class Counted(ExecutiveLoopManager):
    """Counts the cycles; the subclasses fail in the third."""
    cycles = 0

    def _run_cycle(self, step: int, snapshot: Any) -> Any:
        self.cycles += 1
        return super()._run_cycle(step, snapshot)


class PlannerFails(Counted):
    def _plan(self, snapshot: Any) -> Any:
        return PlannerFailure(error="no plan today") if self.cycles == 3 else super(
            )._plan(snapshot)


class MonitorFails(Counted):
    at = 3

    def _monitor(self, pre: Any, result: Any, observation: Any = None) -> Any:
        if self.cycles == self.at:
            return (), InfrastructureFault(
                kind=FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, message="the monitor broke",
                source="runtime/loop.py::_monitor")
        return super()._monitor(pre, result, observation)


class UpdateFails(Counted):
    def _take_observation(self, result: Any) -> Any:
        if self.cycles == 3:
            with mock.patch("pomdp.track.update", side_effect=ArithmeticError("no update")), \
                    mock.patch("pomdp.track.observation_likelihood", side_effect=ArithmeticError):
                return super()._take_observation(result)
        return super()._take_observation(result)


class MalformedReturn(Counted):
    def __init__(self, env: Any, *given: Any, **named: Any) -> None:
        super().__init__(env, *given, **named)
        true = env.execute_skill
        env.execute_skill = lambda call: "done" if self.cycles == 3 else true(call)


#: Class B: the loop, whether the attempt of the fault was read whole, and the records before it.
CLASS_B_LOOPS: Dict[str, Tuple[Type[ExecutiveLoopManager], bool, int]] = {
    "the backend raises in an attempt": (backend_fails("execute_skill", 3), False, 2),
    "the backend returns something else": (MalformedReturn, False, 2),
    "the observation cannot be read": (backend_fails("observe", 3), False, 2),
    "the belief update fails": (UpdateFails, True, 3),
    "the monitor fails": (MonitorFails, True, 3),
}


class TestAnEpisode(Case):

    def test_a_fresh_environment_and_a_fresh_loop(self) -> None:
        """Integration: one of each per episode, and each with its own seeds."""
        x = self.session("wedge", horizon=12)
        package = SETUPS["wedge"].package
        with mock.patch.object(package, "make_environment",
                               wraps=package.make_environment) as environment, mock.patch.object(
                L, "assemble_loop", wraps=L.assemble_loop) as loop:
            ran = self.unit(x, "wedge")
        self.assertEqual((environment.call_count, loop.call_count), (12, 12))
        self.assertEqual([c.kwargs["seed"] for c in environment.call_args_list],
                         [SEED + e for e in range(12)])
        self.assertEqual(len({id(c.kwargs["environment"]) for c in loop.call_args_list}), 12)
        self.assertEqual([r.recorded.exploration_seed for r in ran],
                         [SEED + e + 100_000_000 if e % 2 else None for e in range(12)])

    def test_an_episode_is_a_function_of_the_deployment_and_its_seeds(self) -> None:
        here = self.deployed("wedge")
        for kind in S.KINDS:
            a, b, c = (L.run_episode(SETUPS["wedge"], here, position=3, kind=kind, seed=s)
                       for s in (SEED + 3, SEED + 3, SEED + 4))
            self.assertEqual(dataclasses.replace(a.recorded, seconds=0.0),
                             dataclasses.replace(b.recorded, seconds=0.0))
            self.assertNotEqual(a.recorded.steps, c.recorded.steps)

    def test_the_record_is_the_trace(self) -> None:
        """Each step against the entry of the trace it was read from; consecutive states meet; the
        observation names are those the belief track gave the tables."""
        here, tracks = self.deployed("jam"), []
        real = L.Listening

        def listening(*given: Any) -> Any:
            tracks.append(real(*given))
            return tracks[-1]
        for e in range(20):
            with mock.patch.object(L, "Listening", listening):
                ran = L.run_episode(SETUPS["jam"], here, position=e, kind=N.kind_of(e),
                                    seed=SEED + e)
            steps = ran.recorded.steps
            self.assertEqual(ran.recorded.initial, steps[0].pre)
            for before, after in zip(steps, steps[1:]):
                self.assertEqual(before.post, after.pre)
            self.assertEqual(L.observation_names(ran),
                             tuple(x.observation for x in tracks[-1].log))
            self.assertEqual([s.call for s in steps], [x.action for x in tracks[-1].log])
            self.assertEqual(set(ran.versions), {"t15.r1"})
            self.assertIsNone(ran.fault)

    def test_a_defect_is_raised(self) -> None:
        """An exception that is no fault of the world is not recorded as one."""
        here = self.deployed("wedge")
        with mock.patch.object(L, "symbolic_literals", side_effect=KeyError("a defect")):
            with self.assertRaises(KeyError):
                L.run_episode(SETUPS["wedge"], here, position=0, kind=S.GREEDY, seed=SEED)


# ── integration test 1 ──────────────────────────────────────────────────────────────────────
class TestACallTheTrueModelDoesNotHave(Case):

    def test_a_static_precondition_removed(self) -> None:
        """Without `handle(place)` the derived gate offers `Goto(A,goal)`, which no table of the
        true model has. The backend refuses it or walks; collection, the record, the deployments
        and the reading of the evidence complete, and the refusal is typed evidence."""
        for model in ("wedge", "jam"):
            absent = table_actions(json.loads(start(model, "R2:Goto:+:handle(place)"))
                                   ) - table_actions(C.base_document(model))
            self.assertEqual(absent, {"Goto(A,goal)", "Goto(B,goal)"})
            x = self.session(model, "R2:Goto:+:handle(place)", name=model)
            ran = self.unit(x, model)
            offered = [s for r in ran for s in r.recorded.steps if absent & set(s.offered)]
            called = [s for s in offered if s.call in absent]
            self.assertGreater(len(called), 5)
            refused = [s for s in called if s.failure == "rejected_before_transition"]
            self.assertGreater(len(refused), 0)
            for s in refused:
                self.assertEqual((s.status, s.pre), ("failure", s.post))
                self.assertIn(("status", "fail"), s.symbols)
                self.assertTrue(s.messages)
            self.assertEqual([r.fault for r in ran], [None] * 40)
            self.assertEqual(len(x.evidence), 40)
            self.assertEqual(sum(len(e.transitions) for e in x._episodes),
                             sum(len(r.recorded.steps) for r in ran))
            self.assertEqual(x.in_force().values,
                             DP.fitted_values(x.in_force().document, x._episodes))
            self.assertGreater(len(x.deployments.history()), 3)

    def test_the_three_channels_stay_apart(self) -> None:
        """A refusal the model did not expect is a discrepancy of its step, ends the episode
        through the planner, and is neither a fault nor a divergence."""
        x = self.session("wedge", "R1:Goto/outcome:agent=A", UNCHANGED)
        ran = self.unit(x, "wedge")
        seen = [r for r in ran if any(s.discrepancies for s in r.recorded.steps)]
        self.assertGreater(len(seen), 0)
        for r in seen:
            self.assertEqual(r.recorded.steps[-1].discrepancies, ("unexpected_outcome",))
            self.assertEqual((r.recorded.end, r.fault), ("halted_no_plan", None))
            self.assertFalse(any(s.discrepancies for s in r.recorded.steps[:-1]))


# ── faults (decision 4) ─────────────────────────────────────────────────────────────────────
class TestFaults(Case):

    def one(self, loop_class: Type[ExecutiveLoopManager], here: Optional[N.InForce] = None,
            seed: int = SEED + 1) -> L.Ran:
        return L.run_episode(SETUPS["wedge"], here or self.deployed("wedge"), position=0,
                             kind=S.EXPLORATION, seed=seed, loop_class=loop_class)

    def test_class_a(self) -> None:
        """A planner failure: the records stand, nothing is censored, and the unit goes on
        testing."""
        whole, ran = self.one(ExecutiveLoopManager), self.one(PlannerFails)
        self.assertEqual((ran.fault, ran.recorded.end), (N.CLASS_A, S.FAULTED))
        self.assertEqual(ran.recorded.steps, whole.recorded.steps[:2])
        self.assertIsNone(ran.recorded.censored)
        x = self.session("wedge", "R1:Goto/outcome:agent=A")
        self.unit(x, "wedge", faults={4: PlannerFails})
        self.assertFalse(x.fault_affected)
        self.assertIn("T", [e.category for e in x.unit.log])

    def test_the_attempts_read_twice(self) -> None:
        """Every step of the episodes whose observation is lost: the trace and the record name the
        same attempts, refused ones and arrivals included, and a censored attempt keeps whether the
        backend refused it. An attempt without a result is not known to be refused."""
        here = self.deployed("wedge", "R2:Goto:+:handle(place)")
        seen: Dict[Tuple[Optional[bool], bool], int] = {}

        def one(position: int, where: str = "", at: int = 0) -> L.Ran:
            got = L.run_episode(SETUPS["wedge"], here, position=position,
                                kind=S.EXPLORATION if position % 2 else S.GREEDY,
                                seed=SEED + position, loop_class=backend_fails(where, at)
                                if where else ExecutiveLoopManager)
            self.assertEqual(got.witnessed, read_from_the_record("wedge", got))
            return got
        for position in range(6):
            whole = one(position)
            for k, step in enumerate(whole.recorded.steps):
                got = one(position, "observe", k + 1)
                lost = got.recorded.censored
                assert lost is not None
                self.assertEqual((got.fault, len(got.recorded.steps)), (N.CLASS_B, k))
                self.assertEqual((lost.call, lost.post), (step.call, step.post))
                self.assertEqual(lost.refused, step.failure == "rejected_before_transition")
                self.assertEqual(got.witnessed, whole.witnessed[:k + 1])
                key = (lost.refused, got.witnessed[-1][2])
                seen[key] = seen.get(key, 0) + 1
            hidden = one(position, "execute_skill", 1)
            assert hidden.recorded.censored is not None
            self.assertIsNone(hidden.recorded.censored.refused)
            self.assertEqual(hidden.witnessed, ((whole.witnessed[0][0], False, False),))
        self.assertEqual(set(seen), {(True, False), (False, False), (False, True)})

    def test_a_harness_that_loses_a_record(self) -> None:
        """The records of an episode and what the trace was seen to attempt are read apart. When one
        of the two has an attempt less, the episode is refused where it is made."""
        read, seen = L._read, L._witnessed

        def shorter(*args: Any) -> Any:
            steps, censored = read(*args)
            return steps[:-1], censored
        for name, change, reason in (
                ("_read", shorter, "results on the trace"),
                ("_witnessed", lambda *args: seen(*args)[:-1], "attempts on the trace")):
            for loop_class in (ExecutiveLoopManager, backend_fails("observe", 2)):
                with self.subTest(name), mock.patch.object(L, name, change):
                    with self.assertRaisesRegex(L.HarnessError, reason):
                        self.one(loop_class)

    def test_a_tally_from_another_place(self) -> None:
        """The episodes of a tally follow each other, from wherever its first one is."""
        here, tally = self.deployed("wedge"), L.Tally()

        def at(position: int) -> L.Ran:
            return L.run_episode(SETUPS["wedge"], here, position=position, kind=S.EXPLORATION,
                                 seed=SEED + position)
        for position in (7, 8):
            tally.add(at(position))
        self.assertEqual((tally.first, tally.episodes), (7, 2))
        for position in (7, 8, 10):
            with self.assertRaisesRegex(L.HarnessError, f"episode {position} after 2 from 7"):
                tally.add(at(position))

    def test_the_line_of_every_kind_of_episode(self) -> None:
        """A.11, 1 to 4, on episodes of the executive with a fault at every place where one can
        come: the reset, the first and the later reads of the state, the call, the observation, and
        the planner. The line, the records and the attempts of each are accepted by the runner's
        reader and by the verifier; without one record, or with other attempts, by neither."""
        here, true = self.deployed("wedge", "R2:Goto:+:handle(place)"), C.base_document("wedge")
        tally, ran, evidence, traces = L.Tally(), [], [], []
        checks, model = V.Checks(true, 50), I.Model(true)
        words, reward, kinds = I.Words(model), I.Reward(model, 50), set()
        planners = [None, PlannerFails, backend_fails("reset", 1)]
        for seed in range(5):
            for loop_class in (*planners, *(backend_fails(where, at) for where in (
                    "export_full_state", "execute_skill", "observe") for at in (1, 2, 3, 5, 8, 11)),
                               *(type("Late", (MonitorFails,), {"at": at}) for at in range(1, 13))):
                got = L.run_episode(SETUPS["wedge"], here, position=len(ran), seed=SEED + seed,
                                    kind=S.EXPLORATION if seed % 2 else S.GREEDY,
                                    loop_class=loop_class or ExecutiveLoopManager)
                ran.append(got)
                tally.add(got)
                view, states, _ = S.separate(got.recorded)
                found = S.learning_episodes(S.ObservationView((view,)), [states])
                evidence.append(V.sequences_of(true, found)[0] if found else [])
                traces.append(V.encode(checks.rules, V.attempts_of(checks.rules, got.recorded)))
                line = L.line_of(got.line())
                assert line is not None
                self.assertEqual((line.attempts, line.complete, line.primitive), (
                    len(got.recorded.steps) + (got.recorded.censored is not None),
                    len(got.recorded.steps), got.primitive))
                self.assertEqual(got.digest(), sum(map(V.record_number, evidence[-1])) % 2 ** 256)
                stop = got.stop()
                kinds.add((line.end, stop and stop["class"], stop is None or stop["began"],
                           line.attempts - line.complete, traces[-1].endswith("*")))
        self.assertLessEqual({
            ("g", None, True, 0, True), ("n", None, True, 0, False), ("f", "A", True, 0, False),
            ("f", "B", False, 0, False), ("f", "B", True, 0, False), ("f", "B", True, 1, False),
            ("f", "B", True, 0, True), ("f", "B", True, 1, True)}, kinds)
        said, total = tally.to_json(), tally.total()
        records = collections.Counter(r for e in evidence for r in e)

        def both(records: Any, said: Any, traces: Any) -> List[bool]:
            """Whether each of the two readers accepts."""
            mine = checks.tally(said, len(ran)) or checks.evidence(records, said, total
                ) or checks.sequences(evidence, said) or checks.attempts(traces, said)
            try:
                I.check_tally(said, len(ran), "x")
                words.check([(I.fixed(V.record_json(r)), n) for r, n in records.items()],
                            I.read_lines(said, "x"), said["stops"], total, "x")
                I.check_attempts(reward, traces, said, "x")
            except I.IntegrityError:
                return [mine is None, False]
            return [mine is None, True]
        self.assertEqual(both(records, said, traces), [True, True])
        for r in records:
            self.assertEqual(both(records - collections.Counter([r]), said, traces), [False, False])
            self.assertEqual(both(records + collections.Counter([r]), said, traces), [False, False])
        for i, text in enumerate(traces):
            stop = ran[i].stop()
            for other in {text[:-1], text + "d", "", "d" + text, text.rstrip("*") + "*" * (
                    not text.endswith("*"))} - {text}:
                with self.subTest(text=text, other=other, line=ran[i].line()):
                    # After a fault of class B nobody but the trace says whether the goal was seen.
                    unknown = stop is not None and stop["class"] == "B" and len(
                        other.rstrip("*")) == len(text.rstrip("*")) and other[-2:-1].islower()
                    found = both(records, said, [*traces[:i], other, *traces[i + 1:]])
                    self.assertIn(found, ([[False] * 2, [True] * 2] if unknown else [[False] * 2]))

    def test_an_end_that_this_executive_does_not_have(self) -> None:
        """The policy of the composition does not halt after repeated failures; a run in which it
        did would stop and not be written as something else."""
        got = self.one(ExecutiveLoopManager)
        with self.assertRaisesRegex(L.HarnessError, "halted_repeated_failure"):
            dataclasses.replace(got, recorded=dataclasses.replace(
                got.recorded, end="halted_repeated_failure")).line()
        tally = L.Tally()
        tally.add(got)
        with self.assertRaisesRegex(L.HarnessError, "episode 0 after 1 from 0"):
            tally.add(got)

    def test_class_b(self) -> None:
        """The records before the fault stand; the attempt it hides is listed apart; an attempt
        that had been read whole is a record. The end is the fault."""
        whole = self.one(ExecutiveLoopManager)
        for name, (loop_class, read, count) in CLASS_B_LOOPS.items():
            with self.subTest(name):
                ran = self.one(loop_class)
                self.assertEqual((ran.fault, ran.recorded.end), (N.CLASS_B, S.FAULTED))
                self.assertEqual(ran.recorded.steps, whole.recorded.steps[:count])
                hidden = ran.recorded.censored
                self.assertEqual(hidden is None, read)
                if hidden is not None:
                    lost = whole.recorded.steps[count]
                    self.assertEqual((hidden.call, hidden.pre), (lost.call, lost.pre))
                view, states, replay = S.separate(ran.recorded)
                self.assertEqual(len(view.steps), count)
                self.assertEqual(len(S.missing_attempts([states])), 0 if read else 1)
                self.assertEqual(len(replay.censored), 0 if read else 1)

    def test_a_fault_at_the_reset_or_at_a_read_of_the_state(self) -> None:
        whole = self.one(ExecutiveLoopManager)
        lost = self.one(backend_fails("reset", 1))
        self.assertEqual((lost.fault, lost.recorded.initial, lost.recorded.steps),
                         (N.CLASS_B, None, ()))
        first = self.one(backend_fails("export_full_state", 1))
        self.assertEqual((first.fault, first.recorded.initial), (N.CLASS_B, None))
        later = self.one(backend_fails("export_full_state", 3))
        self.assertEqual((later.fault, later.recorded.steps, later.recorded.censored),
                         (N.CLASS_B, whole.recorded.steps[:2], None))
        for ran in (lost, first, later):
            self.assertIn("ConnectionError", ran.recorded.reason)

    def test_the_unit_after_a_class_b_fault(self) -> None:
        """No later record of the episode is evidence, no test is evaluated, repair and refits go
        on, and the next episode is what it is without the fault."""
        removal = "R1:Goto/outcome:agent=A"
        clean = self.session("wedge", removal, name="clean", horizon=10)
        before = self.unit(clean, "wedge")
        for name, (loop_class, read, count) in CLASS_B_LOOPS.items():
            with self.subTest(name):
                x = self.session("wedge", removal, name=name.replace(" ", "-"))
                with mock.patch.object(H._Look, "test", side_effect=AssertionError), \
                        mock.patch.object(H._Look, "confirm", side_effect=AssertionError), \
                        mock.patch.object(H._Look, "reversed_change", side_effect=AssertionError), \
                        mock.patch.object(H._Look, "withdraw", side_effect=AssertionError):
                    ran = self.unit(x, "wedge", faults={5: loop_class})
                kept = len(before[5].recorded.steps[:count])
                self.assertEqual(len(x._episodes[5].transitions), kept)
                self.assertTrue(x.fault_affected)
                self.assertEqual([e.category for e in x.unit.log if e.kind == H.CHANGE], ["F1"])
                self.assertEqual([r.recorded.steps for r in ran[6:10]],
                                 [r.recorded.steps for r in before[6:10]])
                self.assertEqual([r.recorded.initial for r in ran[6:10]],
                                 [r.recorded.initial for r in before[6:10]])
                self.assertEqual(x.in_force().values.mode, DP.FITTED)
                self.assertEqual(len(x.evidence), 40)

    def test_the_class_of_a_fault(self) -> None:
        """What is not known to have come before every draw is of class B."""
        def entry(kind: FaultKind, source: str = "x", message: str = "", execution: Any = None,
                  call: Any = "c", detail: str = "") -> Any:
            return SimpleNamespace(faults=(InfrastructureFault(
                kind=kind, message=message or "m", source=source, detail=detail),),
                execution=execution, selected_call=call)
        refusal = "refused: execution after the terminal state"
        for e, expected in (
                (entry(FaultKind.PLANNER_COMPUTATION_FAILURE, call=None), N.CLASS_A),
                (entry(FaultKind.MISSING_GROUNDING), N.CLASS_A),
                (entry(FaultKind.MALFORMED_SKILL_CALL), N.CLASS_A),
                (entry(FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "runtime/loop.py::run",
                       call=None), N.CLASS_A),
                (entry(FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "runtime/loop.py::_run_cycle",
                       call=None), N.CLASS_A),
                (entry(FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "E.execute_skill", refusal),
                 N.CLASS_A),
                (entry(FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "E.execute_skill", refusal,
                       detail="primitive_steps_before_failure=0"), N.CLASS_B),
                *((entry(k, "E.execute_skill", refusal), N.CLASS_B) for k in (
                    FaultKind.MALFORMED_BACKEND_RESULT, FaultKind.BACKEND_API_EXCEPTION)),
                (entry(FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE), N.CLASS_B),
                (entry(FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "runtime/loop.py::_run_cycle"),
                 N.CLASS_B),
                (entry(FaultKind.PLANNER_COMPUTATION_FAILURE, execution="r"), N.CLASS_B),
                *((entry(k), N.CLASS_B) for k in (
                    FaultKind.MALFORMED_BACKEND_RESULT, FaultKind.SERIALIZATION_FAILURE,
                    FaultKind.BACKEND_API_EXCEPTION, FaultKind.NL_TRACK_FAILURE))):
            self.assertEqual(L.fault_class(e, False), expected, e.faults)
            self.assertEqual(L.fault_class(e, True), N.CLASS_B, e.faults)

    def test_no_text_makes_an_attempt_that_ran_a_refusal(self) -> None:
        """The third attempt runs in the backend and its result is lost to a fault that calls itself
        a refusal, or a call that was never attempted, or to the answer for such a call. The
        class, the hidden attempt and what follows are those of the same fault with a plain
        text."""
        def fault(kind: FaultKind, message: str, detail: str) -> Type[ExecutiveLoopManager]:
            return outcome_lost(InfrastructureFault(
                kind=kind, message=message, detail=detail, source="test.backend"))
        kinds, key = FaultKind, "primitive_steps_before_failure=3"
        whole = self.one(ExecutiveLoopManager)
        for i, loop in enumerate((
                fault(kinds.BACKEND_API_EXCEPTION, "outcome unavailable", ""),
                fault(kinds.BACKEND_API_EXCEPTION, "refused: outcome unavailable", ""),
                fault(kinds.MALFORMED_BACKEND_RESULT, "refused: outcome unavailable", key),
                fault(kinds.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "refused: no outcome", key),
                fault(kinds.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "refused: no outcome", ""),
                fault(kinds.EXECUTOR_MONITOR_PROTOCOL_FAILURE, "refused: no outcome", key.upper()),
                fault(kinds.MALFORMED_SKILL_CALL, "refused: outcome unavailable", ""),
                fault(kinds.MISSING_GROUNDING, "no such agent", ""),
                fault(kinds.PLANNER_COMPUTATION_FAILURE, "refused: no plan", ""),
                outcome_replaced(MalformedCall(reason="not a call")),
                outcome_replaced(UngroundedCall(call="c", reason="no such agent")))):
            with self.subTest(case=i):
                ran = self.one(loop)
                self.assertEqual((ran.fault, ran.recorded.steps),
                                 (N.CLASS_B, whole.recorded.steps[:2]))
                hidden, lost = ran.recorded.censored, whole.recorded.steps[2]
                assert hidden is not None
                self.assertEqual((hidden.call, hidden.pre), (lost.call, lost.pre))
                x = self.session("wedge", "R1:Goto/outcome:agent=A", name=f"unit{i}", horizon=20)
                with mock.patch.object(H._Look, "test", side_effect=AssertionError):
                    self.unit(x, "wedge", faults={5: loop})
                self.assertTrue(x.fault_affected)
                self.assertEqual(len(S.missing_attempts(x.evidence.states())), 1)

    def test_a_refusal_from_inside_an_attempt(self) -> None:
        """The contract forbids it, and the attempt is counted before it can raise."""
        package = SETUPS["wedge"].package
        real = package.make_environment

        def make(**given: Any) -> Any:
            env, calls = real(**given), []
            attempt = env._attempt

            def refusing(*args: Any) -> Any:
                calls.append(args)
                if len(calls) == 3:
                    raise InfrastructureFaultError(InfrastructureFault(
                        kind=FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE, message="refused: no",
                        source="test.backend"))
                return attempt(*args)
            env._attempt = refusing
            return env
        with mock.patch.object(package, "make_environment", make):
            found = self.one(ExecutiveLoopManager)
        self.assertEqual((found.fault, len(found.recorded.steps)), (N.CLASS_B, 2))
        self.assertIsNotNone(found.recorded.censored)

    def test_a_count_that_misses_the_attempts_is_an_error(self) -> None:
        """An object that passes attributes on has the kit's `_attempt` and does not make the
        attempts through it: the first episode with a result says so."""
        package = SETUPS["wedge"].package
        real = package.make_environment

        class Wrapper:
            def __init__(self, env: Any) -> None:
                self._inner = env

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)
        with mock.patch.object(package, "make_environment",
                               lambda **given: Wrapper(real(**given))), \
                self.assertRaisesRegex(L.HarnessError, "0 counted attempts"):
            self.one(ExecutiveLoopManager)

    def test_a_call_the_backend_did_not_attempt(self) -> None:
        """The typed answers of a backend that attempted nothing are of class A."""
        whole = self.one(ExecutiveLoopManager)
        for answer in (MalformedCall(reason="not a call"), UngroundedCall(
                call="c", reason="no such agent")):
            ran = self.one(answers(answer))
            self.assertEqual((ran.fault, ran.recorded.steps, ran.recorded.censored),
                             (N.CLASS_A, whole.recorded.steps[:2], None))

    def test_a_truncated_episode_is_refused_before_a_draw(self) -> None:
        """The backend stops at 200 primitive steps; a call after it is refused, not drawn."""
        package, here = SETUPS["wedge"].package, self.deployed("wedge")
        real = package.make_environment

        def short(**given: Any) -> Any:
            env = real(**given)
            inner = env._backend
            while not hasattr(inner, "_step_count"):
                inner = inner._env
            inner.max_steps = 12
            return env
        with mock.patch.object(package, "make_environment", short):
            ran = L.run_episode(SETUPS["wedge"], here, position=0, kind=S.GREEDY, seed=SEED,
                                planner=Script(here, ("Goto(A,handle_left)",) + (
                                    "Inspect(B,door)",) * 30))
        self.assertEqual((ran.fault, ran.recorded.end, ran.recorded.censored),
                         (N.CLASS_A, S.FAULTED, None))
        self.assertIn(L.REFUSED, ran.recorded.reason)
        self.assertGreater(len(ran.recorded.steps), 2)

    def test_an_episode_that_ends_at_the_limit(self) -> None:
        """A.8, 3: the backend's limit is met by the last step of an episode that ends as others do.
        It is reported as at the limit and has no fault, and one step less is not reported."""
        run = partial(L.run_episode, SETUPS["wedge"], self.deployed("wedge"), position=0,
                      kind=S.GREEDY, seed=SEED)
        whole = run()
        self.assertEqual((whole.fault, whole.stop()), (None, None))
        self.assertGreater(whole.primitive, 0)
        with mock.patch.object(L, "BACKEND_STEPS", whole.primitive + 1):
            self.assertIsNone(run().stop())
        with mock.patch.object(L, "BACKEND_STEPS", whole.primitive):
            ran = run()
            self.assertEqual(ran.recorded.steps, whole.recorded.steps)
            self.assertEqual(ran.stop(), {
                "episode": 0, "end": whole.recorded.end, "reason": whole.recorded.reason,
                "primitive": whole.primitive, "limit": True, "hidden": False, "began": True,
                "class": None})


# ── exploration ─────────────────────────────────────────────────────────────────────────────
class TestExploration(Case):

    def test_the_registered_indices(self) -> None:
        registered = list(range(1, 80, 2)) + list(range(81, 640, 4))
        self.assertEqual(len(registered), 180)
        self.assertEqual([e for e in range(640) if N.kind_of(e) == S.EXPLORATION], registered)

    def test_the_explorer_plans_in_an_exploration_episode_and_in_no_other(self) -> None:
        """Through `PomdpServices.plan`: every call of an exploration episode is a draw of the
        random planner among what the derived gate offers; a greedy episode takes the deployed
        policy's."""
        x = self.session("wedge", horizon=100, arm=UNCHANGED)
        made: List[int] = []

        class Counting(RandomPlanner):
            def __init__(self, tables: Any, seed: int) -> None:
                made.append(seed)
                super().__init__(tables, seed)
        with mock.patch.object(L, "RandomPlanner", Counting):
            ran = self.unit(x, "wedge")
        self.assertEqual(made, [SEED + e + 100_000_000 for e in range(100)
                                if e < 80 and e % 2 or e >= 80 and e % 4 == 1])
        here = x.in_force()
        twin = L.derived_twin(SETUPS["wedge"], here)
        for r in ran[:30]:
            draws = random.Random(r.recorded.exploration_seed)
            for s in r.recorded.steps:
                visible = SimpleNamespace(
                    at=[(a[0], a[1]) for n, a in s.pre if n == "at"], door="door",
                    door_open=("open", ("door",)) in s.pre)
                self.assertEqual(set(s.offered), set(twin.offers(visible)))
                if r.recorded.kind == S.EXPLORATION:
                    self.assertEqual(s.call, draws.choice(s.offered))


# ── the paired executions (criterion 7) ─────────────────────────────────────────────────────
class Script:
    """A planner that calls a fixed sequence, whatever it observes."""

    def __init__(self, here: N.InForce, calls: Sequence[str]) -> None:
        self.states, self.actions = here.tables.states, here.tables.actions
        self._calls = list(calls)

    def best_action(self, belief: Sequence[Any], allowed: Optional[Collection[int]] = None) -> int:
        i = self.actions.index(self._calls.pop(0))
        if allowed is not None and i not in allowed:
            raise ValueError("the script's call is not offered")
        return i


PULL, SHAKE = "CooperateOpen(A,door,B)", "ClearJam(A,handle_left,door)"
WALK = ("Goto(A,handle_left)", "Goto(B,handle_right)")
SCRIPTS = {
    "wedge": (WALK + (PULL, SHAKE, PULL),
              ("Inspect(B,door)", WALK[0], "Inspect(B,door)", SHAKE, "Inspect(B,door)", WALK[1],
               PULL)),
    "jam": (WALK + (PULL, SHAKE, "ClearJam(B,handle_right,door)", PULL),)}


class TestPairs(Case):

    def groups(self, model: str, removal: str, script: Sequence[str]
               ) -> Dict[Any, List[Tuple[S.RecordedEpisode, int]]]:
        """The registered search: every development seed of the block under one fixed sequence of
        calls, grouped by the public history up to each step."""
        here = self.deployed(model, removal)
        found: Dict[Any, List[Tuple[S.RecordedEpisode, int]]] = collections.defaultdict(list)
        for seed in PAIRS:
            r = L.run_episode(SETUPS[model], here, position=0, kind=S.GREEDY, seed=seed,
                              planner=Script(here, script),
                              config=OrchestrationConfig(executive_step_budget=len(script)))
            history: Tuple[Any, ...] = ()
            for k, s in enumerate(r.recorded.steps):
                history += ((s.call, s.visible, s.symbols),)
                found[history].append((r.recorded, k))
        return found

    def test_the_public_part_does_not_depend_on_the_hidden_one(self) -> None:
        """Two episodes with one public history and other hidden states: the calls offered, the
        status, the discrepancies and, for whole episodes, the end are equal at every step, and
        the views are the same bytes. Also when the gate is that of an injected start."""
        for model, scripts in SCRIPTS.items():
            for removal in ("", "R2:Goto:+:handle(place)"):
                for script in scripts:
                    pairs = whole = 0
                    for group in self.groups(model, removal, script).values():
                        hidden = {(e.initial, e.steps[k].pre, e.steps[k].post) for e, k in group}
                        self.assertEqual(len({(e.steps[k].offered, e.steps[k].status,
                                               e.steps[k].discrepancies) for e, k in group}), 1)
                        pairs += len(hidden) > 1
                        full = [e for e, k in group if k + 1 == len(e.steps)]
                        if len(full) == len(group):
                            views = {S.separate(e)[0] for e in full}
                            self.assertEqual(len({S.ObservationView((v,)).dumps()
                                                  for v in views}), 1)
                            self.assertEqual(len({e.end for e in full}), 1)
                            whole += len({(e.initial, e.steps[-1].post) for e in full}) > 1
                    self.assertGreater(pairs, 3, (model, script))
                    self.assertGreater(whole, 0, (model, script))

    def test_the_class_of_a_failure_does(self) -> None:
        """The finding: after a failed pull in Wedge the class of the failure says whether the
        door was jammed, because the pull wedges a jammed door. So it is not in the view."""
        after = collections.defaultdict(set)
        for group in self.groups("wedge", "", SCRIPTS["wedge"][0]).values():
            if len(group[0][0].steps) and group[0][1] == 2:
                for e, k in group:
                    if e.steps[k].status == "failure":
                        after[e.steps[k].failure].add(("jammed", ("door",)) in e.steps[k].pre)
        self.assertEqual(dict(after), {"partial_execution": {True}, "unchanged": {False}})
        self.assertNotIn("failure", {f.name for f in dataclasses.fields(S.ObservedStep)})


# ── the machine ─────────────────────────────────────────────────────────────────────────────
class TestWatchdog(unittest.TestCase):

    def test_it_stops_a_run_that_takes_too_much(self) -> None:
        gib = 1024 ** 3
        uses = [L.Use(2 * gib, 9 * gib), L.Use(8 * gib, 4 * gib), L.Use(8 * gib + 1, 9 * gib),
                L.Use(gib, 4 * gib - 1)]
        dog = L.Watchdog(lambda: uses.pop(0))
        dog.check()
        dog.check()
        for _ in range(2):
            with self.assertRaises(L.OutOfMemoryBudget):
                dog.check()
        self.assertEqual(dog.peak, L.Use(8 * gib + 1, 4 * gib - 1))
        self.assertEqual(L.WORKERS, 3)

    def test_it_counts_the_processes_a_run_started(self) -> None:
        alone = L.memory_use()
        self.assertGreater(alone.resident, 10 * 1024 ** 2)
        self.assertGreater(alone.available, alone.resident)
        child = subprocess.Popen([sys.executable, "-c", "x = bytearray(60 * 2 ** 20); print(1, "
                                  "flush=True); input()"], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE)
        try:
            assert child.stdout is not None
            child.stdout.readline()
            self.assertGreater(L.memory_use().resident, alone.resident + 50 * 1024 ** 2)
        finally:
            child.communicate(b"\n")


class TestBoundary(unittest.TestCase):

    def test_it_types_what_the_loop_does_not(self) -> None:
        class Env:
            def reset(self, *, seed: Any) -> None:
                raise OSError("no reset")

            def export_full_state(self) -> None:
                raise InfrastructureFaultError(InfrastructureFault(
                    kind=FaultKind.SERIALIZATION_FAILURE, message="typed", source="env"))
        env = L.Boundary(Env())
        with self.assertRaises(InfrastructureFaultError) as caught:
            env.reset(seed=1)
        self.assertEqual(caught.exception.fault.kind, FaultKind.BACKEND_API_EXCEPTION)
        with self.assertRaises(InfrastructureFaultError) as caught:
            env.export_full_state()
        self.assertEqual(caught.exception.fault.message, "typed")       # and passes on the rest

    def test_what_counts_as_an_attempt(self) -> None:
        """Where the backend has a place at which it attempts, a call that comes to it, whatever is
        said of it afterwards; and in any other backend every call."""
        class Plain:
            def execute_skill(self, call: Any) -> Any:
                return MalformedCall(reason=call)

        class Kit(Plain):
            def execute_skill(self, call: Any) -> Any:
                return self._attempt(call) if call == "drawn" else super().execute_skill(call)

            def _attempt(self, call: Any) -> Any:
                return super().execute_skill(call)
        for backend, counts in ((Plain(), [1, 2]), (Kit(), [0, 1])):
            env, found = L.Boundary(backend), []
            for call in ("refused", "drawn"):
                self.assertIsInstance(env.execute_skill(call), MalformedCall)
                found.append(env.drew)
            self.assertEqual(found, counts)


if __name__ == "__main__":
    unittest.main()
