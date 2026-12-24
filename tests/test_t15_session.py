"""T15 S5b: `pomdp.session` and `pomdp.twin` (ADR T15, decisions 9.1, 9.3 and 10, with 7.7 and 8;
subtask S5, acceptance criteria 3 to 10).

The world of these tests is the toy of T13: `Press(x)` lights an item. In the true model a soft
item stays dark; `soft` is hidden and the start model has lost that condition. `World` samples
the true model exactly and plays the harness. On its default stream the log is a forced repair,
the tested split that explains it and the withdrawal of the repair; on others the split is on the
opposite sign of `soft`, and then the repair stays as the case that catches the rest. The policies
are QMDP (`test-qmdp`): no Julia.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple
from unittest import mock

from pomdp import anytime as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import session as N
from pomdp import store as S
from pomdp import twin as W
from pomdp.bundle import derived_applicable
from pomdp.fit import fit_parameters, fitted_domain
from pomdp.generation import accept
from pomdp.graph import build_graph
from pomdp.ground import Grounding
from pomdp.reference import ReferenceModel
from shared.contracts import DomainServices, RecoveryProvider
from shared.planner_result import PlannerFailure
from shared.skill_ir import Deterministic, LiftedLiteral, Predicate
from shared.skills import MalformedCall, SymbolicallyInapplicable, ValidatedCall
from shared.versioning import ModelVersion
from tests import t12_corpus as C
from tests.test_t13_score import atom, one, toy, two
from tests.test_t15_changes import beta

Json = Dict[str, Any]
NODE = "Press/outcome"
SIGNAL = [([], two("r", "lo", "hi"))]
START = toy([([], one("up")), ([], one("down"))], SIGNAL, beta("h", "r"), "h")
TRUE = toy([([atom("soft", "x", positive=False)], one("up")), ([], one("down"))], SIGNAL,
           beta("h", "r"), "h")

ALONE = N.Arm("S1", A.S1, H.look, True)
WITH_LLM = N.Arm("H1", A.H1, H.look, True)
VALUES_ONLY = N.Arm("P", A.S1, N.refit_only, False)
UNCHANGED = N.Arm("START", A.S1, None, False)


class Crash(BaseException):
    """The process stops here. Not an `Exception`, so nothing can take it for a failed solve."""


# ── the harness of these tests ──────────────────────────────────────────────────────────────
class World:
    """Samples the true model. An episode is a function of the seed and its position."""

    def __init__(self, document: Json = TRUE, seed: int = 4, steps: int = 4) -> None:
        domain, problem = accept(document, P.LOAD_STAMP)
        values = {p.name: Fraction(1, 2) for p in domain.parameters}
        self.g = Grounding(fitted_domain(domain, values, ModelVersion(0, "true")), problem)
        self.m = ReferenceModel(self.g)
        self.seed, self.steps = seed, steps

    @staticmethod
    def draw(rng: random.Random, row: Sequence[Tuple[Any, Fraction]]) -> Any:
        x = rng.randrange(math.lcm(*(p.denominator for _, p in row)))
        for value, p in row:
            x -= int(p * math.lcm(*(q.denominator for _, q in row)))
            if x < 0:
                return value
        raise AssertionError

    def report(self, wanted: N.EpisodeWanted, here: N.InForce, **more: Any) -> N.EpisodeReport:
        rng = random.Random(f"{self.seed}/{wanted.position}")
        state = initial = self.draw(rng, list(self.g.initial_support()))
        channels = [c.name for c in self.m.channels]
        view, states = [], []
        for _ in range(self.steps):
            if self.g.is_goal(state):
                break
            offered = tuple(a for a in self.g.actions if self.m.applicable(state, a))
            action = rng.choice(offered)
            post, (visible, symbols) = self.draw(rng, list(self.m.step(state, action).items()))
            view.append(S.ObservedStep(
                tuple(a.name for a in offered), action.name, tuple(sorted(visible)),
                tuple(zip(channels, symbols)), "success", ()))
            states.append(S.PrivilegedStep(action.name, state, post, True))
            state = post
        end = N.GOAL if self.g.is_goal(state) else "budget_exhausted"
        given = N.EpisodeReport(
            S.ObservedEpisode(wanted.position, wanted.kind, here.sequence, tuple(view), end),
            S.PrivilegedEpisode(wanted.position, initial, tuple(states)),
            (str(here.version),) * len(view), here.tables_sha256, here.policy_sha256)
        return dataclasses.replace(given, **more)

    def broken(self, wanted: N.EpisodeWanted, here: N.InForce) -> N.EpisodeReport:
        """The same episode with its last attempt lost to a fault of class B."""
        r = self.report(wanted, here)
        last = dataclasses.replace(r.states.steps[-1], post=None, complete=False)
        return dataclasses.replace(
            r, fault=N.CLASS_B, view=dataclasses.replace(r.view, steps=r.view.steps[:-1],
                                                         end=S.FAULTED),
            states=dataclasses.replace(r.states, steps=r.states.steps[:-1] + (last,)))


class Case(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.root = Path(held.name)

    def session(self, arm: N.Arm = ALONE, document: Json = START, name: str = "unit",
                horizon: int = 80, on_step: Callable[[int], None] = lambda _: None,
                **more: Any) -> N.Session:
        root = self.root / name
        return N.Session(
            document, arm, S.EvidenceStore(root / "learner"),
            DP.DeploymentStore(root / "deployments", DP.BlobStore(root / "blobs"), on_step),
            S.Journal(root / "unit.jsonl"), DP.QMDP_SETTINGS,
            **{"final": False, "horizon": horizon, **more})

    def solve(self, x: N.Session, wanted: N.PolicyWanted) -> bool:
        self.assertEqual(wanted.settings, DP.QMDP_SETTINGS.dumps())
        pending = x._pending
        assert pending is not None
        return x.deploy(DP.qmdp_policy(pending.tables), DP.TEST_QMDP)

    def drive(self, x: N.Session, world: World, until: Optional[int] = None) -> N.Session:
        """Run to the horizon, or until an episode at the position `until` is asked."""
        while (wanted := x.next()) is not None:
            if isinstance(wanted, N.PolicyWanted):
                self.assertTrue(self.solve(x, wanted), x.failures)
            elif wanted.position == until:
                break
            else:
                x.receive(world.report(wanted, x.in_force()))
        return x


# ── the run of a unit ───────────────────────────────────────────────────────────────────────
class TestAUnit(Case):

    def test_from_the_start_model_to_the_true_structure(self) -> None:
        """A forced repair, the tested split that explains it, and the withdrawal of the repair:
        the deployed document has the rule of the true one, fitted on all the evidence."""
        x = self.drive(self.session(horizon=320), World())
        categories = [e.category for e in x.unit.log if e.kind != H.STATUS]
        self.assertEqual(categories, ["F1", "T", "W"])
        self.assertEqual(x.in_force().document, DP.written_form(TRUE))
        self.assertEqual(x.failures, ())
        self.assertEqual(x.in_force().values, DP.fitted_values(TRUE, x._episodes))
        self.assertEqual(x.unit.status, H.CONSISTENT)

    def test_the_schedule_of_exploration(self) -> None:
        chosen = [e for e in range(N.HORIZON) if N.kind_of(e) == S.EXPLORATION]
        self.assertEqual(len(chosen), 180)
        self.assertEqual(chosen[:3] + chosen[39:42], [1, 3, 5, 79, 81, 85])
        self.assertEqual({N.kind_of(e, False) for e in range(N.HORIZON)}, {S.GREEDY})
        x = self.session(dataclasses.replace(UNCHANGED, explore=False), horizon=6)
        self.drive(x, World())
        self.assertEqual({e.kind for e in x.evidence.view().episodes}, {S.GREEDY})

    def test_the_looks(self) -> None:
        """A quiet unit has the scheduled looks alone. A contradicted head and a rollback bring
        the next point of the grid; an arm without event looks does not take them."""
        self.assertLessEqual(set(N.SCHEDULED), set(N.GRID))
        self.assertEqual(len(N.GRID), 12)
        quiet = self.drive(self.session(document=START), World(START))
        self.assertEqual([b["end"] for b in quiet.looks], [10, 20, 40, 80])
        self.assertEqual([b["number"] for b in quiet.looks], [0, 1, 2, 3])
        self.assertEqual(quiet.unit.log, ())
        for arm, ends in ((ALONE, [10, 20, 30, 40, 60, 80]), (VALUES_ONLY, [10, 20, 40, 80])):
            x = self.session(arm, self.unrepairable(), name=arm.name)
            self.drive(x, World(self.lost_effect()))
            self.assertEqual([b["end"] for b in x.looks], ends)
            self.assertEqual(x.unit.status, H.UNRESOLVED)
            self.assertGreater(x.looks[-1]["contradicted"], 0)

    @staticmethod
    def unrepairable() -> Json:
        """No list for the channel: the symbol `hi` has no repair."""
        return toy([([], one("up"))], (), beta("h"), "h")

    @staticmethod
    def lost_effect() -> Json:
        return toy([([], one("up"))], [([], one("hi"))], beta("h"), "h")

    def test_a_look_after_a_rollback(self) -> None:
        x = self.drive(self.session(), World(START), until=30)
        self.assertEqual([b["end"] for b in x.looks], [10, 20])
        self.assertFalse(x._due())
        x._looks[-1] = {**x._looks[-1], "rolled_back": True}
        self.assertTrue(x._due())

    def test_the_head_changes_between_episodes_only(self) -> None:
        """Every episode names the deployment that was in force from its start to its end, and
        each deployment is that of one look."""
        x, seen = self.session(horizon=80), []
        world = World()
        while (wanted := x.next()) is not None:
            if isinstance(wanted, N.PolicyWanted):
                self.solve(x, wanted)
                continue
            before = x.in_force()
            report = world.report(wanted, before)
            x.receive(report)
            self.assertEqual(x.in_force(), before)
            seen.append(before.sequence)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual([e.model for e in x.evidence.view().episodes], seen)
        self.assertEqual(len(x.deployments.history()), 1 + len(x.looks))

    def test_the_arms_without_a_structural_change(self) -> None:
        """P refits on the same evidence at the scheduled looks; the start model stays at its
        prior means and has no look."""
        fitted = self.drive(self.session(VALUES_ONLY, name="p"), World())
        self.assertEqual(fitted.unit.log, ())
        self.assertEqual([t.deployment.values.mode for t in fitted.deployments.history()],
                         [DP.PRIOR_MEANS] + [DP.FITTED] * 4)
        domain, problem = accept(START, P.LOAD_STAMP)
        counted = fit_parameters(domain, problem, fitted._episodes, version=ModelVersion(0, "x"))
        self.assertEqual({p.name: (p.successes, p.trials) for p in counted.parameters},
                         {p.name: (p.successes, p.trials)
                          for p in fitted.in_force().values.parameters})
        start = self.drive(self.session(UNCHANGED, name="start"), World())
        self.assertEqual((start.looks, len(start.deployments.history())), ((), 1))
        self.assertEqual(start.in_force().values.mode, DP.PRIOR_MEANS)
        self.assertEqual(start.evidence.view().episodes[:10], fitted.evidence.view().episodes[:10])

    def test_the_arm_of_the_true_model(self) -> None:
        domain, problem = accept(TRUE, P.LOAD_STAMP)
        values = {p.name: Fraction(1, 2) for p in domain.parameters}
        data = json.dumps({"domain": fitted_domain(
            domain, values, ModelVersion(0, "true")).canonical(),
            "problem": problem.canonical()}).encode("utf-8")
        x = self.session(dataclasses.replace(UNCHANGED, name="T"), TRUE, horizon=4,
                         first=DP.true_values(data), true_document=data)
        self.drive(x, World())
        self.assertEqual(x.in_force().values.mode, DP.TRUE_VALUES)


# ── what a session is given ─────────────────────────────────────────────────────────────────
class TestGiven(Case):

    def test_an_episode_ran_under_the_deployment_in_force(self) -> None:
        x = self.drive(self.session(), World(), until=3)
        wanted, here = x.next(), x.in_force()
        assert isinstance(wanted, N.EpisodeWanted)
        good = World().report(wanted, here)
        view = good.view
        for change in ({"versions": ("t15.r0",)}, {"versions": good.versions + ("other.r1",)},
                       {"tables_sha256": "0" * 64}, {"policy_sha256": "0" * 64},
                       {"view": dataclasses.replace(view, model=2)},
                       {"view": dataclasses.replace(view, position=4)},
                       {"view": dataclasses.replace(view, kind=S.GREEDY)},
                       {"versions": ()}, {"view": dataclasses.replace(view, end=S.FAULTED)},
                       {"fault": N.CLASS_B}, {"fault": "C"}):
            with self.assertRaises(N.SessionError, msg=str(change)):
                x.receive(dataclasses.replace(good, **change))  # type: ignore[arg-type]
        lost = World().broken(wanted, here)
        for fault in (None, N.CLASS_A):
            with self.assertRaises(N.SessionError):
                x.receive(dataclasses.replace(lost, fault=fault))
        self.assertEqual(len(x.evidence), 3)
        x.receive(good)
        self.assertEqual(len(x.evidence), 4)

    def test_no_episode_while_a_policy_is_wanted(self) -> None:
        x = self.session()
        self.assertIsInstance(x.next(), N.PolicyWanted)
        with self.assertRaises(N.SessionError):
            x.in_force()
        self.drive(x, World(), until=10)
        with self.assertRaises(N.SessionError):
            x.deploy(b"{}", DP.TEST_QMDP)
        x = self.drive(self.session(name="b"), World(), until=9)
        wanted = x.next()
        assert isinstance(wanted, N.EpisodeWanted)
        report = World().report(wanted, x.in_force())
        x.receive(report)
        self.assertIsInstance(x.next(), N.PolicyWanted)
        with self.assertRaises(N.SessionError):
            x.receive(report)

    def test_a_fault_that_may_hide_a_draw_closes_the_unit(self) -> None:
        """The records before the fault stand, the attempt is counted as missing, the next
        episode is an episode like any other, and no test follows. A repair still does."""
        x = self.drive(self.session(), World(), until=4)
        wanted = x.next()
        assert isinstance(wanted, N.EpisodeWanted)
        x.receive(World().broken(wanted, x.in_force()))
        self.assertTrue(x.fault_affected)
        self.assertEqual(len(S.missing_attempts(x.evidence.states())), 1)
        with mock.patch.object(H._Look, "test", side_effect=AssertionError), mock.patch.object(
                H._Look, "confirm", side_effect=AssertionError):
            self.drive(x, World())
        self.assertEqual([e.category for e in x.unit.log if e.kind == H.CHANGE], ["F1"])
        self.assertEqual(len(x.evidence), 80)
        self.assertTrue(x.looks[-1]["closed_unit"])
        self.assertTrue(self.session().fault_affected)          # and after a recovery

    def test_a_reset_that_could_not_be_read(self) -> None:
        x = self.drive(self.session(), World(), until=2)
        wanted, here = x.next(), x.in_force()
        assert isinstance(wanted, N.EpisodeWanted)
        x.receive(N.EpisodeReport(
            S.ObservedEpisode(2, wanted.kind, here.sequence, (), S.FAULTED),
            S.PrivilegedEpisode(2, None, ()), (), here.tables_sha256, here.policy_sha256,
            N.CLASS_B))
        self.drive(x, World(), until=20)
        self.assertEqual((len(x.evidence), len(x._episodes)), (20, 19))
        self.assertEqual(self.session()._episodes, x._episodes)
        self.assertEqual([(b["end"], b["episodes"]) for b in x.looks], [(10, 9), (20, 19)])

    def test_a_fault_before_any_draw_leaves_the_testing(self) -> None:
        x = self.drive(self.session(), World(), until=2)
        wanted = x.next()
        assert isinstance(wanted, N.EpisodeWanted)
        report = World().report(wanted, x.in_force(), fault=N.CLASS_A)
        x.receive(dataclasses.replace(report, view=dataclasses.replace(
            report.view, end=S.FAULTED)))
        self.assertFalse(x.fault_affected)

    def test_it_holds_no_seed_and_no_way_to_evaluation_data(self) -> None:
        """Every path reachable from a session is in the folders it was given, and nothing it
        holds, or that its modules import, names a seed or the replay store."""
        x = self.drive(self.session(horizon=12), World())
        (self.root / "replay").mkdir()
        S.ReplayStore(self.root / "replay").append(S.ReplayRecord(
            0, "u", 0, "s", 77, 78, None, "p", "r", (), (), None, 0.0))
        paths, seen = set(), set()
        waiting: List[Any] = [x]
        while waiting:
            v = waiting.pop()
            if id(v) in seen:
                continue
            seen.add(id(v))
            self.assertNotIsInstance(v, (S.ReplayStore, S.ReplayRecord, random.Random))
            if isinstance(v, Path):
                paths.add(v)
            elif isinstance(v, dict):
                waiting += list(v) + list(v.values())
            elif isinstance(v, (list, tuple, set, frozenset)):
                waiting += list(v)
            elif hasattr(v, "__dict__") and type(v).__module__.startswith("pomdp"):
                waiting += list(vars(v).values())
                self.assertFalse([n for n in vars(v) if "seed" in n])
        self.assertTrue(paths)
        self.assertTrue(all(self.root / "unit" in p.parents for p in paths), paths)
        source = Path(N.__file__).read_text(encoding="utf-8")
        names = {n.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Name)}
        imported = {a.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)
                    for a in n.names}
        self.assertFalse({"ReplayStore", "ReplayRecord", "RecordedEpisode", "separate"}
                         & (names | imported))


# ── a failed deployment (7.7; integration test 4) ───────────────────────────────────────────
def alternatives(lineage: P.Lineage) -> List[Any]:
    """Two alternatives the evidence does not refuse at once, and one that is absent."""
    case = lineage.ids(NODE)[-1]
    soft = LiftedLiteral(Predicate("soft", ("x",)))
    lit = LiftedLiteral(Predicate("lit", ("x",)))
    return [(P.SplitCase(NODE, case, soft, Deterministic("down")),),
            (P.SplitCase(NODE, case, lit, Deterministic("up")),), None]


class Proposer:
    """A stub that counts the requests."""

    def __init__(self) -> None:
        self.asked: List[int] = []

    def __call__(self, lineage: P.Lineage, evidence: Any, number: int) -> List[Any]:
        self.asked.append(number)
        return alternatives(lineage)


class TestFailure(Case):

    def test_a_proposal_a_failed_solve_and_a_retry(self) -> None:
        """The failed look leaves the deployment, the log and the boundary; the weights and
        entries of the ledgers stay as they were registered; and the next look asks a round of
        its own, with another slot."""
        propose, world = Proposer(), World(seed=1)          # a greedy episode fails before each
        x = self.drive(self.session(WITH_LLM, propose=propose), world, until=9)
        wanted = x.next()
        assert isinstance(wanted, N.EpisodeWanted)
        x.receive(world.report(wanted, x.in_force()))
        before, unit = x.in_force(), x.unit
        self.assertIsInstance(x.next(), N.PolicyWanted)
        self.assertEqual(propose.asked, [0])
        x.failed("the solver stopped")
        self.assertEqual(x.in_force(), before)
        self.assertEqual((x.unit.log, x.unit.boundary, x.unit.closures),
                         (unit.log, unit.boundary, unit.closures))
        self.assertEqual([(f["look"], f["end"], f["stage"]) for f in x.failures],
                         [(0, 10, "solve")])
        kept = x.unit.ledgers
        spent = [s for y in kept.ledgers for s in y.spent]
        self.assertEqual((kept.rounds, len(spent)), (1, 3))
        self.assertGreater(sum(len(y.entries) for y in kept.ledgers), 0)
        self.assertEqual(x.next(), N.EpisodeWanted(10, S.GREEDY))   # not retried in its look
        self.drive(x, world, until=20)
        self.assertEqual(propose.asked, [0, 1])
        for y in kept.ledgers:                                  # as registered, and in place
            now = x.unit.ledgers.of(y.head)
            assert now is not None
            self.assertEqual(now.entries[:len(y.entries)], y.entries)
            self.assertEqual(now.spent[:len(y.spent)], y.spent)
        after = [s for y in x.unit.ledgers.ledgers for s in y.spent]
        self.assertEqual(len(set(after)), len(after))
        self.assertEqual(x.looks[0]["number"], 1)
        self.assertFalse(x.unit.first is None or x.unit.first.inside)

    def test_the_rounds_survive_everything(self) -> None:
        """Looks, changes of head, failed transactions and recoveries: three in a unit."""
        propose = Proposer()
        x = self.session(WITH_LLM, propose=propose, horizon=320)
        world, k = World(), 0
        while (wanted := x.next()) is not None:
            if isinstance(wanted, N.EpisodeWanted):
                x.receive(world.report(wanted, x.in_force()))
                continue
            k += 1
            if k % 2:
                self.solve(x, wanted)
            else:
                x.failed("no solve")
            x = self.session(WITH_LLM, propose=propose, horizon=320)
        self.assertEqual(propose.asked, [0, 1, 2])
        self.assertEqual(x.unit.ledgers.rounds, 3)
        self.assertGreater(len({y.head for y in x.unit.ledgers.ledgers}), 1)
        self.assertGreater(len(x.failures), 1)
        asked = [r for r in x.journal.read() if r["kind"] == "asked"]
        self.assertEqual([r["rounds_left"] for r in asked], [2, 1, 0])

    def test_every_stage_can_fail(self) -> None:
        """A failure is a record with its stage, whatever was raised, and the deployment before
        it stays in force."""
        def failing(stage: str) -> Any:
            error = RuntimeError(stage)
            if stage == N.FIT:
                return mock.patch.object(N, "fitted_values", side_effect=error)
            if stage == N.COMPILE:
                return mock.patch.object(N, "deployment_tables", side_effect=error)
            if stage == N.CHECK:
                return mock.patch.object(N, "check_deployment", side_effect=error)
            return mock.patch.object(DP.DeploymentStore, stage, side_effect=error)
        for stage in (N.FIT, N.COMPILE, N.STAGE, N.CHECK, N.PUBLISH):
            x = self.drive(self.session(name=stage), World(), until=9)
            before = x.in_force()
            wanted = x.next()
            assert isinstance(wanted, N.EpisodeWanted)
            x.receive(World().report(wanted, before))
            with failing(stage):
                asked = x.next()
                if isinstance(asked, N.PolicyWanted):
                    self.assertFalse(self.solve(x, asked))
            self.assertEqual([f["stage"] for f in x.failures], [stage])
            self.assertIn(f"{stage}: RuntimeError: {stage}", x.failures[0]["reason"])
            self.assertEqual(x.in_force(), before)
            self.drive(x, World())
            self.assertEqual([b["end"] for b in x.looks][:1], [20])
            again = self.session(name=stage)
            self.assertEqual((again.unit, again.failures), (x.unit, x.failures))

    def test_a_first_deployment_that_fails_ends_the_unit(self) -> None:
        x = self.session()
        self.assertIsInstance(x.next(), N.PolicyWanted)
        x.failed("no solve")
        self.assertIsNone(x.next())
        self.assertEqual([(f["look"], f["stage"]) for f in x.failures], [(None, "solve")])
        self.assertIsNone(self.session().next())

    def test_a_final_run_takes_no_policy_of_the_tests(self) -> None:
        x = self.session(final=True)
        wanted = x.next()
        assert isinstance(wanted, N.PolicyWanted)
        self.assertFalse(self.solve(x, wanted))
        self.assertEqual(x.failures[0]["stage"], N.CHECK)
        self.assertIn(DP.POLICY_KIND, x.failures[0]["reason"])


# ── an interruption (integration test 3) ────────────────────────────────────────────────────
class TestInterruption(Case):

    def files(self, name: str) -> Dict[str, bytes]:
        root = self.root / name
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_at_every_step_of_a_transaction(self) -> None:
        """The second look of a unit with a forced repair, stopped right after each of the six
        steps. Before the pointer moves the earlier deployment is in force and consistent, and
        the staged one is not read; then a new session decides the look again and ends with the
        same bytes as a run that was not interrupted."""
        self.drive(self.session(horizon=30), World())
        whole = self.files("unit")
        sequence = 3
        for step in range(1, 7):
            steps: List[int] = []

            def on_step(k: int) -> None:
                steps.append(k)
                if steps.count(1) == sequence and k == step:
                    raise Crash
            name = f"step{step}"
            x = self.session(name=name, horizon=30, on_step=on_step)
            with self.assertRaises(Crash):
                self.drive(x, World())
            found = self.session(name=name, horizon=30)
            store = found.deployments
            committed = store.history()
            self.assertEqual(len(committed), sequence if step == 6 else sequence - 1)
            recovery = store.recover()
            self.assertEqual(recovery.current, committed[-1])
            self.assertEqual(bool(recovery.unnamed_receipts), step == 5)
            DP.check_deployment(store, committed[-1].receipt_digest, evidence=found._episodes[:
                                committed[-1].events()[-1]["end"]], true_document=None,
                                replay=found._replay, final=False)
            self.assertEqual(len(found.evidence), 20)
            self.drive(found, World())
            self.assertEqual(self.files(name), whole, step)

    def test_between_the_durable_writes(self) -> None:
        """Stopped before any append to the evidence, the marks or the journal: a round, an
        event look and a class-B fault are among them. The unit that continues ends as the one
        that was not interrupted. The one difference is a stop between a request and what came of
        it: the round is spent, and what it had registered is not in the journal."""
        def run(name: str, stop: Optional[int], arm: N.Arm, start: Json, world: World,
                fault: int) -> Tuple[List[Any], Dict[str, bytes]]:
            kinds: List[Any] = []
            real, propose = S.Journal.append, Proposer()

            def append(journal: S.Journal, record: Any) -> None:
                kinds.append(record["kind"] if journal.path.name == "unit.jsonl" else "")
                if len(kinds) == stop:
                    raise Crash
                real(journal, record)
            for attempt in range(2):
                x = self.session(arm, start, name=name, horizon=fault + 3,
                                 propose=propose if arm.shares.proposals else None)
                try:
                    with mock.patch.object(S.Journal, "append", append):
                        while (wanted := x.next()) is not None:
                            if isinstance(wanted, N.PolicyWanted):
                                self.solve(x, wanted)
                            elif wanted.position == fault:
                                x.receive(world.broken(wanted, x.in_force()))
                            else:
                                x.receive(world.report(wanted, x.in_force()))
                    return kinds, self.files(name)
                except Crash:
                    pass
            raise AssertionError
        spent = 0
        for case, given in enumerate((
                (WITH_LLM, START, World(), 21),
                (ALONE, TestAUnit.unrepairable(), World(TestAUnit.lost_effect()), 31))):
            kinds, whole = run(f"whole{case}", None, *given)
            total = len(kinds)
            expected = {"asked", "registered", "closed"} if case == 0 else {"closed"}
            self.assertLessEqual(expected, set(kinds))
            if case == 1:
                self.assertEqual([b["end"] for b in self.session(
                    given[0], given[1], name=f"whole{case}", horizon=34).looks], [10, 20, 30])
            stops = {*range(1, 4), *range(20, 27), *range(total - 12, total + 1),
                     *(i + d for i, k in enumerate(kinds) if k for d in (0, 1, 2))}
            for stop in sorted(i for i in stops if 1 <= i <= total):
                name = f"stop{case}-{stop}"
                _, found = run(name, stop, *given)
                if kinds[stop - 1] == "registered" and kinds[stop - 2] == "asked":
                    spent += 1
                    self.assertNotEqual(found.pop("unit.jsonl"), whole["unit.jsonl"])
                    self.assertEqual(found, {k: v for k, v in whole.items()
                                             if k != "unit.jsonl"}, stop)
                else:
                    self.assertEqual(found, whole, (case, stop, kinds[stop - 1]))
                shutil.rmtree(self.root / name)
        self.assertGreater(spent, 0)

    def test_a_round_that_was_asked_is_not_asked_again(self) -> None:
        """Stopped after the request and before its registrations are written, and stopped after
        them and before the pointer: the round is spent, the look is decided again without it."""
        for where in ("answer", "registered", "staged"):
            propose = Proposer()

            def on_step(k: int) -> None:
                if where == "staged" and k == 5 and propose.asked:
                    raise Crash
            x = self.session(WITH_LLM, name=where, propose=propose, on_step=on_step)
            real = S.Journal.append

            def append(journal: S.Journal, record: Any) -> None:
                if where == "answer" and record.get("kind") == "registered":
                    raise Crash
                real(journal, record)
            with mock.patch.object(S.Journal, "append", append):
                if where == "registered":
                    self.drive(x, World(), until=9)
                    wanted = x.next()
                    assert isinstance(wanted, N.EpisodeWanted)
                    x.receive(World().report(wanted, x.in_force()))
                    x.next()                                    # and the process stops here
                else:
                    with self.assertRaises(Crash):
                        self.drive(x, World())
            self.assertEqual(propose.asked, [0], where)
            again = self.session(WITH_LLM, name=where, propose=propose)
            self.assertEqual(again.unit.ledgers.rounds, 1)
            entries = sum(len(y.entries) for y in again.unit.ledgers.ledgers)
            self.assertEqual(entries > 0, where != "answer")
            self.drive(again, World(), until=19)
            self.assertEqual(propose.asked, [0], where)
            self.assertEqual([b["end"] for b in again.looks], [10])
            self.assertEqual(again.unit.ledgers.rounds, 1)


# ── the chain and its tampering ─────────────────────────────────────────────────────────────
class TestTheChain(Case):

    def setUp(self) -> None:
        super().setUp()
        self.x = self.drive(self.session(horizon=320), World())
        self.store = self.x.deployments

    def check(self) -> None:
        store = self.session().deployments
        DP.check_deployment(store, str(store.pointed()), evidence=self.x._episodes,
                            true_document=None, replay=self.x._replay, final=False)

    def test_the_bodies_alone_give_the_roots(self) -> None:
        """The root of every receipt computed here from the bytes of the bodies; every body names
        what was in force before its look, and none holds a digest that comes after it."""
        root = hashlib.sha256(b"").digest()
        before: Tuple[Optional[str], Optional[str]] = (None, None)
        history = self.store.history()
        for i, t in enumerate(history):
            for body in t.bodies:
                data = json.loads(body)
                self.assertEqual((data["previous_deployment"], data["previous_root"]), before)
                root = hashlib.sha256(root + hashlib.sha256(body).digest()).digest()
                for later in history[i:]:
                    self.assertNotIn(later.deployment_digest.encode(), body)
                    self.assertNotIn(later.receipt_digest.encode(), body)
            self.assertEqual(t.receipt.root, root.hex())
            before = (t.deployment_digest, t.receipt.root)
        self.assertEqual(len(history), 1 + len(self.x.looks))

    def test_a_changed_file_is_refused(self) -> None:
        """An event body, a receipt, a policy, a status: one byte or one word of each."""
        self.check()
        last = self.store.history()[-1]
        folder = self.root / "unit"
        event = next(e for t in self.store.history() for e, b in zip(t.receipt.events, t.events())
                     if b["kind"] == H.CHANGE)
        for path, old, new, member in (
                (folder / "deployments/events" / event, b'"category":"F1"', b'"category":"F2"',
                 DP.EVENT_BODY),
                (folder / "deployments/receipts" / last.receipt_digest, b'"sequence":',
                 b'"sequence":1', DP.RECEIPT),
                (folder / "blobs" / last.deployment.policy_sha256, b"0", b"1", DP.POLICY),
                (folder / "deployments/deployments" / last.deployment_digest,
                 b'"status":"consistent"', b'"status":"refuted"', DP.DEPLOYMENT)):
            kept = path.read_bytes()
            self.assertIn(old, kept)
            path.write_bytes(kept.replace(old, new, 1))
            with self.assertRaises(DP.DeploymentRefused) as caught:
                self.check()
            self.assertEqual(caught.exception.member, member)
            path.write_bytes(kept)
        self.check()

    def test_the_log_gives_the_document(self) -> None:
        """A document that the log does not stand for is refused: here the
        replay leaves the withdrawal out."""
        with self.assertRaises(DP.DeploymentRefused) as caught:
            DP.check_deployment(self.store, str(self.store.pointed()), evidence=self.x._episodes,
                                true_document=None, final=False, replay=lambda bodies:
                                self.x._replay([b for b in bodies if b["kind"] != H.WITHDRAW
                                                and b.get("refers") != 3]))
        self.assertEqual(caught.exception.member, DP.REPLAY)

    def test_the_first_adoption_is_read_from_the_log(self) -> None:
        first = self.x.unit.first
        assert first is not None
        self.assertEqual(first.outside, (
            "the transaction holds 2 changes", "the change was forced and not tested",
            "the confirmation segment was restarted"))
        self.assertEqual(self.session().unit, self.x.unit)

    def test_a_restoration_names_the_deployment_it_restores(self) -> None:
        """The withdrawal of the repair is rolled back by a record that only the repair allows:
        the document is the one before the withdrawal, and the record says which deployment."""
        history = self.store.history()
        opened = next(i for i, t in enumerate(history)
                      if any(b["kind"] == H.WITHDRAW for b in t.events()))
        x = self.session(name="again", horizon=320)
        end = history[opened].events()[-1]["end"]
        self.drive(x, World(), until=end)
        self.assertEqual([e.kind for e in x.unit.log][-1:], [H.WITHDRAW])
        before = x.deployments.history()[-2]
        wanted, here = x.next(), x.in_force()
        assert isinstance(wanted, N.EpisodeWanted)
        report = World().report(wanted, here)
        firm: frozenset = frozenset()                           # a firm item that stays dark
        dark = S.PrivilegedStep("Press(i)", firm, firm, True)
        x.receive(dataclasses.replace(
            report, versions=(str(here.version),), states=S.PrivilegedEpisode(
                wanted.position, firm, (dark,)), view=dataclasses.replace(
                report.view, steps=(dataclasses.replace(
                    report.view.steps[0], call="Press(i)", visible=()),), end="goal_reached")))
        self.drive(x, World(), until=next(n for n in N.GRID if n > end))
        restored = x.deployments.history()[-1]
        self.assertEqual(x.looks[-1]["restored"], [x.unit.closures[-1].event])
        self.assertEqual(restored.deployment.restores, before.deployment_digest)
        self.assertEqual(restored.deployment.document, before.deployment.document)
        t = SimpleNamespace(projection=SimpleNamespace(sha256="0" * 64), log=x.unit.log)
        with self.assertRaisesRegex(N.SessionError, "not the one it replaced"):
            x._restores(t, x.looks[-1]["restored"])             # type: ignore[arg-type]
        later = dataclasses.replace(x.unit.log[-1], kind=H.CHANGE, number=len(x.unit.log))
        t.log += (later,)                                       # another change came after it
        self.assertEqual(x._restores(t, x.looks[-1]["restored"]),       # type: ignore[arg-type]
                         before.deployment_digest)


# ── what is written down ────────────────────────────────────────────────────────────────────
class TestWrittenDown(Case):

    def test_the_ledgers_are_read_back(self) -> None:
        x = self.drive(self.session(WITH_LLM, propose=Proposer()), World())
        ledgers = x.unit.ledgers
        self.assertGreater(len(ledgers.ledgers), 1)
        again = N.ledgers_from_json(json.loads(json.dumps(N.ledgers_to_json(ledgers))))
        self.assertEqual(again, ledgers)
        self.assertEqual(N.ledgers_from_json(N.ledgers_to_json(ledgers.close())), ledgers.close())

    def test_a_recovered_session_is_the_session(self) -> None:
        for name, arm, propose in (("a", ALONE, None), ("b", WITH_LLM, Proposer()),
                                   ("c", VALUES_ONLY, None)):
            x = self.drive(self.session(arm, name=name, propose=propose), World(), until=50)
            y = self.session(arm, name=name, propose=propose)
            self.assertEqual((y.unit, y.looks, y.failures, y._episodes),
                             (x.unit, x.looks, x.failures, x._episodes))
            self.assertEqual((y.in_force().digest, y.next()), (x.in_force().digest, x.next()))

    def test_the_record_of_a_look(self) -> None:
        x = self.drive(self.session(WITH_LLM, propose=Proposer()), World(), until=20)
        first = x.looks[0]
        self.assertEqual(first["mark"], x.evidence.marks()[0].to_json())
        self.assertEqual((first["triggered"], first["asked"], first["rounds_left"]),
                         (True, True, 2))
        self.assertEqual(first["contradicted"], 0)              # after the forced repair
        control = self.drive(self.session(N.Arm("S1h", A.S1H, H.look, True), name="control"),
                             World(), until=20)
        self.assertEqual((control.looks[0]["triggered"], control.looks[0]["asked"]),
                         (True, False))                         # the trigger is counted there too
        spent = self.drive(self.session(WITH_LLM, propose=Proposer(), name="spent"),
                           World(seed=1))
        self.assertEqual([(b["triggered"], b["asked"], b["rounds_left"]) for b in spent.looks],
                         [(True, True, 2), (True, True, 1), (True, True, 0), (True, False, 0)])

    def test_the_planning_digests_of_a_class(self) -> None:
        x = self.drive(self.session(horizon=80), World())
        adopted = next(e for e in x.unit.log if e.category == "T")
        members = json.loads(adopted.details)["equivalent"]
        self.assertGreater(len(members), 1)
        self.assertTrue(all(len(m["planning"]) == 64 for m in members))
        plain = self.drive(self.session(horizon=80, name="plain", plan_classes=False), World())
        adopted = next(e for e in plain.unit.log if e.category == "T")
        self.assertEqual({m["planning"] for m in json.loads(adopted.details)["equivalent"]},
                         {None})


# ── the twin ────────────────────────────────────────────────────────────────────────────────
class TestTwin(Case):

    @staticmethod
    def twin(document: Json, **more: Any) -> W.DerivedTwin:
        given = {"literals": lambda s: s, "action_name": lambda c: c,
                 "ground": lambda state, call: None, **more}
        return W.DerivedTwin(document, ModelVersion(3, "t15"), **given)

    def test_it_is_derived_from_the_document(self) -> None:
        """On both door models, every observable state of 30 development episodes and every call:
        `derived_applicable` and nothing else."""
        from tests import t13_data as D
        for name in ("wedge", "jam"):
            document = C.base_document(name)
            domain, problem = accept(document, P.LOAD_STAMP)
            graph, g = build_graph(domain, problem), Grounding(domain, problem)
            twin, seen = self.twin(document), set()
            for e in D.direct_stream("development", name, D.StartGate(document), 0, 30):
                seen |= {t.pre for t in e.transitions}
            verdicts = set()
            for state in seen:
                for a in g.actions:
                    verdict = twin.evaluate(state, a.name)
                    expected = derived_applicable(graph, g, state, a)
                    self.assertIsInstance(verdict, ValidatedCall if expected
                                          else SymbolicallyInapplicable)
                    self.assertEqual(expected, a.name in twin.offers(state))
                    verdicts.add(expected)
            self.assertEqual(verdicts, {True, False})
            self.assertIsInstance(twin.evaluate(frozenset(), "Fly(A)"), MalformedCall)

    def test_another_document_is_another_twin(self) -> None:
        """A precondition taken from the document changes what the twin offers: nothing of the
        domain is written in it by hand."""
        document = json.loads(json.dumps(C.base_document("wedge")))
        before = self.twin(document)
        enter = next(s for s in document["domain"]["skills"] if s["name"] == "Enter")
        enter["preconditions"] = []
        after = self.twin(document)
        closed: frozenset = frozenset()
        self.assertFalse([c for c in before.offers(closed) if c.startswith("Enter")])
        self.assertTrue([c for c in after.offers(closed) if c.startswith("Enter")])

    def test_what_it_does_not_have(self) -> None:
        twin = self.twin(START)
        self.assertIsInstance(twin, DomainServices)
        found = twin.predict(frozenset(), None, "Press(i)")
        self.assertEqual((found.symbolic_key, found.world_key), (None, None))
        self.assertIsInstance(twin.plan(frozenset(), None), PlannerFailure)
        with self.assertRaises(ValueError):
            twin.monitor(frozenset(), None)  # type: ignore[arg-type]
        provider: Any = W.NoRecovery()
        self.assertIsInstance(provider, RecoveryProvider)
        with self.assertRaises(W.NotTheTwins):
            provider(None)
        self.assertEqual(self.twin(START, ground=lambda s, c: "unknown").ground(None, "x"),
                         "unknown")
        self.assertEqual(twin.model_version, ModelVersion(3, "t15"))

    def test_the_modules_import_what_they_may(self) -> None:
        def roots(module: Any) -> Iterator[Tuple[str, Set[str]]]:
            for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    yield from ((a.name, set()) for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0)
                    yield node.module or "", {a.name for a in node.names}
        for module in (N, W):
            found = dict(roots(module))
            self.assertLessEqual({n.split(".")[0] for n in found},
                                 set(sys.stdlib_module_names) | {"shared", "pomdp"})
            self.assertFalse({"random", "time", "datetime", "importlib"} & set(found))
        self.assertNotIn("shared.contracts", dict(roots(N)))


if __name__ == "__main__":
    unittest.main()
