"""Phase T8: the tables guard, `composition_for` and the blind script baseline (ADR
`docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decisions 8 and 9). Default suite, offline:
no Julia, no LM, no network; every planner here is a committed policy, QMDP solved in Python,
or the script.

    guard        1-3   a belief state stamped by other tables is refused by `plan` (through the
                       loop: a typed PLANNER_COMPUTATION_FAILURE fault, nothing executed) and by
                       `monitor_observation` (a ValueError, the loop's monitor fault)
    composition  4-6   `composition_for` reproduces `composition(...)`, refuses a policy of other
                       tables and runs models built in memory
    blind script 7-10  the script's traces, its blindness, its argument and its outcome counts
"""
from __future__ import annotations

import dataclasses
import functools
import unittest
from collections import Counter
from typing import Dict, List, Tuple

from app.assembly import assemble_loop
from domains.cooperative_grid_wedge_po import (
    DOMAIN,
    UNTRAINED_VERSION,
    BlindScript,
    PublicHistory,
    belief_track,
    binding,
    blind_script,
    composition,
    composition_for,
    pomdp_services,
    recover,
    solved_policy,
    true_model,
    true_tables,
    twin_services,
    untrained_policy,
    untrained_tables,
)
from domains.cooperative_grid_wedge_po.environment import make_environment
from domains.cooperative_grid_wedge_po.model import MODEL
from domains.cooperative_grid_wedge_po.observation import ENCODER
from domains.cooperative_grid_wedge_po.types import HALL, Call, Observation, Op, State
from pomdp import (
    BeliefTrack,
    Grounding,
    PolicyMismatch,
    PomdpServices,
    QmdpPolicy,
    TableBinding,
    Tables,
    compile_tables,
    fit_parameters,
    fitted_domain,
    reward_rule,
    tabular_tables,
)
from pomdp.ground import state_text
from pomdp.track import tables_identity
from runtime.loop import EpisodeOutcome
from runtime.policies import BeliefAwarePolicy
from shared.discrepancy import DiscrepancyKind, ExecutionDiscrepancy
from shared.execution import ExecutionOutcome
from shared.faults import FaultKind
from shared.planner_result import PlanFound, PlannerFailure
from shared.skills import ValidatedCall
from shared.versioning import ModelVersion
from tests import t8_data
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN as WEDGE_IR
from tests.fixture_ir_coopgrid_wedge_po import PROBLEM as WEDGE_PROBLEM
from tests.t7_evaluation import literal_state

PULL = "CooperateOpen(A,door,B)"
SHAKE = "ClearJam(A,handle_left,door)"
ENTERS = ("Enter(A,door)", "Enter(B,door)")
SCRIPT_SEEDS = range(50)


# ── helpers ───────────────────────────────────────────────────────────────────────────────
@dataclasses.dataclass(frozen=True)
class Run:
    outcome: EpisodeOutcome
    reason: str
    executed: Tuple[str, ...]           # the executed calls' action names
    opened: Tuple[bool, ...]            # PRIVILEGED (test-only): the door is open after each
    observations: Tuple[str, ...]       # the belief log's observation names
    selected: Tuple[str, ...]           # every selected call, executed or not
    faults: Tuple[Tuple[FaultKind, str], ...]
    discrepancies: int
    discounted_return: float


def run(comp, seed: int) -> Run:
    """One episode of the composition `comp` through the real loop, measured the way
    `tests/t7_evaluation.py` measures it (the true model's R on the privileged pre-states)."""
    loop = assemble_loop(DOMAIN, policy=BeliefAwarePolicy(),
                         environment=make_environment(seed=seed), **comp)
    result = loop.run()
    tables = true_tables()
    states = {name: i for i, name in enumerate(tables.states)}
    actions = {name: i for i, name in enumerate(tables.actions)}
    discount = float(tables.discount)
    total, weight = 0.0, 1.0
    executed: List[str] = []
    opened: List[bool] = []
    for entry in result.history.entries:
        if entry.execution is None or entry.selected_call is None:
            continue
        name = ENCODER.action_name(entry.selected_call)
        total += weight * float(tables.R[states[state_text(literal_state(entry.pre_state))]]
                                [actions[name]])
        weight *= discount
        executed.append(name)
        opened.append(entry.execution.post_state.door.is_open)
    return Run(
        outcome=result.outcome, reason=result.reason, executed=tuple(executed),
        opened=tuple(opened),
        observations=tuple(step.observation for step in comp["symbolic_track"].log),
        selected=tuple(ENCODER.action_name(e.selected_call) for e in result.history.entries
                       if e.selected_call is not None),
        faults=tuple((f.kind, f.message) for e in result.history.entries for f in e.faults),
        discrepancies=len(result.discrepancies), discounted_return=total)


@functools.lru_cache(maxsize=None)
def script_runs(k: int, seeds: range = SCRIPT_SEEDS) -> Tuple[Tuple[Run, Tuple[Tuple[str, str], ...]], ...]:
    """The blind script's runs, each with its public history (the belief log's name pairs)."""
    out = []
    for seed in seeds:
        comp = blind_script(k)
        episode = run(comp, seed)
        log = tuple((step.action, step.observation) for step in comp["symbolic_track"].log)
        out.append((episode, log))
    return tuple(out)


def synced(track, seed: int = 0):
    state = make_environment(seed=seed).reset()
    track.sync(state)
    return state


# ── 1. the guard through the real loop ────────────────────────────────────────────────────
class TestTheHalfComposedConditionFaults(unittest.TestCase):
    """T7's half-composed condition (ADR T7, decision 6) now ends on the typed-fault path."""

    def _assert_faults_at_the_first_decision(self, comp, track_tables: Tables,
                                             services_tables: Tables):
        loop = assemble_loop(DOMAIN, policy=BeliefAwarePolicy(),
                             environment=make_environment(seed=0), **comp)
        result = loop.run()
        self.assertIs(result.outcome, EpisodeOutcome.FAULTED, result.reason)
        entries = result.history.entries
        self.assertEqual(len(entries), 1)
        self.assertIsNone(entries[0].execution)
        self.assertIsNone(entries[0].selected_call)
        self.assertIsInstance(entries[0].symbolic_result, PlannerFailure)
        self.assertEqual([f.kind for f in entries[0].faults],
                         [FaultKind.PLANNER_COMPUTATION_FAILURE])
        self.assertEqual(loop.executive_steps_charged, 0)
        self.assertEqual(result.discrepancies, ())
        message = entries[0].faults[0].message
        self.assertIn("mis-composition", message)
        theirs = track_tables.model["domain_digest"]
        mine = services_tables.model["domain_digest"]
        self.assertNotEqual(theirs, mine)
        self.assertIn(theirs, message)
        self.assertIn(mine, message)
        # the track's tables are named as the belief's, the services' as their own
        self.assertLess(message.index(theirs), message.index("these services are bound"))
        self.assertGreater(message.index(mine), message.index("these services are bound"))
        self.assertIn(message, result.reason)

    def test_untrained_services_with_the_true_track(self):
        services = PomdpServices(twin_services(), binding(untrained_tables()), untrained_policy(),
                                 model_version=UNTRAINED_VERSION)
        self._assert_faults_at_the_first_decision(
            {"domain": services, "symbolic_track": belief_track()},
            track_tables=true_tables(), services_tables=untrained_tables())

    def test_true_services_with_the_untrained_track(self):
        track = BeliefTrack(binding(untrained_tables()), MODEL.project)
        self._assert_faults_at_the_first_decision(
            {"domain": pomdp_services(), "symbolic_track": track},
            track_tables=untrained_tables(), services_tables=true_tables())


# ── 2. the guard at unit level ────────────────────────────────────────────────────────────
class TestTheServicesRefuseAForeignBelief(unittest.TestCase):
    def setUp(self):
        self.services = pomdp_services()
        self.own = belief_track()
        self.state = synced(self.own)
        self.foreign = BeliefTrack(binding(untrained_tables()), MODEL.project)
        synced(self.foreign)
        self.call = Call(Op.GOTO, "B", "handle_right")
        self.observation = Observation(places=(("A", HALL), ("B", "handle_right")),
                                       door_open=False, reading="none")

    def _monitor(self, belief_state):
        return self.services.monitor_observation(belief_state, self.call,
                                                 ExecutionOutcome.SUCCESS, self.observation)

    def test_plan_accepts_its_own_tables(self):
        self.assertIsInstance(self.services.plan(self.own.state, self.state), PlanFound)

    def test_plan_refuses_other_tables(self):
        result = self.services.plan(self.foreign.state, self.state)
        self.assertIsInstance(result, PlannerFailure)
        self.assertIn("mis-composition", result.error)
        self.assertIn(untrained_tables().model["domain_digest"], result.error)

    def test_plan_refuses_an_unstamped_state(self):
        unstamped = dataclasses.replace(self.own.state, tables_id=None)
        result = self.services.plan(unstamped, self.state)
        self.assertIsInstance(result, PlannerFailure)
        self.assertIn("no tables stamp", result.error)

    def test_the_guard_precedes_the_refuted_answer(self):
        refuted = dataclasses.replace(self.foreign.state, refuted="observation 'x' ...")
        self.assertIsInstance(self.services.plan(refuted, self.state), PlannerFailure)

    def test_monitor_observation_accepts_its_own_tables(self):
        self.assertEqual(self._monitor(self.own.state), ())

    def test_monitor_observation_refuses_other_tables(self):
        with self.assertRaisesRegex(ValueError, "mis-composition"):
            self._monitor(self.foreign.state)

    def test_monitor_observation_refuses_an_unstamped_state(self):
        with self.assertRaisesRegex(ValueError, "no tables stamp"):
            self._monitor(dataclasses.replace(self.own.state, tables_id=None))

    def test_a_belief_state_built_by_hand_is_unstamped(self):
        state = self.own.state
        by_hand = type(state)(state.observable, state.belief, state.refuted)
        self.assertIsNone(by_hand.tables_id)
        self.assertIsInstance(self.services.plan(by_hand, self.state), PlannerFailure)


# ── 3. the stamp ──────────────────────────────────────────────────────────────────────────
class TestTheTrackStampsItsTables(unittest.TestCase):
    def test_the_stamp_is_the_tables_model_block(self):
        track = belief_track()
        synced(track)
        self.assertEqual(dict(track.state.tables_id), dict(true_tables().model))
        self.assertEqual(track.state.tables_id, tables_identity(true_tables()))
        hash(track.state.tables_id)

    def test_two_tracks_over_different_tables_differ(self):
        true_track, untrained_track = belief_track(), BeliefTrack(binding(untrained_tables()),
                                                                  MODEL.project)
        synced(true_track)
        synced(untrained_track)
        self.assertNotEqual(true_track.state.tables_id, untrained_track.state.tables_id)
        self.assertEqual(dict(untrained_track.state.tables_id), dict(untrained_tables().model))

    def test_the_stamp_survives_evidence(self):
        track = belief_track()
        synced(track)
        before = track.state.tables_id
        track.record_observation(Call(Op.GOTO, "B", "handle_right"), ExecutionOutcome.SUCCESS,
                                 Observation(places=(("A", HALL), ("B", "handle_right")),
                                             door_open=False, reading="none"))
        self.assertEqual(len(track.log), 1)
        self.assertEqual(track.state.tables_id, before)


# ── 4. composition_for reproduces composition(...) ────────────────────────────────────────
class TestCompositionForReproducesComposition(unittest.TestCase):
    SEEDS = range(20)

    def _same(self, make_reference, make_candidate):
        for seed in self.SEEDS:
            with self.subTest(seed=seed):
                reference, candidate = run(make_reference(), seed), run(make_candidate(), seed)
                self.assertEqual(candidate.executed, reference.executed)
                self.assertEqual(candidate.observations, reference.observations)
                self.assertIs(candidate.outcome, reference.outcome)
                self.assertEqual(candidate.faults, ())
                self.assertEqual(candidate.discrepancies, reference.discrepancies)

    def test_the_true_model(self):
        self._same(lambda: composition("pomdp"),
                   lambda: composition_for(true_tables(), solved_policy(),
                                           true_model().model_version))

    def test_the_untrained_model(self):
        self._same(lambda: composition("untrained"),
                   lambda: composition_for(untrained_tables(), untrained_policy(),
                                           UNTRAINED_VERSION))

    def test_one_binding_for_services_and_track(self):
        comp = composition_for(true_tables(), solved_policy(), true_model().model_version)
        self.assertIs(comp["domain"].binding, comp["symbolic_track"].binding)
        self.assertEqual(comp["domain"].model_version, true_model().model_version)


# ── 5. a policy of other tables ───────────────────────────────────────────────────────────
class TestCompositionForRefusesAForeignPolicy(unittest.TestCase):
    def test_the_true_policy_on_the_untrained_tables(self):
        with self.assertRaises(PolicyMismatch):
            composition_for(untrained_tables(), solved_policy(), UNTRAINED_VERSION)

    def test_the_untrained_policy_on_the_true_tables(self):
        with self.assertRaises(PolicyMismatch):
            composition_for(true_tables(), untrained_policy(), true_model().model_version)


# ── 6. models built in memory ─────────────────────────────────────────────────────────────
class TestCompositionForModelsBuiltInMemory(unittest.TestCase):
    """Measured on seeds 0-9 (2026-12-15): the fitted model (stream 0, 100 episodes) planned by
    QMDP and the tabular model of the same data planned by QMDP each give 9 goal_reached and
    1 budget_exhausted (seed 8), 0 faults, 0 discrepancies, mean discounted return 1.1041 (the
    two executed the same calls on these seeds)."""
    SEEDS = range(10)

    @classmethod
    def setUpClass(cls):
        cls.episodes = t8_data.stream(0, 100)
        cls.version = ModelVersion(1, "coopgrid-wedge-po-fit-u-d00-n100")

    EXPECTED = {seed: "budget_exhausted" if seed == 8 else "goal_reached" for seed in SEEDS}

    def _measure(self, tables: Tables, version: ModelVersion) -> Dict[int, str]:
        planner = QmdpPolicy.solve(tables)
        outcomes: Dict[int, str] = {}
        for seed in self.SEEDS:
            comp = composition_for(tables, planner, version)
            self.assertIs(comp["domain"].binding, comp["symbolic_track"].binding)
            episode = run(comp, seed)
            self.assertEqual(episode.faults, (), seed)
            self.assertEqual(episode.discrepancies, 0, seed)
            outcomes[seed] = episode.outcome.value
        return outcomes

    def test_a_fitted_model(self):
        fit = fit_parameters(WEDGE_IR, WEDGE_PROBLEM, list(self.episodes), version=self.version)
        values = {p.name: p.value for p in fit.parameters}
        self.assertEqual(fit.domain, fitted_domain(WEDGE_IR, values, self.version))
        tables = compile_tables(fit.domain, WEDGE_PROBLEM)
        self.assertNotEqual(tables.model, true_tables().model)
        self.assertEqual(self._measure(tables, self.version), self.EXPECTED)

    def test_the_tabular_model_of_the_same_data(self):
        structure = compile_tables(WEDGE_IR, WEDGE_PROBLEM)
        tables = tabular_tables(structure, reward_rule(Grounding(WEDGE_IR, WEDGE_PROBLEM)),
                                list(self.episodes), label="d00-n100")
        version = ModelVersion(1, "t8-tabular-d00-n100")
        self.assertEqual(self._measure(tables, version), self.EXPECTED)


# ── 7. the blind script's traces ──────────────────────────────────────────────────────────
class TestTheBlindScriptTraces(unittest.TestCase):
    def _check(self, k: int, episode: Run):
        calls, opened = episode.executed, episode.opened
        self.assertNotIn("Inspect(A,door)", episode.selected)
        self.assertNotIn("Inspect(B,door)", episode.selected)
        self.assertTrue(all(not c.startswith("Inspect") for c in calls))
        self.assertEqual(episode.faults, ())
        self.assertEqual(episode.discrepancies, 0)
        pulls = [i for i, c in enumerate(calls) if c == PULL]
        for i in pulls:
            if opened[i]:
                # the door is open: both agents enter, and nothing else happens
                self.assertEqual(calls[i + 1:], ENTERS[:len(calls) - i - 1])
            else:
                # a failed pull: exactly k shakes, then a pull (the budget may cut it short)
                expected = (SHAKE,) * k + (PULL,)
                self.assertEqual(calls[i + 1:i + 2 + k], expected[:len(calls) - i - 1])
        # before the first pull, only the walks to the handles
        first = pulls[0] if pulls else len(calls)
        self.assertTrue(set(calls[:first]) <= {"Goto(A,handle_left)", "Goto(B,handle_right)"})
        if episode.outcome is EpisodeOutcome.GOAL_REACHED:
            self.assertEqual(calls[-2:], ENTERS)
            self.assertTrue(opened[-1])
        else:
            self.assertIs(episode.outcome, EpisodeOutcome.BUDGET_EXHAUSTED, episode.reason)

    def test_k_1_2_3_on_seeds_0_to_49(self):
        for k in (1, 2, 3):
            failed_pulls = 0
            for seed, (episode, _) in zip(SCRIPT_SEEDS, script_runs(k)):
                with self.subTest(k=k, seed=seed):
                    self._check(k, episode)
                failed_pulls += sum(1 for c, o in zip(episode.executed, episode.opened)
                                    if c == PULL and not o)
            self.assertGreater(failed_pulls, 0, k)        # the rule was exercised

    def test_the_shake_is_the_one_recover_advises(self):
        pull = ENCODER.call_of(PULL)
        advice = recover(ExecutionDiscrepancy(kind=DiscrepancyKind.EXECUTION_FAILURE_OF_APPLICABLE_SKILL,
                                               call=pull,
                                              message="the pull failed",
                                              model_version=true_model().model_version))
        self.assertEqual(tuple(ENCODER.action_name(c) for c in advice), (SHAKE,))


# ── 8. blindness ──────────────────────────────────────────────────────────────────────────
class TestTheBlindScriptIsBlind(unittest.TestCase):
    def test_the_same_public_history_leads_to_the_same_call(self):
        for k in (1, 2, 3):
            choice: Dict[Tuple[Tuple[str, str], ...], str] = {}
            steps = 0
            for episode, log in script_runs(k):
                self.assertEqual(tuple(a for a, _ in log), episode.executed)
                for i, (action, _) in enumerate(log):
                    history = log[:i]
                    with self.subTest(k=k, history=history):
                        self.assertEqual(choice.setdefault(history, action), action)
                    steps += 1
            self.assertGreater(steps, len(SCRIPT_SEEDS))
            self.assertGreater(len(choice), 1)

    def test_the_belief_is_not_read(self):
        """On a jammed door, at each decision of a walk to the handles, a failed pull and two
        shakes, every belief (one point mass per table state, the uniform one, an empty one)
        gives the script's call."""
        seed = next(s for s in range(100) if make_environment(seed=s).reset().door.jammed)
        env = make_environment(seed=seed)
        comp = blind_script(2)
        track, services = comp["symbolic_track"], comp["domain"]
        track.sync(env.reset())
        script = services.planner
        n = len(script.states)
        beliefs = [[1.0 if i == j else 0.0 for i in range(n)] for j in range(n)]
        beliefs += [[1.0 / n] * n, []]
        chosen: List[str] = []
        for _ in range(6):
            observable = track.state.observable
            allowed = [i for i, call in enumerate(services.binding.calls)
                       if isinstance(MODEL.applicable(observable, call), ValidatedCall)]
            answers = {script.best_action(belief, allowed) for belief in beliefs}
            self.assertEqual(len(answers), 1, chosen)
            name = script.actions[answers.pop()]
            chosen.append(name)
            result = env.execute_skill(ENCODER.call_of(name))
            track.record_observation(result.call, result.outcome, env.observe())
            track.sync(env.export_full_state())
        self.assertEqual(chosen[:5], ["Goto(A,handle_left)", "Goto(B,handle_right)", PULL,
                                      SHAKE, SHAKE])
        self.assertEqual(chosen[5], PULL)

    def test_the_planner_holds_no_world_and_no_numbers(self):
        comp = blind_script(1)
        script = comp["domain"].planner
        self.assertIsInstance(script, BlindScript)
        forbidden = (Tables, TableBinding, BeliefTrack, State, float)
        env_type = type(make_environment(seed=0))

        def leaves(value):
            if isinstance(value, (tuple, list, set, frozenset)):
                for item in value:
                    yield from leaves(item)
            elif isinstance(value, dict):
                for key, item in value.items():
                    yield from leaves(key)
                    yield from leaves(item)
            else:
                yield value

        for name, value in vars(script).items():
            if name == "history":
                continue
            for leaf in leaves(value):
                with self.subTest(attribute=name, leaf=leaf):
                    self.assertIsInstance(leaf, (str, int))
                    self.assertNotIsInstance(leaf, forbidden + (env_type,))
        # the history gives out names only, and it is the track's own log
        self.assertIsInstance(script.history, PublicHistory)
        self.assertEqual(list(vars(script.history)), ["_log"])
        self.assertIs(vars(script.history)["_log"], comp["symbolic_track"].log)
        episode, log = script_runs(1)[0]
        self.assertTrue(all(isinstance(a, str) and isinstance(o, str) for a, o in log))


# ── 9. the argument ───────────────────────────────────────────────────────────────────────
class TestTheBlindScriptArgument(unittest.TestCase):
    def test_k_below_one_is_refused(self):
        for k in (0, -1):
            with self.subTest(k=k), self.assertRaises(ValueError):
                blind_script(k)

    def test_a_non_integer_k_is_refused(self):
        for k in (True, 1.0):
            with self.subTest(k=k), self.assertRaises(ValueError):
                blind_script(k)          # type: ignore[arg-type]


# ── 10. the outcome counts (a small deterministic piece of the seeds 0-199 measurement) ──
class TestTheBlindScriptOutcomes(unittest.TestCase):
    """Measured on seeds 0-19 (2026-12-15); the counts are deterministic for the seeds."""
    EXPECTED = {1: Counter({"goal_reached": 19, "budget_exhausted": 1}),
                2: Counter({"goal_reached": 20}),
                3: Counter({"goal_reached": 20})}

    def test_outcome_counts_on_seeds_0_to_19(self):
        for k, expected in self.EXPECTED.items():
            outcomes = Counter(episode.outcome.value for episode, _ in script_runs(k)[:20])
            self.assertEqual(outcomes, expected, k)


if __name__ == "__main__":
    unittest.main()
