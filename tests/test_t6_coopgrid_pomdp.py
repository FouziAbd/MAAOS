"""Phase T6: the POMDP inside the executive loop on CoopGrid-Jam-PO — gate G1
(`docs/thesis/THESIS_IMPLEMENTATION.md`; ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`).

1. The declared runtime (belief track + true-model POMDP policy + observation monitor) under the
   belief-aware policy reaches the goal on seeds 0-39 with no discrepancy and no fault.
2. Through the real loop its mean discounted return over seeds 0-1999 is within 3 standard
   errors of the policy's solved value at b0.
3. A wrong model is caught: under r1 (the uncorrected true model) a scripted walk back from the
   goal room is an observation of probability 0 — one UNEXPECTED_OUTCOME discrepancy, a refuted
   belief, `NoPlan`, and the episode halts.
4. The jam is structurally hidden: the public observation, `env.observe()`, the track's state and
   the plan do not depend on it, and `record_outcome` does not read the result.

Plus the encoder, the likelihood, the planner's edge cases, QMDP (the action values of the fully
observable relaxation, NOT the relaxation's alpha vectors), and the refusal of continue mode.
Offline and deterministic.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import random
import sys
import unittest
from fractions import Fraction

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.assembly import assemble_loop                                     # noqa: E402
from domains.cooperative_grid_po import (                                  # noqa: E402
    ARTIFACTS,
    DOMAIN,
    belief_track,
    binding,
    pomdp_services,
    qmdp_policy,
    solved_policy,
    true_model,
    true_tables,
    twin_services,
)
from domains.cooperative_grid_po.environment import make_environment       # noqa: E402
from domains.cooperative_grid_po.model import MODEL                        # noqa: E402
from domains.cooperative_grid_po.observation import CHANNELS, ENCODER      # noqa: E402
from domains.cooperative_grid_po.types import (                            # noqa: E402
    HALL,
    Call,
    Observation,
    Op,
    public_observation,
)
from pomdp import (                                                        # noqa: E402
    AlphaVectorPolicy,
    BeliefState,
    BeliefTrack,
    PolicyMismatch,
    PomdpServices,
    QmdpPolicy,
    TableBinding,
    compile_tables,
    initial_belief,
    observation_likelihood,
    update,
)
from pomdp.compile import observation_text                                 # noqa: E402
from runtime.loop import EpisodeOutcome                                    # noqa: E402
from runtime.policies import BeliefAwarePolicy                             # noqa: E402
from shared.contracts import (                                             # noqa: E402
    DomainServices,
    ObservationMonitor,
    ObservingTrack,
    SymbolicTrack,
)
from shared.discrepancy import DiscrepancyKind                             # noqa: E402
from shared.faults import FaultKind                                        # noqa: E402
from shared.execution import ExecutionOutcome                              # noqa: E402
from shared.orchestration_config import OrchestrationConfig                # noqa: E402
from shared.planner_result import NoPlan, PlanFound, PlannerFailure        # noqa: E402
from shared.skills import SymbolicallyInapplicable, ValidatedCall          # noqa: E402
from tests import t5_artifacts, t6_evaluation                              # noqa: E402
from tests.fixture_ir_coopgrid_jam_po import DOMAIN as R1                  # noqa: E402
from tests.fixture_ir_coopgrid_jam_po import PROBLEM                       # noqa: E402

GATE_SEEDS = range(40)
VALUE_SEEDS = range(2000)


@functools.lru_cache(maxsize=None)
def _episodes(condition, seeds):
    return tuple(t6_evaluation.run(condition, s) for s in seeds)


def _pomdp_loop(seed, **overrides):
    overrides.setdefault("environment", make_environment(seed=seed))
    return assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **overrides)


def _flip_jam(state):
    return dataclasses.replace(state, door=dataclasses.replace(state.door,
                                                               jammed=not state.door.jammed))


# ── the encoder ───────────────────────────────────────────────────────────────────────────
class TestTheEncoder(unittest.TestCase):
    def test_every_table_action_round_trips_through_a_call(self):
        tables = true_tables()
        b = binding()                                   # raises if any name does not round-trip
        self.assertEqual([ENCODER.action_name(c) for c in b.calls], list(tables.actions))
        self.assertEqual(ENCODER.call_of("ClearJam(A,handle_left,door)"),
                         Call(Op.CLEAR_JAM, "A", "door", place="handle_left"))
        for bad in ("Goto(A)", "Fly(A,goal)", "Goto(A,handle_left"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ENCODER.call_of(bad)

    def test_the_channels_are_the_true_models(self):
        self.assertEqual(CHANNELS, tuple(c.name for c in true_model().observation_channels))

    def test_the_observation_has_no_field_for_the_jam(self):
        self.assertEqual({f.name for f in dataclasses.fields(Observation)},
                         {"places", "door_open", "rattle"})

    def test_it_agrees_with_the_t5_frequency_mapping_on_random_episodes(self):
        """The T5 ground-truth check built observation names from the PRIVILEGED post-state; the
        encoder builds them from the public observation alone. They agree, and every one is in
        the tables."""
        tables = true_tables()
        rnd = random.Random(2026)
        seen = set()
        for episode in range(300):
            env = make_environment(seed=50_000 + episode)
            state = env.reset()
            for _ in range(25):
                if all(state.place_of(a.name) == "goal" for a in state.agents):
                    break
                sym = MODEL.project(state)
                call = rnd.choice([c for c in binding().calls
                                   if isinstance(MODEL.applicable(sym, c), ValidatedCall)])
                result = env.execute_skill(call)
                post = result.post_state
                status = "ok" if result.outcome is ExecutionOutcome.SUCCESS else "fail"
                rattle = post.rattle if call.op is Op.CLEAR_JAM else "none"
                visible = frozenset(lit for lit in t6_evaluation.literal_state(post)
                                    if lit[0] != "jammed")
                t5_name = observation_text(visible, (status, rattle), CHANNELS)
                name = binding().observation_name(call, result.outcome, env.observe())
                self.assertEqual(name, t5_name)
                self.assertIsNotNone(binding().observation_index(name), name)
                seen.add(name)
                state = post
        self.assertGreater(len(seen), 20)
        self.assertLessEqual(len(seen), len(tables.observations))


# ── the likelihood ────────────────────────────────────────────────────────────────────────
class TestTheLikelihood(unittest.TestCase):
    def test_it_is_the_normalizer_of_the_update_and_sums_to_one(self):
        tables = compile_tables(t5_artifacts.true_model_r2(), PROBLEM)     # exact Fractions
        beliefs = [initial_belief(tables)]
        pull = tables.actions.index("CooperateOpen(A,door,B)")
        # walk to the handles, then one failed pull: an exact posterior with P(jam) = 10/11
        for name, obs in (("Goto(B,handle_right)", "at(B,handle_right) | status=ok rattle=none"),
                          ("Goto(A,handle_left)",
                           "at(A,handle_left) at(B,handle_right) | status=ok rattle=none"),
                          ("CooperateOpen(A,door,B)",
                           "at(A,handle_left) at(B,handle_right) | status=fail rattle=none")):
            a, o = tables.actions.index(name), tables.observations.index(obs)
            beliefs.append(update(tables, beliefs[-1], a, o))
        jammed = sum(p for s, p in zip(tables.states, beliefs[-1]) if "jammed" in s)
        self.assertEqual(jammed, Fraction(10, 11))
        for belief in beliefs:
            for a in range(len(tables.actions)):
                total = sum(observation_likelihood(tables, belief, a, o)
                            for o in range(len(tables.observations)))
                self.assertEqual(total, 1)
        o = tables.observations.index("at(A,handle_left) at(B,handle_right) | status=fail rattle=none")
        self.assertEqual(observation_likelihood(tables, beliefs[2], pull, o), Fraction(11, 20))


# ── the planner and the services ──────────────────────────────────────────────────────────
class _OnlyAllows:
    """A twin that validates only the named calls (to reach the planner's edge cases)."""

    def __init__(self, allowed):
        self._twin = twin_services()
        self._allowed = set(allowed)

    def __getattr__(self, name):
        return getattr(self._twin, name)

    def evaluate(self, sym, call, /):
        if str(call) in self._allowed:
            return ValidatedCall(call=call)
        return SymbolicallyInapplicable(reason="test", call=call)


class TestThePlanner(unittest.TestCase):
    def setUp(self):
        self.env = make_environment(seed=0)
        self.state = self.env.reset()
        self.track = belief_track()
        self.track.sync(self.state)

    def test_the_declared_components_satisfy_the_contracts(self):
        self.assertIsInstance(self.track, SymbolicTrack)
        self.assertIsInstance(self.track, ObservingTrack)
        services = pomdp_services()
        self.assertIsInstance(services, DomainServices)
        self.assertIsInstance(services, ObservationMonitor)

    def test_the_plan_is_one_applicable_call_and_deterministic(self):
        services = pomdp_services()
        plan = services.plan(self.track.state, self.state)
        self.assertIsInstance(plan, PlanFound)
        self.assertEqual([str(c) for c in plan.plan], ["Goto(B, handle_right)"])
        self.assertEqual(services.plan(self.track.state, self.state), plan)
        self.assertEqual(plan.model_version, services.model_version)

    def test_a_refuted_belief_is_no_plan(self):
        refuted = dataclasses.replace(self.track.state, refuted="observation 'x' after 'y' ...")
        result = pomdp_services().plan(refuted, self.state)
        self.assertIsInstance(result, NoPlan)
        self.assertIn("refuted", result.reason)

    def test_no_applicable_call_is_no_plan(self):
        services = PomdpServices(_OnlyAllows(()), binding(), solved_policy(),
                                 model_version=true_model().model_version)
        self.assertIsInstance(services.plan(self.track.state, self.state), NoPlan)

    def test_no_alpha_vector_for_an_allowed_call_is_a_planner_failure(self):
        # no alpha vector of the POMDP policy belongs to Goto(A, handle_right)
        services = PomdpServices(_OnlyAllows({"Goto(A, handle_right)"}), binding(),
                                 solved_policy(), model_version=true_model().model_version)
        result = services.plan(self.track.state, self.state)
        self.assertIsInstance(result, PlannerFailure)

    def test_a_planner_over_other_tables_is_refused(self):
        r1 = compile_tables(R1, PROBLEM)
        with self.assertRaises(PolicyMismatch):
            PomdpServices(twin_services(), TableBinding(r1, ENCODER, CHANNELS),
                          solved_policy(), model_version=R1.model_version)

    def test_the_v1_monitor_path_is_a_mis_composition(self):
        result = self.env.execute_skill(Call(Op.GOTO, "B", "handle_right"))
        with self.assertRaises(ValueError):
            pomdp_services().monitor(self.track.state, result)

    def test_an_expected_failure_is_not_a_discrepancy(self):
        services = pomdp_services()
        state = self.track.state
        observation = Observation(places=(("A", "handle_left"), ("B", "handle_right")),
                                  door_open=False, rattle="none")
        # from b0 a pull from the handles is not applicable, so walk the belief there first
        for name, obs in (("Goto(B,handle_right)", (("A", HALL), ("B", "handle_right"))),
                          ("Goto(A,handle_left)", observation.places)):
            call = ENCODER.call_of(name)
            self.track.record_observation(call, ExecutionOutcome.SUCCESS,
                                          Observation(places=obs, door_open=False, rattle="none"))
        state = self.track.state
        pull = Call(Op.COOPERATE_OPEN, "A", "door", partner="B")
        self.assertEqual(services.monitor_observation(state, pull, ExecutionOutcome.FAILURE,
                                                      observation), ())
        # ... unless a threshold says 0.55 is too unlikely
        strict = pomdp_services(low_likelihood=0.6)
        (d,) = strict.monitor_observation(state, pull, ExecutionOutcome.FAILURE, observation)
        self.assertIs(d.kind, DiscrepancyKind.UNEXPECTED_OUTCOME)
        self.assertIn("probability 0.55, below 0.6", d.message)

    def test_record_outcome_does_not_read_the_result(self):
        before = self.track.state
        result = self.env.execute_skill(Call(Op.GOTO, "B", "handle_right"))
        self.track.record_outcome(result)
        self.assertEqual(self.track.state, before)
        self.assertEqual(self.track.log, [])


# ── gate G1 ───────────────────────────────────────────────────────────────────────────────
class TestGateG1(unittest.TestCase):
    def test_1_the_pomdp_reaches_the_goal_on_every_gate_seed_without_discrepancy(self):
        episodes = _episodes("pomdp+belief_aware", GATE_SEEDS)
        self.assertEqual([e.outcome for e in episodes], [EpisodeOutcome.GOAL_REACHED] * 40)
        self.assertEqual(sum(e.discrepancies for e in episodes), 0)
        self.assertEqual(sum(e.faults for e in episodes), 0)
        self.assertEqual(sum(e.jammed_at_start for e in episodes), 20)
        self.assertEqual(sum(n.startswith("ClearJam") for n in episodes[8].executed), 3)

    def test_1_the_plan_is_the_policys_unrestricted_choice_on_every_visited_belief(self):
        """The planner restricts the policy to applicable calls; on every belief the gate
        episodes visit, that restriction never changes the policy's choice."""
        policy, tables = solved_policy(), true_tables()
        checked = 0
        for seed in GATE_SEEDS:
            loop = _pomdp_loop(seed)
            episode = loop.run()
            beliefs = [initial_belief(tables)] + [step.belief for step in loop.belief.log]
            executed = [e.selected_call for e in episode.history.entries if e.execution is not None]
            self.assertEqual(len(executed), len(loop.belief.log))
            for belief, call in zip(beliefs, executed):
                self.assertEqual(tables.actions[policy.best_action(belief)],
                                 ENCODER.action_name(call))
                checked += 1
        self.assertGreater(checked, 200)

    def test_2_the_loop_achieves_the_solved_value(self):
        episodes = _episodes("pomdp+belief_aware", VALUE_SEEDS)
        self.assertTrue(all(e.outcome is EpisodeOutcome.GOAL_REACHED for e in episodes))
        mean, se = t6_evaluation.mean_and_se([e.discounted_return for e in episodes])
        value = solved_policy().value_b0
        self.assertLessEqual(abs(mean - value), 3 * se, f"mean {mean:.4f}, se {se:.4f}, "
                                                        f"value_b0 {value:.4f}")

    SCRIPT = ("Goto(A,handle_left)", "Goto(B,handle_right)", "CooperateOpen(A,door,B)",
              "Enter(A,door)", "Goto(B,handle_left)", "Goto(A,handle_right)")

    class _Scripted:
        """A planner that plays a fixed script, whatever the belief (test only)."""

        def __init__(self, tables, script):
            self.states, self.actions = tables.states, tables.actions
            self._script = [tables.actions.index(n) for n in script]

        def best_action(self, belief, allowed=None):
            action = self._script.pop(0)
            assert allowed is None or action in allowed, "the script left the applicable calls"
            return action

    def _scripted_loop(self, domain_ir, budget=50):
        tables = compile_tables(domain_ir, PROBLEM)
        bound = TableBinding(tables, ENCODER, CHANNELS)
        services = PomdpServices(twin_services(), bound, self._Scripted(tables, self.SCRIPT),
                                 model_version=domain_ir.model_version)
        track = BeliefTrack(bound, MODEL.project)
        loop = assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=make_environment(seed=0),
                             domain=services, symbolic_track=track,
                             config=OrchestrationConfig(executive_step_budget=budget))
        return loop, loop.run()

    def test_3_the_monitor_refutes_the_uncorrected_model(self):
        loop, episode = self._scripted_loop(R1)
        executed = [ENCODER.action_name(e.selected_call) for e in episode.history.entries
                    if e.execution is not None]
        self.assertEqual(tuple(executed), self.SCRIPT)
        (d,) = episode.discrepancies
        self.assertIs(d.kind, DiscrepancyKind.UNEXPECTED_OUTCOME)
        self.assertEqual(ENCODER.action_name(d.call), "Goto(A,handle_right)")
        self.assertIn("had probability 0 under the model", d.message)
        self.assertIsNotNone(loop.belief.state.refuted)
        self.assertIs(episode.outcome, EpisodeOutcome.HALTED_NO_PLAN, episode.reason)
        self.assertIn("refuted", episode.reason)

    def test_3_the_corrected_model_explains_the_same_walk(self):
        loop, episode = self._scripted_loop(t5_artifacts.true_model_r2(), budget=len(self.SCRIPT))
        self.assertIs(episode.outcome, EpisodeOutcome.BUDGET_EXHAUSTED, episode.reason)
        self.assertEqual(episode.discrepancies, ())
        self.assertIsNone(loop.belief.state.refuted)

    def test_4_the_jam_is_hidden_from_the_observation_the_track_and_the_plan(self):
        services = pomdp_services()
        # along a jammed episode, every authoritative state and its jam-flipped twin
        loop = _pomdp_loop(8)
        loop.run()
        states = [e.pre_state for e in loop.history.entries] + [loop.history.entries[-1].post_state]
        for state in states:
            flipped = _flip_jam(state)
            self.assertNotEqual(state.canonical(), flipped.canonical())
            self.assertEqual(public_observation(state), public_observation(flipped))
            a, b = belief_track(), belief_track()
            a.sync(state)
            b.sync(flipped)
            self.assertEqual(a.state, b.state)
            self.assertEqual(services.plan(a.state, state), services.plan(b.state, flipped))
        # and env.observe(): a free and a jammed reset look the same
        free, jammed = make_environment(seed=0), make_environment(seed=2)
        free_state, jammed_state = free.reset(), jammed.reset()
        self.assertNotEqual(free_state.door.jammed, jammed_state.door.jammed)
        self.assertEqual(free.observe(), jammed.observe())

    def test_4_the_belief_depends_only_on_the_observations(self):
        """Replaying an episode's calls, outcomes and public observations into a fresh track
        that never sees an authoritative state after b0 gives the same beliefs."""
        loop = _pomdp_loop(8)
        episode = loop.run()
        replay = belief_track()
        replay.sync(episode.history.entries[0].pre_state)
        for entry in episode.history.entries:
            if entry.execution is not None:
                replay.record_observation(entry.selected_call, entry.execution.outcome,
                                          public_observation(entry.post_state))
        self.assertEqual(replay.log, loop.belief.log)
        self.assertIsInstance(loop.belief.state, BeliefState)


# ── QMDP ──────────────────────────────────────────────────────────────────────────────────
def _at_the_handles(tables):
    """The belief after both agents walked to their handles: P(jam) is still the prior."""
    belief = initial_belief(tables)
    for name, obs in (("Goto(B,handle_right)", "at(B,handle_right) | status=ok rattle=none"),
                      ("Goto(A,handle_left)",
                       "at(A,handle_left) at(B,handle_right) | status=ok rattle=none")):
        belief = update(tables, belief, tables.actions.index(name), tables.observations.index(obs))
    return belief


class TestQmdp(unittest.TestCase):
    """QMDP is argmax_a sum_s b(s) Q_MDP(s, a). The first T6 commit applied the alpha vectors of
    the solved MDP relaxation to the belief and called that QMDP; it is not (review, 2026-12-14)."""

    @classmethod
    def setUpClass(cls):
        cls.tables = true_tables()
        cls.qmdp = qmdp_policy()
        cls.mdp_alphas = AlphaVectorPolicy.from_json(
            json.loads((ARTIFACTS / "mdp_policy.json").read_text(encoding="utf-8")))

    def test_the_action_values_satisfy_the_bellman_equation(self):
        t, q = self.tables, self.qmdp.q
        discount = float(t.discount)
        value = [0.0 if s in t.terminals else max(q[s]) for s in range(len(t.states))]
        for s in range(len(t.states)):
            for a in range(len(t.actions)):
                backup = float(t.R[s][a]) + discount * sum(float(p) * value[sp]
                                                           for sp, p in t.T[a][s])
                self.assertAlmostEqual(q[s][a], backup, places=9)

    def test_its_value_at_b0_is_the_independently_solved_mdp_value(self):
        # NativeSARSOP solved the same relaxation in Julia (T5): 1.428853 at b0
        b0 = initial_belief(self.tables)
        self.assertAlmostEqual(self.qmdp.value(b0), self.mdp_alphas.value_b0, places=9)
        # and it bounds the POMDP's value from above (information has value 0.067 here)
        self.assertGreater(self.qmdp.value(b0), solved_policy().value_b0)

    def test_the_relaxations_alpha_vectors_are_lower_bounds_not_action_values(self):
        q = self.qmdp.q
        for alpha, action in zip(self.mdp_alphas.alphas, self.mdp_alphas.alpha_actions):
            for s, x in enumerate(alpha):
                self.assertLessEqual(x, q[s][action] + 1e-9)
        # ... and far from tight: pulling a jammed door from the handles
        t = self.tables
        pull = t.actions.index("CooperateOpen(A,door,B)")
        jammed = t.states.index("at(A,handle_left) at(B,handle_right) jammed(door)")
        (alpha,) = [al for al, a in zip(self.mdp_alphas.alphas, self.mdp_alphas.alpha_actions)
                    if a == pull]
        self.assertAlmostEqual(alpha[jammed], -0.4, places=6)
        self.assertAlmostEqual(q[jammed][pull], 1.4209, places=4)
        # ... and absent for most actions
        self.assertEqual(len(set(self.mdp_alphas.alpha_actions)), 6)
        self.assertEqual(len(t.actions), 14)

    def test_at_the_handles_qmdp_pulls_where_the_alpha_vectors_would_shake(self):
        belief = _at_the_handles(self.tables)
        actions = self.tables.actions
        self.assertEqual(actions[self.qmdp.best_action(belief)], "CooperateOpen(A,door,B)")
        self.assertEqual(actions[solved_policy().best_action(belief)], "CooperateOpen(A,door,B)")
        self.assertEqual(actions[self.mdp_alphas.best_action(belief)],
                         "ClearJam(A,handle_left,door)")

    def test_best_action_respects_allowed_and_breaks_ties_in_table_order(self):
        belief = _at_the_handles(self.tables)
        shake = self.tables.actions.index("ClearJam(A,handle_left,door)")
        self.assertEqual(self.qmdp.best_action(belief, allowed={shake}), shake)
        with self.assertRaises(ValueError):
            self.qmdp.best_action(belief, allowed=set())
        with self.assertRaises(ValueError):
            self.qmdp.best_action(belief[:-1])
        tie = QmdpPolicy(states=("s",), actions=("a", "b", "c"), q=((1.0, 1.0 + 1e-13, 0.5),))
        self.assertEqual(tie.best_action((1.0,)), 0)
        self.assertEqual(tie.best_action((1.0,), allowed={1, 2}), 1)

    def test_in_the_loop_qmdp_makes_the_pomdps_calls_on_every_gate_seed(self):
        """Measured, not assumed: QMDP earns exactly the POMDP policy's return here. The two
        differ only in the order of the first two walks, a tie."""
        qmdp = _episodes("qmdp+belief_aware", GATE_SEEDS)
        pomdp = _episodes("pomdp+belief_aware", GATE_SEEDS)
        self.assertEqual([e.outcome for e in qmdp], [EpisodeOutcome.GOAL_REACHED] * 40)
        self.assertEqual(sum(e.discrepancies for e in qmdp), 0)
        for q, p in zip(qmdp, pomdp):
            self.assertEqual(set(q.executed[:2]), set(p.executed[:2]))
            self.assertEqual(q.executed[2:], p.executed[2:])
            self.assertAlmostEqual(q.discounted_return, p.discounted_return, places=12)

    def test_an_unknown_planner_name_is_refused(self):
        with self.assertRaises(ValueError):
            pomdp_services("mdp")


# ── a lost observation ────────────────────────────────────────────────────────────────────
class _DropsOneObservation:
    """The environment with one failing `observe()` (the first)."""

    def __init__(self, inner):
        self._inner = inner
        self._failed = False

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def observe(self):
        if not self._failed:
            self._failed = True
            raise RuntimeError("sensor dropped one frame")
        return self._inner.observe()


class TestALostObservation(unittest.TestCase):
    """An infrastructure fault must never become an execution discrepancy. A belief that missed
    one observation is a step behind, and the next observation would have probability 0 under
    it: a false refutation of the model (review, 2026-12-14)."""

    def test_it_ends_the_episode_as_a_fault_with_no_discrepancy(self):
        for seed in (0, 2):
            with self.subTest(seed=seed):
                env = _DropsOneObservation(make_environment(seed=seed))
                loop = _pomdp_loop(seed, environment=env)
                episode = loop.run()
                self.assertIs(episode.outcome, EpisodeOutcome.FAULTED, episode.reason)
                self.assertEqual(episode.discrepancies, ())
                self.assertEqual([f.kind for e in episode.history.entries for f in e.faults],
                                 [FaultKind.BACKEND_API_EXCEPTION])
                self.assertIsNone(loop.belief.state.refuted)

    def test_the_declared_runtime_cannot_be_composed_in_continue_mode(self):
        with self.assertRaises(ValueError):
            assemble_loop(DOMAIN, policy=BeliefAwarePolicy(),
                          config=OrchestrationConfig(halt_on_infrastructure_fault=False))


if __name__ == "__main__":
    unittest.main()
