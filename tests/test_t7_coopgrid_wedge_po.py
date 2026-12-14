"""Thesis phase T7: CoopGrid-Wedge-PO, the harder door domain — gate G-D.

- The seeded backend (`grid_env_wedge.py`): PettingZoo API, reproducible per seed, `Inspect`
  reads only from the hall.
- THE GROUND-TRUTH CHECK (the T5 method): random exploration over applicable calls through the
  domain environment, tallied as (literal state, call) -> (next literal state, observation) and
  compared with the compiled tables of the true model (G-D item 5). Seeded, so it cannot flake.
- The tables equal the reference evaluator on every row; the committed artifacts equal their
  regeneration (Python part by default, Julia part opt-in) and both policies replay without Julia.
- The twin equals the IR's nominal relaxation.
- Hiddenness (G-D item 6), the policies' use of `Inspect`, and G-D items 1-4 through the real
  loop on paired seeds.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import pathlib
import random
import statistics
import tempfile
import unittest
from collections import defaultdict
from fractions import Fraction

from app.assembly import assemble_loop
from domains.cooperative_grid_wedge_po import (
    ARTIFACTS,
    DOMAIN,
    UNTRAINED_VERSION,
    belief_track,
    binding,
    composition,
    pomdp_services,
    qmdp_policy,
    solved_policy,
    true_model,
    true_tables,
    untrained_policy,
    untrained_tables,
)
from domains.cooperative_grid_wedge_po.environment import make_environment
from domains.cooperative_grid_wedge_po.model import MODEL
from domains.cooperative_grid_wedge_po.observation import CHANNELS, ENCODER
from domains.cooperative_grid_wedge_po.types import (
    DOOR,
    GOAL,
    HALL,
    AgentPose,
    Call,
    Door,
    Observation,
    Op,
    State,
    public_observation,
)
from pomdp import (
    AlphaVectorPolicy,
    Grounding,
    ReferenceModel,
    Tables,
    compile_tables,
    initial_belief,
)
from pomdp.compile import NO_OP_SUFFIX, observation_text
from pomdp.ground import state_text
from runtime.loop import EpisodeOutcome
from runtime.policies import BeliefAwarePolicy
from shared.execution import ExecutionOutcome, FailureStateClass
from shared.skill_ir import DomainIR, ProblemIR
from shared.skills import ValidatedCall
from tests import t7_artifacts, t7_evaluation
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN as TRUE
from tests.fixture_ir_coopgrid_wedge_po import PROBLEM, UNTRAINED

EPISODES, STEPS, MIN_VISITS = 2000, 40, 100
GATE_SEEDS = range(2000)


def _literal(state: State) -> frozenset:
    return t7_evaluation.literal_state(state)


def _explore():
    """(literal state, action) -> {(next literal state, observation): count}."""
    g = Grounding(TRUE, PROBLEM)
    ref = ReferenceModel(g)
    channels = [c.name for c in TRUE.observation_channels]
    rnd = random.Random(2026)
    counts: dict = defaultdict(lambda: defaultdict(int))
    for episode in range(EPISODES):
        env = make_environment(seed=10_000 + episode)
        state = env.reset()
        for _ in range(STEPS):
            s = _literal(state)
            if g.is_goal(s):
                break
            action = rnd.choice([a for a in g.actions if ref.applicable(s, a)])
            result = env.execute_skill(ENCODER.call_of(action.name))
            post = result.post_state
            sp = _literal(post)
            status = "ok" if result.outcome is ExecutionOutcome.SUCCESS else "fail"
            indicator = post.reading if action.skill == "Inspect" else "none"
            symbols = tuple({"status": status, "indicator": indicator}[c] for c in channels)
            visible = frozenset(lit for lit in sp if lit[0] not in ("jammed", "wedged"))
            counts[(state_text(s), action.name)][
                (state_text(sp), observation_text(visible, symbols, channels))] += 1
            state = post
    return counts


@functools.lru_cache(maxsize=None)
def _counts():
    return _explore()


def _verdict(domain: DomainIR):
    """Compare the tallies with `domain`'s tables; every executed (state, action) pair."""
    tables = compile_tables(domain, PROBLEM)
    counts = _counts()
    pairs, under, impossible, outside = set(), [], [], []
    for i, name in enumerate(tables.states):
        if name.endswith(NO_OP_SUFFIX):
            continue
        for ai, action in enumerate(tables.actions):
            joint: dict = defaultdict(Fraction)
            rejected = False
            for j, p in tables.T[ai][i]:
                rejected |= tables.states[j].endswith(NO_OP_SUFFIX)
                for o, q in tables.Z[ai][j]:
                    joint[(tables.states[j], tables.observations[o])] += p * q
            if rejected:                      # never executed (validation gate, goal reached)
                continue
            pairs.add((name, action))
            seen = counts.get((name, action), {})
            n = sum(seen.values())
            if n < MIN_VISITS:
                under.append((name, action, n))
                continue
            for event, k in seen.items():
                if joint.get(event, 0) == 0:
                    impossible.append((name, action, event, k))
            for event, p in joint.items():
                tolerance = 4 * math.sqrt(float(p * (1 - p)) / n) + 0.01
                if abs(seen.get(event, 0) / n - float(p)) > tolerance:
                    outside.append((name, action, event))
    return pairs, under, impossible, outside, set(counts) - pairs


@functools.lru_cache(maxsize=None)
def _episodes(condition, seeds):
    return tuple(t7_evaluation.run(condition, s) for s in seeds)


def _variants(state: State):
    """The state with every hidden door condition (free; jammed; jammed and wedged)."""
    return [dataclasses.replace(state, door=dataclasses.replace(state.door, jammed=j, wedged=w))
            for j, w in ((False, False), (True, False), (True, True))]


# ── the backend ───────────────────────────────────────────────────────────────────────────
class TestTheSeededBackend(unittest.TestCase):
    def test_the_pettingzoo_parallel_api(self):
        from pettingzoo.test import parallel_api_test
        from functional_layer.custom_env.cooperative_grid.grid_env_wedge import (
            CooperativeGridWedgeEnv,
        )
        parallel_api_test(CooperativeGridWedgeEnv(), num_cycles=200)

    def test_equal_seeds_give_equal_episodes(self):
        def run(seed):
            env = make_environment(seed=seed)
            state = env.reset()
            trace = [state.canonical()]
            for call in (Call(Op.INSPECT, "B", DOOR), Call(Op.GOTO, "A", "handle_left"),
                         Call(Op.INSPECT, "B", DOOR), Call(Op.GOTO, "B", "handle_right"),
                         Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B"),
                         Call(Op.CLEAR_JAM, "A", DOOR, place="handle_left"),
                         Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B")):
                if env.is_terminal():
                    break
                result = env.execute_skill(call)
                trace.append((result.outcome, result.post_state.canonical(),
                              result.post_state.reading))
            return trace
        for seed in (0, 7, 123):
            with self.subTest(seed=seed):
                self.assertEqual(run(seed), run(seed))
        starts = {run(s)[0]["door"]["jammed"] for s in range(20)}
        self.assertEqual(starts, {True, False})

    def test_a_pull_on_a_jammed_door_wedges_it_and_a_shake_reads_nothing(self):
        from functional_layer.custom_env.cooperative_grid.grid_env_wedge import (
            CooperativeGridWedgeEnv,
            Parameters,
        )
        env = CooperativeGridWedgeEnv(parameters=Parameters(jam_prior=0.999999,
                                                            wedged_shake_success=0.000001))
        env.reset(seed=1)
        self.assertTrue(env.snapshot().door_jammed)
        for agent, place in (("A", "handle_left"), ("B", "handle_right")):
            for move in env.route(agent, dict(env.places)[place]):
                env.step({agent: move})
        env.step({"A": 5, "B": 5})                                          # PULL
        self.assertTrue(env.door_wedged)
        self.assertFalse(env.snapshot().door_open)
        _, _, _, _, infos = env.step({"A": 6})                              # SHAKE (fails)
        self.assertTrue(env.door_wedged)
        self.assertEqual(env.last_reading, "none")
        self.assertEqual(infos["A"]["reading"], "none")

    def test_inspect_reads_only_from_the_hall(self):
        from functional_layer.custom_env.cooperative_grid.grid_env_wedge import (
            INSPECT,
            CooperativeGridWedgeEnv,
        )
        env = CooperativeGridWedgeEnv()
        env.reset(seed=3)
        _, _, _, _, infos = env.step({"B": INSPECT})
        self.assertIn(env.last_reading, ("shows_jam", "shows_free"))
        self.assertEqual(infos["B"]["reading"], env.last_reading)
        for move in env.route("A", dict(env.places)["handle_left"]):
            env.step({"A": move})
        for _ in range(20):                                                 # from a handle
            env.step({"A": INSPECT})
            self.assertEqual(env.last_reading, "none")
        # through the domain: refused before any step from a handle
        domain_env = make_environment(seed=3)
        domain_env.reset()
        domain_env.execute_skill(Call(Op.GOTO, "A", "handle_left"))
        result = domain_env.execute_skill(Call(Op.INSPECT, "A", DOOR))
        self.assertIs(result.outcome, ExecutionOutcome.FAILURE)
        self.assertIs(result.failure_class, FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION)
        self.assertEqual(result.post_state.reading, "none")
        ok = domain_env.execute_skill(Call(Op.INSPECT, "B", DOOR))
        self.assertIs(ok.outcome, ExecutionOutcome.SUCCESS)
        self.assertIn(ok.post_state.reading, ("shows_jam", "shows_free"))


# ── G-D item 5: the true model is the backend ────────────────────────────────────────────
class TestTheTrueModelAgainstTheBackend(unittest.TestCase):
    def test_the_true_model_agrees_with_the_backend_everywhere(self):
        pairs, under, impossible, outside, unexpected = _verdict(TRUE)
        self.assertEqual(len(pairs), 69)
        self.assertEqual(under, [])
        self.assertEqual(impossible, [])
        self.assertEqual(outside, [])
        self.assertEqual(unexpected, set())

    def test_the_check_has_power_a_wrong_wedge_number_fails_it(self):
        """With `wedged_shake_success` 7/10 (a wedge no harder than a jam) instead of 1/10 the
        shakes of the wedged door fall outside the tolerance, and nothing else does. (3/20 is
        not detected at this budget: the tolerance is 4 standard errors + 0.01.)"""
        from tests.fixture_ir_coopgrid_wedge_po import build
        wrong, _ = build(wedged_shake_success=Fraction(7, 10))
        _, under, impossible, outside, _ = _verdict(wrong)
        self.assertEqual((under, impossible), ([], []))
        self.assertTrue(outside)
        self.assertEqual({(state, action.split("(")[0]) for state, action, _ in outside},
                         {("at(A,handle_left) at(B,handle_right) jammed(door) wedged(door)",
                           "ClearJam")})

    def test_the_wedge_and_the_inspection_were_explored(self):
        counts = _counts()
        wedged = [k for k in counts if "wedged(door)" in k[0]]
        inspected = [k for k in counts if k[1].startswith("Inspect")]
        self.assertTrue(wedged)
        self.assertTrue(inspected)


# ── the model and the artifacts ───────────────────────────────────────────────────────────
class TestTheTrueModel(unittest.TestCase):
    def test_its_tables_equal_the_reference_evaluator_on_every_row(self):
        from tests.test_t4_pomdp import TestTheCompiledTablesEqualTheReferenceEvaluator as Gate
        for domain in (TRUE, UNTRAINED):
            with self.subTest(model=str(domain.model_version)):
                tables = Gate()._check(domain, PROBLEM)
                self.assertEqual((len(tables.states), len(tables.actions),
                                  len(tables.observations)), (40, 16, 65))

    def test_the_versions_and_the_untrained_model(self):
        self.assertEqual(str(TRUE.model_version), "coopgrid-wedge-po.r1")
        self.assertEqual(str(UNTRAINED.model_version), "coopgrid-wedge-po-untrained.r1")
        self.assertEqual(TRUE.name, "cooperative-grid-wedge-po")
        self.assertTrue(all(p.value is not None for p in TRUE.parameters))
        self.assertTrue(all(p.value is None for p in UNTRAINED.parameters))
        self.assertEqual([p.name for p in TRUE.parameters], [p.name for p in UNTRAINED.parameters])
        self.assertEqual(CHANNELS, tuple(c.name for c in TRUE.observation_channels))

    def test_walking_is_r2s(self):
        from tests.t5_artifacts import true_model_r2
        r2 = {str(s.name): s for s in true_model_r2().skills}
        for skill in TRUE.skills:
            if str(skill.name) in ("Goto", "Enter"):
                with self.subTest(skill=str(skill.name)):
                    self.assertEqual(dataclasses.replace(skill, provenance=r2["Goto"].provenance),
                                     r2[str(skill.name)])
                    self.assertEqual(skill.provenance.model_version, TRUE.model_version)

    def test_the_committed_true_model(self):
        doc = json.loads((ARTIFACTS / "true_model.json").read_text(encoding="utf-8"))
        self.assertEqual(DomainIR.from_canonical(doc["domain"]).digest(), TRUE.digest())
        self.assertEqual(ProblemIR.from_canonical(doc["problem"]), PROBLEM)
        self.assertEqual(true_model().digest(), TRUE.digest())


class TestTheCommittedArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def load(name):
            return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
        cls.tables = Tables.from_json(load("tables.json"))
        cls.untrained_tables = Tables.from_json(load("untrained_tables.json"))
        cls.pomdp = AlphaVectorPolicy.from_json(load("pomdp_policy.json"))
        cls.untrained = AlphaVectorPolicy.from_json(load("untrained_pomdp_policy.json"))

    def test_the_artifact_set(self):
        self.assertEqual(sorted(p.name for p in ARTIFACTS.iterdir()),
                         sorted(t7_artifacts.ALL_ARTIFACTS))

    def test_the_python_artifacts_equal_their_regeneration(self):
        for name, text in t7_artifacts.python_artifacts().items():
            with self.subTest(artifact=name):
                self.assertEqual((ARTIFACTS / name).read_text(encoding="utf-8"), text)

    def test_the_tables_record_their_models(self):
        self.assertEqual(self.tables.model["domain_digest"], TRUE.digest())
        self.assertEqual(self.untrained_tables.model["domain_digest"], UNTRAINED.digest())
        self.assertEqual(self.tables.states, self.untrained_tables.states)
        self.assertEqual(self.tables.actions, self.untrained_tables.actions)
        self.assertEqual(self.tables.observations, self.untrained_tables.observations)

    def test_both_policies_replay_without_julia(self):
        for policy, tables in ((self.pomdp, self.tables), (self.untrained, self.untrained_tables)):
            policy.check(tables)
            self.assertAlmostEqual(policy.value(initial_belief(tables)), policy.value_b0, places=9)
        self.assertEqual(solved_policy().value_b0, self.pomdp.value_b0)
        self.assertEqual(untrained_policy().value_b0, self.untrained.value_b0)
        self.assertEqual(true_tables().states, untrained_tables().states)

    def test_the_policy_starts_by_walking_to_a_handle(self):
        first = self.tables.actions[self.pomdp.best_action(initial_belief(self.tables))]
        self.assertTrue(first.startswith("Goto("), first)


class TestTheEncoder(unittest.TestCase):
    def test_every_table_action_round_trips_through_a_call(self):
        b = binding()
        self.assertEqual([ENCODER.action_name(c) for c in b.calls], list(true_tables().actions))
        self.assertEqual(ENCODER.call_of("Inspect(B,door)"), Call(Op.INSPECT, "B", "door"))
        self.assertEqual(Call(Op.INSPECT, "A", DOOR).ir_args(), ("A", "door"))
        for bad in ("Inspect(A)", "Inspect(A,door,B)", "Fly(A,goal)"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ENCODER.call_of(bad)

    def test_the_observation_has_no_hidden_field(self):
        self.assertEqual({f.name for f in dataclasses.fields(Observation)},
                         {"places", "door_open", "reading"})

    def test_the_indicator_is_read_only_after_a_successful_inspection(self):
        obs = Observation(places=(("A", HALL), ("B", HALL)), door_open=False, reading="shows_jam")
        inspect, shake = Call(Op.INSPECT, "A", DOOR), Call(Op.CLEAR_JAM, "A", DOOR,
                                                           place="handle_left")
        self.assertEqual(ENCODER.encode(inspect, ExecutionOutcome.SUCCESS, obs)[1]["indicator"],
                         "shows_jam")
        self.assertEqual(ENCODER.encode(inspect, ExecutionOutcome.FAILURE, obs)[1]["indicator"],
                         "none")
        self.assertEqual(ENCODER.encode(shake, ExecutionOutcome.SUCCESS, obs)[1]["indicator"],
                         "none")


class TestTheTwinIsTheNominalRelaxation(unittest.TestCase):
    """The kit model's applicability and effects equal the IR's nominal outcomes, on every
    reachable literal state and every ground call."""

    def test_on_every_state_and_call(self):
        g = Grounding(TRUE, PROBLEM)
        ref = ReferenceModel(g)
        template = make_environment().reset()
        starts = {a.name: a.cell for a in template.agents}
        goal_cells = template.cells_of(GOAL)
        tables = compile_tables(TRUE, PROBLEM)
        literal = {}
        for s, _ in g.initial_support():
            literal[state_text(s)] = s
        frontier = list(literal.values())
        while frontier:
            s = frontier.pop()
            for a in g.actions:
                for (sp, _), _p in ref.step(s, a).items():
                    if state_text(sp) not in literal:
                        literal[state_text(sp)] = sp
                        frontier.append(sp)
        self.assertEqual(set(literal), {n for n in tables.states if not n.endswith(NO_OP_SUFFIX)})

        def world(lits) -> State:
            agents, used_goal = [], 0
            for name in ("A", "B"):
                place = next((args[1] for pred, args in lits
                              if pred == "at" and args[0] == name), HALL)
                if place == GOAL:
                    cell, used_goal = goal_cells[used_goal], used_goal + 1
                elif place == HALL:
                    cell = starts[name]
                else:
                    cell = template.cells_of(place)[0]
                agents.append(AgentPose(name, *cell))
            d = template.door
            return State(tuple(agents), Door(DOOR, d.x, d.y, ("open", ("door",)) in lits,
                                             ("jammed", ("door",)) in lits,
                                             ("wedged", ("door",)) in lits), template.places)

        checked = 0
        for s in literal.values():
            self.assertEqual(_literal(world(s)), s)
            sym = MODEL.project(world(s))
            for a in g.actions:
                call = ENCODER.call_of(a.name)
                verdict = MODEL.applicable(sym, call)
                with self.subTest(state=state_text(s), action=a.name):
                    self.assertEqual(isinstance(verdict, ValidatedCall), ref.applicable(s, a))
                    if ref.applicable(s, a):
                        nominal = ref.apply(s, a, g.skill_of(a).outcome_label)
                        self.assertEqual(MODEL.apply(sym, call), MODEL.project(world(nominal)))
                checked += 1
        self.assertEqual(checked, 20 * 16)

    def test_the_twin_still_plans_walk_walk_pull_enter_enter(self):
        state = make_environment(seed=0).reset()
        from domains.cooperative_grid_wedge_po import twin_services
        plan = twin_services().plan(MODEL.project(state), state)
        self.assertEqual([c.op for c in plan.plan],                           # type: ignore[union-attr]
                         [Op.GOTO, Op.GOTO, Op.COOPERATE_OPEN, Op.ENTER, Op.ENTER])


# ── G-D item 6: hiddenness ────────────────────────────────────────────────────────────────
class TestHiddenness(unittest.TestCase):
    def _jammed_seed(self):
        return next(s for s in range(50) if make_environment(seed=s).reset().door.jammed)

    def test_jam_and_wedge_are_hidden_from_the_observation_the_track_and_the_plan(self):
        services = pomdp_services()
        seed = self._jammed_seed()
        loop = assemble_loop(DOMAIN, policy=BeliefAwarePolicy(),
                             environment=make_environment(seed=seed))
        loop.run()
        states = [e.pre_state for e in loop.history.entries] + [loop.history.entries[-1].post_state]
        for state in states:
            variants = _variants(state)
            self.assertEqual(len({str(v.canonical()) for v in variants}), 3)
            self.assertEqual(len({public_observation(v) for v in variants}), 1)
            tracks = []
            for v in variants:
                track = belief_track()
                track.sync(v)
                tracks.append(track.state)
            self.assertTrue(all(t == tracks[0] for t in tracks))
            plans = [services.plan(t, v) for t, v in zip(tracks, variants)]
            self.assertTrue(all(p == plans[0] for p in plans))

    def test_env_observe_does_not_show_the_jam_or_the_wedge(self):
        free = make_environment(seed=next(s for s in range(50)
                                          if not make_environment(seed=s).reset().door.jammed))
        jammed = make_environment(seed=self._jammed_seed())
        free_state, jammed_state = free.reset(), jammed.reset()
        self.assertNotEqual(free_state.door.jammed, jammed_state.door.jammed)
        self.assertEqual(free.observe(), jammed.observe())
        # a wedged door and a door whose pull slipped look the same
        pull = Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B")

        def to_the_handles_and_pull(env):
            env.reset()
            env.execute_skill(Call(Op.GOTO, "A", "handle_left"))
            env.execute_skill(Call(Op.GOTO, "B", "handle_right"))
            return env.execute_skill(pull)

        wedged = to_the_handles_and_pull(jammed)
        self.assertTrue(wedged.post_state.door.wedged)
        slipped_env = next(e for e in (make_environment(seed=s) for s in range(200))
                           if not e.reset().door.jammed
                           and to_the_handles_and_pull(e).outcome is ExecutionOutcome.FAILURE)
        self.assertFalse(slipped_env.observe() is None)
        self.assertEqual(jammed.observe(), slipped_env.observe())

    def test_record_outcome_leaves_the_belief_unchanged(self):
        env = make_environment(seed=self._jammed_seed())
        state = env.reset()
        track = belief_track()
        track.sync(state)
        before = track.state
        for call in (Call(Op.INSPECT, "B", DOOR), Call(Op.GOTO, "A", "handle_left")):
            track.record_outcome(env.execute_skill(call))
            self.assertEqual(track.state, before)
        self.assertEqual(track.log, [])


# ── the policies' use of Inspect ─────────────────────────────────────────────────────────
class TestInspection(unittest.TestCase):
    def test_the_pomdp_inspects_before_both_agents_have_left_the_hall(self):
        episodes = _episodes("pomdp+belief_aware", range(40))
        for e in episodes:
            with self.subTest(seed=e.seed):
                first = next(i for i, name in enumerate(e.executed) if name.startswith("Inspect"))
                self.assertGreaterEqual(e.hall_agents[first], 1)
                self.assertTrue(all(h >= 1 for h in e.hall_agents[:first + 1]))

    def test_qmdp_never_inspects(self):
        episodes = _episodes("qmdp+belief_aware", GATE_SEEDS)
        self.assertFalse(any(n.startswith("Inspect") for e in episodes for n in e.executed))
        policy, tables = qmdp_policy(), true_tables()
        inspect = {i for i, a in enumerate(tables.actions) if a.startswith("Inspect")}
        b0 = initial_belief(tables)
        best = max(range(len(tables.actions)), key=lambda a: policy.action_value(b0, a))
        self.assertNotIn(best, inspect)


# ── G-D items 1-4 through the real loop ───────────────────────────────────────────────────
class TestGateGD(unittest.TestCase):
    def _diff(self, other):
        a = _episodes("pomdp+belief_aware", GATE_SEEDS)
        b = _episodes(other, GATE_SEEDS)
        results = {"pomdp+belief_aware": list(a), other: list(b)}
        return t7_evaluation.paired(results, "pomdp+belief_aware", other)

    def test_1_planning_matters(self):
        mean, lo, hi = self._diff("qmdp+belief_aware")
        self.assertGreater(lo, 0.05, f"POMDP − QMDP {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        self.assertGreaterEqual(t7_evaluation.goal_rate(_episodes("qmdp+belief_aware",
                                                                  GATE_SEEDS)), 0.95)

    def test_2_numbers_matter(self):
        mean, lo, hi = self._diff("untrained+belief_aware")
        self.assertGreater(lo, 0.30, f"POMDP − untrained {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    def test_3_hand_written_recovery_loses(self):
        mean, lo, hi = self._diff("twin+advisory_two_track")
        self.assertGreater(lo, 0.20, f"POMDP − twin {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    def test_4_the_loop_achieves_the_solved_value(self):
        episodes = _episodes("pomdp+belief_aware", GATE_SEEDS)
        self.assertEqual(sum(e.discrepancies for e in episodes), 0)
        self.assertEqual(sum(e.faults for e in episodes), 0)
        returns = [e.discounted_return for e in episodes]
        mean, se = statistics.fmean(returns), statistics.stdev(returns) / len(returns) ** 0.5
        value = solved_policy().value_b0
        self.assertLessEqual(abs(mean - value), 3 * se,
                             f"mean {mean:.4f}, se {se:.4f}, value_b0 {value:.4f}")

    def test_an_unknown_planner_name_is_refused(self):
        with self.assertRaises(ValueError):
            pomdp_services("mdp")                                     # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            composition("fitted")                                     # type: ignore[arg-type]

    def test_the_recovery_baseline_of_item_3_is_timed_by_the_hidden_state(self):
        """T7 review: twin + advisory is NOT a blind heuristic. The V1 failure counter is keyed
        on the authoritative world key, which holds the jam and the wedge: while the door stays
        jammed the count stays at the threshold and the loop shakes again, and when a shake frees
        the door the key changes and the loop pulls. So every shake meets a jammed door and every
        pull after the first shake a free one. A blind planner (QMDP) cannot do that."""
        shakes, on_jam, pulls, on_free = t7_evaluation.shake_timing(
            _episodes("twin+advisory_two_track", GATE_SEEDS))
        self.assertGreater(shakes, 0)
        self.assertEqual(on_jam, shakes)
        self.assertGreater(pulls, 0)
        self.assertEqual(on_free, pulls)
        shakes, on_jam, pulls, on_free = t7_evaluation.shake_timing(
            _episodes("qmdp+belief_aware", GATE_SEEDS))
        self.assertLess(on_jam, shakes)
        self.assertLess(on_free, pulls)


# ── T7 review: a condition's policy and belief update read the same tables ────────────────
class TestTheConditionsAreMatchedPairs(unittest.TestCase):
    def test_a_composition_binds_the_services_and_the_track_to_the_same_tables(self):
        true_version = true_model().model_version
        for planner, tables, version in (("pomdp", true_tables(), true_version),
                                         ("qmdp", true_tables(), true_version),
                                         ("untrained", untrained_tables(), UNTRAINED_VERSION)):
            with self.subTest(planner=planner):
                parts = composition(planner)
                self.assertEqual(set(parts), {"domain", "symbolic_track"})
                self.assertIs(parts["domain"].binding.tables, tables)
                self.assertIs(parts["symbolic_track"].binding.tables, tables)
                self.assertEqual(parts["domain"].model_version, version)

    def test_the_declared_track_updates_on_the_true_tables(self):
        self.assertIs(belief_track().binding.tables, true_tables())
        self.assertIs(pomdp_services().binding.tables, true_tables())
        self.assertIs(pomdp_services("qmdp").binding.tables, true_tables())

    def test_the_untrained_planner_is_not_offered_without_its_belief_update(self):
        with self.assertRaisesRegex(ValueError, "composition"):
            pomdp_services("untrained")                               # type: ignore[arg-type]

    def test_why_the_pair_matters_the_untrained_policy_on_the_true_belief_acts_differently(self):
        """The defect the review found: overriding only the services ran the untrained policy on
        the TRUE model's belief, with no fault and no discrepancy to report it."""
        def calls(seed, **overrides):
            episode = assemble_loop(DOMAIN, policy=BeliefAwarePolicy(),
                                    environment=make_environment(seed=seed), **overrides).run()
            self.assertEqual(episode.discrepancies, ())
            return [str(e.selected_call) for e in episode.history.entries
                    if e.execution is not None]
        # a track holds one episode's belief, so every loop gets a fresh composition
        differ = sum(calls(seed, **composition("untrained"))
                     != calls(seed, domain=composition("untrained")["domain"])
                     for seed in range(20))
        self.assertGreater(differ, 0)


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to regenerate with Julia")
class TestJuliaRegeneratesTheArtifacts(unittest.TestCase):
    def test_all_five_artifacts_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = pathlib.Path(scratch)
            t7_artifacts.write(out, os.environ.get("MAAOS_JULIA_BIN", "julia"))
            for name in t7_artifacts.ALL_ARTIFACTS:
                with self.subTest(artifact=name):
                    self.assertEqual((out / name).read_bytes(), (ARTIFACTS / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
