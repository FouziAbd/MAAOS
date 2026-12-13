"""Thesis phase T5: CoopGrid-Jam-PO on the seeded backend (gate G-W3).

- The seeded PO backend (`grid_env_po.py`): PettingZoo API, reproducible per seed.
- THE GROUND-TRUTH CHECK: random exploration over applicable calls through the domain
  environment, tallied as (literal state, call) -> (next literal state, observation) and compared
  with the compiled tables of the true model. r2 must pass everywhere; r1 (the ADR's original
  true model) must fail exactly at the two corridor refusals that the backend does not have
  (ADR T1 Amendment 2). Seeded, so it cannot flake.
- The committed artifacts equal their regeneration (Python part by default, Julia part opt-in),
  and both policies replay without Julia.
- The domain's optimistic twin equals the IR's nominal relaxation.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import tempfile
import unittest
from collections import defaultdict
from fractions import Fraction

from domains.cooperative_grid_po.environment import make_environment
from domains.cooperative_grid_po.model import MODEL
from domains.cooperative_grid_po.types import (
    DOOR,
    GOAL,
    HALL,
    AgentPose,
    Call,
    Door,
    Op,
    State,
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
from shared.execution import ExecutionOutcome
from shared.skill_ir import DomainIR, ProblemIR
from shared.skills import ValidatedCall
from tests import t5_artifacts
from tests.fixture_ir_coopgrid_jam_po import DOMAIN as R1
from tests.fixture_ir_coopgrid_jam_po import PROBLEM

R2 = t5_artifacts.true_model_r2()
ARTIFACTS = t5_artifacts.ARTIFACTS
EPISODES, STEPS, MIN_VISITS = 2000, 40, 100


def _literal(state: State) -> frozenset:
    lits = {("at", (a.name, state.place_of(a.name))) for a in state.agents
            if state.place_of(a.name) != HALL}
    if state.door.is_open:
        lits.add(("open", ("door",)))
    if state.door.jammed:
        lits.add(("jammed", ("door",)))
    return frozenset(lits)


def _call(action) -> Call:
    args = action.args
    if action.skill == "Goto":
        return Call(Op.GOTO, args[0], args[1])
    if action.skill == "Enter":
        return Call(Op.ENTER, args[0], args[1])
    if action.skill == "CooperateOpen":
        return Call(Op.COOPERATE_OPEN, args[0], args[1], partner=args[2])
    return Call(Op.CLEAR_JAM, args[0], args[2], place=args[1])


def _explore():
    """(literal state, action) -> {(next literal state, observation): count}."""
    g = Grounding(R2, PROBLEM)
    ref = ReferenceModel(g)
    channels = [c.name for c in R2.observation_channels]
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
            result = env.execute_skill(_call(action))
            post = result.post_state
            sp = _literal(post)
            status = "ok" if result.outcome is ExecutionOutcome.SUCCESS else "fail"
            rattle = post.rattle if action.skill == "ClearJam" else "none"
            symbols = tuple({"status": status, "rattle": rattle}[c] for c in channels)
            visible = frozenset(lit for lit in sp if lit[0] != "jammed")
            counts[(state_text(s), action.name)][
                (state_text(sp), observation_text(visible, symbols, channels))] += 1
            state = post
    return counts


_COUNTS = None


def _counts():
    global _COUNTS
    if _COUNTS is None:
        _COUNTS = _explore()
    return _COUNTS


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


class TestTheSeededBackend(unittest.TestCase):
    def test_the_pettingzoo_parallel_api(self):
        from pettingzoo.test import parallel_api_test
        from functional_layer.custom_env.cooperative_grid.grid_env_po import CooperativeGridPOEnv
        parallel_api_test(CooperativeGridPOEnv(), num_cycles=200)

    def test_equal_seeds_give_equal_episodes(self):
        def run(seed):
            env = make_environment(seed=seed)
            state = env.reset()
            trace = [state.canonical()]
            for call in (Call(Op.GOTO, "A", "handle_left"), Call(Op.GOTO, "B", "handle_right"),
                         Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B"),
                         Call(Op.CLEAR_JAM, "A", DOOR, place="handle_left")):
                if env.is_terminal():
                    break
                result = env.execute_skill(call)
                trace.append((result.outcome, result.post_state.canonical(),
                              result.post_state.rattle))
            return trace
        for seed in (0, 7, 123):
            with self.subTest(seed=seed):
                self.assertEqual(run(seed), run(seed))
        self.assertNotEqual({run(s)[0]["door"]["jammed"] for s in range(20)}, {True})


class TestTheTrueModelAgainstTheBackend(unittest.TestCase):
    """G-W3 criterion 1, second half: the seeded backend's frequencies agree with the tables."""

    def test_r2_agrees_with_the_backend_everywhere(self):
        pairs, under, impossible, outside, unexpected = _verdict(R2)
        self.assertEqual(len(pairs), 54)
        self.assertEqual(under, [])
        self.assertEqual(impossible, [])
        self.assertEqual(outside, [])
        self.assertEqual(unexpected, set())

    def test_r1_disagrees_exactly_at_the_two_goal_room_refusals(self):
        _, _, impossible, _, _ = _verdict(R1)
        self.assertEqual(
            sorted((state, action) for state, action, _, _ in impossible),
            [("at(A,goal) at(B,handle_left) open(door)", "Goto(A,handle_right)"),
             ("at(A,handle_right) at(B,goal) open(door)", "Goto(B,handle_left)")])


class TestTheTrueModelR2(unittest.TestCase):
    def test_its_tables_equal_the_reference_evaluator_on_every_row(self):
        """G-W3 criterion 1, first half, for the corrected model (the T4 gate check)."""
        from tests.test_t4_pomdp import TestTheCompiledTablesEqualTheReferenceEvaluator as Gate
        tables = Gate()._check(R2, PROBLEM)
        self.assertEqual((len(tables.states), len(tables.actions), len(tables.observations)),
                         (38, 14, 65))

    def test_r2_is_r1_plus_the_two_guards(self):
        def normalized(domain):
            data = json.loads(json.dumps(domain.canonical()))
            for record in [data] + data["skills"]:
                record.pop("provenance", None)
            data.pop("model_version")
            return data
        r1, r2 = normalized(R1), normalized(R2)
        goto1 = next(s for s in r1["skills"] if s["name"] == "Goto")
        goto2 = next(s for s in r2["skills"] if s["name"] == "Goto")
        guard = {"literal": {"name": "at", "args": ["agent", "goal"]}, "positive": False}
        for case in goto1["outcome_cases"][:2]:
            case["when"].append(guard)
        self.assertEqual(r1, r2)
        self.assertEqual(str(R2.model_version), "coopgrid-jam-po.r2")

    def test_the_committed_true_model_is_r2(self):
        doc = json.loads((ARTIFACTS / "true_model.json").read_text(encoding="utf-8"))
        self.assertEqual(DomainIR.from_canonical(doc["domain"]).digest(), R2.digest())
        self.assertEqual(ProblemIR.from_canonical(doc["problem"]), PROBLEM)


class TestTheCommittedArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def load(name):
            return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
        cls.tables = Tables.from_json(load("tables.json"))
        cls.mdp_tables = Tables.from_json(load("mdp_tables.json"))
        cls.pomdp = AlphaVectorPolicy.from_json(load("pomdp_policy.json"))
        cls.mdp = AlphaVectorPolicy.from_json(load("mdp_policy.json"))

    def test_the_python_artifacts_equal_their_regeneration(self):
        for name, text in t5_artifacts.python_artifacts().items():
            with self.subTest(artifact=name):
                self.assertEqual((ARTIFACTS / name).read_text(encoding="utf-8"), text)

    def test_the_tables_record_the_true_model(self):
        self.assertEqual(self.tables.model["domain_digest"], R2.digest())
        self.assertEqual(self.mdp_tables.model["relaxation"], "fully_observable")

    def test_both_policies_replay_without_julia(self):
        for policy, tables in ((self.pomdp, self.tables), (self.mdp, self.mdp_tables)):
            policy.check(tables)
            self.assertAlmostEqual(policy.value(initial_belief(tables)), policy.value_b0, places=9)

    def test_information_has_value(self):
        b0 = initial_belief(self.tables)
        self.assertGreater(self.mdp.value(b0), self.pomdp.value(b0))
        self.assertAlmostEqual(self.pomdp.value(b0), 1.362001304173912, places=9)
        self.assertAlmostEqual(self.mdp.value(b0), 1.4288527371247532, places=9)

    def test_the_policy_starts_by_walking_to_a_handle(self):
        first = self.tables.actions[self.pomdp.best_action(initial_belief(self.tables))]
        self.assertTrue(first.startswith("Goto("), first)


class TestTheTwinIsTheNominalRelaxation(unittest.TestCase):
    """The kit model's applicability and effects equal the IR's nominal outcomes, on every
    reachable literal state and every ground call (ADR T1, Consequences)."""

    def test_on_every_state_and_call(self):
        g = Grounding(R2, PROBLEM)
        ref = ReferenceModel(g)
        template = make_environment().reset()
        starts = {a.name: a.cell for a in template.agents}
        goal_cells = template.cells_of(GOAL)
        tables = compile_tables(R2, PROBLEM)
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
                                             ("jammed", ("door",)) in lits), template.places)

        checked = 0
        for s in literal.values():
            sym = MODEL.project(world(s))
            for a in g.actions:
                verdict = MODEL.applicable(sym, _call(a))
                with self.subTest(state=state_text(s), action=a.name):
                    self.assertEqual(isinstance(verdict, ValidatedCall), ref.applicable(s, a))
                    if ref.applicable(s, a):
                        nominal = ref.apply(s, a, g.skill_of(a).outcome_label)
                        self.assertEqual(MODEL.apply(sym, _call(a)), MODEL.project(world(nominal)))
                checked += 1
        self.assertEqual(checked, 19 * 14)      # r2 reaches one more state than r1


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to regenerate with Julia")
class TestJuliaRegeneratesTheArtifacts(unittest.TestCase):
    def test_all_five_artifacts_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = pathlib.Path(scratch)
            t5_artifacts.write(out, os.environ.get("MAAOS_JULIA_BIN", "julia"))
            for name in ("true_model.json", "tables.json", "mdp_tables.json",
                         "pomdp_policy.json", "mdp_policy.json"):
                with self.subTest(artifact=name):
                    self.assertEqual((out / name).read_bytes(), (ARTIFACTS / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
