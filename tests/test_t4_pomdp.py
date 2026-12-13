"""Thesis phase T4: the `pomdp/` package (table compiler, reference evaluator, belief, replay).

Gate (docs/thesis/THESIS_IMPLEMENTATION.md, phase T4): the compiled tables equal the reference
evaluator on every row, and the committed Tiger policy replays without Julia. The ADR T1
"T4 adds" items are here too: identical compiled lists for two parameter values, policy replay
raising on a mismatch, and a hidden static literal treated as a state variable.

The opt-in class at the end regenerates the Julia artifacts (`MAAOS_JULIA=1`, with
`MAAOS_JULIA_BIN` naming the pinned Julia 1.10.13 binary); the default suite never runs Julia.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from collections import deque
from fractions import Fraction

from pomdp import (
    AlphaVectorPolicy,
    Grounding,
    ObservationOutsideModel,
    PolicyMismatch,
    ReferenceModel,
    Tables,
    check_dbn,
    compile_tables,
    dbn_view,
    initial_belief,
    update,
)
from pomdp.compile import NO_OP_SUFFIX, observation_text
from pomdp.ground import state_text
from shared.skill_ir import (
    ActionSignature,
    Bernoulli,
    BetaPrior,
    Deterministic,
    DomainIR,
    Effect,
    HiddenPrior,
    LiftedLiteral,
    ObjectDecl,
    Outcome,
    OutcomeCase,
    ParameterDecl,
    Predicate,
    PredicateDecl,
    ProblemIR,
    RewardModel,
    SkillIR,
)
from tests.fixture_ir_coopgrid_jam_po import DOMAIN, PROBLEM, PROVENANCE

_REPO = pathlib.Path(__file__).resolve().parents[1]
_ARTIFACTS = _REPO / "tests" / "pomdp_artifacts"
_LAMP = _REPO / "docs/thesis/spikes/g0_structure/example_lamp.json"
_CORPUS = _REPO / "docs/thesis/spikes/g0_dspy/corpus.json"
_TIGER_VALUE = 19.371368374429032          # julia/solve_tables.jl on the committed Tiger tables
_TABLES = compile_tables(DOMAIN, PROBLEM)


def _with_values(**values: Fraction) -> DomainIR:
    params = tuple(ParameterDecl(p.name, p.prior, values.get(p.name, p.value), p.note)
                   for p in DOMAIN.parameters)
    fields = {f: getattr(DOMAIN, f) for f in DomainIR.__dataclass_fields__}
    fields["parameters"] = params
    return DomainIR(**fields)


def _push_lite(extra_effects=()) -> tuple:
    """A BoxPush-PO-lite-shaped model with a hidden STATIC `heavy(box)`."""
    push = SkillIR(
        signature=ActionSignature("Push"), parameters=("agent", "box"),
        parameter_types=("agent", "box"), preconditions=(Predicate("near", ("agent", "box")),),
        negative_preconditions=(Predicate("delivered", ("box",)),),
        effects=(), provenance=PROVENANCE, outcome_label="moved",
        outcomes=(Outcome("moved", (Effect(Predicate("delivered", ("box",))),) + extra_effects),
                  Outcome("stuck")),
        outcome_cases=(
            OutcomeCase((LiftedLiteral(Predicate("heavy", ("box",))),), Deterministic("stuck")),
            OutcomeCase((), Bernoulli(Fraction(9, 10), "moved", "stuck")),
        ),
    )
    domain = DomainIR(
        name="box-push-po-lite-shape", model_version=PROVENANCE.model_version,
        types=("agent", "box"),
        constants=(ObjectDecl("a0", "agent"), ObjectDecl("b0", "box"), ObjectDecl("b1", "box")),
        parameters=(ParameterDecl("heavy_prior", BetaPrior(1, 1), Fraction(1, 3)),),
        predicates=(PredicateDecl("near", ("agent", "box"), fluent=False),
                    PredicateDecl("delivered", ("box",)),
                    PredicateDecl("heavy", ("box",), fluent=False, observable=False)),
        skills=(push,), provenance=PROVENANCE,
    )
    problem = ProblemIR(
        name="deliver-both", domain=domain.name,
        init=(Predicate("near", ("a0", "b0")), Predicate("near", ("a0", "b1"))),
        hidden_prior=(HiddenPrior(Predicate("heavy", ("b0",)), "heavy_prior"),
                      HiddenPrior(Predicate("heavy", ("b1",)), Fraction(1, 2))),
        goal=(Predicate("delivered", ("b0",)), Predicate("delivered", ("b1",))),
        rewards=RewardModel(step=Fraction(-1, 10), goal=Fraction(1)),
        discount=Fraction(9, 10),
    )
    return domain, problem


def _models():
    yield "cooperative-grid-jam-po", DOMAIN, PROBLEM
    lamp = json.loads(_LAMP.read_text(encoding="utf-8"))
    yield "lamp", DomainIR.from_canonical(lamp["domain"]), ProblemIR.from_canonical(lamp["problem"])
    yield "box-push-po-lite-shape", *_push_lite()
    for item in json.loads(_CORPUS.read_text(encoding="utf-8")):
        model = item["model"]
        yield (item["id"], DomainIR.from_canonical(model["domain"]),
               ProblemIR.from_canonical(model["problem"]))


def _base(name: str) -> str:
    return name[: -len(NO_OP_SUFFIX)] if name.endswith(NO_OP_SUFFIX) else name


class TestTheCompiledTablesEqualTheReferenceEvaluator(unittest.TestCase):
    """THE T4 GATE: for every compiled state and action, the joint distribution of
    (next literal state, observation) and the reward equal the slow evaluator's exactly."""

    def _check(self, domain, problem):
        tables = compile_tables(domain, problem)
        g = Grounding(domain, problem)
        ref = ReferenceModel(g)
        channels = [c.name for c in domain.observation_channels]
        literal = {state_text(s): s for s, _ in g.initial_support()}
        queue = deque(literal.values())
        while queue:
            s = queue.popleft()
            for a in g.actions:
                for (sp, _), _p in ref.step(s, a).items():
                    if state_text(sp) not in literal:
                        literal[state_text(sp)] = sp
                        queue.append(sp)
        self.assertEqual({_base(n) for n in tables.states}, set(literal))
        self.assertEqual(tables.actions, tuple(a.name for a in g.actions))
        for i, name in enumerate(tables.states):
            s = literal[_base(name)]
            for ai, a in enumerate(g.actions):
                joint: dict = {}
                for j, p in tables.T[ai][i]:
                    target = tables.states[j]
                    self.assertEqual(target.endswith(NO_OP_SUFFIX),
                                     g.is_goal(s) or not ref.applicable(s, a))
                    for o, q in tables.Z[ai][j]:
                        key = (_base(target), tables.observations[o])
                        joint[key] = joint.get(key, Fraction(0)) + p * q
                expected = {(state_text(sp), observation_text(vis, syms, channels)): p
                            for (sp, (vis, syms)), p in ref.step(s, a).items()}
                if joint != expected:
                    self.fail(f"{domain.name}: row ({name}, {a.name}) differs")
                self.assertEqual(tables.R[i][ai], ref.reward(s, a))
        self.assertEqual({tables.states[i]: p for i, p in tables.b0},
                         {state_text(s): p for s, p in g.initial_support()})
        self.assertEqual({tables.states[i] for i in tables.terminals},
                         {n for n in tables.states if g.is_goal(literal[_base(n)])})
        return tables

    def test_every_row_of_every_model(self):
        count = 0
        for label, domain, problem in _models():
            with self.subTest(model=label):
                self._check(domain, problem)
                count += 1
        self.assertEqual(count, 43)       # CoopGrid, lamp, the PO-lite shape, 40 corpus models

    def test_every_row_is_exactly_normalized(self):
        for rows in _TABLES.T + _TABLES.Z:
            for row in rows:
                self.assertEqual(sum(p for _, p in row), 1)
        self.assertEqual(sum(p for _, p in _TABLES.b0), 1)


class TestTheCoopGridTables(unittest.TestCase):
    def test_sizes_and_ground_actions(self):
        self.assertEqual(len(_TABLES.states), 36)          # 18 literal states x the no-op bit
        self.assertEqual(len(_TABLES.actions), 14)
        names = set(_TABLES.actions)
        # dropped by a failing STATIC precondition: handle(goal) is false
        self.assertNotIn("Goto(A,goal)", names)
        self.assertNotIn("ClearJam(A,goal,door)", names)
        # kept although never applicable: inapplicability depends on the state, not the IR
        self.assertIn("CooperateOpen(A,door,A)", names)
        self.assertEqual(sum(a.startswith("Goto") for a in names), 4)
        self.assertEqual(sum(a.startswith("ClearJam") for a in names), 4)
        self.assertEqual(sum(a.startswith("CooperateOpen") for a in names), 4)

    def test_the_no_op_bit_resolves_the_rejected_call_conflict(self):
        """`Goto(A, handle_left)` into `at(A,handle_left) jammed(door)`: 'ok' when A walked
        there, all defaults when the call was rejected because A was already there."""
        a = _TABLES.actions.index("Goto(A,handle_left)")
        executed = _TABLES.states.index("at(A,handle_left) jammed(door)")
        no_op = _TABLES.states.index("at(A,handle_left) jammed(door)" + NO_OP_SUFFIX)
        heard = {_TABLES.observations[o] for o, _ in _TABLES.Z[a][executed]}
        self.assertEqual(heard, {"at(A,handle_left) | status=ok rattle=none"})
        heard = {_TABLES.observations[o] for o, _ in _TABLES.Z[a][no_op]}
        self.assertEqual(heard, {"at(A,handle_left) | status=none rattle=none"})

    def test_transitions_and_rewards_ignore_the_bit(self):
        for i, name in enumerate(_TABLES.states):
            if name.endswith(NO_OP_SUFFIX):
                twin = _TABLES.states.index(_base(name))
                for ai in range(len(_TABLES.actions)):
                    self.assertEqual(_TABLES.T[ai][i], _TABLES.T[ai][twin])
                self.assertEqual(_TABLES.R[i], _TABLES.R[twin])

    def test_the_initial_belief_is_the_jam_prior_on_executed_states(self):
        b0 = {_TABLES.states[i]: p for i, p in _TABLES.b0}
        self.assertEqual(b0, {"{}": Fraction(1, 2), "jammed(door)": Fraction(1, 2)})

    def test_rewards_fold_the_goal_arrival(self):
        def r(state, action):
            return _TABLES.R[_TABLES.states.index(state)][_TABLES.actions.index(action)]
        last = "at(A,goal) at(B,handle_right) open(door)"
        self.assertEqual(r(last, "Enter(B,door)"), Fraction(-1, 50) + 2)
        self.assertEqual(r("at(A,handle_left)", "ClearJam(A,handle_left,door)"),
                         Fraction(-1, 50) - Fraction(1, 20))
        self.assertEqual(r("{}", "Enter(A,door)"), Fraction(-1, 50))        # rejected
        self.assertEqual(r("at(A,goal) at(B,goal) open(door)", "Enter(A,door)"), 0)

    def test_goal_states_are_terminal_and_absorbing(self):
        goal = _TABLES.states.index("at(A,goal) at(B,goal) open(door)")
        self.assertIn(goal, _TABLES.terminals)
        sink = _TABLES.states.index("at(A,goal) at(B,goal) open(door)" + NO_OP_SUFFIX)
        for ai in range(len(_TABLES.actions)):
            self.assertEqual(_TABLES.T[ai][goal], ((sink, Fraction(1)),))

    def test_indices_do_not_depend_on_parameter_values(self):
        other = compile_tables(_with_values(jam_prior=Fraction(1, 5), pull_success=Fraction(1, 3),
                                            shake_success=Fraction(1, 9),
                                            rattle_accuracy=Fraction(3, 5)), PROBLEM)
        self.assertEqual((other.states, other.actions, other.observations),
                         (_TABLES.states, _TABLES.actions, _TABLES.observations))
        self.assertNotEqual(other.T, _TABLES.T)
        self.assertNotEqual(other.model["domain_digest"], _TABLES.model["domain_digest"])

    def test_the_tables_record_the_ir_that_produced_them(self):
        self.assertEqual(_TABLES.model["domain_digest"], DOMAIN.digest())
        self.assertEqual(_TABLES.model["problem"], "both-reach-goal")


class TestAHiddenStaticLiteralIsAStateVariable(unittest.TestCase):
    def test_it_splits_the_states_and_never_changes(self):
        tables = compile_tables(*_push_lite())
        with_heavy = [n for n in tables.states if "heavy(b0)" in n]
        self.assertTrue(with_heavy)
        self.assertTrue([n for n in tables.states if "heavy(b0)" not in n])
        for rows in tables.T:
            for s, row in enumerate(rows):
                for sp, _ in row:
                    for box in ("b0", "b1"):
                        self.assertEqual(f"heavy({box})" in tables.states[s],
                                         f"heavy({box})" in tables.states[sp])
        b0 = {tables.states[i]: p for i, p in tables.b0}
        self.assertEqual(b0["heavy(b0) heavy(b1)"], Fraction(1, 6))


class TestTheDbnView(unittest.TestCase):
    def test_the_clear_jam_view(self):
        view = {v.skill: v for v in dbn_view(DOMAIN)}["ClearJam"]
        self.assertIn("jammed(door)", view.outcome_parents)
        self.assertIn("not open(door)", view.outcome_parents)
        self.assertEqual(view.children, ("jammed",))
        self.assertEqual(dict(view.observation_parents), {"status": (), "rattle": ("jammed(door)",)})
        self.assertIn("agent = A", {v.skill: v for v in dbn_view(DOMAIN)}["Goto"].outcome_parents)

    def test_the_true_model_passes_and_a_contradictory_outcome_fails(self):
        check_dbn(DOMAIN)
        domain, problem = _push_lite(extra_effects=(
            Effect(Predicate("delivered", ("box",)), positive=False),))
        with self.assertRaises(ValueError):
            check_dbn(domain)


class TestTheBeliefUpdateIsExact(unittest.TestCase):
    def _step(self, belief, action, observation):
        return update(_TABLES, belief, _TABLES.actions.index(action),
                      _TABLES.observations.index(observation))

    def _jam(self, belief):
        return sum(w for s, w in enumerate(belief) if "jammed" in _TABLES.states[s])

    def test_a_failed_pull_then_a_free_rattle(self):
        b = initial_belief(_TABLES)
        b = self._step(b, "Goto(B,handle_right)", "at(B,handle_right) | status=ok rattle=none")
        b = self._step(b, "Goto(A,handle_left)",
                       "at(A,handle_left) at(B,handle_right) | status=ok rattle=none")
        self.assertEqual(self._jam(b), Fraction(1, 2))
        b = self._step(b, "CooperateOpen(A,door,B)",
                       "at(A,handle_left) at(B,handle_right) | status=fail rattle=none")
        self.assertEqual(self._jam(b), Fraction(10, 11))     # (1/2) / (1/2 + 1/2 * 1/10)
        b = self._step(b, "ClearJam(A,handle_left,door)",
                       "at(A,handle_left) at(B,handle_right) | status=ok rattle=rattle_free")
        # jammed after the shake 3/11, free 8/11; rattle_free has likelihood 3/20 vs 17/20
        self.assertEqual(self._jam(b), Fraction(9, 145))
        self.assertEqual(sum(b), 1)

    def test_an_impossible_observation_raises(self):
        b = initial_belief(_TABLES)
        with self.assertRaises(ObservationOutsideModel):
            self._step(b, "Goto(B,handle_right)", "at(B,handle_right) | status=fail rattle=none")


class TestTheTablesJsonForm(unittest.TestCase):
    def test_serialization_is_byte_stable(self):
        self.assertEqual(compile_tables(DOMAIN, PROBLEM).dumps(), _TABLES.dumps())

    def test_reading_it_back_gives_the_same_tables_in_floats(self):
        again = Tables.from_json(json.loads(_TABLES.dumps()))
        self.assertEqual((again.states, again.actions, again.observations, again.terminals),
                         (_TABLES.states, _TABLES.actions, _TABLES.observations,
                          _TABLES.terminals))
        for mine, theirs in ((_TABLES.T, again.T), (_TABLES.Z, again.Z)):
            for rows_m, rows_t in zip(mine, theirs):
                for row_m, row_t in zip(rows_m, rows_t):
                    self.assertEqual([(i, float(p)) for i, p in row_m], list(row_t))
        self.assertEqual(again.model, _TABLES.model)


class TestTheCommittedTigerPolicyReplaysWithoutJulia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = Tables.from_json(json.loads(
            (_ARTIFACTS / "tiger.tables.json").read_text(encoding="utf-8")))
        cls.policy = AlphaVectorPolicy.from_json(json.loads(
            (_ARTIFACTS / "tiger.policy.json").read_text(encoding="utf-8")))

    def test_the_policy_belongs_to_the_tables(self):
        self.policy.check(self.tables)

    def test_the_known_tiger_value_and_first_action(self):
        b0 = initial_belief(self.tables)
        self.assertAlmostEqual(self.policy.value(b0), 19.371368, places=6)   # the T2 value
        self.assertAlmostEqual(self.policy.value(b0), _TIGER_VALUE, places=9)
        self.assertAlmostEqual(self.policy.value_b0, _TIGER_VALUE, places=9)
        self.assertEqual(self.tables.actions[self.policy.best_action(b0)], "listen")

    def test_two_left_growls_send_it_to_the_right_door(self):
        listen = self.tables.actions.index("listen")
        left = self.tables.observations.index("hear_left")
        b = initial_belief(self.tables)
        b = update(self.tables, b, listen, left)
        self.assertAlmostEqual(b[0], 0.85)
        self.assertEqual(self.tables.actions[self.policy.best_action(b)], "listen")
        b = update(self.tables, b, listen, left)
        self.assertEqual(self.tables.actions[self.policy.best_action(b)], "open_right")
        self.assertEqual(self.tables.actions[self.policy.best_action(b, allowed={listen})],
                         "listen")

    def test_a_policy_for_other_tables_is_refused(self):
        renamed = Tables(**{**self.tables.__dict__, "states": ("left", "right")})
        with self.assertRaises(PolicyMismatch):
            self.policy.check(renamed)
        other_model = Tables(**{**self.tables.__dict__, "model": {"source": "elsewhere"}})
        with self.assertRaises(PolicyMismatch):
            self.policy.check(other_model)
        with self.assertRaises(PolicyMismatch):
            self.policy.check(_TABLES)


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to regenerate with Julia")
class TestJuliaRegeneratesTheArtifacts(unittest.TestCase):
    def _julia(self, script, *args):
        binary = os.environ.get("MAAOS_JULIA_BIN", "julia")
        subprocess.run([binary, "--project=julia", f"julia/{script}", *args], cwd=_REPO,
                       check=True, capture_output=True, text=True, timeout=1800)

    def test_the_tiger_artifacts_are_reproduced_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as scratch:
            tables = pathlib.Path(scratch, "tiger.tables.json")
            policy = pathlib.Path(scratch, "tiger.policy.json")
            self._julia("export_tiger.jl", str(tables))
            self._julia("solve_tables.jl", str(tables), str(policy))
            for path in (tables, policy):
                self.assertEqual(path.read_bytes(), (_ARTIFACTS / path.name).read_bytes())

    def test_the_coopgrid_tables_solve_and_replay(self):
        with tempfile.TemporaryDirectory() as scratch:
            tables_path = pathlib.Path(scratch, "coopgrid.tables.json")
            policy_path = pathlib.Path(scratch, "coopgrid.policy.json")
            tables_path.write_text(_TABLES.dumps(), encoding="utf-8")
            self._julia("solve_tables.jl", str(tables_path), str(policy_path))
            policy = AlphaVectorPolicy.from_json(json.loads(policy_path.read_text()))
            policy.check(_TABLES)
            self.assertAlmostEqual(policy.value(initial_belief(_TABLES)), policy.value_b0,
                                   places=9)


if __name__ == "__main__":
    unittest.main()
