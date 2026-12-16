"""Thesis phase T8, subtask S2: the policy audit (`pomdp/simulate.py`).

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 7.

- Tiny hand-built tables whose value is known by hand: the simulated mean equals it exactly
  (no variance) or within its standard error; rejected actions are never offered.
- Cross-check against the real loop (T7, seeds 0-1999): the committed true policy and QMDP
  simulated on the true tables earn what they earn through the loop.
- The committed true and untrained policies pass their audits; the audit fails a policy that
  lost its `Enter` vectors (planner failures) or only `Enter(B,door)`'s (a low mean).
- Determinism, the cap, the `policy.check` binding, the module name.
"""
from __future__ import annotations

import dataclasses
import math
import types
import unittest
from fractions import Fraction
from typing import Sequence, Tuple

from domains.cooperative_grid_wedge_po import (
    qmdp_policy,
    solved_policy,
    true_tables,
    untrained_policy,
    untrained_tables,
)
from pomdp import AlphaVectorPolicy, PolicyMismatch, Tables
from pomdp.compile import Row
from pomdp.simulate import SimulationResult, audit_policy, simulate_policy

F = Fraction
#: T7, real loop, seeds 0-1999 (`docs/thesis/THESIS_IMPLEMENTATION.md`, phase T7).
LOOP_TRUE, LOOP_QMDP, LOOP_SE = 1.3648, 1.2767, 0.0112


def tiny(T: Sequence[Sequence[Row]], R, *, states: Tuple[str, ...], actions: Tuple[str, ...],
         b0: Row, terminals: Tuple[int, ...], discount: Fraction = F(1, 2)) -> Tables:
    """Tables with one observation: the belief stays on what T says."""
    return Tables(model={"name": "tiny"}, states=states, actions=actions, observations=("o",),
                  T=tuple(tuple(rows) for rows in T),
                  Z=tuple(tuple(((0, F(1)),) for _ in states) for _ in actions),
                  R=tuple(tuple(row) for row in R), b0=b0, terminals=terminals,
                  discount=discount)


def policy_for(tables: Tables, alphas, alpha_actions, value_b0: float) -> AlphaVectorPolicy:
    return AlphaVectorPolicy(model=dict(tables.model), states=tables.states,
                             actions=tables.actions, observations=tables.observations,
                             alphas=tuple(tuple(map(float, a)) for a in alphas),
                             alpha_actions=tuple(alpha_actions), value_b0=value_b0,
                             solver={"name": "by hand"})


# A chain s0 -go-> s1 -go-> goal, reward 1 per call, discount 1/2: value 1 + 1/2 = 3/2.
CHAIN = tiny(
    T=[[((1, F(1)),), ((2, F(1)),), ((2, F(1)),)]],
    R=[[F(1)], [F(1)], [F(0)]],
    states=("s0", "s1", "goal"), actions=("go",), b0=((0, F(1)),), terminals=(2,))

# One state s0 and a goal: `go` reaches the goal with probability 1/2, else stays; reward 1,
# discount 1/2: V = 1 + 1/2 * 1/2 * V, so V = 4/3. `bad` is rejected in s0 (it leads to the
# no-op copy) and its vector is the higher one: it must never be offered.
STOCHASTIC = tiny(
    T=[[((0, F(1, 2)), (2, F(1, 2))), ((0, F(1, 2)), (2, F(1, 2))), ((3, F(1)),), ((3, F(1)),)],
       [((1, F(1)),), ((1, F(1)),), ((3, F(1)),), ((3, F(1)),)]],
    R=[[F(1), F(-1)], [F(1), F(-1)], [F(0), F(0)], [F(0), F(0)]],
    states=("s0", "s0 [no-op]", "goal", "goal [no-op]"), actions=("go", "bad"),
    b0=((0, F(1)),), terminals=(2, 3))
STOCHASTIC_POLICY = policy_for(STOCHASTIC, [(4 / 3, 4 / 3, 0, 0), (9, 9, 0, 0)], [0, 1], 4 / 3)


def without(policy: AlphaVectorPolicy, drop) -> AlphaVectorPolicy:
    keep = [i for i, a in enumerate(policy.alpha_actions) if not drop(policy.actions[a])]
    return dataclasses.replace(policy, alphas=tuple(policy.alphas[i] for i in keep),
                               alpha_actions=tuple(policy.alpha_actions[i] for i in keep))


# ── 8. tiny tables, known by hand ───────────────────────────────────────────────────────────
class TestTinyTables(unittest.TestCase):
    def test_a_deterministic_chain_earns_its_value_exactly(self):
        policy = policy_for(CHAIN, [(1.5, 1, 0)], [0], 1.5)
        result = simulate_policy(CHAIN, policy, episodes=50)
        self.assertEqual(result, SimulationResult(episodes=50, mean=1.5, standard_error=0.0,
                                                  planner_failures=0, capped=0))
        audit = audit_policy(CHAIN, policy, episodes=50)
        self.assertTrue(audit.passes)
        self.assertEqual(audit.difference, 0.0)

    def test_a_stochastic_case_within_its_standard_error(self):
        result = simulate_policy(STOCHASTIC, STOCHASTIC_POLICY, episodes=4000, seed=3)
        self.assertEqual(result.planner_failures, 0)
        self.assertGreater(result.standard_error, 0)
        self.assertLessEqual(abs(result.mean - 4 / 3), 3 * result.standard_error)
        self.assertTrue(audit_policy(STOCHASTIC, STOCHASTIC_POLICY, episodes=4000).passes)

    def test_rejected_actions_are_never_offered(self):
        only_bad = policy_for(STOCHASTIC, [(9, 9, 0, 0)], [1], 4 / 3)
        result = simulate_policy(STOCHASTIC, only_bad, episodes=10)
        self.assertEqual((result.planner_failures, result.mean), (10, 0.0))

    def test_a_wrong_value_fails_the_audit(self):
        too_high = audit_policy(STOCHASTIC, dataclasses.replace(STOCHASTIC_POLICY, value_b0=1.5))
        self.assertFalse(too_high.passes)
        self.assertLess(too_high.difference, 0)
        # upward: SARSOP's value_b0 is a lower bound; an unconverged solve earns more than it
        too_low = audit_policy(STOCHASTIC, dataclasses.replace(STOCHASTIC_POLICY, value_b0=1.0))
        self.assertFalse(too_low.passes)
        self.assertGreater(too_low.difference, 0)
        self.assertEqual(too_low.simulation.planner_failures, 0)


# ── 9. against the real loop ────────────────────────────────────────────────────────────────
class TestAgainstTheRealLoop(unittest.TestCase):
    def test_the_true_policy_and_qmdp_earn_their_loop_returns(self):
        """Measured (seed 0, 2000 episodes): true policy 1.3691 (SE 0.0114), QMDP 1.2578
        (SE 0.0108); the loop (T7, seeds 0-1999) 1.3648 and 1.2767, SE about 0.0112 each.
        Two independent means of 2000 episodes: the tolerance is 4 standard errors of their
        difference, 4 * sqrt(SE_sim^2 + 0.0112^2), about 0.063 (QMDP's gap is 1.2 of them)."""
        for planner, loop in ((solved_policy(), LOOP_TRUE), (qmdp_policy(), LOOP_QMDP)):
            result = simulate_policy(true_tables(), planner)
            with self.subTest(loop=loop):
                self.assertEqual(result.planner_failures, 0)
                tolerance = 4 * math.sqrt(result.standard_error ** 2 + LOOP_SE ** 2)
                self.assertLessEqual(abs(result.mean - loop), tolerance)
        self.assertGreater(simulate_policy(true_tables(), solved_policy()).mean,
                           simulate_policy(true_tables(), qmdp_policy()).mean)


# ── 10. the committed policies pass ─────────────────────────────────────────────────────────
class TestTheCommittedPoliciesPass(unittest.TestCase):
    def test_the_true_policy(self):
        """Measured: mean 1.3691, SE 0.0114, value_b0 1.3701, difference -0.0010."""
        audit = audit_policy(true_tables(), solved_policy())
        self.assertTrue(audit.passes)
        self.assertEqual(audit.simulation.planner_failures, 0)
        self.assertEqual(audit.value_b0, solved_policy().value_b0)
        self.assertAlmostEqual(audit.difference, audit.mean - audit.value_b0, places=12)

    def test_the_untrained_policy(self):
        """Measured: mean 1.3490, SE 0.0094, value_b0 1.3579, difference -0.0089."""
        audit = audit_policy(untrained_tables(), untrained_policy())
        self.assertTrue(audit.passes)
        self.assertEqual(audit.simulation.planner_failures, 0)


# ── 11. the audit can fail ──────────────────────────────────────────────────────────────────
class TestTheAuditCanFail(unittest.TestCase):
    def test_without_any_enter_vector(self):
        """Measured: 1993 of 2000 episodes end in a planner failure; mean -0.2850."""
        audit = audit_policy(true_tables(), without(solved_policy(),
                                                    lambda n: n.startswith("Enter(")))
        self.assertGreater(audit.simulation.planner_failures, 0)
        self.assertFalse(audit.passes)

    def test_without_the_enter_b_vectors(self):
        """Measured: no planner failure (other vectors stay allowed), B never enters, so
        all 2000 episodes run into the cap; mean -0.7890 against value_b0 1.3701."""
        audit = audit_policy(true_tables(), without(solved_policy(),
                                                    lambda n: n == "Enter(B,door)"))
        self.assertEqual(audit.simulation.planner_failures, 0)
        self.assertEqual(audit.simulation.capped, 2000)
        self.assertLess(audit.difference, -1)
        self.assertFalse(audit.passes)


# ── 12. determinism, the cap, the binding ───────────────────────────────────────────────────
class TestDeterminismTheCapAndTheBinding(unittest.TestCase):
    def test_a_seed_fixes_the_result(self):
        a = simulate_policy(true_tables(), qmdp_policy(), episodes=300, seed=5)
        self.assertEqual(a, simulate_policy(true_tables(), qmdp_policy(), episodes=300, seed=5))
        self.assertNotEqual(a, simulate_policy(true_tables(), qmdp_policy(), episodes=300, seed=6))

    def test_the_cap_is_counted(self):
        loop = tiny(T=[[((0, F(1)),), ((1, F(1)),)]], R=[[F(1)], [F(0)]],
                    states=("s0", "goal"), actions=("stay",), b0=((0, F(1)),), terminals=(1,))
        policy = policy_for(loop, [(2, 0)], [0], 2.0)
        result = simulate_policy(loop, policy, episodes=7, max_calls=5)
        self.assertEqual(result.capped, 7)
        self.assertEqual(result.mean, 1 + 0.5 + 0.25 + 0.125 + 0.0625)
        one_call = simulate_policy(STOCHASTIC, STOCHASTIC_POLICY, episodes=400, max_calls=1)
        self.assertGreater(one_call.capped, 0)
        self.assertLess(one_call.capped, 400)
        self.assertEqual(one_call.mean, 1.0)

    def test_a_policy_of_other_tables_is_refused(self):
        with self.assertRaises(PolicyMismatch):
            audit_policy(untrained_tables(), solved_policy())
        with self.assertRaises(ValueError):
            simulate_policy(CHAIN, STOCHASTIC_POLICY, episodes=1)


# ── 13. the module name ─────────────────────────────────────────────────────────────────────
class TestTheModuleName(unittest.TestCase):
    def test_pomdp_simulate_is_the_module(self):
        import pomdp
        import pomdp.simulate as module
        self.assertIsInstance(module, types.ModuleType)
        self.assertIs(pomdp.simulate, module)
        self.assertIs(module.simulate_policy, pomdp.simulate_policy)
        self.assertIs(module.audit_policy, pomdp.audit_policy)


if __name__ == "__main__":
    unittest.main()
