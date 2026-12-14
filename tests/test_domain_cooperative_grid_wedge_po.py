"""Domain `cooperative_grid_wedge_po` (thesis phase T7; written after the `cooperative_grid_po`
domain test).

The declared runtime is the POMDP one: it validates, and under the belief-aware policy it
reaches the goal with no discrepancy whether the door is free or jammed, inspecting from the
hall. The twin, assembled explicitly as the baseline, reaches its goal with a free door and
reports a jammed door — which the first pull wedges — as ExecutionDiscrepancies that halt
`symbolic_primary` and that `advisory_two_track` recovers from by shaking the door.

Offline and deterministic.
"""
from __future__ import annotations

import pathlib
import sys
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.assembly import assemble_loop                          # noqa: E402
from app.validation import Status, validate_domain               # noqa: E402
from runtime.loop import EpisodeOutcome                          # noqa: E402
from runtime.policies import BeliefAwarePolicy                   # noqa: E402
from shared.discrepancy import DiscrepancyKind                   # noqa: E402
from shared.orchestration_config import (                        # noqa: E402
    OrchestrationConfig,
    OrchestrationPolicy,
)
from domains.cooperative_grid_wedge_po import (                  # noqa: E402
    DOMAIN,
    twin_services,
    twin_track,
)
from domains.cooperative_grid_wedge_po.environment import make_environment   # noqa: E402

FREE_SEED, JAMMED_SEED = 0, 2


def _executed(episode):
    return [str(e.selected_call) for e in episode.history.entries if e.execution is not None]


class TestDomain(unittest.TestCase):
    def test_the_seeds_draw_what_the_tests_say(self):
        self.assertFalse(make_environment(seed=FREE_SEED).reset().door.jammed)
        self.assertTrue(make_environment(seed=JAMMED_SEED).reset().door.jammed)

    def test_validate_domain_passes(self):
        report = validate_domain(DOMAIN)
        self.assertTrue(report.ok, report.render())
        self.assertEqual([f.code for f in report.findings if f.status is Status.FAIL], [])

    @staticmethod
    def _twin(policy, seed):
        """The twin baseline: the declared package with the twin's services and track."""
        return assemble_loop(DOMAIN, config=OrchestrationConfig(policy=policy),
                             environment=make_environment(seed=seed),
                             domain=twin_services(), symbolic_track=twin_track()).run()

    def test_the_twin_reaches_the_goal_under_both_policies_when_the_door_is_free(self):
        for policy in OrchestrationPolicy:
            with self.subTest(policy=policy.value):
                episode = self._twin(policy, FREE_SEED)
                self.assertIs(episode.outcome, EpisodeOutcome.GOAL_REACHED, episode.reason)
                self.assertEqual(episode.discrepancies, ())
                self.assertEqual(_executed(episode), [
                    "Goto(A, handle_left)", "Goto(B, handle_right)", "CooperateOpen(A, door, B)",
                    "Enter(A, door)", "Enter(B, door)"])

    def test_a_jammed_door_is_an_execution_discrepancy_and_halts_symbolic_primary(self):
        episode = self._twin(OrchestrationPolicy.SYMBOLIC_PRIMARY, JAMMED_SEED)
        self.assertIs(episode.outcome, EpisodeOutcome.HALTED_REPEATED_FAILURE, episode.reason)
        # four, not three: the repeated-failure count is per (pre-state, call), and the first
        # pull changes the (privileged) pre-state by wedging the door; three more then halt
        self.assertEqual(len(episode.discrepancies), 4)
        for d in episode.discrepancies:
            self.assertIs(d.kind, DiscrepancyKind.EXECUTION_FAILURE_OF_APPLICABLE_SKILL)
            self.assertEqual(str(d.call), "CooperateOpen(A, door, B)")
        last = [e for e in episode.history.entries if e.execution is not None][-1]
        self.assertTrue(last.post_state.door.wedged)

    def test_advisory_recovery_shakes_the_door_and_reaches_the_goal(self):
        episode = self._twin(OrchestrationPolicy.ADVISORY_TWO_TRACK, JAMMED_SEED)
        self.assertIs(episode.outcome, EpisodeOutcome.GOAL_REACHED, episode.reason)
        executed = _executed(episode)
        self.assertIn("ClearJam(A, handle_left, door)", executed)
        self.assertNotIn("Inspect", " ".join(executed))
        self.assertEqual(executed[-3:], ["CooperateOpen(A, door, B)",
                                         "Enter(A, door)", "Enter(B, door)"])

    def test_the_declared_pomdp_runtime_inspects_and_reaches_the_goal(self):
        for seed in (FREE_SEED, JAMMED_SEED):
            with self.subTest(seed=seed):
                episode = assemble_loop(DOMAIN, policy=BeliefAwarePolicy(),
                                        environment=make_environment(seed=seed)).run()
                self.assertIs(episode.outcome, EpisodeOutcome.GOAL_REACHED, episode.reason)
                self.assertEqual(episode.discrepancies, ())
                executed = _executed(episode)
                self.assertIn("Inspect(B, door)", executed)
                self.assertEqual(executed[-2:], ["Enter(A, door)", "Enter(B, door)"])
                # the pull comes only after B left the hall, which it does after inspecting
                pull = executed.index("CooperateOpen(A, door, B)")
                self.assertLess(executed.index("Inspect(B, door)"), pull)
                if seed == JAMMED_SEED:
                    self.assertIn("ClearJam(A, handle_left, door)", executed[:pull])


if __name__ == "__main__":
    unittest.main()
