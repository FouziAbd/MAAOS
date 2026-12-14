"""Phase T6: the loop's opt-in observation path and the belief-aware policy, on domains that are
not the thesis domain (ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`).

- A V1 track (`ProjectionTrack`, BoxPush's `ExactSymbolicBelief`) never opts in: the loop never
  calls `env.observe()` and never probes the services for `monitor_observation`, and the trace is
  unchanged entry by entry.
- An `ObservingTrack` gets `env.observe()` once after every completed attempt, after `sync` and
  `record_outcome`; with an `ObservationMonitor` the loop monitors that observation instead of
  calling `monitor`. Raises on this path are typed faults on the completed attempt's entry, and
  case (a) feeds the observation too.
- An observing track is refused together with `halt_on_infrastructure_fault=False`: a fault that
  loses an observation must end the episode, or the next cycle would report the gap as an
  execution discrepancy. V1 tracks keep continue mode.
- `BeliefAwarePolicy` is the plan-head routing without the repeated-failure escape; it is
  injected, not registered.

Offline and deterministic (the lamp fixture and the BoxPush adapter).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_ENV_DIR = os.path.join(_REPO_ROOT, "functional_layer", "custom_env", "box_push", "env")
for _p in (str(_REPO_ROOT), _ENV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from box_push_v1_adapter import BoxPushV1Adapter                        # noqa: E402

from app.assembly import assemble_loop                                 # noqa: E402
from app.box_push_v1 import build_loop, compose                        # noqa: E402
from domain.box_push_v1 import TASK_DELIVER_BOTH                       # noqa: E402
from kit import DerivedDomainServices, ProjectionTrack                 # noqa: E402
from runtime.loop import EpisodeOutcome                                # noqa: E402
from runtime.policies import (                                         # noqa: E402
    POLICY_FACTORIES,
    AdvisoryTwoTrackPolicy,
    BeliefAwarePolicy,
    SymbolicPrimaryPolicy,
)
from shared.contracts import (                                         # noqa: E402
    DomainServices,
    Execute,
    Halt,
    ObservationMonitor,
    ObservingTrack,
    OrchestrationContext,
    PreliminaryContext,
    SymbolicTrack,
    TrackRequest,
)
from shared.discrepancy import DiscrepancyKind, ExecutionDiscrepancy   # noqa: E402
from shared.faults import FaultKind, InfrastructureFault, InfrastructureFaultError  # noqa: E402
from shared.orchestration_config import (                              # noqa: E402
    OrchestrationConfig,
    OrchestrationPolicy,
)
from shared.planner_result import NoPlan, PlanFound                    # noqa: E402
from tests.fixture_lamp import DOMAIN as LAMP                          # noqa: E402
from tests.fixture_lamp.model import MODEL as LAMP_MODEL               # noqa: E402
from tests.fixture_lamp.types import Call as LampCall                  # noqa: E402
from tests.fixture_lamp.types import Op as LampOp                      # noqa: E402

ADVISORY = OrchestrationConfig(policy=OrchestrationPolicy.ADVISORY_TWO_TRACK)
PRIMARY = OrchestrationConfig(policy=OrchestrationPolicy.SYMBOLIC_PRIMARY)


# ── fixtures ──────────────────────────────────────────────────────────────────────────────
class _RecordingEnv:
    """Delegates to an environment and records the order of `execute_skill` and `observe`."""

    def __init__(self, inner, events, *, observe_raises=None):
        self._inner = inner
        self.events = events
        self._observe_raises = observe_raises

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def execute_skill(self, call):
        self.events.append(("execute", str(call)))
        return self._inner.execute_skill(call)

    def observe(self):
        self.events.append(("observe",))
        if self._observe_raises is not None:
            raise self._observe_raises
        return self._inner.observe()


class _ObservingTrack(ProjectionTrack):
    """The kit's projection track plus `record_observation` (opts in to the T6 path)."""

    def __init__(self, project, events, *, raises=None):
        super().__init__(project)
        self.events = events
        self.observations = []
        self._raises = raises

    def record_outcome(self, result, /):
        self.events.append(("record_outcome", str(result.call)))
        super().record_outcome(result)

    def record_observation(self, call, outcome, observation, /):
        self.events.append(("record_observation", str(call)))
        if self._raises is not None:
            raise self._raises
        self.observations.append((call, outcome, observation))


class _ObservationMonitorServices(DerivedDomainServices):
    """The kit's services plus `monitor_observation`, recording which monitor ran."""

    def __init__(self, model, events, *, flag_failures=True, raises=None):
        super().__init__(model, apply_world=model.apply_world)
        self.events = events
        self._flag_failures = flag_failures
        self._raises = raises
        self.seen = []

    def monitor(self, pre_symbolic, result, /):
        self.events.append(("monitor", str(result.call)))
        return super().monitor(pre_symbolic, result)

    def monitor_observation(self, pre_symbolic, call, outcome, observation, /):
        self.events.append(("monitor_observation", str(call)))
        if self._raises is not None:
            raise self._raises
        self.seen.append((pre_symbolic, call, outcome, observation))
        if self._flag_failures and str(call) == "TurnOn(l2)" and outcome.value != "success":
            return (ExecutionDiscrepancy(kind=DiscrepancyKind.UNEXPECTED_OUTCOME, call=call,
                                         message="test: observed a failure"),)
        return ()


class _StrictServices:
    """Refuses any attribute outside the DomainServices contract (the R4/R5 proxy shape)."""
    CONTRACT = ("model_version", "plan", "ground", "evaluate", "predict", "monitor")

    def __init__(self, inner):
        self._inner = inner

    @property
    def model_version(self):
        return self._inner.model_version

    def __getattr__(self, name):
        if name not in self.CONTRACT:
            raise AssertionError(f"the loop probed the services for {name!r}")
        return getattr(self._inner, name)


def _lamp(policy_config, *, events=None, env=None, track=None, services=None, policy=None,
          budget=None):
    events = [] if events is None else events
    config = policy_config if budget is None else OrchestrationConfig(
        policy=policy_config.policy, executive_step_budget=budget)
    return assemble_loop(
        LAMP, config=config, policy=policy,
        environment=env if env is not None else _RecordingEnv(LAMP.environment(), events),
        domain=services, symbolic_track=track,
    )


def _executed(episode):
    return [str(e.selected_call) for e in episode.history.entries if e.execution is not None]


def _canonical(episode):
    return [json.dumps(e.canonical(), sort_keys=True) for e in episode.history.entries]


# ── V1 tracks never take the path ─────────────────────────────────────────────────────────
class TestV1TracksNeverObserve(unittest.TestCase):
    def test_the_v1_tracks_and_services_implement_neither_protocol(self):
        self.assertNotIsInstance(ProjectionTrack(LAMP_MODEL.project), ObservingTrack)
        self.assertNotIsInstance(DerivedDomainServices(LAMP_MODEL), ObservationMonitor)
        boxpush = compose(TASK_DELIVER_BOTH)                 # ExactSymbolicBelief + its services
        self.assertNotIsInstance(boxpush.symbolic_track, ObservingTrack)
        self.assertNotIsInstance(boxpush.domain, ObservationMonitor)

    def test_a_lamp_loop_never_calls_observe_and_its_trace_is_unchanged(self):
        for config in (PRIMARY, ADVISORY):
            with self.subTest(policy=config.policy.value):
                events = []
                recorded = _lamp(config, events=events).run()
                plain = assemble_loop(LAMP, config=config).run()
                self.assertNotIn(("observe",), events)
                self.assertEqual(_canonical(recorded), _canonical(plain))

    def test_a_v1_loop_never_probes_its_services_for_the_observation_monitor(self):
        # an ObservationMonitor that is NOT behind an observing track is never consulted ...
        events = []
        services = _ObservationMonitorServices(LAMP_MODEL, events)
        episode = _lamp(ADVISORY, events=events, services=services).run()
        self.assertIs(episode.outcome, EpisodeOutcome.GOAL_REACHED, episode.reason)
        self.assertFalse([e for e in events if e[0] == "monitor_observation"])
        self.assertTrue([e for e in events if e[0] == "monitor"])
        # ... and services that refuse any non-contract attribute are never asked for one
        strict = _StrictServices(DerivedDomainServices(LAMP_MODEL, apply_world=LAMP_MODEL.apply_world))
        self.assertIs(_lamp(ADVISORY, services=strict).run().outcome, EpisodeOutcome.GOAL_REACHED)

    def test_the_boxpush_loop_never_calls_observe(self):
        for config in (PRIMARY, ADVISORY):
            with self.subTest(policy=config.policy.value):
                events = []
                loop = build_loop(_RecordingEnv(BoxPushV1Adapter(), events), TASK_DELIVER_BOTH,
                                  config)
                loop.run()
                self.assertTrue([e for e in events if e[0] == "execute"])
                self.assertNotIn(("observe",), events)


# ── the opt-in path ───────────────────────────────────────────────────────────────────────
class TestTheObservationPath(unittest.TestCase):
    def test_one_observation_per_completed_attempt_after_sync_and_record_outcome(self):
        events = []
        track = _ObservingTrack(LAMP_MODEL.project, events)
        episode = _lamp(ADVISORY, events=events, track=track).run()
        self.assertIs(episode.outcome, EpisodeOutcome.GOAL_REACHED, episode.reason)
        executed = _executed(episode)
        self.assertEqual(len(track.observations), len(executed))
        self.assertEqual([str(c) for c, _, _ in track.observations], executed)
        # per attempt: execute -> record_outcome -> observe -> record_observation
        flow = [e for e in events if e[0] in ("execute", "record_outcome", "observe",
                                              "record_observation")]
        expected = []
        for call in executed:
            expected += [("execute", call), ("record_outcome", call), ("observe",),
                         ("record_observation", call)]
        self.assertEqual(flow, expected)
        # the observation is the environment's public channel after the attempt
        entries = [e for e in episode.history.entries if e.execution is not None]
        for (call, outcome, observation), entry in zip(track.observations, entries):
            self.assertIs(outcome, entry.execution.outcome)
            self.assertEqual(observation, entry.post_state.canonical())

    def test_without_an_observation_monitor_the_v1_monitor_still_runs(self):
        events = []
        track = _ObservingTrack(LAMP_MODEL.project, events)
        episode = _lamp(PRIMARY, events=events, track=track).run()
        self.assertIs(episode.outcome, EpisodeOutcome.HALTED_REPEATED_FAILURE, episode.reason)
        self.assertEqual([d.kind for d in episode.discrepancies],
                         [DiscrepancyKind.EXECUTION_FAILURE_OF_APPLICABLE_SKILL] * 3)

    def test_the_observation_monitor_replaces_monitor(self):
        events = []
        track = _ObservingTrack(LAMP_MODEL.project, events)
        services = _ObservationMonitorServices(LAMP_MODEL, events)
        episode = _lamp(PRIMARY, events=events, track=track, services=services).run()
        self.assertFalse([e for e in events if e[0] == "monitor"])
        self.assertEqual(len(services.seen), len(_executed(episode)))
        for (pre, call, outcome, observation), recorded in zip(services.seen, track.observations):
            self.assertEqual((call, outcome, observation), recorded)
        # its discrepancies are the episode's, and the frozen rule still halts on repeats
        self.assertIs(episode.outcome, EpisodeOutcome.HALTED_REPEATED_FAILURE, episode.reason)
        self.assertEqual([d.kind for d in episode.discrepancies],
                         [DiscrepancyKind.UNEXPECTED_OUTCOME] * 3)
        on_entries = [d for e in episode.history.entries for d in e.discrepancies]
        self.assertEqual(on_entries, list(episode.discrepancies))

    def test_the_monitor_sees_the_symbolic_state_the_attempt_was_chosen_under(self):
        events = []
        track = _ObservingTrack(LAMP_MODEL.project, events)
        services = _ObservationMonitorServices(LAMP_MODEL, events, flag_failures=False)
        episode = _lamp(ADVISORY, events=events, track=track, services=services).run()
        entries = [e for e in episode.history.entries if e.execution is not None]
        for (pre, _, _, _), entry in zip(services.seen, entries):
            self.assertEqual(pre, LAMP_MODEL.project(entry.pre_state))

    def _completed_with_fault(self, episode, kind):
        self.assertIs(episode.outcome, EpisodeOutcome.FAULTED, episode.reason)
        last = episode.history.entries[-1]
        self.assertIsNotNone(last.execution)               # the attempt stays first-class
        self.assertEqual([f.kind for f in last.faults], [kind])
        self.assertEqual(episode.discrepancies, ())         # the monitor was skipped
        return last

    def test_an_observe_raise_is_a_backend_api_exception_on_the_completed_entry(self):
        events = []
        env = _RecordingEnv(LAMP.environment(), events, observe_raises=RuntimeError("sensor down"))
        services = _ObservationMonitorServices(LAMP_MODEL, events)
        episode = _lamp(ADVISORY, events=events, env=env, services=services,
                        track=_ObservingTrack(LAMP_MODEL.project, events)).run()
        last = self._completed_with_fault(episode, FaultKind.BACKEND_API_EXCEPTION)
        self.assertIn("sensor down", last.faults[0].message)
        self.assertFalse([e for e in events if e[0] in ("monitor", "monitor_observation")])

    def test_a_typed_fault_from_observe_passes_through_unchanged(self):
        events = []
        fault = InfrastructureFault(kind=FaultKind.MALFORMED_BACKEND_RESULT, message="bad frame")
        env = _RecordingEnv(LAMP.environment(), events, observe_raises=InfrastructureFaultError(fault))
        episode = _lamp(ADVISORY, events=events, env=env,
                        track=_ObservingTrack(LAMP_MODEL.project, events)).run()
        last = self._completed_with_fault(episode, FaultKind.MALFORMED_BACKEND_RESULT)
        self.assertIs(last.faults[0], fault)

    def test_a_track_raise_is_a_protocol_failure_on_the_completed_entry(self):
        events = []
        track = _ObservingTrack(LAMP_MODEL.project, events, raises=ValueError("cannot read it"))
        episode = _lamp(ADVISORY, events=events, track=track).run()
        last = self._completed_with_fault(episode, FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE)
        self.assertIn("cannot read it", last.faults[0].message)

    def test_an_observation_monitor_value_error_is_the_established_monitor_fault(self):
        events = []
        services = _ObservationMonitorServices(LAMP_MODEL, events, raises=ValueError("miswired"))
        episode = _lamp(ADVISORY, events=events, services=services,
                        track=_ObservingTrack(LAMP_MODEL.project, events)).run()
        self.assertIs(episode.outcome, EpisodeOutcome.FAULTED, episode.reason)
        last = episode.history.entries[-1]
        self.assertEqual([f.kind for f in last.faults], [FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE])
        self.assertIn("miswired", last.faults[0].message)

    def test_case_a_feeds_the_observation_and_keeps_the_primary_fault(self):
        events = []

        class _CaseAEnv(_RecordingEnv):
            raised = False

            def execute_skill(self, call):
                result = super().execute_skill(call)
                if not self.raised:
                    self.raised = True
                    raise InfrastructureFaultError(InfrastructureFault(
                        kind=FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE,
                        message="completed, then faulted"), result=result)
                return result

        track = _ObservingTrack(LAMP_MODEL.project, events)
        episode = _lamp(ADVISORY, events=events, env=_CaseAEnv(LAMP.environment(), events),
                        track=track).run()
        self.assertIs(episode.outcome, EpisodeOutcome.FAULTED, episode.reason)
        self.assertEqual(len(track.observations), 1)
        last = episode.history.entries[-1]
        self.assertIsNotNone(last.execution)
        self.assertEqual([f.message for f in last.faults], ["completed, then faulted"])


# ── continue mode ─────────────────────────────────────────────────────────────────────────
class TestContinueModeNeedsEveryObservation(unittest.TestCase):
    CONTINUE = OrchestrationConfig(policy=OrchestrationPolicy.ADVISORY_TWO_TRACK,
                                   halt_on_infrastructure_fault=False)

    def test_an_observing_track_is_refused_in_continue_mode(self):
        with self.assertRaises(ValueError) as raised:
            _lamp(self.CONTINUE, track=_ObservingTrack(LAMP_MODEL.project, []))
        self.assertIn("halt_on_infrastructure_fault=True", str(raised.exception))

    def test_a_v1_track_keeps_continue_mode(self):
        # the same one-off observe() failure cannot matter: a V1 loop never calls observe()
        events = []
        env = _RecordingEnv(LAMP.environment(), events, observe_raises=RuntimeError("sensor down"))
        episode = _lamp(self.CONTINUE, events=events, env=env).run()
        self.assertIs(episode.outcome, EpisodeOutcome.GOAL_REACHED, episode.reason)
        self.assertNotIn(("observe",), events)


# ── the belief-aware policy ───────────────────────────────────────────────────────────────
class TestBeliefAwarePolicy(unittest.TestCase):
    HEAD = LampCall(LampOp.TURN_ON, "l2")

    def _context(self, planner_result, failure_count=0, standing=None):
        return OrchestrationContext(preliminary=PreliminaryContext(
            state=None, planner_result=planner_result, failure_count=failure_count,
            standing_recovery=standing))

    def test_it_requests_no_track_input(self):
        policy = BeliefAwarePolicy()
        for count in (0, 3, 9):
            preliminary = self._context(PlanFound(plan=(self.HEAD,)), count).preliminary
            self.assertEqual(policy.required_inputs(preliminary), TrackRequest(nl_proposal=False))

    def test_repeated_failure_executes_where_the_v1_policies_halt_or_ask(self):
        context = self._context(PlanFound(plan=(self.HEAD,)), failure_count=3)
        self.assertIsInstance(SymbolicPrimaryPolicy(repeated_failure_threshold=3).decide(context), Halt)
        self.assertNotIsInstance(AdvisoryTwoTrackPolicy(repeated_failure_threshold=3).decide(context),
                                 Execute)
        decision = BeliefAwarePolicy().decide(context)
        self.assertIsInstance(decision, Execute)
        self.assertEqual(decision.call, self.HEAD)
        self.assertEqual(BeliefAwarePolicy().decide(context), decision)      # pure

    def test_the_rest_of_the_routing_is_the_frozen_plan_head_routing(self):
        policy = BeliefAwarePolicy()
        halted = policy.decide(self._context(NoPlan(reason="the belief is refuted")))
        self.assertIsInstance(halted, Halt)
        self.assertIn("the belief is refuted", halted.reason)
        standing = LampCall(LampOp.NUDGE, "l2")
        self.assertEqual(policy.decide(self._context(PlanFound(plan=(self.HEAD,)), standing=standing)).call,
                         standing)
        self.assertEqual(policy.decide(self._context(PlanFound(plan=(self.HEAD,)))).call, self.HEAD)

    def test_it_is_injected_not_registered(self):
        self.assertEqual(set(POLICY_FACTORIES), {"symbolic_primary", "advisory_two_track"})
        self.assertEqual({p.value for p in OrchestrationPolicy},
                         {"symbolic_primary", "advisory_two_track"})

    def test_in_the_loop_it_never_halts_on_repeats(self):
        # the lamp's stuck switch: V1 symbolic_primary halts after 3 failures; the belief-aware
        # policy keeps trying until the budget ends the episode
        episode = _lamp(PRIMARY, policy=BeliefAwarePolicy(), budget=7).run()
        self.assertIs(episode.outcome, EpisodeOutcome.BUDGET_EXHAUSTED, episode.reason)
        self.assertEqual(_executed(episode), ["TurnOn(l1)"] + ["TurnOn(l2)"] * 6)


class TestProtocolShapes(unittest.TestCase):
    def test_the_observing_fixtures_satisfy_both_contracts(self):
        track = _ObservingTrack(LAMP_MODEL.project, [])
        self.assertIsInstance(track, SymbolicTrack)
        self.assertIsInstance(track, ObservingTrack)
        services = _ObservationMonitorServices(LAMP_MODEL, [])
        self.assertIsInstance(services, DomainServices)
        self.assertIsInstance(services, ObservationMonitor)


if __name__ == "__main__":
    unittest.main()
