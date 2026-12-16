"""POMDP domain services (phase T6; ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`).

`PomdpServices` implements `shared.contracts.DomainServices` and the opt-in `ObservationMonitor`
over a `pomdp.track.BeliefState`, wrapping the domain's deterministic twin:

    plan      receding horizon, one call: the planner's best action for the belief among the
              calls the twin grounds and validates on the observable projection. A refuted
              belief, or no applicable call, is `NoPlan`; a planner with no alpha vector for any
              allowed action is a `PlannerFailure`. The authoritative state is read for identity
              grounding only (the twin's `ground`), so equal beliefs give equal plans (DK042).
    ground, evaluate, predict
              the twin's, on the observable projection
    monitor_observation
              P(o | b, a) for the observation that followed; probability 0, or below
              `low_likelihood`, is an `ExecutionDiscrepancy(UNEXPECTED_OUTCOME)` naming the
              probability and the model version. An expected stochastic failure (a pull that
              slipped, a pull on a jammed door) is not a discrepancy: it is a typed failure
              result in the trace and evidence for the belief
    monitor   a mis-composition: these services monitor observations, so they must be composed
              with an observing track; the `ValueError` becomes the loop's typed fault

The tables guard (phase T8; ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 8).
`plan` and `monitor_observation` refuse a belief state that `pomdp.BeliefTrack.state` stamped with
other tables than this binding's, or that carries no stamp: the services and the track must share
one binding. Both refusals take the loop's existing typed-fault paths: `plan` answers
`PlannerFailure` (an exception escaping `plan` is not caught by the loop; the failure becomes a
`PLANNER_COMPUTATION_FAILURE` fault before any call executes), and `monitor_observation` raises
`ValueError`, which the loop wraps as an `EXECUTOR_MONITOR_PROTOCOL_FAILURE` fault, as `monitor`.

The planner is any object with the tables' `states` and `actions` and `best_action(belief,
allowed)`: the POMDP's `AlphaVectorPolicy`, or the MDP relaxation's (QMDP: MDP alpha vectors
applied to the belief).
"""
from __future__ import annotations

from typing import Collection, Generic, Optional, Protocol, Sequence, Tuple, TypeVar

from shared.contracts import DomainServices, Prediction
from shared.discrepancy import DiscrepancyKind, ExecutionDiscrepancy
from shared.execution import ExecutionOutcome, ExecutionResult
from shared.planner_result import NoPlan, PlanFound, PlannerFailure, PlannerResult
from shared.skills import CallValidation, UngroundedCall, ValidatedCall
from shared.value_contracts import RuntimeCall, RuntimeState
from shared.versioning import ModelVersion

from pomdp.belief import observation_likelihood
from pomdp.binding import TableBinding
from pomdp.compile import Number
from pomdp.policy import PolicyMismatch
from pomdp.track import BeliefState, TablesIdentity, tables_identity

StateT = TypeVar("StateT", bound=RuntimeState)
SymbolicT = TypeVar("SymbolicT")
CallT = TypeVar("CallT", bound=RuntimeCall)
ObservationT = TypeVar("ObservationT")


class BeliefPlanner(Protocol):
    """An action chooser over the tables' states and actions (`pomdp.policy.AlphaVectorPolicy`)."""

    @property
    def states(self) -> Tuple[str, ...]:
        ...

    @property
    def actions(self) -> Tuple[str, ...]:
        ...

    def best_action(self, belief: Sequence[Number],
                    allowed: Optional[Collection[int]] = None) -> int:
        ...


class PomdpServices(Generic[StateT, SymbolicT, CallT, ObservationT]):
    def __init__(
        self,
        twin: DomainServices[StateT, SymbolicT, CallT],
        binding: TableBinding[CallT, ObservationT],
        planner: BeliefPlanner,
        *,
        model_version: ModelVersion,
        low_likelihood: float = 0.0,
    ) -> None:
        tables = binding.tables
        if tuple(planner.states) != tables.states or tuple(planner.actions) != tables.actions:
            raise PolicyMismatch("the planner's states or actions differ from the tables'")
        if not 0.0 <= low_likelihood < 1.0:
            raise ValueError("low_likelihood must be in [0, 1)")
        self.twin = twin
        self.binding = binding
        self.planner = planner
        self._model_version = model_version
        self.low_likelihood = low_likelihood

    def tables_mismatch(self, symbolic_state: BeliefState[SymbolicT]) -> Optional[str]:
        """Why `symbolic_state` may not be used with these services (a mis-composition), or None
        when its belief was updated on this binding's tables."""
        mine = tables_identity(self.binding.tables)
        theirs = symbolic_state.tables_id
        if theirs == mine:
            return None
        if theirs is None:
            return (f"the belief state carries no tables stamp (only pomdp.BeliefTrack.state "
                    f"stamps one); these services are bound to the tables {_show(mine)}")
        return (f"the belief state was updated on the tables {_show(theirs)}, but these "
                f"services are bound to the tables {_show(mine)}: compose the services and the "
                f"track with one binding")

    @property
    def model_version(self) -> ModelVersion:
        return self._model_version

    def plan(self, symbolic_state: BeliefState[SymbolicT], state: StateT, /) -> PlannerResult:
        mismatch = self.tables_mismatch(symbolic_state)
        if mismatch is not None:
            return PlannerFailure(error=f"mis-composition: {mismatch}")
        if symbolic_state.refuted is not None:
            return NoPlan(reason=f"the belief is refuted by the evidence: {symbolic_state.refuted} "
                                 f"({self._model_version})",
                          model_version=self._model_version)
        allowed = [
            i for i, call in enumerate(self.binding.calls)
            if self.twin.ground(state, call) is None                     # identities only
            and isinstance(self.twin.evaluate(symbolic_state.observable, call), ValidatedCall)
        ]
        if not allowed:
            return NoPlan(reason="no call of the model is applicable in the observed state",
                          model_version=self._model_version)
        try:
            action = self.planner.best_action(symbolic_state.belief, allowed)
        except ValueError as error:
            return PlannerFailure(error=f"the belief planner chose no action: {error}")
        return PlanFound(plan=(self.binding.calls[action],), model_version=self._model_version)

    def ground(self, state: StateT, call: CallT, /) -> Optional[UngroundedCall]:
        return self.twin.ground(state, call)

    def evaluate(self, symbolic_state: BeliefState[SymbolicT], call: CallT, /) -> CallValidation:
        return self.twin.evaluate(symbolic_state.observable, call)

    def predict(self, symbolic_state: BeliefState[SymbolicT], state: StateT, call: CallT, /
                ) -> Prediction:
        return self.twin.predict(symbolic_state.observable, state, call)

    def monitor(self, pre_symbolic: BeliefState[SymbolicT],
                result: ExecutionResult[StateT, CallT], /) -> Tuple[ExecutionDiscrepancy, ...]:
        raise ValueError(
            "PomdpServices monitors observations: compose it with an observing track "
            "(pomdp.track.BeliefTrack), so that the loop calls monitor_observation"
        )

    def monitor_observation(self, pre_symbolic: BeliefState[SymbolicT], call: CallT,
                            outcome: ExecutionOutcome, observation: ObservationT, /
                            ) -> Tuple[ExecutionDiscrepancy[CallT], ...]:
        mismatch = self.tables_mismatch(pre_symbolic)
        if mismatch is not None:
            raise ValueError(f"mis-composition: {mismatch}")
        if pre_symbolic.refuted is not None:
            return ()                       # already reported when it was refuted
        tables = self.binding.tables
        action = self.binding.action(call)
        name = self.binding.observation_name(call, outcome, observation)
        index = self.binding.observation_index(name)
        likelihood: Number = (0 if index is None
                              else observation_likelihood(tables, pre_symbolic.belief, action, index))
        if likelihood != 0 and likelihood >= self.low_likelihood:
            return ()
        where = ("probability 0" if likelihood == 0
                 else f"probability {float(likelihood):.6g}, below {self.low_likelihood:g}")
        return (ExecutionDiscrepancy(
            kind=DiscrepancyKind.UNEXPECTED_OUTCOME, call=call,
            message=f"observation {name!r} after {tables.actions[action]!r} had {where} under "
                    f"the model {self._model_version}",
            model_version=self._model_version,
        ),)


def _show(identity: TablesIdentity) -> str:
    return "{" + ", ".join(f"{key}={value}" for key, value in identity) + "}"


__all__ = ["BeliefPlanner", "PomdpServices"]
