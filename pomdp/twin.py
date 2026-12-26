"""The derived twin (thesis phase T15; ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`,
decision 10): what the executive asks of the symbolic model, answered from the deployed document.

    evaluate   `pomdp.bundle.derived_applicable` on the document, and nothing written by hand. A
               call that is applicable here and that the backend refuses is typed evidence
    predict    no nominal prediction: both keys are None
    ground     the domain's identity check, which the caller gives
    plan       not the twin's: `pomdp.PomdpServices` plans over it
    monitor    not the twin's: observations are monitored by `pomdp.PomdpServices`

`NoRecovery` stands where the loop wants a recovery provider: recovery written by hand would be a
second model of the domain beside the learned one, so to consult it is an error.

A twin is made for one deployment and is not changed; a new deployment has a new twin. The caller
gives the two translations that only the domain knows: the literals of a symbolic state and the
name of a call.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Generic, Mapping, Optional, Tuple, TypeVar

from shared.contracts import Prediction
from shared.discrepancy import ExecutionDiscrepancy
from shared.execution import ExecutionResult
from shared.planner_result import PlannerFailure, PlannerResult
from shared.skills import (
    CallValidation,
    MalformedCall,
    SymbolicallyInapplicable,
    UngroundedCall,
    ValidatedCall,
)
from shared.value_contracts import RuntimeCall, RuntimeState
from shared.versioning import ModelVersion

from pomdp.bundle import derived_applicable, observable_state
from pomdp.generation import accept
from pomdp.graph import build_graph
from pomdp.ground import GroundAction, Grounding, State
from pomdp.patch import LOAD_STAMP

StateT = TypeVar("StateT", bound=RuntimeState)
SymbolicT = TypeVar("SymbolicT")
CallT = TypeVar("CallT", bound=RuntimeCall)


class NotTheTwins(RuntimeError):
    """The loop consulted something the derived twin does not have."""


class DerivedTwin(Generic[StateT, SymbolicT, CallT]):
    """The `DomainServices` of one deployed document."""

    def __init__(self, document: Mapping[str, Any], version: ModelVersion, *,
                 literals: Callable[[SymbolicT], State], action_name: Callable[[CallT], str],
                 ground: Callable[[StateT, CallT], Optional[UngroundedCall]]) -> None:
        domain, problem = accept(document, LOAD_STAMP)
        self._graph = build_graph(domain, problem)
        self._grounding = Grounding(domain, problem)
        self._actions: Dict[str, GroundAction] = {a.name: a for a in self._grounding.actions}
        self._version = version
        self._literals, self._action_name, self._ground = literals, action_name, ground
        self._offers: Dict[State, Tuple[str, ...]] = {}

    @property
    def model_version(self) -> ModelVersion:
        return self._version

    def offers(self, symbolic_state: SymbolicT) -> Tuple[str, ...]:
        """The names of the calls that are applicable in a symbolic state, in the order of the
        grounding."""
        observed = observable_state(self._graph, self._literals(symbolic_state))
        if observed not in self._offers:
            self._offers[observed] = tuple(
                a.name for a in self._grounding.actions
                if derived_applicable(self._graph, self._grounding, observed, a))
        return self._offers[observed]

    def plan(self, symbolic_state: SymbolicT, state: StateT, /) -> PlannerResult:
        return PlannerFailure(error="the derived twin does not plan: compose it with "
                                    "pomdp.PomdpServices")

    def ground(self, state: StateT, call: CallT, /) -> Optional[UngroundedCall]:
        return self._ground(state, call)

    def evaluate(self, symbolic_state: SymbolicT, call: CallT, /) -> CallValidation:
        name = self._action_name(call)
        if name not in self._actions:
            return MalformedCall(reason=f"{name} is no call of the model {self._version}")
        if name in self.offers(symbolic_state):
            return ValidatedCall(call=call)
        return SymbolicallyInapplicable(
            reason=f"{name} is not applicable under the model {self._version}", call=call)

    def predict(self, symbolic_state: SymbolicT, state: StateT, call: CallT, /) -> Prediction:
        return Prediction()

    def monitor(self, pre_symbolic: SymbolicT, result: ExecutionResult[StateT, CallT], /
                ) -> Tuple[ExecutionDiscrepancy, ...]:
        raise ValueError("the derived twin predicts no state: compose it with an observing track, "
                         "so that the loop calls monitor_observation")


class NoRecovery(Generic[CallT]):
    """The recovery provider of a loop that has none."""

    def __call__(self, discrepancy: ExecutionDiscrepancy, /) -> Tuple[CallT, ...]:
        raise NotTheTwins("a recovery provider was consulted; the derived twin has none")


__all__ = ["DerivedTwin", "NoRecovery", "NotTheTwins"]
