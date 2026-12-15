"""The belief-holding symbolic track (phase T6; ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`).

`BeliefTrack` implements `shared.contracts.SymbolicTrack` and the opt-in `ObservingTrack`. Its
state is a `BeliefState`: the domain's observable projection of the last synced state (the twin's
`project`, which drops hidden content) and an exact belief over the compiled tables' states.

    sync(snapshot)            stores project(snapshot); the FIRST sync sets the belief to b0
    record_outcome(result)    ignored: the result carries the authoritative post-state, which
                              the belief must never read
    record_observation(...)   the Bayes update from the PUBLIC observation; an observation of
                              probability 0 (or one outside the tables) keeps the prior belief and
                              marks the state `refuted` — the planner then answers `NoPlan`

So the belief depends only on b0, the executed calls, their typed outcomes and the environment's
public observations. `log` keeps one `BeliefStep` per observation for the experiments (the trace
schema is unchanged; DEBT-T6-TRACE).

The tables guard (phase T8; ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 8):
`state` stamps every `BeliefState` with `tables_identity` of the track's tables (their `model`
block), so `pomdp.PomdpServices` can refuse a belief that was updated on other tables than the
ones it plans and monitors with. A state built anywhere else carries no stamp (None) and is
refused too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, List, Optional, Tuple, TypeVar

from shared.execution import ExecutionOutcome, ExecutionResult

from pomdp.belief import Belief, initial_belief, observation_likelihood, update
from pomdp.binding import TableBinding
from pomdp.compile import Number, Tables

StateT = TypeVar("StateT")
SymbolicT = TypeVar("SymbolicT")
CallT = TypeVar("CallT")
ObservationT = TypeVar("ObservationT")

#: The identity of a set of tables: their `model` block as sorted (key, value) pairs.
TablesIdentity = Tuple[Tuple[str, str], ...]


def tables_identity(tables: Tables) -> TablesIdentity:
    """The identity of `tables`: their `model` block (provenance digests or a baseline label),
    as sorted pairs so that it is hashable."""
    return tuple(sorted((str(key), str(value)) for key, value in tables.model.items()))


@dataclass(frozen=True)
class BeliefState(Generic[SymbolicT]):
    """What the services decide from: the observable projection and the belief over the tables'
    states. `refuted` names the observation that the model could not explain, if any.
    `tables_id` is the identity of the tables the belief was updated on (`tables_identity`); only
    `BeliefTrack.state` stamps it, and the services refuse an unstamped (None) state."""
    observable: SymbolicT
    belief: Belief
    refuted: Optional[str] = None
    tables_id: Optional[TablesIdentity] = None


@dataclass(frozen=True)
class BeliefStep:
    """One observation taken in: the action, the observation, the probability the model gave it
    beforehand, and the belief afterwards (the prior, kept, when the observation refuted it)."""
    action: str
    observation: str
    likelihood: Number
    belief: Belief
    refuted: bool


class BeliefTrack(Generic[StateT, SymbolicT, CallT, ObservationT]):
    def __init__(self, binding: TableBinding[CallT, ObservationT],
                 project: Callable[[StateT], SymbolicT]) -> None:
        self.binding = binding
        self._project = project
        self._observable: Optional[SymbolicT] = None
        self._belief: Optional[Belief] = None
        self._refuted: Optional[str] = None
        self.log: List[BeliefStep] = []

    def sync(self, snapshot: StateT, /) -> None:
        self._observable = self._project(snapshot)
        if self._belief is None:
            self._belief = initial_belief(self.binding.tables)

    @property
    def state(self) -> BeliefState[SymbolicT]:
        if self._observable is None or self._belief is None:
            raise RuntimeError(
                f"{type(self).__name__}.sync(state) must be called before reading .state"
            )
        return BeliefState(self._observable, self._belief, self._refuted,
                           tables_identity(self.binding.tables))

    def record_outcome(self, result: ExecutionResult, /) -> None:
        """Evidence intake happens in `record_observation`; the result is not read, because it
        carries the authoritative post-state."""

    def record_observation(self, call: CallT, outcome: ExecutionOutcome,
                           observation: ObservationT, /) -> None:
        if self._belief is None:
            raise RuntimeError("sync() must precede record_observation()")
        if self._refuted is not None:
            return                                  # a refuted belief stays refuted
        tables = self.binding.tables
        action = self.binding.action(call)
        name = self.binding.observation_name(call, outcome, observation)
        index = self.binding.observation_index(name)
        likelihood: Number = (0 if index is None
                              else observation_likelihood(tables, self._belief, action, index))
        if index is None or likelihood == 0:
            self._refuted = (f"observation {name!r} after {tables.actions[action]!r} has "
                             f"probability 0 under the model")
            self.log.append(BeliefStep(tables.actions[action], name, 0, self._belief, True))
            return
        self._belief = update(tables, self._belief, action, index)
        self.log.append(BeliefStep(tables.actions[action], name, likelihood, self._belief, False))


__all__ = ["BeliefState", "BeliefStep", "BeliefTrack", "TablesIdentity", "tables_identity"]
