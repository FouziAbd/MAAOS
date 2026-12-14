"""Reasoning-track contracts (R1 — report Phase 1 item 1, fitted to the current seams).

Two track shapes exist in V1 and they are deliberately NOT forced into one protocol:

- `SymbolicTrack` is the stateful symbolic component exactly as the runtime consumes it:
  authoritative-state synchronization in, symbolic state out, typed execution results
  recorded. Planning, grounding, applicability, prediction, and monitoring reach the
  runtime through the separate stateless `DomainServices` bundle
  (`shared/contracts/domain.py`, R4); the runtime holds one injected instance of each.

- `ReasoningTrack` is the observe/propose shape of the report's advisory track, fitted to
  the shipped NL track: it observes typed situations and outcomes, and proposes against a
  task. Its proposal type is track-owned (`ProposalT_co`); the runtime never unpacks it
  except through the comparator contract.

The symbolic side was deliberately NOT aligned onto a propose() lifecycle: R3 compares the
call an Execute decision would enact (the loop's `_compared_call`) against the advisory
proposal, so the symbolic plan channel stays what the planner returns.

`ObservingTrack` (thesis phase T6, ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`) is an OPT-IN
extension of `SymbolicTrack` for partially observable domains: a track that implements it
receives the environment's public observation after every completed attempt, so its state can
be maintained from what was observed rather than from the authoritative state. No V1 track
implements it, and the loop takes the observation path only for a track that does.
"""
from __future__ import annotations

from typing import Optional, Protocol, TypeVar, runtime_checkable

from shared.execution import ExecutionOutcome, ExecutionResult

StateT_contra = TypeVar("StateT_contra", contravariant=True)
SymbolicStateT_co = TypeVar("SymbolicStateT_co", covariant=True)
TaskT_contra = TypeVar("TaskT_contra", contravariant=True)
ProposalT_co = TypeVar("ProposalT_co", covariant=True)
CallT_contra = TypeVar("CallT_contra", contravariant=True)
ObservationT_contra = TypeVar("ObservationT_contra", contravariant=True)


@runtime_checkable
class SymbolicTrack(Protocol[StateT_contra, SymbolicStateT_co]):
    """The belief-holding symbolic seam: sync-before-use, typed outcomes recorded."""

    def sync(self, snapshot: StateT_contra, /) -> None:
        """Adopt the authoritative state. Must be called before `state` is read."""
        ...

    @property
    def state(self) -> SymbolicStateT_co:
        """The current symbolic state, derived exclusively from synced authoritative state."""
        ...

    def record_outcome(self, result: ExecutionResult, /) -> None:
        """Record one realized typed execution result. Evidence intake only — recording an
        outcome must never consult the environment."""
        ...


@runtime_checkable
class ObservingTrack(Protocol[CallT_contra, ObservationT_contra]):
    """Opt-in: a symbolic track that is fed the public observation after each attempt.

    The loop calls `env.observe()` once after every COMPLETED attempt (after `sync` and
    `record_outcome`) and hands the result here with the call and its typed outcome. The
    observation is the environment's public channel, never the authoritative state, which is
    what makes hidden state structurally hidden from a track that maintains itself from it."""

    def record_observation(
        self, call: CallT_contra, outcome: ExecutionOutcome, observation: ObservationT_contra, /
    ) -> None:
        """Take in one observation. Evidence intake only: it must not consult the
        environment. An observation the track cannot explain is recorded in its state; a raise
        is a wiring error and becomes an infrastructure fault."""
        ...


@runtime_checkable
class ReasoningTrack(Protocol[StateT_contra, TaskT_contra, ProposalT_co]):
    """An advisory reasoning track: observes typed situations, proposes against a task.

    A proposal is evidence for the orchestration layer; it executes nothing by itself.
    """

    def observe(
        self,
        state: StateT_contra,
        last_action_label: Optional[str] = None,
        last_outcome: Optional[ExecutionOutcome] = None,
        /,
    ) -> None:
        """Feed the track one typed situation (and, post-execution, the labeled outcome)."""
        ...

    def propose(self, task: TaskT_contra, /) -> ProposalT_co:
        """One proposal for the current situation. Malformed track output arrives typed
        INSIDE the proposal; only an escaping exception is infrastructure."""
        ...
