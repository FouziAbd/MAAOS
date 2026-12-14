"""Binding a domain's calls and public observations to the indices of compiled tables (phase T6).

The runtime speaks the domain's typed calls and its environment's public observation; the tables
speak action and observation NAMES (`pomdp.ground.GroundAction.name`, `pomdp.compile.observation_text`).
A domain supplies an `ObservationEncoder` — the one place that knows both — and `TableBinding`
turns its answers into table indices for the belief track and the services.

The encoder sees only the call, its typed outcome and the PUBLIC observation; it never sees the
authoritative state, so nothing hidden can reach the belief through it.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Generic, Mapping, Optional, Protocol, Sequence, Tuple, TypeVar

from shared.execution import ExecutionOutcome

from pomdp.compile import Tables, observation_text
from pomdp.ground import GroundLiteral

CallT = TypeVar("CallT")
ObservationT = TypeVar("ObservationT")
ObservationT_contra = TypeVar("ObservationT_contra", contravariant=True)


class ObservationEncoder(Protocol[CallT, ObservationT_contra]):
    """What a domain supplies to bind its calls and observations to tables."""

    def action_name(self, call: CallT, /) -> str:
        """The table action name of `call` (the `GroundAction.name` form, e.g. `Goto(A,place)`)."""
        ...

    def call_of(self, action_name: str, /) -> CallT:
        """The domain call a table action name denotes (the inverse of `action_name`)."""
        ...

    def encode(
        self, call: CallT, outcome: ExecutionOutcome, observation: ObservationT_contra, /
    ) -> Tuple[FrozenSet[GroundLiteral], Mapping[str, str]]:
        """The visible ground literals of the observation, and one symbol per channel."""
        ...


class TableBinding(Generic[CallT, ObservationT]):
    """Tables, the domain's encoder and the IR's channel order, with name-to-index maps."""

    def __init__(self, tables: Tables, encoder: ObservationEncoder[CallT, ObservationT],
                 channels: Sequence[str]) -> None:
        self.tables = tables
        self.encoder = encoder
        self.channels: Tuple[str, ...] = tuple(channels)
        self._actions: Dict[str, int] = {name: i for i, name in enumerate(tables.actions)}
        self._observations: Dict[str, int] = {o: i for i, o in enumerate(tables.observations)}
        self.calls: Tuple[CallT, ...] = tuple(encoder.call_of(name) for name in tables.actions)
        for name, call in zip(tables.actions, self.calls):
            if encoder.action_name(call) != name:
                raise ValueError(f"the encoder does not round-trip the action {name!r}: "
                                 f"call_of gives {call!r}, whose name is "
                                 f"{encoder.action_name(call)!r}")

    def action(self, call: CallT) -> int:
        name = self.encoder.action_name(call)
        try:
            return self._actions[name]
        except KeyError:
            raise ValueError(f"{name!r} is not an action of the tables") from None

    def observation_name(self, call: CallT, outcome: ExecutionOutcome,
                         observation: ObservationT) -> str:
        visible, symbols = self.encoder.encode(call, outcome, observation)
        missing = [c for c in self.channels if c not in symbols]
        if missing:
            raise ValueError(f"the encoder gave no symbol for the channel(s) {missing}")
        return observation_text(visible, [symbols[c] for c in self.channels], self.channels)

    def observation_index(self, name: str) -> Optional[int]:
        """The index of an observation name; None when the tables do not contain it (an
        observation outside the model's structural support)."""
        return self._observations.get(name)


__all__ = ["ObservationEncoder", "TableBinding"]
