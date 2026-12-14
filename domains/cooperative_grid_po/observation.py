"""Domain `cooperative_grid_po` — the observation encoder (SYMBOLIC-side module: imports stdlib,
shared, kit, and sibling modules only).

Binds the domain's calls and public `Observation` to the names in the compiled tables of the
true-model IR (`artifacts/tables.json`), for `pomdp.binding.TableBinding` (phase T6):

    action_name(call)   `Goto(A,handle_left)`: the IR skill and its arguments in IR order
    call_of(name)       the inverse
    encode(call, outcome, observation)
                        the visible ground literals — `at(agent, place)` for every agent on a
                        named place, `open(door)` when open — and one symbol per channel:
                          status   `ok` on success, `fail` otherwise
                          rattle   the reading after `ClearJam`; `none` after any other call, as
                                   the IR declares the rattle channel for `ClearJam` only (this
                                   also discards the backend's stale reading when a call right
                                   after a shake is refused before any step)

It sees the call, its typed outcome and the public observation, never the authoritative state.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Mapping, Set, Tuple

from shared.execution import ExecutionOutcome

from .types import DOOR, HALL, RATTLE_NONE, Call, Observation, Op

GroundLiteral = Tuple[str, Tuple[str, ...]]
CHANNELS: Tuple[str, ...] = ("status", "rattle")


class Encoder:
    def action_name(self, call: Call, /) -> str:
        return f"{call.op}({','.join(call.ir_args())})"

    def call_of(self, action_name: str, /) -> Call:
        skill, _, rest = action_name.partition("(")
        if not rest.endswith(")"):
            raise ValueError(f"not an action name: {action_name!r}")
        args = rest[:-1].split(",")
        op = Op(skill)
        if op is Op.COOPERATE_OPEN and len(args) == 3:
            return Call(op, args[0], args[1], partner=args[2])
        if op is Op.CLEAR_JAM and len(args) == 3:
            return Call(op, args[0], args[2], place=args[1])
        if op in (Op.GOTO, Op.ENTER) and len(args) == 2:
            return Call(op, args[0], args[1])
        raise ValueError(f"wrong arguments for {skill}: {action_name!r}")

    def encode(self, call: Call, outcome: ExecutionOutcome, observation: Observation, /
               ) -> Tuple[FrozenSet[GroundLiteral], Mapping[str, str]]:
        visible: Set[GroundLiteral] = {
            ("at", (agent, place)) for agent, place in observation.places if place != HALL
        }
        if observation.door_open:
            visible.add(("open", (DOOR,)))
        symbols: Dict[str, str] = {
            "status": "ok" if outcome is ExecutionOutcome.SUCCESS else "fail",
            "rattle": observation.rattle if call.op is Op.CLEAR_JAM else RATTLE_NONE,
        }
        return frozenset(visible), symbols


ENCODER = Encoder()

__all__ = ["CHANNELS", "ENCODER", "Encoder"]
