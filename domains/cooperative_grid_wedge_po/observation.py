"""Domain `cooperative_grid_wedge_po` — the observation encoder (SYMBOLIC-side module: imports
stdlib, shared, kit, and sibling modules only).

Binds the domain's calls and public `Observation` to the names in the compiled tables of the
true-model IR (`artifacts/tables.json`), for `pomdp.binding.TableBinding`:

    action_name(call)   `Goto(A,handle_left)`, `Inspect(B,door)`: the IR skill and its arguments
                        in IR order
    call_of(name)       the inverse
    encode(call, outcome, observation)
                        the visible ground literals — `at(agent, place)` for every agent on a
                        named place, `open(door)` when open — and one symbol per channel:
                          status     `ok` on success, `fail` otherwise
                          indicator  the reading after a SUCCESSFUL `Inspect`; `none` otherwise,
                                     as the IR declares the indicator channel for `Inspect` only
                                     (a refused inspection takes no step and reads nothing)

It sees the call, its typed outcome and the public observation, never the authoritative state.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Mapping, Set, Tuple

from shared.execution import ExecutionOutcome

from .types import DOOR, HALL, READING_NONE, Call, Observation, Op

GroundLiteral = Tuple[str, Tuple[str, ...]]
CHANNELS: Tuple[str, ...] = ("status", "indicator")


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
        if op in (Op.GOTO, Op.ENTER, Op.INSPECT) and len(args) == 2:
            return Call(op, args[0], args[1])
        raise ValueError(f"wrong arguments for {skill}: {action_name!r}")

    def encode(self, call: Call, outcome: ExecutionOutcome, observation: Observation, /
               ) -> Tuple[FrozenSet[GroundLiteral], Mapping[str, str]]:
        visible: Set[GroundLiteral] = {
            ("at", (agent, place)) for agent, place in observation.places if place != HALL
        }
        if observation.door_open:
            visible.add(("open", (DOOR,)))
        success = outcome is ExecutionOutcome.SUCCESS
        symbols: Dict[str, str] = {
            "status": "ok" if success else "fail",
            "indicator": (observation.reading if call.op is Op.INSPECT and success
                          else READING_NONE),
        }
        return frozenset(visible), symbols


ENCODER = Encoder()

__all__ = ["CHANNELS", "ENCODER", "Encoder"]
