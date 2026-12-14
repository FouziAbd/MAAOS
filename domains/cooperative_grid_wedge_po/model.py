"""Domain `cooperative_grid_wedge_po` — the symbolic model (SYMBOLIC-side module: imports
stdlib, shared, kit, and sibling modules only).

The deterministic, optimistic twin: exactly the NOMINAL relaxation of the true-model IR
(`artifacts/true_model.json`; each skill's `outcome_label` outcome, hidden predicates dropped),
which `tests/test_t7_coopgrid_wedge_po.py` checks on every literal state and call. It reasons
over symbolic places only and knows neither the jam, the wedge nor the reading (`project()`
drops all three): the jam and the wedge are hidden, and the reading is random, so no
deterministic prediction could match it.

    Goto(agent, place)        pre: place is a handle no agent holds;  eff: agent at place
    Enter(agent, door)        pre: door open, agent not at goal;      eff: agent at goal
    CooperateOpen(a, door, p) pre: a at handle_left, p at handle_right, door closed; eff: open
    ClearJam(a, place, door)  pre: a at the handle `place`, door closed; no symbolic effect
    Inspect(a, door)          pre: a in the hall (at no place), door closed; no symbolic effect

The corridor refusals, the wedging pull and the pull and shake slips are the backend's and the
full model's; here they surface as ExecutionDiscrepancies, as in V1. Planning is `kit.bfs_plan`
(it never inspects: an inspection has no symbolic effect).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Tuple

from kit import bfs_plan, symbolic_key
from shared.comparison_keys import SymbolicKey
from shared.planner_result import PlannerResult
from shared.skills import CallValidation, SymbolicallyInapplicable, ValidatedCall
from shared.versioning import ModelVersion

from .types import GOAL, HALL, HANDLE_LEFT, HANDLE_RIGHT, HANDLES, Call, Op, State

MODEL_VERSION = ModelVersion(revision=1, label="coopgrid-wedge-po")


@dataclass(frozen=True, slots=True)
class SymbolicState:
    agents: Tuple[str, ...]
    places: Tuple[str, ...]
    door: str
    at: Tuple[Tuple[str, str], ...]        # (agent, place-or-HALL), sorted by agent
    door_open: bool

    def canonical(self) -> Dict[str, Any]:
        return {"at": dict(self.at), "door_open": self.door_open,
                "agents": list(self.agents), "places": list(self.places), "door": self.door}

    def symbolic_key(self) -> SymbolicKey:
        return symbolic_key(self.canonical())

    def where(self, agent: str) -> str:
        return dict(self.at).get(agent, HALL)

    def moved(self, agent: str, place: str) -> "SymbolicState":
        at = tuple(sorted(((a, place if a == agent else p) for a, p in self.at)))
        return SymbolicState(self.agents, self.places, self.door, at, self.door_open)


def _reject(call: Call, reason: str, *unsatisfied: str) -> SymbolicallyInapplicable:
    return SymbolicallyInapplicable(reason=f"{call}: {reason}", call=call,
                                    unsatisfied=tuple(unsatisfied))


class Model:
    @property
    def model_version(self) -> ModelVersion:
        return MODEL_VERSION

    def project(self, state: State, /) -> SymbolicState:
        agents = tuple(sorted(a.name for a in state.agents))
        places = tuple(sorted(p.name for p in state.places))
        at = tuple(sorted((a.name, state.place_of(a.name)) for a in state.agents))
        return SymbolicState(agents=agents, places=places, door=state.door.name, at=at,
                             door_open=state.door.is_open)

    def apply(self, sym: SymbolicState, call: Call, /) -> SymbolicState:
        if call.op is Op.GOTO:
            return sym.moved(call.agent, call.target)
        if call.op is Op.ENTER:
            return sym.moved(call.agent, GOAL)
        if call.op is Op.COOPERATE_OPEN:
            return SymbolicState(sym.agents, sym.places, sym.door, sym.at, door_open=True)
        return sym

    def applicable(self, sym: SymbolicState, call: Call, /) -> CallValidation:
        if call.agent not in sym.agents:
            return _reject(call, f"{call.agent} is not an agent", "agent(agent)")
        if call.op is Op.GOTO:
            if call.partner is not None or call.place is not None:
                return _reject(call, "Goto takes an agent and a place", "signature")
            if call.target not in HANDLES:
                return _reject(call, f"{call.target} is not a handle", "handle(place)")
            if any(p == call.target for _, p in sym.at):
                return _reject(call, f"{call.target} is taken", "not at(*, place)")
            return ValidatedCall(call=call)
        if call.target != sym.door:
            return _reject(call, f"{call.target} is not the door", "door(target)")
        if call.op is Op.ENTER:
            if call.partner is not None or call.place is not None:
                return _reject(call, "Enter takes an agent and the door", "signature")
            if not sym.door_open:
                return _reject(call, "the door is closed", "open(door)")
            if sym.where(call.agent) == GOAL:
                return _reject(call, "already in the goal room", "not at(agent, goal)")
            return ValidatedCall(call=call)
        if sym.door_open:
            return _reject(call, "the door is already open", "not open(door)")
        if call.op is Op.INSPECT:
            if call.partner is not None or call.place is not None:
                return _reject(call, "Inspect takes an agent and the door", "signature")
            if sym.where(call.agent) != HALL:
                return _reject(call, "the door is inspected from the hall", "not at(agent, *)")
            return ValidatedCall(call=call)
        if call.op is Op.COOPERATE_OPEN:
            if call.partner not in sym.agents or call.place is not None:
                return _reject(call, "needs a partner agent", "agent(partner)")
            if sym.where(call.agent) != HANDLE_LEFT or sym.where(call.partner) != HANDLE_RIGHT:
                return _reject(call, "agent must hold handle_left and partner handle_right",
                               "at(agent, handle_left)", "at(partner, handle_right)")
            return ValidatedCall(call=call)
        if call.partner is not None or call.place not in HANDLES:
            return _reject(call, "ClearJam shakes from a handle", "handle(place)")
        if sym.where(call.agent) != call.place:
            return _reject(call, f"must stand at {call.place}", "at(agent, place)")
        return ValidatedCall(call=call)

    def plan(self, sym: SymbolicState, identities: FrozenSet[str], /) -> PlannerResult:
        agents = [a for a in sym.agents if a in identities]
        candidates: List[Call] = [Call(Op.GOTO, a, p) for a in agents for p in HANDLES
                                  if p in identities]
        if sym.door in identities:
            candidates += [Call(Op.ENTER, a, sym.door) for a in agents]
            candidates += [Call(Op.COOPERATE_OPEN, a, sym.door, partner=b)
                           for a in agents for b in agents if a != b]
            candidates += [Call(Op.CLEAR_JAM, a, sym.door, place=p)
                           for a in agents for p in HANDLES]
            candidates += [Call(Op.INSPECT, a, sym.door) for a in agents]
        return bfs_plan(
            sym, is_goal=lambda s: bool(s.at) and all(p == GOAL for _, p in s.at),
            candidates=candidates, applicable=self.applicable, apply=self.apply,
            model_version=MODEL_VERSION,
        )


MODEL = Model()

__all__ = ["MODEL", "MODEL_VERSION", "Model", "SymbolicState"]
