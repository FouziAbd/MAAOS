"""Domain `cooperative_grid_wedge_po` — the value types (SYMBOLIC-side module: imports stdlib,
shared, kit only).

The partially observable, stochastic CoopGrid-Wedge-PO (thesis phase T7). Same world as
`cooperative_grid_po` — two agents (`A`, `B`), one heavy door, the places `handle_left`,
`handle_right` and `goal`, and "the hall" — on the seeded backend
`functional_layer/custom_env/cooperative_grid/grid_env_wedge.py`, with the call vocabulary of
the true-model IR:

    Goto(agent, place)                 walk to a handle (refused when the corridor is blocked)
    Enter(agent, door)                 walk through the open door into the goal room
    CooperateOpen(agent, door, partner)  agent on handle_left, partner on handle_right, pull
                                       (a pull on a jammed door WEDGES it)
    ClearJam(agent, place, door)       shake the door from the handle `place`; no reading
    Inspect(agent, door)               look at the door from the hall; a noisy reading

    State   the authoritative world: agent cells, the door (open; JAMMED and WEDGED — both
            hidden), the place layout, and `reading`, the backend's inspection reading of its
            last primitive step (`none` unless that step was a readable inspection; a refused
            call takes no step)
    Observation  the PUBLIC observation (`public_observation(state)`, what `env.observe()`
            returns): each agent's place, whether the door is open, and the reading. It has no
            field for the jam or the wedge.
    Task    both agents on goal cells
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, FrozenSet, Optional, Tuple

from kit import world_key
from shared.comparison_keys import WorldKey

Cell = Tuple[int, int]

DOOR = "door"
HANDLE_LEFT = "handle_left"
HANDLE_RIGHT = "handle_right"
GOAL = "goal"
HALL = "hall"
HANDLES: Tuple[str, ...] = (HANDLE_LEFT, HANDLE_RIGHT)
READING_NONE = "none"


class Op(StrEnum):
    GOTO = "Goto"
    ENTER = "Enter"
    COOPERATE_OPEN = "CooperateOpen"
    CLEAR_JAM = "ClearJam"
    INSPECT = "Inspect"


@dataclass(frozen=True, slots=True)
class AgentPose:
    name: str
    x: int
    y: int

    @property
    def cell(self) -> Cell:
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class Door:
    name: str
    x: int
    y: int
    is_open: bool
    jammed: bool                       # hidden
    wedged: bool                       # hidden; wedged implies jammed


@dataclass(frozen=True, slots=True)
class Place:
    name: str
    cells: Tuple[Cell, ...]


@dataclass(frozen=True, slots=True)
class State:
    """`canonical()` is the physical world, the hidden jam and wedge included. `reading` is a
    sensor reading, not world content, and stays outside it, like `episode_over`."""
    agents: Tuple[AgentPose, ...]
    door: Door
    places: Tuple[Place, ...]
    reading: str = READING_NONE
    episode_over: bool = False

    def canonical(self) -> Dict[str, Any]:
        return {
            "agents": [{"name": a.name, "x": a.x, "y": a.y} for a in self.agents],
            "door": {"name": self.door.name, "x": self.door.x, "y": self.door.y,
                     "open": self.door.is_open, "jammed": self.door.jammed,
                     "wedged": self.door.wedged},
            "places": {p.name: [list(c) for c in p.cells] for p in self.places},
        }

    def world_key(self) -> WorldKey:
        return world_key(self.canonical())

    def same_world(self, other: "State", /) -> bool:
        return self.canonical() == other.canonical()

    def identities(self) -> FrozenSet[str]:
        return frozenset({a.name for a in self.agents} | {self.door.name}
                         | {p.name for p in self.places})

    def agent(self, name: str) -> Optional[AgentPose]:
        for a in self.agents:
            if a.name == name:
                return a
        return None

    def cells_of(self, place: str) -> Tuple[Cell, ...]:
        for p in self.places:
            if p.name == place:
                return p.cells
        return ()

    def place_of(self, agent_name: str) -> str:
        a = self.agent(agent_name)
        if a is None:
            return HALL
        for p in self.places:
            if a.cell in p.cells:
                return p.name
        return HALL


@dataclass(frozen=True, slots=True)
class Observation:
    """What the agents sense: where each agent is (a named place or the hall), whether the door
    is open, and the inspection reading. Deliberately no jam or wedge field: both are hidden."""
    places: Tuple[Tuple[str, str], ...]        # (agent, place-or-HALL), sorted by agent
    door_open: bool
    reading: str


def public_observation(state: State) -> Observation:
    """The public observation of an authoritative state (the environment's `observe()`)."""
    return Observation(
        places=tuple(sorted((a.name, state.place_of(a.name)) for a in state.agents)),
        door_open=state.door.is_open,
        reading=state.reading,
    )


@dataclass(frozen=True, slots=True)
class Call:
    """One grounded call. `target` is the place for Goto and the door otherwise; `place` is the
    handle ClearJam shakes from; `partner` the second agent of CooperateOpen."""
    op: Op
    agent: str
    target: str
    partner: Optional[str] = None
    place: Optional[str] = None

    @property
    def skill(self) -> Op:
        return self.op

    @property
    def cost(self) -> int:
        return 1

    def ir_args(self) -> Tuple[str, ...]:
        """The arguments in the true-model IR's parameter order."""
        if self.op is Op.COOPERATE_OPEN:
            return (self.agent, self.target, self.partner or "")
        if self.op is Op.CLEAR_JAM:
            return (self.agent, self.place or "", self.target)
        return (self.agent, self.target)

    def canonical(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"op": str(self.op), "agent": self.agent, "target": self.target}
        if self.partner is not None:
            data["partner"] = self.partner
        if self.place is not None:
            data["place"] = self.place
        return data

    def key(self) -> str:
        return json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))

    def identities(self) -> FrozenSet[str]:
        return frozenset(n for n in (self.agent, self.target, self.partner, self.place)
                         if n is not None)

    def __str__(self) -> str:
        return f"{self.op}({', '.join(self.ir_args())})"


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    description: str

    def is_satisfied_by(self, state: State, /) -> bool:
        return bool(state.agents) and all(state.place_of(a.name) == GOAL for a in state.agents)

    def canonical(self) -> Dict[str, Any]:
        return {"task_id": self.task_id, "description": self.description}


__all__ = ["AgentPose", "Call", "Cell", "DOOR", "Door", "GOAL", "HALL", "HANDLES",
           "HANDLE_LEFT", "HANDLE_RIGHT", "Observation", "Op", "Place", "READING_NONE", "State",
           "Task", "public_observation"]
