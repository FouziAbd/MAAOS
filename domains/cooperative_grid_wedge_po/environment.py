"""Domain `cooperative_grid_wedge_po` — the environment (BACKEND-BOUNDARY role).

The adapter over the seeded, stochastic backend
`functional_layer/custom_env/cooperative_grid/grid_env_wedge.py` (imported inside
`make_environment()`). One call runs several primitive steps:

    Goto      the backend's own route to the handle; no route (the corridor is blocked by the
              other agent) is a refusal before any step
    Enter     the backend's route to the goal cells
    CooperateOpen  one joint PULL; success iff the door is open afterwards (a jam, which the
              pull wedges, or a slip leaves it shut)
    ClearJam  one SHAKE by the agent; success means the shake was performed — whether it freed
              the door is hidden, and a shake gives no reading
    Inspect   from the hall with the door closed: one INSPECT step and a success, with the
              backend's reading; from a named place or with the door open: refused before any
              step

The authoritative `State` is read fresh after every attempt, with the hidden jam and wedge and the
reading of the backend's last primitive step. Episodes are reproducible: a reset without a seed
uses the environment's seed.

`observe()` is the public channel: `types.public_observation(state)`, which has no jam or wedge
field.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Tuple

from kit import EnvironmentBase
from shared.execution import FailureStateClass

from .types import (
    DOOR,
    GOAL,
    HALL,
    READING_NONE,
    AgentPose,
    Call,
    Cell,
    Door,
    Observation,
    Op,
    Place,
    State,
    public_observation,
)


class _Snapshot(Protocol):
    positions: Tuple[Tuple[str, int, int], ...]
    door_cell: Cell
    door_open: bool
    door_jammed: bool
    places: Tuple[Tuple[str, Tuple[Cell, ...]], ...]
    terminated: bool
    truncated: bool


class GridWedgeBackend(Protocol):
    possible_agents: List[str]

    @property
    def last_reading(self) -> str: ...
    @property
    def door_wedged(self) -> bool: ...
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> object: ...
    def step(self, actions: Dict[str, int]) -> object: ...
    def snapshot(self) -> _Snapshot: ...
    def route(self, agent: str, targets: Tuple[Cell, ...]) -> Optional[List[int]]: ...
    def annotate(self, caption: str) -> None: ...
    def render(self) -> object: ...
    def close(self) -> None: ...


_NOOP, _PULL, _SHAKE, _INSPECT = 0, 5, 6, 7    # grid_env.py codes; INSPECT is grid_env_wedge.py's


class Environment(EnvironmentBase[State, Call]):
    call_type = Call

    def __init__(self, backend: GridWedgeBackend, seed: int) -> None:
        super().__init__()
        self._backend = backend
        self._seed = seed

    def close(self) -> None:
        self._backend.close()

    def _reset(self, seed: Optional[int]) -> State:
        self._backend.reset(seed=self._seed if seed is None else seed)
        return self._read(READING_NONE)

    def _is_terminal(self, state: State) -> bool:
        return state.episode_over

    def _observe(self, state: State) -> Observation:
        return public_observation(state)

    def _attempt(self, call: Call, pre: State):
        self._backend.annotate(str(call))
        if call.op is Op.GOTO:
            return self._walk(call, pre, call.target)
        if call.op is Op.ENTER:
            return self._walk(call, pre, GOAL)
        if call.op is Op.COOPERATE_OPEN:
            partner = call.partner if call.partner is not None else call.agent
            self._backend.step(self._joint({call.agent: _PULL, partner: _PULL}))
            self.note_primitive_steps(1)
            post = self._read()
            if post.door.is_open:
                return self.succeeded(call, pre, post)
            return self.failed(call, pre, post, detail="the door did not move",
                               failure_class=None if not post.same_world(pre)
                               else FailureStateClass.UNCHANGED)
        if call.op is Op.INSPECT:
            if pre.place_of(call.agent) != HALL or pre.door.is_open:
                return self.failed(call, pre, self._read(),
                                   detail="the door can be inspected only from the hall while "
                                          "it is closed",
                                   failure_class=FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION)
            self._backend.step(self._joint({call.agent: _INSPECT}))
            self.note_primitive_steps(1)
            return self.succeeded(call, pre, self._read())
        self._backend.step(self._joint({call.agent: _SHAKE}))
        self.note_primitive_steps(1)
        return self.succeeded(call, pre, self._read())

    def _render(self, state: State) -> object:
        return self._backend.render()

    def _walk(self, call: Call, pre: State, place: str):
        targets = pre.cells_of(place)
        path = self._backend.route(call.agent, targets) if targets else None
        if path is None:
            return self.failed(call, pre, self._read(),
                               detail=f"no free path to {place}",
                               failure_class=FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION)
        for move in path:
            self._backend.step(self._joint({call.agent: move}))
            self.note_primitive_steps(1)
        post = self._read()
        if post.place_of(call.agent) == place:
            return self.succeeded(call, pre, post)
        moved = not post.same_world(pre)
        return self.failed(call, pre, post, detail="the walk did not end at the place",
                           failure_class=None if moved else FailureStateClass.UNCHANGED)

    def _joint(self, actions: Dict[str, int]) -> Dict[str, int]:
        return {a: actions.get(a, _NOOP) for a in self._backend.possible_agents}

    def _read(self, reading: Optional[str] = None) -> State:
        snap = self._backend.snapshot()
        agents = tuple(AgentPose(name, x, y) for name, x, y in snap.positions)
        dx, dy = snap.door_cell
        door = Door(DOOR, dx, dy, is_open=snap.door_open, jammed=snap.door_jammed,
                    wedged=self._backend.door_wedged)
        places = tuple(Place(name, tuple(cells)) for name, cells in snap.places)
        return State(agents=agents, door=door, places=places,
                     reading=self._backend.last_reading if reading is None else reading,
                     episode_over=snap.terminated or snap.truncated)


def make_environment(render_mode: Optional[str] = None, *, seed: int = 0,
                     parameters: Optional[object] = None,
                     render_fps: Optional[int] = None) -> Environment:
    """A fresh environment over a fresh seeded backend (imported HERE). Headless by default.
    `parameters` is a `grid_env_wedge.Parameters` (default: the true model's values)."""
    from functional_layer.custom_env.cooperative_grid.grid_env_wedge import (
        CooperativeGridWedgeEnv,
        Parameters,
    )

    if parameters is not None and not isinstance(parameters, Parameters):
        raise TypeError(f"parameters must be a grid_env_wedge.Parameters, got {parameters!r}")
    chosen = parameters if isinstance(parameters, Parameters) else Parameters()
    return Environment(CooperativeGridWedgeEnv(render_mode=render_mode, parameters=chosen,
                                               render_fps=render_fps), seed=seed)


__all__ = ["Environment", "GridWedgeBackend", "make_environment"]
