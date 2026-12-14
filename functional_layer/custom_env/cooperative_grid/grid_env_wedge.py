"""CooperativeGrid-Wedge: the seeded backend of the thesis domain CoopGrid-Wedge-PO (phase T7).

A PettingZoo `ParallelEnv` that wraps `CooperativeGridEnv` (unchanged; `grid_env_po.py` is not
used either) and adds the uncertainty of CoopGrid-Wedge-PO, drawn from one
`numpy.random.Generator` seeded by `reset(seed=...)`:

- the door starts jammed with probability `jam_prior` (the jam is the wrapped backend's own
  flag, set through its public `jammed_at_start` before the base reset);
- a joint PULL by both agents on the handles with the door closed: on a jammed door the base
  does nothing and the door becomes WEDGED (the wrapper's only state of its own); on a free
  door the pull slips (both pulls become NOOP) with probability 1 - `pull_success`;
- a SHAKE by an agent on a handle with the door closed: on a wedged door it succeeds with
  `wedged_shake_success`, on a jammed (not wedged) door with `shake_success`; a successful
  shake passes SHAKE through, so the base clears the jam, and clears the wedge; a failed shake
  becomes NOOP; a shake of a free door draws nothing. A shake gives no reading;
- an eighth primitive `INSPECT` (NOOP for the base): when the inspecting agent stands on no
  handle cell and no goal cell and the door is closed, the step reports a READING,
  `shows_jam` or `shows_free`, telling the truth about the post-step jam with probability
  `inspect_accuracy` (as the rattle of `grid_env_po.py` does); every other step reports `none`.

Everything else, including geometry, routing, the one-cell corridor and termination, is the
wrapped backend's. `door_wedged` (and `snapshot().door_jammed`) are privileged and never in the
reading. The domain adapter copies them into the authoritative `State`, where the public
observation hides them; the V1 loop's own bookkeeping still keys on that state (ADR
`docs/decisions/T7_COOPGRID_WEDGE_PO.md`, "Limits").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .grid_env import NOOP, PULL, SHAKE, Cell, CooperativeGridEnv, GridSnapshot

INSPECT = 7
READING_NONE, READING_JAM, READING_FREE = "none", "shows_jam", "shows_free"


@dataclass(frozen=True)
class Parameters:
    """The true probabilities (the T7 chosen configuration)."""
    jam_prior: float = 1 / 2
    pull_success: float = 9 / 10
    shake_success: float = 7 / 10
    wedged_shake_success: float = 1 / 10
    inspect_accuracy: float = 17 / 20


class CooperativeGridWedgeEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "cooperative_grid_wedge_v0",
                "render_fps": 3}

    def __init__(self, render_mode: Optional[str] = None, *,
                 parameters: Parameters = Parameters(), max_steps: int = 200,
                 render_fps: Optional[int] = None) -> None:
        self.parameters = parameters
        self._env = CooperativeGridEnv(render_mode=render_mode, jammed_at_start=False,
                                       max_steps=max_steps, render_fps=render_fps)
        self.render_mode = render_mode
        self.possible_agents: List[str] = list(self._env.possible_agents)
        self.agents: List[str] = []
        self.observation_spaces = self._env.observation_spaces
        self.action_spaces = {a: spaces.Discrete(INSPECT + 1) for a in self.possible_agents}
        self.places = self._env.places
        self._rng = np.random.default_rng(0)
        self._wedged = False
        self._reading = READING_NONE

    # ── PettingZoo API ────────────────────────────────────────────────────────────────
    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._env.jammed_at_start = bool(self._rng.random() < self.parameters.jam_prior)
        self._wedged = False
        self._reading = READING_NONE
        out = self._env.reset(seed=seed, options=options)
        self.agents = list(self._env.agents)
        return out

    def step(self, actions: Dict[str, int]):
        joint = {a: int(actions.get(a, NOOP)) for a in self.possible_agents}
        env = self._env
        p = self.parameters
        closed = not env.door_open
        on_handle = {a: env.position(a) in env.handle_cells.values() for a in self.possible_agents}
        inspecting = [a for a in self.possible_agents if joint[a] == INSPECT]
        for a in inspecting:
            joint[a] = NOOP
        pulling = [a for a in self.possible_agents if joint[a] == PULL]
        if len(pulling) == 2 and all(on_handle[a] for a in pulling) and closed:
            if env.door_jammed:
                self._wedged = True
            elif self._rng.random() >= p.pull_success:
                for a in pulling:
                    joint[a] = NOOP
        shaken = [a for a in self.possible_agents if joint[a] == SHAKE and on_handle[a] and closed]
        if shaken and env.door_jammed:
            success = p.wedged_shake_success if self._wedged else p.shake_success
            if self._rng.random() < success:
                self._wedged = False
            else:
                for a in shaken:
                    joint[a] = NOOP
        observations, rewards, terminations, truncations, infos = env.step(joint)
        self._reading = READING_NONE
        readable = [a for a in inspecting if not on_handle[a]
                    and env.position(a) not in env.goal_cells]
        if readable and closed:                 # an inspecting agent stands still this step
            truth = READING_JAM if env.door_jammed else READING_FREE
            lie = READING_FREE if truth == READING_JAM else READING_JAM
            self._reading = truth if self._rng.random() < p.inspect_accuracy else lie
        for info in infos.values():
            info["reading"] = self._reading
        self.agents = list(env.agents)
        return observations, rewards, terminations, truncations, infos

    def render(self):
        return self._env.render()

    def close(self) -> None:
        self._env.close()

    # ── backend services (the skill layer's view, as in CooperativeGridEnv) ──────────
    def snapshot(self) -> GridSnapshot:
        return self._env.snapshot()

    @property
    def last_reading(self) -> str:
        """The inspection reading of the last step (`none` unless that step was a readable
        inspection)."""
        return self._reading

    @property
    def door_wedged(self) -> bool:
        """PRIVILEGED: the hidden wedge (frequency check and evaluation only)."""
        return self._wedged

    def route(self, agent: str, targets: Tuple[Cell, ...]) -> Optional[List[int]]:
        return self._env.route(agent, targets)

    def annotate(self, caption: str) -> None:
        self._env.annotate(caption)


__all__ = ["CooperativeGridWedgeEnv", "INSPECT", "Parameters", "READING_FREE", "READING_JAM",
           "READING_NONE"]
