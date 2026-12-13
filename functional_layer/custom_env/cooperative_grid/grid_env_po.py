"""CooperativeGrid-PO: the seeded, stochastic, partially observable version of the backend.

A PettingZoo `ParallelEnv` that wraps `CooperativeGridEnv` (unchanged) and adds exactly the
uncertainty of the thesis domain CoopGrid-Jam-PO (ADR T1 decision 7), drawn from one
`numpy.random.Generator` seeded by `reset(seed=...)`:

- the door starts jammed with probability `jam_prior`;
- a joint PULL that would open the door (both agents on the handles, door closed, not jammed)
  slips with probability 1 - `pull_success`: both pulls become NOOP;
- a SHAKE on a jammed door slips with probability 1 - `shake_success` (it becomes NOOP and the
  jam stays);
- after a performed SHAKE (the agent on a handle, the door closed) the shaking agent feels a
  RATTLE: `rattle_jam` or `rattle_free`, telling the truth about the post-step jam with
  probability `rattle_accuracy`; every other step reports `none`.

Everything else, including geometry, routing, the one-cell corridor and termination, is the
wrapped backend's. `parameters` is the ground truth the T5 frequency check compares the compiled
tables against; the jam itself stays in `snapshot()` (privileged) and never in the rattle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from pettingzoo import ParallelEnv

from .grid_env import NOOP, PULL, SHAKE, Cell, CooperativeGridEnv, GridSnapshot

RATTLE_NONE, RATTLE_JAM, RATTLE_FREE = "none", "rattle_jam", "rattle_free"


@dataclass(frozen=True)
class Parameters:
    """The true probabilities (ADR T1 decision 7 design defaults)."""
    jam_prior: float = 1 / 2
    pull_success: float = 9 / 10
    shake_success: float = 7 / 10
    rattle_accuracy: float = 17 / 20


class CooperativeGridPOEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "cooperative_grid_po_v0",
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
        self.action_spaces = self._env.action_spaces
        self.places = self._env.places
        self._rng = np.random.default_rng(0)
        self._rattle = RATTLE_NONE

    # ── PettingZoo API ────────────────────────────────────────────────────────────────
    def observation_space(self, agent: str):
        return self._env.observation_space(agent)

    def action_space(self, agent: str):
        return self._env.action_space(agent)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._env.jammed_at_start = bool(self._rng.random() < self.parameters.jam_prior)
        self._rattle = RATTLE_NONE
        out = self._env.reset(seed=seed, options=options)
        self.agents = list(self._env.agents)
        return out

    def step(self, actions: Dict[str, int]):
        joint = {a: int(actions.get(a, NOOP)) for a in self.possible_agents}
        env = self._env
        closed = not env.door_open
        on_handle = {a: env.position(a) in env.handle_cells.values() for a in self.possible_agents}
        pulling = [a for a in self.possible_agents if joint[a] == PULL]
        if (len(pulling) == 2 and all(on_handle[a] for a in pulling) and closed
                and not env.door_jammed
                and self._rng.random() >= self.parameters.pull_success):
            for a in pulling:
                joint[a] = NOOP
        shaken = [a for a in self.possible_agents if joint[a] == SHAKE and on_handle[a] and closed]
        if shaken and env.door_jammed and self._rng.random() >= self.parameters.shake_success:
            for a in shaken:
                joint[a] = NOOP
        observations, rewards, terminations, truncations, infos = env.step(joint)
        if shaken:
            truth = RATTLE_JAM if env.door_jammed else RATTLE_FREE
            lie = RATTLE_FREE if truth == RATTLE_JAM else RATTLE_JAM
            honest = self._rng.random() < self.parameters.rattle_accuracy
            self._rattle = truth if honest else lie
        else:
            self._rattle = RATTLE_NONE
        for info in infos.values():
            info["rattle"] = self._rattle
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
    def last_rattle(self) -> str:
        """The rattle reading of the last step (`none` unless that step performed a shake)."""
        return self._rattle

    def route(self, agent: str, targets: Tuple[Cell, ...]) -> Optional[List[int]]:
        return self._env.route(agent, targets)

    def annotate(self, caption: str) -> None:
        self._env.annotate(caption)


__all__ = ["CooperativeGridPOEnv", "Parameters", "RATTLE_FREE", "RATTLE_JAM", "RATTLE_NONE"]
