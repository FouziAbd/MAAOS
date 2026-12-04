"""Replay of an alpha-vector policy solved offline in Julia (`julia/solve_tables.jl`).

The policy artifact records the three ordered lists (states, actions, observations) and the
`model` block of the tables it was solved from. `AlphaVectorPolicy.check(tables)` compares them
with the tables it is applied to and raises `PolicyMismatch` on any difference, so a policy can
never be silently applied to renumbered tables (ADR T1 decision 5).

`best_action` follows POMDPTools' `action(::AlphaVectorPolicy, b)`: the action of the first alpha
vector with the maximal dot product.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Optional, Sequence, Tuple

from pomdp.compile import Number, Tables

FORMAT = "maaos-alpha-policy/1"


class PolicyMismatch(ValueError):
    """The policy was solved from different tables than the ones it is applied to."""


@dataclass(frozen=True)
class AlphaVectorPolicy:
    model: Mapping[str, str]
    states: Tuple[str, ...]
    actions: Tuple[str, ...]
    observations: Tuple[str, ...]
    alphas: Tuple[Tuple[float, ...], ...]
    alpha_actions: Tuple[int, ...]          # action index of each alpha vector
    value_b0: float
    solver: Mapping[str, Any]

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "AlphaVectorPolicy":
        if data.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} document")
        actions = tuple(data["actions"])
        alphas = tuple(tuple(float(x) for x in alpha) for alpha in data["alphas"])
        if len(alphas) != len(data["alpha_actions"]):
            raise ValueError("one action per alpha vector is required")
        if any(len(alpha) != len(data["states"]) for alpha in alphas):
            raise ValueError("every alpha vector has one entry per state")
        return cls(
            model=dict(data["model"]),
            states=tuple(data["states"]),
            actions=actions,
            observations=tuple(data["observations"]),
            alphas=alphas,
            alpha_actions=tuple(actions.index(a) for a in data["alpha_actions"]),
            value_b0=float(data["value_b0"]),
            solver=dict(data["solver"]),
        )

    def check(self, tables: Tables) -> None:
        for what, mine, theirs in (("model", dict(self.model), dict(tables.model)),
                                   ("states", self.states, tables.states),
                                   ("actions", self.actions, tables.actions),
                                   ("observations", self.observations, tables.observations)):
            if mine != theirs:
                raise PolicyMismatch(f"the policy's {what} differ from the tables'")

    def _dot(self, alpha: Sequence[float], belief: Sequence[Number]) -> float:
        if len(belief) != len(alpha):
            raise ValueError("belief length does not match the policy")
        return sum(float(b) * x for b, x in zip(belief, alpha) if b != 0)

    def value(self, belief: Sequence[Number]) -> float:
        return max(self._dot(alpha, belief) for alpha in self.alphas)

    def best_action(self, belief: Sequence[Number],
                    allowed: Optional[Collection[int]] = None) -> int:
        """The action of the first maximal alpha vector, optionally among `allowed` actions."""
        best: Optional[Tuple[float, int]] = None
        for alpha, action in zip(self.alphas, self.alpha_actions):
            if allowed is not None and action not in allowed:
                continue
            v = self._dot(alpha, belief)
            if best is None or v > best[0]:
                best = (v, action)
        if best is None:
            raise ValueError("no alpha vector belongs to an allowed action")
        return best[1]
