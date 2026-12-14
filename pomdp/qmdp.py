"""QMDP: the fully observable relaxation's action values, applied to a belief (T6 baseline).

`q_values(tables)` solves the MDP that `tables` define when the state is observed, by value
iteration in the stdlib: Q(s, a) = R(s, a) + discount * sum_s' T(s' | s, a) * V(s'), with
V(s) = max_a Q(s, a) and V = 0 at the terminal states. `QmdpPolicy.best_action(belief)` is then
argmax_a sum_s belief(s) * Q(s, a) (Littman, Cassandra and Kaelbling, 1995).

This is NOT the same as applying the alpha vectors of a point-based solution of the relaxation
(`pomdp.policy.AlphaVectorPolicy` over `mdp_policy.json`) to a belief. Those vectors are lower
bounds that are tight only at the states the solver visited, and there need not be one for every
action, so their argmax over a belief is not the QMDP action.

QMDP assumes all uncertainty disappears after one step: it never acts only to gain information,
and its value at a belief is an upper bound on the POMDP's.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Optional, Sequence, Tuple

from pomdp.compile import Number, Tables

TIE_TOLERANCE = 1e-9


def q_values(tables: Tables, *, tolerance: float = 1e-12, max_sweeps: int = 100_000
             ) -> Tuple[Tuple[float, ...], ...]:
    """Q[s][a] of the fully observable relaxation of `tables`, to `tolerance` in the sup norm of
    successive value functions. Raises `ValueError` if it does not converge in `max_sweeps`
    (a discount of 1 with rewards that do not vanish)."""
    states, actions = range(len(tables.states)), range(len(tables.actions))
    discount = float(tables.discount)
    terminal = frozenset(tables.terminals)
    reward = [[float(tables.R[s][a]) for a in actions] for s in states]
    successors = [[[(sp, float(p)) for sp, p in tables.T[a][s]] for a in actions] for s in states]
    value = [0.0] * len(states)
    for _ in range(max_sweeps):
        q = [[reward[s][a] + discount * sum(p * value[sp] for sp, p in successors[s][a])
              for a in actions] for s in states]
        new = [0.0 if s in terminal else max(q[s]) for s in states]
        change = max(abs(x - y) for x, y in zip(value, new))
        value = new
        if change <= tolerance:
            return tuple(tuple(row) for row in q)
    raise ValueError(f"value iteration did not converge in {max_sweeps} sweeps")


@dataclass(frozen=True)
class QmdpPolicy:
    """The QMDP action chooser over the states and actions of the tables it was solved from."""
    states: Tuple[str, ...]
    actions: Tuple[str, ...]
    q: Tuple[Tuple[float, ...], ...]         # q[s][a]

    @classmethod
    def solve(cls, tables: Tables) -> "QmdpPolicy":
        return cls(states=tables.states, actions=tables.actions, q=q_values(tables))

    def action_value(self, belief: Sequence[Number], action: int) -> float:
        if len(belief) != len(self.states):
            raise ValueError("belief length does not match the policy")
        return sum(float(b) * self.q[s][action] for s, b in enumerate(belief) if b != 0)

    def value(self, belief: Sequence[Number]) -> float:
        """max_a sum_s belief(s) Q(s, a): an upper bound on the POMDP value at `belief`."""
        return max(self.action_value(belief, a) for a in range(len(self.actions)))

    def best_action(self, belief: Sequence[Number],
                    allowed: Optional[Collection[int]] = None) -> int:
        """The first action, in table order, whose value is maximal (within `TIE_TOLERANCE`, so a
        mathematical tie is not decided by rounding), optionally among `allowed` actions."""
        best: Optional[Tuple[float, int]] = None
        for action in range(len(self.actions)):
            if allowed is not None and action not in allowed:
                continue
            v = self.action_value(belief, action)
            if best is None or v > best[0] + TIE_TOLERANCE:
                best = (v, action)
        if best is None:
            raise ValueError("no allowed action")
        return best[1]


__all__ = ["QmdpPolicy", "TIE_TOLERANCE", "q_values"]
