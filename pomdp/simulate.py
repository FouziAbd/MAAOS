"""The policy audit: a belief planner simulated on its own tables (thesis phase T8; ADR
`docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 7).

`simulate_policy(tables, planner, ...)` runs seeded episodes on the tables alone:

    start      a state drawn from b0; the belief is `pomdp.belief.initial_belief`
    each call  the planner's `best_action(belief, allowed)`, where `allowed` is the actions
               applicable in the SAMPLED state (the rows that do not lead to a no-op state);
               reward R[s][a], discounted; a successor drawn from T[a][s], an observation from
               Z[a][s'], the exact belief update `pomdp.belief.update`
    stop       at a terminal state, or after `max_calls` calls (counted as capped)

A `ValueError` from `best_action` is a PLANNER FAILURE: it is counted and ends that episode (the
return so far is kept). Sampling uses floats and one `random.Random(seed)`, so a seed fixes the
result.

`audit_policy(tables, policy, ...)` checks that an `AlphaVectorPolicy` was solved from `tables`
(`policy.check`), simulates it and compares the mean with the solver's `value_b0`. It PASSES when
no episode had a planner failure and |mean - value_b0| <= 3 SE + 0.01.

The audit simulates on tables, not through the loop: it detects a policy that does not earn its
own model's value; it does not replace the evaluation on the backend.
"""
from __future__ import annotations

import bisect
import math
import random
import statistics
from dataclasses import dataclass
from typing import List, Tuple

from pomdp.belief import Belief, initial_belief, update
from pomdp.compile import NO_OP_SUFFIX, Row, Tables
from pomdp.policy import AlphaVectorPolicy
from pomdp.services import BeliefPlanner

#: The audit's rule: |mean - value_b0| <= SE_FACTOR * SE + SLACK.
SE_FACTOR = 3
SLACK = 0.01


@dataclass(frozen=True)
class SimulationResult:
    episodes: int
    mean: float                  # mean discounted return
    standard_error: float        # sample standard deviation / sqrt(episodes)
    planner_failures: int        # episodes ended by a ValueError from best_action
    capped: int                  # episodes that ran into max_calls without reaching a terminal


@dataclass(frozen=True)
class AuditResult:
    simulation: SimulationResult
    value_b0: float              # the solver's value at b0 (`AlphaVectorPolicy.value_b0`)
    difference: float            # mean - value_b0
    passes: bool

    @property
    def mean(self) -> float:
        return self.simulation.mean

    @property
    def standard_error(self) -> float:
        return self.simulation.standard_error


class _Sampler:
    """A row as cumulative float weights, for one uniform draw per sample."""
    __slots__ = ("indices", "cumulative")

    def __init__(self, row: Row) -> None:
        self.indices = [i for i, _ in row]
        total = 0.0
        self.cumulative: List[float] = []
        for _, p in row:
            total += float(p)
            self.cumulative.append(total)
        if not self.indices:
            raise ValueError("cannot sample an empty row")

    def draw(self, rng: random.Random) -> int:
        k = bisect.bisect_right(self.cumulative, rng.random() * self.cumulative[-1])
        return self.indices[min(k, len(self.indices) - 1)]


def simulate_policy(tables: Tables, planner: BeliefPlanner, *, episodes: int = 2000,
                    max_calls: int = 50, seed: int = 0) -> SimulationResult:
    """Seeded episodes of `planner` on `tables` (see the module docstring)."""
    if episodes < 1:
        raise ValueError("at least one episode is required")
    if tuple(planner.states) != tables.states or tuple(planner.actions) != tables.actions:
        raise ValueError("the planner's states or actions differ from the tables'")
    n_states, n_actions = len(tables.states), len(tables.actions)
    no_op = [name.endswith(NO_OP_SUFFIX) for name in tables.states]
    allowed: List[Tuple[int, ...]] = [
        tuple(a for a in range(n_actions) if not any(no_op[sp] for sp, _ in tables.T[a][s]))
        for s in range(n_states)]
    terminal = frozenset(tables.terminals)
    start = _Sampler(tables.b0)
    step = [[_Sampler(tables.T[a][s]) for s in range(n_states)] for a in range(n_actions)]
    heard = [[_Sampler(tables.Z[a][s]) if tables.Z[a][s] else None for s in range(n_states)]
             for a in range(n_actions)]
    reward = [[float(r) for r in row] for row in tables.R]
    discount = float(tables.discount)
    b0 = initial_belief(tables)

    rng = random.Random(seed)
    returns: List[float] = []
    failures = capped = 0
    for _ in range(episodes):
        s = start.draw(rng)
        belief: Belief = b0
        total, weight, calls = 0.0, 1.0, 0
        while s not in terminal:
            if calls == max_calls:
                capped += 1
                break
            try:
                a = planner.best_action(belief, allowed[s])
            except ValueError:
                failures += 1
                break
            total += weight * reward[s][a]
            weight *= discount
            sp = step[a][s].draw(rng)
            sampler = heard[a][sp]
            if sampler is None:
                raise ValueError(f"no observation row for ({tables.actions[a]!r}, "
                                 f"{tables.states[sp]!r})")
            o = sampler.draw(rng)
            belief = update(tables, belief, a, o)
            s = sp
            calls += 1
        returns.append(total)
    mean = statistics.fmean(returns)
    se = statistics.stdev(returns) / math.sqrt(len(returns)) if len(returns) > 1 else 0.0
    return SimulationResult(episodes=episodes, mean=mean, standard_error=se,
                            planner_failures=failures, capped=capped)


def audit_policy(tables: Tables, policy: AlphaVectorPolicy, *, episodes: int = 2000,
                 max_calls: int = 50, seed: int = 0) -> AuditResult:
    """Check `policy` against `tables`, simulate it, compare the mean with `value_b0`."""
    policy.check(tables)
    result = simulate_policy(tables, policy, episodes=episodes, max_calls=max_calls, seed=seed)
    difference = result.mean - policy.value_b0
    passes = (result.planner_failures == 0
              and abs(difference) <= SE_FACTOR * result.standard_error + SLACK)
    return AuditResult(simulation=result, value_b0=policy.value_b0, difference=difference,
                       passes=passes)


__all__ = ["AuditResult", "SE_FACTOR", "SLACK", "SimulationResult", "audit_policy",
           "simulate_policy"]
