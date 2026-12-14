"""Phase T6 evaluation harness: the baselines on paired seeds, through the real executive loop
(not a test module).

Four conditions on `cooperative_grid_po`, each assembled from the declared package:

    twin+symbolic_primary     the T5 twin (ProjectionTrack + bfs_plan), V1 three-strike halt
    twin+advisory_two_track   the twin with the hand-written recovery heuristic (shake after
                              repeated failed pulls)
    pomdp+belief_aware        the declared runtime: belief track + NativeSARSOP POMDP policy of
                              the TRUE model (the reference upper bound) + BeliefAwarePolicy
    qmdp+belief_aware         the same with QMDP: the action values of the fully observable
                              relaxation (value iteration on the tables) applied to the belief

Seeds are paired: the same seed draws the same initial jam for every condition (later draws
depend on the calls made). The discounted return is computed for EVALUATION ONLY from the true
model's reward table on the trace's privileged pre-states; nothing in the runtime reads it.

    python -B -m tests.t6_evaluation [--seeds 40] [--first 0]
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from app.assembly import assemble_loop
from domains.cooperative_grid_po import (
    DOMAIN,
    pomdp_services,
    true_tables,
    twin_services,
    twin_track,
)
from domains.cooperative_grid_po.environment import make_environment
from domains.cooperative_grid_po.observation import ENCODER
from domains.cooperative_grid_po.types import HALL, State
from pomdp.ground import state_text
from runtime.loop import EpisodeOutcome
from runtime.policies import BeliefAwarePolicy
from shared.orchestration_config import OrchestrationConfig, OrchestrationPolicy

CONDITIONS: Tuple[str, ...] = (
    "twin+symbolic_primary",
    "twin+advisory_two_track",
    "pomdp+belief_aware",
    "qmdp+belief_aware",
)


def _loop(condition: str, seed: int):
    env = make_environment(seed=seed)
    if condition == "twin+symbolic_primary":
        return assemble_loop(DOMAIN, config=OrchestrationConfig(policy=OrchestrationPolicy.SYMBOLIC_PRIMARY),
                             environment=env, domain=twin_services(), symbolic_track=twin_track())
    if condition == "twin+advisory_two_track":
        return assemble_loop(DOMAIN, config=OrchestrationConfig(policy=OrchestrationPolicy.ADVISORY_TWO_TRACK),
                             environment=env, domain=twin_services(), symbolic_track=twin_track())
    if condition == "pomdp+belief_aware":
        return assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=env)
    if condition == "qmdp+belief_aware":
        return assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=env,
                             domain=pomdp_services("qmdp"))
    raise ValueError(f"unknown condition {condition!r}; known: {CONDITIONS}")


def literal_state(state: State) -> frozenset:
    """The IR literal state of an authoritative state — PRIVILEGED (the jam included)."""
    lits = {("at", (a.name, state.place_of(a.name))) for a in state.agents
            if state.place_of(a.name) != HALL}
    if state.door.is_open:
        lits.add(("open", ("door",)))
    if state.door.jammed:
        lits.add(("jammed", ("door",)))
    return frozenset(lits)


@dataclass(frozen=True)
class Episode:
    condition: str
    seed: int
    outcome: EpisodeOutcome
    executive_steps: int
    primitive_steps: int
    discrepancies: int
    faults: int
    discounted_return: float
    jammed_at_start: bool
    executed: Tuple[str, ...]


def run(condition: str, seed: int) -> Episode:
    loop = _loop(condition, seed)
    result = loop.run()
    tables = true_tables()
    states = {name: i for i, name in enumerate(tables.states)}
    actions = {name: i for i, name in enumerate(tables.actions)}
    discount = float(tables.discount)
    total, weight = 0.0, 1.0
    executed: List[str] = []
    for entry in result.history.entries:
        if entry.execution is None or entry.selected_call is None:
            continue
        name = ENCODER.action_name(entry.selected_call)
        s = states[state_text(literal_state(entry.pre_state))]
        total += weight * float(tables.R[s][actions[name]])
        weight *= discount
        executed.append(name)
    first = result.history.entries[0].pre_state
    return Episode(
        condition=condition, seed=seed, outcome=result.outcome,
        executive_steps=loop.executive_steps_charged, primitive_steps=loop.primitive_steps_charged,
        discrepancies=len(result.discrepancies),
        faults=sum(len(e.faults) for e in result.history.entries),
        discounted_return=total, jammed_at_start=first.door.jammed, executed=tuple(executed),
    )


def run_all(seeds: Sequence[int], conditions: Sequence[str] = CONDITIONS) -> Dict[str, List[Episode]]:
    return {c: [run(c, s) for s in seeds] for c in conditions}


def bootstrap_ci(values: Sequence[float], *, seed: int = 2026, resamples: int = 2000
                 ) -> Tuple[float, float]:
    """Percentile bootstrap 95% interval of the mean (stdlib, fixed seed)."""
    rnd = random.Random(seed)
    means = sorted(statistics.fmean(rnd.choices(values, k=len(values))) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def mean_and_se(values: Sequence[float]) -> Tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values) / len(values) ** 0.5


def _count(episodes: Sequence[Episode], outcome: EpisodeOutcome) -> int:
    return sum(e.outcome is outcome for e in episodes)


def table(results: Dict[str, List[Episode]]) -> str:
    rows = ["| Condition | Goal | Halted | Faulted | Budget | Executive steps | Primitive steps "
            "| Discrepancies | Discounted return [95% CI] |",
            "|---|---|---|---|---|---|---|---|---|"]
    for condition, episodes in results.items():
        returns = [e.discounted_return for e in episodes]
        lo, hi = bootstrap_ci(returns)
        halted = (_count(episodes, EpisodeOutcome.HALTED_REPEATED_FAILURE)
                  + _count(episodes, EpisodeOutcome.HALTED_NO_PLAN))
        rows.append(
            f"| {condition} | {_count(episodes, EpisodeOutcome.GOAL_REACHED)}/{len(episodes)} "
            f"| {halted} | {_count(episodes, EpisodeOutcome.FAULTED)} "
            f"| {_count(episodes, EpisodeOutcome.BUDGET_EXHAUSTED)} "
            f"| {statistics.fmean(e.executive_steps for e in episodes):.2f} "
            f"| {statistics.fmean(e.primitive_steps for e in episodes):.2f} "
            f"| {sum(e.discrepancies for e in episodes)} "
            f"| {statistics.fmean(returns):.4f} [{lo:.4f}, {hi:.4f}] |")
    return "\n".join(rows)


def paired_differences(results: Dict[str, List[Episode]], reference: str = "pomdp+belief_aware"
                       ) -> str:
    lines = []
    for condition, episodes in results.items():
        if condition == reference:
            continue
        diffs = [a.discounted_return - b.discounted_return
                 for a, b in zip(results[reference], episodes)]
        lo, hi = bootstrap_ci(diffs)
        lines.append(f"- {reference} − {condition}: {statistics.fmean(diffs):+.4f} "
                     f"[{lo:+.4f}, {hi:+.4f}]")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args(argv)
    seeds = range(args.first, args.first + args.seeds)
    results = run_all(seeds)
    jammed = sum(e.jammed_at_start for e in results[CONDITIONS[0]])
    out(f"Seeds {args.first}-{args.first + args.seeds - 1} ({jammed} start jammed), paired:\n")
    out(table(results))
    out("\nPaired differences in discounted return, 95% bootstrap CI:\n")
    out(paired_differences(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
