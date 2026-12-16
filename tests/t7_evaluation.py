"""Phase T7 evaluation harness: CoopGrid-Wedge-PO on paired seeds, through the real executive
loop on the real backend (not a test module).

Five conditions, each assembled from the declared package `cooperative_grid_wedge_po`:

    pomdp+belief_aware       the declared runtime: belief track + NativeSARSOP policy of the TRUE
                             model + BeliefAwarePolicy
    qmdp+belief_aware        the same with QMDP over the true tables (never inspects)
    untrained+belief_aware   the same IR with every parameter at its prior mean: its own solved
                             policy and its own belief update, in the true world
    twin+advisory_two_track  the deterministic twin with the hand-written recovery advice (shake
                             after a failed pull). NOT a blind baseline: the V1 failure counter
                             that times the advice is keyed on the authoritative world key, which
                             holds the hidden jam and wedge (`shake_timing` measures it)
    twin+symbolic_primary    the twin, V1 three-strike halt

Seeds are paired: the same seed draws the same initial jam for every condition (later draws
depend on the calls made). The discounted return is computed for EVALUATION ONLY from the true
model's reward table on the trace's privileged pre-states (jam and wedge included); nothing in
the runtime reads it. The reporting helpers are `tests/t6_evaluation.py`'s.

    python -B -m tests.t7_evaluation [--seeds 2000] [--first 0]
"""
from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from app.assembly import assemble_loop
from domains.cooperative_grid_wedge_po import (
    DOMAIN,
    composition,
    solved_policy,
    true_tables,
    twin_services,
    twin_track,
)
from domains.cooperative_grid_wedge_po.environment import make_environment
from domains.cooperative_grid_wedge_po.observation import ENCODER
from domains.cooperative_grid_wedge_po.types import HALL, State
from pomdp.ground import state_text
from runtime.loop import EpisodeOutcome
from runtime.policies import BeliefAwarePolicy
from shared.orchestration_config import OrchestrationConfig, OrchestrationPolicy
from tests.t6_evaluation import bootstrap_ci, mean_and_se, paired_differences, table

REFERENCE = "pomdp+belief_aware"
CONDITIONS: Tuple[str, ...] = (
    "pomdp+belief_aware",
    "qmdp+belief_aware",
    "untrained+belief_aware",
    "twin+advisory_two_track",
    "twin+symbolic_primary",
)


def _loop(condition: str, seed: int):
    env = make_environment(seed=seed)
    if condition == "pomdp+belief_aware":
        return assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=env)
    if condition == "qmdp+belief_aware":
        return assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=env,
                             **composition("qmdp"))
    if condition == "untrained+belief_aware":
        return assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=env,
                             **composition("untrained"))
    if condition == "twin+advisory_two_track":
        return assemble_loop(DOMAIN, config=OrchestrationConfig(policy=OrchestrationPolicy.ADVISORY_TWO_TRACK),
                             environment=env, domain=twin_services(), symbolic_track=twin_track())
    if condition == "twin+symbolic_primary":
        return assemble_loop(DOMAIN, config=OrchestrationConfig(policy=OrchestrationPolicy.SYMBOLIC_PRIMARY),
                             environment=env, domain=twin_services(), symbolic_track=twin_track())
    raise ValueError(f"unknown condition {condition!r}; known: {CONDITIONS}")


def literal_state(state: State) -> frozenset:
    """The IR literal state of an authoritative state — PRIVILEGED (jam and wedge included)."""
    lits = {("at", (a.name, state.place_of(a.name))) for a in state.agents
            if state.place_of(a.name) != HALL}
    if state.door.is_open:
        lits.add(("open", ("door",)))
    if state.door.jammed:
        lits.add(("jammed", ("door",)))
    if state.door.wedged:
        lits.add(("wedged", ("door",)))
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
    hall_agents: Tuple[int, ...]       # agents in the hall before each executed call
    jammed_before: Tuple[bool, ...]    # PRIVILEGED: the hidden jam before each executed call


def run(condition: str, seed: int) -> Episode:
    return measure(_loop(condition, seed), condition, seed)


def measure(loop, condition: str, seed: int) -> Episode:
    """Run a built loop of CoopGrid-Wedge-PO once and measure the episode, labelled `condition`
    and `seed`. The discounted return is computed from the TRUE model's reward table on the
    trace's privileged pre-states, for evaluation only, whatever model the loop planned with."""
    result = loop.run()
    tables = true_tables()
    states = {name: i for i, name in enumerate(tables.states)}
    actions = {name: i for i, name in enumerate(tables.actions)}
    discount = float(tables.discount)
    total, weight = 0.0, 1.0
    executed: List[str] = []
    hall: List[int] = []
    jammed: List[bool] = []
    for entry in result.history.entries:
        if entry.execution is None or entry.selected_call is None:
            continue
        name = ENCODER.action_name(entry.selected_call)
        pre = entry.pre_state
        s = states[state_text(literal_state(pre))]
        total += weight * float(tables.R[s][actions[name]])
        weight *= discount
        executed.append(name)
        hall.append(sum(pre.place_of(a.name) == HALL for a in pre.agents))
        jammed.append(pre.door.jammed)
    first = result.history.entries[0].pre_state
    return Episode(
        condition=condition, seed=seed, outcome=result.outcome,
        executive_steps=loop.executive_steps_charged, primitive_steps=loop.primitive_steps_charged,
        discrepancies=len(result.discrepancies),
        faults=sum(len(e.faults) for e in result.history.entries),
        discounted_return=total, jammed_at_start=first.door.jammed, executed=tuple(executed),
        hall_agents=tuple(hall), jammed_before=tuple(jammed),
    )


def run_all(seeds: Sequence[int], conditions: Sequence[str] = CONDITIONS
            ) -> Dict[str, List[Episode]]:
    return {c: [run(c, s) for s in seeds] for c in conditions}


def paired(results: Dict[str, List[Episode]], a: str, b: str) -> Tuple[float, float, float]:
    """Mean paired difference a − b of the discounted return and its 95% bootstrap CI."""
    diffs = [x.discounted_return - y.discounted_return for x, y in zip(results[a], results[b])]
    lo, hi = bootstrap_ci(diffs)
    return statistics.fmean(diffs), lo, hi


def goal_rate(episodes: Sequence[Episode]) -> float:
    return sum(e.outcome is EpisodeOutcome.GOAL_REACHED for e in episodes) / len(episodes)


def shake_timing(episodes: Sequence[Episode]) -> Tuple[int, int, int, int]:
    """(shakes, of them on a jammed door, pulls after the episode's first shake, of them on a
    free door). PRIVILEGED, for evaluation only. A condition where every shake meets a jammed
    door and every later pull a free one is timing its calls by the hidden state."""
    shakes = on_jam = pulls = on_free = 0
    for episode in episodes:
        began = False
        for name, jam in zip(episode.executed, episode.jammed_before):
            if name.startswith("ClearJam"):
                began = True
                shakes += 1
                on_jam += jam
            elif name.startswith("CooperateOpen") and began:
                pulls += 1
                on_free += not jam
    return shakes, on_jam, pulls, on_free


def main(argv: Sequence[str] | None = None, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args(argv)
    seeds = range(args.first, args.first + args.seeds)
    results = run_all(seeds)
    jammed = sum(e.jammed_at_start for e in results[CONDITIONS[0]])
    out(f"Seeds {args.first}-{args.first + args.seeds - 1} ({jammed} start jammed), paired:\n")
    out(table(results))
    out("\nPaired differences in discounted return, 95% bootstrap CI:\n")
    out(paired_differences(results, REFERENCE))
    mean, se = mean_and_se([e.discounted_return for e in results[REFERENCE]])
    value = solved_policy().value_b0
    out(f"\n{REFERENCE}: mean return {mean:.4f} (SE {se:.4f}); value_b0 {value:.4f}; "
        f"|mean − value_b0| = {abs(mean - value):.4f} = {abs(mean - value) / se:.2f} SE")
    out(f"QMDP goal rate {goal_rate(results['qmdp+belief_aware']):.4f}; episodes that inspect: "
        + ", ".join(f"{c} {sum(any(x.startswith('Inspect') for x in e.executed) for e in eps)}"
                    for c, eps in results.items()))
    out("\nShake timing against the hidden jam (privileged): shakes (on a jammed door); pulls "
        "after the first shake (on a free door):")
    for c, eps in results.items():
        shakes, on_jam, pulls, on_free = shake_timing(eps)
        out(f"  {c}: {shakes} ({on_jam}); {pulls} ({on_free})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
