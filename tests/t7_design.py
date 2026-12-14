"""T7 design: choose the CoopGrid-Wedge-PO numbers from a fixed grid by a rule fixed in advance
(opt-in, needs Julia; not a test module; writes nothing into the repository).

The grid (twelve configurations; the other parameters fixed at `jam_prior` 1/2,
`pull_success` 9/10, `shake_success` 7/10, step -1/50, goal 2):

    (wedged_shake_success, inspect_accuracy) in {(1/10, 17/20), (3/20, 17/20), (3/20, 9/10)}
    discount in {19/20, 49/50}
    ClearJam cost in {-1/20, -3/20}

For each configuration the true and the untrained tables (every parameter at its prior mean) are
compiled and solved with NativeSARSOP (`julia/solve_tables.jl`, in a temporary directory), and
three planners are simulated ON THE TABLES over paired seeds (each seed draws the same initial
state; 50-step cap; discounted return from the true R):

    POMDP       the true model's policy, belief from the true tables
    QMDP        `pomdp.QmdpPolicy.solve` on the true tables, belief from the true tables
    untrained   the untrained model's policy, run in the true tables' world with its belief
                updated by the untrained tables

As in the loop, each planner chooses among the actions applicable in the current (observable)
state. The rule: among the configurations where QMDP reaches the goal in at least 95% of the
episodes, take the largest POMDP - QMDP.

    MAAOS_JULIA_BIN=~/.local/opt/julia-1.10.13/bin/julia python -B -m tests.t7_design [--seeds 2000]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import statistics
import sys
import tempfile
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from pomdp import AlphaVectorPolicy, QmdpPolicy, Tables, compile_tables
from pomdp.compile import NO_OP_SUFFIX
from tests import t7_artifacts
from tests.fixture_ir_coopgrid_wedge_po import build

GRID: Tuple[Tuple[Fraction, Fraction, Fraction, Fraction], ...] = tuple(
    (wss, acc, discount, cost)
    for wss, acc in ((Fraction(1, 10), Fraction(17, 20)), (Fraction(3, 20), Fraction(17, 20)),
                     (Fraction(3, 20), Fraction(9, 10)))
    for discount in (Fraction(19, 20), Fraction(49, 50))
    for cost in (Fraction(-1, 20), Fraction(-3, 20)))
STEP_CAP = 50
QMDP_GOAL_RATE = 0.95


class FloatTables:
    """The tables as floats, for fast simulation."""

    def __init__(self, tables: Tables) -> None:
        self.tables = tables
        self.n = len(tables.states)
        self.T = [[[(sp, float(p)) for sp, p in row] for row in rows] for rows in tables.T]
        self.Z = [[[(o, float(p)) for o, p in row] for row in rows] for rows in tables.Z]
        self.R = [[float(r) for r in row] for row in tables.R]
        self.b0 = [0.0] * self.n
        for s, p in tables.b0:
            self.b0[s] = float(p)
        self.terminals = set(tables.terminals)
        self.discount = float(tables.discount)
        no_op = {i for i, name in enumerate(tables.states) if name.endswith(NO_OP_SUFFIX)}
        self.applicable = [{a for a in range(len(tables.actions))
                            if not any(sp in no_op for sp, _ in self.T[a][s])}
                           for s in range(self.n)]

    def update(self, belief: Sequence[float], a: int, o: int) -> Optional[List[float]]:
        out = [0.0] * self.n
        for s, b in enumerate(belief):
            if b == 0.0:
                continue
            for sp, p in self.T[a][s]:
                out[sp] += b * p
        for sp in range(self.n):
            if out[sp]:
                out[sp] *= dict(self.Z[a][sp]).get(o, 0.0)
        total = sum(out)
        return None if total <= 0.0 else [x / total for x in out]


def _draw(rnd: random.Random, row) -> int:
    u, acc = rnd.random(), 0.0
    for i, p in row:
        acc += p
        if u < acc:
            return i
    return row[-1][0]


def simulate(world: FloatTables, planner, belief_tables: FloatTables, seed: int
             ) -> Tuple[float, bool, Tuple[str, ...]]:
    """One episode on the tables: (discounted return, goal reached, actions)."""
    rnd = random.Random(seed)
    s = _draw(rnd, [(i, p) for i, p in enumerate(world.b0) if p])
    belief: Optional[List[float]] = list(belief_tables.b0)
    total, weight, actions = 0.0, 1.0, []
    for _ in range(STEP_CAP):
        if s in world.terminals:
            return total, True, tuple(actions)
        assert belief is not None
        try:
            a = planner.best_action(belief, allowed=world.applicable[s])
        except ValueError:
            return total, False, tuple(actions)
        actions.append(world.tables.actions[a])
        total += weight * world.R[s][a]
        weight *= world.discount
        s = _draw(rnd, world.T[a][s])
        o = _draw(rnd, world.Z[a][s])
        belief = belief_tables.update(belief, a, o)
        if belief is None:
            return total, False, tuple(actions)
    return total, s in world.terminals, tuple(actions)


def _solve(julia: str, tables: Tables, directory: pathlib.Path, stem: str) -> AlphaVectorPolicy:
    path = directory / f"{stem}_tables.json"
    path.write_text(tables.dumps(), encoding="utf-8")
    out = directory / f"{stem}_policy.json"
    t7_artifacts.solve(julia, path, out)
    return AlphaVectorPolicy.from_json(json.loads(out.read_text(encoding="utf-8")))


def evaluate(config, julia: str, directory: pathlib.Path, seeds: Sequence[int]) -> Dict[str, object]:
    wss, acc, discount, cost = config
    true_ir, problem = build(wedged_shake_success=wss, inspect_accuracy=acc, discount=discount,
                             shake_cost=cost)
    untrained_ir, _ = build(wedged_shake_success=wss, inspect_accuracy=acc, discount=discount,
                            shake_cost=cost, untrained=True)
    true_t = compile_tables(true_ir, problem)
    untrained_t = compile_tables(untrained_ir, problem)
    stem = f"wss{wss.numerator}_{wss.denominator}_acc{acc.numerator}_{acc.denominator}" \
           f"_g{discount.numerator}_{discount.denominator}_c{-cost.numerator}_{cost.denominator}"
    pomdp = _solve(julia, true_t, directory, stem + "_true")
    untrained = _solve(julia, untrained_t, directory, stem + "_untrained")
    world, belief_u = FloatTables(true_t), FloatTables(untrained_t)
    qmdp = QmdpPolicy.solve(true_t)
    runs = {name: [simulate(world, planner, bt, seed) for seed in seeds]
            for name, planner, bt in (("pomdp", pomdp, world), ("qmdp", qmdp, world),
                                      ("untrained", untrained, belief_u))}
    returns = {name: [r for r, _, _ in episodes] for name, episodes in runs.items()}
    return {
        "config": config,
        "returns": {name: statistics.fmean(v) for name, v in returns.items()},
        "goal": {name: sum(g for _, g, _ in episodes) / len(seeds) for name, episodes in runs.items()},
        "pomdp_minus_qmdp": statistics.fmean(a - b for a, b in zip(returns["pomdp"], returns["qmdp"])),
        "pomdp_minus_untrained": statistics.fmean(a - b for a, b in zip(returns["pomdp"],
                                                                        returns["untrained"])),
        "value_b0": pomdp.value_b0,
        "qmdp_inspects": sum(any(x.startswith("Inspect") for x in acts)
                             for _, _, acts in runs["qmdp"]),
        "pomdp_inspects": sum(any(x.startswith("Inspect") for x in acts)
                              for _, _, acts in runs["pomdp"]),
    }


def select(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    eligible = [r for r in rows if r["goal"]["qmdp"] >= QMDP_GOAL_RATE]      # type: ignore[index]
    return max(eligible, key=lambda r: r["pomdp_minus_qmdp"])                 # type: ignore[arg-type,return-value]


def render(rows: Sequence[Dict[str, object]], chosen: Dict[str, object]) -> str:
    out = ["| wedged shake success | inspect accuracy | discount | shake cost | POMDP | QMDP "
           "(goal rate) | Untrained | POMDP − QMDP | POMDP − untrained | value_b0 | POMDP "
           "inspects | QMDP inspects |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        wss, acc, discount, cost = r["config"]                                # type: ignore[misc]
        ret, goal = r["returns"], r["goal"]
        mark = "**" if r is chosen else ""
        out.append(f"| {mark}{wss}{mark} | {acc} | {discount} | {cost} | {ret['pomdp']:.3f} "  # type: ignore[index]
                   f"| {ret['qmdp']:.3f} ({goal['qmdp']:.3f}) | {ret['untrained']:.3f} "      # type: ignore[index]
                   f"| {r['pomdp_minus_qmdp']:+.3f} | {r['pomdp_minus_untrained']:+.3f} "
                   f"| {r['value_b0']:.3f} | {r['pomdp_inspects']} | {r['qmdp_inspects']} |")
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--julia", default=os.environ.get("MAAOS_JULIA_BIN", "julia"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    seeds = range(args.seeds)
    with tempfile.TemporaryDirectory(prefix="t7_design_") as scratch:
        directory = pathlib.Path(scratch)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(lambda c: evaluate(c, args.julia, directory, seeds), GRID))
    chosen = select(rows)
    print(f"Paired seeds 0-{args.seeds - 1}, {STEP_CAP}-step cap, on the tables:\n")
    print(render(rows, chosen))
    wss, acc, discount, cost = chosen["config"]                               # type: ignore[misc]
    print(f"\nRule (QMDP goal rate >= {QMDP_GOAL_RATE}, largest POMDP − QMDP): "
          f"wedged_shake_success {wss}, inspect_accuracy {acc}, discount {discount}, "
          f"shake cost {cost}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
