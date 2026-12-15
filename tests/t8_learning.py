"""Phase T8 learning curves, stage A (gate G-F): the harness (not a test module).

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md` (decision 6 here, the others used);
gate G-F in `docs/thesis/THESIS_IMPLEMENTATION.md`. CoopGrid-Wedge-PO, uniform exploration.

The grid: datasets d = 0..19, N in `NS`; dataset d at N is `t8_data.stream(d, N)`. Two learners
per (d, N), 280 models:

    fit       `fit_parameters(UNTRAINED, PROBLEM, episodes, version=...)` then
              `compile_tables(fit.domain, PROBLEM)`; the input is the untrained IR, so no true
              number is read. Label `coopgrid-wedge-po-fit-u-d{dd}-n{nnn}`.
    tabular   `tabular_tables(compile_tables(DOMAIN, PROBLEM), reward_rule(...), episodes,
              label=...)`, the sparse count model. Label `coopgrid-wedge-po-tab-u-d{dd}-n{nnn}`.

The stages (each a function):

    1 `write_tables`   the 280 tables files (`Tables.dumps()`) into a work directory, named
                       `{fit|tab}-u-d{dd}-n{nnn}.tables.json`
    2 `solve`          ONE `julia/solve_many.jl` call over the work directory (opt-in: Julia)
    3 `audit_all`      `audit_policy` of every policy on its own tables as read back from the
                       file, with the audit's defaults
    4 `evaluate_all`   every policy through the REAL loop on the evaluation seeds,
                       `assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), environment=...,
                       **composition_for(tables, policy, version))`, measured by
                       `tests.t7_evaluation.measure` (the discounted return from the TRUE
                       model's reward table on the privileged pre-states, evaluation only);
                       the references `composition("pomdp" | "qmdp" | "untrained")` and
                       `blind_script(k)`, k = 1, 2, 3, on the same seeds
    5 `results`        the statistics, the gate as measured and the reported items
    6 `write_results`  `learning_curves.json` and the 14 dataset-0 policies

Stage 4 runs in a `multiprocessing` pool; every task covers one model on all seeds in seed order
and the merge is in a fixed order, so the file depends neither on the number of workers nor on
timing. The file has a fixed key order and no timestamps, host names, paths or durations.

    python -B -m tests.t8_learning                     offline: the committed curves and gate
    python -B -m tests.t8_learning --regenerate WORKDIR [--out DIR] [--workers K] [--julia BIN]
    python -B -m tests.t8_learning --on-policy [...]   the same over stage B (`tests/t8_on_policy.py`)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import multiprocessing
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

from app.assembly import assemble_loop
from domains.cooperative_grid_wedge_po import (
    DOMAIN as PACKAGE,
    blind_script,
    composition,
    composition_for,
)
from domains.cooperative_grid_wedge_po.environment import make_environment
from pomdp import AlphaVectorPolicy, Tables, compile_tables
from pomdp.compile import NO_OP_SUFFIX
from pomdp.fit import FitResult, fit_parameters
from pomdp.ground import Grounding, state_text
from pomdp.simulate import SE_FACTOR, SLACK, audit_policy
from pomdp.tabular import episodes_digest, reward_rule, tabular_tables
from runtime.loop import EpisodeOutcome
from runtime.policies import BeliefAwarePolicy
from shared.versioning import ModelVersion
from tests import t8_data
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED
from tests.t6_evaluation import bootstrap_ci
from tests.t7_evaluation import Episode as Measured
from tests.t7_evaluation import measure

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t8"
RESULT_FILE = "learning_curves.json"
POLICY_DIR = "policies"
FORMAT = "maaos-t8-learning-curves/1"

NS: Tuple[int, ...] = (5, 10, 20, 50, 100, 200, 500)
DATASETS: Tuple[int, ...] = tuple(range(t8_data.STREAMS))
LEARNERS: Tuple[str, ...] = ("fit", "tabular")
PREFIX = {"fit": "fit", "tabular": "tab"}
EVALUATION_SEEDS = range(0, 2000)
REPLAY_SEEDS = range(0, 200)
REPLAY_DATASET = 0
BLIND_KS: Tuple[int, ...] = (1, 2, 3)
REFERENCE = "pomdp"
REFERENCES: Tuple[str, ...] = ("pomdp", "qmdp", "untrained") + tuple(f"blind-k{k}"
                                                                     for k in BLIND_KS)
GATE_N = 100
GATE_FIT_TRUE = -0.05          # item 3: lower bound of fit − true at N = 100 must be above it
GATE_FIT_TABULAR = 0.05        # item 4: lower bound of fit − tabular at N = 100 must be above it
REPORT_MARGIN = -0.05          # reported: the smallest N from which the mean diff_true stays above
TABLES_SUFFIX = ".tables.json"
POLICY_SUFFIX = ".policy.json"
OUTCOMES: Tuple[Tuple[str, Tuple[EpisodeOutcome, ...]], ...] = (
    ("goal", (EpisodeOutcome.GOAL_REACHED,)),
    ("halted", (EpisodeOutcome.HALTED_NO_PLAN, EpisodeOutcome.HALTED_REPEATED_FAILURE)),
    ("faulted", (EpisodeOutcome.FAULTED,)),
    ("budget", (EpisodeOutcome.BUDGET_EXHAUSTED,)),
)

T = TypeVar("T")
R = TypeVar("R")


# ── names ───────────────────────────────────────────────────────────────────────────────────
def stem(learner: str, d: int, n: int) -> str:
    """The file stem of one model: `fit-u-d00-n005`, `tab-u-d19-n500`."""
    return f"{PREFIX[learner]}-u-d{d:02d}-n{n:03d}"


def label(learner: str, d: int, n: int) -> str:
    """The model's version label: `coopgrid-wedge-po-fit-u-d00-n005`."""
    return f"coopgrid-wedge-po-{stem(learner, d, n)}"


def version(learner: str, d: int, n: int) -> ModelVersion:
    return ModelVersion(1, label(learner, d, n))


def points() -> Tuple[Tuple[str, int, int], ...]:
    """Every (learner, d, N) in the file's order."""
    return tuple((learner, d, n) for learner in LEARNERS for d in DATASETS for n in NS)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _map(fn: Callable[[T], R], items: Sequence[T], workers: int) -> List[R]:
    """`fn` over `items` in order; a fork pool when workers > 1 (the result is in item order)."""
    if workers <= 1:
        return [fn(item) for item in items]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(fn, items, chunksize=1)


# ── the two learners ────────────────────────────────────────────────────────────────────────
_STRUCTURE: Optional[Tables] = None


def structure() -> Tables:
    """The exact compiled tables of the true IR, whose numbers the count model does not read."""
    global _STRUCTURE
    if _STRUCTURE is None:
        _STRUCTURE = compile_tables(DOMAIN, PROBLEM)
    return _STRUCTURE


def fit_model(d: int, n: int, episodes: Optional[Sequence[t8_data.Episode]] = None
              ) -> Tuple[FitResult, Tables]:
    """The structured fit of dataset d at N and its compiled tables."""
    data = t8_data.stream(d, n) if episodes is None else episodes
    fit = fit_parameters(UNTRAINED, PROBLEM, data, version=version("fit", d, n))
    return fit, compile_tables(fit.domain, PROBLEM)


def tabular_model(d: int, n: int, episodes: Optional[Sequence[t8_data.Episode]] = None
                  ) -> Tables:
    """The sparse count model of dataset d at N."""
    data = t8_data.stream(d, n) if episodes is None else episodes
    return tabular_tables(structure(), reward_rule(Grounding(DOMAIN, PROBLEM)), data,
                          label=label("tabular", d, n))


def fit_record(fit: FitResult) -> Dict[str, Any]:
    return {
        "parameters": [{"name": p.name, "successes": p.successes, "trials": p.trials,
                        "value": str(p.value), "value_float": float(p.value),
                        "flags": list(p.flags)} for p in fit.parameters],
        "unidentified": fit.unidentified,
        "unexplained": fit.unexplained,
    }


def executable_pairs(tables: Tables) -> List[Tuple[str, str]]:
    """(executed-copy state, action) name pairs whose row executes the call."""
    no_op = [name.endswith(NO_OP_SUFFIX) for name in tables.states]
    pairs = []
    for s, name in enumerate(tables.states):
        if no_op[s]:
            continue
        for a, action in enumerate(tables.actions):
            if not any(no_op[sp] for sp, _ in tables.T[a][s]):
                pairs.append((name, action))
    return pairs


def tabular_record(episodes: Sequence[t8_data.Episode]) -> Dict[str, Any]:
    executable = set(executable_pairs(structure()))
    visited = {(state_text(t.pre), t.action) for e in episodes for t in e.transitions}
    return {"episodes_digest": episodes_digest(episodes),
            "visited_pairs": len(visited & executable),
            "executable_pairs": len(executable),
            "visited_outside": len(visited - executable)}


def dataset_tables(d: int) -> List[Tuple[str, str, int, str, Dict[str, Any]]]:
    """The 14 models of dataset d: (stem, learner, N, the tables text, the data record)."""
    full = t8_data.stream(d, max(NS))
    out = []
    for learner in LEARNERS:
        for n in NS:
            episodes = full[:n]
            if learner == "fit":
                fit, tables = fit_model(d, n, episodes)
                record = fit_record(fit)
            else:
                tables = tabular_model(d, n, episodes)
                record = tabular_record(episodes)
            out.append((stem(learner, d, n), learner, n, tables.dumps(), record))
    return out


# ── stage 1: the tables files ───────────────────────────────────────────────────────────────
def _write_dataset(task: Tuple[int, str]) -> Dict[str, Dict[str, Any]]:
    d, workdir = task
    records = {}
    for name, _, _, text, record in dataset_tables(d):
        (pathlib.Path(workdir) / (name + TABLES_SUFFIX)).write_text(text, encoding="utf-8")
        records[name] = record
    return records


def write_tables(workdir: pathlib.Path, workers: int = 1) -> Dict[str, Dict[str, Any]]:
    """Stage 1: write the 280 tables files; return each model's data record by stem."""
    workdir.mkdir(parents=True, exist_ok=True)
    records: Dict[str, Dict[str, Any]] = {}
    for part in _map(_write_dataset, [(d, str(workdir)) for d in DATASETS], workers):
        records.update(part)
    present = sorted(p.name for p in workdir.glob("*" + TABLES_SUFFIX))
    expected = sorted(stem(*p) + TABLES_SUFFIX for p in points())
    if present != expected:
        raise RuntimeError(f"{workdir} holds other tables files than the grid's: "
                           f"{sorted(set(present) - set(expected))[:5]}")
    return records


# ── stage 2: one Julia process ──────────────────────────────────────────────────────────────
def solve(workdir: pathlib.Path, julia: str) -> str:
    """Stage 2: `julia/solve_many.jl` over the work directory, from the repository root."""
    done = subprocess.run([julia, "--project=julia", "julia/solve_many.jl", str(workdir)],
                          cwd=REPO, check=True, capture_output=True, text=True)
    return done.stdout


def read_tables(path: pathlib.Path) -> Tables:
    return Tables.from_json(json.loads(path.read_text(encoding="utf-8")))


def read_policy(path: pathlib.Path) -> AlphaVectorPolicy:
    return AlphaVectorPolicy.from_json(json.loads(path.read_text(encoding="utf-8")))


# ── stage 3: the audit ──────────────────────────────────────────────────────────────────────
def audit_record(tables: Tables, policy: AlphaVectorPolicy) -> Dict[str, Any]:
    a = audit_policy(tables, policy)
    return {"mean": a.mean, "standard_error": a.standard_error, "difference": a.difference,
            "planner_failures": a.simulation.planner_failures, "capped": a.simulation.capped,
            "passes": a.passes}


def _audit(task: Tuple[str, str]) -> Dict[str, Any]:
    name, workdir = task
    tables_path = pathlib.Path(workdir) / (name + TABLES_SUFFIX)
    policy_path = pathlib.Path(workdir) / (name + POLICY_SUFFIX)
    policy = read_policy(policy_path)
    return {"tables_sha256": sha256(tables_path.read_bytes()),
            "policy_sha256": sha256(policy_path.read_bytes()),
            "alpha_vectors": len(policy.alphas),
            "value_b0": policy.value_b0,
            "audit": audit_record(read_tables(tables_path), policy),
            "solver": dict(policy.solver)}


def audit_all(workdir: pathlib.Path, workers: int = 1) -> Dict[str, Dict[str, Any]]:
    """Stage 3: every policy audited on its own tables as read back from the file."""
    names = [stem(*p) for p in points()]
    return dict(zip(names, _map(_audit, [(n, str(workdir)) for n in names], workers)))


# ── stage 4: the real loop ──────────────────────────────────────────────────────────────────
#: One evaluated episode: (discounted return, outcome, faults, discrepancies, executed calls).
Row = Tuple[float, str, int, int, Tuple[str, ...]]


def _row(m: Measured) -> Row:
    return (m.discounted_return, m.outcome.value, m.faults, m.discrepancies, m.executed)


def reference_loop(name: str, seed: int):
    env = make_environment(seed=seed)
    if name in ("pomdp", "qmdp", "untrained"):
        return assemble_loop(PACKAGE, policy=BeliefAwarePolicy(), environment=env,
                             **composition(name))
    if name.startswith("blind-k"):
        return assemble_loop(PACKAGE, policy=BeliefAwarePolicy(), environment=env,
                             **blind_script(int(name[len("blind-k"):])))
    raise ValueError(f"no reference named {name!r}; known: {REFERENCES}")


def model_loop(tables: Tables, policy: AlphaVectorPolicy, model: ModelVersion, seed: int):
    """One model through the real loop: its policy and its own belief update (`composition_for`)."""
    return assemble_loop(PACKAGE, policy=BeliefAwarePolicy(), environment=make_environment(seed=seed),
                         **composition_for(tables, policy, model))


def evaluate_model(tables: Tables, policy: AlphaVectorPolicy, model: ModelVersion,
                   seeds: Iterable[int]) -> List[Row]:
    return [_row(measure(model_loop(tables, policy, model, seed), model.label, seed))
            for seed in seeds]


def evaluate_reference(name: str, seeds: Iterable[int]) -> List[Row]:
    return [_row(measure(reference_loop(name, seed), name, seed)) for seed in seeds]


def _evaluate(task: Tuple[str, str, str]) -> List[Row]:
    kind, name, workdir = task
    if kind == "reference":
        return evaluate_reference(name, EVALUATION_SEEDS)
    learner, d, n = _parse(name)
    base = pathlib.Path(workdir)
    return evaluate_model(read_tables(base / (name + TABLES_SUFFIX)),
                          read_policy(base / (name + POLICY_SUFFIX)), version(learner, d, n),
                          EVALUATION_SEEDS)


def _parse(name: str) -> Tuple[str, int, int]:
    for learner, d, n in points():
        if stem(learner, d, n) == name:
            return learner, d, n
    raise KeyError(name)


def evaluate_all(workdir: pathlib.Path, workers: int = 1
                 ) -> Tuple[Dict[str, List[Row]], Dict[str, List[Row]]]:
    """Stage 4: (the references' rows, the models' rows), every one on all evaluation seeds."""
    tasks = ([("reference", r, str(workdir)) for r in REFERENCES]
             + [("model", stem(*p), str(workdir)) for p in points()])
    rows = _map(_evaluate, tasks, workers)
    references = {r: rows[i] for i, r in enumerate(REFERENCES)}
    models = {task[1]: rows[len(REFERENCES) + i]
              for i, task in enumerate(tasks[len(REFERENCES):])}
    return references, models


# ── stage 5: the statistics ─────────────────────────────────────────────────────────────────
def outcome_counts(rows: Sequence[Row]) -> Dict[str, int]:
    return {key: sum(r[1] in {o.value for o in group} for r in rows) for key, group in OUTCOMES}


def executed_sha256(rows: Sequence[Row]) -> str:
    """sha256 over the executed call-name sequences, in seed order."""
    blob = json.dumps([list(r[4]) for r in rows], separators=(",", ":"), ensure_ascii=True)
    return sha256(blob.encode("utf-8"))


def replay_record(rows: Sequence[Row]) -> Dict[str, Any]:
    """The replay record of the first `len(REPLAY_SEEDS)` seeds."""
    return {"seeds": [REPLAY_SEEDS.start, REPLAY_SEEDS.stop - 1],
            "mean_return": statistics.fmean(r[0] for r in rows),
            "outcomes": outcome_counts(rows),
            "executed_sha256": executed_sha256(rows)}


def interval(values: Sequence[float]) -> Dict[str, Any]:
    lo, hi = bootstrap_ci(values)
    return {"mean": statistics.fmean(values), "ci": [lo, hi]}


def reference_records(references: Dict[str, List[Row]], names: Sequence[str] = REFERENCES
                      ) -> Dict[str, Dict[str, Any]]:
    true = [r[0] for r in references[REFERENCE]]
    out = {}
    for name in names:
        rows = references[name]
        returns = [r[0] for r in rows]
        lo, hi = bootstrap_ci(returns)
        record: Dict[str, Any] = {
            "mean_return": statistics.fmean(returns), "ci": [lo, hi],
            "outcomes": outcome_counts(rows),
            "faults": sum(r[2] for r in rows), "discrepancies": sum(r[3] for r in rows)}
        if name.startswith("blind-k"):
            record["minus_true"] = interval([x - t for x, t in zip(returns, true)])
        out[name] = record
    return out


def point_record(learner: str, d: int, n: int, data: Dict[str, Any], solved: Dict[str, Any],
                 rows: Sequence[Row], true: Sequence[float]) -> Dict[str, Any]:
    returns = [r[0] for r in rows]
    record: Dict[str, Any] = {"learner": learner, "d": d, "n": n, "label": label(learner, d, n)}
    record.update(data)
    record.update({
        "tables_sha256": solved["tables_sha256"],
        "policy_sha256": solved["policy_sha256"],
        "alpha_vectors": solved["alpha_vectors"],
        "value_b0": solved["value_b0"],
        "audit": solved["audit"],
        "evaluation": {
            "mean_return": statistics.fmean(returns),
            "diff_true": statistics.fmean([x - t for x, t in zip(returns, true)]),
            "outcomes": outcome_counts(rows),
            "faults": sum(r[2] for r in rows),
            "discrepancies": sum(r[3] for r in rows)},
    })
    if d == REPLAY_DATASET:
        record["replay"] = replay_record(rows[:len(REPLAY_SEEDS)])
    return record


def find(records: Sequence[Dict[str, Any]], learner: str, d: int, n: int) -> Dict[str, Any]:
    for r in records:
        if (r["learner"], r["d"], r["n"]) == (learner, d, n):
            return r
    raise KeyError((learner, d, n))


def curves(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per learner and N: the dataset mean of `mean_return` and of `diff_true` with their
    bootstrap intervals over the 20 datasets; and fit − tabular per N."""
    out: Dict[str, Any] = {}
    for learner in LEARNERS:
        rows = []
        for n in NS:
            pts = [find(records, learner, d, n)["evaluation"] for d in DATASETS]
            rows.append({"n": n,
                         "mean_return": interval([p["mean_return"] for p in pts]),
                         "diff_true": interval([p["diff_true"] for p in pts])})
        out[learner] = rows
    out["fit_minus_tabular"] = [
        dict({"n": n}, **interval([find(records, "fit", d, n)["evaluation"]["mean_return"]
                                   - find(records, "tabular", d, n)["evaluation"]["mean_return"]
                                   for d in DATASETS]))
        for n in NS]
    return out


def _at(rows: Sequence[Dict[str, Any]], n: int) -> Dict[str, Any]:
    return next(r for r in rows if r["n"] == n)


def gate(records: Sequence[Dict[str, Any]], curve: Dict[str, Any]) -> Dict[str, Any]:
    """Gate items 3, 4 and 5 as measured."""
    lower3 = _at(curve["fit"], GATE_N)["diff_true"]["ci"][0]
    lower4 = _at(curve["fit_minus_tabular"], GATE_N)["ci"][0]
    failed = [r["label"] for r in records if not r["audit"]["passes"]]
    fit_faults = sum(r["evaluation"]["faults"] for r in records if r["learner"] == "fit")
    fit_disc = sum(r["evaluation"]["discrepancies"] for r in records if r["learner"] == "fit")
    unsound_fits = [r["label"] for r in records if r["learner"] == "fit"
                    and (r["evaluation"]["faults"] or r["evaluation"]["discrepancies"])]
    return {
        "item_3": {"what": "lower CI bound of fit - true model at N = 100 > -0.05",
                   "n": GATE_N, "threshold": GATE_FIT_TRUE, "lower_bound": lower3,
                   "passes": lower3 > GATE_FIT_TRUE},
        "item_4": {"what": "lower CI bound of fit - tabular at N = 100 > +0.05",
                   "n": GATE_N, "threshold": GATE_FIT_TABULAR, "lower_bound": lower4,
                   "passes": lower4 > GATE_FIT_TABULAR},
        "item_5": {"what": "every policy passes its audit; the fit models' evaluation episodes "
                           "have 0 faults and 0 discrepancies",
                   "policies": len(records), "audits_failed": failed,
                   "fit_faults": fit_faults, "fit_discrepancies": fit_disc,
                   "fit_points_with_faults_or_discrepancies": unsound_fits,
                   "passes": not failed and fit_faults == 0 and fit_disc == 0},
    }


def reported(records: Sequence[Dict[str, Any]], curve: Dict[str, Any]) -> Dict[str, Any]:
    smallest: Dict[str, Optional[int]] = {}
    for learner in LEARNERS:
        found: Optional[int] = None
        for i, n in enumerate(NS):
            if all(_at(curve[learner], m)["diff_true"]["mean"] > REPORT_MARGIN for m in NS[i:]):
                found = n
                break
        smallest[learner] = found
    names = [p["name"] for p in find(records, "fit", DATASETS[0], NS[0])["parameters"]]
    no_data = [{"n": n, "datasets": {name: sum(
        "no_data" in next(p for p in find(records, "fit", d, n)["parameters"]
                          if p["name"] == name)["flags"] for d in DATASETS) for name in names}}
        for n in NS]
    halts = [{"n": n,
              "halted_episodes": sum(find(records, "tabular", d, n)["evaluation"]["outcomes"]
                                     ["halted"] for d in DATASETS),
              "datasets_with_halts": sum(bool(find(records, "tabular", d, n)["evaluation"]
                                              ["outcomes"]["halted"]) for d in DATASETS)}
             for n in NS]
    return {"smallest_n_diff_true_above": {"margin": REPORT_MARGIN, "learners": smallest},
            "no_data": no_data, "tabular_halts": halts}


def settings(solver: Dict[str, Any]) -> Dict[str, Any]:
    boot = inspect.signature(bootstrap_ci).parameters
    aud = inspect.signature(audit_policy).parameters
    return {
        "domain": "cooperative_grid_wedge_po",
        "grid": {"datasets": [DATASETS[0], DATASETS[-1]], "ns": list(NS),
                 "learners": list(LEARNERS),
                 "labels": {learner: f"coopgrid-wedge-po-{PREFIX[learner]}-u-d{{dd}}-n{{nnn}}"
                            for learner in LEARNERS},
                 "fit_input": UNTRAINED.model_version.label},
        "exploration": {"streams": t8_data.STREAMS, "episodes": t8_data.EPISODES,
                        "dataset": "dataset d at N = the first N episodes of stream d",
                        "backend_seed": f"{t8_data.WEDGE.backend_base} + 10000 * d + e",
                        "planner_seed": f"backend seed + {t8_data.PLANNER_OFFSET}"},
        "evaluation_seeds": [EVALUATION_SEEDS.start, EVALUATION_SEEDS.stop - 1],
        "replay": {"dataset": REPLAY_DATASET,
                   "seeds": [REPLAY_SEEDS.start, REPLAY_SEEDS.stop - 1]},
        "bootstrap": {"level": 0.95, "seed": boot["seed"].default,
                      "resamples": boot["resamples"].default},
        "audit": {"episodes": aud["episodes"].default, "max_calls": aud["max_calls"].default,
                  "seed": aud["seed"].default, "se_factor": SE_FACTOR, "slack": SLACK},
        "solver": solver,
    }


def results(data: Dict[str, Dict[str, Any]], solved: Dict[str, Dict[str, Any]],
            references: Dict[str, List[Row]], models: Dict[str, List[Row]]) -> Dict[str, Any]:
    """Stage 5: the whole result document."""
    solvers = {json.dumps(s["solver"], sort_keys=True) for s in solved.values()}
    if len(solvers) != 1:
        raise RuntimeError(f"the policies record {len(solvers)} different solver blocks")
    solver = next(iter(solved.values()))["solver"]
    true = [r[0] for r in references[REFERENCE]]
    records = [point_record(learner, d, n, data[stem(learner, d, n)], solved[stem(learner, d, n)],
                            models[stem(learner, d, n)], true)
               for learner, d, n in points()]
    curve = curves(records)
    return {"format": FORMAT, "settings": settings(solver),
            "references": reference_records(references), "points": records,
            "curves": curve, "gate": gate(records, curve), "reported": reported(records, curve)}


def dumps(document: Dict[str, Any]) -> str:
    return json.dumps(document, indent=1, ensure_ascii=True) + "\n"


# ── stage 6 ─────────────────────────────────────────────────────────────────────────────────
def write_results(document: Dict[str, Any], workdir: pathlib.Path, out: pathlib.Path) -> None:
    (out / POLICY_DIR).mkdir(parents=True, exist_ok=True)
    (out / RESULT_FILE).write_text(dumps(document), encoding="utf-8")
    for learner in LEARNERS:
        for n in NS:
            name = stem(learner, REPLAY_DATASET, n) + POLICY_SUFFIX
            shutil.copyfile(workdir / name, out / POLICY_DIR / name)


def regenerate(workdir: pathlib.Path, out: pathlib.Path, workers: int, julia: str,
               log: Callable[[str], object] = print) -> Dict[str, Any]:
    clock = time.monotonic()

    def stage(what: str) -> None:
        nonlocal clock
        now = time.monotonic()
        log(f"{what}: {now - clock:.1f} s")
        clock = now

    data = write_tables(workdir, workers)
    stage("stage 1 (tables)")
    solve(workdir, julia)
    stage("stage 2 (solve_many.jl)")
    solved = audit_all(workdir, workers)
    stage("stage 3 (audit)")
    references, models = evaluate_all(workdir, workers)
    stage("stage 4-5 (evaluation, references)")
    document = results(data, solved, references, models)
    write_results(document, workdir, out)
    stage("stage 6 (statistics, write)")
    return document


# ── the offline report ──────────────────────────────────────────────────────────────────────
def load(path: pathlib.Path = RESULTS / RESULT_FILE) -> Dict[str, Any]:
    document: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def _ci(x: Dict[str, Any], sign: str = "") -> str:
    f = "{:" + sign + ".4f}"
    return f"{f.format(x['mean'])} [{f.format(x['ci'][0])}, {f.format(x['ci'][1])}]"


def report(document: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    curve = document["curves"]
    s = document["settings"]
    lines.append(f"T8 stage A, CoopGrid-Wedge-PO: {len(document['points'])} models, "
                 f"evaluation seeds {s['evaluation_seeds'][0]}-{s['evaluation_seeds'][1]}, "
                 f"95% bootstrap CI over the {t8_data.STREAMS} datasets.")
    for learner in LEARNERS:
        audits = {n: sum(find(document["points"], learner, d, n)["audit"]["passes"]
                         for d in DATASETS) for n in NS}
        halted = {n: sum(find(document["points"], learner, d, n)["evaluation"]["outcomes"]
                         ["halted"] for d in DATASETS) for n in NS}
        lines += ["", f"Learner {learner}:", "",
                  "| N | Mean return [95% CI] | Return − true model [95% CI] | Audits passed "
                  "| Halted episodes |",
                  "|---|---|---|---|---|"]
        for row in curve[learner]:
            n = row["n"]
            lines.append(f"| {n} | {_ci(row['mean_return'])} | {_ci(row['diff_true'], '+')} "
                         f"| {audits[n]}/{len(DATASETS)} | {halted[n]} |")
    lines += ["", "Fit − tabular (same data, same seeds):", "", "| N | Fit − tabular [95% CI] |",
              "|---|---|"]
    for row in curve["fit_minus_tabular"]:
        lines.append(f"| {row['n']} | {_ci(row, '+')} |")
    lines += ["", "References (seeds 0-1999, 95% bootstrap CI over seeds):", "",
              "| Reference | Mean return [95% CI] | Goal | Halted | Faulted | Budget | Faults "
              "| Discrepancies | − true model [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, r in document["references"].items():
        o = r["outcomes"]
        minus = _ci(r["minus_true"], "+") if "minus_true" in r else ""
        lines.append(f"| {name} | {r['mean_return']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] "
                     f"| {o['goal']} | {o['halted']} | {o['faulted']} | {o['budget']} "
                     f"| {r['faults']} | {r['discrepancies']} | {minus} |")
    g = document["gate"]
    verdict = {True: "PASS", False: "FAIL"}
    lines += ["", "Gate G-F, as measured:",
              f"- item 3: lower bound of fit − true at N = {g['item_3']['n']}: "
              f"{g['item_3']['lower_bound']:+.4f} (must be > {g['item_3']['threshold']:+.2f}): "
              f"{verdict[g['item_3']['passes']]}",
              f"- item 4: lower bound of fit − tabular at N = {g['item_4']['n']}: "
              f"{g['item_4']['lower_bound']:+.4f} (must be > {g['item_4']['threshold']:+.2f}): "
              f"{verdict[g['item_4']['passes']]}",
              f"- item 5: audits failed {len(g['item_5']['audits_failed'])} of "
              f"{g['item_5']['policies']}; fit faults {g['item_5']['fit_faults']}, "
              f"fit discrepancies {g['item_5']['fit_discrepancies']}: "
              f"{verdict[g['item_5']['passes']]}"]
    rep = document["reported"]
    small = rep["smallest_n_diff_true_above"]
    lines += ["", "Reported:",
              "- smallest N from which the mean return − true model stays above "
              f"{small['margin']:+.2f}: "
              + ", ".join(f"{k} {v if v is not None else 'none'}"
                          for k, v in small["learners"].items()),
              "- datasets (of 20) with no data for a parameter, per N: "
              + "; ".join(f"N={row['n']}: " + ", ".join(f"{k} {v}" for k, v in
                                                       row["datasets"].items() if v)
                          if any(row["datasets"].values()) else f"N={row['n']}: none"
                          for row in rep["no_data"]),
              "- tabular halted episodes per N (datasets with halts): "
              + ", ".join(f"N={row['n']}: {row['halted_episodes']} "
                          f"({row['datasets_with_halts']})" for row in rep["tabular_halts"])]
    return lines


def main(argv: Sequence[str] | None = None, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regenerate", metavar="WORKDIR",
                        help="opt-in (Julia): run stages 1-6 with this work directory")
    parser.add_argument("--out", help="write the result file and the 14 policies here "
                                      "instead of docs/thesis/results/t8/")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--julia", default=os.environ.get("MAAOS_JULIA_BIN", "julia"))
    parser.add_argument("--on-policy", action="store_true",
                        help="stage B (tests/t8_on_policy.py): on_policy_curves.json and the 7 "
                             "stream-0 policies instead of stage A")
    args = parser.parse_args(argv)
    if args.on_policy:
        return _on_policy(parser, args, out)
    if args.regenerate is None:
        if args.out is not None:
            parser.error("--out needs --regenerate")
        for line in report(load()):
            out(line)
        return 0
    target = pathlib.Path(args.out) if args.out else RESULTS
    document = regenerate(pathlib.Path(args.regenerate).resolve(), target.resolve(),
                          args.workers, args.julia, log=lambda s: print(s, file=sys.stderr))
    for line in report(document):
        out(line)
    return 0


def _on_policy(parser: argparse.ArgumentParser, args: argparse.Namespace,
               out: Callable[[str], object]) -> int:
    """`--on-policy`: the same CLI over stage B (`tests/t8_on_policy.py`)."""
    from tests import t8_on_policy
    if args.regenerate is None:
        if args.out is not None:
            parser.error("--out needs --regenerate")
        for line in t8_on_policy.report(t8_on_policy.load()):
            out(line)
        return 0
    target = pathlib.Path(args.out) if args.out else t8_on_policy.RESULTS
    document = t8_on_policy.regenerate(pathlib.Path(args.regenerate).resolve(), target.resolve(),
                                       args.workers, args.julia,
                                       log=lambda s: print(s, file=sys.stderr))
    for line in t8_on_policy.report(document):
        out(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
