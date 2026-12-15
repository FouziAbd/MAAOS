"""Phase T8 learning curve, stage B (reported, not gated): the harness (not a test module).

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 10 ("Stage B", fixed before
the run), with decisions 4, 6, 7 and 9. CoopGrid-Wedge-PO, structured fitter only, greedy
on-policy collection. It reuses the stage-A functions of `tests/t8_learning.py`.

The protocol. Streams d = 0..19, the grid N in `NS` = (5, 10, 20, 50, 100, 200, 500). Stream d,
episode e runs through the REAL loop on backend seed `500_000 + 10_000 * d + e`; the policy is
deterministic, so there is no planner seed. Round r collects the batch of episodes
`[NS[r-1], NS[r])` (round 0: `[0, 5)`) of every stream:

    round 0    the COMMITTED untrained model (`untrained_tables()`, `untrained_policy()`,
               `UNTRAINED_VERSION`) collects episodes 0-4
    round r    the model fitted at NS[r-1] collects, with its own solved policy and its own
               belief update (`composition_for(tables as read back from the file, policy,
               version)`), episodes NS[r-1] .. NS[r]-1

After each round every stream is refitted on ALL its episodes so far,
`fit_parameters(UNTRAINED, PROBLEM, episodes, version=ModelVersion(1,
"coopgrid-wedge-po-fit-p-d{dd}-n{nnn}"))`, compiled, written to `WORKDIR/n{nnn}/` and solved
by ONE `julia/solve_many.jl` call over that directory: seven calls, 140 models. An episode is
recorded whatever its outcome; a collection episode that faults or cannot be recorded stops the
run (`CollectionFault`, `t8_data.RecordMismatch`).

Every solve runs under the live-belief stopping rule of `julia/solve_many.jl` (decision 6,
amendment 1); a point records the policy's `stopped` record or None. Then every policy is
audited (decision 7, the defaults; a failed audit is recorded, never raised) and evaluated
on seeds 0..1999 exactly as in stage A (`t8_learning.evaluate_model`), paired with the
true-model reference
`composition("pomdp")`; the round-0 collector `composition("untrained")` is evaluated as a
reference too. The result is `on_policy_curves.json` and the 7 stream-0 policies under
`on_policy_policies/`; the file has a fixed key order and no timestamps, hosts, paths or
durations, and depends neither on the number of workers nor on timing.

    python -B -m tests.t8_learning --on-policy
    python -B -m tests.t8_learning --on-policy --regenerate WORKDIR [--out DIR] [--workers K]
                                                                    [--julia BIN]
"""
from __future__ import annotations

import inspect
import json
import pathlib
import re
import shutil
import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from app.assembly import assemble_loop
from domains import cooperative_grid_wedge_po as wedge
from domains.cooperative_grid_wedge_po import (
    DOMAIN as PACKAGE,
    UNTRAINED_VERSION,
    composition_for,
    untrained_policy,
    untrained_tables,
)
from domains.cooperative_grid_wedge_po.environment import make_environment
from pomdp import AlphaVectorPolicy, Tables, compile_tables
from pomdp.fit import Episode, FitResult, fit_parameters
from pomdp.ground import Grounding
from pomdp.simulate import SE_FACTOR, SLACK, audit_policy
from pomdp.tabular import episodes_digest
from runtime.loop import EpisodeOutcome
from runtime.policies import BeliefAwarePolicy
from shared.versioning import ModelVersion
from tests import t7_evaluation, t8_data
from tests import t8_learning as A
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED
from tests.t6_evaluation import bootstrap_ci

RESULTS = A.RESULTS
RESULT_FILE = "on_policy_curves.json"
POLICY_DIR = "on_policy_policies"
FORMAT = "maaos-t8-on-policy-curves/1"

NS = A.NS
STREAMS: Tuple[int, ...] = tuple(range(t8_data.STREAMS))
COLLECTION_BASE = 500_000
EVALUATION_SEEDS = A.EVALUATION_SEEDS
REPLAY_SEEDS = A.REPLAY_SEEDS
REPLAY_STREAM = 0
REFERENCES: Tuple[str, ...] = ("pomdp", "untrained")
START_TABLES = wedge.ARTIFACTS / "untrained_tables.json"
START_POLICY = wedge.ARTIFACTS / "untrained_pomdp_policy.json"
SOLVE_MANY = A.REPO / "julia" / "solve_many.jl"
#: The skills whose executed calls each collection record counts.
COUNTED_SKILLS: Tuple[Tuple[str, str], ...] = (("inspect_calls", "Inspect"),
                                                ("clear_jam_calls", "ClearJam"))


def max_live_beliefs() -> int:
    """The live-belief limit of `julia/solve_many.jl` (ADR T8, decision 6, amendment 1)."""
    found = re.findall(r"^const MAX_LIVE_BELIEFS = (\d+)$",
                       SOLVE_MANY.read_text(encoding="utf-8"), flags=re.MULTILINE)
    if len(found) != 1:
        raise RuntimeError(f"{SOLVE_MANY.name} does not declare MAX_LIVE_BELIEFS once")
    return int(found[0])


class CollectionFault(RuntimeError):
    """A collection episode faulted; the protocol stops instead of working around it."""


# ── names and seeds ─────────────────────────────────────────────────────────────────────────
def stem(d: int, n: int) -> str:
    """`fit-p-d00-n005`."""
    return f"fit-p-d{d:02d}-n{n:03d}"


def label(d: int, n: int) -> str:
    return f"coopgrid-wedge-po-{stem(d, n)}"


def version(d: int, n: int) -> ModelVersion:
    return ModelVersion(1, label(d, n))


def backend_seed(d: int, e: int) -> int:
    return COLLECTION_BASE + 10_000 * d + e


def round_dir(workdir: pathlib.Path, n: int) -> pathlib.Path:
    return workdir / f"n{n:03d}"


def batch(r: int) -> Tuple[int, int]:
    """The episode range [start, stop) round r collects."""
    return (0 if r == 0 else NS[r - 1]), NS[r]


def points() -> Tuple[Tuple[int, int], ...]:
    """Every (d, N) in the file's order."""
    return tuple((d, n) for d in STREAMS for n in NS)


# ── the collector ───────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Collected:
    """One collection episode: the privileged record and what the loop reported."""
    episode: Episode
    outcome: str
    faults: int
    discrepancies: int


_SKILL: Dict[str, str] = {a.name: a.skill for a in Grounding(DOMAIN, PROBLEM).actions}


def start_model() -> Tuple[Tables, AlphaVectorPolicy, ModelVersion]:
    """The round-0 collector: the committed untrained tables, policy and version."""
    return untrained_tables(), untrained_policy(), UNTRAINED_VERSION


def collect_episode(tables: Tables, policy: AlphaVectorPolicy, model: ModelVersion, d: int,
                    e: int) -> Collected:
    """Episode e of stream d, collected greedily by one model through the real loop."""
    parts = composition_for(tables, policy, model)
    track = parts["symbolic_track"]
    built = assemble_loop(PACKAGE, policy=BeliefAwarePolicy(),
                          environment=make_environment(seed=backend_seed(d, e)), **parts)
    result = built.run()
    faults = sum(len(entry.faults) for entry in result.history.entries)
    if result.outcome == EpisodeOutcome.FAULTED or faults:
        raise CollectionFault(f"stream {d}, episode {e} ({model.label}): outcome "
                              f"{result.outcome.value}, {faults} faults: {result.reason}")
    episode = t8_data.record(result, track, t7_evaluation.literal_state,
                             wedge.ENCODER.action_name)
    return Collected(episode=episode, outcome=str(result.outcome.value), faults=faults,
                     discrepancies=len(result.discrepancies))


def collect(tables: Tables, policy: AlphaVectorPolicy, model: ModelVersion, d: int,
            start: int, stop: int) -> Tuple[Collected, ...]:
    return tuple(collect_episode(tables, policy, model, d, e) for e in range(start, stop))


def collection_record(collector: str, start: int, stop: int,
                      runs: Sequence[Collected]) -> Dict[str, Any]:
    skills = [_SKILL[t.action] for c in runs for t in c.episode.transitions]
    record: Dict[str, Any] = {
        "collector": collector,
        "episodes": [start, stop - 1],
        "outcomes": {key: sum(c.outcome in {o.value for o in group} for c in runs)
                     for key, group in A.OUTCOMES},
        "faults": sum(c.faults for c in runs),
        "discrepancies": sum(c.discrepancies for c in runs),
        "executed_calls": len(skills)}
    for key, skill in COUNTED_SKILLS:
        record[key] = skills.count(skill)
    return record


# ── the fit ─────────────────────────────────────────────────────────────────────────────────
def fit_point(d: int, n: int, episodes: Sequence[Episode]) -> Tuple[FitResult, str]:
    """The structured fit of stream d on its first n episodes and its tables text."""
    if len(episodes) != n:
        raise ValueError(f"stream {d} at N = {n} got {len(episodes)} episodes")
    fit = fit_parameters(UNTRAINED, PROBLEM, episodes, version=version(d, n))
    return fit, compile_tables(fit.domain, PROBLEM).dumps()


def as_read_back(text: str) -> Tables:
    """Tables as the harness reads them back from the file it wrote."""
    return Tables.from_json(json.loads(text))


# ── stage 1 (per round): collect, refit, write ──────────────────────────────────────────────
def _collector(r: int, d: int, workdir: pathlib.Path
               ) -> Tuple[Tables, AlphaVectorPolicy, ModelVersion]:
    if r == 0:
        return start_model()
    n = NS[r - 1]
    base = round_dir(workdir, n)
    return (A.read_tables(base / (stem(d, n) + A.TABLES_SUFFIX)),
            A.read_policy(base / (stem(d, n) + A.POLICY_SUFFIX)), version(d, n))


def _round(task: Tuple[int, int, str, Tuple[Episode, ...]]
           ) -> Tuple[Tuple[Collected, ...], Dict[str, Any]]:
    r, d, workdir, previous = task
    base = pathlib.Path(workdir)
    start, stop = batch(r)
    if len(previous) != start:
        raise ValueError(f"round {r}, stream {d}: {len(previous)} earlier episodes, not {start}")
    tables, policy, model = _collector(r, d, base)
    runs = collect(tables, policy, model, d, start, stop)
    episodes = previous + tuple(c.episode for c in runs)
    fit, text = fit_point(d, stop, episodes)
    (round_dir(base, stop) / (stem(d, stop) + A.TABLES_SUFFIX)).write_text(text,
                                                                          encoding="utf-8")
    data = {"fit": A.fit_record(fit), "episodes_digest": episodes_digest(episodes),
            "collection": collection_record(model.label, start, stop, runs)}
    return runs, data


def run_round(r: int, workdir: pathlib.Path, episodes: Dict[int, Tuple[Episode, ...]],
              workers: int) -> Dict[int, Dict[str, Any]]:
    """Round r for every stream: collect the batch, refit, write the 20 tables files. Extends
    `episodes` in place and returns each stream's data record."""
    n = NS[r]
    target = round_dir(workdir, n)
    target.mkdir(parents=True, exist_ok=True)
    out = A._map(_round, [(r, d, str(workdir), episodes[d]) for d in STREAMS], workers)
    data = {}
    for d, (runs, record) in zip(STREAMS, out):
        episodes[d] = episodes[d] + tuple(c.episode for c in runs)
        data[d] = record
    present = sorted(p.name for p in target.glob("*" + A.TABLES_SUFFIX))
    if present != sorted(stem(d, n) + A.TABLES_SUFFIX for d in STREAMS):
        raise RuntimeError(f"{target} holds other tables files than round {r}'s")
    return data


# ── stage 3: audits; stage 4: evaluation ────────────────────────────────────────────────────
def _audit(task: Tuple[str, str]) -> Dict[str, Any]:
    """Stage A's audit record plus the policy's stop record (None when the rule did not stop
    its solve). A failed audit is recorded, not raised."""
    name, workdir = task
    solved = A._audit(task)
    policy = json.loads((pathlib.Path(workdir) / (name + A.POLICY_SUFFIX))
                        .read_text(encoding="utf-8"))
    solved["stopped"] = policy.get("stopped")
    return solved


def audit_all(workdir: pathlib.Path, workers: int) -> Dict[Tuple[int, int], Dict[str, Any]]:
    keys = list(points())
    tasks = [(stem(d, n), str(round_dir(workdir, n))) for d, n in keys]
    return dict(zip(keys, A._map(_audit, tasks, workers)))


def _evaluate(task: Tuple[str, int, int, str]) -> List[A.Row]:
    kind, d, n, workdir = task
    if kind != "model":
        return A.evaluate_reference(kind, EVALUATION_SEEDS)
    base = round_dir(pathlib.Path(workdir), n)
    return A.evaluate_model(A.read_tables(base / (stem(d, n) + A.TABLES_SUFFIX)),
                            A.read_policy(base / (stem(d, n) + A.POLICY_SUFFIX)), version(d, n),
                            EVALUATION_SEEDS)


def evaluate_all(workdir: pathlib.Path, workers: int
                 ) -> Tuple[Dict[str, List[A.Row]], Dict[Tuple[int, int], List[A.Row]]]:
    tasks = ([(name, -1, -1, str(workdir)) for name in REFERENCES]
             + [("model", d, n, str(workdir)) for d, n in points()])
    rows = A._map(_evaluate, tasks, workers)
    references = {name: rows[i] for i, name in enumerate(REFERENCES)}
    models = {key: rows[len(REFERENCES) + i] for i, key in enumerate(points())}
    return references, models


# ── stage 5: the document ───────────────────────────────────────────────────────────────────
def point_record(d: int, n: int, data: Dict[str, Any], solved: Dict[str, Any],
                 rows: Sequence[A.Row], true: Sequence[float]) -> Dict[str, Any]:
    returns = [r[0] for r in rows]
    record: Dict[str, Any] = {"d": d, "n": n, "label": label(d, n)}
    record.update(data["fit"])
    record["episodes_digest"] = data["episodes_digest"]
    record["collection"] = data["collection"]
    record.update({
        "tables_sha256": solved["tables_sha256"],
        "policy_sha256": solved["policy_sha256"],
        "alpha_vectors": solved["alpha_vectors"],
        "value_b0": solved["value_b0"],
        "stopped": solved["stopped"],
        "audit": solved["audit"],
        "evaluation": {
            "mean_return": statistics.fmean(returns),
            "diff_true": statistics.fmean([x - t for x, t in zip(returns, true)]),
            "outcomes": A.outcome_counts(rows),
            "faults": sum(r[2] for r in rows),
            "discrepancies": sum(r[3] for r in rows)},
    })
    if d == REPLAY_STREAM:
        record["replay"] = A.replay_record(rows[:len(REPLAY_SEEDS)])
    return record


def find(records: Sequence[Dict[str, Any]], d: int, n: int) -> Dict[str, Any]:
    for r in records:
        if (r["d"], r["n"]) == (d, n):
            return r
    raise KeyError((d, n))


def curve(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per N: the stream mean of `mean_return` and of `diff_true`, 95% bootstrap over streams."""
    out = []
    for n in NS:
        pts = [find(records, d, n)["evaluation"] for d in STREAMS]
        out.append({"n": n, "mean_return": A.interval([p["mean_return"] for p in pts]),
                    "diff_true": A.interval([p["diff_true"] for p in pts])})
    return out


def stage_a(path: pathlib.Path = RESULTS / A.RESULT_FILE) -> Dict[str, Any]:
    """The stage-A fit curve as committed, at the same N, with the file's sha256."""
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    rows = [row for row in document["curves"]["fit"] if row["n"] in NS]
    if [row["n"] for row in rows] != list(NS):
        raise RuntimeError(f"{path.name} lacks a grid point of stage B")
    return {"file": A.RESULT_FILE, "sha256": A.sha256(raw), "learner": "fit", "curve": rows}


def first_inspect(records: Sequence[Dict[str, Any]], d: int) -> Optional[Dict[str, Any]]:
    """The first collection batch of stream d with an executed `Inspect`, or None."""
    for r, n in enumerate(NS):
        c = find(records, d, n)["collection"]
        if c["inspect_calls"]:
            return {"round": r, "collector": c["collector"], "episodes": c["episodes"],
                    "inspect_calls": c["inspect_calls"]}
    return None


def reported(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    names = [p["name"] for p in find(records, STREAMS[0], NS[0])["parameters"]]

    def param(d: int, n: int, name: str) -> Dict[str, Any]:
        return next(p for p in find(records, d, n)["parameters"] if p["name"] == name)

    trials = [{"n": n, "parameters": {name: {
        "mean_trials": statistics.fmean(param(d, n, name)["trials"] for d in STREAMS),
        "min_trials": min(param(d, n, name)["trials"] for d in STREAMS),
        "no_data_streams": sum("no_data" in param(d, n, name)["flags"] for d in STREAMS)}
        for name in names}} for n in NS]
    streams = [{"d": d, "first_inspect": first_inspect(records, d)} for d in STREAMS]
    failed = [r["label"] for r in records if not r["audit"]["passes"]]
    unsound = [r["label"] for r in records
               if r["evaluation"]["faults"] or r["evaluation"]["discrepancies"]]
    collection = [r["collection"] for r in records]
    stops = []
    for r, n in enumerate(NS):
        stopped = [find(records, d, n) for d in STREAMS if find(records, d, n)["stopped"]]
        stops.append({"round": r, "n": n, "stopped": len(stopped),
                      "streams": [p["d"] for p in stopped],
                      "largest_gap": max((p["stopped"]["upper"] - p["stopped"]["lower"]
                                          for p in stopped), default=None)})
    return {
        "stopped_solves": stops,
        "trials": trials,
        "inspect": {"streams": streams,
                    "streams_ever": sum(s["first_inspect"] is not None for s in streams)},
        "audits": {"passed": len(records) - len(failed), "policies": len(records),
                   "failed": failed},
        "evaluation": {"faults": sum(r["evaluation"]["faults"] for r in records),
                       "discrepancies": sum(r["evaluation"]["discrepancies"] for r in records),
                       "points_with_faults_or_discrepancies": unsound},
        "collection": {"episodes": sum(c["episodes"][1] - c["episodes"][0] + 1
                                       for c in collection),
                       "faults": sum(c["faults"] for c in collection),
                       "discrepancies": sum(c["discrepancies"] for c in collection),
                       "executed_calls": sum(c["executed_calls"] for c in collection),
                       "inspect_calls": sum(c["inspect_calls"] for c in collection),
                       "clear_jam_calls": sum(c["clear_jam_calls"] for c in collection)},
    }


def settings(solver: Dict[str, Any]) -> Dict[str, Any]:
    boot = inspect.signature(bootstrap_ci).parameters
    aud = inspect.signature(audit_policy).parameters
    return {
        "domain": "cooperative_grid_wedge_po",
        "stage": "B (reported, not gated): greedy on-policy collection, ADR T8 decision 10",
        "grid": {"streams": [STREAMS[0], STREAMS[-1]], "ns": list(NS), "learner": "fit",
                 "label": "coopgrid-wedge-po-fit-p-d{dd}-n{nnn}",
                 "fit_input": UNTRAINED.model_version.label},
        "collection": {
            "backend_seed": f"{COLLECTION_BASE} + 10000 * d + e",
            "planner_seed": None,
            "rounds": [{"round": r, "collector": (UNTRAINED_VERSION.label if r == 0
                                                  else "coopgrid-wedge-po-fit-p-d{dd}-n"
                                                  f"{NS[r - 1]:03d}"),
                        "episodes": [batch(r)[0], batch(r)[1] - 1]} for r in range(len(NS))],
            "refit": "stream d at N is fitted on all its episodes 0..N-1",
            "greedy": "no exploration bonus, no random calls",
            "solve": "one julia/solve_many.jl call per round over that round's 20 tables"},
        "start_model": {"label": UNTRAINED_VERSION.label,
                        "tables": START_TABLES.name,
                        "tables_sha256": A.sha256(START_TABLES.read_bytes()),
                        "policy": START_POLICY.name,
                        "policy_sha256": A.sha256(START_POLICY.read_bytes())},
        "evaluation_seeds": [EVALUATION_SEEDS.start, EVALUATION_SEEDS.stop - 1],
        "replay": {"stream": REPLAY_STREAM, "seeds": [REPLAY_SEEDS.start, REPLAY_SEEDS.stop - 1]},
        "bootstrap": {"level": 0.95, "seed": boot["seed"].default,
                      "resamples": boot["resamples"].default},
        "audit": {"episodes": aud["episodes"].default, "max_calls": aud["max_calls"].default,
                  "seed": aud["seed"].default, "se_factor": SE_FACTOR, "slack": SLACK},
        "solver": solver,
        "max_live_beliefs": max_live_beliefs(),
    }


def results(data: Dict[Tuple[int, int], Dict[str, Any]],
            solved: Dict[Tuple[int, int], Dict[str, Any]], references: Dict[str, List[A.Row]],
            models: Dict[Tuple[int, int], List[A.Row]]) -> Dict[str, Any]:
    solvers = {json.dumps(s["solver"], sort_keys=True) for s in solved.values()}
    if len(solvers) != 1:
        raise RuntimeError(f"the policies record {len(solvers)} different solver blocks")
    solver = next(iter(solved.values()))["solver"]
    true = [r[0] for r in references[A.REFERENCE]]
    records = [point_record(d, n, data[(d, n)], solved[(d, n)], models[(d, n)], true)
               for d, n in points()]
    return {"format": FORMAT, "settings": settings(solver),
            "references": A.reference_records(references, REFERENCES),
            "points": records, "curve": curve(records), "stage_a": stage_a(),
            "reported": reported(records)}


# ── the run ─────────────────────────────────────────────────────────────────────────────────
def write_results(document: Dict[str, Any], workdir: pathlib.Path, out: pathlib.Path) -> None:
    (out / POLICY_DIR).mkdir(parents=True, exist_ok=True)
    (out / RESULT_FILE).write_text(A.dumps(document), encoding="utf-8")
    for n in NS:
        name = stem(REPLAY_STREAM, n) + A.POLICY_SUFFIX
        shutil.copyfile(round_dir(workdir, n) / name, out / POLICY_DIR / name)


def regenerate(workdir: pathlib.Path, out: pathlib.Path, workers: int, julia: str,
               log: Callable[[str], object] = print) -> Dict[str, Any]:
    clock = time.monotonic()

    def stage(what: str) -> None:
        nonlocal clock
        now = time.monotonic()
        log(f"{what}: {now - clock:.1f} s")
        clock = now

    workdir.mkdir(parents=True, exist_ok=True)
    episodes: Dict[int, Tuple[Episode, ...]] = {d: () for d in STREAMS}
    data: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for r, n in enumerate(NS):
        for d, record in run_round(r, workdir, episodes, workers).items():
            data[(d, n)] = record
        stage(f"round {r} (collect episodes {batch(r)[0]}-{batch(r)[1] - 1}, refit at N = {n})")
        A.solve(round_dir(workdir, n), julia)
        stage(f"round {r} (solve_many.jl, 20 models at N = {n})")
    solved = audit_all(workdir, workers)
    stage("audit (140 policies)")
    references, models = evaluate_all(workdir, workers)
    stage("evaluation (140 models and 2 references, seeds 0-1999)")
    document = results(data, solved, references, models)
    write_results(document, workdir, out)
    stage("statistics, write")
    return document


# ── the offline report ──────────────────────────────────────────────────────────────────────
def load(path: pathlib.Path = RESULTS / RESULT_FILE) -> Dict[str, Any]:
    document: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def report(document: Dict[str, Any]) -> List[str]:
    s = document["settings"]
    pts = document["points"]
    rep = document["reported"]
    lines = [f"T8 stage B (reported, not gated), CoopGrid-Wedge-PO: {len(pts)} models, greedy "
             f"on-policy collection, evaluation seeds {s['evaluation_seeds'][0]}-"
             f"{s['evaluation_seeds'][1]}, 95% bootstrap CI over the {len(STREAMS)} streams.",
             "", "On-policy (stage B) beside uniform exploration (stage A, "
                 f"{document['stage_a']['file']}), structured fit:", "",
             "| N | Stage B mean return | Stage B − true model | Stage A mean return "
             "| Stage A − true model | Audits passed | Halted | Budget |",
             "|---|---|---|---|---|---|---|---|"]
    a_rows = {row["n"]: row for row in document["stage_a"]["curve"]}
    for row in document["curve"]:
        n = row["n"]
        at = [find(pts, d, n) for d in STREAMS]
        lines.append(
            f"| {n} | {A._ci(row['mean_return'])} | {A._ci(row['diff_true'], '+')} "
            f"| {A._ci(a_rows[n]['mean_return'])} | {A._ci(a_rows[n]['diff_true'], '+')} "
            f"| {sum(p['audit']['passes'] for p in at)}/{len(STREAMS)} "
            f"| {sum(p['evaluation']['outcomes']['halted'] for p in at)} "
            f"| {sum(p['evaluation']['outcomes']['budget'] for p in at)} |")
    lines += ["", "References (seeds 0-1999):"]
    for name, r in document["references"].items():
        lines.append(f"- {name}: {r['mean_return']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}]")
    names = list(rep["trials"][0]["parameters"])
    lines += ["", "Trials per parameter over the 20 streams (mean / min / streams with no_data):",
              "", "| N | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for row in rep["trials"]:
        cells = [f"{p['mean_trials']:.1f} / {p['min_trials']} / {p['no_data_streams']}"
                 for p in row["parameters"].values()]
        lines.append(f"| {row['n']} | " + " | ".join(cells) + " |")
    lines += ["", "Collection per round (all 20 streams):", "",
              "| Round | Episodes | Collector | Goal | Halted | Budget | Discrepancies "
              "| Calls | Inspect | ClearJam |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r, n in enumerate(NS):
        cs = [find(pts, d, n)["collection"] for d in STREAMS]
        lines.append(
            f"| {r} | {cs[0]['episodes'][0]}-{cs[0]['episodes'][1]} "
            f"| {s['collection']['rounds'][r]['collector']} "
            f"| {sum(c['outcomes']['goal'] for c in cs)} "
            f"| {sum(c['outcomes']['halted'] for c in cs)} "
            f"| {sum(c['outcomes']['budget'] for c in cs)} "
            f"| {sum(c['discrepancies'] for c in cs)} | {sum(c['executed_calls'] for c in cs)} "
            f"| {sum(c['inspect_calls'] for c in cs)} | {sum(c['clear_jam_calls'] for c in cs)} |")
    ins = rep["inspect"]
    firsts = [f"d{st['d']:02d}: round {st['first_inspect']['round']}"
              for st in ins["streams"] if st["first_inspect"] is not None]
    ev, co = rep["evaluation"], rep["collection"]
    lines += ["", "Reported:",
              f"- streams that ever inspect during collection: {ins['streams_ever']} of "
              f"{len(STREAMS)}" + (f" ({', '.join(firsts)})" if firsts else ""),
              "- solves stopped by the live-belief rule (limit "
              f"{s['max_live_beliefs']}), per round: "
              + "; ".join(f"round {st['round']} (N={st['n']}): {st['stopped']}"
                          + (f" (streams {', '.join(str(d) for d in st['streams'])}; largest "
                             f"gap {st['largest_gap']:.4f})" if st["stopped"] else "")
                          for st in rep["stopped_solves"]),
              f"- audits passed: {rep['audits']['passed']} of {rep['audits']['policies']}"
              + (f"; failed: {', '.join(rep['audits']['failed'])}"
                 if rep["audits"]["failed"] else ""),
              f"- evaluation episodes: {ev['faults']} faults, {ev['discrepancies']} discrepancies",
              f"- collection episodes ({co['episodes']}): {co['faults']} faults, "
              f"{co['discrepancies']} discrepancies, {co['executed_calls']} executed calls, "
              f"{co['inspect_calls']} Inspect, {co['clear_jam_calls']} ClearJam"]
    return lines
