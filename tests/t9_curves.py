"""Phase T9 harness, part 2: the evaluation of candidates (not a test module).

ADR `docs/decisions/T9_GENERATION.md`, decisions 7, 9 and 10; gate G-G items 2-6 in
`docs/thesis/THESIS_IMPLEMENTATION.md`. CoopGrid-Wedge-PO, the T8 stage-A data
(`tests/t8_data.py`), T8's solver, audit and evaluation (`tests/t8_learning.py`), unchanged.

A candidate is (id, set, DomainIR, ProblemIR) with no parameter value. Two sources:

    stand_ins()             the true structure and four hand-edited variants, written as the LLM
                            is asked to write a model (`written`) and loaded through
                            `pomdp.generation.accept`; one set, "stand-ins"
    llm_sets(run)           every usable sample of a stored run (`tests.t9_generation.replay`);
                            one set per model; unusable samples stay in the denominators

The grid, per candidate c, stream d and N (`t8_learning.NS`):

    1 data check       `fit_parameters(c, first N episodes of d)`; rejected when `unexplained > 0`;
                       rejection must be monotone in N (`rejection_profile`); the pool (all
                       10,000 episodes) decides "consistent"
    2 compile          not rejected: `compile_tables`; the model is keyed by its NUMERIC content
                       (`model_key`); a model above `MAX_STATES` states is not solved
    3 solve            ONE `julia/solve_many.jl` call over the distinct models (opt-in Julia),
                       under a memory watchdog; audit (`audit_policy`, T8 defaults); evaluate on
                       the real loop, seeds 0-1999, `composition_for(tables, policy, version)`
    4 curves           `A(d, N)`, `G(d, N)` with the fallback to T8's tabular return, `G - F`
                       and `G - B` with the T8 bootstrap over the 20 streams; per candidate set
    5 unchecked        at N = 100 on every stream, every candidate is fitted, solved and run
                       WITHOUT the data check (reported once)
    6 structure        DBN edge precision and recall, stricter/looser preconditions, parameters

The document (`maaos-t9-generation-curves/1`) has a fixed key order and no timestamps, paths,
host names or durations; the same inputs give the same bytes.

    python -B -m tests.t9_curves --stand-ins WORKDIR [--julia BIN] [--workers K] [--out DIR]
    python -B -m tests.t9_curves --regenerate WORKDIR --run RUN [--julia BIN] [--workers K]
                                 [--out DIR]
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from pomdp import Tables, compile_tables
from pomdp.dbn import dbn_view
from pomdp.fit import FitResult, fit_parameters
from pomdp.generation import Stamp, accept, model_slug
from pomdp.ground import Grounding, State, sorted_states, state_text
from pomdp.reference import ReferenceModel
from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion
from tests import t8_data, t8_learning
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM

REPO = pathlib.Path(__file__).resolve().parents[1]
FORMAT = "maaos-t9-generation-curves/1"
RESULT_FILE = "generation_curves.json"
TABLES_DIR = "tables"
DOMAIN_LABEL = "coopgrid-wedge-po"
NS: Tuple[int, ...] = t8_learning.NS
DATASETS: Tuple[int, ...] = t8_learning.DATASETS
GATE_N = t8_learning.GATE_N
MAX_STATES = 200
EXAMPLES = 5
STAND_INS = "stand-ins"
GATED = "gemma4:31b-cloud"
#: Gate G-G items 2-5 (thresholds fixed 2026-12-16; items 2 and 3 as a fraction of K).
USABLE_FRACTION = 0.8          # item 2: 16 of 20
CONSISTENT_FRACTION = 0.5      # item 3: 10 of 20
GATE_G_F = -0.05               # item 4: lower CI bound of G - F at N = 100 above it
GATE_G_B = 0.05                # item 5: lower CI bound of G - B at N = 100 above it
#: The watchdog of the Julia process: its resident memory, and the machine's available memory.
MEMORY_LIMIT = 8 * 2 ** 30
MIN_AVAILABLE = 3 * 2 ** 30

REJECTED = "rejected"
UNSOLVED = "unsolved"
#: One grid value: a return (accepted and solved), REJECTED, or UNSOLVED (accepted, not solved).
Value = Union[float, str]


# ── candidates ──────────────────────────────────────────────────────────────────────────────
#: The skill keys of `DomainIR.canonical()` that a written model does not carry (F4, F7, F9).
CANONICAL_ONLY = ("cost", "dependencies", "observations", "predicted_world_effects",
                  "provenance")


def written(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
    """The model as the LLM is asked to write it: the canonical form without the canonical-only
    skill keys and without parameter values."""
    d = domain.canonical()
    for s in d["skills"]:
        for k in CANONICAL_ONLY:
            s.pop(k, None)
    for q in d.get("parameters", []):
        q.pop("value", None)
    return {"domain": d, "problem": problem.canonical()}


def skill_of(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def stand_in_documents() -> Dict[str, Dict[str, Any]]:
    """The five stand-ins of ADR decision 9, as written documents, in report order."""
    true = written(DOMAIN, PROBLEM)

    # A pull never wedges (the CoopGrid-Jam-PO behaviour): on a jammed door the pull is
    # deterministically `stuck`; the `wedge` outcome stays declared and unused.
    never = copy.deepcopy(true)
    skill_of(never, "CooperateOpen")["outcome_cases"][0]["distribution"] = {
        "deterministic": "stuck"}

    # One shake parameter for both cases: coarser, but it contradicts no single transition.
    one = copy.deepcopy(true)
    for case in skill_of(one, "ClearJam")["outcome_cases"]:
        if "bernoulli" in case["distribution"]:
            case["distribution"]["bernoulli"]["p"] = {"parameter": "shake_success"}
    one["domain"]["parameters"] = [q for q in one["domain"]["parameters"]
                                   if q["name"] != "wedged_shake_success"]

    # Inspect allowed anywhere while the door is closed (the hall condition dropped).
    anywhere = copy.deepcopy(true)
    skill_of(anywhere, "Inspect")["negative_preconditions"] = [
        {"name": "open", "args": ["door"]}]

    # Inspect only at a handle (the interface fixes Inspect(agent, door), so the handle is a
    # constant: handle_left).
    handle = copy.deepcopy(anywhere)
    skill_of(handle, "Inspect")["preconditions"] = [
        {"name": "at", "args": ["agent", "handle_left"]}]

    return {"true": true, "never_wedges": never, "one_shake": one,
            "inspect_anywhere": anywhere, "inspect_at_handle": handle}


@dataclass(frozen=True)
class Candidate:
    id: str
    set: str
    domain: DomainIR
    problem: ProblemIR


def stand_in_stamp(name: str) -> Stamp:
    return Stamp(version=ModelVersion(0, f"{DOMAIN_LABEL}-standin-{name}"),
                 source=f"hand-edited stand-in {name} (ADR T9, decision 9)")


@functools.lru_cache(maxsize=None)
def stand_ins() -> Tuple[Candidate, ...]:
    out = []
    for name, doc in stand_in_documents().items():
        domain, problem = accept(doc, stand_in_stamp(name))
        out.append(Candidate(f"standin-{name}", STAND_INS, domain, problem))
    return tuple(out)


@dataclass(frozen=True)
class CandidateSet:
    name: str
    samples: Tuple[str, ...]          # every sample id, usable or not: K = len(samples)
    candidates: Tuple[Candidate, ...]

    @property
    def gated(self) -> bool:
        return self.name == GATED


def stand_in_set() -> CandidateSet:
    cands = stand_ins()
    return CandidateSet(STAND_INS, tuple(c.id for c in cands), cands)


def llm_sets(run: str, root: Optional[pathlib.Path] = None) -> List[CandidateSet]:
    """One set per row of a stored run on the test domain (`TEST_PLAN`: the gated model's 20
    samples, its temperature-0 row, the stronger and the small model): its usable samples."""
    from tests import t9_generation as harness
    root = harness.REPLIES if root is None else root
    data = harness.manifest(run, root)
    if data["domain"] != "wedge":
        raise SystemExit(f"{run} is a run on {data['domain']!r}; the evaluation grid is "
                         f"CoopGrid-Wedge-PO's")
    out = []
    for model in data["models"]:
        samples, cands = [], []
        for g in harness.replay(run, model, root):
            sid = f"{model_slug(model)}-s{g.sample:02d}"
            samples.append(sid)
            if g.usable:
                assert g.domain is not None and g.problem is not None
                cands.append(Candidate(sid, model, g.domain, g.problem))
        out.append(CandidateSet(model, tuple(samples), tuple(cands)))
    return out


# ── data ────────────────────────────────────────────────────────────────────────────────────
def _stream(d: int) -> Tuple[t8_data.Episode, ...]:
    return t8_data.stream(d, t8_data.EPISODES)


def streams(workers: int = 1) -> Tuple[Tuple[t8_data.Episode, ...], ...]:
    """The 20 exploration streams of T8 stage A, 500 episodes each, in stream order."""
    return tuple(t8_learning._map(_stream, list(DATASETS), workers))


def pool(all_streams: Sequence[Sequence[t8_data.Episode]]) -> Tuple[t8_data.Episode, ...]:
    return tuple(e for s in all_streams for e in s)


# ── the data check (decision 7) ─────────────────────────────────────────────────────────────
def point_version(c: Candidate, d: int, n: int) -> ModelVersion:
    return ModelVersion(1, f"{DOMAIN_LABEL}-t9-{c.id}-d{d:02d}-n{n:03d}")


def fit_point(c: Candidate, d: int, n: int, stream: Sequence[t8_data.Episode]) -> FitResult:
    """The fit of candidate c on dataset d at N (the first N episodes of `stream`)."""
    return fit_parameters(c.domain, c.problem, stream[:n], version=point_version(c, d, n))


def examples(fit: FitResult) -> List[Dict[str, Any]]:
    return [{"episode": u.episode, "transition": u.transition, "reason": u.reason}
            for u in fit.unexplained_examples[:EXAMPLES]]


def pool_check(c: Candidate, episodes: Sequence[t8_data.Episode]) -> Dict[str, Any]:
    """One fit on the pool: `consistent` when nothing is unexplained."""
    fit = fit_parameters(c.domain, c.problem, episodes,
                         version=ModelVersion(1, f"{DOMAIN_LABEL}-t9-{c.id}-pool"))
    return {"episodes": len(episodes), "unexplained": fit.unexplained,
            "examples": examples(fit), "consistent": fit.unexplained == 0}


class NotMonotone(AssertionError):
    """A candidate rejected on N episodes is accepted on a superset."""


def rejection_profile(rejected: Sequence[bool], ns: Sequence[int] = NS) -> Optional[int]:
    """The smallest rejecting N of one stream; raise `NotMonotone` unless every larger N rejects
    too."""
    first: Optional[int] = None
    for n, r in zip(ns, rejected):
        if r and first is None:
            first = n
        elif not r and first is not None:
            raise NotMonotone(f"rejected at N = {first}, accepted at N = {n}")
    return first


# ── the numeric model key ───────────────────────────────────────────────────────────────────
def numeric_content(tables: Tables) -> Dict[str, Any]:
    """The numbers of a model: no format, no provenance, no version, no parameter names."""
    data = tables.to_json()
    return {k: data[k] for k in ("states", "actions", "observations", "T", "Z", "R", "b0",
                                 "terminals", "discount")}


def model_key(tables: Tables) -> str:
    blob = json.dumps(numeric_content(tables), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def model_stem(key: str) -> str:
    return f"m-{key[:16]}"


def model_version(key: str) -> ModelVersion:
    return ModelVersion(1, f"{DOMAIN_LABEL}-t9-{model_stem(key)}")


def compiled(fit: FitResult, c: Candidate) -> Tuple[Optional[Tables], Dict[str, Any]]:
    """The fitted candidate's tables and its model entry: key, size, status."""
    try:
        tables = compile_tables(fit.domain, c.problem)
    except Exception as exc:  # a candidate the compiler refuses is reported, not fatal
        return None, {"model": None, "status": "compile_error",
                      "error": f"{type(exc).__name__}: {exc}"}
    size = len(tables.states)
    return tables, {"model": model_key(tables), "states": size,
                    "status": "ok" if size <= MAX_STATES else "too_large"}


# ── the grid (one task per candidate and stream) ────────────────────────────────────────────
_CANDIDATES: Tuple[Candidate, ...] = ()
_STREAMS: Tuple[Tuple[t8_data.Episode, ...], ...] = ()


def stream_grid(c: Candidate, d: int, stream: Sequence[t8_data.Episode],
                ns: Sequence[int] = NS) -> Dict[str, Any]:
    """Every N of one (candidate, stream): the data check, the model of each accepted point, the
    smallest rejecting N; and the unchecked model at `GATE_N` (fitted whatever the check says)."""
    rows: List[Dict[str, Any]] = []
    unchecked: Optional[Dict[str, Any]] = None
    for n in ns:
        fit = fit_point(c, d, n, stream)
        row: Dict[str, Any] = {"n": n, "unexplained": fit.unexplained}
        entry: Optional[Dict[str, Any]] = None
        if fit.unexplained == 0 or n == GATE_N:
            _, entry = compiled(fit, c)
        if fit.unexplained == 0:
            assert entry is not None
            row.update(entry)
        if n == GATE_N:
            assert entry is not None
            unchecked = dict({"n": n, "unexplained": fit.unexplained}, **entry)
        rows.append(row)
    smallest = rejection_profile([r["unexplained"] > 0 for r in rows], ns)
    return {"candidate": c.id, "d": d, "rows": rows, "smallest_rejecting_n": smallest,
            "unchecked": unchecked}


def _grid_task(task: Tuple[int, int]) -> Dict[str, Any]:
    ci, d = task
    return stream_grid(_CANDIDATES[ci], d, _STREAMS[d])


def _pool_task(ci: int) -> Dict[str, Any]:
    return pool_check(_CANDIDATES[ci], pool(_STREAMS))


def grid(candidates: Sequence[Candidate], all_streams: Sequence[Sequence[t8_data.Episode]],
         workers: int = 1) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(the stream grids in candidate then stream order, the pool checks in candidate order)."""
    global _CANDIDATES, _STREAMS
    _CANDIDATES = tuple(candidates)
    _STREAMS = tuple(tuple(s) for s in all_streams)
    tasks = [(ci, d) for ci in range(len(candidates)) for d in DATASETS]
    grids = t8_learning._map(_grid_task, tasks, workers)
    pools = t8_learning._map(_pool_task, list(range(len(candidates))), workers)
    return grids, pools


# ── the distinct models: tables, solve, audit, evaluation ───────────────────────────────────
def distinct_models(candidates: Sequence[Candidate], grids: Sequence[Dict[str, Any]]
                    ) -> Dict[str, Dict[str, Any]]:
    """Every model key of the grid and of the unchecked run, in first-seen order, with the first
    point that gives it and how many points map to it."""
    out: Dict[str, Dict[str, Any]] = {}

    def add(key: Optional[str], entry: Dict[str, Any], cid: str, d: int, n: int,
            kind: str) -> None:
        if key is None:
            return
        rec = out.setdefault(key, {"key": key, "states": entry["states"],
                                   "status": entry["status"],
                                   "first": {"candidate": cid, "d": d, "n": n},
                                   "grid_points": 0, "unchecked_points": 0})
        rec[kind] += 1

    for g in grids:
        for row in g["rows"]:
            if row["unexplained"] == 0:
                add(row["model"], row, g["candidate"], g["d"], row["n"], "grid_points")
        u = g["unchecked"]
        add(u["model"], u, g["candidate"], g["d"], u["n"], "unchecked_points")
    stems = [model_stem(k) for k in out]
    if len(set(stems)) != len(stems):
        raise RuntimeError("two model keys share a 16-digit file stem")
    return out


def model_tables(record: Dict[str, Any], by_id: Mapping[str, Candidate],
                 all_streams: Sequence[Sequence[t8_data.Episode]]) -> Tables:
    first = record["first"]
    c = by_id[first["candidate"]]
    tables, entry = compiled(fit_point(c, first["d"], first["n"], all_streams[first["d"]]), c)
    if tables is None or entry["model"] != record["key"]:
        raise RuntimeError(f"model {record['key'][:16]} did not compile to the same key again")
    return tables


def write_tables(directory: pathlib.Path, models: Dict[str, Dict[str, Any]],
                 by_id: Mapping[str, Candidate],
                 all_streams: Sequence[Sequence[t8_data.Episode]]) -> List[str]:
    """The tables files of the models to solve; the directory must hold no other tables file."""
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for key, record in models.items():
        if record["status"] != "ok":
            continue
        name = model_stem(key)
        text = model_tables(record, by_id, all_streams).dumps()
        (directory / (name + t8_learning.TABLES_SUFFIX)).write_text(text, encoding="utf-8")
        names.append(name)
    present = sorted(p.name for p in directory.glob("*" + t8_learning.TABLES_SUFFIX))
    if present != sorted(n + t8_learning.TABLES_SUFFIX for n in names):
        raise RuntimeError(f"{directory} holds other tables files than the models'")
    return names


def _rss(pid: int) -> int:
    try:
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _available() -> int:
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 2 ** 62


def solve(directory: pathlib.Path, julia: str, log: Callable[[str], object] = print) -> str:
    """`julia/solve_many.jl` over the directory, from the repository root, under a watchdog: the
    process is killed when its resident memory passes `MEMORY_LIMIT` or the machine's available
    memory falls below `MIN_AVAILABLE`."""
    proc = subprocess.Popen([julia, "--project=julia", "julia/solve_many.jl", str(directory)],
                            cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = 0
    while True:
        try:
            out, err = proc.communicate(timeout=1.0)
            break
        except subprocess.TimeoutExpired:
            rss = _rss(proc.pid)
            peak = max(peak, rss)
            if rss > MEMORY_LIMIT or _available() < MIN_AVAILABLE:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"watchdog: julia stopped at {rss / 2 ** 30:.2f} GiB resident "
                                   f"({_available() / 2 ** 30:.2f} GiB available)")
    log(f"solve_many.jl: peak resident memory {peak / 2 ** 30:.2f} GiB")
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, out, err)
    return out


def _audit(task: Tuple[str, str]) -> Dict[str, Any]:
    name, directory = task
    base = pathlib.Path(directory)
    tables_path = base / (name + t8_learning.TABLES_SUFFIX)
    policy_path = base / (name + t8_learning.POLICY_SUFFIX)
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    policy = t8_learning.read_policy(policy_path)
    out = {"tables_sha256": t8_learning.sha256(tables_path.read_bytes()),
           "policy_sha256": t8_learning.sha256(policy_path.read_bytes()),
           "alpha_vectors": len(policy.alphas), "value_b0": policy.value_b0,
           "audit": t8_learning.audit_record(t8_learning.read_tables(tables_path), policy),
           "solver": dict(policy.solver)}
    if "stopped" in raw:
        out["stopped"] = raw["stopped"]
    return out


def evaluation_record(rows: Sequence[t8_learning.Row]) -> Dict[str, Any]:
    return {"mean_return": statistics.fmean(r[0] for r in rows),
            "outcomes": t8_learning.outcome_counts(rows),
            "faults": sum(r[2] for r in rows), "discrepancies": sum(r[3] for r in rows)}


def _evaluate(task: Tuple[str, str]) -> Dict[str, Any]:
    key, directory = task
    base = pathlib.Path(directory)
    name = model_stem(key)
    rows = t8_learning.evaluate_model(
        t8_learning.read_tables(base / (name + t8_learning.TABLES_SUFFIX)),
        t8_learning.read_policy(base / (name + t8_learning.POLICY_SUFFIX)),
        model_version(key), t8_learning.EVALUATION_SEEDS)
    return evaluation_record(rows)


def model_records(models: Dict[str, Dict[str, Any]], directory: pathlib.Path, workers: int,
                  log: Callable[[str], object]) -> List[Dict[str, Any]]:
    """Audit and evaluate every solved model; one record per distinct model, in key order."""
    solved = [k for k, r in models.items() if r["status"] == "ok"]
    clock = time.monotonic()
    audits = t8_learning._map(_audit, [(model_stem(k), str(directory)) for k in solved], workers)
    log(f"audit: {time.monotonic() - clock:.1f} s ({len(solved)} policies)")
    clock = time.monotonic()
    evaluations = t8_learning._map(_evaluate, [(k, str(directory)) for k in solved], workers)
    log(f"evaluation: {time.monotonic() - clock:.1f} s ({len(solved)} models x "
        f"{len(t8_learning.EVALUATION_SEEDS)} seeds)")
    done = {k: (a, e) for k, a, e in zip(solved, audits, evaluations)}
    out = []
    for key in sorted(models):
        r = models[key]
        record: Dict[str, Any] = {"key": key, "file": model_stem(key), "states": r["states"],
                                  "status": r["status"], "first": r["first"],
                                  "grid_points": r["grid_points"],
                                  "unchecked_points": r["unchecked_points"]}
        if key in done:
            audit, evaluation = done[key]
            record.update({k: audit[k] for k in ("tables_sha256", "policy_sha256",
                                                 "alpha_vectors", "value_b0", "audit")})
            if "stopped" in audit:
                record["stopped"] = audit["stopped"]
            record["evaluation"] = evaluation
            record["solver"] = audit["solver"]
        out.append(record)
    return out


# ── curves and gate statistics (pure) ───────────────────────────────────────────────────────
def t8_points(document: Mapping[str, Any]) -> Tuple[Dict[Tuple[int, int], float],
                                                    Dict[Tuple[int, int], float]]:
    """(F, B): T8's true-structure fit and tabular model, mean return per (d, N)."""
    F: Dict[Tuple[int, int], float] = {}
    B: Dict[Tuple[int, int], float] = {}
    for p in document["points"]:
        (F if p["learner"] == "fit" else B)[(p["d"], p["n"])] = p["evaluation"]["mean_return"]
    return F, B


def g_point(values: Mapping[str, Value], b: float) -> Dict[str, Any]:
    """`A(d, N)` and `G(d, N)` at one point from each candidate's value there: the mean return
    over the accepted and solved candidates, or the tabular return `b` when there is none."""
    accepted = [cid for cid, v in values.items() if not isinstance(v, str)]
    unsolved = [cid for cid, v in values.items() if v == UNSOLVED]
    if accepted:
        g = statistics.fmean(float(values[cid]) for cid in accepted)
    else:
        g = b
    return {"accepted": accepted, "unsolved": unsolved, "G": g, "fallback": not accepted}


def set_points(values: Mapping[Tuple[str, int, int], Value], ids: Sequence[str],
               B: Mapping[Tuple[int, int], float],
               ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS
               ) -> Dict[Tuple[int, int], Dict[str, Any]]:
    return {(d, n): g_point({cid: values[(cid, d, n)] for cid in ids}, B[(d, n)])
            for d in ds for n in ns}


def set_curve(points: Mapping[Tuple[int, int], Dict[str, Any]],
              F: Mapping[Tuple[int, int], float], B: Mapping[Tuple[int, int], float],
              ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS) -> List[Dict[str, Any]]:
    """Per N: the stream mean of G, of G - F and of G - B with the T8 bootstrap interval over
    the streams, and the number of fallbacks."""
    out = []
    for n in ns:
        g = [points[(d, n)]["G"] for d in ds]
        out.append({"n": n,
                    "G": t8_learning.interval(g),
                    "G_minus_F": t8_learning.interval([x - F[(d, n)] for x, d in zip(g, ds)]),
                    "G_minus_B": t8_learning.interval([x - B[(d, n)] for x, d in zip(g, ds)]),
                    "fallbacks": sum(points[(d, n)]["fallback"] for d in ds)})
    return out


def candidate_curve(values: Mapping[Tuple[str, int, int], Value], cid: str,
                    F: Mapping[Tuple[int, int], float],
                    ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS
                    ) -> List[Dict[str, Any]]:
    """One candidate's own curve: per N, the streams where it is accepted and solved, its mean
    return there and its mean return minus F there."""
    out = []
    for n in ns:
        here = [(d, values[(cid, d, n)]) for d in ds if not isinstance(values[(cid, d, n)], str)]
        out.append({"n": n, "streams": len(here),
                    "rejected": sum(values[(cid, d, n)] == REJECTED for d in ds),
                    "mean_return": statistics.fmean(float(v) for _, v in here) if here else None,
                    "minus_F": (statistics.fmean(float(v) - F[(d, n)] for d, v in here)
                                if here else None)})
    return out


# ── structure metrics against the true model ────────────────────────────────────────────────
Edge = Tuple[str, str, str]


def _predicate(text: str) -> Optional[str]:
    """An atom text of `dbn_view` reduced to its predicate name; `equals` atoms give None."""
    if " = " in text:
        return None
    if text.startswith("not "):
        text = text[len("not "):]
    return text.split("(", 1)[0]


def edges(domain: DomainIR) -> FrozenSet[Edge]:
    """(skill, kind, predicate name): "reads" (preconditions and outcome cases), "changes"
    (effects), "observes:<channel>" (observation cases)."""
    out = set()
    for view in dbn_view(domain):
        for text in view.outcome_parents:
            name = _predicate(text)
            if name is not None:
                out.add((view.skill, "reads", name))
        for name in view.children:
            out.add((view.skill, "changes", name))
        for channel, atoms in view.observation_parents:
            for text in atoms:
                name = _predicate(text)
                if name is not None:
                    out.add((view.skill, f"observes:{channel}", name))
    return frozenset(out)


def edge_scores(domain: DomainIR, true: DomainIR = DOMAIN) -> Dict[str, Any]:
    mine, theirs = edges(domain), edges(true)
    both = mine & theirs
    return {"edges": len(mine), "true_edges": len(theirs),
            "precision": len(both) / len(mine) if mine else None,
            "recall": len(both) / len(theirs) if theirs else None,
            "missing": [list(e) for e in sorted(theirs - mine)],
            "extra": [list(e) for e in sorted(mine - theirs)]}


@functools.lru_cache(maxsize=None)
def true_universe() -> Tuple[Tuple[State, ...], Tuple[str, ...]]:
    """The true model's literal states (every compiled state without its no-op bit; the 40
    compiled states are 20 literal states twice) and its ground action names."""
    g = Grounding(DOMAIN, PROBLEM)
    m = ReferenceModel(g)
    start = [s for s, _ in g.initial_support()]
    seen = set(start)
    queue = deque(start)
    while queue:
        state = queue.popleft()
        if g.is_goal(state):
            continue
        for action in g.actions:
            if m.applicable(state, action):
                for label, _ in m.outcomes(state, action):
                    post = m.apply(state, action, label)
                    if post not in seen:
                        seen.add(post)
                        queue.append(post)
    return tuple(sorted_states(list(seen))), tuple(a.name for a in g.actions)


def _applicability(domain: DomainIR, problem: ProblemIR) -> Callable[[State, str], bool]:
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    by_name = {a.name: a for a in g.actions}

    def applicable(state: State, action: str) -> bool:
        ground = by_name.get(action)
        return ground is not None and m.applicable(state, ground)
    return applicable


def precondition_pairs(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
    """Over the true model's literal states and ground actions: the pairs where the candidate's
    preconditions are stricter (true allows, candidate refuses) and looser (the reverse)."""
    states, actions = true_universe()
    truth = _applicability(DOMAIN, PROBLEM)
    mine = _applicability(domain, problem)
    stricter, looser = [], []
    for s in states:
        for a in actions:
            t, m = truth(s, a), mine(s, a)
            if t and not m:
                stricter.append((s, a))
            elif m and not t:
                looser.append((s, a))
    return {"states": len(states), "actions": len(actions),
            "stricter": len(stricter), "looser": len(looser),
            "stricter_examples": [[state_text(s), a] for s, a in stricter[:EXAMPLES]],
            "looser_examples": [[state_text(s), a] for s, a in looser[:EXAMPLES]]}


def structure(c: Candidate) -> Dict[str, Any]:
    return {"parameters": len(c.domain.parameters),
            "dbn": edge_scores(c.domain),
            "preconditions": precondition_pairs(c.domain, c.problem)}


# ── the document ────────────────────────────────────────────────────────────────────────────
def grid_values(grids: Sequence[Dict[str, Any]], records: Mapping[str, Dict[str, Any]]
                ) -> Dict[Tuple[str, int, int], Value]:
    out: Dict[Tuple[str, int, int], Value] = {}
    for g in grids:
        for row in g["rows"]:
            point = (g["candidate"], g["d"], row["n"])
            if row["unexplained"] > 0:
                out[point] = REJECTED
            else:
                rec = records.get(row["model"]) if row["model"] is not None else None
                out[point] = (rec["evaluation"]["mean_return"]
                              if rec is not None and "evaluation" in rec else UNSOLVED)
    return out


def index_entry(g: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    entry = {"candidate": g["candidate"], "d": g["d"], "n": row["n"],
             "unexplained": row["unexplained"]}
    if row["unexplained"] > 0:
        entry["model"] = REJECTED
    elif row["model"] is None:
        entry["model"] = row["status"]
    else:
        entry["model"] = row["model"]
    return entry


def unchecked_report(cid: str, grids: Sequence[Dict[str, Any]],
                     records: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The candidate at N = 100 on every stream without the data check."""
    returns, faults, disc, halted, unsolved, rejected = [], 0, 0, 0, 0, 0
    for g in grids:
        if g["candidate"] != cid:
            continue
        u = g["unchecked"]
        rejected += u["unexplained"] > 0
        rec = records.get(u["model"]) if u["model"] is not None else None
        if rec is None or "evaluation" not in rec:
            unsolved += 1
            continue
        e = rec["evaluation"]
        returns.append(e["mean_return"])
        faults += e["faults"]
        disc += e["discrepancies"]
        halted += e["outcomes"]["halted"]
    return {"n": GATE_N, "streams": len(returns), "streams_rejected_by_the_check": rejected,
            "unsolved": unsolved,
            "mean_return": statistics.fmean(returns) if returns else None,
            "discrepancies": disc, "halted": halted, "faults": faults}


def gate(cset: CandidateSet, curve: Sequence[Dict[str, Any]], consistent: Sequence[str],
         grids: Sequence[Dict[str, Any]], records: Mapping[str, Dict[str, Any]]
         ) -> Dict[str, Any]:
    """Gate G-G items 2-6 for one set, as measured (thresholds apply to the gated set)."""
    k = len(cset.samples)
    at = next(row for row in curve if row["n"] == GATE_N)
    lower4, lower5 = at["G_minus_F"]["ci"][0], at["G_minus_B"]["ci"][0]
    keys = sorted({row["model"] for g in grids if g["candidate"] in consistent
                   for row in g["rows"] if row["unexplained"] == 0 and row["model"] is not None})
    solved = [records[k_] for k_ in keys if "evaluation" in records[k_]]
    failed = [r["file"] for r in solved if not r["audit"]["passes"]]
    faults = sum(r["evaluation"]["faults"] for r in solved)
    return {
        "gated": cset.gated,
        "item_2": {"what": "usable yield at least 16 of 20", "usable": len(cset.candidates),
                   "k": k, "threshold_fraction": USABLE_FRACTION,
                   "passes": len(cset.candidates) >= USABLE_FRACTION * k},
        "item_3": {"what": "consistent yield at least 10 of 20", "consistent": len(consistent),
                   "k": k, "threshold_fraction": CONSISTENT_FRACTION,
                   "passes": len(consistent) >= CONSISTENT_FRACTION * k},
        "item_4": {"what": "lower CI bound of G - F at N = 100 > -0.05", "n": GATE_N,
                   "threshold": GATE_G_F, "lower_bound": lower4, "passes": lower4 > GATE_G_F},
        "item_5": {"what": "lower CI bound of G - B at N = 100 > +0.05", "n": GATE_N,
                   "threshold": GATE_G_B, "lower_bound": lower5, "passes": lower5 > GATE_G_B},
        "item_6": {"what": "every solved policy of a consistent candidate passes its audit; its "
                           "evaluation episodes have 0 infrastructure faults",
                   "policies": len(solved),
                   "unsolved": len(keys) - len(solved),
                   "audits_failed": failed, "faults": faults,
                   "passes": not failed and faults == 0 and len(solved) == len(keys)},
    }


def settings(solver: Optional[Dict[str, Any]], t8_sha: str) -> Dict[str, Any]:
    base = t8_learning.settings(solver or {})
    return {
        "domain": "cooperative_grid_wedge_po",
        "grid": {"datasets": [DATASETS[0], DATASETS[-1]], "ns": list(NS), "gate_n": GATE_N,
                 "fit_version": f"{DOMAIN_LABEL}-t9-{{candidate}}-d{{dd}}-n{{nnn}}",
                 "evaluation_version": f"{DOMAIN_LABEL}-t9-m-{{key[:16]}}"},
        "exploration": base["exploration"],
        "pool": {"episodes": t8_data.STREAMS * t8_data.EPISODES},
        "data_check": "rejected when fit_parameters(...).unexplained > 0",
        "model_key": "sha256 of the compact JSON of states, actions, observations, T, Z, R, "
                     "b0, terminals, discount (Tables.to_json)",
        "max_states": MAX_STATES,
        "evaluation_seeds": base["evaluation_seeds"],
        "bootstrap": base["bootstrap"],
        "audit": base["audit"],
        "solver": solver,
        "t8_reference": {"file": "docs/thesis/results/t8/learning_curves.json",
                         "sha256": t8_sha},
        "gate": {"usable_fraction": USABLE_FRACTION, "consistent_fraction": CONSISTENT_FRACTION,
                 "g_minus_f": GATE_G_F, "g_minus_b": GATE_G_B, "gated_model": GATED},
    }


def document(sets: Sequence[CandidateSet], grids: Sequence[Dict[str, Any]],
             pools: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]],
             t8: Mapping[str, Any], t8_sha: str) -> Dict[str, Any]:
    """The result document from the measured parts (pure)."""
    by_key = {r["key"]: r for r in records}
    solvers = {json.dumps(r["solver"], sort_keys=True) for r in records if "solver" in r}
    if len(solvers) > 1:
        raise RuntimeError(f"the policies record {len(solvers)} different solver blocks")
    solver = next((r["solver"] for r in records if "solver" in r), None)
    F, B = t8_points(t8)
    values = grid_values(grids, by_key)
    candidates = [c for s in sets for c in s.candidates]
    pool_of = {c.id: p for c, p in zip(candidates, pools)}
    curves, gates, set_records = {}, {}, {}
    for s in sets:
        ids = [c.id for c in s.candidates]
        consistent = [cid for cid in ids if pool_of[cid]["consistent"]]
        points = set_points(values, ids, B)
        curve = set_curve(points, F, B)
        curves[s.name] = {
            "points": [dict({"d": d, "n": n, "F": F[(d, n)], "B": B[(d, n)]}, **p)
                       for (d, n), p in points.items()],
            "curve": curve}
        gates[s.name] = gate(s, curve, consistent, grids, by_key)
        set_records[s.name] = {"k": len(s.samples), "usable": len(ids),
                               "consistent": len(consistent), "gated": s.gated,
                               "samples": list(s.samples), "candidates": ids,
                               "unusable": [x for x in s.samples if x not in ids]}
    reports = []
    for c in candidates:
        mine = [g for g in grids if g["candidate"] == c.id]
        reports.append({
            "candidate": c.id, "set": c.set, "version": str(c.domain.model_version),
            "pool": pool_of[c.id],
            "smallest_rejecting_n": [g["smallest_rejecting_n"] for g in mine],
            "structure": structure(c),
            "curve": candidate_curve(values, c.id, F),
            "unchecked": unchecked_report(c.id, grids, by_key)})
    index = [index_entry(g, row) for g in grids for row in g["rows"]]
    unchecked = [dict({"candidate": g["candidate"], "d": g["d"]}, **{
        "n": g["unchecked"]["n"], "unexplained": g["unchecked"]["unexplained"],
        "model": g["unchecked"]["model"] or g["unchecked"]["status"]}) for g in grids]
    return {"format": FORMAT, "settings": settings(solver, t8_sha), "sets": set_records,
            "models": list(records), "index": index, "unchecked": unchecked,
            "curves": curves, "gate": gates, "candidates": reports}


def dumps(doc: Dict[str, Any]) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=True) + "\n"


# ── the whole run ───────────────────────────────────────────────────────────────────────────
def evaluate(sets: Sequence[CandidateSet], workdir: pathlib.Path, julia: str, workers: int,
             log: Callable[[str], object] = print) -> Dict[str, Any]:
    clock = time.monotonic()

    def stage(what: str) -> None:
        nonlocal clock
        now = time.monotonic()
        log(f"{what}: {now - clock:.1f} s")
        clock = now

    candidates = [c for s in sets for c in s.candidates]
    ids = [c.id for c in candidates]
    if len(set(ids)) != len(ids):
        raise RuntimeError("two candidates share an id")
    all_streams = streams(workers)
    stage("data (20 streams)")
    grids, pools = grid(candidates, all_streams, workers)
    stage(f"grid and pool checks ({len(candidates)} candidates)")
    models = distinct_models(candidates, grids)
    directory = workdir / TABLES_DIR
    names = write_tables(directory, models, {c.id: c for c in candidates}, all_streams)
    stage(f"tables ({len(models)} distinct models, {len(names)} to solve)")
    solve(directory, julia, log)
    stage("solve (solve_many.jl)")
    records = model_records(models, directory, workers, log)
    stage("audit and evaluation")
    t8_file = t8_learning.RESULTS / t8_learning.RESULT_FILE
    doc = document(sets, grids, pools, records, t8_learning.load(t8_file),
                   t8_learning.sha256(t8_file.read_bytes()))
    stage("statistics")
    return doc


# ── the report ──────────────────────────────────────────────────────────────────────────────
def _f(x: Optional[float], fmt: str = "{:.4f}") -> str:
    return "-" if x is None else fmt.format(x)


def _ci(x: Dict[str, Any]) -> str:
    return f"{x['mean']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"


def _range(values: Sequence[Optional[int]]) -> str:
    hits = [v for v in values if v is not None]
    if not hits:
        return "never"
    never = len(values) - len(hits)
    span = f"{min(hits)}" if min(hits) == max(hits) else f"{min(hits)}-{max(hits)}"
    return span + (f" ({never} streams never)" if never else "")


def report(doc: Dict[str, Any]) -> List[str]:
    lines = [f"T9 evaluation, CoopGrid-Wedge-PO: {len(doc['models'])} distinct models, "
             f"{sum('evaluation' in m for m in doc['models'])} solved."]
    by_set: Dict[str, List[Dict[str, Any]]] = {}
    for r in doc["candidates"]:
        by_set.setdefault(r["set"], []).append(r)
    for name, s in doc["sets"].items():
        lines += ["", f"Set {name}: usable {s['usable']} of {s['k']}, consistent "
                      f"{s['consistent']} of {s['k']}", "",
                  "| Candidate | Pool unexplained | Consistent | Smallest rejecting N | Params "
                  "| Precision | Recall | Stricter | Looser | Return N=100 | Unchecked N=100 "
                  "| Disc. | Halted | Faults |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in by_set.get(name, []):
            st = r["structure"]
            at = next(row for row in r["curve"] if row["n"] == GATE_N)
            u = r["unchecked"]
            lines.append(
                f"| {r['candidate']} | {r['pool']['unexplained']} | {r['pool']['consistent']} "
                f"| {_range(r['smallest_rejecting_n'])} | {st['parameters']} "
                f"| {_f(st['dbn']['precision'], '{:.3f}')} | {_f(st['dbn']['recall'], '{:.3f}')} "
                f"| {st['preconditions']['stricter']} | {st['preconditions']['looser']} "
                f"| {_f(at['mean_return'])} ({at['streams']}) | {_f(u['mean_return'])} "
                f"| {u['discrepancies']} | {u['halted']} | {u['faults']} |")
        c = doc["curves"][name]["curve"]
        lines += ["", "| N | G [95% CI] | G - F [95% CI] | G - B [95% CI] | Fallbacks |",
                  "|---|---|---|---|---|"]
        for row in c:
            lines.append(f"| {row['n']} | {_ci(row['G'])} | {_ci(row['G_minus_F'])} "
                         f"| {_ci(row['G_minus_B'])} | {row['fallbacks']} |")
        g = doc["gate"][name]
        lines += ["", f"Gate G-G as measured on {name}" + (" (gated)" if g["gated"] else
                                                           " (not gated)") + ":"]
        for item in ("item_2", "item_3", "item_4", "item_5", "item_6"):
            body = {k: v for k, v in g[item].items() if k != "what"}
            lines.append(f"- {item}: {g[item]['what']}: {json.dumps(body)}")
    return lines


def main(argv: Optional[Sequence[str]] = None, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--stand-ins", metavar="WORKDIR",
                      help="opt-in (Julia): the stand-in grid, end to end")
    what.add_argument("--regenerate", metavar="WORKDIR",
                      help="opt-in (Julia): the grid of a stored run's candidates (--run)")
    parser.add_argument("--run", help="the stored run on the test domain (with --regenerate)")
    parser.add_argument("--out", help="write the result file here instead of WORKDIR")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--julia", default=os.environ.get("MAAOS_JULIA_BIN", "julia"))
    args = parser.parse_args(argv)
    if args.stand_ins is not None:
        workdir = pathlib.Path(args.stand_ins).resolve()
        sets = [stand_in_set()]
    else:
        if args.run is None:
            parser.error("--regenerate needs --run")
        workdir = pathlib.Path(args.regenerate).resolve()
        sets = llm_sets(args.run)
    workdir.mkdir(parents=True, exist_ok=True)
    doc = evaluate(sets, workdir, args.julia, args.workers,
                   log=lambda s: print(s, file=sys.stderr))
    target = pathlib.Path(args.out).resolve() if args.out else workdir
    target.mkdir(parents=True, exist_ok=True)
    (target / RESULT_FILE).write_text(dumps(doc), encoding="utf-8")
    for line in report(doc):
        out(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
