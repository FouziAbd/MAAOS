"""Phase T10 harness, part 2: the evaluation of start and repaired models (not a test module).

ADR `docs/decisions/T10_REPAIR.md`, decisions 7, 9 and 10 and Amendment 2; gate G2 items 2-7
in `docs/thesis/THESIS_IMPLEMENTATION.md`. CoopGrid-Wedge-PO, the T8 stage-A data, T8's
solver, audit and evaluation (`tests/t8_learning.py`: `evaluate_model`, `interval`, `_map`,
`replay_record`) and T9's grid pieces, imported and called unchanged (`tests/t9_curves.py`:
`compiled`, `model_key`, `model_stem`, `streams`, the watchdog `solve`, `_audit`,
`evaluation_record`, `t8_points`; for `--alarm-t9` also `fit_point`, `model_version`,
`llm_sets` and `write_tables`).

Local versions of T9 grid functions, and why they are not T9's:

    fit_at, point_version   T10's fit version label (`coopgrid-wedge-po-t10-...`), so a T10
                            model is never mistaken for a T9 one; the fit itself is T9's call
    stream_grid, grid       no data check: T9's `stream_grid` compiles a point only when it
                            explains every transition (plus one unchecked point at N = 100);
                            T10 compiles every point (decision 9, U is "data check off")
    distinct_models         T9's counts grid and unchecked points separately; T10 has one kind
    model_tables,           T9's `write_tables` re-fits with T9's `fit_point` (T9's label) and
    write_tables            accepts a used directory; T10's re-fits with `fit_at` and refuses a
                            non-empty directory
    _evaluate_task,         T9's `_evaluate` keeps only the mean return; T10 also keeps the
    solved_records          per-seed window means and run prefixes (the alarm) and the replay
                            record
    grid_values             T9's marks a point with unexplained transitions REJECTED; T10 has
                            no data check

Candidate sets (`build_sets`), from a run's replayed summary (`tests.t10_repair.summary`, which
must equal the stored `repair.json` byte for byte) and its start models:

    start:S         the usable start models of the start row S
    S/<arm>         the FINAL models of the samples of S repaired in that arm (the pool verdict)
    control:start   the fixed wrong model (one candidate)
    control/<arm>   the final models of the repaired control samples

A set's members are samples; two samples with the same written document share one candidate
(fitted and solved once) and each counts in the means and the window shares.

The grid, per candidate c, stream d and N (`NS`), with NO data check: fit on the first N
episodes, compile, key by the numeric content (`t9_curves.model_key`); one `solve_many.jl` call
over the distinct models under T9's memory watchdog; audit; evaluate on seeds 0-1999 through the
real loop. A repaired model has 0 unexplained transitions on every prefix (asserted).

    U(d, N)         mean return of the members of start:S (null when none is solved)
    R_arm(d, N)     mean return of the members of S/<arm>; T8's tabular B(d, N) when the set
                    is empty or none of its members is solved (the G-G rule)
    F, B            T8's true-structure fit and tabular model (`t9_curves.t8_points`)

Per N: the stream means and the 95% bootstrap intervals over the streams (T8's method and seed)
of F - U, R_arm - F, R_arm - U and R_arm - B.

The alarm (decision 7): for the model of each (member, stream) point at N = 100, the 2,000
evaluation returns cut into consecutive windows of W seeds (W = 10, 20, 50);
`gap = value_b0 - window mean`; flagged when `gap > TAU[W]`. `TAU[W]` (`tau`, `TAU_RULE`) comes
from `alarm_t9.json` (`--alarm-t9`): T9's consistent gated candidates of `test1` at N = 100 on
the 20 streams, regenerated (re-fit, re-solve, re-evaluated; every policy sha256 and mean return
must equal T9's file).

    python -B -m tests.t10_curves --regenerate WORKDIR --run RUN [--julia BIN] [--workers K]
                                  [--out DIR] [--alarm FILE] [--replies ROOT]
    python -B -m tests.t10_curves --alarm-t9 WORKDIR [--julia BIN] [--workers K] [--out DIR]
    python -B -m tests.t10_curves --report [FILE]

`--out` defaults to WORKDIR. The documents have a fixed key order and no timestamps, paths, host
names or durations; the same inputs give the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pomdp.fit import FitResult, fit_parameters
from pomdp.generation import Stamp, accept, model_slug
from shared.versioning import ModelVersion
from tests import t8_data, t8_learning
from tests import t9_curves as t9c
from tests.t9_curves import Candidate

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t10"
FORMAT = "maaos-t10-repair-curves/1"
RESULT_FILE = "repair_curves.json"
WINDOWS_FORMAT = "maaos-t10-alarm-windows/1"
WINDOWS_FILE = "alarm_windows.json"
ALARM_T9_FORMAT = "maaos-t10-alarm-t9/1"
ALARM_T9_FILE = "alarm_t9.json"
POLICY_DIR = "policies"
TABLES_DIR = "tables"
LABEL = "coopgrid-wedge-po-t10"
NS: Tuple[int, ...] = t9c.NS
DATASETS: Tuple[int, ...] = t9c.DATASETS
GATE_N = t9c.GATE_N
UNSOLVED = t9c.UNSOLVED
GATED = "gemma4:31b-cloud"
CONTROL = "control"
ARMS: Tuple[str, ...] = ("typed", "prose", "public_log")
#: T9's run and gated set behind TAU.
T9_RUN = "test1"
T9_GATED = t9c.GATED

# ── the alarm (ADR T10, decision 7) ─────────────────────────────────────────────────────────
WINDOW_SIZES: Tuple[int, ...] = (10, 20, 50)
#: Gate item 6 reads the windows of 50 episodes (ADR T10, Amendment 2); 10 and 20 are reported.
GATE_WINDOW = 50
PERCENTILE = 95
TAU_RULE = ("TAU[W] = the smallest gap g of the list such that at least 95% of the gaps are at "
            "or below g: the k-th smallest gap with k = ceil(95 n / 100) in integer arithmetic "
            "((95 n + 99) // 100), no interpolation; the list is every W-window gap of every "
            "(candidate, stream) point at N = 100 of T9's consistent candidates of test1's "
            "gated set (a model shared by two points counts twice)")
FLAG_RULE = "a window is flagged when gap = value_b0 - window mean > TAU[W] (strictly)"

# The time to the alarm (ADR T10, Amendment 2; reported, not gated).
RUNS = 10
RUN_LENGTH = 200
RUN_STEP = 10
STEPS: Tuple[int, ...] = tuple(range(RUN_STEP, RUN_LENGTH + 1, RUN_STEP))
RING_PERCENTILE = 90
RING_RULE = ("the 2,000 evaluation seeds of a (model, stream) point at N = 100 in order are cut "
             "into 10 runs of 200; in a run s_t = sqrt(t) (value_b0 - mean return of the run's "
             "first t episodes) for t = 10, 20, ..., 200; C = the nearest-rank 95th percentile "
             "(as TAU_RULE) of the run maxima of s_t over the points TAU is set on; a run rings "
             "at the first t with s_t > C (strictly)")
RING_REPORT = ("share of the runs that ring within 200 episodes; among the runs that ring, the "
               "median ringing time (statistics.median) and its nearest-rank 90th percentile; "
               "null when no run rings")

# ── gate G2 (thresholds fixed 2026-12-18) ───────────────────────────────────────────────────
GATE_USABLE = 16               # item 2: usable start models, of 20
GATE_REJECTED_SHARE = 0.8      # item 2: share of them with unexplained > 0 on the pool
GATE_F_MINUS_U = 0.30          # item 2: lower CI bound of F - U at N = 100 above it
GATE_REPAIRED_TYPED = 10       # item 3: repaired in the typed arm, of 20
GATE_TYPED_MINUS_PUBLIC = 5    # item 4: typed-only minus public-log-only at least
GATE_SIGN_P = Fraction(1, 20)  # item 4: exact one-sided sign test p below it
GATE_R_MINUS_F = -0.05         # item 5: lower CI bound of R_typed - F at N = 100 above it
GATE_R_MINUS_U = 0.30          # item 5: lower CI bound of R_typed - U at N = 100 above it
GATE_DETECTION = 0.80          # item 6: flagged share of the start models' windows at least
GATE_FALSE_ALARMS = 0.10       # item 6: flagged share of the repaired models' windows at most

REPLAY_RULE = ("the repaired model of the typed arm of the gated start row with the lowest "
               "sample number (for stand-in sets: of the first typed set); its stream-0 "
               "policies at every N")

Value = Union[float, str]


# ── candidate sets ──────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Member:
    sample: str
    candidate: str


@dataclass(frozen=True)
class SetSpec:
    name: str
    start: str
    arm: Optional[str]          # None: a start set
    members: Tuple[Member, ...]


@dataclass(frozen=True)
class Sets:
    candidates: Tuple[Candidate, ...]
    sets: Tuple[SetSpec, ...]
    #: per candidate: the document hash, its first sample, and its numeric identity at the
    #: evidence episodes (`true_structure`, `one_shake`)
    info: Tuple[Dict[str, Any], ...]

    def by_name(self) -> Dict[str, SetSpec]:
        return {s.name: s for s in self.sets}


def start_set_name(start: str) -> str:
    return "control:start" if start == CONTROL else f"start:{start}"


def arm_set_name(start: str, arm: str) -> str:
    return f"{start}/{arm}"


def document_sha(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()


def candidate_stamp(cid: str) -> Stamp:
    return Stamp(version=ModelVersion(0, f"{LABEL}-{cid}"),
                 source=f"T10 candidate {cid} (its first sample)")


def _evidence_key(c: Candidate, evidence: Sequence[t8_data.Episode]) -> Optional[str]:
    fit = fit_parameters(c.domain, c.problem, evidence, version=ModelVersion(1, f"{LABEL}-key"))
    _, entry = t9c.compiled(fit, c)
    return entry["model"]




class _Builder:
    """Distinct candidates by written document, in first-seen order."""

    def __init__(self, evidence: Sequence[t8_data.Episode]) -> None:
        self.evidence = evidence
        self.by_sha: Dict[str, Candidate] = {}
        self.info: Dict[str, Dict[str, Any]] = {}
        self.order: List[Candidate] = []
        from tests.t9_curves import stand_in_documents
        docs = stand_in_documents()
        self.references = {}
        for name in ("true", "one_shake"):
            domain, problem = accept(docs[name], candidate_stamp(f"reference-{name}"))
            self.references[name] = _evidence_key(
                Candidate(f"reference-{name}", "reference", domain, problem), evidence)

    def add(self, label: str, set_name: str, document: Mapping[str, Any]) -> str:
        sha = document_sha(document)
        c = self.by_sha.get(sha)
        if c is None:
            domain, problem = accept(document, candidate_stamp(label))
            c = Candidate(label, set_name, domain, problem)
            key = _evidence_key(c, self.evidence)
            self.by_sha[sha] = c
            self.order.append(c)
            self.info[label] = {"candidate": label, "document_sha256": sha,
                                "first_sample": label, "first_set": set_name,
                                "evidence_key": key,
                                "true_structure": key is not None
                                and key == self.references["true"],
                                "one_shake": key is not None
                                and key == self.references["one_shake"]}
        return c.id

    def sets(self, specs: Sequence[SetSpec]) -> Sets:
        return Sets(tuple(self.order), tuple(specs),
                    tuple(self.info[c.id] for c in self.order))


def _evidence() -> Tuple[t8_data.Episode, ...]:
    """The evidence episodes of the wedge setup (T8 stage-A stream 0, the first 100)."""
    return tuple(t8_data.stream(0, 100))


def build_sets(summary: Mapping[str, Any], starts: Mapping[str, Mapping[int, Any]],
               plan: Any, control: Optional[Mapping[str, Any]],
               evidence: Optional[Sequence[t8_data.Episode]] = None) -> Sets:
    """The candidate sets of a run (`tests.t10_repair.RunPlan`) from its summary and its start
    models (`tests.t10_repair.start_models` per start row; None: unusable)."""
    b = _Builder(_evidence() if evidence is None else evidence)
    starts_in_order: List[str] = [r.row for r in plan.start_rows]
    for r in plan.rows:
        if getattr(r, "arm", None) is not None and r.start not in starts_in_order:
            starts_in_order.append(r.start)
    specs: List[SetSpec] = []
    for start in starts_in_order:
        name = start_set_name(start)
        members: List[Member] = []
        if start == CONTROL:
            if control is None:
                raise ValueError("a control row needs the control model")
            members.append(Member(CONTROL, b.add(CONTROL, name, control)))
        else:
            [row] = [r for r in plan.start_rows if r.row == start]
            for n in row.samples:
                model = starts[start].get(n)
                if model is not None:
                    label = f"{model_slug(start)}-s{n:02d}"
                    members.append(Member(label, b.add(label, name, model.document)))
        specs.append(SetSpec(name, start, None, tuple(members)))
        for arm in ARMS:
            rows = [r for r in plan.rows if getattr(r, "arm", None) == arm and r.start == start]
            if not rows:
                continue
            [row] = rows
            name = arm_set_name(start, arm)
            stored = summary["rows"][row.name]
            members = []
            for s in stored["samples"]:
                if s["repaired"]:
                    label = f"{model_slug(start)}-s{s['sample']:02d}-{arm}"
                    members.append(Member(label, b.add(label, name, s["document"])))
            specs.append(SetSpec(name, start, arm, tuple(members)))
    return b.sets(specs)


def stand_in_sets(evidence: Optional[Sequence[t8_data.Episode]] = None) -> Sets:
    """The stand-ins of ADR decision 8: the control model as the start set, the hand-written
    patch A+B (the true structure) as the typed set, patch A alone (`one_shake`) as the prose
    set (it would not count as repaired: it keeps a flagged pair; here it is a curve only)."""
    from tests.t10_repair import control_document
    from tests.t9_curves import stand_in_documents
    docs = stand_in_documents()
    b = _Builder(_evidence() if evidence is None else evidence)
    start = "stand-in"
    specs = [
        SetSpec(start_set_name(start), start, None,
                (Member("control", b.add("control", start_set_name(start),
                                         control_document())),)),
        SetSpec(arm_set_name(start, "typed"), start, "typed",
                (Member("patch-a-b", b.add("patch-a-b", arm_set_name(start, "typed"),
                                           docs["true"])),)),
        SetSpec(arm_set_name(start, "prose"), start, "prose",
                (Member("patch-a", b.add("patch-a", arm_set_name(start, "prose"),
                                         docs["one_shake"])),)),
    ]
    return b.sets(specs)


# ── the grid (every point; no data check) ───────────────────────────────────────────────────
def point_version(cid: str, d: int, n: int) -> ModelVersion:
    return ModelVersion(1, f"{LABEL}-{cid}-d{d:02d}-n{n:03d}")


def evaluation_version(key: str) -> ModelVersion:
    """The version a T10 model is evaluated under (passed to the loop as it is; its string,
    `EVALUATION_VERSION`, is what the documents record)."""
    return ModelVersion(1, f"{LABEL}-{t9c.model_stem(key)}")


#: The string of `evaluation_version(key)`, described for the documents.
EVALUATION_VERSION = f"{LABEL}-m-<first 16 hex of the model key>.r1"
#: The same for T9's `t9_curves.model_version(key)`. Kept in the committed alarm_t9.json's
#: wording (`{key[:16]}`), so that a regenerated file stays byte-identical to it.
T9_EVALUATION_VERSION = f"{t9c.DOMAIN_LABEL}-t9-m-{{key[:16]}}.r1"


def fit_at(c: Candidate, d: int, n: int, stream: Sequence[t8_data.Episode]) -> FitResult:
    return fit_parameters(c.domain, c.problem, stream[:n], version=point_version(c.id, d, n))


def stream_grid(c: Candidate, d: int, stream: Sequence[t8_data.Episode],
                ns: Sequence[int] = NS) -> Dict[str, Any]:
    """Every N of one (candidate, stream): the unexplained count (reported, not a check) and the
    compiled model entry."""
    rows = []
    for n in ns:
        fit = fit_at(c, d, n, stream)
        _, entry = t9c.compiled(fit, c)
        rows.append(dict({"n": n, "unexplained": fit.unexplained}, **entry))
    return {"candidate": c.id, "d": d, "rows": rows}


_CANDIDATES: Tuple[Candidate, ...] = ()
_STREAMS: Tuple[Tuple[t8_data.Episode, ...], ...] = ()
_NS: Tuple[int, ...] = NS


def _grid_task(task: Tuple[int, int]) -> Dict[str, Any]:
    ci, d = task
    return stream_grid(_CANDIDATES[ci], d, _STREAMS[d], _NS)


def grid(candidates: Sequence[Candidate], all_streams: Sequence[Sequence[t8_data.Episode]],
         ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS, workers: int = 1
         ) -> List[Dict[str, Any]]:
    """The stream grids in candidate then stream order."""
    global _CANDIDATES, _STREAMS, _NS
    _CANDIDATES = tuple(candidates)
    _STREAMS = tuple(tuple(s) for s in all_streams)
    _NS = tuple(ns)
    return t8_learning._map(_grid_task, [(ci, d) for ci in range(len(candidates)) for d in ds],
                            workers)


def repaired_candidates(sets: Sets) -> List[str]:
    return sorted({m.candidate for s in sets.sets if s.arm is not None for m in s.members})


def check_repaired_explain_everything(sets: Sets, grids: Sequence[Dict[str, Any]]) -> None:
    """A repaired model has 0 unexplained transitions on the pool, so on every prefix."""
    repaired = set(repaired_candidates(sets))
    for g in grids:
        if g["candidate"] in repaired:
            bad = [r["n"] for r in g["rows"] if r["unexplained"] > 0]
            if bad:
                raise AssertionError(f"repaired candidate {g['candidate']} leaves transitions "
                                     f"unexplained on stream {g['d']} at N = {bad}")


def distinct_models(grids: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Every model key of the grid in first-seen order, with its first point and its number of
    points."""
    out: Dict[str, Dict[str, Any]] = {}
    for g in grids:
        for row in g["rows"]:
            if row["model"] is None:
                continue
            rec = out.setdefault(row["model"], {
                "key": row["model"], "states": row["states"], "status": row["status"],
                "first": {"candidate": g["candidate"], "d": g["d"], "n": row["n"]},
                "points": 0})
            rec["points"] += 1
    stems = [t9c.model_stem(k) for k in out]
    if len(set(stems)) != len(stems):
        raise RuntimeError("two model keys share a 16-digit file stem")
    return out


def model_tables(record: Mapping[str, Any], by_id: Mapping[str, Candidate],
                 all_streams: Sequence[Sequence[t8_data.Episode]]) -> Any:
    first = record["first"]
    c = by_id[first["candidate"]]
    tables, entry = t9c.compiled(fit_at(c, first["d"], first["n"], all_streams[first["d"]]), c)
    if tables is None or entry["model"] != record["key"]:
        raise RuntimeError(f"model {record['key'][:16]} did not compile to the same key again")
    return tables


def write_tables(directory: pathlib.Path, models: Mapping[str, Mapping[str, Any]],
                 by_id: Mapping[str, Candidate],
                 all_streams: Sequence[Sequence[t8_data.Episode]]) -> List[str]:
    """The tables files of the models to solve in a fresh directory."""
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"{directory} is not empty: use a fresh work directory")
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for key, record in models.items():
        if record["status"] != "ok":
            continue
        name = t9c.model_stem(key)
        (directory / (name + t8_learning.TABLES_SUFFIX)).write_text(
            model_tables(record, by_id, all_streams).dumps(), encoding="utf-8")
        names.append(name)
    return names


# ── evaluation with the per-seed returns ────────────────────────────────────────────────────
def window_means(returns: Sequence[float], w: int) -> List[float]:
    """The means of consecutive blocks of `w` returns (the seeds in order)."""
    if not returns or len(returns) % w:
        raise ValueError(f"{len(returns)} returns do not cut into windows of {w}")
    return [statistics.fmean(returns[i:i + w]) for i in range(0, len(returns), w)]


def _evaluate_task(task: Tuple[str, str, ModelVersion, bool, bool]) -> Dict[str, Any]:
    """One solved model on the evaluation seeds under `version` (used as given): T9's record;
    with `windows` the window means and the run prefix means of its returns; with `replay` the
    record of the first `REPLAY_SEEDS`."""
    key, directory, version, windows, replay = task
    base = pathlib.Path(directory)
    name = t9c.model_stem(key)
    rows = t8_learning.evaluate_model(
        t8_learning.read_tables(base / (name + t8_learning.TABLES_SUFFIX)),
        t8_learning.read_policy(base / (name + t8_learning.POLICY_SUFFIX)),
        version, t8_learning.EVALUATION_SEEDS)
    out: Dict[str, Any] = {"evaluation": t9c.evaluation_record(rows)}
    if windows:
        returns = [r[0] for r in rows]
        out["windows"] = {str(w): window_means(returns, w) for w in WINDOW_SIZES}
        out["runs"] = run_prefix_means(returns)
    if replay:
        out["replay"] = t8_learning.replay_record(rows[:len(t8_learning.REPLAY_SEEDS)])
    return out


def solved_records(keys: Sequence[str], directory: pathlib.Path,
                   label: Callable[[str], ModelVersion], window_keys: Sequence[str],
                   replay_keys: Sequence[str], workers: int, log: Callable[[str], object]
                   ) -> Dict[str, Dict[str, Any]]:
    """Audit (`t9_curves._audit`) and evaluate every solved model."""
    clock = time.monotonic()
    audits = t8_learning._map(t9c._audit, [(t9c.model_stem(k), str(directory)) for k in keys],
                              workers)
    log(f"audit: {time.monotonic() - clock:.1f} s ({len(keys)} policies)")
    clock = time.monotonic()
    wk, rk = set(window_keys), set(replay_keys)
    evaluations = t8_learning._map(
        _evaluate_task, [(k, str(directory), label(k), k in wk, k in rk) for k in keys],
        workers)
    log(f"evaluation: {time.monotonic() - clock:.1f} s ({len(keys)} models x "
        f"{len(t8_learning.EVALUATION_SEEDS)} seeds)")
    out = {k: dict(a, **e) for k, a, e in zip(keys, audits, evaluations)}
    for k, rec in out.items():
        if "windows" in rec:
            check_window_means(k, rec["windows"], rec["evaluation"]["mean_return"])
            check_run_means(k, rec["runs"], rec["evaluation"]["mean_return"])
    return out


#: The mean of a model's window means equals its mean return within this.
WINDOW_MEAN_TOLERANCE = 1e-9


def check_window_means(key: str, windows: Mapping[str, Sequence[float]],
                       mean_return: float) -> None:
    """For every W (the gated one among them) the mean of the window means equals the model's
    recorded mean return within `WINDOW_MEAN_TOLERANCE`."""
    for w in WINDOW_SIZES:
        got = statistics.fmean(windows[str(w)])
        if abs(got - mean_return) > WINDOW_MEAN_TOLERANCE:
            raise RuntimeError(f"model {key[:16]}: the mean of its W = {w} window means {got!r} "
                               f"is not its mean return {mean_return!r}")


def check_run_means(key: str, runs: Sequence[Sequence[float]], mean_return: float) -> None:
    """The runs' full-length means (t = 200) average to the model's mean return."""
    got = statistics.fmean(r[-1] for r in runs)
    if len(runs) != RUNS or abs(got - mean_return) > WINDOW_MEAN_TOLERANCE:
        raise RuntimeError(f"model {key[:16]}: its {len(runs)} runs average {got!r}, not its "
                           f"mean return {mean_return!r}")


# ── the alarm statistics (pure) ─────────────────────────────────────────────────────────────
def gaps(value_b0: float, means: Sequence[float]) -> List[float]:
    return [value_b0 - m for m in means]


def tau(values: Sequence[float], percentile: int = PERCENTILE) -> float:
    """`TAU_RULE`: the k-th smallest value, k = ceil(percentile n / 100) (integers only)."""
    n = len(values)
    if n == 0:
        raise ValueError("no gap to take a percentile of")
    k = (percentile * n + 99) // 100
    return sorted(values)[k - 1]


def point_gaps(keys: Sequence[Optional[str]], windows: Mapping[str, Mapping[str, Any]], w: int
               ) -> Tuple[List[float], int]:
    """The W-window gaps of every point (a model key per point; None or a model without
    windows: not solved), and the number of points left out."""
    out: List[float] = []
    missing = 0
    for key in keys:
        entry = windows.get(key) if key is not None else None
        if entry is None:
            missing += 1
            continue
        out += gaps(entry["value_b0"], entry["windows"][str(w)])
    return out, missing


def run_prefix_means(returns: Sequence[float]) -> List[List[float]]:
    """Per run (`RUNS` consecutive blocks of `RUN_LENGTH` returns, the seeds in order) the mean
    return of its first t episodes for t in `STEPS`."""
    if len(returns) != RUNS * RUN_LENGTH:
        raise ValueError(f"{len(returns)} returns do not cut into {RUNS} runs of {RUN_LENGTH}")
    out = []
    for r in range(RUNS):
        block = returns[r * RUN_LENGTH:(r + 1) * RUN_LENGTH]
        out.append([statistics.fmean(block[:t]) for t in STEPS])
    return out


def run_scores(value_b0: float, prefix: Sequence[float]) -> List[float]:
    """s_t = sqrt(t) (value_b0 - prefix mean at t), for t in `STEPS`."""
    if len(prefix) != len(STEPS):
        raise ValueError(f"a run has {len(prefix)} prefix means, not {len(STEPS)}")
    return [math.sqrt(t) * (value_b0 - m) for t, m in zip(STEPS, prefix)]


def first_ring(value_b0: float, prefix: Sequence[float], c: float) -> Optional[int]:
    """The first t with s_t > C (strictly); None when the run does not ring."""
    return next((t for t, x in zip(STEPS, run_scores(value_b0, prefix)) if x > c), None)


def point_runs(keys: Sequence[Optional[str]], windows: Mapping[str, Mapping[str, Any]]
               ) -> Tuple[List[Tuple[float, Sequence[float]]], int]:
    """(value_b0, prefix means) of every run of every point, and the points left out."""
    out: List[Tuple[float, Sequence[float]]] = []
    missing = 0
    for key in keys:
        entry = windows.get(key) if key is not None else None
        if entry is None:
            missing += 1
            continue
        out += [(entry["value_b0"], prefix) for prefix in entry["runs"]]
    return out, missing


def ring_threshold(keys: Sequence[str], windows: Mapping[str, Mapping[str, Any]]
                   ) -> Tuple[float, int]:
    """(C, the number of runs): the nearest-rank 95th percentile of the run maxima of s_t."""
    runs, missing = point_runs(keys, windows)
    if missing:
        raise RuntimeError(f"{missing} points have no run prefixes")
    return tau([max(run_scores(v, prefix)) for v, prefix in runs]), len(runs)


def ringing(keys: Sequence[Optional[str]], windows: Mapping[str, Mapping[str, Any]],
            c: Optional[float]) -> Dict[str, Any]:
    """The time to the alarm of the points (`RING_RULE`, `RING_REPORT`)."""
    runs, missing = point_runs(keys, windows)
    times = ([t for t in (first_ring(v, p, c) for v, p in runs) if t is not None]
             if c is not None else [])
    return {"points": len(keys) - missing, "unsolved_points": missing, "runs": len(runs),
            "ring": len(times) if c is not None else None,
            "share": len(times) / len(runs) if runs and c is not None else None,
            "median": statistics.median(times) if times else None,
            "p90": tau(times, RING_PERCENTILE) if times else None}


def flagged_share(keys: Sequence[Optional[str]], windows: Mapping[str, Mapping[str, Any]],
                  w: int, threshold: Optional[float]) -> Dict[str, Any]:
    """The flagged share of the W-windows of the points (`FLAG_RULE`)."""
    values, missing = point_gaps(keys, windows, w)
    flagged = sum(g > threshold for g in values) if threshold is not None else None
    return {"w": w, "points": len(keys) - missing, "unsolved_points": missing,
            "windows": len(values), "flagged": flagged,
            "share": (flagged / len(values) if values and flagged is not None else None)}


# ── the alarm threshold from T9 (`--alarm-t9`) ─────────────────────────────────────────────
def t9_alarm_points(t9doc: Mapping[str, Any]) -> List[Tuple[str, int, str]]:
    """(candidate, stream, model key) of T9's consistent candidates of the gated set at N = 100,
    in candidate then stream order."""
    consistent = [c["candidate"] for c in t9doc["candidates"]
                  if c["set"] == T9_GATED and c["pool"]["consistent"]]
    mine = set(consistent)
    out = [(e["candidate"], e["d"], e["model"]) for e in t9doc["index"]
           if e["candidate"] in mine and e["n"] == GATE_N]
    out.sort(key=lambda p: (consistent.index(p[0]), p[1]))
    if any(len(k) != 64 for _, _, k in out):
        raise RuntimeError("a consistent T9 candidate has no model at N = 100")
    return out


def t9_file() -> pathlib.Path:
    return t9c.RESULTS / t9c.RESULT_FILE


def provenance_file(path: pathlib.Path) -> str:
    """The path a document was read from: repository-relative (POSIX) when it is inside the
    repository, otherwise its file name only (never an absolute path)."""
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.name


def alarm_fits(points: Sequence[Tuple[str, int, str]], workers: int,
               log: Callable[[str], object]) -> Tuple[Dict[str, Candidate],
                                                      Tuple[Tuple[t8_data.Episode, ...], ...]]:
    """T9's candidates and streams; every point's fit at N = 100 gives T9's model key again."""
    clock = time.monotonic()
    by_id = {c.id: c for s in t9c.llm_sets(T9_RUN) for c in s.candidates}
    all_streams = t9c.streams(workers)
    for cid, d, key in points:
        c = by_id[cid]
        _, entry = t9c.compiled(t9c.fit_point(c, d, GATE_N, all_streams[d]), c)
        if entry["model"] != key:
            raise RuntimeError(f"{cid} d{d:02d}: the fit gives {entry['model']}, T9 has {key}")
    log(f"fits: {time.monotonic() - clock:.1f} s ({len(points)} points)")
    return by_id, all_streams


def alarm_tables(directory: pathlib.Path, points: Sequence[Tuple[str, int, str]],
                 records: Mapping[str, Mapping[str, Any]], workers: int,
                 log: Callable[[str], object]) -> Dict[str, str]:
    """Re-fit, write the tables of T9's models; their sha256 by key."""
    keys = list(dict.fromkeys(k for _, _, k in points))
    by_id, all_streams = alarm_fits(points, workers, log)
    t9c.write_tables(directory, {k: dict(records[k]) for k in keys}, by_id, all_streams)
    return {k: t8_learning.sha256(
        (directory / (t9c.model_stem(k) + t8_learning.TABLES_SUFFIX)).read_bytes()) for k in keys}


def regenerated_mismatches(keys: Sequence[str], records: Mapping[str, Mapping[str, Any]],
                           tables: Mapping[str, str], solved: Mapping[str, Mapping[str, Any]]
                           ) -> List[str]:
    """Every difference between the regenerated T9 models and T9's file: tables, policy,
    value_b0, alpha vectors, mean return, and the mean of the window means."""
    out = []
    for k in keys:
        theirs = records[k]
        if tables.get(k) != theirs["tables_sha256"]:
            out.append(f"{k[:16]} tables_sha256: {tables.get(k)} != {theirs['tables_sha256']}")
        mine = solved.get(k)
        if mine is None or "evaluation" not in mine:
            out.append(f"{k[:16]}: not solved again")
            continue
        for field in ("policy_sha256", "value_b0", "alpha_vectors"):
            if mine[field] != theirs[field]:
                out.append(f"{k[:16]} {field}: {mine[field]} != {theirs[field]}")
        mean = theirs["evaluation"]["mean_return"]
        if mine["evaluation"]["mean_return"] != mean:
            out.append(f"{k[:16]} mean_return: {mine['evaluation']['mean_return']} != {mean}")
        for recorded in dict.fromkeys((mean, mine["evaluation"]["mean_return"])):
            try:        # against T9's mean return and against the regenerated one
                check_window_means(k, mine["windows"], recorded)
                check_run_means(k, mine["runs"], recorded)
            except (KeyError, RuntimeError) as e:
                out.append(f"{k[:16]} windows: {e}")
    return out


def alarm_t9(workdir: pathlib.Path, julia: str, workers: int,
             log: Callable[[str], object] = print,
             t9_path: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """Regenerate the per-seed returns of T9's consistent gated candidates at N = 100, the
    thresholds `TAU[W]` and the ringing threshold `C`. Every tables file, policy, value_b0,
    alpha-vector count and mean return must equal T9's file."""
    path = t9_file() if t9_path is None else t9_path
    raw = path.read_bytes()
    t9doc = json.loads(raw)
    points = t9_alarm_points(t9doc)
    keys = list(dict.fromkeys(k for _, _, k in points))
    records = {m["key"]: m for m in t9doc["models"]}
    if any(records[k]["status"] != "ok" or "evaluation" not in records[k] for k in keys):
        raise RuntimeError("a T9 model at N = 100 of a consistent candidate was not solved")
    directory = workdir / TABLES_DIR
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"{directory} is not empty: use a fresh work directory")
    tables = alarm_tables(directory, points, records, workers, log)
    bad = [k for k in keys if tables.get(k) != records[k]["tables_sha256"]]
    if bad:       # before the solve: nothing is solved from other tables
        raise RuntimeError(f"{len(bad)} tables files differ from T9's: {bad[:3]}")
    clock = time.monotonic()
    t9c.solve(directory, julia, log)
    log(f"solve: {time.monotonic() - clock:.1f} s")
    solved = solved_records(keys, directory, t9c.model_version, keys, [], workers, log)
    mismatches = regenerated_mismatches(keys, records, tables, solved)
    if mismatches:
        raise RuntimeError("the regenerated T9 models differ from T9's file:\n"
                           + "\n".join(mismatches))
    return alarm_document(provenance_file(path), t8_learning.sha256(raw), points, solved)


def alarm_document(source_file: str, source_sha: str, points: Sequence[Tuple[str, int, str]],
                   solved: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """alarm_t9.json from the points and their solved records (windows and runs)."""
    keys = list(dict.fromkeys(k for _, _, k in points))
    windows = {k: {"value_b0": solved[k]["value_b0"], "windows": solved[k]["windows"],
                   "runs": solved[k]["runs"]} for k in keys}
    point_keys = [k for _, _, k in points]
    taus, counts = {}, {}
    for w in WINDOW_SIZES:
        values, missing = point_gaps(point_keys, windows, w)
        if missing:
            raise RuntimeError(f"{missing} points have no windows")
        taus[str(w)] = tau(values)
        counts[str(w)] = len(values)
    c, runs = ring_threshold(point_keys, windows)
    return {
        "format": ALARM_T9_FORMAT,
        "source": {"file": source_file, "sha256": source_sha, "run": T9_RUN, "set": T9_GATED,
                   "candidates": list(dict.fromkeys(c for c, _, _ in points)), "n": GATE_N,
                   "evaluation_version": T9_EVALUATION_VERSION
                   + " (tests.t9_curves.model_version, as T9 evaluated them)"},
        "rule": TAU_RULE, "flag": FLAG_RULE, "percentile": PERCENTILE,
        "evaluation_seeds": [t8_learning.EVALUATION_SEEDS.start,
                             t8_learning.EVALUATION_SEEDS.stop - 1],
        "window_sizes": list(WINDOW_SIZES),
        "checks": {"models": len(keys), "tables_sha256": "equal", "policy_sha256": "equal",
                   "value_b0": "equal", "alpha_vectors": "equal", "mean_return": "equal",
                   "window_means": f"their mean equals the mean return within "
                                   f"{WINDOW_MEAN_TOLERANCE}"},
        "solver": next(iter(solved.values())).get("solver") if solved else None,
        "counts": {"points": len(points), "models": len(keys), "windows": counts, "runs": runs},
        "tau": taus,
        "ring": {"rule": RING_RULE, "runs": RUNS, "run_length": RUN_LENGTH, "steps": list(STEPS),
                 "percentile": PERCENTILE, "C": c},
        "points": [{"candidate": cid, "d": d, "model": k} for cid, d, k in points],
        "models": [dict({"key": k, "policy_sha256": solved[k]["policy_sha256"],
                         "mean_return": solved[k]["evaluation"]["mean_return"]}, **windows[k])
                   for k in sorted(keys)],
    }


def alarm_t9_problems(doc: Mapping[str, Any], t9_path: pathlib.Path) -> List[str]:
    """How an alarm_t9.json does not belong to T9's result file at `t9_path`: its source (sha256,
    run, set, N), the evaluation seeds, its points (`t9_alarm_points` of that file), its models
    (the points' distinct keys, each with T9's policy sha256, value_b0 and mean return), and the
    shape of the stored windows (2000 / W each) and runs (RUNS x len(STEPS))."""
    raw = t9_path.read_bytes()
    t9doc = json.loads(raw)
    out = []
    source = doc["source"]
    for field, want in (("sha256", t8_learning.sha256(raw)), ("run", T9_RUN),
                        ("set", T9_GATED), ("n", GATE_N)):
        if source.get(field) != want:
            out.append(f"source.{field}: {source.get(field)!r}, T9's {want!r}")
    seeds = [t8_learning.EVALUATION_SEEDS.start, t8_learning.EVALUATION_SEEDS.stop - 1]
    if doc.get("evaluation_seeds") != seeds:
        out.append(f"evaluation_seeds: {doc.get('evaluation_seeds')!r}")
    points = [{"candidate": c, "d": d, "model": k} for c, d, k in t9_alarm_points(t9doc)]
    if doc["points"] != points:
        out.append(f"points: {len(doc['points'])} stored, T9's file gives {len(points)} "
                   f"(or another order or other models)")
    theirs = {m["key"]: m for m in t9doc["models"]}
    keys: List[str] = list(dict.fromkeys(str(p["model"]) for p in points))
    if sorted(m["key"] for m in doc["models"]) != sorted(keys):
        out.append("models: not the distinct models of T9's points")
    n_seeds = len(t8_learning.EVALUATION_SEEDS)
    for m in doc["models"]:
        t = theirs.get(m["key"])
        if t is None or "evaluation" not in t:
            out.append(f"model {m['key'][:16]}: not a solved T9 model")
            continue
        for field, want in (("policy_sha256", t["policy_sha256"]),
                            ("value_b0", t["value_b0"]),
                            ("mean_return", t["evaluation"]["mean_return"])):
            if m.get(field) != want:
                out.append(f"model {m['key'][:16]} {field}: {m.get(field)!r}, T9's {want!r}")
        if sorted(m["windows"]) != sorted(str(w) for w in WINDOW_SIZES) or any(
                len(m["windows"][str(w)]) != n_seeds // w for w in WINDOW_SIZES):
            out.append(f"model {m['key'][:16]}: windows are not {n_seeds} seeds per W")
        if len(m["runs"]) != RUNS or any(len(r) != len(STEPS) for r in m["runs"]):
            out.append(f"model {m['key'][:16]}: runs are not {RUNS} x {len(STEPS)}")
    return out


def load_alarm(path: pathlib.Path, t9_path: Optional[pathlib.Path] = None
               ) -> Tuple[Dict[int, float], float, str]:
    """(TAU by W, C, the file's sha256) of an alarm_t9.json, after checking it: the format, the
    rules and constants against this module's; that it belongs to T9's current result file
    (`alarm_t9_problems`); every model's window and run means against its mean return; and
    TAU, C and the counts recomputed from the stored points and models. Raises ValueError."""
    raw = path.read_bytes()
    doc = json.loads(raw)
    if doc.get("format") != ALARM_T9_FORMAT:
        raise ValueError(f"{path} is not an alarm_t9 file")
    problems = []
    try:
        problems += alarm_t9_problems(doc, t9_file() if t9_path is None else t9_path)
    except (KeyError, TypeError, RuntimeError, ValueError) as e:
        problems.append(f"unreadable against T9's file: {e!r}")
    expected = {"rule": TAU_RULE, "flag": FLAG_RULE, "percentile": PERCENTILE,
                "window_sizes": list(WINDOW_SIZES)}
    problems += [f"{k}: {doc.get(k)!r}" for k, v in expected.items() if doc.get(k) != v]
    ring = doc.get("ring") or {}
    expected_ring = {"rule": RING_RULE, "runs": RUNS, "run_length": RUN_LENGTH,
                     "steps": list(STEPS), "percentile": PERCENTILE}
    problems += [f"ring.{k}: {ring.get(k)!r}" for k, v in expected_ring.items()
                 if ring.get(k) != v]
    if not problems:
        try:
            windows = {m["key"]: m for m in doc["models"]}
            for k, m in windows.items():
                check_window_means(k, m["windows"], m["mean_return"])
                check_run_means(k, m["runs"], m["mean_return"])
            keys = [p["model"] for p in doc["points"]]
            if sorted(doc["tau"]) != sorted(str(w) for w in WINDOW_SIZES):
                problems.append(f"tau: windows {sorted(doc['tau'])}")
            for w in WINDOW_SIZES:
                values, missing = point_gaps(keys, windows, w)
                if missing or not values:
                    problems.append(f"tau.{w}: {missing} points without windows")
                    continue
                if tau(values) != doc["tau"].get(str(w)):
                    problems.append(f"tau.{w}: stored {doc['tau'].get(str(w))!r}, recomputed "
                                    f"{tau(values)!r}")
                if doc["counts"]["windows"].get(str(w)) != len(values):
                    problems.append(f"counts.windows.{w}")
            c, runs = ring_threshold(keys, windows)
            if c != ring.get("C"):
                problems.append(f"ring.C: stored {ring.get('C')!r}, recomputed {c!r}")
            if (doc["counts"]["points"], doc["counts"]["models"], doc["counts"]["runs"]) != (
                    len(keys), len(windows), runs):
                problems.append("counts")
        except (KeyError, TypeError, RuntimeError, ValueError) as e:
            problems.append(f"unreadable: {e!r}")
    if problems:
        raise ValueError(f"{path}: not the alarm file this code computes: " + "; ".join(problems))
    return {int(w): v for w, v in doc["tau"].items()}, ring["C"], t8_learning.sha256(raw)


def load_tau(path: pathlib.Path, t9_path: Optional[pathlib.Path] = None
             ) -> Tuple[Dict[int, float], str]:
    """(TAU by W, the file's sha256), after `load_alarm`'s checks."""
    taus, _, sha = load_alarm(path, t9_path)
    return taus, sha


def check_alarm_source(path: pathlib.Path, t9_path: Optional[pathlib.Path] = None) -> None:
    """Refuse an alarm_t9.json whose recorded T9 source sha256 is not the current T9 result
    file's (its TAU would come from other models)."""
    recorded = json.loads(path.read_bytes())["source"]["sha256"]
    current = t8_learning.sha256((t9_file() if t9_path is None else t9_path).read_bytes())
    if recorded != current:
        raise SystemExit(f"{path}: TAU was computed from a T9 result file with sha256 "
                         f"{recorded[:12]}, the current one has {current[:12]}; run --alarm-t9 "
                         f"again")


def dumps(doc: Any) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=True) + "\n"


# ── curves (pure) ───────────────────────────────────────────────────────────────────────────
Point = Tuple[str, int, int]


def grid_values(grids: Sequence[Dict[str, Any]], records: Mapping[str, Mapping[str, Any]]
                ) -> Tuple[Dict[Point, Value], Dict[Point, Optional[str]]]:
    """(each point's mean return or UNSOLVED, each point's solved model key or None)."""
    values: Dict[Point, Value] = {}
    keys: Dict[Point, Optional[str]] = {}
    for g in grids:
        for row in g["rows"]:
            point = (g["candidate"], g["d"], row["n"])
            rec = records.get(row["model"]) if row["model"] is not None else None
            if rec is not None and "evaluation" in rec:
                values[point] = rec["evaluation"]["mean_return"]
                keys[point] = row["model"]
            else:
                values[point] = UNSOLVED
                keys[point] = None
    return values, keys


def u_point(vals: Sequence[Value]) -> Dict[str, Any]:
    """U at one (d, N): the mean over the solved members; None when none is solved."""
    solved = [float(v) for v in vals if not isinstance(v, str)]
    return {"U": statistics.fmean(solved) if solved else None, "solved": len(solved),
            "unsolved": len(vals) - len(solved)}


def r_point(vals: Sequence[Value], b: float) -> Dict[str, Any]:
    """R at one (d, N): the mean over the solved members; the tabular return `b` when the set
    is empty or none of its members is solved."""
    solved = [float(v) for v in vals if not isinstance(v, str)]
    return {"R": statistics.fmean(solved) if solved else b, "solved": len(solved),
            "unsolved": len(vals) - len(solved), "fallback": not solved}


def _interval(values: Sequence[Optional[float]]) -> Optional[Dict[str, Any]]:
    if not values or any(v is None for v in values):
        return None
    return t8_learning.interval([float(v) for v in values if v is not None])


def start_curves(start: SetSpec, arms: Sequence[SetSpec], values: Mapping[Point, Value],
                 F: Mapping[Tuple[int, int], float], B: Mapping[Tuple[int, int], float],
                 ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS) -> Dict[str, Any]:
    """The points and the curve of one start: U, each arm's R, and per N the stream means with
    the bootstrap intervals of F - U, R - F, R - U and R - B."""
    points = []
    for d in ds:
        for n in ns:
            p: Dict[str, Any] = {"d": d, "n": n, "F": F[(d, n)], "B": B[(d, n)]}
            p.update(u_point([values[(m.candidate, d, n)] for m in start.members]))
            p["arms"] = {s.arm: r_point([values[(m.candidate, d, n)] for m in s.members],
                                        B[(d, n)]) for s in arms}
            points.append(p)
    at = {(p["d"], p["n"]): p for p in points}
    curve = []
    for n in ns:
        u = [at[(d, n)]["U"] for d in ds]
        f = [F[(d, n)] for d in ds]
        row: Dict[str, Any] = {
            "n": n, "U": _interval(u),
            "F_minus_U": _interval([None if x is None else y - x for x, y in zip(u, f)]),
            "streams_without_U": sum(x is None for x in u),
            "U_unsolved_points": sum(at[(d, n)]["unsolved"] for d in ds), "arms": {}}
        for s in arms:
            assert s.arm is not None
            r = [at[(d, n)]["arms"][s.arm]["R"] for d in ds]
            row["arms"][s.arm] = {
                "R": _interval(r),
                "R_minus_F": _interval([x - y for x, y in zip(r, f)]),
                "R_minus_U": _interval([None if y is None else x - y for x, y in zip(r, u)]),
                "R_minus_B": _interval([x - B[(d, n)] for x, d in zip(r, ds)]),
                "fallbacks": sum(at[(d, n)]["arms"][s.arm]["fallback"] for d in ds),
                "unsolved_points": sum(at[(d, n)]["arms"][s.arm]["unsolved"] for d in ds)}
        curve.append(row)
    return {"points": points, "curve": curve}


def _lower(x: Optional[Dict[str, Any]]) -> Optional[float]:
    return None if x is None else x["ci"][0]


def _at_n(curve: Sequence[Dict[str, Any]], n: int = GATE_N) -> Optional[Dict[str, Any]]:
    return next((row for row in curve if row["n"] == n), None)


def set_point_keys(spec: SetSpec, keys: Mapping[Point, Optional[str]],
                   ds: Sequence[int], n: int = GATE_N) -> List[Optional[str]]:
    """The model key of every (member, stream) point of a set at N (None: not solved)."""
    return [keys[(m.candidate, d, n)] for m in spec.members for d in ds]


# ── gate G2 (pure) ──────────────────────────────────────────────────────────────────────────
# An item that reads a mean or a share passes only when every model in it was solved (ADR T10,
# decision 9) and every summary row it reads is complete; it then says why not in `reasons`.
def _above(x: Optional[float], threshold: float) -> bool:
    return x is not None and x > threshold


def _reasons(unsolved: int, incomplete: Sequence[str]) -> List[str]:
    out = []
    if unsolved:
        out.append(f"{unsolved} points not solved")
    if incomplete:
        out.append("rows not complete: " + ", ".join(incomplete))
    return out


def item_2(usable: Optional[int], rejected: Optional[int], lower: Optional[float], *,
           unsolved: int, incomplete: Sequence[str], clean_but_flagged: Optional[int]
           ) -> Dict[str, Any]:
    """`rejected`: usable start models with an unexplained transition on the pool (T9's data
    check); `clean_but_flagged` (reported): usable ones with 0 unexplained and a flagged pair."""
    share = rejected / usable if usable and rejected is not None else None
    reasons = _reasons(unsolved, incomplete)
    return {"what": "usable start models at least 16 of 20; share of them that leave a "
                    "transition unexplained on the pool at least 0.8; lower CI bound of F - U "
                    "at N = 100 above +0.30",
            "usable": usable, "threshold_usable": GATE_USABLE,
            "rejected": rejected, "rejected_share": share,
            "threshold_rejected_share": GATE_REJECTED_SHARE,
            "not_rejected_but_flagged": clean_but_flagged,
            "lower_bound_f_minus_u": lower, "threshold_f_minus_u": GATE_F_MINUS_U,
            "unsolved_points": unsolved, "incomplete_rows": list(incomplete),
            "reasons": reasons,
            "passes": (not reasons and usable is not None and usable >= GATE_USABLE
                       and share is not None and share >= GATE_REJECTED_SHARE
                       and _above(lower, GATE_F_MINUS_U))}


def item_3(repaired: Optional[int], *, incomplete: Sequence[str]) -> Dict[str, Any]:
    reasons = _reasons(0, incomplete)
    return {"what": "samples repaired in the typed arm at least 10 of 20",
            "repaired": repaired, "threshold": GATE_REPAIRED_TYPED,
            "incomplete_rows": list(incomplete), "reasons": reasons,
            "passes": not reasons and repaired is not None and repaired >= GATE_REPAIRED_TYPED}


def item_4(paired: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The summary's paired comparison, which exists only when every row of the start is
    complete (`tests.t10_repair.paired`)."""
    out: Dict[str, Any] = {
        "what": "typed-only minus public-log-only at least 5; exact one-sided sign test p < "
                "0.05", "threshold_difference": GATE_TYPED_MINUS_PUBLIC,
        "threshold_p": f"{GATE_SIGN_P.numerator}/{GATE_SIGN_P.denominator}"}
    comparison = paired.get("comparison") if paired is not None else None
    if comparison is None:
        out.update({"difference": None, "p": None, "passes": False,
                    "reason": (paired or {}).get("reason") or "no paired comparison"})
        return out
    diff = comparison["typed_only"] - comparison["public_log_only"]
    p = Fraction(comparison["sign_test_p_exact"])
    out.update({"typed_only": comparison["typed_only"],
                "public_log_only": comparison["public_log_only"], "difference": diff,
                "p": comparison["sign_test_p_exact"], "p_float": float(p),
                "passes": diff >= GATE_TYPED_MINUS_PUBLIC and p < GATE_SIGN_P})
    return out


def item_5(lower_r_minus_f: Optional[float], lower_r_minus_u: Optional[float], *,
           unsolved_u: int, unsolved_r: int, fallbacks: Optional[int],
           incomplete: Sequence[str], repaired: int) -> Dict[str, Any]:
    """`fallbacks`: streams at N = 100 where R_typed is T8's tabular return (the G-G rule,
    reported); `repaired`: members of the typed set; with none the item does not pass."""
    reasons = _reasons(unsolved_u + unsolved_r, incomplete)
    if repaired == 0:
        reasons.append("no repaired model")
    return {"what": "at N = 100 the lower CI bound of R_typed - F above -0.05 and of "
                    "R_typed - U above +0.30",
            "lower_bound_r_minus_f": lower_r_minus_f, "threshold_r_minus_f": GATE_R_MINUS_F,
            "lower_bound_r_minus_u": lower_r_minus_u, "threshold_r_minus_u": GATE_R_MINUS_U,
            "fallbacks": fallbacks, "repaired_models": repaired,
            "unsolved_points_u": unsolved_u,
            "unsolved_points_r": unsolved_r, "incomplete_rows": list(incomplete),
            "reasons": reasons,
            "passes": (not reasons and _above(lower_r_minus_f, GATE_R_MINUS_F)
                       and _above(lower_r_minus_u, GATE_R_MINUS_U))}


def item_6(detection: Mapping[str, Any], false_alarms: Optional[Mapping[str, Any]], *,
           incomplete: Sequence[str],
           detection_not_repaired: Optional[Mapping[str, Any]] = None,
           every_arm: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """`detection`: the `flagged_share` of the windows of ALL usable start models (W =
    `GATE_WINDOW`); `false_alarms`: that of the typed arm's repaired models; the share over the
    start models not repaired as written is reported beside it; `every_arm` (given for the runs
    that declare it, ADR T10 Amendment 6 point 5): the `flagged_share` of the repaired models
    of every arm, reported as `false_alarms_every_arm`, not read by `passes`."""
    unsolved = detection["unsolved_points"] + (false_alarms or {}).get("unsolved_points", 0)
    reasons = _reasons(unsolved, incomplete)
    d = detection["share"]
    f = false_alarms["share"] if false_alarms is not None else None
    out = {"what": f"windows of {GATE_WINDOW} at N = 100: flagged share of the start models "
                   f"at least 0.80, of the repaired models at most 0.10",
           "window": GATE_WINDOW,
           "detection": d, "threshold_detection": GATE_DETECTION,
           "false_alarms": f, "threshold_false_alarms": GATE_FALSE_ALARMS,
           "detection_not_repaired_as_written":
               None if detection_not_repaired is None else detection_not_repaired["share"],
           "unsolved_points": unsolved, "incomplete_rows": list(incomplete),
           "reasons": reasons,
           "passes": (not reasons and d is not None and d >= GATE_DETECTION
                      and f is not None and f <= GATE_FALSE_ALARMS)}
    if every_arm is not None:
        out["false_alarms_every_arm"] = {k: every_arm[k] for k in
                                         ("share", "flagged", "windows", "unsolved_points")}
    return out


def item_7(keys: Sequence[Optional[str]], records: Mapping[str, Mapping[str, Any]], *,
           incomplete: Sequence[str]) -> Dict[str, Any]:
    """Every point of the repaired models of all three arms (`keys`: one model key per point,
    None when not compiled): solved, its policy passes the audit, 0 faults in its evaluation.
    Counted as points and as distinct models (policies)."""
    distinct = list(dict.fromkeys(k for k in keys if k is not None))
    solved = [k for k in distinct if "evaluation" in records.get(k, {})]
    unsolved = sum(1 for k in keys if k is None or "evaluation" not in records.get(k, {}))
    failed = sorted(t9c.model_stem(k) for k in solved if not records[k]["audit"]["passes"])
    faults = sum(records[k]["evaluation"]["faults"] for k in solved)
    reasons = _reasons(unsolved, incomplete)
    return {"what": "every policy of a repaired model (all three arms) passes the audit; 0 "
                    "faults in their evaluation episodes",
            "points": len(keys), "models": len(distinct), "solved_models": len(solved),
            "unsolved_points": unsolved, "audits_failed": failed, "faults": faults,
            "incomplete_rows": list(incomplete), "reasons": reasons,
            "passes": bool(keys) and not reasons and not failed and faults == 0}


def paired_table(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]
                 ) -> Dict[str, Any]:
    """Two arms' samples (`repaired` per sample) paired: the discordant counts and the exact
    one-sided sign test of the first arm against the second."""
    from tests.t10_repair import fraction_text, sign_test_exact
    x = {r["sample"]: r["repaired"] for r in a}
    y = {r["sample"]: r["repaired"] for r in b}
    wins = sum(1 for s in x if x[s] and not y.get(s, False))
    losses = sum(1 for s in y if y[s] and not x.get(s, False))
    p = sign_test_exact(wins, losses)
    return {"first_only": wins, "second_only": losses, "difference": wins - losses,
            "first": sum(x.values()), "second": sum(y.values()),
            "sign_test_p_exact": fraction_text(p), "sign_test_p": float(p)}


# ── the document (pure) ─────────────────────────────────────────────────────────────────────
MODEL_FIELDS = ("tables_sha256", "policy_sha256", "alpha_vectors", "value_b0", "audit",
                "stopped", "evaluation", "solver")


def model_list(models: Mapping[str, Mapping[str, Any]],
               solved: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for key in sorted(models):
        r = models[key]
        rec: Dict[str, Any] = {"key": key, "file": t9c.model_stem(key), "states": r["states"],
                               "status": r["status"], "first": r["first"],
                               "points": r["points"]}
        rec.update({f: solved[key][f] for f in MODEL_FIELDS if f in solved.get(key, {})})
        out.append(rec)
    return out


def replay_choice(sets: Sets) -> Optional[Member]:
    """`REPLAY_RULE`: the gated start's typed set, else the first typed set; its first member
    (members are in sample order)."""
    specs = sets.by_name()
    chosen = specs.get(arm_set_name(GATED, "typed"))
    if chosen is None:
        chosen = next((s for s in sets.sets if s.arm == "typed"), None)
    return chosen.members[0] if chosen is not None and chosen.members else None


def replay_block(member: Optional[Member], keys: Mapping[Point, Optional[str]],
                 records: Mapping[str, Mapping[str, Any]], ns: Sequence[int]
                 ) -> Dict[str, Any]:
    out: Dict[str, Any] = {"rule": REPLAY_RULE, "dataset": t8_learning.REPLAY_DATASET,
                           "seeds": [t8_learning.REPLAY_SEEDS.start,
                                     t8_learning.REPLAY_SEEDS.stop - 1]}
    if member is None:
        out.update({"sample": None, "candidate": None, "points": [],
                    "note": "no repaired typed model: no policy is written"})
        return out
    points = []
    for n in ns:
        key = keys.get((member.candidate, t8_learning.REPLAY_DATASET, n))
        rec = records.get(key) if key is not None else None
        if rec is None or "replay" not in rec:
            points.append({"n": n, "model": key, "file": None, "status": UNSOLVED})
            continue
        assert key is not None
        points.append({"n": n, "model": key,
                       "file": t9c.replay_file(member.candidate, n),
                       "status": "ok", "evaluation_version": str(evaluation_version(key)),
                       "tables_sha256": rec["tables_sha256"],
                       "policy_sha256": rec["policy_sha256"], "replay": rec["replay"]})
    out.update({"sample": member.sample, "candidate": member.candidate, "points": points})
    return out


def _starts(sets: Sets) -> List[str]:
    return list(dict.fromkeys(s.start for s in sets.sets))


def _start_samples(summary: Mapping[str, Any], start: str) -> Dict[str, Mapping[str, Any]]:
    """The summary's start-row samples by member label."""
    row = summary["rows"].get(start)
    if row is None or "usable" not in row["totals"]:
        return {}
    return {f"{model_slug(start)}-s{s['sample']:02d}": s for s in row["samples"]}


def repair_block(start: str, sets: Sets, summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Reported: per arm the repaired count, the rounds, the structure equality with the
    hand-written model and the samples that end numerically at `one_shake`; the paired tables
    typed - public_log (from the summary) and typed - prose."""
    info = {i["candidate"]: i for i in sets.info}
    specs = sets.by_name()
    arms: Dict[str, Any] = {}
    for arm in ARMS:
        row = summary["rows"].get(arm_set_name(start, arm))
        spec = specs.get(arm_set_name(start, arm))
        if row is None or spec is None:
            continue
        rounds = [len(s["rounds"]) for s in row["samples"] if "rounds" in s]
        arms[arm] = {
            "complete": row["complete"], "samples": len(row["samples"]),
            "with_start_model": row["totals"]["with_start_model"],
            "repaired": row["totals"]["repaired"],
            "rounds": sum(rounds), "mean_rounds": statistics.fmean(rounds) if rounds else None,
            "stops": {k: sum(s.get("stop") == k for s in row["samples"])
                      for k in ("no_evidence", "rounds_spent")},
            "true_structure": sum(info[m.candidate]["true_structure"] for m in spec.members),
            "one_shake": sum(info[m.candidate]["one_shake"] for m in spec.members),
            "one_shake_samples": [m.sample for m in spec.members
                                  if info[m.candidate]["one_shake"]]}
    typed = summary["rows"].get(arm_set_name(start, "typed"))
    prose = summary["rows"].get(arm_set_name(start, "prose"))
    if typed is not None and prose is not None and typed["complete"] and prose["complete"]:
        typed_prose: Dict[str, Any] = {"comparison": paired_table(typed["samples"],
                                                                  prose["samples"]),
                                       "reason": None}
    else:
        typed_prose = {"comparison": None, "reason": "the typed and prose rows are not both "
                                                     "complete"}
    return {"arms": arms, "typed_minus_public_log": summary.get("paired", {}).get(start),
            "typed_minus_prose": typed_prose}


class HarnessFault(RuntimeError):
    """The sets, the summary and the plan disagree: the evaluation cannot be trusted (not a
    gate FAIL)."""


def plan_samples_of(plan: Any) -> Dict[str, int]:
    """Row name -> its number of samples (`tests.t10_repair.RunPlan`)."""
    return {r.name: len(r.samples) for r in plan.rows}


def check_sets_against_summary(sets: Sets, summary: Mapping[str, Any],
                               plan_samples: Optional[Mapping[str, int]]) -> None:
    """Every start set's members are the usable samples of its start row, every arm set's
    members the repaired samples of its row, and every row of the plan has the plan's sample
    count in the summary. Raises `HarnessFault`."""
    problems = []
    rows = summary["rows"]
    for spec in sets.sets:
        if spec.start == CONTROL and spec.arm is None:
            continue                                   # the fixed model, not a row
        name = spec.start if spec.arm is None else arm_set_name(spec.start, spec.arm)
        row = rows.get(name)
        if row is None:
            problems.append(f"{spec.name}: no summary row {name}")
            continue
        slug = model_slug(spec.start)
        if spec.arm is None:
            want = [f"{slug}-s{x['sample']:02d}" for x in row["samples"]
                    if x["verdict"] == "usable"]
        else:
            want = [f"{slug}-s{x['sample']:02d}-{spec.arm}" for x in row["samples"]
                    if x["repaired"]]
        got = [m.sample for m in spec.members]
        if got != want:
            problems.append(f"{spec.name}: members {len(got)} {got[:3]}..., the summary's "
                            f"{len(want)} {want[:3]}...")
    for name, count in (plan_samples or {}).items():
        if name not in rows:
            problems.append(f"row {name}: not in the summary")
        elif len(rows[name]["samples"]) != count:
            problems.append(f"row {name}: {len(rows[name]['samples'])} samples, the plan has "
                            f"{count}")
    if problems:
        raise HarnessFault("the candidate sets, the summary and the plan disagree: "
                           + "; ".join(problems))


def document(sets: Sets, grids: Sequence[Dict[str, Any]],
             models: Mapping[str, Mapping[str, Any]], solved: Mapping[str, Mapping[str, Any]],
             F: Mapping[Tuple[int, int], float], B: Mapping[Tuple[int, int], float], *,
             tau: Optional[Mapping[int, float]], provenance: Mapping[str, Any],
             summary: Optional[Mapping[str, Any]] = None, ring_c: Optional[float] = None,
             plan_samples: Optional[Mapping[str, int]] = None,
             ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS, every_arm: bool = False
             ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(the result document, the alarm windows document) from the measured parts; `every_arm`:
    item 6 also reports the flagged share over the repaired models of every arm (the runs that
    declare it: `declares_every_arm`; t10test1 does not, so its document is unchanged); `ring_c`:
    the ringing threshold C of alarm_t9.json (None: no ringing counts); `plan_samples`: the
    plan's sample count per row (`plan_samples_of`), checked with the sets against the summary
    before any gate item (`check_sets_against_summary`)."""
    if summary is not None:
        check_sets_against_summary(sets, summary, plan_samples)
    values, keys = grid_values(grids, solved)
    specs = sets.by_name()
    solvers = {json.dumps(r["solver"], sort_keys=True) for r in solved.values() if "solver" in r}
    if len(solvers) > 1:
        raise RuntimeError(f"the policies record {len(solvers)} different solver blocks")
    solver = next((r["solver"] for r in solved.values() if "solver" in r), None)
    windows = {k: {"value_b0": solved[k]["value_b0"], "windows": solved[k]["windows"],
                   "runs": solved[k]["runs"]}
               for k in sorted(solved) if "windows" in solved[k]}
    curves: Dict[str, Any] = {}
    alarm_sets: Dict[str, Any] = {}
    ring_sets: Dict[str, Any] = {}
    detection_unrepaired: Dict[str, Any] = {}
    gates: Dict[str, Any] = {}
    repairs: Dict[str, Any] = {}
    for start in _starts(sets):
        start_spec = specs[start_set_name(start)]
        arm_specs = [s for s in sets.sets if s.start == start and s.arm is not None]
        curves[start] = start_curves(start_spec, arm_specs, values, F, B, ds, ns)
        for spec in [start_spec] + arm_specs:
            alarm_sets[spec.name] = {
                str(w): flagged_share(set_point_keys(spec, keys, ds), windows, w,
                                      None if tau is None else tau[w]) for w in WINDOW_SIZES}
            ring_sets[spec.name] = ringing(set_point_keys(spec, keys, ds), windows, ring_c)
        if summary is None:
            continue
        pools = _start_samples(summary, start)
        unrepaired = SetSpec(start_spec.name, start, None, tuple(
            m for m in start_spec.members
            if not pools.get(m.sample, {}).get("pool", {}).get("repaired", False)))
        detection_unrepaired[start_spec.name] = {
            str(w): flagged_share(set_point_keys(unrepaired, keys, ds), windows, w,
                                  None if tau is None else tau[w]) for w in WINDOW_SIZES}
        at = _at_n(curves[start]["curve"])
        typed_at = at["arms"].get("typed") if at is not None else None

        def incomplete(*names: str) -> List[str]:
            assert summary is not None
            return [n for n in names if n not in summary["rows"]
                    or not summary["rows"][n]["complete"]]
        start_row = start
        typed_name = arm_set_name(start, "typed")
        arm_names = [arm_set_name(start, a) for a in ARMS]
        row = summary["rows"].get(start)
        usable = row["totals"]["usable"] if row is not None and "usable" in row["totals"] \
            else None
        start_samples = ([s for s in row["samples"] if s["verdict"] == "usable"]
                         if usable is not None else [])
        rejected = (sum(1 for s in start_samples if s["pool"]["unexplained"] > 0)
                    if usable is not None else None)
        clean_flagged = (sum(1 for s in start_samples if s["pool"]["unexplained"] == 0
                             and s["pool"]["flagged"]) if usable is not None else None)
        typed_row = summary["rows"].get(typed_name)
        typed_spec = specs.get(typed_name)
        repaired_ids = {m.candidate for name in arm_names if name in specs
                        for m in specs[name].members}
        repaired_keys = [r["model"] for g in grids if g["candidate"] in repaired_ids
                         for r in g["rows"]]
        if start == CONTROL:       # the control's start set is the fixed model, not a row
            start_rows: Tuple[str, ...] = ()
        else:
            start_rows = (start_row,)
        u_unsolved = at["U_unsolved_points"] if at is not None else 0
        complete = bool(summary.get("complete"))
        gated = str(GATE_WINDOW)
        items = {
            "item_2": item_2(usable, rejected, _lower(at["F_minus_U"]) if at else None,
                             unsolved=u_unsolved, incomplete=incomplete(*start_rows),
                             clean_but_flagged=clean_flagged),
            "item_3": item_3(typed_row["totals"]["repaired"] if typed_row else None,
                             incomplete=incomplete(typed_name)),
            "item_4": item_4(summary.get("paired", {}).get(start)),
            "item_5": item_5(_lower(typed_at["R_minus_F"]) if typed_at else None,
                             _lower(typed_at["R_minus_U"]) if typed_at else None,
                             unsolved_u=u_unsolved,
                             unsolved_r=typed_at["unsolved_points"] if typed_at else 0,
                             fallbacks=typed_at["fallbacks"] if typed_at else None,
                             incomplete=incomplete(*start_rows, typed_name),
                             repaired=len(typed_spec.members) if typed_spec else 0),
            "item_6": item_6(alarm_sets[start_spec.name][gated],
                             alarm_sets[typed_spec.name][gated]
                             if typed_spec is not None else None,
                             incomplete=incomplete(*start_rows, typed_name),
                             detection_not_repaired=detection_unrepaired[start_spec.name][gated],
                             every_arm=(flagged_share(
                                 [k for spec in arm_specs
                                  for k in set_point_keys(spec, keys, ds)], windows, GATE_WINDOW,
                                 None if tau is None else tau[GATE_WINDOW])
                                 if every_arm else None)),
            "item_7": item_7(repaired_keys, solved, incomplete=incomplete(*arm_names)),
        }
        gates[start] = dict({"gated": start == GATED, "summary_complete": complete}, **items,
                            passes=complete and all(i["passes"] for i in items.values()))
        repairs[start] = repair_block(start, sets, summary)
    replay = replay_block(replay_choice(sets), keys, solved, ns)
    doc = {
        "format": FORMAT,
        "settings": settings(solver, provenance, ds, ns),
        "sets": {s.name: {"start": s.start, "arm": s.arm,
                          "members": [{"sample": m.sample, "candidate": m.candidate}
                                      for m in s.members]} for s in sets.sets},
        "candidates": [dict(i, version=str(c.domain.model_version))
                       for c, i in zip(sets.candidates, sets.info)],
        "models": model_list(models, solved),
        "index": [{"candidate": g["candidate"], "d": g["d"], "n": r["n"],
                   "unexplained": r["unexplained"], "model": r["model"] or r["status"]}
                  for g in grids for r in g["rows"]],
        "curves": curves,
        "alarm": {"tau": None if tau is None else {str(w): tau[w] for w in WINDOW_SIZES},
                  "unit": "the (member, stream) points of a set at N = 100; a model shared "
                          "by two points counts twice",
                  "rule": TAU_RULE, "flag": FLAG_RULE, "gated_window": GATE_WINDOW,
                  "sets": alarm_sets, "start_models_not_repaired_as_written":
                      detection_unrepaired,
                  "ring": {"C": ring_c, "rule": RING_RULE, "report": RING_REPORT,
                           "sets": ring_sets}},
        "gate": gates,
        "repair": repairs,
        "replay": replay,
    }
    windows_doc = {"format": WINDOWS_FORMAT, "n": GATE_N,
                   "evaluation_seeds": [t8_learning.EVALUATION_SEEDS.start,
                                        t8_learning.EVALUATION_SEEDS.stop - 1],
                   "window_sizes": list(WINDOW_SIZES),
                   "runs": {"runs": RUNS, "run_length": RUN_LENGTH, "steps": list(STEPS)},
                   "models": windows}
    return doc, windows_doc


def settings(solver: Optional[Dict[str, Any]], provenance: Mapping[str, Any],
             ds: Sequence[int], ns: Sequence[int]) -> Dict[str, Any]:
    base = t8_learning.settings(solver or {})
    return {
        "domain": "cooperative_grid_wedge_po",
        "grid": {"datasets": list(ds), "ns": list(ns), "gate_n": GATE_N,
                 "fit_version": f"{LABEL}-{{candidate}}-d{{dd}}-n{{nnn}}.r1",
                 "evaluation_version": EVALUATION_VERSION},
        "exploration": base["exploration"],
        "data_check": "none: every point is fitted, compiled and solved",
        "model_key": "sha256 of the compact JSON of states, actions, observations, T, Z, R, "
                     "b0, terminals, discount (tests.t9_curves.model_key)",
        "max_states": t9c.MAX_STATES,
        "evaluation_seeds": base["evaluation_seeds"],
        "bootstrap": base["bootstrap"],
        "audit": base["audit"],
        "solver": solver,
        "provenance": dict(provenance),
        "alarm": {"window_sizes": list(WINDOW_SIZES), "gated_window": GATE_WINDOW,
                  "percentile": PERCENTILE, "ring": {"runs": RUNS, "run_length": RUN_LENGTH,
                                                     "steps": list(STEPS),
                                                     "ring_percentile": RING_PERCENTILE}},
        "gate": {"usable": GATE_USABLE, "rejected_share": GATE_REJECTED_SHARE,
                 "f_minus_u": GATE_F_MINUS_U, "repaired_typed": GATE_REPAIRED_TYPED,
                 "typed_minus_public_log": GATE_TYPED_MINUS_PUBLIC,
                 "sign_test_p": f"{GATE_SIGN_P.numerator}/{GATE_SIGN_P.denominator}",
                 "r_minus_f": GATE_R_MINUS_F, "r_minus_u": GATE_R_MINUS_U,
                 "detection": GATE_DETECTION, "false_alarms": GATE_FALSE_ALARMS,
                 "gated_model": GATED},
        "replay": {"rule": REPLAY_RULE,
                   "policies": f"{POLICY_DIR}/{{candidate}}-d00-n{{nnn}}"
                               f"{t8_learning.POLICY_SUFFIX}"},
    }


# ── the whole run ───────────────────────────────────────────────────────────────────────────
def evaluate(sets: Sets, workdir: pathlib.Path, julia: str, workers: int, *,
             tau: Optional[Mapping[int, float]], provenance: Mapping[str, Any],
             summary: Optional[Mapping[str, Any]] = None, ring_c: Optional[float] = None,
             plan_samples: Optional[Mapping[str, int]] = None,
             ds: Sequence[int] = DATASETS, ns: Sequence[int] = NS, every_arm: bool = False,
             log: Callable[[str], object] = print) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    clock = time.monotonic()

    def stage(what: str) -> None:
        nonlocal clock
        now = time.monotonic()
        log(f"{what}: {now - clock:.1f} s")
        clock = now

    candidates = list(sets.candidates)
    all_streams = t9c.streams(workers)
    stage("data (20 streams)")
    if summary is not None:          # before the grid and the solve
        check_sets_against_summary(sets, summary, plan_samples)
    grids = grid(candidates, all_streams, ds, ns, workers)
    check_repaired_explain_everything(sets, grids)
    stage(f"grid ({len(candidates)} candidates x {len(ds)} streams x {len(ns)} N)")
    models = distinct_models(grids)
    directory = workdir / TABLES_DIR
    names = write_tables(directory, models, {c.id: c for c in candidates}, all_streams)
    stage(f"tables ({len(models)} distinct models, {len(names)} to solve)")
    if names:
        t9c.solve(directory, julia, log)
        stage("solve (solve_many.jl)")
    ok = [k for k in models if models[k]["status"] == "ok"]
    window_keys = sorted({r["model"] for g in grids for r in g["rows"]
                          if r["n"] == GATE_N and r["model"] in ok})
    member = replay_choice(sets)
    replay_keys = sorted({r["model"] for g in grids for r in g["rows"]
                          if member is not None and g["candidate"] == member.candidate
                          and g["d"] == t8_learning.REPLAY_DATASET and r["model"] in ok})
    solved = solved_records(sorted(ok), directory, evaluation_version, window_keys,
                            replay_keys, workers, log)
    stage("audit and evaluation")
    t8_file = t8_learning.RESULTS / t8_learning.RESULT_FILE
    F, B = t9c.t8_points(t8_learning.load(t8_file))
    prov = dict(provenance, t8_reference={
        "file": provenance_file(t8_file), "sha256": t8_learning.sha256(t8_file.read_bytes())})
    out = document(sets, grids, models, solved, F, B, tau=tau, provenance=prov,
                   summary=summary, ring_c=ring_c, plan_samples=plan_samples, ds=ds, ns=ns,
                   every_arm=every_arm)
    stage("statistics")
    return out


def run_sets(run: str, root: pathlib.Path) -> Tuple[Sets, Dict[str, Any], str]:
    """The candidate sets of a stored run on the wedge setup: its summary replayed (no LLM)
    must equal the stored repair.json byte for byte. Returns (sets, summary, its sha256)."""
    from tests import t10_repair as h
    plan = h.plan_of(run)
    setup = h.SETUPS[plan.setup]
    if not setup.generation.test_domain:
        raise SystemExit(f"{run} is a run on {plan.setup}; the evaluation grid is "
                         f"CoopGrid-Wedge-PO's")
    path = h.summary_path(run, root)
    if not path.exists():
        raise SystemExit(f"{run}: no repair.json (run tests.t10_repair --replay first)")
    stored = path.read_bytes()
    summary = h.summary(run, plan, setup, root=root)
    if h.dumps(summary).encode("utf-8") != stored:
        raise SystemExit(f"{run}: repair.json is not the replay of the stored calls")
    starts = {r.row: h.start_models(run, plan, setup, r.row, root) for r in plan.start_rows}
    sets = build_sets(summary, starts, plan, setup.control() if setup.control else None,
                      setup.data().evidence)
    return sets, summary, t8_learning.sha256(stored)


def write_results(doc: Dict[str, Any], windows_doc: Dict[str, Any], workdir: pathlib.Path,
                  out: pathlib.Path) -> List[str]:
    """The result file, the alarm windows and the replay policies (`out/policies/`, which
    must hold no other policy file)."""
    out.mkdir(parents=True, exist_ok=True)
    target = out / POLICY_DIR
    wanted = {p["file"]: p["model"] for p in doc["replay"]["points"] if p["file"]}
    if target.exists():
        other = sorted(x.name for x in target.glob("*" + t8_learning.POLICY_SUFFIX)
                       if x.name not in wanted)
        if other:
            raise RuntimeError(f"{target} holds other policies: {other[:3]}")
    if wanted:
        target.mkdir(parents=True, exist_ok=True)
    for name, key in wanted.items():
        shutil.copyfile(workdir / TABLES_DIR / (t9c.model_stem(key) + t8_learning.POLICY_SUFFIX),
                        target / name)
    (out / RESULT_FILE).write_text(dumps(doc), encoding="utf-8")
    (out / WINDOWS_FILE).write_text(dumps(windows_doc), encoding="utf-8")
    return sorted(wanted)


# ── the report ──────────────────────────────────────────────────────────────────────────────
def _ci(x: Optional[Dict[str, Any]]) -> str:
    if x is None:
        return "-"
    return f"{x['mean']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"


def _num(x: Any, fmt: str = "{:.4f}") -> str:
    return "-" if x is None else fmt.format(x)


def report(doc: Mapping[str, Any]) -> List[str]:
    lines = [f"T10 evaluation, CoopGrid-Wedge-PO: {len(doc['models'])} distinct models, "
             f"{sum('evaluation' in m for m in doc['models'])} solved; TAU "
             + (", ".join(f"W={w}: {v:.4f}" for w, v in doc["alarm"]["tau"].items())
                if doc["alarm"]["tau"] else "none")]
    for start, c in doc["curves"].items():
        lines += ["", f"Start {start}:",
                  "| N | U [95% CI] | F - U | arm | R - F | R - U | R - B | fallbacks |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in c["curve"]:
            for arm, a in row["arms"].items():
                lines.append(f"| {row['n']} | {_ci(row['U'])} | {_ci(row['F_minus_U'])} "
                             f"| {arm} | {_ci(a['R_minus_F'])} | {_ci(a['R_minus_U'])} "
                             f"| {_ci(a['R_minus_B'])} | {a['fallbacks']} |")
    lines += ["", f"Alarm (flagged share of the windows at N = 100; gated W = "
                  f"{doc['alarm']['gated_window']}):"]
    for name, by_w in doc["alarm"]["sets"].items():
        lines.append(f"- {name}: " + ", ".join(
            f"W={w} {_num(x['share'])} ({x['flagged']}/{x['windows']})"
            for w, x in by_w.items()))
    ring = doc["alarm"]["ring"]
    lines += ["", f"Time to the alarm (reported; C {_num(ring['C'])}; runs of 200 episodes):"]
    for name, x in ring["sets"].items():
        lines.append(f"- {name}: ringing share {_num(x['share'])} ({x['ring']}/{x['runs']}), "
                     f"median {_num(x['median'], '{:g}')}, 90th percentile "
                     f"{_num(x['p90'], '{:g}')}")
    for start, g in doc["gate"].items():
        def verdict(ok: bool, gated: bool = g["gated"]) -> str:
            return ("PASS" if ok else "FAIL") if gated else "reported"
        lines += ["", f"Gate G2 on {start} ({'gated' if g['gated'] else 'reported'}; summary "
                      f"complete: {g['summary_complete']}):"]
        for k in ("item_2", "item_3", "item_4", "item_5", "item_6", "item_7"):
            item = {f: v for f, v in g[k].items() if f not in ("what", "passes")}
            lines.append(f"- {k}: {json.dumps(item, sort_keys=True)}: {verdict(g[k]['passes'])}")
            if k == "item_6":
                flagged, windows, share = every_arm_share(doc, start)
                lines.append(f"  item 6 over the repaired models of every arm (reported, not "
                             f"gated): {_num(share)} ({flagged}/{windows})")
        lines.append(f"- overall (items 2-7 and a complete summary): {verdict(g['passes'])}")
    rp = doc["replay"]
    lines += ["", f"Replay: {rp['sample']} ({rp['candidate']}): "
                  + ", ".join(f"N={p['n']} " + (f"{p['replay']['mean_return']:.4f}"
                                                 if p["file"] else p["status"])
                              for p in rp["points"])]
    return lines


def main(argv: Optional[Sequence[str]] = None, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--regenerate", metavar="WORKDIR",
                      help="opt-in (Julia): the grid of a stored run (--run)")
    what.add_argument("--alarm-t9", metavar="WORKDIR",
                      help="opt-in (Julia): TAU from T9's consistent gated candidates")
    what.add_argument("--report", metavar="FILE", nargs="?",
                      const=str(RESULTS / RESULT_FILE), help="no Julia: the report of a file")
    parser.add_argument("--run")
    parser.add_argument("--out", help="the output directory (default: WORKDIR)")
    parser.add_argument("--alarm", default=str(RESULTS / ALARM_T9_FILE),
                        help="the alarm_t9.json that gives TAU (with --regenerate)")
    parser.add_argument("--replies", default=None,
                        help="the replies root of the run (default: tests.t10_repair.REPLIES)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--julia", default=os.environ.get("MAAOS_JULIA_BIN", "julia"))
    args = parser.parse_args(argv)
    def log(text: str) -> None:
        print(text, file=sys.stderr, flush=True)
    if args.report is not None:
        for line in report(json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))):
            out(line)
        return 0
    if args.alarm_t9 is not None:
        workdir = pathlib.Path(args.alarm_t9).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        doc = alarm_t9(workdir, args.julia, args.workers, log=log)
        target = pathlib.Path(args.out).resolve() if args.out else workdir
        target.mkdir(parents=True, exist_ok=True)
        (target / ALARM_T9_FILE).write_text(dumps(doc), encoding="utf-8")
        out(f"TAU {doc['tau']}; C {doc['ring']['C']}; {doc['counts']}")
        return 0
    if args.run is None:
        parser.error("--regenerate needs --run")
    from tests import t10_repair as h
    root = pathlib.Path(args.replies).resolve() if args.replies else h.REPLIES
    workdir = pathlib.Path(args.regenerate).resolve()
    target = pathlib.Path(args.out).resolve() if args.out else workdir
    doc = regenerate(args.run, root, workdir, target, pathlib.Path(args.alarm), args.julia,
                     args.workers, log)
    for line in report(doc):
        out(line)
    return 0


def declares_every_arm(plan: Any) -> bool:
    """Whether a run's result file carries item 6's every-arm share (ADR T10, Amendment 6,
    point 5): the runs of prompt version v3 and later; t10test1 (v2) keeps its bytes."""
    return plan.prompt not in ("v1", "v2")


def every_arm_share(doc: Mapping[str, Any], start: str) -> Tuple[int, int, Optional[float]]:
    """(flagged, windows, share) of the gated window over the repaired models of every arm of
    `start`, from the document's alarm sets (any document; the report prints it)."""
    w = str(doc["alarm"]["gated_window"])
    flagged = windows = 0
    for name, spec in doc["sets"].items():
        if spec["start"] == start and spec["arm"] is not None:
            x = doc["alarm"]["sets"][name][w]
            flagged += x["flagged"] or 0
            windows += x["windows"]
    return flagged, windows, (flagged / windows if windows else None)


def regenerate(run: str, root: pathlib.Path, workdir: pathlib.Path, target: pathlib.Path,
               alarm_path: pathlib.Path, julia: str, workers: int,
               log: Callable[[str], object]) -> Dict[str, Any]:
    """`--regenerate`: the alarm file checked (its rules, TAU and C recomputed, tied to T9's
    current result file), the run's sets from its replayed summary, the grid, the documents
    written. Refuses (SystemExit) before reading the run when the alarm file does not check."""
    from tests import t10_repair as h
    try:
        tau_values, ring_c, alarm_sha = load_alarm(alarm_path)
    except ValueError as e:
        raise SystemExit(str(e))
    check_alarm_source(alarm_path)
    sets, summary, repair_sha = run_sets(run, root)
    workdir.mkdir(parents=True, exist_ok=True)
    t9_path = t9_file()
    provenance = {"run": run,
                  "repair": {"file": provenance_file(h.summary_path(run, root)),
                             "sha256": repair_sha},
                  "alarm_t9": {"file": provenance_file(alarm_path), "sha256": alarm_sha},
                  "t9_reference": {"file": provenance_file(t9_path),
                                   "sha256": t8_learning.sha256(t9_path.read_bytes())}}
    plan = h.plan_of(run)
    doc, windows_doc = evaluate(sets, workdir, julia, workers, tau=tau_values,
                                provenance=provenance, summary=summary, ring_c=ring_c,
                                plan_samples=plan_samples_of(plan),
                                every_arm=declares_every_arm(plan), log=log)
    write_results(doc, windows_doc, workdir, target)
    return doc


if __name__ == "__main__":
    sys.exit(main())
