"""Phase T13 runs: the command line of the experiments (not a test module).

ADR `docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, "Data, arms and budgets" and
Amendment 1. From the repository root, in this order:

    python -B -m tests.t13_runs --benchmark [--workers N] one development workload, timed
    python -B -m tests.t13_runs --budget                  development seconds, projected hours
    python -B -m tests.t13_runs --development             development.json
    (the freeze commit)
    python -B -m tests.t13_runs --validation              validation.json, the factor c
    python -B -m tests.t13_runs --protocol                protocol.json
    (the commit of the two files)
    python -B -m tests.t13_runs --final-a | --final-b | --final-c      the raw outputs
    (the commit of the raw files)
    python -B -m tests.t13_runs --evaluate-a | -b | -c    adds the block `evaluation`
    python -B -m tests.t13_runs --gate                    prints the verdicts

    --workers N     processes; the default `auto` takes the smaller of the CPUs this process may
                    use and of the available memory over what a worker needs, and says which
    --out DIR       write into DIR and read this run's own files from there: a regeneration, a
                    fresh process tree that takes nothing from the first run but the committed files
    --stand-in      with --protocol, a final or an evaluation step and --out: small open
                    development sets in the place of A, B and C, by the same code
    --reduce-baselines, --reduce-seeds
                    with --protocol: the two registered reductions; the protocol records them

What is refused. `--validation`: the frozen modules (`FROZEN`) differ from HEAD. `--protocol`: the
same, or `validation.json` is not committed. A final step: `protocol.json` is not committed or is
changed, or a module differs from the hash it records; only after that check is the set's token
handed to `tests.t13_data`. An evaluation: its raw file is not committed or is changed. `--gate`:
the same for the protocol and the three evaluated files. No file is
written over an existing one, except that an evaluation adds its block to its raw file.

Processes. A task is one start document on one stream and size, or the start documents of one
generated model on one training seed and size; results are taken in the order of the tasks, so the bytes of a file depend neither on the
number of processes nor on which finishes first. A task that raises, or a process that dies, stops
the run before anything is written.

Seconds, memory and counts of processes are printed and are in no file: every file regenerates byte
for byte.

A raw file. `runs` holds one row per run under `columns`; `patches`, `documents` and `reports` are
tables a row points into. A patch is one list per operation (`Patches`; `patch_texts` gives the
canonical JSON), with `@k.` for the id of the run's patch k. A final document is given by its sha256 and rebuilt from the start and the
patches. A report is a text with one letter per element of `elements` (`CODES`; `.`: not in the
report) and, for each `D` in order, its class in `classes`.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import multiprocessing
import os
import pathlib
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from pomdp import learn as L
from pomdp import score as S
from pomdp.candidates import DependencyElement, candidates
from pomdp.fit import Episode
from pomdp.generation import canonical_key
from pomdp.patch import open_lineage
from shared.skill_ir import ParameterEquals, Predicate
from tests import t8_data
from tests import t13_data as D
from tests import t13_eval as E
from tests.t12_corpus import base_document
from tests.t13_injections import R1, R2, R3, removals, sha

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = pathlib.Path("docs/thesis/results/t13")
DEVELOPMENT_FILE, VALIDATION_FILE = "development.json", "validation.json"
PROTOCOL_FILE = "protocol.json"
RAW = {"a": "final_wedge.json", "b": "final_generated.json", "c": "applicability.json"}
#: What the freeze fixes: the modules of the phase, then those the runs and the evaluation depend
#: on. `protocol.json` records their sha256.
FROZEN = ("pomdp/score.py", "pomdp/candidates.py", "pomdp/learn.py", "tests/t13_data.py",
          "tests/t13_eval.py", "tests/t13_injections.py", "tests/t13_runs.py",
          "tests/t12_corpus.py", "tests/t8_data.py", "pomdp/fit.py", "pomdp/tabular.py",
          "pomdp/patch.py", "pomdp/graph.py", "pomdp/generation.py", "pomdp/ground.py",
          "pomdp/reference.py", "pomdp/compile.py", "pomdp/structure.py", "pomdp/bundle.py")
FORMAT = "maaos-t13/1"
Json = Dict[str, Any]


class Refused(RuntimeError):
    """A step whose condition does not hold."""


# ── arms and plans ──────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Arm:
    name: str
    selection: str
    factor: int = 1


BASELINES = (Arm("learner, BIC", L.BIC), Arm("learner, likelihood only", L.LIKELIHOOD))


def learner(factor: int) -> Arm:
    return Arm(f"learner, c = {factor}", L.MARGINAL, factor)


@dataclass(frozen=True)
class DoorPlan:
    """Runs on a door domain: every start on every training stream and size. The baseline searches
    run at `baseline_sizes`."""
    data: str
    domain: str
    train: Tuple[int, ...]
    test: Tuple[int, ...]
    test_episodes: int
    sizes: Tuple[int, ...]
    baseline_sizes: Tuple[int, ...]


@dataclass(frozen=True)
class GeneratedPlan:
    """Runs on generated models: every start of every model on every training seed and size."""
    data: str
    models: Tuple[int, ...]
    seeds: int
    sizes: Tuple[int, ...]
    test_episodes: int


@dataclass(frozen=True)
class ApplicabilityPlan:
    """Set C: every removed precondition on loop streams (the true twin's gate) and under the
    direct explorer (the start model's own gate)."""
    loop_data: str
    loop_streams: Tuple[int, ...]
    loop_sizes: Tuple[int, ...]
    direct_data: str
    direct_streams: Tuple[int, ...]
    direct_sizes: Tuple[int, ...]
    domain: str = "wedge"


#: The two registered reductions, as the protocol names them.
REDUCE_A = "baseline searches on A at 20, 100 and 500 only"
REDUCE_B = "5 training seeds a model on B"
SIZES_A = (5, 10, 20, 50, 100, 200, 500)
REDUCED_A = (20, 100, 500)
FINAL_A = DoorPlan(D.FINAL_A, "wedge", tuple(range(20)), tuple(range(20, 30)), 500, SIZES_A,
                   SIZES_A)
FINAL_B = GeneratedPlan(D.FINAL_B, tuple(D.GENERATED_SETS[D.FINAL_B]), 10, (20, 100, 500), 500)
FINAL_C = ApplicabilityPlan(D.FINAL_A, tuple(range(20)), (100, 500), D.FINAL_C, tuple(range(10)),
                            (20, 100, 200))
VALIDATION_JAM = DoorPlan(D.VALIDATION, "jam", tuple(range(10)), (), 0, (100,), ())
VALIDATION_B = GeneratedPlan(D.VALIDATION, tuple(D.GENERATED_SETS[D.VALIDATION]), 5, (100,), 0)
#: The plans of `--development`: training streams 0 to 9, test streams 10 to 19 of T8's twenty.
DEVELOPMENT_A = DoorPlan(D.DEVELOPMENT, "wedge", tuple(range(10)), tuple(range(10, 20)), 200,
                         (100, 500), (100, 500))
DEVELOPMENT_B = GeneratedPlan(D.DEVELOPMENT, tuple(D.GENERATED_SETS[D.DEVELOPMENT]), 3,
                              (100, 500), 200)
DEVELOPMENT_C = ApplicabilityPlan(D.DEVELOPMENT, tuple(range(10)), (100, 500), D.DEVELOPMENT,
                                  tuple(range(5)), (20, 100, 200))
#: Small open sets in the place of A, B and C.
STAND_IN: Dict[str, Any] = {
    "a": DoorPlan(D.DEVELOPMENT, "wedge", (0, 1, 2), (10, 11), 40, (20, 100), (100,)),
    "b": GeneratedPlan(D.DEVELOPMENT, (1, 8, 11, 12), 2, (20, 100), 60),
    "c": ApplicabilityPlan(D.DEVELOPMENT, (0, 1), (20, 50), D.DEVELOPMENT, (0, 1), (10, 20))}
#: What is registered of the closed sets: a plan may ask for these and for nothing else.
REGISTERED: Dict[str, Tuple[Any, ...]] = {
    D.VALIDATION: (VALIDATION_JAM, VALIDATION_B), D.FINAL_A: (FINAL_A, FINAL_C),
    D.FINAL_B: (FINAL_B,), D.FINAL_C: (FINAL_C,)}
DEVELOPMENT_SEEDS = 10


def check_plan(plan: Any) -> None:
    """The streams, training seeds, episodes and sizes of a plan are registered for its set (the
    generated sets of `tests.t13_data` do not check a seed or a size themselves)."""
    def bad(what: str) -> None:
        raise ValueError(f"not registered: {what} in {plan!r}")

    def inside(sizes: Iterable[int], limit: int) -> bool:
        return all(1 <= n <= limit for n in sizes)
    if isinstance(plan, GeneratedPlan):
        if plan.data == D.DEVELOPMENT:
            if not 1 <= plan.seeds <= DEVELOPMENT_SEEDS or not inside(plan.sizes, 500) \
                    or not 0 <= plan.test_episodes <= 500:
                bad("a seed or a size")
        else:
            full = next(p for p in REGISTERED[plan.data] if isinstance(p, GeneratedPlan))
            if plan not in (full, dataclasses.replace(full, seeds=5)):
                bad("the plan")
        if not set(plan.models) <= set(D.GENERATED_SETS[plan.data]):
            bad("a model")
        return
    if isinstance(plan, DoorPlan):
        wanted = [(plan.data, D.LOOP_SETS, (*plan.train, *plan.test),
                   (*plan.sizes, *((plan.test_episodes,) if plan.test else ())))]
        if set(plan.train) & set(plan.test) or not set(plan.baseline_sizes) <= set(plan.sizes):
            bad("a stream that trains and tests, or a size")
        if plan.data != D.DEVELOPMENT and plan not in (
                *REGISTERED[plan.data], dataclasses.replace(FINAL_A, baseline_sizes=REDUCED_A)):
            bad("the plan")
    else:
        wanted = [(plan.loop_data, D.LOOP_SETS, plan.loop_streams, plan.loop_sizes),
                  (plan.direct_data, D.DIRECT_SETS, plan.direct_streams, plan.direct_sizes)]
        if plan.loop_data != D.DEVELOPMENT and plan != FINAL_C:
            bad("the plan")
    for data, table, streams, sizes in wanted:
        registered = table.get((data, plan.domain))
        if registered is None or not all(0 <= d < registered.streams for d in streams) \
                or not inside(sizes, registered.episodes):
            bad("a stream or a size")


# ── start documents ─────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Injection:
    """A start document with what the evaluation knows of it."""
    start: E.Start
    document: Json
    sha256: str
    known_by: Tuple[Tuple[str, str], ...] = ()

    def listed(self) -> Json:
        s = self.start
        return {"id": s.id, "role": s.role, "target": list(s.target) if s.target else None,
                "overlap": s.overlap, "known by": [list(k) for k in self.known_by],
                "sha256": self.sha256}


TRUE_ID = "true"


def injections(true: Json, door: Optional[str] = None, group: str = "", preserving: bool = True
               ) -> Tuple[Injection, ...]:
    """The starts of sets A, B and of validation: the true document (a null start), then its R1 and
    R3 removals: `known`, `new`, and the meaning-preserving ones (null starts; validation leaves
    them out)."""
    prefix = f"{group}:" if group else ""
    out = [Injection(E.Start(prefix + TRUE_ID, E.NULL, None, group=group), true, sha(true))]
    for r in removals(true, door)[0]:
        if r.rule not in (R1, R3) or not (r.changing or preserving):
            continue
        role = E.NULL if not r.changing else E.KNOWN if r.known else E.NEW
        start = E.Start(prefix + r.id, role, tuple(r.element) if r.changing else None,
                        r.changing and bool(r.overlaps), group)
        out.append(Injection(start, r.document, r.sha256, r.known_by))
    return tuple(out)


def precondition_injections(door: str) -> Tuple[Injection, ...]:
    """The starts of set C: the meaning-changing R2 removals."""
    return tuple(Injection(E.Start(r.id, E.KNOWN if r.known else E.NEW, tuple(r.element),
                                   bool(r.overlaps)), r.document, r.sha256, r.known_by)
                 for r in removals(base_document(door), door)[0] if r.rule == R2 and r.changing)


@functools.lru_cache(maxsize=None)
def door_injections(door: str, preserving: bool = True) -> Tuple[Injection, ...]:
    return injections(base_document(door), door, preserving=preserving)


@functools.lru_cache(maxsize=None)
def model_injections(index: int, allow: Optional[str], preserving: bool = True
                     ) -> Tuple[Injection, ...]:
    return injections(D.generated_model(index, allow).document, None, f"G{index}", preserving)


# ── evidence (remembered per process) ───────────────────────────────────────────────────────
@functools.lru_cache(maxsize=4)
def _stream(data: str, domain: str, d: int, n: int, allow: Optional[str]) -> Tuple[Episode, ...]:
    return D.stream(data, domain, d, n, allow)


@functools.lru_cache(maxsize=4)
def _training(index: int, k: int, n: int, allow: Optional[str]) -> Tuple[Episode, ...]:
    return D.generated_training(index, k, n, allow)


# ── one run, as raw facts ───────────────────────────────────────────────────────────────────
#: One letter per label and note of the report.
CODES = {(L.SUPPORTED, ""): "S", (L.NOT_DISTINGUISHABLE, ""): "D", (L.NOT_SUPPORTED, ""): "C",
         (L.NOT_ENOUGH, L.NO_RECORD): "n", (L.NOT_ENOUGH, L.UNDECIDED): "u",
         (L.NOT_ENOUGH, L.OTHER_RECORDS): "o", (L.NOT_ENOUGH, L.NO_REMOVAL): "r",
         (L.NOT_ENOUGH, L.NO_ADDITION): "a"}
#: The tie of a patch: alone, with its class only, or with others by coincidence.
ALONE, CLASS_TIE, COINCIDENCE = 0, 1, 2
COLUMNS = ("start", "evidence", "size", "arm", "patches", "document", "contradicted before",
           "contradicted after", "kinds after", "ties", "limit reached", "better left",
           "inherited inactive", "candidates per sweep", "report")


def element_tuple(x: Any) -> E.Element:
    """An element of the learner in the form of the evaluation."""
    if isinstance(x, DependencyElement):
        a = x.atom
        return ("dependency", x.node, f"{a.parameter}={a.constant}"
                if isinstance(a, ParameterEquals) else _literal(a))
    return ("effect", x.skill, x.outcome, "+" if x.positive else "-", _literal(x.literal))


def _literal(p: Predicate) -> str:
    return f"{p.name}({','.join(p.args)})"


def local_patches(run: L.Learned) -> List[str]:
    """The run's patches with `@k.` in the place of the id of patch k."""
    out = []
    for step in run.steps:
        text = step.patch.key
        for k, earlier in enumerate(run.steps):
            text = text.replace(f"{earlier.entry}.", f"@{k}.")
        out.append(text)
    return out


def report_rows(report: L.EvidenceReport) -> List[Tuple[E.Element, str, Tuple[E.Element, ...]]]:
    return [(element_tuple(x.element), CODES[x.label, x.note],
             tuple(sorted(element_tuple(m) for m in x.members))) for x in report.elements]


def one_run(injection: Injection, evidence: S.Evidence, name: str, size: int, arm: Arm) -> Json:
    """A run with everything a raw row holds, not yet interned. The report is the marginal
    arm's."""
    run = L.learn(injection.document, evidence, f"{name}, {size} episodes",
                  factor=arm.factor, selection=arm.selection)
    row = {"start": injection.start.id, "evidence": name, "size": size, "arm": arm.name,
           "patches": local_patches(run), "document": sha(run.document),
           "contradicted before": run.first.contradictions,
           "contradicted after": run.last.contradictions,
           "kinds after": [list(k) for k in run.last.kinds],
           "ties": [ALONE if s.tie is None else CLASS_TIE if s.tie.one_class else COINCIDENCE
                    for s in run.steps],
           "limit reached": int(run.limit_reached), "better left": int(run.better_left),
           "inherited inactive": [[*element_tuple(i.element), i.label] for i in run.inherited],
           "candidates per sweep": list(run.sweeps), "report": None}
    if arm.selection == L.MARGINAL:
        row["report"] = report_rows(L.report(run.start, evidence, run.lineage))
    return row


def _arms_at(arms: Sequence[Arm], size: int, baseline_sizes: Sequence[int]) -> List[Arm]:
    return [a for a in arms if a.selection == L.MARGINAL or size in baseline_sizes]


@functools.lru_cache(maxsize=2)
def _door_evidence(plan: DoorPlan, d: int, n: int, allow: Optional[str]) -> S.Evidence:
    episodes = _stream(plan.data, plan.domain, d, max(plan.sizes), allow)[:n]
    return S.Evidence(S.start_model(door_injections(plan.domain)[0].document), episodes)


def _door_task(task: Tuple[DoorPlan, Tuple[Arm, ...], int, int, int, Optional[str], bool]
               ) -> List[Json]:
    """The arms of one start document on one stream and size."""
    plan, arms, d, n, k, allow, preserving = task
    injection = door_injections(plan.domain, preserving)[k]
    evidence = _door_evidence(plan, d, n, allow)
    return [one_run(injection, evidence, f"stream {d}", n, a)
            for a in _arms_at(arms, n, plan.baseline_sizes)]


@functools.lru_cache(maxsize=2)
def _model_evidence(plan: GeneratedPlan, index: int, k: int, n: int, allow: Optional[str]
                    ) -> S.Evidence:
    start = S.start_model(D.generated_model(index, allow).document)
    return S.Evidence(start, _training(index, k, max(plan.sizes), allow)[:n])


def _generated_task(task: Tuple[GeneratedPlan, Tuple[Arm, ...], int, int, int, Optional[str], bool]
                    ) -> List[Json]:
    """The arms of every start document of one model on one training seed and size."""
    plan, arms, index, k, n, allow, preserving = task
    evidence = _model_evidence(plan, index, k, n, allow)
    return [one_run(i, evidence, f"G{index} seed {k}", n, a)
            for i in model_injections(index, allow, preserving) for a in arms]


def _applicability_task(task: Tuple[ApplicabilityPlan, Arm, str, int, Optional[str], Optional[str]]
                        ) -> List[Json]:
    """The runs of one stream: under the loop's gate for every removal on shared evidence, or under
    the direct explorer, whose gate is each removal's own."""
    plan, arm, source, d, loop_allow, direct_allow = task
    out = []
    for i in precondition_injections(plan.domain):
        start = S.start_model(i.document)
        sizes = plan.loop_sizes if source == "loop" else plan.direct_sizes
        if source == "loop":
            episodes = _stream(plan.loop_data, plan.domain, d, max(sizes), loop_allow)
        else:
            episodes = D.direct_stream(plan.direct_data, plan.domain, D.StartGate(i.document), d,
                                       max(sizes), direct_allow)
        for n in sizes:
            evidence = S.Evidence(start, episodes[:n])
            run = L.learn(i.document, evidence, f"{source} stream {d}, {n} episodes",
                          factor=arm.factor)
            found = {(x.skill, *_signed(x.literal)): x for x in L.applicability(start, evidence)}
            assert i.start.target is not None
            own = found[i.start.target[1:]]
            readings = [[list(k), x.reading, x.attempts, x.refused,
                         [_signed(a) for a in x.alike]] for k, x in found.items()]
            out.append({"start": i.start.id, "source": source, "stream": d, "size": n,
                        "patches": local_patches(run), "document": sha(run.document),
                        "contradicted before": run.first.contradictions,
                        "contradicted after": run.last.contradictions,
                        "removed": [own.reading, own.attempts, own.refused, own.lower, own.upper,
                                    [_signed(a) for a in own.alike]], "readings": readings})
    return out


def _signed(x: L.SignedLiteral) -> List[str]:
    return ["+" if x.positive else "-", _literal(x.literal)]


# ── running tasks ───────────────────────────────────────────────────────────────────────────
@dataclass
class Usage:
    """What the processes of a command used: printed, never stored. A command has several pools, one
    after the other; `peak` is the largest resident memory of a process in MB, `together` the
    largest sum over the processes of one pool (pages they share are counted in each)."""
    tasks: int = 0
    busy: float = 0.0
    longest: float = 0.0
    peak: float = 0.0
    together: float = 0.0
    pool: Dict[int, float] = field(default_factory=dict)

    def new_pool(self) -> None:
        self.pool = {}

    def add(self, pid: int, seconds: float, peak: float) -> None:
        self.tasks += 1
        self.busy += seconds
        self.longest = max(self.longest, seconds)
        self.pool[pid] = max(self.pool.get(pid, 0.0), peak)
        self.peak = max(self.peak, peak)
        self.together = max(self.together, sum(self.pool.values()))

    def text(self) -> str:
        if not self.tasks:
            return "no task"
        return (f"{self.tasks} tasks, {self.busy:.0f} s of task time, longest task "
                f"{self.longest:.1f} s; peak memory of a process {self.peak:.0f} MB, of the "
                f"processes of one pool together at most {self.together:.0f} MB")


USAGE = Usage()


def _timed(function: Callable[[Any], Any], task: Any) -> Tuple[Any, int, float, float]:
    begin = time.perf_counter()
    found = function(task)
    return (found, os.getpid(), time.perf_counter() - begin,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def in_order(function: Callable[[Any], Any], tasks: Sequence[Any], workers: int) -> Iterator[Any]:
    """The results in the order of the tasks, whatever the number of processes and whichever ends
    first. The error of a task is raised here, and so is the death of a process; the tasks not begun
    are dropped."""
    timed = functools.partial(_timed, function)
    USAGE.new_pool()
    if workers <= 1:
        for found, *used in map(timed, tasks):
            USAGE.add(*used)
            yield found
        return
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))
    try:
        for found, *used in pool.map(timed, tasks, chunksize=1):
            USAGE.add(*used)
            yield found
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


#: Peak memory of one process in MB, the largest a `--development` run printed (evidence of 500
#: episodes, every arm), rounded up, and the factor of safety on it.
WORKER_MB = 240
MEMORY_MARGIN = 1.5


def available_mb() -> Optional[float]:
    """`MemAvailable` of the host; None where it is not told."""
    try:
        text = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8")
        line = next(x for x in text.splitlines() if x.startswith("MemAvailable:"))
        return int(line.split()[1]) / 1024
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def choose_workers(cpus: int, memory_mb: Optional[float]) -> Tuple[int, str]:
    """The number of processes and what limited it."""
    if memory_mb is None:
        return max(1, cpus), f"{cpus} CPUs; the available memory is not known"
    need = WORKER_MB * MEMORY_MARGIN
    fit = int(memory_mb // need)
    facts = (f"{cpus} CPUs; {memory_mb:.0f} MB available, {need:.0f} MB a process "
             f"({WORKER_MB} MB measured, times {MEMORY_MARGIN})")
    return max(1, min(cpus, fit)), f"limited by {'memory' if fit < cpus else 'the CPUs'}: {facts}"


def workers_of(text: str) -> Tuple[int, str]:
    if text == "auto":
        return choose_workers(len(os.sched_getaffinity(0)), available_mb())
    return int(text), "as asked"


class Interned:
    """A table of distinct values in order of first occurrence."""

    def __init__(self) -> None:
        self.values: List[Any] = []
        self._at: Dict[str, int] = {}

    def __call__(self, value: Any) -> int:
        key = value if isinstance(value, str) else canonical_key(value)
        if key not in self._at:
            self._at[key] = len(self.values)
            self.values.append(value)
        return self._at[key]


class Patches:
    """The table of patches: a patch is one list per operation, the position of its field names in
    `patch fields` and of each field's value in `patch values`."""

    def __init__(self) -> None:
        self._fields, self._values, self._patches = Interned(), Interned(), Interned()

    def __call__(self, text: str) -> int:
        return self._patches([[self._fields(sorted(op)), *(self._values([op[k]]) for k in
                                                           sorted(op))]
                              for op in json.loads(text)])

    def tables(self) -> Json:
        return {"patch fields": self._fields.values,
                "patch values": [v for v, in self._values.values],
                "patches": self._patches.values}


def patch_texts(raw: Json) -> List[str]:
    """The canonical JSON of every patch of a raw block."""
    return [canonical_key([dict(zip(raw["patch fields"][f], (raw["patch values"][v] for v in own)))
                           for f, *own in patch]) for patch in raw["patches"]]


def raw_runs(tasks: Iterable[List[Json]], listed: Sequence[Injection], arms: Sequence[Arm]
             ) -> Json:
    """The raw block of sets A and B: the rows with their tables."""
    starts = {i.start.id: k for k, i in enumerate(listed)}
    names = {a.name: k for k, a in enumerate(arms)}
    patch = Patches()
    element, document, classes, report = (Interned() for _ in range(4))
    rows = []
    for row in (r for rows_ in tasks for r in rows_):
        said = None
        if row["report"] is not None:
            at = {element(list(e)): (code, members) for e, code, members in row["report"]}
            text = [at.get(k, (".", ()))[0] for k in range(max(at) + 1)]
            said = report(["".join(text), [classes(sorted(element(list(m)) for m in at[k][1]))
                                           for k in sorted(at) if at[k][0] == "D"]])
        rows.append([{"start": starts[row["start"]], "arm": names[row["arm"]],
                      "patches": [patch(p) for p in row["patches"]],
                      "document": document(row["document"]), "report": said}.get(c, row[c])
                     for c in COLUMNS])
    return {"starts": [i.listed() for i in listed], "arms": [dataclasses.asdict(a) for a in arms],
            "codes": {v: list(k) for k, v in CODES.items()}, "elements": element.values,
            **patch.tables(), "documents": document.values, "classes": classes.values,
            "reports": report.values, "columns": list(COLUMNS), "runs": rows}


def door_tasks(plan: DoorPlan, arms: Tuple[Arm, ...], allow: Optional[str], preserving: bool = True
               ) -> List[Any]:
    check_plan(plan)
    starts = range(len(door_injections(plan.domain, preserving)))
    return [(plan, arms, d, n, k, allow, preserving)
            for d in plan.train for n in plan.sizes for k in starts]


def generated_tasks(plan: GeneratedPlan, arms: Tuple[Arm, ...], allow: Optional[str],
                    preserving: bool = True) -> List[Any]:
    check_plan(plan)
    return [(plan, arms, i, k, n, allow, preserving)
            for i in plan.models for k in range(plan.seeds) for n in plan.sizes]


def run_door(plan: DoorPlan, arms: Tuple[Arm, ...], allow: Optional[str], workers: int) -> Json:
    return raw_runs(in_order(_door_task, door_tasks(plan, arms, allow), workers),
                    door_injections(plan.domain), arms)


def run_generated(plan: GeneratedPlan, arms: Tuple[Arm, ...], allow: Optional[str], workers: int
                  ) -> Json:
    listed = [i for k in plan.models for i in model_injections(k, allow)]
    return raw_runs(in_order(_generated_task, generated_tasks(plan, arms, allow), workers), listed,
                    arms)


def run_applicability(plan: ApplicabilityPlan, arm: Arm, loop_allow: Optional[str],
                      direct_allow: Optional[str], workers: int) -> Json:
    """The raw block of set C. `removed` is the reading of the removed precondition: the reading, n,
    k, the two bounds and the literals with the same attempts. `readings` gives every literal's, by
    its position in `literals`: the reading (in `reading names`), n, k and its class (in
    `classes`); the bounds follow from n and k (`pomdp.learn.refusal_bounds`)."""
    check_plan(plan)
    tasks = [(plan, arm, source, d, loop_allow, direct_allow)
             for source, streams in (("loop", plan.loop_streams), ("direct", plan.direct_streams))
             for d in streams]
    listed = precondition_injections(plan.domain)
    starts = {i.start.id: k for k, i in enumerate(listed)}
    patch = Patches()
    literal, reading, classes, document = (Interned() for _ in range(4))
    columns = ("start", "source", "stream", "size", "patches", "document", "contradicted before",
               "contradicted after", "removed", "readings")
    rows = []
    for r in (r for found in in_order(_applicability_task, tasks, workers) for r in found):
        readings = [[reading(x[1]), x[2], x[3], classes(x[4])] for _, x in sorted(
            (literal(x[0]), x) for x in r["readings"])]
        rows.append([{"start": starts[r["start"]], "patches": [patch(p) for p in r["patches"]],
                      "document": document(r["document"]), "readings": readings}.get(c, r[c])
                     for c in columns])
    return {"starts": [i.listed() for i in listed], "arms": [dataclasses.asdict(arm)],
            "literals": literal.values, "reading names": reading.values, "classes": classes.values,
            **patch.tables(), "documents": document.values, "columns": list(columns), "runs": rows}


# ── evaluation ──────────────────────────────────────────────────────────────────────────────
FACT_COLUMNS = ("written back", "class", "class member written", "class member added",
                "class reported", "elements added", "true elements added", "true elements removed",
                "family", "priors", "estimation error", "contradicted test records",
                "log-likelihood", "no worse than the start", "labels")


@dataclass(frozen=True)
class _Group:
    """The rows of one evidence set at one size: a task of the evaluation."""
    plan: Any
    evidence: str
    size: int
    allow: Optional[str]
    rows: Tuple[Json, ...]
    test: Tuple[Tuple[E.Record, int], ...]


@functools.lru_cache(maxsize=8)
def _truth(plan: Any, evidence: str, allow: Optional[str]) -> Tuple[E.Truth, Tuple[Injection, ...]]:
    if isinstance(plan, DoorPlan):
        domain = t8_data.SETUPS[plan.domain].true_domain
        return (E.Truth(base_document(plan.domain),
                        {p.name: p.effective_value for p in domain.parameters}),
                door_injections(plan.domain))
    index = _index(evidence)
    model = D.generated_model(index, allow)
    return (E.Truth(model.document, {p.name: p.effective_value for p in model.domain.parameters}),
            model_injections(index, allow))


def _index(evidence: str) -> int:
    return int(evidence.split()[0][1:])


def _episodes(plan: Any, evidence: str, allow: Optional[str]) -> Tuple[Episode, ...]:
    number, n = int(evidence.split()[-1]), max(plan.sizes)
    if isinstance(plan, DoorPlan):
        return _stream(plan.data, plan.domain, number, n, allow)
    return _training(_index(evidence), number, n, allow)


def _test_stream(task: Tuple[DoorPlan, int, Optional[str]]) -> "Counter[E.Record]":
    plan, d, allow = task
    return E.records_of(base_document(plan.domain),
                        D.stream(plan.data, plan.domain, d, plan.test_episodes, allow))


@functools.lru_cache(maxsize=2)
def _model_test(plan: GeneratedPlan, index: int, allow: Optional[str]) -> "Counter[E.Record]":
    return E.records_of(D.generated_model(index, allow).document,
                        D.generated_test(index, plan.test_episodes, allow))


def _evaluate_group(g: _Group) -> Tuple[List[E.Facts], E.HeldOut, E.HeldOut]:
    """The facts of the rows, and the held-out measures of the true document and of the tabular
    baseline on their evidence."""
    truth, listed = _truth(g.plan, g.evidence, g.allow)
    by_id = {i.start.id: i for i in listed}
    test = dict(g.test) or _model_test(g.plan, _index(g.evidence), g.allow)
    episodes = _episodes(g.plan, g.evidence, g.allow)[:g.size]
    records = frozenset(E.records_of(truth.document, episodes))
    finals: Dict[Tuple[str, Tuple[str, ...]], Json] = {}
    fits: Dict[str, Dict[str, Fraction]] = {}
    held: Dict[str, E.HeldOut] = {}

    def fit(document: Json) -> Dict[str, Fraction]:
        key = E.digest(document)
        if key not in fits:
            fits[key] = E.fitted_values(document, episodes)
        return fits[key]

    def measure(document: Json) -> E.HeldOut:
        key = E.digest(document)
        if key not in held:
            held[key] = E.held_out(document, fit(document), test)
        return held[key]
    out = []
    for row in g.rows:
        i = by_id[row["start"]]
        path = (row["start"], tuple(row["patches"]))
        if path not in finals:
            finals[path] = E.rebuild(i.document, row["patches"])
            if E.digest(finals[path]) != row["document"]:
                raise ValueError(f"the patches of {row['start']} on {g.evidence} at {g.size} do "
                                 f"not give the stored document")
        out.append(E.facts(truth, i.start, i.document, finals[path],
                           unit=_unit(g.plan, g.evidence), evidence=g.evidence, size=g.size,
                           arm=row["arm"], records=records, fit=fit, measure=measure,
                           said=row["report"]))
    return out, measure(truth.document), truth.tabular(episodes, test)


def _unit(plan: Any, evidence: str) -> str:
    """The independent unit of an evidence set: the stream, or the generated model."""
    return evidence if isinstance(plan, DoorPlan) else evidence.split()[0]


def decoded(raw: Json) -> List[Json]:
    """The rows of a raw block as mappings, with the tables read out."""
    listed = [tuple(e) for e in raw["elements"]]
    classes = [tuple(sorted(listed[m] for m in c)) for c in raw["classes"]]
    reports = []
    for text, of in raw["reports"]:
        members = iter(of)
        reports.append({listed[k]: (code, classes[next(members)] if code == "D" else ())
                        for k, code in enumerate(text) if code != "."})
    out, patches = [], patch_texts(raw)
    for values in raw["runs"]:
        row = dict(zip(raw["columns"], values))
        row.update(start=raw["starts"][row["start"]]["id"], arm=raw["arms"][row["arm"]]["name"],
                   patches=[patches[p] for p in row["patches"]],
                   document=raw["documents"][row["document"]],
                   report=None if row["report"] is None else reports[row["report"]])
        out.append(row)
    return out


@dataclass(frozen=True)
class Found:
    """The facts of every raw row, in order, with the baselines of each evidence set."""
    table: E.Table
    oracle: Dict[Tuple[str, int], E.HeldOut]
    tabular: Dict[Tuple[str, int], E.HeldOut]


def facts_of(raw: Json, plan: Any, allow: Optional[str], workers: int) -> Found:
    """The facts of sets A and B, from the raw rows alone and the data they name."""
    check_plan(plan)
    door = isinstance(plan, DoorPlan)
    listed = door_injections(plan.domain) if door else [
        i for k in plan.models for i in model_injections(k, allow)]
    if [i.listed() for i in listed] != raw["starts"]:
        raise ValueError("the start documents are not the ones of the raw file")
    test: Counter[E.Record] = Counter()
    if door:
        for found in in_order(_test_stream, [(plan, d, allow) for d in plan.test], workers):
            test.update(found)
    groups: Dict[Tuple[str, int], List[Json]] = {}
    for row in decoded(raw):
        groups.setdefault((row["evidence"], row["size"]), []).append(row)
    facts: Dict[Tuple[str, str, int, str], E.Facts] = {}
    oracle: Dict[Tuple[str, int], E.HeldOut] = {}
    tabular: Dict[Tuple[str, int], E.HeldOut] = {}
    tasks = [_Group(plan, e, n, allow, tuple(rows), tuple(test.items()))
             for (e, n), rows in groups.items()]
    for key, (found_facts, true, table) in zip(groups, in_order(_evaluate_group, tasks, workers)):
        facts.update({(f.start, f.evidence, f.size, f.arm): f for f in found_facts})
        oracle[key], tabular[key] = true, table
    rows = [facts[r["start"], r["evidence"], r["size"], r["arm"]] for r in decoded(raw)]
    units = [f"stream {d}" for d in plan.train] if door else [f"G{i}" for i in plan.models]
    starts = [i.start for i in listed]
    return Found(E.Table(rows, starts, units, "stream" if door else "model"), oracle, tabular)


def evaluate_runs(raw: Json, plan: Any, gated: str, allow: Optional[str], workers: int) -> Json:
    """The evaluation block of sets A and B."""
    return evaluation_block(raw, facts_of(raw, plan, allow, workers), gated)


def evaluation_block(raw: Json, found: Found, gated: str) -> Json:
    out = E.evaluate(found.table, gated, found.oracle, found.tabular)
    out["runs"] = _run_facts(raw)
    known = {s["id"]: [k for k, _ in s["known by"]] for s in raw["starts"] if s["role"] == E.KNOWN}
    if known:
        out["known cases by name"] = known
    classes = Interned()
    out["fact columns"] = list(FACT_COLUMNS)
    out["facts"] = [[f.written_back, classes([list(m) for m in f.members]), f.in_class,
                     f.new_in_class, f.said, f.added, f.added_true, f.removed_true, f.family,
                     f.priors, f.error, f.held.contradicted, f.held.log_likelihood, f.no_worse,
                     f.labels] for f in found.table.rows]
    out["fact classes"] = classes.values
    return out


def _run_facts(raw: Json) -> Json:
    """What the raw rows say of the searches: per arm and size the runs, the sweeps, the patches,
    the ties, the runs at the limit, what is left contradicted and what is inherited."""
    out: Json = {}
    for row in decoded(raw):
        x = out.setdefault(row["arm"], {}).setdefault(str(row["size"]), {
            "runs": 0, "sweeps": 0, "candidates scored": 0, "patches": 0,
            "ties in one class": 0, "ties by coincidence": 0, "runs that reached the limit": 0,
            "runs with a better candidate left": 0, "runs that leave a contradicted record": 0,
            "contradicted records left, by kind": {}, "runs with an inherited inactive element": 0,
            "inherited inactive elements": {}})
        x["runs"] += 1
        x["sweeps"] += len(row["candidates per sweep"])
        x["candidates scored"] += sum(row["candidates per sweep"])
        x["patches"] += len(row["patches"])
        x["ties in one class"] += row["ties"].count(CLASS_TIE)
        x["ties by coincidence"] += row["ties"].count(COINCIDENCE)
        x["runs that reached the limit"] += row["limit reached"]
        x["runs with a better candidate left"] += row["better left"]
        x["runs that leave a contradicted record"] += bool(row["contradicted after"])
        for kind, n in row["kinds after"]:
            by = x["contradicted records left, by kind"]
            by[kind] = by.get(kind, 0) + n
        x["runs with an inherited inactive element"] += bool(row["inherited inactive"])
        for *element, label in row["inherited inactive"]:
            by, key = x["inherited inactive elements"], f"{':'.join(element[1:])} ({label})"
            by[key] = by.get(key, 0) + 1
    return out


def evaluate_c(raw: Json, plan: ApplicabilityPlan) -> Json:
    """The evaluation block of set C, from the raw rows alone."""
    if [i.listed() for i in precondition_injections(plan.domain)] != raw["starts"]:
        raise ValueError("the start documents are not the ones of the raw file")
    patches = patch_texts(raw)
    rows, listed = [], {i.start.id: i for i in precondition_injections(plan.domain)}
    for values in raw["runs"]:
        row = dict(zip(raw["columns"], values))
        i = listed[raw["starts"][row["start"]]["id"]]
        assert i.start.target is not None
        _, skill, sign, literal = i.start.target
        at = raw["literals"].index([skill, sign, literal])
        reading, n, k = row["removed"][:3]
        if [raw["reading names"][row["readings"][at][0]], *row["readings"][at][1:3]] != [reading, n,
                                                                                         k]:
            raise ValueError(f"two readings of one literal in the row {row['start']}")
        rows.append(E.Reading(
            i.start.id, i.start.role == E.KNOWN, row["source"], f"stream {row['stream']}",
            row["size"], reading, n, k,
            named := E.names_literal(own := [patches[p] for p in row["patches"]], skill, literal),
            0 if named else E.writes_literal(own, skill, literal)))
    return E.evaluate_applicability(rows, [f"stream {d}" for d in plan.loop_streams])


# ── validation: the factor c ────────────────────────────────────────────────────────────────
def f1(rows: Iterable[Json], starts: Mapping[str, Injection]) -> Json:
    """Exact precision and recall over all runs of one factor: the targets written back over the
    elements added, and over the injections."""
    back = added = targets = 0
    for row in rows:
        i = starts[row["start"]]
        before, after = E.elements(i.document), E.elements(E.rebuild(i.document, row["patches"]))
        added += len(after - before)
        if i.start.target is not None:
            targets += 1
            back += i.start.target in after
    precision = Fraction(back, added) if added else None
    recall = Fraction(back, targets) if targets else None
    value = (None if precision is None or recall is None or not precision + recall
             else 2 * precision * recall / (precision + recall))
    return {"written back": back, "elements added": added, "injections": targets,
            "precision": str(precision), "recall": str(recall), "F1": str(value),
            "F1 as a decimal": None if value is None else round(float(value), E.DECIMALS)}


def choose_factor(low: Optional[Fraction], high: Optional[Fraction]) -> int:
    """The ADR's rule on the F1 of c = 1 and of c = 19: the higher one; 19 when they are within
    0.01 or when neither is defined. A defined one is higher than one that is not."""
    if low is None:
        return 19
    if high is None:
        return 1
    return 19 if abs(low - high) <= Fraction(1, 100) or high > low else 1


def validate(plans: Sequence[Any], allow: Optional[str], workers: int) -> Json:
    """Both factors, the marginal arm, on the validation sets."""
    arms = (learner(1), learner(19))
    blocks: Dict[str, Json] = {}
    by_factor: Dict[str, List[Json]] = {a.name: [] for a in arms}
    starts: Dict[str, Injection] = {}
    for plan in plans:
        if isinstance(plan, DoorPlan):
            name, listed = plan.domain, list(door_injections(plan.domain, False))
            found = in_order(_door_task, door_tasks(plan, arms, allow, False), workers)
        else:
            name = "generated"
            listed = [i for k in plan.models for i in model_injections(k, allow, False)]
            found = in_order(_generated_task, generated_tasks(plan, arms, allow, False), workers)
        own = {i.start.id: i for i in listed}
        block = blocks[name] = raw_runs(found, listed, arms)
        rows = decoded(block)
        block["by factor"] = {a.name: f1((r for r in rows if r["arm"] == a.name), own)
                              for a in arms}
        prefix = f"{name}/"
        starts.update({prefix + k: v for k, v in own.items()})
        for r in rows:
            by_factor[r["arm"]].append({**r, "start": prefix + r["start"]})
    pooled = {name: f1(rows, starts) for name, rows in by_factor.items()}
    values = [None if pooled[a.name]["F1"] == "None" else Fraction(pooled[a.name]["F1"])
              for a in arms]
    return {"format": FORMAT, "sets": blocks, "all runs": pooled,
            "rule": "the higher F1 of exact precision and recall over all validation runs; 19 "
                    "when they are within 0.01 or when neither is defined",
            "factor": choose_factor(*values)}


# ── files, commits and refusals ─────────────────────────────────────────────────────────────
def dump(data: Json) -> str:
    """The text of a result file: one line per member, and one per row of a long list."""
    def value(x: Any, depth: int) -> str:
        short = json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if depth == 3 or len(short) <= 100 or not isinstance(x, (dict, list)):
            return short
        pad = " " * (depth + 1)
        if isinstance(x, dict):
            inner = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {value(v, depth + 1)}"
                     for k, v in sorted(x.items())]
            return "{\n" + ",\n".join(inner) + "\n" + " " * depth + "}"
        rows = [json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                for v in x]
        return "[\n" + ",\n".join(pad + r for r in rows) + "\n" + " " * depth + "]"
    return value(data, 0) + "\n"


def head_bytes(path: pathlib.Path) -> Optional[bytes]:
    """The content of a repository path in HEAD, None when it is not there."""
    found = subprocess.run(["git", "show", f"HEAD:{path.as_posix()}"], cwd=ROOT,
                           capture_output=True, check=False)
    return found.stdout if found.returncode == 0 else None


def committed(path: pathlib.Path) -> bytes:
    """The bytes of a path that is in HEAD and unchanged in the working tree."""
    head, here = head_bytes(path), ROOT / path
    if head is None:
        raise Refused(f"{path} is not committed")
    if not here.is_file() or here.read_bytes() != head:
        raise Refused(f"{path} differs from HEAD")
    return head


def module_hashes(source: Callable[[pathlib.Path], bytes]) -> Dict[str, str]:
    return {p: hashlib.sha256(source(pathlib.Path(p))).hexdigest() for p in FROZEN}


def _here(path: pathlib.Path) -> bytes:
    return (ROOT / path).read_bytes()


@dataclass(frozen=True)
class Place:
    """Where a command reads and writes: the results directory, or `--out`. `stand_in`: open
    development sets and no commit condition."""
    out: Optional[pathlib.Path]
    stand_in: bool = False

    def path(self, name: str) -> pathlib.Path:
        return self.out / name if self.out is not None else ROOT / RESULTS / name

    def write_new(self, name: str, data: Json) -> pathlib.Path:
        path = self.path(name)
        self.check_new(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump(data), encoding="utf-8")
        return path

    def check_new(self, name: str) -> None:
        if self.path(name).exists():
            raise Refused(f"{self.path(name)} exists: no result is written over")

    def read(self, name: str) -> Json:
        """A file of an earlier step: committed and unchanged, or the stand-in's own."""
        if self.stand_in:
            return json.loads(self.path(name).read_text(encoding="utf-8"))
        return json.loads(committed(RESULTS / name))


def opened_protocol(place: Place) -> Json:
    """The protocol a final step or an evaluation runs under; the closed sets open only behind this
    call."""
    protocol = place.read(PROTOCOL_FILE)
    if protocol["stand-in"] != place.stand_in:
        raise Refused("a stand-in protocol opens no final set, and the protocol no stand-in")
    if protocol["modules"] != module_hashes(_here):
        changed = [p for p, h in module_hashes(_here).items() if protocol["modules"].get(p) != h]
        raise Refused(f"changed since the protocol: {changed}")
    return protocol


def _token(plan_data: str, place: Place) -> Optional[str]:
    return None if place.stand_in or plan_data == D.DEVELOPMENT else plan_data


# ── the protocol ────────────────────────────────────────────────────────────────────────────
def plans(place: Place, reduce_baselines: bool, reduce_seeds: bool) -> Dict[str, Any]:
    if place.stand_in:
        return dict(STAND_IN)
    a = dataclasses.replace(FINAL_A, baseline_sizes=REDUCED_A) if reduce_baselines else FINAL_A
    return {"a": a, "b": dataclasses.replace(FINAL_B, seeds=5) if reduce_seeds else FINAL_B,
            "c": FINAL_C}


def _run_counts(chosen: Mapping[str, Any], starts: Mapping[str, Sequence[Json]]) -> Json:
    a, b, c = chosen["a"], chosen["b"], chosen["c"]
    one = len(starts["a"]) * len(a.train)
    base = one * len(a.baseline_sizes) * len(BASELINES)
    return {"a": one * len(a.sizes) + base,
            "b": len(starts["b"]) * b.seeds * len(b.sizes) * (1 + len(BASELINES)),
            "c": len(starts["c"]) * (len(c.loop_streams) * len(c.loop_sizes)
                                     + len(c.direct_streams) * len(c.direct_sizes))}


def _listed(plan: Any, place: Place) -> List[Json]:
    """The start documents of a plan, as the protocol and the raw files list them."""
    if isinstance(plan, DoorPlan):
        return [i.listed() for i in door_injections(plan.domain)]
    if isinstance(plan, ApplicabilityPlan):
        return [i.listed() for i in precondition_injections(plan.domain)]
    allow = _token(plan.data, place)
    return [i.listed() for k in plan.models for i in model_injections(k, allow)]


def protocol_of(factor: int, place: Place, reduce_baselines: bool, reduce_seeds: bool) -> Json:
    """What is fixed before the final draw. The documents of set B are generated here for their
    lists and hashes; no episode is."""
    chosen = plans(place, reduce_baselines, reduce_seeds)
    for plan in chosen.values():
        check_plan(plan)
    starts = {k: _listed(plan, place) for k, plan in chosen.items()}
    seeds = {f"{name}, {data}, {domain}": dataclasses.asdict(s)
             for name, table in (("loop", D.LOOP_SETS), ("direct", D.DIRECT_SETS))
             for (data, domain), s in table.items()}
    return {
        "format": FORMAT, "stand-in": place.stand_in, "factor": factor,
        "modules": module_hashes(_here),
        "plans": {k: json.loads(json.dumps(dataclasses.asdict(p))) for k, p in chosen.items()},
        "reductions": {REDUCE_A: reduce_baselines, REDUCE_B: reduce_seeds},
        "arms": [dataclasses.asdict(x) for x in (learner(factor), *BASELINES)],
        "patch limit": L.LIMIT, "files": sorted(RAW.values()), "starts": starts,
        "roles": {k: dict(sorted(Counter(s["role"] for s in v).items()))
                  for k, v in starts.items()},
        "runs": _run_counts(chosen, starts),
        "seeds": {"door": seeds, "stride": D.STREAM_STRIDE, "planner and explorer": D.SEED_OFFSET,
                  "generated": "first 8 bytes, big-endian, of sha256(t13|<set>|G<i>|<purpose>|<k>); "
                               "values k = 0, train k, test k = 0",
                  "steps an episode": D.MAX_STEPS, "attempts an episode": D.MAX_ATTEMPTS},
        "items": [{"name": i.name, "definition": i.text, "threshold": str(i.threshold),
                   "sense": i.sense, "sizes": list(i.sizes), "starts": list(i.roles)}
                  for i in E.ITEMS] + [
            {"name": "10", "definition": "loop streams: the removed precondition reads \"never "
             "reached\" or \"withheld\" and no accepted patch names it, by an operation on that "
             "precondition or by its literal as an atom on the skill's outcome node; gated over the "
             "removals that are no known case, with all removals beside them; accepted patches that "
             "write the literal anywhere else in the skill are reported and not gated", "threshold": "1", "sense": ">=",
             "sizes": list(chosen["c"].loop_sizes), "starts": [E.NEW]}],
        "bootstrap": {"resamples": E.RESAMPLES, "seed": E.SEED, "units": {
            "a": "stream", "b": "model", "c": "stream"}}}


# ── the commands ────────────────────────────────────────────────────────────────────────────
def arms_of(protocol: Json) -> Tuple[Arm, ...]:
    return tuple(Arm(**a) for a in protocol["arms"])


def _plans_of(protocol: Json, place: Place) -> Dict[str, Any]:
    reductions = protocol["reductions"]
    chosen = plans(place, reductions[REDUCE_A], reductions[REDUCE_B])
    if {k: json.loads(json.dumps(dataclasses.asdict(p))) for k, p in chosen.items()} \
            != protocol["plans"]:
        raise Refused("the plans are not the protocol's")
    return dict(chosen)


def final(which: str, place: Place, workers: int) -> pathlib.Path:
    """The raw outputs of a final set."""
    place.check_new(RAW[which])
    protocol = opened_protocol(place)
    plan, arms = _plans_of(protocol, place)[which], arms_of(protocol)
    if _listed(plan, place) != protocol["starts"][which]:
        raise Refused("the start documents are not the protocol's")
    if which == "c":
        raw = run_applicability(plan, arms[0], _token(plan.loop_data, place),
                                _token(plan.direct_data, place), workers)
    else:
        run = run_door if which == "a" else run_generated
        raw = run(plan, arms, _token(plan.data, place), workers)
    if len(raw["runs"]) != protocol["runs"][which]:
        raise Refused(f"{len(raw['runs'])} runs, the protocol says {protocol['runs'][which]}")
    return place.write_new(RAW[which], {"format": FORMAT, "set": which, "raw": raw})


def evaluation(which: str, place: Place, workers: int) -> pathlib.Path:
    """The evaluation block, added to the raw file. With `--out` the raw file is the regenerated one
    there, and its raw part must be the committed one."""
    protocol = opened_protocol(place)
    data = place.read(RAW[which])
    if place.out is not None:
        own = json.loads(place.path(RAW[which]).read_text(encoding="utf-8"))
        if own["raw"] != data["raw"]:
            raise Refused(f"{place.path(RAW[which])}: its raw part is not the committed one")
        data = own
    if "evaluation" in data:
        raise Refused(f"{RAW[which]} holds an evaluation: no result is written over")
    plan = _plans_of(protocol, place)[which]
    data["evaluation"] = (evaluate_c(data["raw"], plan) if which == "c" else evaluate_runs(
        data["raw"], plan, arms_of(protocol)[0].name, _token(plan.data, place), workers))
    path = place.path(RAW[which])
    path.write_text(dump(data), encoding="utf-8")
    return path


def gate(place: Place) -> Json:
    """The verdict of every item, from the three evaluated files, under the protocol."""
    opened_protocol(place)
    found = {}
    for which, name in RAW.items():
        data = place.read(name)
        if "evaluation" not in data:
            raise Refused(f"{name} is not evaluated")
        found[which.upper()] = data["evaluation"]
    return E.judge(found)


def search_counts() -> Json:
    """Candidates of the first sweep and distinct records at 100 and 500 episodes, for both door
    models and G0 to G39: a function of the documents and of the development data."""
    out: Json = {}
    for name in ("wedge", "jam", *(f"G{i}" for i in D.GENERATED_SETS[D.DEVELOPMENT])):
        door = name in t8_data.SETUPS
        document = base_document(name) if door else D.generated_model(int(name[1:])).document
        episodes = (_stream(D.DEVELOPMENT, name, 0, 500, None) if door
                    else _training(int(name[1:]), 0, 500, None))
        start = S.start_model(document)
        out[name] = {"candidates": sum(1 for _ in candidates(open_lineage(document))), **{
            str(n): {"distinct records": len((e := S.Evidence(start, episodes[:n])).records),
                     "steps": e.weight(e.steps)} for n in (100, 500)}}
    return out


def development(workers: int, a: DoorPlan = DEVELOPMENT_A, b: GeneratedPlan = DEVELOPMENT_B,
                c: ApplicabilityPlan = DEVELOPMENT_C, counts: bool = True) -> Json:
    """Every arm and both factors on development data, evaluated by the code of the final sets.
    The rows themselves are not kept."""
    arms = (learner(1), learner(19), *BASELINES)
    out: Json = {"format": FORMAT, "status": "development data: not evidence, not a gate result",
                 "plans": {k: json.loads(json.dumps(dataclasses.asdict(p)))
                           for k, p in (("a", a), ("b", b), ("c", c))}}
    if counts:
        out["search"] = search_counts()
    raws = {"a": run_door(a, arms, None, workers), "b": run_generated(b, arms, None, workers)}
    facts = {k: facts_of(raws[k], p, None, workers) for k, p in (("a", a), ("b", b))}
    kept: Dict[int, Json] = {}
    for factor in (1, 19):
        block = {}
        for name in raws:
            block[name] = evaluation_block(raws[name], facts[name], learner(factor).name)
            for key in ("facts", "fact classes", "fact columns"):
                del block[name][key]
        block["c"] = evaluate_c(run_applicability(c, learner(factor), None, None, workers), c)
        block["judged"] = E.judge({k.upper(): block[k] for k in "abc"})
        kept[factor] = block
    # what does not depend on the gated factor is stored once
    shared = ("curves", "start model", "to the oracle", "by start", "runs")
    out["by arm"] = {k: {s: kept[1][k][s] for s in shared} for k in "ab"}
    out["by factor"] = {str(f): {k: ({n: v for n, v in x.items() if n not in shared}
                                     if k in "ab" else x) for k, x in block.items()}
                        for f, block in kept.items()}
    return out


# ── the budget ──────────────────────────────────────────────────────────────────────────────
def _seconds(function: Callable[[], Any]) -> float:
    begin = time.perf_counter()
    function()
    return time.perf_counter() - begin


#: The workload of `--benchmark`: door and generated runs with every arm, reports, evaluation.
BENCHMARK = (DoorPlan(D.DEVELOPMENT, "wedge", (0, 1), (10,), 40, (20, 100), (100,)),
             GeneratedPlan(D.DEVELOPMENT, tuple(range(12, 28)), 1, (20, 100), 60))
BENCHMARK_COUNTS = (1, 4, 8, 12, 16, 23)
#: Speed-up by number of processes, as `--benchmark` measured it on the host of the phase (24
#: logical CPUs). Only the projected wall time of `--budget` reads it.
SPEED_UP = ((1, 1.0), (4, 3.5), (8, 5.6), (12, 7.1), (16, 7.9), (23, 9.5))


def speed_up(workers: int) -> float:
    """Between two measured counts by a straight line, above the largest that of the largest."""
    for (a, x), (b, y) in zip(SPEED_UP, SPEED_UP[1:]):
        if a <= workers <= b:
            return x + (y - x) * (workers - a) / (b - a)
    return SPEED_UP[-1][1]


def benchmark_once(workers: int) -> Tuple[str, Json]:
    """The workload in this process tree: the text of its result and what it used."""
    arms = (learner(19), *BASELINES)
    door, generated = BENCHMARK
    begin = time.perf_counter()
    out = {}
    for name, plan, run in (("a", door, run_door), ("b", generated, run_generated)):
        raw = run(plan, arms, None, workers)
        out[name] = {"raw": raw, "evaluation": evaluate_runs(raw, plan, arms[0].name, None,
                                                             workers)}
    text = dump(out)
    own, children = (resource.getrusage(x) for x in (resource.RUSAGE_SELF,
                                                     resource.RUSAGE_CHILDREN))
    return text, {"workers": workers, "wall": time.perf_counter() - begin,
                  "cpu": sum(x.ru_utime + x.ru_stime for x in (own, children)),
                  "longest task": USAGE.longest, "peak": USAGE.peak,
                  "together": USAGE.together + (own.ru_maxrss / 1024 if workers > 1 else 0.0)}


def benchmark(counts: Sequence[int], show: Callable[[str], None] = print) -> None:
    """Each count in a fresh interpreter, one after the other; the outputs compared as bytes."""
    rows, digests = [], []
    for n in counts:
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, "-B", "-m", "tests.t13_runs", "--benchmark",
                            "--workers", str(n), "--out", work], cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
            out = pathlib.Path(work)
            digests.append(hashlib.sha256((out / "result.json").read_bytes()).hexdigest())
            rows.append(json.loads((out / "used.json").read_text(encoding="utf-8")))
        r, first = rows[-1], rows[0]
        show(f"{n:3} processes: wall {r['wall']:7.1f} s, CPU {r['cpu']:7.1f} s, speed-up "
             f"{first['wall'] / r['wall']:5.2f} over {counts[0]}, longest task "
             f"{r['longest task']:.1f} s, peak of a process {r['peak']:.0f} MB, of all together at "
             f"most {r['together']:.0f} MB, result sha256 {digests[-1][:16]}")
    if len(set(digests)) != 1:
        raise RuntimeError("the results differ between the numbers of processes")
    show(f"{len(counts)} results, byte-identical: sha256 {digests[0]}")


def budget(workers: int, show: Callable[[str], None] = print) -> Json:
    """Seconds a run on development data (one process), times the registered run counts, in hours of
    one core: the measure the limits of the ADR are stated in. Beside it the projected wall time
    with `workers` processes, by the measured speed-up. Set B's number of starts is taken from G0 to
    G39: the final documents are not opened."""
    arms = (learner(1), learner(19), *BASELINES)

    def measure(kind: str, listed: Sequence[Injection], episodes: Sequence[Episode],
                sizes: Sequence[int], times: Dict[Tuple[str, str, int], List[float]]) -> None:
        start = S.start_model(listed[0].document)
        for n in sizes:
            evidence = S.Evidence(start, episodes[:n])
            for i in listed:
                for arm in arms:
                    t = _seconds(lambda: L.learn(  # noqa: B023
                        i.document, evidence, "x", factor=arm.factor, selection=arm.selection))
                    times.setdefault((kind, arm.name, n), []).append(t)
                run = L.learn(i.document, evidence, "x", factor=19)
                times.setdefault((kind, "report", n), []).append(
                    _seconds(lambda: L.report(run.start, evidence, run.lineage)))  # noqa: B023
    times: Dict[Tuple[str, str, int], List[float]] = {}
    for d in (0, 1):
        measure("door", door_injections("wedge")[::6], _stream(D.DEVELOPMENT, "wedge", d, 500, None),
                SIZES_A, times)
    models = list(D.GENERATED_SETS[D.DEVELOPMENT])
    for i in models[::4]:
        measure("generated", model_injections(i, None), _training(i, 0, 500, None),
                FINAL_B.sizes, times)
    mean = {k: sum(v) / len(v) for k, v in times.items()}
    show("seconds a run, mean of the sample (Wedge: 4 starts, 2 streams; generated: 10 models)")
    for kind, sizes in (("door", SIZES_A), ("generated", FINAL_B.sizes)):
        for name in (*(a.name for a in arms), "report"):
            show(f"  {kind:10} {name:26} " + " ".join(f"{n}: {mean[kind, name, n]:.3f}"
                                                       for n in sizes))
    a_starts = len(door_injections("wedge"))
    b_starts = sum(len(model_injections(i, None)) for i in models) / len(models)
    v_starts = sum(len(model_injections(i, None, False)) for i in models) / len(models)
    small = (dataclasses.replace(STAND_IN["a"], train=(0,), test=(10,), sizes=(100, 500),
                                 baseline_sizes=()), STAND_IN["b"])
    judged = {}                                    # seconds of the evaluation, a run
    for kind, plan, run_set in (("door", small[0], run_door), ("generated", small[1],
                                                               run_generated)):
        raw = run_set(plan, arms[1:2], None, 1)
        judged[kind] = _seconds(lambda: facts_of(raw, plan, None, 1)) / len(raw["runs"])  # noqa: B023
    # set C whole, with the collection of its streams: one stream of each source at its sizes
    _stream.cache_clear()
    c_loop, c_direct = (_seconds(lambda: _applicability_task(  # noqa: B023
        (dataclasses.replace(DEVELOPMENT_C, loop_sizes=FINAL_C.loop_sizes,
                             direct_sizes=FINAL_C.direct_sizes), learner(19), source, 3, None,
         None))) for source in ("loop", "direct"))
    show(f"  evaluation, seconds a run: door {judged['door']:.3f}, generated "
         f"{judged['generated']:.3f}; set C, seconds a stream with its collection: loop "
         f"{c_loop:.1f}, direct {c_direct:.1f}")
    searches = {"A": a_starts * 20 * len(SIZES_A) * 3, "B": b_starts * 40 * 10 * 3 * 3}
    out: Json = {}
    for name in (arms[0].name, arms[1].name):
        own = {
            "validation": 2 * len(door_injections("jam", False)) * 10
            * (mean["door", name, 100] + mean["door", "report", 100])
            + 2 * v_starts * 20 * 5 * (mean["generated", name, 100]
                                       + mean["generated", "report", 100]),
            "A": a_starts * 20 * sum(mean["door", x, n] for n in SIZES_A
                                     for x in (name, "report", *(b.name for b in BASELINES)))
            + searches["A"] * judged["door"],
            "A, reduced baselines": a_starts * 20 * (
                sum(mean["door", x, n] for n in SIZES_A for x in (name, "report"))
                + sum(mean["door", b.name, n] for n in REDUCED_A for b in BASELINES))
            + a_starts * 20 * (len(SIZES_A) + 2 * len(REDUCED_A)) * judged["door"],
            "B": b_starts * 40 * 10 * sum(
                mean["generated", x, n] for n in FINAL_B.sizes
                for x in (name, "report", *(b.name for b in BASELINES)))
            + searches["B"] * judged["generated"],
            "C": len(FINAL_C.loop_streams) * c_loop + len(FINAL_C.direct_streams) * c_direct}
        own["B, reduced seeds"] = own["B"] / 2
        own["one pass"] = own["validation"] + own["A"] + own["B"] + own["C"]
        own["three passes"] = 3 * own["one pass"]
        out[name] = own
        show(f"{name} (about {b_starts:.1f} starts a model on B): hours of one core, and of wall "
             f"time with {workers} processes at the measured speed-up of {speed_up(workers):.1f}")
        for key, seconds in own.items():
            show(f"  {key:24} {seconds / 3600:8.2f} {seconds / 3600 / speed_up(workers):8.2f}")
        for key, limit in (("one pass", 24), ("three passes", 72)):
            show(f"  {key}: {'within' if own[key] <= limit * 3600 else 'ABOVE'} the limit of "
                 f"{limit} hours of one core")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t13_runs")
    step = parser.add_mutually_exclusive_group(required=True)
    for name in ("benchmark", "budget", "development", "validation", "protocol", "final-a", "final-b", "final-c",
                 "evaluate-a", "evaluate-b", "evaluate-c", "gate"):
        step.add_argument(f"--{name}", dest="step", action="store_const", const=name)
    parser.add_argument("--workers", default="auto", help="a number of processes, or auto")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--stand-in", action="store_true")
    parser.add_argument("--reduce-baselines", action="store_true")
    parser.add_argument("--reduce-seeds", action="store_true")
    args = parser.parse_args(argv)
    place = Place(args.out, args.stand_in)
    if args.workers != "auto" and not (args.workers.isdecimal() and int(args.workers)):
        parser.error("--workers is a positive number or auto")
    if args.stand_in and (args.out is None or args.step in ("benchmark", "budget", "development",
                                                            "validation")):
        parser.error("--stand-in needs --out and a protocol, final, evaluation or gate step")
    if (args.reduce_baselines or args.reduce_seeds) and args.step != "protocol":
        parser.error("the reductions are options of --protocol")
    workers, why = workers_of(args.workers)
    print(f"{workers} process(es), {why}")
    begin = time.perf_counter()
    try:
        path = _command(args.step, place, args, workers)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"{path or args.step}: {time.perf_counter() - begin:.0f} s with {workers} process(es); "
          f"{USAGE.text()}")
    return 0


def _command(step: str, place: Place, args: argparse.Namespace, workers: int
             ) -> Optional[pathlib.Path]:
    if step == "budget":
        budget(workers)
        return None
    if step == "benchmark":
        if args.workers == "auto":
            most = len(os.sched_getaffinity(0))
            benchmark([n for n in BENCHMARK_COUNTS if n <= most])
        else:
            text, used = benchmark_once(workers)
            if place.out is not None:
                place.out.joinpath("result.json").write_text(text, encoding="utf-8")
                place.out.joinpath("used.json").write_text(json.dumps(used), encoding="utf-8")
            print(used)
        return None
    if step == "gate":
        print(json.dumps(gate(place), indent=1))
        return None
    if step == "development":
        place.check_new(DEVELOPMENT_FILE)
        return place.write_new(DEVELOPMENT_FILE, development(workers))
    if step == "validation":
        place.check_new(VALIDATION_FILE)
        modules = module_hashes(committed)
        data = validate((VALIDATION_JAM, VALIDATION_B), D.VALIDATION, workers)
        return place.write_new(VALIDATION_FILE, {**data, "modules": modules})
    if step == "protocol":
        place.check_new(PROTOCOL_FILE)
        factor = 19
        if not place.stand_in:
            validation = place.read(VALIDATION_FILE)
            if validation["modules"] != module_hashes(committed):
                raise Refused("a frozen module changed after the validation run")
            factor = validation["factor"]
        return place.write_new(PROTOCOL_FILE, protocol_of(factor, place, args.reduce_baselines,
                                                          args.reduce_seeds))
    kind, which = step.split("-")
    return (final if kind == "final" else evaluation)(which, place, workers)


if __name__ == "__main__":
    sys.exit(main())
