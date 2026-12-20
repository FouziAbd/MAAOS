"""Phase T10 harness: start models and repair runs (not a test module).

ADR `docs/decisions/T10_REPAIR.md`, decisions 1, 2, 5, 6, 8 and 10. Standard library, `pomdp`,
`shared` and `tests.*`; no dspy (the live writers come from `tests.t9_live`, imported only on
the live path).

    SETUPS          "jam_incomplete" (CoopGrid-Jam-PO r2, development) and "wedge_incomplete"
                    (CoopGrid-Wedge-PO, test): T9's setups with the incomplete descriptions, and
                    their data (evidence, held-out, pool)
    PLANS           the rows of each run: START rows (`pomdp.generation.generate` with T9's
                    request on the incomplete description, stored as T9 stores a run) and REPAIR
                    rows (a start row or the fixed control, a model, an arm, samples)
    control_document()
                    the fixed wrong model of decision 2 (the no-wedge model)
    run_plan(...)   every row of a prepared run; a stored call is never asked again
    summary(...)    `repair.json`: a pure function of the stored calls

Storage, `docs/thesis/results/t10/replies/<run>/`:

    manifest.json                     the plan, the setup, the prompt hashes (the T9 prompt, the
                                      repair prompt fixtures per arm), the data hashes, the
                                      source hashes, the options, the constants and the data
                                      definition (`--prepare`; every key is checked by
                                      `check_prepared` except `date` and `package_versions`)
    request.json                      T9's write request of the start rows (T9's format)
    versions.json                     dspy's and Ollama's versions, one entry per --live
    <start row slug>/sNN.json         a start sample, exactly as `tests.t9_generation` stores it
    messages.json                     the start rows' messages (T9's store)
    repair/<start>/<arm>/sNN.json     a repair sample: every call in order (`CallRecord`), with
                                      `messages_sha256`; `complete` once the loop has ended
    repair/messages/<sha>.json        the messages of a repair call, one file per distinct list
    repair/transport_failures.json    repair calls whose every attempt failed
    repair.json                       the summary (`--replay`)

Every file the harness writes is written atomically (`write_atomic`); the start rows' files are
written by `tests.t9_generation.run_live` as T9 writes them. `--max-calls` counts LM requests
(every attempt, transport retries included).

Command line:

    python -B -m tests.t10_repair --prepare t10dev1
    MAAOS_LIVE_LM=1 python -B -m tests.t10_repair --live t10dev1 [--rows ROW ...] [--max-calls N]
    python -B -m tests.t10_repair --replay t10dev1        recomputes and writes repair.json
    python -B -m tests.t10_repair --summary t10dev1       prints the stored repair.json
    python -B -m tests.t10_repair --guard-reading RUN [--out FILE]
                    offline, no call: every stored answer the run's checks accepted, checked by
                    the precondition guard of prompt v3 against the model it was applied to
                    (ADR T10, Amendment 6, points 3 and 6); writes only FILE when given

`--max-calls` defaults to `MAX_CALLS` per invocation; a plan with a budget of the whole run
(`RunPlan.max_calls`; `t10test2`: 400 requests, Amendment 6) gives each invocation what is left
of it after the stored requests, and `--max-calls` may only lower that.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import functools
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pomdp import compile_tables
from pomdp import repair as rp
from pomdp.fit import Episode, FitResult, fit_parameters
from pomdp.generation import (
    INSTRUCTIONS,
    PLACEHOLDER_PROVENANCE,
    PLACEHOLDER_VERSION,
    Generation,
    Stamp,
    UnrecordedRequestError,
    accept,
    extract,
    generate,
    model_slug,
    prompt_hash,
    render,
)
from pomdp.ground import literal_text
from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion
from tests import fixture_ir_coopgrid_jam_po as jam_fixture
from tests import fixture_ir_coopgrid_wedge_po as wedge_fixture
from tests import t5_artifacts, t8_data
from tests import t9_generation as t9g
from tests.t9_live import TRANSPORT_RETRIES, CallRecord, TransportError

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t10"
STIMULI = RESULTS / "stimuli"
REPLIES = RESULTS / "replies"
SUMMARY = "repair.json"
FORMAT = "maaos-t10-repair/1"
GATED = "gemma4:31b-cloud"
STRONGER = "kimi-k3:cloud"
CONTROL = "control"
#: The default budget of LM requests (attempts, transport retries included) per invocation.
MAX_CALLS = 600
#: A start sample needs at most this many calls (one write, one revise).
START_CALLS = 2
#: The LM requests one call may make (the first attempt and the transport retries). The budget
#: counts requests: a call is started only when this many are left, then the attempts it made
#: are charged (`Budget.reserve`, `Budget.charge`).
REQUESTS_PER_CALL = 1 + TRANSPORT_RETRIES


def write_atomic(path: pathlib.Path, text: str) -> None:
    """Write `text` to `path` through a temporary file in the same directory and `os.replace`:
    a reader (or a crash) sees the old file or the new one, never a torn one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


# ── the fixed wrong model (ADR T10, decision 2) ─────────────────────────────────────────────
def _written(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
    from tests.t9_curves import written
    return written(domain, problem)


def _skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _mentions(case: Dict[str, Any], name: str) -> bool:
    return any(a.get("literal", {}).get("name") == name for a in case["when"])


def control_document() -> Dict[str, Any]:
    """The hand-written wedge structure as the incomplete description states it: CooperateOpen
    without the `wedge` outcome (its jammed case deterministic `stuck`), ClearJam with one
    jammed case and `freed` deleting only `jammed`, four parameters. Its `model_version` and
    `provenance` are the interface's placeholders, as in an LLM-written start model (the true
    model's would name it in CURRENT MODEL)."""
    d = _written(wedge_fixture.DOMAIN, wedge_fixture.PROBLEM)
    d["domain"]["model_version"] = PLACEHOLDER_VERSION
    d["domain"]["provenance"] = dict(PLACEHOLDER_PROVENANCE)
    co = _skill(d, "CooperateOpen")
    co["outcomes"] = [o for o in co["outcomes"] if o["label"] != "wedge"]
    co["outcome_cases"][0]["distribution"] = {"deterministic": "stuck"}
    cj = _skill(d, "ClearJam")
    for o in cj["outcomes"]:
        if o["label"] == "freed":
            o["effects"] = [e for e in o["effects"] if e["predicate"]["name"] == "jammed"]
    cj["outcome_cases"] = [c for c in cj["outcome_cases"] if not _mentions(c, "wedged")]
    d["domain"]["parameters"] = [q for q in d["domain"]["parameters"]
                                 if q["name"] != "wedged_shake_success"]
    return d


def control_stamp(label: str) -> Stamp:
    return Stamp(ModelVersion(0, f"{label}-control"),
                 "the fixed wrong model (ADR T10, decision 2)")


def start_stamp(label: str, start: str) -> Stamp:
    """The stamp of a fixed start model named `start` (`RepairSetup.starts`)."""
    return Stamp(ModelVersion(0, f"{label}-{start}"), f"the fixed start model {start}")


def fixed_start(setup: "RepairSetup", start: str) -> Optional[Dict[str, Any]]:
    """The fixed start document named `start` (`RepairSetup.starts`), or None."""
    if start == CONTROL or setup.starts is None:
        return None
    return setup.starts().get(start)


def jam_reference_document() -> Dict[str, Any]:
    """The development domain's fixed reference model, used only for the manifest's prompt
    fixtures (no run repairs it): CoopGrid-Jam-PO r2's true structure with what the incomplete
    jam description omits removed, i.e. ClearJam never frees the door. ClearJam keeps one
    outcome, `unchanged` (no effect; the single-outcome form, so no `outcome_cases`, and
    `outcome_label` names it), the parameter `shake_success` is dropped (three parameters
    left), the rattle observation is kept; `model_version` and `provenance` are the interface's
    placeholders."""
    d = _written(t5_artifacts.true_model_r2(), jam_fixture.PROBLEM)
    d["domain"]["model_version"] = PLACEHOLDER_VERSION
    d["domain"]["provenance"] = dict(PLACEHOLDER_PROVENANCE)
    cj = _skill(d, "ClearJam")
    cj["outcomes"] = [o for o in cj["outcomes"] if o["label"] == "unchanged"]
    cj["outcome_label"] = "unchanged"
    del cj["outcome_cases"]
    d["domain"]["parameters"] = [q for q in d["domain"]["parameters"]
                                 if q["name"] != "shake_success"]
    return d


def one_shake_document() -> Dict[str, Any]:
    """T9's stand-in `one_shake` (`tests.t9_curves.stand_in_documents`): no unexplained
    transition on the wedge data, one flagged split; the manifest's kind-2 prompt fixture."""
    from tests.t9_curves import stand_in_documents
    return stand_in_documents()["one_shake"]


# ── the setups ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Data:
    evidence: Tuple[Episode, ...]
    held_out: Tuple[Episode, ...]
    pool: Tuple[Episode, ...]


def _jam_data() -> Data:
    (_, s0), (_, s1) = t9g._data("jam")
    return Data(tuple(s0[:100]), tuple(s0[100:]) + tuple(s1), tuple(s0) + tuple(s1))


def _wedge_data() -> Data:
    from tests import t9_curves
    streams = t9_curves.streams()
    return Data(tuple(t8_data.stream(0, 100)), tuple(e for s in streams[1:] for e in s),
                t9_curves.pool(streams))


#: The data definitions written into the manifest.
DATA_TEXT = {
    "jam_incomplete": {
        "evidence": "T9 pilot data (CoopGrid-Jam-PO stage A, streams 0-1, first 200 "
                    "episodes each): stream 0 episodes 0-99",
        "held_out": "stream 0 episodes 100-199 and stream 1 episodes 0-199 (300)",
        "pool": "both streams, 400 episodes"},
    "wedge_incomplete": {
        "evidence": "T8 stage-A stream 0, episodes 0-99",
        "held_out": "T8 stage-A streams 1-19, episodes 0-499 (9,500)",
        "pool": "T8 stage-A streams 0-19, episodes 0-499 (10,000)"},
}


@dataclass(frozen=True)
class RepairSetup:
    """A T9 generation setup on an incomplete description, and its data."""
    generation: t9g.GenerationSetup
    data: Callable[[], Data]
    control: Optional[Callable[[], Dict[str, Any]]] = None
    #: The fixed reference model of the manifest's prompt fixtures (kind-1 evidence).
    reference: Optional[Callable[[], Dict[str, Any]]] = None
    #: A model with kind-2 evidence on the setup's evidence episodes (a prompt fixture).
    split_reference: Optional[Callable[[], Dict[str, Any]]] = None
    #: Fixed start models by start name, each repaired as the control is (ADR T11, decision 3:
    #: the injections). None for every T10 setup; when set, the manifest pins each document a
    #: row starts from and each row's first request (`start_pins`).
    starts: Optional[Callable[[], Mapping[str, Dict[str, Any]]]] = None

    @property
    def name(self) -> str:
        return self.generation.name

    @property
    def label(self) -> str:
        return self.generation.label

    def true_domain(self) -> DomainIR:
        return self.generation.domain()

    @property
    def problem(self) -> ProblemIR:
        return self.generation.problem

    def interface(self) -> Dict[str, Any]:
        return self.generation.interface()


SETUPS: Dict[str, RepairSetup] = {
    "jam_incomplete": RepairSetup(
        t9g.GenerationSetup("jam_incomplete", "coopgrid-jam-po-inc", t5_artifacts.true_model_r2,
                            jam_fixture.PROBLEM, STIMULI / "description_jam_r2_incomplete.md",
                            False),
        functools.lru_cache(maxsize=None)(_jam_data), reference=jam_reference_document),
    "wedge_incomplete": RepairSetup(
        t9g.GenerationSetup("wedge_incomplete", "coopgrid-wedge-po-inc",
                            lambda: wedge_fixture.DOMAIN, wedge_fixture.PROBLEM,
                            STIMULI / "description_wedge_incomplete.md", True),
        functools.lru_cache(maxsize=None)(_wedge_data), control_document,
        reference=control_document, split_reference=one_shake_document),
}


# ── the plans ───────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StartRow:
    """Start models written by `model` on the setup's request (T9's options)."""
    row: str
    model: str
    samples: Tuple[int, ...]
    role: str
    temperature: float = 0.7

    @property
    def name(self) -> str:
        return self.row

    def canonical(self) -> Dict[str, Any]:
        return {"kind": "start", "row": self.row, "model": self.model,
                "samples": list(self.samples), "temperature": self.temperature,
                "role": self.role}


@dataclass(frozen=True)
class RepairRow:
    """Repairs of the start models of `start` (a start row, or `CONTROL`) in one arm."""
    start: str
    model: str
    arm: str
    samples: Tuple[int, ...]
    role: str
    temperature: float = 0.7

    @property
    def name(self) -> str:
        return f"{self.start}/{self.arm}"

    def canonical(self) -> Dict[str, Any]:
        return {"kind": "repair", "start": self.start, "model": self.model, "arm": self.arm,
                "samples": list(self.samples), "temperature": self.temperature,
                "role": self.role}


Row = Union[StartRow, RepairRow]


@dataclass(frozen=True)
class RunPlan:
    """A run: its setup, its rows and its prompt version (`pomdp.repair.PROMPTS`). The manifest
    records the version as `prompt`, except for v1: `t10dev1` was prepared before prompt
    versions existed, and a manifest without `prompt` is v1. `max_calls`: the budget of LM
    requests of the whole run, resumptions included, when the plan fixes one (None: `MAX_CALLS`
    per invocation)."""
    setup: str
    rows: Tuple[Row, ...]
    prompt: str = rp.LATEST_PROMPT
    max_calls: Optional[int] = None

    def canonical(self) -> Dict[str, Any]:
        return {"setup": self.setup, "rows": [r.canonical() for r in self.rows]}

    @property
    def start_rows(self) -> Tuple[StartRow, ...]:
        return tuple(r for r in self.rows if isinstance(r, StartRow))


def _arms(start: str, model: str, samples: Tuple[int, ...], role: str) -> Tuple[RepairRow, ...]:
    return tuple(RepairRow(start, model, arm, samples, role) for arm in rp.ARMS)


_DEV = tuple(range(1, 11))
_TEST = tuple(range(1, 21))
#: ADR T10, Amendment 6: the second test run asks samples no run has asked.
_TEST2 = tuple(range(21, 41))
PLANS: Dict[str, RunPlan] = {
    "t10dev1": RunPlan("jam_incomplete", (
        StartRow(GATED, GATED, _DEV, "development start models"),
        *_arms(GATED, GATED, _DEV, "development repair"),
    ), prompt="v1"),
    # ADR T10, Amendment 1: the first wording change (prompt version v2), same rows.
    "t10dev2": RunPlan("jam_incomplete", (
        StartRow(GATED, GATED, _DEV, "development start models"),
        *_arms(GATED, GATED, _DEV, "development repair"),
    ), prompt="v2"),
    "t10test1": RunPlan("wedge_incomplete", (
        StartRow(GATED, GATED, _TEST, "gated start models"),
        StartRow(STRONGER, STRONGER, _TEST, "stronger start models; reported"),
        *_arms(GATED, GATED, _TEST, "gated repair"),
        *_arms(STRONGER, STRONGER, _TEST, "stronger repair; reported"),
        *_arms(CONTROL, GATED, _TEST, "control: the fixed wrong model; reported"),
    ), prompt="v2"),
    # ADR T10, Amendment 6: the precondition guard (prompt v3), the gated model only, samples
    # 21-40, a budget of 400 requests.
    "t10test2": RunPlan("wedge_incomplete", (
        StartRow(GATED, GATED, _TEST2, "gated start models; second test run"),
        *_arms(GATED, GATED, _TEST2, "gated repair; second test run"),
    ), prompt="v3", max_calls=400),
}


def plan_budget(plan: RunPlan, asked: Optional[int] = None, stored: int = 0) -> int:
    """The LM requests one invocation may make. A plan without a budget: `asked`
    (`--max-calls`) or `MAX_CALLS`, per invocation as before. A plan with one
    (`RunPlan.max_calls`, a budget of the whole run, Amendment 6 point 4): what is left of it
    after the `stored` requests of earlier invocations, and `asked` may only lower that."""
    if plan.max_calls is None:
        return MAX_CALLS if asked is None else asked
    left = max(0, plan.max_calls - stored)
    return left if asked is None else min(asked, left)


def plan_of(run: str) -> RunPlan:
    if run not in PLANS:
        raise SystemExit(f"{run!r} has no plan; the runs are {sorted(PLANS)}")
    return PLANS[run]


# ── the manifest ────────────────────────────────────────────────────────────────────────────
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump(data: Any) -> str:
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def row_options(row: Row) -> Dict[str, Any]:
    """The LM options of a row: T9's (generation layout for a start row, the repair layout for
    a repair row)."""
    from tests import t9_live
    if isinstance(row, StartRow):
        return t9_live.options(temperature=row.temperature)
    return t9_live.repair_options(temperature=row.temperature)


#: The sources whose text shapes a repair request, its evidence or its verdict.
SOURCES = ("pomdp/repair.py", "pomdp/generation.py", "pomdp/fit.py")
#: Keys of the manifest written by --prepare and never compared (recorded, not checked).
UNCHECKED = ("date", "package_versions")
#: The distributions whose versions --prepare records when installed (read with
#: importlib.metadata; dspy is not imported). Ollama's version is in versions.json (--live).
PACKAGES = ("dspy", "litellm")

#: The fixed inputs of the prompt fixtures: a previous answer and two problems (the revise
#: request), and a two-entry history, one committed with numbers and one invalid (the
#: second-round request).
FIXTURE_ANSWER = '{"diagnosis": ["fixture"], "patch": [{"op": "fixture"}]}'
FIXTURE_PROBLEMS = ("operation 1: unknown op 'fixture'",
                    "the diagnosis names no transition of the evidence")
FIXTURE_HISTORY = (
    rp.HistoryEntry(1, ("The fixture's first diagnosis.",), rp.COMMITTED,
                    rp.Numbers(3, 0, -120.5, -100.25, 2.5)),
    rp.HistoryEntry(2, ("The fixture's second diagnosis.",), rp.INVALID, None),
)
#: Prompt version v2's history fixture: committed, rolled back (both with the operation
#: summary), invalid and empty, so that every v2 wording is pinned.
FIXTURE_HISTORY_V2 = (
    rp.HistoryEntry(1, ("The fixture's first diagnosis.",), rp.COMMITTED,
                    rp.Numbers(3, 0, -120.5, -100.25, 2.5), ("ClearJam",), ("fixture_p",), ()),
    rp.HistoryEntry(2, ("The fixture's second diagnosis.",), rp.ROLLED_BACK,
                    rp.Numbers(0, 4, -100.25, -130.75, 0.0),
                    ("Goto", rp.HIDDEN_PRIOR_PART), (), ("fixture_p",)),
    rp.HistoryEntry(3, ("The fixture's third diagnosis.",), rp.INVALID, None),
    rp.HistoryEntry(4, (), rp.EMPTY, None),
)


def _state_text(state: Any) -> List[str]:
    return sorted(literal_text(lit) for lit in state)


def episodes_canonical(episodes: Sequence[Episode]) -> List[Dict[str, Any]]:
    """Episodes as JSON: the initial state and, per transition, the pre-state, the action, the
    post-state and the observation (states as sorted literal texts)."""
    return [{"initial": _state_text(e.initial),
             "transitions": [[_state_text(t.pre), t.action, _state_text(t.post), t.observation]
                             for t in e.transitions]} for e in episodes]


#: Per `Data` object (held here, so that its id is not reused): its hashes, and the fitted
#: evidence of each fixture model (`FitResult`, `Evidence` and the accepted IR; never a text).
_DATA_HASHES: Dict[int, Tuple[Data, Dict[str, str]]] = {}
_FIXTURE_INPUTS: Dict[Tuple[int, str], Tuple[Data, Tuple[Any, ...]]] = {}


def data_hashes(data: Data) -> Dict[str, str]:
    """sha256 of the canonical JSON of the evidence, held-out and pool episodes."""
    hit = _DATA_HASHES.get(id(data))
    if hit is None or hit[0] is not data:
        hashes = {part: _sha(json.dumps(episodes_canonical(getattr(data, part)),
                                        separators=(",", ":")))
                  for part in ("evidence", "held_out", "pool")}
        hit = _DATA_HASHES[id(data)] = (data, hashes)
    return dict(hit[1])


def source_hashes() -> Dict[str, str]:
    """sha256 of the text of each of `SOURCES`."""
    return {name: _sha((REPO / name).read_text(encoding="utf-8")) for name in SOURCES}


def package_versions() -> Dict[str, Optional[str]]:
    """The installed versions of `PACKAGES` (None when one is not installed)."""
    out: Dict[str, Optional[str]] = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _fixture_inputs(setup: RepairSetup, document: Dict[str, Any], data: Data
                    ) -> Tuple[FitResult, rp.Evidence]:
    """The fit and the evidence of a fixture model on the evidence episodes, as the loop's
    first round builds them (cached per data object and document)."""
    key = (id(data), _sha(render(document)))
    hit = _FIXTURE_INPUTS.get(key)
    if hit is None or hit[0] is not data:
        domain, problem = accept(document, control_stamp(setup.label))
        fit = fit_parameters(domain, problem, data.evidence,
                             version=ModelVersion(1, f"{setup.label}-fit"))
        evidence = rp.evidence_for(domain, problem, data.evidence)
        hit = _FIXTURE_INPUTS[key] = (data, (fit, evidence))
    fit, evidence = hit[1]
    if evidence is None:
        raise ValueError(f"{setup.name}: a prompt fixture model has no evidence")
    return fit, evidence


def _messages_sha(request: rp.AnyRepairRequest) -> str:
    return _sha(json.dumps(rp.repair_messages_of(request), sort_keys=True))


def prompt_fixtures(setup: RepairSetup, prompt: str) -> Dict[str, Dict[str, str]]:
    """Per arm, the sha256 of `repair_messages_of` of fixed requests built as the loop builds
    them (every part looked up in `pomdp.repair` at call time, nothing memoized as text):

        request       round 1 on the setup's reference model (kind-1 evidence)
        revise        its revise request, FIXTURE_ANSWER and FIXTURE_PROBLEMS
        second_round  round 1's parts with FIXTURE_HISTORY (v2: FIXTURE_HISTORY_V2)
        split         (when the setup has one) round 1 on the split reference (kind 2)

    The instructions and the history text are the prompt version's.
    """
    history = FIXTURE_HISTORY if prompt == "v1" else FIXTURE_HISTORY_V2
    if setup.reference is None:
        raise ValueError(f"{setup.name} has no reference model")
    data = setup.data()
    interface = render(setup.interface())
    models: List[Tuple[str, Dict[str, Any], str]] = [
        ("request", setup.reference(), rp.IMPOSSIBLE_STEPS)]
    if setup.split_reference is not None:
        models.append(("split", setup.split_reference(), rp.SPLIT))
    out: Dict[str, Dict[str, str]] = {arm: {} for arm in rp.ARMS}
    for name, document, kind in models:
        fit, evidence = _fixture_inputs(setup, document, data)
        if evidence.kind != kind:
            raise ValueError(f"{setup.name}: the {name} fixture has evidence {evidence.kind}, "
                             f"not {kind}")
        for arm in rp.ARMS:
            parts = (rp.prompt_instructions(prompt), interface, render(document), arm,
                     rp.render_evidence(evidence, arm), rp.fit_report_text(fit))
            first = rp.RepairRequest(*parts, rp.prompt_history_text(prompt, []))
            out[arm][name] = _messages_sha(first)
            if name != "request":
                continue
            revise = rp.RepairReviseRequest(first, FIXTURE_ANSWER,
                                            rp.repair_feedback_text(list(FIXTURE_PROBLEMS)))
            out[arm]["revise"] = _messages_sha(revise)
            out[arm]["second_round"] = _messages_sha(
                rp.RepairRequest(*parts, rp.prompt_history_text(prompt, list(history))))
    return out


def manifest_of(run: str, plan: RunPlan, setup: RepairSetup) -> Dict[str, Any]:
    """The manifest the code prepares now (no date, no package versions)."""
    request = setup.generation.request()
    out: Dict[str, Any] = {
        "format": FORMAT, "run": run, "setup": setup.name,
        # T9's `run_live` reads these two keys on resume.
        "domain": setup.name, "models": [r.row for r in plan.start_rows],
        "domain_label": setup.label,
        "plan": plan.canonical(),
        "hashes": {
            "description": _sha(setup.generation.description()),
            "repair_instructions": _sha(rp.prompt_instructions(plan.prompt)),
            "t9_instructions": _sha(INSTRUCTIONS),
            "t9_example_interface": _sha(request.example_interface),
            "t9_example_model": _sha(request.example_model),
            "interface": _sha(request.interface),
            "t9_prompt": prompt_hash(request),
            "control": (_sha(json.dumps(setup.control(), sort_keys=True))
                        if setup.control is not None else None),
            "reference": (_sha(json.dumps(setup.reference(), sort_keys=True))
                          if setup.reference is not None else None),
            "split_reference": (_sha(json.dumps(setup.split_reference(), sort_keys=True))
                                if setup.split_reference is not None else None),
            "prompt_fixture": prompt_fixtures(setup, plan.prompt),
            "data": data_hashes(setup.data()),
            "sources": source_hashes()},
        "options": {r.name: row_options(r) for r in plan.rows},
        "constants": {"EPSILON": rp.EPSILON, "SPLIT_MARGIN": rp.SPLIT_MARGIN,
                      "ROUNDS": rp.prompt_rounds(plan.prompt), "CONDITIONS": rp.CONDITIONS,
                      "EXAMPLES_PER_CONDITION": rp.EXAMPLES_PER_CONDITION,
                      "PAIRS": rp.PAIRS, "LOG_EPISODES": rp.LOG_EPISODES,
                      "penalty": "max(0, 1/2 (k_new - k_old) ln n), n = held-out transitions"},
        "data": DATA_TEXT.get(setup.name, {}),
    }
    if plan.prompt != "v1":
        out["prompt"] = plan.prompt
    if rp.prompt_guard(plan.prompt):
        out["guard"] = guard_fixture(setup)
    if setup.starts is not None:
        out["hashes"].update(start_pins(plan, setup))
    return out


def first_request(setup: RepairSetup, document: Dict[str, Any], arm: str, prompt: str,
                  evidence_episodes: Optional[Sequence[Episode]] = None) -> rp.RepairRequest:
    """The request round 1 of the loop sends for a start `document` in `arm`, built as
    `prompt_fixtures` builds its requests (the evidence episodes default to the setup's)."""
    episodes = setup.data().evidence if evidence_episodes is None else evidence_episodes
    domain, problem = accept(document, control_stamp(setup.label))
    fit = fit_parameters(domain, problem, episodes,
                         version=ModelVersion(1, f"{setup.label}-fit"))
    evidence = rp.evidence_for(domain, problem, episodes)
    if evidence is None:
        raise ValueError(f"{setup.name}: a start model has no evidence")
    return rp.RepairRequest(rp.prompt_instructions(prompt), render(setup.interface()),
                            render(document), arm, rp.render_evidence(evidence, arm),
                            rp.fit_report_text(fit), rp.prompt_history_text(prompt, []))


def start_pins(plan: RunPlan, setup: RepairSetup) -> Dict[str, Dict[str, str]]:
    """The manifest's pins of a setup with fixed starts (`RepairSetup.starts`): the sha256 of
    every start document a repair row of the plan starts from (`starts`), and per such row the
    sha256 of the messages of its first request (`first_requests`)."""
    starts: Dict[str, str] = {}
    first: Dict[str, str] = {}
    for row in plan.rows:
        if not isinstance(row, RepairRow):
            continue
        document = fixed_start(setup, row.start)
        if document is None:
            continue
        starts[row.start] = _sha(json.dumps(document, sort_keys=True))
        first[row.name] = _messages_sha(first_request(setup, document, row.arm, plan.prompt))
    return {"starts": starts, "first_requests": first}


def guard_fixture(setup: RepairSetup) -> Dict[str, Any]:
    """The pin of the precondition guard in a v3 manifest (ADR T10, Amendment 6, point 2): its
    two sentences, and the guard's lines on a fixed micro input: the setup's reference model
    against itself with the last positive and the first negative precondition of its first
    skill that has both removed, and no witness."""
    if setup.reference is None:
        raise ValueError(f"{setup.name} has no reference model")
    old = setup.reference()
    new = copy.deepcopy(old)
    skill = next(s for s in new["domain"]["skills"]
                 if s.get("preconditions") and s.get("negative_preconditions"))
    skill["preconditions"] = skill["preconditions"][:-1]
    skill["negative_preconditions"] = skill["negative_preconditions"][1:]
    stamp = control_stamp(setup.label)
    old_domain, old_problem = accept(old, stamp)
    new_domain, _ = accept(new, stamp)
    return {"version": "v3", "positive": rp.GUARD_POSITIVE, "negative": rp.GUARD_NEGATIVE,
            "fixture": list(rp.precondition_guard(old_domain, old_problem, new_domain, ()))}


def run_dir(run: str, root: pathlib.Path = REPLIES) -> pathlib.Path:
    return root / run


def prepare(run: str, plan: RunPlan, setup: RepairSetup, *,
            root: pathlib.Path = REPLIES) -> pathlib.Path:
    """Write manifest.json and T9's request.json; no LLM call. A different stored manifest is
    refused; the same one is kept as it is."""
    directory = run_dir(run, root)
    path = directory / "manifest.json"
    current = manifest_of(run, plan, setup)
    if path.exists():
        differs = manifest_differences(_read(path), current)
        if differs:
            raise SystemExit(f"{run}: a different manifest is stored ({', '.join(differs)}); "
                             f"a changed source needs a new run")
        return directory
    write_atomic(directory / "request.json", _dump(setup.generation.request().canonical()))
    write_atomic(path, _dump(dict(current, date=datetime.date.today().isoformat(),
                                  package_versions=package_versions())))
    return directory


def _differences(a: Any, b: Any, path: str) -> List[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append(sub)
            else:
                out += _differences(a[k], b[k], sub)
        return out
    return [] if a == b else [path]


def manifest_differences(stored: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """The dotted paths where a stored manifest differs from the current one (the keys of
    `UNCHECKED` left out)."""
    return _differences({k: v for k, v in stored.items() if k not in UNCHECKED},
                        {k: v for k, v in current.items() if k not in UNCHECKED}, "")


def check_prepared(run: str, plan: RunPlan, setup: RepairSetup, *,
                   root: pathlib.Path = REPLIES, ignore: Sequence[str] = ()) -> List[str]:
    """The stored manifest and request equal what the code prepares now, except the keys under
    the dotted prefixes `ignore` (returned: the ignored keys that differ)."""
    directory = run_dir(run, root)
    if not (directory / "manifest.json").exists() or not (directory / "request.json").exists():
        raise SystemExit(f"{run}: not prepared (run --prepare first and commit its output)")
    differs = manifest_differences(_read(directory / "manifest.json"),
                                   manifest_of(run, plan, setup))

    def ignored(key: str) -> bool:
        return any(key == p or key.startswith(p + ".") for p in ignore)
    problems = [k for k in differs if not ignored(k)]
    if t9g.load_request(run, root) != setup.generation.request():
        problems.append("request.json")
    if problems:
        raise SystemExit(f"{run}: the prepared run differs from the current sources in "
                         + ", ".join(problems))
    return [k for k in differs if ignored(k)]


#: The manifest keys a replay does not check: the replay recomputes the summary from the stored
#: calls, and the source files change by design between runs (ADR T10, Amendment 1).
REPLAY_IGNORES = ("hashes.sources",)


# ── the budget and the caching writer ───────────────────────────────────────────────────────
class BudgetExhausted(RuntimeError):
    """The LM requests of this invocation reached `--max-calls`."""


@dataclass(frozen=True)
class RunCounts:
    """What one invocation of `run_plan` asked: LM requests (every attempt, transport retries
    included), answers stored, and calls with no answer (every attempt failed)."""
    requests: int
    answers: int
    transport_failures: int


def _value(record: Any, name: str) -> Any:
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


class Budget:
    """The LM requests of one invocation (`--max-calls` counts requests, not calls). A call is
    started only when `REQUESTS_PER_CALL` requests are left (`reserve`); afterwards the attempts
    its record shows are charged (`charge`), so the limit is never exceeded."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.requests = 0
        self.answers = 0
        self.transport_failures = 0

    @property
    def used(self) -> int:
        return self.requests

    @property
    def left(self) -> int:
        return self.limit - self.requests

    def reserve(self) -> None:
        if self.left < REQUESTS_PER_CALL:
            raise BudgetExhausted(f"fewer than {REQUESTS_PER_CALL} of the {self.limit} LM "
                                  f"requests are left")

    def charge(self, records: Sequence[Any]) -> None:
        """Charge the calls a writer just recorded: their attempts (at least one each); a call
        that left no record is charged the whole reservation."""
        if not records:
            self.requests += REQUESTS_PER_CALL
            return
        for record in records:
            self.requests += max(1, len(_value(record, "attempts") or []))
            if _value(record, "answer") is None:
                self.transport_failures += 1
            else:
                self.answers += 1

    def counts(self) -> RunCounts:
        return RunCounts(self.requests, self.answers, self.transport_failures)


class _Counted:
    """A start row's live writer behind the budget (`records` is the inner writer's)."""

    def __init__(self, inner: Any, budget: Budget) -> None:
        self.inner = inner
        self.budget = budget

    @property
    def records(self) -> List[CallRecord]:
        return list(self.inner.records)

    def complete(self, request: Any, sample: int, /) -> str:
        self.budget.reserve()
        before = len(self.inner.records)
        try:
            return str(self.inner.complete(request, sample))
        finally:
            self.budget.charge(self.inner.records[before:])


def repair_path(run: str, row: RepairRow, sample: int, root: pathlib.Path = REPLIES
                ) -> pathlib.Path:
    return (run_dir(run, root) / "repair" / model_slug(row.start) / row.arm
            / f"s{sample:02d}.json")


def _messages_dir(run: str, root: pathlib.Path) -> pathlib.Path:
    return run_dir(run, root) / "repair" / "messages"


class CachingWriter:
    """A `pomdp.repair.RepairWriter` over one stored repair sample. A (request, sample) found in
    the stored calls gets its stored answer; a miss goes to the live writer (one budgeted call,
    stored at once) or, without one, raises `UnrecordedRequestError` (the replay)."""

    def __init__(self, run: str, row: RepairRow, sample: int, *, live: Any = None,
                 budget: Optional[Budget] = None, root: pathlib.Path = REPLIES) -> None:
        self.run, self.row, self.sample, self.root = run, row, sample, root
        self.path = repair_path(run, row, sample, root)
        header = {"run": run, "start": row.start, "model": row.model, "arm": row.arm,
                  "sample": sample}
        if self.path.exists():
            self.data: Dict[str, Any] = _read(self.path)
            found = {k: self.data.get(k) for k in header}
            if found != header:
                raise ValueError(f"{self.path}: the stored header {found} is not this row's "
                                 f"{header}")
        else:
            self.data = dict(header, calls=[], complete=False)
        self.live = live
        self.budget = budget
        self.live_calls = 0
        self.used: set = set()                    # indices of the stored calls consumed

    def complete(self, request: rp.AnyRepairRequest, sample: int, /) -> str:
        key = request.key()
        sha = _sha(key)
        for i, call in enumerate(self.data["calls"]):
            if call["request_sha256"] == sha and call["sample"] == sample:
                self.used.add(i)
                return str(call["answer"])
        if self.live is None:
            raise UnrecordedRequestError(key, sample)
        if self.budget is not None:
            self.budget.reserve()
        before = len(self.live.records)
        try:
            answer = self.live.complete(request, sample)
        except TransportError:
            new = [r.to_json() for r in self.live.records[before:]]
            self._charge(new)
            self._store_failures(new)
            raise
        except Exception as e:
            # A writer that raised after the LM answered (a layout check, say): the reply is
            # stored with the error, then the error is raised; a resume serves the stored reply.
            new = [r.to_json() for r in self.live.records[before:]]
            self._charge(new)
            error = f"{type(e).__name__}: {e}"[:1000]
            self._keep([dict(r, harness_error=error) for r in new
                        if r.get("answer") is not None and r.get("request_sha256") == sha])
            unanswered = [r for r in new if r.get("answer") is None]
            if unanswered:
                self._store_failures(unanswered)
            raise
        new = [r.to_json() for r in self.live.records[before:]]
        self._charge(new)
        self.live_calls += 1
        if (len(new) != 1 or new[0]["answer"] != answer
                or new[0]["request_sha256"] != sha):
            # Not the call the loop made: kept in the failures file (a record in the sample
            # file that the loop never asks for would break the replay's consumed-calls check).
            error = "the live record is not the call the loop made"
            self._store_failures([dict(r, harness_error=error) for r in new])
            raise AssertionError(error)
        self._keep(new)
        self.used.add(len(self.data["calls"]) - 1)
        return str(answer)

    def _charge(self, records: List[Dict[str, Any]]) -> None:
        if self.budget is not None:
            self.budget.charge(records)

    def _keep(self, records: List[Dict[str, Any]]) -> None:
        """Append answered records to the sample file and save it at once."""
        if not records:
            return
        for record in records:
            self._store_messages(record)
            self.data["calls"].append(record)
        self.save()

    def _store_messages(self, record: Dict[str, Any]) -> None:
        messages = record.pop("messages", None)
        if messages is None:
            record["messages_sha256"] = None
            return
        sha = _sha(json.dumps(messages, sort_keys=True))
        path = _messages_dir(self.run, self.root) / f"{sha}.json"
        if not path.exists():
            write_atomic(path, _dump(messages))
        record["messages_sha256"] = sha

    def _store_failures(self, records: List[Dict[str, Any]]) -> None:
        for record in records:
            self._store_messages(record)
        path = run_dir(self.run, self.root) / "repair" / "transport_failures.json"
        old = _read(path) if path.exists() else []
        old.append({"row": self.row.name, "sample": self.sample, "calls": records})
        write_atomic(path, _dump(old))

    def save(self) -> None:
        write_atomic(self.path, _dump(self.data))


# ── start models ────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StartModel:
    """A start model: the written document (unstamped), and its accepted IR."""
    document: Dict[str, Any]
    domain: DomainIR
    problem: ProblemIR
    version: str


def replay_start(run: str, row: StartRow, setup: RepairSetup,
                 root: pathlib.Path = REPLIES) -> Dict[int, Generation]:
    """`generate` again on every stored start sample of a row (T9's replay, this setup)."""
    request = t9g.load_request(run, root)
    writer = t9g.recorded_writer(run, row.row, root)
    return {s["sample"]: generate(writer, request, s["sample"], model=row.row,
                                  domain_label=setup.label, interface=setup.interface())
            for s in t9g.stored_samples(run, row.row, root)}


def stored_requests(run: str, plan: RunPlan, root: pathlib.Path = REPLIES) -> int:
    """The LM requests `run` has recorded for the plan's rows, answered or failed, counted as
    `Budget.charge` counts (every attempt; at least one per call).

    Each record lives in exactly one file, so nothing is counted twice:
    - a start row (`tests.t9_generation.run_live`): a stored sample `<slug>/sNN.json`, or, when
      a call of the sample failed at the transport level, every call of that attempt at the
      sample in `<slug>/transport_failures.json` (the sample file is not written; a resume asks
      the sample again from its first call, and those new requests go to the sample file);
    - a repair row (`CachingWriter`): an answered call in `repair/<start>/<arm>/sNN.json`, an
      unanswered one (or a record not matching the loop's call) in
      `repair/transport_failures.json` under its row and sample; a call retried after a failure
      is a new request with its own record in the sample file."""
    total = 0

    def count(calls: Sequence[Any]) -> int:
        return sum(max(1, len(_value(call, "attempts") or [])) for call in calls)
    repair_failures = run_dir(run, root) / "repair" / "transport_failures.json"
    failed = _read(repair_failures) if repair_failures.exists() else []
    for row in plan.rows:
        if isinstance(row, StartRow):
            total += sum(count(_read(f)["calls"]) for n in row.samples
                         for f in [t9g.sample_path(run, row.row, n, root)] if f.exists())
            starts = run_dir(run, root) / model_slug(row.row) / "transport_failures.json"
            if starts.exists():
                total += sum(count(e["calls"]) for e in _read(starts)
                             if e["sample"] in row.samples)
        else:
            total += sum(count(_read(f)["calls"]) for n in row.samples
                         for f in [repair_path(run, row, n, root)] if f.exists())
            total += sum(count(e["calls"]) for e in failed
                         if e["row"] == row.name and e["sample"] in row.samples)
    return total


def start_models(run: str, plan: RunPlan, setup: RepairSetup, start: str,
                 root: pathlib.Path = REPLIES) -> Dict[int, Optional[StartModel]]:
    """Per sample, the start model of `start` (None: unusable or not stored)."""
    if start == CONTROL:
        if setup.control is None:
            raise ValueError(f"{setup.name} has no control model")
        document = setup.control()
        domain, problem = accept(document, control_stamp(setup.label))
        model = StartModel(document, domain, problem, str(domain.model_version))
        samples = sorted({s for r in plan.rows if isinstance(r, RepairRow)
                          and r.start == CONTROL for s in r.samples})
        return {s: model for s in samples}
    fixed = fixed_start(setup, start)
    if fixed is not None:
        domain, problem = accept(fixed, start_stamp(setup.label, start))
        model = StartModel(fixed, domain, problem, str(domain.model_version))
        samples = sorted({s for r in plan.rows if isinstance(r, RepairRow)
                          and r.start == start for s in r.samples})
        return {s: model for s in samples}
    [row] = [r for r in plan.start_rows if r.row == start]
    out: Dict[int, Optional[StartModel]] = {}
    for sample, g in replay_start(run, row, setup, root).items():
        if g.domain is None or g.problem is None:
            out[sample] = None
            continue
        out[sample] = StartModel(extract(g.rounds[-1].answer), g.domain, g.problem,
                                 str(g.domain.model_version))
    return out


def repair_label(setup: RepairSetup, row: RepairRow) -> str:
    """The stamp's domain label: the control rows get their own, so that a control repair and a
    gated repair of the same sample, arm and round never share a version; so does each fixed
    start (`RepairSetup.starts`), under its name."""
    if row.start == CONTROL:
        return f"{setup.label}-control"
    if fixed_start(setup, row.start) is not None:
        return f"{setup.label}-{row.start}"
    return setup.label


def repair_sample(run: str, row: RepairRow, sample: int, start: StartModel,
                  setup: RepairSetup, writer: CachingWriter, prompt: str) -> rp.Repair:
    data = setup.data()
    return rp.repair(writer, start.domain, start.problem, start.document, arm=row.arm,
                     sample=sample, model=row.model, domain_label=repair_label(setup, row),
                     interface=setup.interface(), evidence_episodes=data.evidence,
                     held_out_episodes=data.held_out, prompt=prompt)


# ── the live run ────────────────────────────────────────────────────────────────────────────
def _live_start_writer(row: StartRow) -> Any:
    from tests import t9_live
    return t9_live.build_writer(row.model, temperature=row.temperature)


def _live_repair_writer(row: RepairRow) -> Any:
    from tests import t9_live
    return t9_live.build_repair_writer(row.model, temperature=row.temperature)


def run_plan(run: str, plan: RunPlan, setup: RepairSetup, *,
             start_writer: Callable[[StartRow], Any] = _live_start_writer,
             repair_writer: Callable[[RepairRow], Any] = _live_repair_writer,
             rows: Optional[Sequence[str]] = None, max_calls: Optional[int] = None,
             root: pathlib.Path = REPLIES, log: Callable[[str], None] = print) -> RunCounts:
    """Every row of the plan (or the named ones), in plan order, on a prepared run. Stored calls
    are never asked again; a completed repair sample is skipped. Stops cleanly when the budget
    (LM requests, `max_calls`; None: `plan_budget` of the plan and its stored requests) would be
    exceeded. Returns the counts of this invocation, which are also logged when an error ends
    the run."""
    check_prepared(run, plan, setup, root=root)
    if max_calls is None:
        max_calls = plan_budget(plan, None, stored_requests(run, plan, root)
                                if plan.max_calls is not None else 0)
    budget = Budget(max_calls)
    data = _read(run_dir(run, root) / "manifest.json")
    chosen = [r for r in plan.rows if rows is None or r.name in rows]
    try:
        _run_rows(run, plan, setup, chosen, budget, data, start_writer, repair_writer, root, log)
    except BudgetExhausted as e:
        log(f"stopped: {e}; every stored call is kept, --live resumes")
    except BaseException:
        log(f"ended by an error; {counts_text(budget.counts())}")
        raise
    return budget.counts()


def counts_text(counts: RunCounts) -> str:
    return (f"{counts.requests} LM requests, {counts.answers} answers stored, "
            f"{counts.transport_failures} transport failures")


def _run_rows(run: str, plan: RunPlan, setup: RepairSetup, chosen: Sequence[Row],
              budget: Budget, data: Dict[str, Any],
              start_writer: Callable[[StartRow], Any], repair_writer: Callable[[RepairRow], Any],
              root: pathlib.Path, log: Callable[[str], None]) -> None:
    for row in chosen:
        if isinstance(row, StartRow):
            counted = _Counted(start_writer(row), budget)

            def factory(_model: str, w: _Counted = counted) -> _Counted:
                return w
            for sample in row.samples:
                if t9g.sample_path(run, row.row, sample, root).exists():
                    continue
                if budget.left < START_CALLS * REQUESTS_PER_CALL:
                    raise BudgetExhausted(
                        f"fewer than {START_CALLS * REQUESTS_PER_CALL} LM requests left "
                        f"for {row.row} s{sample:02d}")
                t9g.run_live(run, setup.generation, [row.row], [sample],
                             factory, live_options=data["options"][row.name],
                             versions={}, root=root, log=log)
            continue
        live = None
        starts = start_models(run, plan, setup, row.start, root)
        for sample in row.samples:
            path = repair_path(run, row, sample, root)
            if path.exists() and _read(path)["complete"]:
                continue
            if sample not in starts:
                log(f"{row.name} s{sample:02d}: the start sample is not stored yet")
                continue
            start = starts[sample]
            if start is None:
                log(f"{row.name} s{sample:02d}: no start model (unusable)")
                continue
            if live is None:
                live = repair_writer(row)
            writer = CachingWriter(run, row, sample, live=live, budget=budget, root=root)
            try:
                result = repair_sample(run, row, sample, start, setup, writer, plan.prompt)
            except TransportError as e:
                log(f"{row.name} s{sample:02d}: transport failure: {e}")
                continue
            writer.data["complete"] = True
            writer.save()
            log(f"{row.name} s{sample:02d}: "
                + " ".join(r.verdict for r in result.rounds) + f" ({result.stop})")


# ── the summary (repair.json) ───────────────────────────────────────────────────────────────
def sign_test_exact(wins: int, losses: int) -> Fraction:
    """The exact one-sided sign test: P(X >= wins) for X ~ Binomial(wins + losses, 1/2)."""
    n = wins + losses
    if n == 0:
        return Fraction(1)
    return Fraction(sum(math.comb(n, i) for i in range(wins, n + 1)), 2 ** n)


def sign_test(wins: int, losses: int) -> float:
    """`sign_test_exact` as a float."""
    return float(sign_test_exact(wins, losses))


def fraction_text(x: Fraction) -> str:
    """"numerator/denominator", always with the slash ("1/1")."""
    return f"{x.numerator}/{x.denominator}"


def _true_key(setup: RepairSetup) -> str:
    key = _tables_key(setup.true_domain(), setup.problem, setup.data().evidence)
    assert key is not None
    return key


#: Decimals of the floats written into repair.json (the log-likelihoods, penalties, scores).
DECIMALS = 6


def _r(x: float) -> float:
    return round(x, DECIMALS)


def _tables_key(domain: DomainIR, problem: ProblemIR, episodes: Sequence[Episode]
                ) -> Optional[str]:
    """The numeric key of the fitted tables (`tests.t9_curves.model_key`); None when the
    compiler refuses the model (as T9's `compiled` reports it)."""
    from tests.t9_curves import model_key
    fit = fit_parameters(domain, problem, episodes, version=ModelVersion(1, "t10-key-fit"))
    try:
        return model_key(compile_tables(fit.domain, problem))
    except Exception:  # a written model the compiler refuses is reported, not fatal
        return None


def _verdict(domain: DomainIR, problem: ProblemIR, pool: Sequence[Episode]) -> Dict[str, Any]:
    v = rp.repaired(domain, problem, pool)
    return {"unexplained": v["unexplained"],
            "flagged": [dict(f, score=_r(f["score"])) for f in v["flagged"]],
            "repaired": v["repaired"]}


def _numbers(n: Optional[rp.Numbers]) -> Optional[Dict[str, Any]]:
    if n is None:
        return None
    return {"u_old": n.u_old, "u_new": n.u_new, "ll_old": _r(n.ll_old), "ll_new": _r(n.ll_new),
            "penalty": _r(n.penalty)}


def _round(r: rp.RepairRound) -> Dict[str, Any]:
    return {"round": r.round, "evidence_kind": r.evidence_kind, "verdict": r.verdict,
            "numbers": _numbers(r.numbers), "diagnosis": list(r.diagnosis),
            "patch": [copy.deepcopy(op) for op in r.patch],
            "problems": [list(p) for p in r.problems], "disagreement": r.disagreement,
            "prompt_hash": r.prompt_hash, "request_sha256": _sha(r.request_key),
            "version": str(r.stamp.version)}


#: The states of a sample that are final: a stored, completed repair, or no start model.
DONE, NO_START = "done", "no start model"
#: The states that leave a row incomplete.
PENDING = ("start not stored", "missing", "incomplete")


def summary(run: str, plan: RunPlan, setup: RepairSetup,
            root: pathlib.Path = REPLIES) -> Dict[str, Any]:
    """The run's summary, recomputed from the stored calls with no LLM (the replay). A row is
    `complete` when every sample is final (`DONE`, or `NO_START`: an unusable start sample,
    never repaired in any arm); `missing` lists every (row, sample) that is not; the paired
    comparison of a start needs every row of that start complete."""
    data = setup.data()
    true_key = _true_key(setup)
    out: Dict[str, Any] = {"format": FORMAT, "run": run, "setup": setup.name, "rows": {}}
    verdict_cache: Dict[str, Tuple[Dict[str, Any], bool]] = {}
    start_cache: Dict[str, Dict[int, Optional[StartModel]]] = {}
    missing: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    def judged(document: Dict[str, Any], domain: DomainIR, problem: ProblemIR
               ) -> Tuple[Dict[str, Any], bool]:
        """The pool verdict and the true-structure check, once per written document."""
        ident = _sha(render(document))
        if ident not in verdict_cache:
            key = _tables_key(domain, problem, data.evidence)
            verdict_cache[ident] = (_verdict(domain, problem, data.pool),
                                    key is not None and key == true_key)
        return verdict_cache[ident]

    def starts_of(start: str) -> Dict[int, Optional[StartModel]]:
        if start not in start_cache:
            start_cache[start] = start_models(run, plan, setup, start, root)
        return start_cache[start]

    for row in plan.rows:
        if isinstance(row, StartRow):
            replayed = replay_start(run, row, setup, root)
            samples = []
            for s in row.samples:
                g = replayed.get(s)
                rec: Dict[str, Any] = {"sample": s, "verdict": g.verdict if g else "missing",
                                       "version": (str(g.domain.model_version)
                                                   if g and g.domain else None)}
                if g is None:
                    missing.append({"row": row.name, "sample": s, "state": "missing"})
                if g is not None and g.domain is not None and g.problem is not None:
                    rec["pool"], rec["true_structure"] = judged(
                        extract(g.rounds[-1].answer), g.domain, g.problem)
                samples.append(rec)
            stored = {d["sample"]: d for d in t9g.stored_samples(run, row.row, root)}
            calls = [c for d in stored.values() for c in d["calls"]]
            out["rows"][row.name] = {
                "row": row.canonical(), "samples": samples,
                "complete": all(r["verdict"] != "missing" for r in samples), "totals": {
                    "usable": sum(1 for r in samples if r["verdict"] == "usable"),
                    "repaired_as_written": sum(1 for r in samples
                                               if r.get("pool", {}).get("repaired")),
                    "calls": len(calls), "mean_seconds": _mean([c["seconds"] for c in calls])}}
            continue
        starts = starts_of(row.start)
        samples = []
        calls = []
        for s in row.samples:
            if s not in starts or starts[s] is None:
                state = "start not stored" if s not in starts else NO_START
                samples.append({"sample": s, "start": None, "state": state, "verdict": state,
                                "repaired": False})
                continue
            start = starts[s]
            assert start is not None
            path = repair_path(run, row, s, root)
            if not path.exists():
                samples.append({"sample": s, "start": start.version, "state": "missing",
                                "verdict": "missing", "repaired": False})
                continue
            stored = _read(path)
            calls += stored["calls"]
            harness = [{"call": i, "error": c["harness_error"]}
                       for i, c in enumerate(stored["calls"]) if c.get("harness_error")]
            errors += [dict(e, row=row.name, sample=s) for e in harness]
            if not stored["complete"]:
                rec = {"sample": s, "start": start.version, "state": "incomplete",
                       "verdict": "incomplete", "repaired": False,
                       "calls": len(stored["calls"])}
                if harness:
                    rec["harness_errors"] = harness
                samples.append(rec)
                continue
            cached = CachingWriter(run, row, s, root=root)
            result = repair_sample(run, row, s, start, setup, cached, plan.prompt)
            if cached.used != set(range(len(stored["calls"]))):
                raise AssertionError(f"{row.name} s{s:02d}: the replay consumed "
                                     f"{sorted(cached.used)} of {len(stored['calls'])} stored "
                                     f"calls")
            pool, same = judged(result.document, result.domain, result.problem)
            rec = {"sample": s, "start": start.version, "state": DONE,
                   "complete": stored["complete"],
                   "rounds": [_round(r) for r in result.rounds], "stop": result.stop,
                   "document": result.document, "version": str(result.domain.model_version),
                   "pool": pool, "repaired": pool["repaired"], "true_structure": same,
                   "calls": len(stored["calls"])}
            if harness:
                rec["harness_errors"] = harness
            samples.append(rec)
        missing += [{"row": row.name, "sample": r["sample"], "state": r["state"]}
                    for r in samples if r["state"] in PENDING]
        out["rows"][row.name] = {
            "row": row.canonical(), "samples": samples,
            "complete": all(r["state"] not in PENDING for r in samples), "totals": {
                "with_start_model": sum(1 for r in samples if r["start"] is not None),
                "repaired": sum(1 for r in samples if r["repaired"]),
                "true_structure": sum(1 for r in samples if r.get("true_structure")),
                "rounds": sum(len(r.get("rounds", [])) for r in samples),
                "calls": len(calls), "mean_seconds": _mean([c["seconds"] for c in calls])}}
    out["complete"] = not missing
    out["missing"] = missing
    out["harness_errors"] = errors
    if setup.generation.test_domain:
        out["paired"] = paired(out, plan)
    return out


def _mean(values: List[Any]) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


def paired(document: Dict[str, Any], plan: RunPlan) -> Dict[str, Any]:
    """Per start: typed against public_log over the samples; the exact one-sided sign test on
    the discordant samples (ADR T10, decision 9). Only when every row of that start (its start
    row and its repair rows) is `complete`; otherwise the comparison is null with the reason."""
    out: Dict[str, Any] = {}
    repair_rows = [r for r in plan.rows if isinstance(r, RepairRow)]
    starts = sorted({r.start for r in repair_rows}, key=[r.start for r in repair_rows].index)
    for start in starts:
        typed = document["rows"].get(f"{start}/{rp.TYPED}")
        public = document["rows"].get(f"{start}/{rp.PUBLIC_LOG}")
        if typed is None or public is None:
            continue
        names = ([r.name for r in plan.start_rows if r.row == start]
                 + [r.name for r in repair_rows if r.start == start])
        pending = [n for n in names if n not in document["rows"]
                   or not document["rows"][n]["complete"]]
        if pending:
            out[start] = {"comparison": None,
                          "reason": "not every row of this start is complete: "
                                    + ", ".join(pending)}
            continue
        a = {r["sample"]: r["repaired"] for r in typed["samples"]}
        b = {r["sample"]: r["repaired"] for r in public["samples"]}
        rows = [{"sample": s, "typed": a.get(s, False), "public_log": b.get(s, False)}
                for s in sorted(set(a) | set(b))]
        wins = sum(1 for r in rows if r["typed"] and not r["public_log"])
        losses = sum(1 for r in rows if r["public_log"] and not r["typed"])
        exact = sign_test_exact(wins, losses)
        out[start] = {"comparison": {
            "samples": rows, "typed_only": wins, "public_log_only": losses,
            "typed": sum(r["typed"] for r in rows),
            "public_log": sum(r["public_log"] for r in rows),
            "difference": sum(r["typed"] for r in rows) - sum(r["public_log"] for r in rows),
            "sign_test_p": float(exact), "sign_test_p_exact": fraction_text(exact)},
            "reason": None}
    return out


def dumps(document: Dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def summary_path(run: str, root: pathlib.Path = REPLIES) -> pathlib.Path:
    return run_dir(run, root) / SUMMARY


def table(document: Dict[str, Any]) -> str:
    lines = ["| row | samples | usable / with start | repaired | true structure | rounds | "
             "calls | mean s |", "|---|" + "---|" * 7]
    for name, r in document["rows"].items():
        t = r["totals"]
        usable = t.get("usable", t.get("with_start_model"))
        repaired = t.get("repaired", t.get("repaired_as_written"))
        lines.append(f"| {name} | {len(r['samples'])} | {usable} | {repaired} | "
                     f"{t.get('true_structure', '-')} | {t.get('rounds', '-')} | {t['calls']} | "
                     f"{t['mean_seconds']} |")
    for start, entry in document.get("paired", {}).items():
        p = entry["comparison"]
        if p is None:
            lines.append(f"paired {start}: none ({entry['reason']})")
            continue
        lines.append(f"paired {start}: typed {p['typed']}, public_log {p['public_log']}, "
                     f"typed only {p['typed_only']}, public_log only {p['public_log_only']}, "
                     f"sign test p = {p['sign_test_p_exact']} ({p['sign_test_p']:.4g})")
    if not document.get("complete", True):
        lines.append(f"incomplete: {len(document['missing'])} (row, sample) not final")
    for e in document.get("harness_errors", []):
        lines.append(f"harness error: {e['row']} s{e['sample']:02d} call {e['call']}: "
                     f"{e['error']}")
    return "\n".join(lines)


# ── the guard reading (ADR T10, Amendment 6, points 3 and 6) ────────────────────────────────
class _Seen:
    """A writer that passes every request to `inner` and keeps (request, answer) in order."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.seen: List[Tuple[rp.AnyRepairRequest, str]] = []

    def complete(self, request: rp.AnyRepairRequest, sample: int, /) -> str:
        answer = str(self.inner.complete(request, sample))
        self.seen.append((request, answer))
        return answer


def guard_reading(run: str, plan: RunPlan, setup: RepairSetup,
                  root: pathlib.Path = REPLIES) -> Dict[str, Any]:
    """Every completed repair sample of `run` replayed under the run's OWN prompt version (no
    call); every stored answer, first or revised, that `check_patch_answer` accepts with a
    non-empty patch is then checked by `pomdp.repair.precondition_guard` against the model it
    was applied to (the CURRENT MODEL of its request), the witnesses being the setup's evidence
    and held-out episodes. Reported, never applied."""
    data = setup.data()
    calls = rp.recorded_calls(tuple(data.evidence) + tuple(data.held_out))
    interface = setup.interface()
    stored_summary = _read(summary_path(run, root)) if summary_path(run, root).exists() else None
    findings: List[Dict[str, Any]] = []
    answers = accepted = empty = unread = 0
    skipped: Dict[str, int] = {}
    for row in plan.rows:
        if not isinstance(row, RepairRow):
            continue
        starts = start_models(run, plan, setup, row.start, root)
        repaired_of: Dict[int, Any] = {}
        if stored_summary is not None and row.name in stored_summary["rows"]:
            repaired_of = {x["sample"]: x.get("repaired")
                           for x in stored_summary["rows"][row.name]["samples"]}
        for sample in row.samples:
            path = repair_path(run, row, sample, root)
            start = starts.get(sample)
            reason = ("start not stored" if sample not in starts
                      else "no start model" if start is None
                      else "not stored" if not path.exists()
                      else "incomplete" if not _read(path)["complete"] else None)
            if reason is not None:
                skipped[reason] = skipped.get(reason, 0) + 1
                if path.exists():
                    unread += len(_read(path)["calls"])
                continue
            assert start is not None
            writer = _Seen(CachingWriter(run, row, sample, root=root))
            result = repair_sample(run, row, sample, start, setup, writer, plan.prompt)
            seen = iter(writer.seen)
            for rnd in result.rounds:
                for which, answer in zip(("first", "revised"), rnd.answers):
                    request, got = next(seen)
                    if got != answer:
                        raise AssertionError(f"{row.name} s{sample:02d}: the replay is out of "
                                             f"order")
                    answers += 1
                    base = (request.request if isinstance(request, rp.RepairReviseRequest)
                            else request)
                    document = json.loads(base.model)
                    checked = rp.check_patch_answer(answer, document, rnd.stamp, interface)
                    if checked.problems:
                        continue
                    if not checked.patch:
                        empty += 1
                        continue
                    accepted += 1
                    assert checked.domain is not None
                    old_domain, old_problem = accept(document, rnd.stamp)
                    lines = rp.precondition_guard(old_domain, old_problem, checked.domain,
                                                  calls)
                    named = 0
                    for name, lit, positive in rp.removed_preconditions(old_domain,
                                                                        checked.domain):
                        template = rp.GUARD_POSITIVE if positive else rp.GUARD_NEGATIVE
                        if template.format(S=name, L=str(lit)) not in lines:
                            continue                          # removed, with a witness
                        named += 1
                        findings.append({
                            "row": row.name, "sample": sample, "round": rnd.round,
                            "answer": which, "skill": name, "literal": str(lit),
                            "kind": "positive" if positive else "negative",
                            "verdict": rnd.verdict,
                            "sample_repaired": repaired_of.get(sample)})
                    if named != len(lines):
                        raise AssertionError("a guard line names no removed literal")
            if next(seen, None) is not None:
                raise AssertionError(f"{row.name} s{sample:02d}: a request outside the rounds")
    totals: Dict[str, Dict[str, int]] = {}
    for f in findings:
        by = totals.setdefault(f["row"], {})
        by[f["verdict"]] = by.get(f["verdict"], 0) + 1
    return {"run": run, "prompt": plan.prompt, "answers": answers,
            "accepted_with_a_patch": accepted, "accepted_empty": empty,
            "answers_with_a_problem": len({(f["row"], f["sample"], f["round"], f["answer"])
                                           for f in findings}),
            "findings": findings, "totals": totals, "skipped": skipped,
            "stored_answers_not_read": unread}


def guard_reading_lines(reading: Dict[str, Any]) -> List[str]:
    lines = [f"guard reading of {reading['run']} (stored under {reading['prompt']}); no call, "
             f"reported only"]
    for f in reading["findings"]:
        lines.append(f"{f['row']} s{f['sample']:02d} round {f['round']} {f['answer']} answer: "
                     f"skill {f['skill']}, {f['kind']} precondition {f['literal']}; stored "
                     f"verdict {f['verdict']}; sample repaired {f['sample_repaired']}")
    lines.append(f"stored answers: {reading['answers']}; accepted by the checks with a patch "
                 f"(checked by the guard): {reading['accepted_with_a_patch']}; accepted with "
                 f"an empty patch (not checked): {reading['accepted_empty']}")
    lines.append(f"answers the guard gives a problem: {reading['answers_with_a_problem']}; "
                 f"problem lines: {len(reading['findings'])}")
    for row, by in reading["totals"].items():
        lines.append(f"totals {row}: " + ", ".join(f"{v} {k}" for k, v in sorted(by.items())))
    skipped = reading["skipped"]
    lines.append("samples skipped: " + (", ".join(f"{v} {k}" for k, v in sorted(skipped.items()))
                                        if skipped else "none")
                 + f"; their stored answers, not read: {reading['stored_answers_not_read']}")
    return lines


# ── command line ────────────────────────────────────────────────────────────────────────────
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", metavar="RUN")
    group.add_argument("--live", metavar="RUN")
    group.add_argument("--replay", metavar="RUN")
    group.add_argument("--summary", metavar="RUN")
    group.add_argument("--guard-reading", metavar="RUN")
    parser.add_argument("--rows", nargs="+", default=None)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--out", default=None, help="--guard-reading: write the reading here")
    args = parser.parse_args(argv)
    run = args.prepare or args.live or args.replay or args.summary or args.guard_reading
    plan = plan_of(run)
    setup = SETUPS[plan.setup]
    root = REPLIES
    if args.prepare:
        directory = prepare(run, plan, setup, root=root)
        print(f"prepared {directory.relative_to(REPO)}; no LLM call was made")
        return 0
    if args.summary:
        print(table(_read(summary_path(run, root))))
        return 0
    if args.guard_reading:
        lines = guard_reading_lines(guard_reading(run, plan, setup, root=root))
        text = "\n".join(lines) + "\n"
        if args.out:
            write_atomic(pathlib.Path(args.out), text)
        print(text, end="")
        return 0
    if args.replay:
        skipped = check_prepared(run, plan, setup, root=root, ignore=REPLAY_IGNORES)
        if skipped:
            print(f"not checked by the replay (changed by design): {', '.join(skipped)}")
        document = summary(run, plan, setup, root=root)
        write_atomic(summary_path(run, root), dumps(document))
        print(table(document))
        print(f"wrote {summary_path(run, root).relative_to(REPO)}")
        return 0
    if os.environ.get("MAAOS_LIVE_LM") != "1":
        print("refused: --live needs MAAOS_LIVE_LM=1 (and a local, signed-in Ollama daemon)")
        return 2
    if args.rows is not None:
        unknown = sorted(set(args.rows) - {r.name for r in plan.rows})
        if unknown:
            parser.error(f"unknown rows {unknown}; the rows are {[r.name for r in plan.rows]}")
    check_prepared(run, plan, setup, root=root)
    from tests import t9_live
    versions_file = run_dir(run, root) / "versions.json"
    old = _read(versions_file) if versions_file.exists() else []
    old.append(dict(t9_live.versions(), date=datetime.date.today().isoformat()))
    write_atomic(versions_file, _dump(old))
    stored = stored_requests(run, plan, root) if plan.max_calls is not None else 0
    if plan.max_calls is not None:
        print(f"the run's budget: {plan.max_calls} LM requests, {stored} stored")
    counts = run_plan(run, plan, setup, rows=args.rows,
                      max_calls=plan_budget(plan, args.max_calls, stored), root=root)
    print(counts_text(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
