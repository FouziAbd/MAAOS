"""Phase T9 harness, part 1: generation runs (not a test module).

ADR `docs/decisions/T9_GENERATION.md`, decisions 3, 8, 9 and 11. Standard library, `pomdp`,
`shared` and `tests.*`; no dspy (the live writer comes from `tests.t9_live`, imported only on
the live path).

    SETUPS                  the generation setups: "jam" (CoopGrid-Jam-PO r2, the development
                            domain) and "wedge" (CoopGrid-Wedge-PO, the test domain)
    run_live(...)           generate every sample not yet recorded, with a live writer, and
                            store it; an interrupted run resumes; a recorded sample is never
                            asked again
    replay(run, model)      `generate` again from the stored answers, with no LLM
    summary(run)            the pilot summary of a run: a pure function of the stored replies

Storage, `docs/thesis/results/t9/replies/<run>/`:

    manifest.json           the domain, the sha256 of each prompt part and the prompt hash, the
                            models, the options, the dspy and Ollama versions, the date
    request.json            the run's write request (`WriteRequest.canonical()`), stored once
    messages.json           the messages dspy sent, by sha256 (each distinct list once)
    <model slug>/sNN.json   one sample: every call as the writer recorded it, and the rounds
    <model slug>/transport_failures.json
                            calls whose every attempt failed at the transport level

Command line:

    MAAOS_LIVE_LM=1 python -B -m tests.t9_generation --live jam --run pilot1 \\
        --models gemma4:31b-cloud kimi-k3:cloud --samples 10
    python -B -m tests.t9_generation --replay pilot1 [--write]

The test-domain run (ADR decisions 8 and 9, Amendment 5) runs exactly `TEST_PLAN`: the gated
model's 20 samples, its one temperature-0 sample (row `gemma4:31b-cloud@t0`, seed 42), the
stronger model's 20, the small model's 10, with thinking on for every model:

    MAAOS_LIVE_LM=1 python -B -m tests.t9_generation --prepare wedge --run test1
                            manifest.json and request.json; no LLM call; refused when the run
                            directory holds replies
    MAAOS_LIVE_LM=1 python -B -m tests.t9_generation --live wedge --run test1 --test-domain-run
                            the plan on the prepared run (no --models, no --samples); resumes
    python -B -m tests.t9_generation --replay test1 [--write]
                            the run's summary (no data check, no structure markers), written to
                            replies/test1/summary.json

The run name selects the plan (`PLANS`): `test1` runs `TEST_PLAN`, `test1b` runs `SIZE_PLAN`
(Amendment 7: gemma4:12b and gemma4:26b, samples 1-10, reported, no gated row); another run
name is refused by --prepare and by --live on the test domain.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pomdp.fit import fit_parameters
from pomdp.generation import (
    Generation,
    RecordedWriter,
    ReviseRequest,
    WriteRequest,
    extract,
    generate,
    interface_of,
    model_slug,
    prompt_hash,
    write_request,
)
from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion
from tests import fixture_ir_coopgrid_jam_po as jam_fixture
from tests import fixture_ir_coopgrid_wedge_po as wedge_fixture
from tests import t5_artifacts, t8_data
from tests.t9_live import NUM_CTX, TransportError

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t9"
STIMULI = RESULTS / "stimuli"
REPLIES = RESULTS / "replies"
PILOT = RESULTS / "pilot.json"
EXAMPLE = REPO / "docs" / "thesis" / "spikes" / "g0_structure" / "example_lamp.json"

#: The data check of the pilot (ADR decision 9): the first 200 episodes of Jam-PO streams 0, 1.
PILOT_STREAMS = (0, 1)
PILOT_EPISODES = 200
EXAMPLES = 3

#: Amendment 1: the stronger model's transport fallback.
FALLBACK = {"kimi-k3:cloud": "deepseek-v4-pro:cloud"}
FALLBACK_WINDOW = 10
FALLBACK_LIMIT = 2


# ── the plan of the test-domain run (ADR decision 8, Amendment 5) ───────────────────────────
@dataclass(frozen=True)
class PlanRow:
    """One row of a run: the name it is stored and stamped under, the model called, its
    samples (each sample is its seed), its temperature, its role and its context length
    (`num_ctx`; Amendment 7's hardware rule may lower it for a local row)."""
    row: str
    model: str
    samples: Tuple[int, ...]
    temperature: float
    role: str
    num_ctx: int = NUM_CTX

    def canonical(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"row": self.row, "model": self.model,
                               "samples": list(self.samples),
                               "temperature": self.temperature, "role": self.role}
        if self.num_ctx != NUM_CTX:          # the common value stays implicit (test1's form)
            out["num_ctx"] = self.num_ctx
        return out


TEST_RUN = "test1"
GATED = "gemma4:31b-cloud"
#: The gated model's one temperature-0 sample (seed 42): its own row, never one of the 20.
TEMPERATURE_ZERO_ROW = "gemma4:31b-cloud@t0"
#: The test-domain run, in the order it is run.
TEST_PLAN: Tuple[PlanRow, ...] = (
    PlanRow(GATED, GATED, tuple(range(1, 21)), 0.7, "gated"),
    PlanRow(TEMPERATURE_ZERO_ROW, GATED, (42,), 0.0, "temperature 0, seed 42; reported"),
    PlanRow("kimi-k3:cloud", "kimi-k3:cloud", tuple(range(1, 21)), 0.7, "stronger; reported"),
    PlanRow("gemma4:e4b", "gemma4:e4b", tuple(range(1, 11)), 0.7, "small (local); reported"),
)


#: Amendment 7 (owner, 2026-12-16, after the gate was measured): two more gemma sizes, local,
#: reported rows with the frozen prompt and options of `test1`. A row that Amendment 7's speed
#: probe sends to the smaller context gets `num_ctx=32768` here, before `--prepare`.
SIZE_RUN = "test1b"
SIZE_PLAN: Tuple[PlanRow, ...] = (
    PlanRow("gemma4:12b", "gemma4:12b", tuple(range(1, 11)), 0.7, "size row; reported"),
    PlanRow("gemma4:26b", "gemma4:26b", tuple(range(1, 11)), 0.7, "size row; reported"),
)
#: The fixed plan of each test-domain run, by run name.
PLANS: Dict[str, Tuple[PlanRow, ...]] = {TEST_RUN: TEST_PLAN, SIZE_RUN: SIZE_PLAN}


def plan_of(run: str) -> Tuple[PlanRow, ...]:
    """The fixed plan of a test-domain run; a run name with no plan is refused."""
    if run not in PLANS:
        raise SystemExit(f"{run!r} has no fixed plan; the test-domain runs are "
                         f"{sorted(PLANS)}")
    return PLANS[run]


def plan_canonical(plan: Sequence[PlanRow] = TEST_PLAN) -> List[Dict[str, Any]]:
    return [r.canonical() for r in plan]


# ── the setups ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class GenerationSetup:
    name: str
    label: str                                   # the domain label of the stamp
    domain: Callable[[], DomainIR]
    problem: ProblemIR
    description_file: pathlib.Path
    test_domain: bool

    def interface(self) -> Dict[str, Any]:
        return interface_of(self.domain(), self.problem)

    def description(self) -> str:
        return self.description_file.read_text(encoding="utf-8")

    def request(self) -> WriteRequest:
        example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        return write_request(self.interface(), self.description(), example)


SETUPS = {
    "jam": GenerationSetup("jam", "coopgrid-jam-po", t5_artifacts.true_model_r2,
                           jam_fixture.PROBLEM, STIMULI / "description_jam_r2.md", False),
    "wedge": GenerationSetup("wedge", "coopgrid-wedge-po", lambda: wedge_fixture.DOMAIN,
                             wedge_fixture.PROBLEM, STIMULI / "description_wedge.md", True),
}


# ── storage ─────────────────────────────────────────────────────────────────────────────────
def _dump(data: Any) -> str:
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_dir(run: str, root: pathlib.Path = REPLIES) -> pathlib.Path:
    return root / run


def sample_path(run: str, model: str, sample: int, root: pathlib.Path = REPLIES) -> pathlib.Path:
    return run_dir(run, root) / model_slug(model) / f"s{sample:02d}.json"


def part_hashes(request: WriteRequest) -> Dict[str, str]:
    """The sha256 of each text of the write request, and the prompt hash."""
    return {"instructions": _sha(request.instructions),
            "example_interface": _sha(request.example_interface),
            "example_model": _sha(request.example_model),
            "interface": _sha(request.interface),
            "description": _sha(request.description),
            "prompt": prompt_hash(request)}


def load_request(run: str, root: pathlib.Path = REPLIES) -> WriteRequest:
    data = _read(run_dir(run, root) / "request.json")
    if data.get("kind") != "write":
        raise ValueError(f"{run}: request.json is not a write request")
    return WriteRequest(instructions=data["instructions"],
                        example_interface=data["example_interface"],
                        example_model=data["example_model"], interface=data["interface"],
                        description=data["description"])


def manifest(run: str, root: pathlib.Path = REPLIES) -> Dict[str, Any]:
    return _read(run_dir(run, root) / "manifest.json")


def _start_run(run: str, setup: GenerationSetup, models: Sequence[str],
               request: WriteRequest, live_options: Dict[str, Any],
               versions: Dict[str, str], root: pathlib.Path) -> None:
    """Write the manifest and the request once; on resume, refuse a changed request."""
    directory = run_dir(run, root)
    request_file = directory / "request.json"
    if request_file.exists():
        if load_request(run, root) != request:
            raise SystemExit(f"{run}: the stored write request differs from the current one; "
                             f"a changed prompt needs a new run")
        data = manifest(run, root)
        if data["domain"] != setup.name:
            raise SystemExit(f"{run} is a run on {data['domain']}, not {setup.name}")
        added = [m for m in models if m not in data["models"]]
        if added:
            data["models"] = data["models"] + added
            (directory / "manifest.json").write_text(_dump(data), encoding="utf-8")
        return
    directory.mkdir(parents=True, exist_ok=True)
    request_file.write_text(_dump(request.canonical()), encoding="utf-8")
    data = {"run": run, "domain": setup.name, "domain_label": setup.label,
            "hashes": part_hashes(request), "models": list(models), "options": live_options,
            "versions": versions, "date": datetime.date.today().isoformat()}
    (directory / "manifest.json").write_text(_dump(data), encoding="utf-8")


def _store_messages(directory: pathlib.Path, records: List[Dict[str, Any]]) -> None:
    """Move each call's messages into messages.json (by sha256) and keep the sha in the call."""
    path = directory / "messages.json"
    store: Dict[str, Any] = _read(path) if path.exists() else {}
    for record in records:
        messages = record.pop("messages", None)
        if messages is None:
            record["messages_sha256"] = None
            continue
        sha = _sha(json.dumps(messages, sort_keys=True))
        store.setdefault(sha, messages)
        record["messages_sha256"] = sha
    path.write_text(_dump(store), encoding="utf-8")


def _rounds(g: Generation) -> List[Dict[str, Any]]:
    return [{"answer": r.answer, "problems": list(r.problems), "disagreement": r.disagreement}
            for r in g.rounds]


def _transport_failed(call: Dict[str, Any]) -> bool:
    """Amendment 1: an error, an empty completion, or one cut at the token limit."""
    return bool(call.get("error")) or not call.get("raw_completion") or bool(call.get("cut"))


def _fallback_due(calls: List[Dict[str, Any]]) -> bool:
    first = calls[:FALLBACK_WINDOW]
    return sum(_transport_failed(c) for c in first) > FALLBACK_LIMIT


# ── the live run ────────────────────────────────────────────────────────────────────────────
def run_live(run: str, setup: GenerationSetup, models: Sequence[str], samples: Sequence[int],
             writer_factory: Callable[[str], Any], *, live_options: Dict[str, Any],
             versions: Dict[str, str], root: pathlib.Path = REPLIES,
             log: Callable[[str], None] = print) -> None:
    """Generate and store every (model, sample) not yet recorded. A `TransportError` (every
    attempt of a call failed) is recorded and the sample is skipped; any other exception
    propagates."""
    request = setup.request()
    _start_run(run, setup, models, request, live_options, versions, root)
    directory = run_dir(run, root)
    for model in models:
        writer = writer_factory(model)
        slug_dir = directory / model_slug(model)
        slug_dir.mkdir(parents=True, exist_ok=True)
        failures_file = slug_dir / "transport_failures.json"
        for sample in samples:
            path = sample_path(run, model, sample, root)
            if path.exists():
                continue
            if model in FALLBACK and _fallback_due(_calls_in_order(run, model, root)):
                log(f"{model}: more than {FALLBACK_LIMIT} of the first {FALLBACK_WINDOW} calls "
                    f"failed at the transport level; stop (Amendment 1: use {FALLBACK[model]})")
                break
            before = len(writer.records)
            try:
                g = generate(writer, request, sample, model=model, domain_label=setup.label,
                             interface=setup.interface())
            except TransportError as e:
                failed = [r.to_json() for r in writer.records[before:]]
                _store_messages(directory, failed)
                old = _read(failures_file) if failures_file.exists() else []
                old.append({"sample": sample, "error": f"{type(e).__name__}: {e}"[:1000],
                            "calls": failed})
                failures_file.write_text(_dump(old), encoding="utf-8")
                log(f"{model} s{sample:02d}: transport failure, not stored: {e}")
                continue
            calls = [r.to_json() for r in writer.records[before:]]
            for call, round_ in zip(calls, g.rounds):
                if call["answer"] != round_.answer:
                    raise AssertionError("the writer's answer is not the one the core consumed")
            _store_messages(directory, calls)
            path.write_text(_dump({"run": run, "model": model, "sample": sample,
                                   "calls": calls, "rounds": _rounds(g),
                                   "verdict": g.verdict}), encoding="utf-8")
            log(f"{model} s{sample:02d}: " + " -> ".join(
                f"{len(r.problems)} problems" if r.problems else "ok" for r in g.rounds)
                + f" ({g.verdict})")


def prepare(run: str, setup: GenerationSetup, plan: Sequence[PlanRow], *,
            options_of: Callable[[PlanRow], Dict[str, Any]], versions: Dict[str, str],
            root: pathlib.Path = REPLIES) -> pathlib.Path:
    """Write the run's manifest (the plan, the options per row, the prompt part hashes, the
    versions, the date) and its write request, and make no LLM call. Refused when the run
    directory already holds a reply."""
    directory = run_dir(run, root)
    if directory.exists() and any(directory.glob("*/s[0-9][0-9].json")):
        raise SystemExit(f"{run}: the run directory already holds replies; a prepared run is "
                         f"not prepared again")
    request = setup.request()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "request.json").write_text(_dump(request.canonical()), encoding="utf-8")
    data = {"run": run, "domain": setup.name, "domain_label": setup.label,
            "hashes": part_hashes(request), "models": [r.row for r in plan],
            "plan": plan_canonical(plan),
            "options": {r.row: options_of(r) for r in plan},
            "versions": versions, "date": datetime.date.today().isoformat()}
    (directory / "manifest.json").write_text(_dump(data), encoding="utf-8")
    return directory


def check_prepared(run: str, setup: GenerationSetup, plan: Sequence[PlanRow], *,
                   options_of: Callable[[PlanRow], Dict[str, Any]],
                   root: pathlib.Path = REPLIES) -> None:
    """The prepared manifest and request exist and equal the current sources."""
    directory = run_dir(run, root)
    if not (directory / "manifest.json").exists() or not (directory / "request.json").exists():
        raise SystemExit(f"{run}: not prepared (run --prepare first and commit its output)")
    data = manifest(run, root)
    request = setup.request()
    problems = []
    if load_request(run, root) != request:
        problems.append("the write request")
    if data["hashes"] != part_hashes(request):
        problems.append("the prompt part hashes")
    if data["domain"] != setup.name:
        problems.append("the domain")
    if data.get("plan") != plan_canonical(plan) or data["models"] != [r.row for r in plan]:
        problems.append("the plan")
    if data.get("options") != {r.row: options_of(r) for r in plan}:
        problems.append("the options")
    if problems:
        raise SystemExit(f"{run}: the prepared run differs from the current sources in "
                         + ", ".join(problems))


def run_plan(run: str, setup: GenerationSetup, plan: Sequence[PlanRow],
             writer_factory: Callable[[PlanRow], Any], *,
             options_of: Callable[[PlanRow], Dict[str, Any]], root: pathlib.Path = REPLIES,
             log: Callable[[str], None] = print) -> None:
    """Exactly the plan, row by row in its order, on a prepared run; resumes at the next missing
    sample and never asks a stored one again (`run_live`)."""
    check_prepared(run, setup, plan, options_of=options_of, root=root)
    data = manifest(run, root)
    for r in plan:
        run_live(run, setup, [r.row], r.samples, lambda _row, r=r: writer_factory(r),
                 live_options=data["options"][r.row], versions=data["versions"], root=root,
                 log=log)


def _calls_in_order(run: str, model: str, root: pathlib.Path = REPLIES) -> List[Dict[str, Any]]:
    """Every call made for a model in a run (stored samples and transport failures), in sample
    order, which is the order the run asks them in."""
    slug_dir = run_dir(run, root) / model_slug(model)
    calls: List[Tuple[int, int, Dict[str, Any]]] = []
    for path in sorted(slug_dir.glob("s[0-9][0-9].json")):
        data = _read(path)
        calls += [(data["sample"], i, c) for i, c in enumerate(data["calls"])]
    failures = slug_dir / "transport_failures.json"
    if failures.exists():
        for k, f in enumerate(_read(failures)):
            calls += [(f["sample"], 100 + k * 10 + i, c) for i, c in enumerate(f["calls"])]
    return [c for _, _, c in sorted(calls, key=lambda x: (x[0], x[1]))]


# ── replay ──────────────────────────────────────────────────────────────────────────────────
def stored_samples(run: str, model: str, root: pathlib.Path = REPLIES) -> List[Dict[str, Any]]:
    return [_read(p) for p in sorted((run_dir(run, root) / model_slug(model)).glob(
        "s[0-9][0-9].json"))]


def recorded_writer(run: str, model: str, root: pathlib.Path = REPLIES) -> RecordedWriter:
    """The stored answers of a run and model, keyed by their requests. Each request is rebuilt
    from the stored write request, the previous answer and the stored problems text; its sha256
    must equal the one the live writer recorded."""
    request = load_request(run, root)
    entries = []
    for data in stored_samples(run, model, root):
        previous: Optional[str] = None
        for call in data["calls"]:
            if call["kind"] == "write":
                key = request.key()
            else:
                assert previous is not None
                key = ReviseRequest(request, previous, call["problems"]).key()
            if _sha(key) != call["request_sha256"]:
                raise ValueError(f"{run}/{model} s{data['sample']:02d}: a rebuilt request "
                                 f"differs from the recorded one")
            entries.append((key, data["sample"], call["answer"]))
            previous = call["answer"]
    return RecordedWriter(tuple(entries))


def replay(run: str, model: str, root: pathlib.Path = REPLIES) -> List[Generation]:
    """`generate` again on every stored sample, with no LLM."""
    data = manifest(run, root)
    setup = SETUPS[data["domain"]]
    request = load_request(run, root)
    writer = recorded_writer(run, model, root)
    return [generate(writer, request, s["sample"], model=model, domain_label=setup.label,
                     interface=interface_of(setup.domain(), setup.problem))
            for s in stored_samples(run, model, root)]


# ── structure markers (ADR T9 Amendment 3: the two rules F5 and F7 measure these) ─────────────────────────────────────────────────────────────
def _skill(doc: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for s in doc["domain"]["skills"]:
        if isinstance(s, dict) and str(s.get("name", "")).lower() == name.lower():
            return s
    return None


def _groups(skill: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    """The effect lists of a skill: one per outcome, or the plain effects."""
    if skill.get("outcomes"):
        return [list(o.get("effects") or []) for o in skill["outcomes"]]
    return [list(skill.get("effects") or [])]


def _deletes_old_place(skill: Dict[str, Any]) -> bool:
    first = skill["parameters"][0]
    for effects in _groups(skill):
        adds = any(e["positive"] and e["predicate"]["name"] == "at"
                   and e["predicate"]["args"][:1] == [first] for e in effects)
        deletes = any(not e["positive"] and e["predicate"]["name"] == "at"
                      and e["predicate"]["args"] == [first, "*"] for e in effects)
        if adds and not deletes:
            return False
    return True


def _corridor_right(goto: Dict[str, Any]) -> bool:
    p1, p2 = goto["parameters"][0], goto["parameters"][1]
    refusing = {o["label"] for o in goto.get("outcomes") or []
                if not any(e["positive"] for e in o.get("effects") or [])}
    cases = [c for c in goto.get("outcome_cases") or []
             if c["distribution"].get("deterministic") in refusing and c["when"]]

    def has(case: Dict[str, Any], agent: str, place: str, other: str, other_place: str) -> bool:
        when = case["when"]
        return ({"equals": [p1, agent]} in when and {"equals": [p2, place]} in when
                and {"literal": {"name": "at", "args": [other, other_place]},
                     "positive": True} in when)

    a = [c for c in cases if has(c, "A", "handle_right", "B", "handle_left")]
    b = [c for c in cases if has(c, "B", "handle_left", "A", "handle_right")]
    return len(a) == 1 and len(b) == 1 and len(cases) == 2


def structure_markers(answer: str) -> Dict[str, Optional[bool]]:
    """`old_place_deleted` (Goto and Enter: every outcome that adds at(<first parameter>, ...)
    also deletes at(<first parameter>, *)) and `corridor_right` (Goto: exactly the two refusing
    cases with a non-empty `when`, each with the agent, the target handle and the blocker);
    None when the answer has no JSON object, lacks a skill or is malformed there."""
    out: Dict[str, Optional[bool]] = {"old_place_deleted": None, "corridor_right": None}
    try:
        doc = extract(answer)
        goto, enter = _skill(doc, "Goto"), _skill(doc, "Enter")
    except Exception:
        return out
    try:
        if goto is not None and enter is not None:
            out["old_place_deleted"] = _deletes_old_place(goto) and _deletes_old_place(enter)
    except Exception:
        pass
    try:
        if goto is not None:
            out["corridor_right"] = _corridor_right(goto)
    except Exception:
        pass
    return out


def marker_counts(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {k: sum(1 for r in rows if r[k]) for k in ("old_place_deleted", "corridor_right")}


# ── the pilot summary ───────────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=None)
def _data(domain: str) -> Tuple[Tuple[int, Tuple[Any, ...]], ...]:
    if domain != "jam":
        raise ValueError("the pilot's data check is on the development domain only")
    return tuple((d, t8_data.stream(d, PILOT_EPISODES, t8_data.JAM)) for d in PILOT_STREAMS)


def data_check(g: Generation, domain: str) -> Dict[str, Any]:
    """The fit's unexplained transitions per stream, with the first examples."""
    assert g.domain is not None and g.problem is not None
    out: Dict[str, Any] = {}
    total = 0
    for d, episodes in _data(domain):
        fit = fit_parameters(g.domain, g.problem, episodes,
                             version=ModelVersion(1, f"{g.stamp.version.label}-pilot-d{d:02d}"))
        total += fit.unexplained
        out[f"stream_{d}"] = {
            "unexplained": fit.unexplained,
            "examples": [{"episode": u.episode, "transition": u.transition, "reason": u.reason}
                         for u in fit.unexplained_examples[:EXAMPLES]]}
    out["unexplained"] = total
    return out


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 1) if values else None


#: Runs whose committed summary predates the structure markers and the maximum completion tokens
#: (pilot.json keeps them as committed); their markers are `t9_diagnostic.pilot_markers(run)`.
UNMARKED_RUNS = ("pilot1",)


def summary(run: str, root: pathlib.Path = REPLIES) -> Dict[str, Any]:
    """The pilot summary of a run: per model and sample, and totals."""
    data = manifest(run, root)
    # The test domain gets no data check (that is the grid, `tests.t9_curves`) and no structure
    # markers (they are written for the development domain).
    development = not SETUPS[data["domain"]].test_domain
    marked = development and run not in UNMARKED_RUNS
    out: Dict[str, Any] = {"domain": data["domain"], "prompt": data["hashes"]["prompt"],
                           "models": {}}
    for model in data["models"]:
        stored = {s["sample"]: s for s in stored_samples(run, model, root)}
        if not stored:
            continue
        rows = []
        for g in replay(run, model, root):
            calls = stored[g.sample]["calls"]
            row: Dict[str, Any] = {
                "sample": g.sample, "rounds": len(g.rounds),
                "first_problems": list(g.rounds[0].problems),
                "revise_problems": list(g.rounds[1].problems) if len(g.rounds) > 1 else None,
                "verdict": g.verdict, "disagreement": g.disagreement,
                "parameters": len(g.domain.parameters) if g.domain is not None else None,
                **({"data_check": data_check(g, data["domain"]) if g.usable else None}
                   if development else {}),
                **({"markers": structure_markers(g.rounds[-1].answer)} if marked else {}),
                "calls": [{"kind": c["kind"], "seconds": c["seconds"],
                           "prompt_tokens": c["prompt_tokens"],
                           "completion_tokens": c["completion_tokens"],
                           "thinking_chars": c["thinking_chars"],
                           "attempts": len(c["attempts"]), "cut": c["cut"],
                           "empty": not c["raw_completion"],
                           "parse_error": c["parse_error"] is not None} for c in calls],
            }
            rows.append(row)
        all_calls = [c for r in rows for c in r["calls"]]
        failures_file = run_dir(run, root) / model_slug(model) / "transport_failures.json"
        lost = _read(failures_file) if failures_file.exists() else []
        out["models"][model] = {
            "samples": rows,
            "totals": {
                "samples": len(rows),
                "usable_first": sum(1 for r in rows if not r["first_problems"]),
                "usable_after_revise": sum(1 for r in rows if r["verdict"] == "usable"),
                **({"consistent": sum(1 for r in rows if r["data_check"] is not None
                                      and r["data_check"]["unexplained"] == 0)}
                   if development else {}),
                "disagreements": sum(1 for r in rows if r["disagreement"]),
                "calls": len(all_calls),
                "attempts": sum(c["attempts"] for c in all_calls),
                "transport_errors": sum(c["attempts"] - 1 for c in all_calls),
                "lost_calls": sum(len(f["calls"]) for f in lost),
                "empty": sum(1 for c in all_calls if c["empty"]),
                "cut": sum(1 for c in all_calls if c["cut"]),
                "parse_errors": sum(1 for c in all_calls if c["parse_error"]),
                "seconds": round(sum(c["seconds"] for c in all_calls), 1),
                "mean_seconds": _mean([c["seconds"] for c in all_calls]),
                "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in all_calls),
                "completion_tokens": sum(c["completion_tokens"] or 0 for c in all_calls),
                "mean_completion_tokens": _mean([c["completion_tokens"] or 0
                                                 for c in all_calls]),
                "mean_thinking_chars": _mean([c["thinking_chars"] or 0 for c in all_calls]),
                **({} if run in UNMARKED_RUNS else {
                    "max_completion_tokens": max(c["completion_tokens"] or 0
                                                 for c in all_calls)}),
                **({"markers": marker_counts([r["markers"] for r in rows])} if marked else {}),
            },
        }
    return out


def summary_file(run: str, root: pathlib.Path = REPLIES) -> pathlib.Path:
    """Where `--replay --write` stores a run's summary: the pilots in pilot.json, a test-domain
    run beside its replies (`replies/<run>/summary.json`)."""
    return run_dir(run, root) / "summary.json"


def pilot_file(run: str, root: pathlib.Path = REPLIES) -> Dict[str, Any]:
    """pilot.json with this run's summary replaced (the other runs kept)."""
    data = _read(PILOT) if PILOT.exists() else {}
    data[run] = summary(run, root)
    return data


def table(run_summary: Dict[str, Any]) -> str:
    lines = ["| model | samples | usable first | usable after revise | consistent | "
             "old place deleted | corridor right | calls | transport errors | empty | cut | "
             "mean s | mean completion tokens | max completion tokens | mean thinking chars |",
             "|---|" + "---|" * 14]
    for model, m in run_summary["models"].items():
        t = m["totals"]
        marks = t.get("markers", {})
        lines.append(f"| {model} | {t['samples']} | {t['usable_first']} | "
                     f"{t['usable_after_revise']} | {t.get('consistent', '-')} | "
                     f"{marks.get('old_place_deleted', '-')} | {marks.get('corridor_right', '-')} "
                     f"| {t['calls']} | {t['transport_errors']} | {t['empty']} | {t['cut']} | "
                     f"{t['mean_seconds']} | {t['mean_completion_tokens']} | "
                     f"{t.get('max_completion_tokens', '-')} | {t['mean_thinking_chars']} |")
    return "\n".join(lines)


# ── command line ────────────────────────────────────────────────────────────────────────────
def _plan_options(row: PlanRow) -> Dict[str, Any]:
    from tests import t9_live
    return t9_live.options(temperature=row.temperature, num_ctx=row.num_ctx)


def _plan_writer(row: PlanRow) -> Any:
    from tests import t9_live
    return t9_live.build_writer(row.model, temperature=row.temperature, num_ctx=row.num_ctx)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", choices=sorted(SETUPS))
    parser.add_argument("--prepare", choices=sorted(n for n, s in SETUPS.items()
                                                    if s.test_domain))
    parser.add_argument("--run")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--test-domain-run", action="store_true")
    parser.add_argument("--replay")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.replay:
        data = manifest(args.replay)
        if SETUPS[data["domain"]].test_domain:
            s = summary(args.replay)
            print(table(s))
            if args.write:
                summary_file(args.replay).write_text(_dump(s), encoding="utf-8")
                print(f"wrote {summary_file(args.replay).relative_to(REPO)}")
            return 0
        pilots = pilot_file(args.replay)
        print(table(pilots[args.replay]))
        if args.write:
            PILOT.write_text(_dump(pilots), encoding="utf-8")
            print(f"wrote {PILOT.relative_to(REPO)}")
        return 0
    if args.prepare:
        if not args.run or args.models is not None or args.samples is not None:
            parser.error("--prepare needs --run and takes no --models or --samples (the plan "
                         "is the run's: PLANS)")
        plan = plan_of(args.run)
        setup = SETUPS[args.prepare]
        from tests import t9_live       # the versions: opt-in, asks the daemon; no LLM call
        directory = prepare(args.run, setup, plan, options_of=_plan_options,
                            versions=t9_live.versions())
        print(f"prepared {directory.relative_to(REPO)}; prompt hash "
              f"{prompt_hash(setup.request())}; no LLM call was made")
        return 0
    if not args.live or not args.run:
        parser.error("--live needs --run (or use --prepare or --replay RUN)")
    setup = SETUPS[args.live]
    request = setup.request()
    print(f"domain {setup.name}; prompt hash {prompt_hash(request)}")
    if setup.test_domain and not args.test_domain_run:
        print("refused: the test-domain run is made once; it needs --test-domain-run")
        return 2
    if setup.test_domain:
        if args.models is not None or args.samples is not None:
            parser.error("a test-domain run runs exactly its plan (PLANS): no --models or "
                         "--samples")
        run_plan(args.run, setup, plan_of(args.run), _plan_writer, options_of=_plan_options)
        return 0
    if not args.models:
        parser.error("--live on the development domain needs --models")
    from tests import t9_live           # the opt-in DSPy writer; raises without MAAOS_LIVE_LM=1
    samples = range(1, (args.samples or 10) + 1)
    run_live(args.run, setup, args.models, samples, t9_live.build_writer,
             live_options=t9_live.options(), versions=t9_live.versions())
    return 0


if __name__ == "__main__":
    sys.exit(main())
