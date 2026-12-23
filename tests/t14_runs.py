"""Phase T14 runs: the requests, the stored answers and the command line (not a test module).

ADR `docs/decisions/T14_HYBRID_PROPOSALS.md`, decision 5, "Incomplete runs and the cap", "Mandatory
runs" and "Data, arms and budgets". From the repository root, in this order:

    MAAOS_LIVE_LM=1 python -B -m tests.t14_runs --live development --name NAME --rows ROW [ROW ...]
    python -B -m tests.t14_runs --development            development.json
    (the freeze commit)
    MAAOS_LIVE_LM=1 python -B -m tests.t14_runs --live validation
    (the commit of its replies)
    python -B -m tests.t14_runs --validate --usd-in X --usd-out Y        validation.json
    (its commit, then the owner's approval)
    python -B -m tests.t14_runs --protocol --approved YYYY-MM-DD [--final-cap N]
                                [--despite READING ...]                  protocol.json
    (its commit)
    MAAOS_LIVE_LM=1 python -B -m tests.t14_runs --live final
    (the commit of its replies)
    python -B -m tests.t14_runs --raw a | b              the runs, replayed from the answers
    (the commit of the raw files)
    python -B -m tests.t14_runs --evaluate a | b         adds the block `evaluation`
    (the commit of the evaluated files)
    python -B -m tests.t14_runs --gate --given 1=met 2=met 3=met 4=met

    python -B -m tests.t14_runs --list ROW [ROW ...]     the rows of a development choice
    python -B -m tests.t14_runs --scripted DIR           every step above in DIR, on small open sets
                                                         and with a scripted writer
    --workers N     processes of an offline step (`tests.t13_runs`)
    --out DIR       an offline step writes into DIR and reads the committed files: a regeneration
    --stopped-run   for --validate, --raw and --evaluate, once the owner has decided on a run that
                    stopped: they refuse it otherwise
    --stand-in [small | large]
                    with --out: the open sets of --scripted; nothing has to be committed

ROW is `<base>/<stream or training seed>/<episodes>[/<starts>]`: `jam/0/100/0,8` or `G12/0/20`. A
start is given by its place in the list of the base's start documents (`--list` prints them); none
named: all of them.

One request. `Answers` is the writer of every run, live or replayed: an answer is looked up by the
sha256 of its request and its sample number, and what is not there is given by `ask`. In a live run
that is a `Sender`: it sends the request once, and only when the calls counted so far and one call
with its two retries still fit under the cap. In a replay it refuses. So a live run and its replay
are one code path (`llm_runs`), and an equal request serves every run that needs it.

When the provider does not answer (Amendment 3). An attempt that follows a failed one waits first
(`WAITS`). When `IN_A_ROW` requests in a row have no answer because of the transport the run stops:
nothing more is sent, the walk goes on as after the cap, and what needs an unsent request is
incomplete with that reason. A stopped run is not resumed.

What a file says of an error. The text of an exception of the writer, the library or the provider
can name the account, and the repository is public: it goes to the progress output and into no file.
A file has the closed form of `error_said`: the exception's type, a kind of `ERROR_KINDS` and an
HTTP status. An exception of the progress output itself stops nothing.

The files of a run, in `replies/`. Every line is on the disk before the search goes on.

    <run>_header.json   the plan, the start documents by sha256, model, options, prompt, versions
    <run>_sent.jsonl    one line per request before it is sent, with the calls reserved for it
    <run>.jsonl         one line per request, in the order sent: what came back, or why nothing did
    <run>_runs.jsonl    one line per run of an LLM arm as it was made; at the end `finished`, and
                        `stopped` with the reason or null

A line of `_sent` without its line in `<run>.jsonl` is a request in flight when the process died: it
counts with all the calls reserved for it. A run whose file ends without `finished` was broken off:
it is a stopped run too. Its replay makes every run of the plan all the same, and those that miss an
answer are incomplete.

What is refused. `--live`: without `MAAOS_LIVE_LM=1`; a run that has a file; two live commands at a
time; a Wedge model in a development run; a stand-in. Validation and final: a frozen
module (`FROZEN`) that is not committed or differs from HEAD. `--protocol`: without the date of the
owner's approval; a cap below the registered one; when the stop rule reads `stop` or a projection
does not read `fits` against that cap, without `--despite` and exactly those readings. Final:
`protocol.json` or `validation.json` not committed or changed, a module, a constant or a start
document that is not the protocol's, an approval that does not name the readings. An offline step:
inputs that are not committed, a replay that differs from a stored line, a stopped run without
`--stopped-run`. Nothing is written over an existing file, except that an evaluation adds its block
to its raw file. A set opens only behind `opened_for`.

The cap of the final run is the registered 2,200, or the larger one the owner approved
(`--protocol --final-cap N`). It is in `protocol.json` with the registered one and the date of the
approval; the final run and every step after it take it from there. Nothing else of the plan can be
changed.

Seconds of live calls are data. Seconds of our own processes are printed and are in no file.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import functools
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import time
import typing
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pomdp import hybrid as H
from pomdp import learn as L
from pomdp import patch as P
from pomdp import score as S
from pomdp.fit import Episode
from pomdp.generation import canonical_key
from pomdp.repair import (
    AnyRepairRequest,
    RepairReviseRequest,
    repair_messages_of,
    repair_prompt_hash,
)
from tests import t8_data
from tests import t13_data as D
from tests import t13_eval as E
from tests import t13_runs as T13
from tests import t14_data as X
from tests import t14_eval as T
from tests.t12_corpus import base_document
from tests.t13_runs import Injection, Interned, Refused, in_order

Json = Dict[str, Any]
ROOT = T13.ROOT
RESULTS = pathlib.Path("docs/thesis/results/t14")
REPLIES = "replies"
DEVELOPMENT_FILE, VALIDATION_FILE = "development.json", "validation.json"
PROTOCOL_FILE = "protocol.json"
RAW = {"a": "final_wedge.json", "b": "final_generated.json"}
FORMAT = "maaos-t14/1"
LIVE_ENV = "MAAOS_LIVE_LM"
MODEL = "gemma4:31b-cloud"
#: What the freeze fixes: the modules of the phase and the live binding, then T13's list.
FROZEN = tuple(dict.fromkeys((
    "pomdp/hybrid.py", "pomdp/repair.py", "tests/t14_data.py", "tests/t14_eval.py",
    "tests/t14_runs.py", "tests/t9_live.py", *T13.FROZEN)))

# ── the arms ────────────────────────────────────────────────────────────────────────────────
#: The LLM arms of decision 5 in the order they run on a row: their rule, and whether the
#: statistical proposer takes part.
LLM_ARMS: Mapping[str, Tuple[str, bool]] = {
    "L": (H.FIRST_VALID, False), "LS": (H.ORDER, False), "H": (H.ORDER, True),
    "HT": (H.PREFERENCE, True)}
S_ARM = "S"
FACTOR = 19


# ── the plans ───────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Source:
    """Where the rows of a set come from: a set of `tests.t14_data`, or development data. `domain`
    is the door domain, None for generated models; `test` are the test streams of a door domain."""
    data: str
    domain: Optional[str] = None
    test: Tuple[int, ...] = ()
    test_episodes: int = 0


@dataclass(frozen=True)
class Part:
    """The rows of one set at one size: every unit (a stream, or the index of a model) with its
    training seeds (one 0 for a stream) and the roles of the starts that run on each. `starts`: the
    ids that take part, None for all."""
    set: str
    units: Tuple[int, ...]
    seeds: Tuple[Tuple[int, Tuple[str, ...]], ...]
    size: int
    starts: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class Stage:
    name: str
    mandatory: bool
    parts: Tuple[Part, ...]


@dataclass(frozen=True)
class Plan:
    """What a live run asks for, in its order, and the most calls it may send."""
    name: str
    cap: int
    sources: Tuple[Tuple[str, Source], ...]
    stages: Tuple[Stage, ...]

    def source(self, name: str) -> Source:
        return dict(self.sources)[name]

    def units(self, name: str, mandatory: bool = False) -> Tuple[int, ...]:
        """The streams or models of a set, in order of first occurrence."""
        return tuple(dict.fromkeys(u for s in self.stages if s.mandatory or not mandatory
                                   for p in s.parts if p.set == name for u in p.units))


@dataclass(frozen=True)
class Row:
    """A start document on an evidence set at a size: the four LLM arms and S run on it. The start
    with its role, the independent unit, the evidence set, the size; `unit_number` is the stream or
    the model's index, and the sample number of every request of the row."""
    stage: str
    mandatory: bool
    set: str
    start: str
    role: str
    unit: str
    evidence: str
    size: int
    unit_number: int
    seed: int

    @property
    def sample(self) -> int:
        return self.unit_number

    @property
    def key(self) -> Tuple[str, str, int]:
        return self.start, self.evidence, self.size

    def named(self) -> Json:
        return {"stage": self.stage, "set": self.set, "start": self.start,
                "evidence": self.evidence, "size": self.size}


GATED, EVERY = (E.NEW, E.NULL), (E.NEW, E.KNOWN, E.NULL)
JAM, GENERATED = "Jam", "generated"
#: The names of the stages of the final run, in the ADR's order.
STAGES = ("mandatory, 100 episodes", "mandatory, 20 episodes", "exploratory, null starts",
          "regression, known cases")


def final_plan(name: str, cap: int, a: Source, b: Source, *, streams: Sequence[int],
               models: Sequence[int], seeds: Sequence[int], null_size: int,
               regression: Sequence[int], a_starts: Optional[Tuple[str, ...]] = None,
               b_starts: Optional[Tuple[str, ...]] = None) -> Plan:
    """The four stages: B before A; on B the injected starts have the first training seed and the
    null starts all of them."""
    def on_a(size: int, roles: Tuple[str, ...], units: Sequence[int]) -> Part:
        return Part("A", tuple(units), ((0, roles),), size, a_starts)

    def on_b(size: int) -> Part:
        return Part("B", tuple(models), tuple((k, GATED if k == seeds[0] else (E.NULL,))
                                              for k in seeds), size, b_starts)
    return Plan(name, cap, (("A", a), ("B", b)), (
        Stage(STAGES[0], True, (on_b(100), on_a(100, GATED, streams))),
        Stage(STAGES[1], True, (on_b(20), on_a(20, GATED, streams))),
        Stage(STAGES[2], False, (
            Part("B", tuple(models), ((seeds[0], (E.NULL,)),), null_size, b_starts),
            on_a(null_size, (E.NULL,), streams))),
        Stage(STAGES[3], False, (on_a(100, (E.KNOWN,), regression),))))


def validation_plan(name: str, cap: int, jam: Source, generated: Source, models: Sequence[int],
                    starts: Optional[Tuple[str, ...]] = None) -> Plan:
    return Plan(name, cap, ((JAM, jam), (GENERATED, generated)), (Stage("validation", False, (
        Part(JAM, (0,), ((0, EVERY),), 100, starts),
        Part(GENERATED, tuple(models), ((0, EVERY),), 100, starts))),))


VALIDATION = validation_plan("validation", 110, Source(X.VALIDATION, "jam"), Source(X.VALIDATION),
                             range(300, 303))
FINAL = final_plan("final", 2200, Source(X.FINAL_A, "wedge", tuple(X.TEST_STREAMS), 500),
                   Source(X.FINAL_B, test_episodes=500), streams=X.TRAINING_STREAMS,
                   models=range(400, 420), seeds=range(3), null_size=500, regression=range(5))
DEVELOPMENT_CAP = 50
REGISTERED = {"validation": VALIDATION, "final": FINAL}

_WEDGE = Source(D.DEVELOPMENT, "wedge", (10, 11), 40)
_OPEN = Source(D.DEVELOPMENT, test_episodes=60)
#: Small open sets in the place of the two closed runs, never live: development data, Wedge's stored
#: streams among them.
STAND_INS: Mapping[str, Mapping[str, Plan]] = {
    "small": {
        "validation": validation_plan(
            "stand-in validation", 60, Source(D.DEVELOPMENT, "jam"), _OPEN, (1,),
            ("R3:Enter:arrived:+:at(agent,goal)", "G1:true", "G1:R1:Coax/outcome:vey(u)",
             "G1:R3:Coax:took:+:brim(u)")),
        "final": final_plan(
            "stand-in final", 200, _WEDGE, _OPEN, streams=(0,), models=(8, 26), seeds=(0, 1),
            null_size=50, regression=(0,),
            a_starts=("R3:ClearJam:freed:-:wedged(door)", "R1:ClearJam/outcome:wedged(door)"),
            b_starts=("G8:true", "G8:R3:Swap:shifted:+:vey(w,r)", "G26:true",
                      "G26:R1:Nudge/outcome:vey(w)"))},
    "large": {
        "validation": validation_plan("stand-in validation, large", 300,
                                      Source(D.DEVELOPMENT, "jam"), _OPEN, (1, 8, 11)),
        "final": final_plan(
            "stand-in final, large", 1200, _WEDGE, _OPEN, streams=(0, 1, 2),
            models=(4, 5, 8, 11, 19), seeds=(0, 1, 2), null_size=500, regression=(0,))}}


def registered(plan: Plan) -> bool:
    """One of the two plans of the ADR; the final one with its cap or a larger one (`capped`)."""
    final = REGISTERED["final"]
    return plan == REGISTERED["validation"] or (
        plan.cap >= final.cap and dataclasses.replace(plan, cap=final.cap) == final)


def check_plan(plan: Plan) -> None:
    """A closed set of `tests.t14_data` is asked for by a registered plan and by no other."""
    if any(s.data in X.SETS for _, s in plan.sources) and not registered(plan):
        raise ValueError(f"the plan {plan.name!r} asks for a closed set and is not registered")


#: The training seeds of T13's generated sets.
_T13_SEEDS = {D.DEVELOPMENT: 10, D.VALIDATION: 5, D.FINAL_B: 10}
_ROW = re.compile(r"(jam|G\d+)/(\d+)/(\d+)(?:/(\d+(?:,\d+)*))?")


def development_plan(specs: Sequence[str]) -> Plan:
    """The rows of a command line. Jam's development streams and T13's generated models with their
    seeds; no development request shows a Wedge model."""
    sources = {JAM: Source(D.DEVELOPMENT, "jam"), GENERATED: Source(D.DEVELOPMENT)}
    parts = []
    for spec in specs:
        found = _ROW.fullmatch(spec)
        if found is None:
            raise Refused(f"{spec!r} is not a row <jam or G<i>>/<stream or seed>/<episodes>"
                          f"[/<starts>]; Wedge is not for development requests")
        base, number, size = found[1], int(found[2]), int(found[3])
        unit = number if base == "jam" else int(base[1:])
        name, seed = (JAM, 0) if base == "jam" else (GENERATED, number)
        streams = D.LOOP_SETS[D.DEVELOPMENT, "jam"]
        try:
            most = (streams.streams if base == "jam" else _T13_SEEDS[D.set_of_model(unit)])
        except ValueError as e:
            raise Refused(str(e)) from e
        if number >= most or not 1 <= size <= streams.episodes:
            raise Refused(f"{spec!r}: no such stream, training seed or size in T13's sets")
        listed = starts_of(sources[name], unit, None)
        places = range(len(listed)) if found[4] is None else map(int, found[4].split(","))
        try:
            ids = tuple(listed[k].start.id for k in places)
        except IndexError as e:
            raise Refused(f"{spec!r}: {base} has {len(listed)} start documents") from e
        parts.append(Part(name, (unit,), ((seed, EVERY),), size, ids))
    return Plan("development", DEVELOPMENT_CAP, tuple(sources.items()),
                (Stage("development", False, tuple(parts)),))


# ── rows, start documents, evidence ─────────────────────────────────────────────────────────
def token(source: Source, opened: FrozenSet[str]) -> Optional[str]:
    """What `tests.t14_data` asks for a closed set: its own name, when the command may open it."""
    return source.data if source.data in opened else None


def _t13_token(index: int) -> Optional[str]:
    """T13's validation and final models have been inspected: they are development data now."""
    name = D.set_of_model(index)
    return None if name == D.DEVELOPMENT else name


@functools.lru_cache(maxsize=None)
def _starts(source: Source, unit: Optional[int], allow: Optional[str]) -> Tuple[Injection, ...]:
    if source.domain is not None:
        return (T13.door_injections(source.domain) if source.data == D.DEVELOPMENT
                else X.door_starts(source.data, source.domain, allow))
    assert unit is not None
    return (T13.model_injections(unit, _t13_token(unit)) if source.data == D.DEVELOPMENT
            else X.model_starts(unit, allow))


def starts_of(source: Source, unit: int, allow: Optional[str]) -> Tuple[Injection, ...]:
    """The start documents of a unit: a door domain has one list for all its streams."""
    return _starts(source, None if source.domain is not None else unit, allow)


@functools.lru_cache(maxsize=4)
def episodes_of(source: Source, unit: int, seed: int, size: int, allow: Optional[str]
                ) -> Tuple[Episode, ...]:
    """The training episodes of an evidence set: a smaller size is a prefix of a larger one."""
    if source.domain is not None:
        return (D if source.data == D.DEVELOPMENT else X).stream(source.data, source.domain, unit,
                                                                 size, allow)
    if source.data == D.DEVELOPMENT:
        return D.generated_training(unit, seed, size, _t13_token(unit))
    return X.generated_training(unit, seed, size, allow)


def listed(plan: Plan, opened: FrozenSet[str]) -> Dict[str, List[Json]]:
    """The start documents of every set, as the header and the protocol list them."""
    out: Dict[str, List[Json]] = {}
    for name, source in plan.sources:
        units = plan.units(name)
        out[name] = [i.listed() for u in (units if source.domain is None else units[:1])
                     for i in starts_of(source, u, token(source, opened))]
    return out


def rows_of(plan: Plan, starts: Mapping[str, Sequence[Json]]) -> List[Row]:
    """The rows of a plan in its order: by stage, set, unit, evidence set and start."""
    out = []
    for stage in plan.stages:
        for part in stage.parts:
            door = plan.source(part.set).domain is not None
            for unit in part.units:
                name = f"stream {unit}" if door else f"G{unit}"
                for seed, roles in part.seeds:
                    out += [Row(stage.name, stage.mandatory, part.set, s["id"], s["role"], name,
                                name if door else f"{name} seed {seed}", part.size, unit, seed)
                            for s in starts[part.set] if s["role"] in roles
                            and (door or s["id"].startswith(f"{name}:"))
                            and (part.starts is None or s["id"] in part.starts)]
    if len({r.key for r in out}) != len(out):
        raise Refused(f"the plan {plan.name!r} holds a row twice")
    return out


def bench_of(plan: Plan, row: Row, opened: FrozenSet[str]) -> H.Bench:
    """What the runs of a row are made from: the start document and the training episodes."""
    source = plan.source(row.set)
    allow = token(source, opened)
    start = next(i for i in starts_of(source, row.unit_number, allow) if i.start.id == row.start)
    episodes = episodes_of(source, row.unit_number, row.seed, row.size, allow)
    if len(episodes) != row.size:
        raise Refused(f"{row.key}: {len(episodes)} training episodes")
    return H.Bench(start.document, S.Evidence(S.start_model(start.document), episodes))


# ── one request ─────────────────────────────────────────────────────────────────────────────
Key = Tuple[str, int]
#: Why a request has no answer; the reason of the incomplete runs that need it.
NOT_SENT, NO_TRANSPORT = "not sent: cap", "transport error"
STOPPED, IN_FLIGHT = "the live run stopped", "in flight when the live run stopped"
#: Amendment 3: the seconds to wait after the first and the second failed attempt of a request, and
#: the number of requests in a row without an answer because of the transport that stops a run.
WAITS, IN_A_ROW = (60, 600), 3
OUTAGE = f"{IN_A_ROW} requests in a row without an answer because of the transport"
NOT_ASKED = f"not sent: {OUTAGE}"
UNSENT = (NOT_SENT, NOT_ASKED)
#: `tests.t9_live` on a round with another number of LM calls than one: nothing is known of the
#: messages of the others.
_SEVERAL_CALLS = "LM calls in one round"


#: The kinds of error a file knows.
ERROR_KINDS = ("usage limit", "HTTP status", "timeout", "connection", "layout", "interrupted",
               "other")
_STATUS = re.compile(r"(?:status(?:[ _]code)?|http(?:/[\d.]+)?|(?:client|server) error|error code)"
                     r"\W{0,4}([1-5]\d\d)\b")


def error_said(text: Optional[str]) -> Optional[Json]:
    """What a file says of an exception, given as `<type name>: <message>`: the name, a kind and an
    HTTP status. Nothing of the message is in it: it can hold the name of the account."""
    if text is None:
        return None
    name, _, message = text.partition(":")
    # LiteLLM calls many errors `APIConnectionError`: a type named in the message says nothing
    said = re.sub(r"\w+(?:error|exception)\b", "", message.lower())
    status = _STATUS.search(said)
    kind = ("interrupted" if name in ("KeyboardInterrupt", "SystemExit") else
            "layout" if name == "LayoutMismatch" else
            "usage limit" if "usage limit" in said else
            "HTTP status" if status else
            "timeout" if "timeout" in name.lower() or re.search("time(?:d )?out", said) else
            "connection" if name.startswith("Connection") or "connect" in said else "other")
    return {"type": name if name.isidentifier() else None, "kind": kind,
            "status": int(status[1]) if status else None}


def _t9() -> Any:
    from tests import t9_live
    return t9_live


class Answers:
    """The writer behind every run: the stored line of a request where there is one, else the line
    `ask` gives, which is kept. A line without an answer raises `NoAnswer`, every time it is asked
    for. `asked` lists what the runs asked for, in order."""

    def __init__(self, lines: Mapping[Key, Json],
                 ask: Callable[[AnyRepairRequest, Json], Json]) -> None:
        self.lines, self.ask = dict(lines), ask
        self.asked: List[Json] = []

    def __call__(self, request: AnyRepairRequest, needed: Json) -> str:
        key = needed["request_sha256"], needed["sample"]
        self.asked.append(needed)
        if key not in self.lines:
            self.lines[key] = self.ask(request, needed)
        line = self.lines[key]
        if line["answer"] is None:
            raise H.NoAnswer(line["no answer"])
        return line["answer"]


#: What a stored line says of the request and of the run that first needed it.
NEEDED = ("stage", "set", "start", "evidence", "size", "arm", "round", "kind", "request_sha256",
          "sample")


class Asking:
    """The writer of one run: it says of each request which run needs it and in which round."""

    def __init__(self, answers: Answers, row: Row, arm: str) -> None:
        self.answers, self.named, self.round = answers, {**row.named(), "arm": arm}, 0

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str:
        revise = isinstance(request, RepairReviseRequest)
        self.round += not revise
        return self.answers(request, {
            **self.named, "round": self.round, "kind": "repair_revise" if revise else "repair",
            "request_sha256": repair_prompt_hash(request), "sample": sample})


def llm_runs(bench: H.Bench, row: Row, answers: Answers) -> Iterator[Tuple[str, H.HybridRun]]:
    """The four LLM arms on a row, one after the other: the one code path of the live run, of its
    replay and of the scripted run."""
    for arm, (rule, statistical) in LLM_ARMS.items():
        yield arm, H.search(bench, evidence_name(row), rule=rule, statistical=statistical,
                            writer=Asking(answers, row, arm), sample=row.sample, factor=FACTOR)


def evidence_name(row: Row) -> str:
    return f"{row.evidence}, {row.size} episodes"


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_line(row: Row, arm: str, run: H.HybridRun) -> Json:
    """A run as it was made: what its replay is compared with."""
    return {**row.named(), "arm": arm, "requests": [x for r in run.rounds for x in r.requests],
            "answers": [text_sha(x) for r in run.rounds for x in r.answers],
            "operations": [json.loads(s.key) for s in run.steps],
            "entries": [s.entry for s in run.steps], "document": text_sha(run.lineage.text),
            "end": run.end, "incomplete": run.incomplete}


# ── the files of a live run, and the cap ────────────────────────────────────────────────────
HEADER, SENT, REPLY, RUNS = "_header.json", "_sent.jsonl", ".jsonl", "_runs.jsonl"


def names_of(run: str) -> Tuple[str, ...]:
    return tuple(f"{REPLIES}/{run}{end}" for end in (HEADER, SENT, REPLY, RUNS))


class Files:
    """The files of a new run. A line is flushed to the disk before `add` returns, and what it
    returns is what a reader of the file gets."""

    def __init__(self, directory: pathlib.Path, run: str, header: Json) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in names_of(run):
            if (directory.parent / name).exists():
                raise Refused(f"{name} exists: a run is made once")
        with open(directory / f"{run}{HEADER}", "x", encoding="utf-8") as f:
            f.write(T13.dump(header))
        self._open = {end: open(directory / f"{run}{end}", "x", encoding="utf-8")
                      for end in (SENT, REPLY, RUNS)}

    def add(self, end: str, line: Json) -> Json:
        text = json.dumps(line, sort_keys=True, separators=(",", ":"),
                          default=lambda x: type(x).__name__)
        f = self._open[end]
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())
        found: Json = json.loads(text)
        return found

    def close(self) -> None:
        for f in self._open.values():
            f.close()


class Waiting:
    """Stands in the place of the writer's `lm`, and waits before an attempt that follows a failed
    one. It relies on two facts of `tests.t9_live.LiveRepairWriter.complete`: every attempt begins
    with one `self.lm.copy(...)`, before its clock starts, so a wait is in no measured second; and
    the attempts in the request's record at that moment are its failed ones, because an exception
    after the LM answered ends the request."""

    def __init__(self, writer: Any, wait: Callable[[float], Any]) -> None:
        self.writer, self.wait, self.lm = writer, wait, writer.lm
        self.asked: List[int] = []                  # the waits of the request being sent
        writer.lm = self

    def copy(self, **kwargs: Any) -> Any:
        failed = len(self.writer.records[-1].attempts)
        if failed:
            self.asked.append(WAITS[failed - 1])
            self.wait(self.asked[-1])
        return self.lm.copy(**kwargs)


class Sender:
    """Sends a request that has no line yet, when the run has not stopped and the request still fits
    under the cap with its retries, and stores what came back. `calls` are the calls counted so far,
    those of earlier runs under the same cap (`before`) included. From the moment a request is sent
    until its line is stored, all the calls it may make are counted, so whatever fails, the count is
    never below the calls made.

    A request ends in one of four ways. It has an answer, possibly an empty one. The transport
    failed and the retries are used: no answer. The binding objected (`LayoutMismatch`) and the
    messages sent were the request's own: what came back is the answer. Anything else: what is
    known is stored with all the reserved calls, and the error stops the command.

    `failed` counts the requests in a row that the transport left without an answer. At `IN_A_ROW`
    the run has stopped, and no request changes the count any more."""

    def __init__(self, files: Files, writer: Any, cap: int, before: int,
                 wait: Callable[[float], Any], show: Callable[[str], None]) -> None:
        self.files, self.writer, self.cap, self.show = files, writer, cap, show
        self.calls, self.failed = before, 0
        self.waiting = Waiting(writer, wait)
        self.number = 0
        self.reserve = 1 + _t9().TRANSPORT_RETRIES

    def __call__(self, request: AnyRepairRequest, needed: Json) -> Json:
        self.number += 1
        line: Json = {"number": self.number, **needed}
        if self.stopped or self.calls + self.reserve > self.cap:
            return self.files.add(REPLY, {**line, "calls": 0, "attempts": [], "answer": None,
                                          "no answer": NOT_ASKED if self.stopped else NOT_SENT})
        self.files.add(SENT, {**line, "reserved": self.reserve})
        self.calls += self.reserve
        answer, no_answer, error, stop = self._sent(request, needed["sample"])
        record = self.writer.records[-1] if self.writer.records else None
        attempts = [{"attempt": a["attempt"], "seconds": a["seconds"],
                     "error": error_said(a["error"])}
                    for a in (record.attempts if record is not None else ())]
        calls = len(attempts) if stop is None else max(self.reserve, len(attempts))
        handed = None if answer is None else answer.encode("utf-8", "replace").decode("utf-8")
        got = {name: getattr(record, name, None) for name in (
            "model", "options", "raw_completion", "thinking_chars", "finish_reason", "cut",
            "seconds", "prompt_tokens", "completion_tokens")}
        stored = self.files.add(REPLY, {
            **line, **got, "calls": calls, "attempts": attempts, "waits": self.waiting.asked,
            "answer": handed, "answer changed": handed != answer, "no answer": no_answer,
            "error": error_said(error)})
        self.calls += calls - self.reserve
        self.failed = self.failed + 1 if no_answer == NO_TRANSPORT else 0
        if error is not None:
            self.show(f"request {self.number}: {error}")
        if stop is not None:
            raise stop
        return stored

    @property
    def stopped(self) -> bool:
        return self.failed == IN_A_ROW

    def _sent(self, request: AnyRepairRequest, sample: int
              ) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[BaseException]]:
        """The answer, why there is none, the error as `<type name>: <message>` (for the progress
        output alone), and the exception that stops the command."""
        t9 = _t9()
        self.writer.records.clear()
        self.waiting.asked.clear()
        try:
            answer = self.writer.complete(request, sample)
            if not isinstance(answer, str):
                raise TypeError(f"the writer gave {type(answer).__name__} as an answer")
            return answer, None, None, None
        except t9.TransportError as e:
            return None, NO_TRANSPORT, e.record.attempts[-1]["error"], None
        except t9.LayoutMismatch as e:
            record = self.writer.records[-1]
            if record.messages == repair_messages_of(request) and _SEVERAL_CALLS not in str(e):
                return record.answer or "", None, f"LayoutMismatch: {e}", None
            return None, STOPPED, f"LayoutMismatch: {e}", e
        except BaseException as e:                              # an interrupt is stored as well
            return None, STOPPED, f"{type(e).__name__}: {e}", e


def lines_of(text: str) -> List[Json]:
    """The lines of a file. A last line that was cut while it was written is left out."""
    whole = text.split("\n")[:-1]
    try:
        return [json.loads(x) for x in whole]
    except json.JSONDecodeError as e:
        raise Refused(f"a stored line cannot be read: {e}") from e


def calls_counted(sent: Iterable[Json], replies: Iterable[Json]) -> int:
    """The calls of a run against its cap; a request without its reply counts with its reserve."""
    known = {x["number"]: x["calls"] for x in replies}
    return sum(known.values()) + sum(x["reserved"] for x in sent if x["number"] not in known)


_DEVELOPMENT = re.compile(r"(development_[a-z0-9-]+)(?:_header\.json|(?:_sent|_runs|)\.jsonl)")


def development_runs(directory: pathlib.Path) -> Dict[str, int]:
    """Every development run in a directory of replies, with its calls."""
    found = {m[1] for p in (directory.iterdir() if directory.is_dir() else ())
             if (m := _DEVELOPMENT.fullmatch(p.name))}

    def read(run: str, end: str) -> List[Json]:
        path = directory / f"{run}{end}"
        return lines_of(path.read_text(encoding="utf-8")) if path.exists() else []
    return {run: calls_counted(read(run, SENT), read(run, REPLY)) for run in sorted(found)}


@contextlib.contextmanager
def alone(directory: pathlib.Path) -> Iterator[None]:
    """One process at a time writes replies into a directory: the count of a cap is its own."""
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    handle = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise Refused(f"another run is writing into {directory}") from e
        yield
    finally:
        os.close(handle)


def make_run(directory: pathlib.Path, run: str, plan: Plan, opened: FrozenSet[str], writer: Any,
             facts: Json, *, wait: Callable[[float], Any], show: Callable[[str], None] = print
             ) -> None:
    """The live run: every row of the plan in its order, with a writer that sends. `facts` are the
    header's: versions and module hashes; `wait` waits a number of seconds; `show` takes a line of
    progress, and an exception of it (a closed pipe) does not stop the run. After the cap, and after
    a stop, the walk goes on: what has its answers is completed, the rest is recorded as
    incomplete."""
    check_plan(plan)
    starts = listed(plan, opened)
    rows = rows_of(plan, starts)
    begin = time.perf_counter()
    with alone(directory):
        before = (sum(development_runs(directory).values()) if plan.name == "development" else 0)
        files = Files(directory, run, {
            "format": FORMAT, "run": run, "plan": as_json(plan), "starts": starts,
            "rows": len(rows), "calls before": before, **asked_with(), **facts})

        def told(text: str) -> None:
            with contextlib.suppress(Exception):
                show(text)

        def waited(seconds: float) -> None:
            told(f"an attempt failed, {seconds:.0f} s until the next one: "
                 f"{writer.records[-1].attempts[-1]['error']}")
            wait(seconds)
        sender = Sender(files, writer, plan.cap, before, waited, told)
        answers = Answers({}, sender)
        try:
            for k, row in enumerate(rows):
                for arm, made in llm_runs(bench_of(plan, row, opened), row, answers):
                    files.add(RUNS, run_line(row, arm, made))
                told(f"{k + 1} of {len(rows)}: {row.start} on {evidence_name(row)}; "
                     f"{sender.calls - before} calls sent, {plan.cap - sender.calls} left under "
                     f"the cap, {time.perf_counter() - begin:.0f} s")
            files.add(RUNS, {"finished": len(rows), "stopped": OUTAGE if sender.stopped else None})
            if sender.stopped:
                told(f"the run stopped: {OUTAGE}. It is reported to the project owner before "
                     f"anything of it is evaluated")
        finally:
            files.close()


def asked_with() -> Json:
    """What every request has in common."""
    return {"model": MODEL, "options": _t9().repair_options(), "prompt": H.PROMPT,
            "prompt sha256": text_sha(H.INSTRUCTIONS_H1), "transport": {
                "attempts a request": 1 + _t9().TRANSPORT_RETRIES,
                "seconds waited after a failed attempt": list(WAITS),
                "requests in a row without an answer that stop a run": IN_A_ROW}}


# ── the stored answers, and their replay ────────────────────────────────────────────────────
@dataclass(frozen=True)
class Stored:
    """The files of a live run as read: the lines of its requests, those in flight at its end
    included, and of its runs; whether it finished its walk; and why it stopped, if it did."""
    name: str
    header: Json
    requests: Tuple[Json, ...]
    runs: Tuple[Json, ...]
    finished: bool
    stopped: Optional[str]
    calls: int
    sha256: Mapping[str, str]

    @property
    def by_key(self) -> Dict[Key, Json]:
        return {(x["request_sha256"], x["sample"]): x for x in self.requests}


def stored_run(run: str, read: Callable[[str], str]) -> Stored:
    """Reads and checks the files of a run."""
    texts = {name: read(name) for name in names_of(run)}
    head, sent, replies, runs = names_of(run)
    header: Json = json.loads(texts[head])
    lines, before, made = (lines_of(texts[n]) for n in (replies, sent, runs))
    asked = {x["number"]: x for x in before}
    if ([x["number"] for x in lines] != list(range(1, len(lines) + 1))
            or [x["number"] for x in before] != sorted(asked)):
        raise Refused(f"{run}: the requests are not numbered from 1 on")
    failed = 0
    for x in lines:
        needed = {k: v for k, v in asked.get(x["number"], {}).items() if k != "reserved"}
        if (x["no answer"] in UNSENT) != (not needed) or any(x[k] != v
                                                               for k, v in needed.items()):
            raise Refused(f"{run}: request {x['number']} is not the one that was sent")
        if (x["answer"] is None) != (x["no answer"] is not None) or (
                x["answer"] is not None and x["calls"] != len(x["attempts"])):
            raise Refused(f"{run}: the line of request {x['number']} contradicts itself")
        if (x["no answer"] == NOT_ASKED) != (failed == IN_A_ROW):
            raise Refused(f"{run}: request {x['number']} is not what the stop rule makes of it")
        if x["no answer"] not in UNSENT:
            failed = failed + 1 if x["no answer"] == NO_TRANSPORT else 0
    flying = [x for x in before if x["number"] > len(lines)]
    if len(flying) > 1:
        raise Refused(f"{run}: {len(flying)} requests were in flight")
    requests = (*lines, *({**{k: v for k, v in x.items() if k != "reserved"},
                           "calls": x["reserved"], "attempts": [], "answer": None,
                           "no answer": IN_FLIGHT} for x in flying))
    finished = bool(made) and "finished" in made[-1]
    stopped = OUTAGE if failed == IN_A_ROW else None
    if finished and made[-1]["stopped"] != stopped:
        raise Refused(f"{run}: its last line and its requests differ on whether it stopped")
    calls = calls_counted(before, lines)
    out = Stored(run, header, requests, tuple(made[:-1] if finished else made), finished,
                 stopped if finished else STOPPED, calls,
                 {n: text_sha(x) for n, x in sorted(texts.items())})
    if len(out.by_key) != len(requests):
        raise Refused(f"{run}: a request is stored twice")
    if calls + header["calls before"] > header["plan"]["cap"]:
        raise Refused(f"{run}: {calls} calls are more than its cap allows")
    return out


@dataclass(frozen=True)
class Replayed:
    """A row, replayed: the lines of its runs, what they asked for in order, the lines a stopped run
    never had, and the facts of the runs with the number of training episodes."""
    row: Row
    lines: Tuple[Json, ...]
    asked: Tuple[Json, ...]
    never_asked: Tuple[Json, ...]
    episodes: int
    runs: Tuple[Json, ...]


#: The stored runs a command replays, by the sha256 of their files: the processes of a pool inherit
#: it.
_REPLAYED: Dict[str, Stored] = {}


def _replay_row(task: Tuple[str, Plan, Row, FrozenSet[str], bool]) -> Replayed:
    digest, plan, row, opened, judged = task
    stored = _REPLAYED[digest]
    never: List[Json] = []

    def ask(request: AnyRepairRequest, needed: Json) -> Json:
        if stored.finished:
            raise Refused(f"the replay of {needed['arm']} on {row.key} asks for the request "
                          f"{needed['request_sha256'][:16]}, which is not stored")
        never.append({**needed, "calls": 0, "attempts": [], "answer": None, "no answer": STOPPED})
        return never[-1]
    bench = bench_of(plan, row, opened)
    answers = Answers(stored.by_key, ask)
    lines, runs = [], [statistical_run(bench, row)] if judged else []
    for arm, run in llm_runs(bench, row, answers):
        lines.append(json.loads(json.dumps(run_line(row, arm, run))))
        runs.append(run_facts(bench, arm, run, judged))
    said: Dict[Any, Any] = {}
    for x in runs:
        lineage = x.pop("lineage")
        key = lineage.text, lineage.live
        if judged and key not in said:
            said[key] = T13.report_rows(L.report(bench.start, bench.evidence, lineage))
        x["said"] = said.get(key)
    return Replayed(row, tuple(lines), tuple(answers.asked), tuple(never),
                    len(bench.evidence.episodes), tuple(runs))


def replay(stored: Stored, plan: Plan, rows: Sequence[Row], opened: FrozenSet[str], workers: int,
           chosen: Callable[[Row], bool] = lambda row: True, judged: bool = False
           ) -> List[Replayed]:
    """The chosen rows, run again on the stored answers, each run compared with its line and each
    request with the first run that needed it. `judged` adds arm S and what the evaluation needs."""
    digest = text_sha(json.dumps(stored.sha256, sort_keys=True))
    _REPLAYED[digest] = stored
    own = [r for r in rows if chosen(r)]
    out = list(in_order(_replay_row, [(digest, plan, r, opened, judged) for r in own], workers))
    if stored.finished and len(stored.runs) != len(rows) * len(LLM_ARMS):
        raise Refused(f"{stored.name}: {len(stored.runs)} stored runs, the plan has "
                      f"{len(rows) * len(LLM_ARMS)}")
    at = {row.key: k * len(LLM_ARMS) for k, row in enumerate(rows)}
    for found in out:
        for k, line in enumerate(found.lines, at[found.row.key]):
            if k < len(stored.runs) and stored.runs[k] != line:
                raise Refused(f"{stored.name}: the run of {line['arm']} on {found.row.key} does "
                              f"not replay to its stored line")
    first: Dict[Key, Json] = {}
    for x in (x for found in out for x in found.asked):
        first.setdefault((x["request_sha256"], x["sample"]), x)
    keys, by_key = {r.key for r in own}, stored.by_key
    lines = [{k: x[k] for k in NEEDED} for x in stored.requests
             if (x["start"], x["evidence"], x["size"]) in keys]
    if lines != [x for k, x in first.items() if k in by_key]:
        raise Refused(f"{stored.name}: the stored requests are not the ones the runs ask for")
    return out


# ── a run as raw facts ──────────────────────────────────────────────────────────────────────
def localized(text: str, entries: Sequence[str]) -> str:
    """Operations in replayable form: `@k.` for the id of the run's patch k in a case id
    (`tests.t13_eval.rebuild`)."""
    for k, entry in enumerate(entries):
        text = text.replace(f"{entry}.", f"@{k}.")
    return text


def lineages(document: Json, operations: Iterable[Sequence[P.Operation]]) -> List[P.Lineage]:
    """The lineage before the first patch and after each."""
    out = [P.open_lineage(document)]
    for own in operations:
        out.append(P.commit(out[-1], P.apply(out[-1], own), P.PatchStamp("replay",
                                                                         "tests.t14_runs")))
    return out


def run_facts(bench: H.Bench, arm: str, run: H.HybridRun, judged: bool) -> Json:
    """A run with what the evaluation needs of it. `judged` computes for every valid alternative of
    the last reading of a round whether the order accepts it: on the document it was proposed for,
    against the run's own start model, for every arm in the same way."""
    entries = [s.entry for s in run.steps]
    path = [x.text for x in lineages(json.loads(bench.lineage.text),
                                     (s.operations for s in run.steps))]
    if path[-1] != run.lineage.text:
        raise RuntimeError(f"the patches of {arm} do not give its lineage")
    rounds, at = [], 0
    for r in run.rounds:
        at = path.index(r.document, at)
        valid = r.readings[-1].valid if r.readings else ()
        rounds.append({
            "patches before": at, "evidence": r.evidence, "requests": list(r.requests),
            "readings": [[len(x.valid), x.no_repair, [y.kind for y in (
                x.refusal, *(a.refusal for a in x.alternatives)) if y is not None]]
                         for x in r.readings],
            "applied": r.applied, "alternatives": [
                [a.position, localized(a.key, entries[:at]), text_sha(a.document or ""),
                 S.better(bench.score(a.document or ""), bench.score(r.document), FACTOR)
                 if judged else None] for a in valid]})
        at += r.applied is not None
    steps = []
    for k, s in enumerate(run.steps):
        i = s.identification
        steps.append({
            "proposers": list(s.proposers), "alternative": s.alternative and list(s.alternative),
            "pool": s.pool, "preference": s.preference and s.preference.by,
            **({} if i is None else {
                "tied": i.tied, "one class": i.one_class, "applied": i.group.index(s.key),
                "group": [localized(x, entries[:k]) for x in i.group]})})
    return {"arm": arm, "patches": [localized(s.key, entries[:k])
                                    for k, s in enumerate(run.steps)],
            "documents": [text_sha(x) for x in path[1:]], "steps": steps, "rounds": rounds,
            "end": run.end, "flagged at the end": run.flagged_at_end, "incomplete": run.incomplete,
            "lineage": run.lineage}


def statistical_run(bench: H.Bench, row: Row) -> Json:
    """Arm S: `pomdp.learn.learn`. Its identification and preference are read from the search with
    the statistical proposer alone, which gives the same lineage (gate item 1) or is refused."""
    learned = L.learn(json.loads(bench.lineage.text), bench.evidence, evidence_name(row),
                      factor=FACTOR)
    run = H.search(bench, evidence_name(row), rule=H.ORDER, statistical=True, writer=None,
                   sample=row.sample, factor=FACTOR)
    if ([s.patch.key for s in learned.steps] != [s.key for s in run.steps]
            or learned.lineage.text != run.lineage.text
            or learned.limit_reached != (run.end == H.PATCH_LIMIT)):
        raise RuntimeError(f"the search and pomdp.learn.learn differ on {row.key}")
    return run_facts(bench, S_ARM, run, False)


# ── the raw file ────────────────────────────────────────────────────────────────────────────
REQUEST_COLUMNS = ("request_sha256", "sample", "kind", "no answer", "calls", "prompt_tokens",
                   "completion_tokens", "seconds", "cut", "finish_reason")
RUN_COLUMNS = ("row", "arm", "patches", "documents", "steps", "rounds", "end",
               "flagged at the end", "incomplete", "said")


def spent(line: Json) -> float:
    """The seconds of a request, its failed attempts included."""
    return round(math.fsum(a["seconds"] for a in line["attempts"]), 2)


def raw_block(stored: Stored, replayed: Sequence[Replayed]) -> Json:
    """The rows, the requests and the runs, with their tables: `texts` holds patches as canonical
    JSON, `documents` sha256 values, `rounds` the rounds, equal ones once."""
    texts, documents, rounds, element, classes, reports = (Interned() for _ in range(6))
    by_key = stored.by_key
    for x in (x for found in replayed for x in found.never_asked):
        by_key.setdefault((x["request_sha256"], x["sample"]), x)
    used = dict.fromkeys((x["request_sha256"], x["sample"]) for found in replayed
                         for x in found.asked)
    number = {key: k for k, key in enumerate(used)}
    runs = []
    for k, found in enumerate(replayed):
        for run in found.runs:
            own = [rounds({**r, "requests": [number[q, found.row.sample] for q in r["requests"]],
                           "alternatives": [[at, texts(ops), documents(doc), accepted] for
                                            at, ops, doc, accepted in r["alternatives"]]})
                   for r in run["rounds"]]
            steps = [{**s, "group": [texts(x) for x in s["group"]]} if "group" in s else s
                     for s in run["steps"]]
            at = {element(list(e)): (code, members) for e, code, members in run["said"]}
            said = ["".join(at.get(i, (".", ()))[0] for i in range(max(at, default=-1) + 1)),
                    [classes(sorted(element(list(m)) for m in at[i][1])) for i in sorted(at)
                     if at[i][0] == "D"]]
            runs.append([{**run, "row": k, "patches": [texts(x) for x in run["patches"]],
                          "documents": [documents(x) for x in run["documents"]], "steps": steps,
                          "rounds": own, "said": reports(said)}[c] for c in RUN_COLUMNS])
    return {
        "live run": {"finished": stored.finished, "stopped": stored.stopped,
                     "runs made": len(stored.runs),
                     "calls": stored.calls, "files": dict(stored.sha256),
                     "versions": stored.header["versions"]},
        "rows": [[x.row.stage, x.row.start, x.row.evidence, x.row.size, x.row.sample, x.episodes]
                 for x in replayed],
        "request columns": list(REQUEST_COLUMNS),
        "requests": [[{**by_key[key], "seconds": spent(by_key[key])}.get(c)
                      for c in REQUEST_COLUMNS] for key in used],
        "run columns": list(RUN_COLUMNS), "runs": runs, "texts": texts.values,
        "documents": documents.values, "rounds": rounds.values, "elements": element.values,
        "classes": classes.values, "reports": reports.values}


def read_raw(raw: Json) -> List[Json]:
    """The runs of a raw block with the tables read out."""
    texts, documents = raw["texts"], raw["documents"]
    requests = [dict(zip(raw["request columns"], x)) for x in raw["requests"]]
    elements = [tuple(e) for e in raw["elements"]]
    classes = [tuple(sorted(elements[m] for m in c)) for c in raw["classes"]]
    reports = []
    for text, of in raw["reports"]:
        members = iter(of)
        reports.append({elements[k]: (code, classes[next(members)] if code == "D" else ())
                        for k, code in enumerate(text) if code != "."})
    out = []
    for values in raw["runs"]:
        run = dict(zip(raw["run columns"], values))
        run["patches"] = [texts[x] for x in run["patches"]]
        run["documents"] = [documents[x] for x in run["documents"]]
        run["steps"] = [{**s, "group": [texts[x] for x in s.get("group", ())]}
                        for s in run["steps"]]
        run["rounds"] = [{**r, "requests": [requests[q] for q in r["requests"]],
                          "alternatives": [[at, texts[ops], documents[doc], accepted] for
                                           at, ops, doc, accepted in r["alternatives"]]}
                         for r in (raw["rounds"][x] for x in run["rounds"])]
        run["said"] = reports[run["said"]]
        out.append(run)
    return out


# ── the evaluation: the only place that opens the truth and the test episodes ───────────────
@functools.lru_cache(maxsize=8)
def _truth(source: Source, unit: int, allow: Optional[str]) -> E.Truth:
    if source.domain is not None:
        domain, document = (t8_data.SETUPS[source.domain].true_domain,
                            base_document(source.domain))
    else:
        model = (D.generated_model(unit, _t13_token(unit)) if source.data == D.DEVELOPMENT
                 else X.generated_model(unit, allow))
        domain, document = model.domain, dict(model.document)
    return E.Truth(document, {p.name: p.effective_value for p in domain.parameters})


def _test_stream(task: Tuple[Source, int, Optional[str]]) -> "Counter[E.Record]":
    source, d, allow = task
    assert source.domain is not None
    data = (D if source.data == D.DEVELOPMENT else X).stream(source.data, source.domain, d,
                                                             source.test_episodes, allow)
    return E.records_of(base_document(source.domain), data)


@functools.lru_cache(maxsize=2)
def _model_test(source: Source, unit: int, allow: Optional[str]) -> "Counter[E.Record]":
    data = (D.generated_test(unit, source.test_episodes, _t13_token(unit))
            if source.data == D.DEVELOPMENT
            else X.generated_test(unit, source.test_episodes, allow))
    return E.records_of(_truth(source, unit, allow).document, data)


@dataclass(frozen=True)
class Judged:
    """What the evaluation finds of some rows, as `tests.t14_eval.Found` takes it."""
    runs: Tuple[T.Run, ...]
    requests: Tuple[T.Request, ...]
    decisions: Tuple[T.Decision, ...]
    first_patches: Tuple[T.FirstPatch, ...]
    ties: Tuple[T.Tie, ...]
    oracle: Tuple[Tuple[str, int, E.HeldOut], ...]


@dataclass(frozen=True)
class _Group:
    """The rows of one evidence set at one size, with their runs: a task of the evaluation."""
    plan: Plan
    opened: FrozenSet[str]
    rows: Tuple[Tuple[Row, Tuple[Json, ...]], ...]
    test: Tuple[Tuple[E.Record, int], ...]


def _judge_group(g: _Group) -> Judged:
    first = g.rows[0][0]
    source = g.plan.source(first.set)
    allow = token(source, g.opened)
    truth = _truth(source, first.unit_number, allow)
    test = dict(g.test) if source.domain is not None else _model_test(source, first.unit_number,
                                                                      allow)
    episodes = episodes_of(source, first.unit_number, first.seed, first.size, allow)
    if len(episodes) != first.size:
        raise Refused(f"{first.key}: {len(episodes)} training episodes")
    records = frozenset(E.records_of(truth.document, episodes))
    measure = T.Measure(episodes, test)
    injections = {i.start.id: i for i in starts_of(source, first.unit_number, allow)}
    runs, requests, decisions, firsts, ties = [], [], [], [], []
    for row, own in g.rows:
        i = injections[row.start]
        where: Json = {"unit": row.unit, "evidence": row.evidence, "size": row.size}
        for run in own:
            path = [P.open_lineage(i.document)]

            def result(at: int, operations: str) -> P.Applied:
                """The result of stored operations on the model after `at` patches."""
                ids = [e.id for e in path[at].entries]
                text = re.sub(r"@(\d+)\.", lambda m: f"{ids[int(m[1])]}.", operations)
                return P.apply(path[at], [P.operation_from_json(op) for op in json.loads(text)])
            for k, operations in enumerate(run["patches"]):
                path.append(P.commit(path[k], result(k, operations),
                                     P.PatchStamp("evaluation", "tests.t14_runs")))
            if [text_sha(x.text) for x in path[1:]] != run["documents"]:
                raise Refused(f"the patches of {run['arm']} on {row.key} do not give the stored "
                              f"documents")
            quiet = run["flagged at the end"]
            runs.append(T.run_of(
                truth, i.start, [x.document() for x in path], **where, arm=run["arm"],
                records=records, measure=measure, rounds=len(run["rounds"]), end=run["end"],
                proposed=[(tuple(s["proposers"]), s["preference"]) for s in run["steps"]],
                quiet_at_end=None if quiet is None else not quiet, incomplete=run["incomplete"],
                said=run["said"]))
            for number, r in enumerate(run["rounds"], 1):
                readings = [*r["readings"], *[None] * (len(r["requests"]) - len(r["readings"]))]
                for place, (q, reading) in enumerate(zip(r["requests"], readings)):
                    valid, declined, refused = reading or (0, False, [])
                    requests.append(T.Request(
                        run["arm"], row.start, row.role, row.unit, row.evidence, row.size, number,
                        place == 1, q["request_sha256"], q["sample"], reading is not None,
                        valid > 0, declined, tuple(refused), q["calls"], q["prompt_tokens"] or 0,
                        q["completion_tokens"] or 0, q["seconds"]))
                after = []
                for _, operations, sha256, accepted in r["alternatives"]:
                    text = result(r["patches before"], operations).text
                    if text_sha(text) != sha256:
                        raise Refused(f"an alternative of {run['arm']} on {row.key} does not give "
                                      f"its stored document")
                    after.append(json.loads(text))
                    decisions.append(T.decision_of(measure, path[r["patches before"]].document(),
                                                   after[-1], role=row.role, accepted=accepted,
                                                   **where))
                if number == 1 and len(r["readings"]) == len(r["requests"]):
                    firsts.append(T.first_patch_of(truth, i.start, after[0] if after else None,
                                                   **where))
            if run["arm"] == "HT":
                ties += [T.tie_of(i.start, path[k].document(),
                                  [json.loads(result(k, x).text) for x in s["group"]],
                                  s["applied"], s["preference"] == H.LLM, **where)
                         for k, s in enumerate(run["steps"]) if len(s["group"]) > 1]
    return Judged(tuple(runs), tuple(requests), tuple(decisions), tuple(firsts), tuple(ties),
                  ((first.evidence, first.size, measure(truth.document)),))


def guaranteed(rows: Sequence[Row], raw: Json, runs: Sequence[Json], x: Judged) -> None:
    """What `tests.t14_eval` cannot see of its input (closing read of S3a): refused here, before
    anything is written."""
    def held(good: bool, what: str) -> None:
        if not good:
            raise Refused(f"the evaluation is not given what the plan registers: {what}")
    by_key = {r.key: r for r in rows}
    held([[r.stage, *r.key, r.sample, r.size] for r in rows] == raw["rows"],
         "the rows, or the number of training episodes of a run")
    held([(r.facts.arm, *r.key) for r in x.runs]
         == [(arm, *r.key) for r in rows for arm in T.ARMS], "every row in every arm, once")
    held(all((r.facts.unit, r.start.role) == (by_key[r.key].unit, by_key[r.key].role)
             for r in x.runs), "one unit and one role for a start and its evidence")
    of: Dict[Any, List[Json]] = {}
    for r, run in zip(x.runs, runs):
        for number, own in enumerate(run["rounds"], 1):
            of.setdefault(r.key, []).append({**own, "arm": run["arm"], "number": number})
    valid = Counter((k[1], k[2]) for k, own in of.items() for r in own
                    for _ in range(r["readings"][-1][0] if r["readings"] else 0))
    held(Counter((d.evidence, d.size) for d in x.decisions) == valid,
         "one decision per valid alternative of the last reading of every round")
    asked = Counter((r["arm"], *k, r["number"]) for k, own in of.items() for r in own
                    for _ in r["requests"])
    held(Counter((*q.run, q.round) for q in x.requests) == asked, "every request of every run")
    held(all((q.calls > 0) if q.answered else True for q in x.requests)
         and all(q["calls"] == 0 for own in of.values() for r in own for q in r["requests"]
                 if q["no answer"] in UNSENT), "no call of a request that was not sent")
    held({(q.start, q.evidence, q.size, q.sample) for q in x.requests}
         == {(*r.key, r.sample) for r in rows}, "the sample number of the unit")
    first: Dict[Any, List[Tuple[str, Any]]] = {}
    for q in x.requests:
        if q.round == 1 and not q.revise:
            first.setdefault(q.run[1:], []).append((q.arm, q.id))
    held(all(sorted(a for a, _ in first.get(k, ())) == sorted(LLM_ARMS)
             and len({i for _, i in first[k]}) == 1 for k in by_key),
         "one first request of a row for the four LLM arms")
    held(Counter((f.start, f.evidence, f.size) for f in x.first_patches) == Counter(
        k for k, own in of.items() for r in own
        if r["number"] == 1 and len(r["readings"]) == len(r["requests"])),
        "a first patch for every first round with an answer and for no other")
    held(len(x.ties) == sum(len(s["group"]) > 1 for run in runs if run["arm"] == "HT"
                            for s in run["steps"]), "every tie group of HT")


def judged_set(raw: Json, plan: Plan, name: str, rows: Sequence[Row], opened: FrozenSet[str],
               workers: int) -> Judged:
    """The facts of a set, from its raw block, the truth and the test episodes."""
    source, runs = plan.source(name), read_raw(raw)
    if len(runs) != len(rows) * len(T.ARMS):
        raise Refused(f"{len(runs)} raw runs on {len(rows)} rows")
    test: Counter[E.Record] = Counter()
    if source.domain is not None:
        for found in in_order(_test_stream, [(source, d, token(source, opened))
                                             for d in source.test], workers):
            test.update(found)
    n = len(T.ARMS)
    groups: Dict[Tuple[str, int], List[Tuple[Row, Tuple[Json, ...]]]] = {}
    for k, row in enumerate(rows):
        groups.setdefault((row.evidence, row.size), []).append((row, tuple(runs[k * n:k * n + n])))
    parts = list(in_order(_judge_group, [_Group(plan, opened, tuple(own), tuple(test.items()))
                                         for own in groups.values()], workers))
    place = {(arm, *row.key): k for k, (row, arm) in enumerate(
        (row, arm) for row in rows for arm in T.ARMS)}
    out = Judged(
        tuple(sorted((r for p in parts for r in p.runs),
                     key=lambda r: place[(r.facts.arm, *r.key)])),
        *(tuple(y for p in parts for y in getattr(p, f.name))
          for f in dataclasses.fields(Judged)[1:]))
    guaranteed(rows, raw, runs, out)
    return out


def found_of(x: Judged, plan: Plan, name: str, starts: Sequence[Json], rows: Sequence[Row]
             ) -> T.Found:
    """The facts of a set with what the protocol registers of it: its units, its mandatory runs and
    the names of the known cases."""
    door = plan.source(name).domain is not None
    return T.Found(
        name, "stream" if door else "model",
        tuple(f"stream {u}" if door else f"G{u}" for u in plan.units(name, mandatory=True)),
        frozenset(r.key for r in rows if r.mandatory), x.runs, x.requests, x.decisions,
        tuple(dict.fromkeys(x.first_patches)), x.ties, {(e, n): held for e, n, held in x.oracle},
        {s["id"]: tuple(k for k, _ in s["known by"]) for s in starts if s["role"] == E.KNOWN})


# ── facts as JSON ───────────────────────────────────────────────────────────────────────────
def as_json(x: Any) -> Any:
    """A plan or a header value as JSON, by field name."""
    return json.loads(json.dumps(dataclasses.asdict(x)))


def coded(x: Any) -> Any:
    """Facts as JSON, a dataclass as the list of its fields."""
    if dataclasses.is_dataclass(x):
        return [coded(getattr(x, f.name)) for f in dataclasses.fields(x)]
    return [coded(y) for y in x] if isinstance(x, (tuple, list)) else x


_hints = functools.lru_cache(maxsize=None)(typing.get_type_hints)


def decoded(kind: Any, value: Any) -> Any:
    """`coded` or `as_json` undone, by the types of the fields."""
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin is typing.Union:                                     # Optional, and nothing else
        return None if value is None else decoded(args[0], value)
    if origin is tuple:
        if args[-1] is Ellipsis:
            return tuple(decoded(args[0], v) for v in value)
        return tuple(decoded(a, v) for a, v in zip(args, value, strict=True))
    if dataclasses.is_dataclass(kind):
        names = [f.name for f in dataclasses.fields(kind)]
        given = value if isinstance(value, dict) else dict(zip(names, value, strict=True))
        return kind(**{n: decoded(_hints(kind)[n], given[n]) for n in names})
    return value


# ── what is measured of a stored run ────────────────────────────────────────────────────────
INJECTED, NULLS = "injected", "null"
QUANTITIES = ("requests", "calls", "tokens in", "tokens out", "seconds")
#: The set of the final run that a set of validation stands for.
STANDS_FOR = {"A": JAM, "B": GENERATED}


def _group_of(role: str) -> str:
    return NULLS if role == E.NULL else INJECTED


def shown(x: Optional[Fraction], digits: int = 3) -> Optional[float]:
    return None if x is None else round(float(x), digits)


def quantities(lines: Iterable[Json]) -> Json:
    """What some requests cost. Seconds are a decimal, as text: they are read back as a fraction."""
    own = list(lines)
    return {"requests": len(own), "calls": sum(x["calls"] for x in own),
            "tokens in": sum(x.get("prompt_tokens") or 0 for x in own),
            "tokens out": sum(x.get("completion_tokens") or 0 for x in own),
            "seconds": f"{math.fsum(spent(x) for x in own):.2f}"}


def rates(replayed: Sequence[Replayed], requests: Sequence[Json]) -> Dict[str, Json]:
    """Per set and kind of start: the number of rows; what the distinct requests they needed first
    cost, in all and with one call a request, there also those of a row's first round before any
    revise; the retries; and how requests are shared."""
    group = {x.row.key: f"{x.row.set}, {_group_of(x.row.role)}" for x in replayed}
    out: Dict[str, Json] = {}
    for name in dict.fromkeys(group.values()):
        rows = [[q for run in x.runs for r in run["rounds"] for q in r["requests"]]
                for x in replayed if group[x.row.key] == name]
        own = [q for q in requests if group[q["start"], q["evidence"], q["size"]] == name]
        once = [{**q, "calls": 1, "attempts": q["attempts"][-1:]} for q in own]
        cost, used = quantities(own), sum(map(len, rows))
        distinct = sum(len(set(x)) for x in rows)
        out[name] = {
            "rows": len(rows), **cost, "requests a row": shown(Fraction(len(own), len(rows))),
            "calls a row": shown(Fraction(cost["calls"], len(rows))),
            "retries": sum(max(0, len(q["attempts"]) - 1) for q in own),
            "without retries": quantities(once),
            "first requests, without retries": quantities(
                q for q in once if q["round"] == 1 and q["kind"] == "repair"),
            "sharing": {"used by the four arms": used, "asked once": len(own),
                        "shared by the arms of a row": used - distinct,
                        "shared by rows": distinct - len(own)}}
    return out


def measured(replayed: Sequence[Replayed], requests: Sequence[Json]) -> Json:
    """The requests, the answers and the ends of a stored run. Nothing here reads the truth, and
    no arm is compared with another."""
    read: Dict[Key, Any] = {}
    for found in replayed:
        for r in (r for run in found.runs for r in run["rounds"]):
            read.update({(q, found.row.sample): x for q, x in zip(r["requests"], r["readings"])})
    rows = [found.row for found in replayed]
    firsts = [q for q in requests if q["kind"] == "repair"]

    def good(q: Json) -> bool:
        x = read.get((q["request_sha256"], q["sample"]))
        return x is not None and (x[0] > 0 or x[1])

    def share(own: Sequence[Json]) -> Json:
        n = sum(map(good, own))
        return {"valid": n, "of": len(own),
                "value": shown(Fraction(n, len(own))) if own else None}
    answered = [q for q in requests if q["answer"] is not None]
    cost = quantities(answered)
    by_group = {}
    for name, x in rates(replayed, requests).items():
        runs = {arm: [run for found in replayed for run in found.runs if run["arm"] == arm
                      and f"{found.row.set}, {_group_of(found.row.role)}" == name]
                for arm in LLM_ARMS}
        by_group[name] = {
            **x, "requests a run, by arm": {
                arm: shown(Fraction(sum(len(r["requests"]) for run in own for r in run["rounds"]),
                                    len(own))) for arm, own in runs.items()}}

    def kinds(kind: str) -> Json:
        return dict(sorted(Counter(k for q in requests if q["kind"] == kind for k in read.get(
            (q["request_sha256"], q["sample"]), (0, False, ()))[2]).items()))
    return {
        "first answers with a valid alternative or \"no repair\"": {
            "all": share(firsts), **{name: share([q for q in firsts if q["set"] == name])
                                     for name in dict.fromkeys(r.set for r in rows)}},
        "requests": {
            "distinct": len(requests), "revise requests": len(requests) - len(firsts),
            "calls, retries included": sum(q["calls"] for q in requests),
            "without an answer": dict(sorted(Counter(q["no answer"] for q in requests
                                                     if q["answer"] is None).items())),
            "cut at the token limit": sum(bool(q.get("cut")) for q in requests),
            "empty answers": sum(q["answer"] == "" for q in requests),
            "answers with an error of the binding": sum(bool(q.get("error")) for q in answered),
            "by set and start": by_group},
        "an answered request": {k: shown(Fraction(cost[k]) / len(answered)) if answered else None
                                for k in QUANTITIES[2:]},
        "refusals": {"first answers": kinds("repair"), "revised answers": kinds("repair_revise")},
        "ends": {arm: dict(sorted(Counter(run["end"] for found in replayed for run in found.runs
                                          if run["arm"] == arm).items())) for arm in LLM_ARMS},
        "incomplete runs": [[run["arm"], *found.row.key, run["incomplete"]] for found in replayed
                            for run in found.runs if run["incomplete"] is not None]}


#: How a projection reads against the cap.
FITS, ABOVE, UNKNOWN = "fits", "above the cap", "not known: lower bound"
CONTAINS = {
    "upper": "every row with all the requests of a row of its kind on validation, a null row with "
             "a first request of its own; the calls as measured, retries included",
    "lower": "the same with the first request of a null start once per start and unit, at the "
             "first stage that asks it; one call a request, no retries",
    "hours": "of the attempts, without the waits after failed ones"}
ESTIMATES = "a lower and an upper estimate of the total"
NO_ESTIMATE = ("no estimate of the total: validation was cut by its cap, stopped or broken off, "
               "and its rows cost at least what was measured")


def reading(projected: Json, cap: int) -> str:
    """The upper number and the retries of the last request against a cap."""
    if projected["validation was cut"]:
        return UNKNOWN
    return FITS if projected["upper"]["calls"] + _t9().TRANSPORT_RETRIES <= cap else ABOVE


def projection(rate: Mapping[str, Json], counts: Sequence[Tuple[str, str, str, int, int]],
               cap: int, usd: Tuple[Fraction, Fraction], cut: bool) -> Json:
    """The cost of the final run, per stage and in all: the number of rows of a set and kind of
    start times what such a row cost on validation (`rates`), for every size alike. `counts` is
    `stage_counts`; `cut`: validation was cut, stopped or broken off."""
    def total(own: Sequence[Mapping[str, Fraction]]) -> Json:
        x = {k: sum((y[k] for y in own), Fraction(0)) for k in QUANTITIES}
        return {**{k: math.ceil(x[k]) for k in QUANTITIES}, "hours": shown(x["seconds"] / 3600, 2),
                "USD": shown((x["tokens in"] * usd[0] + x["tokens out"] * usd[1]) / 1_000_000, 2)}
    parts: List[Tuple[Json, Dict[str, Dict[str, Fraction]]]] = []
    for stage, name, group, n, first in counts:
        x = rate.get(f"{STANDS_FOR[name]}, {group}")
        if x is None:
            raise Refused(f"validation has no {group} row of {STANDS_FOR[name]}")
        once, firsts = x["without retries"], x["first requests, without retries"]
        parts.append(({"stage": stage, "set": name, "starts": group, "rows": n,
                       "first requests of their own": {"upper": n, "lower": first}}, {
            "upper": {k: n * Fraction(x[k]) / x["rows"] for k in QUANTITIES},
            "lower": {k: (n * Fraction(once[k]) - (n - first) * Fraction(firsts[k])) / x["rows"]
                      for k in QUANTITIES}}))
    stages = []
    for stage in dict.fromkeys(own["stage"] for own, _ in parts):
        here = [(own, x) for own, x in parts if own["stage"] == stage]
        stages.append({
            "stage": stage, "rows": sum(own["rows"] for own, _ in here),
            **{e: total([x[e] for _, x in here]) for e in ("lower", "upper")},
            "parts": [{**{k: v for k, v in own.items() if k != "stage"}, **{
                e: {k: shown(x[e][k], 1) for k in QUANTITIES} for e in ("lower", "upper")}}
                for own, x in here]})
    out = {"what the numbers are": NO_ESTIMATE if cut else ESTIMATES, "contains": CONTAINS,
           "validation was cut": cut, "cap": cap,
           "rows": sum(own["rows"] for own, _ in parts),
           **{e: total([x[e] for _, x in parts]) for e in ("lower", "upper")},
           "stages": stages, "measured on validation": dict(rate),
           "USD per million tokens": {"in": str(usd[0]), "out": str(usd[1])}}
    return {**out, "reading": reading(out, cap)}


ESTIMATED = ("A from its list; B from the ADR's estimate, about 260 injected and 144 null runs at "
             "the two sizes and 24 null runs at 500: protocol.json has the projection on B's own "
             "list")
#: The rows of B in the final run before its start documents are listed: the ADR's estimate.
ESTIMATE_B = {(100, INJECTED): 130, (100, NULLS): 72, (20, INJECTED): 130, (20, NULLS): 72,
              (500, NULLS): 24}


def stage_counts(plan: Plan, starts: Mapping[str, Sequence[Json]]
                 ) -> List[Tuple[str, str, str, int, int]]:
    """The rows of a final plan by stage, set and kind of start, and how many of them ask a first
    request that no row before them asks: every injected row; of the null rows one per start and
    unit, because the first request of a null start is the same for every size and training seed.
    Without a list of B's starts the ADR's estimate stands for them: at 500 episodes a null start
    has one row."""
    rows = rows_of(plan, {**{name: () for name, _ in plan.sources}, **starts})
    counted = Counter((r.stage, r.set, _group_of(r.role)) for r in rows)
    first: Dict[Tuple[str, str, str], str] = {}
    for r in rows:
        if r.role == E.NULL:
            first.setdefault((r.set, r.start, r.unit), r.stage)
    asked = Counter((stage, name) for (name, _, _), stage in first.items())
    out, left = [], ESTIMATE_B[500, NULLS]
    for stage in plan.stages:
        for part in stage.parts:
            for group in (INJECTED, NULLS):
                if part.set in starts:
                    n = counted[stage.name, part.set, group]
                    own = asked[stage.name, part.set] if group == NULLS else n
                else:
                    n = own = ESTIMATE_B.get((part.size, group), 0)
                    if group == NULLS:
                        own, left = left, 0
                if n:
                    out.append((stage.name, part.set, group, n, own))
    return out


# ── files, commits and refusals ─────────────────────────────────────────────────────────────
def module_hashes(source: Callable[[pathlib.Path], bytes]) -> Dict[str, str]:
    return {p: hashlib.sha256(source(pathlib.Path(p))).hexdigest() for p in FROZEN}


def _here(path: pathlib.Path) -> bytes:
    return (ROOT / path).read_bytes()


@dataclass(frozen=True)
class Place:
    """Where a command reads and writes: the results directory, or `out`. `stand_in`: the open sets
    of that name, read from `out` and with no commit condition."""
    out: Optional[pathlib.Path] = None
    stand_in: Optional[str] = None

    @property
    def plans(self) -> Mapping[str, Plan]:
        return REGISTERED if self.stand_in is None else STAND_INS[self.stand_in]

    def path(self, name: str) -> pathlib.Path:
        return (ROOT / RESULTS if self.out is None else self.out) / name

    def check_new(self, name: str) -> None:
        if self.path(name).exists():
            raise Refused(f"{self.path(name)} exists: no result is written over")

    def write_new(self, name: str, data: Json) -> pathlib.Path:
        self.check_new(name)
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(T13.dump(data), encoding="utf-8")
        return path

    def text(self, name: str) -> str:
        """A file of an earlier step: committed and unchanged, or the stand-in's own."""
        if self.stand_in is not None:
            if not self.path(name).is_file():
                raise Refused(f"{self.path(name)} is not there")
            return self.path(name).read_text(encoding="utf-8")
        return T13.committed(RESULTS / name).decode("utf-8")

    def read(self, name: str) -> Json:
        found: Json = json.loads(self.text(name))
        return found

    def modules(self) -> Dict[str, str]:
        """The hashes of the frozen modules, which must be committed; the stand-in's as they are."""
        return module_hashes(T13.committed if self.stand_in is None else _here)


def same(found: Json, wanted: Json, what: str) -> None:
    """Refuse two JSON objects that differ, with the names of the entries that do."""
    differ = [k for k in sorted({*found, *wanted}) if found.get(k) != wanted.get(k)]
    if differ:
        raise Refused(f"{what}: {differ}")


#: Items 5, 6 and 11 are judged on a point estimate; `tests.t14_eval` holds the same numbers.
THRESHOLDS = {"5": (">=", "4/5"), "6": (">=", "19/20"), "11": ("<=", "1/20")}


def capped(place: Place, cap: Any) -> Plan:
    """The final plan with the cap the owner approved for it, the registered one or a larger one.
    Nothing else of the plan changes."""
    plan = place.plans["final"]
    if type(cap) is not int or cap < plan.cap:
        raise Refused(f"the cap of the final run is a number of calls, {plan.cap} or more: {cap}")
    return dataclasses.replace(plan, cap=cap)


def fixed(place: Place, plan: Plan) -> Json:
    """What the protocol fixes beside the lists of start documents: written once, and compared by
    every step that runs under it. `plan`: the final plan with its cap."""
    plans = {**place.plans, "final": plan}
    return json.loads(json.dumps({
        "format": FORMAT, "stand-in": place.stand_in, "modules": module_hashes(_here),
        **asked_with(), "plans": {k: as_json(p) for k, p in sorted(plans.items())},
        "order of the stages": [s.name for s in plan.stages],
        "order of the arms on a row": list(LLM_ARMS),
        "caps": {"development": DEVELOPMENT_CAP, **{k: p.cap for k, p in plans.items()},
                 "final, registered": place.plans["final"].cap},
        "calls reserved for a request": 1 + _t9().TRANSPORT_RETRIES,
        "limits": {"rounds": H.ROUNDS, "alternatives an answer": H.MAX_ALTERNATIVES,
                   "operations a patch": H.MAX_OPERATIONS, "patches a run": H.PATCHES,
                   "c": FACTOR},
        "seeds": {
            "door": {f"{data}, {domain}": dataclasses.asdict(s)
                     for (data, domain), s in X.LOOP_SETS.items()},
            "door, stream d, episode e": f"base + {D.STREAM_STRIDE} d + e; the planner's + "
                                         f"{D.SEED_OFFSET}",
            "generated": "first 8 bytes, big-endian, of sha256(t14|<set>|G<i>|<purpose>|<k>); "
                         "values k = 0, train k, test k = 0",
            "sample number of a request": "the stream, or the index of the model"},
        "items": {
            "thresholds": {i: {"text": T.TEXTS[i], "sense": s, "threshold": t}
                           for i, (s, t) in THRESHOLDS.items()},
            "paired": {c.item: f"{c.x} - {c.y}: {c.text}" for c in T.COMPARISONS},
            "primary family": list(T.PRIMARY), "secondary family": list(T.SECONDARY),
            "correction": "Holm", "level of a family": str(T.LEVEL)},
        "bootstrap": {"resamples": T.RESAMPLES, "seed": T.SEED, "units": {
            name: "stream" if s.domain is not None else "model" for name, s in plan.sources}},
        "files": sorted(RAW.values())}))


def closed_sets(plan: Plan) -> FrozenSet[str]:
    return frozenset(s.data for _, s in plan.sources if s.data in X.SETS)


def protocol_of(place: Place, plan: Plan, validation: Json, approval: Json) -> Json:
    """The documents of the final sets are opened here for their lists and hashes; no episode is.
    The projection is validation's, on the rows of the plan as they are and against its cap."""
    starts = listed(plan, closed_sets(plan))
    rows = rows_of(plan, starts)
    known = validation["projection"]
    usd = known["USD per million tokens"]
    return {**fixed(place, plan), "approval": approval, "starts": starts, "rows": {
        s.name: {f"{name}, {role}": n for (name, role), n in sorted(Counter(
            (r.set, r.role) for r in rows if r.stage == s.name).items())} for s in plan.stages},
        "rows in all": len(rows), "runs of an LLM arm": len(rows),
        "projection": projection(
            known["measured on validation"], stage_counts(plan, starts), plan.cap,
            (Fraction(usd["in"]), Fraction(usd["out"])), known["validation was cut"])}


def opened_protocol(place: Place) -> Tuple[Json, Plan]:
    """The protocol a final step runs under, and the final plan with the protocol's cap."""
    protocol = place.read(PROTOCOL_FILE)
    same(protocol.get("modules", {}), module_hashes(_here), "changed since the protocol")
    plan = capped(place, protocol.get("caps", {}).get("final"))
    own = fixed(place, plan)
    same({k: v for k, v in protocol.items() if k in own}, own, "not what the protocol fixes")
    return protocol, plan


GO_ON, STOP = "go on", "stop"


def against(validation: Json, cap: int, protocol: Optional[Json] = None) -> List[str]:
    """The readings a final run with this cap would go against: the stop rule's, then the
    projection's, of validation and on the protocol's own rows."""
    found = [validation["stop rule"]["reading"], *(
        reading(x["projection"], cap) for x in (validation, protocol) if x is not None)]
    return list(dict.fromkeys(x for x in found if x not in (GO_ON, FITS)))


def approval_of(date: Optional[str], despite: Sequence[str]) -> Json:
    """The owner's approval of the final run, as the protocol keeps it."""
    try:
        if date is None or datetime.date.fromisoformat(date).isoformat() != date:
            raise ValueError(date)
    except ValueError:
        raise Refused("protocol.json is written after the project owner's approval of the final "
                      "run: --approved YYYY-MM-DD") from None
    return {"approved": date, "despite": list(despite)}


def check_approval(approval: Json, readings: Sequence[str]) -> None:
    """Refuse an approval that does not name exactly the readings the final run goes against."""
    if sorted(approval["despite"]) != sorted(readings):
        raise Refused(f"the final run goes against the readings {list(readings)}, and the approval "
                      f"names {approval['despite']}: the project owner decides, --despite says it")


def opened_for(step: str, place: Place) -> Tuple[Plan, FrozenSet[str], Json]:
    """The one door to a closed set: the plan of a step, the sets it may open and the protocol
    (empty before there is one), after the conditions of the step. `step`: `validation`, `validate`,
    `final`, or `replay` for the steps after the final run. (`write_protocol` lists the documents of
    the final sets after the same conditions.)"""
    protocol: Json = {}
    plan = place.plans["validation"]
    if step in ("validation", "validate"):
        place.modules()
    else:
        protocol, plan = opened_protocol(place)
        validation = place.read(VALIDATION_FILE)
        if step == "final":
            same(protocol["modules"], place.modules(), "changed since the protocol")
            same(validation["modules"], protocol["modules"], "changed since the validation")
        approval = approval_of(protocol["approval"]["approved"], protocol["approval"]["despite"])
        check_approval(approval, against(validation, plan.cap, protocol))
        same(protocol, protocol_of(place, plan, validation, approval),
             "not what the protocol lists")
    return plan, closed_sets(plan), protocol


def check_absent(place: Place, run: str) -> None:
    """A run is made once: none of its files is there or in HEAD."""
    for name in names_of(run):
        place.check_new(name)
        if place.stand_in is None and T13.head_bytes(RESULTS / name) is not None:
            raise Refused(f"{name} is committed: the run was made")


def permitted(stopped: Optional[str], stopped_run: bool) -> None:
    """Refuse a run that stopped until the command line says that the owner has decided on it."""
    if stopped is not None and not stopped_run:
        raise Refused(f"the live run stopped ({stopped}): it is reported to the project owner "
                      f"first, who decides; --stopped-run goes on")


def stored_for(place: Place, run: str, plan: Plan, opened: FrozenSet[str], modules: Json,
               stopped_run: bool = False) -> Stored:
    """The stored run of a plan, made with these modules, this prompt and these options."""
    stored = stored_run(run, place.text)
    permitted(stored.stopped, stopped_run)
    same({k: stored.header.get(k) for k in ("plan", "starts", "modules", *asked_with())},
         {"plan": as_json(plan), "starts": listed(plan, opened), "modules": modules,
          **json.loads(json.dumps(asked_with()))}, f"the header of {run} is of another run")
    return stored


# ── the commands ────────────────────────────────────────────────────────────────────────────
def live(run: str, name: Optional[str], specs: Sequence[str], show: Callable[[str], None] = print
         ) -> None:
    """The live command. The conditions come first, then the writer (dspy and the daemon's version),
    and the files last."""
    if os.environ.get(LIVE_ENV) != "1":
        raise Refused(f"a live run is opt-in: {LIVE_ENV}=1")
    place = Place()
    opened: FrozenSet[str] = frozenset()
    if run == "development":
        if name is None or not re.fullmatch(r"[a-z0-9-]+", name) or not specs:
            raise Refused("a development run has a --name of a-z, 0-9 and -, and --rows")
        run = f"development_{name}"
        check_absent(place, run)
        plan, modules = development_plan(specs), module_hashes(_here)
    else:
        check_absent(place, run)
        plan, opened, _ = opened_for(run, place)
        modules = place.modules()
    check_live(plan)
    connect(place, run, plan, opened, modules, show)


def connect(place: Place, run: str, plan: Plan, opened: FrozenSet[str], modules: Json,
            show: Callable[[str], None]) -> None:
    """The live run after its conditions. When the versions or the writer cannot be had there is no
    file, and the run can be started again."""
    t9 = _t9()
    versions, writer = t9.versions(), t9.build_repair_writer(MODEL)
    make_run(place.path(REPLIES), run, plan, opened, writer,
             {"modules": modules, "versions": versions}, wait=time.sleep, show=show)


def check_live(plan: Plan) -> None:
    """A live run is one of the two registered plans, or development rows without a Wedge model."""
    if not registered(plan) and (
            plan.name != "development" or plan.cap != DEVELOPMENT_CAP
            or any(s.domain not in (None, "jam") for _, s in plan.sources)):
        raise Refused(f"the plan {plan.name!r} is not for a live run")


def scripted_run(run: str, place: Place, show: Callable[[str], None] = lambda text: None,
                 writer: Any = None) -> None:
    """The live path on a stand-in with the scripted writer in the place of the live one. Its waits
    are stored and take no time."""
    if place.stand_in is None:
        raise Refused("a scripted run is on a stand-in")
    plan, opened, _ = opened_for(run, place)
    check_absent(place, run)
    make_run(place.path(REPLIES), run, plan, opened, writer or Scripted(oracle_of(plan)),
             {"modules": place.modules(), "versions": {"writer": "scripted, seed 0"}},
             wait=lambda seconds: None, show=show)


def validate(place: Place, workers: int, usd: Tuple[Fraction, Fraction],
             stopped_run: bool = False) -> pathlib.Path:
    """`validation.json`: the two readings of the ADR, and what they are read from."""
    place.check_new(VALIDATION_FILE)
    plan, opened, _ = opened_for("validate", place)
    modules = place.modules()
    stored = stored_for(place, "validation", plan, opened, modules, stopped_run)
    rows = rows_of(plan, listed(plan, opened))
    replayed = replay(stored, plan, rows, opened, workers)
    never = {(x["request_sha256"], x["sample"]): x for r in replayed for x in r.never_asked}
    requests = [*stored.requests, *never.values()]
    found = measured(replayed, requests)
    first = found["first answers with a valid alternative or \"no repair\""]["all"]
    # a request that was not sent stands in the projection as one call
    rate = rates(replayed, [{**x, "calls": max(1, x["calls"])} for x in requests])
    final = place.plans["final"]
    if place.stand_in is not None:
        starts, basis = listed(final, frozenset()), "the stand-in's lists"
    else:
        # Wedge's list is the one of T13's data: no closed set is asked for it
        starts, basis = {"A": [i.listed() for i in T13.door_injections("wedge")]}, ESTIMATED
    cut = stored.stopped is not None or any(q["no answer"] in UNSENT for q in requests)
    return place.write_new(VALIDATION_FILE, {
        "format": FORMAT, "status": "validation data: no evidence for or against an arm",
        "modules": modules, "versions": stored.header["versions"], **asked_with(),
        "live run": {"finished": stored.finished, "stopped": stored.stopped, "calls": stored.calls,
                     "files": dict(stored.sha256)},
        "measured": found,
        "stop rule": {"rule": "stop when fewer than half of the first answers are valid", **first,
                      "reading": GO_ON if 2 * first["valid"] >= first["of"] else STOP},
        "projection": {"rows of": basis, "incomplete runs": len(found["incomplete runs"]),
                       **projection(rate, stage_counts(final, starts), final.cap, usd, cut)}})


def development_of(run: str, directory: pathlib.Path, workers: int) -> Json:
    """The measurements of a development run, when it replays on the code as it is."""
    try:
        stored = stored_run(run, lambda name: (directory.parent / name).read_text(
            encoding="utf-8"))
    except OSError as e:                                          # its text has the whole path
        return {"replays": False, "reason": f"a file cannot be read: {type(e).__name__}"}
    except Refused as e:
        return {"replays": False, "reason": str(e)}
    changed = [p for p, h in module_hashes(_here).items() if stored.header["modules"].get(p) != h]
    out: Json = {"finished": stored.finished, "stopped": stored.stopped,
                 "versions": stored.header["versions"],
                 "modules changed since": changed}
    try:
        plan = decoded(Plan, stored.header["plan"])
        check_live(plan)
        rows = rows_of(plan, listed(plan, frozenset()))
        replayed = replay(stored, plan, rows, frozenset(), workers)
    except Refused as e:
        return {**out, "replays": False, "reason": str(e)}
    return {**out, "replays": True, "rows": [list(r.key) for r in rows],
            **measured(replayed, stored.requests)}


def development(place: Place, workers: int) -> pathlib.Path:
    """`development.json`: the measurements of every development run in the results directory,
    without a projection."""
    place.check_new(DEVELOPMENT_FILE)
    directory = Place().path(REPLIES)
    calls = development_runs(directory)
    return place.write_new(DEVELOPMENT_FILE, {
        "format": FORMAT, "status": "development data: not evidence, not a gate result",
        "cap": DEVELOPMENT_CAP, "calls": sum(calls.values()),
        "runs": {run: {"calls": n, **development_of(run, directory, workers)}
                 for run, n in calls.items()}})


def write_protocol(place: Place, date: Optional[str], despite: Sequence[str] = (),
                   cap: Optional[int] = None) -> pathlib.Path:
    """`protocol.json`, after the owner's approval of `date`: the final run with the registered cap
    or a larger one, and in `despite` every reading it goes against. Validation's own readings are
    compared before a closed set opens; the protocol's projection, on B's own list, can add one."""
    place.check_new(PROTOCOL_FILE)
    approval = approval_of(date, despite)
    plan = capped(place, place.plans["final"].cap if cap is None else cap)
    validation = place.read(VALIDATION_FILE)
    same(validation["modules"], place.modules(), "changed since the validation")
    known = against(validation, plan.cap)
    if not set(known) <= set(despite):
        check_approval(approval, known)
    protocol = protocol_of(place, plan, validation, approval)
    check_approval(approval, against(validation, plan.cap, protocol))
    return place.write_new(PROTOCOL_FILE, protocol)


def write_raw(which: str, place: Place, workers: int, stopped_run: bool = False) -> pathlib.Path:
    """The raw outputs of a final set: neither the true document nor a test episode is read, but
    for the null start that is the true document."""
    place.check_new(RAW[which])
    plan, opened, protocol = opened_for("replay", place)
    stored = stored_for(place, "final", plan, opened, protocol["modules"], stopped_run)
    rows, name = rows_of(plan, protocol["starts"]), which.upper()
    replayed = replay(stored, plan, rows, frozenset(opened & {plan.source(name).data}), workers,
                      lambda r: r.set == name, judged=True)
    return place.write_new(RAW[which], {"format": FORMAT, "set": which,
                                        "raw": raw_block(stored, replayed)})


def evaluate(which: str, place: Place, workers: int, stopped_run: bool = False) -> pathlib.Path:
    """The evaluation block, added to the raw file: the facts the gate reads, and the report of the
    set. With `--out` the raw file is the regenerated one there, and its raw part must be the
    committed one."""
    plan, opened, protocol = opened_for("replay", place)
    data = place.read(RAW[which])
    if place.out is not None:
        own = json.loads(place.path(RAW[which]).read_text(encoding="utf-8"))
        if own["raw"] != data["raw"]:
            raise Refused(f"{place.path(RAW[which])}: its raw part is not the committed one")
        data = own
    permitted(data["raw"]["live run"]["stopped"], stopped_run)
    if "evaluation" in data:
        raise Refused(f"{RAW[which]} holds an evaluation: no result is written over")
    name = which.upper()
    rows = [r for r in rows_of(plan, protocol["starts"]) if r.set == name]
    judged = judged_set(data["raw"], plan, name, rows,
                        frozenset(opened & {plan.source(name).data}), workers)
    found = found_of(judged, plan, name, protocol["starts"][name], rows)
    data["evaluation"] = {"facts": {f.name: coded(getattr(judged, f.name))
                                    for f in dataclasses.fields(Judged)},
                          "reported": T.report(found)}
    path = place.path(RAW[which])
    path.write_text(T13.dump(data), encoding="utf-8")
    return path


def gate(place: Place, given: Mapping[str, str]) -> Json:
    """Gate G-H from the two evaluated files, under the protocol."""
    protocol, plan = opened_protocol(place)
    sets = {}
    for which, file in RAW.items():
        data, name = place.read(file), which.upper()
        if "evaluation" not in data:
            raise Refused(f"{file} is not evaluated")
        sets[name] = found_of(
            decoded(Judged, data["evaluation"]["facts"]), plan, name, protocol["starts"][name],
            [r for r in rows_of(plan, protocol["starts"]) if r.set == name])
    return T.gate(sets, given)


def scripted(place: Place, workers: int, show: Callable[[str], None] = print) -> Json:
    """Every step from the validation run to the gate on a stand-in."""
    def step(name: str, act: Callable[[], Any]) -> Any:
        begin = time.perf_counter()
        T13.USAGE = T13.Usage()
        found = act()
        show(f"{name}: {time.perf_counter() - begin:.1f} s; {T13.USAGE.text()}")
        return found
    step("validation run", lambda: scripted_run("validation", place, show))
    step("--validate", lambda: validate(place, workers, (Fraction(1), Fraction(1))))
    step("--protocol", lambda: write_protocol(place, "2000-01-01"))
    step("final run", lambda: scripted_run("final", place, show))
    for which in RAW:
        step(f"--raw {which}", functools.partial(write_raw, which, place, workers))
        step(f"--evaluate {which}", functools.partial(evaluate, which, place, workers))
    found: Json = step("--gate", lambda: gate(place, {i: T.MET for i in T.GIVEN}))
    return found


# ── the scripted writer: tests and `--scripted` only ────────────────────────────────────────
def oracle_of(plan: Plan) -> Dict[str, Optional[List[Json]]]:
    """Per start document of a stand-in, by its text, the patch that gives the true document (empty
    for the true one, None where none is written). For the scripted writer: no method has it."""
    from tests.test_t14_search import written_back
    out: Dict[str, Optional[List[Json]]] = {}
    for name, source in plan.sources:
        if source.data in X.SETS:
            raise Refused("the scripted writer opens no closed set")
        for unit in plan.units(name):
            true, *_ = own = starts_of(source, unit, None)
            out.update({canonical_key(i.document): written_back(true.document, i.document)
                        for i in own})
    return out


class Scripted:
    """A scripted LLM in the place of `tests.t9_live.LiveRepairWriter`, with its records and its
    errors. It is an ORACLE: beside the request it holds the patches that undo the removals
    (`oracle_of`). Its answer is a function of the request, the sample and the seed: such a patch on
    a start document, a wrong patch, a candidate of the statistical proposer, several
    alternatives, "no repair", text that cannot be read, nothing, or a transport error. An invalid
    answer is revised into a valid one or into a second invalid one."""

    KINDS = (*["inverse"] * 5, *["candidate"] * 4, *["several"] * 3, *["no repair"] * 3,
             *["wrong"] * 2, *["invalid"] * 2, "empty", "transport")

    def __init__(self, oracle: Mapping[str, Optional[List[Json]]], seed: int = 0,
                 kinds: Sequence[str] = KINDS) -> None:
        self.oracle, self.seed, self.kinds = oracle, seed, tuple(kinds)
        self.records: List[Any] = []
        self.requests: List[Key] = []
        self.lm: Any = self                         # an attempt begins as the live writer's does

    def copy(self, **kwargs: Any) -> None:
        """The `lm.copy` of an attempt: there is no LM."""

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str:
        t9 = _t9()
        revise = isinstance(request, RepairReviseRequest)
        sha256 = repair_prompt_hash(request)
        self.requests.append((sha256, sample))
        rng = random.Random(int(text_sha(f"{self.seed}|{sample}|{sha256}"), 16))
        record = t9.CallRecord(sha256, "repair_revise" if revise else "repair", sample,
                               f"scripted, seed {self.seed}", t9.repair_options())
        self.records.append(record)
        kind = rng.choice(self.kinds)
        failed = 1 + t9.TRANSPORT_RETRIES if kind == "transport" else rng.random() < 0.05
        for k in range(failed):
            self.lm.copy(seed=sample)
            record.attempts.append({"attempt": k, "seconds": 0.5, "error": "ConnectionError: x"})
        if kind == "transport":
            record.error = "ConnectionError: x"
            raise t9.TransportError(record)
        self.lm.copy(seed=sample)
        record.seconds = rng.randint(50, 300) / 10
        record.attempts.append({"attempt": int(failed), "seconds": record.seconds, "error": None})
        record.messages = repair_messages_of(request)
        record.raw_completion = record.answer = self.answer(request, kind, rng)
        record.thinking_chars, record.finish_reason, record.cut = 100, "stop", False
        record.prompt_tokens = len(record.messages[0]["content"]) // 4
        record.completion_tokens = 500 + len(record.answer) // 4
        return record.answer

    def answer(self, request: AnyRepairRequest, kind: str, rng: random.Random) -> str:
        """In the LLM's form, by the helpers of the tests of S1 and S2."""
        from pomdp.candidates import candidates
        from tests.test_t14_proposals import Speaker, as_text, as_written
        from tests.test_t14_search import GARBAGE, document_of
        if kind == "empty":
            return ""
        if kind == "invalid":
            return rng.choice((GARBAGE, as_text([[{"op": "replace_skill"}]]), as_text("none")))
        if kind == "no repair":
            return as_text([])
        lineage = P.open_lineage(document_of(request))

        def candidate() -> List[Json]:
            return as_written(rng.choice(tuple(candidates(lineage))), lineage, rng)
        back = self.oracle.get(lineage.text)
        if kind == "inverse" and back is not None:
            return as_text([back] if back else [], rng)
        if kind == "wrong":
            return as_text([Speaker(lineage, rng).patch() if rng.random() < 0.3 else candidate()],
                           rng)
        if kind == "several":
            return as_text([candidate(), *([back] if back else []), candidate()], rng)
        return as_text([candidate()], rng)


# ── the command line ────────────────────────────────────────────────────────────────────────
def price(text: str) -> Fraction:
    value = Fraction(text)
    if value < 0:
        raise ValueError(text)
    return value


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t14_runs")
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument("--live", choices=("development", "validation", "final"))
    step.add_argument("--list", nargs="+", metavar="ROW")
    step.add_argument("--scripted", type=pathlib.Path, metavar="DIR")
    for name in ("development", "validate", "protocol", "gate"):
        step.add_argument(f"--{name}", action="store_true")
    step.add_argument("--raw", choices=tuple(RAW))
    step.add_argument("--evaluate", choices=tuple(RAW))
    parser.add_argument("--name", help="of a development run")
    parser.add_argument("--rows", nargs="+", default=[], metavar="ROW")
    parser.add_argument("--usd-in", type=price, help="USD per million prompt tokens")
    parser.add_argument("--usd-out", type=price, help="USD per million answer tokens")
    parser.add_argument("--approved", metavar="YYYY-MM-DD",
                        help="the date of the owner's approval of the final run")
    parser.add_argument("--final-cap", type=int, metavar="N",
                        help="the cap the owner approved, when it is above the registered one")
    parser.add_argument("--despite", nargs="+", default=[], metavar="READING",
                        help="the readings of validation the approval goes against")
    parser.add_argument("--given", nargs="+", default=[], metavar="ITEM=met|missed")
    parser.add_argument("--stopped-run", action="store_true",
                        help="the project owner has decided on a run that stopped")
    parser.add_argument("--workers", default="auto", help="a number of processes, or auto")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--stand-in", nargs="?", const="small", choices=tuple(STAND_INS))
    args = parser.parse_args(argv)
    if args.workers != "auto" and not (args.workers.isdecimal() and int(args.workers)):
        parser.error("--workers is a positive number or auto")
    if args.live and (args.out is not None or args.stand_in is not None):
        parser.error("a live run writes into the results directory, and never on a stand-in")
    if (args.name or args.rows) and args.live != "development":
        parser.error("--name and --rows are for --live development")
    if args.stand_in is not None and args.out is None and args.scripted is None:
        parser.error("--stand-in needs --out")
    if args.stopped_run and not (args.validate or args.raw or args.evaluate):
        parser.error("--stopped-run is for --validate, --raw and --evaluate")
    if not args.protocol and (args.approved or args.despite or args.final_cap is not None):
        parser.error("--approved, --final-cap and --despite are for --protocol")
    if args.validate and None in (args.usd_in, args.usd_out):
        parser.error("--validate needs --usd-in and --usd-out")
    given = dict(x.partition("=")[::2] for x in args.given)
    if args.gate and (set(given) != set(T.GIVEN)
                      or not set(given.values()) <= {T.MET, T.MISSED}):
        parser.error(f"--gate needs --given with {T.MET} or {T.MISSED} for {' '.join(T.GIVEN)}")
    place = Place(args.out, args.stand_in)
    begin = time.perf_counter()
    try:
        if args.live:
            live(args.live, args.name, args.rows, lambda text: print(text, flush=True))
            with contextlib.suppress(Exception):                 # a closed pipe, as in the run
                print(f"{args.live}: {time.perf_counter() - begin:.0f} s")
            return 0
        if args.list:
            for row in rows_of(plan := development_plan(args.list), listed(plan, frozenset())):
                print(row.start, row.role, evidence_name(row), f"sample {row.sample}", sep="; ")
            return 0
        workers, why = T13.workers_of(args.workers)
        print(f"{workers} process(es), {why}")
        if args.scripted is not None:
            print(json.dumps(scripted(Place(args.scripted, args.stand_in or "small"), workers),
                             indent=1))
            return 0
        if args.gate:
            print(json.dumps(gate(place, given), indent=1))
            return 0
        path = (validate(place, workers, (args.usd_in, args.usd_out), args.stopped_run)
                if args.validate else
                development(place, workers) if args.development else
                write_protocol(place, args.approved, args.despite, args.final_cap)
                if args.protocol else
                write_raw(args.raw, place, workers, args.stopped_run) if args.raw else
                evaluate(args.evaluate, place, workers, args.stopped_run))
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"{path}: {time.perf_counter() - begin:.0f} s; {T13.USAGE.text()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
