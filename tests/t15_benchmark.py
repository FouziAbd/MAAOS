"""Phase T15, A.19: the benchmark of four orders of work on development data, the rule that chooses
one, and the forecast of the final run (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, A.19, P11, P16, P17 and B1 to B6. It
measures speed, memory and limits. It says nothing about the method: the units are known cases with
development seeds, and the arms that ask get answers from a stand-in inside this module.

    units, protocol, short     the work: 24 units with 264 unit-arms, and 8 short ones
    StandIn, live              the answers in the place of a language model; a live pass and its checks
    run, interruptions, sequence   the runs, each in a process of its own, measured from outside
    correct, engineering, choose   the rule: B1, B2 and B5; B3 and B4; which arrangement
    elapsed, check, forecast, calendar   B6: the order of work played, its error, the time of the final run
    evidence, numbers, unchanged   the one committed file, what follows from it alone, and K3

The rule and the calculation were committed before the first run. Both are functions of what was
measured and of nothing else, they compare exact numbers, and what they leave open is said to be the
decision of the project owner.

What the calculation of B6 reads. The content of the work is known without a clock: the episodes, the
looks and the policies that a unit-arm asks for, in their order. Seconds come from runs that are not the
predicted one. The committed validation run gives the content of the final run.

Readings, where A.19 leaves a choice.

    B1     every file of `raw/` is compared except `times_raw.json`. No manifest has its sha256, so none
           is left out
    choice "differ by more than 10 percent" is said of the longer run against the shorter one. A time is
           needed when the answer of a rule depends on it
    B6     the predicted part of a run is what the order of work decides: from its first solver process
           to its last finished unit. The open loop and the assembly after it are the same in every
           arrangement and are given to the forecast as they were measured. The correction is then
           applied to all of P0
    B6     the validation has five streams of a start. A unit of the final run with a stream above 4 takes
           the content of the streams 0 to 4 in turn

    python -B -m tests.t15_benchmark before | sequence | evidence | numbers | evidence-unchanged
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import functools
import gzip
import json
import os
import random
import re
import resource
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    Callable,
    Collection,
    Deque,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import session as N
from pomdp.candidates import candidates
from pomdp.hybrid import alias
from pomdp.repair import AnyRepairRequest, RepairReviseRequest, repair_prompt_hash
from runtime.loop import ExecutiveLoopManager
from shared.faults import FaultKind, InfrastructureFault
from shared.planner_result import PlannerFailure
from tests import t9_live
from tests import t15_data as D
from tests import t15_loop as L
from tests import t15_runs as R

Json = Dict[str, Any]
GIB = 1024 ** 3
HOUR = 3_600


# ── 1. the arrangements, the units and their protocols ──────────────────────────────────────
@dataclass(frozen=True)
class Arrangement:
    """How the work is given out. `beside`: the order of A.19, in which a solver works beside the
    workers; without it all of them wait for it, as in the validation."""
    workers: int
    team: int
    beside: bool


ARRANGEMENTS: Mapping[int, Arrangement] = {
    1: Arrangement(2, 4, False), 2: Arrangement(2, 4, True),
    3: Arrangement(2, 2, True), 4: Arrangement(3, 2, True)}
BLOCKS = (1, 2)
#: The eight runs in their order: every arrangement once, and then once more the other way round.
ORDER: Tuple[Tuple[int, int], ...] = tuple(
    (a, b) for b, listed in zip(BLOCKS, ((1, 2, 3, 4), (4, 3, 2, 1))) for a in listed)


def arms(*more: str) -> Tuple[str, ...]:
    """The nine arms of every unit of the final run and some more, in the order of the final run."""
    return (*(a for a in D.ARMS + D.CONTRAST if a in D.OFFLINE or a in more), *D.FACTORS)


ALL = arms("L", "H0", "H1", *D.CONTRAST)
ORDINARY: Mapping[str, Tuple[str, ...]] = {
    "9": arms(), "10": arms("H1"), "12": arms("L", "H0", "H1")}
#: The last 16 units, in a fixed mixed order.
MIXED = "9 9 10 9 9 9 12 9 9 9 10 9 9 9 12 9".split()
#: The first unit of the benchmark and of its short runs, in the range of the development data and
#: apart from the units of every other development run.
FIRST, FIRST_SHORT = 300, 340


def _spread(first: int, kinds: Sequence[Tuple[str, ...]]) -> Tuple[D.Unit, ...]:
    """Units with these arms on the development starts of Wedge, one start after the other."""
    starts = D.regression()
    return tuple(D.Unit(first + i, starts[i % len(starts)].id, i // len(starts), held)
                 for i, held in enumerate(kinds))


def units() -> Tuple[D.Unit, ...]:
    """24 units, 264 unit-arms: first 8 with all 14 arms, each on a start of its own, as the units of
    stratum E stand together in the final run."""
    return _spread(FIRST, [ALL] * 8 + [ORDINARY[k] for k in MIXED])


def short_units() -> Tuple[D.Unit, ...]:
    return _spread(FIRST_SHORT, [ALL, *(ORDINARY[k] for k in "9 10 12".split()), ALL,
                                 *(ORDINARY[k] for k in "12 9 10".split())])


def protocol(given: Sequence[D.Unit], *, horizon: int = N.HORIZON,
             episodes: Tuple[int, int] = (len(D.EVALUATED[10]), len(D.EVALUATED[N.HORIZON])),
             held_out: int = len(D.HELD_OUT), open_loop: int = 40,
             settings: Optional[DP.SolverSettings] = None) -> Json:
    """The protocol of a development run in which every unit has its own arms: whole schedules, the
    evaluation and the held-out set of the final run, and the open loop under the one arm that it
    has there. `settings`: of another solver than the pinned one."""
    made = R.development(D.WEDGE, list(dict.fromkeys(u.start for u in given)), arms(),
                         horizon=horizon, episodes=episodes, held_out=held_out,
                         open_loop_units=open_loop, open_loop_arms=D.GENERATED[D.FINAL].arms,
                         settings=settings or D.settings())
    return {**made, "units": [u.to_json() for u in given]}


def short(settings: Optional[DP.SolverSettings] = None) -> Json:
    """The protocol of the interrupted runs: 8 units, episodes to 40."""
    return protocol(short_units(), horizon=40, episodes=(5, 10), held_out=10, open_loop=2,
                    settings=settings)


# ── 2. the stand-in for the language model ──────────────────────────────────────────────────
#: The answers of T14: the lengths and the seconds of the stand-in are theirs.
REPLIES = D.ROOT / "docs" / "thesis" / "results" / "t14" / "replies" / "final.jsonl"
STAND_IN = "a stand-in inside of the program"
#: The diagnostic file of a live pass, in the folder of its run as the command of the live pass has it.
DIARY = Path("diagnostics") / "requests.jsonl"
#: The kinds of an answer with their parts in 100. A usable answer has two alternatives that change the
#: model, or none. `slowest`: one with alternatives, after the largest stored time.
CHANGES, NOTHING, MALFORMED, TRUNCATED, EMPTY, SLOWEST, SILENT = (
    "changes", "nothing", "malformed", "truncated", "empty", "slowest", "silent")
PARTS = ((CHANGES, 32), (NOTHING, 24), (MALFORMED, 12), (TRUNCATED, 12), (EMPTY, 10), (SLOWEST, 10))


class Reply(NamedTuple):
    """What the provider makes of a request: the seconds of its attempts, and the text, which is None when
    every attempt failed."""
    kind: str
    seconds: Tuple[float, ...]
    text: Optional[str]
    tokens: Tuple[int, int]


class _Stored(NamedTuple):
    seconds: float
    length: int
    tokens: Tuple[int, int]


@functools.lru_cache(maxsize=None)
def _stored() -> Tuple[_Stored, ...]:
    out = []
    with open(REPLIES, encoding="utf-8") as lines:
        for line in lines:
            x = json.loads(line)
            out.append(_Stored(sum(a["seconds"] for a in x["attempts"]), len(x["raw_completion"]),
                               (x["prompt_tokens"], x["completion_tokens"])))
    return tuple(out)


def silent(given: Iterable[D.Unit]) -> Tuple[int, ...]:
    """The units for which the provider never has an answer: those in which H1 alone asks. Each loses
    one request, since its arm asks nothing after it. With the one that a kill interrupts they are not
    more than the pauses of a pass, so that every one has its second cycle, whatever the order of the
    requests is; otherwise the stored lines would depend on it."""
    return tuple(u.unit for u in given if set(u.arms) & set(R.LIVE) == {"H1"})


def kind_of(request: str, unit: int, never: Collection[int]) -> str:
    """The kind of the answer to the request with this sha256, whose sample number is its unit."""
    if unit in never:
        return SILENT
    left = int(request[:8], 16) % 100
    for kind, part in PARTS:
        left -= part
        if left < 0:
            return kind
    raise AssertionError("the parts are not 100")


def reply(request: AnyRepairRequest, unit: int, never: Collection[int]) -> Reply:
    """The answer as a function of what is sent, the messages and the sample number, and of nothing
    else. It has a length, a time and token counts that T14 has stored together."""
    digest, stored = repair_prompt_hash(request), _stored()
    kind, rng = kind_of(digest, unit, never), random.Random(digest)
    like = stored[int(digest[8:16], 16) % len(stored)]
    if kind == SILENT:
        return Reply(kind, tuple(rng.choice(stored).seconds for _ in range(R.CYCLE)), None, like.tokens)
    seconds = max(x.seconds for x in stored) if kind == SLOWEST else like.seconds
    if kind == EMPTY:
        return Reply(kind, (seconds,), "", like.tokens)
    patches = [] if kind == NOTHING else _patches(request, rng)
    text = json.dumps({"diagnosis": ["One sentence."], "patches": patches})
    said = "An invented answer. "
    text = (said * (1 + (like.length - len(text)) // len(said)) if like.length > len(text) else "") + text
    if kind in (MALFORMED, TRUNCATED):                    # without its end, but whole for the provider or cut
        text = text[:-len(text) // 3]
    return Reply(kind, (seconds,), text, like.tokens)


def _patches(request: AnyRepairRequest, rng: random.Random) -> List[List[Json]]:
    """Two changes of the model that the request shows, drawn from the enumerated ones and written as the
    prompt asks for it: a case by its alias."""
    shown = request.request if isinstance(request, RepairReviseRequest) else request
    lineage = P.open_lineage(_plain(json.loads(shown.model)))
    out = []
    for candidate in rng.sample(list(candidates(lineage)), 2):
        operations = []
        for op in candidate.operations:
            data = P.operation_to_json(op)
            for field in ("case", "keep", "drop"):
                if field in data:
                    data[field] = alias(data["node"], lineage.ids(data["node"]).index(data[field]))
            operations.append(data)
        out.append(operations)
    return out


def _plain(shown: Any) -> Any:
    """A document without the aliases of its cases."""
    if isinstance(shown, dict):
        return {k: _plain(v) for k, v in shown.items() if k != "case"}
    return [_plain(x) for x in shown] if isinstance(shown, list) else shown


class StandIn:
    """A `Binding` that sends nothing. It waits as long as its answer says and writes down when every
    attempt began and ended. `interrupt` is asked in the middle of an attempt. `diary`: the diagnostic file
    of A.20, which it tells of every attempt and of a raw reply."""

    def __init__(self, log: Path, never: Collection[int], sleep: Callable[[float], None] = time.sleep,
                 interrupt: Callable[[int], None] = lambda unit: None, diary: Any = None) -> None:
        self.records: List[Any] = []
        self._log, self._never, self._sleep, self._interrupt = log, never, sleep, interrupt
        self._diary = diary

    def _note(self, **said: Any) -> None:
        _append(self._log, {**said, "at": time.time()}, durable=False)

    def _told(self, said: Reply) -> None:
        if said.text is None:
            self._diary.end(ConnectionError("no answer"))
            return
        self._diary.reply(json.dumps({
            "model": STAND_IN, "message": {"role": "assistant", "content": said.text},
            "done_reason": "length" if said.kind == TRUNCATED else "stop",
            "prompt_eval_count": said.tokens[0], "eval_count": said.tokens[1]}))
        self._diary.end()

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str:
        said, digest = reply(request, sample, self._never), repair_prompt_hash(request)
        record = t9_live.CallRecord(digest, "repair", sample, STAND_IN, {})
        self.records.append(record)
        for n, seconds in enumerate(said.seconds):
            self._note(event="begin", unit=sample, request=digest, attempt=n, kind=said.kind)
            if self._diary is not None:
                self._diary.begin()
            self._interrupt(sample)
            self._sleep(seconds)
            self._note(event="end", unit=sample, request=digest, attempt=n)
            if self._diary is not None:
                self._told(said)
            record.error = "ConnectionError: no answer" if said.text is None else None
            record.attempts.append({"attempt": n, "seconds": seconds, "error": record.error})
        if said.text is None:
            raise t9_live.TransportError(record)
        record.raw_completion = record.answer = said.text
        record.prompt_tokens, record.completion_tokens = said.tokens
        record.cut = said.kind == TRUNCATED
        record.finish_reason = "length" if record.cut else "stop"
        return said.text


class Clock:
    """The clock of the pauses, which only sleeping moves: 30 minutes take no time here."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def check_live(place: Path, others: Sequence[Path] = ()) -> Json:
    """What a live pass of the benchmark has to have shown, each point with what was found. `place`: the
    folder of the pass; `others`: those of other passes over the same units."""
    plan, own = _read(place / "plan.json"), _read(place / "protocol.json")
    given = [D.Unit(u["unit"], u["start"], u["stream"], tuple(u["arms"])) for u in own["units"]]
    folder, how, never = place / "live", plan["how"], silent(given)
    header = R.read_canonical(folder / "header.json")
    ledger = R.Ledger(folder / "ledger.jsonl", header["ceilings"]["logical requests"],
                      DP.sha256((folder / "header.json").read_bytes()))
    answers = R.Answers(folder / "answers", header["asked with"]["model"])
    R.agree(ledger, answers)
    lines = {(u, d): line for u in answers.units() for d, line in answers.of(u).items()}
    calls, solves = _calls(place), _lines(place / "run" / "batches.jsonl")
    events = _lines(folder / "ledger.jsonl")
    from tests import t15_diagnostics                     # A.20: beside the evidence
    diary = t15_diagnostics.read(place / "run" / DIARY)
    noted = [(x["unit"], x["request"], x["attempt"], x["ended"] is not None) for x in diary["attempts"]]
    sent = [(e["unit"], e["request"]) for e in events if e["event"] == "sent"]
    asked = [(x["unit"], x["request"]) for x in calls if x["attempt"] == 0]
    kinds = {key: kind_of(key[1], key[0], never) for key in lines}
    hands, watched = _hands(place), _peaks(place)
    interrupted = [e for e in events if e["event"] == "cycle" and e["interrupted"]]
    overlap = [x for x in calls for s in solves
               if s["begin"] < (x["end"] or x["begin"]) and x["begin"] < s["end"]]
    rounds = [p for w in _lines(place / "workers.jsonl") for p in w["phases"]]
    together = sum(s["begin"] < end and begin < s["end"] for begin, end in rounds for s in solves)
    made = sum(x["end"] is not None for x in calls)
    counts = ledger.counts()
    wrong = [key for key, line in lines.items() if not _as_registered(line, kinds[key])]
    digests = {str(u): answers.digest(u) for u in answers.units()}
    same = [{str(u): x.digest(u) for u in x.units()} == digests for x in (
        R.Answers(o / "live" / "answers", header["asked with"]["model"]) for o in others)]
    points: List[Tuple[str, bool, Any]] = [
        ("workers", hands["most at once"] == how["workers"], hands["most at once"]),
        ("units of a worker", hands["largest team"] == min(how["team"], hands["share"]),
         hands["largest team"]),
        ("the solver and the workers take turns", bool(rounds and solves) and not together,
         {"rounds of work": len(rounds), "overlaps": together}),
        ("the pass has ended", ledger.ended is not None and ledger.stopped is None, counts),
        ("killed once with an open request, and started again", len(interrupted) == 1
         and plan["starts"] == 2, {"interrupted cycles": len(interrupted), "starts": plan["starts"]}),
        ("no solver works while a request is open", not overlap and bool(solves),
         {"solver processes": len(solves), "overlaps": len(overlap)}),
        ("one request at a time", all(a["end"] is None or a["end"] <= b["begin"]
                                      for a, b in zip(calls, calls[1:])), len(calls)),
        ("the requests of the ledger were asked, in its order", sent == asked, len(sent)),
        ("one stored line for each request", set(lines) == set(sent), len(lines)),
        ("the diagnostic file has two lines of every attempt, and one of the killed one", noted == [
            (x["unit"], x["request"], x["attempt"], x["end"] is not None) for x in calls]
         and len(diary["openings"]) == 2 and not diary["cut lines"], len(noted)),
        ("the account has every attempt", counts["provider attempts"] == made + R.CYCLE * len(interrupted)
         and counts["attempts known to be billed"] == sum(k != SILENT for k in kinds.values()),
         {"ledger": counts["provider attempts"], "ended attempts": made}),
        ("every kind of answer is there", set(kinds.values()) == {k for k, _ in PARTS} | {SILENT},
         dict(sorted(collections.Counter(kinds.values()).items()))),
        ("every answer is treated as registered", not wrong, len(wrong)),
        ("the limits hold", not _above(watched), watched),
        ("the same stored answers as in the other passes", all(same), len(same))]
    return {"arrangement": plan["arrangement"], "holds": all(ok for _, ok, _ in points),
            "points": [{"what": what, "holds": ok, "found": found} for what, ok, found in points],
            "answers": digests}


def _as_registered(line: Json, kind: str) -> bool:
    """16.4 on one stored line: a request without an answer has two cycles of three attempts; an answer
    that is empty or cut is stored and is not read; a malformed one is read, and gives nothing."""
    if kind == SILENT:
        return line["answer"] is None and line["cycles"] == 2 and len(line["attempts"]) == 2 * R.CYCLE
    whole = line["answer"] is not None and len(line["attempts"]) == 1
    slow = kind != SLOWEST or line["attempts"][0]["seconds"] == max(x.seconds for x in _stored())
    return whole and slow and R.usable(line) == (kind not in (TRUNCATED, EMPTY)) and (
        line["finish"] == "length") == (kind == TRUNCATED)


def _calls(place: Path) -> List[Json]:
    """The attempts as the stand-in wrote them down, each with its begin and its end; one that a kill
    interrupted has none."""
    out: List[Json] = []
    for x in _lines(place / "asked.jsonl"):
        if x["event"] == "begin":
            out.append({**x, "begin": x["at"], "end": None})
        else:
            out[-1]["end"] = x["at"]
    return out


# ── 3. the runs, each in a process of its own ───────────────────────────────────────────────
#: A run has a folder: `plan.json` and `protocol.json` say what it is; `run/` is the folder of the
#: production code; the other files are what was measured from outside of it.
REAL_SERVE, REAL_EPISODE, REAL_SYNC = R._serve, L.run_episode, os.fsync
#: The episodes of the short runs that a fault ends: one of class A and one of class B.
FAULTS = {(f"{D.DEVELOPMENT}-{FIRST_SHORT + 1}/S1", 12): "A", (f"{D.DEVELOPMENT}-{FIRST_SHORT + 2}/P", 15): "B"}


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _lines(path: Path) -> List[Json]:
    return [json.loads(x) for x in path.read_bytes().splitlines()] if path.is_file() else []


def _write(path: Path, data: Any) -> None:
    R.write_durably(path, DP.canonical(data))


def _append(path: Path, data: Json, durable: bool = True) -> None:
    """A line at the end of a file, in one piece whoever else writes to it."""
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(handle, json.dumps(data).encode("utf-8") + b"\n")
        if durable:
            REAL_SYNC(handle)
    finally:
        os.close(handle)


class _Fails(ExecutiveLoopManager):
    """The third cycle of an episode has a fault: `kind` A, before the backend was asked; B, after it."""
    kind, cycles = "A", 0

    def _run_cycle(self, step: int, snapshot: Any) -> Any:
        self.cycles += 1
        return super()._run_cycle(step, snapshot)

    def _plan(self, snapshot: Any) -> Any:
        if self.kind == "A" and self.cycles == 3:
            return PlannerFailure(error="no plan, by the benchmark")
        return super()._plan(snapshot)

    def _monitor(self, *given: Any, **named: Any) -> Any:
        if self.kind == "B" and self.cycles == 3:
            return (), InfrastructureFault(kind=FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE,
                                           message="no monitor, by the benchmark",
                                           source="runtime/loop.py::_monitor")
        return super()._monitor(*given, **named)


class _FailsLate(_Fails):
    kind = "B"


def _faulty_episode(*given: Any, **named: Any) -> L.Ran:
    """`run_episode` with the faults of the short runs, in learning episodes alone."""
    kind = FAULTS.get((named.get("unit", ""), named["position"]))
    if kind is not None:
        named["loop_class"] = _Fails if kind == "A" else _FailsLate
    return REAL_EPISODE(*given, **named)


class Writes:
    """In the place of `os.fsync`: what is written down durably by a process, by the unit and the kind of
    file, with the number, the bytes and the seconds; and the point at which it kills itself."""

    def __init__(self, place: Path, kill: Optional[str]) -> None:
        self._place, self._kill, self._size = place, kill, {}      # type: Path, Optional[str], Dict[str, int]
        self._lock = threading.Lock()
        self.found: Dict[Tuple[Optional[int], str], List[float]] = {}

    def __call__(self, handle: int) -> None:
        path = Path(os.readlink(f"/proc/self/fd/{handle}"))
        unit, kind = kind_of_file(path, self._place / "run")
        if (self._kill, kind) in ((KILLS[1], "cache/*"), (KILLS[3], "work/harness/episodes.jsonl"),
                                  (KILLS[4], "parts/unit.json")):
            die(self._place, str(self._kill))              # before it is durable, and has its name
        began, size = time.perf_counter(), os.fstat(handle).st_size
        REAL_SYNC(handle)
        seconds = time.perf_counter() - began
        with self._lock:
            grown = 0 if kind.endswith("/") else max(0, size - self._size.get(str(path), 0))
            self._size[str(path)] = size
            row = self.found.setdefault((unit, kind), [0, 0, 0.0])
            for i, more in enumerate((1, grown, seconds)):
                row[i] += more
        if (self._kill, kind) == (KILLS[2], "cache/"):
            die(self._place, KILLS[2])                     # the entry is there, and no worker has it

    def to_json(self) -> List[Json]:
        return [{"unit": unit, "kind": kind, "number": int(n), "bytes": int(b), "seconds": s}
                for (unit, kind), (n, b, s) in sorted(self.found.items(), key=lambda x: str(x[0]))]


def kind_of_file(path: Path, root: Path) -> Tuple[Optional[int], str]:
    """The unit that a file is of, and its kind: its path in the run without the unit and the arm, a
    star for a name that is a digest or drawn, a slash after a folder."""
    if not path.is_relative_to(root):
        return None, "beside the run"
    parts, unit = list(path.relative_to(root).parts), None
    if parts[0] == "work" and len(parts) > 1:
        unit = int(parts.pop(1).rpartition("-")[2])
        parts = [p for p in parts if p not in R.ARMS]
    folder = path.is_dir()
    if not folder and parts:
        name = parts[-1].removeprefix(".tmp-")
        if found := re.fullmatch(r"unit_(\d+)(\..+)", name):
            unit, name = int(found[1]), "unit" + found[2]
        elif re.fullmatch(r"(?:[0-9a-f]{64}-?)+(\..+)?", name) or "." not in name:
            name = "*"
        parts[-1] = name
    return unit, "/".join(parts) + "/" * folder


def die(place: Path, point: str) -> None:
    """The process kills itself, once in a run for each point, and writes down before what it is killed
    for. The kill comes from here: the production code has nothing for it."""
    marker = place / f"killed {point}"
    try:
        os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
    except FileExistsError:
        return
    _append(place / "kills.jsonl", {"point": point, "at": time.time()})
    os.kill(os.getpid(), signal.SIGKILL)


class _Pipe:
    """The pipe of a worker. It tells the hand when a round of work is told to the main process, and when
    the waiting begins and is over."""

    def __init__(self, pipe: Any, hand: "Hand") -> None:
        self._pipe, self._hand = pipe, hand

    def send(self, said: Any) -> None:
        if said[0] == "advanced":
            self._hand.phases.append((self._hand.at, time.time()))
        self._pipe.send(said)

    def recv(self) -> Any:
        self._hand.waits()
        self._pipe.poll(None)
        self._hand.goes_on()
        return self._pipe.recv()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipe, name)


class Hand:
    """A worker seen from outside of its code: what it does for each unit and arm, in content and in
    seconds, and how long it works and waits. Work of a round that is of no single unit, such as what
    goes through the pipe, is shared by the units of the round."""

    def __init__(self, place: Path, writes: Writes, live: bool) -> None:
        self._place, self._writes, self._live = place, writes, live
        self._began = time.perf_counter()                 # the work since the last waiting
        self.at = time.time()                             # the same by the clock of the machine
        self.phases: List[Tuple[float, float]] = []       # the rounds of work by that clock
        self._stopped = 0.0
        self._inner = 0.0                                 # waited inside of a unit in this round
        self._in_units = 0.0                              # of the seconds of the round
        self._unit: Optional[int] = None
        self._round: List[int] = []
        self._over: List[int] = []
        self.working = self.waiting = 0.0
        self.waits_, self.teams = 0, []                   # type: int, List[int]
        self.whole: Dict[int, float] = collections.defaultdict(float)
        self.held_out: Dict[int, float] = collections.defaultdict(float)
        self.ends: Dict[int, float] = {}
        self.steps: Dict[Tuple[int, str], List[List[int]]] = {}
        self.wants: Dict[Tuple[int, str], List[str]] = {}
        self.seconds: Dict[Tuple[int, str], List[float]] = {}
        self.limit: Optional[int] = None
        self._patch()

    # the waiting
    def waits(self) -> None:
        self._stopped = time.perf_counter()
        if self._unit is None:                            # the round is over
            spent = self._stopped - self._began - self._inner
            self.working += spent
            for unit in self._round:
                self.whole[unit] += (spent - self._in_units) / len(self._round)
            for unit in self._over:
                self._tell(unit)
            if self._round:
                self.teams.append(len(self._round))
                self._round, self._over, self._in_units = [], [], 0.0
            self._inner = 0.0

    def goes_on(self) -> None:
        now = time.perf_counter()
        self.waiting, self.waits_ = self.waiting + now - self._stopped, self.waits_ + 1
        if self._unit is None:
            self._began, self.at = now, time.time()
        else:
            self._inner += now - self._stopped

    # the work
    def _in(self, unit: int, call: Callable[[], Any]) -> Any:
        began, inner = time.perf_counter(), self._inner
        self._unit = unit
        try:
            return call()
        finally:
            spent = time.perf_counter() - began - (self._inner - inner)
            self.whole[unit] += spent
            self._in_units += spent
            self._unit = None
            if unit not in self._round:
                self._round.append(unit)

    def _patch(self) -> None:
        """This process ends with its worker, so nothing is put back."""
        hand, opened, finish, explore, advance = (
            self, R.Working.__init__, R.Working.finish, D.explore, R.Member.advance)

        def opened_(x: Any, job: R.Job, unit: D.Unit, *given: Any) -> None:
            hand.limit = resource.getrlimit(resource.RLIMIT_AS)[0]
            hand._in(unit.unit, lambda: opened(x, job, unit, *given))

        def around(name: str) -> None:
            real = getattr(R.Working, name)
            setattr(R.Working, name, lambda x, *given: hand._in(x.unit.unit, lambda: real(x, *given)))

        def finished(x: Any) -> Any:
            unit, before = x.unit.unit, hand.whole[x.unit.unit]
            part = hand._in(unit, lambda: finish(x))
            hand.ends[unit] = hand.whole[unit] - before - hand.held_out[unit]
            hand._over.append(unit)
            return part

        def explored(*given: Any) -> Any:
            began = time.perf_counter()
            found = explore(*given)
            if hand._unit is not None:
                hand.held_out[hand._unit] += time.perf_counter() - began
            return found

        def advanced(x: Any) -> Any:
            key, before, ran = (x.unit.unit.unit, x.name), dict(x.spent), len(x.ran)
            evaluated, inner, began = x.evaluated, hand._inner, time.perf_counter()
            again = x.over
            tables = advance(x)
            if again:
                return tables
            spent = time.perf_counter() - began - (hand._inner - inner)
            learning, evaluation = (x.spent[k] - before[k] for k in ("learning", "evaluation"))
            steps = hand.steps.setdefault(key, [])
            steps.append([len(x.ran) - ran, x.evaluated - evaluated,
                          int(bool(steps) and tables is not None)])
            if tables is not None:
                hand.wants.setdefault(key, []).append(REFERENCE if x.name == "T" else x.wants[:16])
            row = hand.seconds.setdefault(key, [0.0, 0.0, 0.0])
            for i, more in enumerate((learning, evaluation, spent - learning - evaluation)):
                row[i] += more
            return tables
        R.Working.__init__ = opened_                      # type: ignore[assignment,method-assign]
        R.Working.finish = finished                       # type: ignore[assignment,method-assign]
        R.Member.advance = advanced                       # type: ignore[assignment,method-assign]
        D.explore = explored                              # type: ignore[assignment]
        for name in ("advance", "give"):
            around(name)

    def _tell(self, unit: int) -> None:
        arms = [a for u, a in self.steps if u == unit]
        _append(self._place / "units.jsonl", {
            "writes": {kind: int(row[0]) for (of, kind), row in self._writes.found.items() if of == unit},
            "content": Content(unit, tuple(Work(
                a, tuple(Step(*s) for s in self.steps[unit, a]), tuple(self.wants.get((unit, a), ())))
                for a in arms), int(self.held_out[unit] > 0), 0 if self._live else len(arms)).to_json(),
            "seconds": {"arms": {a: self.seconds[unit, a] for a in arms}, "whole": self.whole[unit],
                        "held_out": self.held_out[unit], "ends": self.ends[unit]}})

    def over(self) -> None:
        _append(self._place / "workers.jsonl", {
            "pid": os.getpid(), "working": self.working, "waiting": self.waiting, "waits": self.waits_,
            "processor": time.process_time(), "limit": self.limit, "largest team": max([0, *self.teams]),
            "phases": self.phases, "writes": self._writes.to_json()})


def _serve(pipe: Any, running: Any, job: R.Job) -> None:
    """In the place of the function of a worker: that function, seen from outside."""
    place = job.work.parent.parent
    plan = _read(place / "plan.json")
    writes = Writes(place, plan["kill"])
    os.fsync = writes                                     # type: ignore[assignment]
    if plan["faults"]:
        L.run_episode = _faulty_episode
    hand = Hand(place, writes, plan["live"])
    try:
        REAL_SERVE(cast(Any, _Pipe(pipe, hand)), running, job)
    finally:
        hand.over()


class _Main:
    """The main process of a run seen from outside: the seconds of the pieces of a replay and of every
    policy that is stored, and its writes."""

    def __init__(self, place: Path, plan: Json) -> None:
        self.seconds: Dict[str, float] = {}
        self.stored: List[Tuple[float, float]] = []
        self.writes = Writes(place, plan["kill"])
        os.fsync = self.writes                            # type: ignore[assignment]
        R._serve = _serve
        for name in ("run", "run_open_loop", "assemble"):
            self._around(R.Run, name)
        store = DP.PolicyCache.store

        def stored(*given: Any) -> Any:
            at, began = time.time(), time.perf_counter()
            try:
                return store(*given)
            finally:
                self.stored.append((at, time.perf_counter() - began))
        DP.PolicyCache.store = stored                     # type: ignore[assignment,method-assign]

    def _around(self, owner: Any, name: str) -> None:
        real = getattr(owner, name)

        def call(*given: Any, **named: Any) -> Any:
            began = time.perf_counter()
            try:
                return real(*given, **named)
            finally:
                self.seconds[name] = time.perf_counter() - began
        setattr(owner, name, call)


def first_models(run: R.Run) -> Set[str]:
    """The models of the first deployments, without which a run does not begin."""
    return {DP.sha256(DP.solver_input(DP.deployment_tables(document, DP.prior_values(document))))
            for document in run.job.starts.values()}


def hard(digest: str) -> bool:
    """The models that the solver of the short runs has no policy for, by their digest."""
    return int(digest[:8], 16) % 12 == 0


def _solver(place: Path, plan: Json) -> R.Solver:
    """The solver of a run, in a wrapper: in the short runs it ends a batch at a hard model, it can be
    where the main process is killed, and in the live pass it keeps the models."""
    real = R.julia() if plan["solver"] == "julia" else R.qmdp()

    def batch(tables: Sequence[bytes], settings: bytes) -> Sequence[Optional[bytes]]:
        digests, first = [DP.sha256(t) for t in tables], set(plan["first"])
        if plan["keep the models"]:
            for digest, data in zip(digests, tables):
                R.write_durably(place / "models" / digest, data)
        if plan["kill"] == KILLS[0] and not set(digests) <= first:
            if plan["solver"] == "julia":                 # a process of it needs more than a second
                threading.Timer(1.0, die, (place, KILLS[0])).start()
            else:
                die(place, KILLS[0])
        end = next((i for i, d in enumerate(digests) if plan["hard models"] and d not in first and hard(d)),
                   None)
        if end is None:
            return real.batch(tables, settings)
        made = list(real.batch(tables[:end], settings)) if end else []
        return [*made, *[None] * (len(tables) - end)]
    return replace(real, batch=batch)


def work(place: Path) -> None:
    """One run or one live pass in this process, by the plan in its folder. What it was cut by is not
    written here; a limit that it passed is."""
    plan, given = _read(place / "plan.json"), _read(place / "protocol.json")
    seen, solver = _Main(place, plan), _solver(place, plan)
    watch = L.Watchdog(looking_at(place), log=place / "machine.jsonl")
    run = R.Run(place / "run", given, solver, live=plan["live"])
    how = {"workers": plan["how"]["workers"], "team": plan["how"]["team"], "watch": watch.check}
    began, ended, said = time.perf_counter(), None, None
    try:
        with watch.looking():
            if plan["live"]:
                clock = Clock()

                def interrupt(unit: int) -> None:
                    if plan["interrupt"] == unit and not _lines(place / "kills.jsonl"):
                        die(place, f"with an open request of unit {unit}")
                from tests import t15_diagnostics
                diary = t15_diagnostics.Diary(run.folder / DIARY, R.CYCLE)
                with t15_diagnostics.Observed(StandIn(
                        place / "asked.jsonl", silent(run.units), interrupt=interrupt, diary=diary,
                        sleep=time.sleep if plan["solver"] == "julia" else lambda seconds: None),
                        diary) as binding:
                    said = R.collect(run, R.Live(place / "live"), cast(Any, binding), {"stand-in": "1"},
                                     clock=clock, sleep=clock.sleep, **how)
            else:
                R.replay(run, R.Live(Path(plan["answers"])), beside=plan["how"]["beside"], **how)
    except L.OutOfMemoryBudget as error:
        ended = str(error)
    spent = time.perf_counter() - began
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    _write(place / "main.json", {
        "code": run.job.code, "ended": ended, "seconds": spent, "pieces": seen.seconds,
        "stored": seen.stored, "said": said,
        "processor": time.process_time(), "processor of all others": children.ru_utime + children.ru_stime,
        "peaks": watch.peaks(), "writes": seen.writes.to_json(), "waited": run.waited})


# the folder of a run, its process and its record
def planned(place: Path, given: Json, arrangement: int, *, answers: Optional[Path] = None,
            solver: str = "julia", faults: bool = False, models: bool = False,
            interrupt: Optional[int] = None, how: Optional[Arrangement] = None) -> Path:
    """An empty folder with the plan of a run, or of the live pass when no `answers` are given. `faults`:
    with the faults and the hard models of the short runs. `models`: it keeps the models it solves."""
    place.mkdir(parents=True)
    known = {s.id: s.document for s in D.regression()}
    first = {DP.sha256(DP.solver_input(DP.deployment_tables(known[s], DP.prior_values(known[s]))))
             for s in given["starts"]}
    _write(place / "protocol.json", given)
    _write(place / "plan.json", {
        "arrangement": arrangement, "how": dataclasses.asdict(how or ARRANGEMENTS[arrangement]),
        "live": answers is None, "answers": None if answers is None else str(answers), "solver": solver,
        "faults": faults, "hard models": faults, "keep the models": models, "first": sorted(first),
        "interrupt": interrupt, "kill": None, "starts": 0})
    return place


def program(module: str, *words: str) -> List[str]:
    """A command of this repository. It ends with the process that starts it: one that went on without
    it would be measured beside the next run."""
    return [*R.WITH_ITS_RUN, sys.executable, "-B", "-m", module, *words]


def start(place: Path, kill: Optional[str] = None) -> int:
    """The run of a folder in a process of its own, to its end or to the point where it is killed. The
    exit code. Afterwards nothing that it has started is left."""
    plan = _read(place / "plan.json")
    _write(place / "plan.json", {**plan, "kill": kill, "starts": plan["starts"] + 1})
    with open(place / "said.txt", "ab") as said:
        process = subprocess.Popen(
            program("tests.t15_benchmark", "work", "--folder", str(place)),
            cwd=D.ROOT, stdout=said, stderr=said, start_new_session=True)
        try:
            process.wait()
        finally:
            _end_group(process)
    return process.returncode


def _end_group(process: "subprocess.Popen[bytes]") -> None:
    """End what a process has left in its session: a worker sees by itself that its main process is gone,
    and gets the time for it."""
    if process.poll() is None:
        process.kill()
        process.wait()
    deadline = time.monotonic() + 15
    with contextlib.suppress(ProcessLookupError):
        while time.monotonic() < deadline:
            os.killpg(process.pid, 0)                     # raises when nobody is left
            time.sleep(0.1)
        os.killpg(process.pid, signal.SIGKILL)


def whole(place: Path) -> Path:
    """The run of a folder without a cut."""
    code = start(place)
    R.require(code == 0, f"the run in {place.name} ended with the exit code {code}: "
                         f"{(place / 'said.txt').read_text()[-2000:]}")
    return place


def unended(place: Path) -> Path:
    """The same for a run that is not one of the eight: a limit has no place for it in the rule, so the
    benchmark stops with its words."""
    ended = _read(whole(place) / "main.json")["ended"]
    if ended is not None:
        raise Stopped(f"{place.name} has passed a limit: {ended}")
    return place


def killed(place: Path) -> Path:
    """One run that is killed at the five points, one after the other, and started again each time."""
    for point in KILLS:
        code = start(place, point)
        done = [x["point"] for x in _lines(place / "kills.jsonl")]
        R.require(code != 0 and done == list(KILLS[:len(done)]) and done[-1:] == [point],
                  f"{place.name} was not killed at the point {point!r}: exit code {code}, {done}")
    return unended(place)


def _peaks(place: Path) -> Json:
    """The most of everything that the watchdog has seen of a run in all of its starts, and the number
    of workers and of solvers at once."""
    rows = _lines(place / "machine.jsonl")

    def of(x: Json, role: str, which: int = 1) -> List[int]:
        return [int(p[which]) for p in x["processes"].values() if p[0] == role]
    return {
        "looks": len(rows), "resident": max(x["resident"] for x in rows),
        "resident without the solver": max(x["resident"] - sum(of(x, L.SOLVER)) for x in rows),
        "solver resident": max(sum(of(x, L.SOLVER)) for x in rows),
        "solver address space": max(max([0, *of(x, L.SOLVER, 2)]) for x in rows),
        "worker resident": max(max([0, *of(x, L.WORKER)]) for x in rows),
        "worker address space": max(max([0, *of(x, L.WORKER, 2)]) for x in rows),
        "in use in WSL": max(x["in use"] for x in rows), "swap": max(x["swap"] for x in rows),
        "file cache": max(x["cache"] for x in rows), "available": min(x["available"] for x in rows),
        "workers at once": max(len(of(x, L.WORKER)) for x in rows),
        "solvers at once": max(len(of(x, L.SOLVER)) for x in rows)}


def _above(peaks: Json) -> List[str]:
    """The limits of A.19 that the peaks pass."""
    return [what for what, most in MOST if peaks[what] > most] + [
        "available"] * (peaks["available"] < L.LEAST_AVAILABLE)


def _hands(place: Path) -> Json:
    plan, rows = _read(place / "plan.json"), _lines(place / "workers.jsonl")
    given = [u for u in _read(place / "protocol.json")["units"]
             if not plan["live"] or set(u["arms"]) & set(R.LIVE)]
    return {"most at once": _peaks(place)["workers at once"],
            "largest team": max(x["largest team"] for x in rows),
            "share": -(-len(given) // plan["how"]["workers"])}


def solves(place: Path) -> List[Json]:
    """The solver processes of a run, as the costs take them. A process that ended early has tried one
    model more than it has policies."""
    lines = [x for x in _lines(place / "run" / "batches.jsonl") if not _stopped(x)]
    stored, out = _read(place / "main.json")["stored"], []
    for i, x in enumerate(lines):
        until = lines[i + 1]["begin"] if i + 1 < len(lines) else float("inf")
        spent, at = x["end"] - x["begin"], [s for s in x["seconds"] if s is not None]
        out.append({"begin": x["begin"], "models": min(x["models"], x["policies"] + 1), "why": x["why"],
                    "asked": x["models"], "policies": x["policies"], "seconds": spent,
                    "first": at[0] if at else spent, "last": sum(at) if at else spent, "each": at,
                    "stored": sum(s for begun, s in stored if x["end"] <= begun < until),
                    "ended": x["ended"], "peak": x["peak"]})
    return out


def _stopped(line: Json) -> bool:
    """A process that was stopped from outside. It was no attempt."""
    return str(line["ended"]).startswith(R.SolverStopped.__name__)


def outcomes(place: Path) -> Json:
    """What a run has in the end: the sha256 of every raw file but the times, the policies by their
    models, the models without one and those that were tried alone."""
    run, raw = place / "run", {}
    for path in sorted((run / "raw").iterdir()) if (run / "raw").is_dir() else ():
        if path.name != TIMES:
            raw[path.name] = DP.sha256(path.read_bytes())
    cached = [_read(p) for p in sorted((run / "cache").iterdir()) if p.suffix == ".json"]
    return {"raw": raw, "policies": {x["tables_sha256"]: x["policy_sha256"] for x in cached},
            "without": {x["tables"]: x["reason"] for x in _lines(run / "unsolved.jsonl")},
            "alone": sorted({d for x in _lines(run / "batches.jsonl") for d in x["digests"]
                             if x["why"] != R.BATCH and not _stopped(x)})}


def record(place: Path, block: int) -> Json:
    """Everything that is kept of a run of the benchmark, whole or ended by a limit."""
    plan, main = _read(place / "plan.json"), _read(place / "main.json")
    told, parts, stores = {}, {}, {}                      # type: Json, Json, Json
    for path in sorted((place / "run" / "parts").glob("unit_*.json")):
        part = R.read_canonical(path)
        unit = str(part["unit"])
        parts[unit] = DP.sha256(path.read_bytes())
        told[unit] = DP.sha256(DP.canonical([[
            a["arm"], a["row"]["faults"], a["row"]["looks"], a["deployments"]] for a in part["arms"]]))
    workers, kinds = _lines(place / "workers.jsonl"), {}  # type: List[Json], Dict[str, List[float]]
    for row in [x for w in (*workers, main) for x in w["writes"]]:
        total = kinds.setdefault(row["kind"], [0, 0, 0.0])
        for i, k in enumerate(("number", "bytes", "seconds")):
            total[i] += row[k]
    lines = sorted((x for x in _lines(place / "units.jsonl") if str(x["content"]["unit"]) in parts),
                   key=lambda x: int(x["content"]["unit"]))
    ended = main["ended"]
    for row in main["writes"] if not ended else ():       # a limit can have cut the last of them
        if row["unit"] is not None:
            stores.setdefault(str(row["unit"]), {})[row["kind"]] = row["number"]
    return {
        "arrangement": plan["arrangement"], "block": block, "code": main["code"], "ended": ended,
        "seconds": None if ended else main["seconds"],
        "played": None if ended else main["pieces"]["run"],
        "open loop": main["pieces"].get("run_open_loop"), "assembly": main["pieces"].get("assemble"),
        **outcomes(place), "parts": parts, "told": told, "stores": stores,
        "writes": {str(x["content"]["unit"]): x["writes"] for x in lines},
        "content": [x["content"] for x in lines],
        "units": {str(x["content"]["unit"]): x["seconds"] for x in lines},
        "batches": solves(place), "peaks": _peaks(place),
        "limits": {"worker": sorted({w["limit"] for w in workers if w["largest team"]}), "solver": sorted(
            {x["limit"] for x in _lines(place / "solver_limits.jsonl")}, key=str)},
        "workers": [{k: w[k] for k in w if k not in ("writes", "pid", "phases")} for w in workers],
        "writes by kind": kinds, "series": series(place),
        "processor": {"main": main["processor"], "workers": sum(w["processor"] for w in workers),
                      "workers and solver": main["processor of all others"]}}


def limit_of(pid: int) -> Optional[int]:
    """The limit on the address space of a running process, as the system says it. None for none."""
    line = next(x for x in Path(f"/proc/{pid}/limits").read_text().splitlines()
                if x.startswith("Max address space"))
    said = line.split()[3]
    return None if said == "unlimited" else int(said)


def looking_at(place: Path) -> Callable[[], L.Use]:
    """What the watchdog measures, and beside it the limit of every solver process that it sees."""
    seen: Set[int] = set()

    def measure() -> L.Use:
        now = L.memory_use()
        for pid, p in now.processes.items():
            if p.role == L.SOLVER and pid not in seen:
                with contextlib.suppress(OSError, StopIteration):
                    _append(place / "solver_limits.jsonl", {"limit": limit_of(pid)}, durable=False)
                    seen.add(pid)
        return now
    return measure


def series(place: Path) -> Json:
    """What the watchdog saw once a second, as quantiles."""
    rows = _lines(place / "machine.jsonl")

    def of(values: List[int]) -> List[int]:
        values.sort()
        return [values[min(len(values) - 1, int(q * len(values) / 100))] for q in (0, 25, 50, 75, 95, 100)]
    return {"at the percent": [0, 25, 50, 75, 95, 100], "looks": len(rows),
            **{k: of([x[k] for x in rows]) for k in ("resident", "available", "in use", "swap", "cache")}}

# the solver alone, and its limits
SIZES = (1, 8, 16, 32, 40)
#: A limit under which no solve ends.
LOW = 64 * 1024 ** 2


def solver_alone(place: Path) -> None:
    """The pinned solver without anything beside it, in this process: batches of different models, each
    twice; four models under a very low limit, by the rule of the runner; a start from a process whose
    address space has a limit, which comes last because the limit stays."""
    models = [p.read_bytes() for p in sorted(Path(_read(place / "plan.json")["models"]).iterdir())]
    R.require(len(models) >= max(SIZES), f"{len(models)} models are not enough")
    solver, watch, rows = R.julia(), L.Watchdog(log=place / "machine.jsonl"), []
    with watch.looking():
        for size in (*SIZES, *SIZES):
            began = time.perf_counter()
            made = solver.batch(models[:size], solver.settings.dumps())
            assert isinstance(made, R.Made)
            rows.append({"models": size, "seconds": time.perf_counter() - began, "ended": made.how,
                         "peak": made.peak, "each": [at - before for before, at in zip(made.at, made.at[1:])
                                                     if at is not None and before is not None],
                         "policies": DP.sha256(DP.canonical([
                             None if x is None else DP.sha256(x) for x in made]))})
        registered, R.JULIA_MEMORY = R.JULIA_MEMORY, LOW
        try:
            found = R.Policies(solver, place / "low").of({DP.sha256(x): x for x in models[:4]}, True)
        finally:
            R.JULIA_MEMORY = registered
    resource.setrlimit(resource.RLIMIT_AS, (R.WORKER_MEMORY, R.WORKER_MEMORY))
    refused = ""
    try:
        solver.batch(models[:1], solver.settings.dumps())
    except R.Refused as error:
        refused = str(error)
    _write(place / "main.json", {
        "batches": rows, "low limit": {
            "bytes": LOW, "reasons": sorted(x.reason for x in found.values() if x.policy is None),
            "processes": [{k: x[k] for k in ("models", "why", "policies", "ended", "peak")}
                          for x in _lines(place / "low" / "batches.jsonl")]},
        "start under a limit of the address space": refused, "peaks": watch.peaks()})


def solver_said(place: Path) -> Json:
    """What the solver alone has shown."""
    main, peaks = _read(place / "main.json"), _peaks(place)
    rows, low = main["batches"], main["low limit"]
    twice = all(rows[i]["policies"] == rows[i + len(SIZES)]["policies"] for i in range(len(SIZES)))
    return {**main, "peaks": peaks, "the same policies twice": twice,
            "stopped above the low limit": len(low["reasons"]) == 4 and all(
                str(x["ended"]).startswith("stopped at its limit") for x in low["processes"]),
            "each lost model was tried alone": sum(x["why"] != R.BATCH for x in low["processes"]) == 4,
            "refused under a limit": bool(main["start under a limit of the address space"])}


# the whole benchmark
class Stopped(RuntimeError):
    """The benchmark ends here. What it has made stays."""


class Steps:
    """The steps of the benchmark in a folder. What a step gave is written down when it is over, and it is
    not made again. One that the machine has cut is made again in an empty folder, and that is noted."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        (folder / "steps").mkdir(parents=True, exist_ok=True)

    def get(self, name: str) -> Any:
        path = self.folder / "steps" / f"{name}.json"
        return _read(path)["found"] if path.is_file() else None

    def step(self, name: str, make: Callable[[Path], Any]) -> Any:
        if (found := self.get(name)) is None:
            cut = 0
            while (place := self.folder / "runs" / (name + f"-again-{cut}" * bool(cut))).exists():
                cut += 1
            found = make(place)
            _write(self.folder / "steps" / f"{name}.json", {
                "folder": place.name, "cut before": cut, "ended": time.time(), "found": found})
        return found

    def place(self, name: str) -> Path:
        return self.folder / "runs" / str(_read(self.folder / "steps" / f"{name}.json")["folder"])

    def notes(self) -> Json:
        """The steps with the number of times that the machine had cut each."""
        return {p.stem: _read(p)["cut before"] for p in sorted((self.folder / "steps").iterdir())}


#: The unit at whose first request every whole live pass is killed: in each of them the same request.
INTERRUPTED = FIRST


def live(place: Path, arrangement: int, given: Json, *, others: Sequence[Path] = (), solver: str = "julia",
         how: Optional[Arrangement] = None, interrupted: int = INTERRUPTED) -> Json:
    """The live pass with the workers and the units of an arrangement, in the present order of work,
    killed once with an open request and started again; and what it has shown."""
    there = how or ARRANGEMENTS[arrangement]
    planned(place, given, arrangement, solver=solver, models=True, interrupt=interrupted,
            how=replace(there, beside=False))
    code = start(place)
    R.require(code == -signal.SIGKILL and bool(_lines(place / "kills.jsonl")),
              f"{place.name} was not killed: exit code {code}")
    unended(place)
    said = {**check_live(place, others), "seconds": _read(place / "main.json")["seconds"],
            "said": _read(place / "main.json")["said"], "stood in for": answer_times(place)}
    _write(place / "check.json", said)
    return said


def answer_times(place: Path) -> Json:
    """The requests of a pass and the seconds that they were open."""
    seconds = [x["end"] - x["begin"] for x in _calls(place) if x["end"] is not None]
    lines = _lines(place / "workers.jsonl")
    given = [u for u in _read(place / "protocol.json")["units"]]
    return {"attempts": len(seconds), "seconds": sum(seconds), "unit-arms that can ask": sum(
        a in R.LIVE for u in given for a in u["arms"]), "workers": len(lines)}


def run(steps: Steps, arrangement: int, block: int) -> Json:
    """One run of the benchmark with the stored answers of the first live pass. It uses each of them:
    the runner keeps no unit that did not ask for all that is stored for it."""
    def make(place: Path) -> Json:
        planned(place, protocol(units()), arrangement, answers=steps.place("live") / "live")
        return record(whole(place), block)
    found: Json = steps.step(f"run-{arrangement}-{block}", make)
    return found


def interruptions(steps: Steps, arrangement: int) -> List[Json]:
    """The short runs of an arrangement, whole and killed."""
    def make(kills: bool) -> Callable[[Path], Json]:
        def one(place: Path) -> Json:
            planned(place, short(), arrangement, answers=steps.place("short-live") / "live", faults=True)
            (killed if kills else unended)(place)
            return {"arrangement": arrangement, "killed": [x["point"] for x in _lines(place / "kills.jsonl")],
                    "starts": _read(place / "plan.json")["starts"], **outcomes(place),
                    "seconds of the last start": _read(place / "main.json")["seconds"]}
        return one
    return [steps.step(f"short-{arrangement}-{name}", make(kills))
            for name, kills in (("whole", False), ("killed", True))]


def evaluated(place: Path) -> Json:
    """The evaluator and the verifier on a finished run, by the command of the runner."""
    began = time.perf_counter()
    with open(place / "evaluated.json", "wb") as said, open(place / "evaluated.txt", "wb") as errors:
        process = subprocess.Popen(
            program("tests.t15_runs", "evaluate", "--fixture", "--out", str(place / "run")),
            cwd=D.ROOT, stdout=said, stderr=errors)
        _, status, used = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    R.require(process.returncode == 0, f"the evaluation of {place.name}: "
                                       f"{(place / 'evaluated.txt').read_text()[-2000:]}")
    return {"seconds": time.perf_counter() - began, "resident": 1024 * used.ru_maxrss,
            "said": _read(place / "evaluated.json")}


def sequence(folder: Path) -> Json:
    """The whole benchmark, which goes on where it was. It stops at once at a difference (B1, B2, B5),
    and when a second arrangement has passed a limit."""
    steps, given = Steps(folder), protocol(units())
    steps.step("before", lambda place: before())
    first = steps.step("live", lambda place: live(place, 4, given))
    if not first["holds"]:
        raise Stopped(f"the live pass: {[p for p in first['points'] if not p['holds']]}")

    def short_live(place: Path) -> Json:
        unended(planned(place, short(), 4, faults=True, how=replace(ARRANGEMENTS[4], beside=False)))
        return answer_times(place)
    steps.step("short-live", short_live)

    def warm_up(place: Path) -> float:
        unended(planned(place, short(), 4, answers=steps.place("short-live") / "live", faults=True))
        return float(_read(place / "main.json")["seconds"])
    steps.step("warm-up", warm_up)
    runs: List[Json] = []
    for a, b in ORDER:
        if a not in {r["arrangement"] for r in runs if r["ended"] is not None}:
            runs.append(run(steps, a, b))
            same(runs)
        ended = {r["arrangement"] for r in runs if r["ended"] is not None}
        if len(ended) == 2:
            raise Stopped(f"the arrangements {sorted(ended)} have passed a limit")

    def alone(place: Path) -> Json:
        place.mkdir(parents=True)
        _write(place / "plan.json", {"models": str(steps.place("live") / "models"), "starts": 0})
        whole_solver(place)
        return solver_said(place)
    steps.step("solver", alone)
    recovery: List[Json] = []
    for a in ARRANGEMENTS:
        if all(r["ended"] is None for r in runs if r["arrangement"] == a):
            recovery += interruptions(steps, a)
            recovered(recovery)
    correct(runs, recovery)
    found = choose(times_of(runs), engineering(runs))
    chosen = found.arrangement
    if chosen is not None and chosen != 4:
        steps.step("live-chosen", lambda place: live(place, chosen, given, others=[steps.place("live")]))

        def replayed(place: Path) -> Json:
            planned(place, given, chosen, answers=steps.place("live-chosen") / "live")
            return outcomes(unended(place))
        again = steps.step("replay-chosen", replayed)
        due = next(r for r in runs if r["ended"] is None)["raw"]
        _need(again["raw"] == due, "B1",
              "the replay of the live pass of the chosen arrangement has other raw files")
    last = next(r for r in reversed(runs) if r["ended"] is None)
    steps.step("evaluation", lambda place: evaluated(
        steps.place(f"run-{last['arrangement']}-{last['block']}")))
    return {"choice": found._asdict(), "steps": steps.notes()}


def whole_solver(place: Path) -> None:
    """`solver_alone` in a process of its own."""
    with open(place / "said.txt", "ab") as said:
        done = subprocess.run(program("tests.t15_benchmark", "solver", "--folder", str(place)),
                              cwd=D.ROOT, stdout=said, stderr=said)
    R.require(done.returncode == 0, f"the solver alone: {(place / 'said.txt').read_text()[-2000:]}")


def times_of(runs: Sequence[Json]) -> Dict[int, List[Optional[float]]]:
    """The seconds of the runs by arrangement and block."""
    out: Dict[int, List[Optional[float]]] = {a: [None, None] for a in ARRANGEMENTS}
    for r in runs:
        out[r["arrangement"]][r["block"] - 1] = r["seconds"]
    return out


# ── 4. the decision ─────────────────────────────────────────────────────────────────────────
#: The raw files that B1 names. `times_raw.json` is the one file of `raw/` that is not compared.
RAW = ("texts", "records", "unit_arms", "requests", "held_out", "open_loop", "deployments", "policies",
       "protocol")
TIMES = "times_raw.json"
#: Where a run of B5 is killed, one point after the other in one run.
KILLS = ("while the solver works", "between the policy file and its entry",
         "between the entry and the answer to the worker", "in a worker", "in the main process")
OWNER = "the project owner decides"


class Incorrect(AssertionError):
    """A criterion of correctness is missed, or was not examined. The acceptance stops: no arrangement
    is set aside for it and none is chosen."""


def _need(ok: bool, criterion: str, message: str) -> None:
    if not ok:
        raise Incorrect(f"{criterion}: {message}")


class _Same:
    """What has to be the same wherever it occurs."""

    def __init__(self) -> None:
        self._known: Dict[Tuple[str, str], Tuple[str, Any]] = {}
        self.compared = 0

    def take(self, criterion: str, what: str, name: str, found: Mapping[str, Any]) -> None:
        for key, value in found.items():
            before = self._known.setdefault((what, key), (name, value))
            self.compared += before[0] != name
            _need(before[1] == value, criterion,
                  f"{what} {key} is another one in {name} than in {before[0]}")


def _named(run: Json) -> str:
    return f"arrangement {run['arrangement']}, block {run['block']}"


def same(runs: Sequence[Json]) -> Json:
    """B1 and B2 on the runs that there are. Of a run that a limit ended the finished units are compared."""
    x, whole = _Same(), [r for r in runs if r["ended"] is None]
    _need(len({(r["arrangement"], r["block"]) for r in runs}) == len(runs) > 0, "B1",
          "a run is there twice, or none is there")
    for run in runs:
        name = _named(run)
        x.take("B1", "the finished unit", name, run["parts"])
        x.take("B2", "the faults and the deployments of unit", name, run["told"])
        x.take("B2", "the synchronised writes of unit", name, run["writes"])
        x.take("B2", "the synchronised writes of the main process for unit", name, run["stores"])
        x.take("B2", "the work of unit", name, {str(u["unit"]): u for u in run["content"]})
        _outcomes(x, "B2", name, run)
    for run in whole:
        _complete("B1", _named(run), run)
        for what in ("raw", "parts", "policies", "without", "told", "writes", "stores"):
            _need(set(run[what]) == set(whole[0][what]), "B1" if what in ("raw", "parts") else "B2",
                  f"{_named(run)} has other {what} than {_named(whole[0])}")
        x.take("B1", "the raw file", _named(run), run["raw"])
    return {"runs": len(runs), "ended by a limit": len(runs) - len(whole), "equal": x.compared}


def recovered(recovery: Sequence[Json]) -> Json:
    """B5: of every arrangement that is there a short run without a cut and one that was killed at the
    five points. All of them have the same bytes in the end."""
    x, there = _Same(), sorted({r["arrangement"] for r in recovery})
    for a in there:
        mine = [r for r in recovery if r["arrangement"] == a]
        _need([tuple(r["killed"]) for r in mine] == [(), KILLS], "B5",
              f"arrangement {a} needs one short run without a cut and one that is killed at the five points")
    for run in recovery:
        name = f"the {'killed' if run['killed'] else 'whole'} short run of arrangement {run['arrangement']}"
        _complete("B5", name, run)
        for what in ("raw", "policies", "without"):
            _need(set(run[what]) == set(recovery[0][what]), "B5", f"{name} has other {what}")
        x.take("B5", "the raw file", name, run["raw"])
        _outcomes(x, "B5", name, run)
    return {"arrangements": there, "equal": x.compared}


def correct(runs: Sequence[Json], recovery: Sequence[Json]) -> Json:
    """B1, B2 and B5. Any difference raises `Incorrect`, whichever arrangement it is in. Every arrangement
    needs its short runs, but one that a limit ended, which is not run again."""
    ended = {r["arrangement"] for r in runs if r["ended"] is not None}
    out = {"B1 and B2": same(runs), "B5": recovered(recovery)}
    absent = set(ARRANGEMENTS) - ended - set(out["B5"]["arrangements"])
    _need(not absent, "B5", f"no short runs of the arrangements {sorted(absent)}")
    return out


def _outcomes(x: _Same, criterion: str, name: str, run: Json) -> None:
    x.take(criterion, "the policy of the model", name, {
        **run["policies"], **{model: None for model in run["without"]}})
    _need(not set(run["policies"]) & set(run["without"]), criterion, f"in {name} a model has a policy and none")
    _need(set(run["without"]) <= set(run["alone"]), criterion,
          f"in {name} a model has no policy without a failed attempt alone")


def _complete(criterion: str, name: str, run: Json) -> None:
    there = {n.split(".")[0] for n in run["raw"]}
    _need(set(RAW) <= there and TIMES not in run["raw"], criterion,
          f"{name}: the raw files are not all there")


#: The limits of A.19 as (what was measured, the largest value, its unit), and those of B4.
MOST: Tuple[Tuple[str, int], ...] = (
    ("resident", L.MOST_RESIDENT), ("solver resident", 4 * GIB),
    ("worker address space", 4_000_000 * 1024), ("in use in WSL", 9 * GIB), ("swap", GIB // 4),
    ("workers at once", 3), ("solvers at once", 1))
#: What the system said of the running processes: the one limit of a worker, and none of the solver.
LIMITS: Json = {"worker": [4_000_000 * 1024], "solver": [None]}
ROOM: Tuple[Tuple[str, int], ...] = (
    ("resident without the solver", 7 * GIB // 2), ("in use in WSL", 17 * GIB // 2))


def engineering(runs: Sequence[Json]) -> Dict[int, List[str]]:
    """B3 and B4: for every arrangement what it misses. One without an entry can be chosen."""
    out: Dict[int, List[str]] = {}
    for a in ARRANGEMENTS:
        mine, missed = {r["block"]: r for r in runs if r["arrangement"] == a}, []
        for b in BLOCKS:
            if b not in mine:
                missed.append(f"B3: block {b} has no run")
                continue
            run, peaks = mine[b], mine[b]["peaks"]
            if run["ended"] is not None:
                missed.append(f"B3: block {b} was ended: {run['ended']}")
            missed += [f"B3: block {b}: {what} {peaks[what]}, at most {most}"
                       for what, most in MOST if peaks[what] > most]
            if peaks["available"] < L.LEAST_AVAILABLE:
                missed.append(f"B3: block {b}: available {peaks['available']}, at least "
                              f"{L.LEAST_AVAILABLE}")
            if run["limits"] != LIMITS:
                missed.append(f"B3: block {b}: the limits of the address space are {run['limits']}")
            missed += [f"B4: block {b}: {what} {peaks[what]}, at most {most}"
                       for what, most in ROOM if peaks[what] > most]
        out[a] = missed
    return out


class Choice(NamedTuple):
    """The arrangement, or None when nothing is chosen and the project owner decides."""
    arrangement: Optional[int]
    why: str


def choose(times: Mapping[int, Sequence[Optional[float]]], missed: Mapping[int, Sequence[str]]
           ) -> Choice:
    """The rule of A.19. `times`: the seconds of the run of every arrangement in block 1 and in block 2,
    None for one that is missing. `missed`: of `engineering`. Less time means in both blocks. The
    numbers are compared as they are, as exact fractions."""
    held = {a: tuple(None if t is None else Fraction(t) for t in times.get(a, (None, None)))
            for a in ARRANGEMENTS}
    may = [a for a in ARRANGEMENTS if not missed[a]]
    if not may:
        return Choice(None, f"no arrangement meets the engineering criteria: {OWNER}")
    for a, (first, second) in held.items():
        if first is not None and second is not None and (
                max(first, second) > Fraction(11, 10) * min(first, second)):
            return Choice(None, f"the two runs of arrangement {a} differ by more than 10 percent: {OWNER}")

    def less(a: int, b: int, part: Fraction = Fraction(1)) -> Optional[bool]:
        """Whether a has less time than b in both blocks; with a `part` at most this part of it. None
        when a time that the answer depends on is missing."""
        found = [None if x is None or y is None else (x < y if part == 1 else x <= part * y)
                 for x, y in zip(held[a], held[b])]
        return False if False in found else None if None in found else True

    def every(*said: Optional[bool]) -> Optional[bool]:
        return False if False in said else None if None in said else True
    tenth = Fraction(9, 10)
    missing = Choice(None, f"a time that the rule needs is missing: {OWNER}")
    if 4 in may:
        best = every(less(4, 3, tenth), less(4, 1, tenth), less(4, 2))
        if best is None:
            return missing
        if best:
            return Choice(4, "rule 1: at least 10 percent less time than 3 and than 1, and less than 2")
    fast = {a: less(a, 1, tenth) for a in (2, 3) if a in may}
    if None in fast.values():
        return missing
    left = [a for a, yes in fast.items() if yes]
    if len(left) == 2:
        two = less(2, 3)
        if two is None:
            return missing
        return Choice(2 if two else 3, "rule 2: at least 10 percent less time than 1; 2 and 3 both, and "
                      + ("2 has less time in both blocks" if two else
                         "3 has less time in both blocks, or the blocks disagree"))
    if left:
        return Choice(left[0], "rule 2: at least 10 percent less time than 1")
    if 1 in may:
        return Choice(1, "rule 3: no other arrangement is enough faster")
    return Choice(None, f"rule 3 gives arrangement 1, which misses an engineering criterion: {OWNER}")


# ── 5. the forecast (B6) ────────────────────────────────────────────────────────────────────
#: The policy that the arm T deploys. It is registered and no run solves it.
REFERENCE = "the reference policy"


class Step(NamedTuple):
    """What a unit-arm does before it waits for a policy, or before its end."""
    learned: int                                          # learning episodes
    evaluated: int                                        # evaluation episodes that are run
    looks: int                                            # 0 or 1


class Work(NamedTuple):
    """A unit-arm: its steps, and the policy it waits for after each but the last. The first step comes
    before the first policy and has nothing to count."""
    arm: str
    steps: Tuple[Step, ...]
    wants: Tuple[str, ...]


class Content(NamedTuple):
    """The work of a unit, without a clock. `ends`: the unit-arms whose rows are made when it is over;
    `held_out`: the held-out sets it has. A live pass has neither."""
    unit: int
    arms: Tuple[Work, ...]
    held_out: int
    ends: int

    def to_json(self) -> Json:
        return {"unit": self.unit, "held_out": self.held_out, "ends": self.ends,
                "arms": [[x.arm, [list(s) for s in x.steps], list(x.wants)] for x in self.arms]}

    @staticmethod
    def of(data: Json) -> "Content":
        return Content(data["unit"], tuple(
            Work(arm, tuple(Step(*s) for s in steps), tuple(wants))
            for arm, steps, wants in data["arms"]), data["held_out"], data["ends"])


class Costs(NamedTuple):
    """Seconds: of a learning episode, of an evaluation episode, of a look of each arm, of a held-out
    set, of the end of a unit for each of its arms; the whole working time of a worker over all this
    timed work; seconds of a solver process and of each model in it."""
    learning: float
    evaluation: float
    look: Mapping[str, float]
    held_out: float
    end: float
    factor: float
    start: float
    model: float


def _seconds(x: Content, step: int, last: int, costs: Costs) -> float:
    """What a worker does for a unit in a step, at these costs."""
    out: float = 0
    for work in x.arms:
        if step < len(work.steps):
            s = work.steps[step]
            out += s.learned * costs.learning + s.evaluated * costs.evaluation
            if s.looks:
                out += s.looks * costs.look[work.arm]
    if step == last:
        out += x.held_out * costs.held_out + x.ends * costs.end
    return out * costs.factor


#: A unit with its prices: for every step the seconds, and the policies that it waits for after it.
Line = List[Tuple[float, Set[str]]]


def _line(x: Content, costs: Costs) -> Line:
    count = max(len(work.steps) for work in x.arms)
    return [(_seconds(x, i, count - 1, costs),
             {work.wants[i] for work in x.arms if i < len(work.wants)}) for i in range(count)]


class Played(NamedTuple):
    """What came out of an order of work: the seconds from the first solver process to the last unit;
    the seconds that all workers work and that solvers run; the solver processes and their models."""
    seconds: float
    working: float
    solving: float
    batches: int
    models: int


class _Play:
    """The order of work of the runner, played with prices in the place of the work. A team is a list
    of units that one worker has; it goes on when all its policies are there. Whatever ends at the same
    moment is taken in first, workers by their number, before a solver starts.

    Left out: a solver that is held back because the workers have more than 4 GiB resident. An
    arrangement that can be chosen has never so much (B4). A model without a policy is not played either:
    the solver gives one for every model."""

    def __init__(self, units: Sequence[Content], workers: int, team: int, costs: Costs,
                 own: Mapping[int, Costs]) -> None:
        lines = [_line(x, own.get(x.unit, costs)) for x in units]
        size = max(1, min(team, -(-len(units) // workers)))        # as in `Run._run`
        self._todo: Deque[List[Line]] = collections.deque(
            lines[i:i + size] for i in range(0, len(lines), size))
        self._costs = costs
        self._teams: List[Optional[List[Line]]] = [None] * workers
        self._step = [0] * workers
        self.now: float = 0
        self.working: float = 0
        self.solving: float = 0
        self.batches = self.models = 0
        self._known = {REFERENCE}
        first = {d for x in units for work in x.arms for d in work.wants[:1]} - self._known
        if first:                                                  # `Run.preflight`
            self.now += self._solve(first)
            self._known |= first

    def _solve(self, missing: Set[str]) -> float:
        seconds = self._costs.start + self._costs.model * len(missing)
        self.solving, self.batches = self.solving + seconds, self.batches + 1
        self.models += len(missing)
        return seconds

    def _go(self, hand: int) -> Optional[Tuple[float, Set[str]]]:
        """The next step of a hand, which takes a new team when it has none: its seconds and what it
        waits for after it. None when nothing is left for it."""
        if self._teams[hand] is None:
            if not self._todo:
                return None
            self._teams[hand], self._step[hand] = self._todo.popleft(), 0
        team, i = self._teams[hand], self._step[hand]
        assert team is not None
        seconds: float = sum(line[i][0] for line in team if i < len(line))
        wants = set().union(*(line[i][1] for line in team if i < len(line)))
        self._step[hand] = i + 1
        self.working += seconds
        if not wants:
            self._teams[hand] = None
        return seconds, wants

    def present(self) -> None:
        """All workers go on until they wait; then every missing policy is solved in one process."""
        while told := [x for x in map(self._go, range(len(self._teams))) if x is not None]:
            self.now += max(seconds for seconds, _ in told)
            missing = set().union(*(wants for _, wants in told)) - self._known
            if missing:
                self.now += self._solve(missing)
                self._known |= missing

    def beside(self) -> None:
        """A worker goes on when its own policies are there; one solver at a time works beside them, on
        all that is missing when it starts."""
        busy: Dict[int, Tuple[float, Set[str]]] = {}               # when a hand is done, and its wants
        waiting: Dict[int, Set[str]] = {}
        solver: Optional[Tuple[float, Set[str]]] = None

        def go(hand: int) -> None:
            found = self._go(hand)
            if found is not None:
                busy[hand] = (self.now + found[0], found[1])
        for hand in range(len(self._teams)):
            go(hand)
        while busy or solver is not None:
            self.now = min([end for end, _ in busy.values()] + ([] if solver is None else [solver[0]]))
            if solver is not None and solver[0] == self.now:
                self._known |= solver[1]
                solver = None
            for hand in [h for h in sorted(busy) if busy[h][0] == self.now]:
                wants = busy.pop(hand)[1]
                if wants:
                    waiting[hand] = wants
                else:
                    go(hand)
            for hand in [h for h in sorted(waiting) if waiting[h] <= self._known]:
                del waiting[hand]
                go(hand)
            if solver is None and waiting and all(end > self.now for end, _ in busy.values()):
                missing = set().union(*waiting.values()) - self._known
                solver = self.now + self._solve(missing), missing


def play(units: Sequence[Content], workers: int, team: int, beside: bool, costs: Costs,
         own: Optional[Mapping[int, Costs]] = None) -> Played:
    """`own`: for some units, by their number, the costs of the workers' part in the place of `costs`."""
    x = _Play(units, workers, team, costs, own or {})
    (x.beside if beside else x.present)()
    return Played(x.now, x.working, x.solving, x.batches, x.models)


def elapsed(units: Sequence[Content], workers: int, team: int, beside: bool, costs: Costs,
            own: Optional[Mapping[int, Costs]] = None) -> float:
    """The hours of the clock."""
    return play(units, workers, team, beside, costs, own).seconds / HOUR


# the costs
def content_of(run: Json) -> List[Content]:
    return [Content.of(x) for x in run["content"]]


def _ratio(seconds: float, count: float, what: str) -> float:
    R.require(count > 0, f"no {what} was measured")
    return seconds / count


def costs(runs: Sequence[Json], units: Iterable[int]) -> Costs:
    """The costs that these runs give on these units, each as a sum of seconds over a sum of counts;
    those of the solver from all of its processes in these runs. The seconds of another unit are not
    read. A process counts from its start until its policies are stored; `first` and `last` are the
    moments of its first and its last policy, so what lies between them is the cost of the models."""
    seconds: Dict[str, float] = collections.defaultdict(float)
    count: Dict[str, int] = collections.defaultdict(int)
    looks: Dict[str, float] = collections.defaultdict(float)
    taken: Dict[str, int] = collections.defaultdict(int)
    chosen = set(units)
    for run in runs:
        for x in content_of(run):
            if x.unit not in chosen:
                continue
            spent = run["units"][str(x.unit)]
            for work in x.arms:
                learning, evaluation, look = spent["arms"][work.arm]
                seconds["learning"] += learning
                seconds["evaluation"] += evaluation
                count["learning"] += sum(s.learned for s in work.steps)
                count["evaluation"] += sum(s.evaluated for s in work.steps)
                if number := sum(s.looks for s in work.steps):
                    looks[work.arm] += look
                    taken[work.arm] += number
            for what, number in (("held_out", x.held_out), ("ends", x.ends)):
                seconds[what] += spent[what]
                count[what] += number
            seconds["whole"] += spent["whole"]
    solves = [s for run in runs for s in run["batches"]]
    models = sum(s["models"] for s in solves)
    model = _ratio(sum(s["last"] - s["first"] for s in solves), models - len(solves),
                   "process with two models") + _ratio(sum(s["stored"] for s in solves), models, "model")
    timed = sum(seconds[k] for k in ("learning", "evaluation", "held_out", "ends")) + sum(looks.values())
    return Costs(
        _ratio(seconds["learning"], count["learning"], "learning episode"),
        _ratio(seconds["evaluation"], count["evaluation"], "evaluation episode"),
        {arm: looks[arm] / taken[arm] for arm in sorted(taken)},
        _ratio(seconds["held_out"], count["held_out"], "held-out set"),
        _ratio(seconds["ends"], count["ends"], "end of a unit"),
        _ratio(seconds["whole"], timed, "timed work"),
        (sum(s["seconds"] + s["stored"] for s in solves) - model * models) / len(solves), model)


def mean(both: Sequence[Costs]) -> Costs:
    def of(name: str) -> float:
        return sum(getattr(c, name) for c in both) / len(both)
    return Costs(of("learning"), of("evaluation"), {
        arm: sum(c.look[arm] for c in both) / len(both) for arm in both[0].look},
        of("held_out"), of("end"), of("factor"), of("start"), of("model"))


# the check of the calculation
def halves(units: Sequence[Content]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Of the units with the same number of arms every other one, in the order of the run."""
    seen: Dict[int, int] = collections.defaultdict(int)
    out: Tuple[List[int], List[int]] = ([], [])
    for x in units:
        out[seen[len(x.arms)] % 2].append(x.unit)
        seen[len(x.arms)] += 1
    return tuple(out[0]), tuple(out[1])


def predicted(run: Json, other: Json) -> float:
    """The seconds of a run from its content and the costs of the other block of its arrangement. Every
    half of the units has the costs that were measured on the other half. No time of the run is read, and
    for no unit a time that was measured on it."""
    units, how = content_of(run), ARRANGEMENTS[run["arrangement"]]
    both = halves(units)
    of = [costs([other], half) for half in both]
    own = {unit: of[1 - i] for i, half in enumerate(both) for unit in half}
    return play(units, how.workers, how.team, how.beside, of[0], own).seconds


def check(runs: Sequence[Json]) -> List[Json]:
    """For every whole run whose partner in the other block is whole: the predicted and the measured
    seconds, the signed error, which is above 0 when the run took longer than predicted, and its size."""
    whole, out = {(r["arrangement"], r["block"]): r for r in runs if r["ended"] is None}, []
    for (a, b), run in sorted(whole.items()):
        other = whole.get((a, sum(BLOCKS) - b))
        if other is not None:
            out.append(_error(a, b, predicted(run, other), run["played"]))
    return out


def _error(arrangement: int, block: int, due: float, found: float) -> Json:
    error = (found - due) / due
    return {"arrangement": arrangement, "block": block, "predicted": due, "measured": found,
            "error": error, "size of the error": abs(error)}


# the content of the validation run, and with it that of the final run
#: Whose content an arm takes that the validation does not have.
LIKE = {"L": "S0", "H0": "S0", "H1": "S1", "S1-nx": "S1", "P-nx": "P"}
#: The arms that do not learn: one deployment, evaluated at every look.
STILL = ("START", "T")
#: The committed files that the content is read from.
SOURCES = ("protocol.json", "deployments.jsonl.gz", "unit_arms.jsonl.gz")
#: start -> for every stream arm -> the ends of its looks; for every scheduled look the number of the
#: deployment that was evaluated; the number of the policy it waited for, first and after every look.
#: The numbers are those of the unit, and 0 is the first deployment of the start.
Table = Dict[str, List[Dict[str, List[List[int]]]]]


@functools.lru_cache(maxsize=None)
def _validation() -> Table:
    folder = D.VALIDATION_RUN
    listed = json.loads((folder / "protocol.json").read_bytes())["units"]
    deployed: Dict[Tuple[int, str, int], Tuple[str, str]] = {}
    with gzip.open(folder / "deployments.jsonl.gz") as lines:
        for line in lines:
            x = json.loads(line)
            deployed[x["unit"], x["arm"], x["receipt"]["sequence"]] = (
                x["receipt"]["deployment"], x["record"]["tables_sha256"])
    rows: Dict[Tuple[int, str], Json] = {}
    with gzip.open(folder / "unit_arms.jsonl.gz") as lines:
        for line in lines:
            x = json.loads(line)
            rows[x["unit"], x["arm"]] = {
                "looks": [(k["end"], None if k["failed"] else k["sequence"]) for k in x["looks"]],
                "evaluations": [(e["end"], e["sequence"]) for e in x["evaluations"]]}
    out: Table = {}
    for u in listed:
        unit, of = u["unit"], {}                          # type: int, Dict[str, List[List[int]]]
        seen: Dict[str, int] = {}
        asked: Dict[str, int] = {}
        for arm in u["arms"]:
            looks, evaluations = rows[unit, arm]["looks"], rows[unit, arm]["evaluations"]
            first = deployed[unit, arm, 1]
            seen.setdefault(first[0], 0)
            asked.setdefault(first[1], 0)
            R.require(seen[first[0]] == asked[first[1]] == 0 and [e for e, _ in evaluations] == [
                e for e, _ in looks if e in D.EVALUATED], f"unit {unit}, {arm}: another first deployment "
                f"or other looks than those that are evaluated")
            # a look whose solve failed waited for a policy that no deployment names
            waited = [f"failed at {end}" if k is None else deployed[unit, arm, k][1] for end, k in looks]
            of[arm] = [[end for end, _ in looks],
                       [seen.setdefault(deployed[unit, arm, k][0], len(seen)) for _, k in evaluations],
                       [0] + [asked.setdefault(d, len(asked)) for d in waited]]
        out.setdefault(u["start"], []).append(of)
    return out


def table() -> Table:
    """The content of the committed validation run."""
    return _validation()


def content(unit: D.Unit, given: Table, live: bool = False) -> Content:
    """The work of a unit, taken from the unit of the validation with its start and its stream, the
    streams from 5 on from the first ones in turn. No model but the first one of a start is one of another
    unit, and an arm that the validation does not have shares none with the others. An evaluation that
    two arms have in common is run by the one that comes to it first. `live`: in the live pass."""
    streams = given[unit.start]
    source, held = streams[unit.stream % len(streams)], []
    for place, arm in enumerate(a for a in unit.arms if not live or a in R.LIVE):
        if arm in STILL:
            shown: List[List[int]] = [[], [0] * len(D.EVALUATED), [0]]
        else:
            shown = source[LIKE.get(arm, arm)]
        held.append((place, arm, shown, f"{arm} " if arm in LIKE else ""))
    ends = sorted(D.EVALUATED)
    todo: List[Tuple[int, int, str, int]] = []            # step, place, what is evaluated, episodes
    for place, arm, (looks, evaluated, _), own in held if not live else ():
        for end, k in zip(ends, evaluated):
            step = 1 if arm in STILL else looks.index(end) + 2
            name = f"{'T' if arm == 'T' else own if k else ''}{k} at {end}"
            todo.append((step, place, name, len(D.EVALUATED[end])))
    runs: Dict[Tuple[int, int], int] = collections.defaultdict(int)
    seen: Set[str] = set()
    for step, place, name, episodes in sorted(todo):
        if name not in seen:
            seen.add(name)
            runs[place, step] += episodes
    works = []
    for place, arm, (looks, _, wants), own in held:
        steps = [Step(0, runs[place, 0], 0)]
        steps += [Step(end - before, runs[place, i], 1)
                  for i, (before, end) in enumerate(zip([0, *looks], looks), start=1)]
        steps.append(Step(0, runs[place, len(looks) + 1], 0))
        works.append(Work(arm, tuple(steps), (REFERENCE,) if arm == "T" else tuple(
            f"{unit.unit} {own}{d}" if d else f"{unit.start}, the first" for d in wants)))
    return Content(unit.unit, tuple(works), 0 if live else 1, 0 if live else len(works))


def relevant() -> List[str]:
    """The planning-relevant starts, as the committed input of the study has them."""
    data = json.loads((D.DESIGN / "study_input.json").read_bytes())
    return [x["start"] for x in data["starts"]]


def registered(starts: Sequence[str]) -> Tuple[D.Unit, ...]:
    """The 1,103 units of the final run with their arms."""
    return D.with_added(D.final_units(starts, 30))


# the forecast
class Extras(NamedTuple):
    """What a pass has beside its units, in seconds: a unit of the open loop under the arm of the final
    run; the assembly, and the evaluation with the verifier, both at full size. The evaluation is
    given without the open loop, which it makes a second time."""
    open_loop: float
    assembly: float
    evaluation: float

    def seconds(self) -> float:
        of = D.GENERATED[D.FINAL]
        return 2 * len(of.models) * of.streams * self.open_loop + self.assembly + self.evaluation


#: The hours that H + 3 P may have, and the further percent that are reported with P.
MOST_HOURS, FURTHER = 138, (5, 10, 20)


def corrected(plain: float, errors: Iterable[float]) -> float:
    """P = P0 (1 + max(0, the largest signed error))."""
    return plain * (1 + max([0, *errors]))


def of_blocks(chosen: int, runs: Sequence[Json]) -> Costs:
    """The mean of the costs of the two blocks of an arrangement."""
    mine = sorted((r for r in runs if r["arrangement"] == chosen and r["ended"] is None),
                  key=lambda r: int(r["block"]))
    R.require([r["block"] for r in mine] == list(BLOCKS), f"arrangement {chosen} has not two whole runs")
    return mean([costs([r], [x.unit for x in content_of(r)]) for r in mine])


def forecast(chosen: int, runs: Sequence[Json], extras: Extras,
             units: Sequence[Content]) -> Json:
    """The hours of one complete pass over `units`: P0 with the mean of the measured costs, and P with
    the correction by the largest signed error of all runs."""
    how, rows = ARRANGEMENTS[chosen], check(runs)
    played = play(units, how.workers, how.team, how.beside, of_blocks(chosen, runs))
    plain = (played.seconds + extras.seconds()) / HOUR
    hours = corrected(plain, [r["error"] for r in rows])
    return {"arrangement": chosen, "units": len(units), "unit-arms": sum(len(x.arms) for x in units),
            "check": rows, "runs without a check": len(ORDER) - len(rows),
            "hours of the units": played.seconds / HOUR,
            "worker-hours": played.working / HOUR, "solver hours": played.solving / HOUR,
            "solver processes": played.batches, "solved models": played.models,
            "hours beside the units": extras.seconds() / HOUR,
            "P0": plain, "largest signed error": max(r["error"] for r in rows), "P": hours,
            "P with further percent": {str(k): hours * (100 + k) / 100 for k in FURTHER}}


def live_pass(chosen: int, runs: Sequence[Json], units: Sequence[Content], requests: int,
              seconds: float) -> Json:
    """The hours of the live pass of an arrangement, which is made once and is in H: the units under the
    arms that ask, in the present order of work, and then the answers as if nothing went on beside
    them. `seconds`: of an answer."""
    how, given = ARRANGEMENTS[chosen], of_blocks(chosen, runs)
    work = elapsed(units, how.workers, how.team, False, given)
    return {"hours without the answers": work, "requests": requests,
            "hours of the answers": requests * seconds / HOUR,
            "hours": work + requests * seconds / HOUR}


def calendar(spent: float, hours: float) -> Json:
    """The rule of the calendar. `spent`: H, the hours since the authorization and all that is left
    beside the three passes. `hours`: P."""
    return {"H": spent, "P": hours, "H + 3 P": spent + 3 * hours, "at most": MOST_HOURS,
            "both regenerations go ahead": spent + 3 * hours <= MOST_HOURS,
            "largest P for this H": (MOST_HOURS - spent) / 3}


# the second check, without a measurement of the benchmark
#: Fitted before the benchmark on the rounds of the validation run, whose files name the moment of
#: every policy: the seconds of a solver process and of a model in it, the whole working time of a
#: worker over the timed one, and the seconds of the end of a unit-arm. The last one was fitted beside
#: the factor and not under it.
FITTED = {"start": 4.9, "model": 0.68, "factor": 1.13, "end": 0.4}


def validation_costs() -> Costs:
    """The costs of the committed validation run alone. An arm that it does not have takes the looks of
    the one whose content it takes, and a held-out episode costs what an evaluation episode does."""
    seconds: Dict[str, float] = collections.defaultdict(float)
    count: Dict[str, int] = collections.defaultdict(int)
    for held in json.loads((D.VALIDATION_RUN / TIMES).read_bytes())["units"].values():
        for arm, x in held.items():
            for what, spent, number in (
                    ("learning", x["seconds"]["learning"], x["episodes"]),
                    ("evaluation", x["seconds"]["evaluation"], x["evaluation episodes"]),
                    (arm, x["seconds"]["looks"], x["looks"] + x["failed looks"])):
                seconds[what] += spent
                count[what] += number
    each = {k: seconds[k] / count[k] for k in seconds}
    look = {arm: each[LIKE.get(arm, arm)] for arm in ALL if arm not in STILL}
    return Costs(each["learning"], each["evaluation"], look, len(D.HELD_OUT) * each["evaluation"],
                 FITTED["end"] / FITTED["factor"], FITTED["factor"], FITTED["start"], FITTED["model"])


def before() -> List[Json]:
    """The seconds of the eight runs as the validation run alone gives them: its content by start, and
    its costs. It is committed before the benchmark, is compared with it later, and has no part in P."""
    given, price = [content(u, table()) for u in units()], validation_costs()
    return [{"arrangement": a, "block": b, "predicted": play(
        given, ARRANGEMENTS[a].workers, ARRANGEMENTS[a].team, ARRANGEMENTS[a].beside, price).seconds}
        for a, b in sorted(ORDER)]


# ── 6. the file that is committed, and what follows from it ─────────────────────────────────
FORMAT = "maaos-t15-schedule-benchmark/1"
EVIDENCE = D.PROTOCOL.parent / "development" / "schedule_benchmark.json"
#: The parts of a record that are large and the same in every run. They are kept once, by their sha256.
SHARED = ("raw", "policies", "without", "alone", "parts", "told", "writes", "stores", "content")
MOST_BYTES = 1_100_000


def packed(record_: Json, shared: Json) -> Json:
    out = dict(record_)
    for name in SHARED:
        if name in out:
            digest = DP.sha256(DP.canonical(out[name]))
            shared[digest] = out[name]
            out[name] = digest
    return out


def unpacked(record_: Json, shared: Json) -> Json:
    for name in SHARED:
        if name in record_:
            R.require(DP.sha256(DP.canonical(shared[record_[name]])) == record_[name],
                      f"the shared {name} is another one than its sha256 says")
    return {k: shared[v] if k in SHARED else v for k, v in record_.items()}


def decided(data: Json) -> Json:
    """The decision and the forecast from what the file has of the measurements, and from nothing else."""
    runs = [unpacked(x, data["shared"]) for x in data["runs"]]
    recovery = [unpacked(x, data["shared"]) for x in data["short runs"]]
    given: Json = data["inputs"]
    held, missed = correct(runs, recovery), engineering(runs)
    choice = choose(times_of(runs), missed)
    out: Json = {"correctness": held, "engineering": {str(a): x for a, x in missed.items()},
                 "seconds": {str(a): x for a, x in times_of(runs).items()},
                 "choice": choice._asdict(), "check": check(runs), "check before": [
                     {**_error(x["arrangement"], x["block"], x["predicted"], r["played"])}
                     for x in data["before"] for r in runs if r["ended"] is None
                     and (r["arrangement"], r["block"]) == (x["arrangement"], x["block"])],
                 "forecast": None, "live pass": None, "calendar": None}
    if choice.arrangement is not None:
        final = registered(given["planning-relevant starts"])
        extras = Extras(given["seconds of an open-loop unit"], given["seconds of the assembly"],
                        given["seconds of the evaluation"])
        out["forecast"] = forecast(choice.arrangement, runs, extras,
                                   [content(u, given["validation"]) for u in final])
        asks = [content(u, given["validation"], live=True) for u in final if set(u.arms) & set(R.LIVE)]
        out["live pass"] = {name: live_pass(choice.arrangement, runs, asks, number, given[
            "seconds of an answer"]) for name, number in (
                ("at the rate of the benchmark", given["requests of the final run"]),
                ("at the ceiling", R.MOST_REQUESTS))}
        out["calendar"] = calendar(given["H"], out["forecast"]["P"])
    return out


def evidence(folder: Path, spent: float, assembly: float, evaluation: float) -> Json:
    """Everything of the benchmark that is committed. `spent`: H; `assembly`, `evaluation`: seconds at
    full size, of the made-up set, the evaluation without the open loop that is made again."""
    steps, shared = Steps(folder), {}                     # type: Steps, Json
    runs = [x for a, b in ORDER if (x := steps.get(f"run-{a}-{b}")) is not None]
    short_runs = [x for a in ARRANGEMENTS for kind in ("whole", "killed")
                  if (x := steps.get(f"short-{a}-{kind}")) is not None]
    passes = [x for name in ("live", "live-chosen") if (x := steps.get(name)) is not None]
    R.require({x["code"] for x in runs} == {R.running_code()}, "the runs are of other code than this one")
    rate = sum(x["said"]["logical requests"] for x in passes) / sum(
        x["stood in for"]["unit-arms that can ask"] for x in passes)
    final = registered(relevant())
    loops = [r["open loop"] / protocol(units())["open_loop"] for r in runs if r["open loop"] is not None]
    spaces = [x["peaks"]["solver address space"] for x in [*runs, steps.get("solver")]]
    data: Json = {
        "format": FORMAT,
        "what": "ADR T15, A.19: four orders of the work on development data with invented answers. It "
                "measures speed, memory and limits and says nothing about the method",
        "code": {"commit": R.git("rev-parse", "HEAD").decode().strip(), "sha256": R.running_code()},
        "design": {
            "arrangements": {str(a): dataclasses.asdict(x) for a, x in ARRANGEMENTS.items()},
            "order": [list(x) for x in ORDER], "units": [u.to_json() for u in units()],
            "short units": [u.to_json() for u in short_units()],
            "protocols": {name: DP.sha256(DP.canonical(p)) for name, p in (
                ("runs", protocol(units())), ("short runs", short()))},
            "kinds of answers in 100": dict(PARTS), "killed": list(KILLS),
            "limits": dict(MOST), "available at least": L.LEAST_AVAILABLE, "room": dict(ROOM)},
        "steps that the machine had cut": {k: n for k, n in steps.notes().items() if n},
        "before": steps.get("before"), "runs": [packed(x, shared) for x in runs],
        "short runs": [packed(x, shared) for x in short_runs], "shared": shared, "live passes": passes,
        "replay of the second pass": None if (again := steps.get("replay-chosen")) is None else packed(
            again, shared),
        "solver alone": steps.get("solver"), "evaluation": steps.get("evaluation"),
        "a solve above 4,000,000 KiB of address space": {
            "largest": max(spaces), "shown": max(spaces) > R.WORKER_MEMORY},
        "inputs": {
            "H": spent, "seconds of the assembly": assembly, "seconds of the evaluation": evaluation,
            "seconds of an open-loop unit": sum(loops) / len(loops),
            "seconds of an answer": sum(x.seconds for x in _stored()) / len(_stored()),
            "requests of the final run": -int(-rate * sum(a in R.LIVE for u in final for a in u.arms) // 1),
            "planning-relevant starts": relevant(), "validation": table(),
            "files of the validation": {name: DP.sha256((D.VALIDATION_RUN / name).read_bytes())
                                        for name in (*SOURCES, TIMES)}}}
    return {**data, "decided": decided(data)}


def publishable(data: bytes, folder: Path) -> None:
    """The file is small enough, and no folder of this machine is in it."""
    R.require(len(data) <= MOST_BYTES, f"the file has {len(data)} bytes")
    for place in (folder.resolve(), D.ROOT, Path.home()):
        R.require(str(place).encode() not in data, "a path of this machine is in the file")


def numbers(path: Path) -> Json:
    """The decision and P again from the file alone, and whether they are what it says."""
    data = R.read_line(path)
    R.require(data["format"] == FORMAT, f"{path.name} has another format")
    found = json.loads(DP.canonical(decided(data)))
    return {"as the file says": found == data["decided"], **found}


#: What K3 compares with the commit before A.19, beside the frozen paths.
UNTOUCHED = ("tests/t15_stats.py", "pomdp", "julia", "shared", "runtime", "app", "kit", "maaos", "domains")
RESULTS = "docs/thesis/results"


def frozen() -> List[str]:
    lines = (D.ROOT / ".claude" / "hooks" / "frozen_paths.txt").read_text().splitlines()
    return [x.strip().rstrip("/") for x in lines if x.strip() and x.strip()[0] not in "#["]


def unchanged(against: str, root: Path = D.ROOT, paths: Sequence[str] = ()) -> Json:
    """K3: the differences of the commit that is checked out with an earlier one. Under the results there
    is one new file, that of this benchmark, and nothing else; the learning core, the shared and the
    frozen code have none. A file that is not committed as it is counts as a difference."""
    def said(*words: str) -> List[str]:
        done = subprocess.run(["git", "-C", str(root), *words], capture_output=True, check=True)
        return [x for x in done.stdout.decode().split("\0") if x]
    mine = EVIDENCE.relative_to(D.ROOT).as_posix()
    watched = sorted({RESULTS, *(paths or (*UNTOUCHED, *frozen()))})
    changed = said("diff", "--no-renames", "--name-status", "-z", against, "HEAD", "--", *watched)
    differences = sorted(zip(changed[1::2], changed[::2]))
    loose = said("status", "--porcelain", "-z", "--untracked-files=all", "--", *watched)
    return {"against": against, "commit": said("rev-parse", "HEAD")[0].strip(), "paths": watched,
            "differences": [list(x) for x in differences], "not committed": loose,
            "holds": differences == [(mine, "A")] and not loose}


# ── 7. the commands ─────────────────────────────────────────────────────────────────────────
def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t15_benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("before", "the eight runs predicted from the validation run alone"),
                       ("sequence", "the whole benchmark; it goes on where it was"),
                       ("evidence", "the file that is committed, from a finished benchmark"),
                       ("numbers", "the decision and the forecast again from that file alone"),
                       ("evidence-unchanged", "K3 on the commit that is checked out"),
                       ("work", "one run, by the plan in its folder"),
                       ("solver", "the solver alone, by the plan in its folder")):
        p = commands.add_parser(name, help=text)
        if name in ("sequence", "evidence", "work", "solver"):
            p.add_argument("--folder", type=Path, required=True, metavar="DIR")
        if name == "evidence":
            p.add_argument("--out", type=Path, default=EVIDENCE, metavar="FILE")
            p.add_argument("--spent", type=float, required=True, metavar="H",
                           help="hours since the authorization and all that is left beside three passes")
            p.add_argument("--assembly", type=float, required=True, metavar="SECONDS")
            p.add_argument("--evaluation", type=float, required=True, metavar="SECONDS")
        if name == "numbers":
            p.add_argument("file", type=Path)
        if name == "evidence-unchanged":
            p.add_argument("--against", required=True, metavar="COMMIT")
    given = parser.parse_args(argv)
    if given.command == "work":
        work(given.folder)
        return
    if given.command == "solver":
        solver_alone(given.folder)
        return
    said: Any
    if given.command == "before":
        said = before()
    elif given.command == "sequence":
        with R.alone(given.folder):
            said = sequence(given.folder.resolve())
    elif given.command == "evidence":
        data = DP.canonical(evidence(given.folder.resolve(), given.spent, given.assembly,
                                     given.evaluation)) + b"\n"
        publishable(data, given.folder)
        D.write_once(given.out, data)
        said = {"file": given.out.name, "bytes": len(data), "sha256": DP.sha256(data)}
    elif given.command == "numbers":
        said = numbers(given.file)
        R.require(said["as the file says"], "the file says other numbers than its measurements give")
    else:
        said = unchanged(given.against)
        R.require(said["holds"], f"K3 does not hold: {json.dumps(said, indent=1)}")
    print(json.dumps(said, indent=1))


if __name__ == "__main__":
    from tests import t15_benchmark                       # one copy of the classes, as in a worker
    t15_benchmark.main()
