"""The three stores of a unit (thesis phase T15; ADR
`docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 9.2, with decision 4).

    ObservationView      what every learner may read: the public history of the unit
    PrivilegedEpisode    the full states of an episode, which the learner of T15 names as its
                         privileged input
    ReplayRecord         seeds, identifiers, free text, returns, times, censored records: for the
                         harness, the verifier and the evaluator; no learner and not the session
    separate             one episode as the harness recorded it -> the three
    EvidenceStore        the first two on disk, episode by episode, with a digest at each look
    ReplayStore          the third, a store of its own that nothing above names
    learning_episodes    the first two -> the evidence of T15's learner

What the view holds is fixed here and not left to the caller: every string in it is an
identifier, a call of the form `Name(arg,...)` or one of the enumerated codes, and the observation
is stored as the literals and symbols its canonical name is made of. The class of a failure and
the backend's own label are not in it: both are read from the full state.

Each store is a file of canonical JSON lines that is only appended to. A last line without its end
is a write that was interrupted; it is not a record. Standard library, `shared` and `pomdp` only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from shared.discrepancy import DiscrepancyKind
from shared.execution import ExecutionOutcome
from shared.faults import FaultKind

from pomdp.compile import observation_text
from pomdp.fit import Episode, Transition
from pomdp.generation import canonical_key
from pomdp.ground import GroundLiteral, State

EXPLORATION, GREEDY = "exploration", "greedy"
KINDS = (EXPLORATION, GREEDY)
#: How an episode ended: the values of the loop's `EpisodeOutcome`, which `pomdp` cannot import.
FAULTED = "faulted"
ENDS = ("goal_reached", "halted_no_plan", "halted_repeated_failure", FAULTED, "budget_exhausted")
STATUSES = tuple(str(x.value) for x in ExecutionOutcome)
DISCREPANCIES = tuple(str(x.value) for x in DiscrepancyKind)
FAULTS = tuple(str(x.value) for x in FaultKind)

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_CALL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\([A-Za-z0-9_,]*\)\Z")


class StoreError(ValueError):
    """Content a store does not take, or a store whose files do not agree."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise StoreError(message)


def _keys(data: Any, expected: Sequence[str], what: str) -> None:
    _require(isinstance(data, Mapping) and set(data) == set(expected),
             f"{what}: expected the entries {sorted(expected)}, got "
             f"{sorted(data) if isinstance(data, Mapping) else type(data).__name__}")


def _count(value: Any, what: str) -> None:
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
             f"{what} is not a count: {value!r}")


def _literals(state: FrozenSet[GroundLiteral]) -> List[List[Any]]:
    return [[name, list(args)] for name, args in sorted(state)]


def _read_literals(data: Sequence[Sequence[Any]]) -> FrozenSet[GroundLiteral]:
    out = frozenset((str(name), tuple(str(a) for a in args)) for name, args in data)
    _require(len(out) == len(data) and _literals(out) == [[n, list(a)] for n, a in data],
             "the literals are not in canonical order")
    return out


# ── 1. what is public ───────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ObservedStep:
    """One executed call: the calls that were offered, the call, the visible ground literals and
    the symbol of each channel in the order of the model, the outcome and the discrepancies."""
    offered: Tuple[str, ...]
    call: str
    visible: Tuple[GroundLiteral, ...]
    symbols: Tuple[Tuple[str, str], ...]
    status: str
    discrepancies: Tuple[str, ...]

    def __post_init__(self) -> None:
        for call in (*self.offered, self.call):
            _require(bool(_CALL.match(call)), f"not a call: {call!r}")
        _require(self.call in self.offered, f"{self.call} was not offered")
        _require(len(set(self.offered)) == len(self.offered), "a call is offered twice")
        _require(self.visible == tuple(sorted(set(self.visible))), "the literals are not sorted")
        for word in [w for name, args in self.visible for w in (name, *args)] + [
                w for pair in self.symbols for w in pair]:
            _require(bool(_IDENTIFIER.match(word)), f"not an identifier: {word!r}")
        _require(len({c for c, _ in self.symbols}) == len(self.symbols), "a channel is given twice")
        _require(self.status in STATUSES, f"not an execution status: {self.status!r}")
        for code in self.discrepancies:
            _require(code in DISCREPANCIES, f"not a discrepancy code: {code!r}")

    @property
    def observation(self) -> str:
        """The canonical name of the observation, as `pomdp.binding` builds it."""
        return observation_text(frozenset(self.visible), [s for _, s in self.symbols],
                                [c for c, _ in self.symbols])

    def to_json(self) -> Dict[str, Any]:
        return {"offered": list(self.offered), "call": self.call,
                "visible": _literals(frozenset(self.visible)),
                "symbols": [list(p) for p in self.symbols], "status": self.status,
                "discrepancies": list(self.discrepancies)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "ObservedStep":
        _keys(data, ("offered", "call", "visible", "symbols", "status", "discrepancies"), "a step")
        return cls(tuple(data["offered"]), data["call"],
                   tuple(sorted(_read_literals(data["visible"]))),
                   tuple((c, s) for c, s in data["symbols"]), data["status"],
                   tuple(data["discrepancies"]))


@dataclass(frozen=True)
class ObservedEpisode:
    """The public history of an episode: its position in the unit, its kind, the ordinal of the
    model version in force, its complete steps and how it ended."""
    position: int
    kind: str
    model: int
    steps: Tuple[ObservedStep, ...]
    end: str

    def __post_init__(self) -> None:
        _count(self.position, "the position")
        _count(self.model, "the ordinal of the model")
        _require(self.kind in KINDS, f"not a kind of episode: {self.kind!r}")
        _require(self.end in ENDS, f"not an end of an episode: {self.end!r}")

    def to_json(self) -> Dict[str, Any]:
        return {"position": self.position, "kind": self.kind, "model": self.model,
                "steps": [s.to_json() for s in self.steps], "end": self.end}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "ObservedEpisode":
        _keys(data, ("position", "kind", "model", "steps", "end"), "an episode of the view")
        return cls(data["position"], data["kind"], data["model"],
                   tuple(ObservedStep.from_json(s) for s in data["steps"]), data["end"])


@dataclass(frozen=True)
class ObservationView:
    """The public history of a unit, as a value: it names no file and no store. It is the only
    input of a learner that learns from observations."""
    episodes: Tuple[ObservedEpisode, ...]

    def dumps(self) -> bytes:
        return "".join(canonical_key(e.to_json()) + "\n" for e in self.episodes).encode("utf-8")


# ── 2. what the learner of T15 reads besides ────────────────────────────────────────────────
@dataclass(frozen=True)
class PrivilegedStep:
    """One attempt with the full state before and after it. `complete` is the trustworthy and
    complete flag of decision 4; an attempt that is not has no post-state here."""
    call: str
    pre: State
    post: Optional[State]
    complete: bool

    def __post_init__(self) -> None:
        _require(bool(_CALL.match(self.call)), f"not a call: {self.call!r}")
        _require((self.post is not None) == self.complete,
                 "a complete step has its post-state, and an incomplete one has none")

    def to_json(self) -> Dict[str, Any]:
        return {"call": self.call, "pre": _literals(self.pre),
                "post": None if self.post is None else _literals(self.post),
                "complete": self.complete}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "PrivilegedStep":
        _keys(data, ("call", "pre", "post", "complete"), "a privileged step")
        post = data["post"]
        return cls(data["call"], _read_literals(data["pre"]),
                   None if post is None else _read_literals(post), data["complete"])


@dataclass(frozen=True)
class PrivilegedEpisode:
    """The states of an episode. `initial` is None when the reset could not be read; the episode
    is then no evidence. Every state follows from the one recorded before it, and only the last
    attempt can be incomplete: the episode ended there."""
    position: int
    initial: Optional[State]
    steps: Tuple[PrivilegedStep, ...]

    def __post_init__(self) -> None:
        _count(self.position, "the position")
        _require(self.initial is not None or not self.steps, "steps without a recorded reset")
        _require(all(s.complete for s in self.steps[:-1]), "a step after an incomplete one")
        state = self.initial
        for i, s in enumerate(self.steps):
            _require(s.pre == state, f"step {i} does not start from the state recorded before it")
            state = s.post

    @property
    def complete(self) -> Tuple[PrivilegedStep, ...]:
        return tuple(s for s in self.steps if s.complete)

    def to_json(self) -> Dict[str, Any]:
        return {"position": self.position,
                "initial": None if self.initial is None else _literals(self.initial),
                "steps": [s.to_json() for s in self.steps]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "PrivilegedEpisode":
        _keys(data, ("position", "initial", "steps"), "a privileged episode")
        initial = data["initial"]
        return cls(data["position"], None if initial is None else _read_literals(initial),
                   tuple(PrivilegedStep.from_json(s) for s in data["steps"]))


# ── 3. what neither reads ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Censored:
    """An attempt whose outcome may be hidden, with what could be read of it and the fault.
    `refused`: whether the backend refused it before any transition; None when no result came."""
    call: str
    pre: State
    post: Optional[State]
    fault: str
    stage: str
    message: str
    refused: Optional[bool] = None

    def __post_init__(self) -> None:
        _require(self.fault in FAULTS, f"not a fault: {self.fault!r}")

    def to_json(self) -> Dict[str, Any]:
        return {"call": self.call, "pre": _literals(self.pre),
                "post": None if self.post is None else _literals(self.post),
                "fault": self.fault, "stage": self.stage, "message": self.message,
                "refused": self.refused}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Censored":
        _keys(data, ("call", "pre", "post", "fault", "stage", "message", "refused"),
              "a censored record")
        post = data["post"]
        return cls(data["call"], _read_literals(data["pre"]),
                   None if post is None else _read_literals(post), data["fault"], data["stage"],
                   data["message"], data["refused"])


@dataclass(frozen=True)
class ReplayRecord:
    """What regenerates and scores an episode. `failures` holds the class of the failure of each
    complete step, None for a success; `messages` every free text of the run."""
    position: int
    unit: str
    stream: int
    start: str
    backend_seed: int
    exploration_seed: Optional[int]
    deployment: Optional[str]
    path: str
    reason: str
    messages: Tuple[str, ...]
    failures: Tuple[Optional[str], ...]
    returned: Optional[Fraction]
    seconds: float
    censored: Tuple[Censored, ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {"position": self.position, "unit": self.unit, "stream": self.stream,
                "start": self.start, "backend_seed": self.backend_seed,
                "exploration_seed": self.exploration_seed, "deployment": self.deployment,
                "path": self.path, "reason": self.reason, "messages": list(self.messages),
                "failures": list(self.failures),
                "returned": None if self.returned is None else str(self.returned),
                "seconds": self.seconds, "censored": [c.to_json() for c in self.censored]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "ReplayRecord":
        _keys(data, ("position", "unit", "stream", "start", "backend_seed", "exploration_seed",
                     "deployment", "path", "reason", "messages", "failures", "returned",
                     "seconds", "censored"), "a replay record")
        returned = data["returned"]
        return cls(data["position"], data["unit"], data["stream"], data["start"],
                   data["backend_seed"], data["exploration_seed"], data["deployment"],
                   data["path"], data["reason"], tuple(data["messages"]), tuple(data["failures"]),
                   None if returned is None else Fraction(returned), data["seconds"],
                   tuple(Censored.from_json(c) for c in data["censored"]))


# ── 4. one episode, separated ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RecordedStep:
    """A complete step as the harness read it. `failure` and `messages` go to the replay store."""
    offered: Tuple[str, ...]
    call: str
    pre: State
    post: State
    visible: FrozenSet[GroundLiteral]
    symbols: Tuple[Tuple[str, str], ...]
    status: str
    discrepancies: Tuple[str, ...]
    failure: Optional[str] = None
    messages: Tuple[str, ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {"offered": list(self.offered), "call": self.call, "pre": _literals(self.pre),
                "post": _literals(self.post), "visible": _literals(self.visible),
                "symbols": [list(s) for s in self.symbols], "status": self.status,
                "discrepancies": list(self.discrepancies), "failure": self.failure,
                "messages": list(self.messages)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "RecordedStep":
        _keys(data, ("offered", "call", "pre", "post", "visible", "symbols", "status",
                     "discrepancies", "failure", "messages"), "a recorded step")
        return cls(tuple(data["offered"]), data["call"], _read_literals(data["pre"]),
                   _read_literals(data["post"]), _read_literals(data["visible"]),
                   tuple((channel, value) for channel, value in data["symbols"]), data["status"],
                   tuple(data["discrepancies"]), data["failure"], tuple(data["messages"]))


@dataclass(frozen=True)
class RecordedEpisode:
    """An episode as the harness read it, before it is separated. Its JSON holds what each of the
    stores gets, so it is the harness's: a unit that goes on after a cut has it from there."""
    position: int
    kind: str
    model: int
    initial: Optional[State]
    steps: Tuple[RecordedStep, ...]
    end: str
    unit: str
    stream: int
    start: str
    backend_seed: int
    exploration_seed: Optional[int]
    deployment: Optional[str]
    path: str
    reason: str
    returned: Optional[Fraction]
    seconds: float
    censored: Optional[Censored] = None

    def to_json(self) -> Dict[str, Any]:
        return {"position": self.position, "kind": self.kind, "model": self.model,
                "initial": None if self.initial is None else _literals(self.initial),
                "steps": [s.to_json() for s in self.steps], "end": self.end, "unit": self.unit,
                "stream": self.stream, "start": self.start, "backend_seed": self.backend_seed,
                "exploration_seed": self.exploration_seed, "deployment": self.deployment,
                "path": self.path, "reason": self.reason,
                "returned": None if self.returned is None else str(self.returned),
                "seconds": self.seconds,
                "censored": None if self.censored is None else self.censored.to_json()}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "RecordedEpisode":
        _keys(data, ("position", "kind", "model", "initial", "steps", "end", "unit", "stream",
                     "start", "backend_seed", "exploration_seed", "deployment", "path", "reason",
                     "returned", "seconds", "censored"), "a recorded episode")
        initial, returned, censored = data["initial"], data["returned"], data["censored"]
        return cls(data["position"], data["kind"], data["model"],
                   None if initial is None else _read_literals(initial),
                   tuple(RecordedStep.from_json(s) for s in data["steps"]), data["end"],
                   data["unit"], data["stream"], data["start"], data["backend_seed"],
                   data["exploration_seed"], data["deployment"], data["path"], data["reason"],
                   None if returned is None else Fraction(returned), data["seconds"],
                   None if censored is None else Censored.from_json(censored))


def separate(e: RecordedEpisode) -> Tuple[ObservedEpisode, PrivilegedEpisode, ReplayRecord]:
    """The one place where an episode is divided among the stores."""
    view = ObservedEpisode(e.position, e.kind, e.model, tuple(
        ObservedStep(s.offered, s.call, tuple(sorted(s.visible)), s.symbols, s.status,
                     s.discrepancies) for s in e.steps), e.end)
    states = [PrivilegedStep(s.call, s.pre, s.post, True) for s in e.steps]
    if e.censored is not None:
        states.append(PrivilegedStep(e.censored.call, e.censored.pre, None, False))
    return view, PrivilegedEpisode(e.position, e.initial, tuple(states)), ReplayRecord(
        e.position, e.unit, e.stream, e.start, e.backend_seed, e.exploration_seed, e.deployment,
        e.path, e.reason, tuple(m for s in e.steps for m in s.messages),
        tuple(s.failure for s in e.steps), e.returned, e.seconds,
        () if e.censored is None else (e.censored,))


def _agree(view: ObservedEpisode, states: PrivilegedEpisode) -> None:
    _require(view.position == states.position,
             f"episode {view.position} of the view, {states.position} of the states")
    _require([s.call for s in view.steps] == [s.call for s in states.complete],
             f"episode {view.position}: the view and the states name other calls")
    _require(len(states.complete) == len(states.steps) or view.end == FAULTED,
             f"episode {view.position}: an incomplete step in an episode without a fault")


def learning_episodes(view: ObservationView, states: Sequence[PrivilegedEpisode]
                      ) -> Tuple[Episode, ...]:
    """The evidence of T15's learner: the complete records of every episode whose reset was read,
    in order. An episode without a recorded initial state is no evidence and has no place here."""
    _require(len(view.episodes) == len(states), "the view and the states have other lengths")
    out = []
    for e, p in zip(view.episodes, states):
        _agree(e, p)
        if p.initial is not None:
            out.append(Episode(p.initial, tuple(
                Transition(s.pre, s.call, s.post, o.observation)
                for s, o in zip(p.complete, e.steps) if s.post is not None)))
    return tuple(out)


def missing_attempts(states: Sequence[PrivilegedEpisode]) -> Tuple[Tuple[int, State, str], ...]:
    """Every attempt that is not trustworthy and complete: the place of its episode among those
    of `learning_episodes`, its pre-state and its call."""
    read = [p for p in states if p.initial is not None]
    return tuple((i, s.pre, s.call) for i, p in enumerate(read) for s in p.steps if not s.complete)


# ── 5. on disk ──────────────────────────────────────────────────────────────────────────────
class Journal:
    """A file of canonical JSON lines that is only appended to. Every append is on the disk when
    it returns, except one that is not `durable`: that one is with the system, so the loss of the
    process does not take it, and is on the disk with the next durable one or with `settle`. A tail
    without its line end is an interrupted write: reading leaves it out, and the next append takes
    its place."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._end = (0, 0)                       # the whole lines counted so far: bytes, lines

    def _whole(self) -> Tuple[int, int]:
        """How many bytes and lines the file has, its torn tail left out. Counted again only
        when the file is not as this object left it."""
        size = self.path.stat().st_size if self.path.is_file() else 0
        if size != self._end[0]:
            data = self._bytes()
            self._end = len(data), data.count(b"\n")
        return self._end

    def __len__(self) -> int:
        return self._whole()[1]

    def _bytes(self) -> bytes:
        data = self.path.read_bytes() if self.path.is_file() else b""
        return data[:data.rfind(b"\n") + 1]

    def lines(self) -> Tuple[bytes, ...]:
        return tuple(self._bytes().splitlines(keepends=True))

    def read(self) -> Tuple[Any, ...]:
        """The records, each in canonical form."""
        out = []
        for i, line in enumerate(self.lines()):
            data = json.loads(line)
            _require((canonical_key(data) + "\n").encode("utf-8") == line,
                     f"{self.path.name}, line {i}: not in canonical form")
            out.append(data)
        return tuple(out)

    def append(self, record: Any, durable: bool = True) -> None:
        line = (canonical_key(record) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        whole, count = self._whole()
        with open(self.path, "r+b" if self.path.exists() else "wb") as f:
            f.truncate(whole)
            f.seek(whole)
            f.write(line)
            f.flush()
            if durable:
                os.fsync(f.fileno())
        self._end = whole + len(line), count + 1

    def settle(self) -> None:
        """What was appended is on the disk when this returns."""
        if self.path.is_file():
            with open(self.path, "rb") as f:
                os.fsync(f.fileno())

    def digest(self, count: int) -> str:
        """The sha256 of the first `count` lines."""
        lines = self.lines()
        _require(count <= len(lines), f"{self.path.name} has {len(lines)} records, not {count}")
        return hashlib.sha256(b"".join(lines[:count])).hexdigest()


@dataclass(frozen=True)
class Mark:
    """The content of the two stores of the learner at a look."""
    look: int
    episodes: int
    observations: str
    states: str

    def to_json(self) -> Dict[str, Any]:
        return {"look": self.look, "episodes": self.episodes, "observations": self.observations,
                "states": self.states}


class EvidenceStore:
    """The observation view and the privileged records of one unit, under a directory that holds
    nothing else. An episode is in the store when both files have it: the view is written last,
    and what the states have beyond it is an interrupted append that the next one replaces."""

    def __init__(self, root: Path) -> None:
        self._observations = Journal(Path(root) / "observations.jsonl")
        self._states = Journal(Path(root) / "states.jsonl")
        self._marks = Journal(Path(root) / "looks.jsonl")

    def __len__(self) -> int:
        return len(self._observations)

    def append(self, view: ObservedEpisode, states: PrivilegedEpisode) -> None:
        """Add the next episode."""
        _agree(view, states)
        _require(view.position == len(self),
                 f"episode {view.position} after {len(self)} episodes")
        for journal, record in ((self._states, states.to_json()),
                                (self._observations, view.to_json())):
            if len(journal) == len(self):
                journal.append(record)
            else:
                _require(journal.read()[len(self):] == (record,),
                         f"{journal.path.name} holds another episode {view.position}")

    def view(self) -> ObservationView:
        return ObservationView(tuple(ObservedEpisode.from_json(e)
                                     for e in self._observations.read()))

    def states(self) -> Tuple[PrivilegedEpisode, ...]:
        return tuple(PrivilegedEpisode.from_json(e) for e in self._states.read()[:len(self)])

    def marks(self) -> Tuple[Mark, ...]:
        return tuple(Mark(**m) for m in self._marks.read())

    def mark(self, look: int) -> Mark:
        """Write the digests of what a look reads. A look that is decided again after an
        interruption finds its own mark."""
        n = len(self)
        found = Mark(look, n, self._observations.digest(n), self._states.digest(n))
        earlier = [m for m in self.marks() if m.look >= look]
        _require(earlier in ([], [found]), f"look {look} was marked on other evidence")
        if not earlier:
            self._marks.append(found.to_json())
        return found

    def verify(self) -> None:
        """Every mark against the files as they are now: nothing before a look was changed. An
        interrupted append leaves the states one episode ahead of the view, and no more."""
        ahead = len(self._states) - len(self)
        _require(ahead in (0, 1), f"the states are {ahead} episodes ahead of the view")
        for m in self.marks():
            _require((m.observations, m.states) == (self._observations.digest(m.episodes),
                                                    self._states.digest(m.episodes)),
                     f"the evidence of look {m.look} is not the one it read")


class ReplayStore:
    """The replay and evaluation metadata of one unit. The harness makes it, under a directory
    that the learner's store does not name."""

    def __init__(self, root: Path) -> None:
        self._journal = Journal(Path(root) / "replay.jsonl")

    def append(self, record: ReplayRecord) -> None:
        self._journal.append(record.to_json())

    def __len__(self) -> int:
        return len(self._journal)

    def records(self) -> Tuple[ReplayRecord, ...]:
        return tuple(ReplayRecord.from_json(r) for r in self._journal.read())

    def digest(self) -> str:
        return self._journal.digest(len(self._journal))


__all__ = [
    "Censored", "DISCREPANCIES", "ENDS", "EXPLORATION", "EvidenceStore", "FAULTED", "FAULTS",
    "GREEDY", "Journal", "KINDS", "Mark", "ObservationView", "ObservedEpisode", "ObservedStep",
    "PrivilegedEpisode", "PrivilegedStep", "RecordedEpisode", "RecordedStep", "ReplayRecord",
    "ReplayStore", "STATUSES", "StoreError", "learning_episodes", "missing_attempts", "separate",
]
