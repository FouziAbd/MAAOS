"""Phase T15: one episode of the real executive for the session (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 4, 9 and 10, subtask S6.

`run_episode` builds a fresh environment, a fresh twin, track and services and a fresh loop
(`app.assembly.assemble_loop`) for one deployment and one pair of seeds, runs it, and reads the
episode off the trace. Nothing in `runtime/`, `app/`, `shared/` or a domain package is changed:

    services   `pomdp.PomdpServices` over `pomdp.twin.DerivedTwin`, which is derived from the
               deployed document; its planner is the deployed policy (a greedy episode) or
               `tests.t8_data.RandomPlanner` with the exploration seed (an exploration episode)
    track      `pomdp.BeliefTrack` on the deployed tables, with the public observation of each
               attempt kept as it arrived
    policy     `runtime.policies.BeliefAwarePolicy`; no recovery and no comparator is used
    backend    the domain's own, behind `Boundary`

`Boundary` passes every call through. It does one thing: an exception that escapes the domain's
environment at a reset, at a read of the state or at an attempt is not typed by the loop, and
becomes a typed fault here. Any other exception that escapes `run()` is a defect of the code, not
of the world, and is raised.

Faults (decision 4). A fault is of class A when no outcome was drawn at it: a planner failure, a
call that failed the grounding or validation gate, the loop's own guards against cycling, and a
refusal of the backend before an attempt. Every other fault is of class B, the unknown ones
included. `Boundary` counts the attempts where the backend makes them, and no answer takes one
back. An attempt that counts and has no result on the trace is of class B whatever the fault says of
itself.
The attempt at which a class-B fault arose is complete only if its result and its observation had
both been read before it; else it is a censored record. The loop halts on a fault, so no record of
the episode follows it.

The backend ends an episode after `BACKEND_STEPS` primitive steps, which is not the executive's budget
of attempts. Met between two calls, the next call is refused before a draw: class A. Met inside a
call, the attempt has no result: class B. `Ran.stop` is what is reported of an episode that met the
limit or was ended by a fault, whatever collects it (A.8, 3); no learner reads it.

`Ran.witnessed` reads every attempt of the episode a second time: from the typed results of the
trace and the loop's own goal test, and not from the recorded literals. `tests.t15_eval` reads
the record; the harness compares the two (ADR 11).

A collection of episodes, whatever phase it is of, keeps a `Tally` (A.11, 1 and 2). It is counted
here, before anything is pooled or written as a text, so that what is stored beside it can be held
against it: a line for every episode, and the sum of the digests of its records.

Watchdog. `Watchdog` ends a run that takes more than its share of the machine: more than 8 GiB
resident in this process and its children, or less than 4 GiB available; and, since A.19, more than
9 GiB in use on the whole machine or more than 256 MiB of swap. The number of workers is a constant.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    IO,
    Any,
    Callable,
    Collection,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Type,
)

from app.assembly import assemble_loop
from domains.cooperative_grid_wedge_po.types import HALL
from kit.environment import CASE_C_KEY
from kit.protocols import ground_by_identity
from pomdp import BeliefTrack, PomdpServices, TableBinding
from pomdp.compile import Number, observation_text
from pomdp.ground import State
from pomdp.session import (
    CLASS_A,
    CLASS_B,
    GOAL,
    EpisodeReport,
    EpisodeWanted,
    InForce,
    PolicyWanted,
    Session,
)
from pomdp.store import (
    EXPLORATION,
    FAULTED,
    Censored,
    Journal,
    RecordedEpisode,
    RecordedStep,
    ReplayRecord,
    StoreError,
    separate,
)
from pomdp.twin import DerivedTwin, NoRecovery
from runtime.loop import EpisodeOutcome, ExecutiveLoopManager
from runtime.policies import BeliefAwarePolicy
from shared.execution import FailureStateClass
from shared.faults import FaultKind, InfrastructureFault, InfrastructureFaultError
from shared.orchestration_config import OrchestrationConfig
from tests.t8_data import SETUPS, DomainSetup, RandomPlanner

#: Exploration draws use the learning seed plus this (15.5).
EXPLORATION_OFFSET = 100_000_000
#: Kinds of fault at which nothing was drawn when no execution is recorded with them.
BEFORE_A_DRAW = (FaultKind.PLANNER_COMPUTATION_FAILURE, FaultKind.MISSING_GROUNDING,
                 FaultKind.MALFORMED_SKILL_CALL)
#: The backend's own limit on the primitive steps of an episode (`grid_env.py`, `max_steps`).
BACKEND_STEPS = 200
#: The most primitive steps of one attempt: a walk visits no cell twice, and 22 cells of the grid are
#: no wall.
LONGEST_WALK = 21
#: How an episode ends, by the letter of its line. `BeliefAwarePolicy` does not halt after repeated
#: failures, so an episode here never ends that way.
ENDS = {"g": str(EpisodeOutcome.GOAL_REACHED.value), "n": str(EpisodeOutcome.HALTED_NO_PLAN.value),
        "b": str(EpisodeOutcome.BUDGET_EXHAUSTED.value), "f": FAULTED}
LETTERS = {end: letter for letter, end in ENDS.items()}
#: Digests of records are added modulo this.
MODULUS = 1 << 256
#: The steps of the loop that come after the result and the observation were read.
AFTER_THE_RECORD = ("runtime/loop.py::_monitor", "runtime/loop.py::_take_observation")
REFUSED = "refused:"
BOUNDARY = "tests/t15_loop.py::Boundary"


class HarnessError(AssertionError):
    """The trace and what the harness heard do not line up."""


# ── the backend's boundary ──────────────────────────────────────────────────────────────────
def refused_before_a_draw(fault: InfrastructureFault) -> bool:
    """Whether a fault raised by an attempt is the refusal that the contract of a backend puts
    before the attempt (`shared.faults`, case (b); `kit.environment`): its kind, its prefix, and
    no count of primitives, which every fault from inside an attempt carries."""
    return (fault.kind is FaultKind.EXECUTOR_MONITOR_PROTOCOL_FAILURE
            and fault.message.startswith(REFUSED) and CASE_C_KEY not in fault.detail)


class Boundary:
    """The domain's environment, passed through, with its untyped escapes typed as faults (those
    of `observe` the loop types itself). It keeps the state the reset led to, and in `drew` the
    number of attempts at which an outcome may have been drawn. They are counted where the backend
    makes them (`kit.EnvironmentBase._attempt`); in an environment without that method every call
    is one. No answer and no fault takes one back. `primitive` counts the primitive steps of the
    attempts, those of one that raised included."""

    def __init__(self, env: Any) -> None:
        self._env = env
        self.initial: Any = None
        self.drew = self.primitive = 0
        attempt = getattr(env, "_attempt", None)
        self._counts_calls = attempt is None
        if attempt is not None:
            def counted(*given: Any) -> Any:
                self.drew += 1
                try:
                    return attempt(*given)
                finally:
                    self.primitive += getattr(env, "primitive_steps_this_attempt", 0)
            env._attempt = counted

    def _typed(self, what: str, call: Callable[[], Any], detail: str = "") -> Any:
        try:
            return call()
        except InfrastructureFaultError:
            raise
        except Exception as error:
            raise InfrastructureFaultError(InfrastructureFault(
                kind=FaultKind.BACKEND_API_EXCEPTION, source=BOUNDARY, detail=detail,
                message=f"{what} raised {type(error).__name__}: {error}")) from error

    def reset(self, *, seed: Optional[int] = None) -> Any:
        self.initial = None
        return self._typed("reset", lambda: self._env.reset(seed=seed))

    def export_full_state(self) -> Any:
        state = self._typed("export_full_state", self._env.export_full_state)
        if self.initial is None:
            self.initial = state
        return state

    def execute_skill(self, call: Any, /) -> Any:
        self.drew += self._counts_calls
        return self._typed("execute_skill", lambda: self._env.execute_skill(call),
                           f"{CASE_C_KEY}=0")             # the attempt reached the executor

    def observe(self) -> Any:
        return self._env.observe()

    def is_terminal(self) -> bool:
        return bool(self._env.is_terminal())

    def render(self) -> object:
        return self._env.render()


class Offers:
    """The planner, with the calls it was offered last (`PomdpServices.plan` decides them)."""

    def __init__(self, planner: Any) -> None:
        self._planner = planner
        self.last: Tuple[str, ...] = ()

    @property
    def states(self) -> Tuple[str, ...]:
        return tuple(self._planner.states)

    @property
    def actions(self) -> Tuple[str, ...]:
        return tuple(self._planner.actions)

    def best_action(self, belief: Sequence[Number],
                    allowed: Optional[Collection[int]] = None) -> int:
        names = self.actions
        self.last = names if allowed is None else tuple(names[i] for i in sorted(allowed))
        return int(self._planner.best_action(belief, allowed))


class Listening(BeliefTrack):
    """`BeliefTrack`, keeping each public observation before the belief is updated on it."""

    def __init__(self, binding: TableBinding, project: Callable[[Any], Any], offers: Offers
                 ) -> None:
        super().__init__(binding, project)
        self._offers = offers
        self.heard: List[Tuple[Any, Any, Any, Tuple[str, ...]]] = []

    def record_observation(self, call: Any, outcome: Any, observation: Any, /) -> None:
        self.heard.append((call, outcome, observation, self._offers.last))
        super().record_observation(call, outcome, observation)


class NoPolicy:
    """What stands where a deployment has its policy, for explorer episodes outside a unit (A.8, 11):
    they are collected without one. `run_episode` refuses a greedy episode of it."""

    def __init__(self, tables: Any) -> None:
        self.states, self.actions = tuple(tables.states), tuple(tables.actions)

    def best_action(self, belief: Sequence[Number], allowed: Optional[Collection[int]] = None
                    ) -> int:
        raise HarnessError("an explorer has no policy to ask")


# ── one episode ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Ran:
    """An episode that ran: what was recorded, the class of the fault that ended it, the version
    label of every entry of the trace, and the deployment it ran under. `witnessed`: for every
    attempt its skill, whether the backend refused it and whether it reached the goal. `primitive`:
    the primitive steps that the backend made."""
    recorded: RecordedEpisode
    fault: Optional[str]
    versions: Tuple[str, ...]
    tables_sha256: str
    policy_sha256: str
    witnessed: Tuple[Tuple[str, bool, bool], ...] = ()
    primitive: int = 0

    def stop(self) -> Optional[Dict[str, Any]]:
        """What is reported of an episode that met the backend's limit or was ended by a fault. None
        for every other one. An episode that met the limit and ended as others do has no fault.
        `began`: whether its initial state was recorded, so that it is among the evidence."""
        if self.fault is None and self.primitive < BACKEND_STEPS:
            return None
        return {"episode": self.recorded.position, "end": self.recorded.end,
                "reason": self.recorded.reason, "primitive": self.primitive,
                "limit": self.primitive >= BACKEND_STEPS, "hidden": self.fault == CLASS_B,
                "began": self.recorded.initial is not None, "class": self.fault}

    def line(self) -> str:
        """The episode in one word (A.11, 1), `g11.11.9`: how it ended, the attempts of the
        executive, those of them that are complete, and the primitive steps of the backend."""
        if self.recorded.end not in LETTERS:
            raise HarnessError(f"an episode of this composition does not end {self.recorded.end!r}")
        return (f"{LETTERS[self.recorded.end]}{len(self.witnessed)}.{len(self.recorded.steps)}."
                f"{self.primitive}")

    def digest(self) -> int:
        """The sum of the digests of its records (A.11, 2), read off the recorded episode itself."""
        e = self.recorded
        return (sum(record_digest(s.pre, s.call, s.post, tuple(v for _, v in s.symbols))
                    for s in e.steps) + (0 if e.initial is None else record_digest(e.initial))
                ) % MODULUS

    def report(self) -> EpisodeReport:
        """What the session gets: the public and the privileged part, and no seed."""
        view, states, _ = separate(self.recorded)
        return EpisodeReport(view, states, self.versions, self.tables_sha256, self.policy_sha256,
                             self.fault)

    def replay(self) -> ReplayRecord:
        return separate(self.recorded)[2]

    def to_json(self) -> Dict[str, Any]:
        return {"recorded": self.recorded.to_json(), "fault": self.fault,
                "versions": list(self.versions), "tables": self.tables_sha256,
                "policy": self.policy_sha256, "witnessed": [list(w) for w in self.witnessed],
                "primitive": self.primitive}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Ran":
        if set(data) != {"recorded", "fault", "versions", "tables", "policy", "witnessed",
                         "primitive"}:
            raise StoreError(f"an episode that ran, with the entries {sorted(data)}")
        return cls(RecordedEpisode.from_json(data["recorded"]), data["fault"],
                   tuple(data["versions"]), data["tables"], data["policy"], tuple(
                       (skill, refused, arrived) for skill, refused, arrived in data["witnessed"]),
                   data["primitive"])


@functools.lru_cache(maxsize=1 << 16)
def record_digest(first: State, call: str = "", post: State = frozenset(),
                  symbols: Tuple[str, ...] = ()) -> int:
    """The sha256 of a record in the canonical text of the raw files, as a number: of a step, or
    without a call of an initial state."""
    def state(s: State) -> List[Any]:
        return [[name, list(args)] for name, args in sorted(s)]
    record = ["step", state(first), call, state(post), list(symbols)] if call else [
        "initial", state(first)]
    return int.from_bytes(hashlib.sha256(json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).digest(), "big")


@dataclass
class Tally:
    """What is reported of the episodes of one collection, whatever phase it is of: how many, the most
    primitive steps of one, the stops (`Ran.stop`), and a line for every episode (`Ran.line`).
    `digests`: of every episode the sum of the digests of its records."""
    episodes: int = 0
    most: int = 0
    stops: List[Dict[str, Any]] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)
    digests: List[int] = field(default_factory=list)
    first: int = 0

    def add(self, ran: Ran) -> None:
        if not self.episodes:
            self.first = ran.recorded.position
        if ran.recorded.position != self.first + self.episodes:
            raise HarnessError(f"episode {ran.recorded.position} after {self.episodes} from "
                               f"{self.first}")
        self.episodes, self.most = self.episodes + 1, max(self.most, ran.primitive)
        self.lines.append(ran.line())
        self.digests.append(ran.digest())
        found = ran.stop()
        if found is not None:
            self.stops.append(found)

    def total(self, begin: int = 0, end: Optional[int] = None) -> str:
        """The sum of the digests of the records of these episodes, 64 hexadecimal digits."""
        return f"{sum(self.digests[begin:end]) % MODULUS:064x}"

    def to_json(self) -> Dict[str, Any]:
        return {"episodes": self.episodes, "most": self.most, "stops": [dict(s) for s in self.stops],
                "lines": " ".join(self.lines)}


#: What is said of a stop, and the type of each entry.
STOP = {"episode": int, "end": str, "reason": str, "primitive": int, "limit": bool, "hidden": bool,
        "began": bool, "class": (str, type(None))}


class Line(NamedTuple):
    """`Ran.line`, read."""
    end: str
    attempts: int
    complete: int
    primitive: int


@functools.lru_cache(maxsize=None)
def line_of(word: str) -> Optional[Line]:
    """None for a word that no episode has."""
    number = "(0|[1-9][0-9]{0,2})"
    found = re.fullmatch(rf"([{''.join(ENDS)}]){number}\.{number}\.{number}", word, re.ASCII)
    return None if found is None else Line(found[1], *map(int, found.groups()[1:]))


def words_of(said: Mapping[str, Any]) -> List[str]:
    """The line of every episode of a tally."""
    return said["lines"].split(" ") if said["lines"] else []


def line_problem(line: Line, stop: Optional[Mapping[str, Any]], budget: int) -> Optional[str]:
    """What no episode of the executive can be, or None (A.11, 1). One attempt at most is without
    its result or its observation, by the fault of class B that ended the episode. The loop asks for
    the goal first and then for its budget, so an episode that ends without a plan or by a fault of
    class A has attempts left, and one that exhausts the budget has none."""
    end, attempts, complete, primitive = line
    lost, fault = attempts - complete, None if stop is None else stop["class"]
    if not 0 <= lost <= 1 or attempts > budget or lost and fault != CLASS_B:
        return "attempts that no episode has"
    if (stop is not None) != (end == LETTERS[FAULTED] or primitive >= BACKEND_STEPS):
        return "a fault or the limit, and no stop, or the reverse"
    if stop is not None and (ENDS[end], primitive) != (stop["end"], stop["primitive"]):
        return "another end or other primitive steps than its stop"
    if stop is not None and not stop["began"] and attempts:
        return "attempts before its start"
    if primitive > attempts * LONGEST_WALK or ENDS[end] == GOAL and not (complete and primitive):
        return "primitive steps that its attempts cannot make"
    if attempts != budget if end == "b" else attempts == budget and (end == "n" or fault == CLASS_A):
        return "an end that this number of attempts does not have"
    return None


def arrived_before(line: Line, stop: Mapping[str, Any]) -> bool:
    """Whether the complete attempts of a stopped episode can have reached the goal and its line does
    not say so (A.12, 2). A fault of class B came after them. The loop asks for the goal before it
    asks for a call, so that an attempt which is not complete shows that none before it arrived."""
    return bool(stop["class"] == CLASS_B and stop["began"]
                and 0 < line.attempts == line.complete and line.primitive)


def tally_problem(said: Any, episodes: int, budget: int, first: int = 0) -> Optional[str]:
    """What is wrong with a stored tally of so many episodes, numbered from `first`, or None. The
    rules are those that `Ran` keeps: a count of primitive steps up to the backend's limit; every stop
    an episode of the collection, once and in order; a fault of one class and the end `faulted`
    together; `limit` exactly at the limit; an episode without a start only by a fault of class B
    before a step; and for every episode a line that an episode can have, the greatest of whose
    primitive steps is the stated one."""
    if not isinstance(said, dict) or set(said) != {"episodes", "most", "stops", "lines"}:
        return "other fields"
    most, stops = said["most"], said["stops"]
    if type(said["episodes"]) is not int or said["episodes"] != episodes:
        return f"other episodes than the {episodes}"
    if type(most) is not int or not 0 <= most <= BACKEND_STEPS:
        return f"{most!r} primitive steps"
    if not isinstance(stops, list) or not all(isinstance(s, dict) and set(s) == set(STOP) and all(
            isinstance(s[k], t) and (t is not int or type(s[k]) is int) for k, t in STOP.items())
            for s in stops):
        return "a stop that is not in its form"
    at = [s["episode"] - first for s in stops]
    if at != sorted(set(at)) or not all(0 <= e < episodes for e in at):
        return "a stop of no episode of it, or one that is there twice"
    for s in stops:
        faulted, hidden = s["class"] is not None, s["class"] == CLASS_B
        if (s["class"] not in (None, CLASS_A, CLASS_B) or faulted != (s["end"] == FAULTED)
                or s["end"] not in LETTERS
                or s["hidden"] is not hidden or not (faulted or s["limit"])
                or not 0 <= s["primitive"] <= most
                or s["limit"] is not (s["primitive"] == BACKEND_STEPS)
                or not (s["began"] or hidden and s["primitive"] == 0)):
            return f"the stop of episode {s['episode']}"
    if (most == BACKEND_STEPS) and not any(s["limit"] for s in stops):
        return "an episode at the limit that is not named"
    if type(said["lines"]) is not str or None in map(line_of, words_of(said)):
        return "a line that is not in its form"
    words, stopped = words_of(said), dict(zip(at, stops))
    if len(words) != episodes:
        return f"{len(words)} lines for {episodes} episodes"
    calm = {word for i, word in enumerate(words) if i not in stopped}
    for word, stop in [*((w, None) for w in sorted(calm)),
                       *((words[i], s) for i, s in stopped.items())]:
        line = line_of(word)
        assert line is not None
        problem = line_problem(line, stop, budget)
        if problem is not None:
            return f"the line {word}: {problem}"
    if most != max((int(word.rpartition(".")[2]) for word in set(words)), default=0):
        return "another greatest number of primitive steps than its lines have"
    return None


def symbolic_literals(symbolic: Any) -> State:
    """The literals of a symbolic state of a door domain: the named places and the open door. An
    agent in the hall is at no place."""
    found: Set[Tuple[str, Tuple[str, ...]]] = {
        ("at", (agent, place)) for agent, place in symbolic.at if place != HALL}
    if symbolic.door_open:
        found.add(("open", (symbolic.door,)))
    return frozenset(found)


def derived_twin(setup: DomainSetup, here: InForce) -> DerivedTwin:
    return DerivedTwin(here.document, here.version, literals=symbolic_literals,
                       action_name=setup.package.ENCODER.action_name, ground=ground_by_identity)


def channels_of(document: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(c["name"] for c in document["domain"]["observation_channels"])


def fault_class(entry: Any, hidden: bool) -> str:
    """The class of the fault an entry of the trace carries. `hidden`: a call may have drawn an
    outcome that the trace does not have; then the fault is of class B whatever it says."""
    fault = entry.faults[0]
    if entry.execution is None and not hidden:
        guard = entry.selected_call is None and fault.source.startswith("runtime/loop.py::_run") \
            or entry.selected_call is None and fault.source == "runtime/loop.py::run"
        if fault.kind in BEFORE_A_DRAW or guard or refused_before_a_draw(fault):
            return CLASS_A
    return CLASS_B


def run_episode(setup: DomainSetup, here: InForce, *, position: int, kind: str, seed: int,
                unit: str = "", stream: int = 0, start: str = "", path: str = "",
                planner: Optional[Any] = None, config: Optional[OrchestrationConfig] = None,
                loop_class: Type[ExecutiveLoopManager] = ExecutiveLoopManager) -> Ran:
    """One episode of a deployment from its backend seed. `planner` replaces the deployed policy
    or the random one, and `loop_class` injects faults: for tests alone."""
    began = time.perf_counter()
    explored = seed + EXPLORATION_OFFSET if kind == EXPLORATION else None
    if planner is None:
        if explored is None and isinstance(here.policy, NoPolicy):
            raise HarnessError("a greedy episode without a policy")
        planner = here.policy if explored is None else RandomPlanner(here.tables, explored)
    channels = channels_of(here.document)
    encoder = setup.package.ENCODER
    binding = TableBinding(here.tables, encoder, channels)
    offers = Offers(planner)
    services = PomdpServices(derived_twin(setup, here), binding, offers,
                             model_version=here.version)
    track = Listening(binding, setup.package.MODEL.project, offers)
    env = Boundary(setup.package.make_environment(seed=seed))
    loop = assemble_loop(setup.package.DOMAIN, config=config, policy=BeliefAwarePolicy(),
                         loop_class=loop_class, environment=env, domain=services,
                         symbolic_track=track, recovery_provider=NoRecovery())
    end, reason, escaped = FAULTED, "", None
    try:
        result = loop.run()
        end, reason = str(result.outcome.value), result.reason
    except InfrastructureFaultError as error:         # at the reset or at a read of the state
        escaped = error.fault
        reason = escaped.message
    entries = loop.history.entries
    faulted = [e for e in entries if e.faults]
    if len(faulted) > 1 or faulted and (faulted[0] is not entries[-1] or escaped is not None):
        raise HarnessError("the loop went on after a fault")
    done = sum(e.execution is not None for e in entries)
    if env.drew < done:                 # the count was put where the backend does not attempt
        raise HarnessError(f"{done} results and {env.drew} counted attempts")
    hidden = env.drew > done
    fault = CLASS_B if escaped is not None else fault_class(faulted[0], hidden) if faulted else None
    if hidden and fault != CLASS_B:
        raise HarnessError("an attempt without its result and without a fault")
    steps, censored = _read(setup, channels, entries, track.heard, fault)
    if (fault is not None) != (end == FAULTED) or (censored is not None and fault != CLASS_B):
        raise HarnessError(f"the end {end!r} with a fault of class {fault!r}")
    if len(steps) != done - (censored is not None and censored.post is not None):
        raise HarnessError(f"{done} results on the trace, and {len(steps)} complete records")
    recorded = RecordedEpisode(
        position=position, kind=kind, model=here.sequence,
        initial=None if env.initial is None else setup.literal_state(env.initial),
        steps=tuple(steps), end=end, unit=unit, stream=stream, start=start, backend_seed=seed,
        exploration_seed=explored, deployment=here.digest, path=path, reason=reason,
        returned=None, seconds=time.perf_counter() - began, censored=censored)
    witnessed = _witnessed(entries, loop.task.is_satisfied_by, fault == CLASS_B)
    if len(witnessed) != len(steps) + (censored is not None):
        raise HarnessError(f"{len(witnessed)} attempts on the trace, {len(steps)} complete records")
    return Ran(recorded, fault, tuple(str(e.model_version) for e in entries),
               here.tables_sha256, here.policy_sha256, witnessed, env.primitive)


class Running(Protocol):
    """How an episode of a deployment is run: `run_episode`, or `Kept.run`, which writes it down."""

    def __call__(self, setup: DomainSetup, here: InForce, *, position: int, kind: str, seed: int
                 ) -> Ran: ...


class Kept:
    """The episodes of a piece of work in one file, each written down whole when it has run and before
    anything reads it (A.13, 1). Work that goes on after a cut gets from here what had run, in the
    order in which it had, and runs the others. So an episode that a fault ended is not run again.

    An episode is on the disk when `run` returns if a fault or the backend's limit ended it, or if
    all of them are (`durable`). Of the others the system has it, which the loss of the process does
    not take; `settle` puts them on the disk."""

    def __init__(self, path: Path, durable: bool = False) -> None:
        self._journal, self._durable = Journal(path), durable
        self.there = tuple(Ran.from_json(x) for x in self._journal.read())
        self._left: Dict[Tuple[Any, ...], List[Ran]] = {}
        self.past(0)

    def past(self, count: int) -> None:
        """The first `count` episodes, which the work has already and does not ask for again."""
        self._left.clear()
        for ran in self.there[count:]:
            e = ran.recorded
            self._left.setdefault((e.deployment, ran.tables_sha256, ran.policy_sha256, e.position,
                                   e.kind, e.backend_seed), []).append(ran)

    def has(self, here: InForce, position: int, kind: str, seed: int) -> bool:
        return self._key(here, position, kind, seed) in self._left

    @staticmethod
    def _key(here: InForce, position: int, kind: str, seed: int) -> Tuple[Any, ...]:
        return here.digest, here.tables_sha256, here.policy_sha256, position, kind, seed

    def run(self, setup: DomainSetup, here: InForce, *, position: int, kind: str, seed: int,
            **of: Any) -> Ran:
        """`of`: the unit, the stream and the start of a learning episode."""
        key = self._key(here, position, kind, seed)
        found = self._left.pop(key, [])
        if found:
            if found[1:]:
                self._left[key] = found[1:]
            e = found[0].recorded
            if any(getattr(e, name) != value for name, value in of.items()):
                raise StoreError(f"episode {position} was kept of another unit")
            return found[0]
        ran = run_episode(setup, here, position=position, kind=kind, seed=seed, **of)
        self._journal.append(ran.to_json(), durable=self._durable or ran.stop() is not None)
        return ran

    def settle(self) -> None:
        self._journal.settle()

    def over(self) -> None:
        """Nothing is left that the work did not ask for."""
        if self._left:
            raise StoreError(f"{sum(map(len, self._left.values()))} episodes were kept that this work "
                             f"does not have")


def _witnessed(entries: Sequence[Any], at_goal: Callable[[Any], bool], lost: bool
               ) -> Tuple[Tuple[str, bool, bool], ...]:
    """The attempts of a trace. The one of a class-B fault may have a call and no result."""
    out = []
    for e in entries:
        run = e.execution
        if run is not None:
            out.append((str(run.call.skill),
                        run.failure_class is FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION,
                        at_goal(run.post_state) and not at_goal(run.pre_state)))
        elif lost and e.faults:
            out.append((str(e.selected_call.skill), False, False))
    return tuple(out)


def _read(setup: DomainSetup, channels: Tuple[str, ...], entries: Sequence[Any],
          heard: Sequence[Tuple[Any, Any, Any, Tuple[str, ...]]], ended: Optional[str]
          ) -> Tuple[List[RecordedStep], Optional[Censored]]:
    """The complete steps of a trace, and the attempt that a fault left incomplete. `ended` is
    the class of the fault that ended the episode."""
    encoder, literal = setup.package.ENCODER, setup.literal_state
    steps: List[RecordedStep] = []
    waiting = list(heard)
    for entry in entries:
        fault = entry.faults[0] if entry.faults else None
        run = entry.execution
        if run is None and (fault is None or ended == CLASS_A):
            continue                                 # a decision without an attempt
        if entry.selected_call is None:
            raise HarnessError("an attempt without its call")
        name, pre = encoder.action_name(entry.selected_call), literal(entry.pre_state)
        given = waiting.pop(0) if run is not None and waiting else None
        whole = given is not None and (fault is None or fault.source in AFTER_THE_RECORD)
        if not whole:
            if fault is None:
                raise HarnessError(f"{name}: no observation and no fault")
            return steps, Censored(name, pre, None if run is None else literal(run.post_state),
                                   str(fault.kind.value), fault.stage or fault.source.split("::")
                                   [-1] or "execution", fault.message, None if run is None else
                                   run.failure_class is
                                   FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION)
        assert given is not None
        call, outcome, observation, offered = given
        if encoder.action_name(run.call) != name or call != run.call or outcome != run.outcome:
            raise HarnessError(f"the trace executed {name}, the track heard {call}")
        visible, symbols = encoder.encode(call, outcome, observation)
        steps.append(RecordedStep(
            offered=offered, call=name, pre=pre, post=literal(run.post_state),
            visible=frozenset(visible), symbols=tuple((c, symbols[c]) for c in channels),
            status=str(outcome.value),
            discrepancies=tuple(str(d.kind.value) for d in entry.discrepancies),
            failure=None if run.failure_class is None else str(run.failure_class.value),
            messages=tuple(m for m in (run.detail, *(d.message for d in entry.discrepancies))
                           if m)))
    if waiting:
        raise HarnessError(f"{len(waiting)} observations without an attempt")
    return steps, None


def observation_names(ran: Ran) -> Tuple[str, ...]:
    """The canonical names of the observations of an episode, from its recorded parts."""
    return tuple(observation_text(s.visible, [v for _, v in s.symbols], [c for c, _ in s.symbols])
                 for s in ran.recorded.steps)


# ── a unit ──────────────────────────────────────────────────────────────────────────────────
def advance(session: Session, run: Callable[[EpisodeWanted, InForce], Ran],
            keep: Callable[[Ran], None] = lambda _: None) -> Optional[PolicyWanted]:
    """Run the episodes a session asks for until it wants a policy, or until it wants nothing
    more. `keep` stores what no learner reads; it is called before the session gets the episode,
    so that an interruption between the two leaves a replay record too many and not one too
    few."""
    while True:
        wanted = session.next()
        if wanted is None or isinstance(wanted, PolicyWanted):
            return wanted
        ran = run(wanted, session.in_force())
        keep(ran)
        session.receive(ran.report())


# ── the machine ─────────────────────────────────────────────────────────────────────────────
#: The workers of a run, fixed (the ADR allows three; a run beside other work uses fewer).
WORKERS = 3
MOST_RESIDENT = 8 * 1024 ** 3
LEAST_AVAILABLE = 4 * 1024 ** 3
#: Of the machine as a whole, whoever uses it (A.19).
MOST_IN_USE = 9 * 1024 ** 3
MOST_SWAP = 256 * 1024 ** 2
#: Seconds between two looks of the watchdog.
EVERY = 1.0
#: With this signal the thread of the watchdog stops the main thread. Nothing else here uses it.
HALT = signal.SIGUSR1
#: What a process of a run is. Any other one has the name of its command. The helper is the process
#: that `multiprocessing` keeps beside its workers to remove what they leave.
MAIN, WORKER, SOLVER, HELPER = "main", "worker", "solver", "helper"
SOLVER_SCRIPT = "solve_bound.jl"


class OutOfMemoryBudget(RuntimeError):
    """The run is stopped before the machine stops it."""


class Stopped(BaseException):
    """What the watchdog raises in the main thread, wherever that is. It is no `Exception`: what types
    an error of the work, or writes it down, does not see it. `Watchdog.looking` makes an
    `OutOfMemoryBudget` of it."""


class Process(NamedTuple):
    """A process of a run: what it is, and its bytes: resident, and of address space."""
    role: str
    resident: int
    space: int


@dataclass(frozen=True)
class Use:
    """Bytes: resident in a process and its descendants, and available on the machine; in use on the
    whole machine, which is the total less the available; of its swap, and of its file cache. And the
    processes, by their ids."""
    resident: int
    available: int
    in_use: int = 0
    swap: int = 0
    cache: int = 0
    processes: Mapping[int, Process] = field(default_factory=dict)

    @property
    def solver(self) -> int:
        return sum(p.resident for p in self.processes.values() if p.role == SOLVER)

    @property
    def others(self) -> int:
        """Resident in all processes of the run but the solver."""
        return self.resident - self.solver

    def to_json(self) -> Dict[str, Any]:
        return {"resident": self.resident, "available": self.available, "in use": self.in_use,
                "swap": self.swap, "cache": self.cache,
                "processes": {str(pid): list(p) for pid, p in sorted(self.processes.items())}}


def role_of(words: Sequence[str], name: str) -> str:
    """What a process that a run has started is, by the words of its command."""
    if any(word.rpartition("/")[2] == SOLVER_SCRIPT for word in words):
        return SOLVER
    if "--multiprocessing-fork" in words:
        return WORKER
    return HELPER if any("multiprocessing.resource_tracker" in word for word in words) else name


def memory_use(root: Optional[int] = None, proc: Path = Path("/proc")) -> Use:
    """Read from /proc: the memory of a process tree and of the machine. What a solver has started
    is the solver's. A process that has ended and is not yet waited for has none."""
    root = os.getpid() if root is None else root
    parents: Dict[int, int] = {}
    names: Dict[int, str] = {}
    pages: Dict[int, Tuple[int, int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            before, _, after = (entry / "stat").read_text().rpartition(")")
            space, rss = map(int, (entry / "statm").read_text().split()[:2])
            state, parent = after.split()[:2]
        except (OSError, ValueError):                # it ended while it was read
            continue
        pid = int(entry.name)
        parents[pid], names[pid] = int(parent), before.partition("(")[2]
        if state not in "ZX":
            pages[pid] = rss, space
    tree, roles = {root}, {root: MAIN}
    while more := {p for p, up in parents.items() if up in tree and p not in tree}:
        for pid in more:
            try:
                words = (proc / str(pid) / "cmdline").read_bytes().decode("utf-8", "replace")
            except OSError:
                words = ""
            roles[pid] = SOLVER if roles[parents[pid]] == SOLVER else role_of(
                words.split("\0"), names[pid])
        tree |= more
    size = os.sysconf("SC_PAGE_SIZE")
    of = {name: int(said.split()[0]) * 1024 for name, _, said in (
        x.partition(":") for x in (proc / "meminfo").read_text().splitlines())}
    found = {p: Process(roles[p], *(n * size for n in pages[p])) for p in sorted(tree & set(pages))}
    return Use(sum(p.resident for p in found.values()), of["MemAvailable"],
               of["MemTotal"] - of["MemAvailable"], of["SwapTotal"] - of["SwapFree"],
               of["Buffers"] + of["Cached"], found)


def stop_started() -> List[int]:
    """Kill what this process has started and is still there: the workers and the solver. No other
    process is touched. The helper of `multiprocessing` stays."""
    there = [pid for pid, p in memory_use().processes.items() if p.role not in (MAIN, HELPER)]
    for pid in there:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    return there


@contextlib.contextmanager
def unbroken() -> Iterator[None]:
    """The watchdog does not stop the main thread inside of this: its stop is raised at the end. For
    a request, whose answer is stored first, and for the end of the workers and of the solver."""
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {HALT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


class Watchdog:
    """The limits of a run, and the most that it took. `check` is asked between pieces of work and
    raises; the caller stops the programs it started. In `looking` a thread looks once a second as
    well, whatever the main thread does or waits for (A.19). When a limit is passed, the thread kills
    what this process has started, so that nothing goes on growing, and then stops the main thread. A
    limit that was passed stays passed. `log`: a file that gets a line for every look of the thread."""

    def __init__(self, measure: Callable[[], Use] = memory_use,
                 most: int = MOST_RESIDENT, least: int = LEAST_AVAILABLE,
                 in_use: int = MOST_IN_USE, swap: int = MOST_SWAP,
                 log: Optional[Path] = None) -> None:
        self._measure, self._most, self._least = measure, most, least
        self._in_use, self._swap, self._log = in_use, swap, log
        self._lock = threading.Lock()
        self.peak = Use(0, 1 << 62)
        self.solver = self.others = 0                # the most of each at one moment
        self._each: Dict[str, Process] = {}
        self.passed: Optional[str] = None            # which limit, in words

    def _look(self) -> Use:
        with self._lock:
            now, peak = self._measure(), self.peak
            self.peak = Use(max(peak.resident, now.resident), min(peak.available, now.available),
                            max(peak.in_use, now.in_use), max(peak.swap, now.swap),
                            max(peak.cache, now.cache))
            self.solver, self.others = max(self.solver, now.solver), max(self.others, now.others)
            for pid, p in now.processes.items():
                name = f"{WORKER} {pid}" if p.role == WORKER else p.role
                last = self._each.get(name, p)
                self._each[name] = Process(p.role, max(last.resident, p.resident),
                                           max(last.space, p.space))
            if self.passed is None and (
                    now.resident > self._most or now.available < self._least
                    or now.in_use > self._in_use or now.swap > self._swap):
                self.passed = (
                    f"{now.resident / 1024 ** 3:.1f} GiB resident (at most "
                    f"{self._most / 1024 ** 3:.0f}), {now.available / 1024 ** 3:.1f} GiB available "
                    f"(at least {self._least / 1024 ** 3:.0f}), {now.in_use / 1024 ** 3:.1f} GiB of "
                    f"the machine in use (at most {self._in_use / 1024 ** 3:.0f}), "
                    f"{now.swap / 1024 ** 2:.0f} MiB of swap (at most {self._swap / 1024 ** 2:.0f})")
        return now

    def check(self) -> Use:
        now = self._look()
        if self.passed is not None:
            raise OutOfMemoryBudget(self.passed)
        return now

    def peaks(self) -> Dict[str, Any]:
        """The most of everything, and the least that was available. The resident memory and the address
        space of every worker by its process id; of the solver over all of its processes."""
        return {**{k: v for k, v in self.peak.to_json().items() if k != "processes"},
                "solver": self.solver, "all but the solver": self.others,
                "processes": {name: [p.resident, p.space] for name, p in sorted(self._each.items())}}

    @contextlib.contextmanager
    def looking(self, every: float = EVERY) -> Iterator["Watchdog"]:
        """The thread looks as long as this is open. The main thread opens it. What it raises after a
        limit was passed is `OutOfMemoryBudget` with the limit, whatever else came of the stop: a
        worker that ended, or a solver. When the work ends with an error, nothing that this process
        has started is left running."""
        over, main = threading.Event(), threading.main_thread()
        if threading.current_thread() is not main:
            raise RuntimeError("the watchdog stops the main thread, which has to open it")

        def stopped(number: int, frame: Any) -> None:
            if not over.is_set():
                raise Stopped(self.passed)
        log = None if self._log is None else open(self._log, "a", encoding="utf-8")
        thread = threading.Thread(target=self._thread, args=(over, every, log), daemon=True,
                                  name="watchdog")
        before = signal.signal(HALT, stopped)
        try:
            thread.start()
            yield self
            over.set()                               # from here on nothing is raised by the thread
        except BaseException as error:
            over.set()
            deadline = time.monotonic() + 10
            with contextlib.suppress(Exception):
                while stop_started() and time.monotonic() < deadline:
                    time.sleep(0.02)
            if self.passed is None or isinstance(error, OutOfMemoryBudget):
                raise
            raise OutOfMemoryBudget(self.passed) from error
        finally:
            over.set()
            if thread.ident is not None:
                thread.join()
            signal.signal(HALT, before)
            if log is not None:
                log.close()
        if self.passed is not None:                  # in the last moment of the work
            raise OutOfMemoryBudget(self.passed)

    def _thread(self, over: threading.Event, every: float, log: Optional[IO[str]]) -> None:
        while not over.is_set() and self.passed is None:
            try:
                now = self._look()
                if log is not None:
                    log.write(json.dumps({"at": time.time(), **now.to_json()}) + "\n")
                    log.flush()
            except Exception as error:               # a machine that is not seen is not watched
                self.passed = f"the watchdog cannot look: {type(error).__name__}: {error}"
            if self.passed is None:
                over.wait(every)
        told, main = False, threading.main_thread().ident
        while not over.is_set():
            with contextlib.suppress(Exception):
                stop_started()                       # again, for what was just being started
            if not told and main is not None:
                signal.pthread_kill(main, HALT)
                told = True
            over.wait(0.1)


__all__ = ["AFTER_THE_RECORD", "BACKEND_STEPS", "Boundary", "EXPLORATION_OFFSET", "HarnessError",
           "Listening", "NoPolicy", "Offers", "OutOfMemoryBudget", "Process", "Ran", "SETUPS",
           "Stopped", "Tally", "Use", "WORKERS", "Watchdog", "advance", "channels_of", "derived_twin",
           "fault_class", "memory_use", "observation_names", "refused_before_a_draw", "run_episode",
           "stop_started", "symbolic_literals", "unbroken"]
