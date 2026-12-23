"""Phase T13 data harness: the evidence sets (not a test module).

ADR `docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decisions 1, 9 and 12 and "Data, arms
and budgets". Every source gives `pomdp.score.AttemptEpisode`: the privileged states, the call
and observation names, the calls offered in each pre-state and the refused flag.

    stream_episode, stream   the door domains through T8's collector (`tests.t8_data.loop` and
                             `.record`, unchanged): uniform exploration behind the hand-written
                             twin's gate
    direct_episode, direct_stream
                             decision 9's explorer: `execute_skill` on the environment adapter,
                             uniform over the calls the derived twin of a START document allows
    generated_model, generated_training, generated_test
                             a generated model with its true values, and episodes sampled exactly
                             from it by the reference evaluator

The sets. Development data are open. A function that returns data of a validation or a final set
raises `SetClosed` unless its caller passes `allow` with the name of that set; only the runner of
phase S4 does, with the names the committed protocol opens. A set, a domain or an index that the
ADR does not register raises `ValueError`.

    set           door domain and backend base (stream d, episode e: base + 10,000 d + e)
    development   wedge 100,000 and jam 300,000 (T8's stored streams); direct, both: 8,000,000
    validation    jam 2,000,000                            generated G100 to G119
    final_a       wedge 4,000,000
    final_b                                                generated G200 to G239
    final_c       direct, wedge 6,000,000

The planner's or the explorer's seed is the backend's + 1,000,000. A seed of a generated set is
the first eight bytes, big-endian, of `sha256("t13|<set>|G<i>|<purpose>|<k>")`; the purposes are
`values` (k = 0), `train` (k the training seed) and `test` (k = 0). G0 to G39 are development
models.

What leaves the backend's result: the state read after the call, the observation name, and whether
the failure class is `BACKEND_REJECTED_BEFORE_TRANSITION`. Its outcome is used to name the
observation, as T8's record does, and is not kept.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pomdp.bundle import derived_applicable, observable_state
from pomdp.compile import observation_text
from pomdp.fit import Transition, fitted_domain
from pomdp.generation import accept
from pomdp.graph import build_graph
from pomdp.ground import GroundAction, Grounding, State
from pomdp.patch import LOAD_STAMP
from pomdp.reference import ReferenceModel
from pomdp.score import AttemptEpisode
from shared.execution import ExecutionResult, FailureStateClass
from shared.skill_ir import DomainIR, ProblemIR
from shared.skills import ValidatedCall
from shared.versioning import ModelVersion
from tests import t8_data
from tests.t12_corpus import generated_document

DEVELOPMENT, VALIDATION = "development", "validation"
FINAL_A, FINAL_B, FINAL_C = "final_a", "final_b", "final_c"
SETS = (DEVELOPMENT, VALIDATION, FINAL_A, FINAL_B, FINAL_C)

STREAM_STRIDE = 10_000
SEED_OFFSET = 1_000_000                          # the planner's and the explorer's
MAX_ATTEMPTS = 50                                # of an episode of the direct explorer
MAX_STEPS = 30                                   # of an episode of a generated model
GENERATED_VERSION = ModelVersion(0, "t13-generated")


# ── the sets ────────────────────────────────────────────────────────────────────────────────
class SetClosed(PermissionError):
    """Data of a validation or a final set asked for without that set's token."""


def check_open(name: str, allow: Optional[str]) -> None:
    """Refuse a closed set: `allow` must be its name."""
    if name not in SETS:
        raise ValueError(f"unknown set {name!r}; the sets are {SETS}")
    if name != DEVELOPMENT and allow != name:
        raise SetClosed(f"{name} is closed: pass allow={name!r}, which the committed protocol "
                        f"gives (got {allow!r})")


@dataclass(frozen=True)
class DoorSet:
    """A registered set of door episodes."""
    base: int
    streams: int
    episodes: int

    def seed(self, d: int, e: int) -> int:
        if not (0 <= d < self.streams and 0 <= e < self.episodes):
            raise ValueError(f"stream {d}, episode {e}: the set has {self.streams} streams of "
                             f"{self.episodes}")
        return self.base + STREAM_STRIDE * d + e


#: (set, domain) -> the episodes of the executive loop.
LOOP_SETS: Mapping[Tuple[str, str], DoorSet] = {
    (DEVELOPMENT, "wedge"): DoorSet(t8_data.WEDGE.backend_base, 20, 500),
    (DEVELOPMENT, "jam"): DoorSet(t8_data.JAM.backend_base, 20, 500),
    (VALIDATION, "jam"): DoorSet(2_000_000, 10, 100),
    (FINAL_A, "wedge"): DoorSet(4_000_000, 30, 500),
}
#: (set, domain) -> the episodes of the direct explorer.
DIRECT_SETS: Mapping[Tuple[str, str], DoorSet] = {
    (DEVELOPMENT, "wedge"): DoorSet(8_000_000, 20, 500),
    (DEVELOPMENT, "jam"): DoorSet(8_000_000, 20, 500),
    (FINAL_C, "wedge"): DoorSet(6_000_000, 10, 200),
}
#: set -> the generated models.
GENERATED_SETS: Mapping[str, range] = {
    DEVELOPMENT: range(0, 40), VALIDATION: range(100, 120), FINAL_B: range(200, 240)}


def _registered(table: Mapping[Tuple[str, str], DoorSet], name: str, domain: str,
                allow: Optional[str]) -> DoorSet:
    check_open(name, allow)
    if (name, domain) not in table:
        raise ValueError(f"no such episodes of {domain!r} are registered in {name}")
    return table[name, domain]


# ── the door domains through T8's collector ─────────────────────────────────────────────────
def refused(result: ExecutionResult) -> bool:
    """The one thing the learner's record takes from the backend's verdict."""
    return result.failure_class is FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION


@functools.lru_cache(maxsize=None)
def _twin(domain: str) -> Tuple[Any, Any, Dict[Any, Tuple[str, ...]]]:
    """The hand-written twin, the calls of the tables, and the memo of `twin_offers`."""
    setup = t8_data.SETUPS[domain]
    return (setup.package.twin_services(), setup.package.binding(setup.untrained_tables()), {})


def twin_offers(domain: str, state: Any) -> Tuple[str, ...]:
    """The names of the calls the hand-written twin grounds and validates in a backend state, in
    the order of the tables: the set `PomdpServices.plan` hands to T8's `RandomPlanner`."""
    twin, binding, memo = _twin(domain)
    projected = t8_data.SETUPS[domain].package.MODEL.project(state)
    if projected not in memo:
        memo[projected] = tuple(
            name for name, call in zip(binding.tables.actions, binding.calls)
            if twin.ground(state, call) is None
            and isinstance(twin.evaluate(projected, call), ValidatedCall))
    return memo[projected]


def stream_episode(name: str, domain: str, d: int, e: int, allow: Optional[str] = None
                   ) -> AttemptEpisode:
    """Episode e of stream d of a set, through the real loop: `tests.t8_data.run`, with the offers
    and the flag read from the same trace."""
    registered = _registered(LOOP_SETS, name, domain, allow)
    registered.seed(d, e)                                     # the range
    setup = dataclasses.replace(t8_data.SETUPS[domain], backend_base=registered.base)
    built, track = t8_data.loop(setup, d, e)
    result = built.run()
    episode = t8_data.record(result, track, setup.literal_state,
                             setup.package.ENCODER.action_name)
    executed = [entry for entry in result.history.entries
                if entry.execution is not None and entry.selected_call is not None]
    return AttemptEpisode(episode.initial, episode.transitions,
                          tuple(twin_offers(domain, entry.pre_state) for entry in executed),
                          tuple(refused(entry.execution) for entry in executed))


def stream(name: str, domain: str, d: int, n: int, allow: Optional[str] = None
           ) -> Tuple[AttemptEpisode, ...]:
    """The first n episodes of stream d of a set, which must be open also for none."""
    _registered(LOOP_SETS, name, domain, allow)
    return tuple(stream_episode(name, domain, d, e, allow) for e in range(n))


# ── the direct explorer (decision 9) ────────────────────────────────────────────────────────
class ExplorerError(RuntimeError):
    """The adapter did not execute an attempt (a malformed or an ungrounded call)."""


class StartGate:
    """The calls the derived twin of a start document allows in a literal state."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        domain, problem = accept(document, LOAD_STAMP)
        self._graph = build_graph(domain, problem)
        self._grounding = Grounding(domain, problem)
        self.channels = tuple(c.name for c in domain.observation_channels)
        self._memo: Dict[State, Tuple[str, ...]] = {}

    def offers(self, state: State) -> Tuple[str, ...]:
        observed = observable_state(self._graph, state)
        if observed not in self._memo:
            self._memo[observed] = tuple(
                a.name for a in self._grounding.actions
                if derived_applicable(self._graph, self._grounding, observed, a))
        return self._memo[observed]


def attempt(env: Any, setup: t8_data.DomainSetup, channels: Tuple[str, ...], pre: State,
            name: str) -> Tuple[Transition, bool]:
    """One attempt on the adapter: its record, named as T8's belief track names it, and the
    flag."""
    encoder = setup.package.ENCODER
    call = encoder.call_of(name)
    result = env.execute_skill(call)
    if not isinstance(result, ExecutionResult):
        raise ExplorerError(f"{name}: {result!r}")
    visible, symbols = encoder.encode(call, result.outcome, env.observe())
    observation = observation_text(visible, [symbols[c] for c in channels], channels)
    return (Transition(pre, name, setup.literal_state(env.export_full_state()), observation),
            refused(result))


def direct_episode(name: str, domain: str, gate: StartGate, d: int, e: int,
                   allow: Optional[str] = None) -> AttemptEpisode:
    """Episode e of stream d of the direct explorer: at each step uniform among what the gate
    offers, at most `MAX_ATTEMPTS` attempts, ending when the episode is over or nothing is
    offered. A refused attempt is a record like any other."""
    seed = _registered(DIRECT_SETS, name, domain, allow).seed(d, e)
    setup = t8_data.SETUPS[domain]
    env = setup.package.make_environment(seed=seed)
    rng = random.Random(seed + SEED_OFFSET)
    try:
        initial = state = setup.literal_state(env.reset())
        steps: List[Transition] = []
        offers: List[Tuple[str, ...]] = []
        flags: List[bool] = []
        while len(steps) < MAX_ATTEMPTS and not env.is_terminal():
            offered = gate.offers(state)
            if not offered:
                break
            transition, flag = attempt(env, setup, gate.channels, state, rng.choice(offered))
            steps.append(transition)
            offers.append(offered)
            flags.append(flag)
            state = transition.post
    finally:
        env.close()
    return AttemptEpisode(initial, tuple(steps), tuple(offers), tuple(flags))


def direct_stream(name: str, domain: str, gate: StartGate, d: int, n: int,
                  allow: Optional[str] = None) -> Tuple[AttemptEpisode, ...]:
    """The first n episodes of stream d of the direct explorer, whose set must be open also for
    none."""
    _registered(DIRECT_SETS, name, domain, allow)
    return tuple(direct_episode(name, domain, gate, d, e, allow) for e in range(n))


# ── the generated models ────────────────────────────────────────────────────────────────────
def set_of_model(index: int) -> str:
    """The set a generated model belongs to."""
    for name, indices in GENERATED_SETS.items():
        if index in indices:
            return name
    raise ValueError(f"G{index} belongs to no registered set")


def model_seed(index: int, purpose: str, k: int) -> int:
    text = f"t13|{set_of_model(index)}|G{index}|{purpose}|{k}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


@dataclass(frozen=True)
class GeneratedModel:
    """A generated model: its written document (no number in it) and the true values."""
    index: int
    document: Dict[str, Any]
    domain: DomainIR                             # with the true values
    problem: ProblemIR


def generated_model(index: int, allow: Optional[str] = None) -> GeneratedModel:
    """G<index> with its true values, drawn uniformly from 2/20, 3/20, ..., 18/20, independently
    per parameter in declaration order."""
    check_open(set_of_model(index), allow)
    document = generated_document(index, beyond=True)
    domain, problem = accept(document, LOAD_STAMP)
    rng = random.Random(model_seed(index, "values", 0))
    values = {p.name: Fraction(rng.randint(2, 18), 20) for p in domain.parameters}
    return GeneratedModel(index, document, fitted_domain(domain, values, GENERATED_VERSION),
                          problem)


class _Sampler:
    """Exact sampling from a model through the reference evaluator. The calls offered are those
    the preconditions of the start model allow; an injection of decision 10's rules R1 and R3
    leaves the preconditions alone, so they are the true document's, and one set of episodes
    serves every such injection of the model."""

    def __init__(self, model: GeneratedModel) -> None:
        self._g = Grounding(model.domain, model.problem)
        self._m = ReferenceModel(self._g)
        self._channels = tuple(c.name for c in self._m.channels)
        self._start = [(s, p) for s, p in self._g.initial_support()]
        self._offers: Dict[State, Tuple[GroundAction, ...]] = {}
        self._rows: Dict[Tuple[State, GroundAction], List[Tuple[Tuple[State, str], Fraction]]] = {}

    @staticmethod
    def _draw(rng: random.Random, row: List[Tuple[Any, Fraction]]) -> Any:
        """One entry of an exact distribution, by an integer below its common denominator."""
        size = math.lcm(*(p.denominator for _, p in row))
        x = rng.randrange(size)
        for value, p in row:
            x -= int(p * size)
            if x < 0:
                return value
        raise AssertionError("the probabilities do not sum to 1")

    def _row(self, state: State, action: GroundAction) -> List[Tuple[Tuple[State, str], Fraction]]:
        key = (state, action)
        if key not in self._rows:
            self._rows[key] = [((post, observation_text(seen, symbols, self._channels)), p)
                               for (post, (seen, symbols)), p in
                               self._m.step(state, action).items()]
        return self._rows[key]

    def episode(self, rng: random.Random) -> AttemptEpisode:
        initial = state = self._draw(rng, self._start)
        steps: List[Transition] = []
        offers: List[Tuple[str, ...]] = []
        while len(steps) < MAX_STEPS and not self._g.is_goal(state):
            if state not in self._offers:
                self._offers[state] = tuple(a for a in self._g.actions
                                            if self._m.applicable(state, a))
            offered = self._offers[state]
            if not offered:
                break
            action = rng.choice(offered)
            post, observation = self._draw(rng, self._row(state, action))
            steps.append(Transition(state, action.name, post, observation))
            offers.append(tuple(a.name for a in offered))
            state = post
        return AttemptEpisode(initial, tuple(steps), tuple(offers), (False,) * len(steps))


def _generated(index: int, purpose: str, k: int, n: int, allow: Optional[str]
               ) -> Tuple[AttemptEpisode, ...]:
    sampler = _Sampler(generated_model(index, allow))
    rng = random.Random(model_seed(index, purpose, k))
    return tuple(sampler.episode(rng) for _ in range(n))


def generated_training(index: int, k: int, n: int, allow: Optional[str] = None
                       ) -> Tuple[AttemptEpisode, ...]:
    """The first n episodes of training seed k of G<index>: a smaller size is a prefix."""
    return _generated(index, "train", k, n, allow)


def generated_test(index: int, n: int, allow: Optional[str] = None) -> Tuple[AttemptEpisode, ...]:
    """The first n test episodes of G<index>."""
    return _generated(index, "test", 0, n, allow)
