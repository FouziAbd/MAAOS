"""Phase T8 data harness: exploration episodes through the real loop (not a test module).

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decisions 1 and 10 (stage A). One
episode is one run of the real executive loop on the real seeded backend:

    services   `pomdp.PomdpServices` over the twin, planning with `RandomPlanner`: uniform over
               the allowed action indices (the calls the twin grounds and validates on the
               observable projection), from its own seeded `random.Random`
    track      `pomdp.BeliefTrack` on the UNTRAINED tables (the same structure as the true
               model, no true number); services and track share one binding
    policy     `runtime.policies.BeliefAwarePolicy`, assembled with `app.assembly.assemble_loop`

`record` turns the finished run into a `pomdp.fit.Episode`: the PRIVILEGED pre- and post-states
of every executed call from the trace (`entry.pre_state`, `entry.execution.post_state`, through
the domain's literal-state function), the action and observation NAMES from `BeliefTrack.log`.
It checks that the two line up call by call (the same count and the same action names) and
raises `RecordMismatch` when they do not.

Seeds. Every episode has its own backend seed and its own planner seed, so any single episode is
regenerated alone by `episode(domain, d, e)`:

    wedge (CoopGrid-Wedge-PO)    backend seed  100_000 + 10_000 * d + e   (d in 0..19, e in 0..499)
    jam   (CoopGrid-Jam-PO)      backend seed  300_000 + 10_000 * d + e
    both                         planner seed  backend seed + 1_000_000

The wedge seeds are disjoint from the evaluation seeds 0-1999 and from T7's exploration seeds
10_000-11_999; the jam seeds from T5's exploration seeds 10_000 and up and from the evaluation
seeds. Dataset d at N is `stream(d, N, setup)`, the first N episodes of stream d.
"""
from __future__ import annotations

import dataclasses
import functools
import random
from types import ModuleType
from dataclasses import dataclass
from typing import Callable, Collection, Optional, Sequence, Tuple

from app.assembly import assemble_loop
from domains import cooperative_grid_po as jam
from domains import cooperative_grid_wedge_po as wedge
from pomdp import BeliefTrack, PomdpServices, Tables, compile_tables
from pomdp.compile import Number
from pomdp.fit import Episode, Transition
from pomdp.ground import State
from runtime.policies import BeliefAwarePolicy
from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion
from tests import t5_artifacts, t6_evaluation, t7_evaluation
from tests import fixture_ir_coopgrid_jam_po as jam_fixture
from tests import fixture_ir_coopgrid_wedge_po as wedge_fixture

STREAMS = 20
EPISODES = 500
PLANNER_OFFSET = 1_000_000


class RecordMismatch(AssertionError):
    """The trace's executed calls and the belief track's log do not line up."""


class RandomPlanner:
    """A `pomdp.BeliefPlanner` that ignores the belief: uniform over the allowed indices."""

    def __init__(self, tables: Tables, seed: int) -> None:
        self._states = tables.states
        self._actions = tables.actions
        self._rng = random.Random(seed)

    @property
    def states(self) -> Tuple[str, ...]:
        return self._states

    @property
    def actions(self) -> Tuple[str, ...]:
        return self._actions

    def best_action(self, belief: Sequence[Number],
                    allowed: Optional[Collection[int]] = None) -> int:
        choices = sorted(range(len(self._actions)) if allowed is None else allowed)
        if not choices:
            raise ValueError("no allowed action")
        return self._rng.choice(choices)


@dataclass(frozen=True)
class DomainSetup:
    """What the harness needs of one door domain."""
    name: str
    package: ModuleType                              # the domain's composition module
    true_domain: DomainIR
    problem: ProblemIR
    untrained_tables: Callable[[], Tables]
    literal_state: Callable[[object], State]
    backend_base: int

    def backend_seed(self, d: int, e: int) -> int:
        return self.backend_base + 10_000 * d + e

    def planner_seed(self, d: int, e: int) -> int:
        return self.backend_seed(d, e) + PLANNER_OFFSET


@functools.lru_cache(maxsize=None)
def _jam_untrained_tables() -> Tables:
    """CoopGrid-Jam-PO's true IR with every parameter value removed (prior means)."""
    domain = t5_artifacts.true_model_r2()
    untrained = dataclasses.replace(
        domain,
        model_version=ModelVersion(revision=2, label="coopgrid-jam-po-untrained"),
        parameters=tuple(dataclasses.replace(p, value=None) for p in domain.parameters))
    return compile_tables(untrained, jam_fixture.PROBLEM)


WEDGE = DomainSetup(name="wedge", package=wedge, true_domain=wedge_fixture.DOMAIN,
                    problem=wedge_fixture.PROBLEM, untrained_tables=wedge.untrained_tables,
                    literal_state=t7_evaluation.literal_state, backend_base=100_000)
JAM = DomainSetup(name="jam", package=jam, true_domain=t5_artifacts.true_model_r2(),
                  problem=jam_fixture.PROBLEM, untrained_tables=_jam_untrained_tables,
                  literal_state=t6_evaluation.literal_state, backend_base=300_000)
SETUPS = {"wedge": WEDGE, "jam": JAM}


def loop(setup: DomainSetup, d: int, e: int):
    """The assembled loop of episode e of stream d, and its belief track."""
    package = setup.package
    tables = setup.untrained_tables()
    bound = package.binding(tables)
    planner = RandomPlanner(tables, setup.planner_seed(d, e))
    services = PomdpServices(package.twin_services(), bound, planner,
                             model_version=ModelVersion(1, f"t8-explore-{setup.name}"))
    track = BeliefTrack(bound, package.MODEL.project)
    env = package.make_environment(seed=setup.backend_seed(d, e))
    built = assemble_loop(package.DOMAIN, policy=BeliefAwarePolicy(),
                          environment=env, domain=services, symbolic_track=track)
    return built, track


def record(result, track: BeliefTrack, literal_state: Callable[[object], State],
           action_name: Callable[[object], str]) -> Episode:
    """The `Episode` of a finished run: privileged states from the trace, names from the log."""
    entries = result.history.entries
    executed = [entry for entry in entries
                if entry.execution is not None and entry.selected_call is not None]
    log = track.log
    if len(executed) != len(log):
        raise RecordMismatch(f"{len(executed)} executed calls in the trace, {len(log)} "
                             f"observations in the belief log")
    transitions = []
    for i, (entry, step) in enumerate(zip(executed, log)):
        name = action_name(entry.execution.call)
        if name != step.action:
            raise RecordMismatch(f"call {i}: the trace executed {name!r}, the belief log "
                                 f"records {step.action!r}")
        transitions.append(Transition(pre=literal_state(entry.pre_state), action=name,
                                      post=literal_state(entry.execution.post_state),
                                      observation=step.observation))
    return Episode(initial=literal_state(entries[0].pre_state), transitions=tuple(transitions))


@dataclass(frozen=True)
class Run:
    """One exploration episode: the record and what the loop reported."""
    episode: Episode
    outcome: str
    faults: int
    discrepancies: int


def run(setup: DomainSetup, d: int, e: int) -> Run:
    built, track = loop(setup, d, e)
    result = built.run()
    encoder = setup.package.ENCODER
    episode = record(result, track, setup.literal_state, encoder.action_name)
    return Run(episode=episode, outcome=str(result.outcome.value),
               faults=sum(len(entry.faults) for entry in result.history.entries),
               discrepancies=len(result.discrepancies))


def episode(setup: DomainSetup, d: int, e: int) -> Episode:
    """Episode e of stream d, regenerated alone."""
    return run(setup, d, e).episode


@functools.lru_cache(maxsize=None)
def _cached_run(name: str, d: int, e: int) -> Run:
    return run(SETUPS[name], d, e)


def runs(d: int, n: int, setup: DomainSetup = WEDGE) -> Tuple[Run, ...]:
    """The first n runs of stream d, each cached per process."""
    return tuple(_cached_run(setup.name, d, e) for e in range(n))


def stream(d: int, n: int, setup: DomainSetup = WEDGE) -> Tuple[Episode, ...]:
    """Dataset d at N = n: the first n episodes of stream d."""
    return tuple(r.episode for r in runs(d, n, setup))
