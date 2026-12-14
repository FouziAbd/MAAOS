"""Domain `cooperative_grid_wedge_po` — the declaration (COMPOSITION role).

CoopGrid-Wedge-PO, the thesis's second, harder door domain (phase T7; the record is
`docs/thesis/THESIS_IMPLEMENTATION.md`). The door starts jammed with probability 1/2, which is
hidden. A pull on a jammed door WEDGES it (also hidden): a wedged door frees with probability
1/10 per shake, a merely jammed one with 7/10, and a shake gives no reading. The only reading is
`Inspect`, from the hall with the door closed, right 17 times in 20. So a good policy keeps one
agent in the hall inspecting while the other shakes, and pulls only once the door reads free.

The declared runtime is the POMDP one, as in `cooperative_grid_po`:

    symbolic track  `pomdp.BeliefTrack` — the observable projection plus an exact belief over the
                    compiled true-model tables, updated from `env.observe()` only
    services        `pomdp.PomdpServices` — plans with the committed NativeSARSOP alpha-vector
                    policy over the belief, delegates grounding/applicability/prediction to the
                    twin, and monitors observations by their probability under the model

    assemble_loop(DOMAIN, policy=BeliefAwarePolicy())

The baselines. `composition(...)` returns the services AND the track of one condition, bound
to the same tables, as the keyword arguments of `assemble_loop`:

    **composition("qmdp")                         QMDP over the true tables (never inspects)
    **composition("untrained")                    the same IR with every parameter at its prior
                                                  mean (`coopgrid-wedge-po-untrained.r1`): its
                                                  own solved policy AND its own belief update
    twin_services() + twin_track()                the deterministic twin (`kit.bfs_plan`), with
                                                  `recover` under `advisory_two_track`. NOT a
                                                  blind baseline: the V1 failure counter is keyed
                                                  on the authoritative world key, which holds the
                                                  hidden jam and wedge (ADR T7, "Limits")

Artifacts are read lazily, on the first factory call. This is the one module of the package that
may import `app`, `pomdp` and the sibling `environment`.
"""
from __future__ import annotations

import functools
import json
import pathlib
from typing import Any, Dict, Literal, TypedDict

from app.domain_package import DomainExamples, DomainPackage
from kit import DefaultProposalComparator, DerivedDomainServices, ProjectionTrack
from pomdp import (
    AlphaVectorPolicy,
    BeliefPlanner,
    BeliefState,
    BeliefTrack,
    PomdpServices,
    QmdpPolicy,
    TableBinding,
    Tables,
)
from shared.contracts import AdvisoryProposal
from shared.discrepancy import ExecutionDiscrepancy
from shared.skill_ir import DomainIR
from shared.versioning import ModelVersion

from .environment import make_environment
from .model import MODEL, SymbolicState
from .observation import ENCODER
from .types import DOOR, HANDLE_LEFT, Call, Observation, Op, State, Task

ARTIFACTS = pathlib.Path(__file__).resolve().parent / "artifacts"
UNTRAINED_VERSION = ModelVersion(revision=1, label="coopgrid-wedge-po-untrained")

TASKS = {
    "reach_goal": Task(task_id="reach_goal",
                       description="Open the heavy door together, then both reach the goal room."),
}

EXAMPLES = DomainExamples(
    ungrounded_call=Call(Op.ENTER, "C", DOOR),                              # no agent C
    inapplicable_call=Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B"),    # nobody holds a handle
)


def recover(discrepancy: ExecutionDiscrepancy[Call]) -> tuple[Call, ...]:
    """After `CooperateOpen` has failed, advise its handle_left agent to shake the door. Advice
    only: it passes the same gates and executor as any call. (The twin baseline's hand-written
    advice; the POMDP planner chooses to inspect and shake by itself. WHEN the V1 loop asks for
    it is decided by its failure counter over the authoritative state, hidden facts included.)"""
    failed = discrepancy.call
    if failed.op is Op.COOPERATE_OPEN:
        return (Call(Op.CLEAR_JAM, failed.agent, failed.target, place=HANDLE_LEFT),)
    return ()


# ── the committed models and their solved policies (read lazily) ──────────────────────────
@functools.lru_cache(maxsize=None)
def _artifact(name: str) -> Dict[str, Any]:
    data: Dict[str, Any] = json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
    return data


@functools.lru_cache(maxsize=None)
def true_model() -> DomainIR:
    """The true-model IR (`coopgrid-wedge-po.r1`) the tables were compiled from."""
    return DomainIR.from_canonical(_artifact("true_model.json")["domain"])


@functools.lru_cache(maxsize=None)
def true_tables() -> Tables:
    return Tables.from_json(_artifact("tables.json"))


@functools.lru_cache(maxsize=None)
def untrained_tables() -> Tables:
    """The tables of the same IR with every parameter value removed (prior means)."""
    return Tables.from_json(_artifact("untrained_tables.json"))


@functools.lru_cache(maxsize=None)
def solved_policy() -> AlphaVectorPolicy:
    """The committed NativeSARSOP policy of the true POMDP, checked against the tables."""
    policy = AlphaVectorPolicy.from_json(_artifact("pomdp_policy.json"))
    policy.check(true_tables())
    return policy


@functools.lru_cache(maxsize=None)
def untrained_policy() -> AlphaVectorPolicy:
    """The committed NativeSARSOP policy of the untrained POMDP, checked against its tables."""
    policy = AlphaVectorPolicy.from_json(_artifact("untrained_pomdp_policy.json"))
    policy.check(untrained_tables())
    return policy


@functools.lru_cache(maxsize=None)
def qmdp_policy() -> QmdpPolicy:
    """QMDP over the true tables: Q(s, a) of the fully observable relaxation by value
    iteration, applied to the belief."""
    return QmdpPolicy.solve(true_tables())


def binding(tables: Tables | None = None) -> TableBinding[Call, Observation]:
    """The domain's encoder bound to `tables` (default: the true model's)."""
    return TableBinding(true_tables() if tables is None else tables, ENCODER,
                        [channel.name for channel in true_model().observation_channels])


# ── components ────────────────────────────────────────────────────────────────────────────
def twin_services() -> DerivedDomainServices[State, SymbolicState, Call]:
    """The twin: the nominal relaxation of the true model, planned by `kit.bfs_plan`."""
    return DerivedDomainServices(MODEL)


def twin_track() -> ProjectionTrack[State, SymbolicState]:
    return ProjectionTrack(MODEL.project)


def belief_track() -> BeliefTrack[State, SymbolicState, Call, Observation]:
    """The belief over the TRUE tables (the declared track). The untrained model's belief comes
    only together with its policy: `composition("untrained")`."""
    return BeliefTrack(binding(), MODEL.project)


def pomdp_services(planner: Literal["pomdp", "qmdp"] = "pomdp", *, low_likelihood: float = 0.0
                   ) -> PomdpServices[State, SymbolicState, Call, Observation]:
    """A planner over the TRUE tables, which is what the declared `belief_track()` updates on.
    The untrained planner is not offered here: with the declared track it would plan on the true
    model's belief, a different experiment, and nothing would report it."""
    chooser: BeliefPlanner
    if planner == "pomdp":
        chooser = solved_policy()
    elif planner == "qmdp":
        chooser = qmdp_policy()
    elif planner == "untrained":
        raise ValueError("the untrained planner needs its own belief update: use "
                         "composition('untrained'), which returns the services and the track")
    else:
        raise ValueError(f"no planner named {planner!r}; known: 'pomdp', 'qmdp'")
    return PomdpServices(twin_services(), binding(), chooser,
                         model_version=true_model().model_version, low_likelihood=low_likelihood)


class Composition(TypedDict):
    """The services and the track of ONE condition: the two `assemble_loop` overrides that must
    change together, because the policy and the belief update must read the same tables."""
    domain: PomdpServices[State, SymbolicState, Call, Observation]
    symbolic_track: BeliefTrack[State, SymbolicState, Call, Observation]


def composition(planner: Literal["pomdp", "qmdp", "untrained"] = "pomdp", *,
                low_likelihood: float = 0.0) -> Composition:
    """`assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **composition(planner))`.

    "pomdp" and "qmdp" plan and update on the true tables. "untrained" plans with the untrained
    model's own solved policy and updates the belief with the untrained tables; the two share one
    binding, so they cannot drift apart."""
    if planner == "untrained":
        bound = binding(untrained_tables())
        return Composition(
            domain=PomdpServices(twin_services(), bound, untrained_policy(),
                                 model_version=UNTRAINED_VERSION, low_likelihood=low_likelihood),
            symbolic_track=BeliefTrack(bound, MODEL.project))
    if planner not in ("pomdp", "qmdp"):
        raise ValueError(f"no planner named {planner!r}; known: 'pomdp', 'qmdp', 'untrained'")
    return Composition(domain=pomdp_services(planner, low_likelihood=low_likelihood),
                       symbolic_track=belief_track())


DOMAIN: DomainPackage[State, BeliefState[SymbolicState], Call, Task, AdvisoryProposal] = DomainPackage(
    name="cooperative_grid_wedge_po",
    tasks=TASKS,
    default_task="reach_goal",
    environment=make_environment,
    services=lambda task: pomdp_services(),
    symbolic_track=belief_track,
    recovery_provider=recover,
    comparator=lambda: DefaultProposalComparator[Call, AdvisoryProposal](),
    reasoning_track=None,
    examples=EXAMPLES,
)

__all__ = ["ARTIFACTS", "Composition", "DOMAIN", "EXAMPLES", "TASKS", "UNTRAINED_VERSION",
           "belief_track", "binding", "composition", "pomdp_services", "qmdp_policy", "recover", "solved_policy", "true_model",
           "true_tables", "twin_services", "twin_track", "untrained_policy", "untrained_tables"]
