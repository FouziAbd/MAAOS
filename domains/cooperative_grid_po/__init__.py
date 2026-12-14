"""Domain `cooperative_grid_po` — the declaration (COMPOSITION role).

CoopGrid-Jam-PO, the thesis's first partially observable, stochastic domain (ADR T1 decision 7;
`docs/thesis/THESIS_IMPLEMENTATION.md`, phases T5-T6). The door starts jammed with probability
1/2, the joint pull slips, shaking frees a jam only sometimes, and the shaking agent hears a
noisy rattle.

Since T6 (ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`) the declared runtime is the POMDP one:

    symbolic track  `pomdp.BeliefTrack` — the observable projection plus an exact belief over the
                    compiled true-model tables, updated from `env.observe()` only
    services        `pomdp.PomdpServices` — plans with the committed NativeSARSOP alpha-vector
                    policy over the belief, delegates grounding/applicability/prediction to the
                    twin, and monitors observations by their probability under the model

The model is the committed TRUE model (`artifacts/`), the reference upper bound of the thesis
experiments until weeks 6-8 supply a generated, fitted model (owner decision, 2026-12-14). Use it
with the belief-aware policy, which a composition injects:

    assemble_loop(DOMAIN, policy=BeliefAwarePolicy())

The deterministic twin of T5 (`ProjectionTrack` + `kit.bfs_plan`) stays the baseline:

    assemble_loop(DOMAIN, domain=twin_services(), symbolic_track=twin_track(), config=...)

and `pomdp_services("qmdp")` plans with the MDP relaxation's alpha vectors on the belief (QMDP).
Artifacts are read lazily, on the first factory call.

This is the one module of the package that may import `app`, `pomdp` and the sibling
`environment`.
"""
from __future__ import annotations

import functools
import json
import pathlib
from typing import Any, Dict, Literal

from app.domain_package import DomainExamples, DomainPackage
from kit import DefaultProposalComparator, DerivedDomainServices, ProjectionTrack
from pomdp import AlphaVectorPolicy, BeliefState, BeliefTrack, PomdpServices, TableBinding, Tables
from shared.contracts import AdvisoryProposal
from shared.discrepancy import ExecutionDiscrepancy
from shared.skill_ir import DomainIR

from .environment import make_environment
from .model import MODEL, SymbolicState
from .observation import ENCODER
from .types import DOOR, HANDLE_LEFT, Call, Observation, Op, State, Task

ARTIFACTS = pathlib.Path(__file__).resolve().parent / "artifacts"

TASKS = {
    "reach_goal": Task(task_id="reach_goal",
                       description="Open the heavy door together, then both reach the goal room."),
}

EXAMPLES = DomainExamples(
    ungrounded_call=Call(Op.ENTER, "C", DOOR),                              # no agent C
    inapplicable_call=Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B"),    # nobody holds a handle
)


def recover(discrepancy: ExecutionDiscrepancy[Call]) -> tuple[Call, ...]:
    """After `CooperateOpen` has failed repeatedly, advise its handle_left agent to shake the
    door. Advice only: it passes the same gates and executor as any call. (The twin baseline's
    hand-written heuristic; the POMDP planner chooses to shake by itself.)"""
    failed = discrepancy.call
    if failed.op is Op.COOPERATE_OPEN:
        return (Call(Op.CLEAR_JAM, failed.agent, failed.target, place=HANDLE_LEFT),)
    return ()


# ── the committed true model and its solved policies (read lazily) ─────────────────────────
@functools.lru_cache(maxsize=None)
def _artifact(name: str) -> Dict[str, Any]:
    data: Dict[str, Any] = json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
    return data


@functools.lru_cache(maxsize=None)
def true_model() -> DomainIR:
    """The true-model IR (r2) the tables were compiled from."""
    return DomainIR.from_canonical(_artifact("true_model.json")["domain"])


@functools.lru_cache(maxsize=None)
def true_tables() -> Tables:
    return Tables.from_json(_artifact("tables.json"))


@functools.lru_cache(maxsize=None)
def solved_policy(name: Literal["pomdp", "qmdp"]) -> AlphaVectorPolicy:
    """The NativeSARSOP policy of the POMDP, or of its MDP relaxation (QMDP when applied to a
    belief), each checked against the tables it was solved from."""
    if name == "pomdp":
        policy = AlphaVectorPolicy.from_json(_artifact("pomdp_policy.json"))
        policy.check(true_tables())
    elif name == "qmdp":
        policy = AlphaVectorPolicy.from_json(_artifact("mdp_policy.json"))
        policy.check(Tables.from_json(_artifact("mdp_tables.json")))
    else:
        raise ValueError(f"no solved policy named {name!r}; known: 'pomdp', 'qmdp'")
    return policy


def binding(tables: Tables | None = None) -> TableBinding[Call, Observation]:
    """The domain's encoder bound to `tables` (default: the true model's)."""
    return TableBinding(true_tables() if tables is None else tables, ENCODER,
                        [channel.name for channel in true_model().observation_channels])


# ── components ────────────────────────────────────────────────────────────────────────────
def twin_services() -> DerivedDomainServices[State, SymbolicState, Call]:
    """The T5 twin: the nominal relaxation of the true model, planned by `kit.bfs_plan`."""
    return DerivedDomainServices(MODEL)


def twin_track() -> ProjectionTrack[State, SymbolicState]:
    return ProjectionTrack(MODEL.project)


def belief_track() -> BeliefTrack[State, SymbolicState, Call, Observation]:
    return BeliefTrack(binding(), MODEL.project)


def pomdp_services(planner: Literal["pomdp", "qmdp"] = "pomdp", *, low_likelihood: float = 0.0
                   ) -> PomdpServices[State, SymbolicState, Call, Observation]:
    return PomdpServices(twin_services(), binding(), solved_policy(planner),
                         model_version=true_model().model_version, low_likelihood=low_likelihood)


DOMAIN: DomainPackage[State, BeliefState[SymbolicState], Call, Task, AdvisoryProposal] = DomainPackage(
    name="cooperative_grid_po",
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

__all__ = ["ARTIFACTS", "DOMAIN", "EXAMPLES", "TASKS", "belief_track", "binding",
           "pomdp_services", "recover", "solved_policy", "true_model", "true_tables",
           "twin_services", "twin_track"]
