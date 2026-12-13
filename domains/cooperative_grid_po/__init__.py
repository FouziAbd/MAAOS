"""Domain `cooperative_grid_po` — the declaration (COMPOSITION role).

CoopGrid-Jam-PO, the thesis's first partially observable, stochastic domain (ADR T1 decision 7;
`docs/thesis/THESIS_IMPLEMENTATION.md` phase T5). The door starts jammed with probability 1/2,
the joint pull slips, shaking frees a jam only sometimes, and the shaking agent hears a noisy
rattle. The true-model IR and its solved tables and policies are committed under `artifacts/`
and replayed by the tests; in this phase the runtime still plans with the optimistic twin
(`ProjectionTrack` + `kit.bfs_plan`) — the belief track and the POMDP planner seam come in
weeks 4-5.

This is the one module of the package that may import `app` and the sibling `environment`.
"""
from __future__ import annotations

from app.domain_package import DomainExamples, DomainPackage
from kit import DefaultProposalComparator, DerivedDomainServices, ProjectionTrack
from shared.contracts import AdvisoryProposal
from shared.discrepancy import ExecutionDiscrepancy

from .environment import make_environment
from .model import MODEL, SymbolicState
from .types import DOOR, HANDLE_LEFT, Call, Op, State, Task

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
    door. Advice only: it passes the same gates and executor as any call."""
    failed = discrepancy.call
    if failed.op is Op.COOPERATE_OPEN:
        return (Call(Op.CLEAR_JAM, failed.agent, failed.target, place=HANDLE_LEFT),)
    return ()


DOMAIN: DomainPackage[State, SymbolicState, Call, Task, AdvisoryProposal] = DomainPackage(
    name="cooperative_grid_po",
    tasks=TASKS,
    default_task="reach_goal",
    environment=make_environment,
    services=lambda task: DerivedDomainServices(MODEL),
    symbolic_track=lambda: ProjectionTrack(MODEL.project),
    recovery_provider=recover,
    comparator=lambda: DefaultProposalComparator[Call, AdvisoryProposal](),
    reasoning_track=None,
    examples=EXAMPLES,
)

__all__ = ["DOMAIN", "EXAMPLES", "TASKS", "recover"]
