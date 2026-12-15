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
    **composition_for(tables, planner, version)   any one model: its planner and its own belief
                                                  update, bound to the same tables (ADR T8,
                                                  decision 9); an `AlphaVectorPolicy` is checked
                                                  against the tables
    **blind_script(k)                             the blind script: walk to the handles, pull,
                                                  after a failed pull shake k times and pull
                                                  again, enter once the door is open. It never
                                                  inspects and decides only from the offered
                                                  calls and the public history (ADR T8,
                                                  decision 9)

Artifacts are read lazily, on the first factory call. This is the one module of the package that
may import `app`, `pomdp` and the sibling `environment`.
"""
from __future__ import annotations

import functools
import json
import pathlib
from typing import Any, Collection, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

from app.domain_package import DomainExamples, DomainPackage
from kit import DefaultProposalComparator, DerivedDomainServices, ProjectionTrack
from pomdp import (
    AlphaVectorPolicy,
    BeliefPlanner,
    BeliefState,
    BeliefStep,
    BeliefTrack,
    PomdpServices,
    QmdpPolicy,
    TableBinding,
    Tables,
)
from pomdp.compile import Number
from shared.contracts import AdvisoryProposal
from shared.discrepancy import ExecutionDiscrepancy
from shared.skill_ir import DomainIR
from shared.versioning import ModelVersion

from .environment import make_environment
from .model import MODEL, SymbolicState
from .observation import ENCODER
from .types import DOOR, HANDLE_LEFT, HANDLE_RIGHT, Call, Observation, Op, State, Task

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
        return (_shake_after(failed),)
    return ()


def _shake_after(pull: Call) -> Call:
    """The shake advised after the pull `pull` failed: its handle_left agent shakes the door."""
    return Call(Op.CLEAR_JAM, pull.agent, pull.target, place=HANDLE_LEFT)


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


def composition_for(tables: Tables, planner: BeliefPlanner, version: ModelVersion, *,
                    low_likelihood: float = 0.0) -> Composition:
    """`assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **composition_for(tables, planner,
    version))`: the services and the track of ONE model (ADR T8, decision 9).

    Both are bound to the same binding of `tables`, so the belief the planner reads is updated
    on the tables it was made for. An `AlphaVectorPolicy` is checked against `tables` first, so
    a policy solved from other tables is refused here (`PolicyMismatch`); any other planner
    (QMDP, a script) is checked by `PomdpServices` on its states and actions only. `version`
    labels the model in the services' results and discrepancies."""
    if isinstance(planner, AlphaVectorPolicy):
        planner.check(tables)
    bound = binding(tables)
    return Composition(
        domain=PomdpServices(twin_services(), bound, planner, model_version=version,
                             low_likelihood=low_likelihood),
        symbolic_track=BeliefTrack(bound, MODEL.project))


# ── the blind script baseline (ADR T8, decision 9) ────────────────────────────────────────
class PublicHistory:
    """The public history of one episode: the (action name, observation name) pairs of the
    belief track's log, in order. It holds the log list itself (which grows as the loop runs)
    and gives out the two names of each step only, never a step's likelihood or belief."""

    def __init__(self, log: Sequence[BeliefStep]) -> None:
        self._log = log

    def names(self) -> Tuple[Tuple[str, str], ...]:
        return tuple((step.action, step.observation) for step in self._log)


class BlindScript:
    """A `pomdp.BeliefPlanner` that ignores the belief: the blind script for `k` shakes.

    It reads two things only: the allowed action indices `PomdpServices.plan` offers (the calls
    the twin grounds and validates on the observable projection) and the ACTION names of the
    public history. In order:

    1. an `Enter` is offered (the door is open): the first offered of Enter(A), Enter(B);
    2. the pull CooperateOpen(A,door,B) is not offered (the agents are not both at their
       handles): Goto(A,handle_left) if offered, else Goto(B,handle_right);
    3. no pull executed yet: pull;
    4. the last executed pull failed — it is known to have failed because the door is still
       closed (no `Enter` is offered) — and fewer than k shakes have executed since it: shake
       (ClearJam(A,handle_left,door), the call `recover` advises after that pull);
    5. otherwise: pull again.

    It never chooses `Inspect`. It holds the tables' state and action NAMES (which
    `PomdpServices` checks), never their numbers, the environment or the authoritative state."""

    def __init__(self, k: int, states: Sequence[str], actions: Sequence[str],
                 history: PublicHistory) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"the blind script shakes k >= 1 times after a failed pull, not {k!r}")
        self.k = k
        self._states: Tuple[str, ...] = tuple(states)
        self._actions: Tuple[str, ...] = tuple(actions)
        self._index: Dict[str, int] = {name: i for i, name in enumerate(self._actions)}
        self.history = history
        self._pull = ENCODER.action_name(Call(Op.COOPERATE_OPEN, "A", DOOR, partner="B"))
        self._shake = ENCODER.action_name(_shake_after(Call(Op.COOPERATE_OPEN, "A", DOOR,
                                                            partner="B")))
        self._enters = tuple(ENCODER.action_name(Call(Op.ENTER, agent, DOOR)) for agent in "AB")
        self._walks = (ENCODER.action_name(Call(Op.GOTO, "A", HANDLE_LEFT)),
                       ENCODER.action_name(Call(Op.GOTO, "B", HANDLE_RIGHT)))
        missing = [n for n in (self._pull, self._shake, *self._enters, *self._walks)
                   if n not in self._index]
        if missing:
            raise ValueError(f"the tables have no action(s) {missing}")

    @property
    def states(self) -> Tuple[str, ...]:
        return self._states

    @property
    def actions(self) -> Tuple[str, ...]:
        return self._actions

    def best_action(self, belief: Sequence[Number],
                    allowed: Optional[Collection[int]] = None) -> int:
        """The script's call among `allowed`; `belief` is not read."""
        offered = set(range(len(self._actions)) if allowed is None else allowed)

        def first(names: Sequence[str]) -> Optional[int]:
            for name in names:
                if self._index[name] in offered:
                    return self._index[name]
            return None

        enter = first(self._enters)
        if enter is not None:
            return enter
        if self._index[self._pull] not in offered:
            walk = first(self._walks)
            if walk is None:
                raise ValueError("the script offers no call here: neither Enter, the pull nor "
                                 "the walks to the handles are allowed")
            return walk
        actions: List[str] = [action for action, _ in self.history.names()]
        if self._pull not in actions:
            return self._index[self._pull]
        last_pull = max(i for i, action in enumerate(actions) if action == self._pull)
        shakes = sum(1 for action in actions[last_pull + 1:] if action == self._shake)
        if shakes < self.k and self._index[self._shake] in offered:
            return self._index[self._shake]
        return self._index[self._pull]


def blind_script(k: int, *, low_likelihood: float = 0.0) -> Composition:
    """`assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **blind_script(k))`: the blind script
    with `k` shakes after a failed pull, through the same loop as every other condition.

    The track updates its belief on the TRUE tables (the backend never refutes them) and the
    services monitor observations under the true model, as in `composition("pomdp")`; the
    script reads neither. One composition per loop: the script reads its own track's log."""
    tables = true_tables()
    bound = binding(tables)
    track: BeliefTrack[State, SymbolicState, Call, Observation] = BeliefTrack(bound, MODEL.project)
    script = BlindScript(k, tables.states, tables.actions, PublicHistory(track.log))
    return Composition(
        domain=PomdpServices(twin_services(), bound, script,
                             model_version=true_model().model_version,
                             low_likelihood=low_likelihood),
        symbolic_track=track)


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

__all__ = ["ARTIFACTS", "BlindScript", "Composition", "DOMAIN", "EXAMPLES", "PublicHistory", "TASKS",
           "UNTRAINED_VERSION", "belief_track", "binding", "blind_script", "composition",
           "composition_for", "pomdp_services", "qmdp_policy", "recover", "solved_policy", "true_model",
           "true_tables", "twin_services", "twin_track", "untrained_policy", "untrained_tables"]
