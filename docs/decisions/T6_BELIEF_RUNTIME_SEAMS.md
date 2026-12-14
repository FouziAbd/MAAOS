# ADR-T6 — Belief runtime seams: the POMDP inside the executive loop

- Status: Proposed (accepted when the T6 pull request is merged)
- Date: 2026-12-14
- Scope: thesis phase T6, weeks 4-5, gate G1 (`docs/thesis/THESIS_IMPLEMENTATION.md`). Covered by
  the "Thesis exception" (c) in `.claude/rules/v1-scope.md`: runtime seams added as opt-in paths
  that V1 domains do not take.

## Context

T5 left CoopGrid-Jam-PO running on the optimistic twin (`kit.ProjectionTrack` + `kit.bfs_plan`). On
that twin every stochastic failure the true model expects (a slipped pull, a jam that survived a
shake) is an `ExecutionDiscrepancy`, and the V1 three-strike rule turns an unlucky run into a halt
(DEBT-T5-THREE-STRIKE). HANDOFF decision 5 and the plan for weeks 4-5 ask for:

- a planner behind `DomainServices.plan`;
- a belief-holding `SymbolicTrack`;
- an optional `observe()` path;
- a likelihood-based discrepancy in the monitor;
- a belief-aware failure policy.

V1 must stay byte-identical. The R4/R5 tests wrap the services in strict proxies that fail on any
attribute outside the `DomainServices` contract, and `test_r5_probe`'s environment fails on
`observe()`. So a V1 loop must neither call `env.observe()` nor probe its services for anything new.

## Decisions

### 1. Two opt-in protocols, no change to the existing contracts

- `shared/contracts/tracks.py::ObservingTrack`:
  `record_observation(call, outcome, observation, /) -> None`.
- `shared/contracts/domain.py::ObservationMonitor`:
  `monitor_observation(pre_symbolic, call, outcome, observation, /) -> Tuple[ExecutionDiscrepancy, ...]`.

Both are `runtime_checkable` and exported from `shared.contracts`. `SymbolicTrack`, `DomainServices`,
`Prediction`, `ExecutionResult` and `TraceEntry` are unchanged. The observation type is the domain's
own (here `domains/cooperative_grid_po/types.py::Observation`); the contracts stay generic in it.

### 2. The loop: one switch, decided by the track

`runtime/loop.py::ExecutiveLoopManager.__init__` decides once:

- the path is on when the injected symbolic track is an `ObservingTrack`;
- the services are checked for `ObservationMonitor` only when the path is on, so a V1 loop never
  probes them.

On the path, after every COMPLETED attempt (the normal path and case (a)), after `sync` and
`record_outcome`, `_take_observation` calls `env.observe()` and passes the result to
`record_observation`. On the normal path the cycle's monitor is then `monitor_observation` over
that observation, in place of `monitor` over the realized result; without an `ObservationMonitor`
the V1 `monitor` still runs. The two monitors are never both called.

Fault routing, all on the completed attempt's entry, recorded like WARN-1 site 3 (the result stays
first-class; the observer and the monitor are skipped):

| Raise | Fault |
|---|---|
| `env.observe()` raises | `BACKEND_API_EXCEPTION` (an `InfrastructureFaultError` passes its typed fault through) |
| `record_observation` raises | `EXECUTOR_MONITOR_PROTOCOL_FAILURE` (same pass-through) |
| `monitor_observation` raises `ValueError` | `EXECUTOR_MONITOR_PROTOCOL_FAILURE`, the established V1 monitor wrapping |

Both new fault kinds are legal next to an `ExecutionResult` (neither is in
`PRE_EXECUTION_FAULT_KINDS`). In case (a) the observation is taken and recorded, and a fault from
it is appended to the primary fault, which stays the cycle's verdict. There is no initial
observation: the initial belief is the model's prior.

**Continue mode is refused.** The constructor raises `ValueError` when the track is an
`ObservingTrack` and `halt_on_infrastructure_fault` is false. An observing track must see every
consumed attempt. After a fault that loses one (a failed `observe()` or `record_observation`, a
mid-attempt case (c)) the track is one step behind the world, and the next cycle would report the
gap as model evidence: an infrastructure fault turned into an `ExecutionDiscrepancy`, which the
separate evidence channels forbid. With the default halt the episode ends on that fault. V1 tracks
keep continue mode.

### 3. Expected failures are evidence, not discrepancies (owner decision 2, 2026-12-14)

On the observing path a failure the model expects is a typed `ExecutionResult(FAILURE)` in the
trace plus a belief update. Only an observation with probability 0 under the model (or below an
optional threshold, default 0) is an `ExecutionDiscrepancy`, of the existing kind
`DiscrepancyKind.UNEXPECTED_OUTCOME`; its message states the probability and the model version. No
new discrepancy kind was added, and the pinned kind list is unchanged.

### 4. The generic POMDP runtime (`pomdp/`, stdlib + `shared` only)

- `pomdp/belief.py::observation_likelihood`: P(o | b, a), the normalizer of the exact update.
- `pomdp/binding.py::TableBinding`: binds compiled tables to a domain's `ObservationEncoder`
  (call ↔ action name; call, outcome and observation → observation name). It refuses tables whose
  actions do not round-trip through calls.
- `pomdp/track.py::BeliefTrack`, a `SymbolicTrack` and `ObservingTrack`. Its state is
  `BeliefState(observable, belief, refuted)`:
  - `sync` stores the twin's projection, which has no hidden content; the first sync sets b0;
  - `record_outcome` does not read the result, so the privileged post-state never enters the
    belief;
  - `record_observation` runs the exact update. An observation of probability 0, or one whose name
    is not in the tables, keeps the belief and sets `refuted`;
  - `log` keeps one `BeliefStep` per observation (action, observation, likelihood, posterior).
- `pomdp/services.py::PomdpServices`, a `DomainServices` and `ObservationMonitor`:
  - `plan` returns `PlanFound` with one call, the planner's best action among the calls the twin
    validates on the observable state (receding horizon). A refuted belief gives `NoPlan`, no
    applicable call gives `NoPlan`, and a planner `ValueError` (no alpha vector for any allowed
    action) gives `PlannerFailure`;
  - `ground`, `evaluate` and `predict` delegate to the twin on the observable state;
  - `monitor` raises `ValueError` (a mis-composition, which the loop turns into a typed fault);
  - the constructor refuses a planner whose states or actions differ from the tables'
    (`PolicyMismatch`).
- `pomdp/qmdp.py::QmdpPolicy`, the QMDP baseline: `q_values` solves the fully observable
  relaxation by value iteration on the tables (stdlib, deterministic), and `best_action` is
  argmax_a Σ_s b(s)·Q(s, a). It is **not** the alpha vectors of the solved relaxation applied to a
  belief: those are lower bounds that are tight only where the solver went, and most actions have
  none (see "Review fixes").

The belief depends only on b0, the calls, the outcomes and `env.observe()`.

### 5. The belief-aware policy is injected, not registered

`runtime/policies.py::BeliefAwarePolicy` keeps the frozen plan-head routing and changes only the
repeated-failure escape: it returns `Execute(head)`, because with a belief a repeated failure is
evidence, not a reason to stop. It halts through the planner: a refuted belief yields `NoPlan`,
which ends the episode `HALTED_NO_PLAN` with the planner's reason. It requests no NL input.

It is **not** added to `POLICY_FACTORIES` and has no `OrchestrationPolicy` member.
`tests/test_r2_policies.py` pins the registry to the two V1 names, and the V1 runner's `--policy`
choices, DK070 and the frozen config all read it. A composition injects it instead, the other route
R2 supports: `assemble_loop(DOMAIN, policy=BeliefAwarePolicy())`. This departs from the v1-scope
wording "registered next to the V1 policies"; the class sits next to them in the same module.

### 6. The declared domain (owner decision 1, 2026-12-14)

`domains/cooperative_grid_po.DOMAIN` declares `BeliefTrack` + `PomdpServices` over the committed
TRUE model (r2) and its NativeSARSOP policy. This is the reference upper bound of the thesis
experiments until weeks 6-8 supply a generated, fitted model. The T5 twin stays available as the
baseline through overrides (`twin_services()`, `twin_track()`), and `pomdp_services("qmdp")` gives
QMDP.

The environment's `_observe` now returns `public_observation(state)`: the agents' places, whether
the door is open, and the last rattle, with no field for the jam. T5 had not overridden it, so
`env.observe()` returned the full canonical state, jam included. Nothing read it before T6.

## Limits

- **Mid-attempt faults (case (c)).** No observation exists, so the belief is not updated. The
  default configuration halts on faults, and continue mode is refused at construction (decision 2).
- **V1 policies on the POMDP composition** (what `validate-domain` DK070 runs) keep their
  three-strike rule. Expected failures raise no discrepancy there, so the recovery provider has
  nothing to advise on. Measured on seeds 0-199: both V1 policies reach the goal on 198 and halt
  with `HALTED_REPEATED_FAILURE` on seeds 61 and 132, where the third failed pull meets the same
  still-jammed world key. Under `BeliefAwarePolicy` the same seeds reach the goal.
- **The trace schema is unchanged.** The observation and the belief are not in `TraceEntry`; they
  live in `BeliefTrack.log`. Adding them would change the serialized trace, which V1 pins.
  Recorded as DEBT-T6-TRACE; the cleanup is decided with the weeks 6-8 fitter, which consumes the
  logs.

## Consequences

- V1 is byte-identical: no V1 track or service implements either protocol, both demos, the golden
  digest, the acceptance traces and the PDDL artifacts are unchanged. `tests/test_t6_runtime_seams.py`
  checks that a BoxPush loop and a lamp loop never call `observe()`, that the lamp trace is
  unchanged entry by entry, and that a contract-strict service proxy is never probed.
- DEBT-T5-THREE-STRIKE is closed for the belief-aware composition. The V1 policies keep the rule as
  frozen baselines.
- Evidence: `tests/test_t6_coopgrid_pomdp.py` (gate G1) and `tests/t6_evaluation.py` (the paired
  baseline table in the running record).

## Review fixes (2026-12-14, same branch, before merge)

A code review of the first T6 commit found two defects. Both were reproduced, then fixed.

1. **A lost observation became a false refutation.** With `halt_on_infrastructure_fault=False`,
   one failed `observe()` left the belief a step behind; the next cycle reported
   `UNEXPECTED_OUTCOME` ("probability 0 under the model"), refuted the belief and ended
   `HALTED_NO_PLAN`. The first commit only documented that continue mode was unsupported. It is
   now refused at construction (decision 2). In the default mode the episode ends `FAULTED` with
   no discrepancy, as before.
2. **The baseline labelled QMDP was not QMDP.** The first commit applied the NativeSARSOP alpha
   vectors of the MDP relaxation (`mdp_policy.json`) to the belief. Its vector for the joint pull
   holds −0.40 in the jammed handle state, where Q_MDP is 1.42, and 8 of the 14 actions have no
   vector, so at P(jam) = 0.5 that baseline shook the door before the first pull. `pomdp/qmdp.py`
   now computes Q_MDP for every action. The withdrawn numbers and the corrected table are in the
   running record ("T6 review fixes").
