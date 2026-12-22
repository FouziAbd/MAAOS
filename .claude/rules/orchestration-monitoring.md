---
paths:
  - "runtime/**/*"
  - "app/**/*"
  - "shared/**/*fault*"
  - "shared/**/*divergence*"
  - "shared/**/*report*"
  - "shared/**/*trace*"
  - "tests/**/*orchestrat*"
  - "tests/**/*runtime*"
---

# Orchestration, Monitoring, and Runtime Rules

Keep policy, runtime progression, execution, monitoring, and evidence channels
separate.

## Permanent responsibilities

The policy/orchestrator decides. It does not directly call the backend or
advance physical time.

The executor/backend path performs validated physical execution and remains
policy-independent.

The loop owns runtime progression, synchronization, step budget,
current-cycle fault routing, failure history, and trace/history assembly.

Preserve the three distinct evidence channels:

- `ExecutionDiscrepancy`: symbolic prediction/model vs authoritative execution;
- `TrackDivergence`: NL vs symbolic proposal/representation evidence;
- `InfrastructureFault`: runtime/interface/backend/protocol failure.

Do not convert one channel into another merely to simplify control flow.

A newly raised current-cycle infrastructure fault follows the existing
fail-closed short-circuit behavior.

Repeated-failure bookkeeping must not become a hidden symbolic feasibility
predicate.

## Delivered by R2-R4

R2, R3 and R4 delivered these; preserve them:

- R2: policy strategies and policy input requirements are extracted;
- R3: comparison happens before the final decision for policies that request
  both tracks;
- R4: the generic runtime holds no BoxPush/concrete-track knowledge, and
  composition/injection happens at application level.

Coupling of that kind that reappears in the generic runtime is a regression,
not scheduled debt.

Policies must remain pure transformations of immutable context into typed
decisions. Illegal decision states stay unrepresentable through the typed
decision variants (`shared/contracts/policy.py`).

## Thesis seams

A runtime seam for a thesis domain (a belief-holding track, the observation path, the
belief-aware policy; later the closure path of roadmap T15) is opt-in: no V1 domain takes it,
and the V1 demos and traces stay byte-identical. A new seam needs the accepted ADR of its phase
to name it (`v1-scope.md`, envelope line 6). It keeps everything above: the policy decides and
does not execute, the three evidence channels stay separate, and a model revision is never
applied from inside the executor.
