# MAAOS — Claude Code Project Instructions

## Project status

MAAOS Symbolic-Twin BoxPush V1 implementation phases **P0-P4 are complete**
and frozen.

The behavior-preserving architectural refactor **R0-R6 is complete and
audited PASS** (2026-09-05). The refactor program is closed.

The repository is in **maintenance**:

- completed P0-P4 behavior remains the regression baseline;
- completed R0-R6 architecture remains the supported architecture;
- do not reopen or reimplement an R-phase unless explicitly requested to fix
  a discovered regression against its recorded acceptance criteria;
- the next substantive architectural validation comes from a real next domain
  (owner inputs in `docs/refactor/NEXT_DOMAIN.md`), not from speculative
  abstraction work.

Do not confuse these names:

- `P0-P4` = the completed/frozen Symbolic-Twin V1 implementation milestone.
- `R0-R6` = the completed refactoring phases from the supervisor/Codex review.
- Future product/research phases such as `P5+` remain out of scope unless the
  project owner explicitly requests them.

Refactor status and final audit record:

`docs/refactor/REFACTOR_STATUS.md`
`docs/refactor/REFACTORING_IMPLEMENTATION.md`

Architectural authority (the completed R0-R6 objective):

`docs/supervisor/MAAOS_code_review_and_refactoring_report.md`

## Active implementation

The supported Symbolic-Twin V1 runtime is the code under:

- `shared/`
- `domain/`
- `symbolic/`
- `nl/`
- `runtime/`
- `app/` — composition root; `app.box_push_v1.build_loop` assembles the BoxPush
  environment, tracks, comparator, equivalence, recovery provider and policy over
  the domain-agnostic `runtime/`. With the `domains/` composition packages (below), the
  only place that may import both `runtime/` and `domain/`
- `functional_layer/custom_env/box_push/env/box_push_v1_adapter.py`
- `functional_layer/custom_env/box_push/env/box_push_v1_run.py`
- `functional_layer/custom_env/box_push/env/box_push_v1_nl_live.py` — the opt-in
  live NL seam (`--nl live`), the only dspy binding

The domain kit (post-R6 maintenance program DK0-DK5, 2026-09-19; ADR
`docs/decisions/DK1_DOMAIN_PACKAGE.md`, record
`docs/domains/DOMAIN_KIT_IMPLEMENTATION.md`) adds, without changing any of the above:

- `kit/` — defaults for domain authors, extracted from BoxPush ∩ the R5 probe
  (`EnvironmentBase`, `DerivedDomainServices`, `ProjectionTrack`, `bfs_plan`,
  `DefaultProposalComparator`, keys); imports only `shared`; never imported by `runtime/`
- `app/domain_package.py` (the `DomainPackage` declaration record), `app/assembly.py`
  (`assemble_loop`, `build_loop` generalized), `app/validation.py` (`validate-domain`)
- `domains/` — one package per domain (`domains/box_push/` is a thin declaration over the
  frozen modules; `domains/registry.py` is the hand-edited static registry); a composition
  package for the import guard with per-module roles (only `__init__.py` reaches
  `app`/`runtime`; `environment.py` is the only backend door)
- `maaos/` — `python -m maaos create-domain | validate-domain | list-domains`

Adding a domain: `docs/domains/ADDING_A_DOMAIN.md` (the author needs nothing else).
The second-domain proof is `tests/fixture_lamp/`.

The active BoxPush V1 runner is:

```bash
cd functional_layer/custom_env/box_push/env
python box_push_v1_run.py
```

Symbolic-primary demo:

```bash
cd functional_layer/custom_env/box_push/env
python box_push_v1_run.py --policy symbolic_primary
```

Live local-LM execution is opt-in only:

```bash
cd functional_layer/custom_env/box_push/env
python box_push_v1_run.py --nl live
```

Default offline regression suite:

```bash
python -B -m unittest discover -s tests -t .
```

Do not hard-code a permanent expected test count. The live count is pinned in
`docs/refactor/REFACTOR_STATUS.md` and checked mechanically by the suite.

## Authority and source of truth

Use this precedence when reasoning about the codebase:

1. Existing authoritative backend/environment implementation establishes
   realized low-level physical execution behavior.
2. `docs/decisions/P0_V1_DECISIONS.md` defines frozen V1 semantic decisions.
3. `docs/supervisor/SUPERVISOR_P0_P4_CONTRACT.md` defines the accepted P0-P4
   Symbolic-Twin V1 behavior and architectural invariants.
4. `docs/supervisor/MAAOS_code_review_and_refactoring_report.md` defines the
   completed R0-R6 architectural objective and remains the architectural
   authority.
5. Existing tests, acceptance traces, and implementation documentation
   characterize the accepted implementation and provide regression evidence.

The R0-R6 report changed internal composition, interfaces, dependency
direction, and lifecycle organization. It does **not** silently override frozen
V1 behavior, and neither may any later maintenance change.

If a requested change conflicts materially with a frozen V1 semantic decision
or with the audited R0-R6 architecture, stop and explain the conflict rather
than changing the frozen behavior.

Never invent domain behavior when code/specification does not establish it.

## Central architectural rule

Generalize mechanisms and extension points from concrete requirements;
generalize domain semantics only when a real domain requires them.

Extend the delivered architecture incrementally; do not rewrite it.

Keep state/action/result types typed and domain-owned. Do not replace them with
a universal `dict[str, Any]` framework.

Do not implement speculative future machinery merely to make the architecture
look general.

## Permanent V1 invariants

These must remain true at all times:

- The backend remains the sole authority for physical execution success.
- The symbolic model remains deliberately optimistic.
- Do not add backend BFS, reachability, collision feasibility, hidden rollout,
  or another procedural environment oracle to symbolic applicability/planning.
- A symbolically applicable grounded skill may fail in the backend, and that
  failure remains visible as typed evidence.
- `ExecutionDiscrepancy`, `TrackDivergence`, and `InfrastructureFault` remain
  separate typed evidence channels.
- A current-cycle infrastructure fault follows the established fail-closed
  routing and must not be turned into a normal competing proposal.
- Recovery calls pass through the same validation and execution path as normal
  selected calls.
- The executor remains policy-independent.
- Default tests remain deterministic and offline.
- Live LM/Ollama/DSPy execution remains opt-in.
- Do not weaken or delete existing tests merely to make a change pass.
- Preserve existing CLI/import/serialized-trace compatibility where practical;
  adapt around incompatibilities rather than silently changing external
  formats.

## Maintenance discipline

Normal work is regression protection, consistency checking, and documentation
that describes actual behavior. After each coherent behavior-sensitive change:

```bash
python -B -m unittest discover -s tests -t .
```

Also run the static gates used by CI (`ruff check shared runtime app kit domains maaos pomdp`,
`mypy`) when touching `shared/`, `runtime/`, `app/`, `kit/`, `domains/`, `maaos/` or `pomdp/`, and
`python -m maaos validate-domain box_push` when touching the kit or the validator.

## R-phase discipline (only when a phase is explicitly reopened)

`/refactor-phase Rn` remains available, but it is not the normal workflow.
Use it only when the project owner explicitly asks to fix a discovered
regression against a recorded R-phase acceptance criterion. Then implement
exactly **one refactor phase at a time**.

Before editing for a reopened phase:

1. Read the exact phase in
   `docs/supervisor/MAAOS_code_review_and_refactoring_report.md`.
2. Read `docs/decisions/P0_V1_DECISIONS.md`.
3. Read `docs/supervisor/SUPERVISOR_P0_P4_CONTRACT.md`.
4. Read the applicable `.claude/rules/`.
5. Inspect the current implementation and relevant tests.
6. Check git status and preserve unrelated user changes.

Do not implement acceptance criteria belonging only to later R-phases unless
the current phase explicitly requires a prerequisite.

Known architectural debt scheduled for a later R-phase is `DEFERRED`, not a
reason to expand the current phase.

After each coherent behavior-sensitive change:

```bash
python -B -m unittest discover -s tests -t .
```

Also run focused tests/static checks required by the reopened phase.

At phase completion report:

- files changed;
- tests added/changed;
- commands run;
- full/focused results;
- behavior differences, if any;
- remaining known debt and which later R-phase owns it;
- whether the reopened phase acceptance criteria are satisfied.

## Supported architecture

The architecture delivered by R0-R6 is:

```text
concrete BoxPush/domain implementations
            |
            v
    narrow shared contracts
            |
            v
       runtime core
            |
            v
authoritative environment/backend
```

The generic runtime must not interpret BoxPush vocabulary such as agent, box,
zone, or geometry semantics.

Variable components are injected through narrow typed contracts under
`shared/contracts/`: environment, tracks, comparator, recovery provider,
policy, and domain services. Composition happens in `app/`.

Policies decide; they do not execute the backend.

Comparators report evidence; they do not select or execute actions.

Track proposal, recovery proposal, and orchestration authority are distinct
concepts.

When a policy requests both proposals, the loop performs the comparison
before the final policy decision (R3). Preserve this lifecycle.

## Out of scope

Unless explicitly requested as a new domain requirement, do not implement
(the one standing exception is the approved thesis POMDP extension, scoped in
`.claude/rules/v1-scope.md` "Thesis exception" and the section "Thesis work" below):

- belief reconciliation;
- probabilistic/stochastic transitions;
- calibrated uncertainty machinery;
- partial-observation production semantics;
- temporal reasoning/duration models;
- asynchronous/concurrent executive track execution;
- VLM/rendered-image input;
- dynamic third-party plugin discovery for the runtime;
- speculative universal abstractions for future domains.

The test-only synthetic probe domain under `tests/` (R5) is allowed because
it validates architectural substitutability; it is not production semantic
functionality. When a real next domain is chosen, extend contracts from its
concrete requirements and tests, not in anticipation of them.

## Legacy code

`legacy/` (`middleware_layer/`, `model_layer/`, `utils/`, `ui/`) and the pre-V1
runners under `functional_layer/` are research/reference material, not
alternative supported Symbolic-Twin runtimes. The trees keep their import
names and run with `legacy/` on `sys.path` (the legacy runners mount it
themselves; `cd legacy && python -m model_layer.agent` for the in-tree demos).

Do not use legacy structure as architectural precedent.

The recorded post-R6 relocation under `legacy/` was completed 2026-09-18
(`docs/refactor/REFACTORING_IMPLEMENTATION.md`, `.claude/rules/legacy-packages.md`).
Do not move or delete the legacy tree again without an explicit owner request.

## Documentation

Documentation must describe actual implemented behavior.

Keep the supervisor's refactoring report unchanged as a source artifact.

Do not rewrite the historical
`docs/implementation/P0_P4_IMPLEMENTATION.md` as if R0-R6 were part of the
original P0-P4 implementation. R0-R6 work, and any later regression fix to
it, is recorded in:

`docs/refactor/REFACTORING_IMPLEMENTATION.md`

## Thesis work (POMDP extension)

Supervisor approval was recorded by the project owner on 2026-11-07 (scope, the 22-week
timeline, unfreezing `shared/skill_ir.py` and the runtime seams for the new domains, the
partially observable domains as the real next domain in `docs/refactor/NEXT_DOMAIN.md`).

- Original source of the claims and metrics:
  `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx` (the
  sections a phase's claim cites are read before the phase is planned and before any code;
  the plan's sentences summarize it)
- Plan: `docs/thesis/pomdp-plan-time-estimate.md`
- Design: `docs/thesis/pomdp-julia-dspy-plan.md`
- Fixed decisions: `docs/thesis/HANDOFF.md` (do not reopen without the owner)
- Running record, every phase and its gate: `docs/thesis/THESIS_IMPLEMENTATION.md`
- ADRs: `docs/decisions/T*_*.md`
- Scope of what the thesis may change: `.claude/rules/v1-scope.md` "Thesis exception"

Read these before any thesis task. The thesis works in **new** packages (`pomdp/`, `julia/`,
`domains/cooperative_grid_po/`, `domains/cooperative_grid_wedge_po/`, `domains/box_push_po_lite/`)
plus the in-place extension of `shared/skill_ir.py`. The standing gate is byte-identity of V1:
the golden domain digest,
both demo transcripts, the acceptance traces and the PDDL artifacts must not change, and the
default suite stays offline (no Julia, no Ollama). One phase per turn; each phase ends with
a dated summary in the running record and a stop for owner approval.

Model generation (phase T9, ADR `docs/decisions/T9_GENERATION.md`): the deterministic core is
`pomdp/generation.py` and imports no LLM library; the generator's opt-in DSPy binding is
`tests/t9_live.py` (`MAAOS_LIVE_LM=1`), outside the guarded packages. It is not part of the V1
runtime, whose only dspy binding stays the live NL seam.

Model repair (phase T10, ADR `docs/decisions/T10_REPAIR.md`): the deterministic core is
`pomdp/repair.py` and imports no LLM library; its opt-in DSPy module `ModelHypothesisGenerator`
lives in the same binding file `tests/t9_live.py`.

Structure learning (phase T11, ADR `docs/decisions/T11_STRUCTURE_LEARNING.md`): the
deterministic core is `pomdp/structure.py` (the edge set of a model, its scores, the selection
among candidate models) and imports no LLM library; the runs reuse the repair loop and its
binding unchanged. `domains/box_push_po_lite/` is not built in the thesis (project owner,
2026-12-20: the plan's fallback applies; CoopGrid-Wedge-PO is the test domain).

Model-learning programme (project owner, 2026-12-20: for model learning and model maintenance
the target is the supervisor's v5 document; roadmap T12 to T20 in
`docs/thesis/DBN_LEARNING_ROADMAP.md`, review in `docs/thesis/SUPERVISOR_ALIGNMENT_REVIEW.md`).
Canonical DBN and patches (phase T12, ADR `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`,
accepted 2026-12-21): `pomdp/graph.py` (the canonical graph, a function of the IR alone),
`pomdp/patch.py` (typed graph patches on the written document, their inverses, the patch log
and the lineage of identities) and `pomdp/bundle.py` (the digests, the bundle check, the
derived applicability and nominal successor). They import no LLM library and none of `kit`,
`runtime`, `app` or a domain package. `shared/skill_ir.py` gains the optional `depends_on` of
a declared skill. No T13 work starts before the owner has reviewed T12's acceptance results.

## Primary manual workflows

Normal maintenance workflows:

- `/v1-regression`
- `/consistency-check all` (or `v1` / `refactor`)
- `/run-v1`
- `/add-domain new <name>` | `validate <name>` | `review <name>` — the domain workflow
- `/domain-kit-phase fix` — a recorded regression fix to the domain kit under its gates
- `/refactor-audit` only when a re-audit is actually needed

Available but not the normal next workflow:

- `/refactor-phase Rn` — only for an explicitly requested regression fix to a
  recorded phase
- `/refactor-doc` — only after such a fix, to update the refactor record

The old P0-P4 implementation workflows are retired.
