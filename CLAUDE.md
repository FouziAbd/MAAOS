# MAAOS — Claude Code Project Instructions

## Project status

The repository holds work of five standings. Know which one a file belongs to before
changing it.

| Standing | What | Rule |
|---|---|---|
| **Frozen reference** | Symbolic-Twin BoxPush V1, phases **P0-P4**: `domain/`, `symbolic/`, `nl/`, `domains/box_push/`, `domains/cooperative_grid/`, the V1 runner and the backends under `functional_layer/`, both demos, the acceptance traces, the PDDL artifacts | The regression baseline. No change without an explicit owner request (`.claude/hooks/frozen_paths.txt`) |
| **Supported architecture** | Refactor **R0-R6** (audited PASS 2026-09-05) and the domain kit **DK0-DK5**: `shared/`, `runtime/`, `app/`, `kit/`, `domains/registry.py`, `maaos/` | Maintenance. Extended only by an opt-in seam an accepted ADR names |
| **Delivered research** | Thesis phases **T0-T15** and **T16A**, a planning part of T16, at the profile Minimum: `pomdp/`, `julia/`, the thesis domain packages, their harnesses, `docs/thesis/results/` | Results, gates and verdicts never change. Code changes only for a blocking correctness defect or a need the current phase has shown |
| **Active research** | T16A-Q1, a post hoc census on the stored evidence of T15 final: the family status of the structure after the first adopted change against the horizon, in the four historical arms (ADR `docs/decisions/T16A_Q1_FIRST_ADOPTION.md`, design accepted 2027-01-02; gate G-16A-Q1). T16A, a diagnosis on the stored evidence of T14 and T15, was accepted on 2027-01-02 at the profile Minimum (ADR `docs/decisions/T16A_REPAIR_DIAGNOSIS.md`); its broader question, whether a learner should stop, continue on all data or continue on fresh data, stays open, and T16A-Q1 does not answer it. The next part or phase starts with the owner's decision | One phase at a time, under its accepted ADR. The purpose is the scientific result, not more infrastructure |
| **Future work** | T16 (beyond T16A) to T20; the supervisor's P7; the extension packages X1-X11 | On the roadmap; none removed, none started without the owner's decision |

The rules behind the last three rows are in `.claude/rules/v1-scope.md` ("Thesis exception").

The development target is at least T17, subject to feasibility, the results and the
supervisor's agreement; no phase is a predetermined end point (project owner, 2026-12-24). The
roadmap stays complete either way.

The state of each thesis phase is in the phase table of
`docs/thesis/THESIS_IMPLEMENTATION.md`. No phase starts without the owner's go-ahead.

Do not confuse these names:

- `P0-P4` = the completed/frozen Symbolic-Twin V1 implementation milestone.
- `R0-R6` = the completed refactoring phases from the supervisor/Codex review.
- `DK0-DK5` = the completed domain-kit program.
- `T0-T20` = the thesis phases. The supervisor's document numbers its own phases P0 to P9;
  the thesis covers slices of its P5, P6, P8 and P9. Those are not phases of this repository.

Refactor status and final audit record: `docs/refactor/REFACTOR_STATUS.md`,
`docs/refactor/REFACTORING_IMPLEMENTATION.md`.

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

## Authority and source of truth

Different questions have different authorities (`.claude/rules/supervisor-contract.md`):

| Question | Authority |
|---|---|
| What physical execution really does | the existing backend/environment implementation |
| The frozen V1 semantics | `docs/decisions/P0_V1_DECISIONS.md`, then `docs/supervisor/SUPERVISOR_P0_P4_CONTRACT.md` |
| The architecture of the supported runtime | `docs/supervisor/MAAOS_code_review_and_refactoring_report.md` (the completed R0-R6 objective) |
| The research architecture: model representation, canonical DBN, patches, model learning, model maintenance, closure | `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx` |
| What a thesis phase may change and must show | its accepted ADR, `docs/decisions/T<n>_*.md` |
| What was built and measured | the tests, the acceptance traces, the committed results and the running records |

No authority silently overrides another: the R0-R6 report did not change frozen V1 behavior,
and the v5 document is the target of the research without changing V1.

If a requested change conflicts materially with a frozen V1 semantic decision, with the
audited R0-R6 architecture or with an accepted ADR, stop and explain the conflict rather than
changing the frozen behavior.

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

## Verification

Each check has one moment. Run it then, once, and report what ran; a skipped check is stated
as skipped, never as passed. The focused gate, the two checkpoints and CI are each mandatory:
the cadence removes repetition, not a check.

- **While working:** the test modules of the code being changed.
- **Before a commit:** `bash .claude/skills/thesis-gates/gates.sh --focused <test modules>`:
  the guard tests (the backend-import guard, the golden domain digest, the V1 acceptance
  scenario, the PDDL artifacts, the suite-count pin, the CI and document pins), the named
  modules, `ruff check shared runtime app kit domains maaos pomdp`, `mypy`, both V1 demos
  byte for byte, `python -m maaos validate-domain` for every registered domain, and the
  frozen paths. That is the whole V1 byte-identity gate, in seconds.
- **At an integration checkpoint:** the full gates, `bash .claude/skills/thesis-gates/gates.sh`
  (the offline suite alone takes about ten minutes). There are two checkpoints, and this is
  the one definition of them: (1) before the commit of a change to shared code, that is
  `shared/`, `runtime/`, `app/`, `kit/`, `domains/`, `maaos/`, a frozen path, or a `pomdp/`
  module of an earlier phase (an added export line aside); (2) once on the final tree of a
  branch, before its pull request is opened. A full run is not repeated on the same commit,
  nor because documents alone were committed after it (the running record, an ADR, the
  roadmap, instruction text): that commit gets `gates.sh --no-suite`, whose guard tests hold
  the document, count and CI pins, or `--focused` with a test module that reads the changed
  document. A result file, an artifact or a test is not a document here.
- **CI** runs the suite, ruff and mypy in a clean locked environment on every pull request to
  `main` and on `main`.

Work on the frozen reference or on the supported architecture (an R-phase fix, a kit fix, a
new domain) changes shared code at every step, which is why its skills ask for the full suite
after each coherent change. That is checkpoint (1), not a second rule.

The default offline regression suite:

```bash
python -B -m unittest discover -s tests -t .
```

Do not hard-code a permanent expected test count. The live count is pinned in
`docs/refactor/REFACTOR_STATUS.md` and checked mechanically by the suite; it moves in the same
change as the tests.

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

For the V1 runtime and for maintenance, unless the project owner requests it as a
requirement of a real domain:

- belief reconciliation;
- probabilistic/stochastic transitions;
- calibrated uncertainty machinery;
- partial-observation production semantics;
- temporal reasoning/duration models;
- asynchronous/concurrent executive track execution;
- VLM/rendered-image input;
- dynamic third-party plugin discovery for the runtime;
- speculative universal abstractions for future domains.

The one standing exception is the thesis work, and only through an accepted ADR
(`.claude/rules/v1-scope.md`, "Thesis exception"). Temporal models, concurrent execution and
VLM input stay out of scope for the thesis as well until the owner records otherwise, with the
supervisor's decision where the roadmap's conflict table names the supervisor.

The test-only synthetic probe domain under `tests/` (R5) is allowed because
it validates architectural substitutability; it is not production semantic
functionality. Extend contracts from the concrete requirements and tests of a real domain,
not in anticipation of them.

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

Documentation must describe actual implemented behavior (`.claude/rules/documentation.md`).

Keep the supervisor's documents unchanged as source artifacts.

Do not rewrite the historical `docs/implementation/P0_P4_IMPLEMENTATION.md` as if R0-R6
were part of the original P0-P4 implementation. R0-R6 work, and any later regression fix to
it, is recorded in `docs/refactor/REFACTORING_IMPLEMENTATION.md`.

The repository is public. Literature reviews and research notes go to the private thesis
repository; no key, token or personal detail is written anywhere. Commits and pull requests
carry no attribution line.

## Thesis work (model learning and model maintenance)

Supervisor approval of the thesis was recorded by the project owner on 2026-11-07. Since
2026-12-20 the target for model learning and model maintenance is the supervisor's v5
document, and the order of work is the roadmap T12 to T20.

**Read before a thesis task.**

- The cited sections of the supervisor's v5 document (the source; the plans summarize it).
- The roadmap, its conflict table and the questions for the supervisor:
  `docs/thesis/DBN_LEARNING_ROADMAP.md`; the review behind it:
  `docs/thesis/SUPERVISOR_ALIGNMENT_REVIEW.md`.
- Fixed decisions: `docs/thesis/HANDOFF.md` (do not reopen without the owner).
- The running record of every phase, gate and owner decision:
  `docs/thesis/THESIS_IMPLEMENTATION.md` (by section, never whole).
- The ADRs: `docs/decisions/T*_*.md`. The thesis plan and its claims:
  `docs/thesis/pomdp-plan-time-estimate.md`; the design: `docs/thesis/pomdp-julia-dspy-plan.md`.

**Four approvals.** They are different decisions of the project owner, and none implies
another.

| Approval | Given when | Allows | Does not |
|---|---|---|---|
| Roadmap | the owner accepts an order of phases (T12-T20: 2026-12-20) | planning a phase | allow any code or test |
| Design | the owner accepts the phase's ADR, which is put to the owner as the plan of the phase | implementing that phase inside the ADR's Scope; it fixes the gate | allow anything the Scope does not name, or the next phase |
| Implementation acceptance | the owner reviews the phase's dated summary and its measured gate | planning the next phase, once the owner says so | change a verdict: a missed gate stays missed |
| Merge | the owner merges the pull request | the code to be on `main` | mean that a gate passed or that the phase is accepted. Claude never merges |

**What a phase may change:** what the Scope section of its accepted ADR names, inside the
bounds of `.claude/rules/v1-scope.md` ("Authorization by ADR"). The standing gate is
byte-identity of V1: the golden domain digest, both demo transcripts, the acceptance traces
and the PDDL artifacts do not change, and the default suite stays offline (no Julia, no
Ollama).

**How experiments are run and reported:** `.claude/rules/research-integrity.md`.

**How a phase runs:** `/thesis-phase Tn`. One phase per turn; the phase ends with a dated
summary in the running record and a stop for the owner. The work is in subtasks: the
`thesis-implementer` agent (Opus) writes the code and the tests from a written brief, once;
`thesis-reviewer` gives one closing read; the main session writes the briefs, the ADR and the
record, runs the gates and decides the findings. Each thing is verified once. Only a blocking
finding reopens code; every other finding is recorded and not fixed on the spot.

**Planning in proportion.** A plan and an ADR are as long as the decisions of the phase need.
Build what the phase's claim needs. T12 is the architectural foundation of T13 to T15: use
it; do not redesign or generalize it without a need the phase has shown.

**Where things are.** `pomdp/` (stdlib and `shared` only, no LLM library), `julia/` (opt-in,
`MAAOS_JULIA=1`), `domains/cooperative_grid_po/`, and `domains/cooperative_grid_wedge_po/` as
the test domain; `domains/box_push_po_lite/` is not built in the thesis. The opt-in DSPy
binding of the generator and of `ModelHypothesisGenerator` is `tests/t9_live.py`
(`MAAOS_LIVE_LM=1`), outside the guarded packages; the only dspy binding of the V1 runtime
stays the live NL seam.

## Workflows

Thesis:

- `/thesis-phase Tn` | `fix`: one thesis phase, or a correctness fix to a delivered one
- `/thesis-gates [--focused MODULE ...]`: the standing gates in one table
- `/regenerate-check`: a result file regenerates byte for byte
- `/live-run <name>`: one live LLM run under its fixed order
- `/open-pr`: open or update the pull request; never merges

Maintenance:

- `/v1-regression`
- `/consistency-check all` (or `v1` / `refactor`)
- `/run-v1`
- `/add-domain new <name>` | `validate <name>` | `review <name>` — the domain workflow
- `/domain-kit-phase fix` — a recorded regression fix to the domain kit under its gates

Only on an explicit owner request, to fix a regression against a recorded R-phase criterion:
`/refactor-phase Rn` (exactly one phase at a time; debt that belongs to a later R-phase is
`DEFERRED`, not a reason to widen the fix), then `/refactor-doc`; `/refactor-audit` only when
a re-audit is needed.

The old P0-P4 implementation workflows are retired.
