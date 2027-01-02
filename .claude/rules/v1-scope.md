# V1 and Refactor Scope Rules

The historical Symbolic-Twin implementation milestone **P0-P4 is complete**
and frozen. It remains the regression baseline.

The behavior-preserving architectural refactor **R0-R6 is complete and
audited PASS** (2026-09-05). It remains the supported architecture. The
program is closed unless the project owner explicitly reopens a phase to fix a
discovered regression against its recorded acceptance criteria.

The next meaningful architectural validation comes from a real next domain
(owner inputs in `docs/refactor/NEXT_DOMAIN.md`), not from speculative
abstraction work.

Naming: `R0-R6` are the completed refactor phases from the supervisor/Codex
review; `R5` means "Refactor Phase 5"; it does not mean product/supervisor
phase P5.

The accepted V1 semantics remain deliberately:

- classical;
- deterministic at the symbolic level;
- fully observable for the symbolic track;
- sequential at the executive level;
- text/typed-data based for the NL track;
- non-concurrent;
- non-probabilistic.

R0-R6 improved extensibility without adding future semantic machinery.
Maintenance must keep it that way.

Do not implement stochastic DBNs, learned structure, Julia MDP/POMDP
compilation, asynchronous executive concurrency, duration distributions,
production partial-observation belief reconciliation, calibrated uncertainty,
VLM image inputs, or other future research semantics unless explicitly
requested for a real next domain.

The R5 synthetic counter domain is permitted only as a test fixture proving
architectural substitutability. It must not become production functionality.

Preserve later-useful legacy/POMDP research code. The legacy trees were moved
under `legacy/` on 2026-09-18; do not move or delete them again without an
explicit owner request (see `legacy-packages.md`).

## Thesis exception (project owner, 2026-11-07; supervisor-approved)

The real next domain has been chosen (`docs/refactor/NEXT_DOMAIN.md`, 2026-11-07): the
thesis POMDP extension. Its research architecture authority is the supervisor's document
(`supervisor-contract.md`, authority 4), its roadmap is `docs/thesis/DBN_LEARNING_ROADMAP.md`,
its fixed decisions are in `docs/thesis/HANDOFF.md` and its running record is
`docs/thesis/THESIS_IMPLEMENTATION.md`.

The ban above on stochastic DBNs, learned structure, Julia MDP/POMDP compilation,
partial-observation belief reconciliation and calibrated uncertainty is lifted **only** for
thesis work, and only for what an accepted ADR authorizes.

### Authorization by ADR (project owner, 2026-12-22)

Through T12 every phase added its own permissions to this file. From T13 on this file is not
edited per phase. A thesis phase may change what the section "Scope" of its ADR
(`docs/decisions/T<n>_*.md`) lists, once the project owner has accepted that ADR, and nothing
else. The Scope section names every path the phase creates or changes and gives, for each, the
line of the envelope that covers it. A change the Scope section does not name is out of scope,
however useful: stop and ask. Widening the Scope is an amendment the owner accepts first.

The phase's own records need no line: its ADR, its entries in the running record and in the
roadmap, and the suite-count pin in `docs/refactor/REFACTOR_STATUS.md`.

**The envelope: what an ADR may authorize.**

1. New modules under `pomdp/`. They import the standard library, `shared` and `pomdp` only: no
   LLM library, and no `kit`, `runtime`, `app` or domain package.
2. New harness, test and opt-in binding files under `tests/` (`t<n>_*.py`, `test_t<n>_*.py`).
   A binding to an LLM library stays outside the guarded packages, behind `MAAOS_LIVE_LM=1`,
   with a lazy import.
3. New result and artifact files under `docs/thesis/results/t<n>/`, and files under `julia/`
   (outside the guarded packages, opt-in, like the dspy live seam).
4. A change to code of an earlier thesis phase (a `pomdp/` module, a thesis domain package, an
   earlier harness), when the ADR names the file and the need the current phase has shown.
   Additive where possible. See "Delivered thesis phases" below.
5. An additive, optional field of `shared/skill_ir.py`, named in the ADR, under the
   byte-identity gate.
6. An opt-in runtime seam in `runtime/` or `shared/contracts/`, named in the ADR, that no V1
   domain takes.
7. An extension of a guard test's list or of a static gate's scope (`pyproject.toml`, the CI
   workflow) so that it covers a new module. An extension, never a relaxation.

Lines 4 to 7 reach outside the phase's own new files. The ADR puts each such change to the
owner as a separate decision, with the alternative that needs no such change.

**The bounds (the "Still forbidden" list): what no ADR authorizes.** Each needs its own owner
decision, recorded in this file with its date:

- a change under a frozen path (`.claude/hooks/frozen_paths.txt`), or any behavior change to
  `domain/`, `symbolic/`, `nl/`, `domains/box_push`, `domains/cooperative_grid`, the V1 runner
  or the frozen demos;
- a break of the byte-identity gate: every V1 domain loads unchanged as the single-outcome
  case, and the golden domain digest, both V1 demos, the acceptance traces and the PDDL
  artifacts stay byte-identical;
- a default test that needs Julia, juliacall, Ollama or any network (solved policies ship as
  committed artifacts replayed in pure Python; regeneration is opt-in);
- an LLM library in a guarded package, or a new dependency;
- a change under `app/`, `kit/` or `maaos/`;
- a new domain package or backend wrapper beyond the three of (b) below;
- temporal or duration models, concurrent executive execution, VLM input (roadmap T18 and T19:
  the owner and the supervisor decide), and any semantics beyond what the thesis domains need
  (the supervisor's P7 and the extension packages X1 to X11 stay future work).

And one thing no decision authorizes: a change to a committed result, a gate, a threshold, a
verdict or the scoring of a finished phase (`research-integrity.md`, rules 7 and 8).

### Granted through T12 (a closed list; the detail is in each ADR)

The labels (a), (b) and (c) are the ones earlier records cite.

| | Granted | By |
|---|---|---|
| (a) | The in-place extension of `shared/skill_ir.py`, under the byte-identity gate: named outcomes with probability expressions, per-outcome observations, named parameters, a domain-supplied type universe and signature source | project owner, 2026-11-07; ADR T1 |
| (a) | The optional `depends_on` of a declared skill, written only when present | project owner, 2026-12-21; ADR T12 |
| (b) | `pomdp/`, with the import bound of envelope line 1: the DBN view, the table compiler, the reference evaluator, the belief update and the policy replay (2026-11-07); the parameter fitter, the tabular baseline model and the policy audit (2026-12-15, ADR T8); the generation core, that is the prompt, the list checker, the interface check and the acceptance step (2026-12-16, ADR T9); the repair core, that is typed patches, the evidence renderings and the held-out acceptance (2026-12-18, ADR T10); the structure view, that is the edge set of a model read from its meaning, its scores against a reference model and the selection among candidate models (2026-12-20, ADR T11); the canonical graph with its local models and dependency labels, the typed graph patches with their inverses, their log and the lineage of identities, and the model bundle with its digests and the derivation of the twin's applicability and nominal successor (2026-12-21, ADR T12) | project owner, dates as given |
| (b) | `julia/`: the pinned Julia project and the opt-in juliacall bridge, outside the guarded packages like the dspy live seam | project owner, 2026-11-07 |
| (b) | `tests/t9_live.py`: the opt-in DSPy binding of the generator and of `ModelHypothesisGenerator` (`MAAOS_LIVE_LM=1`, lazy import, outside the guarded packages) | project owner, 2026-12-16; ADRs T9 and T10 |
| (b) | The domain packages `domains/cooperative_grid_po/`, `domains/cooperative_grid_wedge_po/` (the harder door domain) and `domains/box_push_po_lite/` (granted and not built; future work since 2026-12-20) | project owner, 2026-11-07 and 2026-12-14; ADR T7 |
| (c) | Runtime seams for those domains, added as opt-in paths that V1 domains do not take: a belief-holding track, a planner behind `DomainServices.plan`, an optional `observe()` path, a likelihood-based discrepancy in the monitor, a belief-aware failure policy registered next to the V1 policies | project owner, 2026-11-07; ADR T6 |

### Delivered thesis phases (T0 to T15, and the parts T16A and T16A-Q1)

Their code is the foundation of the phases that follow. It is not redesigned, generalized or
extended without a need the current phase has shown. A delivered module changes only:

- to fix a blocking correctness defect (a wrong result on a shown input, a broken invariant, a
  reported number that does not regenerate), as a recorded fix under that phase's gate; or
- under envelope line 4.

T12 in particular is not reopened unless a genuine correctness defect is found (project owner,
2026-12-22). The historical scoring (`pomdp.repair.commit`, `penalty`, the constant 1e-6) and
the experiments of T10 and T11 stay as they are.

### Future work

T16 to T20 of the roadmap, the supervisor's P7 and the extension packages X1 to X11 stay on
the roadmap; none is removed and none is started without the owner's decision. T13 to T15 are
judged by their scientific result. The development target is at least T17, subject to
feasibility, the results and the supervisor's agreement; no phase is a predetermined end point
(project owner, 2026-12-24).
