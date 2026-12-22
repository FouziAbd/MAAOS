# Supervisor Contract, Refactor Authority and Research Authority

Use four different authorities for four different questions.

## 1. Realized backend behavior

The existing authoritative BoxPush environment/backend establishes what
physical execution actually does.

Do not invent or rewrite physical semantics during maintenance or any
behavior-preserving change.

## 2. Frozen P0-P4 V1 semantics

These documents define the accepted Symbolic-Twin V1 semantic contract:

- `docs/decisions/P0_V1_DECISIONS.md`
- `docs/supervisor/SUPERVISOR_P0_P4_CONTRACT.md`

The completed P0-P4 implementation and its acceptance evidence are regression
targets.

## 3. Completed R0-R6 architecture (authority and history)

This document is the architectural specification that the completed R0-R6
refactor (audited PASS, 2026-09-05) was implemented against:

- `docs/supervisor/MAAOS_code_review_and_refactoring_report.md`

It remains the architectural authority for the supported runtime. The
refactor changed internal dependency structure, composition roots, contracts,
policy/comparator/provider injection, and lifecycle organization while
preserving frozen V1 behavior; the record of what was actually done is in
`docs/refactor/REFACTORING_IMPLEMENTATION.md`.

It does not authorize speculative future semantics, and it is not a mandate
for further ongoing refactoring.

Future maintenance must preserve both the frozen V1 semantics (authority 2)
and the completed R0-R6 architecture (this authority) unless the project owner
explicitly changes one of them.

## 4. Research architecture (thesis T-phases)

The supervisor's document

- `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx`

is the research architecture authority (project owner, 2026-12-20; restated 2026-12-22): the
target for the model representation, the canonical DBN, typed patches, model learning, model
maintenance and closure. The contract of authority 2 is a working extraction of the same
document for P0-P4 (`docs/supervisor/README.md`): where the extraction misquotes the original,
the original holds and the extraction is corrected. That corrects a document; it does not by
itself change accepted V1 behavior.

- Read the sections a phase cites before the phase is planned and before any code (a `.docx`:
  read `word/document.xml` from the archive). The sentences of the thesis plan and of the
  roadmap summarize it; they are not the source.
- Class every requirement taken from it: explicit in the text, an architectural implication,
  a research extension proposed in the project, or a point that needs the supervisor's
  clarification (classes E, I, R, C of `docs/thesis/DBN_LEARNING_ROADMAP.md`). Say which gate
  items measure what the text asks and which are the phase's own.
- A reduced plan orders the work. It does not remove a requirement from the roadmap.
- It changes no frozen V1 behavior and nothing of the R0-R6 architecture by itself. V1 stays
  the frozen deterministic special case. A requirement that conflicts with an earlier approval
  is recorded with who decides it (roadmap, section 5). A point the text does not settle is a
  question for the supervisor (roadmap, section 6), not a decision to take here.
- It authorizes no code by itself. What a phase may change is its accepted ADR (`v1-scope.md`,
  "Authorization by ADR").

## Conflict handling

If an R0-R6 architectural requirement (including one reopened for a
regression fix) can be satisfied with an adapter while preserving frozen V1
semantics, prefer the adapter.

If satisfying the clean boundary would materially require changing a frozen V1
decision, public compatibility contract, execution semantics, or trace format,
stop and explain the conflict before changing it.

When code/specification still does not determine a semantic value, mark it
unresolved rather than guessing.
