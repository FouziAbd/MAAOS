---
paths:
  - "docs/**/*"
  - "README*.md"
  - "CLAUDE.md"
---

# Documentation Rules

Documentation must describe actual implemented behavior.

Prefer exact `path -> class/function/test` references over duplicating internal
algorithms in prose.

Always distinguish:

- implemented and tested;
- implemented but not acceptance-tested;
- historical/deferred work recorded at R0-R6 closure (owner-assigned,
  not scheduled);
- explicitly reopened maintenance work, or future work requested by the
  project owner;
- intentionally out of scope;
- unresolved domain contract.

Do not claim probabilistic, belief-reconciliation, partial-observation,
temporal, concurrent, VLM, or other future semantic capability merely because
interfaces are extensible.

## Historical vs current documents

Treat these as historical/frozen P0-P4 evidence unless an explicit correction
is required:

- `docs/handoff/section18.md`
- `docs/implementation/P0_P4_IMPLEMENTATION.md`
- checked-in P0-P4 acceptance traces/mutation evidence.

Do not rewrite them to make R0-R6 look like part of the original P0-P4
implementation.

The completed R0-R6 status, final audit record, and any later regression fix
to the refactor belong in:

- `docs/refactor/REFACTOR_STATUS.md`
- `docs/refactor/REFACTORING_IMPLEMENTATION.md`

Do not describe R0-R6 as ongoing work; it is complete and audited PASS
(2026-09-05).

The supervisor source report:

`docs/supervisor/MAAOS_code_review_and_refactoring_report.md`

must remain unchanged except for an explicitly requested verbatim replacement
from the supervisor.

## Thesis records

- One fact has one place. The decisions, the scope and the gate of a phase are in its ADR
  (`docs/decisions/T<n>_*.md`); what was built, run and measured is in the running record
  (`docs/thesis/THESIS_IMPLEMENTATION.md`). Neither copies the other: it links.
- An ADR is as long as its decisions need, normally two to four pages. A decision that fits in
  five lines is written in five lines. A choice that is not architectural (a name, the shape of
  a helper, the order of subtasks) is not an ADR decision.
- An ADR amendment records a change of a decision, of the scope or of a gate item, dated and
  committed before the code or the run it governs. A change of the scope or of a gate item
  needs the owner's acceptance first, like the ADR itself; a change of another decision is
  listed for the owner in the phase summary. What was built goes to the running record, not
  into an amendment. A correction of wording is one line.
- An owner decision is stated formally: what was decided, the options considered, the basis,
  the reference. A chat message is never quoted. A decision left to the reviewer is marked as
  delegated and subject to the owner's review.
- Write what was measured. Mark an inference as an inference. A gate that was missed is
  reported as missed (`research-integrity.md`, rules 7 and 8).
- MAAOS is public. Literature reviews and research notes belong in the private thesis
  repository. No key, token or personal detail is written anywhere.
- The running record has more than 5,000 lines: find a section with `grep -n '^## '` and read
  that section; do not read the file whole.
