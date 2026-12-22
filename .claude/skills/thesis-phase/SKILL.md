---
name: thesis-phase
description: Run exactly one phase (T-phase) of the MAAOS thesis work under its procedure - read the source and the roadmap entry, put the plan to the owner as a short ADR, branch from origin/main, implement in subtasks with one round of code and one closing read each, measure the gate as registered, write the record, open a pull request, then stop.
argument-hint: Tn (for example T13) | fix
disable-model-invocation: true
---

# Run One Thesis Phase

Target: `$ARGUMENTS`

Accept one phase id (`T13`, `T14`, ...) or `fix` (the last section). Never two phases in one
invocation. Never begin the next phase after finishing this one: **report and stop**.

The rules are not repeated here. Loaded with the project instructions: `CLAUDE.md` ("Thesis
work", with the four approvals, and "Verification"), `.claude/rules/v1-scope.md` ("Thesis
exception": authorization by ADR), `.claude/rules/research-integrity.md`,
`.claude/rules/supervisor-contract.md` (authority 4). Loaded when a file under `docs/` is
read: `.claude/rules/documentation.md` ("Thesis records"). This skill is the order of the
work.

## 1. Read, in proportion

- The phase's entry in `docs/thesis/DBN_LEARNING_ROADMAP.md`, with the items carried into it
  and the rows of the conflict table (section 5) that gate it.
- The sections of the supervisor's document the entry cites, and the rows of its tables that
  name the same component or measure. The roadmap's sentence is a summary, not the source.
- In `docs/thesis/THESIS_IMPLEMENTATION.md`: the phase table, every "Owner decisions" section
  that names this phase or was taken since the previous phase began (`grep -n` the phase id),
  the debt list, and the last "Phase Tn — done" summary. Find them with `grep -n '^## '`; do
  not read the file whole.
- `docs/thesis/HANDOFF.md` (fixed decisions; do not reopen one without the owner).
- From the ADRs of the phases this one builds on: the decisions and limits it depends on, by
  section.
- The code it builds on.

If the record lists a decision the owner must take before this phase, stop and ask for it
first. Do not start the phase around an open decision.

## 2. The plan is the ADR

The plan goes to the owner before any code, and it is written once: as the draft of the
phase's ADR, `docs/decisions/Tn_<TITLE>.md`, from `docs/decisions/ADR_TEMPLATE.md`, with
status "Proposed". There is no separate plan document to translate afterwards. It holds:

1. **Context.** The source, quoted, with what comes from it and what the phase adds.
2. **Decisions.** Each with the options considered and the basis.
3. **Scope.** Every path the phase creates or changes, with its envelope line
   (`v1-scope.md`). A change under lines 4 to 7 is put as a separate decision, with the
   alternative that needs none.
4. **Gate.** The items, each with its claim, its data set, its measure and its threshold;
   which items measure what the source asks and which are the phase's own; which are
   regression on known cases and which use generated or fresh data. A check that needs no run
   is made now, before its threshold is fixed.
5. **Data, arms and budgets** (`research-integrity.md`, rules 1 to 3 and 6).
6. **Limits and debt.** A debt gets a name and a named cleanup.

Beside the ADR, in chat and not in the ADR: the table of subtasks (content, files, test
modules, the closing-read questions, whether it is a checkpoint) and the cost of any live or
long run (calls, minutes and cost per row; gated rows first).

Size follows the phase: normally two to four pages. A phase that adds a learner or an
analysis inside envelope lines 1 to 3 needs about one page of decisions. More is written only
for a decision later phases build on (an IR field, a runtime seam, a contract between
modules).

Plan what the phase's claim needs and no more: no general framework, no tooling that rewrites
sources, no extension of an earlier phase without a need this phase has shown.

## 3. The design approval

- The owner reads the ADR and accepts it, with or without changes. Changes the owner asks for
  are made first. Then the status line becomes "Accepted YYYY-MM-DD (project owner)" and the
  ADR is the first commit of the phase branch. Claude does not write "Accepted" on a text the
  owner has not seen.
- No code and no test of the phase before that.
- The gate table is in the ADR only; the running record links to it.
- An amendment is for a change of a decision, of the scope or of a gate item: dated, and
  committed before the code or the run it governs. A change of the scope or of a gate item
  needs the owner's acceptance first; a change of another decision is listed for the owner in
  the phase summary. What was built goes to the phase's log, not into an amendment.

## 4. Branch

`git fetch origin`, then a new branch `thesis/tN-<slug>` from `origin/main`. Local `main` can
be stale. Never work on `main`, never reuse a branch.

## 5. Subtasks: one round of code, one closing read, one runner

**The brief.** The main session writes one complete brief per subtask: what to build; the
files; the ADR decisions it implements, quoted; the gate rows it serves; the test modules;
what not to touch; the closing-read questions, fixed now; whether it is a checkpoint. Before
sending it, check every sentence that defines a check against the data.

**The work.** The `thesis-implementer` agent writes the code and the tests from the brief
(continue the same agent across subtasks). The main session writes no production or test
code.

**Each thing is verified once.**

| What | Who | How |
|---|---|---|
| The change runs and its tests pass | the main session, once, before the commit | `gates.sh --focused <modules>` on the final files. The implementer runs its own modules while it works; it does not run the gate or the suite |
| The code is right and does what the brief asks | `thesis-reviewer`, one closing read | every changed file in full, the brief's questions, its standing list |
| The changed paths are inside the ADR's Scope | the main session | `git diff --stat` against the Scope section; the gate's frozen-paths row |
| A runtime seam keeps V1 and the R0-R6 architecture | `architecture-reviewer`, only for a subtask that changes `runtime/`, `shared/contracts/`, `app/` or `kit/`; those files are then its to judge, not the thesis reviewer's | its seam conditions |
| Reported numbers | `numbers-auditor`, once per phase, on the final text of the summary and of the pull request | its own code, from the committed files |
| Nothing else moved | the main session, at a checkpoint | `gates.sh` with no option |

The main session does not read again every line the reviewer read and does not repeat the
implementer's commands one by one: it reads the reviewer's report, confirms each blocking
finding, and reads the code a finding or a gate row points to. A subtask with no logic
(documents, a rename, a pin) is reviewed by the main session alone, with no agent.

**Findings.**

- `blocking`: a row of the standing gates (`gates.sh`) not met; a wrong result on a shown
  input; code that does not implement the registered experiment (another measure, data set,
  arm or protocol than the ADR's); a weakened or deleted test; a result pin or a threshold loosened or moved to fit the code (the suite-count pin
  moving with added tests is expected); a broken rule of the brief, of the Scope, of
  `research-integrity.md` or of a fixed decision; a touched frozen path. It goes back to the
  same implementer as one bounded written change.
- `recorded`: everything else. It is entered on the phase's findings list in the running
  record (file, line, what, proposed cleanup) and is not fixed now. It never reopens a closed
  subtask.

When the implementer stops on a real finding, the answer is one bounded written decision, not
a new round.

**A missed acceptance criterion is a result, not a finding.** An item of the phase's gate
(the ADR's Gate section) that a correctly implemented experiment does not meet is reported as
missed, first in the summary (`research-integrity.md`, rules 7 and 8). It is not blocking and
it reopens nothing: the code, the measure, the threshold, the data, the arms and the budget
stay as registered, and the run is not repeated until it passes. Code is reopened only for an
implementation defect shown independently of which way the result went: a wrong result on a
shown input, or a departure from the registered protocol. A result that passes is checked for
such a defect with the same care as one that misses. If the defect is found after a run on
final-evaluation data, that run stays in the record with its reason, and a corrected run is a
further run (section 6): the owner's decision, under an amendment committed before it.

**Commit.** After the closing read has no blocking finding and the focused gate passes. The
suite-count pin moves in the same commit as the tests.

**Checkpoints.** The full gates run at the two checkpoints of `CLAUDE.md`, "Verification":
before the commit of a subtask that changes shared code, and once on the final tree of the
phase. A subtask that only adds an export line to `pomdp/__init__.py` is not a checkpoint.
Long opt-in runs (`MAAOS_T<n>_FULL=1`) are made once per subtask, on the final files; the
whole opt-in gate is run once at the end of the phase (twice when bytes are compared).

## 6. Experiments

- The order of a run on final-evaluation data is `research-integrity.md`, rule 9. A live run
  follows `/live-run`.
- Live LLM calls are opt-in (`MAAOS_LIVE_LM=1`) and Julia is opt-in (`MAAOS_JULIA=1`). The
  default suite stays offline. Run a Julia solve under the memory watchdog.
- A run on final-evaluation data is one the accepted ADR names. A further run needs the owner
  and an ADR amendment committed before its first call; it changes nothing that was fixed, and
  a stored answer is never asked again.
- Each result file is checked with `/regenerate-check` once, on its final bytes, before it is
  reported.
- Stop only processes you started, by their id.

## 7. The record

In `docs/thesis/THESIS_IMPLEMENTATION.md`:

- at planning: the phase row and a link to the gate in the ADR; an "Owner decisions" section,
  stated formally;
- while the phase runs: the log, one short entry per subtask (what was built, the gate table
  of its commit, the findings recorded);
- at the end: a dated `## Phase Tn — done YYYY-MM-DD (branch ...)` section: the gate verdict
  first, item by item, each number with its data set; what is reported and not gated; the
  claims kept apart (structural recovery, equality of meaning, planning performance); the
  limits; the deviations from the plan for the owner to confirm; the findings list with what
  was done with each; the commands with their results; what is open with the owner.

A gate that was missed is reported as missed, first. Nothing of the ADR is copied into the
record and nothing of the record into the ADR.

## 8. Finish

1. One cleanup pass over the findings list: fix what is small and inside the phase's own
   files; enter the rest in the debt list with a named cleanup.
2. The full gates on the final tree of code, tests and results, the phase's opt-in
   re-checks, `/regenerate-check` on any result file not yet checked on its final bytes, and
   `numbers-auditor` on the summary and on the pull request text.
3. Commit the record, push the branch, open the pull request (`/open-pr`). Do not merge. The
   record is a document: its commit does not repeat the full gates. Run `gates.sh --no-suite`
   on it and quote the full table with the commit it ran on (`CLAUDE.md`, "Verification").
4. Give the dated summary in chat: the gate verdict first, then the limits and the points
   that need the owner.
5. Stop. The acceptance of the phase as delivered and the merge are the owner's, and they are
   two different decisions.

## `fix`

A delivered phase is reopened only for a blocking correctness defect: a wrong result on a
shown input, a broken invariant, a reported number that does not regenerate (`v1-scope.md`,
"Delivered thesis phases"). The scope is that defect. It runs under the phase's own gate, on
a new branch, with one dated entry in the record. No verdict, threshold or stored result
changes. Anything else found on the way is a recorded finding.
