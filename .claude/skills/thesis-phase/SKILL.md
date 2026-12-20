---
name: thesis-phase
description: Run exactly one phase (T-phase) of the MAAOS thesis POMDP extension under its recorded procedure - read the plan and the fixed decisions, plan with the owner, branch from origin/main, implement in reviewed subtasks, measure the gate, write the record, open a pull request, then stop.
argument-hint: Tn (for example T10) | fix
disable-model-invocation: true
---

# Run One Thesis Phase

Target: `$ARGUMENTS`

Accept one phase id (`T10`, `T11`, ...) or `fix` (a recorded regression fix to a finished
phase, under that phase's gate). Never two phases in one invocation. Never begin the next
phase after finishing this one: **report and stop**; the owner approves each phase.

## 1. Read before anything else

- `CLAUDE.md`, section "Thesis work", and `.claude/rules/v1-scope.md`, "Thesis exception".
- `docs/thesis/pomdp-plan-time-estimate.md` (claims, schedule) and
  `docs/thesis/pomdp-julia-dspy-plan.md` (design).
- The original source of the phase's claim and metrics: the sections of
  `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx` that the
  plan cites for it, and the rows of its tables that name the same component or metric (a
  `.docx`: read `word/document.xml` from the archive). The plan's sentence is a summary, not
  the source. Read the source before the phase is planned and before any code; quote it in
  the ADR's Context and say there what comes from it and what the phase adds (owner rule,
  2026-12-20, after T11 was planned from the summary alone).
- `docs/thesis/HANDOFF.md`: fixed decisions. Do not reopen one without the owner.
- `docs/thesis/THESIS_IMPLEMENTATION.md`: the gates, every "Owner decisions" section, the
  debt list, the last "Phase Tn — done" summary and its "Open with the owner" lines.
- The ADRs of the phases this one builds on (`docs/decisions/T*_*.md`).

If the record lists a decision the owner must take before this phase, stop and ask for it
first. Do not start the phase around an open decision.

## 2. Plan with the owner

A phase gets its own plan and the owner's go before any code.

- State the measurable criterion first: the gate items, each with its threshold and a
  forecast, fixed before any run that could inform them.
- Say which gate items measure what the source asks and which are the phase's own checks.
  A check that needs no LLM call and no new data is run before its threshold is fixed, not
  forecast.
- Name the development data and the test data. Wording, options and thresholds may change
  only from development results.
- List what the owner approves by approving the plan (scope changes, live calls, new files
  outside the thesis packages).
- Keep the harness minimal. No tooling that rewrites sources. A debt gets a name and a
  named cleanup.

## 3. Branch

`git fetch`, then a new branch `thesis/tN-<slug>` from `origin/main`. Local `main` can be
stale. Never work on `main`.

## 4. Work in reviewed subtasks

- The `thesis-implementer` agent writes the code and the tests of each subtask from a
  written brief. Continue the same agent across subtasks.
- The main session writes the ADR (before the code it governs), the stimuli and the running
  record; reviews every diff; re-runs every command; recomputes every reported number with
  its own code, or hands that to the `numbers-auditor` agent.
- The `thesis-reviewer` agent gives an independent read of a subtask's diff from the brief,
  the ADR and the diff alone. Its findings are input: the main session stays the reviewer,
  checks each finding, and decides.
- A subtask is committed only when the review has no open finding and `/thesis-gates`
  passes. The suite-count pin moves in the same commit as the tests.
- An ADR amendment is dated and committed before the run it governs. Results are added to
  it afterwards; a rule is never rewritten after its run.

## 5. Experiments

- Live LLM calls are opt-in (`MAAOS_LIVE_LM=1`) and Julia is opt-in (`MAAOS_JULIA=1`). The
  default suite stays offline.
- Before the first call of a run on test data: the prompt, the plan and the options are
  committed, with the prompt hash.
- The test-data run is made once, by the main session. A stored answer is never asked again.
  A further run on test data needs the owner and an ADR amendment committed before its
  first call; it uses the frozen prompt and options and changes nothing that was fixed.
- Raw replies are committed before the evaluation that reads them.
- A live answer cannot be reproduced: review by replaying the committed replies offline,
  never by calling the LLM again.
- A result file must regenerate byte for byte from the committed inputs; regenerate it a
  second time independently before it is reported.
- Run a Julia solve under the memory watchdog.

## 6. Standing rules

- V1 stays byte-identical and the frozen paths stay untouched (`/thesis-gates`).
- MAAOS is public: literature reviews and research notes go to the private thesis
  repository. No key, token or personal detail is written anywhere.
- No Claude attribution in commits or pull requests.
- Stop only processes you started, by their id.

## 7. The record

- `docs/decisions/Tn_<TITLE>.md`: status "Proposed (accepted when the pull request is
  merged)", decisions, limits, debt, amendments, evidence.
- `docs/thesis/THESIS_IMPLEMENTATION.md`: the gate with its thresholds (at planning time);
  the phase row; an "Owner decisions" section that states each decision formally (what was
  decided, the options considered, the basis, the ADR reference; a decision delegated to the
  reviewer is marked as such; chat messages are never quoted); the debt list; and a
  dated `## Phase Tn — done YYYY-MM-DD (branch ...)` section with what was built, the runs,
  the gate table item by item, what is reported and not gated, the limits, the deviations
  from the plan for the owner to confirm, the commands with their results, and what is
  open.
- Write what was measured. Mark an inference as an inference. A gate that was missed is
  reported as missed; thresholds are not moved after the run.

## 8. Finish

1. `/thesis-gates` on the final tree, plus the phase's opt-in re-checks.
2. Commit the record, push the branch, open the pull request. Do not merge.
3. Give the dated summary in chat: the gate verdict first, then the limits and the points
   that need the owner.
4. Stop.
