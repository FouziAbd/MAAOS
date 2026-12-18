---
name: live-run
description: Run one live language-model experiment of the thesis work under its fixed order - the plan and the prompt committed before the first call, the raw replies committed before any evaluation, then the evaluation, the regeneration check and the record. Use for a run outside a full phase, such as extra rows after a gate.
argument-hint: "<run name> (for example test1b)"
disable-model-invocation: true
---

# One Live Run

Run: `$ARGUMENTS`

One run per invocation. This skill is for a live run that is not a whole phase. A phase
follows `/thesis-phase`, whose section 5 holds the same rules.

A live answer cannot be reproduced. The order below is what makes the run reviewable
afterwards, so no step is moved or merged with another.

## 0. Before anything

- Read the ADR of the phase the run belongs to (`docs/decisions/T*_*.md`) and its
  amendments, and the phase section of `docs/thesis/THESIS_IMPLEMENTATION.md`.
- A run on test data needs the owner's approval and an ADR amendment that names the run,
  the models, the number of samples and what is reported or gated. If the amendment does not
  exist, write it, show it to the owner and stop until it is approved.
- A further run on test data uses the frozen prompt and options. It changes nothing that was
  fixed, and a stored answer is never asked again.
- State what the run will cost before it starts: the number of calls, the models, the
  expected time.

## 1. Prepare, then commit

- The plan of the run, the prompt and the options are in the repository, with the prompt
  hash. Probes that only measure speed or check that a model loads are named as probes.
- Run the offline suite, or `/thesis-gates` when code changed.
- Commit. The message says the run is prepared, before its first call.
- The working tree is clean now. The live-run guard hook shows this when it asks.

## 2. Run, then commit the raw replies

- Start the run with `MAAOS_LIVE_LM=1` and the command of the phase's harness. The guard
  hook asks for confirmation: that is the owner's go for this one command.
- The main session makes the run, once. Count the calls made.
- Do not read results into any decision yet. Commit the raw replies as they were stored,
  before any evaluation reads them. The message says so.
- A call that failed is recorded as failed. It is not repeated unless the plan said how
  failures are handled before the run.

## 3. Evaluate and record

- Evaluate offline, from the committed replies.
- Check each result file with `/regenerate-check` (two independent regenerations).
- Have every reported number recomputed: your own code, or the `numbers-auditor` agent.
- Write the results into the ADR's evidence and the running record. Results are added; a
  rule fixed before the run is never rewritten after it. A missed threshold is reported as
  missed. State the limits: sample sizes, quantization, tool versions that differ between
  rows.
- Run `/thesis-gates`, then commit and push. Do not merge.

## Stop and ask the owner when

- the plan or the amendment is missing or does not cover this run;
- the installed tool versions differ from the ones the plan names;
- the run stops partway: report how many calls were made and what was stored, and do not
  restart it on your own;
- a result would change a decision that is the owner's.

## Report

The three commits by hash, the number of calls, the result files with their sha256 and the
`/regenerate-check` table, the numbers and who recomputed them, the limits, and what is open
with the owner.
