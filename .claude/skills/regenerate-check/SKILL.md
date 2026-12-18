---
name: regenerate-check
description: Regenerate a committed thesis result file independently (twice by default) in scratch directories and compare the bytes with the committed file. Use before a result file is reported, and whenever asked whether a result "regenerates byte for byte". It writes nothing into the repository.
argument-hint: "[--runs N] COMMITTED_FILE -- COMMAND with {WORK}"
---

# Regenerate and Compare a Result File

The rule this serves: a result file must regenerate byte for byte from the committed inputs,
and it is regenerated a second time independently before it is reported
(`.claude/skills/thesis-phase/SKILL.md`, section 5).

This is a verification workflow. It changes no file in the repository. Do not fix anything
from inside it: report the table and stop.

Run from anywhere in the repository:

```bash
bash .claude/skills/regenerate-check/regen_check.sh $ARGUMENTS
```

- `COMMITTED_FILE` is the committed result file, relative to the repository root.
- `COMMAND` is the regeneration command of the phase, as its ADR or module docstring gives
  it. Write `{WORK}` where the command takes its output directory; each run gets a fresh,
  empty one. The command must write a file with the same name as `COMMITTED_FILE` below it.
- `--runs N` changes the number of independent regenerations (default 2).

Example, with the usage line of `tests/t9_curves.py`:

```bash
bash .claude/skills/regenerate-check/regen_check.sh \
  docs/thesis/results/t9/test1b/generation_curves.json -- \
  python -B -m tests.t9_curves --regenerate {WORK} --run test1b --julia "$MAAOS_JULIA_BIN"
```

Take the command from the phase's own record; do not guess its options. A different worker
count, seed or option is a different run, not a regeneration.

## Before running

- A regeneration that solves models needs Julia and can take long. Say so and give the
  expected time before starting, and run it in the background.
- The script sets no opt-in variable. Julia, the worker count and the memory watchdog belong
  to the command.
- A regeneration reads committed replies offline. If the command would call a live LLM, it
  is not a regeneration: stop.

## What it checks

| Check | Passes when |
|---|---|
| Committed file | the working copy equals `HEAD` |
| Run i | the command exited 0, wrote exactly one file of that name, and its sha256 equals the committed file's |
| Runs agree | all runs produced the same bytes (with two or more runs) |
| Repository untouched | `git status` is the same before and after |

The script exits 0 when every row passed and 1 otherwise. The scratch directories and one
log per run are kept; their place is printed.

## What it does not check

- Whether the numbers in the file are right, or match the text that reports them. That is
  the `numbers-auditor` agent's job.
- Files the command writes next to the result file (policies, tables). Compare those with
  `diff -r` against the committed directory if the phase reports them.
- The other standing gates (`/thesis-gates`).

## Report

Give the table as printed, the file, the command, the branch and the commit. For a failed
row give its detail line and the log path. A mismatch is reported as a mismatch: do not
re-run until it passes, and do not overwrite the committed file.
