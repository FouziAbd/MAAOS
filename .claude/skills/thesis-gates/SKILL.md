---
name: thesis-gates
description: Run the standing gates of the MAAOS thesis work in one command and report one table - the offline suite and its pin, ruff, mypy, both V1 demos byte for byte, validate-domain for every registered domain, and the frozen paths against the merge base. Use before committing a thesis subtask, at the end of a phase, and whenever asked whether "nothing else moved". Read-only.
argument-hint: "[--no-suite] [--base REF]"
---

# MAAOS Thesis Gates

This is a read/execute verification workflow. It changes no file. Do not fix anything from
inside it: report the table and stop.

Run from anywhere in the repository:

```bash
bash .claude/skills/thesis-gates/gates.sh $ARGUMENTS
```

- `--no-suite` skips the offline suite (about two minutes). Use it only for a quick look; a
  commit of behavior-sensitive work needs the full run.
- `--base REF` compares the frozen paths with another branch than `origin/main`.

The script exits 0 when no gate failed and 1 otherwise.

## What it checks

| Gate | Command behind it | Passes when |
|---|---|---|
| Offline suite | `python -B -m unittest discover -s tests -t .` | exit 0. The suite itself checks the count pin in `docs/refactor/REFACTOR_STATUS.md` and the golden domain digest |
| ruff | `ruff check shared runtime app kit domains maaos pomdp` | exit 0 |
| mypy | `mypy` | exit 0 |
| V1 demos | `box_push_v1_run.py --headless` and `--policy symbolic_primary`, with `SDL_VIDEODRIVER=dummy` | byte-identical to `docs/refactor/baseline/demo_advisory_two_track.txt` and `demo_symbolic_primary.txt` |
| validate-domain | `python -m maaos validate-domain D` for every `list-domains` entry | exit 0 and `0 FAIL` |
| Frozen paths | `git diff` against the merge base with `origin/main`, for `.claude/hooks/frozen_paths.txt` | frozen code: no change and no new file; committed evidence: no modified, deleted or renamed file |

## What it does not check

- The opt-in re-checks (`MAAOS_T*_FULL=1`), the Julia regeneration of result files, anything
  behind `MAAOS_LIVE_LM=1` or `MAAOS_JULIA=1`. Run those by the commands of the phase's ADR.
- `ruff` on the thesis harness files under `tests/`: run `ruff check tests/tN_*.py
  tests/test_tN_*.py` for the phase at hand.
- Whether a reported number is right. That is the `numbers-auditor` agent's job.

## Report

Give the table as printed, the branch and commit from the last line, and for a failed gate
the lines the script printed below the table. State a skipped gate as skipped, never as
passed. Do not summarize a failure away.
