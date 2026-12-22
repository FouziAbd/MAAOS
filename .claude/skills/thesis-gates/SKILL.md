---
name: thesis-gates
description: Run the standing gates of the MAAOS work in one command and report one table - the offline suite (or, with --focused, the guard tests and the named test modules), ruff, mypy, both V1 demos byte for byte, validate-domain for every registered domain, and the frozen paths against the merge base. Use --focused before the commit of a subtask, and the full run at an integration checkpoint (before the commit of a change to shared code; once on the final tree of a branch before its pull request) and whenever asked whether "nothing else moved". Read-only.
argument-hint: "[--focused MODULE ...] [--no-suite] [--base REF]"
---

# MAAOS Standing Gates

This is a read/execute verification workflow. It changes no file. Do not fix anything from
inside it: report the table and stop.

Run from anywhere in the repository:

```bash
bash .claude/skills/thesis-gates/gates.sh $ARGUMENTS
```

| Mode | What runs in place of the suite | Use it |
|---|---|---|
| no option | the full offline suite, about ten minutes | at an integration checkpoint, as `CLAUDE.md`, "Verification", defines it: before the commit of a change to shared code, and once on the final tree of a branch before its pull request |
| `--focused M ...` | the guard tests and the named test modules (`tests.test_t13_x` or `tests/test_t13_x.py`) | before any other commit |
| `--no-suite` | the guard tests only | for a quick look, and for a change with no test of its own |

`--base REF` compares the frozen paths with another branch than `origin/main`. When no merge
base with that branch is found the frozen paths row fails: the comparison was not made
(`git fetch origin`, or name the base).

The guard tests are ten fast modules (a few seconds together): the backend-import guard, the
composition root and the probe, the legacy boundary, the CI and lock pins, the golden domain
digest, the V1 acceptance scenario, the PDDL artifacts, the suite-count pin and the document
pins. With the two demo rows they are the V1 byte-identity gate. Every other gate runs in
every mode. The script exits 0 when no gate failed and 1 otherwise.

The guard tests do not check the import bound of `pomdp/` (the standard library, `shared` and
`pomdp` only): each thesis phase's own test modules check that for their modules, so name
them with `--focused`.

One run per moment is enough. The main session runs the focused mode once before a commit and
the full mode at the checkpoints. A full run is not repeated on the same commit, nor because
documents alone were committed after it (`CLAUDE.md`, "Verification"): `--no-suite` then. The
implementer runs its own test modules while it works, and the independent reviewer runs
neither the gate nor the suite. CI runs the suite, ruff and mypy in a clean locked environment
on every pull request to `main`.

## What it checks

| Gate | Command behind it | Passes when |
|---|---|---|
| Offline suite | `python -B -m unittest discover -s tests -t .` | exit 0. The suite itself checks the count pin in `docs/refactor/REFACTOR_STATUS.md` and the golden domain digest |
| Guard tests, focused tests | `python -B -m unittest <modules>` | exit 0 (only when the suite is skipped) |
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
- Whether the code is right. That is the closing read of `thesis-reviewer`.

## Report

Give the table as printed, the branch and commit from the last line, and for a failed gate
the lines the script printed below the table. State a skipped gate as skipped, never as
passed: a focused run is reported as a focused run, and its last line says that the full suite
was not run. Do not summarize a failure away.
