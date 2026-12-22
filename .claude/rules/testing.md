---
paths:
  - "tests/**/*"
  - "**/test_*.py"
  - "**/*_test.py"
  - "pyproject.toml"
  - "pytest.ini"
  - ".github/workflows/**/*"
---

# V1 Regression and R0-R6 Testing Rules

Tests are part of the implementation.

The default test job must remain deterministic and offline. It must not require
Ollama, Claude, OpenAI, another live LM, or network access.

Never weaken/delete an existing test merely to make a refactor pass.

## When to run what

The moments are in `CLAUDE.md`, "Verification": the modules of the change while working, the
focused gates before a commit, the full gates at an integration checkpoint. A skipped check
is reported as skipped.

A new test names the behavior it protects and fails when that behavior is broken. A slow test
of a thesis phase goes behind that phase's opt-in variable (`MAAOS_T<n>_FULL=1`) with a bounded
part in the default suite; the phase's ADR gives the ceiling.

## Permanent V1 regression properties

Continue to protect:

- typed skill/model/backend alignment;
- canonical normalized state equality where required;
- successful predicted-vs-observed transitions;
- optimistic symbolic applicability with backend failure producing the correct
  typed execution discrepancy;
- no hidden backend feasibility oracle;
- true failure post-state and executive-step semantics;
- malformed call validation before execution;
- `PlanFound` / `NoPlan` / `PlannerFailure` distinction;
- planner/runtime infrastructure-fault routing;
- separate execution/divergence/fault channels;
- executor independence from policy;
- deterministic offline NL seams;
- accepted end-to-end task outcomes and designed discrepancies.

## Architecture tests by phase (delivered; regression targets)

R0-R6 delivered these (`tests/test_r0_*.py` to `tests/test_r6_*.py`,
`tests/probe_counter.py`). Extend them when a phase is reopened; do not weaken
them.

### R0
Characterization of both policies, the accepted outcome, executive
decision/action order, and the designed physical discrepancies.

### R1-R4
Contract tests for injected protocols/contexts/typed decisions, policy
purity, requested-input acquisition, comparator lifecycle, and import
boundaries.

### R5
A test-only non-BoxPush immutable counter/probe domain, proving the same
runtime loop executes it without BoxPush imports/conditionals and preserves
unknown domain evidence unchanged.

### R6
Observation alias/mutation tests, malformed-backend-return typed-fault
tests, static type checks for the refactored core, offline CI/import checks, and
dependency reproducibility checks required by the report.

## Review quality

Challenge tests that mock away the behavior they claim to verify.

For every changed architectural seam, test observable contracts rather than
private implementation details where practical.
