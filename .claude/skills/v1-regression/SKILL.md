---
name: v1-regression
description: Verify that the current MAAOS tree still preserves the accepted deterministic offline Symbolic-Twin BoxPush V1 behavior.
disable-model-invocation: true
---

# MAAOS V1 Regression Gate

This is a read/execute verification workflow. Do not edit product code.

## 1. The mechanical gates

```bash
bash .claude/skills/thesis-gates/gates.sh
```

One table: the full offline suite with its count pin and the golden domain digest, ruff,
mypy, both V1 demos byte for byte against `docs/refactor/baseline/`, `validate-domain` for
every registered domain, and the frozen paths against the merge base. The suite holds the
acceptance tests of the V1 scenario; the demo rows show that both policies still print the
recorded transcripts.

If every row passes, report the table and stop. Do not read the decision documents to confirm
what the gates already show.

## 2. Only when a row fails or a transcript differs

Read the part of these that the difference touches, and classify the drift:

- `docs/decisions/P0_V1_DECISIONS.md`
- `docs/supervisor/SUPERVISOR_P0_P4_CONTRACT.md`
- `docs/implementation/P0_P4_IMPLEMENTATION.md`
- the acceptance traces and the tests that failed.

Say which of these the tree no longer preserves:

- `SYMBOLIC_PRIMARY` expected halt behavior;
- `ADVISORY_TWO_TRACK` expected recovery/completion behavior;
- the designed physical discrepancies;
- separate discrepancy/divergence/fault evidence;
- policy-independent execution;
- offline/default execution without a live LM.

Do not invoke `--nl live`. Do not invent CLI flags; check `--help` first.

Report exact commands, pass/fail/skip results, acceptance evidence, and any behavior drift.
Do not fix anything from inside this workflow.
