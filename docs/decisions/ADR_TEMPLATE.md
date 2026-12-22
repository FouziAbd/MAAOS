# ADR-<id> — <Decision title>

- Status: Proposed | Accepted YYYY-MM-DD (project owner) | Superseded by <ADR>
- Phase: <T13 | a maintenance decision | ...>

Keep it to what the decisions need: normally two to four pages. A decision that fits in five
lines takes five lines. A choice that is not architectural (a name, the shape of a helper, the
order of subtasks) does not belong here. Leave out a section that has nothing to say.

## Context

What is genuinely undecided. For a thesis phase: the cited sections of the supervisor's
document, quoted, with each requirement classed (explicit in the text, an implication, a
research extension of the project, a point that needs the supervisor's clarification), and
what comes from the source against what the phase adds. The existing code, by path.

## Decisions

One numbered entry per decision: what is decided; the options considered; the basis.

## Scope

For a thesis phase this section is the authorization (`.claude/rules/v1-scope.md`,
"Authorization by ADR"): the phase may change what is listed here and nothing else.

| Path | New or changed | Envelope line | Why the phase needs it |
|---|---|---|---|

A field of `shared/skill_ir.py` (line 5), a runtime seam (line 6) and a change to code of an
earlier phase (line 4) are each put to the owner as a separate decision, with the alternative
that needs no such change. Say what the phase does not do.

## Gate

Fixed when the ADR is accepted, before any code. Never changed after a run.

| # | Item | Claim | Data set | Measure and threshold | From the source, or the phase's own |
|---|---|---|---|---|---|

"Claim" is one of: structural recovery, equality of meaning, planning performance, or a named
other; one item does not serve two. State the forecast for each item before any run. A check
that needs no run is made before its threshold is fixed.

## Data, arms and budgets

For a phase with an experiment (`.claude/rules/research-integrity.md`): the development,
validation and final-evaluation sets with their seeds and sizes; which known cases are
regression data; the arms and baselines, with the oracle named; which arm may read which
ground truth; the budget of every arm; how a failed call or run is handled.

## Limits and debt

Known limits. Each debt with a name and a named cleanup.

## Amendments

Only a change of a decision, of the scope or of a gate item: dated, and committed before the
code or the run it governs. A change of the scope or of a gate item needs the owner's
acceptance first, like the ADR itself. What was built, run and measured is in the running
record, not here.
