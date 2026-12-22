# Architecture Decisions

Use this directory only for decisions that are not already fixed by the supervisor specification or existing authoritative backend behavior.

Before creating a decision record, ask:

1. Is this already specified by the supervisor? If yes, follow the specification.
2. Is this already determined by backend execution code? If yes, document/map it rather than redesign it.
3. Does this require an actual design choice? If yes, create an ADR from `ADR_TEMPLATE.md`.

Useful V1 decisions may include exact executive-step consumption, V1 sequential multi-agent policy, classical planner choice, or an intentionally frozen skill signature when the old code exposes ambiguous arguments.

For a thesis phase (`T<n>_*.md`) the ADR has two more jobs. Its Scope section is the authorization of the phase: the phase may change what that section names, once the project owner has accepted the ADR (`.claude/rules/v1-scope.md`, "Authorization by ADR"). Its Gate section holds the acceptance criteria, fixed on acceptance and never changed after a run.

An ADR records decisions. What was built, run and measured belongs in the running record of the work (`docs/thesis/THESIS_IMPLEMENTATION.md`, `docs/refactor/REFACTORING_IMPLEMENTATION.md`, `docs/domains/DOMAIN_KIT_IMPLEMENTATION.md`), and a decision that needs five lines gets five lines.
