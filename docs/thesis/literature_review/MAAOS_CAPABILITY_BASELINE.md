# MA-AOS capability baseline for the literature comparison

Written 2026-12-04 from the repository state at `origin/main` 82ac95e, before the literature search,
so every comparison in this review separates what MA-AOS **does today** from what is **planned**.
Sources: `CLAUDE.md`, `docs/thesis/THESIS_IMPLEMENTATION.md`, `docs/decisions/T1_PROBABILISTIC_SKILL_IR.md`,
`docs/thesis/pomdp-plan-time-estimate.md`, `docs/thesis/pomdp-julia-dspy-plan.md` and the code under
`shared/`, `runtime/`, `symbolic/`, `nl/`, `kit/`, `domains/`.

## Implemented and tested (V1, R0-R6, domain kit)

- **Executive loop** (`runtime/loop.py`): one grounded skill call per cycle, sequential
  multi-agent execution (a joint skill coordinates several agents inside one call); the backend is the
  sole authority for physical success.
- **Symbolic twin**: a deliberately optimistic, deterministic, fully observable classical model
  (`shared/skill_ir.py`, `symbolic/`), breadth-first planning, re-planning every cycle, enacting the
  plan head.
- **Typed evidence channels**, kept separate: `ExecutionDiscrepancy` (unexpected outcome, state-effect
  mismatch, execution failure of an applicable skill), `TrackDivergence` (symbolic vs language-model
  proposals: contradiction, coverage gap, translation residual, confidence mismatch), and
  `InfrastructureFault` (planner failure, malformed backend result, NL-track failure, and others),
  with fail-closed routing.
- **Two orchestration policies** (`runtime/policies.py`): `symbolic_primary` and
  `advisory_two_track`; a repeated-failure threshold (three strikes per pre-state and call) and a
  recovery provider that proposes recovery calls through the same validation and execution path.
- **Language model role today**: an advisory reasoning track behind a recorded, offline seam
  (`nl/seam.py`); the live DSPy binding is opt-in. The language model proposes calls; it does not
  write models in the V1 runtime.
- **Domain kit** (`kit/`, `app/`, `domains/`, `python -m maaos create-domain | validate-domain`):
  new domains as declared packages; two real domains (BoxPush V1, a two-agent cooperative grid with a
  designed hidden door jam) plus test fixtures.
- **Default tests are deterministic and offline** (1032 tests); V1 demos and traces byte-pinned.

## Implemented as thesis experiments (phases T2-T2e, opt-in spike code under `docs/thesis/spikes/`)

- **Julia toolchain**: pinned Julia 1.10.13 project with POMDPs.jl and NativeSARSOP; reproduces the
  Tiger benchmark value.
- **Language-model structure generation (gate G0)** for the CoopGrid-Jam-PO model in the T1 JSON IR:
  a standalone validator of the IR rules, a 12-point structural rubric, a 40-pair training corpus of
  other domains, a DSPy optimizer ladder (zero-shot, few-shot, BootstrapFewShot, GEPA), QLoRA
  fine-tuning of gemma4:e4b, and a validator-feedback repair round.
- **Results**: gemma4:e4b ("E4B": about 4B effective parameters; Ollama reports 8.0B raw parameters including
  per-layer embeddings) writes no valid model zero-shot or after prompt optimization;
  after LoRA fine-tuning its structure reaches 9.8/12 on the unseen test domain but no model is fully
  valid; gemma4:31b writes valid models 7/10 zero-shot (free text) and 20/20 after one feedback round,
  though 3 of those 20 omit a real rule of the domain (valid is not the same as correct).

## Designed but not implemented (the thesis plan, phases T3 onward)

- **Probabilistic, domain-generic skill IR** (accepted ADR T1): named outcomes with Bernoulli
  distributions over named parameters, per-channel noisy observations, hidden predicates, constants,
  decision lists, a problem record with an initial belief; canonical JSON as the LLM schema.
- **Compiler and reference evaluator** (`pomdp/`, planned): IR to `SparseTabularPOMDP` tables solved by
  NativeSARSOP (MDP, then POMDP); exact Bayes belief update and alpha-vector policy replay in Python.
- **First partially observable domain** CoopGrid-Jam-PO (planned): seeded wrapper, hidden jam, noisy
  rattle, slipping joint pull.
- **Runtime integration** (weeks 4-5, planned): belief-holding track, POMDP planner behind
  `DomainServices.plan`, an optional `observe()` path, a likelihood-based discrepancy in the monitor, a
  belief-aware failure policy.
- **Learning and repair** (weeks 6-13, planned): a statistical fitter for the named parameters from
  execution logs, typed model patches that stay provisional until held-out likelihood improves, with
  rollback; structure learning of an injected missing dependency.
- **Second domain** BoxPush-PO-lite (hidden box weights) (planned).

## Explicitly out of scope for the thesis

Decentralized (Dec-POMDP) execution and inter-agent communication (the planner is centralized, an
MPOMDP); joint per-agent action tuples (sequential calls instead); durations and concurrency
(supervisor phase P7); perception from images.
