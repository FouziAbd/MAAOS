# Thesis POMDP extension — implementation record (phases T0-T5, weeks 1-3)

Running record of the thesis work approved on 2026-11-07. The plan is
`docs/thesis/pomdp-plan-time-estimate.md`, the design `docs/thesis/pomdp-julia-dspy-plan.md`,
the fixed decisions `docs/thesis/HANDOFF.md`, and the scope of what may change is the
"Thesis exception" in `.claude/rules/v1-scope.md`. This file describes actual state: a phase is
"planned" until its dated "done" entry below says otherwise.

Cadence (owner rule, 2026-11-07): one phase per turn; every phase ends with a dated summary
here and in chat, then a stop for owner approval. Every phase starts on a **new** branch cut
from `origin/main` (T0 used `thesis/plan-docs`; from T1 on, never a reused branch).

## Success criterion (gate G-W3, end of T5)

1. A hand-written true-model IR of CoopGrid-Jam-PO (sequential-call encoding E1; jam prior 0.5,
   joint pull slip 0.1, shake success 0.7, rattle accuracy 0.85) compiles to T/Z/R tables that the
   slow Python reference evaluator reproduces row for row, and the seeded wrapper's empirical
   frequencies agree with those tables within a pinned tolerance.
2. NativeSARSOP solves the MDP relaxation and the POMDP; the saved tables and alpha-vector policies
   are committed artifacts that the default offline suite replays in pure Python with no Julia.
3. `python -m maaos validate-domain cooperative_grid_po` reports 0 FAIL.
4. V1 is byte-identical: golden domain digest `b41503536b3bcbe1`
   (`tests/test_contract_invariants.py`), both demo transcripts (`docs/refactor/baseline/`),
   `docs/implementation/acceptance_traces.md`, the V1 PDDL artifacts; ruff/mypy gates clean; the
   suite-count pin in `docs/refactor/REFACTOR_STATUS.md` updated in the same change set.
5. G0 recorded below: which model writes model structure.

## Phase table

| Phase | Week | Deliverable | Gate | Status |
|---|---|---|---|---|
| T0 | 1 | Open the gate: `NEXT_DOMAIN.md`, `v1-scope.md` thesis exception, `CLAUDE.md`, `refactor-architecture.md`, `HANDOFF.md` status, this record | suite unchanged (1032 OK); doc needles intact; pushed | **done 2026-11-07** |
| T1 | 1 | ADR `docs/decisions/T1_PROBABILISTIC_SKILL_IR.md`: generalize `shared/skill_ir.py` in place (domain-supplied type universe and signature source, BoxPush defaults) and extend it (named outcomes with normalized distributions, deterministic or Bernoulli; per-channel observations; Beta-prior parameters; hidden predicates; initial belief); canonical form = the LLM JSON schema; derived DBN view | owner accepts the ADR | **done 2026-11-07; ADR Accepted (PR #26 merged)** |
| T2 | 1 | Spikes, no production code: pinned Julia project under `julia/` (one exact 1.10 LTS version, committed Manifest; POMDPs, POMDPTools, NativeSARSOP, JSON3, StableRNGs) with a Tiger solve; LLM structure spike, gemma4:e4b vs gemma3:27b-cloud through local ollama, 10 samples each, scored against the ADR's draft schema | G0 recorded here | **done 2026-11-07; G0 decided 2026-12-04 (T2d): gemma4:31b writes the structure, gemma4:e4b does not** |
| T2b | 1 | Route A after G0 (owner, 2026-11-07): a 40-pair training corpus and a DSPy optimizer ladder (zero-shot, few-shot, BootstrapFewShot, GEPA) on gemma4:e4b, `docs/thesis/spikes/g0_dspy/` | measured valid-model rate on CoopGrid-Jam-PO | **done 2026-11-08; prompt optimization alone: 0/50 valid; Route B (LoRA) pending the owner** |
| T2c | 1 | Route B (owner, 2026-11-08): QLoRA fine-tuning of `google/gemma-4-e4b-it` (the base of gemma4:e4b) on 277 corpus examples, evaluated against the untrained base in the same runtime, `docs/thesis/spikes/g0_lora/` | valid-model rate on CoopGrid-Jam-PO | **done 2026-11-08; format fixed and structure nearly right (test rubric 9.8/12), 0/10 strictly valid; next step pending the owner** |
| T2d | 1 | G0 completion: the T2 test with the stronger model gemma4:31b through Ollama cloud (owner's subscription), same prompt, seeds and rubric, `docs/thesis/spikes/g0_structure/` | G0 | **done 2026-12-04; 7/10 valid models zero-shot in free text, mean 11.6/12; G0 decided** |
| T2e | 1 | Validator-feedback round for gemma4:31b (owner, 2026-12-04): each invalid T2d reply gets the checker's error list back, up to 3 rounds, `docs/thesis/spikes/g0_feedback/` | valid-model rate | **done 2026-12-04; 20/20 valid after one round** |
| T3 | 2 | `shared/skill_ir.py` generalized and extended per the ADR; `shared/__init__.py` exports; canonical-faithfulness cases; new tests | golden digest, demos, traces, PDDL unchanged; mypy/ruff clean | **done 2026-12-04; gate passed, V1 byte-identical** |
| T4 | 2-3 | `pomdp/` package (stdlib + `shared` only, added to the ruff/mypy gates and the import guard): DBN view, state enumeration, table compiler (JSON matching the Julia reader), `fractions`-exact reference evaluator, exact belief update and alpha-vector replay; CoopGrid-Jam-PO and the lamp example as IR fixtures, Tiger as a table-level fixture only (its rewards depend on the hidden state, which the T1 reward model does not express; see the T2 entry); `julia/` bridge (opt-in `MAAOS_JULIA=1`) | compiled tables equal the evaluator on every row; Tiger policy replays without Julia | **done 2026-12-04; gate passed (43 models equal row for row; Tiger replays without Julia)** |
| T5 | 3 | Seeded PO wrapper `functional_layer/custom_env/cooperative_grid/grid_env_po.py`; `domains/cooperative_grid_po/` via `create-domain` (jam hidden by projection and by `_observe`; rattle reading in the state, set on shake; `ClearJam` succeeds iff the shake was performed); committed true-model tables and MDP/POMDP policies; still `ProjectionTrack` + `bfs_plan` in this phase | G-W3 | **done 2026-12-14; G-W3 passed (true model corrected to r2)** |

Weeks 4-5 (planner seam, belief track, `observe()` path, likelihood-based discrepancy,
belief-aware policy) get their own plan after G-W3.

## Owner decisions (2026-11-07, planning session)

- IR coupling: `shared/skill_ir.py` is BoxPush-bound today (registry signature identity,
  agent/box/zone type universe, `bind`/`unbind` on BoxPush ids) and the kit domains never use it.
  Decision: generalize it **in place** with BoxPush defaults, then add the probabilistic fields;
  this takes up the "STRIPS/IR generalization" item deferred in
  `docs/domains/DOMAIN_KIT_IMPLEMENTATION.md`. Rejected: a second schema module.
- Spike model: gemma4:e4b against `gemma3:27b-cloud` via the local ollama (the description
  leaves the machine); a hosted API only if neither writes structure.
- Cadence: one phase per turn with a stop for approval; fresh branch from `main` per phase.

## Debt (owner-scheduled, each with a named cleanup)

- DEBT-T3-REGISTRY: BoxPush's `DomainIR` keeps the frozen-registry identity check behind the
  default path. Cleanup: `box_push_po_lite` (weeks 9-11) must use the generic signature path.
- DEBT-T5-THREE-STRIKE: the repeated-failure counter keyed on the pre-state world key is not
  meaningful under stochastic failures. Cleanup: the belief-aware policy of weeks 4-5.
- DEBT-T1-SAS: the IR has boolean predicates only (no multi-valued state variables). Cleanup:
  decided in extension package X3, where pose becomes a partially observed factor; dated review
  at gate G-W3.
- DEBT-T4-CI: solved artifacts are regenerated by hand under `MAAOS_JULIA=1`. Cleanup: extension
  package X2 (opt-in Julia CI job).

## Phase T0 — done 2026-11-07 (branch `thesis/plan-docs`)

Opened the gate; documentation and rules only, no code.

Files changed:
- `docs/refactor/NEXT_DOMAIN.md`: the five `Unknown` answers replaced (partial observability,
  typed state plus hidden factored variables, grounded discrete skills with one sequential call
  per cycle, sequential skills, stochastic outcomes with named parameters); the two domains named.
- `.claude/rules/v1-scope.md`: "Thesis exception" section (what the ban is lifted for, what stays
  forbidden).
- `CLAUDE.md`: "Out of scope" points at the exception; "Thesis work" section rewritten with the
  approval record, the file map and the byte-identity gate.
- `.claude/rules/refactor-architecture.md`: "Generality limits" names the thesis domains as the
  real domain that requires probabilistic semantics.
- `docs/thesis/HANDOFF.md`: approval status and the "Later" list updated.
- `docs/thesis/THESIS_IMPLEMENTATION.md`: this record.

Tests added/changed: none. Commands and results:
`python -B -m unittest discover -s tests -t .` gave `Ran 1032 tests ... OK (skipped=1)`, the same
as the pre-change baseline; the new docs contain no section-number, PDDL-action or PDDL line
citations (the doc scans in `tests/test_domain_freeze.py`). Gate: PASS. Behavior differences: none. Debt opened: the three items above. Next: T1 (ADR), needs the
owner's go-ahead.

## Phase T1 — done 2026-11-07 (branch `thesis/t1-ir-adr`)

Wrote the design decision record for the probabilistic, domain-generic skill IR; no code.

File added: `docs/decisions/T1_PROBABILISTIC_SKILL_IR.md` (status Proposed). What it decides:
- Two kinds of `DomainIR`: a **registry domain** (BoxPush V1, all current checks kept, may use
  none of the new fields) and a **declared domain** (new `ActionSignature` with string names and
  domain-owned types; positional `bind_values`; `resolve()` never consults the BoxPush registry).
- New declarations: constants, named parameters with Beta priors and optional values,
  observation channels with a default symbol, hidden predicates (`observable=False`).
- New skill fields: negative preconditions, named outcomes with a nominal outcome (the optimistic
  twin is the nominal relaxation), outcome and observation decision lists whose last case is
  unconditional, two normalized distribution forms (deterministic, Bernoulli), a
  `"*"` wildcard allowed only in negative preconditions and negative effects, and the rule that
  hidden predicates never appear in preconditions.
- A `ProblemIR` (objects, observable init, independent hidden priors, goal, rewards, discount).
- The exact compiler/evaluator semantics for T4 and the derived DBN view's checks.
- Canonical JSON = the LLM schema; new keys only when non-default (BoxPush digest unchanged);
  `from_canonical` round-trips by digest.
- The full true-model IR of CoopGrid-Jam-PO, with a call vocabulary the IR expresses exactly
  (`Goto` to handles, `Enter` for the goal, `CooperateOpen`, `ClearJam` naming its handle).
- The T3 acceptance test list.

Tests added/changed: none. Commands and results: `python -B -m unittest discover -s tests -t .`
gave `Ran 1032 tests ... OK (skipped=1)`, unchanged. Gate: the owner's acceptance of the ADR is
pending. Behavior differences: none. Debt opened: DEBT-T1-SAS (boolean predicates only; revisit
for `box_push_po_lite` pose). Open questions for the owner: (1) the PO domain's call vocabulary
differs from V1 cooperative_grid (`Enter`, `ClearJam(agent, place, door)`); (2) the joint pull
slips once (success 9/10), not per agent. Next: T2 (Julia install and Tiger solve; the LLM
structure spike), after acceptance.

### T1 review fixes — 2026-11-07 (same branch)

A high-effort code review of the branch found 10 issues in the record; all were fixed in the ADR:
- hidden static predicates (BoxPush-PO-lite's `heavy(box)`) are now state variables; `init` holds
  observable literals only, `hidden_prior` hidden ones only;
- state, action and observation lists come from the structural support, independent of parameter
  values (values and Bernoulli constants strictly between 0 and 1; actions dropped only on static
  preconditions); artifacts record the ordered lists and the IR digest, and replay checks them;
- a registry domain must keep `types == TYPE_UNIVERSE`, so the agent/box/zone check is not
  loosened;
- declared domains carry their own `provenance` in canonical form; a registry `from_canonical`
  takes it from the caller;
- per-skill observation cases are `ChannelObservations` records with declared, unique channel
  names in declaration order;
- two or more outcomes require outcome cases;
- categorical outcomes and Dirichlet priors are deferred to X3 (no thesis domain needs them);
- `ActionSignature` no longer repeats the parameters;
- this record's T1 row and the DEBT-T1-SAS cleanup trigger were corrected.

Command and result after the fixes: `python -B -m unittest discover -s tests -t .` gave
`Ran 1032 tests ... OK (skipped=1)`, unchanged. The ADR stays Proposed; the gate is still the
owner's acceptance.

## Phase T2 — done 2026-11-07 (branch `thesis/t2-spikes`)

Week-1 spikes. No production code; nothing here runs in the offline suite.

### Julia toolchain

- Julia **1.10.13** (LTS) installed user-locally under `~/.local/opt/julia-1.10.13` from the
  official tarball, SHA-256 verified, no PATH or shell-profile change (steps in `julia/README.md`).
- `julia/Project.toml` + committed `julia/Manifest.toml`: POMDPs 1.0.0, POMDPTools 1.1.0,
  NativeSARSOP 0.1.4, POMDPModels 0.4.22, JSON3 1.14.4, StableRNGs 1.1.0; compat `julia = "1.10"`.
- `julia/tiger.jl`: NativeSARSOP on `POMDPModels.TigerPOMDP` with iteration budgets and no
  wall-clock cap.

| Tiger check | Result |
|---|---|
| value at the uniform initial belief | 19.371368 (the known Tiger value at discount 0.95) |
| same model through `SparseTabularPOMDP` | 19.371368 |
| alpha vectors, two independent solves | 5, identical |
| action at the initial belief | listen |
| mean discounted return, 2000 episodes, `StableRNG(2026)` | 19.4661 |

Finding for T4: Tiger cannot be written in the T1 IR. Its rewards depend on the hidden state
(opening the tiger's door costs 100), and the T1 `RewardModel` holds only constant step, skill and
goal rewards. Tiger is therefore a table-level fixture in T4 (exported from POMDPModels through
`SparseTabularPOMDP`), and the IR fixtures are CoopGrid-Jam-PO and the lamp example. The T4 row
above was corrected. No thesis domain needs state-dependent rewards, so the ADR is unchanged.

### G0 — can the model write the structure?

Files: `docs/thesis/spikes/g0_structure/` (see its README). The prompt gives the T1 format rules,
one worked example of a different domain (a lamp with a hidden fault and a noisy inspection) and
the sole-input description with all probabilities withheld. A 12-point, name-agnostic rubric
scores each reply; the hand-written true model scores 12/12. The standalone validator was checked
by ten deliberate mutations of the true model, each caught. Settings: seeds 1-10, temperature
0.7, context 16384, at most 8192 output tokens, local ollama 0.21.0.

| model | samples | mean score /12 | best | valid against the T1 rules | parsed as JSON | seconds per sample |
|---|---|---|---|---|---|---|
| gemma4:e4b, ollama JSON mode | 10 | 0.8 | 6 | 0 | 3 | 17-66 |
| gemma4:e4b, free text | 10 | 3.3 | 9 | 0 | 6 | 37-64 |
| gemma3:27b-cloud | 0 | - | - | - | - | every call refused: HTTP 401, the machine is not signed in to Ollama |

| rubric check (count of 10) | JSON mode | free text |
|---|---|---|
| parses | 3 | 6 |
| valid against the T1 rules | 0 | 0 |
| exact skill vocabulary | 1 | 6 |
| exactly one hidden variable | 1 | 4 |
| hidden prior is a parameter | 0 | 5 |
| pull stochastic, conditioned on the hidden variable | 0 | 1 |
| shake clears the hidden variable with a parameter | 0 | 1 |
| rattle is a noisy observation of it | 1 | 1 |
| no probability values written | 1 | 6 |
| rewards and discount exact | 0 | 2 |
| corridor refusals modelled | 0 | 0 |
| goal names both agents | 1 | 1 |

What went wrong:
- In JSON mode, 7 of 10 replies are malformed or truncated; several end in a run of blank lines
  up to the token limit, a known failure of constrained JSON decoding with small models.
- In free text, the commonest error is writing a case atom (`{"literal": ..., "positive": ...}`)
  where a precondition (`{"name", "args"}`) belongs (4 of 6 parsed replies), then types used but
  not declared.
- No reply models the corridor refusals, and only one gets the stochastic pull right.

**G0 verdict (half): gemma4:e4b cannot write CoopGrid-Jam-PO's model structure zero-shot**: 0 of
20 replies are valid, and the best is 9 of 12 on semantics with a broken format. This is the
plan's risk 2: a stronger model writes structure and the failure is reported as a finding. The
stronger model's run is blocked until the owner signs this machine in to Ollama (`ollama
signin`); then `MAAOS_LIVE_LM=1 python run_spike.py --models gemma3:27b-cloud --seeds 10` and
`python score.py results` complete G0. Not tried, and out of T2 scope: feeding validator errors
back for repair rounds (the cascaded metric of weeks 6-8), which may rescue the small model.

Two observations for later phases, not changes now:
- Precondition literals and case atoms use different JSON shapes (the V1 canonical form keeps
  `{"name","args"}` for preconditions). A generator-side normalizer, or one validator-feedback
  round, is the cheap fix; it belongs to the generation work of weeks 6-8, not to the IR.
- The two JSON-mode and free-text conditions differ only in decoding, so later model comparisons
  should report both.

Tests added/changed: none; the spike scripts live under `docs/` and pass the import-guard tests.
Commands and results: `julia --project=julia julia/tiger.jl` as above; `python -B -m unittest
discover -s tests -t .` gave `Ran 1032 tests ... OK (skipped=1)`, unchanged. Behavior
differences: none. Debt: none new. Next: T3 (implement the ADR in `shared/skill_ir.py`), which
needs the owner's go-ahead; the G0 cloud run can be finished in parallel once Ollama is signed in.

## Phase T2b — done 2026-11-08 (branch `thesis/t2b-dspy-structure`)

Route A of the owner's plan after G0 (2026-11-07): can DSPy prompt optimization alone make the
local gemma4:e4b write CoopGrid-Jam-PO's model structure? No weight change; Route B (LoRA
fine-tuning on the local RTX 5070 Ti, 12 GB) is decided after this. Files:
`docs/thesis/spikes/g0_dspy/` (see its README). Opt-in only; nothing runs in the offline suite.

What was built:
- `corpus.json`: 40 description/true-model pairs from five domain families (hidden device fault,
  stuck lid, possibly locked vault door with one or two agents, possibly heavy crate lifted by two
  agents, possibly hung network node), eight variants each, every model valid against the T1
  rules; 30 train, 10 validation. CoopGrid-Jam-PO is the test domain only and is in no prompt.
- A DSPy module `ModelStructureGenerator` (one predictor; the T2 format rules as instructions),
  a gold-comparison metric with written feedback, and a five-rung ladder: zero-shot, one and three
  labelled examples, BootstrapFewShot, GEPA (100 metric calls, gemma4:e4b also reflecting).

Results (strict = the reply as written; repaired = re-parsed with `json_repair` first, shown only
to see the structure behind syntax slips; one sample per validation item, ten seeded test runs):

| rung | val metric | val valid | test rubric /12 (best) | test valid | val metric, repaired | val valid, repaired | test rubric, repaired (best) |
|---|---|---|---|---|---|---|---|
| zero_shot | 0.30 | 0/10 | 2.5 (6) | 0/10 | 0.36 | 0/10 | 3.3 (6) |
| fewshot_1 | 0.00 | 0/10 | 2.1 (6) | 0/10 | 0.15 | 0/10 | 2.7 (6) |
| fewshot_3 | 0.07 | 0/10 | 0.0 (0) | 0/10 | 0.54 | 1/10 | 4.2 (11) |
| bootstrap | 0.00 | 0/10 | 0.0 (0) | 0/10 | 0.44 | 0/10 | 3.5 (8) |
| gepa | 0.31 | 1/10 | 0.0 (0) | 0/10 | 0.78 | 2/10 | 3.7 (9) |

**Route A verdict: prompt optimization does not make gemma4:e4b write a valid CoopGrid-Jam-PO
model** — 0 valid test models in 50 strict attempts across all rungs. What the examples do teach
is the structure: with three examples, after syntax repair, test replies reach 11 of 12 rubric
points, and one (seed 2) has a single rule error left (a wrong nominal outcome label). The blocker
is JSON well-formedness: examples make the model copy their compact one-line JSON and slip
(a missing comma, or a precondition written half as a case atom), and one slip voids the reply.
GEPA proposed 10 instructions but its validation score never rose above the starting program's
(0.58 on its repair-aware metric); a 4B model reflecting on its own errors did not find better
instructions within 100 calls. BootstrapFewShot found no self-written demo scoring 0.9 or more.

Harness problems found and fixed during the run (the first runs were discarded):
- demos were dropped by DSPy because they lacked the output field (`model_json`);
- DSPy's field parser raised on replies without its markers; the raw reply is now scored;
- the T2 validator crashed on an object where an argument name belongs (fixed on PR #28);
- GEPA's proposer crashed because ollama returns gemma4 replies as text+reasoning dicts; the
  reflection model is wrapped to return plain text.

Implication for the Route B decision: the remaining failure is output-format consistency, which is
what supervised LoRA fine-tuning on the 30 training pairs targets most directly. Two cheaper
alternatives stay open and can be combined with it: a generator-side `json_repair` plus a
precondition-shape normalizer (turns most near-misses into one-error replies), and a validator-
feedback repair round. The stronger cloud model still waits on `ollama signin`.

Tests added/changed: none. Commands and results: as in the table (`python rescore.py`);
`python -B -m unittest discover -s tests -t .` gave `Ran 1032 tests ... OK (skipped=1)`, unchanged.
Behavior differences: none. Debt: none new. Next: the owner's Route B decision (needs a Hugging
Face account and the Gemma licence accepted), then T3.

## Phase T2c — done 2026-11-08 (branch `thesis/t2c-lora`)

Route B: LoRA fine-tuning of the gemma4:e4b base checkpoint. Files: `docs/thesis/spikes/g0_lora/`
(see its README). Opt-in only; nothing runs in the offline suite; adapter weights are not committed.

Setup:
- Base `google/gemma-4-e4b-it` (Apache-2.0, not gated): the same architecture as ollama's
  `gemma4:e4b` (gemma4, 8.0B raw parameters, hidden size 2560, 131072 context); ollama serves it as
  Q4_K_M. Downloaded with the owner's Hugging Face token, which lives only in
  `~/.cache/huggingface/token`.
- Separate environment `~/.venvs/maaos-ft`, installed by the owner (the project denies `pip install`
  to Claude): torch 2.11.0+cu128, transformers 5.22.2, peft 0.21.2, bitsandbytes 0.50.2, on the local
  RTX 5070 Ti (12 GB, compute capability 12.0).
- Data: the five T2b families expanded to 277 training examples (47 variants dropped for sharing a
  name with a validation item); chat format = the T2 format rules plus the description, answered by
  the gold model as indented JSON. CoopGrid-Jam-PO is in no training file.
- Training: QLoRA (nf4), rank 16, alpha 32, on the language model's attention and MLP projections
  (34.9M trainable parameters), 2 epochs, lr 2e-4, batch 1 x 8 accumulation, loss on the answer only.
  Two memory measures were needed on 12 GB: Gemma 4's 5.6 GB per-layer embedding table stays in system
  RAM behind a row-lookup wrapper during training, and the loss is computed in 512-token chunks with
  Gemma 4's logit soft-cap (30). 70 optimizer steps in 49 minutes, peak GPU 9.3 GB; the training loss
  fell from 0.26 to 0.0004.
- Evaluation: the base and the fine-tuned model in the same runtime (transformers, 4-bit), so only
  the fine-tuning differs; the 10 T2b validation items (seed 1) and 10 seeded CoopGrid-Jam-PO test
  runs; temperature 0.7, top-p 0.95, top-k 64; the Route A metric and the T2 rubric.

| condition | val metric | val valid | test metric | test rubric /12 (best) | test valid | test valid after json_repair | seconds per reply |
|---|---|---|---|---|---|---|---|
| base (control) | 0.40 | 0/10 | 0.34 | 3.6 (4) | 0/10 | 0/10 | 86 |
| LoRA r16 | 0.98 | 9/10 | 0.72 | 9.8 (11) | 0/10 | 0/10 | 204 |

What fine-tuning changed:
- **JSON well-formedness is fixed**: every fine-tuned reply parses; `json_repair` changes nothing.
- **In-family validation is solved**: 9 of 10 validation models are valid (the base: 0).
- **On the held-out test domain the structure is nearly right**: 9.8 of 12 rubric points on average
  (the base: 3.6; Route A's best rung: 2.5 strict, 4.2 after repair); the four skills, their
  parameters, the hidden jam with a parameter prior, the rewards and the goal are right in most runs.
- **But no test model is strictly valid**: each has 1 to 6 rule errors (median 3). The commonest:
  the hidden prior names `door` without declaring it as a constant (6 of 10); an `equals` atom with
  its arguments in the wrong order (3); outcome cases written next to plain effects (3); type errors
  in `CooperateOpen`'s preconditions (2). The stochastic pull is wrong in 5 runs and the shake in 4.
- **A sign of overfitting**: one test model also declares the vault family's hidden `locked`.

Verdict for G0: fine-tuning turns gemma4:e4b from "cannot write the format" into "writes the format
and nearly the right structure on an unseen domain, with a few local rule errors". The remaining
errors are exactly what the validator reports precisely, so a validator-feedback repair round is the
natural next measurement. It is not run here; it is the owner's decision.

Tests added/changed: none. Commands and results: `python3 summarize.py` gives the table above;
`python -B -m unittest discover -s tests -t .` gave `Ran 1032 tests ... OK (skipped=1)`, unchanged.
Behavior differences: none. Debt: none new. Cloud comparison: blocked, since every Ollama cloud model,
including gemma4:31b, now requires paid credits, and `gemma3:27b-cloud` was retired on 2026-07-15.

## Phase T2d — done 2026-12-04 (branch `thesis/t2d-cloud`)

Completes gate G0 with the stronger model the supervisor approved as the fallback. The owner took
an Ollama subscription; `gemma3:27b-cloud` was retired on 2026-07-15, so the same-family
`gemma4:31b-cloud` (about 8 times the size of gemma4:e4b) replaced it. The run reuses the T2 test
unchanged: `run_spike.py` with the same prompt (format rules, one worked example of a different
domain, the sole-input description), seeds 1-10, temperature 0.7, and `score.py`'s 12-point rubric.
Ollama's published rate for gemma4 is $0.14 per million input tokens and $0.40 per million output
tokens; the 20 calls cost a few cents.

| model | samples | mean score /12 | best | valid against the T1 rules | parsed as JSON | seconds per call |
|---|---|---|---|---|---|---|
| gemma4:31b-cloud, free text | 10 | 11.6 | 12 | **7** | 10 | 6-8 |
| gemma4:31b-cloud, JSON mode | 10 | 9.9 | 12 | 4 | 9 | 6-8 |
| gemma4:e4b, free text (T2) | 10 | 3.3 | 9 | 0 | 6 | 37-64 |
| gemma4:e4b, JSON mode (T2) | 10 | 0.8 | 6 | 0 | 3 | 17-66 |
| gemma4:e4b fine-tuned (T2c, different runtime) | 10 | 9.8 | 11 | 0 | 10 | about 270 |

In free text the large model gets every rubric check right in 10 of 10 replies except the corridor
refusals (9 of 10). Its remaining rule errors are few and small:
- the rattle observation written as two explicit cases ("jammed", "not jammed") with no
  unconditional last case: logically exhaustive, but the T1 rule asks for a final catch-all case
  (4 of the 9 invalid replies across both modes);
- in JSON mode, `equals` written as a predicate (2), one unparseable reply, and one reply with a
  wrong nominal label and an undeclared `partner`;
- one free-text reply with a wildcard inside a case condition.

**G0 verdict: decided. gemma4:31b writes CoopGrid-Jam-PO's model structure from the sole-input
description, zero-shot, 7 times in 10; gemma4:e4b does not, even after prompt optimization (T2b),
and comes close only after fine-tuning (T2c).** This is the plan's risk-2 outcome: the stronger
model writes structure, and the small model's results are reported as a finding on model size.
Free text beats Ollama's JSON mode for both models.

Open design point for the owner (no change made): keep the T1 rule that a decision list ends in an
unconditional case, and state it more plainly in the prompt (recommended), or let the validator
accept a final case whose condition is the negation of the previous one.

Tests added/changed: none. Commands and results: the table above (`MAAOS_LIVE_LM=1 python
run_spike.py --models gemma4:31b-cloud --seeds 10 [--free-text]`, `python score.py results`);
`python -B -m unittest discover -s tests -t .` gave `Ran 1032 tests ... OK (skipped=1)`, unchanged.
Behavior differences: none. Debt: none new. Next: the owner's choice between a validator-feedback
round and T3.

## Phase T2e — done 2026-12-04 (branch `thesis/t2e-feedback`)

One cheap repair step on top of T2d: for each of gemma4:31b-cloud's 20 stored first replies that
was not valid against the T1 rules, the model got back its prompt, its own reply and the checker's
exact error list, with the instruction to fix only those problems (up to 3 rounds, same seed,
temperature 0.7 and mode). The feedback message also repeats three fixed reminders of the commonest
rules: a decision list ends in an unconditional case, `equals` is an atom, and where `*` is allowed.
Files: `docs/thesis/spikes/g0_feedback/`.

| model and mode | seeds | valid at first | valid after round 1 | after rounds 2-3 | mean rubric, first | mean rubric, final |
|---|---|---|---|---|---|---|
| gemma4:31b-cloud, JSON mode | 10 | 4 | 10 | 10 | 9.9 | 11.8 |
| gemma4:31b-cloud, free text | 10 | 7 | 10 | 10 | 11.6 | 11.9 |

- **Every reply is valid after a single feedback round**: the 9 invalid ones were each repaired in
  one call (5.5-8.1 s); rounds 2 and 3 were never needed.
- **Valid is not the same as true**: 3 of the 20 final models (2 in JSON mode, 1 in free text) pass
  every rule but omit the two corridor refusals of `Goto` (rubric 11 of 12). The checker enforces
  the rules, not agreement with the backend; that is what the T5 comparison of the compiled tables
  with the seeded environment's frequencies measures, and what the fitter and repair work of weeks 6-8
  address.

Consequence for the plan: the generation pipeline of weeks 6-8 is "generate, check, feed the
checker's errors back once", which turns the strong model's 55% first-try validity (11 of 20 across
both modes) into 100% here. The small fine-tuned model was not rerun with feedback.

Tests added/changed: none. Commands and results: the table above (`python feedback_round.py
--summary`); `python -B -m unittest discover -s tests -t .` gave `Ran 1032 tests ... OK (skipped=1)`,
unchanged. Behavior differences: none. Debt: none new. Next: the owner's go for T3.

## Phase T3 — done 2026-12-04 (branch `thesis/t3-skill-ir`)

ADR T1 is implemented in `shared/skill_ir.py`, in place. The module now holds two kinds of domain:

- **Registry domain (BoxPush, unchanged).** Every skill uses the frozen `REGISTRY` signature
  object. The V1 checks run exactly as before, and the new fields are refused with `ValueError`:
  constants, parameters, observation channels, hidden predicates, a type universe other than
  agent/box/zone, and the four new skill fields.
- **Declared domain (new).** Every skill uses an `ActionSignature(name, cost)`. The domain declares
  its own types, constants, Beta-prior parameters, observation channels and hidden predicates. A
  skill may have negative preconditions, named outcomes chosen by an outcome decision list, and
  one observation decision list per channel. Each decision list holds `Deterministic` or
  `Bernoulli` distributions.

`ProblemIR` states a problem over a declared domain: objects, observable `init`, independent
hidden priors, goal, rational rewards and discount. Canonical JSON is the exchange form in both
directions: `canonical()` writes it, and `DomainIR.from_canonical` and `ProblemIR.from_canonical`
read it. The module validates the model and serializes it; it does not evaluate it. The compiler
and the reference evaluator are T4.

New public names, all exported from `shared`:

- `WILDCARD`, `ActionSignature`, `ObjectDecl`;
- `BetaPrior`, `ParameterDecl`, `ObservationChannelDecl`;
- `LiftedLiteral`, `ParameterEquals`, `Deterministic`, `Bernoulli`;
- `Outcome`, `OutcomeCase`, `ObservationCase`, `ChannelObservations`;
- `HiddenPrior`, `RewardModel`, `ProblemIR`.

Also new: `SkillIR.bind_values`, `SkillIR.is_declared`, `DomainIR.is_registry_domain` and
`PredicateDecl.observable`. On a declared skill, `bind` and `unbind` raise `TypeError`. On a
declared domain, `resolve()` returns the skill or raises `KeyError`; it never consults the registry.

### Decisions the ADR left open

These were settled during the implementation:

1. **Domain kind.** A domain is declared exactly when its skills use `ActionSignature`. A domain
   with no skills is a registry domain. Mixing the two kinds raises.
2. **Name resolution.** A lifted argument resolves to a skill parameter first, then to a domain
   constant. In other words, a parameter shadows a constant of the same name.
   CoopGrid-Jam-PO's `ClearJam(agent, place, door)` and the constant `door` rely on this; the
   only door object is `door`, so both readings agree.
3. **Problem checks.** `ProblemIR` names its domain rather than holding it. Construction checks
   what the record alone determines: the discount, a non-empty goal, ground literals, and
   unique objects and prior literals. The checks that need the domain run in
   `ProblemIR.validate(domain)`: a hidden literal in `init`, a hidden prior on an observable
   predicate, undeclared parameters, objects, types and skills. `ProblemIR` is keyword-only.
4. **A strict canonical reader.**
   - Unknown keys raise. A typo such as `negative_precondition` would otherwise drop a
     precondition and still pass as valid.
   - Rationals must be strings, as the ADR says.
   - `model_version` must have the form `label.rN`.
   - A declared skill may omit `cost` (default 1), `effects`, `dependencies`, `observations` and
     `predicted_world_effects` (default empty), and `provenance` (default: the domain's).
   - A registry form's `cost` must equal the registry's.
5. **Smaller choices.**
   - `ParameterDecl.note` is written only when it is non-empty, following the ADR rule that a new
     key appears only when it is not the default.
   - Names must match `[A-Za-z_][A-Za-z0-9_-]*`.
   - A channel needs two or more distinct symbols, as in the T2 checker.
   - A float probability raises `TypeError`.
   - `RewardModel(step, skills, goal)` sorts its skill entries, and `goal` defaults to 0.
6. **`ChannelObservations.canonical()` uses the key `observation_channel`.** The key `channel` is
   the evidence-channel tag of the contract records, and
   `tests/test_canonical_faithfulness.py` pins it to those records. A skill's own canonical form
   is unaffected: it is the ADR's object keyed by channel name.

### Agreement with the T2 checker

`docs/thesis/spikes/g0_structure/ir_agreement.py` reads all 209 committed replies of T2-T2e and
compares the spike checker's verdict with the IR's. 114 replies parse to a document with both a
domain and a problem.

- **With the bookkeeping fields normalized** (`--normalize`), the two agree on all 114 documents:
  41 valid, 73 invalid.
- **As written,** the IR accepts 10 of the checker's 41 valid documents. The other 31 differ only
  in bookkeeping:
  - each writes the domain's `provenance` without `model_version`;
  - 7 of them also write `"model_version": "1.0"`.

  The T2 checker never read these two fields.

**Consequence for the generator of weeks 6-8:** it stamps `model_version` and `provenance` itself
instead of trusting the model's output.

### Tests and evidence

- **`tests/test_t3_skill_ir.py` (new, 39 tests).** It covers the ADR's T3 acceptance list:
  - BoxPush has none of the new keys, round-trips by digest, and keeps the registry signature
    objects;
  - every way a registry domain could use a new feature raises, and so does a mixed domain;
  - the `provenance` rules of the two `from_canonical` paths;
  - the CoopGrid-Jam-PO true model builds, round-trips, and equals the committed G0 document by
    digest;
  - all 40 T2b corpus models load, validate and round-trip;
  - a 60-row rejection table: each row breaks one T1 rule in an otherwise valid document, and
    each was checked to fail with its own message;
  - four rules that only the typed constructors can break;
  - `bind_values`, and `bind`/`unbind` raising `TypeError`;
  - a hidden static `heavy(box)` in the BoxPush-PO-lite shape;
  - per-key sensitivity of the new canonical keys, plus value pins.
- **`tests/fixture_ir_coopgrid_jam_po.py` (new).** The true model of ADR T1 decision 7, built with
  the typed constructors, for T4 to reuse.
- **`tests/test_canonical_faithfulness.py`.** 15 new `CASES` entries, one per new record type with
  a `canonical()`.
- **`docs/refactor/REFACTOR_STATUS.md`.** The suite-count pin is updated from 1032 to 1071.

### Commands and results

| Command | Result |
|---|---|
| `python -B -m unittest discover -s tests -t .` | `Ran 1071 tests ... OK (skipped=1)` |
| `ruff check shared runtime app kit domains maaos` | clean |
| `mypy` | `Success: no issues found in 61 source files` |
| `python -m maaos validate-domain box_push` | 28 PASS, 0 FAIL |
| Both demos, headless as the baselines were captured (`SDL_VIDEODRIVER=dummy python box_push_v1_run.py --headless --policy ...`) | byte-identical to `docs/refactor/baseline/demo_*.txt` |

The golden digest, the acceptance traces and the PDDL artifacts are pinned by the suite and
unchanged.

### Verdict

**Gate passed.** Behavior differences: none for any V1 path. `DomainIR.resolve` builds its typed
result with `SkillName(name)`, which is the identical object for a `SkillName` argument.

**Debt.** DEBT-T3-REGISTRY now exists in code: there are two validation paths, in `SkillIR` and in
`DomainIR`. Its cleanup is unchanged. The ADR's "T4 adds" checks stay with T4:

- identical compiled lists for two parameter values;
- policy replay raising on a mismatched list or digest;
- the enumerator treating a hidden static literal as a state variable.

**Next:** T4, the `pomdp/` package. It needs the owner's go.

## Phase T4 — done 2026-12-04 (branch `thesis/t4-pomdp-compiler`)

**The new `pomdp/` package** is standard library and `shared` only. The import guard discovers it
and reports no violations, and it now belongs to the ruff and mypy gates. Its modules:

| Module | Role |
|---|---|
| `ground.py` | The object universe; ground actions in the ADR's order (skill order, then argument tuples sorted by object name, dropping a grounding only when a static precondition fails); static facts; initial-state support |
| `reference.py` | The slow reference evaluator. It interprets the lifted IR per (state, action), with exact `Fraction` arithmetic, and implements ADR T1 decision 5 literally |
| `compile.py` | The table compiler. It grounds every action once and shares no evaluation code with the reference. It produces exact `Tables`: T, Z, R folded to E[r \| s, a], b0, terminals, discount, and a `model` block with the domain and problem digests. `Tables.dumps()` writes the JSON form Julia reads, and `Tables.from_json` reads it back |
| `belief.py` | The exact Bayes update; a zero-likelihood observation raises `ObservationOutsideModel` |
| `policy.py` | `AlphaVectorPolicy`: replay of a policy solved in Julia, with POMDPTools' first-maximum rule and an optional set of allowed actions. `check(tables)` raises `PolicyMismatch` when the lists or the `model` block differ |
| `dbn.py` | The derived DBN view and its three checks |

**Julia, offline and opt-in.** Three scripts:

- `julia/compile_tabular.jl` reads the tables into a `SparseTabularPOMDP`, rejecting malformed rows;
- `julia/solve_tables.jl` runs NativeSARSOP with an iteration budget, twice, checks that both solves
  agree, and writes the policy JSON;
- `julia/export_tiger.jl` exports the Tiger tables.

Julia is driven as a subprocess. No juliacall dependency was needed for the offline path; the
in-process bridge is for the online planner seam of weeks 4-5. The committed fixtures are
`tests/pomdp_artifacts/tiger.tables.json` and `tiger.policy.json`.

### The no-op bit (owner decision, 2026-12-04; ADR T1 Amendment 1)

**The conflict.** ADR T1 decision 5 has a rejected call report default symbols, which depends on
the pre-state, while a `SparseTabularPOMDP` conditions observations on the action and the post
state only. In CoopGrid-Jam-PO, 23 of 220 (action, post state) pairs need two answers.

**The decision.** The owner chose to give each compiled state a bit meaning "the last call did
nothing". The IR and the true model are unchanged; the number of compiled states doubles at most.
The reference evaluator implements decision 5 literally. The comparison below therefore also
checks that the bit encodes it exactly.

### The gate

**Compiled tables equal the reference on every row.** For every compiled state and action, three
things must match the reference exactly:

- the joint distribution of (next literal state, observation);
- the reward;
- the bit: set exactly when the call is rejected or the state is a goal.

The initial belief and the terminal set must match as well. All 43 models pass: CoopGrid-Jam-PO,
the lamp example, the BoxPush-PO-lite-shaped model, and the 40 T2b corpus models. All T and Z
rows sum to exactly 1.

| Model | Literal states | Compiled states | Actions | Observations | Rows compared |
|---|---|---|---|---|---|
| CoopGrid-Jam-PO | 18 | 36 | 14 | 60 | 504 |

The 14 actions are 4 `Goto`, 2 `Enter`, 4 `CooperateOpen` and 4 `ClearJam`. `Goto(·, goal)` and
`ClearJam(·, goal, door)` are dropped because `handle(goal)` is false. The two
`CooperateOpen(X, door, X)` actions stay as self-loops. The ADR allows dropping actions that are
inapplicable in every reachable state; the compiler drops none.

**The Tiger policy replays without Julia.**

- Value at the uniform belief: 19.371368374429032. That agrees to 6 decimals with the T2 value
  19.371368, although T2 solved `TigerPOMDP` directly with a 200-step budget and T4 solves the
  exported tables with 500 steps.
- First action: listen.
- Two left growls send it to the right door.
- Replay refuses renamed tables, a different `model` block, and the CoopGrid tables.

### The ADR's "T4 adds" items

- **Index stability.** With all four parameters changed, the state, action and observation lists
  are identical, and only the numbers and the domain digest change.
- **Policy mismatch.** Replay raises `PolicyMismatch` as above.
- **Hidden static literal.** In the BoxPush-PO-lite shape, the hidden static `heavy(box)` splits the
  states, never changes along any transition, and gets the product prior (`heavy(b0) heavy(b1)`:
  1/3 × 1/2 = 1/6).

### Exact belief check on CoopGrid

1. Both agents reach the handles, and the pull fails. P(jam) = 10/11.
2. A shake, then `rattle_free`. P(jam) = 9/145, matching Bayes' rule by hand.

### End-to-end smoke check (opt-in; nothing committed)

The CoopGrid tables were compiled in Python, solved in Julia (value at b0 1.362001304173912, 10
alpha vectors), and replayed in Python, which gives the same value. Following the most likely
observation, the policy:

1. walks both agents to the handles;
2. tries the pull; it fails, and P(jam) becomes 10/11;
3. shakes;
4. opens the door;
5. sends both agents in.

The committed CoopGrid tables and policies are T5's.

### Tests and gate changes

- **`tests/test_t4_pomdp.py` (new, 23 tests).** The 21 default tests cover everything above. The 2
  opt-in tests (`MAAOS_JULIA=1`, `MAAOS_JULIA_BIN`) regenerate the Tiger fixtures, which came out
  byte-identical, and solve and replay CoopGrid. Both were run here and passed.
- **The gates now include `pomdp`:**
  - `pyproject.toml` mypy `files`, and `tests/test_r6_typing.py` `MYPY_TARGETS`;
  - the ruff command in `.github/workflows/offline-tests.yml`, `tests/test_r6_tooling.py`,
    `CLAUDE.md`, `README.md` and `.claude/skills/add-domain/SKILL.md`.
- **Suite-count pin:** 1071 → 1094.
- **Records:** `julia/README.md` describes the solve path, and ADR T1 has Amendment 1.

### Commands and results

| Command | Result |
|---|---|
| `python -B -m unittest discover -s tests -t .` | `Ran 1094 tests ... OK (skipped=3)` (the existing skip plus the two opt-in Julia tests) |
| `ruff check shared runtime app kit domains maaos pomdp` | clean |
| `mypy` | `Success: no issues found in 68 source files` |
| `python -m maaos validate-domain box_push` | 28 PASS, 0 FAIL |
| Both demos, headless | byte-identical to `docs/refactor/baseline/` |
| `MAAOS_JULIA=1 ... tests.test_t4_pomdp.TestJuliaRegeneratesTheArtifacts` | 2 tests OK |

### Verdict

**Gate passed.** No V1 behavior changed.

**Debt.** DEBT-T4-CI is unchanged: the Julia artifacts are regenerated by hand under
`MAAOS_JULIA=1`, and extension package X2 is its cleanup.

**Next:** T5, the seeded partially observable wrapper and `domains/cooperative_grid_po/`, with
committed true-model tables and policies. It needs the owner's go.

## Phase T5 — done 2026-12-14 (branch `thesis/t5-coopgrid-po`)

### What was built

**The seeded backend.** `functional_layer/custom_env/cooperative_grid/grid_env_po.py` adds
`CooperativeGridPOEnv`, a PettingZoo `ParallelEnv` that wraps the unchanged `CooperativeGridEnv`. One
`numpy` generator, seeded by `reset(seed=)`, draws all of its randomness:

- the jam at reset, with probability 1/2;
- a slip of a joint pull that would open the door, with probability 1/10;
- a slip of a shake on a jammed door, with probability 3/10;
- a rattle after every performed shake, `rattle_jam` or `rattle_free`, telling the truth with
  probability 17/20.

`Parameters` holds this ground truth. The wrapper passes PettingZoo's `parallel_api_test`, and
equal seeds give equal episodes.

**The domain package.** `domains/cooperative_grid_po/` was created with `create-domain` and uses
the true model's call vocabulary: `Goto(agent, place)`, `Enter(agent, door)`,
`CooperateOpen(agent, door, partner)` and `ClearJam(agent, place, door)`.

- The hidden jam is inside `State.canonical()`.
- The `rattle` reading is outside it. It is a sensor reading, the reading of the backend's last
  primitive step, and keeping it outside means a refused call or a failed pull leaves the world
  unchanged.
- The optimistic twin in `model.py` is exactly the nominal relaxation of the true model.
  `project()` drops both the jam and the rattle.

Registering it took two registry lines and one door line in `tests/test_no_backend_imports.py`. The
package imports nothing from `pomdp`.

**Artifacts.** `domains/cooperative_grid_po/artifacts/` holds:

| File | Content |
|---|---|
| `true_model.json` | The true model r2 |
| `tables.json` | 38 compiled states, 14 actions, 65 observations |
| `mdp_tables.json` | The fully observable relaxation, from the new `pomdp.compile.fully_observable` |
| `pomdp_policy.json` | The NativeSARSOP solution of the POMDP: value 1.362001 at b0, 10 alpha vectors |
| `mdp_policy.json` | The NativeSARSOP solution of the MDP relaxation: value 1.428853 at b0, 7 alpha vectors |

`tests/t5_artifacts.py` writes them: Python writes the model and the tables, and Julia, when asked,
solves the two policies.

### The ground-truth check, and the correction to the true model

`tests/test_t5_coopgrid_po.py` runs 2000 seeded episodes of random applicable calls through the
domain environment on the seeded backend. Each step is tallied as (literal state, call) → (next
literal state, observation) and compared with the compiled tables:

- every executed pair must be visited at least 100 times;
- no event the tables give probability 0 may occur;
- every frequency must be within 4 binomial standard deviations plus 0.01 of `T·Z`.

The run is seeded, so it is deterministic.

**r1, the ADR's true model, fails at exactly the two pairs predicted from reading the backend.** An
agent in the goal room asks to walk back to a handle while the other agent holds the opposite
handle. The model says refused; the backend walked the agent there 376 and 356 times. An agent in
the goal room returns through the open door and never passes the other handle.

**r2 adds `not at(agent, goal)` to both refusal cases.** It agrees in all 54 executed pairs. Its
tables also equal the reference evaluator on every row. ADR T1 Amendment 2 records the correction.
r1 stays the historical G0 and T4 fixture.

### The runtime on the new domain

The twin still plans with `kit.bfs_plan`; the belief track and the POMDP planner seam are weeks 4-5.

- **With a free door (seed 0):** both policies reach the goal with no discrepancies.
- **With a jammed door (seed 2):** `symbolic_primary` halts after three failed pulls, each a typed
  `ExecutionDiscrepancy`. `advisory_two_track` follows the recovery advice, shakes the door,
  opens it, and both agents enter.
- **Seed 8** needed three shakes, since the shake can slip. Under stochastic failures the
  repeated-failure counter is what DEBT-T5-THREE-STRIKE describes.

### Gate G-W3

1. **Passed.** The CoopGrid-Jam-PO true model (r2) compiles to tables that equal the reference
   evaluator on every row, and the seeded backend's frequencies agree with them within the pinned
   tolerance. Meeting this required the r2 correction above.
2. **Passed.** NativeSARSOP solves the MDP relaxation and the POMDP. Both policies are committed and
   replay in pure Python with no Julia; the opt-in test regenerates all five artifacts byte for
   byte. Knowing the jam is worth 0.067 at b0 (MDP 1.4289 vs POMDP 1.3620).
3. **Passed.** `python -m maaos validate-domain cooperative_grid_po` gives 28 PASS, 0 FAIL.
4. **Passed.** V1 is byte-identical: the golden digest, both demo transcripts (headless), the
   acceptance traces and the PDDL artifacts are unchanged; ruff and mypy are clean; the pin is
   updated. `domain/`, `symbolic/`, `nl/`, `domains/cooperative_grid` and `grid_env.py` are
   unchanged.
5. **Passed.** G0 is recorded (T2d, T2e).

### Tests

- **`tests/test_t5_coopgrid_po.py` (new, 14 tests):**
  - the backend: the API test and seed determinism;
  - the frequency check: r2 passes; r1 fails exactly at the two refusals;
  - r2 is r1 plus the two conditions, its tables equal the reference, and the committed model is r2;
  - the artifacts equal their regeneration;
  - both policies replay, and information has positive value;
  - the twin equals the nominal relaxation on all 19 × 14 (state, call) pairs;
  - an opt-in Julia regeneration of all five artifacts.
- **`tests/test_domain_cooperative_grid_po.py` (generated, then completed, 4 tests):** validation, the
  free-door episodes, and the jammed-door discrepancy, halt and recovery.

### Commands and results

| Command | Result |
|---|---|
| `python -B -m unittest discover -s tests -t .` | `Ran 1112 tests ... OK (skipped=4)` (the existing skip plus three opt-in Julia tests) |
| `MAAOS_JULIA=1 ... python -B -m unittest tests.test_t5_coopgrid_po` | OK; all five artifacts byte-identical |
| `ruff check shared runtime app kit domains maaos pomdp` | clean |
| `mypy` | `Success: no issues found in 72 source files` |
| `validate-domain` for `box_push`, `cooperative_grid` and `cooperative_grid_po` | 0 FAIL each |
| Both demos, headless | byte-identical |

The pin went from 1094 to 1112.

### Debt and next step

**Debt.** DEBT-T5-THREE-STRIKE is now concrete, as seed 8 above shows; its cleanup is the
belief-aware policy of weeks 4-5. DEBT-T4-CI is unchanged.

**Next:** weeks 4-5 (the planner seam, the belief track, the `observe()` path, the likelihood
monitor and the belief-aware policy). They get their own plan and need the owner's go.
