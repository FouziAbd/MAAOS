# Supervisor alignment review: model learning and model maintenance

- Date: 2026-12-20, revised 2026-12-21
- Status: review document. It decides nothing. The roadmap that follows from it is
  `docs/thesis/DBN_LEARNING_ROADMAP.md`; the first phase is specified in
  `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md` (Proposed).
- Compared: the supervisor's document
  `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx` (section
  numbers below are its own) against the repository at `origin/main`, commit `4815dff` (phases
  T0 to T11 merged).

## 1. Why this review was made

Phase T11 measured thesis claim 4 and its gate G-S was not met (ADR T11, Amendment 5; the
running record, "Phase T11, the runs made"). The project owner decided on 2026-12-20 that for
model learning and model maintenance the target is the supervisor's document, and that the
reduced scope of the MSc plan is not used to drop a requirement. A set of preliminary findings
about the gap was handed to the reviewer to be checked independently before any plan is made.

T11's results and gate G-S stay as reported. This review changes no result and no stored file.

## 2. What was read, and what was not

Read by the reviewer (the main session):

- the supervisor's document, in full;
- `docs/thesis/HANDOFF.md`, the thesis plan `docs/thesis/pomdp-plan-time-estimate.md` with its
  table of extension packages, ADR T1 decision 5;
- `pomdp/dbn.py`, `shared/versioning.py`, `pomdp/repair.py`, `pomdp/fit.py`,
  `pomdp/structure.py`, `pomdp/reference.py`, `pomdp/services.py`, `pomdp/binding.py`; the atoms,
  the distributions and the canonical form in `shared/skill_ir.py`; `tests/t8_data.py`; the twin
  `domains/cooperative_grid_po/model.py` and its test;
- the records of injections W4 and W1 in `docs/thesis/results/t11/injections.json` and the W4
  verdicts in `docs/thesis/results/t11/structure_t11test1.json`.

Collected by two read-only surveys: the runtime (`runtime/`, `shared/contracts/`, `app/`,
`kit/`), the Julia files, the DSPy bindings, the trace schema, the generation prompt and the
wedge domain's backend. The reviewer then opened the cited places of the rows that carry a
finding. Rows that say "not found" rest on the surveys' searches alone.

Checked independently afterwards, on the first full draft: every number (an auditor that
recomputed them from the committed files and regenerated the wedge streams from their seeds),
and the matrix row by row against the supervisor's text and the code (a design reviewer).
Their findings changed sections 3 to 5; the running record's entry for this step lists them.

Not done:

- The T11 pull request was not reviewed again from zero. The running record reports that an
  independent reviewer rebuilt its result during T11 and that its numbers were audited then.
- The long design document `docs/thesis/pomdp-julia-dspy-plan.md` was not re-read.
- No learner was run and no experiment was made. No statistical structure learner exists in
  the repository, so whether one would find any given dependency is not known. One read-only
  comparison was run, for section 4, point 12.

## 3. The preliminary findings, checked

The letters A to E are the preliminary list's own. The rows without a letter are points the
list raised outside its five findings.

| # | Finding | Verdict | Evidence |
|---|---|---|---|
| A | The DBN view is too thin for sec. 4.3 | Holds | `pomdp/dbn.py` `SkillDBN`: per skill, three tuples of text. Preconditions and outcome-case atoms share one tuple (`dbn_view`, lines 45 to 48); children are predicate names (line 49). No node objects, no local conditional models, no provenance |
| B | Patches replace whole skills | Holds | `pomdp/repair.py` `OPERATIONS` (lines 182 to 187): `replace_skill`, `add_parameter`, `remove_parameter`, `set_hidden_prior`. `replace_skill` rewrites every written field of a skill |
| C | There is no statistical structure learner | Holds | The LLM is the only proposer (`pomdp/repair.py`, `repair`, the two `writer.complete` calls). `split_scores` finds dependencies between a parameter and a literal. Its result goes into the evidence shown to the LLM, decides the stop for lack of evidence (`evidence_for`) and gives the stored pool reading (`repaired`). It proposes no structure and does not enter the commit rule. `impossible_steps` names no literal: for W4 the stored reading has `names_target: null` |
| D | There is no hybrid mechanism in which competing hypotheses are compared | Holds, with one precision | Inside the repair loop one proposal is compared with the current model and committed or rolled back (`pomdp/repair.py` `commit`); two proposals are never ranked there. After the loop, T11's selection ranks an injection's final models by penalized held-out likelihood (`pomdp/structure.py` `selection_score`, `top_set`, `select`). In T11's runs that selection never had a right and a wrong model to choose between (see the row below). That a hybrid does better than its parts is a hypothesis; nothing in the repository tests it |
| E | The penalty counts fitted parameters only | Holds | `pomdp/repair.py` `penalty` and `commit`; `k = len(domain.parameters)`. W4's own inverse patch has `k_old` 5 and `k_new` 5, penalty 0 |
| - | No decision of the statistics separated a right proposal from a wrong one | Holds | In the seven recovered rows the commit rule accepted a model with the true edges against the injected model, and no round was rolled back there, so no wrong proposal competed. All 55 rolled-back rounds are W4's, and none of them added a target edge. On W4 three rounds were committed (sample 4 once, sample 6 twice) and two rounds ended invalid. The three committed models are wrong structures that scored better than the injected model. The selection saw no mixed set: in seven rows all ten final models are tied at the top, and in W4's row none is recovered |
| - | Learning is not part of the executive | Holds, and stronger | No module under `runtime/`, `app/`, `kit/` or `domains/` uses a name of `pomdp.fit`, `pomdp.repair`, `pomdp.generation` or `pomdp.structure` (the two thesis domain packages import `pomdp`, whose `__init__` loads those modules). The policy contract has `required_inputs` and `decide` only (`shared/contracts/policy.py`, `OrchestrationPolicyContract`); `runtime/loop.py` `_finish` builds the episode result and calls nothing. Model, tables and policy are fixed when a loop is assembled |
| - | The numbers of W4's inverse patch | Exact | `injections.json`, `candidates.W4.visible.inverse`: unexplained steps 3101 to 0; held-out log-likelihood -70889.043245 to -28047.145005; n 199717; committed |
| - | W1's extra parameter is a wider weakness | Holds | W1's final models have 6 parameters where the true model has 5, and are 203.10 below the true model in held-out log-likelihood (T11 result). Nothing proposes tying the two parameters, and the loop stops once no unexplained evidence is left. If the tie gives the true model, the rule's arithmetic would commit it (203.10 higher, penalty 0); this was not run |
| - | The fitter reads true hidden states | Holds | `pomdp/fit.py`, module docstring: "execution records with PRIVILEGED states (hidden literals included)"; `tests/t8_data.py` `record` builds them from the trace's states. The episodes themselves do come from the real executive loop |

## 4. Further findings of the check

Points 1, 2 and 5 answer questions the preliminary list asked (whether the guard or repeated
validation exposes reserved data; whether the evidence separates a dependency from its
proxies). Point 9 sharpens a requirement the list stated. The others were not on the list.

1. **The guard reads the held-out data.** The witness calls of the repair loop come from the
   evidence episodes and the held-out episodes together (`pomdp/repair.py`, `repair`,
   `recorded_calls`).
2. **There is no test split.** In the wedge runs the evidence is stream 0, episodes 0 to 99; the
   held-out set is streams 1 to 19. The held-out set decides every commit, scores the final
   models in T11, and lies inside the pool that `repaired` reads. Nothing was kept aside.
3. **A smaller model gets no credit.** The penalty is `max(0, ...)` and the commit test is
   strict, so a model with fewer parameters and equal likelihood is rejected. The loop also
   stops as soon as `evidence_for` finds nothing, so a model with no unexplained step is never
   simplified.
4. **A rule error is scored by a constant.** A step the model gives probability zero counts as
   1e-6 (`pomdp/repair.py`, `EPSILON`). W4's likelihood gap, 42,841.90, is 3,101 unexplained
   steps times ln(10^6) and nothing else. The size of every such gap is set by that constant.
5. **Proxy dependencies are in the stored data.** For W1 the stored pool reading flags four
   position literals beside `jammed(door)` as dependencies of `inspect_accuracy`. A learner
   that reads these scores needs a rule for proxies.
6. **Declared dependencies are never checked.** `SkillIR.dependencies` is serialized and parsed
   and read by nothing. It is empty in every model, and the canonical form always writes the
   key, so it cannot tell "not declared" from "declared, none". Sec. 4.1 and 15.2 ask for the
   declaration and for the check.
7. **Two patch records and three graph views.** `shared.versioning.ModelPatch` is a record that
   is never applied; the repair operations are a second, unrelated record. `dbn_view`,
   `written_edges` and `edge_set` are three derived views, and none is the canonical graph.
8. **Three of sec. 4.4's six examples have no place in the IR** (`replace_duration`,
   `add_interaction`, `add_state_variable`), and a fourth is limited: a distribution is
   `Deterministic` or `Bernoulli` over two labels, so `add_outcome` cannot put a third outcome
   in one case. Each needs an IR extension under the byte-identity gate.
9. **`add_parent` has no single meaning in this IR.** A local conditional model is an ordered
   list of cases where the first match wins. Adding a parent must say which case gets the
   literal and what the new branch does.
10. **The stored exploration data are one-sided about applicability.** The explorer chooses
    only among calls the hand-written twin allows (`pomdp/services.py` `plan`;
    `tests/t8_data.py` `RandomPlanner`), and the recorder keeps only executed calls. So these
    data can show a precondition that is wrongly present in a candidate model (executed steps
    the model cannot explain) and cannot show one that is wrongly absent. This is a property of
    these data and of that exploration policy. It is not a statement about preconditions in
    general: the runtime records a symbolically rejected call in the trace
    (`runtime/loop.py`, the `SymbolicallyInapplicable` branch), and the wedge backend refuses
    some calls before any transition with a typed failure class
    (`domains/cooperative_grid_wedge_po/environment.py`). What can be learned depends on the
    evidence and on the exploration policy, and T13 treats it that way.
11. **The deterministic twin is a second, hand-written representation.** `PomdpServices` asks
    the twin which calls are allowed and delegates `ground`, `evaluate` and `predict` to it.
    The twin is Python code with its own version stamp. A test holds it equal to the IR's
    nominal relaxation on every reachable literal state and every ground action; nothing
    derives it from the IR. A learned change to a precondition or a nominal effect would leave
    it stale. The supervisor's sentence in sec. 4 names two things: "We do not maintain an
    independent Julia simulator model and an independent DBN model." Applying its principle to
    the Python twin is this review's reading (class I in the matrix), not the text's.
12. **Twelve of the thirteen known inverse patches give the true document exactly; one gives
    it in meaning only.** A read-only comparison made for ADR T12 on 2026-12-20, in canonical
    JSON with sorted keys: W9's stored inverse patch gives a document that differs from the
    true one in the order of the parameter list (the existing `add_parameter` appends). Its
    compiled tables and its edges are the true model's. T11's results do not depend on this:
    they compare edges.
13. **A policy is checked for its lists, not for its numbers, in one place.**
    `AlphaVectorPolicy.check` compares the model digests and the three ordered lists.
    `PomdpServices.__init__` compares states and actions only, and `QmdpPolicy` records no
    model block. A refit keeps every list and changes the tables a policy was solved from.

## 5. Requirement matrix

The matrix covers what the supervisor's text asks about the probabilistic model, the DBN,
patches, learning, closure, model maintenance, provenance and their tests. The requirements
of the V1 runtime that P0 to P4 delivered are outside it.

Class: **E** explicit in the supervisor's text; **I** an architectural implication of it;
**R** a research extension proposed in the project; **C** needs the supervisor's clarification.

Status: **Implemented** (with a default test, unless the row says otherwise); **Partial**;
**Missing**; **Future** (placed in future work by an earlier approval, see the roadmap's
conflicts table); **Not examined** (outside model learning; listed so that it is not lost).

### 5.1 Representation (sec. 2, 3, 4, 4.1, 4.2)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| One authoritative, language-neutral typed IR | 3, 4, 16 | E | Implemented | `shared/skill_ir.py` `DomainIR`, `ProblemIR`; ADR T1 | keep |
| No independent Julia simulator model and no independent DBN model | 4 | E | Implemented | the DBN view is computed from the IR (`pomdp/dbn.py`); Julia reads tables compiled from the IR (`julia/compile_tabular.jl`) | keep |
| No other hand-maintained copy of the model: the deterministic twin | 4 | I | Missing | hand-written per domain, held equal by a test (`domains/cooperative_grid_po/model.py`); section 4, point 11 | T12 derives it; T15 uses it |
| V1 is the deterministic special case of the IR and of the canonical DBN, with explicit declared dependencies | 3, 12.1, 15.2 | E | Partial | the IR case is implemented and pinned (`tests/test_contract_invariants.py` `TestGoldenFreeze`); no canonical DBN of it exists; the three BoxPush skills declare no dependencies | T12 for the graph; the V1 skills are frozen (roadmap, conflicts) |
| Skill fields: signature, preconditions, named outcomes, outcome probabilities, effects, observations, cost | 4.1 | E | Implemented | `SkillIR`, `OutcomeCase`, `ObservationCase`, `ActionSignature.cost` | keep |
| Outcome probability as "P(outcome \| declared parents)" | 4.1 | E | Partial | conditioned on the atoms written in the cases; no declared parents | T12 |
| Rewards and costs | 3, 7 | E | Implemented | `RewardModel`, `ProblemIR.rewards`, `discount` | keep |
| Constraints in the model; hard constraints checked by a guard | 2, 3, 7 | E | Missing in the thesis IR | preconditions are its only constraint. V1's handling of hard prohibitions was not examined here | not carried; named in the roadmap |
| `depends_on` explicit | 4.1 | E | Partial | `SkillIR.dependencies` is written and never read | T12 |
| Each skill names the variables it can affect; the builder can always recover the variable-centric view | 4.1 | E | Partial | effects name the affected literals; the compiler builds flat tables; `dbn_view` gives predicate names only | T12 |
| `concurrent_dependencies` | 4.1 | E | Future | no representation | T18 |
| Duration model per outcome | 4.1, 5 | E | Future | no representation; `DiscrepancyKind.DURATION_ANOMALY` is reserved and never emitted | T18 |
| Interaction fragments | 3, 5.3 | E | Future | no representation | T19 |
| Provenance per skill: source, version | 4.1 | E | Implemented | `shared/versioning.py` `Provenance`; `SkillIR.provenance` | keep |
| Provenance per skill: learned or generated status, validation state | 4.1 | E | Missing | the stamp holds a source text and a version | T12 |
| Provenance per graph element | 4.3 | I | Missing | none below the skill | T12 |
| Restricted expression language | 4.2 | E | Partial | conjunctions of two atom kinds; no arithmetic, no disjunction | as a domain needs it |
| Named parameters estimated independently from structure | 4.2 | E | Implemented | `ParameterDecl`; `pomdp/fit.py` | keep |
| Automatic dependency extraction | 4.2 | E | Partial | `dbn_view`, `written_edges` | T12 |
| Distributions beyond two labels | 4.2 | E | Partial | `Distribution = Union[Deterministic, Bernoulli]` | T16, T18 |
| Model store: provisional and committed versions, restriction, expansion, parameter and structure updates, skill alignment, validation, rollback | 2 | E | Partial | versions, validation and rollback exist inside the offline repair harness; no store; no restriction, expansion or alignment | T12 (log), T15 (store), T16 |

### 5.2 Canonical DBN and patches (sec. 3, 4.3, 4.4, 4.6)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| Canonical graph exposing variables, parent sets, children, local conditional models, provenance | 4.3, 7 | E | Partial | `pomdp/dbn.py`: three tuples of text per skill | T12 |
| Node kinds for active skills, interaction outcomes, durations | 4.3 | E | Future | none | T18, T19 |
| Learning operates on the graph; edits are projected back to the skill fragments | 4.3 | E | Missing | the repair loop edits the document, not a graph | T12 |
| Local typed patches | 3, 4.4 | E | Partial | four operations, one of them a whole-skill replacement | T12, T16 |
| `add_parent` | 4.4 | E | Missing | no such operation | T12 |
| `add_outcome` | 4.4 | E | Partial | only through `replace_skill`; no third label inside one case | T12, T16 |
| `replace_duration`, `add_interaction` | 4.4 | E | Future | no home in the IR | T18, T19 |
| `add_state_variable`; object or relation addition | 3, 4.4 | E | Missing | the interface is fixed in generation and repair (`pomdp/generation.py`, rule F11) | T16 |
| The LLM proposes typed hypotheses (`ModelHypothesisGenerator`) | 4.4, 6 | E | Implemented, opt-in | the class is in `tests/t9_live.py` and was used in the stored T10 and T11 runs; the deterministic core `pomdp/repair.py` has default tests, the class has none | T14 extends |
| Statistical code decides structure changes | 4.4 | E | Partial | a rule accepts or rejects one proposal against the current model; a selection ranks final models | T13, T14 |
| Provisional changes versioned and validated before commit | 4.4, 11 | E | Partial | inside the offline repair harness only; nothing reaches a running model | T12, T15 |
| Canonical DBN parent sets match the declared dependencies | 15.2 | E | Missing | no check; see `depends_on` | T12 |
| Identity of a node or case that survives a local change | 4.3, 4.4 | I | Missing | addresses are positions (`pomdp.fit.Site`) | T12 |
| A stated equivalence of two canonical DBNs | 4.6 | I | Missing | sec. 4.6 uses "canonical DBN equivalence" as the round-trip criterion; the repository compares document bytes and edge sets | T12 |

### 5.3 Generation and the NL modules (sec. 4.5, 6)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| The prompt describes the schema | 4.5 | E | Implemented | `pomdp/generation.py` `INSTRUCTIONS`, rules F1 to F11 | keep |
| Declare all types before use | 4.5 | E | Partial | the declarations are given to the writer and fixed (rule F11); `rule_problems` refuses an undeclared name | keep |
| For each skill, list the variables it can affect and those each model depends on | 4.5 | E | Missing | the written form has no such list | T12, T14 |
| Only the permitted vocabulary | 4.5 | E | Implemented | rule F11; `rule_problems`, `interface_problems` | keep |
| Emit outcomes, probability models, duration models, effects and observations separately | 4.5 | E | Partial | all but durations (rules F4 to F9) | T18 |
| Represent concurrency through active-skill dependencies and interaction fragments | 4.5 | E | Future | none | T18, T19 |
| Deterministic validation: schema and types, probability normalization | 4.5 | E | Implemented | `check_document`, `accept`, `check_answer` | keep |
| Deterministic validation: parent and expression consistency, acyclicity within a slice, effect ownership and conflict | 4.5 | E | Partial | `check_dbn` refuses a hidden predicate in a precondition, an effect on a static predicate and a literal both added and deleted; declared parents are not checked; there is no acyclicity check | T12 |
| "mark unknown or unsupported details explicitly" | 4.5 | E | Partial | unknown probabilities become named parameters (rule F8); no other marker | T16 |
| Typed patches for revisions | 4.5 | E | Partial | the repair prompt asks for a patch; its main operation rewrites a skill | T12, T14 |
| `Translator`: a provisional symbolic fact or model patch, with a translation residual | 6 | E | Partial | `nl/translator.py` translates a proposal with a residual; it produces no model patch | not carried; named in the roadmap |
| `AmbiguityDetector`, `MonitorObligationGenerator` | 6 | E | Missing | not found in the repository | not carried; named in the roadmap |

### 5.4 Symbolic-track components (sec. 7)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| DBN builder | 7 | E | Partial | `dbn_view` | T12 |
| MDP/POMDP compiler | 7, 8 | E | Partial | `pomdp/compile.py` writes tables; Julia reads the tables; no Julia model code is generated | T18 prerequisite (package X1) |
| Belief state and updater | 7 | E | Implemented | `pomdp/belief.py` `update`; `pomdp/track.py` | keep |
| Applicability checker: symbolic preconditions | 7 | E | Implemented | `pomdp/reference.py` `applicable`; the twins; the loop's symbolic gate | keep |
| Predictor | 7 | E | Partial | the twin's `predict`; the likelihood check of `pomdp/services.py` `monitor_observation`; no duration | T18 |
| DBN parameter learner | 7 | E | Partial | `pomdp/fit.py`: outcome and observation probabilities from privileged states; no durations | T17, T18 |
| DBN structure learner: propose and revise parent sets and interaction structure | 7 | E | Partial | the LLM proposes revisions under the schema's checks (T10, T11); no search and no statistical learner; no interaction structure | T13, T19 |
| Model restrictor and expander | 7 | E | Missing | none | T16 |
| Patch validator: type and schema, probability semantics | 7 | E | Implemented | `pomdp/generation.py` `accept`; `pomdp/repair.py` | T12 extends |
| Patch validator: trace support, regression behavior | 7 | E | Partial | the held-out rule and the guard witnesses; no statement of what the evidence supports | T13 |
| Every artifact names the model it was built from and is refused when stale | 4, 11 | I | Partial | tables and policies record digests; the twin has none; one check compares lists only | T12 |

### 5.5 Julia and RDDL (sec. 4.6, 8)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| Generated, type-stable Julia model code | 8 | E | Partial | tables only; solver NativeSARSOP (`julia/solve_tables.jl`) | package X1 |
| The generated Julia simulation matches a slow reference evaluator of the IR | 8.4, 15.2 | E | Partial | the tables compiled in Python equal the reference evaluator exactly (`tests/test_t4_pomdp.py` `TestTheCompiledTablesEqualTheReferenceEvaluator`); no generated Julia simulation exists to compare | package X1 |
| Benchmark of transition samples per second | 8.4, 15.3 | E | Missing | not found | package X1 |
| RDDL export and import | 4.6, 15.2 | E | Future | recorded as extension package X8 (ADR T1) | not carried; named in the roadmap |

### 5.6 Orchestration, closure and the loop (sec. 3, 9, 9.1, 10, 11)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| Episode-end hook for closure and model maintenance | 9 | E | Missing | `OrchestrationPolicyContract`; `runtime/loop.py` `_finish` | T15 |
| Regime E/OHD: one focused closure proposal after a deviating or failed episode | 9.1 | E, C | Missing | none; the terms are explained nowhere in the repository | T15 |
| Regime OHD-EMA: numeric parameter updates after an episode | 9.1 | E, C | Missing | the fitter exists offline only | T15 |
| A committed model and metadata store shared by the regimes | 9.1 | E, C | Missing | none | T15 |
| Variants A to D of sec. 9.1 | 9.1 | E | Not examined | two policies are registered (`runtime/policies.py` `POLICY_FACTORIES`: symbolic-primary, advisory two-track) and a belief-aware one is injected for the thesis domains; which of A to D these cover was not examined | not carried; named in the roadmap |
| An unimplemented regime is disabled or raises | 9.1 | E | Implemented | `runtime/policies.py` `build_policy` raises `LookupError` for an unregistered name | keep |
| The loop invokes model maintenance when the policy requires it | 10 | E | Missing | none | T15 |
| Full-state export when available | 10 | E | Implemented | `TraceEntry.pre_state`, `execution.post_state`; read by `tests/t8_data.py` `record` | keep |
| The trace records provenance and model version | 11, 15.1 | E | Implemented | `shared/trace_schema.py` `TraceEntry` | keep |
| The trace records beliefs, observed outcomes and LLM calls | 3 | E | Partial | state snapshots and execution results are recorded; no observation field (the belief log is outside the trace, DEBT-T6-TRACE); no LLM-call field was found in `shared/trace_schema.py` | T15 |
| Coverage report of the model | 3, 9 | E | Partial | `shared/reports.py` `CoverageReport` is filled from the NL proposal only | T13, T16 |
| A rejected call is recorded | 10 | I | Implemented | `runtime/loop.py`, the `SymbolicallyInapplicable` branch | used by T13 |

### 5.7 Temporal and concurrent execution (sec. 5, 8.3, 14)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| Executive commands apart from executing skills; event-driven transitions | 5, 8.3 | E | Future | sequential calls (`docs/thesis/HANDOFF.md`, decision 7) | T18 |
| Active-skill state, skill age, residual event time | 5.2, 15.2 | E | Future | none | T18 |
| Correlated joint outcomes | 5.3, 15.2 | E | Future | none | T19 |
| Phase P7 as a whole | 14 | E, C | Future | the supervisor's approval of 2026-11-07 placed it after the thesis | T18, T19 |

### 5.8 Phases and evaluation (sec. 14, 15.2, 15.3)

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| P5: model-learning hooks | 14 | E | Partial | the fitter and the repair loop are offline functions over records; the runtime has no hook | T15 |
| P8: learn parameters and selected structure; validated typed patches and closure | 14 | E | Partial | parameters (T8); structure proposed by the LLM and validated on held-out data (T10, T11); no closure | T12 to T15 |
| P9: DSPy optimization with symbolic and execution feedback | 14 | E | Missing | spikes only (`docs/thesis/spikes/`) | not carried; named in the roadmap |
| Empirical outcome frequencies match the authored distributions | 15.2 | E | Implemented | `tests/test_t5_coopgrid_po.py`, `tests/test_t7_coopgrid_wedge_po.py` (seeded backend against the tables); durations: Future | keep |
| Probabilistic-model measures: outcome log-likelihood, duration likelihood, observation prediction | 15.3 | E | Partial | outcome and observation log-likelihood on held-out records (`pomdp/repair.py` `held_out`); no duration | T13, T18 |
| Symbolic-model measures: prediction accuracy, optimistic-applicability failures, plan validity, model coverage | 15.3 | E | Not examined | | |
| NL-track measure: semantic model-patch accuracy | 15.3 | E | Missing | no such measure | T14 |
| Held-out likelihood of DBN learning | 15.3 | E | Partial | measured in T10 and T11 on the data that also selected the models | T13, T14 |
| Structural precision and recall on injected dependencies | 15.3 | E | Partial | measured in T11 (`pomdp/structure.py`); gate G-S not met | T13, T14 |
| Structural precision and recall on injected interactions | 15.3 | E | Future | no interactions | T19 |
| Sample efficiency of DBN learning | 15.3 | E | Partial | T8's curves for parameters; T11's reading of the data size at which each injection has evidence; no curve of structure recovery against data | T13, T14 |
| Three separate data sets: training, validation, final test | 15.3 | I | Missing | section 4, point 2 | T13 |
| What the evidence supports, contradicts or cannot decide | 7 | I | Missing | none | T13 |

### 5.9 Open decisions of sec. 16, and points beyond the text

| Requirement | Sec. | Class | Status | Evidence | Phase |
|---|---|---|---|---|---|
| Latent variables introduced by structure learning | 16 | C | Missing | an open decision of the supervisor's document | T16 |
| How interaction fragments change the hazards of running skills | 16 | C | Future | open decision | T19 |
| Belief representation for a partially observable BoxPush experiment | 16 | C | Partial | an exact dense belief on the two door domains; BoxPush-PO-lite is not built (roadmap, conflicts) | T20 |
| Whether nonterminal observation events create decision epochs | 16 | C | Future | open decision | T18 |
| Learning without the true hidden state | none | R, C | Missing | the text asks for learning "from traces" (sec. 7), with a full-state export "when available" (sec. 10), and asks the domain owner "whether full state is available only for debugging/evaluation" (sec. 12.2). It does not say which the learner may use. No EM or smoothing code exists | T17 |
| Controlled exploration to obtain missing evidence | none | R | Missing | the explorer is a uniform choice among allowed calls | T13 |

## 6. Where the repository meets the text for model learning

So that the gaps are read in proportion:

- one authoritative IR with the deterministic V1 case, compiled to tables that equal a
  reference evaluator exactly;
- a parameter fitter, an LLM generator and an LLM repair loop with deterministic validation and
  a held-out rule;
- injected-structure experiments with stored, replayable answers and independently rebuilt
  results.

What is missing is the layer the supervisor's text puts between them: a canonical graph, local
typed patches on it, a statistical learner that searches it, and a path from a committed
revision back into the running executive.

## 7. What is not known

- Whether a statistical learner finds the dependency of injection W4, or any other. No learner
  was run.
- Whether the hybrid of sec. 4.4 does better than its parts on domains this small.
- What "E/OHD", "OHD-EMA" and "Ron-style" require beyond the table lines of sec. 9.1.
- Whether the supervisor expects learning from observations only.
- The rows marked "Not examined", and which of the variants A to D the registered policies
  cover.

These are carried as open questions in the roadmap.
