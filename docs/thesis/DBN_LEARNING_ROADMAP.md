# DBN learning and model maintenance: roadmap T12 to T20

- Status: planning document. Its order of phases was accepted by the project owner on
  2026-12-20 as the current planning direction. The document itself is reviewed with the pull
  request that carries it. It approves no phase's code: every phase gets its own plan, its ADR
  and the owner's decision before anything is built.
- Target: the supervisor's document
  `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx` (called "the
  supervisor's document" below; section numbers are its own).
- Companion documents: the checked findings and the requirement matrix are in
  `docs/thesis/SUPERVISOR_ALIGNMENT_REVIEW.md`; phase T12 is specified in
  `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md` (accepted 2026-12-21; the phase was built
  by 2026-12-22 and accepted as delivered by the owner on that day, see
  `docs/thesis/THESIS_IMPLEMENTATION.md`).

## 1. Why this roadmap exists

Phase T11 measured thesis claim 4 with the LLM as the only proposer of structure and with patches
that replace a whole skill. Its gate G-S was not met, and the part of the claim that says the
statistics decide was never put to a test (ADR T11, Amendment 5). T11's results and gate G-S stay
as reported. They are not reopened by anything in this roadmap.

Decisions of the project owner, 2026-12-20:

1. For model learning and model maintenance the target architecture is the supervisor's
   document. The reduced scope of the MSc plan is not used to remove a requirement from this
   roadmap.
2. Where a requirement conflicts with an earlier approval, the conflict is recorded here with
   the party who must decide. Nothing overrides an earlier decision silently.
3. Points the supervisor's text does not settle are named as questions for the supervisor.
   Phases T12 to T14 do not wait for the answers.
4. The order of phases below is accepted as the current planning direction. Basic sequential
   closure comes directly after hybrid learning and before the advanced extensions.

The goal is a generic architecture for learning and maintaining models from evidence, as the
supervisor's document describes it. It is not a second attempt at T11's experiment.

## 2. Classes of requirement

Every requirement in the review's matrix and every phase below carries one class.

| Class | Meaning |
|---|---|
| E | Explicit in the supervisor's text |
| I | An architectural implication of the text: reasonable, not written |
| R | A research extension proposed in the project, not asked by the text |
| C | Needs the supervisor's clarification before it can be planned |

## 3. Order and dependencies

| Phase | Content | Supervisor sections | Class | Needs first |
|---|---|---|---|---|
| T12 | Canonical DBN, typed graph patches, the model bundle contract | 3, 4, 4.1, 4.3, 4.4, 7, 11, 12.1, 15.2 | E, I | T11's code (on main) |
| T13 | Statistical structure learning, evidence coverage, identifiability | 4.4, 7, 15.3 | E, I | T12 |
| T14 | Hybrid proposals and statistical selection | 4.4, 6, 15.3 | E | T12, T13 |
| T15 | Basic sequential closure in the real executive | 9, 9.1, 10, 11, 14 (P8) | E, C | T12; a proposer (the LLM's since T10, the statistical one from T13) |
| T16 | Restriction, expansion, new outcomes and state variables | 3, 4.4, 7, 16 | E, C | T14; IR extensions |
| T17 | Learning from observations only: parameters, then structure | 7, 10, 12.2 | R, C | T13 |
| T18 | Temporal and asynchronous execution | 4.1, 5, 8.3, 14 (P7), 15.2 | E | packages X1, X3 and X4 of the thesis plan |
| T19 | Interaction modeling and learning | 5.3, 7, 15.2, 15.3 | E | T18; a backend that runs skills at the same time |
| T20 | Full evaluation: all arms, more than one domain | 15.3 | E, I | all above |

Dependencies checked for this roadmap against the code and the thesis plan:

- T15 needs the bundle contract of T12. Its regime with numeric updates only (OHD-EMA in
  sec. 9.1) needs nothing more. Its closure regime (E/OHD) needs a proposer, and sec. 9.1 names
  the NL track for it: the LLM proposer exists since T10 and is extended in T14. The statistical
  proposer of T13 can stand in the same place, and offline tests use it. T15 needs neither T17
  nor T18.
- T17 needs T13's score and data protocol. It does not need T15 or T16.
- T18 cannot go through the tabular solver path alone: skill age and active skills enlarge the
  state. The thesis plan's own table makes its package X10 depend on X1 (a generative Julia
  model and online solvers) and X4.
- T19 needs concurrent execution in an environment. Neither thesis door domain nor the BoxPush
  backend executes skills at the same time today.

## 4. The phases

Phase T12 is specified in its ADR. Phases T13 to T15 are outlined here to the level their
constraints are already fixed. Phases T16 to T20 are roadmap rows: each gets its full plan
(algorithms, tests, acceptance criteria, files, effort) when it is reached, because fixing
those today would be guessing. This is a recorded deviation from the preliminary material,
which listed those fields for every phase.

### T12: canonical DBN, typed graph patches, model bundle

Objective: one canonical graph derived from the IR that exposes variables, parent sets,
children, local conditional models and provenance; typed patches at the grain of one case, one
atom or one effect, addressed on the graph and applied to the written document of the model;
and the contract that says
which model artifact derives from which part of the IR, so that a learned change cannot leave a
stale copy in use. No statistics, no LLM call, no change to the runtime. Details, decisions and
gate G-C: the ADR.

State (2026-12-22): built and accepted as delivered by the project owner. The verdict of gate
G-C is kept as measured: one sentence of item 12 did not hold as written. The requirement
approved for the phases that follow: a rewrite that preserves the planning content preserves
the validity of a policy. T12 is not reopened unless a genuine correctness defect is found.

### T13: statistical structure learning, evidence coverage, identifiability

Objective: a structure learner that proposes and revises parent sets with no LLM, under the
schema's and the skills' constraints (sec. 7), and that says what the evidence can and cannot
decide.

Constraints fixed now, before its plan:

- **Candidates.** The operation families of T12 under the schema's rules. No domain word in the
  code. The true model is used to make or rank candidates only in an arm named as the oracle.
- **Evidence coverage.** For each candidate dependency the learner reports one of four states:
  supported by the evidence; contradicted by it; not enough evidence; not distinguishable from
  another hypothesis on this evidence. Hypotheses that the evidence cannot separate are
  reported as a class, not as one winner.
- **Applicability.** Whether a missing or a wrong precondition can be learned is not assumed
  either way. The phase's ADR separates five situations: the exploration never reached the
  states that would show it; a rejected attempt was made and not recorded; a refusal that is
  random; a hard applicability constraint; and two explanations the data cannot tell apart. The
  conclusion is stated per evidence set and per exploration policy. If needed, the phase
  includes a controlled exploration, kept to calls the environment accepts as valid. One
  direction to examine: exploring with a weakened twin, so that the backend's refusals become
  typed evidence, which is the optimistic symbolic model the architecture already has.
- **Scoring.** Chosen by argument in the ADR before any number of the test domain is read. The
  ADR defines what the likelihood means and gives a noise or discrepancy model for events the
  model gives probability zero; a constant in place of the present 1e-6 is not accepted. It
  treats: complexity of parameters and of structure; a simpler model with equal predictive
  performance; parameter sharing; statistical uncertainty; proxy dependencies; testing many
  hypotheses on the same data; and structures that are observationally equivalent.
- **Data.** Separate training, validation and final-test sets. The final-test set comes from
  fresh seeds and is drawn once, after the method is frozen. Injections W1 to W9, J1, J2 and the
  streams 0 to 19 have been inspected: they are development and regression data. Final
  injections are generated by rule.
- **Measures** (sec. 15.3): held-out likelihood on the test set, structural precision and
  recall, and sample efficiency as recovery against the number of training episodes.
- The historical scoring (`pomdp.repair.commit`, `penalty`, the constant 1e-6) and the T10 and
  T11 experiments stay unchanged.

Open decisions for its plan: the score; the search (greedy over single operations, its depth);
whether a controlled exploration needs a runtime path that V1 domains do not take.

Carried from T12 by the owner's decision of 2026-12-22: evidence coverage, the
identifiability of a dependency, and candidate structures that the evidence cannot tell apart
are this phase's to treat. T13 is not started before the project instructions and the
development workflow have been reviewed and updated.

State (2026-12-22): that review was merged as pull request #52, and the owner accepted the plan
of this phase as ADR `docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md` on the same day.
The three open decisions are settled there: the score (decisions 2 and 3), the search
(decision 5) and the controlled exploration, which is a harness under `tests/` and needs no
runtime path (decision 9). From this phase on, what a phase may change is the Scope section of
its accepted ADR (`.claude/rules/v1-scope.md`, "Authorization by ADR").

Built and evaluated on 2026-12-22: gate G-L is not met (items 5b, 6 and 9). The results are in
`docs/thesis/THESIS_IMPLEMENTATION.md`, section "Phase T13 — done 2026-12-22". The project owner
accepted T13 as delivered on 2026-12-23, with that verdict kept; a cost for sharing a parameter
is carried forward as a research hypothesis for a separately registered experiment.

### T14: hybrid proposals and statistical selection

Objective: both proposers, the LLM (`ModelHypothesisGenerator`, sec. 6) and the statistical
learner, feed typed candidates to one statistical selection (sec. 4.4).

- The hybrid is a research hypothesis. The evaluation is built so that the statistics alone,
  the LLM alone or the hybrid can come out best.
- Arms: LLM with deterministic validation only; statistics only; LLM with statistical selection
  (T11's design); both proposers with selection; the true structure as the oracle. An LLM-only
  arm is run on its own. A replay of T11's proposals is not an LLM-only arm, because those
  proposals were made inside a loop that fed the commit verdicts back.
- The LLM answers in T12's operations under a new prompt version. The stored T10 and T11
  answers and their replays stay as they are.
- The deterministic parts are finished and checked offline before any live call. The cost of a
  live run is estimated and reported to the owner first.
- A new registered gate. Gate G-S is not changed.

State (2026-12-23): the owner accepted the plan of this phase as ADR
`docs/decisions/T14_HYBRID_PROPOSALS.md` (gate G-H). The runs are made and gate G-H is not met: the
hybrid showed no gain over the statistics alone. The result is in
`docs/thesis/THESIS_IMPLEMENTATION.md`, section "Phase T14 — done 2026-12-23". The owner accepted
the scientific results on that basis on 2026-12-23.

Note (2026-12-24, wording corrected by the owner's decision after the independent audit): "showed
no gain" means that T14 did not demonstrate a statistically significant improvement of the hybrid
over the statistical learner on the primary comparison. With 0 and 3 differing units the test
could not have rejected, and the statistical equivalence of the two arms was not established.

### T15: basic sequential closure in the real executive

Objective: a model is revised from execution evidence, validated, committed, recompiled and
used by the real executive in the episodes that follow. Sequential execution; the simulator's
states may be used; no dependence on concurrency or on learning from observations only.

What the supervisor's text gives: an episode-end hook in the orchestration lifecycle for
post-episode closure and model maintenance (sec. 9); the E/OHD regime, in which the NL track
gives one focused closure proposal after a deviating or failed episode, followed by
deterministic validation and commit rules (sec. 9.1); the loop's last step, which invokes model
maintenance when the policy requires it (sec. 10); provisional artifacts that become
authoritative only after validation (sec. 11).

Open decisions for its plan: the new runtime seam, opt-in and not taken by V1 domains; the
replacement of a whole bundle with T12's check; a failed revision leaving the committed bundle
and the running episode intact; where evidence is kept between episodes.

Carried from T12 by the owner's decision of 2026-12-22: the synchronization of the model
version (the version a patch record names is carried by no loaded model, ADR T12 Amendment 8);
and a verified association of a solved policy with the planning artifact it was solved from
(T12 takes the `planning` digest a policy was solved from as stated, and no stored policy file
records it).

Carried from T14 by the owner's decision of 2026-12-23, both before T15 uses a score or T14's search:
the price of a wildcard effect in the structure prior (DEBT-T14-WILDCARD-PRICE), decided in T15's ADR as
a new scoring version; and the use of `pomdp/hybrid_r1.py` in place of the frozen `pomdp/hybrid.py` (ADR
T14, Amendment 6).

Carried from the independent audit by the owner's decision of 2026-12-24: the twelve conditions for
the ADR of this phase, of which the rule that commits a model change, the null-control gate and
the planning-performance gate with its baselines come first; and the direction of the design, a
statistically defensible closed-loop adaptive learner. Both are in
`docs/thesis/THESIS_IMPLEMENTATION.md`: "Owner decisions (2026-12-24, acceptance of the independent
audit)" and "The twelve conditions for ADR T15". By the same decision T16 to T19 stay outside the
implementation scope of this phase and the roadmap is not reduced to it: the target remains at
least T17, subject to feasibility, the scientific results and the supervisor's agreement, and T18
and T19 remain conditional.

Planning inside the phase: the pure-Python QMDP planner (`pomdp/qmdp.py`) is acceptable for
fast offline tests of integration and of model replacement. It does not replace belief-space
planning in the research evaluation: revised models are evaluated with the existing POMDP
solver path (NativeSARSOP through the opt-in Julia bridge, policies committed and replayed
offline).

State (2026-12-31): the phase is built under ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, its final run is
made and two regenerations agree with it. Gate G-CN (a correct model is not changed) is met; gate G-CP (planning) is not
evaluable, because the test of its second item is not calibrated; the primary item 4 is met; no benefit of the LLM's
hypotheses was shown. The learner recovers less often than the historical rule at stricter factors, mostly on starts from
which a condition was removed, and its gain needs the exploration episodes. The results are in
`docs/thesis/THESIS_IMPLEMENTATION.md`, section "T15, S9e". The project owner accepted the phase as
delivered on 2026-12-31, with these verdicts (section "Owner decisions (2026-12-31, acceptance of T15)").

### T16: restriction, expansion, new outcomes and state variables

Sources: `add_outcome`, `add_state_variable` (sec. 4.4); the model restrictor and expander
(sec. 7); the coverage report (sec. 3, 9). Two cases are kept apart: admitting a variable the
environment already exports and the model left out, which the data can test; and a latent
variable, which sec. 16 lists as an open decision of the supervisor's own. Needs IR extensions
(a distribution over more than two labels, new predicates) under the byte-identity gate.
Effort: part of package X9 of the thesis plan (6 to 8 weeks for the whole package).

Carried from T15 by the owner's decision of 2026-12-31: two logs that ADR T15 required were not written, and an evaluation
was started before its pass had ended. The ADR of this phase names every record that a run has to keep, and it is verified
before the experiment that each is being written (DEBT-T15-RUN-LOGS, and the lessons in
`docs/thesis/THESIS_IMPLEMENTATION.md`, "Owner decisions (2026-12-31, acceptance of T15)").

### T17: learning from observations only

The fitter reads the true hidden states (ADR T8, decision 1). Whether the supervisor's text
asks for learning without them is not known: the loop collects a full-state export "when
available" (sec. 10), the parameter learner estimates "from traces" (sec. 7), and sec. 12.2
asks the domain owner whether full state is available only for debugging and evaluation
(question 2 of section 6). Until that is answered the phase is classed as a research extension,
kept on the roadmap, parameters first and structure after. Results from privileged states are
never presented as results of learning from observations. No effort estimate exists in the
thesis plan; the reviewer rates its research risk as the highest of the list.

Carried from T15 by the owner's decision of 2026-12-31: the same requirement on the records of a run as for T16 above.

### T16 and T17 before submission: five parts (project owner, 2027-01-01)

Adopted by the project owner on 2027-01-01 (decision O16 of
`docs/thesis/t16-t17/planning/T16-T17-RESEARCH-PLAN.md`, section 14). It amends this roadmap, so
the statement of the planning edition's README that the five parts are not in the roadmap no
longer holds. The rows T16 and T17 above are unchanged.

1. **Direction.** For T16 and T17 before the thesis is submitted, the order of work is the Core
   of `docs/thesis/t16-t17/planning/T16-T17-RESEARCH-PLAN.md`, sections 0 to 2, as an order of
   priority. That plan is the planning baseline. It is no decision record and it authorises no
   code, test, analysis or run.
2. **Parts.** The work is planned in five parts: T16A (stopping, continued revision and the
   protection of a correct structure), T16B (targeted expansion of the repair language), T16C
   (selective use of a language model), T17A (learning and diagnosis from public observations)
   and T17B (competing explanations and informative tests). A part is a unit of planning. It is
   not a phase of this roadmap and has no gate unless an accepted ADR gives it one. T16A, T16C
   and T17B are not named in the rows T16 and T17; they are recorded under those phases for the
   order of work. Where a part takes a requirement from the supervisor's text, its record
   classes it E, I, R or C.
3. **Nothing is removed.** The objectives of T16 (the model restrictor and expander,
   `add_outcome`, `add_state_variable`, a distribution over more than two labels, new
   predicates, the migration of observations, and latent variables as the open point of
   section 16) and of T17 (learning from observations only, parameters first and structure
   after) stay objectives of this roadmap. A part that ends at the level "analysis",
   "definition", "design" or "feasibility" does not close its phase, and what it leaves is
   named in its summary as deferred.
4. **No new authority.** This amendment authorises nothing. Code, a test, a result file, a
   scripted analysis of stored data, and a run each need an ADR that the project owner has
   accepted and whose Scope names them. Further work on paper needs its own decision of the
   project owner that names the work, as the decision of 2026-12-28 did. One ADR is in force at
   a time.
5. **Dependencies.** T16A needs T13 to T15 as delivered and no IR extension. The door work of
   T17A needs neither T16 nor an observation-only learner. The general observation-only fit
   keeps its dependencies: T13's score and data protocol, and a noise model
   (DEBT-T13-NO-NOISE-MODEL).
6. **Records of a run.** DEBT-T15-RUN-LOGS and the lessons of 2026-12-31 hold for every part
   that makes a run or writes a result file.
7. **Questions.** The questions SQ1 to SQ10 of the plan, section 14.2, are added to section 6
   by reference. Until SQ8 is answered the targeted expansion precedes the objectives of
   item 3 and does not replace them.
8. **Delivered on paper** (project owner, 2026-12-28): the definition of the edit Q with its
   two endpoints and its pricing condition; the four levels of "public" and one observer-public
   trigger as a design; the identifiability analysis and the exact test of the door model; the
   protection arguments of paper 1. They are designs and analyses. None is an implementation, a
   verified procedure or a result. Still due on paper: the table of what each controller sees.

The first part has its accepted ADR: `docs/decisions/T16A_REPAIR_DIAGNOSIS.md` (2027-01-01, gate
G-16A). It was delivered at the profile Minimum, with the gate met at that profile, merged (pull
request #58) and accepted by the project owner on 2027-01-02
(`docs/thesis/THESIS_IMPLEMENTATION.md`, "Owner decisions (2027-01-02, acceptance of T16A at the
profile Minimum)"). Its broader question stays open: whether a learner should stop, continue on all
data or continue on fresh data after an accepted change (O11, SQ1). The acceptance does not close
T16.

A second record was added on 2027-01-02: `docs/decisions/T16A_Q1_FIRST_ADOPTION.md` (gate G-16A-Q1). It
adds beside T16A a post hoc census on the stored evidence of T15 final: in each of the four
historical arms, the family status of the structure after the first adopted change against the
horizon. It is a count on stored units. It does not answer the broader question, it makes no
prospective comparison, and it closes neither T16A's question nor T16. It was delivered with the
gate met, merged (pull request #60) and accepted by the project owner on 2027-01-02
(`docs/thesis/THESIS_IMPLEMENTATION.md`, "Owner decisions (2027-01-02, acceptance of T16A-Q1)"). No
ADR is in force until the project owner accepts the next one.

Not decided with this amendment: a row for the five parts in the conflict table of section 5,
which was put as a separate decision; and the freeze row of section 5, which is unchanged (17 to
23 January 2027). For the planning of T16A the project owner uses 23 January as the working
research cutoff (ADR T16A, Part A). A freeze on 31 January is a proposal and a question for the
supervisor (SQ2).

### T18: temporal and asynchronous execution

Sources: duration models and active-skill state (sec. 4.1, 5), event-driven transitions
(sec. 5.2, 8.3), phase P7 (sec. 14), the temporal tests of sec. 15.2. Effort in the thesis plan:
package X10, 6 to 8 weeks, after X1 (4 weeks) and X4 (4 weeks); X4 itself depends on X1 and
X3 (4 weeks).

### T19: interaction modeling and learning

Sources: interaction fragments with a shared outcome (sec. 5.3), "interaction structure" in the
structure learner's row (sec. 7), precision and recall on injected interactions (sec. 15.3).
Inside package X10 in the thesis plan.

### T20: full evaluation

Sources: sec. 15.3 for the measures. All arms, the three DBN-learning measures, pre-registered
criteria. An evaluation on more than one domain is this roadmap's own requirement (class I);
sec. 15.3 does not state it. Effort in the thesis plan: package X11, 3 to 4 weeks.

### Requirements of the supervisor's text that this roadmap does not carry

The owner's decision of 2026-12-20 is about model learning and model maintenance. The review's
matrix also lists explicit requirements of the text outside that subject. They are named here
so that none is lost; none is dropped by this document, and each stays with the owner.

| Requirement | Sec. | Where it stands |
|---|---|---|
| RDDL export and import, and the round-trip check | 4.6, 15.2 | extension package X8 of the thesis plan (2 weeks), after the thesis |
| Generated, type-stable Julia model code and the samples-per-second benchmark | 8, 8.4 | extension package X1 of the thesis plan (4 weeks); T18 needs it first |
| The NL modules `AmbiguityDetector` and `MonitorObligationGenerator` | 6 | in no plan of the repository; the thesis plan's package X9 names "the remaining NL modules" without listing them. Not scheduled |
| A richer expression language (arithmetic, disjunction) | 4.2 | added when a domain needs it (the rule of `CLAUDE.md`); T16 and T18 are the first that may |
| DSPy optimization with symbolic and execution feedback (phase P9) | 14 | extension package X9 of the thesis plan |
| The `Translator`'s provisional model patch | 6 | the translator exists for proposals and produces no model patch. Not scheduled |
| Constraints in the model and a guard for hard constraints | 2, 3, 7 | the thesis IR has preconditions only; V1's handling was not examined. Not scheduled |
| Orchestration variants B, C and D | 9.1 | which variants the registered policies cover was not examined. Not scheduled |

## 5. Conflicts with earlier approvals

Each conflict gates the phase named. None is decided by this document.

| Conflict | Phase | Who decides |
|---|---|---|
| The `pomdp/` list of the "Thesis exception" (b) in `.claude/rules/v1-scope.md` names the modules it allows; T12 and T13 add modules | T12, T13 | owner, with each ADR |
| ADR T1, decision 5, describes the DBN view by three rules; T12 amends it: the three rules become the definition of one projection of the canonical graph. `docs/thesis/HANDOFF.md`, decision 3, fixed that view as "derived from the IR (parent sets) for validation and fitting" | T12 | owner |
| Sec. 12.1 asks V1 for "explicit declared dependencies"; the three BoxPush skills declare none and are frozen | none; recorded | owner |
| A field that tells "dependencies not declared" from "declared, none" is an in-place change of `shared/skill_ir.py` beyond the list of exception (a) | T12 | owner |
| A runtime seam for closure is not in the list of exception (c); the default suite must stay without Julia while a revised model needs a new policy. Closed by the owner's decision of 2026-12-24 (ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 8 and 9): no runtime seam is added; the session sits above the executive with one loop per episode; default tests replay a committed policy or solve in Python, and Julia solves stay opt-in | T15 | owner; decided 2026-12-24 |
| IR extensions for a third outcome in one case and for new state variables, under the byte-identity gate | T16 | owner |
| ADR T8, decision 1: the fitter reads privileged states | T17 | owner and supervisor |
| `.claude/rules/v1-scope.md`, "Still forbidden": temporal and duration models, concurrent executive execution; `docs/thesis/HANDOFF.md`, decisions 1 and 7; the supervisor's approval of 2026-11-07, which placed P7 in future work | T18, T19 | owner and supervisor |
| The owner's decision of 2026-12-20 that the plan's fallback applies to BoxPush-PO-lite, against an evaluation on more than one domain and P7's deliverable of asynchronous stochastic BoxPush experiments | T19, T20 | owner |
| The thesis schedule (results freeze in week 15, 17 to 23 January 2027) against the size of T15 to T20. Recorded by the owner on 2026-12-24: the development target is 2026-12-31 and the thesis is submitted on 2027-02-28 | T15 onward | owner and supervisor |

## 6. Questions for the supervisor

T12 to T14 do not depend on the answers.

1. **Closure.** Sec. 9.1 names the regimes E/OHD, C+E and OHD-EMA and calls them "Ron-style".
   The terms are explained nowhere in this repository. What must a closure proposal contain,
   which rules validate and commit it, and what does "OHD" stand for?
2. **Learning without the true hidden state.** Is learning from simulator states (the
   full-state export of sec. 10) acceptable for the thesis, with learning from observations
   only as an extension?
3. **Latent variables.** Sec. 16 leaves open how far structure learning may introduce latent
   interaction or outcome variables. Is admitting a variable the environment already exports
   enough for now?
4. **Phase P7.** The approval of 2026-11-07 placed durations, active skills and event-driven
   concurrency in future work. Does that stand for the thesis, with P7 as a planned phase after
   it?
5. **Domains.** With BoxPush-PO-lite moved to future work, are the two door domains accepted
   for the DBN-learning experiments of the thesis?
6. **Success.** What result would count as DBN structure learning having worked: recovery of
   injected dependencies, held-out likelihood, or the return of the executive after a
   revision?

Added by reference on 2027-01-01 (section 4, "T16 and T17 before submission: five parts",
item 7): the questions SQ1 to SQ10 of `docs/thesis/t16-t17/planning/T16-T17-RESEARCH-PLAN.md`,
section 14.2. They are put to the supervisor by the project owner.

## 7. Standing rules for every phase of this roadmap

- T10's and T11's results, scoring and gates stay unchanged.
- Known cases are regression data. They are never presented as evidence of generality or as an
  unseen test.
- Nothing is tuned to injection W4 or to any other known case, and no scoring method is chosen
  because it recovers a known truth.
- Equality of document bytes and equality of meaning are separate claims and are tested
  separately.
- Deterministic components are developed and checked offline before further LLM calls.
- The byte-identity gate of V1, the offline default suite and the frozen paths hold as before.
- One phase at a time; an ADR before code; acceptance criteria fixed before a run; a pull
  request per phase; the owner merges.

## 8. Size, assumptions and unresolved issues

**Size.** The thesis plan gives 27 to 32 full-time weeks for the packages behind T16 to T20
(X1 4, X3 4, X4 4, X9 6 to 8, X10 6 to 8, X11 3 to 4; X3 is counted because X4 depends on
it). T15 and T17 have no estimate there. For T12 to
T14 the thesis plan has two weeks of structure learning (weeks 12 and 13) and week 14 as buffer;
the reviewer's own estimate is that the three phases plausibly fit before the results freeze,
and that T15 onward does not. This is an order of work. No requirement leaves the roadmap for
that reason.

**Assumptions.**

- The skill IR stays the only authority for what a model means, and every other
  representation is derived from it or checked against it.
- The interface of a domain (types, predicates, channels, skill signatures) stays fixed until
  T16.
- The two door domains are the development and test domains until the owner decides otherwise.

**Unresolved.**

- Whether a statistical learner finds the dependency of injection W4 is not known: no learner
  exists and none was run for this roadmap.
- Whether the hybrid adds anything measurable on a domain as small as CoopGrid-Wedge-PO is not
  known.
- The six questions of section 6.
- Claim 3's LLM-only per-step baseline is still not run; it is outside this roadmap and stays
  open in the running record.
