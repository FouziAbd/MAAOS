# ADR-T15 — Closed-loop adaptive model learning in the real executive

- Status: Accepted 2026-12-24 (project owner), with targeted corrections that are resolved in
  this text (Part A, A.1 and A.6). Approved in scope: the deterministic implementation S0 to
  S8 and offline development 9a. Not authorised: live requests, validation runs, the final
  evaluation, any expenditure
- Amended 2026-12-25 (project owner), before any validation data, live request or final seed was
  used: Part A, A.7
- Amended a second time 2026-12-25 (project owner), after an independent review of S0 to S9a and
  under the same condition: Part A, A.8 and A.9
- Amended a third time 2026-12-25 (project owner), after a third independent review and under the
  same condition: Part A, A.10
- Amended a fourth time 2026-12-25 (project owner), after a fourth independent review and under the
  same condition: Part A, A.11
- Amended a fifth time 2026-12-26 (project owner), after an independent review of the corrections of
  A.11 and under the same condition: Part A, A.12
- Amended a sixth time 2026-12-26, after a fifth independent review and under the same condition:
  Part A, A.13. A.11, A.12 and A.13 are accepted by the project owner (2026-12-26), who authorised
  stage 9b, the validation, with that: Part A, A.14. Not authorised since then either: stage 2 and
  its regenerations, live requests, the freeze, the final run, any expenditure and the merge
- Deviation of stage 9b, 2026-12-27: Part A, A.15. Amended a seventh time 2026-12-27 (project owner),
  after the validation and before stage 2: Part A, A.16. One of its rows, the additional comparisons
  with S0, is informed by the validation results. The list of what is not authorised is unchanged
- Stage 2, the original pass alone, authorised 2026-12-27 (project owner): Part A, A.17
- Both regenerations of stage 2 authorised 2026-12-27 (project owner), and the registered protocol kept
  unchanged after the original pass: Part A, A.18. Both are made and agree with the original pass; stage 2 is
  complete
- The final run within its memory limits, the metadata of the live requests and the last work before the freeze,
  2026-12-27 and 2026-12-28 (project owner): Part A, A.19, A.20 and A.21
- **The protocol is frozen, and one final live pass of at most USD 30, the final run and both regenerations are
  authorised, 2026-12-28 (project owner): Part A, A.22.** Not authorised: the merge
- **The final run is made and both regenerations agree with it (2026-12-31): gate G-CN is met, gate G-CP is not
  evaluable, item 11b is missed.** Every verdict is in the running record, section "T15, S9e: the results of the final
  run (2026-12-31)". The gate, its thresholds and its data are unchanged
- **Accepted as delivered 2026-12-31 (project owner): Part A, A.23.** The verdicts stay as registered. The merge is the
  project owner's
- Phase: T15
- Baseline: `main` at `b5ad347`

This document is the single authoritative text of the phase: the decisions and, with them,
the implementation plan.

- Part A: the record of acceptance: the owner's decisions, the verified findings and the
  corrections.
- Part B: the decisions, the Scope and the Gate.
- Part C: the subtasks S0 to S9, each with its acceptance criteria and reviewer questions.
- Part D: how the work is run and reviewed.
- Part E: what must hold before implementation, and what before the protocol freeze.
- Part F: the owner decisions, made and open.

Checks made while the design was written, all read-only and none of them a registered result:
the code lines cited in A.2; the enumeration of the pool on the two true documents (6.3); the
static search for restoring operations (15.2); the scratch calculation behind the withdrawn
rate of A.3, run again on one constant sample; a few closed-form probabilities; one timing of a
vectorised resample. Not run before acceptance: tests, gates, Julia solves, LLM requests, data
generation, experiments.

## Context

T15 puts model learning into the real executive: a session above the loop collects evidence,
tests structural changes with an anytime-valid rule (R-AV), deploys a checked model and policy
between episodes, and is judged on sequential null control and on planning return.

The owner has accepted the architecture, the corrected R-AV core, the filter that leaves 3,007
swept hypotheses, the prospective predictor, α = 0.01, the fixed-benchmark mean estimand and
the separate measures of recovery and relapse. What remained were specification issues. This
text resolves them, turns the ones that need code into acceptance criteria of the subtasks, and
prepares the subtasks so that each can be implemented and reviewed on its own. No accepted
decision is reopened.

The owner's acceptance of 2026-12-24 covers subtasks S0 to S8 and the offline development
stage 9a. It does not cover the validation run, the protocol freeze, any live request, the
final runs or the merge; each of those keeps its own approval (Part E).

---

## Part A. The record of acceptance

### A.1 Owner decisions recorded (2026-12-24)

| | Decision | Where it is built |
|---|---|---|
| N1 | Supersession only as a reversible replacement that preserves supported dependents and has an explicit confirmation requirement. The consistency-only deletion rule is not approved | B, decision 7.6 |
| N2 | A record that both compared documents contradict closes that comparison segment with no statistical verdict; the record stays in the history; stage F is invoked; the restart boundary is defined | B, decisions 7.3 to 7.5 |
| N3 | The stratified bootstrap-t stays the leading primary procedure, subject to deterministic verification and calibration. The confirmatory gate is not frozen | B, decision 13 |
| N4 | After a class-B fault all statistical tests and replacement are closed. R1 and forced repair act on trustworthy complete records only. After a loss of state continuity the session waits for a clean reset | B, decision 4 |
| N5 | The 60-request development sample is deferred until the deterministic implementation and the retry accounting are complete, and needs its own approval | Part E |
| D7 | The benchmark (populations, strata, the doubles draw, the stream count by the power rule): its approval stays conditional on validated inverse witnesses and the complete benchmark manifest | B, 15.2 and 15.6; Part E |
| D12 | The gate and its items 1 to 12: the empirical null-control gates (items 1 to 3) are approved. The confirmatory planning protocol is held until calibration and validation establish its suitability | B, decision 13 and Gate; Part E |
| F1 | Withdrawal permanence needs 59 informative retained-label trials per relaxed parameter and no excluded-label occurrence. Ambiguous records are not counted | B, 7.6 |
| F2 | Two retry cycles of three attempts, serial dispatch, at most three run-wide pauses | B, 16.4 |
| F3 | Offline development 9a is approved, opt-in Julia solves on development data included | Part C, S9 |

**Acceptance (project owner, 2026-12-24).** This text, the third revision of the design, is the
authoritative T15 design, subject to the targeted corrections of A.6. The deterministic
implementation S0 to S8 and offline development 9a are approved in scope. No live request,
validation run, final evaluation or expenditure is authorised. Validation, the protocol freeze,
live expenditure, the final evaluation, implementation acceptance and the merge stay separate
approvals. All earlier architectural decisions stand.

### A.2 Code findings of the independent review, verified

| Finding | Read | Holds |
|---|---|---|
| Entry identifiers depend on the preceding head | `pomdp/patch.py:998-1000`: `entry_id(head, operations)` is the sha256 of both | yes |
| Split-case identifiers derive from the entry | `pomdp/patch.py:1222`: `new = f"{w.eid}.{i}"`; `IdMap.created` holds `<entry id>.<i>` | yes |
| Replay recomputes the entry identifier | `pomdp/patch.py:2219`: `eid = entry_id(lineage.head, ops)` in `_run` | yes |
| So a replay without an unrelated earlier change renames a case that a later change names | follows from the three lines | yes: a false dependency unless identifiers are mapped |
| `NarrowCase` and `AddEffect` are the direct inverses of the two removals | `pomdp/patch.py:1246-1255`, `1675-1685` | yes |
| `better` at factor 1 still carries the structural price | `pomdp/score.py:1047-1055`: `exact_order` multiplies by `x.cost` and `y.cost`; `better` (1078-1084) reaches it through `weight_order` (1069-1075) | yes |
| The public observation holds visible literals as well as channel symbols | `domains/cooperative_grid_wedge_po/observation.py:50-63`: `encode` returns visible positions and the door state with the symbols; `pomdp/binding.py:67-73` builds the canonical name from both | yes |

### A.3 The preliminary calibration figure is withdrawn; its cause is established

A preliminary calculation made while the design was drafted gave a rejection rate of 0.053
for the independent review's rare-loss null. It was an artefact of scratch code and is not a
result; the preliminary table it came from is withdrawn. The cause was reproduced with the
same code path: the code tested `V > 0` in floating point, and the variance of ten equal
values 0.01 came out as 3.3 × 10^-37, not 0. A sample with no loss (probability
0.99^300 = 0.0490) therefore counted as evaluable, its statistic was about 10^17, and it was
counted as a rejection. The same residue turned the +∞ of a resample that omits the loss into
a large finite number.

With zero variance detected exactly and infinite values kept, the independent review's case
analysis
applies. For 30 starts of 10 units under that null: no loss, not evaluable; one or two losses,
an infinite quantile; three or more, an estimate at or below zero. No sample is rejected. S7
fixes this by fixtures; it is an expected value from analysis until then.

### A.4 What analysis already shows about rare losses

A sample without a loss unit looks like a clear gain to a procedure that takes its scale from
the sample alone, as the studentized statistic of decision 13 does. Under a null of small gains
and rare large losses, the rejection probability is therefore at least P(no loss unit in the
sample) × P(rejection given such a sample). For the independent review's stress null (+0.009
and +0.011 with probability 0.495 each, −0.99 with 0.01) a loss-free sample has a studentized
statistic of about 170 and is rejected, so the expected rate is close to (1 − q)^N:

| Units N | 100 | 300 | 368 | 450 | 600 | 736 |
|---|---|---|---|---|---|---|
| Loss rate 0.01 | 0.366 | 0.049 | 0.0248 | 0.011 | 0.0024 | — |
| Loss rate 0.005 | 0.606 | 0.222 | — | 0.105 | 0.049 | 0.025 |

When the sample holds at least one loss unit the bootstrap-t is conservative: a resample omits
a given loss with probability near 0.35, which puts the 0.975 quantile out of reach.

Consequence, stated before any run: at these loss rates the smaller designs are not expected
to meet a calibration standard at 0.025, whatever reference distribution is used. The exposure
floor (368 units at a loss rate of 0.01, 736 at 0.005) is a necessary condition and does not
establish calibration. The independent review gave analytical lower bounds under null C5 that
exclude further designs. They, the candidates that remain and the registered response are in
decision 13.6.

### A.5 Where each remaining issue is resolved

| Issue raised in the owner's review of 2026-12-24 | Resolution | Part B |
|---|---|---|
| Supersession can remove a supported repair | replacement: an own provisional transition; opens only when every other active change is permanent and the relaxation has no dependent; restoration and permanence defined | 7.6 |
| Replayed identifiers create false dependencies | an immutable event log, a rebase map from original to replayed identifiers, a separate active lineage; a dependency is declared only after identifiers are resolved | 7.1 |
| Failed transactions | transactional and durable state listed item by item; the segment is frozen during a look and the boundary is published after a successful deployment; the cap is a status of its own | 7.5, 7.7 |
| Empty sweep; parameter invariant on unions; normalisation in the proof; provenance of duplicates; scope of 0.0005 | each stated | 2, 3, 6.3 |
| Primary procedure: fixtures, quantile convention, stress null, designs, standard, evaluability, start-level analysis, power edge cases, workload | each stated; staged verification with a benchmark and a ceiling | 13 |
| Item 9; superfluous parameters; p-values, ties, Holm, Bonferroni; starts with too few pairs | an unpriced predictive comparison; extra parameters reported apart; definitions completed | 14 |
| Live null control and retries | one event per registered unit, counts and bounds, no complete-case interval; one retry policy with its ceiling | 16 |
| Inverse witnesses; failed witness; B and O are screening classes | direct witnesses through the real validator; rule for a failed or unverified witness | 15.2 |
| Visible literals in the observation view | the view holds the canonical public observation; four tests | 9.2 |

### A.6 Corrections of the acceptance (2026-12-24), and where they are

Each is mandatory. None changes the accepted architecture.

| Correction | Where |
|---|---|
| S1: a touched parameter with no trial has the maximised factor 1; an empty pool has no entry; a predictor that met an impossible record stays 0 on its segment; enumeration cases with reachable crossings, and broken implementations the tests reject; the first-adoption event recorded apart | B 1.5, 2, 3, 5; S1 |
| S1: the reference-model test in three parts: fixed-parameter kernels; the integrated likelihood against exact Beta values; invalid calls, goal states and refusals against the planner's conventions | B 1.2; S1 |
| S2: permanence at 59 informative retained-label trials; identified, ambiguous, excluded-label and missing counts; classification under the rebased counterfactual; what the count does and does not show | B 7.6; S2 |
| S2: one canonical replay projection with the withdrawal as a tombstone; rebasing of parameter names; the regression case of a reused name | B 7.1, 7.6; S2 |
| S2: one R2 rollback in a look; W as a narrow authorised exception; the restoring-split witness run early | B 7.5, 6.2, 7.6; the witness in S2, item 12 |
| S4 and S5: the acyclic transaction receipt; recovery; tampering tests; value modes; the bound reference policy; `AlphaVectorPolicy.check` kept; the solver input schema and cache namespace; policy kinds | B 8; S4, S5 |
| S5 and S6: paired executions with equal public histories and different hidden completions | B 9.2; S5, S6 |
| S7: the floor is 368; designs excluded by analysis; the candidates that remain; selection order and fallback fixed before validation; no seed search | B 13.6, 13.7; S7 |
| S7: overflow; constant and balanced samples; ranks at both bootstrap sizes; exact C5, C7 and C8; probability mixtures; nonpositive loss sizes; checks after each adjustment; the allowance as a sensitivity analysis; the benchmark at the largest design; the secondary endpoints | B 13.2 to 13.7, 14.3; S7 |
| S8: the benchmark manifest; the ceiling of 16,137 attempts under serial dispatch; a durable round counter; triggers and budgets of L and H0; empty or truncated answers against transport failure; what may continue in a pause | B 15.6, 16.4; S8 |
| Workload: 266,163 solve opportunities over three passes; costs remeasured; four manifests; timing and path metadata apart from byte identity | B, Workload and budgets; the manifests and the metadata in B 15.6 and S8, item 9 |

---

### A.7 Amendments before validation (project owner, 2026-12-25)

Made during S8. At that time no validation data had been generated, no live request sent and no
final seed used, and no result of a learner was used to choose any of them. What was known is
named in the column "Reason". The passages of Part B that change are marked "A.7" there.

| # | Amendment | Before | Reason | Consequence for the claims |
|---|---|---|---|---|
| 1 | **Item 8** counts a unit when the learner *introduces* an incorrect edge. For the deployed model M, the start S and the true model T, with E(·) the edge set of the structure view: the unit is an event when E(M) \ (E(T) ∪ E(S)) is not empty at any look, provisional changes that are rolled back later included. The same definition holds for both arms (14.1, 14.3) | an edge of M that T does not have, wherever it came from | A static finding on the start documents: 28 of the 48 gated injected starts have an edge that the true document does not have (4 of 10 singles and 13 of 20 doubles of stratum E; 4 of 8 R2 singles; 7 of 10 mixed doubles; 1 of the 11 regression rows; none of the 5 null starts). There the first definition is met before a learner has acted, in both arms, so it measures how early the start's own error goes | Item 8 supports a statement on edges that a method adds. It says nothing on the errors of the start that a method leaves in place. These are reported beside it: the inherited edges, their removal and the look of it, and the first definition as a descriptive measure. Limit: a correct partial repair can uncover an edge that the second removal of a double was hiding, and it counts as introduced. This holds for 2 of the 60 documents that undo one removal of a drawn double (11 of 306 over all 153 pairs), and for both arms alike |
| 2 | **The screen** (15.3) searches every sequence of at most two admissible repairs of the forms F1 and F2, whatever the order in which stage F would choose them | "an exhaustive search over the admissible stage-F repairs", which can also be read with stage F's own order | 15.2 asks for "some sequence" and says that what the registered order reaches is a criterion of no stratum; the form of a repair (6.2) decides whether it is admissible | Stratum B holds the starts that the repair language can make consistent with the screening evidence, not those that the learner does. A narrower reading could only move starts from B to O. Items 5 and 12 are the ones that read stratum B. On development data, 100 explorer episodes of one stream for each of the 171 Jam starts with an R2 component (the screen itself has 2,500), 4 doubles are B here and O when stage F's own two choices are followed |
| 3 | **Incomplete** (16.2, 16.4) is a word on a unit under one arm: H1 is incomplete when a request of H1 has no answer. A request of L or H0 that failed does not count in item 2, unless H1 made the same request: a unit sends each distinct request once, so its failure leaves every arm that made it incomplete, H1 too | "its unit is incomplete" | 14.3 speaks of a unit "incomplete in either arm"; item 2 is a statement on H1 | Item 2 is about H1 alone. A unit incomplete in one of the two arms of a comparison leaves both arms of that comparison, and no other. One outage can hit several arms: the units that more than one arm lost are listed, and no independence between units is claimed from completeness (16.3) |
| 4 | **The verifier has two modes** (decision 8), and the caller chooses. Production, the default, is for runs on validation and final data: it needs the benchmark manifest, the committed file `approved.json` that names the sha256 of that manifest for the set, and the policy files, and every policy must be `julia-bound`. Fixture mode is for runs on development and synthetic data: it admits `test-qmdp`, and its report has no verdict of the gate | the verifier refuses every policy that is not `julia-bound` | the default tests are offline and need runs whose policies are QMDP fixtures | None on a result: the verifier reports verdicts of the gate in production alone. The results file of the evaluator has them for every run, and on data other than the final set they are no statement on the gate. Nothing a run says about itself chooses the mode. A run that gives itself another set is refused in production, and as a fixture it has no verdict |
| 5 | **The open loop on validation** runs S1 and the historical order at the factors 19, 100, 10^3 and 10^4 on the 200 units of G500 to G539 (15.4, 15.5) | the arms were not named | 15.4 registers the operating characteristics of the historical order beside those of R-AV; on correct models they otherwise rest on 25 null units | Diagnostic: shares of units with a structural event, set beside each other. No method, threshold, horizon or weight is chosen from them, and no gate item reads them. Final B has S1 alone |
| 6 | **START does not run on validation** (15.5), and neither does T | the table of 15.5 lists P, S1 and S1h, and 15.4 adds the four factors; the first draft of the manifest had START as well | the text; none of the five registered purposes needs START | None. The cache of evaluations stays keyed as decision 8 says |

The benchmark manifest (15.6) also holds what every run is computed with: the step budget of the
executive, the values of the true model for arm T, and the solver settings with their digest. The
verifier compares a run with them. Until then a run could state its own budget.

### A.8 Amendments after the independent review of S0 to S9a (project owner, 2026-12-25)

No validation data had been generated, no live request sent, no final seed used and stage 2 of the
calibration not run. No threshold, sample size, seed, population, estimator or gate item changes.
The passages of Part B that change are marked "A.8" there.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **Four readings of S8 are accepted**: the labels `E` and `mixed` in the text of the draw, with sorted identifiers and one draw without replacement; the big-endian reading of a seed; one draw of the parameter values for a generated model, held over its ten sampler streams; and the validity check of a generated model, with row 2 | 15.1, 15.5, 15.6 | as implemented |
| 2 | **What removes a generated model.** Only a deterministic, documented violation of the validity rules of the generator does: a problem that `pomdp.generation.rule_problems` or `generation_problems` names, or a refusal that the typed representation itself raises when the document is loaded. Any other exception stops the run | 15.6 | A refused model is reported with its identifier and the exact reason. All ten of its streams leave the denominator, nothing is drawn in its place, and the count allowed is taken again at the units left |
| 3 | **The backend's limit of 200 primitive steps** is kept. Reaching the 200-primitive-step backend limit is recorded separately. If execution halts before a draw and the record is complete, classify a resulting fault as class A. If a draw could be missing, classify it as class B and close statistical testing for the unit. Retain the complete prefix, apply the registered return rule, report counts by collection phase and arm, and do not rerun the episode | decision 4 | The limit is not the executive's budget of 50 attempts. It holds for learning, screening, evaluation and held-out episodes. An episode that ends normally with a complete record keeps its status. The largest count in 86,360 development episodes is 112, which does not show that the limit cannot be met |
| 4 | **The ceiling of the statistical study** is 10 processor-hours in total, in the place of 8 | 13.5, S7 | The registered calibration and power procedures stay as they are. The processor time of every worker counts, over all runs of the study. Work that does not fit in what is left is not begun. The forecast is 7.62 processor-hours, and 8.43 at the excess that stage 1 showed; 1.78 are used |
| 5 | **A member of the Holm family that fails its calibration or is not evaluable** keeps its place and enters with p = 1. The family has seven members whatever happens. There is no confirmatory claim on such a member; its reason is reported and its estimates are given as exploratory. Item 6 needs its own calibration. When item 4 has no selected design, or when item 6 fails its calibration, G-CP is not passed | 14.3, Gate | Two cases are kept apart. A calibration that was run as registered and fails the standard is a scientific result and is reported. Evidence of a calibration that is missing, malformed, incomplete, inconsistent or cannot be verified is a failure of integrity: the verifier refuses the confirmatory result |
| 6 | **The selected design is bound to its evidence.** The protocol of the final run holds the rows of the calibration and of the power study, and the design is the first candidate in the order of 13.6 that they pass. A design that a run states and its evidence does not give is refused | 13.6 | the order and the rule of 13.6 are unchanged |
| 7 | **Implementation adequacy** is a verdict of its own beside items 1 and 2. It is met when every one of the 200 registered units has, under the arm of the item, at least one scheduled look whose deployment was published. A pass of item 1 or 2 without it is reported as qualified: it is not evidence that adaptive operation worked | 16.2, Gate | Measure, denominator and threshold of items 1 and 2 stay. A unit in which no scheduled deployment succeeded stays in the denominator, is listed, and is neither replaced nor run again. Successful and failed looks are counted apart. Item 3 deploys nothing; its units have to show the whole registered evidence instead (row 8) |
| 8 | **The evidence of an open-loop unit** is recorded and checked: the model, its values, the sampler, the seed, the number of episodes and, at every scheduled look, a digest of the evidence that the rule was given. A run without it cannot be judged | 15.6 | the verifier draws the evidence again and compares |
| 9 | **The screen has one identity**: the benchmark, the set, the starts with the digests of their documents, the streams, the seeds, the sizes of the collection and of the evaluation, the solver settings and the code of the procedure. A stored row is used again only under the same identity | 15.3 | a screen of another benchmark is not continued |
| 10 | **The reference policy of arm T** is named by its sha256 in the benchmark manifest, with the sha256 of its comparison with the frozen policy. Every deployment of T is compared with it | decision 8, 15.6 | T deploys the file of the protocol and not a new solve |
| 11 | **An explorer episode has no policy.** Collection for the screen and for the held-out sets carries no policy at all and refuses a question for one | decision 8 | the explorer did not ask its policy before either: a test policy stood in its place |
| 12 | **An empty or cut completion** gives no operation in any arm. The stored line keeps what the provider returned, the request is not sent again as a transport failure, and the replay reads it the same way | 16.4 | the text of a cut completion is not read, also when it happens to hold a complete object |
| 13 | **What makes a live pass complete.** The ledger and the stored answers are compared with the requests that the registered triggers and rounds require when the pass is replayed, and with the rows that the evaluation reads. A ledger that agrees with itself does not show that every required request was made | 16.4, 16.5 | a failed request that is left out of the rows is found, and item 2 counts its unit |
| 14 | **One approval of the live budget**, complete and costed, after validation. Its ceilings are at most 5,376 logical requests, 16,137 provider attempts and three pauses, and it states a limit in money with the prices behind it. An interruption resumes under the same authorization with its counters. A ceiling that is reached stops the run: there is no raise, no reset and no evaluation of an unfinished pass, and the answers and the ledger are kept | 16.4 | the sample of at most 60 requests on Jam keeps its own approval |
| 15 | **The authorization has an identity and one account.** The identity is the digest of the approval, the set, the benchmark, the protocol, the canonical live folder and the ceilings. The account is kept outside the live folder, under a lock, and is the authority on what was spent. A request, an attempt and the most it can cost are reserved before it is sent; an attempt that an interruption left open keeps its reservation. A live folder that does not agree with the account is not continued | 16.4 | the canonical live folder is named in the manifest |

*Trust assumptions of row 15.* On one machine and for one user, the account protects against
accidents and against a second budget by a second folder, checkout or process, a copied or older
ledger, or a deleted folder. It does not protect against somebody who removes or sets back the
account and the live folder together. The provider's own statement of what it billed is the
outside check and is compared after the run.

*Row 7 against the accepted text.* The rule changes no item: what items 1 and 2 count, the 200
units and the 4 events stay, and a unit without a successful look is still no event by itself. It
adds a second statement that the first cannot make, because a unit that deploys nothing cannot
depart. It is therefore recorded as an addition and not as a change of a gate item.

### A.9 The second version of the benchmark manifest (project owner, 2026-12-25)

Nothing had been run on validation or final data. No population, selected double, seed, stream
allocation, arm, unit, threshold or hypothesis changes.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **The manifest has a second version**, `docs/thesis/results/t15/protocol/benchmark_v2.json`, in the format `maaos-t15-benchmark/2`. The first, `benchmark.json`, stays as it was committed | 15.6 | sha256 of the first: `c51d74f4c9cfc66ddd93bdc8959c9e8efe08bb006aebc3fd6e02c7e226fd8b86`; of the second: `031d08febba4e24a2e6241ff65c9688e4d555ca4eb4e8486a115eaa5251ccd65`. The second names the first with its digest, the reason and the entries that differ. The runner and the verifier read the second format alone and refuse the first; neither falls back |
| 2 | **What differs**, for A.8: the text on an invalid generated model (row 2) and on the evidence of an open-loop unit (row 8); empty places for the episodes of the screen (row 3) and for the evidence of the calibration (row 6); the reference policy with its comparison (row 10); the live folder and the ceilings of 16.4 (rows 14 and 15); the format and the link to the first version | 15.6 | A default test compares every entry of the two files and finds these and no other |
| 3 | **Development archives** follow the same rule. The committed ones, `development/`, stay as they are. If the raw format of the corrected code cannot hold them, new ones are made by the same commands and the same seeds and stored beside them under another name | S8, 9a | The cause and the relation of the two are in the running record. Development data are no evidence on a method |
| 4 | **How an invalid generated model is recognised** (A.8, 2). The text of an exception is not read. A model is refused when a rule list names a problem, or when a `raise` statement of the typed representation itself raised a plain `ValueError` with no other exception behind it. Anything else stops the run: a `MemoryError`, a `RuntimeError`, an operation that failed inside the representation, a failure of the infrastructure, and any case in which the two cannot be told apart | 15.6 | The denominator of item 3 gets smaller for a broken rule alone. The verifier applies the rule again with its own code |
| 5 | **The figures of the statistical study**, in processor-hours. Used: 0.914 and 0.863 for stage 1 and 0.030 for stage 0, which had not been counted, together 1.807. Still to run, by the forecast of stage 0: 5.84. Total 7.64, and 8.50 when the rest costs what stage 1 cost over its own forecast (0.9140 against 0.7971, a factor of 1.147) | 13.5; A.8, 4 | A.8 gives 1.78, 7.62 and 8.43. It left out stage 0 and rounded that factor to 1.14; 0.914 over a rounded 0.80 gives 8.45, and no rounding gives 8.47, before stage 0 is counted. The ceiling of 10 is not affected |

### A.10 Amendments after the third independent review (2026-12-25)

The third independent review read the tree at `23cf609` and asked for changes. No validation or
final data had been generated, no live request sent, stage 2 of the calibration and the power study
not run, and nothing approved for a run. No threshold, sample size, seed, population, arm,
estimator, null family or gate item changes. The passages of Part B that change are marked "A.10"
there. The project owner decided rows 1 and 2 (N3), accepted the five readings of row 11, and asked
for the corrections and for the command of row 8. The other rows, 13 to 15 among them, say how that is
carried out. They are put to the owner with the pull request.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **Implementation adequacy has a second condition**, for S1 (item 1) and H1 (item 2) separately. It is met when (a) every one of the 200 registered units has a published deployment at one scheduled look or more, as in A.8, 7, and (b) no scheduled look and no look after an event failed after it had decided a structural change | 16.2, Gate | The events of items 1 and 2 are counted as before: the union of the departures and, for H1, the incomplete units. All 200 units stay; none is replaced, left out or run again. Every such look is listed with its unit, its end and the stage that failed. A criterion that is met without adequacy is a qualified pass, and G-CN carries the qualification. A miss stays a miss. A deployment that succeeds later does not take the failure back. Item 3 deploys nothing and has no such condition. A qualified pass is not evidence that adaptive operation worked: the criterion, the adequacy and the qualification are three statements and are reported as three |
| 2 | **What a structural decision is**, and what is kept of it. An event of a look is one when it adopts a change, opens a withdrawal, or is a status after which the document of the head is another one: a rollback, a change withdrawn with it, a replacement or its reversal. A refit is none, and neither is a status that leaves the document as it is. Each event is judged alone, so two that cancel are two | 7.7, 14.1 | For a look that failed the journal and the raw row keep the digest of the document before the look, every event with its operations, the digest of the document after each event, the stage and the status. The raw row is compared with the journal on the disk. The verifier applies the events to the log of the unit again and computes the documents, the count and the status itself. That such a look decided nothing else than what is kept, and that no look after an event is missing from the row, it takes from the runner: the runner compares the row with its journal, and a run made again shows it |
| 3 | **The raw evidence is kept by look** (format `maaos-t15-raw/3`): the counts of the records between two looks and not one count for the unit. For an arm that asks a language model also the records of every episode in their order. For every stop of an episode it says whether the initial state had been recorded | 9.2, 14.1, 16.4 | From it the verifier computes: the values of every deployment and not of the last one alone; the status of every look, failed ones included, from the records that the head contradicts; and the triggers of 16.4, that is a greedy episode without the goal and an observation of probability 0 under the model in force, with the schedule of exploration, the windows and the rounds. The list of triggers that a run reports is compared with these. The tables file of every deployment is compiled again from its document and values. The learner reads nothing new |
| 4 | **The contents of a screen row are checked**, when it is written, when it is read again and by the verifier. Its tallies follow the rules of every other tally. Each gap is computed again from the attempts of the 1,000 evaluation episodes behind it, the deployed values from the counts of the explorer records, and the stratum of a start with an R2 component from the same records (format `maaos-t15-screen/2`) | 15.2, 15.3 | A row keeps the records by stream, the two deployments of a stream with their values and the digests of tables and policy, the attempts of every evaluation episode, and the repairs that put a start in B |
| 5 | **The bound on a gap.** With rewards step −1/50, goal 2, `ClearJam` −3/20, discount 49/50 and budget 50, an episode returns at most 1.98 (the goal at the first attempt) and at least −5.4046 (50 accepted attempts of the most expensive skill, no goal). A mean of returns lies between the two, so a gap lies in ±7.3846. The bound is computed exactly from the document. Two deployments with the same tables and policy have the same attempts, so the true start against itself has gap 0 | 15.3, 13.7 | The bound refuses the impossible and says nothing of the plausible, which row 4 is for. L_max of 13.7 is this range |
| 6 | **The screen is handed over as files.** The screening command writes the rows in their order in one file, and a header with the digest of every row, the digests of the code and the commit it ran at. A separate command that opens no seed and solves nothing reads the committed files and the evidence of stage 2, and writes the screened manifest. The screening command does not take evidence of a calibration any more | 15.3, 15.6 | The code of the rows is compared with that of the commit in the header and not with the working tree, so that a later change of another part of the code neither invalidates nor redraws a screen. Beside the empty places of the approved manifest the screened one has one more entry with the digests of the header of the screen, of the study input and of the evidence of stage 2. All of them are committed in one folder, and the runner and the verifier read the files behind these digests, both of them also before anything of a final run is made or evaluated |
| 7 | **The power study is verified draw by draw.** From the input, the plan and the registered seeds the verifier makes the outer draws again, with its own code, and gives each its kind under each construction. A rejection belongs to the draw at its position | 13.7 | It does not make the simulated samples again. What it establishes is the population of every draw, whether it exists, and that the selection follows from the stated rejections. The rejections themselves are established by regenerating the study |
| 8 | **The input of the study is computed by a command** from the committed files of the validation run and of the screen: for each planning-relevant start of E in order the five streams, return of S1 less return of P at the horizon on the same 500 evaluation seeds, L_floor from P's returns, L_max from row 5. The verifier computes it again. The command does not run the study | 13.7, S9 | The order is: approval of the manifest for validation; the validation run and the screen, committed; the study input, committed; the owner's approval of stage 2, which names the digest of the input; the study; the screened manifest; the costed proposal for the live pass; the protocol freeze. Each approval is separate. Stage 2 comes before the freeze, because the frozen manifest holds its result |
| 9 | **The limits of a live pass hold on its last cycle too.** Before a request is sent, the bytes of its messages plus an approved allowance for the provider's template must not exceed the approved prompt tokens, since a token stands for one byte at least. Token counts are whole numbers from 0 up, or unknown; anything else is a defect. After every cycle, on recovery, before the end and at every reading the tokens and the money are compared with the approval | 16.4 | A breach, a ceiling and a defect are terminal: nothing is sent, resumed, ended or evaluated after one, and the files stay. An unknown count keeps the full reservation of its attempts. A cut of the process is no breach and can be resumed under the same approval. A pass that uses its allowance exactly and has nothing left to ask ends normally. A check after an answer does not undo what the provider charged |
| 10 | **The ceiling of 10 processor-hours is enforced while the work runs.** One account, under a lock, outside the repository. Work is cut in batches, each reserved before it begins. The processor time of the workers is read while they run, they are stopped before the ceiling less a margin, and what was used is written down as it goes. A total above the ceiling is terminal also when nothing is left to do, and evidence with such a total is refused by both readers | 13.5 | It is not a physical limit: between two readings each worker is taken to use one processor at most, for which it is set up with one thread, and the margin covers their number times the interval. A worker with more threads is seen at the next reading and is not covered. The registered samples, seeds and procedure do not change. When what is left cannot hold the registered procedure, the work stops for the owner |
| 11 | **Five readings of the second review are accepted**, with these additions. (1) Under incomplete live units the calibrated design stays; the paired sizes, the incomplete units by arm, start and cause and an analysis of what the missing pairs could change are reported. (2) A cut or empty answer gives no operation, counts as answered, and allows the one revision; there is no third turn. (3) An answer above the assumptions stops the pass, the last one too. (4) A pass stopped by a ceiling is not evaluated. (5) The triggers are computed from the evidence (row 3) | 14.3, 16.3, 16.4 | *The analysis of the missing pairs* for 11a and 11b, descriptive, with equal weights of the starts at their registered sizes: the estimate with the incomplete units as they ran; the least and the greatest estimate when every missing difference takes the end of its range (row 5 for the return; the time from the first look to the horizon for the other); and the common missing difference at which the estimate is 0. The arm that needs no answers is compared between complete and incomplete units. The limit of 5 percent does not show that a result is unbiased |
| 12 | **Item 3 states why** it is not met: more events than the limit, or so few units left that no number of events could meet the criterion, which needs 59 | 14.3, 15.6 | The first is a result on the rule, the second is none. When every model is refused no unit is left at all, and the item is not evaluable. The cutoff and the verdict stay |
| 13 | **Stage 2 is run by a command that needs its own approval.** `approved.json` can have an entry for the study, the sha256 of the committed study input. The command refuses without it, when the input is not the one that the committed validation run and screen give, and when the code is not the committed one. It opens no seed of validation or final data | 13.5, 13.7, S9 | The entry is a fourth kind beside the manifest for validation, the manifest for the final run and a live budget, and none implies another. The command writes the evidence once, for the owner's review, and is not begun when its folder or the committed files have evidence already; the command of row 6 makes the manifest from it later and needs the same entry. That the evidence came from this command is not shown by the entry, but by a regeneration (row 7) |
| 14 | **What a finished batch of the study gave is kept beside the account**, under a digest of the procedure, of the versions of Python and numpy, and of the jobs with their input. It is written before the batch is charged; a launch after a cut takes it from there and does not compute it again, unless the study is over | 13.5 | A block and a draw are functions of their registered label, so a study with a cut gives the evidence of one without, apart from the hours. Without this a cut late in a study at the largest sizes would not leave enough of the ceiling to begin again. The kept files and the account guard against accidents and not against somebody who changes them: a changed count is found by a regeneration alone |
| 15 | **The open loop has a control with known errors, and is made again when it is evaluated.** Item 3 counts the changes of correct models, so a rule that never changed anything would meet it. The same code is run on every development model with each of its removals (15.2) as the start and the episodes of the whole model as the evidence. On a registered set the command of the evaluation makes every row of the open loop again and refuses a difference. No file of the run says that this was done, and the check of the committed files alone does not do it | 14.3, 15.4 | The control is on development data and descriptive, with no threshold. The episodes are drawn among the calls that the model allows, so a removed precondition leaves no trace in them and no change is expected there: such an error is outside what this evidence can show. The verifier establishes the model, the sampler, the seed, the evidence and the agreement of events and heads by its own code. That the rule was applied at every look is established by the same code run again, and not by a second implementation of the rule |

*An open point of stage 2, for the project owner.* The account holds one run. At the largest sizes
one run of stage 2 and of the power study is forecast at 5.84 processor-hours, 6.70 with the
measured excess, on top of the 1.807 used. The two regenerations that research-integrity rule 6
asks for before a result is reported are not in the forecast of 13.5 and do not fit under the
ceiling of 10 at those sizes. What the verifier establishes without them is in row 7. How the
rejections are regenerated, and under which allowance, is decided before stage 2 begins; nothing is
changed here. (A.11, 10 has the mechanism; the allowance is still open.)

*Two readings of 13.7, to be confirmed with the approval of stage 2* (accepted since, A.11). The code had them before this
amendment, and the verifier has them too. The population (c) is scaled from any positive mean, since
the limit of 0.005 is written for (a) alone. A value that the shift of (a*) moves to exactly 0 counts
as a zero in the mixture of (d). Neither has been used on data.

*The manifest.* None of these rows needs other bytes of `benchmark_v2.json`. It stays the manifest
that is proposed for validation; its sha256 is in A.9. It is accepted in principle by the project
owner and not approved: no approval file exists.

*The development archives.* The raw format of row 3 cannot hold the runs of `development_v2/`. Under
A.9, 3 the same runs were made again by the same commands and seeds as `development_v3/`, and the two
earlier versions stay as they were committed. (Under A.11, 1 the same holds of `development_v4/`.)

### A.11 Amendments after the fourth independent review (2026-12-25)

The fourth independent review read the tree at `134d5c9` and asked for changes. No validation or
final data had been generated, no live request sent, stage 2 of the calibration and the power study
not run, and nothing approved for a run. No threshold, hypothesis, estimand, sample size, seed,
population, stratum rule, arm, family or gate item changes.

*Decisions of the project owner.* The technical direction of A.10 is accepted, subject to the
corrections below; rows 1, 2 and 11 stay as decided. The two readings of 13.7 at the end of A.10 are
accepted before any validation outcome was seen: (c) is scaled from any strictly positive retained
mean where the scaled values stay in the range, else shifted, and the limit of 0.005 belongs to (a)
alone; a value that the shift of (a*) moves to exactly 0 belongs to the mass at zero of (d), and a
start takes a loss only with a nonzero value and a positive loss size. `benchmark_v2.json` stays the
candidate, not approved. The ceiling stays 10 processor-hours. A study needs an original pass and two
regenerations that compute everything again; their allowance is decided when the design is known.

The rows below carry the corrections out. They are put to the owner with the pull request.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **Every episode of every collection has its own line** (formats `maaos-t15-raw/4` and `maaos-t15-screen/3`): how it ended, the attempts of the executive, the completed ones, and the primitive steps of the backend. It holds for the learning, evaluation, held-out and screening episodes | 9.2, 14.1, 15.3 | The line is counted at the boundary of the episode, and not from the records or the attempts that are stored beside it. One primitive step is not one attempt: a walk takes many or none, a refused call takes none. What must hold is what the executive can do. At most the budget of attempts, and at most one of them without its result, by a fault of class B. The goal reached means that the last attempt arrived. The budget exhausted means exactly 50 attempts without the goal. No plan means fewer, without the goal. A fault of class A comes after complete attempts, fewer than the budget, and never after the goal, since the loop tests the goal first. A fault of class B can come after a goal that was observed, which then counts. No primitive step without an attempt that the backend accepted or whose result is missing; a pull, a shake and an inspection that were accepted take one each, an arrival takes one at least, and a walk visits no cell twice |
| 2 | **The records of a collection have a sum of digests**, taken from the trace of each episode before anything is pooled: the sha256 of every record, added modulo 2^256, for each look of an arm, each stream of the screen and each held-out set | 9.2, 14.1, 15.3 | The readers compute it from the stored records and their counts. A record that is missing, too many, counted wrongly or stored under another number is found, also when others are left. It is a check against defects of writing and pooling, and no protection against somebody who computes it again. That the trace itself was the backend's is shown by running the episodes again, and not by a file |
| 3 | **What a record can be** (A.12, 2). An initial state is one of those of the fixed problem: its observable part with one of the hidden completions. Every other state consists of facts of the declared predicates and objects, every call is one of the model, every symbol one of its channel. The records of a collection form episodes: no state is left more often than it was reached, no step leaves the goal, and the arrivals are those that the lines of the episodes tell | 15.3, 14.1 | Nothing is asked of a record that a start could decide. A record that contradicts a start is the evidence that the learner is for, and is accepted. It is not asked either that the true model allows a step: the backend is the authority of what happened. A refused attempt, an episode without an attempt, and the complete prefix of an episode that a fault ended stay evidence |
| 4 | **The attempts of an evaluation episode agree with its line**, at the index less the first index of the evaluation. An episode that a fault ended before its initial state has no attempt and the whole completion charge | 11, 14.1, 15.3 | It is checked when the evaluation is written, when the runner reads a run or a screen, by the verifier, and by both computations of the study input. A run that fails gives no study input |
| 5 | **Two evaluations of a unit with the same document, tables file, policy file and seeds have the same episodes** (A.12, 1), line by line, but for one that a fault ended in either | 8, 11 | The tables file holds the fitted values. The key of the cache (decision 8) is not changed: two arms whose deployments differ in their log are evaluated twice, and then compared |
| 6 | **An evaluation is published whole or not at all** (A.12, 4). The seals of the protocol, the raw files and the deployments are checked before anything is computed. The metrics are made in a folder of their own with a copy of the raw files, the verifier passes there, and only then the files are put beside the raw ones, the manifest of the metrics last. A run is evaluated when it has that manifest | S9d, S9e | A failure, or a process that is killed in the middle of a write, leaves the raw files ready for the next try, and what was made is kept under `failed/` with the reason. A published result is never replaced. On a registered set the raw files have to be, byte for byte, the ones committed for that set, and the stored answers have to be committed and their pass ended. An *original* evaluation finds no metrics there. A *regeneration* is asked for by name, finds them, and has to give the same bytes; its own files need no commit |
| 7 | **A run is bound to the code that makes its evidence.** `implementation.json`, sealed with the protocol, has a digest of every group of source files that a run loads: the learner, admissibility, confirmation, the session, the harness, the evaluation, the arms of T14, the generator and sampler, the runtime, the domains with their backend, and the scripts of the solver; and the versions of Python and numpy | 9.2, 16.3, S9 | It is compared when a run begins and resumes, before a finished unit, the work of an unfinished one or a row of the open loop is used, by every worker when it starts, between the live pass and its replay, and before an evaluation. A difference stops the run and touches no file. The way on is the code of the commit that the file names, or the owner. Since the file is one of the raw ones, a regeneration of the raw files from an empty cache is made at that commit too. Documents and tests are not in it, and neither is the verifier, which checks evidence and makes none. A test compares the list with the modules that a run loads. It is not part of the protocol, whose bytes do not change |
| 8 | **The source is kept with what it made.** A run and a finished screen have the text of these files, the name of the commit they are of, and the git trees above the files, from the root of the repository down | 15.3, S9 | The name of a git tree is a digest of its content, so a reader recomputes, without the repository, that these are all the files of the list in the tree that is named, and that they have the stated digests. Where the repository has the commit, its tree has to be this one; a shallow clone, or a history that was squashed, can check a run without it, and the reader then says that the commit was not at hand. The commit object itself is not copied: it names a person. The comparison is with the tree of that commit, and never with the working tree. A development run on code that is not committed names no commit and is accepted as a fixture alone |
| 9 | **The need of an owner's review is told where the verdict is told.** The results, the gates and the report of the verifier list every item with more than 1 percent of fault-affected units, with the numbers, and say of a gate whether it is *unconditional*: met, not qualified, and no item of it to be reviewed | decision 4, 14.3, Gate | Three statements stay three: the criterion, the adequacy of the implementation with its qualification, and the review. A review changes no verdict |
| 10 | **The three passes of the study** (A.12, 5 and 6). The original one and `regeneration 1` and `regeneration 2`; there is no other name. Each has its own kept batches, begins with none, and goes on after a cut from its own alone. All of them charge the one account under the one ceiling, and a breach ends all three. A regeneration needs an entry of its own in `approved.json`, with the digests of the study input and of the original evidence and the passes it allows. The entry `study` allows the original pass alone | 13.5, 13.7; A.10, 13 and 14 | A regeneration takes the committed input, the same source of the procedure and the same versions of Python and numpy, else it is not begun. Its evidence is a file of its own, and no pass writes over another. Everything in the evidence has to be equal but the processor-hours: the cells of stage 2, the kind of every outer draw, the rejections, the agreement counts, the selection, the designs. A difference is written down and is no success. The manifest of the final run is made when both agree. The ceiling is a constant of the source of the procedure, and a regeneration takes the same source, so the allowance for the three passes is settled before the original one begins. The command of the study input also prices one pass and three for the design that the screen gave. No study is run in this phase of the work |

*What a reader establishes, and what it does not.* From files alone: that the evidence is complete
against what was counted at the boundary, consistent with the executive, and gives the stated values.
Not from files alone: that the count at the boundary was right, that no episode was left out by the
harness as a whole, that a primitive count is the backend's beyond the bounds of row 1, and the
rejections of the study. Those need the episodes and the study to be run again.

### A.12 Amendments after the independent review of these corrections (2026-12-26)

The corrections of A.11 were read by an independent review at `cff0813`, before they were pushed. It
asked for changes. No validation or final data had been generated, no live request sent, stage 2 of
the calibration, the power study and its regenerations not run, and nothing approved for a run. No
threshold, hypothesis, estimand, sample size, seed, population, stratum rule, arm, family, ceiling or
gate item changes, and no decision of A.11 is taken back. Each row below says what a sentence of A.11
means where the code had read it too loosely. The rows are put to the owner with the pull request.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **Equal evaluations agree episode by episode, in any order** (A.11, 5). Among all evaluations of a unit with the same document, tables file, policy file and seeds, every two that no fault ended at an index have the same line and the same attempts there | 8, 11, 14.1 | The readers had compared each evaluation with the first one. Where the first one has a fault at an index, two others could then differ from each other. The first evaluation without a fault at an index is now what the others are compared with at that index. A fault excuses its own episode, and no other index and no other evaluation. The key and the cache do not change |
| 2 | **Which fault can hide an arrival** (A.11, 1 and 3). An arrival in the records of a collection belongs to an episode that ended at the goal, or to one that a fault of class B ended after its last complete attempt: it began, it has one attempt at least, every attempt of it is complete, and it made a primitive step | 9.2, 14.1, 15.3 | The executive asks for the goal before its next attempt, so an attempt that is not complete shows that no attempt before it arrived. An arrival that was seen in such an attempt is a matter of the attempts of an evaluation episode and not of the records, which hold complete steps alone. A failed reset, a fault before the first attempt and a fault in an attempt explain no arrival in the records. It holds for the evidence of every look, the records by episode, the held-out sets and the streams of the screen |
| 3 | **An arrival takes a primitive step** (A.11, 1), whatever the skill of the attempt and whether or not its result is there. A short skill that was accepted and has its result is counted once | 11, 14.1, 15.3 | The evaluator had left out a short skill without its result. The verifier had it |
| 4 | **What is published belongs to the raw files that were checked** (A.11, 6). The manifests of the raw files are read once at the beginning. The copy that is evaluated has to have the same ones, and so have the raw files before each file of the result is put beside them, the manifest last | S9d, S9e | Another run whose own seals hold is refused as well. The result is then kept under `failed/`, the raw files get no manifest of the metrics, and the evaluation can be made again. Two evaluations of a folder exclude each other by its lock, and a run is not collected or made again in a folder whose raw files are sealed. Another program that changes the files in the moment between the last reading and the manifest is not excluded: the next reader of the run then refuses it, since the manifest of the metrics names the manifests of the raw files |
| 5 | **The evidence of the study names its pass, and both regenerations are handed over** (A.11, 10). The evidence has the name of the pass that made it (format `maaos-t15-calibration/4`). Each regeneration has a record beside it (`maaos-t15-study-comparison/2`): its pass, the digests of the original evidence, of its own evidence and of the study input, the procedure, the versions, the entry of the approval that was in force when the record was made, which names this pass, and the comparison by parts. The manifest after the screen has the digests of the evidence and of the record of both | 13.5, 13.7, S9; A.10, 6 | Two passes differ in their name and in their processor-hours, and in nothing else. The manifest is made from the original pass and from both regenerations, each of them committed, approved for this evidence and this input, and equal to the original by a comparison that each reader makes itself. A stored statement that they are equal is asked to be there and is not relied on. The runner reads the same files again before anything of the final run is made and before it is evaluated, and the verifier does so with its own code. A pass that is launched twice gives evidence of the same name, and so is one regeneration under whatever file name it is kept. The two regenerations can be run in either order. The total of the one account grows with every pass, so all three totals differ and the original one is the least. The account itself is asked as well, by the commands that run beside it: a regeneration begins only where it has an end of the original pass with the total that the original evidence says, and the manifest is made only where it has such an end of all three and is not over the ceiling. Without the account, or with another one, neither is done |
| 6 | **A regeneration that was cut between its two files** gives its record from the evidence that is there | 13.5 | Nothing is computed and nothing is charged. The evidence has to name this pass, this input, this procedure and these versions, and the account has to have an end of this pass with the total that it says. Where the record is there the pass is over. When the account is over the ceiling, no record is made and no manifest of the final run either: a breach ends all three passes |

*What the evidence of three passes shows, and what it does not.* From the files: that each file says
which pass it is of, that the three are of one input, procedure and environment, that they agree, that
the two regenerations were approved, and that no file of one pass stands for another. Not from the
files: that a worker computed what a file says. Somebody who writes the files by hand can write any
name. That the passes compute each for itself is a property of the code that runs them, and it is
tested with made-up jobs.

*The development archives.* No row changes the raw format. `development_v4/` stays as it was committed,
with the code that it names, and both readers accept it under the rules above. No study was run, so
that no evidence in an earlier format exists.

### A.13 Amendments after the fifth independent review (2026-12-26)

The fifth independent review read the head `191d215` and asked for changes. No validation or final data
had been generated, no live request sent, stage 2 of the calibration, the power study and its
regenerations not run, and nothing approved for a run. No threshold, hypothesis, estimand, sample
size, seed, population, stratum rule, arm, family, ceiling or gate item changes, and no decision of
A.8 to A.12 is taken back. The rows are put to the owner with the pull request.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **A unit goes on after a cut from what it recorded**, and is not begun again. Its work directory is its checkpoint. It is kept until the part of the unit is on the disk of the run, and removed only then | 4, 7.7, 9.2, S8 | An episode of any phase of a unit (learning, evaluation, held-out) and of the screen is written down whole when it has run and before anything reads it. After a cut it is read and not run again, whatever it was: an episode that a fault ended keeps its fault, a unit that it closed stays closed, and a look that failed stays failed. What was recorded is restored together: the evidence, the replay store, the transactions, the registrations, the rounds, the failures, the faults, the tallies, the requests with their answers, and the finished evaluations. A finished part is on the disk of the unit before it is handed over. The stamp of a work directory names the mode, so that the live pass and the replay do not go on with each other's; and a pass that has nothing to do for a unit, as the live pass for one that asks nothing, removes nothing of it |
| 2 | **When a unit cannot go on it is refused, and its directory stays as it is.** That is so when its stores do not agree with each other, when they are of another unit, protocol, code or other stored answers, and when its work had stopped with an error of the program and not with the loss of a process | 9.2, S8 | The error is written down in the directory. Nothing is computed for the unit, no part of it is made and the run does not end without it. What happens then the owner decides. Work that was stopped from outside is no such error: a kill, no memory, no space, the end of another process of the run, a live pass that was stopped. One process at a time works in a directory of a unit, by a lock of its own, so that a worker that outlives its run is not written over. Every learning episode in the directory of an arm has to be of this unit, its stream and its start. The rows of the requests and the held-out episodes are compared where they are used: wrong ones stop the unit there, after it has gone on, and it gives no result. A start of the screen for one of whose models the solver gave no policy stops there and is no such error either: its episodes stay, and it goes on from them |
| 3 | **A look that a cut took before it was over is decided again as the same look, with its round, of a store that has the answers** (16.4). The counter does not go up. What the journal has of the look, its request and its registrations, has to come again, byte for byte | 9.1, 16.4 | The live pass and a replay have such a store. The provider is not asked for an answer that is stored. A session without one spends the round as before. So a live pass with a cut and one without ask for the same, which the replay then requires |
| 4 | **A model without a policy has none in the whole run.** The outcome of the second solve is written down before a unit is told of it | 8 | The reason is a function of the tables file. A cut between the solver and the unit, or another arm that comes to the same tables later, does not give it another try. A model without a policy before the first episode still stops the run there, and that is not written down. What is written is read when the run has its folder (row 9), and not when the command is opened |
| 5 | **What the counts of a calibration cell can be** (A.8, 5; 13.3). Evidence with counts that no run of the registered procedure gives is malformed; it is refused before anything is selected and is no failed calibration | 13.3, 13.5, 14.3 | Each reader applies these rules with its own code. (a) A cause belongs to its endpoint: too few discordant units to items 7 and 8 alone; an infinite quantile, as a cause, to items 4 and 6, which are decided at the fixed level; no variance to a null of which every start has a value with positive probability, so not to C8. For those two a design with fewer than ten units has too few discordant ones in every sample, and for every item a design with a start of fewer than two units has a start without two pairs in every sample; a row says this cause too, which it left out before, so that such an endpoint had looked calibrated without an evaluable sample. (b) A replication rejects on one side at most, and not when it is not evaluable. (c) A one-sided test with an infinite quantile in its direction does not reject. (d) Rejections with and without the condition that is counted apart (a loss, an infinite quantile) fit in the replications with and without it. (e) A sample of C2 without a loss has one value and no variance. (f) An outer draw of the power study whose population has, in every start, one value on the grid of 10⁻⁹ gives samples without variance: none of its samples is evaluable, none rejects, and none can differ between the two numbers of resamples |
| 6 | **The evidence of the study has exactly its form.** Each reader checks the fields of every row, the type of every value, and every figure that follows from the counts, the upper bounds, the rates and the flags among them, with its own code. A number that is not finite is refused before anything is compared | 13.5, A.11, 10; A.12, 5 | 0, 0.0 and false are three values. The infinite values of the bootstrap and an interval without an end stay what they are: they are statistics, and in a file such an end is `null` |
| 7 | **The end of a pass is checked, and its result published, in one step under the lock of the account.** It holds for the evidence of each pass, for the record of a regeneration, made now or from evidence that a cut left, and for the manifest after the screen | 13.5; A.11, 10; A.12, 5 and 6 | Between the last reading of the account and the last of these files no other pass can add to the account or end the study. A command that finds the account in other hands refuses and writes nothing |
| 8 | **The publisher puts away only what it can show to be its own** (A.11, 6). Beside the folder of a candidate it writes whose it is: the name of that folder, the name of the folder of the raw files beside it and the digests of their manifests | S9d, S9e | A folder without this record, or with that of another run, is not touched, whatever its name. Results that are beside the raw files without their manifest are taken away when a candidate of this run that a cut left has the same bytes, and that candidate is kept; else the evaluation refuses and leaves everything. An evaluation that fails takes back what it had put there. `failed/`, where it is kept, has to be a folder and no link |
| 9 | **A run has one owner from its first check to its last seal.** The lock of the folder of the run is held over the protocol, the units, the open loop and the raw files | 9.2, S8, S9d | A second replay of the same run is refused while the first one works, and finds a finished run after it. An assembly that a cut left with the raw files sealed writes the missing seal alone; no sealed file is written again. The files of the screen are checked under the lock of the screen, and before its header says that it is finished; a screen that was cut between its files is finished with the source that is there, when the code is the same |
| 10 | **A study that was stopped stays stopped at every line of its account.** The stop follows from the reading that gave it, and not only from the line that is written after it | 13.5; A.10, 10 | The reading with the margin is above the ceiling. That is so in the file from the moment of the reading, so that a cut before or after the charge does not open the study again |
| 11 | **A file that is written once is written by one writer.** It is put in its place by a step that fails when the place is taken | 13.5, 15.6 | Of two writers with other bytes one is refused. The same bytes twice are no conflict |
| 12 | **A kept batch says of what it is**: the pass, the procedure, the versions, the input, the work and the digest of its counts. It is used when it is of this pass and the account has a reservation of this pass for it | 13.5; A.10, 14 | A batch that was copied to another pass is refused, and so is one for which this pass reserved nothing under its name |
| 13 | **The passes of the study keep the limits of "Workload and budgets"**: at most three workers, the address space of each, and the watchdog between the readings of the account | 13.5 | The finished stages 0 and 1 are not run again by accident: their commands ask for a flag that says that the account does not hold their time |

Rows 9 to 13, and (f) of row 5, answer a second independent reading of the same head, of its
transitions and of what its counts imply, which was made after the first eight rows were written.

*What rows 1 and 2 do not give.* An episode that was running when its process was lost, and one that
had ended and was not yet written, left nothing. It is run from its seed. If a fault that does not
come again had ended it, nobody can know. The times of a run say for each unit at how many episodes
it was opened, so that a cut can be seen; the rows of the screen do not say it. No reader of an archive can tell from the files that every
episode took place, and a regeneration cannot show a fault that did not come again.

*What rows 5 and 6 do not give.* A count that is possible and very improbable is not refused, with one
exception: no variance under C8, which takes normal values that are equal after rounding in every start. That a
stated count is the one that the registered seeds give is shown by the regenerations and not by a
reader.

*What row 12 does not give.* The end of a pass in the account names the pass and the total, and not
the bytes of its evidence. That the three passes gave the same is shown by comparing them. Nor does
the account show who computed what: it protects against accidents (A.10, 10).

*What the two readers share.* The runner and the verifier are two programs that compute the same
things apart, with three exceptions: the form of `approved.json`, the seals of the raw files, and the
names and formats of the files. These are code of the verifier, and the runner uses it. An error
there would be in both.

### A.14 Acceptance of the implementation and authorization of stage 9b (project owner, 2026-12-26)

A sixth independent review read `753685a780a93e0495a83ddaf0d1d73092005c44` and approved it for the
validation, with comments that do not block. No validation data existed at that time.

| # | Decision | What it means |
|---|---|---|
| 1 | **The implementation is accepted** for the checkpoint of stage 9b, on the condition that CI succeeds on exactly that revision. A.11, A.12 and A.13 are accepted with the limits that they state | No further general round of corrections. Acceptance of the implementation is no scientific result |
| 2 | **Recovery before the first complete record** (A.13, 1). After an accidental interruption of the process, the same assigned episode may be run again from its seed when no complete record of it exists | No retry by choice, no other seed, no selection between outcomes, and no recorded failure deleted or replaced. Recorded faults, failed decisions, evaluations and finished parts of a worker are kept. Where what is left shows that a fault or an execution limit had ended the episode, a clean run does not take its place. What is known of the interruption and the recovery is kept. When interruptions seem to go with the outcomes of the experiment, the run stops and the owner decides |
| 3 | **The benchmark manifest `benchmark_v2.json` is approved for validation**, sha256 `031d08febba4e24a2e6241ff65c9688e4d555ca4eb4e8486a115eaa5251ccd65` | The earlier manifests and the development results stay as they are |
| 4 | **Stage 9b is authorised**: the registered validation and the screen, their evaluation and verification, and the input of the study. Then the phase stops | No hypothesis, population, seed, estimand, sample size, arm, threshold, calibration rule or criterion changes. No method is tuned on what the validation shows, beyond the decisions that the protocol gives to it |
| 5 | **The ceiling of the study stays at 10 processor-hours.** The rule that refuses "no variance" under C8 (A.13, 5 (a)) is decided separately, before stage 2 | Nothing is sampled again to avoid a result. Stage 2, its regenerations, live requests, expenditure, the freeze, the final run and the merge are not authorised |

*What row 2 does not give.* To run an episode again from its seed cannot bring back every failure of
the infrastructure that does not repeat itself. Commands that were given to the backend before the
first complete record of an episode are not necessarily accounted for. No stronger guarantee of
reproduction or of the accounting of faults is claimed.

*Registered paths and single functions.* What A.8 to A.13 establish holds for the commands of the
harness on a registered set, which take the locks, ask for the approvals and check the files. A
function below them that is called by itself does not give the same guarantees.

### A.15 Deviation from the protocol in stage 9b (2026-12-27)

The validation run was started by a script that put a limit of 4,000,000 KiB on the address space of every process,
the solver among them. The protocol limits the workers in that way. For the solver it has another limit: it is
stopped above 4 GiB of resident memory ("Workload and budgets"). The limit of the script was an error of the
configuration of the run, and no part of the learning method.

- *What it did.* The solver gave no policy for one model, and that model has none in the run after the two attempts
  of A.13, 4. The failure was brought about again in a separate folder under the same limit: out of memory at 2.1
  GiB resident. So the update of unit 257 after 10 episodes failed under S1 and under S1h, 2 of 16,688 updates. The
  last step of the run, which puts the raw files together, stopped at the same limit after all units were finished.
- *What was found out.* The same model, by the sha256 of its tables and of the solver settings, was solved once in
  a separate folder at 8,000,000 KiB: 15 seconds, 2.2 GiB resident at most. This is below the registered limit, so
  the registered configuration would very likely have given a policy. It was not run itself. The policy is used
  nowhere.
- *Decision of the project owner (2026-12-27).* The limit is 8,000,000 KiB for the assembly, the screen, the
  evaluation and this one solve, one at a time; the registered limits stay. Unit 257 stays as recorded, with both
  failed updates and what followed from them. No finished unit is repeated, replaced or left out.
- *Outside of the words of that decision.* The input of the study was derived at 8,000,000 KiB as well, by the same
  script. The decision does not name this step. It had at most 1.02 GiB resident and starts no solver. The two
  regenerations of the evaluation ran at that limit too. The failing solve was made again at 4,000,000 KiB before
  the decision, to find the cause.
- *What can follow from it.* The failure is not a random one: it came again for the same model under the same
  limit. Which property of a model makes its solve need more address space was not measured. In unit 257 both arms
  kept the start model for the next ten episodes, and the run cannot say what they would have done. The raw files
  of this unit in S1 and S1h, and what is computed from them, cannot be expected to come out the same under the
  registered limits. The unit is of stratum B. It is not in the input of the study, which takes stratum E. It is in
  the descriptive comparisons on the injected units and on stratum B.

### A.16 Amendments after the validation, before stage 2 (project owner, 2026-12-27)

The project owner accepts the validation of stage 9b with the deviation of A.15 and with the two operations outside
of the words of the decision of that day (A.15). The acceptance covers no later operation. The rows below are
written before their code. Rows 1 to 3 were open before the validation: the allowance for the three passes (A.10
and A.11, "allowance"), the approval of the input (13.7) and C8 (A.14, 5). **Row 4 is informed by the validation**:
the project owner decided it after the results of stage 9b were known, and because of them.

| # | Decision | Where | What it means |
|---|---|---|---|
| 1 | **The ceiling of the statistical study is 20 processor-hours** in total, in the place of 10. It is the same account. What was used before, 1.807, stays charged | 13.5, S7 | It holds for the statistical study alone. Nothing of the procedure is made smaller for it. It does not reach back: a line of the account keeps the ceiling under which its batch was admitted, so a stop that the account recorded under a lower ceiling stays a stop, with or without the line that closes the study. The account has no line at the time of this amendment. When the forecast with the measured excess of the three passes is above 20, the phase stops for the owner |
| 2 | **The input of the study is approved**, sha256 `039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6` | 13.7 | The approval does not allow stage 2 to run. In the harness an entry `study` in `approved.json` is what lets the command of the study begin, so that entry is not written with this amendment. It is written when the owner authorises stage 2 |
| 3 | **No variance is a possible outcome under every null, C8 among them.** Both readers accept a row that states it, each by its own rule. It takes the place of the last part of A.13, 5 (a) | 13.3, 13.5 | See below. Such a replication stays what 13.3 makes of it: not evaluable, and a failure to reject. Nothing is drawn again. The other rules of A.13, 5 and 6 stay |
| 4 | **S0 at the factors 100, 1,000 and 10,000 is added to the final set**, on every unit of Final A that has S0. S0 at 19 stays what it is in the items 5, 7 and 8 | 15.4, 15.5, 14.3 | Nine secondary comparisons with rules of their own, below. They enter no gate, no item and not the Holm family of seven. No hypothesis, estimand, population, threshold or criterion of success changes. All three factors are reported, and none is chosen from the results |
| 5 | **S1 stays as it is registered.** What the validation showed of its temporary relaxations is described and not repaired in T15 | 6, 7 | Ideas for a better rule are hypotheses for later work (T16) |

**Row 3: why no variance is possible under C8.** Under C8 the units of a start are independent normal values that
are rounded to 10^-9. A rounded value g has a positive probability p_g, so the n values of a start are all equal
with probability Σ_g p_g^n > 0, and with independent starts all of them are without variance at once with a
positive probability. The largest p_g is about 1.6 × 10^-9, so at 22 starts of 30 units that probability is below
10^-5600. The outcome is therefore possible and never to be expected. A reader that calls the row malformed states
something false of the distribution. A reader that accepts it says nothing of whether the count is the one that the
seeds give, which the regenerations show. No other null changes: every one of them already had a value of positive
probability in every start.

**Row 4: the additional comparisons.** For f in {100, 1,000, 10,000}, on the same units, streams and seeds:

| Question | Difference of a unit, S1 − S0 at f | Population | Sign that is good for S1 | Margin |
|---|---|---|---|---|
| Does S1 recover the structure as often as a stricter historical rule? | semantic recovery at the horizon, as item 7 | stratum E | + | −0.10, that of item 7 |
| Does planning with S1 return as much? | horizon return, as item 5 | strata E and B | + | −0.05, that of item 5 |
| Does S1 bring in fewer incorrect additions? | the unit ever deploys an introduced incorrect edge, as item 8 | all gated injected units | − | none |

- *Pairing.* An added arm runs on the unit of S0, with the learning, explorer and evaluation seeds of that unit. It
  makes no request. The seeds, the units and the results of the arms that are there do not depend on it.
- *Procedure.* The estimate, the variance and the bootstrap-t reference are those of 13.2 at B = 9,999, each from a
  stream of its own with the label of the outcome and of the arm. 13.3 holds for units, pairs and variance, and the
  two binary outcomes need ten discordant units.
- *Multiplicity.* The nine form a family of their own at level 0.05. Each has the unadjusted 95 percent interval
  and the Bonferroni interval at level 1 − 0.05/9. No p-value is given. The family of seven keeps its members and
  its level. The two families are not controlled together: the chance of at least one false statement over both can
  reach 0.10.
- *Reading, from the Bonferroni interval.* **Better**: all of it is on the side that is good for S1. **Worse**: all
  of it is on the other side. **Not decided**: it holds 0, it has no end on the side of 0 that the reading needs,
  or the comparison is not evaluable. Where there is a margin, "not worse than the margin" is said beside it when
  the end that is bad for S1 is inside of the margin. Not decided is no evidence that two rules are equal.
- *Limits.* The calibration of stage 2 covers the items 5, 7 and 8 on one side at 0.025. It does not cover these
  intervals, which look at both sides and further out. Their coverage is approximate and not shown. When an item is
  not calibrated, the three comparisons with its outcome say so as well. They are secondary statements and no
  confirmatory ones, and the text that reports them says that they were added after the validation.
- *Beside them*, without an interval over starts: for every factor the null units with a structural change,
  relapses, incorrect edges that are left, and the time to recovery, as the recovery table has them for every arm.
  Final B has no arm S0 and gets none.

*What row 4 touches.* The manifest `benchmark_v2.json` stays as it is, byte for byte: the study input holds its
digest. The arms are named in a part of their own of the manifest after the screen, which the verifier derives with
its own code. The study does not change: its input is of S1 and P, its nulls are of the nine items, and its designs
are the units of a start, not their arms. So neither the study nor its regenerations depend on row 4. An added arm
needs no calibration of its own, because nothing of it is confirmatory.

**One registered item sees the added arms: item 10**, the check of the provenance of every episode. It is registered
for every run, so it counts their episodes too, and a wrong digest in an added arm alone misses it. It makes the item
stricter and never easier. The values of all the other items are the same with and without the added arms. Whether
item 10 is to be reported for the registered arms alone as well is for the owner at the freeze.

*What row 4 costs*, an estimate. The hours of a pass are those of the validation run for each unit, which had seven
arms, as a final unit has on average without the added ones. The hours of the three arms are their stored times and
their share of the solves:

| Units of a planning-relevant start | Units | Unit-arms without and with the three | One pass, hours | The three arms, hours | Three passes, hours |
|---|---|---|---|---|---|
| 30 | 1,103 | 7,754 and 11,063 | 36 | 9 | 133 |
| 40 | 1,323 | 9,074 and 13,043 | 43 | 10 | 160 |

The final run is made three times, the run and two regenerations from empty caches ("Workload and budgets"). A pass
needs about 3 to 5 GB of disk. No request is added. These hours are not of the statistical study and not under its
ceiling.

**The memory limits stay, and the final run does not fit in them as the harness is.** The step that puts the raw
files together holds all units at once. It took 3.7 GiB resident for the 2,240 unit-arms of the validation. If it
grows with their number, the final set needs about 13 to 15 GiB without the added arms and 18 to 21 GiB with them,
where 8 GiB are allowed and the machine has 16. The evaluation, 1.0 GiB there, would need about 5. This holds
without row 4 as well. It has to be solved before the freeze (the files written unit by unit), and is no matter of
stage 2, which reads none of them.

By the counting of "Workload and budgets" the added arms bring, for one pass:

| Units of a planning-relevant start | Scheduled solves without and with the three | Solves at most, with twelve looks |
|---|---|---|
| 30 | 38,901 and 62,064 | 66,641 and 106,349 |
| 40 | 45,061 and 72,844 | 77,201 and 124,829 |

Most of them are not made, because arms with the same model share a solve: in the validation run the three arms
alone asked for 875 of the 6,621 policies. The most is still above 88,721, the largest number of that section.
**The added solves and hours of the final run are not approved by this amendment.** They are for the owner at the
freeze, with the other budgets of the final run. Nothing of stage 2 waits for it.

### A.17 Authorization of the original pass of stage 2 (project owner, 2026-12-27)

The project owner accepts the readiness of stage 2 at `debc800dc7ed4e3ca0fea5275f5a2901beb66eac`. An independent
assessment of that readiness found no material blocker. The text below is committed before the first batch.

| # | Decision | What it means |
|---|---|---|
| 1 | **The original pass of stage 2 and of the power study is authorised**, on the input of A.16, 2 | The entry `study` is written in `approved.json` with this section. The two regenerations need an authorization of their own, after the evidence of this pass |
| 2 | **The procedure is the registered one**, whole: the candidates of 30 and 40 units in their order with the fallback, every null, the replications, resamples and constructions, C8 as amended, the thresholds and the rule | Nothing is changed because of a result, an intermediate one included. An unfavourable result is a result |
| 3 | **The ceiling stays at 20 processor-hours** with the 1.807 of before, and both regenerations have to fit under it | See below |
| 4 | After a cut the pass goes on by the recovery of A.10, 14 | No finished batch is discarded, the account is not set back, no seed is replaced and no outcome is repeated by choice |
| 5 | The evidence is verified by the second reader, committed locally and reported. Then the phase stops | Until both regenerations agree with it, the evidence is that of the original pass alone, and the study is not finished |
| 6 | The memory of the final run (A.16) stays a blocker before the freeze | It is not corrected during the study. `tests/t15_stats.py` and `tests/t15_integrity.py` stay as they are, so that the digest in the evidence stays the one of the code |

**The reserve for the regenerations.** The account admits a batch up to 20 hours for whichever pass runs, so it alone
does not keep a reserve. A regeneration does the same work as the original pass. The three fit when each takes at most
(20 − 1.807 − 0.236) / 3 = 5.98 processor-hours, where 0.236 is for the starts of the workers and the checks before the
passes. The forecast with the excess is 5.07 at the most. When the charge of this pass comes to 5.98, it is stopped
from outside as by a cut, nothing is made smaller, and the owner decides.

Not authorised, as before: the regenerations, a change of a learning algorithm or of a scientific requirement, new or
repeated validation, a higher ceiling, live requests, expenditure, the freeze, the final run, the merge, T16 and T17.

**Note of 2026-12-27, after the original pass.** It ran as registered and both readers accept its evidence (sha256
`229b5d4ed60255f18503fcf5649341d673fffd4e8c260bf33b82a5946ba8a2d4`; running record, 2026-12-27). It took 1.876
processor-hours; 3.683 of 20 are used. The first candidate, 30 units a start, is selected for item 4. The items 5, 6,
11a and 12 miss the standard under C4 and are not confirmatory (14.3). **G-CP needs item 6, so on the final data it can
only be missed or not evaluable.** No gate, item, threshold or design is changed for it. What is done with it is for
the owner before the freeze. The study is not finished until both regenerations agree with this evidence.

### A.18 Authorization of both regenerations of the study, and the protocol kept as registered (project owner, 2026-12-27)

The project owner accepts the original pass of stage 2 as verified evidence of that pass, subject to both regenerations.
An independent assessment found no blocking defect in the pass, the selection, the statistics or the account. The text
below is committed before the first batch of a regeneration.

| # | Decision | What it means |
|---|---|---|
| 1 | **`regeneration 1` and `regeneration 2` are authorised**, for the input `039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6` and the original evidence `229b5d4ed60255f18503fcf5649341d673fffd4e8c260bf33b82a5946ba8a2d4` | The entry `study regenerations` is written in `approved.json` with this section. The entries that were there stay |
| 2 | **One after the other.** The first is complete and verified before the second begins | Each computes the whole registered procedure again, with its own batches, and takes no result of another pass. When a result, the identity of the evidence or a required comparison differs, everything is kept, the work stops and the owner decides |
| 3 | **The ceiling stays at 20 processor-hours**, on the same account with all its charges, 3.683 before the first regeneration | The limit of 5.98 for one pass (A.17) stays for each of the two. After a cut a pass goes on by the recovery of A.10, 14 |
| 4 | **The registered protocol is kept unchanged after the result of the original pass** | When both regenerations agree: 30 units a planning-relevant start stay the design of item 4, fixed at the freeze; the items 5, 6, 11a and 12 stay not calibrated and exploratory; the family of seven keeps its members, and the uncalibrated ones enter with p = 1; G-CP keeps its definition by the items 4 and 6, so it is not evaluable when item 4 is met and missed when item 4 is missed; the comparisons with S0 at stricter factors stay secondary and informed by the validation. No item, method of calibration, gate or criterion of success takes the place of one that did not calibrate, and the candidate of 40 units is not run |
| 5 | **What is said of C5 is made more exact** | Four figures are kept apart: the observed rejection rate, its registered upper bound, the probability of a sample without a loss, and the analytical lower bound of the rejection probability. The registered calibration is judged by the first two alone |
| 6 | **A regeneration with the same seeds shows that the result can be reproduced.** It adds no independent replication | The counts of the three passes are not added up, and no bound gets narrower by them |

Not authorised, as before: a change of a learning algorithm or of a scientific requirement, a replacement of a confirmatory
test, new or repeated validation, the correction of the memory of the final run, a higher ceiling, live requests,
expenditure, the freeze, the final run, a push, the merge, T16 and T17.

**Note of 2026-12-27, after both regenerations.** They ran one after the other, the second after the first was
verified, and both agree with the original pass in every part that is compared (running record, 2026-12-27). Evidence
of `regeneration 1`: sha256 `2da5787c9707e3fd10fe2b2c8daacb0178a77ea0ec217aaae4b3e2b4532184db`; of `regeneration 2`:
`c32ffe0b739f571b8c83f479ef3a21e27f128e740c293517beb3774b157ae63d`. 7.439 of 20 processor-hours are used. Stage 2 is
complete, and row 4 applies as it stands: 30 units a planning-relevant start for item 4, subject to the freeze; the
items 5, 6, 11a and 12 exploratory; G-CP not evaluable when item 4 is met and missed when item 4 is missed.
When item 4 itself cannot be evaluated on the final data, G-CP is not evaluable either (section "Gate").

### A.19 The final run within its memory limits, and faster (project owner, 2026-12-27)

The project owner accepts the proposed amendment A.19 with four corrections, which are worked into the text below
(table "The four corrections"). An independent assessment read the proposal. The text is committed before any code of
it is changed. It is written at `9b56758248945fbebad9aecbafdc68f31813afce`, after stage 2 was accepted as complete.

**Why.** The final set has 1,103 units and 11,063 unit-arms, 4.94 times the 2,240 of the validation. The assembly of
the raw files took 3.67 GiB there and would take about 18. The evaluation, with the verifier in the same process, took
0.97 and would take about 4.8. The run was also slow: the two workers did timed work for 8.8 of 20.8 worker-hours,
because every worker waited for every other one and then for the solver.

**What is decided**

| # | Decision |
|---|---|
| P1 | The machine stays as it is: 32 GB of memory, 16 GB of them for WSL. The registered limits stay |
| P2 | Assembly, evaluation and verification work unit by unit, each command with at most 2 GiB resident |
| P3 | The verifier gets a reader of its own. It shares no reading code with the runner or the evaluator |
| P4 | The solver starts without a limit on its address space. Its registered limit of 4 GiB resident stays |
| P5 | A worker gets exactly the registered 4,000,000 KiB of address space. The code allowed 4,194,304 |
| P6 | Old evidence is compared in tests only, read-only and in a folder of its own. The guards of production stay |
| P7 | All deterministic outputs stay the same, byte for byte |
| P8 | A made-up set of at least 11,063 unit-arms, with the registered arms of every unit, goes through all three steps |
| P9 | Interruptions, damaged files and publication are tested, on small runs and once at full size |
| P10 | The whole chain of stage 2 is checked again with the unchanged and with the changed verifier. No study is run |
| P11 | The solver is tried on development data under the limits of the final run |
| P12 | Item 10 keeps its verdict over all arms. The originally registered arms are shown beside it, without a verdict |
| P13 | In a run without live requests the solver may work while the workers work, and a worker goes on as soon as its own policies are there. **The live pass keeps the present order** |
| P14 | When a batch breaks off, the model at the break is tried alone. The models after it, which were not tried, go into the next batch |
| P15 | The memory of the whole WSL machine is watched and recorded, also while the solver works. A run stops above 9 GiB in use or 256 MiB of swap |
| P16 | A benchmark on development data compares four arrangements of the work. The rule below, fixed before it, chooses one |
| P17 | The run and two complete regenerations from empty caches stay the design (strategy A). Whether they fit the calendar is found out before the freeze by B6 |

**What does not change.** The hypotheses, populations, 1,103 units, 11,063 unit-arms, 30 units a planning-relevant
start (660 pairs), seeds, episode counts, S0 at 19, 100, 1,000 and 10,000, S1 and every other learning algorithm, the
live experiment and its arms, the solver script and its settings, every statistical procedure, threshold and gate, the
findings of stage 2 (A.18, 4 and 5), the treatment of faults, failed looks and incomplete units, every synchronised
write, `tests/t15_stats.py` (sha256 `db703271eed5d0c63f4a3f47d813aecbeb39a747ffc2de73acb4c13c2ef624df`), the approved
input `039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6` and `approved.json`. No policy goes from one
pass to another.

**The four corrections**

| # | What was wrong | Where it is corrected |
|---|---|---|
| 1 | The forecast was corrected only when it missed a measured time by more than 10 percent. An error of 8 percent would already pass the limit of the calendar | B6 |
| 2 | K3 allowed no difference under `docs/thesis/results/`, and the scope allowed a new file there | K3 and "Scope": one named file, and nothing else |
| 3 | An arrangement with other results than the others was only left out of the choice. A difference can be a defect of the schedule | "Two kinds of criteria": it stops the acceptance |
| 4 | The made-up live pass was tried in one arrangement, whichever was chosen | "The live pass of the chosen arrangement" |

#### Memory (P1 to P7, P12)

- **One idea in all three steps.** A large file is read from its start several times, one unit at a time. A check that
  goes over all units goes over the file. Only small tables stay in memory. The checks keep their form, order and
  messages.
- **Every reading checks what it read.** A reader computes the sha256 of a file on each reading and refuses another
  one than at the first. A production command hands over the digests of the sealed manifest that it has checked, and
  the reader compares with them. Nothing is published before every reading has ended well.
- **Three rules become stricter, in both readers.** Units, unit-arms and deployments have to be in the order of the
  protocol. A record number has to be between 0 and the last one. A file is one compressed block with nothing after
  it. Nothing that was refused becomes acceptable.
- **The limits:**

| Limit | Value | What is done |
|---|---|---|
| All processes of a run | 8 GiB resident | registered, unchanged |
| Available in WSL | at least 4 GiB | registered, unchanged |
| Worker | 4,000,000 KiB of address space | exactly this |
| Workers; solver processes | at most three; one | unchanged |
| Solver | stopped above 4 GiB resident | unchanged |
| Solver, address space | none | a start of the pinned solver from a process with a limit is refused |
| Evaluate, study input, verifier | 4,000,000 KiB of address space, 2 GiB resident | they set the first for themselves; the second is a goal of engineering |
| WSL as a whole | at most 9 GiB in use (total less available), at most 256 MiB of swap | new, an operating limit of this machine |

- **The watchdog** looks once a second in every command, also while the solver works or an answer is awaited. It
  records for every process the resident memory and the address space, now and at most, and for WSL the memory in use,
  the file cache and the swap.
- **Item 10.** For final data the results get a key of their own with the episodes and violations of the originally
  registered arms. It has no verdict and enters no item and no gate. When the item is missed because of an added arm
  alone, it stays missed. Evaluator and verifier compute it separately.

**The comparison with committed evidence.** Before the first change the unchanged code at `9b56758` gives the
reference: the evaluation of the committed raw files of the validation, and the digests of the outputs of the
committed development runs (`development_v4`, both domains) and of a small made-up run with held-out data, invented
requests, unanswered requests, faults and failed looks. The changed code has to give, byte for byte: the eight raw
files of the validation from the stored parts, compressed and uncompressed; the metrics, the held-out metrics and the
results; the study input from both readers; and the manifest after the screen, made in memory and not written
(`b22b860004ed1a6cc302b1cbe70fda8115d4ccdfe63bd57490622776c546e948`). The statement of the code, the packed source,
the times and the manifests name the code or the clock and are not compared.

**The made-up set at full size** (`tests/t15_stress.py`) has the registered units with their arms: 711 units with 9
arms, 140 with 10, 132 with 12 and 120 with all 14 (the first four streams of the 30 starts of stratum E, which alone
have P-nx and S1-nx). It has whole schedules, about 10,100 different texts, 4,300 different deployed models, 32,700
different policies and 93,000 deployments, 500 held-out episodes a unit, 1,000 open-loop units, 896 unit-arms with up
to 5,376 invented requests, 12 incomplete units, faults, extra looks and failed looks, also under P-nx and S1-nx, and
one unit with 14 arms and at least 4.9 MB of rows. It takes no registered seed of validation or final data, has no
scientific meaning and is not committed.

**Interruption, damage and publication.** An interruption is tried at every step of the assembly and the evaluation;
the run ends with the same bytes, or makes only the missing seal. At full size the assembly, the evaluation and the
verifier are each really killed once and started again. Both readers refuse cut files, wrong checksums or lengths,
bytes after the end, a changed byte, a file that changes between two readings, and, under correct seals, a second
block, another order, a missing or doubled unit-arm, a deployment of another unit, a record number out of range or
negative, a reference to a missing text, and a wrong digest. Results appear whole, the manifest last, or not at all.

#### The order of work (P13 to P15)

1. The main process listens to the workers and to the solver at the same time. A worker whose policies exist goes on
   at once.
2. When policies are missing and no solver runs, one solver starts with all that is missing at that moment. There is
   never more than one.
3. When it ends, its policies are checked and stored as before. Every worker whose policies are complete goes on.
4. A solver starts beside working workers only when all other processes of the run have at most 4 GiB resident
   together. Otherwise it waits until all workers wait.
5. In the live pass, solver and workers alternate as before, and a request is never open while a solver runs.

**What a failed solve is.** The registered meaning (decision 8; A.13, 4) stays:

| Event | What it means |
|---|---|
| A batch ends and a model has no policy | The solver works through a batch in order and ends at the first model that fails. The first model without a policy is **the model at the break**: it was tried, and is tried once more, alone. The models after it were **not tried** and are asked for again, before newer ones |
| A policy of a batch is refused by the check of the deployment | the model was tried, and is tried once more, alone |
| The attempt alone gives no accepted policy: the solver failed, or was stopped at its own limit of 4 GiB | **the outcome "no policy"**, for the whole run. It is on the disk before a unit is told |
| The solver is stopped from outside, by the watchdog, an interruption or a signal that the run did not send for the solver's own limit | **no outcome and no attempt.** Nothing is written, the run stops, and the model is asked for again after the restart |

So "no policy" still comes only from a failed attempt alone. What changes is that models which the solver never
reached are no longer started one by one. The signals KILL, TERM, INT and HUP count as a stop from outside unless the
run sent them for the limit. Every other end of the solver, a crash of its own included, is a failed attempt. A
focused test runs the same broken batches through the unchanged code at `9b56758` and the changed one, and compares
policies, outcomes, reasons and which models were tried alone.

**Rules that keep the results the same.** The content of a policy depends on the tables file and the settings alone.
The main process alone writes policies and outcomes. The raw files are put together in the order of the protocol.
Requests are sent by the main process, one at a time. After a cut the recovery of A.10 to A.13 applies unchanged. A
solver that is stopped at its limit is written down with its peak, because whether a model has a policy can depend on
that limit.

#### The benchmark (P11, P16)

It measures speed, memory and limits on development data and says nothing about the method.

| # | Order of work | Workers | Units for each | What this step alone changes |
|---|---|---|---|---|
| 1 | present | 2 | 4 | the arrangement of the validation |
| 2 | new | 2 | 4 | the order of work |
| 3 | new | 2 | 2 | the units for each worker |
| 4 | new | 3 | 2 | the third worker |

- **Units.** 24 units of the Wedge domain on its 11 development starts with development seeds, 264 unit-arms: first 8
  units with all 14 arms, then 12 with nine arms, 2 with ten (H1) and 2 with twelve (L, H0 and H1). Whole schedules,
  1,100 evaluation episodes for a learning arm, 500 held-out episodes. By the registered rule these starts would have
  nine arms; they get more for the load alone.
- **Invented answers.** The arms that ask get answers from a stand-in inside the program, as long and as slow as the
  stored answers of T14, some malformed, some truncated, some missing for good. An answer depends on its request
  alone. They are made once in a stand-in live pass and are read from there by all runs. Nothing is sent.
- **Equal for all:** units, seeds, stored answers, code, P14, limits, measuring, and empty folders at the start of a
  run.
- **Order:** a warm-up that is thrown away, then 1, 2, 3, 4, then 4, 3, 2, 1, alone on the machine. When a run passes
  a limit, the watchdog ends it and the arrangement is not run again. When that happens to a second arrangement, the
  benchmark stops.
- **Other parts:** the solver alone with batches of 1, 8, 16, 32 and 40 models, each twice; one broken batch with the
  unchanged and with the changed rule; for every arrangement 8 short units with one fault of each class, a model
  without a policy and a missing answer, once whole and once killed at five points one after the other (while the
  solver works; between the policy file and its entry; between the entry and the answer to the worker; in a worker; in
  the main process).
- **Limits of the solver, in the same work:** it has no address limit and each worker 4,096,000,000 bytes, both read
  from the running process; it is stopped above a very low test limit and the model then has no policy; a start under
  an address limit is refused; at least one solve reserves more than 4,000,000 KiB. When no development model does
  that, the point stays open and is reported. The stored model of validation unit 257 is not solved without a decision
  of its own.
- **Measured in every run:** elapsed time; seconds of every unit and arm; work and waiting of every worker; processor
  time; for every batch its start, size, seconds for each model, incomplete batches and retries with their reason;
  number, bytes and seconds of synchronised writes by kind; all that the watchdog records; the sha256 of every raw
  file.

#### How the benchmark decides

**Two kinds of criteria.** They have different consequences, and the first kind comes first.

| | Criterion | When it is missed |
|---|---|---|
| **Correctness** | | **The acceptance stops**, whichever arrangement it is and however fast the others are. The arrangement is not set aside and none is chosen. The difference is investigated and reported to the project owner before the work goes on |
| B1 | **Same results.** The raw files of all runs are the same, byte for byte: `texts`, `records`, `unit_arms`, `requests`, `held_out`, `open_loop`, `deployments`, `policies`, `protocol`. Left out are `times_raw.json` and the manifest that has its sha256, as registered, and nothing else. Of a run that a limit ended, the finished units are compared | |
| B2 | **Same outcomes.** The same models have a policy, with the same content. No model has "no policy" without a failed attempt alone. Faults, deployment histories and the number of synchronised writes of a unit are the same | |
| B5 | **Recovery.** Killed at the five points and started again, a run ends with the bytes of the run without a cut. The kill comes from outside; the production code has no hook for it | |
| **Engineering** | | **The arrangement cannot be chosen.** Its times still serve for the comparison |
| B3 | **Hard limits.** No limit of the table above is passed | |
| B4 | **Room.** At every moment of both runs all processes but the solver have together at most 3.5 GiB resident, and WSL has at most 8.5 GiB in use | |

A difference is explained only when it lies in a field that is left out above, before the benchmark. An explanation
found afterwards does not make a difference acceptable; it goes to the project owner.

**The choice.** "Less time" means in block 1 and in block 2.

1. Arrangement 4, when it needs at least 10 percent less time than 3 and than 1, and less time than 2.
2. Otherwise 2 or 3, when it needs at least 10 percent less time than 1. If both do, the one with less time in both
   blocks; if the blocks disagree, 3.
3. Otherwise 1.
4. When a time that is needed is missing, when no arrangement meets the engineering criteria, or when the two runs of
   one arrangement differ by more than 10 percent, nothing is chosen and the project owner decides.

**B6, the forecast and the calendar, before the freeze.** The calculation is code (`tests/t15_benchmark.py`) and is
committed before the first run of the benchmark.

- *What it does.* It plays the order of work of an arrangement: which unit goes to which worker, which policies are
  missing at each moment, what one solver process takes.
- *Its inputs* are the committed validation run (how much work a unit-arm of a start has, and which policies it asks
  for), and costs measured in the benchmark: seconds of a learning episode, an evaluation episode, a look of each arm,
  a held-out set and the end of a unit, of a solver start and of a model.
- *The unadjusted forecast* P₀ of the chosen arrangement takes the mean of these costs over both blocks, for the 1,103
  registered units with their arms, plus the open loop, the assembly and the evaluation. It has no margin of its own.
- *The check* predicts each of the eight runs with costs that were not measured in it: from the other block of the
  same arrangement, and for each half of the units from the other half. So neither the run nor the unit whose time is
  predicted has given the costs. For each run the predicted and the measured time, the signed error e = (measured −
  predicted) / predicted and its absolute value are reported.
- *The correction.* **P = P₀ × (1 + max(0, the largest e of the eight runs))**, also when it is below 10 percent. A
  run that was forecast too long does not lower it. Because P₀ is made from means, the spread between the blocks
  enters once, through the correction.
- *A second check without any measurement of the benchmark:* the same calculation with the costs of the validation run
  alone predicts the eight runs. It is committed before the benchmark and reported with its errors. It does not enter
  the correction, because the forecast does not use these costs.
- *Reported:* P₀, P, and P with a further 5, 10 and 20 percent.
- *What no check can show:* starts and streams that are not in the benchmark, and what changes in a run of a day. That
  is why the sensitivity is given.
- **The rule: both complete regenerations go ahead when H + 3 P is at most 138 hours.** H is the elapsed time since
  the authorization of 2026-12-27, 17:13 UTC, and all that is left beside the three passes. It is calculated again
  before the freeze from the hours really used. When the rule is missed, the project owner gets the alternatives with
  their numbers. The design, the regenerations and the protocol are not made smaller by themselves.

**The live pass of the chosen arrangement.** The live pass has the workers and units of the chosen arrangement, in the
present order of work. Before a freeze can be recommended, that pass has been made with development data and invented
answers: three workers with two units each before the benchmark, and when another arrangement is chosen, also with its
numbers. It is checked: the workers and units; solver and workers alternating; the order, identity and number of the
requests, one at a time; the account of the answers, with missing, malformed, truncated and delayed ones; recovery
after a kill; the limits; the same stored answers as in the other passes; and a replay that uses each stored answer
once and gives the same raw files. Its time is part of the forecast.

The arrangement, the workers, the units for each and P are written in the record and are fixed at the freeze, for the
final run and both regenerations alike.

#### The chain of stage 2 with both verifiers (P10)

The unchanged verifier at `9b56758` (sha256 beginning `db368c533a79e869`) and the changed one each accept the
validation run in production mode, the screen, the study input, the evidence of the three passes with both comparison
records, and the manifest after the screen, made in memory and not written. Both refuse a copy with one changed count.

#### Criteria of acceptance

| # | Criterion |
|---|---|
| K1 | All compared files are the same, byte for byte |
| K2 | The study input has the approved sha256 from both readers, and the manifest made in memory the stated one |
| K3 | **Evidence.** Against `9b56758`, `docs/thesis/results/` has exactly one difference: the new file `docs/thesis/results/t15/development/schedule_benchmark.json`. Every file that was committed there is unchanged, byte for byte, and none is replaced, deleted, renamed or made again: the approved input, `approved.json`, the evidence of the validation and of stage 2 among them. `tests/t15_stats.py`, `pomdp/`, `julia/`, the shared and the frozen code have no difference. A command compares the final commit with `9b56758` and says so |
| K4 | Each production command (assembly; evaluate with its verification; study input) has at most 2 GiB resident at full size. Those that start no solver run under 4,000,000 KiB of address space |
| K5 | The made-up set has every stated property, and the verifier reaches its last check |
| K6 | Every interruption ends with the same bytes or with only the missing seal |
| K7 | Every damaged file is refused by both readers, and nothing is published |
| K8 | The production path refuses mixed versions of the code and the output of the comparison |
| K9 | Both verifiers accept the chain of stage 2 and refuse the copy with the changed count |
| K10 | The solver meets each of its limits in the benchmark. The solve above 4,000,000 KiB is shown or reported as open |
| K11 | A wrong digest in an added arm misses item 10 and leaves the line of the registered arms at 0. One in a registered arm shows in both |
| K12 | The verifier imports no reading code of the runner or the evaluator |
| K13 | No present test is weakened or removed. The new tests add at most 2 minutes to the default suite; the long ones are opt-in (`MAAOS_T15_FULL=1`) |
| K14 | B1, B2 and B5 hold for all runs, B3 and B4 for the chosen arrangement, it was chosen by the rule, B6 was applied as written, and its live pass was checked |
| K15 | The number of synchronised writes of a unit is the same before and after the change, for one with 9 and one with 14 arms |
| K16 | The full suite, the gates and CI pass on the final commit |

**When the work stops for the project owner:** a compared file or the study input is another one; a command needs more
than 2 GiB or does not run under its address limit; a verifier refuses a part of the chain; a change is needed in
`tests/t15_stats.py`, a learning module, the solver script, a committed result or a file outside of the scope; the
made-up set cannot be built with really different models; a criterion of correctness is missed; a registered limit is
passed outside of the benchmark. None is solved by a changed criterion.

#### Scope

| Path | Change | Envelope line |
|---|---|---|
| `tests/t15_runs.py`, `tests/t15_loop.py`, `tests/t15_eval.py`, `tests/t15_integrity.py` | the steps, limits, watchdog, order of work, retries, item 10 | 2 |
| `tests/test_t15_*.py`; new: `tests/t15_stress.py`, `tests/t15_benchmark.py` | tests, the made-up set, the benchmark and the calculation of B6 | 2 |
| **`docs/thesis/results/t15/development/schedule_benchmark.json`**, new, the one file that may be added under `docs/thesis/results/`; for this benchmark alone | its measurements, digests and forecast | 3 |
| This ADR, the running record, the suite count | records | none needed |

Nothing under `runtime/`, `shared/`, `app/`, `kit/`, `maaos/`, `domains/`, `pomdp/` or `julia/`, and no new
dependency.

**Sentences of this ADR that change**

| Where | Now | Then |
|---|---|---|
| Workload and budgets | "Julia and the Python workers alternate" | in a run without live requests one Julia process may work while the workers work, and both count toward the 8 GiB; in the live pass they alternate |
| Workload and budgets | "Solves are batched per grid point in one Julia process" | missing solves are batched in one Julia process at a time |
| Workload and budgets | the watchdog | on this machine also above 9 GiB in use in WSL or 256 MiB of swap |
| A.13, 4 | "The outcome of the second solve is written down" | the outcome of the solve alone |
| Stage 9c | what the freeze fixes | also the arrangement, the workers, the units for each and the forecast P |

**What is authorised with it.** This implementation; the benchmark, its solver trials and the opt-in solver tests with
up to three workers and one solver at a time, under all limits above; the chain of stage 2 with both verifiers;
commits, the push to the branch, the text of the draft pull request and CI. **Not authorised:** the freeze; a change
of an approved manifest or approval; new or repeated validation; a run of the study; a solve of validation unit 257; a
live request; expenditure; final data, the final run and its regenerations; an exception to rule 6 of the
research-integrity rules; the merge; T16 and T17.

### A.20 Diagnostic metadata of the live requests (project owner, 2026-12-27)

The project owner approves one addition before the freeze: a file of metadata beside the live pass. What a hosted
model tells of itself with an answer cannot be asked for again, because no request is repeated. It is no evidence of
this phase, and no hypothesis, item, gate, arm, prompt, option or order of requests changes.

| # | Decision | What it means |
|---|---|---|
| 1 | **What is written.** For every attempt a line when it begins and a line when it ends | A unique identifier of the request and of the attempt; the UTC times of both; the latency from a clock that does not jump; how it ended; which attempt of which call it is and whether another one follows; what the provider says of the model, of the tokens (input, output, reasoning) and of the cost; the length of a thinking text that came apart from the answer |
| 2 | **The thinking text is not kept**, only its length | No text of an answer, of a prompt or of the thinking is in the file. The answers themselves stay where 16.4 has them, unchanged |
| 3 | **Only what the provider said.** A value that it did not give is `null`. A zero is a zero that it gave | The client library fills gaps by itself: it takes the name of the model from the request, writes "stop" for every end, estimates missing token counts and computes a cost from a price list. None of that is written as a statement of the provider. The values are read from the raw reply |
| 4 | **It has no influence.** Nothing that learns, proposes, accepts, stops, orders, evaluates or verifies reads it | A failure to write it is told on the error stream and changes nothing else: the request, its answer and the evidence are the same with it, without it and with a broken one. The evaluator and the verifier do not import it |
| 5 | **Where.** In the working folder of the live run, outside of every evidence folder and of every manifest | Whether it is committed after the run is a decision of the owner at that time |
| 6 | **Append-only.** A line is never changed or removed. After an interruption the file goes on | An attempt without its second line was interrupted. A last line that was cut stays as it is, and the next one begins after it |

*Checked with made-up answers alone:* a full, a sparse and an empty metadata block, zeros against missing values, a
failed and a repeated attempt, an interruption before and after the answer, a cut line, a file that cannot be written,
and the same evidence byte for byte with and without the file. A local stand-in for the provider shows that the bytes
of a request do not change. No real request is made for it.

*Scope:* new `tests/t15_diagnostics.py` and `tests/test_t15_diagnostics.py`; in `tests/t15_runs.py` the command of
the live pass alone attaches it (envelope line 2). `tests/t9_live.py` does not change. Nothing is authorised with it
beyond the list of A.19.

### A.21 The last work before the freeze (project owner, 2026-12-28)

The project owner accepts the implementation and the benchmark of A.19 and A.20 at commit `37557d9`, and with them
**arrangement 4** (three workers with two units each, one solver process at most) and **both complete independent
regenerations**. The live pass keeps its present order, one request at a time. The owner authorises the rows below and
nothing else: no freeze, no final request, no final data, no regeneration, no other expenditure, no merge. No
hypothesis, population, seed, arm, statistic, threshold, gate or verdict changes. What A.18 says stands: 30 units a
planning-relevant start, the items 5, 6, 11a and 12 exploratory, and G-CP not to be passed on the final data.

#### 1. The development sample of the live path (N5)

*Purpose:* to see that the live path works with the real provider, and to measure tokens, times, failed attempts and
cost. It is not evidence for a hypothesis. No prompt, option, method or threshold is changed because of it. Jam cannot
show how requests of Wedge will be distributed; the sample says nothing of that.

| What | Value |
|---|---|
| Data | Jam, development: nine starts, one stream each, units and seeds of the runner's own development protocol, arms L, H0 and H1, 40 learning episodes with looks at 10, 20 and 40 |
| Client | `gemma4:31b-cloud`, the prompt and the options of T14 without a change, the ledger, the account and the diagnostic file of the final live pass, arrangement 4, the pinned solver |
| Written down before the first request | `docs/thesis/results/t15/development/n5/protocol.json`: limits, starts, prompt hash, options, versions, the digests of the code and of the script `n5_pilot.py` beside it |
| Limits | 60 logical requests, 60 attempts with every repeat, USD 0.50 at USD 0.14 and 0.40 for a million tokens |
| Expected | 41 requests when no answer needs a revision, about 48 with the share of T14 on Jam (6 of 35); USD 0.09 to 0.15; 10 to 15 minutes |
| Failures | as in 16.4: a request has up to three attempts, twice; what has no answer is recorded. No request is asked again for its answer |
| When a limit is reached | the sample ends there and is reported as stopped. It is not continued. Its costs are still measured; it cannot be replayed |
| Measures | requests, revisions, attempts, failed attempts, tokens of prompt and completion, seconds of an attempt, USD of the ledger; the token counts of the provider in the diagnostic file against those of the ledger, a missing one counted as missing; usable, unusable and cut answers; the replay from the stored answers without the provider |
| Not kept | the text of the thinking (A.20). The answers of the sample are used for nothing else |

*A correction, made after the sample.* The row "Expected" stays as it was committed before the first request. Its
share of 6 in 35 is that of all development requests of T14, most of them on generated models. On Jam it is 2 in 32,
and the row should have said about 44 requests.

*Why the limits hold.* The ledger refuses a request when the price of three attempts of the largest size is not left,
and its count of attempts alone would allow 189. So the script adds two limits: a request is sent only when three more
attempts still fit under 60, and at the HTTP client attempt 61 is refused, as is any other address than the one of the
local daemon. `rehearsal.json` in the same folder has eight rehearsals with the real client against a server on the
same machine that invents the answers: all as expected; every answer unusable; every answer of the largest length; two
of three attempts failing; no answer at all; without the first added limit; after 60 attempts; with another address. In
all of them the sample stays within the three limits, and a second start after a stop sends nothing.

The answers are committed before anything reads them. Then `n5_measure.py`, committed before the first request too,
computes the measures from the committed files, and from them and the stored replies of T14 what the final live pass can
cost.

#### 2. The environment of the live process

The client library counts tokens with the table `cl100k_base`. Without a local copy it would download it. The
installed library brings the table with it (sha256 `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7`,
the value that `tiktoken` 0.12.0 expects), and it loads without a network. For the live process alone, and for nothing
else on the machine, `TIKTOKEN_CACHE_DIR` names that folder, and `LITELLM_LOCAL_MODEL_COST_MAP=True` keeps the library
from downloading its table of prices. The body of a request is the same byte for byte with and without the second one.
The final live pass gets the same two values.

#### 3. Three descriptive analyses, fixed before any final outcome

None has a test, a threshold or a place in the Holm family, and none enters a gate. Each estimate has the 95 percent
interval of 13.2 (B = 9,999, no adjustment, and not calibrated for these contrasts), with the random stream of the
label `t15|descriptive|<name>|<group>` made as `generator` in `tests/t15_stats.py` makes it. They are computed from the committed files of the original
pass, by a script outside of the evaluator, which is committed before it reads a final outcome. A start keeps equal
weight. A start with fewer than two pairs leaves the interval undefined, and the estimate is given alone.

**(a) H1 − S1, the net effect of adding the LLM** (`h1-s1`).

| | |
|---|---|
| Units | the 192 live injected units, 48 starts on 4 streams, that are complete in both arms; pairs of the same unit |
| Measure | horizon return, and episodes to the first semantic recovery restricted at 640 (stratum E alone) |
| Incomplete units | leave both arms. Their number is given for each arm, start and cause |
| Reading | two things differ between these arms: the LLM hypotheses and the weight of the sweep. It is reported beside items 11a and 11b (H1 − S1h) and beside S1h − S1, never in the place of item 11a or 11b |

**(b) S1 − P by how P ended on validation** (`by-stop`). The 22 planning-relevant starts, 30 pairs each (the 660 pairs
of item 4), in groups that are fixed here from the validation run and are not formed again from the final data:

| Group | Starts | What the evaluation episodes of P at the horizon did on validation (2,500 a start) |
|---|---|---|
| F | 11 | ended in a recorded fault of the planner, "chose no action: no alpha vector belongs to an allowed action": all episodes at ten starts, 1,307 at one |
| N | 4 | all halted without a plan. The cause is not stored, and it may be that no action was applicable or that an observation contradicted the model |
| G | 7 | none of the two: goal or the end of the budget |

- The split 11 to 11 is F against N and G together. It is a split **by recorded planner fault**. By **observed
  stopping** it is 15 (F and N) to 7. An earlier note of the project counted the four starts of N among the first
  eleven; that was wrong. On validation the mean return of P is −0.636 in F and in N and 0.651 in G; in N and G
  together it is 0.183, and that of S1 there is 1.291.
- Reported: the estimate and the interval for F, for N and G together, and for N and G apart. No cause is given to a
  halt in N before its episodes were run again and show it. Incomplete units: none are expected, as in item 4.
- F: `R3:Enter:arrived:+:at(agent,goal)`; `R3:CooperateOpen:opened:+:open(door)`; the doubles of the second one with
  `R1:Goto/outcome:agent=A`, `R1:Goto/outcome:agent=B`, `R3:ClearJam:freed:-:jammed(door)`,
  `R3:ClearJam:freed:-:wedged(door)` and `R3:CooperateOpen:wedge:+:wedged(door)`; the doubles of the first one with
  `R1:Goto/outcome:agent=A`, `R1:Goto/outcome:agent=B` and `R3:ClearJam:freed:-:wedged(door)` (the one with 1,307);
  and `R1:Goto/outcome:agent=A` with `R1:Goto/outcome:at(B,handle_left)`.
- N: `R3:Goto:arrived:+:at(agent,place)` and its doubles with `R1:Goto/outcome:at(A,handle_right)`,
  `R3:CooperateOpen:opened:+:open(door)` and `R3:Enter:arrived:+:at(agent,goal)`. G: the other seven of the 22.

**(c) The return of the training episodes** (`training`).

| | |
|---|---|
| Units | all gated injected units, for the arms that learn: P, S0, S1 and S1h, and L, H0 and H1 on the live units |
| Measure | the total without discount over the 640 learning episodes of a unit-arm: 2 for every episode that reached the goal; −0.02 for every attempt, and for one without the goal for the whole budget of 50, as decision 11 counts it; −0.15 for every `ClearJam` that the backend accepted. It is given as a total and for one episode |
| Exact | goals and attempts are in the tally of the unit-arm and the accepted attempts are in its records. In all 320 rows of S1 on validation every attempt has its record. An attempt without a record, by a fault of class B, is counted with its step, and a possible price of `ClearJam` is given as a range |
| Contrasts | S1 − P and S1 − S0 on the gated injected units, H1 − S1 on the units of (a); pairs of the same unit |
| Incomplete units | as in (a) |
| Reading | what learning costs while it goes on, exploration included. It is not the return of a deployed policy and is not compared with the horizon return |

A discounted return needs the order of the attempts inside each training episode, which is not stored for every arm.
If it is wanted, the episodes are run again (about five hours, an estimate), and it is reported apart, with the name "reconstructed".

#### 4. The article of 16.6 in its published version

Compared on 2026-12-28: arXiv:1908.10024v1, Theorem 2.1(1), page 2, and *Statistical Science* 38 (2023), page 109,
Theorem 2.1, part 1. For X with the Poisson binomial distribution of (p₁, …, pₙ) and X̄ binomial with n and the mean
p̄, both state P(X ≤ k) ≤ P(X̄ ≤ k) for 0 ≤ k ≤ np̄ − 1. **The inequality and its condition are the same in both.**
The bounds were computed again: 4 of 200 gives 4.51804 percent, where np̄ − 1 is 8.036, and 38 of 1,000 gives 4.95129
percent, where it is 48.513; so k = 4 and k = 38 satisfy the condition. The theorem needs independent trials and
allows unequal probabilities. For item 1 the units have their own seeds and no shared state. For item 3 this holds for
the average over the 100 fixed models, with the samplers independent given the models; what holds for models of the
generator beyond these 100 is the separate analysis that resamples models as clusters. No gate changes.

#### 5. What is kept until the thesis is submitted

| Kept, for each of the three passes in a folder of its own | Why |
|---|---|
| the policy files (about 2 GB a pass, an estimate), the logs of the solver and of its batches, the log of the watchdog | they are not committed, and a difference between passes could not be explained without them |
| the ledger, the raw answers and the account of the live pass, also committed (16.5) | they cannot be made again |
| the diagnostic file of the live pass, outside of every evidence folder (A.20) | the same |
| the logs of the comparison of one broken batch under the old and the new rule | the record names them |

No pass reads a policy, an answer of the solver or a cache of another one. Nothing of this is removed before the
submission without a decision of the project owner. A second copy on another disk after each pass is recommended.

#### 6. What the freeze will need

After the sample the record gets the measured costs, a proposal for the limit of the final live pass and the hours
used. Each needs its own decision of the project owner. A joint authorization of the final passes would name: the
approved manifest and the protocol by their digests; one live pass, its answers committed before anything reads them;
the offline passes one after the other, each verified before the next one starts; and a stop at any difference that is
not explained.

*Scope:* new files in `docs/thesis/results/t15/development/n5/` (envelope line 3), this ADR and the running record. No
file of the harness, the tests or an earlier result changes.

*Sentences of this ADR that change:* in 16.6 and Part E the published version is no longer open; in Part F the
correction of the memory (A.16 to A.19), the added comparisons with S0 and the question on item 10 (A.19) are closed, and N5 is authorised with this
amendment.

### A.22 The protocol freeze and the authorization of the final run (project owner, 2026-12-28)

The project owner accepts the development sample of A.21, the amendment A.21 and the engineering work at commit
`f0c929e`, and approves the freeze (stage 9c), the one final live pass, the final run and both complete regenerations.
Everything below is committed before the first final request. Nothing of the final set had been made or read by then.

#### 1. What is frozen

| | File or place | sha256 |
|---|---|---|
| The final manifest | `docs/thesis/results/t15/protocol/benchmark_screened.json` | `b22b860004ed1a6cc302b1cbe70fda8115d4ccdfe63bd57490622776c546e948` |
| The protocol of the final set | follows from the manifest; `raw/protocol.json` of every pass | `4c1c7e798ce8b0158f41c571f83a81cb762e4d24fa07dc0884d81635882b8a99` |
| The input of the study | `docs/thesis/results/t15/design/study_input.json` | `039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6` |

- *How they were checked.* In a new clone of `f0c929e` the command `design` made the manifest once more from the
  committed inputs. The digest of the protocol was calculated from that file with a canonical form written for the check
  and not with the one of the harness. All three are the approved ones.
- **The scope of the final data is unchanged:** 1,103 units, 11,063 unit-arms, 660 pairs of item 4 (22 starts, 30 units
  each), 896 live unit-arms, S0 at 19 and at the three stricter factors.
- **The confirmatory planning protocol (13.6) is the design that A.18 kept:** 30 units a planning-relevant start.
- **D7 is approved** on the committed inverse witnesses and this manifest.
- **What cannot be passed is confirmed.** G-CP cannot be passed on the final data (A.17): it is missed when item 4 is
  missed and not evaluable otherwise (A.18). The items 5, 6, 11a and 12 are exploratory. They keep their places
  and their hypotheses, and a member of the family of seven among them enters with p = 1. Each is reported with this
  limitation. No gate changes.
- **The arrangement is number 4 of A.19:** three workers with two units each and at most one solver, for the live pass
  and all three offline passes. In the live pass solver and workers alternate; in the offline passes one solver may work
  while the workers work. P is 21.82 hours.

#### 2. The entries in `approved.json`

The entries of before stay. New are `final`, the digest of the manifest, and `live`, the budget named
`final-2026-12-28`.

| Entry of the live budget | Value |
|---|---|
| Folder of the evidence | `docs/thesis/results/t15/live/final`; the account is one for the set, outside of the repository, and is never reset or replaced |
| Logical requests; attempts with every repeat; pauses | 5,376; 16,137; 3 |
| US dollars, with all that is set aside | 30 |
| Prices for a million tokens | 0.14 of prompt, 0.40 of completion. Cached prompt tokens are charged at the full price, as before |
| Tokens of an attempt at most | 40,000 of prompt, 500 of them for the template; 32,768 of completion |
| Set aside | USD 0.0187072 for an attempt; a request is sent only when three of them, USD 0.0561216, are left |

- *Checked on 2026-12-28 on the pages of the provider:* both prices for `gemma4:31b-cloud` (cached prompt tokens are
  cheaper); three requests at the same time in the plans for one person, and this pass sends one at a time; no
  retirement of a cloud model is scheduled. The pages give no number for a limit per hour or week.
- The limit is separate from that of the development sample. It is no expected bill (A.21 and the record give USD 5 to
  14). There is no automatic increase, no purchase of credit and no change of a subscription.
- After a terminal stop no request follows, and an unfinished live pass is not evaluated.
- The model, the options, the prompt and the client are those of the sample: prompt
  `6804b8b19d5f3c03c2f9b6b08476c6a686d7811ec70e0bc53eab2f5728d3bfa7`, DSPy 3.1.0, LiteLLM 1.80.11, tiktoken 0.12.0,
  Ollama 0.40.22.

#### 3. The order of the work

| | Step | Rule |
|---|---|---|
| 1 | The freeze is committed. A CI run that covers the reviewed implementation has passed before the first request | The project owner changed the time of this check: preparation and freeze did not wait for it. The run on `f0c929e` failed in one test, which read the protocol file of the development sample as that of a run (part 7). So the first request waits for the run on the commit with the correction. The code of a run (`RUN_CODE`) has no difference between `f0c929e` and that commit |
| 2 | The live pass, once | command `collect`, in a clone that nothing else changes; the diagnostic file of A.20 stays outside of the repository |
| 3 | The raw answers, the header and the ledger are committed | before anything reads them |
| 4 | The original final pass: every arm of every unit, from empty caches, and the open loop of item 3; the raw files are committed; then the evaluation with the verifier | commands `replay` and `evaluate`; no request |
| 5 | Regeneration 1, compared; then regeneration 2, compared | each in a clone and with caches of its own, each solving everything again. The next begins only when the one before gave the same raw files and the same results, byte for byte |
| 6 | The descriptive analyses (part 4), the audit of the numbers, the gates, CI, the report | after step 5. Then the phase stops for the project owner |

- **The commit of a pass.** `source.json` names the commit from which a pass began, and a regeneration has to give the
  same bytes. So all three passes begin at the commit of step 3. Before its evaluation a regeneration moves to the
  commit with the raw files and the results of the original pass, which the command asks for. The code is the same in
  both, which the command checks.
- **What stops the work:** a difference between passes that is not explained; another digest than the approved one; a
  terminal limit of memory, requests, attempts, pauses or dollars; evidence that a check refuses; a conflict with the
  protocol. All evidence stays as it is.
- A regeneration shows that the result can be reproduced from the same seeds and stored answers. It is no replication.

#### 4. The script of the descriptive analyses

`tests/t15_descriptive.py` makes the three analyses of A.21, 3 and nothing else. It is outside of the runner, the
evaluator and the verifier, and none of them imports it. It is committed with this amendment and was tried on made-up
values and on a development run. What A.21 left to be said:

- *A start without a pair.* It is not dropped, and its weight does not go to the other starts: the estimate is then not
  available. With one pair in a start the estimate stands alone, and so it does when all differences are equal.
- *The training return* is exact, in hundredths. An attempt without a record is counted with its step, and the possible
  price of `ClearJam` is a range. An episode that a fault ended after a complete attempt can have reached the goal; when
  the records leave open which of several did, that is a range too. Then the numbers are given at both ends. Whether an
  attempt without a record reached the goal is not known, and it is not counted; the output says so, with the number of
  such attempts of each arm.
- *Every estimate* of A.21, 3 (c) has the interval, the means of the single arms among them, with the name of the arm as
  the group of the stream. The totals are given for one episode too.
- *The groups* F, N and G are written in the script by the names of the starts. A run whose planning-relevant starts of
  stratum E are other ones is refused. No cause is given to a halt of group N.
- The discounted training return (A.21, 3) is not made before the delivery (project owner, 2026-12-28).

#### 5. The calendar (B6)

H counts from 2026-12-27, 17:13 UTC, with everything outside of the three passes. The hours up to the freeze are the real
ones.

| Hours | Realistic | Adverse |
|---|---|---|
| Used at the freeze | 19.3 | 19.3 |
| Until the first request, a second CI run included | 1.6 | 1.6 |
| Live pass: 3.65 of our own work and the requests | 12.4 (3,421 at 9.22 seconds) | 20.5 (5,376 at 10.31 seconds, three pauses of half an hour) |
| Commits of the evidence | 0.5 | 1 |
| Interruptions | 2 | 4 |
| Verification, audit, report, CI | 8 | 12 |
| **H** | 43.8 | 58.4 |
| **H + 3 P, at most 138** | **109.3** | **123.9** |
| The same with P 20 percent longer | 122.4 | 137.0 |

**The rule holds, and both complete regenerations go ahead.** These are forecasts: none includes a second attempt at a
pass that has to be made again as a whole.

#### 6. The five questions of stage 9c

| Question | Answer |
|---|---|
| Is every measure, threshold, arm, budget, seed and stop rule committed before the final run? | Yes: in the manifest, in this ADR through A.22, in `approved.json` and in the code of `f0c929e` |
| Was anything chosen on validation beyond the five registered purposes? | The three added comparisons with S0 and the groups of A.21, 3 (b) are informed by validation. Both are named so, are outside of the family of seven and enter no gate |
| Are the gate definitions executable? | Yes: the evaluator computes every item from result files, and the verifier does it again with its own code (S7b, A.19) |
| Does the calibration of the selected design meet the standard for every null? | For item 4 yes. The items 5, 6, 11a and 12 miss it (A.17); the project owner kept the registered protocol (A.18, and part 1 here) |
| Are the retry ceiling and the live budget those approved? | Yes, part 2 |

#### 7. The failed CI run on `f0c929e`

One of 4,012 tests ended in an error. `tests/test_t15_benchmark.py` checks that the benchmark shares no unit with another
development run, and reads for it every `protocol.json` of a development folder. The file of the live sample (A.21) has
the same name and states the number of its units and not their list. The sample had used units 0 to 8 and the benchmark
300 to 347, so the rule that the test guards was never broken. The test now takes the units of the sample from its
stored answers and compares their number with the stated one. No file of the evidence and no code of a run changes.
The error was not seen before the push because the sample was committed with the gates for documents, which do not run
this module; files that a test reads need the module too.

*Scope*

| Path | Change | Envelope line |
|---|---|---|
| `tests/test_t15_benchmark.py` | the one test of part 7 | 2 |
| `tests/t15_descriptive.py`, `tests/test_t15_descriptive.py` | new; part 4 | 2 |
| `docs/thesis/results/t15/protocol/benchmark_screened.json` | new; part 1 | 3 |
| `docs/thesis/results/t15/protocol/approved.json` | the two entries of part 2 | 3 |
| `docs/thesis/results/t15/live/final/`, `docs/thesis/results/t15/final/`, `docs/thesis/results/t15/descriptive/` | new; the evidence and the results of steps 3 to 6 | 3 |
| This ADR, the running record, the suite count | records | none needed |

**Not authorised:** the merge; more expenditure than part 2; new or repeated validation; a repeated study of stage 2; a
change of the protocol; T16 and T17.

### A.23 Acceptance of the phase as delivered (project owner, 2026-12-31)

The project owner accepts the implementation and the scientific results of T15 as delivered, after the independent
closing review of `9a91e7d` and with the clarifications of `1363b55`: all documented deviations, negative findings and
limitations are included. This is the implementation acceptance. It changes no verdict, and it is not the merge.

1. **Regeneration 1 is accepted as valid** although its evaluation was started once before its replay had ended
   (2026-12-30). That stays recorded as a departure from the order of A.22, 3, with its circumstances and with the
   evidence for the conclusion that no scientific result was affected.
2. **The missing logs are accepted as documented gaps in the retention of evidence.** Of the logs that A.21, 5 names,
   the single readings of the watchdog and the messages of the solver were not written. What cannot be reconstructed is
   named in the record. Every record that exists is kept. Neither the experiment nor a regeneration is repeated.
3. **The implementation and the scientific results are accepted,** with the registered verdicts as they are:

| | Verdict, unchanged |
|---|---|
| Gate G-CN | met |
| Gate G-CP | not evaluable |
| Items 1 to 4 and 7 to 10 | met |
| Items 5, 6, 11a and 12 | not evaluable; exploratory |
| Item 11b | missed |
| The hypotheses of the LLM (gemma4:31b) | no benefit demonstrated |
| S1 against the stronger baselines, S0 at 100, 1,000 and 10,000 | no overall superiority demonstrated: S1 recovers less often and makes fewer incorrect additions |

4. **Lessons for T16 and T17** are in the running record and in the roadmap. The first of them: before an experiment is
   run, it is verified that the records it has to keep are being written.

The full text, with what is kept until the submission of the thesis, is in the running record, section "Owner decisions
(2026-12-31, acceptance of T15)".

*Scope*

| Path | Change | Envelope line |
|---|---|---|
| This ADR, the running record, the roadmap | records of the acceptance | none needed |
| `CLAUDE.md`, the status table; `.claude/rules/v1-scope.md`, one heading | T15 stands with the delivered phases; no rule changes | none; project owner, 2026-12-31 |

**Not authorised:** another run of the experiment or of a regeneration; a live request; more expenditure; a change of
the registered procedure; T16 and T17. The merge is made by the project owner.

## Part B. The decisions

### Source and accepted architecture

Source (the supervisor's v5 document), with classes. Statistical or model-selection code
decides whether the evidence supports a change, and provisional changes are versioned and
validated before they are committed (sec. 4.4, E). The patch validator checks trace support
and regression before commit (sec. 7, E). An episode-end hook for post-episode closure (sec. 9,
E; its place in the runtime, C). The regimes of sec. 9.1 (E; their mapping to arms, C).
Provenance and model version for every decision (sec. 11, E). Held-out likelihood, structural
precision and recall, sample efficiency and task metrics (sec. 15.3, E). The phase's own (R):
the anytime-valid rule and its ledger, the repair categories, prospective confirmation, the
replacement of a forced relaxation, sequential null control, the strata. Implications (I): one
loop per episode, replacement between episodes, one checked deployment record.

Accepted by the owner and not reopened: the session above the executive with no runtime
change; a fresh environment and loop per episode; applicability derived from the deployed
model; atomic replacement of model and policy; full refitting after a structural change;
mandatory solver-written policy provenance with no Python-only fallback; versioned modules
beside the frozen ones; no restriction learning in T15; R-AV without a per-element price;
α = 0.01; the fixed benchmark; historical baselines S0, L and H0 with their documented limits,
as an exception for historical comparison only.

### Decision 1. Evidence, the law of a model, the T15 likelihood

**1.1 Records.** A unit is one session: a start model, a stream of seeds, an arm. Its evidence
is the sequence of records in the order collected. A record is an initial record s_0 (the full
literal state at the start of an episode) or a step record (s, a, s', o): pre-state, attempted
call, post-state, observation name. The refusal flag and the offered calls are stored beside a
record and are not part of it.

**1.2 The law.** A model is a document X with parameters θ, each with its declared Beta prior.
Its law is the IR's, in the factorisation of ADR T13, decision 2 (`pomdp/score.py`):

- p_X(s_0; θ) = 1[the observable part of s_0 is the problem's] · (hidden-prior factors);
- p_X(s', o | s, a; θ) = 1[a is an action of X, applicable in s, and s is not a goal state]
  · P_out(s' | s, a; θ) · Π_channels P_c(o_c | ·; θ). P_out sums over the outcome labels whose
  effects give s'. A record that both labels of a Bernoulli give has outcome factor 1 (the
  frozen scorer's "unidentified" records).

| Part of the executive evidence | Treatment |
|---|---|
| Initial state | a record; sums to 1 over the hidden completions |
| Attempted action | not modelled: chosen from the past (P3); the law conditions on it |
| Outcome, a refusal included | a refusal is the value (s' = s, the encoder's observation) with the probability the model gives it |
| Observation | one factor per channel |
| An action the model lacks or does not allow | probability 0 for every outcome; excluded for the head by the derived gate |
| Episode end | a stopping rule; no factor |
| A fault | decision 4 |

For the head the law is a probability on every attempted pair: the session offers only what
the head's derived gate offers, and no admissible operation shrinks applicability. For a
candidate a sub-probability is enough. Three things are established by test and not assumed
(S1). The reference model evaluates fixed parameter values and L15 integrates over their
priors, so the two are not compared directly.

1. *Kernels at fixed values.* At fixed parameter values the initial and the transition kernel
   of the law equal those of `pomdp.reference.ReferenceModel` at the same values, on every
   state that is not a goal state and every applicable action, and sum to 1 there.
2. *The integrated likelihood.* L15 equals exact Beta integrals computed apart, a parameter
   used by several records included: for Beta(1,1), two successes of one parameter have
   probability E[θ²] = 1/3, not 1/4.
3. *Conventions that differ on purpose.* The reference model and the compiled tables make a
   goal state absorbing and an inapplicable call a no-op with default symbols, because a
   planner needs a total function. The evidence law gives probability 0 to a record whose
   pre-state is a goal state or whose call is inapplicable or unknown (the fitter's kinds
   `goal_state`, `not_applicable`, `unknown_action`). A backend refusal of an applicable call
   is neither: it is an outcome with the probability the model gives it.

**1.3 The T15 likelihood.** With c(X; D) the number of records of D that X makes impossible
and (U_j, V_j) the exponents the frozen scorer counts (`Score.exponents()`):

    L15(X; D) = 1[c(X; D) = 0] · Π_j B(a_j + U_j, b_j + V_j) / B(a_j, b_j)

It is 0 as soon as one record is impossible. It is computed in a new module from
`Score.contradictions` and `Score.exponents()`; the frozen scorer is read and not changed.

**1.4 Touched parameters (Lemma 1).** An item is a skill or the hidden prior. A record belongs
to one item, which gives all its factors. For documents X and M of one interface, K(X, M) is
the set of items whose written definition differs, and Θ(X, M) the set of parameters that an
item of K names in either document, or that only one document declares.

*Lemma 1.* Let h be a set of records that neither X nor M contradicts. Then (a) a record of h
in an item outside K has the same monomial under both; (b) a record of h in an item of K has a
monomial in parameters of Θ only; (c) every parameter outside Θ has equal exponents in X and M
on h.

*Proof.* (a) The item and everything it reads are the same text in both documents. (b) A
record's monomial names only parameters its item names. (c) follows from (a) and (b); on h
neither scorer drops a record, so `Score.exponents()` returns these sums. ∎

The lemma is about jointly supported histories and nothing else. A touched parameter that also
occurs in an item outside K is counted in full on both sides and does not cancel. On a history
with a contradicted record the frozen scorer drops every factor of that record, so raw
exponents are not compared there: the statistic is then fixed by the zero rule.

**1.5 The prospective predictor.** For a document X and an episode boundary r, the usable
counts (U_j^r, V_j^r) are X's exponents over the records of D_r that X does not contradict.
For the segment E of the records after r, with (u_j, v_j) X's exponents on E:

    Pred_X^r(E; Θ) = 1[X contradicts no record of E] · Π_{j in Θ ∩ par(X)}
                     B(a_j + U_j^r + u_j, b_j + V_j^r + v_j) / B(a_j + U_j^r, b_j + V_j^r)
    Lmax_M(E; Θ)   = 1[M contradicts no record of E] · Π_{j in Θ ∩ par(M)} (u_j/n_j)^u_j (v_j/n_j)^v_j

with n_j = u_j + v_j and 0^0 = 1; a touched parameter with no trial on E (n_j = 0) has the
factor 1. Pred is defined for every X and r, since its denominators are positive; nothing is
divided by a likelihood of the history. A record of E that X makes impossible gives 0, and the
entry's predictor then stays 0 on that segment at every later look: the indicator is over all
of E, and an entry's evidence start does not move. When X contradicts no record of D_r it
equals L15(D_n)/L15(D_r) on the touched factors, which is ordinary conditioning. When X
contradicts a record of D_r it is a registered predictor that starts from the counts of the
records X can explain, and it is not presented as conditioning on the complete history. The
contradictions of D_r stay in the store, in the audit trail of the change and in the status of
the head.

**1.6 The statistic.** A ledger entry (X, w, r) on head M has λ = Pred_X^r(E; Θ) / Lmax_M(E; Θ)
with Θ = Θ(X, M). For a sweep entry r = 0. Stage T runs only on a head that contradicts no
record, so the denominator is positive. Restricting to Θ matters: with full likelihoods every
parameter a hypothesis does not touch would cost about (1/2) ln n nats for nothing.

### Decision 2. The ledger and the assumptions

For each head structure M there is one ledger, keyed by the digest of the structure and kept
for the whole unit. An entry is (document, weight, evidence start, status, provenance). The
capacity is 1.

- **Sweep share γ_S.** pool(M) is the set of candidates of M that pass the admissibility table
  and the parameter rule (decision 6). The filter is applied first; each member has weight
  γ_S / |pool(M)| and evidence start 0. An empty pool gives zero entries and leaves the share
  unused; nothing is divided by zero. The pool is a function of M's document alone.
- **LLM reserve γ_L**, fixed before any collection: three round slots of γ_L/3, each of three
  alternative slots of γ_L/9. The admissibility table and the parameter rule are applied to
  every group and to the complete document of every union before any weight is given. Half of
  an alternative's slot goes to the union of all its remaining groups and half is divided
  evenly among its other admissible unions. A share whose holder is inadmissible, refused or
  absent is void. The evidence start is the last record before registration. An alternative
  that the evidence at registration contradicts is refused.
- **When a round is asked:** on the current head after stage F, at a look that follows a
  deviating episode or a greedy episode that ended without the goal; T14's request and prompt
  "h2" unchanged, through `pomdp.hybrid_r1`; at most three rounds in a unit.
- Arms: γ_S = 1, γ_L = 0 (S1); γ_S = 1/2, γ_L = 0 (S1h); γ_S = γ_L = 1/2 (H1).

| Event | Rule |
|---|---|
| Unused weight | void; not given to anything else |
| Consumed weight | fixed at registration for the document and the evidence start; not raised, not moved, not returned by a failed deployment |
| Duplicate | a document registered again is a new entry with its own weight, start and provenance (look, round, slot, the groups it was built from); the wealth of a document is the sum over its entries |
| Crossing | a document crosses when the sum of w·λ over its entries reaches 1/α at a look |
| Refit | changes values only; the ledger is keyed by structure |
| Head left and reached again | its ledger resumes; no new reserve |
| Adoption | an entry is adopted by the operations that give its document on the current active lineage (decision 7.1), verified by the document's sha256; otherwise the adoption is refused and recorded |

**Assumptions** (for a head M and a unit):

- **P1, correct model.** For some θ*, the backend's law of an initial state, and of (s', o)
  given the past and an attempted (s, a) that M's gate offers, is M's law at θ*.
- **P2, complete records.** Every initial state and every outcome the backend draws enters the
  evidence once, in order; no record is removed or altered.
- **P3, non-anticipation.** The next call, the exploration draws, an LLM answer, a solver
  result, a pause, the time of a look and the decision to stop are functions of the past and
  of randomness independent of the outcomes still to come.
- **P4, ledger.** A sweep entry is a function of M's document alone. An LLM entry's document,
  weight and evidence start are functions of the past at its registration. The weights of M's
  ledger sum to at most 1.
- **P5, censoring.** If the backend may have drawn something that is not recorded, no crossing
  is evaluated in that unit from that moment on.

### Decision 3. The theorem, its proof and what is claimed

**Theorem.** Fix a structure M. Under P1 to P5 for M, for every θ*, with probability at least
1 − α no document of M's ledger crosses at any look of the unit.

*Proof.* Fix θ* and an entry h = (X, w, r). The touched factors alone are not a law over
complete records: only the product with the untouched factors is. So the proof builds the full
law first. Write a record's probability as p_X(z; θ) = T_X(z; θ_Θ) · R(z; θ_rest), and the same
for M with the same R on jointly supported records (Lemma 1). For t > r let

    Q_h(z | past) = R(z; θ*_rest) · ∫ T_X(z; φ) π_X^r(dφ | z_(r+1) .. z_(t−1)) ,

X's one-step predictive with its untouched parameters at their true values and its touched
parameters mixed by the predictor of 1.5, updated on the records after r. Q_h is a mixture of
laws p_X(· ; φ, θ*_rest), each of total mass at most 1 over complete records, so its mass is
at most 1; the mixing measure at r is a function of the past at r. Put

    S_h(n) = Π_{t = r+1..n} Q_h(z_t | past) / p_M(z_t; θ*) ,      S_h(n) = 1 for n ≤ r.

Only now R cancels, in every ratio: S_h(n) = Pred_X^r(E; Θ) / Π_t T_M(z_t; θ*_Θ).

(i) *Supermartingale.* Given the past and the attempted pair, z_t has M's law at θ* (P1, P2),
and the protocol's own choices change nothing (P3). So the conditional expectation of
Q_h/p_M is Σ_{z : p_M(z; θ*) > 0} Q_h(z | past) ≤ 1. S_h is a nonnegative supermartingale; a
constant mean is not claimed.

(ii) *Ledger.* W(n) = (1 − γ_S − the LLM weights registered by n) + Σ w_h S_h(n). An LLM entry
enters with S_h = 1 as its weight leaves the first term, so W does not jump; weight and time
are functions of the past (P4). W(0) = 1 and W is a nonnegative supermartingale.

(iii) *The computable statistic is smaller.* Lmax_M(E; Θ) ≥ Π_t T_M(z_t; θ*_Θ), so
λ_h(n) ≤ S_h(n) and Σ w_h λ_h(n) ≤ W(n).

(iv) *Ville's inequality:* P(sup_n W(n) ≥ 1/α) ≤ α. Looks, retries and the end of the session
only choose times (P3); after a censoring nothing is evaluated (P5). ∎

**What is claimed.**

- **C1, formal and gated.** If the initial model is correct, the probability that its structure
  is ever changed in the unit is at most α = 0.01, under P1 to P5 and the action support the
  derived gate declares. Stage F needs a record of probability 0 under the head; every other
  change is a crossing.
- **No claim conditional on reaching a document.** For a fixed correct document the theorem
  bounds the event that its ledger crosses at some look. It does not bound that probability
  given that the session has reached the document.
- **C2, empirical.** Incorrect repairs made from an incorrect head, and relapse after recovery,
  are measured (decision 14). No theorem is extended to them.
- **First adoption.** Let the initial model be correct, and let the first structural
  transaction consist of one change X, adopted at τ. Its confirmation statistic is one entry
  of weight 1 with evidence start τ against the initial model, so P(X is adopted and then
  confirmed on that one segment) ≤ 0.01 × 0.05 = 0.0005. The bound is for that event only: one
  change, confirmed against the correct initial model, with no restart of the segment. A first
  transaction with several changes, and every later adoption, rollback or retry, is outside it.
  The event is recorded on its own in the log and in the results, apart from every other
  confirmation, with the conditions that place a unit inside or outside the bound.
- **Not covered:** a head that is nearly but not exactly correct; evidence without the true
  hidden states (T17).

### Decision 4. Faults and censored evidence

| Class | Examples | Rule |
|---|---|---|
| A, before any draw and determined by the past | a planner failure, a grounding or validation fault before execution | no outcome was drawn; the records of the episode stand; testing goes on |
| B, a draw may be hidden | a fault at reset or sync, during execution or observation, a malformed backend return, a fault in the belief update after execution | below |

A record is **trustworthy and complete** when its pre-state, call, post-state and observation
were all read from the backend, and its pre-state follows from a recorded state: the reset
state of its episode or the post-state of the record before it.

After a class-B fault:

- the complete records before the fault point stand; the incomplete one goes to a separate
  list and is not evidence;
- state continuity is lost for the rest of that episode: the episode ends there, no later
  record of it enters the evidence, and collection resumes with the next episode, whose fresh
  environment is a clean reset with a recorded initial state. The episode is not run again, also not
  after a cut, once it is written down (A.13, 1, and the note on rows 1 and 2);
- the unit is fault-closed: stage T, forward confirmation, the reverse test and replacement
  are not evaluated again in the unit (P5);
- R1 and forced repair continue, on trustworthy complete records only; refits and deployments
  continue;
- the unit is marked fault-affected, analysed as it ran and reported apart. If more than
  1 percent of the units of an item are fault-affected, the item needs the owner's review, which is
  told beside the verdict (A.11, 9).

*The backend's limit of 200 primitive steps* (A.8, 3) is not the executive's budget of 50
attempts. When it is met between two calls, the next call is refused before a draw: class A. When
it is met inside a call, a draw could be missing: class B. An episode that meets it is counted
apart by collection phase and arm, with its primitive steps, its end, whether an outcome could be
hidden and the class of its fault. Its complete prefix is kept, it is scored by decision 11 and it
is not run again.

*Why the bound survives.* Every look at which a test is evaluated lies before the faulted
episode, where the stored evidence is the full sequence of what the backend drew. The process
W of the theorem is defined on that full sequence whether or not later outcomes are recorded,
and the bound is over all n; the evaluated looks are a subset of those times, whatever decided
the fault.

### Decision 5. The error budget, the thresholds and the enumeration tests

The theoretical budget is α = 0.01. The empirical criterion of the gate is separate: the exact
one-sided 95 percent upper bound of the observed rate below 0.05, which is at most 4 events in
200 units (4.518 percent) and at most 38 in 1,000 (4.951 percent).

Thresholds at α = 0.01 on the true Wedge document (pool 3,007):

| Hypothesis | Threshold on λ | Nats | Records, one entry at certainty against 1/2 |
|---|---|---|---|
| Swept, S1 | 300,700 | 12.61 | 19 |
| Swept, S1h and H1 | 601,400 | 13.31 | 20 |
| LLM, the union of all groups | 3,600 | 8.19 | 12, after the proposal |
| One of its other unions, 6 groups | 223,200 | 12.32 | 18, after the proposal |
| Confirmation | 20 | 3.00 | 5, after adoption |

The record counts illustrate one entry that predicts every record with certainty against a
head at 1/2. They are not sample sizes.

**Enumeration tests.** On toy models with two contexts and binary outcomes, exact
probabilities by dynamic programming in `Fraction`s. The state holds whatever a future
decision can depend on: the counts per context; for every registered entry its hypothesis,
weight and the counts at registration; the slots that remain; the ledger status; in test 5 the
head. The tests take α as a parameter and run at 1/5 and 1/20 so that crossings are reachable.

| Test | Required | Default suite | `MAAOS_T15_FULL=1` |
|---|---|---|---|
| 1 adversarial action policy | crossing probability ≤ α | horizon 32 | 60 |
| 2 adaptive registration from a menu | ≤ α | horizon 12 | 16 |
| 3 support mismatch; the 20-record case (10 and 10, a one-label candidate: frozen marginal 1, L15 = 0, no crossing) | no crossing | horizon 32 | 60 |
| 4 failed deployments and retries | weight, entries and crossing probability unchanged | horizon 12 | 16 |
| 5 reach a correct head and leave it | the unconditional event ≤ α | horizon 12 | 16 |
| 6 censoring that depends on the hidden value | above α if testing continues, ≤ α if it closes | horizon 32 | 60 |
| 7 first adoption confirmed on one segment | ≤ α × (1/confirmation factor) | horizon 12 | 16 |

*Reachable crossings.* Each of tests 1, 2, 4, 5 and 7 holds at least one adversarial
configuration in which a crossing has nonzero probability under the null; the exact
probability is asserted to be positive and at most its bound, so that no bound is met
vacuously.

*Broken implementations.* The tests are also run against deliberately broken variants of the
rule, each of which at least one test must reject: the maximum in the denominator replaced by
the prior mean; an evidence start moved before its registration; weight moved to the leading
entry after evidence was seen; an impossible record skipped in place of setting the predictor
to 0; testing continued after a censoring. A variant that no test rejects is reported to the
owner: it would mean the tests do not protect that rule.

The default tests have a ceiling of 60 s in all, measured in S1; if they exceed it the
horizons are lowered, not the ceiling raised.

### Decision 6. Repairs: categories, admissibility, parameters, groups

**6.1 Categories.** A contradiction of the head has a kind (`pomdp.fit.REASON_KINDS`). Under
the derived gate the kinds that occur are `no_outcome`, `no_observation` and `initial_state`.

| Category | Operations | When | Test needed |
|---|---|---|---|
| **F1, local stochastic relaxation** | for one contradicted record, on every factor of it that has probability 0: `set_distribution` on the case that selects the record, from one label (or symbol) to a Bernoulli over that label and the declared one that gives the record, each with a fresh Beta(1,1) parameter. The operations of one record are one repair | stage F, first | none: the head is the value 1 of the relaxation |
| **F2, other forced repair** | `add_effect` that makes a declared label give a post-state no label gives | stage F, only when no F1 repair lowers the contradictions | none to adopt; provisional until confirmed |
| **T, structural explanation** | `split_case`, `narrow_case`, with a fresh parameter where the new case needs one | stage T only | the wealth test of decisions 1 to 3 |
| **W, withdrawal of a relaxation** | a tombstone on one F1 repair: the effective lineage is replayed without it (7.1) | replacement only (7.6) | the conditions of 7.6 |
| **U, unresolved** | — | no F1 or F2 repair lowers the contradictions | — |

Stage F takes the F1 repair that removes most contradicted records, ties by canonical order
with the tie recorded, then F2 the same way. It does not take a category-T operation: a
structural explanation of a contradiction has to pass stage T on top of the relaxation.

**6.2 Admissibility**, a table by operation kind and form, enforced by code for stage F,
stage T, the sweep and every LLM alternative:

| Class | Kinds | In T15 |
|---|---|---|
| Admissible | the forms of F1, F2 and T; `add_parameter` with the operation that uses it | as their category says |
| Narrow exception | W: the withdrawal of one F1 repair of the same unit, under the conditions of 7.6. It is the one authorised exception to the no-restriction rule (project owner, 2026-12-24). General label removal stays prohibited | 7.6 only |
| Restriction | `merge_cases`, `remove_case`, `widen_case`, `remove_effect`, `add_precondition`; `set_distribution` that drops a label, puts a declared parameter in place of another, or replaces a label; `remove_parameter` except as bookkeeping | not committed; a swept one gets no entry; an LLM group that holds one is dropped with the reason; reported as "not tested, T16" |
| Inert under the derived gate | `remove_precondition` | not proposed: the session does not attempt a call its head does not offer |
| Outside T12's learner set | every other operation | refused, as in T14 |

Applicability does not shrink; this is asserted at every change of the head.

**6.3 The parameter rule.** A site is a case of a decision list or an entry of the hidden
prior. No change of this phase raises the number of sites that name a declared parameter, and
a parameter that a change declares is named at exactly one site. The rule is checked on the
complete document a change produces, not operation by operation: a union in which one
operation declares a parameter and two others use it is refused. A split or a
`set_distribution` whose Bernoulli names a declared parameter is therefore inadmissible for
the sweep, for stage F and for an LLM alternative alike. A narrowing writes no parameter and
is admissible.

Pool on the true documents (verified enumeration): Wedge 3,007 = 1,243 one-label splits
+ 1,463 fresh-parameter splits + 301 narrowings, of 18,182 candidates (14,449 splits with a
declared parameter are excluded). By skill, splits and narrowings: Goto 639 and 109; Enter 165
and 0; CooperateOpen 819 and 78; ClearJam 546 and 83; Inspect 537 and 31. Jam 2,464 = 2,207
+ 257. These counts are regression pins of S2.

**6.4 Groups and group support.** The operations of an LLM alternative are partitioned into
the connected components of dependency (an operation names a case or a parameter another
creates, or `apply` refuses the rest without it). A group with an inadmissible operation is
dropped with its reason. Every admissible union of the remaining groups is an entry. For a
union U and a group g of it, on the entry's segment E and on Θ(U, U∖g):

    G(U, g) = Pred_U^r(E; Θ) / Pred_(U∖g)^r(E; Θ)

Both predictors start from their own usable counts at r; a parameter the alternative declares
starts from its declared prior. g is needed in U when U∖g is not a valid document, or
Pred_(U∖g) = 0 < Pred_U, or G ≥ 20. Among the unions that cross, the one adopted is the one of
largest wealth in which every group is needed; if there is none, nothing of the alternative is
adopted at that look. For a document with several entries the support is read on the segment
of its earliest entry. A group is not split. A crossing is evidence against the current head;
it does not show that each operation of the adopted union is true or identified, and the event
says so.

**6.5 Five notions kept apart.**

| Notion | Definition | Use |
|---|---|---|
| Identical | equal canonical documents (sha256) | entries of one document; their wealth adds |
| Evidence-equivalent | `pomdp.score.evidence_equivalent`: the same contradicted records and signatures | recorded as a class; not pooled |
| Equal wealth | equal Σ w·λ as exact fractions | a tie among qualifying documents, broken by canonical key |
| Semantically equivalent | family equivalence, `tests.t13_eval.compare_families` | evaluation only |
| Planning-equivalent | equal planning digest of the compiled tables | recorded for each member of a class |

A document is deployed only if it qualifies itself: its own entries cross and, for a union,
every group is needed. The canonical order chooses among qualifying documents and gives
nothing to one that does not qualify. The event keeps the evidence-equivalent class, which
members qualify and which plan differently. No member is claimed to be the identified
structure.

### Decision 7. The lineage and the look transaction (fixed decision 6 of the hand-off)

The hand-off fixes that a repair is a typed patch, provisional until held-out likelihood
improves, with rollback. In this phase the held-out evidence is prospective: the records
collected after the change was adopted (7.3).

**7.1 The event log, the active lineage and dependents.**

- *Event log.* Every structural change of a unit is an event, appended once and not rewritten.
  An event body holds: its kind and category; its operations as stated, with the head and the
  entry identifier at which they were first applied and the identifier map `pomdp.patch`
  returned (`IdMap`); for a status change or a tombstone, the event it refers to; its look and
  the evidence boundary; the rebasing information; the digest of the deployment in force
  before it and the root of the log before it. A body does not hold the digest of the
  deployment that follows it. That binding is the transaction receipt of decision 8, so
  nothing refers to itself.
- *One canonical replay projection.* The effective active lineage is a pure function of the
  log: the start document, then, in log order, every change event that is effective, that is
  neither rolled back nor under an effective tombstone, replayed through `pomdp.patch.apply`.
  The head H is its document. A withdrawal W_A (7.6) is a tombstone on A: A stays in the log
  and the projection leaves it out. No inverse operation is applied to a document that
  already excludes the original operation. When W_A is rolled back, the tombstone loses its
  effect and the projection replays A again at its original place.
- *Rebasing.* An entry identifier is the sha256 of the preceding head and the operations, a
  split names its new case `<entry id>.<i>`, and a fresh parameter is named `learned_<n>` with
  the smallest free n (`pomdp.candidates.new_parameter`). A replay on another head can
  therefore rename a case and can meet a parameter name that is already declared. The
  projection keeps a **rebase map** from each original identifier to its replayed one: for a
  case, `<old entry>.<i>` to `<new entry>.<i>`, position by position; for a parameter, an
  event that declares a name already declared in the replayed document takes the smallest
  free `learned_<n>`, a choice that depends on the document and the log order alone. The
  identifiers and names of every later operation are translated through the map before it is
  applied. The rebased lineage and the map are recorded beside the log, not in place of it.
- *Deletion document.* H∖c is the projection with c left out.
- *Genuine dependent.* An event d after c depends on c when, with its identifiers and names
  resolved through the rebase map, `apply` still refuses it, or it still names an identifier
  that only c creates. The refusal is recorded. A dependent is left out of H∖c with c. An
  event is not a dependent for a reason the map resolves.

**7.2 The segment.** r* is the published boundary, a record count at an episode boundary. E is
the trustworthy complete records after r*. During a look E is frozen as it stood when the look
began: a rollback inside the look rebuilds the deletion documents for the new head and still
reads the same E. A new boundary is published only by a successful deployment (7.5, step 9).

**7.3 Records and statistics of a provisional change c.** For the pair (H, H∖c) a record of E
is plain (possible under both), for c (possible under H only), against c (possible under H∖c
only) or joint (impossible under both). The statistics are evaluated only when the head
contradicts no record of E; then every record is plain or for c, and on Θ = Θ(H, H∖c):

    F_c = Pred_H^(r*)(E; Θ) / Lmax_(H∖c)(E; Θ)        forward; +∞ when a record is for c
    R_c = Pred_(H∖c)^(r*)(E; Θ) / Lmax_H(E; Θ)        reverse

**7.4 The six cases.**

| # | Case | Rule |
|---|---|---|
| 1 | Only the predecessor H∖c contradicts a new record | c is confirmed at the look, if the segment is not closed and nothing was rolled back in it |
| 2 | Only the candidate H contradicts a new record | R1: c is rolled back. This has priority over every other step |
| 3 | Both contradict a new record | the segment is closed with no statistical verdict, for every provisional change: no confirmation and no reverse test at this look. The record stays in the complete history and in the head's list of contradictions. Stage F is invoked. The boundary restarts at the end of this look |
| 4 | A second repair before the first is confirmed | it is a new provisional event. The head changes and the boundary moves with the look's deployment. Every provisional change is from then on compared on the new segment; evidence gathered on the old one is not carried over |
| 5 | An earlier provisional change is rolled back | its genuine dependents are withdrawn with it; a withdrawn change is not closed and may be proposed again. Later changes that still apply are kept, rebased. The rolled-back change is closed for the unit |
| 6 | A contradiction is unresolved at the horizon | the unit ends refuted-unresolved. Reported: the unresolved records by kind and site, the look at which it became unresolved, the episodes halted, its events with their status |

A change becomes permanent only when every change it depends on is permanent, so a permanent
change is not withdrawn as a dependent.

**7.5 The order of a look.** One transaction on the evidence D_n, with E frozen:

1. **R1.** Provisional changes, the most recent first: if E has a record against c, roll c
   back and withdraw its dependents. Repeat with the rebuilt documents until none qualifies.
2. **Segment check.** If the head now contradicts a record of E (after step 1 such a record is
   joint for every provisional change), the segment is closed: steps 3 and 4 are skipped.
3. **R2.** If nothing was rolled back in step 1 and the unit is open: provisional tested
   changes, the most recent first: the first c with R_c ≥ 20 is rolled back, and the reverse
   test stops there. R2 rolls back at most one change in a look. Reverse testing and
   confirmation resume at the next look, on evidence collected after this one.
4. **Confirmation.** If nothing was rolled back in steps 1 and 3 and the unit is open:
   provisional changes in the order of adoption: a record for c, or F_c ≥ 20, makes c
   permanent; a withdrawal W by the criterion of 7.6.
5. **Stage F**, if the head contradicts a trustworthy complete record of D_n.
6. **Stage T**, if the head contradicts no record and the unit is open: the qualifying
   document of largest wealth in the ledger of the current head becomes a provisional change;
   repeated from the new head. An LLM round, when its trigger holds, is asked here and its
   registrations are durable. Steps 5 and 6 together make at most 12 changes in a look.
7. **Replacement** (7.6): at most one.
8. **Refit** of every parameter of the resulting document on all retained evidence.
9. **One deployment.** The document is fitted, compiled, solved, checked and put in force by
   one atomic replacement. On success the look's statuses, the active lineage and the ledger
   closures are published, and the boundary becomes r* = n if the head document changed or the
   segment was closed in step 2. On failure, 7.7.

All the changes of a look are deployed together: one document, one solve, one replacement.
Each change is its own event with its own status.

**7.6 Replacement of a forced relaxation.** An F1 relaxation is adopted without a test because
the head contradicts a record. When later, supported changes explain that record, the
relaxation can be withdrawn, as a structural transition of its own and not by silent
deletion. W is the one authorised exception to the no-restriction rule of this phase (project
owner, 2026-12-24): it removes a label that a forced repair of the same unit added, under the
conditions below. General label removal stays prohibited (6.2).

*Opening* (step 7). A withdrawal W_A of an F1 repair A is opened only when all of these hold:
the unit is open; the head contradicts no record of D_n; every active change other than A is
permanent; A has no genuine dependent among the active changes; the document R = H∖A is valid
and contradicts no record of D_n; W_A is not closed for the unit. A itself may be provisional
or permanent. Protection has precedence: a relaxation with a dependent is not withdrawn,
whatever that costs in structural recovery. F2 repairs and tested changes are not withdrawn
this way.

*Effect.* W_A is a provisional event of category W: a tombstone on A (7.1). No inverse
operation is applied. A's status becomes superseded-provisional. The event records the
deployment before it, the document R, and the records that warranted A with the fact that R
explains them. R is deployed at once, like any provisional change.

*Trials.* For each parameter of A there is a retained label, the one the case had before A,
and an excluded label, the one A added. The records of W_A's segment are classified under the
current rebased counterfactual, that is the effective lineage with A restored, because only
that document has the relaxed case. A trustworthy complete record that selects the relaxed
case is:

- *identified retained* when the retained label gives it and the excluded label does not;
- *excluded-label* when the excluded label gives it and the retained label does not;
- *ambiguous* when both labels give it: its probability factor is 1 and it advances no count.

Four counts are kept per parameter and look: identified, ambiguous, excluded-label and missing.
A missing trial is a record that selects the relaxed case and is not trustworthy and complete,
so that its outcome cannot be read; it advances no count. The shortfall, 59 less the identified
count and not below 0, is recorded beside the four. The owner's decision names the fourth count
and does not define it: this definition is the reading of this text, and it is listed for the
owner in the running record.

*Restoration.* W_A is rolled back by R1 when a record of the segment is impossible under the
head and possible with A; an excluded-label record is such a record. A then has the status it
had before, W_A is closed for the unit, and a new deployment is made whose document is the one
in force before the replacement when no other change intervened (checked by sha256), with the
earlier deployment named as its source. A change adopted after W_A opened is kept when A is
restored, its identifiers and names translated by the rebase map; one that `apply` still
refuses once A is back is withdrawn like a dependent and may be proposed again. A failed
deployment of the look that opened W_A leaves A in force (7.7). A failed deployment of the
restoring look leaves the previous deployment in force with the head contradicted, and the
next look decides the restoration again from its own frozen segment.

*Restart.* The counts belong to W_A's segment. When the boundary moves, by another change of
the head or by a closed segment, they start again from zero on the new segment (case 4 of
7.4).

*Permanence.* The usual forward statistic cannot support a withdrawal: the relaxed document
contains the other, so its maximised likelihood is not smaller on any evidence. The registered
criterion is therefore a count: W_A becomes permanent when, on its segment, every parameter of
A has at least 59 identified retained-label trials and no excluded-label occurrence. Ambiguous
records do not count. What the count shows, for one parameter at a fixed exposure of 59
informative trials: the one-sided 95 percent upper bound on the excluded-label rate is
1 − 0.05^(1/59), about 4.95 percent. It is a registered rule. It is not a simultaneous or
anytime-valid statement across parameters, across the windows at which a withdrawal happens to
open, or across repeated withdrawals, and it is not reported as one. After permanence a
contradicting record still brings a forced relaxation back, as a new event.

*Reporting.* Every withdrawal, restoration and permanence is in the event log and in the
result tables. A model with a provisional withdrawal deployed is measured as it is deployed.

**7.7 A failed deployment.** The transaction is aborted. Two kinds of state are kept apart.

| Restored to what it was before the look | Kept |
|---|---|
| the active deployment | the collected evidence |
| the status of every change | raw LLM requests and responses |
| pending withdrawals and the active lineage | registration times |
| the confirmation segment boundary | consumed hypothesis slots and their weights |
| ledger entry closures made only by the aborted transaction | request spending and attempt counts |
| | the failure and audit records |

A failed solve does not make an LLM allocation available again. The next look decides again
from its own evidence; a document whose wealth crossed may cross again, inside the event the
theorem already bounds.

A transaction is staged and then published by one pointer (decision 8). After an interruption,
recovery ignores a staged transaction that the pointer does not name and keeps the durable
state: evidence, LLM registrations and consumed budgets. The round counter of a unit and arm
is durable state. The unit goes on from that state and is not begun again (A.13, 1 and 2).

**7.8 Status of the head and of the unit.**

| Status | Meaning | What continues |
|---|---|---|
| consistent | the head contradicts no trustworthy complete record | everything |
| repair pending | the cap of 12 changes was reached and an admissible repair remains | stage F at the next look; stage T suspended |
| refuted-unresolved | no admissible repair lowers the contradictions | episodes, stage F at every look, R1; stage T suspended |
| fault-closed (unit) | decision 4 | R1, stage F, refits, deployments |

While the head is contradicted, stage T is suspended (owner decision, 2026-12-24). Consequences
stated with the results: a unit whose start has a defect with no admissible repair does not get
a tested change after that defect shows; and while an unresolved contradiction recurs in every
segment, provisional changes of that unit stay provisional.

Limit of confirmation: an expansion that contains its predecessor (every F1 relaxation, and a
split whose cases can take equal values) is not rolled back by R2 and is not contradicted
where the predecessor is not. A false one can stay deployed and provisional to the horizon.

### Decision 8. A deployment is one checked record, bound by an acyclic transaction receipt

- **The record:** the document; the event-prefix root of the unit's log and the rebased active
  lineage with its digest; the digest of the problem block; the value mode, the values as
  fractions with their counts, and the evidence digest; the planning digest of the compiled
  tables; the sha256 of the exact tables file; the solver configuration digest; the sha256 of
  the policy file and the policy kind; the version label; the parent deployment's digest; for
  a restoration the deployment it restores; the status.
- **Value modes.** Every deployment names one, and `check_deployment` checks it.

| Mode | Used by | Check |
|---|---|---|
| prior means | START; the first deployment of every learner arm | every value equals its declared prior mean; there is no evidence digest |
| true values | T | the values equal those of the committed true document, verified against that file's sha256 |
| fitted | every later deployment of P and of the adaptive arms | `pomdp.fit.fit_parameters` on all retained evidence under the committed structure is recomputed from the evidence the record names and equals the stored fractions and counts; the evidence digest matches; a parameter with no trial is at its prior mean; no value is carried from the old model |

- **The transaction, in six steps, with no circular reference.** The event log does not hold
  the digest of the deployment it leads to, and the deployment holds the root of the log.
  1. Stage the canonical bodies of the look's events (7.1): the previous deployment digest,
     the previous log root, the operations, the statuses, the evidence boundary and the
     rebasing information.
  2. Compute the new event-prefix root: root_k = sha256(root_(k−1) ‖ sha256(body_k)) over the
     log up to and including the staged bodies.
  3. Bind the deployment record to that root, the lineage, the evidence, the values, the
     problem, the exact bytes of the tables file, the solver configuration and the policy.
  4. Compute the deployment digest.
  5. Write a transaction receipt that binds the new root to the deployment digest.
  6. Publish one pointer to the complete durable transaction, atomically (`os.replace`).

  A transaction is committed when the pointer names it, and not before. Recovery reads the
  pointer, ignores every staged transaction it does not name, and keeps the durable state
  (7.7). `check_deployment` verifies the chain, the receipt, the record and the policy: a
  changed event body, receipt, policy or status is refused.
- **Solver-side provenance, mandatory.** `julia/solve_bound.jl` writes into the policy file
  the sha256 of the exact tables file it read and the planning digest that file carries, using
  `SHA` from the Julia standard library. `check_deployment` recomputes both, refits the values
  from the evidence it names, and refuses a mismatch. There is no Python-only fallback: if
  `using SHA` fails at environment acceptance the phase stops for an owner decision.
  `solve_many.jl` is untouched. One solve per model; determinism is checked by the two
  regenerations. `AlphaVectorPolicy.check` (`pomdp/policy.py`) stays in force beside these
  checks.
- **Solver input and cache namespace.** The solver reads one tables file, whose bytes are the
  canonical planning content and nothing else, and one settings block: the solver's name and
  version, `max_steps`, the precision, the prune threshold, the stopping rule with its limit,
  the Julia version and the sha256 of `julia/Manifest.toml`. The solver configuration digest
  is the sha256 of the canonical settings block. A cached policy is addressed by
  (configuration digest, sha256 of the tables file). The schema of both files is written in S4
  and pinned by a test.
- **Policy kinds.** `julia-bound`: solved by `solve_bound.jl`, with the solver-written
  digests. `test-qmdp`: `pomdp.qmdp.QmdpPolicy`, for default tests. A run on validation or
  final data, and `tests/t15_integrity.py`, refuse a deployment whose policy kind is not
  `julia-bound`: a QMDP fixture does not satisfy the provenance requirement. *Amended (A.7,
  4):* the verifier admits `test-qmdp` in fixture mode, which the caller names, on development
  and synthetic data alone and without a verdict of the gate. An explorer episode outside a unit
  has no deployment and no policy (A.8, 11).
- **The reference policy of arm T.** The frozen Wedge policy
  (`domains/cooperative_grid_wedge_po/artifacts/pomdp_policy.json`) has no solver-written
  binding and stays unchanged. A bound reference policy is solved from the true document by
  `solve_bound.jl` under the pinned settings (opt-in, stage 9a), stored under
  `docs/thesis/results/t15/protocol/`, and compared with the frozen one: the solver block, the
  number of alpha vectors, the value at the initial belief and the greedy action on a
  registered set of beliefs. The differences are recorded. Arm T deploys the bound policy.
  *Amended (A.8, 10):* the manifest names the policy and the comparison by their sha256, and
  every deployment of T is compared with that name.
- **Atomic replacement.** A candidate deployment is built in full in a staging area. The
  pointer moves only when `check_deployment` passes. A failure at any stage is a typed record
  and aborts the look's transaction (7.7).
- **Caching.** Only pure functions are cached; a decision is not.

| Cached | Key | Rule |
|---|---|---|
| A score | (document sha256, evidence digest) | a pure function of both |
| A sweep's scores | (head sha256, evidence digest) | scores only; the decision is taken again from the unit's own ledger, weights, evidence starts, closed entries, confirmation state and lineage |
| A policy | (solver configuration digest, sha256 of the exact tables file the solver read) | the planning digest is not the key. A reused policy keeps the provenance of its original solve and records the reuse |
| An evaluation | (deployment digest with the policy file's sha256, evaluation seeds) | deterministic |

  Each regeneration starts with empty caches and solves again; its policy digests and
  provenance are compared with those of the run.

### Decision 9. The session, the stores, the looks, exploration

**9.1 The session** (`pomdp/session.py`, pure) sits above the executive. It asks the harness
for the next episode of a kind, receives an episode record or a fault, appends to the stores,
and at a look runs the transaction of 7.5. One fresh environment and one fresh loop per
episode; the head changes between episodes only. No runtime seam is added: the episode-end
hook of sec. 9 of the v5 document is the session's step after `run()` returns. After each
episode the session checks that every trace entry carries the deployment's version label and
that the policy's digests match the deployed tables.

**9.2 Three stores**, append-only per unit, with a sha256 over the canonical content at each
look. What the harness counts at the boundary of an episode, and what is compared with it, is in
A.11, 1 to 4, and A.12, 1 to 3. The harness keeps every episode whole beside these stores until the
unit is over, and a unit that was cut goes on from there (A.13, 1).

| Store | Holds | Read by |
|---|---|---|
| **Observation view** | the position of the episode in the unit and its kind; per step the call executed, the calls offered, and the canonical public observation: its name as `pomdp.binding` builds it, with the visible ground literals and the ordered channel symbols it is made of; the execution status, discrepancies and the end of the episode as enumerated codes; the ordinal of the model version in force | every learner; the only input of an observation-only learner (T17) |
| **Privileged learning records** | the initial hidden state; the full state before and after each step; the trustworthy-complete flag | the learner of T15, which names them as its privileged input |
| **Replay and evaluation metadata** | backend and exploration seeds; unit, stream and start identifiers; deployment digests and paths; free-text reasons and messages; returns; times; censored records | the harness, the independent verifier and the evaluator. No learner, and not the session |

The observation view keeps everything that is legitimately public, including visible positions
and the door state. It carries no seed, no hidden state, no return, no free text and no
identifier from which a seed follows. The session never holds a seed: the harness owns the
seed formula. Learners live in `pomdp/`, which imports no domain package and no backend.

The boundary is tested in two ways (S5 and S6). On the serialised view: the four tests of S5.
And upstream of the store, by paired executions through the real harness in which the public
history is the same and the hidden completion differs: the calls offered, the discrepancy
codes and the termination codes must then be equal step by step. The derived gate reads the
observable part of the state (`pomdp.bundle.derived_applicable`); the paired test establishes
the same for the codes. A field that differs within a pair is not public: it leaves the
observation view and the finding is recorded. The visible literals and the observation
symbols stay available to the learner of T17.

T17 itself is not built here.

**9.3 Looks and exploration.** Scheduled looks after 10, 20, 40, 80, 160, 320 and 640
episodes; a contradicted head, a rollback or a restoration gets a look at the next point of
{10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640}. At most 12 looks, each with at most
one deployment. Exploration: episode e, counted from 0, is an exploration episode when e is
odd below 80 and when e mod 4 = 1 from 80 on (180 of 640), uniform over what the derived gate
offers, through `tests.t8_data.RandomPlanner` behind `PomdpServices.plan`; the same in every
arm. Horizon 640 episodes, fixed here and not tuned on validation.

### Decision 10. The derived twin gates the loop

`pomdp/twin.py` (`shared.contracts` only): `evaluate` is `pomdp.bundle.derived_applicable` on
the deployed document, derived again with every deployment; `predict` returns no nominal
prediction; the recovery provider raises if consulted. A backend refusal is then typed
evidence, as the V1 invariant asks.

### Decision 11. The evaluator

The return of an evaluation episode is computed from its trace by the problem's reward rule,
not from a table.

- Every attempted call costs the step reward. An attempt the backend did not refuse also takes
  the skill's reward, and the goal reward if its post-state is a goal state and its pre-state
  is not (the realised form of `pomdp/compile.py`, lines 317 to 326). A call that is absent
  from the true model's action table is scored by the same rule.
- **Completion charge:** an episode that ends without the goal is charged the step reward for
  each remaining step of the executive budget, discounted. With Wedge's rewards (step −1/50,
  goal 2, `ClearJam` −3/20, discount 49/50, budget 50) a no-goal episode of step costs alone
  returns −(1 − 0.98^50) = −0.6358303, and skill costs lower it. Stopping earlier does not
  raise the return above what the same prefix followed by idle steps gives.
- A faulted evaluation episode is scored the same way and counted.
- The evaluator reads the trace, the typed execution result and the goal test on the
  privileged post-state; these are named evaluation inputs. Evaluation seeds are specific to
  the unit and common to its arms. Returns of earlier phases came from another evaluator and
  are not set beside these.

### Decision 12. Privileged inputs

The learner reads true hidden states (ADR T8, decision 1). The loop reads `MODEL.project`, the
encoder, identity grounding, the interface and the problem block. The evaluator reads the
trace, the execution result and the goal test. Hand-written applicability, prediction and
recovery are not used. No result of this phase is presented as learning from observations.

### Decision 13. The primary statistical procedure (leading; the confirmatory gate is not frozen)

Held (project owner, 2026-12-24): the confirmatory planning protocol of this decision is not
approved for use until calibration and validation establish its suitability. The empirical
null-control gates (items 1 to 3) are approved and do not depend on it.

**13.1 Estimand.** Δ = (1/S) Σ_s E[d_s]: the equal-weight average, over the S planning-relevant
starts of stratum E, of the expected paired difference of horizon return, S1 minus P. A unit's
difference is the mean over its 500 horizon evaluation episodes. Inference is about these
registered starts.

**13.2 Procedure: a stratified studentized mean with a bootstrap-t reference.**

- *Arithmetic.* Each unit difference is rounded to 10^-9 and held as an integer. Exactness
  does not rest on integer squares, which overflow 64 bits: ten values of magnitude 1 give a
  scaled sum of squares of 10^19. A start's variance is zero exactly when its largest and its
  smallest value are equal, an integer comparison, so a constant vector cannot become
  evaluable through a rounding residue. The sign of D* − D is taken from integer sums, in
  arbitrary-precision integers wherever V* = 0 makes it decide. Variances are computed in
  floating point from integers centred on the start's first value. No square is accumulated
  in a fixed-width integer, and a bound on every fixed-width intermediate is asserted before
  it is formed.
- *Statistic.* D = (1/S) Σ_s mean_s(d); V = (1/S²) Σ_s var_s(d)/n_s; t = D/√V.
- *Reference.* B = 9,999 resamples of the units within each start, from a registered seed.
  t* = (D* − D)/√V*; when V* = 0, t* is +∞, 0 or −∞ by the exact sign of D* − D.
- *Quantiles.* The B values are ordered in the extended reals, infinite values keeping their
  place. q_hi is the value of rank 0.975·(B + 1) from the smallest and q_lo the value of rank
  0.025·(B + 1): the 9,750th and the 250th at B = 9,999, the 975th and the 25th at B = 999.
  Both pairs of ranks are pinned by tests, with tied values at the rank and with infinite
  values.
- *p-values.* One-sided p = (1 + #{t* ≥ t})/(B + 1); two-sided p = min(1, 2·min(p, p_low)),
  p_low = (1 + #{t* ≤ t})/(B + 1). A test of H0: Δ ≤ δ0 uses t = (D − δ0)/√V with the same t*.
- *Decision.* H0: Δ ≤ 0 is rejected at one-sided 0.025 when p ≤ 0.025, which is the same event
  as t > q_hi. A tie t = q_hi is not a rejection. A hypothesis in the other direction
  (H0: Δ ≥ δ0, as in item 8) is rejected when p_low ≤ 0.025, the same event as t < q_lo, and a
  tie is not a rejection there either.
- *Interval.* [D − √V·q_hi, D − √V·q_lo]; an infinite quantile gives an unbounded end. The
  test rejects exactly when the lower end is above 0.
- *Assumptions.* Units are independent; units of one start have one distribution; returns are
  bounded. Symmetry is not assumed. Validity is approximate.

**13.3 Evaluability.** An endpoint is not evaluable, and does not pass, when V = 0; when the
quantile its decision uses is infinite in the direction of its test (q_hi = +∞ for an
upper-tail test, q_lo = −∞ for a lower-tail test, either one for a two-sided test at a fixed
level); when a start has fewer than two complete pairs (its variance is undefined: the start
is neither dropped nor reweighted); or when its registered minimum is not met (for item 4, a
design selected under 13.6). An endpoint that enters the Holm family through its p-value needs
V > 0 and its minimum; infinite values of t* are counted in the p-value by their place in the
order. In calibration and power a non-evaluable sample counts as a failure to reject, and its
share is reported.

**13.4 Sensitivity analyses** (reported, no gate): the sign-flip test under its symmetry
assumption (with m nonzero differences its smallest p-value is 2^−m, so six are necessary at
0.025 and not sufficient); the start as the unit, where the S start means are one sample
(D their mean, V their variance over S, a one-sample bootstrap-t over starts, no
within-stratum variance); the allowance statement of 13.6.

**13.5 Deterministic verification and calibration** (S7).

Fixtures, 30 starts of 10 units, gains 0.01 and losses −0.99:

| Fixture | Expected |
|---|---|
| no loss | V = 0: not evaluable, does not pass |
| one loss | D = 0.01 − 1/300; +∞ mass of t* = 0.9^10 = 0.34868; q_hi = +∞: not evaluable |
| two losses in one start | +∞ mass 0.8^10 = 0.10737; q_hi = +∞ |
| two losses in two starts | +∞ mass 0.9^20 = 0.12158; q_hi = +∞ |
| three losses | D = 0: no rejection |
| the same constant vector given as floats | zero variance detected exactly (the regression case of A.3) |
| a sample whose t* has mass at −∞ | q_lo = −∞, an unbounded upper end, the upper-tail decision unchanged; a lower-tail endpoint on the same sample is not evaluable |
| a constant sample of magnitude 1 (scaled values of 10^9, whose squares would overflow 64 bits) | not evaluable; no overflow, asserted |
| +1 and −1 in equal numbers in every start | D = 0 and V as computed by hand; no rejection in either direction |
| the ranks at B = 999 and at B = 9,999, with tied values at the rank and with infinite values | the pinned ranks of 13.2 |

An exact mode enumerates every resample of a small design (2 starts of 4 units) with its
probability; the Monte Carlo procedure must give the same decision there, and its share of
infinite values must agree with the closed forms above within Monte Carlo error.

Calibration nulls. Units are independent, and every start has the distribution given unless
the row says otherwise. Each has mean zero by construction; values are rounded to 10^-9 like
data, which moves a mean by less than 10^-10.

| | Null: the distribution of a unit |
|---|---|
| C1 | 0 with probability 0.70; otherwise normal with mean 0 and standard deviation 0.25 |
| C2 | +0.01 with probability 0.99; −0.99 with 0.01 |
| C3 | +0.009 with probability 0.495; +0.011 with 0.495; −0.99 with 0.01 |
| C4 | 0 with probability 0.90; +0.10 with 0.09; −0.90 with 0.01 |
| C5 | 0 with probability 0.900; +9/190 with 0.095; −0.90 with 0.005 |
| C6 | 0 with probability 0.90; +9/40 with 0.08; −0.90 with 0.02 |
| C7 | in the first ⌈S/4⌉ starts of the design: +0.05 with probability 0.90, −0.45 with 0.10; in every other start: 0 |
| C8 | normal with standard deviation 0.25 and a start mean of +0.05 in the first ⌊S/2⌋ starts, −0.05 in the next ⌊S/2⌋, and 0 in the last start when S is odd |
| C9 | 0 with probability 0.95; +0.20 with 0.025; −0.20 with 0.025 |

Designs: starts S in {5, 7, 10, 15, 20, 30} and units per start n in {10, 15, 20, 30, 40} with
S·n ≥ 100 (27 designs). The map is a diagnostic: it covers the candidates of 13.6 and the
designs 13.6 excludes.

*Standard.* A null passes at a design when the exact one-sided 95 percent upper confidence
bound of its rejection probability is at most 0.0375, one and a half times the nominal 0.025.
Every null is judged; the rare-loss nulls are not exempt. A null whose bound is below 0.0125
is flagged as very conservative, for power. A design that the analysis of 13.6 excludes is not
selected, whatever a Monte Carlo run gives. The final calibration is run at the number of
starts the screen actually gives.

*Stages.*

| Stage | When | What | Resampled data sets |
|---|---|---|---|
| 0 benchmark | S7 | resamples per second of the integer implementation itself, at each design size and at the largest feasible design (30 starts of 40 units), on this machine | — |
| 1 map | S7, before the checkpoint | all 27 designs × 9 nulls, 2,000 replications, B = 999; for 50 replications of each cell the decision is also taken at B = 9,999 and the share that differs is reported | 6.1 × 10^8 |
| 2 standard | when S_rel is known, on the committed input and before the protocol freeze (A.10, 8) | each candidate design of 13.6 at S_rel, in the order of 13.6: 9 nulls, 10,000 replications, with the registered B = 9,999, the registered rule itself; then the secondary endpoints (14.3) | 9.0 × 10^8 for a candidate, at most two |

The standard is judged on stage 2. Stage 1 is a diagnostic map and selects nothing. A single
in-memory timing during the design gave about 390,000 resampled data sets a second for 30 × 10 at B
= 999 on one core; it is not a registered figure. The whole statistical study (stages 1 and 2 and
the power procedure: about 2.7 × 10^9 resampled data sets with one candidate and 3.6 × 10^9 with
two, before the secondary endpoints, against 1.08 × 10^10 for the literal proposal) has a ceiling of
20 processor-hours in total (A.16, 1; first 8, then 10), enforced while the work runs (A.10, 10). The processor
time of every worker and every run
counts, that of the three passes of the study as well (A.11, 10), and work that does not fit in what is left is not begun. If the benchmark predicts more, or
the ceiling cannot be met, the phase stops for the owner. Larger designs resample more slowly than
the one timed, which is why the benchmark comes first.

**13.6 Rare losses, eligible designs and the registered response.** A sample with no loss unit
looks like a clear gain to a procedure that reads the sample alone (A.4), so under a null with
rare large losses the rejection probability is at least P(no loss unit) × P(rejection given
such a sample). Three things follow and are fixed before validation.

*The exposure floor.* N_min(q) = ⌈ln 0.025 / ln(1 − q)⌉ units: 368 at q = 0.01 and 736 at
q = 0.005. The reference rate is q_ref = 0.01. It is a scenario and not an estimate. The bound
of 0.01 on leaving a correct structure (decision 3) does not imply a rate of 0.01 for negative
planning differences. The floor is a necessary condition; it does not establish calibration.

*Designs excluded by analysis.* Under null C5 the independent review gave conservative
analytical lower bounds on the false-rejection probability of the procedure of 13.2:

| Units per start | Starts | Lower bound |
|---|---|---|
| 15 | 25 to 30 | 9.80 percent |
| 20 | 19 to 30 | 4.36 percent |
| 30 | 13 to 21 | 4.22 percent |
| 40 | 10 to 16 | 4.03 percent |

Each is above the tolerance of 3.75 percent. S7a reproduces the bounds independently. These
designs are excluded from confirmatory selection before validation, whatever an isolated Monte
Carlo run gives.

*The candidates that remain at q_ref = 0.01.* They are options for further calibration and
power checks, not approved designs.

| Planning-relevant starts of stratum E | Candidates |
|---|---|
| 1 to 16 | none under the registered rule |
| 17 to 21 | 40 units per start |
| 22 to 30 | 30 or 40 units per start |

By the same reasoning the smallest candidates are close to the tolerance under C5: the
probability of a loss-free sample is 0.995^660 = 0.037 at 22 starts of 30 units and
0.995^680 = 0.033 at 17 starts of 40. This is analysis and not a run. It means the final
calibration may leave no candidate.

*Selection order and fallback*, frozen before validation:

1. S_rel is the number of planning-relevant starts of stratum E that the screen gives.
2. The candidates for S_rel are taken in ascending units per start.
3. A candidate is selected when the final calibration (13.5, stage 2), run at S_rel itself and
   at that number of units, meets the standard for every null, and the power rule of 13.7
   holds. The first candidate selected is the design. The protocol of the final run holds the
   evidence of every candidate tried, and the verifier selects again from it (A.8, 6), draw by draw
   (A.10, 7).
4. If none is selected, item 4 has no confirmatory design, and the planning-relevant starts
   keep 10 units each. The owner is then given two options: planning reported as exploratory,
   with G-CP recorded as not evaluable as a confirmatory gate; or a conservative bounded-mean
   procedure, separately justified, with its own calibration and power, for approval before
   the final run.

*Seeds.* Seeds are fixed by a label rule before any calibration run. A calibration is run once
with its registered seed and is not repeated with another. No seed is searched, and no seed
of the final analysis is examined or chosen before the calibration has passed.

With the result in every case: the exact 95 percent upper bound on the share of units whose
difference is below −0.05, and the allowance statement: the loss size at which an unseen loss
rate equal to that bound would bring the lower end of the interval to zero. The allowance is a
sensitivity analysis: it joins one bound with one assumed loss size and is not a joint
confidence statement.

**13.7 Power, at the target effect and with its uncertainty** (after validation).

Input: five validation differences for each planning-relevant start of stratum E, computed by a
command from the committed validation run (A.10, 8). A study has an original pass and two
regenerations (A.11, 10; A.12, 5). 200 outer
draws resample the five units of each start. For each outer draw a population per start is
built by a construction below, final samples of n units per start are drawn from it and tested
with the procedure of 13.2 at B = 999 (400 samples for the rule's construction, 200 for the
others). Target: an equal-weight mean of 0.05. Exact zeros stay zeros in every construction.

| | Construction | Used when |
|---|---|---|
| (a) scale | nonzero values × 0.05/m, m the draw's estimate | m ≥ 0.005 and no scaled value leaves [−L_max, L_max] |
| (b) shift | a constant added to every nonzero value | (a) is not used, the draw has a nonzero value, and no shifted value leaves the range |
| (a*) | (a) if it is used, else (b) | the rule's construction |
| (c) sparse | among the starts with a nonzero value, the quarter with the largest means (rounded up) keep their nonzero values, scaled to the target; the others are zero. Any strictly positive retained mean is scaled where the scaled values stay in the range, else the retained values are shifted; the limit of 0.005 is of (a) alone (A.11) | always reported |
| (d) rare loss | a probability mixture, and not a fraction of the observed units. A value that the shift of (a*) moved to exactly 0 belongs to the mass at zero (A.11). In a start with a nonzero value a unit is −L with probability q in {0.005, 0.01, 0.02}; it is an exact zero with the start's share of zeros; otherwise it is one of the start's nonzero (a*) values, equally likely. The mass q is taken from the nonzero values, so the mass at zero is unchanged, and all nonzero values are scaled by one factor chosen so that the equal-weight mean is the target. At L = L_floor and at L = L_max | always reported |

- *Edge rules.* A draw with only zeros: power 0 for every construction. A nonpositive mean:
  (b). An empty sparse subset: power 0. Scaling out of range: (b); if (b) is also out of range
  the draw is infeasible, counted as power 0 and reported. In the rare-loss scenario a start
  with no nonzero value stays at zero and takes no loss; a draw for which no positive factor
  gives the target is infeasible for that scenario and reported as such; it is not replaced
  by another construction.
- *Checks after each adjustment.* After every construction the equal-weight mean of the
  population is checked to equal the target as an exact fraction, and every value to lie in
  [−L_max, L_max]. A population that fails either check is not used.
- *Loss sizes.* L_floor of a start is the validation mean return of P's horizon model on it
  minus the no-goal return −0.6358303. L_max is the evaluator's range, computed from the
  reward table and the budget and written in the protocol. Neither is claimed to be the size
  of a loss of S1 against P; L_max bounds it by construction. L_floor can be zero or negative,
  when P's horizon model already returns no more than the no-goal return: that start then
  takes no loss in the L_floor scenario, and the number of such starts is reported. A loss is
  placed only with a positive size.
- *Null check.* The same machinery with the nonzero values shifted to an estimate of 0 gives
  the false-positive rate under validation-shaped nulls.
- *Rounding and ties.* The power of a draw is rejections over samples, an exact fraction. The
  median over the 200 draws is the 100th smallest; the 10th and 90th percentiles are the 20th
  and the 180th smallest. "At least 0.80" is at least 320 rejections of 400.
- *Rule.* A candidate design of 13.6 meets the power rule when the median power under (a*) is
  at least 0.80 and the 10th percentile is at least 0.50. The other constructions do not enter
  the rule; they are evaluated at the candidates and reported. If no candidate is selected,
  13.6 (4) applies and the final run waits for the owner.
- *Agreement with the registered rule.* For a candidate under (a*), 2,000 samples are decided
  at B = 999 and at B = 9,999; if more than 1 percent differ, the rule's power is recomputed
  at B = 9,999.

The procedure, its seeds and the rule are committed before validation. Nothing of the
procedure is chosen after the final results are seen.

### Decision 14. Measures and endpoints

**14.1 Measures**, computed for every unit and arm at every look by the evaluator alone:

| Measure | Definition |
|---|---|
| Incorrect structural addition (item 8; amended, A.7, 1) | the deployed model has a dependency or an effect, in the structure view of `pomdp.structure`, that neither the true document nor the start of the unit has |
| Incorrect edge, inherited or introduced (descriptive) | the deployed model has a dependency or an effect that the true document does not have. This is the first definition of item 8, kept as written; an edge of it that the start has is inherited, and the look at which none is left is reported |
| Semantic recovery | `tests.t13_eval.compare_families(true, deployed).family`: the same applicability and the same family of distributions, parameters matched one to one by their uses, over the reachable states of the true document |
| Partial structural progress | not semantically recovered, and fewer elements missing or added against the true document than the start has |
| Post-recovery relapse | the unit is semantically recovered at some look and a later look deploys a model that is not |
| Written extra parameters | parameters declared in the deployed document that the comparison does not match to one of the true document; counted, reported apart |

Scope of the criterion, stated with every use: it compares on the states the true document can
reach and reports priors apart. A superfluous parameter does not by itself prevent recovery:
the criterion ignores a parameter whose uses are unreachable or cancel. A parameter used at a
reachable site where the true document has one label does prevent it.

Reported per arm and stratum: units recovered; units at risk of relapse (recovered at a look
before the last); the episode of first recovery; the episodes of follow-up after it; the
number and looks of relapses; the share of at-risk units that relapse, with its exact 95
percent interval. A unit that did not recover gives no evidence of stability after recovery.
The recovered units of two arms are different subsets, so a comparison between them is
descriptive.

**14.2 Predictive comparison (item 9).** T13's order is not used: it carries the structural
price. For each unit a held-out set of 500 explorer episodes is generated on the backend under
the true document's gate, from the unit's own held-out seeds, and is the same for its arms.
The score of an arm is the probability its horizon document's prospective predictor gives the
held-out records, every parameter starting from its declared prior and the usable counts of
the arm's own 640 learning episodes; no price. A document that makes a held-out record
impossible scores 0. w is +1, 0 or −1 as S1's score is above, equal to or below P's, compared
as exact fractions; two zeros are a tie. Reported beside it: the held-out records each arm
makes impossible, and the mean log predictive per record over the records neither does.

**14.3 Endpoints.** The unit is (start, stream); strata are starts with equal weight; the test
is the procedure of decision 13 on paired unit differences. A binary endpoint enters as a
paired difference in {−1, 0, 1} and is evaluable only with at least 10 discordant units. A
fault-affected unit is analysed as it ran.

| Item | Estimand (start-averaged mean) | Population | Hypothesis | Decision | Incomplete units |
|---|---|---|---|---|---|
| 4 | horizon return, S1 − P | stratum E, planning-relevant | H0: ≤ 0, one-sided 0.025 | the primary (13) | none expected: offline arms |
| 5 | horizon return, S1 − S0 | strata E and B | H0: ≤ −0.05, one-sided | Holm | as 4 |
| 6 | horizon return, S1 − START | all gated injected units | H0: ≤ 0, one-sided 0.025 | own item of G-CP: the lower end of its interval above 0 | as 4 |
| 7 | semantic recovery at the horizon, S1 − S0 | stratum E | H0: ≤ −0.10, one-sided | Holm | as 4 |
| 8 | a unit ever deploys an incorrect structural addition (14.1 as amended, A.7), S1 − S0 | all gated injected units | H0: ≥ 0, one-sided | Holm | as 4 |
| 9 | w of 14.2 | all gated injected units | H0: ≤ 0, one-sided | Holm | as 4 |
| 11a | horizon return, H1 − S1h | live injected units | H0: = 0, two-sided | Holm | a unit incomplete in either arm leaves both; above 5 percent incomplete the item does not pass |
| 11b | episodes to first semantic recovery, restricted at 640, H1 − S1h | live units of stratum E | H0: = 0, two-sided | Holm | as 11a |
| 12 | horizon return, S1 − P | stratum B, planning-relevant | H0: ≤ 0, one-sided | Holm | as 4 |

- *Time to recovery.* min(first recovery, 640): a unit that has not recovered counts 640. The
  estimand is the difference of restricted mean times; unrecovered units per arm are reported.
- *Holm family.* Seven hypotheses (5, 7, 8, 9, 11a, 11b, 12) at family level 0.05. A one-sided
  item enters with min(1, 2p). The p-values are ordered; the k-th smallest is compared with
  0.05/(8 − k), stopping at the first that is larger. Equal p-values are taken in item order,
  which does not change the outcome. A member that is not evaluable, or whose calibration failed,
  stays in the family with p = 1; the family is not made smaller (A.8, 5). The nine comparisons with
  S0 at stricter factors are no members of it and have a treatment of their own (A.16, 4).
- *Intervals.* Each estimate has its unadjusted 95 percent interval and a Bonferroni interval
  at level 1 − 0.05/7. The Bonferroni intervals are simultaneous; they need not agree with the
  Holm decisions, which can reject where a Bonferroni interval still holds the null value.
- *Confirmatory and descriptive.* Confirmatory: items 4, 6 and the Holm family. Descriptive:
  partial progress, time of first recovery outside 11b, relapse, extra parameters. Claim C2 is
  reported through the relapse table and item 8.
- *Calibration and evaluability of the secondary endpoints.* The standard of 13.5 is applied
  at stage 2 to items 5 to 9, 11 and 12 as well, each at its own number of starts and units,
  in the direction of its test, on nulls at the boundary of its hypothesis and in the support
  of its endpoint. For a return difference: C1 and C4 with every unit shifted by the item's
  null value. For a difference in {−1, 0, +1}: P(+1) = P(−1) = 0.05 and P(+1) = P(−1) = 0.25
  at a null value of 0, and P(+1) = 0.05 with P(−1) = 0.15 at the margin of item 7. For the
  restricted time: 0 with probability 0.6, otherwise ten times an integer uniform on −32 to
  32. A lower-tail or two-sided endpoint follows the directional rule of 13.3. An endpoint
  whose null fails the standard is reported as not calibrated and is not counted as
  confirmatory; its estimates are given as exploratory. Evidence of a calibration that is missing,
  malformed, incomplete or inconsistent is not such a failure: the verifier refuses the run
  (A.8, 5). What the missing pairs of a live endpoint could change is reported (A.10, 11).

### Decision 15. The benchmark: populations, strata, arms, data

**15.1 Populations**, enumerated from the committed true documents by T13's rules
(`tests/t13_injections.removals`), fixed before validation:

| Wedge | R1 atom | R2 precondition | R3 effect | Total |
|---|---|---|---|---|
| Meaning-changing, not a known case | 4 | 8 | 6 | 18 |
| Meaning-changing, a known case | 7 | 2 | 2 | 11 |
| Meaning-preserving | 2 | 2 | 0 | 4 |

- Null starts (5): the true document and the 4 meaning-preserving removals.
- Singles (18): every meaning-changing removal that is not a known case.
- Regression rows (11): the known cases; in no gated number.
- Doubles: the population is the 153 pairs of the 18 singles, 45 without an R2 component and
  108 with one. The sample is 20 of the 45 and 10 of the 108, drawn without replacement from
  the sorted identifiers by `random.Random` seeded with the first 8 bytes of
  sha256("t15|doubles|<stratum>"); committed with a test that the list is the rule's output.
- Jam (28 removals) is development data.

**15.2 Strata**, by a frozen procedure that reads no learner's result. Three notions are kept
apart: *expressible* (a sequence of admissible operations gives a document equal in meaning to
the true one; static), *reachable* (the registered order arrives there on some evidence;
reported from development and validation, a criterion of no stratum) and *recovered* (a
learner arrived there in a unit; decision 14).

| Stratum | Membership | Purpose |
|---|---|---|
| **E, expressible** | the start is made of R1 and R3 removals only, and its inverse witness passes | recovery and planning; the primary |
| **B, behavioural approximation** | the start has an R2 component, and on its screening evidence either no record contradicts it or some sequence of at most two stage-F repairs leaves none | planning improvement without exact recovery |
| **O, outside the language** | the start has an R2 component and no such sequence exists | robustness and the documented limit |

*Inverse witnesses.* The witness of a removal is its direct inverse: `NarrowCase` with the
removed atom at its original position for R1, `AddEffect` with the removed effect at its
original position for R3; for a pair, the two in reverse order. A witness passes when
`pomdp.patch.apply` accepts it on the start's lineage, every operation passes the T15
admissibility table, and `compare_families(true, result)` holds. All 10 singles and all 45
pairs of stratum E are checked, not the sampled 20 alone. A static search made while the design
was drafted found a restoring admissible operation for each of the 10 singles and for the 19
pairs it reached; the reversal of the removed values at document level reported by the
independent review covers all 55. Neither is a validated witness: validation is S8's.

*A failed or unverified witness*, rule fixed before validation: a start whose direct witness
fails gets one exhaustive search of depth 2 over the admissible operations with a registered
time limit. A witness found: stratum E. The search completes without one: the start is
classed not expressible, moves to stratum O and is reported there. The search times out: the
start is unverified, leaves the primary population and is reported as its own row. A timeout
is not read as inexpressible. The population counts are updated before validation.

B and O describe the screening evidence only. A start classed B can become unresolved on
another stream; that is reported per unit and changes no stratum.

**15.3 The screen** (validation streams; no learner runs). For every final start, the pooled
evidence of its five validation streams (500 explorer episodes each under the start's own
derived gate) decides B or O by an exhaustive search over the admissible stage-F repairs: every
sequence of at most two, whatever the order in which stage F would choose them (A.7, 2).
Planning relevance, per stream: the evaluation return of the true document fitted on that
stream's explorer evidence minus that of the start's structure fitted on the same evidence. A
start is planning-relevant when the mean of the five gaps is at least 0.05; the five values
are stored. All strata and the regression rows stay in the reported results. A stored row is used
again only under the identity of the whole screen (A.8, 9), and when its contents follow from the
evidence that it keeps (A.10, 4 and 5; A.11, 1 to 4; A.12, 2 and 3). It is handed over as committed files (A.10, 6),
with the source that made it (A.11, 8).

**15.4 Arms.** All deploy through the same checked deployment; "historical" refers to the rule
that decides a structural change.

| Arm | Rule for a structural change | Kind |
|---|---|---|
| START | none; prior means | baseline |
| P | none; values refit at every look | baseline: the simplest method that could explain a gain |
| S0 | T13's order, factor 19, from the head at every look (`pomdp.learn.learn`) | historical, with its documented limits; its use at repeated looks is new |
| S1 | R-AV, γ_S = 1 | the proposed method |
| S1h | R-AV, γ_S = 1/2, the other half unused | control for the reserve |
| L | first valid LLM alternative (T14's arm L) | historical |
| H0 | T14's hybrid through `pomdp.hybrid_r1` | historical, with its documented limits |
| H1 | R-AV, γ_S = γ_L = 1/2 | the proposed method with LLM hypotheses |
| T | the true document at its true values, with the bound reference policy of decision 8 | the reference; not a method, and not a guaranteed upper bound |

| Comparison | What differs | Reading |
|---|---|---|
| S1 against P | structural change at all | the primary |
| H1 against S1h | LLM hypotheses, at equal sweep weight | the contribution of LLM proposals inside R-AV |
| S1h against S1 | the sweep's weight | the cost of the reserve |
| H1 against S1 | both | the net effect of adding the LLM |
| S1 against S0; H1 against H0 and L | whole methods | no single factor |

A contrast row without exploration is run for P and S1 on streams 0 to 3 of the starts of
stratum E (120 units at 30 starts); the exact starts and streams are in the manifest (15.6).
On validation the historical order is
also run at factors 19, 100, 10^3 and 10^4 (`pomdp/order_c.py`) for its operating
characteristics beside R-AV's, in the units and in the open loop (A.7, 5). On Final A the arms S0-100,
S0-1000 and S0-10000 run on every unit that has S0, for the secondary comparisons of A.16, 4.

**15.5 Data sets and seeds.** u is the position of a unit in the registered unit list, e the
episode, i an index. The blocks are laid out so that no two uses share a seed, with a test
(an earlier layout left 1,000 seeds for a unit's 1,100 evaluation episodes).

| Set | Content | Learning | Evaluation | Other |
|---|---|---|---|---|
| Development | Jam: its 28 removals and true document; Wedge regression cases; the inspected final sets of T13 and T14 | 20,000,000 + 10,000·u + e | 26,000,000 + 2,000·u + i | — |
| Validation | Wedge: 5 null starts, 18 singles, 30 doubles, 11 regression rows, 5 streams; arms P, S1, S1h, and S0 at the four factors of 15.4; the screen; G500 to G539 open loop, 5 sampler streams, arms S1 and S0 at the four factors (A.7, 5 and 6) | 30,000,000 + 10,000·u + e | 36,000,000 + 2,000·u + i | screen 38,000,000 + 1,000·(5·start + stream) + i |
| Final A | Wedge: null 5 starts × 40 streams; stratum E 30 starts × 10, and n for the planning-relevant ones; R2 singles 8 × 10; mixed doubles 10 × 5; regression 11 × 3 | 40,000,000 + 10,000·u + e | 60,000,000 + 2,000·u + i | held-out 70,000,000 + 1,000·u + i |
| Final B | G600 to G699, null starts, 10 sampler streams of 640 episodes, open loop (1,000 units) | sha256("t15\|final_b\|G<i>\|<k>") | — | — |

Exploration draws use the learning seed plus 100,000,000. Evaluation: 100 episodes at each
scheduled look before the horizon (i = 100k to 100k + 99 at look k) and 500 at the horizon
(i = 1,000 to 1,499). The screen keeps collection and evaluation apart inside its block:
collection i = 0 to 499, evaluation i = 500 to 999. A held-out set is 500 explorer episodes
(i = 0 to 499) under the true document's gate, with the explorer's draws at the seed plus
100,000,000.

Validation is used for five registered purposes: the screen; the stream count by the power
rule; the cost measurement; the forecast of LLM requests (trigger events counted in S1h, no
request made); the operating characteristics. No method, rule, weight, threshold, horizon or
look grid is chosen on it. A number measured on it is reported as a validation number.

Live arms on Final A: H1 on the 200 null units and on streams 0 to 3 of the 48 gated injected
starts; L and H0 on 60 null units (12 per start) and the same injected streams.

**15.6 The benchmark manifest.** Before validation one machine-readable manifest is committed
under `docs/thesis/results/t15/protocol/`, and `tests/t15_integrity.py` checks every run
against it. D7 is conditional on it. It holds:

- every candidate witness, every selected double with the draw that selected it, and the
  disposition of each witness (passed, found by search, not expressible, unverified);
- the exact starts and streams of the contrast without exploration;
- every seed range, with the screen's collection and evaluation ranges apart;
- the held-out collection procedure and its seeds;
- for Final B: the procedure that generates the models, the sampler's version (the sha256 of its
  module), how an invalid generated model is handled, and what a structural event is in an open-loop
  unit. An index whose model the generator's own validity check refuses is not replaced: it is
  reported and leaves the denominator, and the gate's count is then the largest count whose exact
  one-sided 95 percent upper bound is below 0.05 at the actual number of units, the rule that gives
  38 at 1,000. What is such a refusal, and that any other exception stops the run: A.8, 2. What a
  unit has to show of its evidence: A.8, 8. A structural event in an open-loop unit is any
  structural change the look transaction would deploy, forced or tested, provisional or rolled back
  included, with no deployment into a loop;
- the denominator of every operating characteristic;
- what a run is computed with: the step budget, the values of the true model, the solver settings
  (A.7); the reference policy of arm T and the canonical live folder (A.8, 10 and 15);
- a seed-overlap check that is independent of the code that lays the seeds out, and the list
  of intentional pairings (the arms of a unit share its learning, exploration, evaluation and
  held-out seeds);
- the equal-opportunity check of refitting: at every scheduled look each arm of a unit refits
  on the same number of its own episodes, and at the horizon on all 640. Looks triggered by an
  event give an adaptive arm deployments that P does not have; their number per arm and unit
  is reported, and an interim return they affect is labelled.

Four manifests are kept apart: protocol inputs, raw collection, deployments, and evaluated
metrics. Timing and path metadata are not deterministic; they are stored beside each manifest
with their original provenance and are outside the byte-identity comparison.

### Decision 16. The live protocol

**16.1 What the bound covers.** For each registered unit the probability of a structural
departure from a correct initial model is at most α whatever the LLM answers (P3, P4). So the
expected number of departures among 200 null units is at most 2 with no assumption of
independence, and by Markov's inequality five or more have probability at most 0.4. The bound
says nothing about operational failures.

**16.2 Item 2.** One event per registered unit: a structural departure of H1 or a unit that is
incomplete under H1 (A.7, 3). The gate is at most 4 events in 200. Reported: all 200 units; the
departures, the incomplete units and their overlap; and the range for the departures, from the
number observed to that number plus the incomplete units with none observed. No interval computed on
the complete units alone is presented as exact. Whether every unit had a successful scheduled
deployment, and whether no look failed after it had decided a structural change (A.10, 1 and 2),
is a verdict of its own beside items 1 and 2 (A.8, 7). Pass probabilities under
independent failure rates are scenarios: with a structural rate of 0.01 the gate passes with
probability 0.948, 0.893, 0.818 and 0.633 at incomplete rates of 0, 0.25, 0.5 and 1 percent.

**16.3 When an inferential interval is given.** Only when no unit is incomplete and answers
were stored per unit and not reused across units; it is then stated as resting on the
assumption that the provider's answers to different units are independent given their
requests. Conditioning on the stored answers is not offered as a proof of independence: which
prompts were asked depends on the trajectories. A stored answer is reused only inside its unit
(another arm of the same unit, or a replay). That a run completed, or that stored answers were
available, is not evidence of independence and is not presented as such.

**16.4 Retry policy** (approved by the owner on 2026-12-24; registered before any expenditure).
Dispatch is serial: at most one logical request is in flight in the whole run. A logical request
gets one cycle of three provider attempts (the binding's own, `tests/t9_live.py` unchanged). An
attempt fails by transport only: no response, a timeout, a provider error or a rate limit. An empty
or truncated completion that the provider returned is an answer: it is stored, it is not retried,
and the proposer treats it as an alternative with no valid content (A.8, 12). If a cycle fails, the
live run pauses for every live arm. After at least 30 minutes the run resumes and that request gets
one second cycle; if that fails too, its unit is incomplete under the arm that asked (A.7, 3). A run
has at most three pauses; a first cycle that fails after the third pause makes its unit incomplete
under that arm at once. A pause is a function of the past (P3). During a pause, offline collection
and infrastructure work that do not depend on live results may continue. Evaluation or inspection
that depends on live results waits until the raw answers are committed and replayed.

*Rounds and triggers.* The round counter is kept per unit and arm and is durable: it persists
across looks, heads and failed transactions, and a round that was asked is spent whatever
became of its transaction. After a cut in a round the same round is asked again of the stored answers
(A.13, 3). H1 and the historical arms L and H0 have the same trigger: a look
that follows a deviating episode or a greedy episode that ended without the goal, on the arm's
current head, while the arm has a round left. Each has three rounds in a unit; a round is one
request and at most one revision. The remaining budget of a unit and arm is three less the
rounds asked; the remaining budget of the run is the ceiling less the logical requests made.
Both are logged with every request.

| Count | Ceiling |
|---|---|
| Logical requests: 896 live unit-arms × 3 rounds × (1 request + 1 revision) | 5,376 |
| Provider attempts: three for each logical request, and three second cycles of three | 5,376 × 3 + 3 × 3 = 16,137 |
| Billed requests | what the provider charges; at most the attempts |

Every attempt is stored. Logical requests, provider attempts and billed requests are counted
apart. At T14's recorded USD 0.0022 per answered request the nominal cost is USD 11.83 for the
logical ceiling, and USD 35.50 if every attempt of the ceiling were billed. Both are
estimates. No expenditure is authorised: the final live budget is a separate owner approval
after validation.

*One authorization, one account* (A.8, 14 and 15). The approval is one, complete and costed. What
was spent under it is kept in one durable account outside the live folder, which reserves a
request, an attempt and its largest cost before it is sent. Logical requests, attempts, attempts
known to be billed, attempts whose billing an interruption left uncertain, and what is left are
counted apart. The limits hold before a request, after every cycle and at the end, and a breach is
terminal (A.10, 9).

**16.5 Order.** Raw answers are committed before any evaluation reads them; a review replays the
stored answers and does not ask again; the requests that the replay requires are compared with the
ledger, the answers and the rows (A.8, 13); the prompt with its hash, the model and the library
versions are recorded with the protocol.

**16.6 Offline null gates (items 1 and 3).** Units have their own seeds and no shared mutable
state; a test requires a unit to give the same result alone and in a batch. For independent
trials with unequal probabilities the binomial lower-tail bound holds for the average when k ≤
np̄ − 1 (Hoeffding's inequality as given in Tang and Tang, arXiv:1908.10024v1, Theorem 2.1(1),
read in that version of the article; the published version says the same, compared on
2026-12-28, A.21, 4). At the two bounds np̄ − 1 is 8.04 and 48.5.
For generated models the model is a cluster: the gate is the fixed-benchmark average over the
100 models, with an interval that resamples models beside it. Per-start counts are reported.

### Scope

| Path | New or changed | Envelope line | Why |
|---|---|---|---|
| `pomdp/anytime.py` | new | 1 | decisions 1 to 5 |
| `pomdp/admissible.py`, `pomdp/changes.py` | new | 1 | decisions 6 and 7 |
| `pomdp/order_c.py` | new | 1 | the historical order at other factors |
| `pomdp/deployment.py` | new | 1 | decision 8 |
| `pomdp/store.py`, `pomdp/session.py`, `pomdp/twin.py` | new | 1 | decisions 9 and 10 |
| `tests/t15_loop.py`, `tests/t15_eval.py`, `tests/t15_stats.py`, `tests/t15_integrity.py`, `tests/t15_data.py`, `tests/t15_runs.py`, `tests/test_t15_*.py`, `tests/t15_fixtures/` | new | 2 | harness, evaluator, statistics, verifier, sets, runs, fixtures |
| `julia/solve_bound.jl` | new | 3 | decision 8 |
| `docs/thesis/results/t15/` | new | 3 | protocol, stored answers, session logs, calibration, results |

Nothing under envelope lines 4 to 7. Not done: any change to `runtime/`, `shared/`, `app/`,
`kit/`, `maaos/`, a domain package or an earlier `pomdp/` module (`pomdp/__init__.py`
included); a new dependency (`tests/t15_stats.py` uses numpy, which `pyproject.toml` already
pins); a committed restriction other than the withdrawal W of 7.6; a new outcome or
precondition; learning without privileged states; a new prompt; a third domain; any part of T16
to T20. If a subtask shows that a shared or runtime file must change, it stops for a separate
owner decision.

The phase's own records need no line: this ADR, the running record, the roadmap, the
suite-count pin; and the standing-document amendments the owner approved on 2026-12-24
(`CLAUDE.md`, `.claude/rules/v1-scope.md`).

### Gate

G-CN, sequential null control: items 1 to 3. G-CP, planning: items 4 and 6. The other items
are judged one by one. A missed item stays missed. Items 4 to 9, 11 and 12 are specified in
14.3; the confirmatory status of item 4 is fixed at the protocol freeze (13.6).

Approved by the owner on 2026-12-24: the empirical null-control gates, items 1 to 3. Held: the
confirmatory planning protocol, that is decision 13 and the items decided by it, until
calibration and validation establish its suitability.

| # | Gate | Item | Claim | Data | Measure and threshold |
|---|---|---|---|---|---|
| 1 | G-CN | A correct initial model is not changed, S1 | false discovery | Final A, 200 null units | units with any structural deployment change, forced or tested, provisional or rolled back included: ≤ 4 |
| 2 | G-CN | The same, H1 | false discovery | the same units, live | units with a change or incomplete: ≤ 4 (16.2) |
| 3 | G-CN | The same on generated models, S1, open loop | false discovery | Final B, 1,000 units | ≤ 38 |
| 4 | G-CP | Structural change improves planning (primary) | planning performance | Final A, stratum E, planning-relevant | 14.3; a design selected under 13.6; held until calibration and validation establish its suitability |
| 5 | — | Not worse than the historical method in return | planning performance | Final A, strata E and B | 14.3 |
| 6 | G-CP | Adaptation improves on the unchanged start | planning performance | Final A, gated injected units | 14.3 |
| 7 | — | Recovery is not lost | structural recovery and semantic equivalence | Final A, stratum E | 14.3 |
| 8 | — | Fewer incorrect structural additions (A.7, 1) | false discovery | Final A, injected | 14.3 |
| 9 | — | Prediction improves | predictive fit | Final A, injected, held-out sets | 14.3 |
| 10 | — | Every episode ran under a checked deployment | provenance | every run | 0 violations |
| 11 | — | LLM hypotheses at equal weight (11a return, 11b time to recovery) | planning performance; sample efficiency | Final A, live injected units | 14.3 |
| 12 | — | Behavioural approximation helps | planning performance | Final A, stratum B, planning-relevant | 14.3 |

*Outcome (2026-12-31; the table above is as registered).* Missed: 11b. Not evaluable, as known at the freeze: 5, 6, 11a
and 12, and with item 6 the gate G-CP. Met: 1, 2 and 3, and with them the gate G-CN; 4; 7; 8; 9; 10. The numbers are in
the running record, section "T15, S9e".

Hypotheses tested on the final data: one primary; a Holm family of seven; three bound items;
items 6 and 10. Reported without a test: stratum O, S1h − S1, L, H0, the contrast without
exploration, the measures of 14.1 not in an item, replacements and restorations, permanent
against provisional changes, rollbacks, classes, refuted-unresolved and fault-affected units,
costs, and the operating characteristics on validation.

**Verdicts beside the items** (A.8, 5 and 7; A.11, 9). Implementation adequacy, with both conditions of A.10, 1, qualifies a pass of items 1
and 2. G-CP is passed when items 4 and 6 are met; item 4 needs a selected design and item 6 its
own calibration. An item that needs the owner's review is listed beside its verdict, and a gate is
called unconditional when it is met, not qualified, and no item of it is to be reviewed.

**Incomplete runs.** A failed solve or compile is an outcome. A live unit with a logical
request unanswered after the policy of 16.4 is incomplete: an event in item 2, out of both
arms of a paired comparison. Gated rows run first. A short budget stops the run and the owner
is asked.

### Workload and budgets

Unit costs recorded by earlier phases, remeasured in development and written in the protocol:
about 1 s per Wedge solve with the double solve and at most 2.3 GB; 2.2 ms per evaluation
episode; 3.5 ms per learning episode; 0.13 s per sweep at 100 episodes (a T15 sweep scores
3,007 candidates, about a sixth of that pool).

A look makes at most one deployment for a unit and arm, and a failed deployment is not retried
within its look, so the twelve-look figures are ceilings on the solves of one pass. Every
start of stratum E has 10 streams and the S_rel planning-relevant ones have n:

    units = 663 + S_rel·(n − 10)        scheduled solves = 26,581 + 28·S_rel·(n − 10)
                                        maximum solves   = 45,521 + 48·S_rel·(n − 10)

| S_rel × n | Final A units | Solves, 7 scheduled looks | Solves, ceiling of 12 looks |
|---|---|---|---|
| any × 10 (no confirmatory design) | 663 | 26,581 | 45,521 |
| 22 × 30 | 1,103 | 38,901 | 66,641 |
| 17 × 40 | 1,173 | 40,861 | 70,001 |
| 30 × 30 | 1,263 | 43,381 | 74,321 |
| 30 × 40 (the largest candidate) | 1,563 | 51,781 | 88,721 |

Three passes are made, the run and two regenerations from empty caches, each solving again:
the largest candidate permits 88,721 solve opportunities in a pass and 266,163 over the three.
Content-addressed reuse within a pass (arms that have deployed the same models share solves)
is forecast to bring 26,581 scheduled solves to about 18,700; the reuse changes no result and
a test compares a cached run with an uncached one. Solves are batched per grid point in one
Julia process.

Memory: 8 GiB resident in aggregate on the 16 GiB machine; Julia and the Python workers
alternate; Julia is stopped above 4 GiB; each Python worker runs under `ulimit -v 4000000`;
one Julia process and at most three Python workers; a watchdog stops the run above 8 GiB or
below 4 GiB available. The statistical study has its own ceiling (13.5).

Remeasured in development (stage 9a) before the workload is fixed, since the figures above
are those of earlier phases: pool enumeration; scoring, as a sweep at 10, 160 and 640
episodes; one solve; a transaction with its staging, receipt and hashing; an evaluation batch;
a look with its checks; a replay; `tests/t15_integrity.py`; the statistical analysis and the
resampling benchmark; peak memory of each.

### Limits and debt

- The bound is for a correct initial model, complete records and the declared action support.
  Incorrect changes from an incorrect head are measured, not bounded.
- The first-adoption bound covers one event only (decision 3).
- A false expansion can stay deployed and provisional. The withdrawal of a relaxation rests on
  a registered count of 59 informative trials, not on a test with a controlled error rate; its
  bound is for one parameter at a fixed exposure.
- The candidate designs of 13.6 are close to the calibration tolerance by analysis, so the
  phase may end with planning reported as exploratory.
- Which of several explanations crosses first is decided by the evidence. For an atom removal
  some routes end in a document that predicts correctly and still holds a relaxed case with a
  parameter, from which no admissible operation reaches semantic equivalence (a restriction is
  T16's). This follows from the rules as written and has not been run; recovery is therefore
  reported together with partial progress and written extra parameters.
  *Note of 2026-12-27, after the validation:* it happened, in 23 of 150 units of stratum E. In 22
  of them one admissible operation does reach semantic equivalence. The rule does not take it: as
  long as no record of the old label falls on that case, the log evidence for it cannot rise above
  zero. The sentence above is too strong in this point; the limit it names is there (running
  record, 2026-12-27).
- The primary test is valid approximately. By the argument of 13.6, which is not a proof, a
  procedure that takes its scale from the sample alone does not control losses rarer than the
  design can show.
- B and O are screening classes. The deployed member of an evidence-equivalent class is not an
  identified structure. One backend domain. Privileged states. A fixed interface. The primary
  inference is about the fixed benchmark.
- Debt: DEBT-T15-NO-RESTRICTION and DEBT-T15-OUTSIDE-LANGUAGE (cleanup T16);
  DEBT-T15-PRIVILEGED-STATES (cleanup T17); DEBT-T15-SESSION-HOOK (cleanup on request);
  DEBT-T15-ONE-DOMAIN (cleanup T20); DEBT-T15-UNIFORM-WEIGHT (cleanup with T16's expander).
  Carried: DEBT-T13-NO-NOISE-MODEL, reduced by confirmation.

### The twelve conditions of the independent audit

| # | Condition | Disposition |
|---|---|---|
| 1 | A new commit rule, name and gate | R-AV with its own likelihood; restrictions not committed, the withdrawal W of 7.6 excepted; gates G-CN and G-CP |
| 2 | A null-control gate under the look schedule on fresh seeds | items 1 to 3 |
| 3 | The wildcard price; `hybrid_r1` | R-AV has no per-element price; historical arms go through `hybrid_r1` |
| 4 | No unsupported operation; groups kept | the group rule and the admissibility table for R-AV; H0 and L keep the recorded defect as named historical baselines |
| 5 | The solve step writes the planning digest | `julia/solve_bound.jl`; mandatory, no fallback |
| 6 | Fitted values stored and checked | a values member with counts and the evidence digest; a full refit; integration test 2 |
| 7 | The patch log bound to its problem and values | one checked deployment record chains event log, lineage, problem, values, tables and policy |
| 8 | One loop per episode; replacement between episodes | asserted; integration test 3 |
| 9 | Privileged inputs named | decision 12 |
| 10 | Where evidence is kept and who reads it | three stores (9.2); conclusions per evidence set and per exploration policy |
| 11 | A planning gate with baselines | items 4 to 6 and 12; decision 13 |
| 12 | Protocol | incomplete-run rule; sha256 pins and `tests/t15_integrity.py`; versions; logical requests, provider attempts and billed requests apart; fixed workers; an aggregate memory budget |

### Alternatives to R-AV that were considered

| | Rule | Controls | Does not control |
|---|---|---|---|
| R-19 | the registered order of T13 and T14 | one candidate, on average over the prior | the pool, the looks, a simpler nested model |
| R-RIV | R-19 with a rival factor | the audit's example | the rest of that list |
| R-LBL | commit only where T13's report says "supported" | ambiguous dependencies held back | the looks; the same factor and price |
| R-POST | posterior probability at least 0.95 | nothing more unless the prior is normalised over the pool | parameter values near 0 or 1 |
| R-GS | group-sequential likelihood-ratio test | the pool and a fixed number of looks, asymptotically | small counts, boundary values, a look added by an event |
| R-HO | held-out confirmation alone | one confirmed candidate per look | repeated looks reuse the held-out half |
| **R-AV** | the weighted statistic of a document reaches 1/α | for a correct head at any parameter value: any hypothesis crossing at any look | the repair chosen for a refuted head; changes from an incorrect head; power |

R-AV is not assumed better because it is stricter: it asks about 12.6 nats against the head at
its best where R-19 asks about 6 on prior average. That price is what items 5, 7 and 8 and the
operating characteristics measure.

---

## Part C. Implementation plan, S0 to S9

Every subtask is implemented from Part B alone. All files are new unless said. The focused
gate is `bash .claude/skills/thesis-gates/gates.sh --focused <modules>` before the commit. The
reviewer questions are fixed; the reviewer reads the diff and the tests, not a summary.

Dependencies and what can run together (at most two code-running agents, one heavy process):

| Wave | Subtasks | Why they are independent |
|---|---|---|
| 0 | S0 | everything waits for the accepted ADR |
| 1 | S1 with S4 | separate files; S4 needs no statistic |
| 2 | S2 with S7a (the statistical procedure); S3 beside either | S2 needs S1; S7a and S3 need only S0 |
| 3 | S5a (the stores) with the end of S2; then S5b (session, twin) | S5a needs only S0; S5b needs S2, S4 and S5a |
| 4 | S6 with S7b (evaluator, measures, verifier) | S7b needs the record types of S5, not the loop |
| 5 | S8 | needs S2, S3, S6, S7b |
| 6 | S9a, then the checkpoint | needs all |

**Work that does not depend on the open statistical choices** and can start at once after S0:
S1, S2, S3, S4, S5, S6, S8, and the evaluator and verifier of S7. Only the confirmatory status
of item 4 and the stream count wait for the calibration and the validation run; the code of
S7a is the same whichever way those are decided.

### S0 — Consolidated ADR, standing documents, phase initialisation

- **Objective.** The accepted ADR in the repository; the standing-document amendments the
  owner approved; the phase opened in the running record.
- **Files.** `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md` (new);
  `docs/thesis/THESIS_IMPLEMENTATION.md` (the phase entry; T14's row records the merges of
  pull requests #54 and #55); `docs/thesis/DBN_LEARNING_ROADMAP.md` (the T15 row: no runtime
  seam; the schedule row: development target 2026-12-31, submission 2027-02-28); `CLAUDE.md`
  ("Project status": the development target is at least T17, no phase is a predetermined end
  point; rows "Delivered research: T0-T14" and "Active research: T15");
  `.claude/rules/v1-scope.md` ("Delivered thesis phases (T0 to T14)"; the last sentence of
  "Future work", dated 2026-12-24). Branch `thesis/t15-closed-loop` cut from `origin/main`
  after a fetch.
- **Depends on.** The owner's acceptance of 2026-12-24. It is done by the session that wrote
  the design, which stops after it. **Blocks.** Everything.
- **Acceptance.** (1) The ADR is this text with the corrections of A.6 and nothing of a
  superseded revision. (2) Every Scope path has one envelope line. (3) Owner decisions are
  stated formally with their dates; D7 is marked conditional with its conditions and D12 with
  what is approved and what is held.
  (4) The diff touches only the files above, and in the standing documents only the approved
  sentences; no result, gate, threshold or verdict of an earlier phase changes.
- **Regression tests.** The guard tests (document, count and CI pins).
- **Gate.** `gates.sh --no-suite`.
- **Reviewer questions.** (1) Is any sentence of a superseded revision left (a pool of 17,456;
  the 0.053 table as a result; deletion by consistency alone; a record "set aside"; a seed in
  a public layer; an evaluation block of 1,000 seeds; permanence at 19 records; a floor of
  369; a ceiling of 32,256 attempts; an inverse applied for a withdrawal; a deployment digest
  inside an event body)? And is every correction of A.6 present where its row says? (2) Is
  anything touched outside the Scope, or
  any Scope path without an envelope line? (3) Is each owner decision recorded with its date,
  without quoting a message? (4) Do the standing-document edits change only the approved
  sentences? (5) Is there a universal or an overstatement (never, always, proves, guarantees,
  equivalent) that the text does not back?

### S1 — Likelihood, touched-factor proof, statistic, ledger, enumeration tests

- **Objective.** Decisions 1 to 5 as code: L15, Θ, the prospective predictor, λ, the ledger,
  crossing, and the exact enumeration tests.
- **Files.** `pomdp/anytime.py`, `tests/test_t15_anytime.py`.
- **Depends on.** S0. **Blocks.** S2, S5b. **Parallel with.** S4, S3, S7a.
- **Acceptance.**
  1. The law, in the three parts of 1.2. (a) At fixed parameter values, on generated models,
     the initial and the transition kernel equal those of `pomdp.reference.ReferenceModel` at
     the same values on every non-goal state and applicable action, and sum to 1. (b) L15
     equals exact Beta integrals computed apart from the code under test, a parameter used by
     several records included; two successes of one Beta(1,1) parameter give 1/3. (c) A
     record with an unknown or inapplicable call, or with a goal pre-state, has probability 0
     under the law, where the reference model gives a no-op or an absorbing step; a refusal of
     an applicable call has the probability the model gives it.
  2. The 20-record case (10 and 10, a one-label candidate): frozen marginal 1, L15 = 0, no
     crossing, as a swept entry, an LLM entry, a union and a confirmation statistic.
  3. Lemma 1 as a property test on jointly supported histories; a second test builds a
     history with a contradicted record and shows that the statistic is fixed by the zero
     rule without reading an exponent.
  4. The predictor is defined and in [0, 1] for every document and boundary, also when the
     document contradicts the prefix; it equals L15(D_n)/L15(D_r) on the touched factors when
     it does not; a record impossible after r gives 0, and the entry's predictor is then 0 at
     every later look of that segment. A touched parameter with no trial has the maximised
     factor 1. Exact fractions throughout.
  5. Ledger: an empty pool gives zero entries and no division; weights sum to at most 1
     (property test over generated registration sequences); unused weight is not reassigned;
     a duplicate is a new entry with its provenance; a failed deployment changes no
     registration.
  6. Enumeration tests 1 to 7 of decision 5, with the state as specified, within 60 s in the
     default suite (measured and recorded); the opt-in horizons run once and are recorded.
     Tests 1, 2, 4, 5 and 7 each hold a configuration whose crossing probability is asserted
     to be positive and within its bound. Each broken variant of decision 5 is rejected by at
     least one test; a variant no test rejects is reported.
  7. The module's docstring states the proof with the untouched factors restored at their
     true values before they cancel, and the scope of the first-adoption bound. The
     first-adoption event is a record type of its own.
- **Regression tests.** `tests.test_t13_score`, `tests.test_t13_candidates` (the frozen scorer
  is read, not changed); the frozen-path check.
- **Gate.** `--focused tests.test_t15_anytime tests.test_t13_score`.
- **Reviewer questions.** (1) Is there a path on which a record impossible under X gives
  anything but 0 to a numerator: L15, the predictor, group support, confirmation? (2) Is an
  exponent of a history with a contradicted record ever compared? (3) Is the denominator the
  maximum over the head's touched parameters on the same records, and never a fitted or
  prior-averaged value? (4) Can any event (a failed deployment, a refused alternative, a
  rollback, a head reached again) raise the registered weight above 1 or spend a slot twice?
  (5) Does the state of each enumeration test hold registration times, counts at registration,
  remaining slots and ledger status, and does the adversary control actions, registration and
  stopping? (6) Is every threshold comparison exact? (7) Does the module import only the
  standard library, `shared` and `pomdp`, and leave `pomdp/score.py` byte-identical?

### S2 — Admissibility, forced repairs, groups, confirmation, rollback, replacement, rebasing

- **Objective.** Decisions 6 and 7 as pure functions: the admissibility filter and the pool;
  F1 and F2 repairs; groups and group support; the event log and rebasing; the look
  transaction as a function from (event log, ledger, evidence, boundary, unit status) to a
  proposed transaction.
- **Files.** `pomdp/admissible.py`, `pomdp/changes.py`, `tests/test_t15_admissible.py`,
  `tests/test_t15_changes.py`.
- **Depends on.** S1. **Blocks.** S5b, S8. **Parallel with.** S4, S7a, S3, S5a.
- **Acceptance** (the mandatory criteria of the owner's review are marked M).
  1. Pool pins: Wedge 3,007 (1,243 + 1,463 + 301) with the per-skill counts of 6.3; Jam 2,464.
     The filter runs before the weights; the pool is recomputed for every head.
  2. M. The parameter rule on complete documents, by property test: after any committed
     change the site count of every declared parameter is unchanged and every new parameter
     has one site; a union in which one operation declares a parameter and two others use it
     is refused; a declared-parameter split from a stub LLM is dropped with its reason.
  3. No stage and no proposer commits an operation of a restricted kind (property test);
     applicability does not shrink at any head change.
  4. M. Rebasing: A edits one skill, B splits a case of another, C narrows the case B created.
     Deleting A keeps B and C, and the document equals the one obtained by applying B and C to
     the start (canonical bytes). The contrasting test: deleting B withdraws C as a genuine
     dependent, with the refusal recorded. The event log's bytes are unchanged by any rebase;
     the rebased lineage is stored apart; the one projection gives the head's bytes wherever
     the head is computed. Parameter names are rebased as well, by the mandatory case: A
     introduces parameter p, W withdraws A, an independent change B later takes the name p;
     restoring A keeps B, with B's parameter renamed by the deterministic rule and its
     operations translated.
  5. M. Replacement: with A a forced relaxation, B a confirmed tested split that depends on A,
     and C an independent later repair, no withdrawal opens. A withdrawal opens only when
     every other active change is permanent. It is an event of its own, a tombstone on A: no
     inverse is applied, and the projection without A gives the deployed document. A
     contradicting record restores A with its earlier status and gives back the earlier
     document (sha256). Permanence needs 59 identified retained-label trials for every
     parameter of A and no excluded-label occurrence. A record that both labels give is
     counted as ambiguous and advances nothing. The identified, ambiguous, excluded-label and
     missing counts and the shortfall are recorded, and records are classified under the counterfactual with A
     restored. The counts restart when the boundary moves. A tested change and an F2 repair
     are not withdrawn this way. Nothing opens in a fault-closed unit. A failed deployment of
     the restoring look leaves the previous deployment in force, and the restoration is
     decided again at the next look. One test each for: opening, permanence, restoration,
     restart, ambiguous trials, a parameter-name collision, a failed restoring transaction.
  6. M. Transaction: after a failed deployment each of the five restored items of 7.7 equals
     its value before the look and each of the six kept items is as written, one assertion
     per item; an LLM slot consumed in the aborted look stays consumed.
  7. M. The segment is frozen during a look: after a rollback in step 1 the statistics of the
     other changes read the same records; no boundary is published before a successful
     deployment.
  8. N2: a record that both documents contradict closes the segment for every provisional
     change; nothing is confirmed or reverse-rolled at that look; the record is still in the
     evidence and in the head's contradictions; stage F is called; the boundary becomes n.
  9. M. "Repair pending" (the cap of 12 with a repair available) and "refuted-unresolved" (no
     admissible repair) are different statuses with different continuations.
  10. Hand-built cases: simultaneous defects repaired in one look with one event each; a
      partial repair with the historical likelihood of the intermediate document equal to 0
      and every statistic defined; successive repairs with the boundary moving; a record
      contradicted in two factors repaired by one F1 event; a record against a change
      arriving with a record for it (rollback); an unresolved defect at the horizon.
  11. Only a qualifying document is proposed for deployment; a tie is broken by canonical key
      among qualifying documents; the class is recorded.
  12. M. The restoring-split witness, run first in this subtask, before the replacement code
      is written. On one atom-removal start of stratum E built by hand: (a) whether the
      relaxation with a restoring split on top is family-equivalent to the true document;
      (b) whether the surviving split replays through `pomdp.patch.apply` on the document
      without the relaxation; (c) whether that document is family-equivalent to the true one.
      Decision 7.6 rests on (b) and (c) holding. Any other outcome stops the subtask for the
      owner.
  13. M. R2 rolls back at most one change in a look: with two changes over the reverse
      threshold the more recent is rolled back, the other is left, and nothing is confirmed
      at that look.
  14. W is the only path that removes a label, and only a label a forced repair of the same
      unit added: a property test finds no other.
- **Regression tests.** `tests.test_t12_patch`, `tests.test_t13_candidates`,
  `tests.test_t14_hybrid_r1` (read, unchanged).
- **Gate.** `--focused tests.test_t15_admissible tests.test_t15_changes tests.test_t12_patch`.
- **Reviewer questions.** (1) Trace the code: can a withdrawal remove a change that has a
  tested or permanent dependent, or any tested change? (2) Is a dependency declared only after
  identifiers were resolved through the rebase map, and is the event log ever rewritten?
  (3) Within a look, is any statistic computed on a segment other than the frozen one, or the
  boundary published before a successful deployment? (4) After an aborted transaction, list
  every field restored and every field kept; can an LLM allocation be used again? (5) With a
  record both documents contradict, can any change be confirmed or reverse-rolled at that
  look? (6) Are the cap and the unresolved state distinct in status and in what is tried next?
  (7) Can any stage commit an inadmissible form, a union included? (8) Would each test of the
  six cases fail if its rule were inverted? (9) Is an inverse of A applied to any document,
  or is the withdrawal a tombstone in one projection that every caller uses? (10) Can an
  ambiguous record advance the permanence count, and under which document are the records
  classified? (11) After A is restored, is an independent later change kept when it reuses
  A's parameter name? (12) Can R2 roll back two changes in one look?

### S3 — The historical order with a factor

- **Objective.** The frozen comparison rule with any positive integer factor, for arm S0 at
  repeated looks and for the operating characteristics.
- **Files.** `pomdp/order_c.py`, `tests/test_t15_order_c.py`.
- **Depends on.** S0. **Blocks.** S8. **Parallel with.** any.
- **Acceptance.** (1) On generated score pairs, ties and differing contradiction counts
  included, the rule equals `pomdp.score.better` at factors 1 and 19. (2) A learner run with
  it at 19 and at 1 gives the same patches, step by step, as `pomdp.learn.learn` on generated
  models and both door documents. (3) Factors 100, 10^3 and 10^4 are accepted, in exact
  rational arithmetic. (4) `pomdp/score.py` and `pomdp/learn.py` are byte-identical.
- **Regression tests.** `tests.test_t13_score`, `tests.test_t13_learn`.
- **Gate.** `--focused tests.test_t15_order_c tests.test_t13_learn`.
- **Reviewer questions.** (1) Does any path differ from the frozen rule at factors 1 and 19:
  the price, the order on contradictions, ties, the float shortcut? (2) Can the equivalence
  test fail, that is, does it hold pairs on which the factor decides? (3) Are the frozen
  modules untouched? (4) Is the repeated-look use of S0 built without changing `pomdp.learn`?

### S4 — Deployment record, value verification, solver-side provenance, policy cache

- **Objective.** Decision 8.
- **Files.** `pomdp/deployment.py`, `julia/solve_bound.jl`, `tests/test_t15_deployment.py`,
  `tests/t15_fixtures/` (one committed bound policy with its tables file).
- **Depends on.** S0. **Blocks.** S5b. **Parallel with.** S1, S2, S3, S7a.
- **Acceptance.**
  1. `check_deployment` recomputes every digest of the record and refits the values from the
     evidence the record names.
  2. Integration test 2: a record with a correct policy digest and other fitted values is
     refused; the audit's scenario C1-02 is refused.
  3. The policy file carries the sha256 of the exact tables file the solver read, written by
     the solver; a policy without it, or with another file's, is refused. No fallback path.
  4. Two tables files with equal planning digests and different bytes do not share a cached
     policy; a reused policy keeps the provenance of its original solve and records the reuse.
  5. Environment acceptance, opt-in (`MAAOS_JULIA=1`): one solve with `solve_bound.jl`;
     `using SHA` loads from the standard library with no change to `julia/Project.toml`. If it
     does not, the phase stops for the owner.
  6. Default tests are offline: the committed policy is replayed in Python.
  7. `solve_many.jl` and every earlier artifact are untouched.
  8. Value modes: a deployment at prior means, one at the true values verified against the
     true document's sha256, and a fitted one each pass; each is refused when its values
     belong to another mode.
  9. `AlphaVectorPolicy.check` runs beside the provenance checks, and each refuses on its own.
  10. The solver input schema and the cache namespace are written and pinned by a test: the
      tables file, the settings block, the configuration digest. Two solves with different
      settings or versions do not share a cached policy.
  11. A `test-qmdp` policy is refused by the provenance check of a validation or final run.
    12. The comparison of two policies of one model (the solver block, the number of alpha
      vectors, the value at the initial belief, the greedy action on a registered set of
      beliefs) is implemented and tested on the fixture. The fixture is a model of the
      development data other than the true Wedge document, and the model chosen is recorded.
      The frozen Wedge asset's sha256 is unchanged. The bound reference policy and its
      comparison with the frozen one are made in stage 9a.
  13. The transaction of decision 8 is in `pomdp/deployment.py`: the canonical event bodies,
      the event-prefix root, the deployment digest, the receipt and the pointer.
      `check_deployment` verifies the chain, the receipt, the record and the policy, and
      refuses a changed event body, receipt, policy or status, one test each on hand-built
      transactions. No event body holds the digest of the deployment that follows it.
      Interruption at each of the six steps, and recovery through the session, are S5's
      (item 5).
- **Regression tests.** `tests.test_t12_bundle`, `tests.test_t8_fitter`.
- **Gate.** `--focused tests.test_t15_deployment tests.test_t12_bundle`.
- **Reviewer questions.** (1) Is there a way to pass `check_deployment` with a policy solved
  from other tables: a digest written by Python, or a digest of parsed content and not of the
  file's bytes? (2) Are the fitted values recomputed from the evidence, or only compared with
  a stored copy? (3) Is there any path that accepts a policy without the solver's digest?
  (4) Is the cache key the sha256 of the bytes the solver read together with every solver
  setting and version? (5) Does any default test need Julia? (6) Is a new Julia or Python
  dependency added? (7) Can a QMDP fixture pass the provenance check of a final run? (8) Is
  each value mode checked, and can a deployment pass under the wrong one? (9) Does anything
  in the chain of event bodies, root, deployment and receipt refer to itself, and can
  `check_deployment` pass with a changed body, receipt, policy or status?

### S5 — Stores, session, derived twin, transactional deployment

- **Objective.** Decisions 9 and 10 and the execution of the transaction of 7.5 with the
  atomic replacement of decision 8. S5a is the stores; S5b the session and the twin.
- **Files.** `pomdp/store.py`, `tests/test_t15_store.py` (S5a); `pomdp/session.py`,
  `pomdp/twin.py`, `tests/test_t15_session.py` (S5b).
- **Depends on.** S5a: S0. S5b: S2, S4, S5a. **Blocks.** S6, S7b, the T17 design draft.
- **Acceptance.**
  1. Three stores with the fields of 9.2; append-only; a digest at each look; censored
     records apart; the trustworthy-complete flag.
  2. Information boundary, four tests: identical public histories with different hidden
     states, seeds and replay metadata give byte-identical observation views; different
     visible positions with identical channel symbols give different views; the canonical
     public observation name round-trips exactly through the view; a learner built on the
     observation view has no attribute or path that reaches a seed, a hidden state, a replay
     identifier, a return or a free-text diagnostic.
  3. The session never holds a seed and has no read path to an evaluation or held-out store.
  4. One loop and one environment per episode; the head changes between episodes only.
  5. Integration test 3, on the six steps of decision 8: a transaction interrupted at every
     step leaves the previous deployment readable and consistent; recovery ignores the staged
     transaction and keeps the evidence, the LLM registrations and the consumed budgets. A
     changed event body, receipt, policy or status is refused by `check_deployment`, one test
     each. No event body holds the digest of the deployment that follows it, and a test
     recomputes the chain from the bodies alone.
  6. Integration test 4: a proposal, a failed solve and a retry leave the ledger's weights and
     entries unchanged, and the LLM slot is not spent again.
  7. Durable state is written before the transactional commit; a crash between the two leaves
     a state from which the look can be decided again.
  8. The twin: `evaluate` is `derived_applicable` on the deployed document, derived again at
     every deployment; `predict` gives no nominal prediction; the recovery provider raises.
  9. Default tests solve with `pomdp.qmdp.QmdpPolicy`, marked `test-qmdp`; no Julia.
  10. The round counter of a unit and arm survives looks, changes of head and failed
      transactions.
  11. The serialised boundary of item 2 is completed in S6 by paired executions through the
      real loop.
- **Regression tests.** `tests.test_t12_bundle`; the backend-import guard.
- **Gate.** `--focused tests.test_t15_store tests.test_t15_session`.
- **Reviewer questions.** (1) Can the learner-accessible view reveal a seed, a hidden state, a
  replay identifier, a return or free text, directly or through an identifier or a formula?
  (2) Does the view keep every legitimate public item, visible positions and the door state
  included? (3) Enumerate the write steps of a replacement: is the head consistent after an
  interruption at each? (4) Does the session hold a seed or any evaluation data? (5) Is the
  order of durable and transactional writes safe against a crash? (6) Does the twin use any
  hand-written applicability, prediction or recovery? (7) Imports: `pomdp/twin.py` reaches
  `shared.contracts` only; nothing here imports `runtime`, `app`, `kit` or a domain package.
  (8) Does anything refer to itself in the chain of event bodies, root, deployment and
  receipt, and can a tampered body, receipt, policy or status pass?

### S6 — Real executive integration, faults, exploration

- **Objective.** The harness that runs one episode of the real loop for the session, with the
  fault classes and the exploration schedule.
- **Files.** `tests/t15_loop.py`, `tests/test_t15_loop.py`.
- **Depends on.** S5. **Blocks.** S8. **Parallel with.** S7b.
- **Acceptance.**
  1. Integration test 1: a start with a static precondition removed offers a call that is
     absent from the true action table; collection, the record, the deployment and the
     evaluation complete.
  2. A fresh environment and a fresh loop per episode (`assemble_loop`, `PomdpServices`,
     `BeliefTrack`), asserted.
  3. Faults injected through `loop_class`: class A leaves the records and the testing; class
     B keeps the records before the fault, lists the incomplete one apart, ends the episode,
     admits no later record of it, closes the unit's statistics, and the next episode starts
     from a clean reset.
  4. The exploration schedule is exactly the 180 registered indices of 640, through
     `PomdpServices.plan`; it is a function of the episode index alone.
  5. A backend refusal arrives as typed evidence; the three evidence channels stay separate.
  6. No file under `runtime/`, `shared/`, `app/`, `kit/`, `maaos/` or a domain package
     changes; both V1 demos are byte-identical.
  7. Paired executions. Pairs are found by a registered search over development seeds:
     episodes under one fixed call sequence are grouped by public history, and a pair is two
     episodes of one group whose hidden states differ. Over the common public history the
     calls offered, the discrepancy codes and the termination codes are equal step by step,
     and the observation views are byte-identical. A field that differs within a pair leaves
     the observation view, and the finding is recorded. The visible literals and the channel
     symbols stay in the view.
- **Regression tests.** The V1 acceptance scenario, the golden domain digest, the PDDL
  artifacts (the guard tests); `tests.test_t8_on_policy`.
- **Gate.** `--focused tests.test_t15_loop tests.test_t15_session`.
- **Reviewer questions.** (1) Is any shared, runtime or domain file changed, or any V1 path
  reachable in a new way? (2) After a class-B fault, can a later record of that episode enter
  the evidence, or a statistic be evaluated? (3) Is the backend still the sole authority for
  execution: no oracle, no rollout, no reachability in applicability? (4) Does a refusal reach
  the store as typed evidence? (5) Does the schedule depend on anything but the episode index?
  (6) Is the watchdog in place and the worker count fixed? (7) In the paired executions, does
  any offered call, discrepancy code or termination code depend on a hidden value, and are
  the pairs real, with hidden states that differ?

### S7 — Evaluation, measures, statistical procedure, calibration, power, verifier

- **Objective.** Decisions 11, 13 and 14, and the independent verifier. S7a is the statistical
  procedure with its verification; S7b the evaluator, the measures and the verifier.
- **Files.** `tests/t15_stats.py`, `tests/test_t15_stats.py`,
  `docs/thesis/results/t15/calibration/` (S7a); `tests/t15_eval.py`, `tests/t15_integrity.py`,
  `tests/test_t15_eval.py`, `tests/test_t15_integrity.py` (S7b).
- **Depends on.** S7a: S0. S7b: S5. **Blocks.** The checkpoint; the protocol freeze.
- **Acceptance, S7a** (mandatory by the owner's review).
  1. Each fixture of 13.5 gives its expected output; the constant vector given as floats is
     not evaluable.
  2. The exact mode and the Monte Carlo procedure agree in decision on the small design, and
     the Monte Carlo share of infinite values agrees with the closed forms.
  3. The decision by p-value and the decision by quantile are the same event on generated
     samples; a tie is not a rejection.
  4. Each evaluability rule of 13.3 has a test; a start with fewer than two complete pairs
     makes the endpoint not evaluable and is neither dropped nor reweighted.
  5. The start-level analysis treats the start means as one sample.
  6. Holm: seven members, a non-evaluable member at p = 1, the family size unchanged;
     Bonferroni intervals labelled as such.
  7. The benchmark is recorded; stage 1 of the calibration is run, committed and regenerated
     byte for byte twice; the share of decisions that differ between B = 999 and B = 9,999 is
     reported; the expected values of A.3 and A.4 are compared with what was measured.
  8. The power machinery runs on synthetic validation-shaped inputs, with one test for each
     edge rule of 13.7.
  9. The statistical study stays under its ceiling of 20 processor-hours (A.16, 1; first 8, then 10), or
     the phase stops for the owner. The benchmark is taken with the integer implementation itself at 30
     starts of 40 units.
  10. The analytical lower bounds of 13.6 under C5 are reproduced by a calculation of this
      subtask's own. The selection code refuses the excluded designs whatever a Monte Carlo
      result says, and for every S_rel from 1 to 30 it gives the candidates of the table.
  11. The selection order and the fallback of 13.6 are code with tests. A calibration is run
      once with its registered seed; no path reruns one with another seed.
  12. Overflow: no square is accumulated in a fixed-width integer; the fixture of ten values
      of magnitude 1 passes; an assertion bounds every fixed-width intermediate. Constant
      samples and balanced samples of +1 and −1 give their hand-computed results.
  13. The ranks are pinned at B = 999 and at B = 9,999, with ties, with infinite values and
      for the lower-tail direction.
  14. The distributions of C1 to C9 are as written: each mean is tested, and C7 and C8 at odd
      numbers of starts.
  15. Power: the rare-loss scenario is a probability mixture; a start with a nonpositive
      L_floor takes no loss; the target mean and the range are checked after every
      construction. One test each.
  16. The secondary endpoints have their calibration nulls and their directional evaluability
      tests (14.3). The allowance is labelled a sensitivity analysis wherever it is printed.
- **Acceptance, S7b.**
  1. Evaluator against traces computed by hand: a refused call; a call absent from the true
     table; an early halt, which does not beat its idle continuation; a class-A and a class-B
     fault; the goal at the first, a middle and the last step; a no-goal episode of step costs
     alone, −0.6358303.
  2. The five measures of 14.1 on hand-built sequences of deployments, relapse and follow-up
     included; a model with a parameter at an unreachable site counts as recovered and its
     extra parameter is counted.
  3. Item 9: no structural price enters; an impossible held-out record gives score 0; the
     comparison is exact.
  4. The restoring-split witness of S2 (item 12) is run again through the evaluator's own
     path, so that the measure of recovery and the rule of 7.6 agree on it.
  5. The verifier refuses a changed result file, and recomputes every gate item from raw
     files without calling a verdict of the learner.
- **Regression tests.** `tests.test_t13_eval`, `tests.test_t14_eval` (read, unchanged).
- **Gate.** `--focused tests.test_t15_stats tests.test_t15_eval tests.test_t15_integrity`.
- **Reviewer questions.** (1) For each fixture, does the code's output equal the hand
  calculation? Give the numbers. (2) Is zero variance detected exactly; can a rounding residue
  make a constant sample evaluable? (3) Are infinite statistics kept in the quantile and in
  the p-value? (4) Are non-evaluable samples counted as failures in calibration and power?
  (5) Is any cheaper setting used without the registered agreement check? (6) Does the
  evaluator read anything a learner produced beyond the deployed model and the trace; does it
  score a call absent from the true table? (7) Does item 9 carry any price? (8) Is a start
  dropped or reweighted anywhere? (9) Does the verifier share code with what it verifies?
  (10) Are the excluded designs refused in code, and is there any path that reruns a
  calibration with another seed? (11) Can any fixed-width integer intermediate overflow?
  (12) Is each secondary endpoint calibrated in its own direction?

### S8 — Benchmark construction, arms, runner, retry accounting, protocol

- **Objective.** Decisions 15 and 16 as code and static artifacts: the populations, the
  witnesses, the screen procedure, the arms, the runner with its accounting, the protocol
  files. No run on validation or final seeds.
- **Files.** `tests/t15_data.py`, `tests/t15_runs.py`, `tests/test_t15_data.py`,
  `tests/test_t15_runs.py`, `docs/thesis/results/t15/protocol/` (populations, the doubles
  draw, the witnesses, the seed layout).
- **Depends on.** S2, S3, S6, S7b. **Blocks.** S9.
- **Acceptance.**
  1. The populations equal the rule's output (33 removals, 406 pairs, 153 pairs of the 18);
     the doubles are the seeded draw.
  2. Witnesses for all 10 singles and all 45 pairs of stratum E, each replayed through
     `pomdp.patch.apply`, filtered by the T15 admissibility table and checked by
     `compare_families`; the rule for a failed or unverified witness is implemented, and a
     timeout is recorded as unverified. The population counts are committed.
  3. The seed blocks of 15.5 are pairwise disjoint (test over the registered unit list at
     every stream option).
  4. Arms differ only where 15.4 says (a table-driven test); a unit gives the same result
     alone and in a batch.
  5. Retry accounting against a failing stub provider, with serial dispatch: no two requests
     are in flight together; at most two cycles of three attempts for a logical request; at
     most three pauses in a run; the unit marked incomplete as 16.4 says. An empty or
     truncated completion is stored as an answer and is not retried; a transport failure is
     retried. Logical requests, provider attempts and billed requests are counted apart. The
     ceiling of 16,137 attempts is enforced in code, and a test shows that a provider that
     fails every attempt does not push the count past it.
  6. A stored answer does not cross units; a replay from stored answers is byte-identical and
     sends nothing.
  7. The screen and the planning-relevance procedure are implemented and tested on
     development data; they read no learner's result.
  8. No code path of a test generates validation or final-evaluation data.
  9. The benchmark manifest of 15.6 is produced by code, with a test for each of its entries;
     the four manifests are separate files; timing and path metadata are kept and are outside
     the byte comparison.
  10. The round counter is per unit and arm and survives looks, heads and failed transactions.
      L and H0 are triggered as 16.4 says and stop at three rounds. The remaining budgets are
      logged with every request.
  11. During a pause the offline arms continue and nothing that reads a live result runs, by
      a test with a stub provider.
- **Regression tests.** `tests.test_t13_injections`, `tests.test_t14_runs`,
  `tests.test_t14_hybrid_r1`.
- **Gate.** `--focused tests.test_t15_data tests.test_t15_runs tests.test_t13_injections`.
- **Reviewer questions.** (1) Does any classification of a final start read a learner's
  performance? (2) Is each witness validated by the real patch validator and the admissibility
  filter, and not by a comparison of JSON? (3) Can a stored answer cross units? (4) On the
  failing-provider test, count the attempts: does the ceiling hold? (5) Do arms share what
  they should not, or differ where they should not? (6) Is a validation or final seed used by
  any test? (7) Does a learner, a proposer or a selector read the true document, a hidden
  state beyond the named privileged input, or the identity of an injection? (8) Is anything
  read from a live answer before it is committed and replayed? (9) Is the manifest complete
  against 15.6, entry by entry? (10) Can a round be spent twice, or come back after a failed
  transaction?

### S9 — Authorised runs

Run by the main session, one stage at a time; each stage ends with a commit of its raw output
before anything reads it.

| Stage | Content | Needs |
|---|---|---|
| 9a development, offline | Jam and the Wedge regression cases on development seeds; an end-to-end pass at small scale; the bound reference policy of arm T and its comparison with the frozen one; the remeasured costs of "Workload and budgets"; opt-in Julia solves on development data; no live request | approved by the owner on 2026-12-24 (F3) |
| **Checkpoint** | the full gates on the tree; a draft pull request; a dated record of the deterministic implementation. **Stop for the independent review and the owner's approval** | S0 to S8 and 9a |
| 9b validation | the screen and the strata; planning relevance; the operating characteristics; the cost and request forecasts; the input of the study, computed from the committed files (A.10, 8) | the owner's approval after the checkpoint |
| 9b, study | stage 2 of the calibration and the power study, on the committed input (A.10, 8): the original pass, then two regenerations, each with its record (A.11, 10; A.12, 5 and 6) | the owner's approval, which names the digest of the input; another for the regenerations, which also names that of the original evidence |
| 9c protocol freeze | the result of stage 2 for the selected design; the choice of 13.6; the stream count; the unit list and seeds; measured costs; the prompt hash and versions; the live budget | the owner's approval of the protocol, and separately of the live expenditure |
| 9d final run | once; gated rows first; raw outputs and stored answers committed before evaluation | 9c |
| 9e evaluation | offline from the committed outputs and published whole (A.11, 6; A.12, 4); `tests/t15_integrity.py`; two regenerations from empty caches with solver outputs recomputed and provenance compared; `numbers-auditor` once on the final text; the dated summary with the gate judged as registered, a missed item first; the full gates on the final tree | 9d |

- **Reviewer questions for the protocol commit (9c).** (1) Is every measure, threshold, arm,
  budget, seed and stop rule committed before the final run? (2) Was anything chosen on
  validation beyond the five registered purposes? (3) Are the gate definitions executable:
  does the verifier compute each item from synthetic result files? (4) Does the calibration
  report for the selected design meet the standard for every null, and if not, which response
  of 13.6 did the owner choose? (5) Are the retry ceiling and the live budget those approved?
- The phase ends with the summary and a stop for the owner's implementation acceptance. The
  merge is the owner's.

---

## Part D. How the work is run and reviewed

**Session and model** (the workflow the owner set on 2026-12-24). S0 is done by the session
that wrote the design, which stops after it. A new session on Opus 5.6 at extra effort
coordinates S1 to S8 and offline development 9a. For each subtask it:

1. implements the subtask within its approved scope, from the ADR decisions it names;
2. runs the mandatory tests and the focused gate;
3. launches a read-only `thesis-reviewer` subagent, with the model named explicitly as
   `fable`;
4. gives it the actual implementation diff, the ADR decisions, the acceptance criteria, the
   test evidence and the fixed questions of Part C;
5. resolves every blocking finding;
6. obtains a targeted second read by the same kind of reviewer where a fix needs one, limited
   to that finding;
7. commits the accepted subtask, with no attribution line, and records accepted minor debt
   apart in the running record;
8. continues with the next eligible subtask, without another owner approval.

After S8 and offline 9a it runs the full gates, prepares the draft pull request and stops for
the independent review. Validation, the protocol freeze, live expenditure, the final
evaluation, implementation acceptance and the merge are separate approvals.

The reviewer reads the code and the tests, answers each question with file and line, and
classes each finding as blocking or recorded. It does not review the repository at large, run
the gates or fix anything.

**Parallel work.** At most two code-running agents: the main session and one
`thesis-implementer` agent briefed with the subtask's section of Part C. File ownership is the
"Files" line of each subtask and does not overlap. The main session alone moves the
suite-count pin in `docs/refactor/REFACTOR_STATUS.md` and commits, one subtask at a time. One
heavy process at a time, under `ulimit -v 4000000`.

**Gates.** The focused gate before every subtask commit; `gates.sh --no-suite` for a commit of
documents alone; the full gates at the registered integration checkpoints: before the commit
of any change to shared code (none is planned, and one would first need its own owner
decision), at the checkpoint before the draft pull request, and once on the final tree after
the results.

**Stops.** The session stops for the owner at: the checkpoint; the protocol freeze; the live
expenditure; the end of the phase. It also stops when a subtask would need a path outside the
Scope, when `using SHA` fails, when the statistical study would exceed its ceiling, or when an
acceptance criterion cannot be met as written. A criterion is not weakened to pass.

**T16 and T17.** Design work may proceed in parallel, with no repository change and no overlap
with T15's files; drafts go to the private thesis repository. The T17 draft depends on T15
only through the observation view, which S5a delivers early. No implementation of T16 or T17
starts before T15's implementation is accepted.

**Forecast.** About 10 to 12 working days from the go-ahead to the checkpoint, with two
subtasks in parallel where the table allows; then the independent review and the owner's
approval; 2 to 3 days for validation and the protocol; 3 for the final run and the two
regenerations; 1 for the audit and the record. With work starting on 2026-12-28 the checkpoint
falls near the middle of January and the result in the last third of January, depending on the
review. On this forecast December 31 is reached by S0, S1 and part of S4, not by the phase; no
scope is removed for it. February 28 then leaves about four to five weeks for T16 and T17,
which is tight and is why their design runs in parallel.

## Part E. Prerequisites

**For implementation to start:** given. The owner approved S0 to S8 and offline development 9a
on 2026-12-24. No open statistical choice blocks S0 to S6, S8, or the code of S7.

**For a subtask to be accepted:** its acceptance criteria, its regression tests, its focused
gate, and its review with no blocking finding left.

**For the checkpoint (the end of the deterministic implementation):** S0 to S8 accepted; stage
9a done; stage 1 of the calibration committed and regenerated; the full gates; the draft pull
request; then the independent review and the owner's approval.

**For the protocol freeze**, each committed before the final run:

| Prerequisite | Closes | From |
|---|---|---|
| Validated inverse witnesses, the final population counts and the complete benchmark manifest | D7 | S8 |
| The screen: strata B and O, planning relevance, per start | the strata of the benchmark | 9b |
| The power report and the stream count | the stream count of the benchmark | 9b |
| The stage-2 calibration at the screened number of starts, the selection of 13.6 or its fallback, and the owner's decision on the confirmatory planning protocol | N3, D12 | 9c |
| Executable gate definitions: the verifier computes every item from synthetic result files | D12 | S7b |
| The measured usage and the live budget (the retry policy and its ceiling of 16,137 attempts are approved) | F2 | S8, 9b |
| The published version of the article cited in 16.6, compared with the version read: done, A.21, 4 | the citation behind items 1 and 3 | 9c |
| Measured run time and memory; the unit list; the seeds; the prompt hash; versions | rule 9 of the research-integrity rules | 9a to 9c |

**Deferred, each with its own approval:** the development live sample of at most 60 requests
(N5), authorised on 2026-12-28 under A.21 and made; the final live expenditure and the final
evaluation, authorised on 2026-12-28 (A.22); implementation acceptance; the merge.

## Part F. Owner decisions, made and open

Decided by the owner on 2026-12-24:

| | Decision | Decided |
|---|---|---|
| F1 | The count that makes a withdrawal permanent (7.6) | 59 informative retained-label trials per relaxed parameter and no excluded-label occurrence; ambiguous records are not counted |
| F2 | The retry policy (16.4) | two cycles of three attempts, serial dispatch, at most three run-wide pauses; ceiling 16,137 attempts |
| F3 | Stage 9a | approved: offline development, opt-in Julia solves on development data included |

Decided by the owner on 2026-12-25: the six amendments of A.7, the fifteen of A.8, the five of A.9 and
N3 with the five readings (A.10, rows 1, 2 and 11); the technical direction of the other rows of A.10,
subject to the corrections of A.11; and the two readings of 13.7. The rows of A.11
and A.12 are put to the owner with the pull request.

Decided by the owner on 2026-12-28 (A.22): the limit of the final live pass, the confirmatory planning protocol
(the design of A.18), D7, the freeze, the final live expenditure, the final run and its regenerations. Item 10
had been closed by A.19, which shows the registered arms beside its verdict.

Decided by the owner on 2026-12-31 (A.23): the implementation acceptance, the early start of an evaluation of
regeneration 1 and the logs that were not written.

Still open: the merge.

For the supervisor, unchanged and none blocking: whether the session-level episode-end step
satisfies sec. 9 of the v5 document and how the arms map to the regimes of sec. 9.1; LLM-only
repair as a planning baseline and the wording of claim 3; privileged states in this phase.

## Verification

- Each subtask: its test modules, its focused gate, its review (Part C).
- The statistics: the enumeration tests of decision 5 in the default suite and once at the
  opt-in horizons; the 20-record regression case; the fixtures of 13.5; stage 1 of the
  calibration regenerated twice.
- The state machine: the hand-built cases of S2, including the two rebasing tests, the
  three-change replacement case and the aborted transaction.
- The four integration tests: a call absent from the true table (S6); a correct policy digest
  with other values refused (S4); an interrupted deployment write (S5); a proposal, a failed
  solve and a retry (S5).
- The information boundary: the four tests of S5.
- The V1 byte-identity gate in every focused run; the full gates at the checkpoint and on the
  final tree.
- Results: `python -m tests.t15_integrity`; `/regenerate-check` twice from empty caches;
  `numbers-auditor` once on the final text. The gate is judged as registered, a missed item
  first.
