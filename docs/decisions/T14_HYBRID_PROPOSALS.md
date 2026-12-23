# ADR-T14 — Hybrid proposals and statistical selection

- Status: Accepted 2026-12-23 (project owner), with seven corrections and three clarifications
  that are resolved in this text (section "Acceptance" at the end)
- Phase: T14

## Context

**The source** (`docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx`).

| Text | Sec. | Class |
|---|---|---|
| "An LLM/DSPy module may propose such hypotheses from traces or semantic observations; statistical/model-selection code decides whether the evidence supports parameter or structure changes. Provisional changes should be versioned and validated before becoming committed model elements." | 4.4 | E |
| `ModelHypothesisGenerator`: input "Trace/deviation + model slice", output "Typed parameter/structure/interaction hypothesis for validation." | 6 | E; interaction hypotheses are T19 |
| "produce typed model patches for revisions instead of rewriting unrelated parts of the model"; "mark unknown or unsupported details explicitly rather than inventing them"; "pass deterministic validation" | 4.5 | E |
| "Patch validator: Check type/schema consistency, probability semantics, trace support, and regression behavior before commit." | 7 | E |
| "DBN learning: Held-out likelihood, structural precision/recall on injected dependencies/interactions, sample efficiency." "NL track: Valid command/argument rate, [...] semantic model-patch accuracy." | 15.3 | E |
| "a mock LM with recorded responses so that tests run offline and deterministically" | 6.1 | E |
| Which rendering of the traces the LLM reads | 4.4 | I |
| The arms, one search for every proposer, several alternatives in one answer, the rule in a tie | none | R |

**What exists.** `pomdp/learn.py` (`learn`: T13's search; its candidates come from
`pomdp/candidates.py` only), `pomdp/score.py` (`score_document` scores any document of the
grammar; `better`, `weight_order`, `evidence_equivalent`), `pomdp/patch.py`
(`operation_from_json`, `apply`, `commit`, references `new:<k>` to a case made inside the
patch), `pomdp/repair.py` (`evidence_for`, `render_evidence`, `RepairRequest`; its patch
rewrites a whole skill), `tests/t9_live.py` (`ModelHypothesisGenerator`, `LiveRepairWriter`),
`tests/t13_eval.py` (the comparison with the truth). Nothing joins an LLM answer to T12's
operations or to T13's order.

**Facts read on 2026-12-23.**

- T11: the LLM recovered 70 of 80 trajectories and never W4. Outside W4 the commit rule refused
  nothing, so the statistics never chose. The run could not tell an LLM that reads the evidence
  from one that knows what a door domain looks like (ADR T11, Amendment 5).
- T13, statistics alone, final data, 100 episodes: identifiable targets written back in 140 of
  140 runs on Wedge and in 0.924 of the runs on generated models; family-equivalent to the true
  document in 200 of 200 and in 0.785 (at 20 episodes 180 of 200 and 0.682); the true member of a
  class that the evidence cannot separate written back in 20 of 60 Wedge runs. Of 5,960 injected
  runs at 20 and 100 episodes, 5,959 applied at most three patches and one applied four.
- T13's protocol records the sha256 of 19 modules (`tests/t13_runs.py::FROZEN`) and a default
  test compares them. T14 changes none of them.
- `LiveRepairWriter` sends `repair_messages_of(request)` for any instructions text. The binding
  needs no change.
- All 19 meaning-changing Wedge injections were evaluated in T13. Nine of them (the known cases)
  were shown to an LLM in T10 and T11; the ten of T13's set A never were.
- The generated models carry invented names (`tusk`, `lum`, `Nudge`): an LLM can use no
  knowledge of a domain there.
- A check on development data, with no LLM call (stored streams 0 and 1; G0 to G11, training
  seed 0): T10's evidence tests flag every injected start of Wedge and of Jam at 100 episodes
  and no null start. On G0 to G11 they flag 88 of 94 injected starts at 100 episodes and 80 of
  94 at 20, and none of the 13 null starts.

## Decisions

### 1. One selection for every proposer

The selection is the order of ADR T13, decision 3, unchanged, with the factor c = 19 that T13
chose on its validation data: a candidate X is better than the current model Y when it
contradicts fewer records of the training evidence D, or as many and W(X) > c · W(Y). A
candidate of any proposer is scored the same way: its patch is applied by `pomdp.patch.apply`
and the resulting document is scored on D by `pomdp/score.py`, relative to the run's start model.

Options considered: this; T10's held-out commit rule for the LLM's patches (two selections, and
the constant 1e-6 that stays as history); a new score. No cost for sharing a parameter is
introduced: it is carried forward and assigned to no phase. Basis: sec. 4.4; the roadmap's
objective for T14.

`docs/thesis/HANDOFF.md`, decision 6, words the rule as "provisional until held-out likelihood
improves". ADR T13 replaced that rule for the statistical learner. With this ADR the project
owner replaces it for the LLM's patches as well. Held-out likelihood stays a measure of the
evaluation.

### 2. What an LLM proposal is

An answer is one JSON object, `{"diagnosis": [...], "patches": [[operation, ...], ...]}`: at
most three alternative patches, the most likely first. `"patches": []` is the answer "no
repair". A patch has at most six operations, of the families of ADR T13, decision 4:
`split_case`, `narrow_case`, `widen_case`, `merge_cases`, `remove_case`, `set_distribution`,
`add_parameter`, `remove_parameter`, `add_effect`, `remove_effect`, `remove_precondition`. Both
proposers write one language. Not accepted: `replace_skill` (it rewrites what the evidence does
not concern), `add_precondition` (ADR T13, decision 8), a new outcome (T16) and every other
operation. A case is addressed by the alias the request shows (its node and its position in the
shown list), and a case that an earlier operation of the same patch made by T12's `new:<k>`.

**One form for one model.** A new parameter has the prior Beta(1, 1), as in ADR T13, decision 3;
another prior is refused. Its name is replaced by the one the statistical proposer would give
(`learned_<n>`), and when its first use names the two labels against declaration order, both
labels are exchanged in every use of it (the same family under θ → 1 − θ). So the same model has
the same bytes whoever proposed it, and a name the LLM invents carries nothing into a later
request.

Deterministic validation, in this order: a JSON object is found; the shape; the families; each
operation reads as a T12 operation (a field with a default may be left out);
`pomdp.patch.apply` accepts the patch on the current lineage; the result is inside the grammar
of ADR T13, decision 2, and differs from the current document. Every refusal is typed and
stored. When an answer that is not "no repair" has no valid alternative, one revise request
carries the problems (T10's rule).

Options considered: one patch per answer (T10's form; T11 showed that the selection then has
nothing to choose between); T12's JSON with lineage ids (after the first patch an id is a
64-digit hash that the LLM would have to copy).

### 3. What the LLM reads, and when it is asked

A `pomdp.repair.RepairRequest`, so `ModelHypothesisGenerator` sends it as it is: new
instructions (prompt version `h1`, no domain word, its sha256 pinned by a test); the interface;
the current model with an alias on every case; the fit report; T10's typed evidence block
(`evidence_for` and `render_evidence`, unchanged) computed on D; and the history of the run. The
history lists the LLM's own alternatives of the earlier rounds, each with "applied" or "not
applied", in the same words in every arm, so equal situations give equal requests. The
instructions say nothing about how a patch is judged, so one text serves every arm.

**Asking.** The LLM is asked in the first sweep of every run, on an injected start and on a null
start alike, whatever T10's tests say. When they flag nothing, the evidence block is one fixed
sentence that says so. After the first sweep it is asked again only while the tests flag the
current model, in at most three sweeps (rounds) of a run. "No repair" is a valid answer: it
changes nothing and ends the LLM's rounds for that model.

It reads no true model, no injection identity, no candidate of the statistical proposer and no
label of T13's report. The examples of the evidence block show simulator states, the privileged
input that ADR T8, decision 1, permits.

Options considered: T13's evidence report as the evidence (the LLM would copy the statistical
proposer); a new rendering of the traces (no need shown); asking again after every applied patch
until the LLM answers "no repair", which leaves no test in the stop (about 800 more requests,
above the approved ceiling).

### 4. The search

`pomdp/hybrid.py` holds one loop. In each sweep the pool is what the run's proposers give for the
current model: every candidate of `pomdp/candidates.py`, the valid alternatives of one answer, or
both; two with the same resulting document are one candidate with both proposers named. A rule
picks at most one candidate; it is applied and committed in a T12 lineage with a stamp that names
its proposers, the evidence set and the two weights. The run ends after a sweep that applies
nothing when the LLM will not be asked again, or after 12 patches.

| Rule | What is applied |
|---|---|
| first valid | the first valid alternative of the answer; no score is read |
| order | among the candidates better than the current model: the fewest contradicted records, then the largest weight, then the smallest canonical JSON (ADR T13, decision 5) |
| order, LLM preference in a tie | as "order" until its last step (below) |

**The preference in a tie.** Let T be the candidates that are better than the current model and
tie exactly for the first place: equally many contradicted records and exactly equal weights,
structure cost included (`pomdp.score.weight_order(x, b, 1) == 0`, by rational arithmetic). It is
the set `pomdp.learn` records as `Tie`. Let b be the one "order" applies, the smallest canonical
JSON of T, and let the *tie group* be the members of T whose results are evidence-equivalent to
b's (ADR T13, decision 6: the same contradicted records and the same signatures). If the tie
group holds a valid LLM alternative, the first such alternative of the answer is applied in place
of b. Otherwise b is applied.

The preference replaces only the last key of the order. A candidate with a lower weight is never
preferred. A tie by coincidence (equal weights, other signatures) is not broken by the LLM. The
rule reads nothing of T13's evidence report: not its labels, and not its classes of elements.

Every applied patch is stored with two separate records. *Statistical identification*: the size
of T, the tie group, and whether they are the same set. *Preference*: none (the tie group has one
member), canonical JSON, or the LLM's alternative with its position in the answer. A target
written back through a preference is reported as "class identified by the evidence, member
preferred by the LLM" and never as identified by the evidence.

With the statistical proposer alone and the rule "order" the loop returns the lineage of
`pomdp.learn.learn` (gate item 1). Option not taken: a parameter of `learn` for further
candidates, which changes a module whose sha256 T13's protocol records.

### 5. The arms

| Arm | Proposers | Rule | LLM rounds a run | Patches a run |
|---|---|---|---|---|
| start | none (the injected model) | | | |
| S | statistical | `pomdp.learn.learn`, c = 19: T13's learner, unchanged | none | at most 12 |
| L | LLM | first valid | at most 3 | at most 12 (one a round) |
| LS | LLM | order | at most 3 | at most 12 (one a round) |
| H | LLM and statistical | order | at most 3 | at most 12 |
| HT | LLM and statistical | order, LLM preference in a tie | at most 3 | at most 12 |
| oracle | none (the true document); an upper bound, with the truth as its input | | | |

**What is equal.** Every arm has the same start model, the same D, the same c and the same limit
of 12 patches (T13's). The four LLM arms have the same LLM, options, prompt and evidence block
and the same rule for asking, with one revise request a round. L and LS apply one patch a round,
so at most three; an LLM patch may hold six operations. A request that is equal in two arms, with
the same sample number, is asked once and its stored answer serves both: the arms then differ by
their rule and not by the draw of an answer.

**What arm L does not use.** No candidate of L is scored, ranked, accepted, rejected or rolled
back by a statistic: the first alternative that passes the deterministic validation is applied
and stays. A test shows that L's runs are unchanged when the scorer raises on every call. T10's
tests touch L in two places, the same as in the other LLM arms: they write the evidence block,
and they decide whether a further request follows the first. L's first request is made whatever
they say.

**Reported per arm and set, as used:** requests (those an arm's runs used, and the distinct
total), prompt and answer tokens, seconds, LLM rounds, patches applied by proposer, runs that
ended at a limit of rounds or of patches, and L's runs that stopped with the tests quiet and a
document that is not family-equivalent.

The project owner decided on 2026-12-23 that both rules for a tie are registered, as H and HT.
Any arm may come out best.

### 6. What is compared with the truth

The relations of ADR T13, decision 11 (written back, identifiable, class, family equivalence,
predictive accuracy), computed by `tests/t13_eval.py`, unchanged. Additions, computed by the
evaluation's own code:

- **A decision** is a triple (evidence set D, current document M, alternative document M′) in
  which M′ is the result of a valid LLM alternative proposed for M in a run on D. Equal triples
  from several arms or rounds are one decision.
- **The test verdict of a decision.** M′ is *no worse* than M on the test records T when
  `held_out(M′, fitted_values(M′, D), T).no_worse_than(held_out(M, fitted_values(M, D), T))`
  (`tests/t13_eval.py`): M′ gives probability zero to fewer test records than M, or to as many
  and its log-likelihood over the others, rounded to six decimals, is at least as high. The
  parameters of each document are the posterior means of `pomdp.fit.fit_parameters` on D alone. T
  is the test streams 20 to 29 on A and the model's own test episodes on B. T is drawn by the
  evaluation, after the raw answers are committed; the search, the fit and the LLM never read it.
- **Semantic model-patch accuracy** (sec. 15.3): of the answers of the first round on injected
  starts, the share whose first valid alternative gives a document family-equivalent to the true
  one; the share that writes the removed element back is given beside it.
- **The preference against a uniform choice.** Over the patches of HT whose tie group has two or
  more members and holds an LLM alternative: the number k of n in which the applied candidate
  writes the removed element back, beside the sum over them of the expected probability of a
  uniform choice. That probability is the number of candidates of the actual tie group whose
  result writes the removed element back, divided by the number of candidates of the group.

### 7. One change outside the phase's new files (a separate decision)

`pomdp/__init__.py`: one line for `pomdp/hybrid.py` in the module list of the docstring; no name
re-exported. Alternative: no change, and the list omits the module.

### 8. The parameter-sharing reading

T13 missed item 9 on Wedge at 500 episodes: in 12 of 60 null runs (4 of 20 streams) its learner
split a `ClearJam` case on an atom the node already tests and gave it the unrelated parameter
`pull_success`, reversed. The order does not charge for that, and the owner decided that no cost
enters T13 (running record, owner decisions of 2026-12-22 and 2026-12-23). T14 changes neither
the order nor T13 and introduces no cost. It measures the failure on fresh seeds, in every arm.

A *sharing patch* is an applied patch after which a parameter that was declared before the patch
is named at more sites (cases of a decision list, entries of the hidden prior) than before.
Reported per arm and set, for the null runs at 500 episodes and beside them at 20 and 100: the
runs with a false structural change; those whose lineage holds a sharing patch; and the proposer
of that patch. Not gated: the selection is T13's, and a threshold at 500 episodes would judge
G-L's item 9 a second time. Forecast: S repeats the failure on A; H and HT follow S unless an LLM
patch came first; L and LS show it only if the LLM proposes it.

## Scope

| Path | New or changed | Envelope line | Why |
|---|---|---|---|
| `pomdp/hybrid.py` | new | 1 | decisions 2 to 4 |
| `tests/t14_data.py`, `tests/t14_eval.py`, `tests/t14_runs.py`, `tests/test_t14_*.py` | new | 2 | the sets, decisions 6 and 8, the runs and their replay |
| `docs/thesis/results/t14/` (`development.json`, `validation.json`, `protocol.json`, `replies/`, `final_wedge.json`, `final_generated.json`) | new | 3 | the stored answers and the results |
| `pomdp/__init__.py` | changed, docstring | 4 | decision 7 |

Not changed: `runtime/`, `shared/`, `app/`, `kit/`, `maaos/`, `domains/`, `julia/`,
`functional_layer/`, `tests/t9_live.py`, every other `pomdp/` module, every file of an earlier
phase, every stored result and answer. No Julia, no new dependency, no policy solved, no return
reported, no new outcome or variable, no learning from observations, no runtime path.

## Gate G-H

Fixed when this ADR is accepted. Gates G-S and G-L are not changed and are not judged again.
Set A is Wedge with the ten injections of T13's set A; set B is the generated models G400 to
G419 with their meaning-changing R1 and R3 injections. Null starts are the true document and its
meaning-preserving R1 and R3 removals. Known cases are in no item.

| # | Item | Claim | Data set | Measure and threshold | Source or own | Forecast |
|---|---|---|---|---|---|---|
| 1 | One search, any proposer | search correctness | generated (G0 to G3, Jam, Wedge; sampled evidence) | with the statistical proposer and "order" the loop gives the lineage of `pomdp.learn.learn`; with a scripted proposer the applied candidate equals a brute-force choice by the rule, and under both order rules it is better than the model it replaces; under HT it is in T and evidence-equivalent to H's choice, and equals it when the tie group holds no LLM alternative; L's runs are unchanged when the scorer raises: all | own | met |
| 2 | Only typed, valid patches are applied | schema constraints | generated answers: valid ones, and ones with a wrong family, alias, type or name, too many alternatives or operations, or no JSON | every alternative is applied by `pomdp.patch.apply` into a document of the grammar or refused with a typed reason; no answer raises; no interface changes: all | source, sec. 4.5 and 7 | met |
| 3 | The runs replay | reproducibility | the stored answers of the phase | every stored request rebuilds to its stored sha256 and every run replays offline to its stored lineage: all | source, sec. 6.1 | met |
| 4 | Standing gates | V1 byte identity | repository | `gates.sh` passes; T14's default tests take at most 120 s | own | met |
| 5 | The LLM's proposals are valid | NL track, valid rate | A and B: every first answer, each request once | share with a valid alternative or "no repair" ≥ 0.80 | source, sec. 15.3 | not known (a new answer form) |
| 6 | What the order accepts holds on test data | the statistics decide, per decision | A and B: the decisions at 100 episodes, injected and null starts | of the decisions the order accepts (M′ better than M on D), ≥ 0.95 have the test verdict "no worse" | source, sec. 4.4 and 7 | expected met from G-L's item 7 (0.995 of whole runs); not measured per decision |
| 7 | The selection adds to the LLM | equality of meaning | A and B, injected starts | share of runs family-equivalent to the true document, LS against L, paired | source, sec. 4.4 | not known; T11 suggests little room on A |
| 8 | **Primary.** The LLM adds to the statistics | equality of meaning | the same | the same share, H against S, paired | own (R) | not known (below) |
| 9 | The statistical proposer adds to the LLM with selection | equality of meaning | the same | the same share, H against LS, paired | own (R) | not known |
| 10 | The LLM names the true member of a class | structural recovery, exact | A and B: injected starts whose target is not identifiable on their evidence | share that writes the removed element back, HT against H, paired | own (R) | not known |
| 11 | No false structural change | false discovery | A and B: null starts, 20 and 100 episodes together | arm H: the final document is not family-equivalent to the true one in ≤ 0.05 of the runs | own (G-L's item 9, at T14's sizes) | not known. In T13's final data the learner applied a patch in 3 of 120 null runs on Wedge and in 37 of 960 on generated models at these sizes, which bounds its own share from above |

**The verdict.** Gate G-H is met when items 1 to 6, 8 and 11 are met and no mandatory run is
incomplete. Items 7, 9 and 10 are secondary: they have verdicts of their own, reported directly
after the gate's, and change it in neither direction.

**Mandatory runs.** Every injected and every null start of A and of B, at 20 and at 100 episodes,
in the arms S, L, LS, H and HT.

**How an item is computed and judged.**

- *First answer.* The answer to a repair request before any revise, each distinct request once.
- *Items 5, 6 and 11:* one clause on A and one on B, each a ratio of sums judged on its point
  estimate; the item is met when both are. The 95% percentile bootstrap interval over whole units
  (the training stream on A, the generated model on B; 10,000 resamples, seed 14) is printed,
  with "not separated from the threshold" when it holds the threshold.
- *Item 6* with no accepted decision on a set: that clause has no case and the other decides.
  With none on either set the item is not met.
- *Items 7 to 10:* the paired test below, one clause on A and one on B, the runs of 20 and of 100
  episodes together, the same runs in both arms.

**The paired test.** For arms X and Y on a set:

- *Estimand.* Δ = (runs with the property in X − runs with it in Y) / runs. With d_u that
  difference of counts inside unit u, Δ = Σ d_u / runs.
- *Assumptions.* (i) The units are independent: the streams of A and the models of B have their
  own seeds and their own sample numbers. The runs inside a unit are not independent, which is
  why the unit and not the run is counted. (ii) Under the null hypothesis the two arms are
  exchangeable inside a unit, so the signs of the d_u are independent and d_u and −d_u are equally
  likely. On A the conclusion is about streams of this domain with these ten injections; on B
  about models of this generator.
- *Test.* The statistic is Σ d_u. Its exact two-sided p is the share of the 2^m assignments of
  signs to the m units with d_u ≠ 0 for which |Σ ± d_u| ≥ |Σ d_u|.
- *Verdict.* **Better** when Δ > 0 and the test rejects after the correction below; **worse** when
  Δ < 0 and it rejects; otherwise **not separated**. The direction is the sign of Δ, which is the
  sign of the tested statistic: the estimate and the test cannot disagree. The bootstrap interval
  of Δ is printed as a description of its size and gives no verdict.
- *What it can show.* With m units that differ, the smallest p is 2 / 2^m. A first rejection
  needs at least seven such units in the primary family (p ≤ 0.025) and eight in the secondary
  one (p ≤ 0.05 / 6). Fewer give "not separated" by construction, and the report says so.

**Several tests.**

- *Primary family:* the two clauses of item 8, under Holm's procedure at level 0.05.
- *Secondary family:* the six clauses of items 7, 9 and 10, under Holm's procedure at level 0.05,
  apart from the primary. A clause with no run that counts leaves its family before the
  correction.
- A paired item is met when, after the correction, a clause reads better and none reads worse. The
  set that shows it is named with the verdict.
- *Exploratory:* every other comparison (L against S, LS and HT against S, each size apart, the
  arms on null starts, the parameter-sharing reading). It is an estimate with its exact p where
  two arms are paired, uncorrected, marked exploratory, with no verdict.
- *Error rates.* At most 0.05 for a false verdict in the primary family and at most 0.05 in the
  secondary family, so at most 0.10 over both. Items 5, 6 and 11 are thresholds on point
  estimates and no tests.

**Incomplete runs and the cap.**

- A *request* is one call sent to the model, a retry included. The final run sends its requests
  in the order `protocol.json` fixes: the mandatory runs at 100 episodes, the mandatory runs at
  20, the exploratory null runs at 500, the regression rows. At most 2,200 are sent: a request is
  sent only when it still fits with its two possible retries. No run is restarted, no stored
  answer is asked again, and no later session adds one.
- A run of an LLM arm is *incomplete* when a request it needs has no answer: the cap, or a
  transport error after the two retries. An answer that is empty, cut at the token limit or
  refused by the validation is an answer.
- Everything is kept: every request with its sha256, sample number, attempts, error, seconds and
  tokens; every raw answer; every refusal with its typed reason; every run with its lineage up to
  its last sweep and, when incomplete, the reason. Nothing is deleted or left out of a file.
- **An incomplete mandatory run prevents the acceptance of the gate:** G-H is then not met,
  whatever the items read.
- *Accounting.* An item is computed on all its registered runs and an incomplete run counts
  against it. Item 5: a first request without an answer is not valid. Item 6: each incomplete run
  adds one accepted decision with the test verdict "worse". Item 11: the run is a false
  structural change. Items 7 to 10: a pair in which either arm is incomplete counts −1 in its
  unit's d.
- *A paired clause that holds an incomplete pair reads "not evaluated"* and its item has no
  verdict. Its Δ and p with that accounting, and those on the completed runs alone, are printed
  as descriptions. Neither is evidence that an arm is better or worse: the penalty always points
  against the arm named first, so the signs are not exchangeable under the null hypothesis, and
  the completed runs are not a random part of the registered ones.
- When validation projects more requests than the cap, the final run is not started and the owner
  decides. The experimental scope is not reduced.

**Forecast of the primary item,** from T13's final data, which are development data here. On A the
statistical learner was family-equivalent in every run at 100 episodes and in 180 of 200 at 20,
so the clause on A can read better only from the runs at 20. On B it was 0.785 at 100 and 0.682
at 20: the room is there. Whether the LLM uses it is not known.

**Reported, not gated:** every arm in the measures of gate G-L's items 5a, 5b, 6, 7 and 9 on the
new data, with G-L's thresholds beside them for reference; exact precision and recall; held-out
likelihood and the gap to the oracle; decision 6's patch accuracy and preference row; the
proposer of every applied patch; the decisions at 20 and at 500 episodes, and the refused ones by
their test verdict; each measure at 20 and at 100 episodes (the sample efficiency of sec. 15.3);
every arm on the null starts, with the share of their first-round answers that are "no repair";
decision 8's reading; refusals by typed reason; decision 5's usage per arm; the regression rows,
W4 by name. Planning performance is not measured and not claimed.

## Data, arms and budgets

| Set | Content | Seeds |
|---|---|---|
| Development | the stored streams of both door domains with every rule injection; G0 to G39, G100 to G119 and G200 to G239 with T13's seeds; T13's final sets, which have been inspected. Live requests on Jam and on generated models only: no development request shows a Wedge model | free use; nothing from it is reported as evidence |
| Validation | Jam: its 16 meaning-changing R1 and R3 injections and its true document, one stream of 100 episodes. G300 to G302: their injections and their true documents, one training seed, 100 episodes. The four LLM arms | backend base 12,000,000, planner seed +1,000,000 (T8's collector); `sha256("t14\|validation\|G<i>\|<purpose>\|<k>")`, first 8 bytes |
| Final A | Wedge: the ten gated injections and the three null starts; training streams 0 to 19 of 100 episodes (the first 20 are the smaller size), test streams 20 to 29 of 500. Null starts also at 500 episodes, the same streams extended. Regression rows: the nine known cases on streams 0 to 4 at 100 episodes | backend base 14,000,000 |
| Final B | G400 to G419: the gated injections with training seed 0 at 20 and 100 episodes; the null starts with training seeds 0 to 2 at 20 and 100, and with seed 0 at 500; 500 test episodes; episodes of at most 30 steps | `sha256("t14\|final_b\|G<i>\|<purpose>\|<k>")` |

No earlier phase used these seeds or these models. The final sets are drawn once, after the
freeze, and evaluated once. B is fresh in its scenarios and its seeds. A is fresh in its seeds
only: T13 evaluated the statistical learner on its ten injections, so the behaviour of arm S on
them is known, and no LLM run has seen them. The lists of injections come from the true
documents alone and are committed in `protocol.json`, each with its sha256, before the final
draw.

**Validation has two purposes, and nothing else is chosen from it.** (1) A stop rule: when fewer
than half of its first answers are valid in the sense of item 5, the phase stops before the final
run and the owner decides. (2) The cost of the final run is projected from its measured requests
per run, seconds and tokens per request, and reported to the owner: the projected number of
requests, the tokens and the financial cost at the provider's published rate. The phase stops
there in every case: the final run needs the owner's approval. The factor c is T13's and is not
chosen again.

**The LLM.** `gemma4:31b-cloud` through Ollama, the gated model of T9 to T11, with
`tests/t9_live.py::repair_options()` unchanged (temperature 0.7, thinking on). The sample number
of a request is its stream on A and its model index on B. The versions of dspy and Ollama are
recorded with each run.

**Budgets.**

- S: the complete enumeration of every sweep, at most 12 patches a run. Nothing reads a clock.
- L, LS, H, HT: at most three LLM rounds a run and one revise request a round, so at most six
  requests a run and arm, retries apart.
- Requests: development at most 50, probes included; validation at most 110; the final run at
  most 2,200. Estimate at planning, not measured (12 s and 12,000 tokens a request, T11's rate):

| Row of the final run | Runs an LLM arm | Requests | Model time |
|---|---|---|---|
| Mandatory, injected starts at 100 and 20 (A 400, B about 260) | about 660 | about 1,650 | 5.5 h |
| Mandatory, null starts at 100 and 20 (A 120, B about 144) | about 264 | about 290 | 1 h |
| Exploratory, null starts at 500 (A 60, B about 24) | about 84 | about 90 | 20 min |
| Regression rows | 45 | about 135, what the cap leaves | |
| Ceiling | | 2,200 | 7.3 h |

- A transport error is retried twice, as the binding does. No stored answer is asked again.

**Order** (`.claude/rules/research-integrity.md`, rule 9). The deterministic parts, checked
offline with scripted answers; the development requests; the freeze commit (code, prompt with its
hash, options, thresholds); the validation run and its two readings; the owner's approval; the
commit of `protocol.json`; the final run, made once; the commit of the raw answers before anything
compares them with the truth or reads a test episode; the evaluation; the regeneration check; the
audit of the numbers. While a run is made, an answer is read only to continue that run: validation
and the order on D.

## Limits and debt

- Privileged states throughout. Two door domains of one family and one generator of small
  models. One removed dependency at a time in an otherwise true model.
- One LLM, one prompt and one answer per request: the variation between answers to one request
  is not estimated apart from the variation between units.
- On A the names carry meaning and the repository is public. A result on A cannot tell reading
  the evidence from knowing the domain; B is the control for that.
- T10's tests write the evidence block and decide the follow-up requests of every LLM arm, so arm
  L is not free of every statistic. On a null start the block says that the tests flag nothing: a
  "no repair" there is an answer to that sentence as much as to the model.
- The selection has T13's limits: a greedy search, no cost for sharing a parameter, and labels
  that are comparisons under stated priors. Its structure prior counts every well-typed candidate
  and gives the LLM no credit for proposing few.
- The preference of HT in a tie is a prior of the LLM and no evidence.
- No return is measured.
- DEBT-T14-EVIDENCE-TRIGGER: the evidence block and the follow-up requests rest on T10's tests
  (`SPLIT_MARGIN` 2.0), a second statistic beside T13's order. Cleanup: T15 decides what starts a
  closure proposal (sec. 9.1).

## Acceptance (project owner, 2026-12-23)

The project owner approved the direction, the data sets, the arms, the two training sizes, the
scope and the ceiling of 2,200 requests, and then the design with the points below. They are
resolved in the text above. This is the design approval; it is not the approval of the final live
run, which is asked for after validation.

| # | Correction | Where |
|---|---|---|
| 1 | Null starts on A and on B, "no repair" as an answer, false structural changes measured, T13's parameter-sharing failure measured without changing T13 | decisions 3 and 8, item 11, data |
| 2 | One quantity for the estimand, the test and the direction of a paired verdict | "The paired test" |
| 3 | HT breaks only an exact tie between evidence-equivalent candidates; preference and identification are recorded apart | decision 4 |
| 4 | Incomplete runs and the cap defined before the freeze; everything kept | "Incomplete runs and the cap" |
| 5 | H against S is the primary comparison; the secondary family is corrected; the rest is exploratory | "Several tests", the verdict |
| 6 | L decides without a statistic on its candidates; equal evidence, limits and opportunities; usage reported per arm | decision 5 |
| 7 | Item 6 defined: denominator, numerator, fit, test data | decision 6, item 6 |

| # | Clarification | Where |
|---|---|---|
| 1 | An incomplete mandatory run prevents the acceptance of the gate; a test that holds penalties for missing runs is no evidence for or against an arm; the independence and exchangeability assumptions are stated | "Incomplete runs and the cap", "The paired test" |
| 2 | The uniform choice in a tie: recovering candidates over all candidates of the actual evidence-equivalent tie group | decision 6 |
| 3 | Item 6 cannot be met when neither set has an accepted LLM alternative | "How an item is computed and judged" |

Directions given with the approval: the ceiling stays; after validation the measured cost, the
tokens and the projected requests are reported; when the budget is not enough the phase stops and
the scope is not reduced; mandatory runs come before exploratory and regression runs; T13 stays
frozen; no cost for sharing a parameter is introduced.

## Amendment 1 (2026-12-23): the one form of a patch

Committed before the code it governs. It completes the paragraph "One form for one model" of
decision 2 and changes no arm, data set, measure, threshold or gate item. Found while the answer
form was built: three things an LLM may write leave the meaning of a model alone and change its
bytes, so that the same model could stand twice in a tie group and equal situations could give
different requests. The normalization covers them as well.

1. A position (`at`) of an atom, an effect or a parameter is dropped: the element goes to the end,
   where the statistical proposer puts it.
2. A parameter that the patch leaves without a use, and that had one before or was added by the
   patch, is removed at the end of the patch, as ADR T13, decision 4, does for a candidate.
3. So a patch that only declares a parameter changes nothing, and it is refused as such.

## Correction of wording (2026-12-23)

Gate item 5, "every first answer": the first answers of the mandatory runs, which are the runs of
the items 5 to 11 (clarification 1 of the acceptance). The ratio with the null runs at 500 episodes
included is printed beside it and gives no verdict.

## Amendment 2 (2026-12-23): when the order accepts a decision (item 6)

Committed before the code it governs and before any live request. It completes the definition of
item 6 and changes no threshold, data set, arm or measure. It concerns a gate item, so it is put to
the project owner for acceptance with the approval of the final run, before any final data exist.

*The gap.* A decision is the triple (D, M, M′), and equal triples from several runs are one
decision. Whether the order accepts it also depends on the run's start model, because the weight of
decision 1 charges only the elements the start model lacks. Two runs with different starts that
reach the same M can therefore give one triple two verdicts of the order. Found on development data
(G1, G3, G14 and G23 at 20 episodes); none was found at 100 episodes, the size of item 6.

*The rule.* A decision is accepted when the order accepts it in at least one run in which it was
proposed. It is counted once. The number of decisions on which two runs differ is reported.

*Basis.* Item 6 asks whether what the order accepts holds on test data, so an acceptance in any run
belongs in the denominator. The alternatives were to count it once per start model, which counts one
proposal several times, and to leave it out, which removes a case the order did accept.

*Accepted by the project owner on 2026-12-23, before the final protocol, with this clarification.*

- The order's decision has four inputs: the evidence set, the current document, the alternative
  document and the run's start model. With equal inputs it is always the same. With the first three
  equal and another start model it can differ.
- Acceptance is not application. Every valid alternative of the last answer of a round is a
  decision, whichever candidate the arm applied, so an improving alternative stays in the
  denominator when another candidate was chosen. The registered denominator does not change.
- "Accepted in at least one run" never drops an accepted decision. What it adds can raise or lower
  the share of item 6: it is not necessarily the more conservative reading. The decisions on which
  runs differ are reported separately.
- "None was found at 100 episodes" holds for the check it names only. A wider check on development
  data (the true document of 40 generated models, three evidence sets each, every statistical
  candidate, 100 episodes) found 12 of 94,773 candidates that are accepted from one start model and
  refused from another, of 22 that are accepted from any. Each of the 12 removes exactly the element
  that its own start model lacked.

## Amendment 3 (2026-12-23): waiting and stopping when the provider does not answer

Committed before the code it governs and before any live request. It completes "Incomplete runs and
the cap" and "A transport error is retried twice, as the binding does". The number of attempts, the
cap and the accounting of incomplete runs do not change.

*The gap.* The binding makes its two retries at once. An outage of a minute therefore makes a
mandatory run incomplete, and at a usage limit every later request would fail in turn and use up the
cap. In T10's first test run 219 requests failed in that way at the provider's monthly limit.

*The rule.* After a failed attempt the runner waits before the next one: 60 seconds after the first,
600 seconds after the second. When three requests in a row end without an answer because of the
transport, the run stops. Its remaining requests are not sent, and its remaining runs are incomplete
with that reason, exactly as after the cap. The run is not resumed. A run that stopped is reported
to the project owner before anything of it is evaluated. The rule is the same in development,
validation and the final run and is written into `protocol.json`.

## Amendment 4 (2026-12-23): prompt version `h2`

Committed before the change and before the freeze. It changes one rule of the instructions of
decision 3 and no arm, data set, seed, limit, measure, threshold or gate item.

*What was seen.* In the development runs `first` and `second` (Jam, G1, G8, G12; 23 requests) 17 of
20 first answers were valid. In two of the three others, and in both of their revised answers, the
LLM named an object of the evidence as if it were a constant; the third was a slip in the JSON. The
INTERFACE shows `constants` and `objects` side by side, and rule R3 spoke of "constants of the
INTERFACE" without saying that objects are none.

*The change.* Rule R3 now says that a patch never names an object, that the constants are the names
under "constants", of which there may be none, and that the names under "objects" are not
constants. Nothing else of the text changes. The rule itself is the one the validation has applied
from the start.

*What it is not.* Twenty answers do not measure the effect, and none is claimed. The stored answers
of the two runs belong to `h1`; they replayed exactly on the code of commit `184af6c` and stay in the
record. After the freeze the prompt does not change again.

*Correction of wording (2026-12-23, found by the audit):* one of the two revised answers named an
object again, not both; the other was corrected.

## Amendment 5 (2026-12-23): the ceiling of the final run is 2,600 requests

Accepted by the project owner before the final protocol and before any final data exist. It changes
the ceiling of "Data, arms and budgets" from 2,200 to 2,600 and nothing else.

*Basis.* Validation projects 1,495 to 1,759 requests, with Jam standing for Wedge, which no T14
request has shown. The upper number passes 2,200 when Wedge needs more than 2.6 requests a row, and
a mandatory run that the ceiling cuts costs the gate. The alternatives were to keep 2,200 with that
risk, and to reduce the scope, which the owner excluded. The order of the run stays: the mandatory
runs, then the exploratory runs, then the regression rows.

## Amendment 6 (2026-12-23): corrections after the independent review

Authorized by the project owner on 2026-12-23, after an independent review of the pull request at
`eefeed4`. The owner accepts the scientific results of T14 with gate G-H not met and requires bounded
corrections before the merge. The frozen modules, the protocol, the stored answers, the result files
and the verdict do not change, and no request is sent.

*The defects.* All four are reproduced on the frozen code. None changed a registered number.

| | Where | Defect |
|---|---|---|
| D1 | `tests/t14_runs.py`, `judged_set`, `guaranteed` | A run is labelled by its place in the raw block; its stored row number and arm are not read. Blocks exchanged between two rows are evaluated under the wrong size |
| D2 | `tests/t14_runs.py`, `gate`; `tests/t14_eval.py`, `Found` | The gate reads the stored facts without comparing them with the raw block. Lost decisions read as "no case", and item 6 stays met by the other set |
| D3 | `pomdp/score.py`, `Scorer._price`; `pomdp/hybrid.py`, `_pool` | A of an added effect counts the effects without a wildcard. For a skill that has none, A is 0: an accepted wildcard deletion has the cost 0, and LS, H and HT raise |
| D4 | `tests/t14_eval.py`, `sharing_patch` | It reads `domain.parameters`, a key a valid document may leave out |

*D1 and D2: the verified path.* `tests/t14_integrity.py` checks the committed files against the
protocol, the stored live run and each other, record by record and in order, and reads the gate only
after every check has passed. "No case" for item 6 is accepted only when the raw alternatives hold no
accepted one at 100 episodes. From now on the gate of T14 is read with `python -m
tests.t14_integrity`; `tests.t14_runs --gate` stays for the replay of the frozen protocol and is not
the basis of a report. The default suite runs the verified path on the published files.

*D3 and D4: revision 1.* `pomdp/hybrid_r1.py` is the search with one change: an alternative that
adds an element whose A is 0 is refused before the selection, with a typed reason, in the arms whose
rule scores. W is not defined for it, so no weight changes, and no other wildcard operation is
affected: arm L, `pomdp.patch` and every wildcard effect with A > 0 behave as before.
`tests/t14_eval_r1.py` holds the corrected `sharing_patch`. A model that is built on T14 uses
revision 1; the frozen versions serve the replay of T14 only.

*Not decided here.* What A should be for a wildcard effect. ADR T13 defines A as the number of
well-typed candidates of the kind, and its candidates hold no wildcard; where A > 0 a wildcard effect
is charged for that number although it is not among the counted. A different number is a different
prior and needs a new scoring version. It is DEBT-T14-WILDCARD-PRICE, and it is decided in the ADR of
T15 before T15 uses a score.

*Added to the Scope.*

| Path | New or changed | Envelope line | Why |
|---|---|---|---|
| `tests/t14_integrity.py`, `tests/test_t14_integrity.py` | new | 2 | D1, D2 |
| `pomdp/hybrid_r1.py`, `tests/test_t14_hybrid_r1.py` | new | 1, 2 | D3 |
| `tests/t14_eval_r1.py` | new | 2 | D4 |

*Two clarifications of wording.*

- The limit of six operations of decision 2 applies to the operations as the LLM submits them. The
  one form of Amendment 1 is made afterwards and can add removals of parameters the patch leaves
  unused. Two runs of L on G403 at 100 episodes submitted six and applied seven.
- The lower estimate of the requests assumes that the first request of a null start is the same at
  every size and training seed. It is an assumption and not a property: the evidence block changes
  when T10's tests flag the model on one evidence set and not on another. The final run sent 96
  distinct first requests for 60 pairs of a null start and a unit on A, and 29 for 25 on B. The check
  against the ceiling uses the upper estimate, which does not assume it.
