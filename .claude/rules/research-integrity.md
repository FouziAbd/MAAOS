# Research Integrity Rules (thesis experiments)

These rules bind every thesis phase that learns, selects, repairs or evaluates a model
(project owner, 2026-12-20 and 2026-12-22). They are requirements on the ADR, the code, the
runs and the record. A phase's ADR may add to them. It may not relax one without an owner
decision that names the rule.

## 1. Data: development, validation, final evaluation

- Three separate sets of seeds (and of injections or scenarios), named in the ADR with their
  sizes before any run: **development** (to build, fit and debug the method), **validation**
  (to choose among methods, options and thresholds) and **final evaluation** (to report). A
  learner's own training and held-out data are drawn inside one set, never across sets.
- The final-evaluation set comes from fresh seeds and is drawn once, after the method is
  frozen: code, prompt, options and thresholds committed. It is evaluated once. Nothing is
  chosen, tuned or stopped from it.
- Validation data may be inspected and used for the purpose the ADR registers for it: the
  choice among the methods, options and thresholds it names. A number measured on it has been
  selected on. It is reported as a validation number and is never presented as independent
  final-evaluation evidence, nor counted toward a gate item registered on final-evaluation
  data.
- Any other data that has been inspected is development data from then on: final-evaluation
  data that was looked at before the method was frozen, or that anything was chosen from, is
  no longer final-evaluation data. The 13 inverse patches, the injections W1 to W9, J1 and J2
  and the streams 0 to 19 are regression data: never an unseen test and never evidence of
  generality.
- Acceptance criteria use generated or property-based cases, including refusals of invalid
  input, and not the known cases alone.
- Every reported number says which set it comes from.

## 2. Ground truth

- A learner, a proposer, a selector and a scoring rule do not read the true model, the true
  hidden state or the identity of an injection, unless the ADR names that input as permitted
  for the experiment (as ADR T8, decision 1, does for the states the fitter reads).
- An arm that uses the truth to make or rank candidates is named the oracle arm and is
  reported as an upper bound, not as a method.
- A result obtained with a privileged input names that input. It is never presented as
  learning from observations.
- Nothing is tuned to a known case, and no method or score is chosen because it recovers a
  known truth.

## 3. Statistical evaluation and baselines

- The evaluation is independent of the learner. The measure that selects a model is not the
  evidence that the selection worked: the evidence is computed on the final-evaluation set, by
  code that does not call the learner's own verdict.
- Every comparison gives its uncertainty over seeds (an interval or a paired test) and says
  how many hypotheses were tested on the same data.
- Each claim names its baselines before the run: the unchanged start model; the simplest
  method that could explain the result; each component alone where a combination is claimed
  (statistics only, LLM only, both); and the oracle. The design lets any arm come out best:
  the hybrid of LLM and statistics is a hypothesis.
- A baseline gets the same data and the same budget as the method it is compared with.
- A constant is not replaced by another constant: what a likelihood and a noise model mean is
  defined in the ADR.

## 4. Evidence coverage and identifiability

Before a claim that a dependency was learned, was missed or cannot be learned:

- report for each candidate dependency one of four states: supported by the evidence;
  contradicted by it; not enough evidence; not distinguishable from another hypothesis on this
  evidence;
- report hypotheses the evidence cannot separate as a class, not as one winner;
- state the conclusion per evidence set and per exploration policy, with what the exploration
  reached and what it never reached. "Not learned here" is not "cannot be learned".

## 5. Claims that are kept apart

| Claim | What is compared | A measure |
|---|---|---|
| Structural recovery | the learned dependencies with a reference structure | precision and recall of edges |
| Semantic equivalence | the distributions two models define | equality of the joint of next state and observation; held-out likelihood for predictive fit |
| Planning performance | what the executive achieves with a policy solved from the model | return through the real loop, paired over seeds |

No one of them stands in for another. A model can predict well with wrong edges, have the
true edges and plan no better, or be equal in meaning and differ in planning content. Equality
of document bytes is a fourth, separate statement. Each claim has its own gate item and its own
row in the result.

## 6. Reproducibility

- Every seed is fixed and written in the ADR. No result depends on the order of a set, the
  file system, the clock or a path.
- The budget of every arm is recorded before the run and as used: episodes, samples,
  candidates searched, LLM calls, solver limits, wall time, cost.
- A result file regenerates byte for byte from committed inputs, twice independently, before
  it is reported (`/regenerate-check`). The versions of tools and models are recorded with it.
- A live answer is stored raw and committed before any evaluation reads it. A review replays
  the stored answers and never asks again.
- Every reported number is recomputed once from the committed files, independently of the code
  that produced it (`numbers-auditor`).

## 7. Negative results and original criteria

- A gate that was missed is reported as missed, first in the summary. A stopped run stays in
  the record with its reason.
- The original gate, its thresholds and its verdict stay as written. A later reading is added
  beside them, marked post hoc, and changes no verdict.
- Result files, stored answers and artifacts of a finished phase are never edited
  (`.claude/hooks/frozen_paths.txt`, evidence).
- A limit is stated where the result is stated.

## 8. No retrospective changes

- Measures, thresholds, stop rules, data sets, arms and budgets are committed before the run
  they govern. The commit is the proof.
- After a run none of them is changed to turn a miss into a pass: no moved threshold, no
  dropped item, no redefined measure, no reselected data.
- A different criterion is a new gate with a new name, registered before a new run on data
  that was not seen under the old one.
- A check that needs no run (no LLM call, no new data) is made before its threshold is fixed,
  not forecast.

## 9. Order of a run on final-evaluation data

1. The deterministic parts are finished and checked offline.
2. The protocol is committed: data sets and seeds, arms, budgets, measures, thresholds and how
   a failed call or run is handled; for a live run also the prompt with its hash, and the cost
   estimate given to the owner (calls, minutes and cost per row; gated rows first).
3. The run is made once, by the main session.
4. The raw outputs are committed before any evaluation reads them.
5. The evaluation runs offline from the committed outputs; then the regeneration check and the
   audit of the numbers.
6. The results are added to the record and the gate is judged as it was registered.
