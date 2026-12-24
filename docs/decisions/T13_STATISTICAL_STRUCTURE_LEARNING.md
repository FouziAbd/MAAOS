# ADR-T13 — Statistical structure learning, evidence coverage and identifiability

- Status: Accepted 2026-12-22 (project owner), with seven clarifications that are resolved in
  this text (section "Acceptance" at the end). Phase T13 as delivered, with Amendments 1 and 2,
  was accepted by the project owner on 2026-12-23 (section "Acceptance of the phase as
  delivered" at the end). Gate G-L is not met, and that verdict is kept
- Phase: T13

## Context

**The source** (`docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx`).

| Text | Sec. | Class |
|---|---|---|
| "DBN structure learner: Propose/revise parent sets and interaction structure subject to schema/skill constraints." | 7 | E; interaction structure is T19 |
| "statistical/model-selection code decides whether the evidence supports parameter or structure changes. Provisional changes should be versioned and validated before becoming committed model elements." | 4.4 | E |
| "DBN learning operates on the canonical graph; edits are projected back to typed skill/interaction fragments" | 4.3 | E |
| "DBN learning: Held-out likelihood, structural precision/recall on injected dependencies/interactions, sample efficiency." | 15.3 | E |
| What the evidence supports, contradicts or cannot decide; three separate data sets | 7, 15.3 | I |
| The score, the search, evidence-equivalence, the generated models | none | R |

**What exists.** `pomdp/patch.py` (typed operations, `apply`, `commit`, the lineage),
`pomdp/graph.py` (`dependencies`, `case_status`), `pomdp/bundle.py` (`derived_applicable`),
`pomdp/fit.py` (`Episode`, `SampleChecker`, counts per parameter pooled over its sites),
`pomdp/structure.py`, `tests/t8_data.py` (the collector through the real loop). Nothing in
`pomdp/` enumerates candidates.

**Facts read on 2026-12-22.**

- A record is an executed step: privileged pre-state, call, post-state, observation name, with
  no outcome label. A call the gate did not offer leaves no record. T8's gate is the
  hand-written twin, which equals the true preconditions.
- In the IR a precondition means the call is not sent: the fitter classes an executed call
  that a model calls inapplicable as unexplained (`NOT_APPLICABLE`).
- The backends do not enforce the hand-written preconditions as such. With the precondition
  false, `Inspect`, `Enter` on a closed door and `Goto` to a held handle are refused before any
  transition; `CooperateOpen` with an agent off its handle fails exactly like a slip; `ClearJam`
  from the other handle shakes normally. No refusal is random.
- Rules G1 to G3 (`pomdp.generation`), which `pomdp.patch.apply` runs on every patched
  document: no parameter has a value; every prior is Beta(a, b) with rational a, b > 0 and
  a + b ≤ 2; every probability of a case and of the hidden prior names a parameter.
- Single removals from the true documents, counted read-only (valid by `check_document` and
  `accept`; meaning compared on the true reachable states): Wedge has 11 case-atom removals
  that change the meaning and 2 that do not, 9 and 3 precondition removals, 8 and 0 effect
  removals; Jam 10 and 2, 8 and 2, 6 and 0; G0 to G11 together 45 and 0, 19 and 7, 49 and 1.
  Of Wedge's 19 meaning-changing case-atom and effect removals, 9 are known cases and 10 are
  new. These counts compared the distributions at the true documents' parameter values.
  Decision 11 defines family equivalence, a stricter relation: a removal can keep the numbers
  and change the family. The lists of injections and of null starts are therefore recomputed
  by decision 11 in subtask S2, from the true documents alone, and committed with each
  document's sha256 in `protocol.json` before the final draw. The counts found are entered in
  the log, and a difference from the counts above is reported to the owner.

## Decisions

### 1. What the learner reads

The start model (written document and interface) and an evidence set D: the executed steps
with privileged states (`pomdp.fit.Episode`; the input ADR T8, decision 1, permits) and, for
each attempt, the calls the explorer's gate offered in its pre-state and one flag: the backend
refused the call before any transition. The flag is the only thing taken from the backend's
result. Its status, failure class and detail text are not passed to the learner, and a test
checks that the learner's input has no field for them. A refused attempt is a record like any
other (the state read after the call, which is unchanged, and its observation); the flag
enters no likelihood and serves the readings of decision 8 only. No true model, no injection
identity. Every result is learning from simulator states.

### 2. The likelihood and the marginal likelihood

**Grammar.** The learner accepts a written document that passes rules G1 to G3 and refuses any
other with a typed error. A case's distribution is one label, or two different labels with one
named parameter θ.

**Probability of a record.** The records of D are each episode's initial state and each
executed step.

- Initial state: the product, over the entries of the hidden prior, of θ when the entry's
  literal holds and of 1 − θ when it does not; 0 when the state is outside the initial support.
- Step (s, a, s′, o): 0 when a is not an action of the model, s is a goal state or a is not
  applicable in s. Otherwise the product of one outcome factor and one factor per channel.
  - Outcome, on the first case that matches s. One label: 1 when it gives s′, else 0. Two
    labels with θ: θ when only the first gives s′, 1 − θ when only the second does, 0 when
    neither does, and 1 when both do. In that last case the outcome is **unidentified**: the
    record adds no trial, and the number of such records is reported.
  - Channel, on the first case that matches s′. One symbol: 1 when it is the recorded symbol,
    else 0. Two symbols with θ: θ, 1 − θ, or 0.
  The channels depend on s′ and a, not on the label, so the product is the exact joint.

So the probability of a record is 0 for every value of the parameters, and the record is
**contradicted** (the kinds are the fitter's), or it is a monomial: a product of powers of
θ_j and 1 − θ_j with coefficient 1.

A probability constant q, which G3 excludes, would multiply a record by q or 1 − q and would
not be integrated. No document of this phase holds one.

**Marginal likelihood.** Over the records not contradicted, let U_j and V_j be the summed
exponents of θ_j and 1 − θ_j (the fitter's successes and failures). Then

  ML(M; D) = Π_j B(a_j + U_j, b_j + V_j) / B(a_j, b_j) = Π_j (a_j)_U (b_j)_V / (a_j + b_j)_(U+V),

with (x)_n the rising factorial. It is an exact rational number, held as a `Fraction`; logs
are for reporting. A parameter without a trial contributes 1.

The integral is valid under four conditions, each met here: (i) given the parameters the
records are independent, because a step's probability depends on its recorded pre-state and
call only, and the explorer's choices do not depend on the parameters, so their factor is the
same for every model and cancels in every ratio; (ii) every record probability is a monomial
(above); (iii) the prior is a product of one Beta per named parameter, independence between
names being an assumption of this ADR; (iv) a name is one variable wherever it is written (an
outcome case, an observation case, the hidden prior, either label order), so its exponents
add.

**No noise model.** The records are the simulator's own states. A contradicted record is
counted and never given a number (project owner, 2026-12-22; the option not taken is a mixture
with an off-model rate). The historical scoring (`pomdp.repair.commit`, `penalty`, 1e-6) and
T10's and T11's results stay as they are.

### 3. The order between models, and equally predictive structures

**Weight.** W(M; D) = ML(M; D) · Π_e 1/A_e, the product over the atoms and effects e the
model holds that the start model does not, with A_e the number of well-typed candidates of
that kind for the skill of e. The prior is relative to the start model, which is the committed
model: an element of the start model costs nothing and its removal gains nothing. A new
parameter gets the prior Beta(1, 1) and no other cost.

**Order.** X is better than Y when X contradicts fewer records, or as many and
W(X) > c · W(Y), compared exactly. The factor c is 1 or 19 (decision 5). When the counts are
equal and the contradicted records differ, the two weights are over different records: this is
the order a floor ε on a contradicted record gives as ε goes to 0. It is a convention that
steers the search through contradicted models. Such a comparison is not a Bayes factor, is not
reported as one and enters no label (decision 7). A final model with contradicted records is
reported with their number and kinds.

**Equally predictive structures.** A model with fewer parameters does not in general have a
higher marginal likelihood. Three cases:

- *The same record probabilities* (evidence-equivalent, decision 6): the marginal likelihoods
  are equal exactly. Examples: an atom one side of which no record shows; a parameter without
  a trial; a test that is not effective. The evidence prefers neither.
- *Different record probabilities.* The comparison is the exact ratio of the two marginal
  likelihoods, evaluated for each candidate. Nothing is inferred from whether the counts look
  compatible. For a merge or a tie of two Bernoulli sides with (k1, n1) and (k0, n0) under
  Beta(1, 1), the ratio of the simpler model to the other is
  B(1+k1+k0, 1+n1+n0−k1−k0) / (B(1+k1, 1+n1−k1) · B(1+k0, 1+n0−k0)); it can be above, at or
  below 1, and it is 1 when a side has no trial. In the isolated comparison of one label with
  a Bernoulli case under a uniform prior, on n records that all show that label, the ratio is
  n + 1; with 0 < k < n the one-label model contradicts records. These ratios describe single
  comparisons. Whether a patch is applied is decided only by the complete order above:
  contradicted records, then the weight with its structure prior, then the factor c.
- *On exact equality nothing changes.* A patch is applied only when it is better in the order,
  so an addition without evidence is never made (it also pays A), and a removal without
  evidence is never made.

**Inherited unnecessary dependencies.** A written element of the start model that is not
effective (T12's `redundant`, `shadowed`, `contradictory`) changes no record probability: it
is kept and reported with T12's label, and it excludes no candidate (decision 4). The learner
has no cleanup pass: an original element changes only through a patch accepted in the order.
An effective one with one side unobserved is kept and labelled "not enough evidence". One
whose two Bernoulli sides the evaluated ratio favours as one parameter by more than the factor
c is removed by a merge or a tie. So a start model can keep elements that do nothing; they are
listed apart and enter no precision.

How the roadmap's points are treated: complexity of parameters, the marginal likelihood;
complexity of structure, the factor A; a simpler model, this decision; parameter sharing,
pooled exponents and both label orders; uncertainty, ratios of weights, with what they do not
mean in decision 7; proxies, re-scoring after each patch and classes; many hypotheses, the
factor A and the null starts of gate item 9; equivalent structures, decision 6.

### 4. Candidates

`pomdp/candidates.py` enumerates the well-typed atoms of a skill (each declared predicate over
the skill's parameters and the declared constants of the right type; `parameter = constant`;
no wildcard) and the patches the learner may propose, each a list of T12 operations: on an
outcome or observation node `split_case`, `narrow_case`, `widen_case`, `merge_cases`,
`remove_case`, `set_distribution` (each declared label; each pair of labels with an existing
or a new parameter), with `add_parameter` or `remove_parameter` in the same patch when a
parameter becomes used or unused; on a skill `add_effect`, `remove_effect`,
`remove_precondition`. Not proposed: `add_precondition` (decision 8); a patch after which a
case or a test is inactive (contradictory, shadowed, not effective) that was not inactive
before it, so that inactive elements the start model already holds exclude no candidate;
`add_outcome`, `remove_outcome`, `move_case`, `set_nominal_outcome`, `set_hidden_prior`,
`declare_dependency`, `replace_skill`. No domain word is in the code. Options considered: this
fixed list; arbitrary sequences (unbounded); the lister of `tests/t12_corpus.py` (test code,
ill-typed candidates). Basis: ADR T12, decision 7.

### 5. Search

Greedy. At each sweep every candidate is scored on D. Among those better than the current
model in the order of decision 3, the one with the fewest contradicted records, then the
largest weight, is applied and committed in a T12 lineage with a stamp naming the learner, the
evidence set and the two weights. An exact tie goes to the smallest canonical JSON of the
patch, and the run records whether the tied candidates are evidence-equivalent (a class) or
equal by coincidence. The search ends when no candidate is better, or after 12 patches (such
a run is reported). The factor c of the order is 1 or 19, chosen once on validation data.
Options considered: greedy; a two-patch lookahead (no shown need).

### 6. Indistinguishable on an evidence set

**Definition.** Two models are *evidence-equivalent on D* when they contradict the same
records and there is a one-to-one matching of their parameters that have a trial on D, each
pair matched the same way round or reversed (θ with 1 − θ, and Beta(a, b) with Beta(b, a)),
under which every record of D has the same probability as a function of the parameters.

**Exact criterion.** For a parameter with a trial, its *signature* is its prior and the map
from each distinct record to the exponent pair (u, v). Reversing a parameter swaps u with v
and a with b. Two models are evidence-equivalent exactly when they contradict the same records
and their multisets of signatures are equal once each signature is written the way round that
is smaller in a fixed order. Justification: each record probability is a monomial with
coefficient 1 (decision 2), and two such monomials over distinct variables are equal as
functions only when their exponents are equal; so equal probabilities under a matching are
equal exponent pairs record by record, which are equal signatures. Sharing is in the signature
(it spans every site of the name); a reversed pair of labels is the reversed signature; a
constant cannot occur (G3).

**What the claim covers.** Only (i) the records of D: two evidence-equivalent models can
differ in a state no record visits; (ii) the candidates of one sweep: a structure that needs
two patches is not compared; (iii) the grammar of decision 2. Evidence-equivalence implies
an equal marginal likelihood; the weights can still differ by the structure prior. The
converse is false: an equal marginal likelihood with different signatures is a coincidence
and is reported as a tie, not as a class.

**Class.** The class of a candidate is the candidates of the sweep whose results are
evidence-equivalent to its result; the class of a dependency is the dependencies they write.

### 7. The evidence report

For the final model M and D the report labels every candidate element: a dependency (an
outcome or observation node and a well-typed atom, the sign ignored) and an effect (a skill,
an outcome, a sign and a literal).

**Two explanations.** For an element x, E1 is M when it holds x, with the candidates of
decision 4 whose result holds x and no other new element. E0 is M when it does not hold x,
with the candidates whose result does not hold x and has no new element: the removal of x and
the patches that change only a distribution. X1 and X0 are the best of each in the search's
order (fewest contradicted records, then the largest marginal likelihood, then canonical
JSON). So a dependency is compared with the best eligible explanation without it, which may
change a distribution and adds no parent. What a change of distribution alone explains is
reported on its case as "distribution change" and is never the label of a dependency.

**Coverage.** The records concerned are the informative records that reach the cases x
separates; a record with an unidentified outcome is not informative. A dependency has two
sides: the records where the atom holds and those where it does not. An effect has one: the
records whose case can give its outcome. When a side has no record the label is "not enough
evidence", whatever the ratio. No label comes from a prior alone.

**Labels,** with coverage on every side:

- X1 contradicts fewer records than X0: **supported**, stated as a count of records. No ratio
  is given.
- X1 contradicts more records than X0: **contradicted**, stated the same way.
- Both contradict the same records: R = ML(X1) / ML(X0), a ratio of the marginal likelihoods
  of two models over the same records. **Supported** when R ≥ 19 · A (A as in decision 3; 1
  for an element of the start model); **contradicted** when R ≤ 1/19; otherwise **not enough
  evidence**, with the number of records on each side.
- Both contradict as many records, but not the same ones: **not enough evidence**, marked
  "different contradicted records". A ratio of likelihoods over different records is not a
  Bayes factor, and none is read.
- **Not distinguishable**: supported, and its class (decision 6) holds another element. The
  class is listed whole and no member is named as found.

The structure prior can only make "supported" harder; it produces no label. The report is for
one evidence set and one exploration policy, and gives per skill the contexts that have
records.

**What 19 means.** It is a convention for the wording of the report: a ratio of marginal
likelihoods under the declared Beta priors, a uniform prior for a new parameter and this
candidate set. It is not a confidence level, a p-value or an error rate, and it promises no
frequency of being right. How often each label is right is measured by gate item 8.

### 8. Applicability

The learner never proposes `add_precondition` (project owner, 2026-12-22). A refusal it finds
is written as an outcome case. It may propose `remove_precondition` when executed records
contradict a written precondition. For a precondition atom the report gives one reading:

| Reading | Condition on D |
|---|---|
| never reached | no visited state has the atom false for that call |
| withheld by the explorer's gate | such states were visited and the gate never offered the call there |
| offered, not attempted | the gate offered the call there and the explorer never chose it |
| no refusal in n attempts | attempted n times there and never refused; with the exact one-sided 95% upper bound for the refusal probability, 1 − 0.05^(1/n) |
| refused in k of n attempts | 0 < k < n; with the exact 95% interval for the refusal probability |
| refused in n of n attempts | with n and the exact one-sided 95% lower bound for the refusal probability, 0.05^(1/n) (0.847 at n = 18, 0.950 at n = 59) |
| not distinguishable | candidates of one class (decision 6) |

"Refused" is the flag of decision 1. In the first three readings nothing was attempted, so
the evidence cannot tell a precondition from a refusal and says so. "Refused in n of n" is a
count. Whether the search then writes a one-label refusal case is decided by the complete
order of decision 3. If it does, that is a modelling choice, not evidence that the mechanism
is deterministic: a refusal probability of 0.99 gives 18 of 18 in 83% of samples. Assumptions:
attempts in one context are independent with one refusal probability (the model's own
assumption given the privileged state and the call); a context is what the candidate atoms
can express; nothing is said about a state without records. Promoting a refusal to a
precondition is left to T15.

### 9. Controlled exploration

A harness under `tests/` calls the environment adapter directly (`execute_skill`) and chooses
uniformly among the ground calls that `pomdp.bundle.derived_applicable` of the start model
allows (project owner, 2026-12-22). It records every attempt, also one the backend refuses
before a transition, with the offered calls and the flag of decision 1. It reads no true
model and changes nothing in `runtime/`. It is outside the executive loop; its rows are
reported, not gated.

### 10. Injections by rule

From a true document, every removal of one written dependency: R1, every occurrence of one
atom on one outcome or observation node (a case left without atoms is removed, and a parameter
left unused); R2, one precondition; R3, one effect. A removal is kept when the document is
valid, and is listed as meaning-preserving when it is family-equivalent to the true document
(decision 11). The known cases (J1, J2, W1 to W9, P1, P2 and the wedge mechanism) are
regression rows and enter no gated number. Basis: roadmap, T13.

### 11. What is compared with the truth

Four relations, computed by the evaluation's own code and never merged:

- **Exact written structure.** The written elements of a document: a node with an unsigned
  atom; a skill, outcome, sign and literal for an effect. A target is *written back* when the
  final document holds the removed element itself.
- **Family equivalence,** in a narrow sense. Two documents are family-equivalent when there is
  a one-to-one matching of the parameters that occur in an entry, each pair the same way round
  or reversed (θ with 1 − θ), under which the initial distribution is the same and, for every
  reachable state of the true model and every ground action, applicability is equal and the
  joint of next state and observation is the same function of the parameters in every entry
  of the full table: an entry that is zero in one document is zero in the other. No other
  reparametrization is admitted: two documents that define the same set of distributions in
  another way are reported as not family-equivalent. It is decided exactly by signatures over
  the entries (decision 6). Fitted numbers play no part.
- **Prior equivalence** is a separate statement: family-equivalent, and matched parameters
  have the same Beta prior (a and b exchanged for a reversed pair). Gate items 6 and 9 use
  family equivalence of the transition, observation and initial families; prior equivalence
  is reported beside them.
- **Numerical equality** of a fitted model with the true numbers is not expected at any finite
  sample and is no criterion. The estimation error (the largest difference between a fitted
  posterior mean and its matched true value) is reported for family-equivalent runs.
- **Predictive accuracy**: the held-out log-likelihood.

A target is *identifiable on a run's evidence* when no other candidate element of the same
kind on the same node, put in its place in the true document, gives a model evidence-equivalent
to the true one on that evidence. Otherwise those elements are its class.

### 12. Two changes outside the phase's new files (each a separate decision)

- `tests/t12_corpus.py`: `generated_document` accepts an index above 11 with an empty design
  row; the twelve pinned documents and every seed are unchanged. Alternative: a second
  generator of about 350 lines.
- `pomdp/__init__.py`: three lines in the module list of the docstring; no name re-exported.
  Alternative: no change, and the list omits the three modules.

## Scope

| Path | New or changed | Envelope line | Why |
|---|---|---|---|
| `pomdp/score.py`, `pomdp/candidates.py`, `pomdp/learn.py` | new | 1 | decisions 2 to 8 |
| `tests/t13_data.py`, `tests/t13_injections.py`, `tests/t13_eval.py`, `tests/t13_runs.py`, `tests/test_t13_*.py` | new | 2 | data, the rule, the evaluation, the runs |
| `docs/thesis/results/t13/` (`development.json`, `validation.json`, `protocol.json`, `final_wedge.json`, `final_generated.json`, `applicability.json`) | new | 3 | results |
| `tests/t12_corpus.py` | changed, additive | 4 | decision 12 |
| `pomdp/__init__.py` | changed, docstring | 4 | decision 12 |

Not changed: `runtime/`, `shared/`, `app/`, `kit/`, `maaos/`, `domains/`, `julia/`,
`functional_layer/`, every other `pomdp/` module, every other file of an earlier phase, every
stored result. No LLM call, no Julia, no new dependency, no policy solved, no return reported,
no new outcome or variable, no learning from observations.

## Gate G-L

Fixed when this ADR is accepted. Set A is the R1 and R3 removals of Wedge's true document that
are not family-equivalent to it and are not known cases (10 by the count of the Context, to be
reconciled as stated there); its null starts are the true document and every removal that is
family-equivalent to it. Set B is the generated models, by the same rule. Known cases are in
no item.

| # | Item | Claim | Data set | Measure and threshold | Source or own | Forecast |
|---|---|---|---|---|---|---|
| 1 | The score is decision 2's | score correctness | generated (G0 to G3, Jam, Wedge; sampled records) | equal as a rational to a slow computation from `fit_parameters` counts on every sampled candidate; a document outside the grammar and a record of another interface refused with a typed error: all | own | met |
| 2 | Candidates obey the schema | schema constraints | the same | every candidate accepted by `pomdp.patch.apply`; atoms equal a brute-force list; none inactive, none `add_precondition`: all | source, sec. 7 | met |
| 3 | The class criterion is exact | identifiability | the same; models with at most four parameters that have a trial | on every sampled pair it agrees with an exhaustive check: record probabilities expanded as polynomials with rational coefficients, every matching and reversal tried. No numerical setting serves as proof: all | own | met |
| 4 | Standing gates | V1 byte identity | repository | `gates.sh` passes; T13's default tests take at most 120 s | own | met |
| 5a | Identifiable targets are written back | structural recovery, exact | runs of A and of B whose target is identifiable on their evidence | exact recall ≥ 0.80 (the removed element is written back); exact precision ≥ 0.90 (written-back targets over all elements added) | source, sec. 15.3 | A: met for the six effects, not known for the four corridor atoms; B: not known |
| 5b | A class is reported as a class | class-aware recovery | runs of A and of B whose target is not identifiable | in ≥ 0.80 the final document writes a member of the target's class and the report lists a class holding the target as "not distinguishable" | own | not known |
| 6 | The learned structure is the true family | family equivalence | all runs of A and of B | family-equivalent to the true document in ≥ 0.80 of the runs | own | not known |
| 7 | The learned model predicts no worse | predictive accuracy | test episodes of A and B | no worse than the start model in ≥ 0.95 of the runs: fewer contradicted test records, then a held-out log-likelihood at least as high | source, sec. 15.3 | met |
| 8 | The labels are right as often as stated here | evidence coverage | the runs of items 5 and 9: new injections and null starts, no known case | of the labels "supported" and "not distinguishable", ≥ 0.95 name a dependency of the true document or a class holding one; of the labels "contradicted", ≥ 0.95 name a dependency the true document does not write | own (class I) | not known |
| 9 | No false structural change | false discovery | null starts of A and of B, at 100 and at 500 episodes | the final structure is not family-equivalent to the true document in ≤ 0.05 of the runs | own | not known |
| 10 | No claim about what was never tried | applicability | set C on the A streams (true-twin gate) | in every run the removed precondition reads "never reached" or "withheld", and no accepted patch names it | own | met |

5a and 5b are reported in separate rows and never added. A run counted in 5b is worded "class
recovered, member not identified". Exact precision and recall over all runs are reported
beside them.

**How an item is computed and judged.**

- *Unit.* On A the independent unit is the training stream (20). A stream gives one training
  set per size, each a prefix of the next, and is shared by every injection, so sizes and
  injections within a stream are correlated. On B the unit is the generated model (40), with
  all its injections and seeds.
- *Estimate.* The ratio of sums over units: every run counts once.
- *Interval.* 95% percentile bootstrap over whole units, 10,000 resamples, seed 13. When the
  bootstrap is degenerate (no unit, or every unit, has an affected run) the report gives in
  its place the exact one-sided 95% binomial bound on the share of units with an affected run,
  labelled with its unit: 0 of 20 streams bounds the share of affected streams at 0.139, and
  0 of 40 models the share of affected models at 0.072. That is not a bound on the pooled rate
  per run, and none is claimed.
- *Verdict.* Always on the point estimate. The interval or the bound is printed beside it and
  changes no verdict. When the interval holds the threshold the verdict carries the words
  "not separated from the threshold".
- *Sets.* Items 5 to 9 are met when they are met on A and on B; item 10 is read on C. A's ten
  injections are a fixed list (two mirror pairs of corridor atoms and six effects) on one
  domain: A's result is about them. B's result is over models of one generator.
- *Sizes.* Items 5 to 8 are read at 100 training episodes; items 9 and 10 at 100 and at 500,
  each size its own clause. Other sizes are reported.
- *No case.* A ratio with denominator 0 is reported as "no case" and is neither met nor
  missed. An item all of whose clauses have no case is not met.
- *Count.* Nine statistical clauses on A, nine on B and two on C (5a recall, 5a precision, 5b,
  6, 7, 8 twice, 9 twice; 10 twice), with no correction for their number. The intervals show
  which are close.

Reported, not gated: the recovery curves against the training size for every arm (the sample
efficiency of sec. 15.3); every arm with paired intervals; the gap to the oracle; the
estimation error; item 6 apart for identifiable and for not identifiable targets; true
elements a run removed; the known cases, W4 by name; set C under the start-model gate beside
what the backend does; null runs with any accepted patch; inherited elements that do nothing; ties
by coincidence; runs that reached 12 patches; wall time. Planning performance is not claimed.

## Data, arms and budgets

**Sets.** Training sizes on A: 5, 10, 20, 50, 100, 200, 500 episodes. On B: 20, 100, 500.

| Set | Content | Seeds |
|---|---|---|
| Development | both door domains on the stored streams 0 to 19; the known cases; every rule injection; G0 to G11; direct exploration at base 8,000,000 | free use; nothing from it is reported as evidence |
| Validation | Jam: the 16 meaning-changing R1 and R3 injections and the true model, 10 streams, the first 100 episodes of each. G100 to G119, 5 training seeds each, 100 episodes | backend base 2,000,000, planner seed +1,000,000 (T8's collector, unchanged) |
| Final A | Wedge: the 19 meaning-changing R1 and R3 injections (10 new, gated; 9 known, regression) and three null starts (the true model and the two meaning-preserving removals); training streams 0 to 19, test streams 20 to 29, 500 episodes each | backend base 4,000,000 |
| Final B | G200 to G239: their meaning-changing R1 and R3 injections and the true model; 10 training seeds a model; 500 test episodes a model; episodes of at most 30 steps under the start model's gate | `sha256("t13|<set>|G<i>|<purpose>|<k>")`, first 8 bytes |
| Final C | Wedge: the 9 meaning-changing R2 injections: the A streams at 100 and 500 episodes; the direct explorer, 10 streams of 200 episodes of at most 50 attempts, at 20, 100 and 200 | backend base 6,000,000, explorer seed +1,000,000 |

No earlier phase used a seed of these ranges. The final sets are drawn once, after the freeze
commit, and evaluated once. A is fresh in its seeds and not in its scenarios: development
uses the same injections on the stored streams, and eight of A's ten have a twin on Jam. B is
fresh in both.

**Validation's one purpose:** the factor c. The value with the higher F1 of exact precision
and recall over all validation runs; 19 when they are within 0.01 or when neither is defined.

**Arms.** Same training evidence, same candidates, same 12-patch limit, same tie order.

| Arm | Selection score | Contradicted records | A patch is applied when | Privileged input |
|---|---|---|---|---|
| start | none (the injected model) | | | none |
| learner | the weight of decision 3; parameters integrated, no point estimate | counted first | better in the order of decision 3 | none |
| learner, BIC | `pomdp.structure.selection_score` (T11's, unchanged): ln L − ½ k ln n, with ln L at the maximum-likelihood values k_j/n_j (0 ln 0 = 0; a parameter without a trial adds 0), k the declared parameters, n the training steps not contradicted (no penalty when n ≤ 1) | counted first | fewer contradicted, or as many and a higher score | none |
| learner, likelihood only | ln L at the maximum-likelihood values | counted first | the same | none |
| oracle | none (the true document); an upper bound | | | the true document |
| tabular | none (`pomdp.tabular.tabular_tables`, unchanged: raw frequencies, no prior; an unvisited state and call stays in place; an unseen pair gets a uniform observation row) | a test record its tables give probability 0 is counted | | from the tables compiled from the true model: the state, action and observation lists, the terminal states, the discount, the no-op rows (the true rejected calls and goal rows) with their rewards, the observation rows of the no-op states; from the problem: the reward rule. Its probabilities of executed rows are not read |

For the held-out measure every structure (start, the three searches, the oracle) is fitted the
same way, by `pomdp.fit.fit_parameters` (posterior mean) on the same training evidence. A
posterior mean under a Beta prior is never 0 or 1, so a zero probability on a test record
comes from structure and never from an estimate. The tabular baseline's held-out probability
of a record is the product of its transition and observation entries, computed by the
evaluation. The two floating-point arms compare scores rounded to 6 decimals (T11's rounding);
equal rounded scores are a tie and go to the smallest canonical JSON. For R1 and R3 the gate
of T8's collector equals the start model's preconditions, so no arm has a privileged gate. The
tabular baseline is a reference with privileged structure: it is reported for item 7's measure
and gated nowhere. Any arm may come out best. The evaluation (`tests/t13_eval.py`) reads the
true model and calls no verdict of the learner.

**Budgets and the benchmark.**

- *Budgets.* A sweep is the complete enumeration of decision 4: no sampling, no pruning by
  score, no time limit. Its size is a function of the document and is recorded. A run has at
  most 12 accepted patches, so at most 13 sweeps. Nothing in the algorithm reads a clock.
- *Runs.* Validation: 340 on Jam and about 1,350 on generated models. Final A: 22 starts ×
  20 streams × 7 sizes × 3 searches = 9,240. Final B: about 24,000 (40 models × 10 seeds ×
  3 sizes × 3 searches × the starts the rule gives, written in the protocol). Final C: 630.
- *Estimate at planning, not measured:* about 10^5 candidates a sweep on Wedge, seconds a run,
  under 12 hours of one core a pass.
- *Benchmark, as early as practical, on development data only.* After S1: candidates per
  sweep and seconds per scored candidate on both door domains and on G0 to G11. After S3:
  sweeps and seconds per run at 100 and 500 episodes, and from the run counts the projected
  cost of the validation and final runs. The projection counts three passes: the run and the
  two independent regenerations. It is written to `development.json` and to the log and
  replaces the estimate.
- *Reuse.* Statistics per skill body and evidence set may be shared among start models, arms
  and nested sizes, and runs may execute in parallel processes. A test shows that a run gives
  the same lineage with and without reuse, and the result files do not depend on the order.
- *If the projection exceeds 24 hours of one core a pass (72 for the three passes),* before
  the freeze and in this order: the two baseline searches run on A at 20, 100 and 500 only;
  then B uses 5 training seeds a model. The gated sizes, A's streams and B's models do not
  change. No other reduction is applied: if these two are not enough, the phase stops before
  the freeze and the owner decides.

**Order.** Development, the benchmark and the freeze commit (code, options, thresholds); the
validation run and the commit of `protocol.json` (the factor, every injection with its
document sha256, seeds, sizes, arms); the final draw; the evaluation; the regeneration check
twice; the audit of the numbers. A run that raises is an implementation defect: it stops and
stays in the record, and a corrected run is the owner's decision under an amendment.

## Limits and debt

- Privileged states throughout. Two door domains of one family and one generator of small
  models. Single removed dependencies in an otherwise true model.
- Evidence-equivalence is a statement about the training records and the candidates of one
  sweep, not about the models.
- The labels are comparisons under stated priors, not guarantees.
- The search is greedy: a dependency that needs two patches neither of which helps alone is
  reported as a miss.
- With equal counts of contradicted records over different records, the order compares
  weights of different records (decision 3).
- No return is measured.
- DEBT-T13-OUT-OF-LOOP: the controlled exploration bypasses the executive. Cleanup: T15, with
  the adapter for a derived twin.
- DEBT-T13-NO-NOISE-MODEL: exact records are assumed. Cleanup: T17 defines a noise model
  before any learning from observations.

## Acceptance

The project owner accepted this ADR on 2026-12-22 and authorized the implementation of T13
inside its Scope. The decisions of the owner are stated in the running record
(`docs/thesis/THESIS_IMPLEMENTATION.md`, "Owner decisions (2026-12-22, T13 planning
session)"). The acceptance came with seven clarifications, resolved in the text above:

1. Evidence labels: a dependency against the best explanation without it, coverage on every
   side, contradicted records first, no ratio over different records (decision 7; decision 3,
   "Order").
2. Family equivalence in the narrow sense, over the full table with its zero entries; prior
   equivalence apart; the lists of injections and of null starts recomputed under that
   definition before the protocol is committed (decision 11; Context; Gate, first paragraph).
3. Refused attempts recorded with one flag and no failure class; six readings of
   applicability (decisions 1, 8 and 9).
4. Ratios are evaluated, never inferred; a patch is applied by the complete order alone
   (decision 3).
5. The benchmark as early as practical, three passes in the projection, only the two
   registered reductions, and a stop for the owner when they are not enough ("Budgets and the
   benchmark").
6. Inactive elements of the start model exclude no candidate and are kept unless an accepted
   patch changes them (decisions 3 and 4).
7. A bound from a degenerate bootstrap is labelled with its unit and is no bound on the pooled
   rate; every verdict is on the point estimate ("How an item is computed and judged").

The thresholds of gate G-L, the four planning decisions and the Scope are as proposed.

## Amendment 1 (2026-12-22): the lists reconciled with decision 11

Made in subtask S2, from the true documents alone, before any validation or final document or
episode was drawn. It carries out the reconciliation of the Context and of clarification 2. No
threshold, item, arm or budget rule changes.

1. **Counts by family equivalence** (changing / preserving):

   | Model | R1 | R2 | R3 |
   |---|---|---|---|
   | Wedge | 11/2 | 10/2 (Context: 9/3) | 8/0 |
   | Jam | 10/2 | 9/1 (Context: 8/2) | 6/0 |
   | G0 to G11 | 45/0 | 22/4 (Context: 19/7) | 49/1 |

   Every difference is a removed static precondition. It newly allows only calls that are no
   action of the true model, so the comparison at the true model's own actions did not see it.
   "Every ground action" of decision 11 is every well-typed call.
2. **Set A** is unchanged: 19 changing R1 and R3 removals, 9 known, 10 new. A removal is known
   when its document is a known case's document, or when it removes an outcome dependency that
   the wedge-mechanism control removes or changes. Four of the ten new rows remove an element
   that a known case removes together with others (`agent = A` and `at(B, handle_left)` with W3;
   the two effects on `wedged` with the mechanism). The results mark these rows and give the
   gated numbers also without them, as a reported reading.
3. **Set C** has the 10 changing R2 removals, not 9: 700 runs, not 630.
4. **Null starts** come from R1 and R3 only, as the Data table counts them: on A the true
   document and two removals; on B, for each model, the true document and its
   meaning-preserving R1 and R3 removals.
5. **The generated models' true parameter values** were not fixed by the ADR: each is drawn
   independently and uniformly from 2/20, 3/20, ..., 18/20, with the seed purpose `values`.
   `<set>` in the seed text is `development`, `validation` or `final_b`. G12 to G39 are used as
   development models beside G0 to G11.

## Amendment 2 (2026-12-22): readings fixed before the freeze

Committed with the frozen code, before any validation or final data was drawn. They settle points
the text left open. No threshold, data set, arm or search rule changes.

1. **The two explanations of an element the model holds** (decision 7). M without x is the best
   result of one patch that removes x. X0 is the best of that model and its patches that change
   only a distribution on the node of x; X1 is the best of M, its patches of the same kind there,
   and the candidates that add exactly x to the model without it. When no single patch removes x
   the label is "not enough evidence", with that reason.
2. **Coverage.** A record concerns a dependency when flipping only x changes the distribution
   that X1's decision list selects for it.
3. **The class of an element** (decisions 6 and 7): x with every element written by a candidate
   that is evidence-equivalent to X1, or to M when M holds x, over the sweeps of every model that
   lacks x and is one patch away. An atom the node already tests elsewhere counts as written.
   One kind of twin stays unseen, because no single patch writes it: x alone in a case that has a
   conditional case after it.
4. **The node of an effect** is the skill's outcome list, in the learner's classes and in the
   evaluation's test of identifiability (decision 11). An effect that could stand on another
   outcome with the same evidence is therefore not identifiable. On set A this holds for
   `CooperateOpen +open(door)`.
5. **Gate item 10** counts the 8 removals of set C that are not known cases (decision 10); all 10
   are printed beside them. "Names it" means an operation on that precondition, or the literal as
   an atom on the skill's outcome node.
6. **Applicability** (decision 8) reads the states in which the gate was consulted.
7. **`development.json`** holds counts and no seconds, so that it regenerates byte for byte. The
   projected cost is in the log of the running record, not in the file as "Budgets and the
   benchmark" says.

## Acceptance of the phase as delivered (project owner, 2026-12-23)

The project owner accepted phase T13 as delivered on 2026-12-23, with Amendments 1 and 2. This
is the implementation acceptance. It changes no verdict and is not the merge. The running record
carries the same decisions (`docs/thesis/THESIS_IMPLEMENTATION.md`, "Owner decisions
(2026-12-23, acceptance of T13 as delivered)").

| # | Subject | Decision |
|---|---|---|
| 1 | The phase | Accepted as delivered, with Amendments 1 and 2 |
| 2 | The six deviations | Accepted as documented in the running record ("Phase T13 — done 2026-12-22", "Deviations for the owner to confirm", points 1 to 6) |
| 3 | The limits recorded by the integrity check | Accepted as recorded in the running record ("Integrity check before the merge (2026-12-23)", points 1 to 4) |
| 4 | The verdict of gate G-L | Not met, and it stays not met: items 5b, 6 and 9 are missed. The original thresholds, protocols, experimental results and verdicts are preserved as committed |
| 5 | A cost for sharing a parameter | Not introduced into T13. The registered order of decision 3 stands, as decided before the freeze |
| 6 | Carried forward | A cost for sharing a parameter, as a research hypothesis for a separately registered experiment: a new gate with a new name, registered before its run, on data not seen in T13 (`research-integrity.md`, rule 8). No phase is assigned to it by this decision |
| 7 | Reopening T13 | The implementation is not reopened |
| 8 | The next phase | T14 is not started |

## Amendment 3 (2026-12-24): the verified path to the gate, after the independent audit

Authorized by the project owner on 2026-12-24, with the acceptance of the independent repository
audit (running record, "Owner decisions (2026-12-24, acceptance of the independent audit)"). It is
a recorded correction to a delivered phase under the phase's own gate. It adds two files. It
changes no frozen module, no protocol, no stored result, no threshold, no data set and no verdict:
gate G-L is not met, and items 5b, 6 and 9 stay missed.

**The weakness (audit finding D1-01; no recorded number is affected).** Gate G-L was read from
strings stored in the result files. `tests.t13_eval.judge` collects the stored `verdict` of each
clause and `tests.t13_runs.gate` returns that. The one default check summed the numerators and
denominators of items 5a, 5b, 6, 7 and 9 again from the stored facts. It read no verdict, no
threshold, no interval, not item 8 and not the raw rows of item 10. No sha256 of a T13 result file
was pinned. With the stored verdicts of the three missed items rewritten as "met", the gate read
met and the default tests passed. What protected the published verdicts was the Git history and
the frozen path `docs/thesis/results/`, not a check of content. T14 has a verified path since its
Amendment 6; T13 had none.

**The verified path.** `tests/t13_integrity.py` imports the standard library only, so that the gate
is computed by code that is independent of `tests/t13_eval.py`. The gate is read through it from
now on:

    python -B -m tests.t13_integrity

`tests.t13_runs --gate` reads the stored blocks as they are and stays for the replay of the frozen
protocol. The verified path compares the sha256 of the bytes of the six result files with the
committed ones (`development.json` at `4d1aaa3`, `validation.json` at `b57b6f6`, `protocol.json`
at `6fcb384`, the three evaluated files at `8bcd308`), the protocol with the clauses of "Gate G-L"
above, which the module holds as its own constants, and the records with the protocol's design.
It then computes every clause of items 5a to 10 again from the raw rows and the stored facts, and
the items from those clauses, never from a stored verdict. The first difference is refused with
the check, the file, the record and both values. The checks are listed in the module's docstring;
what they compared on the published files is in the running record.

**What it does not prove.** It replays no run and opens neither a true model nor a test episode.
The facts of a run that need the truth or the test episodes (written back, the class, the family
flag, the held-out measures, the labels) and the blocks beside the gate are protected by the
published sha256 alone, when they are changed the same way in every place that holds them. That
the facts follow from the truth and the runs from the code is shown by the regeneration
(`MAAOS_T13_FULL=1`), not here. The module's docstring has the list.

**The checkout (added 2026-12-24, a condition of the owner's acceptance).** The sha256 are of the
bytes as committed, which have LF line endings. The strict verification needs a checkout that
does not convert them. The check is not relaxed for a converted checkout, and a change for
Windows is deferred (running record, DEBT-AUDIT-LF-CHECKOUT).

**Added to the Scope**

| Path | New or changed | Envelope line | Why |
|---|---|---|---|
| `tests/t13_integrity.py` | new | 2 | the verified path |
| `tests/test_t13_integrity.py` | new | 2 | its tests: the published files, the audit's cases, corrupted verdicts and inconsistent records, generated cases against the frozen clause |

Not changed: `pomdp/score.py`, `pomdp/candidates.py`, `pomdp/learn.py`, the four harness modules
`tests/t13_*.py` that the protocol hashes, the existing `tests/test_t13_*.py`, `protocol.json` and
every file under `docs/thesis/results/`. The alternative that adds no file, a longer
`test_the_gate_is_the_facts` in `tests/test_t13_results.py`, was not taken: it would leave the
gate computed by the code under check, and it would change a test of the delivered phase.

**Gate item 4** (T13's default tests take at most 120 s) was judged at delivery and stays as
judged. The new module's default tests count toward the same limit from now on; the measured time
is in the running record, section "Independent repository audit: corrections (2026-12-24)".
