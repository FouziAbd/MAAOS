# ADR-T10 — Model repair: the LLM proposes a typed patch, held-out data decides

- Status: Proposed (accepted when the T10 pull request is merged)
- Date: 2026-12-18
- Scope: thesis phase T10, gate G2 (`docs/thesis/THESIS_IMPLEMENTATION.md`). Covered by the
  "Thesis exception" (b) in `.claude/rules/v1-scope.md`, whose `pomdp/` list the project owner
  extended on 2026-12-18 to name the repair core.

## Context

T9 gave the LLM a **complete** description of CoopGrid-Wedge-PO: 11 of 20 written structures
agree with 10,000 exploration episodes, and each of them, fitted on 100 episodes, performs like
the hand-written structure. Thesis claim 2 is about an **incomplete** description: a mechanism
is left out, the written model is wrong, and typed evidence lets the LLM repair it more
reliably than a free-text failure log or no repair.

Decisions that already bind this phase:

- **LLM proposes, statistics decides** (`docs/thesis/HANDOFF.md`, decision 6): repairs are typed
  patches, provisional until held-out data accepts them, with rollback. The DSPy module is
  named `ModelHypothesisGenerator`.
- **The alarm rings during the task; the repair happens in a controlled phase** (owner,
  2026-12-17). The alarm is measured in the test harness with no runtime change. If it misses
  its threshold, T10 reports offline repair only and the alarm as a limit.
- **The fitter counts from the simulator's true state** (owner, 2026-12-14), so the hidden facts
  stay named in the interface.
- T9's pipeline, prompt (hash `d30a5c608ff8` on the complete wedge description), options and
  gated model `gemma4:31b-cloud` are used unchanged to write the start models.
- Owner decisions of the T10 planning session (2026-12-18) are in the running record: the whole
  wedge is omitted; three evidence arms with the gate on typed against the public log; start
  models written by the LLM, plus one fixed wrong model as a reported control.

## Decisions

### 1. The incomplete descriptions

- **Test domain, CoopGrid-Wedge-PO**: `docs/thesis/results/t10/stimuli/description_wedge_incomplete.md`.
  It is T9's description without the wedge: a pull on a jammed door "never opens it" (the text
  does not say what else happens), one shake probability, no sentence about a wedge, four
  unknown probabilities. Nothing false is stated; a mechanism is missing.
- **Development domain, CoopGrid-Jam-PO r2**: `description_jam_r2_incomplete.md`. It leaves out
  that a shake can free the jam: the shake only gives a rattle. Three unknown probabilities.
- **The interface is unchanged** (`pomdp.generation.interface_of`). On the test domain it still
  declares the hidden predicate `wedged`, which the description never mentions. This is a
  limit (section "Limits").

### 2. Start models

- **LLM-written (gated).** `pomdp.generation.generate` with T9's instructions, example,
  options and one feedback round, on the incomplete description: samples 1-20 per model. A
  usable sample is a start model, whatever the data says about it.
- **Fixed wrong model (reported control).** The hand-written structure as the incomplete
  description states it: `CooperateOpen` has no `wedge` outcome, `ClearJam` has one jammed case
  and deletes only `jammed`, and there are four parameters. It is repaired 20 times per arm
  (samples 1-20). T9's stand-in "a pull never wedges" is not used: it keeps the fifth parameter
  and the split shake, which the incomplete description does not contain.

### 3. The typed patch

A patch is a JSON object `{"diagnosis": [text, ...], "patch": [operation, ...]}`. The
operations form a closed list over the canonical document:

| Operation | Fields | Meaning |
|---|---|---|
| `replace_skill` | `skill`, `body` | Replaces the written fields of one skill (`preconditions`, `negative_preconditions`, `outcomes` or `effects`, `outcome_label`, `outcome_cases`, `observation_cases`) with those of `body`. A written field that `body` does not give is removed. |
| `add_parameter` | `name`, `prior` | Adds a named parameter with a Beta prior. |
| `remove_parameter` | `name` | Removes a parameter. |
| `set_hidden_prior` | `hidden_prior` | Replaces the problem's `hidden_prior`. |

- A patch cannot name an interface field: the operations have no way to express it, and the
  interface check runs on the patched document anyway.
- A patch cannot set a number: the generation rules G1-G3 of ADR T9 hold for the patched
  document (no parameter value, weak Beta priors, every probability names a parameter).
- An empty `patch` is allowed and means "no structural change"; the round is spent.
- The design document proposed RFC 6902 JSON Patch. It was not taken: its paths index into
  arrays by position, and a wrong index silently edits another case. A whole-skill replacement
  is the smallest unit the IR validates on its own terms.
- **Validation.** `apply_patch(document, patch)` returns the patched canonical document or a
  list of problems (unknown operation, unknown skill, a field outside the written ones, a
  duplicate or missing parameter). The patched document then goes through
  `pomdp.generation.check_document` and `accept`, as a generated one does. A patch with
  problems gets **one** revise with the problems text, as in T9.

### 4. The evidence, three arms

Evidence comes from the fit of the current model on the **evidence episodes** (decision 6).
It has two kinds. A round uses the first kind while the fit leaves an unexplained transition,
and the second kind otherwise.

**Kind 1, impossible steps.** The fitter's unexplained transitions are grouped by condition = (skill name, reason kind). At
most 5 conditions, the most frequent first; at most 5 examples per condition, the first in
episode order; each condition carries its total count.

- **typed**: per example a JSON record: the call with its arguments, the true pre-state and
  post-state as literal lists (hidden literals included), the recorded observation, the reason
  kind (`not_applicable`, `no_outcome`, `no_observation`, `initial_state`, `unknown_action`,
  `goal_state`: the fitter's six reasons)
  and, for `no_outcome`, the post-states the model allows.
- **prose**: the same records, each written as one English sentence by a fixed template. Same
  content, other format.
- **public log**: for the episodes of the same examples, the episode as the runtime shows it:
  one line per executed call with its public observation (positions, door open or closed,
  status, reading), with a mark on the line of the example ("the model gives this step
  probability 0"). No hidden literal, no reason, no allowed post-states.

All three arms get the same current model, the same interface, the same instructions and the
same examples; only the evidence block differs. The request also carries the fit report
(each parameter's name with its flags `no_data` or `boundary`; no counts and no values, which
come from hidden states) and the history of the sample's earlier patches
with their verdicts, in all arms.

**Kind 2, a probability that depends on a fact (added 2026-12-18 after the pre-check, owner
decision).** The smallest patch that explains every transition of the test domain keeps one
shake probability; it is T9's stand-in `one_shake`, with 0 unexplained transitions and a return
of 0.80 against 1.34. Zero-probability evidence cannot see it. So, when nothing is unexplained:

- For every parameter `q` and every ground literal `L` of the recorded states, the counted
  trials of `q` are split by whether `L` holds (in the pre-state for an outcome case and a
  hidden prior's episode start, in the post-state for an observation case): `k1/n1` with `L`,
  `k0/n0` without. The **split score** is
  `ll(k1, n1) + ll(k0, n0) − ll(k1 + k0, n1 + n0) − ½ ln(n1 + n0)`, with `ll` the binomial
  log-likelihood at the maximum-likelihood rate. A pair with `n1 = 0` or `n0 = 0` has no score.
  A hidden prior is not split by its own literal: its success is that literal holding at the
  start, so the split would always be perfect (found in S1, 2026-12-18; without the exclusion
  the hand-written structure scores 66.5 on that pair).
- A pair is **flagged** when its score is above `SPLIT_MARGIN = 2`. The evidence is at most
  the 5 flagged pairs with the highest scores.
- **typed**: per pair a JSON record: the parameter, the skill and case that use it, the
  literal, and the four counts. **prose**: the same as one sentence per pair. **public log**:
  the public lines of up to 5 episodes that hold a trial of the top pair's parameter from each
  side of the split, with a mark on **every** call of a skill that uses the parameter ("a call
  of a skill whose probability the model keeps the same in every situation; the data
  disagree"). Marking only the trial steps would show the hidden case of each call (S1
  review). No hidden literal and no counts.

Pre-check of the rule (scratch code, 2026-12-18, before this ADR was committed; S1 repeats it
as tests): for `one_shake` the pair (`shake_success`, `wedged(door)`) is flagged on the first
100 episodes of all 20 streams (score 15.5 on stream 0: 9 of 58 against 46 of 69) and scores
2,715 on the pool; the hand-written structure has no pair above 0 on the pool and none above
0.81 on any stream's first 100 episodes (the largest is 0.8009, stream 19).

**No repair** is the fourth condition: the start model as written.

### 5. The writer seam and the DSPy binding

- The core gets a `RepairRequest` (instructions, interface, current model, evidence block, fit
  report, history) and a `RepairReviseRequest` (the request, the previous answer, the problems
  text). `messages_of` gives one user message, as in T9. The core imports no LLM library, and
  `pomdp.generation.RecordedWriter` replays stored answers.
- The DSPy module `ModelHypothesisGenerator` (two typed signatures, each behind one
  `dspy.Predict`, the one-message adapter) is added **inside `tests/t9_live.py`**, the
  generator's opt-in binding, so the dspy import scan keeps its two excepted files. The change
  to that file is additive; the T9 replay tests are unchanged.
- Options: T9's (temperature 0.7, seed = sample number, thinking on, `max_tokens` 32768,
  `num_ctx` 65536). One LLM call per round; every call is stored with its raw completion.

### 6. Acceptance: provisional, commit, rollback

Per sample and arm, at most **4 repair rounds** (the plan said 3; the test domain needs at
least two, one per evidence kind). Data, from the T8 stage-A streams:

- **evidence episodes**: the first 100 episodes of stream 0 (the controlled exploration
  phase);
- **held-out episodes**: all of streams 1-19 (9,500 episodes);
- **pool**: all 10,000.

A round: fit the current model on the evidence episodes; build the evidence (kind 1 if
something is unexplained there, otherwise kind 2); if there is none, stop; ask for a patch;
validate it (decision 3). A valid patch gives a **provisional** model. With both models fitted
on the evidence episodes, `u` the number of unexplained held-out transitions and initial
states, `LL` the held-out log-likelihood and `k` the number of parameters, it is **committed**
when

- `u_new ≤ u_old`, and
- `LL_new − LL_old > ½ (k_new − k_old) ln(n)`, and the left side is above 0, where `n` is the
  number of held-out transitions.

`LL` sums over every held-out episode: an unexplained transition or initial state counts as
probability `EPSILON = 1e-6`, an explained one as the product of its initial, outcome and
reading probabilities under the fitted values. The rule is the same for both evidence kinds:
a patch that removes impossible steps gains about 13.8 per step, and a patch that only adds a
parameter must pay for it. (The approved plan asked for "unexplained strictly decreases and
the likelihood improves"; that rule would roll back every patch of kind 2.)

Otherwise it is **rolled back**: the current model stays, the round is spent, and the verdict
with both numbers goes into the history. An invalid patch after its one revise also spends the
round.

A sample is **repaired** in an arm when its final model, fitted on the pool, has 0 unexplained
transitions (T9's "consistent") **and no flagged pair**. The constants `EPSILON`,
`SPLIT_MARGIN` and the penalty are fixed here and are not tuned on the test domain.

The public-log arm's acceptance still reads true states: the arms differ in what the LLM is
shown, not in what the statistics may use.

### 7. The alarm

Measured in the harness on evaluation episodes, with no runtime change.

- Statistic, for a fitted model's solved policy and a window of W consecutive evaluation
  seeds: `gap = value_b0 − mean discounted return over the window`. The reward of this domain
  reads no hidden fact, so a running system can compute it.
- Windows: the 2,000 evaluation seeds cut into consecutive blocks of W = 20 (gated), and of 10
  and 50 (reported).
- **Threshold `TAU`**: the 95th percentile of the W = 20 gaps of T9's consistent candidates of
  `test1` fitted at N = 100, over all 20 streams. T9's result file stores only mean returns, so
  the per-episode returns are regenerated (opt-in Julia solve of the same fitted models, then
  the real loop). It is computed by committed code from T9's committed replies before the T10 evaluation grid, and its value is recorded in an amendment
  with the per-episode file it came from. T9's models are the development data of the alarm;
  T10's models are its test data.
- Flag when `gap > TAU`. Detection is the flagged share of the windows of the usable start
  models at N = 100 (data check off), as gate item 6 says; the share over the start models
  that are not repaired as written is reported beside it. False alarms are the flagged share
  of the windows of the typed arm's repaired models at N = 100. The percentile is the
  nearest-rank one (the k-th smallest gap, k = ceil(0.95 n)); the unit is one (candidate,
  stream) point. A share is computed only when every model in it was solved.

### 8. The protocol

- **Development: CoopGrid-Jam-PO r2 only.** 10 start samples of the gated model, three arms.
  The repair instructions, the evidence templates and the limits (5 × 5 examples, 4 rounds) may
  change only from development runs, at most twice; every run is kept and labelled. Stop rule:
  fewer than 5 of 10 repaired in the typed arm after the allowed changes means stop and ask the
  owner. On the development domain the pool is 400 exploration episodes (T9's pilot data: 2
  streams × 200), the evidence the first 100 episodes of stream 0, and the held-out set the
  other 300. "Repaired" is decision 6's verdict on that pool (0 unexplained and no flagged
  pair).
- **Test: one run `t10test1`.** Rows, in order: `gemma4:31b-cloud` start samples 1-20;
  `kimi-k3:cloud` start samples 1-20; then per start model the three arms; then the control
  row (the fixed wrong model, gated model, samples 1-20, three arms). Prepared and committed
  before its first call: the stimuli, the plan, the options and the hashes of every prompt
  part. Made once by the reviewer. A stored answer is never asked again. The raw replies are
  committed before the evaluation grid.
- The evaluation harness is finished and tested on stand-ins before any test-domain reply
  exists: the fixed wrong model with the two hand-written correct patches (the wedge, then the
  split shake), a wrong patch and an invalid patch.

### 9. The evaluation

T9's grid code, unchanged in method: for every model, stream d and N in {5, 10, 20, 50, 100,
200, 500}, fit on the first N episodes, compile, solve with `julia/solve_many.jl` under the
memory watchdog, audit, evaluate on seeds 0-1999 through the real loop.

- `U(d, N)`: mean return of the usable start models, data check off. In gate item 2 "the
  pool rejects" a start model when its fit on the pool leaves an unexplained transition (T9's
  data check); a start model with 0 unexplained transitions and a flagged pair is reported
  separately.
- A gate item that reads a mean or a share passes only when every model in it was solved.
  Gate item 7 reads the repaired models of all three arms of the gated row.
- `R_arm(d, N)`: mean return of the arm's repaired models; T8's tabular return when the arm
  has none (the G-G rule).
- `F`, `B`: T8's true-structure fit and tabular model.
- Paired comparison of the arms (gate item 4): over the 20 gated samples, a sample counts for
  typed when it is repaired in the typed arm and not in the public-log arm, and against when
  the reverse holds; exact one-sided sign test on the discordant samples. An unusable start
  sample is "not repaired" in every arm.

### 10. Where the results live

`docs/thesis/results/t10/`: `stimuli/`; `replies/<run>/...` (the manifest and every call);
`replies/<run>/repair.json` (one per run; per sample and arm: rounds, patches, verdicts,
held-out numbers, the final document);
`repair_curves.json` (models, index, curves, the alarm, the gate); `alarm_t9.json` (T9's
models with `value_b0` and their window means, and `TAU`); `alarm_windows.json` (the same for
the T10 models at N = 100); `policies/` (the stream-0 policies of one repaired model, for
the offline replay).

## Limits

- **`wedged` is named in the interface** although the description omits the wedge. The LLM
  sees an unexplained hidden predicate. Repair here means finding what a named fact does, not
  inventing a fact.
- **The evidence comes from privileged states** in the typed and prose arms, and acceptance
  reads them in every arm. Repair from observations only is not tested.
- **The typed-against-public-log contrast mixes format and content**; the prose arm separates
  them and is reported, not gated.
- **One omitted mechanism on one domain**, chosen by the author of the pipeline, who knew from
  T9 that this omission costs 0.56 in return and gives 791 unexplained transitions.
- **Uniform exploration supplies the evidence.** The alarm says that the model is wrong where
  it costs; it does not supply the counterexamples (T8 stage B: on-policy data avoids them).
- **Evidence of kind 2 names the dependency.** The statistics find which probability depends
  on which fact; the LLM turns that into structure. On this domain the typed record is close
  to the answer. The public-log arm does not get it.
- **The alarm's false-alarm rate is partly fixed by construction.** A repaired model that is
  numerically the hand-written structure is, on the same streams and seeds, one of the models
  `TAU` was set on, so its windows are flagged in 5% of the cases by definition. The detection
  half is a real test.
- **The public log is not free of privileged information.** Which steps are marked, and which
  episodes are shown, is chosen from true states; and the flags of the fit report come from
  counts over true states. The log's text itself holds no hidden literal, reason or count.
- **A patch can choose a prior** within T9's rule G2 (a + b at most 2). With no data such a
  parameter keeps the prior mean the LLM chose.
- **A coarser structure can still pass**: one whose merged probabilities do not differ along
  any single ground literal.
- 20 samples per row; the cloud models cannot be asked again.
- **Note added 2026-12-24 (independent audit, finding D2-01; the text above is unchanged).** Rule
  R5 of `REPAIR_INSTRUCTIONS` says that every predicate of the interface is real, also one the
  description never mentioned. On the test domain the only such predicate is `wedged`. Beyond the
  first limit above, the instructions therefore point at the omitted mechanism, in every arm. The
  rule is in the first commit of the repair core, before any T10 answer was stored. Running
  record, "Independent repository audit: corrections (2026-12-24)", limitation L4.

## Debt

- **DEBT-T9-TWO-CHECKERS is decided**: a patch is validated on the patched document through the
  list checker and then the IR, so the list checker stays. The list checker is **not
  extended** (corrected 2026-12-18, before any code; the plan had said the gap seen live in T9,
  the key `positive` in the wrong object, would be added): its exact output is part of the
  committed T9 feedback requests, so a new rule would change what the T9 replays ask for. A
  patched document that the list checker passes and the IR refuses gets the IR's message as
  the one problem of the round, as in T9. What remains is
  renamed **DEBT-T10-TWO-CHECKERS**: the IR rules exist twice. Cleanup: unify at the next
  change of the IR rules in `shared/skill_ir.py`.
- **DEBT-T10-WEAK-PRECONDITION** (added 2026-12-19, from the test run): the acceptance step
  cannot see a patch that removes or weakens a precondition, because exploration data hold
  only applicable calls. Cleanup, for the owner to choose before any further repair run:
  refuse a patch that drops a precondition without a counterexample for it; or add refused
  calls to the exploration data; or refuse a model that allows a call the domain's twin
  refuses; or make the task-level alarm part of "repaired".
  **Status 2026-12-19, after the second run**: the first option is built (the guard of
  Amendment 6). It is shown on the first run's stored answers and by unit tests; no refusal
  of a typed patch was observed live. Still open: a start model that already lacks a
  precondition, which the guard does not cover. Closing the debt is the owner's call.
  **Owner decision 2026-12-19**: it stays a documented limit of T10. Chosen cleanup, not
  built: a model counts as repaired only if the alarm on task returns stays quiet on it.
- **DEBT-T10-V2-TESTS** (added 2026-12-19, from the independent review of prompt v2 after the
  run): the v2 path of the loop is tested through the stored answers only; five of eleven
  mutants pass the T10 test modules (running record, debt list). Cleanup: tests for these
  before any further run of the repair harness.
  **Closed 2026-12-19, before the second run** (Amendment 6, point 7): tests at the loop for
  the five mutants.
- **DEBT-T10-RESULT-KEY-ORDER** (added 2026-12-19): one block of `repair_curves.json` is
  written in the replay's key order, not sorted. Cleanup: sort it at the next change of
  `tests/t10_curves.py`, with a regeneration of the file.
- **DEBT-T10-ROUND-VERDICTS** (added 2026-12-19, from the mutation checks of the second
  run's result tests): the default tests of `t10test2` replay three samples; a changed round
  verdict in another sample of `repair.json` is seen only by the opt-in full replay. Cleanup:
  a digest of every (row, sample, round, verdict) in the state block at the next change of
  the result tests. Made exact 2026-12-19 after the independent read of the last fixes: the
  default suite ties `repair.json` to the result file by its sha256, so the gap needs both
  files changed together; it covers the whole content of the stored rounds outside the
  replayed samples, not the verdicts alone (running record, debt list).

## Code impact

- New: `pomdp/repair.py`; `tests/t10_repair.py`, `tests/t10_curves.py`; `tests/test_t10_*.py`;
  `docs/thesis/results/t10/`.
- Changed: `pomdp/__init__.py` (exports); `pomdp/fit.py` (the fitter's check of one
  transition is public as `SampleChecker`, so that the repair core counts with the same code;
  the output of `fit_parameters` is unchanged; line added 2026-12-19); `tests/t9_live.py` (additive); `.claude/rules/v1-scope.md`, `CLAUDE.md` (the repair core);
  `docs/thesis/THESIS_IMPLEMENTATION.md`; `docs/refactor/REFACTOR_STATUS.md` (pin).
- Not changed: `runtime/`, `shared/`, `kit/`, `app/`, `domain/`, `symbolic/`, `nl/`, the domain
  packages, `julia/`, `pomdp/generation.py`, the T5-T9 tests, artifacts and result files.

## Amendments

Any change from a development run, and the value of `TAU`, is recorded here before the
test-domain run it governs.

### Amendment 1 (2026-12-18): the development run `t10dev1`, and the first wording change

`t10dev1` (CoopGrid-Jam-PO r2, incomplete description, `gemma4:31b-cloud`, samples 1-10, the
instructions with sha256 `f8e41ae07992`, 4 rounds): 70 LLM requests, each answered at the first
attempt. `python -B -m tests.t10_repair --replay t10dev1` prints the table from the committed
replies.

| Row | Samples | Usable start models | Repaired | Structure equals the hand-written one | Rounds | Calls |
|---|---|---|---|---|---|---|
| start models | 10 | 10 (none agrees with the 400 episodes) | | | | 10 |
| typed | 10 | | 8 | 3 | 18 | 19 |
| prose | 10 | | 8 | 3 | 17 | 18 |
| public log | 10 | | 8 | 3 | 19 | 23 |

- **The stop rule is met** (at least 5 of 10 repaired in the typed arm): 8.
- **The three arms do not differ on the development domain.** The same 8 samples are repaired
  in each arm, and samples 3 and 10 in none. The omitted mechanism here ("a shake can free the
  jam") shows in the public log as a door that opens after a shake, so the log carries what the
  typed record carries. This is a warning for gate item 4; its threshold is not changed.
- **Why samples 3 and 10 fail.** Both start models also have the corridor mistake of T9 (the
  goal-room exception of `Goto`). The evidence then has `Goto` examples next to the `ClearJam`
  ones. The model sends one patch with a right `ClearJam` change and a wrong `Goto` change (it
  drops the refusal altogether); the held-out data reject the whole patch (unexplained 252 to
  467 or 532); and in the next rounds it sends the same patch again (sample 3, typed: four
  times). Sample 10 (typed) then explains the refusals with an invented probability, which
  kind 2 flags, and runs out of rounds.
- Kind 2 was used once (sample 10, typed, round 4). The development domain has no probability
  that depends on a fact, so it cannot develop the kind-2 wording. The test run's control row
  is where kind 2 is first exercised on LLM answers; that is a limit of this protocol.

**The first of the two allowed changes**, made from these results, for the development run
`t10dev2`:

1. Rule R4 of the instructions becomes:

   ```text
   R4  Fix ONE problem per answer: the one the evidence shows most clearly. The data accept or
       reject your patch as a whole, so a wrong change to one skill also undoes a right change
       to another. You will be asked again for what is left. Leave every other skill untouched.
       An example shows that something CAN happen in one situation; keep what the model already
       gets right in the other situations.
   ```

2. The history paragraph of a rolled-back round says what happened and what was touched:
   `Round n: REJECTED by held-out data and undone. It replaced: <skills>; added: <parameters>;
   removed: <parameters>.` then the numbers as before, then `Do not send this patch again.`
   A committed round says `ACCEPTED and now part of the CURRENT MODEL`, with the same list.
3. **6 rounds** instead of 4. With one problem per answer the test domain needs three rounds
   for the wedge alone (the pull wedges; the shake clears the wedge; the second probability).

Nothing else changes: the evidence, the three renderings, the commit rule and the constants
`EPSILON` and `SPLIT_MARGIN` stay. `t10dev1` stays as stored. The core keeps both versions of
the instructions, of the history text and of the round limit, selected by a named prompt
version (`v1`: `t10dev1`; `v2`: from `t10dev2` on), so that `t10dev1` still replays byte for
byte from its committed replies.

`t10dev2` starts from **the start models of `t10dev1`**: the ten stored start samples are
copied into the run's directory (only the run name in each file is changed) before its first
call, so the two development runs differ in the repair prompt alone. The start request of the
two runs is the same file byte for byte. The v2 instructions have sha256 `00767ec60e62`.

### Amendment 2 (2026-12-18, owner decision, before any T10 model was evaluated): the alarm is gated on windows of 50 episodes

- **What was measured, on development data only.** `TAU` from T9's 11 consistent candidates of
  the gated model at N = 100 (220 points, 140 distinct models; every policy and mean return
  regenerated equal to T9's file): 0.4220 for W = 10, 0.3419 for W = 20, 0.2421 for W = 50. On
  the fixed wrong model of decision 2 (hand-written, no LLM), 20 streams at N = 100, the
  flagged share of the windows is 0.6105 (W = 10), 0.74 (W = 20) and 0.94 (W = 50). The
  hand-written true structure is flagged in 0.05 of its windows at every W, by construction.
  These are the implementer's numbers of subtask S3; the reviewer regenerates `alarm_t9.json`
  independently before it is committed.
- **The cause.** The model without the wedge loses return only when the door starts jammed,
  about half of the episodes. Twenty episodes do not separate that loss from noise at a 5%
  false-alarm threshold.
- **The change (approved by the owner on the reviewer's recommendation, 2026-12-18).** Gate
  item 6 reads the windows of **50** episodes. Its thresholds are unchanged: at least 80%
  flagged for the start models and at most 10% for the typed arm's repaired models. The windows
  of 10 and 20 are reported. No LLM-written T10 model had been solved or evaluated when this
  was decided; the test run `t10test1` had not been prepared.
- **A second, reported statistic: the time to the alarm.** The 2,000 evaluation seeds of a
  (model, stream) point at N = 100 are cut into 10 runs of 200 consecutive episodes. In a run,
  after every 10 episodes (t = 10, 20, ..., 200), `s_t = sqrt(t) · (value_b0 − mean return of
  the run's first t episodes)`. The alarm rings at the first t with `s_t > C`. `C` is the
  nearest-rank 95th percentile of the run maxima of `s_t` over T9's consistent candidates (the
  models `TAU` is set on), so at most 5% of their runs ring within 200 episodes. Reported for
  the start models and for the typed arm's repaired models: the share of runs that ring
  within 200 episodes, and the median and the 90th percentile of the ringing time among the
  runs that ring. Not gated.
- **What this costs.** The claim is weaker: the alarm needs 50 task episodes. The limit of
  decision 7 stands: for a repaired model that is numerically the hand-written structure the
  false-alarm share is fixed by construction.

### Amendment 3 (2026-12-18): the development run `t10dev2`; prompt v2 is frozen for the test run

`t10dev2` (prompt v2, 6 rounds, the ten start models of `t10dev1`): 74 repair requests, each
answered at the first attempt. `python -B -m tests.t10_repair --replay t10dev2` prints the
table.

| Arm | Repaired, v1 (`t10dev1`) | Repaired, v2 (`t10dev2`) | Rounds, v1 | Rounds, v2 | Calls, v1 | Calls, v2 |
|---|---|---|---|---|---|---|
| typed | 8 of 10 | 8 of 10 | 18 | 24 | 19 | 26 |
| prose | 8 of 10 | 8 of 10 | 17 | 22 | 18 | 25 |
| public log | 8 of 10 | 9 of 10 | 19 | 19 | 23 | 23 |

- **The yield did not change in the typed and prose arms.** Samples 3 and 10 still fail, but
  they now get further: with v1 no patch of sample 3 was committed (345 unexplained
  transitions in the 400 episodes at the end); with v2 the `ClearJam` fix is committed and 137
  remain. All 137 are outcomes of `Goto` that the model does not allow (checked by grouping
  the final models' unexplained transitions: one condition, `Goto`, no outcome), that is its
  corridor rule, which the start model has wrong and which
  the gated model does not repair in the remaining rounds. This is the limit T9 measured for
  this model (ADR T9, Amendment 2), not a matter of the repair wording.
- The public-log arm repairs sample 3 with v2 (9 of 10). One sample in 10 is read as no
  difference (a judgement; the spread between two runs was not measured).
- **The arms still do not differ on the development domain.** The warning of Amendment 1 for
  gate item 4 stands.
- **Decision: v2 is the prompt of the test run.** The second allowed change is not used:
  nothing in `t10dev2` points to a wording that would repair the corridor rule, and that rule
  is fully described in the test description too.
- Calls: 2.3 to 2.6 per sample and arm with v2 on the development domain (corrected
  2026-12-19 by the number audit; the text said 2.1 to 2.6). The test domain needs at
  least three committed rounds per sample, so the test run will need more than the plan's 600
  calls; the owner decides the budget before the run is prepared.

### Amendment 4 (2026-12-18): the alarm thresholds, the call budget, and the test run `t10test1` fixed before its first call

- **The alarm thresholds, from T9's data only.** `docs/thesis/results/t10/alarm_t9.json`
  (sha256 `0e6f6f91926d`), regenerated twice byte for byte (the implementer and the reviewer,
  `python -B -m tests.t10_curves --alarm-t9 WORKDIR --julia ...`): the 11 consistent
  candidates of T9's gated set at N = 100, 220 points, 140 distinct models; every table,
  policy, `value_b0` and mean return equals T9's result file. `TAU` = 0.4220 (W = 10), 0.3419
  (W = 20), **0.2421 (W = 50, gated)**; `C` = 2.9275. The reviewer recomputed the four numbers
  from the stored window and run means with its own code: equal, and 5.0% of T9's own windows
  are flagged at each W.
- **On the stand-ins (hand-written, development data):** the model without the wedge is
  flagged in 0.94 of its windows of 50 (0.74 at 20, 0.61 at 10) and rings in all 200 runs
  (median after 40 episodes, 90th percentile 80); the true structure is flagged in 0.05 and
  rings in 0.05, by construction. These are the implementer's scratch numbers; the committed
  result file of the test run repeats the control row.
- **The call budget (owner decision, 2026-12-18: up to 1,000 calls, all rows).** The plan said
  about 600. With 6 rounds and three rows the estimate is 770 to 950. The run is started with
  `--max-calls 1000`; the harness stops there and the owner is asked again.
- **Prepared and committed before any call with the test domain's texts**:
  `docs/thesis/results/t10/replies/t10test1/manifest.json` (sha256 `047746879f24`) and
  `request.json`. Prompt version v2 (instructions `00767ec60e62`), 6 rounds;
  the plan of decision 8 (`tests.t10_repair.PLANS["t10test1"]`, pinned by a test); the
  incomplete description `61de18daa0a7`; T9's write prompt and options for the start rows; the
  fixtures of every repair prompt part, the data hashes and the source hashes.
- **The command**, run once by the reviewer:
  `MAAOS_LIVE_LM=1 python -B -m tests.t10_repair --live t10test1 --max-calls 1000`. A stored
  answer is never asked again; an interrupted run resumes at the next missing call. The raw
  replies are committed before the evaluation grid.
- T9's transport fallback for `kimi-k3:cloud` (ADR T9, Amendment 1) is not used here: if the
  model does not answer, its rows stay incomplete and are reported as such.
- **Added 2026-12-18, while `t10test1` was running and before any of its replies was read or
  replayed.** (1) A start sample that was asked and gave no model stays in every row as "no
  start model": it counts in the 20 of gate items 2 and 3, is not repaired in any arm, and is
  neither a win nor a loss in the paired comparison of item 4. Tested offline on scripted
  answers (`tests/test_t10_curves.py`, `TestUnusableStartSamples`); the development runs had
  no such sample. (2) The overall verdict of the gate block needs the whole run complete,
  the reported rows (`kimi-k3:cloud`, the control) included; this is what the harness does
  and it is not changed. If a reported row ends incomplete, the items are reported as
  computed, the overall verdict is "not complete", and the owner decides.

### Amendment 5 (2026-12-19, owner decision): `t10test1` was stopped by the provider's usage limit; the control rows are completed, the kimi-k3 public-log arm is not

- **What happened.** The run stopped after 753 LM requests: 534 were answered and stored, 219
  failed (73 (row, sample) pairs, three attempts each) with the provider's message that the
  account's monthly usage limit was reached. Complete: the start rows of both models, the
  three arms of the gated model, and the typed and prose arms of `kimi-k3:cloud`. Not
  complete: `kimi-k3:cloud/public_log` (samples 1-7 final, sample 8 stored without its last
  rounds, samples 9-20 asked and not answered: corrected 2026-12-19 by the number audit, the
  text said "not asked") and the three control rows (no answer). The raw replies were
  committed before the replay (`74d1fd6`); the account name in the provider's message was
  replaced by a placeholder, because the repository is public.
- **What was known when this was decided.** The stored replies had been replayed and the grid
  run once (`repair_curves.json` of that state, sha256 `ac6dc19c4afb`, not committed). On the gated
  model: items 2, 3, 4 and 7 pass (18 usable and all rejected; 14 repaired with typed
  evidence; 14 against 0 for the public log, p = 1/16384; 0 faults); item 5 is missed (lower
  bound of `R_typed − F` −0.156, threshold −0.05); item 6 is missed on the false alarms
  (detection 0.888, false alarms 0.121, threshold 0.10). The owner had these numbers.
- **Why the decision cannot move a gated number.** The gated rows are complete and a stored
  answer is never asked again. The rows, samples, prompt, options and data of the manifest
  prepared before the first call are unchanged; the harness checks the manifest before it
  calls.
- **The decision (approved by the owner as proposed).** Only the three control rows are
  resumed:
  `MAAOS_LIVE_LM=1 python -B -m tests.t10_repair --live t10test1 --rows control/typed
  control/prose control/public_log --max-calls 397`. The request budget goes from 1,000 to
  1,150 for the whole run (753 used, at most 397 more). `kimi-k3:cloud/public_log` stays
  incomplete and is reported as such, because of the cost of that model on that arm for a
  reported row whose seven finished samples were all not repaired.
- **What follows for the gate block.** The summary stays "not complete" (decision of Amendment
  4, addition): the items are reported as computed and the overall verdict is not "passed",
  whatever the items say.
- One request outside the run ("toy call", as in the approved plan) checks that the provider
  answers again before the run is resumed; it is not stored.

### Amendment 6 (2026-12-19, owner decision, after the summary of the first test run): the precondition guard, and a second test run `t10test2` on new samples

Written and committed before the code it governs and before any call. The verdict of the
first test run stands as reported: gate G2 is not passed on `t10test1`. Nothing of that run
is changed, re-asked or recomputed.

**Where the rule comes from.** From the test domain: the accepted patch of `t10test1`, typed
arm, sample 4 (section "Evidence"). The rule is therefore not a development result. It is
checked on the development domain only for harm (point 3), and it is tested on samples that
no run has asked (point 4).

1. **The precondition guard** (an addition to decision 6, under protocol version `v3` only).
   - A patch **removes** a precondition of a skill when the skill of the model before the
     patch has a precondition literal, positive or negative, that the skill of the patched
     model does not have. The two models are compared as accepted IR, skill by skill, with
     the skill's own parameter names. A literal that the patch changes counts as removed. A
     `replace_skill` body without the field `preconditions` (or `negative_preconditions`)
     removes every literal of that field, because the operation replaces the whole body.
   - A **witness** for a removed literal is a recorded call of that skill, in the evidence
     episodes or the held-out episodes of the run, whose state before the call violates the
     literal: a positive precondition is false, or the literal of a negative precondition is
     true, with the skill's parameters bound to the call's arguments and wildcards read as
     the IR reads them. The exploration draws only calls that are possible in the real
     domain, so a witness shows that the call is possible without the literal.
   - A patch that removes a literal without a witness **has a problem**, like any problem of
     the existing checks: the answer is not applied, the round's one revise is asked with the
     problem text, and if the revised answer still has a problem the round is `invalid`. The
     guard runs after the existing checks have accepted the patched document. Nothing else
     of the loop changes: the commit rule, the evidence, the history text, "repaired".
   - The problem text is fixed, one line per removed literal, in the order of the model's
     skills and then of the literals:
     - positive: `skill S: the patch removes the precondition L, and the data hold no call
       of S made while L was false. A precondition may be removed only when the data show
       the call made without it. Keep L.`
     - negative: `skill S: the patch removes the negative precondition L, and the data hold
       no call of S made while L was true. A negative precondition may be removed only when
       the data show the call made while it was true. Keep it.`
     `S` is the skill's name and `L` the literal as the model document prints it.
     (Clarified 2026-12-19 after the independent review of the code and before the run was
     prepared: `L` is the literal in the short form `name(arg, ...)` with the skill's
     parameter names, for example `at(partner, handle_right)`, not the JSON object of the
     model document.)
   - The guard reads true states, like the acceptance, and its text is the same in every
     arm. The public-log arm therefore receives one more statement that comes from true
     states (see "Limits": the public log is not free of privileged information). This can
     only help that arm, which works against gate item 4.
   - What the guard does not cover: a precondition that the **start** model already lacks,
     and a precondition that a patch makes weaker in a way the data happen to witness.
2. **Protocol version `v3`** = the instructions, the history text and the round limit of
   prompt v2, byte for byte (instruction hash `00767ec60e62`), plus the guard. No sentence of
   the instructions changes, so the second allowed wording change stays unused and the run
   tests one change. `v1` and `v2` behave as before: `t10dev1`, `t10dev2` and `t10test1`
   replay to their committed summaries byte for byte. The manifest of a `v3` run pins the
   version and the two problem sentences.
3. **The development check, offline.** `t10dev2` is replayed under the guard from its stored
   answers. Reported: every stored answer the guard gives a problem, with its stored verdict.
   If the guard refuses a patch that `t10dev2` committed in a sample that ended repaired, the
   check has found harm: stop and ask the owner before the test run. No development call is
   planned. (The independent review found no committed development patch that loses a
   precondition of the hand-written structure, so the expected result is "no change".)
4. **The second test run `t10test2`.**
   - Gated model `gemma4:31b-cloud` only; **samples 21 to 40**; a start row and the three
     arms. `kimi-k3:cloud` and the control model are not run again.
   - The sample numbers are the one setting that differs from `t10test1`, and they must:
     with samples 1 to 20 the first request of every repair would equal a stored request of
     `t10test1`, and a stored answer is never asked again. The option rule "seed = sample" is
     unchanged, so every request of the run is new, and the run is an independent sample
     under a rule fixed before it.
   - Everything else is as in `t10test1`: the incomplete description (sha256
     `61de18daa0a7`), the T9 pipeline and options for the start models, the v2 instructions,
     six rounds, the evidence episodes (stream 0, the first 100), the held-out streams, the
     pool, the alarm constants of `alarm_t9.json` and the window of 50, the evaluation grid
     and seeds, the unusable-start rule of Amendment 4.
   - Budget: **400 requests** (the gated rows of `t10test1` used 23 + 72 + 68 + 152 = 315).
     The run is made once by the main session, prepared and committed with its manifest
     before the first call; the raw replies are committed before the evaluation reads them.
     If the provider stops the run, it is resumed from the stored state when the service
     answers again, inside the budget; nothing is asked twice.
   - Results: `docs/thesis/results/t10/replies/t10test2/` (replies, `repair.json`) and
     `docs/thesis/results/t10/t10test2/` (`repair_curves.json`, `alarm_windows.json`,
     `policies/`). The files of `t10test1` are not regenerated and do not change.
5. **The gate on the second run.** Gate G2 as fixed on 2026-12-18, items 1 to 9, the same
   thresholds, read on `t10test2` alone. The two runs are not pooled for any gate number.
   - Item 6 is read on the typed arm's repaired models, as decision 7 stands; the share over
     the repaired models of every arm is reported beside it.
   - The phase reports both verdicts: the first run (not passed) and the second.
   - A further run after this one needs the owner again.

   | # | Item | Threshold | Forecast for `t10test2` |
   |---|---|---|---|
   | 2 | Usable start models; rejected by the pool; lower bound of `F − U` at N = 100 | at least 16; at least 80%; above +0.30 | 18; all; about +0.57 |
   | 3 | Repaired in the typed arm | at least 10 of 20 | 12 to 16 |
   | 4 | Typed minus public log; sign test | at least 5; p < 0.05 | 12 to 16 against 0 to 2 |
   | 5 | Lower bound of `R_typed − F`; of `R_typed − U` | above −0.05; above +0.30 | about −0.01; about +0.43. Uncertain: one repaired model that is bad for a reason the guard does not cover moves the mean by about −0.15 |
   | 6 | Flagged windows of 50: start models; typed arm's repaired models | at least 80%; at most 10% | 89% to 94% (each start model on which the planner fails takes about 5 points off; three such models miss the item); 5% to 6% |
   | 1, 7, 8, 9 | Exact; sound; reproducible; nothing else moved | as before | pass |
6. **A reading of the first run under the guard, offline, reported and not a result.** After
   the guard's code is committed and before the first call of `t10test2`, every stored answer
   of `t10test1` is checked by the guard against the model it was applied to. The answers
   with a problem are listed by row, sample, round, skill, literal and stored verdict. No
   call is made, no gate number is computed from it, and the guard is not changed from it.
7. **DEBT-T10-V2-TESTS is closed before the run**: a test for each of the five surviving
   mutants (the replay check and the prompt version and round limit; the live path and the
   whole manifest; the history and a changed prior, an empty round, a removed parameter).
8. **The review order.** The independent reviewer reads the commit of the guard and of the
   run plan before `t10test2` is prepared.

**Before the run (2026-12-19), results of points 3, 6 and 8.**

- **Point 8, the review.** The independent reviewer read the guard, the loop, the plan and
  the harness changes before the run was prepared: no blocking finding. An independent
  implementation of the guard agrees with the code on all 589 checked answers of `t10test1`
  and all 64 of `t10dev2`. Four points were fixed before the run: the budget of the whole run
  now counts failed requests too; the tests of DEBT-T10-V2-TESTS go through the loop; the
  every-arm share has a test that can fail; the form of `L` is clarified above. Those fixes
  were read by the main session, not again by the independent reviewer; they do not touch the
  guard, the loop or the plan. Not pinned by the manifest's fixture: the witness branch of the
  guard (the fixture has no witness); the source hash of `pomdp/repair.py` pins it for the
  live path.
- **Point 3, the development check: no harm, no change.** The guard gives no problem to any
  of the 64 checked answers of `t10dev2` (74 stored answers; reviewer's run, equal to the
  implementer's). Replayed under `v3`, `t10dev2` equals its stored summary byte for byte. No
  development call was made.
- **Point 6, the reading of `t10test1` under the guard** (offline; reported, not a result;
  the guard was not changed after it). 811 stored answers were read, 589 of them accepted by
  the checks with a patch. The guard gives a problem to 36 answers (64 lines):
  - `gemma4:31b-cloud/typed`, sample 4, round 1: `CooperateOpen` loses
    `at(partner, handle_right)`; stored verdict committed. This is the patch of the first
    run's missed items.
  - `control/prose`, sample 2, round 1: `ClearJam` loses `handle(place)`; stored verdict
    committed, the sample ended repaired and returns like its siblings. The guard would have
    asked for a revise here too. `control/prose`, sample 3, round 1: one more, rolled back.
  - The other 33 answers are in the two public-log arms (21 and 40 lines), all rolled back,
    most of them `CooperateOpen` losing one or both handle preconditions.
  - Not refused, because the data hold witnesses: the rewrites of the movement rule (the
    negative precondition `at(agent, *)` of `Goto`, 20 answers, and of `Enter`, 6).
  - The reading follows each sample's stored path under `v2`; it does not say what the LLM
    would have answered after a refusal.
- **`t10test2` prepared before its first call**: manifest sha256 `0425b1a094e8` (`prompt`
  v3, six rounds, the instruction hash `00767ec60e62` and the description hash of `t10test1`,
  the same data and constants, the gated model's four rows on samples 21 to 40, the two
  sentences of the guard and their fixture). Expected from `t10test1`'s gated rows: about 315
  requests and about 85 minutes of model time; budget 400. One request outside the run ("toy
  call", not stored) checks that the provider answers.

### Amendment 7 (2026-12-20, owner decision, T11 planning session): the quiet reading, and the round digest

Written before any code of this amendment. It changes no decision, no threshold and no stored
verdict of T10.

- **The cleanup of DEBT-T10-WEAK-PRECONDITION is built as an offline reading.** The owner
  chose the cleanup on 2026-12-19: a model counts as repaired only if the alarm on task
  returns stays quiet on it. On 2026-12-20 the owner scheduled it for phase T11.
  - **Unit**: a repaired candidate of a run (a distinct final model that decision 6 calls
    repaired) over its 20 stream points at N = 100. Each point has 40 windows of 50
    evaluation episodes, so a candidate has 800 windows.
  - **Rule**: a window is flagged as decision 7 and Amendment 2 say (`gap > TAU[50]`, the
    stored constant). A candidate is **quiet** when fewer than half of its 800 windows are
    flagged. A candidate with an unsolved point has no reading.
  - **What is computed**: for both test runs, from the committed `repair_curves.json` and
    `alarm_windows.json` only: every repaired candidate's flagged share and whether it is
    quiet; per arm, the samples that are repaired and quiet; gate items 3 and 4 read again
    with "repaired and quiet" in place of "repaired". Gate item 5 is read again the same way
    if the committed files and the existing functions of `tests/t10_curves.py` give the
    curves of the changed set without an edit of that file; if they do not, the reading says
    so. Item 6 is not read again: with quiet as a condition, its false-alarm share has no
    meaning. Code `tests/t10_quiet.py`, result `docs/thesis/results/t10/repaired_quiet.json`.
    No model is solved and no LLM is called.
  - **What it is and is not**: the majority rule is a threshold chosen after the T10 data
    were seen, and the T10 models are the data it is read on. The reading is post hoc. It is
    reported beside the stored G2 verdicts, with every candidate's flagged share, and it
    replaces none of them. The ringing rule of decision 7 is not used: the owner's decision
    of 2026-12-19 refers to the windows.
  - Closing the debt is the owner's call when the reading is reported.
- **DEBT-T10-ROUND-VERDICTS**: a sha256 over every stored round of `repair.json` (row,
  sample, round, and the round's whole stored content) joins the state block of
  `tests/test_t10_results2.py`, built as the digest of the guard lines is. The same gap is
  checked in `tests/test_t10_results.py` and closed the same way if it is there. The two
  mutants recorded on 2026-12-19 (a flipped round verdict in the typed samples 21 and 23) must
  fail a default test.
- **DEBT-T10-RESULT-KEY-ORDER keeps its trigger**: phase T11 does not change
  `tests/t10_curves.py` and regenerates no T10 result file.

**Made exact after the build and the independent read (2026-12-20).**

- The reading also reads the committed `replies/<run>/repair.json` of each run: which samples
  of an arm are repaired, whether a row is complete, and the stored paired comparison come
  from it. Nothing that is not committed is read.
- The unit is a distinct final document, the candidate of `tests/t10_curves.py`. Several
  documents fit to the same models: at N = 100 the 88 repaired candidates of `t10test1` are 14
  distinct sets of 20 fitted models, the 36 of `t10test2` are 13. Counted by fitted model the
  reading is the same; the one candidate that is not quiet shares its models with no other.
- A candidate without a reading would not count as "repaired and quiet". Neither run has one.
- The result file also gives the smallest, median and largest flagged share and the
  candidates between 0.25 and 0.75 (none), so that the reading's dependence on the majority
  line can be seen.
- The digest. The independent read showed that fields of `repair.json` outside the rounds (a
  sample's call count, version and start, the document of a sample that is not repaired, the
  mean seconds) were still pinned only through the result file's own sha256. The sha256 of
  `repair.json` itself therefore joins both state blocks beside the round digest.

**Result (2026-12-20; `docs/thesis/results/t10/repaired_quiet.json`; recomputed by the main
session and, with its own code, by the independent reviewer).**

| Run | Repaired candidates | Quiet | Not quiet | Flagged windows of 800 |
|---|---|---|---|---|
| `t10test1` | 88 | 87 | 1 | 40 (55 candidates), 52 (32), 800 (1) |
| `t10test2` | 36 | 36 | 0 | 40 (21 candidates), 52 (15) |

- The one candidate that is not quiet is the typed sample 4 of the gated model in `t10test1`,
  with all 800 windows flagged: the model that lost the precondition `at(partner,
  handle_right)` and opened this debt. No candidate lies near the majority line, so the
  reading does not depend on where that line is.
- Gated start of `t10test1`, read again with "repaired and quiet": item 3, 14 becomes 13 and
  still passes; item 4, the difference 14 (p = 1/16384) becomes 13 (p = 1/8192) and still
  passes; item 5, the lower bound of R − F moves from -0.156 to -0.004 and that of R − U from
  0.421 to 0.572, so the item, which the stored verdict fails, passes in this reading. The
  other starts of `t10test1` and every arm and item of `t10test2` are unchanged.
- This is a post-hoc reading. The stored G2 verdicts stand: the first test run failed item 5
  and the second passed.
- What the reading does not show. A quiet model can still have a weaker precondition than the
  true model: the alarm reads task returns, and a weaker precondition that the solved policy
  never uses costs no return. The structure view of phase T11 counts them: of the 18 repaired
  typed samples of `t10test2`, all quiet, 9 have the true edges
  (`docs/thesis/results/t11/development.json`).

## Evidence

Added 2026-12-19, after the runs. The tables, the commands and every number are in the running
record, section "Phase T10 — done 2026-12-19". `python -B -m tests.t10_repair --summary
t10test1` and `python -B -m tests.t10_curves --report` print them from the committed files.

**Gate G2 is not passed on the gated model `gemma4:31b-cloud`.** Items 1 to 4 and 7 to 9
pass; items 5 and 6 are missed; the run is incomplete in one reported row (Amendment 5).

(Added 2026-12-19, after the second run: the verdict above is that of the first test run
`t10test1` and it stands. The second test run `t10test2` of Amendment 6 passes the gate; it is
reported in the last subsection, "The second test run `t10test2`". The runs are not pooled.)

| Item | Result on the gated model |
|---|---|
| 2 | 18 of 20 start models usable; the pool rejects all 18; lower bound of `F − U` at N = 100: +0.573. Pass |
| 3 | 14 of 20 repaired with typed evidence. Pass |
| 4 | typed 14, public log 0, paired; exact one-sided sign test p = 1/16384. Pass |
| 5 | lower bound of `R_typed − F` at N = 100: −0.156 (threshold −0.05). **Missed.** Lower bound of `R_typed − U`: +0.421 (threshold +0.30) |
| 6 | windows of 50: flagged 88.8% of the start models' windows (threshold 80%); 12.1% of the typed arm's repaired models' windows (threshold 10%). **Missed on the false alarms** |
| 7 | 1,820 distinct policies of repaired models, all audited, 0 faults. Pass |

### What the run showed that the decisions did not foresee

- **Held-out data cannot reject a patch that weakens a precondition.** In the typed arm of
  sample 4 the first patch replaced `CooperateOpen` and left out the precondition that the
  partner stands at the other handle. The commit rule of decision 6 accepted it: unexplained
  transitions on the held-out streams fell from 1,475 to 720 and the log-likelihood rose. The
  exploration data hold 15,518 joint pulls in the pool, and in every one both agents are in
  place, because the exploration draws from the calls the twin validates (`tests/t8_data.py`,
  `RandomPlanner`). A model that
  allows the call in more states explains the same data. The final model of that sample
  explains all 10,000 pool episodes, has no flagged pair, counts as repaired, and its policy
  never reaches the goal in the real task (mean return −0.78 at N = 100 over the 20 streams;
  no goal in the 40,000 evaluation episodes, every one ends at the step budget).
- **How that model fails in the task** (traced by the reviewer on 60 episodes: streams 0, 7
  and 13, seeds 0-19, the policy wrapped to record its choice). The policy sends one agent to
  the left handle and then asks for the joint pull with the partner still in the hall.
  `PomdpServices.plan` offers the planner only the calls that the domain's twin validates;
  that pull is not offered, the planner takes the best offered action (`Inspect`), the state
  does not change, and the next step is the same (2,766 of the 3,000 traced steps). No pull is
  executed, so there is no discrepancy and no fault. The return alarm is the only channel that
  shows it. The trace is a scratch run on the regeneration's work directory; this model's
  policies are not committed.
- **That one model accounts for both missed items.** Without it the 13 other repaired models
  of the typed arm give `R_typed − F` = −0.001 [−0.004, −0.000] and are flagged in 5.3% of
  their windows. This is a sensitivity reading by the reviewer's own code, not a gate number:
  the thresholds and the definitions stand, and the items are missed.
- **The alarm did what it is for on that model**: all 800 of its windows of 50 are flagged.
  Decision 7 counts every flag on a repaired model as a false alarm, so a model that the data
  check passes and the task exposes makes item 6 worse. "Repaired" in decision 6 means
  "explains the exploration data", not "good for the task".
- **Typed records and the same records as prose repair about equally often** (14 and 15 of
  20 on the gated model; 20 and 20 on the stronger model; 20 and 20 from the fixed wrong
  model; no test of a difference was planned).
  The public log repairs none (0 of 18, 0 of the 7 finished samples of the stronger model, 0
  of 20 from the fixed wrong model). What helps is the content of the evidence, taken from
  true states, not its typed form. Gate item 4 measures the contrast with the public log only.

### Found by the independent review of prompt v2, after the run (2026-12-19)

The commit of prompt v2 (`d8baf6d`) was read by the independent reviewer only after the test
run. No blocking finding: v1 is byte-identical and `t10dev1` replays; rule R4 in the code
equals Amendment 1 word for word; the commit rule, the evidence and "repaired" are untouched;
every stored request of `t10test1` carries the v2 instructions. Three things belong in the
record:

- **Decision 7 was narrowed in place by that commit, without an amendment**: "the flagged
  share of the windows of repaired models" became "of the typed arm's repaired models". The
  change predates every T10 evaluation and the preparation of the test run, Amendment 2
  repeats it, and the harness computed the typed arm before and after. The gate table of the
  running record still says "the repaired models". The stored file gives 12.1% for the typed
  arm (1,356 of 11,200; missed) and 8.8% for the typed and prose arms together (2,040 of
  23,200; the public log has no repaired model). The verdict above follows the text as it
  stood when the run was prepared; the owner confirms the reading. Item 5 names the typed arm
  in the plan and is not affected.
- **The v2 history text differs from v1 in more places than Amendment 1 names**
  (`pomdp/repair.py`, `history_text_v2`): an invalid round reads "INVALID, not applied", an
  empty round "no change proposed", a changed prior is listed as "the hidden prior". "Nothing
  else changes" in Amendment 1 does not hold for these words. They are the same in every arm,
  were fixed before `t10dev2` and are pinned by the manifest's fixture; the last two first met
  the LLM in the test run.
- **The patch of sample 4**: its evidence was of the kind "no outcome" for `ClearJam` and
  `CooperateOpen`; the answer wrote the skill's preconditions again with one of the two
  literals. The operation text says that `replace_skill` replaces the whole body; no sentence
  of either prompt version says to keep preconditions, and v2's rule R4 no longer has v1's
  "Change only what the evidence calls for." Why the literal was left out is not known (the
  thinking text is not stored). Of the 109 repaired models of the run, 5 lack a precondition
  their start model had; four of them return 1.343 at N = 100 like their siblings (three
  rewrote the movement rule, one lost `handle(place)` in `ClearJam`), the fifth is this one.

### Limits added by the run

- The test run was stopped once by the provider's usage limit and resumed for the control rows
  after the gated numbers were known (Amendment 5). `kimi-k3:cloud/public_log` has 7 final
  samples of 20.
- `repair_curves.json` regenerates byte for byte through `--regenerate` (two independent
  regenerations). A rebuild of the document from the committed parts is equal as data, and
  equal byte for byte except the key order of the block `repair/<start>/typed_minus_public_log`.


### The second test run `t10test2` (2026-12-19, Amendment 6)

The tables, the commands and every number are in the running record, section "Phase T10,
second test run — done 2026-12-19". `python -B -m tests.t10_repair --summary t10test2` and
`python -B -m tests.t10_curves --report docs/thesis/results/t10/t10test2/repair_curves.json`
print them from the committed files.

**Gate G2 is passed on `t10test2`, items 1 to 9.** The run made 363 requests of its budget of
400, with 363 answers and no failure. The raw replies were committed before the replay and
the replay summary before the evaluation; two independent regenerations gave the same bytes.

| Item | Result on `t10test2` (gemma4:31b-cloud, samples 21 to 40) |
|---|---|
| 2 | 20 of 20 start models usable; the pool rejects all 20; lower bound of `F − U` at N = 100: +0.569. Pass |
| 3 | 18 of 20 repaired with typed evidence. Pass |
| 4 | typed 18, public log 0, paired; exact one-sided sign test p = 1/262144. Pass |
| 5 | lower bound of `R_typed − F` at N = 100: −0.006 (threshold −0.05); of `R_typed − U`: +0.567 (threshold +0.30). Pass |
| 6 | windows of 50: flagged 89.3% of the start models' windows (threshold 80%); 5.5% of the typed arm's repaired models' windows (threshold 10%). Pass. Over the repaired models of every arm (reported): 5.6% |
| 7 | 1,820 distinct policies of repaired models, all audited, 0 faults. Pass |

Reported: prose 19 of 20 repaired; public log 0 of 20.

**What the run does not show.** The guard refused no answer of the typed arm. 68 typed
answers reached it; one removed a precondition (sample 34, the negative precondition
`at(agent, *)` of `Enter`) and was allowed on a witness. Replayed under `v2`, the 20 typed
samples give the same rounds and verdicts from the stored answers. The typed arm's result is
therefore what the first run's protocol gives on 20 new samples, in which the first run's
failure did not occur. The run does not show the guard stopping a bad typed patch, and what
the LLM answers after a refusal of a typed patch was not observed. Where the guard refused:
two answers of the prose arm and answers in 27 rounds of the public-log arm.

**Limits added by the second run.**

- It was made after the first run's result was known, and the guard comes from the test
  domain. It stands beside the first run, not in its place. Over the two runs: 32 typed
  repairs, one model that fails in the task.
- The guard does not cover a start model that already lacks a precondition. The case did
  not occur in this run: no start model lacks a precondition of the joint pull. Compared
  literal by literal with the hand-written structure, 18 literals are absent from the start
  models (12 of `Goto`, 4 of `Inspect`, one of `Enter`, one of `ClearJam`); read from the
  literals and not evaluated, 6 of them are written in another form that is not weaker.
- The guard's text is given to every arm and is computed from true states.
- Two cases that the request count does not see (an answered record that does not match its
  request; a start-model error that is not a transport failure) are stored in neither file.
  Neither is visible in this run: it finished in one invocation without an error in its log
  (not committed), every stored answer is consumed by the replay, and no stored record holds
  an error.
- The second request outside the run: the toy call named above did not return through the
  command-line client and was stopped; a direct request answered. Neither is stored.

**Owner decisions after the second run (2026-12-19).** T10 is closed with both runs reported;
the deviations of the second run are confirmed; DEBT-T10-WEAK-PRECONDITION stays a documented
limit with its cleanup chosen; a rewording of thesis claim 2 is proposed to the supervisor;
deviation 6 and the stricter reading of deviation 13 stand. The decisions and their detail
are in the running record, section "Owner decision (2026-12-19, after the summary of the
second test run)".
