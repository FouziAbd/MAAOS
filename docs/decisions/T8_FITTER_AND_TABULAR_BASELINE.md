# ADR-T8 — The parameter fitter, the tabular baseline, the solver setting and the policy audit

- Status: Proposed (accepted when the T8 pull request is merged)
- Date: 2026-12-15
- Scope: thesis phase T8, gate G-F (`docs/thesis/THESIS_IMPLEMENTATION.md`). Covered by the
  "Thesis exception" (b) in `.claude/rules/v1-scope.md`, whose `pomdp/` list the project owner
  extended on 2026-12-15 to name the parameter fitter, the tabular baseline model and the
  policy audit.

## Context

Until T7 every POMDP condition planned on hand-written true numbers. T7 built a domain where
numbers matter (CoopGrid-Wedge-PO: true model 1.365, the same structure with untrained numbers
0.752, real loop, seeds 0-1999). T8 estimates the numbers from execution data and compares the
result with a tabular model learned from the same data.

Decisions that already bind this phase:

- **LLM proposes, statistics decides** (`docs/thesis/HANDOFF.md`, decision 6): a fitter writes
  the numbers.
- **The fitter counts outcomes from the simulator's true state** (owner, 2026-12-14). Fitting
  from observations only is a later ablation.
- **The fitter and the tabular baseline come before generation** (owner, 2026-12-14).
- Owner decisions of the T8 planning session (2026-12-15) are in the running record.

A throwaway forecast before the phase (2026-12-15, not committed) found that the pinned solver
settings return an unusable policy for some fitted models. Decision 6 and 7 below answer that.

## Decisions

### 1. The data record

`pomdp/fit.py` defines the fitter's only input:

```python
Transition(pre: State, action: str, post: State, observation: str)
Episode(initial: State, transitions: Tuple[Transition, ...])
```

- `State` is `pomdp.ground.State`: the true ground literals, **hidden ones included**. The
  record is privileged; nothing in the runtime reads it.
- `action` is the table action name (`pomdp.ground.GroundAction.name`); `observation` is the
  table observation name (`pomdp.compile.observation_text`).
- Only **executed** calls are transitions. A call that the validation gate rejects takes no
  step and is not recorded.

Records are built outside the runtime, by the evaluation harness (`tests/t8_data.py`), from
what the loop already keeps: `TraceEntry.pre_state` and `TraceEntry.execution.post_state` (the
privileged states) and `pomdp.BeliefTrack.log` (the action and observation names). The recorder
checks that the two line up call by call and fails loudly when they do not. `TraceEntry` is not
changed. This closes DEBT-T6-TRACE by decision.

### 2. The counting rules

`fit_parameters(domain, problem, episodes, *, version) -> FitResult` is generic over the IR.
(The function is not called `fit`: that name would hide the module `pomdp.fit` in the package.) It uses the
IR semantics of `pomdp.reference.ReferenceModel` and shares no code with a hand-written
counter (the tests compare the two). Every `Bernoulli` whose `p` **names a parameter** is a
counting rule; a `Bernoulli` with a rational constant and a `Deterministic` count nothing.

| Where the Bernoulli stands | A trial | A success |
|---|---|---|
| `HiddenPrior(literal, p)` of the problem | every episode | `literal` holds in `Episode.initial` |
| An `OutcomeCase` of a skill | every transition of that skill whose **first** matching case (on `pre`) is this one | `post` equals `apply(pre, action, then_label)` |
| An `ObservationCase` of a channel | every transition of that skill whose first matching case of the channel (on `post`) is this one | the channel's symbol in the recorded observation is `then_label` |

- **Pooling.** Counts are kept per parameter name and summed over every rule that names it
  (`inspect_accuracy` stands in two cases).
- **Unidentified samples.** When the two branches of an outcome Bernoulli give the same
  post-state, the sample says nothing about `p`: it is not counted and is reported.
- **Unexplained samples.** A sample the model gives probability 0 is never counted and never
  dropped silently: the report carries their number and the first few, each with its reason.
  With the true structure there are none (gate item 1 checks 0). T10 uses them as evidence. A
  transition is unexplained when
  - its action name is not an action of the model;
  - its `pre` is a goal state (goal states absorb, so no call executes there);
  - the call is not applicable in `pre`;
  - no branch of positive probability of the matching outcome case produces `post`;
  - no combination of the channels' symbols on `post` produces the recorded observation name.

  An episode whose `initial` is outside the problem's initial-state support is unexplained too,
  and its hidden priors are not counted.
- **What an uncounted sample takes with it.** Nothing of an unexplained transition is counted,
  neither its outcome sample nor its observation samples. An unidentified outcome sample still
  counts the transition's observation samples.
- **The channel symbols** are read by matching the recorded observation name against the names
  the model can produce on `post` (`ReferenceModel.symbols`, `visible`,
  `pomdp.compile.observation_text`), not by parsing text.

### 3. The value rule

For a parameter with prior Beta(a, b), k successes and n trials:

    value = (a + k) / (a + b + n)        # the posterior mean, an exact Fraction

- It is always strictly inside (0, 1), which `ParameterDecl` requires. The maximum-likelihood
  value k / n can be 0 or 1 and would be rejected.
- Every parameter of the fitted IR carries an explicit `value`. With n = 0 it equals the prior
  mean and the report flags `no_data`.
- The report flags `boundary` when n > 0 and k is 0 or n.
- `FitResult` holds the fitted `DomainIR` and, per parameter, successes, trials, value and
  flags, plus the unidentified and unexplained counts.

### 4. The fitted model's identity

The fitted IR is the input IR with the parameter values replaced and every version stamp (the
domain's, its provenance's, the skills') set to the `version` the caller passes. Nothing else
changes; its structure digest is the input's (`pomdp.compile` enumerates states, actions and
observations from the structural support, so indices are stable under refits, ADR T1).

Version labels in T8: `coopgrid-wedge-po-fit-u-d{dd}-n{nnn}` for uniform-exploration data and
`coopgrid-wedge-po-fit-p-d{dd}-n{nnn}` for on-policy data, revision 1.

### 5. The tabular baseline

`pomdp/tabular.py::tabular_tables(structure, rule, episodes, *, label) -> Tables` builds a
**sparse count model** in the tables format, with exact `Fraction`s. `rule` is a `RewardRule`
(the step reward, the goal reward, one skill amount per table action), built by
`reward_rule(grounding)` from typed data (`GroundAction.skill`, `ProblemIR.rewards`); no action
name is parsed.

**Given** (from `structure`, compiled tables of the IR whose numbers are not read, and from the
problem's `RewardModel`): the state, action and observation lists; which (state, action) rows
are rejected calls or goal rows (the no-op rows) and the observation rows of the no-op states;
the terminal states; the discount; the reward rule (step, per-skill amount, goal on arrival).

**Learned**, as empirical frequencies of the same episodes the fitter reads:

- every transition row of an executed (state, action);
- every observation row of an (action, post-state) reached by an executed call;
- the initial distribution.

**Defaults for what was never seen:** an unvisited (state, action) stays where it is; an
unvisited (action, post-state) reads uniformly over all observations. `R[s][a]` follows the
compiler's rule with the learned arrival probability.

**Details fixed while building it (2026-12-15):**

- The records carry no no-op bit. A pre-state is counted under its executed copy, the executed
  and the no-op copy of a state share the learned row, and successors are executed copies.
- `structure` must be exact: the output of `pomdp.compile_tables`. Tables read back from JSON
  hold floats and are refused, because the kept no-op rows and rewards would not be exact.
- At least one episode is required. The initial distribution is learned, so with no episode
  there is no model; the structure's initial support is not among the given facts.
- Refused with `ValueError`: a state, action or observation name the lists do not contain; a
  transition recorded on a no-op row; a reward rule over other actions.

The tables' `model` block holds `baseline` (`maaos-tabular-count/1`), `label`, `episodes` (the
count), `episodes_digest` (sha256 of the episodes in a canonical form) and `rewards` (the rule),
so `AlphaVectorPolicy.check` binds a policy to its data. It holds nothing of `structure`: the
true and the untrained model as `structure` give equal tables, `model` block included, which
is the test that the structure's numbers are not read.

This baseline is generous: it is told the state space, applicability and the rewards. It is
not told that outcomes factor through five parameters.

*Rejected:* a Dirichlet-smoothed model over all states and observations, the textbook form.
Its tables are dense; in the forecast one such model (5 episodes) took 239 s to solve and gave
1146 alpha vectors. A step cap would make the solver budget a confound of the comparison.

**A consequence, reported and not gated:** an observation the count model never saw has
probability 0, so the belief is refuted and the loop halts with `UNEXPECTED_OUTCOME` (ADR T6).
In the forecast 456 to 1107 of 2000 episodes halted at 5 episodes of data and none from 50.

### 6. The solver setting for fitted models

`julia/solve_many.jl` solves every `*.tables.json` of a directory in one Julia process with
the settings of `julia/solve_tables.jl` **and `prunethresh=Inf`**, which switches off
NativeSARSOP's `prune_alpha!`. It solves each model twice and fails if the two differ, as
`solve_tables.jl` does, and records the setting in the policy's `solver` block. The policy
format `maaos-alpha-policy/1` is unchanged.

Why. In the forecast `julia/solve_tables.jl` returned, for 2 of 24 fitted models, an
alpha-vector set with no usable `Enter` vector although `value_b0` looked normal (1.34 and
1.49). In the loop one faulted in every episode ("no alpha vector belongs to an allowed
action") and the other walked in and out of the door until the budget ended.

- `prune_alpha!` keeps a vector only if it is maximal at an unpruned belief node of the search
  tree (or within `delta` of one). The vectors the policy needs after the door opens can lose
  that test.
- `delta` from 0.1 down to 1e-6 changed nothing: 0 `Enter` vectors each time.
- With `prunethresh=Inf` both models keep 2 `Enter` vectors at the same `value_b0` and earn
  1.3636 and 0.8009. Strict-dominance pruning stays on.
- The true and the untrained model re-solved this way earn exactly the T7 returns (1.3648 and
  0.7516 on seeds 0-1999).

`julia/solve_tables.jl` and the committed T5-T7 artifacts are not changed (DEBT-T8-PRUNING).

As built (2026-12-15): the `solver` block records `"prunethresh": "Inf"` (a string, JSON has
no `Inf`). The script stops at the first model whose two solves differ or that fails to solve;
it does not skip one. The 280 models of stage A solve in one call in about 3 minutes.

*Rejected:* a one-step lookahead over the pruned vectors. It repaired one of the two models
and made the other worse (it then shook the door for the whole episode), because the pruned
set is no longer a sound value function where the vectors are missing.

**Amendment 1 (project owner, 2026-12-15): a stopping rule on live belief nodes.**
`julia/solve_many.jl` runs NativeSARSOP's own iteration (`sample!`, `backup!`, `prune!`),
written out in the script, with one more stopping condition: a solve stops before an iteration
when its search tree holds more than **2,000 live (unpruned) belief nodes**. This is the
belief count NativeSARSOP prints in its own log. The other two conditions are unchanged (500
steps; a gap of at most 1e-6 at the root), and the policy is built from the tree as the
solver's `solve` builds it.

Why. The first stage-B run stopped on one model (stream 19, fitted on its first 10 on-policy
episodes: a wedged door that almost never clears, no data on inspection). On that stream's
models the lower bound is final by iteration 180, the upper bound closes slowly, and the tree
grows: 12,278 live nodes at iteration 460, about a second per iteration, until the machine ran
low on memory. The trace is the same with alpha pruning on and off. NativeSARSOP has no
deterministic work limit besides the step cap.

Measured before the rule was adopted (the reviewer's throwaway script, 2026-12-15):

| Check | Result |
|---|---|
| The written-out loop without the rule, on the 280 stage-A models | every policy equal to the committed solve (alpha vectors and `value_b0`) |
| Largest live-node count in any stage-A solve | 765 (median 174), so the rule does not fire in stage A |
| The rule on stream 19's first two models | stops at iterations 243 and 278, in about 2 s and 1.5 GB |
| The same two models with a limit of 5,000 | the same `value_b0` (0.916834 and 1.102221); the first equals the 500-step solve's |
| The other 38 stage-B models solved in the first run | unchanged |

What is recorded. A policy whose solve the rule stopped carries a top-level `stopped` record
beside its `solver` block: the rule, the limit, the live nodes, the iterations done and the
two bounds at the root. A policy that was not stopped is byte for byte what the script wrote
before, so the stage-A files do not change; for those the limit is recorded in the script
only. A stopped policy is a valid lower bound with a wider gap. It goes through the audit of
decision 7 like every other policy.

Cost. The loop calls functions that NativeSARSOP 0.1.4 does not export (`SARSOPTree`,
`root_diff`, `sample!`, `backup!`, `prune!`) and reads `tree.b_pruned` and `tree.Γ`. The
Manifest pins the version, and the opt-in byte-for-byte regeneration of stage A is the check
that the loop is still the solver's (DEBT-T8-SOLVER-LOOP).

*Rejected:* a wall-clock limit (the policy would depend on the machine); a lower step cap (122
of the 280 stage-A solves end at the 500-step cap, so it would change stage A); skipping the
model (a hole in the curve that depends on the machine's memory).

As built (2026-12-16): `const MAX_LIVE_BELIEFS = 2000` and `solve_with_rule` in the script. A
solve counts as stopped only when the rule ended the loop, that is when the step cap and the
precision condition still held and the tree was above the limit. The two solves of a model
must also agree on the stop record.

- Stage A regenerated with the rule is byte for byte the committed stage A
  (`learning_curves.json` and the 14 policies): the implementer's run and the reviewer's.
- In stage B the rule stopped 12 of the 140 solves, in streams 3, 16 and 19, after 205 to 376
  iterations and with gaps of 0.0008 to 0.027 at the root. A round's 20 models solve in about
  23 s and at most 2.3 GB.

### 7. The policy audit

`pomdp/simulate.py` simulates a `pomdp.BeliefPlanner` on **its own tables** with a seeded
generator: a start state drawn from `b0`, the exact belief update of `pomdp.belief`, the
planner's `best_action` among the actions that are applicable in the sampled state (the rows
that do not lead to a no-op state), at most 50 calls per episode (the loop's default budget).
It returns the mean discounted return, its standard error, the number of planner failures and
the number of episodes that ran into the cap.

A policy **passes** when no episode had a planner failure and
`|mean − value_b0| ≤ 3 SE + 0.01`, over 2000 episodes with a fixed seed. The signed difference
is reported. Every policy of the learning curves is audited before it is evaluated; a failed
audit is a solver failure and is reported as one, never repaired by hand.

The functions are `simulate_policy(tables, planner, *, episodes, max_calls, seed)` and
`audit_policy(tables, policy, ...)`. A planner failure is a `ValueError` from `best_action`;
it ends the episode, which keeps the return it had and counts in the mean. An episode is
capped when it is not in a terminal state after `max_calls` calls.

The rule has two sides because the two directions mean different things. A mean **below**
`value_b0` is a policy that does not earn its own model's value: the vectors it needs are
missing. A mean **above** `value_b0` is a solver that stopped before its lower bound was
tight.

Checked on 2026-12-15 (2000 episodes, seed 0):

| Policy | Mean | SE | `value_b0` | Difference | Result |
|---|---|---|---|---|---|
| Committed true-model policy (T7) | 1.3691 | 0.0114 | 1.3701 | −0.0010 | passes |
| Committed untrained policy (T7) | 1.3490 | 0.0094 | 1.3579 | −0.0089 | passes |
| Forecast, broken policy 1, pinned settings | −0.3084 | 0.0068 | 1.3421 | −1.6505 | fails, 1995 planner failures |
| Forecast, broken policy 2, pinned settings | −0.7866 | 0.0043 | 1.4853 | −2.2720 | fails, 2000 episodes capped |
| The same two models, `prunethresh=Inf` | 1.3338, 1.4793 | 0.0108, 0.0074 | 1.3421, 1.4853 | −0.0084, −0.0060 | pass |

All 18 forecast policies solved with `prunethresh=Inf` pass (structured fits and sparse count
models). The three dense Dirichlet models of the rejected baseline (decision 5) fail upward,
by +0.11 to +0.13: the solver hit its step cap. The forecast files are not committed; the
first two rows are tests (`tests/test_t8_audit.py`).

In the door domains applicability depends on observable facts only, so "applicable in the
sampled state" is what the loop's validation gate computes.

**A third cause of an upward difference (stage B, 2026-12-16).** The audit cuts an episode at
50 calls. A policy can give up in its own model: stream 19's fitted model says that a wedged
door clears with probability 2/47, so its policy pulls a wedged door for ever and does not
shake it. About 5% of its simulated episodes never end, and the cap drops what they cost
after call 50, so the simulated mean is too high. One of the 140 stage-B policies fails the
audit this way, the one of stream 19 at N = 200:

| Episode cap | Mean | SE | Episodes at the cap |
|---|---|---|---|
| 50 calls (the audit) | 1.2384 | 0.0109 | 97 |
| 100 | 1.2058 | 0.0130 | 114 |
| 200 | 1.2102 | 0.0131 | 106 |
| 400 | 1.2095 | 0.0132 | 106 |
| 800 | 1.2009 | 0.0135 | 112 |

Its `value_b0` is 1.1914 and the solver's upper bound at the root is 1.2081 (the rule of
decision 6, amendment 1 stopped this solve). The audit's difference is +0.0470 against a limit
of 0.0427. With a longer cap the mean is inside the solver's two bounds to within one standard
error. The audit rule is not changed, and the failure is reported as a failed audit. The rows
above are a reviewer's check, not a test: stream 19's policies are not committed.

### 8. The tables guard

`pomdp.BeliefTrack` stamps the identity of its tables (their `model` block) into every
`pomdp.BeliefState`. `pomdp.PomdpServices` refuses, in `plan` and in `monitor_observation`, a
belief state stamped by other tables than its own binding's. The refusal is a mis-composition
and travels the loop's existing typed-fault paths. A composition whose services and track
share one binding is unaffected; the T5-T7 tests and their numbers do not change.

As built (2026-12-15):

- The stamp is `BeliefState.tables_id`, the `model` block as sorted pairs
  (`pomdp.track.tables_identity`). Only `BeliefTrack.state` sets it; a state built anywhere
  else carries none and is refused too.
- `plan` answers `PlannerFailure`. The loop does not catch an exception that leaves `plan`, so
  raising would crash the run. The failure becomes a `PLANNER_COMPUTATION_FAILURE` fault: the
  run ends `FAULTED` at the first decision and no call executes.
- `monitor_observation` raises `ValueError`, which the loop wraps as an
  `EXECUTOR_MONITOR_PROTOCOL_FAILURE` fault, as it does for `monitor` (ADR T6).
- The message names both `model` blocks. `evaluate` and `predict` read only the observable
  projection and are not guarded.
- Two tables with equal `model` blocks are not told apart; this is the binding strength of
  `AlphaVectorPolicy.check`.

T7's review found a half-composed condition that ran without any report (ADR T7, decision 6).
T8 composes one model per fitted parameter set, so the same mistake would be easy to make.

### 9. The compositions of the wedge domain

`domains/cooperative_grid_wedge_po` gains, beside the unchanged `composition(...)`:

- `composition_for(tables, planner, version)`: the services and the track of one model, bound
  to the same tables. An `AlphaVectorPolicy` is checked against the tables first, so a policy
  solved from other tables is refused when the composition is built;
- the **blind script** baseline for k = 1, 2, 3, `blind_script(k)`: walk both agents to the
  handles, pull; after a failed pull shake k times, then pull again; enter when the door is
  open. It decides from the applicable calls and the public history (the action and
  observation names in `BeliefTrack.log`) only, never from the authoritative state. It answers
  the limit of ADR T7: the twin + `advisory_two_track` baseline is timed by the hidden state.

As built (2026-12-15), the script reads less than it may: the calls it is offered and the
action names of the history. A pull has failed when the pull is offered again and no `Enter`
is offered (the twin offers `Enter` only through an open door). The shake is the call
`recover` advises. It runs through the same loop as every other condition, as a
`BeliefPlanner` that ignores the belief; its track updates on the true tables. It never
inspects, and it shakes a free door whenever a pull fails on one, which the T7 baseline never
does.

### 10. Where the data comes from

Both learners read the same episodes.

- **Stage A (gate G-F):** uniform random applicable calls through the real loop — a random
  `BeliefPlanner` behind `PomdpServices` under `BeliefAwarePolicy`, with the belief on the
  untrained tables. 20 streams of 500 episodes; dataset d at N is the first N episodes of
  stream d. Each episode has its own seeds (backend and planner), so any episode can be
  regenerated alone.
- **Stage B (reported):** the current fitted model's own solved policy collects the next
  batch, starting from the untrained model. Structured fitter only. Fixed before the run
  (2026-12-15): the rounds are the grid points. The committed untrained policy collects
  episodes 0-4 of each stream; the model fitted on the first 5 episodes collects episodes 5-9;
  and so on, until the model fitted on 200 episodes collects episodes 200-499. Every model is
  fitted on all episodes of its stream so far, solved with decision 6 and audited with
  decision 7. Labels `coopgrid-wedge-po-fit-p-d{dd}-n{nnn}`. Stream d, episode e runs on
  backend seed `500_000 + 10_000 * d + e`; the policy is deterministic, so there is no planner
  seed.
  **Completed on 2026-12-16.** The first run (2026-12-15) stopped in round 1: one stream's
  model made the solver's belief tree grow until the machine ran low on memory, with alpha
  pruning on and off alike. With the stopping rule of decision 6, amendment 1 the run takes
  about 4 minutes. As built (`tests/t8_on_policy.py`): each round's 20 tables are written to
  `WORKDIR/n{nnn}/` and solved by one `solve_many.jl` call; a collection episode that faults
  stops the run; a failed audit is recorded on its point and does not stop the run; the result
  is `docs/thesis/results/t8/on_policy_curves.json` (`maaos-t8-on-policy-curves/1`) with the 7
  policies of stream 0; its references are the true and the untrained model.
- Collection seeds are disjoint from the evaluation seeds 0-1999 and from each other. Stage A,
  stream d, episode e: backend seed `100_000 + 10_000 * d + e` on the wedge domain
  (`300_000 + ...` on CoopGrid-Jam-PO, which the fitter tests also read); the random planner's
  seed is the backend seed plus 1,000,000 (`tests/t8_data.py`).

## Limits

- **True-state counting needs a simulator.** The fitter reads hidden facts. It says what the
  numbers are worth once the structure is right; it is not a method for a real robot.
- **Coverage, not volume, limits the fit under uniform exploration.** A wedged door is rare:
  in the forecast one stream had 0 wedged shakes in its first 20 episodes.
  `wedged_shake_success` then stays at 1/2 and the policy pulls blind. The `no_data` flag says
  so; the curve is not monotone below 50 episodes.
- **Differences below about 0.01 are solver noise.** In the forecast fitted models at 100
  episodes and more earned +0.0045 [+0.0002, +0.0095] more than the committed true-model
  policy.
- **The audit simulates on tables, not through the loop.** It detects a policy that does not
  earn its own model's value. It does not replace the evaluation on the backend.
- **Stage B is greedy.** No exploration bonus is added in T8; what stage B shows is the
  owner's to act on. Measured: no stream ever inspects, `inspect_accuracy` never gets data,
  and the curve levels off 0.098 below the true model (the running record, "Stage B").
- **A solve ends at a cap more often than it converges.** 122 of the 280 stage-A solves stop
  at the 500-step cap, in at most 2.5 s each and with at most 765 live belief nodes. The
  live-belief rule (decision 6, amendment 1) stops 12 of the 140 stage-B solves with gaps up
  to 0.027. Such a policy is a valid lower bound, not a converged one.
- **The audit cuts episodes at 50 calls.** For a policy whose episodes do not end in its own
  model the simulated mean is too high (decision 7, the third cause).
- **The intervals of gate items 3 and 4 are over datasets.** The 2000 evaluation seeds are
  fixed. A reviewer's check that resamples the seeds as well gives [−0.0440, −0.0040] and
  [+0.0864, +0.1433] at N = 100.

## Debt

- **DEBT-T6-TRACE — closed by decision 1.**
- **DEBT-T8-PRUNING (new).** The committed T5-T7 policies were solved with alpha pruning on.
  Their gates verify them (G-W3, G1, G-D), and the true and untrained wedge models re-solved
  without pruning give the same returns, but the setting can drop needed vectors. Cleanup:
  re-solve them with the T8 setting when extension package X2 (the opt-in Julia CI job)
  regenerates artifacts.
- **DEBT-T8-SOLVER-LOOP (new, decision 6, amendment 1).** `julia/solve_many.jl` writes out
  NativeSARSOP's iteration and so depends on functions and fields that version 0.1.4 does not
  export. Cleanup: at the next NativeSARSOP upgrade regenerate stage A byte for byte before
  anything else; if the solver gains a deterministic work limit, use it and delete the loop.

## Code impact

New: `pomdp/fit.py`, `pomdp/tabular.py`, `pomdp/simulate.py`, `julia/solve_many.jl`,
`tests/t8_data.py`, `tests/t8_learning.py`, `tests/test_t8_fitter.py`,
`tests/test_t8_tabular.py`, `tests/test_t8_audit.py`, `tests/test_t8_compositions.py`,
`tests/test_t8_learning_curves.py`, `tests/t8_on_policy.py`, `tests/test_t8_on_policy.py`,
`docs/thesis/results/t8/`.

Changed, additively: `pomdp/track.py`, `pomdp/services.py`, `pomdp/__init__.py`,
`pomdp/reference.py` (one public method, `ReferenceModel.first_case`, which the fitter uses),
`domains/cooperative_grid_wedge_po/__init__.py` and its README, `julia/README.md`,
`tests/t7_evaluation.py` (the measurement of a built loop extracted into `measure`).

Not changed: `runtime/`, `shared/`, `kit/`, `app/`, `domain/`, `symbolic/`, `nl/`, the three
other domain packages, `TraceEntry`, the T5-T7 tests and artifacts, `julia/solve_tables.jl`.

## Evidence

Gate G-F and the measured numbers are in `docs/thesis/THESIS_IMPLEMENTATION.md`, "Phase T8".
