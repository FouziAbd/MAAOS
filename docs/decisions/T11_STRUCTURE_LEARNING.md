# ADR-T11 — Structure learning: injected dependencies, LLM proposals, selection by held-out likelihood

- Status: Proposed (accepted when the T11 pull request is merged)
- Date: 2026-12-20
- Scope: thesis phase T11, gate G-S (`docs/thesis/THESIS_IMPLEMENTATION.md`). Covered by the
  "Thesis exception" (b) in `.claude/rules/v1-scope.md`, whose `pomdp/` list the project owner
  extended on 2026-12-20 to name the structure view and the selection.

## Context

Thesis claim 4: LLM-proposed structural hypotheses combined with statistical model selection
recover an injected missing dependency, measured by structural precision and recall
(supervisor plan, sections 4.4 and 15.3). The schedule's row for it: inject a missing
dependency, the LLM proposes candidates, held-out likelihood or BIC selects.

Addition 2026-12-20: the sentence above is the thesis plan's summary. The text of the cited
sections, and what in this phase comes from them, is in Amendment 3.

What T10 already gives:

- The repair loop (`pomdp/repair.py`): the LLM proposes one typed patch per round; a patch is
  committed when the held-out log-likelihood improves by more than `1/2 (k_new - k_old) ln n`
  and no more held-out steps are unexplained; otherwise it is rolled back.
- A repair request holds the interface, the current model, the fit report, the evidence and
  the history. It holds no description. T10's control row (one fixed wrong model, repaired 20
  times per arm) is therefore an injected-dependency experiment with one injection.
- No structure measure that fits the claim. `tests/t9_curves.edges` reduces literals to
  predicate names and counts an outcome that no case reaches.

Decisions that already bind this phase:

- **LLM proposes, statistics decides** (`docs/thesis/HANDOFF.md`, decision 6).
- T10's repair prompt and protocol are frozen: prompt version `v3` (the instructions of `v2`
  and the precondition guard), six rounds, the options of `tests.t9_live.repair_options`, the
  gated model `gemma4:31b-cloud`.
- The owner decisions of the T11 planning session (2026-12-20) are in the running record: T11
  is structure learning with a gated live run on new injections; the plan's fallback applies
  to BoxPush-PO-lite; two T10 debts are handled in this phase.

## Decisions

### 1. The edge set of a model

`pomdp/structure.py` computes the edges of a model from its meaning, not from its wording.

Inputs: a model (domain and problem), a set `U` of literal states, and a list `A` of ground
action names. For the scores against the true model, `U` is the true model's reachable literal
states and `A` its ground actions (`tests.t9_curves.true_universe` on CoopGrid-Wedge-PO; the
same construction on CoopGrid-Jam-PO r2).

- **Stand-in values.** The model's parameters, sorted by name, get the values 1/3, 1/5, 1/7,
  1/11, ... (one over the odd primes in order). Declared values and priors are not read. No
  two stand-ins are equal, none is the complement of another, and none is 0, 1/2 or 1, so two
  probabilities are equal exactly when they name the same parameter on the same side.
- **Targets**, for a ground action `a`, each with a value at a state:
  - `applicable`: whether the model allows `a` in the state (false when the model has no such
    ground action).
  - `change:X`, for every ground literal `X` of a fluent predicate: the probability that the
    call changes the truth of `X` (0 when the call is not applicable).
  - `obs:c`, for every observation channel `c`: the distribution of the channel's symbol when
    the state is read as the state after the call (`ReferenceModel.symbols`), symbols with
    probability 0 left out.
- **Parents.** For an action and a target, take every pair of states of `U` whose values
  differ, and the set of literals in which the two states differ. A literal is a parent when it
  belongs to a minimal such set (no other differing pair differs in a strict subset of it).
- **Edge**: (action name, target, parent literal).

Why minimal sets and not single literals: a place is spread over several literals, and some
literals never change alone inside `U` (an agent is in the goal only when the door is open).
With minimal sets such a dependency is still seen, and its confounded literals are named
together. For independent facts a minimal set is one literal.

What the edge set does not depend on: the order of cases that cannot both hold, outcome
labels, an outcome that no case reaches, parameter names, parameter values.

Limits of the view: an edge is counted once per ground action, so a dependency of a skill
with symmetric groundings counts several times; a dependency on states outside `U` is not
seen.

### 2. Scores

With `E` the edges of a model and `E*` those of the true model, both over the true `U` and `A`:

- precision `|E ∩ E*| / |E|`, recall `|E ∩ E*| / |E*|`, the missing and the extra edges;
- a model is **recovered** when `E = E*`;
- for a trajectory that starts from an injection `I`: the **target edges** are `E* − E(I)`;
  the added edges are `E(final) − E(I)`; target recall is the share of the target edges among
  the added ones; added precision is the share of the added edges that are in `E*` (not
  defined when nothing was added, and then reported as "no change");
- an **applicability edge** is an edge whose target is `applicable`.

The table-equality check of T10 (`true_structure` in `tests/t10_repair.py`) is reported beside
"recovered". It is stricter in one way (two parameters where the true model has one are not
equal tables) and blind in another (it is computed on fitted numbers).

### 3. Injections

An injection is the hand-written true structure with one dependency removed. It is built by
code from the fixtures, as `tests.t10_repair.control_document` is, with the interface's
placeholder version and provenance.

Development domain, CoopGrid-Jam-PO r2:

| Id | Skill | What is removed |
|---|---|---|
| J1 | `ClearJam` | the `jammed` case of the `rattle` channel: one reading distribution in every state |
| J2 | `CooperateOpen` | the `jammed` outcome case: one pull probability in every state |

Test domain, CoopGrid-Wedge-PO, candidates for the gated list:

| Id | Skill | What is removed |
|---|---|---|
| W1 | `Inspect` | the `jammed` case of the `indicator` channel |
| W2 | `CooperateOpen` | the `open(door)` case of the `status` channel: the status is always `fail` |
| W3 | `Goto` | the first refusal case (agent A to `handle_right` while B is at `handle_left`) |
| W4 | `Goto` | the literal `not at(agent, goal)` in both refusal cases (the r1 model that T5 corrected) |
| W5 | `Goto` | the `at(agent, place)` case of the `status` channel: the status is always `fail` |
| W6 | `Enter` | the effect that deletes `at(agent, *)`: the agent stays at its old place too |
| W7 | `Goto` | the effect that deletes `at(agent, *)` |

Reported rows, never gated: W8, no hidden prior for `jammed`; W9, `ClearJam` without its
`jammed` case and without `shake_success` (the kind of omission T10 used for development, on
the test domain).

**The rule for the gated list** (gate item 3), applied by code before any call:

1. the injection is a valid document (`pomdp.generation.check_document` and `accept`);
2. it has at least one target edge;
3. it is **visible**: fitted on the evidence episodes it has evidence
   (`pomdp.repair.evidence_for` is not `None`), the pool rejects it (`pomdp.repair.repaired`
   is false), and the patch that restores the true skill is committed by
   `pomdp.repair.commit`;
4. it is **new**: no stored round of a T10 run (`t10dev1`, `t10dev2`, `t10test1`, `t10test2`)
   added one of its target edges. A round adds an edge when the model before the round lacks
   it and the round's patched model has it, whatever the round's verdict. The stored models
   are read on their own domain's `U`; edges are matched by name.

A candidate that fails rule 4 only is run as a reported row. A candidate that fails rule 1, 2
or 3 is listed with the reason and no call is made for it. The wedge mechanism in any form
(T10's test omission, the control, `never_wedges`, `one_shake`) is never a candidate.

Injections that remove a precondition are listed as not visible, with the numbers that show
it, and no call is made: exploration data hold only applicable calls (DEBT-T10-WEAK-PRECONDITION).

### 4. Trajectories

A trajectory is one run of `pomdp.repair.repair` from an injection: prompt `v3`, the typed
arm, at most six rounds, sample `k` (temperature 0.7, seed `k`, thinking on). The data are
T10's: on the test domain the evidence is stream 0, episodes 0-99, the held-out set is streams
1-19 and the pool is all 10,000 episodes; on the development domain T10's split of the 400
pilot episodes.

`pomdp/repair.py`, `pomdp/generation.py` and `pomdp/fit.py` are not edited. The first sentence
of the instructions says the current model was written from an incomplete description. It
stays as it is: the wording is frozen, and T10's control row used it the same way.

### 5. Selection

For the final models of one injection:

- **Score**: the held-out log-likelihood of the model fitted on the evidence episodes
  (`pomdp.repair.held_out`), minus `1/2 k ln n`, with `k` the number of declared parameters
  and `n` the number of held-out transitions. Rounded to 6 decimals.
- **Top set**: the final models with the highest score.
- **Selected model**: in the top set, the model with the fewest edges changed from the
  injection (added plus removed), then the lowest sample. For this count both edge sets are
  computed over the literal states recorded in the pool and the ground actions of the
  interface, so the selection reads no true model.

Exact ties are expected and are reported: in the five stored T10 rows read at planning time,
11 to 17 of the 18 to 20 final models share the top score, because exploration data cannot
separate models that differ only where no call was recorded.

### 6. Readings without an LLM call

Reported, from committed files only:

- every stored T9 and T10 model under the edge view (the development reading), with the
  agreement between "recovered" and T10's table equality;
- for every candidate: the smallest T8 data size at which it has evidence, over the 20
  streams;
- whether the evidence alone names a target literal (a flagged pair of kind 2, or the state of
  an example of kind 1);
- every valid proposal applied without the commit rule, against the committed result; the
  rolled-back patches and the edges they would have added;
- the selection with held-out sets of fewer streams.

### 7. Protocol

- **Development data**: every stored T9 and T10 answer and model; the run `t11dev1` (J1 and
  J2, samples 1-5, at most 60 requests). The metric's details and the wording may change from
  development data only. A wording change is a new prompt version by an amendment, at most
  one, and the T10 replays stay as they are.
- **Test data**: the run `t11test1` on the gated list and the reported rows, samples 1-10, at
  most 300 requests, gated rows first, reported rows only inside the budget. It is made once
  by the main session. The gated list, the manifest and the prompt hashes are committed before
  its first call; the raw replies are committed before the result is computed.
- **Thresholds** are those of gate G-S in the running record, fixed on 2026-12-20 before any
  T11 code. The forecasts of items 4 to 6 were made with table equality in place of the edge
  view. The development reading recomputes them with the edge view on T10's control rows. If
  item 5 or 6 is below its threshold there, the phase stops before `t11dev1` is prepared and
  goes to the owner. No threshold moves.
- **Stop rules**, each to the owner: fewer than 4 injections on the gated list; the
  development reading above; fewer than half of the development trajectories recovered.
- Cost: three probe requests are made before the test run and the measured seconds and tokens
  per request are reported to the owner.

### 8. Where things live

- `pomdp/structure.py`: the edge set, the scores, the selection. Standard library, `shared`
  and `pomdp`; no LLM library.
- `tests/t11_structure.py` (harness, not a test module): the injections, the rule of decision
  3, the runs (through `tests.t10_repair`'s loop and store), the readings of decision 6.
- `docs/thesis/results/t11/`: `development.json`, `injections.json`, `replies/<run>/`, and one
  result file per run. Every result file is a pure function of committed files, with no
  timestamp, path or host name.

## Limits

- One domain family, two small door domains, single dependencies.
- The evidence comes from true states of a controlled exploration phase, as in T8 to T10.
- The trajectories start from the true structure minus one dependency. A model with several
  errors at once is T10's case, not this one.
- T11 measures structure and held-out likelihood. It solves no policy and measures no return;
  that repaired models perform is T10's result.
- The gated list can only hold dependencies the exploration data can see. Preconditions are
  outside it.
- Ties in the score are broken by the size of the change, not by data.

## Debt

None is opened by the plan. The two T10 debts handled in this phase are recorded in
`docs/decisions/T10_REPAIR.md` (Amendment 7 and "Debt").

## Code impact

- New: `pomdp/structure.py`; `tests/t11_structure.py`; `tests/test_t11_*.py`;
  `docs/thesis/results/t11/`; `tests/t10_quiet.py`, `tests/test_t10_quiet.py`,
  `docs/thesis/results/t10/repaired_quiet.json` (ADR T10, Amendment 7).
- Changed: `tests/test_t10_results2.py` and, if it has the same gap, `tests/test_t10_results.py`
  (the round digest); `tests/t10_repair.py` only if the harness needs a parameter T11 lacks,
  additively and with unchanged defaults; `.claude/rules/v1-scope.md`, `CLAUDE.md` (the
  structure view); `docs/thesis/THESIS_IMPLEMENTATION.md`, `docs/thesis/HANDOFF.md`,
  `docs/refactor/NEXT_DOMAIN.md`; `docs/refactor/REFACTOR_STATUS.md` (pin).
- Not changed: `runtime/`, `shared/`, `kit/`, `app/`, `domain/`, `symbolic/`, `nl/`, the domain
  packages, `julia/`, `pomdp/repair.py`, `pomdp/generation.py`, `pomdp/fit.py`,
  `tests/t10_curves.py`, the T5-T10 artifacts and result files.

## Amendments

A change from development data, and the gated list, are recorded here before the run they
govern.

### Amendment 1 (2026-12-20): the first development reading; the action list; companion counts

Written after the first development reading (`docs/thesis/results/t11/development.json`,
decision 6), before the harness of the runs is written and before any call. The numbers below
were read from that file by the main session; the guard reading and the count for point (b)
were run by the main session.

**What the reading shows.**

- Gate item 2 holds as traced. The true models have 151 edges (CoopGrid-Wedge-PO, 20 states)
  and 137 (CoopGrid-Jam-PO r2, 19 states). Three rewrites without a change of meaning have
  precision 1 and recall 1 on both. Recall: `one_shake` 149/151, `never_wedges` 147/151,
  `inspect_anywhere` 145/151, T10's control 143/151, the typed sample 4 of `t10test1` 148/151
  (precision 74/89). The r1 model of CoopGrid-Jam-PO has recall 133/137; its four missing
  edges name `at(agent, goal)` together with `open(door)`, as the minimal-set rule intends.
- **"Recovered" is easier than the table equality the gate's forecasts were made with.** On
  the control rows of `t10test1`: typed, 20 of 20 final models are recovered and 13 have the
  true tables; prose, 20 of 20 and 11. Over the four T10 runs, 127 of 281 stored final models
  are recovered and 91 have the true tables; no model has the true tables without being
  recovered.
- So item 4 reads 20 of 20 on the typed control row, where the forecast said about 65%. Items
  5 and 6 hold on both control rows and say little there: when every final model is recovered
  they cannot fail. The tie-break of decision 5 has not acted on real data: all 40 control
  finals differ from the control in 8 edges, and the selected model is the lowest sample of
  the top set.
- The score separates what the edge view does not. With n = 199,717 held-out transitions, the
  control finals with 5 parameters score -28077.656646 and form the top sets (13 typed, 12
  prose); those with 6 parameters score -28155.718161. The top sets hold 13 of 13 (typed) and
  11 of 12 (prose) models with the true tables.

**What "recovered" does not see** (limits, added to "Limits"):

1. a parameter where the true model has a certainty: the parents are the same;
2. a precondition on a static fact, when the grounding it would allow is never applicable in
   `U`. The selected model of the prose control row (sample 2) is such a model: its first
   patch removed `handle(place)` from `ClearJam`;
3. anything outside `U` (already in decision 1).

**Decisions.**

- (a) The definition of "recovered" and every threshold of gate G-S stay as they are.
- (b) **The action list.** `A` is every typed grounding of the interface's skills over the
  interface's objects (20 names on CoopGrid-Wedge-PO, 18 on CoopGrid-Jam-PO), in place of the
  true model's ground actions (16, 14), for the scores and for the count of decision 5. A
  model that drops a static precondition then gets edges for the grounding it newly allows,
  when that grounding is applicable somewhere in `U`. On the stored data nothing moves: the
  true edge sets are the same, and 0 of the 281 stored final models change their edge set.
- (c) **Companion counts**, reported beside the gated items and never gated. For items 4 and
  5, per gated injection and pooled: the recovered final models, and the selected model, that
  have the true tables (T10's table equality), and those with the true number of parameters.
  For item 7: the final models whose written preconditions (positive and negative, per skill,
  as sets) differ from the true model's.
- (d) **Item 7 under the guard.** Prompt `v3` refuses a patch that removes a precondition
  which no recorded call violates. The data record only applicable calls of the true model,
  so no recorded call violates a true precondition, and every gated injection keeps the true
  preconditions. The guard reading of `t10test1` gives the stored patch named in limit 2 a
  guard line (control/prose, sample 2, round 1; committed under `v2`). Item 7 is expected to
  hold by this construction; the count of (c) checks that it did.
- (e) **The development file** also records: the number of parameters and the precondition
  comparison of (c) for every stored final model; the number of samples without a stored
  final model; and the scores and top sets of the typed rows that start from LLM-written
  models (`t10test1`, `t10test2`), where recovered and other models are mixed (5 of 18 and 9
  of 20 recovered). Those rows have no selected model: their samples start from different
  models, so decision 5's count from one injection is not defined.

**The file after (b) and (e)** (regenerated the same day; read by the main session):

- The four T10 runs hold 300 repair samples; 281 have a stored final model and 19 do not (all
  in `t10test1`).
- The 36 final models that are recovered without the true tables: 33 have more parameters than
  the true model and the true preconditions as written; 1 has the true number of parameters
  and a written precondition that differs (limit 2 above); 2 have both; none is unexplained.
- The mixed rows. Typed row of `t10test1`: 18 final models, 5 recovered; the top set has 11
  models, 4 of them recovered. Typed row of `t10test2`: 20 final models, 9 recovered; the top
  set has 12, 7 of them recovered. On both rows the best model that is not recovered has the
  same score as the best recovered one (-28077.656646), and every top-set model that is not
  recovered differs from the true model in a written precondition. This is the limit T10
  recorded (DEBT-T10-WEAK-PRECONDITION) seen through the score: exploration data hold only
  applicable calls, so the held-out likelihood cannot separate a model with a weaker
  precondition from the true one. It does not arise from an injection of decision 3, which
  keeps the true preconditions, under the guard of point (d); item 6 and the count of (c)
  check that on the test run.

**Made exact after the independent read of S1** (2026-12-20; the reviewer rebuilt the edge
sets of the fixtures, the known cases and the 281 stored final models with its own evaluator
and found them equal):

- Goal states are read like any other state of `U`. The view reads what the skills say, not
  where an episode ends; the reference evaluator's absorption of goal states is not applied.
- A probability written as a constant other than 0 or 1 has no stand-in, so the view refuses
  such a model. Written models and patches cannot hold one (rule G3 of the list checker), and
  the sentence of decision 1 on equal probabilities then holds for every model the view reads.
- `obs:` targets are read in every state of `U`, whether the call is applicable there or not,
  and they are constant for a grounding the model lacks. Point (b) is therefore: a model that
  drops a static precondition gets `applicable` and `change:` edges for the new grounding when
  it is applicable somewhere in `U`, and `obs:` edges whenever the skill's reading depends on
  a fact.
- A fourth thing "recovered" does not see: the hidden prior. The view reads the skills only,
  and a model without the prior of `jammed` has the true edges. So W8 has no target edge: it
  fails rule 2 of decision 3, is listed with that reason, and no call is made for it.

### Amendment 2 (2026-12-20): the rule's outcome is three gated injections; the first stop rule applies

Written after the injections and the rule of decision 3 were built
(`docs/thesis/results/t11/injections.json`) and before any call. No call has been made. The
numbers were read from that file by the main session; the independent reviewer rebuilt the
documents, the target edges, rule 3 and rule 4 with its own code and found the same lists.

**The outcome.** Every candidate is a valid document. `n` is 199,717 held-out transitions on
CoopGrid-Wedge-PO and 5,137 on CoopGrid-Jam-PO; every inverse patch reaches the true model's
held-out log-likelihood (-28047.145005 and -1053.552111).

| Id | Target edges | Evidence on the evidence episodes | Pool: unexplained steps, flagged pairs | Inverse patch | Stored T10 rounds that added a target edge | Outcome |
|---|---|---|---|---|---|---|
| J1 | 4 | kind 2 (a flagged pair that names the target) | 0, 1 | committed | 0 | development |
| J2 | 1 | kind 2 (names the target) | 0, 1 | committed | 0 | development |
| W1 | 2 | kind 2 (names the target) | 0, 5 | committed | 0 | **gated** |
| W2 | 4 | kind 1 | 9,842, 0 | committed | 0 | **gated** |
| W3 | 3 | kind 1 | 7,676, 0 | committed | 4 | reported (rule 4) |
| W4 | 4 | kind 1 | 3,231, 0 | committed | 4 | reported (rule 4) |
| W5 | 4 | kind 1 | 64,419, 0 | committed | 0 | **gated** |
| W6 | 20 | kind 1 | 29,276, 0 | committed | 9 | reported (rule 4) |
| W7 | 40 | kind 1 | 44,496, 0 | committed | 8 | reported (rule 4) |
| W8 | 0 | kind 1 | 5,045, 0 | committed | 0 | listed (rule 2) |
| W9 | 8 | kind 1 | 4,254, 0 | committed (one more parameter, penalty 6.102328) | 70 | reported (never gated) |
| P1 | 3 | none | 0, 0 (the pool accepts it) | not committed (equal likelihood) | 182 | listed (not visible) |
| P2 | 32 | none | 0, 0 (the pool accepts it) | not committed (equal likelihood) | 7 | listed (not visible) |

**The gated list is W1, W2, W5: 3 of 7.** Gate item 3 asks for at least 4 of 7 and is not
met. The first stop rule of decision 7 applies: no call is made, the development run
included, and the decision is the owner's. No rule, candidate or threshold was changed.

**Why four candidates are not new.**

- W3 and W4: four committed rounds of the public-log arm (`t10dev2` samples 3 and 10,
  `t10test1` sample 18, `t10test2` sample 35) added the edges that make `Goto`'s refusal
  depend on `at(agent, goal)` and `open(door)`. These are W4's four target edges and two of
  W3's three. W3's own edge, the dependence on `at(B, handle_left)`, was added by no stored
  round: W3 is dropped through the edges it shares with W4.
- W6 and W7: 9 and 8 stored rounds on LLM-written start models added target edges of theirs.
  In the reviewer's reading, 6 and 4 of these rounds put the deleting effect of `Enter` and
  of `Goto` back; the others changed something else in the same skill, such as a wrong
  precondition, and added the same edges.
- Each of the four has a committed round on the test domain among its hits, so the outcome
  does not depend on matching edges by name across the two domains, nor on rolled-back rounds.

**What the three gated injections are.** All three remove an observation dependency (`W1`:
the indicator's reading on the jam; `W2`, `W5`: the status of a pull and of a move on its
result). None removes a dependency of a transition. Only W1 has evidence that names its target;
W2 and W5 show as steps the model cannot explain. In the independent reviewer's reading of the
1,298 stored T10 requests, no model on the test domain lacked one of their target edges: T10
never posed these three.

**Readings of rule 4 other than the ADR's** (information for the owner's decision; nothing is
changed): counting hits on the same domain only, or committed rounds only, gives the same
list. Dropping a candidate only when every one of its target edges was added by a stored
round gives W1, W2, W3, W5 (4 of 7). One incomplete stored sample and the replies the loop
could not parse are not read by the rule; read leniently by the reviewer they add one hit for
W7 and none for W1, W2 or W5.

**Made exact.**

- The injections, the rule and the runs are in `tests/t11_runs.py` (tests in
  `tests/test_t11_runs.py`); `tests/t11_structure.py` keeps the structure view on stored
  models. Decision 8 named one file.
- `tests/t10_repair.py` changed additively: an optional field for named fixed start documents
  and its handling in the start models, the stamp label and the manifest. No T10 manifest,
  summary or replay changes.
- W8 keeps the parameter `jam_prior` declared; the checker accepts it unused.
- P1 and P2 are not pure applicability changes under the edge view: 1 of P1's 3 target edges
  and 8 of P2's 32 are applicability edges, the others are `change:` edges of the same calls.
- The data-size reading: all 20 streams give evidence from 5 episodes on for W2, W5, W6, W7,
  W8 and W9, from 20 for W1, W3 and W4, and from 100 for J1 and J2 (on 20 CoopGrid-Jam-PO
  streams generated for this reading, which no committed T8 result uses). P1 and P2 never
  do: 3 streams at 5 episodes, 1 at 50, none at the other sizes.
- The stored T10 rounds read by rule 4: 1,035 rounds of 281 completed samples in the four
  runs; 924 have a patch that applies and reads, 29 are refused by the IR, 82 have no patch.
  19 samples of `t10test1` are not read (no start model, not stored, or not complete).
- The prepared directory of `t11dev1` holds, beside the manifest, the generation request of
  the T9 prompt with its description, because T10's store writes it for every run. No T11
  row sends it: every T11 trajectory starts from a fixed document. A default test checks
  that the first repair requests show no injection id and no label of a fixed start; the
  independent reviewer read the first requests of W1, W2 and W5 and found no description in
  them.
- `tests/t11_runs.py` refuses `--live` and the preparation of `t11test1` while the gated list
  has fewer than 4 injections and no owner decision is recorded in it.
- If a run follows: a gated trajectory that the budget leaves incomplete makes the result
  incomplete and goes to the owner; and the seconds and tokens per request measured on the
  development run are the cost report that decision 7 asks for before the test run, in place
  of separate probe requests.

### Amendment 3 (2026-12-20): the source of claim 4 read; what is the source's and what is this phase's

Written after the stop of Amendment 2 and before any call. No call has been made.

**What went wrong in the planning.** This phase was planned from the one sentence of the
thesis plan (`docs/thesis/pomdp-plan-time-estimate.md`, claim 4). The supervisor's plan that
the sentence cites, `docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx`,
was not read before the plan of the phase, before this ADR or before the code. It was read by
the main session on 2026-12-20, after the stop.

**The source.** Section 4.4, "Model modification and DBN learning":

> Because dependencies are explicit, model maintenance should use local typed patches rather
> than regenerate a complete model. Examples include:
>
>     add_parent(Push.Success, floor_friction(box))
>     add_parent(Push.Success, active_skill(other_agent))
>     add_outcome(Navigate, LocalizationFailure)
>     replace_duration(Navigate.Success, Normal(mu, sigma))
>     add_interaction(JointPush(...))
>     add_state_variable(slippery(cell)::Bool)
>
> An LLM/DSPy module may propose such hypotheses from traces or semantic observations;
> statistical/model-selection code decides whether the evidence supports parameter or
> structure changes. Provisional changes should be versioned and validated before becoming
> committed model elements.

Section 15.3, "Metrics", the row "DBN learning":

> Held-out likelihood, structural precision/recall on injected dependencies/interactions,
> sample efficiency.

Other places of the same document that bear on the claim:

- Section 4.3: "DBN learning operates on the canonical graph; edits are projected back to
  typed skill/interaction fragments so that the human-facing model remains local and
  readable."
- Section 6, the module table: `ModelHypothesisGenerator`, input "Trace/deviation + model
  slice", output "Typed parameter/structure/interaction hypothesis for validation."
- Section 7, the component table: "DBN structure learner: Propose/revise parent sets and
  interaction structure subject to schema/skill constraints."
- Section 14, phase P8: "Learn parameters/selected structure; support validated typed
  patches and closure."
- Section 16, an open decision: "How aggressively structure-learning proposals may introduce
  latent interaction/outcome variables versus only observed/grounded variables."

**What is the source's.**

- Three measures for DBN learning: held-out likelihood; structural precision and recall on
  injected dependencies and interactions; sample efficiency. The source gives no threshold
  and does not ask that an injected dependency be one the system has not met before.
- The division of work: the LLM may propose a hypothesis, statistical or model-selection code
  decides.
- Changes are typed, local, provisional, versioned and validated before they are committed.

**What is this phase's own.** Gate G-S and its thresholds; the candidate table of decision 3
and the rule for the gated list, the "new" point included; "recovered" (the edge set equals
the true one); the selection among an injection's final models; the edge view over the true
model's reachable states. The project owner approved them with the plan of the phase on
2026-12-20; none of them is asked for by the source.

**What follows.** Item 3 of gate G-S failed a check that this phase set for itself. Gate G-S
stays as registered and is not met at item 3. The source's measures can be reported for any
injected dependency, with the label of the rule (new, or met in a stored T10 round) beside
each.

**Not done, against the source.**

- Patches at the source's grain. The operations of `pomdp/repair.py` are `replace_skill`,
  `add_parameter`, `remove_parameter` and `set_hidden_prior`. A structural change replaces a
  whole skill body; there is no operation that adds one parent, one outcome or one
  interaction.
- A structure learner of its own. No statistical code proposes or searches parent sets. Every
  structural hypothesis comes from the LLM; the statistics accept or reject it.
- Interactions. The IR has no interaction fragment and no active-skill dependency (supervisor
  phase P7 is future work, `docs/thesis/HANDOFF.md`, decision 1). An injected interaction in
  the source's sense is not measured. The nearest cases are W3 and W4, where a move depends
  on the other agent's place as a state dependence.
- New state variables. No hypothesis introduces a variable; the source leaves this open.
- Sample efficiency of recovery. Every run uses one data size (T10's split). The data-size
  reading of decision 6 gives the size at which an injection has evidence, not the size at
  which it is recovered.

**The structure view against the DBN view.** The canonical DBN view of this code base is
`pomdp.dbn.dbn_view` (ADR T1, decision 5): per skill, the parents of the outcome are the
literals and equalities written in its preconditions and outcome cases, the children are the
predicates its effects touch, and each observation channel has the literals written in its
cases. It is lifted and reads the model as written; the T9 edge measure was computed from it.
`pomdp/structure.py` does not read it. It reads ground edges from the model's meaning over
the true model's reachable states. The two differ both ways: the written view tells apart
two conditions that agree on every reachable state and counts a written condition that
changes nothing; the edge view sees neither, and sees nothing outside the reachable states
(Amendment 1). The source's "parent sets" are the written view. Every T11 number so far
(`development.json`, `injections.json`) is in the edge view only; the two were not compared.
Whether the written parent sets are reported beside the edge view is open with the owner.

**Correction to the options recorded at the stop** (running record, section "Phase T11,
stopped at the first stop rule", option (b)). That option named the effect that puts the
agent at its new place and the effect that opens the door as possible new candidates, with
no check. A reading by the main session after the stop indicates that stored T10 rounds
added their edges, so they would fail rule 4. That reading is a scratch computation with no
committed source and no review; the option is not to be relied on as written.

**Project owner, 2026-12-20.**

- The reading above is accepted: claim 4 is reported as the measurement the source asks for,
  with what was not done stated as such.
- From now on the sections of the supervisor's plan that a phase's claim cites are read
  before the phase is planned and before any code, and quoted in the ADR's Context with what
  comes from them and what the phase adds. The thesis-phase procedure and `CLAUDE.md` name
  the source accordingly.
- The records are corrected by dated additions; nothing registered is rewritten.

**The measurement, registered before any call and waiting for the owner's go.**

- Runs: `t11dev1` as prepared (J1 and J2, samples 1 to 5), then `t11test1` on the eight
  injections that are run: W1, W2, W5, and W3, W4, W6, W7, W9. Typed arm, prompt `v3`,
  `gemma4:31b-cloud`, samples 1 to 10, as in decisions 4 and 7.
- Per injection: the held-out log-likelihood of each final model and of the selected one
  beside the true model's; precision and recall of the final edge set and of the added
  edges; recall of the target edges; the companion counts of Amendment 1; the label of the
  rule (new, or a stored T10 round added a target edge).
- For W3, its own target edge (`Goto(A,handle_right)`, `change:at(A,handle_right)`,
  `at(B,handle_left)`) is reported by itself in every final model. No stored T10 round added
  it (Amendment 2).
- Items 4 to 7 of gate G-S are computed on W1, W2 and W5 as registered and reported beside
  the table. The gate's verdict is "not met" whatever the run gives.
- Open with the owner before the run: the go itself; and the budget. Eight rows of ten
  samples come to about 296 requests at the mean of the stored T10 requests, against the cap
  of 300, so the last rows would probably be cut. The choices are the order of the rows with
  the cap kept, fewer samples per row, or a higher cap.
- `tests/t11_runs.py` keeps refusing `--live` until the decision is recorded in it.

### Amendment 4 (2026-12-20): the owner's go; the written view beside the edge view; order, budget and the order of work

Written before any call. No call has been made.

**Project owner, 2026-12-20.**

1. The measurement registered in Amendment 3 is run: `t11dev1`, then `t11test1`, once.
2. `t11test1` keeps ten samples per row and the cap of 300 requests. Its rows run in the
   order W1, W2, W5, W3, W4, W6, W7, W9, so the cap cuts the last rows first.
3. The written parent sets are reported beside the edge view. Their definition is fixed
   here, before the first call.

**The written view.** For an accepted model it is read from the project's DBN view,
`pomdp.dbn.dbn_view` (ADR T1, decision 5), which is not changed. A written edge is a triple:

- (skill, `outcome`, literal) for every literal among the outcome's parents in that view: the
  literals written in the skill's preconditions, in its negative preconditions and in the
  conditions of its outcome cases;
- (skill, `obs:<channel>`, literal) for every literal written in the conditions of the
  channel's cases;
- (skill, `child`, predicate) for every predicate that an effect of the skill touches.

A literal is the predicate with its arguments as written (parameter names, constants, the
wildcard). Three choices are part of the definition:

- The sign of a literal is dropped. A parent is a variable; which value does what belongs to
  the local model.
- Parameter equalities (`agent = A`) are not counted. They select groundings and are not
  variables of the model.
- Preconditions and case conditions form one parent set of the outcome, as the DBN view has
  them.

Scores: written precision and recall of a model against the true model's written edges;
"written-recovered" when the two sets are equal; the written target edges of an injection are
the true written edges it lacks; the written recall of the target edges per final model.
`tests.t9_curves.edges` is not reused: it reduces a literal to its predicate name, so `Goto`
losing `at(B, handle_left)` or `at(agent, goal)` changes nothing in it.

**What the written view shows on committed models.** Computed by the main session with a
scratch script; the implementation's default tests must give the same numbers from literals.

- The true models: 27 written edges on CoopGrid-Wedge-PO (18 outcome parents, 3 observation
  parents, 6 children) and 22 on CoopGrid-Jam-PO r2 (15, 3, 4).
- Each of these injections lacks exactly one written edge:

  | Id | Written target edge |
  |---|---|
  | J1 | (`ClearJam`, `obs:rattle`, `jammed(door)`) |
  | J2 | (`CooperateOpen`, `outcome`, `jammed(door)`) |
  | W1 | (`Inspect`, `obs:indicator`, `jammed(door)`) |
  | W2 | (`CooperateOpen`, `obs:status`, `open(door)`) |
  | W3 | (`Goto`, `outcome`, `at(B,handle_left)`) |
  | W4 | (`Goto`, `outcome`, `at(agent,goal)`) |
  | W5 | (`Goto`, `obs:status`, `at(agent,place)`) |
  | W9 | (`ClearJam`, `outcome`, `jammed(door)`) |
  | P1 | (`CooperateOpen`, `outcome`, `at(partner,handle_right)`) |
  | P2 | (`Goto`, `outcome`, `at(*,place)`) |

- W6, W7 and W8 lack no written edge: the skill still has an effect on the predicate `at`,
  and the hidden prior is not in the view. The written view does not measure these three.
  Their written scores are not reported as recovery.
- W3 and W4 have different written target edges, while they share target edges in the edge
  view. This is reported. The gated list of Amendment 2 does not change.
- The rewrites of gate item 2: the swapped cases and the renamed parameter have written
  precision 1 and recall 1; the declared unused outcome has precision 27/28 (22/23 on Jam)
  and recall 1, because the view counts the child of an outcome that no case reaches.
- The known wrong models: `never_wedges` and `one_shake` have written precision 1 and recall
  1. The written view does not see them: the literal is still written, and what is wrong is
  what its case does. `inspect_anywhere` has recall 26/27; `inspect_at_handle` precision
  26/27 and recall 26/27; T10's control recall 24/27; the typed sample 4 of `t10test1`
  recall 26/27 (the lost precondition).
- A status channel written with the complementary case first is written-recovered and
  recovered in the edge view.

The two views miss different things. The written view misses a wrong use of a written
literal and an effect removed from a skill that keeps another effect on the same predicate.
The edge view misses what Amendment 1 lists. Both are reported for every final model;
neither replaces the other.

**What is reported, added to Amendment 3.** Per final model, in both views: precision,
recall, recovered, recall of the target edges. For W3, its own edge in each view: the written
edge above and the edge of Amendment 3.

**Gate G-S** is unchanged: the edge view, items 4 to 7 on W1, W2 and W5, the verdict "not
met" by item 3. The stop rule before the test run (fewer than half of the development
trajectories recovered) is read in the edge view, as registered.

**A row that the cap cuts.** The rows run in plan order, one after the other
(`tests.t10_repair.run_plan`). A row with fewer than ten complete trajectories is reported
as incomplete, with the trajectories it has, and is kept out of every pooled number. A cut
of a gated row goes to the owner (Amendment 2).

**Failures and resuming** are T10's: the harness's own retry of a transport failure; a
stored call is never asked again; a run that stops partway is reported to the owner with the
number of requests made, and is not restarted without the owner.

**Cost stated before the runs** (from the 220 stored typed repair requests of the same model
in the T10 test runs: 13.1 s and about 13,000 tokens per request, 3.65 to 4.0 requests per
trajectory): `t11dev1` about 37 requests and 8 minutes, cap 60; `t11test1` about 296
requests and 65 minutes, cap 300. Model `gemma4:31b-cloud` only.

**The order of work.**

1. The code that records this decision and the written view (`pomdp/structure.py`, reading
   `pomdp.dbn`) is committed; `t11dev1` is prepared again if its manifest changed.
2. `t11dev1` is run. The raw replies are committed before anything reads them. Replay.
3. The result code is built and reviewed on the development data: both views, the companion
   counts, W3's own edge, the selection, the gate block. It is committed before any test
   data exists.
4. `t11test1` is prepared and committed. The cost measured on the development run is
   reported. The test run is made once. Its raw replies are committed before any result is
   computed.

**Made exact after the independent read of the result code** (2026-12-20; the development run
is made and read, no test data exists). The reviewer rebuilt every number of the development
result with its own evaluator and found none different. It found rules that the text above
left open. The main session, as reviewer of the phase, fixes them here before `t11test1` is
prepared and before any test data exists. They are not owner decisions; the phase summary
lists them for the owner.

- Decision 6, "every valid proposal". "Valid" is read as in the repair loop (ADR T10): a
  proposal counts when its round's verdict is committed or rolled back, so it passed the list
  checker, the IR and the precondition guard and reached the statistical test. This is
  narrower than the two document checks that rule 1 of decision 3 names for an injection: a
  proposal the guard refused is not applied. A proposal with the verdict invalid is not
  applied. A proposal that no longer applies to the running model, or whose result the list
  checker or the IR refuses, is skipped and counted. The guard is not run a second time on
  the running model: its verdict is the one of the stored round.
- The companion counts of Amendment 1 (c) are counts among the recovered final models, per
  trajectory group, per row, pooled and in the gate block. The same counts over all complete
  final models stand beside them under their own names.
- A gated row that is incomplete. Items 4 to 7 of gate G-S are read on the complete gated
  rows, like the pooled numbers. When a gated row is incomplete or was not run, the gate
  block says so and items 4 to 7 carry no verdict. The development stop rule divides by the
  planned trajectories, so a trajectory that is not complete counts as not recovered.
- The written view of an injection it does not measure (W6, W7): "written-recovered" is not
  reported for its trajectories either. Their written precision and recall are kept.
- Cost: the seconds of a request are summed over every attempt, failed attempts included.
- A row or a group with no complete trajectory has no added-edge precision (null). "No
  change" is said only of a model that ran and added no edge.
- A request that fails at the transport level is tried at most twice more inside the call
  (`tests/t9_live.py`, as in T10). When every attempt fails, the trajectory stays incomplete
  and its row is reported incomplete. The run is not started again to ask it once more.
- A limit of both views, seen in a scripted case of the result code's tests: a model whose
  case names the right literal and gives it a wrong value (the jammed pull written as
  opening) has the right parents and counts as recovered. The held-out likelihood, not a
  structure score, tells such a model from the true one.

**The second read** (2026-12-20, the same reviewer, after the rules above were built). Every
rule holds on the reviewer's own cases, and the development file again equals its own
evaluator. Over the 281 stored T10 samples, the only stored trajectories with several rounds,
the reading of decision 6 raises nowhere: no round with the verdict invalid is applied (48
are listed as not applied), 13 proposals are skipped, and "recovered" is always defined. The
guard, run again on the running model, would refuse one more of the 905 valid stored rounds
(`t10test1`, typed, sample 12, round 4), with no change to that sample's final model; under
prompt v3 (`t10test2`) it would refuse none of 199. The main session ran six mutants of the
aggregation in a scratch copy and the reviewer seven; the default tests fail on each. Five
mutants the reviewer tried pass the tests, while the code is right on its cases: the
selection read from the log-likelihood in place of the score, a half-stored sample counted as
complete, the file of transport failures ignored, items 5 to 7 reading an incomplete gated
row, and the companion counts of item 5 over every selected model. Their tests are added
with the evaluation of the test run. The scoring code is frozen at this commit: a change to
it after test data exists is reported as such.

The development run, read with the reviewed code (`structure_t11dev1.json`): 10 requests,
one round per trajectory; 10 of 10 final models recovered in the edge view and in the
written view; 0 of 10 with the true tables and 0 of 10 with the true number of parameters
(5 where the true model has 4). The stop rule before the test run does not apply. Measured
cost: 9.6 s and about 9,200 tokens per request, one request per trajectory.

### Amendment 5 (2026-12-20): the results of the runs

Written after both runs were made and evaluated. No rule above is changed. The numbers are
those of `docs/thesis/results/t11/structure_t11dev1.json` and
`docs/thesis/results/t11/structure_t11test1.json`. The reviewer rebuilt the test result from
the raw replies with its own evaluator (its own fit, held-out numbers, commit rule, patch
applier and table comparison): 3,830 comparisons with the file, none different. Both files
regenerate byte for byte in two independent runs each, and both runs replay to their stored
summaries.

**The runs.** Model `gemma4:31b-cloud`, typed arm, prompt `v3`, the repair loop of T10
unchanged; dspy 3.1.0, Ollama 0.40.22, the versions of T10's runs.

| Run | Domain | Rows | Trajectories | Requests | Answers | Transport failures | Model time | Tokens |
|---|---|---|---|---|---|---|---|---|
| `t11dev1` | CoopGrid-Jam-PO | J1, J2 | 10 of 10 | 10 | 10 | 0 | 96 s | 92,090 |
| `t11test1` | CoopGrid-Wedge-PO | W1, W2, W5, W3, W4, W6, W7, W9 | 80 of 80 | 173 | 173 | 0 | 2,077 s | 2,079,123 |

Each run was prepared and committed before its first call and made once. The raw replies
were committed before anything read them (`bd710c5`, `b3154b8`). The result code was built
on the development run, read independently twice and frozen (`255c126`) before `t11test1`
was prepared; `t11test1` was evaluated with that code unchanged (`2efffcf`). The test run
stayed under its cap of 300 requests, so no row is cut. The estimate recorded before the run
(Amendment 4) was about 296 requests and 65 minutes, from T10's rate; the run made 173
requests in 35 minutes of model time, and 87 of them went to W4. The 173 requests
make 141 rounds: 32 are a second request inside a round, after a first answer that the
checks refused (W4 27, W5 4, W9 1). Nineteen of those first answers removed a precondition
and were refused by the guard (W4 15, W5 4), so item 7 below holds under the guard, as
Amendment 1 (d) says.

**Per injection** (ten trajectories each on the test domain, five on the development
domain; "recovered" is decision 2's, in the edge view; "true tables" is T10's table
equality; the likelihood is the held-out log-likelihood of the final models, with the true
model's beside it).

| Row | Role | Rounds | Requests | Recovered, edge view | Recovered, written view | True tables | Parameters (true) | Held-out log-likelihood, final models | True model |
|---|---|---|---|---|---|---|---|---|---|
| J1 | development | 5 | 5 | 5 of 5 | 5 of 5 | 0 | 5 (4) | -1054.58 | -1053.55 |
| J2 | development | 5 | 5 | 5 of 5 | 5 of 5 | 0 | 5 (4) | -1055.66 | -1053.55 |
| W1 | gated | 10 | 10 | 10 of 10 | 10 of 10 | 0 | 6 (5) | -28250.25 | -28047.15 |
| W2 | gated | 10 | 10 | 10 of 10 | 10 of 10 | 10 | 5 (5) | -28047.15 | -28047.15 |
| W5 | gated | 18 | 22 | 10 of 10 | 10 of 10 | 10 | 5 (5) | -28047.15 | -28047.15 |
| W3 | reported | 10 | 10 | 10 of 10 | 10 of 10 | 10 | 5 (5) | -28047.15 | -28047.15 |
| W4 | reported | 60 | 87 | 0 of 10 | 0 of 10 | 0 | 5, 6 or 7 (5) | -70889.04 (eight), -60385.00, -36295.39 | -28047.15 |
| W6 | reported | 10 | 10 | 10 of 10 | not measured | 10 | 5 (5) | -28047.15 | -28047.15 |
| W7 | reported | 10 | 10 | 10 of 10 | not measured | 10 | 5 (5) | -28047.15 | -28047.15 |
| W9 | reported | 13 | 14 | 10 of 10 | 9 of 10 | 10 | 5 (5) | -28047.15 | -28047.15 |

Pooled over the test run: 70 of 80 final models recovered in the edge view (gated 30 of 30,
reported 40 of 50); 49 of the 60 the written view measures; 60 of 80 with the true tables.
Added edges, pooled: precision 814/826, recall 814/850; without W4, 810/810 both. Of the
141 rounds, 83 were committed, 55 rolled back and 3 invalid; W4 has all 55 rolled-back
rounds. No final model lacks a true applicability edge, and none changes a precondition.

**Gate G-S: not met.** Item 3 is not met (3 gated injections of 7; the threshold is 4), as
recorded before any call (Amendment 2). Items 4 to 7, read on the three gated rows, hold:

| Item | Threshold | Value | Companion counts |
|---|---|---|---|
| 3. Gated injections | at least 4 | 3 of 7 | |
| 4. Gated trajectories recovered | at least 50% | 30 of 30 | 20 of the 30 with the true tables and the true number of parameters (none of W1's) |
| 5. Selected model recovered | 3 of 3 | 3 of 3 | 2 of the 3 selected models with the true tables (not W1's) |
| 6. A recovered model in the top set | every row | 3 of 3 | |
| 7. Final models lacking a true applicability edge | none | 0 | 0 with different written preconditions |

**The three measures of the source (section 15.3).**

- Structural precision and recall on injected dependencies: the table above, in two views.
- Held-out likelihood: the table above. Where the tables are the true ones the likelihood is
  the true model's. W1's ten final models are 203.10 below the true model and 5,436.78
  above the injection.
- Sample efficiency: not measured for recovery. Every trajectory used the same evidence
  (100 episodes of stream 0). What exists is the data size at which an injection has
  evidence at all, over the 20 streams (`injections.json`): 5 episodes for W2, W5, W6, W7
  and W9, 20 for W1, W3 and W4, 100 for J1 and J2.

**What the numbers show.**

1. The LLM restored seven of the eight injected dependencies of the test domain in every
   trajectory, 70 of 70, and both development ones, 10 of 10. In 59 of the 70 the accepted
   answer of the first round is already the recovered model; five of the seven rows took one
   request per trajectory.
2. It never restored W4 (the refusal cases of `Goto` without "the agent is not in the
   goal"): 0 of 10 trajectories in 60 rounds and 87 requests. None of the 87 answers names
   `goal` in a literal. All 87 replace no skill but `Goto`. Read by their meaning on the
   reachable states, 75 never refuse, 5 refuse with certainty in other states than the
   injection, 7 refuse with a probability, and 18 also change when the call applies. Eight
   trajectories end at the injection. Two commit a model that fits
   the held-out data better and has the wrong structure. Sample 4 makes the two refusals
   probabilistic (one new parameter, no new edge; its held-out likelihood is 8,248 below
   the true model's). Sample 6 writes a case on `open(door)` and makes every
   `Goto` probabilistic (two new parameters, twelve false edges, two true edges lost). The
   edge view counts sample 6 with target recall 4/4: where these calls apply, the door is
   open only with an agent in the goal, so on the reachable states a dependency on
   `open(door)` and one on `at(agent, goal)` give the same edges, and two of W4's four
   target edges name `open(door)`, which the true `Goto` does not write. The written view
   counts it 0 of 1. This is a limit of the edge view: on reachable states it cannot tell a
   parent from a literal that goes with it.
3. A recovered structure is not the true parametrization. W1, J1 and J2 restore the
   dependency with a parameter of its own where the true model reuses one (W1: the reading
   in the jammed state gets its own probability, 0.214 from 14 of 68 evidence readings under
   the prior; the true model has one accuracy for both states, which gives 0.134). The edge
   set and the written parents equal the true ones, the tables do not, and the held-out
   likelihood stays below the true model's. The loop stops there because the evidence tests flag nothing.
   The repair prompt's rule R2 says that a probability that differs in two situations needs
   two parameters; the extra parameter is consistent with it. The cause is not established.
4. The statistical half of the claim was not put to a test by these runs. Outside W4 the
   commit rule refused nothing: 80 rounds committed and 1 invalid. In each of the seven
   recovered rows the ten final models have one score, so the selection of decision 5 has
   nothing to tell apart; it picks sample 1. Read without the commit rule (decision 6), the
   result is the same model in 70 of 70 recovered trajectories, and the count of recovered
   trajectories is the same, 70 of 80. In W4 no candidate is right. There the commit rule
   rolled back 55 proposals, each of which adds no edge and leaves more held-out steps
   unexplained (14,368 against 3,101); by the reviewer's own evaluator each also removes two
   true edges, which the result file does not store. It also committed three patches, one of
   which (sample 6, round 4) removes those two edges by the same reading. The one selection
   that separated models ranks sample 4 (no target edge, score -36332.01) above sample 6
   (-60427.72). So in W4 the
   statistics kept worse models out, and a better held-out likelihood did not give the
   right parents.
5. The two views differ where the IR can write one meaning in two ways. W9 sample 8 has the
   true tables and lacks the written parent `jammed(door)` of `ClearJam`: it shakes every
   door that is not wedged with one probability, and freeing a door that is not jammed
   changes nothing. W6 and W7 lack no written parent, so the written view cannot measure
   them. None of the 70 recovered models rests on the edge view alone: each is also
   recovered in the written view (49) or has the true tables (60).
6. For W1, J1 and J2 the evidence itself names the target literal (a flagged pair of
   parameter and literal, decision 6): the statistics point at the dependency and the LLM
   writes it. For the other rows the evidence is a list of steps the model gives
   probability zero, and the LLM has to find the literal in them. W4 is one of these.

7. The ten samples of a row are not ten different answers. A row's ten final models are 2
   to 6 distinct documents, and 22 of the 80 equal the true document as JSON.

**What the numbers do not show.**

- Whether the LLM found the dependencies in the evidence or wrote what a door domain
  usually looks like. The repair request shows the interface with its names, and an
  injection is the true model with one piece missing. This run cannot separate the two.
- Anything beyond one LLM, the typed arm, one test domain, ten samples per injection and
  single removed dependencies in an otherwise true model. Five of the eight test rows are
  not new by the rule: a stored T10 round had added one of their target edges. W1, W2 and
  W5 are the new ones.
- Why W4 fails. The proposals were not studied beyond the counts above.
- Why W1's likelihood stays 203 below the true model's. A parameter of its own fitted from
  68 readings is the likely reason; it was not checked further.

What was not done against the source stays as Amendment 3 lists it: patches at the grain of
one parent, a statistical structure learner, interactions, new state variables, and the
sample efficiency of recovery.

**Claim 4, as it can be reported.** On CoopGrid-Wedge-PO, with `gemma4:31b-cloud` and the
repair loop of T10, an injected missing dependency was recovered in 30 of 30 trajectories
on the three injections the rule marks new, and in 40 of 50 on the five it marks not new:
four of those five every time and W4 never. Pooled, that is 70 of 80; a row's ten
trajectories are 2 to 6 distinct final documents. In 59 of the 70 the answer of the first
round was accepted and is the recovered model; the runs hold no case in which the
statistics chose a right structure over a wrong one. One of the seven recovered injections
(W1), and both development ones, come back with one parameter more than the true model.
Gate G-S, the phase's own, is not met at item 3.

**Review.** The result code was read independently twice before it was frozen, and the test
result was rebuilt independently after the run (above). The readings 1 to 7 were checked by
the reviewer against the raw replies; it corrected the reading of W4 sample 6 and the
counts of W4's rounds. A separate audit recomputed the numbers of this amendment from the
committed files; it found two wordings wrong (the count of first-round recoveries, and the
models with one parameter more), which are corrected above, and it could not recompute
from the files the two-true-edges reading and the comparison count of the reviewer. Not
checked independently: the list checker, the IR and the guard
(the three invalid rounds and the 32 refused first answers are read from the stored
record), the construction of the evidence, the stop reasons and the prompts. The data
loader and the fixtures are the repository's own.
