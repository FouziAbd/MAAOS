# ADR-T9 — Model generation: the LLM writes the structure, the data may reject it

- Status: Proposed (accepted when the T9 pull request is merged)
- Date: 2026-12-16
- Scope: thesis phase T9, gate G-G (`docs/thesis/THESIS_IMPLEMENTATION.md`). Covered by the
  "Thesis exception" (b) in `.claude/rules/v1-scope.md`, whose `pomdp/` list the project owner
  extended on 2026-12-16 to name the generation core, and which names the opt-in DSPy binding
  `tests/t9_live.py`.

## Context

T8 fitted the numbers of the **hand-written** structure of CoopGrid-Wedge-PO from execution
data: with 100 exploration episodes the fitted model earns 1.343 through the real loop, the true
model 1.365, a tabular model about 1.21. Thesis claim 1 is about an **LLM-generated** structure.
T9 replaces the hand-written structure with a generated one and measures the same curve.

What exists for generation is spike code under `docs/thesis/spikes/g0_*` (phases T2-T2e), on
CoopGrid-Jam-PO only. gemma4:31b wrote a rule-valid model 7 times in 10 in free text and 20
times in 20 after one round of checker feedback. Three of the 20 were wrong in the corridor
rule, and no rule noticed. The LLM chose its own names, and no generated model was fitted or
run.

Decisions that already bind this phase:

- **LLM proposes, statistics decides** (`docs/thesis/HANDOFF.md`, decision 6). The LLM writes
  structure and a fitter writes numbers.
- **The fitter counts from the simulator's true state** (owner, 2026-12-14).
- **gemma4:31b writes the structure** (gate G0, 2026-12-04). gemma4:e4b does not.
- **The generator stamps `model_version` and `provenance` itself** (phase T3).
- **The pipeline is "generate, check, feed the checker's errors back once"** (phase T2e).
- Owner decisions of the T9 planning session (2026-12-16) are in the running record: the LLM is
  called through a DSPy typed signature; a stronger open-weights model on Ollama cloud is a
  second, reported row; gemma4:31b is the gated model.

T9 uses a **complete** description: every mechanism is stated and every probability is
withheld. A description that leaves a mechanism out, and its repair, is T10.

## Decisions

### 1. What is given and what the LLM writes

The LLM gets an **interface** and a **description**, and writes one JSON document
`{"domain": ..., "problem": ...}` in the canonical form of ADR T1 (decision 6).

`interface_of(domain, problem)` is the declaration part of a domain's IR:

| Fixed by the interface | Written by the LLM |
|---|---|
| domain `name`, `types`, `constants`, `observation_channels`, `predicates` | domain `parameters` |
| each skill's `name`, `parameters`, `parameter_types`, and the order of the skills | each skill's `preconditions`, `negative_preconditions`, `outcomes` or `effects`, `outcome_label`, `outcome_cases`, `observation_cases` |
| problem `name`, `domain`, `objects`, `init`, `goal`, `rewards`, `discount` | problem `hidden_prior` |

- The interface also carries placeholder `model_version` and `provenance` values for the LLM to
  copy. The pipeline overwrites both (decision 6), so they are not compared.
- The interface holds no skill body, no parameter and no prior. It is the same for the true
  model and the untrained model of a domain, and a test shows that.
- Every item of the wedge interface is fixed by the domain package without the model: the
  skill names, arities and argument order by `types.Op` and `Call.ir_args`; the channels and
  symbols by the encoder (`observation.py`); the predicates by the state vocabulary the
  evaluation harness logs (`tests/t7_evaluation.literal_state`). A test checks each.
- **The hidden facts are named in the interface** (`jammed`, `wedged`, with
  `"observable": false`). The T8 fitter counts from the true state, whose literals carry these
  names, and it raises `KeyError` on a state literal the model does not declare. The loop binds
  actions and observations by name. A model with other names can be neither fitted nor run.
  This is a limit of the experiment (section "Limits").
- The LLM writes the **whole** document, as in G0, so that the accepted model is the LLM's own
  text. The interface check (decision 4) compares the fixed fields. Nothing is repaired
  silently.

### 2. The prompt

The prompt has four parts:

1. **Instructions**: the first paragraph and the FORMAT RULES F1-F11 of
   `docs/thesis/spikes/g0_structure/prompt.md`, with four rules replaced (below; F5 was added
   and F7 extended by Amendment 3).
2. **Example**: the lamp domain (`docs/thesis/spikes/g0_structure/example_lamp.json`), shown as
   its interface followed by its model.
3. **Interface** of the target domain, as JSON.
4. **Description** of the target domain
   (`docs/thesis/results/t9/stimuli/description_*.md`).

The replaced rules, word for word:

```text
F5  "*" as an argument is allowed ONLY in a negative precondition (no grounding holds) or a
    negative effect (delete every grounding), e.g. not at(agent, *) before adding at(agent, place).
    An effect changes only the literals it names; every other literal stays as it was. A skill
    that moves an object MUST therefore delete the old position first, with
    {"predicate": {"name": "at", "args": ["agent", "*"]}, "positive": false}, and then add the
    new position. Without the delete the object is at two places at once.
F7  With two or more outcomes, give "outcome_cases": a decision list
    [{"when": [atoms], "distribution": D}]. The first case whose atoms all hold is used. The
    list MUST end with a case whose "when" is the empty list []. Write this catch-all case even
    when the earlier cases already cover every situation.
    An atom is {"literal": {"name","args"}, "positive": bool} or {"equals": [parameter, constant]}.
    "equals" is an atom, never a predicate.
    A rule about one particular object needs "equals" atoms on the skill's own parameters: they
    say WHO acts and ON WHAT. A literal says where ANOTHER object is. Example: "X cannot go to p
    while Y is at q" is the case {"when": [{"equals": ["agent", "X"]}, {"equals": ["place", "p"]},
    {"literal": {"name": "at", "args": ["Y", "q"]}, "positive": true}], "distribution":
    {"deterministic": <the outcome in which nothing changes>}}. A case without "equals" atoms
    applies to every object.
F9  "observation_channels": [{"name", "symbols"}]; the first symbol is "none". A skill's
    "observation_cases" is an object {channel: decision list}. Each list follows F7 and MUST
    also end with a case whose "when" is []. Conditions are read on the state AFTER the skill.
    A channel that a skill does not mention reads "none". Positions and other observable
    predicates are observed automatically.
F11 The INTERFACE is fixed. Copy these fields into your answer unchanged and in the same
    order: the domain's name, model_version, provenance, types, constants, observation_channels
    and predicates; each skill's name, parameters and parameter_types; the problem's name,
    domain, objects, init, goal, rewards and discount. You write: "parameters"; each skill's
    preconditions, negative_preconditions, outcomes (or effects), outcome_label, outcome_cases
    and observation_cases; and the problem's "hidden_prior". Add no skill, predicate, constant,
    type or channel. Output ONLY the JSON.
```

- F7 and F9 settle the open question of phase T2d: a decision list must end in an
  unconditional case, the rule stays, and the prompt states it more plainly. The two rule
  errors that T2e repaired most often (no catch-all case; `equals` used as a predicate) are
  now stated in the rules themselves.
- The rules text is a constant of `pomdp/generation.py`. A test pins its sha256, so the prompt
  cannot change unnoticed. The prompt manifest of each run records the hashes of all four
  parts.
- Prompt wording is developed on CoopGrid-Jam-PO only (decision 9). If the pilot changes a
  rule, this ADR gets the new wording under "Amendments" before the test-domain run.

### 3. The writer seam and the DSPy binding

`pomdp/generation.py` talks to the LLM through a protocol with two request kinds:

- **write**: instructions, example interface, example model, interface, description; answer:
  the model text;
- **revise**: the write request, the previous answer and the problems text; answer: the model
  text.

Each call also names the **sample** (the seed, 1..K). The core imports no LLM library.

Two implementations:

- **Recorded writer** (in the core): a table from (request key, sample) to the answer, where the
  request key is the request's canonical JSON. Exact match; a miss raises. It follows
  `nl/seam.py` `RecordedLM`, which the core cannot import (`pomdp/` uses the standard library
  and `shared` only).
- **DSPy writer** (`tests/t9_live.py`, outside the guarded packages, lazy import, opt-in with
  `MAAOS_LIVE_LM=1`): the module `ModelStructureGenerator` with two typed signatures,
  `WriteModelStructure` and `ReviseModelStructure`, each behind one `dspy.Predict`. The
  signature's instructions are part 1 of the prompt; the other parts are input fields; the one
  output field is the model as free text (free text beat Ollama's JSON mode in G0).

Rules for the DSPy writer:

- **One LLM call per round.** No adapter fallback that calls the LLM a second time. If the
  adapter cannot find the output field, the raw completion is the answer and `extract`
  (decision 4) reads the JSON object from it.
- **Layout (owner, 2026-12-16, Amendment 3): one user message.** The core's
  `messages_of(request)` gives the messages; a small adapter of the generator hands them to
  the LM unchanged, and the whole completion is the output field. DSPy's default chat layout
  (pilot `pilot1`) is not used.
- It stores, per call: the request key, the messages DSPy sent, the raw completion, the answer
  handed to the core, the model name, the options, the seconds and the token counts when the
  service reports them.
- The pinned `dspy-ai==3.1.0` is used. No dependency changes.

The name `ModelStructureGenerator` is the one phase T2b used. The supervisor's module list
(specification v5, section on the NL side) has no module for the first model; it names
`ModelHypothesisGenerator` for hypotheses from traces, which is T10, and says the exact modules
can evolve.

This is a second DSPy site beside the V1 live seam
(`functional_layer/custom_env/box_push/env/box_push_v1_nl_live.py`). It is not part of the V1
runtime and the default suite never imports it. `tests/test_no_backend_imports.py` is unchanged.

One guard line changes (found in S2). `tests/test_p3_nl.py` scans every file under `tests/`
for an `import dspy` statement anywhere, also inside a function, with one excepted file,
`tests/test_p3_live_lm.py`. A lazy import in `tests/t9_live.py` therefore needs a second
excepted file. The alternative, loading dspy through `importlib` so that the scan does not see
it, was rejected: it hides the import from the guard. For the excepted file,
`tests/test_t9_pilot.py` pins what the scan no longer checks: no dspy import at module scope,
none of the other banned names, and a refusal without `MAAOS_LIVE_LM=1` before dspy is loaded.
`tests/t9_live.py` is the only file of the generator that imports dspy.

### 4. The checks

A reply passes through these in order. Each returns a list of plain-language problems; the
lists are joined.

1. **Extract.** The JSON object of the reply: a fenced `json` block if there is one, otherwise
   the text from the first `{` to the last `}`. Failure is one problem, "the reply is not valid
   JSON: ...", and ends the round.
2. **IR rules, as a list.** A list checker reports every rule problem at once. It is ported
   from the spike's `validate.py`, which agreed with `shared.skill_ir` on all 114 parseable G0
   documents (phase T3).
3. **Interface.** Ordered equality of every fixed field of decision 1, after the IR's defaults
   are filled in (a predicate written with `"observable": true` equals one without the key). A
   skill may carry only the keys of F4, F7 and F9; the domain and the problem only the keys of
   F1.
4. **Generation rules.** (G1) no parameter has a `value`; (G2) every prior is a Beta with
   a + b at most 2, the cap of ADR T1 decision 2; (G3) every probability names a parameter, in
   outcome cases, observation cases and the hidden prior. The description gives no number, so
   a constant would be invented.
5. **The IR itself.** When 1-4 report nothing, the document is stamped (decision 6) and loaded
   through `DomainIR.from_canonical`, `ProblemIR.from_canonical`, `ProblemIR.validate` and
   `pomdp.dbn.check_dbn`.

**`shared.skill_ir` is the authority.** A sample is usable only if step 5 loads it. The list
checker exists to give the LLM all problems at once. If step 5 raises after an empty list, its
message is the one problem of the round and the disagreement is counted and reported. On the
recorded G0 replies, the 40 corpus models, the true models and their mutants a test requires
that this never happens.

### 5. The feedback round

At most **one** revise per sample, as in T2e. The problems text is T2e's
(`docs/thesis/spikes/g0_feedback/feedback_round.py`): the first 12 problems as a list, then
"... and N more", then a reminder paragraph. The reminder gains one sentence, that the
INTERFACE fields must be copied unchanged.

A sample is **usable** when the first answer or the revised one passes every check. Otherwise
it is rejected and its problems are kept.

### 6. Acceptance and identity

- The pipeline replaces the document's `model_version` and every `provenance` before loading.
  The version label is `<domain label>-gen-<model>-s<NN>` at revision 0. In the label, every
  character of the model name outside letters, digits, `-` and `_` becomes `-`
  (`gemma4:31b-cloud` gives `gemma4-31b-cloud`), so that a label is a valid file name
  everywhere. The provenance source carries the exact model name, the sample and the first 12
  hex digits of the prompt hash.
- A usable sample is a **candidate**: a `DomainIR` and a `ProblemIR`, with no parameter value.
- A fitted candidate gets its own version from the fitter (`fit_parameters(..., version=...)`),
  as in T8.

### 7. The data check

**A candidate is rejected on a dataset when the fit leaves at least one unexplained
transition**: `pomdp.fit.fit_parameters(candidate, problem, episodes).unexplained > 0`.

- "Unexplained" is the fitter's existing report (ADR T8, decision 2): the initial state is
  outside the model's support, the action is not applicable in the model, no outcome gives the
  recorded post-state, or no reading gives the recorded observation. The first five are kept
  as examples with their reasons.
- The check is exact: it compares states and names, and uses no probability threshold.
- It is monotone: a candidate rejected on N episodes is rejected on every superset.
- No new production code. The interface check guarantees that the candidate declares the
  predicates of the recorded states, so the fitter's `KeyError` path cannot be reached; a test
  covers it.
- This is the smallest form of "statistics decides": data can veto a structure. It does not
  rank candidates. Choosing between structures that all pass (for example one shake parameter
  instead of two) needs a likelihood and belongs to T10.

A candidate is **consistent** when the pool of all 10,000 exploration episodes rejects nothing.

### 8. Sampling and models

- K = 20 samples per model on the test domain, 10 on the pilot. Temperature 0.7 and seed = the
  sample number, as in G0. `max_tokens` 16384 and `num_ctx` 32768, twice G0's output budget,
  because two of the three models think before they answer and the thinking counts against
  the budget. No cache. Thinking is left at the service default for every model, as in G0; the
  writer stores the length of the thinking text. The options are the same for all models.
  (Changed on 2026-12-16: the output limit by Amendment 3, and thinking is switched on for
  every model by Amendment 5.)
- The thesis plan says "temperature 0". At temperature 0 a model gives one answer, and a yield
  cannot be measured from one answer. Generation is offline work, not the runtime track, which
  stays at temperature 0 (`nl/runtime_config.py`). One temperature-0 sample of the gated model
  (seed 42) is recorded and reported.
- **Gated model: `gemma4:31b-cloud`** (Ollama cloud, the owner's sign-in), named before any
  run and not changed after it.
- **Stronger model: `kimi-k3:cloud`**, one open-weights model on the same Ollama cloud sign-in,
  named on 2026-12-16 before any pilot call (Amendment 1). Same prompt, same seeds, same
  pipeline, fully evaluated, reported and not gated.
- **Small model: `gemma4:e4b`** (local), 10 samples, reported.

### 9. The protocol

- **Development domain: CoopGrid-Jam-PO r2. Test domain: CoopGrid-Wedge-PO.**
- The pilot runs 10 samples per cloud model on the development domain, through the whole
  pipeline up to the data check (Jam-PO exploration data from `tests/t8_data.py`; no solve).
- Prompt wording may change only from pilot results, at most twice. Every pilot run is kept
  and labelled.
- **Pilot stop rule** (owner, 2026-12-16), on the gated model: fewer than 8 of 10 usable after
  one feedback round means stop and ask the owner. The spike had 10 of 10.
- Before the first live call on the test domain, the stimuli and the prompt manifest are
  committed. **The test-domain run is made once.** A sample that has a recorded answer is never
  asked again; an interrupted run resumes at the next sample.
- The raw answers are committed before the evaluation grid runs.
- A live answer cannot be reproduced. The review replays the committed answers offline and
  never calls the LLM as a check.
- The evaluation harness is finished and tested on stand-in candidates before any answer for
  the test domain exists: the true structure, and four hand-edited variants (a pull never
  wedges; one shake parameter for both cases; Inspect allowed anywhere; Inspect only at a
  handle).

### 10. The evaluation

Data: the T8 stage-A datasets, unchanged (20 streams of uniform exploration; N in {5, 10, 20,
50, 100, 200, 500}; dataset d at N is the first N episodes of stream d). Evaluation: the real
loop on the real backend, seeds 0-1999, `composition_for(tables, policy, version)`, scored on
the true reward as in T7 and T8.

For every candidate c, stream d and N:

1. fit on the first N episodes of d; if the data check rejects c there, stop;
2. compile; solve with `julia/solve_many.jl` (unchanged); audit (ADR T8, decision 7); evaluate.

Definitions:

- `A(d, N)`: the candidates not rejected at (d, N).
- `G(d, N)`: the mean return over `A(d, N)`. If `A(d, N)` is empty, `G(d, N)` is the return of
  T8's tabular model at (d, N), the model the same data gives without an LLM.
- `F(d, N)`, `B(d, N)`: T8's true-structure fit and tabular model, read from
  `docs/thesis/results/t8/learning_curves.json`.
- Gate statistics at N = 100: the mean over d of `G − F` and of `G − B`, with a 95% bootstrap
  interval over the 20 streams (the G-F method). The candidate set is fixed; its spread is
  shown per candidate.

Identical fitted models are solved once: a model is keyed by its numeric content (state,
action and observation lists, transition, observation and reward tables, initial belief,
discount, terminal states), not by its version stamps. A candidate with the true structure
therefore gives T8's numbers again, and a test requires that. A model with more than 200
states is not solved and is reported (the true model has 40).

Reported per candidate:

- **DBN edges** against the true model. An edge is (skill, kind, predicate name), with kind
  "reads" (preconditions and outcome cases), "changes" (effects) or "observes:<channel>"
  (observation cases). Literals are reduced to their predicate name; `equals` atoms add no
  edge. Precision and recall over the edge sets, from `pomdp.dbn.dbn_view`.
- **Preconditions** against the true model, over the true model's 20 reachable literal states
  and 16 actions: the number of (state, action) pairs where the candidate is stricter, and
  where it is looser. (The compiled model has 40 states: each literal state once more with
  the no-op mark, which no precondition reads.)
- The parameter count; the unexplained transitions on the pool with the first examples; for
  each stream the smallest N that rejects the candidate; its own curve.

Reported once: the mean return at N = 100 **without** the data check (every usable candidate
is solved and run, rejected or not), with its discrepancies and halts.

### 11. Where the results live

`docs/thesis/results/t9/`:

- `stimuli/`: the two descriptions and `manifest.json` (hashes of the four prompt parts per
  domain, the models, the options);
- `replies/<run>/<model>/sNN.json`: every round of every sample, as stored by the writer;
- `candidates.json`: per sample the problems of each round, the verdict, the stamped document
  when usable, the structure metrics;
- `generation_curves.json`: one record per distinct fitted model, the index from (candidate,
  stream, N) to it, the curves, the gate values;
- `policies/`: the stream-0 policies of one consistent candidate, for the offline replay.

## Limits

- **The hidden facts are named.** The LLM is told which facts exist and are hidden. It decides
  what they do. Inventing hidden variables needs fitting from observations only, which is a
  later ablation.
- **The data check cannot reject a precondition that is looser than the backend's.**
  Exploration tries only calls the domain allows, so the data never contain the call. In the
  loop the hand-written twin filters such a call before it is offered
  (`PomdpServices.plan`). The "looser" count reports it. Two measured cases, one with a cost
  in return and one with a planner failure, are in Amendment 7.
- **A coarser structure passes the data check.** Merging two probabilities into one
  contradicts no single transition. The DBN edges do not show it either, because they are
  taken at the level of predicates; the parameter count and the return show it (stand-in
  `one_shake`: 0 unexplained transitions in 10,000 episodes, return 0.80 against 1.34 at
  N = 100).
- **The two domains share the movement skills.** `Goto` and `Enter` are the same in the
  development domain and the test domain, and two prompt rules were extended from the gated
  model's errors on exactly these skills (Amendment 3). The test-domain result is therefore
  not an independent test of the movement rules. It is one for what the test domain adds: the
  wedge, the two shake cases and the inspection.
- **The cloud models are not reproducible.** The committed answers are the record.
- **One description, written by the author of the pipeline.** The description was written once
  and not tuned on the test domain; the prompt was tuned on another domain. A description by a
  third person is not tested.
- **Yields are from 20 samples per model.** A yield of 10 in 20 has a wide interval; the gate
  thresholds are coarse on purpose.

## Debt

- **DEBT-T9-TWO-CHECKERS.** The IR rules exist twice: `shared/skill_ir.py` raises on the first
  problem, the list checker returns all. The agreement test guards the pair. Cleanup: the T10
  ADR decides whether typed patches validate through the list checker; the two are unified
  then, or the list checker is dropped.

  Known gaps, found in S1 (2026-12-16) and pinned by `tests/test_t9_generation.py`
  (`TestAuthority`). Each passes the list checker, the interface check and the generation
  rules; the IR refuses it; its message is then the one problem of the round:
  - one outcome adds and deletes the same literal (`check_dbn`);
  - an `equals` atom compares a parameter and a constant of different types;
  - a value that must be `true` or `false` is another JSON value, in an effect, a case atom or
    a predicate (the interface comparison treats `1` and `true` as equal);
  - an outcome label that is not a name;
  - an unknown key inside a parameter, a case, an outcome or an atom (unknown domain, problem
    and skill keys are reported by the interface check);
  - a `hidden_prior` literal whose argument has the wrong type.

  *Note added 2026-12-24 (independent audit, finding B-01; the text above is unchanged).* The
  list is not complete: ten further classes pass the list checker and are refused by the IR. They
  are named in the running record, "Independent repository audit: corrections (2026-12-24)",
  limitation L3. Each is refused at acceptance, where the IR decides.

  The list checker was not extended: it stays the spike's rule set, whose agreement with the IR
  was measured on the recorded answers.

## Code impact

- New: `pomdp/generation.py`; `tests/t9_live.py`; `tests/t9_generation.py`;
  `tests/test_t9_generation.py`; `tests/test_t9_curves.py`; `docs/thesis/results/t9/`.
- Changed: `pomdp/__init__.py` (exports); `.claude/rules/v1-scope.md`,
  `.claude/rules/legacy-packages.md`, `CLAUDE.md` (the generation core and the second DSPy
  site); `docs/thesis/THESIS_IMPLEMENTATION.md`; `docs/refactor/REFACTOR_STATUS.md` (pin);
  `tests/test_p3_nl.py` (one line: `tests/t9_live.py` becomes a second excepted file of the
  dspy scan, decision 3).
  Additive changes to `tests/t8_learning.py` or `tests/t8_data.py` only if the harness needs
  them.
- Not changed: `runtime/`, `shared/`, `kit/`, `app/`, `domain/`, `symbolic/`, `nl/`, the four
  domain packages, `julia/`, `pyproject.toml`, `requirements.txt`, the CI workflow, the T5-T8
  tests, artifacts and result files, the spike directories.

## Amendments

Any prompt change from the pilot is recorded here before the test-domain run.

### Amendment 1 (2026-12-16, before any pilot call): the stronger model is `kimi-k3:cloud`

The plan's rule: the largest open-weights general chat model that the owner's Ollama cloud
sign-in offers, one model only.

How it was found. The catalogue page could not be read from this session, so the local Ollama
daemon (0.21.0) was asked about candidate names with `ollama show`. The list below is what
those probes found; it is not claimed to be the whole catalogue.

| Model | Parameters (`ollama show`) | Weights |
|---|---|---|
| `kimi-k3:cloud` | 2.81 x 10^12 | published by Moonshot AI on 2026-07-27 under its own "Kimi K3 License" (download, self-hosting and fine-tuning allowed; a separate agreement for large model-as-a-service businesses) |
| `deepseek-v4-pro:cloud` | 1.65 x 10^12 | published under the MIT license |
| `kimi-k2.6:cloud` | 1.04 x 10^12 | not checked |
| `glm-5.2:cloud`, `glm-5.3:cloud` | 0.76 x 10^12, 0.75 x 10^12 | not checked |
| `glm-5.3-flash:cloud` | 0.32 x 10^12 | not checked |
| `nemotron-3-super:cloud`, `gpt-oss:120b-cloud` | 0.12 x 10^12 each | not checked |
| `gemma4:31b-cloud` (the gated model) | 0.033 x 10^12 | open (Gemma terms) |

The weights column for the first two rows is from a web search on 2026-12-16 (news reports and
the model cards they quote), not from reading the licences.

- A one-word test call reached `gemma4:31b-cloud`, `kimi-k3:cloud` and `deepseek-v4-pro:cloud`
  on the owner's sign-in.
- `kimi-k3:cloud` thinks by default. With an output limit of 64 tokens its answer ended in a
  stray template token; with a normal limit it returned clean JSON, with thinking on and off.
- **Fallback, fixed now.** If more than 2 of the first 10 pilot calls to `kimi-k3:cloud` fail at
  the transport level (an error, an empty completion or a completion cut at the token limit),
  the stronger row uses `deepseek-v4-pro:cloud` instead and the record says so. The rule reads
  transport facts only, never the quality of a model, and it is applied on the development
  domain before any test-domain call.

### Amendment 2 (2026-12-16): the pilot `pilot1`, and the diagnostic run `diag1`

**Pilot `pilot1`**: development domain, 10 samples per model, prompt hash `5c0ef02732e7`,
replies in `docs/thesis/results/t9/replies/pilot1/`, summary in `pilot.json`. "Consistent"
means 0 unexplained transitions in 400 exploration episodes (streams 0 and 1, 200 each).

| Model | Usable, first answer | Usable after one revise | Consistent | Mean seconds per call | Mean completion tokens | Thinking text |
|---|---|---|---|---|---|---|
| `gemma4:31b-cloud` (gated) | 10 of 10 | 10 of 10 | **0 of 10** | 7.8 | 3,375 | none |
| `kimi-k3:cloud` | 10 of 10 | 10 of 10 | **10 of 10** | 92.7 | 12,527 | 38,627 characters on average |

- The pilot stop rule did not trigger: 10 of 10 usable. No revise call was needed, no
  transport error, no cut answer, no disagreement between the list checker and the IR.
- The gated model's ten models are all contradicted by the data, in the two movement skills.
  - Nine of ten never delete the old place: `Goto` and `Enter` add `at(agent, place)` and have
    no negative effect `at(agent, *)`, so an agent is at two places. They leave 2,009 and 2,083
    unexplained transitions in the two streams.
  - Ten of ten write the corridor rule wrongly. Eight refuse any walk to `handle_right` while
    A is on `handle_left` (and the mirror case), with no test of which agent walks. That is
    not the rule of the description, and it forbids the position the joint pull needs.
- The stronger model's ten models are all right in both points.
- **This is worse than the spike on the same model.** In the T2e spike `gemma4:31b` deleted
  the old place in 20 of 20 final models and bound the corridor rule to the walking agent in
  most. The drop therefore comes from the T9 prompt setup or from a change of the cloud model.
- What differs from the spike: (1) DSPy's layout, with the rules in a system message and the
  parts in a user message, against one user message; (2) the prompt has 5,400 tokens against
  2,000, because the JSON parts are indented and the example's interface is shown twice;
  (3) the interface and rule F11; (4) the r2 description; (5) possibly the cloud model.
- Correction to decision 8: `gemma4:31b-cloud` returns no thinking text at the service
  default, in the pilot and in the spike (about 4 characters per generated token in the
  spike's replies). Of the two cloud models only `kimi-k3:cloud` thinks by default.
- Two of the gated model's answers (samples 4 and 10) are byte-identical. Whether the cloud
  service uses the seed is not known; the request carries it.
- `kimi-k3:cloud` used up to 14,554 of the 16,384 output tokens. The test domain needs a
  longer answer, so the output limit is raised before the test-domain run (below).

**Diagnostic run `diag1`** (design fixed before its results; results below when it has run).
It finds which difference causes the drop, before any wording change. Gated model only,
development domain only, first answers only (no revise call), seeds 1 to 5, 4 arms, 20 calls.
It is not a pilot of the frozen prompt and it changes nothing in it.

| Arm | What it is | What it isolates |
|---|---|---|
| `spike` | the T2 spike's prompt, description and options, sent as the spike sent them | whether the cloud model still writes the movement skills right |
| `one_message` | the five parts of `pilot1`, in one user message, with no DSPy adapter | DSPy's layout |
| `compact` | `pilot1` through DSPy, the three JSON parts without indentation | the length of the prompt |
| `one_message_compact` | both changes | whether the interface can be kept at all |

Reading: per arm, how many of 5 delete the old place in `Goto` and `Enter`, and how many have
the corridor rule right (for the three arms with an interface: 0 unexplained transitions in
the 400 episodes).

**Results of `diag1`** (2026-12-16; 20 calls; replies in
`docs/thesis/results/t9/replies/diag1/`, usable and consistent counts in its `summary.json`).
The two structure columns were read from the stored answers by the reviewer: "old place
deleted" means that every outcome of `Goto` and of `Enter` that adds `at(agent, ...)` also
deletes `at(agent, *)`; "corridor rule right" means that both refusals test the walking agent,
the destination and the other agent's place, and that no other case refuses.

| Arm (5 samples each) | Valid JSON | Usable, first answer | Old place deleted | Corridor rule right | Consistent |
|---|---|---|---|---|---|
| `spike` | 5 | 3 (rules only) | 5 | 2 | not measurable (own names) |
| `one_message` | 5 | 4 | 3 | 1 | 1 |
| `compact` | 1 | 1 | 0 | 1 | 0 |
| `one_message_compact` | 2 | 1 | 0 | 1 | 0 |
| for comparison: `pilot1`, gated model (10 samples) | 10 | 10 | 1 | 0 | 0 |
| for comparison: T2e spike in November, final models (20) | 20 | 20 | 20 | 11 | not measurable |

What the run shows:

1. **The cloud model has not changed.** The spike's prompt gives today what it gave in
   November: the old place is deleted every time, and the corridor rule is right in about half.
2. **Shorter JSON is worse.** With the JSON parts unindented the model answers in unindented
   JSON and breaks it (6 of 10 answers are not valid JSON). The indentation stays.
3. **DSPy's default layout is one cause.** With the same five parts in one user message the
   old place is deleted in 3 of 5, against 1 of 10 through DSPy's layout (rules in the system
   message, parts in the user message). With 5 samples this is an indication, not a proof
   (one-sided Fisher test, p = 0.08).
4. **The corridor rule is a limit of the gated model, not of the layout.** It is right in 2,
   1, 1 and 1 of 5 in the four arms and was right in 11 of 20 in November. The T2 rubric had
   counted 17 of 20, because it only asked for an `equals` atom in a `Goto` case. The gate's
   forecast for item 3 ("17 of 20 right on the easier domain") rested on that count and was
   too high: with the data check, about half is the most this model reaches on this rule.

Consequence for the gate, stated before the test-domain run: the thresholds stay as fixed.
Item 3 (at least 10 of 20 consistent) is unlikely to be met by the gated model. The plan's
rule for that case holds: both models are reported, the verdict is given on the gated model,
and the owner chooses the model for T10.

### Amendment 3 (2026-12-16, after `diag1`): the layout, two rules, the output limit

The first of at most two prompt changes (decision 9). It applies to both domains and to every
model. Pilot run `pilot2` measures it on the development domain.

1. **Layout: one user message, DSPy signature kept** (owner decision, 2026-12-16; asked because
   the pilot was clearly worse than the spike on the gated model). The signatures and the
   module stay. The layout is a pure function of the request in the core
   (`pomdp.generation.messages_of`), so it is tested offline; a small adapter in
   `tests/t9_live.py` hands these messages to the LM unchanged:
   - write request, one user message, blocks separated by a blank line: the instructions; the
     line `EXAMPLE INTERFACE (a different domain)` and the example's interface; the line
     `EXAMPLE MODEL (written for the example's INTERFACE)` and the example's model; the line
     `INTERFACE` and the interface; the line `ENVIRONMENT DESCRIPTION` and the description.
     This is the `one_message` arm of `diag1`.
   - revise request, three messages, as T2e sent it: that user message, the previous answer as
     the assistant's message, the problems text as a second user message.
   - The completion as a whole is the answer; `extract` (decision 4) reads the JSON from it.
2. **Rule F5 gains four lines**: an effect changes only what it names, so a move must delete
   the old position, with the effect written out. Reason: 9 of 10 models of the gated model
   in `pilot1` never deleted it.
3. **Rule F7 gains six lines**: a rule about one particular object tests the skill's own
   parameters with `equals` atoms, with one abstract example. Reason: 8 of 10 models of the
   gated model in `pilot1` wrote the corridor refusals without testing who walks.
   The exact text of both rules is in decision 2.
4. **Output limit**: `max_tokens` 32768 and `num_ctx` 65536 for every model (were 16384 and
   32768). Reason: `kimi-k3:cloud` used up to 14,554 output tokens on the smaller domain, and
   its thinking counts against the limit.

Not changed: the descriptions, the example, rules F1-F4, F6 and F8-F11, the checks, the
feedback text, temperature and seeds.

What this means for the test domain: `Goto` and `Enter` are the same skills in both domains, so
the two rule changes were developed on the very movement rules the test domain has. What the
test domain adds (the wedge, the two shake cases, the inspection) was never part of prompt
development. The limits section says so.

### Amendment 4 (2026-12-16): the pilot `pilot2`

`pilot2`: development domain, 10 samples per model, the prompt of Amendment 3 (prompt hash
`8a88ff6c7636`), one feedback round allowed, replies in
`docs/thesis/results/t9/replies/pilot2/`, summary in `pilot.json`.

| | `gemma4:31b-cloud` (gated) | `kimi-k3:cloud` |
|---|---|---|
| Usable, first answer | 7 of 10 | 10 of 10 |
| Usable after one revise | 10 of 10 | 10 of 10 |
| Consistent with the 400 episodes | **2 of 10** | **10 of 10** |
| Old place deleted in `Goto` and `Enter` | 7 | 10 |
| Corridor refusals bound to the walking agent | 6 | 10 |
| Revise calls | 3 | 0 |
| Mean seconds per call | 7.4 | 75.5 |
| Completion tokens, mean and maximum | 3,404 and 3,531 | 12,088 and 19,040 |

- The pilot stop rule did not trigger. No transport error, no cut answer.
- The stronger model's longest answer used 19,040 output tokens, above the old limit of
  16,384: the higher limit of Amendment 3 was needed.
- The gated model's three unusable first answers were slips of JSON syntax; the one feedback
  round repaired all three.
- Against `pilot1`, the gated model went from 0 to 2 consistent, from 1 to 7 with the old place
  deleted, and from 0 to 6 with the refusals bound to the walking agent.
- Its eight inconsistent models all fail in `Goto`:
  - two have the refusals right but leave out the exception for an agent in the goal room
    (137 unexplained transitions each);
  - two allow `Goto` only from the hall (1,836 each);
  - four still have the refusals reversed or unbound, as in `pilot1` (1,065 to 2,901); two of
    these also do not delete the old place in `Goto`.
- This was the last of the three approved pilot runs. The prompt of Amendment 3 is frozen:
  `tests/test_t9_pilot.py` requires the stored write request of `pilot2` to equal the request
  built from the current sources.

Open with the owner on 2026-12-16 after this run: which model the gate is measured on, and
whether the gated model gets one more development run in which it reasons before it answers.
Both are settled in Amendment 5.

### Amendment 5 (2026-12-16): the reasoning-first run `diag2` and the gated-model rule

**Owner decision, 2026-12-16** (after `pilot2`). The owner accepted the recommendation and
asked in addition for a check of which DSPy capabilities could help. What that fixes:

1. One more development run for the gated model, in which it reasons before it answers. It
   is a fourth development run (three were approved), and it may change the setting "thinking
   at the service default" of decision 8.
2. **The gated-model rule.** `gemma4:31b` stays the gated model if at least 5 of its 10 models
   in the reasoning-first run agree with the 400 episodes. Otherwise `kimi-k3:cloud` is the
   gated model and `gemma4:31b` is reported as the smaller row. The thresholds of gate G-G do
   not change. The gated model is fixed by this rule before the test-domain run and is not
   changed after it.
3. A check of what else DSPy offers for this task.

**The run `diag2`.** Development domain only, `gemma4:31b-cloud` only, seeds 1 to 10, the
pipeline exactly as in `pilot2` (one feedback round, the data check on the 400 episodes).
Three arms. Each differs from the configuration of `pilot2` in one thing:

| Arm | The one difference | DSPy capability |
|---|---|---|
| `think` | The model's own thinking is switched on: the LM option `reasoning_effort`, which reaches Ollama as `think: true`. The prompt is unchanged. | the LM's reasoning option |
| `cot` | `dspy.ChainOfThought` in place of `dspy.Predict`: an output field `reasoning` before `model`. The adapter adds the block below as the last block of the user message. | `dspy.ChainOfThought` |
| `demo` | One worked example (interface, description and model) as a DSPy demo, shown after the lamp example under the three headings below. | demos (`dspy.LabeledFewShot`) |

The block of the arm `cot`:

```text
ANSWER FORMAT
Answer in two parts. First write the line REASONING and, under it, think step by step in order
to write the model. Then write the line MODEL and, under it, the JSON object and nothing else.
```

- The answer handed to the pipeline is the text after the last line that is exactly `MODEL`;
  with no such line it is the whole completion.
- A revise request of this arm is: the user message with the block, the previous answer as
  the pipeline holds it, the problems text.

The demo of the arm `demo`:

- The item `lift-24` of the G0 training corpus (`docs/thesis/spikes/g0_dspy/corpus.json`).
  Rule of choice, stated before the run: the first item of the file that is in the training
  split, is outside the `rooms` family and has a skill that deletes a position with `*`.
- The `rooms` family is excluded because its models have the corridor and the door of the two
  domains of this study; such a demo would show the part of the structure that is under test.
- `lift-24` passes the production checker against its own interface (all 40 corpus models do).
- It is shown between the lamp example and the block `INTERFACE`, as three blocks with the
  heading lines `SECOND EXAMPLE INTERFACE (another domain)`,
  `SECOND EXAMPLE ENVIRONMENT DESCRIPTION` and
  `SECOND EXAMPLE MODEL (written for the second example's INTERFACE and DESCRIPTION)`.

**Rules, stated before the run.**

1. The two reasoning arms, `think` and `cot`, are the run the owner approved. Let `c` be the
   larger of their two counts of consistent models.
   - `c` at least 5: that arm's configuration is used for every model in the test-domain run,
     and `gemma4:31b` stays the gated model. On a tie the arm is `think`, which changes no text.
   - `c` below 5: nothing is adopted. The configuration of Amendment 3 stays, the one the
     stronger model was measured with, and `kimi-k3:cloud` is the gated model.
2. The arm `demo` answers the owner's question on DSPy. It is reported. It is not adopted in
   T9 without a new owner decision.
3. If `cot` is adopted, it is the second and last wording change, and the stronger model has
   no development measurement with it. It then gets 3 samples on the development domain with
   the adopted prompt, only to see that its answers are usable and not cut. Nothing is changed
   after that check; if one of the three is cut or unusable, the owner is asked.
4. If the model returns no thinking in the toy call of `think`, that arm is not run.
5. No call with the test domain's texts. A sample with a stored reply is not asked again.

Calls: at most 4 toy calls and 20 per arm; about 40 are expected.

**What else DSPy 3.1.0 offers, and where it stands for this task.**

| Capability | In T9 |
|---|---|
| Typed signature, module, own adapter | Used. |
| The LM's reasoning option | Arm `think`. |
| `ChainOfThought` | Arm `cot`. |
| Demos (`LabeledFewShot`; `BootstrapFewShot` and `KNNFewShot` choose them automatically) | Arm `demo`, one demo chosen by a stated rule. Automatic choice needs a metric over several domains with data; two domains have a backend. |
| `Refine`, `BestOfN` | The feedback round is the same idea with the checker as the judge. With the data check as the judge it is the repair loop of T10. Over the 20 samples the data check already keeps the models that agree with the data. |
| `MultiChainComparison` | Not tried. Several drafts compared by the same model; several calls per sample. |
| `JSONAdapter`, structured output | Not used. It would remove the slips of JSON syntax (3 of 10 first answers in `pilot2`), which the feedback round already repairs. It does not touch the rules that fail. |
| `MIPROv2`, `GEPA`, `COPRO`, `SIMBA` | Not in T9 (the approved plan). `GEPA` is the plan's stretch goal. The data check gives the textual feedback it needs. Optimized on one development domain, the instructions would fit that domain. |
| `BootstrapFinetune`, `BetterTogether` | Weights. Phase T2c tuned `gemma4:e4b`: valid on domains like the training ones (9 of 10), 0 of 10 on the unseen domain. Not in T9. |

**Results of `diag2`** (2026-12-16; 38 live calls: 4 toy calls, then 10, 14 and 10; replies
in `docs/thesis/results/t9/replies/diag2/`):

| | `pilot2` (no change) | `think` | `cot` | `demo` |
|---|---|---|---|---|
| Usable, first answer | 7 | 10 | 6 | 10 |
| Usable after one revise | 10 | 10 | 10 | 10 |
| Consistent with the 400 episodes | 2 | **8** | **0** | **0** |
| Old place deleted in `Goto` and `Enter` | 7 | 9 | 3 | 10 |
| Revise calls | 3 | 0 | 4 | 0 |
| Mean seconds per call | 7.4 | 17.3 | 8.7 | 7.0 |
| Completion tokens, mean and maximum | 3,404 and 3,531 | 7,885 and 9,416 | 3,972 and 4,384 | 3,419 and 3,472 |
| Thinking text, mean characters | 0 | 13,873 | 0 | 0 |

- **The model's own thinking is what helps: 8 of 10 against 2 of 10** (one-sided Fisher exact
  test, p = 0.012). Every call of the arm returned thinking text (10,547 to 18,176 characters).
  The two models that fail: one allows `Goto` only for an agent that is at no place, the
  other allows `Enter` only for such an agent.
- **Reasoning written into the answer does not help.** With `ChainOfThought` the model wrote
  about 1,700 characters of reasoning and 0 of 10 models agree with the data; 7 of the 10 do
  not delete the old place.
- **A second worked example does not help either.** With the demo all 10 models delete the old
  place, as the demo shows, and 0 of 10 agree with the data: 7 leave out the exception for an
  agent in the goal room, 3 have the refusals wrong.
- The structure marker "corridor refusals bound to the walking agent" passes only 4 of the 8
  consistent models of `think`. The other four state the two refusals correctly and add
  further cases to the list (the place is taken, the agent is already there); the marker
  accepts only the two refusals alone. The data check is the criterion; the marker is a
  reading aid and is too strict here.
- Four of the 8 consistent models of `think` have no negative precondition on `Goto` and
  state "the place is taken" as a refused outcome. That is a looser precondition than the
  backend's, which the data cannot reject (the limit "A looser precondition passes the data
  check"); the count of looser pairs is reported per candidate on the test domain.
- A slip in the stored record: in the options of the arms `cot` and `demo` the field
  `adapter` still carries the default layout's sentence ("the whole completion is the
  answer"). The fields `arm`, `module` and `demo` and the manifest's block text say what each
  arm did; the stored messages are checked against the arm's layout by a test. No number
  depends on that field.

**What follows, by the rules stated before the run.**

- `c` = 8, at least 5: **`gemma4:31b` stays the gated model.**
- **The configuration of `think` is used for every model in the test-domain run**: the prompt
  of Amendment 3 unchanged, and thinking switched on (`reasoning_effort`, which reaches Ollama
  as `think: true`). `kimi-k3:cloud` thinks by default, so for it the option states what the
  service already did; its `pilot2` numbers stand. `gemma4:e4b` lists the capability.
- No wording change was made: one of the two allowed changes is still unused.
- Rule 3 does not apply (the adopted arm changes no text), so no further call is made on the
  development domain.
- The arm `demo` is not adopted and there is nothing to ask the owner about it: it did not
  help.

### Amendment 6 (2026-12-16): the test-domain run `test1`, fixed before its first call

- **Prepared and committed before any call with the test domain's texts**:
  `docs/thesis/results/t9/replies/test1/manifest.json` and `request.json`, written by
  `python -B -m tests.t9_generation --prepare wedge --run test1`, which makes no LLM call.
  Prompt hash `d30a5c608ff8110f7e17a002a61c3ca9b6b540251ed3e89c491ab633272c437e`. The
  instructions and the lamp example are those of `pilot2`; the interface and the description
  are the test domain's (`stimuli/description_wedge.md`).
- **The plan** (`tests.t9_generation.TEST_PLAN`, pinned by a test), in the order it is run:

  | Row | Model | Samples (seed = sample) | Temperature | Role |
  |---|---|---|---|---|
  | `gemma4:31b-cloud` | `gemma4:31b-cloud` | 1 to 20 | 0.7 | gated |
  | `gemma4:31b-cloud@t0` | `gemma4:31b-cloud` | 42 | 0 | reported; never one of the 20 |
  | `kimi-k3:cloud` | `kimi-k3:cloud` | 1 to 20 | 0.7 | stronger, reported |
  | `gemma4:e4b` | `gemma4:e4b` (local) | 1 to 10 | 0.7 | small, reported |

- **Options, the same for every row except the temperature**: thinking on, `max_tokens` 32768,
  `num_ctx` 65536, no cache, one feedback round.
- **The command**, run once by the reviewer:
  `MAAOS_LIVE_LM=1 python -B -m tests.t9_generation --live wedge --run test1 --test-domain-run`.
  It refuses to start unless the committed manifest and request equal the current sources.
- **During the run.** A sample with a stored reply is never asked again. A sample whose every
  transport attempt failed has no reply; it is recorded as a transport failure and is asked
  again only if the command is resumed after an interruption. The transport rule of
  Amendment 1 was applied on the development domain and did not trigger. In the test run the
  code stops the stronger row when more than 2 of its first 10 calls fail at the transport
  level; no other model is started in its place without the owner.
- **Before the run**: three calls with the toy request (sample 1000) checked the final options
  on each model. `gemma4:e4b` ran with the full context on the local GPU and returned no
  thinking text on the toy request, although it lists the capability; what it does on the
  real prompt is recorded. 111 live calls were made in the phase before this run, none with
  the test domain's texts.

**The run, generation side** (2026-12-16; 63 calls, every one answered at the first attempt;
no transport failure, no empty and no cut answer; raw replies committed before the evaluation
grid; `docs/thesis/results/t9/replies/test1/summary.json`):

| Row | Samples | Usable, first answer | Usable after one revise | Calls | Mean seconds per call | Completion tokens, mean and maximum | Thinking text, mean characters |
|---|---|---|---|---|---|---|---|
| `gemma4:31b-cloud` (gated) | 20 | 18 | **19** | 22 | 17.5 | 8,086 and 9,758 | 12,850 |
| `gemma4:31b-cloud@t0` | 1 | 1 | 1 | 1 | 20.8 | 8,873 | 15,697 |
| `kimi-k3:cloud` | 20 | 20 | **20** | 20 | 88.9 | 14,761 and 25,620 | 46,754 |
| `gemma4:e4b` | 10 | 0 | **0** | 20 | 71.7 | 6,216 and 8,369 | 7,322 |

- The gated model's one unusable sample (s10) gives `Inspect` outcome cases with a single
  outcome, before and after the feedback round.
- The small model thinks on the real prompt. Six of its 10 final answers are not valid JSON;
  the other four have 5 to 16 rule problems.
- The stronger model's longest answer used 25,620 output tokens, below the limit of 32,768
  and above the first limit of 16,384.

### Amendment 7 (2026-12-16, after the gate was measured): two more gemma sizes, run `test1b`

**Owner, 2026-12-16.** During `test1` the owner asked whether `gemma4:e4b`, the 12b and the 26b
model had been tested, and approved the proposal that followed: download gemma4:12b (about
8 GB) and gemma4:26b (about 18 GB) with Ollama and run 10 test-domain samples of each as two
extra reported rows, after the evaluation grid has finished. The downloads need a newer
Ollama;
the owner upgraded it from 0.21.0 to 0.40.22 after the gate was measured and the pull request
was opened.

- **Rows**: `gemma4:12b` and `gemma4:26b` (a mixture-of-experts model; about 4B of its
  parameters are active per token), both local; samples 1 to 10, temperature 0.7. With
  `gemma4:e4b` and `gemma4:31b` of `test1` they give four sizes of one family.
- **The prompt, the pipeline and the options of `test1`**: the committed request (prompt hash
  `d30a5c608ff8`), one feedback round, thinking on, `max_tokens` 32768, `num_ctx` 65536. They
  are their own run `test1b`, prepared and committed before its first call.
- **Reported, not gated, and added after the gate was measured.** No item of G-G reads them.
  `generation_curves.json` of `test1` is not regenerated. Nothing in the prompt, the options
  or the checks changes because of them. The rule "the test-domain run is made once" keeps
  the prompt from being tuned on the test domain; these rows use the frozen prompt and
  cannot change it.
- **Another Ollama version.** `test1` ran on 0.21.0 and `test1b` runs on 0.40.22, so the local
  `gemma4:e4b` row of `test1` and the two new rows are not on the same runtime version. The
  manifest records the version.
- **Hardware rule, stated before any call** (one 12 GB GPU, 15 GB of memory). Each model first
  gets a speed probe: one call with a fixed counting prompt, no domain text, thinking on and
  `num_ctx` 65536; the rate is read from Ollama's own counters.
  - If the model does not load, or generates fewer than 8 tokens per second, the probe is
    repeated once with `num_ctx` 32768. The longest request of `test1` had about 10,700 prompt
    tokens and no gemma answer used more than 9,758 output tokens, so the smaller context
    cuts nothing. The row then runs with that context, and the manifest and the record say so.
  - If that fails too, the row is not run and is reported as not run. At fewer than 8 tokens
    per second a row of up to 20 calls of about 8,000 tokens would need more than 5 hours.
  - No other option changes. One call with the toy request through the writer follows.
- **Evaluation**: the same grid code on the usable models of `test1b`, written to
  `docs/thesis/results/t9/test1b/`; every number is "reported".

**The probes (2026-12-16, Ollama 0.40.22, before the first call of `test1b`).**

| Model | `num_ctx` | Load | Tokens per second | Placement (`ollama ps`) |
|---|---|---|---|---|
| `gemma4:12b` | 65536 | 37 s | 53.6 | 100% GPU |
| `gemma4:26b` | 65536 | 24 s | 51.2 | 22% CPU, 78% GPU |

Both are above 8 tokens per second, so both rows run with `num_ctx` 65536 and no option
differs from `test1`. The toy call through the writer was answered by each model at the first
attempt (2.6 s and 4.8 s; `think: true` and the options above were sent). These are 4 local
calls with no domain text.

**Prepared before the first call.** `--prepare wedge --run test1b` wrote the manifest and the
request with no LLM call: prompt hash `d30a5c608ff8`, the request file equal to `test1`'s byte
for byte, the options of each row equal to those of `test1`'s gated row, Ollama 0.40.22
recorded.

**Results (2026-12-16; `docs/thesis/results/t9/test1b/generation_curves.json`, sha256
`220d247fcf55`, regenerated twice byte for byte).** 36 calls, each answered at the first
attempt.

| Model | Samples | Usable, first answer | Usable after one revise | Consistent (10,000 episodes) | G at N = 100 |
|---|---|---|---|---|---|
| `gemma4:12b` | 10 | 0 | 4 | 0 | 1.2285, the tabular fallback |
| `gemma4:26b` | 10 | 4 | 9 | 4 | 1.3268 [1.3094, 1.3413] |

For `gemma4:26b`: `G − F` = −0.0163 [−0.0202, −0.0122], `G − B` = +0.0983 [+0.0775, +0.1164];
560 policies of consistent models, no audit failed, 0 faults. The running record has the
table of the four sizes and the rejected models.

Two observations bear on decisions of this ADR:

- **The limit "a looser precondition passes the data check" has a measured cost.** The
  accepted model `gemma4-26b-s03` allows `Inspect` anywhere while the door is closed. It
  returns 1.2793 at N = 100 against 1.3431: the planner takes the best vector among the calls
  the twin allows. The stand-in of decision 10 had 1.2804.
- **The same limit can end in a planner failure.** `gemma4-12b-s10` has no precondition on
  any skill, and the data rejects it only for another error, after 5 to 100 episodes
  depending on the stream. At the 27 grid points where it is still accepted, all 54,000
  evaluation episodes fault: the twin allows none of the three calls its policy holds. The
  12b curve below N = 100 is therefore under the tabular model (0.33 against 0.78 at N = 5).
  Item 6 of the gate counts consistent candidates and is not touched. A check of a policy's
  calls against the twin before it is used would catch the case; it is not built here and is
  a point for the T10 plan.

The three local models are 4-bit quantized (Q4_K_M) and the cloud model `gemma4:31b` is full
precision (BF16); the comparison of sizes does not separate the two.

## Evidence

Measured on 2026-12-16; the tables and the commands are in
`docs/thesis/THESIS_IMPLEMENTATION.md`, "Phase T9". The result file is
`docs/thesis/results/t9/generation_curves.json` (sha256 `32a6e9bf7986...`), regenerated twice
from the committed replies, byte for byte, with no LLM call.

**Gate G-G passed on the gated model `gemma4:31b`** (test domain, 20 samples, thinking on, one
feedback round):

| Item | Measured | Threshold |
|---|---|---|
| 2. Usable | 19 of 20 | at least 16 |
| 3. Consistent with the 10,000 episodes | 11 of 20 | at least 10 |
| 4. Lower bound of `G − F` at N = 100 | −0.0000 (mean −0.0000) | above −0.05 |
| 5. Lower bound of `G − B` at N = 100 | +0.0918 (mean +0.1146) | above +0.05 |
| 6. Policies of consistent candidates | 980, no audit failed, 0 faults | none fails |

Items 1, 7 and 8 hold (the suite, the offline re-checks, the two regenerations, the V1 gates).

What the evidence says about the decisions:

- **The data check (decision 7) does the work it was given.** It rejects 8 of the gated
  model's 19 usable models and 11 of the stronger model's 20. Without it the mean return at
  N = 100 is 1.2113 for the gated model and 1.0329 for the stronger model, against 1.3431
  with it. One rejected model faults in every episode; the models that leave out the wedge
  return 0.779.
- **Every accepted model performs like the hand-written structure.** At N = 100 the generated
  curve equals T8's fit of the hand-written structure (1.3431) and is 0.115 above the tabular
  model.
- **Consistent does not mean identical.** All 9 consistent models of the stronger model are
  numerically the hand-written model at all 140 points of the grid. Of the gated model's 11,
  2 are. The other 9 differ where the data cannot test them: 8 allow calls the true model
  forbids (22 or 44 of the 320 state-action pairs), and one only leaves out a static
  precondition of `ClearJam`. They return the same.
- **The stronger model is not the better writer here.** `kimi-k3:cloud` has 20 usable and 9
  consistent models: 11 leave out that a pull on a jammed door leaves it wedged, which the
  description states. It would miss item 3.
- **Thinking, not wording, moved the gated model** (Amendment 5): 2 of 10 without it and 8 of
  10 with it on the development domain; 11 of 20 on the test domain.
- **The yields are from 20 samples.** 11 of 20 has a 95% interval of 0.32 to 0.77
  (Clopper-Pearson); item 3 is passed by one sample.
- The small model `gemma4:e4b` has no usable model in 10 samples. The temperature-0 sample of
  the gated model is usable and not consistent (it wedges the door on every failed pull).
- **The size rows, added after the gate** (Amendment 7): `gemma4:12b` has 4 usable models of
  10 and none consistent; `gemma4:26b` has 9 usable and 4 consistent, and returns 1.3268 at
  N = 100. They show that a looser precondition, which the data check cannot see, is not
  always harmless: it costs one accepted model 0.064, and it makes the planner fail for a
  model that the data has not yet rejected.
