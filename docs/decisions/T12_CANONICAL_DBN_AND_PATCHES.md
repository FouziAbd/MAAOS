# ADR-T12 — Canonical DBN, typed graph patches, and the model bundle

- Status: Proposed. No production code and no test code is written for this phase until the
  project owner accepts this ADR. Accepted when the owner says so in the pull request that
  carries it.
- Date: 2026-12-20, revised 2026-12-21 after the second design read
- Scope: thesis phase T12, gate G-C (`docs/thesis/THESIS_IMPLEMENTATION.md`). The phase needs new
  scope lines in `.claude/rules/v1-scope.md`; their proposed text is in "Scope lines" below and
  is applied only when the owner accepts the ADR.
- Roadmap: `docs/thesis/DBN_LEARNING_ROADMAP.md`. Review this ADR rests on:
  `docs/thesis/SUPERVISOR_ALIGNMENT_REVIEW.md`.

## Context

### What the supervisor's document asks

Read in full before this ADR was written
(`docs/supervisor/Symbolic_Twin_BoxPush_Implementation_Plan_Self_Contained_v5.docx`). The
sentences this phase answers:

- Sec. 3, artifact `canonical_dbn`: "Derived DBN graph and local conditional models used for
  inspection, learning, validation, and compilation." Artifact `model_patch`: "Typed local
  modification: object/relation addition, parent change, outcome addition,
  distribution/parameter change, interaction addition, observation change, or constraint
  change."
- Sec. 4: "its formal semantics is an explicit canonical DBN. We do not maintain an independent
  Julia simulator model and an independent DBN model."
- Sec. 4.1, skill field `preconditions / applicability`: "Declarative conditions represented
  in the symbolic skill model. In V1 these may intentionally be optimistic and local; they need
  not encode global backend feasibility such as path reachability. No hidden procedural
  feasibility oracle is added to the symbolic planner."
- Sec. 4.1, skill field `depends_on`: "State variables needed by the local execution model.
  Dependencies should be explicit even when inferable from expressions." Field
  `provenance/confidence`: "Source, version, learned/generated status, validation state, and
  optional confidence/support metadata."
- Sec. 4.3: "The DBN builder converts the skill/interaction representation into a canonical
  event-indexed dependency graph. It must expose variables, parent sets, children, local
  conditional models, and provenance. DBN nodes may include current world state,
  active-skill/execution state, executive commands, skill outcomes, interaction outcomes,
  duration/event-time variables, next-state variables, and observations." And: "The local skill
  decomposition and the canonical DBN are two views of the same model. DBN learning operates on
  the canonical graph; edits are projected back to typed skill/interaction fragments so that the
  human-facing model remains local and readable."
- Sec. 4.4: "model maintenance should use local typed patches rather than regenerate a complete
  model", with the examples `add_parent(Push.Success, floor_friction(box))`,
  `add_parent(Push.Success, active_skill(other_agent))`, `add_outcome(Navigate,
  LocalizationFailure)`, `replace_duration(Navigate.Success, Normal(mu, sigma))`,
  `add_interaction(JointPush(...))`, `add_state_variable(slippery(cell)::Bool)`. And:
  "Provisional changes should be versioned and validated before becoming committed model
  elements."
- Sec. 7, the component table. DBN builder: "Construct canonical nodes, parent sets, local
  conditional models, and provenance from the IR." Applicability/guard checker: "Check symbolic
  preconditions and hard constraints before execution." Patch validator: "Check type/schema
  consistency, probability semantics, trace support, and regression behavior before commit."
- Sec. 11: "Generated facts, skill descriptions, monitor rules, or model patches are provisional
  artifacts. ... The trace must record provenance and model version for every decision and
  prediction."
- Sec. 12.1: "The declared symbolic preconditions may intentionally omit non-local feasibility
  conditions such as reachability." And: "No hidden reachability or procedural feasibility
  oracle is added merely to make plans executable."
- Sec. 15.2: "Deterministic skill is a special case of the structured probabilistic IR and
  canonical DBN." "Canonical DBN parent sets match declared local dependencies and interaction
  structure."

What the document does not give, and this phase adds: a data structure for the graph, the
operations behind the seven kinds of modification that `model_patch` lists, a rule for
identifiers, a rule for when two graphs are equal, and acceptance thresholds.

### What exists (references checked for the review)

- **The DBN view** (`pomdp/dbn.py`, ADR T1 decision 5): per skill, three tuples of text. The
  precondition literals and the atoms of the outcome cases share one tuple; children are
  predicate names. No node objects, no local conditional models, no provenance.
- **Two more derived views** from T11 (`pomdp/structure.py`): `written_edges`, the written
  parents as triples, and `edge_set`, the dependencies observed on a set of states of a ground
  instance. None of the three is the graph of sec. 4.3.
- **Patches** (`pomdp/repair.py`, `OPERATIONS`): `replace_skill`, `add_parameter`,
  `remove_parameter`, `set_hidden_prior`. `replace_skill` rewrites every written field of a
  skill. A second record, `shared.versioning.ModelPatch`, is never applied and not used by
  `pomdp/`.
- **Two document forms.** The *written* form is what T9 to T11 generate and patch
  (`pomdp/generation.py`, rules F1 to F11): declarations, skill bodies and parameter names, no
  parameter value. `pomdp.generation.accept` stamps it and loads it as a `DomainIR` and a
  `ProblemIR`; the fitter then gives the values. The *canonical* form is what
  `DomainIR.canonical` writes, with values, stamps and the V1 fields.
- **The local conditional model of the IR** (`shared/skill_ir.py`): an ordered list of cases,
  first match wins, the last case unconditional. A case's condition is a conjunction of lifted
  literals and `parameter = constant` atoms. A distribution is `Deterministic` or `Bernoulli`
  over two labels. A skill with one outcome takes no case list; two or more outcomes need one.
  Because of the order, "add a parent" has no single meaning: it must say which case and what
  the new branch does.
- **The written order is part of a document.** Preconditions, effects, the atoms of a case and
  the cases are written in the order given; nothing sorts them. The order of cases changes the
  meaning. The order of atoms in a case, of preconditions and of effects does not.
- **The step rule** (`pomdp/reference.py` `step`): in a goal state, or for a call that is not
  applicable, nothing changes and every channel reports its default symbol. A channel the
  skill does not list reports its default. The observation is the observable part of the
  post-state together with the channel symbols. The compiled tables carry this rule in a no-op
  bit on each state (`pomdp/compile.py`).
- **Declared dependencies**: `SkillIR.dependencies` is a tuple of free text. It is serialized
  in the canonical form and parsed, and read by nothing. It is empty on the three frozen
  BoxPush skills (`tests/test_canonical_faithfulness.py`,
  `test_skill_dependencies_reach_the_canonical_form`) and in both thesis models. The canonical
  form always writes the key, so it cannot tell "not declared" from "declared, none".
- **A second model at run time.** Each thesis domain has a hand-written deterministic twin
  (`domains/cooperative_grid_po/model.py`, `domains/cooperative_grid_wedge_po/model.py`) with
  its own version stamp. `pomdp.services.PomdpServices` asks it which calls are allowed
  (`plan`), and delegates `ground`, `evaluate` and `predict` to it. A test holds each twin equal
  to the IR's nominal relaxation on every reachable literal state and every ground action
  (`tests/test_t5_coopgrid_po.py`, `tests/test_t7_coopgrid_wedge_po.py`,
  `TestTheTwinIsTheNominalRelaxation`). Nothing derives the twin from the IR, so a learned
  change to a precondition or to a nominal effect would leave it stale.
- **Artifacts.** Compiled tables record a `model` block (domain name and digest, problem name
  and digest) and the ordered lists of states, actions and observations. A policy file is
  written by `julia/solve_tables.jl`, which copies the tables' `model` block into it.
  `AlphaVectorPolicy.check` compares the `model` block and the three lists;
  `PomdpServices.__init__` compares states and actions only; `QmdpPolicy` records no model
  block and no observation list. `DomainIR.digest` covers the whole canonical form, parameter
  values, version and provenance included. A policy records its solver, its budget and
  `value_b0`; a policy the batch solver stopped also records its bounds (ADR T8). ADR T8
  already records one limit: two tables with equal `model` blocks are not told apart.

### Decisions that already bind this phase

- One authoritative, language-neutral typed IR; the DBN is derived from it (ADR T1; the
  supervisor's sec. 4 and 16).
- The LLM proposes and the statistics decide (`docs/thesis/HANDOFF.md`, decision 6). T12 builds
  neither a proposer nor a selection.
- The byte-identity gate of V1; default tests offline; frozen paths.
- Project owner, 2026-12-20: T12 fixes the ownership, derivation and synchronization contracts
  between the IR, the canonical DBN, the applicability checker, the symbolic twin, the
  reference evaluator, the compiled models, versions and provenance, and policies and
  artifacts. Replacing a model in a running executive is a later phase (T15).
- Project owner, 2026-12-20: known cases are regression data, never evidence of generality;
  equality of document bytes and equality of meaning are separate claims.
- T10's and T11's results, scoring, prompts and replays stay unchanged.

### The six technical points of the owner's decision 6 (running record, 2026-12-20)

| Point | Decision |
|---|---|
| Stable identity apart from the content digest | 5 |
| Dependencies: declared, written, effective, inactive; the three historical views kept | 6 |
| Model bundle and policy invalidation: compatibility, executability, validity, quality | 2 |
| Applicability and the nominal twin | 3 |
| Learning of applicability | 9 |
| QMDP and POMDP evaluation | 10 |

## Decisions

### 1. Authority

The pair (`DomainIR`, `ProblemIR`) is the only authority for what a model means. Everything
that evaluates, compiles, plans or checks reads that pair. Every other member is either
computed from it on demand or is an artifact that names the IR it was built from and is
refused when that IR is not the current one.

A model under learning is kept as three things, as in T9 to T11: its written document, its
parameter values and its stamp. `pomdp.generation.accept` and the fitter make the IR pair from
them. The written document is the authority for the text of the model: the order of its lists,
and whether an optional list is absent or empty. The IR does not keep the second
(`SkillIR.canonical` writes an optional key only when it is not empty). So the patch log and
the `structure` digest are stated on the written document. For a model that exists only as an
IR pair, as the committed fixtures do, the written document is the projection that
`tests.t9_curves.written` computes today in a test harness. T12 restates that projection in its
own module, and its result is the origin document of such a model.

The written form obeys the generation rules G1 to G3
(`pomdp.generation.generation_problems`): no parameter has a value, a prior is bounded, and
every probability names a parameter. So a change of a value never changes a written document.

The canonical graph is a pure function of the IR pair and is never stored as an input. A patch
is addressed on the graph and applied to the written document of the model. The graph is then
derived again; it is never edited in place. A result file may print a graph.

**Amendment of ADR T1, decision 5.** Its first sentence stays: the derived view is a function of
the IR and is never stored. Its three rules (the parents of a skill's outcome, its children,
its observation parents) stop being the definition of the DBN view and become the definition
of one projection of it, the written view `dbn_view`, whose code and results do not change.
The canonical graph of this ADR is the derived view the supervisor's `canonical_dbn` names.
The rule on structural support in the same decision is unchanged. On acceptance ADR T1 gets a
one-paragraph amendment that points here.

### 2. The model bundle and its synchronization rules

A **bundle** is the set of members built from one IR. T12 defines the bundle as a record and a
check. It changes no composition and no runtime path: until T15 the check is a function and
its tests.

**Five digests.** Each is the sha256 of a canonical JSON projection (sorted keys). None is
written into an existing artifact format: each is computed on demand. A bundle built by T12's
code lists them in a manifest, a new JSON file with a format tag, kept with the phase's
results. `tables.json`, `pomdp_policy.json`, the `model` block, `tables_identity` and the Julia
files stay as they are. A later phase adds a key to a projection only when the construct is
present, so stored digests do not move.

| Digest | Of | Covers | Read by |
|---|---|---|---|
| `declarations` | the IR | types, constants, predicates with their observable and fluent flags, channels and symbols, the skills' names, parameters and parameter types, the problem's objects | the call encoder; node identities |
| `nominal` | the IR | the declarations; per skill its preconditions and negative preconditions, its nominal outcome label and that outcome's effects on observable predicates, each list sorted; the problem's observable `init` and its goal | the twin; an evidence set records the `nominal` digest of the twin that allowed its calls |
| `structure` | the written document | the domain part and the problem's hidden prior, with the version and provenance stamps left out. No parameter value: the written form has none. List order is kept | case identities and the patch log: a refit changes no case identity and no lineage |
| `support` | the tables | the three ordered lists: states, actions, observations | artifact compatibility of a policy; the table binding |
| `planning` | the tables | the JSON form a solver reads (`Tables.to_json`) without the `model` block: the three lists, `T`, `Z`, `R`, `b0`, terminals and discount | validity of a policy; whether the tables are current |

`declarations` is narrower than the interface of T9 and T10 (`pomdp.generation.interface_of`),
which also fixes the problem's `init`, goal, rewards and discount. The patch validator compares
that wider interface and refuses any change of it. The existing `domain_digest` and
`problem_digest` stay recorded in every artifact.

**Members and their rules:**

| Member | Derivation | Rule |
|---|---|---|
| Canonical graph | computed from the IR | never stale; never stored |
| Reference evaluator (`pomdp.reference`) | interprets the IR | never stale; it is the semantics the graph must agree with |
| Applicability | the IR's preconditions | one meaning; any other checker is derived from it or checked equal to it |
| Symbolic twin | derived from the IR (decision 3), or hand-written | a hand-written twin is accepted only for the `nominal` digest it was checked against on every reachable literal state and ground action. That digest is pinned in T12's tests and written in the manifest; the domain packages are not changed |
| Compiled tables | `pomdp.compile.compile_tables` | current when a fresh compilation of the IR has the same `planning` digest. Today's check, the `model` block, compares names and two IR digests and is kept; it does not see the compiler's version |
| Call encoder | domain-written | depends on `declarations` only |
| Table binding | built from the tables' action and observation lists | depends on `support`; the round-trip check at construction stays |
| Belief, relaxation tables, a cached QMDP policy | built from the tables | follow the tables |
| The domain's validation examples | domain-written | the example that must be inapplicable depends on `nominal` |
| Policy | a solver's output for one set of tables | the four properties below; the manifest records the policy file's sha256 with the `planning` digest it was solved from |
| Version | `ModelVersion` | within one log a version names one `domain_digest`, and each committed entry raises the revision (ADR T1; `shared.versioning.ModelPatch` requires it). A hand-written twin's own stamp is not compared: the twin is accepted by `nominal` |

**A policy has four separate properties.** They are not one check.

1. **Artifact compatibility.** The policy's ordered lists equal the tables' lists (equal
   `support`) and the format is known. Without it the indices mean nothing. A QMDP policy has
   no observation list: its compatibility is states and actions.
2. **Executability.** The policy is compatible and returns an action for the belief and the
   allowed calls at hand. It is a property of one decision.
3. **Validity for the current model.** The policy was solved from the planning content of the
   current tables: the `planning` digest of the tables it was solved from equals the current
   tables'. A change of a probability parameter, a reward, the discount, an observation
   distribution or the initial belief changes `planning` and ends validity, with every list
   unchanged. A change that leaves the planning content alone (a stamp, a version label, a
   rewrite that keeps the meaning) keeps it: no new solve is needed.
   Today's check (`AlphaVectorPolicy.check`) compares the `model` block. It refuses more than
   the rule: a stamp-only change fails it. And it sees less: it trusts that tables with that
   block hold that content. T12 does not change it.
4. **Quality.** How good a valid policy is: the solver, its budget, the value at the initial
   belief and, where recorded, bounds; or an evaluation return. A policy that is compatible
   and not valid has no known quality on the current model until it is evaluated.

A planner that is not a solver's output for a model (a random explorer, a fixed script) makes
no validity claim and is reported as such.

Rules:

- A bundle is **consistent** when every stored member matches the current IR by its rule and
  the policy is valid.
- A consistent bundle is the default requirement. A solved policy that is compatible and not
  valid may be used only when the composition asks for it by name, and the bundle then reports
  it as `stale_policy`.
- For T15: a bundle that is not consistent is refused when the composition is built, or as a
  planner failure, as a tables mismatch is today (`PomdpServices.plan`). It is never left to
  show up as an execution discrepancy.
- No committed artifact is rewritten.
- What a change costs:

| Change | `nominal` | `structure` | `support` | `planning` | Twin | Policy compatible | Policy valid |
|---|---|---|---|---|---|---|---|
| Stamp only: a version label, a provenance source | same | same | same | same | same | yes | yes (today's check refuses it) |
| Refit: parameter values only | same | same | same | new | same | yes | no |
| Reward or discount (a change of the problem, outside the patch grammar) | same | same | same | new | same | yes | no |
| Value of a hidden prior or of an observation parameter | same | same | same | new | same | yes | no |
| A case or atom changes, the meaning changes, the lists do not | same | new | same | new | same | yes | no |
| A rewrite that keeps the meaning | same | new | same | same | same | yes | yes |
| The lists change (a new reachable state, outcome or symbol) | same or new | new | new | new | same or new | no | no |
| A precondition changes, or an effect of the nominal outcome on an observable predicate | new | new | same or new | same or new | new | by `support` | by `planning` |
| The nominal label moves to another existing outcome | new | new | same | same | new | yes | yes |

The last row holds because neither the compiler nor the reference evaluator reads the nominal
label of a skill that has outcomes; only the twin does. The rows that keep `structure` under a
change of a value hold because the written form carries no value and names every probability
(rules G1 and G3, decision 1).

Gaps of today's code, recorded and not changed in T12: `PomdpServices.__init__` checks
compatibility only; `QmdpPolicy` records no model block; and `AlphaVectorPolicy.check` refuses
a policy that is still valid after a stamp-only change. T15 decides where the bundle check
runs in a composition.

### 3. The derived deterministic twin

The twin is the deterministic, optimistic symbolic model the executive validates calls with.
T12 derives two functions from the IR, over observable literal states and ground actions:
**applicability** and the **nominal successor**. They live in `pomdp/` and import only the
standard library, `shared` and `pomdp`. T12 compares them with the hand-written twins. No
composition uses them before T15.

The projection, which is what the existing tests already assert of the hand-written twins:

- **State.** The observable part of a literal state: the true ground literals of observable
  fluent predicates. Hidden predicates, fluent or static, are dropped. Observable static
  literals are constants read from `init`.
- **Hard preconditions and applicability.** A ground action is applicable exactly when every
  positive precondition of its skill holds and no negative one does, on the observable state.
  The IR forbids a hidden predicate in a precondition (`pomdp.dbn.check_dbn`), so no hidden
  value is needed. Static preconditions are read as `pomdp.ground.Grounding` reads them.
- **Nominal outcome.** The successor of an applicable action is the effects of the skill's
  nominal outcome (`outcome_label`) on observable predicates, deletes before adds. Effects on
  hidden predicates are dropped.
- **Outcome cases are not read.** A refusal or a slip, random or certain, is an outcome of
  execution. It never becomes a precondition and never changes the prediction. A case that
  refuses with certainty in a state the twin can see still leaves the call applicable in the
  twin; the refusal arrives as typed evidence when the call is executed. This keeps the
  symbolic model deliberately optimistic.
- **Observation cases and the goal are not read.** The twin predicts no channel symbol, and
  the absorbing goal of the step rule is the tables' matter, not the twin's.
- **No oracle.** The derivation reads the IR and the observable state. It calls no backend,
  computes no reachability and reads no belief and no hidden state.
- **V1.** The BoxPush registry skills and the frozen V1 twin (`domain/`, `symbolic/`) are not
  derived and not touched. `pomdp/` receives a `DomainIR` from its caller and never imports
  `domain/`.

**What stays domain-written, and is T15's to assemble.** The two functions are not yet a
symbolic model the runtime can use. A domain still supplies:

- the function from the typed backend state to the observable literal state. Today both
  domains have only a privileged version in a test harness (`tests/t6_evaluation.py`,
  `tests/t7_evaluation.py`), which also returns the hidden literals;
- the call encoder and identity grounding;
- a verdict for every value of the call type, including calls that denote no ground action
  (an unknown agent, a spare argument). The hand-written twins reject these by shape; the IR
  holds none of it;
- planning: the candidates, the goal test and the search (`kit.bfs_plan`);
- the symbolic state type with its key. The hand-written state holds one place per agent and
  cannot represent every nominal successor of a patched model (a model whose move lacks the
  delete, for example). A twin that follows a patched IR needs the literal set as its state;
- the typed predicted state that `predict` hands to the monitor.

The adapter that makes these a `kit` symbolic model belongs in the domain's `__init__.py`, the
only module that may import both `pomdp` and `kit`. T12 writes no adapter.

### 4. The canonical graph

**Supported subset.** Every `DomainIR` that `shared/skill_ir.py` loads is mapped. Each field
of the IR is either mapped to the graph or listed by the builder as carried and not mapped;
nothing is dropped without being listed. Carried and not mapped: `cost` and the problem's
rewards and discount (the graph has no reward node), and the V1 text fields `observations`,
`predicted_world_effects` and `dependencies`.

- Declared-domain skills: positive and negative preconditions, named outcomes with effects or
  plain effects, the outcome decision list, one observation decision list per channel,
  `Deterministic` and `Bernoulli` distributions, named parameters; the problem's hidden prior
  and goal.
- Registry (V1) skills: the lifted fragment only, with one outcome, the nominal prediction of
  the optimistic model. The graph says nothing about how often the backend refuses. No ground
  view exists for a registry domain (`Grounding` refuses it).

**Level.** The graph is lifted and has one fragment per skill, plus one for the problem. One
fragment per skill call is the project's reading of "event-indexed" for sequential execution,
where the only event is the end of one call. The supervisor's events are execution events
(sec. 4.3, 5); T18 revisits the index. The ground two-slice graph of an instance is derived
with `pomdp.ground.Grounding`.

**Nodes.** A node has a scope (a skill, or the problem), a kind and a qualifier:

| Kind | One per | Parents | Local model |
|---|---|---|---|
| `state` | lifted literal pattern read by the skill, at the slice it is read on | none in the fragment | none |
| `command` | skill | none | the skill's bound parameters |
| `applicable` | skill | the precondition patterns, `command` | a conjunction of signed literals |
| `executed` | skill | `applicable`, the problem's goal literals | applicable and not in a goal state: the step rule |
| `outcome` | skill | the atoms of its outcome cases, `command`, `executed` | the outcome decision list; the constant nominal label for a skill with one outcome or none |
| `next` | skill and predicate it writes | `outcome`, `executed`, `command`, the predicate's previous value | per outcome label, the delete patterns and then the add patterns on that predicate; a literal no pattern matches persists, and everything persists when not executed |
| `observation` | skill and declared channel | the atoms of its cases on the next slice, `command`, `executed` | the channel's decision list; the default symbol when the skill lists no case for the channel, and when not executed |
| `visible` | problem | the observable fluent literals of the next slice | a copy: the observation carries the observable part of the post-state |
| `prior` | hidden literal of the problem | none | its Bernoulli or constant |

One `next` node per predicate, not per effect pattern: two patterns on one predicate can match
the same ground literal (the move pattern, a wildcard delete and an add), and their order is
one local model.

**Local conditional model of a decision list.** The ordered cases as written. Each case has a
logical identity (decision 5), its written atoms, its distribution (labels and a parameter name
or a constant), and a derived **context**: its own condition together with the negation of
every earlier case.

**Activity of a case.** Decided in two steps. First over the node's own atoms, each distinct
lifted literal taken as a free truth value and each parameter as equal to at most one constant:

- **contradictory**: the case's own atoms cannot hold together;
- **shadowed**: its own atoms can hold and its context cannot, because the earlier cases cover
  it, one alone or several together (a case on `p`, a case on `not p`, then any third case).

Then on an instance and a set of states:

- **unreached on the instance**: the context can hold over the atoms, and no state and action
  of the set selects the case. This includes bindings under which two written patterns are
  the same ground literal;
- **active**: some state and action select it.

The first-match order is part of the model. The graph never reorders cases.

**When two graphs are equal.** Three separate statements, never mixed:

- *same document*: equal canonical JSON of the written documents (decision 7, "bytes");
- *same structure up to free order*: node by node, equal content digests (decision 5), which
  ignore the order of atoms, preconditions and effects and keep the order of cases;
- *same meaning on an instance*: equal joint distribution of next state and observation for
  every reachable state and ground action, for equal parameter values.

**Extension points.** The kinds above are a closed set in T12: an unknown kind is refused by
name. A later phase extends the set. Where it would attach, in prose only:

- a duration: a new node kind, a child of `outcome` and of the context it depends on, with a
  local model for a continuous distribution;
- an active skill: a new kind of `state` node at the current slice, a parent of `outcome`
  (the supervisor's `add_parent(Push.Success, active_skill(other_agent))`);
- an interaction fragment: a new scope beside the skill and the problem, with its own
  `outcome` node whose children are `next` nodes of several agents.

No code, type or test for these is written in T12.

### 5. Identity is not content

An element of the graph has a **logical identity** and a **content digest**. They are
different things. A change to an element keeps its identity and its history; its digest
changes.

**Node identity** is `scope/kind/qualifier`, built from declared names: `Goto/applicable`,
`Goto/outcome`, `Goto/next/at`, `Inspect/observation/indicator`, `problem/prior/jammed(door)`.
The declarations are fixed in T12, so no operation changes a node's identity.

**Named and atomic elements.** An outcome is identified by its label and a parameter by its
name. A precondition, an effect and an atom are single signed literals: each is identified by
its content inside its node, outcome or case. An origin document may hold the same literal
twice in one list (the IR allows it); the second occurrence is then identified by its content
and its occurrence number, and the builder reports it. An operation that would create a
duplicate is refused: this is a rule of T12's validator, on top of the existing checks.

**Cases are compound, so they get a logical identity.**

- *Lineage.* An id is read inside one lineage: an origin document, named by its `structure`
  digest, and the log of entries applied to it. Ids of two different origin documents are not
  comparable.
- *Origin rule.* The cases of an origin document get the ids `<node id>#<k>`, with `k` the
  position in the written list, from 0. Every existing artifact is an origin document, and no
  artifact needs to change.
- *Entry id.* The log's head starts as the origin's `structure` digest. The id of a patch is
  the sha256 of the head it is applied to and the canonical JSON of **its operations only**.
  The stamp, the status, the validation numbers and the id map are stored beside the
  operations and are not hashed. A committed patch becomes the new head.
- *References inside one patch.* An operation names an existing case by its id. It names a
  case created earlier in the same patch by a local reference, `new:<i>`, the case created by
  operation `i`. So the hashed operations never contain the id being computed.
- *Created case.* The case created by operation `i` of a patch has the id `<entry id>.<i>`.
  The id map (kept, created, retired) is computed by replaying the operations; a stored copy
  is checked against the replay.
- *Provisional patches.* A patch has its id as soon as it is stated against a head, before any
  decision. `apply` returns the id map with those ids. If the patch is rolled back, it does
  not enter the log. The same operations stated again at the same head are the same proposal
  and get the same id; the run's record keeps the attempts apart. If another patch is
  committed first, the head differs and the same operations get another id.
- *Refits* are recorded in the log with their stamp and the head they were made at. They do
  not move the head.

| Event | Identity | History |
|---|---|---|
| Local change (an atom added or removed, the distribution set, the case moved) | kept | one entry added |
| Split of case `c` on an atom | `c` keeps its id and stays the general case; the new, narrower case gets a new id | the new case records `split_from: c` |
| Merge of `drop` into `keep` | `keep` keeps its id; `drop` is retired | `drop` records `merged_into: keep` and keeps its history in the log |
| Deletion | the id is retired | the log keeps a tombstone with the content and the id of the case that followed it |
| Restoration (the inverse of a logged deletion or merge) | the same id returns | the history continues |
| A new case equal in content to a deleted one, not a restoration | a new id | new history |
| Two cases of one node with equal content | two ids | the later one is `shadowed` and marked `duplicate_of` |
| Two cases equal in meaning on the instance, written differently | two ids | reported `equivalent_on_instance` |

**Content digest.** The sha256 of a case's canonical content with its atoms sorted. It answers
"is this the same content", never "is this the same element".

**Serialization.** The document carries no ids. The patch log is canonical JSON with a format
tag: the origin's `structure` digest, then the entries in order. A document with its log gives
the same ids on every machine. A document alone gives origin ids: its history is lost, its
meaning is not.

**Positions.** `pomdp.fit.Site` addresses a case by its index and stays the fitter's address.
The graph gives both directions between a case id and a site for a given document.

Rejected: an optional `id` key inside the IR. A repaired model would then differ in bytes and
in digest from a model of equal content, and the stored documents of T10 and T11 could not be
reproduced.

### 6. Dependencies: declared, written, effective, inactive

For a node and a lifted atom, four separate statements. The sign of a literal is not part of
the dependency.

- **Declared.** The skill declares its dependencies and one of them covers the atom's pattern.
  Three values at the skill's level: not declared at all, declared and covered, declared and
  not covered.
- **Written.** The atom occurs in the node's local model as written: as a precondition, or in
  any case of the decision list, whatever that case's activity.
- **Effective.** A property of the local model alone, with no instance: there are two
  assignments of truth values to the node's atoms that the atoms allow, that differ in this
  atom only, and that give different results (another truth value of the conjunction, or
  another selected distribution, compared by its form and parameter name).
- **Inactive.** Written and not effective, with a reason: every case that tests it is
  `contradictory`; every case that tests it is `shadowed`; or the test is `redundant` (both
  sides lead to the same distribution).

A written dependency stays in the written view whatever the activity of its case. Inactivity is
a label on it. It never removes it.

**The three historical views keep their meaning and their code.** `pomdp/dbn.py` and
`pomdp/structure.py` are not changed.

| View | Relation to the graph |
|---|---|
| `dbn_view(domain)` | reproduced exactly as a projection: per skill, the written parents of `applicable` and of `outcome` in one tuple, in the written order; the predicate names of the `next` nodes; the written parents of each `observation` node. Inactive ones included |
| `written_edges(domain)` | reproduced exactly: the same written parents as triples, the sign dropped |
| `edge_set(domain, problem, states, actions)` | not reproduced: it is a different kind of statement, the dependence **observed on a set of states**. Its parents are the literals of the minimal difference sets between states where a target's value differs (ADR T11, decision 1). For `applicable` and `change:<literal>` the states are pre-states; for `obs:<channel>` the state is read as the post-state. It names literals that vary only together (an agent is in exactly one place) as parents together |

The edge view and the graph are tied by one checkable statement. The parents the graph lists
for a target are: for `applicable`, the groundings of the precondition patterns; for
`change:<literal>`, those, the groundings of the outcome node's atoms, and the literal's own
previous value; for `obs:<channel>`, the groundings of the channel's case atoms. The goal
literals, which are parents of `executed`, are not in these lists: the targets of the edge view
do not apply the goal rule. **Every minimal difference set of a target must contain at least
one listed parent.**

What the statement shows and what it does not. It fails when two states differ in a target's
value and in no listed parent, so it catches a list that cannot explain the target. It does
not show that each listed parent is needed. In a read-only run of 2026-12-21 (the second
independent review's script, run again by the main session; not a committed result) the
statement held on every difference set of the two true models (2,032 sets on the jam model,
2,395 on the wedge model) and of four injected models. In the same run a list with one written
atom left out was still accepted for 10 of 48 pairs of a ground action and an atom on the true
wedge model, for example the negative precondition `open(door)` of `Inspect`: on the reachable
states that literal never differs without a listed one differing too. That every written atom
is in the graph is item 2's equality, and that the graph's meaning is right is item 5's.

When the statement holds, every edge of the edge view is of one of three kinds: `written` (a
grounding of a written atom), `implicit` (the literal's own previous value), or `confounded`
(it stands in a minimal set only beside a listed parent). The counts per kind are reported.
They are not a second threshold.

**Declaring dependencies.** The existing field `dependencies` is free text, belongs to the
canonical form only and is empty everywhere; it is left exactly as it is and given no new
meaning. The proposal is one new optional field on a declared skill, `depends_on`: a list of
lifted predicate patterns over the skill's parameters, constants and the wildcard, as in the
supervisor's example (`robot_position`, `terrain(target)`), held as the IR's existing
predicate type. Absent means not declared; present, even empty, means declared.

- The default is absent (`None`). The canonical form writes the key only when it is present
  (ADR T1, decision 6), so every existing digest and artifact is unchanged.
- A registry (V1) skill may not carry it, tested as "is present" and not as "is non-empty",
  and a registry canonical form that carries the key is refused.
- Tests on `parameter = constant` are on the command and need no declaration.
- `pomdp.generation.check_document` with an interface refuses any skill key outside its fixed
  list, and that module is not changed. T12's validator therefore runs that check with rules
  only, and compares the interface itself (decision 7).

This is an in-place extension of `shared/skill_ir.py` and needs the owner's scope line. The
owner's criterion that "not declared" and "declared, none" be told apart cannot be met without
such a field. If the owner declines it, everything that reads a declaration goes with it: in
gate item 11a the label `declared`, the clause on "not declared" against "declared, none" and
the mismatch report; the operations `declare_dependency` and `undeclare_dependency`; the
refusal class "a state atom outside a declared `depends_on`"; and the check of sec. 15.2
below. The owner's criterion and that requirement of the supervisor's text are then recorded
as not met.

Checks: a skill that declares its dependencies and writes a state atom no declared pattern
covers is invalid; a declared pattern that covers no written atom is reported. This is the
test of sec. 15.2.

### 7. The patch grammar

A patch is an ordered list of typed operations with a stamp. It applies to the **written
document**, the form T9 to T11 patch. An operation is addressed by node id and, for a case, by
case id or local reference (decision 5).

**Bytes.** "The same bytes" means equal canonical JSON of the written document: sorted keys, no
spaces (`pomdp.generation.canonical_key`). The order of the keys of an object is not part of
it. The order of every list is. The stored `document_sha256` of T11 are taken over JSON with
sorted keys and the default separators (`tests/t11_runs.py` `sha`): another text, the same
equality.

**Positions and keys.** Every operation that inserts into a written list (an atom, a
precondition, an effect, a case, an outcome, a parameter, a declared dependency) takes an
optional position `at`; without it the element goes to the end. The inverse of a removal
records the position the element had.

An absent optional key and an empty list are different bytes, so they get different
operations. A removal that empties a list leaves the empty list, unless the operation carries
`drop_keys`: the emptied optional keys it also removes (the list's own key, and the enclosing
entry when that becomes empty too). `drop_keys` is valid only for keys the removal empties. An
insertion into an absent optional list creates the key, and `apply` gives its inverse the
matching `drop_keys`. A decision list may not be empty (the existing rules refuse it), so the
removal of a channel's only case must carry `drop_keys`. With this an inverse restores the
bytes.

On a decision list (`outcome`, or `observation` of a channel):

| Operation | Does | Inverse |
|---|---|---|
| `split_case(node, case, atom, distribution)` | inserts directly before `case` a new case with `case`'s atoms and then `atom`, with the given distribution. Only states that selected `case` are affected | `merge_cases(case, new)` |
| `merge_cases(node, keep, drop)` | deletes `drop`, recording the merge. Valid only when `drop` stands directly before `keep` and `keep`'s atoms are among `drop`'s, so every state of `drop` falls to `keep` | `restore_case` |
| `narrow_case(node, case, atom, at)` | adds one atom to `case`; states that no longer match fall to later cases | `widen_case` |
| `widen_case(node, case, atom)` | removes one atom | `narrow_case` at the old position |
| `set_distribution(node, case, distribution)` | replaces the distribution with one declared label, or with two declared labels and a declared parameter. Rule G3 allows no probability constant. It creates no parameter | `set_distribution` with the old one |
| `add_case(node, at, atoms, distribution)` | inserts a case | `remove_case` |
| `remove_case(node, case)` | deletes a case; its states fall to whichever later case matches | `restore_case` |
| `restore_case(node, id)` | puts back a case retired in this lineage, with its logged content and id, directly before the case that followed it when it was removed (at the end when it was the last). Refused when the id is not retired or when that following case is itself retired | `remove_case`, or `merge_cases` |
| `move_case(node, case, at)` | changes the order, which can change the meaning | `move_case` back |

On a skill:

| Operation | Does | Inverse |
|---|---|---|
| `add_precondition(skill, sign, literal, at)` | adds a hard precondition | `remove_precondition` |
| `remove_precondition(skill, sign, literal)` | removes one | `add_precondition` at the old position |
| `add_outcome(skill, label, effects, at)` | declares a named outcome | `remove_outcome` |
| `remove_outcome(skill, label)` | removes one; valid only when no case names the label and it is not the nominal one | `add_outcome` at the old position |
| `add_effect(skill, outcome, sign, literal, at)` | adds an effect to a named outcome, or to the plain effect list of a skill without outcomes, addressed by the nominal label | `remove_effect` |
| `remove_effect(skill, outcome, sign, literal)` | removes one | `add_effect` at the old position |
| `set_nominal_outcome(skill, label)` | moves the nominal label to an existing outcome | `set_nominal_outcome` with the old label |

On the model: `add_parameter(name, prior, at)` and `remove_parameter(name)`, each the other's
inverse; `set_hidden_prior`, its own inverse with the old value; `declare_dependency` and
`undeclare_dependency` if decision 6's field is accepted.

Because the IR asks for a case list exactly when a skill has two or more outcomes, a patch
that takes a skill from one outcome to two holds both operations: the `add_outcome` and the
`add_case` of the unconditional case. Only the final document must be valid.

`replace_skill` stays valid for the stored T10 and T11 answers. A decomposer rewrites a
`replace_skill` as a sequence of the operations above when one exists with the same bytes.

**The seven kinds of sec. 3's `model_patch`, and where each stands:**

| Kind | In T12 |
|---|---|
| parent change | the families below |
| outcome addition | `add_outcome`, with the limit that one case holds at most two labels |
| distribution/parameter change | `set_distribution`, `add_parameter`, `remove_parameter`, `set_hidden_prior` |
| observation change | the decision-list operations on an `observation` node |
| constraint change | `add_precondition`, `remove_precondition`. The IR has no other constraint; the "hard constraints" of sec. 7 have no representation |
| object/relation addition | not in T12: the declarations are fixed (T16) |
| interaction addition | not in T12: no representation (T19) |

**The supervisor's `add_parent(node, literal)` is a family, not one edit**: every `split_case`
and `narrow_case` on the node, and `add_precondition` on an `applicable` node, that makes the
literal a written parent. A learner enumerates the family. A proposer must name one member, so
its hypothesis says what the conditional model becomes. `remove_parent` is the family that
removes the last written occurrence. `replace_duration`, `add_interaction` and
`add_state_variable` have no home in the IR and are not operations of T12; an unknown
operation name is refused by name.

**Every operation declares**, and `apply` returns: the new document; the inverse patch; the id
map; the written parents added and removed; the change in the number of free parameters and in
written size (cases, atoms, effects); and which of `nominal` and `structure` it changes. The
last ties a patch to the bundle: it says which members go stale before anything is compiled.

**Validation and atomicity.** A patch is applied to a copy. Each operation must find its
address in the intermediate document. The final document must pass, in this order:

1. `pomdp.generation.check_document` with rules only. Its interface step is not used, because
   it refuses any skill key outside its fixed list;
2. `pomdp.generation.generation_problems`, the rules G1 to G3;
3. T12's own rules on the document: the interface parts are equal to the head document's
   (the keys `pomdp.generation.interface_of` fixes: the declarations, the skills' names,
   parameters and parameter types, and the problem's name, domain, objects, `init`, goal,
   rewards and discount), and no operation creates a duplicate;
4. `pomdp.generation.accept`, which loads through `shared.skill_ir` and runs `check_dbn`;
5. on the loaded pair, T12's check of the declared dependencies.

If anything fails, the document, the version and the log are unchanged.

**Refusals are typed.** Classes: a missing address; a wrong type, arity or variable binding in
an atom; an unknown predicate, label, parameter, channel or symbol; a wildcard where the IR
forbids it; a hidden predicate in a precondition; an effect on a static predicate; a literal
both added and deleted; a duplicate precondition, effect or atom; a state atom outside a
declared `depends_on`; a list whose last case is conditional; a `merge_cases` whose condition
does not hold; a `restore_case` of an id that is not retired; an unknown operation name; any
change of the interface.

**Inactive results.** An operation whose result contains a contradictory, shadowed or unreached
case is valid IR. T12 applies it and reports the activity. Whether a learner may propose such a
result is T13's rule, and the stored LLM answers may contain such cases.

**The 13 known repairs, read before this ADR was fixed.** A read-only comparison of each
injected document (`tests.t11_runs.injection_document`, whose sha256 are in
`docs/thesis/results/t11/injections.json`) with its true document, made on 2026-12-20 and
repeated by two independent reviewers, gives one element-level change per repair (two for W4
and W9):

| Repair | The stored inverse patch | In the new operations |
|---|---|---|
| J1, W1, W2, W5 | `replace_skill` | `split_case` of the default case of an observation node on one literal |
| J2 | `replace_skill` | `split_case` of the default case of an outcome node on one literal |
| W3 | `replace_skill` | `add_case` at position 0 of an outcome node, a case of four atoms |
| W4 | `replace_skill` | two `narrow_case`, the atom at the end of each of two refusal cases |
| P1, P2 | `replace_skill` | `add_precondition`, positive and negative |
| W6, W7 | `replace_skill` | `add_effect` at position 0 of the nominal outcome |
| W8 | `set_hidden_prior` | `set_hidden_prior`, the same operation |
| W9 | `add_parameter`, `replace_skill` | `add_parameter`, then `split_case` of the default case of an outcome node |

Applying the stored inverse patch gives the true document, in the bytes defined above, for
twelve of the thirteen. For W9 it gives a document that differs from the true one in the order
of the parameter list only: the existing `add_parameter` appends, and the true document has
the parameter in the third place. W9's result has the true model's compiled tables and edges.
So it is equal in meaning and not in bytes, and gate item 14 is worded accordingly.

### 8. Provenance

- An element's provenance is the stamp of its origin document and the ordered entries of the
  patch log that touched it.
- A patch's stamp records its version, its source (which proposer, with the prompt hash for an
  LLM), its status (provisional, committed, rolled back), a reference to the evidence, and the
  validation numbers when a rule decided. The "learned/generated status" and the "validation
  state" of sec. 4.1 are read from it. The stamp is not part of the entry's id.
- A provisional patch that is rolled back does not enter the model's log. It is kept in the
  run's record, as T10 keeps its rounds. The committed model and its provenance show no trace
  of it.
- An inverse patch that is committed later is a new log entry. Elements it restores get their
  ids and their history back.
- An operation changes the provenance of the element it addresses and of no other.
- An adapter produces a `shared.versioning.ModelPatch` record (target, rationale, versions)
  from a committed entry. That class is not changed, and T12 adds nothing to the trace schema.

### 9. Learning of applicability: what T12 provides and what it leaves to T13

T12 learns nothing. It fixes the representation so that the question can be put correctly.

**Two different structures can describe a call that does not go through**, and the graph keeps
them apart:

- a hard precondition: a parent of the `applicable` node. The twin refuses the call, and the
  executive never sends it;
- an outcome case that refuses: a parent of the `outcome` node. The twin allows the call, the
  backend decides, and the refusal is typed evidence.

An operation says which of the two it changes. Five operations declare a change of the
`nominal` digest: `add_precondition`, `remove_precondition`, `set_nominal_outcome`, and
`add_effect` or `remove_effect` on the nominal outcome for an observable predicate (the known
repairs W6 and W7 are of this kind). They change what the executive validates or predicts, and
they make the twin stale.

**What each kind of record can show:**

| Record | Exists today | Shows |
|---|---|---|
| A call that was executed and that a candidate model calls inapplicable | yes, in the learning records | a precondition wrongly present in the candidate |
| A call executed and refused by the backend before any transition | in the trace, with a typed failure class; in the stored exploration data only for calls the true twin allows | a refusal in that state: certain or random is told by repetition in the same context |
| A call the twin rejected | in the trace (`runtime/loop.py`, the `SymbolicallyInapplicable` branch); dropped by the recorder `tests/t8_data.py` `record` | nothing about the environment, since nothing was tried; it shows what the explorer left out |
| A state and call never attempted | no record | nothing: the evidence does not cover it |

**What T13's ADR must do**, as the owner decided: keep five situations apart (the exploration
did not reach the states; a rejected attempt was not recorded; a random failure; a hard
applicability constraint; two explanations the data cannot tell apart) and state its conclusion
per evidence set and per exploration policy. On the stored data, where the explorer chose only
among calls the true twin allows, a precondition and a certain refusal case in the same context
predict the same executed records; that is an indistinguishable pair on those data, not a
property of preconditions.

**What stays open for T13 and the owner:** whether a learner may propose `add_precondition` at
all, given that the symbolic model is kept optimistic and is not strengthened after execution
failures; and whether a controlled exploration is run with a twin no stronger than the
committed one. T12 decides neither.

### 10. Planning: QMDP for integration tests, the POMDP solver for evaluation

T12 reports no return and solves nothing for an evaluation.

- Where a T12 test needs a policy for a patched model, it computes a QMDP policy in pure Python
  (`pomdp/qmdp.py`). This is an integration check of the bundle rules. The alpha-vector
  policies it reads are the committed ones.
- `QmdpPolicy` records no model block. The bundle's manifest records the `planning` digest of
  the tables it was computed from; the class is not changed.
- The four properties of decision 2 apply to both kinds of policy. Under quality, QMDP is
  recorded as an approximation that assumes the state becomes known after one step.
- For the research evaluation of a revised model, in T13 where a return is reported and in
  T15, the solver is the existing one: NativeSARSOP through the opt-in Julia bridge, with the
  policies committed and replayed offline. A QMDP number is never reported as the POMDP result.

### 11. Gate G-C

Proposed thresholds. They are fixed when the owner accepts this ADR, before any code. Equality
of bytes and equality of meaning are separate items.

**Kinds of test data**, written per item so that no known case is read as evidence of
generality:

- `fixtures`: the committed models: the two door models and BoxPush V1. Known. BoxPush V1 is
  a registry domain with no ground view, so it enters items 1 and 2 only.
- `stored`: the stored models and answers of T9 to T11. Known; regression.
- `built`: small examples written for the test.
- `generated`: produced by rule or by a seeded random choice. In T12 these are operations and
  sequences of operations on the fixtures, and the models they produce. No random generator of
  whole models is built unless the owner asks (decision 6 of the owner's list below).

**An equality counts only when its two sides do not call each other.** No module of a new side
imports the module of its old side. `pomdp/__init__` loads every module, so the rule is on
the names a module imports itself; gate item 15 checks it. The tests call both sides.
`pomdp.ground.Grounding` is shared by both sides: the equalities test the evaluation, not the
grounding.

| Item | New side | Old side |
|---|---|---|
| 2 | projections of the graph the new builder makes | `pomdp.dbn.dbn_view`, `pomdp.structure.written_edges` |
| 3 | the graph selects a case by its context (its condition and the negation of the earlier cases) | `ReferenceModel.first_case`, which takes the first match |
| 5 | the joint distribution of next state and observation, computed by evaluating the graph's nodes | `ReferenceModel.step`; the tables of `compile_tables` |
| 11b | the parents the graph lists for a target | the minimal difference sets computed from `ReferenceModel` values as `pomdp.structure.edge_set` computes them |
| 13 | the derived applicability and nominal successor | the hand-written twins, and on patched models `ReferenceModel.applicable` and `apply` with the nominal label, projected to the observable literals |
| 14 | the new operations | the stored inverse patches through `pomdp.repair.apply_patch` |

| # | Item | Data | Threshold |
|---|---|---|---|
| 1 | Mapping: every model is mapped; each IR field is mapped or listed as carried and not mapped; for a registry domain the lifted fragment only | fixtures, generated | all |
| 2 | The graph exposes nodes, parent sets, children, local models and provenance, and reproduces `dbn_view` and `written_edges` exactly | fixtures; every stored model that loads through `accept` | equality |
| 3 | First match: the case the graph selects by context is the case the reference evaluator selects, on every reachable state and ground action | fixtures, generated | all |
| 4 | Activity: contradictory, shadowed (by one earlier case and by several together) and unreached cases are found; their written dependencies stay in the written view and carry the inactive label with its reason | built | all |
| 5 | Meaning: the joint distribution of next state and observation read from the graph equals the reference evaluator's exactly, on every reachable state and ground action; and the compiled tables of the same model equal it, compared as the existing T4 test compares tables with the reference evaluator | fixtures, generated | all |
| 6 | Identity: node ids and origin ids do not depend on key order or on unrelated elements; a created id depends on the head and the operations of its patch and on nothing else; each row of decision 5's table holds; a document with its log gives the same ids after a round trip through JSON; a provisional patch has the same id before and after its commit; two different sequences of patches that reach equal content have different heads | generated | all |
| 7 | Patches: every single valid operation on each fixture, by rule, and seeded random sequences, with the standard library only. For each: the result is a valid model; the inverse restores the bytes, the graph and the ids; the written parents change as declared; the bytes change at the addressed element only; the digests change as declared | generated | all |
| 8 | Refusals: every class of decision 7 has cases; each is refused with its typed reason and changes nothing | built, generated | every class |
| 9 | Atomicity: a failing operation at any position leaves document, version and log unchanged | generated | all |
| 10 | Provenance: an operation changes its element's provenance only; a rolled-back patch leaves no trace in the committed model | generated | all |
| 11a | Dependency labels: written, effective and inactive are told apart with their reasons. With the field of decision 6: declared is a fourth label, "not declared" differs from "declared, none", and a mismatch between declared and written is reported | built | all |
| 11b | Parent lists against the edge view: every minimal difference set of every target contains a parent the graph lists | fixtures, generated | all sets |
| 12 | Bundle: a bundle with one stale member is refused; the four policy properties are reported separately (a refit keeps compatibility and ends validity; a stamp-only change and a rewrite that keeps the meaning keep validity); no committed artifact changes | built, generated | all |
| 13 | Derived twin: equal to each hand-written twin on every reachable literal state and ground action; on a patched model equal to the reference evaluator's applicability and nominal successor, with the hand-written twin reported stale; it reads no hidden literal | fixtures, generated | all |
| 14 | Known repairs: each of the 13 inverse patches is written in the new operations and gives the same bytes as the stored inverse patch gives | stored | all 13 |
| 15 | Imports: the new modules import only the standard library, `shared` and `pomdp`, no LLM library, and no new side imports its old side | standing | pass |
| 16 | `/thesis-gates`; every T5 to T11 artifact and result file unchanged; V1 byte-identical; no change to an existing file under `runtime/`, `kit/`, `app/`, `maaos/`, `domain/`, `symbolic/`, `nl/`, `domains/` or `julia/` | standing | pass |

Reported, not gated: the share of the stored LLM rounds of T10 and T11 that the decomposer
rewrites into the new operations, the operations per round, and the rest by reason; for item
11b, the number of edges of each kind; for item 14, which results equal the true document in
bytes (twelve are expected, and W9 when its `add_parameter` is given a position); and the time
the generated tests add to the default suite.

Forecast, stated before any code. Not known: items 5 and 7. Expected to pass on a read-only
run already made: item 11b on six known models (decision 6) and item 14 (decision 7).
Expected to pass because the existing twin tests assert the same: item 13's first clause. The
other items are expected to pass.

If an item fails, the phase stops and reports to the owner. A threshold is not moved after the
code is seen.

### 12. What T12 does not do

- No statistical score, no search, no learner (T13).
- No LLM call and no prompt version (T14).
- No model replacement in a running executive, no new runtime seam, no adapter that makes the
  derived twin a symbolic model of a composition (T15).
- No operation for a third outcome inside one case, for a new state variable, a duration or an
  interaction: each needs an IR extension (T16, T18, T19).
- No change to an existing file under `pomdp/` except the exports of `pomdp/__init__.py`. No
  change to `shared/` except, if accepted, the field of decision 6 in `shared/skill_ir.py`.
  No change to `runtime/`, `kit/`, `app/`, `maaos/`, `domain/`, `symbolic/`, `nl/`, any
  package under `domains/`, or `julia/`.

## Scope lines (proposed text, applied when the owner accepts this ADR)

`.claude/rules/v1-scope.md`, "Thesis exception":

- (a), if decision 6's field is accepted: add "and, project owner, <date>, ADR
  `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`: the optional `depends_on` of a declared
  skill, written only when present".
- (b), in the `pomdp/` list: add "and, project owner, <date>, ADR
  `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`: the canonical graph with its local models,
  identities and dependency labels, the typed graph patches with their inverses and log, and the
  model bundle with its digests and the derivation of the twin's applicability and nominal
  successor, with no LLM library and no import of `kit`, `runtime`, `app` or a domain package".

`CLAUDE.md`, "Thesis work": one paragraph naming the modules, as for T9 to T11.

## Implementation, after acceptance

Working mode of T8 to T11: each subtask goes from a written brief to the implementer agent,
then to the main session's review and an independent review, then `/thesis-gates`, then a
commit with the suite pin.

| Subtask | Content |
|---|---|
| S1 | The graph: nodes, local models, contexts and activity, its own evaluation, the dependency labels, the two written views reproduced (`pomdp/graph.py`, new; `pomdp/dbn.py` unchanged) |
| S2 | The projection of a model to its written document, identities, the patch log, the operations with positions, inverses and declarations, refusals, atomicity, the decomposer (`pomdp/patch.py`, new) |
| S3 | The five digests, the bundle check and manifest, the derived applicability and nominal successor (`pomdp/bundle.py`, new) |
| S4 | The tests of the gate, the 13 known repairs, the decomposer's report (`tests/test_t12_*.py`, `tests/t12_corpus.py`, `docs/thesis/results/t12/`) |
| S5 | The record: results, deviations, debt |

Reused by the new modules: `pomdp.ground.Grounding`, `pomdp.fit.Site`, `pomdp.generation`
(`check_document`, `generation_problems`, `accept`, `canonical_key`, `interface_of`),
`pomdp.qmdp`, `DomainIR.from_canonical`. The bundle check calls
`pomdp.compile.compile_tables` to decide whether stored tables are current; that is not a
side of an equality.

Old sides, called by the tests and never imported by the module they are compared with:
`pomdp.reference` (not imported by the graph module or by the module of the derived twin),
`pomdp.compile` (not imported by the graph module), `pomdp.structure` as a whole and
`pomdp.dbn` (not imported by the graph module), `pomdp.repair` (not imported by the patch
module).

Test data: the two twin tests, `tests.t11_runs` (injected documents and inverse patches),
`tests.t10_repair` (the store readers), and `tests.t9_curves.written`, whose projection T12
restates in its own module.

## Decisions the owner takes when accepting this ADR

1. The field `depends_on` in `shared/skill_ir.py` (decision 6). Without it everything that
   reads a declaration is struck (the list is in decision 6), and the owner's criterion and
   the check of sec. 15.2 are recorded as not met. A third way, reading the existing
   `dependencies` text as patterns when it is not empty, needs no new key and cannot express
   "declared, none".
2. The module names (`pomdp/graph.py`, `pomdp/patch.py`, `pomdp/bundle.py`) and the scope
   lines.
3. Gate G-C's items and thresholds as written, or changed.
4. That a stale solved policy is refused by default and usable only by name (decision 2).
5. That an operation may produce an inactive case, reported and not refused (decision 7).
6. Whether the generated data stay operations on the fixtures, as proposed, or a seeded
   generator of small whole models is added to the test harness.
7. Whether the identity rules beyond "a change keeps the id" (restoration, `merged_into`,
   `duplicate_of`, `equivalent_on_instance`) are all kept. They answer the owner's point on
   identity; no phase before T13 reads them.

## Consequences

- One graph replaces three partial views as the reference. Two of them stay as checked
  projections of it, and the third, the edge view, stays as a separate statement tied to it
  by one check.
- A repair can be stated, validated, undone and attributed at the grain the supervisor's
  examples use. A statistical learner (T13) has a finite, typed space to search.
- Every artifact has a stated dependency on the IR. A learned change names what it makes stale
  before anything runs on it.
- The cost is three new modules and a large test set before any learning result. T12 produces
  no number about learning.

## Risks and limits

- Case identity lives in the patch log. A model passed around without its log keeps its
  meaning and loses its history.
- The first step of the activity check, and the definition of an effective dependency, treat
  distinct lifted literals as independent. A case that no binding can reach for a reason that
  step does not see is found only on an instance.
- The generated data are operations on the committed fixtures. They show generality over
  operations and states of those models, not over domains.
- Gate item 11b shows that the graph's parent lists cover every observed difference. It does
  not show that each listed parent is needed (decision 6).
- The derived twin of T12 is two functions. What a composition still needs from a domain is
  listed in decision 3 and is not built.
- The digests of decision 2 add no check to a running composition in T12, and the compiler's
  version is in none of them.
- The time the generated tests add to the default suite is not estimated. If it is large, the
  full enumeration becomes an opt-in re-check, as in T10 and T11, and the default suite runs a
  seeded part; the split is stated in the S4 brief before the tests are written.

## Review

Three independent reads were made of the first full draft of this ADR, on 2026-12-20: a design
read against the supervisor's text and the code, an architecture read of decisions 2 and 3
against the V1 invariants and the R0-R6 architecture, and an audit of every number. A second
design read was made of the rewritten text on 2026-12-21. The changes made after that second
read were checked by the main session only. The findings of all four and what was changed are
in the running record's entry for this step
(`docs/thesis/THESIS_IMPLEMENTATION.md`, "Step 0 of the model-learning programme").
