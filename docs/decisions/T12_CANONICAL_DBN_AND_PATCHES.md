# ADR-T12 — Canonical DBN, typed graph patches, and the model bundle

- Status: Accepted by the project owner on 2026-12-21, with five clarifications that are
  resolved in this text (section "Acceptance" at the end). The text as proposed is the one
  pull request #50 carries; the changes made on acceptance are listed in that section.
  Phase T12 as delivered, with Amendments 1 to 10, was accepted by the project owner on
  2026-12-22 (section "Acceptance of the phase as delivered" at the end).
- Date: 2026-12-20, revised 2026-12-21 after the second design read, accepted 2026-12-21
- Scope: thesis phase T12, gate G-C (`docs/thesis/THESIS_IMPLEMENTATION.md`). The scope lines
  of the phase are in `.claude/rules/v1-scope.md`, "Thesis exception", applied on acceptance.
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
   rewrite that keeps the meaning) keeps it: no new solve is needed. (Amendment 9, point 1:
   a rewrite that keeps the meaning does not always leave the planning content alone; a
   finding of S3. Decided by the project owner on 2026-12-22: the requirement from here on
   is that a rewrite that preserves the planning content preserves validity; section
   "Acceptance of the phase as delivered".)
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
  valid is refused by default. It may be used only for a designated experiment: the caller
  asks for it by name and states the experiment, and the bundle reports it as `stale_policy`
  with that purpose. It is never a default and never a fallback.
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

(Amendment 9, point 1: the row "A rewrite that keeps the meaning" does not hold for a rewrite
of an observation list that changes only rows no step reaches; a finding of S3. Decided by
the project owner on 2026-12-22: the row is read from here on as "A rewrite that preserves the
planning content"; section "Acceptance of the phase as delivered". Point 3: the row "The lists
change" and a QMDP policy.)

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

**Two layers, never mixed.**

- The **canonical graph** is the semantic object, the `canonical_dbn` of the supervisor's
  text. It is a pure function of the IR pair and of nothing else. It holds the variables, the
  edges, the local conditional models and, for each case, its position, its written atoms, its
  distribution, its context, its activity and its content digest (as built, the activity is
  computed from the graph and not stored in it: Amendment 5). The only provenance in it is
  what the IR itself carries: the stamps of the domain and of each skill. Two models with equal
  IR pairs have equal graphs, whatever their histories. No function of the graph reads a patch
  log.
- The **lineage** (decision 5) is an annotation laid over a graph: the logical identity of
  each case and the history of each element. It is a pure function of the origin document and
  the patch log and of nothing else, and it is joined to a graph by node id and case position.
  No id is consulted to evaluate the graph, and the graph is not consulted to assign an id.

The equality of two graphs, the meaning, the digests of decision 2 and every gate equality on
meaning are stated on the graph alone. "Provenance" in the supervisor's list of what the graph
exposes is answered by the annotated graph: the graph with its lineage.

**Supported subset.** Every `DomainIR` that `shared/skill_ir.py` loads is mapped, or refused
by name for one of the two reasons of Amendment 4. Each field
of the IR is either mapped to the graph or listed by the builder as carried and not mapped;
nothing is dropped without being listed. Carried and not mapped: `cost` and the problem's
rewards and discount (the graph has no reward node), and the V1 text fields `observations`,
`predicted_world_effects` and `dependencies` (Amendment 4 adds what the IR's canonical form
does not hold).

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

**Nodes and edges.** The graph is a two-slice graph: the current slice, shared by every
skill, and one next slice per skill. Every dependency is an edge between two nodes. An edge
carries the lifted patterns through which the child reads the parent (`at(agent, from)` on
the edge from the current `at` to `Goto`'s `applicable`). The parent set of a node is its
incoming edges, and its children are its outgoing ones. A node has a scope (`state`, a skill,
or `problem`), a kind and a qualifier:

| Kind | One per | Parents (edges into the node) | Local model |
|---|---|---|---|
| `current` | state predicate of the domain: a fluent, or a hidden static (scope `state`) | none; at the first step, the `prior` nodes of its hidden literals | the value in the state |
| `static` | observable static predicate (scope `state`) | none | the constant read from `init` |
| `goal` | problem | the `current` nodes of the goal's predicates | the goal's conjunction |
| `prior` | hidden literal of the problem | none | its Bernoulli or constant |
| `command` | skill | none | the skill's bound parameters |
| `applicable` | skill | `command`; the `current` and `static` nodes of the precondition predicates | a conjunction of signed literals |
| `executed` | skill | `applicable`, `goal` | applicable and not in a goal state: the step rule |
| `outcome` | skill | `command`, `executed`; the `current` and `static` nodes of the predicates its case atoms read | the outcome decision list; the constant nominal label for a skill with one outcome or none |
| `next` | skill and state predicate of the domain | always the predicate's `current` node, the **persistence edge**; and `outcome`, `executed` and `command` when an outcome of the skill writes the predicate | the identity for a predicate the skill never writes. Otherwise, per outcome label, the delete patterns and then the add patterns; a literal no pattern matches keeps its current value, and every literal keeps it when not executed |
| `observation` | skill and declared channel | `command`, `executed`; the `next` nodes (and `static` nodes) of the predicates its case atoms read | the channel's decision list on next-slice values; the default symbol when the skill lists no case for the channel, and when not executed |
| `visible` | skill | the `next` nodes of the observable fluent predicates | a copy: the observation carries the observable part of the post-state |

So the connections are explicit: current to `applicable` and `outcome`; current to next, by
the persistence edge, for every state predicate whether the skill writes it or not; `outcome`
to next; next to `observation` and `visible`. The meaning of a step is computed by evaluating
each node from the values of its parents along these edges. The evaluator reads the state
only through the `current` and `static` nodes and holds no frame rule of its own: an unchanged
variable is unchanged because its `next` node says so.

One `next` node per predicate, not per effect pattern: two patterns on one predicate can match
the same ground literal (the move pattern, a wildcard delete and an add), and their order is
one local model. In the ground two-slice graph of an instance every ground literal of a state
predicate has a current and a next variable joined by its persistence edge.

**Local conditional model of a decision list.** The ordered cases as written. Each case has
its position in the list, its written atoms, its distribution (labels and a parameter name
or a constant), its content digest, and a derived **context**: its own condition together with
the negation of every earlier case. The logical identity of a case is not in the graph; it is
the lineage's (decision 5).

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
- an active skill: a new kind of node at the current slice, a parent of `outcome`
  (the supervisor's `add_parent(Push.Success, active_skill(other_agent))`);
- an interaction fragment: a new scope beside the skill and the problem, with its own
  `outcome` node whose children are `next` nodes of several agents.

No code, type or test for these is written in T12.

### 5. Identity is not content: the lineage layer

An element has a **content**, which is in the graph, and a **logical identity** with a
history, which are in the lineage. They are different things. A change to an element keeps
its identity and adds to its history; its content digest changes.

The lineage is rebuilt from two inputs only: the origin document and the patch log. It never
changes what a model means. Two models with equal IR pairs and different logs have equal
graphs and different lineages.

**Node identity** is `scope/kind/qualifier`, built from declared names: `state/current/at`,
`Goto/applicable`, `Goto/outcome`, `Goto/next/at`, `Inspect/observation/indicator`,
`problem/prior/jammed(door)`. It is semantic: it comes from the IR and is part of the graph.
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
  artifact needs to change. (Amendment 6, point 3: an origin must pass the final checks and
  be in the written form; the sentence holds for the written document of every model the IR
  loads.)
- *Entry id.* The log's head starts as the origin's `structure` digest. The id of a patch is
  the sha256 of the head it is applied to and the canonical JSON of **its operations only**.
  The stamp, the status, the validation numbers and the id map are stored beside the
  operations and are not hashed. A committed patch becomes the new head.
- *References inside one patch.* An operation names an existing case by its id. It names a
  case created earlier in the same patch by a local reference, `new:<i>`, the case created by
  operation `i`. So the hashed operations never contain the id being computed.
- *Created case.* The case created by operation `i` of a patch has the id `<entry id>.<i>`.
  The id map (kept, created, retired) is computed by replaying the operations; a stored copy
  is checked against the replay. (Amendment 6, point 6: the map has a fourth list, restored.)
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
| Restoration (the inverse of a logged deletion or merge) | the same id returns | the history continues: the entry of the removal stays, and the restoration is a new entry after it |
| A new case equal in content to a deleted one, not a restoration | a new id | new history |
| Two cases of one node with equal content | two ids | the later one is `shadowed` and marked `duplicate_of` |
| Two cases equal in meaning on the instance, written differently | two ids | reported `equivalent_on_instance` |

(Amendment 7, point 2: what a `replace_skill` does to the identities. Amendment 8, point 2:
`equivalent_on_instance` as built.)

**What an inverse restores, and what it does not.** Four things are told apart. A rollback
discards a provisional patch. A committed inverse is a new patch that undoes an earlier
committed one.

| | After the rollback of a provisional patch | After a committed inverse |
|---|---|---|
| Meaning: the graph, in the three equalities of decision 4 | as before the patch | as before the patch |
| Bytes of the written document; the `structure` digest | as before | as before |
| Logical identities of the live cases | as before | as before: a kept case has its id, a restored case has its old id. The ids the undone patch created are retired and are given to no other case |
| History: the log, the head, the provenance of the touched elements | unchanged, because the patch never entered the log | two entries longer than before the patch: the patch and its inverse, both kept. The head is a new value. Each touched element lists both entries |

A committed entry is never removed and never rewritten. The only way to undo committed
history is to add to it.

**Content digest.** The sha256 of a case's canonical content with its atoms sorted. It answers
"is this the same content", never "is this the same element". It is part of the graph.

**Serialization.** The document carries no ids. The patch log is canonical JSON with a format
tag: the origin's `structure` digest, then the entries in order. A document with its log gives
the same ids on every machine. A document alone gives origin ids: its history is lost, its
meaning is not.

**Positions.** `pomdp.fit.Site` addresses a case by its index and stays the fitter's address.
The lineage gives both directions between a case id and a site for a given document.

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
  sides lead to the same distribution). (Amendment 5 adds a fourth reason, `unreached`, given
  on an instance and a set of states; a dependency with that reason is still effective.)

A written dependency stays in the written view whatever the activity of its case. Inactivity is
a label on it. It never removes it.

**The three historical views keep their meaning and their code.** `pomdp/dbn.py` and
`pomdp/structure.py` are not changed.

| View | Relation to the graph |
|---|---|
| `dbn_view(domain)` | reproduced exactly as a projection: per skill, the written parents of `applicable` and of `outcome` in one tuple, in the written order; the predicate names of the `next` nodes that have an edge from `outcome`; the written parents of each `observation` node. Inactive ones included |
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
meaning. T12 adds one optional field on a declared skill, `depends_on` (accepted by the
owner, 2026-12-21): a list of lifted predicate patterns over the skill's parameters, declared
constants and the wildcard, as in the supervisor's example (`robot_position`,
`terrain(target)`), held as the IR's existing predicate type.

- **What it declares.** The state variables the skill's local models read: every state atom
  written in its preconditions, of either sign, in its outcome cases and in its observation
  cases (a state atom is an atom on a predicate, an observable static predicate included:
  Amendment 5). It is one list for the whole skill, as the supervisor's field is. The slice is not
  declared: a precondition or outcome atom reads the current slice, an observation atom the
  next slice, and a pattern covers the predicate at whichever slice the model reads it.
- **What it does not declare.** The effects (what the skill can change), the persistence edge
  of a variable to its own next value, the tests on `parameter = constant` (they read the
  command) and the goal.
- **Cover.** A pattern covers a written atom when the predicate names are equal and, position
  by position, the pattern's argument is the wildcard or is equal to the atom's argument. The
  sign is ignored. A wildcard in an atom is covered only by a wildcard.
- **Three values.** Absent (`None`, the default): not declared. Present and empty: declared,
  none. Present with patterns: declared.
- **Form, checked in `shared/skill_ir.py`.** A registry (V1) skill may not carry the field,
  tested as "is present" and not as "is non-empty", and a registry canonical form that
  carries the key is refused. Each pattern names a declared predicate with the right arity,
  and each argument is a parameter of the skill, a declared constant or the wildcard, of the
  declared type: the check every written predicate pattern of a skill gets. The two further
  rules of a precondition do not apply: a pattern may name a hidden predicate, and it may
  hold the wildcard in any position. No pattern is written twice; patterns that overlap
  (`at(agent, place)` beside `at(agent, *)`) are accepted together. A value that is not a
  list, JSON `null` included, is refused and is not read as "not declared".
- **Coverage, checked in `pomdp/graph.py`.** A skill that declares its dependencies and writes
  a state atom no declared pattern covers is invalid. A declared pattern that covers no
  written atom is reported and not refused: a declaration may be wider than the model. This
  is the test of sec. 15.2. `pomdp/dbn.py` `check_dbn` is not changed.
- **Serialization.** The canonical form and the written form write the key only when the
  field is present (ADR T1, decision 6). So every existing digest, document and artifact is
  unchanged. The generation prompt and the interface check of T9 to T11 do not know the key,
  and no document of those phases carries it.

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
| `remove_outcome(skill, label)` | removes one; valid only when no case names the label and it is not the nominal one (Amendment 7, point 3: not the nominal one while the skill declares another outcome) | `add_outcome` at the old position |
| `add_effect(skill, outcome, sign, literal, at)` | adds an effect to a named outcome, or to the plain effect list of a skill without outcomes, addressed by the nominal label | `remove_effect` |
| `remove_effect(skill, outcome, sign, literal)` | removes one | `add_effect` at the old position |
| `set_nominal_outcome(skill, label)` | moves the nominal label to an existing outcome | `set_nominal_outcome` with the old label |

On the model: `add_parameter(name, prior, at)` and `remove_parameter(name)`, each the other's
inverse; `set_hidden_prior`, its own inverse with the old value; `declare_dependency(skill,
pattern, at)` and `undeclare_dependency(skill, pattern)`, each the other's inverse, on the
field of decision 6. Declaring into an absent field creates it, and removing the last pattern
leaves "declared, none" unless the operation carries `drop_keys`.

Because the IR asks for a case list exactly when a skill has two or more outcomes, a patch
that takes a skill from one outcome to two holds both operations: the `add_outcome` and the
`add_case` of the unconditional case. Only the final document must be valid. (Amendment 6,
point 2: this is read on the rules of a document; an operand that is not well formed is
refused at its operation. Amendment 7, point 1: a fixed set of rules holds after every
operation of a patch.)

`replace_skill` stays valid for the stored T10 and T11 answers (Amendment 7, point 1: through
`operations_from_t10`, which orders the operations of a stored patch). A decomposer rewrites a
`replace_skill` as a sequence of the operations above when one exists with the same bytes.
(Amendment 10, point 2: as built, one fixed rule and not a search; what it rewrites is a lower
bound.)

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

1. the existing checks, whole and unchanged: `pomdp.generation.check_document(copy,
   interface)`, where `copy` is the final document with the `depends_on` key of every skill
   left out, and `interface` is the interface of the origin model
   (`pomdp.generation.interface_of`). This runs the schema rules F1 to F11, the interface
   check and the generation rules G1 to G3 exactly as T9 to T11 run them. The key is left out
   of the copy only because that check knows a fixed list of skill keys; nothing else is
   hidden from it;
2. T12's own rules on the full document: no operation created a duplicate, and each
   `depends_on` is a list of well-formed patterns;
3. `pomdp.generation.accept`, which loads through `shared.skill_ir` and runs `check_dbn`;
4. on the loaded pair, the coverage check of the declared dependencies (decision 6).

T12 removes no existing check and rewrites none. For a document without `depends_on`, steps 1
and 3 are the validation of T10, and T12's validator refuses whenever that validation does.

If anything fails, the document, the version and the log are unchanged.

**Refusals are typed.** Classes: a missing address; a wrong type, arity or variable binding in
an atom; an unknown predicate, label, parameter, channel or symbol; a wildcard where the IR
forbids it; a hidden predicate in a precondition; an effect on a static predicate; a literal
both added and deleted; a duplicate precondition, effect or atom; a state atom outside a
declared `depends_on`; a list whose last case is conditional; a `merge_cases` whose condition
does not hold; a `restore_case` of an id that is not retired; an unknown operation name; any
change of the interface. (The reasons as built, with those added for the log and for an
origin: Amendment 6, point 7.)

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
- An inverse patch that is committed later is a new log entry. It does not erase the entry it
  undoes. Elements it restores get their ids back, and their history goes on: the earlier
  entries stay and the inverse is added after them (decision 5, "What an inverse restores").
- An operation changes the provenance of the element it addresses and of no other.
- An adapter produces a `shared.versioning.ModelPatch` record (target, rationale, versions)
  from a committed entry. That class is not changed, and T12 adds nothing to the trace schema.
  (Amendment 8, point 1: the fields as built.)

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

The thresholds were fixed when the owner accepted this ADR on 2026-12-21, before any code.
Equality of bytes and equality of meaning are separate items.

**Kinds of test data**, written per item so that no known case is read as evidence of
generality:

- `fixtures`: the committed models: the two door models and BoxPush V1. Known. BoxPush V1 is
  a registry domain with no ground view, so it enters items 1 and 2 only.
- `stored`: the stored models and answers of T9 to T11 and of the T2 spikes, as the walker of
  `tests/t12_corpus.py` finds them (Amendment 3). Known; regression.
- `built`: small examples written for the test.
- `generated`: produced by rule or by a seeded random choice: twelve small models from a
  bounded generator, and operations and sequences of operations on the door models and on
  those twelve, with the models they produce. The space is fixed below.

**The generated test space.** Fixed here, before any code (owner's acceptance, 2026-12-21).
All of it is in the test harness (`tests/t12_corpus.py`; no third-party library, and the models
are loaded and checked by the repository's own loaders); none of it is in `pomdp/`. It is one
generator and one enumeration, not a framework.

*Base models.* The two door models, and twelve small models `G0` to `G11` from a seeded
generator; the seed of `G<i>` is the seed rule below with base model `G<i>`, purpose `model`
and index 0, and Amendment 3 says what a table in the generator decides and what the seed
decides. The generator builds each model valid by construction, within these
bounds: one or two types and at most four objects; three to five predicates of arity one or
two, at most one of them hidden and at most one static; one channel with two symbols; two or
three skills, each with one or two parameters, at most two preconditions, one or two outcomes,
at most two conditional outcome cases and at most two conditional observation cases; at most
three named parameters; one goal literal; at most 64 reachable literal states. Its vocabulary
is its own, with no word of the door domains. A seed whose model does not load or exceeds a
bound is a failure of the test and is never replaced by another seed. The sha256 of the twelve
written documents are pinned in `tests/test_t12_corpus.py` from the commit that adds the
corpus and are copied into the results file at S4, so a later change of the generator shows.

*Candidates on a base model, by rule.* For a skill, the candidate literals are every declared
predicate with each argument drawn from the skill's parameters of the right type, the declared
constants of the right type and the wildcard, in both signs. For a node, the candidate
distributions are each single declared label or symbol, and each ordered pair of two declared
labels with each declared parameter. A candidate `add_case` has one or two atoms. The
candidate single operations are every operation kind of decision 7 at every address with
every candidate: a finite list in a fixed order. The validator divides it into accepted and
refused. The refused ones are the generated data of item 8.

*Sequences.* A seeded walk from a base model: at each step one operation drawn from the
accepted single operations at the current document. Lengths two to five.

*Seeds.* Every random choice uses `random.Random(n)`, with `n` the first eight bytes of the
sha256 of the text `t12|<base model>|<purpose>|<index>`. There is no other source of
randomness and no dependence on the order of a set or a dictionary.

*Parameter values.* Both sides of an equality on meaning get the same valued IR. The tests
give every parameter its stand-in value (ADR T11, decision 1).

*Budgets.*

| | Default suite | Opt-in, `MAAOS_T12_FULL=1` |
|---|---|---|
| Base models | the two door models, `G0` to `G3` | the two door models, `G0` to `G11` |
| Single operations, per base model and operation kind (items 6 to 10) | the first 12 accepted and the first 4 refused in the seeded order of that kind's candidates, looking at no more than 200 candidates | the first 400 accepted and the first 40 refused, looking at no more than 20,000 candidates |
| Sequences per base model (items 6, 7, 9, 10) | 10 | 200 |
| Meaning on the results of accepted operations, per base model (items 3, 5, 11b, 13) | 20 | 500 for a door model, 100 for a generated model |
| Compiled tables compared, per base model (item 5) | 3 | 50 for a door model, 10 for a generated model |
| Time | the T12 tests add at most 150 seconds to the default suite | measured and reported |

Every item is run first on the base models themselves. The gate is judged on the opt-in run,
made once at the end of the phase and repeated independently. The default suite keeps the
bounded part as a regression. If the default tests exceed their ceiling, the default counts
are lowered and the change is recorded with the measured times; the thresholds and the opt-in
counts are not changed.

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
| 2 | The graph exposes nodes, edges (parent sets and children) and local models, with the provenance the IR carries. Every state predicate has a `current` node and, in each skill's fragment, a `next` node joined to it by a persistence edge; every state parent of an `observation` node is a `next` or `static` node. The graph reproduces `dbn_view` and `written_edges` exactly. The graph of a model is the same whatever patch log the model has | fixtures, generated; every stored model that loads through `accept` | equality |
| 3 | First match: the case the graph selects by context is the case the reference evaluator selects, on every reachable state and ground action | fixtures, generated | all |
| 4 | Activity: contradictory, shadowed (by one earlier case and by several together) and unreached cases are found; their written dependencies stay in the written view and carry the inactive label with its reason | built | all |
| 5 | Meaning: the joint distribution of next state and observation, computed by evaluating each node of the graph from the values of its parents only, equals the reference evaluator's exactly, on every reachable state and ground action; and the compiled tables of the same model equal it, compared as the existing T4 test compares tables with the reference evaluator | fixtures, generated | all |
| 6 | Identity, in the lineage layer: node ids and origin ids do not depend on key order or on unrelated elements; a created id depends on the head and the operations of its patch and on nothing else; each row of decision 5's table holds; a document with its log gives the same ids after a round trip through JSON; a provisional patch has the same id before and after its commit; two different sequences of patches that reach equal content have different heads | generated | all |
| 7 | Patches: on every accepted operation and sequence of the test space, the result is a valid model; the written parents change as declared; the bytes change at the addressed element only; the digests change as declared. After a rollback, the document, the log and the head are as before. After the inverse is committed, the meaning (the graph), the bytes and the ids of the live cases are as before the patch; the log is two entries longer and still holds the patch's entry unchanged; the head differs from the head before the patch | generated | all |
| 8 | Refusals: every class of decision 7 has cases; each is refused with its typed reason and changes nothing. The existing checks are kept: on every candidate without `depends_on`, T12's validator refuses whenever the validation of T10 refuses (`check_document` with the interface, then `accept`), and when T12's refuses alone the reason is its duplicate rule | built, generated | every class; all |
| 9 | Atomicity: a failing operation at any position leaves document, version and log unchanged | generated | all |
| 10 | Provenance, in the lineage layer: an operation changes the history of its element only; a rolled-back patch leaves no trace in the log; a committed inverse leaves both entries in the history of what it touches | generated | all |
| 11a | Dependency labels: written, effective and inactive are told apart with their reasons. With the field of decision 6: declared is a fourth label, "not declared" differs from "declared, none", and a mismatch between declared and written is reported | built | all |
| 11b | Parent lists against the edge view: every minimal difference set of every target contains a parent the graph lists | fixtures, generated | all sets |
| 12 | Bundle: a bundle with one stale member is refused; the four policy properties are reported separately (a refit keeps compatibility and ends validity; a stamp-only change and a rewrite that keeps the meaning keep validity); no committed artifact changes | built, generated | all |
| 13 | Derived twin: equal to each hand-written twin on every reachable literal state and ground action; on a patched model equal to the reference evaluator's applicability and nominal successor, with the hand-written twin reported stale; it reads no hidden literal | fixtures, generated | all |
| 14 | Known repairs: each of the 13 inverse patches is written in the new operations and gives the same bytes as the stored inverse patch gives | stored | all 13 |
| 15 | Imports: the new modules import only the standard library, `shared` and `pomdp`, no LLM library, and no new side imports its old side | standing | pass |
| 16 | `/thesis-gates`; every T5 to T11 artifact and result file unchanged; V1 byte-identical; every existing canonical form, digest and document unchanged by the new field; no change to an existing file under `runtime/`, `kit/`, `app/`, `maaos/`, `domain/`, `symbolic/`, `nl/`, `domains/` or `julia/` | standing | pass |

(Item 12, added 2026-12-22: the sentence "a rewrite that keeps the meaning keep[s] validity"
did not hold as written, Amendment 9, point 1. The row and the verdict of the gate on it stay
as written and as measured. The requirement the project owner approved for the phases that
follow is in the section "Acceptance of the phase as delivered".)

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
  change to `shared/` except the field of decision 6 in `shared/skill_ir.py`.
  No change to `runtime/`, `kit/`, `app/`, `maaos/`, `domain/`, `symbolic/`, `nl/`, any
  package under `domains/`, or `julia/`.

## Scope lines (applied on 2026-12-21, on the owner's acceptance)

`.claude/rules/v1-scope.md`, "Thesis exception":

- (a): "and, project owner, 2026-12-21, ADR
  `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`: the optional `depends_on` of a declared
  skill, written only when present".
- (b), in the `pomdp/` list: "and, project owner, 2026-12-21, ADR
  `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`: the canonical graph with its local models
  and dependency labels, the typed graph patches with their inverses, their log and the
  lineage of identities, and the model bundle with its digests and the derivation of the
  twin's applicability and nominal successor, with no LLM library and no import of `kit`,
  `runtime`, `app` or a domain package".

`CLAUDE.md`, "Thesis work": one paragraph naming the modules, as for T9 to T11.

## Implementation, after acceptance

Working mode of T8 to T11: each subtask goes from a written brief to the implementer agent,
then to the main session's review and an independent review, then `/thesis-gates`, then a
commit with the suite pin.

| Subtask | Content |
|---|---|
| S0 | The field `depends_on` in `shared/skill_ir.py`, alone, under the byte-identity gate |
| S1 | The graph: nodes, edges, local models, contexts and activity, its own evaluation, the dependency labels and the coverage check, the two written views reproduced (`pomdp/graph.py`, new; `pomdp/dbn.py` unchanged); the generator of the twelve small models |
| S2 | The projection of a model to its written document, the operations with positions, inverses and declarations, validation, refusals, atomicity, the patch log and the lineage (`pomdp/patch.py`, new) |
| S3 | The five digests, the bundle check and manifest, the derived applicability and nominal successor (`pomdp/bundle.py`, new) |
| S4 | The gate: the opt-in run, the 13 known repairs, the results file (`tests/test_t12_*.py`, `tests/t12_corpus.py`, `docs/thesis/results/t12/`); last, the decomposer of stored `replace_skill` rounds and its report, which is not gated |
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

## Acceptance (project owner, 2026-12-21)

The owner accepted this ADR and pull request #50. The seven decisions the proposal left to
the owner were taken as follows.

| # | Question | Decision |
|---|---|---|
| 1 | The field `depends_on` in `shared/skill_ir.py` | Accepted: optional and typed. Existing artifacts stay compatible and V1 stays frozen. The other ways (reading the free-text `dependencies` as patterns; no declaration) are not taken |
| 2 | The modules and the scope lines | Accepted: `pomdp/graph.py`, `pomdp/patch.py`, `pomdp/bundle.py`, and the scope lines above |
| 3 | Gate G-C | Accepted, with the clarifications below |
| 4 | A stale solved policy | Refused by default. Using one by name is allowed only for a designated experiment (decision 2) |
| 5 | A valid patch that produces an inactive case | Applied, with the inactivity and its reason reported (decision 7) |
| 6 | The generated test data | A bounded seeded generator of small independent models is added to the operations on the fixtures. No larger test-generation framework is built (decision 11) |
| 7 | The identity rules | Accepted: identity, restoration, merging, deletion and provenance as proposed (decisions 5 and 8) |

Five clarifications were required before implementation and are resolved in this text. They
tighten the proposal; no threshold was loosened.

| Clarification | Where it is resolved | What changed in the text |
|---|---|---|
| The semantic graph, derived from the IR alone, is kept apart from identity and provenance rebuilt from the patch log | Decision 4, "Two layers"; decision 5; gate items 2, 6 and 10 | The graph holds positions and content digests only. Case ids and histories are the lineage, a function of the origin document and the log. Item 2 now requires the graph to be the same whatever the log |
| The graph shows the connections between current-state variables, next-state variables, outcome nodes and observation nodes, with the persistence of unchanged variables | Decision 4, "Nodes and edges"; gate items 2 and 5 | `current` and `static` nodes; a `next` node for every state predicate in every skill's fragment, with a persistence edge; observation parents are `next` nodes. Item 5 now requires the meaning to be computed from parents' values only |
| The meaning of a dependency declaration; the new validation path keeps the existing schema and interface checks | Decision 6, "Declaring dependencies"; decision 7, "Validation and atomicity"; gate item 8 | What `depends_on` declares and does not, the cover rule, where form and coverage are checked. The validator runs the existing `check_document` with the interface, whole and unchanged, on a copy without the new key. Item 8 now requires agreement with T10's validation |
| The finite generated test space, the seeds and the budgets, with bounded default tests and larger opt-in checks | Decision 11, "The generated test space" | The twelve generated models and their bounds, the candidate rule, the seeds, the default and opt-in counts, the 150-second ceiling and what happens if it is exceeded |
| For an inverse: restoring the meaning, the bytes and the logical identities is not restoring the history. A committed inverse is a new event and does not erase the earlier one | Decision 5, "What an inverse restores"; decision 8; gate items 7 and 10 | The table of four things restored or not, for a rollback and for a committed inverse. Item 7 now requires the log to be two entries longer and the head to differ |

Further directions of the owner, recorded with the acceptance:

- T12 stays focused on what T13, T14 and T15 need: a correct and usable sequential learning
  architecture. No speculative abstraction and no infrastructure beyond this text.
- The results and artifacts of T10 and T11 are preserved, and no existing regression gate is
  weakened.
- T13 does not begin until the acceptance results of T12 have been reviewed by the owner.
- The roadmap T12 to T20 stays in place. The owner's near-term target is T12 to T15 within
  about one month.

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
- The generated data are operations on the two door models and on twelve small generated
  models. They show generality over operations, states and small models of one generator, not
  over real domains.
- Gate item 11b shows that the graph's parent lists cover every observed difference. It does
  not show that each listed parent is needed (decision 6).
- The derived twin of T12 is two functions. What a composition still needs from a domain is
  listed in decision 3 and is not built.
- The digests of decision 2 add no check to a running composition in T12, and the compiler's
  version is in none of them.
- The counts of the generated test space were fixed before any code existed, so the time of
  the default tests against their 150-second ceiling is not known until they run. The rule
  for that case is in decision 11.

## Review

Three independent reads were made of the first full draft of this ADR, on 2026-12-20: a design
read against the supervisor's text and the code, an architecture read of decisions 2 and 3
against the V1 invariants and the R0-R6 architecture, and an audit of every number. A second
design read was made of the rewritten text on 2026-12-21. The changes made after that second
read were checked by the main session only. The findings of all four and what was changed are
in the running record's entry for this step
(`docs/thesis/THESIS_IMPLEMENTATION.md`, "Step 0 of the model-learning programme").

The changes made on acceptance (2026-12-21: the five clarifications, the generated test space,
the section "Acceptance") were written by the main session and have had no independent read.
Each subtask's independent review reads the part of this text it implements.

## Amendments after acceptance

### Amendment 1 — "state predicate" in the node table; what a domain alone gives (2026-12-21, before S1; wording)

The node table of decision 4, its two paragraphs on persistence, gate item 2 and the second row
of the acceptance table said "fluent predicate" where the code's notion is wider. A state is
the set of true literals of every state predicate, and a state predicate is a fluent or a
hidden static (`pomdp.ground.Grounding.is_state_predicate`). A hidden static predicate is in
the state, has a prior and never changes, so it has a `current` node and a `next` node joined
by the persistence edge like a fluent. An observable static predicate is not in the state and
has a `static` node. The text now says "state predicate" in those places, and the copy of the
gate table in the running record follows. No threshold changes; item 2 asks for nodes for more
predicates than the earlier wording did. The correction was made before any code of S1.

The same amendment states what the text left to be read from the code, so that the builder
invents nothing:

- *A registry (V1) domain.* Its predicates are declared with the same two flags as a declared
  domain's (BoxPush V1 declares seven: four fluents and three observable statics), so the node
  table applies to it as written. It has no problem, no channel and no named parameter: its
  graph has no `problem` scope, no `goal`, `prior`, `observation` or `visible` node, and the
  only parent of an `executed` node is `applicable`.
- *The domain alone.* The lifted fragments of the skills and the `state` scope are a function
  of the `DomainIR`; the `problem` scope and the `goal` edge into `executed` need the
  `ProblemIR`. A graph built from a domain alone is the same graph without them. The two
  written views are projections of the domain part.
- *Parameters.* The named parameters with their priors and values are part of the IR and are
  carried by the graph as a table, not as nodes: a case's distribution names its parameter, and
  the evaluation reads the value from the table.

### Amendment 2 — the form check of `depends_on`, worded as built (2026-12-21, with S0; wording)

Decision 6 said a pattern is checked "by the checks a precondition pattern gets". A
precondition also refuses a hidden predicate and, when positive, the wildcard, and the rest of
decision 6 needs both to be allowed: the outcome cases read hidden predicates, and a pattern
ranges over "the skill's parameters, declared constants and the wildcard". The sentence now
names the checks that apply and the two that do not. Found by the independent review of S0;
the code was right and the sentence was not.

One consequence of the field, stated because no file under `pomdp/` changed: a written
document that carries the key was refused by the parser before S0 and now loads through
`pomdp.generation.accept` when no interface is given. With the interface of T9 to T11 it is
refused as before (`key 'depends_on' is not allowed in a skill`). No stored document, reply or
artifact carries the key.

### Amendment 3 — the corpus as built (2026-12-21, with S1-corpus, before any code of the graph; wording, and what the twelve models are)

Four sentences of "The generated test space" (decision 11) said something else than what was
built. They now say what was built. No bound, count, budget or threshold changes.

- *"standard library only".* The harness uses no third-party library. It does import the
  repository's own loaders (`shared.skill_ir`, `pomdp.generation`, `pomdp.structure` for the
  stand-in values, `tests.t11_runs` for the two door documents), because a base model is loaded
  and checked by them.
- *"seeds 0 to 11".* The seed of `G<i>` follows the seed rule of the same section: base model
  `G<i>`, purpose `model`, index 0. There is no seed 0 to 11.
- *"recorded in the results file".* The sha256 of the twelve written documents are pinned in
  `tests/test_t12_corpus.py` (`FROZEN_SHA256`) from the commit that adds the corpus, so that a
  change of the generator fails a default test. S4 copies them into the results file.
- *`stored`: "the stored models and answers of T9 to T11".* As built, the walker reads the
  `.json` and `.jsonl` files under a fixed list of directories: the results of T9, T10 and T11,
  the spikes of T2 (`docs/thesis/spikes`), the artifacts of the domains and
  `tests/pomdp_artifacts`. A stored model is every JSON object with an object-valued `domain`
  and `problem`, found directly or inside a string value, that `pomdp.generation.accept` loads,
  counted once per written document. That gives 1,010 written documents, which load to 994
  distinct models (fifteen pairs differ only by an absent or empty `effects` key and one by its
  stamps). 690 come from T9 to T11, 318 from the spikes and 2 from the domain artifacts. Gate
  item 2's "every stored model that loads through `accept`" is these 1,010. Not in it: models
  written in Python sources and models that exist only as stored patches. The walk reads the
  working tree; the tracked files give the same list today.

**What the twelve models are.** The ADR said "a seeded generator" that "builds each model valid
by construction". Both hold: one function, one `random.Random` from the seed rule, no loop that
builds, tests and draws again, no second seed. What the sentence left out:

- A table in the generator (`_REQUIRED`) names, per model, the constructs that model must
  hold. Rows `G0` to `G7` name some; rows `G8` to `G11` name none. The seed decides everything
  the row does not force: the names, the second type and where it is used, the hidden
  predicate and its kind, the role of the static predicate, the parameters and preconditions
  of the skills, the number of cases, what they test, their signs, their distributions, the
  order and the effects of the outcomes, which skills observe, the initial state, the rewards.
- All twelve follow one template of three roles (a skill that reaches the goal, one that moves
  a second fluent, one that looks). Which label is nominal is not drawn: it is the outcome
  that adds the goal predicate.
- So the twelve are designed to hold many constructs of the IR within the bounds. They are
  not a sample from a distribution of models, and a result on them is a result on these twelve
  and the two door models, not on "small models" in general.

**The generator was changed twice before the freeze.** The independent review of the first
version measured that in `G0` to `G3` no outcome distribution depended on the state and that
one model had four reachable states. The review of the second measured that an evaluator
which reads observation atoms from the current slice agreed with the reference evaluator on
all twelve. Each time the generator was changed and the twelve were made again. Both changes were made before any code of the graph, the patches or the bundle
existed, so no result of the code under test was seen, and the seed rule did not change: no
seed was replaced by another. The twelve sha256 are frozen from the commit of the corpus on;
a later change of the generator is a deviation to be recorded.

The limits of the corpus (what the twelve do not hold, what holds only by the draw, and which
evaluator errors which base model can show) are listed in the running record, phase T12,
"The corpus and its limits".

### Amendment 4 — the graph as built: two refusals by name, and what is carried (2026-12-21, with S1a)

Found by the independent review of S1a. No gate threshold changes. The first point narrows a
sentence of decision 4 and is listed for the owner's review.

**Two constructs are refused by name.** Decision 4 said "Every `DomainIR` that
`shared/skill_ir.py` loads is mapped". Two inputs that the IR loads have no place in the node
table, and the first version of the builder dropped the first of them without a word:

- *An effect on a predicate that is not a state predicate.* The IR refuses it in a declared
  domain. In a registry domain the IR checks only the declaration, the arity and the types, so
  a registry skill could write an observable static predicate. The node table has a `next`
  node only for a state predicate. `build_graph` now raises `GraphError`, naming the skill and
  the predicate. BoxPush V1 has no such effect, and no stored or generated model has one.
- *A skill named `state` or `problem`.* These are the names of the two scopes that are not
  skills. `build_graph` raises `GraphError`, naming the skill. No model has one.

The sentence now reads: every `DomainIR` the IR loads is mapped, or refused by name for one of
these two reasons. The alternative for the first (to give a registry domain a node for a
written static predicate) was not built: nothing needs it, and a predicate that is declared
static and written is a contradiction, which the IR refuses in a declared domain. The owner
may decide otherwise.

**What is carried and not mapped,** beyond decision 4's list (`cost`, the rewards and the
discount, the three V1 text fields):

- of a registry skill's signature, everything but its name: its call-facing parameters,
  `in_symbolic_action_set`, `backend_mapping`, `backend_dispatch_key` and `description`. The
  IR requires the registry's own signature object, so the name fixes them;
- `PredicateDecl.description` and `Provenance.note`. The IR's canonical form does not hold
  them (`shared/skill_ir.py`, the docstring of the domain digest), and the graph holds nothing
  the canonical form does not hold: two IR pairs with equal canonical forms have equal graphs.
  So "the stamps of the domain and of each skill" in decision 4 are, in the graph, the source
  and the version of each stamp without its note. A registry domain's own provenance is not
  in its canonical form either: it is carried, and the graph of a registry domain has none.

The builder's two lists (`MAPPED`, `CARRIED`) now cover the fields of seven records: the
three IR records, the two signatures, the predicate declaration and the provenance stamp.

**The `outcome` node holds the declared outcome labels,** in written order, beside the
nominal label and the cases. The node table named only the decision list and the nominal
label; without the labels a declared outcome that no case names was not in the graph.

**What the edge rule of `check_graph` proves.** The builder computes the edges from what each
local model reads, so on a graph the builder made the rule "the incoming edges of a node are
exactly what its local model reads" holds by construction. It is a check on a graph object
changed after it was built (a removed edge, an added edge, a changed atom are refused). The
rules that do not follow from the construction are: no cycle, the persistence edge of every
state predicate in every skill, and the slice of an observation node's parents. `evaluate`
takes every parent value through the edges, and the node-value function refuses a set of
parents that differs from what the model reads; `selected_case` reads the sources of the
node's own model. Two edges of the node table carry no
dependence when the node has no case list: `command` into `outcome` and into `observation`.
The table lists them for every such node, and they are kept.

**The content digest** follows decision 4's three free orders (of the preconditions, of the
atoms inside a case, of the effects inside one outcome) and ignores no other written order.
The first version also ignored the order of the outcomes, of the goal literals and of the
hidden prior entries; the code was changed, not the ADR. One sort stays, and it is not of a
written order: a `visible` node lists the observable fluents by name, because a node has no
order of declarations. The order of the declarations (types, constants, predicates, channels,
parameters, skills) is in the graph's tables and in no node, so "same structure up to free
order" does not see it; equality of two graphs (their canonical JSON) does. The digest of a
node covers its id, its kind and its content, not the ids of its parents.

**The evaluation and its grounding.** The evaluation takes the graph and a grounding
(`pomdp.ground.Grounding`). It reads from the grounding the binding of an action, the static
facts and the initial observable fluents, and everything else from the graph. It refuses a
grounding whose domain name or problem name differs from the graph's. It does not check more:
the caller builds the grounding from the same IR pair as the graph. This is a duty of every
caller in S2 and S3, where a candidate model and its base carry the same two names.

### Amendment 5 — a fourth reason for an inactive dependency, "state atom" in decision 6, and activity computed on demand (2026-12-21, with S1b)

Three points, all found while S1b was built and reviewed. No gate row and no threshold is
changed. The first two are decisions the ADR's text left open or stated two ways; they are
listed for the owner's review, the first one first.

**1. The dependencies of an unreached case: decision 6 gains a reason, and gate item 4 holds
for every dependency that only inactive cases test.** The accepted text said two things:

- gate item 4: contradictory, shadowed and unreached cases are found, and "their written
  dependencies stay in the written view and carry the inactive label with its reason";
- decision 6: a dependency is inactive when it is "written and not effective", effective is
  "a property of the local model alone, with no instance", and the reasons are three:
  `contradictory`, `shadowed`, `redundant`. An unreached case is a statement about an instance
  and a set of states (decision 4), and no reason of decision 6 fits it.

The first version of S1b followed decision 6: a dependency tested only by an unreached case
was labelled effective and not inactive, so item 4 did not hold in its last clause. The
independent review found the contradiction. The gate is not edited to fit the code. Decision 6
is extended instead:

- the three reasons stay as they are: they are read from the local model alone, and with any
  of them the dependency is not effective;
- a fourth reason, `unreached`, is given on an instance and a set of states: every case that
  tests the atom is one that no state of the set selects (or is contradictory or shadowed),
  and at least one is unreached. Such a dependency is still effective in the model: the label
  says that nothing in the states given exercises it. It is computed only when an instance and
  a set of states are given (`dependencies(graph, node, grounding, states)`), from the activity
  of the node's own cases on those states;
- an atom that an active case also tests carries no label, although an unreached case writes
  it too. A label sits on a dependency, that is on a node and an atom, and not on one
  occurrence of the atom in one case. The three reasons of decision 6 were already worded so
  ("every case that tests it"), and item 4's "their written dependencies ... carry the
  inactive label" is read the same way: it is met for the atoms that only inactive cases test.

The alternative was to narrow item 4 to contradictory and shadowed cases and leave an
unreached case to the report of `case_activity`. It was not taken: it moves a gate row after
the code was seen. The owner may prefer it; the label is two optional arguments and their
tests.

**2. "State atom" in decision 6.** Decision 6 says a `depends_on` list declares "every state
atom written in its preconditions, of either sign, in its outcome cases and in its observation
cases", and that a skill which declares its dependencies and "writes a state atom no declared
pattern covers is invalid". Amendment 1 had since used "state predicate" for something
narrower: a fluent or a hidden static, the predicates that get a `current` and a `next` node.
Read together the two left one case open, and the implementer stopped on it: an atom on an
observable static predicate.

It is a state atom. In decision 6 a state atom is an atom on a predicate, of either sign, as
opposed to a `parameter = constant` test, which reads the command. An observable static
predicate is a parent in the graph through its `static` node, and gate item 2 already says
"every state parent of an `observation` node is a `next` or `static` node". So there is no
special case:

- the coverage check counts every written atom on a predicate, observable statics included: a
  skill that declares its dependencies and reads a static predicate must declare it;
- the declared label of such an atom is `covered` or `not_covered` like any other;
- the parents the graph lists for a target include its groundings, as decision 6 already
  words it ("the groundings of the outcome node's atoms").

The other reading (a static predicate is a constant of the instance and needs no declaration)
was built first and fits the letter of Amendment 1. It was not kept because it made two views
of one skill disagree (the label said `not_covered` and the check passed), and because a
declaration that must match the parents of the graph cannot leave out a parent node. The
independent review reads the ADR the same way and notes that the supervisor's own example
does not settle it (the document does not say whether its `terrain` changes). No base model
and no stored model declares a dependency, so no result depends on this today.

**3. Activity and labels are computed on demand, not stored in a node: a deviation that was
chosen.** Decision 4's first paragraph lists, for each case, "its context, its activity and
its content digest" among what the graph holds. As built, a node holds the context and the
digest, and the activity is computed by two functions: `case_status` for the first step (no
instance: `contradictory`, `shadowed`, or `possible`) and `case_activity` for the second (an
instance and a set of states: `unreached` or `active`). The dependency labels are computed
the same way. The second step cannot be in the graph, which is a function of the IR pair
alone. The first step could have been stored in the node; it was not, so that one function
holds each definition and the JSON and the digests of S1a do not change. Nothing is lost in
content: the status follows from the case contexts, which are in the node.

**What the first step assumes, and its bound.** As decision 4 says, each distinct written
pattern is one free truth value and each parameter equals at most one constant. Two patterns
that can denote the same ground literal (a wildcard pattern beside a specific one, or two
patterns that coincide under a binding) are still two values. A case that cannot hold only for
such a reason is `possible` in the first step and `unreached` on the instance. The same
assumption labels both preconditions `p(x)` and `not p(*)` of one skill effective, although
the skill can then be applicable in no state; an `applicable` node has no second step, so
nothing in T12 reports it. The first step enumerates every assignment the atoms allow. A node
with more than 16 distinct atoms is refused by name and is not approximated; the largest node
of the base models has 7 and the largest of the 1,010 stored models has 13.

**For an `applicable` node** the conjunction of the preconditions is treated as one case: when
it cannot hold (a literal required and forbidden), every precondition of the skill is labelled
inactive with the reason `contradictory`, the unrelated ones included. The label then says
that the conjunction cannot hold, not that this atom is part of the clash.

### Amendment 6 — the patch frame as built: what gate item 8 is read on, what an origin must be, duplicates the origin holds, and smaller choices (2026-12-22, with S2a)

Found while S2a (the patch frame, the lineage and the nine operations on a decision list) was
built and reviewed. No gate row and no threshold is changed. Points 1 to 4 are readings or
narrowings of the accepted text and are listed for the owner's review, the first one first.
Points 5 to 11 say how smaller things are built.

**1. Gate item 8 is read on the candidates that have a document.** The item says: "on every
candidate without `depends_on`, T12's validator refuses whenever the validation of T10 refuses
[...], and when T12's refuses alone the reason is its duplicate rule". Decision 7 also says
that each operation must find its address, and its list of typed classes holds classes that
are neither T10's nor the duplicate rule: a missing address, a `merge_cases` whose condition
does not hold, a `restore_case` of an id that is not retired. Such an operation is not defined
on the document, so it gives no document for T10's validation to read. To the letter the
item's second half is then false: in the opt-in sample 355 of the 2,194 refused single
operations have no document (104 merges without their condition, 149 removals that name a key
they do not empty, 102 restorations of an id that is not retired).

The reading built and tested: the comparison with T10 is made on every candidate whose
operation is defined, that is on the document the operation gives by decision 7's table,
computed by the test's own code. On those, T12 refuses whenever T10 refuses, and when T12
refuses alone the reason is `duplicate`. A candidate whose operation is not defined is refused
with one of decision 7's own classes and counted apart. This narrows the population of the
item as it was written, so it is the owner's to confirm. What the item protects is kept: no
document that T10 accepts is closed to T12 except for the duplicate rule. A merge without its
condition gives, read loosely, the document of a `remove_case`, which is accepted as that; a
removal that names keys it does not empty gives a document that removals without the keys
reach.

Two limits of the measurement. The generated candidates are single operations. And on patches
of several operations T12 can refuse alone for another reason than a duplicate: point 2.

**2. An operand that is not well formed is refused at its operation.** An atom of the wrong
type or arity, or an unknown name, is refused where it is given, also inside a patch that
would remove it again before the end. Decision 7's sentence "Only the final document must be
valid" is read on the rules of a document: the last case of a list, the case list a skill
with two outcomes needs, the coverage of the declared dependencies, the existing checks. The
duplicate rule is read at the operation too (decision 5: "An operation that would create a
duplicate is refused"). The independent review measured it on its own sample: 19 of 12,537
patches of several operations are refused by T12 alone for a wrong atom or an unknown name
that a later operation of the same patch removes. No such patch is useful, and none is in the
generated test space.

**3. What an origin must be.** Decision 5 says "Every existing artifact is an origin
document". Two things narrow it.

*It must pass the checks.* As first built, a lineage opened on any document the IR loads, and
on 27 of the 1,010 stored documents every patch was then refused, the empty one too: 24 write
`problem.rewards` in another text than the interface gives, 2 are canonical artifacts with
keys the written form does not have, 1 holds a parameter value. None is a result of T10 or
T11. The rule now: an origin must pass the final checks of decision 7 against its own
interface, and `open_lineage` refuses it by name otherwise. So every lineage that opens
accepts the empty patch.

*Its cases must be in the written form.* The operations write an atom and a distribution in the
canonical JSON of the IR and compare what is written with it. The IR also loads an atom of a
predicate without arguments that is written without the `args` key. On a built origin with
such an atom the returned inverses did not give the bytes back, a returned merge was refused,
and a narrowing created a duplicate (found by the independent review in its closing read; the
first two versions had it). The rule now: `open_lineage` refuses, with the reason
`not_canonical`, a document with a top-level key other than `domain` and `problem`, or a case
with a key other than `when` and `distribution`, or an atom or a distribution that is not the
canonical JSON of its own parse. All 14,657 cases of the 1,010 stored and 14 base documents
are in that form, so no document is refused for this reason.

The written projection of the loaded model (`written_document(*accept(document))`) opens in
both situations (measured on all 27, and on the built origin). So decision 5's sentence holds
for the written document of every model the IR loads, and not for every stored text.

**4. A case that holds an atom twice at the origin.** Decision 5 allows it in an origin and
refuses an operation that would create one. No stored and no base document holds one (0 of
1,024). Two things were left open, and the first version got both wrong on a built origin
(found by the independent review and by the main session's probe):

- the duplicate rule reads the atom an operation adds. `narrow_case` and `split_case` are
  refused exactly when the atom they add is already in the addressed case, and `add_case` when
  its own list repeats an atom. A duplicate that the origin already holds does not refuse
  them; a split copies it into the new case, which is inherited and not created;
- `widen_case` of an atom that the case holds more than once is refused, with the reason
  `duplicate`: its inverse would have to create a duplicate, and the operation carries no
  occurrence number. Such a case can still be removed, restored, moved, split, narrowed with
  another atom and given another distribution.

**5. The inverse of `restore_case`.** Decision 7's table gives "`remove_case`, or
`merge_cases`". Built: `merge_cases` when the tombstone records a merge and the merge
condition holds in the document after the restoration (the kept case directly after, its
atoms among the restored case's); `remove_case` otherwise. The first version returned the
merge without the second half of the condition, and that inverse was refused when the kept
case had been narrowed since (the blocking finding of the review). The property that is
tested on every step of every sequence: an inverse that `apply` returns is accepted at the
head its patch's commit gives, and gives the bytes and the live ids back.

**6. The id map has four lists.** Decision 5 names three (kept, created, retired). A restored
id is none of them, so the map has a fourth, `restored`. The map is stored with the entry and
checked against the replay, as decided.

**7. Typed reasons as built.** Beside decision 7's classes: `drop_keys` (a `remove_case` that
names a key the removal does not empty, or a key twice); a `restore_case` whose following case
is retired, reported as `missing_address`; `existing_check` for whatever steps 1 and 3 of the
validation refuse without a class of their own; `bad_dependency_form`; `not_canonical` (point
3); and three for the log: `stale_head`, `log_mismatch`, `unknown_format`. The set is closed
and listed in the module. Every field of every operation is checked to have its declared type
before the entry id is computed, and a text that does not encode in UTF-8 is not a text of the
module, so a patch is refused with a reason and never by an error of the encoder. A document
the IR loads and the graph refuses by name (Amendment 4) is `existing_check`. A stored log that
is not one this module wrote is refused with `log_mismatch`, whatever is wrong in it: a missing
or unknown key, an operation that is not in the written form, a stamp of another shape, a
replay that is refused. An operation name that is a text and not one of the known names is
`unknown_operation`. The loader raises nothing else; this rests on the typed checks and is
tested by spoiling a valid log at each of its paths. Three inputs that only Python code can
give are outside this: a position with thousands of digits, a first argument that is not a
lineage, and a stamp that is not a stamp (refused as a `TypeError` at the call).

**8. Where two digests live.** The head of a log starts as the origin's `structure` digest, so
`structure_digest` is in `pomdp/patch.py`, and `nominal_digest` joins it in S2b, where
`apply` must say which of the two a patch changes. `pomdp/bundle.py` adds the other three. The
`structure` digest leaves out a parameter value when a document has one (decision 2: "No
parameter value"), and an absent parameter list stays absent in it. The content digest of a
case is the graph's (`pomdp.graph.case_digest`); the patch module has no second one.

**9. Free parameters.** `apply` returns the change in the number of parameters that some
probability of the document names. The rule of T10 and the score of T11 count the declared
parameters. The two differ only for a parameter that is declared and named nowhere. Which
count a score uses is T13's decision; T12 reports the one above and the declared list is in
the document.

**10. History as built.** A local change, a removal and a restoration add their entry to the
history of the addressed case; a split to the new case, which records `split_from`; a merge to
the dropped case, whose tombstone records `merged_into`. The general case of a split and the
kept case of a merge keep their content and get no entry: the event is found from them
through `split_from` and `merged_into`. The history is rebuilt from the log and is not hashed,
so a later phase can read it differently without changing an id.

**11. Smaller choices.** An empty patch is accepted and committed like any other: the document
is the same and the head moves. `commit` runs the operations again and takes the entry and the
next state from that run, so a record that is stale or not from `apply` cannot enter the log.
The operations and the stamp copy what they are given, so a committed entry cannot be changed
through a list the caller still holds. A stamp checks itself when it is made (texts, one of
decision 8's three statuses, pairs of texts), an entry is stored as `committed`, and a refit is
recorded as `provisional` or `committed`: a rolled-back attempt belongs to the run's record
and not to the log (decision 8). So every lineage the functions build loads again from its
JSON. A restored lineage is loaded with one fixed load stamp, since the origin's stamp is not
in the log.

**The generated test space as built** (decision 11). Three things differ from its wording, and
none moves a budget:

- a sequence draws an operation kind first and then takes the first accepted candidate of that
  kind in a seeded order, where decision 11 says "one operation drawn from the accepted single
  operations". Listing every accepted single operation at every step would validate every
  candidate at every step. The kinds are so drawn evenly, and the operations are not;
- the seeds inside a sequence are drawn from the sequence's own `random.Random`, which is the
  one of the seed rule. No other source of randomness is used;
- each sequence is also stated as one patch at the origin, with the ids the walk created
  written as `new:<i>`. This is how patches of several operations are in the generated data
  for items 7 and 9, with no new budget row.

`restore_case` has no accepted candidate at an origin, where nothing is retired. It is tested
after committed removals, inside the sequences and on built examples. The sequences of two to
five steps do not reach the situation of point 5: of the 180 restorations of a merged case in
the opt-in sequences, none has a removal as its inverse. It is covered by built examples in
the suite and by the independent review's own longer walks (749 such restorations, 8 with a
removal as inverse, none refused).

**Not built in S2a:** the last row of decision 5's table (`equivalent_on_instance`) and which
of `nominal` a patch changes; both are in S2b.

### Amendment 7 — which rules hold after every operation, `replace_skill` and the identities, the only outcome of a skill, and corrections to Amendment 6 (2026-12-22, with the first part of S2b)

Found while the first part of S2b (the operations on a skill and on the model, `replace_skill`,
the `nominal` digest, the 13 known repairs) was built and reviewed. No gate row and no
threshold is changed. Points 1 to 3 narrow or fill the accepted text and are listed for the
owner's review, the first one first. Points 4 to 7 say how smaller things are built.

**1. Which rules of a document hold after every operation of a patch.** Decision 7 says "Only
the final document must be valid", about a skill that goes from one outcome to two. The
independent review of this subtask found two defects with one cause. Accepted patches had a
returned inverse that was refused (seven built cases, and 18 of the stored answers of T10 and
T11 entered as they are written). And 55 stored answers that T10 had committed were refused in
their stored order. The cause is general. The inverse of a patch is its operations' inverses in
reverse order, so it walks the same states backwards. A rule that every intermediate document
keeps is kept by the inverse as well. A rule that one operation enforces at its place and
another operation may break is not: the inverse then meets it on a document the patch was
allowed to make. So the rules are of two kinds.

*After every operation.* Each operation that can break one of these checks it and refuses at
its own index:

- a written skill holds its two required keys, `preconditions` and `outcome_label`;
- every element is well formed against the interface: a declared predicate with its arity and
  argument types, no wildcard in a positive precondition or a positive effect, no hidden
  predicate in a precondition, no effect on a static predicate, a symbol of the channel;
- every parameter a probability names is declared;
- every label a case names is a declared outcome of its skill, or its nominal label when the
  skill declares none;
- when a skill declares outcomes, its nominal label is one of them;
- no effect group holds a literal both added and deleted.

So a `replace_skill` body is held to all of them at its place; `add_outcome` into a skill that
declares no outcome must name its nominal label; `remove_parameter` and `remove_outcome` refuse
what is in use; `restore_case` checks the labels and the parameter of the case it restores; and
`drop_keys` may not name `preconditions`.

The same holds for the lineage: after an operation and its inverse the document, the live ids,
and the node, the content and the follower of every tombstone that existed before are what they
were. The closing read found the one operation that broke it (point 2). One thing is not kept:
a tombstone's record of the merge that retired its case is lost through a `replace_skill` with
`ids` and its inverse. A later restoration of that case then returns a removal as its inverse
where it returned a merge before; the bytes and the ids are the same.

*On the final document only.* The case list a skill with two or more outcomes needs, the last
case, the coverage of `depends_on`, the interface, and the existing checks as a whole.

T12's duplicate rule is unchanged and is still not applied to a body. Its consequence is the
one Amendment 6, point 4, gives for an origin: an element a body holds twice cannot be removed
alone, and a `remove_outcome` whose effects hold one effect twice is refused `duplicate`,
because the inverse would have to add a duplicate.

A patch is therefore written in an order: a parameter is declared before it is named and
removed after its last use; the first outcome a skill declares is its nominal one; one outcome
to two is `add_outcome` and then `add_case`, as decision 7 says. This narrows "Only the final
document must be valid" to the second kind of rule; Amendment 6, point 2, had already done so
for operands. Every rule of the first kind is one T10's validation enforces on a final
document, so gate item 8 is unchanged on single candidates. On a patch of several operations
T12 can refuse an order that T10, which reads the final document only, accepts. Three shapes
that T10 accepts are refused in every order. A patch that removes a parameter that is in use
and adds it again: T12 has no operation that changes the prior or the place of a parameter in
use. And a patch whose earlier operation is superseded by a later one, a skill replaced twice
or the hidden prior set twice, when the superseded operation breaks a rule: T12 checks every
operation. None of the 1,103 stored answers has one of these shapes.

*The stored answers.* The six stored runs of T10 and T11 hold 1,103 round patches; T10's
validation accepts 1,072. Entered in their stored order, 73 of the 1,072 are refused (55 remove
a parameter before the `replace_skill` that stops naming it, 18 name a parameter before its
`add_parameter`). The function `operations_from_t10` reads a stored patch and gives its
operations in the normal order: parameter additions, skill replacements, the hidden prior,
parameter removals. It changes the order of 95 patches. In that order every one of the 1,072
gives the bytes of `pomdp.repair.apply_patch`, every returned inverse gives the bytes and the
live ids back, and the 31 patches T10 refuses are refused. For a patch that names one parameter
in two operations the function keeps those operations in their stored order beside the
additions; the confirmation read showed that this order can be refused where the stored order
or another order is accepted. No stored answer names a parameter twice, and the rule for this
shape is on the cleanup list of S4 (the T12 log). So decision 7's sentence "`replace_skill`
stays valid for the stored T10 and T11 answers" holds through this function, not for the stored
order.

**2. What `replace_skill` does to the identities.** Decision 5's table of events does not name
it. As built: a `replace_skill` retires every live case of every decision-list node of the
skill, each with the tombstone a deletion gives it, and gives each case of the new body a new
id `<entry id>.<i>.<k>`, with `i` the index of the operation in its patch and `k` counting the
cases of the new body, node by node and in written order. A case of the new body equal in
content to a retired one still gets a new id (the table's row "a new case equal in content to a
deleted one, not a restoration"). The inverse must give the old ids back (decision 5, "What an
inverse restores"), so the operation has an optional field `ids`: for each node of the body,
the retired ids its cases take, each checked against its tombstone's content. The ids of a node
must name a list as it was retired: the tombstone of each is followed by the next named id, and
the tombstone of the last by none. Without this rule a replace could restore a case that an
earlier removal had retired, and the inverse, which retires it again with another follower, was
refused or gave other bytes (the closing read's finding; three built cases). The inverse
`apply` returns is a `replace_skill` with the old body and the ids that were live, and the
inverse of that one restores in the same way. In JSON the key is written only when the field is
set, so a stored answer of T10 or T11 reads as it is and gets new ids. The cases a
`replace_skill` creates cannot be named by `new:<i>` inside the same patch. Named elements of
the skill have no id; the entry is added to the history of each of them, before and after.
T12's duplicate rule is not applied to a body, so that a stored answer that holds a duplicate
replays; the body must be in the written form (point 4): a body T10 accepts and that writes a
literal without its `args` key is refused `not_canonical`, a reason of T12 alone that gate item
8's sentence, which is on candidates, does not name. None of the stored answers is refused for
it. A single case a `replace_skill` retired is restored by `restore_case` under S2a's rule,
from the last case backwards.

**3. `remove_outcome` of a skill's only outcome.** Decision 7's row says the operation is
"valid only when no case names the label and it is not the nominal one". Taken to the letter
this contradicts two gate items when the nominal outcome is the only one the skill declares.
The result of the removal is a skill without named outcomes, which the IR loads and T10's
validation accepts, so T12 would refuse alone for a reason other than its duplicate rule (gate
item 8). And `add_outcome` of the nominal label into a skill without named outcomes is
accepted, so its returned inverse would be refused (gate item 7). The row is read as: not the
nominal one while the skill declares another outcome. When the outcome is the only one, the
removal is valid; the skill is then written without a named outcome (`outcomes` left empty, or
the key dropped with `drop_keys`), `outcome_label` and the plain effect list are not touched,
and the inverse is `add_outcome` at position 0 with the removed effects. With point 1,
`add_outcome` into a skill that declares no outcome must name its nominal label. The gate rows
are unchanged.

**4. The written form covers every list an operation addresses.** Amendment 6, point 3, read
the decision lists. With the operations of this subtask the rule covers the preconditions, the
negative preconditions, the effects, the outcomes and `depends_on` of a skill, the parameters
and the hidden prior: each element must be the canonical JSON of its own parse, and an origin
that writes one otherwise is refused `not_canonical`. Measured before any operation was
written: none of the 1,010 stored, the 14 base and the 13 injected documents is refused by the
extension (4,577 preconditions, 4,544 negative preconditions, 1,351 effects, 5,907 outcomes,
4,084 parameters and 1,046 prior entries read; no document declares `depends_on`).

**5. Gate item 8 on the new kinds.** The candidates with no document (Amendment 6, point 1)
are, for the new kinds, only the removals that name a key they do not empty or a required key.
A removal of an outcome or a parameter that is in use does give a document, the plain removal:
the test gives it to T10's validation, which must refuse it too. A removal checks its own
`drop_keys` before the rule "in use", and `drop_keys` may name only a key that is optional in
the written document.

**6. Corrections to Amendment 6, point 7** (from the independent read of S2a's last change,
made after its commit; no blocking finding). The sentence "a document the IR loads and the
graph refuses by name is `existing_check`" holds at open only: `open_lineage` checks the
reserved scope names itself, and an error of the graph builder met in `apply`, `commit` or the
replay of a log is not turned into a refusal. A stamp's texts are texts of the module (they
must encode in UTF-8), in the constructor and in the reader. The two digest functions called
directly (`structure_digest`, `entry_id`) are outside the typed entry points: on a text that
does not encode they raise the encoder's error.

**7. Smaller choices, as built.** The sign of a precondition or an effect is the field
`positive`. `set_hidden_prior` holds the whole list, as T10's operation does, and `None` for an
absent key. `add_parameter` carries an optional `note`, beyond decision 7's row, so that the
removal of a noted parameter has an inverse that gives the bytes back. The typed reasons added:
`wildcard`, `hidden_precondition`, `static_effect`, `added_and_deleted`, `outcome_in_use`,
`parameter_in_use`; an unknown skill and a removal of something that is not there are
`missing_address`, an unknown label or parameter `unknown_name`. `bad_dependency_form` is
reached by no operation: a malformed pattern is refused as an operand first. A named element's
history is kept under an address made of its skill, its kind and its content. `nominal_digest`
sorts the problem's `init` and goal as well and leaves the domain's name out. S2b is delivered
in two parts, each reviewed and committed on its own; the adapter to
`shared.versioning.ModelPatch`, `equivalent_on_instance` and gate item 11b on the results are
the second part. The sequences over all kinds are a second set (purpose `seq-all`, the same
counts), so decision 11's budget row for sequences is run twice. Two generated sets were added
after the review's findings, to cover the defects it found: the same sequences as one patch in
a seeded shuffled order (purpose `seq-all-shuffle`), and a `replace_skill` with one other
operation in one patch, in both orders (purpose `mend`, the first 12 candidates per base model
and kind by default, the first 400 in the opt-in run). They add to the test space of decision
11; no row, seed or budget that existed is changed. The stored round patches of T10 and T11 are
read as regression data (four runs by default, all six in the opt-in run).

### Amendment 8 — the record of a committed entry and the equivalence report, as built (2026-12-22, with the second part of S2b)

Written with the second part of S2b (the adapter of decision 8, `equivalent_on_instance` of
decision 5, gate item 11b on the results of accepted operations). No gate row, budget or
threshold is changed. The two points say how things the accepted text names are built; the
second holds one choice listed for the owner's review.

**1. The record of a committed entry.** Decision 8 says an adapter produces a
`shared.versioning.ModelPatch` record "(target, rationale, versions)" from a committed entry.
As built, `model_patch_record` gives one record per entry:

- the versions rise by one per committed entry: with `k` the position of the entry in the log
  and `r`, `label` the revision and the label of the stamp the lineage was opened with,
  `from_version` is `r + k` and `to_version` is `r + k + 1`, both with that label. A committed
  inverse and an empty patch are entries and count. A refit is not an entry and does not;
- `target` names what the entry's operations address, each once, in the order of first
  appearance, joined by "; ": `skill:<name>` for an operation on a skill or on one of its
  decision lists, `parameter:<name>`, `hidden_prior`, and `model` for the empty patch. An entry
  with several targets is one record;
- `rationale` is the evidence text of the patch's stamp, or its source when the evidence is
  empty; `applied` is true; `tags` hold the entry id, the source and the version text of the
  stamp, and the name of each operation in order.

The class is not changed and nothing is added to a trace schema. Nothing calls the adapter yet;
where a record enters a trace is decided with the closure (T15). Two limits the independent
read named: the stamp a lineage was opened with is not part of the log, so a log read back
without it gives records that count from the default stamp; and the model loaded from a
lineage's document carries the opening stamp at every head, so no loaded model carries the
version a record names. A model is identified by its digests (decision 2); how the version of a
bundle and the versions of these records meet is decided with the bundle's use in T15.

**2. `equivalent_on_instance`.** The last row of decision 5's table of events ("two cases equal
in meaning on the instance, written differently") is built as a report by case id: the pairs of
live cases of one decision list with different content digests whose own written conditions
hold on exactly the same evaluation points and whose distributions are equal as written. The
evaluation points are those the activity of a case reads (Amendment 5): for an outcome list, a
state of the given set with a ground action of the skill whose step is executed; for an
observation list, a next state such a step gives with positive probability, with its action. A
case's own condition is its atoms, not its context. The later case of a reported pair is never
selected on the instance. Like the activity, the report is computed from the graph on demand
and is not stored in it; the graph, its digests and its JSON are unchanged. Cases with equal
content are `duplicate_of`'s and are not reported here.

Three choices, as built. Two cases whose conditions hold on no evaluation point and whose
distributions are equal are reported, because their conditions hold on the same, empty, set;
two such cases with different distributions are not reported, although no step of the instance
tells them apart either, and the activity reports each of them `unreached`. (The independent
read built one: a case added in front of a list cut the reachable states from 19 to 2, and two
unrelated later cases were reported as a pair.) This is the reading for the owner's review: the
report follows the written rule, and a learner that wants every pair the instance cannot tell
apart must read the activity as well. A list with fewer than two cases, or with no evaluation
point, gives no pair. And which next states have positive probability is read from the graph's
own parameter values (the declared value or the mean of the prior), where the edge view uses
stand-in values; on every model tested the two give the same pairs.

### Amendment 9 — a row of the cost table that does not hold, and the bundle and the derived twin as built (2026-12-22, with S3)

Written with S3 (the three digests, the bundle with its check and its manifest, the four
properties of a policy, the derived twin). Point 1 is a finding against the accepted text and
against a sentence of gate item 12. It is for the project owner's decision: no gate row is
changed here, and item 12 is not reported as met on that sentence. Points 2 to 4 say how things
are built.

**1. A rewrite that keeps the meaning does not always keep `planning`.** Decision 2 says so
three times: in the rule of validity ("a rewrite that keeps the meaning ... keeps it: no new
solve is needed"), in the row "A rewrite that keeps the meaning" of the table "What a change
costs" (`support` same, `planning` same, policy valid), and gate item 12 repeats it ("a rewrite
that keeps the meaning keep[s] validity"). Decision 4 defines the same meaning on an instance
as the equal joint distribution of next state and observation for every reachable state and
ground action. With that definition the claim is false, and the generated tests of S3 found it.

The case, rebuilt by the main session on the jam model: a split of the first case of
`CooperateOpen/observation/status` on `not at(partner, handle_right)`, with another symbol in
the new branch. The skill requires `at(partner, handle_right)` and moves no one, so no executed
step selects the new case, and the joint is equal on every reachable state and ground action.
The compiler writes an observation row for every action and every listed state, whether a step
of that action reaches the state or not. The two tables differ in 20 of the 532 observation
rows, none of which a step reaches (257 rows are reached). So `planning` is new and the policy
is reported not valid, while no step can tell the two models apart and a solved policy would
still be right.

How often, on the generated results (the mixed accepted operations of S2a and S2b, classed by
the reference evaluator and not by a digest): by default 4 of the 60 results that keep the
meaning, one each on four of the six base models; in the opt-in run 137 of 1,477, on thirteen
of the fourteen base models. The independent read rebuilt the class on its own classification
of the default results and on the wedge model, with the same cause. In 15 of the 137 the
unreached row emits a symbol the tables did not list, so `support` moves as well and an alpha-
vector policy is no longer compatible. Every such result is on an observation list. A rewrite
of an outcome list that keeps the meaning keeps the tables (the built row of the table holds),
because the compiler writes transitions from reachable states only.

What stays as accepted: the `planning` digest (the tables as the solver reads them) and the
rule of validity (equal `planning` digests). The rule is sufficient and not necessary: it never
accepts a policy solved from other planning content, and it can ask for a new solve that was
not needed. That errs on the safe side, and a new solve of a model of this size is cheap.

What is proposed for the owner's decision, and not applied: the three sentences are read on the
planning content and not on the meaning, that is "a rewrite that keeps the planning content
keeps validity"; a rewrite that keeps the meaning on the instance keeps validity when it
changes no observation row, reached or not. The other way, a `planning` digest that leaves out
the rows no step reaches, would make the digest depend on a reachability computation, would not
help where `support` moves, and is not proposed.

As built, the tests state what is measured. The built row on the observation list asserts
`planning` new and valid no, and the cause (equal joint; equal transitions, rewards, initial
belief and lists; every observation row that differs is reached by no step). On the generated
results the class is split by the reference evaluator: where the observation of every action in
every listed state is equal, the table's row is asserted as written; where it is not, the test
asserts `planning` new, valid no and the same cause, and the counts are pinned.

**2. The `planning` digest.** Decision 2's row lists its content; as built it is the sha256 of
those keys of the tables' JSON form (the three lists, `T`, `Z`, `R`, `b0`, the terminals and
the discount). The `model` block is left out, as the row says, and so is the `format` tag,
which is not planning content. The `declarations` digest keeps the declaration order.

**3. The bundle and the properties of a policy.** The members `check_bundle` checks are the
tables (current when a fresh compilation of the IR pair has the same `planning` digest), a
hand-written twin (accepted only for the `nominal` digest it was checked against) and a policy.
A policy that is not compatible is always refused. A compatible policy that is not valid, or
whose validity is unknown because no solved-from digest is given, is refused unless an
experiment is named, and is then reported `stale_policy` with that name; the name opens no
other door. Quality is reported as recorded only for a valid policy. Compatibility of a QMDP
policy is on states and actions (decision 2, property 1), so the row "the lists change" of the
cost table, which says not compatible, holds for an alpha-vector policy and not for a QMDP
policy when only the observation list changed. `check_bundle` does not compare the written
document it is given with the IR pair; that check is added in S4 (Amendment 10, point 1: the check is on loading, not on the bytes). Validity and quality are
computed from the digests alone and do not look at compatibility; the bundle check refuses a
policy that is not compatible before it reads them. The manifest is a new JSON value with its
own format tag; it is written into no existing artifact, it records and does not check, and it
holds the problem's digest as the artifacts record it (so the module imports `problem_digest`
and the number type from `pomdp.compile`, beside the two names "Implementation, after
acceptance" gives).

**4. The derived twin.** `derived_applicable` and `derived_successor` are evaluated from the
canonical graph with the graph's own node evaluation: the `applicable` node, and the `next`
nodes of the observable fluent predicates with `executed` true and the outcome fixed at the
nominal label. The twin supplies the values of the command, of static predicates and of the
current nodes of observable fluent predicates, and refuses by name a node that would need a
hidden value. An action that is not applicable has no successor: it is refused by name. The
twin answers for the call it is given and does not check that the call is a ground action of
the instance (an object of another type in a parameter is not refused); validation of a call
stays with the domain's own code, as decision 3 says, and with T15.

### Amendment 10 — the document of a bundle, the decomposer, the reader of a stored patch and the results file, as built (2026-12-22, with S4)

Written with S4 (the cleanup list of the T12 log, the decomposer of decision 7, the results
file of the gate). Point 1 corrects a sentence of Amendment 9. Points 2 to 4 say how things are
built. No gate row, budget or threshold changes.

**1. The document of a bundle.** Amendment 9, point 3, said that `check_bundle` does not
compare the written document it is given with the IR pair and that the check is added in S4.
The check first written for it (equal `structure` digests of the given document and of the
written form of the pair) is wrong, and the tests showed it before any code was kept: the
written document is not a function of the IR pair. A key that holds an empty list or an empty
object on one side and is absent on the other gives different bytes (decision 7) and the same
loaded pair. Of the 489 documents the bundle tests read on the six default base models (the six
origins and 483 results of accepted operations), 16 results hold such a document: a removal
without `drop_keys` that empties `negative_preconditions` (14) or `outcomes` (2). In the opt-in
run it is 42 of 8,767 documents on the fourteen base models: `negative_preconditions` 30,
`outcomes` 3, an empty `observation_cases` object 3, and 6 where a removal dropped the key
`effects` and the written form writes `"effects": []`. No other difference occurs, and every
origin document is the written form of its pair. So the member `document` is checked on
loading: the document, loaded afresh, must give the bundle's pair. The domain part is compared
by the `structure` digest of the two written forms (no stamp, no parameter value), and the
problem by its digest (the independent read showed that the `structure` digest alone would
accept a document with another goal, discount, initial state or problem name). The member is
checked first, a document that does not load is refused the same way, and a named experiment
does not open this door. The `structure` digest that the report and the manifest give stays the
given document's own. It follows that `structure`, which decision 2 defines on the written
document, can differ between two documents of one model: equal `structure` digests show the
same written model, and different ones do not show different models. The bundle module loads a
document with the loader `pomdp.patch` uses (`pomdp.generation.accept`, taken through
`pomdp.patch`, which does not list it among its exports), so the `pomdp` modules its import
statements name are those S3 listed; the independent read notes that this passes the existing
imports test without being seen by it.

**2. The decomposer** (decision 7, "A decomposer rewrites a `replace_skill` as a sequence of
the operations above when one exists with the same bytes"; decision 11, "Reported, not gated").
`pomdp.patch.decompose(lineage, operation)` is one fixed rule and not a search: it compares the
skill as it stands with the skill the replace writes, part by part (the plain effects, the
outcomes, the nominal label, each decision list with its cases matched by content, then by
atoms, then by one atom of difference, the effects of each outcome, the preconditions), writes
the operations in one fixed order, applies them, and returns them only when the bytes equal the
replace's. Cases that are matched keep their ids. Otherwise it raises with one of seven
reasons: not a replace; a replace with `ids`; the replace itself is refused; the outcomes both
bodies declare stand in another order (no operation moves an outcome); an empty list on one
side where the other has no key (no operation writes or drops an empty key without an element);
the sequence is refused; the sequence gives other bytes. So the share it rewrites is a lower
bound of the share a sequence exists for. On the stored round patches that T12 accepts:

| | Default (four runs) | Opt-in (six runs) |
|---|---|---|
| Round patches T12 accepts | 265 | 1,072 |
| `replace_skill` operations in them | 294 | 1,153 |
| Rewritten with the same bytes | 168 | 865 |
| of them, a body that is unchanged (no operation) | 0 | 53 |
| Operations written, in all | 317 | 1,588 |
| Not rewritten: an empty key | 111 | 273 |
| Not rewritten: the sequence is refused | 15 | 15 |

No sequence the rule built gave other bytes, on the stored rounds, in the main session's probe
(400 replaces built from walks of one to four accepted operations, all rewritten) or in the
independent read's (12,158 accepted replaces of its own generation, 7,906 rewritten, no
problem). Two shapes make up the rest. An empty key: a stored skill holds `"effects": []` and
the replace writes outcomes and no `effects` key (every one of the 111 default cases is this
key). A new nominal label: a skill without outcomes gains outcomes under another nominal label,
the rule adds the old label first to keep rule J4 of Amendment 7, and the next step is refused.
The main session's own probe, which is not a test: with the empty-key check switched off in the
probe's process, the rule's sequence is accepted and loads to the same model as the replace in
83 of the 111 default cases, with other bytes, and is refused in 28. Read on the loaded model,
the rule then rewrites 251 of the 294 default replaces; read on the bytes, as decision 7 asks,
168. What this says about the grammar is for T14, whose answers are written in these
operations: a whole-skill answer of the stored runs often has no equal-byte form in them, and
mostly for a reason that does not touch the model.

**3. The reader of a stored T10 patch** (`operations_from_t10`; Amendment 7, point 1). Two
statements of its docstring are corrected, with rows that pin them: for a patch that names one
parameter in two operations the normal order does not keep the rules of every intermediate
document, so such a patch can be refused where its stored order is accepted (no stored patch
has this shape). And the reader now refuses, with `ValueError` as for every other malformed
input, a patch that is not a list, a number that is not finite anywhere in an operation, an
empty parameter name and an empty skill name of a `replace_skill`; before, these were read and
refused later, or raised another error. The counts of the stored rounds are unchanged.

**4. The results file of the gate.** `python -B -m tests.t12_gate --regenerate WORK --full
[--jobs N]` runs each T12 test module alone in a subprocess, in the default mode and with
`MAAOS_T12_FULL=1`, and writes `WORK/gate.json`: per mode and module the number of tests, the
number skipped, the outcome and the module's own report. No time, path or host name is in the
file, and it does not depend on the number of jobs. The committed copy is
`docs/thesis/results/t12/gate.json`; `tests/test_t12_results.py` pins its sha256 and reads from
it the format, both modes, every module with the outcome `OK`, and a set of default numbers.
The test reads the file and runs no module: that the file regenerates is checked by running the
command, which is opt-in.

## Acceptance of the phase as delivered (project owner, 2026-12-22)

The project owner reviewed pull request #51 and accepted phase T12 as delivered, with the
limits the running record lists and with Amendments 1 to 10. The decisions:

| # | Subject | Decision |
|---|---|---|
| 1 | The validity of a solved policy (Amendment 9, point 1) | Accepted as built: the conservative mechanism on the `planning` digest. A policy is valid when the `planning` digest it was solved from equals the current one |
| 2 | The verdict of gate G-C | Kept as measured and recorded. The original condition of item 12 ("a rewrite that keeps the meaning keep[s] validity") is not reported as passed, then or afterwards. The measured results and the committed results file stay unchanged |
| 3 | The requirement from here on | Revised and approved by the owner: a rewrite that preserves the planning content preserves the validity of a policy. Equality of meaning alone does not guarantee identical compiled planning content |
| 4 | The rules that hold after every operation of a patch, the requirements on the written document, and the limits of the patch grammar (Amendments 6, 7 and 10) | Accepted |
| 5 | The decomposer (Amendment 10, point 2) | Its current results are accepted. It is not extended merely to convert the whole history of stored rounds |
| 6 | Carried into T15 | The synchronization of the model version, and a verified association of a solved policy with the planning artifact it was solved from |
| 7 | Carried into T13 | Evidence coverage, the identifiability of a dependency, and candidate structures that the evidence cannot tell apart |
| 8 | Reopening T12 | The implementation is not reopened unless a genuine correctness defect is found |
| 9 | The next phase | T13 is not started. The project instructions and the development workflow are reviewed and updated separately before the next phase |

**What decision 3 changes in this text, and what it does not.** Three sentences of decision 2
say that a rewrite that keeps the meaning keeps the `planning` digest and so the validity of a
policy: the rule of validity, the row "A rewrite that keeps the meaning" of the table "What a
change costs", and the parenthesis of gate item 12. From here on each is read with "preserves
the planning content" in place of "keeps the meaning". The row of the table then has two cases,
both measured in S3:

| Change | `nominal` | `structure` | `support` | `planning` | Twin | Policy compatible | Policy valid |
|---|---|---|---|---|---|---|---|
| A rewrite that preserves the planning content | same | new | same | same | same | yes | yes |
| A rewrite that keeps the meaning and changes observation rows no step reaches | same | new | same, or new when such a row emits a symbol the tables did not list | new | same | yes, or no for an alpha-vector policy when `support` is new | no |

The original sentences stay in the text as accepted on 2026-12-21, each with a pointer to this
section. The verdict of gate G-C is not restated: on the condition as written, item 12 was not
met on that sentence (4 of 60 results that keep the meaning by default, 137 of 1,477 in the
opt-in run), and the record says so.

**What decision 4 accepts, by amendment.** A fixed set of rules holds after every operation of
a patch, and an operation that would break one is refused at its own index (Amendment 7). An
origin document must be in the written form, and every addressed list is written in one form
(Amendments 6 and 7). The written document is not a function of the IR pair, so the `structure`
digest can differ between two documents of one model, and the document of a bundle is checked
on loading (Amendment 10, point 1). The grammar has no operation that moves an outcome, and
none that writes or drops an empty key without an element; `remove_outcome` and `replace_skill`
are read as Amendment 7 says.

**What is carried into later phases.**

- T15, the model version: the version a patch record names is carried by no loaded model, and
  the stamp a lineage was opened with is not part of its log (Amendment 8, point 1). How the
  version of a bundle, the versions of the patch records and the stamp of a loaded model meet
  is decided and built with the closure.
- T15, a policy and its planning artifact: the `planning` digest a policy was solved from is
  stated by whoever builds the bundle, and no stored policy file records it (a stored policy
  carries the domain and problem digests of its `model` block). The closure makes this
  association verified.
- T13: for each candidate dependency, what the evidence covers; whether a dependency can be
  identified from it; and candidate structures that the evidence cannot tell apart, reported as
  a class.
