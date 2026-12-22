"""The model bundle of ADR T12 (decision 2) and the derived deterministic twin (decision 3).

Pure functions on immutable values; nothing here writes a file (a manifest is a value).

- The five digests (decision 2, the table). `nominal_digest` and `structure_digest` are
  `pomdp.patch`'s; `declarations_digest`, `support_digest` and `planning_digest` are new here.
  Each is the sha256 of a canonical JSON projection (sorted keys, no spaces). None is
  written into an existing artifact format.
- The four properties of a policy, reported separately: `compatibility`, `executability` (a
  property of one decision: a function of the policy, the tables, a belief and the allowed
  calls), `validity` and `quality`. `AlphaVectorPolicy.check` is not called to decide any of
  them.
- `Bundle`, `check_bundle` (first checks that the document loads to the bundle's IR pair: the
  domain part by the `structure` digest of the two written forms, which holds no stamp and no
  parameter value, and the problem by `pomdp.compile.problem_digest`; raises `BundleRefused`
  naming the stale member and the two digests that differ), `manifest` and `check_manifest`.
- The derived twin: `observable_state`, `derived_applicable`, `derived_successor`, derived from
  the canonical graph (the `applicable` node's local model, and the `next` nodes of the
  observable fluent predicates with `executed` true and the outcome fixed at the nominal label
  the `outcome` node carries), evaluated with `pomdp.graph.node_value`. No outcome case, no
  observation case, no goal, no belief and no hidden literal is read.

Imports: the standard library, `shared`, `pomdp.ground`, `pomdp.graph`, `pomdp.patch` (with
`LOAD_STAMP` and `pomdp.generation`'s `accept`, which `check_bundle` loads the document with; it
is taken through `pomdp.patch`, which imports it, so the module imports no other `pomdp` module),
`pomdp.compile` (`Tables` and `compile_tables`, to decide whether stored tables are current,
which is not a side of an equality; `problem_digest`, which the manifest records as the
artifacts record it, and `Number`, the type of a belief's entries), `pomdp.policy` and
`pomdp.qmdp`. Not `pomdp.reference` (the old side of gate item 13), `pomdp.repair`,
`pomdp.structure`, `pomdp.dbn` or `pomdp.fit`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import (
    Any,
    Collection,
    Dict,
    FrozenSet,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion

from pomdp.compile import Number, Tables, compile_tables, problem_digest
from pomdp.graph import (
    CommandModel,
    Graph,
    GraphError,
    NodeValue,
    OutcomeModel,
    node_id,
    node_value,
)
from pomdp.ground import GroundAction, Grounding, State
from pomdp.patch import LOAD_STAMP, accept, nominal_digest, structure_digest, written_document
from pomdp.policy import AlphaVectorPolicy
from pomdp.qmdp import QmdpPolicy

#: The format tag of a bundle manifest.
MANIFEST_FORMAT = "maaos-t12-bundle-manifest/1"
#: The keys of `Tables.to_json()` that the `planning` digest covers (decision 2, the table:
#: the three lists, `T`, `Z`, `R`, `b0`, terminals and discount; not the `model` block and not
#: the `format` tag).
PLANNING_KEYS = ("states", "actions", "observations", "T", "Z", "R", "b0", "terminals",
                 "discount")

# The states of a member in a report.
CURRENT = "current"
ABSENT = "absent"
VALID_POLICY = "valid"
STALE_POLICY = "stale_policy"

# The three values of validity (decision 2, property 3).
VALID = "valid"
NOT_VALID = "not valid"
UNKNOWN = "unknown"

#: The members `check_bundle` checks, in the order it checks them.
MEMBERS = ("document", "tables", "twin", "policy")
#: The `stated` side of a refused `document` member that does not load.
NOT_LOADABLE = "not loadable"


def _canonical(data: Any) -> str:
    """Canonical JSON: sorted keys, no spaces (the form of `pomdp.generation.canonical_key`,
    restated: this module does not import `pomdp.generation`)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(data: Any) -> str:
    return hashlib.sha256(_canonical(data).encode("utf-8")).hexdigest()


# ── 1. the digests ───────────────────────────────────────────────────────────────────────────
def declarations_digest(domain: DomainIR, problem: ProblemIR) -> str:
    """The `declarations` digest (decision 2): the types, the constants, the predicates with
    their fluent and observable flags, the channels with their symbols, the skills' names,
    parameters and parameter types, and the problem's objects, each in declaration order.
    Nothing else."""
    return _sha({
        "types": list(domain.types),
        "constants": [c.canonical() for c in domain.constants],
        "predicates": [{"name": str(p.name), "param_types": list(p.param_types),
                        "fluent": p.fluent, "observable": p.observable}
                       for p in domain.predicates],
        "channels": [ch.canonical() for ch in domain.observation_channels],
        "skills": [{"name": str(s.name), "parameters": list(s.parameters),
                    "parameter_types": list(s.parameter_types)} for s in domain.skills],
        "objects": [o.canonical() for o in problem.objects],
    })


def _lists_digest(states: Sequence[str], actions: Sequence[str],
                  observations: Optional[Sequence[str]]) -> str:
    data: Dict[str, Any] = {"states": list(states), "actions": list(actions)}
    if observations is not None:
        data["observations"] = list(observations)
    return _sha(data)


def support_digest(tables: Tables) -> str:
    """The `support` digest (decision 2): the three ordered lists of the tables."""
    return _lists_digest(tables.states, tables.actions, tables.observations)


def planning_digest(tables: Tables) -> str:
    """The `planning` digest (decision 2): the keys `PLANNING_KEYS` of `Tables.to_json()`, the
    JSON form a solver reads, without the `model` block and the `format` tag."""
    data = tables.to_json()
    return _sha({k: data[k] for k in PLANNING_KEYS})


@dataclass(frozen=True)
class Digests:
    """The five digests of decision 2."""
    declarations: str
    nominal: str
    structure: str
    support: str
    planning: str

    def to_json(self) -> Dict[str, str]:
        return {"declarations": self.declarations, "nominal": self.nominal,
                "structure": self.structure, "support": self.support,
                "planning": self.planning}


def digests(domain: DomainIR, problem: ProblemIR, document: Mapping[str, Any],
            tables: Tables) -> Digests:
    """The five digests of a model: `document` is its written document
    (`pomdp.patch.written_document(domain, problem)` for a model that exists only as an IR
    pair), `tables` its tables."""
    return Digests(declarations_digest(domain, problem), nominal_digest(domain, problem),
                   structure_digest(document), support_digest(tables), planning_digest(tables))


# ── 2. the four properties of a policy ──────────────────────────────────────────────────────
Policy = Union[AlphaVectorPolicy, QmdpPolicy]


@dataclass(frozen=True)
class Compatibility:
    """Property 1: the policy's ordered lists equal the tables' (states, actions and
    observations; states and actions for a QMDP policy) and its format is known. `reason` is
    empty when compatible."""
    compatible: bool
    reason: str
    tables_lists: str          # the digest of the tables' lists the policy is compared on
    policy_lists: str          # the digest of the policy's lists, computed the same way


def compatibility(policy: Any, tables: Tables) -> Compatibility:
    if isinstance(policy, AlphaVectorPolicy):
        mine = _lists_digest(policy.states, policy.actions, policy.observations)
        theirs = support_digest(tables)
        what: Tuple[str, ...] = ("states", "actions", "observations")
    elif isinstance(policy, QmdpPolicy):
        mine = _lists_digest(policy.states, policy.actions, None)
        theirs = _lists_digest(tables.states, tables.actions, None)
        what = ("states", "actions")
    else:
        return Compatibility(False, f"unknown policy format {type(policy).__name__}",
                             _lists_digest(tables.states, tables.actions, tables.observations),
                             "")
    if mine == theirs:
        return Compatibility(True, "", theirs, mine)
    differ = [w for w in what if tuple(getattr(policy, w)) != tuple(getattr(tables, w))]
    return Compatibility(False, f"the policy's {', '.join(differ)} differ from the tables'",
                         theirs, mine)


@dataclass(frozen=True)
class Executability:
    """Property 2, for one decision: compatible, and an action for the belief and the allowed
    calls. `action` is the chosen index when executable."""
    executable: bool
    action: Optional[int]
    reason: str


def executability(policy: Any, tables: Tables, belief: Sequence[Number],
                  allowed: Optional[Collection[int]]) -> Executability:
    found = compatibility(policy, tables)
    if not found.compatible:
        return Executability(False, None, f"not compatible: {found.reason}")
    try:
        action = policy.best_action(belief, allowed)
    except ValueError as error:
        return Executability(False, None, f"no action: {error}")
    return Executability(True, action, "")


@dataclass(frozen=True)
class Validity:
    """Property 3: `VALID` when the `planning` digest the policy was solved from equals the
    tables'; `UNKNOWN` when no such digest is given; `NOT_VALID` otherwise."""
    state: str
    solved_from: Optional[str]
    current: str

    @property
    def valid(self) -> bool:
        return self.state == VALID


def validity(tables: Tables, solved_from: Optional[str]) -> Validity:
    current = planning_digest(tables)
    if solved_from is None:
        return Validity(UNKNOWN, None, current)
    if not isinstance(solved_from, str):
        raise TypeError(f"a planning digest is a text, not {type(solved_from).__name__}")
    return Validity(VALID if solved_from == current else NOT_VALID, solved_from, current)


@dataclass(frozen=True)
class Quality:
    """Property 4, as recorded in the policy and nothing computed here. `known` only for a
    valid policy; otherwise the recorded numbers are not reported as applying to the current
    model. A QMDP policy records no solver, budget, value or bound."""
    known: bool
    statement: str
    solver: Tuple[Tuple[str, str], ...]
    value_b0: Optional[float]


def quality(policy: Any, found: Validity) -> Quality:
    if not found.valid:
        return Quality(False, f"no known quality on the current model: validity is "
                              f"{found.state}", (), None)
    if isinstance(policy, AlphaVectorPolicy):
        solver = tuple(sorted((str(k), json.dumps(v)) for k, v in policy.solver.items()))
        return Quality(True, "as recorded: the solver with its budget and the value at the "
                             "initial belief (no bound is recorded)", solver, policy.value_b0)
    return Quality(True, "nothing recorded: the policy records no solver, budget, value or "
                         "bound", (), None)


@dataclass(frozen=True)
class PolicyProperties:
    """Properties 1, 3 and 4 of a policy against one set of tables (2 is per decision)."""
    compatibility: Compatibility
    validity: Validity
    quality: Quality


def policy_properties(policy: Any, tables: Tables,
                      solved_from: Optional[str]) -> PolicyProperties:
    found = validity(tables, solved_from)
    return PolicyProperties(compatibility(policy, tables), found, quality(policy, found))


# ── 3. the bundle, its check and its manifest ───────────────────────────────────────────────
@dataclass(frozen=True)
class PolicyMember:
    """A policy in a bundle: the `planning` digest of the tables it was solved from (None when
    not known) and the sha256 of its file (None when it has none)."""
    policy: Policy
    solved_from: Optional[str] = None
    file_sha256: Optional[str] = None


@dataclass(frozen=True)
class Bundle:
    """The members built from one IR pair (decision 2). `document` is the written document as
    its canonical JSON text; `twin_nominal` the `nominal` digest a hand-written twin was checked
    against (None: no hand-written twin). The `structure` digest the report and the manifest give
    is the given document's own: the given document can differ from the written form of its
    loaded pair by a key that holds an empty list or an empty object on one side and is absent
    on the other."""
    domain: DomainIR
    problem: ProblemIR
    document: str
    tables: Tables
    twin_nominal: Optional[str] = None
    policy: Optional[PolicyMember] = None
    version: Optional[ModelVersion] = None

    @classmethod
    def of(cls, domain: DomainIR, problem: ProblemIR, tables: Tables, *,
           document: Optional[Mapping[str, Any]] = None, twin_nominal: Optional[str] = None,
           policy: Optional[PolicyMember] = None,
           version: Optional[ModelVersion] = None) -> "Bundle":
        doc = written_document(domain, problem) if document is None else dict(document)
        return cls(domain, problem, _canonical(doc), tables, twin_nominal, policy, version)

    def written(self) -> Dict[str, Any]:
        data: Dict[str, Any] = json.loads(self.document)
        return data


class BundleRefused(ValueError):
    """A bundle with a stale member: `member` (one of `MEMBERS`), the digest that member was
    stated for (`stated`) and the current one (`current`)."""

    def __init__(self, member: str, stated: str, current: str, message: str) -> None:
        super().__init__(f"stale {member}: {message} (stated {stated}, current {current})")
        self.member = member
        self.stated = stated
        self.current = current
        self.message = message


@dataclass(frozen=True)
class BundleReport:
    """The result of `check_bundle`: the five digests, the state of each member, the policy's
    properties and `consistent` (every stored member matches by its rule and the policy is
    valid, or there is none)."""
    digests: Digests
    tables: str
    twin: str
    policy: str
    properties: Optional[PolicyProperties]
    experiment: Optional[str]
    consistent: bool
    document: str = CURRENT


def _experiment(experiment: Optional[str]) -> Optional[str]:
    if experiment is None:
        return None
    if not isinstance(experiment, str):
        raise TypeError(f"an experiment is named by a text, not {type(experiment).__name__}")
    return experiment.strip() or None


def check_bundle(bundle: Bundle, experiment: Optional[str] = None) -> BundleReport:
    """Check every stored member against the IR pair, in the order of `MEMBERS`; raise
    `BundleRefused` on the first stale one. A compatible policy that is not valid (or whose
    validity is unknown) is accepted only when `experiment` names the designated experiment
    (a non-empty text); it is then reported `stale_policy` with that purpose. `experiment`
    never accepts a document that does not load to the IR pair, stale tables, a stale twin or an
    incompatible policy. The `document` member: the bundle's document, loaded afresh with
    `accept` (no interface), must give a pair whose domain part is the bundle's, compared by the
    `structure` digest of the two written forms (no stamp, no parameter value), and whose
    problem is the bundle's, compared by `problem_digest` (the whole canonical form of the
    problem). The given document can differ from the written form of its loaded pair by a key
    that holds an empty list or an empty object on one side and is absent on the other."""
    purpose = _experiment(experiment)
    want = structure_digest(written_document(bundle.domain, bundle.problem))
    try:
        loaded = accept(json.loads(bundle.document), LOAD_STAMP)
    except Exception as error:
        raise BundleRefused("document", NOT_LOADABLE, want,
                            f"{type(error).__name__}: {error}") from None
    got = structure_digest(written_document(*loaded))
    if got != want:
        raise BundleRefused("document", got, want,
                            "the document does not load to the bundle's IR pair")
    if problem_digest(loaded[1]) != problem_digest(bundle.problem):
        raise BundleRefused("document", problem_digest(loaded[1]),
                            problem_digest(bundle.problem),
                            "the document's problem is not the bundle's")
    fresh = compile_tables(bundle.domain, bundle.problem)
    stored, current = planning_digest(bundle.tables), planning_digest(fresh)
    if stored != current:
        raise BundleRefused("tables", stored, current,
                            "the stored tables are not a fresh compilation of the IR")
    nominal = nominal_digest(bundle.domain, bundle.problem)
    twin = ABSENT
    if bundle.twin_nominal is not None:
        if bundle.twin_nominal != nominal:
            raise BundleRefused("twin", bundle.twin_nominal, nominal,
                                "the hand-written twin was checked against another nominal "
                                "model")
        twin = CURRENT
    found = Digests(declarations_digest(bundle.domain, bundle.problem), nominal,
                    structure_digest(bundle.written()), support_digest(bundle.tables), stored)
    if bundle.policy is None:
        return BundleReport(found, CURRENT, twin, ABSENT, None, None, True)
    properties = policy_properties(bundle.policy.policy, bundle.tables,
                                   bundle.policy.solved_from)
    if not properties.compatibility.compatible:
        raise BundleRefused("policy", properties.compatibility.policy_lists,
                            properties.compatibility.tables_lists,
                            f"not compatible: {properties.compatibility.reason}")
    if properties.validity.valid:
        return BundleReport(found, CURRENT, twin, VALID_POLICY, properties, None, True)
    if purpose is None:
        raise BundleRefused("policy", bundle.policy.solved_from or UNKNOWN, stored,
                            f"not valid (validity {properties.validity.state}); a stale policy "
                            f"is used only for a named experiment")
    return BundleReport(found, CURRENT, twin, STALE_POLICY, properties, purpose, False)


def manifest(bundle: Bundle) -> Dict[str, Any]:
    """The manifest of a bundle (a JSON value): the five digests, `domain_digest` and
    `problem_digest` as the artifacts record them, the version, the `nominal` digest the
    hand-written twin was checked against, and the policy file's sha256 with the `planning`
    digest it was solved from. It records; it does not check (`check_bundle` does)."""
    d = digests(bundle.domain, bundle.problem, bundle.written(), bundle.tables)
    version = (None if bundle.version is None
               else {"revision": bundle.version.revision, "label": bundle.version.label})
    policy = (None if bundle.policy is None
              else {"sha256": bundle.policy.file_sha256,
                    "solved_from": bundle.policy.solved_from})
    return {"format": MANIFEST_FORMAT, "digests": d.to_json(),
            "domain_digest": bundle.domain.digest(),
            "problem_digest": problem_digest(bundle.problem),
            "version": version, "twin_nominal": bundle.twin_nominal, "policy": policy}


class ManifestRefused(ValueError):
    """A manifest that is not this bundle's: `key` names the first entry that differs (or
    `format` for an unknown format tag)."""

    def __init__(self, key: str, message: str) -> None:
        super().__init__(f"{key}: {message}")
        self.key = key
        self.message = message


def check_manifest(data: Mapping[str, Any], bundle: Bundle) -> None:
    """Refuse a manifest read back from JSON unless it is the manifest of `bundle`: an unknown
    format tag by name, then the first key that differs."""
    if not isinstance(data, Mapping):
        raise ManifestRefused("format", f"a manifest is a JSON object, not "
                                        f"{type(data).__name__}")
    if data.get("format") != MANIFEST_FORMAT:
        raise ManifestRefused("format", f"unknown format {data.get('format')!r}; known: "
                                        f"{MANIFEST_FORMAT!r}")
    want = manifest(bundle)
    for key in sorted(set(want) | set(data)):
        if key not in data or key not in want or data[key] != want[key]:
            raise ManifestRefused(key, f"the manifest holds {data.get(key)!r}, the bundle "
                                       f"gives {want.get(key)!r}")


# ── 4. the derived twin (decision 3) ────────────────────────────────────────────────────────
class TwinError(ValueError):
    """The derived twin cannot answer: an action that is not applicable given to
    `derived_successor`, a grounding of another model, or a node whose parents the twin cannot
    supply without a hidden value."""


def _observable_fluents(source: Union[Graph, Grounding]) -> FrozenSet[str]:
    if isinstance(source, Graph):
        return frozenset(p.name for p in source.predicates if p.fluent and p.observable)
    return frozenset(name for name, p in source.predicates.items()
                     if p.fluent and p.observable)


def observable_state(source: Union[Graph, Grounding], state: State) -> State:
    """The observable part of a literal state: the true ground literals of observable fluent
    predicates. Hidden predicates, fluent or static, are dropped."""
    keep = _observable_fluents(source)
    return frozenset(lit for lit in state if lit[0] in keep)


def _check_pair(graph: Graph, grounding: Grounding) -> None:
    if graph.problem is None or graph.is_registry:
        raise TwinError("the derived twin needs the graph of a declared domain with its problem")
    if (grounding.domain.name, grounding.problem.name) != (graph.domain, graph.problem.name):
        raise TwinError(f"the grounding is of {grounding.domain.name}/{grounding.problem.name}, "
                        f"the graph of {graph.domain}/{graph.problem.name}")


def _binding(graph: Graph, grounding: Grounding, action: GroundAction) -> NodeValue:
    model = graph.node(node_id(action.skill, "command")).model
    if not isinstance(model, CommandModel):
        raise TwinError(f"{action.skill}/command is not a command node")
    bound = grounding.binding(action)
    return tuple((p, bound[p]) for p in model.parameters)


def derived_parents(graph: Graph, skill: str) -> FrozenSet[str]:
    """The parent nodes the twin supplies for one skill: those of its `applicable` node and of
    the `next` nodes of the observable fluent predicates."""
    keep = _observable_fluents(graph)
    nodes = [node_id(skill, "applicable")] + [node_id(skill, "next", p) for p in sorted(keep)]
    return frozenset(e.parent for n in nodes for e in graph.node(n).reads())


def _supply(graph: Graph, grounding: Grounding, parent: str, observed: State,
            binding: NodeValue, nominal: Optional[str]) -> NodeValue:
    """The value of one parent of a node the twin evaluates, from the observable state, the
    static facts, the ground action and the nominal label only."""
    node = graph.node(parent)
    if node.kind == "command":
        return binding
    if node.kind == "static":
        return frozenset(args for name, args in grounding.static_facts if name == node.qualifier)
    if node.kind == "current":
        entry = graph.predicate(node.qualifier)
        if not (entry.fluent and entry.observable):
            raise TwinError(f"{parent} is the current node of a hidden predicate: the twin "
                            f"reads no hidden value")
        return frozenset(args for name, args in observed if name == node.qualifier)
    if node.kind == "executed" and nominal is not None:
        return True
    if node.kind == "outcome" and nominal is not None:
        return nominal
    raise TwinError(f"the twin supplies no value for {parent} ({node.kind})")


def _one(found: Sequence[Tuple[NodeValue, Any]], where: str) -> NodeValue:
    if len(found) != 1:
        raise TwinError(f"{where}: the twin's nodes are deterministic, got {len(found)} values")
    return found[0][0]


def _value(graph: Graph, grounding: Grounding, node: str, observed: State,
           binding: NodeValue, nominal: Optional[str]) -> NodeValue:
    n = graph.node(node)
    parents = {e.parent: _supply(graph, grounding, e.parent, observed, binding, nominal)
               for e in n.reads()}
    try:
        return _one(node_value(n, parents, graph.parameter_values()), node)
    except GraphError as error:
        raise TwinError(f"{node}: {error}") from error


def derived_applicable(graph: Graph, grounding: Grounding, state: State,
                       action: GroundAction) -> bool:
    """Whether `action` is applicable on the observable part of `state`: the `applicable`
    node's local model (every positive precondition holds and no negative one does; static
    preconditions read from the grounding's static facts)."""
    _check_pair(graph, grounding)
    observed = observable_state(graph, state)
    value = _value(graph, grounding, node_id(action.skill, "applicable"), observed,
                   _binding(graph, grounding, action), None)
    if not isinstance(value, bool):
        raise TwinError(f"{action.skill}/applicable gave {value!r}")
    return value


def derived_successor(graph: Graph, grounding: Grounding, state: State,
                      action: GroundAction) -> State:
    """The nominal successor of an applicable action, as an observable literal state: the
    `next` nodes of the observable fluent predicates, with `executed` true and the outcome at
    the nominal label of the skill's `outcome` node (its deletes, then its adds). Effects on
    hidden predicates are not computed. An inapplicable action is refused (`TwinError`)."""
    if not derived_applicable(graph, grounding, state, action):
        raise TwinError(f"{action.name} is not applicable in the observed state: the twin "
                        f"predicts a successor only for an applicable call")
    observed = observable_state(graph, state)
    binding = _binding(graph, grounding, action)
    outcome = graph.node(node_id(action.skill, "outcome")).model
    if not isinstance(outcome, OutcomeModel):
        raise TwinError(f"{action.skill}/outcome is not an outcome node")
    out: Set[Tuple[str, Tuple[str, ...]]] = set()
    for name in sorted(_observable_fluents(graph)):
        value = _value(graph, grounding, node_id(action.skill, "next", name), observed,
                       binding, outcome.nominal)
        if not isinstance(value, frozenset):
            raise TwinError(f"{action.skill}/next/{name} gave {value!r}")
        # a `next` node's value is a set of argument tuples (`pomdp.graph.NodeValue`)
        out |= {(name, args) for args in cast(FrozenSet[Tuple[str, ...]], value)}
    return frozenset(out)


__all__ = [
    "ABSENT", "CURRENT", "MANIFEST_FORMAT", "MEMBERS", "NOT_LOADABLE", "NOT_VALID",
    "PLANNING_KEYS", "STALE_POLICY", "UNKNOWN", "VALID", "VALID_POLICY",
    "Bundle", "BundleRefused", "BundleReport", "Compatibility", "Digests", "Executability",
    "ManifestRefused", "PolicyMember", "PolicyProperties", "Quality", "TwinError", "Validity",
    "check_bundle", "check_manifest", "compatibility", "declarations_digest", "derived_applicable",
    "derived_parents", "derived_successor", "digests", "executability", "manifest",
    "observable_state", "planning_digest", "policy_properties", "quality", "support_digest",
    "validity",
]
