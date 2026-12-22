"""The canonical graph of a model (ADR T12, decision 4; node identity and content digest of
decision 5; Amendment 1).

A pure function of the IR pair (`DomainIR`, `ProblemIR`) and of nothing else. It is the
semantic two-slice graph: the current slice, shared by every skill, and one next slice per
skill, with an explicit edge for every dependency and a typed local model on every node. It
holds no case id, no history and nothing from a patch log; the only provenance in it is what
the IR carries (the stamps of the domain and of each skill). It is never edited in place.

Its evaluation is written from the node table of decision 4, not from `pomdp.reference`,
`pomdp.compile`, `pomdp.dbn` or `pomdp.structure`, which this module does not import: gate G-C
compares the graph with them (items 2, 3 and 5), and an equality counts only when its two sides
do not call each other.

- `build_graph(domain, problem=None)`: the graph; with no problem, the graph without the
  `problem` scope and without the `goal` edge into `executed`. A registry (V1) domain is built
  from the domain alone, lifted fragment only.
- `check_graph(graph)`: the structural rules (known kinds, edges between existing nodes, no
  cycle, every edge read by its child's local model and every read on an edge, persistence
  edges, observation parents in the next slice).
- `written_view`, `written_edge_triples`: the two written projections, computed from the
  graph's nodes, edges and local models.
- `same_structure`: equal node ids and equal content digests, node by node.
- `node_value`: the value of one node from the values of its parents only.
- `evaluate`, `selected_case`, `initial`: the meaning on an instance, by evaluating nodes.
- `equivalent_cases`: the cases of one decision list written differently and equal in meaning
  on an instance and a set of states (S2b).
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from fractions import Fraction
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

from shared.skill_ir import (
    WILDCARD,
    Atom,
    Bernoulli,
    Deterministic,
    Distribution,
    DomainIR,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
    PredicateName,
    Probability,
    ProblemIR,
    SkillIR,
)

from pomdp.ground import GroundAction, GroundLiteral, Grounding, State


class GraphError(ValueError):
    """A graph that breaks a rule of decision 4, or an evaluation the graph cannot make."""


#: The node kinds of decision 4's table, a closed set in T12.
NODE_KINDS: FrozenSet[str] = frozenset({
    "current", "static", "goal", "prior", "command", "applicable", "executed", "outcome",
    "next", "observation", "visible",
})

#: Which IR fields the graph maps (to nodes, edges, local models or its tables) and which it
#: carries by name and does not map (decision 4, "Supported subset"), per record: the three IR
#: records, the two signatures (mapped by their name; the cost and a registry signature's
#: call-facing fields are carried) and the two sub-records whose fields are not all canonical
#: (`PredicateDecl.description` and `Provenance.note` are not in the IR's canonical form, so the
#: graph does not hold them). A registry domain's own provenance is not canonical either: its
#: graph has `provenance` `None` and names `DomainIR.provenance` in `carried`.
MAPPED: Mapping[str, FrozenSet[str]] = {
    "DomainIR": frozenset({
        "name", "model_version", "predicates", "skills", "provenance", "types", "constants",
        "parameters", "observation_channels",
    }),
    "SkillIR": frozenset({
        "signature", "parameters", "parameter_types", "preconditions", "effects", "provenance",
        "outcome_label", "negative_preconditions", "outcomes", "outcome_cases",
        "observation_cases", "depends_on",
    }),
    "ProblemIR": frozenset({"name", "domain", "objects", "init", "hidden_prior", "goal"}),
    "SkillSignature": frozenset({"name"}),
    "ActionSignature": frozenset({"name"}),
    "PredicateDecl": frozenset({"name", "param_types", "fluent", "observable"}),
    "Provenance": frozenset({"source", "model_version"}),
}
CARRIED: Mapping[str, FrozenSet[str]] = {
    "DomainIR": frozenset(),
    "SkillIR": frozenset({"dependencies", "observations", "predicted_world_effects"}),
    "ProblemIR": frozenset({"rewards", "discount"}),
    "SkillSignature": frozenset({"parameters", "cost", "in_symbolic_action_set",
                                 "backend_mapping", "backend_dispatch_key", "description"}),
    "ActionSignature": frozenset({"cost"}),
    "PredicateDecl": frozenset({"description"}),
    "Provenance": frozenset({"note"}),
}
#: The scope names of the state and of the problem, which no skill may take.
RESERVED_SCOPES = ("state", "problem")

#: The value of a node: a set of argument tuples (`current`, `static`, `next`), a set of ground
#: literals (`visible`), a truth value (`goal`, `prior`, `applicable`, `executed`), a binding
#: (`command`), an outcome label or `None` when the step is not executed (`outcome`), a symbol
#: (`observation`).
Args = Tuple[str, ...]
Binding = Tuple[Tuple[str, str], ...]
NodeValue = Union[bool, FrozenSet[Args], FrozenSet[GroundLiteral], Binding, Optional[str]]
#: A node's distribution given its parents: (value, probability) pairs.
NodeDistribution = Tuple[Tuple[NodeValue, Fraction], ...]
#: (observable fluent literals of the next state, one symbol per declared channel).
Observation = Tuple[FrozenSet[GroundLiteral], Tuple[str, ...]]

_INPUT_KINDS = ("current", "static", "command")


# ── canonical JSON helpers ───────────────────────────────────────────────────────────────────
def _dumps(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha(data: Any) -> str:
    return hashlib.sha256(_dumps(data).encode("utf-8")).hexdigest()


def _probability_json(p: Probability) -> Dict[str, str]:
    return {"parameter": p} if isinstance(p, str) else {"value": str(p)}


def _atom_json(atom: Atom) -> Dict[str, Any]:
    return atom.canonical()


def _sorted_json(items: Sequence[Any]) -> List[Any]:
    return sorted(items, key=_dumps)


def _text(predicate: Predicate, positive: bool = True) -> str:
    return f"{'' if positive else 'not '}{predicate.name}({','.join(predicate.args)})"


def _atom_text(atom: Atom) -> str:
    if isinstance(atom, ParameterEquals):
        return f"{atom.parameter} = {atom.constant}"
    return _text(atom.predicate, atom.positive)


# ── cases and local models ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Context:
    """When a case holds: all its `own` atoms hold and no `earlier` case's atoms all hold."""
    own: Tuple[Atom, ...]
    earlier: Tuple[Tuple[Atom, ...], ...]

    def to_json(self) -> Dict[str, Any]:
        return {"own": [_atom_json(a) for a in self.own],
                "earlier": [[_atom_json(a) for a in when] for when in self.earlier]}


@dataclass(frozen=True)
class Case:
    """An entry of a decision list: its position, its atoms as written, its distribution, its
    context and its content digest (the sha256 of its atoms, sorted, and its distribution)."""
    position: int
    atoms: Tuple[Atom, ...]
    distribution: Distribution
    context: Context
    digest: str

    def to_json(self) -> Dict[str, Any]:
        return {"position": self.position, "atoms": [_atom_json(a) for a in self.atoms],
                "distribution": self.distribution.canonical(),
                "context": self.context.to_json(), "digest": self.digest}


def case_digest(atoms: Sequence[Atom], distribution: Distribution) -> str:
    return _sha({"when": _sorted_json([_atom_json(a) for a in atoms]),
                 "distribution": distribution.canonical()})


def _cases(written: Sequence[Tuple[Tuple[Atom, ...], Distribution]]) -> Tuple[Case, ...]:
    out = []
    for i, (when, distribution) in enumerate(written):
        context = Context(tuple(when), tuple(tuple(w) for w, _ in written[:i]))
        out.append(Case(i, tuple(when), distribution, context, case_digest(when, distribution)))
    return tuple(out)


#: (predicate name, parent node id), sorted by predicate name in every node. A node's sources
#: are a lookup table, not a written order: the order of the declarations is in the graph's
#: tables and in no node, so no digest depends on it.
Sources = Tuple[Tuple[str, str], ...]


def _source(sources: Sources, predicate: str) -> str:
    for name, node in sources:
        if name == predicate:
            return node
    raise GraphError(f"no parent node for predicate {predicate!r}")


@dataclass(frozen=True)
class CurrentModel:
    """The value of a state predicate in the state. At the first step its hidden literals come
    from the `prior` nodes named in `priors` (prior node id, argument tuple)."""
    predicate: str
    priors: Tuple[Tuple[str, Args], ...]

    def to_json(self) -> Dict[str, Any]:
        return {"predicate": self.predicate,
                "priors": [[node, list(args)] for node, args in self.priors]}

    def content(self) -> Dict[str, Any]:
        return self.to_json()


@dataclass(frozen=True)
class StaticModel:
    """An observable static predicate: the constant read from the problem's `init`."""
    predicate: str

    def to_json(self) -> Dict[str, Any]:
        return {"predicate": self.predicate}

    def content(self) -> Dict[str, Any]:
        return self.to_json()


@dataclass(frozen=True)
class GoalModel:
    """The goal's conjunction of ground literals."""
    literals: Tuple[Predicate, ...]
    sources: Sources

    def to_json(self) -> Dict[str, Any]:
        return {"literals": [p.canonical() for p in self.literals],
                "sources": [list(s) for s in self.sources]}

    def content(self) -> Dict[str, Any]:
        return {"literals": [p.canonical() for p in self.literals]}


@dataclass(frozen=True)
class PriorModel:
    """A hidden ground literal of the problem: true at reset with probability `p`."""
    literal: Predicate
    p: Probability

    def to_json(self) -> Dict[str, Any]:
        return {"literal": self.literal.canonical(), "p": _probability_json(self.p)}

    def content(self) -> Dict[str, Any]:
        return self.to_json()


@dataclass(frozen=True)
class CommandModel:
    """The skill's lifted parameters, bound by the ground action."""
    skill: str
    parameters: Tuple[str, ...]
    parameter_types: Tuple[str, ...]

    def to_json(self) -> Dict[str, Any]:
        return {"skill": self.skill, "parameters": list(self.parameters),
                "parameter_types": list(self.parameter_types)}

    def content(self) -> Dict[str, Any]:
        return self.to_json()


@dataclass(frozen=True)
class ApplicableModel:
    """A conjunction of signed literals, in written order: the positive preconditions, then the
    negative ones (`not p(*, x)`: no grounding holds)."""
    command: str
    literals: Tuple[LiftedLiteral, ...]
    sources: Sources

    def to_json(self) -> Dict[str, Any]:
        return {"command": self.command, "literals": [_atom_json(a) for a in self.literals],
                "sources": [list(s) for s in self.sources]}

    def content(self) -> Dict[str, Any]:
        return {"literals": _sorted_json([_atom_json(a) for a in self.literals])}


@dataclass(frozen=True)
class ExecutedModel:
    """The step rule: applicable and not in a goal state."""
    applicable: str
    goal: Optional[str]

    def to_json(self) -> Dict[str, Any]:
        return {"applicable": self.applicable, "goal": self.goal}

    def content(self) -> Dict[str, Any]:
        return {"goal": self.goal is not None}


@dataclass(frozen=True)
class OutcomeModel:
    """The outcome decision list on current-slice values; with no case, the constant nominal
    label (a skill with one outcome or none)."""
    command: str
    executed: str
    nominal: str
    labels: Tuple[str, ...]           # the declared outcome labels, as written; () for none
    cases: Tuple[Case, ...]
    sources: Sources

    def to_json(self) -> Dict[str, Any]:
        return {"command": self.command, "executed": self.executed, "nominal": self.nominal,
                "labels": list(self.labels), "cases": [c.to_json() for c in self.cases],
                "sources": [list(s) for s in self.sources]}

    def content(self) -> Dict[str, Any]:
        return {"nominal": self.nominal, "labels": list(self.labels),
                "cases": [c.digest for c in self.cases]}


@dataclass(frozen=True)
class LabelEffects:
    """The effect patterns of one outcome label on one predicate: deletes, then adds."""
    label: str
    deletes: Tuple[Args, ...]
    adds: Tuple[Args, ...]

    def to_json(self) -> Dict[str, Any]:
        return {"label": self.label, "deletes": [list(a) for a in self.deletes],
                "adds": [list(a) for a in self.adds]}

    def content(self) -> Dict[str, Any]:
        return {"label": self.label, "deletes": sorted(list(a) for a in self.deletes),
                "adds": sorted(list(a) for a in self.adds)}


@dataclass(frozen=True)
class NextModel:
    """A state predicate after one call of the skill. With no `effects` it is the identity on
    its `current` parent. Otherwise, per outcome label, the delete patterns and then the add
    patterns; a literal no pattern matches keeps its value, and every literal keeps it when the
    step is not executed."""
    predicate: str
    current: str
    command: Optional[str]
    executed: Optional[str]
    outcome: Optional[str]
    effects: Tuple[LabelEffects, ...]

    def to_json(self) -> Dict[str, Any]:
        return {"predicate": self.predicate, "current": self.current, "command": self.command,
                "executed": self.executed, "outcome": self.outcome,
                "effects": [e.to_json() for e in self.effects]}

    def content(self) -> Dict[str, Any]:
        return {"predicate": self.predicate, "effects": [e.content() for e in self.effects]}


@dataclass(frozen=True)
class ObservationModel:
    """One channel's decision list on next-slice values; the default symbol when the skill
    lists no case for the channel and when the step is not executed."""
    channel: str
    default: str
    command: str
    executed: str
    cases: Tuple[Case, ...]
    sources: Sources

    def to_json(self) -> Dict[str, Any]:
        return {"channel": self.channel, "default": self.default, "command": self.command,
                "executed": self.executed, "cases": [c.to_json() for c in self.cases],
                "sources": [list(s) for s in self.sources]}

    def content(self) -> Dict[str, Any]:
        return {"channel": self.channel, "default": self.default,
                "cases": [c.digest for c in self.cases]}


@dataclass(frozen=True)
class VisibleModel:
    """A copy of the observable fluent predicates of the next slice."""
    sources: Sources

    def to_json(self) -> Dict[str, Any]:
        return {"sources": [list(s) for s in self.sources]}

    def content(self) -> Dict[str, Any]:
        return {"predicates": sorted(name for name, _ in self.sources)}


LocalModel = Union[CurrentModel, StaticModel, GoalModel, PriorModel, CommandModel,
                   ApplicableModel, ExecutedModel, OutcomeModel, NextModel, ObservationModel,
                   VisibleModel]

_MODEL_OF_KIND: Mapping[str, type] = {
    "current": CurrentModel, "static": StaticModel, "goal": GoalModel, "prior": PriorModel,
    "command": CommandModel, "applicable": ApplicableModel, "executed": ExecutedModel,
    "outcome": OutcomeModel, "next": NextModel, "observation": ObservationModel,
    "visible": VisibleModel,
}


# ── nodes, edges, the graph ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Edge:
    """`child` reads `parent` through `atoms` (the written atoms, in written order; empty for an
    edge that carries no pattern). `persistence` marks the edge from a `current` node to a
    `next` node of the same predicate."""
    parent: str
    child: str
    atoms: Tuple[Atom, ...] = ()
    persistence: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {"parent": self.parent, "child": self.child,
                "atoms": [_atom_json(a) for a in self.atoms], "persistence": self.persistence}


def node_id(scope: str, kind: str, qualifier: str = "") -> str:
    return f"{scope}/{kind}/{qualifier}" if qualifier else f"{scope}/{kind}"


@dataclass(frozen=True)
class Node:
    """A node: `scope/kind/qualifier` (decision 5), its local model and its content digest."""
    id: str
    scope: str
    kind: str
    qualifier: str
    model: LocalModel
    digest: str

    def __post_init__(self) -> None:
        if self.kind not in NODE_KINDS:
            raise GraphError(f"unknown node kind {self.kind!r} (node {self.id})")

    def reads(self) -> Tuple[Edge, ...]:
        """The edges into this node that its local model reads, computed from the model."""
        return _reads(self)

    def to_json(self) -> Dict[str, Any]:
        return {"id": self.id, "scope": self.scope, "kind": self.kind,
                "qualifier": self.qualifier, "model": self.model.to_json(),
                "digest": self.digest}


def node_digest(id_: str, kind: str, model: LocalModel) -> str:
    """The sha256 of a node's content: its id, its kind and its local model. It ignores exactly
    the three free orders of decision 4: of the preconditions (positive and negative), of the
    atoms inside a case and of the effects inside one outcome (or of the plain effects). It
    keeps, as written, the order of the cases, of the outcomes (their labels, and the effect
    groups of a `next` node), of the goal literals, of the hidden prior entries and of a
    skill's parameters. The order of the declarations (predicates, channels, parameters,
    skills) is in no node: it is in the graph's tables, so it changes `to_json` and no digest
    (the `visible` node lists its predicates sorted by name)."""
    return _sha({"id": id_, "kind": kind, "model": model.content()})


def _node(scope: str, kind: str, qualifier: str, model: LocalModel) -> Node:
    id_ = node_id(scope, kind, qualifier)
    return Node(id_, scope, kind, qualifier, model, node_digest(id_, kind, model))


@dataclass(frozen=True)
class PredicateEntry:
    name: str
    param_types: Tuple[str, ...]
    fluent: bool
    observable: bool

    @property
    def is_state(self) -> bool:
        """Fluents and hidden statics are state (ADR T12, Amendment 1)."""
        return self.fluent or not self.observable


@dataclass(frozen=True)
class ChannelEntry:
    name: str
    symbols: Tuple[str, ...]


@dataclass(frozen=True)
class ParameterEntry:
    name: str
    prior: Tuple[Fraction, Fraction]
    value: Optional[Fraction]
    note: str

    @property
    def effective_value(self) -> Fraction:
        a, b = self.prior
        return self.value if self.value is not None else a / (a + b)


@dataclass(frozen=True)
class StampEntry:
    """A provenance stamp the IR carries, as its canonical form writes it (no note)."""
    source: str
    revision: int
    label: str


@dataclass(frozen=True)
class SkillEntry:
    name: str
    declared: bool
    provenance: StampEntry
    depends_on: Optional[Tuple[Predicate, ...]]   # as declared; not interpreted here


@dataclass(frozen=True)
class ProblemEntry:
    name: str
    domain: str
    objects: Tuple[Tuple[str, str], ...]
    init: Tuple[Predicate, ...]


@dataclass(frozen=True)
class Graph:
    """The canonical graph. `nodes` and `edges` are in a deterministic order (scope, then the
    declaration order of the IR); the tables are what the IR carries beside the nodes."""
    domain: str
    model_version: Tuple[int, str]
    provenance: Optional[StampEntry]      # None for a registry domain (not canonical there)
    types: Tuple[str, ...]
    constants: Tuple[Tuple[str, str], ...]
    predicates: Tuple[PredicateEntry, ...]
    channels: Tuple[ChannelEntry, ...]
    parameters: Tuple[ParameterEntry, ...]
    skills: Tuple[SkillEntry, ...]
    problem: Optional[ProblemEntry]
    nodes: Tuple[Node, ...]
    edges: Tuple[Edge, ...]
    carried: Tuple[str, ...]
    _by_id: Dict[str, Node] = field(init=False, repr=False, compare=False)
    _in: Dict[str, Tuple[Edge, ...]] = field(init=False, repr=False, compare=False)
    _out: Dict[str, Tuple[Edge, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        incoming: Dict[str, List[Edge]] = {}
        outgoing: Dict[str, List[Edge]] = {}
        for e in self.edges:
            incoming.setdefault(e.child, []).append(e)
            outgoing.setdefault(e.parent, []).append(e)
        object.__setattr__(self, "_by_id", {n.id: n for n in self.nodes})
        object.__setattr__(self, "_in", {k: tuple(v) for k, v in incoming.items()})
        object.__setattr__(self, "_out", {k: tuple(v) for k, v in outgoing.items()})

    @property
    def is_registry(self) -> bool:
        return not any(s.declared for s in self.skills)

    def node(self, id_: str) -> Node:
        try:
            return self._by_id[id_]
        except KeyError:
            raise GraphError(f"no node {id_!r}") from None

    def parents(self, id_: str) -> Tuple[Edge, ...]:
        return self._in.get(id_, ())

    def children(self, id_: str) -> Tuple[Edge, ...]:
        return self._out.get(id_, ())

    def scope(self, name: str) -> Tuple[Node, ...]:
        return tuple(n for n in self.nodes if n.scope == name)

    def predicate(self, name: str) -> PredicateEntry:
        for p in self.predicates:
            if p.name == name:
                return p
        raise GraphError(f"no predicate {name!r}")

    def parameter_values(self) -> Dict[str, Fraction]:
        return {p.name: p.effective_value for p in self.parameters}

    def to_json(self) -> Dict[str, Any]:
        """The canonical JSON form; two graphs are equal exactly when these are equal."""
        def stamp(s: StampEntry) -> Dict[str, Any]:
            return {"source": s.source, "revision": s.revision, "label": s.label}
        return {
            "domain": self.domain,
            "model_version": [self.model_version[0], self.model_version[1]],
            "provenance": None if self.provenance is None else stamp(self.provenance),
            "types": list(self.types),
            "constants": [list(c) for c in self.constants],
            "predicates": [{"name": p.name, "param_types": list(p.param_types),
                            "fluent": p.fluent, "observable": p.observable}
                           for p in self.predicates],
            "channels": [{"name": c.name, "symbols": list(c.symbols)} for c in self.channels],
            "parameters": [{"name": p.name, "prior": [str(p.prior[0]), str(p.prior[1])],
                            "value": None if p.value is None else str(p.value),
                            "note": p.note} for p in self.parameters],
            "skills": [{"name": s.name, "declared": s.declared,
                        "provenance": stamp(s.provenance),
                        "depends_on": (None if s.depends_on is None
                                       else [p.canonical() for p in s.depends_on])}
                       for s in self.skills],
            "problem": (None if self.problem is None else {
                "name": self.problem.name, "domain": self.problem.domain,
                "objects": [list(o) for o in self.problem.objects],
                "init": [p.canonical() for p in self.problem.init]}),
            "nodes": [n.to_json() for n in self.nodes],
            "edges": [e.to_json() for e in self.edges],
            "carried": list(self.carried),
        }


# ── what a local model reads ─────────────────────────────────────────────────────────────────
def _group(reads: List[Tuple[str, Atom]]) -> List[Tuple[str, Tuple[Atom, ...]]]:
    """Atoms grouped by parent, each group in written order, groups by first occurrence."""
    order: List[str] = []
    atoms: Dict[str, List[Atom]] = {}
    for parent, atom in reads:
        if parent not in atoms:
            order.append(parent)
            atoms[parent] = []
        atoms[parent].append(atom)
    return [(p, tuple(atoms[p])) for p in order]


def _case_reads(command: str, cases: Sequence[Case], sources: Sources
                ) -> Tuple[Tuple[Atom, ...], List[Tuple[str, Tuple[Atom, ...]]]]:
    equals: List[Atom] = []
    literal: List[Tuple[str, Atom]] = []
    for case in cases:
        for atom in case.atoms:
            if isinstance(atom, ParameterEquals):
                equals.append(atom)
            else:
                literal.append((_source(sources, str(atom.predicate.name)), atom))
    return tuple(equals), _group(literal)


def _reads(node: Node) -> Tuple[Edge, ...]:
    m = node.model
    me = node.id
    if not isinstance(m, _MODEL_OF_KIND.get(node.kind, type(None))):
        raise GraphError(f"node {me}: a {node.kind} node with a {type(m).__name__}")
    out: List[Edge] = []
    if isinstance(m, CurrentModel):
        out = [Edge(prior, me, (LiftedLiteral(Predicate(PredicateName(m.predicate), args)),))
               for prior, args in m.priors]
    elif isinstance(m, GoalModel):
        out = [Edge(p, me, atoms) for p, atoms in _group(
            [(_source(m.sources, str(lit.name)), LiftedLiteral(lit)) for lit in m.literals])]
    elif isinstance(m, ApplicableModel):
        out = [Edge(m.command, me)]
        out += [Edge(p, me, atoms) for p, atoms in _group(
            [(_source(m.sources, str(lit.predicate.name)), lit) for lit in m.literals])]
    elif isinstance(m, ExecutedModel):
        out = [Edge(m.applicable, me)] + ([Edge(m.goal, me)] if m.goal is not None else [])
    elif isinstance(m, (OutcomeModel, ObservationModel)):
        equals, groups = _case_reads(m.command, m.cases, m.sources)
        out = [Edge(m.command, me, equals), Edge(m.executed, me)]
        out += [Edge(p, me, atoms) for p, atoms in groups]
    elif isinstance(m, NextModel):
        out = [Edge(m.current, me, (), True)]
        if m.effects:
            if m.command is None or m.executed is None or m.outcome is None:
                raise GraphError(f"node {me}: a written predicate needs command, executed "
                                 f"and outcome parents")
            out += [Edge(m.command, me), Edge(m.executed, me), Edge(m.outcome, me)]
    elif isinstance(m, VisibleModel):
        out = [Edge(src, me) for _, src in m.sources]
    return tuple(out)


# ── the builder ──────────────────────────────────────────────────────────────────────────────
def _stamp(provenance: Any) -> StampEntry:
    return StampEntry(provenance.source, provenance.model_version.revision,
                      provenance.model_version.label)


def _prior_qualifier(literal: Predicate) -> str:
    return f"{literal.name}({','.join(literal.args)})"


def build_graph(domain: DomainIR, problem: Optional[ProblemIR] = None) -> Graph:
    """The canonical graph of (`domain`, `problem`). Its only inputs are the two records.

    What the node table cannot hold is refused by name (`GraphError`), never dropped: an effect
    on a predicate that is not a state predicate (a registry domain can load one), and a skill
    named like one of the `RESERVED_SCOPES`."""
    if domain.is_registry_domain and problem is not None:
        raise GraphError("a registry (V1) domain has no problem; its graph is the domain's")
    if problem is not None:
        try:
            problem.validate(domain)
        except ValueError as exc:
            raise GraphError(f"the problem does not fit the domain: {exc}") from exc
    preds = tuple(PredicateEntry(str(p.name), tuple(p.param_types), p.fluent, p.observable)
                  for p in domain.predicates)
    by_name = {p.name: p for p in preds}
    state_preds = [p.name for p in preds if p.is_state]
    # What the node table cannot hold is refused by name, never dropped.
    for skill in domain.skills:
        if str(skill.name) in RESERVED_SCOPES:
            raise GraphError(f"skill {skill.name}: the scope name {skill.name!r} is reserved")
        for where, effects in skill._effect_groups():
            for e in effects:
                name = str(e.predicate.name)
                if name in by_name and not by_name[name].is_state:
                    raise GraphError(f"skill {skill.name}: {where} writes {name}, which is not "
                                     f"a state predicate; the node table has no next node "
                                     f"for it")

    def current_source(name: str) -> str:
        return node_id("state", "current" if by_name[name].is_state else "static", name)

    nodes: List[Node] = []

    # The state scope.
    priors = problem.hidden_prior if problem is not None else ()
    for p in preds:
        if p.is_state:
            mine = tuple((node_id("problem", "prior", _prior_qualifier(h.literal)),
                          tuple(h.literal.args))
                         for h in priors if str(h.literal.name) == p.name)
            nodes.append(_node("state", "current", p.name, CurrentModel(p.name, mine)))
    for p in preds:
        if not p.is_state:
            nodes.append(_node("state", "static", p.name, StaticModel(p.name)))

    # The problem scope.
    goal_id: Optional[str] = None
    if problem is not None:
        goal_sources = tuple(sorted({(str(lit.name), current_source(str(lit.name)))
                                     for lit in problem.goal}))
        goal = _node("problem", "goal", "", GoalModel(tuple(problem.goal), goal_sources))
        goal_id = goal.id
        nodes.append(goal)
        for h in problem.hidden_prior:
            nodes.append(_node("problem", "prior", _prior_qualifier(h.literal),
                               PriorModel(h.literal, h.p)))

    # One fragment per skill.
    channels = domain.observation_channels
    for skill in domain.skills:
        nodes.extend(_skill_nodes(skill, preds, by_name, state_preds, channels, goal_id,
                                  domain.is_registry_domain))

    order = {n.id: i for i, n in enumerate(nodes)}
    edges = sorted((e for n in nodes for e in _reads(n)),
                   key=lambda e: (order[e.child], order[e.parent]))
    carried = tuple(f"{record}.{name}" for record in CARRIED for name in sorted(CARRIED[record]))
    if domain.is_registry_domain:
        carried = ("DomainIR.provenance",) + carried
    graph = Graph(
        domain=domain.name,
        model_version=(domain.model_version.revision, domain.model_version.label),
        provenance=None if domain.is_registry_domain else _stamp(domain.provenance),
        types=tuple(domain.types),
        constants=tuple((c.name, c.type) for c in domain.constants),
        predicates=preds,
        channels=tuple(ChannelEntry(c.name, tuple(c.symbols)) for c in channels),
        parameters=tuple(ParameterEntry(p.name, (p.prior.a, p.prior.b), p.value, p.note)
                         for p in domain.parameters),
        skills=tuple(SkillEntry(str(s.name), s.is_declared, _stamp(s.provenance), s.depends_on)
                     for s in domain.skills),
        problem=(None if problem is None else ProblemEntry(
            problem.name, problem.domain, tuple((o.name, o.type) for o in problem.objects),
            tuple(problem.init))),
        nodes=tuple(nodes),
        edges=tuple(edges),
        carried=carried,
    )
    check_graph(graph)
    return graph


def _skill_nodes(skill: SkillIR, preds: Tuple[PredicateEntry, ...],
                 by_name: Mapping[str, PredicateEntry], state_preds: Sequence[str],
                 channels: Sequence[Any], goal_id: Optional[str], registry: bool) -> List[Node]:
    s = str(skill.name)
    command = node_id(s, "command")
    applicable = node_id(s, "applicable")
    executed = node_id(s, "executed")
    outcome = node_id(s, "outcome")

    def current_source(name: str) -> str:
        return node_id("state", "current" if by_name[name].is_state else "static", name)

    def next_source(name: str) -> str:
        return node_id(s, "next", name) if by_name[name].is_state else node_id("state",
                                                                               "static", name)

    def sources(names: Sequence[str], where: Any) -> Sources:
        return tuple(sorted({(n, where(n)) for n in names}))

    out: List[Node] = [_node(s, "command", "", CommandModel(s, tuple(skill.parameters),
                                                              tuple(skill.parameter_types)))]
    literals = tuple([LiftedLiteral(p, True) for p in skill.preconditions]
                     + [LiftedLiteral(p, False) for p in skill.negative_preconditions])
    out.append(_node(s, "applicable", "", ApplicableModel(
        command, literals, sources([str(a.predicate.name) for a in literals], current_source))))
    out.append(_node(s, "executed", "", ExecutedModel(applicable, goal_id)))

    cases = _cases([(c.when, c.distribution) for c in skill.outcome_cases]) \
        if len(skill.outcomes) >= 2 else ()
    read = [str(a.predicate.name) for c in cases for a in c.atoms
            if isinstance(a, LiftedLiteral)]
    nominal = skill.outcomes[0].label if len(skill.outcomes) == 1 else skill.outcome_label
    labels = tuple(o.label for o in skill.outcomes)
    out.append(_node(s, "outcome", "", OutcomeModel(command, executed, nominal, labels, cases,
                                                     sources(read, current_source))))

    groups = ([(o.label, o.effects) for o in skill.outcomes] if skill.outcomes
              else [(skill.outcome_label, skill.effects)])
    for name in state_preds:
        effects = []
        for label, group in groups:
            mine = [e for e in group if str(e.predicate.name) == name]
            if mine:
                effects.append(LabelEffects(
                    label,
                    tuple(tuple(e.predicate.args) for e in mine if not e.positive),
                    tuple(tuple(e.predicate.args) for e in mine if e.positive)))
        writes = bool(effects)
        out.append(_node(s, "next", name, NextModel(
            name, node_id("state", "current", name),
            command if writes else None, executed if writes else None,
            outcome if writes else None, tuple(effects))))

    if registry:
        return out
    listed = {co.channel: co for co in skill.observation_cases}
    for channel in channels:
        co = listed.get(channel.name)
        ocases = _cases([(c.when, c.distribution) for c in co.cases]) if co is not None else ()
        read = [str(a.predicate.name) for c in ocases for a in c.atoms
                if isinstance(a, LiftedLiteral)]
        out.append(_node(s, "observation", channel.name, ObservationModel(
            channel.name, channel.default, command, executed, ocases,
            sources(read, next_source))))
    visible = tuple(sorted((p.name, node_id(s, "next", p.name)) for p in preds
                           if p.fluent and p.observable))
    out.append(_node(s, "visible", "", VisibleModel(visible)))
    return out


# ── the check ────────────────────────────────────────────────────────────────────────────────
def check_graph(graph: Graph) -> None:
    """Raise `GraphError` unless every structural rule of decision 4 holds (see the module
    docstring)."""
    ids = [n.id for n in graph.nodes]
    if len(set(ids)) != len(ids):
        raise GraphError("a node id is used twice")
    for n in graph.nodes:
        if n.kind not in NODE_KINDS:
            raise GraphError(f"unknown node kind {n.kind!r} (node {n.id})")
        if n.id != node_id(n.scope, n.kind, n.qualifier):
            raise GraphError(f"node {n.id}: the id is not scope/kind/qualifier")
        if n.digest != node_digest(n.id, n.kind, n.model):
            raise GraphError(f"node {n.id}: the digest is not the digest of its content")
    known = set(ids)
    pairs = set()
    for e in graph.edges:
        if e.parent not in known or e.child not in known:
            raise GraphError(f"edge {e.parent} -> {e.child} joins a node that does not exist")
        if (e.parent, e.child) in pairs:
            raise GraphError(f"edge {e.parent} -> {e.child} is listed twice")
        pairs.add((e.parent, e.child))
    _topological(graph)
    for n in graph.nodes:
        want = {e.parent: (e.atoms, e.persistence) for e in n.reads()}
        have = {e.parent: (e.atoms, e.persistence) for e in graph.parents(n.id)}
        if set(want) != set(have):
            missing = sorted(set(want) - set(have))
            extra = sorted(set(have) - set(want))
            raise GraphError(f"node {n.id}: edges missing {missing}, edges not read {extra}")
        for parent, value in want.items():
            if have[parent] != value:
                raise GraphError(f"edge {parent} -> {n.id}: its atoms are not the atoms the "
                                 f"local model reads")
    skills = [s.name for s in graph.skills]
    for p in graph.predicates:
        if p.is_state:
            cur = node_id("state", "current", p.name)
            if cur not in known:
                raise GraphError(f"state predicate {p.name} has no current node")
            for s in skills:
                nxt = node_id(s, "next", p.name)
                if nxt not in known or not any(e.parent == cur and e.persistence
                                                for e in graph.parents(nxt)):
                    raise GraphError(f"state predicate {p.name}: no next node with a "
                                     f"persistence edge in {s}")
        elif node_id("state", "static", p.name) not in known:
            raise GraphError(f"observable static predicate {p.name} has no static node")
    for n in graph.nodes:
        if n.kind == "observation":
            for e in graph.parents(n.id):
                kind = graph.node(e.parent).kind
                if kind not in ("command", "executed", "next", "static"):
                    raise GraphError(f"node {n.id} reads {e.parent}, which is not a next or "
                                     f"a static node")


def _topological(graph: Graph) -> Tuple[Node, ...]:
    """The nodes in an order where every parent comes before its children; ties in node
    order. Raises on a cycle."""
    indegree = {n.id: 0 for n in graph.nodes}
    for e in graph.edges:
        indegree[e.child] += 1
    position = {n.id: i for i, n in enumerate(graph.nodes)}
    ready = sorted((i for i, d in indegree.items() if d == 0), key=position.__getitem__)
    out: List[Node] = []
    while ready:
        current = ready.pop(0)
        out.append(graph.node(current))
        for e in graph.children(current):
            indegree[e.child] -= 1
            if indegree[e.child] == 0:
                ready.append(e.child)
                ready.sort(key=position.__getitem__)
    if len(out) != len(graph.nodes):
        raise GraphError("the graph has a cycle")
    return tuple(out)


# ── the written projections ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class WrittenSkill:
    """One skill of the written view: the fields of `pomdp.dbn.SkillDBN`."""
    skill: str
    outcome_parents: Tuple[str, ...]
    children: Tuple[str, ...]
    observation_parents: Tuple[Tuple[str, Tuple[str, ...]], ...]


def _model(graph: Graph, id_: str, kind: type) -> Any:
    model = graph.node(id_).model
    if not isinstance(model, kind):
        raise GraphError(f"node {id_} does not hold a {kind.__name__}")
    return model


def written_view(graph: Graph) -> Tuple[WrittenSkill, ...]:
    """Per skill: the written atoms of `applicable` and of `outcome` in written order, without
    repeats; the predicates of the `next` nodes with an edge from `outcome`, sorted; per channel
    the skill lists, the written atoms of its `observation` node. From the graph alone."""
    out = []
    for skill in graph.skills:
        s = skill.name
        app: ApplicableModel = _model(graph, node_id(s, "applicable"), ApplicableModel)
        oc: OutcomeModel = _model(graph, node_id(s, "outcome"), OutcomeModel)
        texts = [_atom_text(a) for a in app.literals]
        texts += [_atom_text(a) for c in oc.cases for a in c.atoms]
        outcome = node_id(s, "outcome")
        children = sorted(graph.node(e.child).qualifier for e in graph.children(outcome)
                          if graph.node(e.child).kind == "next")
        observation = []
        for ch in graph.channels:
            id_ = node_id(s, "observation", ch.name)
            if id_ not in graph._by_id:
                continue
            om: ObservationModel = _model(graph, id_, ObservationModel)
            if om.cases:
                observation.append((ch.name, tuple(dict.fromkeys(
                    _atom_text(a) for c in om.cases for a in c.atoms))))
        out.append(WrittenSkill(s, tuple(dict.fromkeys(texts)), tuple(children),
                                tuple(observation)))
    return tuple(out)


def written_edge_triples(graph: Graph) -> FrozenSet[Tuple[str, str, str]]:
    """The written edges as triples, sign dropped and `parameter = constant` not counted:
    (skill, `outcome`, literal), (skill, `obs:<channel>`, literal), (skill, `child`,
    predicate). From the graph alone."""
    out: Set[Tuple[str, str, str]] = set()
    for skill in graph.skills:
        s = skill.name
        app: ApplicableModel = _model(graph, node_id(s, "applicable"), ApplicableModel)
        oc: OutcomeModel = _model(graph, node_id(s, "outcome"), OutcomeModel)
        out.update((s, "outcome", _text(a.predicate)) for a in app.literals)
        out.update((s, "outcome", _text(a.predicate)) for c in oc.cases for a in c.atoms
                   if isinstance(a, LiftedLiteral))
        for ch in graph.channels:
            id_ = node_id(s, "observation", ch.name)
            if id_ in graph._by_id:
                om: ObservationModel = _model(graph, id_, ObservationModel)
                out.update((s, "obs:" + ch.name, _text(a.predicate)) for c in om.cases
                           for a in c.atoms if isinstance(a, LiftedLiteral))
        out.update((s, "child", graph.node(e.child).qualifier)
                   for e in graph.children(node_id(s, "outcome"))
                   if graph.node(e.child).kind == "next")
    return frozenset(out)


def same_structure(g1: Graph, g2: Graph) -> bool:
    """The same node ids and, node by node, equal content digests."""
    d1 = {n.id: n.digest for n in g1.nodes}
    d2 = {n.id: n.digest for n in g2.nodes}
    return d1 == d2


# ── the value of one node ────────────────────────────────────────────────────────────────────
def _as_set(value: NodeValue, where: str) -> FrozenSet[Args]:
    if not isinstance(value, frozenset):
        raise GraphError(f"{where}: expected a set of argument tuples, got {value!r}")
    return cast(FrozenSet[Args], value)


def _as_bool(value: NodeValue, where: str) -> bool:
    if not isinstance(value, bool):
        raise GraphError(f"{where}: expected a truth value, got {value!r}")
    return value


def _as_binding(value: NodeValue, where: str) -> Dict[str, str]:
    if not isinstance(value, tuple):
        raise GraphError(f"{where}: expected a binding, got {value!r}")
    return dict(value)


def _resolve(args: Args, binding: Mapping[str, str]) -> Args:
    """A skill parameter shadows a constant; the wildcard stays."""
    return tuple(a if a == WILDCARD else binding.get(a, a) for a in args)


def _matches(pattern: Args, args: Args) -> bool:
    return len(pattern) == len(args) and all(p == WILDCARD or p == a
                                             for p, a in zip(pattern, args))


def _any_match(values: FrozenSet[Args], pattern: Args) -> bool:
    return any(_matches(pattern, args) for args in values)


def _atom_holds(atom: Atom, binding: Mapping[str, str], sources: Sources,
                parents: Mapping[str, NodeValue], where: str) -> bool:
    if isinstance(atom, ParameterEquals):
        if atom.parameter not in binding:
            raise GraphError(f"{where}: {atom.parameter} is not bound")
        return binding[atom.parameter] == atom.constant
    source = _source(sources, str(atom.predicate.name))
    if source not in parents:
        raise GraphError(f"{where}: no value for {source}")
    values = _as_set(parents[source], where)
    return _any_match(values, _resolve(tuple(atom.predicate.args), binding)) == atom.positive


def _context_holds(case: Case, binding: Mapping[str, str], sources: Sources,
                   parents: Mapping[str, NodeValue], where: str) -> bool:
    def all_hold(atoms: Sequence[Atom]) -> bool:
        return all(_atom_holds(a, binding, sources, parents, where) for a in atoms)
    return all_hold(case.context.own) and not any(all_hold(w) for w in case.context.earlier)


def _selected(cases: Sequence[Case], binding: Mapping[str, str], sources: Sources,
              parents: Mapping[str, NodeValue], where: str) -> Case:
    """The one case whose context holds; every context is evaluated."""
    holding = [c for c in cases if _context_holds(c, binding, sources, parents, where)]
    if len(holding) != 1:
        raise GraphError(f"{where}: {len(holding)} case contexts hold, not one")
    return holding[0]


def _distribution(distribution: Distribution, parameters: Mapping[str, Fraction]
                  ) -> NodeDistribution:
    if isinstance(distribution, Deterministic):
        return ((distribution.label, Fraction(1)),)
    if not isinstance(distribution, Bernoulli):
        raise GraphError(f"unknown distribution {distribution!r}")
    p = _probability(distribution.p, parameters)
    return ((distribution.then_label, p), (distribution.else_label, 1 - p))


def _probability(p: Probability, parameters: Mapping[str, Fraction]) -> Fraction:
    if isinstance(p, str):
        if p not in parameters:
            raise GraphError(f"no value for parameter {p!r}")
        return parameters[p]
    return p


def node_value(node: Node, parents: Mapping[str, NodeValue],
               parameters: Mapping[str, Fraction]) -> NodeDistribution:
    """The distribution of `node`'s value from the values of its parents and the parameter
    values, and nothing else. `parents` must name exactly the parents the node's local model
    reads. The `current`, `static` and `command` nodes are the inputs of a step (the state, the
    static facts of `init`, the ground action) and have no value to compute here."""
    want = {e.parent for e in node.reads()}
    if set(parents) != want:
        raise GraphError(f"node {node.id}: given parents {sorted(parents)}, its local model "
                         f"reads {sorted(want)}")
    m = node.model
    where = node.id
    one = Fraction(1)
    if isinstance(m, (CurrentModel, StaticModel, CommandModel)):
        raise GraphError(f"node {where}: a {node.kind} node is an input of the step")
    if isinstance(m, GoalModel):
        return ((all(tuple(lit.args) in _as_set(parents[_source(m.sources, str(lit.name))], where)
                     for lit in m.literals), one),)
    if isinstance(m, PriorModel):
        p = _probability(m.p, parameters)
        return ((True, p), (False, 1 - p))
    if isinstance(m, ApplicableModel):
        binding = _as_binding(parents[m.command], where)
        return ((all(_atom_holds(a, binding, m.sources, parents, where) for a in m.literals),
                 one),)
    if isinstance(m, ExecutedModel):
        goal = _as_bool(parents[m.goal], where) if m.goal is not None else False
        return ((_as_bool(parents[m.applicable], where) and not goal, one),)
    if isinstance(m, OutcomeModel):
        if not _as_bool(parents[m.executed], where):
            return ((None, one),)
        if not m.cases:
            return ((m.nominal, one),)
        binding = _as_binding(parents[m.command], where)
        return _distribution(_selected(m.cases, binding, m.sources, parents, where)
                             .distribution, parameters)
    if isinstance(m, NextModel):
        current = _as_set(parents[m.current], where)
        if not m.effects:
            return ((current, one),)
        assert m.executed is not None and m.outcome is not None and m.command is not None
        label = parents[m.outcome]
        if not _as_bool(parents[m.executed], where) or label is None:
            return ((current, one),)
        binding = _as_binding(parents[m.command], where)
        result = set(current)
        for group in m.effects:
            if group.label != label:
                continue
            for pattern in group.deletes:
                resolved = _resolve(pattern, binding)
                result = {args for args in result if not _matches(resolved, args)}
            for pattern in group.adds:
                result.add(_resolve(pattern, binding))
        return ((frozenset(result), one),)
    if isinstance(m, ObservationModel):
        if not _as_bool(parents[m.executed], where) or not m.cases:
            return ((m.default, one),)
        binding = _as_binding(parents[m.command], where)
        return _distribution(_selected(m.cases, binding, m.sources, parents, where)
                             .distribution, parameters)
    if isinstance(m, VisibleModel):
        return ((frozenset((name, args) for name, src in m.sources
                           for args in _as_set(parents[src], where)), one),)
    raise GraphError(f"node {where}: no local model of kind {node.kind}")


# ── evaluation on an instance ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Evaluation:
    """One step, computed by evaluating the graph's nodes."""
    applicable: bool
    executed: bool
    outcome: Tuple[Tuple[str, Fraction], ...]
    outcome_case: Optional[int]
    joint: Dict[Tuple[State, Observation], Fraction]


def _declared(graph: Graph, grounding: Grounding) -> None:
    if graph.is_registry:
        raise GraphError("a registry (V1) domain has no ground view")
    if graph.problem is None:
        raise GraphError("the graph was built without a problem")
    if (grounding.domain.name, grounding.problem.name) != (graph.domain, graph.problem.name):
        raise GraphError(f"the grounding is of {grounding.domain.name}/{grounding.problem.name}, "
                         f"the graph of {graph.domain}/{graph.problem.name}")


def _inputs(graph: Graph, grounding: Grounding, state: State,
            slice_: str, scope: str) -> Dict[str, NodeValue]:
    """The input values: the state's literals as the values of the `current` nodes (or of the
    `next` nodes of `scope` when `slice_` is `next`) and the static facts as the values of the
    `static` nodes."""
    values: Dict[str, NodeValue] = {}
    for p in graph.predicates:
        if p.is_state:
            id_ = node_id("state", "current", p.name) if slice_ == "current" \
                else node_id(scope, "next", p.name)
            values[id_] = frozenset(args for name, args in state if name == p.name)
        else:
            values[node_id("state", "static", p.name)] = frozenset(
                args for name, args in grounding.static_facts if name == p.name)
    return values


def _command(graph: Graph, grounding: Grounding, action: GroundAction) -> Tuple[str, Binding]:
    command = node_id(action.skill, "command")
    model: CommandModel = _model(graph, command, CommandModel)
    binding = grounding.binding(action)
    return command, tuple((p, binding[p]) for p in model.parameters)


def evaluate(graph: Graph, grounding: Grounding, state: State,
             action: GroundAction) -> Evaluation:
    """The joint distribution of next state and observation for (`state`, `action`), from the
    nodes' local models along the edges. The state enters only as the values of the `current`
    nodes, the static facts only as those of the `static` nodes, the action only as the value of
    the `command` node; the next state is read from the `next` nodes, the observation from the
    `visible` and `observation` nodes."""
    _declared(graph, grounding)
    parameters = graph.parameter_values()
    values = _inputs(graph, grounding, state, "current", action.skill)
    command, binding = _command(graph, grounding, action)
    values[command] = binding
    scope = action.skill
    wanted = [n for n in _topological(graph)
              if n.kind not in _INPUT_KINDS and (n.scope == scope or n.kind == "goal")]
    next_nodes = [n for n in graph.scope(scope) if n.kind == "next"]
    observations = [node_id(scope, "observation", ch.name) for ch in graph.channels]
    visible = node_id(scope, "visible")
    joint: Dict[Tuple[State, Observation], Fraction] = {}
    first: Dict[str, NodeValue] = {}

    def run(i: int, vals: Dict[str, NodeValue], weight: Fraction) -> None:
        if i == len(wanted):
            if not first:
                first.update(vals)
            post = frozenset((n.qualifier, args) for n in next_nodes
                             for args in _as_set(vals[n.id], n.id))
            vis = vals[visible]
            if not isinstance(vis, frozenset):
                raise GraphError(f"{visible}: not a set of literals")
            symbols = tuple(str(vals[o]) for o in observations)
            key = (post, (cast(FrozenSet[GroundLiteral], vis), symbols))
            joint[key] = joint.get(key, Fraction(0)) + weight
            return
        node = wanted[i]
        given = {e.parent: vals[e.parent] for e in graph.parents(node.id) if e.parent in vals}
        missing = [e.parent for e in graph.parents(node.id) if e.parent not in vals]
        if missing:
            raise GraphError(f"node {node.id}: parents {missing} have no value")
        for value, p in node_value(node, given, parameters):
            if p == 0:
                continue
            run(i + 1, {**vals, node.id: value}, weight * p)

    run(0, values, Fraction(1))
    applicable = _as_bool(first[node_id(scope, "applicable")], "applicable")
    executed = _as_bool(first[node_id(scope, "executed")], "executed")
    outcome_node = graph.node(node_id(scope, "outcome"))
    om = outcome_node.model
    assert isinstance(om, OutcomeModel)
    outcome: Tuple[Tuple[str, Fraction], ...] = ()
    case: Optional[int] = None
    if executed:
        given = {e.parent: first[e.parent] for e in graph.parents(outcome_node.id)}
        outcome = tuple((str(v), p) for v, p in node_value(outcome_node, given, parameters))
        if om.cases:
            case = _selected(om.cases, dict(binding), om.sources, given, outcome_node.id).position
    return Evaluation(applicable, executed, outcome, case, joint)


def selected_case(graph: Graph, grounding: Grounding, node_id_: str, action: GroundAction,
                  state: State) -> int:
    """The position of the one case of an `outcome` or `observation` node whose context holds,
    `state` being the slice the node reads (current for `outcome`, next for `observation`).
    Every case's context is evaluated; raises unless exactly one holds."""
    _declared(graph, grounding)
    node = graph.node(node_id_)
    m = node.model
    if not isinstance(m, (OutcomeModel, ObservationModel)) or not m.cases:
        raise GraphError(f"node {node_id_} has no decision list")
    if node.scope != action.skill:
        raise GraphError(f"node {node_id_} is not in the scope of {action.name}")
    slice_ = "current" if isinstance(m, OutcomeModel) else "next"
    values = _inputs(graph, grounding, state, slice_, node.scope)
    _, binding = _command(graph, grounding, action)
    return _selected(m.cases, dict(binding), m.sources, values, node_id_).position


def initial(graph: Graph, grounding: Grounding) -> List[Tuple[State, Fraction]]:
    """The initial distribution: the observable fluents of `init`, and the hidden literals with
    their probabilities from the `prior` nodes, joined to the `current` nodes by their edges."""
    _declared(graph, grounding)
    parameters = graph.parameter_values()
    priors = [n for n in graph.nodes if n.kind == "prior"]
    options = [node_value(n, {}, parameters) for n in priors]
    out: List[Tuple[State, Fraction]] = []
    for choice in itertools.product(*options):
        state = set(grounding.init_fluents)
        weight = Fraction(1)
        for n, (value, p) in zip(priors, choice):
            weight *= p
            if value is True:
                for e in graph.children(n.id):
                    target = graph.node(e.child)
                    if target.kind == "current":
                        for atom in e.atoms:
                            assert isinstance(atom, LiftedLiteral)
                            state.add((target.qualifier, tuple(atom.predicate.args)))
        out.append((frozenset(state), weight))
    return out


# ── S1b: activity of a case (decision 4) ─────────────────────────────────────────────────────
#: The most distinct atoms of one node that `case_status` and `dependencies` enumerate.
MAX_ATOMS = 16

#: An atom with its sign dropped: a lifted predicate pattern or a `parameter = constant` test.
Unsigned = Union[Predicate, ParameterEquals]


def _unsigned(atom: Atom) -> Unsigned:
    return atom if isinstance(atom, ParameterEquals) else atom.predicate


def _key(atom: Unsigned) -> Tuple[str, ...]:
    if isinstance(atom, ParameterEquals):
        return ("=", atom.parameter, atom.constant)
    return ("p", str(atom.name)) + tuple(atom.args)


def _distinct(atoms: Sequence[Atom]) -> List[Unsigned]:
    """The distinct unsigned atoms, in order of first occurrence."""
    seen: Dict[Tuple[str, ...], Unsigned] = {}
    for atom in atoms:
        seen.setdefault(_key(_unsigned(atom)), _unsigned(atom))
    return list(seen.values())


class _Space:
    """The assignments of truth values to a node's distinct unsigned atoms that the atoms
    allow: each lifted pattern is a free truth value; a parameter equals at most one constant."""

    def __init__(self, atoms: Sequence[Unsigned], where: str) -> None:
        if len(atoms) > MAX_ATOMS:
            raise GraphError(f"{where}: {len(atoms)} distinct atoms; the activity and the labels "
                             f"enumerate at most {MAX_ATOMS}, and are not approximated")
        self.atoms = list(atoms)
        self.index = {_key(a): i for i, a in enumerate(self.atoms)}
        self.by_parameter: Dict[str, List[int]] = {}
        for i, a in enumerate(self.atoms):
            if isinstance(a, ParameterEquals):
                self.by_parameter.setdefault(a.parameter, []).append(i)

    def allowed(self, values: Tuple[bool, ...]) -> bool:
        return all(sum(values[i] for i in group) <= 1 for group in self.by_parameter.values())

    def assignments(self) -> List[Tuple[bool, ...]]:
        return [v for v in itertools.product((False, True), repeat=len(self.atoms))
                if self.allowed(v)]

    def holds(self, atom: Atom, values: Tuple[bool, ...]) -> bool:
        value = values[self.index[_key(_unsigned(atom))]]
        return value if isinstance(atom, ParameterEquals) else value == atom.positive

    def all_hold(self, atoms: Sequence[Atom], values: Tuple[bool, ...]) -> bool:
        return all(self.holds(a, values) for a in atoms)


def _decision_list(graph: Graph, node_id_: str) -> Tuple[Case, ...]:
    model = graph.node(node_id_).model
    if not isinstance(model, (OutcomeModel, ObservationModel)) or not model.cases:
        raise GraphError(f"node {node_id_} has no decision list")
    return model.cases


def _status(cases: Sequence[Case], space: _Space) -> Tuple[str, ...]:
    values = space.assignments()
    out = []
    for case in cases:
        if not any(space.all_hold(case.context.own, v) for v in values):
            out.append("contradictory")
        elif not any(space.all_hold(case.context.own, v)
                     and not any(space.all_hold(w, v) for w in case.context.earlier)
                     for v in values):
            out.append("shadowed")
        else:
            out.append("possible")
    return tuple(out)


def case_status(graph: Graph, node_id_: str) -> Tuple[str, ...]:
    """Per case of the node's decision list, in order: `contradictory` (its own atoms cannot
    hold together), `shadowed` (they can, and its context cannot: the earlier cases cover it,
    one alone or several together) or `possible`. Over the node's own atoms only, by
    enumerating every assignment they allow; no instance."""
    cases = _decision_list(graph, node_id_)
    space = _Space(_distinct([a for c in cases for a in c.atoms]), node_id_)
    return _status(cases, space)


def case_activity(graph: Graph, grounding: Grounding, node_id_: str,
                  states: Iterable[State]) -> Tuple[str, ...]:
    """Per case: `contradictory`, `shadowed`, `unreached` or `active` on the instance. A case of
    an `outcome` node is active when an executed step from a state of `states` by a ground
    action of the skill selects it; a case of an `observation` node when it is selected on a
    next state such a step gives with positive probability. The selection is the graph's own
    (`evaluate`, `selected_case`). `states` is read once (an iterator is materialized)."""
    states = tuple(states)
    _declared(graph, grounding)
    status = case_status(graph, node_id_)
    node = graph.node(node_id_)
    selected: set = set()
    for action in grounding.actions:
        if action.skill != node.scope:
            continue
        for state in states:
            found = evaluate(graph, grounding, state, action)
            if not found.executed:
                continue
            if node.kind == "outcome":
                selected.add(found.outcome_case)
            else:
                for post in {post for (post, _) in found.joint}:
                    selected.add(selected_case(graph, grounding, node_id_, action, post))
    return tuple(s if s != "possible" else ("active" if i in selected else "unreached")
                 for i, s in enumerate(status))


def equivalent_cases(graph: Graph, grounding: Grounding, node_id_: str,
                     states: Iterable[State]) -> Tuple[Tuple[int, int], ...]:
    """The pairs of positions `(i, j)`, `i < j`, of cases of an `outcome` or `observation`
    node that are written differently (different content digests), whose written conditions
    (their own atoms, not their contexts) hold on exactly the same evaluation points, and whose
    distributions are equal in the written form (decision 5, `equivalent_on_instance`).

    The evaluation points are those `case_activity` reads: for an `outcome` node, a state of
    `states` with a ground action of the skill whose step is executed; for an `observation`
    node, a next state such a step gives with positive probability, with its action. No point,
    or fewer than two cases in the graph's list: no pair. Another kind of node or an unknown
    node: the error `case_activity` gives for it. Reads the graph; stores nothing in it."""
    states = tuple(states)
    _declared(graph, grounding)
    node = graph.node(node_id_)
    m = node.model
    if not isinstance(m, (OutcomeModel, ObservationModel)):
        raise GraphError(f"node {node_id_} has no decision list")
    cases = m.cases
    if len(cases) < 2:
        return ()
    slice_ = "current" if isinstance(m, OutcomeModel) else "next"
    points: Dict[Tuple[State, str], Tuple[Dict[str, NodeValue], Dict[str, str]]] = {}
    for action in grounding.actions:
        if action.skill != node.scope:
            continue
        _, binding = _command(graph, grounding, action)
        for state in states:
            found = evaluate(graph, grounding, state, action)
            if not found.executed:
                continue
            read = [state] if slice_ == "current" else [
                post for (post, _), p in found.joint.items() if p > 0]
            for s in read:
                points.setdefault((s, action.name), (
                    _inputs(graph, grounding, s, slice_, node.scope), dict(binding)))
    if not points:
        return ()
    held = [frozenset(k for k in points if all(
        _atom_holds(a, points[k][1], m.sources, points[k][0], node_id_)
        for a in c.context.own)) for c in cases]
    return tuple((i, j) for i in range(len(cases)) for j in range(i + 1, len(cases))
                 if cases[i].digest != cases[j].digest and held[i] == held[j]
                 and cases[i].distribution.canonical() == cases[j].distribution.canonical())


# ── S1b: the dependency labels (decision 6) ──────────────────────────────────────────────────
@dataclass(frozen=True)
class Dependency:
    """One written atom of a node, its sign dropped, with its labels (decision 6). `inactive`
    gives a reason or is None: three reasons from the local model alone, and then `effective`
    is false (`contradictory`, `shadowed`, `redundant`); one from an instance and a set of
    states, given only when `dependencies` is given a grounding and states (`unreached`:
    effective in the model, and no case that tests it is selected from the states given)."""
    node: str
    atom: Unsigned
    written: bool
    effective: bool
    inactive: Optional[str]  # None, "contradictory", "shadowed", "redundant" or "unreached"
    declared: str                    # "not_declared", "covered", "not_covered", "not_applicable"


def covers(pattern: Predicate, atom: Predicate) -> bool:
    """A declared pattern covers a written atom: equal names and, position by position, the
    pattern's argument is the wildcard or equals the atom's (a wildcard in the atom is covered
    only by a wildcard). The sign is not part of either."""
    return (str(pattern.name) == str(atom.name) and len(pattern.args) == len(atom.args)
            and all(p == WILDCARD or p == a for p, a in zip(pattern.args, atom.args)))


def _skill_entry(graph: Graph, name: str) -> SkillEntry:
    for skill in graph.skills:
        if skill.name == name:
            return skill
    raise GraphError(f"no skill {name!r}")


def _declared_label(graph: Graph, skill: str, atom: Unsigned) -> str:
    if isinstance(atom, ParameterEquals):
        return "not_applicable"
    declared = _skill_entry(graph, skill).depends_on
    if declared is None:
        return "not_declared"
    return "covered" if any(covers(p, atom) for p in declared) else "not_covered"


def _same(a: Distribution, b: Distribution) -> bool:
    """The same distribution: the same form, labels and parameter name (or constant)."""
    return a == b


def dependencies(graph: Graph, node_id_: str, grounding: Optional[Grounding] = None,
                 states: Optional[Iterable[State]] = None) -> Tuple[Dependency, ...]:
    """The written atoms of an `applicable`, `outcome` or `observation` node, sign dropped, in
    order of first occurrence, each with its labels. Without a grounding and states, read from
    the local model alone: `effective`, and when it is false the model's reason. With both, for
    a decision list only, the activity of its cases is computed here by `case_activity` on
    that instance and those states: an atom the model leaves active (`inactive` None) and
    that no `active` case tests (every case testing it is `unreached`, `contradictory` or
    `shadowed`, at least one `unreached`) gets `inactive="unreached"`; `effective` stays
    true. One of the two without the other is refused, and so are both for a node without a
    decision list (`applicable` included). A node whose decision list is absent writes no atom:
    `()`, with or without a grounding and states."""
    node = graph.node(node_id_)
    m = node.model
    testers: Dict[int, List[int]] = {}
    activity: Optional[Tuple[str, ...]] = None
    if (grounding is None) != (states is None):
        raise GraphError(f"node {node_id_}: a grounding and states are given together or not "
                         f"at all")
    if isinstance(m, (OutcomeModel, ObservationModel)) and not m.cases:
        return ()                    # an absent decision list writes no atom
    if grounding is not None and states is not None:
        if not isinstance(m, (OutcomeModel, ObservationModel)):
            raise GraphError(f"node {node_id_}: an activity is computed only for a decision "
                             f"list")
        activity = case_activity(graph, grounding, node_id_, states)
    if isinstance(m, ApplicableModel):
        atoms: List[Atom] = list(m.literals)
        space = _Space(_distinct(atoms), node_id_)
        values = space.assignments()

        def result(v: Tuple[bool, ...]) -> Any:
            return space.all_hold(atoms, v)
        # The conjunction is one case: unsatisfiable means every atom is contradictory.
        tested = {i: ["possible" if any(result(v) for v in values) else "contradictory"]
                  for i in range(len(space.atoms))}
    elif isinstance(m, (OutcomeModel, ObservationModel)):
        cases = m.cases
        atoms = [a for c in cases for a in c.atoms]
        space = _Space(_distinct(atoms), node_id_)
        values = space.assignments()
        status = _status(cases, space)

        def result(v: Tuple[bool, ...]) -> Any:
            for case in cases:
                if space.all_hold(case.atoms, v):
                    return case.distribution
            raise GraphError(f"{node_id_}: no case holds")
        testers = {i: [k for k, c in enumerate(cases)
                       if any(_key(_unsigned(a)) == _key(atom) for a in c.atoms)]
                   for i, atom in enumerate(space.atoms)}
        tested = {i: [status[k] for k in ks] for i, ks in testers.items()}
    else:
        raise GraphError(f"node {node_id_}: dependencies are labelled on applicable, outcome "
                         f"and observation nodes")
    if not space.atoms:
        return ()
    results = {v: result(v) for v in values}
    out = []
    for i, atom in enumerate(space.atoms):
        effective = False
        for v in values:
            if v[i]:
                continue
            w = v[:i] + (True,) + v[i + 1:]
            if w in results and not _same_result(results[v], results[w]):
                effective = True
                break
        inactive: Optional[str] = None
        if not effective:
            kinds = tested[i]
            if all(k == "contradictory" for k in kinds):
                inactive = "contradictory"
            elif all(k in ("contradictory", "shadowed") for k in kinds):
                inactive = "shadowed"
            else:
                inactive = "redundant"
        elif activity is not None:
            # The activity is this node's own, computed above: an effective atom is tested by
            # a case its status calls possible, whose activity is `active` or `unreached`;
            # with no `active` tester, one is `unreached`.
            on_instance = [activity[k] for k in testers[i]]
            if "active" not in on_instance:
                inactive = "unreached"
        out.append(Dependency(node_id_, atom, True, effective, inactive,
                              _declared_label(graph, node.scope, atom)))
    return tuple(out)


def _same_result(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return _same(a, b)


# ── S1b: the coverage of declared dependencies (decision 6) ──────────────────────────────────
@dataclass(frozen=True)
class Coverage:
    """A skill's declared dependencies against its written atoms on a predicate."""
    skill: str
    declared: Optional[Tuple[Predicate, ...]]
    uncovered: Tuple[Predicate, ...]
    unused: Tuple[Predicate, ...]


def _written_literal_atoms(graph: Graph, skill: str) -> List[Predicate]:
    """The written atoms on a predicate (sign dropped; a `parameter = constant` test is not one)
    of the skill's `applicable`, `outcome` and `observation` nodes, in order of first
    occurrence. Decision 6's "state atom": an atom on an observable static predicate is one."""
    ids = [node_id(skill, "applicable"), node_id(skill, "outcome")]
    ids += [node_id(skill, "observation", ch.name) for ch in graph.channels]
    atoms: List[Atom] = []
    for id_ in ids:
        if id_ not in graph._by_id:
            continue
        m = graph.node(id_).model
        if isinstance(m, ApplicableModel):
            atoms += list(m.literals)
        elif isinstance(m, (OutcomeModel, ObservationModel)):
            atoms += [a for c in m.cases for a in c.atoms]
    return [a for a in _distinct(atoms) if isinstance(a, Predicate)]


def coverage(graph: Graph) -> Tuple[Coverage, ...]:
    """Per skill: what it declares (`None`, `()` or the patterns), the written atoms on a
    predicate (observable statics included) no declared pattern covers (empty when not
    declared), the declared patterns that cover no such written atom."""
    out = []
    for skill in graph.skills:
        written = _written_literal_atoms(graph, skill.name)
        declared = skill.depends_on
        if declared is None:
            out.append(Coverage(skill.name, None, (), ()))
            continue
        uncovered = tuple(a for a in written if not any(covers(p, a) for p in declared))
        unused = tuple(p for p in declared if not any(covers(p, a) for a in written))
        out.append(Coverage(skill.name, declared, uncovered, unused))
    return tuple(out)


def check_coverage(graph: Graph) -> None:
    """Raise `GraphError` naming the skill and the atoms when a skill that declares its
    dependencies writes an atom on a predicate (observable statics included) no declared
    pattern covers. A skill that does not
    declare is never refused; an unused pattern is reported by `coverage`, not refused."""
    for c in coverage(graph):
        if c.uncovered:
            atoms = ", ".join(f"{a.name}({','.join(a.args)})" for a in c.uncovered)
            raise GraphError(f"skill {c.skill} declares its dependencies and does not cover "
                             f"{atoms}")


# ── S1b: the parents the graph lists for a target (decision 6) ───────────────────────────────
#: The target names of the edge view (`pomdp.structure`), restated here.
APPLICABLE = "applicable"
CHANGE = "change:"
OBSERVATION = "obs:"


def _ground_atoms(graph: Graph, grounding: Grounding, id_: str,
                  binding: Mapping[str, str]) -> set:
    """The groundings, under `binding`, of the lifted atoms on the edges into node `id_`."""
    out: set = set()
    for e in graph.parents(id_):
        for atom in e.atoms:
            if isinstance(atom, LiftedLiteral):
                pattern = _resolve(tuple(atom.predicate.args), binding)
                out.update(grounding.all_groundings(str(atom.predicate.name), pattern))
    return out


def _parse_literal(text: str) -> GroundLiteral:
    if not text.endswith(")") or "(" not in text:
        raise GraphError(f"not a ground literal: {text!r}")
    name, _, rest = text[:-1].partition("(")
    return (name, tuple(a for a in rest.split(",") if a))


def _state_literal(graph: Graph, grounding: Grounding, text: str) -> GroundLiteral:
    """The ground literal `text` names; refused unless it is a ground literal of a state
    predicate of the instance."""
    literal = _parse_literal(text)
    name, args = literal
    if not any(p.name == name and p.is_state for p in graph.predicates):
        raise GraphError(f"change:{text}: {name} is not a state predicate of the graph")
    arity = len(graph.predicate(name).param_types)
    if len(args) != arity or literal not in grounding.all_groundings(name, (WILDCARD,) * arity):
        raise GraphError(f"change:{text}: not a ground literal of {name} on the instance")
    return literal


def listed_parents(graph: Graph, grounding: Grounding, action: GroundAction,
                   target: str) -> FrozenSet[GroundLiteral]:
    """The ground literals the graph lists as parents of `target` for `action`, from the atoms
    on the edges into the skill's nodes: `applicable`, the precondition patterns of both signs;
    `change:<literal>`, those, the atoms of the `outcome` node and the literal itself;
    `obs:<channel>`, the atoms of that channel's `observation` node (a `parameter = constant`
    test is not listed; observable statics are). A wildcard grounds
    to every literal it matches over the typed objects. The goal is not listed."""
    _declared(graph, grounding)
    skill = action.skill
    _, binding_pairs = _command(graph, grounding, action)
    binding = dict(binding_pairs)
    if target == APPLICABLE:
        return frozenset(_ground_atoms(graph, grounding, node_id(skill, "applicable"), binding))
    if target.startswith(CHANGE):
        out = _ground_atoms(graph, grounding, node_id(skill, "applicable"), binding)
        out |= _ground_atoms(graph, grounding, node_id(skill, "outcome"), binding)
        out.add(_state_literal(graph, grounding, target[len(CHANGE):]))
        return frozenset(out)
    if target.startswith(OBSERVATION):
        id_ = node_id(skill, "observation", target[len(OBSERVATION):])
        graph.node(id_)
        return frozenset(_ground_atoms(graph, grounding, id_, binding))
    raise GraphError(f"unknown target {target!r}")


__all__ = [
    "CARRIED", "Case", "Context", "Edge", "Evaluation", "Graph", "GraphError", "MAPPED",
    "NODE_KINDS", "Node", "RESERVED_SCOPES", "WrittenSkill", "build_graph", "case_digest", "check_graph",
    "evaluate", "initial", "node_digest", "node_value", "same_structure", "selected_case",
    "written_edge_triples", "written_view",
    # the local models and the tables
    "ApplicableModel", "ChannelEntry", "CommandModel", "CurrentModel", "ExecutedModel",
    "GoalModel", "LabelEffects", "NextModel", "ObservationModel", "OutcomeModel",
    "ParameterEntry", "PredicateEntry", "PriorModel", "ProblemEntry", "SkillEntry",
    "StampEntry", "StaticModel", "VisibleModel",
    # S1b
    "APPLICABLE", "CHANGE", "Coverage", "Dependency", "MAX_ATOMS", "OBSERVATION",
    "case_activity", "case_status", "check_coverage", "coverage", "covers", "dependencies",
    "listed_parents",
    # S2b
    "equivalent_cases",
]
