"""The patch frame of ADR T12 (decisions 1, 2, 5, 7 and 8): the written document and its
`structure` digest, the lineage of case identities with its log, `apply` with validation, typed
refusals and atomicity, and the nine operations on a decision list.

Everything here is a pure function on values: a document is copied on the way in and on the way
out, so a refused or uncommitted patch leaves no trace. A patch is a tuple of operations; it is
applied to a copy of the written document, operation by operation, and the final document must
pass the existing checks of T9 to T11 whole (`pomdp.generation.check_document` with the origin's
interface, then `accept`), T12's own rules, and the coverage of declared dependencies.

`apply`, `commit` and `lineage_from_json` share one step function (`_run`): a stored id map is
checked against the same code that made it.

Imports: the standard library, `shared`, `pomdp.graph`, `pomdp.generation` and `pomdp.fit`
(`Site`); `pomdp.ground` is allowed and not needed. Not `pomdp.repair` (the old side of gate item 14),
`pomdp.structure`, `pomdp.reference`, `pomdp.compile` or `pomdp.dbn`.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import (
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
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
    ProblemIR,
)
from shared.versioning import ModelVersion

from pomdp.fit import Site
from pomdp.generation import (
    PLACEHOLDER_PROVENANCE,
    PLACEHOLDER_VERSION,
    Stamp,
    accept,
    canonical_key,
    check_document,
    interface_of,
    interface_problems,
)
from pomdp.graph import (
    GraphError,
    build_graph,
    case_status,
    case_digest as graph_case_digest,
    check_coverage,
    covers,
    node_id,
    written_edge_triples,
)

#: The format tag of a serialized patch log.
LOG_FORMAT = "maaos-t12-patch-log/1"
#: The skill keys of `DomainIR.canonical()` that a written document does not carry (rules F4,
#: F7, F9; the same list as `tests.t9_curves.CANONICAL_ONLY`).
CANONICAL_ONLY = ("cost", "dependencies", "observations", "predicted_world_effects",
                  "provenance")
#: The stamp `accept` gets when a lineage is opened without one, and when a log is read back.
LOAD_STAMP = Stamp(ModelVersion(0, "t12-lineage"), "a T12 lineage")
#: The `pomdp.fit.Site` kinds of a decision list (the values of `pomdp.fit.OUTCOME_SITE` and
#: `pomdp.fit.OBSERVATION_SITE`, restated: this module imports only `Site` from `pomdp.fit`).
OUTCOME_SITE = "outcome"
OBSERVATION_SITE = "observation"

PROVISIONAL = "provisional"
COMMITTED = "committed"
ROLLED_BACK = "rolled back"
#: The three statuses of a patch stamp (decision 8).
STATUSES = (PROVISIONAL, COMMITTED, ROLLED_BACK)

# ── refusals (decision 7, "Refusals are typed") ───────────────────────────────────────────────
MISSING_ADDRESS = "missing_address"            # unknown node, unknown or retired case, position
BAD_ATOM = "bad_atom"                          # wrong type, arity or variable binding
UNKNOWN_NAME = "unknown_name"                  # predicate, label, parameter, channel, symbol
DUPLICATE = "duplicate"                        # the operation creates a duplicate atom
UNDECLARED_DEPENDENCY = "undeclared_dependency"  # an atom outside a declared `depends_on`
LAST_CASE_CONDITIONAL = "last_case_conditional"
MERGE_CONDITION = "merge_condition"            # `drop` not directly before `keep`, or not wider
NOT_RETIRED = "not_retired"                    # `restore_case` of an id that is not retired
DROP_KEYS = "drop_keys"                        # a key the removal does not empty
UNKNOWN_OPERATION = "unknown_operation"
INTERFACE_CHANGE = "interface_change"
BAD_DEPENDENCY_FORM = "bad_dependency_form"    # a `depends_on` that is not a list of patterns
EXISTING_CHECK = "existing_check"              # what the final checks refuse and nothing typed
STALE_HEAD = "stale_head"                      # `commit` of a patch stated at another head
LOG_MISMATCH = "log_mismatch"                  # a stored log that its replay does not give
UNKNOWN_FORMAT = "unknown_format"
NOT_CANONICAL = "not_canonical"                # an origin not in the written form
REASONS = (MISSING_ADDRESS, BAD_ATOM, UNKNOWN_NAME, DUPLICATE, UNDECLARED_DEPENDENCY,
           LAST_CASE_CONDITIONAL, MERGE_CONDITION, NOT_RETIRED, DROP_KEYS, UNKNOWN_OPERATION,
           INTERFACE_CHANGE, BAD_DEPENDENCY_FORM, EXISTING_CHECK, STALE_HEAD, LOG_MISMATCH,
           UNKNOWN_FORMAT, NOT_CANONICAL)


class PatchRefused(ValueError):
    """A refused patch: a typed `reason` (one of `REASONS`), the index of the operation (None
    for a check of the final document as a whole) and the message."""

    def __init__(self, reason: str, index: Optional[int], message: str) -> None:
        if reason not in REASONS:
            raise ValueError(f"unknown refusal reason {reason!r}")
        super().__init__(f"{reason} (operation {index}): {message}")
        self.reason = reason
        self.index = index
        self.message = message


# ── 1. the written document and its digest ──────────────────────────────────────────────────
Document = Dict[str, Any]


def written_document(domain: DomainIR, problem: ProblemIR) -> Document:
    """The origin document of a model that exists only as an IR pair: the canonical form without
    the canonical-only skill keys and without parameter values, with the placeholder version
    and provenance of the interface. `depends_on` is kept when present."""
    d = domain.canonical()
    for s in d["skills"]:
        for k in CANONICAL_ONLY:
            s.pop(k, None)
    for q in d.get("parameters", []):
        q.pop("value", None)
    d["model_version"] = PLACEHOLDER_VERSION
    d["provenance"] = dict(PLACEHOLDER_PROVENANCE)
    return {"domain": d, "problem": problem.canonical()}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def structure_digest(document: Mapping[str, Any]) -> str:
    """The `structure` digest (decision 2): the sha256 of the canonical JSON of the domain part
    with the version and provenance stamps left out (the domain's and any skill's) and no
    parameter value, and the problem's hidden prior (JSON null when the key is absent). List
    order is kept."""
    domain = {k: v for k, v in document["domain"].items()
              if k not in ("model_version", "provenance")}
    domain["skills"] = [{k: v for k, v in s.items() if k != "provenance"}
                        for s in domain.get("skills", [])]
    if isinstance(domain.get("parameters"), list):        # an absent key stays absent
        domain["parameters"] = [{k: v for k, v in q.items() if k != "value"}
                                if isinstance(q, dict) else q for q in domain["parameters"]]
    return _sha(canonical_key({"domain": domain,
                               "hidden_prior": document["problem"].get("hidden_prior")}))


def case_digest(case: Mapping[str, Any]) -> str:
    """The content digest of a written case: the graph's (`pomdp.graph.case_digest`) of its
    parsed atoms and distribution."""
    return graph_case_digest([atom_from_json(a) for a in case.get("when", [])],
                             distribution_from_json(case["distribution"]))


# ── atoms and distributions as JSON ──────────────────────────────────────────────────────────
def _predicate_from_json(data: Any) -> Predicate:
    if not isinstance(data, dict) or not set(data) <= {"name", "args"} \
            or not isinstance(data.get("name"), str):
        raise ValueError(f"bad predicate {data!r}")
    args = data.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError(f"bad arguments {args!r}")
    return Predicate(data["name"], tuple(args))  # type: ignore[arg-type]


def _ir(build: Any) -> Any:
    """Build an IR value; whatever the constructor raises becomes a `ValueError`."""
    try:
        return build()
    except (TypeError, ZeroDivisionError, ArithmeticError) as e:
        raise ValueError(f"{type(e).__name__}: {e}") from None


def atom_from_json(data: Any) -> Atom:
    """An atom from its JSON; anything that is not one raises `ValueError` (only)."""
    if isinstance(data, dict) and set(data) == {"equals"}:
        pair = data["equals"]
        if not isinstance(pair, list) or len(pair) != 2 \
                or not all(isinstance(x, str) for x in pair):
            raise ValueError(f"bad equals {pair!r}")
        return _ir(lambda: ParameterEquals(pair[0], pair[1]))  # type: ignore[no-any-return]
    if isinstance(data, dict) and set(data) == {"literal", "positive"} \
            and isinstance(data["positive"], bool):
        predicate = _ir(lambda: _predicate_from_json(data["literal"]))
        return _ir(lambda: LiftedLiteral(predicate, data["positive"]))  # type: ignore[no-any-return]
    raise ValueError(f"bad atom {data!r}")


def distribution_from_json(data: Any) -> Distribution:
    """A distribution from its JSON; anything that is not one raises `ValueError` (only)."""
    if isinstance(data, dict) and set(data) == {"deterministic"}:
        if not isinstance(data["deterministic"], str):
            raise ValueError(f"bad distribution {data!r}")
        return _ir(lambda: Deterministic(data["deterministic"]))  # type: ignore[no-any-return]
    if isinstance(data, dict) and set(data) == {"bernoulli"}:
        b = data["bernoulli"]
        if not isinstance(b, dict) or set(b) != {"p", "then", "else"} \
                or not isinstance(b["p"], dict) or set(b["p"]) not in ({"parameter"}, {"value"}) \
                or not all(isinstance(x, str) for x in (b["then"], b["else"])) \
                or not all(isinstance(x, str) for x in b["p"].values()):
            raise ValueError(f"bad distribution {data!r}")
        p = b["p"]
        prob: Union[str, Fraction] = (p["parameter"] if set(p) == {"parameter"}
                                      else _ir(lambda: Fraction(p["value"])))
        return _ir(lambda: Bernoulli(prob, b["then"], b["else"]))  # type: ignore[no-any-return]
    raise ValueError(f"bad distribution {data!r}")


# ── 3. the nine operations on a decision list (decision 7) ───────────────────────────────────
@dataclass(frozen=True)
class SplitCase:
    """Insert directly before `case` a new case with `case`'s atoms and then `atom`."""
    node: str
    case: str
    atom: Atom
    distribution: Distribution
    NAME: ClassVar[str] = "split_case"


@dataclass(frozen=True)
class MergeCases:
    """Delete `drop`, which stands directly before `keep` and holds every atom of `keep`."""
    node: str
    keep: str
    drop: str
    NAME: ClassVar[str] = "merge_cases"


@dataclass(frozen=True)
class NarrowCase:
    """Add `atom` to `case`, at position `at` of its atoms (the end when None)."""
    node: str
    case: str
    atom: Atom
    at: Optional[int] = None
    NAME: ClassVar[str] = "narrow_case"


@dataclass(frozen=True)
class WidenCase:
    """Remove `atom` (its first occurrence) from `case`."""
    node: str
    case: str
    atom: Atom
    NAME: ClassVar[str] = "widen_case"


@dataclass(frozen=True)
class SetDistribution:
    """Replace the distribution of `case`."""
    node: str
    case: str
    distribution: Distribution
    NAME: ClassVar[str] = "set_distribution"


@dataclass(frozen=True)
class AddCase:
    """Insert a case at position `at` (the end when None); into an absent list it creates the
    optional key(s)."""
    node: str
    atoms: Tuple[Atom, ...]
    distribution: Distribution
    at: Optional[int] = None
    NAME: ClassVar[str] = "add_case"

    def __post_init__(self) -> None:
        object.__setattr__(self, "atoms", tuple(self.atoms))


@dataclass(frozen=True)
class RemoveCase:
    """Delete `case`; `drop_keys` names the optional keys the removal empties and also removes
    (`outcome_cases`, `observation_cases.<channel>`, `observation_cases`)."""
    node: str
    case: str
    drop_keys: Tuple[str, ...] = ()
    NAME: ClassVar[str] = "remove_case"

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_keys", tuple(self.drop_keys))


@dataclass(frozen=True)
class RestoreCase:
    """Put back the retired case `id` with its logged content, directly before the case that
    followed it when it was removed (at the end when it was the last)."""
    node: str
    id: str
    NAME: ClassVar[str] = "restore_case"


@dataclass(frozen=True)
class MoveCase:
    """Move `case` to position `at` of the list."""
    node: str
    case: str
    at: int
    NAME: ClassVar[str] = "move_case"


Operation = Union[SplitCase, MergeCases, NarrowCase, WidenCase, SetDistribution, AddCase,
                  RemoveCase, RestoreCase, MoveCase]
OPERATIONS: Tuple[Type[Any], ...] = (SplitCase, MergeCases, NarrowCase, WidenCase,
                                     SetDistribution, AddCase, RemoveCase, RestoreCase, MoveCase)
_BY_NAME: Dict[str, Type[Any]] = {cls.NAME: cls for cls in OPERATIONS}


def operation_to_json(op: Operation) -> Dict[str, Any]:
    """The canonical JSON of an operation: its name under `op`, then its fields."""
    out: Dict[str, Any] = {"op": op.NAME}
    for f in dataclasses.fields(op):
        value = getattr(op, f.name)
        if f.name == "atom":
            out[f.name] = value.canonical()
        elif f.name == "atoms":
            out[f.name] = [a.canonical() for a in value]
        elif f.name == "distribution":
            out[f.name] = value.canonical()
        elif f.name == "drop_keys":
            out[f.name] = list(value)
        else:
            out[f.name] = value
    return out


def operation_from_json(data: Mapping[str, Any]) -> Operation:
    """An operation from its JSON, every field present (as `operation_to_json` writes it), each
    of its type. An `op` that is a text and not one of the nine names is refused
    `unknown_operation`; anything else malformed (not an object, no `op` or an `op` that is not
    a text, a missing or unknown field, a field of the wrong type, a malformed atom or
    distribution) raises `ValueError` (only): an operation written wrongly is not an unknown
    operation."""
    if not isinstance(data, Mapping) or not isinstance(data.get("op"), str):
        raise ValueError(f"not an operation: {data!r}")
    name = data["op"]
    cls = _BY_NAME.get(name)
    if cls is None:
        raise PatchRefused(UNKNOWN_OPERATION, None, f"unknown operation {name!r}")
    kwargs: Dict[str, Any] = {}
    fields = {f.name for f in dataclasses.fields(cls)}
    if set(data) - {"op"} != fields:
        raise ValueError(f"{name}: fields {sorted(set(data) - {'op'})}, not {sorted(fields)}")
    for f in dataclasses.fields(cls):
        value = data[f.name]
        if f.name in ("node", "case", "keep", "drop", "id"):
            if not isinstance(value, str):
                raise ValueError(f"{name}: {f.name} is not a text")
        elif f.name == "at":
            pass       # any JSON value: `apply` refuses a position that is not an int (A6)
        elif f.name == "atom":
            value = atom_from_json(value)
        elif f.name == "atoms":
            if not isinstance(value, list):
                raise ValueError(f"{name}: atoms is not a list")
            value = tuple(atom_from_json(a) for a in value)
        elif f.name == "distribution":
            value = distribution_from_json(value)
        elif f.name == "drop_keys":
            if not isinstance(value, list) or not all(isinstance(k, str) for k in value):
                raise ValueError(f"{name}: drop_keys is not a list of keys")
            value = tuple(value)
        kwargs[f.name] = value
    return cls(**kwargs)  # type: ignore[no-any-return]


# ── 2. the lineage (decision 5) ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PatchStamp:
    """A patch's stamp (decision 8): stored beside its operations, not part of the entry id."""
    version: str
    source: str
    status: str = PROVISIONAL
    evidence: str = ""
    validation: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Checked at construction, so that every stamp the API takes the log can write and
        read again: three texts, one of the three statuses, validation pairs of texts (no
        coercion of another type)."""
        if not all(isinstance(x, str) for x in (self.version, self.source, self.evidence)):
            raise ValueError(f"a stamp's version, source and evidence are texts: {self!r}")
        if not isinstance(self.status, str) or self.status not in STATUSES:
            raise ValueError(f"a stamp's status is one of {list(STATUSES)}, not "
                             f"{self.status!r}")
        if isinstance(self.validation, (str, bytes)) or not isinstance(
                self.validation, (tuple, list)):
            raise ValueError(f"a stamp's validation is a sequence of pairs: {self.validation!r}")
        pairs = tuple(tuple(v) if isinstance(v, (tuple, list)) else v
                      for v in self.validation)
        if not all(isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, str) for x in v)
                   for v in pairs):
            raise ValueError(f"a stamp's validation is pairs of texts: {self.validation!r}")
        object.__setattr__(self, "validation", pairs)

    def to_json(self) -> Dict[str, Any]:
        return {"version": self.version, "source": self.source, "status": self.status,
                "evidence": self.evidence, "validation": [list(v) for v in self.validation]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "PatchStamp":
        return cls(data["version"], data["source"], data["status"], data["evidence"],
                   tuple(tuple(v) for v in data["validation"]))


@dataclass(frozen=True)
class IdMap:
    """What a patch does to case ids: live before and after (`kept`, in node order), `created`
    (`<entry id>.<i>`), `retired` and `restored` (in the order of the operations)."""
    kept: Tuple[str, ...]
    created: Tuple[str, ...]
    retired: Tuple[str, ...]
    restored: Tuple[str, ...]

    def to_json(self) -> Dict[str, Any]:
        return {"kept": list(self.kept), "created": list(self.created),
                "retired": list(self.retired), "restored": list(self.restored)}


@dataclass(frozen=True)
class Tombstone:
    """A retired case: its id, its node, its content as written, the id of the case that followed
    it (None when it was the last), the entry that retired it, the case it was merged into (when
    a merge retired it) and the keys its removal dropped."""
    id: str
    node: str
    content: str                     # canonical JSON of the case
    followed_by: Optional[str]
    entry: str
    merged_into: Optional[str] = None
    dropped: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Entry:
    """A committed log entry."""
    id: str
    head: str
    operations: Tuple[Operation, ...]
    stamp: PatchStamp
    id_map: IdMap

    def to_json(self) -> Dict[str, Any]:
        return {"id": self.id, "head": self.head,
                "operations": [operation_to_json(op) for op in self.operations],
                "stamp": self.stamp.to_json(), "id_map": self.id_map.to_json()}


@dataclass(frozen=True)
class Refit:
    stamp: PatchStamp
    head: str


@dataclass(frozen=True)
class Lineage:
    """An origin document, its log and what replay derives from them. The document is held as
    canonical JSON text, so the value cannot be changed through a reference; `document()`
    returns a fresh copy."""
    origin_text: str
    origin_digest: str
    stamp: Stamp
    interface_text: str
    entries: Tuple[Entry, ...]
    refits: Tuple[Refit, ...]
    text: str
    head: str
    live: Tuple[Tuple[str, Tuple[str, ...]], ...]
    retired: Tuple[Tombstone, ...]
    history: Tuple[Tuple[str, Tuple[str, ...]], ...]
    split_from: Tuple[Tuple[str, str], ...]
    origin_duplicates: Tuple[str, ...]
    triples: FrozenSet[Tuple[str, str, str]]

    def document(self) -> Document:
        return _loads(self.text)

    def origin(self) -> Document:
        return _loads(self.origin_text)

    def interface(self) -> Dict[str, Any]:
        return _loads(self.interface_text)  # type: ignore[no-any-return]

    def ids(self, node: str) -> Tuple[str, ...]:
        """The live case ids of `node`, in list order (empty when its list is absent)."""
        for n, ids in self.live:
            if n == node:
                return ids
        raise PatchRefused(MISSING_ADDRESS, None, f"unknown node {node!r}")

    def nodes(self) -> Tuple[str, ...]:
        return tuple(n for n, _ in self.live)

    def tombstone(self, case: str) -> Optional[Tombstone]:
        for t in self.retired:
            if t.id == case:
                return t
        return None

    def history_of(self, element: str) -> Tuple[str, ...]:
        for e, entries in self.history:
            if e == element:
                return entries
        return ()

    def split_origin(self, case: str) -> Optional[str]:
        for new, old in self.split_from:
            if new == case:
                return old
        return None


def _loads(text: str) -> Any:
    return json.loads(text)


def entry_id(head: str, operations: Sequence[Operation]) -> str:
    """The sha256 of the head and the canonical JSON of the operations, and of nothing else."""
    return _sha(canonical_key([head, [operation_to_json(op) for op in operations]]))


# ── addresses ────────────────────────────────────────────────────────────────────────────────
def _channels(document: Mapping[str, Any]) -> List[str]:
    return [ch["name"] for ch in document["domain"].get("observation_channels", []) or []]


def _list_nodes(document: Mapping[str, Any]) -> List[Tuple[str, int, Optional[str]]]:
    """Every decision-list node of the document: (node id, skill index, channel or None)."""
    out: List[Tuple[str, int, Optional[str]]] = []
    channels = _channels(document)
    for i, s in enumerate(document["domain"]["skills"]):
        out.append((node_id(s["name"], "outcome"), i, None))
        for ch in channels:
            out.append((node_id(s["name"], "observation", ch), i, ch))
    return out


def _get_list(skill: Mapping[str, Any], channel: Optional[str]) -> Optional[List[Any]]:
    if channel is None:
        return skill.get("outcome_cases")
    obs = skill.get("observation_cases")
    return None if obs is None else obs.get(channel)


def _key_names(channel: Optional[str]) -> Tuple[str, ...]:
    """The optional keys of a list: its own, and for a channel the enclosing object."""
    return ("outcome_cases",) if channel is None else (f"observation_cases.{channel}",
                                                       "observation_cases")


def _create_list(skill: Dict[str, Any], channel: Optional[str],
                 channels: Sequence[str]) -> Tuple[List[Any], Tuple[str, ...]]:
    """The node's list, created when absent; and the keys that were created."""
    if channel is None:
        if "outcome_cases" in skill:
            return skill["outcome_cases"], ()
        skill["outcome_cases"] = []
        return skill["outcome_cases"], ("outcome_cases",)
    created: List[str] = []
    if "observation_cases" not in skill:
        skill["observation_cases"] = {}
        created.append("observation_cases")
    obs = skill["observation_cases"]
    if channel not in obs:
        obs[channel] = []
        created.insert(0, f"observation_cases.{channel}")
        # keep the channels in declaration order (the bytes ignore key order; the IR does too)
        skill["observation_cases"] = {ch: obs[ch] for ch in channels if ch in obs}
    return skill["observation_cases"][channel], tuple(created)


#: A local reference: `new:` and a decimal with no sign, no space and no leading zero.
_LOCAL = re.compile(r"new:(0|[1-9][0-9]*)")


def _position(i: int, at: Any, low: int, high: int) -> int:
    """A position `low <= at <= high`, an `int` (not a `bool`); else `missing_address`."""
    if type(at) is not int or not low <= at <= high:
        raise PatchRefused(MISSING_ADDRESS, i, f"position {at!r} out of range")
    return at


# ── the replay step ─────────────────────────────────────────────────────────────────────────
class _Work:
    """The mutable state of one replay of one patch, on private copies."""

    def __init__(self, lineage: Lineage, eid: str) -> None:
        self.doc: Document = lineage.document()
        self.channels = _channels(self.doc)
        self.places = {n: (i, ch) for n, i, ch in _list_nodes(self.doc)}
        self.live: Dict[str, List[str]] = {n: list(ids) for n, ids in lineage.live}
        self.retired: Dict[str, Tombstone] = {t.id: t for t in lineage.retired}
        self.split_from: Dict[str, str] = dict(lineage.split_from)
        self.eid = eid
        self.created: Dict[int, str] = {}
        self.retired_now: List[str] = []
        self.restored: List[str] = []
        self.touched: List[str] = []
        self.nodes: Dict[str, int] = {}          # touched node -> last operation index
        self.inverse: List[Operation] = []
        self.declarations = self._declarations()

    def _declarations(self) -> Dict[str, Any]:
        d = self.doc["domain"]
        return {"constants": {c["name"]: c["type"] for c in d.get("constants", []) or []},
                "predicates": {p["name"]: list(p["param_types"]) for p in d["predicates"]},
                "parameters": {q["name"] for q in d.get("parameters", []) or []},
                "channels": {ch["name"]: list(ch["symbols"])
                             for ch in d.get("observation_channels", []) or []}}

    # addresses
    def place(self, i: int, node: str) -> Tuple[Dict[str, Any], Optional[str]]:
        if not isinstance(node, str) or node not in self.places:
            raise PatchRefused(MISSING_ADDRESS, i, f"unknown node {node!r}")
        k, ch = self.places[node]
        self.nodes[node] = i
        return self.doc["domain"]["skills"][k], ch

    def resolve(self, i: int, ref: str) -> str:
        """A local reference `new:<i>` (a decimal with no sign, space or leading zero) names
        the case operation `i` of this patch created; any other text is a case id."""
        if not isinstance(ref, str):
            raise PatchRefused(MISSING_ADDRESS, i, f"not a case reference: {ref!r}")
        if _LOCAL.fullmatch(ref):
            created = self.created.get(int(ref[4:]))
            if created is None:
                raise PatchRefused(MISSING_ADDRESS, i, f"no case created by {ref!r}")
            return created
        return ref

    def position(self, i: int, node: str, ref: str) -> Tuple[str, int]:
        case = self.resolve(i, ref)
        ids = self.live[node]
        if case not in ids:
            what = "retired" if case in self.retired else "unknown"
            raise PatchRefused(MISSING_ADDRESS, i, f"{what} case {case!r} in {node}")
        return case, ids.index(case)

    def touch(self, case: str) -> None:
        if case not in self.touched:
            self.touched.append(case)

    # checks of an atom and a distribution against the declarations
    def check_atom(self, i: int, skill: Mapping[str, Any], atom: Atom) -> None:
        if not isinstance(atom, (ParameterEquals, LiftedLiteral)):
            raise PatchRefused(BAD_ATOM, i, f"not an atom: {atom!r}")
        params = dict(zip(skill.get("parameters", []), skill.get("parameter_types", [])))
        consts = self.declarations["constants"]
        if isinstance(atom, ParameterEquals):
            if atom.parameter not in params:
                raise PatchRefused(BAD_ATOM, i, f"{atom.parameter!r} is not a parameter of "
                                                f"{skill['name']}")
            if atom.constant not in consts:
                raise PatchRefused(UNKNOWN_NAME, i, f"unknown constant {atom.constant!r}")
            if consts[atom.constant] != params[atom.parameter]:
                raise PatchRefused(BAD_ATOM, i, f"{atom.parameter} = {atom.constant} compares "
                                                f"different types")
            return
        name = str(atom.predicate.name)
        types = self.declarations["predicates"].get(name)
        if types is None:
            raise PatchRefused(UNKNOWN_NAME, i, f"unknown predicate {name!r}")
        if len(atom.predicate.args) != len(types):
            raise PatchRefused(BAD_ATOM, i, f"{name} takes {len(types)} arguments, "
                                            f"not {len(atom.predicate.args)}")
        for arg, want in zip(atom.predicate.args, types):
            if arg == WILDCARD:
                continue                # where the IR forbids it, the final checks refuse it
            got = params.get(arg) or consts.get(arg)
            if got is None:
                raise PatchRefused(BAD_ATOM, i, f"{name}: {arg!r} is neither a parameter of "
                                                f"{skill['name']} nor a declared constant")
            if got != want:
                raise PatchRefused(BAD_ATOM, i, f"{name}: {arg!r} has type {got}, needs {want}")

    def check_distribution(self, i: int, skill: Mapping[str, Any], channel: Optional[str],
                           distribution: Distribution) -> None:
        if not isinstance(distribution, (Deterministic, Bernoulli)):
            raise PatchRefused(UNKNOWN_NAME, i, f"not a distribution: {distribution!r}")
        if channel is None:
            declared = [o.get("label") for o in skill.get("outcomes", []) or []] \
                or [skill.get("outcome_label")]
            what = "label"
        else:
            declared = self.declarations["channels"].get(channel, [])
            what = "symbol"
        for label in distribution.labels:
            if label not in declared:
                raise PatchRefused(UNKNOWN_NAME, i, f"unknown {what} {label!r}")
        if isinstance(distribution, Bernoulli) and isinstance(distribution.p, str) \
                and distribution.p not in self.declarations["parameters"]:
            raise PatchRefused(UNKNOWN_NAME, i, f"unknown parameter {distribution.p!r}")


def _case_json(atoms: Sequence[Atom], distribution: Distribution) -> Dict[str, Any]:
    return {"when": [a.canonical() for a in atoms], "distribution": distribution.canonical()}


def _atoms_of(case: Mapping[str, Any]) -> List[Atom]:
    return [atom_from_json(a) for a in case.get("when", [])]


def _not_in(i: int, atom: Atom, case: Mapping[str, Any]) -> None:
    """The duplicate rule for an atom an operation adds to a case: refused when it is there."""
    if canonical_key(atom.canonical()) in {canonical_key(a) for a in case.get("when", [])}:
        raise PatchRefused(DUPLICATE, i, "the case already holds the atom")


def _holds_all(wider: Mapping[str, Any], narrower: Mapping[str, Any]) -> bool:
    """Every atom of `narrower` is among the atoms of `wider` (the merge condition)."""
    keys = {canonical_key(a) for a in wider.get("when", [])}
    return all(canonical_key(a) in keys for a in narrower.get("when", []))


def _no_duplicate(i: int, atoms: Sequence[Atom]) -> None:
    keys = [canonical_key(a.canonical()) for a in atoms]
    if len(set(keys)) != len(keys):
        raise PatchRefused(DUPLICATE, i, "the case would hold an atom twice")


def _step(w: _Work, i: int, op: Operation) -> None:  # noqa: C901 - one branch per operation
    skill, channel = w.place(i, op.node)
    node = op.node
    cases = _get_list(skill, channel)
    if isinstance(op, SplitCase):
        case, k = w.position(i, node, op.case)
        assert cases is not None
        w.check_atom(i, skill, op.atom)
        w.check_distribution(i, skill, channel, op.distribution)
        _not_in(i, op.atom, cases[k])
        atoms = _atoms_of(cases[k]) + [op.atom]
        new = f"{w.eid}.{i}"
        cases.insert(k, _case_json(atoms, op.distribution))
        w.live[node].insert(k, new)
        w.created[i] = new
        w.split_from[new] = case
        w.touch(new)
        w.inverse.append(MergeCases(node, case, new))
    elif isinstance(op, MergeCases):
        keep, k = w.position(i, node, op.keep)
        drop, j = w.position(i, node, op.drop)
        assert cases is not None
        if j + 1 != k:
            raise PatchRefused(MERGE_CONDITION, i, f"{drop} does not stand directly before "
                                                   f"{keep}")
        wider = [canonical_key(a) for a in cases[j].get("when", [])]
        if any(canonical_key(a) not in wider for a in cases[k].get("when", [])):
            raise PatchRefused(MERGE_CONDITION, i, f"an atom of {keep} is not in {drop}")
        content = canonical_key(cases[j])
        del cases[j]
        w.live[node].pop(j)
        w.retired[drop] = Tombstone(drop, node, content, keep, w.eid, keep)
        w.retired_now.append(drop)
        w.touch(drop)
        w.inverse.append(RestoreCase(node, drop))
    elif isinstance(op, NarrowCase):
        case, k = w.position(i, node, op.case)
        assert cases is not None
        w.check_atom(i, skill, op.atom)
        atoms = _atoms_of(cases[k])
        at = len(atoms) if op.at is None else _position(i, op.at, 0, len(atoms))
        _not_in(i, op.atom, cases[k])
        atoms.insert(at, op.atom)
        cases[k]["when"] = [a.canonical() for a in atoms]
        w.touch(case)
        w.inverse.append(WidenCase(node, case, op.atom))
    elif isinstance(op, WidenCase):
        case, k = w.position(i, node, op.case)
        assert cases is not None
        when = cases[k].get("when", [])
        key = canonical_key(op.atom.canonical())
        found = [m for m, a in enumerate(when) if canonical_key(a) == key]
        if not found:
            raise PatchRefused(MISSING_ADDRESS, i, f"{case} has no such atom")
        if len(found) > 1:
            raise PatchRefused(DUPLICATE, i, f"{case} holds the atom {len(found)} times; its "
                                             f"inverse would create a duplicate")
        del when[found[0]]
        w.touch(case)
        w.inverse.append(NarrowCase(node, case, op.atom, found[0]))
    elif isinstance(op, SetDistribution):
        case, k = w.position(i, node, op.case)
        assert cases is not None
        w.check_distribution(i, skill, channel, op.distribution)
        old = distribution_from_json(cases[k]["distribution"])
        cases[k]["distribution"] = op.distribution.canonical()
        w.touch(case)
        w.inverse.append(SetDistribution(node, case, old))
    elif isinstance(op, AddCase):
        for atom in op.atoms:
            w.check_atom(i, skill, atom)
        _no_duplicate(i, op.atoms)
        w.check_distribution(i, skill, channel, op.distribution)
        size = len(cases) if cases is not None else 0
        at = size if op.at is None else _position(i, op.at, 0, size)
        target, created = _create_list(skill, channel, w.channels)
        target.insert(at, _case_json(op.atoms, op.distribution))
        new = f"{w.eid}.{i}"
        w.live[node].insert(at, new)
        w.created[i] = new
        w.touch(new)
        w.inverse.append(RemoveCase(node, new, created))
    elif isinstance(op, RemoveCase):
        case, k = w.position(i, node, op.case)
        assert cases is not None
        follower = w.live[node][k + 1] if k + 1 < len(w.live[node]) else None
        content = canonical_key(cases[k])
        del cases[k]
        w.live[node].pop(k)
        _drop_keys(w, i, skill, channel, op.drop_keys)
        w.retired[case] = Tombstone(case, node, content, follower, w.eid, None,
                                    tuple(op.drop_keys))
        w.retired_now.append(case)
        w.touch(case)
        w.inverse.append(RestoreCase(node, case))
    elif isinstance(op, RestoreCase):
        case = w.resolve(i, op.id)
        stone = w.retired.get(case)
        if stone is None or stone.node != node:
            raise PatchRefused(NOT_RETIRED, i, f"{case!r} is not a retired case of {node}")
        ids = w.live[node]
        if stone.followed_by is None:
            at = len(ids)
        elif stone.followed_by in ids:
            at = ids.index(stone.followed_by)
        else:
            raise PatchRefused(MISSING_ADDRESS, i, f"{case} followed {stone.followed_by}, "
                                                   f"which is not live")
        target, created = _create_list(skill, channel, w.channels)
        target.insert(at, _loads(stone.content))
        ids.insert(at, case)
        del w.retired[case]
        w.restored.append(case)
        w.touch(case)
        if stone.merged_into is not None and at + 1 < len(ids) \
                and ids[at + 1] == stone.merged_into \
                and _holds_all(target[at], target[at + 1]):
            w.inverse.append(MergeCases(node, stone.merged_into, case))
        else:
            w.inverse.append(RemoveCase(node, case, created))
    elif isinstance(op, MoveCase):
        case, k = w.position(i, node, op.case)
        assert cases is not None
        _position(i, op.at, 0, len(cases) - 1)
        cases.insert(op.at, cases.pop(k))
        ids = w.live[node]
        ids.insert(op.at, ids.pop(k))
        w.touch(case)
        w.inverse.append(MoveCase(node, case, k))
    else:
        raise PatchRefused(UNKNOWN_OPERATION, i, f"not an operation: {op!r}")


def _drop_keys(w: _Work, i: int, skill: Dict[str, Any], channel: Optional[str],
               keys: Sequence[str]) -> None:
    """Remove the emptied optional keys named in `keys`; refuse a key the removal does not
    empty."""
    allowed = _key_names(channel)
    if len(set(keys)) != len(keys):
        raise PatchRefused(DROP_KEYS, i, f"a key named twice in {list(keys)}")
    for key in keys:
        if key not in allowed:
            raise PatchRefused(DROP_KEYS, i, f"{key!r} is not a key of this list")
    if channel is None:
        if "outcome_cases" in keys:
            if skill.get("outcome_cases"):
                raise PatchRefused(DROP_KEYS, i, "outcome_cases is not empty")
            del skill["outcome_cases"]
        return
    own, enclosing = allowed
    obs = skill.get("observation_cases", {})
    if own in keys:
        if obs.get(channel):
            raise PatchRefused(DROP_KEYS, i, f"{own} is not empty")
        del obs[channel]
    if enclosing in keys:
        if own not in keys or obs:
            raise PatchRefused(DROP_KEYS, i, "observation_cases is not emptied")
        del skill["observation_cases"]


@dataclass(frozen=True)
class SizeChange:
    """The change in written size: cases, atoms in cases, effects."""
    cases: int
    atoms: int
    effects: int


def written_size(document: Mapping[str, Any]) -> Tuple[int, int, int]:
    """(cases, atoms in cases, effects) of a written document."""
    cases = atoms = effects = 0
    for s in document["domain"]["skills"]:
        lists = [s.get("outcome_cases") or []]
        lists += list((s.get("observation_cases") or {}).values())
        for listed in lists:
            cases += len(listed)
            atoms += sum(len(c.get("when", [])) for c in listed)
        effects += len(s.get("effects", []) or [])
        effects += sum(len(o.get("effects", []) or []) for o in s.get("outcomes", []) or [])
    return cases, atoms, effects


def free_parameters(document: Mapping[str, Any]) -> int:
    """The number of distinct parameters a probability of the document names (outcome and
    observation cases, the hidden prior)."""
    named = set()

    def visit(p: Any) -> None:
        if isinstance(p, dict) and "parameter" in p:
            named.add(p["parameter"])
    for s in document["domain"]["skills"]:
        lists = [s.get("outcome_cases") or []]
        lists += list((s.get("observation_cases") or {}).values())
        for listed in lists:
            for c in listed:
                b = c.get("distribution", {}).get("bernoulli")
                if isinstance(b, dict):
                    visit(b.get("p"))
    for h in document["problem"].get("hidden_prior", []) or []:
        visit(h.get("p"))
    return len(named)


@dataclass(frozen=True)
class Applied:
    """The result of `apply`: a provisional patch, not in the log. `changes_nominal` is added in
    S2b with the `nominal` digest."""
    text: str                                    # canonical JSON of the new document
    entry: str
    head: str
    operations: Tuple[Operation, ...]
    inverse: Tuple[Operation, ...]
    id_map: IdMap
    parents_added: FrozenSet[Tuple[str, str, str]]
    parents_removed: FrozenSet[Tuple[str, str, str]]
    free_parameters: int
    size: SizeChange
    changes_structure: bool
    statuses: Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...]
    inactive: Tuple[Tuple[str, str, str], ...]
    _next: Lineage = field(repr=False, compare=False)

    def document(self) -> Document:
        return _loads(self.text)


def _final_checks(doc: Document, nodes: Mapping[str, int],
                  places: Mapping[str, Tuple[int, Optional[str]]], interface: Dict[str, Any],
                  stamp: Stamp, origin: bool = False) -> Tuple[DomainIR, ProblemIR, Any]:
    """The checks of the final document: the last-case rule and the interface (typed), then the
    four checks of decision 7 in order (existing checks, T12's form rule, `accept`, coverage,
    the last one typed per touched node before the whole-graph check)."""
    for node, i in nodes.items():
        k, ch = places[node]
        cases = _get_list(doc["domain"]["skills"][k], ch)
        if cases and cases[-1].get("when"):
            raise PatchRefused(LAST_CASE_CONDITIONAL, i, f"the last case of {node} is "
                                                         f"conditional")
    copy_ = copy.deepcopy(doc)
    for s in copy_["domain"]["skills"]:
        s.pop("depends_on", None)
    changed = [] if origin else interface_problems(copy_, interface)
    if changed:
        raise PatchRefused(INTERFACE_CHANGE, None, "; ".join(changed))
    # 1. the existing checks, whole
    problems = check_document(copy_, interface)
    if problems:
        raise PatchRefused(EXISTING_CHECK, None, "; ".join(problems))
    # 2. T12's own rules (a duplicate is refused by the operation that would create it)
    for s in doc["domain"]["skills"]:
        if "depends_on" in s:
            listed = s["depends_on"]
            if not isinstance(listed, list) or not all(
                    isinstance(p, dict) and set(p) <= {"name", "args"}
                    and isinstance(p.get("name"), str)
                    and isinstance(p.get("args", []), list)
                    and all(isinstance(a, str) for a in p.get("args", [])) for p in listed):
                raise PatchRefused(BAD_DEPENDENCY_FORM, None,
                                   f"{s['name']}: depends_on is not a list of patterns")
    # 3. accept
    try:
        domain, problem = accept(doc, stamp)
    except Exception as e:  # whatever the IR raises is the existing check's verdict
        raise PatchRefused(EXISTING_CHECK, None, f"{type(e).__name__}: {e}") from None
    # 4. coverage of the declared dependencies: first typed, per touched node, with the index
    # of the last operation on it; then the whole graph
    for node, i in nodes.items():
        k, ch = places[node]
        skill = doc["domain"]["skills"][k]
        if "depends_on" not in skill or not isinstance(skill["depends_on"], list):
            continue
        try:
            patterns = [_predicate_from_json(p) for p in skill["depends_on"]]
        except ValueError:
            continue                         # the form rule (step 2) names it
        for case in _get_list(skill, ch) or []:
            for a in case.get("when", []):
                atom = atom_from_json(a)
                if isinstance(atom, LiftedLiteral) and not any(covers(p, atom.predicate)
                                                               for p in patterns):
                    raise PatchRefused(UNDECLARED_DEPENDENCY, i,
                                       f"skill {skill['name']} declares its dependencies and "
                                       f"does not cover {atom.predicate.name}"
                                       f"({','.join(atom.predicate.args)})")
    try:
        graph = build_graph(domain, problem)
    except GraphError as e:  # a document the IR loads and the graph refuses by name
        raise PatchRefused(EXISTING_CHECK, None, str(e)) from None
    try:
        check_coverage(graph)
    except GraphError as e:
        raise PatchRefused(UNDECLARED_DEPENDENCY, None, str(e)) from None
    return domain, problem, graph


def _text(value: Any) -> bool:
    """A text of this module: a `str` that encodes in UTF-8 (a lone surrogate does not)."""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_atom(a: Any) -> bool:
    """A `LiftedLiteral` of a `Predicate` with a text name, a tuple of text arguments and a
    `bool` sign, or a `ParameterEquals` of two texts."""
    if isinstance(a, ParameterEquals):
        return _text(a.parameter) and _text(a.constant)
    if isinstance(a, LiftedLiteral):
        p = a.predicate
        return (isinstance(p, Predicate) and isinstance(p.name, PredicateName)
                and _text(p.name.value)
                and isinstance(p.args, tuple) and all(_text(x) for x in p.args)
                and isinstance(a.positive, bool))
    return False


def _is_distribution(d: Any) -> bool:
    """A `Deterministic` of a text, or a `Bernoulli` of a probability (a parameter name or a
    `Fraction`, the IR's `Probability`) and two text labels."""
    if isinstance(d, Deterministic):
        return _text(d.label)
    if isinstance(d, Bernoulli):
        return ((_text(d.p) or isinstance(d.p, Fraction)) and _text(d.then_label)
                and _text(d.else_label))
    return False


def _operand_types(i: int, op: Operation) -> None:
    """Every field of the operation has its declared type, checked before the entry id is
    computed: `node`, `case`, `keep`, `drop`, `id` texts and `at` an int that is not a bool (or
    None where the class allows it), `missing_address`; an atom (`_is_atom`), `bad_atom`; a
    distribution (`_is_distribution`), `unknown_name`; the keys of `drop_keys` texts,
    `drop_keys`. A text is a `str` that encodes in UTF-8 (`_text`)."""
    for f in dataclasses.fields(op):
        value = getattr(op, f.name)
        if f.name in ("node", "case", "keep", "drop", "id"):
            if not _text(value):
                raise PatchRefused(MISSING_ADDRESS, i, f"{f.name} is not a text in {op!r}")
        elif f.name == "at":
            if not (value is None and f.default is None) \
                    and (isinstance(value, bool) or not isinstance(value, int)):
                raise PatchRefused(MISSING_ADDRESS, i, f"position {value!r} is not an int")
        elif f.name == "atom":
            if not _is_atom(value):
                raise PatchRefused(BAD_ATOM, i, f"not an atom in {op!r}")
        elif f.name == "atoms":
            if not isinstance(value, tuple) or not all(_is_atom(a) for a in value):
                raise PatchRefused(BAD_ATOM, i, f"not an atom in {op!r}")
        elif f.name == "distribution":
            if not _is_distribution(value):
                raise PatchRefused(UNKNOWN_NAME, i, f"not a distribution in {op!r}")
        elif f.name == "drop_keys":
            if not isinstance(value, tuple) or not all(_text(k) for k in value):
                raise PatchRefused(DROP_KEYS, i, f"a key that is not a text in {op!r}")


def _run(lineage: Lineage, operations: Sequence[Operation]) -> Applied:
    """The one replay step: apply the operations to a copy and validate the result."""
    if not isinstance(operations, (list, tuple)):
        raise PatchRefused(UNKNOWN_OPERATION, None, f"the operations are a list or a tuple, "
                                                    f"not {type(operations).__name__}")
    ops = tuple(operations)
    for i, op in enumerate(ops):
        if not isinstance(op, OPERATIONS):
            raise PatchRefused(UNKNOWN_OPERATION, i, f"not an operation: {op!r}")
        _operand_types(i, op)
    eid = entry_id(lineage.head, ops)
    w = _Work(lineage, eid)
    for i, op in enumerate(ops):
        _step(w, i, op)
    _domain, _problem, graph = _final_checks(w.doc, w.nodes, w.places, lineage.interface(),
                                             lineage.stamp)
    triples = written_edge_triples(graph)
    before = lineage.document()
    statuses: List[Tuple[str, Tuple[Tuple[str, str], ...]]] = []
    inactive: List[Tuple[str, str, str]] = []
    for node in sorted(w.nodes, key=lambda n: lineage.nodes().index(n)):
        ids = tuple(w.live[node])
        if not ids:
            statuses.append((node, ()))
            continue
        try:
            found = case_status(graph, node)
        except GraphError:
            found = ("unchecked",) * len(ids)
        statuses.append((node, tuple(zip(ids, found))))
        inactive += [(node, c, s) for c, s in zip(ids, found)
                     if s in ("contradictory", "shadowed")]
    after_live = tuple((n, tuple(w.live[n])) for n in lineage.nodes())
    live_after = {c for _, ids in after_live for c in ids}
    kept = tuple(c for _, ids in lineage.live for c in ids if c in live_after)
    id_map = IdMap(kept, tuple(w.created[i] for i in sorted(w.created)),
                   tuple(w.retired_now), tuple(w.restored))
    text = canonical_key(w.doc)
    b_size, a_size = written_size(before), written_size(w.doc)
    next_lineage = dataclasses.replace(
        lineage, text=text, live=after_live,
        retired=tuple(sorted(w.retired.values(), key=lambda t: t.id)),
        split_from=tuple(sorted(w.split_from.items())), triples=triples)
    history = dict(lineage.history)
    for c in w.touched:
        history[c] = history.get(c, ()) + (eid,)
    next_lineage = dataclasses.replace(next_lineage, history=tuple(sorted(history.items())))
    return Applied(
        text=text, entry=eid, head=lineage.head, operations=ops,
        inverse=tuple(reversed(w.inverse)), id_map=id_map,
        parents_added=triples - lineage.triples, parents_removed=lineage.triples - triples,
        free_parameters=free_parameters(w.doc) - free_parameters(before),
        size=SizeChange(*(a - b for a, b in zip(a_size, b_size))),
        changes_structure=structure_digest(w.doc) != structure_digest(before),
        statuses=tuple(statuses), inactive=tuple(inactive), _next=next_lineage)


def apply(lineage: Lineage, operations: Sequence[Operation]) -> Applied:
    """Apply a patch to a copy of the lineage's document. Pure: returns the provisional result
    or raises `PatchRefused`; the lineage is never changed."""
    return _run(lineage, operations)


def commit(lineage: Lineage, applied: Applied, stamp: PatchStamp) -> Lineage:
    """Append the entry of `applied` to the log. The operations are run again on `lineage`, and
    the record must equal the fresh result: a patch stated at another head, or a record that is
    not `apply`'s, is refused."""
    if not isinstance(stamp, PatchStamp):
        raise TypeError(f"commit takes a PatchStamp, not {type(stamp).__name__}")
    if applied.head != lineage.head:
        raise PatchRefused(STALE_HEAD, None, f"the patch was stated at {applied.head[:12]}, "
                                             f"the head is {lineage.head[:12]}")
    fresh = _run(lineage, applied.operations)
    if fresh != applied:
        raise PatchRefused(LOG_MISMATCH, None, "the record is not the result of apply")
    entry = Entry(fresh.entry, lineage.head, fresh.operations,
                  dataclasses.replace(stamp, status=COMMITTED), fresh.id_map)
    return dataclasses.replace(fresh._next, entries=lineage.entries + (entry,),
                               head=fresh.entry)


def record_refit(lineage: Lineage, stamp: PatchStamp) -> Lineage:
    """Record a refit with its stamp and the head it was made at; the head does not move. A
    rolled-back attempt is kept in the run's record, not in the log (decision 8)."""
    if not isinstance(stamp, PatchStamp):
        raise TypeError(f"record_refit takes a PatchStamp, not {type(stamp).__name__}")
    if stamp.status == ROLLED_BACK:
        raise ValueError("a rolled-back refit is kept in the run's record, not in the log")
    return dataclasses.replace(lineage, refits=lineage.refits + (Refit(stamp, lineage.head),))


# ── opening a lineage ────────────────────────────────────────────────────────────────────────
def _origin_duplicates(document: Mapping[str, Any]) -> Tuple[str, ...]:
    """The duplicates the origin already holds: a literal twice in one list (preconditions,
    negative preconditions, effects, an outcome's effects, a case's atoms), reported."""
    out = []
    for k, s in enumerate(document["domain"]["skills"]):
        lists = [("preconditions", s.get("preconditions") or []),
                 ("negative_preconditions", s.get("negative_preconditions") or []),
                 ("effects", s.get("effects") or [])]
        lists += [(f"outcome {o.get('label')}", o.get("effects") or [])
                  for o in s.get("outcomes") or []]
        for node, _, ch in _list_nodes(document):
            if _ == k:
                for j, c in enumerate(_get_list(s, ch) or []):
                    lists.append((f"{node}#{j}", c.get("when", [])))
        for where, listed in lists:
            keys = [canonical_key(x) for x in listed]
            for m, key in enumerate(keys):
                if key in keys[:m]:
                    out.append(f"{s['name']}: {where} holds {key} twice")
    return tuple(out)


def _not_written_form(doc: Mapping[str, Any]) -> str:
    """The first place where a document that passed the final checks is not in the written form
    this module writes ('' when none): a top-level key other than `domain` and `problem`; a case
    with a key other than `when` and `distribution`; an atom or a distribution that is not the
    canonical JSON of its own parse."""
    if set(doc) != {"domain", "problem"}:
        return f"top-level keys {sorted(doc)}, not ['domain', 'problem']"
    for node, i, ch in _list_nodes(doc):
        for k, case in enumerate(_get_list(doc["domain"]["skills"][i], ch) or []):
            where = f"{node}#{k}"
            if not isinstance(case, dict) or set(case) != {"when", "distribution"}:
                return f"{where}: keys {sorted(case) if isinstance(case, dict) else case!r}"
            try:
                if any(atom_from_json(a).canonical() != a for a in case["when"]):
                    return f"{where}: an atom not written in canonical form"
                if distribution_from_json(case["distribution"]).canonical() \
                        != case["distribution"]:
                    return f"{where}: the distribution not written in canonical form"
            except ValueError as e:
                return f"{where}: {e}"
    return ""


def _json_shaped(value: Any, path: Tuple[int, ...] = ()) -> bool:
    """A value made only of what JSON holds: dicts with text keys, lists, texts (`_text`),
    numbers, booleans and None; no container that holds itself (one already on `path`)."""
    if isinstance(value, (dict, list)):
        if id(value) in path:
            return False
        inner = path + (id(value),)
        if isinstance(value, dict):
            return all(_text(k) and _json_shaped(v, inner) for k, v in value.items())
        return all(_json_shaped(v, inner) for v in value)
    if isinstance(value, str):
        return _text(value)
    return value is None or isinstance(value, (int, float, bool))


def open_lineage(document: Mapping[str, Any], stamp: Stamp = LOAD_STAMP) -> Lineage:
    """A lineage from an origin document. The origin must pass the final checks of decision 7
    against its own interface (the existing checks on the copy without `depends_on`, the form
    rule, `accept`, coverage); otherwise `PatchRefused` with index None: `existing_check` for
    the existing checks and `accept` (never `interface_change` at the origin),
    `bad_dependency_form`, `undeclared_dependency`. Then it must be in the written form
    (`_not_written_form`), else `not_canonical`. So every lineage that opens accepts the empty
    patch, and its cases are written as this module writes them. The cases get the origin ids `<node id>#<k>`. Duplicates the origin already
    holds are reported in `origin_duplicates`, not refused."""
    if not isinstance(document, Mapping):
        raise PatchRefused(EXISTING_CHECK, None, f"not a document: {type(document).__name__}")
    try:
        doc = copy.deepcopy(dict(document))
    except Exception as e:  # a value that cannot be copied is not a document
        raise PatchRefused(EXISTING_CHECK, None, f"not a document: {type(e).__name__}: "
                                                 f"{e}") from None
    if not _json_shaped(doc):
        raise PatchRefused(EXISTING_CHECK, None, "not a document: a value JSON does not hold "
                                                 "(a key that is not a text, a tuple, ...)")
    bare = copy.deepcopy(doc)                # the interface is read without `depends_on`, so
    domain_part = bare.get("domain")         # its form rule comes first
    skills = domain_part.get("skills") if isinstance(domain_part, dict) else None
    for s in skills if isinstance(skills, list) else []:
        if isinstance(s, dict):
            s.pop("depends_on", None)
    try:
        loaded = accept(bare, stamp)
    except Exception as e:  # whatever the IR raises is the existing check's verdict
        raise PatchRefused(EXISTING_CHECK, None, f"{type(e).__name__}: {e}") from None
    places = {n: (i, ch) for n, i, ch in _list_nodes(doc)}
    domain, problem, graph = _final_checks(doc, {}, places, interface_of(*loaded), stamp,
                                           origin=True)
    written = _not_written_form(doc)
    if written:
        raise PatchRefused(NOT_CANONICAL, None, f"{written}; `written_document(*accept("
                                                f"document))` gives the written form")
    text = canonical_key(doc)
    digest = structure_digest(doc)
    live = tuple((n, tuple(f"{n}#{k}" for k in range(len(_get_list(
        doc["domain"]["skills"][i], ch) or []))))
                 for n, i, ch in _list_nodes(doc))
    return Lineage(
        origin_text=text, origin_digest=digest, stamp=stamp,
        interface_text=canonical_key(interface_of(domain, problem)), entries=(), refits=(),
        text=text, head=digest, live=live, retired=(), history=(), split_from=(),
        origin_duplicates=_origin_duplicates(doc),
        triples=written_edge_triples(graph))


def duplicate_of(lineage: Lineage) -> Dict[str, str]:
    """The later of two cases of one node with equal content, mapped to the earliest one."""
    doc = lineage.document()
    out: Dict[str, str] = {}
    for node, i, ch in _list_nodes(doc):
        seen: Dict[str, str] = {}
        for case, content in zip(lineage.ids(node), _get_list(doc["domain"]["skills"][i], ch)
                                 or []):
            d = case_digest(content)
            if d in seen:
                out[case] = seen[d]
            else:
                seen[d] = case
    return out


# ── serialization ────────────────────────────────────────────────────────────────────────────
def lineage_to_json(lineage: Lineage) -> Dict[str, Any]:
    """The log: the format tag, the origin's `structure` digest, the entries in order and the
    refits. The document carries no id."""
    return {"format": LOG_FORMAT, "origin": lineage.origin_digest,
            "entries": [e.to_json() for e in lineage.entries],
            "refits": [{"stamp": r.stamp.to_json(), "head": r.head} for r in lineage.refits]}


_LOG_KEYS = {"format", "origin", "entries", "refits"}
_ENTRY_KEYS = {"id", "head", "operations", "stamp", "id_map"}
_REFIT_KEYS = {"stamp", "head"}
_STAMP_KEYS = {"version", "source", "status", "evidence", "validation"}


def _keys(data: Any, keys: set, what: str) -> None:
    if not isinstance(data, Mapping) or set(data) != keys:
        found = sorted(data) if isinstance(data, Mapping) else type(data).__name__
        raise PatchRefused(LOG_MISMATCH, None, f"{what}: keys {found}, not {sorted(keys)}")


def _stamp_from_json(data: Any, what: str, statuses: Tuple[str, ...]) -> PatchStamp:
    """A stored stamp: its five keys, each of its type, a known status among `statuses`."""
    _keys(data, _STAMP_KEYS, what)
    if not all(isinstance(data[k], str) for k in ("version", "source", "status", "evidence")):
        raise PatchRefused(LOG_MISMATCH, None, f"{what}: a field that is not a text")
    if data["status"] not in statuses:
        raise PatchRefused(LOG_MISMATCH, None, f"{what}: status {data['status']!r} is not one "
                                               f"of {list(statuses)}")
    if not isinstance(data["validation"], list) or not all(
            isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) for x in v)
            for v in data["validation"]):
        raise PatchRefused(LOG_MISMATCH, None, f"{what}: validation is not a list of pairs")
    return PatchStamp.from_json(data)


def lineage_from_json(origin_document: Mapping[str, Any], data: Mapping[str, Any],
                      stamp: Stamp = LOAD_STAMP) -> Lineage:
    """Replay a stored log on its origin document; every entry's head, id and id map must equal
    the replay's, and every refit's head must be the origin's digest or an entry of the log.
    An unknown format tag is refused `unknown_format`, an operation name that is a text and
    not one of the nine `unknown_operation`, everything else that is not a log this module
    wrote (a missing or unknown key, a malformed operation, atom or stamp, an operation not in
    the written form, a patch the replay refuses) `log_mismatch`. The typed checks are the
    guarantee that no other exception escapes; `TestLogFuzz` is their test."""
    if not isinstance(data, Mapping) or data.get("format") != LOG_FORMAT:
        tag = data.get("format") if isinstance(data, Mapping) else None
        raise PatchRefused(UNKNOWN_FORMAT, None, f"unknown log format {tag!r}")
    _keys(data, _LOG_KEYS, "the log")
    lineage = open_lineage(origin_document, stamp)
    if data["origin"] != lineage.origin_digest:
        raise PatchRefused(LOG_MISMATCH, None, "the log is of another origin document")
    if not isinstance(data["entries"], list) or not isinstance(data["refits"], list):
        raise PatchRefused(LOG_MISMATCH, None, "entries and refits must be lists")
    heads = {lineage.head}
    for n, e in enumerate(data["entries"]):
        _keys(e, _ENTRY_KEYS, f"entry {n}")
        if not isinstance(e["operations"], list):
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: operations is not a list")
        try:
            ops = tuple(operation_from_json(op) for op in e["operations"])
        except PatchRefused:
            raise                                   # an unknown operation name
        except ValueError as error:
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: a malformed operation "
                                                   f"({error})") from None
        if [operation_to_json(op) for op in ops] != e["operations"]:
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: an operation not in the "
                                                   f"written form")
        try:
            for i, op in enumerate(ops):
                _operand_types(i, op)
        except PatchRefused as refused:
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: an operand is not of its type "
                                                   f"({refused})") from None
        if e["head"] != lineage.head or entry_id(lineage.head, ops) != e["id"]:
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: id or head does not replay")
        try:
            applied = _run(lineage, ops)
        except PatchRefused as refused:
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: the replay refuses it "
                                                   f"({refused})") from None
        if applied.id_map.to_json() != e["id_map"]:
            raise PatchRefused(LOG_MISMATCH, None, f"entry {n}: the id map does not replay")
        lineage = commit(lineage, applied, _stamp_from_json(e["stamp"], f"entry {n} stamp",
                                                            (COMMITTED,)))
        heads.add(lineage.head)
    for n, r in enumerate(data["refits"]):
        _keys(r, _REFIT_KEYS, f"refit {n}")
        if not isinstance(r["head"], str) or r["head"] not in heads:
            raise PatchRefused(LOG_MISMATCH, None, f"refit {n}: its head is not in the log")
        lineage = dataclasses.replace(lineage, refits=lineage.refits + (
            Refit(_stamp_from_json(r["stamp"], f"refit {n} stamp", (PROVISIONAL, COMMITTED)),
                  r["head"]),))
    return lineage


# ── positions ────────────────────────────────────────────────────────────────────────────────
def site_of(lineage: Lineage, case: str) -> Site:
    """The fitter's address of a live case in the current document."""
    doc = lineage.document()
    for node, i, ch in _list_nodes(doc):
        ids = lineage.ids(node)
        if case in ids:
            name = doc["domain"]["skills"][i]["name"]
            return Site(OUTCOME_SITE if ch is None else OBSERVATION_SITE, name, ch or "",
                        ids.index(case))
    raise PatchRefused(MISSING_ADDRESS, None, f"{case!r} is not a live case")


def case_at(lineage: Lineage, site: Site) -> str:
    """The id of the case at `site` in the current document."""
    if site.kind == OUTCOME_SITE:
        node = node_id(site.skill, "outcome")
    elif site.kind == OBSERVATION_SITE:
        node = node_id(site.skill, "observation", site.channel)
    else:
        raise PatchRefused(MISSING_ADDRESS, None, f"{site.kind} is not a decision list")
    ids = lineage.ids(node)
    if not 0 <= site.case < len(ids):
        raise PatchRefused(MISSING_ADDRESS, None, f"no case {site.case} in {node}")
    return ids[site.case]


__all__ = [
    "AddCase", "Applied", "CANONICAL_ONLY", "COMMITTED", "Entry", "IdMap", "LOAD_STAMP",
    "LOG_FORMAT", "Lineage", "MergeCases", "MoveCase", "NarrowCase", "OPERATIONS", "Operation",
    "PROVISIONAL", "PatchRefused", "PatchStamp", "REASONS", "ROLLED_BACK", "Refit",
    "RemoveCase", "RestoreCase", "STATUSES", "SetDistribution", "SizeChange", "SplitCase", "Tombstone", "WidenCase",
    "apply", "atom_from_json", "case_at", "case_digest", "commit", "distribution_from_json",
    "duplicate_of", "entry_id", "free_parameters", "lineage_from_json", "lineage_to_json",
    "open_lineage", "operation_from_json", "operation_to_json", "record_refit", "site_of",
    "structure_digest", "written_document", "written_size",
]
