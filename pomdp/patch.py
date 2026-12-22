"""The patch frame of ADR T12 (decisions 1, 2, 5, 7 and 8): the written document and its
`structure` digest, the lineage of case identities with its log, `apply` with validation, typed
refusals and atomicity, and the nine operations on a decision list (S2a); the operations on a
skill and on the model, T10's `replace_skill`, the `nominal` digest and `changes_nominal` (S2b,
first part); `equivalent_on_instance` and the adapter `model_patch_record` (S2b, second part).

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
    Iterable,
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
    BetaPrior,
    Deterministic,
    Distribution,
    DomainIR,
    Effect,
    HiddenPrior,
    LiftedLiteral,
    ParameterDecl,
    ParameterEquals,
    Predicate,
    PredicateName,
    ProblemIR,
)
from shared.versioning import ModelPatch, ModelVersion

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
    RESERVED_SCOPES,
    GraphError,
    build_graph,
    case_status,
    case_digest as graph_case_digest,
    check_coverage,
    covers,
    equivalent_cases,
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
# S2b: the operations on a skill and on the model
WILDCARD_PLACE = "wildcard"                    # a wildcard where the IR forbids it
HIDDEN_PRECONDITION = "hidden_precondition"    # a hidden predicate in a precondition
STATIC_EFFECT = "static_effect"                # an effect on a static predicate
ADDED_AND_DELETED = "added_and_deleted"        # a literal both added and deleted in one group
OUTCOME_IN_USE = "outcome_in_use"              # the nominal label, or a label a case names
PARAMETER_IN_USE = "parameter_in_use"          # a parameter a probability names
REASONS = (MISSING_ADDRESS, BAD_ATOM, UNKNOWN_NAME, DUPLICATE, UNDECLARED_DEPENDENCY,
           LAST_CASE_CONDITIONAL, MERGE_CONDITION, NOT_RETIRED, DROP_KEYS, UNKNOWN_OPERATION,
           INTERFACE_CHANGE, BAD_DEPENDENCY_FORM, EXISTING_CHECK, STALE_HEAD, LOG_MISMATCH,
           UNKNOWN_FORMAT, NOT_CANONICAL, WILDCARD_PLACE, HIDDEN_PRECONDITION, STATIC_EFFECT,
           ADDED_AND_DELETED, OUTCOME_IN_USE, PARAMETER_IN_USE)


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


def _sorted(items: Sequence[Any]) -> List[Any]:
    return sorted(items, key=canonical_key)


def nominal_digest(domain: DomainIR, problem: ProblemIR) -> str:
    """The `nominal` digest (decision 2): the sha256 of the canonical JSON of the declarations
    (types, constants, predicates with their observable and fluent flags, channels and symbols,
    the skills' names, parameters and parameter types, the problem's objects); per skill its
    preconditions and negative preconditions, its nominal outcome label and that outcome's
    effects on observable predicates, each list sorted; the problem's observable `init` and its
    goal, each sorted. Nothing else: no case, distribution, parameter, prior, hidden effect,
    other outcome, stamp or reward."""
    observable = {str(p.name): p.observable for p in domain.predicates}
    skills = []
    for s in domain.skills:
        effects = s.effects
        for o in s.outcomes:
            if o.label == s.outcome_label:
                effects = o.effects
        skills.append({
            "name": str(s.name), "parameters": list(s.parameters),
            "parameter_types": list(s.parameter_types),
            "preconditions": _sorted([p.canonical() for p in s.preconditions]),
            "negative_preconditions": _sorted([p.canonical()
                                               for p in s.negative_preconditions]),
            "nominal": s.outcome_label,
            "effects": _sorted([e.canonical() for e in effects
                                if observable[str(e.predicate.name)]])})
    data = {
        "declarations": {
            "types": list(domain.types),
            "constants": [c.canonical() for c in domain.constants],
            "predicates": [{"name": str(p.name), "param_types": list(p.param_types),
                            "fluent": p.fluent, "observable": p.observable}
                           for p in domain.predicates],
            "channels": [ch.canonical() for ch in domain.observation_channels],
            "objects": [o.canonical() for o in problem.objects]},
        "skills": skills,
        "init": _sorted([lit.canonical() for lit in problem.init
                         if observable.get(str(lit.name), True)]),
        "goal": _sorted([lit.canonical() for lit in problem.goal])}
    return _sha(canonical_key(data))


_NOMINAL_SEEN: Dict[str, str] = {}


def _nominal_of_text(text: str) -> str:
    """The `nominal` digest of a lineage's document (its canonical JSON text); every such
    document passed `accept`, and the stamp does not enter the digest. Remembered by text (a
    value of a pure function; at most 512 texts are kept)."""
    if text not in _NOMINAL_SEEN:
        if len(_NOMINAL_SEEN) >= 512:
            _NOMINAL_SEEN.clear()
        _NOMINAL_SEEN[text] = nominal_digest(*accept(_loads(text), LOAD_STAMP))
    return _NOMINAL_SEEN[text]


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


def _effect_from_json(data: Any) -> Effect:
    """An effect from its JSON; anything else raises `ValueError` (only)."""
    if not isinstance(data, dict) or set(data) != {"predicate", "positive"} \
            or not isinstance(data["positive"], bool):
        raise ValueError(f"bad effect {data!r}")
    predicate = _ir(lambda: _predicate_from_json(data["predicate"]))
    return Effect(predicate, data["positive"])


def _prior_from_json(data: Any) -> BetaPrior:
    """A Beta prior from `{"beta": [a, b]}` with two texts; anything else raises `ValueError`."""
    if not isinstance(data, dict) or set(data) != {"beta"} or not isinstance(data["beta"], list) \
            or len(data["beta"]) != 2 or not all(isinstance(x, str) for x in data["beta"]):
        raise ValueError(f"bad prior {data!r}")
    a, b = data["beta"]
    return _ir(lambda: BetaPrior(Fraction(a), Fraction(b)))  # type: ignore[no-any-return]


def _hidden_from_json(data: Any) -> HiddenPrior:
    """A hidden prior entry from its JSON; anything else raises `ValueError` (only)."""
    if not isinstance(data, dict) or set(data) != {"literal", "p"}:
        raise ValueError(f"bad hidden prior {data!r}")
    literal = _ir(lambda: _predicate_from_json(data["literal"]))
    p = _probability_form(data["p"])
    return _ir(lambda: HiddenPrior(literal, p))  # type: ignore[no-any-return]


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


#: The nine operations on a decision list (S2a).
LIST_OPERATIONS: Tuple[Type[Any], ...] = (SplitCase, MergeCases, NarrowCase, WidenCase,
                                          SetDistribution, AddCase, RemoveCase, RestoreCase,
                                          MoveCase)


# ── 3b. the operations on a skill and on the model (decision 7; S2b) ────────────────────────
# A precondition, an effect, an outcome, a parameter and a declared pattern have no lineage id:
# each is addressed by its content (decision 5, "Named and atomic elements"), and its history
# is kept under that address (`element_address`).
@dataclass(frozen=True)
class AddPrecondition:
    """Add `literal` to the preconditions (`positive`) or the negative preconditions, at `at`
    (the end when None); into an absent `negative_preconditions` it creates the key."""
    skill: str
    positive: bool
    literal: Predicate
    at: Optional[int] = None
    NAME: ClassVar[str] = "add_precondition"


@dataclass(frozen=True)
class RemovePrecondition:
    """Remove `literal` from the preconditions (`positive`) or the negative preconditions;
    `drop_keys` may name `negative_preconditions` when the removal empties it."""
    skill: str
    positive: bool
    literal: Predicate
    drop_keys: Tuple[str, ...] = ()
    NAME: ClassVar[str] = "remove_precondition"

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_keys", _tuple(self.drop_keys))


@dataclass(frozen=True)
class AddOutcome:
    """Declare the outcome `label` with `effects`, at `at` of the outcomes (the end when None);
    into an absent `outcomes` it creates the key."""
    skill: str
    label: str
    effects: Tuple[Effect, ...]
    at: Optional[int] = None
    NAME: ClassVar[str] = "add_outcome"

    def __post_init__(self) -> None:
        object.__setattr__(self, "effects", _tuple(self.effects))


@dataclass(frozen=True)
class RemoveOutcome:
    """Remove the outcome `label`; valid only when no case names it and it is not the nominal
    one. `drop_keys` may name `outcomes` when the removal empties it."""
    skill: str
    label: str
    drop_keys: Tuple[str, ...] = ()
    NAME: ClassVar[str] = "remove_outcome"

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_keys", _tuple(self.drop_keys))


@dataclass(frozen=True)
class AddEffect:
    """Add an effect to the outcome `outcome`, or, on a skill without outcomes, to the plain
    effect list, addressed by the nominal label; into an absent `effects` it creates the key."""
    skill: str
    outcome: str
    positive: bool
    literal: Predicate
    at: Optional[int] = None
    NAME: ClassVar[str] = "add_effect"


@dataclass(frozen=True)
class RemoveEffect:
    """Remove an effect, addressed as `AddEffect` addresses it; `drop_keys` may name `effects`
    when the removal empties the plain effect list."""
    skill: str
    outcome: str
    positive: bool
    literal: Predicate
    drop_keys: Tuple[str, ...] = ()
    NAME: ClassVar[str] = "remove_effect"

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_keys", _tuple(self.drop_keys))


@dataclass(frozen=True)
class SetNominalOutcome:
    """Move the nominal label (`outcome_label`) to a declared outcome."""
    skill: str
    label: str
    NAME: ClassVar[str] = "set_nominal_outcome"


@dataclass(frozen=True)
class AddParameter:
    """Declare the parameter `name` with its prior, at `at` of the parameters (the end when
    None); into an absent `parameters` it creates the key. `note` is written when not empty
    (as `ParameterDecl.canonical` writes it), so a removal's inverse gives the bytes back."""
    name: str
    prior: BetaPrior
    at: Optional[int] = None
    note: str = ""
    NAME: ClassVar[str] = "add_parameter"


@dataclass(frozen=True)
class RemoveParameter:
    """Remove the parameter `name`; valid only when no probability names it. `drop_keys` may
    name `parameters` when the removal empties it."""
    name: str
    drop_keys: Tuple[str, ...] = ()
    NAME: ClassVar[str] = "remove_parameter"

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_keys", _tuple(self.drop_keys))


@dataclass(frozen=True)
class SetHiddenPrior:
    """Replace the problem's hidden prior with `hidden_prior` (T10's operation); None removes
    the key, so the inverse of a setting on a document without the key gives it back."""
    hidden_prior: Optional[Tuple[HiddenPrior, ...]]
    NAME: ClassVar[str] = "set_hidden_prior"

    def __post_init__(self) -> None:
        if self.hidden_prior is not None:
            object.__setattr__(self, "hidden_prior", _tuple(self.hidden_prior))


@dataclass(frozen=True)
class DeclareDependency:
    """Add `pattern` to the skill's `depends_on`, at `at` (the end when None); into an absent
    field it creates it (decision 6)."""
    skill: str
    pattern: Predicate
    at: Optional[int] = None
    NAME: ClassVar[str] = "declare_dependency"


@dataclass(frozen=True)
class UndeclareDependency:
    """Remove `pattern` from `depends_on`; the last one leaves "declared, none" (`[]`) unless
    `drop_keys` names `depends_on`."""
    skill: str
    pattern: Predicate
    drop_keys: Tuple[str, ...] = ()
    NAME: ClassVar[str] = "undeclare_dependency"

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_keys", _tuple(self.drop_keys))


#: A replaced skill's written fields, in the order a replaced skill writes them (T10's
#: `pomdp.repair.WRITTEN_FIELDS`, restated: this module does not import `pomdp.repair`).
WRITTEN_FIELDS = ("preconditions", "negative_preconditions", "effects", "outcomes",
                  "outcome_label", "outcome_cases", "observation_cases")
#: The skill fields the interface fixes (T10's `FIXED_SKILL_FIELDS`, restated).
FIXED_SKILL_FIELDS = ("name", "parameters", "parameter_types")


@dataclass(frozen=True)
class ReplaceSkill:
    """T10's `replace_skill`: the written fields of `body` replace the skill's (keys that stay
    keep their order, omitted written fields go, new ones are appended in `WRITTEN_FIELDS`
    order). `body` is held as its canonical JSON text (a mapping given is written so).

    Identities (ADR T12 S2b, Addendum 3): every live case of the skill's decision-list nodes is
    retired with a tombstone, and the cases of the new body get the ids `<entry id>.<i>.<k>`
    (`k` over the skill's nodes in node order, each list in written order), or, with `ids`
    (per node, the ids its cases take, in order), their old ids back as restorations."""
    skill: str
    body: str
    ids: Optional[Tuple[Tuple[str, Tuple[str, ...]], ...]] = None
    NAME: ClassVar[str] = "replace_skill"

    def __post_init__(self) -> None:
        if isinstance(self.body, Mapping) and _json_shaped(dict(self.body)):
            object.__setattr__(self, "body", canonical_key(dict(self.body)))
        elif isinstance(self.body, str) and _text(self.body):
            parsed = _parsed(self.body)          # C5: a text is written as the canonical text
            if isinstance(parsed, dict) and _json_shaped(parsed):   # of its JSON object; any
                object.__setattr__(self, "body", canonical_key(parsed))  # other text is left
        if self.ids is not None:
            try:
                pairs = self.ids.items() if isinstance(self.ids, Mapping) else self.ids
                normal = tuple(sorted(((n, tuple(c) if isinstance(c, (list, tuple)) else c)
                                       for n, c in pairs),  # type: ignore
                                      key=lambda p: p[0]))
            except (TypeError, ValueError):
                return                         # `_operand_types` names it
            object.__setattr__(self, "ids", normal)

    def body_json(self) -> Dict[str, Any]:
        return _loads(self.body)  # type: ignore[no-any-return]


#: T10's four operations as stored (`pomdp.repair.OPERATIONS`, restated: no import of
#: `pomdp.repair`): their names and fields.
T10_FORMS: Dict[str, Tuple[str, ...]] = {
    "replace_skill": ("skill", "body"), "add_parameter": ("name", "prior"),
    "remove_parameter": ("name",), "set_hidden_prior": ("hidden_prior",)}


def operations_from_t10(patch: Any) -> Tuple[Operation, ...]:
    """A stored T10 patch (a list of T10's four operations in their stored JSON: an
    `add_parameter` without `at` and `note`, a `remove_parameter` without `drop_keys`, a
    `set_hidden_prior` whose value is a list) as T12 operations in the normal order: first, in
    their stored order, every `add_parameter` and every parameter operation whose name another
    parameter operation of the patch also names; then the `replace_skill` operations; then the
    `set_hidden_prior` operations; then the other `remove_parameter` operations (each group in
    its stored order). For a patch that names each parameter at most once, this order keeps the
    rules J of every intermediate document (a parameter is declared before it is named and
    removed after its last use). For a patch that names one parameter in two operations it does
    not: the two stay beside the additions, so a removal of a parameter in use can come before
    the `replace_skill` or `set_hidden_prior` that stops naming it, and an addition and a
    removal can come before the `replace_skill` that names the parameter in between; such a
    patch can be refused where its stored order, or another order, is accepted (no stored
    patch of T10 or T11 has this shape).
    Anything that is not a list of the four forms raises `ValueError` (only): the patch is a
    `list` (not a tuple or another sequence), a parameter name and a skill name are non-empty
    texts, and no value of an operation holds a number that is not finite (a NaN or an
    infinity, which JSON does not write).

    The bytes: a prior and a hidden prior entry are read by their parse, so where T10's
    document writes one outside the written form, T12's document is the written form of T10's
    (`written_document(*accept(...))`); a `replace_skill` body outside the written form is
    refused `not_canonical`.

    A known limit: T12 checks every operation and T10 only the final document, so a patch
    whose earlier operation is superseded (a skill replaced twice, the hidden prior set twice)
    is refused when the superseded operation breaks a rule, and a parameter in use that is
    removed and added again is refused `parameter_in_use`."""
    if not isinstance(patch, list):
        raise ValueError(f"not a patch (a list of operations): {patch!r}")
    read: List[Tuple[str, Operation]] = []
    for n, j in enumerate(patch):
        kind = j.get("op") if isinstance(j, Mapping) else None
        if not isinstance(kind, str) or kind not in T10_FORMS \
                or set(j) != {"op", *T10_FORMS[kind]}:
            raise ValueError(f"operation {n}: not one of T10's four forms: {j!r}")
        if not _finite(j):
            raise ValueError(f"operation {n}: a number that is not finite: {j!r}")
        op: Operation
        if kind in ("add_parameter", "remove_parameter") and not (_text(j["name"])
                                                                  and j["name"]):
            raise ValueError(f"operation {n}: a parameter name is a non-empty text")
        if kind == "replace_skill" and not (_text(j["skill"]) and j["skill"]):
            raise ValueError(f"operation {n}: a skill name is a non-empty text")
        if kind == "add_parameter":
            op = AddParameter(j["name"], _prior_from_json(j["prior"]))
        elif kind == "remove_parameter":
            op = RemoveParameter(j["name"])
        elif kind == "set_hidden_prior" and not isinstance(j["hidden_prior"], list):
            raise ValueError(f"operation {n}: T10's hidden prior is a list")
        else:
            op = operation_from_json(j)
        read.append((kind, op))
    names = [op.name for _, op in read if isinstance(op, (AddParameter, RemoveParameter))]
    first = [op for kind, op in read if kind == "add_parameter"
             or (kind == "remove_parameter" and names.count(op.name) > 1)]  # type: ignore
    rest = [op for _, op in read if not any(op is x for x in first)]
    order = ("replace_skill", "set_hidden_prior", "remove_parameter")
    return tuple(first + sorted(rest, key=lambda op: order.index(op.NAME)))  # type: ignore


def _finite(value: Any) -> bool:
    """No float inside `value` (dicts and lists walked) is a NaN or an infinity."""
    if isinstance(value, float):
        return value == value and value not in (float("inf"), float("-inf"))
    if isinstance(value, Mapping):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return True


def _tuple(value: Any) -> Any:
    """A list-like field as a tuple (a text, a mapping or a non-iterable is left as it is, for
    `_operand_types` to refuse)."""
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


#: The operations on a skill and on the model (S2b), in the order of decision 7's tables.
SKILL_OPERATIONS: Tuple[Type[Any], ...] = (AddPrecondition, RemovePrecondition, AddOutcome,
                                           RemoveOutcome, AddEffect, RemoveEffect,
                                           SetNominalOutcome)
MODEL_OPERATIONS: Tuple[Type[Any], ...] = (AddParameter, RemoveParameter, SetHiddenPrior,
                                           DeclareDependency, UndeclareDependency)

Operation = Union[SplitCase, MergeCases, NarrowCase, WidenCase, SetDistribution, AddCase,
                  RemoveCase, RestoreCase, MoveCase, AddPrecondition, RemovePrecondition,
                  AddOutcome, RemoveOutcome, AddEffect, RemoveEffect, SetNominalOutcome,
                  AddParameter, RemoveParameter, SetHiddenPrior, DeclareDependency,
                  UndeclareDependency, ReplaceSkill]
OPERATIONS: Tuple[Type[Any], ...] = (LIST_OPERATIONS + SKILL_OPERATIONS + MODEL_OPERATIONS
                                     + (ReplaceSkill,))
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
        elif f.name in ("literal", "pattern", "prior"):
            out[f.name] = value.canonical()
        elif f.name == "effects":
            out[f.name] = [e.canonical() for e in value]
        elif f.name == "hidden_prior":
            out[f.name] = None if value is None else [h.canonical() for h in value]
        elif f.name == "body":
            out[f.name] = _loads(value)
        elif f.name == "ids":
            if value is not None:                # written only when set: a T10 answer reads
                out[f.name] = {n: list(c) for n, c in value}         # as it is
        else:
            out[f.name] = value
    return out


def operation_from_json(data: Mapping[str, Any]) -> Operation:
    """An operation from its JSON, every field present (as `operation_to_json` writes it), each
    of its type. An `op` that is a text and not the name of an operation is refused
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
    if cls is ReplaceSkill and "ids" not in data:
        fields.discard("ids")                    # absent: no ids (T10's answers)
    if set(data) - {"op"} != fields:
        raise ValueError(f"{name}: fields {sorted(set(data) - {'op'})}, not {sorted(fields)}")
    for f in dataclasses.fields(cls):
        if f.name not in fields:
            continue
        value = data[f.name]
        if cls in LIST_OPERATIONS:
            pass
        elif f.name in ("skill", "label", "outcome", "name", "note"):
            if not isinstance(value, str):
                raise ValueError(f"{name}: {f.name} is not a text")
            kwargs[f.name] = value
            continue
        elif f.name == "positive":
            if not isinstance(value, bool):
                raise ValueError(f"{name}: positive is not a boolean")
            kwargs[f.name] = value
            continue
        elif f.name in ("literal", "pattern"):
            kwargs[f.name] = _ir(lambda: _predicate_from_json(value))
            continue
        elif f.name == "effects":
            if not isinstance(value, list):
                raise ValueError(f"{name}: effects is not a list")
            kwargs[f.name] = tuple(_effect_from_json(e) for e in value)
            continue
        elif f.name == "prior":
            kwargs[f.name] = _prior_from_json(value)
            continue
        elif f.name == "hidden_prior":
            if value is not None and not isinstance(value, list):
                raise ValueError(f"{name}: hidden_prior is not a list or null")
            kwargs[f.name] = None if value is None else tuple(_hidden_from_json(h)
                                                              for h in value)
            continue
        elif f.name == "body":
            if not isinstance(value, dict) or not _json_shaped(value):
                raise ValueError(f"{name}: body is not a JSON object")
            kwargs[f.name] = canonical_key(value)
            continue
        elif f.name == "ids":
            if not isinstance(value, dict) or not all(
                    isinstance(c, list) and all(isinstance(x, str) for x in c)
                    for c in value.values()):
                raise ValueError(f"{name}: ids is not an object of id lists")
            kwargs[f.name] = tuple((n, tuple(c)) for n, c in value.items())
            continue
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
        if not all(_text(x) for x in (self.version, self.source, self.evidence)):
            raise ValueError(f"a stamp's version, source and evidence are texts: {self!r}")
        if not _text(self.status) or self.status not in STATUSES:
            raise ValueError(f"a stamp's status is one of {list(STATUSES)}, not "
                             f"{self.status!r}")
        if isinstance(self.validation, (str, bytes)) or not isinstance(
                self.validation, (tuple, list)):
            raise ValueError(f"a stamp's validation is a sequence of pairs: {self.validation!r}")
        pairs = tuple(tuple(v) if isinstance(v, (tuple, list)) else v
                      for v in self.validation)
        if not all(isinstance(v, tuple) and len(v) == 2 and all(_text(x) for x in v)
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
        # S2b
        self.made: Dict[int, List[str]] = {}      # the ids a `replace_skill` created
        self.skills: Dict[int, int] = {}          # touched skill index -> last operation
        self.flags: Dict[str, Tuple[bool, bool]] = {
            p["name"]: (p.get("fluent", True), p.get("observable", True))
            for p in self.doc["domain"]["predicates"]}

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
    if not isinstance(op, LIST_OPERATIONS):
        _element_step(w, i, op)                  # S2b: a skill, the model, `replace_skill`
        return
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
        content = _loads(stone.content)          # J2, J3: its labels, symbols and parameter
        w.check_distribution(i, skill, channel, distribution_from_json(content["distribution"]))
        target, created = _create_list(skill, channel, w.channels)
        target.insert(at, content)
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


# ── S2b: the steps of the operations on a skill and on the model ─────────────────────────────
HIDDEN_PRIOR_ADDRESS = "problem/hidden_prior"


def _literal_text(literal: Mapping[str, Any]) -> str:
    return f"{literal['name']}({','.join(literal.get('args', []))})"


def element_address(kind: str, skill: str = "", label: str = "", positive: bool = True,
                    literal: Optional[Mapping[str, Any]] = None, name: str = "") -> str:
    """The address of a named element, under which its history is kept (decision 5): its
    content inside its skill. `kind` is `precondition`, `effect` (in the outcome `label`; the
    plain effects of a skill without outcomes under its nominal label), `outcome`, `nominal`,
    `pattern`, `parameter` or `hidden_prior`. A literal is written `name(arg,...)`, with `+` or
    `-` before it for a precondition and an effect."""
    sign = "+" if positive else "-"
    if kind == "precondition":
        assert literal is not None
        return f"{skill}/precondition/{sign}{_literal_text(literal)}"
    if kind == "effect":
        assert literal is not None
        return f"{skill}/effect/{label}/{sign}{_literal_text(literal)}"
    if kind == "outcome":
        return f"{skill}/outcomes/{label}"
    if kind == "nominal":
        return f"{skill}/outcome_label"
    if kind == "pattern":
        assert literal is not None
        return f"{skill}/depends_on/{_literal_text(literal)}"
    if kind == "parameter":
        return f"domain/parameter/{name}"
    if kind == "hidden_prior":
        return HIDDEN_PRIOR_ADDRESS
    raise ValueError(f"unknown element kind {kind!r}")


def _skill_addresses(skill: Mapping[str, Any]) -> List[str]:
    """Every element address of a skill (a `replace_skill` adds its entry to each, before and
    after): its preconditions of both signs, its effects per group, its outcomes, its nominal
    label and its declared patterns."""
    name = skill["name"]
    out = [element_address("precondition", name, positive=True, literal=p)
           for p in skill.get("preconditions") or []]
    out += [element_address("precondition", name, positive=False, literal=p)
            for p in skill.get("negative_preconditions") or []]
    for o in skill.get("outcomes") or []:
        out.append(element_address("outcome", name, o["label"]))
        out += [element_address("effect", name, o["label"], e["positive"], e["predicate"])
                for e in o.get("effects") or []]
    out += [element_address("effect", name, skill.get("outcome_label", ""), e["positive"],
                            e["predicate"]) for e in skill.get("effects") or []]
    out.append(element_address("nominal", name))
    out += [element_address("pattern", name, literal=p) for p in skill.get("depends_on") or []]
    return out


def _skill_at(w: _Work, i: int, name: str) -> Tuple[int, Dict[str, Any]]:
    for k, s in enumerate(w.doc["domain"]["skills"]):
        if s["name"] == name:
            return k, s
    raise PatchRefused(MISSING_ADDRESS, i, f"unknown skill {name!r}")


def _check_literal(w: _Work, i: int, skill: Mapping[str, Any], literal: Predicate) -> None:
    """A lifted literal of the skill: a declared predicate (`unknown_name`), its arity and the
    type of each argument, a parameter of the skill or a declared constant (`bad_atom`). The
    wildcard is left to the caller."""
    w.check_atom(i, skill, LiftedLiteral(literal, True))


def _check_effect(w: _Work, i: int, skill: Mapping[str, Any], positive: bool,
                  literal: Predicate) -> None:
    _check_literal(w, i, skill, literal)
    if positive and WILDCARD in literal.args:
        raise PatchRefused(WILDCARD_PLACE, i, f"a wildcard in the positive effect {literal}")
    if not w.flags[str(literal.name)][0]:
        raise PatchRefused(STATIC_EFFECT, i, f"an effect on the static predicate "
                                             f"{literal.name}")


def _check_precondition(w: _Work, i: int, skill: Mapping[str, Any], positive: bool,
                        literal: Predicate) -> None:
    """J1 for a precondition: a literal of the skill, no wildcard in a positive one, no hidden
    predicate."""
    _check_literal(w, i, skill, literal)
    if positive and WILDCARD in literal.args:
        raise PatchRefused(WILDCARD_PLACE, i, f"a wildcard in the precondition {literal}")
    if not w.flags[str(literal.name)][1]:
        raise PatchRefused(HIDDEN_PRECONDITION, i, f"the hidden predicate {literal.name} in a "
                                                   f"precondition")


def _declared_labels(skill: Mapping[str, Any]) -> List[Any]:
    """The labels a case of the skill's outcome node may name (J3): its declared outcomes, or
    its nominal label when it declares none."""
    return [o.get("label") for o in skill.get("outcomes") or []] or [skill.get("outcome_label")]


def _hold_rules(w: _Work, i: int, skill: Mapping[str, Any]) -> None:
    """J1 to J5 on a whole skill (a `replace_skill` body at its place, round three, C1), by the
    checks the element and list operations use, with their reasons; not the duplicate rule.
    `depends_on` is not a written field, so a body cannot change it: the skill keeps patterns
    the origin's checks or `DeclareDependency` already held to J1 (round five, R3)."""
    for key, positive in (("preconditions", True), ("negative_preconditions", False)):
        for p in skill.get(key) or []:
            _check_precondition(w, i, skill, positive, _predicate_from_json(p))
    groups = [skill.get("effects") or []]
    groups += [o.get("effects") or [] for o in skill.get("outcomes") or []]
    for group in groups:
        for m, e in enumerate(group):
            _check_effect(w, i, skill, e["positive"], _predicate_from_json(e["predicate"]))
            _both_ways(i, e, group[:m])
    labels = [o.get("label") for o in skill.get("outcomes") or []]
    if labels and skill.get("outcome_label") not in labels:
        raise PatchRefused(UNKNOWN_NAME, i, f"{skill['name']}: the nominal label "
                                            f"{skill.get('outcome_label')!r} is not a declared "
                                            f"outcome")
    lists: List[Tuple[Optional[str], Any]] = [(None, skill.get("outcome_cases") or [])]
    lists += list((skill.get("observation_cases") or {}).items())
    for channel, cases in lists:
        for case in cases:
            for a in case.get("when", []):
                w.check_atom(i, skill, atom_from_json(a))
            w.check_distribution(i, skill, channel,
                                 distribution_from_json(case["distribution"]))


def _effect_json(positive: bool, literal: Predicate) -> Dict[str, Any]:
    return {"predicate": literal.canonical(), "positive": positive}


def _conflicts(i: int, element: Dict[str, Any], group: Sequence[Any]) -> None:
    """The duplicate rule and check_dbn's rule for an effect added to a group: refused when the
    group holds it, or holds the same literal with the other sign (a delete with a wildcard is
    the move pattern and clashes with nothing)."""
    if element in group:
        raise PatchRefused(DUPLICATE, i, "the group already holds the effect")
    _both_ways(i, element, group)


def _both_ways(i: int, element: Dict[str, Any], group: Sequence[Any]) -> None:
    """J5: the group holds the literal of `element` with the other sign (`added_and_deleted`),
    unless its arguments hold a wildcard."""
    other = {"predicate": element["predicate"], "positive": not element["positive"]}
    if WILDCARD not in element["predicate"]["args"] and other in group:
        raise PatchRefused(ADDED_AND_DELETED, i, f"{_literal_text(element['predicate'])} would "
                                                 f"be both added and deleted")


#: The list keys a written skill must hold (a removal may not drop them, C6).
REQUIRED_LISTS = ("preconditions",)
#: J0: the keys a written skill holds after every operation (a `replace_skill` body without
#: one is refused at the replace; no operation drops one).
REQUIRED_SKILL_KEYS = ("preconditions", "outcome_label")


def _drop_own(i: int, container: Dict[str, Any], key: str, keys: Sequence[str]) -> None:
    """`drop_keys` of a removal from the list `container[key]`: only that key, only when the
    removal empties it, named once, and only a key the written document may omit (C6: not
    `preconditions`)."""
    if len(set(keys)) != len(keys):
        raise PatchRefused(DROP_KEYS, i, f"a key named twice in {list(keys)}")
    for k in keys:
        if k != key:
            raise PatchRefused(DROP_KEYS, i, f"{k!r} is not a key of this list")
        if k in REQUIRED_LISTS:
            raise PatchRefused(DROP_KEYS, i, f"{k!r} is required in a written skill")
        if container.get(key):
            raise PatchRefused(DROP_KEYS, i, f"{key} is not empty")
        del container[key]


def _insert(i: int, container: Dict[str, Any], key: str, at: Optional[int],
            element: Any) -> Tuple[str, ...]:
    """Insert `element` at `at` (the end when None) of `container[key]`, creating the key when
    absent; the keys created."""
    listed = container.get(key)
    size = len(listed) if listed is not None else 0
    where = size if at is None else _position(i, at, 0, size)
    created: Tuple[str, ...] = ()
    if listed is None:
        container[key] = listed = []
        created = (key,)
    listed.insert(where, element)
    return created


def _find_once(i: int, listed: Optional[Sequence[Any]], match: Any, what: str) -> int:
    """The one position where `match(element)` holds: `missing_address` when none, `duplicate`
    when more than one (the inverse would create a duplicate)."""
    found = [m for m, x in enumerate(listed or []) if match(x)]
    if not found:
        raise PatchRefused(MISSING_ADDRESS, i, f"no {what}")
    if len(found) > 1:
        raise PatchRefused(DUPLICATE, i, f"{what} is held {len(found)} times; its inverse "
                                         f"would create a duplicate")
    return found[0]


def _effect_group(i: int, skill: Dict[str, Any], label: str
                  ) -> Tuple[Optional[List[Any]], bool]:
    """The effect list `label` addresses: the outcome's, or on a skill without outcomes the
    plain list under the nominal label (None when absent); and whether it is the plain list."""
    outcomes = skill.get("outcomes") or []
    if outcomes:
        for o in outcomes:
            if o["label"] == label:
                return o["effects"], False
        raise PatchRefused(UNKNOWN_NAME, i, f"{skill['name']} has no outcome {label!r}")
    if label != skill.get("outcome_label"):
        raise PatchRefused(UNKNOWN_NAME, i, f"{skill['name']} has no outcome {label!r}")
    return skill.get("effects"), True


def _named_parameters(document: Mapping[str, Any]) -> set:
    """The parameters some probability of the document names (as `free_parameters` reads)."""
    named = set()
    for s in document["domain"]["skills"]:
        lists = [s.get("outcome_cases") or []]
        lists += list((s.get("observation_cases") or {}).values())
        for listed in lists:
            for c in listed:
                b = c.get("distribution", {}).get("bernoulli")
                if isinstance(b, dict) and isinstance(b.get("p"), dict) and "parameter" in b["p"]:
                    named.add(b["p"]["parameter"])
    for h in document["problem"].get("hidden_prior", []) or []:
        if isinstance(h.get("p"), dict) and "parameter" in h["p"]:
            named.add(h["p"]["parameter"])
    return named


def _element_step(w: _Work, i: int, op: Operation) -> None:  # noqa: C901 - one branch per op
    if isinstance(op, (AddParameter, RemoveParameter, SetHiddenPrior)):
        _model_step(w, i, op)
        return
    if isinstance(op, ReplaceSkill):
        _replace_step(w, i, op)
        return
    if not isinstance(op, (AddPrecondition, RemovePrecondition, AddOutcome, RemoveOutcome,
                           AddEffect, RemoveEffect, SetNominalOutcome, DeclareDependency,
                           UndeclareDependency)):
        raise PatchRefused(UNKNOWN_OPERATION, i, f"not an operation: {op!r}")
    k, skill = _skill_at(w, i, op.skill)
    w.skills[k] = i
    name = skill["name"]
    if isinstance(op, AddPrecondition):
        key = "preconditions" if op.positive else "negative_preconditions"
        _check_precondition(w, i, skill, op.positive, op.literal)
        element = op.literal.canonical()
        if element in (skill.get(key) or []):
            raise PatchRefused(DUPLICATE, i, f"{name} already holds the precondition")
        created = _insert(i, skill, key, op.at, element)
        w.touch(element_address("precondition", name, positive=op.positive, literal=element))
        w.inverse.append(RemovePrecondition(name, op.positive, op.literal, created))
    elif isinstance(op, RemovePrecondition):
        key = "preconditions" if op.positive else "negative_preconditions"
        element = op.literal.canonical()
        m = _find_once(i, skill.get(key), lambda x: x == element, f"{key} {op.literal}")
        del skill[key][m]
        _drop_own(i, skill, key, op.drop_keys)
        w.touch(element_address("precondition", name, positive=op.positive, literal=element))
        w.inverse.append(AddPrecondition(name, op.positive, op.literal, m))
    elif isinstance(op, AddOutcome):
        group: List[Dict[str, Any]] = []
        for e in op.effects:
            _check_effect(w, i, skill, e.positive, e.predicate)
            element = _effect_json(e.positive, e.predicate)
            _conflicts(i, element, group)
            group.append(element)
        if any(o["label"] == op.label for o in skill.get("outcomes") or []):
            raise PatchRefused(DUPLICATE, i, f"{name} already declares the outcome {op.label}")
        if not skill.get("outcomes") and op.label != skill.get("outcome_label"):
            raise PatchRefused(UNKNOWN_NAME, i, f"{name} declares no outcome: its first one is "
                                                f"its nominal label, not {op.label!r}")  # J4
        created = _insert(i, skill, "outcomes", op.at, {"label": op.label, "effects": group})
        w.touch(element_address("outcome", name, op.label))
        w.inverse.append(RemoveOutcome(name, op.label, created))
    elif isinstance(op, RemoveOutcome):
        outcomes = skill.get("outcomes")
        m = _find_once(i, outcomes, lambda o: o["label"] == op.label, f"outcome {op.label}")
        assert outcomes is not None
        others = len(outcomes) - 1
        old = outcomes.pop(m)                # the plain removal first: its own `drop_keys`
        _drop_own(i, skill, "outcomes", op.drop_keys)   # is refused at the operation
        # the nominal label may go only as the skill's only declared outcome (round two, D1;
        # J4): the skill is then written without a named outcome; `outcome_label` and the
        # plain `effects` are not touched
        if op.label == skill.get("outcome_label") and others:
            raise PatchRefused(OUTCOME_IN_USE, i, f"{op.label} is the nominal outcome of "
                                                  f"{name}, which declares other outcomes")
        labels = _declared_labels(skill)     # J3 on the result: the nominal label of a skill
        for c in skill.get("outcome_cases") or []:  # left without outcomes stays nameable
            if any(x not in labels for x in distribution_from_json(c["distribution"]).labels):
                raise PatchRefused(OUTCOME_IN_USE, i, f"a case of {name} names {op.label}")
        effects = old.get("effects") or []   # C3: its inverse would add an effect twice
        if any(effects.count(e) > 1 for e in effects):
            raise PatchRefused(DUPLICATE, i, f"the outcome {op.label} holds an effect twice; "
                                             f"its inverse would create a duplicate")
        w.touch(element_address("outcome", name, op.label))
        w.inverse.append(AddOutcome(name, op.label,
                                    tuple(_effect_from_json(e) for e in old["effects"]), m))
    elif isinstance(op, AddEffect):
        listed, plain = _effect_group(i, skill, op.outcome)
        _check_effect(w, i, skill, op.positive, op.literal)
        element = _effect_json(op.positive, op.literal)
        _conflicts(i, element, listed or [])
        if plain:
            created = _insert(i, skill, "effects", op.at, element)
        else:
            assert listed is not None
            _insert(i, {"effects": listed}, "effects", op.at, element)
            created = ()
        w.touch(element_address("effect", name, op.outcome, op.positive, element["predicate"]))
        w.inverse.append(RemoveEffect(name, op.outcome, op.positive, op.literal, created))
    elif isinstance(op, RemoveEffect):
        listed, plain = _effect_group(i, skill, op.outcome)
        element = _effect_json(op.positive, op.literal)
        m = _find_once(i, listed, lambda x: x == element, f"effect {op.literal}")
        assert listed is not None
        del listed[m]
        if plain:
            _drop_own(i, skill, "effects", op.drop_keys)
        elif op.drop_keys:
            raise PatchRefused(DROP_KEYS, i, "an outcome's effects key is not optional")
        w.touch(element_address("effect", name, op.outcome, op.positive, element["predicate"]))
        w.inverse.append(AddEffect(name, op.outcome, op.positive, op.literal, m))
    elif isinstance(op, SetNominalOutcome):
        labels = [o["label"] for o in skill.get("outcomes") or []] \
            or [skill.get("outcome_label")]
        if op.label not in labels:
            raise PatchRefused(UNKNOWN_NAME, i, f"{name} declares no outcome {op.label!r}")
        old_label = skill["outcome_label"]
        skill["outcome_label"] = op.label
        w.touch(element_address("nominal", name))
        w.inverse.append(SetNominalOutcome(name, old_label))
    elif isinstance(op, DeclareDependency):
        _check_literal(w, i, skill, op.pattern)
        element = op.pattern.canonical()
        if element in (skill.get("depends_on") or []):
            raise PatchRefused(DUPLICATE, i, f"{name} already declares {op.pattern}")
        created = _insert(i, skill, "depends_on", op.at, element)
        w.touch(element_address("pattern", name, literal=element))
        w.inverse.append(UndeclareDependency(name, op.pattern, created))
    elif isinstance(op, UndeclareDependency):
        element = op.pattern.canonical()
        m = _find_once(i, skill.get("depends_on"), lambda x: x == element,
                       f"declared pattern {op.pattern}")
        del skill["depends_on"][m]
        _drop_own(i, skill, "depends_on", op.drop_keys)
        w.touch(element_address("pattern", name, literal=element))
        w.inverse.append(DeclareDependency(name, op.pattern, m))
    else:
        raise PatchRefused(UNKNOWN_OPERATION, i, f"not an operation: {op!r}")


def _model_step(w: _Work, i: int, op: Operation) -> None:
    domain, problem = w.doc["domain"], w.doc["problem"]
    if isinstance(op, AddParameter):
        if any(q["name"] == op.name for q in domain.get("parameters") or []):
            raise PatchRefused(DUPLICATE, i, f"the parameter {op.name} is declared")
        element: Dict[str, Any] = {"name": op.name, "prior": op.prior.canonical()}
        if op.note:
            element["note"] = op.note
        created = _insert(i, domain, "parameters", op.at, element)
        w.declarations["parameters"].add(op.name)
        w.touch(element_address("parameter", name=op.name))
        w.inverse.append(RemoveParameter(op.name, created))
    elif isinstance(op, RemoveParameter):
        listed = domain.get("parameters")
        m = _find_once(i, listed, lambda q: q["name"] == op.name, f"parameter {op.name}")
        assert listed is not None
        old = listed.pop(m)                  # the plain removal first (round two, D2)
        _drop_own(i, domain, "parameters", op.drop_keys)
        if op.name in _named_parameters(w.doc):
            raise PatchRefused(PARAMETER_IN_USE, i, f"a probability names {op.name}")
        w.declarations["parameters"].discard(op.name)
        w.touch(element_address("parameter", name=op.name))
        w.inverse.append(AddParameter(op.name, _prior_from_json(old["prior"]), m,
                                      old.get("note", "")))
    elif isinstance(op, SetHiddenPrior):
        if op.hidden_prior is not None:
            seen: List[Any] = []
            for h in op.hidden_prior:
                _check_ground(w, i, h.literal)
                if isinstance(h.p, str) and h.p not in w.declarations["parameters"]:
                    raise PatchRefused(UNKNOWN_NAME, i, f"unknown parameter {h.p!r}")
                if h.literal in seen:
                    raise PatchRefused(DUPLICATE, i, f"the hidden prior lists {h.literal} "
                                                     f"twice")
                seen.append(h.literal)
        old = problem.get("hidden_prior")
        if op.hidden_prior is None:
            problem.pop("hidden_prior", None)
        else:
            problem["hidden_prior"] = [h.canonical() for h in op.hidden_prior]
        w.touch(HIDDEN_PRIOR_ADDRESS)
        w.inverse.append(SetHiddenPrior(None if old is None else
                                        tuple(_hidden_from_json(h) for h in old)))
    else:
        raise PatchRefused(UNKNOWN_OPERATION, i, f"not an operation: {op!r}")


def _check_ground(w: _Work, i: int, literal: Predicate) -> None:
    """A ground literal of the problem: a declared predicate (`unknown_name`), its arity, and
    each argument an object or a constant of the declared type (`bad_atom`); no wildcard."""
    name = str(literal.name)
    types = w.declarations["predicates"].get(name)
    if types is None:
        raise PatchRefused(UNKNOWN_NAME, i, f"unknown predicate {name!r}")
    if len(literal.args) != len(types):
        raise PatchRefused(BAD_ATOM, i, f"{name} takes {len(types)} arguments")
    known = dict(w.declarations["constants"])
    known.update({o["name"]: o["type"] for o in w.doc["problem"].get("objects", []) or []})
    for arg, want in zip(literal.args, types):
        if arg == WILDCARD:
            raise PatchRefused(WILDCARD_PLACE, i, f"a wildcard in the ground literal {literal}")
        if known.get(arg) != want:
            raise PatchRefused(BAD_ATOM, i, f"{name}: {arg!r} is not an object of type {want}")


def _skill_not_written(skill: Mapping[str, Any]) -> str:
    """'' when the written fields of a skill are in the written form this module writes (the
    rule `_not_written_form` applies to an origin), else the first place that is not."""
    for key in ("preconditions", "negative_preconditions", "effects", "outcomes",
                "outcome_cases", "depends_on"):
        if key in skill and not isinstance(skill[key], list):
            return f"{key} is not a list"
    obs = skill.get("observation_cases", {})
    if not isinstance(obs, dict) or not all(isinstance(v, list) for v in obs.values()):
        return "observation_cases is not an object of lists"
    lists = [("outcome_cases", skill.get("outcome_cases") or [])]
    lists += [(f"observation_cases.{ch}", cases) for ch, cases in obs.items()]
    for where, cases in lists:
        for k, case in enumerate(cases):
            if not isinstance(case, dict) or set(case) != {"when", "distribution"} \
                    or not isinstance(case["when"], list):
                return f"{where}#{k}: not a case"
            try:
                if any(atom_from_json(a).canonical() != a for a in case["when"]):
                    return f"{where}#{k}: an atom not written in canonical form"
                if distribution_from_json(case["distribution"]).canonical() \
                        != case["distribution"]:
                    return f"{where}#{k}: the distribution not written in canonical form"
            except ValueError as e:
                return f"{where}#{k}: {e}"
    for key, form in _SKILL_LISTS:
        for k, element in enumerate(skill.get(key) or []):
            found = _written_differs(element, form)
            if found:
                return f"{key}#{k}: {found}"
    return ""


def _ids_name_a_retired_list(i: int, node: str, ids: Sequence[str],
                             retired: Mapping[str, Tombstone]) -> None:
    """R1: the ids of a node name a list as it was retired (each tombstone followed by the next
    named id, the last by none), so that the inverse retires them with the same followers and
    every earlier tombstone keeps its node, content and follower."""
    for m, case in enumerate(ids):
        want = ids[m + 1] if m + 1 < len(ids) else None
        if retired[case].followed_by != want:
            raise PatchRefused(MISSING_ADDRESS, i, f"{node}: the ids do not name a list as it "
                                                   f"was retired: {case} was followed by "
                                                   f"{retired[case].followed_by}")


def _replace_step(w: _Work, i: int, op: ReplaceSkill) -> None:
    """T10's rewrite of the skill; the lineage as Addendum 3 of the S2b brief reads decision 5:
    the skill's live cases retired, the new body's cases created (or restored by `ids`)."""
    k, old = _skill_at(w, i, op.skill)
    body = op.body_json()
    for key in body:
        if key in FIXED_SKILL_FIELDS:
            raise PatchRefused(INTERFACE_CHANGE, i, f"the body may not contain {key!r}; the "
                                                    f"interface fixes it")
        if key not in WRITTEN_FIELDS:
            raise PatchRefused(EXISTING_CHECK, i, f"{key!r} is not a written field")
    new = {key: (copy.deepcopy(body[key]) if key in WRITTEN_FIELDS else value)
           for key, value in old.items() if key not in WRITTEN_FIELDS or key in body}
    new.update({key: copy.deepcopy(body[key]) for key in WRITTEN_FIELDS
                if key in body and key not in new})
    missing = [key for key in REQUIRED_SKILL_KEYS if key not in new]
    if missing:                                  # J0: the required keys after every operation
        raise PatchRefused(EXISTING_CHECK, i, f"{op.skill}: the body lacks the required "
                                              f"key{'s' if len(missing) > 1 else ''} "
                                              f"{', '.join(missing)}")
    found = _skill_not_written(new)
    if found:
        raise PatchRefused(NOT_CANONICAL, i, f"{op.skill}: {found}")
    _hold_rules(w, i, new)                       # C1: J1 to J5 at the replace's place
    nodes = [(node, ch) for node, s, ch in _list_nodes(w.doc) if s == k]
    lists = {node: _get_list(new, ch) or [] for node, ch in nodes}
    restore: Dict[str, List[str]] = {}
    if op.ids is not None:
        given = [n for n, _ in op.ids]
        if len(set(given)) != len(given) or not set(given) <= set(lists):
            raise PatchRefused(MISSING_ADDRESS, i, f"ids name a node twice or a node that is "
                                                   f"not a decision list of {op.skill}")
        named = dict(op.ids)
        seen: set = set()
        for node, _ in nodes:
            ids = list(named.get(node, ()))
            if len(ids) != len(lists[node]):
                raise PatchRefused(MISSING_ADDRESS, i, f"{node}: {len(ids)} ids for "
                                                       f"{len(lists[node])} cases")
            for case, content in zip(ids, lists[node]):
                if case in seen:
                    raise PatchRefused(MISSING_ADDRESS, i, f"{case!r} is named twice")
                seen.add(case)
                stone = w.retired.get(case)
                if stone is None:
                    raise PatchRefused(NOT_RETIRED, i, f"{case!r} is not a retired case")
                if stone.node != node:
                    raise PatchRefused(MISSING_ADDRESS, i, f"{case} is a case of {stone.node}")
                if stone.content != canonical_key(content):
                    raise PatchRefused(MISSING_ADDRESS, i, f"{case} had another content")
            _ids_name_a_retired_list(i, node, ids, w.retired)
            restore[node] = ids
    before = {node: list(w.live[node]) for node, _ in nodes}
    old_addresses = _skill_addresses(old)
    for node, ch in nodes:                       # retire, as a deletion gives it
        cases = _get_list(old, ch) or []
        ids = w.live[node]
        for m, case in enumerate(ids):
            follower = ids[m + 1] if m + 1 < len(ids) else None
            w.retired[case] = Tombstone(case, node, canonical_key(cases[m]), follower, w.eid)
            w.retired_now.append(case)
            w.touch(case)
        w.nodes[node] = i
    made: List[str] = []
    n = 0
    for node, _ in nodes:
        if op.ids is None:
            ids = [f"{w.eid}.{i}.{n + m}" for m in range(len(lists[node]))]
            n += len(ids)
            made += ids
        else:
            ids = restore[node]
            for case in ids:
                del w.retired[case]
                w.restored.append(case)
        for case in ids:
            w.touch(case)
        w.live[node] = ids
    if made:
        w.made[i] = made
    w.doc["domain"]["skills"][k] = new
    w.skills[k] = i
    for address in old_addresses + _skill_addresses(new):
        w.touch(address)
    old_body = {key: old[key] for key in WRITTEN_FIELDS if key in old}
    w.inverse.append(ReplaceSkill(op.skill, canonical_key(old_body),
                                  tuple((node, tuple(ids)) for node, ids in before.items()
                                        if ids)))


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
    """The result of `apply`: a provisional patch, not in the log. `changes_nominal` (S2b)
    says whether the `nominal` digest of the loaded pair moves, `changes_structure` whether the
    `structure` digest of the written document does."""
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
    changes_nominal: bool = False                # S2b: whether the `nominal` digest moves

    def document(self) -> Document:
        return _loads(self.text)


def _final_checks(doc: Document, nodes: Mapping[str, int],
                  places: Mapping[str, Tuple[int, Optional[str]]], interface: Dict[str, Any],
                  stamp: Stamp, origin: bool = False,
                  skills: Optional[Mapping[int, int]] = None
                  ) -> Tuple[DomainIR, ProblemIR, Any]:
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
    # S2b: per touched skill (an operation on a skill or `replace_skill`), its preconditions
    # and every case atom, with the index of the last operation on it
    for k, i in sorted((skills or {}).items()):
        skill = doc["domain"]["skills"][k]
        if not isinstance(skill.get("depends_on"), list):
            continue
        try:
            patterns = [_predicate_from_json(p) for p in skill["depends_on"]]
        except ValueError:
            continue                         # the form rule (step 2) names it
        atoms = [LiftedLiteral(_predicate_from_json(p), True)
                 for key in ("preconditions", "negative_preconditions")
                 for p in skill.get(key) or []]
        lists = [skill.get("outcome_cases") or []]
        lists += list((skill.get("observation_cases") or {}).values())
        atoms += [a for cases in lists for c in cases
                  for a in (atom_from_json(x) for x in c.get("when", []))
                  if isinstance(a, LiftedLiteral)]
        for atom in atoms:
            if not any(covers(p, atom.predicate) for p in patterns):
                raise PatchRefused(UNDECLARED_DEPENDENCY, i,
                                   f"skill {skill['name']} declares its dependencies and "
                                   f"does not cover {atom.predicate.name}"
                                   f"({','.join(atom.predicate.args)})")
    graph = build_graph(domain, problem)     # an error here is the builder's own: not caught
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
        # S2b
        elif f.name == "skill":
            if not _text(value):
                raise PatchRefused(MISSING_ADDRESS, i, f"skill is not a text in {op!r}")
        elif f.name in ("label", "outcome", "name", "note"):
            if not _text(value):
                raise PatchRefused(UNKNOWN_NAME, i, f"{f.name} is not a text in {op!r}")
        elif f.name == "positive":
            if not isinstance(value, bool):
                raise PatchRefused(BAD_ATOM, i, f"positive is not a bool in {op!r}")
        elif f.name in ("literal", "pattern"):
            if not _is_predicate(value):
                raise PatchRefused(BAD_ATOM, i, f"not a literal in {op!r}")
        elif f.name == "effects":
            if not isinstance(value, tuple) or not all(
                    isinstance(e, Effect) and _is_predicate(e.predicate)
                    and isinstance(e.positive, bool) for e in value):
                raise PatchRefused(BAD_ATOM, i, f"not a tuple of effects in {op!r}")
        elif f.name == "prior":
            if not isinstance(value, BetaPrior) or not all(
                    isinstance(x, Fraction) for x in (value.a, value.b)):
                raise PatchRefused(EXISTING_CHECK, i, f"not a Beta prior in {op!r}")
        elif f.name == "hidden_prior":
            if value is not None and (not isinstance(value, tuple) or not all(
                    isinstance(h, HiddenPrior) and _is_predicate(h.literal)
                    and (_text(h.p) or isinstance(h.p, Fraction)) for h in value)):
                raise PatchRefused(BAD_ATOM, i, f"not a tuple of hidden prior entries in "
                                                f"{op!r}")
        elif f.name == "body":
            if not _text(value) or not isinstance(_parsed(value), dict):
                raise PatchRefused(EXISTING_CHECK, i, f"the body is not the JSON text of an "
                                                      f"object in {op!r}")
        elif f.name == "ids":
            if value is not None and (not isinstance(value, tuple) or not all(
                    isinstance(p, tuple) and len(p) == 2 and _text(p[0])
                    and isinstance(p[1], tuple) and all(_text(c) for c in p[1])
                    for p in value)):
                raise PatchRefused(MISSING_ADDRESS, i, f"ids are not pairs of a node and its "
                                                       f"ids in {op!r}")


def _is_predicate(p: Any) -> bool:
    """A `Predicate` with a text name and a tuple of text arguments."""
    return (isinstance(p, Predicate) and isinstance(p.name, PredicateName)
            and _text(p.name.value) and isinstance(p.args, tuple)
            and all(_text(x) for x in p.args))


def _parsed(text: str) -> Any:
    """The JSON value of a text, or None when it is not JSON."""
    try:
        return json.loads(text)
    except ValueError:
        return None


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
    domain, problem, graph = _final_checks(w.doc, w.nodes, w.places, lineage.interface(),
                                           lineage.stamp, skills=w.skills)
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
    created: List[str] = []
    for i in sorted(set(w.created) | set(w.made)):       # a `replace_skill` makes several
        created += [w.created[i]] if i in w.created else w.made[i]
    id_map = IdMap(kept, tuple(created), tuple(w.retired_now), tuple(w.restored))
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
        statuses=tuple(statuses), inactive=tuple(inactive), _next=next_lineage,
        changes_nominal=nominal_digest(domain, problem) != _nominal_of_text(lineage.text))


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
    canonical JSON of its own parse; an element of a list an operation of decision 7 addresses
    (`_SKILL_LISTS`, `_MODEL_LISTS`) that is not the canonical JSON of its own parse."""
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
    for s in doc["domain"]["skills"]:
        for key, form in _SKILL_LISTS:
            for k, element in enumerate(s.get(key) or []):
                found = _written_differs(element, form)
                if found:
                    return f"{s['name']} {key}#{k}: {found}"
    for key, part, form in _MODEL_LISTS:
        for k, element in enumerate(doc[part].get(key) or []):
            found = _written_differs(element, form)
            if found:
                return f"{part} {key}#{k}: {found}"
    return ""


def _effect_form(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict) or set(data) != {"predicate", "positive"} \
            or not isinstance(data["positive"], bool):
        raise ValueError(f"bad effect {data!r}")
    return {"predicate": _predicate_from_json(data["predicate"]).canonical(),
            "positive": data["positive"]}


def _outcome_form(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict) or set(data) != {"label", "effects"} \
            or not isinstance(data["effects"], list):
        raise ValueError(f"bad outcome {data!r}")
    return {"label": data["label"], "effects": [_effect_form(e) for e in data["effects"]]}


def _probability_form(p: Any) -> Any:
    found = distribution_from_json({"bernoulli": {"p": p, "then": "a", "else": "b"}})
    assert isinstance(found, Bernoulli)
    return found.p


def _parameter_form(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict) or not {"name", "prior"} <= set(data) \
            <= {"name", "prior", "value", "note"} or not isinstance(data["prior"], dict) \
            or set(data["prior"]) != {"beta"} or not isinstance(data["prior"]["beta"], list) \
            or len(data["prior"]["beta"]) != 2:
        raise ValueError(f"bad parameter {data!r}")
    a, b = data["prior"]["beta"]
    value = data.get("value")
    return _ir(lambda: ParameterDecl(  # type: ignore[no-any-return]
        data["name"], BetaPrior(Fraction(a), Fraction(b)),
        None if value is None else Fraction(value), data.get("note", "")).canonical())


def _hidden_prior_form(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict) or set(data) != {"literal", "p"}:
        raise ValueError(f"bad hidden prior {data!r}")
    return _ir(lambda: HiddenPrior(  # type: ignore[no-any-return]
        _predicate_from_json(data["literal"]), _probability_form(data["p"])).canonical())


def _predicate_form(data: Any) -> Dict[str, Any]:
    return _predicate_from_json(data).canonical()


#: The lists of a skill an operation of decision 7 addresses or compares, with the canonical
#: JSON of an element's parse (Amendment 6; ADR T12 S2b, Addendum 2).
_SKILL_LISTS: Tuple[Tuple[str, Any], ...] = (
    ("preconditions", _predicate_form), ("negative_preconditions", _predicate_form),
    ("effects", _effect_form), ("outcomes", _outcome_form), ("depends_on", _predicate_form))
#: The lists of the model: (key, part of the document, form).
_MODEL_LISTS: Tuple[Tuple[str, str, Any], ...] = (
    ("parameters", "domain", _parameter_form), ("hidden_prior", "problem", _hidden_prior_form))


def _written_differs(element: Any, form: Any) -> str:
    """'' when `element` is the canonical JSON of its own parse, else what differs."""
    try:
        if form(element) != element:
            return "not written in canonical form"
    except ValueError as e:
        return str(e)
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
        raise PatchRefused(EXISTING_CHECK, None,
                           "not a document: a value a written document does not hold (a key "
                           "that is not a text, a tuple, a text that does not encode in "
                           "UTF-8, a container that holds itself)")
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
    for s in loaded[0].skills:               # the one name the graph refuses that the IR loads;
        name = str(s.name)                   # no operation reaches it (a skill is not renamed)
        if name in RESERVED_SCOPES:
            raise PatchRefused(EXISTING_CHECK, None,
                               f"skill {name}: the scope name {name!r} is reserved")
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


def equivalent_on_instance(lineage: Lineage, grounding: Any,
                           states: Iterable[Any]) -> Tuple[Tuple[str, str], ...]:
    """Decision 5, the last row of the table of events: the pairs of live cases of one node that
    are written differently and are equal in meaning on the instance (`grounding`, a
    `pomdp.ground.Grounding` of the lineage's document, and `states`), as
    `pomdp.graph.equivalent_cases` finds them, given as case ids, the earlier case first, in
    node order and then list order. Two cases with equal content are `duplicate_of`'s and are
    not here. The graph is built from the lineage's document (`accept` with the lineage's
    stamp); the lineage is read and not changed."""
    states = tuple(states)
    doc = lineage.document()
    graph = build_graph(*accept(doc, lineage.stamp))
    out: List[Tuple[str, str]] = []
    for node, _, _ in _list_nodes(doc):
        ids = lineage.ids(node)
        out += [(ids[i], ids[j]) for i, j in equivalent_cases(graph, grounding, node, states)]
    return tuple(out)


# ── the decomposer of `replace_skill` (decision 7; reported, not gated; S4) ───────────────────
NOT_A_REPLACE = "not_a_replace"        # the operation is not a `ReplaceSkill`
HAS_IDS = "has_ids"                    # a `ReplaceSkill` with `ids` (an inverse), not decomposed
REPLACE_REFUSED = "replace_refused"    # `apply` refuses the `replace_skill` itself
OUTCOME_ORDER = "outcome_order"        # the outcomes both bodies declare stand in another order
EMPTY_KEY = "empty_key"                # an empty list (or object) on one side, no key on the other
SEQUENCE_REFUSED = "sequence_refused"  # `apply` refuses the built sequence
OTHER_BYTES = "other_bytes"            # the built sequence gives other bytes
#: The first word of every `ValueError` `decompose` raises.
DECOMPOSE_REASONS = (NOT_A_REPLACE, HAS_IDS, REPLACE_REFUSED, OUTCOME_ORDER, EMPTY_KEY,
                     SEQUENCE_REFUSED, OTHER_BYTES)


def _common(old: Sequence[Any], new: Sequence[Any]) -> List[Tuple[int, int]]:
    """A longest common subsequence of two lists of JSON values (compared by canonical JSON), as
    pairs of indices; among equal lengths, the one the backtrack from the end finds first."""
    a, b = [canonical_key(x) for x in old], [canonical_key(x) for x in new]
    size = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            size[i][j] = (size[i + 1][j + 1] + 1 if a[i] == b[j]
                          else max(size[i + 1][j], size[i][j + 1]))
    pairs, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif size[i + 1][j] >= size[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _edit(old: Sequence[Any], new: Sequence[Any]) -> Tuple[List[int], List[int]]:
    """The indices of `old` to remove and of `new` to add (in increasing order) so that the
    common subsequence `_common` is kept."""
    pairs = _common(old, new)
    kept_old, kept_new = {i for i, _ in pairs}, {j for _, j in pairs}
    return ([i for i in range(len(old)) if i not in kept_old],
            [j for j in range(len(new)) if j not in kept_new])


def _one_atom(old: Sequence[Any], new: Sequence[Any]) -> Optional[Tuple[str, int]]:
    """(`narrow`, p) when `new` is `old` with one atom, not already in `old`, inserted at p;
    (`widen`, p) when `new` is `old` without its atom at p, which `old` holds once; else None."""
    keys_old, keys_new = [canonical_key(x) for x in old], [canonical_key(x) for x in new]
    if len(keys_new) == len(keys_old) + 1:
        for p in range(len(keys_new)):
            if keys_new[:p] + keys_new[p + 1:] == keys_old and keys_new[p] not in keys_old:
                return ("narrow", p)
    if len(keys_old) == len(keys_new) + 1:
        for p in range(len(keys_old)):
            if keys_old[:p] + keys_old[p + 1:] == keys_new and keys_old.count(keys_old[p]) == 1:
                return ("widen", p)
    return None


def _list_steps(node: str, ids: Sequence[str], old: Sequence[Any], new: Sequence[Any],
                drop: Tuple[str, ...]) -> List[Operation]:
    """The operations that take one decision list from `old` (its cases, with `ids`) to `new`:
    the matching, then per matched case its change, then the removals (`drop` on the one that
    empties the list), the moves and the additions."""
    match: Dict[int, int] = {}                   # new index -> old index
    free = list(range(len(old)))

    def take(j: int, fits: Any) -> None:
        for i in free:
            if fits(old[i], new[j]):
                match[j] = i
                free.remove(i)
                return
    for fits in (lambda o, n: canonical_key(o) == canonical_key(n),
                 lambda o, n: canonical_key(o["when"]) == canonical_key(n["when"]),
                 lambda o, n: canonical_key(o["distribution"]) == canonical_key(n["distribution"])
                 and _one_atom(o["when"], n["when"]) is not None):
        for j in range(len(new)):
            if j not in match:
                take(j, fits)
    ops: List[Operation] = []
    for j in sorted(match):
        o, n, case = old[match[j]], new[j], ids[match[j]]
        if canonical_key(o["distribution"]) != canonical_key(n["distribution"]):
            ops.append(SetDistribution(node, case, distribution_from_json(n["distribution"])))
        change = _one_atom(o["when"], n["when"])
        if change is not None and change[0] == "narrow":
            ops.append(NarrowCase(node, case, atom_from_json(n["when"][change[1]]), change[1]))
        elif change is not None:
            ops.append(WidenCase(node, case, atom_from_json(o["when"][change[1]])))
    gone = [i for i in range(len(old)) if i not in match.values()]
    for m, i in enumerate(gone):
        last = m == len(gone) - 1 and not match
        ops.append(RemoveCase(node, ids[i], drop if last else ()))
    current = [ids[i] for i in sorted(match.values())]
    for t, j in enumerate(sorted(match)):
        case = ids[match[j]]
        if current.index(case) != t:
            ops.append(MoveCase(node, case, t))
            current.remove(case)
            current.insert(t, case)
    for j in range(len(new)):
        if j not in match:
            ops.append(AddCase(node, tuple(atom_from_json(a) for a in new[j]["when"]),
                               distribution_from_json(new[j]["distribution"]), j))
    return ops


def _empty_keys(old: Mapping[str, Any], new: Mapping[str, Any]) -> List[str]:
    """The optional keys that are empty on one side and absent on the other: no operation
    writes or drops an empty key without an element."""
    pairs = [(k, old.get(k), new.get(k)) for k in ("negative_preconditions", "effects",
                                                   "outcomes", "outcome_cases",
                                                   "observation_cases")]
    obs_old, obs_new = old.get("observation_cases") or {}, new.get("observation_cases") or {}
    pairs += [(f"observation_cases.{ch}", obs_old.get(ch), obs_new.get(ch))
              for ch in sorted(set(obs_old) | set(obs_new))]
    return [k for k, a, b in pairs
            if (a is not None and not a and b is None) or (a is None and b is not None and not b)]


def _decomposition(doc: Mapping[str, Any], lineage: Lineage, old: Mapping[str, Any],
                   new: Mapping[str, Any]) -> Tuple[Operation, ...]:
    name = old["name"]
    empty = _empty_keys(old, new)
    if empty:
        raise ValueError(f"{EMPTY_KEY}: {name}: {', '.join(empty)}")
    old_labels = [o["label"] for o in old.get("outcomes") or []]
    new_outcomes = {o["label"]: o for o in new.get("outcomes") or []}
    new_labels = list(new_outcomes)
    if [x for x in old_labels if x in new_outcomes] != [x for x in new_labels if x in old_labels]:
        raise ValueError(f"{OUTCOME_ORDER}: {name}: {old_labels} and {new_labels}")
    ops: List[Operation] = []

    def literal(p: Any) -> Predicate:
        return _predicate_from_json(p)

    def effect_steps(group: str, old_list: Sequence[Any], new_list: Sequence[Any],
                     removals: bool, additions: bool, drop: Tuple[str, ...]) -> None:
        gone, come = _edit(old_list, new_list)
        if removals:
            for m, i in enumerate(gone):
                e = old_list[i]
                last = m == len(gone) - 1 and len(gone) == len(old_list)
                ops.append(RemoveEffect(name, group, e["positive"], literal(e["predicate"]),
                                        drop if last else ()))
        if additions:
            for j in come:
                e = new_list[j]
                ops.append(AddEffect(name, group, e["positive"], literal(e["predicate"]), j))
    # 0. removals from the plain effect list, while the skill's nominal label addresses it
    plain_old, plain_new = old.get("effects") or [], new.get("effects") or []
    effect_steps(old["outcome_label"], plain_old, plain_new, True, False,
                 ("effects",) if "effects" not in new else ())
    # 1. the outcomes to add, each at its place among the outcomes the list holds
    order = [x for x in new_labels if x not in old_labels]
    if not old_labels and old["outcome_label"] in order:   # J4: the first is the nominal one
        order.remove(old["outcome_label"])
        order.insert(0, old["outcome_label"])
    current = list(old_labels)
    for label in order:
        before = [m for m, x in enumerate(current)
                  if x in new_outcomes and new_labels.index(x) < new_labels.index(label)]
        at = before[-1] + 1 if before else 0
        ops.append(AddOutcome(name, label, tuple(_effect_from_json(e) for e in
                                                 new_outcomes[label]["effects"]), at))
        current.insert(at, label)
    # 2. the nominal label
    if new["outcome_label"] != old["outcome_label"]:
        ops.append(SetNominalOutcome(name, new["outcome_label"]))
    # 3. the decision lists, node by node (the outcome node, then the channels in order)
    obs_old, obs_new = old.get("observation_cases") or {}, new.get("observation_cases") or {}
    left = {ch for ch, cases in obs_old.items() if cases}
    for node, _, channel in [n for n in _list_nodes(doc) if n[0].split("/")[0] == name]:
        if channel is None:
            old_cases, new_cases = old.get("outcome_cases") or [], new.get("outcome_cases") or []
            drop: Tuple[str, ...] = () if "outcome_cases" in new else ("outcome_cases",)
        else:
            old_cases, new_cases = obs_old.get(channel) or [], obs_new.get(channel) or []
            drop = ()
            if old_cases and not new_cases and channel not in obs_new:
                left.discard(channel)
                drop = (f"observation_cases.{channel}",)
                if not left and "observation_cases" not in new:
                    drop += ("observation_cases",)
        ops += _list_steps(node, lineage.ids(node), old_cases, new_cases, drop)
    # 4. the outcomes to remove, the nominal one last
    gone = [x for x in old_labels if x not in new_outcomes]
    gone.sort(key=lambda x: x == new["outcome_label"])
    for m, label in enumerate(gone):
        last = m == len(gone) - 1 and not new_labels and "outcomes" not in new
        ops.append(RemoveOutcome(name, label, ("outcomes",) if last else ()))
    # 5. the effects of every outcome both declare, then additions to the plain list
    old_outcomes = {o["label"]: o for o in old.get("outcomes") or []}
    for label in new_labels:
        if label in old_outcomes:
            effect_steps(label, old_outcomes[label]["effects"], new_outcomes[label]["effects"],
                         True, True, ())
    effect_steps(new["outcome_label"], plain_old, plain_new, False, True, ())
    # 6. the preconditions, then the negative preconditions
    for key, positive in (("preconditions", True), ("negative_preconditions", False)):
        old_list, new_list = old.get(key) or [], new.get(key) or []
        gone_at, come = _edit(old_list, new_list)
        for m, i in enumerate(gone_at):
            last = (m == len(gone_at) - 1 and len(gone_at) == len(old_list) and not positive
                    and key not in new)
            ops.append(RemovePrecondition(name, positive, literal(old_list[i]),
                                          (key,) if last else ()))
        for j in come:
            ops.append(AddPrecondition(name, positive, literal(new_list[j]), j))
    return tuple(ops)


def decompose(lineage: Lineage, operation: Operation) -> Tuple[Operation, ...]:
    """A `replace_skill` without `ids` that `apply` accepts on `lineage`, rewritten as a sequence
    of the other operations by one fixed rule (decision 7; reported, not gated): `apply(lineage,
    result)` is accepted and gives the same bytes as `apply(lineage, (operation,))`. The
    sequence is applied and its bytes compared before it is returned; a skill whose body is
    unchanged gives the empty tuple. It is one rule and not a search, so the share of the
    `replace_skill` operations it rewrites is a lower bound of those a sequence exists for.

    The rule compares the skill as it stands (`old`) with the skill the replace writes (`new`),
    part by part, and writes in this order:

    0. the removals from the plain effect list, addressed by the old nominal label (the list is
       addressable only while the skill declares no outcome);
    1. the outcomes `new` declares and `old` does not, each `add_outcome` with its effects, in
       the order of `new` (when `old` declares none, its nominal label first: rule J4), each at
       the place after the last outcome the list holds that comes before it in `new`;
    2. `set_nominal_outcome` when the nominal label differs;
    3. per decision-list node of the skill (the outcome node, then the channels in declaration
       order), the cases matched in three passes, each new case in order taking the first old
       case left that has (a) equal content, (b) equal atoms, or (c) an equal distribution and
       atoms that differ by one atom (one inserted that the case does not hold, or one removed
       that it holds once); then per matched case `set_distribution` when the distribution
       differs and `narrow_case` (at the atom's place) or `widen_case` for the atom; then
       `remove_case` of every old case not matched; then `move_case` of the matched cases into
       the order of `new`; then `add_case` of every new case not matched, at its place. The
       matched cases keep their ids;
    4. the outcomes `old` declares and `new` does not, in the order of `old`, the one that is
       then the nominal label last;
    5. per outcome both declare, the effects: a longest common subsequence of the two lists is
       kept, the others removed (in order) and added (at their places); then the additions to
       the plain effect list, addressed by the new nominal label;
    6. the preconditions, then the negative preconditions, the same way.

    A key the new body does not hold is dropped with the removal that empties it. `depends_on`
    is not a written field, so a body cannot change it and no step is needed. If the sequence
    is refused, no other order is tried.

    Raises `ValueError` whose first word is one of `DECOMPOSE_REASONS`: `not_a_replace`,
    `has_ids`, `replace_refused` (with the typed reason), `outcome_order` (the outcomes both
    declare stand in another order: no operation moves an outcome), `empty_key` (an empty list
    or object on one side where the other has no key: no operation writes or drops one without
    an element), `sequence_refused` (with the typed reason and the index), `other_bytes`."""
    if not isinstance(operation, ReplaceSkill):
        raise ValueError(f"{NOT_A_REPLACE}: {type(operation).__name__}")
    if operation.ids is not None:
        raise ValueError(f"{HAS_IDS}: a replace_skill with ids is not decomposed")
    try:
        target = apply(lineage, (operation,))
    except PatchRefused as refused:
        raise ValueError(f"{REPLACE_REFUSED} {refused.reason}: {refused.message}") from None
    doc = lineage.document()
    names = [s["name"] for s in doc["domain"]["skills"]]
    k = names.index(operation.skill)
    ops = _decomposition(doc, lineage, doc["domain"]["skills"][k],
                         target.document()["domain"]["skills"][k])
    try:
        found = apply(lineage, ops)
    except PatchRefused as refused:
        raise ValueError(f"{SEQUENCE_REFUSED} {refused.reason} (operation {refused.index}): "
                         f"{refused.message}") from None
    if found.text != target.text:
        raise ValueError(f"{OTHER_BYTES}: the sequence of {len(ops)} operations gives other "
                         f"bytes")
    return ops


# ── the adapter to `shared.versioning.ModelPatch` (decision 8, last bullet) ──────────────────
def _target_of(op: Operation, skill_of_node: Mapping[str, str]) -> str:
    if isinstance(op, (AddParameter, RemoveParameter)):
        return f"parameter:{op.name}"
    if isinstance(op, SetHiddenPrior):
        return "hidden_prior"
    if isinstance(op, LIST_OPERATIONS):
        return f"skill:{skill_of_node[op.node]}"
    return f"skill:{op.skill}"                   # type: ignore[union-attr]


def model_patch_record(lineage: Lineage, entry: str) -> ModelPatch:
    """The `shared.versioning.ModelPatch` record of the committed entry `entry` of the
    lineage's log (decision 8, last bullet; the class is not changed). With `k` the position of
    the entry in `lineage.entries` and `r`, `label` the revision and label of the lineage's own
    stamp: `from_version` is `ModelVersion(r + k, label)`, `to_version` `ModelVersion(r + k + 1,
    label)`, so the versions rise by one per committed entry, an inverse and an empty patch
    included; refits are not entries and are not counted. `target`: per operation, in order of
    first appearance and each once, `skill:<name>` (an operation on a skill or on one of its
    decision lists, `replace_skill` included), `parameter:<name>`, or `hidden_prior`, joined by
    "; "; `model` for an entry with no operation. `rationale`: the stamp's evidence when not
    empty, else its source. `applied` is True. `tags`: `entry:<id>`, `source:<source>`,
    `version:<stamp version>`, then `op:<name>` per operation in order. An id that is not a
    committed entry of this lineage raises `ValueError`. Reads the lineage, changes nothing."""
    if not isinstance(lineage, Lineage):
        raise TypeError(f"model_patch_record takes a Lineage, not {type(lineage).__name__}")
    found = [k for k, e in enumerate(lineage.entries) if e.id == entry]
    if not found:
        raise ValueError(f"{entry!r} is not a committed entry of this lineage")
    k = found[0]
    e = lineage.entries[k]
    doc = lineage.document()
    skill_of_node = {node: doc["domain"]["skills"][i]["name"] for node, i, _ in _list_nodes(doc)}
    targets: List[str] = []
    for op in e.operations:
        t = _target_of(op, skill_of_node)
        if t not in targets:
            targets.append(t)
    r, label = lineage.stamp.version.revision, lineage.stamp.version.label
    return ModelPatch(
        target="; ".join(targets) if targets else "model",
        rationale=e.stamp.evidence if e.stamp.evidence else e.stamp.source,
        from_version=ModelVersion(r + k, label), to_version=ModelVersion(r + k + 1, label),
        applied=True,
        tags=(f"entry:{e.id}", f"source:{e.stamp.source}", f"version:{e.stamp.version}")
        + tuple(f"op:{op.NAME}" for op in e.operations))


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
    if not all(_text(data[k]) for k in ("version", "source", "status", "evidence")):
        raise PatchRefused(LOG_MISMATCH, None, f"{what}: a field that is not a text")
    if data["status"] not in statuses:
        raise PatchRefused(LOG_MISMATCH, None, f"{what}: status {data['status']!r} is not one "
                                               f"of {list(statuses)}")
    if not isinstance(data["validation"], list) or not all(
            isinstance(v, list) and len(v) == 2 and all(_text(x) for x in v)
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
    "operations_from_t10", "T10_FORMS", "REQUIRED_LISTS", "REQUIRED_SKILL_KEYS",
    "AddCase", "Applied", "CANONICAL_ONLY", "COMMITTED", "Entry", "IdMap", "LOAD_STAMP",
    "LOG_FORMAT", "Lineage", "MergeCases", "MoveCase", "NarrowCase", "OPERATIONS", "Operation",
    "PROVISIONAL", "PatchRefused", "PatchStamp", "REASONS", "ROLLED_BACK", "Refit",
    "RemoveCase", "RestoreCase", "STATUSES", "SetDistribution", "SizeChange", "SplitCase", "Tombstone", "WidenCase",
    "AddEffect", "AddOutcome", "AddParameter", "AddPrecondition", "DeclareDependency",
    "FIXED_SKILL_FIELDS", "HIDDEN_PRIOR_ADDRESS", "LIST_OPERATIONS", "MODEL_OPERATIONS",
    "RemoveEffect", "RemoveOutcome", "RemoveParameter", "RemovePrecondition", "ReplaceSkill",
    "SKILL_OPERATIONS", "SetHiddenPrior", "SetNominalOutcome", "UndeclareDependency",
    "WRITTEN_FIELDS", "element_address", "nominal_digest",
    "apply", "atom_from_json", "case_at", "case_digest", "commit", "distribution_from_json",
    "duplicate_of", "entry_id", "free_parameters", "lineage_from_json", "lineage_to_json",
    "equivalent_on_instance", "model_patch_record", "decompose", "DECOMPOSE_REASONS",
    "open_lineage", "operation_from_json", "operation_to_json", "record_refit", "site_of",
    "structure_digest", "written_document", "written_size",
]
