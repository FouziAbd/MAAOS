"""The proposals of a language model to the structure learner, and the search over them and the
statistical ones (thesis phase T14; ADR `docs/decisions/T14_HYBRID_PROPOSALS.md`, decisions 1 to 4).

    shown_model(lineage)        the current model as the LLM reads it, an alias on every case
    read_answer(text, lineage)  an answer as a `Reading`: each alternative patch as T12 operations
                                with the document they give, or a typed `Refusal`; never raises
    flagged(lineage, evidence)  T10's evidence against the current model (None: quiet)
    proposal_request(...)       the request of a round
    needs_revision(reading), revise_request(...)
                                the one further request after an answer with nothing valid
    EarlierRound, earlier_round, history_text
                                what a request says of the earlier rounds of its run
    Bench(document, evidence)   what the runs from one start model on one evidence set share
    search(bench, name, rule=..., statistical=..., writer=..., sample=...)
                                a run (`HybridRun`): sweep by sweep the statistical candidates, the
                                alternatives of an answer or both, and one of them applied by a rule
    choose(current, pool, factor, rule)
                                the two order rules, a pure function of the scores
    NoAnswer                    raised by a writer that has no answer: the run ends, incomplete

Aliases. A case is shown as `<node>#<position>`, its position in the list as it stands now. After
a patch that text can equal the lineage id of another case, so an alias is only ever looked up
among the shown cases of its node, and what `pomdp.patch` gets is the id found there. `new:<k>`
is T12's own reference to the case that operation k of the same patch made.

One form for one model (decision 2 and Amendment 1). A patch is applied as the LLM wrote it, so
that a refusal speaks of its names, and then in the form the statistical proposer gives the same
change: a new parameter is called `learned_<n>`, and its first use names the two labels in
declaration order (the prior Beta(1, 1) is symmetric, so theta -> 1 - theta is the same family);
what is added goes to the end of its list; and a parameter the patch leaves without a use is
removed by the last operations. A `new:<k>` counts operations, so it is renumbered with them.

No request says how a patch is judged. A patch is scored only under the two order rules: a run
under `FIRST_VALID` builds no score. Nothing here reads a clock or T13's evidence report, and no
result depends on the order of a set or on what a bench has remembered. Standard library, `shared`
and `pomdp` only.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    FrozenSet,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    Type,
)

from shared.skill_ir import (
    Atom,
    Bernoulli,
    Distribution,
    DomainIR,
    ParameterDecl,
    ParameterEquals,
    ProblemIR,
)
from shared.versioning import ModelVersion

from pomdp.candidates import (
    NEW_PRIOR,
    Candidate,
    PreconditionElement,
    candidates,
    decision_lists,
    new_parameter,
    written_elements,
)
from pomdp.fit import fit_parameters
from pomdp.generation import (
    FEEDBACK_LIMIT,
    accept,
    canonical_key,
    extract,
    interface_of,
    render,
)
from pomdp.graph import node_id
from pomdp.patch import (
    REASONS,
    AddEffect,
    AddParameter,
    Applied,
    Lineage,
    MergeCases,
    NarrowCase,
    Operation,
    PatchRefused,
    PatchStamp,
    RemoveCase,
    RemoveEffect,
    RemoveParameter,
    RemovePrecondition,
    SetDistribution,
    SplitCase,
    WidenCase,
    apply,
    commit,
    open_lineage,
    operation_from_json,
    operation_to_json,
)
from pomdp.repair import (
    TYPED,
    AnyRepairRequest,
    RepairRequest,
    RepairReviseRequest,
    RepairWriter,
    evidence_for,
    fit_report_text,
    render_evidence,
    repair_prompt_hash,
)
from pomdp.repair import Evidence as Findings
from pomdp.score import (
    FACTORS,
    Evidence,
    GrammarRefused,
    InterfaceMismatch,
    Score,
    Scorer,
    better,
    evidence_equivalent,
    score_document,
    start_model,
    weight_order,
)

#: The most alternative patches of an answer and operations of a patch as written (decision 2).
MAX_ALTERNATIVES = 3
MAX_OPERATIONS = 6
#: The operations a proposal may use: those of ADR T13, decision 4.
FAMILIES: Tuple[Type[Any], ...] = (
    SplitCase, NarrowCase, WidenCase, SetDistribution, RemoveCase, MergeCases, AddEffect,
    RemoveEffect, RemovePrecondition, AddParameter, RemoveParameter)
_BY_NAME: Dict[str, Type[Any]] = {cls.NAME: cls for cls in FAMILIES}
#: The fields an answer may leave out, as T12's JSON writes their default.
DEFAULTS: Mapping[str, Any] = {"at": None, "drop_keys": [], "note": "",
                               "prior": NEW_PRIOR.canonical()}

# ── refusals ────────────────────────────────────────────────────────────────────────────────
NO_OBJECT = "no_object"                          # no JSON object can be read from the text
SHAPE = "shape"                                  # not a list of lists of objects
TOO_MANY_ALTERNATIVES = "too_many_alternatives"
OPERATION_COUNT = "operation_count"              # no operation, or too many
FAMILY = "family"                                # not one of the eleven operations
FORM = "form"                                    # does not read as a T12 operation
PRIOR = "prior"                                  # a prior other than Beta(1, 1)
NOTE = "note"                                    # a note on a parameter
ALIAS = "alias"                                  # neither a shown case of the node nor `new:<k>`
APPLY = "apply:"                                 # before the reason `pomdp.patch.apply` gives
APPLY_ERROR = APPLY + "undocumented"             # `apply` raised something else
NORMAL_FORM = "normal_form"                      # accepted as written, refused in the one form
GRAMMAR = "grammar"                              # a document outside ADR T13's grammar
INTERFACE = "interface"                          # a document of another interface
NO_CHANGE = "no_change"                          # the current document
REPEATED = "repeated"                            # the document of an earlier alternative
REFUSALS: Tuple[str, ...] = (
    NO_OBJECT, SHAPE, TOO_MANY_ALTERNATIVES, OPERATION_COUNT, FAMILY, FORM, PRIOR, NOTE, ALIAS,
    *(APPLY + reason for reason in REASONS), APPLY_ERROR, NORMAL_FORM, GRAMMAR, INTERFACE,
    NO_CHANGE, REPEATED)

#: The longest text a refusal takes over from an answer, and from a module's message.
QUOTE_LIMIT, MESSAGE_LIMIT = 80, 600


@dataclass(frozen=True)
class Refusal:
    """Why an answer or an alternative is refused: a kind of `REFUSALS`, the operation it is
    about (None: the whole) and a message in the names the LLM uses."""
    kind: str
    operation: Optional[int]
    message: str

    def __post_init__(self) -> None:
        if self.kind not in REFUSALS:
            raise ValueError(f"unknown refusal kind {self.kind!r}")


@dataclass(frozen=True)
class Alternative:
    """An alternative patch of an answer: its position; its operations with the lineage's ids and
    in the one form (empty when it is refused before that); the canonical text of the document it
    gives, or the refusal."""
    position: int
    operations: Tuple[Operation, ...]
    document: Optional[str]
    refusal: Optional[Refusal]

    @property
    def key(self) -> str:
        """The canonical JSON of the operations, as `pomdp.candidates.Candidate.key`."""
        return canonical_key([operation_to_json(op) for op in self.operations])


@dataclass(frozen=True)
class Reading:
    """What an answer says. `refusal` is about the answer as a whole, which then has no
    alternatives; `no_repair` is the answer `"patches": []`."""
    diagnosis: Tuple[str, ...] = ()
    refusal: Optional[Refusal] = None
    no_repair: bool = False
    alternatives: Tuple[Alternative, ...] = ()

    @property
    def valid(self) -> Tuple[Alternative, ...]:
        return tuple(a for a in self.alternatives if a.refusal is None)


class _Refused(Exception):
    def __init__(self, kind: str, operation: Optional[int], message: str) -> None:
        super().__init__(message)
        self.refusal = Refusal(kind, operation, message)


def _refuse(kind: str, operation: Optional[int], message: str) -> NoReturn:
    raise _Refused(kind, operation, message)


def _quoted(value: Any) -> str:
    """A JSON value of an answer in a message: a text in quotes, cut and in ASCII; of any other
    value only its type (it may be nested deeper than Python prints)."""
    if isinstance(value, str):
        return canonical_key(value[:QUOTE_LIMIT]).encode("ascii", "backslashreplace").decode()
    return "null" if value is None else f"a value of type {type(value).__name__}"


def _encodable(text: str) -> str:
    """The text with a lone surrogate, which a JSON text can hold and UTF-8 cannot, written as its
    escape: what a request or a record takes over from an answer is hashed and stored."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _cut(message: str) -> str:
    message = _encodable(message)
    return message if len(message) <= MESSAGE_LIMIT else message[:MESSAGE_LIMIT] + " ..."


# ── the current model as shown ──────────────────────────────────────────────────────────────
def alias(node: str, position: int) -> str:
    """The name a request gives a case: its node and its position in the current list."""
    return f"{node}#{position}"


#: The order in which the shown model writes the keys of every object: a case, an atom and a
#: distribution; the names of a declaration; the domain and the problem as `interface_of` writes
#: them; a skill. A key that is not here (a channel's name, a skill's) comes after, by its text.
KEY_ORDER: Tuple[str, ...] = (
    "case", "when", "distribution", "literal", "predicate", "positive", "p", "then", "else",
    "label", "name", "args", "source", "model_version", "provenance", "type", "types",
    "constants", "parameters", "prior", "observation_channels", "predicates", "param_types",
    "fluent", "observable", "domain", "problem", "objects", "init", "hidden_prior", "step",
    "goal", "rewards", "skills", "discount", "parameter_types", "preconditions",
    "negative_preconditions", "effects", "outcome_label", "outcomes", "outcome_cases",
    "observation_cases")
_PLACE = {key: k for k, key in enumerate(KEY_ORDER)}


def _in_reading_order(value: Any) -> Any:
    if isinstance(value, dict):
        keys = sorted(value, key=lambda k: (_PLACE.get(k, len(_PLACE)), k))
        return {k: _in_reading_order(value[k]) for k in keys}
    return [_in_reading_order(v) for v in value] if isinstance(value, list) else value


def _used(domain: DomainIR, problem: ProblemIR) -> FrozenSet[str]:
    """The parameters that a case of a decision list or an entry of the hidden prior names."""
    named = [d.p for x in decision_lists(domain) for _, d in x.cases if isinstance(d, Bernoulli)]
    named += [h.p for h in problem.hidden_prior]
    return frozenset(p for p in named if isinstance(p, str))


class _Shown:
    """The model an answer is about: the parameters it uses, and per written decision list its
    labels and, by alias, the lineage ids of its cases."""

    def __init__(self, lineage: Lineage) -> None:
        self.lineage = lineage
        document = lineage.document()
        self.domain, problem = accept(document, lineage.stamp)
        self.used = _used(self.domain, problem)
        self.declares = "parameters" in document["domain"]     # the key may be left out
        lists = decision_lists(self.domain)
        self.labels = {x.node: x.labels for x in lists}
        self.cases = {x.node: {alias(x.node, k): case
                               for k, case in enumerate(lineage.ids(x.node))} for x in lists}

    def in_aliases(self, message: str) -> str:
        """A message of `pomdp.patch` with the lineage ids replaced, all at once: a shown case by
        its alias, a case the patch made (`<entry id>.<k>`) by `new:<k>`."""
        names = {case: a for cases in self.cases.values() for a, case in cases.items()}
        pattern = "|".join([re.escape(case) + "(?![0-9])"
                            for case in sorted(names, key=len, reverse=True)]
                           + [r"[0-9a-f]{64}\.([0-9]+)"])
        return re.sub(pattern, lambda m: names.get(m.group()) or f"new:{m.group(1)}", message)


def shown_model(lineage: Lineage) -> str:
    """The lineage's document with its alias on each case, under `case`, and the keys in
    `KEY_ORDER`."""
    document = lineage.document()

    def named(node: str, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{**case, "case": alias(node, k)} for k, case in enumerate(cases)]
    for skill in document["domain"]["skills"]:
        if skill.get("outcome_cases"):
            skill["outcome_cases"] = named(node_id(skill["name"], "outcome"),
                                           skill["outcome_cases"])
        observed = skill.get("observation_cases") or {}
        for channel, cases in observed.items():
            observed[channel] = named(node_id(skill["name"], "observation", channel), cases)
    return render(_in_reading_order(document))


# ── an answer ───────────────────────────────────────────────────────────────────────────────
_LOCAL = re.compile(r"new:(0|[1-9][0-9]*)")
#: Where T12 reads a text as a number, and the exponents it must not be given: the exact value of
#: "1e999999999" takes minutes and gigabytes.
_NUMBERS: Tuple[Tuple[Any, ...], ...] = (("prior", "beta", 0), ("prior", "beta", 1),
                                         ("distribution", "bernoulli", "p", "value"))
_LARGE_EXPONENT = re.compile(r"[eE][-+]?[\d_]{4,}")


def _has_large_exponent(data: Any, path: Sequence[Any]) -> bool:
    try:
        for step in path:
            data = data[step]
    except (KeyError, IndexError, TypeError):
        return False                             # another shape: T12 refuses it unread
    return isinstance(data, str) and _LARGE_EXPONENT.search(data) is not None


def _read_form(i: int, data: Mapping[str, Any]) -> Operation:
    """The T12 operation of an object of a known family, the default fields filled in."""
    fields = [f.name for f in dataclasses.fields(_BY_NAME[data["op"]])]
    full = {**{k: v for k, v in DEFAULTS.items() if k in fields}, **data}
    missing = [k for k in fields if k not in full]
    unknown = [k for k in full if k != "op" and k not in fields]
    if missing or unknown:
        parts = [f"the field {_quoted(k)} is missing" for k in missing]
        parts += [f"it has no field {_quoted(k)}" for k in unknown]
        _refuse(FORM, i, _cut(f"{data['op']}: {'; '.join(parts)}"))
    if any(_has_large_exponent(full, path) for path in _NUMBERS):
        _refuse(FORM, i, f"{data['op']}: a number with a large exponent")
    try:
        operation = operation_from_json(full)
    except ValueError as e:
        _refuse(FORM, i, _cut(str(e)))
    if isinstance(operation, AddParameter):
        if operation.prior != NEW_PRIOR:
            _refuse(PRIOR, i, 'the prior of a new parameter is {"beta": ["1", "1"]}; leave "prior" '
                              'out')
        if operation.note:
            _refuse(NOTE, i, 'a parameter takes no note; leave "note" out')
    return operation


def _resolved(i: int, operation: Operation, shown: _Shown) -> Operation:
    """The operation with the lineage id for every alias."""
    if not isinstance(operation, (SplitCase, NarrowCase, WidenCase, SetDistribution, RemoveCase,
                                  MergeCases)):
        return operation
    node = operation.node
    cases = shown.cases.get(node, {})

    def case_of(reference: str) -> str:
        if reference in cases:
            return cases[reference]
        if not _LOCAL.fullmatch(reference):
            known = (f"its cases are {', '.join(cases)}" if cases else
                     f"the lists of the model are {', '.join(shown.cases)}")
            _refuse(ALIAS, i, _cut(f"{_quoted(reference)} is not a case of {_quoted(node)}; "
                                   f"{known}"))
        return reference
    if isinstance(operation, MergeCases):
        return dataclasses.replace(operation, keep=case_of(operation.keep),
                                   drop=case_of(operation.drop))
    return dataclasses.replace(operation, case=case_of(operation.case))


def _read_operations(listed: Sequence[Any], shown: _Shown) -> Tuple[Operation, ...]:
    """The operations of an alternative as the LLM wrote them, with the lineage's ids. Each check
    is made on every operation before the next one."""
    if not 1 <= len(listed) <= MAX_OPERATIONS:
        _refuse(OPERATION_COUNT, None, f"a patch has 1 to {MAX_OPERATIONS} operations, not "
                                       f"{len(listed)}")
    for i, data in enumerate(listed):
        if not isinstance(data, dict):
            _refuse(SHAPE, i, f"an operation is an object, not {_quoted(data)}")
    for i, data in enumerate(listed):
        name = data.get("op")
        if not isinstance(name, str) or name not in _BY_NAME:
            _refuse(FAMILY, i, f"\"op\" is {_quoted(name)}; the operations are "
                               f"{', '.join(_BY_NAME)}")
    read = [_read_form(i, data) for i, data in enumerate(listed)]
    return tuple(_resolved(i, op, shown) for i, op in enumerate(read))


def _renamed(operation: Operation, names: Mapping[str, str], places: Mapping[int, int]
             ) -> Operation:
    """The operation with the parameters it adds or names renamed, all at once, and with every
    `new:<k>` for the place that operation k of the patch has now."""
    if isinstance(operation, AddParameter):
        return dataclasses.replace(operation, name=names.get(operation.name, operation.name))
    changed: Dict[str, Any] = {}
    for field in ("case", "keep", "drop"):
        made = _LOCAL.fullmatch(getattr(operation, field, ""))
        if made:
            changed[field] = f"new:{places[int(made.group(1))]}"
    if isinstance(operation, (SplitCase, SetDistribution)):
        d = operation.distribution
        if isinstance(d, Bernoulli) and isinstance(d.p, str):
            changed["distribution"] = dataclasses.replace(d, p=names.get(d.p, d.p))
    return dataclasses.replace(operation, **changed)


def _one_form(written: Sequence[Operation], result: Applied, shown: _Shown
              ) -> Tuple[Operation, ...]:
    """The patch, whose result as written is `result`, in the form the statistical proposer
    writes. Nothing has a position. The labels of a new parameter are exchanged in all its uses
    when its first use names them against declaration order. Every removal of a parameter comes
    last, in declaration order: those the LLM wrote, and those of the parameters that are new or
    had a use and that the patch leaves without one. The new parameters that stay have the first
    free names, in the order they are declared, and those removed again the names after them."""
    domain = shown.domain
    names: Dict[str, str] = {}                   # the LLM's name of a new parameter -> a free one
    fresh: List[str] = []
    exchanged: Dict[str, bool] = {}
    removed = {op.name for op in written if isinstance(op, RemoveParameter)}
    out: List[Operation] = []
    places: Dict[int, int] = {}                  # of an operation as written -> in `out`
    for i, op in enumerate(written):
        if isinstance(op, RemoveParameter):
            continue
        if isinstance(op, AddParameter):
            free = names[op.name] = new_parameter(domain)
            domain = dataclasses.replace(
                domain, parameters=(*domain.parameters, ParameterDecl(free, NEW_PRIOR)))
            fresh.append(free)
            op = AddParameter(free, NEW_PRIOR)
        elif isinstance(op, (NarrowCase, AddEffect)):
            op = dataclasses.replace(op, at=None)
        elif isinstance(op, (SplitCase, SetDistribution)):
            d = op.distribution
            if isinstance(d, Bernoulli) and isinstance(d.p, str) and d.p in names:
                free, order = names[d.p], shown.labels[op.node].index
                against = exchanged.setdefault(free, order(d.then_label) > order(d.else_label))
                labels = d.labels[::-1] if against else d.labels
                op = dataclasses.replace(op, distribution=Bernoulli(free, *labels))
        places[i] = len(out)
        out.append(op)
    used = {names.get(p, p) for p in _used(*accept(result.document(), shown.lineage.stamp))}
    stay, go = [p for p in fresh if p in used], [p for p in fresh if p not in used]
    final = dict(zip(stay + go, fresh))
    gone = [p.name for p in shown.domain.parameters
            if p.name not in used and (p.name in shown.used or p.name in removed)]
    removals = [RemoveParameter(p) for p in [*gone, *(final[p] for p in go)]]
    if removals and not (shown.declares or stay):          # the patch made the key: it goes too
        removals[-1] = RemoveParameter(removals[-1].name, ("parameters",))
    return (*(_renamed(op, final, places) for op in out), *removals)


def _applied(operations: Tuple[Operation, ...], shown: _Shown) -> Applied:
    try:
        return apply(shown.lineage, operations)
    except PatchRefused as e:
        _refuse(APPLY + e.reason, e.index, _cut(shown.in_aliases(e.message)))
    except ValueError as e:                      # `new:<k>` with more digits than `int` reads
        _refuse(APPLY_ERROR, None, _cut(shown.in_aliases(str(e))))


def _alternative(position: int, listed: Sequence[Any], shown: _Shown,
                 earlier: Mapping[str, int]) -> Alternative:
    """One entry of `patches`; `earlier` holds the documents of the valid ones before it."""
    operations: Tuple[Operation, ...] = ()
    try:
        written = _read_operations(listed, shown)
        applied = _applied(written, shown)
        operations = _one_form(written, applied, shown)
        if operations != written:
            try:
                applied = apply(shown.lineage, operations)
            except PatchRefused as e:
                _refuse(NORMAL_FORM, e.index, _cut(shown.in_aliases(e.message)))
        try:
            result = start_model(applied.document())
        except GrammarRefused as e:
            _refuse(GRAMMAR, None, _cut(str(e)))
        if result.interface != shown.lineage.interface_text:
            _refuse(INTERFACE, None, "the patch changes the INTERFACE")
        if applied.text == shown.lineage.text:
            _refuse(NO_CHANGE, None, "the patch gives the CURRENT MODEL back")
        if applied.text in earlier:
            _refuse(REPEATED, None, f"the patch gives the same model as "
                                    f"patches[{earlier[applied.text]}]")
    except _Refused as e:
        return Alternative(position, operations, None, e.refusal)
    return Alternative(position, operations, applied.text, None)


def read_answer(text: str, lineage: Lineage) -> Reading:
    """What an answer to a request about the lineage's current model says (decision 2). Pure, and
    total: every text gives a reading, and whatever is refused is refused with a typed kind."""
    try:
        answer = extract(text)
    except (ValueError, RecursionError) as e:    # no JSON; an integer or a nesting too long
        return Reading(refusal=Refusal(NO_OBJECT, None, _cut(f"no JSON object is read: {e}")))
    if not isinstance(answer, dict):
        return Reading(refusal=Refusal(NO_OBJECT, None, "the answer is not a JSON object"))
    listed = answer.get("diagnosis")
    diagnosis = (tuple(_encodable(x) for x in listed) if isinstance(listed, list)
                 and all(isinstance(x, str) for x in listed) else ())
    patches = answer.get("patches")
    if not isinstance(patches, list) or not all(isinstance(p, list) for p in patches):
        return Reading(diagnosis, Refusal(SHAPE, None, "\"patches\" is a list of alternative "
                                                       "patches, and each patch is a list of "
                                                       "operations"))
    if len(patches) > MAX_ALTERNATIVES:
        return Reading(diagnosis, Refusal(TOO_MANY_ALTERNATIVES, None,
                                          f"\"patches\" holds at most {MAX_ALTERNATIVES} "
                                          f"alternatives, not {len(patches)}"))
    shown = _Shown(lineage)
    alternatives: List[Alternative] = []
    earlier: Dict[str, int] = {}
    for position, operations in enumerate(patches):
        found = _alternative(position, operations, shown, earlier)
        if found.document is not None:
            earlier[found.document] = position
        alternatives.append(found)
    return Reading(diagnosis, None, not patches, tuple(alternatives))


def needs_revision(reading: Reading) -> bool:
    """Whether the one revise request is made: nothing valid, and not "no repair"."""
    return not reading.no_repair and not reading.valid


# ── the history of a run ────────────────────────────────────────────────────────────────────
def _atom_text(atom: Atom) -> str:
    if isinstance(atom, ParameterEquals):
        return f"{atom.parameter} = {atom.constant}"
    return ("" if atom.positive else "not ") + str(atom.predicate)


def _distribution_text(d: Distribution) -> str:
    if isinstance(d, Bernoulli):
        return f"{d.then_label} with probability {d.p}, otherwise {d.else_label}"
    return d.label


def summary(operations: Sequence[Operation]) -> str:
    """What a patch does, in words of the model. No case is named by its position: the lists
    change from round to round."""
    out = []
    for op in operations:
        if isinstance(op, SplitCase):
            text = (f"split a case of {op.node} on {_atom_text(op.atom)}: "
                    f"{_distribution_text(op.distribution)}")
        elif isinstance(op, NarrowCase):
            text = f"add {_atom_text(op.atom)} to a case of {op.node}"
        elif isinstance(op, WidenCase):
            text = f"remove {_atom_text(op.atom)} from a case of {op.node}"
        elif isinstance(op, SetDistribution):
            text = f"let a case of {op.node} give {_distribution_text(op.distribution)}"
        elif isinstance(op, RemoveCase):
            text = f"remove a case of {op.node}"
        elif isinstance(op, MergeCases):
            text = f"merge two cases of {op.node}"
        elif isinstance(op, (AddEffect, RemoveEffect)):
            text = (f"{'add' if isinstance(op, AddEffect) else 'remove'} the effect "
                    f"{'' if op.positive else 'not '}{op.literal} of {op.skill} "
                    f"under {op.outcome}")
        elif isinstance(op, RemovePrecondition):
            text = (f"remove the {'' if op.positive else 'negative '}precondition "
                    f"{op.literal} of {op.skill}")
        elif isinstance(op, (AddParameter, RemoveParameter)):
            text = f"{'add' if isinstance(op, AddParameter) else 'remove'} the parameter {op.name}"
        else:
            raise ValueError(f"not an operation of a proposal: {op!r}")
        out.append(text)
    return "; ".join(out)


@dataclass(frozen=True)
class EarlierRound:
    """An earlier round of a run: its number, and either its valid alternatives (the summary of
    each, and whether it was applied), or "no repair", or neither: nothing in it was valid."""
    number: int
    alternatives: Tuple[Tuple[str, bool], ...] = ()
    no_repair: bool = False


def earlier_round(number: int, reading: Reading, applied: Optional[int]) -> EarlierRound:
    """The record of a round from its last answer; `applied` is the position of the alternative
    that was applied (None: none was)."""
    return EarlierRound(number, tuple((summary(a.operations), a.position == applied)
                                      for a in reading.valid), reading.no_repair)


NO_REPAIR_LINE = "the answer was that the structure does not have to change"
NOTHING_VALID_LINE = "the answer held no valid patch"


def history_text(history: Sequence[EarlierRound]) -> str:
    """The history block: a paragraph per earlier round, "" when there is none."""
    out = []
    for h in history:
        lines = [f"{'applied' if done else 'not applied'}: {text}" for text, done
                 in h.alternatives]
        out.append("\n".join([f"Round {h.number}", *(lines or [
            NO_REPAIR_LINE if h.no_repair else NOTHING_VALID_LINE])]))
    return "\n\n".join(out)


# ── the requests (decision 3) ───────────────────────────────────────────────────────────────
#: The prompt version, and its text; a test pins the sha256.
PROMPT = "h2"
INSTRUCTIONS_H2 = """You are a POMDP modeling engineer. The CURRENT MODEL below was written from an incomplete
description of an environment. Data were recorded in the real environment, and the EVIDENCE
section says what fixed tests on these data found. Decide whether the STRUCTURE of the model
has to change to explain the data and, if so, propose how.

Output ONLY one JSON object:
{"diagnosis": ["<one sentence per problem you found>"], "patches": [[<operation>, ...], ...]}

"patches" holds at most 3 ALTERNATIVE patches, the most likely one first. They are rival
explanations of the same data, not steps: at most one of them is applied. Each patch is a list
of 1 to 6 operations, applied in order, and is complete on its own. If the structure of the
model does not have to change, answer "patches": [].

HOW THE MODEL IS READ
- "outcome_cases" of a skill is a decision list on the state BEFORE the call. The FIRST case
  whose "when" holds decides the outcome: one label, or one of two labels with a probability.
  The effects written under that outcome then change the state. A skill without "outcomes" has
  only its "effects", which always happen.
- "observation_cases" of a skill holds one decision list per channel, on the state AFTER the
  call. The first case whose "when" holds decides the symbol of the channel.
- The last case of a list has "when": [] and catches everything else.
- A probability that is the same in two situations uses one case or one parameter. A
  probability that differs between them needs two cases and two parameters.

THE OPERATIONS
Every case of the CURRENT MODEL has a "case" name, such as "Paint/outcome#0": its list, called
the node ("Paint/outcome"), and its position. Use these names as they are shown, also for a
later operation of the same patch. A case that an earlier split_case of the same patch made is
"new:<k>", where <k> is the position of that operation in the patch, counted from 0.
  {"op": "split_case", "node": NODE, "case": CASE, "atom": ATOM, "distribution": DIST}
      puts a NEW case directly before CASE. It holds when everything in the "when" of CASE and
      also ATOM holds, and it gives DIST. CASE itself stays and covers the rest.
  {"op": "narrow_case", "node": NODE, "case": CASE, "atom": ATOM}
      adds ATOM to the "when" of CASE
  {"op": "widen_case", "node": NODE, "case": CASE, "atom": ATOM}
      removes ATOM from the "when" of CASE
  {"op": "set_distribution", "node": NODE, "case": CASE, "distribution": DIST}
  {"op": "remove_case", "node": NODE, "case": CASE}
  {"op": "merge_cases", "node": NODE, "keep": CASE, "drop": CASE2}
      deletes CASE2, which stands directly before CASE and holds every atom of CASE
  {"op": "add_effect", "skill": SKILL, "outcome": LABEL, "positive": true, "literal": LIT}
  {"op": "remove_effect", "skill": SKILL, "outcome": LABEL, "positive": true, "literal": LIT}
      "positive": true makes LIT true, false makes it false. LABEL is one of "outcomes"; for a
      skill without "outcomes" it is its "outcome_label".
  {"op": "remove_precondition", "skill": SKILL, "positive": true, "literal": LIT}
      true: from "preconditions"; false: from "negative_preconditions"
  {"op": "add_parameter", "name": "<new name>"}       before the operation that uses it
  {"op": "remove_parameter", "name": "<name>"}        after its last use is gone
ATOM is {"literal": LIT, "positive": true}, {"literal": LIT, "positive": false} or
  {"equals": ["<parameter of the skill>", "<constant>"]}.
LIT is {"name": "<predicate>", "args": [...]}.
DIST is {"deterministic": "<label>"} or
  {"bernoulli": {"p": {"parameter": "<name>"}, "then": "<label>", "else": "<other label>"}}.

RULES
R1  The INTERFACE is fixed: types, constants, predicates, channels, symbols, the skills' names,
    parameters and outcome labels. No operation changes it.
R2  Never write a number for a probability. A probability names a parameter; its value is
    estimated from the data afterwards.
R3  The EVIDENCE names objects and constants. A patch never names an object. It names the
    skill's own parameters or constants, each of the type the predicate asks for. The
    constants are the names under "constants" in the INTERFACE, and the list may be empty;
    the names under "objects" are not constants. In an effect with "positive": false the
    argument "*" stands for every object.
R4  Every predicate of the INTERFACE is real, also one the model never uses.
R5  Write what the data call for and nothing else. Leave the rest of the model as it is.

EXAMPLE of an answer, for another model. A call Paint(x) sometimes gives "smeared"; the data show
that this happens when x is wet:
{"diagnosis": ["Paint is smeared more often when the wall is wet."],
 "patches": [[{"op": "add_parameter", "name": "p_wet"},
              {"op": "split_case", "node": "Paint/outcome", "case": "Paint/outcome#0",
               "atom": {"literal": {"name": "wet", "args": ["x"]}, "positive": true},
               "distribution": {"bernoulli": {"p": {"parameter": "p_wet"},
                                              "then": "smeared", "else": "done"}}}]]}"""

#: The evidence block of a model that T10's tests do not flag.
QUIET = ("The tests find no recorded step that the model cannot explain and no probability that "
         "differs between situations.")


def flagged(lineage: Lineage, evidence: Evidence) -> Optional[Findings]:
    """What T10's tests find against the current model on the episodes; None: quiet."""
    return evidence_for(*accept(lineage.document(), lineage.stamp), evidence.episodes)


def proposal_request(lineage: Lineage, evidence: Evidence, history: Sequence[EarlierRound],
                     found: Optional[Findings]) -> RepairRequest:
    """The request of a round. `found` is `flagged(lineage, evidence)`, which the caller has
    computed to decide whether to ask."""
    domain, problem = accept(lineage.document(), lineage.stamp)
    fit = fit_parameters(domain, problem, evidence.episodes, version=ModelVersion(0, "report"))
    return RepairRequest(
        INSTRUCTIONS_H2, render(interface_of(domain, problem)), shown_model(lineage), TYPED,
        QUIET if found is None else render_evidence(found, TYPED), fit_report_text(fit),
        history_text(history))


def problems_text(reading: Reading) -> str:
    """The problems of an answer, each at its place in `patches`, and the form of an answer."""
    problems = [] if reading.refusal is None else [f"the answer: {reading.refusal.message}"]
    for a in reading.alternatives:
        if a.refusal is not None:
            place = "" if a.refusal.operation is None else f"[{a.refusal.operation}]"
            problems.append(f"patches[{a.position}]{place}: {a.refusal.message}")
    lines = [f"- {p}" for p in problems[:FEEDBACK_LIMIT]]
    if len(problems) > FEEDBACK_LIMIT:
        lines.append(f"- ... and {len(problems) - FEEDBACK_LIMIT} more")
    return ("Your answer holds no patch that can be read and applied. The problems, each with its "
            "place in \"patches\" (alternatives and operations are counted from 0):\n"
            + "\n".join(lines)
            + "\n\nOutput ONLY the corrected JSON object "
              "{\"diagnosis\": [...], \"patches\": [[...], ...]}.")


def revise_request(request: RepairRequest, answer: str, reading: Reading) -> RepairReviseRequest:
    """The one further request of a round (`needs_revision`)."""
    return RepairReviseRequest(request, answer, problems_text(reading))


# ── the rules (decision 4) ──────────────────────────────────────────────────────────────────
FIRST_VALID = "first valid"
ORDER = "order"
PREFERENCE = "order, LLM preference in a tie"
RULES = (FIRST_VALID, ORDER, PREFERENCE)
#: The proposers; `LLM` also says who chose in a tie group, beside the two texts after it.
STATISTICAL, LLM = "statistical", "LLM"
NO_PREFERENCE, CANONICAL_JSON = "none", "canonical JSON"


@dataclass(frozen=True)
class Proposal:
    """A candidate of a pool under an order rule: its patch, its score, whether the statistical
    proposer gives it, and its position in the LLM's answer (None: the LLM does not give it)."""
    patch: Candidate
    score: Score
    statistical: bool
    position: Optional[int] = None


@dataclass(frozen=True)
class Identification:
    """What the evidence says of an applied patch, among the candidates of its pool. T holds those
    that are better than the model and tie exactly for the first place, b is its smallest key, and
    the tie group holds the members of T that are evidence-equivalent to b: the size of T, the keys
    of the tie group (b's first), and whether the two are one set."""
    tied: int
    group: Tuple[str, ...]
    one_class: bool


@dataclass(frozen=True)
class Preference:
    """What chose in the tie group: `NO_PREFERENCE` (it has one member), `CANONICAL_JSON`, or `LLM`
    with the position of its alternative in the answer."""
    by: str
    position: Optional[int] = None


@dataclass(frozen=True)
class Choice:
    """What an order rule applies, and why: T and the tie group of `Identification`, each by key,
    and what chose in the group."""
    applied: Proposal
    tied: Tuple[Proposal, ...]
    group: Tuple[Proposal, ...]
    preference: Preference

    @property
    def identification(self) -> Identification:
        return Identification(len(self.tied), tuple(x.patch.key for x in self.group),
                              len(self.group) == len(self.tied))


def choose(current: Score, pool: Sequence[Proposal], factor: int, rule: str) -> Optional[Choice]:
    """The two order rules; None when no candidate is better than the current model. The preference
    replaces only the last key of the order: every member of the tie group ties exactly with b and
    is evidence-equivalent to it."""
    tied: List[Proposal] = []
    for x in pool:
        if better(x.score, current, factor):
            if not tied or better(x.score, tied[0].score):
                tied = [x]
            elif (x.score.contradictions == tied[0].score.contradictions
                  and weight_order(x.score, tied[0].score) == 0):
                tied.append(x)
    if not tied:
        return None
    tied.sort(key=lambda x: x.patch.key)
    group = [x for x in tied if evidence_equivalent(x.score, tied[0].score)]
    applied, preference = tied[0], Preference(CANONICAL_JSON)
    if len(group) == 1:
        preference = Preference(NO_PREFERENCE)
    elif rule == PREFERENCE:
        said = [(x.position, i) for i, x in enumerate(group) if x.position is not None]
        if said:
            applied, preference = group[min(said)[1]], Preference(LLM, min(said)[0])
    return Choice(applied, tuple(tied), tuple(group), preference)


# ── the search (decision 4) ─────────────────────────────────────────────────────────────────
#: ADR T13's factor and its limit of patches, and the rounds of ADR T14, decision 3.
FACTOR, PATCHES, ROUNDS = 19, 12, 3


class NoAnswer(RuntimeError):
    """A writer has no answer to a request; `reason` says why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Bench:
    """What the runs from one start model on one evidence set share: the start, the evidence and
    memos of pure functions, filled when a run first needs them. The tests, the request and the
    score depend on a document alone and are kept by its text. A sweep holds operations that name
    case ids, and two lineages can reach one text with different ids: it is kept by the text and
    the live ids, which is what `candidates` and `Scorer` read of a lineage."""

    def __init__(self, document: Mapping[str, Any], evidence: Evidence) -> None:
        self.start = start_model(document)
        if self.start.interface != evidence.interface:
            raise InterfaceMismatch("the start model and the evidence are not of one interface")
        self.evidence = evidence
        self.lineage = open_lineage(document)
        self._tests: Dict[str, Optional[Findings]] = {}
        self._requests: Dict[str, RepairRequest] = {}
        self._scores: Dict[str, Score] = {}
        self._sweeps: Dict[Tuple[str, Tuple[Tuple[str, Tuple[str, ...]], ...]],
                           Tuple[Proposal, ...]] = {}

    def tests(self, lineage: Lineage) -> Optional[Findings]:
        """`flagged`."""
        if lineage.text not in self._tests:
            self._tests[lineage.text] = flagged(lineage, self.evidence)
        return self._tests[lineage.text]

    def request(self, lineage: Lineage, history: Sequence[EarlierRound]) -> RepairRequest:
        """`proposal_request`; only the history block differs between two requests on a model."""
        if lineage.text not in self._requests:
            self._requests[lineage.text] = proposal_request(lineage, self.evidence, (),
                                                            self.tests(lineage))
        return dataclasses.replace(self._requests[lineage.text], history=history_text(history))

    def score(self, text: str) -> Score:
        """`score_document` of a document given as its canonical text."""
        if text not in self._scores:
            self._scores[text] = score_document(self.start, self.evidence, json.loads(text))
        return self._scores[text]

    def sweep(self, lineage: Lineage) -> Tuple[Proposal, ...]:
        """Every statistical candidate of the lineage's document, with its score."""
        key = (lineage.text, lineage.live)
        if key not in self._sweeps:
            scorer = Scorer(self.start, self.evidence, lineage)
            self._sweeps[key] = tuple(Proposal(c, scorer.score(c.operations), True)
                                      for c in candidates(lineage))
        return self._sweeps[key]


@dataclass(frozen=True)
class HybridRound:
    """A round: its number, the text of the document it was asked on, the kind of T10's evidence
    (None: the tests are quiet), the sha256 of its request and of its revise request, the answers as
    received with their readings, and the position of the alternative that was applied (None: none
    was). A round that `NoAnswer` ended has one answer fewer than requests."""
    number: int
    document: str
    evidence: Optional[str]
    requests: Tuple[str, ...]
    answers: Tuple[str, ...]
    readings: Tuple[Reading, ...]
    applied: Optional[int] = None


@dataclass(frozen=True)
class HybridStep:
    """An applied patch: its operations and their canonical JSON, its entry in the lineage, its
    proposers, the round and the position of the LLM's alternative (None: the LLM did not give it),
    the size of the pool, and two separate records, both None under `FIRST_VALID`: what the evidence
    identifies and what was preferred."""
    operations: Tuple[Operation, ...]
    key: str
    entry: str
    proposers: Tuple[str, ...]
    alternative: Optional[Tuple[int, int]]
    pool: int
    identification: Optional[Identification]
    preference: Optional[Preference]


#: How a run ends; the first that holds, in this order.
INCOMPLETE = "incomplete"              # the writer had no answer
PATCH_LIMIT = "patch limit"            # as many patches are applied as a run may apply
# The others: the last sweep applied nothing, and the LLM is not asked again on the model, because
NOTHING_BETTER = "nothing better"      # the run has no writer
NO_REPAIR = "no repair"                # the LLM answered "no repair" on this model
TESTS_QUIET = "tests quiet"            # T10's tests do not flag the model
ROUNDS_USED = "rounds used"            # the rounds are used: it would be asked if one were left
ENDS = (INCOMPLETE, PATCH_LIMIT, NOTHING_BETTER, NO_REPAIR, TESTS_QUIET, ROUNDS_USED)


@dataclass(frozen=True)
class HybridRun:
    """A run: the name of its evidence set, its rule (`FIRST_VALID` does not use the factor), its
    proposers and its sample number; the lineage with the applied patches, the steps and the rounds;
    how it ended (`ENDS`), whether T10's tests flag the final model (None without a writer), and the
    reason a writer gave for having no answer."""
    name: str
    rule: str
    factor: int
    statistical: bool
    sample: int
    lineage: Lineage
    steps: Tuple[HybridStep, ...]
    rounds: Tuple[HybridRound, ...]
    end: str
    flagged_at_end: Optional[bool]
    incomplete: Optional[str]


def _ask(bench: Bench, lineage: Lineage, earlier: Sequence[HybridRound], writer: RepairWriter,
         sample: int) -> Tuple[HybridRound, Optional[str]]:
    """One round: the request and, when its answer holds nothing valid, the one revise request; and
    the reason when the writer had no answer."""
    first = bench.request(lineage, [earlier_round(r.number, r.readings[-1], r.applied)
                                    for r in earlier])
    found = bench.tests(lineage)
    request: AnyRepairRequest = first
    requests: List[str] = []
    answers: List[str] = []
    readings: List[Reading] = []
    reason: Optional[str] = None
    while True:
        requests.append(repair_prompt_hash(request))
        try:
            answers.append(writer.complete(request, sample))
        except NoAnswer as e:
            reason = e.reason
            break
        readings.append(read_answer(answers[-1], lineage))
        if len(requests) == 2 or not needs_revision(readings[0]):
            break
        request = revise_request(first, answers[0], readings[0])
    return HybridRound(len(earlier) + 1, lineage.text, None if found is None else found.kind,
                       tuple(requests), tuple(answers), tuple(readings)), reason


def _statistical(lineage: Lineage, sweep: Sequence[Proposal], text: str, score: Score,
                 operations: Tuple[Operation, ...]) -> Optional[int]:
    """The place in the sweep of the candidate that gives the document `text`. One document has one
    score and gains and loses one set of elements, so documents are compared only where these are
    the same."""
    alike = [i for i, x in enumerate(sweep)
             if x.score.contradicted == score.contradicted and x.score.cost == score.cost
             and weight_order(x.score, score) == 0]
    for i in alike:
        if sweep[i].patch.operations == operations:
            return i
    before, after = (written_elements(accept(json.loads(t), lineage.stamp)[0])
                     for t in (lineage.text, text))
    for i in alike:
        c = sweep[i].patch
        gained, lost = ({e for e in x if not isinstance(e, PreconditionElement)}
                        for x in (c.adds, c.removes))
        if (gained == after - before and lost == before - after
                and apply(lineage, c.operations).text == text):
            return i
    return None


def _pool(bench: Bench, lineage: Lineage, statistical: bool, alternatives: Sequence[Alternative]
          ) -> List[Proposal]:
    """The candidates of a sweep under an order rule. An alternative whose document a statistical
    candidate also gives is that candidate, with both proposers."""
    sweep = bench.sweep(lineage) if statistical else ()
    pool = list(sweep)
    for a in alternatives:
        assert a.document is not None
        score = bench.score(a.document)
        i = _statistical(lineage, sweep, a.document, score, a.operations)
        if i is None:
            pool.append(Proposal(Candidate(a.operations), score, False, a.position))
        else:
            pool[i] = dataclasses.replace(pool[i], position=a.position)
    return pool


def _measured(score: Score) -> str:
    """The contradicted records and the logarithm of the weight, as `pomdp.learn` stamps them."""
    value, size = score.log_weight()
    if math.isinf(size):                         # a prior too small for a float
        value = math.log(score.weight.numerator) - math.log(score.weight.denominator)
    return f"contradicted {score.contradictions}; ln weight {value:.6f}"


def _picked(bench: Bench, lineage: Lineage, rule: str, factor: int, statistical: bool,
            alternatives: Sequence[Alternative], number: int
            ) -> Optional[Tuple[HybridStep, Tuple[Tuple[str, str], ...]]]:
    """What the rule applies, without its entry, and what the stamp says of the choice. `number` is
    the round the alternatives are of."""
    if rule == FIRST_VALID:
        if not alternatives:
            return None
        a = alternatives[0]
        return (HybridStep(a.operations, a.key, "", (LLM,), (number, a.position), len(alternatives),
                           None, None), (("selection", "not scored"),))
    pool = _pool(bench, lineage, statistical, alternatives)
    current = bench.score(lineage.text)
    choice = choose(current, pool, factor, rule)
    if choice is None:
        return None
    x, tie, preference = choice.applied, choice.identification, choice.preference
    place = "" if preference.position is None else f", patches[{preference.position}]"
    return (HybridStep(
        x.patch.operations, x.patch.key, "",
        (*([STATISTICAL] if x.statistical else []), *([LLM] if x.position is not None else [])),
        None if x.position is None else (number, x.position), len(pool), tie, preference), (
            ("before", _measured(current)), ("after", _measured(x.score)),
            ("tie", f"{tie.tied} tied, {len(tie.group)} in the tie group, "
                    f"{'one class' if tie.one_class else 'not one class'}"),
            ("preference", preference.by + place)))


def search(bench: Bench, name: str, *, rule: str, statistical: bool, writer: Optional[RepairWriter],
           sample: int, factor: int = FACTOR, limit: int = PATCHES, rounds: int = ROUNDS
           ) -> HybridRun:
    """A run from the bench's start model; `name` names the evidence set in the stamps. The LLM is
    asked in the first sweep, and in a later one while T10's tests flag the current model, in at
    most `rounds` sweeps and not again on a model it answered "no repair" on. The sweep of a run
    without a writer is that of `pomdp.learn.learn`. Only `NoAnswer` is caught: the lineage is then
    what the last applied patch left."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; one of {RULES}")
    if rule == FIRST_VALID and statistical:
        raise ValueError(f"the rule {rule!r} is for an LLM's alternatives alone")
    if factor not in FACTORS or limit < 0:
        raise ValueError(f"the factor is one of {FACTORS}, not {factor!r}, and the limit is a "
                         f"number of patches, not {limit!r}")
    lineage = bench.lineage
    steps: List[HybridStep] = []
    asked: List[HybridRound] = []
    declined: Optional[str] = None               # the document of the last "no repair"
    first, end = True, PATCH_LIMIT
    incomplete: Optional[str] = None

    def silent() -> Optional[str]:
        """Why the LLM is not asked on the current model; None: it is."""
        if writer is None:
            return NOTHING_BETTER
        if declined == lineage.text:
            return NO_REPAIR
        if not first and bench.tests(lineage) is None:
            return TESTS_QUIET
        return ROUNDS_USED if len(asked) >= rounds else None

    while len(steps) < limit:
        alternatives: Tuple[Alternative, ...] = ()
        if writer is not None and silent() is None:
            answered, incomplete = _ask(bench, lineage, asked, writer, sample)
            asked.append(answered)
            if incomplete is not None:
                end = INCOMPLETE
                break
            alternatives = answered.readings[-1].valid
            if answered.readings[-1].no_repair:
                declined = lineage.text
        first = False
        picked = _picked(bench, lineage, rule, factor, statistical, alternatives, len(asked))
        if picked is None:
            why = silent()
            if why is not None:
                end = why
                break
            continue
        step, validation = picked
        if step.alternative is not None:
            asked[-1] = dataclasses.replace(asked[-1], applied=step.alternative[1])
        applied = apply(lineage, step.operations)
        steps.append(dataclasses.replace(step, entry=applied.entry))
        by = " and ".join(p if p != LLM or step.alternative is None else
                          f"{p} (round {step.alternative[0]}, patches[{step.alternative[1]}])"
                          for p in step.proposers)
        lineage = commit(lineage, applied, PatchStamp(
            f"hybrid-{len(steps)}", f"pomdp.hybrid, rule {rule}, factor {factor}, proposed by {by}",
            evidence=name, validation=validation))
    return HybridRun(name, rule, factor, statistical, sample, lineage, tuple(steps), tuple(asked),
                     end, None if writer is None else bench.tests(lineage) is not None, incomplete)


__all__ = [
    "Alternative", "Bench", "CANONICAL_JSON", "Choice", "ENDS", "EarlierRound", "FACTOR",
    "FAMILIES", "FIRST_VALID", "HybridRound", "HybridRun", "HybridStep", "INCOMPLETE",
    "INSTRUCTIONS_H2", "Identification", "KEY_ORDER", "LLM", "MAX_ALTERNATIVES", "MAX_OPERATIONS",
    "NOTHING_BETTER", "NO_PREFERENCE", "NO_REPAIR", "NoAnswer", "ORDER", "PATCHES", "PATCH_LIMIT",
    "PREFERENCE", "PROMPT", "Preference", "Proposal", "QUIET", "REFUSALS", "ROUNDS", "ROUNDS_USED",
    "RULES", "Reading", "Refusal", "STATISTICAL", "TESTS_QUIET", "alias", "choose",
    "earlier_round", "flagged", "history_text", "needs_revision", "problems_text",
    "proposal_request", "read_answer", "revise_request", "search", "shown_model", "summary",
]
