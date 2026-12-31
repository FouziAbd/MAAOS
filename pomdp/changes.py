"""The event log of a unit and the transaction of a look (thesis phase T15; ADR
`docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 7, with 6.4 and 6.5).

    Event, statuses     the log: every structural change, withdrawal and status change, appended
                        once and not rewritten; the status of a change is read from it
    Bench.project       the one replay projection: the log -> the active lineage and the rebase
                        map; a change left out gives the deletion document
    Unit                what a unit is between two looks: the log, the boundary of the
                        confirmation segment, the closures, the ledgers, the registrations
    look                (unit, evidence, number of the look) -> a proposed `Transaction`: the
                        steps 1 to 7 of 7.5, on a segment that is frozen when the look begins
    publish, abort      what a unit becomes when the transaction's deployment succeeds or fails

Nothing here deploys, solves, refits or writes a file, and nothing holds a seed. A look publishes
nothing: its boundary, statuses and closures are the unit's only through `publish`. A failed
deployment keeps what cannot be taken back (registrations, spent slots, asked rounds).

A withdrawal of a forced relaxation is a tombstone. No inverse operation is applied to any
document: the projection leaves the change out, and takes it back when the tombstone is without
effect.

Identifiers. A case a change creates is named after the head it was applied to, so a replay on
another head can rename it. An event keeps the operations as stated and, for each identifier in
them that another event created, that event and the position of the case; the projection resolves
these. A parameter name that is taken in the replayed document gives way to the first free one.

Evidence boundaries are numbers of episodes. Standard library, `shared` and `pomdp` only.
"""
from __future__ import annotations

import dataclasses
import json
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

from shared.skill_ir import Bernoulli

from pomdp.admissible import (
    CONTRADICTED,
    F1,
    TESTED,
    WITHDRAWAL,
    Group,
    Part,
    Reader,
    Refusal,
    admit,
    applicability_kept,
    case_distributions,
    forced_repair,
    fresh_names,
    operations_key,
    pool,
    record_text,
    tested_refusal,
    unions,
)
from pomdp.anytime import (
    ALPHA,
    ALTERNATIVES,
    CONFIRMATION,
    ROUNDS,
    Entry,
    FirstAdoption,
    History,
    Ledgers,
    Ratio,
    Shares,
    Slot,
    Structure,
    UnionOf,
    maximised,
    predictor,
    skill_item,
    statistic,
    structure,
    text_sha256,
    touched,
    wealth,
)
from pomdp.candidates import Candidate
from pomdp.fit import Transition
from pomdp.generation import canonical_key
from pomdp.ground import State
from pomdp.patch import (
    AddParameter,
    Applied,
    IdMap,
    Lineage,
    NarrowCase,
    Operation,
    PatchRefused,
    PatchStamp,
    SetDistribution,
    SplitCase,
    apply,
    commit,
    open_lineage,
    operation_from_json,
    operation_to_json,
    structure_digest,
)
from pomdp.score import Evidence, Score, Scorer, evidence_equivalent, score_document, start_model

#: Changes that stage F and stage T make together in one look.
CHANGES_PER_LOOK = 12
#: Identified retained-label trials a withdrawal needs for every parameter it takes away.
TRIALS = 59

# ── 1. the event log ────────────────────────────────────────────────────────────────────────
CHANGE, WITHDRAW, STATUS = "change", "withdrawal", "status"

PROVISIONAL = "provisional"
PERMANENT = "permanent"
ROLLED_BACK = "rolled back"              # closed for the unit
WITHDRAWN = "withdrawn with another"     # not closed: it may be proposed again
SUPERSEDED_PROVISIONAL = "superseded-provisional"
SUPERSEDED = "superseded"
_ACTIVE = (PROVISIONAL, PERMANENT)

#: The case identifiers an operation may hold.
_REFERENCES = ("case", "keep", "drop", "id", "before")


class ChangeError(ValueError):
    """A misuse of the log or of a transaction."""


@dataclass(frozen=True)
class Event:
    """One entry of the log. A `change` has its category, its operations as stated, the head and
    the entry they were first applied at with the identifier map of `pomdp.patch`, and `names`:
    for every identifier in the operations that another event created, (identifier, event,
    position). A `withdrawal` and a `status` refer to an event. `labels` are, per relaxed case of
    an F1 repair, its parameter as stated, the label the case had and the label the repair added.
    `details` is canonical JSON: what the decision was taken on."""
    number: int
    kind: str
    look: int
    boundary: int
    refers: Optional[int] = None
    status: Optional[str] = None
    category: Optional[str] = None
    operations: Tuple[Operation, ...] = ()
    head: Optional[str] = None
    entry: Optional[str] = None
    id_map: Optional[IdMap] = None
    names: Tuple[Tuple[str, int, int], ...] = ()
    labels: Tuple[Tuple[str, str, str], ...] = ()
    details: str = "{}"

    def to_json(self) -> Dict[str, Any]:
        return {"number": self.number, "kind": self.kind, "look": self.look,
                "boundary": self.boundary, "refers": self.refers, "status": self.status,
                "category": self.category,
                "operations": [operation_to_json(op) for op in self.operations],
                "head": self.head, "entry": self.entry,
                "id_map": None if self.id_map is None else self.id_map.to_json(),
                "names": [list(n) for n in self.names], "labels": [list(x) for x in self.labels],
                "details": json.loads(self.details)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Event":
        m = data["id_map"]
        return cls(data["number"], data["kind"], data["look"], data["boundary"], data["refers"],
                   data["status"], data["category"],
                   tuple(operation_from_json(op) for op in data["operations"]), data["head"],
                   data["entry"], None if m is None else IdMap(*(tuple(m[k]) for k in (
                       "kept", "created", "retired", "restored"))),
                   tuple((n[0], n[1], n[2]) for n in data["names"]),
                   tuple((x[0], x[1], x[2]) for x in data["labels"]),
                   canonical_key(data["details"]))


Log = Tuple[Event, ...]


def log_text(log: Log) -> str:
    """The log as canonical text."""
    return canonical_key([e.to_json() for e in log])


def _own_statuses(log: Iterable[Event]) -> Dict[int, str]:
    """The last status written for every change and withdrawal, tombstones aside."""
    out: Dict[int, str] = {}
    for e in log:
        if e.kind != STATUS:
            out[e.number] = PROVISIONAL
        elif e.refers is None or e.refers not in out or e.status is None:
            raise ChangeError(f"event {e.number} refers to no change")
        else:
            out[e.refers] = e.status
    return out


def statuses(log: Log) -> Dict[int, str]:
    """The status of every change and withdrawal. A change under a tombstone in effect is
    superseded; when the tombstone goes, it has the status it had before."""
    own = _own_statuses(log)
    out = dict(own)
    for e in log:
        if e.kind == WITHDRAW and own[e.number] in _ACTIVE:
            assert e.refers is not None
            out[e.refers] = (SUPERSEDED if own[e.number] == PERMANENT else SUPERSEDED_PROVISIONAL)
    return out


# ── 2. the projection ───────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Projection:
    """The replay of the changes in effect. `members` are the events replayed, each with its
    operations as they were applied here; `refused` the events in effect that do not apply here,
    each with the reason: they depend on what was left out. `cases` is the rebase map of the
    cases, (event, position) -> the identifier here; `renamed` that of the parameters, (event,
    name as stated, name here), where they differ."""
    lineage: Lineage
    members: Tuple[Tuple[int, Tuple[Operation, ...]], ...]
    refused: Tuple[Tuple[int, str], ...]
    cases: Tuple[Tuple[Tuple[int, int], str], ...]
    renamed: Tuple[Tuple[int, str, str], ...]

    @property
    def text(self) -> str:
        return self.lineage.text

    @property
    def sha256(self) -> str:
        return text_sha256(self.lineage.text)

    def document(self) -> Dict[str, Any]:
        return self.lineage.document()

    def operations_of(self, event: int) -> Tuple[Operation, ...]:
        return next(ops for number, ops in self.members if number == event)

    def names_in(self, operations: Sequence[Operation]) -> Tuple[Tuple[str, int, int], ...]:
        """For every identifier in the operations that an event created: that event and the
        position of the case."""
        made = {case: at for at, case in self.cases}
        used = OrderedDict((getattr(op, f), None) for op in operations for f in _REFERENCES
                           if isinstance(getattr(op, f, None), str))
        return tuple((case, *made[case]) for case in used if case in made)

    def to_json(self) -> Dict[str, Any]:
        """The rebased lineage, as it is recorded beside the log."""
        return {"document": self.sha256, "head": self.lineage.head,
                "entries": [{"event": n, "operations": [operation_to_json(op) for op in ops]}
                            for n, ops in self.members],
                "cases": [[list(at), case] for at, case in self.cases],
                "renamed": [list(r) for r in self.renamed]}


class _Dependent(Exception):
    """An event names an identifier that only an event left out creates."""


def _with_cases(op: Operation, of: Mapping[str, str]) -> Operation:
    changed: Dict[str, Any] = {f: of[getattr(op, f)] for f in _REFERENCES
                               if getattr(op, f, None) in of}
    return dataclasses.replace(op, **changed) if changed else op


def _with_parameters(op: Operation, of: Mapping[str, str]) -> Operation:
    if isinstance(op, AddParameter):
        return dataclasses.replace(op, name=of.get(op.name, op.name))
    d = getattr(op, "distribution", None)
    if isinstance(d, Bernoulli) and isinstance(d.p, str) and d.p in of:
        changed: Dict[str, Any] = {"distribution": dataclasses.replace(d, p=of[d.p])}
        return dataclasses.replace(op, **changed)
    return op


def signature(operations: Sequence[Operation], names: Sequence[Tuple[str, int, int]]) -> str:
    """The identity of a change in a unit, whatever head it is stated at: its operations with
    every case an event created written as that event and position, and its new parameters
    numbered."""
    cases = {case: f"event {event}, {position}" for case, event, position in names}
    new = [op.name for op in operations if isinstance(op, AddParameter)]
    parameters = {name: f"new_{i}" for i, name in enumerate(new)}
    out = []
    for op in operations:
        data = operation_to_json(_with_parameters(op, parameters))
        out.append({k: cases.get(v, v) if k in _REFERENCES and isinstance(v, str) else v
                    for k, v in data.items()})
    return canonical_key(out)


def stated(head: Projection, category: str, operations: Tuple[Operation, ...], applied: Applied
           ) -> Dict[str, Any]:
    """The fields of the event of a change stated at the document of a projection: `applied` is
    what the operations give there."""
    labels = []
    for op in operations if category == F1 else ():
        if isinstance(op, SetDistribution):
            kept, = case_distributions(head.lineage)[op.node, op.case].labels
            d = op.distribution
            assert isinstance(d, Bernoulli) and isinstance(d.p, str)
            added, = (x for x in d.labels if x != kept)
            labels.append((d.p, kept, added))
    return {"category": category, "operations": tuple(operations), "head": head.lineage.head,
            "entry": applied.entry, "id_map": applied.id_map, "names": head.names_in(operations),
            "labels": tuple(labels)}


# ── 3. a unit, its registrations and its closures ───────────────────────────────────────────
@dataclass(frozen=True)
class Closure:
    """A change that was rolled back and is not proposed again in the unit: its signature and the
    ledger entry it was adopted from (head and document; None for a forced repair). For a
    withdrawal, the change whose withdrawal is closed."""
    event: int
    signature: Optional[str] = None
    head: Optional[str] = None
    document: Optional[str] = None
    withdrawal_of: Optional[int] = None

    def to_json(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Registered:
    """An admissible union of a proposal's groups as it is registered: its groups, its operations
    with every case given by its place in the head's lists, and the document."""
    groups: Tuple[int, ...]
    operations: Tuple[Operation, ...]
    document: str

    def to_json(self) -> Dict[str, Any]:
        return {"groups": list(self.groups), "document": self.document,
                "operations": [operation_to_json(op) for op in self.operations]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Registered":
        return cls(tuple(data["groups"]),
                   tuple(operation_from_json(op) for op in data["operations"]), data["document"])


@dataclass(frozen=True)
class Registration:
    """What became of one alternative of a round: the head, the slot, the look, the evidence
    start, the groups with the reasons of the dropped ones, the unions that hold weight, the other
    admissible unions that the evidence before the start contradicts (they hold no weight, and
    their shares are void), and the reason when the whole alternative is refused."""
    head: str
    slot: Slot
    look: int
    start: int
    groups: Tuple[Group, ...]
    parts: Tuple[Registered, ...]
    refusal: Optional[Refusal]
    contradicted: Tuple[Registered, ...] = ()

    def to_json(self) -> Dict[str, Any]:
        def refusal(r: Optional[Refusal]) -> Optional[Dict[str, Any]]:
            return None if r is None else r.to_json()
        return {"head": self.head, "slot": list(self.slot), "look": self.look,
                "start": self.start, "parts": [p.to_json() for p in self.parts],
                "contradicted": [p.to_json() for p in self.contradicted],
                "groups": [{"operations": list(g.operations), "refusal": refusal(g.refusal)}
                           for g in self.groups], "refusal": refusal(self.refusal)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Registration":
        def refusal(r: Optional[Mapping[str, Any]]) -> Optional[Refusal]:
            return None if r is None else Refusal(r["kind"], r["operation"], r["message"])
        return cls(data["head"], Slot(*data["slot"]), data["look"], data["start"],
                   tuple(Group(tuple(g["operations"]), refusal(g["refusal"]))
                         for g in data["groups"]),
                   tuple(Registered.from_json(p) for p in data["parts"]),
                   refusal(data["refusal"]),
                   tuple(Registered.from_json(p) for p in data["contradicted"]))


CONSISTENT = "consistent"
REPAIR_PENDING = "repair pending"
UNRESOLVED = "refuted-unresolved"


@dataclass(frozen=True)
class Failure:
    """An aborted transaction: the look, the reason and how many changes it adopted."""
    look: int
    reason: str
    changes: int


@dataclass(frozen=True)
class Unit:
    """The state of a unit between two looks. `boundary` is r*, where the confirmation segment
    starts. `ledgers` and `registrations` are durable: an aborted transaction does not take them
    back; everything else is what the last published transaction left. `status` is that of the
    head; whether the unit is closed to tests is `ledgers.closed`."""
    ledgers: Ledgers
    log: Log = ()
    boundary: int = 0
    closures: Tuple[Closure, ...] = ()
    status: str = CONSISTENT
    first: Optional[FirstAdoption] = None
    registrations: Tuple[Registration, ...] = ()
    failures: Tuple[Failure, ...] = ()

    @classmethod
    def opened(cls, shares: Shares) -> "Unit":
        return cls(Ledgers(shares))

    @property
    def closed(self) -> bool:
        """A fault may have hidden a draw: no test is evaluated any more (decision 4)."""
        return self.ledgers.closed

    def close(self) -> "Unit":
        return replace(self, ledgers=self.ledgers.close())


class Missing(NamedTuple):
    """An attempt whose record is not trustworthy and complete: its episode's position, the
    recorded state it was made in and the call."""
    episode: int
    pre: State
    call: str


@dataclass(frozen=True)
class Trials:
    """The records of a withdrawal's segment that select one relaxed case."""
    parameter: str
    identified: int
    ambiguous: int
    excluded: int
    missing: int

    @property
    def shortfall(self) -> int:
        return max(0, TRIALS - self.identified)

    @property
    def enough(self) -> bool:
        return self.identified >= TRIALS and not self.excluded

    def to_json(self) -> Dict[str, Any]:
        return {"parameter": self.parameter, "identified": self.identified,
                "ambiguous": self.ambiguous, "excluded": self.excluded, "missing": self.missing,
                "shortfall": self.shortfall}


#: (the head's lineage, all evidence, the round) -> the alternatives, None for a refused one.
Proposer = Callable[[Lineage, Evidence, int], Sequence[Optional[Sequence[Operation]]]]


@dataclass(frozen=True)
class Transaction:
    """What a look proposes. `before` is the unit as it was; `events` are the new entries of the
    log; `boundary` is the segment start that a successful deployment publishes. `audit` is
    canonical JSON: what each step read and gave."""
    before: Unit
    look: int
    evidence_end: int
    events: Tuple[Event, ...]
    closures: Tuple[Closure, ...]
    ledgers: Ledgers
    registrations: Tuple[Registration, ...]
    projection: Projection
    boundary: int
    segment_closed: bool
    status: str
    audit: str = field(repr=False)

    @property
    def log(self) -> Log:
        return self.before.log + self.events

    @property
    def moved(self) -> bool:
        return self.boundary != self.before.boundary


# ── 4. the bench ────────────────────────────────────────────────────────────────────────────
def _positional(operations: Sequence[Operation], lineage: Lineage) -> Tuple[Operation, ...]:
    of = {case: f"@{i}" for node in lineage.nodes() for i, case in enumerate(lineage.ids(node))}
    return tuple(_with_cases(op, of) for op in operations)


def _located(operations: Sequence[Operation], lineage: Lineage) -> Tuple[Operation, ...]:
    out = []
    for op in operations:
        ids = lineage.ids(op.node) if hasattr(op, "node") else ()
        out.append(_with_cases(op, {f"@{i}": case for i, case in enumerate(ids)}))
    return tuple(out)


class Weighed(NamedTuple):
    """A hypothesis of the head's ledger at a look: its operations on the head's lineage, its
    entries with their ratios, its score on all the evidence, and the registered union it is
    (None when it is the sweep's alone)."""
    operations: Tuple[Operation, ...]
    entries: Tuple[Tuple[Entry, Ratio], ...]
    score: Score
    part: Optional[Registered]

    @property
    def pairs(self) -> List[Tuple[Fraction, Ratio]]:
        return [(e.weight, ratio) for e, ratio in self.entries]


class Bench:
    """A start model with what is computed of it. Everything cached here is a pure function of
    its key; no decision is. `alpha` and `confirmation` are the registered values unless a test
    gives others."""

    def __init__(self, document: Mapping[str, Any], *, alpha: Fraction = ALPHA,
                 confirmation: Fraction = CONFIRMATION) -> None:
        self.start = start_model(document)
        self.origin = open_lineage(document)
        self.alpha, self.confirmation = alpha, confirmation
        self._projections: Dict[Log, Projection] = {}
        self._structures: Dict[str, Structure] = {}
        self._scores: "OrderedDict[Tuple[str, Evidence], Score]" = OrderedDict()
        self._pools: Dict[Tuple[str, Any], Tuple[Candidate, ...]] = {}

    # the projection
    def project(self, log: Log, without: FrozenSet[int] = frozenset()) -> Projection:
        """The changes in effect, replayed in log order on the start document. `without` leaves
        events out: a change, which gives the deletion document, or a withdrawal, which gives the
        document with the withdrawn change in its place again."""
        own = _own_statuses(log)
        cut = {e.refers for e in log if e.kind == WITHDRAW and own[e.number] in _ACTIVE
               and e.number not in without}
        chosen = tuple(e for e in log if e.kind == CHANGE and own[e.number] in _ACTIVE
                       and e.number not in cut and e.number not in without)
        found = self._projections.get(chosen)
        if found is None:
            found = self._projections[chosen] = self._replay(chosen)
        return found

    def _replay(self, chosen: Log) -> Projection:
        lineage, members, refused, renamed = self.origin, [], [], []
        cases: Dict[Tuple[int, int], str] = {}
        for e in chosen:
            try:
                operations, names = self._rebased(e, lineage, cases)
                after = commit(lineage, apply(lineage, operations),
                               PatchStamp(f"event {e.number}", str(e.category)))
            except (PatchRefused, _Dependent) as x:
                refused.append((e.number, f"{type(x).__name__}: {x}"))
                continue
            for i, case in enumerate(after.entries[-1].id_map.created):
                cases[e.number, i] = case
            members.append((e.number, operations))
            renamed += [(e.number, old, new) for old, new in names.items() if old != new]
            lineage = after
        return Projection(lineage, tuple(members), tuple(refused), tuple(sorted(cases.items())),
                          tuple(renamed))

    @staticmethod
    def _rebased(e: Event, lineage: Lineage, cases: Mapping[Tuple[int, int], str]
                 ) -> Tuple[Tuple[Operation, ...], Dict[str, str]]:
        """The operations of an event with its identifiers resolved here, and the names its
        parameters have here."""
        of: Dict[str, str] = {}
        for case, event, position in e.names:
            if (event, position) not in cases:
                raise _Dependent(f"{case} is a case that event {event} creates")
            of[case] = cases[event, position]
        taken = {p["name"] for p in lineage.document()["domain"].get("parameters") or []}
        names: Dict[str, str] = {}
        for op in e.operations:
            if isinstance(op, AddParameter):
                name = op.name
                if name in taken or name in names.values():
                    name, = fresh_names(taken | set(names.values()), 1)
                names[op.name] = name
        return tuple(_with_parameters(_with_cases(op, of), names) for op in e.operations), names

    # pure functions of a document and of evidence
    def structure_of(self, text: str) -> Structure:
        found = self._structures.get(text)
        if found is None:
            found = self._structures[text] = structure(json.loads(text))
        return found

    def score(self, text: str, evidence: Evidence) -> Score:
        """The document's score on the evidence."""
        key = (text, evidence)
        found = self._scores.get(key)
        if found is None:
            found = self._scores[key] = score_document(self.start, evidence, json.loads(text))
            if len(self._scores) > 512:
                self._scores.popitem(last=False)
        return found

    def pool(self, lineage: Lineage) -> Tuple[Candidate, ...]:
        key = (lineage.text, lineage.live)
        if key not in self._pools:
            self._pools[key] = pool(lineage)
        return self._pools[key]

    def ratio(self, x: str, m: str, history: History, start: int, end: int) -> Ratio:
        """lambda of the document `x` against `m` on the episodes `start` to `end` - 1, x's
        predictor started from the counts of the episodes before."""
        segment = history.segment(start, end)
        before = self.score(x, history.segment(0, start)) if start else None
        return statistic(self.structure_of(x), before, self.score(x, segment),
                         self.structure_of(m), self.score(m, segment))


# ── 5. the ledger of the head at a look ─────────────────────────────────────────────────────
def _member(lineage: Lineage, members: Sequence[Candidate], text: str) -> Optional[Candidate]:
    """The member of the pool that gives the document, None when there is none. The one list that
    differs says which members can; their documents are then compared."""
    old, new = _lists(lineage.document()), _lists(json.loads(text))
    differing = [n for n in old if new.get(n) != old[n]]
    if set(old) != set(new) or len(differing) != 1:
        return None
    node = differing[0]
    was, now, ids = old[node], new[node], lineage.ids(node)
    places = {(ids[i], canonical_key(now[i]["when"][-1])) for i in range(min(len(was), len(now)))
              if now[i]["when"] and ((len(now) == len(was) + 1 and now[:i] + now[i + 1:] == was)
                                     or (len(now) == len(was) and now[i] != was[i]))}
    for c in members:
        op = next(o for o in c.operations if isinstance(o, (SplitCase, NarrowCase)))
        if op.node == node and (op.case, canonical_key(op.atom.canonical())) in places \
                and apply(lineage, c.operations).text == text:
            return c
    return None


def _lists(document: Mapping[str, Any]) -> Dict[str, List[Any]]:
    out = {}
    for s in document["domain"]["skills"]:
        out[f"{s['name']}/outcome"] = s.get("outcome_cases") or []
        for channel, cases in (s.get("observation_cases") or {}).items():
            out[f"{s['name']}/observation/{channel}"] = cases
    return out


def weigh(bench: Bench, lineage: Lineage, ledgers: Ledgers, registrations: Sequence[Registration],
          history: History, end: int) -> List[Weighed]:
    """The hypotheses of the head's ledger that no record since their entries' starts makes
    impossible, with their ratios on the evidence up to `end`. The head contradicts no record."""
    digest = structure_digest(lineage.document())
    ledger = ledgers.of(digest)
    if ledger is None:
        raise ChangeError("no ledger is open for the head")
    everything = history.segment(0, end)
    scorer = Scorer(bench.start, everything, lineage)
    members, head = bench.pool(lineage), bench.structure_of(lineage.text)
    parts: "OrderedDict[str, Registered]" = OrderedDict()
    for r in registrations:
        if r.head == digest:
            for p in r.parts:
                parts.setdefault(p.document, p)
    swept: Dict[str, str] = {}                   # the key of a member -> its registered document
    texts: Dict[str, str] = {}
    for document, p in parts.items():
        applied = admit(lineage, _located(p.operations, lineage))
        if isinstance(applied, Refusal) or text_sha256(applied.text) != document:
            raise ChangeError(f"the registered document {document[:12]} is not reached from the "
                              f"head: {applied}")
        texts[document] = applied.text
        found = _member(lineage, members, applied.text)
        if found is not None:
            swept[found.key] = document
    out: List[Weighed] = []
    per_skill: Dict[str, Any] = {}
    for c in members:
        op = next(o for o in c.operations if isinstance(o, (SplitCase, NarrowCase)))
        skill = op.node.split("/")[0]
        if skill not in per_skill:
            names = head.names[skill_item(skill)]
            per_skill[skill] = names, maximised(head, scorer.current, names)
        names, denominator = per_skill[skill]
        score = scorer.score(c.operations)
        if score.contradictions:
            continue
        new = {o.name: o.prior for o in c.operations if isinstance(o, AddParameter)}
        # the predictor reads the priors only: those of the member's document
        member = replace(head, priors={**head.priors, **new})
        ratio = Ratio(predictor(member, None, score, names | set(new)), denominator)
        document = swept.get(c.key, "")
        entries = [(ledger.swept(document or c.key), ratio)]
        entries += [(e, bench.ratio(texts[document], lineage.text, history, e.start, end))
                    for e in ledger.entries_of(document, False)] if document else []
        out.append(Weighed(c.operations, tuple(entries), score, parts.get(document)))
    for document, p in parts.items():
        if document in swept.values():
            continue
        score = bench.score(texts[document], everything)
        if score.contradictions:
            continue
        out.append(Weighed(_located(p.operations, lineage), tuple(
            (e, bench.ratio(texts[document], lineage.text, history, e.start, end))
            for e in ledger.entries_of(document, False)), score, p))
    return out


def needed_groups(bench: Bench, lineage: Lineage, registration: Registration, part: Registered,
                  start: int, history: History, end: int) -> Dict[int, bool]:
    """For each group g of a union U (6.4), whether U needs it: U without g is not a valid
    document, or gives the segment probability 0 while U does not, or U predicts the segment at
    least `confirmation` times better on the parameters the two use differently. A smaller union
    that the evidence before the start contradicts is valid: it holds no weight and is compared
    like the others, on the segment."""
    whole = _located(part.operations, lineage)
    applied = admit(lineage, whole)
    assert isinstance(applied, Applied)
    smaller = {p.groups: p for p in (*registration.parts, *registration.contradicted)}
    out = {}
    for g in part.groups:
        rest = tuple(k for k in part.groups if k != g)
        if rest and rest not in smaller:
            out[g] = True                        # no admissible document without the group
            continue
        less = lineage.text
        if rest:
            without = admit(lineage, _located(smaller[rest].operations, lineage))
            assert isinstance(without, Applied)
            less = without.text
        x, y = bench.structure_of(applied.text), bench.structure_of(less)
        theta, segment = touched(x, y), history.segment(start, end)
        before = history.segment(0, start)
        ratio = Ratio(
            predictor(x, bench.score(applied.text, before) if start else None,
                      bench.score(applied.text, segment), theta),
            predictor(y, bench.score(less, before) if start else None,
                      bench.score(less, segment), theta))
        out[g] = not ratio.numerator.impossible and ratio.at_least(bench.confirmation)
    return out


# ── 6. the look ─────────────────────────────────────────────────────────────────────────────
def _shown(ratio: Ratio) -> str:
    """A ratio for the audit: its natural logarithm to 9 decimals."""
    if ratio.infinite:
        return "inf"
    return "-inf" if ratio.zero else f"{ratio.log()[0]:.9f}"


class _Look:
    """The working state of one look. The segment is fixed when it begins."""

    def __init__(self, bench: Bench, unit: Unit, history: History, number: int, end: int,
                 missing: Sequence[Missing], planning: Optional[Callable[[str], str]]) -> None:
        self.bench, self.unit, self.history = bench, unit, history
        self.number, self.end, self.missing, self.planning = number, end, missing, planning
        self.everything = history.segment(0, end)
        self.segment = history.segment(unit.boundary, end)
        self.events: List[Event] = []
        self.closures = list(unit.closures)
        self.ledgers, self.registrations = unit.ledgers, list(unit.registrations)
        self.audit: Dict[str, Any] = {}
        self.changes = 0
        self.head = bench.project(unit.log)
        self.began = self.head

    # the log
    @property
    def log(self) -> Log:
        return self.unit.log + tuple(self.events)

    def _append(self, kind: str, **fields: Any) -> Event:
        details = canonical_key(fields.pop("details", {}))
        e = Event(len(self.log), kind, self.number, self.end, details=details, **fields)
        self.events.append(e)
        self.head = self.bench.project(self.log)
        return e

    def _set(self, event: int, status: str, details: Mapping[str, Any]) -> None:
        self._append(STATUS, refers=event, status=status, details=details)

    def provisional(self) -> List[Event]:
        """The provisional changes and withdrawals in effect, in the order of adoption."""
        now = statuses(self.log)
        return [e for e in self.log if e.kind != STATUS and now[e.number] == PROVISIONAL]

    def without(self, e: Event) -> Projection:
        return self.bench.project(self.log, frozenset({e.number}))

    def _contradicted(self, p: Projection, evidence: Evidence) -> int:
        """The mask of the records the document makes impossible."""
        return self.bench.score(p.text, evidence).contradicted

    # steps 1 and 3: rolling back
    def _roll_back(self, e: Event, rule: str, details: Mapping[str, Any]) -> None:
        """Roll a change or a withdrawal back, with the changes that depend on it."""
        after = self.without(e)
        refused = after.refused
        if e.kind == WITHDRAW:
            self.closures.append(Closure(e.number, withdrawal_of=e.refers))
            details = {**details, "document": after.sha256}
        else:
            read = json.loads(e.details)
            self.closures.append(Closure(e.number, signature(e.operations, e.names),
                                         read.get("ledger"), read.get("document")))
        self._set(e.number, ROLLED_BACK, {"rule": rule, **details})
        for dependent, reason in refused:
            self._set(dependent, WITHDRAWN, {"with": e.number, "refusal": reason})

    def contradicted_changes(self) -> bool:
        """Step 1, R1: a record of the segment that the head makes impossible and the head
        without the change does not."""
        rolled = False
        while True:
            head = self._contradicted(self.head, self.segment)
            for e in reversed(self.provisional()) if head else ():
                against = head & ~self._contradicted(self.without(e), self.segment)
                if against:
                    self._roll_back(e, "R1", {"against": [
                        record_text(self.segment.records[r])
                        for r in self.segment.indices(against)]})
                    rolled = True
                    break
            else:
                return rolled

    def reversed_change(self) -> bool:
        """Step 3, R2: at most one tested change, the most recent that the document without it
        predicts `confirmation` times better."""
        shown = self.audit.setdefault("reverse", {})
        for e in reversed(self.provisional()):
            if e.kind != CHANGE or e.category != TESTED:
                continue
            ratio = self.bench.ratio(self.without(e).text, self.head.text, self.history,
                                     self.unit.boundary, self.end)
            shown[str(e.number)] = _shown(ratio)
            if ratio.at_least(self.bench.confirmation):
                self._roll_back(e, "R2", {"reverse": _shown(ratio)})
                return True
        return False

    # step 4: confirmation
    def confirm(self) -> None:
        shown = self.audit.setdefault("forward", {})
        for e in self.provisional():
            details: Dict[str, Any]
            if e.kind == WITHDRAW:
                counts = self.trials(e)
                met = bool(counts) and all(t.enough for t in counts)
                details = {"trials": [t.to_json() for t in counts]}
            else:
                ratio = self.bench.ratio(self.head.text, self.without(e).text, self.history,
                                         self.unit.boundary, self.end)
                met = ratio.at_least(self.bench.confirmation)
                details = {"forward": _shown(ratio)}
            waits = [d.number for d in self.provisional() if d.number != e.number
                     and e.number in {n for n, _ in self.without(d).refused}]
            shown[str(e.number)] = {**details, "waits_for": waits}
            if met and not waits:
                self._set(e.number, PERMANENT, details)

    def trials(self, w: Event) -> Tuple[Trials, ...]:
        """The four counts of a withdrawal on its segment, per parameter it took away. The
        records are read under the document with the withdrawn change in its place, because only
        that document has the relaxed cases."""
        assert w.refers is not None
        counterfactual = self.without(w)
        reader = Reader(counterfactual.lineage)
        change = self.log[w.refers]
        relaxed = [op for op in counterfactual.operations_of(change.number)
                   if isinstance(op, SetDistribution)]
        out = []
        for op, (parameter, retained, excluded) in zip(relaxed, change.labels):
            identified = ambiguous = against = 0
            for record, n in zip(self.segment.records, self.segment.multiplicity):
                factors = reader.factors(record) if isinstance(record, Transition) else None
                for f in factors or ():
                    if (f.node, f.case) != (op.node, op.case):
                        continue
                    keeps, takes = retained in f.gives, excluded in f.gives
                    ambiguous += n * (keeps and takes)
                    identified += n * (keeps and not takes)
                    against += n * (takes and not keeps)
            lost = sum(m.episode >= self.unit.boundary and reader.selects(m.pre, m.call, op.case)
                       for m in self.missing)
            out.append(Trials(parameter, identified, ambiguous, against, lost))
        return tuple(out)

    # steps 5 and 6: repairs
    def _closed(self, operations: Sequence[Operation]) -> bool:
        found = signature(operations, self.head.names_in(operations))
        return any(c.signature == found for c in self.closures)

    def _adopt(self, category: str, operations: Tuple[Operation, ...], applied: Applied,
               details: Mapping[str, Any]) -> None:
        """Append a change stated at the current head. Its document is the one the projection
        then gives (by sha256), and applicability does not shrink."""
        before = self.head
        self._append(CHANGE, **stated(before, category, operations, applied),
                     details={**details, "document": text_sha256(applied.text)})
        if self.head.sha256 != text_sha256(applied.text) or self.head.refused:
            raise ChangeError("the projection does not give the adopted document")
        if not applicability_kept(before.document(), self.head.document()):
            raise ChangeError("the change makes a skill apply in fewer states")
        self.changes += 1

    def force(self) -> str:
        """Step 5, stage F. The status of the head after it."""
        while self._contradicted(self.head, self.everything):
            repair = forced_repair(self.bench.start, self.everything, self.head.lineage,
                                   self._closed)
            if repair is None:
                return UNRESOLVED
            if self.changes == CHANGES_PER_LOOK:
                return REPAIR_PENDING
            self._adopt(repair.category, repair.operations, repair.applied, {
                "before": repair.before, "after": repair.after,
                "explains": list(repair.explains),
                "tied": list(repair.tied) if len(repair.tied) > 1 else []})
        return CONSISTENT

    def test(self) -> None:
        """Step 6, stage T: the qualifying hypothesis of largest wealth, repeated from the new
        head."""
        while True:
            lineage = self.head.lineage
            digest = structure_digest(lineage.document())
            self.ledgers = self.ledgers.opened(digest, len(self.bench.pool(lineage)))
            if self.changes == CHANGES_PER_LOOK:
                return
            weighed = weigh(self.bench, lineage, self.ledgers, self.registrations, self.history,
                            self.end)
            found = self._qualifying(lineage, digest, weighed)
            if not found:
                return
            best = max(wealth(w.pairs) for w, _, _ in found)
            tied = sorted((x for x in found if wealth(x[0].pairs) == best),
                          key=lambda x: operations_key(x[0].operations))
            chosen, applied, groups = tied[0]
            self._adopt(TESTED, chosen.operations, applied, {
                "ledger": digest,
                "entries": [{"weight": str(e.weight), "start": e.start,
                             "source": e.provenance.source,
                             "slot": None if e.provenance.slot is None else list(e.provenance.slot),
                             "log_ratio": _shown(r)} for e, r in chosen.entries],
                "groups_needed": groups,
                "tied": [operations_key(x[0].operations) for x in tied] if len(tied) > 1 else [],
                "equivalent": self._class(lineage, chosen, weighed,
                                          {operations_key(x[0].operations) for x in found})})

    def _qualifying(self, lineage: Lineage, digest: str, weighed: Sequence[Weighed]
                    ) -> List[Tuple[Weighed, Applied, List[int]]]:
        """The hypotheses that cross, are not closed, and, for a union, need every group."""
        out = []
        for w in weighed:
            if not self.ledgers.crosses(w.pairs, self.bench.alpha) or self._closed(w.operations):
                continue
            applied = tested_refusal(w.operations) or admit(lineage, w.operations)
            if isinstance(applied, Refusal):
                raise ChangeError(f"an entry is not admissible: {applied}")
            if any(c.head == digest and c.document == text_sha256(applied.text)
                   for c in self.closures):
                continue
            groups: List[int] = []
            if w.part is not None:
                registration = next(r for r in self.registrations if r.head == digest
                                    and w.part in r.parts)
                start = min(e.start for e, _ in w.entries)
                needed = needed_groups(self.bench, lineage, registration, w.part, start,
                                       self.history, self.end)
                if not all(needed.values()):
                    self.audit.setdefault("unsupported_unions", []).append(
                        {"document": w.part.document,
                         "groups_not_needed": sorted(g for g, n in needed.items() if not n)})
                    continue
                groups = sorted(needed)
            out.append((w, applied, groups))
        return out

    def _class(self, lineage: Lineage, chosen: Weighed, weighed: Sequence[Weighed],
               qualifying: AbstractSet[str]) -> List[Dict[str, Any]]:
        """The hypotheses the evidence does not separate from the chosen one (6.5): which of them
        qualify, and the planning digest of each when the caller gives the function."""
        out = []
        for w in weighed:
            if not evidence_equivalent(chosen.score, w.score):
                continue
            key, text = operations_key(w.operations), apply(lineage, w.operations).text
            out.append({"operations": key, "document": text_sha256(text),
                        "qualifies": key in qualifying,
                        "planning": None if self.planning is None else self.planning(text)})
        return sorted(out, key=lambda x: str(x["operations"]))

    def ask(self, propose: Proposer) -> None:
        """A round, on the head the look leads to: every alternative spends its slot, and the
        unions that hold weight start their evidence here."""
        lineage = self.head.lineage
        digest = structure_digest(lineage.document())
        number, self.ledgers = self.ledgers.ask()
        self.ledgers = self.ledgers.opened(digest, len(self.bench.pool(lineage)))
        answered = tuple(propose(lineage, self.everything, number))
        if len(answered) > ALTERNATIVES:
            raise ChangeError(f"{len(answered)} alternatives in a round")
        for i in range(ALTERNATIVES):
            operations = answered[i] if i < len(answered) else None
            slot = Slot(number, i)
            if operations is None:
                self.ledgers = self.ledgers.register(digest, slot, self.number, self.end, None, ())
                continue
            found = unions(lineage, operations)
            refusal, whole, others = None, found.whole, found.others
            possible = {p.text: not self.bench.score(p.text, self.everything).contradictions
                        for p in (*others, *([whole] if whole else []))}
            if whole is not None and not possible[whole.text]:
                refusal = Refusal(CONTRADICTED, None, "the evidence at registration contradicts it")
                whole, others = None, ()
            self.ledgers = self.ledgers.register(
                digest, slot, self.number, self.end,
                None if whole is None else UnionOf(whole.sha256, whole.groups),
                [UnionOf(p.sha256, p.groups) if possible[p.text] else None for p in others])

            def kept(parts: Iterable[Part]) -> Tuple[Registered, ...]:
                return tuple(Registered(p.groups, _positional(p.operations, lineage), p.sha256)
                             for p in parts)
            self.registrations.append(Registration(
                digest, slot, self.number, self.end, found.groups,
                kept((*([whole] if whole else []), *(p for p in others if possible[p.text]))),
                refusal, kept(p for p in others if not possible[p.text])))

    # step 7: replacement
    def withdraw(self) -> None:
        """Open the withdrawal of at most one forced relaxation, the earliest that qualifies."""
        now = statuses(self.log)
        active = [e for e in self.log if e.kind != STATUS and now[e.number] in _ACTIVE]
        if self._contradicted(self.head, self.everything):
            return
        for a in active:
            if a.kind != CHANGE or a.category != F1:
                continue
            if any(now[e.number] != PERMANENT for e in active if e.number != a.number):
                continue
            if any(c.withdrawal_of == a.number for c in self.closures):
                continue
            rest = self.without(a)
            if rest.refused or self._contradicted(rest, self.everything):
                continue
            self._append(WITHDRAW, category=WITHDRAWAL, refers=a.number, details={
                "document": rest.sha256, "before": self.head.sha256,
                "status_before": now[a.number],
                "warranted_by": json.loads(a.details)["explains"], "explained_by_rest": True})
            return


def look(bench: Bench, unit: Unit, history: History, number: int, *,
         propose: Optional[Proposer] = None, missing: Sequence[Missing] = (),
         planning: Optional[Callable[[str], str]] = None) -> Transaction:
    """The steps 1 to 7 of a look on the evidence collected so far. `propose` is given when the
    trigger of a round holds; it is asked while the unit has a round and the arm a reserve.
    `missing` are the censored attempts of the unit. Nothing is changed in `unit`."""
    end = history.end
    if end < unit.boundary:
        raise ChangeError(f"the evidence ends at {end}, before the boundary {unit.boundary}")
    x = _Look(bench, unit, history, number, end, missing, planning)
    rolled = x.contradicted_changes()                                              # 1
    segment_closed = bool(x._contradicted(x.head, x.segment))                      # 2
    tests = not unit.closed and not segment_closed
    if tests and not rolled:
        rolled = x.reversed_change()                                               # 3
        if not rolled:
            x.confirm()                                                            # 4
    x.audit["trials"] = {str(e.number): [t.to_json() for t in x.trials(e)]
                         for e in x.provisional() if e.kind == WITHDRAW}
    status = x.force()                                                             # 5
    if status == CONSISTENT and not unit.closed:
        x.test()                                                                   # 6
        if propose is not None and x.ledgers.shares.proposals and x.ledgers.rounds < ROUNDS:
            x.ask(propose)
        x.withdraw()                                                               # 7
    moved = segment_closed or x.head.text != x.began.text
    return Transaction(unit, number, end, tuple(x.events), tuple(x.closures), x.ledgers,
                       tuple(x.registrations), x.head, end if moved else unit.boundary,
                       segment_closed, status, canonical_key(x.audit))


# ── 7. success and failure ──────────────────────────────────────────────────────────────────
def _first(t: Transaction, initial: str) -> Optional[FirstAdoption]:
    """The record of the first adoption after a published transaction."""
    first = t.before.first
    made = [e for e in t.events if e.kind == CHANGE]
    if first is None:
        if not made:
            return None
        return FirstAdoption(initial, tuple(str(e.number) for e in made),
                             all(e.category == TESTED for e in made), t.evidence_end,
                             retried=any(f.changes for f in t.before.failures))
    if first.confirmed is not None:
        return first
    verdict = next((e.status == PERMANENT for e in t.events if e.kind == STATUS
                    and str(e.refers) == first.changes[0]
                    and e.status in (PERMANENT, ROLLED_BACK, WITHDRAWN)), None)
    if verdict is not None:
        return replace(first, confirmed=verdict)
    return replace(first, restarted=True) if t.moved else first


def publish(bench: Bench, unit: Unit, transaction: Transaction) -> Unit:
    """The unit after the transaction's deployment succeeded."""
    _of(unit, transaction)
    return replace(unit, ledgers=transaction.ledgers, log=transaction.log,
                   boundary=transaction.boundary, closures=transaction.closures,
                   status=transaction.status,
                   first=_first(transaction, structure_digest(bench.origin.document())),
                   registrations=transaction.registrations)


def abort(unit: Unit, transaction: Transaction, reason: str) -> Unit:
    """The unit after the deployment failed (7.7): the log, the statuses, the boundary and the
    closures are those before the look; the registrations, the slots and the rounds that were
    spent stay spent, and the failure is recorded."""
    _of(unit, transaction)
    return replace(unit, ledgers=transaction.ledgers, registrations=transaction.registrations,
                   failures=unit.failures + (Failure(
                       transaction.look, reason,
                       sum(e.kind == CHANGE for e in transaction.events)),))


def decided(bench: Bench, transaction: Transaction) -> Dict[str, Any]:
    """What a look decided, for the record of its failure: the sha256 of the document before it, its
    events, and the sha256 of the document after each of them. An event whose document is another
    than the one before it is a structural change; so is a change that a later event of the same look
    takes back."""
    log = transaction.before.log
    after = [bench.project(log + transaction.events[:n]).sha256
             for n in range(len(transaction.events) + 1)]
    return {"head": after[0], "events": [e.to_json() for e in transaction.events],
            "documents": after[1:]}


def _of(unit: Unit, transaction: Transaction) -> None:
    if transaction.before != unit:
        raise ChangeError("the transaction was not made from this unit")


__all__ = [
    "Bench", "CHANGE", "CHANGES_PER_LOOK", "CONSISTENT", "ChangeError", "Closure", "Event",
    "Failure", "Log", "Missing", "PERMANENT", "PROVISIONAL", "Projection", "Proposer",
    "REPAIR_PENDING", "ROLLED_BACK", "Registered", "Registration", "STATUS", "SUPERSEDED",
    "SUPERSEDED_PROVISIONAL", "TRIALS", "Transaction", "Trials", "UNRESOLVED", "Unit",
    "WITHDRAW", "WITHDRAWN", "Weighed", "abort", "decided", "log_text", "look", "needed_groups", "publish",
    "signature", "stated", "statuses", "weigh",
]
