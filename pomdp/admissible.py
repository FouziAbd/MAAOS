"""Which repairs the closed loop may commit, and the repairs a contradiction forces (thesis phase
T15; ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 6).

    form_refusal     the admissibility table (6.2) on a patch: a `Refusal`, or None
    document_refusal the parameter rule (6.3) and the applicability rule on the complete documents
    admit            both, with `pomdp.patch.apply` between them: the one gate of every stage, the
                     sweep and every proposal
    pool             the members a sweep may weigh: the admissible splits and narrowings of a head
    forced_repair    the repair stage F takes (6.1): F1, a local stochastic relaxation, then F2,
                     an effect that makes a declared label give a post-state no label gives
    tested_refusal   the operations of category T (6.1), the only ones a proposal may hold
    unions           the groups of a proposed patch and its admissible unions (6.4)

A restriction (a form that takes a possibility from the model) is refused here whatever asks for
it. The one exception, the withdrawal of a forced relaxation, is not an operation and does not
come through this module (`pomdp.changes`).

A site is a case of a decision list or an entry of the hidden prior. An admissible patch leaves
the number of sites of every declared parameter as it was and names each new parameter at one
site, on the complete document and not operation by operation.

Standard library, `shared` and `pomdp` only. No result depends on the order of a set.
"""
from __future__ import annotations

import dataclasses
import itertools
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from shared.skill_ir import Bernoulli, Deterministic, Distribution

from pomdp.anytime import document_text, text_sha256
from pomdp.candidates import (
    NEW_PARAMETER,
    NEW_PRIOR,
    Candidate,
    candidates,
    outcome_labels,
    well_typed_effects,
    written_effects,
)
from pomdp.compile import observation_text
from pomdp.fit import SampleChecker, Transition
from pomdp.generation import accept, canonical_key
from pomdp.ground import State, state_text
from pomdp.patch import (
    AddEffect,
    AddParameter,
    AddPrecondition,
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
    distribution_from_json,
    operation_to_json,
)
from pomdp.score import Evidence, Record, Score, StartModel, score_document

Document = Mapping[str, Any]

# ── 1. the categories of a change and the reasons of a refusal ──────────────────────────────
F1 = "F1"                        # a local stochastic relaxation, forced
F2 = "F2"                        # an effect, forced
TESTED = "T"                     # a change that crossed
WITHDRAWAL = "W"                 # the withdrawal of an F1 repair (`pomdp.changes`)

RESTRICTION = "restriction"      # takes a possibility away: not tested here, T16
INERT = "inert"                  # no effect under the derived gate
OUTSIDE = "outside"              # not in the learner's set
PARAMETER_RULE = "parameter rule"
APPLICABILITY = "applicability"
NOT_APPLIED = "not applied"      # `pomdp.patch.apply` refuses it
CONTRADICTED = "contradicted"    # the evidence at registration contradicts it
FORCED_ONLY = "forced only"      # a form of F1 or F2: stage F takes it, stage T does not
REFUSALS = (RESTRICTION, INERT, OUTSIDE, PARAMETER_RULE, APPLICABILITY, NOT_APPLIED, CONTRADICTED,
            FORCED_ONLY)


@dataclass(frozen=True)
class Refusal:
    """Why a patch is not admissible: a kind of `REFUSALS`, the operation it is about (None: the
    whole) and a message."""
    kind: str
    operation: Optional[int]
    message: str

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "operation": self.operation, "message": self.message}


# ── 2. the admissibility table ──────────────────────────────────────────────────────────────
_RESTRICTIONS = (MergeCases, RemoveCase, WidenCase, RemoveEffect, AddPrecondition,
                 RemoveParameter)


def _case_lists(document: Document) -> Dict[str, List[Dict[str, Any]]]:
    """node -> its written cases."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for s in document["domain"]["skills"]:
        if s.get("outcome_cases"):
            out[f"{s['name']}/outcome"] = s["outcome_cases"]
        for channel, cases in (s.get("observation_cases") or {}).items():
            out[f"{s['name']}/observation/{channel}"] = cases
    return out


@lru_cache(maxsize=256)
def case_distributions(lineage: Lineage) -> Dict[Tuple[str, str], Distribution]:
    """(node, case id) -> the distribution the case has."""
    return {(node, case): distribution_from_json(c["distribution"])
            for node, cases in _case_lists(lineage.document()).items()
            for case, c in zip(lineage.ids(node), cases)}


def _named_refusal(i: int, new: Distribution, declared: FrozenSet[str]) -> Optional[Refusal]:
    """A probability is the name of a parameter the patch itself declares."""
    if not isinstance(new, Bernoulli):
        return None
    if not isinstance(new.p, str):
        return Refusal(OUTSIDE, i, f"the constant probability {new.p}")
    if new.p not in declared:
        return Refusal(PARAMETER_RULE, i, f"{new.p} is not a parameter this patch declares: its "
                                          f"sites would increase")
    return None


def form_refusal(lineage: Lineage, operations: Sequence[Operation]) -> Optional[Refusal]:
    """The first operation whose kind or form the table of 6.2 does not admit. A
    `set_distribution` is admitted in the F1 form only: from one label to a pair that holds it,
    with a new parameter."""
    declared = frozenset(op.name for op in operations if isinstance(op, AddParameter))
    made: Dict[str, Distribution] = {}           # the cases this patch has written
    for i, op in enumerate(operations):
        if isinstance(op, _RESTRICTIONS):
            return Refusal(RESTRICTION, i, f"{op.NAME} is a restriction: not tested, T16")
        if isinstance(op, RemovePrecondition):
            return Refusal(INERT, i, "the session does not attempt a call its head does not offer")
        if isinstance(op, (AddParameter, NarrowCase, AddEffect)):
            continue
        if isinstance(op, SplitCase):
            made[f"new:{i}"] = op.distribution
        elif isinstance(op, SetDistribution):
            old = made.get(op.case) or case_distributions(lineage).get((op.node, op.case))
            new = op.distribution
            if old is None:
                continue                         # no such case: `apply` says so
            if not (isinstance(old, Deterministic) and isinstance(new, Bernoulli)
                    and old.label in new.labels):
                return Refusal(RESTRICTION, i, "set_distribution replaces or drops a label, or a "
                                               "parameter: not tested, T16")
            made[op.case] = new
        else:
            return Refusal(OUTSIDE, i, f"{op.NAME} is not an operation of the learner")
        found = _named_refusal(i, op.distribution, declared)
        if found is not None:
            return found
    return None


def tested_refusal(operations: Sequence[Operation]) -> Optional[Refusal]:
    """The first operation of an admissible patch that is not of category T (6.1; project owner,
    2026-12-24): a tested change is a split or a narrowing, with the new parameters its cases
    name. An effect or a relaxation is taken when a contradiction forces it, by stage F."""
    for i, op in enumerate(operations):
        if not isinstance(op, (AddParameter, SplitCase, NarrowCase)):
            return Refusal(FORCED_ONLY, i, f"{op.NAME} is a forced repair and no tested change")
    return None


# ── 3. the rules on complete documents ──────────────────────────────────────────────────────
def sites(document: Document) -> "Counter[str]":
    """How many sites name each declared parameter (0 for one that nothing names)."""
    out: "Counter[str]" = Counter({p["name"]: 0 for p in document["domain"].get("parameters") or []})
    for cases in _case_lists(document).values():
        for c in cases:
            d = distribution_from_json(c["distribution"])
            if isinstance(d, Bernoulli) and isinstance(d.p, str):
                out[d.p] += 1
    out.update(h["p"]["parameter"] for h in document["problem"].get("hidden_prior") or []
               if "parameter" in h["p"])
    return out


def _preconditions(document: Document) -> Dict[str, FrozenSet[Tuple[str, str]]]:
    return {s["name"]: frozenset((sign, canonical_key(p))
                                 for sign in ("preconditions", "negative_preconditions")
                                 for p in s.get(sign) or [])
            for s in document["domain"]["skills"]}


def applicability_kept(before: Document, after: Document) -> bool:
    """No skill has a precondition it did not have: applicability does not shrink."""
    old = _preconditions(before)
    new = _preconditions(after)
    return set(old) == set(new) and all(new[s] <= old[s] for s in old)


def document_refusal(before: Document, after: Document) -> Optional[Refusal]:
    """The parameter rule (6.3) and the applicability rule, on the two complete documents."""
    old, new = sites(before), sites(after)
    for name, n in old.items():
        if new.get(name) != n:
            return Refusal(PARAMETER_RULE, None, f"{name} is named at {n} sites before the patch "
                                                 f"and at {new.get(name, 0)} after it")
    for name, n in new.items():
        if name not in old and n != 1:
            return Refusal(PARAMETER_RULE, None, f"the new parameter {name} is named at {n} "
                                                 f"sites, not at one")
    if not applicability_kept(before, after):
        return Refusal(APPLICABILITY, None, "a skill would apply in fewer states")
    return None


def admit(lineage: Lineage, operations: Sequence[Operation]) -> Union[Applied, Refusal]:
    """The patch applied to the lineage's document, or why it is not admissible."""
    refused = form_refusal(lineage, operations)
    if refused is not None:
        return refused
    try:
        applied = apply(lineage, operations)
    except PatchRefused as e:
        return Refusal(NOT_APPLIED, e.index, f"{e.reason}: {e}")
    refused = document_refusal(lineage.document(), applied.document())
    return applied if refused is None else refused


# ── 4. the pool of the sweep ────────────────────────────────────────────────────────────────
def pool(lineage: Lineage) -> Tuple[Candidate, ...]:
    """The candidates of the lineage's document that a sweep weighs: splits and narrowings that
    pass the table and the parameter rule, in the order of `pomdp.candidates.candidates`. A
    function of the document alone; the filter comes before any weight."""
    return tuple(c for c in candidates(lineage)
                 if any(isinstance(op, (SplitCase, NarrowCase)) for op in c.operations)
                 and form_refusal(lineage, c.operations) is None)


# ── 5. what a record asks of a model ────────────────────────────────────────────────────────
def record_text(record: Record) -> str:
    """A record as canonical text: an initial state, or a step."""
    if isinstance(record, Transition):
        return canonical_key({"pre": state_text(record.pre), "call": record.action,
                              "post": state_text(record.post), "seen": record.observation})
    return canonical_key({"initial": state_text(record)})


@dataclass(frozen=True)
class Factor:
    """A factor of a step's probability: the node, the case that selects the record (None when
    the skill has no written list there), its distribution, and the declared labels (symbols)
    that give what was recorded."""
    node: str
    case: Optional[str]
    distribution: Distribution
    gives: Tuple[str, ...]

    @property
    def zero(self) -> bool:
        """The factor has probability 0: a label with a named parameter has a positive one."""
        return not any(x in self.gives for x in self.distribution.labels)


class Reader:
    """The factors of a step under the document of a lineage."""

    def __init__(self, lineage: Lineage) -> None:
        self.lineage = lineage
        self.domain, self.problem = accept(lineage.document(), lineage.stamp)
        self._checker = SampleChecker(self.domain, self.problem)
        self._channels = self.domain.observation_channels
        self._combos = tuple(itertools.product(*(c.symbols for c in self._channels)))

    def _symbols(self, t: Transition) -> Optional[Tuple[str, ...]]:
        seen, names = self._checker.ref.visible(t.post), [c.name for c in self._channels]
        return next((x for x in self._combos if observation_text(seen, x, names) == t.observation),
                    None)

    def factors(self, t: Transition) -> Optional[Tuple[Factor, ...]]:
        """The outcome's factor, then one per channel in declaration order. None for a record
        that no label can explain: an unknown or an inapplicable call, a goal pre-state, an
        observation no symbols give."""
        g, ref = self._checker.g, self._checker.ref
        action = self._checker.actions.get(t.action)
        if action is None or g.is_goal(t.pre) or not ref.applicable(t.pre, action):
            return None
        symbols = self._symbols(t)
        if symbols is None:
            return None
        skill, binding = g.skill_of(action), g.binding(action)
        name, labels = str(skill.name), outcome_labels(skill)
        gives = tuple(x for x in labels if ref.apply(t.pre, action, x) == t.post)
        node = f"{name}/outcome"
        if len(skill.outcomes) >= 2:
            case = ref.first_case(t.pre, skill.outcome_cases, binding)
            out = [Factor(node, self._id(node, skill.outcome_cases, case), case.distribution,
                          gives)]
        else:
            out = [Factor(node, None, Deterministic(labels[0]), gives)]
        listed = {co.channel: co for co in skill.observation_cases}
        for channel, symbol in zip(self._channels, symbols):
            node, co = f"{name}/observation/{channel.name}", listed.get(channel.name)
            if co is None:
                out.append(Factor(node, None, Deterministic(channel.default), (symbol,)))
            else:
                seen = ref.first_case(t.post, co.cases, binding)
                out.append(Factor(node, self._id(node, co.cases, seen), seen.distribution,
                                  (symbol,)))
        return tuple(out)

    def _id(self, node: str, cases: Sequence[Any], case: Any) -> str:
        return self.lineage.ids(node)[next(i for i, c in enumerate(cases) if c is case)]

    def selects(self, pre: State, call: str, case: str) -> bool:
        """Whether an attempt of the call in the state selects the outcome case `case`: what is
        known of a record whose outcome could not be read."""
        action = self._checker.actions.get(call)
        ref = self._checker.ref
        if action is None or self._checker.g.is_goal(pre) or not ref.applicable(pre, action):
            return False
        skill = self._checker.g.skill_of(action)
        if len(skill.outcomes) < 2:
            return False
        found = ref.first_case(pre, skill.outcome_cases, self._checker.g.binding(action))
        return self._id(f"{skill.name}/outcome", skill.outcome_cases, found) == case

    def labels(self, node: str) -> Tuple[str, ...]:
        """The declared labels or symbols of a node, in declaration order."""
        name, kind, *channel = node.split("/")
        if kind == "outcome":
            return outcome_labels(next(s for s in self.domain.skills if str(s.name) == name))
        return tuple(next(c.symbols for c in self._channels if c.name == channel[0]))


# ── 6. the repairs a contradiction forces ───────────────────────────────────────────────────
@dataclass(frozen=True)
class Repair:
    """What stage F takes: the category, the operations, the document, the contradicted records
    (with multiplicity) before and after, the records it explains, and the keys of the repairs
    that explain as many (more than one: the canonical order chose)."""
    category: str
    operations: Tuple[Operation, ...]
    applied: Applied
    before: int
    after: int
    explains: Tuple[str, ...]
    tied: Tuple[str, ...]


def operations_key(operations: Sequence[Operation]) -> str:
    """The canonical JSON of the operations: the order of ties (`Candidate.key`)."""
    return canonical_key([operation_to_json(op) for op in operations])


def fresh_names(declared: AbstractSet[str], count: int) -> Tuple[str, ...]:
    """The first `count` free names `learned_<n>`."""
    free = (f"{NEW_PARAMETER}{n}" for n in itertools.count(1))
    return tuple(itertools.islice((x for x in free if x not in declared), count))


def relaxations(reader: Reader, score: Score) -> Tuple[Tuple[Operation, ...], ...]:
    """The F1 repairs: for each contradicted step, on every factor that has probability 0, from
    the one label of the selecting case to a pair of it and a declared label that gives the
    record, each pair with a new Beta(1, 1) parameter. A step with a zero factor that has no such
    pair has no F1 repair."""
    declared = frozenset(p.name for p in reader.domain.parameters)
    found: Dict[str, Tuple[Operation, ...]] = {}
    for r, _, _ in score.contradicted_records():
        record = score.evidence.records[r]
        factors = reader.factors(record) if isinstance(record, Transition) else None
        if factors is None:
            continue
        zero = [f for f in factors if f.zero]
        if not zero or any(f.case is None or not isinstance(f.distribution, Deterministic)
                           for f in zero):
            continue
        names = fresh_names(declared, len(zero))
        for choice in itertools.product(*(f.gives for f in zero)):
            operations: List[Operation] = []
            for f, label, name in zip(zero, choice, names):
                assert f.case is not None and isinstance(f.distribution, Deterministic)
                pair = sorted((f.distribution.label, label), key=reader.labels(f.node).index)
                operations += [AddParameter(name, NEW_PRIOR),
                               SetDistribution(f.node, f.case, Bernoulli(name, *pair))]
            found.setdefault(operations_key(operations), tuple(operations))
    return tuple(found[key] for key in sorted(found))


def effects(reader: Reader, score: Score) -> Tuple[Tuple[Operation, ...], ...]:
    """The F2 repairs: an effect whose addition makes a declared label give the post-state of a
    contradicted step that no label gives."""
    unmatched: Dict[str, List[Transition]] = {}
    for r, _, _ in score.contradicted_records():
        record = score.evidence.records[r]
        factors = reader.factors(record) if isinstance(record, Transition) else None
        if factors is not None and not factors[0].gives:
            assert isinstance(record, Transition)
            unmatched.setdefault(factors[0].node.split("/")[0], []).append(record)
    out = []
    for skill in reader.domain.skills:
        name = str(skill.name)
        if name not in unmatched:
            continue
        held = set(written_effects(skill))
        for e in well_typed_effects(reader.domain, skill):
            if e in held or dataclasses.replace(e, positive=not e.positive) in held:
                continue
            operation = AddEffect(name, e.outcome, e.positive, e.literal)
            try:
                after = Reader(_after(reader.lineage, (operation,)))
            except PatchRefused:
                continue
            for t in unmatched[name]:
                factors = after.factors(t)
                if factors is not None and factors[0].gives:
                    out.append((operation,))
                    break
    return tuple(sorted(out, key=operations_key))


def _after(lineage: Lineage, operations: Sequence[Operation]) -> Lineage:
    """The lineage a patch would lead to."""
    return commit(lineage, apply(lineage, operations), PatchStamp("0", "t15"))


def forced_repair(start: StartModel, evidence: Evidence, lineage: Lineage,
                  closed: Callable[[Sequence[Operation]], bool] = lambda _: False
                  ) -> Optional[Repair]:
    """The repair stage F takes on a head that contradicts a record: the F1 repair that leaves
    fewest contradicted records, or, when none lowers their number, the F2 repair that does; ties
    by canonical order. None when no repair lowers it. `closed` names the changes that were
    rolled back in this unit."""
    current = score_document(start, evidence, lineage.document())
    reader = Reader(lineage)
    for category, listed in ((F1, relaxations), (F2, effects)):
        found = []
        for operations in listed(reader, current):
            if closed(operations):
                continue
            applied = admit(lineage, operations)
            if isinstance(applied, Refusal):
                continue
            score = score_document(start, evidence, applied.document())
            if score.contradictions < current.contradictions:
                found.append((score.contradictions, operations_key(operations), operations,
                              applied, score))
        if found:
            after, _, operations, applied, score = min(found, key=lambda x: x[:2])
            gone = current.contradicted & ~score.contradicted
            return Repair(category, operations, applied, current.contradictions, after,
                          tuple(record_text(evidence.records[r]) for r in evidence.indices(gone)),
                          tuple(x[1] for x in sorted(found, key=lambda x: x[:2])
                                if x[0] == after))
    return None


# ── 7. the groups of a proposed patch ───────────────────────────────────────────────────────
_LOCAL = re.compile(r"new:(0|[1-9][0-9]*)")
_REFERENCES = ("case", "keep", "drop", "id", "before")


def _names_local(op: Operation) -> Tuple[int, ...]:
    """The operations of the patch whose new case this one names."""
    made = (_LOCAL.fullmatch(str(getattr(op, f, ""))) for f in _REFERENCES)
    return tuple(int(m.group(1)) for m in made if m)


def _names_parameter(op: Operation) -> Optional[str]:
    """The parameter this operation uses (or removes)."""
    if isinstance(op, RemoveParameter):
        return op.name
    d = getattr(op, "distribution", None)
    return d.p if isinstance(d, Bernoulli) and isinstance(d.p, str) else None


def select(operations: Sequence[Operation], chosen: Sequence[int], declared: AbstractSet[str]
           ) -> Tuple[Operation, ...]:
    """The chosen operations as a patch of its own: `new:<i>` for the place operation i now has,
    and the new parameters under the first free names, in the order they are declared, which is
    how the sweep names them."""
    keep = sorted(chosen)
    place = {old: new for new, old in enumerate(keep)}
    names = [op.name for op in (operations[i] for i in keep) if isinstance(op, AddParameter)]
    rename = dict(zip(names, fresh_names(declared, len(names))))
    out: List[Operation] = []
    for op in (operations[i] for i in keep):
        changed: Dict[str, Any] = {}
        for f in _REFERENCES:
            local = _LOCAL.fullmatch(str(getattr(op, f, "")))
            if local and int(local.group(1)) in place:
                changed[f] = f"new:{place[int(local.group(1))]}"
        if isinstance(op, (AddParameter, RemoveParameter)):
            changed["name"] = rename.get(op.name, op.name)
        d = getattr(op, "distribution", None)
        if isinstance(d, Bernoulli) and isinstance(d.p, str):
            changed["distribution"] = dataclasses.replace(d, p=rename.get(d.p, d.p))
        out.append(dataclasses.replace(op, **changed) if changed else op)
    return tuple(out)


@dataclass(frozen=True)
class Group:
    """A connected component of a patch, by the places of its operations, and why it is dropped."""
    operations: Tuple[int, ...]
    refusal: Optional[Refusal]


@dataclass(frozen=True)
class Part:
    """An admissible union of groups: the groups by number, its patch and the document it gives."""
    groups: Tuple[int, ...]
    operations: Tuple[Operation, ...]
    text: str

    @property
    def sha256(self) -> str:
        return text_sha256(self.text)


@dataclass(frozen=True)
class Unions:
    """The groups of an alternative, dropped ones included, and the admissible unions of the
    others: the one of all of them (`whole`, None when it is not admissible) and the rest, which
    are smaller unions, in a fixed order."""
    groups: Tuple[Group, ...]
    whole: Optional[Part]
    others: Tuple[Part, ...]


def _components(count: int, links: Sequence[Tuple[int, int]]) -> List[Tuple[int, ...]]:
    owner = list(range(count))
    for a, b in links:
        x, y = owner[a], owner[b]
        owner = [min(x, y) if o in (x, y) else o for o in owner]
    return [tuple(i for i in range(count) if owner[i] == o) for o in sorted(set(owner))]


def _applies(lineage: Lineage, operations: Sequence[Operation]) -> Optional[PatchRefused]:
    try:
        apply(lineage, operations)
    except PatchRefused as e:
        return e
    return None


def dependency_groups(lineage: Lineage, operations: Sequence[Operation]) -> List[Tuple[int, ...]]:
    """The connected components of dependency of a patch that applies: an operation names a case
    or a parameter another creates, or `apply` refuses the rest without it. A refusal is about
    the operation it names; one that names none links the group to the groups without which the
    rest does apply, or to all when there is none."""
    declared = {op.name: i for i, op in enumerate(operations) if isinstance(op, AddParameter)}
    links = [(i, j) for i, op in enumerate(operations) for j in _names_local(op)
             if j < len(operations)]
    links += [(i, declared[p]) for i, p in enumerate(map(_names_parameter, operations))
              if p in declared]
    names = frozenset(p["name"] for p in lineage.document()["domain"].get("parameters") or [])
    while True:
        found = _components(len(operations), links)
        more: List[Tuple[int, int]] = []
        for group in found if len(found) > 1 else []:
            rest = [i for i in range(len(operations)) if i not in group]
            refused = _applies(lineage, select(operations, rest, names))
            if refused is None:
                continue
            if refused.index is not None and refused.index < len(rest):
                more.append((group[0], rest[refused.index]))
                continue
            needs = [g for g in found if g != group and _applies(lineage, select(
                operations, [i for i in rest if i not in g], names)) is None]
            more += [(group[0], g[0]) for g in needs or [g for g in found if g != group]]
        if not more:
            return found
        links += more


def unions(lineage: Lineage, operations: Sequence[Operation]) -> Unions:
    """The groups and the admissible unions of a proposed patch on the lineage's document. A
    group that holds an inadmissible operation or one that is not of category T, or whose document
    breaks the parameter rule, is dropped with the reason; what is left is judged as complete
    documents."""
    names = frozenset(p["name"] for p in lineage.document()["domain"].get("parameters") or [])
    refused = _applies(lineage, operations)
    if refused is not None:
        whole = Refusal(NOT_APPLIED, refused.index, f"{refused.reason}: {refused}")
        return Unions((Group(tuple(range(len(operations))), whole),), None, ())
    groups = []
    for members in dependency_groups(lineage, operations):
        patch = select(operations, members, names)
        found = admit(lineage, patch)
        # a group that applies only beside another one is judged in the unions
        groups.append(Group(members, found if isinstance(found, Refusal)
                            and found.kind != NOT_APPLIED else tested_refusal(patch)))
    left = [k for k, g in enumerate(groups) if g.refusal is None]
    parts: List[Part] = []
    for size in range(len(left), 0, -1):
        for chosen in itertools.combinations(left, size):
            patch = select(operations, [i for k in chosen for i in groups[k].operations], names)
            found = admit(lineage, patch)
            if isinstance(found, Applied) and found.text != lineage.text:
                parts.append(Part(chosen, patch, document_text(found.document())))
    whole_part = next((p for p in parts if len(p.groups) == len(left)), None)
    return Unions(tuple(groups), whole_part, tuple(p for p in parts if p is not whole_part))


__all__ = [
    "APPLICABILITY", "CONTRADICTED", "F1", "F2", "FORCED_ONLY", "Factor", "Group", "INERT",
    "NOT_APPLIED", "OUTSIDE", "PARAMETER_RULE", "Part", "REFUSALS", "RESTRICTION", "Reader",
    "Refusal", "Repair", "TESTED", "Unions", "WITHDRAWAL", "admit", "applicability_kept",
    "case_distributions", "dependency_groups", "document_refusal", "effects", "forced_repair",
    "form_refusal", "fresh_names", "operations_key", "pool", "record_text", "relaxations",
    "select", "sites", "tested_refusal", "unions",
]
