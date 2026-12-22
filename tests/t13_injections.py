"""Phase T13: the injections by rule (not a test module).

ADR `docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decision 10. From a true document,
every removal of one written dependency:

    R1   every occurrence, of either sign, of one atom on one outcome or observation node; a
         conditional case that is left without atoms is removed, and so is a parameter that the
         removal leaves unused
    R2   one precondition, positive or negative
    R3   one effect

A removal is kept when `check_document` (against the true document's interface, so the rules G1
to G3 included) and `accept` pass. It is meaning-preserving when it is family-equivalent to the
true document (`tests.t13_eval.compare_families`) and meaning-changing otherwise.

The known cases are J1, J2, W1 to W9, P1 and P2 of `tests.t11_runs` and T10's wedge mechanism
(`tests.t10_repair.control_document`). A removal is KNOWN when its document is the document of a
known case, or when it removes an outcome dependency that the control document of the wedge
mechanism removes or changes: the cases of that outcome node that test the atom are not the same
in the control document as in the true one. `Removal.known_by` gives the case and the ground
(`document` or `mechanism`). This rule gives the set A that gate G-L states in words: two mirror
pairs of corridor atoms and six effects.

`Removal.overlaps` is a broader reading, reported beside it and used for no gate: the known cases
that remove this element together with others (an element of the true document that the known
case's document does not hold, and the documents differ).
"""
from __future__ import annotations

import copy
import functools
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple

from pomdp.generation import accept, canonical_key, check_document, interface_of
from pomdp.patch import LOAD_STAMP
from tests import t10_repair, t11_runs
from tests.t13_eval import FamilyComparison, compare_families

R1, R2, R3 = "R1", "R2", "R3"
Json = Dict[str, Any]
#: An element: its kind and its address. `("dependency", node, atom)`, `("precondition", skill,
#: sign, literal)`, `("effect", skill, outcome, sign, literal)`; atoms and literals as text.
Element = Tuple[str, ...]


def sha(document: Mapping[str, Any]) -> str:
    """The sha256 of the canonical JSON of a document (as the pins of `tests.t12_corpus`)."""
    return hashlib.sha256(canonical_key(document).encode("utf-8")).hexdigest()


# ── the elements of a written document ──────────────────────────────────────────────────────
def _text(literal: Mapping[str, Any]) -> str:
    return f"{literal['name']}({','.join(literal.get('args', []))})"


def _bare(atom: Mapping[str, Any]) -> str:
    return "=".join(atom["equals"]) if "equals" in atom else _text(atom["literal"])


def _lists(document: Json) -> List[Tuple[str, Json, Any, List[Json]]]:
    """(node, container, key, cases) of every written decision list."""
    out: List[Tuple[str, Json, Any, List[Json]]] = []
    for s in document["domain"]["skills"]:
        if s.get("outcome_cases"):
            out.append((f"{s['name']}/outcome", s, "outcome_cases", s["outcome_cases"]))
        for channel, cases in (s.get("observation_cases") or {}).items():
            out.append((f"{s['name']}/observation/{channel}", s["observation_cases"], channel,
                        cases))
    return out


def _effect_groups(skill: Json) -> List[Tuple[str, List[Json]]]:
    return ([(o["label"], o["effects"]) for o in skill.get("outcomes") or []]
            or [(skill["outcome_label"], skill.get("effects") or [])])


def _named(document: Json) -> FrozenSet[str]:
    """The parameters a probability names."""
    found = [c["distribution"]["bernoulli"]["p"]["parameter"] for _, _, _, cases in
             _lists(document) for c in cases if "bernoulli" in c["distribution"]]
    found += [h["p"]["parameter"] for h in document["problem"].get("hidden_prior") or []]
    return frozenset(found)


def _sign(positive: bool) -> str:
    return "+" if positive else "-"


def elements(document: Mapping[str, Any]) -> FrozenSet[Element]:
    """The written dependencies, preconditions and effects of a document."""
    doc: Json = dict(document)
    out: List[Element] = [("dependency", node, _bare(a)) for node, _, _, cases in _lists(doc)
                          for c in cases for a in c["when"]]
    for s in doc["domain"]["skills"]:
        out += [("precondition", s["name"], sign, _text(p))
                for sign, key in (("+", "preconditions"), ("-", "negative_preconditions"))
                for p in s.get(key) or []]
        out += [("effect", s["name"], label, _sign(e["positive"]), _text(e["predicate"]))
                for label, effects in _effect_groups(s) for e in effects]
    return frozenset(out)


# ── the rule ────────────────────────────────────────────────────────────────────────────────
def _removals(true: Json) -> Iterator[Tuple[str, Element, Json]]:
    """(rule, removed element, document) for every written element, in document order."""
    before = _named(true)
    for n, (node, _, _, listed) in enumerate(_lists(true)):
        for atom in dict.fromkeys(_bare(a) for c in listed for a in c["when"]):
            doc = copy.deepcopy(true)
            _, container, key, cases = _lists(doc)[n]
            left = []
            for c in cases:
                when = [a for a in c["when"] if _bare(a) != atom]
                if when or not c["when"]:                 # a case that lost its last atom goes
                    left.append(dict(c, when=when))
            container[key] = left
            gone = before - _named(doc)
            if gone:
                doc["domain"]["parameters"] = [q for q in doc["domain"]["parameters"]
                                               if q["name"] not in gone]
            yield R1, ("dependency", node, atom), doc
    for i, s in enumerate(true["domain"]["skills"]):
        for sign, key in (("+", "preconditions"), ("-", "negative_preconditions")):
            for k, p in enumerate(s.get(key) or []):
                doc = copy.deepcopy(true)
                del doc["domain"]["skills"][i][key][k]
                yield R2, ("precondition", s["name"], sign, _text(p)), doc
    for i, s in enumerate(true["domain"]["skills"]):
        for j, (label, effects) in enumerate(_effect_groups(s)):
            for k, e in enumerate(effects):
                doc = copy.deepcopy(true)
                del _effect_groups(doc["domain"]["skills"][i])[j][1][k]
                yield R3, ("effect", s["name"], label, _sign(e["positive"]),
                           _text(e["predicate"])), doc


@dataclass(frozen=True)
class Removal:
    """One removal by the rule: its element, its document and sha256, how it compares with the true
    document, the known cases it repeats, each with the ground, and the known cases that remove its
    element together with others."""
    rule: str
    element: Element
    document: Json
    sha256: str
    comparison: FamilyComparison
    known_by: Tuple[Tuple[str, str], ...]
    overlaps: Tuple[str, ...]

    @property
    def id(self) -> str:
        return f"{self.rule}:{':'.join(self.element[1:])}"

    @property
    def changing(self) -> bool:
        """Meaning-changing: not family-equivalent to the true document."""
        return not self.comparison.family

    @property
    def known(self) -> bool:
        return bool(self.known_by)


@dataclass(frozen=True)
class NotKept:
    """A removal whose document is refused, with the first reason."""
    rule: str
    element: Element
    reason: str


DOCUMENT, MECHANISM = "document", "mechanism"
WEDGE_MECHANISM = "T10-mechanism"


@dataclass(frozen=True)
class _Known:
    """A known case: the sha256 of its document, the elements of the true document it does not
    hold and, for the wedge mechanism, the outcome dependencies it removes or changes."""
    name: str
    sha256: str
    gone: FrozenSet[Element]
    touched: FrozenSet[Element]


def _outcome_cases(document: Json) -> Dict[Element, List[Json]]:
    """Each outcome dependency with the cases that test it."""
    out: Dict[Element, List[Json]] = {}
    for node, _, key, cases in _lists(document):
        if key == "outcome_cases":
            for c in cases:
                for atom in dict.fromkeys(_bare(a) for a in c["when"]):
                    out.setdefault(("dependency", node, atom), []).append(c)
    return out


@functools.lru_cache(maxsize=None)
def _known(domain: str) -> Tuple[_Known, ...]:
    """The known cases of a door domain."""
    cases = [(i.id, t11_runs.injection_document(i.id)) for i in t11_runs.INJECTIONS
             if i.domain == domain]
    if domain == t11_runs.WEDGE:
        cases.append((WEDGE_MECHANISM, t10_repair.control_document()))
    true = t11_runs.true_document(domain)
    tests = _outcome_cases(true)
    out = []
    for name, doc in cases:
        now = _outcome_cases(doc)
        touched = (frozenset(e for e, listed in tests.items() if now.get(e) != listed)
                   if name == WEDGE_MECHANISM else frozenset())
        out.append(_Known(name, sha(doc), elements(true) - elements(doc), touched))
    return tuple(out)


def removals(true: Mapping[str, Any], door: Optional[str] = None
             ) -> Tuple[Tuple[Removal, ...], Tuple[NotKept, ...]]:
    """Every removal from a true document: those kept, in document order (R1, then R2, then R3),
    and those refused. `door` names the door domain whose known cases apply; a generated model
    has none."""
    interface = interface_of(*accept(true, LOAD_STAMP))
    known = _known(door) if door is not None else ()
    kept, refused = [], []
    for rule, element, doc in _removals(dict(true)):
        problems = check_document(doc, interface)
        try:
            accept(doc, LOAD_STAMP)
        except Exception as e:                   # whatever the IR raises is its verdict
            problems = problems + [f"{type(e).__name__}: {e}"]
        if problems:
            refused.append(NotKept(rule, element, problems[0]))
            continue
        digest = sha(doc)
        by = tuple((k.name, DOCUMENT if digest == k.sha256 else MECHANISM) for k in known
                   if digest == k.sha256 or element in k.touched)
        overlaps = tuple(k.name for k in known if element in k.gone and digest != k.sha256)
        kept.append(Removal(rule, element, doc, digest, compare_families(true, doc), by,
                            overlaps))
    return tuple(kept), tuple(refused)
