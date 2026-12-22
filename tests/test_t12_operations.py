"""T12 S2b (ADR T12, decision 7 and Amendment 6): the operations on a skill and on the model.

Part one, first step (the brief's Addendum 2): the written form of an origin covers every list
an operation of decision 7 addresses or compares (the precondition, negative-precondition and
effect lists, the outcomes, `depends_on`, the parameters and the hidden prior), measured over
the stored, base and injected documents before any operation is written.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import json
import unittest
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pomdp import patch as P
from pomdp.generation import Stamp, accept, interface_of
from pomdp.graph import build_graph
from shared.skill_ir import (
    Bernoulli,
    BetaPrior,
    Deterministic,
    Effect,
    HiddenPrior,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
)
from shared.versioning import ModelVersion
from tests import t11_runs as R
from tests import t12_corpus as C

T10_STAMP = Stamp(ModelVersion(0, "r"), "r")
STAMP = P.PatchStamp("t12-test", "the T12 operations test")


def _skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _flagged() -> Dict[str, Any]:
    """G8 with two zero-arity predicates declared: `flag` (observable) and `stuck` (hidden)."""
    doc = C.base_document("G8")
    doc["domain"]["predicates"] += [
        {"name": "flag", "param_types": [], "fluent": True},
        {"name": "stuck", "param_types": [], "fluent": True, "observable": False}]
    return doc


def _zero(form: str, name: str = "flag") -> Dict[str, Any]:
    """A literal of a zero-arity predicate, written without `args` ("bare") or with `[]`."""
    return {"name": name} if form == "bare" else {"name": name, "args": []}


#: Per list: how a built origin holds one element written in the two forms, and the place the
#: refusal names.
ROWS: Dict[str, Callable[[Dict[str, Any], str], None]] = {
    "Nudge preconditions#0": lambda d, f: _skill(d, "Nudge")["preconditions"].append(
        _zero(f)),
    "Nudge negative_preconditions#0": lambda d, f: _skill(d, "Nudge").update(
        negative_preconditions=[_zero(f)]),
    "Peek effects#0": lambda d, f: _skill(d, "Peek")["effects"].append(
        {"predicate": _zero(f), "positive": True}),
    "Nudge outcomes#1": lambda d, f: _skill(d, "Nudge")["outcomes"][1]["effects"].append(
        {"predicate": _zero(f), "positive": True}),
    "Nudge depends_on#3": lambda d, f: _skill(d, "Nudge").update(depends_on=[
        {"name": "vey", "args": ["*", "*"]}, {"name": "tusk", "args": ["*"]},
        {"name": "rask", "args": ["*"]}, _zero(f)]),
    "domain parameters#0": lambda d, f: d["domain"]["parameters"][0]["prior"].update(
        beta=["2/2", "1"] if f == "bare" else ["1", "1"]),
    "problem hidden_prior#1": lambda d, f: d["problem"]["hidden_prior"].append(
        {"literal": _zero(f, "stuck"), "p": {"parameter": "zeta"}}),
}


class TestWrittenFormOfEveryList(unittest.TestCase):
    """Addendum 2: an element not in the written form is refused `not_canonical` at open."""

    def test_each_list(self) -> None:
        for place, hold in ROWS.items():
            with self.subTest(place=place):
                bare = _flagged()
                hold(bare, "bare")
                with self.assertRaises(P.PatchRefused) as e:
                    P.open_lineage(bare)
                self.assertEqual((e.exception.reason, e.exception.index),
                                 (P.NOT_CANONICAL, None), e.exception.message)
                self.assertTrue(e.exception.message.startswith(place + ":"),
                                e.exception.message)
                self.assertIn("written_document(*accept(document))", e.exception.message)
                written = _flagged()
                hold(written, "written")
                lineage = P.open_lineage(written)
                self.assertEqual(lineage.text, P.open_lineage(
                    P.written_document(*accept(bare, T10_STAMP))).text)
        self.assertEqual(len(ROWS), 7)

    def test_an_element_that_does_not_parse(self) -> None:
        """An element the IR loads and this module's parse refuses is named too."""
        doc = _flagged()
        _skill(doc, "Nudge")["outcomes"][1]["effects"].append(
            {"predicate": {"name": "flag", "args": []}, "positive": True})
        P.open_lineage(doc)
        self.assertEqual(P._written_differs({"predicate": {"name": "flag"}, "positive": 1},
                                            P._effect_form),
                         "bad effect {'predicate': {'name': 'flag'}, 'positive': 1}")

    def test_measured_over_the_documents(self) -> None:
        """By rule: every element of every addressed list of the 1,010 stored, 14 base and 13
        injected documents is the canonical JSON of its parse; opening refuses none of them
        `not_canonical` (the 27 stored ones S2a refuses stay `existing_check`)."""
        groups = {"stored": [d for _, d in C.stored_documents()],
                  "base": [C.base_document(b) for b in C.FULL_BASES],
                  "injected": [R.injection_document(i.id) for i in R.INJECTIONS]}
        elements: collections.Counter = collections.Counter()
        opened: Dict[str, collections.Counter] = {}
        for group, docs in groups.items():
            opened[group] = collections.Counter()
            for doc in docs:
                for s in doc["domain"]["skills"]:
                    for key, form in P._SKILL_LISTS:
                        for element in s.get(key) or []:
                            self.assertEqual(form(element), element)
                            elements[key] += 1
                for key, part, form in P._MODEL_LISTS:
                    for element in doc[part].get(key) or []:
                        self.assertEqual(form(element), element)
                        elements[key] += 1
                try:
                    P.open_lineage(doc)
                    opened[group]["open"] += 1
                except P.PatchRefused as e:
                    opened[group][e.reason] += 1
        self.assertEqual({g: len(d) for g, d in groups.items()},
                         {"stored": 1010, "base": 14, "injected": 13})
        self.assertEqual({g: dict(c) for g, c in opened.items()},
                         {"stored": {"open": 983, "existing_check": 27}, "base": {"open": 14},
                          "injected": {"open": 13}})
        self.assertEqual(set(elements), {k for k, _ in P._SKILL_LISTS} - {"depends_on"}
                         | {k for k, _, _ in P._MODEL_LISTS})
        _REPORT["elements per list"] = dict(elements)

    def test_injected_documents_are_the_stored_ones(self) -> None:
        """The thirteen injected documents rebuilt have the stored `document_sha256`."""
        stored = json.loads((R.INJECTIONS_FILE).read_text())
        want = {ident: row["document_sha256"] for ident, row in stored["candidates"].items()}
        self.assertEqual(len(want), 13)
        for i in R.INJECTIONS:
            with self.subTest(ident=i.id):
                self.assertEqual(R.sha(copy.deepcopy(R.injection_document(i.id))), want[i.id])


# ── helpers: the expected side is the tracker (`tests/t12_corpus.py`), a literal, or T10 ────
def _pred(name: str, *args: str) -> Predicate:
    return Predicate(name, tuple(args))


def _lit(name: str, *args: str, positive: bool = True) -> LiftedLiteral:
    return LiftedLiteral(Predicate(name, tuple(args)), positive)


def _js(ops: Sequence[Any]) -> List[Dict[str, Any]]:
    return [P.operation_to_json(op) for op in ops]


def tombstones_kept(case: unittest.TestCase, before: P.Lineage, after: P.Lineage) -> None:
    """R1, the rule on the lineage: after an operation and its committed inverse, every
    tombstone of `before` is still there with the same node, content and follower (its `entry`
    may differ; `merged_into` and `dropped` are not compared). `merged_into` is read: a
    `restore_case` reads it to choose the inverse it returns (a merge or a removal), and a
    `replace_skill` with `ids` and its inverse lose it (ADR T12 Amendment 7, point 1); the bytes
    and the ids of a later restoration are the same either way
    (`TestIdsNameARetiredList.test_a_merge_tombstone_through_a_replace`). `dropped` is read by
    no operation."""
    now = {t.id: t for t in after.retired}
    for t in before.retired:
        case.assertIn(t.id, now)
        case.assertEqual((now[t.id].node, now[t.id].content, now[t.id].followed_by),
                         (t.node, t.content, t.followed_by), t.id)


def _tracked(lineage: P.Lineage) -> C.Tracker:
    """The tracker at the lineage's head: its origin, then every committed entry as JSON."""
    t = C.Tracker(lineage.origin())
    for e in lineage.entries:
        assert t.step(_js(e.operations))
    return t


def _interface(lineage: P.Lineage) -> Dict[str, Any]:
    return interface_of(*accept(lineage.origin(), T10_STAMP))


class Checks(unittest.TestCase):
    """The assertions of items 6, 7, 9 and 10 on one accepted patch, against the tracker."""

    def refused(self, lineage: P.Lineage, ops: Sequence[Any], reason: str,
                index: Optional[int] = 0) -> P.PatchRefused:
        frozen = copy.deepcopy(lineage)
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(lineage, tuple(ops))
        self.assertEqual((e.exception.reason, e.exception.index), (reason, index),
                         e.exception.message)
        self.assertEqual(lineage, frozen)
        return e.exception

    def accepted(self, lineage: P.Lineage, ops: Sequence[Any]) -> Tuple[P.Applied, P.Lineage]:
        """Apply, compare with the tracker, commit, commit the inverse and compare again: the
        bytes, the graph and the live ids come back, the log is two entries longer."""
        ops = tuple(ops)
        tracker = _tracked(lineage)
        frozen = copy.deepcopy(lineage)
        res = P.apply(lineage, ops)
        self.assertEqual(lineage, frozen)                       # a rollback leaves nothing
        following = tracker.copy()
        self.assertTrue(following.step(_js(ops)))
        self.assertEqual(res.text, C.json_key(following.doc))
        self.assertTrue(C.t10_accepts(following.doc, _interface(lineage)))
        self.assertEqual(res.entry, following.head)
        self.assertEqual(res.id_map.created, tuple(following.created))
        self.assertEqual(res.id_map.retired, tuple(following.retired_now))
        self.assertEqual(res.id_map.restored, tuple(following.restored))
        self.assertEqual(res.changes_structure,
                         C.restated_structure(following.doc)
                         != C.restated_structure(lineage.document()))
        one = P.commit(lineage, res, STAMP)
        C.same_as_tracker(self, one, following)
        undo = P.apply(one, res.inverse)
        two = P.commit(one, undo, STAMP)
        self.assertEqual(two.text, lineage.text)
        self.assertEqual(two.live, lineage.live)
        tombstones_kept(self, lineage, two)
        self.assertEqual(build_graph(*accept(two.document(), T10_STAMP)).to_json(),
                         build_graph(*accept(lineage.document(), T10_STAMP)).to_json())
        self.assertEqual(len(two.entries), len(lineage.entries) + 2)
        self.assertEqual(two.entries[-2], one.entries[-1])
        self.assertNotEqual(two.head, lineage.head)
        for c in following.touched:
            self.assertEqual(two.history_of(c)[-2:], (res.entry, undo.entry))
        back = following.copy()
        self.assertTrue(back.step(_js(res.inverse)))
        C.same_as_tracker(self, two, back)
        data = json.loads(json.dumps(P.lineage_to_json(two)))
        self.assertEqual(P.lineage_from_json(lineage.origin(), data), two)
        return res, one


def _origin(base: str = "G8", edit: Optional[Callable[[Dict[str, Any]], None]] = None
            ) -> P.Lineage:
    doc = C.base_document(base)
    if edit is not None:
        edit(doc)
    return P.open_lineage(doc)


def _peek(doc: Dict[str, Any]) -> Dict[str, Any]:
    return _skill(doc, "Peek")


# ── (a) preconditions ───────────────────────────────────────────────────────────────────────
class TestPreconditions(Checks):

    def test_add_and_remove(self) -> None:
        g8 = _origin()
        res, one = self.accepted(g8, (P.AddPrecondition("Peek", True, _pred("vey", "w", "zel1"),
                                                        0),))
        self.assertEqual(_peek(res.document())["preconditions"],
                         [{"name": "vey", "args": ["w", "zel1"]}, {"name": "tusk", "args": ["w"]}])
        self.assertEqual(res.inverse, (P.RemovePrecondition("Peek", True,
                                                            _pred("vey", "w", "zel1")),))
        self.assertEqual(one.history_of("Peek/precondition/+vey(w,zel1)"), (res.entry,))
        self.assertEqual(one.history_of("Peek/precondition/+tusk(w)"), ())
        self.assertEqual(res.id_map, P.IdMap(tuple(c for _, ids in g8.live for c in ids),
                                             (), (), ()))
        # into the absent negative list: the key is created, the inverse drops it
        res, _ = self.accepted(g8, (P.AddPrecondition("Peek", False, _pred("vey", "*", "zel1")),))
        self.assertEqual(_peek(res.document())["negative_preconditions"],
                         [{"name": "vey", "args": ["*", "zel1"]}])
        self.assertEqual(res.inverse, (P.RemovePrecondition(
            "Peek", False, _pred("vey", "*", "zel1"), ("negative_preconditions",)),))
        # a removal that empties the required list leaves it empty
        res, _ = self.accepted(g8, (P.RemovePrecondition("Peek", True, _pred("tusk", "w")),))
        self.assertEqual(_peek(res.document())["preconditions"], [])
        self.assertEqual(res.inverse, (P.AddPrecondition("Peek", True, _pred("tusk", "w"), 0),))
        # the jam model: a negative precondition removed, with and without its key
        jam = _origin("jam")
        star = _pred("at", "*", "place")
        res, _ = self.accepted(jam, (P.RemovePrecondition("Goto", False, star),))
        self.assertEqual(_skill(res.document(), "Goto")["negative_preconditions"], [])
        res, _ = self.accepted(jam, (P.RemovePrecondition("Goto", False, star,
                                                          ("negative_preconditions",)),))
        self.assertNotIn("negative_preconditions", _skill(res.document(), "Goto"))
        self.assertEqual(res.inverse, (P.AddPrecondition("Goto", False, star, 0),))
        # undo row: the empty patch changes no byte and touches no address
        empty = P.apply(jam, ())
        self.assertEqual(empty.text, jam.text)
        self.assertEqual(empty.changes_nominal, False)

    def test_refusals(self) -> None:
        g8 = _origin()
        jam = _origin("jam")
        tusk = _pred("tusk", "w")
        self.refused(g8, (P.AddPrecondition("Peek", True, _pred("tusk", "*")),),
                     P.WILDCARD_PLACE)
        self.refused(g8, (P.AddPrecondition("Nudge", False, _pred("rask", "zel1")),),
                     P.HIDDEN_PRECONDITION)
        self.refused(g8, (P.AddPrecondition("Peek", True, tusk),), P.DUPLICATE)
        self.refused(g8, (P.RemovePrecondition("Peek", True, _pred("tusk", "mor1")),),
                     P.MISSING_ADDRESS)
        self.refused(g8, (P.RemovePrecondition("Peek", False, tusk),), P.MISSING_ADDRESS)
        self.refused(g8, (P.AddPrecondition("Peek", True, _pred("lum", "w")),), P.UNKNOWN_NAME)
        self.refused(g8, (P.AddPrecondition("Peek", True, _pred("tusk", "w", "w")),),
                     P.BAD_ATOM)
        self.refused(g8, (P.AddPrecondition("Peek", True, _pred("tusk", "zel1")),), P.BAD_ATOM)
        self.refused(g8, (P.AddPrecondition("Peek", True, _pred("tusk", "x")),), P.BAD_ATOM)
        self.refused(g8, (P.AddPrecondition("Poke", True, tusk),), P.MISSING_ADDRESS)
        self.refused(g8, (P.AddPrecondition("Nudge", True, tusk, 1),), P.MISSING_ADDRESS)
        self.refused(g8, (P.AddPrecondition("Nudge", True, tusk, -1),), P.MISSING_ADDRESS)
        self.refused(g8, (P.RemovePrecondition("Peek", True, tusk, ("effects",)),), P.DROP_KEYS)
        self.refused(jam, (P.RemovePrecondition("ClearJam", True, _pred("handle", "place"),
                                                ("preconditions",)),), P.DROP_KEYS)
        self.refused(jam, (P.RemovePrecondition("Goto", False, _pred("at", "*", "place"),
                                                ("negative_preconditions",) * 2),), P.DROP_KEYS)
        # the required list, emptied and dropped: refused at the operation (round three, C6;
        # it was `existing_check` at the final checks), and the tracker gives no document
        err = self.refused(g8, (P.RemovePrecondition("Peek", True, tusk, ("preconditions",)),),
                           P.DROP_KEYS)
        self.assertIn("required", err.message)
        self.assertIsNone(C.tracker_edit(g8.document(), P.operation_to_json(
            P.RemovePrecondition("Peek", True, tusk, ("preconditions",)))))
        # without the key named, the emptied list stays and the document is accepted
        res = P.apply(g8, (P.RemovePrecondition("Peek", True, tusk),))
        self.assertEqual(_skill(res.document(), "Peek")["preconditions"], [])
        # a hidden predicate refused also in a negative precondition, a wildcard allowed there
        self.accepted(g8, (P.AddPrecondition("Nudge", False, _pred("tusk", "*")),))

    def test_duplicates_at_the_origin(self) -> None:
        """Addendum 2: the duplicate rule reads the element an operation adds; a removal of an
        element the list holds twice is refused."""
        doubled = _origin(edit=lambda d: _peek(d)["preconditions"].append(
            {"name": "tusk", "args": ["w"]}))
        self.assertEqual(doubled.origin_duplicates,
                         ('Peek: preconditions holds {"args":["w"],"name":"tusk"} twice',))
        tusk = _pred("tusk", "w")
        self.refused(doubled, (P.RemovePrecondition("Peek", True, tusk),), P.DUPLICATE)
        self.refused(doubled, (P.AddPrecondition("Peek", True, tusk),), P.DUPLICATE)
        res, _ = self.accepted(doubled, (P.AddPrecondition("Peek", True,
                                                           _pred("vey", "w", "zel1")),))
        self.assertEqual(len(_peek(res.document())["preconditions"]), 3)
        # T12 alone: T10 accepts the document a duplicate would give
        twice = C.tracker_edit(doubled.document(), P.operation_to_json(
            P.AddPrecondition("Peek", True, tusk)))
        assert twice is not None
        self.assertTrue(C.t10_accepts(twice, _interface(doubled)))


# ── (b) effects, outcomes and the nominal label ─────────────────────────────────────────────
def _eff(name: str, *args: str, positive: bool = True) -> Dict[str, Any]:
    return {"predicate": {"name": name, "args": list(args)}, "positive": positive}


class TestEffectsAndOutcomes(Checks):

    def test_effects(self) -> None:
        g8 = _origin()
        tusk = _pred("tusk", "w")
        # the plain list of a skill without outcomes, addressed by the nominal label
        res, one = self.accepted(g8, (P.AddEffect("Swap", "shifted", False, tusk),))
        self.assertEqual(_skill(res.document(), "Swap")["effects"],
                         [_eff("vey", "w", "r"), _eff("tusk", "w", positive=False)])
        self.assertEqual(res.inverse, (P.RemoveEffect("Swap", "shifted", False, tusk),))
        self.assertEqual(one.history_of("Swap/effect/shifted/-tusk(w)"), (res.entry,))
        self.assertEqual(res.size, P.SizeChange(0, 0, 1))
        # a named outcome, at a position
        res, _ = self.accepted(g8, (P.AddEffect("Nudge", "slid", True, tusk, 0),))
        self.assertEqual(_skill(res.document(), "Nudge")["outcomes"][0]["effects"],
                         [_eff("tusk", "w"), _eff("vey", "w", "zel1", positive=False)])
        # into an absent plain list: the key is created and the inverse drops it
        bare = _origin(edit=lambda d: _peek(d).pop("effects"))
        res, _ = self.accepted(bare, (P.AddEffect("Peek", "looked", True, tusk),))
        self.assertEqual(_peek(res.document())["effects"], [_eff("tusk", "w")])
        self.assertEqual(res.inverse, (P.RemoveEffect("Peek", "looked", True, tusk,
                                                      ("effects",)),))
        # the last plain effect removed, with and without its key
        vey = _pred("vey", "w", "r")
        res, _ = self.accepted(g8, (P.RemoveEffect("Swap", "shifted", True, vey),))
        self.assertEqual(_skill(res.document(), "Swap")["effects"], [])
        res, _ = self.accepted(g8, (P.RemoveEffect("Swap", "shifted", True, vey, ("effects",)),))
        self.assertNotIn("effects", _skill(res.document(), "Swap"))
        self.assertEqual(res.inverse, (P.AddEffect("Swap", "shifted", True, vey, 0),))
        # a delete with a wildcard is the move pattern: it clashes with no add
        self.accepted(g8, (P.AddEffect("Swap", "shifted", False, _pred("vey", "w", "*"), 0),))

    def test_effect_refusals(self) -> None:
        g8, jam = _origin(), _origin("jam")
        tusk = _pred("tusk", "w")
        self.refused(g8, (P.AddEffect("Nudge", "shifted", True, tusk),), P.UNKNOWN_NAME)
        self.refused(g8, (P.AddEffect("Swap", "took", True, tusk),), P.UNKNOWN_NAME)
        self.refused(g8, (P.AddEffect("Swap", "shifted", True, _pred("tusk", "*")),),
                     P.WILDCARD_PLACE)
        self.refused(jam, (P.AddEffect("Goto", "arrived", False, _pred("handle", "place")),),
                     P.STATIC_EFFECT)
        self.refused(g8, (P.AddEffect("Nudge", "slid", True, _pred("vey", "w", "zel1")),),
                     P.ADDED_AND_DELETED)
        self.refused(g8, (P.AddEffect("Swap", "shifted", False, _pred("vey", "w", "r")),),
                     P.ADDED_AND_DELETED)
        self.refused(g8, (P.AddEffect("Nudge", "took", True, tusk),), P.DUPLICATE)
        self.refused(g8, (P.AddEffect("Nudge", "took", True, _pred("lum", "w")),),
                     P.UNKNOWN_NAME)
        self.refused(g8, (P.AddEffect("Nudge", "took", True, _pred("tusk", "zel1")),),
                     P.BAD_ATOM)
        self.refused(g8, (P.RemoveEffect("Nudge", "took", False, tusk),), P.MISSING_ADDRESS)
        self.refused(g8, (P.RemoveEffect("Nudge", "took", True, tusk, ("effects",)),),
                     P.DROP_KEYS)
        self.refused(g8, (P.AddEffect("Nudge", "took", True, _pred("vey", "w", "zel1"), 2),),
                     P.MISSING_ADDRESS)
        doubled = _origin(edit=lambda d: _skill(d, "Swap")["effects"].append(
            _eff("vey", "w", "r")))
        self.refused(doubled, (P.RemoveEffect("Swap", "shifted", True, _pred("vey", "w", "r")),),
                     P.DUPLICATE)

    def test_outcomes(self) -> None:
        g8 = _origin()
        held = (Effect(_pred("tusk", "w"), False),)
        res, one = self.accepted(g8, (P.AddOutcome("Nudge", "held", held, 1),))
        self.assertEqual([o["label"] for o in _skill(res.document(), "Nudge")["outcomes"]],
                         ["slid", "held", "took"])
        self.assertEqual(res.inverse, (P.RemoveOutcome("Nudge", "held"),))
        self.assertEqual(one.history_of("Nudge/outcomes/held"), (res.entry,))
        self.assertEqual(res.size, P.SizeChange(0, 0, 1))
        # from one outcome to two: the outcome and the unconditional case in one patch
        jam = _origin("jam")
        self.refused(jam, (P.AddOutcome("Enter", "blocked", ()),), P.EXISTING_CHECK, None)
        res, _ = self.accepted(jam, (P.AddOutcome("Enter", "blocked", ()),
                                     P.AddCase("Enter/outcome", (), Deterministic("arrived"))))
        self.assertEqual(_skill(res.document(), "Enter")["outcome_cases"],
                         [{"when": [], "distribution": {"deterministic": "arrived"}}])
        self.assertEqual(res.inverse, (P.RemoveCase("Enter/outcome", res.entry + ".1",
                                                    ("outcome_cases",)),
                                       P.RemoveOutcome("Enter", "blocked")))
        # from two to one: the cases go first, the last with its key, then the outcome
        res, _ = self.accepted(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),
                                    P.RemoveCase("Nudge/outcome", "Nudge/outcome#1",
                                                 ("outcome_cases",)),
                                    P.RemoveOutcome("Nudge", "slid")))
        nudge = _skill(res.document(), "Nudge")
        self.assertEqual(nudge["outcomes"], [{"label": "took", "effects": [_eff("tusk", "w")]}])
        self.assertNotIn("outcome_cases", nudge)
        self.assertEqual(res.id_map.retired, ("Nudge/outcome#0", "Nudge/outcome#1"))
        self.assertEqual(res.inverse[0], P.AddOutcome(
            "Nudge", "slid", (Effect(_pred("vey", "w", "zel1"), False),), 0))

    def test_outcome_refusals(self) -> None:
        g8, jam = _origin(), _origin("jam")
        self.refused(g8, (P.RemoveOutcome("Nudge", "took"),), P.OUTCOME_IN_USE)
        self.refused(g8, (P.RemoveOutcome("Nudge", "slid"),), P.OUTCOME_IN_USE)
        self.refused(g8, (P.RemoveOutcome("Nudge", "held"),), P.MISSING_ADDRESS)
        self.refused(g8, (P.RemoveOutcome("Swap", "shifted"),), P.MISSING_ADDRESS)
        self.refused(g8, (P.AddOutcome("Nudge", "took", ()),), P.DUPLICATE)
        self.refused(jam, (P.AddOutcome("Goto", "x", (Effect(_pred("handle", "place")),)),),
                     P.STATIC_EFFECT)
        tusk = _pred("tusk", "w")
        self.refused(g8, (P.AddOutcome("Nudge", "x", (Effect(tusk), Effect(tusk, False))),),
                     P.ADDED_AND_DELETED)
        self.refused(g8, (P.AddOutcome("Nudge", "x", (Effect(tusk), Effect(tusk))),),
                     P.DUPLICATE)
        self.refused(g8, (P.AddOutcome("Nudge", "x", (Effect(_pred("tusk", "*")),)),),
                     P.WILDCARD_PLACE)
        self.refused(g8, (P.AddOutcome("Nudge", "x", (), 3),), P.MISSING_ADDRESS)
        # `outcomes` cannot be emptied: the nominal outcome stays
        self.refused(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),
                          P.RemoveCase("Nudge/outcome", "Nudge/outcome#1", ("outcome_cases",)),
                          P.RemoveOutcome("Nudge", "slid", ("outcomes",))), P.DROP_KEYS, 2)
        # the label a case names, freed by moving the case's distribution
        res, _ = self.accepted(g8, (P.AddOutcome("Nudge", "held", ()),
                                    P.SetDistribution("Nudge/outcome", "Nudge/outcome#0",
                                                      Deterministic("held")),
                                    P.RemoveOutcome("Nudge", "slid")))
        self.assertEqual([o["label"] for o in _skill(res.document(), "Nudge")["outcomes"]],
                         ["took", "held"])
        self.assertEqual(res.free_parameters, -1)

    def test_nominal_label(self) -> None:
        g8 = _origin()
        res, one = self.accepted(g8, (P.SetNominalOutcome("Nudge", "slid"),))
        self.assertEqual(_skill(res.document(), "Nudge")["outcome_label"], "slid")
        self.assertEqual(res.inverse, (P.SetNominalOutcome("Nudge", "took"),))
        self.assertEqual(one.history_of("Nudge/outcome_label"), (res.entry,))
        self.assertTrue(res.changes_nominal)
        self.assertTrue(res.changes_structure)
        same, _ = self.accepted(g8, (P.SetNominalOutcome("Swap", "shifted"),))
        self.assertEqual(same.text, g8.text)
        self.assertFalse(same.changes_nominal)
        self.refused(g8, (P.SetNominalOutcome("Nudge", "held"),), P.UNKNOWN_NAME)
        self.refused(g8, (P.SetNominalOutcome("Swap", "moved"),), P.UNKNOWN_NAME)
        self.refused(g8, (P.SetNominalOutcome("Poke", "took"),), P.MISSING_ADDRESS)


# ── (c) parameters and the hidden prior ─────────────────────────────────────────────────────
ONE = BetaPrior(Fraction(1), Fraction(1))


def _no_parameters(doc: Dict[str, Any]) -> None:
    """G8 with no probability named and no `parameters` key."""
    nudge = _skill(doc, "Nudge")
    nudge["outcome_cases"][0]["distribution"] = {"deterministic": "slid"}
    nudge["observation_cases"]["chime"][0]["distribution"] = {"deterministic": "quiet"}
    doc["problem"]["hidden_prior"] = []
    del doc["domain"]["parameters"]


class TestOnlyOutcome(Checks):
    """Round two, D1: `remove_outcome` of the nominal label is valid exactly when it is the
    skill's only declared outcome; the skill is then written without a named outcome
    (`outcomes: []`, or the key dropped by `drop_keys`), `outcome_label` and the plain
    `effects` untouched; its inverse is `add_outcome` at 0 with the removed effects."""

    ENTER_EFFECTS = (Effect(_pred("at", "agent", "*"), False), Effect(_pred("at", "agent", "goal")))

    def test_jam_enter_both_ways(self) -> None:
        jam = _origin("jam")
        before = _skill(jam.document(), "Enter")
        for keys in ((), ("outcomes",)):
            with self.subTest(drop_keys=keys):
                res, one = self.accepted(jam, (P.RemoveOutcome("Enter", "arrived", keys),))
                enter = _skill(res.document(), "Enter")
                if keys:
                    self.assertNotIn("outcomes", enter)
                else:
                    self.assertEqual(enter["outcomes"], [])
                self.assertEqual((enter["outcome_label"], enter["effects"]),
                                 (before["outcome_label"], before["effects"]))
                self.assertEqual(res.inverse,
                                 (P.AddOutcome("Enter", "arrived", self.ENTER_EFFECTS, 0),))
                self.assertTrue(res.changes_nominal)
                self.assertEqual(one.history_of("Enter/outcomes/arrived"), (res.entry,))
                # the inverse's own inverse names the key exactly when the inverse creates it
                back = P.apply(one, res.inverse)
                self.assertEqual(back.inverse, (P.RemoveOutcome("Enter", "arrived", keys),))
                self.assertEqual(back.text, jam.text)

    def test_g8_peek_both_ways(self) -> None:
        g8 = _origin()
        add = (P.AddOutcome("Peek", "looked", ()),)
        res, one = self.accepted(g8, add)
        self.assertEqual(res.inverse, (P.RemoveOutcome("Peek", "looked", ("outcomes",)),))
        undo = P.apply(one, res.inverse)                 # refused before round two
        two = P.commit(one, undo, STAMP)
        self.assertEqual((two.text, two.live), (g8.text, g8.live))
        self.assertNotIn("outcomes", _skill(two.document(), "Peek"))
        self.assertEqual(undo.inverse, (P.AddOutcome("Peek", "looked", (), 0),))
        # the inverse of the inverse, committed, gives the added outcome's bytes again
        again = P.commit(two, P.apply(two, undo.inverse), STAMP)
        self.assertEqual(again.text, one.text)
        self.assertEqual(again.live, one.live)
        # and the inverse as a patch on its own, through the checks of `accepted`
        self.accepted(one, res.inverse)

    def test_two_outcomes_keep_the_nominal(self) -> None:
        g8 = _origin()
        err = self.refused(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),
                                P.RemoveCase("Nudge/outcome", "Nudge/outcome#1",
                                             ("outcome_cases",)),
                                P.RemoveOutcome("Nudge", "took")), P.OUTCOME_IN_USE, 2)
        self.assertIn("declares other outcomes", err.message)
        self.refused(g8, (P.RemoveOutcome("Nudge", "took"),), P.OUTCOME_IN_USE)

    def test_only_outcome_with_an_empty_case_list(self) -> None:
        """The cases go, the key `outcome_cases` stays `[]`, the other outcome goes, then the
        nominal one: the final checks accept it (T10 accepts the result too)."""
        g8 = _origin()
        res, _ = self.accepted(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),
                                    P.RemoveCase("Nudge/outcome", "Nudge/outcome#1"),
                                    P.RemoveOutcome("Nudge", "slid"),
                                    P.RemoveOutcome("Nudge", "took")))
        nudge = _skill(res.document(), "Nudge")
        self.assertEqual((nudge["outcomes"], nudge["outcome_cases"], nudge["outcome_label"]),
                         ([], [], "took"))
        self.assertTrue(res.changes_nominal)


class TestParameters(Checks):

    def test_add_and_remove(self) -> None:
        g8 = _origin()
        res, one = self.accepted(g8, (P.AddParameter("novel", ONE),))
        self.assertEqual(res.document()["domain"]["parameters"][-1],
                         {"name": "novel", "prior": {"beta": ["1", "1"]}})
        self.assertEqual(res.inverse, (P.RemoveParameter("novel"),))
        self.assertEqual(res.free_parameters, 0)                  # declared, named nowhere
        self.assertEqual(one.history_of("domain/parameter/novel"), (res.entry,))
        res, _ = self.accepted(one, (P.RemoveParameter("novel"),))
        self.assertEqual(res.inverse, (P.AddParameter("novel", ONE, 3),))
        # named by a distribution in the same patch: one more free parameter
        res, _ = self.accepted(g8, (P.AddParameter("novel", ONE, 0),
                                    P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                      Bernoulli("novel", "took", "slid"))))
        self.assertEqual(res.free_parameters, 1)
        self.assertEqual(res.document()["domain"]["parameters"][0]["name"], "novel")
        # into an absent list, and out of it with the key
        bare = _origin(edit=_no_parameters)
        res, one = self.accepted(bare, (P.AddParameter("novel", ONE),))
        self.assertEqual(res.inverse, (P.RemoveParameter("novel", ("parameters",)),))
        res, _ = self.accepted(one, (P.RemoveParameter("novel"),))
        self.assertEqual(res.document()["domain"]["parameters"], [])
        # a note is written back by the inverse of a removal
        noted = _origin(edit=lambda d: d["domain"]["parameters"].append(
            {"name": "spare", "note": "kept", "prior": {"beta": ["1", "1"]}}))
        res, _ = self.accepted(noted, (P.RemoveParameter("spare"),))
        self.assertEqual(res.inverse, (P.AddParameter("spare", ONE, 3, "kept"),))

    def test_parameter_refusals(self) -> None:
        g8 = _origin()
        self.refused(g8, (P.RemoveParameter("kappa"),), P.PARAMETER_IN_USE)
        self.refused(g8, (P.RemoveParameter("zeta"),), P.PARAMETER_IN_USE)    # the prior
        self.refused(g8, (P.RemoveParameter("novel"),), P.MISSING_ADDRESS)
        self.refused(g8, (P.AddParameter("kappa", ONE),), P.DUPLICATE)
        self.refused(g8, (P.AddParameter("novel", ONE, 4),), P.MISSING_ADDRESS)
        self.refused(g8, (P.AddParameter("novel", ONE), P.RemoveParameter("novel",
                                                                          ("parameters",))),
                     P.DROP_KEYS, 1)
        # rule G2 of the existing checks: a + b above 2
        self.refused(g8, (P.AddParameter("novel", BetaPrior(Fraction(2), Fraction(1))),),
                     P.EXISTING_CHECK, None)
        # a parameter added in the patch is known to a later operation of it
        self.refused(g8, (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                            Bernoulli("novel", "took", "slid")),),
                     P.UNKNOWN_NAME)

    def test_hidden_prior(self) -> None:
        g8 = _origin()
        rask = _pred("rask", "zel1")
        res, one = self.accepted(g8, (P.SetHiddenPrior((HiddenPrior(rask, "sigma"),)),))
        self.assertEqual(res.document()["problem"]["hidden_prior"],
                         [{"literal": {"name": "rask", "args": ["zel1"]},
                           "p": {"parameter": "sigma"}}])
        self.assertEqual(res.inverse, (P.SetHiddenPrior((HiddenPrior(rask, "zeta"),)),))
        self.assertEqual(one.history_of("problem/hidden_prior"), (res.entry,))
        self.assertTrue(res.changes_structure)
        self.assertFalse(res.changes_nominal)
        self.assertEqual(res.free_parameters, -1)        # zeta was named by the prior only
        # empty, then absent, and back
        res, _ = self.accepted(g8, (P.SetHiddenPrior(()),))
        self.assertEqual(res.document()["problem"]["hidden_prior"], [])
        self.assertEqual(res.free_parameters, -1)
        res, _ = self.accepted(g8, (P.SetHiddenPrior(None),))
        self.assertNotIn("hidden_prior", res.document()["problem"])
        absent = _origin(edit=lambda d: d["problem"].pop("hidden_prior"))
        res, _ = self.accepted(absent, (P.SetHiddenPrior((HiddenPrior(rask, "zeta"),)),))
        self.assertEqual(res.inverse, (P.SetHiddenPrior(None),))

    def test_hidden_prior_refusals(self) -> None:
        g8 = _origin()
        rask = _pred("rask", "zel1")
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(rask, "novel"),)),), P.UNKNOWN_NAME)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(_pred("lum", "zel1"), "zeta"),)),),
                     P.UNKNOWN_NAME)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(_pred("rask", "mor2"), "zeta"),)),),
                     P.BAD_ATOM)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(_pred("rask", "zel9"), "zeta"),)),),
                     P.BAD_ATOM)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(_pred("rask"), "zeta"),)),), P.BAD_ATOM)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(rask, "zeta"),
                                            HiddenPrior(rask, "sigma"))),), P.DUPLICATE)
        # no typed class: an observable literal, a probability constant (G3)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(_pred("tusk", "mor2"), "zeta"),)),),
                     P.EXISTING_CHECK, None)
        self.refused(g8, (P.SetHiddenPrior((HiddenPrior(rask, Fraction(1, 2)),)),),
                     P.EXISTING_CHECK, None)
        # the IR's own type holds no wildcard in a hidden prior literal
        with self.assertRaises(ValueError):
            HiddenPrior(_pred("rask", "*"), "zeta")


# ── (d) declared dependencies (decision 6) ──────────────────────────────────────────────────
def _declares(skill: str, *patterns: Tuple[str, ...]) -> Callable[[Dict[str, Any]], None]:
    def edit(doc: Dict[str, Any]) -> None:
        _skill(doc, skill)["depends_on"] = [{"name": p[0], "args": list(p[1:])}
                                            for p in patterns]
    return edit


class TestDependencies(Checks):

    def test_declare_and_undeclare(self) -> None:
        g8 = _origin()
        star = _pred("vey", "*", "*")
        res, one = self.accepted(g8, (P.DeclareDependency("Swap", star),))
        self.assertEqual(_skill(res.document(), "Swap")["depends_on"],
                         [{"name": "vey", "args": ["*", "*"]}])
        self.assertEqual(res.inverse, (P.UndeclareDependency("Swap", star, ("depends_on",)),))
        self.assertEqual(one.history_of("Swap/depends_on/vey(*,*)"), (res.entry,))
        self.assertFalse(res.changes_nominal)
        self.assertTrue(res.changes_structure)
        # the last pattern removed: "declared, none"; with the key: not declared
        res, _ = self.accepted(one, (P.UndeclareDependency("Swap", star),))
        self.assertEqual(_skill(res.document(), "Swap")["depends_on"], [])
        self.assertEqual(res.inverse, (P.DeclareDependency("Swap", star, 0),))
        res, _ = self.accepted(one, (P.UndeclareDependency("Swap", star, ("depends_on",)),))
        self.assertEqual(res.text, g8.text)
        # a hidden predicate may be declared; an unused pattern is reported, not refused
        self.accepted(g8, (P.DeclareDependency("Peek", _pred("rask", "*")),
                           P.DeclareDependency("Peek", _pred("tusk", "w"))))

    def test_coverage_is_typed(self) -> None:
        """Addendum: on a skill that is not the first; one on an observable static atom and one
        in a case of a second channel."""
        peek = _origin(edit=_declares("Peek", ("tusk", "*")))
        vey = _pred("vey", "w", "zel1")
        self.refused(peek, (P.AddPrecondition("Peek", True, vey),), P.UNDECLARED_DEPENDENCY)
        self.accepted(peek, (P.DeclareDependency("Peek", _pred("vey", "w", "*")),
                             P.AddPrecondition("Peek", True, vey)))
        self.refused(peek, (P.UndeclareDependency("Peek", _pred("tusk", "*")),),
                     P.UNDECLARED_DEPENDENCY)
        self.accepted(peek, (P.UndeclareDependency("Peek", _pred("tusk", "*"), ("depends_on",)),))
        coop = _origin("jam", _declares("CooperateOpen", ("at", "*", "*"), ("open", "door"),
                                        ("jammed", "door")))
        handle = LiftedLiteral(_pred("handle", "handle_left"), True)
        self.refused(coop, (P.NarrowCase("CooperateOpen/outcome", "CooperateOpen/outcome#0",
                                         handle),), P.UNDECLARED_DEPENDENCY)
        self.accepted(coop, (P.DeclareDependency("CooperateOpen", _pred("handle", "*")),
                             P.NarrowCase("CooperateOpen/outcome", "CooperateOpen/outcome#0",
                                          handle)))
        clear = _origin("jam", _declares("ClearJam", ("at", "agent", "place"),
                                         ("handle", "place"), ("open", "door"),
                                         ("jammed", "door")))
        goal = _lit("at", "agent", "goal")
        self.refused(clear, (P.NarrowCase("ClearJam/observation/rattle",
                                          "ClearJam/observation/rattle#0", goal),),
                     P.UNDECLARED_DEPENDENCY)
        self.accepted(clear, (P.DeclareDependency("ClearJam", _pred("at", "agent", "*")),
                              P.NarrowCase("ClearJam/observation/rattle",
                                           "ClearJam/observation/rattle#0", goal)))

    def test_refusals(self) -> None:
        g8 = _origin()
        peek = _origin(edit=_declares("Peek", ("tusk", "*")))
        self.refused(peek, (P.DeclareDependency("Peek", _pred("tusk", "*")),), P.DUPLICATE)
        self.refused(g8, (P.DeclareDependency("Peek", _pred("lum", "*")),), P.UNKNOWN_NAME)
        self.refused(g8, (P.DeclareDependency("Peek", _pred("tusk", "*", "*")),), P.BAD_ATOM)
        self.refused(g8, (P.DeclareDependency("Peek", _pred("tusk", "zel1")),), P.BAD_ATOM)
        self.refused(g8, (P.UndeclareDependency("Peek", _pred("tusk", "*")),),
                     P.MISSING_ADDRESS)
        self.refused(peek, (P.UndeclareDependency("Peek", _pred("tusk", "w")),),
                     P.MISSING_ADDRESS)
        self.refused(peek, (P.DeclareDependency("Peek", _pred("vey", "*", "*")),
                            P.UndeclareDependency("Peek", _pred("tusk", "*"), ("depends_on",))),
                     P.DROP_KEYS, 1)
        self.refused(g8, (P.DeclareDependency("Peek", _pred("tusk", "*"), 1),),
                     P.MISSING_ADDRESS)
        # a malformed pattern: the typed operand check refuses it first, so the form rule
        # (`bad_dependency_form`) is reached by no operation
        self.refused(g8, (P.DeclareDependency("Peek", "tusk"),), P.BAD_ATOM)  # type: ignore


# ── (e) replace_skill (T10's operation; identities as Addendum 3 of the S2b brief reads
# decision 5) ────────────────────────────────────────────────────────────────────────────────
#: The injections whose stored inverse patch holds a `replace_skill` (item 14's table): every
#: one but W8; W9's is its second operation.
REPLACED = ("J1", "J2", "W1", "W2", "W3", "W4", "W5", "W6", "W7", "W9", "P1", "P2")


def _stored_ops(ident: str) -> Tuple[Any, ...]:
    """The stored inverse patch in the new frame: T10's `replace_skill` read as it is, T10's
    `add_parameter` (whose JSON has no position) written as `AddParameter`."""
    out: List[Any] = []
    for j in R.inverse_patch(ident):
        if j["op"] == "add_parameter":
            out.append(P.AddParameter(j["name"], BetaPrior(*map(Fraction, j["prior"]["beta"]))))
        else:
            out.append(P.operation_from_json(j))
    return tuple(out)


def _old_side(ident: str) -> Dict[str, Any]:
    """The stored inverse patch through `pomdp.repair.apply_patch` (the old side of item 14)."""
    from pomdp.repair import apply_patch
    doc, problems = apply_patch(R.injection_document(ident), R.inverse_answer(ident))
    assert doc is not None and not problems, problems
    return doc


class TestReplaceSkill(Checks):

    def test_stored_inverse_patches(self) -> None:
        counts: collections.Counter = collections.Counter()
        for ident in REPLACED:
            with self.subTest(ident=ident):
                lineage = P.open_lineage(R.injection_document(ident))
                ops = _stored_ops(ident)
                replace = ops[-1]
                self.assertIsInstance(replace, P.ReplaceSkill)
                self.assertIsNone(replace.ids)
                self.assertEqual(P.operation_to_json(replace), R.inverse_patch(ident)[-1])
                res, one = self.accepted(lineage, ops)
                self.assertEqual(res.text, C.json_key(_old_side(ident)))
                skill = replace.skill
                nodes = [n for n, _ in lineage.live if n.split("/")[0] == skill]
                old = tuple(c for n in nodes for c in lineage.ids(n))
                self.assertEqual(res.id_map.retired, old)
                made = sum(len(one.ids(n)) for n in nodes)
                self.assertEqual(res.id_map.created,
                                 tuple(f"{res.entry}.{len(ops) - 1}.{k}" for k in range(made)))
                self.assertEqual(res.id_map.restored, ())
                self.assertEqual(res.inverse[0], P.ReplaceSkill(
                    skill, C.json_key({k: v for k, v in _skill(lineage.document(), skill).items()
                                       if k in C.T10_WRITTEN_FIELDS}),
                    tuple((n, lineage.ids(n)) for n in nodes if lineage.ids(n))))
                for address in C.skill_addresses(_skill(lineage.document(), skill)) \
                        + C.skill_addresses(_skill(res.document(), skill)):
                    self.assertEqual(one.history_of(address)[-1], res.entry)
                counts["replaced"] += 1
                counts["retired"] += len(old)
                counts["created"] += made
        # the cases of the replaced skill in the injected and in the true documents
        self.assertEqual(dict(counts), {"replaced": 12, "retired": 43, "created": 50})

    def test_inverse_of_the_inverse(self) -> None:
        lineage = P.open_lineage(R.injection_document("J1"))
        res, one = self.accepted(lineage, _stored_ops("J1"))
        undo = P.apply(one, res.inverse)
        self.assertEqual(undo.id_map.restored, tuple(c for _, ids in lineage.live for c in ids
                                                     if c.startswith("ClearJam/")))
        two = P.commit(one, undo, STAMP)
        again, three = self.accepted(two, undo.inverse)
        self.assertEqual(three.live, one.live)
        self.assertEqual(three.text, one.text)
        self.assertEqual(again.id_map.restored, res.id_map.created)
        self.assertEqual(again.id_map.created, ())

    def test_restore_case_after_a_replace(self) -> None:
        """A single case a `replace_skill` retired, named by `restore_case` under S2a's rule:
        the last one goes to the end of the list; one whose follower is retired is refused."""
        g8 = _origin()
        body = {"preconditions": [], "effects": [], "outcomes": [
            {"label": "slid", "effects": []}, {"label": "took", "effects": []}],
            "outcome_label": "took", "outcome_cases": [
                {"when": [], "distribution": {"deterministic": "took"}}],
            "observation_cases": {"chime": [{"when": [],
                                             "distribution": {"deterministic": "blip"}}]}}
        res, one = self.accepted(g8, (P.ReplaceSkill("Nudge", body),))
        self.assertEqual(one.tombstone("Nudge/outcome#0").followed_by, "Nudge/outcome#1")
        self.assertIsNone(one.tombstone("Nudge/outcome#1").followed_by)
        back, _ = self.accepted(one, (P.RestoreCase("Nudge/outcome", "Nudge/outcome#1"),))
        self.assertEqual(back.document()["domain"]["skills"][0]["outcome_cases"][-1],
                         {"when": [], "distribution": {"deterministic": "took"}})
        self.assertEqual(dict(P.apply(one, (P.RestoreCase("Nudge/outcome",
                                                          "Nudge/outcome#1"),))._next.live)[
            "Nudge/outcome"], (res.entry + ".0.0", "Nudge/outcome#1"))
        self.refused(one, (P.RestoreCase("Nudge/outcome", "Nudge/outcome#0"),),
                     P.MISSING_ADDRESS)
        # a case of the body equal in content to a retired one gets a new id
        self.assertEqual(one.ids("Nudge/outcome"), (res.entry + ".0.0",))
        # the cases a `replace_skill` creates are not named by `new:<i>`
        self.refused(g8, (P.ReplaceSkill("Nudge", body),
                          P.SetDistribution("Nudge/outcome", "new:0", Deterministic("slid"))),
                     P.MISSING_ADDRESS, 1)

    def test_ids_rule(self) -> None:
        lineage = P.open_lineage(R.injection_document("J1"))
        res, one = self.accepted(lineage, _stored_ops("J1"))
        good = res.inverse[0]
        assert isinstance(good, P.ReplaceSkill) and good.ids is not None
        ids = dict(good.ids)
        node = "ClearJam/outcome"

        def with_ids(**change: Any) -> P.ReplaceSkill:
            return P.ReplaceSkill("ClearJam", good.body, tuple({**ids, **change}.items()))
        rattle = "ClearJam/observation/rattle"
        self.refused(one, (with_ids(**{node: (res.id_map.created[0],) + ids[node][1:]}),),
                     P.NOT_RETIRED)
        self.refused(one, (with_ids(**{node: (ids[rattle][0],) + ids[node][1:]}),),
                     P.MISSING_ADDRESS)
        self.refused(one, (with_ids(**{node: tuple(reversed(ids[node]))}),), P.MISSING_ADDRESS)
        self.refused(one, (with_ids(**{node: ids[node][:1]}),), P.MISSING_ADDRESS)
        self.refused(one, (with_ids(**{node: (ids[node][0],) * len(ids[node])}),),
                     P.MISSING_ADDRESS)
        self.refused(one, (with_ids(**{"Goto/outcome": ()}),), P.MISSING_ADDRESS)
        self.accepted(one, (with_ids(),))

    def test_body_refusals(self) -> None:
        g8 = _origin()
        self.refused(g8, (P.ReplaceSkill("Nudge", {"parameters": ["v"]}),), P.INTERFACE_CHANGE)
        self.refused(g8, (P.ReplaceSkill("Nudge", {"cost": 2}),), P.EXISTING_CHECK)
        # round four: the required keys first (J0), then the written form
        self.refused(g8, (P.ReplaceSkill("Peek", {"preconditions": [{"name": "tusk"}]}),),
                     P.EXISTING_CHECK)
        self.refused(g8, (P.ReplaceSkill("Peek", {"preconditions": [{"name": "tusk"}],
                                                  "outcome_label": "looked"}),),
                     P.NOT_CANONICAL)
        self.refused(g8, (P.ReplaceSkill("Poke", {}),), P.MISSING_ADDRESS)
        self.refused(g8, (P.ReplaceSkill("Peek", "[]"),), P.EXISTING_CHECK)
        self.refused(g8, (P.ReplaceSkill("Peek", {"outcome_cases": {}}),), P.EXISTING_CHECK)
        self.refused(g8, (P.ReplaceSkill("Peek", {"preconditions": [], "outcome_label": "looked",
                                                  "outcome_cases": {}}),), P.NOT_CANONICAL)
        # T12's duplicate rule is not applied to a body
        res, _ = self.accepted(g8, (P.ReplaceSkill("Peek", {"preconditions": [
            {"name": "tusk", "args": ["w"]}, {"name": "tusk", "args": ["w"]}], "effects": [],
            "outcome_label": "looked"}),))
        self.assertEqual(len(_peek(res.document())["preconditions"]), 2)


# ── (f) the `nominal` digest and `changes_nominal` (decision 2) ─────────────────────────────
def restated_nominal(doc: Dict[str, Any]) -> str:
    """Decision 2's `nominal` row, restated on the written document (the other side): the
    declarations, per skill its sorted preconditions and negative preconditions, its nominal
    label and that outcome's sorted effects on observable predicates, the sorted observable
    init and the sorted goal."""
    d, p = doc["domain"], doc["problem"]
    observable = {q["name"]: q.get("observable", True) for q in d["predicates"]}

    def srt(items: List[Any]) -> List[Any]:
        return sorted(items, key=C.json_key)
    skills = []
    for s in d["skills"]:
        effects = s.get("effects") or []
        for o in s.get("outcomes") or []:
            if o["label"] == s["outcome_label"]:
                effects = o["effects"]
        skills.append({"name": s["name"], "parameters": s["parameters"],
                       "parameter_types": s["parameter_types"],
                       "preconditions": srt(s["preconditions"]),
                       "negative_preconditions": srt(s.get("negative_preconditions") or []),
                       "nominal": s["outcome_label"],
                       "effects": srt([e for e in effects
                                       if observable[e["predicate"]["name"]]])})
    data = {"declarations": {
        "types": d["types"], "constants": d.get("constants") or [],
        "predicates": [{"name": q["name"], "param_types": q["param_types"],
                        "fluent": q.get("fluent", True), "observable": q.get("observable", True)}
                       for q in d["predicates"]],
        "channels": d.get("observation_channels") or [], "objects": p.get("objects") or []},
        "skills": skills,
        "init": srt([x for x in p.get("init") or [] if observable[x["name"]]]),
        "goal": srt(p["goal"])}
    return C.sha_text(C.json_key(data))


def _nominal(doc: Dict[str, Any], stamp: Stamp = T10_STAMP) -> str:
    return P.nominal_digest(*accept(doc, stamp))


def _idle(doc: Dict[str, Any]) -> None:
    """G8 with a fourth skill whose parameter is read by nothing, so its type can change."""
    doc["domain"]["skills"].append({"name": "Idle", "parameters": ["q"],
                                    "parameter_types": ["mor"], "preconditions": [],
                                    "effects": [], "outcome_label": "idled"})


#: Per row: an edit of G8's written document; whether `nominal` moves.
NOMINAL_ROWS: Dict[str, Tuple[Callable[[Dict[str, Any]], None], bool]] = {
    "a precondition": (lambda d: _peek(d)["preconditions"].append(
        {"name": "vey", "args": ["w", "zel1"]}), True),
    "a negative precondition": (lambda d: _peek(d).update(
        negative_preconditions=[{"name": "vey", "args": ["w", "*"]}]), True),
    "the nominal label": (lambda d: _skill(d, "Nudge").update(outcome_label="slid"), True),
    "a nominal effect on an observable predicate": (lambda d: _skill(d, "Nudge")["outcomes"][1][
        "effects"].append(_eff("vey", "w", "*", positive=False)), True),
    "a plain effect on an observable predicate": (lambda d: _skill(d, "Swap")["effects"].append(
        _eff("tusk", "w")), True),
    "an observable init literal": (lambda d: d["problem"]["init"].append(
        {"name": "tusk", "args": ["mor2"]}), True),
    "the goal": (lambda d: d["problem"].update(goal=[{"name": "vey",
                                                       "args": ["mor2", "zel1"]}]), True),
    "a predicate flag": (lambda d: d["domain"]["predicates"][2].update(fluent=False), True),
    "a skill parameter type": (lambda d: _skill(d, "Idle").update(parameter_types=["zel"]),
                               True),                    # on G8 with `_idle`
    "an object": (lambda d: d["problem"]["objects"].append({"name": "mor3", "type": "mor"}),
                  True),
    "a case": (lambda d: _skill(d, "Nudge")["outcome_cases"][0]["when"].append(
        {"literal": {"name": "tusk", "args": ["w"]}, "positive": False}), False),
    "a distribution": (lambda d: _skill(d, "Nudge")["outcome_cases"][1].update(
        distribution={"deterministic": "slid"}), False),
    "a parameter prior": (lambda d: d["domain"]["parameters"][0].update(
        prior={"beta": ["1/2", "1/2"]}), False),
    "a hidden prior": (lambda d: d["problem"]["hidden_prior"][0].update(
        p={"parameter": "kappa"}), False),
    "an effect on a hidden predicate": (lambda d: _skill(d, "Nudge")["outcomes"][1][
        "effects"].append(_eff("rask", "zel1", positive=False)), False),
    "an effect of another outcome": (lambda d: _skill(d, "Nudge")["outcomes"][0][
        "effects"].append(_eff("tusk", "w")), False),
    "the rewards": (lambda d: d["problem"]["rewards"].update(step="-1/7"), False),
    "a declared dependency": (lambda d: _skill(d, "Swap").update(
        depends_on=[]), False),
}


class TestNominalDigest(unittest.TestCase):

    def test_equals_the_restated_digest(self) -> None:
        docs = [C.base_document(b) for b in C.FULL_BASES]
        docs += [R.injection_document(i.id) for i in R.INJECTIONS]
        for doc in docs:
            self.assertEqual(_nominal(doc), restated_nominal(doc))
        self.assertEqual(len(docs), 27)
        self.assertEqual(len({restated_nominal(d) for d in docs}), 18)

    def test_what_moves_it_and_what_does_not(self) -> None:
        base = C.base_document("G8")
        before = _nominal(base)
        for name, (edit, moves) in NOMINAL_ROWS.items():
            with self.subTest(row=name):
                base_with = copy.deepcopy(base)
                if name == "a skill parameter type":
                    _idle(base_with)
                before_row = _nominal(base_with)
                doc = copy.deepcopy(base_with)
                edit(doc)
                self.assertEqual(_nominal(doc) != before_row, moves)
                self.assertEqual(restated_nominal(doc) != restated_nominal(base_with), moves)
                # undo row: the document written back gives the digest back
                self.assertEqual(_nominal(copy.deepcopy(base_with)), before_row)
        self.assertEqual(sum(m for _, m in NOMINAL_ROWS.values()), 10)
        # a stamp: another version and source, the same digest
        self.assertEqual(_nominal(base, Stamp(ModelVersion(7, "other"), "elsewhere")), before)

    def test_each_sorted_list_is_free(self) -> None:
        jam = C.base_document("jam")
        before = _nominal(jam)
        doc = copy.deepcopy(jam)
        coop = _skill(doc, "CooperateOpen")
        coop["preconditions"].reverse()
        _skill(doc, "Goto")["outcomes"][0]["effects"].reverse()
        doc["problem"]["goal"].reverse()
        doc["problem"]["init"].reverse()
        clear = _skill(doc, "ClearJam")
        clear["preconditions"].reverse()
        self.assertNotEqual(C.json_key(doc), C.json_key(jam))
        self.assertEqual(_nominal(doc), before)
        g8 = C.base_document("G8")
        _peek(g8)["negative_preconditions"] = [{"name": "vey", "args": ["w", "*"]},
                                               {"name": "tusk", "args": ["*"]}]
        flipped = copy.deepcopy(g8)
        _peek(flipped)["negative_preconditions"].reverse()
        self.assertEqual(_nominal(flipped), _nominal(g8))
        # undo row: the order put back, the bytes back
        _peek(flipped)["negative_preconditions"].reverse()
        self.assertEqual(C.json_key(flipped), C.json_key(g8))


class TestCostRows(Checks):
    """Decision 2's cost table as far as a patch makes it: `changes_nominal` and
    `changes_structure` as literals, the inverse with the same two flags."""

    ROWS: Tuple[Tuple[str, Tuple[Any, ...], bool, bool], ...] = (
        ("a precondition added", (P.AddPrecondition("Peek", True, _pred("vey", "w", "zel1")),),
         True, True),
        ("a nominal effect on an observable predicate",
         (P.AddEffect("Nudge", "took", False, _pred("vey", "w", "*")),), True, True),
        ("an effect on a hidden predicate",
         (P.AddEffect("Nudge", "took", False, _pred("rask", "zel1")),), False, True),
        ("an effect of a non-nominal outcome",
         (P.AddEffect("Nudge", "slid", True, _pred("tusk", "w")),), False, True),
        ("the nominal label moved", (P.SetNominalOutcome("Nudge", "slid"),), True, True),
        ("a hidden prior on another parameter",
         (P.SetHiddenPrior((HiddenPrior(_pred("rask", "zel1"), "kappa"),)),), False, True),
        ("a list operation", (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                Deterministic("slid")),), False, True),
        ("a parameter declared", (P.AddParameter("novel", ONE),), False, True),
        ("a dependency declared", (P.DeclareDependency("Swap", _pred("vey", "*", "*")),),
         False, True),
        ("the empty patch", (), False, False),
    )

    def test_rows(self) -> None:
        g8 = _origin()
        for name, ops, nominal, structure in self.ROWS:
            with self.subTest(row=name):
                res, one = self.accepted(g8, ops)
                self.assertEqual((res.changes_nominal, res.changes_structure),
                                 (nominal, structure))
                self.assertEqual(res.changes_nominal,
                                 restated_nominal(res.document())
                                 != restated_nominal(g8.document()))
                undo = P.apply(one, res.inverse)
                self.assertEqual((undo.changes_nominal, undo.changes_structure),
                                 (nominal, structure))
        # a stamp-only change: a refit is recorded, the head and the document stay
        refit = P.record_refit(g8, P.PatchStamp("fit-1", "fitter"))
        self.assertEqual((refit.head, refit.text), (g8.head, g8.text))


# ── (g) gate item 14: the 13 known repairs in the new operations (regression) ─────────────────
def _eq(parameter: str, constant: str) -> ParameterEquals:
    return ParameterEquals(parameter, constant)


JAMMED = _lit("jammed", "door")
NOT_AT_GOAL = _lit("at", "agent", "goal", positive=False)
#: Decision 7's table "The 13 known repairs", written as literals (not derived from the stored
#: patch or from a diff). W9's `add_parameter` has no position, as the stored patch appends.
REPAIRS: Dict[str, Tuple[Any, ...]] = {
    "J1": (P.SplitCase("ClearJam/observation/rattle", "ClearJam/observation/rattle#0", JAMMED,
                       Bernoulli("rattle_accuracy", "rattle_jam", "rattle_free")),),
    "J2": (P.SplitCase("CooperateOpen/outcome", "CooperateOpen/outcome#0", JAMMED,
                       Deterministic("stuck")),),
    "W1": (P.SplitCase("Inspect/observation/indicator", "Inspect/observation/indicator#0",
                       JAMMED, Bernoulli("inspect_accuracy", "shows_jam", "shows_free")),),
    "W2": (P.SplitCase("CooperateOpen/observation/status", "CooperateOpen/observation/status#0",
                       _lit("open", "door"), Deterministic("ok")),),
    "W3": (P.AddCase("Goto/outcome", (_eq("agent", "A"), _eq("place", "handle_right"),
                                      _lit("at", "B", "handle_left"), NOT_AT_GOAL),
                     Deterministic("refused"), 0),),
    "W4": (P.NarrowCase("Goto/outcome", "Goto/outcome#0", NOT_AT_GOAL),
           P.NarrowCase("Goto/outcome", "Goto/outcome#1", NOT_AT_GOAL)),
    "W5": (P.SplitCase("Goto/observation/status", "Goto/observation/status#0",
                       _lit("at", "agent", "place"), Deterministic("ok")),),
    "W6": (P.AddEffect("Enter", "arrived", False, _pred("at", "agent", "*"), 0),),
    "W7": (P.AddEffect("Goto", "arrived", False, _pred("at", "agent", "*"), 0),),
    "W8": (P.SetHiddenPrior((HiddenPrior(_pred("jammed", "door"), "jam_prior"),)),),
    "W9": (P.AddParameter("shake_success", ONE),
           P.SplitCase("ClearJam/outcome", "ClearJam/outcome#1", JAMMED,
                       Bernoulli("shake_success", "freed", "unchanged"))),
    "P1": (P.AddPrecondition("CooperateOpen", True, _pred("at", "partner", "handle_right")),),
    "P2": (P.AddPrecondition("Goto", False, _pred("at", "*", "place")),),
}
#: Which results equal the true document in bytes (decision 7: twelve, and W9 with its
#: `add_parameter` at position 2).
EQUALS_TRUE = {ident: ident != "W9" for ident in REPAIRS}


class TestKnownRepairs(Checks):

    def test_the_thirteen(self) -> None:
        self.assertEqual(sorted(REPAIRS), sorted(i.id for i in R.INJECTIONS))
        found = {}
        for ident, ops in REPAIRS.items():
            with self.subTest(ident=ident):
                lineage = P.open_lineage(R.injection_document(ident))
                res, _ = self.accepted(lineage, ops)          # the inverse gives the bytes back
                self.assertEqual(res.text, C.json_key(_old_side(ident)))
                found[ident] = res.text == C.json_key(R.true_document(
                    R.injection(ident).domain))
                self.assertEqual(len(ops), 2 if ident in ("W4", "W9") else 1)
        self.assertEqual(found, EQUALS_TRUE)
        _REPORT["item 14: equals the true document"] = found

    def test_w9_with_its_position(self) -> None:
        lineage = P.open_lineage(R.injection_document("W9"))
        ops = (dataclasses.replace(REPAIRS["W9"][0], at=2),) + REPAIRS["W9"][1:]
        res, _ = self.accepted(lineage, ops)
        self.assertEqual(res.text, C.json_key(R.true_document(R.WEDGE)))
        self.assertNotEqual(res.text, C.json_key(_old_side("W9")))
        # the stored inverse patch's result and this one differ in the order of the
        # parameters only
        old = _old_side("W9")
        old["domain"]["parameters"] = res.document()["domain"]["parameters"]
        self.assertEqual(C.json_key(old), res.text)


# ── (h) the generated test space for the new kinds (decision 11) ────────────────────────────
_CACHE: Dict[Tuple[str, str], Tuple[List[Any], List[Any], int, int]] = {}


def samples(base: str, kind: str) -> Tuple[List[Any], List[Any], int, int]:
    """Accepted, refused, looked at, candidates: the budget of decision 11 at the origin."""
    if (base, kind) not in _CACHE:
        lineage = P.open_lineage(C.base_document(base))
        good, bad, looked = C.sample_operations(lineage, base, kind, *C.sample_budget())
        _CACHE[(base, kind)] = (good, bad, looked,
                                C.candidate_count(C.candidate_operations(lineage, base, kind)))
    return _CACHE[(base, kind)]


def _outside(doc: Dict[str, Any], j: Dict[str, Any]) -> Dict[str, Any]:
    """The document without the part an element operation addresses (gate item 7: the bytes
    change at the addressed element only)."""
    doc = copy.deepcopy(doc)
    op = j["op"]
    if op in ("add_parameter", "remove_parameter"):
        doc["domain"].pop("parameters", None)
    elif op == "set_hidden_prior":
        doc["problem"].pop("hidden_prior", None)
    else:
        s = _skill(doc, j["skill"])
        keys = {"add_precondition": ("preconditions", "negative_preconditions"),
                "remove_precondition": ("preconditions", "negative_preconditions"),
                "add_outcome": ("outcomes",), "remove_outcome": ("outcomes",),
                "add_effect": ("outcomes", "effects"), "remove_effect": ("outcomes", "effects"),
                "set_nominal_outcome": ("outcome_label",),
                "declare_dependency": ("depends_on",),
                "undeclare_dependency": ("depends_on",)}[op]
        for k in keys:
            s.pop(k, None)
    return doc


def _recount(case: unittest.TestCase, before: Dict[str, Any], after: Dict[str, Any],
             res: P.Applied) -> None:
    """Item 7 by recount on the two documents: written parents (`written_edges`, the old
    side), the size, both digests restated."""
    from pomdp.structure import written_edges
    old_edges = written_edges(accept(before, T10_STAMP)[0])
    new_edges = written_edges(accept(after, T10_STAMP)[0])
    case.assertEqual(res.parents_added, new_edges - old_edges)
    case.assertEqual(res.parents_removed, old_edges - new_edges)

    def size(d: Dict[str, Any]) -> Tuple[int, int, int]:
        lists = [c for s in d["domain"]["skills"] for c in [s.get("outcome_cases") or []]
                 + list((s.get("observation_cases") or {}).values())]
        effects = sum(len(s.get("effects") or []) + sum(
            len(o.get("effects") or []) for o in s.get("outcomes") or [])
            for s in d["domain"]["skills"])
        return (sum(len(x) for x in lists), sum(len(c["when"]) for x in lists for c in x),
                effects)
    case.assertEqual(dataclasses.astuple(res.size),
                     tuple(a - b for a, b in zip(size(after), size(before))))
    case.assertEqual(res.changes_structure,
                     C.restated_structure(after) != C.restated_structure(before))
    case.assertEqual(res.changes_nominal, restated_nominal(after) != restated_nominal(before))


#: The default run's numbers per base and kind: (candidates, looked at, accepted, refused).
#: Round two (D1): `remove_outcome` accepted on jam 0 -> 2 and on wedge 0 -> 4.
SAMPLE_COUNTS = {
    "jam": [525, 16, 12, 4, 20, 17, 12, 4, 1310, 20, 12, 4, 14, 14, 2, 4, 754, 22, 12, 4, 6, 6, 6, 0,
            7, 7, 7, 0, 10, 10, 10, 0, 8, 8, 0, 4, 4, 4, 4, 0, 110, 110, 0, 4, 0, 0, 0, 0],
    "wedge": [691, 25, 12, 4, 24, 18, 12, 4, 1800, 21, 12, 4, 18, 18, 4, 4, 1082, 24, 12, 4, 8, 8, 8, 0,
              9, 9, 9, 0, 12, 12, 12, 0, 10, 10, 0, 4, 10, 10, 10, 0, 144, 144, 0, 4, 0, 0, 0, 0],
    "G0": [118, 16, 12, 4, 4, 4, 3, 1, 316, 25, 12, 4, 4, 4, 0, 4, 282, 25, 12, 4, 6, 6, 4, 2,
           3, 3, 3, 0, 8, 8, 8, 0, 6, 6, 0, 4, 3, 3, 3, 0, 41, 41, 2, 4, 0, 0, 0, 0],
    "G1": [63, 26, 12, 4, 2, 2, 1, 1, 190, 40, 12, 4, 4, 4, 0, 4, 162, 32, 12, 4, 7, 7, 5, 2,
           4, 4, 4, 0, 8, 8, 8, 0, 6, 6, 0, 4, 6, 6, 6, 0, 27, 27, 9, 4, 0, 0, 0, 0],
    "G2": [115, 16, 12, 4, 2, 2, 2, 0, 330, 39, 12, 4, 4, 4, 0, 4, 340, 23, 12, 4, 9, 9, 6, 3,
           4, 4, 4, 0, 6, 6, 6, 0, 4, 4, 0, 4, 0, 0, 0, 0, 50, 37, 12, 4, 0, 0, 0, 0],
    "G3": [230, 26, 12, 4, 8, 8, 5, 3, 450, 41, 12, 4, 4, 4, 0, 4, 380, 29, 12, 4, 6, 6, 4, 2,
           4, 4, 4, 0, 8, 8, 8, 0, 6, 6, 0, 4, 3, 3, 3, 0, 70, 70, 0, 4, 0, 0, 0, 0],
}


class TestSamples(unittest.TestCase):
    """Items 7 and 8 on the sampled single operations of the twelve element kinds."""

    def test_accepted_against_the_tracker(self) -> None:
        looked = 0
        for base in C.bases():
            origin = P.open_lineage(C.base_document(base))
            doc = origin.document()
            interface = _interface(origin)
            for kind in C.ELEMENT_KINDS:
                for op, res in samples(base, kind)[0]:
                    with self.subTest(base=base, op=op):
                        j = P.operation_to_json(op)
                        want = C.tracker_edit(doc, j)
                        self.assertIsNotNone(want)
                        assert want is not None
                        self.assertEqual(res.text, C.json_key(want))
                        self.assertTrue(C.t10_accepts(want, interface))
                        _recount(self, doc, want, res)
                        self.assertEqual(_outside(doc, j), _outside(want, j))
                        one = P.commit(origin, res, STAMP)
                        two = P.commit(one, P.apply(one, res.inverse), STAMP)
                        self.assertEqual((two.text, two.live), (origin.text, origin.live))
                        looked += 1
        self.assertGreater(looked, 0)
        _REPORT["sampled accepted element operations"] = looked

    def test_t10_refuses_implies_t12_refuses(self) -> None:
        """Gate item 8 (Amendment 6, point 1): on every sampled candidate whose operation is
        defined and whose document carries no `depends_on`, T12 refuses whenever T10 refuses,
        and when T12 refuses alone the reason is `duplicate`."""
        reasons: collections.Counter = collections.Counter()
        alone: collections.Counter = collections.Counter()
        undefined: collections.Counter = collections.Counter()
        declaring: collections.Counter = collections.Counter()
        both: collections.Counter = collections.Counter()
        for base in C.bases():
            doc = C.base_document(base)
            interface = interface_of(*accept(doc, T10_STAMP))
            for kind in C.ELEMENT_KINDS:
                for op, err in samples(base, kind)[1]:
                    reasons[(kind, err.reason)] += 1
                    want = C.tracker_edit(doc, P.operation_to_json(op))
                    if want is None:
                        undefined[err.reason] += 1
                    elif any("depends_on" in s for s in want["domain"]["skills"]):
                        declaring[err.reason] += 1
                    elif C.t10_accepts(want, interface):
                        alone[err.reason] += 1
                    else:
                        both[err.reason] += 1
        _REPORT["element refusals per kind and reason"] = {
            f"{k} {r}": n for (k, r), n in sorted(reasons.items())}
        _REPORT["element refusals by T12 alone"] = dict(alone)
        _REPORT["element refusals T10 refuses too"] = dict(both)
        _REPORT["element refusals with no document"] = dict(undefined)
        _REPORT["element refusals on a declaring document"] = dict(declaring)
        self.assertGreater(sum(reasons.values()), 0)
        # an operation that is not defined (Amendment 6, point 1) is refused with one of
        # decision 7's classes: a missing address, its `drop_keys`, an undeclared label. A
        # removal of something in use is defined (round two, D2): its document is the plain
        # removal, which the tracker builds and T10 reads like any other
        self.assertEqual(set(undefined) - {P.MISSING_ADDRESS, P.DROP_KEYS, P.UNKNOWN_NAME},
                         set(), undefined)
        self.assertEqual(set(alone) - {P.DUPLICATE}, set(), alone)

    def test_counts_per_base_and_kind(self) -> None:
        table: Dict[str, List[int]] = {}
        for base in C.bases():
            table[base] = []
            for kind in C.ELEMENT_KINDS:
                good, bad, looked, total = samples(base, kind)
                table[base] += [total, looked, len(good), len(bad)]
        _REPORT["element samples per base: candidates, looked, accepted, refused"] = table
        # measured, not assumed: no single removal of a parameter or a declared pattern is
        # accepted at any origin, and G2 has no hidden ground literal; a removal of an outcome
        # is accepted on jam and wedge only (round two, D1: `Enter`'s and `Inspect`'s only
        # outcome), not on the G-models of the default run
        for base in C.bases():
            for kind in ("remove_parameter", "undeclare_dependency"):
                self.assertEqual(len(samples(base, kind)[0]), 0, (base, kind))
        for base in ("jam", "wedge"):
            self.assertGreater(len(samples(base, "remove_outcome")[0]), 0, base)
            for kind in C.ELEMENT_KINDS:
                if kind not in ("remove_outcome", "remove_parameter", "undeclare_dependency",
                                "set_hidden_prior", "declare_dependency"):
                    self.assertGreater(len(samples(base, kind)[0]), 0, (base, kind))
        self.assertEqual(samples("G2", "set_hidden_prior")[3], 0)
        if not C.full_run():
            self.assertEqual(table, SAMPLE_COUNTS)

    def test_list_kinds_change_no_nominal(self) -> None:
        """`changes_nominal` is false on S2a's sampled operations of the nine list kinds."""
        seen = 0
        for base in C.bases():
            doc = C.base_document(base)
            for kind in C.LIST_KINDS:
                for op, res in samples(base, kind)[0]:
                    self.assertFalse(res.changes_nominal, op)
                    self.assertEqual(restated_nominal(res.document()), restated_nominal(doc))
                    seen += 1
        self.assertGreater(seen, 0)
        _REPORT["list-kind samples, changes_nominal false"] = seen


_WALKS: Dict[str, Any] = {}


def walks() -> List[Tuple[str, int, Any]]:
    """The `seq-all` sequences: per base `C.sequence_count()`, lengths 2 to 5 from
    `seed_for(base, "seq-all-length", index)`."""
    if "all" not in _WALKS:
        out = []
        for base in C.bases():
            for index in range(C.sequence_count()):
                length = 2 + C.seed_for(base, "seq-all-length", index) % 4
                out.append((base, index, C.sequence_all(base, index, length)))
        _WALKS["all"] = out
    return _WALKS["all"]  # type: ignore[no-any-return]


#: The default run's counts of the `seq-all` walks (the opt-in run is reported, not pinned).
WALK_COUNTS = {"steps": 208, "sequences": 60, "equal-document pairs": 21,
               "sequences with a declare_dependency": 6}


class TestSequencesAll(Checks):
    """Gate items 6, 7, 9 and 10 on every step of every `seq-all` sequence, against the
    tracker; every sequence also as one patch."""

    def test_every_step(self) -> None:
        counts: collections.Counter = collections.Counter()
        kinds: collections.Counter = collections.Counter()
        for base, index, walk in walks():
            origin = C.base_document(base)
            lineage, tracker = P.open_lineage(origin), C.Tracker(origin)
            C.same_as_tracker(self, lineage, tracker)
            seen = {lineage.text: lineage.head}
            for entry in walk.entries:
                with self.subTest(base=base, index=index, entry=entry.id[:12]):
                    ops_json = _js(entry.operations)
                    kinds[ops_json[0]["op"]] += 1
                    frozen = copy.deepcopy(lineage)
                    before = lineage.document()
                    res = P.apply(lineage, entry.operations)
                    self.assertEqual(lineage, frozen)
                    following = tracker.copy()
                    self.assertTrue(following.step(ops_json))
                    self.assertEqual(res.text, C.json_key(following.doc))
                    self.assertTrue(C.t10_accepts(following.doc, _interface(lineage)))
                    _recount(self, before, following.doc, res)
                    self.assertEqual(res.entry, following.head)
                    self.assertEqual(res.id_map.created, tuple(following.created))
                    self.assertEqual(res.id_map.retired, tuple(following.retired_now))
                    self.assertEqual(res.id_map.restored, tuple(following.restored))
                    one = P.commit(lineage, res, STAMP)
                    C.same_as_tracker(self, one, following)
                    undo = P.apply(one, res.inverse)
                    two = P.commit(one, undo, STAMP)
                    self.assertEqual(two.text, C.json_key(before))
                    self.assertEqual(two.live, lineage.live)
                    tombstones_kept(self, lineage, two)
                    self.assertEqual(len(two.entries), len(lineage.entries) + 2)
                    self.assertNotEqual(two.head, lineage.head)
                    for c in following.touched:
                        self.assertEqual(two.history_of(c)[-2:], (res.entry, undo.entry))
                    back = following.copy()
                    self.assertTrue(back.step(_js(res.inverse)))
                    C.same_as_tracker(self, two, back)
                    counts["steps"] += 1
                    if one.text in seen:
                        self.assertNotEqual(seen[one.text], one.head)
                        counts["equal-document pairs"] += 1
                    seen.setdefault(one.text, one.head)
                    lineage, tracker = one, following
            data = json.loads(json.dumps(P.lineage_to_json(lineage)))
            self.assertEqual(P.lineage_from_json(origin, data), lineage)
            self.assertEqual(lineage.text, walk.text)
            counts["sequences"] += 1
            counts["sequences with a declare_dependency"] += any(
                isinstance(op, P.DeclareDependency) for e in walk.entries
                for op in e.operations)
        self.assertGreater(counts["sequences"], 0)
        _REPORT["seq-all walk"] = dict(counts)
        _REPORT["seq-all steps per kind"] = dict(sorted(kinds.items()))
        if not C.full_run():
            self.assertEqual(dict(counts), WALK_COUNTS)

    def test_every_sequence_as_one_patch(self) -> None:
        counts: collections.Counter = collections.Counter()
        for base, index, walk in walks():
            with self.subTest(base=base, index=index):
                origin = P.open_lineage(C.base_document(base))
                rename: Dict[str, str] = {}
                ops_json: List[Dict[str, Any]] = []
                for entry in walk.entries:
                    for i, op in enumerate(entry.operations):
                        j = P.operation_to_json(op)
                        for name in ("case", "keep", "drop", "id"):
                            if name in j and j[name] in rename:
                                j[name] = rename[j[name]]
                        rename[f"{entry.id}.{i}"] = f"new:{len(ops_json)}"
                        ops_json.append(j)
                ops = tuple(P.operation_from_json(j) for j in ops_json)
                res = P.apply(origin, ops)
                self.assertEqual(res.text, walk.text)
                tracker = C.Tracker(C.base_document(base))
                self.assertTrue(tracker.step(ops_json))
                one = P.commit(origin, res, STAMP)
                C.same_as_tracker(self, one, tracker)
                two = P.commit(one, P.apply(one, res.inverse), STAMP)
                self.assertEqual((two.text, two.live), (origin.text, origin.live))
                counts["one-patch sequences"] += 1
                frozen = copy.deepcopy(origin)
                never = P.RemoveParameter("no_such_parameter")
                for position in range(len(ops) + 1):
                    with self.assertRaises(P.PatchRefused) as e:
                        P.apply(origin, ops[:position] + (never,) + ops[position:])
                    self.assertEqual((e.exception.reason, e.exception.index),
                                     (P.MISSING_ADDRESS, position))
                    self.assertEqual(origin, frozen)
                    counts["atomicity insertions"] += 1
        self.assertGreater(counts["one-patch sequences"], 0)
        _REPORT["seq-all as one patch"] = dict(counts)


class TestMeaningOnResults(unittest.TestCase):
    """Items 3 and 5 on the results of the element kinds mixed (seed `meaning-ops`): the
    graph's joint equals the reference evaluator's on every reachable state and ground action,
    and the compiled tables equal it on the first ones."""

    def test_meaning_and_tables(self) -> None:
        pairs: Dict[str, int] = {}
        largest = 0
        for base in C.bases():
            count = (500 if base in C.DOORS else 100) if C.full_run() else 20
            tables = (50 if base in C.DOORS else 10) if C.full_run() else 3
            lineage = P.open_lineage(C.base_document(base))
            done = C.mixed_operations(lineage, base, count, C.sample_budget()[2],
                                      C.ELEMENT_KINDS, "meaning-ops")
            self.assertEqual(len(done), count, base)
            pairs[base] = 0
            for n, (op, res) in enumerate(done):
                with self.subTest(base=base, op=op):
                    domain, problem = accept(res.document(), T10_STAMP)
                    pairs[base] += C.compare_meaning(domain, problem)
                    if n < tables:
                        largest = max(largest, C.compare_tables(domain, problem))
        self.assertTrue(pairs)
        _REPORT["element meaning pairs per base"] = pairs
        _REPORT["element largest compiled table states"] = largest


# ── (i) the second log fuzz: a log with one committed entry of each new kind ────────────────
def _fuzz_log() -> Tuple[P.Lineage, Dict[str, Any]]:
    """A valid log of G8 that holds a committed entry of each new kind: three entries of
    several kinds, as S2a's fuzzed log (one entry per kind made the fuzz take 80 seconds)."""
    tusk, vey = _pred("tusk", "w"), _pred("vey", "w", "zel1")
    star = _pred("vey", "*", "*")
    lineage = _origin()
    for ops in ((P.AddPrecondition("Peek", True, vey),
                 P.AddOutcome("Nudge", "held", (Effect(tusk, False),)),
                 P.AddEffect("Swap", "shifted", False, tusk),
                 P.SetNominalOutcome("Nudge", "slid"),
                 P.AddParameter("novel", ONE, 0),
                 P.DeclareDependency("Swap", star)),
                (P.RemovePrecondition("Peek", True, vey),
                 P.RemoveOutcome("Nudge", "held"),
                 P.RemoveEffect("Swap", "shifted", False, tusk),
                 P.RemoveParameter("novel"),
                 P.SetHiddenPrior((HiddenPrior(_pred("rask", "zel1"), "kappa"),)),
                 P.UndeclareDependency("Swap", star, ("depends_on",))),
                (P.ReplaceSkill("Peek", {"preconditions": [], "outcome_label": "looked"}),)):
        lineage = P.commit(lineage, P.apply(lineage, ops), STAMP)
    return lineage, json.loads(json.dumps(P.lineage_to_json(lineage)))


FUZZ_VALUES: List[Any] = [None, True, "1/0", [], {}, json.loads('"\\ud800"')]


def _paths(value: Any, at: Tuple[Any, ...] = ()) -> List[Tuple[Any, ...]]:
    out = [at]
    if isinstance(value, dict):
        for k in value:
            out += _paths(value[k], at + (k,))
    elif isinstance(value, list):
        for i, x in enumerate(value):
            out += _paths(x, at + (i,))
    return out


def _recompute_ids(data: Any) -> bool:
    """Every entry's head and id recomputed from its stored operations by the test's formula
    (the old ids renamed everywhere), so that a spoiled operation reaches the replay; False
    when the log is too broken for that."""
    try:
        head = data["origin"]
        for n in range(len(data["entries"])):
            entry = data["entries"][n]
            old = entry["id"]
            new = C.restated_entry_id(head, entry["operations"])
            text = json.dumps(data).replace(old, new)
            data.clear()
            data.update(json.loads(text))
            data["entries"][n]["head"] = head
            head = new
        return True
    except Exception:  # noqa: BLE001 - a log this broken is tried as stored only
        return False


#: The fuzz's size and split by reason ("read": a lineage came back), measured.
FUZZ_LOGS = 2231
#: Round two (F2): a stamp's texts are read by `_text`; the logs with a lone surrogate in a
#: stamp move from "read" to "log_mismatch" (was 2039 and 133).
FUZZ_SPLIT = {"log_mismatch": 2057, "read": 115, "unknown_format": 20, "unknown_operation": 39}


class TestLogFuzz(unittest.TestCase):
    """Every spoiled log of the new kinds gives a `PatchRefused` or a lineage, never another
    exception (the same six values at every path as S2a's fuzz)."""

    def test_every_path_and_value(self) -> None:
        lineage, data = _fuzz_log()
        origin = C.base_document("G8")
        self.assertEqual(P.lineage_from_json(origin, data), lineage)
        self.assertEqual(len(data["entries"]), 3)
        outcomes: collections.Counter = collections.Counter()
        logs = 0
        for path in _paths(data):
            spoiled: List[Any] = []
            if path:
                d = copy.deepcopy(data)
                parent = d
                for k in path[:-1]:
                    parent = parent[k]
                del parent[path[-1]]
                spoiled.append(d)
            for value in FUZZ_VALUES:
                if not path:
                    spoiled.append(copy.deepcopy(value))
                    continue
                d = copy.deepcopy(data)
                parent = d
                for k in path[:-1]:
                    parent = parent[k]
                parent[path[-1]] = copy.deepcopy(value)
                spoiled.append(d)
            for d in spoiled:
                for recompute in (False, True):
                    trial = copy.deepcopy(d)
                    if recompute and (not isinstance(trial, dict) or not _recompute_ids(trial)):
                        continue
                    logs += 1
                    try:
                        got = P.lineage_from_json(origin, trial)
                    except P.PatchRefused as e:
                        outcomes[e.reason] += 1
                    else:
                        self.assertIsInstance(got, P.Lineage)
                        outcomes["read"] += 1
        _REPORT["log fuzz of the new kinds"] = dict(outcomes, logs=logs)
        self.assertGreater(logs, 0)
        self.assertEqual(logs, FUZZ_LOGS)
        self.assertEqual(dict(outcomes), FUZZ_SPLIT)

    def test_operation_json(self) -> None:
        """Every new operation is read back from its JSON; a T10 `replace_skill` reads as it
        is (no `ids` key); a malformed field raises `ValueError` only."""
        lineage, data = _fuzz_log()
        ops = [op for e in lineage.entries for op in e.operations]
        self.assertEqual({type(op) for op in ops},
                         set(P.SKILL_OPERATIONS) | set(P.MODEL_OPERATIONS) | {P.ReplaceSkill})
        for op in ops:
            self.assertEqual(P.operation_from_json(P.operation_to_json(op)), op)
        t10 = {"op": "replace_skill", "skill": "Peek", "body": {"outcome_label": "looked"}}
        self.assertEqual(P.operation_to_json(P.operation_from_json(t10)), t10)
        with_ids = P.ReplaceSkill("Peek", {}, {"Peek/outcome": ["x"]})
        self.assertEqual(P.operation_to_json(with_ids)["ids"], {"Peek/outcome": ["x"]})
        self.assertEqual(P.operation_from_json(P.operation_to_json(with_ids)), with_ids)
        for bad in ({"op": "add_precondition", "skill": "Peek", "positive": 1,
                     "literal": {"name": "tusk", "args": ["w"]}, "at": None},
                    {"op": "add_parameter", "name": "q", "prior": {"beta": [1, 1]}, "at": None,
                     "note": ""},
                    {"op": "set_hidden_prior", "hidden_prior": {}},
                    {"op": "replace_skill", "skill": "Peek", "body": []},
                    {"op": "replace_skill", "skill": "Peek", "body": {}, "ids": {"n": "x"}},
                    {"op": "add_outcome", "skill": "Peek", "label": "x", "at": None,
                     "effects": [{"predicate": {"name": "tusk"}, "positive": "yes"}]}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    P.operation_from_json(bad)

    def test_lists_held_by_the_caller(self) -> None:
        """An operation keeps no list the caller holds."""
        effects = [Effect(_pred("tusk", "w"))]
        keys = ["depends_on"]
        body = {"outcome_label": "looked", "effects": []}
        a = P.AddOutcome("Nudge", "held", effects)  # type: ignore[arg-type]
        b = P.UndeclareDependency("Swap", _pred("vey", "*", "*"), keys)  # type: ignore[arg-type]
        c = P.ReplaceSkill("Peek", body)
        effects.append(Effect(_pred("tusk", "w"), False))
        keys.append("x")
        body["effects"].append(1)  # type: ignore[attr-defined]
        self.assertEqual((len(a.effects), b.drop_keys), (1, ("depends_on",)))
        self.assertEqual(c.body_json(), {"outcome_label": "looked", "effects": []})

    def test_operands_are_typed_before_the_entry_id(self) -> None:
        g8 = _origin()
        tusk = _pred("tusk", "w")
        cases = {
            P.AddPrecondition(1, True, tusk): P.MISSING_ADDRESS,             # type: ignore
            P.AddPrecondition("Peek", 1, tusk): P.BAD_ATOM,                  # type: ignore
            P.AddPrecondition("Peek", True, "tusk"): P.BAD_ATOM,             # type: ignore
            P.AddPrecondition("Peek", True, tusk, True): P.MISSING_ADDRESS,  # type: ignore
            P.AddOutcome("Nudge", 1, ()): P.UNKNOWN_NAME,                    # type: ignore
            P.AddOutcome("Nudge", "x", (tusk,)): P.BAD_ATOM,                 # type: ignore
            P.AddParameter("q", (1, 1)): P.EXISTING_CHECK,                   # type: ignore
            P.AddParameter(json.loads('"\\ud800"'), ONE): P.UNKNOWN_NAME,
            P.SetHiddenPrior(((tusk, "kappa"),)): P.BAD_ATOM,                # type: ignore
            P.ReplaceSkill("Peek", "not json"): P.EXISTING_CHECK,
            P.ReplaceSkill("Peek", "{}", (("n", "x"),)): P.MISSING_ADDRESS,  # type: ignore
            P.RemoveEffect("Swap", "shifted", True, tusk, "effects"): P.DROP_KEYS,
        }
        for op, reason in cases.items():
            with self.subTest(op=op):
                frozen = copy.deepcopy(g8)
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, (op,))
                self.assertEqual((e.exception.reason, e.exception.index), (reason, 0))
                self.assertEqual(g8, frozen)


# ── item 15: imports ───────────────────────────────────────────────────────────────────────
class TestRoundTwoFrame(unittest.TestCase):
    """Round two, F1 and F2: the builder's errors are not refusals; a stamp's texts are
    `_text`s in the constructor and the reader."""

    def test_reserved_scope_names_at_open(self) -> None:
        for scope in ("state", "problem"):
            with self.subTest(scope=scope):
                doc = C.base_document("G8")
                doc["domain"]["skills"][2]["name"] = scope
                with self.assertRaises(P.PatchRefused) as e:
                    P.open_lineage(doc)
                self.assertEqual((e.exception.reason, e.exception.index, e.exception.message),
                                 (P.EXISTING_CHECK, None,
                                  f"skill {scope}: the scope name {scope!r} is reserved"))

    def test_a_builder_error_is_not_a_refusal(self) -> None:
        from unittest import mock

        from pomdp.graph import GraphError
        origin = C.base_document("G8")
        g8 = P.open_lineage(origin)
        op = (P.AddPrecondition("Peek", False, _pred("vey", "w", "zel1")),)
        res = P.apply(g8, op)
        one = P.commit(g8, res, STAMP)
        log = json.loads(json.dumps(P.lineage_to_json(one)))

        def broken(*_: Any) -> Any:
            raise GraphError("a defect of the builder")
        calls: List[Tuple[str, Callable[[], Any]]] = [
            ("apply", lambda: P.apply(g8, op)),
            ("commit", lambda: P.commit(g8, res, STAMP)),
            ("open_lineage", lambda: P.open_lineage(origin)),
            ("lineage_from_json", lambda: P.lineage_from_json(origin, log))]
        with mock.patch.object(P, "build_graph", broken):
            for what, call in calls:
                with self.subTest(call=what):
                    with self.assertRaises(GraphError) as e:
                        call()
                    self.assertNotIsInstance(e.exception, P.PatchRefused)
                    self.assertEqual(str(e.exception), "a defect of the builder")
        # and without the patch, all four work
        self.assertEqual(P.lineage_from_json(origin, log).head, one.head)

    def test_stamp_texts(self) -> None:
        lone = json.loads('"\\ud800"')
        good = {"version": "v", "source": "s", "status": P.PROVISIONAL, "evidence": "e",
                "validation": [["a", "b"]]}
        self.assertEqual(P.PatchStamp.from_json(good).to_json(), good)
        for field in ("version", "source", "status", "evidence"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    P.PatchStamp(**{**good, "validation": (("a", "b"),), field: lone})
        for pair in ((lone, "b"), ("a", lone)):
            with self.subTest(pair=pair):
                with self.assertRaises(ValueError):
                    P.PatchStamp("v", "s", validation=(pair,))
        # the reader: a stored log whose stamp holds a lone surrogate is `log_mismatch`
        origin = C.base_document("G8")
        g8 = P.open_lineage(origin)
        one = P.commit(g8, P.apply(g8, (P.AddPrecondition("Peek", False,
                                                          _pred("vey", "w", "zel1")),)),
                       STAMP)
        log = json.loads(json.dumps(P.lineage_to_json(one)))
        stamp_key = next(k for k in log["entries"][0] if "stamp" in k)
        for field in ("version", "source", "evidence"):
            with self.subTest(stored=field):
                bad = copy.deepcopy(log)
                bad["entries"][0][stamp_key][field] = lone
                with self.assertRaises(P.PatchRefused) as e:
                    P.lineage_from_json(origin, bad)
                self.assertEqual(e.exception.reason, P.LOG_MISMATCH)
        bad = copy.deepcopy(log)
        bad["entries"][0][stamp_key]["validation"] = [["a", lone]]
        with self.assertRaises(P.PatchRefused) as e:
            P.lineage_from_json(origin, bad)
        self.assertEqual(e.exception.reason, P.LOG_MISMATCH)

    def test_not_a_document_message(self) -> None:
        doc = C.base_document("G8")
        doc["problem"][json.loads('"\\ud800"')] = 1
        with self.assertRaises(P.PatchRefused) as e:
            P.open_lineage(doc)
        self.assertEqual(e.exception.message,
                         "not a document: a value a written document does not hold (a key "
                         "that is not a text, a tuple, a text that does not encode in UTF-8, "
                         "a container that holds itself)")


# ── round three: the rules J after every operation (C1 to C8, T1 to T5) ───────────────────────
def _body(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    """The written fields of a skill, as a `replace_skill` body."""
    return {k: copy.deepcopy(v) for k, v in _skill(doc, name).items() if k in P.WRITTEN_FIELDS}


class TestRulesAfterEveryOperation(Checks):
    """T1: the reviewer's seven cases, with what round three decides (J1 to J5 hold after every
    operation; the operation that would break one refuses at its own index)."""

    def test_a_parameter_named_before_it_is_declared(self) -> None:
        g8 = _origin()
        body = _body(g8.document(), "Nudge")
        body["outcome_cases"][0]["distribution"]["bernoulli"]["p"] = {"parameter": "novel"}
        one = BetaPrior(Fraction(1), Fraction(1))
        err = self.refused(g8, (P.ReplaceSkill("Nudge", body), P.AddParameter("novel", one)),
                           P.UNKNOWN_NAME, 0)
        self.assertIn("novel", err.message)
        res, _ = self.accepted(g8, (P.AddParameter("novel", one), P.ReplaceSkill("Nudge", body)))
        self.assertEqual(res.inverse[1], P.RemoveParameter("novel", ()))

    def test_the_first_outcome_is_the_nominal_one(self) -> None:
        g8 = _origin()
        self.refused(g8, (P.AddOutcome("Peek", "seen2", ()), P.SetNominalOutcome("Peek", "seen2")),
                     P.UNKNOWN_NAME, 0)
        case = P.AddCase("Peek/outcome", (), Deterministic("looked"), None)
        self.refused(g8, (P.AddOutcome("Peek", "other", ()), P.AddOutcome("Peek", "looked", ()),
                          case), P.UNKNOWN_NAME, 0)
        right = (P.AddOutcome("Peek", "looked", ()), P.AddOutcome("Peek", "seen2", ()),
                 P.SetNominalOutcome("Peek", "seen2"), case)
        res, one = self.accepted(g8, right)
        undo = P.apply(one, res.inverse)
        self.accepted(one, res.inverse)                # the reverse, through every check
        two = P.commit(one, undo, STAMP)
        again = P.commit(two, P.apply(two, undo.inverse), STAMP)
        self.assertEqual((again.text, again.live), (one.text, one.live))

    def test_a_body_holds_the_rules(self) -> None:
        g8 = _origin()
        doc = g8.document()
        both = _body(doc, "Nudge")                     # (d) took adds and deletes tusk(w)
        e = both["outcomes"][1]["effects"][0]
        both["outcomes"][1]["effects"].append({"predicate": e["predicate"],
                                               "positive": not e["positive"]})
        self.refused(g8, (P.ReplaceSkill("Nudge", both),
                          P.RemoveEffect("Nudge", "took", not e["positive"], _pred("tusk", "w"))),
                     P.ADDED_AND_DELETED, 0)
        hidden = _body(doc, "Peek")                    # (e) a hidden precondition
        hidden["preconditions"].append({"name": "rask", "args": ["zel1"]})
        self.refused(g8, (P.ReplaceSkill("Peek", hidden),
                          P.RemovePrecondition("Peek", True, _pred("rask", "zel1"))),
                     P.HIDDEN_PRECONDITION, 0)
        without = _body(doc, "Nudge")                  # (g) the nominal label not declared
        took = next(o for o in without["outcomes"] if o["label"] == "took")
        without["outcomes"] = [o for o in without["outcomes"] if o["label"] != "took"]
        self.refused(g8, (P.ReplaceSkill("Nudge", without),
                          P.AddOutcome("Nudge", "took", tuple(
                              Effect(_pred(x["predicate"]["name"], *x["predicate"]["args"]),
                                     x["positive"]) for x in took["effects"]))),
                     P.UNKNOWN_NAME, 0)
        static = _body(C.base_document("jam"), "Goto")  # a static effect in a body
        static["outcomes"][0]["effects"].append(
            {"predicate": {"name": "handle", "args": ["place"]}, "positive": True})
        self.refused(_origin("jam"), (P.ReplaceSkill("Goto", static),), P.STATIC_EFFECT, 0)
        symbol = _body(doc, "Nudge")                   # a symbol its channel does not hold
        symbol["observation_cases"]["chime"][1]["distribution"] = {"deterministic": "loud"}
        self.refused(g8, (P.ReplaceSkill("Nudge", symbol),), P.UNKNOWN_NAME, 0)

    def test_an_outcome_with_an_effect_twice(self) -> None:
        g8 = _origin()
        body = _body(g8.document(), "Nudge")
        body["outcomes"].append({"label": "extra", "effects": [
            {"predicate": {"name": "tusk", "args": ["w"]}, "positive": True}] * 2})
        res = P.apply(g8, (P.ReplaceSkill("Nudge", body),))   # no duplicate rule on a body
        one = P.commit(g8, res, STAMP)
        self.refused(one, (P.RemoveOutcome("Nudge", "extra"),), P.DUPLICATE, 0)
        built = C.base_document("G8")
        _skill(built, "Nudge")["outcomes"].append(copy.deepcopy(body["outcomes"][-1]))
        origin = P.open_lineage(built)
        self.assertTrue(origin.origin_duplicates)
        self.refused(origin, (P.RemoveOutcome("Nudge", "extra"),), P.DUPLICATE, 0)

    def test_a_restoration_names_declared_labels(self) -> None:
        """RestoreCase can break J3 (a label removed since its retirement): it checks it."""
        g8 = _origin()
        one = P.commit(g8, P.apply(g8, (
            P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),
            P.RemoveCase("Nudge/outcome", "Nudge/outcome#1", ("outcome_cases",)),
            P.RemoveOutcome("Nudge", "slid"))), STAMP)
        err = self.refused(one, (P.RestoreCase("Nudge/outcome", "Nudge/outcome#1"),
                                 P.RestoreCase("Nudge/outcome", "Nudge/outcome#0")),
                           P.UNKNOWN_NAME, 1)
        self.assertIn("slid", err.message)


class TestRequiredKeys(Checks):
    """Round four, J0: a written skill holds `preconditions` and `outcome_label` after every
    operation; a `replace_skill` body without one is refused at the replace."""

    def test_a_body_without_a_required_key(self) -> None:
        g8 = _origin()
        for key in ("preconditions", "outcome_label"):
            with self.subTest(key=key):
                body = _body(g8.document(), "Peek")
                del body[key]
                err = self.refused(g8, (P.ReplaceSkill("Peek", body),
                                        P.AddPrecondition("Peek", True, _pred("tusk", "w"))),
                                   P.EXISTING_CHECK, 0)
                self.assertIn(key, err.message)
        body = _body(g8.document(), "Nudge")           # read by `SetNominalOutcome` next
        del body["outcome_label"]
        err = self.refused(g8, (P.ReplaceSkill("Nudge", body),
                                P.SetNominalOutcome("Nudge", "took")), P.EXISTING_CHECK, 0)
        self.assertIn("outcome_label", err.message)

    def test_an_empty_precondition_list(self) -> None:
        g8 = _origin()
        body = _body(g8.document(), "Peek")
        body["preconditions"] = []
        res, one = self.accepted(g8, (P.ReplaceSkill("Peek", body),
                                      P.AddPrecondition("Peek", True, _pred("tusk", "w"))))
        self.assertEqual(res.inverse[0], P.RemovePrecondition("Peek", True, _pred("tusk", "w")))
        undo = P.apply(one, res.inverse)
        two = P.commit(one, undo, STAMP)
        self.assertEqual((two.text, two.live), (g8.text, g8.live))
        again = P.commit(two, P.apply(two, undo.inverse), STAMP)
        self.assertEqual((again.text, again.live), (one.text, one.live))


def _stored_round_patches(runs: Sequence[str]) -> List[Tuple[str, Dict[str, Any], Any, Any]]:
    """Every stored round patch of T10 and T11 of `runs`: (run, the round's current document,
    the stored patch, the interface), the current document advanced by every committed round
    with `pomdp.repair.apply_patch` (the reviewer's collection, restated)."""
    from pomdp import repair as rp
    from tests import t10_repair as t10
    from tests import t11_runs as R
    out: List[Tuple[str, Dict[str, Any], Any, Any]] = []
    for run in runs:
        if run in R.PLANS:
            plan = R.plan_of(run)
            setup, root = R.setup_for(plan), R.REPLIES
        else:
            plan = t10.plan_of(run)
            setup, root = t10.SETUPS[plan.setup], t10.REPLIES
        summary = json.loads(t10.summary_path(run, root).read_text(encoding="utf-8"))
        for row in [r for r in plan.rows if isinstance(r, t10.RepairRow)]:
            starts = t10.start_models(run, plan, setup, row.start, root)
            for x in summary["rows"][row.name]["samples"]:
                if x["state"] != t10.DONE:
                    continue
                current = copy.deepcopy(starts[x["sample"]].document)
                interface = interface_of(*accept(current, T10_STAMP))
                for r in x["rounds"]:
                    if r["patch"]:
                        out.append((run, copy.deepcopy(current), r["patch"], interface))
                    if r["verdict"] == rp.COMMITTED:
                        current, _ = rp.apply_patch(current, {"diagnosis": [],
                                                              "patch": list(r["patch"])})
                assert current == x["document"]
    return out


def stored_runs() -> Tuple[str, ...]:
    """The stored runs read: the first four by default, all six in the opt-in run (R5: all six
    made the module's default run 75 s, over the 60 s of its brief)."""
    return (("t10dev1", "t10dev2", "t11dev1", "t11test1", "t10test1", "t10test2")
            if C.full_run() else ("t10dev1", "t10dev2", "t11dev1", "t11test1"))


_ENTERED: Dict[Tuple[str, ...], List[Tuple[Any, ...]]] = {}


def entered_round_patches(runs: Tuple[str, ...]) -> List[Tuple[Any, ...]]:
    """The stored round patches of `runs` (`_stored_round_patches`), each read and entered once
    per process and kept (the stored rounds test and the decomposer's report share them):
    (run, the current document, the stored patch, the interface, the lineage opened on the
    current document, the operations `operations_from_t10` gives or the `ValueError` it raises,
    the `Applied` of `apply` or the `PatchRefused` it raises; the last is None when the reader
    refused)."""
    if runs not in _ENTERED:
        out: List[Tuple[Any, ...]] = []
        for run, current, patch, interface in _stored_round_patches(runs):
            lineage = P.open_lineage(current)
            try:
                ops: Any = P.operations_from_t10(patch)
            except ValueError as error:
                out.append((run, current, patch, interface, lineage, error, None))
                continue
            try:
                res: Any = P.apply(lineage, ops)
            except P.PatchRefused as refused:
                res = refused
            out.append((run, current, patch, interface, lineage, ops, res))
        _ENTERED[runs] = out
    return _ENTERED[runs]


#: Per run: patches, accepted by T10, accepted by T12, entered in another order than stored,
#: inverses checked (all 1,103 in the opt-in run; the default run reads the first four, R5).
STORED_COUNTS = {"t10dev1": [54, 53, 53, 1, 53], "t10dev2": [64, 64, 64, 1, 64],
                 "t11dev1": [10, 10, 10, 6, 10], "t11test1": [140, 138, 138, 3, 138],
                 "t10test1": [609, 589, 589, 64, 589], "t10test2": [226, 218, 218, 20, 218]}


class TestStoredRoundPatches(unittest.TestCase):
    """T2: every stored round patch through `operations_from_t10`; T10's side is
    `pomdp.repair.apply_patch`, then `check_document` and `accept`."""

    def test_stored_patches(self) -> None:
        from pomdp import repair as rp
        from pomdp.generation import check_document
        # R5: all six runs made the module's default run 75 s (over the 60 s of the brief), so
        # the default reads the first four and the opt-in run all six
        runs = stored_runs()
        counts = {run: [0, 0, 0, 0, 0] for run in runs}
        for run, current, patch, interface, lineage, ops, res in entered_round_patches(runs):
            with self.subTest(run=run, patch=[j.get("op") for j in patch]):
                n = counts[run]
                n[0] += 1
                patched, _ = rp.apply_patch(copy.deepcopy(current),
                                            {"diagnosis": [], "patch": list(patch)})
                t10_ok = patched is not None and not check_document(patched, interface)
                if t10_ok:
                    t10_ok = C.t10_accepts(patched, interface)
                n[1] += t10_ok
                if isinstance(ops, ValueError):
                    self.assertFalse(t10_ok)
                    continue
                if isinstance(res, P.PatchRefused):
                    self.assertFalse(t10_ok, res.message)
                    continue
                self.assertTrue(t10_ok)
                assert patched is not None
                n[2] += 1
                n[3] += [j["op"] for j in patch] != [P.operation_to_json(o)["op"] for o in ops]
                self.assertEqual(res.text, C.json_key(patched))
                one = P.commit(lineage, res, STAMP)
                undo = P.apply(one, res.inverse)
                two = P.commit(one, undo, STAMP)
                self.assertEqual((two.text, two.live), (lineage.text, lineage.live))
                tombstones_kept(self, lineage, two)
                three = P.commit(two, P.apply(two, undo.inverse), STAMP)
                self.assertEqual((three.text, three.live), (one.text, one.live))
                tombstones_kept(self, one, three)
                data = json.loads(json.dumps(P.lineage_to_json(three)))
                self.assertEqual(P.lineage_from_json(current, data), three)
                n[4] += 1
        _REPORT["stored round patches per run"] = counts
        self.assertEqual(counts, {run: STORED_COUNTS[run] for run in runs})

    def test_the_translator(self) -> None:
        one = {"beta": ["1", "1"]}
        patch = [{"op": "remove_parameter", "name": "a"},
                 {"op": "replace_skill", "skill": "S", "body": {"preconditions": []}},
                 {"op": "remove_parameter", "name": "b"},
                 {"op": "set_hidden_prior", "hidden_prior": []},
                 {"op": "add_parameter", "name": "c", "prior": one},
                 {"op": "add_parameter", "name": "b", "prior": one}]
        got = [P.operation_to_json(o) for o in P.operations_from_t10(patch)]
        self.assertEqual([(j["op"], j.get("name", j.get("skill"))) for j in got],
                         [("remove_parameter", "b"), ("add_parameter", "c"),
                          ("add_parameter", "b"), ("replace_skill", "S"),
                          ("set_hidden_prior", None), ("remove_parameter", "a")])
        for bad in (None, {}, [None], [{"op": "add_case"}], [{"op": "add_parameter", "name": "x"}],
                    [{"op": "add_parameter", "name": "x", "prior": one, "at": 0}],
                    [{"op": "remove_parameter", "name": "x", "drop_keys": []}],
                    [{"op": "add_parameter", "name": 5, "prior": one}],
                    [{"op": "add_parameter", "name": "x", "prior": {"beta": [1, 1]}}]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    P.operations_from_t10(bad)


def _shuffled(base: str, index: int, walk: Any) -> List[Dict[str, Any]]:
    """The sequence as one patch (local references for the cases it creates), its operations
    in the order `random.Random(seed_for(base, "seq-all-shuffle", index))` shuffles them, each
    local reference renamed to its operation's new place."""
    import random
    rename: Dict[str, str] = {}
    ops_json: List[Dict[str, Any]] = []
    for entry in walk.entries:
        for i, op in enumerate(entry.operations):
            j = P.operation_to_json(op)
            for name in ("case", "keep", "drop", "id"):
                if name in j and j[name] in rename:
                    j[name] = rename[j[name]]
            rename[f"{entry.id}.{i}"] = f"new:{len(ops_json)}"
            ops_json.append(j)
    order = list(range(len(ops_json)))
    random.Random(C.seed_for(base, "seq-all-shuffle", index)).shuffle(order)
    place = {old: new for new, old in enumerate(order)}
    out = []
    for old in order:
        j = copy.deepcopy(ops_json[old])
        for name in ("case", "keep", "drop", "id"):
            if isinstance(j.get(name), str) and j[name].startswith("new:"):
                j[name] = f"new:{place[int(j[name][4:])]}"
        out.append(j)
    return out


#: The default run's shuffled patches: accepted, and refused per reason.
SHUFFLE_COUNTS = {"accepted": 57, "missing_address": 3}


class TestShuffledPatches(unittest.TestCase):
    """T3: each `seq-all` sequence as one patch in a seeded shuffled order."""

    def test_shuffled(self) -> None:
        counts: collections.Counter = collections.Counter()
        for base, index, walk in walks():
            with self.subTest(base=base, index=index):
                origin = P.open_lineage(C.base_document(base))
                ops = tuple(P.operation_from_json(j) for j in _shuffled(base, index, walk))
                frozen = copy.deepcopy(origin)
                try:
                    res = P.apply(origin, ops)
                except P.PatchRefused as e:
                    self.assertEqual(origin, frozen)
                    counts[e.reason] += 1
                    continue
                counts["accepted"] += 1
                one = P.commit(origin, res, STAMP)
                undo = P.apply(one, res.inverse)
                two = P.commit(one, undo, STAMP)
                self.assertEqual((two.text, two.live), (origin.text, origin.live))
                tombstones_kept(self, origin, two)
                three = P.commit(two, P.apply(two, undo.inverse), STAMP)
                self.assertEqual((three.text, three.live), (one.text, one.live))
                tombstones_kept(self, one, three)
                data = json.loads(json.dumps(P.lineage_to_json(three)))
                self.assertEqual(P.lineage_from_json(C.base_document(base), data), three)
        _REPORT["shuffled patches"] = dict(counts)
        if not C.full_run():
            self.assertEqual(dict(counts), SHUFFLE_COUNTS)


class TestSurvivingInjections(Checks):
    """T4 and T5: the review's surviving injected errors, one row each."""

    def test_an_observation_case_names_a_parameter(self) -> None:
        self.refused(_origin(), (P.RemoveParameter("sigma"),), P.PARAMETER_IN_USE, 0)

    def test_a_removed_parameter_is_unknown_later(self) -> None:
        self.refused(_origin(), (
            P.SetHiddenPrior((HiddenPrior(_pred("rask", "zel1"), "kappa"),)),
            P.RemoveParameter("zeta"),
            P.SetDistribution("Nudge/outcome", "Nudge/outcome#0",
                              Bernoulli("zeta", "slid", "took"))), P.UNKNOWN_NAME, 2)

    def test_coverage_at_the_last_operation_on_the_skill(self) -> None:
        g8 = _origin()
        declared = P.commit(g8, P.apply(g8, (P.DeclareDependency("Peek", _pred("tusk", "w")),)),
                            STAMP)
        body = _body(declared.document(), "Peek")
        body["negative_preconditions"] = [{"name": "vey", "args": ["w", "zel1"]}]
        self.refused(declared, (P.ReplaceSkill("Peek", body),), P.UNDECLARED_DEPENDENCY, 0)
        self.refused(g8, (P.DeclareDependency("Peek", _pred("tusk", "w")),
                          P.AddPrecondition("Peek", False, _pred("vey", "w", "zel1"))),
                     P.UNDECLARED_DEPENDENCY, 1)

    def test_ill_typed_ids(self) -> None:
        g8 = _origin()
        body = _body(g8.document(), "Peek")
        for ids in (5, "x", (("Peek/outcome", 5),), (5,), (("a", "b", "c"),)):
            with self.subTest(ids=ids):
                with self.assertRaises(P.PatchRefused):
                    P.apply(g8, (P.ReplaceSkill("Peek", body, ids),))  # type: ignore[arg-type]

    def test_ids_of_another_node_and_twice(self) -> None:
        """A channel `bell` whose symbols are Nudge's labels, so that a case of Nudge's outcome
        node and one of its bell node can have equal content: only the node rule refuses."""
        built = C.base_document("G8")
        built["domain"]["observation_channels"].append({"name": "bell",
                                                        "symbols": ["slid", "took"]})
        took = {"when": [], "distribution": {"deterministic": "took"}}
        _skill(built, "Nudge")["observation_cases"]["bell"] = [copy.deepcopy(took)]
        origin = P.open_lineage(built)
        body = _body(origin.document(), "Nudge")
        gone = P.commit(origin, P.apply(origin, (P.ReplaceSkill("Nudge", body),)), STAMP)
        live = dict(origin.live)
        ids = {node: list(live[node]) for node in live if node.startswith("Nudge/")}
        P.apply(gone, (P.ReplaceSkill("Nudge", body, {n: tuple(c) for n, c in ids.items()}),))
        swapped = copy.deepcopy(ids)                   # the outcome's last case <-> bell's
        swapped["Nudge/outcome"][-1], swapped["Nudge/observation/bell"][0] = \
            swapped["Nudge/observation/bell"][0], swapped["Nudge/outcome"][-1]
        err = self.refused(gone, (P.ReplaceSkill("Nudge", body, {
            n: tuple(c) for n, c in swapped.items()}),), P.MISSING_ADDRESS, 0)
        self.assertIn("is a case of", err.message)
        twice = copy.deepcopy(body)                    # the same case twice in the body
        twice["outcome_cases"] = [copy.deepcopy(took), copy.deepcopy(took)]
        doubled = copy.deepcopy(ids)
        doubled["Nudge/outcome"] = [ids["Nudge/outcome"][-1]] * 2
        err = self.refused(gone, (P.ReplaceSkill("Nudge", twice, {
            n: tuple(c) for n, c in doubled.items()}),), P.MISSING_ADDRESS, 0)
        self.assertIn("named twice", err.message)

    def test_a_body_not_in_the_written_form(self) -> None:
        """T5: a literal of a predicate without arguments written without `args`."""
        built = C.base_document("G8")
        built["domain"]["predicates"].append({"name": "ding", "param_types": [], "fluent": True})
        origin = P.open_lineage(built)
        body = _body(origin.document(), "Peek")
        body["preconditions"].append({"name": "ding"})
        patched = origin.document()
        _skill(patched, "Peek")["preconditions"].append({"name": "ding"})
        self.assertTrue(C.t10_accepts(patched, _interface(origin)))
        self.refused(origin, (P.ReplaceSkill("Peek", body),), P.NOT_CANONICAL, 0)


class TestRoundThreeForms(unittest.TestCase):
    """C5 and C7."""

    def test_a_body_given_as_text(self) -> None:
        g8 = _origin()
        body = _body(g8.document(), "Peek")
        text = json.dumps(body, indent=1)               # not the canonical text
        op = P.ReplaceSkill("Peek", text)
        self.assertEqual(op.body, C.json_key(body))
        self.assertEqual(op, P.ReplaceSkill("Peek", body))
        self.assertEqual(P.operation_from_json(P.operation_to_json(op)), op)
        self.assertEqual(P.ReplaceSkill("Peek", "[1]").body, "[1]")   # left for the typing
        self.assertEqual(P.ReplaceSkill("Peek", "{").body, "{")
        one = P.commit(g8, P.apply(g8, (op,)), STAMP)
        data = json.loads(json.dumps(P.lineage_to_json(one)))
        self.assertEqual(P.lineage_from_json(C.base_document("G8"), data), one)

    def test_written_fields_equal_t10s(self) -> None:
        from pomdp import repair as rp
        self.assertEqual(P.WRITTEN_FIELDS, rp.WRITTEN_FIELDS)
        self.assertEqual(C.T10_WRITTEN_FIELDS, rp.WRITTEN_FIELDS)
        self.assertEqual(P.FIXED_SKILL_FIELDS, rp.FIXED_SKILL_FIELDS)
        self.assertEqual(P.T10_FORMS, rp.OPERATIONS)

    def test_the_corpus_imports_no_private_name(self) -> None:
        import inspect
        source = inspect.getsource(C)
        self.assertNotRegex(source, r"from pomdp\.patch import _|P\._[a-z]")


# ── round five (R1 to R4) ─────────────────────────────────────────────────────────────────────
def _cases(doc: Dict[str, Any], node: str) -> List[Dict[str, Any]]:
    name, _, rest = node.partition("/")
    s = _skill(doc, name)
    return s["outcome_cases"] if rest == "outcome" else s["observation_cases"][rest.split("/")[1]]


class TestIdsNameARetiredList(Checks):
    """R1: the ids of a `replace_skill` name each node's list as it was retired."""

    def refused_chain(self, lineage: P.Lineage, ops: Sequence[Any], index: int) -> None:
        err = self.refused(lineage, ops, P.MISSING_ADDRESS, index)
        self.assertIn("do not name a list as it was retired", err.message)

    def test_the_three_cases(self) -> None:
        g4 = _origin("G4")
        node = "Swap/observation/signal"
        a, b = dict(g4.live)[node]
        ca, cb = _cases(g4.document(), node)
        body = _body(g4.document(), "Swap")
        body["observation_cases"]["signal"] = [copy.deepcopy(ca)]
        self.refused_chain(g4, (P.RemoveCase(node, a), P.ReplaceSkill("Swap", body, {node: (a,)}),
                                P.AddCase(node, (), Deterministic(
                                    cb["distribution"]["deterministic"]), None)), 1)
        g1 = _origin("G1")
        node = "Coax/outcome"
        a, x, b = dict(g1.live)[node]
        ca, cx, cb = _cases(g1.document(), node)
        body = _body(g1.document(), "Coax")
        body["outcome_cases"] = [copy.deepcopy(ca), copy.deepcopy(cb)]
        self.refused_chain(g1, (P.RemoveCase(node, a), P.RemoveCase(node, b),
                                P.ReplaceSkill("Coax", body, {node: (a, b)})), 2)
        body = _body(g1.document(), "Coax")
        body["outcome_cases"] = [copy.deepcopy(cx)]
        self.refused_chain(g1, (P.MergeCases(node, b, x), P.ReplaceSkill("Coax", body, {node: (x,)}),
                                P.AddCase(node, (), Deterministic("took"), None)), 1)

    def test_a_replace_keeps_earlier_tombstones(self) -> None:
        """A lineage holding cases retired by a replace; a replace that restores them in another
        order is refused, a replace without ids and one with the chain ids are accepted, and
        after each committed inverse the earlier restorations are accepted with the same
        bytes (the reviewer's `q7`)."""
        g1 = _origin("G1")
        node = "Peek/observation/chime"
        p0, p1, p2 = dict(g1.live)[node]
        body = _body(g1.document(), "Peek")
        one = P.commit(g1, P.apply(g1, (P.ReplaceSkill("Peek", body),)), STAMP)
        restore = (P.RestoreCase(node, p2), P.RestoreCase(node, p1), P.RestoreCase(node, p0))
        before = P.apply(one, restore).text
        swapped = copy.deepcopy(body)
        c = swapped["observation_cases"]["chime"]
        swapped["observation_cases"]["chime"] = [c[1], c[0], c[2]]
        self.refused_chain(one, (P.ReplaceSkill("Peek", swapped, {node: (p1, p0, p2)}),), 0)
        chain = {n: tuple(ids) for n, ids in g1.live if n.startswith("Peek/")}
        for ops in ((P.ReplaceSkill("Peek", body),), (P.ReplaceSkill("Peek", body, chain),)):
            with self.subTest(ids=ops[0].ids):
                res = P.apply(one, ops)
                two = P.commit(one, res, STAMP)
                three = P.commit(two, P.apply(two, res.inverse), STAMP)
                self.assertEqual((three.text, three.live), (one.text, one.live))
                tombstones_kept(self, one, three)
                self.assertEqual(P.apply(three, restore).text, before)

    def test_a_replace_keeps_tombstones_a_removal_made(self) -> None:
        """Cleanup point 5: the row above on cases removals retired (the list emptied and its
        keys dropped, so that its last case is followed by none)."""
        g1 = _origin("G1")
        node = "Peek/observation/chime"
        p0, p1, p2 = dict(g1.live)[node]
        self.assertEqual(list(_skill(g1.document(), "Peek")["observation_cases"]), ["chime"])
        body = _body(g1.document(), "Peek")
        one = P.commit(g1, P.apply(g1, (
            P.RemoveCase(node, p0), P.RemoveCase(node, p1),
            P.RemoveCase(node, p2, ("observation_cases.chime", "observation_cases")))), STAMP)
        self.assertEqual([(t.id, t.followed_by) for t in one.retired],
                         [(p0, p1), (p1, p2), (p2, None)])
        restore = (P.RestoreCase(node, p2), P.RestoreCase(node, p1), P.RestoreCase(node, p0))
        before = P.apply(one, restore).text
        self.assertEqual(before, g1.text)
        swapped = copy.deepcopy(body)
        c = swapped["observation_cases"]["chime"]
        swapped["observation_cases"]["chime"] = [c[1], c[0], c[2]]
        self.refused_chain(one, (P.ReplaceSkill("Peek", swapped, {node: (p1, p0, p2)}),), 0)
        for ops in ((P.ReplaceSkill("Peek", body),),
                    (P.ReplaceSkill("Peek", body, {node: (p0, p1, p2)}),)):
            with self.subTest(ids=ops[0].ids):
                res = P.apply(one, ops)
                two = P.commit(one, res, STAMP)
                three = P.commit(two, P.apply(two, res.inverse), STAMP)
                self.assertEqual((three.text, three.live), (one.text, one.live))
                tombstones_kept(self, one, three)
                self.assertEqual(P.apply(three, restore).text, before)

    def test_a_merge_tombstone_through_a_replace(self) -> None:
        """Cleanup point 3 (ADR T12 Amendment 7, point 1): a `replace_skill` with `ids` that
        restores a case a merge retired, and its inverse, lose the tombstone's record of the
        merge; a later restoration of that case then returns a removal as its inverse, where
        it returns a merge without the round trip; the bytes and the ids are the same."""
        g8 = _origin()
        out, chime = "Nudge/outcome", "Nudge/observation/chime"
        o0, o1 = g8.ids(out)
        merged = P.commit(g8, P.apply(g8, (P.MergeCases(out, o1, o0),)), STAMP)
        stone = merged.tombstone(o0)
        assert stone is not None
        self.assertEqual((stone.followed_by, stone.merged_into), (o1, o1))
        body = _body(merged.document(), "Nudge")
        gone = P.commit(merged, P.apply(merged, (P.ReplaceSkill("Nudge", body),)), STAMP)
        only = {out: (o1,), chime: g8.ids(chime)}
        # without the round trip: o1 back by ids, then o0 restored: its inverse is the merge
        plain = P.commit(gone, P.apply(gone, (P.ReplaceSkill("Nudge", body, only),)), STAMP)
        first = P.apply(plain, (P.RestoreCase(out, o0),))
        self.assertEqual(first.inverse, (P.MergeCases(out, o1, o0),))
        # with the round trip through the merge tombstone
        trip = P.apply(gone, (P.ReplaceSkill("Nudge", _body(g8.document(), "Nudge"),
                                             {out: (o0, o1), chime: g8.ids(chime)}),))
        self.assertEqual(trip.id_map.restored, (o0, o1) + g8.ids(chime))
        back = P.commit(gone, trip, STAMP)
        back = P.commit(back, P.apply(back, trip.inverse), STAMP)
        self.assertEqual((back.text, back.live), (gone.text, gone.live))
        stone = back.tombstone(o0)
        assert stone is not None
        self.assertEqual((stone.followed_by, stone.merged_into), (o1, None))
        later = P.commit(back, P.apply(back, (P.ReplaceSkill("Nudge", body, only),)), STAMP)
        second = P.apply(later, (P.RestoreCase(out, o0),))
        self.assertEqual(second.inverse, (P.RemoveCase(out, o0, ()),))
        self.assertEqual(second.text, first.text)
        self.assertEqual(P.commit(later, second, STAMP).live, P.commit(plain, first, STAMP).live)


class TestTranslatorShapes(unittest.TestCase):
    """R2: the order rule for a parameter two operations name, a `null` hidden prior, and the
    written form of a prior."""

    ONE = {"beta": ["1", "1"]}
    B23 = {"beta": ["1/2", "3/2"]}

    def both_sides(self, doc: Dict[str, Any], patch: List[Dict[str, Any]]) -> P.Applied:
        from pomdp import repair as rp
        from pomdp.generation import check_document
        patched, errs = rp.apply_patch(copy.deepcopy(doc), {"diagnosis": [], "patch": patch})
        self.assertIsNotNone(patched, errs)
        assert patched is not None
        lineage = P.open_lineage(doc)
        interface = _interface(lineage)
        self.assertEqual(check_document(patched, interface), [])
        accept(patched, T10_STAMP)
        res = P.apply(lineage, P.operations_from_t10(patch))
        self.assertEqual(res.text, C.json_key(P.written_document(*accept(patched, T10_STAMP))))
        one = P.commit(lineage, res, STAMP)
        undo = P.apply(one, res.inverse)
        two = P.commit(one, undo, STAMP)
        self.assertEqual((two.text, two.live), (lineage.text, lineage.live))
        three = P.commit(two, P.apply(two, undo.inverse), STAMP)
        self.assertEqual((three.text, three.live), (one.text, one.live))
        return res

    def test_a_parameter_two_operations_name(self) -> None:
        g8 = C.base_document("G8")
        res = self.both_sides(g8, [{"op": "add_parameter", "name": "x", "prior": self.ONE},
                                   {"op": "remove_parameter", "name": "x"},
                                   {"op": "add_parameter", "name": "x", "prior": self.B23}])
        self.assertEqual(res.text, C.json_key(res.document()))
        spare = copy.deepcopy(g8)
        spare["domain"]["parameters"].append({"name": "spare", "prior": self.ONE})
        self.both_sides(spare, [{"op": "remove_parameter", "name": "spare"},
                                {"op": "add_parameter", "name": "spare", "prior": self.B23},
                                {"op": "remove_parameter", "name": "spare"},
                                {"op": "add_parameter", "name": "spare", "prior": self.ONE}])
        body = _body(g8, "Nudge")
        body["outcome_cases"][0]["distribution"]["bernoulli"]["p"] = {"parameter": "x"}
        patch = [{"op": "add_parameter", "name": "x", "prior": self.ONE},
                 {"op": "replace_skill", "skill": "Nudge", "body": body},
                 {"op": "remove_parameter", "name": "x"},
                 {"op": "add_parameter", "name": "x", "prior": self.B23},
                 {"op": "remove_parameter", "name": "kappa"}]
        self.assertEqual([P.operation_to_json(o)["op"] for o in P.operations_from_t10(patch)],
                         ["add_parameter", "remove_parameter", "add_parameter", "replace_skill",
                          "remove_parameter"])
        self.both_sides(g8, patch)

    def test_the_reader_order_for_a_parameter_named_twice(self) -> None:
        """Cleanup point 1, no behavior change: three shapes of a patch that names one
        parameter in two operations. The reader's order is refused (the reason and index it
        has today); the stored order is accepted with T10's bytes."""
        from pomdp import repair as rp
        g8 = C.base_document("G8")
        lineage = P.open_lineage(g8)

        def nudge(parameter: str) -> Dict[str, Any]:
            body = _body(g8, "Nudge")
            body["outcome_cases"][0]["distribution"]["bernoulli"]["p"] = {"parameter": parameter}
            return body
        rows = {
            # the replace stops naming kappa and names sigma; kappa removed and added again
            "replace": ([{"op": "replace_skill", "skill": "Nudge", "body": nudge("sigma")},
                         {"op": "remove_parameter", "name": "kappa"},
                         {"op": "add_parameter", "name": "kappa", "prior": self.ONE}],
                        ["remove_parameter", "add_parameter", "replace_skill"],
                        (P.PARAMETER_IN_USE, 0)),
            # the hidden prior stops naming zeta and names sigma; zeta removed and added again
            "hidden prior": ([{"op": "set_hidden_prior", "hidden_prior": [
                {"literal": {"name": "rask", "args": ["zel1"]}, "p": {"parameter": "sigma"}}]},
                              {"op": "remove_parameter", "name": "zeta"},
                              {"op": "add_parameter", "name": "zeta", "prior": self.ONE}],
                             ["remove_parameter", "add_parameter", "set_hidden_prior"],
                             (P.PARAMETER_IN_USE, 0)),
            # x added, named by a replace, no longer named by a second, removed
            "two replaces": ([{"op": "add_parameter", "name": "x", "prior": self.ONE},
                              {"op": "replace_skill", "skill": "Nudge", "body": nudge("x")},
                              {"op": "replace_skill", "skill": "Nudge",
                               "body": _body(g8, "Nudge")},
                              {"op": "remove_parameter", "name": "x"}],
                             ["add_parameter", "remove_parameter", "replace_skill",
                              "replace_skill"],
                             (P.UNKNOWN_NAME, 2)),
        }
        for name, (patch, order, refusal) in rows.items():
            with self.subTest(row=name):
                ops = P.operations_from_t10(patch)
                self.assertEqual([op.NAME for op in ops], order)
                with self.assertRaises(P.PatchRefused) as caught:
                    P.apply(lineage, ops)
                self.assertEqual((caught.exception.reason, caught.exception.index), refusal)
                stored = tuple(P.operations_from_t10([j])[0] for j in patch)
                self.assertEqual([op.NAME for op in stored], [j["op"] for j in patch])
                patched, errs = rp.apply_patch(copy.deepcopy(g8),
                                               {"diagnosis": [], "patch": patch})
                self.assertIsNotNone(patched, errs)
                self.assertEqual(P.apply(lineage, stored).text, C.json_key(patched))

    def test_malformed_input(self) -> None:
        """Cleanup point 6, a behavior change of the reader on malformed input only: an empty
        parameter or skill name, a body that holds a NaN (or an infinity) and a tuple where a
        list is asked are refused with `ValueError`."""
        body = {"preconditions": [], "effects": [], "outcome_label": "looked"}
        for name, bad in (
                ("empty add_parameter name", [{"op": "add_parameter", "name": "",
                                               "prior": self.ONE}]),
                ("empty remove_parameter name", [{"op": "remove_parameter", "name": ""}]),
                ("empty skill name", [{"op": "replace_skill", "skill": "", "body": body}]),
                ("a NaN in a body", [{"op": "replace_skill", "skill": "Peek",
                                      "body": {**body, "effects": [float("nan")]}}]),
                ("an infinity in a body", [{"op": "replace_skill", "skill": "Peek",
                                            "body": {**body, "preconditions": [
                                                {"name": "tusk", "args": [float("inf")]}]}}]),
                ("a negative infinity in a body", [{"op": "replace_skill", "skill": "Peek",
                                                    "body": {**body, "effects": [
                                                        float("-inf")]}}]),
                ("a tuple for the patch", ({"op": "remove_parameter", "name": "x"},)),
        ):
            with self.subTest(input=name):
                with self.assertRaises(ValueError) as caught:
                    P.operations_from_t10(bad)
                self.assertNotIsInstance(caught.exception, P.PatchRefused)
        # the same forms, well formed, are read
        self.assertEqual(len(P.operations_from_t10(
            [{"op": "replace_skill", "skill": "Peek", "body": body}])), 1)

    def test_a_null_hidden_prior(self) -> None:
        with self.assertRaises(ValueError):
            P.operations_from_t10([{"op": "set_hidden_prior", "hidden_prior": None}])

    def test_a_prior_outside_the_written_form(self) -> None:
        g8 = C.base_document("G8")
        res = self.both_sides(g8, [{"op": "add_parameter", "name": "x",
                                    "prior": {"beta": ["2/2", "1"]}}])
        self.assertIn({"name": "x", "prior": {"beta": ["1", "1"]}},
                      res.document()["domain"]["parameters"])


class TestRoundFiveRows(Checks):
    """R3: the surviving injected errors of the closing read, one row each."""

    def test_rows(self) -> None:
        g8 = _origin()
        doc = g8.document()
        body = _body(doc, "Peek")                      # 1. a hidden negative precondition
        body["negative_preconditions"] = [{"name": "rask", "args": ["zel1"]}]
        self.refused(g8, (P.ReplaceSkill("Peek", body),
                          P.RemovePrecondition("Peek", False, _pred("rask", "zel1"),
                                               ("negative_preconditions",))),
                     P.HIDDEN_PRECONDITION, 0)
        body = _body(doc, "Nudge")                     # 2. outcomes [slid, other], nominal took
        for o in body["outcomes"]:
            if o["label"] == "took":
                o["label"] = "other"
        body["outcome_cases"] = json.loads(json.dumps(body["outcome_cases"]).replace(
            '"took"', '"other"'))
        self.refused(g8, (P.ReplaceSkill("Nudge", body), P.SetNominalOutcome("Nudge", "other")),
                     P.UNKNOWN_NAME, 0)
        body = _body(doc, "Swap")                      # 3. plain effects add and delete
        e = body["effects"][0]
        body["effects"] = body["effects"] + [{"predicate": e["predicate"],
                                              "positive": not e["positive"]}]
        self.refused(g8, (P.ReplaceSkill("Swap", body), P.RemoveEffect(
            "Swap", body["outcome_label"], not e["positive"],
            _pred(e["predicate"]["name"], *e["predicate"]["args"]))), P.ADDED_AND_DELETED, 0)
        empty = _origin("G8", lambda d: _skill(d, "Peek").__setitem__("outcomes", []))
        self.refused(empty, (P.AddOutcome("Peek", "seen2", ()),       # 4.
                             P.SetNominalOutcome("Peek", "seen2")), P.UNKNOWN_NAME, 0)
        self.accepted(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),    # 5.
                           P.RemoveOutcome("Nudge", "slid"), P.RemoveOutcome("Nudge", "took"),
                           P.RemoveCase("Nudge/outcome", "Nudge/outcome#1", ("outcome_cases",))))
        body = _body(doc, "Nudge")                     # 6. a case atom of the wrong type
        body["outcome_cases"][0]["when"] = [{"literal": {"name": "tusk", "args": ["zel1"]},
                                             "positive": True}]
        self.refused(g8, (P.ReplaceSkill("Nudge", body),), P.BAD_ATOM, 0)
        with self.assertRaises(ValueError):            # 7.
            P.operations_from_t10([{"op": "remove_parameter", "name": ["x"]}])

    def test_cleanup_point_7(self) -> None:
        """The three injected errors of the closing read that no test caught, one row each."""
        g8 = _origin()
        vey = _pred("vey", "w", "zel1")
        # (a) a literal both added and deleted: the same literal with both signs clashes; a
        # delete with a wildcard beside a ground add of the same predicate is the move pattern
        # and clashes with nothing, in either order
        self.refused(g8, (P.AddEffect("Nudge", "took", True, vey),
                          P.AddEffect("Nudge", "took", False, vey)), P.ADDED_AND_DELETED, 1)
        for ops in ((P.AddEffect("Nudge", "took", True, vey),
                     P.AddEffect("Nudge", "took", False, _pred("vey", "w", "*"))),
                    (P.AddEffect("Nudge", "took", False, _pred("vey", "w", "*")),
                     P.AddEffect("Nudge", "took", True, vey))):
            with self.subTest(ops=ops):
                self.accepted(g8, ops)
        # (b) which text of a body is rewritten: the text of a JSON object, to its canonical
        # text; any other text is left as it is
        for text, want in ((' {"b": [1, 2]} ', '{"b":[1,2]}'), ('[1, 2]', '[1, 2]'),
                           ('"x"', '"x"'), ('{"b": 1', '{"b": 1')):
            with self.subTest(text=text):
                self.assertEqual(P.ReplaceSkill("Peek", text).body, want)
        # (c) the declared labels of a skill without outcomes: its nominal label. Peek declares
        # none: a case naming `looked` is accepted at its operation, and so is the removal of
        # the only outcome while a case still names it
        self.accepted(g8, (P.AddCase("Peek/outcome", (), Deterministic("looked")),
                           P.RemoveCase("Peek/outcome", "new:0", ("outcome_cases",))))
        self.refused(g8, (P.AddCase("Peek/outcome", (), Deterministic("seen")),),
                     P.UNKNOWN_NAME, 0)
        self.accepted(g8, (P.AddOutcome("Peek", "looked", ()),
                           P.AddCase("Peek/outcome", (), Deterministic("looked")),
                           P.RemoveOutcome("Peek", "looked", ("outcomes",)),
                           P.RemoveCase("Peek/outcome", "new:1", ("outcome_cases",))))


#: R4's default counts: accepted, and refused per reason.
MEND_COUNTS = {"accepted": 435, "duplicate": 24, "hidden_precondition": 22,
               "missing_address": 72, "outcome_in_use": 21, "static_effect": 56,
               "undeclared_dependency": 67, "unknown_name": 45, "wildcard": 86}


class TestReplaceMixed(unittest.TestCase):
    """R4: `[ReplaceSkill(S, S in D), u]` and `[c, ReplaceSkill(S, S at the origin)]` for the
    first sampled candidates `c` (seed `mend`) whose tracker edit gives a document `D`; `u` is
    `C.mend_operation` (built by rule from `c` and the origin)."""

    def test_mixed(self) -> None:
        per = 400 if C.full_run() else 12
        counts: collections.Counter = collections.Counter()
        for base in C.bases():
            origin = P.open_lineage(C.base_document(base))
            doc = origin.document()
            for kind in C.MEND_KINDS:
                blocks = C.candidate_operations(origin, base, kind)
                taken = 0
                for c in C.seeded_candidates(blocks, C.seed_for(base, f"mend:{kind}", 0),
                                             C.candidate_count(blocks)):
                    if taken >= per:
                        break
                    j = P.operation_to_json(c)
                    want = C.tracker_edit(doc, j)
                    u = C.mend_operation(doc, j)
                    if want is None or u is None:
                        continue
                    taken += 1
                    name = j["skill"]
                    for shape, ops in (("replace first", (P.ReplaceSkill(name, _body(want, name)),
                                                          u)),
                                       ("candidate first", (c, P.ReplaceSkill(name,
                                                                              _body(doc, name))))):
                        with self.subTest(base=base, ops=ops):
                            counts[self.one(origin, ops, shape)] += 1
        _REPORT["replace mixed with one operation"] = dict(counts)
        self.assertGreater(counts["accepted"], 0)
        if not C.full_run():
            self.assertEqual(dict(counts), MEND_COUNTS)

    def one(self, origin: P.Lineage, ops: Tuple[Any, ...], shape: str) -> str:
        """Cleanup point 4: the index of a refusal is the one its rule names. With the replace
        first, the replace holds the body to the rules J (index 0); the duplicate rule is not
        applied to a body, so the operation after it meets a duplicate the body holds, and it
        names what a body cannot carry (`depends_on`) as missing (index 1). With the candidate
        first, the candidate's own refusal (index 0), except the coverage of declared
        dependencies, which names the last operation on the skill, the replace (index 1). An
        accepted pair ends at the origin's bytes, except a `declare_dependency` with the
        replace after it, which a body cannot undo: it ends at the candidate's bytes."""
        frozen = copy.deepcopy(origin)
        try:
            res = P.apply(origin, ops)
        except P.PatchRefused as e:
            self.assertEqual(origin, frozen)
            self.assertIn(e.reason, P.REASONS)
            late = ((P.DUPLICATE, P.MISSING_ADDRESS) if shape == "replace first"
                    else (P.UNDECLARED_DEPENDENCY,))
            self.assertEqual(e.index, 1 if e.reason in late else 0, e.message)
            return e.reason
        if shape == "candidate first" and isinstance(ops[0], P.DeclareDependency):
            self.assertEqual(res.text, P.apply(origin, ops[:1]).text)
            self.assertNotEqual(res.text, origin.text)
        else:
            self.assertEqual(res.text, origin.text)
        one = P.commit(origin, res, STAMP)
        undo = P.apply(one, res.inverse)
        two = P.commit(one, undo, STAMP)
        self.assertEqual((two.text, two.live), (origin.text, origin.live))
        tombstones_kept(self, origin, two)
        three = P.commit(two, P.apply(two, undo.inverse), STAMP)
        self.assertEqual((three.text, three.live), (one.text, one.live))
        tombstones_kept(self, one, three)
        data = json.loads(json.dumps(P.lineage_to_json(three)))
        self.assertEqual(P.lineage_from_json(origin.origin(), data), three)
        return "accepted"


def _with_list(body: Dict[str, Any], node: str, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """`body` (the written fields of the node's skill) with the node's list set to `cases`."""
    out = copy.deepcopy(body)
    rest = node.partition("/")[2]
    if rest == "outcome":
        out["outcome_cases"] = copy.deepcopy(cases)
    else:
        out["observation_cases"][rest.split("/")[1]] = copy.deepcopy(cases)
    return out


def tombstones_tail(base: str) -> List[Tuple[str, P.Lineage, Any, Any]]:
    """Cleanup point 2, by rule on the origin of `base` (no seed): for every decision-list node
    with two or more cases `x_0 .. x_n`, every case `x_m` but the last, and each way of
    retiring it (`remove_case`; `merge_cases` into `x_{m+1}` when the atoms of `x_{m+1}` are
    among those of `x_m`): the lineage after two committed patches, (1) `x_m` retired and (2) a
    `replace_skill` of the skill with its body as it stands and no `ids` (so that every list of
    the skill is retired); then `good`, a `replace_skill` with `ids` whose body holds the node's
    list from `x_m` to the end (a list as it was retired: `x_m` by (1), the others by (2)) and
    every other list of the skill as (2) retired it; and, for `m >= 1`, `bad`, the origin's
    body with the origin's ids, which names `x_{m-1}` followed by `x_m` where (2) retired it
    followed by `x_{m+1}` (None for `m = 0`, where the origin's ids are a list as it was
    retired). Returns (where, lineage, good, bad)."""
    origin = P.open_lineage(C.base_document(base))
    odoc = origin.document()
    out: List[Tuple[str, P.Lineage, Any, Any]] = []
    for node in origin.nodes():
        ids = origin.ids(node)
        if len(ids) < 2:
            continue
        skill = node.partition("/")[0]
        cases = _cases(odoc, node)
        named = {n: origin.ids(n) for n in origin.nodes()
                 if n.partition("/")[0] == skill and origin.ids(n)}
        for m in range(len(ids) - 1):
            ways: List[Tuple[str, Any]] = [("remove", P.RemoveCase(node, ids[m]))]
            if all(a in cases[m].get("when", []) for a in cases[m + 1].get("when", [])):
                ways.append(("merge", P.MergeCases(node, ids[m + 1], ids[m])))
            for way, op in ways:
                one = P.commit(origin, P.apply(origin, (op,)), STAMP)
                two = P.commit(one, P.apply(one, (P.ReplaceSkill(
                    skill, _body(one.document(), skill)),)), STAMP)
                good = P.ReplaceSkill(skill, _with_list(_body(odoc, skill), node, cases[m:]),
                                      {**named, node: ids[m:]})
                bad = P.ReplaceSkill(skill, _body(odoc, skill), named) if m else None
                out.append((f"{base} {node} x{m} {way}", two, good, bad))
    return out


#: The default counts of `TestReplaceIdsOnTombstones`: the lineages built, the `good` replaces
#: accepted, and the `bad` replaces (each refused by R1; each, with R1 switched off, accepted
#: with the bytes and the live ids back and a tombstone whose follower moved).
TAIL_COUNTS = {"lineages": 53, "good accepted": 53, "bad": 18}


class TestReplaceIdsOnTombstones(Checks):
    """Cleanup point 2: generated `replace_skill` operations with `ids` on lineages that already
    hold tombstones from removals, merges and a replace (`tombstones_tail`). The assertion on
    the tombstones (`tombstones_kept`) is the one that fails when R1 is switched off, and it
    fails on the follower alone."""

    def test_generated(self) -> None:
        counts = {"lineages": 0, "good accepted": 0, "bad": 0}
        for base in C.bases():
            for where, lineage, good, bad in tombstones_tail(base):
                counts["lineages"] += 1
                with self.subTest(where=where, ids="good"):
                    res = P.apply(lineage, (good,))
                    self.assertEqual(res.id_map.restored, tuple(
                        c for n in lineage.nodes() for c in dict(good.ids).get(n, ())))
                    two = P.commit(lineage, res, STAMP)
                    three = P.commit(two, P.apply(two, res.inverse), STAMP)
                    self.assertEqual((three.text, three.live), (lineage.text, lineage.live))
                    tombstones_kept(self, lineage, three)
                    four = P.commit(three, P.apply(three, P.apply(two, res.inverse).inverse),
                                    STAMP)
                    self.assertEqual((four.text, four.live), (two.text, two.live))
                    tombstones_kept(self, two, four)
                    data = json.loads(json.dumps(P.lineage_to_json(four)))
                    self.assertEqual(P.lineage_from_json(lineage.origin(), data), four)
                    counts["good accepted"] += 1
                if bad is None:
                    continue
                with self.subTest(where=where, ids="bad"):
                    self.refused(lineage, (bad,), P.MISSING_ADDRESS, 0)
                    self.undo_row(lineage, bad)
                    counts["bad"] += 1
        _REPORT["replace with ids on tombstones"] = counts
        self.assertGreater(counts["bad"], 0)
        if not C.full_run():
            self.assertEqual(counts, TAIL_COUNTS)

    def undo_row(self, lineage: P.Lineage, bad: Any) -> None:
        """R1 switched off in memory: the replace is accepted and its committed inverse gives
        the bytes and the live ids back, so only `tombstones_kept` fails, and it fails on the
        follower: the same comparison without the follower passes."""
        from unittest import mock
        with mock.patch.object(P, "_ids_name_a_retired_list", lambda *args: None):
            res = P.apply(lineage, (bad,))
            two = P.commit(lineage, res, STAMP)
            three = P.commit(two, P.apply(two, res.inverse), STAMP)
        self.assertEqual((three.text, three.live), (lineage.text, lineage.live))
        with self.assertRaises(AssertionError):
            tombstones_kept(self, lineage, three)
        now = {t.id: t for t in three.retired}
        self.assertEqual({t.id: (now[t.id].node, now[t.id].content) for t in lineage.retired},
                         {t.id: (t.node, t.content) for t in lineage.retired})
        self.assertTrue(any(now[t.id].followed_by != t.followed_by for t in lineage.retired))


class TestImports(unittest.TestCase):

    def test_patch_imports(self) -> None:
        import ast
        import pathlib
        tree = ast.parse((pathlib.Path(P.__file__)).read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module or "")
        self.assertEqual({n.split(".")[0] for n in names}
                         - {"__future__", "copy", "dataclasses", "hashlib", "json", "re",
                            "fractions", "typing", "shared", "pomdp"}, set())
        self.assertEqual({n for n in names if n.startswith("pomdp")}
                         - {"pomdp.fit", "pomdp.generation", "pomdp.graph"}, set())

    def test_exports(self) -> None:
        import pomdp
        for name in ("AddPrecondition", "RemovePrecondition", "AddOutcome", "RemoveOutcome",
                     "AddEffect", "RemoveEffect", "SetNominalOutcome", "AddParameter",
                     "RemoveParameter", "SetHiddenPrior", "DeclareDependency",
                     "UndeclareDependency", "ReplaceSkill", "nominal_digest"):
            self.assertIs(getattr(pomdp, name), getattr(P, name))
            self.assertIn(name, P.__all__)


_REPORT: Dict[str, Any] = {}


def tearDownModule() -> None:
    import os
    path = os.environ.get("MAAOS_T12_REPORT")
    if path and _REPORT:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_REPORT, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
