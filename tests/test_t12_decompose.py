"""T12 S4, part B (ADR `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`, decision 7, last
paragraph; decision 11, "Reported, not gated"): `pomdp.patch.decompose`, which rewrites a
`replace_skill` as a sequence of the other operations by one fixed rule.

- Built pairs of bodies, one per kind of difference: the returned operations as literals; the
  same bytes as the `replace_skill`; the inverse of the sequence gives the old bytes back; the
  cases the rule keeps keep their ids. An unchanged body gives the empty tuple. Each reason of
  `DECOMPOSE_REASONS` has a row.
- The report on the stored round patches of T10 and T11 (the patches `TestStoredRoundPatches`
  of `tests/test_t12_operations.py` reads; four runs by default, all six with
  `MAAOS_T12_FULL=1`): for every patch T12 accepts, each of its `replace_skill` operations is
  decomposed at its place in the entered order. The default totals are pinned as regression
  literals; nothing is asserted about the share. Offline and deterministic.
"""
from __future__ import annotations

import collections
import copy
import json
import unittest
from typing import Any, Dict, Tuple
from unittest import mock

import pomdp
from pomdp import patch as P
from shared.skill_ir import Deterministic, LiftedLiteral, Predicate
from tests import t12_corpus as C
from tests.test_t12_operations import entered_round_patches, stored_runs

STAMP = P.PatchStamp("t12-decompose-test", "the T12 decomposer test")
_REPORT: Dict[str, Any] = {}


def _pred(name: str, *args: str) -> Predicate:
    return Predicate(name, tuple(args))


def _lit(name: str, *args: str, positive: bool = True) -> LiftedLiteral:
    return LiftedLiteral(_pred(name, *args), positive)


def _atom(name: str, *args: str) -> Dict[str, Any]:
    return {"literal": {"name": name, "args": list(args)}, "positive": True}


def _body(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in C.skill_named(doc, name).items()
            if k in P.WRITTEN_FIELDS}


OUT, CHIME = "Nudge/outcome", "Nudge/observation/chime"
TUSK, VEY = _pred("tusk", "w"), _pred("vey", "w", "zel1")

#: Per kind of difference: (base, skill, the edit of the body, the operations `decompose`
#: returns). G8: Nudge (outcomes slid and took, nominal took; outcome cases `vey(w, zel1)` and
#: the default; chime cases `rask(zel1)` and the default); Peek (no outcome, nominal looked,
#: precondition `tusk(w)`). G1: Coax (three outcome cases).
ROWS: Dict[str, Tuple[str, str, Any, Tuple[Any, ...]]] = {
    "set_distribution": ("G8", "Nudge", lambda b: b["outcome_cases"][0].update(
        distribution={"deterministic": "slid"}),
        (P.SetDistribution(OUT, OUT + "#0", Deterministic("slid")),)),
    "narrow_case": ("G8", "Nudge", lambda b: b["outcome_cases"][0]["when"].append(
        _atom("tusk", "w")), (P.NarrowCase(OUT, OUT + "#0", _lit("tusk", "w"), 1),)),
    "widen_case": ("G8", "Nudge", lambda b: b["observation_cases"]["chime"][0].update(when=[]),
                   (P.WidenCase(CHIME, CHIME + "#0", _lit("rask", "zel1")),)),
    "remove_case and add_case": ("G8", "Nudge", lambda b: b["outcome_cases"].__setitem__(
        0, {"when": [_atom("tusk", "w")], "distribution": {"deterministic": "slid"}}),
        (P.RemoveCase(OUT, OUT + "#0"),
         P.AddCase(OUT, (_lit("tusk", "w"),), Deterministic("slid"), 0))),
    "move_case": ("G1", "Coax", lambda b: b["outcome_cases"].insert(
        0, b["outcome_cases"].pop(1)), (P.MoveCase("Coax/outcome", "Coax/outcome#1", 0),)),
    "set_nominal_outcome": ("G8", "Nudge", lambda b: b.update(outcome_label="slid"),
                            (P.SetNominalOutcome("Nudge", "slid"),)),
    "effects": ("G8", "Nudge", lambda b: (
        b["outcomes"][1]["effects"].append({"predicate": VEY.canonical(), "positive": True}),
        b["outcomes"][0]["effects"].clear()),
        (P.RemoveEffect("Nudge", "slid", False, VEY),
         P.AddEffect("Nudge", "took", True, VEY, 1))),
    "add_outcome": ("G8", "Nudge", lambda b: b["outcomes"].insert(
        1, {"label": "extra", "effects": []}), (P.AddOutcome("Nudge", "extra", (), 1),)),
    "remove_outcome": ("G8", "Nudge", lambda b: (
        b.update(outcomes=[o for o in b["outcomes"] if o["label"] == "took"]),
        b.pop("outcome_cases")),
        (P.RemoveCase(OUT, OUT + "#0"), P.RemoveCase(OUT, OUT + "#1", ("outcome_cases",)),
         P.RemoveOutcome("Nudge", "slid"))),
    "preconditions": ("G8", "Peek", lambda b: b.update(
        preconditions=[], negative_preconditions=[VEY.canonical()]),
        (P.RemovePrecondition("Peek", True, TUSK),
         P.AddPrecondition("Peek", False, VEY, 0))),
    "one outcome to two": ("G8", "Peek", lambda b: b.update(
        outcomes=[{"label": "looked", "effects": []}, {"label": "missed", "effects": []}],
        outcome_cases=[{"when": [_atom("tusk", "w")], "distribution": {"deterministic": "missed"}},
                       {"when": [], "distribution": {"deterministic": "looked"}}]),
        (P.AddOutcome("Peek", "looked", (), 0), P.AddOutcome("Peek", "missed", (), 1),
         P.AddCase("Peek/outcome", (_lit("tusk", "w"),), Deterministic("missed"), 0),
         P.AddCase("Peek/outcome", (), Deterministic("looked"), 1))),
}


def _replace(base: str, skill: str, edit: Any) -> Tuple[P.Lineage, P.ReplaceSkill]:
    lineage = P.open_lineage(C.base_document(base))
    body = _body(lineage.document(), skill)
    edit(body)
    return lineage, P.ReplaceSkill(skill, body)


def _removed(ops: Tuple[Any, ...]) -> set:
    return {op.case for op in ops if isinstance(op, P.RemoveCase)}


class TestBuiltRows(unittest.TestCase):

    def test_each_kind(self) -> None:
        for kind, (base, skill, edit, want) in ROWS.items():
            with self.subTest(kind=kind):
                lineage, op = _replace(base, skill, edit)
                ops = P.decompose(lineage, op)
                self.assertEqual(ops, want)
                self.assertFalse(any(isinstance(o, P.ReplaceSkill) for o in ops))
                res, whole = P.apply(lineage, ops), P.apply(lineage, (op,))
                self.assertEqual(res.text, whole.text)                      # the same bytes
                one = P.commit(lineage, res, STAMP)
                two = P.commit(one, P.apply(one, res.inverse), STAMP)
                self.assertEqual((two.text, two.live), (lineage.text, lineage.live))
                # the cases the rule keeps keep their ids; the replace gives every case a new id
                kept = {c for _, ids in lineage.live for c in ids} - _removed(ops)
                self.assertEqual(kept & {c for _, ids in one.live for c in ids}, kept)

    def test_an_unchanged_body(self) -> None:
        for base, skill in (("G8", "Nudge"), ("G8", "Peek"), ("jam", "ClearJam")):
            with self.subTest(skill=skill):
                lineage, op = _replace(base, skill, lambda b: None)
                self.assertEqual(P.decompose(lineage, op), ())

    def reason(self, lineage: P.Lineage, op: Any) -> str:
        with self.assertRaises(ValueError) as caught:
            P.decompose(lineage, op)
        self.assertNotIsInstance(caught.exception, P.PatchRefused)
        word = str(caught.exception).split()[0].rstrip(":")
        self.assertIn(word, P.DECOMPOSE_REASONS)
        return word

    def test_each_reason(self) -> None:
        g8 = P.open_lineage(C.base_document("G8"))
        body = _body(g8.document(), "Nudge")
        self.assertEqual(self.reason(g8, P.AddCase(OUT, (), Deterministic("took"))),
                         P.NOT_A_REPLACE)
        self.assertEqual(self.reason(g8, P.ReplaceSkill("Nudge", body, {
            OUT: g8.ids(OUT), CHIME: g8.ids(CHIME)})), P.HAS_IDS)
        unknown = copy.deepcopy(body)
        unknown["outcome_cases"][1]["distribution"] = {"deterministic": "gone"}
        self.assertEqual(self.reason(g8, P.ReplaceSkill("Nudge", unknown)), P.REPLACE_REFUSED)
        swapped = copy.deepcopy(body)
        swapped["outcomes"].reverse()
        self.assertEqual(self.reason(g8, P.ReplaceSkill("Nudge", swapped)), P.OUTCOME_ORDER)
        empty = _body(g8.document(), "Peek")
        empty["negative_preconditions"] = []
        self.assertEqual(self.reason(g8, P.ReplaceSkill("Peek", empty)), P.EMPTY_KEY)
        # one outcome to two with another nominal label: the first outcome a skill declares is
        # its nominal one (J4), and the rule adds `seen` first
        other = _body(g8.document(), "Peek")
        other.update(outcomes=[{"label": "seen", "effects": []},
                               {"label": "missed", "effects": []}], outcome_label="seen",
                     outcome_cases=[{"when": [_atom("tusk", "w")],
                                     "distribution": {"deterministic": "missed"}},
                                    {"when": [], "distribution": {"deterministic": "seen"}}])
        self.assertEqual(self.reason(g8, P.ReplaceSkill("Peek", other)), P.SEQUENCE_REFUSED)
        # the guard: a sequence with other bytes is never returned (the rule replaced in memory
        # by one that writes nothing)
        lineage, op = _replace(*ROWS["set_nominal_outcome"][:3])
        with mock.patch.object(P, "_decomposition", lambda *args: ()):
            self.assertEqual(self.reason(lineage, op), P.OTHER_BYTES)
        self.assertEqual(len(P.DECOMPOSE_REASONS), 7)

    def test_exports(self) -> None:
        self.assertIs(pomdp.decompose, P.decompose)
        self.assertIn("decompose", P.__all__)
        self.assertIn("decompose", pomdp.__all__)


def stored_report(runs: Tuple[str, ...]) -> Dict[str, Any]:
    """Per run: the round patches T12 accepts; their `replace_skill` operations; those
    rewritten; the operations per rewritten one (minimum, lower median, maximum) and the count
    of each kind; the rest by reason (the first word, and for a refusal the typed reason). Each
    `replace_skill` is decomposed on the lineage as it stands before it: the patch's earlier
    operations committed as one entry."""
    report: Dict[str, Any] = {}
    for run, _, _, _, lineage, ops, res in entered_round_patches(runs):
        row = report.setdefault(run, {"rounds": 0, "replace_skill": 0, "rewritten": 0,
                                      "sizes": [], "kinds": collections.Counter(),
                                      "rest": collections.Counter()})
        if not isinstance(res, P.Applied):
            continue
        row["rounds"] += 1
        for k, op in enumerate(ops):
            if not isinstance(op, P.ReplaceSkill):
                continue
            row["replace_skill"] += 1
            here = lineage if k == 0 else P.commit(lineage, P.apply(lineage, ops[:k]), STAMP)
            try:
                found = P.decompose(here, op)
            except ValueError as error:
                words = str(error).split()
                key = words[0].rstrip(":")
                if key in (P.SEQUENCE_REFUSED, P.REPLACE_REFUSED):
                    key += "/" + words[1].rstrip(":")
                row["rest"][key] += 1
                continue
            row["rewritten"] += 1
            row["sizes"].append(len(found))
            row["kinds"].update(o.NAME for o in found)
    out = {}
    for run, row in report.items():
        sizes = sorted(row.pop("sizes"))
        row["operations per rewritten"] = (
            {"min": sizes[0], "median": sizes[(len(sizes) - 1) // 2], "max": sizes[-1]}
            if sizes else None)
        row["kinds"] = dict(sorted(row["kinds"].items()))
        row["rest"] = dict(sorted(row["rest"].items()))
        out[run] = row
    return out


#: The default run's report (regression literals, not a gate).
STORED_REPORT: Dict[str, Any] = {
    "t10dev1": {"rounds": 53, "replace_skill": 82, "rewritten": 48,
                "operations per rewritten": {"min": 1, "median": 2, "max": 4},
                "kinds": {"add_case": 4, "add_effect": 15, "add_outcome": 4, "remove_case": 58,
                          "remove_effect": 2, "remove_precondition": 10, "set_distribution": 1},
                "rest": {"empty_key": 29, "sequence_refused/unknown_name": 5}},
    "t10dev2": {"rounds": 64, "replace_skill": 64, "rewritten": 36,
                "operations per rewritten": {"min": 1, "median": 2, "max": 4},
                "kinds": {"add_case": 2, "add_effect": 13, "add_outcome": 4, "narrow_case": 6,
                          "remove_case": 44, "remove_effect": 2, "remove_precondition": 4},
                "rest": {"empty_key": 18, "sequence_refused/unknown_name": 10}},
    "t11dev1": {"rounds": 10, "replace_skill": 10, "rewritten": 1,
                "operations per rewritten": {"min": 2, "median": 2, "max": 2},
                "kinds": {"add_case": 1, "set_distribution": 1},
                "rest": {"empty_key": 9}},
    "t11test1": {"rounds": 138, "replace_skill": 138, "rewritten": 83,
                 "operations per rewritten": {"min": 1, "median": 2, "max": 4},
                 "kinds": {"add_case": 25, "add_effect": 15, "narrow_case": 1, "remove_case": 82,
                           "remove_outcome": 8, "set_distribution": 15},
                 "rest": {"empty_key": 55}},
}


class TestStoredRounds(unittest.TestCase):

    def test_report(self) -> None:
        report = stored_report(stored_runs())
        _REPORT["decomposer on the stored round patches"] = report
        totals = {"rounds": 0, "replace_skill": 0, "rewritten": 0}
        for row in report.values():
            for key in totals:
                totals[key] += row[key]
            self.assertEqual(row["rewritten"] + sum(row["rest"].values()), row["replace_skill"])
        _REPORT["decomposer totals"] = totals
        if not C.full_run():
            self.assertEqual(json.loads(json.dumps(report)), STORED_REPORT)


def tearDownModule() -> None:
    import os
    path = os.environ.get("MAAOS_T12_REPORT")
    if path and _REPORT:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_REPORT, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
