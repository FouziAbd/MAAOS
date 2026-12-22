"""T13 S2: the injections by rule (`tests.t13_injections`; ADR T13, decision 10 and Context)."""
from __future__ import annotations

import unittest
from collections import Counter
from typing import Dict, Tuple
from unittest import mock

from pomdp.generation import accept, check_document, interface_of
from pomdp.patch import LOAD_STAMP
from tests import t10_repair, t11_runs
from tests import t12_corpus as C
from tests import t13_injections as I
from tests.t13_injections import R1, R2, R3

#: rule -> (meaning-changing, meaning-preserving), by family equivalence.
COUNTS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "wedge": {R1: (11, 2), R2: (10, 2), R3: (8, 0)},
    "jam": {R1: (10, 2), R2: (9, 1), R3: (6, 0)},
    "G0-G11": {R1: (45, 0), R2: (22, 4), R3: (49, 1)}}
#: The removals the count of the ADR's Context had as meaning-preserving and family equivalence
#: has as meaning-changing: each removes a static precondition, and the calls it then allows are
#: no actions of the true model, so a comparison over those actions does not see them.
STATIC_ONLY = {("wedge", "R2:Goto:+:handle(place)"), ("jam", "R2:Goto:+:handle(place)"),
               ("G3", "R2:Swap:+:lum(u,v)"), ("G7", "R2:Flip:+:fen(u,v)"),
               ("G10", "R2:Spin:+:tusk(u,v)")}


def of(name: str) -> Tuple[I.Removal, ...]:
    kept, refused = I.removals(C.base_document(name), name if name in C.DOORS else None)
    assert not refused, refused
    return kept


class TestRule(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.found = {name: of(name) for name in C.FULL_BASES}

    def test_every_removal_removes_one_element(self) -> None:
        """One removal per written element, and nothing else is gone or new."""
        for name, kept in self.found.items():
            doc = C.base_document(name)
            true = I.elements(doc)
            self.assertEqual({r.element for r in kept}, true)
            self.assertEqual(len(kept), len(true))
            self.assertEqual(len({r.sha256 for r in kept}), len(kept))
            for r in kept:
                self.assertEqual(I.elements(r.document), true - {r.element}, r.id)
                kind = {"dependency": R1, "precondition": R2, "effect": R3}[r.element[0]]
                self.assertEqual(r.rule, kind)
                self.assertEqual(check_document(r.document,
                                                interface_of(*accept(doc, LOAD_STAMP))), [])
                self.assertEqual(r.sha256, I.sha(r.document))
            self.assertEqual(doc, C.base_document(name))

    def test_cases_and_parameters(self) -> None:
        """No conditional case is left empty, and no parameter unused; by hand on the wedge
        model."""
        for name, kept in self.found.items():
            for r in kept:
                for _, _, _, cases in I._lists(r.document):
                    self.assertTrue(all(c["when"] for c in cases[:-1]))
                self.assertEqual({q["name"] for q in r.document["domain"]["parameters"]},
                                 I._named(r.document), r.id)
        by_id = {r.id: r for r in self.found["wedge"]}

        def cases(ident: str, node: str) -> list:
            return next(c for n, _, _, c in I._lists(by_id[ident].document) if n == node)
        found = cases("R1:Goto/outcome:at(agent,goal)", "Goto/outcome")
        self.assertEqual([len(c["when"]) for c in found], [3, 3, 0])       # both occurrences
        found = cases("R1:ClearJam/outcome:wedged(door)", "ClearJam/outcome")
        self.assertEqual(len(found), 2)
        self.assertNotIn("wedged_shake_success", I._named(
            by_id["R1:ClearJam/outcome:wedged(door)"].document))

    def test_the_counts(self) -> None:
        counts = {}
        for name in C.DOORS:
            counts[name] = Counter((r.rule, r.changing) for r in self.found[name])
        counts["G0-G11"] = Counter((r.rule, r.changing) for n in C.GENERATED
                                   for r in self.found[n])
        self.assertEqual({n: {k: (c[k, True], c[k, False]) for k in (R1, R2, R3)}
                          for n, c in counts.items()}, COUNTS)

    def test_the_preserving_removals(self) -> None:
        """By name on the door models: the null starts. Each keeps the priors too."""
        found = {name: [r.id for r in self.found[name] if not r.changing] for name in C.DOORS}
        corridor = ["R1:Goto/outcome:place=handle_right", "R1:Goto/outcome:place=handle_left"]
        self.assertEqual(found, {
            "wedge": corridor + ["R2:ClearJam:+:handle(place)", "R2:Inspect:-:open(door)"],
            "jam": corridor + ["R2:ClearJam:+:handle(place)"]})
        self.assertTrue(all(r.comparison.priors for kept in self.found.values() for r in kept
                            if not r.changing))

    def test_the_difference_from_the_earlier_count(self) -> None:
        """Exactly the removals that change only calls that are no action of the true model."""
        found = set()
        for name, kept in self.found.items():
            domain, problem = accept(C.base_document(name), LOAD_STAMP)
            static = {str(p.name) for p in domain.predicates if not p.fluent and p.observable}
            for r in kept:
                if r.rule == R2 and r.changing and r.element[-1].split("(")[0] in static:
                    found.add((name, r.id))
        self.assertEqual(found, STATIC_ONLY)

    def test_a_refused_removal_is_reported(self) -> None:
        """No removal from a base model is refused, so one is made to be."""
        with mock.patch.object(I, "check_document", side_effect=lambda d, i: (
                ["a problem"] if len(d["domain"]["parameters"]) == 4 else [])):
            kept, refused = I.removals(C.base_document("wedge"))
        self.assertEqual({(x.rule, x.element[1], x.reason) for x in refused},
                         {(R1, "ClearJam/outcome", "a problem")})
        self.assertEqual(len(kept) + len(refused), len(self.found["wedge"]))


class TestKnownCases(unittest.TestCase):

    def test_the_known_and_the_new_removals_of_wedge(self) -> None:
        """Among the meaning-changing R1 and R3 removals: nine known, and the ten of gate G-L's
        set A, two mirror pairs of corridor atoms and six effects."""
        kept = [r for r in of("wedge") if r.changing and r.rule != R2]
        self.assertEqual({r.id: r.known_by for r in kept if r.known}, {
            "R1:Goto/outcome:at(agent,goal)": (("W4", "document"),),
            "R1:Goto/observation/status:at(agent,place)": (("W5", "document"),),
            "R1:CooperateOpen/outcome:jammed(door)": (("T10-mechanism", "mechanism"),),
            "R1:CooperateOpen/observation/status:open(door)": (("W2", "document"),),
            "R1:ClearJam/outcome:wedged(door)": (("T10-mechanism", "mechanism"),),
            "R1:ClearJam/outcome:jammed(door)": (("W9", "document"),),
            "R1:Inspect/observation/indicator:jammed(door)": (("W1", "document"),),
            "R3:Goto:arrived:-:at(agent,*)": (("W7", "document"),),
            "R3:Enter:arrived:-:at(agent,*)": (("W6", "document"),)})
        self.assertEqual([r.id for r in kept if not r.known], [
            "R1:Goto/outcome:agent=A", "R1:Goto/outcome:at(B,handle_left)",
            "R1:Goto/outcome:agent=B", "R1:Goto/outcome:at(A,handle_right)",
            "R3:Goto:arrived:+:at(agent,place)", "R3:Enter:arrived:+:at(agent,goal)",
            "R3:CooperateOpen:opened:+:open(door)", "R3:CooperateOpen:wedge:+:wedged(door)",
            "R3:ClearJam:freed:-:jammed(door)", "R3:ClearJam:freed:-:wedged(door)"])
        self.assertEqual({r.id: r.known_by for r in of("wedge") if r.known and r not in kept}, {
            "R2:Goto:-:at(*,place)": (("P2", "document"),),
            "R2:CooperateOpen:+:at(partner,handle_right)": (("P1", "document"),)})

    def test_the_overlaps_of_wedge(self) -> None:
        """The broader reading: the elements a known case removes together with others."""
        self.assertEqual({r.id: r.overlaps for r in of("wedge") if r.overlaps}, {
            "R1:Goto/outcome:agent=A": ("W3",),
            "R1:Goto/outcome:place=handle_right": ("W3",),
            "R1:Goto/outcome:at(B,handle_left)": ("W3",),
            "R1:ClearJam/outcome:wedged(door)": ("T10-mechanism",),
            "R3:CooperateOpen:wedge:+:wedged(door)": ("T10-mechanism",),
            "R3:ClearJam:freed:-:wedged(door)": ("T10-mechanism",)})

    def test_jam(self) -> None:
        """J1 and J2 are known, the fourteen other changing R1 and R3 removals new; no known case
        of Jam removes two elements. A generated model has no known case."""
        kept = of("jam")
        self.assertEqual({r.id: r.known_by for r in kept if r.known}, {
            "R1:CooperateOpen/outcome:jammed(door)": (("J2", "document"),),
            "R1:ClearJam/observation/rattle:jammed(door)": (("J1", "document"),)})
        self.assertEqual([r.id for r in kept if r.changing and r.rule != R2 and not r.known], [
            "R1:Goto/outcome:agent=A", "R1:Goto/outcome:at(B,handle_left)",
            "R1:Goto/outcome:at(agent,goal)", "R1:Goto/outcome:agent=B",
            "R1:Goto/outcome:at(A,handle_right)", "R1:Goto/observation/status:at(agent,place)",
            "R1:CooperateOpen/observation/status:open(door)", "R1:ClearJam/outcome:jammed(door)",
            "R3:Goto:arrived:-:at(agent,*)", "R3:Goto:arrived:+:at(agent,place)",
            "R3:Enter:arrived:-:at(agent,*)", "R3:Enter:arrived:+:at(agent,goal)",
            "R3:CooperateOpen:opened:+:open(door)", "R3:ClearJam:freed:-:jammed(door)"])
        self.assertFalse(any(r.overlaps for r in kept))
        self.assertFalse(any(r.known or r.overlaps for r in of("G3")))

    def test_the_grounds_are_true(self) -> None:
        """The documents of the known cases, compared as objects."""
        def known(case: str) -> dict:
            return (t10_repair.control_document() if case == "T10-mechanism"
                    else t11_runs.injection_document(case))
        for door in C.DOORS:
            for r in of(door):
                for case, ground in r.known_by:
                    self.assertEqual(r.document == known(case), ground == "document", r.id)
                for case in r.overlaps:
                    self.assertNotIn(r.element, I.elements(known(case)))
                    self.assertGreater(len(I.elements(C.base_document(door))
                                           - I.elements(known(case))), 1)


if __name__ == "__main__":
    unittest.main()
