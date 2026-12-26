"""T15 S2: `pomdp.changes` (ADR T15, decision 7; subtask S2, acceptance criteria 4 to 14).

Most tests use the toy of T13 (`Press(x)` lights an item; `soft` is hidden; the channel `signal`
says `lo` or `hi`) with one step per episode, so an evidence boundary is a number of records.
Changes that a test needs in the log are stated by hand with the module's own `stated`. The
end-to-end tests at the bottom use development streams of the door models.
"""
from __future__ import annotations

import dataclasses
import json
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

from pomdp import admissible as M
from pomdp import anytime as A
from pomdp import candidates as K
from pomdp import changes as H
from pomdp import patch as P
from pomdp.fit import Episode, Transition
from shared.skill_ir import Bernoulli, Deterministic, LiftedLiteral, Predicate
from tests import t12_corpus as C
from tests import t13_data as D
from tests import t15_eval as V
from tests.t13_eval import compare_families
from tests.t13_injections import removals
from tests.test_t13_score import FIRM, LIT, SOFT, atom, one, press, toy, two

Json = Dict[str, Any]
NODE, SEEN = "Press/outcome", "Press/observation/signal"
SOFT_X = LiftedLiteral(Predicate("soft", ("x",)))
NOT_SOFT = LiftedLiteral(Predicate("soft", ("x",)), False)
LIT_J = LiftedLiteral(Predicate("lit", ("j",)))
FRESH = K.NEW_PRIOR


def beta(*names: str) -> Dict[str, Tuple[str, str]]:
    return {n: ("1", "1") for n in names}


#: `up` everywhere, and the truth it lacks: a firm item stays dark.
START = toy([([], one("up"))], [([], one("lo"))], beta("h"), "h")


class Case:
    """A unit on a start document, driven by hand."""

    def __init__(self, document: Json = START, shares: A.Shares = A.S1, **more: Any) -> None:
        self.bench = H.Bench(document, **more)
        self.unit = H.Unit.opened(shares)
        self.steps: List[Transition] = []

    # evidence
    def see(self, *steps: Transition) -> "Case":
        self.steps += steps
        return self

    @property
    def history(self) -> A.History:
        return A.History(self.bench.start, [Episode(frozenset(x for x in t.pre if x[0] == "soft"),
                                                    self._from(t)) for t in self.steps])

    @staticmethod
    def _from(t: Transition) -> Tuple[Transition, ...]:
        return (t,)

    # the log by hand
    def state(self, category: str, *operations: P.Operation, status: str = H.PROVISIONAL,
              **details: Any) -> int:
        head = self.bench.project(self.unit.log)
        applied = P.apply(head.lineage, operations)
        number = len(self.unit.log)
        event = H.Event(number, H.CHANGE, 0, self.unit.boundary, details=json.dumps(
            {"explains": [], "document": A.text_sha256(applied.text), **details}),
            **H.stated(head, category, operations, applied))
        self.unit = dataclasses.replace(self.unit, log=self.unit.log + (event,))
        if status != H.PROVISIONAL:
            self.mark(number, status)
        return number

    def mark(self, event: int, status: str) -> None:
        self.unit = dataclasses.replace(self.unit, log=self.unit.log + (H.Event(
            len(self.unit.log), H.STATUS, 0, self.unit.boundary, refers=event, status=status),))

    def withdraw(self, event: int) -> int:
        number = len(self.unit.log)
        self.unit = dataclasses.replace(self.unit, log=self.unit.log + (H.Event(
            number, H.WITHDRAW, 0, self.unit.boundary, refers=event, category=M.WITHDRAWAL),))
        return number

    def at(self, boundary: int) -> "Case":
        self.unit = dataclasses.replace(self.unit, boundary=boundary)
        return self

    # looks
    def look(self, number: int = 1, **more: Any) -> H.Transaction:
        return H.look(self.bench, self.unit, self.history, number, **more)

    def step(self, number: int = 1, **more: Any) -> H.Transaction:
        found = self.look(number, **more)
        self.unit = H.publish(self.bench, self.unit, found)
        return found

    # reading
    def ids(self, node: str = NODE) -> Tuple[str, ...]:
        return self.bench.project(self.unit.log).lineage.ids(node)

    @property
    def status(self) -> Dict[int, str]:
        return H.statuses(self.unit.log)

    @property
    def head(self) -> H.Projection:
        return self.bench.project(self.unit.log)


def relax(case: str, name: str = "learned_1", node: str = NODE,
          labels: Tuple[str, str] = ("up", "down")) -> Tuple[P.Operation, ...]:
    return (P.AddParameter(name, FRESH), P.SetDistribution(node, case, Bernoulli(name, *labels)))


def kinds(t: H.Transaction) -> List[Tuple[str, Any]]:
    return [(e.kind, e.category if e.kind != H.STATUS else (e.refers, e.status)) for e in t.events]


def details(e: H.Event) -> Json:
    return json.loads(e.details)


# ── criterion 12: run first ─────────────────────────────────────────────────────────────────
class TestWitness(unittest.TestCase):
    """The restoring split of an atom removal of the outcome of `Goto` (stratum E): decision 7.6
    rests on (b) and (c)."""

    def test_the_restoring_split(self) -> None:
        true = C.base_document("wedge")
        checked = 0
        for element, place in (("at(B,handle_left)", 0), ("at(A,handle_right)", 1)):
            start = next(r.document for r in removals(true)[0]
                         if r.rule == "R1" and r.element[2] == element)
            lineage = P.open_lineage(start)
            case = lineage.ids("Goto/outcome")[place]
            relaxation = (P.AddParameter("learned_1", FRESH), P.SetDistribution(
                "Goto/outcome", case, Bernoulli("learned_1", "arrived", "refused")))
            name, args = element[:-1].split("(")
            split = P.SplitCase("Goto/outcome", case, LiftedLiteral(
                Predicate(name, tuple(args.split(","))), False), Deterministic("arrived"))
            for patch in (relaxation, (split,)):
                self.assertIsInstance(M.admit(lineage, patch), P.Applied)
            relaxed = P.commit(lineage, P.apply(lineage, relaxation), P.PatchStamp("1", "t"))
            both = P.apply(relaxed, (split,)).document()
            alone = P.apply(lineage, (split,)).document()                       # (b): it applies
            self.assertFalse(compare_families(true, start).family)
            self.assertFalse(compare_families(true, both).family)               # (a): it is not
            self.assertTrue(compare_families(true, alone).family)               # (c): it is
            checked += 1
        self.assertEqual(checked, 2)


# ── criterion 4 ─────────────────────────────────────────────────────────────────────────────
class TestRebasing(unittest.TestCase):

    def setUp(self) -> None:
        """A edits `Goto`, B splits a case of `ClearJam`, C narrows the case B creates."""
        self.x = Case(C.base_document("wedge"))
        goto = self.x.ids("Goto/outcome")[0]
        self.a = self.x.state(M.F1, P.AddParameter("learned_1", FRESH), P.SetDistribution(
            "Goto/outcome", goto, Bernoulli("learned_1", "arrived", "refused")))
        self.second = (P.AddParameter("learned_2", FRESH), P.SplitCase(
            "ClearJam/outcome", self.x.ids("ClearJam/outcome")[2],
            LiftedLiteral(Predicate("open", ("door",))),
            Bernoulli("learned_2", "freed", "unchanged")))
        self.b = self.x.state(M.TESTED, *self.second)
        self.third = LiftedLiteral(Predicate("at", ("agent", "goal")))
        self.c = self.x.state(M.TESTED, P.NarrowCase(
            "ClearJam/outcome", self.x.ids("ClearJam/outcome")[2], self.third))

    def test_an_independent_change_keeps_the_later_ones(self) -> None:
        before = H.log_text(self.x.unit.log)
        found = self.x.bench.project(self.x.unit.log, frozenset({self.a}))
        self.assertEqual([n for n, _ in found.members], [self.b, self.c])
        self.assertEqual(found.refused, ())
        lineage = P.open_lineage(C.base_document("wedge"))
        lineage = P.commit(lineage, P.apply(lineage, self.second), P.PatchStamp("1", "t"))
        case = lineage.entries[-1].id_map.created[0]
        by_hand = P.apply(lineage, [P.NarrowCase("ClearJam/outcome", case, self.third)])
        self.assertEqual(found.text, by_hand.text)
        # B's case has another identifier here, and the map says so
        self.assertNotEqual(dict(found.cases)[self.b, 0], dict(self.x.head.cases)[self.b, 0])
        self.assertEqual(H.log_text(self.x.unit.log), before)

    def test_what_a_left_out_change_creates_is_a_dependency(self) -> None:
        before = H.log_text(self.x.unit.log)
        found = self.x.bench.project(self.x.unit.log, frozenset({self.b}))
        self.assertEqual([n for n, _ in found.members], [self.a])
        (dependent, reason), = found.refused
        self.assertEqual(dependent, self.c)
        self.assertIn(f"event {self.b} creates", reason)
        self.assertEqual(H.log_text(self.x.unit.log), before)

    def test_a_refusal_of_apply_is_a_dependency(self) -> None:
        """Nothing in the later operation names the earlier change: `apply` refuses it. No pair
        of admissible changes of the toy models does this, so the refusal is made here: the
        rule of 7.1 is tested, not an example of it."""
        x = Case(toy([([atom("lit", "x")], one("up")), ([], one("up"))], (), beta("h"), "h"))
        first = x.ids()[0]
        c = x.state(M.TESTED, P.NarrowCase(NODE, first, SOFT_X))
        d = x.state(M.TESTED, P.NarrowCase(NODE, first, LIT_J))
        with mock.patch.object(H, "apply", side_effect=self.refusing(LIT_J, SOFT_X)):
            found = x.bench.project(x.unit.log, frozenset({c}))
        self.assertEqual([n for n, _ in found.refused], [d])
        self.assertIn("without it", found.refused[0][1])

    @staticmethod
    def refusing(late: Any, early: Any) -> Any:
        def apply(lineage: P.Lineage, operations: Sequence[P.Operation]) -> P.Applied:
            needed = M.canonical_key(early.canonical())
            if operations[0].atom == late and needed not in lineage.text:
                raise P.PatchRefused(P.EXISTING_CHECK, 0, "refused without it")
            return P.apply(lineage, operations)
        return apply

    def test_a_parameter_name_taken_in_between(self) -> None:
        """A introduces a name, W withdraws A, an independent B takes the name; with A back, B
        is kept, its parameter under the first free name."""
        x = Case()
        a = x.state(M.F1, *relax(x.ids()[0]))
        w = x.withdraw(a)
        self.assertNotIn("learned_1", x.head.text)
        b = x.state(M.F1, *relax(x.ids(SEEN)[0], "learned_1", SEEN, ("lo", "hi")))
        self.assertEqual(x.head.text.count("learned_1"), 2)
        before = H.log_text(x.unit.log)
        found = x.bench.project(x.unit.log, frozenset({w}))
        self.assertEqual([n for n, _ in found.members], [a, b])
        self.assertEqual(found.renamed, ((b, "learned_1", "learned_2"),))
        by_hand = Case()
        by_hand.state(M.F1, *relax(by_hand.ids()[0]))
        by_hand.state(M.F1, *relax(by_hand.ids(SEEN)[0], "learned_2", SEEN, ("lo", "hi")))
        self.assertEqual(found.text, by_hand.head.text)
        self.assertEqual(H.log_text(x.unit.log), before)

    def test_the_projection_is_a_function_of_the_log(self) -> None:
        """Another bench on the log read back from its text gives the same bytes; the rebased
        lineage is a value of its own beside the log."""
        log = tuple(H.Event.from_json(e) for e in json.loads(H.log_text(self.x.unit.log)))
        self.assertEqual(log, tuple(dataclasses.replace(e, details=M.canonical_key(details(e)))
                                    for e in self.x.unit.log))
        again = H.Bench(C.base_document("wedge")).project(log)
        self.assertEqual(again.text, self.x.head.text)
        self.assertEqual(again.to_json(), self.x.head.to_json())
        self.assertNotIn("rebase", H.log_text(log))

    def test_the_signature_does_not_depend_on_the_head(self) -> None:
        """The same change stated with and without A in place."""
        other = Case(C.base_document("wedge"))
        b = other.state(M.TESTED, P.AddParameter("learned_1", FRESH), dataclasses.replace(
            self.second[1], distribution=Bernoulli("learned_1", "freed", "unchanged")))
        mine, theirs = self.x.unit.log[self.b], other.unit.log[b]
        self.assertNotEqual(mine.operations, theirs.operations)
        self.assertEqual(H.signature(mine.operations, mine.names),
                         H.signature(theirs.operations, theirs.names))
        third = self.x.unit.log[self.c]
        self.assertEqual([n[1:] for n in third.names], [(self.b, 0)])
        self.assertIn(f"event {self.b}, 0", H.signature(third.operations, third.names))


# ── criterion 5 ─────────────────────────────────────────────────────────────────────────────
def separated(soft: int, firm: int) -> List[Transition]:
    """Soft items light and firm ones do not."""
    return [press(SOFT, True)] * soft + [press(FIRM, False)] * firm


class Relaxed(Case):
    """The start relaxed by A, with the tested split B that explains why, both permanent."""

    def __init__(self, status: str = H.PERMANENT, **more: Any) -> None:
        super().__init__(**more)
        self.see(*separated(4, 4))
        self.a = self.state(M.F1, *relax(self.ids()[0]), status=status, explains=["a record"])
        self.b = self.state(M.TESTED, P.SplitCase(NODE, self.ids()[0], NOT_SOFT,
                                                  Deterministic("down")), status=H.PERMANENT)
        self.before = self.head.sha256
        self.at(8)


class TestReplacement(unittest.TestCase):

    def opened(self, status: str = H.PERMANENT) -> Relaxed:
        x = Relaxed(status)
        found = x.step(1)
        self.assertEqual(kinds(found), [(H.WITHDRAW, M.WITHDRAWAL)])
        x.w = found.events[0].number
        return x

    def test_opening(self) -> None:
        for status, after in ((H.PERMANENT, H.SUPERSEDED_PROVISIONAL),
                              (H.PROVISIONAL, H.SUPERSEDED_PROVISIONAL)):
            x = self.opened(status)
            self.assertEqual(x.status[x.a], after)
            event = x.unit.log[x.w]
            self.assertEqual((event.refers, event.operations), (x.a, ()))       # a tombstone
            self.assertEqual(details(event)["warranted_by"], ["a record"])
            self.assertEqual(details(event)["before"], x.before)
            self.assertEqual(details(event)["status_before"], status)
            self.assertEqual(x.head.text, x.bench.project(
                x.unit.log[:x.w], frozenset({x.a})).text)
            self.assertNotIn("learned_1", x.head.text)
            self.assertEqual(x.unit.boundary, 8)

    def test_nothing_opens_while_another_change_is_provisional(self) -> None:
        x = Relaxed()
        c = x.state(M.TESTED, P.SplitCase(SEEN, x.ids(SEEN)[0], SOFT_X, Deterministic("lo")))
        self.assertEqual(kinds(x.look()), [])
        x.mark(c, H.PERMANENT)
        self.assertEqual(kinds(x.look()), [(H.WITHDRAW, M.WITHDRAWAL)])

    def test_nothing_opens_while_a_change_depends_on_it(self) -> None:
        """B depends on A and C is an independent later repair. No admissible change was found
        that depends on a relaxation alone (it creates no case), so A is built by hand here with
        a split beside its relaxation, and B narrows the case of that split."""
        x = Case().see(*separated(4, 0))                   # the rest explains it all
        first = x.ids()[0]
        a = x.state(M.F1, P.SplitCase(NODE, first, SOFT_X, Deterministic("up")),
                    P.AddParameter("learned_1", FRESH),
                    P.SetDistribution(NODE, first, Bernoulli("learned_1", "up", "down")),
                    status=H.PERMANENT)
        b = x.state(M.TESTED, P.NarrowCase(NODE, x.ids()[0], LiftedLiteral(
            Predicate("lit", ("j",)), False)), status=H.PERMANENT)
        x.state(M.TESTED, P.SplitCase(SEEN, x.ids(SEEN)[0], SOFT_X, Deterministic("lo")),
                status=H.PERMANENT)
        rest = x.bench.project(x.unit.log, frozenset({a}))
        self.assertEqual([n for n, _ in rest.refused], [b])
        self.assertFalse(x.bench.score(rest.text, x.history.segment(0)).contradictions)
        self.assertEqual(kinds(x.look()), [])

    def test_nothing_opens_when_the_rest_does_not_explain_the_evidence(self) -> None:
        x = Relaxed().see(press(SOFT, False))
        self.assertEqual(kinds(x.look()), [])

    def test_a_tested_change_and_an_effect_are_not_withdrawn(self) -> None:
        for category in (M.TESTED, M.F2):
            x = Relaxed()
            log = tuple(dataclasses.replace(e, category=category) if e.number == x.a else e
                        for e in x.unit.log)
            x.unit = dataclasses.replace(x.unit, log=log)
            self.assertEqual(kinds(x.look()), [], category)

    def test_nothing_opens_in_a_closed_unit(self) -> None:
        x = Relaxed()
        x.unit = x.unit.close()
        self.assertEqual(kinds(x.look()), [])

    def test_permanence_at_59_identified_trials(self) -> None:
        x = self.opened()
        x.see(*[press(SOFT, True)] * 58)
        found = x.step(2)
        self.assertEqual(kinds(found), [])
        counts, = json.loads(found.audit)["trials"][str(x.w)]
        self.assertEqual(counts, {"parameter": "learned_1", "identified": 58, "ambiguous": 0,
                                  "excluded": 0, "missing": 0, "shortfall": 1})
        x.see(*separated(1, 5))
        found = x.step(3)
        self.assertEqual(kinds(found), [(H.STATUS, (x.w, H.PERMANENT))])
        self.assertEqual(details(found.events[0])["trials"][0]["identified"], 59)
        self.assertEqual((x.status[x.w], x.status[x.a]), (H.PERMANENT, H.SUPERSEDED))
        self.assertEqual(x.head.text, x.bench.project(x.unit.log).text)

    def test_ambiguous_trials_advance_nothing(self) -> None:
        """On a soft item that is lit already both labels give the record. A firm one does not
        select the relaxed case: B's case comes before it."""
        x = self.opened()
        lit = frozenset({*SOFT, LIT})
        same = Transition(lit, "Press(i)", lit, "lit(i) | signal=lo")
        x.see(*[same] * 100, *separated(3, 100))
        found = x.step(2)
        counts, = json.loads(found.audit)["trials"][str(x.w)]
        self.assertEqual((counts["identified"], counts["ambiguous"], counts["shortfall"]),
                         (3, 100, 56))
        self.assertEqual(x.status[x.w], H.PROVISIONAL)

    def test_the_records_are_read_with_the_withdrawn_change_in_place(self) -> None:
        """Under the head the relaxed case has one label again: the counts come from the
        document with A restored, whose case has another history of identifiers."""
        x = self.opened()
        x.see(*separated(2, 2))
        read: List[str] = []
        real = H.Reader

        def reader(lineage: P.Lineage) -> Any:
            read.append(lineage.text)
            return real(lineage)
        with mock.patch.object(H, "Reader", side_effect=reader):
            x.look(2)
        self.assertEqual(set(read), {x.bench.project(x.unit.log, frozenset({x.w})).text})
        self.assertIn("learned_1", read[0])

    def test_a_contradicting_record_restores_it(self) -> None:
        for status in (H.PERMANENT, H.PROVISIONAL):
            x = self.opened(status)
            x.see(*separated(30, 3), press(SOFT, False))
            found = x.step(2)
            self.assertEqual(kinds(found)[0], (H.STATUS, (x.w, H.ROLLED_BACK)))
            self.assertEqual(details(found.events[0])["rule"], "R1")
            self.assertEqual(details(found.events[0])["document"], x.before)
            self.assertEqual(x.head.sha256, x.before)           # the document before, by sha256
            self.assertEqual(x.status[x.a], status)             # and the status before
            self.assertEqual([c.withdrawal_of for c in x.unit.closures], [x.a])
            x.see(*separated(200, 200))
            self.assertEqual([k for k in kinds(x.look(3)) if k[0] == H.WITHDRAW], [])  # closed

    def test_a_later_change_is_kept_with_its_parameter_renamed(self) -> None:
        """The collision of 7.1 through a look: B took A's name while A was withdrawn."""
        x = self.opened()
        c = x.state(M.F1, *relax(x.ids(SEEN)[0], "learned_1", SEEN, ("lo", "hi")),
                    status=H.PERMANENT)
        x.see(press(SOFT, True, "hi"), press(SOFT, False))
        found = x.step(2)
        self.assertEqual(kinds(found), [(H.STATUS, (x.w, H.ROLLED_BACK))])
        self.assertEqual(x.status[c], H.PERMANENT)
        self.assertEqual(x.head.renamed, ((c, "learned_1", "learned_2"),))
        self.assertIn("learned_2", x.head.text)

    def test_the_counts_restart_with_the_segment(self) -> None:
        x = self.opened()
        x.see(*[press(SOFT, True)] * 50)
        x.step(2)
        x.at(len(x.steps))                                      # another change moved it
        x.see(*[press(SOFT, True)] * 50)
        found = x.step(3)
        counts, = json.loads(found.audit)["trials"][str(x.w)]
        self.assertEqual((counts["identified"], x.status[x.w]), (50, H.PROVISIONAL))

    def test_missing_trials(self) -> None:
        """An attempt that selected the relaxed case and whose outcome could not be read."""
        x = self.opened()
        x.see(*separated(5, 5))
        missing = [H.Missing(9, SOFT, "Press(i)"), H.Missing(9, FIRM, "Press(i)"),
                   H.Missing(2, SOFT, "Press(i)")]
        counts, = json.loads(x.look(2, missing=missing).audit)["trials"][str(x.w)]
        self.assertEqual((counts["identified"], counts["missing"]), (5, 1))

    def test_every_parameter_needs_its_trials(self) -> None:
        """A relaxation of two factors: enough trials of one do not make it permanent."""
        x = Case().see(*separated(4, 4))
        outcome, seen = x.ids()[0], x.ids(SEEN)[0]
        a = x.state(M.F1, *relax(outcome), *relax(seen, "learned_2", SEEN, ("lo", "hi")),
                    status=H.PERMANENT)
        x.state(M.TESTED, P.SplitCase(NODE, outcome, NOT_SOFT, Deterministic("down")),
                status=H.PERMANENT)
        x.at(8)
        w, = x.step(1).events
        x.see(*separated(20, 60))                               # 20 of the outcome, 80 seen
        found = x.step(2)
        counts = json.loads(found.audit)["trials"][str(w.number)]
        self.assertEqual([c["identified"] for c in counts], [20, 80])
        self.assertEqual(x.status[a], H.SUPERSEDED_PROVISIONAL)
        x.see(*separated(39, 0))
        x.step(3)
        self.assertEqual(x.status[a], H.SUPERSEDED)

    def test_a_failed_restoring_transaction(self) -> None:
        """The withdrawal stays in force, with the head contradicted, and the next look decides
        again on its own segment."""
        x = self.opened()
        before = x.unit
        x.see(*separated(3, 3), press(SOFT, False))
        failed = x.look(2)
        x.unit = H.abort(x.unit, failed, "no solve")
        self.assertEqual((x.unit.log, x.unit.boundary, x.unit.closures),
                         (before.log, before.boundary, before.closures))
        self.assertNotIn("learned_1", x.head.text)
        x.see(press(SOFT, True))
        found = x.step(3)
        self.assertEqual(kinds(found)[0], (H.STATUS, (x.w, H.ROLLED_BACK)))
        self.assertEqual(found.events[0].boundary, len(x.steps))
        self.assertEqual(x.head.sha256, x.before)


# ── criteria 7, 8, 10 and 13, and the six cases of 7.4 ──────────────────────────────────────
class TestTheLook(unittest.TestCase):

    def split(self, status: str = H.PROVISIONAL) -> Case:
        """`up` for soft items; the tested split says `down` for firm ones."""
        x = Case(alpha=Fraction(1, 5)).see(*separated(3, 3))
        x.c = x.state(M.F1, *relax(x.ids()[0]), status=status)
        return x.at(6)

    def test_case_1_a_record_only_the_predecessor_contradicts(self) -> None:
        x = self.split()
        x.see(press(FIRM, False))
        found = x.step()
        self.assertEqual(kinds(found)[0], (H.STATUS, (x.c, H.PERMANENT)))
        self.assertEqual(details(found.events[0])["forward"], "inf")

    def test_case_1_by_the_forward_statistic(self) -> None:
        """No record for the change, but 20 to 1 on the segment, and not 19."""
        document = toy([([], two("p", "up", "down"))], (), beta("p"), "p")

        def confirmed(n: int) -> bool:
            x = Case(document).see(*separated(5, 5))
            c = x.state(M.TESTED, P.SplitCase(NODE, x.ids()[0], SOFT_X, Deterministic("up")))
            x.at(10).see(*separated(n, n))
            t = x.look()
            exact = x.bench.ratio(x.head.text, x.bench.project(
                x.unit.log, frozenset({c})).text, x.history, 10, len(x.steps)).value
            self.assertEqual((H.STATUS, (c, H.PERMANENT)) in kinds(t), exact >= 20)
            return exact >= 20
        self.assertEqual([confirmed(n) for n in (1, 2, 6, 12)], [False, False, True, True])

    def test_case_2_a_record_against_goes_before_a_record_for(self) -> None:
        """One change with a record for it and a record against it in the same look."""
        document = toy([([atom("lit", "j")], one("down")), ([], one("up"))],
                       [([], two("p", "lo", "hi"))], beta("p", "h"), "h")
        x = Case(document)
        c = x.state(M.TESTED, P.NarrowCase(NODE, x.ids()[0], SOFT_X))
        lit_j = ("lit", ("j",))
        plain, soft = frozenset({lit_j}), frozenset({lit_j, *SOFT})

        def pressed(pre: frozenset, up: bool) -> Transition:
            post = pre | {LIT} if up else pre
            return Transition(pre, "Press(i)", post, " ".join(sorted(
                f"{n}({a[0]})" for n, a in post if n == "lit")) + " | signal=lo")
        for_it, against = pressed(plain, True), pressed(plain, False)
        x.see(for_it, against)
        with mock.patch.object(H._Look, "force", return_value=H.UNRESOLVED):
            found = x.look()
        self.assertEqual(kinds(found), [(H.STATUS, (c, H.ROLLED_BACK))])
        self.assertEqual(details(found.events[0])["against"], [M.record_text(against)])
        x.steps = [for_it]
        with mock.patch.object(H._Look, "force", return_value=H.UNRESOLVED):
            self.assertEqual(kinds(x.look()), [(H.STATUS, (c, H.PERMANENT))])
        self.assertTrue(soft)

    def test_case_3_a_record_both_contradict_closes_the_segment(self) -> None:
        """N2: with a record for the change beside it, nothing is confirmed or reversed."""
        x = self.split()
        joint = press(FIRM, True, "hi")
        x.see(press(FIRM, False), joint)
        forced: List[int] = []
        real = H.forced_repair

        def force(start: Any, evidence: Any, lineage: Any, closed: Any) -> Any:
            forced.append(H.score_document(start, evidence, lineage.document()).contradictions)
            return real(start, evidence, lineage, closed)
        with mock.patch.object(H, "forced_repair", side_effect=force):
            found = x.look()
        self.assertTrue(found.segment_closed)
        self.assertEqual(x.status[x.c], H.PROVISIONAL)
        self.assertEqual([k for k in kinds(found) if k[0] == H.STATUS], [])
        self.assertNotIn("forward", json.loads(found.audit))
        self.assertNotIn("reverse", json.loads(found.audit))
        self.assertEqual(forced[0], 1)                          # stage F was called on it
        self.assertEqual(found.boundary, len(x.steps))
        self.assertIn(joint, x.history.segment(0).records)

    def test_case_3_moves_the_boundary_also_without_a_repair(self) -> None:
        document = toy([([], one("up"))], (), beta("h"), "h")   # no list for the channel
        x = Case(document)
        c = x.state(M.F1, *relax(x.ids()[0]))
        x.see(press(FIRM, False), press(FIRM, True, "hi"))
        found = x.step()
        self.assertEqual((found.status, found.events), (H.UNRESOLVED, ()))
        self.assertEqual((x.unit.boundary, x.status[c]), (2, H.PROVISIONAL))

    def test_case_4_a_second_repair_moves_the_boundary(self) -> None:
        x = Case()
        x.see(press(FIRM, False))
        first = x.step(1)
        self.assertEqual((kinds(first), x.unit.boundary), ([(H.CHANGE, M.F1)], 1))
        x.see(press(FIRM, True, "hi"))
        second = x.step(2)
        self.assertEqual((kinds(second), x.unit.boundary), ([(H.CHANGE, M.F1)], 2))
        self.assertEqual(set(x.status.values()), {H.PROVISIONAL})
        x.see(press(FIRM, True))
        third = x.look(3)                                       # the old evidence is not carried
        self.assertEqual(kinds(third), [])
        x.see(press(FIRM, False))
        self.assertEqual(kinds(x.look(3)), [(H.STATUS, (0, H.PERMANENT))])

    def test_case_5_dependents_are_withdrawn_and_independents_kept(self) -> None:
        document = toy([([], two("p", "up", "down"))], [([], one("lo"))], beta("p"), "p")
        x = Case(document)
        c = x.state(M.TESTED, P.SplitCase(NODE, x.ids()[0], SOFT_X, Deterministic("up")))
        d = x.state(M.TESTED, P.NarrowCase(NODE, x.ids()[0], LiftedLiteral(
            Predicate("lit", ("j",)), False)))
        e = x.state(M.F1, *relax(x.ids(SEEN)[0], "learned_1", SEEN, ("lo", "hi")))
        x.see(press(SOFT, True, "hi")).at(1)                    # what E explains
        x.see(press(SOFT, False))
        found = x.step()
        # D is the most recent that the record is against; without it C is against the record too
        self.assertEqual(x.status[c], H.ROLLED_BACK)
        self.assertIn(x.status[d], (H.ROLLED_BACK, H.WITHDRAWN))
        self.assertEqual(x.status[e], H.PROVISIONAL)
        self.assertEqual([n for n, _ in x.head.members], [e])
        self.assertTrue(found.moved)

    def test_a_withdrawn_dependent_is_not_closed(self) -> None:
        document = toy([([], two("p", "up", "down"))], (), beta("p"), "p")
        x = Case(document)
        c = x.state(M.TESTED, P.SplitCase(NODE, x.ids()[0], SOFT_X, Deterministic("up")))
        d = x.state(M.TESTED, P.AddParameter("learned_1", FRESH), P.SplitCase(
            NODE, x.ids()[0], LIT_J, Bernoulli("learned_1", "up", "down")))
        x.see(press(SOFT, False))
        found = x.step()
        self.assertEqual((x.status[c], x.status[d]), (H.ROLLED_BACK, H.WITHDRAWN))
        written = next(e for e in found.events if e.refers == d)
        self.assertEqual(details(written)["with"], c)
        self.assertIn(f"event {c} creates", details(written)["refusal"])
        self.assertEqual([k.event for k in x.unit.closures], [c])

    def test_a_rolled_back_change_is_not_adopted_again(self) -> None:
        """The closure holds for the change, not for the head it was stated at."""
        document = toy([([], two("p", "up", "down"))], (), beta("p"), "p")
        x = Case(document, alpha=Fraction(1, 5)).see(*separated(12, 12))
        first = x.step()
        self.assertEqual(kinds(first), [(H.CHANGE, M.TESTED)])
        adopted = first.events[0]
        again = Case(document, alpha=Fraction(1, 5)).see(*separated(12, 12))
        again.unit = dataclasses.replace(again.unit, closures=(H.Closure(
            0, H.signature(adopted.operations, adopted.names)),))
        other = again.look().events[0]
        self.assertNotEqual(other.operations, adopted.operations)

    def test_case_6_an_unresolved_defect(self) -> None:
        """No list for the channel: nothing lowers the contradictions. The unit goes on, stage T
        is suspended, and the status says what is tried next."""
        document = toy([([], two("p", "up", "down"))], (), beta("p"), "p")
        x = Case(document, alpha=Fraction(1, 5)).see(*separated(12, 12), press(FIRM, True, "hi"))
        found = x.step()
        self.assertEqual((found.status, found.events), (H.UNRESOLVED, ()))
        self.assertEqual(x.unit.status, H.UNRESOLVED)
        self.assertEqual(x.unit.ledgers.ledgers, ())            # nothing was tested
        without = Case(document).see(*separated(12, 12))
        self.assertEqual(without.look().status, H.CONSISTENT)

    def test_criterion_9_the_cap_and_the_unresolved_state(self) -> None:
        """With the cap at one change, two defects: a repair is left, and the next look takes
        it. Without one it is another status."""
        x = Case().see(press(FIRM, False), press(FIRM, True, "hi"))
        with mock.patch.object(H, "CHANGES_PER_LOOK", 1):
            first = x.step(1)
            self.assertEqual((first.status, kinds(first)),
                             (H.REPAIR_PENDING, [(H.CHANGE, M.F1)]))
            self.assertEqual(x.unit.ledgers.ledgers, ())        # stage T is suspended
            second = x.step(2)
        self.assertEqual((second.status, kinds(second)), (H.CONSISTENT, [(H.CHANGE, M.F1)]))
        self.assertEqual(H.CHANGES_PER_LOOK, 12)

    def test_simultaneous_defects_are_one_event_each(self) -> None:
        x = Case().see(press(FIRM, False), press(FIRM, True, "hi"))
        found = x.step()
        self.assertEqual(kinds(found), [(H.CHANGE, M.F1)] * 2)
        self.assertEqual({e.operations[1].node for e in found.events}, {NODE, SEEN})
        self.assertEqual((found.status, x.unit.boundary), (H.CONSISTENT, 2))

    def test_a_partial_repair_has_defined_statistics(self) -> None:
        """The repaired document gives the history likelihood 0 between two repairs, and its
        ratios on the segment are defined."""
        x = Case()
        c = x.state(M.F1, *relax(x.ids()[0]))
        x.see(press(FIRM, True, "hi"))
        self.assertEqual(A.likelihood(x.bench.structure_of(x.head.text), x.bench.score(
            x.head.text, x.history.segment(0))), 0)
        x.at(1).see(*separated(3, 0))
        ratio = x.bench.ratio(x.head.text, x.bench.project(
            x.unit.log, frozenset({c})).text, x.history, 1, 4)
        self.assertEqual(ratio.value, Fraction(1, 4))
        found = x.look()
        self.assertEqual(json.loads(found.audit)["forward"]["0"]["forward"], f"{-1.386294361:.9f}")
        self.assertEqual(kinds(found), [(H.CHANGE, M.F1)])

    def test_criterion_13_at_most_one_reverse_rollback(self) -> None:
        """Two narrowings that both predict the segment badly: the later one goes, the other
        stays, and the look confirms nothing."""
        document = toy([([atom("soft", "x")], two("p", "up", "down")),
                        ([], two("q", "up", "down"))],
                       [([atom("soft", "x")], two("r", "lo", "hi")), ([], two("s", "lo", "hi"))],
                       beta("p", "q", "r", "s"), "p")
        x = Case(document)
        c = x.state(M.TESTED, P.NarrowCase(NODE, x.ids()[0], LIT_J))
        d = x.state(M.TESTED, P.NarrowCase(SEEN, x.ids(SEEN)[0], LIT_J))
        x.see(*[press(SOFT, True, "lo"), press(FIRM, False, "hi")] * 12)
        for change in (c, d):
            self.assertTrue(x.bench.ratio(
                x.bench.project(x.unit.log, frozenset({change})).text, x.head.text, x.history, 0,
                len(x.steps)).at_least(A.CONFIRMATION))
        found = x.look()
        rolled = [k for k in kinds(found) if k[0] == H.STATUS]
        self.assertEqual(rolled, [(H.STATUS, (d, H.ROLLED_BACK))])
        self.assertEqual(details(found.events[0])["rule"], "R2")
        self.assertNotIn("forward", json.loads(found.audit))

    def test_the_reverse_test_needs_a_tested_change(self) -> None:
        x = Case(toy([([atom("soft", "x")], two("p", "up", "down")),
                      ([], two("q", "up", "down"))], (), beta("p", "q"), "p"))
        x.state(M.F2, P.NarrowCase(NODE, x.ids()[0], LIT_J))    # stated as forced
        x.see(*separated(12, 12))
        self.assertEqual([k for k in kinds(x.look()) if k[0] == H.STATUS], [])

    def test_criterion_7_the_segment_is_frozen(self) -> None:
        """After a rollback in step 1 the other changes are read on the same records, and
        nothing of the unit moves before the transaction is published."""
        document = toy([([], two("p", "up", "down"))], [([], one("lo"))], beta("p"), "p")
        x = Case(document).see(*separated(2, 2)).at(4)
        x.state(M.F1, *relax(x.ids(SEEN)[0], "learned_1", SEEN, ("lo", "hi")))
        x.state(M.TESTED, P.SplitCase(NODE, x.ids()[0], SOFT_X, Deterministic("up")))
        x.see(press(SOFT, False), press(SOFT, True))
        read: List[Any] = []
        real = H._Look._contradicted

        def spy(self: Any, p: Any, evidence: Any) -> int:
            if evidence is not self.everything:
                read.append((evidence, len(self.events)))
            return real(self, p, evidence)
        unit = x.unit
        with mock.patch.object(H._Look, "_contradicted", spy):
            found = x.look()
        self.assertEqual(kinds(found)[0], (H.STATUS, (1, H.ROLLED_BACK)))
        self.assertGreater(len([n for _, n in read if n]), 0)   # read again after the rollback
        self.assertEqual(len({id(e) for e, _ in read}), 1)
        self.assertEqual(sum(read[0][0].multiplicity), 4)       # two episodes of one step
        self.assertEqual(found.boundary, 6)
        self.assertIs(x.unit, unit)
        self.assertEqual((unit.boundary, len(unit.log)), (4, 2))

    def test_confirmation_waits_for_what_a_change_depends_on(self) -> None:
        document = toy([([], two("p", "up", "down"))], (), beta("p"), "p")
        x = Case(document)
        c = x.state(M.TESTED, P.SplitCase(NODE, x.ids()[0], SOFT_X, Deterministic("up")))
        d = x.state(M.TESTED, P.NarrowCase(NODE, x.ids()[0], LiftedLiteral(
            Predicate("lit", ("j",)), False)))
        x.see(*separated(1, 1))
        ratios = {c: Fraction(1), d: Fraction(30)}

        def ratio(self: Any, head: str, without: str, *_: Any) -> Any:
            of = c if without == x.bench.project(x.unit.log, frozenset({c})).text else d
            value = ratios[of]

            class Given:
                infinite, zero = False, False

                def at_least(self, bar: Fraction) -> bool:
                    return value >= bar

                def log(self) -> Tuple[float, float]:
                    return 0.0, 0.0
            return Given()
        with mock.patch.object(H.Bench, "ratio", ratio), mock.patch.object(
                H._Look, "reversed_change", return_value=False), mock.patch.object(
                H._Look, "test"):
            found = x.look()
            self.assertEqual(kinds(found), [])
            self.assertEqual(json.loads(found.audit)["forward"][str(d)]["waits_for"], [c])
            ratios[c] = Fraction(20)
            self.assertEqual(kinds(x.look()), [(H.STATUS, (c, H.PERMANENT)),
                                               (H.STATUS, (d, H.PERMANENT))])

    def test_a_closed_unit_repairs_and_does_not_test(self) -> None:
        document = toy([([], two("p", "up", "down"))], [([], one("lo"))], beta("p"), "p")
        x = Case(document, alpha=Fraction(1, 5)).see(*separated(12, 12))
        self.assertEqual(kinds(x.look()), [(H.CHANGE, M.TESTED)])
        x.unit = x.unit.close()
        self.assertEqual(kinds(x.look()), [])
        x.see(press(FIRM, True, "hi"))
        self.assertEqual(kinds(x.look()), [(H.CHANGE, M.F1)])


# ── criterion 11, the unions of a proposal, and the durable state (6) ───────────────────────
FLAT = toy([([], two("p", "up", "down"))], [([], two("r", "lo", "hi"))], beta("p", "r"), "p")


class TestStageT(unittest.TestCase):

    def test_a_tie_and_the_class(self) -> None:
        """`soft(x)` and `soft(i)` read the same on item i: equal wealth, and the canonical order
        chooses among the qualifying documents. The class says who qualifies."""
        x = Case(FLAT, alpha=Fraction(1, 5)).see(*separated(14, 12))
        planning = mock.Mock(side_effect=lambda text: A.text_sha256(text)[:8])
        found = x.look(planning=planning)
        read = details(found.events[0])
        self.assertGreater(len(read["tied"]), 1)
        self.assertEqual(M.operations_key(found.events[0].operations), min(read["tied"]))
        equivalent = {e["operations"]: e for e in read["equivalent"]}
        self.assertLessEqual(set(read["tied"]), set(equivalent))
        self.assertTrue(all(equivalent[k]["qualifies"] for k in read["tied"]))
        self.assertEqual({e["planning"] for e in equivalent.values()},
                         {e["document"][:8] for e in equivalent.values()})
        self.assertEqual(read["document"], found.projection.sha256)

    def test_nothing_is_adopted_below_the_threshold(self) -> None:
        """The first look at which something crosses, against the exact wealth of every member
        computed here through `Bench.ratio`."""
        crossed = []
        for n in range(10, 16):
            x = Case(FLAT, alpha=Fraction(1, 5)).see(*separated(n, n))
            lineage = x.head.lineage
            members = x.bench.pool(lineage)
            best = max(x.bench.ratio(P.apply(lineage, c.operations).text, lineage.text,
                                     x.history, 0, 2 * n).value for c in members)
            found = x.look()
            self.assertEqual(bool(found.events), best / len(members) >= 5, n)
            crossed.append(bool(found.events))
        self.assertEqual(sorted(crossed), crossed)
        self.assertEqual(set(crossed), {False, True})

    def test_the_sweep_equals_the_plain_statistic(self) -> None:
        """The parameters a member shares with its skill are read once for all members; the
        ratio is the one of the whole documents, exactly."""
        wedge = C.base_document("wedge")
        episodes = D.direct_stream("development", "wedge", D.StartGate(wedge), 0, 25)
        for document, given in ((FLAT, None), (wedge, episodes)):
            x = Case(document).see(*separated(5, 3))
            history = x.history if given is None else A.History(x.bench.start, given)
            lineage = x.head.lineage
            ledgers = x.unit.ledgers.opened(P.structure_digest(lineage.document()),
                                            len(x.bench.pool(lineage)))
            found = H.weigh(x.bench, lineage, ledgers, (), history, history.end)
            self.assertGreater(len(found), 40)
            for w in found[::max(1, len(found) // 60)]:
                (entry, ratio), = w.entries
                text = P.apply(lineage, w.operations).text
                self.assertEqual(ratio.value, x.bench.ratio(
                    text, lineage.text, history, 0, history.end).value, w.operations)
                self.assertEqual(entry.weight, Fraction(1, len(x.bench.pool(lineage))))

    #: The first group of the first alternative is true and the second explains nothing; the
    #: second alternative repeats the first group.
    @staticmethod
    def alternatives(lineage: P.Lineage) -> List[Optional[Tuple[P.Operation, ...]]]:
        case, seen = lineage.ids(NODE)[0], lineage.ids(SEEN)[0]
        split = P.SplitCase(NODE, case, SOFT_X, Deterministic("up"))
        idle = P.SplitCase(SEEN, seen, LIT_J, Deterministic("lo"))
        return [(split, idle), (split,), None]

    def proposed(self, answers: Optional[Sequence[Any]] = None, **more: Any) -> Case:
        x = Case(FLAT, A.H1, alpha=Fraction(1, 5), **more).see(*separated(1, 1))
        found = x.step(1, propose=lambda lineage, evidence, n: (
            self.alternatives(lineage) if answers is None else answers))
        self.assertEqual(found.events, ())
        return x

    def test_registration(self) -> None:
        x = self.proposed()
        ledger, = x.unit.ledgers.ledgers
        self.assertEqual(ledger.spent, (A.Slot(0, 0), A.Slot(0, 1), A.Slot(0, 2)))
        share = Fraction(1, 18)
        self.assertEqual([e.weight for e in ledger.entries],
                         [share / 2, share / 4, share / 4, share / 2])
        self.assertEqual({e.start for e in ledger.entries}, {2})
        self.assertEqual(len(x.unit.registrations), 2)
        again = [H.Registration.from_json(json.loads(json.dumps(r.to_json())))
                 for r in x.unit.registrations]
        self.assertEqual(tuple(again), x.unit.registrations)
        self.assertEqual(x.unit.ledgers.rounds, 1)

    def test_a_document_in_the_pool_and_registered_adds_its_wealth(self) -> None:
        x = self.proposed()
        x.see(*separated(3, 3))
        lineage = x.head.lineage
        found = H.weigh(x.bench, lineage, x.unit.ledgers, x.unit.registrations, x.history, 8)
        split = self.alternatives(lineage)[1]
        mine, = [w for w in found if w.operations == split]
        self.assertEqual([(e.provenance.source, e.start) for e, _ in mine.entries],
                         [(A.SWEEP, 0), (A.PROPOSAL, 2), (A.PROPOSAL, 2)])
        text = P.apply(lineage, split).text
        self.assertEqual([r.value for _, r in mine.entries], [
            x.bench.ratio(text, lineage.text, x.history, start, 8).value for start in (0, 2, 2)])
        self.assertEqual(len([w for w in found if w.part is not None]), 3)

    def test_a_union_is_adopted_only_when_it_needs_every_group(self) -> None:
        """The idle group explains nothing: the union of both crosses and is passed over for the
        one that holds the useful group alone."""
        x = self.proposed()
        x.see(*separated(10, 10))
        lineage = x.head.lineage
        weighed = H.weigh(x.bench, lineage, x.unit.ledgers, x.unit.registrations, x.history, 22)
        both, = [w for w in weighed if w.part is not None and w.part.groups == (0, 1)]
        self.assertTrue(A.crosses(both.pairs, Fraction(1, 5)))
        needed = H.needed_groups(x.bench, lineage, x.unit.registrations[0], both.part, 2,
                                 x.history, 22)
        self.assertEqual(needed, {0: True, 1: False})
        found = x.look(2)
        self.assertEqual(len(found.events[0].operations), 1)
        self.assertEqual([(u["document"], u["groups_not_needed"])
                          for u in json.loads(found.audit)["unsupported_unions"]],
                         [(both.part.document, [1])])

    def test_an_alternative_the_evidence_contradicts(self) -> None:
        document = P.open_lineage(FLAT)
        case = document.ids(NODE)[0]
        wrong = P.SplitCase(NODE, case, SOFT_X, Deterministic("down"))
        x = self.proposed([(wrong,)])
        ledger, = x.unit.ledgers.ledgers
        self.assertEqual((ledger.entries, len(ledger.spent)), ((), 3))
        self.assertEqual(x.unit.registrations[0].refusal.kind, M.CONTRADICTED)

    def test_a_smaller_union_the_evidence_contradicts(self) -> None:
        """Its share is void and goes to no other union. It is a valid document, so a group
        without which the union would be this one is needed only if the segment says so (6.4)."""
        j = frozenset({("lit", ("j",))})
        lights = Transition(j, "Press(i)", j | {LIT}, "lit(i) lit(j) | signal=lo")
        case = P.open_lineage(FLAT).ids(NODE)[0]
        idle = P.SplitCase(NODE, case, LIT_J, Deterministic("up"))
        useful = P.SplitCase(NODE, case, NOT_SOFT, Deterministic("down"))
        x = Case(FLAT, A.H1, alpha=Fraction(1, 5)).see(lights, *separated(1, 1))
        x.step(1, propose=lambda lineage, evidence, n: [(idle, useful), None, None])
        registration, = [r for r in x.unit.registrations if r.parts]
        self.assertEqual(([p.groups for p in registration.parts],
                          [p.groups for p in registration.contradicted]), ([(0, 1), (0,)], [(1,)]))
        self.assertEqual(H.Registration.from_json(json.loads(json.dumps(registration.to_json()))),
                         registration)
        ledger, = x.unit.ledgers.ledgers
        self.assertEqual([e.weight for e in ledger.entries], [Fraction(1, 36), Fraction(1, 72)])
        x.see(*separated(12, 12))
        lineage = x.head.lineage
        self.assertEqual(H.needed_groups(x.bench, lineage, registration, registration.parts[0], 3,
                                         x.history, x.history.end), {0: False, 1: True})
        found = x.look(2)
        self.assertNotIn(M.TESTED, [e.category for e in found.events])
        self.assertEqual([u["groups_not_needed"] for u in
                          json.loads(found.audit)["unsupported_unions"]], [[0]])

    #: Press(i) lights i; Press(j) then leaves it lit: an effect of the outcome `down` would
    #: explain the second step.
    LIT_BOTH = Transition(frozenset({LIT}), "Press(j)", frozenset({LIT}), "lit(i) | signal=lo")

    def test_a_proposed_effect_is_not_tested_and_not_adopted(self) -> None:
        """On evidence that favours an effect no contradiction asks for: the group is dropped, its
        slot is spent and its share is void. The unit then changes as the one that got no
        proposal."""
        effect = P.AddEffect("Press", "down", True, Predicate("lit", ("i",)))
        lineage = P.open_lineage(FLAT)
        episode = Episode(FIRM, (press(FIRM, True), self.LIT_BOTH))
        prefix = [episode] + [Episode(FIRM, ())] * 9
        later = prefix + [episode] * 10

        def unit(answer: Sequence[Any]) -> Tuple[Case, H.Transaction]:
            x = Case(FLAT, A.H1)
            x.unit = H.publish(x.bench, x.unit, H.look(
                x.bench, x.unit, A.History(x.bench.start, prefix), 0,
                propose=lambda *given: answer))
            return x, H.look(x.bench, x.unit, A.History(x.bench.start, later), 1)
        plain = unit([])[1]
        for answer, groups in (
                ([(effect,)], [M.FORCED_ONLY]),
                ([relax(lineage.ids(SEEN)[0], "r", SEEN, ("lo", "hi"))], None),
                ([(effect, P.SplitCase(SEEN, lineage.ids(SEEN)[0], SOFT_X, Deterministic(
                    "lo")))], [M.FORCED_ONLY, None])):
            x, found = unit(answer)
            registration = x.unit.registrations[0]
            if groups is not None:
                self.assertEqual([g.refusal and g.refusal.kind for g in registration.groups],
                                 groups)
            self.assertEqual(len([e for y in x.unit.ledgers.ledgers for e in y.entries]),
                             0 if len(answer[0]) == 1 or groups is None else 1)
            self.assertEqual(sum(len(y.spent) for y in x.unit.ledgers.ledgers), 3)
            self.assertEqual([(e.category, e.operations) for e in found.events],
                             [(e.category, e.operations) for e in plain.events])
        self.assertFalse([op for e in plain.events for op in e.operations
                          if isinstance(op, P.AddEffect)])

    def test_an_entry_that_is_no_tested_change_is_an_error(self) -> None:
        """A registration from elsewhere that holds an effect is not adopted either."""
        effect = (P.AddEffect("Press", "down", True, Predicate("lit", ("i",))),)
        episode = Episode(FIRM, (press(FIRM, True), self.LIT_BOTH))
        x = Case(FLAT, A.H1)
        start = A.History(x.bench.start, [episode] + [Episode(FIRM, ())] * 9)
        with mock.patch.object(M, "tested_refusal", return_value=None):
            x.unit = H.publish(x.bench, x.unit, H.look(x.bench, x.unit, start, 0,
                                                       propose=lambda *given: [effect]))
        self.assertEqual(len(x.unit.registrations[0].parts), 1)
        with self.assertRaisesRegex(H.ChangeError, "forced repair and no tested change"):
            H.look(x.bench, x.unit, A.History(x.bench.start, [episode] * 20), 1)

    def test_an_effect_that_a_contradiction_forces_is_still_added(self) -> None:
        """The same effect lost from the model: stage F adds it, with a proposer that offers it and
        without one."""
        document = json.loads(json.dumps(FLAT))
        up = next(o for o in document["domain"]["skills"][0]["outcomes"] if o["label"] == "up")
        self.assertTrue(up["effects"])
        up["effects"] = []
        other = Transition(FIRM, "Press(j)", frozenset({("lit", ("j",))}), "lit(j) | signal=lo")
        effect = P.AddEffect("Press", "up", True, Predicate("lit", ("x",)))
        for arm, propose in ((A.S1, None), (A.H1, lambda *given: [(effect,)])):
            x = Case(document, arm).see(press(FIRM, True), other)
            found = x.step(1, propose=propose)
            self.assertEqual([(e.category, len(e.operations)) for e in found.events
                              if e.kind == H.CHANGE], [(M.F2, 1)])
            forced = found.events[0].operations[0]
            assert isinstance(forced, P.AddEffect)
            self.assertEqual((forced.positive, forced.literal), (True, effect.literal))
            self.assertEqual(found.status, H.CONSISTENT)

    def test_a_dropped_group(self) -> None:
        document = P.open_lineage(FLAT)
        case, seen = document.ids(NODE)[0], document.ids(SEEN)[0]
        named = P.SplitCase(NODE, case, SOFT_X, Bernoulli("r", "up", "down"))
        good = P.SplitCase(SEEN, seen, LIT_J, Deterministic("lo"))
        x = self.proposed([(named, good)])
        registration = x.unit.registrations[0]
        self.assertEqual([g.refusal and g.refusal.kind for g in registration.groups],
                         [M.PARAMETER_RULE, None])
        self.assertEqual([p.groups for p in registration.parts], [(1,)])
        ledger, = x.unit.ledgers.ledgers
        self.assertEqual([e.weight for e in ledger.entries], [Fraction(1, 36)])   # half is void

    def test_the_head_of_a_registration_reached_by_another_way(self) -> None:
        """The operations are kept by place, so a head with the same document and other
        identifiers resumes its ledger."""
        x = self.proposed()
        x.see(*separated(2, 2))
        there = P.SplitCase(NODE, x.ids()[0], LIT_J, Deterministic("up"))
        c = x.state(M.TESTED, there)
        x.mark(c, H.ROLLED_BACK)
        lineage = x.head.lineage
        found = H.weigh(x.bench, lineage, x.unit.ledgers, x.unit.registrations, x.history, 6)
        self.assertEqual(len([w for w in found if w.part is not None]), 3)

    def test_criterion_6_a_failed_deployment(self) -> None:
        """One assertion for each restored item and each kept item of 7.7. The aborted look rolls
        a pending withdrawal back, which closes it, adopts a tested change and asks a round."""
        raw: List[Any] = []

        def propose(lineage: P.Lineage, evidence: Any, number: int) -> Any:
            raw.append((number, lineage.text))
            return [(P.SplitCase(NODE, lineage.ids(NODE)[-1], LIT_J, Deterministic("up")),)]
        x = Case(toy([([], two("p", "up", "down"))], [([], one("lo"))], beta("p"), "p"), A.H1,
                 alpha=Fraction(1, 5)).see(*separated(2, 2))
        a = x.state(M.F1, *relax(x.ids(SEEN)[0], "learned_9", SEEN, ("lo", "hi")),
                    status=H.PERMANENT)
        opened = x.step(1, propose=propose)
        self.assertEqual(kinds(opened), [(H.WITHDRAW, M.WITHDRAWAL)])
        w = opened.events[0].number
        before, document, history = x.unit, x.head.sha256, tuple(x.steps)
        self.assertEqual(before.boundary, 4)
        x.see(*separated(14, 14), press(SOFT, True, "hi"))
        failed = x.look(2, propose=propose)
        self.assertEqual(kinds(failed), [(H.STATUS, (w, H.ROLLED_BACK)), (H.CHANGE, M.TESTED)])
        self.assertEqual((failed.boundary, len(failed.closures)), (33, 1))
        after = H.abort(before, failed, "the solver stopped")
        # restored
        self.assertEqual(x.bench.project(after.log).sha256, document)           # the deployment
        self.assertEqual(H.statuses(after.log), {a: H.SUPERSEDED_PROVISIONAL,
                                                 w: H.PROVISIONAL})             # the statuses
        self.assertEqual(after.log, before.log)              # pending withdrawals, the lineage
        self.assertEqual(after.boundary, 4)                                     # the boundary
        self.assertEqual(after.closures, ())                                    # the closures
        # kept
        self.assertEqual(tuple(x.steps[:len(history)]), history)                # the evidence
        self.assertEqual([n for n, _ in raw], [0, 1])                           # the raw answers
        new = after.registrations[len(before.registrations):]
        self.assertEqual([(r.look, r.start) for r in new], [(2, 33)])           # their times
        self.assertEqual(sum(len(x_.spent) for x_ in after.ledgers.ledgers), 6)  # the slots
        self.assertEqual(after.ledgers, failed.ledgers)                         # their weights
        self.assertGreater(sum(e.weight for x_ in after.ledgers.ledgers for e in x_.entries),
                           sum(e.weight for x_ in before.ledgers.ledgers for e in x_.entries))
        self.assertEqual(after.ledgers.rounds, 2)                               # the rounds
        self.assertEqual(after.failures, (H.Failure(2, "the solver stopped", 1),))  # the failure
        with self.assertRaises(A.LedgerError):               # a consumed slot is not given again
            after.ledgers.register(new[0].head, A.Slot(1, 0), 3, 40, None, ())
        # what the look had decided, for its record (A.10, 2)
        self.assertEqual(H.decided(x.bench, failed), {
            "head": document, "events": [e.to_json() for e in failed.events],
            "documents": [x.bench.project(before.log + failed.events[:n]).sha256 for n in (1, 2)]})
        self.assertEqual(V.structural(H.decided(x.bench, failed)), 2)

    def test_what_a_look_decided(self) -> None:
        """A.10, 2: the document before a look and after each of its events. A withdrawal and a
        rollback change it; a refit has no event, and a status that settles a change leaves it. Two
        events that cancel leave the document of the look what it was, and both are there."""
        x = Relaxed()
        opened = x.look(1)
        self.assertEqual((V.structural(H.decided(x.bench, opened)), kinds(opened)),
                         (1, [(H.WITHDRAW, M.WITHDRAWAL)]))
        x.step(1)
        x.see(*separated(30, 3), press(SOFT, False))
        back = x.look(2)
        said = H.decided(x.bench, back)
        self.assertEqual((said["head"], said["documents"][0]), (x.head.sha256, x.before))
        self.assertEqual(V.structural(said), len(back.events))
        # a status alone, and a look without an event
        y = Case().see(press(FIRM, False))
        y.step(1)
        y.see(press(FIRM, True)).step(2)
        y.see(press(FIRM, False))
        settled = y.look(3)
        self.assertEqual(kinds(settled), [(H.STATUS, (0, H.PERMANENT))])
        said = H.decided(y.bench, settled)
        self.assertEqual((said["documents"], V.structural(said)), ([said["head"]], 0))
        quiet = Case().see(press(SOFT, True)).look(1)
        self.assertEqual((quiet.events, V.structural(H.decided(Case().bench, quiet))), ((), 0))
        # a change that the same look takes back
        z = Case().see(press(FIRM, False))
        made = z.look(1)
        self.assertEqual(kinds(made), [(H.CHANGE, M.F1)])
        both = dataclasses.replace(made, events=made.events + (H.Event(
            1, H.STATUS, 1, 1, refers=0, status=H.ROLLED_BACK),))
        said = H.decided(z.bench, both)
        self.assertEqual((said["documents"][1], V.structural(said)), (said["head"], 2))
        self.assertNotEqual(said["documents"][0], said["head"])

    def test_a_retry_crosses_again_with_the_same_weights(self) -> None:
        x = Case(FLAT, alpha=Fraction(1, 5)).see(*separated(14, 14))
        failed = x.look(1)
        self.assertEqual(kinds(failed), [(H.CHANGE, M.TESTED)])
        x.unit = H.abort(x.unit, failed, "no solve")
        again = x.look(2)
        self.assertEqual([e.operations for e in again.events],
                         [e.operations for e in failed.events])
        self.assertEqual(again.ledgers, failed.ledgers)
        first = H.publish(x.bench, x.unit, again).first     # a retry is outside the bound of C1
        self.assertEqual(first.outside, ("the transaction is a retry of an aborted one",))

    def test_three_rounds_in_a_unit(self) -> None:
        asked: List[int] = []

        def propose(lineage: P.Lineage, evidence: Any, number: int) -> Any:
            asked.append(number)
            return []
        x = Case(FLAT, A.H1).see(*separated(1, 1))
        for k in range(5):
            x.step(k, propose=propose)
        self.assertEqual(asked, [0, 1, 2])
        self.assertEqual(len(x.unit.ledgers.ledgers[0].spent), 9)
        s1 = Case(FLAT, A.S1).see(*separated(1, 1))
        s1.step(1, propose=propose)
        self.assertEqual(asked, [0, 1, 2])                      # an arm without a reserve

    def test_a_transaction_belongs_to_its_unit(self) -> None:
        x = Case(FLAT).see(*separated(1, 1))
        found = x.look()
        with self.assertRaises(H.ChangeError):
            H.publish(x.bench, dataclasses.replace(x.unit, boundary=1), found)
        with self.assertRaises(H.ChangeError):
            H.abort(dataclasses.replace(x.unit, boundary=1), found, "")


class TestFirstAdoption(unittest.TestCase):

    def test_inside_the_bound(self) -> None:
        x = Case(FLAT, alpha=Fraction(1, 5)).see(*separated(14, 14))
        x.step(1)
        self.assertEqual((x.unit.first.changes, x.unit.first.boundary, x.unit.first.inside),
                         (("0",), 28, True))
        x.see(*separated(12, 12))
        x.step(2)
        self.assertEqual((x.unit.first.confirmed, x.unit.first.inside), (True, True))

    def test_outside_the_bound(self) -> None:
        forced = Case().see(press(FIRM, False))
        forced.step(1)
        self.assertFalse(forced.unit.first.inside)
        moved = Case(FLAT, alpha=Fraction(1, 5)).see(*separated(14, 14))
        moved.step(1)
        lit = Transition(FIRM, "Press(i)", SOFT, "{} | signal=lo")     # nothing explains it
        moved.see(lit)
        found = moved.step(2)
        self.assertTrue(found.segment_closed)
        self.assertEqual(moved.unit.first.outside, ("the confirmation segment was restarted",))
        self.assertIsNone(moved.unit.first.confirmed)


# ── criterion 14 and the whole path, on development streams ─────────────────────────────────
def possible(document: Json) -> Dict[Tuple[str, str], int]:
    out = {}
    for s in document["domain"]["skills"]:
        for node, cases in {"outcome": s.get("outcome_cases") or [],
                            **(s.get("observation_cases") or {})}.items():
            out[s["name"], node] = sum(1 if "deterministic" in c["distribution"] else 2
                                       for c in cases)
    return out


class TestOnStreams(unittest.TestCase):

    @staticmethod
    def run_unit(domain: str, rule: str, element: Optional[str], stream: int,
                 looks: Sequence[int]) -> Tuple[H.Bench, H.Unit, List[H.Transaction]]:
        true = C.base_document(domain)
        document = true if element is None else next(
            r.document for r in removals(true)[0]
            if r.rule == rule and ":".join(r.element[1:]) == element)
        episodes = D.direct_stream("development", domain, D.StartGate(document), stream, looks[-1])
        bench, unit, made = H.Bench(document), H.Unit.opened(A.S1), []
        for k, n in enumerate(looks):
            made.append(H.look(bench, unit, A.History(bench.start, episodes[:n]), k))
            unit = H.publish(bench, unit, made[-1])
        return bench, unit, made

    def test_an_atom_removal_is_relaxed_explained_and_restored_to_the_true_model(self) -> None:
        bench, unit, _ = self.run_unit("wedge", "R1", "Goto/outcome:at(B,handle_left)", 0,
                                       (10, 20, 30, 80, 120))
        now = H.statuses(unit.log)
        self.assertEqual({(e.category, now[e.number]) for e in unit.log if e.kind != H.STATUS},
                         {(M.F1, H.SUPERSEDED), (M.TESTED, H.PERMANENT),
                          (M.WITHDRAWAL, H.PERMANENT)})
        self.assertTrue(compare_families(C.base_document("wedge"),
                                         bench.project(unit.log).document()).family)

    def test_a_true_start_is_left_alone(self) -> None:
        for domain in ("wedge", "jam"):
            _, unit, _ = self.run_unit(domain, "", None, 1, (10, 40, 120))
            self.assertEqual((unit.log, unit.first), ((), None))

    def test_only_a_withdrawal_takes_a_label_away(self) -> None:
        """On five starts: no change takes a possibility or a state from any list; a withdrawal
        takes exactly the labels a forced relaxation of the unit added; the same input gives the
        same log."""
        withdrawals = changes = 0
        for domain, rule, element, stream in (
                ("wedge", "R1", "Goto/outcome:at(B,handle_left)", 2),
                ("wedge", "R1", "Goto/outcome:at(A,handle_right)", 0),
                ("wedge", "R3", "ClearJam:freed:-:jammed(door)", 1),
                ("jam", "R1", "Goto/outcome:at(B,handle_left)", 3),
                ("jam", "R1", "Goto/outcome:at(A,handle_right)", 1)):
            looks = (10, 20, 30, 40, 80)
            bench, unit, made = self.run_unit(domain, rule, element, stream, looks)
            for e in unit.log:
                before = bench.project(unit.log[:e.number]).document()
                after = bench.project(unit.log[:e.number + 1]).document()
                old, new = possible(before), possible(after)
                if e.kind == H.CHANGE:
                    changes += 1
                    self.assertTrue(all(new[n] >= old[n] for n in old))
                    self.assertTrue(M.applicability_kept(before, after))
                elif e.kind == H.WITHDRAW:
                    withdrawals += 1
                    a = unit.log[e.refers]
                    self.assertEqual(a.category, M.F1)
                    self.assertEqual(sum(old.values()) - sum(new.values()), len(a.labels))
            again = self.run_unit(domain, rule, element, stream, looks)[1]
            self.assertEqual(H.log_text(again.log), H.log_text(unit.log))
        self.assertGreater(changes, 5)
        self.assertGreater(withdrawals, 0)


if __name__ == "__main__":
    unittest.main()
