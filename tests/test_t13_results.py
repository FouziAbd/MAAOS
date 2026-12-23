"""T13 S4: the evaluation (`tests.t13_eval`), the runs (`tests.t13_runs`) and the committed result
files (ADR T13, decision 11, "Gate G-L", "Data, arms and budgets"; Amendment 1).

The first part checks the measures on hand-built records and against independent code; the second
the runs module: what it refuses, and the whole chain from a protocol to the verdicts on small
development sets; the third the result files, when they exist. No test opens a closed set, except
that a committed final file has a few of its runs regenerated under the committed protocol.
`MAAOS_T13_FULL=1` regenerates every file and compares the bytes.
"""
from __future__ import annotations

import ast
import collections
import contextlib
import dataclasses
import io
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures.process import BrokenProcessPool
from fractions import Fraction
from typing import Any, Dict, List, Sequence, Tuple
from unittest import mock

from pomdp import learn as L
from pomdp import patch as P
from pomdp import score as S
from pomdp.fit import SampleChecker, Transition, fit_parameters
from pomdp.generation import accept
from pomdp.repair import held_out as repair_held_out
from shared.versioning import ModelVersion
from tests import t12_corpus as C
from tests import t13_data as D
from tests import t13_eval as E
from tests import t13_injections as I
from tests import t13_runs as R
from tests.test_t13_candidates import FULL, brute_atoms, brute_effects, lists_of
from tests.test_t13_learn import Expanded
from tests.test_t13_score import FIRM, LIT, SOFT, atom, one, press, sampled_records, toy, two

Json = Dict[str, Any]
NAIVE_SEED = 13


# ── the ratios ──────────────────────────────────────────────────────────────────────────────
def naive_interval(pairs: Sequence[Tuple[int, int]]) -> Tuple[float, float]:
    """The percentile interval again, one unit drawn at a time."""
    rng, values = random.Random(NAIVE_SEED), []
    for _ in range(10_000):
        drawn = [pairs[i] for i in rng.choices(range(len(pairs)), k=len(pairs))]
        if sum(d for _, d in drawn):
            values.append(sum(n for n, _ in drawn) / sum(d for _, d in drawn))
    values.sort()
    n = len(values)
    return round(values[int(0.025 * n)], 6), round(values[math.ceil(0.975 * n) - 1], 6)


class TestClauses(unittest.TestCase):

    def of(self, rows: Sequence[Tuple[int, int, bool]], threshold: str = "4/5", sense: str = ">=",
           unit: str = "stream") -> Json:
        return E.clause({f"u{i:02d}": r for i, r in enumerate(rows)}, Fraction(threshold), sense,
                        unit)

    def test_the_ratio_of_sums_and_its_interval(self) -> None:
        """Every run counts once: 9 of 10 and 1 of 2 give 10/12, not the mean of the shares."""
        rows = [(9, 10, True), (1, 2, True), (4, 4, False)]
        x = self.of(rows)
        self.assertEqual((x["numerator"], x["denominator"], x["value"], x["verdict"]),
                         (14, 16, 0.875, E.MET))
        self.assertEqual(tuple(x["interval"]), naive_interval([r[:2] for r in rows]))
        self.assertEqual(x["words"], E.NOT_SEPARATED)              # one unit alone gives 1/2
        self.assertNotIn("bound", x)

    def test_the_words_at_the_ends_of_the_interval(self) -> None:
        """Both ends belong to the interval, and they are compared as rationals: 0.95 as a float is
        below 19/20. The first line is the closing read's case, whose interval is (0.87, 0.95)."""
        wins = (9, 8, 8, 10, 10, 9, 8, 9, 9, 10, 9, 10, 9, 9, 10, 10, 10, 8, 7, 10)
        x = self.of([(w, 10, w < 10) for w in wins], "19/20")
        self.assertEqual((tuple(x["interval"]), x["words"]), ((0.87, 0.95), E.NOT_SEPARATED))
        rows = [(w, 10) for w in wins]
        self.assertEqual(E.exact_interval(rows), (Fraction(87, 100), Fraction(19, 20)))
        for threshold in ("4/5", "9/10", "19/20", "1/20"):
            t = Fraction(threshold)
            for low, high, said in ((t, t + Fraction(1, 50), True), (t - Fraction(1, 50), t, True),
                                    (t - Fraction(1, 50), t - Fraction(1, 10 ** 9), False),
                                    (t + Fraction(1, 10 ** 9), t + Fraction(1, 50), False)):
                with mock.patch.object(E, "exact_interval", return_value=(low, high)):
                    y = self.of([(1, 2, True), (2, 2, False)], threshold)
                self.assertEqual("words" in y, said, (threshold, low, high))

    def test_the_verdict_is_on_the_point_estimate(self) -> None:
        rows = [(8, 10, True)] * 10 + [(10, 10, False)] * 10
        self.assertEqual(self.of(rows, "9/10")["verdict"], E.MET)              # exactly 0.9
        self.assertEqual(self.of(rows, "91/100")["verdict"], E.MISSED)
        self.assertEqual(self.of(rows, "9/10", "<=")["verdict"], E.MET)
        self.assertEqual(self.of(rows, "9/10")["words"], E.NOT_SEPARATED)
        self.assertNotIn("words", self.of(rows, "1/2"))
        with self.assertRaises(ValueError):
            self.of(rows, "1/2", ">")

    def test_the_degenerate_bootstrap(self) -> None:
        """No affected unit, or all of them: the exact bound on the share of units, with its unit;
        the ADR's 0.139 for 20 streams and 0.072 for 40 models."""
        x = self.of([(0, 5, False)] * 20, "1/20", "<=")
        self.assertEqual((x["verdict"], x["bound"]["bound"], x["bound"]["units"]),
                         (E.MET, round(1 - 0.05 ** (1 / 20), 6), 20))
        self.assertAlmostEqual(x["bound"]["bound"], 0.139, places=3)
        self.assertIn("share of streams", x["bound"]["text"])
        self.assertNotIn("interval", x)
        y = self.of([(0, 5, False)] * 40, "1/20", "<=", "model")
        self.assertAlmostEqual(y["bound"]["bound"], 0.072, places=3)
        self.assertIn("share of models", y["bound"]["text"])
        z = self.of([(4, 5, True)] * 20)
        self.assertAlmostEqual(z["bound"]["bound"], 0.861, places=3)
        self.assertIn("at least", z["bound"]["text"])
        # a unit without a case is no evidence about the units
        w = self.of([(5, 5, False)] * 18 + [(0, 0, False)] * 2)
        self.assertEqual((w["bound"]["units"], w["units"]), (18, 20))

    def test_no_case(self) -> None:
        x = self.of([(0, 0, False)] * 20)
        self.assertEqual((x["verdict"], x["value"]), (E.NO_CASE, None))
        self.assertNotIn("interval", x)
        # a resample without a case is left out
        self.assertEqual(E.interval([(1, 1), (0, 0)]), (1.0, 1.0))
        self.assertIsNone(E.interval([(0, 0)] * 3))

    def test_paired(self) -> None:
        a = {"u": (3, 4, True), "v": (4, 4, False), "w": (2, 4, True)}
        b = {"u": (1, 4, True), "v": (4, 4, False), "w": (2, 4, True)}
        x = E.paired(a, b)
        self.assertEqual(x["difference"], round(2 / 12, 6))
        self.assertEqual(tuple(x["interval"]), naive_interval([(2, 4), (0, 4), (0, 4)]))
        self.assertEqual(E.paired(a, a), {"difference": 0.0, "interval": (0.0, 0.0)})
        self.assertEqual(E.paired(a, {"u": (0, 0, False)}), {"difference": None})


# ── the items ───────────────────────────────────────────────────────────────────────────────
X, Y = ("dependency", "N/outcome", "x(a)"), ("dependency", "N/outcome", "y(a)")
STARTS = (E.Start("true", E.NULL, None), E.Start("one", E.NEW, X), E.Start("two", E.NEW, X, True),
          E.Start("old", E.KNOWN, X))


def fact(start: str, unit: str, **more: Any) -> E.Facts:
    """A perfect run of an identifiable target, but for what is given."""
    target = start != "true"
    base: Json = dict(
        start=start, unit=unit, evidence=unit, size=100, arm="learner", changed=target,
        written_back=True if target else None, members=(X,) if target else (),
        in_class=True if target else None, new_in_class=True if target else None,
        said=False if target else None, added=int(target), added_true=int(target), removed_true=0,
        family=True, priors=True, error=0.0, held=E.HeldOut(0, -5.0),
        start_held=E.HeldOut(3 if target else 0, -5.0), labels=((4, 4), (6, 6)))
    return E.Facts(**{**base, **more})


class TestItems(unittest.TestCase):

    def table(self, rows: List[E.Facts]) -> E.Table:
        return E.Table(rows, STARTS, ["u", "v"], "stream")

    def value(self, rows: List[E.Facts], item: str, **more: Any) -> Tuple[int, int, str]:
        x = self.table(rows).item(E.BY_NAME[item], "learner", more.get("size", 100))
        return x["numerator"], x["denominator"], x["verdict"]

    def test_the_registered_thresholds(self) -> None:
        """The gate table of the ADR."""
        self.assertEqual({i.name: (str(i.threshold), i.sense, i.sizes) for i in E.ITEMS}, {
            "5a recall": ("4/5", ">=", (100,)), "5a precision": ("9/10", ">=", (100,)),
            "5b": ("4/5", ">=", (100,)), "6": ("4/5", ">=", (100,)), "7": ("19/20", ">=", (100,)),
            "8 supported": ("19/20", ">=", (100,)), "8 contradicted": ("19/20", ">=", (100,)),
            "9": ("1/20", "<=", (100, 500))})
        self.assertEqual(E.BY_NAME["9"].roles, (E.NULL,))
        self.assertEqual({E.BY_NAME[n].roles for n in ("5a recall", "5a precision", "5b", "6", "7")},
                         {(E.NEW,)})
        self.assertEqual((E.RESAMPLES, E.SEED), (10_000, 13))

    def test_each_item(self) -> None:
        good = [fact(s, u) for u in "uv" for s in ("true", "one", "two", "old")]
        self.assertEqual({i.name: self.value(good, i.name) for i in E.ITEMS}, {
            "5a recall": (4, 4, E.MET), "5a precision": (4, 4, E.MET), "5b": (0, 0, E.NO_CASE),
            "6": (4, 4, E.MET), "7": (4, 4, E.MET), "8 supported": (24, 24, E.MET),
            "8 contradicted": (36, 36, E.MET), "9": (0, 2, E.MET)})
        # known cases are in no item
        spoiled = good[:3] + [fact("old", "u", written_back=False, family=False, added=9,
                                   labels=((0, 9), (0, 9)), held=E.HeldOut(9, 0.0))] + good[4:]
        self.assertEqual([self.value(spoiled, i.name) for i in E.ITEMS],
                         [self.value(good, i.name) for i in E.ITEMS])
        # a miss that added two wrong elements
        rows = [fact("one", "u", written_back=False, added=2, added_true=0, family=False,
                     held=E.HeldOut(3, -5.1)), *good[1:]]
        self.assertEqual(self.value(rows, "5a recall"), (4, 5, E.MET))
        self.assertEqual(self.value(rows, "5a precision"), (4, 6, E.MISSED))
        self.assertEqual(self.value(rows, "6"), (4, 5, E.MET))
        self.assertEqual(self.value(rows, "7"), (4, 5, E.MISSED))
        # a class: written and reported, only written, only reported
        both, wrote, told = (fact("one", "u", members=(X, Y), written_back=False, in_class=a, said=b)
                             for a, b in ((True, True), (True, False), (False, True)))
        self.assertEqual(self.value([both, wrote, told], "5b"), (1, 3, E.MISSED))
        self.assertEqual(self.value([both, wrote, told], "5a recall"), (0, 0, E.NO_CASE))
        # null starts, at both sizes
        rows = good + [fact("true", u, size=500, family=u == "u") for u in "uv"]
        self.assertEqual(self.value(rows, "9"), (0, 2, E.MET))
        self.assertEqual(self.value(rows, "9", size=500), (1, 2, E.MISSED))

    def test_no_worse(self) -> None:
        """Fewer contradicted test records first, whatever the likelihood; then a likelihood at least
        as high."""
        for a, b, expected in (((0, -9.0), (1, -1.0), True), ((1, -1.0), (0, -9.0), False),
                               ((2, -3.0), (2, -3.0), True), ((2, -3.000001), (2, -3.0), False)):
            self.assertEqual(E.HeldOut(*a).no_worse_than(E.HeldOut(*b)), expected)

    def test_the_labels(self) -> None:
        z, w = ("dependency", "N/outcome", "z(a)"), ("effect", "N", "up", "+", "z(a)")
        said = {X: ("S", ()), Y: ("S", ()), z: ("D", (X, z)), w: ("D", (Y, w)),
                ("dependency", "N/outcome", "a"): ("C", ()), ("effect", "N", "up", "-", "x"):
                ("n", ()), ("effect", "N", "up", "+", "x"): ("C", ())}
        true = frozenset({X, ("effect", "N", "up", "+", "x")})
        self.assertEqual(E.label_counts(said, true), ((2, 4), (1, 2)))

    def test_the_block(self) -> None:
        """The gate at the registered sizes, with and without the overlap rows; the arms paired; the
        gap to the oracle; the runs by start."""
        rows = [fact(s, u, size=n, arm=a, family=not (s == "two" and a == "other"))
                for a in ("learner", "other") for n in (100, 500) for u in "uv"
                for s in ("true", "one", "two", "old")]
        rows = [dataclasses.replace(f, labels=None, said=None) if f.arm == "other" else f
                for f in rows]
        held = {(u, n): E.HeldOut(0, -4.0) for u in "uv" for n in (100, 500)}
        x = E.evaluate(self.table(rows), "learner", held, {k: E.HeldOut(2, -1.0) for k in held})
        self.assertEqual(set(x["gate"]), {
            "5a recall at 100", "5a precision at 100", "5b at 100", "6 at 100", "7 at 100",
            "8 supported at 100", "8 contradicted at 100", "9 at 100", "9 at 500"})
        self.assertEqual(x["gate"]["6 at 100"]["denominator"], 4)
        self.assertEqual(x["gate without overlaps"]["6 at 100"]["denominator"], 2)
        self.assertEqual(x["paired"]["learner - other"]["100"]["6"]["difference"], 0.5)
        gap = x["to the oracle"]["100"]
        self.assertEqual(gap["learner"]["log-likelihood, mean difference"], -1.0)
        self.assertEqual(gap["start model"]["contradicted test records, mean difference"], 3.0)
        self.assertEqual(gap["tabular"]["contradicted test records, mean difference"], 2.0)
        self.assertEqual(x["by start"]["two"]["other"]["500"]["family-equivalent"], 0)
        # an arm without a report has no 5b and no 8, which is not a miss
        self.assertEqual({k: v for k, v in x["curves"]["other"]["100"]["items"].items()
                          if "denominator" not in v}, {
            k: {"verdict": E.NOT_APPLICABLE, "value": None}
            for k in ("5b", "8 supported", "8 contradicted")})
        judged = E.judge({"A": x})
        self.assertEqual({k: v["verdict"] for k, v in judged.items()}, {
            "5a": E.MET, "5b": E.MISSED, "6": E.MET, "7": E.MET, "8": E.MET, "9": E.MET,
            "10": E.MISSED})                                   # no clause with a case is not met


class TestApplicabilityItem(unittest.TestCase):

    def test_by_hand(self) -> None:
        def row(reading: str, unit: str = "stream 0", **more: Any) -> E.Reading:
            return E.Reading(**{**dict(start="r", known=False, source="loop", unit=unit, size=100,
                                       reading=reading, attempts=0, refused=0, named=False), **more})
        rows = [row(L.NEVER_REACHED), row(L.WITHHELD, "stream 1"),
                row(L.ALL_REFUSED, start="k", known=True, attempts=4, refused=4),
                row(L.ALL_REFUSED, source="direct", attempts=5, refused=5)]
        x = E.evaluate_applicability(rows, ["stream 0", "stream 1"])
        self.assertEqual({k: (v["numerator"], v["denominator"], v["verdict"])
                          for k, v in x["gate"].items()}, {"10 at 100": (2, 2, E.MET)})
        self.assertEqual(x["gate with known cases"]["10 at 100"]["verdict"], E.MISSED)
        self.assertEqual(x["by start"]["r"]["direct"]["100"]["refused"], 5)
        bad = E.evaluate_applicability([row(L.WITHHELD, named=True)], ["stream 0"])
        self.assertEqual(bad["gate"]["10 at 100"]["verdict"], E.MISSED)
        self.assertEqual(set(E.UNTRIED), {L.NEVER_REACHED, L.WITHHELD})

    def test_a_patch_that_names_it(self) -> None:
        def text(**op: Any) -> str:
            return json.dumps([op])
        lit = {"name": "lit", "args": ["x"]}
        a = {"literal": lit, "positive": False}
        for patch, expected in (
                (text(op="remove_precondition", skill="N", literal=lit), True),
                (text(op="add_precondition", skill="N", literal=lit), True),
                (text(op="split_case", node="N/outcome", atom=a), True),
                (text(op="split_case", node="N/observation/c", atom=a), False),
                (text(op="split_case", node="M/outcome", atom=a), False),
                (text(op="split_case", node="N/outcome", atom={"equals": ["x", "i"]}), False),
                (text(op="add_effect", skill="N", literal=lit), False)):
            self.assertEqual(E.names_literal([patch], "N", "lit(x)"), expected, patch)
        # what writes the literal anywhere in the skill, reported beside the item
        wrote = [text(op="split_case", node="N/observation/c", atom=a),
                 text(op="add_effect", skill="N", literal=lit),
                 text(op="split_case", node="M/outcome", atom=a),
                 text(op="widen_case", node="N/outcome", atom={"equals": ["x", "i"]}),
                 text(op="remove_parameter", name="p")]
        self.assertEqual(E.writes_literal(wrote, "N", "lit(x)"), 2)


# ── the measures against independent code ───────────────────────────────────────────────────
class TestMeasures(unittest.TestCase):

    def test_the_evaluation_calls_no_learner(self) -> None:
        tree = ast.parse((C.ROOT / "tests" / "t13_eval.py").read_text(encoding="utf-8"))
        modules = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertFalse(modules & {"pomdp.score", "pomdp.candidates", "pomdp.learn",
                                    "tests.t13_injections", "tests.t13_runs"})

    def test_the_elements(self) -> None:
        for name in C.FULL_BASES:
            doc = C.base_document(name)
            for d in (doc, *(r.document for r in I.removals(doc)[0])):
                self.assertEqual(E.elements(d), {e for e in I.elements(d)
                                                 if e[0] != "precondition"})

    def test_a_record_against_the_fitter(self) -> None:
        """The monomials against `SampleChecker` on random records, and the held-out measure against
        `pomdp.repair.held_out` on the explained ones."""
        for name in ("G0", "G1", "G3", "wedge"):
            doc = C.base_document(name)
            episodes = sampled_records(name, 30)
            counted = E.records_of(doc, episodes)
            self.assertEqual(sum(counted.values()), sum(1 + len(e.transitions) for e in episodes))
            domain, problem = accept(doc, P.LOAD_STAMP)
            checker, model = SampleChecker(domain, problem), E.RecordModel(doc)
            zero = 0
            for e in episodes:
                own = [r for r in E.records_of(doc, [e])]
                checks = [(("initial", e.initial), checker.check_initial(e.initial))]
                checks += [(next(r for r in own if r[0] == "step" and r[1:4] == (
                    t.pre, t.action, t.post) and E.records_of(doc, [dataclasses.replace(
                        e, transitions=(t,))])[r]), checker.check_transition(t))
                    for t in e.transitions]
                for record, check in checks:
                    found = model(record)
                    self.assertEqual(found is None, check.kind is not None)
                    zero += found is None
                    if found is not None:
                        powers: Dict[str, List[int]] = {}
                        for x in check.samples:
                            powers.setdefault(x.parameter, [0, 0])[not x.success] += 1
                        self.assertEqual(found, tuple((n, u, v) for n, (u, v)
                                                      in sorted(powers.items())))
            self.assertGreater(zero, 5)
        true = D.generated_model(4)
        train, test = D.generated_training(4, 0, 30), D.generated_test(4, 50)
        values = E.fitted_values(true.document, train)
        fit = fit_parameters(*accept(true.document, P.LOAD_STAMP), train,
                             version=ModelVersion(0, "x"))
        other = repair_held_out(fit.domain, true.problem, test)
        mine = E.held_out(true.document, values, E.records_of(true.document, test))
        self.assertEqual((mine.contradicted, other.unexplained), (0, 0))
        self.assertAlmostEqual(mine.log_likelihood, other.log_likelihood, places=5)
        removed = next(r.document for r in I.removals(true.document)[0] if r.rule == "R3")
        fit = fit_parameters(*accept(removed, P.LOAD_STAMP), train, version=ModelVersion(0, "x"))
        self.assertEqual(E.held_out(removed, E.fitted_values(removed, train),
                                    E.records_of(removed, test)).contradicted,
                         repair_held_out(fit.domain, true.problem, test).unexplained)

    def test_the_tabular_baseline(self) -> None:
        """By hand on the small model: frequencies, a row never visited stays in place and reads
        uniformly."""
        doc = toy([([], two("p", "up", "down"))], [([], two("q", "lo", "hi"))])
        truth = E.Truth(doc, {"p": Fraction(1, 2), "q": Fraction(1, 2)})
        train = [S.Episode(SOFT, (press(SOFT, False, "lo"), press(SOFT, False, "hi"),
                                  press(SOFT, False, "lo"), press(SOFT, True, "lo")))]
        lit = SOFT | {LIT}
        for test, expected in (
                (("step", SOFT, "Press(i)", SOFT, ("lo",)), Fraction(3, 4) * Fraction(2, 3)),
                (("step", SOFT, "Press(i)", SOFT, ("hi",)), Fraction(3, 4) * Fraction(1, 3)),
                (("step", SOFT, "Press(i)", lit, ("lo",)), Fraction(1, 4)),
                (("step", SOFT, "Press(i)", lit, ("hi",)), 0),
                (("initial", SOFT), 1), (("initial", FIRM), 0),
                (("step", FIRM, "Press(i)", FIRM | {LIT}, ("lo",)), 0)):
            found = truth.tabular(train, {test: 3})
            self.assertEqual(found.contradicted, 0 if expected else 3)
            if expected:
                self.assertAlmostEqual(found.log_likelihood, 3 * math.log(expected), places=6)
        stay = truth.tabular(train, {("step", FIRM, "Press(i)", FIRM, ("lo",)): 1})
        self.assertEqual(stay.contradicted, 0)

    def test_identifiability_by_hand(self) -> None:
        """`soft(x)` on the channel: with `Press(i)` alone `soft(i)` is as good; with `Press(j)`
        beside a soft i it is not. An atom replaced with the opposite sign counts too."""
        doc = toy([([], one("down"))], [([atom("soft", "x")], one("hi")), ([], one("lo"))])
        node = "Press/observation/signal"
        target = ("dependency", node, "soft(x)")
        truth = E.Truth(doc, {"p": Fraction(1, 2), "q": Fraction(1, 2)})

        def of(*episodes: S.Episode) -> Tuple[E.Element, ...]:
            return truth.equivalents(target, frozenset(E.records_of(doc, episodes)))

        def step(pre: frozenset, item: str, symbol: str) -> Transition:
            return dataclasses.replace(press(pre, False, symbol), action=f"Press({item})")
        only_i = S.Episode(SOFT, (step(SOFT, "i", "hi"), step(FIRM, "i", "lo")))
        self.assertEqual(of(only_i), (("dependency", node, "soft(i)"), target))
        apart = S.Episode(SOFT, (*only_i.transitions, step(SOFT, "j", "lo")))
        self.assertEqual(of(apart), (target,))
        # i soft always: x = i, or the opposite of x = j (which is no atom), or not lit(...)
        always = S.Episode(SOFT, (step(SOFT, "i", "hi"), step(SOFT, "j", "lo")))
        self.assertIn(("dependency", node, "x=i"), of(always))
        self.assertNotIn(("dependency", node, "x=j"), of(always))
        opposite = S.Episode(SOFT, (step(SOFT, "i", "hi"),
                                    dataclasses.replace(press(FIRM | {LIT}, False, "lo"))))
        self.assertIn(("dependency", node, "lit(x)"), of(opposite))          # not lit(x)

    def own_alternatives(self, doc: Json, target: E.Element) -> List[Tuple[E.Element, Json]]:
        """Every other element in the target's place, written here: an atom of the node with either
        sign, or an effect of any outcome of the skill with either sign."""
        out: List[Tuple[E.Element, Json]] = []
        k, skill = next((k, s) for k, s in enumerate(doc["domain"]["skills"])
                        if s["name"] == target[1].split("/")[0])
        if target[0] == "dependency":
            for a, same in ((a, same) for a in brute_atoms(doc, skill) for same in (True, False)):
                new = json.loads(json.dumps(doc))
                cases = next(c for node, _, _, c in lists_of(new) if node == target[1])
                fits = True
                for c in cases:
                    for i, b in enumerate(c["when"]):
                        if I._bare(b) == target[2]:
                            sign = b.get("positive", True) == same
                            fits &= sign or "literal" in a
                            c["when"][i] = {**a, "positive": sign} if "literal" in a else a
                if fits and I._bare(a) != target[2]:
                    out.append((("dependency", target[1], I._bare(a)), new))
            return out
        _, name, outcome, sign, literal = target
        for label, positive, x in brute_effects(doc, skill):
            element = ("effect", name, label, "+" if positive else "-", I._text(x))
            new = json.loads(json.dumps(doc))
            groups = dict(I._effect_groups(new["domain"]["skills"][k]))
            groups[outcome][:] = [e for e in groups[outcome] if (I._sign(e["positive"]), I._text(
                e["predicate"])) != (sign, literal)]
            if element != target and all(I._text(e["predicate"]) != I._text(x)
                                         for e in groups[label]):
                groups[label].append({"predicate": x, "positive": positive})
                out.append((element, new))
        return out

    def test_an_effect_of_another_outcome(self) -> None:
        """An effect moved to the other outcome of its skill: with one parameter between the two, and
        nothing else to tell them apart, the documents are one family (the pair reversed), so no
        evidence identifies the outcome. Wedge's `open(door)`, and five generated models."""
        door = C.base_document("wedge")
        cases = [("wedge", door, D.stream(D.DEVELOPMENT, "wedge", 0, 30),
                  ("effect", "CooperateOpen", "opened", "+", "open(door)"), "stuck")]
        for i, skill, literal in ((15, "Tweak", "nib(w)"), (22, "Coax", "lum(u)"),
                                  (23, "Tweak", "vey(w)"), (34, "Tweak", "quell(w)"),
                                  (38, "Nudge", "lum(w)")):
            document = D.generated_model(i).document
            other = next(o["label"] for s in document["domain"]["skills"] if s["name"] == skill
                         for o in s["outcomes"] if o["label"] != "took")
            cases.append((f"G{i}", document, D.generated_training(i, 0, 100),
                          ("effect", skill, "took", "+", literal), other))
        for name, document, episodes, target, other in cases:
            with self.subTest(model=name):
                truth = E.Truth(document, {})
                moved = ("effect", target[1], other, *target[3:])
                self.assertIn(target, truth.elements)
                self.assertEqual(truth.equivalents(target, frozenset(E.records_of(
                    document, episodes))), tuple(sorted((target, moved))))
                self.assertTrue(truth.family(dict(E.alternatives(document, target))[moved]).family)

    def test_identifiability_against_the_exhaustive_check(self) -> None:
        """Every alternative of every target of G0 to G3 on a short evidence set, the alternatives
        written here."""
        found: collections.Counter = collections.Counter()
        for i in range(4):
            model = D.generated_model(i)
            episodes = D.generated_training(i, 7, 4)
            truth = E.Truth(model.document, {p.name: p.effective_value
                                             for p in model.domain.parameters})
            evidence = S.Evidence(S.start_model(model.document), episodes)
            mine = Expanded(model.document, evidence)
            records = frozenset(E.records_of(model.document, episodes))
            for r in I.removals(model.document)[0]:
                if r.rule == "R2":
                    continue
                members = {r.element}
                own = self.own_alternatives(model.document, r.element)
                self.assertEqual({e for e, _ in own},
                                 {e for e, _ in E.alternatives(model.document, r.element)})
                for element, document in own:
                    if element not in members and mine.equivalent(Expanded(document, evidence)):
                        members.add(element)
                self.assertEqual(set(truth.equivalents(r.element, records)), members)
                found[len(members) > 1] += 1
        self.assertGreater(min(found[True], found[False]), 4)

    def test_the_estimation_error(self) -> None:
        doc = toy([([], two("p", "up", "down"))])
        truth = E.Truth(doc, {"p": Fraction(3, 10), "q": Fraction(1, 2)})
        other = toy([([], two("n", "down", "up"))], parameters={"n": ("1", "1"), "q": ("1", "1")})
        same = truth.family(other)
        self.assertTrue(same.family)
        self.assertEqual(truth.error(same, {"n": Fraction(3, 5), "q": Fraction(11, 20)}), 0.1)


class TestFactorChoice(unittest.TestCase):

    def test_the_rule(self) -> None:
        f = Fraction
        for low, high, expected in (
                (None, None, 19), (f(1, 2), None, 1), (None, f(1, 2), 19),
                (f(1, 2), f(1, 2), 19), (f(51, 100), f(1, 2), 19), (f(511, 1000), f(1, 2), 1),
                (f(1, 2), f(3, 5), 19), (f(3, 5), f(1, 2), 1)):
            self.assertEqual(R.choose_factor(low, high), expected, (low, high))

    def test_f1(self) -> None:
        """Pooled over runs: the null start's additions count against the precision."""
        starts = {i.start.id: i for i in R.injections(C.base_document("G1"), group="G1")}
        target = next(i for i in starts.values() if i.start.target
                      and i.start.target[0] == "effect")
        assert target.start.target is not None
        _, skill, outcome, sign, literal = target.start.target
        name, args = literal[:-1].split("(")
        back = json.dumps([{"op": "add_effect", "skill": skill, "outcome": outcome, "at": None,
                            "positive": sign == "+", "literal": {"name": name,
                                                                 "args": args.split(",")}}])
        rows = [{"start": target.start.id, "patches": [back]}, {"start": target.start.id,
                                                                "patches": []}]
        x = R.f1(rows, starts)
        self.assertEqual((x["precision"], x["recall"], x["F1"]), ("1", "1/2", "2/3"))
        nothing = R.f1(rows[1:], starts)
        self.assertEqual((nothing["precision"], nothing["F1"]), ("None", "None"))


# ── the runs module ─────────────────────────────────────────────────────────────────────────
class TestRefusals(unittest.TestCase):

    def setUp(self) -> None:
        """No source of a closed set can be reached."""
        def reached(*_: object, **__: object) -> None:
            raise AssertionError("a source was reached")
        for target in ("tests.t13_data.t8_data.loop", "tests.t13_data.generated_document",
                       "domains.cooperative_grid_wedge_po.make_environment"):
            patcher = mock.patch(target, side_effect=reached)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.files: Dict[str, bytes] = {}
        here = mock.patch.object(R, "head_bytes", side_effect=lambda p: self.files.get(
            p.as_posix()))
        here.start()
        self.addCleanup(here.stop)
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = mock.patch.object(R, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        for p in R.FROZEN:
            self.put(p, f"text of {p}".encode(), True)

    def put(self, path: str, data: bytes, commit: bool) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_bytes(data)
        if commit:
            self.files[path] = data

    def run_step(self, *argv: str) -> Tuple[int, str]:
        said = io.StringIO()
        with contextlib.redirect_stderr(said), contextlib.redirect_stdout(io.StringIO()):
            code = R.main(argv)
        return code, said.getvalue()

    def protocol(self, **more: Any) -> bytes:
        plans = R.plans(R.Place(None), False, False)
        return json.dumps({
            "stand-in": False, "modules": R.module_hashes(R._here), "factor": 19,
            "arms": [dataclasses.asdict(a) for a in (R.learner(19), *R.BASELINES)],
            "reductions": {R.REDUCE_A: False, R.REDUCE_B: False}, "starts": {"a": [], "b": [],
                                                                             "c": []},
            "plans": {k: json.loads(json.dumps(dataclasses.asdict(p))) for k, p in plans.items()},
            "runs": {"a": 0, "b": 0, "c": 0}, **more}).encode()

    def test_a_final_step_needs_the_committed_protocol(self) -> None:
        path = f"{R.RESULTS}/{R.PROTOCOL_FILE}"
        for step in ("--final-a", "--final-b", "--final-c"):
            code, said = self.run_step(step)
            self.assertEqual((code, "is not committed" in said), (2, True), said)
        self.put(path, self.protocol(), False)
        self.assertIn("is not committed", self.run_step("--final-a")[1])
        self.put(path, self.protocol(), True)
        self.put(path, self.protocol(factor=1), False)
        self.assertIn("differs from HEAD", self.run_step("--final-a")[1])
        self.put(path, self.protocol(), True)
        self.assertIn("the start documents are not the protocol's", self.run_step("--final-a")[1])
        self.put(R.FROZEN[2], b"another learner", True)
        code, said = self.run_step("--final-a")
        self.assertEqual((code, R.FROZEN[2] in said), (2, True))
        self.put(path, self.protocol(**{"stand-in": True}), True)
        self.assertIn("stand-in", self.run_step("--final-a")[1])

    def test_the_plans_are_the_protocols(self) -> None:
        data = json.loads(self.protocol())
        data["plans"]["a"]["sizes"] = [100]
        self.put(f"{R.RESULTS}/{R.PROTOCOL_FILE}", json.dumps(data).encode(), True)
        self.assertIn("the plans are not the protocol's", self.run_step("--final-a")[1])

    def test_nothing_is_written_over(self) -> None:
        self.put(f"{R.RESULTS}/{R.PROTOCOL_FILE}", self.protocol(), True)
        for step, name in (("--final-a", R.RAW["a"]), ("--final-b", R.RAW["b"]),
                           ("--final-c", R.RAW["c"]), ("--protocol", R.PROTOCOL_FILE),
                           ("--validation", R.VALIDATION_FILE),
                           ("--development", R.DEVELOPMENT_FILE)):
            self.put(f"{R.RESULTS}/{name}", b"{}", False)
            code, said = self.run_step(step)
            self.assertEqual((code, "no result is written over" in said), (2, True), step)

    def test_an_evaluation_needs_the_committed_raw_file(self) -> None:
        self.put(f"{R.RESULTS}/{R.PROTOCOL_FILE}", self.protocol(), True)
        raw = f"{R.RESULTS}/{R.RAW['a']}"
        self.assertIn("is not committed", self.run_step("--evaluate-a")[1])
        self.put(raw, b'{"raw": {}}', False)
        self.assertIn("is not committed", self.run_step("--evaluate-a")[1])
        self.put(raw, b'{"raw": {}, "evaluation": {}}', True)
        self.assertIn("holds an evaluation", self.run_step("--evaluate-a")[1])
        out = self.root / "work"
        out.mkdir()
        (out / R.RAW["a"]).write_text('{"raw": {"runs": []}}', encoding="utf-8")
        self.assertIn("is not the committed one", self.run_step("--evaluate-a", "--out",
                                                                str(out))[1])

    def test_the_gate_needs_the_committed_files(self) -> None:
        self.assertIn("is not committed", self.run_step("--gate")[1])
        self.put(f"{R.RESULTS}/{R.PROTOCOL_FILE}", self.protocol(), True)
        for name in R.RAW.values():
            code, said = self.run_step("--gate")
            self.assertEqual((code, f"{name} is not committed" in said), (2, True), said)
            self.put(f"{R.RESULTS}/{name}", b'{"evaluation": {"gate": {}}}', True)
        self.assertEqual(self.run_step("--gate")[0], 0)
        self.put(f"{R.RESULTS}/{R.RAW['b']}", b'{"evaluation": {"gate": {}} }', False)
        self.assertIn("differs from HEAD", self.run_step("--gate")[1])
        self.put(f"{R.RESULTS}/{R.RAW['b']}", b'{"raw": {}}', True)
        self.assertIn("is not evaluated", self.run_step("--gate")[1])
        self.put("pomdp/fit.py", b"another fitter", True)
        self.assertIn("pomdp/fit.py", self.run_step("--gate")[1])

    def test_validation_and_protocol_need_frozen_modules(self) -> None:
        self.put(R.FROZEN[0], b"changed", False)
        code, said = self.run_step("--validation")
        self.assertEqual((code, "differs from HEAD" in said), (2, True), said)
        self.assertIn("is not committed", self.run_step("--protocol")[1])
        self.put(f"{R.RESULTS}/{R.VALIDATION_FILE}", b'{"modules": {}, "factor": 19}', True)
        self.assertIn("differs from HEAD", self.run_step("--protocol")[1])
        self.put(R.FROZEN[0], b"changed", True)
        self.assertIn("changed after the validation run", self.run_step("--protocol")[1])

    def test_the_command_line(self) -> None:
        for argv in (["--final-a", "--stand-in"], ["--final-a", "--reduce-seeds"], [],
                     ["--validation", "--stand-in", "--out", "x"], ["--final-a", "--final-b"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                R.main(argv)

    def test_what_a_plan_may_ask_for(self) -> None:
        """The registered plans and their two reductions; a seed, a stream or a size outside them is
        refused before anything is drawn."""
        change = dataclasses.replace
        for plan in (R.FINAL_A, R.FINAL_B, R.FINAL_C, R.VALIDATION_JAM, R.VALIDATION_B,
                     change(R.FINAL_A, baseline_sizes=R.REDUCED_A), change(R.FINAL_B, seeds=5),
                     R.DEVELOPMENT_A, R.DEVELOPMENT_B, R.DEVELOPMENT_C, *R.STAND_IN.values()):
            R.check_plan(plan)
        for plan in (change(R.FINAL_A, sizes=(100,)), change(R.FINAL_A, train=(0, 1)),
                     change(R.FINAL_A, domain="jam"), change(R.FINAL_A, test=(5,)),
                     change(R.FINAL_B, seeds=11), change(R.FINAL_B, sizes=(50,)),
                     change(R.FINAL_B, models=(100,)), change(R.VALIDATION_B, seeds=6),
                     change(R.FINAL_C, direct_streams=(10,)), change(R.FINAL_C, loop_sizes=(5,)),
                     change(R.VALIDATION_JAM, sizes=(500,)),
                     change(R.DEVELOPMENT_A, train=(19, 20)), change(R.DEVELOPMENT_A, sizes=(501,),
                                                                     baseline_sizes=()),
                     change(R.DEVELOPMENT_A, test=(0,)), change(R.DEVELOPMENT_B, seeds=11),
                     change(R.DEVELOPMENT_B, models=(40,)), change(R.DEVELOPMENT_B, sizes=(0,)),
                     change(R.DEVELOPMENT_C, direct_streams=(20,))):
            with self.assertRaises(ValueError, msg=repr(plan)):
                R.check_plan(plan)

    def test_the_registered_plans(self) -> None:
        """The table of the ADR, with Amendment 1."""
        self.assertEqual((R.FINAL_A.data, R.FINAL_A.train, R.FINAL_A.test, R.FINAL_A.test_episodes,
                          R.FINAL_A.sizes, R.FINAL_A.baseline_sizes),
                         (D.FINAL_A, tuple(range(20)), tuple(range(20, 30)), 500,
                          (5, 10, 20, 50, 100, 200, 500), (5, 10, 20, 50, 100, 200, 500)))
        self.assertEqual((R.FINAL_B.models, R.FINAL_B.seeds, R.FINAL_B.sizes,
                          R.FINAL_B.test_episodes), (tuple(range(200, 240)), 10, (20, 100, 500), 500))
        self.assertEqual(R.FINAL_C, R.ApplicabilityPlan(
            D.FINAL_A, tuple(range(20)), (100, 500), D.FINAL_C, tuple(range(10)), (20, 100, 200)))
        a, c = R.door_injections("wedge"), R.precondition_injections("wedge")
        roles = collections.Counter(i.start.role for i in a)
        self.assertEqual((roles, len(c)), ({E.NEW: 10, E.KNOWN: 9, E.NULL: 3}, 10))
        self.assertEqual(sum(i.start.overlap for i in a if i.start.role == E.NEW), 4)
        self.assertEqual(R._run_counts(
            {"a": R.FINAL_A, "b": R.FINAL_B, "c": R.FINAL_C}, {"a": a, "b": [None] * 260, "c": c}),
            {"a": 9240, "b": 260 * 10 * 3 * 3, "c": 700})
        jam = R.door_injections("jam", False)
        self.assertEqual(len(jam) * len(R.VALIDATION_JAM.train) * 2, 340)


def tiny_chain(out: pathlib.Path, workers: str) -> Json:
    """The commands of the final sets, from the protocol to the verdicts, on tiny open sets: the
    code of the runs with its stand-in plans and the lists of doors made shorter. Run in a fresh
    interpreter by `test_from_a_protocol_to_the_verdicts`."""
    few = tuple(i for i in R.door_injections("jam")
                if i.start.id == "R1:ClearJam/outcome:jammed(door)")
    removed = R.precondition_injections("wedge")[:1]
    plans = {
        "a": R.DoorPlan(D.DEVELOPMENT, "jam", (1,), (10,), 20, (100,), ()),
        "b": R.GeneratedPlan(D.DEVELOPMENT, (5, 8), 1, (100,), 30),
        "c": R.ApplicabilityPlan(D.DEVELOPMENT, (0,), (20,), D.DEVELOPMENT, (0,), (10,))}
    with mock.patch.object(R, "STAND_IN", plans), \
            mock.patch.object(R, "door_injections", lambda *_: few), \
            mock.patch.object(R, "precondition_injections", lambda *_: removed):
        for step in ("protocol", "final-a", "final-b", "final-c", "evaluate-a", "evaluate-b",
                     "evaluate-c"):
            if R.main([f"--{step}", "--stand-in", "--out", str(out), "--workers", workers]):
                raise RuntimeError(step)
        refused = [R.main([f"--{step}", "--stand-in", "--out", str(out)])
                   for step in ("evaluate-a", "final-a")]
        return {"gate": R.gate(R.Place(out, True)), "refused": refused}


def slow_echo(seconds: float) -> Tuple[float, int]:
    time.sleep(seconds)
    return seconds, os.getpid()


def die(task: int) -> int:
    if task == 1:
        os._exit(3)
    return task


class TestPipeline(unittest.TestCase):

    def test_from_a_protocol_to_the_verdicts(self) -> None:
        """The same files with one process and with three, each in a fresh interpreter and under its
        own hash seed; the raw file rebuilt into the learner's own documents; an evaluation is not
        made twice and nothing is written over; no file names a process, a time or a host."""
        texts, code = [], (
            "import json, pathlib, sys\n"
            "from tests.test_t13_results import tiny_chain\n"
            "found = tiny_chain(pathlib.Path(sys.argv[1]), sys.argv[2])\n"
            "print(json.dumps(found))\n")
        with tempfile.TemporaryDirectory() as work:
            for workers, seed in (("1", "0"), ("3", "77")):
                out = pathlib.Path(work) / workers
                said = subprocess.run(
                    [sys.executable, "-B", "-c", code, str(out), workers], cwd=C.ROOT, text=True,
                    env={**os.environ, "PYTHONHASHSEED": seed}, check=True, capture_output=True)
                found = json.loads(said.stdout.splitlines()[-1])
                self.assertEqual(found["refused"], [2, 2])
                self.assertEqual(set(found["gate"]), {"5a", "5b", "6", "7", "8", "9", "10"})
                self.assertIn(f"{workers} process(es), as asked", said.stdout)
                texts.append({p.name: p.read_text(encoding="utf-8") for p in sorted(out.iterdir())})
        self.assertEqual(texts[0], texts[1])
        self.assertEqual(set(texts[0]), {R.PROTOCOL_FILE, *R.RAW.values()})
        for name, text in texts[0].items():
            for word in ("worker", "process", "seconds", "cpu", "memory", "/home", "/tmp"):
                self.assertNotIn(word, text.lower().replace("first 8 bytes", ""), name)
        a, b = (json.loads(texts[0][R.RAW[w]]) for w in "ab")
        self.assertEqual(len(a["raw"]["runs"]), 1)
        starts = {i.start.id: i for i in R.model_injections(8, None)}
        evidence = S.Evidence(S.start_model(starts["G8:true"].document),
                              D.generated_training(8, 0, 100))
        checked = 0
        for row in R.decoded(b["raw"]):
            if row["start"] in starts and row["report"] is not None:
                i = starts[row["start"]]
                run = L.learn(i.document, evidence, "x", factor=19)
                self.assertEqual(E.rebuild(i.document, row["patches"]), run.document)
                report = L.report(run.start, evidence, run.lineage)
                self.assertEqual({e: (c, m) for e, c, m in R.report_rows(report)}, row["report"])
                checked += 1
        self.assertEqual(checked, len(starts))
        a = b
        facts = [dict(zip(a["evaluation"]["fact columns"], f)) for f in a["evaluation"]["facts"]]
        # the gate against the facts, summed again
        rows = [(a["raw"]["starts"][r[0]]["role"], r[2], f) for r, f in zip(a["raw"]["runs"], facts)]
        new = [f for (role, n, f), r in zip(rows, a["raw"]["runs"])
               if role == E.NEW and n == 100 and r[3] == 0]                 # the learner's arm
        self.assertEqual([a["evaluation"]["gate"]["6 at 100"][k] for k in ("numerator",
                                                                           "denominator")],
                         [sum(f["family"] for f in new), len(new)])

    def test_the_results_come_in_the_order_of_the_tasks(self) -> None:
        """The first tasks end last."""
        tasks = [0.2, 0.1, 0.0, 0.05, 0.0]
        for workers in (1, 2, 5):
            self.assertEqual([x for x, _ in R.in_order(slow_echo, tasks, workers)], tasks)
        self.assertGreater(len({pid for _, pid in R.in_order(slow_echo, tasks, 3)}), 1)

    def test_a_worker_that_raises_stops_the_run(self) -> None:
        """Its error is the run's, with one process and with several, and no file is written; so is
        the death of a process."""
        for workers in ("1", "3"):
            with tempfile.TemporaryDirectory() as work, \
                    mock.patch.object(R, "one_run", side_effect=ZeroDivisionError("in a task")):
                out = pathlib.Path(work)
                plan = R.GeneratedPlan(D.DEVELOPMENT, (8, 11), 2, (20,), 5)
                with mock.patch.object(R, "STAND_IN", {**R.STAND_IN, "b": plan}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(R.main(["--protocol", "--stand-in", "--out", work,
                                             "--workers", "1"]), 0)
                    with self.assertRaisesRegex(ZeroDivisionError, "in a task"):
                        R.main(["--final-b", "--stand-in", "--out", work, "--workers", workers])
                self.assertEqual([p.name for p in out.iterdir()], [R.PROTOCOL_FILE])
        with self.assertRaises(BrokenProcessPool):
            list(R.in_order(die, [0, 1, 2], 2))

    def test_the_choice_of_the_workers(self) -> None:
        need = R.WORKER_MB * R.MEMORY_MARGIN
        for cpus, memory, expected, word in ((24, 100 * need, 24, "the CPUs"),
                                             (24, 6.9 * need, 6, "memory"), (4, 4 * need, 4, "CPUs"),
                                             (8, 0.5 * need, 1, "memory"), (3, None, 3, "not known")):
            found, why = R.choose_workers(cpus, memory)
            self.assertEqual(found, expected)
            self.assertIn(word, why)
        with mock.patch.object(R.os, "sched_getaffinity", return_value={0, 5}), \
                mock.patch.object(R, "available_mb", return_value=1e6):
            self.assertEqual(R.workers_of("auto")[0], 2)          # the CPUs this process may use
            self.assertEqual(R.workers_of("7"), (7, "as asked"))
        memory = R.available_mb()
        self.assertTrue(memory is None or memory > 0)
        for text in ("0", "-1", "many", "1.5"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                R.main(["--gate", "--workers", text])
        self.assertEqual([R.speed_up(n) for n in (1, R.SPEED_UP[-1][0], 500)],
                         [1.0, R.SPEED_UP[-1][1], R.SPEED_UP[-1][1]])

    def test_a_stored_patch_names_the_runs_own_ids(self) -> None:
        """A run whose second patch is about the case its first one made."""
        true = C.base_document("wedge")
        document = next(r.document for r in I.removals(true)[0]
                        if r.id == "R1:Goto/outcome:at(agent,goal)")
        evidence = S.Evidence(S.start_model(true), D.stream(D.DEVELOPMENT, "wedge", 0, 5))
        run = L.learn(document, evidence, "x", limit=2)
        node = "ClearJam/outcome"
        lineage = run.lineage
        split = next(c for c in L.candidates(lineage) if c.node == node and isinstance(
            c.operations[0], P.SplitCase) and not c.operations[0].distribution.canonical().get(
                "bernoulli"))
        step = L.Step(split, P.apply(lineage, split.operations).entry, run.last, run.last, 0, None, ())
        lineage = P.commit(lineage, P.apply(lineage, split.operations), P.PatchStamp("v", "t"))
        own = lineage.ids(node)[[i for i, c in enumerate(lineage.ids(node)) if "#" not in c][0]]
        widen = next(c for c in L.candidates(lineage) if c.case == own and c.key != "")
        later = P.apply(lineage, widen.operations)
        lineage = P.commit(lineage, later, P.PatchStamp("v", "t"))
        made = dataclasses.replace(run, steps=(*run.steps, step, dataclasses.replace(
            step, patch=widen, entry=later.entry)), lineage=lineage)
        texts = R.local_patches(made)
        self.assertIn(f'"@{len(run.steps)}.', texts[-1])
        self.assertNotIn(step.entry, "".join(texts))
        self.assertEqual(E.rebuild(document, texts), lineage.document())

    def test_the_text_of_a_file(self) -> None:
        data = {"b": [[i, "x" * 30] for i in range(9)], "a": {"c": {"d": {"e": ["y" * 60] * 3}}},
                "z": None, "f": 0.1}
        text = R.dump(data)
        self.assertEqual(json.loads(text), data)
        self.assertEqual(text, R.dump(json.loads(text)))
        self.assertGreater(text.count("\n"), 9)


# ── the result files ────────────────────────────────────────────────────────────────────────
class TestResultFiles(unittest.TestCase):

    def load(self, name: str) -> Json:
        """A result file. Absent, it is said so; and it may be absent only while no protocol claims
        it."""
        path = C.ROOT / R.RESULTS / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(path.read_text(encoding="utf-8"), R.dump(data), "not as written")
            return data
        protocol = C.ROOT / R.RESULTS / R.PROTOCOL_FILE
        claimed = protocol.is_file() and name in json.loads(
            protocol.read_text(encoding="utf-8"))["files"]
        self.assertFalse(claimed, f"{name} is claimed by the protocol and missing")
        self.skipTest(f"{name} does not exist yet")

    def test_development(self) -> None:
        data = self.load(R.DEVELOPMENT_FILE)
        self.assertIn("not evidence", data["status"])
        self.assertEqual(data["plans"], {k: json.loads(json.dumps(dataclasses.asdict(p)))
                                         for k, p in (("a", R.DEVELOPMENT_A), ("b", R.DEVELOPMENT_B),
                                                      ("c", R.DEVELOPMENT_C))})
        self.assertEqual(set(data["by factor"]), {"1", "19"})
        self.assertEqual(data["search"]["wedge"]["candidates"], 18_182)
        starts = 22 * len(R.DEVELOPMENT_A.train)
        self.assertEqual({n: {s: x["runs"] for s, x in by.items()}
                          for n, by in data["by arm"]["a"]["runs"].items()},
                         {n: {"100": starts, "500": starts} for n in data["by arm"]["a"]["runs"]})

    def test_validation(self) -> None:
        data = self.load(R.VALIDATION_FILE)
        self.assertEqual(len(data["sets"]["jam"]["runs"]), 340)
        self.assertEqual(set(data["sets"]), {"jam", "generated"})
        found = [data["all runs"][R.learner(c).name]["F1"] for c in (1, 19)]
        self.assertEqual(data["factor"], R.choose_factor(*(None if f == "None" else Fraction(f)
                                                           for f in found)))
        jam = {i.start.id: i for i in R.door_injections("jam", False)}
        for c in (1, 19):
            rows = [r for r in R.decoded(data["sets"]["jam"]) if r["arm"] == R.learner(c).name]
            self.assertEqual(R.f1(rows, jam), data["sets"]["jam"]["by factor"][R.learner(c).name])

    def test_the_protocol(self) -> None:
        data = self.load(R.PROTOCOL_FILE)
        self.assertFalse(data["stand-in"])
        self.assertEqual(data["factor"], self.load(R.VALIDATION_FILE)["factor"])
        self.assertEqual((data["runs"]["c"], len(data["starts"]["a"])), (700, 22))
        self.assertEqual([i.listed() for i in R.door_injections("wedge")], data["starts"]["a"])
        self.assertEqual([i.listed() for i in R.precondition_injections("wedge")],
                         data["starts"]["c"])
        self.assertEqual(data["modules"], R.module_hashes(R._here))

    def final(self, which: str) -> Tuple[Json, Json]:
        data, protocol = self.load(R.RAW[which]), self.load(R.PROTOCOL_FILE)
        self.assertEqual(data["raw"]["starts"], protocol["starts"][which])
        self.assertEqual(len(data["raw"]["runs"]), protocol["runs"][which])
        self.assertLess((C.ROOT / R.RESULTS / R.RAW[which]).stat().st_size, 12_000_000)
        return data, protocol

    def sampled(self, which: str) -> None:
        """Two small runs regenerated under the committed protocol."""
        data, protocol = self.final(which)
        place = R.Place(None)
        plan = R._plans_of(R.opened_protocol(place), place)[which]
        arms = {a.name: a for a in R.arms_of(protocol)}
        allow = R._token(plan.data, place)
        rows = [r for r in R.decoded(data["raw"]) if r["size"] <= 100
                and arms[r["arm"]].selection != L.LIKELIHOOD]
        for row in random.Random(C.seed_for(which, "t13:sample", 0)).sample(rows, 2):
            listed = (R.door_injections(plan.domain) if which == "a"
                      else R.model_injections(R._index(row["evidence"]), allow))
            i = next(i for i in listed if i.start.id == row["start"])
            number = int(row["evidence"].split()[-1])
            episodes = (D.stream(plan.data, plan.domain, number, row["size"], allow)
                        if which == "a" else D.generated_training(
                            R._index(row["evidence"]), number, row["size"], allow))
            again = R.one_run(i, S.Evidence(S.start_model(i.document), episodes),
                              row["evidence"], row["size"], arms[row["arm"]])
            if again["report"] is not None:
                again["report"] = {e: (c, m) for e, c, m in again["report"]}
            self.assertEqual(json.loads(json.dumps({k: v for k, v in again.items()
                                                    if k != "report"})),
                             {k: v for k, v in row.items() if k != "report"})
            self.assertEqual(again["report"], row["report"])

    def test_final_a(self) -> None:
        self.sampled("a")

    def test_final_b(self) -> None:
        self.sampled("b")

    def test_final_c(self) -> None:
        data, protocol = self.final("c")
        if "evaluation" in data:
            plan = R._plans_of(protocol, R.Place(None))["c"]
            self.assertEqual(json.loads(R.dump(R.evaluate_c(data["raw"], plan))),
                             data["evaluation"])

    def test_the_gate_is_the_facts(self) -> None:
        """Every gated clause of A and B, summed again from the stored facts."""
        for which in "ab":
            data = self.load(R.RAW[which])
            if "evaluation" not in data:
                self.skipTest(f"{R.RAW[which]} is not evaluated yet")
            raw, found = data["raw"], data["evaluation"]
            rows = [(raw["starts"][r[0]]["role"], raw["arms"][r[3]]["name"], r[2],
                     dict(zip(found["fact columns"], f))) for r, f in zip(raw["runs"],
                                                                          found["facts"])]
            single = {k for k, c in enumerate(found["fact classes"]) if len(c) == 1}
            for size in (100, 500):
                mine = [(role, f) for role, arm, n, f in rows if arm == found["learner"]
                        and n == size]
                null = [f for role, f in mine if role == E.NULL]
                self.assertEqual((found["gate"][f"9 at {size}"]["numerator"],
                                  found["gate"][f"9 at {size}"]["denominator"]),
                                 (sum(not f["family"] for f in null), len(null)))
            new = [f for role, arm, n, f in rows
                   if role == E.NEW and arm == found["learner"] and n == 100]
            alone = [f for f in new if f["class"] in single]
            for name, a, b in (
                    ("5a recall", sum(f["written back"] for f in alone), len(alone)),
                    ("5a precision", sum(f["written back"] for f in alone),
                     sum(f["elements added"] for f in alone)),
                    ("5b", sum(f["class member written"] and f["class reported"] for f in new
                               if f["class"] not in single), len(new) - len(alone)),
                    ("6", sum(f["family"] for f in new), len(new)),
                    ("7", sum(f["no worse than the start"] for f in new), len(new))):
                x = found["gate"][f"{name} at 100"]
                self.assertEqual((x["numerator"], x["denominator"]), (a, b), name)

    @unittest.skipUnless(FULL, "the full regeneration is behind MAAOS_T13_FULL=1")
    def test_every_file_regenerates(self) -> None:
        workers = "auto"
        with tempfile.TemporaryDirectory() as work:
            for steps, name in ((("development",), R.DEVELOPMENT_FILE),
                                (("validation",), R.VALIDATION_FILE),
                                (("protocol",), R.PROTOCOL_FILE),
                                (("final-a", "evaluate-a"), R.RAW["a"]),
                                (("final-b", "evaluate-b"), R.RAW["b"]),
                                (("final-c", "evaluate-c"), R.RAW["c"])):
                path = C.ROOT / R.RESULTS / name
                if not path.is_file():
                    continue
                for step in steps:
                    self.assertEqual(R.main([f"--{step}", "--out", work, "--workers", workers]), 0)
                self.assertEqual((pathlib.Path(work) / name).read_bytes(), path.read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
