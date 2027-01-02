"""`tests/t16a_rescore.py`, deliverable D8: what it says of hand-written transactions whose answers
stand here, worked out by hand, and what it refuses. No stored file of T14 or T15 is opened.

On the toy of T13 'Press(x)' has 8 unsigned atoms (lit and soft over x, i, j; x = i, x = j) and 24
effects (2 outcomes, 2 signs, 6 literals)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import traceback
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence
from unittest import mock

from pomdp.patch import AddEffect, apply, commit, open_lineage, PatchStamp
from pomdp.score import Evidence, Scorer, start_model
from shared.skill_ir import Deterministic, Predicate, PredicateName
from tests import t15_runs
from tests import t16a_inputs as I
from tests import t16a_rescore as R
from tests.test_t13_score import atom, one, toy, two

NA = "n/a"
LO: Any = [([], one("lo"))]
PRIORS = {"h": ("1", "1"), "p": ("1", "1")}
WEIGHT, WRONG = "does not, by weight", "does not, by contradicted records"
CHECK = I.LOGS + "d8_readiness.check.json"


def count(document: Any, records: Mapping[int, int], lines: Sequence[Any] = R.LINES) -> Any:
    """The document on the lines with their counts: its reading, and its trials by use."""
    face, d = R.Interface(document), R.Document(json.dumps(document))
    found = {n: face.record(lines[n]) for n in records}
    return d.read(found, records), d.by_use(found, records)


class TheArithmetic(unittest.TestCase):
    def test_a_repeated_impossible_record_counts_and_gives_no_trial(self) -> None:
        document = toy([([atom("soft", "x")], one("up")), ([], two("p", "up", "down"))],
                       [([], two("p", "lo", "hi"))], PRIORS, "h")
        # 5: lights, and 'lo' is a success. 6: what is soft did not light, so its 'lo' is no trial
        read, uses = count(document, {5: 2, 6: 7})
        self.assertEqual((read.contradicted, read.trials), (7, {"h": (0, 0), "p": (2, 0)}))
        self.assertEqual(uses["p"], {"Press/outcome[1]": [0, 0], "Press/obs:signal[0]": [2, 0]})

    def test_two_sites_with_opposite_orientation(self) -> None:
        document = toy([([atom("soft", "x")], two("p", "up", "down")),
                        ([], two("p", "down", "up"))], LO, PRIORS, "h")
        read, uses = count(document, {5: 4, 2: 3, 3: 2})
        self.assertEqual(read.trials["p"], (4 + 2, 3))
        self.assertEqual(uses["p"], {"Press/outcome[0]": [4, 0], "Press/outcome[1]": [2, 3]})

    def test_three_uses_in_ALL_and_in_POST(self) -> None:
        document = toy([([], two("p", "up", "down"))],
                       [([atom("lit", "x")], two("p", "hi", "lo")), ([], one("lo"))],
                       {"p": ("1", "1")}, "p")
        windows = [{0: 2, 1: 1, 2: 3}, {2: 1, 3: 5}, {1: 4, 3: 1}]
        every, (post, prefix) = R.summed(windows), R.split_at([10, 20, 30], windows, 10)
        self.assertEqual((every, post, prefix), (
            {0: 2, 1: 5, 2: 4, 3: 6}, {1: 4, 2: 1, 3: 6}, {0: 2, 1: 1, 2: 3}))
        for records, pooled, sites in (
                (every, (4 + 0 + 5, 6 + 4 + 2), ([4, 6], [0, 4], [5, 2])),
                (post, (1 + 0 + 4, 6 + 1 + 0), ([1, 6], [0, 1], [4, 0]))):
            read, uses = count(document, records)
            self.assertEqual(read, (0, {"p": pooled}))
            self.assertEqual(list(uses["p"].items()), list(zip((
                "Press/outcome[0]", "Press/obs:signal[0]", "hidden_prior:soft(i)"), sites)))

    def test_labels_that_give_one_state_and_a_use_without_a_trial(self) -> None:
        document = toy([([atom("soft", "x")], two("p", "up", "down")),
                        ([], two("p", "up", "down"))], LO, PRIORS, "h")
        lit = [["step", [["lit", ["i"]]], "Press(i)", [["lit", ["i"]]], ["lo"]]]
        read, uses = count(document, {0: 9}, lit)
        self.assertEqual(read, (0, {"h": (0, 0), "p": (0, 0)}))
        self.assertEqual(uses["p"], {"Press/outcome[0]": [0, 0], "Press/outcome[1]": [0, 0]})
        self.assertEqual(uses["h"], {"hidden_prior:soft(i)": [0, 0]})

    def test_the_weight(self) -> None:
        # Beta(1/2, 2): (1/2)(3/2) * 2 / ((5/2)(7/2)(9/2)) = (3/2) / (315/8) = 4/105
        found = R.weight(R.Read(3, {"p": (2, 1)}), {"p": (Fraction(1, 2), Fraction(2))}, 5)
        self.assertEqual(Fraction(*found), Fraction(4, 105) / 5)
        self.assertEqual(Fraction(*R.weight(R.Read(0, {}), {}, 8)), Fraction(1, 8))

    def test_the_order(self) -> None:
        for after, before, factor, due in (
                ((0, (100, 7)), (0, (1, 7)), 100, (0, "weight")),     # exactly the factor fails
                ((0, (101, 7)), (0, (1, 7)), 100, (1, "weight")),
                ((0, (99, 7)), (0, (1, 7)), 100, (-1, "weight")),
                ((1, (1, 10 ** 9)), (2, (1, 1)), 10000, (1, "contradicted records")),
                ((2, (10 ** 9, 1)), (1, (1, 1)), 19, (-1, "contradicted records"))):
            self.assertEqual(R.order(after, before, factor), due)
        refused: Any
        for refused in (0, -19, True, 19.0, "19", None):
            with self.subTest(refused), self.assertRaisesRegex(I.Refused, "not a positive"):
                R.order((0, (1, 1)), (1, (1, 1)), refused)

    def test_a_record_of_another_interface(self) -> None:
        face = R.Interface(R.documents()[0])
        for raw in (["initial", [["soft", ["k"]]]], ["initial", [["on", ["i"]]]],
                    ["step", [], "Press(k)", [], ["lo"]], ["step", [], "Pull(i)", [], ["lo"]],
                    ["step", [], "Press(i)", [["lit", []]], ["lo"]],
                    ["step", [], "Press(i)", [], ["mid"]], ["step", [], "Press(i)", [], []],
                    ["step", [], "Press(i)", [], ["lo", "lo"]]):
            with self.subTest(raw), self.assertRaisesRegex(I.Refused, "another interface"):
                face.record(raw)

    def test_the_price_is_that_of_the_delivered_scorer(self) -> None:
        entry = R.documents()[1]
        bench = R.H.Bench(entry)
        lineage, prices = bench.origin, []
        for step in (R.BREAK, R.split(R.LIT_J, Deterministic("down")), R.learned(0, "learned_1"),
                     lambda head: (AddEffect("Press", "down", True, Predicate(
                         PredicateName("lit"), ("x",))),)):
            operations = tuple(step(mock.Mock(lineage=lineage)))
            lineage = commit(lineage, apply(lineage, operations), PatchStamp("1", "a test"))
            start = start_model(entry)
            prices.append(R.Interface(entry).price(R.E.RecordModel(lineage.document())))
            self.assertEqual(prices[-1], Scorer(
                start, Evidence(start, ()), open_lineage(lineage.document())).cost)
        self.assertEqual(prices, [8, 64, 64, 64 * 24])


class ThePass(unittest.TestCase):
    """On the constructed set: the units 0, 1 and 2 under S0 and the unit 1 under S0-100."""
    files: Dict[str, Any]
    made: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.files = R.constructed_set()
        cls.made = cls.run_on(cls.files)

    @staticmethod
    def readiness(files: Dict[str, Any]) -> Any:
        """The readiness record, from a run whose files are those of the pass."""
        p = I.load()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            R.write_constructed(root, files)
            run = I.Run(p, "d8_readiness", root, I._inputs_of(
                p, I._pass(p, "d8_readiness"), root, True))
            return json.loads(I.canonical(R.readiness_of(run)))

    @staticmethod
    def run_on(files: Dict[str, Any], record: Any = lambda x: x) -> Any:
        """The body. `record` changes the readiness record, or gives None for none."""
        p = I.load()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            R.write_constructed_d8(root, files)
            found = record(json.loads((root / CHECK).read_bytes()))
            (root / CHECK).write_bytes(b"" if found is None else I.canonical(found))
            run = I.Run(p, "d8", root, I._inputs_of(p, I._pass(p, "d8"), root, True))
            return json.loads(I.canonical(R.d8_of(run)))

    def rows(self, level: str, unit: int, arm: str = "S0", made: Any = None) -> List[Any]:
        return [r for r in (made or self.made)["rows"][level]
                if (r["unit"], r["arm"]) == (unit, arm)]

    def cells(self, table: str, arm: str, made: Any = None) -> Dict[str, Any]:
        """The cells that are not zero, by row, and their denominator."""
        found = [c for c in (made or self.made)["tables"][table] if c["arm"] == arm]
        of, = {c["denominator"] for c in found}
        return {"of": of, **{c["row"]: c["value"] for c in found if c["value"]}}

    def test_the_shape_is_that_of_the_protocol(self) -> None:
        d, made = I.load()["deliverables"]["D8"], self.made
        keys = {x["per"]: x["key"] for x in d["rows"] if x["per"] != "population"}
        self.assertEqual(set(made["rows"]), set(keys))
        for per, key in keys.items():
            fields = {f["field"] for f in d["fields"] if f["per"] == per}
            for row in made["rows"][per]:
                self.assertEqual(set(row), fields | set(key), per)
            found = [tuple(r[k] for k in key) for r in made["rows"][per]]
            self.assertEqual((found, len(set(found))), (sorted(found), len(found)))
        self.assertEqual(list(made["tables"]), [t["id"] for t in d["tables"]])
        self.assertEqual({t for t, x in made["tables"].items() for c in x
                          if "denominator" not in c}, {"T8.4"})
        # 4 losses with 1, 2, 1 and 3 steps; at each step h and learned_1, and in the unit 2
        # learned_2 after the first step and on both sides of the others
        self.assertEqual([(c["check"], c["compared"], c["failed"]) for c in made["checks"]],
                         list(zip(d["checks"], (4, 7, 4, 4, 2 + 4 + 2 + 9, 0), [0] * 6)))
        self.assertEqual({x: made["coverage"][x] for x in ("original", "observed", "omissions")},
                         {"original": 4, "observed": 4, "omissions": []})
        self.assertEqual(set(made["coverage"]["usable"].values()), {4})

    def test_the_literals_are_those_of_the_writer(self) -> None:
        self.assertEqual(R.HISTORICAL, t15_runs.HISTORICAL)
        bodies = [x for r in self.files[R.MADE] for x in r.get("bodies", []) if type(x) is dict]
        self.assertEqual({(x["kind"], x["category"], x["status"]) for x in bodies},
                         {("change", "historical", None), ("status", None, "permanent")})

    def test_what_a_loss_needs_the_prefix_for(self) -> None:
        """Before: U of U + V light; after the split on x = j the a of them do so for certain. The
        ratio of the weights is C(U + V + 1, U) / 8 when all that light are of j."""
        row, = self.rows("unit-arm", 0)
        step, = self.rows("step", 0)
        crossing, = self.rows("crossing", 0)
        self.assertEqual([row[x] for x in (
            "i_and_k", "number_of_steps", "crossings", "selected_step", "more_than_one_crossing",
            "class_on_POST", "first_crossing_on_POST", "records_in_ALL_and_POST")],
            # 9 + 5; 10 + 15 + 1; 10 + 4; 6 + 1, of which the failed look at 30 is in POST
            [[20, 40], 1, [1], 1, False, WEIGHT, NA, [61, 21]])
        # ALL: U = 2, V = 30: 528 / 8 = 66 > 19. POST: U = 1, V = 10: 12 / 8
        self.assertEqual((step["order_on_ALL"], crossing["order_on_POST"]), (1, -1))
        uses = {r["parameter"]: r["trials_at_each_use_in_ALL_and_POST"]
                for r in self.rows("parameter", 0)}
        self.assertEqual(uses["learned_1"], {
            "before": {"Press/outcome[1]": {"ALL": [2, 30], "POST": [1, 10]}},
            "after": {"Press/outcome[2]": {"ALL": [0, 30], "POST": [0, 10]}}})
        self.assertEqual(uses["h"]["before"],
                         {"hidden_prior:soft(i)": {"ALL": [10, 19], "POST": [0, 10]}})

    def test_a_weight_of_exactly_100_times_the_other(self) -> None:
        # POST: 798! / 799! over 798! / 800! is 800, and the price is 8. ALL has one failure more
        row, crossing = self.rows("unit-arm", 1, "S0-100")[0], self.rows("crossing", 1, "S0-100")[0]
        self.assertEqual((crossing["order_on_POST"], crossing["condition_that_decided"]),
                         (0, "weight"))
        self.assertEqual(row["class_on_POST"], WEIGHT)
        self.assertEqual(self.rows("step", 1, "S0-100")[0]["order_on_ALL"], 1)

    def test_every_step_is_priced_from_the_entry_document(self) -> None:
        # the entry document itself writes an element more than the start
        self.assertEqual([r["price_before_and_after"] for r in self.rows("step", 1)],
                         [[1, 8], [8, 64]])
        # 31! 10! / (20! 21!) / 8 = 30.007 and 21! / (10! 11!) / 8 = 44089.5, on POST alone
        self.assertEqual([r["order_on_ALL"] for r in self.rows("step", 1)], [1, 1])
        row, = self.rows("unit-arm", 1)
        self.assertEqual((row["crossings"], row["class_on_POST"]), ([1], "qualifies on POST"))

    def test_two_crossings(self) -> None:
        row, = self.rows("unit-arm", 2)
        self.assertEqual([row[x] for x in (
            "crossings", "selected_step", "more_than_one_crossing", "class_on_POST",
            "first_crossing_on_POST")], [[1, 3], 3, True, WEIGHT, "qualifies on POST"])
        self.assertEqual([(r["step"], r["contradicted_before_and_after_on_POST"],
                           r["order_on_POST"], r["condition_that_decided"])
                          for r in self.rows("crossing", 2)],
                         [(1, [10, 0], 1, "contradicted records"), (3, [0, 0], -1, "weight")])
        self.assertEqual(self.cells("T8.3", "S0"), {
            "of": 1, f"first: qualifies on POST; last: {WEIGHT}": 1})
        new = [r["trials_at_each_use_in_ALL_and_POST"] for r in self.rows("parameter", 2)
               if (r["step"], r["parameter"]) == (1, "learned_2")]
        self.assertEqual(new, [{"before": NA, "after": {
            "Press/outcome[0]": {"ALL": [10, 10], "POST": [10, 10]}}}])

    def test_three_crossings(self) -> None:
        """The first two breaks are undone by a case that holds what is soft in j alone, which no
        document reaches; the third says that what may light never does."""
        soft_j = R.LiftedLiteral(Predicate(PredicateName("soft"), ("j",)))
        steps = [R.learned(0, "learned_2"), R.split(R.OF_I, Deterministic("up"), 0),
                 lambda head: (R.AddParameter("learned_3", R.NEW_PRIOR), *R.split(
                     R.OF_I, R.Bernoulli("learned_3", "up", "down"))(head)),
                 R.narrow(-2, soft_j),
                 lambda head: (R.SetDistribution(
                     R.PRESS, head.lineage.ids(R.PRESS)[-1], Deterministic("down")),)]
        # the last: 22 failures and no success at one parameter, 1/23, against 1: 23 > 19
        made = self.run_on(R.constructed_set({(0, "S0"): (20, 40, (
            (20, R.RECOVER, [[1, 20], [3, 1]]),
            (40, steps, [[3, 1], [5, 10], [6, 10], [8, 20], [9, 30]])))}))
        row, = self.rows("unit-arm", 0, made=made)
        self.assertEqual([row[x] for x in ("number_of_steps", "crossings", "selected_step")],
                         [5, [1, 3, 5], 5])
        self.assertEqual([r["step"] for r in self.rows("crossing", 0, made=made)], [1, 5])
        self.assertEqual([r["order_on_ALL"] for r in self.rows("step", 0, made=made)], [1] * 5)
        found = {(r["step"], r["parameter"]): r["trials_at_each_use_in_ALL_and_POST"]
                 for r in self.rows("parameter", 0, made=made)}
        self.assertEqual(list(found), [(n, x) for n in range(1, 6) for x in (
            "h", "learned_1", "learned_2", "learned_3")[:3 if n < 3 else 4]])
        # what lights with soft j, 30, and of i and of j what does not: 2, of which 1 in POST, and 20
        self.assertEqual(found[3, "learned_3"], {"before": NA, "after": {
            "Press/outcome[2]": {"ALL": [30, 2], "POST": [30, 1]}}})
        self.assertEqual(found[4, "learned_1"], {
            "before": {"Press/outcome[3]": {"ALL": [0, 20], "POST": [0, 20]}},
            "after": {"Press/outcome[3]": {"ALL": [0, 22], "POST": [0, 21]}}})
        self.assertEqual(found[5, "learned_1"]["after"], {})
        cells = {c["column"]: c["value"] for c in made["tables"]["T8.4"]}
        self.assertEqual(cells["learned_1, after"], "none")

    def test_the_factors_and_the_tables(self) -> None:
        self.assertEqual([tuple(r[x] for x in (
            "arm", "first_losses", "units_at_risk", "empty_factor"))
            for r in self.made["rows"]["factor"]], [
                ("S0", 3, 3, NA), ("S0-100", 1, 1, NA), ("S0-1000", 0, 2, "no first loss"),
                ("S0-10000", 0, 0, "no first loss")])
        self.assertEqual(self.cells("T8.1", "S0"),
                         {"of": 3, "qualifies on POST": 1, WEIGHT: 2, "sum": 3})
        self.assertEqual(self.cells("T8.1", "S0-1000"), {"of": 0})
        self.assertEqual([c["value"] for c in self.made["tables"]["T8.2"]],
                         [6, 6, 1, 1, 0, 0, 0, 0])
        cells = {c["column"]: c["value"] for c in self.made["tables"]["T8.4"]
                 if (c["unit"], c["arm"]) == (1, "S0")}
        self.assertEqual(len(cells), 2 + 2 * 2 * 2 * 2)
        self.assertEqual([cells[f"learned_1, before, Press/outcome[1], POST, {x}"]
                          for x in ("successes", "failures")], [20, 10])

    def test_no_first_loss_at_all(self) -> None:
        made = self.run_on(R.constructed_set({}))
        self.assertEqual(made["rows"]["unit-arm"], [])
        self.assertEqual([r["empty_factor"] for r in made["rows"]["factor"]], ["no first loss"] * 4)
        self.assertEqual(made["coverage"]["original"], 0)

    def test_the_true_document_selects_and_enters_no_score(self) -> None:
        files = copy.deepcopy(self.files)
        other = toy([([atom("soft", "x")], one("up")), ([], two("z", "down", "up"))], LO,
                    {"h": ("1", "1"), "z": ("7", "2")}, "h")
        files[R.PROTOCOL]["true"] = digest = R.sha256(R.canonical(other))
        files[R.TEXTS].append({"digest": digest, "text": other})
        self.assertEqual(self.run_on(files), self.made)

    # the readiness check
    def test_the_readiness_record(self) -> None:
        with mock.patch.object(R.E, "RecordModel", side_effect=AssertionError), \
                mock.patch.object(R.E, "compare_families", side_effect=AssertionError), \
                mock.patch.object(R, "order", side_effect=AssertionError):
            found = self.readiness(self.files)
        what, keys, failures = I.load()["records"]["check"]
        self.assertEqual((set(found), found[failures]), ({what, keys, failures}, []))
        # the documents and the lineages of the start, of the one at 20 and of the last, and the
        # true document: the lineage of an unchanged head is stored once
        self.assertEqual(found[keys][0], {
            "key": [0, "S0"], "links that hold": list(R.LINKS),
            "documents referred to and found": [7, 7], "records referred to and found": [4, 4],
            "number of change events": 1, "windows and looks agree in number and end": True,
            "gaps": [], "failure with its kind": None})
        self.assertEqual([x["number of change events"] for x in found[keys]], [1, 2, 1, 3])

    def failure(self, change: Any) -> Any:
        files = copy.deepcopy(self.files)
        change(files)
        found = self.readiness(files)
        _, keys, failures = I.load()["records"]["check"]
        told = {tuple(x["key"]): x["failure with its kind"] for x in found[keys]}
        self.assertEqual(found[failures], [{"key": list(k), "kind": x}
                                           for k, x in told.items() if x])
        with self.assertRaisesRegex(I.Refused, "the readiness check found failures"):
            self.run_on(files)
        return told

    def test_what_the_readiness_check_finds(self) -> None:
        def arm(files: Any) -> Any:
            return next(r for r in files[R.ARMS] if (r["unit"], r["arm"]) == (0, "S0"))

        def made(files: Any, sequence: int) -> Any:
            return next(r for r in files[R.MADE] if (r["unit"], r["arm"]) == (0, "S0")
                        and r["receipt"]["sequence"] == sequence)
        zero = "0" * 64
        for due, change in (
                (R.LINKS[1], lambda f: made(f, 3)["receipt"].update(root=zero)),
                (R.LINKS[1], lambda f: made(f, 4)["bodies"][0].update(entry="x")),
                (R.LINKS[1], lambda f: made(f, 2)["record"].update(version="x")),
                (R.LINKS[4], lambda f: arm(f)["looks"][1].update(sequence=2)),
                (R.LINKS[4], lambda f: arm(f)["looks"][1].update(failed="solve: no")),
                (R.AGREE, lambda f: arm(f)["looks"][0].update(end=11)),
                (R.AGREE, lambda f: arm(f)["evidence"][0].append([0, 1])),
                (R.AGREE, lambda f: arm(f)["evidence"][0].append([0, 2])),
                ("D8: a count that is not positive",
                 lambda f: arm(f)["evidence"][0].append([3, 0])),
                ("join missing", lambda f: arm(f)["evidence"].pop()),
                ("join missing", lambda f: arm(f)["evidence"][0].append([99, 1])),
                ("join missing", lambda f: f[R.MADE].remove(made(f, 3))),
                ("row twice", lambda f: f[R.MADE].append(made(f, 3))),
                ("row absent", lambda f: f[R.ARMS].remove(arm(f))),
                ("wrong type: looks[].end", lambda f: arm(f)["looks"][0].update(end="10")),
                ("field absent against the writer: looks[].stage",
                 lambda f: arm(f)["looks"][0].pop("stage"))):
            with self.subTest(due):
                self.assertEqual(self.failure(change), {
                    (0, "S0"): due, (1, "S0"): None, (1, "S0-100"): None, (2, "S0"): None})

        def text(files: Any) -> None:            # the true document, under its old digest
            next(r for r in files[R.TEXTS] if r["digest"] == files[R.PROTOCOL]["true"])[
                "text"]["domain"]["name"] = "toy 2"
        self.assertEqual(set(self.failure(text).values()), {R.LINKS[0]})

    def test_what_follows_the_looks_k_is_not_read(self) -> None:
        files = copy.deepcopy(self.files)
        arm = next(r for r in files[R.ARMS] if (r["unit"], r["arm"]) == (0, "S0"))
        arm["looks"][4], arm["evidence"][4] = "x", "x"
        last = next(r for r in files[R.MADE] if (r["unit"], r["arm"]) == (0, "S0")
                    and r["receipt"]["sequence"] == 5)
        last.update(record="x", bodies="x")
        self.assertEqual(self.run_on(files), self.made)

    def test_an_event_that_is_not_that_of_the_replay(self) -> None:
        """The digests of the chain are made again, so that the replay alone can tell."""
        for due, field, value in ((5, "head", "x"), (5, "entry", "x"), (5, "category", "T"),
                                  (5, "look", 7), (5, "names", [["x", 0, 0]]),
                                  (6, None, None)):
            def deployed(bodies: List[Any], of: Any = R.H.Event.to_json) -> Any:
                made = of(bodies)
                return {**made, field: value} if made["number"] == 4 and field else made
            head = R.H.Projection.document
            with self.subTest(field), mock.patch.object(R.H.Event, "to_json", deployed), \
                    mock.patch.object(R.H.Projection, "document", lambda x: {
                        **head(x), **({"more": 1} if field is None and len(x.members) == 3
                                      else {})}):
                files = R.constructed_set({(0, "S0"): R.COURSES[0, "S0"]})
            with self.subTest(field):
                self.assertEqual(self.failure_of(files), [R.LINKS[due]])

    def failure_of(self, files: Any) -> Any:
        _, keys, _ = I.load()["records"]["check"]
        return [x["failure with its kind"] for x in self.readiness(files)[keys]]

    def test_an_unexpected_exception_says_its_type_and_place_alone(self) -> None:
        with mock.patch.object(R.H, "Bench", side_effect=ValueError("a stored 320")):
            for kind in self.failure_of(self.files):
                self.assertRegex(kind, r"^ValueError at line \d+$")
        with mock.patch.object(R, "tables_of", side_effect=ValueError("a stored 320")), \
                self.assertRaisesRegex(I.Failed, r"^D8: ValueError at line \d+$") as caught:
            self.run_on(self.files)
        self.assertNotIn("a stored 320", "".join(traceback.format_exception(caught.exception)))

    # gaps
    def without(self, *fields: str) -> Any:
        files = copy.deepcopy(self.files)
        looks = [x for row in files[R.ARMS][1:] for x in row["looks"]]
        bodies = [x for row in files[R.MADE][1:] for x in row["bodies"] if type(x) is dict]
        places = {"stage": looks, "evidence": files[R.ARMS][1:], "looks": [files[R.PROTOCOL]],
                  "details": bodies, "labels": bodies}
        for field in fields:
            for x in places[field]:
                del x[field]
        return files

    def test_a_gap_that_the_readiness_record_names(self) -> None:
        files = self.without("stage")
        _, keys, failures = I.load()["records"]["check"]
        found = self.readiness(files)
        self.assertEqual(found[failures], [])
        self.assertEqual(found[keys][0]["gaps"], [
            {"field": "looks[].stage", "gap": "G2", "requirements": ["selected_step"]}])
        made, name = self.run_on(files), "indeterminate: G2, looks[].stage"
        self.assertEqual(self.cells("T8.1", "S0", made), {"of": 3, name: 3, "sum": 3})
        row, = self.rows("unit-arm", 2, made=made)
        self.assertEqual((row["class_on_POST"], row["selected_step"], row["i_and_k"]),
                         (name, None, [20, 80]))
        self.assertEqual(made["rows"]["step"], [])
        # what nobody compared is not a zero; an arm without a first loss has its zeros
        for table in ("T8.2", "T8.3"):
            self.assertEqual({(c["arm"], c["value"], c["denominator"])
                              for c in made["tables"][table]}, {
                ("S0", None, None), ("S0-100", None, None), ("S0-1000", 0, 0), ("S0-10000", 0, 0)})
        self.assertEqual({c["value"] for c in made["tables"]["T8.4"]}, {None})
        self.assertEqual((made["coverage"]["original"], made["coverage"]["observed"],
                          made["coverage"]["usable"]["selected_step"]), (4, 4, 0))

        with self.assertRaisesRegex(I.Refused, "a defined gap that the readiness record does not"):
            self.run_on(files, lambda x: {**x, keys: [{**e, "gaps": []} for e in x[keys]]})

    def test_a_gap_in_the_windows_leaves_the_step(self) -> None:
        made, name = self.run_on(self.without("evidence")), "indeterminate: G2, evidence[][]"
        row, = self.rows("unit-arm", 2, made=made)
        self.assertEqual([row[x] for x in (
            "selected_step", "class_on_POST", "first_crossing_on_POST",
            "records_in_ALL_and_POST")], [3, name, name, None])
        self.assertEqual({r["order_on_ALL"] for r in made["rows"]["step"]}, {None})
        self.assertEqual([(c["value"], c["denominator"]) for c in made["tables"]["T8.2"]], [
            (6, 6), (None, 6), (1, 1), (None, 1), (0, 0), (0, 0), (0, 0), (0, 0)])
        self.assertEqual([c["compared"] for c in made["checks"]], [4, 0, 0, 4, 0, 0])
        self.assertEqual({c["value"] for c in made["tables"]["T8.4"]}, {None})
        self.assertEqual(self.cells("T8.3", "S0", made), {
            "of": 1, f"first: {name}; last: {name}": 1})

        made = self.run_on(self.without("looks"))    # the schedule: for the amount alone
        row, = self.rows("unit-arm", 0, made=made)
        self.assertEqual((row["class_on_POST"], row["records_in_ALL_and_POST"]), (WEIGHT, None))

    def test_two_gaps_in_one_unit_arm(self) -> None:
        """The record lists both fields in the order of `stored_fields`, with every requirement that
        needs each. The class names the first of those that the comparison needs, and an omission
        the first of those that its own requirement needs."""
        windows = ["reconciliation_all", "comparison_post", "amount_coverage"]
        step, amount = ["selected_step"], ["amount_coverage"]
        stage, details, labels = "looks[].stage", "bodies[].details", "bodies[].labels"
        evidence = "evidence[][]"
        for fields, due, named, omitted in (
                (("evidence", "looks"), [("looks", amount), (evidence, windows)], evidence,
                 {"reconciliation_all": evidence, "comparison_post": evidence,
                  "amount_coverage": "looks"}),
                (("details", "stage"), [(stage, step), (details, step)], stage,
                 {"selected_step": stage}),
                (("details", "labels"), [(labels, step), (details, step)], labels,
                 {"selected_step": labels}),
                (("details", "evidence"), [(evidence, windows), (details, step)], evidence,
                 {"selected_step": details, **dict.fromkeys(windows, evidence)})):
            with self.subTest(fields):
                files = self.without(*fields)
                _, keys, failures = I.load()["records"]["check"]
                found = self.readiness(files)
                self.assertEqual(found[failures], [])
                self.assertEqual([x["gaps"] for x in found[keys]], [[
                    {"field": x, "gap": "G2", "requirements": needs} for x, needs in due]] * 4)
                made, name = self.run_on(files), f"indeterminate: G2, {named}"
                self.assertEqual({r["class_on_POST"] for r in made["rows"]["unit-arm"]}, {name})
                self.assertEqual(self.cells("T8.1", "S0", made), {"of": 3, name: 3, "sum": 3})
                self.assertEqual({o["requirement"]: o["field"] for o in
                                  made["coverage"]["omissions"] if o["key"] == [2, "S0"]}, omitted)
                row, = self.rows("unit-arm", 2, made=made)
                whole = "selected_step" not in omitted       # the step is still selected
                self.assertEqual(
                    [row[x] for x in ("selected_step", "first_crossing_on_POST",
                                      "records_in_ALL_and_POST")],
                    [3, name, None] if whole else [None] * 3)
                self.assertEqual(
                    {c["row"]: c["value"] for c in made["tables"]["T8.3"]
                     if c["arm"] == "S0" and c["value"]},
                    {f"first: {name}; last: {name}": 1} if whole else {})

    # what is refused
    def test_a_score_before_the_readiness_record_or_on_another_one(self) -> None:
        _, keys, _ = I.load()["records"]["check"]

        def first(**more: Any) -> Any:
            return lambda x: {**x, keys: [{**x[keys][0], **more}, *x[keys][1:]]}
        for reason, record in (
                ("missing, empty or unreadable", lambda x: None),
                ("a key outside its list", first(contradicted=3)),
                ("a key outside its list", first(key=[5, "S0"])),
                ("a key outside its list", lambda x: {**x, keys: x[keys][1:]}),
                ("not that of these files", first(**{"number of change events": 2}))):
            with self.subTest(reason), self.assertRaisesRegex(I.Refused, reason):
                self.run_on(self.files, record)

    def test_an_applied_step_that_does_not_qualify_on_ALL(self) -> None:
        # U = 1, V = 10 in all: 12 / 8
        course = (20, 40, ((20, R.RECOVER, [[1, 10], [3, 9]]), (40, [R.BREAK], [[3, 1], [4, 1]])))
        with self.assertRaisesRegex(I.Failed, "beats its predecessor on ALL$") as caught:
            self.run_on(R.constructed_set({**R.COURSES, (0, "S0"): course}))
        self.assertEqual([x["key"] for x in caught.exception.omissions], [[0, "S0", 1]])

    def test_a_flag_of_D1_that_the_documents_do_not_give(self) -> None:
        course = (20, 40, (*R.COURSES[0, "S0"][2][:3], (40, [], [[3, 1]])))
        with self.assertRaisesRegex(I.Failed, "a flag of D1") as caught:
            self.run_on(R.constructed_set({(0, "S0"): course}))
        self.assertEqual([x["key"] for x in caught.exception.omissions], [[0, "S0"]])

    def test_the_first_the_third_and_the_fourth_check_can_fail(self) -> None:
        checks = I.load()["deliverables"]["D8"]["checks"]
        split, walked, one_loss = R.split_at, R.walked, R.one_loss

        def without_i(ends: Any, windows: Any, i: int) -> Any:   # the window at i in neither part
            return split(ends, windows, i)[0], split(ends, windows, i - 1)[1]

        def twice(ends: Any, windows: Any, i: int) -> Any:       # and in both
            return split(ends, windows, i - 1)[0], split(ends, windows, i)[1]

        def absent(s: Any, key: Any, *more: Any) -> Any:
            rows, held = one_loss(s, key, *more)
            return ({**rows, "unit-arm": []} if key == (2, "S0") else rows), held

        def other(s: Any, key: Any, *more: Any) -> Any:
            rows, held = one_loss(s, key, *more)
            rows["unit-arm"][0]["i_and_k"] = [1, 2]
            return rows, held

        def moved(s: Any, *more: Any) -> Any:                    # an entry document of other bytes
            x = walked(s, *more)
            return x._replace(documents=[x.documents[0] + " ", *x.documents[1:]])

        def unlinked(s: Any, *more: Any) -> Any:
            return walked(s, *more)._replace(links=list(R.LINKS[:-1]))
        for n, name, fault in ((2, "split_at", without_i), (2, "split_at", twice),
                               (0, "one_loss", absent), (0, "one_loss", other),
                               (3, "walked", moved), (3, "walked", unlinked)):
            with self.subTest(fault.__name__), mock.patch.object(R, name, fault), \
                    self.assertRaises(I.Failed) as caught:
                self.run_on(self.files)
            self.assertEqual({x["check"] for x in caught.exception.omissions}, {checks[n]},
                             str(caught.exception))

    def test_trials_by_use_that_do_not_sum_to_the_pooled_ones(self) -> None:
        sites = R.Document._sites
        with mock.patch.object(R.Document, "_sites", lambda d, r: [
                (p, use, not success) for p, use, success in sites(d, r)]), \
                self.assertRaisesRegex(I.Failed, "sum to its pooled trials$"):
            self.run_on(self.files)

    def test_the_commands(self) -> None:
        def limit() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (4000000 * 1024, 4000000 * 1024))
        for key in ("d8_readiness", "d8"):
            with tempfile.TemporaryDirectory(dir="/var/tmp") as folder:      # /tmp is refused
                done = subprocess.run(
                    [sys.executable, "-B", "-m", "tests.t16a_rescore", key, "--scratch", folder,
                     "--constructed"], cwd=I.ROOT, capture_output=True, text=True,
                    preexec_fn=limit, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
                self.assertEqual((done.returncode, done.stderr), (0, ""))
                I.finished(I.load(), key, Path(folder), constructed=True)
                if key == "d8":
                    self.assertEqual(I.opened(Path(folder) / I.HOLDS["D8"])["body"], self.made)



class TheCommittedResult(unittest.TestCase):
    """The result of D8 as it was committed: its bytes, its coverage and its checks."""

    def test_the_rescoring(self) -> None:
        raw = (I.ROOT / I.HOLDS["D8"]).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "f20ef9da0bf82b9a8d9f0db335dc2c0d2f52817f71bec7188b424b80709c69fe")
        body = json.loads(raw)["body"]
        whole = body["coverage"]
        self.assertEqual((whole["original"], whole["observed"], whole["omissions"]), (208, 208, []))
        self.assertEqual(set(whole["usable"].values()), {208})
        self.assertEqual([c["failed"] for c in body["checks"]], [0] * 6)
        self.assertEqual({r["order_on_ALL"] for r in body["rows"]["step"]}, {1})


if __name__ == "__main__":
    unittest.main()
