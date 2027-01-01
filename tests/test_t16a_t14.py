"""`tests/t16a_t14.py`, deliverables D2 and D3: what it says of hand-written patches, histories and
runs whose answers stand here, worked out by hand, and what it refuses. No stored file of T14 or T15
is opened."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

from pomdp.generation import canonical_key
from tests import t16a_inputs as I
from tests import t16a_t14 as T
from tests.t12_corpus import base_document

NA = "n/a"
FIELDS = ("first_status", "end_status", "first_acquisition", "number_of_losses", "number_of_gains",
          "returned_after_a_loss", "further_edits")
GOTO = ("R1:Goto/outcome:agent=A", "R1:Goto/outcome:at(B,handle_left)", "R1:Goto/outcome:agent=B",
        "R1:Goto/outcome:at(A,handle_right)")
ENTER = "R3:Enter:arrived:+:at(agent,goal)"
#: Two starts: the model with a missing test, and the true one.
WRONG, RIGHT = T.start_of(GOTO[0]), canonical_key(base_document("wedge"))
REPAIR = T.REPAIRS[0]
CASE = f"{T.OPEN}#1"


def split(value: Any, case: str = CASE, test: Any = None) -> Dict[str, Any]:
    return {"op": "split_case", "node": T.OPEN, "case": case, "distribution": value,
            "atom": test or {"equals": ["agent", "A"]}}


def add(name: str) -> Dict[str, Any]:
    return {"op": "add_parameter", "name": name, "prior": {"beta": ["1", "1"]}, "at": None,
            "note": ""}


def steps_of(start: str, *patches: Any) -> List[Dict[str, Any]]:
    return T.history(start, [canonical_key(x) for x in patches])


class ARun(unittest.TestCase):
    def says(self, start: str, patches: Sequence[Any], *answers: Any) -> None:
        """`answers`: in the order of FIELDS."""
        fields = T.run_fields(steps_of(start, *patches))
        self.assertEqual([fields[x] for x in FIELDS], list(answers))

    def test_the_four_combinations_of_first_and_end_status(self) -> None:
        self.says(WRONG, [REPAIR, T.TIE, T.BREAK], True, False, 1, 1, 1, False, 2)
        self.says(WRONG, [REPAIR], True, True, 1, 0, 1, NA, 0)
        self.says(WRONG, [T.BREAK, REPAIR + T.BACK], False, True, 2, 0, 1, NA, 0)
        self.says(WRONG, [T.BREAK], False, False, NA, 0, 0, NA, NA)

    def test_no_applied_patch(self) -> None:
        self.says(WRONG, [], NA, False, NA, 0, 0, NA, NA)
        self.says(RIGHT, [], NA, True, 0, 0, 0, NA, 0)

    def test_gain_loss_and_return(self) -> None:
        self.says(WRONG, [REPAIR, T.BREAK, T.BACK], True, True, 1, 1, 2, True, 2)
        self.says(WRONG, [REPAIR, T.BREAK, T.BACK, T.BREAK], True, False, 1, 2, 2, True, 3)
        # a loss with the first patch, from an equivalent start
        self.says(RIGHT, [T.BREAK, T.BACK], False, True, 0, 1, 1, True, 2)

    def test_the_breaking_patch_starts_the_final_stretch(self) -> None:
        steps = steps_of(WRONG, REPAIR, T.BREAK, T.BACK, T.TIE, [add("unused")])
        self.assertEqual([x["status"] for x in steps], [False, True, False, True, False, False])
        self.assertEqual([x["change"] for x in steps], [None, "gain", "loss", "gain", "loss", None])
        patch = T.breaking_of(steps)
        assert patch is not None
        self.assertEqual((patch["step"], patch["earlier crossings"], patch["operations"]),
                         (4, [2], T.TIE))
        for patches in ([], [REPAIR], [T.BREAK], [T.BREAK, REPAIR + T.BACK]):
            self.assertIsNone(T.breaking_of(steps_of(WRONG, *patches)))

    def test_a_group_stays_whole_and_keeps_repetitions(self) -> None:
        patch = [add("p"), *T.BREAK, *T.BACK]
        last = steps_of(RIGHT, patch)[1]
        self.assertEqual(last["group"], ["add_parameter", "set_distribution", "set_distribution"])
        self.assertEqual(last["operations"], patch)

    def test_a_case_that_an_earlier_patch_made(self) -> None:
        # '@0.0' is the case that operation 0 of patch 0 made
        steps = steps_of(RIGHT, [split(T.bernoulli("pull_success"))],
                         [T.distribution("@0.0", T.certain("opened"))])
        self.assertEqual([x["status"] for x in steps], [True, True, False])
        self.assertEqual(steps[2]["operations"][0]["case"], "@0.0")
        self.assertEqual(steps[2]["derived kinds"], ["one_label_conversion"])

    def test_derived_kinds(self) -> None:
        both = ["parameter_tying", "tying_at_no_cost"]
        last = "parameter_tying"
        for name, patches, kinds in (
                ("a bernoulli made certain", [T.BREAK], ["one_label_conversion"]),
                ("another certain label", [[T.distribution(f"{T.OPEN}#0", T.certain("stuck"))]],
                 []),
                ("the bernoulli comes from the same patch",
                 [[T.distribution(f"{T.OPEN}#0", T.bernoulli("pull_success")),
                   T.distribution(f"{T.OPEN}#0", T.certain("stuck"))]],
                 ["one_label_conversion", *both]),
                ("named by another case", [T.TIE[1:]], both),
                ("named by the hidden prior", [[T.distribution(CASE, T.bernoulli("jam_prior"))]],
                 both),
                ("named by the case itself alone", [T.BACK], []),
                ("a new dependency", [[split(T.bernoulli("shake_success"))]], [last]),
                ("added by the patch", [[add("p"), split(T.bernoulli("p")),
                                         T.distribution(CASE, T.bernoulli("p"))]], []),
                ("a dependency of the start, not of the document before",
                 [[{"op": "remove_case", "node": T.OPEN, "case": f"{T.OPEN}#0", "drop_keys": []}],
                  [{"op": "add_case", "node": T.OPEN, "atoms": [T.atom("jammed", "door")],
                    "distribution": T.bernoulli("shake_success"), "at": 0}]], both)):
            with self.subTest(name):
                self.assertEqual(steps_of(RIGHT, *patches)[-1]["derived kinds"], kinds)

    def test_the_identity_under_both_conventions(self) -> None:
        # five runs: two first-equivalent, of which one is lost; one gained; two without a patch,
        # of which one starts equivalent
        runs = [T.run_fields(steps_of(start, *patches)) for start, patches in (
            (WRONG, [REPAIR]), (WRONG, [REPAIR, T.BREAK]), (WRONG, [T.BREAK, REPAIR + T.BACK]),
            (RIGHT, []), (WRONG, []))]
        row = T.arm_row(I.load(), "S", runs)
        names = ("first-equivalent", "endpoint losses", "endpoint gains",
                 "equivalent runs with no applied patch", "end-equivalent", "holds")
        self.assertEqual({k: [x[n] for n in names] for k, x in row["identity"].items()}, {
            "after the first applied patch": [2, 1, 1, 1, 3, True],
            "first model = start": [3, 1, 1, 0, 3, True]})


def told(status: str, patch: Any = None) -> List[Dict[str, Any]]:
    """A history by hand: a status a step, + or -; `patch` is the last one that lost the model."""
    steps: List[Dict[str, Any]] = []
    for n, x in enumerate(status):
        now, was = x == "+", status[max(n - 1, 0)] == "+"
        steps.append({"status": now, "change": None if now == was else "gain" if now else "loss",
                      "operations": [], "group": [], "derived kinds": []})
    if patch is not None:
        n = max(n for n, x in enumerate(steps) if x["change"] == "loss")
        steps[n].update({"operations": patch, "group": [x["op"] for x in patch]})
    return steps


EFFECT = T.REPAIRS[5]
SPLIT = [split(T.bernoulli("pull_success"))]


class TheSelection(unittest.TestCase):
    protocol: Dict[str, Any] = I.load()

    def of(self, runs: Dict[Any, Any], rest: Optional[str] = "-") -> Dict[str, Any]:
        """Over all 200 keys: those of `runs`, and the others with the history `rest`."""
        two = self.protocol["populations"]["D2"]
        other = None if rest is None else told(rest)
        return T.selection(self.protocol, {(i, s): runs.get((i, s), other)
                                           for i in two["injections"] for s in two["streams"]})

    def chose(self, runs: Dict[Any, Any]) -> List[Any]:
        found = self.of(runs)
        return [found[x] for x in ("which_case", "chosen_kind", "selected_run")]

    def refuses(self, runs: Dict[Any, Any], reason: str) -> List[Any]:
        with self.assertRaisesRegex(I.Failed, reason) as caught:
            self.of(runs)
        return caught.exception.omissions

    def test_step_1_takes_the_first_by_injection_and_stream(self) -> None:
        lost = told("-+-", T.BREAK)
        found = self.of({(GOTO[2], 0): lost, (GOTO[1], 10): lost, (GOTO[1], 2): lost,
                         (ENTER, 0): lost, (GOTO[0], 3): told("-+-", SPLIT)})
        self.assertEqual(found["which_case"], "described case found")
        self.assertEqual(found["matches_of_step_1"], [[GOTO[1], 2], [GOTO[1], 10], [GOTO[2], 0]])
        self.assertEqual((found["selected_run"], found["population"]), ([GOTO[1], 2], 5))
        self.assertEqual((found["frequency_of_kinds"], found["chosen_kind"]), (NA, NA))

    def test_step_1_asks_for_a_certain_label_on_the_node(self) -> None:
        other = {**T.BREAK[0], "node": "ClearJam/outcome"}
        case = {"op": "add_case", "node": T.OPEN, "atoms": [], "at": 0}
        for patch, matches in (
                ([split(T.certain("stuck"))], True), (SPLIT, False), ([other], False),
                ([{**case, "distribution": T.certain("wedge")}], True),
                ([add("p"), *T.BREAK], True), (T.TIE, False),
                ([other, *SPLIT], False)):       # no single operation has both
            with self.subTest(patch):
                case_ = self.of({(GOTO[3], 1): told("-+-", patch)})["which_case"]
                self.assertEqual(case_ == "described case found", matches)

    def test_two_crossings(self) -> None:
        found = self.of({(GOTO[0], 0): told("-+-+--", T.BREAK)})
        patch = found["breaking"][GOTO[0], 0]
        self.assertEqual((patch["step"], patch["earlier crossings"]), (4, [2]))

    def test_the_fallback_between_equally_frequent_kinds(self) -> None:
        # split_case in two runs, add_effect in two, add_parameter in three; a kind that a patch
        # repeats counts once. split_case comes first in the closed list
        runs = {(ENTER, 2): told("-+-", [*SPLIT, *SPLIT, add("p")]),
                (GOTO[2], 9): told("-+-", [add("p"), *EFFECT]),
                (ENTER, 10): told("-+-", [add("p"), *SPLIT]), (ENTER, 3): told("-+-", EFFECT)}
        self.assertEqual(self.chose(runs),
                         ["no exact match, fallback used", "split_case", [ENTER, 2]])
        counts = self.of(runs)["frequency_of_kinds"]
        self.assertEqual(list(counts), self.protocol["operation_kinds"]["closed_list"])
        self.assertEqual({k: (x["runs"], x["competes"]) for k, x in counts.items() if x["runs"]}, {
            "split_case": (2, True), "add_effect": (2, True), "add_parameter": (3, False)})
        # one more run with add_effect: the most frequent, and its first run is another
        runs[ENTER, 4] = told("-+-", EFFECT)
        self.assertEqual(self.chose(runs)[1:], ["add_effect", [GOTO[2], 9]])

    def test_an_empty_population(self) -> None:
        found = self.of({(GOTO[0], 0): told("-+-+")})
        self.assertEqual([found[x] for x in ("which_case", "population", "chosen_kind",
                                             "selected_run")], ["no case", 0, NA, NA])
        self.assertEqual({x["runs"] for x in found["frequency_of_kinds"].values()}, {0})

    def test_missing_histories(self) -> None:
        self.assertEqual(self.of({}, None), {"which_case": "defined gap", "selected_run": NA})
        lost = {(GOTO[1], 5): told("-+-", T.BREAK)}
        for key in ((GOTO[1], 6), (GOTO[2], 0), (ENTER, 0)):     # none can come before the match
            self.assertEqual(self.chose({**lost, key: None})[2], [GOTO[1], 5])
        reason = "no selection: a run without its history"
        self.assertEqual(self.refuses({**lost, (GOTO[1], 4): None}, reason),
                         [{"key": [GOTO[1], 4]}])
        # without a match, and with an empty population, every missing history could
        self.refuses({(GOTO[1], 5): told("-+-", SPLIT), (ENTER, 19): None}, reason)
        self.refuses({(ENTER, 19): None}, reason)

    def test_a_breaking_patch_without_a_competing_kind(self) -> None:
        gone = {"op": "remove_parameter", "name": "q", "drop_keys": []}
        runs = {(GOTO[0], 0): told("-+-", T.BREAK), (ENTER, 7): told("-+-", [add("p"), gone])}
        self.assertEqual(self.refuses(runs, "no competing kind"), [{       # also with a match
            "key": [ENTER, 7], "step": 2, "operations": [add("p"), gone],
            "statuses": [False, True, False]}])

    def test_a_reduced_population(self) -> None:
        with self.assertRaisesRegex(I.Refused, "reduced population"):
            T.selection(self.protocol, {(GOTO[0], 0): told("-+-", T.BREAK)})

    def test_the_tables_of_a_fallback(self) -> None:
        found = self.of({(ENTER, 2): told("-+-", SPLIT), (ENTER, 3): told("-+-", EFFECT)})
        whole = {"original": 200, "observed": 200, "usable": {}, "omissions": []}
        cells = {(c.get("injection"), c["row"], c["column"]): c["value"]
                 for c in T.tables_d3(self.protocol, found, [], whole)["T3.1"]}
        self.assertEqual({k: v for k, v in cells.items() if v}, {
            (None, "step 2, fallback", "runs"): 2, (None, "step 2, fallback", "chosen"): 1,
            (ENTER, "stream 2, patch 2", "runs"): 1, (ENTER, "stream 2, patch 2", "competes"): 1,
            (ENTER, "stream 2, patch 2", "chosen"): 1, (ENTER, "stream 3, patch 2", "runs"): 1,
            (ENTER, "stream 3, patch 2", "competes"): 1,
            (None, "kind: split_case", "runs"): 1, (None, "kind: split_case", "chosen"): 1,
            (None, "kind: add_effect", "runs"): 1,
            **{(None, f"kind: {k}", "competes"): 1
               for k in self.protocol["operation_kinds"]["closed_list"]
               if k not in ("add_parameter", "remove_parameter")}})


@functools.lru_cache(maxsize=1)
def constructed() -> Dict[str, Any]:
    return T.constructed_set()


def run_on(key: str, files: Dict[str, Any], change: Any = None) -> Any:
    """The body of a pass on these files; `change` is done to the folder before it starts."""
    p = I.load()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        (T.write_constructed if key == "d2" else T.write_constructed_d3)(root, files)
        if change:
            change(root)
        run = I.Run(p, key, root, I._inputs_of(p, I._pass(p, key), root, True))
        made = T.WORKS[key].compute(run)
        assert run.used == set(run.files)
    return json.loads(I.canonical(made))


class APass(unittest.TestCase):
    key: str
    made: Dict[str, Any]

    def shape(self, name: str, levels: Sequence[str]) -> None:
        d, made = I.load()["deliverables"][name], self.made
        self.assertEqual(set(made), {"rows", "tables", "coverage", "checks"})
        self.assertEqual(set(made["rows"]), set(levels))
        keys = {x["per"]: x["key"] for x in d["rows"]}
        for level in levels:
            fields = {f["field"] for f in d["fields"] if f["per"] == level
                      and not f["type"].startswith("cells of")}
            self.assertTrue(made["rows"][level])
            for row in made["rows"][level]:
                self.assertEqual(set(row), fields | set(keys[level]))
        self.assertEqual(set(made["tables"]), {t["id"] for t in d["tables"]})
        for t in d["tables"]:
            for c in made["tables"][t["id"]]:
                self.assertLessEqual({"column", "value"}, set(c))
                self.assertIn(c.get("over", t["over"][0]), t["over"])
        self.assertEqual([c["check"] for c in made["checks"]], d["checks"])

    def cells(self, table: str, column: str, arm: str = "S", over: int = 0, prefix: str = "",
              ) -> Dict[str, int]:
        """The cells of a column that are not zero, by row, and their denominator."""
        names = {t["id"]: t["over"] for d in ("D2", "D3")
                 for t in I.load()["deliverables"][d]["tables"]}[table]
        found = [c for c in self.made["tables"][table] if c.get("arm") == arm
                 and c["column"] == column and c.get("over") == names[over]
                 and c["row"].startswith(prefix)]
        self.assertEqual(len({c["denominator"] for c in found}), 1)
        self.assertEqual(len({c["row"] for c in found}), len(found))
        return {"of": found[0]["denominator"],
                **{c["row"][len(prefix):]: c["value"] for c in found if c["value"]}}

    def stops(self, files: Dict[str, Any], reason: str, change: Any = None) -> List[Any]:
        with self.assertRaisesRegex(I.Refused, reason) as caught:
            run_on(self.key, files, change)
        return getattr(caught.exception, "omissions", [])

    def command(self, *inputs: str) -> None:
        def limit() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (4000000 * 1024, 4000000 * 1024))
        with tempfile.TemporaryDirectory(dir="/var/tmp") as folder:      # /tmp is refused
            done = subprocess.run(
                [sys.executable, "-B", "-m", "tests.t16a_t14", self.key, "--scratch", folder,
                 "--constructed"], cwd=I.ROOT, capture_output=True, text=True, preexec_fn=limit,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            result = I.opened(Path(folder) / I.HOLDS[self.key.upper()])
            I.finished(I.load(), self.key, Path(folder), constructed=True)
        self.assertEqual(result["body"], self.made)
        self.assertEqual([Path(x["path"]).name for x in result["header"]["inputs"]], list(inputs))


#: The run of arm S at the last injection and stream, a 'kept'.
LAST = 4 * 199


class D2(APass):
    """On the constructed set. Arm S, in the order of its keys: 18 runs without a patch, 4 'twice',
    26 'lost', 34 never, 5 'gained', 3 'returned', 110 'kept'."""
    key = "d2"

    @classmethod
    def setUpClass(cls) -> None:
        cls.made = run_on("d2", constructed())

    def test_the_shape_is_that_of_the_protocol(self) -> None:
        self.shape("D2", ("run", "patch", "arm"))
        two = I.load()["populations"]["D2"]
        rows = self.made["rows"]["run"]
        self.assertEqual([(r["injection"], r["stream"], r["arm"]) for r in rows],
                         [(i, s, a) for i in two["injections"] for s in range(20)
                          for a in ("S", "LS", "H")])
        # patches: S 236, LS 30 + 3 * 13 + 150, H 118
        self.assertEqual([(c["compared"], c["failed"]) for c in self.made["checks"]],
                         [(600, 0), (573, 0), (600, 0), (3, 0), (3, 0), (573, 0)])
        self.assertEqual(len(self.made["rows"]["patch"]), 573)
        self.assertEqual(sum(r["digests_checked"] for r in rows), 573)

    def test_a_run_and_its_patches(self) -> None:
        key = {"injection": GOTO[0], "stream": 18, "arm": "S"}              # 'twice'
        row, *_ = [r for r in self.made["rows"]["run"] if {k: r[k] for k in key} == key]
        self.assertEqual(row["applied_patches"], [REPAIR, T.BREAK, T.BACK, T.TIE])
        self.assertEqual([row[x] for x in FIELDS], [True, False, 1, 2, 2, True, 3])
        self.assertEqual((row["status_after_every_patch"], row["incomplete"], row["end_reason"]),
                         ([True, False, True, False], NA, "nothing better"))
        found = [(r["step"], r["kinds_at_every_gain_and_loss"],
                  r["derived_kinds_at_every_gain_and_loss"])
                 for r in self.made["rows"]["patch"] if {k: r[k] for k in key} == key]
        self.assertEqual(found, [
            (1, {"change": "gain", "group": ["narrow_case"]}, []),
            (2, {"change": "loss", "group": ["set_distribution"]}, ["one_label_conversion"]),
            (3, {"change": "gain", "group": ["set_distribution"]}, []),
            (4, {"change": "loss", "group": ["set_distribution", "set_distribution", "remove_parameter"]},
             ["parameter_tying", "tying_at_no_cost"])])
        # a patch without a gain or a loss: the first of 'never', at key 48
        row, *_ = [r for r in self.made["rows"]["patch"]
                   if (r["injection"], r["stream"], r["arm"]) == (GOTO[2], 8, "S")]
        self.assertEqual((row["kinds_at_every_gain_and_loss"],
                          row["derived_kinds_at_every_gain_and_loss"]), (NA, NA))

    def test_panel_a(self) -> None:
        end, other = "equivalent at the end", "not equivalent at the end"
        for table, rows in (
                ("T2.1", ({"equivalent": 113, "not equivalent": 5},
                          {"equivalent": 30, "not equivalent": 34, "no applied patch": 18},
                          {"equivalent": 143, "not equivalent": 39, "no applied patch": 18})),
                ("T2.2", ({"equivalent": 113, "not equivalent": 5},
                          {"equivalent": 30, "not equivalent": 52},
                          {"equivalent": 143, "not equivalent": 57}))):
            for column, answer in zip((end, other, "sum"), rows, strict=True):
                self.assertEqual(self.cells(table, column), {"of": 200, **answer})
        by = {(c["injection"], c["column"]): c["value"] for c in self.made["tables"]["T2.3"]
              if c["arm"] == "S"}
        columns = ("first-equivalent", "end-equivalent", "endpoint losses", "endpoint gains",
                   "no applied patch")
        # the fifth injection: 2 never, 5 gained, 3 returned, 10 kept
        for injection, answer in ((GOTO[0], [2, 0, 2, 0, 18]), (GOTO[1], [20, 0, 20, 0, 0]),
                                  ("R3:Goto:arrived:+:at(agent,place)", [13, 18, 0, 5, 0])):
            self.assertEqual([by[injection, c] for c in columns], answer)

    def test_a_difference_from_g_is_a_result(self) -> None:
        self.assertEqual({c: self.cells("T2.4", c) for c in ("computed", "figure of [G]", "equal")
                          }, {
            "computed": {"of": 200, "first-equivalent": 143, "end-equivalent": 118,
                         "endpoint losses": 30, "endpoint gains": 5},
            "figure of [G]": {"of": 200, "first-equivalent": 187, "end-equivalent": 118,
                              "endpoint losses": 69},
            "equal": {"of": 200, "end-equivalent": 1}})
        row = self.made["rows"]["arm"][0]["reconciliation"]
        self.assertEqual([x["quantity"] for x in row], [
            "verified count: end-equivalent", "[G]: first-equivalent", "[G]: end-equivalent",
            "[G]: endpoint losses", "[G]: endpoint gains"])

    def test_panel_b(self) -> None:
        for name, answer in (
                ("step of first acquisition", {"1": 143, "3": 5, NA: 52}),
                ("number of losses", {"0": 167, "1": 29, "2": 4}),
                ("number of gains", {"0": 52, "1": 141, "2": 7}),
                ("returned after a loss", {"yes": 7, "no": 26, NA: 167}),
                ("equivalent at the end", {"yes": 118, "no": 82}),
                ("applied patches", {"0": 18, "1": 144, "2": 26, "3": 8, "4": 4}),
                ("further edits", {"0": 115, "1": 26, "2": 3, "3": 4, NA: 52})):
            with self.subTest(name):
                self.assertEqual(self.cells("T2.5", "runs", prefix=f"{name}: "),
                                 {"of": 200, **answer})
        self.assertEqual(self.cells("T2.5", "runs", over=1, prefix="equivalent at the end: "),
                         {"of": 148, "yes": 118, "no": 30})

    def test_the_operations_at_gains_and_losses(self) -> None:
        # gains: 30 repairs by narrow_case, 113 by add_effect, 12 returns; losses: 33 with one
        # label made certain, 4 with a tie, whose patch has set_distribution twice and counts once
        pair = "group: set_distribution + set_distribution + remove_parameter"
        for over, column, answer in (
                (0, "gains", {"of": 155, "group: narrow_case": 30, "group: add_effect": 113,
                              "group: set_distribution": 12, "kind: narrow_case": 30,
                              "kind: add_effect": 113, "kind: set_distribution": 12}),
                (1, "losses", {"of": 37, "group: set_distribution": 33, pair: 4,
                               "kind: set_distribution": 37, "kind: remove_parameter": 4,
                               "derived kind: one_label_conversion": 33,
                               "derived kind: parameter_tying": 4,
                               "derived kind: tying_at_no_cost": 4}),
                (2, "endpoint losses, by the breaking patch", {
                    "of": 30, "group: set_distribution": 26, pair: 4, "kind: set_distribution": 30,
                    "kind: remove_parameter": 4, "derived kind: one_label_conversion": 26,
                    "derived kind: parameter_tying": 4, "derived kind: tying_at_no_cost": 4})):
            self.assertEqual(self.cells("T2.6", column, over=over), answer)

    def test_ends_proposers_limits_and_coverage(self) -> None:
        self.assertEqual(self.cells("T2.7", "runs", "LS"),
                         {"of": 200, "end: incomplete": 7, "end: nothing better": 193})
        self.assertEqual(self.cells("T2.7", "applied patches", over=1),
                         {"of": 236, "proposers: statistical": 236})
        self.assertEqual([(c["arm"], c["row"], c["value"]) for c in self.made["tables"]["T2.7"]
                          if c["column"] == "the limits of the arm"], [
            ("S", "at most: patches", 12), ("S", "at most: rounds", 0),
            ("LS", "at most: patches", 3), ("LS", "at most: rounds", 3),
            ("H", "at most: patches", 12), ("H", "at most: rounds", 3)])
        # an incomplete run counts as it stands, and is flagged
        row = next(r for r in self.made["rows"]["run"] if r["incomplete"] != NA)
        self.assertEqual((row["arm"], row["incomplete"], row["end_status"], row["first_status"],
                          row["proposers_of_each_patch"]), ("LS", "no answer", False, NA, NA))
        cells = {c["column"]: c["value"] for c in self.made["tables"]["T2.8"]}
        self.assertEqual([cells[x] for x in ("original", "observed", "usable: panel_a",
                                             "omissions: wrong type")], [600, 600, 600, 0])

    def changed(self, number: int, **fields: Any) -> Dict[str, Any]:
        """The files with other values in one run of `raw.runs`. Rows 0 to 199 are the stage of
        the population, with S, LS, H and L in each."""
        files = {**constructed(), I.WEDGE: copy.deepcopy(constructed()[I.WEDGE])}
        raw = files[I.WEDGE]["raw"]
        for name, value in fields.items():
            raw["runs"][number][raw["run columns"].index(name)] = value
        return files

    def test_a_rebuilt_digest_that_differs(self) -> None:
        number = 4 * 22                          # 'lost', at the second injection, stream 2
        runs = constructed()[I.WEDGE]["raw"]
        at = runs["runs"][number][runs["run columns"].index("documents")]
        found = self.stops(self.changed(number, documents=at[::-1]),
                           "^D2: what does not hold: the sha256 of the document after every")
        self.assertEqual([x["key"] for x in found], [[GOTO[1], 2, "S", 1], [GOTO[1], 2, "S", 2]])
        files = {**constructed(), I.STARTS: copy.deepcopy(constructed()[I.STARTS])}
        files[I.STARTS]["starts"]["A"][1]["sha256"] = "b" * 64
        self.stops(files, "^D2: what does not hold: the start document has the sha256")

    def test_end_counts_that_differ(self) -> None:
        none = self.changed(LAST, patches=[], documents=[], steps=[])
        self.assertEqual(self.stops(none, "^D2: what does not hold: end-equivalent is 118, 163"),
                         [{"check": "end-equivalent is 118, 163 and 118", "key": ["S"]}])

    def test_what_is_refused(self) -> None:
        number = LAST
        files = self.changed(number)
        files[I.WEDGE]["raw"]["texts"][files[I.WEDGE]["raw"]["runs"][number][2][0]] = \
            '[{"op":"explode"}]'
        found = self.stops(files, "^D2: an operation outside the closed list$")
        self.assertIn({"key": ["R3:ClearJam:freed:-:wedged(door)", 19, "S", 1]}, found)
        self.stops(self.changed(number + 3, arm="S7"), "an unknown arm")
        self.stops(self.changed(number, end="tired"), "an unknown end")
        files = self.changed(0)
        files[I.WEDGE]["raw"]["runs"].append([1, 2])
        self.stops(files, "a malformed row")
        files = self.changed(0)
        files[I.WEDGE]["raw"]["runs"][number] = [1, 2]
        self.assertEqual({x["reason"] for x in self.stops(files, "coverage")}, {"row absent"})

    def test_a_run_whose_row_is_no_position_and_a_key_found_twice(self) -> None:
        number = 4 * 48                          # 'never', at the third injection, stream 8
        rows = len(constructed()[I.WEDGE]["raw"]["rows"])
        for row in (40 - rows, rows, True, 40.0, "40", None):    # 40: stream 0 of that injection
            files = self.changed(number)
            raw = files[I.WEDGE]["raw"]
            raw["runs"].append([row, *raw["runs"][number][1:]])
            with self.subTest(row), self.assertRaisesRegex(I.Refused, "no position in raw.rows"):
                self.read(files)
        files = self.changed(number)
        files[I.WEDGE]["raw"]["runs"].append(files[I.WEDGE]["raw"]["runs"][number])
        with self.assertRaisesRegex(I.Refused, "a run found twice"):
            self.read(files)
        # the whole pass stops too, where the census only counts an unexpected row
        files = self.changed(number)
        raw = files[I.WEDGE]["raw"]
        raw["runs"].append([40 - rows, *raw["runs"][number][1:]])
        self.stops(files, "no position in raw.rows")

    @staticmethod
    def read(files: Dict[str, Any]) -> Any:
        """The reader alone, without the census before it."""
        with tempfile.TemporaryDirectory() as folder:
            root, p = Path(folder).resolve(), I.load()
            T.write_constructed(root, files)
            run = I.Run(p, "d2", root, I._inputs_of(p, I._pass(p, "d2"), root, True))
            return T._stored(run, "D2", ("S", "LS", "H"))

    def test_a_patch_that_cannot_be_applied_names_its_run(self) -> None:
        files = self.changed(LAST)
        raw = files[I.WEDGE]["raw"]
        raw["texts"].append(canonical_key([T.distribution("nowhere", T.certain("opened"))]))
        raw["runs"][LAST][2] = [len(raw["texts"]) - 1]
        self.assertEqual(self.stops(files, "cannot be made again: PatchRefused$"),
                         [{"key": ["R3:ClearJam:freed:-:wedged(door)", 19, "S"]}])

    def test_an_unexpected_exception_says_its_type_and_place_alone(self) -> None:
        with mock.patch.object(T, "arm_row", side_effect=KeyError("a stored 118")), \
                self.assertRaisesRegex(I.Failed, r"^D2: KeyError at line \d+$") as caught:
            run_on("d2", constructed())
        self.assertNotIn("a stored 118", "".join(traceback.format_exception(caught.exception)))

    def test_the_command(self) -> None:
        self.command("final_wedge.json", "protocol.json", "schema.json")


class D3(APass):
    key = "d3"

    @classmethod
    def setUpClass(cls) -> None:
        cls.made = run_on("d3", constructed())

    def test_the_shape_is_that_of_the_protocol(self) -> None:
        self.shape("D3", ("selection", "run of the population", "step", "selected run",
                          "breaking step"))
        self.assertEqual([(c["compared"], c["failed"]) for c in self.made["checks"]],
                         [(2, 0), (3, 0), (30, 0), (0, 0)])

    def test_the_selection_and_the_trace(self) -> None:
        # the four 'twice' come first and end with a tie, which step 1 does not describe
        rows, key = self.made["rows"], [GOTO[1], 2]
        chosen, = rows["selection"]
        self.assertEqual([chosen[x] for x in ("which_case", "population", "selected_run")],
                         ["described case found", 30, key])
        self.assertEqual(len(chosen["matches_of_step_1"]), 26)
        self.assertEqual(rows["run of the population"][0]["breaking_patch_of_every_run"], {
            "step": 4, "group": ["set_distribution", "set_distribution", "remove_parameter"],
            "derived kinds": ["parameter_tying", "tying_at_no_cost"], "earlier crossings": [2]})
        self.assertEqual([(x["applied_patches"], x["status_after_every_patch"])
                          for x in rows["step"]],
                         [(NA, False), (T.REPAIRS[1], True), (T.BREAK, False)])
        run, = rows["selected run"]
        self.assertEqual([run[x] for x in ("breaking_patch", "kinds_and_derived_kinds",
                                           "earlier_crossings", "end_reason")], [
            2, {"group": ["set_distribution"], "derived kinds": ["one_label_conversion"]}, [],
            "nothing better"])
        self.assertEqual(rows["breaking step"], [{
            "step": 2, "tied": 2, "one_class": False, "tie_group": [[], T.BREAK],
            "applied_member": 1, "pool_size": 7, "preference": "order",
            "proposers": ["statistical"], "scores_of_the_step": "U",
            "rank_among_the_candidates": "U"}])

    def test_the_tables(self) -> None:
        cells = [c for c in self.made["tables"]["T3.1"] if c["value"] and "injection" not in c]
        self.assertEqual([(c["row"], c["column"], c["value"], c["denominator"]) for c in cells], [
            ("step 1, match", "runs", 26, 30), ("step 1, match", "chosen", 1, 30)])
        trace = {(c["row"], c["column"]): c["value"] for c in self.made["tables"]["T3.2"]}
        columns = ("status", "operations", "kinds", "derived kinds", "breaking")
        self.assertEqual([[trace[row, c] for c in columns] for row in ("start", "patch 1",
                                                                       "patch 2")], [
            [False, NA, NA, NA, False], [True, 1, "narrow_case", "none", False],
            [False, 1, "set_distribution", "one_label_conversion", True]])
        self.assertEqual(trace["patch 2", "digest"],
                         self.made["rows"]["step"][2]["chain_of_documents"])
        self.assertFalse([c for c in self.made["tables"]["T3.2"] if "denominator" in c])

    def test_no_case(self) -> None:
        arms = {**T.ARMS, "S": {"none": 82, "kept": 118}}
        with mock.patch.object(T, "ARMS", arms):
            made = run_on("d3", T.constructed_set())
        chosen, = made["rows"].pop("selection")
        self.assertEqual((chosen["which_case"], chosen["population"]), ("no case", 0))
        self.assertEqual(set(map(len, made["rows"].values())), {0})
        self.assertEqual(made["tables"]["T3.2"], [])
        self.assertEqual([c["compared"] for c in made["checks"]], [2, 0, 0, 0])

    def test_d2_without_its_completion_or_its_audit(self) -> None:
        for key in ("d2", "d2_audit"):
            self.stops(constructed(), f"{key}.completion.json: missing",
                       lambda root: (root / I.LOGS / f"{key}.completion.json").unlink())

    def test_d2_with_another_population(self) -> None:
        def other(root: Path) -> None:
            path = root / I.HOLDS["D2"]
            value = json.loads(path.read_bytes())
            lost = next(r for r in value["body"]["rows"]["run"] if r["arm"] == "S"
                        and r["first_status"] is True and not r["end_status"])
            lost["end_status"] = True
            path.write_bytes(I.canonical(value))
            done = root / I.LOGS / "d2.completion.json"
            record = json.loads(done.read_bytes())
            record[I.FILES] = I._listed(root, I._files(I._pass(I.load(), "d2")))
            done.write_bytes(I.canonical(record))
        found = self.stops(constructed(), "^D3: what does not hold: D3 reads d2_t14.json", other)
        self.assertEqual([x["key"] for x in found], [["population"]])

    def test_the_command(self) -> None:
        self.command("final_wedge.json", "protocol.json", "schema.json", "d2_t14.json")


class TheCommittedResults(unittest.TestCase):
    """`d2_t14.json` and `d3_trace.json`, as the passes wrote them: bytes, coverage, checks."""

    def test_the_bytes_the_coverage_and_the_checks(self) -> None:
        for name, digest, keys in (
                ("D2", "2aa04d450843c5787b04879b7a47ad3ebcef4f51bf1992ae679d757f9ac6a849", 600),
                ("D3", "6553c7b3940901b7266fe8a9b3da42129a56b581ee7c155cdaeaa1a71e420a92", 200)):
            raw = (I.ROOT / I.HOLDS[name]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, name)
            body = json.loads(raw)["body"]
            whole = body["coverage"]
            self.assertEqual((whole["original"], whole["observed"], whole["omissions"]),
                             (keys, keys, []), name)
            self.assertEqual(set(whole["usable"].values()), {keys}, name)
            self.assertEqual({c["failed"] for c in body["checks"]}, {0}, name)


if __name__ == "__main__":
    unittest.main()
