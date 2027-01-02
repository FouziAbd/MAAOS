"""T16A, cards S5b, S8, S12, S16 and SX2: the independent count of the structural preflight and the
independent computation of D1 to D4 and D8, on constructed inputs and on results written by hand. No file of T14 or T15 is
opened."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import re
import resource
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

from pomdp import admissible, changes, deployment, hybrid_r1, patch
from shared.skill_ir import BetaPrior, Bernoulli, Deterministic, LiftedLiteral, Predicate, \
    PredicateName
from tests import t12_corpus, t13_eval, t14_runs, t15_eval, t15_integrity
from tests import t16a_audit as A
from tests.t13_runs import door_injections
from tests.test_t13_score import one, toy

Json = Dict[str, Any]
KEY = "preflight_audit"
ENDS = (hybrid_r1.INCOMPLETE, hybrid_r1.PATCH_LIMIT, hybrid_r1.NOTHING_BETTER, hybrid_r1.NO_REPAIR,
        hybrid_r1.TESTS_QUIET, hybrid_r1.ROUNDS_USED)
REGISTERED: Json = json.loads((A.ROOT / A.PROTOCOL).read_bytes())
SMALL = A.small(REGISTERED)
LOGS: str = REGISTERED["outputs"]["logs"]
METRICS, LOOKS = "final/metrics.jsonl", "final/unit_arms.jsonl.gz"
WEDGE, DEPLOYMENTS = "t14/final_wedge.json", "validation/deployments.jsonl.gz"
#: The answers for `example()`, written by hand: keys of a population, rows outside all of them.
OBSERVED = {"D1": 10, "D2": 12, "D3": 4, "D4": 2, "D8": 8}
OUTSIDE = {METRICS: 8, LOOKS: 8, "final/results.json": 7, WEDGE: 12, "final/protocol.json": 1,
           "t14/protocol.json": 1, "validation/protocol.json": 1, DEPLOYMENTS: 4,
           "validation/unit_arms.jsonl.gz": 2, "validation/texts.jsonl.gz": 1,
           "validation/records.jsonl.gz": 1}
NEEDS = {
    "D1": ["joins", "acquisition", "exposure", "arm_start", "reconciliation", "recovered_time",
           "losses_returns_status", "counts", "coverage"],
    "D2": ["rebuilt_chain", "family_flags", "panel_a", "panel_b", "operation_kinds",
           "further_edits", "end_reason", "reconciliation", "coverage"],
    "D3": ["which_case", "selection", "chain", "breaking_patch", "tie_facts", "coverage"],
    "D4": ["joins", "alignment", "trace", "tier_c", "first_differences", "coverage"], "D8": []}


def body() -> Json:
    """The report that the constructed files deserve."""
    return {
        "populations": [{"population": d, "parent": SMALL["populations"][d]["parent"],
                         "original": n, "observed": n, "usable": dict.fromkeys(NEEDS[d], n),
                         "omissions": []} for d, n in OBSERVED.items()],
        "fields": [{"deliverable": s["deliverable"], "file": s["file"], "field": f["field"],
                    "present": OBSERVED[s["deliverable"]],
                    "type_holds": OBSERVED[s["deliverable"]], "gap": None}
                   for s in SMALL["stored_fields"] if s["checked_by"] == "preflight"
                   for f in s["fields"]],
        "unexpected_rows": [{"file": f, "count": n} for f, n in OUTSIDE.items()]}


def counted(change: Callable[[Json], Any] = lambda files: None,
            protocol: Optional[Json] = None) -> Json:
    files = A.example()
    change(files)
    return A.count(protocol or SMALL, lambda key: files[key])


def population(found: Json, name: str) -> Json:
    return next(p for p in found["populations"] if p["population"] == name)


def field(found: Json, deliverable: str, file: str, name: str) -> List[Any]:
    f = next(f for f in found["fields"]
             if (f["deliverable"], f["file"], f["field"]) == (deliverable, file, name))
    return [f["present"], f["type_holds"], f["gap"]]


def reasons(found: Json, name: str) -> List[List[Any]]:
    return [[list(o["key"]), o["requirement"], o["field"], o["reason"]]
            for o in population(found, name)["omissions"]]


class TheCount(unittest.TestCase):
    def test_a_whole_set_has_the_counts_written_by_hand(self) -> None:
        self.assertEqual(A.compare(SMALL, body(), counted())[1], [])

    def test_a_row_that_is_absent_twice_or_in_one_file_alone(self) -> None:
        def change(files: Json) -> None:
            files[METRICS].pop(0)                          # (1, S1): in unit_arms alone
            files[METRICS].append(files[METRICS][0])       # (1, S0)
            files[LOOKS].pop(2)                            # (1, S0-100)
        found = counted(change)
        self.assertEqual(reasons(found, "D1"), [
            [[1, "S1"], None, None, "row absent"], [[1, "S0"], None, None, "row twice"],
            [[1, "S0-100"], None, None, "join missing"]])
        self.assertEqual(reasons(found, "D8"), [
            [[1, "S0"], None, None, "row twice"], [[1, "S0-100"], None, None, "row absent"]])
        self.assertEqual([population(found, "D1")[k] for k in ("original", "observed")], [10, 7])
        self.assertEqual(population(found, "D1")["usable"], dict.fromkeys(NEEDS["D1"], 7))

    def test_looks_that_do_not_meet_by_position_are_no_join(self) -> None:
        def change(files: Json) -> None:
            files[METRICS][0]["looks"][0]["end"] = 20
            files[METRICS][1]["looks"].pop()
        self.assertEqual([r[3] for r in reasons(counted(change), "D1")], ["join missing"] * 2)

    def test_a_field_that_is_absent_everywhere_is_a_gap_of_its_requirements_alone(self) -> None:
        def change(files: Json) -> None:
            for row in files[METRICS]:
                del row["at_risk"]
        found = counted(change)
        self.assertEqual(field(found, "D1", METRICS, "at_risk"), [0, 0, "G2"])
        usable = population(found, "D1")["usable"]
        self.assertEqual({k for k, n in usable.items() if n == 0}, {"counts", "reconciliation"})
        self.assertEqual(usable["exposure"], 10)
        self.assertEqual({r[3] for r in reasons(found, "D1")}, {"G2"})

    def test_a_field_absent_for_one_key_follows_the_writer(self) -> None:
        def change(files: Json) -> None:
            del files[METRICS][0]["follow_up"]
        expected = [[1, "S1"], "reconciliation", "follow_up"]
        self.assertEqual(reasons(counted(change), "D1"),
                         [[*expected, "field absent against the writer"]])
        allowing = json.loads(json.dumps(SMALL))
        next(f for s in allowing["stored_fields"] for f in s["fields"]
             if f["field"] == "follow_up")["writer"] = "absent for an arm without looks"
        found = counted(change, allowing)
        self.assertEqual(reasons(found, "D1"), [[*expected, "G3"]])
        self.assertEqual(field(found, "D1", METRICS, "follow_up"), [9, 9, "G3"])

    def test_a_wrong_type_is_named_before_a_gap(self) -> None:
        def change(files: Json) -> None:
            for row in files[METRICS]:
                del row["recovered"]
            files[METRICS][0]["at_risk"] = 1               # not a boolean
        found = counted(change)
        self.assertEqual(field(found, "D1", METRICS, "at_risk"), [10, 9, None])
        self.assertIn([[1, "S1"], "reconciliation", "at_risk", "wrong type"], reasons(found, "D1"))
        self.assertIn([[1, "S0"], "reconciliation", "recovered", "G2"], reasons(found, "D1"))

    def test_t14_rows_positions_and_ties(self) -> None:
        def change(files: Json) -> None:
            runs = files[WEDGE]["raw"]["runs"]
            runs[0][2] = [7]                               # a patch that no table has
            del runs[3][4][0]["tied"]                      # arm S again
            runs.pop(6)                                    # the third run of arm S
        found = counted(change)
        first, second = SMALL["populations"]["D2"]["injections"]
        self.assertEqual(reasons(found, "D2"), [[[first, 0, "S"], None, None, "join missing"],
                                                [[second, 0, "S"], None, None, "row absent"]])
        self.assertEqual(reasons(found, "D3"), [
            [[first, 0], None, None, "join missing"], [[second, 0], None, None, "row absent"],
            [[first, 1], "tie_facts", "raw.runs[].steps[].tied",
             "field absent against the writer"]])

    def test_references_of_the_traced_units(self) -> None:
        for file, at in (("validation/texts.jsonl.gz", 3), ("validation/records.jsonl.gz", 0)):
            def drop(files: Json) -> None:
                del files[file][at:]
            with self.subTest(file):
                self.assertEqual({r[3] for r in reasons(counted(drop), "D4")}, {"join missing"})

        def receipts(files: Json) -> None:
            files[DEPLOYMENTS] = [d for d in files[DEPLOYMENTS] if d["unit"] != 35
                                  or d["receipt"]["sequence"] == 1]
        self.assertEqual(reasons(counted(receipts), "D4"), [[[35, "S1"], None, None, "join missing"]])

        def ledger(files: Json) -> None:
            del files[DEPLOYMENTS][1]["bodies"][0]["details"]["ledger"]
        self.assertEqual({(r[1], r[3]) for r in reasons(counted(ledger), "D4")}, {
            ("trace", "field absent against the writer"),
            ("alignment", "field absent against the writer")})

    def test_other_values_of_the_outcomes_change_nothing(self) -> None:
        def change(files: Json) -> None:
            for row in files[METRICS]:
                row.update(recovered=False, first_recovery=None, at_risk=True, relapses=[640])
                row["looks"][1]["recovered"] = False
            for row in files[LOOKS]:
                row["looks"][0].update(failed="solver", stage="solve")
            for run in files[WEDGE]["raw"]["runs"]:
                run[6], run[8] = "limit", "cut"
            for d in files[DEPLOYMENTS]:
                for event in d["bodies"][:1]:
                    event["category"] = "F1"
        self.assertEqual(json.dumps(counted(change)), json.dumps(counted()))


class TheComparison(unittest.TestCase):
    def wrong(self, change: Callable[[Json], Any], mine: Optional[Json] = None) -> List[Json]:
        report = json.loads(json.dumps(mine or body()))
        change(report)
        return A.compare(SMALL, report, mine or counted())[1]

    def test_each_planted_error_is_found(self) -> None:
        planted: Dict[str, Callable[[Json], Any]] = {
            "a count": lambda b: b["populations"][0].update(observed=9),
            "a usable count": lambda b: b["populations"][1]["usable"].update(panel_a=11),
            "a requirement": lambda b: b["populations"][1]["usable"].pop("panel_a"),
            "a requirement of nothing": lambda b: b["populations"][1]["usable"].update(other=None),
            "a population": lambda b: b["populations"].pop(),
            "a population twice": lambda b: b["populations"].append(b["populations"][0]),
            "a field": lambda b: b["fields"].pop(5),
            "a field count": lambda b: b["fields"][5].update(type_holds=3),
            "true is not 1": lambda b: b["unexpected_rows"][4].update(count=True),
            "a gap": lambda b: b["fields"][5].update(gap="G2"),
            "rows outside": lambda b: b["unexpected_rows"][0].update(count=7),
            "a keyed file": lambda b: b["unexpected_rows"].pop(0),
            "another key": lambda b: b["fields"][0].update(value=1),
            "another list": lambda b: b.update(rows=[]),
            "an omission": lambda b: b["populations"][0]["omissions"].append(
                {"key": [1, "S1"], "requirement": None, "field": None, "reason": "row absent"})}
        for name, change in planted.items():
            with self.subTest(name):
                self.assertTrue(self.wrong(change))

    def test_an_entry_without_a_text_as_its_name_is_found(self) -> None:
        for name, by in (("populations", "population"), ("fields", "deliverable"),
                         ("unexpected_rows", "file")):
            for value in (None, 1, ["D1"]):
                with self.subTest(name, value=value):
                    self.assertTrue(self.wrong(
                        lambda b: b[name].append({**b[name][0], by: value})))

    def test_an_entry_with_a_name_that_nothing_has_is_found(self) -> None:
        for name, by in (("populations", "population"), ("fields", "deliverable"),
                         ("fields", "file"), ("fields", "field"), ("unexpected_rows", "file")):
            with self.subTest(name, by=by):
                self.assertTrue(self.wrong(lambda b: b[name].append({**b[name][0], by: "D9"})))

    def test_an_entry_that_is_there_twice_is_found(self) -> None:
        for name in ("populations", "fields", "unexpected_rows"):
            with self.subTest(name):
                self.assertTrue(self.wrong(lambda b: b[name].append(b[name][0])))

    def test_a_key_object_with_an_extra_name_is_found(self) -> None:
        mine = counted(lambda files: files[METRICS].pop(0))
        for extra, found in (({}, False), ({"look": 320}, True)):
            with self.subTest(extra=extra):
                self.assertEqual(bool(self.wrong(lambda b: population(b, "D1")["omissions"][0].update(
                    key={"unit": 1, "arm": "S1", **extra}), mine)), found)

    def test_omissions(self) -> None:
        mine = counted(lambda files: files[METRICS].pop(0))

        def omissions(b: Json) -> List[Json]:
            found: List[Json] = population(b, "D1")["omissions"]
            return found

        def for_each(b: Json) -> None:
            row = omissions(b).pop()
            omissions(b).extend({**row, "requirement": r} for r in NEEDS["D1"])

        def by_name(b: Json) -> None:
            omissions(b)[0]["key"] = {"unit": 1, "arm": "S1"}
        self.assertEqual(self.wrong(for_each, mine), [])
        self.assertEqual(self.wrong(by_name, mine), [])
        self.assertTrue(self.wrong(lambda b: omissions(b).pop(), mine))
        self.assertTrue(self.wrong(lambda b: omissions(b)[0].update(reason="join missing"), mine))
        self.assertTrue(self.wrong(lambda b: omissions(b)[0].update(key=[2, "S1"]), mine))
        self.assertTrue(self.wrong(lambda b: omissions(b).append(omissions(b)[0]), mine))

    def test_what_a_report_should_not_hold_is_not_repeated(self) -> None:
        def change(b: Json) -> None:
            b["populations"][0].update(observed="lost at 320")
            b["populations"][0]["omissions"] = [{"key": "lost at 320"}]
            b["lost at 320"] = b["fields"][0]["gap"] = {"lost at 320": True}
        found = self.wrong(change)
        self.assertTrue(found)
        self.assertNotIn("lost", json.dumps(found))


class ThePass(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.scratch = Path(folder.name) / "tree", Path(folder.name) / "scratch"
        self.root.mkdir()
        self.scratch.mkdir()

    def make(self, files: Optional[Json] = None,
             change: Callable[[Json], Any] = lambda b: None) -> None:
        """A tree whose report is the one written by hand, then changed."""
        files = files or A.example()
        A.constructed(self.root, files)
        path = self.root / "docs/thesis/results/t16a/schema.json"
        report = json.loads(path.read_bytes())
        report["body"] = body()
        change(report["body"])
        for item in self.root.iterdir():
            if item.name == ".git":
                A.shutil.rmtree(item)
        A.constructed(self.root, files, report)

    def record(self, name: str) -> Json:
        found: Json = json.loads((self.root / LOGS / name).read_bytes())
        return found

    def left(self) -> List[str]:
        return sorted(p.name for p in (self.root / LOGS).iterdir() if "audit" in p.name)

    def refused(self, why: str) -> None:
        with self.assertRaisesRegex(A.Refused, why):
            A.perform(self.root, KEY, self.scratch)
        self.assertEqual(self.left(), [])

    def test_an_agreement_leaves_the_four_records(self) -> None:
        self.make()
        self.assertEqual(A.perform(self.root, KEY, self.scratch), 0)
        names = next(p for p in REGISTERED["passes"] if p["key"] == KEY)["records"]
        self.assertEqual(self.left(), sorted(names.values()))
        for kind, name in names.items():
            self.assertEqual(set(self.record(name)), set(REGISTERED["records"][kind]))
            self.assertNotIn(str(self.root.parent), json.dumps(self.record(name)))
        self.assertEqual(self.record(names["output"])["the sentence of the limit"],
                         REGISTERED["records"]["limit_sentence"])
        listed = self.record(names["completion"])[
            "every other file of the pass with its size and sha256"]
        self.assertEqual({f["path"] for f in listed},
                         {LOGS + n for k, n in names.items() if k != "completion"})
        for f in listed:
            self.assertEqual(A.hashes(self.root / f["path"])[::2], (f["sha256"], f["size"]))
        self.assertEqual(len(self.record(names["run"])["the records preflight that was passed"]), 4)
        self.assertEqual(list(self.scratch.iterdir()), [])
        with self.assertRaises(A.Refused):                 # the records are there
            A.perform(self.root, KEY, self.scratch)

    def test_a_mismatch_leaves_no_completion_record(self) -> None:
        self.make(change=lambda b: b["populations"][0].update(observed=9, original=9))
        self.assertEqual(A.perform(self.root, KEY, self.scratch), 1)
        self.assertEqual(self.left(), [f"failed-1.{KEY}.{k}.json"
                                       for k in ("output", "resources", "run")])
        output = self.record(f"failed-1.{KEY}.output.json")
        self.assertEqual(len(output["its own coverage counts and the mismatches with the result "
                                    "file"]["mismatches"]), 2)
        self.assertEqual(self.record(f"failed-1.{KEY}.run.json")["exit code"], 1)
        protocol = json.loads((self.root / A.PROTOCOL).read_bytes())
        with self.assertRaisesRegex(A.Refused, "no completion record"):
            A.completed(self.root, protocol, KEY)

    def test_a_break_says_no_value(self) -> None:
        self.make()

        def broken(*given: Any) -> Any:
            raise KeyError("lost at 320")
        with mock.patch.dict(A.AUDITS, {KEY: broken}), \
                mock.patch.object(A, "records_preflight", return_value=[]):
            self.assertEqual(A.perform(self.root, KEY, self.scratch), 1)
        run = self.record(f"failed-1.{KEY}.run.json")
        self.assertIn("KeyError", json.dumps(run))
        self.assertNotIn("lost", json.dumps(run))

    def test_the_start_is_refused(self) -> None:
        def commit() -> None:
            A.git(self.root, "-c", "user.name=x", "-c", "user.email=x", "-c",
                  "commit.gpgsign=false", "commit", "-qam", "x")

        def completion() -> None:
            (self.root / LOGS / "preflight.completion.json").unlink()
            commit()

        def report() -> None:
            path = self.root / "docs/thesis/results/t16a/schema.json"
            path.write_bytes(path.read_bytes().replace(b'"observed":4', b'"observed":3'))
            commit()

        def an_input() -> None:
            path = self.root / "docs/thesis/results/t15/final/metrics.jsonl"
            path.write_bytes(path.read_bytes().replace(b"640", b"320"))
            commit()

        def untracked() -> None:
            (self.root / "new").write_text("")

        def uncommitted() -> None:                         # ignored, so the tree looks clean
            A.git(self.root, "rm", "-q", "--cached", LOGS + "preflight.completion.json")
            (self.root / ".git/info/exclude").write_text("preflight.completion.json\n")
            commit()
        for why, change in (("no completion record", completion), ("not the file of", report),
                            ("registered blob", an_input), ("not clean", untracked),
                            ("not committed", uncommitted)):
            with self.subTest(why):
                self.setUp()
                self.make()
                change()
                self.refused(why)

    def test_the_command_asks_for_the_cap_and_a_scratch_folder(self) -> None:
        for limit, why in ((resource.RLIM_INFINITY, "capped"), (1 << 31, "scratch folder")):
            out = io.StringIO()
            with mock.patch.object(A.resource, "getrlimit", return_value=(limit, limit)), \
                    mock.patch.object(A, "perform") as perform, contextlib.redirect_stdout(out):
                self.assertEqual(A.main([KEY, "--scratch", str(A.ROOT)]), 2)
            perform.assert_not_called()
            self.assertIn(why, out.getvalue())


# ── D1 ──────────────────────────────────────────────────────────────────────────────────────
ARMS = ["S1", "S0", "S0-100", "S0-1000", "S0-10000"]
SCHEDULE = [10, 20, 40, 80, 160, 320, 640]
#: A look is its end and a letter: R recovered, n not, and behind it f for a failed look, d for a
#: failed one that had decided a change. The six units of S0; then what the other arms have.
COURSES = ["10n 20n 640n", "10n 640R", "10R 20n 40R 640R", "10n 20R 25Rd 40Rf 55R 80R 90n 640n",
           "10R 20R 40n 80R 160n 640n", "10n 320R 640R"]
CALM, NEVER = "10n 160R 640R", "10n 640n"
#: The same by hand: i, k, exposure in episodes, looks on and off the schedule, failed looks, those
#: that had decided, opportunities, recovered episodes, losses, returns, status, at risk.
NA = "n/a"
BY_HAND: Dict[str, List[Any]] = {
    COURSES[0]: [NA, NA, NA, NA, NA, NA, NA, NA, 0, [], [], "never recovered", False],
    COURSES[1]: [640, NA, 0, 0, 0, [], [], 0, 0, [], [], "recovered and never lost", False],
    COURSES[2]: [10, 20, 10, 0, 0, [], [], 1, 610, [20], [40], "recovered after a return", True],
    COURSES[3]: [20, 90, 70, 1, 1, [25, 40], [25], 3, 70, [90], [], "lost and not returned", True],
    COURSES[4]: [10, 40, 30, 1, 0, [], [], 2, 110, [40, 160], [80], "lost and not returned", True],
    COURSES[5]: [320, NA, 320, 1, 0, [], [], 1, 320, [], [], "recovered and never lost", True],
    CALM: [160, NA, 480, 1, 0, [], [], 1, 480, [], [], "recovered and never lost", True],
    NEVER: [NA, NA, NA, NA, NA, NA, NA, NA, 0, [], [], "never recovered", False]}
W, N = ", with a first loss", ", without a first loss"
KINDS = ["successful and on the schedule", "successful and off it", "failed and on the schedule",
         "failed and off it", "failed and had decided a structural change, on the schedule",
         "failed and had decided a structural change, off the schedule",
         "the look of the loss, on the schedule", "the look of the loss, off the schedule"]
STATUSES = ["never recovered", "recovered and never lost", "recovered after a return",
            "lost and not returned"]
BINS = ["bin 0", "bin 1", "bin 2 or more"]
Pairs = Dict[str, List[int]]


def t13(bins: Sequence[int], alone: int, never: int, values: Pairs) -> Pairs:
    """T1.3: units over all, over at risk; `bins` with a loss and without one, bin by bin."""
    cells = [list(bins[n:n + 2]) for n in range(0, 12, 2)]
    return {**{b + e: cells[2 * n + m] for n, b in enumerate(BINS) for m, e in enumerate((W, N))},
            "recovered at the horizon alone": [alone, 0], "never recovered": [never, 0], **values}


#: The units (T1.4, T1.5: the looks, and the units with one) over all six and over those at risk.
TABLES: Dict[str, Dict[str, Pairs]] = {
    "S0": {
        "T1.1": {"10": [2, 2], "20": [1, 1], "320": [1, 1], "640": [1, 0], "never": [1, 0]},
        "T1.2": {"0" + W: [0, 0], "0" + N: [1, 0], "10" + W: [1, 1], "10" + N: [0, 0],
                 "30" + W: [1, 1], "30" + N: [0, 0], "70" + W: [1, 1], "70" + N: [0, 0],
                 "320" + W: [0, 0], "320" + N: [1, 1], "never recovered": [1, 0]},
        "T1.3": t13([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0], 1, 1, {
            "value 0" + W: [1, 1], "value 0" + N: [1, 0], "value 1" + W: [1, 1],
            "value 1" + N: [1, 1], "value 2" + W: [1, 1], "value 2" + N: [0, 0]}),
        "T1.4": {"first losses": [3, 3], "exposure looks": [4, 4], "opportunities": [7, 7]},
        "T1.5": dict(zip(KINDS, ([3, 3], [1, 1], [1, 1], [1, 1], [0, 0], [1, 1], [2, 2], [1, 1]))),
        "T1.6": {**dict(zip(STATUSES, ([1, 0], [2, 1], [1, 1], [2, 2]))),
                 "losses: 0": [3, 1], "losses: 1": [2, 2], "losses: 2": [1, 1],
                 "returns: 0": [4, 2], "returns: 1": [2, 2], "recovered_episodes: 0": [2, 0],
                 "recovered_episodes: 70": [1, 1], "recovered_episodes: 110": [1, 1],
                 "recovered_episodes: 320": [1, 1], "recovered_episodes: 610": [1, 1]}},
    "S1": {
        "T1.1": {"160": [6, 6], "never": [0, 0]},
        "T1.2": {"480" + W: [0, 0], "480" + N: [6, 6], "never recovered": [0, 0]},
        "T1.3": t13([0, 0, 0, 0, 0, 0, 6, 6, 0, 0, 0, 0], 0, 0, {
            "value 1" + W: [0, 0], "value 1" + N: [6, 6]}),
        "T1.4": {"first losses": [0, 0], "exposure looks": [6, 6], "opportunities": [6, 6]},
        "T1.5": {**{k: [0, 0] for k in KINDS}, KINDS[0]: [6, 6]},
        "T1.6": {**dict(zip(STATUSES, ([0, 0], [6, 6], [0, 0], [0, 0]))), "losses: 0": [6, 6],
                 "returns: 0": [6, 6], "recovered_episodes: 480": [6, 6]}},
    "S0-10000": {
        "T1.1": {"never": [6, 0]}, "T1.2": {"never recovered": [6, 0]}, "T1.3": t13([0] * 12, 0, 6, {}),
        "T1.4": {"first losses": [0, 0], "exposure looks": [0, 0], "opportunities": [0, 0]},
        "T1.5": {k: [0, 0] for k in KINDS},
        "T1.6": {**dict(zip(STATUSES, ([6, 0], [0, 0], [0, 0], [0, 0]))), "losses: 0": [6, 0],
                 "returns: 0": [6, 0], "recovered_episodes: 0": [6, 0]}}}
#: T1.7: units, recovered at some look, at risk, first losses, the four statuses, opportunities, each
#: over the units of the start and over its at-risk units; then the bins, over the latter alone.
COLUMNS = ["units", "recovered at some look", "at-risk units", "first losses", *STATUSES,
           "opportunities"]
STARTS: Dict[str, Dict[str, List[List[int]]]] = {
    "S0": {"a": [[4, 2], [3, 2], [2, 2], [2, 2], [1, 0], [1, 0], [1, 1], [1, 1], [4, 4], [1, 0, 1]],
           "c": [[2, 2], [2, 2], [2, 2], [1, 1], [0, 0], [1, 1], [0, 0], [1, 1], [3, 3], [0, 2, 0]]},
    "S1": {s: [[n, n], [n, n], [n, n], [0, 0], [0, 0], [n, n], [0, 0], [0, 0], [n, n], [0, n, 0]]
           for s, n in (("a", 4), ("c", 2))},
    "S0-10000": {s: [[n, 0], [0, 0], [0, 0], [0, 0], [n, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0] * 3]
                 for s, n in (("a", 4), ("c", 2))}}
#: results.json: recovered at the horizon, at some look, first recovery, follow-up, at risk, relapsed,
#: looks of relapses.
REGISTERED_ROWS: Dict[str, List[Any]] = {
    "S0": [3, 5, [10, 10, 20, 320, 640], [0, 320, 620, 630, 630], 4, 3, [20, 40, 90, 160]],
    "S1": [6, 6, [160] * 6, [480] * 6, 6, 0, []], "S0-10000": [0, 0, [], [], 0, 0, []]}
RECOVERY = ["recovered at the horizon", "recovered at some look", "first recovery", "follow-up",
            "at risk", "relapsed", "looks of relapses"]
for _arm in ("S0-100", "S0-1000"):
    TABLES[_arm], STARTS[_arm], REGISTERED_ROWS[_arm] = (
        TABLES["S1"], STARTS["S1"], REGISTERED_ROWS["S1"])


def course(arm: str, unit: int) -> str:
    return COURSES[unit - 1] if arm == "S0" else NEVER if arm == "S0-10000" else CALM


def looks_of(said: str) -> List[List[Any]]:
    """[end, recovered, failed, had decided]"""
    out = []
    for word in said.split():
        end = word.rstrip("Rnfd")
        out.append([int(end), "R" in word, word[-1] in "fd", word[-1] == "d"])
    return out


def rows_of(unit: int, start: str, arm: str, said: str) -> List[Json]:
    """The rows of `metrics` and `unit_arms`; the derived fields are those worked out by hand."""
    looks, hand = looks_of(said), BY_HAND[said]
    i = None if hand[0] == NA else hand[0]
    return [{"unit": unit, "arm": arm, "start": start, "stream": unit, "complete": True,
             "looks": [{"end": e, "recovered": r} for e, r, _, _ in looks],
             "recovered": looks[-1][1], "first_recovery": i,
             "follow_up": None if i is None else 640 - i, "at_risk": hand[12], "relapses": hand[9],
             "failed_looks": said.count("f") + said.count("d"),
             "event_looks": 3 if said == COURSES[3] else 0,
             "failed_decisions": [[e, "solve", 2] for e, _, _, d in looks if d]},
            {"unit": unit, "arm": arm, "looks": [
                {"end": e, "failed": "solver" if f else None, "stage": "solve" if f else None}
                for e, _, f, _ in looks]}]


def d1_files(change: Callable[[Json], Any] = lambda files: None) -> Json:
    """`example()` with units 1 to 6 of stratum E, 1 to 4 from start a, and 7 of another stratum."""
    files = A.example()
    units = [(u, "a" if u < 5 else "c") for u in range(1, 7)]
    files["final/protocol.json"] = {
        "format": "raw", "set": "final", "looks": SCHEDULE, "units": [
            {"unit": u, "start": s, "stream": u, "arms": [*ARMS, "P"]} for u, s in [*units, (7, "b")]],
        "starts": {"c": {"stratum": "E"}, "b": {"stratum": "B"}, "a": {"stratum": "E"}}}
    both = [rows_of(u, s, a, course(a, u)) for u, s in units for a in ARMS]
    both.append(rows_of(7, "b", "S1", CALM))
    files[METRICS], files[LOOKS] = [b[0] for b in both], [b[1] for b in both]
    files["final/results.json"] = {"recovery": [
        {"arm": a, "stratum": "E", "units": 6, **dict(zip(RECOVERY, REGISTERED_ROWS[a]))}
        for a in ARMS]}
    files = json.loads(json.dumps(files))
    change(files)
    return files


def six_units(protocol: Json) -> None:
    protocol["populations"]["D1"].update(factors={"units": 6, "arms": 5}, expected=30, starts=2)
    protocol["reconciliation"]["T15_final"].update(
        units=6, recovered_at_the_horizon={"S1": 6}, values={
            "S1": [6, 0], "S0": [4, 3], "S0-100": [6, 0], "S0-1000": [None, 0], "S0-10000": [None, 0]})


SIX = A.small(REGISTERED)
six_units(SIX)


def d1_body() -> Json:
    """The result that `d1_files()` deserves, from the numbers written by hand above."""
    rows = []
    for unit in range(1, 7):
        for arm in ARMS:
            said = course(arm, unit)
            (i, k, episodes, on, off, failed, decided, chances, recovered, losses, returns, status,
             risk), looks = BY_HAND[said], looks_of(said)
            rows.append({
                "unit": unit, "arm": arm, "start": "a" if unit < 5 else "c", "stream": unit,
                "stratum": "E", "look_ends": [x[0] for x in looks],
                "recovered_at_look": [x[1] for x in looks], "i": i, "k": k, "at_risk": risk,
                "exposure_episodes": episodes, "exposure_looks": NA if i == NA else on + off,
                "exposure_looks_on_schedule": on, "exposure_looks_off_schedule": off,
                "look_of_loss_on_schedule": NA if k == NA else k != 90,
                "failed_looks_in_the_stretch": failed,
                "failed_looks_on_schedule": NA if i == NA else int(failed != []),
                "failed_looks_off_schedule": NA if i == NA else int(failed != []),
                "failed_looks_that_had_decided": decided, "opportunities": chances,
                "recovered_episodes": recovered, "losses": losses, "returns": returns,
                "status_at_the_horizon": status, "routes_open_at_a_look": "U" if arm == "S1" else NA,
                "scheduled_look_also_triggered_by_an_event": "U"})
    levels: List[Json] = []
    tables: Dict[str, List[Json]] = {f"T1.{n}": [] for n in range(1, 10)}
    for arm in ARMS:
        size = [6, {"S0": 4, "S0-10000": 0}.get(arm, 6)]
        for table, cells in TABLES[arm].items():
            for name, pair in cells.items():
                for column in {"T1.4": [name], "T1.5": ["looks", "units with one"]}.get(
                        table, ["units"]):
                    for n, over in enumerate(("740 units", "at-risk units")):
                        tables[table].append({
                            "arm": arm, **({} if table == "T1.4" else {"row": name}),
                            "column": column, "over": over, "value": pair[n], "denominator": size[n]})
        for start, lines in STARTS[arm].items():
            for column, pair in zip(COLUMNS, lines):
                for n, over in enumerate(("the units of the start", "its at-risk units")):
                    tables["T1.7"].append({"arm": arm, "start": start, "column": column, "over": over,
                                           "value": pair[n], "denominator": lines[0][n]})
            tables["T1.7"] += [{
                "arm": arm, "start": start, "column": f"exposure looks, {b}",
                "over": "its at-risk units", "value": v, "denominator": lines[0][1]}
                for b, v in zip(BINS, lines[9])]
        known: Json = {f"results.json: {n}": v
                       for n, v in zip(["units", *RECOVERY], [6, *REGISTERED_ROWS[arm]])}
        known["verified count: units"] = 6
        known.update({"S1": {"verified count: at-risk units": 6}, "S0-100": {
            "verified count: at-risk units": 6}, "S0": {"verified count: at-risk units": 4}}.get(arm, {}))
        known["verified count: of them with a first loss"] = 3 if arm == "S0" else 0
        if arm == "S1":
            known["verified count: recovered at the horizon"] = 6
        levels.append({"arm": arm, "reconciliation": [
            {"quantity": q, "computed": v, "registered": v, "equal": True} for q, v in known.items()]})
        tables["T1.8"] += [{"arm": arm, "row": q, "column": c, "over": "740 units", "value": v,
                            "denominator": 6} for q, v in known.items() if isinstance(v, int)
                           for c in ("computed", "registered")]
    counts = {"original": 30, "observed": 30, **{f"usable: {n}": 30 for n in NEEDS["D1"]},
              **{f"omissions: {r}": 0 for r in A.ORDER}}
    tables["T1.9"] = [{"column": c, "over": "expected keys", "value": v, "denominator": 30}
                      for c, v in counts.items()]
    whole: Json = json.loads(json.dumps({
        "rows": {"unit-arm": rows, "arm": levels}, "tables": tables,
        "coverage": {"original": 30, "observed": 30, "usable": dict.fromkeys(NEEDS["D1"], 30),
                     "omissions": []},
        "checks": [{"check": c, "compared": n, "failed": 0} for c, n in zip(
            REGISTERED["deliverables"]["D1"]["checks"], [30, 30, 30, 30, 30, 30, 5, 5, 31])]}))
    return whole


def d1_mine(change: Callable[[Json], Any] = lambda files: None, protocol: Json = SIX) -> Json:
    files = d1_files(change)
    return A.body_d1(protocol, lambda key: files[key])


class TheResultOfD1(unittest.TestCase):
    def wrong(self, change: Callable[[Json], Any], mine: Optional[Json] = None) -> List[Json]:
        result = d1_body()
        change(result)
        return A.compare_result(SIX, "D1", result, mine or d1_mine())[1]

    def test_the_numbers_written_by_hand_agree(self) -> None:
        compared, wrong = A.compare_result(SIX, "D1", d1_body(), d1_mine())
        self.assertEqual(wrong, [])
        self.assertGreater(compared, 30 * 25)

    def test_one_wrong_cell_in_each_table_is_found(self) -> None:
        for table in d1_body()["tables"]:
            for part, value in (("value", 99), ("denominator", 99), ("column", "other"),
                                ("value", True)):
                with self.subTest(table, part=part, value=value):
                    self.assertTrue(self.wrong(lambda b: b["tables"][table][0].update({part: value})))
            with self.subTest(table, part="missing, twice, another"):
                self.assertTrue(self.wrong(lambda b: b["tables"][table].pop()))
                self.assertTrue(self.wrong(lambda b: b["tables"][table].append(b["tables"][table][0])))
                self.assertTrue(self.wrong(lambda b: b["tables"][table][0].update(unit=None)))

    def test_every_wrong_field_of_a_row_is_found(self) -> None:
        for field in d1_body()["rows"]["unit-arm"][16]:    # unit 4, S0
            with self.subTest(field):
                found = self.wrong(lambda b: b["rows"]["unit-arm"][16].update({field: [0]}))
                self.assertTrue(found)
                self.assertTrue(self.wrong(lambda b: b["rows"]["unit-arm"][16].pop(field)))

    def test_rows_coverage_checks_and_reconciliation(self) -> None:
        def row(b: Json) -> List[Json]:
            found: List[Json] = b["rows"]["unit-arm"]
            return found
        planted: Dict[str, Callable[[Json], Any]] = {
            "a missing row": lambda b: row(b).pop(3),
            "an extra row": lambda b: row(b).append({**row(b)[0], "unit": 7}),
            "a row twice": lambda b: row(b).append(row(b)[0]),
            "rows in another order": lambda b: row(b).reverse(),
            "a row of another level": lambda b: b["rows"].update(population=[]),
            "an arm": lambda b: b["rows"]["arm"].pop(),
            "a coverage count": lambda b: b["coverage"].update(observed=29),
            "a usable count": lambda b: b["coverage"]["usable"].update(exposure=29),
            "a requirement": lambda b: b["coverage"]["usable"].pop("exposure"),
            "an omission": lambda b: b["coverage"]["omissions"].append(
                {"key": [1, "S1"], "requirement": None, "field": None, "reason": "row absent"}),
            "a failed check": lambda b: b["checks"][2].update(failed=1),
            "a check that counts nothing": lambda b: b["checks"][2].update(compared=None),
            "a check": lambda b: b["checks"].pop(),
            "a reconciled list": lambda b: b["rows"]["arm"][1]["reconciliation"][3].update(
                computed=[10]),
            "not equal": lambda b: b["rows"]["arm"][1]["reconciliation"][3].update(equal=False),
            "a quantity": lambda b: b["rows"]["arm"][1]["reconciliation"].pop(),
            "another part": lambda b: b.update(other=[]),
            "no tables": lambda b: b.update(tables=None)}
        for name, change in planted.items():
            with self.subTest(name):
                self.assertTrue(self.wrong(change))
        self.assertTrue(A.compare_result(SIX, "D1", None, d1_mine())[1])

    def test_a_wrong_compared_of_any_check_is_found(self) -> None:
        for n in range(9):
            for off in (-1, 1):
                with self.subTest(check=n, off=off):
                    def change(b: Json) -> None:
                        b["checks"][n]["compared"] += off
                    self.assertEqual(len(self.wrong(change)), 1)

    def test_an_input_that_fails_a_check_is_a_mismatch_whatever_the_file_says(self) -> None:
        """Each derived field that T15 stores is reconciled, and is never the answer."""
        unit_4_s0 = 16
        changes: Dict[int, Json] = {
            0: {"first_recovery": 40}, 1: {"recovered": True}, 2: {"follow_up": 1},
            3: {"event_looks": 2}, 4: {"failed_decisions": [[80, "solve", 1]]}, 8: {"complete": False}}
        for n, change in changes.items():
            with self.subTest(check=n):
                mine = d1_mine(lambda files: files[METRICS][unit_4_s0].update(change))
                self.assertEqual([c["failed"] for c in mine["checks"]], [int(m == n) for m in range(9)])
                self.assertEqual(mine["rows"]["unit-arm"][16]["i"], 20)
                self.assertEqual(len(mine["rows"]["unit-arm"]), 30)
                self.assertTrue(A.compare_result(SIX, "D1", mine, mine)[1])
        mine = d1_mine(lambda files: files["final/results.json"]["recovery"][1].update(relapsed=4))
        self.assertTrue(A.compare_result(SIX, "D1", mine, mine)[1])

    def test_invalid_inputs_are_refused(self) -> None:
        def ends(files: Json, *new: int) -> None:
            for file in (METRICS, LOOKS):
                for look, end in zip(files[file][0]["looks"], new):
                    look["end"] = end
        for why, change in (
                ("do not increase", lambda f: ends(f, 160, 10, 640)),
                ("do not increase", lambda f: ends(f, 10, 160, 320)),
                ("failed look changes", lambda f: f[LOOKS][16]["looks"][1].update(failed="x")),
                ("failed look changes", lambda f: f[LOOKS][16]["looks"][6].update(failed="x")),
                ("another start", lambda f: f[METRICS][0].update(stream=9)),
                ("final set", lambda f: f["final/protocol.json"].update(set="validation"))):
            with self.subTest(why), self.assertRaisesRegex(A.Refused, why):
                d1_mine(change)

    def test_3699_keys(self) -> None:
        files = A.example()
        units = [(u, f"start {u % 30}") for u in range(740)]
        files["final/protocol.json"] = {
            "format": "raw", "set": "final", "looks": SCHEDULE, "units": [
                {"unit": u, "start": s, "stream": u, "arms": ARMS} for u, s in units],
            "starts": {f"start {n}": {"stratum": "E"} for n in range(30)}}
        both = [rows_of(u, s, a, CALM) for u, s in units for a in ARMS]
        files[METRICS], files[LOOKS] = [b[0] for b in both], [b[1] for b in both]
        del files[METRICS][7]                              # unit 1, S0-100; in the other file still
        mine = A.body_d1(REGISTERED, lambda key: files[key])
        self.assertEqual(mine, {"coverage": {
            "original": 3700, "observed": 3699, "usable": dict.fromkeys(NEEDS["D1"], 3699),
            "omissions": [{"key": (1, "S0-100"), "requirement": None, "field": None,
                           "reason": "row absent"}]}})
        given = A.Given({}, "", "", {}, {})                # no result file could be opened
        record, wrong = A.d1_audit(REGISTERED, lambda key: files[key], given)
        self.assertEqual(wrong, 1)
        self.assertEqual(set(record), set(REGISTERED["records"]["output"]))

    def make(self, change: Callable[[Json], Any] = lambda b: None) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name) / "tree"
        (Path(folder.name) / "scratch").mkdir()
        root.mkdir()
        result = d1_body()
        change(result)
        A.constructed(root, d1_files(), bodies={"d1": result}, change=six_units)
        return root

    def test_the_pass(self) -> None:
        def record(root: Path, name: str) -> Json:
            found: Json = json.loads((root / LOGS / name).read_bytes())
            return found
        names = next(p for p in REGISTERED["passes"] if p["key"] == "d1_audit")["records"]
        root = self.make()
        self.assertEqual(A.perform(root, "d1_audit", root.parent / "scratch"), 0)
        output = record(root, names["output"])
        self.assertEqual(output["values compared and mismatches"]["mismatches"], 0)
        self.assertEqual(output["its own coverage counts and the mismatches with the result file"][
            "counts"]["observed"], 30)
        self.assertEqual(len(record(root, names["run"])["the records preflight that was passed"]), 4)
        self.assertTrue((root / LOGS / names["completion"]).is_file())

        root = self.make(lambda b: b["rows"]["unit-arm"][0].update(i=10))
        self.assertEqual(A.perform(root, "d1_audit", root.parent / "scratch"), 1)
        self.assertEqual(len(record(root, "failed-1." + names["output"])[
            "its own coverage counts and the mismatches with the result file"]["mismatches"]), 1)
        self.assertFalse((root / LOGS / names["completion"]).exists())

    def test_the_header_and_the_earlier_report(self) -> None:
        root = self.make()
        path = root / "docs/thesis/results/t16a/d1_final.json"
        protocol, given = A.started(root, "d1_audit")
        load, whole = A.reader(root, protocol, given.entry), json.loads(path.read_bytes())
        for part, value in (("inputs", whole["header"]["inputs"][::-1]), ("commit", "x"),
                            ("inputs", whole["header"]["inputs"][:-1]), ("tools", {}),
                            ("schema_version", "1"), ("protocol_sha256", "0" * 64)):
            with self.subTest(part):
                path.write_bytes(A.canonical({**whole, "header": {**whole["header"], part: value}}))
                self.assertEqual(A.d1_audit(protocol, load, given)[1], 1)
        path.write_bytes(A.canonical(whole))
        (root / LOGS / "preflight.completion.json").unlink()
        A.git(root, "-c", "user.name=x", "-c", "user.email=x", "-c", "commit.gpgsign=false",
              "commit", "-qam", "x")
        with self.assertRaisesRegex(A.Refused, "preflight has no completion record"):
            A.started(root, "d1_audit")


# ── D2 and D3 ───────────────────────────────────────────────────────────────────────────────
#: 'R1:Goto/outcome:agent=A' and 'R1:Goto/outcome:at(B,handle_left)', and two streams whose order as
#: texts is the other one.
I1, I2 = SMALL["populations"]["D2"]["injections"]
OPEN = "CooperateOpen/outcome"


def bernoulli(name: str, then: str = "opened", other: str = "stuck") -> Json:
    return {"bernoulli": {"p": {"parameter": name}, "then": then, "else": other}}


def put(distribution: Json, case: str = OPEN + "#1") -> Json:
    return {"op": "set_distribution", "node": case.split("#")[0], "case": case,
            "distribution": distribution}


def narrow(atom: Json, case: str = "Goto/outcome#0") -> Json:
    return {"op": "narrow_case", "node": case.split("#")[0], "case": case, "atom": atom, "at": None}


def split(atom: Json, distribution: Json) -> Json:
    return {"op": "split_case", "node": OPEN, "case": OPEN + "#1", "atom": atom,
            "distribution": distribution}


def at(who: str, where: str) -> Json:
    return {"literal": {"name": "at", "args": [who, where]}, "positive": True}


def new(name: str) -> Json:
    return {"op": "add_parameter", "name": name, "prior": {"beta": ["1", "1"]}, "at": None, "note": ""}


CERTAIN = {"deterministic": "opened"}
PATCHES: Dict[str, List[Json]] = {
    "FIX1": [narrow({"equals": ["agent", "A"]})], "FIX2": [narrow(at("B", "handle_left"))],
    "CUT": [put(CERTAIN)], "BACK": [put(bernoulli("pull_success"))],
    "TIE": [put(bernoulli("shake_success"))], "CUTCUT": [put(CERTAIN), put({"deterministic": "stuck"})],
    "TWO": [new("q"), put(bernoulli("q", "wedge"), OPEN + "#0")],
    "SPLIT": [split(at("agent", "goal"), bernoulli("pull_success"))],
    "MERGE": [{"op": "merge_cases", "node": OPEN, "keep": OPEN + "#1", "drop": "@1.0"}]}
CONVERTS, TIES, FREE = REGISTERED["operation_kinds"]["derived"]
DERIVED = {"CUT": [CONVERTS], "CUTCUT": [CONVERTS], "TIE": [TIES, FREE]}
#: (injection, stream, arm): patches; statuses, the start first; step of first acquisition, losses,
#: gains, returned after a loss, further edits; end; incomplete.
HAND: Dict[Tuple[str, int, str], List[Any]] = {
    (I1, 2, "S"): ["FIX1 TWO", "010", 1, 1, 1, False, 1, "nothing better", NA],
    (I1, 2, "LS"): ["CUT BACK FIX1", "0001", 3, 0, 1, NA, 0, "no repair", NA],
    (I1, 2, "H"): ["FIX1 CUT BACK", "0101", 1, 1, 2, True, 2, "rounds used", NA],
    (I1, 10, "S"): ["FIX1 CUT BACK CUTCUT", "01010", 1, 2, 2, True, 3, "patch limit", NA],
    (I1, 10, "LS"): ["FIX1", "01", 1, 0, 1, NA, 0, "rounds used", NA],
    (I1, 10, "H"): ["", "0", NA, 0, 0, NA, NA, "incomplete", "no answer"],
    (I2, 2, "S"): ["FIX2 SPLIT MERGE", "0111", 1, 0, 1, NA, 2, "nothing better", NA],
    (I2, 2, "LS"): ["", "0", NA, 0, 0, NA, NA, "tests quiet", NA],
    (I2, 2, "H"): ["FIX2 TIE", "010", 1, 1, 1, False, 1, "rounds used", NA],
    (I2, 10, "S"): ["", "0", NA, 0, 0, NA, NA, "nothing better", NA],
    (I2, 10, "LS"): ["TIE", "00", NA, 0, 0, NA, NA, "tests quiet", NA],
    (I2, 10, "H"): ["CUT", "00", NA, 0, 0, NA, NA, "patch limit", NA]}
ROWS21 = ["equivalent", "not equivalent", "no applied patch"]
AT_END = ["equivalent at the end", "not equivalent at the end", "sum"]
PANEL = ["first-equivalent", "end-equivalent", "endpoint losses", "endpoint gains"]
#: The tables by arm. T2.5: over all four runs, over those equivalent at some step. T2.6: of the gains,
#: the losses and the breaking patches, whose numbers are `sizes`; a kind that is not named has none.
T14: Dict[str, Json] = {
    "S": {"T2.1": [[1, 2, 3], [0, 0, 0], [0, 1, 1]], "T2.2": [[1, 2, 3], [0, 1, 1]],
          "T2.3": {I1: [2, 0, 2, 0, 0], I2: [1, 1, 0, 0, 1]}, "[G]": [3, 1, 2, 0], "somewhere": 3,
          "T2.5": {"step of first acquisition: 1": [3, 3], "step of first acquisition: n/a": [1, 0],
                   "number of losses: 0": [2, 1], "number of losses: 1": [1, 1],
                   "number of losses: 2": [1, 1], "number of gains: 0": [1, 0],
                   "number of gains: 1": [2, 2], "number of gains: 2": [1, 1],
                   "returned after a loss: n/a": [2, 1], "returned after a loss: no": [1, 1],
                   "returned after a loss: yes": [1, 1], "equivalent at the end: no": [3, 2],
                   "equivalent at the end: yes": [1, 1], "applied patches: 0": [1, 0],
                   "applied patches: 2": [1, 1], "applied patches: 3": [1, 1],
                   "applied patches: 4": [1, 1], "further edits: 1": [1, 1],
                   "further edits: 2": [1, 1], "further edits: 3": [1, 1], "further edits: n/a": [1, 0]},
          "sizes": [4, 3, 2],
          "T2.6": {"group: narrow_case": [3, 0, 0], "group: set_distribution": [1, 1, 0],
                   "group: add_parameter + set_distribution": [0, 1, 1],
                   "group: set_distribution + set_distribution": [0, 1, 1],
                   "kind: narrow_case": [3, 0, 0], "kind: set_distribution": [1, 3, 2],
                   "kind: add_parameter": [0, 1, 1], f"derived kind: {CONVERTS}": [0, 2, 1]},
          "ends": {"nothing better": 3, "patch limit": 1}, "proposers": {"statistical": 9},
          "limits": [12, 0]},
    "LS": {"T2.1": [[1, 0, 1], [1, 1, 2], [0, 1, 1]], "T2.2": [[1, 0, 1], [1, 2, 3]],
           "T2.3": {I1: [1, 2, 0, 1, 0], I2: [0, 0, 0, 0, 1]}, "[G]": [1, 2, 0, 1], "somewhere": 2,
           "T2.5": {"step of first acquisition: 1": [1, 1], "step of first acquisition: 3": [1, 1],
                    "step of first acquisition: n/a": [2, 0], "number of losses: 0": [4, 2],
                    "number of gains: 0": [2, 0], "number of gains: 1": [2, 2],
                    "returned after a loss: n/a": [4, 2], "equivalent at the end: no": [2, 0],
                    "equivalent at the end: yes": [2, 2], "applied patches: 0": [1, 0],
                    "applied patches: 1": [2, 1], "applied patches: 3": [1, 1],
                    "further edits: 0": [2, 2], "further edits: n/a": [2, 0]},
           "sizes": [2, 0, 0], "T2.6": {"group: narrow_case": [2, 0, 0], "kind: narrow_case": [2, 0, 0]},
           "ends": {"no repair": 1, "rounds used": 1, "tests quiet": 2}, "proposers": {"LLM": 5},
           "limits": [3, 3]},
    "H": {"T2.1": [[1, 1, 2], [0, 1, 1], [0, 1, 1]], "T2.2": [[1, 1, 2], [0, 2, 2]],
          "T2.3": {I1: [1, 1, 0, 0, 1], I2: [1, 0, 1, 0, 0]}, "[G]": [2, 1, 1, 9], "somewhere": 2,
          "T2.5": {"step of first acquisition: 1": [2, 2], "step of first acquisition: n/a": [2, 0],
                   "number of losses: 0": [2, 0], "number of losses: 1": [2, 2],
                   "number of gains: 0": [2, 0], "number of gains: 1": [1, 1],
                   "number of gains: 2": [1, 1], "returned after a loss: n/a": [2, 0],
                   "returned after a loss: no": [1, 1], "returned after a loss: yes": [1, 1],
                   "equivalent at the end: no": [3, 1], "equivalent at the end: yes": [1, 1],
                   "applied patches: 0": [1, 0], "applied patches: 1": [1, 0],
                   "applied patches: 2": [1, 1], "applied patches: 3": [1, 1],
                   "further edits: 1": [1, 1], "further edits: 2": [1, 1], "further edits: n/a": [2, 0]},
          "sizes": [3, 2, 1],
          "T2.6": {"group: narrow_case": [2, 0, 0], "group: set_distribution": [1, 2, 1],
                   "kind: narrow_case": [2, 0, 0], "kind: set_distribution": [1, 2, 1],
                   f"derived kind: {CONVERTS}": [0, 1, 0], f"derived kind: {TIES}": [0, 1, 1],
                   f"derived kind: {FREE}": [0, 1, 1]},
          "ends": {"incomplete": 1, "patch limit": 1, "rounds used": 2},
          "proposers": {"statistical": 3, "LLM + statistical": 3}, "limits": [12, 3]}}
DOCUMENTS = {x.start.id: x.document for x in door_injections("wedge")}


def text_of(name: str) -> str:
    return json.dumps(PATCHES[name], sort_keys=True, separators=(",", ":"))


def proposers(arm: str, n: int) -> List[str]:
    return ["LLM"] if arm == "LS" else ["statistical", "LLM"] if arm == "H" and n == 0 else ["statistical"]


def t14_protocol(protocol: Json) -> None:
    protocol["populations"]["D2"]["streams"] = [2, 10]
    protocol["reconciliation"]["T14"]["values"] = {"S": 1, "LS": 2, "H": 1}
    protocol["reconciliation"]["G"]["values"] = {a: T14[a]["[G]"] for a in T14}


WEDGES = A.small(REGISTERED)
t14_protocol(WEDGES)


def t14_files(change: Callable[[Json], Any] = lambda raw: None,
              hand: Optional[Dict[Any, List[Any]]] = None) -> Json:
    """`example()` with the runs of `HAND`. The digests are those of `tests.t13_eval.rebuild`, which the
    audit does not use."""
    files = A.example()
    texts, runs = [text_of(n) for n in PATCHES], []
    documents: List[str] = []
    keys = [(i, s) for i in (I1, I2) for s in (2, 10)]
    for (injection, stream, arm), (names, _, _, _, _, _, _, end, incomplete) in (hand or HAND).items():
        names = names.split()
        own = [t13_eval.digest(t13_eval.rebuild(DOCUMENTS[injection], [text_of(x) for x in names[:n]]))
               for n in range(1, len(names) + 1)]
        where = [list(PATCHES).index(n) for n in names]
        steps = [{"proposers": proposers(arm, n), "pool": 7, "preference": "canonical JSON", "tied": 4,
                  "one class": False, "applied": 1, "group": [0, w]} for n, w in enumerate(where)]
        runs.append([keys.index((injection, stream)), arm, where,
                     list(range(len(documents), len(documents) + len(own))), steps, [], end, False,
                     None if incomplete == NA else incomplete, 0])
        documents += own
    files[WEDGE]["raw"] = {"rows": [["mandatory, 20 episodes", i, f"stream {s}", 20, s, 20]
                                    for i, s in keys], "run columns": A.COLUMNS, "runs": runs,
                           "texts": texts, "documents": documents}
    files = json.loads(json.dumps(files))
    change(files[WEDGE]["raw"])
    return files


def rebuilt(key: Tuple[str, int, str]) -> List[str]:
    """The digests of a run, the start first."""
    names = HAND[key][0].split()
    return [t13_eval.digest(t13_eval.rebuild(DOCUMENTS[key[0]], [text_of(x) for x in names[:n]]))
            for n in range(len(names) + 1)]


def cell(value: Any, among: int, **name: Any) -> Json:
    return {**name, "value": value, "denominator": among}


def covered(name: str, n: int) -> Json:
    return {"original": n, "observed": n, "usable": dict.fromkeys(NEEDS[name], n), "omissions": []}


def coverage_table(name: str, n: int) -> List[Json]:
    return [cell(v, n, column=c, over="expected keys") for c, v in (
        ("original", n), ("observed", n), *((f"usable: {x}", n) for x in NEEDS[name]),
        *((f"omissions: {r}", 0) for r in A.ORDER))]


def d2_body() -> Json:
    """The result that `t14_files()` deserves, from the numbers written by hand above."""
    runs, patches = [], []
    for key, (said, marks, acquired, losses, gains, returned, further, end, incomplete) in HAND.items():
        names, known = said.split(), [m == "1" for m in marks]
        where = dict(zip(("injection", "stream", "arm"), key))
        runs.append({
            **where, "applied_patches": [PATCHES[n] for n in names],
            "document_digests": rebuilt(key)[1:], "digests_checked": len(names),
            "start_status": known[0], "status_after_every_patch": known[1:], "end_status": known[-1],
            "first_status": known[1] if names else NA, "first_acquisition": acquired,
            "number_of_losses": losses, "number_of_gains": gains, "returned_after_a_loss": returned,
            "proposers_of_each_patch": [proposers(key[2], n) for n in range(len(names))] or NA,
            "further_edits": further, "end_reason": end, "incomplete": incomplete})
        for n, name in enumerate(names, 1):
            change = {"01": "gain", "10": "loss"}.get(marks[n - 1:n + 1])
            patches.append({**where, "step": n, "kinds_at_every_gain_and_loss": {
                "change": change, "group": [x["op"] for x in PATCHES[name]]} if change else NA,
                "derived_kinds_at_every_gain_and_loss": DERIVED.get(name, []) if change else NA})
    tables: Dict[str, List[Json]] = {f"T2.{n}": [] for n in range(1, 8)}
    levels = []
    kinds = [*(f"kind: {k}" for k in REGISTERED["operation_kinds"]["closed_list"]),
             *(f"derived kind: {k}" for k in (CONVERTS, TIES, FREE))]
    for arm, t in T14.items():
        for table in ("T2.1", "T2.2"):
            tables[table] += [cell(v, 4, arm=arm, row=r, column=c, over="200 runs")
                              for r, line in zip(ROWS21, t[table]) for c, v in zip(AT_END, line)]
        tables["T2.3"] += [cell(v, 2, arm=arm, injection=i, column=c, over="20 runs")
                           for i, line in t["T2.3"].items()
                           for c, v in zip([*PANEL, "no applied patch"], line)]
        first, end, losses, gains = (sum(t["T2.3"][i][n] for i in (I1, I2)) for n in range(4))
        counts = [first, end, losses, gains]
        for q, v, g in zip(PANEL, counts, t["[G]"]):
            tables["T2.4"] += [cell(x, 4, arm=arm, row=q, column=c, over="200 runs") for c, x in (
                ("computed", v), ("figure of [G]", g), ("equal", int((arm, q) != ("H", "endpoint gains"))))]
        for row, pair in t["T2.5"].items():
            tables["T2.5"] += [cell(v, n, arm=arm, row=row, column="runs", over=over) for v, n, over in zip(
                pair, (4, t["somewhere"]), ("200 runs", "runs equivalent at any step"))]
        for row in dict.fromkeys([*t["T2.6"], *kinds]):
            tables["T2.6"] += [cell(v, n, arm=arm, row=row, column=c, over=over) for v, n, c, over in zip(
                t["T2.6"].get(row, [0, 0, 0]), t["sizes"],
                ("gains", "losses", "endpoint losses, by the breaking patch"),
                ("the gains", "the losses", "the endpoint losses"))]
        tables["T2.7"] += [cell(t["ends"].get(r, 0), 4, arm=arm, row=f"end: {r}", column="runs",
                                over="200 runs") for r in ENDS]
        tables["T2.7"] += [cell(v, sum(t["proposers"].values()), arm=arm, row=f"proposers: {who}",
                                column="applied patches", over="applied patches")
                           for who, v in t["proposers"].items()]
        tables["T2.7"] += [{"arm": arm, "row": f"at most: {what}", "column": "the limits of the arm",
                            "value": v} for what, v in zip(("patches", "rounds"), t["limits"])]
        same = {PANEL[0]: first, PANEL[2]: losses, PANEL[3]: gains,
                "equivalent runs with no applied patch": 0, PANEL[1]: end, "holds": True}
        levels.append({"arm": arm, "identity": {
            "after the first applied patch": same, "first model = start": same}, "reconciliation": [
            {"quantity": "verified count: end-equivalent", "computed": end, "registered": end,
             "equal": True}, *({"quantity": f"[G]: {q}", "computed": v, "registered": g, "equal": v == g}
                               for q, v, g in zip(PANEL, counts, t["[G]"]))]})
    tables["T2.8"] = coverage_table("D2", 12)
    whole: Json = json.loads(json.dumps({
        "rows": {"run": runs, "patch": patches, "arm": levels}, "tables": tables,
        "coverage": covered("D2", 12), "checks": [
            {"check": c, "compared": n, "failed": 0} for c, n in zip(
                REGISTERED["deliverables"]["D2"]["checks"], (12, 20, 12, 3, 3, 20))]}))
    return whole


def d3_body() -> Json:
    """Stream 10 of the first injection matches the description in its fourth patch; stream 2, which
    comes before it, is an endpoint loss that does not."""
    names, digests = ["FIX1", "CUT", "BACK", "CUTCUT"], rebuilt((I1, 10, "S"))
    twice = ["set_distribution", "set_distribution"]
    lost: Json = {"over": "the endpoint losses of arm S", "denominator": 2}
    runs = [{"row": r, "column": c, "value": v, **lost} for r, pair in (
        ("step 1, match", (1, 1)), ("step 2, fallback", (0, 0)),
        ("step 3, empty population", (0, 0)), ("step 4, missing histories", (0, 0)))
        for c, v in zip(("runs", "chosen"), pair)]
    runs += [{"injection": I1, "row": r, "column": c, "value": v, **lost} for r, line in (
        ("stream 2, patch 2", (1, 1, 0)), ("stream 10, patch 4", (1, 1, 1)))
        for c, v in zip(("runs", "competes", "chosen"), line)]
    trace = [("start", digests[0], False, NA, NA, NA, False), *(
        (f"patch {n}", digests[n], n in (1, 3), 2 if n == 4 else 1, ["narrow_case", "set_distribution", "set_distribution",
                                 "set_distribution + set_distribution"][n - 1],
         CONVERTS if n in (2, 4) else "none", n == 4) for n in range(1, 5))]
    whole: Json = json.loads(json.dumps({
        "rows": {
            "selection": [{"which_case": "described case found", "population": 2,
                           "matches_of_step_1": [[I1, 10]], "frequency_of_kinds": NA, "chosen_kind": NA,
                           "selected_run": [I1, 10]}],
            "run of the population": [
                {"injection": I1, "stream": 2, "breaking_patch_of_every_run": {
                    "step": 2, "group": ["add_parameter", "set_distribution"], "derived kinds": [],
                    "earlier crossings": []}},
                {"injection": I1, "stream": 10, "breaking_patch_of_every_run": {
                    "step": 4, "group": twice, "derived kinds": [CONVERTS], "earlier crossings": [2]}}],
            "step": [{"step": n, "chain_of_documents": digests[n], "applied_patches":
                      PATCHES[names[n - 1]] if n else NA, "status_after_every_patch": n in (1, 3)}
                     for n in range(5)],
            "selected run": [{"injection": I1, "stream": 10, "breaking_patch": 4,
                              "kinds_and_derived_kinds": {"group": twice, "derived kinds": [CONVERTS]},
                              "earlier_crossings": [2], "end_reason": "patch limit"}],
            "breaking step": [{
                "step": 4, "tied": 4, "one_class": False, "tie_group": [
                    PATCHES["FIX1"], PATCHES["CUTCUT"]], "applied_member": 1, "pool_size": 7,
                "preference": "canonical JSON", "proposers": ["statistical"],
                "scores_of_the_step": "U", "rank_among_the_candidates": "U"}]},
        "tables": {"T3.1": runs, "T3.2": [
            {"row": r, "column": c, "over": "the applied patches of the run", "value": v}
            for r, *line in trace for c, v in zip(
                ("digest", "status", "operations", "kinds", "derived kinds", "breaking"), line)],
            "T3.3": coverage_table("D3", 4)},
        "coverage": covered("D3", 4), "checks": [
            {"check": c, "compared": n, "failed": 0} for c, n in zip(
                REGISTERED["deliverables"]["D3"]["checks"], (2, 5, 2, 0))]}))
    return whole


def t14_mine(name: str, change: Callable[[Json], Any] = lambda raw: None) -> Json:
    files = t14_files(change)
    return {"D2": A.body_d2, "D3": A.body_d3}[name](WEDGES, lambda key: files[key])


class TheResultsOfT14(unittest.TestCase):
    mine: Dict[str, Json]
    written: Dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.mine = {name: t14_mine(name) for name in ("D2", "D3")}
        cls.written = {"D2": json.dumps(d2_body()), "D3": json.dumps(d3_body())}

    def body(self, name: str) -> Json:
        found: Json = json.loads(self.written[name])
        return found

    def wrong(self, name: str, change: Callable[[Json], Any]) -> List[Json]:
        result = self.body(name)
        change(result)
        return A.compare_result(WEDGES, name, result, self.mine[name])[1]

    def test_the_numbers_written_by_hand_agree(self) -> None:
        for name in self.mine:
            with self.subTest(name):
                self.assertEqual(self.wrong(name, lambda b: None), [])

    def test_one_wrong_cell_in_each_table_is_found(self) -> None:
        for name in self.mine:
            for table in self.body(name)["tables"]:
                def first(b: Json) -> Json:
                    found: Json = b["tables"][table][0]
                    return found
                for change in (lambda b: first(b).update(value=99), lambda b: first(b).update(column="x"),
                               lambda b: first(b).update(denominator=99), lambda b: first(b).update(unit=1),
                               lambda b: b["tables"][table].pop(),
                               lambda b: b["tables"][table].append(first(b))):
                    with self.subTest(table):
                        self.assertTrue(self.wrong(name, change))

    def test_every_wrong_field_of_a_row_is_found(self) -> None:
        for name in self.mine:
            for level, rows in self.body(name)["rows"].items():
                for field in rows[-1]:
                    with self.subTest(level, field=field):
                        self.assertTrue(self.wrong(
                            name, lambda b: b["rows"][level][-1].update({field: "other"})))
                        self.assertTrue(self.wrong(name, lambda b: b["rows"][level][-1].pop(field)))

    def test_rows_coverage_and_checks(self) -> None:
        for name in self.mine:
            for level in self.body(name)["rows"]:
                with self.subTest(level):
                    self.assertTrue(self.wrong(name, lambda b: b["rows"][level].pop()))
                    self.assertTrue(self.wrong(name, lambda b: b["rows"][level].append(
                        {**b["rows"][level][0], "stream": 11, "step": 9, "arm": "L"})))
                    self.assertTrue(self.wrong(name, lambda b: b["rows"].pop(level)))
            for change in (lambda b: b["coverage"].update(observed=1),
                           lambda b: b["coverage"]["usable"].update(coverage=1),
                           lambda b: b["checks"][1].update(compared=1),
                           lambda b: b["checks"][3].update(failed=1), lambda b: b["checks"].pop()):
                with self.subTest(name):
                    self.assertTrue(self.wrong(name, change))

        def another(b: Json) -> None:                      # the endpoint loss that comes first
            b["rows"]["selection"][0]["selected_run"] = [I1, 2]
        self.assertEqual(len(self.wrong("D3", another)), 1)

    def test_a_verified_count_that_differs_is_a_mismatch_and_a_figure_of_g_is_not(self) -> None:
        files, other = t14_files(), json.loads(json.dumps(WEDGES))
        other["reconciliation"]["T14"]["values"]["LS"] = 3
        mine = A.body_d2(other, lambda key: files[key])
        self.assertEqual([c["failed"] for c in mine["checks"]], [0, 0, 0, 0, 1, 0])
        self.assertEqual(len(A.compare_result(other, "D2", mine, mine)[1]), 2)
        self.assertEqual(A.compare_result(WEDGES, "D2", self.mine["D2"], self.mine["D2"])[1], [])

    def test_rows_that_are_malformed(self) -> None:
        for why, change in (
                ("join missing", lambda raw: raw["runs"][0].__setitem__(2, [0, 99])),
                ("join missing", lambda raw: raw["runs"][0].__setitem__(3, [0, -1])),
                ("join missing", lambda raw: raw["runs"][0].__setitem__(3, [0])),
                ("row twice", lambda raw: raw["runs"].append(raw["runs"][0])),
                ("row twice", lambda raw: raw["runs"].append([0, "S"])),
                ("row absent", lambda raw: raw["runs"].pop(0))):
            for name in self.mine:
                with self.subTest(why, name=name):
                    mine = t14_mine(name, change)
                    self.assertEqual(set(mine), {"coverage"})
                    self.assertEqual([x["reason"] for x in mine["coverage"]["omissions"]], [why])
                    record, wrong = A.result_audit(WEDGES, A.Given({}, "", "", {}, {}), name, mine)
                    self.assertEqual(wrong, 1)

        def operation(raw: Json) -> None:
            raw["texts"][list(PATCHES).index("TWO")] = '[{"op":"add_everything"}]'
        for why, change in (
                ("names no row", lambda raw: raw["runs"].append([-1, *raw["runs"][0][1:]])),
                ("unknown arm", lambda raw: raw["runs"].append([0, "X", *raw["runs"][0][2:]])),
                ("stored digest", lambda raw: raw["documents"].__setitem__(1, A.mark("other"))),
                ("closed list", operation),
                ("not before it", lambda raw: raw["texts"].__setitem__(0, text_of("MERGE"))),
                ("an end", lambda raw: raw["runs"][0].__setitem__(6, "no change"))):
            with self.subTest(why), self.assertRaisesRegex(A.Refused, why):
                t14_mine("D2", change)

    def test_the_form_of_the_raw_file_is_that_of_its_writer(self) -> None:
        which = next(k for k, file in t14_runs.RAW.items() if file == "final_wedge.json")
        files = t14_files()
        files[WEDGE].update(format=t14_runs.FORMAT, set=which)
        self.assertEqual(A.body_d2(WEDGES, lambda key: files[key]), self.mine["D2"])
        self.assertIn(A.STAGE, t14_runs.STAGES)
        for other in ({"set": "A"}, {"set": "b"}, {"format": "t14"}):
            wrong = {**files, WEDGE: {**files[WEDGE], **other}}
            with self.assertRaisesRegex(A.Refused, "the format and the set"):
                A.body_d2(WEDGES, lambda key: wrong[key])

    def test_a_start_that_is_not_the_listed_one(self) -> None:
        files = t14_files()
        files["t14/protocol.json"]["starts"]["A"][0]["sha256"] = A.mark("other")
        for name, body, failed in (("D2", A.body_d2, [6, 0, 0, 0, 0, 0]), ("D3", A.body_d3, [0, 1, 0, 0])):
            mine = body(WEDGES, lambda key: files[key])
            self.assertEqual([c["failed"] for c in mine["checks"]], failed)
            self.assertTrue(A.compare_result(WEDGES, name, mine, mine)[1])

    def test_the_derived_kinds(self) -> None:
        lone = put(bernoulli("shake_success"))
        widen = {"op": "widen_case", "node": "Goto/outcome", "case": "Goto/outcome#0",
                 "atom": {"equals": ["place", "handle_right"]}}
        put_back = narrow({"equals": ["place", "handle_right"]})
        goal = split(at("agent", "goal"), bernoulli("shake_success"))
        for before, last, expected in (
                ([], [lone], [TIES, FREE]), ([], [put(CERTAIN)], [CONVERTS]),
                ([], [put(bernoulli("pull_success"))], []),     # the case itself is no other one
                ([], [new("q"), put(bernoulli("q")), put(bernoulli("q"), OPEN + "#0")], []),
                ([[new("q")]], [put(bernoulli("q")), put(bernoulli("q"), OPEN + "#0")], [TIES, FREE]),
                ([], [put(bernoulli("jam_prior"))], [TIES, FREE]),                  # the hidden prior
                ([], [goal], [TIES]),                           # a dependency that is new
                ([[widen]], [lone], [TIES, FREE]),
                ([[widen]], [put_back, lone], [TIES, FREE]),     # one of the start, not of before
                ([], [goal, put(CERTAIN, OPEN + "#1")], [CONVERTS, TIES]),
                # By the letter of the rule: the operation ties, though its case is then made certain.
                ([], [goal, {**put(CERTAIN), "case": "new:0"}], [CONVERTS, TIES]),
                ([], [narrow({"equals": ["agent", "A"]})], [])):
            with self.subTest(expected, last=last):
                lineages = [patch.open_lineage(DOCUMENTS[I1])]
                for operations in (*before, last):
                    lineages.append(patch.commit(lineages[-1], patch.apply(
                        lineages[-1], [patch.operation_from_json(x) for x in operations]),
                        patch.PatchStamp("x", "x")))
                self.assertEqual(A.derived_kinds(last, *lineages[-2:]), expected)

    def test_an_equivalent_start(self) -> None:
        runs = [made(I1, 2, "1"), made(I1, 10, "101", ["add_effect"], ["add_case"])]
        level = A.arm_d2(WEDGES, "S", runs)
        self.assertEqual([list(x.values()) for x in level["identity"].values()],
                         [[0, 0, 1, 1, 2, True], [1, 0, 1, 0, 2, True]])
        row = A.rows_d2(runs[1])[0]
        self.assertEqual([row[k] for k in ("first_acquisition", "further_edits", "number_of_losses",
                                           "returned_after_a_loss")], [0, 2, 1, True])

    def make(self, last: str, change: Callable[[Json], Any] = lambda b: None) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name) / "tree"
        (Path(folder.name) / "scratch").mkdir()
        root.mkdir()
        bodies = {"d2": self.body("D2"), "d3": self.body("D3")}
        change(bodies)
        A.constructed(root, t14_files(), bodies=bodies, last=last, change=t14_protocol)
        return root

    def test_the_passes(self) -> None:
        def nothing(bodies: Json) -> None:
            pass
        cases: List[Tuple[str, Callable[[Json], Any], int]] = [
            ("d2", nothing, 0), ("d3", nothing, 0),
            ("d2", lambda b: b["d2"]["tables"]["T2.6"][0].update(value=9), 1),
            ("d3", lambda b: b["d3"]["rows"]["selection"][0].update(chosen_kind="add_case"), 1),
            ("d3", lambda b: b["d2"]["tables"]["T2.1"][1].update(value=3), 1)]    # of S, T2.1
        for last, change, code in cases:
            with self.subTest(last, code=code):
                root, key = self.make(last, change), f"{last}_audit"
                self.assertEqual(A.perform(root, key, root.parent / "scratch"), code)
                self.assertEqual((root / LOGS / f"{key}.completion.json").is_file(), code == 0)
                record = json.loads((root / LOGS / f"{'failed-1.' * code}{key}.output.json").read_bytes())
                self.assertEqual(record["values compared and mismatches"]["mismatches"], code)
                self.assertEqual("selection agree" in record["what was compared"], last == "d3")
                self.assertEqual(record["the sentence of the limit"],
                                 REGISTERED["records"]["limit_sentence"])

    def test_d3_waits_for_the_audit_of_d2(self) -> None:
        root = self.make("d3")
        (root / LOGS / "d2_audit.completion.json").unlink()
        A.git(root, "-c", "user.name=x", "-c", "user.email=x", "-c", "commit.gpgsign=false",
              "commit", "-qam", "x")
        with mock.patch.object(A, "records_preflight", return_value=[]):
            self.assertEqual(A.perform(root, "d3_audit", root.parent / "scratch"), 1)
        run = json.loads((root / LOGS / "failed-1.d3_audit.run.json").read_bytes())
        self.assertIn("d2_audit has no completion record", json.dumps(run))


def made(injection: str, stream: int, marks: str, *groups: List[str], node: str = "Goto/outcome") -> A.Run:
    """A run from its statuses, the start first, and the kinds of its patches; each operation is on
    `node` and has a deterministic distribution."""
    steps = [A.Step(json.dumps([{"op": k, "node": node, "distribution": CERTAIN} for k in g]), g, [],
                    A.mark("x"), m == "1", {"proposers": []}) for g, m in zip(groups, marks[1:])]
    return A.Run((injection, stream, "S"), marks[0] == "1", A.mark("x"), steps)


FOUR = REGISTERED["selection_D3"]["step_1_match"]["injections"]
OTHER_INJECTION = REGISTERED["populations"]["D2"]["injections"][5]
Lost = Tuple[str, int, List[str]]


class TheSelection(unittest.TestCase):
    def chosen(self, *runs: Any, missing: Sequence[Any] = ()) -> A.Choice:
        return A.select(REGISTERED, {**{r.key[:2]: r for r in runs}, **dict.fromkeys(missing)})

    def lost(self, injection: str, stream: int, *group: str, node: str = "Goto/outcome") -> A.Run:
        return made(injection, stream, "010", ["narrow_case"], list(group), node=node)

    def test_a_match_is_taken_in_the_order_of_the_harness_and_of_the_numbers(self) -> None:
        early = self.lost(FOUR[0], 1, "add_effect")          # of the population, without a match
        for first, second in (((FOUR[1], 2), (FOUR[1], 10)), ((FOUR[1], 19), (FOUR[2], 0))):
            runs = [self.lost(*where, "add_case", node=OPEN) for where in (second, first)]
            found = self.chosen(*runs, early).row
            self.assertEqual([found[k] for k in (
                "which_case", "population", "matches_of_step_1", "frequency_of_kinds", "selected_run")],
                ["described case found", 3, [list(first), list(second)], NA, list(first)])

    def test_what_is_no_match(self) -> None:
        for run in (self.lost(OTHER_INJECTION, 0, "add_case", node=OPEN), self.lost(FOUR[0], 0, "add_case"),
                    self.lost(FOUR[0], 0, "restore_case", node=OPEN)):
            self.assertEqual(self.chosen(run).row["which_case"], "no exact match, fallback used")

    def test_the_fallback_counts_runs_and_breaks_a_tie_by_the_closed_list(self) -> None:
        runs = [self.lost(OTHER_INJECTION, 3, "add_parameter", "add_effect", "add_effect", "add_effect"),
                self.lost(OTHER_INJECTION, 2, "add_parameter", "add_case"),
                self.lost(OTHER_INJECTION, 10, "add_parameter", "add_case", "add_effect")]
        chosen = self.chosen(*runs)
        frequency = chosen.row["frequency_of_kinds"]
        self.assertEqual({k: list(x.values()) for k, x in frequency.items() if x["runs"]}, {
            "add_case": [2, True], "add_effect": [2, True], "add_parameter": [3, False]})
        self.assertEqual(len(frequency), 22)
        self.assertEqual([chosen.row["chosen_kind"], chosen.row["selected_run"]],
                         ["add_case", [OTHER_INJECTION, 2]])
        cells = {(x["row"], x["column"]): x["value"] for x in A.tables_d3(
            chosen, covered("D3", 200))["T3.1"]}
        self.assertEqual(len(cells), 8 + 3 * 3 + 3 * 22)
        for key, value in {("step 1, match", "runs"): 0, ("step 2, fallback", "runs"): 3,
                           ("step 2, fallback", "chosen"): True, ("kind: add_case", "chosen"): True,
                           ("kind: add_effect", "chosen"): False, ("kind: add_parameter", "runs"): 3,
                           ("kind: add_parameter", "competes"): False,
                           ("stream 2, patch 2", "chosen"): True}.items():
            self.assertEqual(cells[key], value)

    def test_two_crossings(self) -> None:
        run = made(FOUR[0], 0, "0101001", *[["add_case"]] * 6)
        self.assertFalse(run.endpoint_loss())
        run = made(FOUR[0], 0, "0101000", *[["add_case"]] * 6)
        self.assertEqual(A.at_break(run), {"step": 4, "group": ["add_case"], "derived kinds": [],
                                           "earlier crossings": [2]})

    def test_no_case(self) -> None:
        late = made(FOUR[0], 0, "0010", *[["add_case"]] * 3)     # lost, and not after its first patch
        chosen = self.chosen(late, made(FOUR[0], 1, "01", ["add_case"]), made(FOUR[0], 2, "1"))
        self.assertEqual([chosen.row[k] for k in ("which_case", "population", "selected_run")],
                         ["no case", 0, NA])
        found = A.result_d3(WEDGES, chosen, covered("D3", 3), {})
        self.assertEqual([len(x) for x in found["rows"].values()], [1, 0, 0, 0, 0])
        self.assertEqual(found["tables"]["T3.2"], [])

    def test_missing_histories(self) -> None:
        self.assertEqual(self.chosen(missing=[(FOUR[0], 0), (FOUR[0], 1)]).row["which_case"], "defined gap")
        match, other = self.lost(FOUR[1], 5, "add_case", node=OPEN), self.lost(FOUR[1], 5, "add_case")
        none = made(FOUR[1], 5, "01", ["add_case"])
        for run, missing, stands in (
                (match, (FOUR[1], 6), True), (match, (FOUR[0], 19), False), (match, (FOUR[1], 4), False),
                (other, (FOUR[1], 6), False), (none, (OTHER_INJECTION, 6), False)):
            with self.subTest(missing=missing, stands=stands):
                if stands:
                    self.assertEqual(self.chosen(run, missing=[missing]).row["selected_run"], [FOUR[1], 5])
                else:
                    with self.assertRaisesRegex(A.Refused, "could change the selection"):
                        self.chosen(run, missing=[missing])

    def test_a_breaking_patch_of_parameters_alone_stops_the_selection(self) -> None:
        match = self.lost(FOUR[0], 0, "add_case", node=OPEN)
        for group in (["add_parameter"], ["remove_parameter", "add_parameter"]):
            with self.assertRaisesRegex(A.Refused,
                                        rf"no competing kind: \['{re.escape(FOUR[1])}', 3, 'S'\], patch 2, "
                                        rf"{re.escape(str(group))}, statuses \[False, True, False\]$"):
                self.chosen(match, self.lost(FOUR[1], 3, *group))


# ── D4 ──────────────────────────────────────────────────────────────────────────────────────
#: `Press(x)` does nothing at the start; the repair adds `up`, so the label kept stands on 'else'.
DARK = toy([([], one("down"))], [([], one("lo"))], {"h": ("1", "1")}, "h")
NODE, SIGNAL = "Press/outcome", "Press/observation/signal"
RELAX = (patch.AddParameter("learned_1", BetaPrior(Fraction(1), Fraction(1))),
         patch.SetDistribution(NODE, NODE + "#0", Bernoulli("learned_1", "up", "down")))
SPLIT = (patch.SplitCase(NODE, NODE + "#0", LiftedLiteral(Predicate(PredicateName("soft"), ("x",))),
                         Deterministic("up")),)
TIE = (patch.SetDistribution(SIGNAL, SIGNAL + "#0", Bernoulli("learned_1", "hi", "lo")),)
SOFT_I, LIT_I, LIT_J = ["soft", ["i"]], ["lit", ["i"]], ["lit", ["j"]]


def pressed(pre: List[Any], post: List[Any], symbol: str = "lo") -> List[Any]:
    return ["step", pre, "Press(i)", post, [symbol]]


#: 2 gives the label kept, 3 and 5 the one added, 4 both, 6 neither; 5 says `hi`, 7 is from a goal
#: state, 8 is no initial state.
RECORDS = [["initial", [SOFT_I]], ["initial", []], pressed([], []), pressed([], [LIT_I]),
           pressed([LIT_I], [LIT_I]), pressed([SOFT_I], [LIT_I, SOFT_I], "hi"), pressed([], [LIT_J]),
           pressed([LIT_I, LIT_J], [LIT_I, LIT_J]), ["initial", [LIT_I]]]
HOME = "OSError: /" + "home/x"
Step = Tuple[Any, ...]


def key_of(operations: Sequence[Any]) -> str:
    return json.dumps([patch.operation_to_json(o) for o in operations], sort_keys=True,
                      separators=(",", ":"))


class Looks:
    """The looks of a unit from what each publishes or, when it fails, had decided."""

    def __init__(self) -> None:
        self.bench = changes.Bench(DARK)
        self.log: Tuple[changes.Event, ...] = ()
        self.made: List[Json] = []

    def head(self, more: Sequence[changes.Event] = ()) -> Any:
        return self.bench.project(self.log + tuple(more))

    def event(self, before: Sequence[changes.Event], step: Step) -> changes.Event:
        number, (what, *rest) = len(self.log) + len(before), step
        if what in ("status", "withdrawal"):
            if what == "status":
                return changes.Event(number, what, 0, 0, refers=rest[0], status=rest[1])
            return changes.Event(number, what, 0, 0, refers=rest[0], category="W", details=json.dumps(
                dict.fromkeys(("document", "before", "status_before", "warranted_by",
                               "explained_by_rest"))))
        operations, others = rest
        head = self.head(before)
        mine, document = key_of(operations), A.mark("after")
        details = {"before": 2, "after": 0, "explains": ["r"], "tied": others and [mine, *others],
                   "document": document} if what != "T" else {
            "ledger": A.mark("ledger"), "groups_needed": [], "document": document, "tied": [],
            "entries": [{"weight": "1/7", "start": 0, "source": "sweep", "slot": None,
                         "log_ratio": "4.500000000"}],
            "equivalent": [{"operations": k, "document": document, "qualifies": q,
                            "planning": "refused: " + HOME} for k, q in [(mine, True), *others]]}
        return changes.Event(number, "change", 0, 0, details=json.dumps(details), **changes.stated(
            head, what, operations, patch.apply(head.lineage, operations)))

    def look(self, end: int, window: List[List[int]], *steps: Step, failed: bool = False) -> "Looks":
        before = self.head()
        events: List[changes.Event] = []
        for step in steps:
            events.append(self.event(events, step))
        documents = [self.head(events[:n + 1]).document() for n in range(len(events))]
        bodies = [e.to_json() for e in events]
        if not failed:
            self.log += tuple(events)
        self.made.append({
            "end": end, "window": window, "status": "consistent", "events": bodies,
            "document": self.head().document(), "failed": "solve: " + HOME if failed else None,
            "stage": "solve" if failed else None, "decided": {
                "head": A.sealed(before.document()), "events": bodies,
                "documents": [A.sealed(d) for d in documents]} if failed else None})
        return self


def unit_35() -> Looks:
    """An attempted repair off the schedule; the repair with a split; the split taken back, which is
    the recovery."""
    return Looks().look(10, [[0, 1], [2, 2]]).look(30, [[3, 1]], ("F1", RELAX, ["x"]), failed=True) \
        .look(40, [[4, 1], [5, 3], [6, 1]], ("F1", RELAX, ["x"]), ("T", SPLIT, [])) \
        .look(80, [[1, 1], [2, 1], [8, 1]], ("status", 1, "rolled back")) \
        .look(160, [[3, 2]], ("status", 0, "permanent"))


def unit_36() -> Looks:
    """The repair alone; then its parameter at a second use, whose 'else' is `lo`."""
    return Looks().look(10, [[2, 1]]).look(20, [[3, 2]], ("F1", RELAX, [])) \
        .look(80, [[5, 2], [2, 1], [7, 1]], ("T", TIE, [("y", False)])).look(160, [[4, 1], [5, 1]])


def traced(first: Optional[Looks] = None, second: Optional[Looks] = None) -> Json:
    repaired = Looks().look(10, [], ("F1", RELAX, [])).head().document()
    return A.traced({35: (first or unit_35()).made, 36: (second or unit_36()).made}, DARK, repaired,
                    RECORDS, [10, 20, 40, 80, 160])


def d4(files: Json) -> Json:
    found: Json = A.body_d4(SMALL, lambda key: files[key])
    return found


def four(counts: Json) -> List[int]:
    return [counts[n] for n in ("kept label alone", "added label alone", "both", "neither")]


class TheTracesOfD4(unittest.TestCase):
    files: Json
    mine: Json

    @classmethod
    def setUpClass(cls) -> None:
        cls.files = traced()
        cls.mine = d4(cls.files)

    def copy(self, value: Json) -> Json:
        found: Json = json.loads(json.dumps(value))
        return found

    def level(self, name: str, found: Optional[Json] = None) -> List[Json]:
        rows: List[Json] = (found or self.mine)["rows"][name]
        return rows

    def test_the_alignment_by_episode_count(self) -> None:
        """The second look is at 30 in one unit and at 20 in the other."""
        rows = {r["end"]: r for r in self.level("row")}
        self.assertEqual(list(rows), [0, 10, 20, 30, 40, 80, 160])
        for unit, looks, status, numbers in (
                ("35", "none successful none failed successful successful successful", "0000011",
                 [[], [], [], [], [0, 1], [], []]),
                ("36", "none successful successful none none successful successful", "0011100",
                 [[], [], [0], [], [], [1], []])):
            mine = [r["aligned_rows"][unit] for r in rows.values()]
            self.assertEqual([x["look"] for x in mine], looks.split())
            self.assertEqual([x["family status"] for x in mine], [s == "1" for s in status])
            self.assertEqual([x["changes"] for x in mine], numbers)
            self.assertEqual([r["carried_forward"][unit] for r in rows.values()],
                             [x != "successful" for x in looks.split()])
        documents = [rows[e]["aligned_rows"]["35"]["document"] for e in (0, 10, 30, 80)]
        self.assertEqual(documents[:3], [A.sealed(DARK)] * 3)
        self.assertEqual(documents[3], rows[20]["aligned_rows"]["36"]["document"])
        self.assertEqual(list(self.level("pair")[0].values()), [20, 20, 20])
        self.assertEqual([r["first_recorded_alternative"] for r in self.level("unit")], [40, "n/a"])
        change = [c["value"] for c in self.mine["tables"]["T4.2"][6:]]
        self.assertEqual(change, [20, "none", key_of(RELAX)])
        self.assertEqual([c["value"] for c in self.mine["tables"]["T4.1"] if c["column"] == "changes"
                          and c["value"] != "none"], ["F1", "F1 + T", "T"])

    def test_the_events_and_the_looks(self) -> None:
        events = self.level("event")
        self.assertEqual([(r["unit"], r["end"], r["attempted"], r["number"]) for r in events], [
            (35, 30, True, 0), (35, 40, False, 0), (35, 40, False, 1), (35, 80, False, 2),
            (35, 160, False, 3), (36, 20, False, 0), (36, 80, False, 1)])
        self.assertEqual([r["margin_to_rivals_outside_the_ties_and_the_class"] for r in events],
                         ["n/a", "n/a", "U", "n/a", "n/a", "n/a", "U"])
        planning = [m["planning"] for name in ("entries_ties_and_class_of_a_tested_change", "details")
                    for m in {**events[6], **events[6]["statuses_and_withdrawals"]}[name]["equivalent"]]
        self.assertEqual(planning, ["refused: withheld"] * 4)
        looks = {(r["unit"], r["end"]): r for r in self.level("look")}
        failed = looks[35, 30]
        self.assertEqual(failed["looks"], {"failed": "solve: withheld", "stage": "solve",
                                           "sequence": 2})
        self.assertEqual((failed["on_schedule"], looks[35, 40]["on_schedule"]), (False, True))
        self.assertEqual(list(failed["links_checked"].values()), ["n/a"] + [True] * 6)
        self.assertEqual(list(looks[35, 40]["links_checked"].values()), [True, "n/a"] + [True] * 5)
        self.assertEqual(len(failed["attempted_decision"]["documents"]), 1)
        self.assertEqual(looks[35, 40]["attempted_decision"], "n/a")
        self.assertEqual([r["sequence"] for r in self.level("transaction")], [1, 2, 3, 4, 5] * 2)
        lines: Dict[str, List[Any]] = {}
        for c in self.mine["tables"]["T4.3"]:
            lines.setdefault(f"{c['unit']}: {c['row']}", []).append(c["value"])
        forced = ["add_parameter + set_distribution", "n/a"]
        entry = "weight 1/7, start 0, sweep, log ratio 4.500000000"
        self.assertEqual(lines, {
            "35: look at 30, event 0, attempted": [30, *forced, 2, "n/a", 1, "none"],
            "35: look at 40, event 0, published": [40, *forced, 2, "n/a", 1, "permanent"],
            "35: look at 40, event 1, published": [40, "split_case", entry, 0, 1, "n/a", "rolled back"],
            "36: look at 20, event 0, published": [20, *forced, 0, "n/a", 1, "none"],
            "36: look at 80, event 1, published": [80, "set_distribution", entry, 0, 2, "n/a", "none"]})

    def test_the_labels_at_each_use(self) -> None:
        """Worked out by hand from RECORDS. After the split a record with `soft` selects it; at the
        second use the label kept is `lo`, on the side on which `down` stands at the relaxed case."""
        first, second = self.level("relaxed case")
        now, end = A.AFTER_REPAIR, A.AT_BLOCK_END
        recovery, horizon = "block after, to the recovery", "block after, to the horizon"
        w = "window to {}".format
        expected: List[Tuple[Json, str, str, str, Dict[str, List[int]]]] = [
            (first, "before", now, "Press/outcome[0]", {
                w(10): [2, 0, 0, 0], w(30): [0, 1, 0, 0], w(40): [0, 3, 1, 1],
                "block before": [2, 4, 1, 1]}),
            (first, "before", end, "Press/outcome[1]", {
                w(10): [2, 0, 0, 0], w(30): [0, 1, 0, 0], w(40): [0, 0, 1, 1],
                "block before": [2, 1, 1, 1]}),
            *((first, "after", r, "Press/outcome[0]", {w(80): [1, 0, 0, 0], recovery: [1, 0, 0, 0]})
              for r in (now, end)),
            *((second, "before", r, "Press/outcome[0]", {
                w(10): [1, 0, 0, 0], w(20): [0, 2, 0, 0], "block before": [1, 2, 0, 0]})
              for r in (now, end)),
            *((second, "after", r, "Press/outcome[0]", {
                w(80): [1, 2, 0, 0], w(160): [0, 1, 1, 0], horizon: [1, 3, 1, 0]})
              for r in (now, end)),
            (second, "after", end, "Press/obs:signal[0]", {
                w(80): [1, 2, 0, 0], w(160): [1, 1, 0, 0], horizon: [2, 3, 0, 0]})]
        for row, side, reference, use, counts in expected:
            with self.subTest(row["unit"], side=side, reference=reference, use=use):
                found = row[f"labels_at_each_use_{side}"][reference]
                self.assertEqual({n: four(c) for n, c in found[use].items()}, counts)
        self.assertEqual(set(second["labels_at_each_use_after"][now]), {"Press/outcome[0]"})
        self.assertEqual([four(x) for r in (first, second) for b in (
            r["labels_pooled_over_uses"][end].values()) for x in [b]],
            [[2, 1, 1, 1], [1, 0, 0, 0], [1, 2, 0, 0], [3, 6, 1, 0]])
        self.assertEqual([r["contradicted_records"] for r in (first, second)], [
            dict.fromkeys((now, end), {w(10): 0, w(30): 0, w(40): 4, "block before": 4, w(80): 1,
                                       recovery: 1}),
            {now: {w(10): 0, w(20): 0, "block before": 0, w(80): 3, w(160): 1, horizon: 4},
             end: {w(10): 0, w(20): 0, "block before": 0, w(80): 1, w(160): 0, horizon: 1}}])
        cells = self.mine["tables"]["T4.4"]
        self.assertEqual(len(cells), 48 + 28 + 38 + 19 + 31)
        self.assertEqual(list(dict.fromkeys(c["row"] for c in cells))[-4:], [
            f"event 0, label 0; {horizon}; {end}; whole block; {rest}" for rest in (
                "Press/outcome[0]", "Press/obs:signal[0]", "all records", "pooled")])
        self.assertEqual([(c["value"], c["denominator"]) for c in cells[-5:]],
                         [(1, 6), (3, 6), (6, 6), (1, 6), (0, 6)])

    def test_the_blocks(self) -> None:
        """A recovery at the look of the repair; no recovery; a withdrawal; a window without a record."""
        repair: Step = ("F1", RELAX, [])
        once = d4(traced(Looks().look(10, [[2, 1]], repair).look(20, [[2, 1]])))
        row = self.level("relaxed case", once)[0]
        name = "block after, to the recovery"
        self.assertEqual(row["labels_at_each_use_after"][A.AFTER_REPAIR],
                         {"Press/outcome[0]": {name: dict.fromkeys(A.LABELS, 0)}})
        self.assertEqual(row["contradicted_records"][A.AT_BLOCK_END][name], 0)
        never = d4(traced(Looks().look(10, [], repair, ("T", SPLIT, [])).look(20, [[2, 1]])))
        self.assertIn("block after, to the horizon without a recovery", self.level(
            "relaxed case", never)[0]["labels_pooled_over_uses"][A.AFTER_REPAIR])
        gone = d4(traced(second=Looks().look(10, [[2, 1]], repair).look(
            20, [[5, 2], [7, 1]], ("withdrawal", 0)).look(40, [[3, 1]])))
        row = self.level("relaxed case", gone)[1]
        self.assertEqual(row["labels_at_each_use_after"][A.AT_BLOCK_END], "n/a")
        self.assertEqual(row["contradicted_records"][A.AT_BLOCK_END], {
            "window to 10": 0, "block before": 0, "window to 20": 3, "window to 40": 1,
            "block after, to the horizon": 4})
        self.assertEqual([c["value"] for c in gone["tables"]["T4.4"][-4:]], ["n/a"] * 4)
        self.assertEqual([c["value"] for c in gone["tables"]["T4.3"] if c["unit"] == 36][-1],
                         "withdrawal")

    def test_no_relaxed_case_and_no_difference(self) -> None:
        plain = [Looks().look(10, []).look(20, [[0, 1]]) for _ in range(2)]
        found = d4(traced(*plain))
        self.assertEqual((self.level("relaxed case", found), found["tables"]["T4.4"]), ([], []))
        self.assertEqual(set(self.level("pair", found)[0].values()), {"none up to the horizon"})
        self.assertEqual([c["value"] for c in found["tables"]["T4.2"]],
                         ["none up to the horizon", "n/a", "n/a"] * 3)
        one = d4(traced(second=plain[0]))
        self.assertEqual([r["unit"] for r in self.level("relaxed case", one)], [35])

    def test_three_differences_at_three_rows(self) -> None:
        """A change taken back in its look; the split alone, which has not the true family; the
        repair, which has."""
        found = d4(traced(Looks().look(10, []).look(20, []).look(40, []), Looks().look(
            10, [], ("T", SPLIT, []), ("status", 0, "rolled back")).look(20, [], ("T", SPLIT, [])).look(
                40, [], ("status", 2, "rolled back"), ("F1", RELAX, []))))
        self.assertEqual(self.level("pair", found)[0], {
            "first_difference_in_structure": 20, "first_difference_in_family_status": 40,
            "first_difference_in_recorded_change": 10})

    def wrong(self, change: Callable[[Json], Any]) -> List[Json]:
        result = self.copy(self.mine)
        change(result)
        return A.compare_result(SMALL, "D4", result, self.mine)[1]

    def test_agreement_and_every_planted_error(self) -> None:
        self.assertEqual(self.wrong(lambda b: None), [])
        for table in self.mine["tables"]:
            for change in (lambda c: c[1].update(value=99), lambda c: c[1].update(column="x"),
                           lambda c: c[1].update(over="x"), lambda c: c[1].update(unit=1),
                           lambda c: c.pop(), lambda c: c.append(c[0]), lambda c: c.reverse()):
                with self.subTest(table):
                    self.assertTrue(self.wrong(lambda b: change(b["tables"][table])))
        for level, rows in self.mine["rows"].items():
            for field in rows[-1]:
                with self.subTest(level, field=field):
                    self.assertTrue(self.wrong(
                        lambda b: b["rows"][level][-1].update({field: "other"})))
                    self.assertTrue(self.wrong(lambda b: b["rows"][level][-1].pop(field)))
            with self.subTest(level):
                self.assertTrue(self.wrong(lambda b: b["rows"][level].pop()))
                self.assertTrue(self.wrong(lambda b: b["rows"][level].append(
                    {**b["rows"][level][0], "unit": 37, "end": 7})))
        for name in ("original", "observed"):
            self.assertTrue(self.wrong(lambda b: b["coverage"].update({name: 1})))
        for need in self.mine["coverage"]["usable"]:
            self.assertTrue(self.wrong(lambda b: b["coverage"]["usable"].update({need: 1})))
        for n, compared in enumerate((1, 2, 2, 2, 2)):
            self.assertEqual((self.mine["checks"][n]["compared"], self.mine["checks"][n]["failed"]),
                             (compared, 0))
            self.assertTrue(self.wrong(lambda b: b["checks"][n].update(compared=7)))
        # 1 and true are two values, in a row, in a key and in a cell
        self.assertTrue(self.wrong(lambda b: b["rows"]["look"][0].update(on_schedule=1)))
        self.assertTrue(self.wrong(lambda b: b["rows"]["event"][0].update(attempted=1)))
        cell = next(n for n, c in enumerate(self.mine["tables"]["T4.1"]) if c["value"] is True)
        self.assertTrue(self.wrong(lambda b: b["tables"]["T4.1"][cell].update(value=1)))

    def test_each_link_that_does_not_hold(self) -> None:
        links = REGISTERED["definitions"]["D4"]["link"].split("; ")
        arms, texts = "validation/unit_arms.jsonl.gz", "validation/texts.jsonl.gz"

        def rows(f: Json) -> List[Json]:
            found: List[Json] = f[DEPLOYMENTS]
            return found

        def names(f: Json) -> None:                        # the digest of the changed body is right
            d = rows(f)[2]
            d["bodies"][0]["previous_root"] = A.mark("x")
            d["receipt"]["events"][0] = A.sealed(d["bodies"][0])

        def a_text(f: Json) -> None:
            f[texts][0]["text"]["problem"]["name"] = "x"

        def start(f: Json) -> None:
            f["validation/protocol.json"]["starts"]["a"]["document"] = f["validation/protocol.json"]["true"]
        cases: List[Tuple[int, Callable[[Json], Any]]] = [
            (1, lambda f: f[arms][0]["looks"][1]["decided"]["documents"].__setitem__(0, A.mark("x"))),
            (1, lambda f: f[arms][0]["looks"][1]["decided"].update(head=A.mark("x"))),
            (1, lambda f: f[arms][0]["looks"][1]["decided"]["documents"].pop()),
            (2, a_text), (3, lambda f: rows(f)[2]["bodies"][0].update(look=9)), (3, names),
            (3, lambda f: rows(f)[2]["bodies"].reverse()),
            (4, lambda f: rows(f)[1]["record"].update(status="other")),
            (4, lambda f: rows(f)[1]["receipt"].update(deployment=A.mark("x"))),
            (5, lambda f: rows(f)[4]["receipt"].update(root=A.mark("x"))),
            (5, lambda f: rows(f)[3]["receipt"].update(previous_root=A.mark("x"))), (6, start)]
        for n, change in cases:
            with self.subTest(links[n][:40]):
                files = self.copy(self.files)
                change(files)
                with self.assertRaisesRegex(A.Refused, re.escape(links[n])):
                    d4(files)
        for at in (0, 2):                                  # an unchanged look and a changed one
            unit = unit_35()
            unit.made[at]["document"] = unit.made[3]["document"]
            with self.assertRaisesRegex(A.Refused, re.escape(links[0])):
                d4(traced(unit))

    def test_units_that_are_refused(self) -> None:
        def start(f: Json) -> None:
            p = f["validation/protocol.json"]
            p["starts"]["b"] = p["starts"]["a"]
            next(u for u in p["units"] if u["unit"] == 36)["start"] = "b"

        def stream(f: Json) -> None:
            for u in f["validation/protocol.json"]["units"]:
                u["stream"] = 0
        arms = "validation/unit_arms.jsonl.gz"
        for why, change in (
                ("one start", start), ("two streams", stream),
                ("stratum E", lambda f: f["validation/protocol.json"]["starts"]["a"].update(
                    stratum="B")),
                ("format", lambda f: f["validation/protocol.json"].update(format="raw")),
                ("unit_arms.jsonl.gz has a row without", lambda f: f[arms].append({"unit": 1})),
                ("deployments.jsonl.gz has a row without", lambda f: f[DEPLOYMENTS].append(
                    {"arm": "S0"})),
                ("do not fit", lambda f: f[arms][0]["looks"][1].update(end=10)),
                ("do not fit", lambda f: f[arms][0]["looks"][1].update(sequence=3))):
            with self.subTest(why):
                files = self.copy(self.files)
                change(files)
                with self.assertRaisesRegex(A.Refused, why):
                    d4(files)
        files = self.copy(self.files)
        files[arms].pop()
        found = d4(files)
        self.assertEqual(list(found), ["coverage"])
        self.assertEqual([(o["key"], o["reason"]) for o in found["coverage"]["omissions"]],
                         [((36, "S1"), "row absent")])

    def test_the_pass(self) -> None:
        def cell(body: Json) -> None:
            body["tables"]["T4.4"][0]["value"] += 1
        one: Json = {**self.files, "validation/unit_arms.jsonl.gz": self.files[
            "validation/unit_arms.jsonl.gz"][:1]}
        for files, change, code in ((self.files, lambda b: None, 0), (self.files, cell, 1),
                                    (one, lambda b: None, 1)):
            with tempfile.TemporaryDirectory() as folder, self.subTest(code=code):
                root, scratch = Path(folder) / "tree", Path(folder) / "scratch"
                root.mkdir()
                scratch.mkdir()
                written = self.copy(self.mine)
                change(written)
                A.constructed(root, files, bodies={"d4": written}, last="d4")
                self.assertEqual(A.perform(root, "d4_audit", scratch), code)
                self.assertEqual((root / LOGS / "d4_audit.completion.json").is_file(), code == 0)
                record = json.loads((root / LOGS / (
                    f"{'failed-1.' * code}d4_audit.output.json")).read_bytes())
                self.assertEqual(record["values compared and mismatches"]["mismatches"], code)


# ── D8 ──────────────────────────────────────────────────────────────────────────────────────
#: The parameter of the signal; the signal made certain again; the effect that explains the records 6
#: (after 'down') and 7 (after 'up'), which no state of the true document's course has.
SOFT_J = Predicate(PredicateName("soft"), ("j",))


def signal(distribution: Any) -> Any:
    return patch.SetDistribution(SIGNAL, SIGNAL + "#0", distribution)


UNIFORM = BetaPrior(Fraction(1), Fraction(1))
SHOWN = signal(Bernoulli("learned_2", "hi", "lo"))
FORGET = {label: (signal(Deterministic("lo")), patch.AddEffect("Press", label, False, SOFT_J))
          for label in ("down", "up")}
#: The five steps of unit 1 under S0-100. Steps 1, 3 and 5 leave the true family.
FIVE = [(patch.AddParameter("learned_2", UNIFORM), SHOWN), FORGET["down"], (SHOWN,), FORGET["up"], SPLIT]
#: The prior's parameter at all three kinds of use.
THREE = (patch.SetDistribution(NODE, NODE + "#0", Bernoulli("h", "up", "down")),
         patch.RemoveParameter("learned_1"), signal(Bernoulli("h", "lo", "hi")))
#: 0 and 1 initial; then `Press(i)`: 2 down, 3 up, 4 up when soft, 5 up with `hi`, 6 and 7 from soft(j)
#: to without it, 8 down when soft.
WORDS = [["initial", [SOFT_I]], ["initial", []], pressed([], []), pressed([], [LIT_I]),
         pressed([SOFT_I], [LIT_I, SOFT_I]), pressed([], [LIT_I], "hi"), pressed([["soft", ["j"]]], []),
         pressed([["soft", ["j"]]], [LIT_I]), pressed([SOFT_I], [SOFT_I])]
FINAL_TEXTS, FINAL_ROWS = "final/texts.jsonl.gz", "final/deployments.jsonl.gz"


class Past(Looks):
    """The looks of a unit under S0: every change is permanent at once, and has no details."""

    def event(self, before: Sequence[changes.Event], step: Step) -> changes.Event:
        if step[0] != "historical":
            return super().event(before, step)
        head = self.head(before)
        return changes.Event(len(self.log) + len(before), "change", 0, 0, **changes.stated(
            head, step[0], step[1], patch.apply(head.lineage, step[1])))

    def then(self, end: int, window: List[List[int]], *patches: Any, failed: bool = False) -> "Past":
        steps: List[Step] = []
        for operations in patches:
            steps += [("historical", operations), ("status", len(self.log) + len(steps), "permanent")]
        self.look(end, window, *steps, failed=failed)
        return self


def pasts() -> Dict[Tuple[int, str], Past]:
    """The four first losses: i = 10 in each, k = 20 or 80; what comes after k is not read."""
    return {
        (1, "S0"): Past().then(10, [[4, 1], [0, 2]], RELAX)
        .then(20, [[4, 1], [2, 150], [1, 1]], SPLIT).then(640, [[5, 9]]),
        (1, "S0-100"): Past().then(10, [[5, 2], [6, 2], [7, 3], [4, 4], [0, 1]], RELAX)
        .then(30, [[4, 6], [2, 3]], SPLIT, failed=True)
        .then(80, [[2, 7], [6, 1], [1, 1]], *FIVE).then(640, []),
        (2, "S0"): Past().then(10, [[5, 5]], RELAX).then(20, [[3, 2]], (signal(Deterministic("hi")),))
        .then(640, [[2, 1]]),
        (2, "S0-100"): Past().then(10, [[0, 1], [5, 1]], RELAX)
        .then(20, [[3, 2], [5, 1], [8, 1]], THREE).then(640, [])}


def d8_files(change: Callable[[Json], Any] = lambda files: None,
             losses: Optional[Dict[Tuple[int, str], Past]] = None) -> Json:
    """`example()` with the units 1 and 2 of stratum E: these first losses, and the other unit-arms
    with nothing that could be read."""
    files, past = A.example(), losses or pasts()
    true = Past().then(10, [], RELAX).head().document()
    made = {k: A.chained(k[0], p.made, DARK, k[1]) for k, p in past.items()}
    files["final/protocol.json"].update(
        format=t15_eval.RAW_FORMAT, set="final", true=A.sealed(true), starts={
            "a": {"stratum": "E", "document": A.sealed(DARK)}, "b": {"stratum": "B"}})
    files[LOOKS] = [made[u, a][0] if (u, a) in made else {"unit": u, "arm": a, "looks": [
        {"end": 10, "failed": None, "stage": None}, {"end": 640, "failed": None, "stage": None}]}
        for u in (1, 2, 3) for a in ARMS]
    files[FINAL_ROWS] = [d for u in (1, 2) for a in ("S0", "S0-100") if (u, a) in made
                         for d in made[u, a][1]] + [{"unit": 1, "arm": "S0-1000"}]
    texts = [{"digest": A.sealed(d), "text": d} for d in (DARK, true)] + [
        t for m in made.values() for t in m[2]]
    files[FINAL_TEXTS] = list({t["digest"]: t for t in texts}.values())
    files["final/records.jsonl.gz"] = WORDS
    files = json.loads(json.dumps(files))
    change(files)
    return files


def d1_of_d8() -> Json:
    """What is read of D1: the flags of the eight parent keys and S1."""
    rows = []
    for unit in (1, 2):
        for arm in ARMS:
            ends, flags, i, k = [10, 640], [False, False], "n/a", "n/a"
            if arm == "S0-1000" and unit == 1:
                flags, i = [True, True], 10
            elif arm in ("S0", "S0-100"):
                i, k = 10, 80 if (unit, arm) == (1, "S0-100") else 20
                ends = [10, 30, 80, 640] if k == 80 else [10, 20, 640]
                flags = [e < k for e in ends]
            rows.append({"unit": unit, "arm": arm, "look_ends": ends, "recovered_at_look": flags, "i": i,
                         "k": k, "at_risk": flags[0]})
    return {"rows": {"unit-arm": rows}}


LOST = [(1, "S0"), (1, "S0-100"), (2, "S0"), (2, "S0-100")]


def ready(*gaps: Json) -> Json:
    """The readiness record of a check that has passed."""
    return {"what was checked": "x", "every failure with its key and kind": [], "the keys checked": [
        {"key": list(k), "gaps": list(gaps), "failure with its kind": None} for k in LOST]}


Q, BY_COUNT, BY_W = ("qualifies on POST", "does not, by contradicted records", "does not, by weight")
#: By hand. Unit 1, S0: on POST the split gains 1/151 / 8 against 1/(151 * 152), which is 19 times as
#: much and not more. Unit 2, S0: on POST `hi` contradicts two records that `lo` explains.
#: A step: contradicted on ALL, price, and for the scored crossings contradicted, order and condition
#: on POST; the three parts of a side are the trials (successes, failures) at each use, ALL then POST.
PRIOR, FIRST_CASE, SECOND_CASE, SIGN = (
    "hidden_prior:soft(i)", "Press/outcome[0]", "Press/outcome[1]", "Press/obs:signal[0]")
Hand = Dict[str, Any]


def trials_at(use: str, *n: int) -> Json:
    return {use: {"ALL": [n[0], n[1]], "POST": [n[2], n[3]]}}


_h = trials_at(PRIOR, 1, 1, 0, 1)
_learned_1 = [trials_at(FIRST_CASE, *n) for n in (
    (10, 10, 6, 10), (12, 10, 6, 10), (10, 13, 6, 11), (12, 13, 6, 11), (13, 13, 6, 11))] + [
        trials_at(SECOND_CASE, 3, 13, 0, 11)]
_learned_2: List[Any] = ["n/a", trials_at(SIGN, 2, 20, 0, 16), {}, trials_at(SIGN, 2, 23, 0, 17), {}, {}]
HAND_8: Dict[Tuple[int, str], Hand] = {
    (1, "S0"): {"records": [155, 152], "class": BY_W, "steps": [[[0, 0], [1, 8]]],
                "crossings": {1: [[0, 0], 0, "weight"]}, "parameters": [{
                    "h": [trials_at(PRIOR, 2, 1, 0, 1)] * 2,
                    "learned_1": [trials_at(FIRST_CASE, 2, 150, 1, 150),
                                  trials_at(SECOND_CASE, 0, 150, 0, 150)]}]},
    (1, "S0-100"): {
        "records": [30, 18], "class": Q, "first": BY_W, "all": [1, 3, 5],
        "steps": [[[8, 6], [1, 1]], [[6, 5], [1, 24]], [[5, 3], [24, 24]], [[3, 2], [24, 576]],
                  [[2, 2], [576, 4608]]],
        "crossings": {1: [[1, 1], -1, "weight"], 5: [[0, 0], 1, "weight"]},
        "parameters": [{"h": [_h, _h], "learned_1": _learned_1[n:n + 2], "learned_2": _learned_2[n:n + 2]}
                       for n in range(5)]},
    (2, "S0"): {"records": [7, 2], "class": BY_COUNT, "steps": [[[5, 2], [1, 1]]],
                "crossings": {1: [[0, 2], -1, "contradicted records"]}, "parameters": [{
                    "h": [trials_at(PRIOR, 0, 0, 0, 0)] * 2,
                    "learned_1": [trials_at(FIRST_CASE, 2, 0, 2, 0), trials_at(FIRST_CASE, 5, 0, 0, 0)]}]},
    (2, "S0-100"): {"records": [6, 4], "class": Q, "steps": [[[2, 0], [1, 1]]],
                    "crossings": {1: [[1, 0], 1, "contradicted records"]}, "parameters": [{
                        "h": [trials_at(PRIOR, 1, 0, 0, 0), {
                            **trials_at(FIRST_CASE, 4, 1, 3, 1), **trials_at(SIGN, 3, 2, 3, 1),
                            **trials_at(PRIOR, 1, 0, 0, 0)}],
                        "learned_1": [trials_at(FIRST_CASE, 2, 1, 2, 1), "n/a"]}]}}
#: Unit 1 under S0-100 with two crossings: after the first two steps the split, which on POST explains
#: six for certain and leaves the 11 failures. It gains 18! / (6! 12!) = 18564 at the price 8.
TWO = {**HAND_8[1, "S0-100"], "all": [1, 3],
       "steps": [[[8, 6], [1, 1]], [[6, 5], [1, 24]], [[5, 5], [24, 192]]],
       "crossings": {1: [[1, 1], -1, "weight"], 3: [[0, 0], 1, "weight"]},
       "parameters": [{"h": [_h, _h], "learned_1": x, "learned_2": y} for x, y in zip(
           (_learned_1[:2], _learned_1[1:3], [_learned_1[2], trials_at(SECOND_CASE, 0, 13, 0, 11)]),
           (_learned_2[:2], _learned_2[1:3], [{}, {}]))]}
NEEDS_8 = ["denominator", "selected_step", "reconciliation_all", "comparison_post", "amount_coverage",
           "empty_factor", "coverage", "joins"]
ARMS_8 = ARMS[1:]


def d8_body(hands: Mapping[Tuple[int, str], Hand] = HAND_8) -> Json:
    """The result that `d8_files()` deserves, from the numbers written by hand above."""
    rows: Dict[str, List[Json]] = {n: [] for n in ("unit-arm", "factor", "step", "crossing", "parameter")}
    for key in LOST:
        hand, where = hands[key], {"unit": key[0], "arm": key[1]}
        crossings = hand.get("all", [1])
        rows["unit-arm"].append({
            **where, "i_and_k": [10, 80 if key == (1, "S0-100") else 20], "number_of_steps":
                len(hand["steps"]), "crossings": crossings, "selected_step": crossings[-1],
            "more_than_one_crossing": "first" in hand, "class_on_POST": hand["class"],
            "first_crossing_on_POST": hand.get("first", "n/a"), "records_in_ALL_and_POST": hand["records"],
            "step_another_rule_would_have_taken": "U"})
        for n, ((against, price), parameters) in enumerate(zip(hand["steps"], hand["parameters"]), 1):
            rows["step"].append({**where, "step": n, "contradicted_before_and_after_on_ALL": against,
                                 "order_on_ALL": 1, "price_before_and_after": price})
            rows["parameter"] += [{**where, "step": n, "parameter": p,
                                   "trials_at_each_use_in_ALL_and_POST": dict(zip(("before", "after"), x))}
                                  for p, x in parameters.items()]
        rows["crossing"] += [{**where, "step": n, "contradicted_before_and_after_on_POST": against,
                              "order_on_POST": order, "condition_that_decided": condition}
                             for n, (against, order, condition) in hand["crossings"].items()]
    rows["factor"] = [{"arm": a, "first_losses": n, "units_at_risk": r, "empty_factor": e}
                      for a, n, r, e in zip(ARMS_8, (2, 2, 0, 0), (2, 2, 1, 0), (
                          "n/a", "n/a", "no first loss", "no first loss"))]
    tables: Dict[str, List[Json]] = {f"T8.{n}": [] for n in range(1, 6)}
    for arm, classes, steps, flagged in zip(
            ARMS_8, ([0, 1, 1, 0, 2], [2, 0, 0, 0, 2], [0] * 5, [0] * 5),
            (2, 1 + len(hands[1, "S0-100"]["steps"]), 0, 0), (0, 1, 0, 0)):
        tables["T8.1"] += [{"arm": arm, "row": r, "column": "first losses", "value": v, "denominator":
                            classes[4], "over": "every first loss of the factor"} for r, v in zip(
                                (Q, BY_COUNT, BY_W, "indeterminate", "sum"), classes)]
        tables["T8.2"] += [{"arm": arm, "row": "the applied steps of the transactions at k", "column": c,
                            "over": "the applied steps", "value": steps, "denominator": steps}
                           for c in ("steps", "qualify on ALL")]
        tables["T8.3"] += [{"arm": arm, "row": f"first: {x}; last: {y}", "column": "first losses",
                            "over": "the flagged transactions", "denominator": flagged,
                            "value": int(flagged and (x, y) == (BY_W, Q))}
                           for x in (Q, BY_COUNT, BY_W) for y in (Q, BY_COUNT, BY_W)]
    for unit, arm in sorted(LOST, key=lambda k: ARMS.index(k[1])):
        hand = hands[unit, arm]
        values = list(zip(("records in ALL", "records in POST"), hand["records"]))
        for p, pair in hand["parameters"][-1].items():
            for side, x in zip(("before", "after"), pair):
                if x in ("n/a", {}):
                    values.append((f"{p}, {side}", x or "none"))
                else:
                    values += [(f"{p}, {side}, {use}, {s}, {w}", n) for use, found in x.items()
                               for s in ("ALL", "POST") for w, n in zip(("successes", "failures"), found[s])]
        tables["T8.4"] += [{"arm": arm, "unit": unit, "row": f"unit {unit}", "column": c, "value": v,
                            "over": "every first loss of the factor"} for c, v in values]
    counts = {"original": 4, "observed": 4, **{f"usable: {n}": 4 for n in NEEDS_8},
              **{f"omissions: {r}": 0 for r in A.ORDER}}
    tables["T8.5"] = [{"column": c, "over": "expected keys", "value": v, "denominator": 4}
                      for c, v in counts.items()]
    whole: Json = json.loads(json.dumps({
        "rows": rows, "tables": tables, "coverage": {
            "original": 4, "observed": 4, "usable": dict.fromkeys(NEEDS_8, 4), "omissions": []},
        "checks": [{"check": c, "compared": n, "failed": 0} for c, n in zip(
            REGISTERED["deliverables"]["D8"]["checks"], [
                4, len(rows["step"]), 4, 4, len(rows["parameter"]), 0])]}))
    return whole


#: The stored fields of the gap tests with all that needs them, in the order of the protocol.
WINDOWS = ("reconciliation_all", "comparison_post", "amount_coverage")
GAPS: Dict[str, Tuple[str, ...]] = {
    "looks": ("amount_coverage",), "looks[].stage": ("selected_step",), "evidence[][]": WINDOWS,
    "bodies[].labels": ("selected_step",), "bodies[].details": ("selected_step",)}


def d8_gap(level: str, named: Optional[str], omitted: Mapping[str, str]) -> Json:
    """The result under a gap of all four first losses, by hand: in what selects the step ("step"), in
    the windows ("windows") or in the amount alone ("amount"); the field that the class names; for each
    requirement that has an omission, in order, the field that it names."""
    whole = d8_body()
    rows, tables = whole["rows"], whole["tables"]
    word = f"indeterminate: G2, {named}"
    if level == "step":
        rows["unit-arm"] = [{**dict.fromkeys(r), "unit": r["unit"], "arm": r["arm"], "i_and_k": r["i_and_k"],
                             "class_on_POST": word, "step_another_rule_would_have_taken": "U"}
                            for r in rows["unit-arm"]]
        rows["step"], rows["crossing"], rows["parameter"] = [], [], []
    for r in rows["unit-arm"]:
        r["records_in_ALL_and_POST"] = None
    for r in rows["parameter"]:
        r["trials_at_each_use_in_ALL_and_POST"] = None
    if level == "windows":
        for r in rows["step"]:
            r.update(contradicted_before_and_after_on_ALL=None, order_on_ALL=None, price_before_and_after=None)
        for r in rows["crossing"]:
            r.update(contradicted_before_and_after_on_POST=None, order_on_POST=None,
                     condition_that_decided=None)
        for r, first in zip(rows["unit-arm"], ("n/a", word, "n/a", "n/a")):
            r.update(class_on_POST=word, first_crossing_on_POST=first)
    for c in whole["checks"]:
        c["compared"] = 0
    for n, compared in enumerate({"step": [4], "windows": [4, 0, 0, 4], "amount": [4, 8, 4, 4]}[level]):
        whole["checks"][n]["compared"] = compared
    with_loss = ("S0", "S0-100")
    if level != "amount":
        tables["T8.1"] = [
            {"arm": a, "row": r, "column": "first losses", "over": "every first loss of the factor",
             "value": 2 if a in with_loss and r in (word, "sum") else 0,
             "denominator": 2 if a in with_loss else 0}
            for a in ARMS_8 for r in (Q, BY_COUNT, BY_W, word if a in with_loss else "indeterminate", "sum")]
        for c in tables["T8.2"]:
            if c["arm"] in with_loss and (level == "step" or c["column"] == "qualify on ALL"):
                c.update(value=None, **({"denominator": None} if level == "step" else {}))
    if level == "step":
        for c in tables["T8.3"]:
            if c["arm"] in with_loss:
                c.update(value=None, denominator=None)
    if level == "windows":                                 # of the two classes of S0-100 none is known
        of = {a: (Q, BY_COUNT, BY_W, *([word] if a == "S0-100" else [])) for a in ARMS_8}
        tables["T8.3"] = [
            {"arm": a, "row": f"first: {x}; last: {y}", "column": "first losses",
             "over": "the flagged transactions", "value": int((x, y) == (word, word)),
             "denominator": int(a == "S0-100")} for a in ARMS_8 for x in of[a] for y in of[a]]
    tables["T8.4"] = [{"arm": a, "unit": u, "row": f"unit {u}", "column": c, "value": None,
                       "over": "every first loss of the factor"}
                      for a in with_loss for u in (1, 2) for c in ("records in ALL", "records in POST")]
    coverage = whole["coverage"]
    coverage["usable"].update(dict.fromkeys(omitted, 0))
    coverage["omissions"] = [{"key": list(k), "requirement": need, "field": field, "reason": "G2"}
                             for k in LOST for need, field in omitted.items()]
    for c in tables["T8.5"]:
        if c["column"] in {f"usable: {need}" for need in omitted}:
            c["value"] = 0
        elif c["column"] == "omissions: G2":
            c["value"] = 4 * len(omitted)
    return whole


def without(files: Json, *fields: str) -> None:
    """Takes these fields of GAPS away from every row."""
    if "looks" in fields:
        del files["final/protocol.json"]["looks"]
    for row in files[LOOKS]:
        if "evidence[][]" in fields:
            row.pop("evidence", None)
        for x in row["looks"] if "looks[].stage" in fields else ():
            del x["stage"]
    for row in files[FINAL_ROWS]:
        for body in row.get("bodies", ()):
            for name in ("labels", "details"):
                if f"bodies[].{name}" in fields and isinstance(body, dict):
                    del body[name]


def drop(value: Any, path: str) -> None:
    """Takes the key that a path of stored_fields ends with away from every object that has it."""
    name, _, rest = path.partition(".")
    inside = value.get(name.split("[")[0].split("{")[0]) if isinstance(value, dict) else None
    if not rest:
        if isinstance(value, dict):
            value.pop(name.split("[")[0], None)
        return
    for x in inside if isinstance(inside, list) else inside.values() if "{" in name and inside else [inside]:
        drop(x, rest)


def named_gaps(*fields: str) -> List[Json]:
    return [{"field": f, "gap": "G2", "requirements": list(GAPS[f])} for f in GAPS if f in fields]


def d8(files: Optional[Json] = None, d1: Optional[Json] = None, readiness: Optional[Json] = None) -> Json:
    given = files or d8_files()
    return A.body_d8(SMALL, lambda key: given[key], d1 or d1_of_d8(), readiness or ready())


class TheRescoringOfD8(unittest.TestCase):
    mine: Json

    @classmethod
    def setUpClass(cls) -> None:
        cls.mine = d8()

    def wrong(self, change: Callable[[Json], Any], mine: Optional[Json] = None) -> List[Json]:
        result = d8_body()
        change(result)
        return A.compare_result(SMALL, "D8", result, mine or self.mine)[1]

    def test_the_numbers_written_by_hand_agree(self) -> None:
        self.assertEqual(self.wrong(lambda b: None), [])

    def test_every_planted_error_is_found(self) -> None:
        changes_: List[Callable[[List[Json]], Any]] = [
            lambda c: c[-1].update(value=99), lambda c: c[-1].update(column="x"), lambda c: c.pop(),
            lambda c: c.append(c[0]), lambda c: c.reverse(), lambda c: c[0].update(value=False)]
        for table in d8_body()["tables"]:
            for n, change in enumerate(changes_):
                with self.subTest(table, n=n):
                    self.assertTrue(self.wrong(lambda b: change(b["tables"][table])))
        for level, rows in d8_body()["rows"].items():
            for field in rows[0]:
                with self.subTest(level, field=field):
                    self.assertTrue(self.wrong(lambda b: b["rows"][level][0].update({field: "other"})))
                    self.assertTrue(self.wrong(lambda b: b["rows"][level][0].pop(field)))
            for change in (lambda r: r.pop(0), lambda r: r.append({**r[0], "unit": 7, "arm": "x"}),
                           lambda r: r.append(r[0]), lambda r: r.reverse()):
                self.assertTrue(self.wrong(lambda b: change(b["rows"][level])))
        for name in ("original", "observed"):
            self.assertTrue(self.wrong(lambda b: b["coverage"].update({name: 3})))
        for need in NEEDS_8:
            self.assertTrue(self.wrong(lambda b: b["coverage"]["usable"].update({need: 3})))
        for n in range(6):
            self.assertTrue(self.wrong(lambda b: b["checks"][n].update(compared=9)))
        # 1 and true are two values
        self.assertTrue(self.wrong(lambda b: b["rows"]["step"][0].update(order_on_ALL=True)))
        self.assertTrue(self.wrong(lambda b: b["rows"]["unit-arm"][0].update(more_than_one_crossing=0)))

    def test_a_transaction_with_two_crossings(self) -> None:
        past = pasts()
        past[1, "S0-100"] = Past().then(10, [[5, 2], [6, 2], [7, 3], [4, 4], [0, 1]], RELAX) \
            .then(30, [[4, 6], [2, 3]], SPLIT, failed=True) \
            .then(80, [[2, 7], [6, 1], [1, 1]], *FIVE[:2], SPLIT).then(640, [])
        hand = d8_body({**HAND_8, (1, "S0-100"): TWO})
        self.assertEqual(A.compare_result(SMALL, "D8", hand, d8(d8_files(losses=past)))[1], [])

    def gap(self, fields: Sequence[str], level: str, named: Optional[str], omitted: Mapping[str, str]) -> None:
        """The result under these gaps of every key is the one by hand, and no other record of the
        readiness check is taken."""
        files, gaps = d8_files(lambda f: without(f, *fields)), named_gaps(*fields)
        wrong = [gaps[1:], [{**gaps[0], "gap": "G3"}, *gaps[1:]], [{**gaps[0], "requirements": []}, *gaps[1:]],
                 *([gaps[::-1]] if len(gaps) > 1 else [])]
        for other in wrong:
            with self.assertRaisesRegex(A.Refused, "names other gaps"):
                d8(files, readiness=ready(*other))
        mine, hand = d8(files, readiness=ready(*gaps)), d8_gap(level, named, omitted)
        self.assertEqual(A.compare_result(SMALL, "D8", hand, mine)[1], [])
        self.assertEqual(json.loads(json.dumps(mine)), hand)

    def test_a_gap_in_what_selects_the_step(self) -> None:
        self.gap(["looks[].stage"], "step", "looks[].stage", {"selected_step": "looks[].stage"})

    def test_a_gap_in_the_windows(self) -> None:
        self.gap(["evidence[][]"], "windows", "evidence[][]", dict.fromkeys(WINDOWS, "evidence[][]"))

    def test_a_gap_in_the_amount_alone(self) -> None:
        self.gap(["looks"], "amount", None, {"amount_coverage": "looks"})

    def test_several_gaps(self) -> None:
        """The class names the first field that the comparison needs, an omission the first that its
        requirement needs."""
        cases: List[Tuple[List[str], str, str, Dict[str, str]]] = [
            (["evidence[][]", "looks"], "windows", "evidence[][]", {
                "reconciliation_all": "evidence[][]", "comparison_post": "evidence[][]",
                "amount_coverage": "looks"}),
            (["looks[].stage", "bodies[].details"], "step", "looks[].stage", {
                "selected_step": "looks[].stage"}),
            (["bodies[].details", "bodies[].labels"], "step", "bodies[].labels", {
                "selected_step": "bodies[].labels"}),
            (["evidence[][]", "bodies[].details"], "step", "evidence[][]", {
                "selected_step": "bodies[].details", **dict.fromkeys(WINDOWS, "evidence[][]")}),
            (["looks", "looks[].stage"], "step", "looks[].stage", {
                "selected_step": "looks[].stage", "amount_coverage": "looks"})]
        for fields, level, named, omitted in cases:
            with self.subTest(fields):
                self.gap(fields, level, named, omitted)

    def test_each_stored_field_absent_in_turn(self) -> None:
        """From every row: a whole result under a gap, or the coverage alone where the key of a row or of
        a join is gone, or where the record of a deployment is left without a key that its type has. From
        one row of a first loss: the coverage alone."""
        stored = [s for s in REGISTERED["stored_fields"] if s["deliverable"] == "D8"]
        every_field = [(s["file"], f["field"], f["needed_for"]) for s in stored for f in s["fields"]]
        line = "the whole line, an array without keys"
        run = "final/protocol.json"
        stops = {(LOOKS, "unit"): "row absent", (LOOKS, "arm"): "row absent", **dict.fromkeys((
            (run, "units[].unit"), (FINAL_ROWS, "unit"), (FINAL_ROWS, "arm"), (FINAL_ROWS, "receipt.sequence"),
            (FINAL_TEXTS, "digest"), ("final/records.jsonl.gz", line)), "join missing"), **dict.fromkeys((
                (FINAL_ROWS, f"record.{n}") for n in ("document", "lineage", "status")), "wrong type")}
        whole = set()
        for file, field, needs in every_field:
            def everywhere(files: Json) -> None:
                if field == line:
                    files[file] = []
                for row in files[file] if isinstance(files[file], list) else [files[file]]:
                    drop(row, field)
            with self.subTest(file=file, field=field):
                # With a field go those inside it, and with the name of its start what the start has.
                gaps = [{"field": f, "gap": "G2", "requirements": n} for g, f, n in every_field
                        if g == file and (f == field or f.startswith(field + ".")
                        or field == "bodies[]" and f.startswith("bodies[].")
                        or field == "units[].start" and f.startswith("starts{id}."))]
                found = d8(d8_files(everywhere), readiness=ready(*gaps))
                if (file, field) in stops:
                    self.assertEqual((list(found), {o["reason"] for o in found["coverage"]["omissions"]}), (
                        ["coverage"], {stops[file, field]}))
                    continue
                whole.add((file, field))
                level = "amount" if needs == ["amount_coverage"] else "windows" if len(needs) == 3 else "step"
                omitted = dict.fromkeys(sorted(needs, key=NEEDS_8.index), field)
                if field == "units[].start":
                    omitted = {"selected_step": "starts{id}.document", "joins": field}
                hand = d8_gap(level, field, omitted)
                self.assertEqual(json.loads(json.dumps(found)), hand)
        self.assertEqual(len(whole) + len(stops), len(every_field))
        self.assertIn((FINAL_TEXTS, "text"), whole)
        # The start alone: every first loss refers to it, so the field is absent for every key.
        found = d8(d8_files(lambda f: f[FINAL_TEXTS][0].pop("text")), readiness=ready(
            {"field": "text", "gap": "G2", "requirements": ["selected_step"]}))
        self.assertEqual(json.loads(json.dumps(found)), d8_gap("step", "text", {"selected_step": "text"}))
        for file, field, _ in every_field:                 # the text 4 is of the first loss alone
            if file in (LOOKS, FINAL_ROWS, FINAL_TEXTS):
                position = {LOOKS: 1, FINAL_ROWS: 2, FINAL_TEXTS: 4}[file]
                with self.subTest("one row", file=file, field=field):
                    found = d8(d8_files(lambda f: drop(f[file][position], field)))
                    self.assertEqual(list(found), ["coverage"])
                    self.assertTrue({o["reason"] for o in found["coverage"]["omissions"]} <= {
                        "row absent", "join missing", "field absent against the writer", "wrong type"})

    def test_what_is_no_gap_gives_the_coverage_alone(self) -> None:
        def text(files: Json) -> None:
            files[FINAL_TEXTS] = files[FINAL_TEXTS][1:]

        def stage(files: Json) -> None:
            del files[LOOKS][1]["looks"][0]["stage"]
        cases: List[Tuple[str, List[Any], Callable[[Json], Any]]] = [
            ("row absent", [LOST[0]], lambda f: f[LOOKS].pop(1)),
            ("row twice", [LOST[0]], lambda f: f[LOOKS].append(f[LOOKS][1])),
            ("row twice", [LOST[0]], lambda f: f[FINAL_ROWS].append(f[FINAL_ROWS][0])),
            ("join missing", LOST, text), ("join missing", [LOST[0]], lambda f: f[FINAL_ROWS].pop(1)),
            ("join missing", LOST, lambda f: f["final/records.jsonl.gz"].__delitem__(slice(1, None))),
            ("join missing", [LOST[0]], lambda f: f[LOOKS][1]["evidence"].pop()),
            ("field absent against the writer", [LOST[0]], stage),
            ("wrong type", [LOST[0]], lambda f: f[LOOKS][1]["looks"][0].update(stage=1))]
        for reason, keys, change in cases:
            with self.subTest(reason):
                found = d8(d8_files(change))
                self.assertEqual(list(found), ["coverage"])
                self.assertEqual([(o["key"], o["reason"]) for o in found["coverage"]["omissions"]],
                                 [(k, reason) for k in keys])

    def test_the_readiness_record(self) -> None:
        more, fewer, failed, kind = ready(), ready(), ready(), ready()
        more["the keys checked"].append({**more["the keys checked"][0], "key": [1, "S0-1000"]})
        fewer["the keys checked"].pop()
        failed["every failure with its key and kind"] = [{"key": [1, "S0"], "kind": "x"}]
        kind["the keys checked"][0]["failure with its kind"] = "x"
        for why, record in (("other keys", more), ("other keys", fewer), ("names a failure", failed),
                            ("names a failure", kind), ("other gaps", ready(
                                {"field": "looks", "gap": "G2", "requirements": ["amount_coverage"]}))):
            with self.subTest(why), self.assertRaisesRegex(A.Refused, why):
                d8(readiness=record)

    def test_an_applied_step_that_does_not_qualify_on_all_records(self) -> None:
        """Without the record of the first window the split is tied at 19 on ALL as well."""
        with self.assertRaisesRegex(A.Refused, r"unit 1, S0, step 1: .* not qualify on ALL$"):
            d8(d8_files(lambda f: f[LOOKS][1]["evidence"][0].__setitem__(slice(None), [[0, 2]])))

    def test_each_link_that_does_not_hold(self) -> None:
        links = REGISTERED["definitions"]["D4"]["link"].split("; ")

        def rows(f: Json) -> List[Json]:                   # 0 to 3 are of unit 1 under S0, 2 is that of k
            found: List[Json] = f[FINAL_ROWS]
            return found

        def resealed(f: Json, change: Callable[[Json], Any]) -> None:
            """An event of the last transaction changed, with every digest made right again."""
            past = pasts()[1, "S0"].made[:2]
            change(past[1])
            row, made, _ = A.chained(1, past, DARK, "S0")
            f[LOOKS][1] = row
            f[FINAL_ROWS][:4] = made

        def start(f: Json) -> None:
            f["final/protocol.json"]["starts"]["a"]["document"] = f["final/protocol.json"]["true"]
        cases: List[Tuple[str, Callable[[Json], Any]]] = [
            (links[2], lambda f: f[FINAL_TEXTS][0]["text"]["problem"].update(name="x")),
            (links[3], lambda f: rows(f)[2]["bodies"][0].update(look=9)),
            (links[3], lambda f: rows(f)[2]["bodies"].reverse()),
            (links[4], lambda f: rows(f)[1]["record"].update(status="other")),
            (links[4], lambda f: rows(f)[1]["receipt"].update(deployment=A.mark("x"))),
            (links[5], lambda f: rows(f)[2]["receipt"].update(root=A.mark("x"))),
            (links[5], lambda f: rows(f)[1]["receipt"].update(previous_root=A.mark("x"))),
            (links[6], start),
            (links[0], lambda f: resealed(f, lambda k: k.update(document=DARK))),
            *(("not that of the replay", lambda f, field=field, value=value: resealed(
                f, lambda k: k["events"][0].update({field: value})))
              for field, value in (("head", "x"), ("entry", "x"), ("id_map", {
                  "kept": [], "created": [], "retired": [], "restored": []}))),
            ("permanent at once", lambda f: resealed(f, lambda k: k["events"][1].update(
                status="provisional"))),
            ("do not fit", lambda f: f[LOOKS][1]["looks"][0].update(end=15)),
            ("do not fit", lambda f: f[LOOKS][2]["looks"][1].update(sequence=3)),
            ("the look k failed", lambda f: (f[LOOKS][1]["looks"][1].update(failed="x", stage="x"), [
                x.update(sequence=2) for x in f[LOOKS][1]["looks"][1:]])),
            ("the format, the set", lambda f: f["final/protocol.json"].update(set="validation")),
            ("without a positive count", lambda f: f[LOOKS][1]["evidence"][0][0].__setitem__(1, 0))]
        for why, change in cases:
            with self.subTest(why[:50]), self.assertRaisesRegex(A.Refused, re.escape(why)):
                d8(d8_files(change))

    def test_d1_and_the_documents(self) -> None:
        def flag(row: Json) -> None:                       # a recovery that the document does not give
            row.update(look_ends=[10, 30, 80, 640], recovered_at_look=[True, False, False, False], k=30)
        for why, change in (
                ("parent keys", lambda rows: rows.pop()), ("parent keys", lambda rows: rows.reverse()),
                ("other looks i and k", lambda rows: rows[1].update(k=640)),
                ("other looks i and k", lambda rows: rows[1].update(at_risk=False)),
                ("the look k failed", lambda rows: flag(rows[2]))):
            with self.subTest(why):
                d1 = d1_of_d8()
                change(d1["rows"]["unit-arm"])
                with self.assertRaisesRegex(A.Refused, why):
                    d8(d1=d1)
        past = pasts()
        past[1, "S0"] = Past().then(10, [[4, 1]]).then(20, [[2, 9]], RELAX)
        with self.assertRaisesRegex(A.Refused, "another family status"):
            d8(d8_files(losses=past))

    def test_what_comes_after_the_loss_is_not_read(self) -> None:
        def change(files: Json) -> None:
            files[LOOKS][1]["looks"][2].update(failed=7, sequence="x")
            files[LOOKS][1]["evidence"][2] = "x"
            files[FINAL_ROWS][3]["record"] = "x"
        self.assertEqual(d8(d8_files(change)), self.mine)


class TheArithmeticOfD8(unittest.TestCase):
    def head(self, *patches: Any) -> Any:
        past = Past().then(10, [], RELAX)
        return past.then(20, [], *patches).head() if patches else past.head()

    def test_the_reading_of_a_record_against_hand_answers(self) -> None:
        """`tests.t15_integrity` on the document with three uses of the prior's parameter."""
        self.assertEqual(t15_integrity.state_of([["lit", ["i"]], ["soft", ["j"]], ["still", []]]),
                         frozenset({("lit", ("i",)), ("soft", ("j",)), ("still", ())}))
        up, down, low, high = ("h", True), ("h", False), ("h", True), ("h", False)
        model = t15_integrity.Model(self.head(THREE).document())
        self.assertEqual([t15_integrity.trials(model, x) for x in WORDS], [
            [("h", True)], [("h", False)], [down, low], [up, low], [up, low], [up, high], None, None,
            [down, low]])
        # labels that give one state; a wrong state; from the goal; no initial state
        model = t15_integrity.Model(self.head().document())
        self.assertEqual([t15_integrity.trials(model, x) for x in RECORDS[4:]], [[], None, None, None, None])

    def test_the_uses_of_a_parameter(self) -> None:
        """Opposite sides of one parameter, a record that gives no trial, one that is impossible."""
        judge, entry = A.Judge([*WORDS, pressed([LIT_I], [LIT_I])]), self.head()
        soft = LiftedLiteral(Predicate(PredicateName("soft"), ("x",)))
        head = self.head((patch.SplitCase(NODE, NODE + "#0", soft, Bernoulli("learned_1", "down", "up")),))
        found = judge.score(entry, head, {0: 2, 1: 1, 2: 3, 3: 5, 4: 7, 5: 11, 8: 13, 9: 17})
        self.assertEqual(found.against, 11)
        self.assertEqual(found.uses, {"h": {PRIOR: [2, 1]}, "learned_1": {
            FIRST_CASE: [13, 7], SECOND_CASE: [5, 3]}})
        # 2! 1! / 4! for the prior, 18! 10! / 29! for the other, and the price of one dependency
        f = math.factorial
        self.assertEqual(Fraction(*found.weight), Fraction(f(2) * f(18) * f(10), f(4) * f(29) * 8))
        self.assertEqual(list(judge.read(head)[2]["learned_1"]), [FIRST_CASE, SECOND_CASE])
        nothing = judge.score(entry, head, {})
        self.assertEqual((nothing.against, Fraction(*nothing.weight)), (0, Fraction(1, 8)))

    def test_a_prior_that_is_no_integer(self) -> None:
        priors = {"p": (Fraction(1, 2), Fraction(2, 3))}
        half, third, both = Fraction(1, 2), Fraction(2, 3), Fraction(7, 6)
        self.assertEqual(Fraction(*A.likelihood(priors, {"p": [2, 1]})),
                         half * (half + 1) * third / (both * (both + 1) * (both + 2)))

    def test_the_order(self) -> None:
        def scored(against: int, above: int, below: int) -> A.Scored:
            return A.Scored(against, (above, below), {})
        one = scored(3, 2, 7)
        for other, factor, expected in (
                (scored(3, 200, 7), 100, (0, "weight", BY_W)), (scored(3, 200, 7), 99, (1, "weight", Q)),
                (scored(3, 2000, 71), 100, (-1, "weight", BY_W)),
                (scored(2, 1, 10 ** 400), 10000, (1, "contradicted records", Q)),
                (scored(4, 10 ** 400, 1), 19, (-1, "contradicted records", BY_COUNT))):
            found = A.compared(one, other, factor)
            self.assertEqual((found.order, found.decided, found.word()), expected)
        for factor in (0, -19, 19.0, True, "19", None):
            with self.assertRaisesRegex(A.Refused, "positive integer"):
                A.compared(one, one, factor)
        # Exactly 100 times: one success that is explained for nothing, and 798 failures, at the price 8.
        judge, entry = A.Judge(WORDS), self.head()
        pair = [judge.score(entry, h, {4: 1, 2: 798}) for h in (entry, self.head(SPLIT))]
        self.assertEqual([A.compared(*pair, n).order for n in (99, 100, 101)], [1, 0, -1])

    def test_the_price_is_the_product_of_the_counts(self) -> None:
        """The delivered scorer's on no evidence, against a count made here from the written JSON."""
        def elements(document: Json) -> Dict[Any, int]:
            domain, out = document["domain"], {}
            for s in domain["skills"]:
                names = {**{c["name"]: c["type"] for c in domain.get("constants", [])},
                         **dict(zip(s["parameters"], s["parameter_types"]))}

                def literals(fluent: bool) -> int:
                    return sum(math.prod(sum(t == want for t in names.values()) for want in p["param_types"])
                               for p in domain["predicates"] if p.get("fluent", True) or not fluent)
                equal = sum(c["type"] == t for t in s["parameter_types"]
                            for c in domain.get("constants", []))
                outcomes = s.get("outcomes") or [
                    {"label": s["outcome_label"], "effects": s.get("effects", [])}]
                for node, cases in [("", s.get("outcome_cases") or []),
                                    *(s.get("observation_cases") or {}).items()]:
                    for c in cases:
                        for a in c["when"]:
                            atom = a.get("equals") or a["literal"]
                            out[s["name"], node, json.dumps(atom, sort_keys=True)] = literals(False) + equal
                for o in outcomes:
                    for e in o["effects"]:
                        out[s["name"], o["label"], e["positive"], json.dumps(
                            e["predicate"], sort_keys=True)] = 2 * len(outcomes) * literals(True)
            return out

        def expected(entry: Json, document: Json) -> int:
            old = elements(entry)
            return math.prod(n for k, n in elements(document).items() if k not in old)
        judge, entry, heads = A.Judge([]), self.head(), [self.head(*FIVE[:n]) for n in range(6)]
        self.assertEqual([judge.price(entry, h) for h in heads], [1, 1, 24, 24, 576, 4608])
        self.assertEqual([expected(entry.document(), h.document()) for h in heads],
                         [1, 1, 24, 24, 576, 4608])
        self.assertEqual(judge.price(heads[5], entry), 1)  # what is taken away costs nothing
        # The door domain: every start of T14 priced from the true document, and the other way round.
        true = patch.open_lineage(t12_corpus.base_document("wedge"))
        prices = set()
        for x in door_injections("wedge"):
            other = patch.open_lineage(x.document)
            for a, b in ((true, other), (other, true)):
                found = judge.price(a, b)
                prices.add(found)
                self.assertEqual(found, expected(a.document(), b.document()))
        self.assertGreater(len(prices), 3)

    def test_a_record_of_another_interface(self) -> None:
        reading = A.Reading(self.head())
        for record in WORDS:
            A.check_words(reading, record)
        for record in (
                ["initial", [["wet", ["i"]]]], ["initial", [["soft", ["k"]]]], ["initial", [["soft", []]]],
                ["step", [], "Press(k)", [], ["lo"]], ["step", [], "Pull(i)", [], ["lo"]],
                ["step", [], "Press(i,j)", [], ["lo"]], ["step", [], "Press(i)", [["wet", ["i"]]], ["lo"]],
                pressed([], [], "no"), ["step", [], "Press(i)", [], []], ["begin", []],
                ["step", [], "Press(i)", [], ["lo", "lo"]]):
            with self.subTest(record), self.assertRaisesRegex(A.Refused, "not one of the interface"):
                A.check_words(reading, record)
        with self.assertRaisesRegex(A.Refused, "not one of the interface"):
            d8(d8_files(lambda f: f["final/records.jsonl.gz"][2].__setitem__(2, "Pull(i)")))


class ThePassOfD8(unittest.TestCase):
    def run_it(self, change: Callable[[Json], Any] = lambda b: None, files: Optional[Json] = None,
               spoil: Callable[[Path], Any] = lambda root: None, body: Optional[Json] = None,
               gaps: Sequence[Json] = (), unread: Sequence[str] = ()) -> Tuple[int, Path]:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root, scratch = Path(folder.name) / "tree", Path(folder.name) / "scratch"
        root.mkdir()
        scratch.mkdir()
        body = body or d8_body()
        change(body)
        A.constructed(root, files or d8_files(), last="d8", unread=unread, bodies={
            "d1": d1_of_d8(), "d8_readiness": ready(*gaps), "d8": body})
        spoil(root)
        return A.perform(root, "d8_audit", scratch), root

    def record(self, root: Path, name: str) -> Json:
        found: Json = json.loads((root / LOGS / name).read_bytes())
        return found

    def test_an_agreement(self) -> None:
        code, root = self.run_it()
        self.assertEqual(code, 0)
        for kind, name in next(p for p in REGISTERED["passes"] if p["key"] == "d8_audit")["records"].items():
            self.assertEqual(set(self.record(root, name)), set(REGISTERED["records"][kind]))
        output = self.record(root, "d8_audit.output.json")
        self.assertEqual(output["values compared and mismatches"]["mismatches"], 0)
        self.assertEqual(output["the sentence of the limit"], REGISTERED["records"]["limit_sentence"])
        header = json.loads((root / "docs/thesis/results/t16a/d8_rescore.json").read_bytes())["header"]
        self.assertEqual([Path(x["path"]).name for x in header["inputs"]], [
            "protocol.json", "texts.jsonl.gz", "records.jsonl.gz", "unit_arms.jsonl.gz",
            "deployments.jsonl.gz", "d1_final.json"])

    def test_the_header_has_the_inputs_that_had_to_be_read(self) -> None:
        """Without the windows nothing names a record, and without the digests nothing a text."""
        def unnamed(files: Json) -> None:
            run = files["final/protocol.json"]
            del run["true"], run["starts"]["a"]["document"]
            for row in files[FINAL_ROWS]:
                row.pop("record", None)
        six = [{"field": f, "gap": "G2", "requirements": ["selected_step"]} for f in (
            "starts{id}.document", "true", "record", "record.document", "record.lineage", "record.status")]
        windows = dict.fromkeys(WINDOWS, "evidence[][]")
        records, texts = "final/records.jsonl.gz", FINAL_TEXTS
        cases: List[Tuple[Callable[[Json], Any], Sequence[Json], Json, str, str]] = [
            (lambda f: without(f, "evidence[][]"), named_gaps("evidence[][]"),
             d8_gap("windows", "evidence[][]", windows), records, texts),
            (unnamed, six, d8_gap("step", "starts{id}.document", {"selected_step": "starts{id}.document"}),
             texts, records),
            (lambda f: None, (), d8_body(), "", records)]
        for change, gaps, body, unread, other in cases:
            for absent, code in (([unread], 0), ([], 1 if unread else 0), ([other], 1)):
                with self.subTest(unread=unread, absent=absent):
                    ended, root = self.run_it(files=d8_files(change), body=body, gaps=gaps, unread=absent)
                    self.assertEqual(ended, code)
                    if code:
                        output = self.record(root, "failed-1.d8_audit.output.json")
                        self.assertEqual([x["at"] for x in output[
                            "its own coverage counts and the mismatches with the result file"]["mismatches"]],
                            [["header: the inputs, in order, with their digests"]])

    def test_a_mismatch_is_withheld(self) -> None:
        def change(body: Json) -> None:
            body["rows"]["unit-arm"][0]["class_on_POST"] = Q
            body["tables"]["T8.1"][0]["value"] = 77
        code, root = self.run_it(change)
        self.assertEqual(code, 1)
        self.assertFalse((root / LOGS / "d8_audit.completion.json").exists())
        found = self.record(root, "failed-1.d8_audit.output.json")[
            "its own coverage counts and the mismatches with the result file"]["mismatches"]
        self.assertEqual([x["at"][-1] for x in found], ["class_on_POST", "value"])
        self.assertEqual([(x["report"], x["count"]) for x in found], [("withheld", "withheld")] * 2)

    def test_a_step_that_fails_leaves_no_output(self) -> None:
        code, root = self.run_it(files=d8_files(
            lambda f: f[LOOKS][1]["evidence"][0].__setitem__(slice(None), [[0, 2]])))
        self.assertEqual(code, 1)
        self.assertEqual(sorted(p.name for p in (root / LOGS).iterdir() if "audit" in p.name), [
            "failed-1.d8_audit.resources.json", "failed-1.d8_audit.run.json"])
        self.assertIn("does not qualify on ALL", json.dumps(self.record(root, "failed-1.d8_audit.run.json")))

    def test_no_score_before_the_readiness_record(self) -> None:
        def spoil(root: Path) -> None:
            (root / LOGS / "d8_readiness.completion.json").unlink()
            A.git(root, "-c", "user.name=x", "-c", "user.email=x", "-c", "commit.gpgsign=false", "commit",
                  "-qam", "x")
        with mock.patch.object(A, "records_preflight", return_value=[]), \
                mock.patch.object(A, "body_d8") as body:
            code, root = self.run_it(spoil=spoil)
        body.assert_not_called()
        self.assertEqual(code, 1)
        self.assertIn("d8_readiness has no completion record",
                      json.dumps(self.record(root, "failed-1.d8_audit.run.json")))


class TheModule(unittest.TestCase):
    def test_it_imports_no_other_module_of_the_phase(self) -> None:
        names = []
        for node in ast.walk(ast.parse(Path(A.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names += [f"{node.module}.{a.name}" for a in node.names]
        self.assertTrue(names)
        self.assertEqual([n for n in names if "t16a" in n], [])
        # What gives a document its meaning (ADR 2.4), and nothing else of the repository.
        self.assertEqual({n for n in names if n.split(".")[0] in (
            "tests", "pomdp", "shared", "domains", "runtime", "app", "kit")}, {
            "tests.t12_corpus.base_document", "tests.t13_eval.compare_families",
            "tests.t13_runs.door_injections", "pomdp.patch", "pomdp.patch.LOAD_STAMP",
            "pomdp.patch.accept", "pomdp.patch.structure_digest", "pomdp.patch.SetDistribution",
            "pomdp.changes.Bench", "pomdp.changes.Event", "pomdp.ground.Grounding",
            "pomdp.reference.ReferenceModel", "pomdp.patch.apply", "pomdp.patch.open_lineage",
            # release_D8.two_computations.audit
            "tests.t15_integrity.Model", "tests.t15_integrity.trials", "pomdp.score.Scorer",
            "pomdp.score.Evidence", "pomdp.score.start_model"})

    def test_it_loads_the_definition_layer_only_where_it_is_used(self) -> None:
        code = "import sys, tests.t16a_audit; print([m for m in sys.modules if m.startswith('pomdp')])"
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=A.ROOT, capture_output=True,
                              text=True, check=True)
        self.assertEqual(done.stdout.strip(), "[]")

    def test_the_copied_names_are_those_of_the_source(self) -> None:
        self.assertEqual(A.ENDS, ENDS)
        self.assertEqual(set(A.T14_ARMS), {t14_runs.S_ARM, *t14_runs.LLM_ARMS})
        self.assertEqual(A.LIMITS, {"S": (hybrid_r1.PATCHES, 0),
                                    "LS": (hybrid_r1.ROUNDS, hybrid_r1.ROUNDS),
                                    "H": (hybrid_r1.PATCHES, hybrid_r1.ROUNDS)})
        self.assertEqual(REGISTERED["operation_kinds"]["closed_list"],
                         [c.NAME for c in patch.OPERATIONS])

    def test_the_copied_literals_of_t15_are_those_of_the_writer(self) -> None:
        self.assertEqual(A.VALIDATION_FORM[0], t15_eval.RAW_FORMAT)
        self.assertEqual((A.CHANGE, A.WITHDRAW, A.STATUS),
                         (changes.CHANGE, changes.WITHDRAW, changes.STATUS))
        self.assertEqual((A.TESTED_CHANGE, *A.FORCED, A.RELAXED),
                         (admissible.TESTED, admissible.F1, admissible.F2, admissible.F1))
        self.assertEqual(A.NO_LOG, deployment.EMPTY_ROOT)
        self.assertEqual((A.PERMANENT, A.FINAL_FORM), (changes.PERMANENT, (t15_eval.RAW_FORMAT, "final")))
        self.assertEqual(A.sealed(DARK), deployment.sha256(deployment.canonical(DARK)))

    def test_it_knows_every_registered_type(self) -> None:
        for name in OBSERVED:
            A.fields_of(REGISTERED, name)
        self.assertTrue(A.fields_of(REGISTERED, "D8", "d8_readiness"))


if __name__ == "__main__":
    unittest.main()
