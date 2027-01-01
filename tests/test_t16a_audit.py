"""T16A, cards S5b and S8: the independent count of the structural preflight and the independent
computation of D1, on constructed inputs and on results written by hand. No file of T14 or T15 is
opened."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import resource
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from unittest import mock

from tests import t16a_audit as A

Json = Dict[str, Any]
KEY = "preflight_audit"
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
        return A.compare_d1(SIX, result, mine or d1_mine())[1]

    def test_the_numbers_written_by_hand_agree(self) -> None:
        compared, wrong = A.compare_d1(SIX, d1_body(), d1_mine())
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
        self.assertTrue(A.compare_d1(SIX, None, d1_mine())[1])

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
                self.assertTrue(A.compare_d1(SIX, mine, mine)[1])
        mine = d1_mine(lambda files: files["final/results.json"]["recovery"][1].update(relapsed=4))
        self.assertTrue(A.compare_d1(SIX, mine, mine)[1])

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
        A.constructed(root, d1_files(), d1=result, change=six_units)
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


class TheModule(unittest.TestCase):
    def test_it_imports_no_other_module_of_the_phase(self) -> None:
        names = []
        for node in ast.walk(ast.parse(Path(A.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names += [f"{node.module}.{a.name}" for a in node.names]
        self.assertTrue(names)
        self.assertEqual([n for n in names if "t16a" in n or n.startswith("tests")], [])

    def test_it_knows_every_registered_type(self) -> None:
        for name in OBSERVED:
            A.fields_of(REGISTERED, name)


if __name__ == "__main__":
    unittest.main()
