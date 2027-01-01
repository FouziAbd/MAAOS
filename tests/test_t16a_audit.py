"""T16A, card S5b: the independent count of the structural preflight, on constructed inputs and a
report written by hand. No file of T14 or T15 is opened."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import resource
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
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
