"""Thesis phase T11: the quiet reading of the T10 test runs (ADR `docs/decisions/T10_REPAIR.md`,
Amendment 7; the cleanup of DEBT-T10-WEAK-PRECONDITION), harness `tests/t10_quiet.py`.

Default suite, offline, no Julia, no LLM. The rule on hand-made inputs (exactly half flagged is
not quiet; an unsolved point gives no reading; the flag is strict); the harness's checks that
refuse files it does not reproduce; the committed `docs/thesis/results/t10/repaired_quiet.json`
regenerated from the committed files and compared byte for byte (under a second); and the
reading's counts against the numbers the result modules of the two runs already pin; and the
committed file against the state block below, literals recomputed by the independent reviewer
with its own code (so a change of the harness that regenerates the file is still caught).

`MAAOS_T10_QUIET_FILE` points the file checks at another copy (used for the mutation checks).
"""
from __future__ import annotations

import ast
import collections
import copy
import json
import os
import pathlib
import unittest
from typing import Any, Dict, List, Tuple

from tests import t10_curves as tc
from tests import t10_quiet as q
from tests.test_t10_results import CONTROL_NUMBERS as T1_CONTROL_NUMBERS
from tests.test_t10_results import GATED_NUMBERS as T1_GATED_NUMBERS
from tests.test_t10_results2 import EXPECTED_EVERY_ARM as T2_EVERY_ARM
from tests.test_t10_results2 import EXPECTED_ROWS as T2_ROWS

# ═══ THE STATE OF THE COMMITTED FILE ═══════════════════════════════════════════════════════════
# The only literals of the reading; recomputed independently (T11 review, 2026-12-20).
#
#: Per run: repaired candidates, quiet, not quiet, without a reading.
EXPECTED_TOTALS: Dict[str, Tuple[int, int, int, int]] = {
    "t10test1": (88, 87, 1, 0), "t10test2": (36, 36, 0, 0)}
#: Per run: flagged windows (of 800) -> number of candidates.
EXPECTED_FLAGGED: Dict[str, Dict[int, int]] = {
    "t10test1": {40: 55, 52: 32, 800: 1}, "t10test2": {40: 21, 52: 15}}
#: Per run: the candidates that are not quiet: (candidate, flagged, windows, members).
EXPECTED_NOT_QUIET: Dict[str, List[Tuple[str, int, int, List[Tuple[str, str]]]]] = {
    "t10test1": [("gemma4-31b-cloud-s04-typed", 800, 800,
                  [("gemma4:31b-cloud/typed", "gemma4-31b-cloud-s04-typed")])],
    "t10test2": []}
#: The arms whose "repaired and quiet" differs from "repaired": (run, row) -> (repaired, quiet).
#: Every other arm of both runs: equal.
EXPECTED_CHANGED_ARMS: Dict[Tuple[str, str], Tuple[int, int]] = {
    ("t10test1", "gemma4:31b-cloud/typed"): (14, 13)}
#: The starts whose items 3-5 read again differ from the stored ones: (run, start) -> the
#: re-read numbers. Every other start of both runs: items 3, 4 and 5 equal to the stored ones.
EXPECTED_CHANGED_ITEMS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("t10test1", "gemma4:31b-cloud"): {
        "item_3": (13, True),                                   # (repaired, passes)
        "item_4": (13, "1/8192", True),                         # (difference, p, passes)
        "item_5": (-0.004112666195763492, 0.5717761230961961, True),   # (R-F, R-U, passes)
        "item_5_stored": (-0.15607668815935147, 0.4211879789245893, False)}}
# ═══ end of the state block ════════════════════════════════════════════════════════════════════

COMMITTED = pathlib.Path(os.environ.get("MAAOS_T10_QUIET_FILE") or tc.RESULTS / q.OUT_FILE)
GATED = "gemma4:31b-cloud"


def committed() -> Dict[str, Any]:
    return json.loads(COMMITTED.read_text(encoding="utf-8"))


def windows_of(entries: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Hand-made alarm windows: key -> (value_b0, window means of W = 50)."""
    return {k: {"value_b0": v, "windows": {str(q.WINDOW): means}}
            for k, (v, means) in entries.items()}


class TestTheRule(unittest.TestCase):
    def test_the_boundary(self):
        self.assertEqual(q.reading_of(399, 800, 0), "quiet")
        self.assertEqual(q.reading_of(400, 800, 0), "not quiet")     # exactly half
        self.assertEqual(q.reading_of(401, 800, 0), "not quiet")
        self.assertEqual(q.reading_of(0, 800, 0), "quiet")
        self.assertEqual(q.reading_of(1, 2, 0), "not quiet")
        self.assertEqual(q.reading_of(0, 1, 0), "quiet")

    def test_an_unsolved_point_gives_no_reading(self):
        self.assertEqual(q.reading_of(0, 760, 1), "no reading")
        self.assertEqual(q.reading_of(0, 0, 0), "no reading")
        self.assertEqual(q.reading_of(None, 800, 0), "no reading")

    def test_a_candidate_on_hand_made_windows(self):
        # gap = 1.0 - mean; threshold 0.5: means 0.4 (gap 0.6) flagged, 0.5 (gap 0.5) NOT
        # flagged (strict), 0.9 not flagged
        w = windows_of({"a": (1.0, [0.4, 0.5, 0.9, 0.4]), "b": (1.0, [0.9, 0.9, 0.9, 0.4])})
        r = q.candidate_reading(["a", "b"], w, 0.5)
        self.assertEqual((r["flagged"], r["windows"], r["share"], r["reading"], r["quiet"]),
                         (3, 8, 3 / 8, "quiet", True))
        r = q.candidate_reading(["a", "a"], w, 0.5)                   # 4 of 8: half
        self.assertEqual((r["flagged"], r["windows"], r["reading"], r["quiet"]),
                         (4, 8, "not quiet", False))
        r = q.candidate_reading(["a", None], w, 0.5)                  # an unsolved point
        self.assertEqual((r["unsolved_points"], r["share"], r["reading"], r["quiet"]),
                         (1, None, "no reading", False))
        r = q.candidate_reading(["a", "missing"], w, 0.5)             # a key without windows
        self.assertEqual(r["reading"], "no reading")


class TestTheHarnessRefusesWhatItDoesNotReproduce(unittest.TestCase):
    """The reading stops when its path, run on the stored sets, does not give the stored items
    and per-set counts; item 5 is then written as not computed."""

    doc: Dict[str, Any]
    windows: Dict[str, Any]
    summary: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        base = q.results_dir("t10test2", tc.RESULTS)
        cls.doc = json.loads((base / tc.RESULT_FILE).read_text(encoding="utf-8"))
        cls.windows = json.loads((base / tc.WINDOWS_FILE).read_text(encoding="utf-8"))
        cls.summary = json.loads(q.repair_file("t10test2", tc.RESULTS)
                                 .read_text(encoding="utf-8"))

    def read(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        return q.read_run("t10test2", doc, self.windows, self.summary, [])

    def test_the_committed_parts_read(self):
        self.assertTrue(self.read(self.doc)["gate"][GATED]["item_5"]["computed"])

    def test_a_changed_stored_item_3_or_4_stops_it(self):
        for item, field in (("item_3", "repaired"), ("item_4", "difference")):
            doc = copy.deepcopy(self.doc)
            doc["gate"][GATED][item][field] -= 1
            with self.subTest(item=item), self.assertRaisesRegex(RuntimeError, item):
                self.read(doc)

    def test_a_changed_flagged_count_stops_it(self):
        doc = copy.deepcopy(self.doc)
        doc["alarm"]["sets"][f"{GATED}/prose"][str(q.WINDOW)]["flagged"] += 1
        with self.assertRaisesRegex(RuntimeError, "flagged windows"):
            self.read(doc)

    def test_a_changed_item_5_is_not_computed(self):
        doc = copy.deepcopy(self.doc)
        doc["gate"][GATED]["item_5"]["lower_bound_r_minus_f"] += 1e-9
        item = self.read(doc)["gate"][GATED]["item_5"]
        self.assertFalse(item["computed"])
        self.assertNotIn("quiet", item)

    def test_another_run_stops_it(self):
        doc = copy.deepcopy(self.doc)
        doc["settings"]["provenance"]["run"] = "t10test1"
        with self.assertRaisesRegex(RuntimeError, "provenance run"):
            self.read(doc)


class TestTheCommittedFile(unittest.TestCase):
    def test_regenerated_byte_for_byte(self):
        self.assertTrue(COMMITTED.exists(), f"{COMMITTED} is not committed")
        self.assertEqual(q.dumps(q.document()), COMMITTED.read_text(encoding="utf-8"))

    def test_the_inputs_are_the_committed_files(self):
        """The input names are repository-relative and their sha256 are the result files' own
        provenance where the result file records one (repair.json)."""
        for run, r in committed()["runs"].items():
            names = [x["file"] for x in r["inputs"]]
            self.assertTrue(all(n.startswith("docs/thesis/results/t10/") for n in names))
            doc = json.loads((q.results_dir(run, tc.RESULTS) / tc.RESULT_FILE)
                             .read_text(encoding="utf-8"))
            repair = doc["settings"]["provenance"]["repair"]
            self.assertIn({"file": repair["file"], "sha256": repair["sha256"]}, r["inputs"])

    def test_the_constants_and_the_note(self):
        d = committed()
        self.assertEqual(list(d["runs"]), list(q.RUNS))
        self.assertIn("Post hoc", d["note"])
        self.assertIn("stored G2 verdicts", d["note"])
        for run, r in d["runs"].items():
            doc = json.loads((q.results_dir(run, tc.RESULTS) / tc.RESULT_FILE)
                             .read_text(encoding="utf-8"))
            self.assertEqual(r["constants"]["tau"], doc["alarm"]["tau"]["50"])
            self.assertEqual((r["constants"]["window"], r["constants"]["streams"],
                              r["constants"]["n"], r["constants"]["windows_per_point"],
                              r["constants"]["windows_per_candidate"]),
                             (50, 20, 100, 40, 800))

    def test_every_candidate_has_800_windows_and_its_members(self):
        for run, r in committed()["runs"].items():
            doc = json.loads((q.results_dir(run, tc.RESULTS) / tc.RESULT_FILE)
                             .read_text(encoding="utf-8"))
            arm_members = sorted((name, m["sample"], m["candidate"])
                                 for name, s in doc["sets"].items() if s["arm"]
                                 for m in s["members"])
            listed = sorted((m["set"], m["sample"], c["candidate"]) for c in r["candidates"]
                            for m in c["members"])
            self.assertEqual(listed, arm_members, run)
            for c in r["candidates"]:
                with self.subTest(run=run, candidate=c["candidate"]):
                    self.assertEqual((c["points"], c["windows"], c["unsolved_points"]),
                                     (20, 800, 0))
                    self.assertEqual(c["quiet"], 2 * c["flagged"] < 800)
            t = r["totals"]
            self.assertEqual(t["quiet"] + t["not_quiet"] + t["no_reading"], t["candidates"])
            self.assertEqual(t["candidates"], len(r["candidates"]))

    def test_the_stored_items_are_copied(self):
        for run, r in committed()["runs"].items():
            doc = json.loads((q.results_dir(run, tc.RESULTS) / tc.RESULT_FILE)
                             .read_text(encoding="utf-8"))
            self.assertEqual(list(r["gate"]), list(doc["gate"]))
            for start, g in r["gate"].items():
                for item in ("item_3", "item_4", "item_5"):
                    self.assertEqual(g[item]["stored"], doc["gate"][start][item])
                self.assertEqual(g["gated"], doc["gate"][start]["gated"])
                self.assertIsInstance(g["item_6"], str)


class TestAgainstTheNumbersAlreadyPinned(unittest.TestCase):
    def test_t10test2_every_arm_and_the_rows(self):
        arms = committed()["runs"]["t10test2"]["arms"][GATED]
        self.assertEqual((sum(a["flagged"] for a in arms.values()),
                          sum(a["windows"] for a in arms.values())), T2_EVERY_ARM)
        for arm, a in arms.items():
            with self.subTest(arm=arm):
                self.assertEqual(a["repaired"], T2_ROWS[f"{GATED}/{arm}"][0])
                self.assertEqual(a["samples"], 20)

    def test_t10test1_the_gated_typed_arm_and_the_control(self):
        arms = committed()["runs"]["t10test1"]["arms"]
        typed = arms[GATED]["typed"]
        self.assertEqual(typed["repaired"], T1_GATED_NUMBERS["repaired_typed"])
        self.assertEqual(typed["flagged"] / typed["windows"], T1_GATED_NUMBERS["false_alarms"])
        self.assertEqual(arms[GATED]["public_log"]["repaired"],
                         T1_GATED_NUMBERS["repaired_public_log"])
        for arm in ("typed", "prose", "public_log"):
            self.assertEqual(arms["control"][arm]["repaired"],
                             T1_CONTROL_NUMBERS[f"repaired_{arm}"])

    def test_the_counts_per_arm_add_up(self):
        for run, r in committed()["runs"].items():
            for start, arms in r["arms"].items():
                for arm, a in arms.items():
                    with self.subTest(run=run, row=f"{start}/{arm}"):
                        self.assertEqual(a["repaired"], a["repaired_and_quiet"]
                                         + len(a["repaired_not_quiet"])
                                         + len(a["repaired_no_reading"]))
                        self.assertEqual(a["windows"], 800 * a["repaired"])


class TestTheStateOfTheCommittedFile(unittest.TestCase):
    def test_the_candidates(self):
        for run, r in committed()["runs"].items():
            with self.subTest(run=run):
                t = r["totals"]
                self.assertEqual((t["candidates"], t["quiet"], t["not_quiet"], t["no_reading"]),
                                 EXPECTED_TOTALS[run])
                self.assertEqual(dict(collections.Counter(c["flagged"]
                                                          for c in r["candidates"])),
                                 EXPECTED_FLAGGED[run])
                self.assertEqual([(c["candidate"], c["flagged"], c["windows"],
                                   [(m["set"], m["sample"]) for m in c["members"]])
                                  for c in r["candidates"] if c["reading"] != "quiet"],
                                 EXPECTED_NOT_QUIET[run])

    def test_the_arms(self):
        seen = []
        for run, r in committed()["runs"].items():
            for start, arms in r["arms"].items():
                for arm, a in arms.items():
                    row = f"{start}/{arm}"
                    with self.subTest(run=run, row=row):
                        got = (a["repaired"], a["repaired_and_quiet"])
                        if (run, row) in EXPECTED_CHANGED_ARMS:
                            seen.append((run, row))
                            self.assertEqual(got, EXPECTED_CHANGED_ARMS[(run, row)])
                        else:
                            self.assertEqual(got[1], got[0])
        self.assertEqual(sorted(seen), sorted(EXPECTED_CHANGED_ARMS))

    def test_the_items_read_again(self):
        seen = []
        for run, r in committed()["runs"].items():
            for start, g in r["gate"].items():
                with self.subTest(run=run, start=start):
                    i3, i4, i5 = g["item_3"], g["item_4"], g["item_5"]
                    self.assertTrue(i5["computed"])
                    want = EXPECTED_CHANGED_ITEMS.get((run, start))
                    if want is None:
                        for item in (i3, i4, i5):
                            self.assertEqual(item["quiet"], item["stored"])
                        continue
                    seen.append((run, start))
                    self.assertEqual((i3["quiet"]["repaired"], i3["quiet"]["passes"]),
                                     want["item_3"])
                    self.assertEqual((i4["quiet"]["difference"], i4["quiet"]["p"],
                                      i4["quiet"]["passes"]), want["item_4"])
                    self.assertEqual((i5["quiet"]["lower_bound_r_minus_f"],
                                      i5["quiet"]["lower_bound_r_minus_u"],
                                      i5["quiet"]["passes"]), want["item_5"])
                    self.assertEqual((i5["stored"]["lower_bound_r_minus_f"],
                                      i5["stored"]["lower_bound_r_minus_u"],
                                      i5["stored"]["passes"]), want["item_5_stored"])
        self.assertEqual(sorted(seen), sorted(EXPECTED_CHANGED_ITEMS))


class TestTheHarnessImports(unittest.TestCase):
    def test_standard_library_and_t10_curves_only(self):
        source = pathlib.Path(q.__file__).read_text(encoding="utf-8")
        roots = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots |= {f"{node.module}.{a.name}" if node.module == "tests" else
                          str(node.module) for a in node.names}
        self.assertEqual(roots, {"__future__", "argparse", "hashlib", "json", "pathlib", "re",
                                 "statistics", "sys", "typing", "tests.t10_curves"})


if __name__ == "__main__":
    unittest.main()
