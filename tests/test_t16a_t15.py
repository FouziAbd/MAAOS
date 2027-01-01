"""`tests/t16a_t15.py`, deliverable D1: what it says of hand-written courses whose answers stand
here, worked out by hand, and what it refuses. No stored file of T14 or T15 is opened."""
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
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

from tests import t16a_inputs as I
from tests import t16a_t15 as T

NA = "n/a"
EXPOSURE = ("exposure_episodes", "exposure_looks", "exposure_looks_on_schedule",
            "exposure_looks_off_schedule", "failed_looks_in_the_stretch",
            "failed_looks_on_schedule", "failed_looks_off_schedule",
            "failed_looks_that_had_decided", "opportunities")


class AUnitArm(unittest.TestCase):
    def of(self, text: str, first: Any, losses: List[int]) -> Dict[str, Any]:
        stored, looks = T.written(text, first, losses)
        row, holds = T.unit_arm(stored, {x["end"] for x in looks if x["failed"]}, T.SCHEDULE)
        self.assertEqual(holds, [True] * 6)
        return row

    def says(self, course: Any, i: Any, k: Any, exposure: Any, on: Any, episodes: int,
             status: str, losses: Any = (), returns: Any = ()) -> None:
        """`exposure`: in the order of EXPOSURE. `on`: whether the look k is on the schedule."""
        row = self.of(*course)
        self.assertEqual([row[x] for x in ("i", "k", *EXPOSURE, "look_of_loss_on_schedule",
                                           "recovered_episodes", "status_at_the_horizon",
                                           "losses", "returns")],
                         [i, k, *exposure, on, episodes, status, [*losses], [*returns]])

    def test_without_a_loss(self) -> None:
        self.says(T.COURSES["never"], NA, NA, [NA] * 9, NA, 0, "never recovered")
        self.says(T.COURSES["horizon"], 640, NA, [0, 0, 0, 0, [], 0, 0, [], 0], NA, 0,
                  "recovered and never lost")
        # 640 - 320 episodes; the look at 640 is one of exposure
        self.says(T.COURSES["kept"], 320, NA, [320, 1, 1, 0, [], 0, 0, [], 1], NA, 320,
                  "recovered and never lost")
        # the same with a failed look at the horizon: it is no exposure look
        self.says(("10- 320+ 640+f", 320, []), 320, NA, [320, 0, 0, 0, [640], 1, 0, [], 0], NA,
                  320, "recovered and never lost")

    def test_exposure_of_0_1_and_2_looks(self) -> None:
        lost = "lost and not returned"
        self.says(T.COURSES["lost"], 20, 40, [20, 0, 0, 0, [], 0, 0, [], 1], True, 20, lost, [40])
        self.says(("10+ 20+ 40- 640-", 10, [40]), 10, 40, [30, 1, 1, 0, [], 0, 0, [], 2], True,
                  30, lost, [40])
        self.says(("10+ 20+ 40+ 80- 640-", 10, [80]), 10, 80, [70, 2, 2, 0, [], 0, 0, [], 3],
                  True, 70, lost, [80])

    def test_failed_looks_and_looks_off_the_schedule(self) -> None:
        # between 10 and 160: successful at 40 (on) and 55 (off); failed at 20 and 80 (on), 50 and
        # 60 (off), of which 50 and 80 had decided a change
        self.says(T.COURSES["failed"], 10, 160,
                  [150, 2, 1, 1, [20, 50, 60, 80], 2, 2, [50, 80], 3], True, 150,
                  "lost and not returned", [160])
        # the look of the loss, at 30, is off the schedule
        self.says(T.COURSES["off"], 10, 30, [20, 1, 1, 0, [], 0, 0, [], 2], False, 20,
                  "lost and not returned", [30])
        # failed looks before i and after k are not in the stretch
        self.says(("10-d 20+ 40- 80-d 640-", 20, [40]), 20, 40, [20, 0, 0, 0, [], 0, 0, [], 1],
                  True, 20, "lost and not returned", [40])

    def test_a_return_and_a_second_loss(self) -> None:
        # in force from 10 to 20 and from 40 to 640
        self.says(T.COURSES["returned"], 10, 20, [10, 0, 0, 0, [], 0, 0, [], 1], True, 610,
                  "recovered after a return", [20], [40])
        # from 10 to 40 and from 80 to 160; the exposure ends at the first loss
        self.says(T.COURSES["twice"], 10, 40, [30, 1, 1, 0, [], 0, 0, [], 2], True, 110,
                  "lost and not returned", [40, 160], [80])

    def test_at_risk_is_not_recovered_at_the_horizon(self) -> None:
        for course, risk, last in (("lost", True, False), ("kept", True, True),
                                   ("horizon", False, True), ("never", False, False)):
            row = self.of(*T.COURSES[course])
            self.assertEqual((row["at_risk"], row["recovered_at_look"][-1]), (risk, last))

    def test_what_is_refused(self) -> None:
        for text, reason in (("10- 40+ 20+ 640+", "increase"), ("10- 20+ 20+ 640+", "increase"),
                             ("10+ 320+", "increase"), ("10- 20+f 640+", "a failed look"),
                             ("10+ 20-f 640-", "a failed look")):
            with self.subTest(text), self.assertRaisesRegex(I.Refused, reason):
                self.of(text, None, [])

    def test_a_stored_value_that_differs_fails_its_check_alone(self) -> None:
        for field, value, check in (
                ("first_recovery", 20, 0), ("relapses", [], 0), ("at_risk", False, 1),
                ("recovered", True, 1), ("follow_up", 0, 2), ("failed_looks", 3, 3),
                ("event_looks", 2, 3), ("failed_decisions", [[40, "solve", 1]], 4)):
            stored, looks = T.written(*T.COURSES["failed"])
            _, holds = T.unit_arm({**stored, field: value},
                                  {x["end"] for x in looks if x["failed"]}, T.SCHEDULE)
            with self.subTest(field):
                self.assertEqual([n for n, x in enumerate(holds) if not x], [check])


class ThePass(unittest.TestCase):
    """On the constructed set."""
    files: Dict[str, Any]
    made: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.files = T.constructed_set()
        cls.made = cls.run_on(cls.files)

    @staticmethod
    def run_on(files: Dict[str, Any], compute: Any = T.d1_of) -> Any:
        p = I.load()
        x = I._pass(p, "d1")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            T.write_constructed(root, files)
            run = I.Run(p, "d1", root, I._inputs_of(p, x, root, True))
            made = compute(run)
            assert run.used == set(run.files)
        return json.loads(I.canonical(made))

    def cells(self, table: str, arm: str, over: int = 0, **part: str) -> Dict[str, Any]:
        """The cells of an arm that are not zero, by row (or column), and their denominator."""
        of = next(t for t in I.load()["deliverables"]["D1"]["tables"] if t["id"] == table)["over"]
        found = [c for c in self.made["tables"][table] if c["arm"] == arm
                 and c["over"] == of[over] and all(c[k] == v for k, v in part.items())]
        self.assertEqual(len({c["denominator"] for c in found}), 1)
        name = "row" if "row" in found[0] else "column"
        self.assertEqual(len({c[name] for c in found}), len(found))
        return {"of": found[0]["denominator"], **{c[name]: c["value"] for c in found if c["value"]}}

    def test_the_shape_is_that_of_the_protocol(self) -> None:
        d, made = I.load()["deliverables"]["D1"], self.made
        self.assertEqual(set(made), {"rows", "tables", "coverage", "checks"})
        fields = {f["field"] for f in d["fields"] if f["per"] == "unit-arm"}
        self.assertEqual(set(made["rows"]), {"unit-arm", "arm"})
        for row in made["rows"]["unit-arm"]:
            self.assertEqual(set(row), fields | {"unit", "arm"})
            self.assertEqual((row["routes_open_at_a_look"],
                              row["scheduled_look_also_triggered_by_an_event"]),
                             ("U" if row["arm"] == "S1" else NA, "U"))
        arms = ["S1", "S0", "S0-100", "S0-1000", "S0-10000"]
        self.assertEqual([(r["unit"], r["arm"]) for r in made["rows"]["unit-arm"]],
                         [(u, a) for u in range(740) for a in arms])
        for row in made["rows"]["arm"]:
            self.assertEqual(set(row), {"arm", "reconciliation"})
        self.assertEqual(list(made["tables"]), [f"T1.{n}" for n in range(1, 10)])
        # every count stands inside one arm
        self.assertEqual({c.get("arm") for t, x in made["tables"].items() if t != "T1.9"
                          for c in x}, set(arms))
        self.assertEqual([c["check"] for c in made["checks"]], d["checks"])
        self.assertEqual([(c["compared"], c["failed"]) for c in made["checks"]],
                         [(3700, 0)] * 6 + [(5, 0)] * 2 + [(3701, 0)])

    def test_the_tables_of_an_arm_with_losses(self) -> None:
        # S0: one 'failed', one 'off', one 'returned', one 'twice', 187 'lost', 482 'kept', 67 never
        self.assertEqual(self.cells("T1.1", "S0"),
                         {"of": 740, "10": 4, "20": 187, "320": 482, "never": 67})
        self.assertEqual(self.cells("T1.2", "S0"), {
            "of": 740, "10, with a first loss": 1, "20, with a first loss": 188,
            "30, with a first loss": 1, "150, with a first loss": 1,
            "320, without a first loss": 482, "never recovered": 67})
        looks = {"bin 0, with a first loss": 188, "bin 1, with a first loss": 2,
                 "bin 1, without a first loss": 482, "bin 2 or more, with a first loss": 1,
                 "value 0, with a first loss": 188, "value 1, with a first loss": 2,
                 "value 1, without a first loss": 482, "value 2, with a first loss": 1}
        self.assertEqual(self.cells("T1.3", "S0"), {"of": 740, **looks, "never recovered": 67})
        self.assertEqual(self.cells("T1.3", "S0", 1), {"of": 673, **looks})
        # looks: 482 kept, 2 of 'failed', 1 of 'off', 1 of 'twice'; and the 191 looks of a loss
        self.assertEqual(self.cells("T1.4", "S0", 1), {
            "of": 673, "first losses": 191, "exposure looks": 486, "opportunities": 677})
        names = ("successful and on the schedule", "successful and off it",
                 "failed and on the schedule", "failed and off it",
                 "failed and had decided a structural change, on the schedule",
                 "failed and had decided a structural change, off the schedule",
                 "the look of the loss, on the schedule", "the look of the loss, off the schedule")
        for column, values in (("looks", (485, 1, 2, 2, 1, 1, 190, 1)),
                               ("units with one", (485, 1, 1, 1, 1, 1, 190, 1))):
            self.assertEqual(self.cells("T1.5", "S0", column=column),
                             {"of": 740, **dict(zip(names, values))})
        self.assertEqual(self.cells("T1.6", "S0"), {
            "of": 740, "never recovered": 67, "recovered and never lost": 482,
            "recovered after a return": 1, "lost and not returned": 190, "losses: 0": 549,
            "losses: 1": 190, "losses: 2": 1, "returns: 0": 738, "returns: 1": 2,
            "recovered_episodes: 0": 67, "recovered_episodes: 20": 188,
            "recovered_episodes: 110": 1, "recovered_episodes: 150": 1,
            "recovered_episodes: 320": 482, "recovered_episodes: 610": 1})

    def test_the_table_of_a_start(self) -> None:
        # s0 has the units 0, 30, ..., 720: 'failed', six 'lost', sixteen 'kept', two never
        some = {"recovered at some look": 23, "at-risk units": 23, "first losses": 7,
                "recovered and never lost": 16, "lost and not returned": 7, "opportunities": 25}
        self.assertEqual(self.cells("T1.7", "S0", start="s0"),
                         {"of": 25, "units": 25, **some, "never recovered": 2})
        self.assertEqual(self.cells("T1.7", "S0", 1, start="s0"), {
            "of": 23, "units": 23, **some, "exposure looks, bin 0": 6,
            "exposure looks, bin 1": 16, "exposure looks, bin 2 or more": 1})
        starts = [c["start"] for c in self.made["tables"]["T1.7"] if c["arm"] == "S1"]
        self.assertEqual(list(dict.fromkeys(starts)), [f"s{n}" for n in range(30)])

    def test_arms_without_a_loss_have_their_counts_and_denominators(self) -> None:
        self.assertEqual(self.cells("T1.4", "S1"), {
            "of": 740, "exposure looks": 568, "opportunities": 568})
        self.assertEqual(self.cells("T1.3", "S1", 0), {
            "of": 740, "bin 0, without a first loss": 11, "bin 1, without a first loss": 568,
            "recovered at the horizon alone": 11, "never recovered": 161,
            "value 0, without a first loss": 11, "value 1, without a first loss": 568})
        found = [c for c in self.made["tables"]["T1.4"] if c["arm"] == "S0-10000"]
        self.assertEqual([(c["column"], c["value"], c["denominator"]) for c in found],
                         [(x, 0, n) for x in ("first losses", "exposure looks", "opportunities")
                          for n in (740, 0)])

    def test_the_reconciliation_and_the_coverage(self) -> None:
        rows = {r["arm"]: {x["quantity"]: x for x in r["reconciliation"]}
                for r in self.made["rows"]["arm"]}
        self.assertEqual({a: len(x) for a, x in rows.items()},
                         {"S1": 12, "S0": 11, "S0-100": 11, "S0-1000": 10, "S0-10000": 10})
        self.assertEqual(rows["S0"]["results.json: looks of relapses"]["computed"],
                         [20, 30] + [40] * 188 + [160] * 2)
        self.assertEqual(rows["S1"]["verified count: recovered at the horizon"], {
            "quantity": "verified count: recovered at the horizon", "computed": 579,
            "registered": 579, "equal": True})
        cells = {c["column"]: c["value"] for c in self.made["tables"]["T1.9"]}
        self.assertEqual(cells.pop("usable: exposure"), 3700)
        self.assertEqual([cells[x] for x in ("original", "observed", "omissions: row absent")],
                         [3700, 3700, 0])

    def test_the_table_of_the_reconciliation_holds_counts_alone(self) -> None:
        cells = self.made["tables"]["T1.8"]
        self.assertEqual({type(c["value"]) for c in cells}, {int})
        # five counts of results.json an arm, and the verified ones: 4, 3, 3, 2, 2
        self.assertEqual(len(cells), 2 * (5 * 5 + 14))
        self.assertFalse({c["row"] for c in cells} & {f"results.json: {x}" for x in (
            "first recovery", "follow-up", "looks of relapses")})

    def stops(self, files: Dict[str, Any], reason: str) -> List[Any]:
        """The pass ends without a result. The omissions: key, field and reason, each once."""
        with self.assertRaisesRegex(I.Refused, reason) as caught:
            self.run_on(files)
        found = getattr(caught.exception, "omissions", [])
        return list(dict.fromkeys((*o["key"], o["field"], o["reason"]) for o in found))

    def test_keys_that_are_absent(self) -> None:
        files = {**self.files, I.METRICS: self.files[I.METRICS][1:]}        # 3,699: no (0, S1)
        absent = (0, "S1", None, "row absent")
        self.assertEqual(self.stops(files, "coverage"), [absent])
        files[I.UNIT_ARMS] = [r for n, r in enumerate(self.files[I.UNIT_ARMS]) if n not in (0, 6)]
        self.assertEqual(self.stops(files, "coverage"), [absent, (1, "S0", None, "join missing")])

    def test_an_omission_that_is_no_gap_and_another_preflight_report(self) -> None:
        metrics = copy.deepcopy(self.files[I.METRICS][:2])
        del metrics[0]["at_risk"]
        metrics[1]["first_recovery"] = "10"
        files = {**self.files, I.METRICS: metrics + self.files[I.METRICS][2:]}
        self.assertEqual(self.stops(files, "coverage"), [
            (0, "S1", "at_risk", "field absent against the writer"),
            (0, "S0", "first_recovery", "wrong type")])
        files = {**self.files, "preflight": copy.deepcopy(self.files["preflight"])}
        files["preflight"]["body"]["populations"][0]["observed"] = 3699
        self.assertEqual(self.stops(files, "preflight report"), [])

    def test_an_incomplete_unit_arm_stays_and_fails_its_check(self) -> None:
        row = {**self.files[I.METRICS][0], "complete": False}
        files = {**self.files, I.METRICS: [row, *self.files[I.METRICS][1:]]}
        body = self.run_on(files, T.body_of)
        self.assertEqual((len(body["rows"]["unit-arm"]), body["coverage"]["observed"]),
                         (3700, 3700))
        self.assertEqual([c["failed"] for c in body["checks"]], [0] * 8 + [1])
        self.assertEqual({c["denominator"] for c in body["tables"]["T1.1"]
                          if c["arm"] == "S1"}, {740, 568})
        self.stops(files, "every row is complete")

    def test_a_reconciliation_that_fails_names_the_check_and_no_value(self) -> None:
        files = copy.deepcopy({I.RESULTS_T15: self.files[I.RESULTS_T15]})
        files[I.RESULTS_T15]["recovery"][0]["follow-up"][0] = 10
        self.stops({**self.files, **files}, "^D1: what does not hold: "
                   "reconciliation of S1, results.json: follow-up$")
        # a unit of S0-1000 that lost its model, told alike in every file: the verified count is 0
        files = {x: copy.deepcopy(self.files[x]) for x in (I.METRICS, I.UNIT_ARMS, I.RESULTS_T15)}
        row, looks = T.written("10- 20- 40- 80- 160- 320+ 640-", 320, [640])
        files[I.METRICS][3].update(row)
        files[I.UNIT_ARMS][3]["looks"] = looks
        files[I.RESULTS_T15]["recovery"][3].update({
            "recovered at the horizon": 739, "relapsed": 1, "looks of relapses": [640]})
        self.stops({**self.files, **files}, "^D1: what does not hold: "
                   "reconciliation of S0-1000, verified count: of them with a first loss$")

    def test_at_risk_without_a_recovered_look_fails_check_2_by_name(self) -> None:
        row = {**self.files[I.METRICS][-2], "at_risk": True}             # (739, S0-10000), never
        self.stops({**self.files, I.METRICS: [*self.files[I.METRICS][:-2], row,
                                              self.files[I.METRICS][-1]]},
                   "^D1: what does not hold: the recomputed at-risk condition equals at_risk")

    def test_an_unexpected_exception_says_its_type_and_place_alone(self) -> None:
        with mock.patch.object(T, "unit_arm", side_effect=ValueError("a stored 320")), \
                self.assertRaisesRegex(I.Failed, r"^D1: ValueError at line \d+$") as caught:
            self.run_on(self.files)
        self.assertNotIn("a stored 320", "".join(traceback.format_exception(caught.exception)))

    def test_an_unknown_arm(self) -> None:
        for file in (I.METRICS, I.UNIT_ARMS):
            row = {**self.files[file][0], "arm": "S7"}
            self.stops({**self.files, file: [*self.files[file], row]}, "an unknown arm")

    def test_the_command(self) -> None:
        def limit() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (4000000 * 1024, 4000000 * 1024))
        with tempfile.TemporaryDirectory(dir="/var/tmp") as folder:      # /tmp is refused
            done = subprocess.run(
                [sys.executable, "-B", "-m", "tests.t16a_t15", "d1", "--scratch", folder,
                 "--constructed"], cwd=I.ROOT, capture_output=True, text=True, preexec_fn=limit,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            result = I.opened(Path(folder) / I.HOLDS["D1"])
            I.finished(I.load(), "d1", Path(folder), constructed=True)
        self.assertEqual(result["body"], self.made)
        self.assertEqual([Path(x["path"]).name for x in result["header"]["inputs"]], [
            "protocol.json", "unit_arms.jsonl.gz", "metrics.jsonl", "results.json", "schema.json"])


class TheCommittedResult(unittest.TestCase):
    """`d1_final.json`, as the pass wrote it: its bytes, whole coverage, and no failed check."""

    def test_the_bytes_the_coverage_and_the_checks(self) -> None:
        raw = (I.ROOT / I.HOLDS["D1"]).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "46815f58c198cd45fced2276ea1a1ab168e8e288e93d38bd5446d382754a067a")
        body = json.loads(raw)["body"]
        whole = body["coverage"]
        self.assertEqual((whole["original"], whole["observed"], whole["omissions"]), (3700, 3700, []))
        self.assertEqual(set(whole["usable"].values()), {3700})
        self.assertEqual([c["failed"] for c in body["checks"]], [0] * 9)
        self.assertTrue(all(x["equal"] for a in body["rows"]["arm"] for x in a["reconciliation"]))


if __name__ == "__main__":
    unittest.main()
