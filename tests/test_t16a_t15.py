"""`tests/t16a_t15.py`, deliverables D1 and D4: what they say of hand-written courses whose answers
stand here, worked out by hand, and what they refuse. No stored file of T14 or T15 is opened."""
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

    def test_the_traces(self) -> None:
        raw = (I.ROOT / I.HOLDS["D4"]).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "7a1172acdeb6075cc277f3796740e418ea19659828968c0059266a0201c5222c")
        body = json.loads(raw)["body"]
        whole = body["coverage"]
        self.assertEqual((whole["original"], whole["observed"], whole["omissions"]), (2, 2, []))
        self.assertEqual(set(whole["usable"].values()), {2})
        self.assertEqual([c["failed"] for c in body["checks"]], [0] * 5)


Course = List[Any]


def relax(node: str, parameter: str, kept: str, added: str) -> Any:
    """A forced repair of the last case of a list."""
    return (T.F1, lambda head: (T.AddParameter(parameter, T.NEW_PRIOR), T.SetDistribution(
        node, head.lineage.ids(node)[-1], T.Bernoulli(parameter, kept, added))))


def four(kept: int, added: int, both: int = 0, neither: int = 0) -> Dict[str, int]:
    return dict(zip(T.COUNTS, (kept, added, both, neither)))


RIGHT, AT_END = "right after the forced repair", "head at the end of the block"
HORIZON = "block after, to the horizon"
NO_DIFFERENCE = "none up to the horizon"


class TheTrace(unittest.TestCase):
    """D4, on the constructed units: the looks at 10, 20, 30 (off the schedule, failed), 40, 80, ...
    of unit 35 and at 10, 20, 40, 50 (off it), 80, ... of unit 36."""
    files: Dict[str, Any]
    made: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.files = T.constructed_d4()
        cls.made = cls.run_on(cls.files)

    @staticmethod
    def run_on(files: Dict[str, Any]) -> Any:
        p = I.load()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            T.write_constructed_d4(root, files)
            run = I.Run(p, "d4", root, I._inputs_of(p, I._pass(p, "d4"), root, True))
            made = T.d4_of(run)
            assert run.used == set(run.files)
        return json.loads(I.canonical(made))

    def of(self, one: Any = None, two: Any = None) -> Any:
        """The body for other courses of the units 35 and 36. A course is the events and the records
        at looks of the schedule, from 10 on; nothing happens at the rest."""
        def whole(course: Course) -> Course:
            return [(end, *(course[n] if n < len(course) else ([], [])))
                    for n, end in enumerate(T.SCHEDULE)]
        return self.run_on(T.constructed_d4({
            unit: T.COURSES4[unit] if course is None else whole(course)
            for unit, course in ((35, one), (36, two))}))

    def row(self, level: str, made: Any = None, **key: Any) -> Any:
        found, = [r for r in (made or self.made)["rows"][level]
                  if all(r[k] == v for k, v in key.items())]
        return found

    def cells(self, table: str, row: str, made: Any = None, **part: Any) -> Dict[str, Any]:
        return {c["column"]: c["value"] for c in (made or self.made)["tables"][table]
                if c["row"] == row and all(c[k] == v for k, v in part.items())}

    def differences(self, made: Any) -> List[Any]:
        return [made["rows"]["pair"][0][f"first_difference_in_{x}"] for x in (
            "structure", "family_status", "recorded_change")]

    # the output
    def test_the_shape_is_that_of_the_protocol(self) -> None:
        d, made = I.load()["deliverables"]["D4"], self.made
        keys = {x["per"]: [k for k in x["key"]] for x in d["rows"] if x["per"] != "population"}
        self.assertEqual(set(made["rows"]), set(keys))
        for per, key in keys.items():
            fields = {f["field"] for f in d["fields"] if f["per"] == per}
            self.assertTrue(made["rows"][per])
            for row in made["rows"][per]:
                self.assertEqual(set(row), fields | set(key), per)
            found = [[r[k] for k in key] for r in made["rows"][per]]
            self.assertEqual(found, sorted(found))
        self.assertEqual(list(made["tables"]), [t["id"] for t in d["tables"]])
        self.assertEqual({t for t, x in made["tables"].items() for c in x if "denominator" in c},
                         {"T4.4", "T4.5"})
        # one pair of units; two units, three times; the changes tested at 30 and 40, and at 40
        self.assertEqual([(c["check"], c["compared"], c["failed"]) for c in made["checks"]],
                         list(zip(d["checks"], (1, 2, 2, 2, 3), [0] * 5)))

    # tier E
    def test_a_failed_look_shows_an_attempt_and_publishes_nothing(self) -> None:
        look = self.row("look", unit=35, end=30)
        before, after = (self.row("look", unit=35, end=n) for n in (20, 40))
        self.assertEqual(look["looks"], {"failed": "solve: no", "stage": "solve", "sequence": 3})
        self.assertEqual(look["documents_from_the_events"], before["documents_from_the_events"])
        self.assertEqual(look["attempted_decision"], {
            "head": before["documents_from_the_events"],
            "documents": [after["documents_from_the_events"]]})
        self.assertEqual(after["attempted_decision"], NA)
        # the same event, decided at 30 and published at 40
        self.assertEqual([(r["end"], r["attempted"]) for r in self.made["rows"]["event"]
                          if (r["unit"], r["number"]) == (35, 1)], [(30, True), (40, False)])
        self.assertEqual([r["sequence"] for r in self.made["rows"]["transaction"]
                          if r["unit"] == 35], list(range(1, 9)))
        self.assertEqual([x["on_schedule"] for x in self.made["rows"]["look"] if x["unit"] == 35],
                         [True, True, False, True, True, True, True, True])

    def test_the_links_of_a_look(self) -> None:
        links = I.load()["definitions"]["D4"]["link"].split("; ")
        for row in self.made["rows"]["look"]:            # the unchanged looks are linked too
            failed = (row["unit"], row["end"]) == (35, 30)
            self.assertEqual([row["links_checked"][x] for x in links],
                             [NA if failed else True, True if failed else NA, *[True] * 5])

    def test_a_rollback_and_a_withdrawal(self) -> None:
        """Unit 36: relaxed at 20; split at 40 and rolled back at 50; the relaxation withdrawn at 160
        and the withdrawal rolled back at 320."""
        document = {r["end"]: r["documents_from_the_events"] for r in self.made["rows"]["look"]
                    if r["unit"] == 36}
        self.assertEqual(len({document[10], document[20], document[40]}), 3)
        self.assertEqual([document[n] for n in (50, 80, 160, 320, 640)],
                         [document[n] for n in (20, 20, 10, 20, 20)])
        row = self.row("event", unit=36, number=3)
        self.assertEqual((row["changes"]["kind"], row["statuses_and_withdrawals"]["refers"]),
                         ("withdrawal", 0))
        self.assertEqual(self.cells("T4.3", "look at 20, event 0, published", unit=36)[
            "status events"], "withdrawal")

    def test_the_recorded_rivals(self) -> None:
        columns = I.load()["deliverables"]["D4"]["tables"][2]["columns"]
        self.assertEqual({c["column"] for c in self.made["tables"]["T4.3"]}, set(columns) - {"unit"})
        # a class of three: the change, one that qualifies and one that does not
        self.assertEqual({k: v for k, v in self.cells(
            "T4.3", "look at 40, event 1, published", unit=36).items() if k != "look"}, {
                "operations": "split_case", "ties": 0, "class": 3,
                "entries": "weight 1/7, start 0, sweep, log ratio 4.500000000",
                "explains": NA, "status events": "rolled back"})
        self.assertEqual([r["first_recorded_alternative"] for r in self.made["rows"]["unit"]],
                         [NA, 40])
        for row in self.made["rows"]["event"]:           # whatever is not in the record is unknown
            tested = row["changes"]["category"] == "T"
            self.assertEqual(row["margin_to_rivals_outside_the_ties_and_the_class"],
                             "U" if tested else NA)
        # an alternative that was only attempted is none
        attempt = [(10, [T.RELAX], []), (20, [T.TIED], [], "solve"), (640, [], [])]
        made = self.run_on(T.constructed_d4({35: attempt, 36: attempt}))
        self.assertEqual(self.row("unit", made, unit=35)["first_recorded_alternative"], NA)

    # the alignment
    def test_the_rows_are_episode_counts_and_say_why_a_head_is_carried(self) -> None:
        rows = {r["end"]: r for r in self.made["rows"]["row"]}
        self.assertEqual(list(rows), [0, 10, 20, 30, 40, 50, 80, 160, 320, 640])
        self.assertEqual({end: [(r["aligned_rows"][u]["look"], r["carried_forward"][u])
                                for u in ("35", "36")] for end, r in rows.items()
                          if end in (0, 30, 40, 50)}, {
            0: [("none", True)] * 2, 30: [("failed", True), ("none", True)],
            40: [("successful", False)] * 2, 50: [("none", True), ("successful", False)]})
        # the third look of unit 35 is at 30 and that of unit 36 at 40
        self.assertEqual(rows[30]["aligned_rows"]["35"]["changes"], [])
        self.assertEqual(rows[40]["aligned_rows"]["36"]["changes"], [1])
        self.assertEqual(rows[50]["aligned_rows"]["35"], {
            **rows[40]["aligned_rows"]["35"], "look": "none", "changes": []})
        self.assertEqual(self.cells("T4.1", "20", unit=35), {
            "look": "successful", "carried forward": False, "status": "consistent",
            "changes": "F1", "family status": False,
            "document": rows[20]["aligned_rows"]["35"]["document"]})
        self.assertEqual(self.cells("T4.1", "50", unit=35)["status"], NA)

    def test_the_three_differences_are_apart(self) -> None:
        self.assertEqual(self.differences(self.made), [40, 40, 40])
        none: Any = ([], [])
        relaxed: Any = ([T.RELAX], [])
        # unit 36 relaxes one look later, so the lists differ at 20; unit 35 is the true one at 80
        made = self.of([none, relaxed, none, ([T.UP], [])], [none, none, relaxed])
        self.assertEqual(self.differences(made), [20, 80, 20])
        self.assertEqual(self.cells("T4.2", "family status", made),
                         {"episode": 80, "unit 35": True, "unit 36": False})
        self.assertEqual(self.cells("T4.2", "recorded change", made)["unit 36"], "none")
        # the same changes, and one of them rolled back in unit 36 alone: no recorded change differs
        made = self.of([none, relaxed], [none, relaxed, ([(T.H.STATUS, 0, T.H.ROLLED_BACK)], [])])
        self.assertEqual(self.differences(made), [40, NO_DIFFERENCE, NO_DIFFERENCE])
        self.assertEqual(self.cells("T4.2", "recorded change", made),
                         {"episode": NO_DIFFERENCE, "unit 35": NA, "unit 36": NA})

    # tier C
    def test_the_counts_of_the_two_blocks(self) -> None:
        row = self.row("relaxed case", unit=35)
        one, recovery = "Press/outcome[0]", "block after, to the recovery"
        # 'up' is kept: a lit item. To 20: 4 + 5 lit, 2 dark
        self.assertEqual(row["labels_at_each_use_before"][RIGHT], {one: {
            "window to 10": four(4, 0), "window to 20": four(5, 2), "block before": four(9, 2)}})
        # the block after ends at 40, where the model is the true one. To 30: 6 lit and 1 dark; to
        # 40: 1 lit, and 1 lit with the symbol 'hi', which is impossible and stays in the count
        self.assertEqual(row["labels_at_each_use_after"][RIGHT], {one: {
            "window to 30": four(6, 1), "window to 40": four(2, 0), recovery: four(8, 1)}})
        # the soft ones are decided by the case before it in the head at 40
        self.assertEqual(row["labels_at_each_use_after"][AT_END], {"Press/outcome[1]": {
            "window to 30": four(0, 1), "window to 40": four(1, 0), recovery: four(1, 1)}})
        for reference in (RIGHT, AT_END):
            self.assertEqual(row["contradicted_records"][reference], {
                "window to 10": 0, "window to 20": 0, "block before": 0,
                "window to 30": 0, "window to 40": 1, recovery: 1})
        name = f"event 0, label 0; {recovery}; {AT_END}; "
        self.assertEqual(self.cells("T4.4", name + "whole block; pooled"), four(1, 1))
        self.assertEqual(self.cells("T4.4", name + "window to 40; all records"),
                         {"contradicted records": 1})
        self.assertEqual({c["denominator"] for c in self.made["tables"]["T4.4"]
                          if c["row"].startswith(name)}, {9})

    def test_every_kind_of_record(self) -> None:
        # unit 36 to 40: lit 5 + 3 + 1 (another item), dark 2 + 1; lit before: both; another item lit
        # than the one pressed: neither, and impossible; from a goal state: no use, and impossible
        row = self.row("relaxed case", unit=36)
        self.assertEqual(row["labels_at_each_use_after"][RIGHT]["Press/outcome[0]"]["window to 40"],
                         four(9, 3, 2, 1))
        self.assertEqual(row["contradicted_records"][RIGHT]["window to 40"], 2)
        # to the horizon: 1 dark, 3 lit, 2 dark, 2 lit more
        self.assertEqual(row["labels_pooled_over_uses"][RIGHT][HORIZON], four(14, 6, 2, 1))

    def test_by_use_and_pooled_with_the_labels_the_other_way_round(self) -> None:
        """After the repair the parameter decides soft items the other way round, and the symbol of
        soft items. 3 firm and 5 soft items are lit, and every symbol is 'lo'."""
        symbol = T.split(T.SIGNAL, T.Bernoulli("learned_1", "hi", "lo"))
        made = self.of(two=[([], []), ([T.RELAX], []), ([T.TIED, symbol], [[2, 3], [4, 5]])])
        row = self.row("relaxed case", made, unit=36)
        uses = row["labels_at_each_use_after"][AT_END]
        self.assertEqual({u: x[HORIZON] for u, x in uses.items()}, {
            "Press/outcome[0]": four(0, 5),              # 'down' is on the side of 'then' there
            "Press/outcome[1]": four(3, 0), "Press/obs:signal[0]": four(0, 5)})
        self.assertEqual(row["labels_pooled_over_uses"][AT_END][HORIZON], four(3, 10))
        self.assertEqual(row["labels_pooled_over_uses"][RIGHT][HORIZON], four(8, 0))

    def test_the_parameter_is_followed_by_its_event_and_not_by_its_name(self) -> None:
        again = relax(T.SIGNAL, "learned_1", "lo", "hi")
        course: Course = [([], []), ([T.RELAX], [[2, 1]]), ([(T.H.WITHDRAW, 0)], [[3, 1]]),
                          ([again], [[2, 2], [6, 1]])]
        row = self.row("relaxed case", self.of(two=course), unit=36, number=0)
        self.assertEqual(row["labels_at_each_use_after"][AT_END], NA)      # another 'learned_1'
        self.assertEqual(row["labels_pooled_over_uses"][AT_END],
                         {"block before": four(1, 0), HORIZON: NA})
        # the start has one label: the dark item is impossible there, and 'hi' is possible again
        self.assertEqual(row["contradicted_records"][AT_END][HORIZON], 1)
        # the first relaxation is back: the second parameter has the next free name there
        course += [([(T.H.STATUS, 1, T.H.ROLLED_BACK)], [[6, 4]])]
        row = self.row("relaxed case", self.of(two=course), unit=36, number=2)
        self.assertEqual({r: {u: x[HORIZON] for u, x in row["labels_at_each_use_after"][r].items()}
                          for r in (RIGHT, AT_END)},
                         dict.fromkeys((RIGHT, AT_END), {"Press/obs:signal[0]": four(0, 4)}))

    def test_a_unit_that_does_not_recover_after_the_repair(self) -> None:
        made = self.of([([], []), ([T.RELAX], [[2, 1]]), ([], [[3, 4]]), ([], [[2, 2]])])
        name = "block after, to the horizon without a recovery"
        self.assertEqual(self.row("relaxed case", made, unit=35)["labels_pooled_over_uses"][RIGHT],
                         {"block before": four(1, 0), name: four(2, 4)})

    def test_a_repair_and_a_split_that_recover_in_one_look(self) -> None:
        made = self.of([([], [[4, 2]]), ([T.RELAX, T.UP], [[3, 1]]), ([], [[2, 9]])])
        row, name = self.row("relaxed case", made, unit=35), "block after, to the recovery"
        self.assertEqual(row["labels_at_each_use_after"],
                         {RIGHT: {"Press/outcome[0]": {name: four(0, 0)}},
                          AT_END: {"Press/outcome[1]": {name: four(0, 0)}}})
        # the first document is the one right after the repair, which no look published
        self.assertEqual({r: {u: x["block before"] for u, x in y.items()}
                          for r, y in row["labels_at_each_use_before"].items()},
                         {RIGHT: {"Press/outcome[0]": four(2, 1)},
                          AT_END: {"Press/outcome[1]": four(0, 1)}})
        self.assertEqual({c["denominator"] for c in made["tables"]["T4.4"]
                          if name in c["row"] and c["unit"] == 35}, {0})

    def test_a_unit_without_a_relaxed_case(self) -> None:
        made = self.of(two=[])
        self.assertEqual([r["unit"] for r in made["rows"]["relaxed case"]], [35])
        self.assertEqual(made["coverage"], self.made["coverage"])
        self.assertEqual({r["unit"] for r in made["rows"]["look"]}, {35, 36})
        made = self.of([], [])
        self.assertEqual((made["rows"]["relaxed case"], made["tables"]["T4.4"]), ([], []))
        self.assertEqual([c["compared"] for c in made["checks"]], [1, 2, 2, 2, 0])

    # what is refused
    def stops(self, reason: str, change: Any, seal: bool = False) -> List[Any]:
        files = copy.deepcopy(self.files)
        change(files)
        if seal:
            self.sealed(files)
        with self.assertRaisesRegex(I.Refused, reason) as caught:
            self.run_on(files)
        return getattr(caught.exception, "omissions", [])

    @staticmethod
    def sealed(files: Dict[str, Any]) -> None:
        """Every digest of the chain of unit 35 made again, so that the chain alone holds."""
        texts = {r["digest"]: r.get("text") for r in files[T.TEXTS4]}
        last: Dict[str, Any] = {}
        for row in (r for r in files[T.MADE4] if r["unit"] == 35):
            root = last.get("root", T.EMPTY_ROOT)
            events = []
            for body in row["bodies"]:
                if isinstance(body, dict):
                    body.update(previous_deployment=last["deployment"], previous_root=root)
                events.append(body if isinstance(body, str) else T.sha256(T.canonical(body)))
            after = root
            for d in events:
                after = hashlib.sha256(bytes.fromhex(after) + bytes.fromhex(d)).hexdigest()
            row["record"].update(log_root=after, parent=last.get("deployment"))
            record = {**row["record"], **{x: texts[row["record"][x]] for x in (
                "document", "lineage")}}
            row["receipt"].update(
                previous_receipt=T.sha256(T.canonical(last)) if last else None,
                previous_root=root, root=after, events=events,
                deployment=T.sha256(T.canonical(record)))
            last = row["receipt"]

    def test_a_broken_link_of_each_kind_stops_the_pass(self) -> None:
        links = I.load()["definitions"]["D4"]["link"].split("; ")

        def made(files: Any, sequence: int) -> Any:
            return next(r for r in files[T.MADE4] if r["unit"] == 35
                        and r["receipt"]["sequence"] == sequence)

        def other_document(files: Any) -> None:          # of the unchanged look at 160
            made(files, 6)["record"]["document"] = made(files, 1)["record"]["document"]

        def decided(files: Any) -> Any:
            return files[T.ARMS4][1]["looks"][2]["decided"]

        def text(files: Any) -> None:                    # of the true document
            next(r for r in files[T.TEXTS4] if r["digest"] == files[T.PROTOCOL4]["true"])[
                "text"]["domain"]["name"] = "toy 2"
        zero = "0" * 64
        for n, key, change, seal in (
                (0, [35, 160], other_document, True),
                (1, [35, 30], lambda f: decided(f).update(head=zero), False),
                (1, [35, 30], lambda f: decided(f).update(documents=[zero]), False),
                (1, [35, 30], lambda f: decided(f).update(documents=[]), False),
                (2, [], text, False),
                (3, [35, 3], lambda f: made(f, 3)["bodies"][0].update(entry="x"), False),
                (3, [35, 3], lambda f: made(f, 3)["bodies"][0].update(previous_root=zero), False),
                (4, [35, 7], lambda f: made(f, 7)["record"].update(version="x"), False),
                (5, [35, 8], lambda f: made(f, 8)["receipt"].update(root=zero), False),
                (5, [35, 4], lambda f: made(f, 4)["receipt"].update(previous_root=zero), False),
                (6, [35, 1], lambda f: f[T.PROTOCOL4]["starts"]["s"].update(
                    document=f[T.PROTOCOL4]["true"]), False)):
            with self.subTest(links[n], key=key):
                found = self.stops("^D4: what does not hold: ", change, seal)
                self.assertIn({"check": links[n], "key": key}, found)
                self.assertEqual({x["check"] for x in found}, {links[n]})
        self.stops("^D4: [A-Za-z]+ at line", lambda f: made(f, 8)["receipt"].update(
            previous_receipt=zero))

    def test_one_unit_alone_or_two_starts(self) -> None:
        def without(files: Any) -> None:
            files[T.ARMS4].pop()
        found = self.stops("^D4: the coverage is not whole", without)
        self.assertEqual({(*x["key"], x["reason"]) for x in found}, {(36, "S1", "row absent")})
        both = I.load()["deliverables"]["D4"]["checks"][0]

        def starts(files: Any) -> None:
            files[T.PROTOCOL4]["starts"]["t"] = files[T.PROTOCOL4]["starts"]["s"]
            files[T.PROTOCOL4]["units"][2]["start"] = "t"
        for change in (starts, lambda f: f[T.PROTOCOL4]["starts"]["s"].update(stratum="B"),
                       lambda f: f[T.PROTOCOL4]["units"][2].update(stream=0)):
            self.stops(f"^D4: what does not hold: {both}$", change)

    def test_a_row_picked_by_a_stored_number(self) -> None:
        def event(files: Any) -> Any:                    # the split published at 40
            return next(r for r in files[T.MADE4] if r["unit"] == 35
                        and r["receipt"]["sequence"] == 4)["bodies"][0]

        def look(files: Any, n: int) -> Any:
            return files[T.ARMS4][1]["looks"][n]
        self.stops("agree in number and sequence$", lambda f: look(f, 2).update(sequence=2))
        self.stops("another format", lambda f: f[T.PROTOCOL4].update(format="x"))
        self.stops("do not increase", lambda f: look(f, 2).update(end=20))
        self.stops("coverage", lambda f: f[T.ARMS4][1]["evidence"].pop())
        self.stops("coverage", lambda f: f[T.ARMS4][1]["evidence"][0].append([99, 1]))
        self.stops("not positive", lambda f: f[T.ARMS4][1]["evidence"][0].append([2, 0]))
        for reason, field, value in (
                ("out of its place", "number", 2), ("out of its place", "look", 2),
                ("out of its place", "boundary", 19), ("out of its place", "boundary", 41),
                ("unknown kind", "category", "F3"),
                ("no earlier one", "refers", 0), ("no earlier event", "names", [["x", 1, 0]]),
                ("no earlier event", "names", [["x", 0, 5]])):
            with self.subTest(field, value=value):
                self.stops(reason, lambda f: event(f).update({field: value}), True)

        def status(files: Any) -> Any:
            return next(r for r in files[T.MADE4] if r["unit"] == 35
                        and r["receipt"]["sequence"] == 5)["bodies"][0]
        self.stops("no earlier one", lambda f: status(f).update(refers=-1), True)
        self.stops("without the change itself",
                   lambda f: event(f)["details"].update(tied=["a", "b"]), True)
        self.stops("as stored, to 9 decimals", lambda f: event(f)["details"]["entries"][0].update(
            log_ratio="4.5"), True)

    def test_a_boundary_below_the_end_of_the_look(self) -> None:
        """An episode whose reset was not read counts for the end of a look and for no boundary."""
        files = copy.deepcopy(self.files)
        attempt = files[T.ARMS4][1]["looks"][2]["decided"]["events"][0]
        split = next(r for r in files[T.MADE4] if r["unit"] == 35
                     and r["receipt"]["sequence"] == 4)["bodies"][0]
        self.assertEqual((attempt["boundary"], split["boundary"]), (30, 40))
        attempt["boundary"], split["boundary"] = 29, 39
        self.sealed(files)
        self.assertEqual(self.run_on(files)["rows"]["event"], self.made["rows"]["event"])

    def test_a_stored_message_that_a_result_may_not_hold(self) -> None:
        """What a failed look and a refused planning digest say ends in the text of an exception."""
        files = copy.deepcopy(self.files)
        error = OSError(28, "No space left on device", "/some/where/receipts")
        look = files[T.ARMS4][1]["looks"][2]
        look.update(stage="stage", failed=f"stage: OSError: {error}")
        members = look["decided"]["events"][0]["details"]["equivalent"]
        members[0]["planning"] = f"refused: OSError: {error}"
        members[1]["planning"] = "refused: ValueError: no case"
        made = self.run_on(files)
        self.assertEqual(self.row("look", made, unit=35, end=30)["looks"],
                         {"failed": "stage: withheld", "stage": "stage", "sequence": 3})
        event = self.row("event", made, unit=35, end=30, number=1)
        for details in (event["statuses_and_withdrawals"]["details"],
                        event["entries_ties_and_class_of_a_tested_change"]):
            self.assertEqual([m["planning"] for m in details["equivalent"]],
                             ["refused: withheld", "refused: ValueError: no case"])

    def test_what_is_withheld_does_not_depend_on_the_machine(self) -> None:
        def on(host: str, reason: str) -> Any:
            files = copy.deepcopy(self.files)
            files[T.ARMS4][1]["looks"][2]["failed"] = reason
            with mock.patch.object(I.socket, "gethostname", return_value=host):
                made = self.run_on(files)
            return made, self.row("look", made, unit=35, end=30)["looks"]["failed"]
        path, name = "solve: OSError: '/node7/receipts'", "solve: ValueError: node7"
        self.assertEqual(on("node7", path), on("node8", path))
        self.assertEqual(on("node7", path)[1], "solve: withheld")
        # the name of a machine is never cut: it is as stored, or the pass stops on that machine
        self.assertEqual(on("node8", name)[1], name)
        with self.assertRaisesRegex(I.Refused, "a text names"):
            on("node7", name)

    def test_another_preflight_report_and_an_unexpected_exception(self) -> None:
        self.stops("preflight report", lambda f: f["preflight"]["body"]["populations"][0].update(
            observed=1))
        with mock.patch.object(T, "walk", side_effect=ValueError("a stored 320")), \
                self.assertRaisesRegex(I.Failed, r"^D4: ValueError at line \d+$") as caught:
            self.run_on(self.files)
        self.assertNotIn("a stored 320", "".join(traceback.format_exception(caught.exception)))

    def test_the_command(self) -> None:
        def limit() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (4000000 * 1024, 4000000 * 1024))
        with tempfile.TemporaryDirectory(dir="/var/tmp") as folder:      # /tmp is refused
            done = subprocess.run(
                [sys.executable, "-B", "-m", "tests.t16a_t15", "d4", "--scratch", folder,
                 "--constructed"], cwd=I.ROOT, capture_output=True, text=True, preexec_fn=limit,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertEqual(I.opened(Path(folder) / I.HOLDS["D4"])["body"], self.made)
            I.finished(I.load(), "d4", Path(folder), constructed=True)


if __name__ == "__main__":
    unittest.main()
