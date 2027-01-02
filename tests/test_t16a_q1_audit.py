"""T16A-Q1, the second program: hand-worked and generated histories, each refusal of
`offline_cases` that names it, the access lists of the protocol, and the registered commands in
temporary repositories. Everything is constructed; no stored file is opened."""
from __future__ import annotations

import ast
import contextlib
import copy
import getpass
import gzip
import hashlib
import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import (Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Set,
                    Tuple)
from unittest import mock

from tests import t16a_q1_audit as Q

Json = Dict[str, Any]
Key = Tuple[int, str]

PROGRAM = Path(Q.__file__)
PROTOCOL: Json = json.loads((PROGRAM.parent.parent / Q.PROTOCOL).read_bytes())
ARMS: List[str] = PROTOCOL["population"]["arms"]
RESULTS = "docs/thesis/results/t16a_q1/"
LOGS = PROTOCOL["records"]["folder"]
MARK = "MARKER-not-to-be-seen"
PASSES = [x["pass"] for x in PROTOCOL["passes"]
          if x["program"] == PROTOCOL["programs"]["second"]]


# ── constructed files ───────────────────────────────────────────────────────────────────────
class LookAt(NamedTuple):
    """kind: c a change; r a change back to the start document; n none; f failed."""
    end: int
    kind: str
    flag: bool


def history(text: str) -> List[LookAt]:
    return [LookAt(int(x[:-2]), x[-2], x[-1] == "1") for x in text.split()]


class Files(NamedTuple):
    d1: Json
    deployments: List[Json]
    unit_arms: List[Json]


def digest(*name: object) -> str:
    return hashlib.sha256(repr(name).encode()).hexdigest()


def told(looks: Sequence[LookAt]) -> Json:
    """The fields of D1 that T16A derived from the flags."""
    i: Any = "n/a"
    losses, returns, before = [], [], False
    for x in looks:
        if x.flag and not before:
            if i == "n/a":
                i = x.end
            else:
                returns.append(x.end)
        if before and not x.flag:
            losses.append(x.end)
        before = x.flag
    status = ("never recovered" if i == "n/a" else "recovered and never lost" if not losses else
              "recovered after a return" if before else "lost and not returned")
    return {"i": i, "returns": returns, "losses": losses, "status_at_the_horizon": status}


def t16(rows: Sequence[Json], arm: str) -> List[Json]:
    mine = [r for r in rows if r["arm"] == arm and r["stratum"] == "E"]
    risk = [r for r in mine if any(r["recovered_at_look"][:-1])]
    names: List[Tuple[str, Callable[[Json], bool]]] = [
        (s, lambda r, s=s: r["status_at_the_horizon"] == s)                     # type: ignore
        for s in PROTOCOL["definitions"]["status"]]
    names += [(f"{f}: {n}", lambda r, f=f, n=n: len(r[f]) == n) for f in ("losses", "returns")
              for n in sorted({len(r[f]) for r in mine})]
    return [{"arm": arm, "row": name, "column": "units", "over": over, "denominator": len(some),
             "value": sum(map(holds, some))}
            for name, holds in names for over, some in (("all", mine), ("at risk", risk))]


def build(specs: Dict[Key, Tuple[str, List[LookAt]]]) -> Files:
    """The three files as objects; every field that no list names holds the marker."""
    rows, deployments, unit_arms = [], [], []
    for (unit, arm), (start, looks) in specs.items():
        derived = told(looks)
        rows.append({
            "unit": unit, "arm": arm, "start": start, "stratum": "E",
            "look_ends": [x.end for x in looks], "recovered_at_look": [x.flag for x in looks],
            **derived, "k": MARK, "at_risk": MARK, "stream": MARK})
        document, sequence = digest(unit, arm, 0), 1
        published, told_looks = [(1, document)], []
        for x in looks:
            sequence += x.kind != "f"
            if x.kind == "c":
                document = digest(unit, arm, x.end)
            elif x.kind == "r":
                document = digest(unit, arm, 0)
            if x.kind != "f":
                published.append((sequence, document))
            told_looks.append({"end": x.end, "failed": MARK if x.kind == "f" else None,
                               "sequence": sequence, "status": MARK, "stage": MARK,
                               "decided": [MARK] if x.kind == "f" else None})
        deployments += [{
            "unit": unit, "arm": arm, "receipt": {"sequence": s, "sha256": MARK},
            "record": {"document": d, "lineage": MARK, "values": MARK, "status": MARK},
            "bodies": [{"kind": MARK, "look": MARK}, MARK]} for s, d in published]
        unit_arms.append({"unit": unit, "arm": arm, "looks": told_looks, "evidence": MARK,
                          "episodes": MARK, "tally": MARK})
    # rows outside Q: another arm, and another stratum under one of the four names
    for unit, arm, stratum in ((1, "S1", "E"), (900001, ARMS[0], "C")):
        rows.append({"unit": MARK, "arm": arm, "start": MARK, "look_ends": MARK,
                     "stratum": MARK if arm == "S1" else stratum, "recovered_at_look": MARK})
        for s in (1, 2):
            deployments.append({"unit": unit, "arm": arm, "receipt": MARK, "record": MARK,
                                "bodies": MARK})
        unit_arms.append({"unit": unit, "arm": arm, "looks": MARK})
    cells = [cell for arm in ARMS for cell in t16(rows, arm)]
    return Files({
        "header": {"schema_version": MARK, "protocol_sha256": MARK, "commit": MARK, "tools": MARK,
                   "inputs": [{"path": os.sep + "a-machine/results.json", "sha256": "0" * 64},
                              {"path": PROTOCOL["inputs"]["header_cross_check"]["path"],
                               "sha256": None}]},
        "body": {"rows": {"unit-arm": rows, "arm": MARK}, "coverage": MARK, "checks": MARK,
                 "tables": {"T1.1": MARK, "T1.6": [
                     {"arm": "S1", "row": MARK, "column": MARK, "over": MARK, "value": MARK,
                      "denominator": MARK}, *cells]}}}, deployments, unit_arms)


def lines(rows: Sequence[Any]) -> bytes:
    return gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode(), mtime=0)


def encoded(files: Files, sha: Optional[str] = None) -> Dict[str, bytes]:
    """The bytes of the files, with the fingerprint of unit_arms in the header of D1."""
    unit_arms = lines(files.unit_arms)
    for entry in files.d1["header"].get("inputs", []):
        if isinstance(entry, dict) and entry["sha256"] is None:
            entry["sha256"] = sha or hashlib.sha256(unit_arms).hexdigest()
    return {"d1": json.dumps(files.d1).encode(), "deployments": lines(files.deployments),
            "unit_arms": unit_arms}


def protocol_for(files: Files, units: int, starts: int) -> Json:
    """The registered protocol with the numbers of a constructed population."""
    p = copy.deepcopy(PROTOCOL)
    p["population"].update(units_per_arm=units, starts=starts, unit_arms=units * len(ARMS))
    p["records"]["rehearsal"]["required"] = False
    counts = p["published_counts"]["counts"]
    for column, arm in enumerate(p["published_counts"]["order"]):
        mine = [r for r in files.d1["body"]["rows"]["unit-arm"]
                if r["arm"] == arm and r["stratum"] == "E"]
        status = Counter(r["status_at_the_horizon"] for r in mine)
        for name in counts:
            counts[name][column] = (
                sum(r["i"] == 10 for r in mine) if name == "first recovery at 10 episodes" else
                units - status["never recovered"] if name == "ever recovered" else
                sum(bool(r["losses"]) for r in mine) if name == "units with a first loss" else
                status["recovered and never lost"] + status["recovered after a return"]
                if name == "recovered at the horizon" else status[name])
    return p


def attempt(p: Json, files: Files, sha: Optional[str] = None) -> Tuple[str, Any]:
    """Where the two kinds of pass end: the step with the rule, or "done" with both bodies."""
    data = encoded(files, sha)
    fingerprint = hashlib.sha256(data["unit_arms"]).hexdigest()
    step = "structure_audit"
    try:
        arms_of_q, body = Q.structure(p, data, fingerprint)
        step = "outcome_audit"
        return "done", (body, Q.outcome(p, arms_of_q, data["d1"]))
    except Q.Stop as stop:
        return step, stop


# ── the histories worked by hand ────────────────────────────────────────────────────────────
#: name: looks; then n, the first change (sequence, position, end), the cell, in x, last look.
HAND: Dict[str, Tuple[str, Tuple[Any, ...]]] = {
    "H1 z, H10": ("10n0 20n0 40n0 80n0 160n0 320n0 640n0", (8, None, None, None, "z", 0, 0)),
    "H1 a": ("10c1 20n1 40n1 80n1 160n1 320n1 640n1", (8, 2, 0, 10, "a", 0, 0)),
    "H1 l": ("10c1 20n1 40c0 80n0 160n0 320n0 640n0", (8, 2, 0, 10, "l", 0, 0)),
    "H1 g": ("10c0 20c1 40n1 80n1 160n1 320n1 640n1", (8, 2, 0, 10, "g", 1, 0)),
    "H1 b": ("10c0 20n0 40n0 80n0 160n0 320n0 640n0", (8, 2, 0, 10, "b", 0, 0)),
    "H2": ("10c1 20c0 40c1 80c0 160n0 320n0 640n0", (8, 2, 0, 10, "l", 0, 0)),
    "H3": ("10f0 20c1 40n1 80n1 160n1 320n1 640n1", (7, 2, 1, 20, "a", 0, 0)),
    "H4": ("10n0 20f0 40c0 80c1 160n1 320n1 640n1", (7, 3, 2, 40, "g", 1, 0)),
    "H5": ("10c0 20f0 40c1 80n1 160n1 320n1 640n1", (7, 2, 0, 10, "g", 1, 0)),
    "H6": ("10n0 20n0 30c1 40n1 60n1 80n1 160n1 320n1 640n1", (10, 4, 2, 30, "a", 0, 0)),
    "H7, H8": ("10n0 20c1 40n1 80n1 160n1 320n1 640n1", (8, 3, 1, 20, "a", 0, 0)),
    "H9 a": ("10n0 20n0 40n0 80n0 160n0 320n0 640c1", (8, 8, 6, 640, "a", 0, 1)),
    "H9 b": ("10n0 20n0 40n0 80n0 160n0 320n0 640c0", (8, 8, 6, 640, "b", 0, 1)),
    "recovered in between": ("10c0 20c1 40c0 80n0 160n0 320n0 640n0",
                             (8, 2, 0, 10, "b", 1, 0)),
    "back to the start document": ("10c0 20r0 40n0 80n0 160n0 320n0 640n0",
                                   (8, 2, 0, 10, "b", 0, 0)),
    "failed looks on both sides": ("10f0 20f0 40n0 80f0 160c1 320f1 640n1",
                                   (4, 3, 4, 160, "a", 0, 0))}
STARTS = ("start b", "start a", "start C")


def hand() -> Tuple[Json, Files]:
    """Under the first arm the histories above; under the others units without a change, but for
    one unit of each later arm, which is recovered at 20."""
    specs: Dict[Key, Tuple[str, List[LookAt]]] = {}
    for arm in reversed(ARMS):
        for unit, (looks, _) in reversed(list(enumerate(HAND.values(), start=2))):
            other = HAND["H7, H8" if unit == 2 else "H1 z, H10"][0]
            specs[unit, arm] = (STARTS[unit % 3], history(looks if arm == ARMS[0] else other))
    files = build(specs)
    return protocol_for(files, len(HAND), len(STARTS)), files


def row_of(files: Files, name: str, arm: str = ARMS[0]) -> Json:
    unit = 2 + list(HAND).index(name)
    return next(r for r in files.d1["body"]["rows"]["unit-arm"]
                if (r["unit"], r["arm"]) == (unit, arm))


def deployments_of(files: Files, name: str) -> List[Json]:
    unit = 2 + list(HAND).index(name)
    return [r for r in files.deployments if (r["unit"], r["arm"]) == (unit, ARMS[0])]


def looks_of(files: Files, name: str) -> Json:
    unit = 2 + list(HAND).index(name)
    return next(r for r in files.unit_arms if (r["unit"], r["arm"]) == (unit, ARMS[0]))


class HandWorked(unittest.TestCase):
    p: Json
    files: Files
    structure: Json
    result: Json

    @classmethod
    def setUpClass(cls) -> None:
        cls.p, cls.files = hand()
        step, made = attempt(cls.p, cls.files)
        if step != "done":
            raise AssertionError((step, made.rule, made.places))
        cls.structure, cls.result = made

    def cells(self, table: str, **row: Any) -> Dict[str, Tuple[int, int, str]]:
        return {c["column"]: (c["value"], c["denominator"], c["population"])
                for c in self.result["tables"][table] if c["row"] == row}

    def test_each_history_gives_its_row(self) -> None:
        for (name, (_, wanted)), row in zip(HAND.items(), self.result["rows"]):
            with self.subTest(name):
                self.assertEqual(tuple(row[x] for x in (
                    "n", "sequence", "position", "end", "cell", "in_x",
                    "first_change_is_last_look")), wanted)
                self.assertIs(type(row["in_x"]), bool)

    def test_the_rows_stand_in_canonical_order(self) -> None:
        wanted = [(u, arm) for arm in ARMS for u in range(2, 2 + len(HAND))]
        for body in (self.structure, self.result):
            self.assertEqual([(r["unit"], r["arm"]) for r in body["rows"]], wanted)

    def test_the_changes_of_a_unit(self) -> None:
        changes = [r["changes"] for r in self.structure["rows"][:len(HAND)]]
        for name, wanted in (("H1 z, H10", []), ("H2", [[2, 0, 10], [3, 1, 20], [4, 2, 40],
                                                       [5, 3, 80]]),
                             ("H4", [[3, 2, 40], [4, 3, 80]]), ("H5", [[2, 0, 10], [3, 2, 40]]),
                             ("back to the start document", [[2, 0, 10], [3, 1, 20]])):
            self.assertEqual(changes[list(HAND).index(name)], wanted, name)

    def test_the_body_of_the_structure_file(self) -> None:
        n = len(HAND) * len(ARMS)
        total = sum(r["n"] for r in self.structure["rows"])
        self.assertEqual(set(self.structure), {"program", "routing", "totals", "violations",
                                               "rows"})
        self.assertEqual(self.structure["violations"], {"form": 0, "identity": 0, "6": 0, "7": 0})
        self.assertEqual(self.structure["routing"], {
            "d1": {"read": n + 2, "selected": n, "passed_over": 2},
            "deployments": {"read": total + 4, "selected": total, "passed_over": 4},
            "unit_arms": {"read": n + 2, "selected": n, "passed_over": 2}})
        self.assertEqual(self.structure["totals"], {
            "keys": n, "deployments": total,
            "changes": sum(len(r["changes"]) for r in self.structure["rows"])})

    def test_tq1_by_hand(self) -> None:
        full = "not empty"
        self.assertEqual(self.cells("TQ1", arm=ARMS[0]), {
            "z": (1, 16, full), "a": (6, 16, full), "l": (2, 16, full), "g": (3, 16, full),
            "b": (4, 16, full), "a + l": (8, 16, full), "a + g": (9, 16, full),
            "g - l": (1, 16, full), "x": (4, 7, full), "x in b": (1, 4, full),
            "first change at the last look, in a": (1, 6, full),
            "first change at the last look, in b": (1, 4, full)})

    def test_an_empty_population_is_labelled(self) -> None:
        self.assertEqual(self.cells("TQ1", arm=ARMS[1])["x"], (0, 0, "empty"))
        self.assertEqual(self.cells("TQ4", arm=ARMS[1]), {
            "with a return": (0, 0, "empty"), "without a return": (0, 0, "empty")})
        self.assertEqual(self.cells("TQ2", arm=ARMS[1], end=480), {
            "units": (0, 1, "not empty"), "a + l": (0, 0, "empty"), "g + b": (0, 0, "empty")})

    def test_tq2_to_tq4_by_hand(self) -> None:
        full = "not empty"
        self.assertEqual(self.cells("TQ2", arm=ARMS[0], end=10), {
            "units": (8, 15, full), "a + l": (3, 8, full), "g + b": (5, 8, full)})
        self.assertEqual(self.cells("TQ2", arm=ARMS[0], end=640), {
            "units": (2, 15, full), "a + l": (1, 2, full), "g + b": (1, 2, full)})
        self.assertEqual(self.cells("TQ4", arm=ARMS[0]), {
            "with a return": (1, 3, full), "without a return": (2, 3, full)})
        # units 2, 5, 8, 11, 14, 17: z, g, H3 a, H6 a, H9 b, a
        self.assertEqual(self.cells("TQ3", arm=ARMS[0], start="start C"), {
            "units": (6, 16, full), "z": (1, 6, full), "a": (3, 6, full), "l": (0, 6, full),
            "g": (1, 6, full), "b": (1, 6, full)}, self.result["rows"][:16])

    def test_the_tables_have_the_registered_rows_and_columns(self) -> None:
        shells, made = self.p["results"]["tables"], self.result["tables"]
        rows = {"TQ1": [{"arm": a} for a in ARMS], "TQ4": [{"arm": a} for a in ARMS],
                "TQ2": [{"arm": a, "end": e} for a in ARMS for e in self.p["looks"]["grid"]],
                "TQ3": [{"arm": a, "start": s} for a in ARMS
                        for s in ("start C", "start a", "start b")]}
        for table, wanted in rows.items():
            self.assertEqual([(c["row"], c["column"]) for c in made[table]],
                             [(r, c) for r in wanted for c, _ in shells[table]["columns"]], table)
        self.assertEqual([(c["row"]["arm"], c["row"]["rule"], c["row"]["check"], c["kind"])
                          for c in made["TQ5"]],
                         [(a, rule, check, kind) for a in ARMS
                          for rule, check, _, kind in shells["TQ5"]["checks"]])
        self.assertTrue(all(c["equal"] is True and c["computed"] == c["reference"]
                            for c in made["TQ5"]))
        self.assertEqual({(c["kind"], c["place"]) for c in made["TQ5"]}, {
            ("identity", None), ("published", self.p["published_counts"]["place"])})

    def test_the_cells_of_t16_that_rule_14_used(self) -> None:
        self.assertEqual([(c["arm"], c["row"], c["value"]) for c in self.result["t16"]], [
            (ARMS[0], "recovered after a return", 0), (ARMS[0], "returns: 0", 15),
            (ARMS[0], "returns: 1", 1),
            *((a, r, v) for a in ARMS[1:]
              for r, v in (("recovered after a return", 0), ("returns: 0", 16)))])
        self.assertEqual(set(self.result["t16"][0]),
                         {"arm", "row", "over", "value", "denominator"})

    def test_the_sentence(self) -> None:
        self.assertEqual(self.result["sentences"][0], (
            "In the stored units of T15 final, stratum E, arm S0, 8 of 740 had a "
            "family-equivalent structure after their first adopted change and 9 at the horizon. "
            "2 of the first group were not family-equivalent at the horizon. 3 units were not "
            "family-equivalent after their first adopted change and were at the horizon. 1 made "
            "no change."))
        self.assertEqual(len(self.result["sentences"]), len(ARMS))

    def test_attribution(self) -> None:
        files = copy.deepcopy(self.files)
        for entry in files.d1["header"]["inputs"][1:]:
            entry["sha256"] = None
        files.unit_arms.insert(3, {"unit": 77, "arm": ARMS[1], "looks": MARK})
        step, (structure, result) = attempt(self.p, files)
        self.assertEqual((step, result), ("done", self.result))
        self.assertEqual(structure["rows"], self.structure["rows"])
        self.assertEqual(structure["routing"]["unit_arms"]["passed_over"],
                         self.structure["routing"]["unit_arms"]["passed_over"] + 1)
        structure["routing"]["unit_arms"] = self.structure["routing"]["unit_arms"]
        self.assertEqual(structure, self.structure)

    def test_the_structure_does_not_follow_the_flags(self) -> None:
        files = copy.deepcopy(self.files)
        for r in files.d1["body"]["rows"]["unit-arm"]:
            if r["recovered_at_look"] != MARK:
                r.update(recovered_at_look=[not f for f in r["recovered_at_look"]], i=MARK,
                         returns=MARK, status_at_the_horizon=7)
        files.d1["body"]["tables"] = MARK
        data = encoded(files)
        _, body = Q.structure(self.p, data, hashlib.sha256(data["unit_arms"]).hexdigest())
        self.assertEqual(Q.render(body), Q.render(self.structure))


# ── the refusals ────────────────────────────────────────────────────────────────────────────
def drop(rows: List[Json], row: Json) -> None:
    del rows[next(k for k, r in enumerate(rows) if r is row)]


def arm_rows(files: Files, arm: str) -> List[Json]:
    return [r for r in files.d1["body"]["rows"]["unit-arm"]
            if r["arm"] == arm and r["stratum"] == "E"]


def cell_of(files: Files, row: str, units: bool = True) -> Json:
    return next(c for c in files.d1["body"]["tables"]["T1.6"]
                if (c["arm"], c["row"]) == (ARMS[0], row) and (c["over"] == "all") is units)


def _one_unit_less(f: Files) -> None:
    for arm in ARMS:
        drop(f.d1["body"]["rows"]["unit-arm"], arm_rows(f, arm)[0])


def _one_unit_more(f: Files) -> None:
    for arm in ARMS:
        f.d1["body"]["rows"]["unit-arm"].append({**arm_rows(f, arm)[0], "unit": 99})


def _three_arms(f: Files) -> None:
    arm_rows(f, ARMS[2])[0]["unit"] = 99


def _one_start(f: Files) -> None:
    for arm in ARMS:
        for r in arm_rows(f, arm):
            r["start"] = STARTS[0] if r["start"] == STARTS[1] else r["start"]


def _flag(name: str, position: int, value: bool) -> Callable[[Files], None]:
    return lambda f: row_of(f, name)["recovered_at_look"].__setitem__(position, value)


def _looks(name: str, position: int, **change: Any) -> Callable[[Files], None]:
    return lambda f: looks_of(f, name)["looks"][position].update(change)


def _ends_turned(f: Files) -> None:
    """Two ends change places, in D1 and in unit_arms."""
    ends, looks = row_of(f, "H1 a")["look_ends"], looks_of(f, "H1 a")["looks"]
    ends[2], ends[3] = ends[3], ends[2]
    looks[2]["end"], looks[3]["end"] = ends[2], ends[3]


Case = Tuple[str, str, Callable[[Files], Any]]
REFUSALS: List[Case] = [
    # rule 6, the population: rule 1 by this program's code
    ("6", "a unit less in each arm", _one_unit_less),
    ("6", "a unit more in each arm", _one_unit_more),
    ("6", "a key twice", lambda f: f.d1["body"]["rows"]["unit-arm"].append(
        arm_rows(f, ARMS[1])[4])),
    ("6", "a key twice in the place of another", lambda f: arm_rows(f, ARMS[1])[4].update(
        unit=arm_rows(f, ARMS[1])[5]["unit"])),
    ("6", "a unit in three arms only", _three_arms),
    ("6", "two starts for one unit", lambda f: arm_rows(f, ARMS[3])[0].update(start=STARTS[1])),
    ("6", "a start too few", _one_start),
    # rule 6, the deployments: rule 3, and the form of the digest
    ("6", "a repeated sequence", lambda f: f.deployments.append(deployments_of(f, "H2")[3])),
    ("6", "a sequence that stands for the next", lambda f: deployments_of(f, "H2")[3][
        "receipt"].update(sequence=5)),
    ("6", "a missing sequence", lambda f: drop(f.deployments, deployments_of(f, "H2")[3])),
    ("6", "a missing first deployment", lambda f: drop(
        f.deployments, deployments_of(f, "H2")[0])),
    ("6", "a boolean as a sequence", lambda f: deployments_of(f, "H2")[0]["receipt"].update(
        sequence=True)),
    ("6", "a key without deployments", lambda f: [
        drop(f.deployments, d) for d in deployments_of(f, "H2")]),
    *(("6", f"a document digest of another form, {k}", lambda f, v=v: deployments_of(
        f, "H1 a")[4]["record"].update(document=v)) for k, v in enumerate(
        ("ab", "A" * 64, "0" * 64 + "\n", 7, None, {"document": MARK}))),
    # rule 7
    ("7", "a failed look that advances the sequence",
     lambda f: [x.update(sequence=x["sequence"] + 1) for x in looks_of(f, "H4")["looks"][1:]]),
    ("7", "a successful look that does not", _looks("H1 a", 3, sequence=4)),
    ("7", "other ends than those of D1", _looks("H1 a", 3, end=60)),
    ("7", "other ends in D1", lambda f: row_of(f, "H1 a")["look_ends"].__setitem__(3, 60)),
    ("7", "ends that do not increase, in both files", _ends_turned),
    ("7", "a look less", lambda f: looks_of(f, "H1 a")["looks"].pop(0)),
    ("7", "a boolean as an end in D1",
     lambda f: row_of(f, "H1 a")["look_ends"].__setitem__(0, True)),
    ("7", "a boolean as an end", _looks("H1 a", 0, end=True)),
    ("7", "a boolean as a sequence", _looks("H3", 0, sequence=True)),
    ("7", "a last sequence other than n", lambda f: drop(
        f.deployments, deployments_of(f, "H2")[-1])),
    ("7", "a key without a row", lambda f: drop(f.unit_arms, looks_of(f, "H1 a"))),
    ("7", "a key with two rows", lambda f: f.unit_arms.append(looks_of(f, "H1 a"))),
    # the form
    ("form", "a D1 row that is no object", lambda f: f.d1["body"]["rows"]["unit-arm"].append(3)),
    ("form", "a D1 arm of another type", lambda f: row_of(f, "H2").update(arm=["S0"])),
    ("form", "a D1 row without a stratum", lambda f: row_of(f, "H2").pop("stratum")),
    ("form", "a D1 unit that is a boolean", lambda f: row_of(f, "H2").update(unit=True)),
    ("form", "a D1 start of another type", lambda f: row_of(f, "H2").update(start=4)),
    ("form", "look ends that are no list", lambda f: row_of(f, "H2").update(look_ends=MARK)),
    ("form", "no rows", lambda f: f.d1["body"].update(rows=MARK)),
    ("form", "no inputs in the header", lambda f: f.d1["header"].pop("inputs")),
    ("form", "an input of another form", lambda f: f.d1["header"]["inputs"].append(MARK)),
    ("form", "a deployment that is no object", lambda f: f.deployments.append([])),
    ("form", "a deployment without its arm", lambda f: deployments_of(f, "H2")[0].pop("arm")),
    ("form", "a routing key of another type outside Q",
     lambda f: f.deployments[-1].update(unit=str(MARK))),
    ("form", "a deployment without a receipt", lambda f: deployments_of(f, "H2")[1].update(
        receipt=None)),
    ("form", "a receipt without a sequence", lambda f: deployments_of(f, "H2")[1].update(
        receipt={})),
    ("form", "a record without a document", lambda f: deployments_of(f, "H2")[1]["record"].pop(
        "document")),
    ("form", "looks that are no list", lambda f: looks_of(f, "H2").update(looks={})),
    ("form", "a look that is no object", lambda f: looks_of(f, "H2")["looks"].append(None)),
    *(("form", f"a look without {x}", lambda f, x=x: looks_of(f, "H2")["looks"][2].pop(x))
      for x in ("end", "failed", "sequence")),
    # the header
    ("identity", "the entry of unit_arms missing", lambda f: f.d1["header"]["inputs"].pop()),
    ("identity", "the entry twice", lambda f: f.d1["header"]["inputs"].append(
        f.d1["header"]["inputs"][1])),
    ("identity", "another path", lambda f: f.d1["header"]["inputs"][1].update(
        path="./" + f.d1["header"]["inputs"][1]["path"])),
    ("identity", "another sha256", lambda f: f.d1["header"]["inputs"][1].update(sha256="1" * 64)),
]
OUTCOME_REFUSALS: List[Case] = [
    ("form", "flags of another length", lambda f: row_of(f, "H2")["recovered_at_look"].pop()),
    ("form", "a flag that is no boolean", lambda f: row_of(f, "H2")[
        "recovered_at_look"].__setitem__(4, 0)),
    ("form", "an i of another type", lambda f: row_of(f, "H2").update(i=None)),
    ("form", "an i that is a boolean", lambda f: row_of(f, "H2").update(i=True)),
    ("form", "a return of another type", lambda f: row_of(f, "H2").update(returns=["40"])),
    ("form", "a status of another type", lambda f: row_of(f, "H2").update(
        status_at_the_horizon=1)),
    ("form", "no T1.6", lambda f: f.d1["body"]["tables"].pop("T1.6")),
    ("form", "a cell without over", lambda f: cell_of(f, "returns: 0").pop("over")),
    ("form", "a cell without an arm", lambda f: f.d1["body"]["tables"]["T1.6"][0].pop("arm")),
    ("9", "a recovery before the first change", _flag("H7, H8", 0, True)),
    ("9", "a true flag in a unit without a change", _flag("H1 z, H10", 5, True)),
    ("10", "a flag that changes at a look without a change", _flag("H1 a", 3, False)),
    ("10", "a flag that changes at a failed look", _flag("H5", 1, True)),
    ("11", "another i", lambda f: row_of(f, "H2").update(i=20)),
    ("11", "no i", lambda f: row_of(f, "H2").update(i="n/a")),
    ("11", "another list of returns", lambda f: row_of(f, "H2").update(returns=[])),
    ("11", "another status", lambda f: row_of(f, "H2").update(
        status_at_the_horizon="never recovered")),
    ("14", "no cell of the whole denominator", lambda f: drop(
        f.d1["body"]["tables"]["T1.6"], cell_of(f, "returns: 1"))),
    ("14", "the same for a row that is no return", lambda f: drop(
        f.d1["body"]["tables"]["T1.6"], cell_of(f, "losses: 0"))),
    ("14", "two such cells", lambda f: f.d1["body"]["tables"]["T1.6"].append(
        cell_of(f, "losses: 0"))),
    ("14", "another column", lambda f: cell_of(f, "losses: 0").update(column="looks")),
    ("14", "a value that is a boolean", lambda f: cell_of(f, "returns: 1").update(value=True)),
    ("14", "rows that do not add up", lambda f: cell_of(f, "returns: 1").update(value=2)),
    ("14", "another split of the same sum", lambda f: [
        cell_of(f, "returns: 1").update(value=3), cell_of(f, "returns: 0").update(value=13)]),
    ("14", "another row of those that returned", lambda f: cell_of(
        f, "recovered after a return").update(value=1)),
    ("14", "no row of those that returned", lambda f: [
        drop(f.d1["body"]["tables"]["T1.6"], cell_of(f, "recovered after a return", units))
        for units in (True, False)]),
]


class TheRefusals(unittest.TestCase):
    def check(self, step: str, cases: Sequence[Case]) -> None:
        for rule, name, corrupt in cases:
            with self.subTest(rule=rule, case=name):
                p, files = hand()
                corrupt(files)
                at, stop = attempt(p, files)
                self.assertEqual((at, getattr(stop, "rule", None)), (step, rule))
                self.assertTrue(stop.places)
                for place in stop.places:
                    self.assertRegex(str(place), r"\A(\d+|(d1|deployments|unit_arms|T1\.6)( \d+)?"
                                     r"|starts|.+, S0(-\d+)?)\Z")

    def test_each_refusal_of_the_structure(self) -> None:
        self.check("structure_audit", REFUSALS)

    def test_each_refusal_of_the_outcome(self) -> None:
        self.check("outcome_audit", OUTCOME_REFUSALS)

    def test_the_places_of_the_population(self) -> None:
        number, n = len(HAND) * len(ARMS), len(HAND)
        arms = [f"{x}, {arm}" for x in ("rows", "units") for arm in ARMS]
        for corrupt, wanted in (
                (_one_unit_less, arms[:4]), (_one_unit_more, arms[:4]),
                (_three_arms, ["units, " + ARMS[2]]), (_one_start, ["starts"]),
                (lambda f: f.d1["body"]["rows"]["unit-arm"].append(arm_rows(f, ARMS[1])[4]),
                 [f"rows, {ARMS[1]}", f"d1 {number + 2}"]),
                (lambda f: arm_rows(f, ARMS[3])[0].update(start=STARTS[1]),
                 [f"d1 {n * k}" for k in (1, 2, 3)])):    # the rows after the first of the unit
            p, files = hand()
            corrupt(files)
            self.assertEqual(attempt(p, files)[1].places, wanted)

    def test_rule_12_for_each_published_count_and_arm(self) -> None:
        for name in PROTOCOL["published_counts"]["counts"]:
            for column, arm in enumerate(ARMS):
                p, files = hand()
                p["published_counts"]["counts"][name][column] += 1
                at, stop = attempt(p, files)
                self.assertEqual((at, stop.rule, stop.places),
                                 ("outcome_audit", "12", [f"{name}, {arm}"]))

    def test_rule_13_on_counts_that_break_each_identity(self) -> None:
        good = {"z": 1, "a": 6, "l": 2, "g": 3, "b": 4, "x": 4, "E": 12, "H": 9,
                "at first end, elsewhere": 0}

        def broken(change: Dict[str, int]) -> Set[str]:
            found = Q.identities({**good, **change}, 16)
            return {name.split(" ")[0] + str(len(name)) if name.startswith("units") else name
                    for name, (a, b) in found.items() if a != b}
        self.assertEqual(broken({}), set())
        self.assertEqual(broken({"z": 2}), {"z + a + l + g + b"})
        self.assertEqual(broken({"x": 5, "H": 8}), {"a + l + x", "a + g"})
        self.assertEqual(broken({"x": 5}), {"a + l + x", "g - l"})
        self.assertEqual(broken({"H": 8}), {"a + g", "g - l"})
        self.assertEqual(len(broken({"at first end, elsewhere": 1})), 1)

    def test_rule_12_comes_before_13_and_9_before_the_rest(self) -> None:
        p, files = hand()
        _flag("H7, H8", 0, True)(files)
        row_of(files, "H2").update(i=20)
        p["published_counts"]["counts"]["ever recovered"][0] += 1
        self.assertEqual(attempt(p, files)[1].rule, "9")

    def test_a_violation_is_counted_over_all_rows(self) -> None:
        p, files = hand()
        for name in ("H1 a", "H2", "H3"):
            _looks(name, 6, end=641)(files)
        stop = attempt(p, files)[1]
        self.assertEqual((stop.rule, stop.places),
                         ("7", [list(HAND).index(x) for x in ("H1 a", "H2", "H3")]))

    def test_lines_that_are_no_json_or_do_not_end(self) -> None:
        p, files = hand()
        for key in ("deployments", "unit_arms"):
            for spoil in (lambda b: b + b"{\n", lambda b: b + b"\n", lambda b: b[:-1],
                          lambda b: b + b"\xff\n"):
                data = encoded(copy.deepcopy(files), "2" * 64)
                data[key] = gzip.compress(spoil(gzip.decompress(data[key])), mtime=0)
                with self.assertRaises(Q.Stop) as caught:
                    Q.structure(p, data, "2" * 64)
                self.assertEqual(caught.exception.rule, "form")
                self.assertEqual(len(caught.exception.places), 1)
        with self.assertRaises(Q.Stop) as caught:
            Q.structure(p, {**data, "d1": b"{"}, "2" * 64)
        self.assertEqual(caught.exception.rule, "form")

    def test_an_end_off_the_grid_in_both_files_makes_no_table(self) -> None:
        p, files = hand()
        row_of(files, "H6")["look_ends"][2] = looks_of(files, "H6")["looks"][2]["end"] = 35
        row_of(files, "H6")["i"] = 35
        with self.assertRaises(ValueError):
            attempt(p, files)


# ── the access lists ────────────────────────────────────────────────────────────────────────
Asked = List[Tuple[Any, ...]]


class SeenDict(dict):                                                            # type: ignore
    """An object that records what is asked of it and hands out recording containers."""

    def __init__(self, value: Json, at: Tuple[Any, ...], log: Asked) -> None:
        super().__init__({k: seen(v, (*at, k), log) for k, v in value.items()})
        self.at, self.log = at, log

    def __getitem__(self, key: Any) -> Any:
        self.log.append((*self.at, key))
        return super().__getitem__(key)

    def __contains__(self, key: Any) -> bool:
        self.log.append((*self.at, key))
        return super().__contains__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self.log.append((*self.at, key))
        return super().get(key, default)

    def _whole(self, name: str) -> Callable[..., Any]:
        self.log.append((*self.at, "#whole"))
        return getattr(super(), name)

    def __iter__(self) -> Any:
        return self._whole("__iter__")()

    def __len__(self) -> int:
        return self._whole("__len__")()

    def __eq__(self, other: Any) -> bool:
        return self._whole("__eq__")(other)

    def __repr__(self) -> str:
        return self._whole("__repr__")()

    def keys(self) -> Any:
        return self._whole("keys")()

    def values(self) -> Any:
        return self._whole("values")()

    def items(self) -> Any:
        return self._whole("items")()


class SeenList(list):                                                            # type: ignore
    def __init__(self, value: List[Any], at: Tuple[Any, ...], log: Asked) -> None:
        super().__init__(seen(v, (*at, k), log) for k, v in enumerate(value))
        self.at, self.log = at, log

    def __getitem__(self, key: Any) -> Any:
        self.log.append((*self.at, key))
        return super().__getitem__(key)

    def __len__(self) -> int:
        self.log.append((*self.at, "#length"))
        return super().__len__()

    def __iter__(self) -> Any:
        self.log += [(*self.at, k) for k in range(super().__len__())]
        return super().__iter__()

    def __eq__(self, other: Any) -> bool:
        self.log.append((*self.at, "#whole"))
        return super().__eq__(other)

    def __repr__(self) -> str:
        self.log.append((*self.at, "#whole"))
        return super().__repr__()


def seen(value: Any, at: Tuple[Any, ...], log: Asked) -> Any:
    return (SeenDict(value, at, log) if isinstance(value, dict) else
            SeenList(value, at, log) if isinstance(value, list) else value)


def named(path: Sequence[Any]) -> str:
    """A path in the notation of the matrix, without the use."""
    made = ""
    for x in path:
        made += ("[*]" if isinstance(x, int) else x if str(x).startswith("#") else
                 f".{x}" if made else str(x))
    return made


def listed(fields: Sequence[str]) -> Tuple[Set[str], Set[str]]:
    """The fields of a list, and with them the containers on the way to them."""
    own = {f if f.endswith("#length") else f.split("#")[0] for f in fields}
    way = {f[:k] for f in own for k, x in enumerate(f) if x in ".[#"}
    return own, own | way


class Access:
    """What a run may ask at a step, and which listed fields its cases have asked."""

    def __init__(self, step: str) -> None:
        self.m = next(x for x in PROTOCOL["access"]["matrix"]
                      if (x["reader"], x.get("step")) == ("second", step))
        self.covered: Set[str] = set()
        self.bad: List[str] = []

    def every(self) -> Set[str]:
        return {f"{file}|{kind}|{field}" for file in ("d1", "deployments", "unit_arms")
                for kind, fields in self.m[file].items() for field in listed(fields)[0]}

    def _one(self, file: str, kinds: Sequence[str], path: Sequence[Any]) -> None:
        found = [f"{file}|{k}|{named(path)}" for k in kinds
                 if named(path) in listed(self.m[file][k])[1]]
        self.covered |= set(found)
        if not found:
            self.bad.append(f"{file}: {named(path)}")

    def check(self, value: Any, log: Asked, q: Set[Key]) -> None:
        if isinstance(value, dict) and "body" in value:
            for path in log:
                self._d1(value, path)
        elif isinstance(value, dict):
            file = "unit_arms" if "looks" in value else "deployments"
            in_q = (value.get("unit"), value.get("arm")) in q
            for path in log:
                self._one(file, ("every row", "row of Q") if in_q else ("every row",), path)

    def _d1(self, value: Any, path: Tuple[Any, ...]) -> None:
        if path[0] == "header":
            if path[:2] == ("header", "inputs") and "#whole" not in path:
                self.covered.add("d1|header|inputs")
            elif path != ("header",):
                self.bad.append(f"d1: {named(path)}")
            return
        for place, kinds in ((("body", "rows", "unit-arm"), ("every row", "row of Q")),
                             (("body", "tables", "T1.6"), ("every cell",
                                                           "cell of one of the four arms"))):
            if place[1] == "tables" and "T1.6" not in self.m["d1"]:
                continue
            if path == place[:len(path)] or path == (*place, "#length"):
                return
            if path[:3] == place and isinstance(path[3], int):
                if len(path) == 4:
                    return
                row = value["body"][place[1]][place[2]][path[3]]
                lists = self.m["d1"] if place[1] == "rows" else self.m["d1"]["T1.6"]
                mine = isinstance(row.get("arm"), str) and row["arm"] in ARMS
                if place[1] == "rows" and mine and row.get("stratum") != "E" \
                        and path[4:] == ("stratum",):
                    return
                mine = mine and row.get("stratum", "E") == "E"
                found = [k for k in kinds[:1 + mine]
                         if named(path[4:]) in listed(lists[k])[1]]
                name = "d1" if place[1] == "rows" else "d1 T1.6"
                self.covered |= {f"{name}|{k}|{named(path[4:])}" for k in found}
                if not found:
                    self.bad.append(f"d1: {named(path[4:])}")
                return
        self.bad.append(f"d1: {named(path)}")


@contextlib.contextmanager
def watched(access: Access, q: Set[Key]) -> Iterator[None]:
    """Every decoded value of the program is a recording one and is checked when it is done."""
    calls: List[Tuple[Any, Asked]] = []

    def parsed(data: bytes) -> Any:
        try:
            value = json.loads(data)
        except ValueError:
            return None
        log: Asked = []
        calls.append((value, log))
        made = seen(value, (), log)
        log.clear()
        return made
    with mock.patch.object(Q, "parsed", parsed):
        yield
    for value, log in calls:
        access.check(value, log, q)


class TheAccess(unittest.TestCase):
    def test_every_call_stays_inside_the_lists_and_they_are_covered(self) -> None:
        q = {(unit, arm) for unit in range(2, 2 + len(HAND)) for arm in ARMS}
        s5, s7 = Access("S5"), Access("S7")
        for _, name, corrupt in [("", "as built", lambda f: None), *REFUSALS, *OUTCOME_REFUSALS]:
            p, files = hand()
            corrupt(files)
            data = encoded(files)
            fingerprint = hashlib.sha256(data["unit_arms"]).hexdigest()
            arms_of_q = None
            for access in (s5, s7):
                with watched(access, q), contextlib.suppress(Q.Stop):
                    arms_of_q, _ = Q.structure(p, data, fingerprint)
                self.assertEqual(access.bad, [], name)
            if arms_of_q is not None:
                with watched(s7, q), contextlib.suppress(Q.Stop):
                    Q.outcome(p, arms_of_q, data["d1"])
                self.assertEqual(s7.bad, [], name)
        self.assertEqual(s5.every() - s5.covered, set())
        nested = {f"d1 T1.6|{kind}|{field}" for kind, fields in s7.m["d1"]["T1.6"].items()
                  for field in listed(fields)[0]}
        flat = {x for x in s7.every() if not x.startswith("d1|T1.6|")}
        self.assertEqual((flat | nested) - s7.covered, set())

    def test_the_watch_sees_a_field_outside_the_lists(self) -> None:
        q = {(2, ARMS[0])}
        row = {"unit": 2, "arm": ARMS[0], "bodies": [], "receipt": {"sequence": 1},
               "record": {"document": "x", "lineage": "y"}}
        for ask, wanted in ((lambda v: v["bodies"], "deployments: bodies"),
                            (lambda v: v["record"]["lineage"], "deployments: record.lineage"),
                            (lambda v: list(v["record"]), "deployments: record#whole"),
                            (lambda v: v.get("texts"), "deployments: texts")):
            access = Access("S5")
            with watched(access, q):
                ask(Q.parsed(json.dumps(row).encode()))
            self.assertEqual(set(access.bad), {wanted})
        d1 = {"header": {}, "body": {"rows": {"unit-arm": [
            {"arm": ARMS[0], "stratum": "E", "i": 10}]}, "tables": {"T1.6": []}}}
        for ask, wanted in ((lambda v: v["body"]["tables"], "d1: body.tables"),
                            (lambda v: v["body"]["rows"]["unit-arm"][0]["i"], "d1: i")):
            access = Access("S5")
            with watched(access, q):
                ask(Q.parsed(json.dumps(d1).encode()))
            self.assertEqual(set(access.bad), {wanted})

    def test_imports_and_constants(self) -> None:
        tree = ast.parse(PROGRAM.read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {str(n.module) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual({n.split(".")[0] for n in names}, set(sys.stdlib_module_names))
        numbers = {n.value for n in ast.walk(tree)
                   if isinstance(n, ast.Constant) and type(n.value) is int}
        fixed = {PROTOCOL["population"][x] for x in ("units_per_arm", "starts", "unit_arms")}
        fixed |= {PROTOCOL["looks"]["horizon"]} | {
            x for row in PROTOCOL["published_counts"]["counts"].values() for x in row if x > 20}
        self.assertEqual(numbers & fixed, set())
        texts = {n.value for n in ast.walk(tree)
                 if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertEqual(texts & {*ARMS, *PASSES[1:], *(
            f["path"] for f in PROTOCOL["inputs"]["files"])}, set())


# ── generated histories ─────────────────────────────────────────────────────────────────────
class Generated(NamedTuple):
    protocol: Json
    files: Files
    cells: Dict[Key, str]
    changes: Dict[Key, List[List[int]]]


def generate(seed: int) -> Generated:
    """Histories at the full population, each made from a cell that is drawn first."""
    rng, looks = random.Random(seed), PROTOCOL["looks"]
    units, starts = (PROTOCOL["population"][x] for x in ("units_per_arm", "starts"))
    specs: Dict[Key, Tuple[str, List[LookAt]]] = {}
    cells, changes = {}, {}
    for unit in range(units):
        for arm in ARMS:
            ends = [e for e in looks["grid"]
                    if e in looks["scheduled_ends"] or rng.random() < 0.3]
            good = [k for k in range(len(ends)) if rng.random() < 0.85] or [0]
            cell = rng.choice("zalgb")
            number = 0 if cell == "z" else rng.randint(1 + (cell in "lg"), 5)
            changed = sorted(rng.sample(good, min(number, len(good))))
            if cell in "lg" and len(changed) < 2:
                good = list(range(len(ends)))
                changed = sorted(rng.sample(good, 2))
            after = [rng.random() < 0.5 for _ in changed]
            if changed:
                after[0], after[-1] = cell in "al", cell in "ag"
            flag, made, sequence, mine = False, [], 1, []
            for k, end in enumerate(ends):
                sequence += k in good
                if k in changed:
                    flag = after[changed.index(k)]
                    mine.append([sequence, k, end])
                made.append(LookAt(end, "c" if k in changed else "n" if k in good else "f", flag))
            specs[unit, arm] = (f"start {unit % starts}", made)
            cells[unit, arm], changes[unit, arm] = cell, mine
    files = build(specs)
    for rows in (files.d1["body"]["rows"]["unit-arm"], files.deployments, files.unit_arms):
        rng.shuffle(rows)
    return Generated(protocol_for(files, units, starts), files, cells, changes)


SEED = PROTOCOL["offline_cases"]["generated"]["seed"]


class TheGeneratedCases(unittest.TestCase):
    made: Generated
    text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.made = generate(SEED)
        cls.text = json.dumps(cls.made.files)

    def fresh(self) -> Files:
        return Files(*json.loads(self.text))

    def test_the_known_cells_and_lists_come_back(self) -> None:
        step, made = attempt(self.made.protocol, self.fresh())
        self.assertEqual(step, "done")
        structure, result = made
        self.assertEqual([(r["unit"], r["arm"]) for r in result["rows"]],
                         [(u, arm) for arm in ARMS for u in range(740)])
        self.assertEqual({(r["unit"], r["arm"]): r["cell"] for r in result["rows"]},
                         self.made.cells)
        self.assertEqual({(r["unit"], r["arm"]): r["changes"] for r in structure["rows"]},
                         self.made.changes)
        for arm in ARMS:
            told_cells = Counter(c for (_, a), c in self.made.cells.items() if a == arm)
            of = {c["column"]: c["value"] for c in result["tables"]["TQ1"]
                  if c["row"] == {"arm": arm}}
            self.assertEqual({x: of[x] for x in "zalgb"}, {x: told_cells[x] for x in "zalgb"})
            for table, columns in (("TQ2", ("units",)), ("TQ3", tuple("zalgb"))):
                for column in columns:
                    self.assertEqual(
                        sum(c["value"] for c in result["tables"][table]
                            if c["row"]["arm"] == arm and c["column"] == column),
                        740 - of["z"] if column == "units" else of[column])
        self.assertEqual(len(result["tables"]["TQ2"]), 4 * 12 * 3)
        self.assertEqual(len(result["tables"]["TQ3"]), 4 * 30 * 6)

    def first(self, files: Files, holds: Callable[[Key, List[List[int]]], bool]
              ) -> Tuple[Json, List[Json], Json]:
        """Of the first unit-arm that fits: its row of D1, its deployments in order, its looks."""
        key = next(k for k, c in self.made.changes.items() if holds(k, c))

        def of(rows: List[Json]) -> List[Json]:
            return [r for r in rows if (r["unit"], r["arm"]) == key]
        return (of(files.d1["body"]["rows"]["unit-arm"])[0],
                sorted(of(files.deployments), key=lambda r: r["receipt"]["sequence"]),
                of(files.unit_arms)[0])

    def quiet(self, files: Files) -> Tuple[Json, int]:
        """A row of D1 and a look after its first change that made no change."""
        row, _, _ = self.first(files, lambda _, c: bool(c) and c[-1][2] < 320)
        return row, len(row["look_ends"]) - 1

    def corrupt(self, name: str, p: Json, files: Files) -> None:
        row, deployments, looks = self.first(files, lambda _, c: bool(c) and c[0][1] > 0)
        rows, cells = files.d1["body"]["rows"]["unit-arm"], files.d1["body"]["tables"]["T1.6"]
        if name == "C1":
            drop(rows, row)
        elif name == "C2":
            row["look_ends"][row["look_ends"].index(40)] = 50
        elif name == "C3":
            drop(files.deployments, deployments[1])
        elif name == "C4":
            files.deployments.append(deployments[1])
        elif name in ("C5", "C6", "C7", "C9"):      # events, which this program does not read
            deployments[2]["bodies"] = []
        elif name == "C8":
            _, mine, _ = self.first(files, lambda _, c: not c)
            mine[2]["record"]["document"] = "ab" * 32
        elif name == "C10":
            looks = next(r for r in files.unit_arms if r["looks"] != MARK
                         and any(x["failed"] for x in r["looks"])
                         and (r["unit"], r["arm"]) in self.made.cells)
            at = next(k for k, x in enumerate(looks["looks"]) if x["failed"])
            for x in looks["looks"][at:]:
                x["sequence"] += 1
        elif name == "C11":
            looks["looks"][-1]["end"] = 641
        elif name == "C13":
            row["recovered_at_look"][0] = True
        elif name == "C14":
            row, at = self.quiet(files)
            row["recovered_at_look"][at] = not row["recovered_at_look"][at]
        elif name == "C15":
            row["i"] = 20 if row["i"] == 10 else 10
        elif name == "C16":
            row["returns"] = [*row["returns"], 640]
        elif name == "C17":
            row["status_at_the_horizon"] += " "
        elif name == "C18":
            p["published_counts"]["counts"]["ever recovered"][2] -= 1
        elif name in ("C19", "C20"):
            cell = next(c for c in cells if c["arm"] == ARMS[3] and c["row"] == "returns: 1"
                        and c["over"] == "all")
            if name == "C19":
                drop(cells, cell)
            else:
                cell["value"] += 1
        else:
            raise AssertionError(name)

    def test_each_corruption_is_refused_where_the_list_says(self) -> None:
        tried = []
        for name, _, wanted in PROTOCOL["offline_cases"]["generated"]["corruptions"]:
            mine = [(x, rule) for x, rule in wanted.items() if x in PASSES]
            if not mine or name in ("C12", "C21"):      # of the identity: in the repositories
                continue
            with self.subTest(name):
                p, files = copy.deepcopy(self.made.protocol), self.fresh()
                self.corrupt(name, p, files)
                at, stop = attempt(p, files)
                (step, rule), = mine
                if rule == "passes":
                    self.assertNotEqual(at, step)
                else:
                    self.assertEqual((at, stop.rule), (step, rule))
                tried.append(name)
        self.assertEqual(len(tried), 19)


# ── the registered commands, in temporary repositories ──────────────────────────────────────
def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Repository:
    """A repository with the program, constructed inputs, a protocol for them and the identity
    record in the registered form. `late`: a change of the inputs after the identities are made."""

    def __init__(self, folder: str, p: Json, files: Files, sha_in_header: Optional[str] = None,
                 late: Optional[Callable[[Dict[str, bytes]], None]] = None) -> None:
        self.root, p = Path(folder).resolve() / "repository", copy.deepcopy(p)
        data = encoded(files, sha_in_header)
        (self.root / "tests").mkdir(parents=True)
        shutil.copyfile(PROGRAM, self.root / "tests" / PROGRAM.name)
        self.git("init", "-q")
        for f in p["inputs"]["files"]:
            self.put(f["path"], data[f["key"]])
        p["inputs"]["pinned_commit"] = self.commit()
        files_told = []
        for f in p["inputs"]["files"]:
            bytes_ = data[f["key"]]
            f.update(size=len(bytes_), blob=self.git("rev-parse", f"HEAD:{f['path']}"),
                     sha256=sha(bytes_) if f["key"] == "d1" else None)
            files_told.append({"key": f["key"], "path": f["path"], "blob": f["blob"],
                               "size": f["size"], "sha256": sha(bytes_)})
        self.p = p
        self.put(Q.PROTOCOL, Q.render(p))
        self.identity = {
            "header": {"schema_version": "maaos-t16a-q1-identity-1", "inputs": files_told,
                       "protocol_sha256": sha(Q.render(p)), "commit": self.commit(),
                       "tools": {"python": "3.12.0"}},
            "body": {"label": "derived fingerprint", "files": files_told,
                     "pinned_commit": p["inputs"]["pinned_commit"]}}
        self.put(RESULTS + "identity.json", Q.render(self.identity))
        if late:
            late(data)
            for f in p["inputs"]["files"]:
                self.put(f["path"], data[f["key"]])
        self.commit()

    def git(self, *command: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.root), "-c", "user.name=nobody", "-c", "user.email=n@n.invalid",
             "-c", "commit.gpgsign=false", *command], check=True, capture_output=True, text=True,
            env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}).stdout.strip()

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def put(self, path: str, data: bytes) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_bytes(data)

    def json(self, path: str) -> Any:
        return json.loads((self.root / path).read_bytes())

    def files(self) -> Dict[str, bytes]:
        return {str(x.relative_to(self.root)): x.read_bytes()
                for x in sorted((self.root / RESULTS).rglob("*")) if x.is_file()}

    def run(self, name: str, limit_kib: int = 4000000) -> Tuple[int, str]:
        """The pass in this process, with the limit that it is told."""
        out = io.StringIO()
        with mock.patch.object(Q.resource, "getrlimit", lambda _: (
                Q.resource.RLIM_INFINITY if limit_kib < 0 else limit_kib * 1024, -1)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            return Q.main(name.split(), self.root), out.getvalue()

    def command(self, line: str) -> "subprocess.CompletedProcess[str]":
        return subprocess.run(["bash", "-c", f"ulimit -v 4000000; exec {line}"], cwd=self.root,
                              capture_output=True, text=True,
                              env={**os.environ, "PATH": os.pathsep.join(
                                  [str(self.bin()), os.environ["PATH"]])})

    def bin(self) -> Path:
        """`python` of the registered commands is the one of these tests."""
        folder = self.root.parent / "bin"
        if not folder.exists():
            folder.mkdir()
            (folder / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            (folder / "python").chmod(0o755)
        return folder

    def refit(self, name: str) -> None:
        """Makes the completion record of a pass fit the files as they are."""
        path = f"{LOGS}{name}.completion.json"
        record = self.json(path)
        for f in record["files"]:
            data = (self.root / f["path"]).read_bytes()
            f.update(size=len(data), sha256=sha(data))
        self.put(path, Q.render(record))


class InARepository(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def small(self, **given: Any) -> Repository:
        return Repository(self.folder, *hand(), **given)

    def through(self, repository: Repository, *names: str) -> None:
        for name in names:
            self.assertEqual(repository.run(name), (0, f"{name}: exit code 0\n"))
            repository.commit()

    def stopped(self, repository: Repository, name: str, rule: str, places: List[Any]) -> None:
        """The stop leaves its records, no result and no completion record."""
        entry = next(x for x in PROTOCOL["passes"] if x["pass"] == name)
        before = repository.files()
        self.assertEqual(repository.run(name), (1, f"{name}: exit code 1\n"))
        logs = {LOGS + f"{name}.{x}.json" for x in ("run", "resources", "failure")}
        new = set(repository.files()) - set(before)
        self.assertEqual(new - {LOGS + f"{name}.differs.json"}, logs)
        self.assertEqual({k: v for k, v in repository.files().items() if k in before}, before)
        self.assertEqual(repository.json(LOGS + f"{name}.failure.json"), {
            "pass": name, "rule": rule, "count": len(places), "places": places})
        record = repository.json(LOGS + f"{name}.run.json")
        self.assertEqual((record["exit_code"], record["command"]), (1, entry["command"]))
        self.assertIsNotNone(record["end"])

    def test_the_registered_commands_at_the_full_population(self) -> None:
        made = generate(SEED + 1)
        repository = Repository(self.folder, made.protocol, made.files)
        commits = {}
        for name in PASSES:
            entry = next(x for x in PROTOCOL["passes"] if x["pass"] == name)
            commits[name] = repository.git("rev-parse", "HEAD")
            before = set(repository.files())
            done = repository.command(entry["command"])
            self.assertEqual((done.returncode, done.stdout, done.stderr),
                             (0, f"{name}: exit code 0\n", ""))
            new = sorted(set(repository.files()) - before)
            logs = [LOGS + x for x in entry["records"].values()]
            self.assertEqual(new, sorted([*logs, *([entry["writes"]] if entry["writes"] else [])]))
            self.check_records(repository, entry, commits[name])
            repository.commit()
        structure = repository.json(RESULTS + "structure_audit.json")
        result = repository.json(RESULTS + "q1_audit.json")
        self.assertEqual([r["changes"] for r in structure["body"]["rows"]],
                         [made.changes[u, arm] for arm in ARMS for u in range(740)])
        self.assertEqual([r["cell"] for r in result["body"]["rows"]],
                         [made.cells[u, arm] for arm in ARMS for u in range(740)])
        for file, name in ((structure, "structure_audit"), (result, "outcome_audit")):
            self.assertEqual(set(file), {"header", "body"})
            self.assertEqual(file["header"], {
                "schema_version": PROTOCOL["results"]["schema_versions"][
                    "structure_audit.json" if name == "structure_audit" else "q1_audit.json"],
                "protocol_sha256": sha((repository.root / Q.PROTOCOL).read_bytes()),
                "inputs": repository.identity["body"]["files"], "commit": commits[name],
                "tools": {"python": Q.platform.python_version()}})
        for path, data in repository.files().items():
            if path in (Q.PROTOCOL, RESULTS + "identity.json"):
                continue
            self.assertEqual(data, Q.render(json.loads(data)), path)
            for private in (MARK, str(repository.root), f"{Path.home()}/", "a-machine",
                            f'"{socket.gethostname()}"', f'"{getpass.getuser()}"'):
                self.assertNotIn(private, data.decode(), path)

    def check_records(self, repository: Repository, entry: Json, head: str) -> None:
        name, folder = entry["pass"], LOGS
        run = repository.json(folder + entry["records"]["run"])
        self.assertEqual(set(run), {"pass", "command", "commit", "inputs", "start", "end",
                                    "exit_code", "regenerated"})
        self.assertEqual((run["pass"], run["command"], run["commit"], run["exit_code"]),
                         (name, entry["command"], head, 0))
        for x in ("start", "end"):
            self.assertRegex(run[x], r"\A\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00\Z")
        self.assertEqual(run["inputs"], [
            {"path": path, "size": (repository.root / path).stat().st_size,
             "sha256": sha((repository.root / path).read_bytes())} for path in entry["reads"]])
        self.assertEqual(run["regenerated"], None if entry["writes"] else {
            **run["inputs"][-1], "equal": True})
        resources = repository.json(folder + entry["records"]["resources"])
        self.assertEqual(set(resources), {"pass", "wall_seconds", "processor_seconds",
                                          "peak_resident_kib", "address_space_limit_kib"})
        self.assertEqual(resources["address_space_limit_kib"], 4000000)
        self.assertGreaterEqual(resources["wall_seconds"], 0)
        listed_files = repository.json(folder + entry["records"]["completion"])
        paths = sorted([folder + entry["records"]["run"], folder + entry["records"]["resources"],
                        *([entry["writes"]] if entry["writes"] else [])])
        self.assertEqual(listed_files, {"pass": name, "files": [
            {"path": path, "size": (repository.root / path).stat().st_size,
             "sha256": sha((repository.root / path).read_bytes())} for path in paths]})

    def test_the_files_that_each_pass_opens(self) -> None:
        """By the audit events of the interpreter, in a process for each pass."""
        repository = self.small()
        watch = """import runpy, sys
seen = []
sys.addaudithook(lambda event, given: seen.append(given[0]) if event == "open" else None)
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as done:
    print(done.code, *(x for x in map(str, seen) if not x.isdigit()), sep="\\n")
"""
        program = "tests/t16a_q1_audit.py"
        for name in PASSES:
            entry = next(x for x in PROTOCOL["passes"] if x["pass"] == name)
            done = subprocess.run(
                ["bash", "-c", 'ulimit -v 4000000; exec "$@"', "x", sys.executable, "-B", "-c",
                 watch, program, name], cwd=repository.root, capture_output=True, text=True)
            told_lines = done.stdout.splitlines()
            self.assertEqual(told_lines[:2], [f"{name}: exit code 0", "0"], done.stderr)
            opened = {os.path.relpath(os.path.join(repository.root, x), repository.root)
                      for x in told_lines[2:]}
            opened = {x for x in opened if not x.startswith("..")}
            allowed = {program, *PROTOCOL["pass_rules"]["control_records"], *entry["reads"],
                       *(LOGS + x for x in entry["records"].values())}
            if entry["writes"]:
                allowed.add(entry["writes"])
            for before in entry["after"]:
                if before != "identity":
                    other = next(x for x in PROTOCOL["passes"] if x["pass"] == before)
                    self.assertEqual(other["program"], program)
                    allowed |= {LOGS + x for x in other["records"].values()}
                    allowed |= {other["writes"]} - {None}
            self.assertEqual(opened - allowed, set(), name)
            self.assertLessEqual(set(entry["reads"]), opened)
            repository.commit()

    def refused(self, repository: Repository, name: str, words: str, limit: int = 4000000) -> None:
        before = repository.files()
        code, out = repository.run(name, limit)
        self.assertEqual((code, out.count("\n")), (2, 1), out)
        self.assertIn(words, out)
        self.assertNotIn(str(repository.root), out)
        self.assertEqual(repository.files(), before)

    def test_the_refused_starts_before_the_first_pass(self) -> None:
        repository = self.small()
        for limit in (-1, 4000001):
            self.refused(repository, "structure_audit", "limit", limit)
        for name in ("", "structure_primary", "identity", "structure_audit --force", "nothing"):
            self.refused(repository, name, "argument")
        self.refused(repository, "structure_audit_regeneration_1", "clean")
        self.refused(repository, "outcome_audit", "clean")
        stray = repository.root / "stray"
        stray.write_text("x")
        self.refused(repository, "structure_audit", "clean")
        stray.unlink()
        for path in (RESULTS + "structure_audit.json", *(
                f"{LOGS}structure_audit.{x}.json"
                for x in ("run", "resources", "completion", "failure", "differs"))):
            repository.put(path, b"{}\n")
            self.refused(repository, "structure_audit", "clean")
            repository.commit()
            self.refused(repository, "structure_audit", "exists")
            (repository.root / path).unlink()
            repository.commit()
        self.through(repository, "structure_audit")

    def test_an_input_that_git_ignores_is_not_committed(self) -> None:
        repository = self.small()
        path = PROTOCOL["inputs"]["files"][1]["path"]
        repository.git("rm", "-q", "--cached", path)
        repository.put(".gitignore", b"*.gz\n")
        repository.commit()
        self.refused(repository, "structure_audit", "clean")

    def test_an_identity_record_of_another_form(self) -> None:
        repository = self.small()
        path = RESULTS + "identity.json"

        def changed(change: Callable[[Json], Any]) -> bytes:
            value = copy.deepcopy(repository.identity)
            change(value)
            return Q.render(value)
        for data in (
                b"{}\n", b"[]\n", json.dumps(repository.identity).encode(),
                changed(lambda v: v["header"].update(protocol_sha256="0" * 64)),
                changed(lambda v: v["header"].update(commit="HEAD")),
                changed(lambda v: v["header"].update(schema_version="1")),
                changed(lambda v: v["header"]["tools"].update(python=3)),
                changed(lambda v: v["body"].update(label="a label")),
                changed(lambda v: v["body"].update(pinned_commit="0" * 40)),
                changed(lambda v: v["body"]["files"].pop()),
                changed(lambda v: v["body"]["files"].reverse()),
                changed(lambda v: [x["files" if x is v["body"] else "inputs"][1].update(size=3)
                                   for x in (v["body"], v["header"])]),
                changed(lambda v: [x[0].update(sha256="0" * 64) for x in (
                    v["body"]["files"], v["header"]["inputs"])]),
                changed(lambda v: [x[1].update(sha256="no") for x in (
                    v["body"]["files"], v["header"]["inputs"])]),
                changed(lambda v: v["body"].update(more=1))):
            repository.put(path, data)
            repository.commit()
            self.refused(repository, "structure_audit", "before")
        (repository.root / path).unlink()
        repository.commit()
        self.refused(repository, "structure_audit", "before")

    def test_a_pass_waits_for_the_one_before_it(self) -> None:
        repository = self.small()
        self.through(repository, "structure_audit")
        self.refused(repository, "structure_audit", "exists")
        self.refused(repository, "structure_audit_regeneration_2", "before")
        self.refused(repository, "outcome_audit", "before")
        completion = f"{LOGS}structure_audit.completion.json"
        good = (repository.root / completion).read_bytes()
        for change in (lambda r: r["files"].pop(), lambda r: r.update({"pass": "x"}),
                       lambda r: r["files"][0].update(size=1),
                       lambda r: r["files"][1].update(sha256="0" * 64)):
            record = json.loads(good)
            change(record)
            repository.put(completion, Q.render(record))
            repository.commit()
            self.refused(repository, "structure_audit_regeneration_1", "before")
        repository.put(completion, good)
        log = f"{LOGS}structure_audit.resources.json"
        kept = (repository.root / log).read_bytes()
        repository.put(log, kept + b" ")
        repository.commit()
        self.refused(repository, "structure_audit_regeneration_1", "before")
        (repository.root / log).unlink()
        repository.commit()
        self.refused(repository, "structure_audit_regeneration_1", "before")
        repository.put(log, kept)
        repository.commit()
        self.through(repository, "structure_audit_regeneration_1")

    def test_the_stops_on_an_identity(self) -> None:
        def changed(data: Dict[str, bytes]) -> None:                                    # C21
            data["d1"] = data["d1"][:-1] + b" }"
            data["unit_arms"] = data["unit_arms"][:-1] + bytes([data["unit_arms"][-1] ^ 1])
        self.stopped(self.small(late=changed), "structure_audit", "identity", ["d1", "unit_arms"])

    def test_the_stop_on_the_header_of_d1(self) -> None:                                # C12
        self.stopped(self.small(sha_in_header="3" * 64), "structure_audit", "identity", ["d1"])

    def test_a_stop_of_the_structure_shows_no_value(self) -> None:
        p, files = hand()
        for d in deployments_of(files, "H2"):
            d["record"]["document"] = MARK
        looks_of(files, "H3")["looks"][0]["sequence"] = MARK
        repository = Repository(self.folder, p, files)
        rows = [k for k, r in enumerate(files.deployments)
                if r["record"] != MARK and r["record"]["document"] == MARK]
        self.stopped(repository, "structure_audit", "6", [f"deployments {k}" for k in rows])
        repository.commit()
        self.refused(repository, "structure_audit", "exists")
        self.assertNotIn(MARK.encode(), b"".join(repository.files().values()))

    def test_only_the_first_twenty_places_are_told(self) -> None:
        p, files = hand()
        for r in files.unit_arms[:30]:
            r["looks"][0]["end"] = MARK
        repository = Repository(self.folder, p, files)
        self.assertEqual(repository.run("structure_audit")[0], 1)
        told_ = repository.json(f"{LOGS}structure_audit.failure.json")
        self.assertEqual((told_["rule"], told_["count"], len(told_["places"])), ("7", 30, 20))

    def test_an_error_is_told_by_its_type_and_place(self) -> None:
        repository = self.small()

        def fails(*_: Any) -> None:
            raise KeyError(MARK)
        with mock.patch.object(Q, "looks_hold", fails):
            self.assertEqual(repository.run("structure_audit"),
                             (1, "structure_audit: exit code 1\n"))
        failure = repository.json(f"{LOGS}structure_audit.failure.json")
        self.assertEqual((failure["error"], failure["count"]), ("KeyError", 1))
        self.assertRegex(failure["places"][0], r"\At16a_q1_audit\.py:[1-9]\d*\Z")
        self.assertNotIn(MARK.encode(), b"".join(repository.files().values()))
        self.assertFalse((repository.root / f"{LOGS}structure_audit.completion.json").exists())

    def test_an_input_that_cannot_be_decoded_by_the_registered_command(self) -> None:
        def cut(data: Dict[str, bytes]) -> None:
            data["deployments"] = data["deployments"][:-20]
        encode = encoded
        with mock.patch(f"{__name__}.encoded", lambda *x: (lambda d: cut(d) or d)(encode(*x))):
            repository = self.small()
        done = repository.command("python -B tests/t16a_q1_audit.py structure_audit")
        self.assertEqual((done.returncode, done.stdout, done.stderr),
                         (1, "structure_audit: exit code 1\n", ""))
        failure = repository.json(f"{LOGS}structure_audit.failure.json")
        self.assertEqual(failure["error"], "EOFError")
        self.assertRegex(failure["places"][0], r"\At16a_q1_audit\.py:[1-9]\d*\Z")

    def test_the_run_record_stands_from_the_start(self) -> None:
        repository = self.small()
        found = []

        def looked(*_: Any) -> None:
            found.append(repository.json(f"{LOGS}structure_audit.run.json"))
            raise Q.Stop("6", [0])
        with mock.patch.object(Q, "make", looked):
            repository.run("structure_audit")
        self.assertEqual((found[0]["end"], found[0]["exit_code"], found[0]["inputs"]),
                         (None, None, []))

    def test_a_structure_that_is_not_reproduced(self) -> None:
        repository = self.small()
        self.through(repository, *PASSES[:3])
        path = RESULTS + "structure_audit.json"
        value = repository.json(path)
        value["body"]["rows"][1]["changes"][0][0] += 1
        repository.put(path, Q.render(value))
        repository.commit()
        with mock.patch.object(Q, "outcome", side_effect=AssertionError("a flag was used")):
            self.stopped(repository, "outcome_audit", "structure_first", [path])

    def test_a_regeneration_that_differs_is_kept(self) -> None:
        repository = self.small()
        self.through(repository, *PASSES[:4])
        path = RESULTS + "q1_audit.json"
        good, value = (repository.root / path).read_bytes(), repository.json(path)
        value["body"]["rows"][0]["cell"] = "b"
        repository.put(path, Q.render(value))
        repository.refit("outcome_audit")
        repository.commit()
        name = "outcome_audit_regeneration_1"
        self.stopped(repository, name, "regeneration", [path])
        self.assertEqual((repository.root / f"{LOGS}{name}.differs.json").read_bytes(), good)
        self.assertEqual(repository.json(f"{LOGS}{name}.run.json")["regenerated"], {
            "path": path, "size": len(good), "sha256": sha(good), "equal": False})

    def test_a_program_that_changed_regenerates_nothing(self) -> None:
        repository = self.small()
        self.through(repository, "structure_audit")
        program = repository.root / "tests" / PROGRAM.name
        program.write_bytes(program.read_bytes() + b"# later\n")
        repository.commit()
        self.stopped(repository, "structure_audit_regeneration_1", "identity",
                     [RESULTS + "structure_audit.json"])

    def test_a_commit_that_git_does_not_have(self) -> None:
        repository = self.small()
        self.through(repository, "structure_audit")
        path = RESULTS + "structure_audit.json"
        for number, commit in ((1, "0" * 40),):
            value = repository.json(path)
            value["header"]["commit"] = commit
            repository.put(path, Q.render(value))
            repository.refit("structure_audit")
            repository.commit()
            self.stopped(repository, f"structure_audit_regeneration_{number}", "identity", [path])

    def test_a_stop_of_the_outcome(self) -> None:
        p, files = hand()
        p["published_counts"]["counts"]["ever recovered"][1] += 1
        repository = Repository(self.folder, p, files)
        self.through(repository, *PASSES[:3])
        self.stopped(repository, "outcome_audit", "12", [f"ever recovered, {ARMS[1]}"])


if __name__ == "__main__":
    unittest.main()
