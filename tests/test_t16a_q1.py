"""`tests/t16a_q1.py`, the primary program of T16A-Q1: what it says of hand-written histories whose
answers stand here, worked out by hand; what it refuses; what it asks of a file; and its registered
commands, in Git repositories made outside this one. No stored result is opened but the protocol."""
from __future__ import annotations

import ast
import contextlib
import copy
import gzip
import hashlib
import io
import json
import os
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from unittest import mock

from tests import t16a_q1 as Q

Json = Dict[str, Any]
Look = Tuple[int, str, bool]
Change = Callable[["World"], None]

ROOT = Path(__file__).resolve().parent.parent
TEXT = (ROOT / Q.PROTOCOL).read_bytes()
PROTOCOL: Json = json.loads(TEXT)
ARMS: List[str] = PROTOCOL["population"]["arms"]
SCHEDULE: List[int] = PROTOCOL["looks"]["scheduled_ends"]
GRID: List[int] = PROTOCOL["looks"]["grid"]
PASSES: Dict[str, Json] = {x["pass"]: x for x in PROTOCOL["passes"]}
PATHS = {x["key"]: x["path"] for x in PROTOCOL["inputs"]["files"]}
LOGS = PROTOCOL["records"]["folder"]
MATRIX = {x["step"]: x for x in PROTOCOL["access"]["matrix"] if x["reader"] == "primary"}
MINE = [x for x in PASSES if PASSES[x]["program"] == PROTOCOL["programs"]["primary"]]
#: It stands in every field that the primary may not read, and in no output.
MARK = "MARKER-not-to-be-read"
SECOND = "0" * 64



def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ── constructed inputs ────────────────────────────────────────────────────────────────────────

def looks_of(history: str) -> List[Look]:
    """Of each look its end, its kind (`.` no change, `c` one step, `m` three steps, `f` failed, `d`
    failed after it had decided a change) and the flag after it: "10c1 20.1"."""
    return [(int(x[:-2]), x[-2], x[-1] == "1") for x in history.split()]


def changes_of(looks: Sequence[Look]) -> Tuple[int, List[List[int]]]:
    """n and the list of changes."""
    n, changes = 1, []
    for position, (end, kind, _) in enumerate(looks):
        n += kind not in "fd"
        if kind in "cm":
            changes.append([n, position, end])
    return n, changes


def d1_row(unit: int, arm: str, start: str, looks: Sequence[Look]) -> Json:
    flags = [flag for _, _, flag in looks]
    ups = [end for (end, _, now), was in zip(looks, [False, *flags]) if now and not was]
    downs = [end for (end, _, now), was in zip(looks, [False, *flags]) if was and not now]
    return {
        "unit": unit, "arm": arm, "start": start, "stratum": "E", "stream": MARK, "k": MARK,
        "look_ends": [end for end, _, _ in looks], "recovered_at_look": flags,
        "i": ups[0] if ups else "n/a", "at_risk": MARK, "losses": len(downs),
        "returns": ups[1:], MARK: MARK, "status_at_the_horizon": (
            "never recovered" if not ups else "recovered and never lost" if not downs
            else "recovered after a return" if flags[-1] else "lost and not returned")}


def event(kind: str, look: Any) -> Json:
    return {"kind": kind, "look": look, **dict.fromkeys((
        "operations", "details", "category", "status", "refers", "head", "entry", "number",
        "boundary", MARK), MARK)}


def deployment_rows(unit: int, arm: str, looks: Sequence[Look]) -> Iterator[Json]:
    def row(sequence: int, document: int, bodies: List[Any]) -> Json:
        return {"unit": unit, "arm": arm, "receipt": {"sequence": sequence, "head": MARK},
                "record": {"document": sha(f"{unit} {arm} {document}".encode()),
                           "values": MARK, "lineage": MARK, "status": MARK},
                "bodies": bodies, MARK: MARK}

    yield row(1, 0, [])
    n = document = 1
    for position, (_, kind, _) in enumerate(looks):
        if kind in "fd":
            continue
        steps = {"c": 1, "m": 3}.get(kind, 0)
        n, document = n + 1, document + (steps > 0)
        yield row(n, document, [*(event(x, position) for _ in range(steps)
                                  for x in ("change", "status")), sha(f"look {n}".encode())])


def unit_arms_row(unit: int, arm: str, looks: Sequence[Look]) -> Json:
    made, n = [], 1
    for end, kind, _ in looks:
        n += kind not in "fd"
        made.append({"end": end, "failed": MARK if kind in "fd" else None, "sequence": n,
                     "decided": MARK if kind == "d" else None, "status": MARK, "stage": MARK})
    return {"unit": unit, "arm": arm, "looks": made, "evidence": MARK, "tally": MARK}


def t16_of(rows: Sequence[Json], arms: Iterable[str]) -> List[Json]:
    made = []
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm and r["stratum"] == "E"]
        names: List[Tuple[str, str, Any]] = [(name, "status_at_the_horizon", name) for name in (
            "never recovered", "recovered and never lost", "recovered after a return",
            "lost and not returned")]
        names += [(f"losses: {n}", "losses", n) for n in sorted({r["losses"] for r in mine})]
        names += [(f"returns: {n}", "returns", n)
                  for n in sorted({len(r["returns"]) for r in mine})]
        for name, member, value in names:
            holds = [r for r in mine if value == (
                len(r[member]) if member == "returns" else r[member])]
            risk = sum(r["status_at_the_horizon"] != "never recovered" for r in mine)
            at_risk = sum(r["status_at_the_horizon"] != "never recovered" for r in holds)
            made += [{"arm": arm, "row": name, "column": "units", "over": "units of the arm",
                      "value": len(holds), "denominator": len(mine), MARK: MARK},
                     {"arm": arm, "row": name, "column": "units", "over": "at-risk units",
                      "value": at_risk, "denominator": min(risk, len(mine) - 1), MARK: MARK}]
    return made


PUBLISHED: Dict[str, Callable[[Json], bool]] = {
    "first recovery at 10 episodes": lambda r: r["i"] == 10,
    "ever recovered": lambda r: r["i"] != "n/a",
    "units with a first loss": lambda r: r["losses"] > 0,
    "recovered at the horizon": lambda r: r["recovered_at_look"][-1],
    **{name: lambda r, name=name: r["status_at_the_horizon"] == name for name in (  # type: ignore
        "recovered and never lost", "recovered after a return", "lost and not returned",
        "never recovered")}}


class World:
    """The three inputs of a population, and a protocol made for them."""

    def __init__(self, histories: Dict[Tuple[int, str], Tuple[str, List[Look]]],
                 published: Optional[Dict[str, List[int]]] = None, **population: int) -> None:
        self.p = copy.deepcopy(PROTOCOL)
        self.p["population"].update(population)
        self.p["records"]["rehearsal"]["required"] = False
        self.rows = [d1_row(unit, arm, start, looks)
                     for (unit, arm), (start, looks) in histories.items()]
        self.cells = t16_of(self.rows, ARMS)
        self.p["published_counts"]["counts"] = published or {
            name: [sum(map(holds, (r for r in self.rows if r["arm"] == arm))) for arm in ARMS]
            for name, holds in PUBLISHED.items()}
        self.deployments = [row for (unit, arm), (_, looks) in histories.items()
                            for row in deployment_rows(unit, arm, looks)]
        self.unit_arms = [unit_arms_row(unit, arm, looks)
                          for (unit, arm), (_, looks) in histories.items()]
        # rows outside Q: another stratum under an arm of Q, and an arm that is not in Q
        outside = {x: MARK for x in ("start", "look_ends", "recovered_at_look", "i", "returns")}
        self.rows[1:1] = [{"unit": MARK, "arm": "S0", "stratum": "W", **outside},
                          {"unit": MARK, "arm": "S1", "stratum": MARK, **outside}]
        self.cells.insert(3, {"arm": "S1", "row": MARK, "column": MARK, "over": MARK,
                              "value": MARK, "denominator": MARK})
        self.deployments += [{"unit": unit, "arm": arm, "receipt": MARK, "record": MARK,
                              "bodies": MARK} for unit, arm in ((90001, "S0"), (1, "S1"))]
        self.unit_arms.append({"unit": 90001, "arm": "S0", "looks": MARK})
        random.Random(5).shuffle(self.deployments)
        self.header: Json = {"schema_version": "constructed", "protocol_sha256": SECOND,
                             "commit": "c" * 40, "tools": {"python": "3.12.3"}}
        self.entries: Optional[List[Json]] = None

    def copy(self) -> "World":
        """One that `edit` can change without changing this one."""
        made = copy.copy(self)
        made.p, made.header = copy.deepcopy(self.p), copy.deepcopy(self.header)
        for name in ("rows", "cells", "deployments", "unit_arms"):
            setattr(made, name, list(getattr(self, name)))
        return made

    def d1(self, unit: int, arm: str = "S0") -> Json:
        return self._edit(self.rows, lambda r: (r["unit"], r["arm"]) == (unit, arm))

    def deployment(self, unit: int, sequence: int, arm: str = "S0") -> Json:
        return self._edit(self.deployments, lambda r: (r["unit"], r["arm"]) == (unit, arm)
                          and r["receipt"]["sequence"] == sequence)

    def looks(self, unit: int, arm: str = "S0") -> List[Json]:
        row = self._edit(self.unit_arms, lambda r: (r["unit"], r["arm"]) == (unit, arm))
        found: List[Json] = row["looks"]
        return found

    def cell(self, row: str, arm: str = "S0", over: str = "units of the arm") -> Json:
        return self._edit(self.cells, lambda c: (c["arm"], c["row"], c["over"]) == (arm, row, over))

    @staticmethod
    def _edit(rows: List[Json], holds: Callable[[Json], bool]) -> Json:
        k = next(k for k, r in enumerate(rows) if holds(r))
        rows[k] = copy.deepcopy(rows[k])
        return rows[k]

    def data(self) -> Dict[str, bytes]:
        made = {"unit_arms": self._lines(self.unit_arms), "deployments": self._lines(
            self.deployments)}
        entry = {"path": PATHS["unit_arms"], "sha256": sha(made["unit_arms"])}
        inputs = self.entries if self.entries is not None else [
            {"path": "docs/thesis/results/t15/final/metrics.jsonl.gz", "sha256": SECOND}, entry]
        made["d1"] = json.dumps({
            "header": {"inputs": inputs, **self.header, MARK: MARK},
            "body": {"rows": {"unit-arm": self.rows, "arm": MARK}, "coverage": MARK,
                     "tables": {"T1.5": MARK, "T1.6": self.cells}, "checks": MARK}}).encode()
        return made

    @staticmethod
    def _lines(rows: Sequence[Any]) -> bytes:
        text = b"".join(r if isinstance(r, bytes) else json.dumps(r).encode() + b"\n" for r in rows)
        return gzip.compress(text, 1, mtime=0)


def files_of(data: Dict[str, bytes]) -> List[Json]:
    return [{"key": key, "path": PATHS[key], "blob": Q.blob(data[key]), "size": len(data[key]),
             "sha256": sha(data[key])} for key in PATHS]


def structured(w: World) -> Tuple[Json, List[Q.Row], Dict[str, bytes]]:
    data = w.data()
    body, rows = Q.structure(w.p, files_of(data), {k: data[k] for k in ("d1", "deployments")})
    return body, rows, data


def resulting(w: World) -> Json:
    body, rows, data = structured(w)
    return Q.outcome(w.p, data["d1"], body, rows)


#: unit: (its name in `offline_cases.histories`, the history, n, the changes, the cell, whether it
#: is in x, whether the first change is the last look). Worked out by hand.
REST = "80.1 160.1 320.1 640.1"
ZERO = "80.0 160.0 320.0 640.0"
HANDS: Dict[int, Tuple[str, str, int, List[List[int]], str, bool, bool]] = {
    1: ("H1, H10", f"10.0 20.0 40.0 {ZERO}", 8, [], "z", False, False),
    2: ("H1", f"10c1 20.1 40.1 {REST}", 8, [[2, 0, 10]], "a", False, False),
    3: ("H1", f"10c1 20.1 40c0 {ZERO}", 8, [[2, 0, 10], [4, 2, 40]], "l", False, False),
    4: ("H1", f"10c0 20.0 40c1 {REST}", 8, [[2, 0, 10], [4, 2, 40]], "g", True, False),
    5: ("H1", f"10c0 20.0 40.0 {ZERO}", 8, [[2, 0, 10]], "b", False, False),
    6: ("H2", "10c1 20.1 40c0 80c1 160.1 320c0 640.0", 8,
        [[2, 0, 10], [4, 2, 40], [5, 3, 80], [7, 5, 320]], "l", False, False),
    7: ("returned", f"10c1 20c0 40c1 {REST}", 8,
        [[2, 0, 10], [3, 1, 20], [4, 2, 40]], "a", False, False),
    8: ("H3", f"10f0 20c1 40.1 {REST}", 7, [[2, 1, 20]], "a", False, False),
    9: ("H4", "10.0 20f0 40c0 80.0 160c1 320.1 640.1", 7, [[3, 2, 40], [5, 4, 160]],
        "g", True, False),
    10: ("H5", "10d0 20c0 40d0 80c1 160c0 320.0 640.0", 6,
         [[2, 1, 20], [3, 3, 80], [4, 4, 160]], "b", True, False),
    11: ("H6", "10.0 20.0 30c1 40.1 60.1 80.1 160.1 320.1 640.1", 10, [[4, 2, 30]],
         "a", False, False),
    12: ("H7", f"10.0 20.0 40c1 {REST}", 8, [[4, 2, 40]], "a", False, False),
    13: ("H8", f"10m1 20.1 40.1 {REST}", 8, [[2, 0, 10]], "a", False, False),
    14: ("H9", "10.0 20.0 40.0 80.0 160.0 320.0 640c1", 8, [[8, 6, 640]], "a", False, True),
    15: ("H9", "10.0 20.0 40.0 80.0 160.0 320.0 640c0", 8, [[8, 6, 640]], "b", False, True)}
#: The unit whose history each unit has in the other arms. S0-100: unit 1 as unit 4.
AS = {"S0": {}, "S0-100": {1: 4}, "S0-1000": dict.fromkeys(HANDS, 2),
      "S0-10000": dict.fromkeys(HANDS, 1)}
STARTS = ["s-c", "s-a", "s-b"]
#: By hand, in the order of the arms.
COUNTS = {
    "first recovery at 10 episodes": [5, 5, 15, 0], "ever recovered": [12, 13, 15, 0],
    "units with a first loss": [4, 4, 0, 0], "recovered at the horizon": [9, 10, 15, 0],
    "recovered and never lost": [8, 9, 15, 0], "recovered after a return": [1, 1, 0, 0],
    "lost and not returned": [3, 3, 0, 0], "never recovered": [3, 2, 0, 15]}


def hand_world() -> World:
    """The fifteen units under each arm, written in no order of theirs."""
    return World({(unit, arm): (STARTS[unit % 3], looks_of(HANDS[AS[arm].get(unit, unit)][1]))
                  for unit in sorted(HANDS, key=lambda u: -u * 7 % 16) for arm in reversed(ARMS)},
                 COUNTS, units_per_arm=15, starts=3, unit_arms=60)


# ── what a reducer asks ───────────────────────────────────────────────────────────────────────

Asked = Set[str]


class Asks(dict):  # type: ignore[type-arg]
    """An object that notes each key asked of it."""

    def __init__(self, value: Json, path: str, asked: Asked, rows: "Recorder") -> None:
        super().__init__(value)
        self.path, self.asked, self.rows = path, asked, rows

    def _at(self, key: Any) -> str:
        at = f"{self.path}.{key}" if self.path else str(key)
        self.asked.add(at)
        return at

    def __contains__(self, key: object) -> bool:
        self._at(key)
        return super().__contains__(key)

    def __getitem__(self, key: Any) -> Any:
        return self.rows.wrap(super().__getitem__(key), self._at(key), self.asked)

    def get(self, key: Any, default: Any = None) -> Any:
        return self[key] if key in self else default

    def _whole(self, *_: Any) -> Any:
        raise AssertionError(f"the keys or values of {self.path or 'a row'} were gone over")

    __iter__ = keys = values = items = __len__ = copy = __eq__ = _whole  # type: ignore[assignment]
    __hash__ = None  # type: ignore[assignment]


class ListAsks(list):  # type: ignore[type-arg]
    def __init__(self, value: List[Any], path: str, asked: Asked, rows: "Recorder") -> None:
        super().__init__(value)
        self.path, self.asked, self.rows = path, asked, rows

    def __len__(self) -> int:
        self.asked.add(f"{self.path}#length")
        return super().__len__()

    def __getitem__(self, k: Any) -> Any:
        return self._element(super().__getitem__(k), k)

    def _element(self, x: Any, k: int) -> Any:
        self.asked.add(f"{self.path}[*]")
        return self.rows.element(x, self.path, self.asked, k in (-1, super().__len__() - 1))

    def __iter__(self) -> Iterator[Any]:
        for k, x in enumerate(super().__iter__()):
            yield self._element(x, k)
        self.asked.add(f"{self.path}#length")


class Flag:
    """A boolean that notes whether its type alone, or its value, was asked."""

    def __init__(self, value: bool, path: str, asked: Asked) -> None:
        self._value, self._path, self._asked = value, path, asked

    @property  # type: ignore[misc]
    def __class__(self) -> Any:  # type: ignore[override]
        self._asked.add(f"{self._path}#type")
        return bool

    def __bool__(self) -> bool:
        self._asked.add(f"{self._path}#value")
        return self._value

    def __eq__(self, other: object) -> bool:
        return bool(self) == other

    def __hash__(self) -> int:
        return hash(bool(self))


class Text(str):
    """A text of a body list. Only `is_digest` may look at it, and only at the last element."""

    last: bool

    def _value(self, *_: Any) -> Any:
        raise AssertionError("the text of a body list was read")

    __eq__ = __len__ = __iter__ = __getitem__ = __contains__ = _value  # type: ignore[assignment]
    __str__ = __repr__ = __format__ = encode = startswith = _value  # type: ignore[assignment]
    __hash__ = _value  # type: ignore[assignment]


class Recorder:
    """Stands for `decoded`, and holds what was asked of every row: (file, kind of row, asked)."""

    def __init__(self, decoded: Callable[[bytes], Json], in_q: Callable[[Any, Any], bool]) -> None:
        self.decoded, self.in_q = decoded, in_q
        self.scopes: List[Tuple[str, str, Asked]] = []

    def __call__(self, data: bytes) -> Any:
        value = self.decoded(data)
        whole = "body" in value or "header" in value
        return self._scope("d1" if whole else "deployments", "file" if whole else (
            "row of Q" if self.in_q(value.get("unit"), value.get("arm")) else "every row"), value)

    def _scope(self, file: str, kind: str, value: Json) -> Any:
        asked: Asked = set()
        self.scopes.append((file, kind, asked))
        return Asks(value, "", asked, self)

    def wrap(self, value: Any, path: str, asked: Asked) -> Any:
        if path.startswith("header."):
            return value                        # its value may be used, whole
        if type(value) is dict:
            return Asks(value, path, asked, self)
        return ListAsks(value, path, asked, self) if type(value) is list else value

    def element(self, x: Any, path: str, asked: Asked, last: bool) -> Any:
        if path == "body.rows.unit-arm" and isinstance(x, dict):
            mine = x.get("arm") in ARMS
            return self._scope("d1", "every row" if not mine else "row of Q"
                               if x.get("stratum") == "E" else "stratum", x)
        if path == "body.tables.T1.6" and isinstance(x, dict):
            return self._scope("T1.6", "cell of one of the four arms" if x.get("arm") in ARMS
                               else "every cell", x)
        if path == "bodies":
            if isinstance(x, str):
                text = Text(x)
                text.last = last
                return text
            return Asks(x, "bodies[object]", asked, self) if isinstance(x, dict) else x
        if path == "recovered_at_look" and isinstance(x, bool):
            return Flag(x, f"{path}[*]", asked)
        return self.wrap(x, f"{path}[*]", asked)

    def is_digest(self, text: Text) -> bool:
        if not text.last:
            raise AssertionError("the form of a text that is not the last element was asked")
        self.scopes[-1][2].add("bodies[last, a text]#form")
        return Q.DIGEST.fullmatch(str.__str__(text)) is not None


def listed(step: str) -> Dict[Tuple[str, str], List[str]]:
    """The fields of the matrix for the primary at a step, by file and kind of row."""
    d1, deployments = MATRIX[step]["d1"], MATRIX[step]["deployments"]
    made = {("d1", "file"): [f"header.{x}" for x in d1["header"]],
            ("d1", "every row"): d1["every row"], ("d1", "stratum"): ["stratum#value"],
            ("d1", "row of Q"): d1["row of Q"],
            ("deployments", "every row"): deployments["every row"],
            ("deployments", "row of Q"): deployments["row of Q"]}
    if "T1.6" in d1:
        made.update({("T1.6", kind): fields for kind, fields in d1["T1.6"].items()})
    return made


def allowed(step: str, file: str, kind: str) -> Asked:
    fields = listed(step)
    some = list(fields[file, kind])
    if kind in ("row of Q", "stratum"):
        some += fields[file, "every row"]
    if file == "T1.6":
        some += fields[file, "every cell"]
    made: Asked = set()
    if kind == "file":      # the way to the rows, and to the cells
        made = {"header", "body", "body.rows", "body.rows.unit-arm", "body.rows.unit-arm[*]",
                "body.rows.unit-arm#length"}
        if "T1.6" in MATRIX[step]["d1"]:
            made |= {"body.tables", "body.tables.T1.6", "body.tables.T1.6[*]",
                     "body.tables.T1.6#length"}
    for name in some:
        made.add(name)
        path, how = name.split("#")
        base = path.split("[")[0]
        made |= {".".join(base.split(".")[:k + 1]) for k in range(base.count(".") + 1)}
        if "[" in path:
            made |= {f"{base}[*]"} | ({path} if how == "value" else set())
    return made


class Case(unittest.TestCase):
    """Every decoded value of a case is given to the program inside a recorder, and every case ends
    with the comparison of what was asked and what the matrix lists."""

    def setUp(self) -> None:
        self.seen: List[Tuple[str, str, str, Asked]] = []
        self.keys: Set[Tuple[Any, Any]] = set()
        real = Q.decoded
        self.recorder = Recorder(real, lambda unit, arm: (unit, arm) in self.keys)
        for name, stands in (("decoded", self.recorder), ("is_digest", self.recorder.is_digest)):
            patch = mock.patch.object(Q, name, stands)
            patch.start()
            self.addCleanup(patch.stop)

    def asked(self, step: str) -> None:
        for file, kind, asked in self.recorder.scopes:
            self.assertLessEqual(asked, allowed(step, file, kind), f"{step}, {file}, {kind}")
            self.seen.append((step, file, kind, asked))
        self.recorder.scopes.clear()

    def structure(self, w: World) -> Tuple[Json, List[Q.Row], Dict[str, bytes]]:
        self.keys = {(r.get("unit"), r.get("arm")) for r in w.rows if isinstance(r, dict)
                     and r.get("arm") in ARMS and r.get("stratum") == "E"}
        try:
            made = structured(w)
        finally:
            self.asked("S5")
        self.assertNotIn(MARK, json.dumps(made[0]))
        return made

    def outcome(self, w: World) -> Json:
        body, rows, data = self.structure(w)
        try:
            made = Q.outcome(w.p, data["d1"], body, rows)
        finally:
            self.asked("S6")
        self.assertNotIn(MARK, json.dumps(made))
        return made

    def refused(self, w: World, rule: str, *places: str, outcome: bool = False,
                count: int = 1) -> None:
        """The case stops at `rule`; `places`: all of them, or none to count them alone."""
        if outcome:
            self.structure(w)
        with self.assertRaises(Q.Stop) as caught:
            (self.outcome if outcome else self.structure)(w)
        self.assertEqual(caught.exception.rule, rule)
        self.assertEqual(len(caught.exception.places), len(places) or count)
        if places:
            self.assertEqual(caught.exception.places, list(places))
        self.assertNotIn(MARK, str(caught.exception.places))


def cell(row: Json, column: str, value: int, denominator: int) -> Json:
    return {"row": row, "column": column, "value": value, "denominator": denominator,
            "population": "not empty" if denominator else "empty"}


class TheProgram(unittest.TestCase):
    def test_the_committed_protocol_is_the_one_these_tests_were_written_for(self) -> None:
        self.assertEqual(
            sha(TEXT), "fc1a11a84436f1c939d89602694f938cfe6239a6c8c8ceb65f3fd7f1d4d684d5")

    def test_it_imports_the_standard_library_alone(self) -> None:
        found = set()
        for node in ast.walk(ast.parse(Path(Q.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {x.name.split(".")[0] for x in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                found.add(str(node.module).split(".")[0])
        self.assertLessEqual(found, set(sys.stdlib_module_names) | {"__future__"})
        self.assertNotIn("importlib", found)


class HandWrittenHistories(Case):
    def setUp(self) -> None:
        super().setUp()
        self.w = hand_world()

    def test_the_structure(self) -> None:
        body, _, data = self.structure(self.w)
        self.assertEqual(body["rows"], [
            {"unit": unit, "arm": arm, "n": HANDS[as_][2], "changes": HANDS[as_][3]}
            for arm in ARMS for unit in sorted(HANDS) for as_ in [AS[arm].get(unit, unit)]])
        # S0: eleven of n 8 or so, by hand 8 * 11 + 7 + 7 + 6 + 10; S0-100 the same; then 15 * 8
        self.assertEqual(body["totals"], {
            "keys": 60, "deployments": 118 + 118 + 120 + 120, "changes": 24 + 26 + 15})
        self.assertEqual(body["routing"], {
            "d1": {"read": 62, "selected": 60, "passed_over": 2},
            "deployments": {"read": 478, "selected": 476, "passed_over": 2}})
        self.assertEqual(body["violations"], dict.fromkeys(
            ("form", "identity", "1", "2", "3", "4", "5"), 0))
        self.assertEqual((body["program"], set(body)), ("primary", {
            "program", "d1_header", "routing", "totals", "violations", "rows"}))
        header = json.loads(data["d1"])["header"]
        del header[MARK]
        self.assertEqual(body["d1_header"], header)

    def test_the_rows_of_the_result(self) -> None:
        rows = []
        for arm in ARMS:
            for unit in sorted(HANDS):
                _, _, n, changes, cell_, in_x, last = HANDS[AS[arm].get(unit, unit)]
                first = changes[0] if changes else [None] * 3
                rows.append({
                    "unit": unit, "arm": arm, "start": STARTS[unit % 3], "n": n,
                    "sequence": first[0], "position": first[1], "end": first[2], "cell": cell_,
                    "in_x": in_x, "first_change_is_last_look": last})
        made = self.outcome(self.w)
        self.assertEqual(made["rows"], rows)
        self.assertEqual(made["program"], "primary")
        self.assertEqual(made["input_note"], PROTOCOL["results"]["privileged_input"])
        self.assertEqual(set(made), {"program", "input_note", "rows", "tables", "t16", "sentences"})

    def test_the_tables_of_the_arms(self) -> None:
        made = self.outcome(self.w)["tables"]
        columns = ("z", "a", "l", "g", "b", "a + l", "a + g", "g - l", "x", "x in b",
                   "first change at the last look, in a", "first change at the last look, in b")
        self.assertEqual(made["TQ1"], [
            cell({"arm": arm}, column, value, over)
            for arm, values, overs in zip(ARMS, (
                (1, 7, 2, 2, 3, 9, 9, 0, 3, 1, 1, 1), (0, 7, 2, 3, 3, 9, 10, 1, 4, 1, 1, 1),
                (0, 15, 0, 0, 0, 15, 15, 0, 0, 0, 0, 0), (15, *[0] * 11)), (
                (5, 3, 7, 3), (6, 3, 7, 3), (0, 0, 15, 0), (0, 0, 0, 0)))
            for column, value, over in zip(columns, values, (*[15] * 8, *overs), strict=True)])
        self.assertEqual(made["TQ4"], [
            cell({"arm": arm}, column, value, over) for arm, values, over in zip(
                ARMS, ((1, 2), (1, 2), (0, 0), (0, 0)), (3, 3, 0, 0))
            for column, value in zip(("with a return", "without a return"), values)])

    def test_the_table_of_the_ends(self) -> None:
        #: end: (units, a + l, g + b) of S0
        ends = {10: (7, 5, 2), 20: (2, 1, 1), 30: (1, 1, 0), 40: (2, 1, 1), 640: (2, 1, 1)}
        by_arm = {"S0": ends, "S0-100": {**ends, 10: (8, 5, 3)}, "S0-1000": {10: (15, 15, 0)},
                  "S0-10000": {}}
        self.assertEqual(self.outcome(self.w)["tables"]["TQ2"], [
            cell({"arm": arm, "end": end}, column, value, over)
            for arm, changed in zip(ARMS, (14, 15, 15, 0)) for end in GRID
            for some in [by_arm[arm].get(end, (0, 0, 0))]
            for column, value, over in zip(("units", "a + l", "g + b"), some,
                                           (changed, some[0], some[0]))])

    def test_the_table_of_the_starts(self) -> None:
        #: units 1, 4, 7, 10, 13; 2, 5, 8, 11, 14; 3, 6, 9, 12, 15: z, a, l, g, b
        s0 = {"s-a": (1, 2, 0, 1, 1), "s-b": (0, 4, 0, 0, 1), "s-c": (0, 1, 2, 1, 1)}
        by_arm = {"S0": s0, "S0-100": {**s0, "s-a": (0, 2, 0, 2, 1)},
                  "S0-1000": dict.fromkeys(s0, (0, 5, 0, 0, 0)),
                  "S0-10000": dict.fromkeys(s0, (5, 0, 0, 0, 0))}
        self.assertEqual(self.outcome(self.w)["tables"]["TQ3"], [
            cell({"arm": arm, "start": start}, column, value, over)
            for arm in ARMS for start in ("s-a", "s-b", "s-c")
            for column, value, over in zip(("units", "z", "a", "l", "g", "b"),
                                           (5, *by_arm[arm][start]), (15, 5, 5, 5, 5, 5))])

    def test_the_table_of_the_checks(self) -> None:
        made = self.outcome(self.w)["tables"]["TQ5"]
        checks = PROTOCOL["results"]["tables"]["TQ5"]["checks"]
        #: E, H, a + l + x, g - l, and the units lost at the horizon with a return
        identities = {"S0": (15, 9, 12, 0, 0, 0, 15, 1), "S0-100": (15, 10, 13, 1, 0, 0, 15, 1),
                      "S0-1000": (15, 15, 15, 0, 0, 0, 15, 0),
                      "S0-10000": (15, 0, 0, 0, 0, 0, 15, 0)}
        values = [value for k, arm in enumerate(ARMS) for value in (
            0, 0, 0, 0, 0, *(some[k] for some in COUNTS.values()), *identities[arm])]
        self.assertEqual(made, [
            {"row": {"arm": arm, "rule": rule, "check": name}, "computed": value,
             "reference": value, "kind": kind, "equal": True,
             "place": PROTOCOL["published_counts"]["place"] if kind == "published" else None}
            for (arm, (rule, name, _, kind)), value in zip(
                ((arm, x) for arm in ARMS for x in checks), values, strict=True)])

    def test_the_cells_of_t16_and_the_sentences(self) -> None:
        made = self.outcome(self.w)
        returned = Q.RETURNED
        rows = {"S0": [(returned, 1), ("returns: 0", 13), ("returns: 1", 2)],
                "S0-1000": [(returned, 0), ("returns: 0", 15)]}
        rows.update({"S0-100": rows["S0"], "S0-10000": rows["S0-1000"]})
        self.assertEqual(made["t16"], [
            {"arm": arm, "row": row, "over": "units of the arm", "value": value, "denominator": 15}
            for arm in ARMS for row, value in rows[arm]])
        self.assertEqual(made["sentences"][1], (
            "In the stored units of T15 final, stratum E, arm S0-100, 9 of 740 had a "
            "family-equivalent structure after their first adopted change and 10 at the horizon. "
            "2 of the first group were not family-equivalent at the horizon. 3 units were not "
            "family-equivalent after their first adopted change and were at the horizon. 0 made "
            "no change."))
        self.assertEqual(len(made["sentences"]), 4)

    def test_returns_are_ordered_as_numbers(self) -> None:
        cells = [{"arm": "S0", "row": row, "column": "units", "over": None, "value": value,
                  "denominator": 740} for row, value in (
            ("returns: 10", 1), ("returns: 2", 2), ("returns: 0", 737), (Q.RETURNED, 3))]
        checks, used = Q.rule_14(740, {"lost with a return": 0}, cells)
        self.assertEqual([c["row"] for c in used],
                         [Q.RETURNED, "returns: 0", "returns: 2", "returns: 10"])
        self.assertTrue(all(a == b for a, b in checks.values()))

    def test_a_deployment_outside_q_changes_no_selected_row(self) -> None:
        body, _, _ = self.structure(self.w)
        self.w.deployments.insert(7, {"unit": 777, "arm": "S0-100", "bodies": MARK})
        more, _, _ = self.structure(self.w)
        self.assertEqual(more["routing"]["deployments"],
                         {"read": 479, "selected": 476, "passed_over": 3})
        del body["routing"], more["routing"]
        self.assertEqual(body, more)


class WhatIsAsked(Case):
    def test_every_listed_field_is_asked(self) -> None:
        self.outcome(hand_world())
        for step in MATRIX:
            for (file, kind), fields in listed(step).items():
                asked: Asked = set().union(*(
                    a for s, f, k, a in self.seen if (s, f) == (step, file)
                    and (k == kind or kind in ("every row", "every cell", "stratum"))))
                if step == "S6":    # the pass derives its structure first, by the code of S5
                    asked |= set().union(*(a for s, f, k, a in self.seen if f == file
                                           and s == "S5" and k == kind))
                for name in fields:
                    path, how = name.split("#")
                    flag = path == "recovered_at_look[*]"
                    self.assertTrue(name in asked or not flag and how in ("value", "type")
                                    and path in asked, f"{step}, {file}, {kind}: {name}")

    def test_the_structure_asks_no_flag_for_its_value(self) -> None:
        self.structure(hand_world())
        for _, _, _, asked in self.seen:
            self.assertFalse({x for x in asked if x.endswith("[*]#value")})
            self.assertFalse(asked & {"i", "returns", "status_at_the_horizon", "body.tables"})

    def test_the_recorder_notes_a_field_outside_the_list(self) -> None:
        for reads in (lambda raw: raw["record"], lambda raw: "values" in raw,
                      lambda raw: raw["receipt"]["head"], lambda raw: raw["bodies"][0]["details"]):
            raw = self.recorder(json.dumps(
                next(deployment_rows(1, "S0", [(10, "c", True)])) | {
                    "bodies": [event("change", 0)]}).encode())
            self.recorder.scopes[-1] = ("deployments", "row of Q", self.recorder.scopes[-1][2])
            reads(raw)
            with self.assertRaises(AssertionError):
                self.asked("S5")
            self.recorder.scopes.clear()
        with self.assertRaises(AssertionError):
            list(self.recorder(b'{"unit": 1}'))

    def test_the_look_of_an_event_of_another_kind_is_not_asked(self) -> None:
        self.keys = {(1, "S0")}
        raw = self.recorder(json.dumps({"unit": 1, "arm": "S0", "receipt": {"sequence": 2},
                                        "bodies": [event("withdrawal", 3), "x"]}).encode())
        made = Q.reduce_deployment(raw, self.keys)
        assert made is not None
        self.assertEqual(made.bodies, [("other", None), ("other", None)])
        self.assertNotIn("bodies[object].look", self.recorder.scopes[-1][2])
        self.asked("S5")

    def test_a_reduced_value_holds_no_flag_and_no_digest(self) -> None:
        w = hand_world()
        raw = self.recorder(w.data()["d1"])
        for row in Q.reduce_d1(raw, ARMS, "E").rows:
            self.assertEqual(row.booleans, [True] * len(row.ends))

    def test_the_structure_is_the_same_with_the_flags_turned(self) -> None:
        w = hand_world()
        body, _, _ = self.structure(w)
        for k, row in enumerate(w.rows):
            if row.get("stratum") == "E":
                w.rows[k] = {**row, "recovered_at_look": [not x for x in row["recovered_at_look"]],
                             "i": MARK, "returns": {MARK: MARK}, "status_at_the_horizon": None}
        w.cells = [{MARK: MARK}]
        self.assertEqual(self.structure(w)[0], body)


class RefusalsOfTheStructure(Case):
    """Rules 1 to 5, each broken once in the small population, and the form. The index of S0's unit
    u in canonical order is u - 1."""

    def setUp(self) -> None:
        super().setUp()
        self.w = hand_world()

    def row(self, unit: int, arm: str = "S0") -> int:
        return next(k for k, r in enumerate(self.w.rows) if (r["unit"], r["arm"]) == (unit, arm))

    def at(self, unit: int, sequence: int) -> str:
        return next(f"deployments {k}" for k, r in enumerate(self.w.deployments)
                    if (r["unit"], r["arm"]) == (unit, "S0")
                    and r["receipt"]["sequence"] == sequence)

    def test_1_a_row_too_few(self) -> None:
        del self.w.rows[self.row(5)]
        first = min(self.row(5, arm) for arm in ARMS[1:])
        self.refused(self.w, "1", "rows, S0", f"a unit not under every arm, d1 {first}")

    def test_1_a_row_too_many(self) -> None:
        self.w.rows.append({**self.w.d1(5), "unit": 16})
        self.refused(self.w, "1", "rows, S0",
                     f"a unit not under every arm, d1 {len(self.w.rows) - 1}")

    def test_1_a_key_twice(self) -> None:
        self.w.rows.append(self.w.d1(5))
        del self.w.rows[self.row(6)]
        self.refused(self.w, "1", f"a key twice, d1 {len(self.w.rows) - 1}",
                     f"a unit not under every arm, d1 {min(self.row(6, a) for a in ARMS[1:])}")

    def test_1_a_unit_in_three_arms(self) -> None:
        self.w.d1(5)["unit"] = 16
        self.refused(self.w, "1", count=2)

    def test_1_two_starts_for_one_unit(self) -> None:
        last = max(ARMS, key=lambda arm: self.row(5, arm))
        self.w.d1(5, last)["start"] = "s-a"
        self.refused(self.w, "1", f"another start, d1 {self.row(5, last)}")

    def test_1_a_start_too_few(self) -> None:
        for k, r in enumerate(self.w.rows):
            if r["start"] == "s-a":
                self.w.rows[k] = {**r, "start": "s-b"}
        self.refused(self.w, "1", "starts")

    def test_2_the_ends_and_the_flags(self) -> None:
        ends = [*SCHEDULE]
        for name, member, value in (
                ("off the grid", "look_ends", [10, 20, 40, 80, 160, 320, 330, 640]),
                ("a scheduled end missing", "look_ends", [10, 20, 30, 80, 160, 320, 640]),
                ("not increasing", "look_ends", [10, 20, 80, 40, 160, 320, 640]),
                ("an end twice", "look_ends", [10, 20, 40, 40, 80, 160, 320, 640]),
                ("another last end", "look_ends", ends[:-1]),
                ("none", "look_ends", []),
                ("a boolean", "look_ends", [True, *ends]),
                ("a fraction", "look_ends", [10.0, *ends[1:]]),
                ("a text", "look_ends", ["10", *ends[1:]]),
                ("fewer flags", "recovered_at_look", [True] * 6),
                ("more flags", "recovered_at_look", [True] * 8),
                ("a flag of 1", "recovered_at_look", [True] * 6 + [1]),
                ("a null flag", "recovered_at_look", [None] + [True] * 6),
                ("a flag that is a list", "recovered_at_look", [[True]] + [True] * 6)):
            with self.subTest(name):
                w = self.w.copy()
                row = w.d1(2)
                row[member] = value
                if member == "look_ends":
                    row["recovered_at_look"] = [True] * len(value)
                self.refused(w, "2", "key 1")

    def test_3_the_sequences(self) -> None:
        def absent(w: World) -> None:
            w.deployments = [r for r in w.deployments if (r["unit"], r["arm"]) != (3, "S0")]

        def removed(w: World) -> None:
            w.deployments.remove(w.deployment(3, 4))

        def put(sequence: int, value: Any) -> Change:
            def change(w: World) -> None:
                w.deployment(3, sequence)["receipt"]["sequence"] = value
            return change

        for name, change in {
                "repeated": put(5, 4), "missing": removed, "a boolean": put(1, True),
                "from 0": put(8, 0), "a fraction": put(2, 2.0), "a text": put(2, "2"),
                "no deployment": absent}.items():
            with self.subTest(name):
                w = self.w.copy()
                change(w)
                self.refused(w, "3", "key 2")

    def test_4_the_bodies(self) -> None:
        digest, change, status = "a" * 64, event("change", 0), event("status", 0)
        self.w.deployment(5, 1)["bodies"] = [digest]
        self.refused(self.w, "4", self.at(5, 1))
        self.w = hand_world()
        for name, bodies in {
                "a withdrawal": [event("withdrawal", 0), status, digest],
                "a withdrawal alone": [event("withdrawal", 0), digest],
                "a status first": [status, change, digest],
                "no status": [change, digest], "a change twice": [change, change, digest],
                "an object after": [change, status, digest, change],
                "two digests": [change, status, digest, digest], "no digest": [change, status],
                "nothing": [], "a look record": [change, status, event("look", 0)],
                "a look record before": [change, status, event("look", 0), digest],
                "no kind": [{"look": 0, MARK: MARK}, status, digest],
                "a kind that is a list": [{"kind": ["change"], "look": 0}, status, digest],
                "63 characters": [change, status, digest[1:]],
                "a capital": [change, status, "A" + digest[1:]],
                "a newline": [change, status, digest + "\n"],
                "a marker": [change, status, MARK], "a null": [change, status, None],
                "a list": [change, status, [digest]]}.items():
            with self.subTest(name):
                w = self.w.copy()
                w.deployment(5, 2)["bodies"] = bodies
                self.refused(w, "4", self.at(5, 2))

    def test_5_the_look_numbers(self) -> None:
        # unit 4 has changes at the looks 0 and 2 of seven; unit 13 three steps in one look
        for name, unit, sequence, looks in (
                ("negative", 4, 2, [-1, -1]), ("out of range", 4, 4, [7, 7]),
                ("a boolean", 4, 4, [True, True]), ("a boolean among integers", 4, 2, [0, False]),
                ("a null", 4, 2, [None, None]), ("a fraction", 4, 2, [0.0, 0.0]),
                ("two looks", 4, 4, [2, 3]), ("two looks in several steps", 13, 2, [0] * 5 + [1]),
                ("the same look", 4, 4, [0, 0]), ("an earlier look", 7, 4, [1, 1])):
            with self.subTest(name):
                w = self.w.copy()
                bodies = w.deployment(unit, sequence)["bodies"]
                for body, look in zip(bodies, looks, strict=False):
                    body["look"] = look
                self.refused(w, "5", self.at(unit, sequence))

    def test_5_more_deployments_than_looks_and_the_start(self) -> None:
        self.w.deployments.append({**self.w.deployment(5, 8), "receipt": {"sequence": 9}})
        self.refused(self.w, "5", "key 4")

    def test_form(self) -> None:
        def without(at: Callable[[World], Json], name: str) -> Change:
            def change(w: World) -> None:
                del at(w)[name]
            return change

        def put(at: Callable[[World], Json], name: str, value: Any) -> Change:
            def change(w: World) -> None:
                at(w)[name] = value
            return change

        def line(text: bytes, k: int = 0) -> Change:
            def change(w: World) -> None:
                w.deployments.insert(k, text)  # type: ignore[arg-type]
            return change

        def d1(w: World) -> Json:
            return w.d1(2)

        def deployment(w: World) -> Json:
            return w.deployment(2, 2)

        def no_rows(w: World) -> None:
            w.rows = {MARK: MARK}  # type: ignore[assignment]

        cases: List[Tuple[Change, str]] = [
            *((without(d1, x), f"d1 {self.row(2)}") for x in (
                "arm", "unit", "start", "stratum", "look_ends", "recovered_at_look")),
            *((put(d1, name, value), f"d1 {self.row(2)}") for name, value in (
                ("unit", True), ("unit", "2"), ("unit", 2.0), ("arm", 1), ("start", 1),
                ("stratum", None), ("look_ends", {MARK: 1}), ("look_ends", [[10], 640]),
                ("recovered_at_look", MARK))),
            (no_rows, "d1 rows"), (lambda w: w.rows.insert(0, [MARK]), "d1 0"),  # type: ignore
            *((lambda w, x=x: w.header.pop(x), f"d1 header, {x}")  # type: ignore[misc]
              for x in ("schema_version", "protocol_sha256", "commit", "tools")),
            *((without(deployment, x), self.at(2, 2)) for x in (
                "unit", "arm", "receipt", "bodies")),
            *((put(deployment, name, value), self.at(2, 2)) for name, value in (
                ("unit", True), ("unit", "2"), ("arm", None), ("receipt", {}), ("receipt", [2]),
                ("receipt", {"sequence": [2]}), ("bodies", MARK),
                ("bodies", [{"kind": "change"}]),
                ("bodies", [{"kind": "change", "look": {MARK: 1}}]))),
            (line(b"{\n"), "deployments 0"), (line(b"\n"), "deployments 0"),
            (line(b"[]\n"), "deployments 0"), (line(b"\xff\xfe\n"), "deployments 0"),
            (line(b'{"unit": 777, "arm": "S0"}', 478), "deployments 478")]
        for k, (change, place) in enumerate(cases):
            with self.subTest(k=k):
                w = self.w.copy()
                change(w)
                self.refused(w, "form", place)

    def test_a_d1_file_that_is_no_object(self) -> None:
        data = self.w.data()
        for text in (b"[]", b"{", b""):
            data["d1"] = text
            with self.assertRaises(Q.Stop) as caught:
                Q.structure(self.w.p, files_of(data), data)
            self.assertEqual((caught.exception.rule, caught.exception.places), ("form", ["d1"]))

    def test_every_violation_of_a_rule_is_counted_and_the_first_rule_stops(self) -> None:
        for unit in (2, 3, 5):
            self.w.deployment(unit, 2)["bodies"] = []
        self.w.deployment(4, 2)["bodies"][0]["look"] = 99       # rule 5, not reached
        self.refused(self.w, "4", *(self.at(unit, 2) for unit in (2, 3, 5)))


class RefusalsOfTheIdentity(Case):
    """Those that a header or a digest shows. Those of the identity pass are with the commands."""

    def setUp(self) -> None:
        super().setUp()
        self.w = hand_world()

    def test_the_entry_of_unit_arms(self) -> None:
        entry = {"path": PATHS["unit_arms"], "sha256": sha(self.w.data()["unit_arms"])}
        self.w.entries = [entry]
        self.structure(self.w)
        for entries in ([], [entry, entry], [{**entry, "sha256": SECOND}],
                        [entry, {**entry, "sha256": SECOND}], [{"path": entry["path"]}],
                        [{**entry, "path": "x/" + entry["path"]}], MARK):
            self.w.entries = entries  # type: ignore[assignment]
            with self.subTest(entries=entries):
                self.refused(self.w, "identity", "d1 header, unit_arms")
        self.w.entries = {"0": entry}  # type: ignore[assignment]   # no list, so no entry of it
        self.refused(self.w, "identity", "d1 header, unit_arms", "d1 header, inputs: a path")

    def test_a_path_in_the_header(self) -> None:
        for name, value in (
                ("tools", {"cc": "-L/srv/someone/lib"}), ("tools", {"python": "run-/var/tmp/x"}),
                ("tools", {"python": "~someone/work"}), ("tools", {"python": "~someone"}),
                ("tools", {"python": "docs/a"}), ("tools", {"a/1": "3"}), ("tools", {"a": ["b\\c"]}),
                ("commit", "schema/1"), ("schema_version", "a/b/1"), ("schema_version", "a/1x"),
                ("schema_version", "/1"), ("schema_version", "a/1\n"), ("schema_version", ["a/1"]),
                ("schema_version", "/srv/x/y"), ("tools", {"python": "3 (/usr/bin)"}),
                ("tools", {"~/bin/python": "3"}), ("commit", "C:\\x"), ("tools", ["a", "x=/opt"]),
                ("protocol_sha256", "file:///x")):
            w = self.w.copy()
            w.header[name] = value
            with self.subTest(value=value):
                self.refused(w, "identity", f"d1 header, {name}: a path")
        entry = {"path": PATHS["unit_arms"], "sha256": sha(self.w.data()["unit_arms"])}
        for other in ({"path": "x /srv/someone/lib"}, {"path": "a\n/home/someone/lib"},
                      {"path": "a=/srv/someone"}, {"path": "-L/srv/someone/lib"},
                      {"path": "/srv/x"}, {"path": "-L/srv//x"}, {"path": "a/../b"},
                      {"path": "../b"}, {"path": "a/"}, {"path": "~x/a"}, {"path": "a\\b"},
                      {"path": "file:/a"}, {"path": ["docs/a"]}, {"path": "a", "sha256": "b/c"},
                      {"path": "a", "b/c": 1}, "docs/a"):
            self.w.entries = [entry, other]  # type: ignore[list-item]
            with self.subTest(other=other):
                self.refused(self.w, "identity", "d1 header, inputs: a path")
        self.w.entries = [entry, *({"path": path, "sha256": SECOND} for key, path in PATHS.items()
                                   if key != "unit_arms")]
        for version in ("maaos-t16a-schema/1", "maaos-t16a-d1-1"):
            self.w.header["schema_version"] = version
            self.structure(self.w)

    def test_bytes_that_the_identity_pass_did_not_see(self) -> None:
        data = self.w.data()
        files = files_of(data)
        for key in ("d1", "deployments"):
            other = {**data, key: data[key][:-1] + b"x"}
            with self.assertRaises(Q.Stop) as caught:
                Q.structure(self.w.p, files, other)
            self.assertEqual((caught.exception.rule, caught.exception.places),
                             ("identity", [f"{key}, sha256"]))
        self.assertEqual(Q.differing(files, {"d1": data["d1"] + b" "}), ["d1, size", "d1, sha256"])


class RefusalsOfTheOutcome(Case):
    def setUp(self) -> None:
        super().setUp()
        self.w = hand_world()

    def stops(self, change: Change, rule: str, *places: str, count: int = 1) -> None:
        w = self.w.copy()
        change(w)
        self.refused(w, rule, *places, outcome=True, count=count)

    def flags(self, unit: int, flags: str) -> Change:
        def change(w: World) -> None:
            w.d1(unit)["recovered_at_look"] = [x == "1" for x in flags]
        return change

    def test_9_and_10_the_flags(self) -> None:
        self.stops(self.flags(8, "1111111"), "9", "key 7")      # its first look failed
        self.stops(self.flags(1, "0000001"), "9", "key 0")      # it made no change
        self.stops(self.flags(2, "1110111"), "10", "key 1")
        self.stops(self.flags(2, "1110000"), "10", "key 1")
        self.stops(self.flags(5, "0000001"), "10", "key 4")

    def test_11_the_row_against_its_flags(self) -> None:
        def put(unit: int, name: str, value: Any) -> Change:
            def change(w: World) -> None:
                w.d1(unit)[name] = value
            return change

        for unit, name, value in (
                (2, "i", 20), (2, "i", "n/a"), (2, "i", "10"), (1, "i", 10), (6, "returns", []),
                (6, "returns", [80, 80]), (2, "returns", [20]), (7, "returns", [20]),
                (6, "status_at_the_horizon", "recovered after a return"),
                (2, "status_at_the_horizon", "")):
            with self.subTest(name=name, value=value):
                self.stops(put(unit, name, value), "11", f"key {unit - 1}")
        other: List[Tuple[str, Any]] = [
            ("i", None), ("i", True), ("i", [10]), ("returns", "n/a"), ("returns", [True]),
            ("returns", ["20"]), ("returns", [[20]]), ("status_at_the_horizon", None),
            ("status_at_the_horizon", [1])]
        for name, value in other:
            with self.subTest(name=name, value=value):
                self.stops(put(2, name, value), "form", count=1)

    def test_12_each_published_count(self) -> None:
        for name in COUNTS:
            for k, arm in enumerate(ARMS):
                def change(w: World) -> None:
                    w.p["published_counts"]["counts"][name][k] += 1
                self.stops(change, "12", f"{name}, {arm}")

    def test_13_each_identity(self) -> None:
        good = {"z": 1, "a": 7, "l": 2, "g": 2, "b": 3, "x": 3, "E": 12, "H": 9, "misplaced": 0}
        self.assertTrue(all(a == b for a, b in Q.rule_13(15, good).values()))
        names = [name for rule, name, *_ in PROTOCOL["results"]["tables"]["TQ5"]["checks"]
                 if rule == "13"]
        for change, broken in (
                ({"z": 2}, [0]), ({"b": 2}, [0]), ({"H": 8}, [1, 3]), ({"E": 13}, [2, 3]),
                ({"x": 4}, [2, 3]), ({"E": 11, "H": 8}, [1, 2]), ({"misplaced": 1}, [4])):
            found = Q.rule_13(15, {**good, **change})
            self.assertEqual([name for (_, name), (a, b) in found.items() if a != b],
                             [names[k] for k in broken])

    def test_13_a_first_recovery_at_10_without_a_change_there(self) -> None:
        def unit(changes: List[List[int]], flags: str) -> Q.Unit:
            return Q.Unit(0, Q.Row(0, 1, "S0", "s", SCHEDULE, [True] * 7), 8, changes,
                          [x == "1" for x in flags], ("", [], ""))

        units = [unit([[2, 0, 10]], "1111111"), unit([[2, 0, 10], [3, 1, 20]], "1000000"),
                 unit([[3, 1, 20]], "1111111"), unit([], "1111111"), unit([[3, 1, 20]], "0111111")]
        self.assertEqual(Q.counts_of(units, 10)["misplaced"], 2)

    def test_14_the_cells_of_t16(self) -> None:
        name = "rows of T1.6 without exactly one cell of units over 740, S0"
        total = "sum of the rows returns: n, S0"
        again = "units lost at the horizon with a return, S0"

        def put(row: str, member: str, value: Any) -> Change:
            def change(w: World) -> None:
                w.cell(row)[member] = value
            return change

        def removed(row: str, at_risk: bool = False) -> Change:
            return lambda w: setattr(w, "cells", [
                c for c in w.cells if (c["arm"], c["row"]) != ("S0", row)
                or not at_risk and c["over"] == "at-risk units"])

        def twice(w: World) -> None:
            w.cells.append(w.cell("losses: 0"))

        def extra(w: World) -> None:
            w.cells.append({**w.cell("returns: 1"), "row": "returns: 01"})

        for change, places in (
                (removed("losses: 0"), [name]), (twice, [name]),
                (put("losses: 0", "denominator", 15.0), [name]),
                (put("losses: 0", "column", "looks"), [name]),
                (put("losses: 0", "value", True), [name]),
                (put("losses: 0", "row", None), [name]),
                (removed("returns: 0"), [name, total]),
                (put("returns: 0", "value", 12), [total]),
                (put("returns: 1", "value", 3), [total, again]),
                (put(Q.RETURNED, "value", 2), [again]),
                (removed(Q.RETURNED, at_risk=True), [name, again])):
            with self.subTest(places=places):
                self.stops(change, "14", *places)
        w = self.w.copy()
        extra(w)        # another row, with its own cell: it is no "returns: n" of rule 14
        self.outcome(w)

    def test_the_form_of_t16(self) -> None:
        def table(value: Any) -> Change:
            return lambda w: setattr(w, "cells", value)

        def put(w: World) -> None:
            w.cell("losses: 0")["over"] = [MARK]

        def pop(w: World) -> None:
            del w.cell("losses: 0")["denominator"]

        for change in (table({}), table([[]]), table([{"arm": 1}]), put, pop):
            self.stops(change, "form")


# ── the whole population ──────────────────────────────────────────────────────────────────────

def history_of(r: random.Random, cell_: str) -> List[Look]:
    """A valid history of the given cell."""
    ends = sorted([*SCHEDULE, *(e for e in GRID if e not in SCHEDULE and r.random() < 0.3)])
    size = len(ends)
    kinds = [r.choices(".fd", (85, 10, 5))[0] for _ in ends]
    flags: Dict[int, bool] = {}
    if cell_ != "z":
        first, last = cell_ in "al", cell_ in "ag"
        j = min(int(r.expovariate(0.6)), size - 1 - (first != last))
        later = [k for k in range(j + 1, size) if r.random() < 0.25]
        if first != last and not later:
            later = [r.randrange(j + 1, size)]
        flags = {j: first, **{k: r.random() < 0.5 for k in later}}
        flags[max(flags)] = last
    made, flag = [], False
    for k, end in enumerate(ends):
        flag = flags.get(k, flag)
        made.append((end, r.choice("ccm") if k in flags else kinds[k], flag))
    return made


class TheWholePopulation(unittest.TestCase):
    """740 units an arm, generated from a known cell each, and each corruption alone."""

    w: World
    known: List[Tuple[int, str, str, int, List[List[int]], str]]

    @classmethod
    def setUpClass(cls) -> None:
        r = random.Random(PROTOCOL["offline_cases"]["generated"]["seed"])
        size, starts = (PROTOCOL["population"][x] for x in ("units_per_arm", "starts"))
        units = sorted(r.sample(range(1, 5000), size))
        histories, cls.known = {}, []
        for arm, weights in zip(ARMS, ((1, 9, 6, 4, 4), (1, 9, 2, 4, 2), (1, 9, 0, 3, 1),
                                       (2, 9, 1, 0, 3))):
            for k, unit in enumerate(units):
                cell_ = r.choices("zalgb", weights)[0]
                looks = history_of(r, cell_)
                histories[unit, arm] = (f"s{k * k % 97 % starts}" if k >= starts else f"s{k}",
                                        looks)
                cls.known.append((unit, arm, histories[unit, arm][0], *changes_of(looks), cell_))
        cls.w = World(histories)

    def test_the_known_cells_and_lists_come_back(self) -> None:
        body, rows, data = structured(self.w)
        self.assertEqual([(x["unit"], x["arm"], r.start, x["n"], x["changes"])
                          for x, r in zip(body["rows"], rows)], [x[:5] for x in self.known])
        made = Q.outcome(self.w.p, data["d1"], body, rows)
        self.assertEqual([x["cell"] for x in made["rows"]], [x[5] for x in self.known])
        self.assertNotIn(MARK, json.dumps([body, made]))
        cells = {name: [c["value"] for c in some] for name, some in made["tables"].items()
                 if name != "TQ5"}
        self.assertEqual({name: len(some) for name, some in cells.items()},
                         {"TQ1": 48, "TQ2": 144, "TQ3": 720, "TQ4": 8})
        for k, _ in enumerate(ARMS):        # results.table_rules
            one = cells["TQ1"][12 * k:12 * k + 12]
            self.assertEqual(sum(one[:5]), 740)
            self.assertEqual(sum(cells["TQ2"][36 * k:36 * k + 36:3]), 740 - one[0])
            three = cells["TQ3"][180 * k:180 * k + 180]
            self.assertEqual([sum(three[c::6]) for c in range(6)], [740, *one[:5]])

    def pick(self, holds: Callable[[int, List[List[int]], str], bool], skip: int = 40
             ) -> Tuple[int, str, int, List[List[int]]]:
        """A unit-arm of the population for which (n, its changes, its cell) hold."""
        found = [x for x in self.known if holds(*x[3:])]
        unit, arm, _, n, changes, _ = found[min(skip, len(found) - 1)]
        return unit, arm, n, changes

    def stops(self, w: World, rule: str, outcome: bool = False) -> None:
        if outcome:
            structured(w)
        with self.assertRaises(Q.Stop) as caught:
            resulting(w)
        self.assertEqual(caught.exception.rule, rule)
        self.assertNotIn(MARK, str(caught.exception.places))

    def test_the_corruptions_of_the_structure(self) -> None:
        w = self.w.copy()                                                               # C1
        unit, arm, n, changes = self.pick(lambda n, c, _: n > 4 and len(c) == 1 and c[0][0] > 2
                                          and c[0][1] < 6)
        w.rows.remove(w.d1(unit, arm))
        self.stops(w, "1")
        w = self.w.copy()                                                               # C2
        w.d1(unit, arm)["look_ends"][3] = 41
        self.stops(w, "2")
        w = self.w.copy()                                                               # C3
        w.deployments.remove(w.deployment(unit, 3, arm))
        self.stops(w, "3")
        w = self.w.copy()                                                               # C4
        w.deployment(unit, 3, arm)["receipt"]["sequence"] = 2
        self.stops(w, "3")
        changed = changes[0][0]
        w = self.w.copy()                                                               # C5
        w.deployment(unit, changed, arm)["bodies"][0]["kind"] = "withdrawal"
        self.stops(w, "4")
        w = self.w.copy()                                                               # C6
        for body in w.deployment(unit, changed, arm)["bodies"][:-1]:
            body["look"] = 12
        self.stops(w, "5")
        w = self.w.copy()                                                               # C12
        w.entries = [{"path": PATHS["unit_arms"], "sha256": SECOND}]
        self.stops(w, "identity")
        data = self.w.data()                                                            # C21
        files, k = files_of(data), len(data["d1"]) // 2
        data["d1"] = data["d1"][:k] + bytes([data["d1"][k] ^ 1]) + data["d1"][k + 1:]
        with self.assertRaises(Q.Stop) as caught:
            Q.structure(self.w.p, files, data)
        self.assertEqual(caught.exception.rule, "identity")

    def test_the_corruptions_that_the_primary_cannot_see(self) -> None:
        """They are for the second program or for the comparison."""
        good = structured(self.w)[0]
        unit, arm, n, changes = self.pick(lambda n, c, _: n > 5 and len(c) == 1 and c[0][0] > 2
                                          and c[0][1] < 6)
        (sequence, position, _), = changes
        index = next(k for k, x in enumerate(good["rows"]) if (x["unit"], x["arm"]) == (unit, arm))

        def made(w: World) -> Tuple[List[List[int]], bool]:
            """The list of the unit-arm, and whether every other row is as it was."""
            rows = structured(w)[0]["rows"]
            found: List[List[int]] = rows[index]["changes"]
            return found, all(a == b for k, (a, b) in enumerate(zip(good["rows"], rows))
                              if k != index)

        w = self.w.copy()                                                               # C7
        for body in w.deployment(unit, sequence, arm)["bodies"][:-1]:
            body["look"] = position + 1
        (found,), others = made(w)
        self.assertEqual((found[:2], others), ([sequence, position + 1], True))
        w = self.w.copy()                                                               # C8
        w.deployment(unit, 2, arm)["record"]["document"] = SECOND
        self.assertEqual(made(w), (changes, True))
        w = self.w.copy()                                                               # C9
        del w.deployment(unit, sequence, arm)["bodies"][:-1]
        self.assertEqual(made(w), ([], True))
        w = self.w.copy()                                                               # C10
        w.looks(unit, arm)[1].update(failed=MARK)
        self.assertEqual(made(w), (changes, True))
        w = self.w.copy()                                                               # C11
        w.looks(unit, arm)[1]["end"] += 1
        self.assertEqual(made(w), (changes, True))

    def test_the_corruptions_of_the_outcome(self) -> None:
        unit, arm, _, changes = self.pick(lambda n, c, cell_: cell_ == "a" and len(c) == 1
                                          and 0 < c[0][1] < 5)
        w = self.w.copy()                                                               # C13
        w.d1(unit, arm)["recovered_at_look"][changes[0][1] - 1] = True
        self.stops(w, "9", True)
        w = self.w.copy()                                                               # C14
        w.d1(unit, arm)["recovered_at_look"][changes[0][1] + 1] = False
        self.stops(w, "10", True)
        for name, value in (("i", 640), ("returns", [640]),                             # C15, C16
                            ("status_at_the_horizon", "never recovered")):              # C17
            w = self.w.copy()
            w.d1(unit, arm)[name] = value
            self.stops(w, "11", True)
        w = self.w.copy()                                                               # C18
        w.p["published_counts"]["counts"]["ever recovered"][2] -= 1
        self.stops(w, "12", True)
        w = self.w.copy()                                                               # C19
        w.cells.remove(w.cell("returns: 1"))
        self.stops(w, "14", True)
        w = self.w.copy()                                                               # C20
        w.cell("returns: 1")["value"] += 1
        self.stops(w, "14", True)


# ── the registered commands ───────────────────────────────────────────────────────────────────

ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
       "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
       **{f"GIT_{who}_{what}": "x" for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")}}
LIMIT = PROTOCOL["resource_limits"]["address_space_kib"]
#: Runs a program and writes every path that Python itself opens in the repository.
WATCH = """
import os, runpy, sys
out, root, program = sys.argv[1], os.path.realpath(sys.argv[2]), sys.argv[3]
seen = []
def note(name, args):
    if name in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, bytes)):
        seen.append(os.path.realpath(os.fsdecode(args[0])))
sys.addaudithook(note)
sys.argv = [program, *sys.argv[4:]]
try:
    runpy.run_path(program, run_name="__main__")
finally:
    with open(out, "w") as f:
        f.write("\\n".join(sorted({os.path.relpath(x, root) for x in seen
                                  if x.startswith(root + os.sep)})))
"""


class Repository:
    """A Git repository with the program, a protocol and the inputs of a world."""

    def __init__(self, root: Path, w: Optional[World] = None) -> None:
        self.root = root
        if w is None:
            return
        data = w.data()
        for key, path in PATHS.items():
            self.write(path, data[key])
        self.git("init", "-q")
        pinned = self.commit()
        w.p["inputs"]["pinned_commit"] = pinned
        for x in w.p["inputs"]["files"]:
            x.update(blob=self.git("rev-parse", f"HEAD:{x['path']}"), size=len(data[x["key"]]))
            if x["key"] == "d1":
                x["sha256"] = sha(data["d1"])
        self.write(Q.PROTOCOL, json.dumps(w.p, indent=1).encode())
        self.write(PROTOCOL["programs"]["primary"], Path(Q.__file__).read_bytes())
        self.commit()

    def git(self, *words: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), *words], env=ENV, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def write(self, path: str, data: Any) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_bytes(data if isinstance(data, bytes) else Q.render(data))

    def read(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def json(self, path: str) -> Any:
        return json.loads(self.read(path))

    def log(self, name: str, kind: str) -> Any:
        return self.json(f"{LOGS}{name}.{kind}.json")

    def run(self, *words: str, limit: Any = LIMIT, watch: Optional[Path] = None
            ) -> Tuple[int, str]:
        """A registered command under a limit: its exit code and everything it printed."""
        program = PROTOCOL["programs"]["primary"]
        before = ["-c", WATCH, str(watch), str(self.root)] if watch else []
        done = subprocess.run(
            ["bash", "-c", f'ulimit -Sv {limit}; exec "$0" "$@"', sys.executable, "-B", *before,
             program, *words], cwd=self.root, env=ENV, capture_output=True, text=True)
        return done.returncode, done.stdout + done.stderr

    def passes(self, *names: str) -> None:
        """Each pass, with exit code 0, and its files committed."""
        for name in names:
            found = self.run(name)
            if found != (0, f"{name}: exit code 0\n"):
                raise AssertionError((name, found))
            self.commit()

    def described(self, path: str) -> Json:
        data = self.read(path)
        return {"path": path, "size": len(data), "sha256": sha(data)}

    def compared(self, name: str = "structure_compare_regeneration_2") -> None:
        """What a comparison pass of the third program leaves, as far as the primary checks it."""
        records = PASSES[name]["records"]
        files = [LOGS + records[x] for x in ("run", "resources")]
        for path in files:
            self.write(path, {"pass": name})
        self.write(LOGS + records["completion"],
                   {"pass": name, "files": [self.described(x) for x in files]})
        self.commit()


class Commands(unittest.TestCase):
    """Cases in a copy of a repository of the small population whose identity pass is done."""

    fresh: Repository
    identified: Repository
    structured: Repository

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        made = Path(folder.name)
        cls.fresh = Repository(made / "fresh", hand_world())
        shutil.copytree(cls.fresh.root, made / "identified")
        cls.identified = Repository(made / "identified")
        cls.identified.passes("identity")
        shutil.copytree(cls.identified.root, made / "structured")
        cls.structured = Repository(made / "structured")
        cls.structured.passes("structure_primary", "structure_primary_regeneration_1",
                              "structure_primary_regeneration_2")
        cls.structured.compared()

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def of(self, repository: Repository) -> Repository:
        root = self.folder / str(len(list(self.folder.iterdir())))
        shutil.copytree(repository.root, root)
        return Repository(root)

    def files(self, r: Repository) -> Dict[str, bytes]:
        return {str(p.relative_to(r.root)): p.read_bytes() for p in r.root.rglob("*")
                if p.is_file() and ".git" not in p.parts}

    def refuses(self, r: Repository, name: str, says: str, **given: Any) -> None:
        """Exit code 2, one line, and nothing written."""
        before = self.files(r)
        self.assertEqual(r.run(*name.split(), **given), (2, f"refused: {says}\n"))
        self.assertEqual(self.files(r), before)

    def stops(self, r: Repository, name: str, **failure: Any) -> None:
        """Exit code 1, the run and the resource record and the failure, no result, no completion."""
        before = self.files(r)
        self.assertEqual(r.run(name), (1, f"{name}: exit code 1\n"))
        left = {LOGS + x for x in (
            PASSES[name]["records"]["run"], PASSES[name]["records"]["resources"],
            f"{name}.failure.json")}
        if failure.get("rule") == "regeneration":
            left.add(f"{LOGS}{name}.differs.json")
        after = self.files(r)
        self.assertEqual(set(after) - set(before), left)
        self.assertEqual({k: after[k] for k in before}, before)
        self.assertEqual(r.log(name, "failure"), {
            "pass": name, "count": len(failure["places"]), **failure})
        self.assertEqual(r.log(name, "run")["exit_code"], 1)
        self.assertIsNotNone(r.log(name, "run")["end"])
        for path in left:
            self.assertNotIn(MARK.encode(), after[path])
            self.assertNotIn(str(r.root).encode(), after[path])

    # the starts

    def test_a_command_that_names_no_pass_of_this_program(self) -> None:
        for words in ("", "structure_audit", "structure_compare", "identity identity", "--help"):
            self.refuses(self.identified, words, "the command names no pass of this program")

    def test_the_address_space_limit(self) -> None:
        before = self.files(self.identified)
        for soft in (resource.RLIM_INFINITY, 1024 * LIMIT + 1):     # also where one is in force
            said = io.StringIO()
            with (mock.patch.object(Q.resource, "getrlimit", lambda _: (soft, soft)),
                  contextlib.redirect_stdout(said)):
                code = Q.main(["structure_primary"], self.identified.root)
            self.assertEqual((code, said.getvalue()), (2, "refused: the address-space limit is not "
                                                       "set, or is above the registered one\n"))
        self.assertEqual(self.files(self.identified), before)
        r = self.of(self.identified)
        self.assertEqual(r.run("structure_primary", limit=LIMIT // 2)[0], 0)
        self.assertEqual(r.log("structure_primary", "resources")["address_space_limit_kib"],
                         LIMIT // 2)

    def test_a_working_tree_that_is_not_clean(self) -> None:
        r = self.of(self.identified)
        r.write("docs/new.txt", b"x")
        self.refuses(r, "structure_primary", "the working tree is not clean")
        (r.root / "docs/new.txt").unlink()
        r.write(PATHS["deployments"], b"x")
        self.refuses(r, "structure_primary", "the working tree is not clean")
        r.git("add", "-A")
        self.refuses(r, "structure_primary", "the working tree is not clean")

    def test_a_record_or_a_file_of_this_pass_exists(self) -> None:
        for path in (*(LOGS + x for x in PASSES["structure_primary"]["records"].values()),
                     f"{LOGS}structure_primary.failure.json", PASSES["structure_primary"]["writes"]):
            r = self.of(self.identified)
            r.write(path, b"{}")
            r.commit()
            self.refuses(r, "structure_primary",
                         "a record of this pass, or the file it writes, exists")
        r.git("mv", PASSES["structure_primary"]["writes"], "docs/moved.json")
        r.commit()
        self.assertEqual(r.run("structure_primary")[0], 0)

    def test_an_identity_record_that_is_absent_or_of_another_form(self) -> None:
        says, path = "the pass identity is not complete", PASSES["identity"]["writes"]
        self.refuses(self.fresh, "structure_primary", says)
        good = self.identified.json(path)

        def changed(*way: Any, value: Any) -> bytes:
            made = copy.deepcopy(good)
            at = made
            for name in way[:-1]:
                at = at[name]
            at[way[-1]] = value
            return Q.render(made)

        r = self.of(self.identified)
        for text in (b"", b"[]", json.dumps(good).encode(),
                     changed("header", "commit", value="x"),
                     changed("header", "protocol_sha256", value=SECOND),
                     changed("header", "schema_version", value="x"),
                     changed("header", "inputs", value=[]), changed("body", "label", value="x"),
                     changed("body", "more", value=1), changed("body", "files", 1, "size", value=1),
                     changed("body", "files", value=good["body"]["files"][:2]),
                     changed("body", "files", 0, "sha256", value=SECOND)):
            r.write(path, text)
            r.commit()
            for name in ("structure_primary", "structure_primary_regeneration_1"):
                self.refuses(r, name, says)
        r.write(path, Q.render(good))
        r.write(Q.PROTOCOL, r.read(Q.PROTOCOL) + b"\n")     # a protocol changed after S4
        r.commit()
        self.refuses(r, "structure_primary", says)

    def test_a_pass_before_this_one_that_is_not_complete(self) -> None:
        self.refuses(self.identified, "structure_primary_regeneration_1",
                     "the pass structure_primary is not complete")
        name = "structure_primary"
        completion = LOGS + PASSES[name]["records"]["completion"]
        r = self.of(self.identified)
        r.passes(name)
        good = r.json(completion)

        def put(path: str, data: Any) -> Callable[[], None]:
            return lambda: r.write(path, data)

        for change in (
                (r.root / completion).unlink, put(completion, b"{"), put(completion, {}),
                put(completion, {**good, "pass": "identity"}), put(completion, {**good, "files": []}),
                put(completion, {**good, "files": good["files"][:2]}),
                put(completion, {**good, "files": [{**good["files"][0], "size": 1},
                                                   *good["files"][1:]]}),
                put(PASSES[name]["writes"], b"{}"), (r.root / PASSES[name]["writes"]).unlink,
                put(LOGS + PASSES[name]["records"]["run"], b"{}")):
            keep = r.git("rev-parse", "HEAD")
            change()
            r.commit()
            self.refuses(r, f"{name}_regeneration_1", f"the pass {name} is not complete")
            r.git("restore", f"--source={keep}", "--", ".")
            r.commit()
        r.passes(f"{name}_regeneration_1")

    def test_the_outcome_waits_for_both_regenerations(self) -> None:
        for name in PASSES["outcome_primary"]["after"]:
            r = self.of(self.structured)
            (r.root / (LOGS + PASSES[name]["records"]["completion"])).unlink()
            r.commit()
            self.refuses(r, "outcome_primary", f"the pass {name} is not complete")

    def test_the_rehearsal(self) -> None:
        r = self.of(self.fresh)
        p = r.json(Q.PROTOCOL)
        p["records"]["rehearsal"]["required"] = True
        r.write(Q.PROTOCOL, p)
        programs = [PROTOCOL["programs"][x] for x in ("primary", "second", "comparison")]
        for path in programs[1:]:
            r.write(path, path.encode())
        r.commit()
        says = "the rehearsal is absent, not complete, or of other programs"
        self.refuses(r, "identity", says)
        good = {"complete": True, "python": "3", "programs": [
            {"path": path, "blob": Q.blob(r.read(path))} for path in programs], "passes": [
            {"pass": x, "exit_code": 0, "records": list(PASSES[x]["records"].values())}
            for x in PASSES]}
        first, rest = good["passes"][0], good["passes"][1:]  # type: ignore[index]
        path = PROTOCOL["records"]["rehearsal"]["file"]
        for bad in (b"{", {}, {**good, "complete": False}, {**good, "complete": 1},
                    {**good, "passes": rest}, {**good, "programs": good["programs"][:2]},  # type: ignore
                    {**good, "passes": [{**first, "exit_code": 1}, *rest]},
                    {**good, "passes": [{**first, "records": first["records"][1:]}, *rest]}):
            r.write(path, bad)
            r.commit()
            self.refuses(r, "identity", says)
        r.write(path, good)
        r.write(programs[1], b"changed after the rehearsal")
        r.commit()
        self.refuses(r, "identity", says)
        r.write(programs[1], programs[1].encode())
        r.commit()
        r.passes("identity")

    # the stops

    def test_the_identity_pass_refuses_other_bytes(self) -> None:
        def protocol(key: str, **change: Any) -> Repository:
            r = self.of(self.fresh)
            p = r.json(Q.PROTOCOL)
            next(x for x in p["inputs"]["files"] if x["key"] == key).update(change)
            r.write(Q.PROTOCOL, p)
            r.commit()
            return r

        self.stops(protocol("deployments", size=1), "identity", rule="identity",
                   places=["deployments, size"])
        self.stops(protocol("unit_arms", blob="0" * 40), "identity", rule="identity",
                   places=["unit_arms, blob"])
        self.stops(protocol("d1", sha256=SECOND), "identity", rule="identity",
                   places=["d1, sha256"])
        # the file and the protocol agree, and the pinned commit names another blob
        other = self.fresh.read(PATHS["deployments"])[:-1] + b"x"
        r = protocol("deployments", blob=Q.blob(other))
        r.write(PATHS["deployments"], other)
        r.commit()
        self.stops(r, "identity", rule="identity", places=["deployments, blob at the pinned commit"])
        r = self.of(self.fresh)
        p = r.json(Q.PROTOCOL)
        p["inputs"]["pinned_commit"] = "0" * 40
        r.write(Q.PROTOCOL, p)
        r.commit()
        self.stops(r, "identity", rule="identity", places=[
            f"{key}, {name} at the pinned commit" for key in PATHS for name in ("size", "blob")])

    def test_an_input_changed_after_the_identity_pass(self) -> None:
        r = self.of(self.identified)
        r.write(PATHS["d1"], r.read(PATHS["d1"]) + b"\n")
        r.commit()
        self.stops(r, "structure_primary", rule="identity", places=["d1, size", "d1, sha256"])
        self.assertEqual(r.log("structure_primary", "run")["inputs"],
                         [r.described(PATHS[x]) for x in ("d1", "deployments")])
        # a second attempt is refused while the records of the first stand, and runs without them
        r.commit()
        self.refuses(r, "structure_primary", "a record of this pass, or the file it writes, exists")

    def test_a_rule_and_an_error(self) -> None:
        w = hand_world()
        for k, row in enumerate(w.deployments):
            if row["arm"] in ARMS[:2] and isinstance(row["receipt"], dict):
                w.deployments[k] = {**row, "receipt": {"sequence": 1.5}}
        r = Repository(self.folder / "rule", w)
        r.passes("identity")
        self.assertEqual(r.run("structure_primary")[0], 1)
        self.assertEqual(r.log("structure_primary", "failure"), {
            "pass": "structure_primary", "rule": "3", "count": 30,
            "places": [f"key {k}" for k in range(20)]})
        w = hand_world()
        with mock.patch.object(World, "_lines", staticmethod(lambda rows: MARK.encode())):
            r = Repository(self.folder / "error", w)
        r.passes("identity")
        code, said = r.run("structure_primary")
        self.assertEqual((code, said), (1, "structure_primary: exit code 1\n"))
        found = r.log("structure_primary", "failure")
        self.assertEqual((found["error"], found["count"]), ("BadGzipFile", 1))
        self.assertRegex(found["places"][0], r"\Atests/t16a_q1\.py, line [0-9]+\Z")
        self.assertFalse((r.root / PASSES["structure_primary"]["writes"]).exists())

    def test_a_structure_that_is_not_reproduced(self) -> None:
        r = self.of(self.structured)
        path = PASSES["structure_primary"]["writes"]
        r.write(path, r.read(path).replace(b'"n": 8', b'"n": 9', 1))
        r.commit()
        self.stops(r, "outcome_primary", rule="structure_first", places=["structure_primary.json"])

    def test_a_regeneration_that_differs_is_kept(self) -> None:
        r = self.of(self.identified)
        r.passes("structure_primary")
        path, name = PASSES["structure_primary"]["writes"], "structure_primary_regeneration_1"
        good = r.read(path)
        r.write(path, good.replace(b'"n": 8', b'"n": 9', 1))
        completion = LOGS + PASSES["structure_primary"]["records"]["completion"]
        said = r.json(completion)
        r.write(completion, {**said, "files": [r.described(x["path"]) for x in said["files"]]})
        r.commit()
        self.stops(r, name, rule="regeneration", places=["structure_primary.json"])
        self.assertEqual(r.read(f"{LOGS}{name}.differs.json"), good)
        self.assertEqual(r.log(name, "run")["regenerated"], {
            "path": path, "size": len(good), "sha256": sha(good), "equal": False})

    def test_a_program_that_is_not_the_one_that_made_the_file(self) -> None:
        r = self.of(self.identified)
        r.passes("structure_primary")
        program = PROTOCOL["programs"]["primary"]
        r.write(program, r.read(program) + b"\n")
        r.commit()
        self.stops(r, "structure_primary_regeneration_1", rule="identity",
                   places=["the commit that first made structure_primary.json"])

    # the files and the records

    def test_the_files_that_each_pass_opens(self) -> None:
        r, program = self.of(self.fresh), PROTOCOL["programs"]["primary"]
        watch = self.folder / "opened.txt"

        def records(name: str) -> Set[str]:
            return {LOGS + x for x in PASSES[name]["records"].values()}

        for name in MINE:
            if name == "outcome_primary":
                r.compared()
            self.assertEqual(r.run(name, watch=watch), (0, f"{name}: exit code 0\n"))
            r.commit()
            x = PASSES[name]
            may = {program, Q.PROTOCOL, *x["reads"], *records(name), *filter(None, [x["writes"]])}
            if name != "identity":
                may.add(PASSES["identity"]["writes"])
            for before in x["after"]:
                if before != "identity":
                    may |= records(before) | set(filter(None, [PASSES[before]["writes"]]))
            opened = set(watch.read_text().split("\n"))
            self.assertLessEqual(opened, may, name)
            self.assertLessEqual({*x["reads"], *records(name)}, opened, name)
            if name != "identity":
                self.assertNotIn(PATHS["unit_arms"], opened)


class TheRegisteredCommands(unittest.TestCase):
    """Every pass of the primary, at the whole population, as the protocol registers it."""

    def test_end_to_end(self) -> None:
        TheWholePopulation.setUpClass()
        w = TheWholePopulation.w.copy()
        with tempfile.TemporaryDirectory() as folder:
            r = Repository(Path(folder), w)
            made_at: Dict[str, str] = {}
            for name in MINE:
                if name == "outcome_primary":
                    r.compared()
                made_at[name] = r.git("rev-parse", "HEAD")
                self.assertEqual(PASSES[name]["command"],
                                 f"python -B {PROTOCOL['programs']['primary']} {name}")
                before = set(r.git("ls-files").split("\n"))
                r.passes(name)
                self.assertEqual(
                    set(r.git("ls-files").split("\n")) - before,
                    {*(LOGS + x for x in PASSES[name]["records"].values()),
                     *filter(None, [PASSES[name]["writes"]])})
                self.records(r, name, made_at[name])
            self.results(r, made_at)
            for path in r.git("ls-files", PROTOCOL["records"]["folder"] + "..").split("\n"):
                text = r.read(path)
                if path != Q.PROTOCOL:
                    self.assertNotIn(MARK.encode(), text, path)
                    self.assertNotIn(folder.encode(), text, path)
                    self.assertEqual(Q.render(json.loads(text)), text, path)

    def records(self, r: Repository, name: str, head: str) -> None:
        x = PASSES[name]
        run, used, done = (r.log(name, kind) for kind in ("run", "resources", "completion"))
        target = x["regenerates"]
        self.assertEqual({**run, "start": None, "end": None}, {
            "pass": name, "command": x["command"], "commit": head, "start": None, "end": None,
            "inputs": [r.described(path) for path in x["reads"]], "exit_code": 0,
            "regenerated": {**r.described(target), "equal": True} if target else None})
        for moment in (run["start"], run["end"]):
            self.assertRegex(moment, r"\A\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00\Z")
        self.assertEqual(set(used), {"pass", "wall_seconds", "processor_seconds",
                                     "peak_resident_kib", "address_space_limit_kib"})
        self.assertEqual((used["pass"], used["address_space_limit_kib"]), (name, LIMIT))
        self.assertGreaterEqual(min(used["wall_seconds"], used["processor_seconds"]), 0)
        self.assertGreater(used["peak_resident_kib"], 0)
        self.assertEqual(done, {"pass": name, "files": [r.described(path) for path in sorted([
            LOGS + x["records"]["run"], LOGS + x["records"]["resources"],
            *filter(None, [x["writes"]])])]})

    def results(self, r: Repository, made_at: Dict[str, str]) -> None:
        """The three files: their headers, and a commit that a later pass does not move."""
        files = files_of({key: r.read(path) for key, path in PATHS.items()})
        for name in ("identity", "structure_primary", "outcome_primary"):
            path = PASSES[name]["writes"]
            self.assertEqual(r.json(path)["header"], {
                "schema_version": PROTOCOL["results"]["schema_versions"][Path(path).name],
                "protocol_sha256": sha(r.read(Q.PROTOCOL)), "inputs": files,
                "commit": made_at[name], "tools": {"python": ".".join(
                    map(str, sys.version_info[:3]))}})
        self.assertEqual(r.json(PASSES["identity"]["writes"])["body"], {
            "label": "derived fingerprint", "files": files,
            "pinned_commit": r.json(Q.PROTOCOL)["inputs"]["pinned_commit"]})
        rows = r.json(PASSES["outcome_primary"]["writes"])["body"]["rows"]
        self.assertEqual([(x["unit"], x["arm"], x["start"], x["n"], x["cell"],
                           [x["sequence"], x["position"], x["end"]]) for x in rows],
                         [(unit, arm, start, n, cell_, changes[0] if changes else [None] * 3)
                          for unit, arm, start, n, changes, cell_ in TheWholePopulation.known])


class TheCommittedFiles(unittest.TestCase):
    """The files of the nineteen passes, as they were committed. No pass runs here."""

    #: The sha256 of each file that a pass writes.
    PINS = {
        "identity": "90e1cdde8b96b8418be9c72ac85807df4454067139e8d34e17090fc15babdda3",
        "structure_primary": "ede66d3146bce7cc210e749911afa97122a8ccbfbadb85ae692650cd89fcd873",
        "structure_audit": "323f77635f4c11294892a820a47fba40024694dc3938bed6a11c6952beadcc7b",
        "structure_compare": "3085a5db8d092dfabf862cd0e40838b29a9dde406dcf5fd81583ae0f9855164d",
        "outcome_primary": "5c2272453f061f20fbe4e95f423169e770d1c565642674ff40de34b46d65736a",
        "outcome_audit": "9180fb665acf34229083e45ec458fae17b7a66492fcfa3dc996f86257a1d54e6",
        "result_compare": "05560fca5204ff115e4452d0a15220f9b2959c1fbf730c84e258ae0450b8cbd4"}

    def test_each_file_has_its_sha256(self) -> None:
        self.assertEqual({name: sha((ROOT / x["writes"]).read_bytes())
                          for name, x in PASSES.items() if x["writes"]}, self.PINS)

    def test_each_pass_left_its_records(self) -> None:
        r = Repository(ROOT)
        self.assertEqual(len(PASSES), 19)
        for name, x in PASSES.items():
            with self.subTest(name):
                run, used, done = (r.json(LOGS + x["records"][kind])
                                   for kind in ("run", "resources", "completion"))
                self.assertEqual({run["pass"], used["pass"], done["pass"]}, {name})
                self.assertIs(type(run["exit_code"]), int)
                self.assertEqual(run["exit_code"], 0)
                self.assertEqual(
                    sorted(done["files"], key=lambda f: str(f["path"])),
                    [r.described(path) for path in sorted([
                        LOGS + x["records"]["run"], LOGS + x["records"]["resources"],
                        *filter(None, [x["writes"]])])])
                self.assertEqual(run["regenerated"], {
                    **r.described(x["regenerates"]), "equal": True} if x["regenerates"] else None)
        self.assertEqual([p.name for kind in ("failure", "differs")
                          for p in (ROOT / LOGS).rglob(f"*.{kind}.json")], [])

    def test_the_comparisons_found_no_difference_and_every_row_is_there(self) -> None:
        bodies = {name: json.loads((ROOT / PASSES[name]["writes"]).read_bytes())["body"]
                  for name in self.PINS}
        for name in ("structure_compare", "result_compare"):
            self.assertIs(bodies[name]["equal"], True)
            self.assertEqual(bodies[name]["differences"], [])
        for name in ("structure_primary", "structure_audit", "outcome_primary", "outcome_audit"):
            self.assertEqual(len(bodies[name]["rows"]), PROTOCOL["population"]["unit_arms"], name)


if __name__ == "__main__":
    unittest.main()
