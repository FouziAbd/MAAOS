"""T16A-Q1, the second program: the first adopted change against the horizon, computed on its own
route (ADR docs/decisions/T16A_Q1_FIRST_ADOPTION.md; docs/thesis/results/t16a_q1/protocol.json).

A change is a deployment whose document digest differs from that of the deployment before it. Its
look is the look of `unit_arms` that did not fail and carries the sequence of that deployment. No
event is read. The numbers, ends, arms, counts, paths and passes come from the protocol.

    python -B tests/t16a_q1_audit.py <pass>        from the root, under `ulimit -v 4000000`

Exit code 0: done. 1: a stop after the start, told in logs/<pass>.failure.json by a rule, a count
and places. 2: not started, nothing written. No message holds a value of a stored file."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (Any, Callable, Dict, Iterator, List, Literal, Mapping, NamedTuple, Optional,
                    Sequence, Set, Tuple, TypeVar, Union)

Json = Dict[str, Any]
Key = Tuple[int, str]                       # unit, arm
Place = Union[int, str]                     # an index in canonical order, or a file and its row
T = TypeVar("T")

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = "docs/thesis/results/t16a_q1/protocol.json"
HEX40, HEX64 = re.compile("[0-9a-f]{40}"), re.compile("[0-9a-f]{64}")
RETURNS = re.compile("returns: (0|[1-9][0-9]*)")
BAD: Literal["malformed"] = "malformed"     # what a reducer gives for a row of another form
NONE = "n/a"
NEVER, KEPT = "never recovered", "recovered and never lost"
RETURNED, LOST = "recovered after a return", "lost and not returned"


class Refused(Exception):
    """A start condition that does not hold. Its text is fixed here and quotes nothing."""


class Stop(Exception):
    """A rule with violations, and where they are."""

    def __init__(self, rule: str, places: Sequence[Place]) -> None:
        super().__init__(rule)
        self.rule, self.places = rule, list(places)


class Malformed(Exception):
    """Inside a reducer alone: a listed field that is missing or of another type."""


def render(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + "\n").encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def stop_if(rule: str, places: Sequence[Place]) -> None:
    if places:
        raise Stop(rule, places)


# ── the reducers: each copies the listed fields of a decoded value and keeps nothing else of it ──
class Document:
    """A document digest. It can be asked for its form and whether it differs from another."""
    __slots__ = ("formed", "__text")

    def __init__(self, value: Any) -> None:
        self.__text = value if isinstance(value, str) else ""
        self.formed = HEX64.fullmatch(self.__text) is not None

    def differs(self, before: Document) -> bool:
        return self.__text != before.__text


class D1Row(NamedTuple):
    number: int                             # its place in the list of D1
    key: Key
    start: str
    ends: Tuple[Optional[int], ...]         # None: no integer


class D1(NamedTuple):
    inputs: Optional[List[Tuple[Optional[str], Optional[str]]]]     # path, sha256
    read: int
    rows: List[D1Row]
    malformed: List[Place]


class Deployment(NamedTuple):
    key: int                                # the index of its key in canonical order
    sequence: Optional[int]
    document: Document


class Look(NamedTuple):
    end: Optional[int]
    failed: bool
    sequence: Optional[int]


class Looks(NamedTuple):
    key: int
    looks: List[Look]


class History(NamedTuple):
    flags: List[bool]
    i: Union[int, str]
    returns: List[int]
    status: str


class T16Cell(NamedTuple):
    arm: str
    row: Optional[str]                      # None: no text
    column: Optional[str]
    over: Optional[str]
    value: Optional[int]                    # None: no integer
    denominator: Optional[int]


class Outcomes(NamedTuple):
    histories: Dict[Key, History]
    cells: List[T16Cell]
    malformed: List[Place]


def asked(holder: Any, key: str, kind: type = object) -> Any:
    if not isinstance(holder, dict) or key not in holder:
        raise Malformed
    value = holder[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise Malformed
    return value


def items(holder: List[Any]) -> Iterator[Any]:
    return (holder[k] for k in range(len(holder)))


def whole(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _d1_row(row: Any, number: int, arms: Sequence[str], stratum: str
            ) -> Union[None, Literal["malformed"], D1Row]:
    try:
        arm = asked(row, "arm", str)
        if arm not in arms or asked(row, "stratum", str) != stratum:
            return None
        return D1Row(number, (asked(row, "unit", int), arm), asked(row, "start", str),
                     tuple(whole(x) for x in items(asked(row, "look_ends", list))))
    except Malformed:
        return BAD


def reduce_d1(value: Any, arms: Sequence[str], stratum: str) -> D1:
    """What the structure needs of the D1 file: the inputs its header names, and the rows of Q."""
    malformed: List[Place] = []
    inputs: Optional[List[Tuple[Optional[str], Optional[str]]]] = None
    rows: List[Any] = []
    try:
        inputs = [(text(x.get("path")), text(x.get("sha256"))) if isinstance(x, dict)
                  else (None, None) for x in items(asked(asked(value, "header"), "inputs", list))]
    except Malformed:
        pass
    if inputs is None or any(None in entry for entry in inputs):
        malformed.append("d1")
    try:
        rows = [_d1_row(row, number, arms, stratum) for number, row in enumerate(
            items(asked(asked(asked(value, "body"), "rows"), "unit-arm", list)))]
    except Malformed:
        malformed.append("d1")
    malformed += [f"d1 {number}" for number, row in enumerate(rows) if row == BAD]
    return D1(inputs, len(rows), [r for r in rows if isinstance(r, D1Row)], malformed)


def reduce_deployment(row: Any, q: Mapping[Key, int]
                      ) -> Union[None, Literal["malformed"], Deployment]:
    try:
        index = q.get((asked(row, "unit", int), asked(row, "arm", str)))
        if index is None:
            return None
        return Deployment(index, whole(asked(asked(row, "receipt"), "sequence")),
                          Document(asked(asked(row, "record"), "document")))
    except Malformed:
        return BAD


def reduce_unit_arm(row: Any, q: Mapping[Key, int]) -> Union[None, Literal["malformed"], Looks]:
    try:
        index = q.get((asked(row, "unit", int), asked(row, "arm", str)))
        if index is None:
            return None
        return Looks(index, [
            Look(whole(asked(x, "end")), asked(x, "failed") is not None,
                 whole(asked(x, "sequence"))) for x in items(asked(row, "looks", list))])
    except Malformed:
        return BAD


def _history(row: Any, arms: Sequence[str], stratum: str
             ) -> Union[None, Literal["malformed"], Tuple[Key, History]]:
    try:
        arm = asked(row, "arm", str)
        if arm not in arms or asked(row, "stratum", str) != stratum:
            return None
        flags = list(items(asked(row, "recovered_at_look", list)))
        if (len(flags) != len(asked(row, "look_ends", list))
                or not all(isinstance(f, bool) for f in flags)):
            raise Malformed
        i = asked(row, "i")
        returns = [whole(x) for x in items(asked(row, "returns", list))]
        if whole(i) is None and text(i) is None or None in returns:
            raise Malformed
        return (asked(row, "unit", int), arm), History(
            flags, i, [x for x in returns if x is not None],
            asked(row, "status_at_the_horizon", str))
    except Malformed:
        return BAD


def _t16_cell(cell: Any, arms: Sequence[str]) -> Union[None, Literal["malformed"], T16Cell]:
    try:
        arm = asked(cell, "arm", str)
        if arm not in arms:
            return None
        return T16Cell(arm, text(asked(cell, "row")), text(asked(cell, "column")),
                       text(asked(cell, "over")), whole(asked(cell, "value")),
                       whole(asked(cell, "denominator")))
    except Malformed:
        return BAD


def reduce_outcomes(value: Any, arms: Sequence[str], stratum: str) -> Outcomes:
    """What an outcome pass alone reads of the D1 file: the flags with the fields rebuilt from
    them, and the cells of T1.6."""
    body = asked(value, "body")
    rows = [_history(row, arms, stratum)
            for row in items(asked(asked(body, "rows"), "unit-arm", list))]
    malformed: List[Place] = [f"d1 {k}" for k, row in enumerate(rows) if row == BAD]
    cells: List[Any] = []
    try:
        cells = [_t16_cell(cell, arms)
                 for cell in items(asked(asked(body, "tables"), "T1.6", list))]
    except Malformed:
        malformed.append("T1.6")
    malformed += [f"T1.6 {k}" for k, cell in enumerate(cells) if cell == BAD]
    return Outcomes(dict(row for row in rows if isinstance(row, tuple)),
                    [c for c in cells if isinstance(c, T16Cell)], malformed)


def parsed(data: bytes) -> Any:
    """The decoded value, for a reducer alone; None, which no reducer takes, for no JSON."""
    try:
        return json.loads(data)
    except ValueError:
        return None


def scan(key: str, data: bytes, reduce: Callable[[Any], Union[None, Literal["malformed"], T]]
         ) -> Tuple[List[Tuple[int, T]], Json]:
    """The selected rows of a file of lines, each with its row number, and its routing totals."""
    kept: List[Tuple[int, T]] = []
    malformed: List[Place] = []
    read = passed = 0
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as lines:
        for number, line in enumerate(lines):
            read += 1
            row = reduce(parsed(line)) if line.endswith(b"\n") else BAD
            if row is None:
                passed += 1
            elif isinstance(row, str):
                malformed.append(f"{key} {number}")
            else:
                kept.append((number, row))
    stop_if("form", malformed)
    return kept, {"read": read, "selected": len(kept), "passed_over": passed}


# ── the structure, S5: rules 6 and 7 ────────────────────────────────────────────────────────
@dataclass(frozen=True)
class UnitArm:
    unit: int
    arm: str
    start: str
    ends: Tuple[int, ...]
    n: int
    changes: List[Tuple[int, int, int]]     # sequence, position, end


def population(p: Json, rows: Sequence[D1Row]) -> List[D1Row]:
    """Rule 6, the population. The rows of Q in canonical order."""
    q = p["population"]
    places: List[Place] = []
    by_arm: Dict[str, List[D1Row]] = {arm: [r for r in rows if r.key[1] == arm]
                                      for arm in q["arms"]}
    units = {arm: {r.key[0] for r in mine} for arm, mine in by_arm.items()}
    for arm, mine in by_arm.items():
        if len(mine) != q["units_per_arm"]:
            places.append(f"rows, {arm}")
        if units[arm] != units[q["arms"][0]]:
            places.append(f"units, {arm}")
    keys: Set[Key] = set()
    starts: Dict[int, str] = {}
    for r in rows:
        if r.key in keys or starts.setdefault(r.key[0], r.start) != r.start:
            places.append(f"d1 {r.number}")
        keys.add(r.key)
    if len({r.start for r in rows}) != q["starts"]:
        places.append("starts")
    stop_if("6", places)
    return [r for arm in q["arms"] for r in sorted(by_arm[arm], key=lambda r: r.key[0])]


def deployed(count: int, rows: Sequence[Tuple[int, Deployment]]) -> List[List[Document]]:
    """Rule 6, the deployments: for each key its documents by sequence."""
    by_key: List[List[Deployment]] = [[] for _ in range(count)]
    for _, d in rows:
        by_key[d.key].append(d)
    places: List[Place] = [
        index for index, mine in enumerate(by_key)
        if not mine or {d.sequence for d in mine} != set(range(1, len(mine) + 1))]
    places += [f"deployments {number}" for number, d in rows if not d.document.formed]
    stop_if("6", places)
    return [[d.document for d in sorted(mine, key=lambda d: d.sequence or 0)] for mine in by_key]


def looks_hold(looks: Sequence[Look], ends: Sequence[Optional[int]], n: int) -> bool:
    """Rule 7 for the one row of a key."""
    mine = [x.end for x in looks if x.end is not None]
    running = 1
    for x in looks:
        running += not x.failed
        if x.sequence != running:
            return False
    return (len(mine) == len(looks) and mine == list(ends) and running == n
            and all(a < b for a, b in zip(mine, mine[1:])))


def structure(p: Json, data: Mapping[str, bytes], fingerprint: str) -> Tuple[List[UnitArm], Json]:
    """The unit-arms of Q with their changes, and the body of the structure file. `fingerprint`:
    the sha256 that identity.json holds for unit_arms."""
    arms, stratum = p["population"]["arms"], p["population"]["stratum"]
    d1 = reduce_d1(parsed(data["d1"]), arms, stratum)
    if d1.inputs is not None:
        at = p["inputs"]["header_cross_check"]["path"]
        if [sha for path, sha in d1.inputs if path == at] != [fingerprint]:
            raise Stop("identity", ["d1"])
    stop_if("form", d1.malformed)
    keys = population(p, d1.rows)
    q = {r.key: index for index, r in enumerate(keys)}

    rows, routing_d = scan("deployments", data["deployments"], lambda x: reduce_deployment(x, q))
    documents = deployed(len(keys), rows)

    looked, routing_u = scan("unit_arms", data["unit_arms"], lambda x: reduce_unit_arm(x, q))
    looks: List[List[List[Look]]] = [[] for _ in keys]
    for _, row in looked:
        looks[row.key].append(row.looks)
    stop_if("7", [index for index, r in enumerate(keys) if len(looks[index]) != 1
                  or not looks_hold(looks[index][0], r.ends, len(documents[index]))])

    made = []
    for index, r in enumerate(keys):
        ends = tuple(end for end in r.ends if end is not None)
        at_sequence = {x.sequence: position for position, x in enumerate(looks[index][0])
                       if not x.failed}
        mine = documents[index]
        changed = [(s, at_sequence[s]) for s in range(2, len(mine) + 1)
                   if mine[s - 1].differs(mine[s - 2])]
        made.append(UnitArm(*r.key, r.start, ends, len(mine),
                            [(s, position, ends[position]) for s, position in changed]))
    return made, {
        "program": "second",
        "routing": {"d1": {"read": d1.read, "selected": len(keys),
                           "passed_over": d1.read - len(d1.rows)},
                    "deployments": routing_d, "unit_arms": routing_u},
        "totals": {"keys": len(made), "deployments": sum(u.n for u in made),
                   "changes": sum(len(u.changes) for u in made)},
        "violations": dict.fromkeys(("form", "identity", "6", "7"), 0),
        "rows": [{"unit": u.unit, "arm": u.arm, "n": u.n, "changes": [list(c) for c in u.changes]}
                 for u in made]}


# ── the outcome, S7: rules 9 to 14 ──────────────────────────────────────────────────────────
def rebuilt(ends: Sequence[int], flags: Sequence[bool]) -> Tuple[Union[int, str], int, List[int],
                                                                 str]:
    """The first recovery, the number of losses, the ends of the returns and the status at the
    horizon, from the flags in order, with a start outside the family."""
    steps = list(zip(ends, [False, *flags], flags))
    gains = [end for end, before, after in steps if after and not before]
    losses = sum(before and not after for _, before, after in steps)
    status = (NEVER if not gains else KEPT if not losses else RETURNED if flags[-1] else LOST)
    return gains[0] if gains else NONE, losses, gains[1:], status


class Unit:
    """A unit-arm with its flags: its cell, and what rules 9 to 11 ask of it."""

    def __init__(self, u: UnitArm, told: History) -> None:
        self.u, self.told = u, told
        self.first, self.losses, self.returns, self.status = rebuilt(u.ends, told.flags)
        flags = told.flags
        first: Tuple[Optional[int], Optional[int], Optional[int]] = (
            u.changes[0] if u.changes else (None, None, None))
        self.sequence, self.position, self.end = first
        self.cell = "z" if self.position is None else {
            (True, True): "a", (True, False): "l", (False, True): "g", (False, False): "b"}[
            flags[self.position], flags[-1]]
        self.in_x = self.cell in ("g", "b") and any(flags)
        self.at_last = self.position == len(flags) - 1

    def early(self) -> bool:
        return any(self.told.flags[:self.position])     # without a change: all of them

    def unexplained(self) -> bool:
        changed = {position for _, position, _ in self.u.changes}
        flags = self.told.flags
        return any(before != after and k not in changed
                   for k, (before, after) in enumerate(zip([False, *flags], flags)))

    def row(self) -> Json:
        return {"unit": self.u.unit, "arm": self.u.arm, "start": self.u.start, "n": self.u.n,
                "sequence": self.sequence, "position": self.position, "end": self.end,
                "cell": self.cell, "in_x": self.in_x, "first_change_is_last_look": self.at_last}


#: The checks that count units: rules 9, 10 and 11.
OF_A_UNIT: Dict[Tuple[str, str], Callable[[Unit], bool]] = {
    ("9", "units with a true flag before the first change, or without a change"): Unit.early,
    ("10", "units with a flag that changes at a look without a change"): Unit.unexplained,
    ("11", "units whose first recovery differs"): lambda u: u.first != u.told.i,
    ("11", "units whose returns differ"): lambda u: u.returns != u.told.returns,
    ("11", "units whose status differs"): lambda u: u.status != u.told.status}


def counts_of(units: Sequence[Unit], first_end: int) -> Dict[str, int]:
    """The counts of an arm that the tables and rules 12 to 14 use."""
    c = {cell: sum(u.cell == cell for u in units) for cell in "zalgb"}
    c["x"] = sum(u.in_x for u in units)
    c["x in b"] = sum(u.in_x and u.cell == "b" for u in units)
    for cell in "ab":
        c[f"last in {cell}"] = sum(u.at_last and u.cell == cell for u in units)
    c["E"] = sum(any(u.told.flags) for u in units)
    c["H"] = sum(u.told.flags[-1] for u in units)
    c["first loss"] = sum(u.losses > 0 for u in units)
    c["at first end"] = sum(u.first == first_end for u in units)
    c["at first end, elsewhere"] = sum(
        u.first == first_end and (u.position != 0 or u.cell not in ("a", "l")) for u in units)
    for status in (NEVER, KEPT, RETURNED, LOST):
        c[status] = sum(u.status == status for u in units)
    c["lost with a return"] = sum(u.status == LOST and bool(u.returns) for u in units)
    return c


def published(c: Mapping[str, int]) -> Dict[str, int]:
    """Rule 12: the counts under their published names."""
    return {"first recovery at 10 episodes": c["at first end"], "ever recovered": c["E"],
            "units with a first loss": c["first loss"], "recovered at the horizon": c["H"],
            **{status: c[status] for status in (KEPT, RETURNED, LOST, NEVER)}}


def identities(c: Mapping[str, int], units: int) -> Dict[str, Tuple[int, int]]:
    """Rule 13: each check with what is computed and its reference."""
    return {
        "z + a + l + g + b": (c["z"] + c["a"] + c["l"] + c["g"] + c["b"], units),
        "a + g": (c["a"] + c["g"], c["H"]),
        "a + l + x": (c["a"] + c["l"] + c["x"], c["E"]),
        "g - l": (c["g"] - c["l"], c["x"] - (c["E"] - c["H"])),
        "units first recovered at 10 whose first change is not at position 0 or that are not in "
        "a or l": (c["at first end, elsewhere"], 0)}


def t16_of(cells: Sequence[T16Cell], units: int, lost_with_a_return: int
           ) -> Tuple[List[Json], Dict[str, Tuple[int, int]]]:
    """Rule 14 for the cells of one arm: the cells it uses, and its checks."""
    used: Dict[str, T16Cell] = {}
    wrong = 0
    for row in dict.fromkeys(c.row for c in cells):
        fit = [c for c in cells if c.row == row and c.column == "units" and c.denominator == units]
        if row is None or len(fit) != 1 or fit[0].value is None or fit[0].over is None:
            wrong += 1
        else:
            used[row] = fit[0]
    wrong += all(c.row != RETURNED for c in cells)
    by_n = sorted((int(m[1]), row) for row in used if (m := RETURNS.fullmatch(row)))

    def value(row: str) -> int:
        return (used[row].value or 0) if row in used else 0

    return [{"arm": used[row].arm, "row": row, "over": used[row].over, "value": used[row].value,
             "denominator": used[row].denominator}
            for row in (RETURNED, *(row for _, row in by_n)) if row in used], {
        "rows of T1.6 without exactly one cell of units over 740": (wrong, 0),
        "sum of the rows returns: n": (sum(value(row) for _, row in by_n), units),
        "units lost at the horizon with a return": (
            lost_with_a_return, sum(value(row) for n, row in by_n if n) - value(RETURNED))}


def cell(row: Json, column: str, value: int, denominator: int) -> Json:
    return {"row": row, "column": column, "value": value, "denominator": denominator,
            "population": "not empty" if denominator else "empty"}


def tables(p: Json, by_arm: Mapping[str, List[Unit]], counts: Mapping[str, Mapping[str, int]],
           checks: Mapping[str, Mapping[Tuple[str, str], Tuple[int, int]]]) -> Json:
    """TQ1 to TQ5, with the rows, the columns and the checks in the order of the protocol."""
    shells, total = p["results"]["tables"], p["population"]["units_per_arm"]
    made: Dict[str, List[Json]] = {f"TQ{k}": [] for k in range(1, 6)}

    def put(table: str, row: Json, values: Mapping[str, int], over: Mapping[str, int]) -> None:
        made[table] += [cell(row, column, values[column], over[denominator])
                        for column, denominator in shells[table]["columns"]]

    for arm, mine in by_arm.items():
        c = counts[arm]
        put("TQ1", {"arm": arm}, {
            **{x: c[x] for x in ("z", "a", "l", "g", "b", "x", "x in b")}, "a + l": c["a"] + c["l"],
            "a + g": c["a"] + c["g"], "g - l": c["g"] - c["l"],
            "first change at the last look, in a": c["last in a"],
            "first change at the last look, in b": c["last in b"]},
            {"units": total, "g + b": c["g"] + c["b"], "a": c["a"], "b": c["b"]})
        placed = 0
        for end in p["looks"]["grid"]:
            here = [u.cell for u in mine if u.end == end]
            placed += len(here)
            put("TQ2", {"arm": arm, "end": end}, {
                "units": len(here), "a + l": sum(x in ("a", "l") for x in here),
                "g + b": sum(x in ("g", "b") for x in here)},
                {"740 - z": total - c["z"], "the units of the row": len(here)})
        if placed != total - c["z"]:
            raise ValueError("TQ2: a first change at an end off the grid")
        for start in sorted({u.u.start for u in mine}):
            here = [u.cell for u in mine if u.u.start == start]
            put("TQ3", {"arm": arm, "start": start},
                {"units": len(here), **{x: here.count(x) for x in "zalgb"}},
                {"740": total, "the units of the row": len(here)})
        lost, back = c[LOST], c["lost with a return"]
        put("TQ4", {"arm": arm}, {"with a return": back, "without a return": lost - back},
            {"the units lost at the horizon": lost})
        for rule, check, _, kind in shells["TQ5"]["checks"]:
            computed, reference = checks[arm][rule, check]
            made["TQ5"].append({
                "row": {"arm": arm, "rule": rule, "check": check}, "computed": computed,
                "reference": reference, "kind": kind, "equal": computed == reference,
                "place": p["published_counts"]["place"] if kind == "published" else None})
    return made


def outcome(p: Json, arms_of_q: Sequence[UnitArm], d1: bytes) -> Json:
    """The body of the result, from a structure that was reproduced and the D1 file."""
    arms, total = p["population"]["arms"], p["population"]["units_per_arm"]
    found = reduce_outcomes(parsed(d1), arms, p["population"]["stratum"])
    stop_if("form", found.malformed)
    units = [Unit(u, found.histories[u.unit, u.arm]) for u in arms_of_q]
    for rule in ("9", "10", "11"):
        stop_if(rule, [index for index, u in enumerate(units)
                       if any(holds(u) for (of, _), holds in OF_A_UNIT.items() if of == rule)])

    by_arm = {arm: [u for u in units if u.u.arm == arm] for arm in arms}
    counts, checks, t16 = {}, {}, []
    for arm, mine in by_arm.items():
        c = counts[arm] = counts_of(mine, p["looks"]["scheduled_ends"][0])
        column = p["published_counts"]["order"].index(arm)
        told = {name: row[column] for name, row in p["published_counts"]["counts"].items()}
        used, of_14 = t16_of([x for x in found.cells if x.arm == arm], total,
                             c["lost with a return"])
        t16 += used
        checks[arm] = {
            **{at: (sum(map(holds, mine)), 0) for at, holds in OF_A_UNIT.items()},
            **{("12", name): (value, told[name]) for name, value in published(c).items()},
            **{("13", name): pair for name, pair in identities(c, total).items()},
            **{("14", name): pair for name, pair in of_14.items()}}
    for rule in ("12", "13", "14"):
        stop_if(rule, [f"{check}, {arm}" for arm in arms
                       for (of, check), (computed, reference) in checks[arm].items()
                       if of == rule and computed != reference])

    def sentence(arm: str) -> str:
        c = counts[arm]
        values = {"arm": arm, "a + l": c["a"] + c["l"], "a + g": c["a"] + c["g"],
                  **{x: c[x] for x in "zlg"}}
        template: str = p["results"]["sentence"]
        return re.sub(r"\{([^}]*)\}", lambda m: str(values[m[1]]), template)

    return {"program": "second", "input_note": p["results"]["privileged_input"],
            "rows": [u.row() for u in units], "tables": tables(p, by_arm, counts, checks),
            "t16": t16, "sentences": [sentence(arm) for arm in arms]}


# ── a pass: its start, its files and its records ────────────────────────────────────────────
@dataclass
class Run:
    root: Path
    protocol: Json
    protocol_sha256: str
    identity: Json
    entry: Json                             # of `passes`
    head: str                               # the commit
    limit_kib: int
    opened: Dict[str, bytes] = field(default_factory=dict)
    regenerated: Optional[Json] = None

    def log(self, name: str) -> str:
        return str(self.protocol["records"]["folder"]) + name

    def write(self, path: str, data: bytes) -> None:
        (self.root / path).write_bytes(data)

    def header(self, path: str, commit: str) -> Json:
        return {"schema_version": self.protocol["results"]["schema_versions"][Path(path).name],
                "protocol_sha256": self.protocol_sha256, "inputs": self.identity["body"]["files"],
                "commit": commit, "tools": {"python": platform.python_version()}}


def git(root: Path, *command: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *command], check=True,
                          capture_output=True).stdout.decode("utf-8")


def _listed(path: str, data: bytes) -> Json:
    return {"path": path, "size": len(data), "sha256": sha256(data)}


def identity_of(p: Json, protocol_sha256: str, data: bytes) -> Json:
    """identity.json, when it has the registered form to the byte."""
    found = json.loads(data)
    header, files = found["header"], found["body"]["files"]
    path = next(x["writes"] for x in p["passes"] if x["pass"] == "identity")
    form = p["results"]["bodies"]["identity.json"]
    pinned = p["inputs"]["files"]
    entries = [{**{x: f[x] for x in ("key", "path", "blob", "size")}, "sha256": own["sha256"]}
               for f, own in zip(pinned, files, strict=True)]
    whole_form = {
        "header": {"schema_version": p["results"]["schema_versions"][Path(path).name],
                   "protocol_sha256": protocol_sha256, "inputs": entries,
                   "commit": header["commit"], "tools": {"python": header["tools"]["python"]}},
        "body": {"label": form["label"], "pinned_commit": p["inputs"]["pinned_commit"],
                 "files": entries}}
    if (data != render(whole_form) or not HEX40.fullmatch(header["commit"])
            or not isinstance(header["tools"]["python"], str)
            or not all(HEX64.fullmatch(e["sha256"]) for e in entries)
            or any(f["sha256"] not in (None, e["sha256"]) for f, e in zip(pinned, entries))):
        raise ValueError("another form")
    return whole_form


def complete(root: Path, p: Json, entry: Json) -> List[str]:
    """The files of a pass of this program, when its completion record lists them all and each is
    as listed."""
    folder, names = p["records"]["folder"], entry["records"]
    record = json.loads((root / folder / names["completion"]).read_bytes())
    files = [_listed(path, (root / path).read_bytes()) for path in sorted(
        [folder + names["run"], folder + names["resources"],
         *([entry["writes"]] if entry["writes"] else [])])]
    if record != {"pass": entry["pass"], "files": files}:
        raise ValueError("another list")
    return [folder + names["completion"], *(f["path"] for f in files)]


def start(root: Path, arguments: Sequence[str]) -> Run:
    """`pass_rules.starts_only_if`, in order. It writes nothing."""
    def committed(paths: Sequence[str]) -> bool:
        return set(git(root, "ls-files", "-z", "--", *paths).split("\0")) >= set(paths)

    try:
        data = (root / PROTOCOL).read_bytes()
        p = json.loads(data)
    except (OSError, ValueError):
        raise Refused("protocol.json cannot be read") from None
    own = {x["pass"]: x for x in p["passes"] if x["program"] == p["programs"]["second"]}
    if len(arguments) != 1 or arguments[0] not in own:
        raise Refused("the argument is not the name of one pass of this program")
    entry = own[arguments[0]]

    soft = resource.getrlimit(resource.RLIMIT_AS)[0]
    if (soft == resource.RLIM_INFINITY
            or soft > 1024 * p["resource_limits"]["address_space_kib"]):
        raise Refused("the address-space limit is not set or is above the registered one")
    try:
        head = git(root, "rev-parse", "--verify", "HEAD").strip()
        clean = not git(root, "status", "--porcelain", "--untracked-files=all")
        whole_tree = committed([p["programs"]["second"], PROTOCOL, *entry["reads"]])
    except (OSError, subprocess.CalledProcessError):
        raise Refused("git does not answer for the repository") from None
    if not clean or not whole_tree:
        raise Refused("the working tree is not clean, or a file the pass reads is not committed")

    run = Run(root, p, sha256(data), {}, entry, head, soft // 1024)
    mine = [run.log(x) for x in (*entry["records"].values(), f"{entry['pass']}.failure.json",
                                 f"{entry['pass']}.differs.json")]
    if any(os.path.lexists(root / x) for x in (*mine, *filter(None, [entry["writes"]]))):
        raise Refused("a record of the pass or the file it writes exists")

    path = next(x["writes"] for x in p["passes"] if x["pass"] == "identity")
    try:
        run.identity = identity_of(p, run.protocol_sha256, (root / path).read_bytes())
        before = [path]
        for name in entry["after"]:
            if name != "identity":
                before += complete(root, p, own[name])
        if not committed(before):
            raise ValueError("not committed")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise Refused("a pass that must come before is not complete") from None
    return run


def _first_commit(run: Run, data: bytes) -> str:
    """The commit in the header of a committed file of this program; "" where it has none, or
    where the program, the protocol or the identity record were not at it what they are now."""
    try:
        commit: str = json.loads(data)["header"]["commit"]
        controls = [run.protocol["programs"]["second"],
                    *run.protocol["pass_rules"]["control_records"]]
        if not HEX40.fullmatch(commit):
            return ""
        at = {line.split("\t")[1]: line.split("\t")[0].split(" ")[2] for line in
              git(run.root, "ls-tree", "-z", commit, "--", *controls).split("\0") if line}
        same = at == {path: git_blob((run.root / path).read_bytes()) for path in controls}
        return commit if same else ""
    except (ValueError, KeyError, TypeError, subprocess.CalledProcessError):
        return ""


def make(run: Run) -> bytes:
    """The file of the pass, in memory."""
    p, entry = run.protocol, run.entry
    for path in entry["reads"]:
        run.opened[path] = (run.root / path).read_bytes()
    inputs = [f for f in run.identity["body"]["files"] if f["path"] in run.opened]
    data = {f["key"]: run.opened[f["path"]] for f in inputs}
    own = [path for path in entry["reads"] if path not in {f["path"] for f in inputs}]
    commits = {path: _first_commit(run, run.opened[path]) for path in own}
    stop_if("identity", [
        *(f["key"] for f in inputs
          if (len(data[f["key"]]), sha256(data[f["key"]])) != (f["size"], f["sha256"])),
        *(path for path in own if not commits[path])])

    fingerprint = next(f["sha256"] for f in inputs if f["key"] == "unit_arms")
    arms_of_q, body = structure(p, data, fingerprint)
    target = entry["writes"] or entry["regenerates"]
    of_structure = next(x["writes"] for x in p["passes"] if x["pass"] == "structure_audit")
    if target != of_structure:
        again = render({"header": run.header(of_structure, commits[of_structure]), "body": body})
        if again != run.opened[of_structure]:
            raise Stop("structure_first", [of_structure])
        body = outcome(p, arms_of_q, data["d1"])
    return render({"header": run.header(target, commits.get(target, run.head)), "body": body})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _told(error: BaseException) -> Tuple[str, str]:
    """An exception by its type and the last place in this code; its text can quote a value."""
    lines = [f.lineno for f in traceback.extract_tb(error.__traceback__)
             if Path(f.filename).name == Path(__file__).name]
    return type(error).__name__, f"{Path(__file__).name}:{lines[-1] if lines else 0}"


def conduct(run: Run) -> int:
    """The pass after its start, with its records."""
    entry, name = run.entry, run.entry["pass"]
    began, processor, since = time.monotonic(), sum(os.times()[:4]), _now()
    names = {kind: run.log(x) for kind, x in entry["records"].items()}
    (run.root / run.log("")).mkdir(parents=True, exist_ok=True)

    def record(end: Optional[str], code: Optional[int]) -> bytes:
        return render({
            "pass": name, "command": entry["command"], "commit": run.head,
            "inputs": [_listed(path, data) for path, data in run.opened.items()],
            "start": since, "end": end, "exit_code": code, "regenerated": run.regenerated})

    run.write(names["run"], record(None, None))
    failure: Optional[Json] = None
    made = b""
    try:
        made = make(run)
        if entry["writes"]:
            run.write(entry["writes"], made)
        else:
            path = entry["regenerates"]
            equal = made == run.opened[path]
            run.regenerated = {**_listed(path, made), "equal": equal}
            if not equal:
                run.write(run.log(f"{name}.differs.json"), made)
                raise Stop("regeneration", [path])
    except Stop as stop:
        failure = {"pass": name, "rule": stop.rule, "count": len(stop.places),
                   "places": stop.places[:20]}
    except BaseException as error:
        kind, place = _told(error)
        failure = {"pass": name, "error": kind, "count": 1, "places": [place]}
    if failure and entry["writes"]:
        (run.root / entry["writes"]).unlink(missing_ok=True)

    code = 1 if failure else 0
    written = {names["run"]: record(_now(), code), names["resources"]: render({
        "pass": name, "wall_seconds": round(time.monotonic() - began, 3),
        "processor_seconds": round(sum(os.times()[:4]) - processor, 3),
        "peak_resident_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "address_space_limit_kib": run.limit_kib})}
    for path, data in written.items():
        run.write(path, data)
    if failure:
        run.write(run.log(f"{name}.failure.json"), render(failure))
    else:
        if entry["writes"]:
            written[entry["writes"]] = made
        run.write(names["completion"], render({
            "pass": name, "files": [_listed(path, written[path]) for path in sorted(written)]}))
    return code


def main(arguments: Sequence[str], root: Path = ROOT) -> int:
    try:
        run = start(root, arguments)
    except Refused as refused:
        print(f"not started: {refused}", file=sys.stderr)
        return 2
    except Exception as error:
        print("not started: {} at {}".format(*_told(error)), file=sys.stderr)
        return 2
    try:
        code = conduct(run)
    except Exception as error:              # a record that could not be written
        print("{}: {} at {}".format(run.entry["pass"], *_told(error)), file=sys.stderr)
        code = 1
    print(f"{run.entry['pass']}: exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
