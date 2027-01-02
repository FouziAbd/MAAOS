"""T16A-Q1, the primary program: the family status of the structure after the first adopted change
against the horizon, in the stored units of T15 final (docs/decisions/T16A_Q1_FIRST_ADOPTION.md).

    ulimit -v 4000000; python -B tests/t16a_q1.py <pass>

The passes are `identity`, `structure_primary`, `outcome_primary` and their regenerations. What they
read, check and write, and every number they check against, is in
docs/thesis/results/t16a_q1/protocol.json. A change is here a deployment with `change` events, and
its look is the one its events name.

Each `reduce_*` copies the fields that the protocol lists for its step out of one decoded value. No
other function receives a decoded value of a stored file. A failure names a rule and places, never a
value."""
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
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (Any, Callable, Container, Dict, Iterable, Iterator, List, Optional, Sequence,
                    Set, Tuple)

Json = Dict[str, Any]
Key = Tuple[int, str]
#: A computed number and what it must equal, by arm and by the text of the check.
Checks = Dict[Tuple[str, str], Tuple[int, int]]

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = "docs/thesis/results/t16a_q1/protocol.json"
HEADER = ("schema_version", "protocol_sha256", "inputs", "commit", "tools")
NONE = "n/a"
NEVER, KEPT = "never recovered", "recovered and never lost"
RETURNED, LOST = "recovered after a return", "lost and not returned"
COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
RETURNS = re.compile(r"returns: (0|[1-9][0-9]*)")
#: The form of a schema version of T16A. No other text of a copied header may look like a path.
SCHEMA = re.compile(r"[A-Za-z0-9_.-]+/[0-9]+")
SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class Refused(Exception):
    """The pass does not start. The text names the condition."""


class Malformed(Exception):
    """A listed field that is missing, or holds a container of another type."""


class Stop(Exception):
    """A violation of `rule`, with one place for each time it is broken."""

    def __init__(self, rule: str, places: Sequence[str]) -> None:
        super().__init__(rule)
        self.rule, self.places = rule, list(places)


def check(rule: str, places: Sequence[str]) -> None:
    if places:
        raise Stop(rule, places)


def render(value: Any) -> bytes:
    """The one form of every file of this part."""
    return (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + "\n").encode("ascii")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ── the reducers ──────────────────────────────────────────────────────────────────────────────

def decoded(data: bytes) -> Json:
    """A stored text that is one JSON object. Its value goes to a reducer and nowhere else."""
    try:
        value = json.loads(data)
    except ValueError:
        raise Malformed from None
    if not isinstance(value, dict):
        raise Malformed
    return value


def part(value: Any, *way: str) -> Any:
    for name in way:
        if not isinstance(value, dict) or name not in value:
            raise Malformed
        value = value[name]
    return value


def a_list(value: Any) -> Any:
    if not isinstance(value, list):
        raise Malformed
    return value


def scalar(value: Any) -> Any:
    """A value of any scalar type: whether it is the right one is for the rule that names it."""
    if isinstance(value, (dict, list)):
        raise Malformed
    return value


def typed(value: Any, kind: type) -> Any:
    if type(value) is not kind:
        raise Malformed
    return value


def is_digest(text: str) -> bool:
    return DIGEST.fullmatch(text) is not None


@dataclass
class Row:
    """A row of Q in the D1 file: for each flag only whether it is a boolean."""

    place: int
    unit: int
    arm: str
    start: str
    ends: List[Any]
    booleans: List[bool]


@dataclass
class Reduced:
    """A reduced file. `malformed`: the places where it has not its form."""

    header: Json = field(default_factory=dict)
    rows: List[Any] = field(default_factory=list)
    cells: List[Json] = field(default_factory=list)
    malformed: List[str] = field(default_factory=list)
    read: int = 0
    passed_over: int = 0

    def routing(self) -> Dict[str, int]:
        return {"read": self.read, "selected": len(self.rows), "passed_over": self.passed_over}


def _of_q(row: Any, arms: Container[str], stratum: str) -> Optional[str]:
    """The arm of a row of the D1 file that is in Q."""
    arm: str = typed(part(row, "arm"), str)
    return arm if arm in arms and typed(part(row, "stratum"), str) == stratum else None


def reduce_d1(raw: Any, arms: Container[str], stratum: str) -> Reduced:
    """What every pass reads of the D1 file. No flag is used here: of an element of
    `recovered_at_look` only its type is asked."""
    made = Reduced()
    for name in HEADER:
        try:
            made.header[name] = json.loads(json.dumps(part(raw, "header", name)))
        except Malformed:
            made.malformed.append(f"d1 header, {name}")
    try:
        rows = a_list(part(raw, "body", "rows", "unit-arm"))
    except Malformed:
        made.malformed.append("d1 rows")
        return made
    for place, row in enumerate(rows):
        made.read += 1
        try:
            arm = _of_q(row, arms, stratum)
            if arm is None:
                made.passed_over += 1
                continue
            made.rows.append(Row(
                place, typed(part(row, "unit"), int), arm, typed(part(row, "start"), str),
                [scalar(x) for x in a_list(part(row, "look_ends"))],
                [isinstance(x, bool) for x in a_list(part(row, "recovered_at_look"))]))
        except Malformed:
            made.malformed.append(f"d1 {place}")
    return made


def reduce_outcome(raw: Any, arms: Container[str], stratum: str) -> Reduced:
    """What an outcome pass reads of the D1 file beyond that, once the structure is reproduced."""
    made = Reduced()
    for place, row in enumerate(part(raw, "body", "rows", "unit-arm")):
        arm = _of_q(row, arms, stratum)
        if arm is None:
            continue
        try:
            i = part(row, "i")
            made.rows.append({
                "unit": part(row, "unit"), "arm": arm,
                "flags": [bool(x) for x in part(row, "recovered_at_look")],
                "i": i if type(i) is int else typed(i, str),
                "returns": [typed(x, int) for x in a_list(part(row, "returns"))],
                "status": typed(part(row, "status_at_the_horizon"), str)})
        except Malformed:
            made.malformed.append(f"d1 {place}")
    try:
        cells = a_list(part(raw, "body", "tables", "T1.6"))
    except Malformed:
        made.malformed.append("d1 T1.6")
        return made
    for place, cell in enumerate(cells):
        try:
            arm = typed(part(cell, "arm"), str)
            if arm in arms:
                made.cells.append({"arm": arm, **{name: scalar(part(cell, name)) for name in (
                    "row", "column", "over", "value", "denominator")}})
        except Malformed:
            made.malformed.append(f"d1 T1.6 {place}")
    return made


@dataclass
class Deployment:
    """A row of Q in the deployments. `bodies`: for each element its kind and its look: "change" or
    "status", "digest" for a text of that form at the end, and another word for anything else."""

    key: Key
    sequence: Any
    bodies: List[Tuple[str, Any]]
    place: int = -1


def reduce_deployment(raw: Any, keys: Container[Key]) -> Optional[Deployment]:
    """A row of the deployments, or None for one whose key is not in Q."""
    key = (typed(part(raw, "unit"), int), typed(part(raw, "arm"), str))
    if key not in keys:
        return None
    sequence, stored = scalar(part(raw, "receipt", "sequence")), a_list(part(raw, "bodies"))
    last, bodies = len(stored) - 1, []
    for place, body in enumerate(stored):
        kind, look = "other", None
        if isinstance(body, dict):
            kind = body["kind"] if "kind" in body else "other"
            if kind in ("change", "status"):
                look = scalar(part(body, "look"))
            else:
                kind = "other"
        elif isinstance(body, str) and place == last and is_digest(body):
            kind = "digest"
        bodies.append((kind, look))
    return Deployment(key, sequence, bodies)


def reduce_deployments(data: bytes, keys: Container[Key]) -> Reduced:
    made = Reduced()
    with gzip.open(io.BytesIO(data)) as lines:
        for place, line in enumerate(lines):
            made.read += 1
            try:
                if not line.endswith(b"\n"):
                    raise Malformed
                found = reduce_deployment(decoded(line), keys)
            except Malformed:
                made.malformed.append(f"deployments {place}")
                continue
            if found is None:
                made.passed_over += 1
            else:
                found.place = place
                made.rows.append(found)
    return made


# ── the structure: rules 1 to 5 ───────────────────────────────────────────────────────────────

def integer(value: Any) -> bool:
    return type(value) is int


def increasing(values: Sequence[int]) -> bool:
    return all(a < b for a, b in zip(values, values[1:]))


def differing(files: Sequence[Json], data: Dict[str, bytes]) -> List[str]:
    """Where the given inputs are not the ones that the identity pass saw."""
    return [f"{x['key']}, {name}" for x in files if x["key"] in data
            for name, value in (("size", len(data[x["key"]])), ("sha256", sha256(data[x["key"]])))
            if value != x[name]]


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for x in value:
            yield from _texts(x)
        if isinstance(value, dict):
            yield from _texts(list(value.values()))


def _relative(path: Any) -> bool:
    return isinstance(path, str) and all(map(SEGMENT.fullmatch, path.split("/")))


def _may_name_a_machine(name: str, value: Any) -> bool:
    """Whether a header entry holds a text, a key included, with a sign of a path. The relative
    `path` of an entry of `inputs` and a schema version are the two exceptions."""
    if name == "schema_version" and isinstance(value, str) and SCHEMA.fullmatch(value):
        return False
    if name == "inputs" and isinstance(value, list):
        value = [{k: v for k, v in x.items() if k != "path" or not _relative(v)}
                 if isinstance(x, dict) else x for x in value]
    return any(set(text) & set("/\\~") for text in _texts(value))


def header_places(p: Json, files: Sequence[Json], header: Json) -> List[str]:
    """The cross-check of the D1 file with the identity of unit_arms, and the paths of a machine."""
    rule, inputs = p["inputs"]["header_cross_check"], header.get("inputs")
    found = [x for x in (inputs if isinstance(inputs, list) else [])
             if isinstance(x, dict) and x.get("path") == rule["path"]]
    wanted = [x["sha256"] for x in files if x["path"] == rule["path"]]
    places = [] if [x.get("sha256") for x in found] == wanted else ["d1 header, unit_arms"]
    return places + [f"d1 header, {name}: a path" for name in HEADER
                     if _may_name_a_machine(name, header.get(name))]


def rule_1(p: Json, rows: Sequence[Row]) -> List[str]:
    population, arms = p["population"], p["population"]["arms"]
    held = Counter(r.arm for r in rows)
    places = [f"rows, {arm}" for arm in arms if held[arm] != population["units_per_arm"]]
    under: Dict[int, Set[str]] = {}
    first: Dict[int, Row] = {}
    for r in rows:
        if r.arm in under.setdefault(r.unit, set()):
            places.append(f"a key twice, d1 {r.place}")
        under[r.unit].add(r.arm)
        if first.setdefault(r.unit, r).start != r.start:
            places.append(f"another start, d1 {r.place}")
    places += [f"a unit not under every arm, d1 {first[unit].place}"
               for unit, some in under.items() if len(some) != len(arms)]
    return places + ["starts"] * (len({r.start for r in rows}) != population["starts"])


def rule_2(p: Json, rows: Sequence[Row]) -> List[str]:
    looks = p["looks"]

    def holds(r: Row) -> bool:
        return (all(map(integer, r.ends)) and increasing(r.ends)
                and r.ends[-1:] == [looks["horizon"]]
                and set(looks["scheduled_ends"]) <= set(r.ends) <= set(looks["grid"])
                and len(r.booleans) == len(r.ends) and all(r.booleans))

    return [f"key {k}" for k, r in enumerate(rows) if not holds(r)]


def rule_3(held: Sequence[List[Deployment]]) -> List[str]:
    return [f"key {k}" for k, some in enumerate(held)
            if not some or not all(integer(d.sequence) for d in some)
            or sorted(d.sequence for d in some) != list(range(1, len(some) + 1))]


def rule_4(held: Sequence[List[Deployment]]) -> List[str]:
    def holds(d: Deployment) -> bool:
        kinds = [kind for kind, _ in d.bodies]
        if d.sequence == 1:
            return not kinds
        return kinds == ["change", "status"] * (len(kinds) // 2) + ["digest"]

    return [f"deployments {d.place}" for some in held for d in some if not holds(d)]


def rule_5(held: Sequence[List[Deployment]], rows: Sequence[Row]) -> List[str]:
    places = []
    for k, (some, r) in enumerate(zip(held, rows, strict=True)):
        before = -1
        for d in some:
            looks = [look for kind, look in d.bodies if kind != "digest"]
            if not looks:
                continue
            if not all(map(integer, looks)) or not 0 <= looks[0] < len(r.ends) \
                    or len(set(looks)) != 1:
                places.append(f"deployments {d.place}")
            else:
                if looks[0] <= before:
                    places.append(f"deployments {d.place}")
                before = looks[0]
        if len(some) - 1 > len(r.ends):
            places.append(f"key {k}")
    return places


def structure(p: Json, files: Sequence[Json], data: Dict[str, bytes]) -> Tuple[Json, List[Row]]:
    """The body of structure_primary.json and the rows of Q, both in canonical order. `files`: the
    identities of the inputs; `data`: the bytes of the two inputs of the primary, by key."""
    population = p["population"]
    arms: List[str] = population["arms"]
    check("identity", differing(files, data))
    try:
        d1 = reduce_d1(decoded(data["d1"]), arms, population["stratum"])
    except Malformed:
        raise Stop("form", ["d1"]) from None
    check("identity", header_places(p, files, d1.header))
    check("form", d1.malformed)
    check("1", rule_1(p, d1.rows))
    rows = sorted(d1.rows, key=lambda r: (arms.index(r.arm), r.unit))
    check("2", rule_2(p, rows))

    by_key: Dict[Key, List[Deployment]] = {(r.unit, r.arm): [] for r in rows}
    deployments = reduce_deployments(data["deployments"], by_key)
    check("form", deployments.malformed)
    for d in deployments.rows:
        by_key[d.key].append(d)
    held = list(by_key.values())
    check("3", rule_3(held))
    for some in held:
        some.sort(key=lambda d: d.sequence)
    check("4", rule_4(held))
    check("5", rule_5(held, rows))

    made = [{"unit": r.unit, "arm": r.arm, "n": len(some), "changes": [
        [d.sequence, d.bodies[0][1], r.ends[d.bodies[0][1]]] for d in some if len(d.bodies) > 1]}
        for r, some in zip(rows, held, strict=True)]
    return {
        "program": "primary", "d1_header": d1.header, "rows": made,
        "routing": {"d1": d1.routing(), "deployments": deployments.routing()},
        "totals": {"keys": len(made), "deployments": sum(x["n"] for x in made),
                   "changes": sum(len(x["changes"]) for x in made)},
        "violations": dict.fromkeys(("form", "identity", "1", "2", "3", "4", "5"), 0)}, rows


# ── the outcome: rules 9 to 14 and the tables ─────────────────────────────────────────────────

@dataclass
class Unit:
    """A unit-arm with its ordered flags. `stored`: what its row says of i, returns and status."""

    index: int
    row: Row
    n: int
    changes: List[List[int]]
    flags: List[bool]
    stored: Tuple[Any, List[int], str]

    def __post_init__(self) -> None:
        steps = list(enumerate(zip([False, *self.flags], self.flags)))
        up = [k for k, (before, after) in steps if after and not before]
        self.moves = [k for k, (before, after) in steps if after != before]
        self.recovered, self.at_horizon = bool(up), self.flags[-1]
        self.lost = len(self.moves) > len(up)
        self.i: Any = self.row.ends[up[0]] if up else NONE
        self.returns: List[int] = [self.row.ends[k] for k in up[1:]]
        self.status = (NEVER if not up else KEPT if not self.lost
                       else RETURNED if self.at_horizon else LOST)
        self.first: Optional[List[int]] = self.changes[0] if self.changes else None
        self.cell = "z"
        if self.first is not None:
            self.cell = {(True, True): "a", (True, False): "l", (False, True): "g",
                         (False, False): "b"}[self.flags[self.first[1]], self.at_horizon]
        self.in_x = self.cell in ("g", "b") and self.recovered
        self.at_last_look = self.first is not None and self.first[1] == len(self.flags) - 1


#: The checks of rules 9 to 11: whether a unit breaks them.
OF_A_UNIT: Dict[Tuple[str, str], Callable[[Unit], bool]] = {
    ("9", "units with a true flag before the first change, or without a change"):
        lambda u: any(u.flags if u.first is None else u.flags[:u.first[1]]),
    ("10", "units with a flag that changes at a look without a change"):
        lambda u: not set(u.moves) <= {position for _, position, _ in u.changes},
    ("11", "units whose first recovery differs"): lambda u: u.i != u.stored[0],
    ("11", "units whose returns differ"): lambda u: u.returns != u.stored[1],
    ("11", "units whose status differs"): lambda u: u.status != u.stored[2]}


def counts_of(units: Sequence[Unit], first_end: int) -> Dict[str, int]:
    """The counts of one arm. `first_end`: the end of the first scheduled look."""
    def number(holds: Callable[[Unit], bool]) -> int:
        return sum(map(holds, units))

    n = {cell: number(lambda u: u.cell == cell) for cell in "zalgb"}
    return {
        **n, "units": len(units), "a + l": n["a"] + n["l"], "a + g": n["a"] + n["g"],
        "g - l": n["g"] - n["l"], "g + b": n["g"] + n["b"], "x": number(lambda u: u.in_x),
        "x in b": number(lambda u: u.in_x and u.cell == "b"),
        "first change at the last look, in a": number(lambda u: u.at_last_look and u.cell == "a"),
        "first change at the last look, in b": number(lambda u: u.at_last_look and u.cell == "b"),
        "E": number(lambda u: u.recovered), "H": number(lambda u: u.at_horizon),
        "misplaced": number(lambda u: u.i == first_end and (
            u.first is None or u.first[1] != 0 or u.cell not in ("a", "l"))),
        "lost with a return": number(lambda u: u.status == LOST and bool(u.returns)),
        "first recovery at 10 episodes": number(lambda u: u.i == first_end),
        "ever recovered": number(lambda u: u.recovered),
        "units with a first loss": number(lambda u: u.lost),
        "recovered at the horizon": number(lambda u: u.at_horizon),
        **{status: number(lambda u: u.status == status)
           for status in (KEPT, RETURNED, LOST, NEVER)}}


def rule_12(p: Json, arm: str, n: Dict[str, int]) -> Checks:
    published = p["published_counts"]
    at = published["order"].index(arm)
    return {("12", name): (n[name], some[at]) for name, some in published["counts"].items()}


def rule_13(per_arm: int, n: Dict[str, int]) -> Checks:
    return {
        ("13", "z + a + l + g + b"): (n["z"] + n["a"] + n["l"] + n["g"] + n["b"], per_arm),
        ("13", "a + g"): (n["a"] + n["g"], n["H"]),
        ("13", "a + l + x"): (n["a"] + n["l"] + n["x"], n["E"]),
        ("13", "g - l"): (n["g"] - n["l"], n["x"] - (n["E"] - n["H"])),
        ("13", "units first recovered at 10 whose first change is not at position 0 or that are "
               "not in a or l"): (n["misplaced"], 0)}


def rule_14(per_arm: int, n: Dict[str, int], cells: Sequence[Json]) -> Tuple[Checks, List[Json]]:
    """The checks on the cells of T1.6 of one arm, and the cells used, in the order of `t16`. A row
    "recovered after a return" that is absent is a row without its cell."""
    found: Dict[Any, List[Json]] = {RETURNED: []}
    for c in cells:
        some = found.setdefault(c["row"], [])
        if c["column"] == "units" and integer(c["denominator"]) and c["denominator"] == per_arm:
            some.append(c)
    used = {row: some[0] for row, some in found.items()
            if isinstance(row, str) and len(some) == 1 and integer(some[0]["value"])}
    returns = {int(m[1]): used[row] for row in used if (m := RETURNS.fullmatch(row))}
    again = used[RETURNED]["value"] if RETURNED in used else 0
    chosen = [used[RETURNED]] if RETURNED in used else []
    return {
        ("14", "rows of T1.6 without exactly one cell of units over 740"):
            (len(found) - len(used), 0),
        ("14", "sum of the rows returns: n"):
            (sum(c["value"] for c in returns.values()), per_arm),
        ("14", "units lost at the horizon with a return"):
            (n["lost with a return"],
             sum(c["value"] for k, c in returns.items() if k >= 1) - again),
    }, [{name: c[name] for name in ("arm", "row", "over", "value", "denominator")}
        for c in [*chosen, *(returns[k] for k in sorted(returns))]]


def cells_of(columns: Iterable[Sequence[str]], row: Json, n: Dict[str, int]) -> List[Json]:
    return [{"row": row, "column": column, "value": n[column], "denominator": n[over],
             "population": "not empty" if n[over] else "empty"} for column, over in columns]


def tables(p: Json, by_arm: Dict[str, List[Unit]], counts: Dict[str, Dict[str, int]],
           checks: Dict[str, Checks]) -> Json:
    form = p["results"]["tables"]
    made: Dict[str, List[Json]] = {f"TQ{k}": [] for k in range(1, 6)}
    for arm, units in by_arm.items():
        n = counts[arm]

        def put(table: str, row: Json, holds: Callable[[Unit], bool]) -> None:
            """The cells of the units of the arm for which `holds`."""
            here = Counter(u.cell for u in units if holds(u))
            size = sum(here.values())
            made[table] += cells_of(form[table]["columns"], row, {
                **{cell: here[cell] for cell in "zalgb"}, "units": size,
                "the units of the row": size, "740": n["units"], "740 - z": n["units"] - n["z"],
                "a + l": here["a"] + here["l"], "g + b": here["g"] + here["b"]})

        made["TQ1"] += cells_of(form["TQ1"]["columns"], {"arm": arm}, n)
        for end in p["looks"]["grid"]:
            put("TQ2", {"arm": arm, "end": end},
                lambda u: u.first is not None and u.first[2] == end)
        for start in sorted({u.row.start for u in units}):
            put("TQ3", {"arm": arm, "start": start}, lambda u: u.row.start == start)
        made["TQ4"] += cells_of(form["TQ4"]["columns"], {"arm": arm}, {
            "with a return": n["lost with a return"],
            "without a return": n[LOST] - n["lost with a return"],
            "the units lost at the horizon": n[LOST]})
        for rule, name, _, kind in form["TQ5"]["checks"]:
            computed, reference = checks[arm][rule, name]
            made["TQ5"].append({
                "row": {"arm": arm, "rule": rule, "check": name}, "computed": computed,
                "reference": reference, "kind": kind, "equal": computed == reference,
                "place": p["published_counts"]["place"] if kind == "published" else None})
    return made


def outcome(p: Json, d1: bytes, body: Json, rows: Sequence[Row]) -> Json:
    """The body of q1_first_adoption.json, from the D1 file and the structure already reproduced."""
    population = p["population"]
    arms, per_arm = population["arms"], population["units_per_arm"]
    found = reduce_outcome(decoded(d1), arms, population["stratum"])
    check("form", found.malformed)
    of = {(x["unit"], x["arm"]): x for x in found.rows}
    units = []
    for index, (r, x) in enumerate(zip(rows, body["rows"], strict=True)):
        says = of[r.unit, r.arm]
        units.append(Unit(index, r, x["n"], x["changes"], says["flags"],
                          (says["i"], says["returns"], says["status"])))
    by_arm = {arm: [u for u in units if u.row.arm == arm] for arm in arms}

    checks: Dict[str, Checks] = {arm: {} for arm in arms}
    for rule in ("9", "10", "11"):
        mine = {name: breaks for name, breaks in OF_A_UNIT.items() if name[0] == rule}
        check(rule, [f"key {u.index}" for breaks in mine.values() for u in units if breaks(u)])
        for arm in arms:
            checks[arm].update({name: (sum(map(breaks, by_arm[arm])), 0)
                                for name, breaks in mine.items()})

    def compared(rule: str, some: Dict[str, Checks]) -> None:
        check(rule, [f"{name}, {arm}" for arm in arms
                     for (_, name), (computed, reference) in some[arm].items()
                     if computed != reference])
        for arm in arms:
            checks[arm].update(some[arm])

    first_end = p["looks"]["scheduled_ends"][0]
    counts = {arm: counts_of(by_arm[arm], first_end) for arm in arms}
    compared("12", {arm: rule_12(p, arm, counts[arm]) for arm in arms})
    compared("13", {arm: rule_13(per_arm, counts[arm]) for arm in arms})
    last = {arm: rule_14(per_arm, counts[arm], [c for c in found.cells if c["arm"] == arm])
            for arm in arms}
    compared("14", {arm: some for arm, (some, _) in last.items()})
    return {
        "program": "primary", "input_note": p["results"]["privileged_input"],
        "rows": [{
            "unit": u.row.unit, "arm": u.row.arm, "start": u.row.start, "n": u.n,
            **dict(zip(("sequence", "position", "end"), u.first or (None, None, None))),
            "cell": u.cell, "in_x": u.in_x, "first_change_is_last_look": u.at_last_look}
            for u in units],
        "tables": tables(p, by_arm, counts, checks),
        "t16": [c for arm in arms for c in last[arm][1]],
        "sentences": [p["results"]["sentence"].format_map({"arm": arm, **counts[arm]})
                      for arm in arms]}


# ── the passes ────────────────────────────────────────────────────────────────────────────────

def git(root: Path, *words: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *words], check=True,
                          capture_output=True, text=True).stdout


def named(root: Path, commit: str, path: str) -> Tuple[Any, Any]:
    """The blob and the size that Git names for a path at a commit, or None for both."""
    try:
        said = git(root, "ls-tree", "-l", commit, "--", path)
        kind, found, size = said.split("\t")[0].split()[1:]
        return (found, int(size)) if kind == "blob" else (None, None)
    except (subprocess.CalledProcessError, ValueError):
        return None, None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Run:
    """One pass. Made only when every condition of pass_rules.starts_only_if holds; until `start`
    nothing is written."""

    def __init__(self, root: Path, words: Sequence[str]) -> None:
        self.root, self.began = root, (time.monotonic(), sum(os.times()[:4]))
        self.program = Path(__file__).resolve().relative_to(ROOT).as_posix()
        text = (root / PROTOCOL).read_bytes()
        self.p: Json = json.loads(text)
        self.protocol_sha256 = sha256(text)
        self.passes: Dict[str, Json] = {x["pass"]: x for x in self.p["passes"]}
        if len(words) != 1 or self.passes.get(words[0], {}).get("program") != self.program:
            raise Refused("the command names no pass of this program")
        self.name = words[0]
        self.x = self.passes[self.name]
        self.logs: str = self.p["records"]["folder"]
        self.inputs: List[Json] = []
        self.regenerated: Optional[Json] = None

        self.limit = resource.getrlimit(resource.RLIMIT_AS)[0]
        most = 1024 * self.p["resource_limits"]["address_space_kib"]
        if self.limit == resource.RLIM_INFINITY or self.limit > most:
            raise Refused("the address-space limit is not set, or is above the registered one")
        if git(root, "status", "--porcelain", "--untracked-files=all"):
            raise Refused("the working tree is not clean")
        mine = [*(self.logs + x for x in self.x["records"].values()),
                *(f"{self.logs}{self.name}.{x}.json" for x in ("failure", "differs")),
                *filter(None, [self.x["writes"]])]
        if any(os.path.lexists(root / x) for x in mine):
            raise Refused("a record of this pass, or the file it writes, exists")
        if self.name == "identity":
            if self.p["records"]["rehearsal"]["required"] and not self._holds(self._rehearsed):
                raise Refused("the rehearsal is absent, not complete, or of other programs")
        else:
            if not self._holds(self._identified):
                raise Refused("the pass identity is not complete")
            for name in self.x["after"]:
                if name != "identity" and not self._holds(lambda: self._completed(name)):
                    raise Refused(f"the pass {name} is not complete")
        self.commit = git(root, "rev-parse", "HEAD").strip()

    @staticmethod
    def _holds(condition: Callable[[], bool]) -> bool:
        try:
            return condition()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def _json(self, path: str) -> Any:
        return json.loads((self.root / path).read_bytes())

    def _rehearsed(self) -> bool:
        said = self._json(self.p["records"]["rehearsal"]["file"])
        left = {x["pass"]: x for x in said["passes"]}
        return (said["complete"] is True
                and {x["path"]: x["blob"] for x in said["programs"]} == {
                    path: blob((self.root / path).read_bytes()) for path in (
                        self.p["programs"][x] for x in ("primary", "second", "comparison"))}
                and all(integer(left[name]["exit_code"]) and left[name]["exit_code"] == 0
                        and set(x["records"].values()) <= set(left[name]["records"])
                        for name, x in self.passes.items()))

    def _identified(self) -> bool:
        """Whether identity.json is, byte for byte, what the identity pass writes for this protocol
        from some digests, commit and version. Its identities are then those of this run."""
        text = (self.root / self.passes["identity"]["writes"]).read_bytes()
        said = json.loads(text)
        commit, python = said["header"]["commit"], said["header"]["tools"]["python"]
        digests = [x["sha256"] for x in said["body"]["files"]]
        self.files = self._identities(digests)
        return (COMMIT.fullmatch(commit) is not None and isinstance(python, str)
                and all(map(is_digest, digests))
                and all(x["sha256"] in (None, digest)
                        for x, digest in zip(self.p["inputs"]["files"], digests))
                and text == self._file("identity.json", self._identity_body(), commit, python))

    def _completed(self, name: str) -> bool:
        x = self.passes[name]
        said = self._json(self.logs + x["records"]["completion"])
        files = [self.logs + x["records"]["run"], self.logs + x["records"]["resources"],
                 *filter(None, [x["writes"]])]
        return said["pass"] == name and (
            sorted(said["files"], key=lambda f: f["path"]) == self._described(files))

    def _described(self, paths: Iterable[str]) -> List[Json]:
        made = []
        for path in sorted(paths):
            data = (self.root / path).read_bytes()
            made.append({"path": path, "size": len(data), "sha256": sha256(data)})
        return made

    # the files of the results

    def _identities(self, digests: Sequence[str]) -> List[Json]:
        return [{**{name: x[name] for name in ("key", "path", "blob", "size")}, "sha256": digest}
                for x, digest in zip(self.p["inputs"]["files"], digests, strict=True)]

    def _identity_body(self) -> Json:
        return {"label": self.p["results"]["bodies"]["identity.json"]["label"],
                "pinned_commit": self.p["inputs"]["pinned_commit"], "files": self.files}

    def _file(self, name: str, body: Json, commit: str,
              python: str = platform.python_version()) -> bytes:
        return render({"body": body, "header": {
            "schema_version": self.p["results"]["schema_versions"][name],
            "protocol_sha256": self.protocol_sha256, "inputs": self.files, "commit": commit,
            "tools": {"python": python}}})

    def _first_commit(self, path: str, data: bytes) -> str:
        """The commit in the header of a committed file, when this program, the protocol and the
        identity record were there what they are now."""
        def same() -> bool:
            commit = json.loads(data)["header"]["commit"]
            return COMMIT.fullmatch(commit) is not None and all(
                named(self.root, commit, x)[0] == blob((self.root / x).read_bytes())
                for x in (self.program, PROTOCOL, self.passes["identity"]["writes"]))

        if not self._holds(same):
            raise Stop("identity", [f"the commit that first made {Path(path).name}"])
        found: str = json.loads(data)["header"]["commit"]
        return found

    def _read(self, path: str) -> bytes:
        data = (self.root / path).read_bytes()
        self.inputs.append({"path": path, "size": len(data), "sha256": sha256(data)})
        return data

    # the work

    def _identity(self) -> bytes:
        """The bytes of the three inputs against the protocol and against Git. Nothing is decoded."""
        places, pinned = [], self.p["inputs"]["pinned_commit"]
        for x in self.p["inputs"]["files"]:
            data = self._read(x["path"])
            size, found = len(data), blob(data)
            at, length = named(self.root, pinned, x["path"])
            places += [f"{x['key']}, {name}" for name, holds in (
                ("size", size == x["size"]), ("blob", found == x["blob"]),
                ("size at the pinned commit", size == length),
                ("blob at the pinned commit", found == at),
                ("sha256", x["sha256"] in (None, self.inputs[-1]["sha256"]))) if not holds]
        check("identity", places)
        self.files = self._identities([x["sha256"] for x in self.inputs])
        return self._file("identity.json", self._identity_body(), self.commit)

    def _make(self) -> bytes:
        """The file that the pass writes or regenerates."""
        if self.name == "identity":
            return self._identity()
        keys = {x["path"]: x["key"] for x in self.p["inputs"]["files"]}
        read = {path: self._read(path) for path in self.x["reads"]}
        target: Optional[str] = self.x["regenerates"]
        body, rows = structure(self.p, self.files, {
            keys[path]: data for path, data in read.items() if path in keys})
        derived: str = self.passes["structure_primary"]["writes"]
        if self.x["step"] == self.passes["structure_primary"]["step"]:
            commit = self._first_commit(target, read[target]) if target else self.commit
            return self._file(Path(derived).name, body, commit)
        again = self._file(Path(derived).name, body, self._first_commit(derived, read[derived]))
        check("structure_first", [] if again == read[derived] else [Path(derived).name])
        d1 = next(data for path, data in read.items() if keys.get(path) == "d1")
        made = outcome(self.p, d1, body, rows)
        commit = self._first_commit(target, read[target]) if target else self.commit
        return self._file(Path(self.passes["outcome_primary"]["writes"]).name, made, commit)

    # the records

    def _log(self, name: str, value: Any) -> None:
        path = self.root / (self.logs + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else render(value))

    def _run_record(self, exit_code: Optional[int]) -> None:
        self._log(self.x["records"]["run"], {
            "pass": self.name, "command": self.x["command"], "commit": self.commit,
            "inputs": self.inputs, "start": self.started, "exit_code": exit_code,
            "end": None if exit_code is None else now(), "regenerated": self.regenerated})

    def _records(self, exit_code: int) -> None:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
        peak = re.search(r"^VmHWM:\s+(\d+) kB", status, re.MULTILINE)
        self._log(self.x["records"]["resources"], {
            "pass": self.name, "wall_seconds": round(time.monotonic() - self.began[0], 3),
            "processor_seconds": round(sum(os.times()[:4]) - self.began[1], 3),
            "peak_resident_kib": int(peak[1]) if peak else None,
            "address_space_limit_kib": self.limit // 1024})
        self._run_record(exit_code)

    def _finish(self, data: bytes) -> None:
        target, writes = self.x["regenerates"], self.x["writes"]
        if target:
            equal = data == (self.root / target).read_bytes()
            self.regenerated = {"path": target, "size": len(data), "sha256": sha256(data),
                                "equal": equal}
            if not equal:
                self._log(f"{self.name}.differs.json", data)
                raise Stop("regeneration", [Path(target).name])
        else:
            (self.root / writes).write_bytes(data)
        self._records(0)
        self._log(self.x["records"]["completion"], {"pass": self.name, "files": self._described([
            self.logs + self.x["records"]["run"], self.logs + self.x["records"]["resources"],
            *filter(None, [writes])])})

    def start(self) -> int:
        """Do the pass and give its exit code."""
        self.started = now()
        self._run_record(None)
        try:
            self._finish(self._make())
            return 0
        except Stop as stop:
            failure = {"rule": stop.rule, "count": len(stop.places), "places": stop.places[:20]}
        except BaseException as error:      # told by its type and its place in this code alone
            line = [n for f, n in traceback.walk_tb(error.__traceback__)
                    if f.f_code.co_filename == __file__][-1]
            failure = {"error": type(error).__name__, "count": 1,
                       "places": [f"{self.program}, line {line}"]}
        if self.x["writes"]:                # a stop leaves no result: this pass alone made it
            (self.root / self.x["writes"]).unlink(missing_ok=True)
        self._records(1)
        self._log(f"{self.name}.failure.json", {"pass": self.name, **failure})
        return 1


def main(words: Sequence[str], root: Path = ROOT) -> int:
    try:
        run = Run(root, words)
    except Refused as why:
        print(f"refused: {why}")
        return 2
    except Exception as error:
        print(f"refused: {type(error).__name__} while the conditions were checked")
        return 2
    code = run.start()
    print(f"{run.name}: exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
