"""T16A: the independent recomputation (ADR T16A, 2.4 and 2.9; `protocol.json`, "passes").

    python -B -m tests.t16a_audit preflight_audit|d1_audit|d2_audit|d3_audit|d4_audit|d8_audit \
        --scratch FOLDER

It was written from the protocol and from the source of the writers of T14 and T15, without the code
that it audits, and it imports no other module of T16A. Card S5b has the audit of the structural
preflight: the expected, the observed and the usable keys of every population, the one reason of
every omission, the rows outside the populations, and the presence, the type and the gap of every
stored field, each counted here from the input files and only then compared with `schema.json`.
Card S8 has the audit of D1: every row, cell, check, reconciled quantity and coverage count of
`d1_final.json`, computed here from the input files before that file is opened.
Card S12 has the audits of D2 and D3. They share what gives a document its meaning, and import it
where it is used: the start documents and the true one, `open_lineage`, `operation_from_json`, `apply`
and `commit` of `pomdp.patch`, and `compare_families` of `tests.t13_eval`. The reading of the raw
block, the derived kinds, the flags, the selection and every count are computed here.
Card S16 has the audit of D4. It shares the same layer, with the evaluator of `pomdp.ground` and
`pomdp.reference` and the projection of a log of changes, `pomdp.changes.Bench`. The links, the
alignment, the differences and the label that a record gives at a use are computed here.
Card SX2 has the audit of D8. By `release_D8.two_computations` it takes the reading of a record from
`tests.t15_integrity` and the price from `pomdp.score` on no evidence. The windows, the trials at each
use, the marginal likelihood, the order and every row and cell are computed here.

Of an outcome the audit of the preflight asks whether it is there and of which
type. No value of an input file stands in a message, an exception or a record of that audit. A pass that finds a mismatch, or breaks off, leaves its records
under the prefix `failed-<n>.` and no completion record.

Parts: 1 types and fields; 2 the count; 3 the comparison; 4 D1; 5 D2 and D3; 6 D4; 7 D8; 8 the
records and the start of a pass; 9 the constructed input of the records preflight; 10 the command.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import gzip
import hashlib
import itertools
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional,
                    Sequence, Set, Tuple)

Json = Dict[str, Any]
Key = Tuple[Any, ...]
ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = "docs/thesis/results/t16a/protocol.json"
BUDGET = "thirty minutes"


class Refused(Exception):
    """Why a pass does not start or breaks off. The text names files and rules, never a value."""


# ── 1. types and fields ─────────────────────────────────────────────────────────────────────
GONE = object()                                            # the key of the field is not there
THERE, ABSENT, WRONG = "there", "absent", "wrong"
Kind = Callable[[Any], bool]
#: tests/t14_runs.py::RUN_COLUMNS and pomdp/deployment.py::Deployment.to_json, copied.
COLUMNS = ["row", "arm", "patches", "documents", "steps", "rounds", "end", "flagged at the end",
           "incomplete", "said"]
RECORD = {"format", "document", "log_root", "lineage", "lineage_digest", "problem_digest", "values",
          "planning_digest", "tables_sha256", "settings_digest", "policy_sha256", "policy_kind",
          "version", "parent", "restores", "status"}


def text(x: Any) -> bool:
    return isinstance(x, str)


def integer(x: Any) -> bool:
    return type(x) is int


def digest(x: Any) -> bool:
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def thing(x: Any) -> bool:
    return isinstance(x, dict)


def every(kind: Kind) -> Kind:
    return lambda x: isinstance(x, list) and all(map(kind, x))


def shape(*kinds: Kind) -> Kind:
    return lambda x: (isinstance(x, list) and len(x) == len(kinds)
                      and all(k(y) for k, y in zip(kinds, x)))


def or_null(kind: Kind) -> Kind:
    return lambda x: x is None or kind(x)


STATE = every(shape(text, every(text)))
PATCHES = "list of positions in raw.texts, each a patch in its replay form (joins.D2)"
LINE = "the whole line, an array without keys"
#: The types of `stored_fields`, by the words of the protocol.
KINDS: Dict[str, Kind] = {
    "text": text, "integer": integer, "boolean": lambda x: isinstance(x, bool), "digest": digest,
    "object": thing, "list": lambda x: isinstance(x, list), "text or null": or_null(text),
    "integer or null": or_null(integer), "digest or null": or_null(digest),
    "object or null": or_null(thing), "list of integers": every(integer),
    "list of texts": every(text), "list of digests": every(digest), "list of objects": every(thing),
    "list of triples": every(shape(text, text, text)),
    "list of [end, stage, number of changes]": every(shape(integer, text, integer)),
    "list of [record number, count] per look": shape(integer, integer),
    "list [stage, start, evidence, size, sample, episodes]":
        shape(text, text, text, integer, integer, integer),
    "list of texts equal to RUN_COLUMNS": lambda x: x == COLUMNS,
    "list of positions in raw.texts": every(integer), PATCHES: every(integer),
    "list of positions in raw.documents, as long as 'patches'": every(integer),
    "object (head, events, documents) or null":
        or_null(lambda x: thing(x) and set(x) == {"head", "events", "documents"}),
    "object with the keys of pomdp/deployment.py::Deployment.to_json, document and lineage as "
    "digests": lambda x: thing(x) and set(x) == RECORD and digest(x["document"])
                         and digest(x["lineage"]),
    "object for an event, digest for the record of the look": lambda x: thing(x) or digest(x),
    "['initial', state] or ['step', pre, call, post, symbols]": lambda x: (
        shape(lambda y: y == "initial", STATE)(x)
        or shape(lambda y: y == "step", STATE, text, STATE, every(text))(x)),
}


class Field(NamedTuple):
    file: str
    name: str
    type: str
    writer: str
    needed_for: Tuple[str, ...]


def fields_of(protocol: Json, deliverable: str, by: str = "preflight") -> List[Field]:
    """The stored fields of a deliverable that the preflight, or the readiness check of D8, looks at,
    in the order of the protocol."""
    out = [Field(s["file"], f["field"], f["type"], f["writer"], tuple(f["needed_for"]))
           for s in protocol["stored_fields"]
           if s["deliverable"] == deliverable and s["checked_by"] == by
           for f in s["fields"]]
    if any(f.type not in KINDS for f in out):
        raise Refused("stored_fields has a type that this module does not know")
    return out


def places(value: Any, path: str) -> List[Any]:
    """Every value that a path such as `looks[].end` names, `GONE` where a key is not there. An empty
    list has none. The body of a look is stored as its digest: no field of an event applies to it."""
    out, steps = [value], path.split(".") if path else []
    for n, step in enumerate(steps, 1):
        name = step.rstrip("[]")
        out = [v.get(name, GONE) if isinstance(v, dict) else GONE for v in out]
        for _ in range(step.count("[]")):
            out = [x for v in out for x in (v if isinstance(v, list) else [GONE])]
        if name == "bodies" and n < len(steps):
            out = [v for v in out if not digest(v)]
    return out


TESTED = {"ledger", "entries", "groups_needed", "tied", "equivalent", "document"}
REPAIR = {"before", "after", "explains", "tied", "document"}
WITHDRAWAL = {"document", "before", "status_before", "warranted_by", "explained_by_rest"}


def details(row: Any, which: str) -> List[Any]:
    """The `details` of the events of one sort in a deployment of S1. A change is told to be tested or
    forced by the keys that only one of the two has, because its category is an outcome; one with the
    keys of neither, or of both, lacks the field of either."""
    out: List[Any] = []
    for body in places(row, "bodies[]"):
        if body is GONE:
            out.append(GONE)
        found = body.get("details", GONE) if thing(body) else {}
        kind = body.get("kind") if thing(body) else None
        keys = set(found) if thing(found) else set()
        if which == "withdrawal" and kind == "withdrawal":
            out.append(found if WITHDRAWAL <= keys else GONE)
        elif which != "withdrawal" and kind == "change":
            tested, forced = bool(keys & (TESTED - REPAIR)), bool(keys & (REPAIR - TESTED))
            if tested != forced and forced != (which == "forced"):
                continue                                   # a change of the other sort
            whole = tested != forced and (REPAIR if forced else TESTED) <= keys
            if whole and tested:
                inner = [places(found, f"entries[].{k}") for k in (
                    "weight", "start", "source", "slot", "log_ratio")] + [
                    places(found, f"equivalent[].{k}") for k in (
                        "operations", "document", "qualifies", "planning")]
                whole = not any(v is GONE for part in inner for v in part)
            out.append(found if whole else GONE)
    return out


def worst(states: Iterable[str]) -> str:
    found = set(states)
    return ABSENT if ABSENT in found else WRONG if WRONG in found else THERE


def states_of(fields: Sequence[Field], file: str, scopes: Mapping[str, Sequence[Any]],
              kinds: Mapping[str, Kind] = KINDS) -> Dict[Tuple[str, str], str]:
    """Whether each field of a file is there for a key, and of its type. `scopes`: for the start of a
    path, the objects of the key that the rest of the path is read in; none is an absent field."""
    out = {}
    for f in (f for f in fields if f.file == file):
        prefix = max((p for p in scopes if f.name.startswith(p)), key=len)
        sort = re.match(r"bodies\[\]\.details of a (tested|forced|withdrawal)", f.name)
        rest = "" if f.name == LINE else f.name[len(prefix):]
        found = [v for o in scopes[prefix] for v in (
            details(o, sort[1]) if sort else places(o, rest))] if scopes[prefix] else [GONE]
        out[file, f.name] = worst(ABSENT if v is GONE else THERE if kinds[f.type](v) else WRONG
                                  for v in found)
    return out


# ── 2. the count ────────────────────────────────────────────────────────────────────────────
NO_ROW, TWICE, NO_JOIN = "row absent", "row twice", "join missing"
AGAINST, WRONG_TYPE = "field absent against the writer", "wrong type"
ORDER = (NO_ROW, TWICE, NO_JOIN, AGAINST, WRONG_TYPE, "G1", "G2", "G3")
STAGE = "mandatory, 20 episodes"                           # permission P1


class Count:
    """What is found for the expected keys of one population. A key of `reasons` has a reason about
    its row, and then it is not observed."""

    def __init__(self, protocol: Json, name: str, keys: Iterable[Key], by: str = "preflight"
                 ) -> None:
        self.name, self.keys = name, list(dict.fromkeys(keys))
        self.fields = fields_of(protocol, name, by)
        self.states: Dict[Key, Dict[Tuple[str, str], str]] = {k: {} for k in self.keys}
        self.reasons: Dict[Key, str] = {}
        self.requirements = sorted(
            {f["requirement"] for f in protocol["deliverables"][name]["fields"]}
            | {r for f in self.fields for r in f.needed_for})
        self.parent = protocol["populations"][name]["parent"]

    def judge(self, key: Key, *, rows: int, others: Iterable[int], joined: bool) -> None:
        """The one reason about the row: the rows of the first file, of the other files, the joins."""
        reason = (NO_ROW if rows == 0 else TWICE if rows > 1 or any(n > 1 for n in others)
                  else None if joined else NO_JOIN)
        if reason:
            self.reasons[key] = reason

    def add(self, key: Key, states: Mapping[Tuple[str, str], str]) -> None:
        """More rows of a key: what is absent or wrong in one of them is so for the key."""
        mine = self.states[key]
        for field, state in states.items():
            mine[field] = worst((state, mine.get(field, THERE)))

    def result(self) -> Tuple[Json, List[Json]]:
        observed = [k for k in self.keys if k not in self.reasons]
        rows, why = [], []
        for f in self.fields:
            state = {k: self.states[k][f.file, f.name] for k in observed}
            lacking = sum(s == ABSENT for s in state.values())
            # Every key of D3 is of arm S, for which the writer says that it never leaves one out.
            allowed = "absent" in f.writer and "arm S does not use" not in f.writer
            gap = None if not lacking else "G2" if lacking == len(observed) else \
                "G3" if allowed else None
            rows.append({"deliverable": self.name, "file": f.file, "field": f.name,
                         "present": len(observed) - lacking,
                         "type_holds": sum(s == THERE for s in state.values()), "gap": gap})
            why.append({ABSENT: gap or AGAINST, WRONG: WRONG_TYPE})
        omissions: List[Json] = [{"key": k, "requirement": None, "field": None, "reason": r}
                                 for k, r in self.reasons.items()]
        usable = {}
        for need in self.requirements if self.fields else ():
            short = 0
            for k in observed:
                found = [(ORDER.index(why[n][s]), n) for n, f in enumerate(self.fields)
                         if need in f.needed_for
                         and (s := self.states[k][f.file, f.name]) != THERE]
                if found:
                    reason, n = min(found)
                    short += 1
                    omissions.append({"key": k, "requirement": need, "field": self.fields[n].name,
                                      "reason": ORDER[reason]})
            usable[need] = len(observed) - short
        return {"population": self.name, "parent": self.parent, "original": len(self.keys),
                "observed": len(observed), "usable": usable, "omissions": omissions}, rows


Reader = Callable[[str], Any]


def route(row: Any, *names: str) -> Optional[Key]:
    """The routing key of a row: an integer `unit` or a text; None for a row without one."""
    key = tuple(row.get(n) for n in names) if thing(row) else ()
    return key if key and all(
        integer(k) if n == "unit" else text(k) for n, k in zip(names, key)) else None


def ends_of(row: Any) -> Optional[List[Any]]:
    """The ends of the looks by position, None at one without an integer; None without the list."""
    looks: Any = row.get("looks")
    return [k["end"] if thing(k) and integer(k.get("end")) else None
            for k in looks] if isinstance(looks, list) else None


def agree(a: Optional[List[Any]], b: Optional[List[Any]]) -> bool:
    """The join of the looks by position. A list or an end that is not there is not the join's."""
    return a is None or b is None or len(a) == len(b) and all(
        x is None or y is None or x == y for x, y in zip(a, b))


def rows_by(rows: Any, *names: str) -> Dict[Key, List[Json]]:
    out: Dict[Key, List[Json]] = collections.defaultdict(list)
    for row in rows if isinstance(rows, list) else ():
        key = route(row, *names)
        if key is not None:
            out[key].append(row)
    return out


def arms_allow(units: Sequence[Json], arm: str) -> bool:
    arms = units[0].get("arms") if units else []
    return arm in arms if isinstance(arms, list) else True


def start_of(protocol: Json, unit: Json) -> Any:
    starts: Any = protocol.get("starts")
    name = unit.get("start")
    return starts.get(name) if thing(starts) and text(name) else None


def count_final(protocol: Json, load: Reader, unexpected: Dict[str, int]) -> List[Count]:
    """D1, and the parent keys of D8 in the files that the permission P5a opens."""
    run = load("final/protocol.json")
    units = rows_by(run.get("units"), "unit")
    in_e = [k[0] for k, rows in units.items()
            if (start_of(run, rows[0]) or {}).get("stratum") == "E"]
    unexpected["final/protocol.json"] = sum(len(r) for k, r in units.items() if k[0] not in in_e)
    d1, d8 = (Count(protocol, d, [(u, a) for u in in_e for a in protocol["populations"][d]["arms"]])
              for d in ("D1", "D8"))
    recovery = rows_by(load("final/results.json").get("recovery"), "arm", "stratum")
    ours = {(a, "E") for a in protocol["populations"]["D1"]["arms"]}
    unexpected["final/results.json"] = sum(len(r) for k, r in recovery.items() if k not in ours)
    if any(len(recovery.get(k, ())) > 1 for k in ours):
        raise Refused("final/results.json has an arm twice in 'recovery', which the protocol does "
                      "not place under a reason")
    seen: Dict[str, Dict[Key, int]] = {}
    ends: Dict[Key, List[Any]] = collections.defaultdict(list)
    for file in ("final/metrics.jsonl", "final/unit_arms.jsonl.gz"):
        seen[file], unexpected[file] = collections.Counter(), 0
        for row in load(file):
            key = route(row, "unit", "arm")
            if key is None or key not in d1.states:
                unexpected[file] += 1
                continue
            seen[file][key] += 1
            ends[key].append(ends_of(row))
            d1.add(key, states_of(d1.fields, file, {"": [row]}))
    metrics, looks = seen["final/metrics.jsonl"], seen["final/unit_arms.jsonl.gz"]
    for key in d1.keys:
        unit, arm = units[key[:1]], key[1]
        d1.add(key, states_of(d1.fields, "final/protocol.json", {
            "": [run], "units[].": unit, "starts{id}.": [start_of(run, unit[0])]}))
        d1.add(key, states_of(d1.fields, "final/results.json",
                              {"recovery[].": recovery.get((arm, "E"), [])}))
        fits = arms_allow(unit, arm)
        d1.judge(key, rows=metrics[key], others=(looks[key], len(unit)),
                 joined=looks[key] > 0 and fits and agree(ends[key][0], ends[key][-1]))
        if key in d8.states:
            d8.judge(key, rows=looks[key], others=(metrics[key], len(unit)),
                     joined=metrics[key] > 0 and fits)
    return [d1, d8]


def within(positions: Any, table: Any) -> bool:
    """Every position is one of the table. What is no list of integers, or a table that is not there,
    is a matter of the field and not of the join."""
    return not every(integer)(positions) or not isinstance(table, list) or all(
        0 <= p < len(table) for p in positions)


def is_patch(value: Any) -> bool:
    try:
        return every(thing)(json.loads(value))
    except (TypeError, ValueError):
        return False


def count_t14(protocol: Json, load: Reader, unexpected: Dict[str, int]) -> List[Count]:
    """D2, and the parent keys of D3."""
    file, rule = "t14/final_wedge.json", protocol["populations"]["D2"]
    given, listed = load(file), load("t14/protocol.json")
    starts = rows_by((listed.get("starts") or {}).get("A"), "id")
    unexpected["t14/protocol.json"] = sum(
        len(r) for k, r in starts.items() if k[0] not in rule["injections"])
    d2 = Count(protocol, "D2", [(i, s, a) for i in rule["injections"] for s in rule["streams"]
                                for a in rule["arms"]])
    d3 = Count(protocol, "D3", [k[:2] for k in d2.keys if k[2] == "S"])
    raw: Any = given.get("raw") if thing(given.get("raw")) else {}
    rows, columns = raw.get("rows"), raw.get("run columns")
    texts, documents = raw.get("texts"), raw.get("documents")
    good = [is_patch(t) for t in texts] if isinstance(texts, list) else []
    kinds = {**KINDS, PATCHES: lambda x: every(integer)(x) and all(
        good[p] for p in x if 0 <= p < len(good))}
    seen: Dict[Key, int] = collections.Counter()
    joined: Dict[Key, Tuple[bool, bool]] = {}
    unexpected[file] = 0
    for values in raw.get("runs") or ():
        run: Json = dict(zip(columns, values)) if every(text)(columns) and isinstance(values, list) else {}
        at: Any = run.get("row")
        arm = run.get("arm")
        row = rows[at] if isinstance(rows, list) and integer(at) and 0 <= at < len(rows) else None
        where = row if isinstance(row, list) and len(row) >= 5 else [None] * 5
        key = (where[1], where[4], arm)
        if where[0] != STAGE or not (text(key[0]) and integer(key[1]) and text(arm)) \
                or key not in d2.states:
            unexpected[file] += 1
            continue
        seen[key] += 1
        scopes = {"": [given], "raw.rows[]": [row], "raw.runs[].": [run]}
        by_position = [run[n] for n in ("patches", "documents", "steps")
                       if isinstance(run.get(n), list)]
        fits = (where[2] == f"stream {key[1]}" and len({len(x) for x in by_position}) <= 1
                and within(run.get("patches"), texts) and within(run.get("documents"), documents))
        groups = all(within(g, texts) for g in places(run, "steps[].group"))
        joined[key] = fits, fits and groups
        d2.add(key, states_of(d2.fields, file, scopes, kinds))
        if arm == "S":
            d3.add(key[:2], states_of(d3.fields, file, scopes, kinds))
    for key in d2.keys:
        start = starts.get(key[:1], [])
        d2.add(key, states_of(d2.fields, "t14/protocol.json", {"starts.A[].": start}))
        fits, groups = joined.get(key, (False, False))
        d2.judge(key, rows=seen[key], others=[len(start)], joined=fits and bool(start))
        if key[2] == "S":
            d3.judge(key[:2], rows=seen[key], others=[len(start)], joined=groups and bool(start))
    return [d2, d3]


def count_validation(protocol: Json, load: Reader, unexpected: Dict[str, int]) -> List[Count]:
    """D4."""
    rule = protocol["populations"]["D4"]
    return [count_linked(load, unexpected, "validation/", Count(
        protocol, "D4", [(u, a) for u in rule["units"] for a in rule["arms"]]))]


def count_linked(load: Reader, unexpected: Dict[str, int], folder: str, c: Count) -> Count:
    """D4 or D8, by the joins of D4. That every look has the deployment of its sequence is asked of
    the failed looks too: it holds for them by the writer, and which look failed is an outcome."""
    run = load(folder + "protocol.json")
    units = rows_by(run.get("units"), "unit")
    ours = {u for u, _ in c.keys}
    unexpected[folder + "protocol.json"] = sum(len(r) for k, r in units.items() if k[0] not in ours)
    seen: Dict[Key, int] = collections.Counter()
    fits: Dict[Key, bool] = {}
    wanted: Dict[Key, List[Any]] = {k: [] for k in c.keys}      # the sequences of its looks
    sequences: Dict[Key, List[Any]] = {k: [] for k in c.keys}   # those of its deployments
    named: Dict[Key, Set[str]] = {k: set() for k in c.keys}     # the texts it refers to
    lines: Dict[Key, Set[int]] = {k: set() for k in c.keys}     # the records it refers to

    file = folder + "unit_arms.jsonl.gz"
    unexpected[file] = 0
    for row in load(file):
        key = route(row, "unit", "arm")
        if key is None or key not in c.states:
            unexpected[file] += 1
            continue
        seen[key] += 1
        looks, evidence = row.get("looks"), row.get("evidence")
        fits[key] = not (isinstance(looks, list) and isinstance(evidence, list)
                         and len(looks) != len(evidence))
        wanted[key] += [s for s in places(row, "looks[].sequence") if integer(s)]
        lines[key] |= {x[0] for x in places(row, "evidence[][]") if shape(integer, integer)(x)}
        c.add(key, states_of(c.fields, file, {"": [row]}))

    file = folder + "deployments.jsonl.gz"
    unexpected[file] = 0
    for row in load(file):
        key = route(row, "unit", "arm")
        if key is None or key not in c.states:
            unexpected[file] += 1
            continue
        sequences[key] += places(row, "receipt.sequence")
        named[key] |= {x for p in ("record.document", "record.lineage") for x in places(row, p)
                       if digest(x)}
        c.add(key, states_of(c.fields, file, {"": [row]}))

    for key in c.keys:
        unit = units.get(key[:1], [])
        start: Any = start_of(run, unit[0]) if unit else None
        named[key] |= {str(x) for x in (run.get("true"), (start or {}).get("document"))
                       if digest(x)}
        fits[key] = (fits.get(key, False) and bool(unit) and arms_allow(unit, key[1])
                     and bool(sequences[key]) and set(wanted[key]) <= {
                         s for s in sequences[key] if integer(s)}
                     and (start is not None or not text(unit[0].get("start"))))
        c.add(key, states_of(c.fields, folder + "protocol.json", {
            "": [run], "units[].": unit, "starts{id}.": [start] if start else []}))

    def referred(file: str, rows: Iterable[Tuple[Any, Any]], to: Mapping[Key, Set[Any]]
                 ) -> Dict[Any, int]:
        """Adds the rows of a shared file that the keys refer to, and says how often each is there."""
        there: Dict[Any, int] = collections.Counter()
        unexpected[file] = 0
        for name, row in rows:
            mine = [k for k in c.keys if name in to[k]]
            unexpected[file] += not mine
            there[name] += bool(mine)
            states = states_of(c.fields, file, {"": [row]}) if mine else {}
            for k in mine:
                c.add(k, states)
        for k in c.keys:                                  # a key that refers to no row at all
            c.add(k, {(f.file, f.name): THERE for f in c.fields if f.file == file})
        return there
    texts, records = folder + "texts.jsonl.gz", folder + "records.jsonl.gz"
    found = referred(texts, (((route(row, "digest") or (None,))[0], row) for row in load(texts)), named)
    numbers = referred(records, enumerate(load(records)), lines)
    for key in c.keys:
        c.judge(key, rows=seen[key], others=(
            len(units.get(key[:1], ())), *collections.Counter(
                s for s in sequences[key] if integer(s)).values(), *(found[d] for d in named[key])),
            joined=fits[key] and all(found[d] for d in named[key])
            and all(numbers[n] for n in lines[key]))
    return c


def count(protocol: Json, load: Reader) -> Json:
    """The body that a preflight of these inputs reports, by the protocol. Keys are tuples here."""
    unexpected: Dict[str, int] = {}
    found = [c for part in (count_final, count_t14, count_validation)
             for c in part(protocol, load, unexpected)]
    results = [c.result() for c in sorted(found, key=lambda c: c.name)]
    return {"populations": [r[0] for r in results], "fields": [f for r in results for f in r[1]],
            "unexpected_rows": [{"file": f, "count": n} for f, n in sorted(unexpected.items())]}


# ── 3. the comparison ───────────────────────────────────────────────────────────────────────
#: The files whose rows have the key of a population. The protocol does not list the files of
#: `unexpected_rows`: these have to be there, and of any other file a count that is there is compared.
KEYED = ("final/metrics.jsonl", "final/unit_arms.jsonl.gz", "t14/final_wedge.json",
         "validation/deployments.jsonl.gz", "validation/unit_arms.jsonl.gz")
OTHER = "something else than the protocol allows here"


def same(a: Any, b: Any) -> bool:
    """Equal as JSON, in which 1 and true are two values."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


class Comparison:
    """How many values were compared, and every mismatch. Of the report a count, or a text of `words`,
    is shown, and nothing else."""

    def __init__(self, words: Set[str]) -> None:
        self.words, self.compared = words, 0
        self.wrong: List[Json] = []

    def shown(self, x: Any) -> Any:
        if isinstance(x, (list, tuple)):
            return [self.shown(y) for y in x]
        return x if x is None or integer(x) or isinstance(x, bool) or text(x) and x in self.words \
            else OTHER

    def check(self, at: Sequence[Any], report: Any, counted: Any) -> None:
        self.compared += 1
        if not same(report, counted):
            self.wrong.append({"at": self.shown(at), "report": self.shown(report), "count": counted})


def compare(protocol: Json, body: Any, mine: Json) -> Tuple[int, List[Json]]:
    """The report of the preflight with the count: the number of values compared, every mismatch."""
    allowed = protocol["preflight"]["may_report"]
    words = {*ORDER, *(r["file"] for r in mine["unexpected_rows"]), *(
        str(w) for p in mine["populations"] for w in (p["population"], p["parent"], *p["usable"])),
        *(str(f[k]) for f in mine["fields"] for k in ("deliverable", "file", "field")), *allowed,
        *(name for names in allowed.values() for name in names)}
    comparison = Comparison(words)
    check = comparison.check

    def entries(name: str, by: Sequence[str]) -> Dict[Key, Json]:
        """The entries of a list of the report by their name, each with exactly its keys."""
        found = body.get(name) if thing(body) else None
        out: Dict[Key, Json] = {}
        for n, entry in enumerate(found if isinstance(found, list) else ()):
            check([name, n, "keys"], sorted(entry) if thing(entry) else None, sorted(allowed[name]))
            key = tuple(entry.get(b) for b in by) if thing(entry) else ()
            named = bool(key) and all(map(text, key))
            check([name, n, "has a name"], int(named), 1)
            if named:
                check([name, *key, "entries"], 1 + (key in out), 1)
                out[key] = entry
        return out

    check(["body"], sorted(body) if thing(body) else None,
          sorted(("populations", "fields", "unexpected_rows")))
    for name, by in (("populations", ["population"]), ("fields", ["deliverable", "file", "field"]),
                     ("unexpected_rows", ["file"])):
        theirs = entries(name, by)
        ours = {tuple(x[b] for b in by): x for x in mine[name]}
        for key in {**ours, **theirs}:
            if name == "unexpected_rows" and key in ours and key not in theirs \
                    and key[0] not in KEYED:
                continue
            check([name, *key, "is listed"], int(key in theirs), int(key in ours))
            if key not in theirs or key not in ours:
                continue
            for part in (k for k in allowed[name] if k not in (*by, "usable", "omissions")):
                check([name, *key, part], theirs[key].get(part), ours[key][part])
            if name == "populations":
                words.update(w for o in ours[key]["omissions"] for w in o["key"] if text(w))
                usable: Any = theirs[key].get("usable")
                usable = usable if thing(usable) else {"not an object": None}
                check([name, *key, "usable", "names"], sorted(usable),
                      sorted(ours[key]["usable"]))
                for need in sorted({*usable, *ours[key]["usable"]}):
                    check([name, *key, "usable", need], usable.get(need),
                          ours[key]["usable"].get(need))
                reported = spread(protocol, key[0], theirs[key].get("omissions"))
                counted = spread(protocol, key[0], ours[key]["omissions"])
                for entry in {**counted, **reported}:
                    check([name, *key, "omissions", *entry], reported[entry], counted[entry])
    for name, key_ in (("D1", "expected"), ("D2", "expected"), ("D3", "parent_expected"),
                       ("D4", "expected"), ("D8", "parent_expected")):
        check(["registered number of keys", name], protocol["populations"][name][key_], next(
            p["original"] for p in mine["populations"] if p["population"] == name))
    return comparison.compared, comparison.wrong


def spread(protocol: Json, name: str, omissions: Any) -> "collections.Counter[Key]":
    """Omissions as (key, requirement, field, reason). A reason about the row holds for every
    requirement; the protocol does not say whether it is written once, with the requirement null, or
    once for each, so the two are made equal. A key is a list, or an object by the names of it."""
    names = protocol["populations"][name]["key"]
    every_need = {f["requirement"] for f in protocol["deliverables"][name]["fields"]} | {
        r for f in fields_of(protocol, name) for r in f.needed_for}
    out: "collections.Counter[Key]" = collections.Counter()
    for o in omissions if isinstance(omissions, (list, tuple)) else ({},):
        whole = thing(o) and set(o) == {"key", "requirement", "field", "reason"} and (
            not thing(o["key"]) or set(o["key"]) == set(names))
        key = (o["key"] if not thing(o["key"]) else [o["key"].get(n) for n in names]) if whole else ()
        flat = [*key, o["requirement"], o["field"], o["reason"]] if isinstance(
            key, (list, tuple)) and whole else []
        if len(flat) != len(names) + 3 or not all(x is None or integer(x) or text(x) for x in flat):
            out[(OTHER,)] += 1
        elif o["requirement"] is None and o["field"] is None and o["reason"] in ORDER[:3]:
            out.update((*key, need, None, o["reason"]) for need in sorted(every_need))
        else:
            out[tuple(flat)] += 1
    return out


def header_checks(protocol: Json, report: Any, holds: str, given: "Given") -> Dict[str, bool]:
    """The two parts of a result file, and of its header what does not depend on the pass."""
    head: Any = report.get("header") if thing(report) else None
    head = head if thing(head) else {}
    version = next(o["schema_version"] for o in protocol["outputs"]["results"] if o["holds"] == holds)
    return {
        "the two parts of the file": thing(report) and set(report) == {"header", "body"},
        "header: the names": set(head) == set(protocol["outputs"]["layout"]["header"]),
        "header: schema_version": same(head.get("schema_version"), version),
        "header: protocol_sha256": same(head.get("protocol_sha256"), given.protocol_sha256)}


def output_record(protocol: Json, what: str, compared: int, wrong: List[Json],
                  checks: Mapping[str, bool], counts: Any) -> Tuple[Json, int]:
    wrong = wrong + [{"at": [name], "report": OTHER, "count": None}
                     for name, ok in checks.items() if not ok]
    return {
        "what was compared": what,
        "values compared and mismatches": {"compared": compared + len(checks),
                                           "mismatches": len(wrong)},
        "its own coverage counts and the mismatches with the result file": {
            "counts": counts, "mismatches": wrong},
        "the sentence of the limit": protocol["records"]["limit_sentence"]}, len(wrong)


def preflight_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """The record of the output and the number of mismatches. The count is complete before the report
    is opened."""
    mine = count(protocol, load)
    report: Any = json.loads(given.outputs["preflight"].read_bytes())
    compared, wrong = compare(protocol, report.get("body") if thing(report) else None, mine)
    checks = header_checks(protocol, report, "preflight", given)
    inputs: Any = report["header"].get("inputs") if checks["header: the names"] else None
    read = {x.get("path"): x.get("sha256") for x in inputs if thing(x) and text(x.get("path"))
            } if isinstance(inputs, list) else {}
    checks["header: the digests of the inputs"] = bool(read) and all(
        given.digests.get(p) == s for p, s in read.items())
    return output_record(
        protocol, "the body of schema.json, whole, with a count made from the input files before the "
        "report was opened; of its header the names, the version, the digest of the protocol and "
        "those of the inputs", compared, wrong, checks, mine)


# ── 4. D1 ───────────────────────────────────────────────────────────────────────────────────
HORIZON, NA = 640, "n/a"
NEVER, KEPT, BACK, LOST = ("never recovered", "recovered and never lost", "recovered after a return",
                           "lost and not returned")
ALL, RISK = "740 units", "at-risk units"


class Seen(NamedTuple):
    """What the input files store of a unit-arm."""
    unit: Json                                             # its entry in protocol.units
    stratum: str
    metrics: Json
    failed: List[bool]                                     # by look, of unit_arms


def stored_d1(protocol: Json, load: Reader) -> Tuple[List[int], Dict[Key, Seen], Dict[str, Json]]:
    """The schedule, the unit-arms in the order of the population, the registered rows by arm."""
    run = load("final/protocol.json")
    if run["set"] != "final":
        raise Refused("final/protocol.json is not that of the final set")
    arms = protocol["populations"]["D1"]["arms"]
    stratum = {name: start["stratum"] for name, start in run["starts"].items()}
    units = [u for u in run["units"] if stratum[u["start"]] == "E"]
    keys = {(u["unit"], a) for u in units for a in arms}
    metrics = {k: r for r in load("final/metrics.jsonl") if (k := route(r, "unit", "arm")) in keys}
    failed = {k: [x["failed"] is not None for x in r["looks"]]
              for r in load("final/unit_arms.jsonl.gz") if (k := route(r, "unit", "arm")) in keys}
    table = {r["arm"]: r for r in load("final/results.json")["recovery"]
             if r["stratum"] == "E" and r["arm"] in arms}
    return run["looks"], {(u["unit"], a): Seen(u, "E", metrics[u["unit"], a], failed[u["unit"], a])
                          for u in units for a in arms}, table


def row_d1(key: Key, seen: Seen, schedule: Sequence[int]) -> Json:
    """The row of a unit-arm by definitions.D1, from its looks alone."""
    ends = [x["end"] for x in seen.metrics["looks"]]
    good = [x["recovered"] for x in seen.metrics["looks"]]
    if not ends or ends[-1] != HORIZON or any(a >= b for a, b in zip(ends, ends[1:])):
        raise Refused("the ends of the looks of a unit-arm do not increase to 640")
    if any(seen.metrics[n] != seen.unit[n] for n in ("start", "stream")):
        raise Refused("a unit-arm has another start or stream in metrics than in the protocol")
    before = [False, *good[:-1]]                           # what was in force when a look began
    if any(f and a != b for f, a, b in zip(seen.failed, before, good)):
        raise Refused("a failed look changes the deployment in force")
    i = next((e for e, now in zip(ends, good) if now), None)
    losses = [e for e, was, now in zip(ends, before, good) if was and not now]
    gains = [e for e, was, now in zip(ends, before, good) if now and not was]
    k = losses[0] if losses else None
    row: Json = {
        "unit": key[0], "arm": key[1], "start": seen.unit["start"], "stream": seen.unit["stream"],
        "stratum": seen.stratum, "look_ends": ends, "recovered_at_look": good,
        "i": NA if i is None else i, "k": NA if k is None else k, "at_risk": seen.metrics["at_risk"],
        "recovered_episodes": sum(b - a for a, b, now in zip(ends, ends[1:], good) if now),
        "losses": losses, "returns": gains[1:],
        "status_at_the_horizon": NEVER if i is None else KEPT if k is None else
        BACK if good[-1] else LOST,
        "routes_open_at_a_look": "U" if key[1] == "S1" else NA,
        "scheduled_look_also_triggered_by_an_event": "U",
        "look_of_loss_on_schedule": NA if k is None else k in schedule}
    names = ("exposure_episodes", "exposure_looks", "exposure_looks_on_schedule",
             "exposure_looks_off_schedule", "failed_looks_in_the_stretch", "failed_looks_on_schedule",
             "failed_looks_off_schedule", "failed_looks_that_had_decided", "opportunities")
    if i is None:
        return {**row, **dict.fromkeys(names, NA)}
    stretch = [(e, f) for e, f in zip(ends, seen.failed) if e > i and (k is None or e < k)]
    success, failure = [e for e, f in stretch if not f], [e for e, f in stretch if f]
    decided = {d[0] for d in seen.metrics["failed_decisions"]}
    # Counted on its own, from what each look began with, so that the check on the sum says something.
    entered = sum(1 for e, f, was in zip(ends, seen.failed, before)
                  if was and not f and e <= (k or HORIZON))
    return {**row, **dict(zip(names, (
        (k or HORIZON) - i, len(success), sum(e in schedule for e in success),
        sum(e not in schedule for e in success), failure, sum(e in schedule for e in failure),
        sum(e not in schedule for e in failure), [e for e in failure if e in decided], entered)))}


def checks_d1(protocol: Json, rows: Sequence[Json], seen: Mapping[Key, Seen],
              schedule: Sequence[int]) -> List[Json]:
    """The nine checks. `compared` is the number of statements a check tests: one for each row of the
    level it speaks of, whatever it says about the row, and one for each about the whole population."""
    def failures(wrong: Callable[[Json, Json, Seen], bool]) -> int:
        return sum(wrong(r, seen[r["unit"], r["arm"]].metrics, seen[r["unit"], r["arm"]])
                   for r in rows)

    def null(x: Any) -> Any:
        return None if x == NA else x
    rule = protocol["populations"]["D1"]
    arms = [[r for r in rows if r["arm"] == a] for a in rule["arms"]]
    failed = [
        failures(lambda r, m, s: null(r["i"]) != m["first_recovery"] or r["losses"] != m["relapses"]),
        failures(lambda r, m, s: any(r["recovered_at_look"][:-1]) != m["at_risk"]
                 or r["recovered_at_look"][-1] != m["recovered"]),
        failures(lambda r, m, s: (None if r["i"] == NA else HORIZON - r["i"]) != m["follow_up"]),
        failures(lambda r, m, s: sum(s.failed) != m["failed_looks"] or sum(
            e not in schedule for e in r["look_ends"]) != m["event_looks"]),
        failures(lambda r, m, s: not {d[0] for d in m["failed_decisions"]} <= {
            e for e, f in zip(r["look_ends"], s.failed) if f}),
        failures(lambda r, m, s: r["i"] != NA and (
            r["exposure_looks_on_schedule"] + r["exposure_looks_off_schedule"] != r["exposure_looks"]
            or r["failed_looks_on_schedule"] + r["failed_looks_off_schedule"]
            != len(r["failed_looks_in_the_stretch"]))),
        sum(sum(r["status_at_the_horizon"] == s for r in mine for s in (NEVER, KEPT, BACK, LOST))
            != rule["factors"]["units"] for mine in arms),
        sum(total(mine, "opportunities") != total(mine, "exposure_looks") + sum(
            r["k"] != NA for r in mine) for mine in arms),
        failures(lambda r, m, s: not m["complete"])
        + (len({r["start"] for r in rows}) != rule["starts"])]
    # Six of each unit-arm; two of each arm; the number of starts and, of each unit-arm, `complete`.
    tested = [len(rows)] * 6 + [len(arms)] * 2 + [1 + len(rows)]
    names = protocol["deliverables"]["D1"]["checks"]
    if len(names) != len(failed):
        raise Refused("the protocol has other checks of D1 than this module")
    return [{"check": n, "compared": t, "failed": f} for n, t, f in zip(names, tested, failed)]


def total(rows: Iterable[Json], name: str) -> int:
    return sum(r[name] for r in rows if r[name] != NA)


def reconciled(protocol: Json, arm: str, rows: Sequence[Json], table: Json) -> List[Json]:
    """The stored rows of the registered table, then the verified counts, of one arm."""
    first = sorted(r["i"] for r in rows if r["i"] != NA)
    risk = [r for r in rows if any(r["recovered_at_look"][:-1])]
    lost = sum(r["losses"] != [] for r in risk)
    horizon = sum(r["recovered_at_look"][-1] for r in rows)
    known = protocol["reconciliation"]["T15_final"]
    at_risk, with_loss = known["values"][arm]
    found = [(f"results.json: {n}", mine, table[n]) for n, mine in (
        ("units", len(rows)), ("recovered at the horizon", horizon),
        ("recovered at some look", len(first)), ("first recovery", first),
        ("follow-up", sorted(HORIZON - i for i in first)), ("at risk", len(risk)), ("relapsed", lost),
        ("looks of relapses", sorted(e for r in risk for e in r["losses"])))]
    found += [(f"verified count: {n}", mine, theirs) for n, mine, theirs in (
        ("units", len(rows), known["units"]), ("at-risk units", len(risk), at_risk),
        ("of them with a first loss", lost, with_loss),
        ("recovered at the horizon", horizon, known["recovered_at_the_horizon"].get(arm)))
        if theirs is not None]
    return [{"quantity": n, "computed": a, "registered": b, "equal": a == b} for n, a, b in found]


def coverage_cells(coverage: Json) -> List[Json]:
    why = collections.Counter(o["reason"] for o in coverage["omissions"])
    return [{"column": c, "over": "expected keys", "value": n, "denominator": coverage["original"]}
            for c, n in (("original", coverage["original"]), ("observed", coverage["observed"]),
                         *((f"usable: {need}", n) for need, n in coverage["usable"].items()),
                         *((f"omissions: {r}", why[r]) for r in ORDER))]


Measure = Callable[[Json], int]


def tables_d1(rows: Sequence[Json], levels: Sequence[Json], coverage: Json,
              schedule: Sequence[int]) -> Dict[str, List[Json]]:
    """Every cell of T1.1 to T1.9. A cell is a sum over the units that its `over` names."""
    out: Dict[str, List[Json]] = {f"T1.{n}": [] for n in range(1, 10)}
    statuses = (NEVER, KEPT, BACK, LOST)

    def status(name: str) -> Measure:
        return lambda r: r["status_at_the_horizon"] == name

    def equal(name: str, value: Any, lost: Optional[bool] = None) -> Measure:
        return lambda r: r[name] == value and lost in (None, r["k"] != NA)

    def bin_(low: int, lost: Optional[bool] = None) -> Measure:
        return lambda r: r["i"] != NA and min(r["exposure_looks"], 2) == low and lost in (
            None, r["k"] != NA)

    def length(name: str, n: int) -> Measure:
        return lambda r: len(r[name]) == n

    def values(mine: Sequence[Json], name: str) -> List[int]:
        return sorted({r[name] for r in mine} - {NA})
    endings = ((True, "with a first loss"), (False, "without a first loss"))
    bins = ((0, "0"), (1, "1"), (2, "2 or more"))
    summed: List[Tuple[str, Measure]] = [
        ("first losses", lambda r: r["k"] != NA), ("opportunities", lambda r: total([r], "opportunities"))]

    for level in levels:
        arm = level["arm"]
        mine = [r for r in rows if r["arm"] == arm]

        def cells(table: str, name: Json, measure: Measure, units: Sequence[Json] = mine,
                  over: Sequence[str] = (ALL, RISK)) -> None:
            for word, among in zip(over, (units, [r for r in units if r["at_risk"]])):
                out[table].append({"arm": arm, **name, "over": word, "value": sum(map(measure, among)),
                                   "denominator": len(among)})

        def units_of(table: str, name: str, measure: Measure) -> None:
            cells(table, {"row": name, "column": "units"}, measure)
        for i in values(mine, "i"):
            units_of("T1.1", str(i), equal("i", i))
        units_of("T1.1", "never", status(NEVER))
        for lost, words in endings:
            for e in values(mine, "exposure_episodes"):
                units_of("T1.2", f"{e}, {words}", equal("exposure_episodes", e, lost))
            for low, name in bins:
                units_of("T1.3", f"bin {name}, {words}", bin_(low, lost))
            for n in values(mine, "exposure_looks"):
                units_of("T1.3", f"value {n}, {words}", equal("exposure_looks", n, lost))
        units_of("T1.3", "recovered at the horizon alone", equal("i", HORIZON))
        for table in ("T1.2", "T1.3"):
            units_of(table, NEVER, status(NEVER))
        for column, measure in (*summed, ("exposure looks", lambda r: total([r], "exposure_looks"))):
            cells("T1.4", {"column": column}, measure)
        kinds: List[Tuple[str, Measure]] = [
            ("successful and on the schedule", lambda r: total([r], "exposure_looks_on_schedule")),
            ("successful and off it", lambda r: total([r], "exposure_looks_off_schedule")),
            ("failed and on the schedule", lambda r: total([r], "failed_looks_on_schedule")),
            ("failed and off it", lambda r: total([r], "failed_looks_off_schedule"))]
        for on, words in ((True, "on the schedule"), (False, "off the schedule")):
            def decided(r: Json, on: bool = on) -> int:
                ends = r["failed_looks_that_had_decided"]
                return 0 if ends == NA else sum((e in schedule) == on for e in ends)
            kinds += [(f"failed and had decided a structural change, {words}", decided),
                      (f"the look of the loss, {words}", equal("look_of_loss_on_schedule", on))]
        for name, measure in kinds:
            cells("T1.5", {"row": name, "column": "looks"}, measure)
            cells("T1.5", {"row": name, "column": "units with one"},
                  lambda r, m=measure: m(r) > 0)                     # type: ignore[misc]
        for name in statuses:
            units_of("T1.6", name, status(name))
        for name in ("losses", "returns"):
            for n in sorted({len(r[name]) for r in mine}):
                units_of("T1.6", f"{name}: {n}", length(name, n))
        for n in values(mine, "recovered_episodes"):
            units_of("T1.6", f"recovered_episodes: {n}", equal("recovered_episodes", n))
        for start in dict.fromkeys(r["start"] for r in rows):
            here, own = [r for r in mine if r["start"] == start], ("the units of the start",
                                                                   "its at-risk units")
            columns: List[Tuple[str, Measure]] = [
                ("units", lambda r: 1), ("recovered at some look", lambda r: r["i"] != NA),
                (RISK, lambda r: r["at_risk"]), *summed, *((s, status(s)) for s in statuses)]
            for column, measure in columns:
                cells("T1.7", {"start": start, "column": column}, measure, here, own)
            for low, name in bins:                         # over the at-risk units alone
                cells("T1.7", {"start": start, "column": f"exposure looks, bin {name}"}, bin_(low),
                      [r for r in here if r["at_risk"]], own[1:])
        out["T1.8"] += [{"arm": arm, "row": q["quantity"], "column": c, "over": ALL, "value": q[c],
                         "denominator": len(mine)} for q in level["reconciliation"]
                        if integer(q["computed"]) for c in ("computed", "registered")]
    out["T1.9"] = coverage_cells(coverage)
    return out


def body_d1(protocol: Json, load: Reader) -> Json:
    """The body that the input files give. With an omission it is the coverage alone: each stored
    field is required, and the pass `d1` writes no result then."""
    found = count_final(protocol, load, {})[0].result()[0]
    coverage = {k: found[k] for k in ("original", "observed", "usable", "omissions")}
    if coverage["omissions"]:
        return {"coverage": coverage}
    schedule, seen, table = stored_d1(protocol, load)
    rows = [row_d1(key, s, schedule) for key, s in seen.items()]
    levels = [{"arm": a, "reconciliation": reconciled(
        protocol, a, [r for r in rows if r["arm"] == a], table[a])}
        for a in protocol["populations"]["D1"]["arms"]]
    return {"rows": {"unit-arm": rows, "arm": levels},
            "tables": tables_d1(rows, levels, coverage, schedule), "coverage": coverage,
            "checks": checks_d1(protocol, rows, seen, schedule)}


def texts_in(value: Any) -> Set[str]:
    parts = [*value, *value.values()] if thing(value) else value if isinstance(value, list) else []
    return {value} if text(value) else {t for p in parts for t in texts_in(p)}


def compare_result(protocol: Json, which: str, body: Any, mine: Json) -> Tuple[int, List[Json]]:
    """The whole body of the result file of a deliverable with `mine`."""
    levels = {x["per"]: x["key"] for x in protocol["deliverables"][which]["rows"]}
    c = Comparison({*texts_in(mine), NEVER, KEPT, BACK, LOST})

    def part(value: Any, name: str) -> Any:
        return value.get(name, OTHER) if thing(value) else OTHER

    def names(at: Sequence[Any], theirs: Any, ours: Iterable[str]) -> None:
        c.check([*at, "names"], sorted(theirs) if thing(theirs) else OTHER, sorted(ours))

    def listed(at: Sequence[Any], theirs: Any, ours: Sequence[Json], by: Sequence[str],
               ordered: bool = True) -> None:
        """Objects matched by what they have under `by`; then each field of each."""
        c.check([*at, "is a list"], int(isinstance(theirs, list)), 1)
        found: Dict[Key, Json] = {}
        for n, entry in enumerate(theirs if isinstance(theirs, list) else ()):
            key = (tuple(entry.get(b) for b in by) if by else (n,)) if thing(entry) else ()
            valid = bool(key) and all(x is None or integer(x) or isinstance(x, (bool, str)) for x in key)
            c.check([*at, n, "has a key"], int(valid), 1)
            if valid:
                c.check([*at, *key, "entries"], 1 + (key in found), 1)
                found[key] = entry
        known = {tuple(x.get(b) for b in by) if by else (n,): x for n, x in enumerate(ours)}
        if ordered:
            c.check([*at, "is in order"], int(list(found) == list(known)), 1)
        for key in {**known, **found}:
            c.check([*at, *key, "is listed"], int(key in found), int(key in known))
            if key in found and key in known:
                names([*at, *key], found[key], known[key])
                for field, value in known[key].items():
                    if field == "reconciliation":
                        listed([*at, *key, field], part(found[key], field), value, ["quantity"], False)
                    else:
                        c.check([*at, *key, field], part(found[key], field), value)

    names(["body"], body, mine)
    rows, tables, coverage = (part(body, n) for n in ("rows", "tables", "coverage"))
    names(["rows"], rows, mine["rows"])
    for level, ours in mine["rows"].items():
        listed([level], part(rows, level), ours, levels[level])
    names(["tables"], tables, mine["tables"])
    for table, cells in mine["tables"].items():
        listed([table], part(tables, table), cells, [
            "arm", "start", "injection", *(["unit"] if which in ("D4", "D8") else []), "row", "column",
            "over"], which in ("D4", "D8"))
    names(["coverage"], coverage, mine["coverage"])
    for name in ("original", "observed", "omissions"):
        c.check(["coverage", name], part(coverage, name), mine["coverage"][name])
    usable = part(coverage, "usable")
    names(["coverage", "usable"], usable, mine["coverage"]["usable"])
    for need, n in mine["coverage"]["usable"].items():
        c.check(["coverage", "usable", need], part(usable, need), n)
    listed(["checks"], part(body, "checks"), mine["checks"], ["check"])
    # I4: with one of these the pass should have ended without a result, whatever the file says.
    if which != "D8":                                      # no number is registered: the keys are of D1
        c.check(["registered number of keys"], mine["coverage"]["original"],
                protocol["populations"][which]["expected"] or protocol["populations"][which][
                    "parent_expected"])
    for x in mine["checks"]:
        c.check([x["check"], "holds here"], x["failed"], 0)
    for row in mine["rows"].get("arm", ()):
        for q in row["reconciliation"]:                    # a difference from [G] is a finding
            if not q["quantity"].startswith("[G]"):
                c.check([row["arm"], q["quantity"], "is equal here"], int(q["equal"]), 1)
    return c.compared, c.wrong


def result_audit(protocol: Json, given: "Given", name: str, mine: Json, more: str = "",
                 further: Callable[[], Mapping[str, bool]] = dict, read: Optional[Set[str]] = None
                 ) -> Tuple[Json, int]:
    """Compares the result file of a deliverable with `mine`, which is complete before the file is
    opened. `further` gives the checks on another file, made after that. `read`: the keys of the inputs
    that had to be read for `mine`, when these can be fewer than the permissions open."""
    if "rows" not in mine:
        return output_record(
            protocol, "nothing: expected keys are omitted, so there should be no result", 0, [
                {"at": ["an omission"], "report": None, "count": o}
                for o in mine["coverage"]["omissions"]], {}, mine["coverage"])
    path = next(o["path"] for o in protocol["outputs"]["results"] if o["holds"] == name)
    report: Any = json.loads(given.outputs[name.lower()].read_bytes())
    compared, wrong = compare_result(
        protocol, name, report.get("body") if thing(report) else None, mine)
    checks = header_checks(protocol, report, name, given)
    head = report["header"] if checks["header: the names"] else {}
    earlier = {p["writes"]: given.outputs[p["key"]] for p in protocol["passes"]
               if p["writes"] in given.entry["reads_outputs"] and p["writes"] != path}
    checks["header: the inputs, in order, with their digests"] = same(head.get("inputs"), [
        *({"path": x["path"], "sha256": given.digests[x["path"]]}
          for x in opened(protocol, given.entry) if read is None or x["key"] in read),
        *({"path": o["path"], "sha256": hashes(earlier[o["path"]])[0]}
          for o in protocol["outputs"]["results"] if o["path"] in earlier)])
    checks["header: commit"] = text(head.get("commit")) and re.fullmatch(
        "[0-9a-f]{40}", head["commit"]) is not None
    checks["header: tools"] = thing(head.get("tools")) and set(head["tools"]) == {"python"} and text(
        head["tools"]["python"])
    return output_record(
        protocol, f"the body of {Path(path).name}, whole, with the rows, cells, checks, reconciliation "
        "and coverage computed from the input files before the result was opened, and its header" + more,
        compared, wrong, {**checks, **further()}, mine["coverage"])


def d1_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """As `preflight_audit`, for `d1_final.json`."""
    return result_audit(protocol, given, "D1", body_d1(protocol, load))


# ── 5. D2 and D3 ────────────────────────────────────────────────────────────────────────────
#: pomdp/hybrid.py::ENDS and tests/t14_runs.py::S_ARM with the keys of LLM_ARMS, copied.
ENDS = ("incomplete", "patch limit", "nothing better", "no repair", "tests quiet", "rounds used")
T14_ARMS = ("S", "L", "LS", "H", "HT")
#: What tests/t14_runs.py::write_raw stores as the format and the set of final_wedge.json.
WEDGE_FORM = ("maaos-t14/1", "a")
#: definitions.D2.limits: patches, rounds. LS applies one patch a round.
LIMITS = {"S": (12, 0), "LS": (3, 3), "H": (12, 3)}
RUNS, EQUIVALENT, NOT = "200 runs", "equivalent", "not equivalent"
AT_END = ("equivalent at the end", "not equivalent at the end", "sum")


class Step(NamedTuple):
    """An applied patch and the document after it."""
    stored: str                                            # its text, in replay form
    group: List[str]
    derived: List[str]
    digest: str
    equivalent: bool
    facts: Json                                            # of raw.runs[].steps[], ties read out


class Run(NamedTuple):
    key: Key
    start: bool
    start_digest: str
    steps: List[Step]
    end: str = "nothing better"
    incomplete: Optional[str] = None

    def statuses(self) -> List[bool]:
        return [self.start, *(s.equivalent for s in self.steps)]

    def changes(self) -> Dict[int, str]:
        """step -> gain or loss"""
        known = self.statuses()
        return {n: "gain" if known[n] else "loss" for n in range(1, len(known))
                if known[n] != known[n - 1]}

    def steps_of(self, change: str) -> List[int]:
        return [n for n, c in self.changes().items() if c == change]

    def first(self) -> Optional[bool]:
        return self.steps[0].equivalent if self.steps else None

    def last(self) -> bool:
        return self.statuses()[-1]

    def endpoint_loss(self) -> bool:
        return self.first() is True and not self.last()

    def breaking(self) -> int:
        """Of an endpoint loss. The last loss begins the final stretch, since the end is not
        equivalent."""
        return self.steps_of("loss")[-1]


def decision_lists(document: Json) -> Iterator[Tuple[str, List[Json]]]:
    """Every list of cases with its node."""
    for s in document["domain"]["skills"]:
        if s.get("outcome_cases"):
            yield f"{s['name']}/outcome", s["outcome_cases"]
        for channel, cases in (s.get("observation_cases") or {}).items():
            yield f"{s['name']}/observation/{channel}", cases


def priced(document: Json) -> Set[Key]:
    """Every dependency, without its sign, and every effect that a document writes."""
    found: Set[Key] = {(node, canonical(a["equals"] if "equals" in a else a["literal"]))
                       for node, cases in decision_lists(document) for c in cases for a in c["when"]}
    for s in document["domain"]["skills"]:
        for o in s.get("outcomes") or [{"label": s["outcome_label"], "effects": s.get("effects", [])}]:
            found |= {(s["name"], o["label"], e["positive"], canonical(e["predicate"]))
                      for e in o["effects"]}
    return found


def named(distribution: Json) -> Optional[str]:
    """The parameter that a distribution names."""
    p = distribution.get("bernoulli", {}).get("p")
    return p["parameter"] if thing(p) else None


def derived_kinds(operations: Sequence[Json], before: Any, after: Any) -> List[str]:
    """The flags of operation_kinds.derived, in its order, from the lineages before and after. What a
    case has just before an operation is followed through the patch by its id."""
    old, new = before.document(), after.document()
    now = {t.id: json.loads(t.content)["distribution"] for t in before.retired}
    for node, cases in decision_lists(old):
        now.update(zip(before.ids(node), (c["distribution"] for c in cases)))
    converts, written = False, []
    for i, op in enumerate(operations):
        kind = op["op"]
        if kind == "replace_skill":                        # only its `ids` can be named again
            body = {"domain": {"skills": [{**op["body"], "name": op["skill"]}]}}
            for node, cases in decision_lists(body):
                now.update(zip((op.get("ids") or {}).get(node, ()), (c["distribution"] for c in cases)))
        if kind not in ("split_case", "set_distribution", "add_case"):
            continue
        case = op["case"] if kind == "set_distribution" else f"new:{i}"
        if kind == "set_distribution" and "deterministic" in op["distribution"]:
            converts |= "bernoulli" in now[case]
        now[case] = op["distribution"]
        written.append((case.replace("new:", f"{after.entries[-1].id}."), named(op["distribution"])))
    added = {op["name"] for op in operations if op["op"] == "add_parameter"}
    users = {case: named(c["distribution"]) for node, cases in decision_lists(new)
             for case, c in zip(after.ids(node), cases)}
    hidden = {h["p"]["parameter"] for h in new["problem"].get("hidden_prior") or () if thing(h["p"])}
    ties = any(p is not None and p not in added and (
        p in hidden or any(q == p and other != case for other, q in users.items()))
        for case, p in written)
    free = ties and priced(new) <= priced(old) | priced(before.origin())
    return [name for name, holds in (("one_label_conversion", converts), ("parameter_tying", ties),
                                     ("tying_at_no_cost", free)) if holds]


class Meaning:
    """The shared definition layer: what a stored patch does to a document, and whether the family of
    a document is that of the true one, a privileged input that is read for this alone."""

    def __init__(self, protocol: Json) -> None:
        from pomdp import patch
        from tests.t12_corpus import base_document
        from tests.t13_eval import compare_families
        from tests.t13_runs import door_injections
        self.patch, self.compare, self.true = patch, compare_families, base_document("wedge")
        self.starts = {x.start.id: x.document for x in door_injections("wedge")}
        self.closed = protocol["operation_kinds"]["closed_list"]
        self.known: Dict[str, bool] = {}

    def family(self, lineage: Any) -> bool:
        if lineage.text not in self.known:
            self.known[lineage.text] = self.compare(self.true, lineage.document()).family
        return self.known[lineage.text]

    def run(self, key: Key, stored: Json) -> Run:
        """A run with every document built again and its sha256 checked."""
        now = self.patch.open_lineage(self.starts[key[0]])
        start, steps = now, []
        for n, (words, expected, facts) in enumerate(zip(
                stored["patches"], stored["documents"], stored["steps"]), 1):
            if any(int(k) >= n - 1 for k in re.findall(r"@(\d+)\.", words)):
                raise Refused(f"patch {n} of {list(key)} names a patch that is not before it")
            group = [op.get("op") for op in json.loads(words)]
            if not set(group) <= set(self.closed):
                raise Refused(f"patch {n} of {list(key)} has an operation outside the closed list")
            operations = json.loads(re.sub(
                r"@(\d+)\.", lambda m: now.entries[int(m[1])].id + ".", words))
            after = self.patch.commit(now, self.patch.apply(now, [
                self.patch.operation_from_json(op) for op in operations]),
                self.patch.PatchStamp("replay", "tests.t16a_audit"))
            found = hashlib.sha256(after.text.encode()).hexdigest()
            if found != expected:
                raise Refused(f"the document after patch {n} of {list(key)} has not the stored digest")
            steps.append(Step(words, group, derived_kinds(operations, now, after), found,
                              self.family(after), facts))
            now = after
        if stored["end"] not in ENDS:
            raise Refused(f"{list(key)} has an end that pomdp/hybrid.py does not know")
        return Run(key, self.family(start), hashlib.sha256(start.text.encode()).hexdigest(), steps,
                   stored["end"], stored["incomplete"])


def runs_t14(protocol: Json, load: Reader, arms: Sequence[str]) -> List[Run]:
    """The runs of these arms in the order of populations.D2, each once; `count_t14` has shown that
    every key is there with its fields."""
    given, rule = load("t14/final_wedge.json"), protocol["populations"]["D2"]
    if (given["format"], given["set"]) != WEDGE_FORM:
        raise Refused("t14/final_wedge.json has not the format and the set of its writer")
    raw = given["raw"]
    rows, texts, documents = raw["rows"], raw["texts"], raw["documents"]
    stored: Dict[Key, Json] = {}
    for values in raw["runs"]:
        run = dict(zip(COLUMNS, values))
        if len(values) != len(COLUMNS) or not integer(run["row"]) or not 0 <= run["row"] < len(rows):
            raise Refused("a run of the raw block is malformed or names no row")
        stage, injection, _, _, stream, _ = rows[run["row"]]
        if stage != STAGE or injection not in rule["injections"]:
            continue
        if run["arm"] not in T14_ARMS:
            raise Refused("a run of the raw block has an unknown arm")
        if run["arm"] in arms:
            stored[injection, stream, run["arm"]] = {
                **run, "patches": [texts[p] for p in run["patches"]],
                "documents": [documents[p] for p in run["documents"]],
                "steps": [{**s, "group": [texts[p] for p in s.get("group", ())]} for s in run["steps"]]}
    meaning = Meaning(protocol)
    return [meaning.run(key, stored[key]) for key in (
        (i, s, a) for i in rule["injections"] for s in rule["streams"] for a in arms)]


def rows_d2(r: Run) -> Tuple[Json, List[Json]]:
    """The row of a run and the rows of its patches, by definitions.D2."""
    key = dict(zip(("injection", "stream", "arm"), r.key))
    acquired = next((n for n, good in enumerate(r.statuses()) if good), None)
    gains, losses, changes = r.steps_of("gain"), r.steps_of("loss"), r.changes()
    return {
        **key, "applied_patches": [json.loads(s.stored) for s in r.steps],
        "document_digests": [s.digest for s in r.steps], "digests_checked": len(r.steps),
        "start_status": r.start, "status_after_every_patch": [s.equivalent for s in r.steps],
        "end_status": r.last(), "first_status": NA if r.first() is None else r.first(),
        "first_acquisition": NA if acquired is None else acquired, "number_of_losses": len(losses),
        "number_of_gains": len(gains),
        "returned_after_a_loss": any(g > losses[0] for g in gains) if losses else NA,
        "proposers_of_each_patch": [s.facts["proposers"] for s in r.steps] or NA,
        "further_edits": NA if acquired is None else len(r.steps) - acquired, "end_reason": r.end,
        "incomplete": NA if r.incomplete is None else r.incomplete}, [{
            **key, "step": n,
            "kinds_at_every_gain_and_loss": {"change": changes[n], "group": s.group}
            if n in changes else NA,
            "derived_kinds_at_every_gain_and_loss": s.derived if n in changes else NA}
            for n, s in enumerate(r.steps, 1)]


FIRST, END, LOSSES, GAINS = "first-equivalent", "end-equivalent", "endpoint losses", "endpoint gains"


def panel(runs: Sequence[Run]) -> Dict[str, int]:
    return {FIRST: sum(r.first() is True for r in runs), END: sum(r.last() for r in runs),
            LOSSES: sum(r.endpoint_loss() for r in runs),
            GAINS: sum(r.first() is False and r.last() for r in runs),
            "no applied patch": sum(not r.steps for r in runs)}


def arm_d2(protocol: Json, arm: str, runs: Sequence[Run]) -> Json:
    """The identity under both conventions, and the verified count and the figures of [G]."""
    counts, rest = panel(runs), sum(not r.steps and r.start for r in runs)
    known = protocol["reconciliation"]
    identity = {}
    for words, first, term in (("after the first applied patch", counts[FIRST], rest),
                               ("first model = start", counts[FIRST] + rest, 0)):
        identity[words] = {
            FIRST: first, LOSSES: counts[LOSSES], GAINS: counts[GAINS],
            "equivalent runs with no applied patch": term, END: counts[END],
            "holds": first - counts[LOSSES] + counts[GAINS] + term == counts[END]}
    return {"arm": arm, "identity": identity, "reconciliation": [
        {"quantity": q, "computed": counts[n], "registered": v, "equal": counts[n] == v}
        for q, n, v in ((f"verified count: {END}", END, known["T14"]["values"][arm]), *(
            (f"[G]: {n}", n, v) for n, v in zip(known["G"]["quantity"], known["G"]["values"][arm])))]}


def word(x: Any) -> str:
    return x if text(x) else str(x) if integer(x) else "yes" if x else "no"


def joined(names: Iterable[str]) -> str:
    return " + ".join(names) or "none"


def tables_d2(protocol: Json, runs: Sequence[Run], levels: Sequence[Json], coverage: Json
              ) -> Dict[str, List[Json]]:
    out: Dict[str, List[Json]] = {f"T2.{n}": [] for n in range(1, 8)}
    for level in levels:
        arm = level["arm"]
        mine = [r for r in runs if r.key[2] == arm]
        somewhere = [r for r in mine if any(r.statuses())]

        def cell(table: str, name: Json, over: Optional[str], value: Any, among: int) -> None:
            out[table].append({"arm": arm, **name, **(
                {} if over is None else {"over": over, "denominator": among}), "value": value})

        def crossed(table: str, row: str, here: Sequence[Run]) -> None:
            good = sum(r.last() for r in here)
            for column, value in zip(AT_END, (good, len(here) - good, len(here))):
                cell(table, {"row": row, "column": column}, RUNS, value, len(mine))
        for row, status in ((EQUIVALENT, True), (NOT, False)):
            crossed("T2.1", row, [r for r in mine if r.first() is status])
            crossed("T2.2", row, [r for r in mine if (r.first() if r.steps else r.start) is status])
        crossed("T2.1", "no applied patch", [r for r in mine if not r.steps])
        for injection in protocol["populations"]["D2"]["injections"]:
            here = [r for r in mine if r.key[0] == injection]
            for column, value in panel(here).items():
                cell("T2.3", {"injection": injection, "column": column}, "20 runs", value, len(here))
        for q in level["reconciliation"]:
            if q["quantity"].startswith("[G]"):
                for column, name in (("computed", "computed"), ("figure of [G]", "registered"),
                                     ("equal", "equal")):
                    cell("T2.4", {"row": q["quantity"][5:], "column": column}, RUNS, int(q[name]),
                         len(mine))

        for row, name in (                                 # each value that a run of the arm has
                ("step of first acquisition", "first_acquisition"),
                ("number of losses", "number_of_losses"), ("number of gains", "number_of_gains"),
                ("returned after a loss", "returned_after_a_loss"),
                ("equivalent at the end", "end_status"), ("applied patches", "digests_checked"),
                ("further edits", "further_edits")):
            has = [word(rows_d2(r)[0][name]) for r in mine]
            among = [word(rows_d2(r)[0][name]) for r in somewhere]
            for shown in sorted(set(has)):
                for over, listed in ((RUNS, has), ("runs equivalent at any step", among)):
                    cell("T2.5", {"row": f"{row}: {shown}", "column": "runs"}, over,
                         listed.count(shown), len(listed))

        columns = [("gains", "the gains", [r.steps[n - 1] for r in mine for n in r.steps_of("gain")]),
                   ("losses", "the losses", [r.steps[n - 1] for r in mine for n in r.steps_of("loss")]),
                   ("endpoint losses, by the breaking patch", "the endpoint losses",
                    [r.steps[r.breaking() - 1] for r in mine if r.endpoint_loss()])]
        for column, over, patches in columns:
            groups = [joined(s.group) for s in patches]
            for group in sorted({joined(s.group) for _, _, some in columns for s in some}):
                cell("T2.6", {"row": f"group: {group}", "column": column}, over, groups.count(group),
                     len(patches))
            kinds = protocol["operation_kinds"]
            for prefix, names, held in (
                    ("kind", kinds["closed_list"], [set(s.group) for s in patches]),
                    ("derived kind", kinds["derived"], [set(s.derived) for s in patches])):
                for kind in names:
                    cell("T2.6", {"row": f"{prefix}: {kind}", "column": column}, over,
                         sum(kind in h for h in held), len(patches))

        for reason in ENDS:
            cell("T2.7", {"row": f"end: {reason}", "column": "runs"}, RUNS,
                 sum(r.end == reason for r in mine), len(mine))
        sets = [joined(sorted(set(s.facts["proposers"]))) for r in mine for s in r.steps]
        for who in sorted(set(sets)):
            cell("T2.7", {"row": f"proposers: {who}", "column": "applied patches"}, "applied patches",
                 sets.count(who), len(sets))
        for what, limit in zip(("patches", "rounds"), LIMITS[arm]):
            cell("T2.7", {"row": f"at most: {what}", "column": "the limits of the arm"}, None, limit, 0)
    return {**out, "T2.8": coverage_cells(coverage)}


def checks_of(protocol: Json, name: str, found: Sequence[Tuple[int, int]]) -> List[Json]:
    """(compared, failed) for each check of the protocol; `compared` as in `checks_d1`."""
    names = protocol["deliverables"][name]["checks"]
    if len(names) != len(found):
        raise Refused(f"the protocol has other checks of {name} than this module")
    return [{"check": n, "compared": t, "failed": f} for n, (t, f) in zip(names, found)]


def listed_starts(load: Reader) -> Dict[str, str]:
    return {x["id"]: x["sha256"] for x in load("t14/protocol.json")["starts"]["A"]}


def coverage_t14(protocol: Json, load: Reader, name: str) -> Json:
    found = next(c for c in count_t14(protocol, load, {}) if c.name == name).result()[0]
    return {k: found[k] for k in ("original", "observed", "usable", "omissions")}


def body_d2(protocol: Json, load: Reader) -> Json:
    """As `body_d1`: with an omission, the coverage alone."""
    coverage = coverage_t14(protocol, load, "D2")
    if coverage["omissions"]:
        return {"coverage": coverage}
    arms = protocol["populations"]["D2"]["arms"]
    runs, starts = runs_t14(protocol, load, arms), listed_starts(load)
    made = [rows_d2(r) for r in runs]
    levels = [arm_d2(protocol, a, [r for r in runs if r.key[2] == a]) for a in arms]
    patches = [p for _, mine in made for p in mine]
    # A digest that differs, lists of other lengths and an unknown operation were refused above.
    checks = [(len(runs), sum(r.start_digest != starts[r.key[0]] for r in runs)), (len(patches), 0),
              (len(runs), 0),
              (len(arms), sum(not all(x["holds"] for x in v["identity"].values()) for v in levels)),
              (len(arms), sum(not v["reconciliation"][0]["equal"] for v in levels)), (len(patches), 0)]
    return {"rows": {"run": [row for row, _ in made], "patch": patches, "arm": levels},
            "tables": tables_d2(protocol, runs, levels, coverage), "coverage": coverage,
            "checks": checks_of(protocol, "D2", checks)}


def d2_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """As `preflight_audit`, for `d2_t14.json`."""
    return result_audit(protocol, given, "D2", body_d2(protocol, load))


class Choice(NamedTuple):
    row: Json                                              # of the level 'selection'
    population: List[Run]
    run: Optional[Run]


def select(protocol: Json, runs: Mapping[Key, Optional[Run]]) -> Choice:
    """selection_D3 on the parent keys (injection, stream), None for a run without its history."""
    rule, kinds = protocol["selection_D3"], protocol["operation_kinds"]["closed_list"]
    order, one = protocol["populations"]["D2"]["injections"], rule["step_1_match"]
    keys = sorted(runs, key=lambda k: (order.index(k[0]), k[1]))
    missing = [k for k in keys if runs[k] is None]
    found, fallback, none, gap = rule["which_case"]
    names = ("which_case", "population", "matches_of_step_1", "frequency_of_kinds", "chosen_kind",
             "selected_run")
    if keys and len(missing) == len(keys):
        return Choice(dict(zip(names, (gap, None, None, None, None, NA))), [], None)
    population = [r for k in keys if (r := runs[k]) is not None and r.endpoint_loss()]
    competing = [k for k in kinds if k not in rule["step_2_fallback"]["not_competing"]]
    alone = [r for r in population if not set(r.steps[r.breaking() - 1].group) & set(competing)]
    if alone:
        raise Refused("a breaking patch holds no competing kind: " + "; ".join(
            f"{list(r.key)}, patch {r.breaking()}, {r.steps[r.breaking() - 1].group}, statuses "
            f"{r.statuses()}" for r in alone))

    def described(r: Run) -> bool:
        return r.key[0] in one["injections"] and any(
            op["op"] in one["operations"] and op["node"] == one["node"]
            and one["distribution"] in op["distribution"]
            for op in json.loads(r.steps[r.breaking() - 1].stored))
    matches = [r for r in population if described(r)]
    first = keys.index(matches[0].key[:2]) if matches else len(keys)
    if any(keys.index(k) < first and (not matches or k[0] in one["injections"]) for k in missing):
        raise Refused("a run without its history could change the selection, and none is made")
    here = [list(r.key[:2]) for r in matches]
    if matches:
        return Choice(dict(zip(names, (found, len(population), here, NA, NA, here[0]))), population,
                      matches[0])
    holds = {k: [r for r in population if k in r.steps[r.breaking() - 1].group] for k in kinds}
    frequency = {k: {"runs": len(holds[k]), "competes": k in competing} for k in kinds}
    if not population:
        return Choice(dict(zip(names, (none, 0, here, frequency, NA, NA))), [], None)
    kind = max(competing, key=lambda k: len(holds[k]))      # the first of the most frequent
    run = holds[kind][0]
    return Choice(dict(zip(names, (fallback, len(population), here, frequency, kind,
                                   list(run.key[:2])))), population, run)


def at_break(r: Run) -> Json:
    """The breaking patch of an endpoint loss; a crossing is a loss, and the earlier ones are named."""
    n = r.breaking()
    return {"step": n, "group": r.steps[n - 1].group, "derived kinds": r.steps[n - 1].derived,
            "earlier crossings": r.steps_of("loss")[:-1]}


def tables_d3(chosen: Choice, coverage: Json) -> Dict[str, List[Json]]:
    row, run, size = chosen.row, chosen.run, len(chosen.population)
    out: Dict[str, List[Json]] = {"T3.1": [], "T3.2": [], "T3.3": coverage_cells(coverage)}

    def cells(name: Json, **values: Any) -> None:
        out["T3.1"].extend({**name, "column": c, "over": "the endpoint losses of arm S", "value": int(v),
                            "denominator": size} for c, v in values.items())
    matches = len(row["matches_of_step_1"])
    cells({"row": "step 1, match"}, runs=matches, chosen=matches > 0)
    cells({"row": "step 2, fallback"}, runs=0 if matches else size, chosen=not matches and size > 0)
    cells({"row": "step 3, empty population"}, runs=0, chosen=size == 0)
    cells({"row": "step 4, missing histories"}, runs=0, chosen=False)
    for r in chosen.population:                            # `select` has refused one that does not compete
        cells({"injection": r.key[0], "row": f"stream {r.key[1]}, patch {r.breaking()}"}, runs=1,
              competes=True, chosen=r is run)
    if not matches:
        for kind, x in row["frequency_of_kinds"].items():
            cells({"row": f"kind: {kind}"}, **x, chosen=kind == row["chosen_kind"])
    if run is not None:
        lines = [("start", run.start_digest, run.start, NA, NA, NA, False), *(
            (f"patch {n}", s.digest, s.equivalent, len(s.group), joined(s.group), joined(s.derived),
             n == run.breaking())
            for n, s in enumerate(run.steps, 1))]
        for name, *line in lines:
            out["T3.2"] += [{"row": name, "column": c, "over": "the applied patches of the run",
                             "value": v} for c, v in zip(
                ("digest", "status", "operations", "kinds", "derived kinds", "breaking"), line)]
    return out


def body_d3(protocol: Json, load: Reader) -> Json:
    """As `body_d1`: with an omission, the coverage alone. D2 needs every run and stops before."""
    coverage = coverage_t14(protocol, load, "D3")
    if coverage["omissions"]:
        return {"coverage": coverage}
    runs = runs_t14(protocol, load, ["S"])
    return result_d3(protocol, select(protocol, {r.key[:2]: r for r in runs}), coverage,
                     listed_starts(load))


def result_d3(protocol: Json, chosen: Choice, coverage: Json, starts: Mapping[str, str]) -> Json:
    run, rows = chosen.run, collections.defaultdict(list)
    for r in chosen.population:
        rows["run of the population"].append({
            "injection": r.key[0], "stream": r.key[1], "breaking_patch_of_every_run": at_break(r)})
    if run is not None:
        broken, step = at_break(run), run.steps[run.breaking() - 1]
        rows["step"] = [{"step": n, "chain_of_documents": d, "applied_patches": p,
                         "status_after_every_patch": s} for n, (d, p, s) in enumerate((
                             (run.start_digest, NA, run.start),
                             *((x.digest, json.loads(x.stored), x.equivalent) for x in run.steps)))]
        rows["selected run"] = [{
            "injection": run.key[0], "stream": run.key[1], "breaking_patch": broken["step"],
            "kinds_and_derived_kinds": {k: broken[k] for k in ("group", "derived kinds")},
            "earlier_crossings": broken["earlier crossings"], "end_reason": run.end}]
        rows["breaking step"] = [{
            "step": broken["step"], "tied": step.facts["tied"], "one_class": step.facts["one class"],
            "tie_group": [json.loads(x) for x in step.facts["group"]],
            "applied_member": step.facts["applied"], "pool_size": step.facts["pool"],
            "preference": step.facts["preference"], "proposers": step.facts["proposers"],
            "scores_of_the_step": "U", "rank_among_the_candidates": "U"}]
    size = len(chosen.population)
    wrong = run is not None and run.start_digest != starts[run.key[0]]
    # Two statements on the population; the digests after a patch and the competing kinds were refused
    # above where they fail; the agreement of the two computations is this audit itself.
    checks = [(2, 0), (len(rows["step"]), int(wrong)), (size, 0), (0, 0)]
    return {"rows": {"selection": [chosen.row], **{n: rows[n] for n in (
        "run of the population", "step", "selected run", "breaking step")}},
        "tables": tables_d3(chosen, coverage), "coverage": coverage,
        "checks": checks_of(protocol, "D3", checks)}


def d3_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """As `preflight_audit`, for `d3_trace.json`; and the first check of D3, on the file of D2."""
    completed(given.root, protocol, "d2_audit")
    mine = body_d3(protocol, load)

    def further() -> Mapping[str, bool]:
        tables = json.loads(given.outputs["d2"].read_bytes())["body"]["tables"]
        lost = [x["value"] for x in tables["T2.1"] if (x["arm"], x["row"], x["column"]) == (
            "S", EQUIVALENT, AT_END[1])]
        return {"d2_t14.json: T2.1 has as many endpoint losses as the population of D3": same(
            lost, [mine["rows"]["selection"][0]["population"]])}
    return result_audit(protocol, given, "D3", mine, ". The result file has 'compared' 0 in the check "
                        "that the two computations of the selection agree: this comparison makes that "
                        "check, and they agree when it has no mismatch", further)


# ── 6. D4 ───────────────────────────────────────────────────────────────────────────────────
#: tests/t15_eval.py::RAW_FORMAT and the set of the folder; pomdp/changes.py and pomdp/admissible.py:
#: the kinds of an event, the categories of a change and the status of a look's deployment.
VALIDATION_FORM = ("maaos-t15-raw/4", "validation")
CHANGE, WITHDRAW, STATUS = "change", "withdrawal", "status"
TESTED_CHANGE, FORCED, RELAXED = "T", ("F1", "F2"), "F1"
#: pomdp/deployment.py::EMPTY_ROOT.
NO_LOG = hashlib.sha256(b"").hexdigest()
SUCCESSFUL, FAILED, NO_LOOK = "successful", "failed", "none"
NEVER_DIFFERS = "none up to the horizon"
AFTER_REPAIR, AT_BLOCK_END = "right after the forced repair", "head at the end of the block"
BEFORE, TO_HORIZON = "block before", "block after, to the horizon"
TO_RECOVERY = "block after, to the recovery"
NOT_RECOVERED = "block after, to the horizon without a recovery"
#: The unit whose block after the repair ends at its recovery (definitions.D4.block_after).
RECOVERS = 35
LABELS = ("kept label alone", "added label alone", "both", "neither")
GIVEN = dict(zip(((True, False), (False, True), (True, True), (False, False)), LABELS))
HIDDEN = re.compile(r"(?<![\w.)])/+\w|[A-Za-z]:\\|\\\\\w|\w@\w")


def sealed(value: Any) -> str:
    """The digest under which the writer names a JSON value: `canonical` without the newline."""
    return hashlib.sha256(canonical(value)[:-1]).hexdigest()


def withheld(words: Optional[str]) -> Optional[str]:
    """A stored text, cut at its first ': ' when it holds an absolute path or an address."""
    return words if words is None or not HIDDEN.search(words) else words.split(": ")[0] + ": withheld"


class Look(NamedTuple):
    stored: Json
    head: Any                                              # the Projection in force after it
    bodies: List[Json]                                     # of its events, published or decided
    window: List[Tuple[int, int]]                          # (number of a record, count)

    def changes(self) -> List[Json]:
        return [] if self.stored["failed"] is not None else [
            b for b in self.bodies if b["kind"] == CHANGE]


Holds = Callable[..., None]


def link_checker(who: str, links: Sequence[str]) -> Holds:
    """Refuses at the first link that does not hold: the place, the number of the link, statements."""
    def holds(where: str, n: int, *statements: bool) -> None:
        if not all(statements):
            raise Refused(f"{who}, {where}: a link does not hold: {links[n]}")
    return holds


def chained_transactions(waiting: Sequence[Json], texts: Mapping[str, Json], start: str, holds: Holds
                         ) -> None:
    """The transactions alone, in order from the first: texts, bodies, records and roots."""
    before: Optional[Json] = None
    for d in waiting:
        receipt, record, bodies = d["receipt"], d["record"], d["bodies"]
        where = f"transaction {receipt['sequence']}"
        holds(where, 2, *(sealed(texts[record[n]]) == record[n] for n in ("document", "lineage")))
        last = (None, NO_LOG) if before is None else (before["deployment"], before["root"])
        holds(where, 3, [sealed(b) if thing(b) else b for b in bodies] == receipt["events"],
              all(thing(b) and (b["previous_deployment"], b["previous_root"]) == last
                  for b in bodies[:-1]), before is None and not bodies or before is not None
              and bool(bodies) and digest(bodies[-1]))
        holds(where, 4, sealed({**record, **{n: texts[record[n]] for n in ("document", "lineage")}})
              == receipt["deployment"], record["parent"] == last[0])
        root = last[1]
        for event in receipt["events"]:
            root = hashlib.sha256(bytes.fromhex(root) + bytes.fromhex(event)).hexdigest()
        holds(where, 5, receipt["previous_root"] == last[1], receipt["root"] == root == record["log_root"],
              receipt["previous_receipt"] == (None if before is None else sealed(before)))
        before = receipt
    holds("the start", 6, waiting[0]["record"]["document"] == start)


class Trace(NamedTuple):
    """A unit with every link checked."""
    unit: Json                                             # its row of validation/protocol.json
    start: Any
    looks: List[Look]
    deployments: List[Json]
    log: List[Json]                                        # the bodies of the published events


def trace_of(unit: Json, row: Json, deployments: Sequence[Json], texts: Mapping[str, Json], bench: Any,
             start: str, links: Sequence[str]) -> Trace:
    """Rebuilds every head from the events and refuses at the first link that does not hold."""
    from pomdp.changes import Event
    holds = link_checker(f"unit {unit['unit']}", links)

    def head(bodies: Sequence[Json]) -> Any:
        return bench.project(tuple(Event.from_json(b) for b in bodies))

    def digest_(projection: Any) -> str:
        return sealed(projection.document())
    waiting = sorted(deployments, key=lambda d: int(d["receipt"]["sequence"]))
    numbers = [d["receipt"]["sequence"] for d in waiting]
    ends = [k["end"] for k in row["looks"]]
    sequence, due = 1, []
    for k in row["looks"]:
        sequence += k["failed"] is None
        due.append(sequence)
    if numbers != list(range(1, sequence + 1)) or [k["sequence"] for k in row["looks"]] != due \
            or ends != sorted(set(ends)) or len(row["evidence"]) != len(ends):
        raise Refused(f"unit {unit['unit']}: its looks, transactions and windows do not fit")

    chained_transactions(waiting, texts, start, holds)
    log: List[Json] = []
    now, looks = head(log), []
    holds("the start", 0, digest_(now) == start)
    for stored, window in zip(row["looks"], row["evidence"]):
        where = f"the look at {stored['end']}"
        if stored["failed"] is None:
            d = waiting[stored["sequence"] - 1]
            bodies = d["bodies"][:-1]
            log = log + bodies
            now = head(log)
            holds(where, 0, digest_(now) == d["record"]["document"], stored["decided"] is None)
        else:
            decided = stored["decided"]
            bodies = decided["events"]
            holds(where, 1, decided["head"] == digest_(now), decided["documents"] == [
                digest_(head(log + bodies[:n])) for n in range(1, len(bodies) + 1)])
        looks.append(Look(stored, now, bodies, [(i, n) for i, n in window]))
    return Trace(unit, head([]), looks, waiting, log)


class Traced(NamedTuple):
    schedule: List[int]
    traces: List[Trace]
    records: Dict[int, Any]
    family: Callable[[Any], bool]                          # Projection -> equivalent to the true one
    bench: Any
    links: List[str]


def traces_of(protocol: Json, load: Reader) -> Traced:
    """Both units, read again; `count_validation` has shown that every key is there with its fields."""
    from pomdp.changes import Bench
    from tests.t13_eval import compare_families
    run, rule = load("validation/protocol.json"), protocol["populations"]["D4"]
    if (run["format"], run["set"]) != VALIDATION_FORM:
        raise Refused("validation/protocol.json has not the format and the set of its writer")
    links = protocol["definitions"]["D4"]["link"].split("; ")
    if len(links) != 7:
        raise Refused("the protocol has other links of D4 than this module")
    arm, = rule["arms"]
    units = [next(u for u in run["units"] if u["unit"] == n) for n in rule["units"]]
    starts = [run["starts"][u["start"]] for u in units]
    if len({u["start"] for u in units}) != 1 or starts[0]["stratum"] != "E" or len(
            {u["stream"] for u in units}) != len(units):
        raise Refused("the units of D4 have not one start, the stratum E and two streams")

    def rows(file: str) -> Dict[int, List[Json]]:
        out: Dict[int, List[Json]] = {n: [] for n in rule["units"]}
        for x in load(file):
            if route(x, "unit", "arm") is None:
                raise Refused(f"{file} has a row without its unit or its arm")
            if x["arm"] == arm and x["unit"] in out:
                out[x["unit"]].append(x)
        return out
    arms, deployments = rows("validation/unit_arms.jsonl.gz"), rows("validation/deployments.jsonl.gz")
    named = {run["true"], starts[0]["document"], *(
        d["record"][n] for ds in deployments.values() for d in ds for n in ("document", "lineage"))}
    texts = {x["digest"]: x["text"] for x in load("validation/texts.jsonl.gz") if x["digest"] in named}
    if any(sealed(t) != d for d, t in texts.items()):
        raise Refused(f"a link does not hold: {links[2]}")
    wanted = {i for rs in arms.values() for w in rs[0]["evidence"] for i, _ in w}
    records = {i: x for i, x in enumerate(load("validation/records.jsonl.gz")) if i in wanted}
    bench, known = Bench(texts[starts[0]["document"]]), {}

    def family(head: Any) -> bool:
        if head.text not in known:
            known[head.text] = compare_families(texts[run["true"]], head.document()).family
        return bool(known[head.text])
    return Traced(run["looks"], [
        trace_of(u, arms[u["unit"]][0], deployments[u["unit"]], texts, bench, starts[0]["document"],
                 links) for u in units], records, family, bench, links)


class Site(NamedTuple):
    """A use at which a record can give a parameter a trial: `channel` None for an outcome list."""
    name: str
    skill: str
    channel: Optional[str]
    place: int
    labels: Tuple[str, str]                                # 'then' and 'else'


class Reading:
    """A reference document with the shared evaluator. A parameter lies strictly between 0 and 1, so
    its value does not matter to what is possible."""

    def __init__(self, projection: Any) -> None:
        from pomdp.ground import Grounding
        from pomdp.patch import LOAD_STAMP, accept
        from pomdp.reference import ReferenceModel
        self.projection = projection
        domain, problem = accept(projection.document(), LOAD_STAMP)
        self.names = {p.name for p in domain.parameters}
        self.g = Grounding(dataclasses.replace(domain, parameters=tuple(
            dataclasses.replace(p, value=Fraction(1, 2)) for p in domain.parameters)), problem)
        self.model = ReferenceModel(self.g)
        self.actions = {a.name: a for a in self.g.actions}
        self.initial = {s for s, p in self.g.initial_support() if p}

    @staticmethod
    def state(stored: Any) -> Any:
        return frozenset((name, tuple(args)) for name, args in stored)

    def action(self, record: Any) -> Any:
        """The call of a step that the document allows there, or None."""
        if record[0] != "step":
            return None
        pre, action = self.state(record[1]), self.actions.get(record[2])
        return action if action is not None and not self.g.is_goal(pre) and self.model.applicable(
            pre, action) else None

    def possible(self, record: Any) -> bool:
        if record[0] == "initial":
            return self.state(record[1]) in self.initial
        action, post = self.action(record), self.state(record[3])
        return action is not None and self.model.step(self.state(record[1]), action).get(
            (post, (self.model.visible(post), tuple(record[4]))), 0) > 0

    def cases(self, skill: Any, channel: Optional[str]) -> Sequence[Any]:
        if channel is None:
            return skill.outcome_cases or ()
        return next((o.cases for o in skill.observation_cases if o.channel == channel), ())

    def sites(self, parameter: str) -> List[Site]:
        out = []
        for skill in self.g.domain.skills:
            for channel in (None, *(c.name for c in self.model.channels)):
                for n, case in enumerate(self.cases(skill, channel)):
                    d = case.distribution
                    if getattr(d, "p", None) == parameter:
                        kind = "outcome" if channel is None else f"obs:{channel}"
                        out.append(Site(f"{skill.name}/{kind}[{n}]", str(skill.name), channel, n,
                                        (d.then_label, d.else_label)))
        return out

    def gives(self, record: Any, site: Site, labels: Sequence[str]) -> Optional[List[bool]]:
        """Which of the labels give the record at the site; None when it does not select the case."""
        action = self.action(record)
        if action is None or action.skill != site.skill:
            return None
        pre, post = self.state(record[1]), self.state(record[3])
        cases = self.cases(self.g.skill_of(action), site.channel)
        first = self.model.first_case(pre if site.channel is None else post, cases,
                                      self.g.binding(action))
        if first is not cases[site.place]:
            return None
        if site.channel is None:
            return [self.model.apply(pre, action, x) == post for x in labels]
        seen = record[4][[c.name for c in self.model.channels].index(site.channel)]
        return [x == seen for x in labels]


class Case(NamedTuple):
    """A relaxed case in a projection: the parameter and the use there, if it still has them."""
    parameter: Optional[str]
    use: Optional[str]


def followed(reading: Reading, number: int, position: int) -> Case:
    """The case of the n-th `set_distribution` of an event, by the names the projection gives it."""
    from pomdp.patch import SetDistribution
    p = reading.projection
    if number not in [n for n, _ in p.members]:
        return Case(None, None)
    op = [o for o in p.operations_of(number) if isinstance(o, SetDistribution)][position]
    parameter = getattr(op.distribution, "p", None)
    if parameter not in reading.names:
        return Case(None, None)
    skill, kind, *channel = op.node.split("/")
    ids = p.lineage.ids(op.node)
    return Case(parameter, None if op.case not in ids else
                f"{skill}/{'outcome' if kind == 'outcome' else f'obs:{channel[0]}'}"
                f"[{ids.index(op.case)}]")


class Block(NamedTuple):
    name: str
    windows: List[Look]
    head: Any                                              # in force at its end


def blocks_of(t: Trace, at: int, family: Callable[[Any], bool]) -> List[Block]:
    """The two blocks of the repair published at the look with the index `at`."""
    stop, name = len(t.looks), TO_HORIZON
    if t.unit["unit"] == RECOVERS:
        found = [n for n, k in enumerate(t.looks) if n >= at and k.stored["failed"] is None
                 and family(k.head)]
        stop, name = (found[0] + 1, TO_RECOVERY) if found else (stop, NOT_RECOVERED)
    return [Block(BEFORE, t.looks[:at + 1], t.looks[at].head),
            Block(name, t.looks[at + 1:stop], t.looks[stop - 1].head)]


def relaxed_case(x: Traced, t: Trace, at: int, body: Json, position: int
                 ) -> Tuple[Json, List[Json]]:
    """The row of a relaxed case and its cells of T4.4."""
    number, (_, kept, added) = body["number"], body["labels"][position]
    index = [b["number"] for b in t.log].index(number)
    from pomdp.changes import Event
    repaired = Reading(x.bench.project(tuple(Event.from_json(b) for b in t.log[:index + 1])))
    own = followed(repaired, number, position)
    first = next(s for s in repaired.sites(str(own.parameter)) if s.name == own.use)
    flipped = first.labels.index(kept) == 1                # the kept label stands on 'else'
    fields: Dict[str, Json] = {n: {AFTER_REPAIR: {}, AT_BLOCK_END: {}} for n in (
        "labels_at_each_use_before", "labels_at_each_use_after", "labels_pooled_over_uses",
        "contradicted_records")}
    cells: List[Json] = []
    for block, field in zip(blocks_of(t, at, x.family), fields):
        size = sum(n for k in block.windows for _, n in k.window)
        for reference, reading in ((AFTER_REPAIR, repaired), (AT_BLOCK_END, Reading(block.head))):
            here = followed(reading, number, position)
            sites = reading.sites(here.parameter) if here.parameter else []
            by_use: Json = {s.name: {} for s in sites}
            row = f"event {number}, label {position}; {block.name}; {reference}; "

            def cell(rest: str, counts: Mapping[str, Any]) -> None:
                cells.extend({"unit": t.unit["unit"], "row": row + rest, "column": c,
                              "over": "the records of the block", "value": v, "denominator": size}
                             for c, v in counts.items())
            for name, words, looks in (
                    *((f"window to {k.stored['end']}",) * 2 + ([k],) for k in block.windows),
                    (block.name, "whole block", block.windows)):
                window = [(x.records[i], n) for k in looks for i, n in k.window]
                for s in sites:
                    labels = (kept, added) if s.name == here.use else (
                        s.labels[::-1] if flipped else s.labels)
                    counts = dict.fromkeys(LABELS, 0)
                    for record, n in window:
                        found = reading.gives(record, s, labels)
                        if found is not None:
                            counts[GIVEN[found[0], found[1]]] += n
                    by_use[s.name][name] = counts
                    cell(f"{words}; {s.name}", counts)
                against = sum(n for record, n in window if not reading.possible(record))
                fields["contradicted_records"][reference][name] = against
                cell(f"{words}; all records", {"contradicted records": against})
            pooled = {c: sum(u[block.name][c] for u in by_use.values()) if here.parameter else NA
                      for c in LABELS}
            fields[field][reference] = by_use if here.parameter else NA
            fields["labels_pooled_over_uses"][reference][block.name] = \
                pooled if here.parameter else NA
            cell("whole block; pooled", pooled)
    return {"unit": t.unit["unit"], "number": number, "position in labels": position, **fields}, cells


def event_row(unit: int, k: Look, body: Json) -> Json:
    """An event of a look, attempted when the look failed."""
    details, kind = dict(body["details"]), body["kind"]
    if "equivalent" in details:
        details["equivalent"] = [{**m, "planning": withheld(m["planning"])}
                                 for m in details["equivalent"]]
    tested = kind == CHANGE and body["category"] == TESTED_CHANGE
    forced = kind == CHANGE and body["category"] in FORCED
    if kind not in (CHANGE, WITHDRAW, STATUS) or kind == CHANGE and not (tested or forced):
        raise Refused(f"unit {unit}, the look at {k.stored['end']}: an event of an unknown kind")
    return {
        "unit": unit, "end": k.stored["end"], "attempted": k.stored["failed"] is not None,
        "number": body["number"], "changes": {n: body[n] for n in ("kind", "category", "operations")},
        "entries_ties_and_class_of_a_tested_change":
            {n: details[n] for n in sorted(TESTED)} if tested else NA,
        "explained_and_tied_repairs_of_a_forced_change":
            {n: details[n] for n in sorted(REPAIR)} if forced else NA,
        "statuses_and_withdrawals": {"refers": body["refers"], "status": body["status"],
                                     "details": details},
        "margin_to_rivals_outside_the_ties_and_the_class": "U" if tested else NA}


def another(body: Json) -> bool:
    """Whether the record of a change has another member tied, another qualifying member of its class,
    or another tied repair."""
    chosen = canonical(body["operations"])[:-1].decode()
    return any(key != chosen for key in body["details"]["tied"]) or any(
        m["qualifies"] and m["operations"] != chosen for m in body["details"].get("equivalent", ()))


def rows_d4(x: Traced) -> Tuple[Dict[str, List[Json]], List[Json]]:
    """The rows of every level, and the cells of T4.4."""
    rows: Dict[str, List[Json]] = {n: [] for n in (
        "unit", "look", "event", "transaction", "row", "pair", "relaxed case")}
    cells: List[Json] = []
    from pomdp.patch import structure_digest
    for t in x.traces:
        unit = t.unit["unit"]
        rows["unit"].append({
            "unit": unit, "start_and_streams": {n: t.unit[n] for n in ("start", "stream")},
            "start_head": sealed(t.start.document()), "first_recorded_alternative": next(
                (k.stored["end"] for k in t.looks if any(map(another, k.changes()))), NA),
            "course_after_another_choice": "U"})
        rows["transaction"] += [{
            "unit": unit, "sequence": d["receipt"]["sequence"], "deployments_and_lineage": {
                "receipt": d["receipt"], **{n: d["record"][n] for n in (
                    "document", "lineage", "status", "parent", "restores")}}} for d in t.deployments]
        for at, k in enumerate(t.looks):
            failed, decided = k.stored["failed"] is not None, k.stored["decided"]
            rows["look"].append({
                "unit": unit, "end": k.stored["end"],
                "looks": {"failed": withheld(k.stored["failed"]), "stage": k.stored["stage"],
                          "sequence": k.stored["sequence"]},
                "on_schedule": k.stored["end"] in x.schedule, "status": k.stored["status"],
                "attempted_decision": {n: decided[n] for n in ("head", "documents")} if failed else NA,
                "documents_from_the_events": sealed(k.head.document()),
                # `trace_of` has refused a unit at a link that does not hold
                "links_checked": {**dict.fromkeys(x.links, True), x.links[0 if failed else 1]: NA},
                "family_status": x.family(k.head),
                "structure_digest": structure_digest(k.head.document())})
            rows["event"] += [event_row(unit, k, b) for b in k.bodies]
            for body in k.changes():
                for position in range(len(body["labels"])) if body["category"] == RELAXED else ():
                    row, more = relaxed_case(x, t, at, body, position)
                    rows["relaxed case"].append(row)
                    cells += more
    return rows, cells


class Aligned(NamedTuple):
    """A unit at a row: its look there, or None, and its head."""
    look: Optional[Look]
    head: Any
    changes: List[Json]                                    # published at the row

    def word(self) -> str:
        return NO_LOOK if self.look is None else \
            SUCCESSFUL if self.look.stored["failed"] is None else FAILED


def aligned(t: Trace, ends: Sequence[int]) -> List[Aligned]:
    by, head, out = {k.stored["end"]: k for k in t.looks}, t.start, []
    for end in ends:
        k = by.get(end)
        head = head if k is None else k.head               # of a failed look: the one before it
        out.append(Aligned(k, head, [] if k is None else k.changes()))
    return out


def body_d4(protocol: Json, load: Reader) -> Json:
    """As `body_d1`: with an omission, the coverage alone."""
    from pomdp.patch import structure_digest
    found = count_validation(protocol, load, {})[0].result()[0]
    needs = ("trace", "alignment", "first_differences", "tier_c", "coverage", "joins")
    if set(found["usable"]) != set(needs):
        raise Refused("the protocol has other requirements of D4 than this module")
    coverage = {**{k: found[k] for k in ("original", "observed", "omissions")},
                "usable": {n: found["usable"][n] for n in needs}}
    if coverage["omissions"]:
        return {"coverage": coverage}
    x = traces_of(protocol, load)
    rows, labels = rows_d4(x)
    ends = [0, *sorted({k.stored["end"] for t in x.traces for k in t.looks})]
    units = [t.unit["unit"] for t in x.traces]
    lines = [aligned(t, ends) for t in x.traces]
    tables: Dict[str, List[Json]] = {f"T4.{n}": [] for n in range(1, 6)}

    for end, *pair in zip(ends, *lines):
        facts = {str(u): {"look": a.word(), "document": sealed(a.head.document()),
                          "family status": x.family(a.head),
                          "changes": [b["number"] for b in a.changes]} for u, a in zip(units, pair)}
        rows["row"].append({"end": end, "aligned_rows": facts, "carried_forward": {
            str(u): a.word() != SUCCESSFUL for u, a in zip(units, pair)}})
        for u, a in zip(units, pair):
            one = facts[str(u)]
            tables["T4.1"] += [{"unit": u, "row": str(end), "column": c, "over": "the looks of the unit",
                                "value": v} for c, v in (
                ("look", one["look"]), ("carried forward", a.word() != SUCCESSFUL),
                ("status", NA if a.look is None else a.look.stored["status"]),
                ("changes", joined(b["category"] for b in a.changes)),
                ("family status", one["family status"]), ("document", one["document"]))]

    def operations(a: Aligned) -> List[str]:
        return [canonical(b["operations"])[:-1].decode() for b in a.changes]
    differences: List[Tuple[str, str, Callable[[Aligned], Any], Callable[[Aligned], Any]]] = [
        ("first_difference_in_structure", "structure of the head",
         *(lambda a: structure_digest(a.head.document()),) * 2),
        ("first_difference_in_family_status", "family status", *(lambda a: x.family(a.head),) * 2),
        # The first row at which the lists up to it differ is the first whose own changes do.
        ("first_difference_in_recorded_change", "recorded change", operations,
         lambda a: joined(operations(a)))]
    rows["pair"] = [{}]
    for field, name, value, shown in differences:
        at = next((n for n, pair in enumerate(zip(*lines)) if value(pair[0]) != value(pair[1])), None)
        rows["pair"][0][field] = NEVER_DIFFERS if at is None else ends[at]
        tables["T4.2"] += [{"row": name, "column": c, "over": "the aligned rows", "value": v}
                           for c, v in (("episode", rows["pair"][0][field]), *(
                               (f"unit {u}", NA if at is None else shown(line[at]))
                               for u, line in zip(units, lines)))]

    ratios = []
    for t in x.traces:
        for k in t.looks:
            attempted = k.stored["failed"] is not None
            for b in (b for b in k.bodies if b["kind"] == CHANGE):
                d, tested = b["details"], b["category"] == TESTED_CHANGE
                if tested:
                    ratios.append(all(re.fullmatch(r"-?(\d+\.\d{9}|inf)", e["log_ratio"])
                                      for e in d["entries"]))
                tables["T4.3"] += [{
                    "unit": t.unit["unit"], "over": "the changes of the unit", "row":
                        f"look at {k.stored['end']}, event {b['number']}, "
                        f"{'attempted' if attempted else 'published'}", "column": c, "value": v}
                    for c, v in (
                        ("look", k.stored["end"]), ("operations", joined(o["op"] for o in b["operations"])),
                        ("entries", joined(
                            f"weight {e['weight']}, start {e['start']}, {e['source']}, log ratio "
                            f"{e['log_ratio']}" for e in d["entries"]) if tested else NA),
                        ("ties", len(d["tied"])), ("class", len(d["equivalent"]) if tested else NA),
                        ("explains", NA if tested else len(d["explains"])),
                        ("status events", joined(
                            e["status"] if e["kind"] == STATUS else e["kind"]
                            for e in (k.bodies if attempted else t.log) if e["refers"] == b["number"])))]
    tables["T4.4"], tables["T4.5"] = labels, coverage_cells(coverage)
    # The first check is one statement about the pair; then one of each unit (three times) and of each
    # tested change. What fails in the first four was refused above.
    checks = [(1, 0), *[(len(units), 0)] * 3, (len(ratios), ratios.count(False))]
    return {"rows": rows, "tables": tables, "coverage": coverage,
            "checks": checks_of(protocol, "D4", checks)}


def d4_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """As `preflight_audit`, for `d4_traces.json`."""
    return result_audit(protocol, given, "D4", body_d4(protocol, load))


# ── 7. D8 ───────────────────────────────────────────────────────────────────────────────────
#: tests/t15_eval.py::RAW_FORMAT and the set of the folder; pomdp/changes.py::PERMANENT.
FINAL_FORM = (VALIDATION_FORM[0], "final")
PERMANENT = "permanent"
QUALIFIES, BY_RECORDS, BY_WEIGHT = POST_CLASSES = (
    "qualifies on POST", "does not, by contradicted records", "does not, by weight")
DECIDED_RECORDS, DECIDED_WEIGHT = "contradicted records", "weight"
SETS, SIDES = ("ALL", "POST"), ("before", "after")
EACH_LOSS, FLAGGED = "every first loss of the factor", "the flagged transactions"


class Loss(NamedTuple):
    """A first loss that D1 found, with its flags up to the look of the loss."""
    key: Key
    i: int
    k: int
    flags: List[Tuple[int, bool]]                          # end, recovered


def losses_of(protocol: Json, d1: Json) -> Tuple[List[Loss], Dict[str, int]]:
    """The first losses in the order of the parent keys, and the units at risk of each factor, from
    the flags of D1 by definitions.D1."""
    rule, out, risk = protocol["populations"]["D8"], [], dict.fromkeys(
        protocol["populations"]["D8"]["arms"], 0)
    rows = [r for r in d1["rows"]["unit-arm"] if r["arm"] in rule["arms"]]
    keys = [(r["unit"], r["arm"]) for r in rows]
    if len(keys) != rule["parent_expected"] or keys != [
            (u, a) for u in dict.fromkeys(u for u, _ in keys) for a in rule["arms"]]:
        raise Refused("d1_final.json does not have the parent keys of D8, each once and in order")
    for key, r in zip(keys, rows):
        flags = list(zip(r["look_ends"], r["recovered_at_look"]))
        i = next((e for e, good in flags if good), None)
        k = next((e for e, good in flags if i is not None and e > i and not good), None)
        if (r["i"], r["k"]) != (NA if i is None else i, NA if k is None else k) or r["at_risk"] != any(
                good for _, good in flags[:-1]):
            raise Refused(f"unit {key[0]}, {key[1]}: D1 has other looks i and k than its flags give")
        risk[key[1]] += r["at_risk"]
        if i is not None and k is not None:
            out.append(Loss(key, i, k, [x for x in flags if x[0] <= k]))
    return out, risk


def kept(load: Reader, losses: Sequence[Loss]) -> Dict[str, Any]:
    """What P5b opens, read once: the rows of the first losses up to the look k, and the texts and
    the records that these refer to, by the key of the input. A file of texts or of records that
    nothing refers to, by a gap, is not read."""
    k, last = {x.key: x.k for x in losses}, {}
    run, arms, deployments = load("final/protocol.json"), [], []
    for row in load("final/unit_arms.jsonl.gz"):
        key = route(row, "unit", "arm")
        if key in k:
            ends: List[Any] = ends_of(row) or []
            cut = ends.index(k[key]) + 1 if k[key] in ends else None
            arms.append({n: row[n][:cut] if isinstance(row[n], list) else row[n]
                         for n in ("unit", "arm", "looks", "evidence") if n in row})
            if all(isinstance(row.get(n), list) for n in ("looks", "evidence")) and len(
                    row["looks"]) != len(row["evidence"]):
                arms[-1]["evidence"] = []                  # no window of a look, so no join
            last[key] = max((s for s in places(arms[-1], "looks[].sequence") if integer(s)),
                            default=math.inf)
    for row in load("final/deployments.jsonl.gz"):
        key = route(row, "unit", "arm")
        if key in k and not any(integer(s) and s > last.get(key, math.inf)
                                for s in places(row, "receipt.sequence")):
            deployments.append(row)
    units = rows_by(run.get("units"), "unit")
    named = {run.get("true"), *((start_of(run, u) or {}).get("document")
                                for x in losses for u in units.get(x.key[:1], ())),
             *(d for p in ("record.document", "record.lineage") for row in deployments
               for d in places(row, p))}
    named = {d for d in named if digest(d)} if losses else set()
    numbers = {x[0] for row in arms for x in places(row, "evidence[][]") if shape(integer, integer)(x)}
    return {"final/protocol.json": run, "final/unit_arms.jsonl.gz": arms,
            "final/deployments.jsonl.gz": deployments,
            "final/texts.jsonl.gz": [x for x in load("final/texts.jsonl.gz")
                                     if (route(x, "digest") or (None,))[0] in named] if named else [],
            "final/records.jsonl.gz": [x if n in numbers else None for n, x in enumerate(
                load("final/records.jsonl.gz"))] if numbers else []}


Gaps = List[Tuple[Field, str]]                             # in the order of stored_fields


def count_d8(protocol: Json, load: Reader, losses: Sequence[Loss]) -> Tuple[Json, Dict[Key, Gaps]]:
    """The coverage, and the defined gaps of every first loss."""
    c = count_linked(load, {}, "final/", Count(protocol, "D8", [x.key for x in losses], "d8_readiness"))
    found, fields = c.result()
    needs = list(dict.fromkeys([*(f["requirement"] for f in protocol["deliverables"]["D8"]["fields"]),
                                *(r for f in c.fields for r in f.needed_for)]))
    found["usable"] = {n: found["usable"][n] for n in needs}
    found["omissions"].sort(key=lambda o: (c.keys.index(o["key"]), needs.index(
        o["requirement"]) if o["requirement"] else -1))
    gap = {(f["file"], f["field"]): f["gap"] for f in fields}
    return {n: found[n] for n in ("original", "observed", "usable", "omissions")}, {
        k: [(f, gap[f.file, f.name]) for f in c.fields
            if c.states[k].get((f.file, f.name)) == ABSENT and gap[f.file, f.name]] for k in c.keys}


def check_readiness(readiness: Json, gaps: Mapping[Key, Gaps]) -> None:
    """No score is made unless the readiness record has these keys, no failure and these gaps, every
    absent field with all its requirements, in the order of stored_fields."""
    entries = readiness["the keys checked"]
    if not same([e["key"] for e in entries], list(gaps)):
        raise Refused("the readiness record has other keys than the first losses of D1")
    if readiness["every failure with its key and kind"] or any(
            e["failure with its kind"] is not None for e in entries):
        raise Refused("the readiness record names a failure")
    for e, (key, mine) in zip(entries, gaps.items()):
        if [(g["field"], g["gap"], tuple(g["requirements"])) for g in e["gaps"]] != [
                (f.name, gap, f.needed_for) for f, gap in mine]:
            raise Refused(f"unit {key[0]}, {key[1]}: the readiness record names other gaps than the "
                          "files have")


class Lost(NamedTuple):
    """The transaction at k: the entry, then the head after every step, and their family status."""
    heads: List[Any]
    status: List[bool]

    def crossings(self) -> List[int]:
        return [n for n in range(1, len(self.heads)) if self.status[n - 1] and not self.status[n]]


def lost_of(loss: Loss, row: Json, deployments: Sequence[Json], texts: Mapping[str, Json], bench: Any,
            start: str, links: Sequence[str], family: Callable[[Any], bool]) -> Lost:
    """Rebuilds every head up to the look k and refuses at the first link that does not hold."""
    from pomdp.changes import Event
    from pomdp.patch import apply
    who = f"unit {loss.key[0]}, {loss.key[1]}"
    holds, looks = link_checker(who, links), row["looks"]
    waiting = sorted(deployments, key=lambda d: int(d["receipt"]["sequence"]))
    good = [x["failed"] is None for x in looks]
    due = [1 + n for n in itertools.accumulate(good)]
    if [x["end"] for x in looks] != [e for e, _ in loss.flags] or [x["sequence"] for x in looks] != due \
            or [d["receipt"]["sequence"] for d in waiting] != list(range(1, due[-1] + 1)):
        raise Refused(f"{who}: its looks and its transactions do not fit those of D1")
    if not all(ok for x, ok in zip(looks, good) if x["end"] in (loss.i, loss.k)):
        raise Refused(f"{who}: the look i or the look k failed")
    chained_transactions(waiting, texts, start, holds)
    log: List[Any] = []
    now, heads = bench.project(()), []
    holds("the start", 0, sealed(now.document()) == start)
    for x, ok, (end, recovered) in zip(looks, good, loss.flags):
        where, heads = f"the look at {end}", [now]
        bodies = waiting[x["sequence"] - 1]["bodies"][:-1] if ok else []
        for b in bodies:
            e = Event.from_json(b)
            if b["kind"] == CHANGE:
                applied = apply(now.lineage, e.operations)
                if not same([b["number"], b["head"], b["entry"], b["id_map"]], [
                        len(log), now.lineage.head, applied.entry, applied.id_map.to_json()]):
                    raise Refused(f"{who}, {where}: a link does not hold: an event is not that of the "
                                  "replay")
            log.append(e)
            now = bench.project(tuple(log))
            if b["kind"] == STATUS:
                heads.append(now)
        if ok:
            holds(where, 0, sealed(now.document()) == waiting[x["sequence"] - 1]["record"]["document"])
        if family(now) != recovered:
            raise Refused(f"{who}, {where}: D1 has another family status than the document")
        if end == loss.k and [(b["kind"], b["refers"], b["status"]) for b in bodies] != [
                y for b in bodies[::2] for y in (
                    (CHANGE, None, None), (STATUS, b["number"], PERMANENT))]:
            raise Refused(f"{who}, {where}: its events are not changes, each permanent at once")
    found = Lost(heads, [family(h) for h in heads])
    if not found.crossings():
        raise Refused(f"{who}: the transaction at k has no crossing")
    return found


def rise(p: int, q: int, n: int) -> int:
    """p (p + q) (p + 2q) ..., n factors: the numerator of the rising factorial of p/q."""
    return math.prod(range(p, p + q * n, q))


def likelihood(priors: Mapping[str, Tuple[Fraction, Fraction]], trials: Mapping[str, Sequence[int]]
               ) -> Tuple[int, int]:
    """The product of (a)_U (b)_V / (a + b)_(U + V), as a numerator and a denominator: over the common
    denominator q of a and b the powers of q cancel."""
    above = below = 1
    for name, (a, b) in priors.items():
        (u, v), q = trials[name], math.lcm(a.denominator, b.denominator)
        above *= rise(int(a * q), q, u) * rise(int(b * q), q, v)
        below *= rise(int((a + b) * q), q, u + v)
    return above, below


class Scored(NamedTuple):
    """A document on a set of records."""
    against: int
    weight: Tuple[int, int]
    uses: Dict[str, Dict[str, List[int]]]                  # parameter -> use -> successes, failures


def order(after: Scored, before: Scored, factor: Any) -> int:
    """The order of release_D8.arithmetic, in integers."""
    if type(factor) is not int or factor < 1:
        raise Refused("a factor is not a positive integer")
    if after.against != before.against:
        return 1 if after.against < before.against else -1
    left = after.weight[0] * before.weight[1]
    right = factor * before.weight[0] * after.weight[1]
    return (left > right) - (left < right)


class Compared(NamedTuple):
    """A step on a set of records: a document after the one before it. None throughout by a gap."""
    against: Optional[List[int]] = None
    order: Any = None
    decided: Optional[str] = None

    def word(self) -> str:
        return QUALIFIES if self.order > 0 else BY_WEIGHT if self.decided == DECIDED_WEIGHT else BY_RECORDS


def compared(before: Scored, after: Scored, factor: Any) -> Compared:
    return Compared([before.against, after.against], order(after, before, factor),
                    DECIDED_WEIGHT if after.against == before.against else DECIDED_RECORDS)


def check_words(reading: Reading, record: Any) -> None:
    """A record is one of the interface: its call, the literals of its states, its symbols."""
    g = reading.g
    literals = {(name, args) for name, p in g.predicates.items() if g.is_state_predicate(name)
                for args in itertools.product(*(g.by_type[t] for t in p.param_types))}
    calls = {f"{s.name}({','.join(args)})" for s in g.domain.skills
             for args in itertools.product(*(g.by_type[t] for t in s.parameter_types))}
    channels = reading.model.channels
    whole = KINDS["['initial', state] or ['step', pre, call, post, symbols]"](record) and all(
        reading.state(s) <= literals for s in (record[1], *record[3:4]))
    if not whole or record[0] == "step" and not (record[2] in calls and len(record[4]) == len(
            channels) and all(x in c.symbols for x, c in zip(record[4], channels))):
        raise Refused("a record is not one of the interface")


Use = Callable[[Any], Optional[bool]]                      # of a possible record: success, failure, none


def uses_of(reading: Reading) -> Dict[str, Dict[str, Use]]:
    """Every use of every parameter by definitions.use, in its order."""
    def at_case(site: Site) -> Use:
        def side(record: Any) -> Optional[bool]:
            found = reading.gives(record, site, site.labels)
            return None if found is None or found[0] == found[1] else found[0]
        return side

    def at_start(literal: Any) -> Use:
        return lambda record: literal in reading.state(record[1]) if record[0] == "initial" else None
    return {p: {**{s.name: at_case(s) for s in reading.sites(p)}, **{
        f"hidden_prior:{h.literal.name}({','.join(h.literal.args)})":
            at_start((str(h.literal.name), tuple(h.literal.args)))
        for h in reading.g.problem.hidden_prior if h.p == p}} for p in sorted(reading.names)}


class Judge:
    """The documents of D8 on records, each read once. `tests.t15_integrity` says which records are
    impossible and the pooled trials; the trials at each use are counted here and have to sum to them."""

    def __init__(self, records: Sequence[Any]) -> None:
        from tests.t15_integrity import Model, trials
        self.model, self.trials, self.records = Model, trials, records
        self.known: Dict[str, Tuple[Any, Reading, Dict[str, Dict[str, Use]]]] = {}
        self.prices: Dict[Tuple[str, str], int] = {}
        self.checked: Set[Tuple[str, int]] = set()

    def read(self, head: Any) -> Tuple[Any, Reading, Dict[str, Dict[str, Use]]]:
        if head.text not in self.known:
            reading = Reading(head)
            self.known[head.text] = self.model(head.document()), reading, uses_of(reading)
        return self.known[head.text]

    def price(self, entry: Any, head: Any) -> int:
        """The delivered scorer's, on no evidence."""
        key = entry.text, head.text
        if key not in self.prices:
            from pomdp.patch import open_lineage
            from pomdp.score import Evidence, Scorer, start_model
            start = start_model(entry.document())
            self.prices[key] = Scorer(start, Evidence(start, ()), open_lineage(head.document())).cost
        return self.prices[key]

    def check(self, entry: Any, numbers: Iterable[int]) -> None:
        for n in numbers:
            if (entry.text, n) not in self.checked:
                check_words(self.read(entry)[1], self.records[n])
                self.checked.add((entry.text, n))

    def score(self, entry: Any, head: Any, evidence: Mapping[int, int]) -> Scored:
        model, reading, uses = self.read(head)
        against, pooled = 0, {p: [0, 0] for p in model.priors}
        at = {p: {use: [0, 0] for use in sides} for p, sides in uses.items()}
        for i, n in evidence.items():
            record = self.records[i]
            found = self.trials(model, record)
            if (found is not None) != reading.possible(record):
                raise Refused("the two readings of a record do not agree on whether it is possible")
            if found is None:
                against += n
                continue
            for p, success in found:
                pooled[p][not success] += n
            for p, sides in uses.items():
                for use, side in sides.items():
                    told = side(record)
                    if told is not None:
                        at[p][use][not told] += n
        if {p: [sum(x[n] for x in a.values()) for n in (0, 1)] for p, a in at.items()} != pooled:
            raise Refused("the trials at the uses of a parameter do not sum to its pooled trials")
        above, below = likelihood(model.priors, pooled)
        return Scored(against, (above, below * self.price(entry, head)), at)


def multiplicities(row: Json, inside: Callable[[int], bool]) -> "collections.Counter[int]":
    """The records of the windows whose end is inside, with multiplicity."""
    out: "collections.Counter[int]" = collections.Counter()
    for x, window in zip(row["looks"], row["evidence"]):
        if inside(x["end"]):
            for i, n in window:
                if n < 1:
                    raise Refused("a window has a record without a positive count")
                out[i] += n
    return out


Levels = Dict[str, List[Json]]


def rows_of_loss(judge: Judge, loss: Loss, row: Json, lost: Optional[Lost], gaps: Gaps, factor: Any,
                 rows: Levels) -> None:
    """Adds the rows of a first loss. Without its transaction, by a gap, `lost` is None."""
    key, lacking = dict(zip(("unit", "arm"), loss.key)), {r for f, _ in gaps for r in f.needed_for}
    # The first absent field that the comparison needs: one that the amounts alone need is no reason.
    named = next((f"indeterminate: {gap}, {f.name}" for f, gap in gaps
                  if {"joins", "selected_step", "comparison_post"} & set(f.needed_for)), None)
    unit: Json = {
        **key, "i_and_k": [loss.i, loss.k], "class_on_POST": named,
        "step_another_rule_would_have_taken": "U", **dict.fromkeys((
            "number_of_steps", "crossings", "selected_step", "more_than_one_crossing",
            "first_crossing_on_POST", "records_in_ALL_and_POST"))}
    rows["unit-arm"].append(unit)
    if lost is None:
        return
    crossings, windows = lost.crossings(), "reconciliation_all" not in lacking
    first, last = crossings[0], crossings[-1]
    unit.update(number_of_steps=len(lost.heads) - 1, crossings=crossings, selected_step=last,
                more_than_one_crossing=first != last,
                first_crossing_on_POST=named if first != last else NA)
    scores: Dict[str, List[Scored]] = {}
    on = {name: [Compared()] * len(lost.heads) for name in SETS}
    if windows:
        every_, prefix, post = (multiplicities(row, x) for x in (
            lambda e: e <= loss.k, lambda e: e <= loss.i, lambda e: loss.i < e <= loss.k))
        if any(every_[n] != prefix[n] + post[n] for n in {*every_, *prefix, *post}):
            raise Refused(f"unit {loss.key[0]}, {loss.key[1]}: PREFIX and POST do not give ALL")
        judge.check(lost.heads[0], every_)
        scores = {name: [judge.score(lost.heads[0], h, records) for h in lost.heads]
                  for name, records in zip(SETS, (every_, post))}
        on = {name: [Compared(), *(compared(*pair, factor) for pair in zip(x, x[1:]))]
              for name, x in scores.items()}
        unit["class_on_POST"] = on["POST"][last].word()
        if first != last:
            unit["first_crossing_on_POST"] = on["POST"][first].word()
        if "amount_coverage" not in lacking:
            unit["records_in_ALL_and_POST"] = [sum(every_.values()), sum(post.values())]
    for n in range(1, len(lost.heads)):
        pair, step = lost.heads[n - 1:n + 1], {**key, "step": n}
        every_step, later = on["ALL"][n], on["POST"][n]
        if windows and every_step.order <= 0:
            raise Refused(f"unit {loss.key[0]}, {loss.key[1]}, step {n}: an applied step does not "
                          "qualify on ALL")
        rows["step"].append({
            **step, "contradicted_before_and_after_on_ALL": every_step.against,
            "order_on_ALL": every_step.order, "price_before_and_after": [
                judge.price(lost.heads[0], h) for h in pair] if windows else None})
        if n in (first, last):
            rows["crossing"].append({
                **step, "contradicted_before_and_after_on_POST": later.against,
                "order_on_POST": later.order, "condition_that_decided": later.decided})
        uses = [judge.read(h)[2] for h in pair]
        for p in sorted({*uses[0], *uses[1]}):
            rows["parameter"].append({
                **step, "parameter": p, "trials_at_each_use_in_ALL_and_POST":
                    None if "amount_coverage" in lacking else {
                        side: {use: {name: scores[name][m].uses[p][use] for name in SETS}
                               for use in uses[m - n + 1][p]} if p in uses[m - n + 1] else NA
                        for side, m in zip(SIDES, (n - 1, n))}})


def tables_d8(rows: Levels, coverage: Json) -> Dict[str, List[Json]]:
    out: Dict[str, List[Json]] = {f"T8.{n}": [] for n in range(1, 5)}
    for factor in rows["factor"]:
        arm = factor["arm"]
        mine, steps = ([r for r in rows[level] if r["arm"] == arm] for level in ("unit-arm", "step"))

        def cell(table: str, name: Json, over: str, value: Any, **among: Any) -> None:
            out[table].append({"arm": arm, **name, "over": over, "value": value, **among})

        def occurring(names: Iterable[Any]) -> List[str]:
            return [x for x in dict.fromkeys(names) if x not in (*POST_CLASSES, NA, None)]
        classes = [r["class_on_POST"] for r in mine]
        for name in (*POST_CLASSES, *(occurring(classes) or ["indeterminate"])):
            cell("T8.1", {"row": name, "column": "first losses"}, EACH_LOSS, classes.count(name),
                 denominator=len(mine))
        cell("T8.1", {"row": "sum", "column": "first losses"}, EACH_LOSS, len(classes),
             denominator=len(mine))

        known = all(r["number_of_steps"] is not None for r in mine)
        size = sum(r["number_of_steps"] for r in mine) if known else None
        scored = known and all(r["order_on_ALL"] is not None for r in steps)
        for column, value in (("steps", size), ("qualify on ALL", sum(
                r["order_on_ALL"] > 0 for r in steps) if scored else None)):
            cell("T8.2", {"row": "the applied steps of the transactions at k", "column": column},
                 "the applied steps", value, denominator=size)

        pairs = [(r["first_crossing_on_POST"], r["class_on_POST"]) for r in mine
                 if r["more_than_one_crossing"]]
        of = (*POST_CLASSES, *occurring(x for pair in pairs for x in pair))
        for pair in itertools.product(of, of):
            cell("T8.3", {"row": f"first: {pair[0]}; last: {pair[1]}", "column": "first losses"}, FLAGGED,
                 pairs.count(pair) if known else None, denominator=len(pairs) if known else None)

        for r in mine:
            amounts = r["records_in_ALL_and_POST"] or [None, None]
            values = [(f"records in {name}", n) for name, n in zip(SETS, amounts)]
            for p in rows["parameter"]:
                sides = p["trials_at_each_use_in_ALL_and_POST"]
                if (p["unit"], p["arm"], p["step"]) != (r["unit"], arm, r["selected_step"]) or not sides:
                    continue
                for side in SIDES:
                    name = f"{p['parameter']}, {side}"
                    if sides[side] in (NA, {}):
                        values.append((name, sides[side] or "none"))
                        continue
                    values += [(f"{name}, {use}, {of_}, {what}", n) for use, x in sides[side].items()
                               for of_ in SETS for what, n in zip(("successes", "failures"), x[of_])]
            for column, value in values:
                cell("T8.4", {"unit": r["unit"], "row": f"unit {r['unit']}", "column": column}, EACH_LOSS,
                     value)
    return {**out, "T8.5": coverage_cells(coverage)}


def body_d8(protocol: Json, load: Reader, d1: Json, readiness: Json) -> Json:
    """The body that the input files give for the first losses of `d1`, the body of d1_final.json. With
    an omission that is no defined gap, the coverage alone."""
    losses, risk = losses_of(protocol, d1)
    files = kept(load, losses)
    coverage, gaps = count_d8(protocol, files.__getitem__, losses)
    if any(o["reason"] not in ("G2", "G3") for o in coverage["omissions"]):
        return {"coverage": coverage}
    check_readiness(readiness, gaps)
    from pomdp.changes import Bench
    from tests.t13_eval import compare_families
    run, links = files["final/protocol.json"], protocol["definitions"]["D4"]["link"].split("; ")
    # Without `text`, here a gap of every key, no transaction is read below.
    texts = {x["digest"]: x["text"] for x in files["final/texts.jsonl.gz"] if "text" in x}
    arms = {(r["unit"], r["arm"]): r for r in files["final/unit_arms.jsonl.gz"]}
    deployments = rows_by(files["final/deployments.jsonl.gz"], "unit", "arm")
    units = rows_by(run["units"], "unit")
    judge, known = Judge(files["final/records.jsonl.gz"]), {}
    benches: Dict[str, Any] = {}

    def family(head: Any) -> bool:
        if head.text not in known:
            known[head.text] = bool(compare_families(texts[run["true"]], head.document()).family)
        return known[head.text]
    rows: Levels = {n: [] for n in ("unit-arm", "factor", "step", "crossing", "parameter")}
    whole = []                                             # those whose transaction can be read
    for x in losses:
        lost = None
        if not {"joins", "selected_step"} & {r for f, _ in gaps[x.key] for r in f.needed_for}:
            whole.append(x)
            start = run["starts"][units[x.key[:1]][0]["start"]]
            if (run["format"], run["set"], start["stratum"]) != (*FINAL_FORM, "E"):
                raise Refused("final/protocol.json has not the format, the set or the stratum of D8")
            if any(sealed(texts[d]) != d for d in (run["true"], start["document"])):
                raise Refused(f"a link does not hold: {links[2]}")
            if start["document"] not in benches:
                benches[start["document"]] = Bench(texts[start["document"]])
            lost = lost_of(x, arms[x.key], deployments[x.key], texts, benches[start["document"]],
                           start["document"], links, family)
        rows_of_loss(judge, x, arms[x.key], lost, gaps[x.key], protocol["release_D8"]["factors"][
            x.key[1]], rows)
    for arm, n in risk.items():
        mine = sum(x.key[1] == arm for x in losses)
        rows["factor"].append({"arm": arm, "first_losses": mine, "units_at_risk": n,
                               "empty_factor": NA if mine else "no first loss"})
    # What fails was refused above; that the two computations agree is this audit itself.
    checks = [(n, 0) for n in (
        len(losses), sum(r["order_on_ALL"] is not None for r in rows["step"]),
        sum("reconciliation_all" not in {r for f, _ in gaps[x.key] for r in f.needed_for} for x in whole),
        len(whole), sum(r["trials_at_each_use_in_ALL_and_POST"] is not None for r in rows["parameter"]), 0)]
    return {"rows": rows, "tables": tables_d8(rows, coverage), "coverage": coverage,
            "checks": checks_of(protocol, "D8", checks)}


def before_d8(root: Path, protocol: Json) -> Tuple[Json, Json]:
    """The body of d1_final.json and the readiness record."""
    path = next(o["path"] for o in protocol["outputs"]["results"] if o["holds"] == "D1")
    entry = next(p for p in protocol["passes"] if p["key"] == "d8_readiness")
    return json.loads((root / path).read_bytes())["body"], json.loads(
        (root / protocol["outputs"]["logs"] / entry["records"]["check"]).read_bytes())


def d8_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """As `preflight_audit`, for `d8_rescore.json`. The results of a mismatch are withheld: a record
    says where it is and no value."""
    completed(given.root, protocol, "d8_readiness")
    read: Set[str] = set()

    def noted(key: str) -> Any:
        read.add(key)
        return load(key)
    record, wrong = result_audit(protocol, given, "D8", body_d8(
        protocol, noted, *before_d8(given.root, protocol)), ". The result file has 'compared' 0 in the "
        "check that the two computations agree: this comparison makes that check, and they agree when it "
        "has no mismatch", read=read)
    for x in record["its own coverage counts and the mismatches with the result file"]["mismatches"]:
        if x["at"] != ["an omission"]:
            x.update(report="withheld", count="withheld")
    return record, wrong


# ── 8. the records and the start of a pass ──────────────────────────────────────────────────
#: The audits of this module by the key of their pass. A later card adds its own.
AUDITS: Dict[str, Callable[[Json, Reader, "Given"], Tuple[Json, int]]] = {
    "preflight_audit": preflight_audit, "d1_audit": d1_audit,
    "d2_audit": d2_audit, "d3_audit": d3_audit, "d4_audit": d4_audit, "d8_audit": d8_audit}


class Given(NamedTuple):
    """What a pass starts from, checked."""
    entry: Json                                            # of protocol.passes
    protocol_sha256: str
    commit: str
    digests: Dict[str, str]                                # path -> sha256 of every input
    outputs: Dict[str, Path]                               # pass -> the result file it wrote
    root: Path = ROOT


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode() + b"\n"


def hashes(path: Path) -> Tuple[str, str, int]:
    """The sha256, the Git blob and the size of a file, read as a stream."""
    if not path.is_file():
        raise Refused(f"{path.name} is not there")
    size = path.stat().st_size
    plain, blob = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size)
    with path.open("rb") as file:
        while data := file.read(1 << 20):
            plain.update(data)
            blob.update(data)
    return plain.hexdigest(), blob.hexdigest(), size


def git(root: Path, *command: str) -> Optional[str]:
    """The answer of Git, None when it fails. No setting of an outer repository reaches it."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True,
                          env=environment)
    return done.stdout.strip() if done.returncode == 0 else None


def completed(root: Path, protocol: Json, key: str) -> Optional[Path]:
    """Checks the completion record of a pass and every file it lists: each is there, with its size
    and sha256, and committed. Returns the result file of the pass."""
    entry = next(p for p in protocol["passes"] if p["key"] == key)
    logs, names = protocol["outputs"]["logs"], entry["records"]
    due = {logs + n for k, n in names.items() if k != "completion"} | (
        {entry["writes"]} if entry["writes"] else set())
    record = logs + names["completion"]
    if not (root / record).is_file():
        raise Refused(f"the pass {key} has no completion record")
    try:
        stated = json.loads((root / record).read_bytes())
        files = {f["path"]: f for f in stated["every other file of the pass with its size and "
                                               "sha256"]}
        right = stated["pass"] == key and set(files) == due and json.loads(
            (root / logs / names["run"]).read_bytes())["exit code"] == 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Refused(f"the completion record of {key} cannot be read with its files") from error
    if not right:
        raise Refused(f"the completion record of {key} is not that of a whole pass")
    for path in (record, *sorted(due)):
        found = hashes(root / path)
        if path in files and (files[path].get("sha256"), files[path].get("size")) != (
                found[0], found[2]):
            raise Refused(f"{path} is not the file of the completion record")
        if git(root, "rev-parse", f"HEAD:{path}") != found[1]:
            raise Refused(f"{path} is not committed")
    return root / entry["writes"] if entry["writes"] else None


def started(root: Path, key: str) -> Tuple[Json, Given]:
    """Refuses the start of a pass unless everything it rests on holds."""
    sha256 = hashes(root / PROTOCOL)[0]
    protocol = json.loads((root / PROTOCOL).read_bytes())
    entry = next((p for p in protocol["passes"] if p["key"] == key), None)
    if entry is None or entry["kind"] != "audit" or key not in AUDITS:
        raise Refused("no audit of this module has that key")
    commit = git(root, "rev-parse", "HEAD")
    if commit is None or git(root, "status", "--porcelain", "--untracked-files=all") != "":
        raise Refused("the tree is not clean")
    for name in entry["records"].values():
        if (root / protocol["outputs"]["logs"] / name).exists():
            raise Refused(f"{name} is there already, and nothing is overwritten")
    writers = [p["key"] for p in protocol["passes"]
               if p["writes"] and p["writes"] in entry["reads_outputs"]]
    outputs = {need: completed(root, protocol, need) for need in {
        **dict.fromkeys(entry["needs"]), **dict.fromkeys(writers)}}
    digests = {}
    for x in protocol["inputs"]:
        found = hashes(root / x["path"])
        if (found[1], found[2]) != (x["blob"], x["size"]):
            raise Refused(f"{x['key']} is not the registered blob")
        digests[x["path"]] = found[0]
    return protocol, Given(entry, sha256, commit, digests,
                           {k: p for k, p in outputs.items() if p is not None}, root)


def opened(protocol: Json, entry: Json) -> List[Json]:
    """The inputs that the permissions of a pass open, in the order of the protocol."""
    return [x for x in protocol["inputs"]
            if x["role"] in ("parsed", "conditional") and set(x["permissions"]) & set(entry["permissions"])]


def reader(root: Path, protocol: Json, entry: Json) -> Reader:
    """Opens the input files that the permissions of a pass name, and no other: a document whole, a
    file of lines as a stream."""
    paths = {x["key"]: x["path"] for x in opened(protocol, entry)}

    def lines(path: Path) -> Iterator[Any]:
        with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as file:
            for line in file:
                yield json.loads(line)

    def load(key: str) -> Any:
        if key not in paths:
            raise Refused(f"no permission of the pass opens {key}")
        path = root / paths[key]
        return lines(path) if ".jsonl" in path.name else json.loads(path.read_bytes())
    return load


def resources(root: Path, protocol: Json, clock: float, processor: float) -> Json:
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    cap, free = resource.getrlimit(resource.RLIMIT_AS)[0], shutil.disk_usage(root).free
    return {
        "wall time": {"ms": round(1000 * (time.monotonic() - clock))},
        "processor time": {"ms": round(1000 * (time.process_time() - processor))},
        "peak memory": {"address_space_kib": int(status["VmPeak"].split()[0]),
                        "resident_kib": int(status["VmHWM"].split()[0]),
                        "largest_child_resident_kib": resource.getrusage(
                            resource.RUSAGE_CHILDREN).ru_maxrss},
        "processes": {"most Python processes alive": 1},
        "the cap": {"address_space_kib": None if cap == resource.RLIM_INFINITY else cap // 1024},
        "total memory": {"bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")},
        "free storage and the margin after two scratch copies": {
            "free_bytes": free,
            "margin_bytes": free - 2 * sum(x["size"] for x in protocol["inputs"])},
        "the budget recorded before the pass": BUDGET}


def write(path: Path, record: Json, names: Sequence[str]) -> Json:
    """Writes a record once, with the registered names, and returns its line for the completion."""
    data = canonical(record)
    if set(record) != set(names) or re.search(
            rb"(?<![\w.])/(home|root|tmp|mnt|Users|var)/|[\w.]@[\w-]+\.", data):
        raise Refused("a record has other fields than the protocol, or a path of the machine")
    with path.open("xb") as file:
        file.write(data)
    return {"path": path.name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def perform(root: Path, key: str, scratch: Optional[Path]) -> int:
    """One audit: 0 when it agrees, 1 when it finds a mismatch or breaks off. Without a `scratch` it
    is itself the records preflight, on the constructed input."""
    protocol, given = started(root, key)
    passed = [] if scratch is None else records_preflight(key, scratch)
    logs, names = protocol["outputs"]["logs"], given.entry["records"]
    attempt = 1
    while any((root / logs / f"failed-{attempt}.{n}").exists() for n in names.values()):
        attempt += 1

    def now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    begun, clock, processor = now(), time.monotonic(), time.process_time()
    output, reason = None, None
    try:
        output, wrong = AUDITS[key](protocol, reader(root, protocol, given.entry), given)
        if wrong:
            reason = f"{wrong} mismatches; each is in the output record"
        if any(hashes(root / p)[0] != s for p, s in given.digests.items()):
            reason = "an input changed during the pass"
    except Refused as error:
        reason = str(error)
    except BaseException as error:                         # its text could hold a value: the type
        step = error.__traceback__
        while step is not None and step.tb_next is not None \
                and step.tb_next.tb_frame.f_code.co_filename == __file__:
            step = step.tb_next
        reason = f"{type(error).__name__} at line {step.tb_lineno if step else 0} of the module"
    prefix = "" if reason is None else f"failed-{attempt}."
    made = []

    def record(kind: str, value: Json) -> None:
        line = write(root / logs / (prefix + names[kind]), value, protocol["records"][kind])
        made.append({**line, "path": logs + line["path"]})
    if output is not None:
        record("output", output)
    record("resources", resources(root, protocol, clock, processor))
    record("run", {
        "pass": key, "attempt": attempt,
        "command, relative to the root of the repository":
            f"python -B -m tests.t16a_audit {key} --scratch SCRATCH",
        "commit": given.commit, "clean tree": True, "sha256 of the protocol": given.protocol_sha256,
        "input paths with their digests": [{"path": p, "sha256": s} for p, s in (
            *given.digests.items(),
            *((str(p.relative_to(root)), hashes(p)[0]) for p in given.outputs.values()))],
        "start": begun, "end": now(), "exit code": 0 if reason is None else 1,
        "the reason of a failure, with the omissions that caused it":
            None if reason is None else {"reason": reason, "omissions": []},
        "the records preflight that was passed": passed})
    if reason is None:
        record("completion", {"pass": key, "attempt": attempt,
                              "every other file of the pass with its size and sha256": sorted(
                                  made, key=lambda f: str(f["path"]))})
    return 0 if reason is None else 1


def records_preflight(key: str, scratch: Path) -> List[Json]:
    """The same pass on a small constructed input in a scratch folder: every record is opened."""
    with tempfile.TemporaryDirectory(dir=scratch, prefix="t16a-records-") as folder:
        root = Path(folder)
        constructed(root, traced() if key == "d4_audit" else {**example(), **UNLOST}
                    if key == "d8_audit" else example(), last={
                        "d2_audit": "d2", "d3_audit": "d3", "d4_audit": "d4", "d8_audit": "d8"}.get(key, "d1"),
                    unread=REFERRED if key == "d8_audit" else ())
        ended, out = perform(root, key, None), []
        protocol = json.loads((root / PROTOCOL).read_bytes())
        entry = next(p for p in protocol["passes"] if p["key"] == key)
        for kind, name in sorted(entry["records"].items()):
            path = root / protocol["outputs"]["logs"] / name
            try:
                whole = set(json.loads(path.read_bytes())) == set(protocol["records"][kind])
            except (OSError, ValueError):
                whole = False
            if ended or not whole:
                raise Refused(f"the records preflight left no whole {name}")
            sha256, _, size = hashes(path)
            out.append({"path": protocol["outputs"]["logs"] + name, "sha256": sha256, "size": size})
        return out


# ── 9. the constructed input ────────────────────────────────────────────────────────────────
def mark(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


#: One label of `CooperateOpen` made certain, in replay form; the sha256 of the start documents of the
#: first two injections, and of each after this patch.
CERTAIN = ('[{"case":"CooperateOpen/outcome#1","distribution":{"deterministic":"opened"},'
           '"node":"CooperateOpen/outcome","op":"set_distribution"}]')
WEDGE_STARTS = ["89b0531a61f07022a1512a091088733925b9009e6241f9c18fd458bb46f47d29",
                "e81fe94212c23f3edbee1f79234686921b5dec21090a11275d808f74390c49f7"]
WEDGE_AFTER = ["1ecafb29c0953fec43474640163c68423c3a47aa602628fc7029da85e5eb1b1b",
                "ba4510ac37fd1446fbc0d01be8cd61f11e6405f4c5b6df584498c5f1fa69a495"]


#: The files that P5b alone opens, for input without a first loss. Nothing refers to the first two.
REFERRED = ("final/texts.jsonl.gz", "final/records.jsonl.gz")
UNLOST: Json = {**dict.fromkeys(REFERRED, ()), "final/deployments.jsonl.gz": ()}


def example() -> Json:
    """Small constructed files by the key of the input, whole and without a defect: final data with
    the units 1 and 2 in stratum E and 3 in another; four runs of T14 for an arm; units 35 and 36."""
    arms = ["S1", "S0", "S0-100", "S0-1000", "S0-10000"]
    unit_looks = [{"end": 10, "failed": None, "stage": None}, {"end": 640, "failed": None,
                                                               "stage": None}]
    metrics = [{"unit": u, "arm": a, "start": s, "stream": 0, "complete": True, "looks": [
        {"end": 10, "recovered": False}, {"end": 640, "recovered": True}], "recovered": True,
        "first_recovery": 640, "follow_up": 0, "at_risk": False, "relapses": [], "failed_looks": 0,
        "event_looks": 0, "failed_decisions": []} for u, s in ((1, "a"), (2, "a"), (3, "b"))
        for a in (*arms, "P")]
    recovery = [{"arm": a, "stratum": s, "units": 2, "recovered at the horizon": 2,
                 "recovered at some look": 2, "first recovery": [640, 640], "follow-up": [0, 0],
                 "at risk": 0, "relapsed": 0, "looks of relapses": []}
                for a in (*arms, "P") for s in ("B", "E")]
    injections = ["R1:Goto/outcome:agent=A", "R1:Goto/outcome:at(B,handle_left)"]
    step = {"proposers": ["statistical"], "pool": 3, "preference": "canonical JSON", "tied": 1,
            "one class": True, "applied": 0, "group": [0]}
    rows = [[stage, i, f"stream {s}", 20, s, 20] for stage in (STAGE, "mandatory, 100 episodes")
            for i in injections for s in (0, 1)]
    runs = [[k, arm, [0], [k // 2 % 2], [step], [], "nothing better", False, None, 0]
            for k in range(len(rows)) for arm in ("S", "LS", "H")]
    event = {"previous_deployment": mark("d1"), "previous_root": mark("r1"), "number": 0,
             "kind": "change", "look": 1, "boundary": 0, "refers": None, "status": None,
             "category": "T", "operations": [{"op": "split_case"}], "head": "h", "entry": "e",
             "id_map": {}, "names": [], "labels": [], "details": {
                 "ledger": "l", "entries": [{"weight": "1", "start": 0, "source": "sweep",
                                             "slot": None, "log_ratio": "1.0"}],
                 "groups_needed": [], "tied": [], "equivalent": [], "document": mark("new")}}
    deployments = [{"unit": u, "arm": a, "receipt": {
        "sequence": n, "previous_receipt": None if n == 1 else mark("first"),
        "previous_root": mark("r0"), "root": mark("r1"), "events": [mark("e")] * (n - 1),
        "deployment": mark(f"d{n}")}, "record": {
            **dict.fromkeys(RECORD), "document": mark("start" if n == 1 else "new"),
            "lineage": mark("lineage"), "status": "consistent"},
        "bodies": [] if n == 1 else [event, mark("look")]}
        for u in (35, 36) for a in ("S1", "S0") for n in (1, 2)]
    looks = [{"end": 10, "failed": None, "stage": None, "status": "consistent", "sequence": 2,
              "decided": None},
             {"end": 20, "failed": "solver", "stage": "solve", "status": "consistent", "sequence": 2,
              "decided": {"head": mark("new"), "events": [], "documents": []}}]
    state = [["at", ["A", "hall"]]]
    files = {
        "final/protocol.json": {"format": "raw", "set": "final", "looks": [10, 640], "units": [
            {"unit": u, "start": s, "stream": 0, "arms": [*arms, "P"]}
            for u, s in ((1, "a"), (2, "a"), (3, "b"))],
            "starts": {"a": {"stratum": "E"}, "b": {"stratum": "B"}}},
        "final/metrics.jsonl": metrics,
        "final/unit_arms.jsonl.gz": [{"unit": r["unit"], "arm": r["arm"], "looks": unit_looks}
                                     for r in metrics],
        "final/results.json": {"recovery": recovery},
        "t14/protocol.json": {"starts": {"A": [
            {"id": i, "role": "new", "sha256": s} for i, s in (
                *zip(injections, WEDGE_STARTS), ("R9:other", mark("other")))]}},
        "t14/final_wedge.json": {"format": WEDGE_FORM[0], "set": WEDGE_FORM[1], "raw": {
            "rows": rows, "run columns": COLUMNS, "runs": runs, "texts": [CERTAIN],
            "documents": WEDGE_AFTER}},
        "validation/protocol.json": {
            "format": "raw", "set": "validation", "looks": [10, 20], "true": mark("true"),
            "units": [{"unit": u, "start": "a", "stream": u % 2, "arms": ["S1", "S0"]}
                      for u in (34, 35, 36)],
            "starts": {"a": {"stratum": "E", "document": mark("start")}}},
        "validation/unit_arms.jsonl.gz": [
            {"unit": u, "arm": a, "looks": looks, "evidence": [[[0, 2], [1, 1]], [[1, 3]]]}
            for u in (35, 36) for a in ("S1", "S0")],
        "validation/deployments.jsonl.gz": deployments,
        "validation/texts.jsonl.gz": [{"digest": mark(n), "text": {}} for n in (
            "start", "true", "new", "lineage", "unused")],
        "validation/records.jsonl.gz": [["initial", state], ["step", state, "Goto(A)", state, ["x"]],
                                        ["initial", state]]}
    whole: Json = json.loads(json.dumps(files))            # no two rows share an object
    return whole


def chained(unit: int, looks: Sequence[Json], start: Json, arm: str = "S1"
            ) -> Tuple[Json, List[Json], List[Json]]:
    """A unit under an arm as tests/t15_eval.py::RawWriter stores it: its row, its deployments and their
    texts. A look has its stored fields, `window`, and when it succeeded `events`, the bodies without
    the two names of what was in force, and `document`, the head after it."""
    previous, rows, texts = None, [], []
    for n, k in enumerate([{"document": start, "events": [], "status": "consistent"}, *(
            k for k in looks if k["failed"] is None)], 1):
        receipt: Json = previous or {"deployment": None, "root": NO_LOG}
        bodies = [{**b, "previous_deployment": receipt["deployment"], "previous_root": receipt["root"]}
                  for b in k["events"]] + [mark(f"look {n}")] * (n > 1)
        events, root = [sealed(b) if thing(b) else str(b) for b in bodies], receipt["root"]
        for e in events:
            root = hashlib.sha256(bytes.fromhex(root) + bytes.fromhex(e)).hexdigest()
        whole = {**dict.fromkeys(RECORD), "document": k["document"], "lineage": {"number": n},
                 "log_root": root, "parent": receipt["deployment"], "status": k["status"]}
        record = {**whole, "document": sealed(k["document"]), "lineage": sealed({"number": n})}
        texts += [{"digest": record[x], "text": whole[x]} for x in ("document", "lineage")]
        previous = {"format": "maaos-t15-receipt/1", "sequence": n, "events": events, "root": root,
                    "previous_receipt": None if previous is None else sealed(previous),
                    "previous_root": receipt["root"], "deployment": sealed(whole)}
        rows.append({"unit": unit, "arm": arm, "receipt": previous, "record": record,
                     "bodies": bodies})
    sequence, stored = 1, []
    for k in looks:
        sequence += k["failed"] is None
        stored.append({**{n: k[n] for n in ("end", "failed", "stage", "status", "decided")},
                       "sequence": sequence})
    return {"unit": unit, "arm": arm, "looks": stored, "evidence": [k["window"] for k in looks]}, \
        rows, texts


def traced(units: Optional[Mapping[int, Sequence[Json]]] = None, start: Optional[Json] = None,
           true: Optional[Json] = None, records: Sequence[Any] = (["initial", []],),
           schedule: Sequence[int] = (10, 20)) -> Json:
    """`example` with the files of D4 for these looks of the units 35 and 36. Without them each unit
    has an unchanged look and a failed one, and the document is that of the door domain."""
    if start is None or units is None:
        from tests.t12_corpus import base_document
        start = base_document("wedge")
        look = {"failed": None, "stage": None, "status": "consistent", "decided": None, "events": [],
                "document": start, "window": [[0, 2]]}
        units = {u: [{**look, "end": 10}, {**look, "end": 20, "failed": "solve: x", "stage": "solve",
                                           "decided": {"head": sealed(start), "events": [],
                                                       "documents": []}}] for u in (35, 36)}
    files, true = example(), true or start
    made = [chained(u, looks, start) for u, looks in units.items()]
    texts = [*({"digest": sealed(d), "text": d} for d in (start, true)), *(t for m in made for t in m[2])]
    files["validation/protocol.json"].update(
        format=VALIDATION_FORM[0], looks=list(schedule), true=sealed(true),
        starts={"a": {"stratum": "E", "document": sealed(start)}})
    files["validation/unit_arms.jsonl.gz"] = [m[0] for m in made]
    files["validation/deployments.jsonl.gz"] = [d for m in made for d in m[1]]
    files["validation/texts.jsonl.gz"] = list({t["digest"]: t for t in texts}.values())
    files["validation/records.jsonl.gz"] = list(records)
    whole: Json = json.loads(json.dumps(files))
    return whole


def small(protocol: Json) -> Json:
    """The registered protocol with the populations of the constructed files."""
    out: Json = json.loads(json.dumps(protocol))
    p = out["populations"]
    p["D1"].update(factors={"units": 2, "arms": 5}, expected=10, starts=1)
    p["D2"].update(injections=p["D2"]["injections"][:2], streams=[0, 1], expected=12)
    p["D3"].update(parent_expected=4)
    p["D8"].update(parent_expected=8)
    out["reconciliation"]["T14"]["values"] = dict.fromkeys(p["D2"]["arms"], 0)
    known = out["reconciliation"]["T15_final"]
    known.update(units=2, recovered_at_the_horizon={"S1": 2}, values={
        a: [at_risk and 0, 0] for a, (at_risk, _) in known["values"].items()})
    return out


def constructed(root: Path, files: Json, report: Optional[Json] = None,
                bodies: Mapping[str, Json] = {}, last: str = "d1", unread: Iterable[str] = (),
                change: Callable[[Json], Any] = lambda protocol: None) -> None:
    """A small repository with these input files, a report of the preflight and the results on them up
    to the pass `last`, with their records, committed. Without a `report` or a body of the pass it is
    what this module computes, which is enough to see that the records are written and shows nothing
    about the numbers: the tests bring their own. `change` is made to the small protocol, and the
    header of no result has the inputs `unread`."""
    def put(path: str, data: bytes) -> Json:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
        return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    protocol = small(json.loads((ROOT / PROTOCOL).read_bytes()))
    change(protocol)
    protocol["inputs"] = [x for x in protocol["inputs"] if x["key"] in files]
    for x in protocol["inputs"]:
        value = files[x["key"]]
        data = b"".join(map(canonical, value)) if ".jsonl" in x["key"] else canonical(value)
        put(x["path"], gzip.compress(data, mtime=0) if x["key"].endswith(".gz") else data)
        _, x["blob"], x["size"] = hashes(root / x["path"])
    stated = put(PROTOCOL, canonical(protocol))
    versions = {o["path"]: o["schema_version"] for o in protocol["outputs"]["results"]}
    made_by: Dict[str, Callable[[Json, Reader], Json]] = {
        "preflight": count, "d1": body_d1, "d2": body_d2, "d3": body_d3, "d4": body_d4,
        "d8": lambda protocol, load: body_d8(protocol, load, *before_d8(root, protocol))}
    ready = bodies.get("d8_readiness") or {"what was checked": "", "the keys checked": [],
                                           "every failure with its key and kind": []}
    chain = {"d4": ("preflight", "d4"), "d8": ("preflight", "d1", "d8_readiness", "d8")}.get(
        last, ("preflight", "d1", "d2", "d2_audit", "d3"))
    for key in chain[:chain.index(last) + 1]:
        entry = next(p for p in protocol["passes"] if p["key"] == key)
        logs, names = protocol["outputs"]["logs"], entry["records"]
        made = [put(logs + name, canonical({"exit code": 0} if kind == "run" else ready if kind == "check"
                                            else {}))
                for kind, name in names.items() if kind != "completion"]
        whole = report if key == "preflight" else None
        if entry["writes"] and whole is None:
            read = [x["path"] for x in opened(protocol, entry) if x["key"] not in unread] + entry[
                "reads_outputs"]
            load = reader(root, protocol, entry)
            whole = {"header": {
                "schema_version": versions[entry["writes"]], "protocol_sha256": stated["sha256"],
                "commit": "0" * 40, "tools": {"python": "3"},
                "inputs": [{"path": p, "sha256": hashes(root / p)[0]} for p in read]},
                "body": bodies.get(key) or made_by[key](protocol, load)}
        if entry["writes"]:
            made.append(put(entry["writes"], canonical(whole)))
        put(logs + names["completion"], canonical({
            "pass": key, "attempt": 1,
            "every other file of the pass with its size and sha256": made}))
    for command in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t16a", "-c", "user.email=t16a",
                    "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "x"]):
        if git(root, *command) is None:
            raise Refused("the constructed repository cannot be made")


# ── 10. the command ──────────────────────────────────────────────────────────────────────────
def capped(protocol: Json) -> bool:
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    return bool(limit != resource.RLIM_INFINITY
                and limit <= 1024 * protocol["limits"]["address_space_kib"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t16a_audit")
    parser.add_argument("key", choices=sorted(AUDITS))
    parser.add_argument("--scratch", required=True, type=Path)
    given = parser.parse_args(argv)
    scratch = given.scratch.resolve()
    try:
        if not capped(json.loads((ROOT / PROTOCOL).read_bytes())):
            raise Refused("the address space is not capped as the protocol says")
        if not scratch.is_dir() or any(scratch.is_relative_to(p) for p in (ROOT, Path("/tmp"))):
            raise Refused("the scratch folder is an existing one outside the repository and /tmp")
        code = perform(ROOT, given.key, scratch)
    except Refused as error:
        print(f"{given.key}: not started: {error}")
        return 2
    print(f"{given.key}: " + ("agrees" if code == 0 else "FAILED; the records say why"))
    return code


if __name__ == "__main__":
    sys.exit(main())
