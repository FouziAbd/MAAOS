"""T16A: the independent recomputation (ADR T16A, 2.4 and 2.9; `protocol.json`, "passes").

    python -B -m tests.t16a_audit preflight_audit --scratch FOLDER

It was written from the protocol and from the source of the writers of T14 and T15, without the code
that it audits, and it imports no other module of T16A. Card S5b has the audit of the structural
preflight: the expected, the observed and the usable keys of every population, the one reason of
every omission, the rows outside the populations, and the presence, the type and the gap of every
stored field, each counted here from the input files and only then compared with `schema.json`.

Of an outcome it asks whether it is there and of which type. No value of an input file stands in a
record, a message or an exception. A pass that finds a mismatch, or breaks off, leaves its records
under the prefix `failed-<n>.` and no completion record.

Parts: 1 types and fields; 2 the count; 3 the comparison; 4 the records and the start of a pass;
5 the constructed input of the records preflight; 6 the command.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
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


def fields_of(protocol: Json, deliverable: str) -> List[Field]:
    """The stored fields of a deliverable that the preflight checks, in the order of the protocol."""
    out = [Field(s["file"], f["field"], f["type"], f["writer"], tuple(f["needed_for"]))
           for s in protocol["stored_fields"]
           if s["deliverable"] == deliverable and s["checked_by"] == "preflight"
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

    def __init__(self, protocol: Json, name: str, keys: Iterable[Key]) -> None:
        self.name, self.keys = name, list(dict.fromkeys(keys))
        self.fields = fields_of(protocol, name)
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
    """D4. That every look has the deployment of its sequence is asked of the failed looks too: it
    holds for them by the writer, and which look failed is an outcome."""
    run, rule = load("validation/protocol.json"), protocol["populations"]["D4"]
    units = rows_by(run.get("units"), "unit")
    unexpected["validation/protocol.json"] = sum(
        len(r) for k, r in units.items() if k[0] not in rule["units"])
    d4 = Count(protocol, "D4", [(u, a) for u in rule["units"] for a in rule["arms"]])
    seen: Dict[Key, int] = collections.Counter()
    fits: Dict[Key, bool] = {}
    wanted: Dict[Key, List[Any]] = {k: [] for k in d4.keys}      # the sequences of its looks
    sequences: Dict[Key, List[Any]] = {k: [] for k in d4.keys}   # those of its deployments
    named: Dict[Key, Set[str]] = {k: set() for k in d4.keys}     # the texts it refers to
    lines: Dict[Key, Set[int]] = {k: set() for k in d4.keys}     # the records it refers to

    file = "validation/unit_arms.jsonl.gz"
    unexpected[file] = 0
    for row in load(file):
        key = route(row, "unit", "arm")
        if key is None or key not in d4.states:
            unexpected[file] += 1
            continue
        seen[key] += 1
        looks, evidence = row.get("looks"), row.get("evidence")
        fits[key] = not (isinstance(looks, list) and isinstance(evidence, list)
                         and len(looks) != len(evidence))
        wanted[key] += [s for s in places(row, "looks[].sequence") if integer(s)]
        lines[key] |= {x[0] for x in places(row, "evidence[][]") if shape(integer, integer)(x)}
        d4.add(key, states_of(d4.fields, file, {"": [row]}))

    file = "validation/deployments.jsonl.gz"
    unexpected[file] = 0
    for row in load(file):
        key = route(row, "unit", "arm")
        if key is None or key not in d4.states:
            unexpected[file] += 1
            continue
        sequences[key] += places(row, "receipt.sequence")
        named[key] |= {x for p in ("record.document", "record.lineage") for x in places(row, p)
                       if digest(x)}
        d4.add(key, states_of(d4.fields, file, {"": [row]}))

    for key in d4.keys:
        unit = units.get(key[:1], [])
        start: Any = start_of(run, unit[0]) if unit else None
        named[key] |= {str(x) for x in (run.get("true"), (start or {}).get("document"))
                       if digest(x)}
        fits[key] = (fits.get(key, False) and bool(unit) and arms_allow(unit, key[1])
                     and bool(sequences[key]) and set(wanted[key]) <= {
                         s for s in sequences[key] if integer(s)}
                     and (start is not None or not text(unit[0].get("start"))))
        d4.add(key, states_of(d4.fields, "validation/protocol.json", {
            "": [run], "units[].": unit, "starts{id}.": [start] if start else []}))

    def referred(file: str, rows: Iterable[Tuple[Any, Any]], to: Mapping[Key, Set[Any]]
                 ) -> Dict[Any, int]:
        """Adds the rows of a shared file that the keys refer to, and says how often each is there."""
        there: Dict[Any, int] = collections.Counter()
        unexpected[file] = 0
        for name, row in rows:
            mine = [k for k in d4.keys if name in to[k]]
            unexpected[file] += not mine
            there[name] += bool(mine)
            states = states_of(d4.fields, file, {"": [row]}) if mine else {}
            for k in mine:
                d4.add(k, states)
        for k in d4.keys:                                  # a key that refers to no row at all
            d4.add(k, {(f.file, f.name): THERE for f in d4.fields if f.file == file})
        return there
    found = referred("validation/texts.jsonl.gz", (
        ((route(row, "digest") or (None,))[0], row) for row in load("validation/texts.jsonl.gz")),
        named)
    numbers = referred("validation/records.jsonl.gz",
                       enumerate(load("validation/records.jsonl.gz")), lines)
    for key in d4.keys:
        d4.judge(key, rows=seen[key], others=(
            len(units.get(key[:1], ())), *collections.Counter(
                s for s in sequences[key] if integer(s)).values(), *(found[d] for d in named[key])),
            joined=fits[key] and all(found[d] for d in named[key])
            and all(numbers[n] for n in lines[key]))
    return [d4]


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


def compare(protocol: Json, body: Any, mine: Json) -> Tuple[int, List[Json]]:
    """How many values were compared, and every mismatch. Of the report a count, a registered word or
    an expected key is shown, and nothing else."""
    compared, wrong = 0, []
    allowed = protocol["preflight"]["may_report"]
    words = {*ORDER, *(r["file"] for r in mine["unexpected_rows"]), *(
        str(w) for p in mine["populations"] for w in (p["population"], p["parent"], *p["usable"])),
        *(str(f[k]) for f in mine["fields"] for k in ("deliverable", "file", "field")), *allowed,
        *(name for names in allowed.values() for name in names)}

    def shown(x: Any) -> Any:
        if isinstance(x, (list, tuple)):
            return [shown(y) for y in x]
        return x if x is None or integer(x) or text(x) and x in words else OTHER

    def check(at: Sequence[Any], report: Any, counted: Any) -> None:
        nonlocal compared
        compared += 1
        if not same(report, counted):
            wrong.append({"at": shown(at), "report": shown(report), "count": counted})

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
    return compared, wrong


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


def preflight_audit(protocol: Json, load: Reader, given: "Given") -> Tuple[Json, int]:
    """The record of the output and the number of mismatches. The count is complete before the report
    is opened."""
    mine = count(protocol, load)
    report: Any = json.loads(given.outputs["preflight"].read_bytes())
    head: Any = report.get("header") if thing(report) else None
    head = head if thing(head) else {}
    compared, wrong = compare(protocol, report.get("body") if thing(report) else None, mine)
    version = next(o["schema_version"] for o in protocol["outputs"]["results"]
                   if o["holds"] == "preflight")
    inputs: Any = head.get("inputs")
    read = {x.get("path"): x.get("sha256") for x in inputs if thing(x) and text(x.get("path"))
            } if isinstance(inputs, list) else {}
    checks = {
        "the two parts of the file": thing(report) and set(report) == {"header", "body"},
        "header: the names": set(head) == set(protocol["outputs"]["layout"]["header"]),
        "header: schema_version": same(head.get("schema_version"), version),
        "header: protocol_sha256": same(head.get("protocol_sha256"), given.protocol_sha256),
        "header: the digests of the inputs": bool(read) and all(
            given.digests.get(p) == s for p, s in read.items())}
    wrong += [{"at": [name], "report": OTHER, "count": None} for name, ok in checks.items() if not ok]
    return {
        "what was compared": "the body of schema.json, whole, with a count made from the input files "
                             "before the report was opened; of its header the names, the version, the "
                             "digest of the protocol and those of the inputs",
        "values compared and mismatches": {"compared": compared + len(checks),
                                           "mismatches": len(wrong)},
        "its own coverage counts and the mismatches with the result file": {
            "counts": mine, "mismatches": wrong},
        "the sentence of the limit": protocol["records"]["limit_sentence"]}, len(wrong)


# ── 4. the records and the start of a pass ──────────────────────────────────────────────────
#: The audits of this module by the key of their pass. A later card adds its own.
AUDITS: Dict[str, Callable[[Json, Reader, "Given"], Tuple[Json, int]]] = {
    "preflight_audit": preflight_audit}


class Given(NamedTuple):
    """What a pass starts from, checked."""
    entry: Json                                            # of protocol.passes
    protocol_sha256: str
    commit: str
    digests: Dict[str, str]                                # path -> sha256 of every input
    outputs: Dict[str, Path]                               # pass -> the result file it wrote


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
    outputs = {need: completed(root, protocol, need) for need in entry["needs"]}
    digests = {}
    for x in protocol["inputs"]:
        found = hashes(root / x["path"])
        if (found[1], found[2]) != (x["blob"], x["size"]):
            raise Refused(f"{x['key']} is not the registered blob")
        digests[x["path"]] = found[0]
    return protocol, Given(entry, sha256, commit, digests,
                           {k: p for k, p in outputs.items() if p is not None})


def reader(root: Path, protocol: Json, entry: Json) -> Reader:
    """Opens the input files that the permissions of a pass name, and no other: a document whole, a
    file of lines as a stream."""
    paths = {x["key"]: x["path"] for x in protocol["inputs"]
             if x["role"] == "parsed" and set(x["permissions"]) & set(entry["permissions"])}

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
        constructed(root, example())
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


# ── 5. the constructed input ────────────────────────────────────────────────────────────────
def mark(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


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
    step = {"proposers": ["statistics"], "pool": 3, "preference": "price", "tied": 1,
            "one class": True, "applied": 0, "group": [0]}
    rows = [[stage, i, f"stream {s}", 20, s, 20] for stage in (STAGE, "mandatory, 100 episodes")
            for i in injections for s in (0, 1)]
    runs = [[k, arm, [0], [0], [step], [], "no change", False, None, 0]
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
            {"id": i, "role": "new", "sha256": mark(i)} for i in (*injections, "R9:other")]}},
        "t14/final_wedge.json": {"format": "t14", "set": "A", "raw": {
            "rows": rows, "run columns": COLUMNS, "runs": runs, "texts": ['[{"op":"add_effect"}]'],
            "documents": [mark("after")]}},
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


def small(protocol: Json) -> Json:
    """The registered protocol with the populations of the constructed files."""
    out: Json = json.loads(json.dumps(protocol))
    p = out["populations"]
    p["D1"].update(factors={"units": 2, "arms": 5}, expected=10)
    p["D2"].update(injections=p["D2"]["injections"][:2], streams=[0, 1], expected=12)
    p["D3"].update(parent_expected=4)
    p["D8"].update(parent_expected=8)
    return out


def constructed(root: Path, files: Json, report: Optional[Json] = None) -> None:
    """A small repository with these input files, a report of the preflight on them and its records,
    committed. Without a `report` its body is the count of this module, which is enough to see that
    the records are written and shows nothing about the count: the tests bring reports of their own."""
    def put(path: str, data: bytes) -> Json:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
        return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    protocol = small(json.loads((ROOT / PROTOCOL).read_bytes()))
    protocol["inputs"] = [x for x in protocol["inputs"] if x["key"] in files]
    for x in protocol["inputs"]:
        value = files[x["key"]]
        data = b"".join(map(canonical, value)) if ".jsonl" in x["key"] else canonical(value)
        put(x["path"], gzip.compress(data, mtime=0) if x["key"].endswith(".gz") else data)
        _, x["blob"], x["size"] = hashes(root / x["path"])
    stated = put(PROTOCOL, canonical(protocol))
    entry = next(p for p in protocol["passes"] if p["key"] == "preflight")
    if report is None:
        report = {"header": {
            "schema_version": protocol["outputs"]["results"][0]["schema_version"],
            "protocol_sha256": stated["sha256"], "commit": "0" * 40, "tools": {"python": "3"},
            "inputs": [{"path": x["path"], "sha256": hashes(root / x["path"])[0]}
                       for x in protocol["inputs"]]},
            "body": count(protocol, reader(root, protocol, entry))}
    logs, names = protocol["outputs"]["logs"], entry["records"]
    made = [put(entry["writes"], canonical(report)),
            put(logs + names["run"], canonical({"exit code": 0})),
            put(logs + names["resources"], canonical({}))]
    put(logs + names["completion"], canonical({
        "pass": "preflight", "attempt": 1,
        "every other file of the pass with its size and sha256": made}))
    for command in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t16a", "-c", "user.email=t16a",
                    "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "x"]):
        if git(root, *command) is None:
            raise Refused("the constructed repository cannot be made")


# ── 6. the command ──────────────────────────────────────────────────────────────────────────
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
