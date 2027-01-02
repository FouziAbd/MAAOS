"""T16A-Q1, the comparison of the two programs' files (ADR T16A-Q1, decisions 5, 6 and 9; rules
8a to 8d and 15 of `protocol.json`).

    python -B tests/t16a_q1_compare.py <pass>

`structure_compare` compares the two structure files and writes `structure.json`; `result_compare`
compares the two results and writes `comparison.json`; each has two regenerations. A comparing
function is given the two reduced files and the protocol, whose numbers are its constants. It reads
no input and makes no count of its own but those of the rows before it. The entry checks the control
records and keeps the records of the pass.

Exit code 0: done. 1: stopped, with a failure record. 2: not started, and nothing is written. A
report names a rule and a place. No value, arm, start, look or cell is told.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import platform
import re
import resource
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

Json = Dict[str, Any]
Key = Tuple[int, str]

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/thesis/results/t16a_q1/protocol.json"
BOTH = ("primary", "second")
HEX40, HEX64 = re.compile("[0-9a-f]{40}"), re.compile("[0-9a-f]{64}")
REPORTED, PLACES = 100, 20


class Refused(Exception):
    """A start condition that does not hold. Its text names the condition alone."""


class Stop(Exception):
    """A violation or a difference after the start: the rule, its count and the places."""

    def __init__(self, rule: str, count: int, places: Sequence[Any]) -> None:
        super().__init__(rule)
        self.rule, self.count, self.places = rule, count, list(places)[:PLACES]


# ── reading and writing ─────────────────────────────────────────────────────────────────────

def parsed(data: bytes) -> Any:
    """The value of a JSON text. A repeated key and a number that is none are refused."""
    def once(pairs: List[Tuple[str, Any]]) -> Json:
        if len(dict(pairs)) != len(pairs):
            raise ValueError("a repeated key")
        return dict(pairs)

    def constant(_: str) -> Any:
        raise ValueError("no number")

    return json.loads(data.decode("utf-8"), object_pairs_hook=once, parse_constant=constant)


def written(value: Any) -> bytes:
    """`results.form` of the protocol."""
    return (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + "\n").encode("utf-8")


def result_of(data: bytes) -> Any:
    """The value of a file that has the registered form, to the byte; else None."""
    try:
        value = parsed(data)
        return value if written(value) == data else None
    except (ValueError, RecursionError):
        return None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def told(path: str, data: bytes) -> Json:
    return {"path": path, "size": len(data), "sha256": sha256(data)}


def fits(value: Any, shape: Any) -> bool:
    """Whether a value has a shape: an object with exactly these members, a list whose every element
    has the one shape, one of several shapes, a text of a pattern, a type (`object`: any value), or
    the constant itself. True is no integer, and neither is 1.0."""
    if isinstance(shape, dict):
        return (type(value) is dict and value.keys() == shape.keys()
                and all(fits(value[k], s) for k, s in shape.items()))
    if isinstance(shape, list):
        return type(value) is list and all(fits(v, shape[0]) for v in value)
    if isinstance(shape, tuple):
        return any(fits(value, s) for s in shape)
    if isinstance(shape, re.Pattern):
        return type(value) is str and shape.fullmatch(value) is not None
    if isinstance(shape, type):
        return shape is object or type(value) is shape
    return same(value, shape)


def same(a: Any, b: Any) -> bool:
    """Equal in types, lengths, keys and values: true and 1 differ, and so do 1 and 1.0."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    return bool(a == b)


# ── the forms ───────────────────────────────────────────────────────────────────────────────

INPUT = {"key": str, "path": str, "blob": HEX40, "size": int, "sha256": HEX64}


def header_form(p: Json, path: str) -> Json:
    return {"schema_version": p["results"]["schema_versions"][Path(path).name],
            "protocol_sha256": HEX64, "inputs": [INPUT], "commit": HEX40,
            "tools": {"python": str}}


def identity_form(p: Json, path: str) -> Json:
    """Of identity.json, whose fingerprints stand beside the registered identities."""
    return {"header": header_form(p, path), "body": {
        "label": p["results"]["bodies"]["identity.json"]["label"],
        "pinned_commit": p["inputs"]["pinned_commit"], "files": [INPUT]}}


def rules_of(p: Json, program: str) -> List[str]:
    """The rules whose counts a structure file states: form, identity and those of its S5 pass."""
    return ["form", "identity", *(rule for rule, x in p["rules"].items() if isinstance(x, dict)
                                  and x["by"] == f"{program}, S5")]


def inputs_of(p: Json, program: str) -> List[str]:
    """The keys of the inputs that the S5 pass of a program reads."""
    reads = {path for x in p["passes"] if x["step"] == "S5" and x["writes"]
             and x["program"] == p["programs"][program] for path in x["reads"]}
    return [f["key"] for f in p["inputs"]["files"] if f["path"] in reads]


def structure_form(p: Json, program: str, path: str) -> Json:
    body = {"program": program, "violations": dict.fromkeys(rules_of(p, program), int),
            "routing": dict.fromkeys(inputs_of(p, program),
                                     {"read": int, "selected": int, "passed_over": int}),
            "totals": {"keys": int, "deployments": int, "changes": int}, "rows": list}
    if program == "primary":
        body["d1_header"] = {"schema_version": str, "protocol_sha256": HEX64, "inputs": list,
                             "commit": HEX40, "tools": dict}
    return {"header": header_form(p, path), "body": body}


STRUCTURE_ROW = {"unit": int, "arm": str, "n": int, "changes": [[int]]}


def structure_row(row: Any) -> bool:
    return fits(row, STRUCTURE_ROW) and all(len(c) == 3 for c in row["changes"])


def result_form(p: Json, program: str, path: str) -> Json:
    """What must hold before two results can be compared. What their elements hold is compared."""
    return {"header": header_form(p, path), "body": {
        "program": program, "input_note": str, "rows": [dict], "t16": [dict], "sentences": [str],
        "tables": {name: [dict] for name in tables_of(p)}}}


def tables_of(p: Json) -> List[str]:
    return [name for name in p["results"]["tables"] if re.fullmatch("TQ[1-9]", name)]


def whole_result(p: Json, body: Json) -> bool:
    """Whether a result has every row, cell and sentence of the registered form, each in its types.
    Asked of two equal results, which could be equal and both wrong."""
    people, tables = p["population"], p["results"]["tables"]
    arms, n = len(people["arms"]), people["units_per_arm"]
    number = (int, None)
    row = {"unit": int, "arm": str, "start": str, "n": int, "sequence": number, "position": number,
           "end": number, "cell": tuple(p["definitions"]["cells"]), "in_x": bool,
           "first_change_is_last_look": bool}
    if not fits(body["rows"], [row]):
        return False
    keys = [(r["unit"], r["arm"]) for r in body["rows"]]
    units = sorted({unit for unit, _ in keys})
    of = {"TQ1": {"arm": str}, "TQ2": {"arm": str, "end": int}, "TQ3": {"arm": str, "start": str},
          "TQ4": {"arm": str}}
    lines = {"TQ1": arms, "TQ2": arms * len(p["looks"]["grid"]), "TQ3": arms * people["starts"],
             "TQ4": arms}
    cells = {name: [{"row": x, "column": str, "value": int, "denominator": int,
                     "population": ("empty", "not empty")}] for name, x in of.items()}
    size = {name: k * len(tables[name]["columns"]) for name, k in lines.items()}
    cells["TQ5"] = [{"row": {"arm": str, "rule": str, "check": str}, "computed": int,
                     "reference": int, "kind": ("published", "identity"),
                     "place": (p["published_counts"]["place"], None), "equal": True}]
    size["TQ5"] = arms * len(tables["TQ5"]["checks"])
    t16 = [{"arm": str, "row": str, "over": object, "value": int, "denominator": n}]
    return (keys == [(unit, arm) for arm in people["arms"] for unit in units] and len(units) == n
            and fits(body["tables"], cells) and fits(body["t16"], t16)
            and all(len(body["tables"][name]) == k for name, k in size.items())
            and len(body["sentences"]) == arms
            and same(body["input_note"], p["results"]["privileged_input"]))


# ── the two comparisons ─────────────────────────────────────────────────────────────────────

def first_stop(found: Sequence[Json], counts: Json, stated: Sequence[Tuple[str, str, int]] = ()
               ) -> Optional[Stop]:
    """The first rule with a violation, those stated in a file before those counted here."""
    for rule, program, count in stated:
        if count:
            return Stop(rule, count, [program])
    for rule, count in counts.items():
        if count:
            return Stop(rule, count, [d.get("place", f"{d.get('where')} {d.get('index')}")
                                      for d in found if d["rule"] == rule])
    return None


def structures(files: Sequence[Json], p: Json) -> Tuple[Json, Optional[Stop]]:
    """Rules 8a to 8d over two structure files, the primary's first: the body of the report, and the
    stop that it holds. Each rule is counted whole, also after one that is violated."""
    people = p["population"]
    arms: List[str] = people["arms"]
    bodies = {name: x["body"] for name, x in zip(BOTH, files, strict=True)}
    keys: Dict[str, List[Key]] = {
        name: [(r["unit"], r["arm"]) for r in b["rows"]] for name, b in bodies.items()}
    held = {key for some in keys.values() for key in some}
    ordered = sorted(held | {(unit, arm) for unit, _ in held for arm in arms}, key=lambda k: (
        arms.index(k[1]) if k[1] in arms else len(arms), k[1], k[0]))
    index = {key: i for i, key in enumerate(ordered)}
    rows: Dict[str, Dict[Key, List[Json]]] = {name: {} for name in BOTH}
    for name in BOTH:
        for key, r in zip(keys[name], bodies[name]["rows"]):
            rows[name].setdefault(key, []).append(r)
    found: List[Json] = []

    def require(holds: bool, rule: str, place: Any, member: str) -> None:
        if not holds:
            found.append({"rule": rule, "place": place, "member": member})

    for name, some in keys.items():
        require(len(some) == people["unit_arms"], "8a", f"{name}.keys", "keys")
        require(len({unit for unit, _ in some}) == people["units_per_arm"], "8a",
                f"{name}.units", "units")
        for key in ordered:
            require(len(rows[name].get(key, ())) == 1 and key[1] in arms, "8a", index[key], "key")
        for before, after in itertools.pairwise(some):
            require(index[before] <= index[after], "8a", index[after], "key")

    for key in ordered:
        for member in ("n", "changes"):
            one, other = ([r[member] for r in rows[name].get(key, ())] for name in BOTH)
            require(one == other, "8b", index[key], member)

    derived = {name: {"keys": len(rows[name]), "deployments": sum(r["n"] for r in b["rows"]),
                      "changes": sum(len(r["changes"]) for r in b["rows"])}
               for name, b in bodies.items()}
    for total in derived["primary"]:
        require(derived["primary"][total] == derived["second"][total], "8c", total, total)
        for name, b in bodies.items():
            require(b["totals"][total] == derived[name][total], "8c", f"{name}.{total}", total)

    routing = {name: b["routing"] for name, b in bodies.items()}
    for key in (k for k in routing["primary"] if k in routing["second"]):
        for member, count in routing["primary"][key].items():
            require(count == routing["second"][key][member], "8d", f"{key}.{member}", member)
    for name in BOTH:
        for key, x in routing[name].items():
            require(x["read"] == x["selected"] + x["passed_over"] and min(x.values()) >= 0,
                    "8d", f"{name}.{key}.read", "read")
            expected = (derived[name]["deployments"] if key == "deployments"
                        else people["unit_arms"])
            require(x["selected"] == expected and (
                key == "deployments" or expected == derived[name]["keys"]),
                "8d", f"{name}.{key}.selected", "selected")
        for key, some_rows in rows[name].items():
            require(all(r["n"] >= 1 for r in some_rows), "8d", index[key], "n")

    times = Counter(d["rule"] for d in found)
    counts = {rule: times[rule] for rule in ("8a", "8b", "8c", "8d")}
    stated = [(rule, name, count) for name, b in bodies.items()
              for rule, count in sorted(b["violations"].items())]
    shared = ("form", "identity")
    stated.sort(key=lambda x: (shared.index(x[0]) if x[0] in shared else 2, x[0]))
    stop = first_stop(found, counts, stated)
    violations = {**{rule: count for rule, _, count in stated if rule not in shared}, **counts,
                  **{rule: {name: bodies[name]["violations"][rule] for name in BOTH}
                     for rule in shared}}
    return {"totals": derived["primary"], "routing": routing, "violations": violations,
            "differences": found[:REPORTED], "equal": stop is None}, stop


def results(files: Sequence[Json], p: Json) -> Tuple[Json, Optional[Stop]]:
    """Rule 15 over two results, the primary's first: the body of the report, and its stop. A row, a
    cell, a text or a member that differs is counted once; each field of it that differs is told."""
    one, other = files
    names = tables_of(p)
    parts = [("rows", one["body"]["rows"], other["body"]["rows"]),
             *((name, one["body"]["tables"][name], other["body"]["tables"][name])
               for name in names),
             *((name, one["body"][name], other["body"][name]) for name in ("t16", "sentences"))]
    found: List[Json] = []
    count = 0
    for where, mine, theirs in parts:
        for i, (a, b) in enumerate(itertools.zip_longest(mine, theirs)):     # None: in one alone
            if same(a, b):
                continue
            count += 1
            fields = (sorted(k for k in a.keys() | b.keys()
                             if k not in a or k not in b or not same(a[k], b[k]))
                      if isinstance(a, dict) and isinstance(b, dict) else [None])
            found += [{"rule": "15", "where": where, "index": i, "member": k} for k in fields]
    members = [(name, one["header"][name], other["header"][name])
               for name in ("protocol_sha256", "inputs", "tools")]
    for name, x, y in [*members, ("input_note", one["body"]["input_note"],
                                  other["body"]["input_note"])]:
        if not same(x, y):
            count += 1
            found.append({"rule": "15", "where": "header", "index": name, "member": None})
    sizes = {where: max(len(mine), len(theirs)) for where, mine, theirs in parts}
    stop = first_stop(found, {"15": count})
    return {"totals": {"rows": sizes["rows"], "cells": {name: sizes[name] for name in names},
                       "t16": sizes["t16"], "sentences": sizes["sentences"]},
            "violations": {"15": count}, "differences": found[:REPORTED],
            "equal": stop is None}, stop


# ── the pass ────────────────────────────────────────────────────────────────────────────────

def git(*arguments: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *arguments], check=True,
                          capture_output=True, text=True).stdout


def blobs_at(commit: str, paths: Sequence[str]) -> Dict[str, str]:
    """The blob of each path in a commit. Empty for a commit that is not there."""
    try:
        lines = git("ls-tree", commit, "--", *paths).splitlines()
    except subprocess.CalledProcessError:
        return {}
    return {line.split("\t")[1]: line.split()[2] for line in lines}


class Work(NamedTuple):
    """A pass that may start. `held`: the bytes of every file it opened, each read once."""
    protocol: Json
    x: Json
    command: str
    commit: str
    limit_kib: int
    identity: Json
    held: Dict[str, bytes]


def start(arguments: Sequence[str]) -> Work:
    """The conditions of `pass_rules.starts_only_if`, in their order."""
    held: Dict[str, bytes] = {}

    def read(path: str) -> bytes:
        if path not in held:
            held[path] = (ROOT / path).read_bytes()
        return held[path]

    p = parsed(read(PROTOCOL))
    passes = {x["pass"]: x for x in p["passes"]}
    x = passes.get(arguments[0]) if len(arguments) == 1 else None
    if x is None or ROOT / x["program"] != Path(__file__).resolve():
        raise Refused("one pass of this program is to be named")
    logs, name = p["records"]["folder"], x["pass"]

    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    if not 0 <= limit <= p["resource_limits"]["address_space_kib"] * 1024:
        raise Refused("the address-space limit is not set, or above the registered one")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise Refused("the working tree is not clean")
    leaves = [*(logs + r for r in x["records"].values()), f"{logs}{name}.failure.json",
              f"{logs}{name}.differs.json", *([x["writes"]] if x["writes"] else [])]
    if any((ROOT / path).exists() for path in leaves):
        raise Refused("a record or the output of this pass exists")

    identity_path = passes["identity"]["writes"]
    identity = complete_identity(p, read(PROTOCOL), identity_path, read)
    for before in (passes[b] for b in x["after"] if b != "identity"):
        records = before["records"]
        names = [logs + records["run"], logs + records["resources"],
                 *([before["writes"]] if before["writes"] else [])]
        try:
            files = [told(path, read(path)) for path in sorted(names)]
            record = parsed(read(logs + records["completion"]))
        except (OSError, ValueError):
            raise Refused(f"the pass {before['pass']} is not complete") from None
        if not (fits(record, {"pass": before["pass"], "files": [dict]}) and same(
                sorted(record["files"], key=lambda f: str(f.get("path"))), files)):
            raise Refused(f"the pass {before['pass']} is not complete")
    try:
        for path in (x["program"], *x["reads"]):
            read(path)
    except OSError:
        raise Refused("a file that this pass reads is absent") from None
    commit = git("rev-parse", "HEAD").strip()
    if blobs_at(commit, sorted(held)) != {path: blob(data) for path, data in held.items()}:
        raise Refused("the working tree is not clean: a file that this pass reads is not committed")
    return Work(p, x, x["command"], commit, limit // 1024, identity, held)


def complete_identity(p: Json, protocol: bytes, path: str, read: Callable[[str], bytes]
                      ) -> Json:
    """identity.json, present and of the registered form, made from this protocol."""
    try:
        identity = result_of(read(path))
    except OSError:
        identity = None
    registered = [{k: v for k, v in f.items() if k in INPUT and v is not None}
                  for f in p["inputs"]["files"]]
    if (not fits(identity, identity_form(p, path))
            or identity["header"]["protocol_sha256"] != sha256(protocol)
            or not same(identity["header"]["inputs"], identity["body"]["files"])
            or len(identity["body"]["files"]) != len(registered)
            or not all(same({k: f[k] for k in r}, r)
                       for f, r in zip(identity["body"]["files"], registered))):
        raise Refused("the pass identity is not complete")
    return dict(identity)


def report(work: Work) -> Tuple[bytes, Optional[Stop]]:
    """The bytes of the report of this pass, and the stop it holds. A file without the registered
    form, or made under other control records, stops the pass without a report."""
    p, x = work.protocol, work.x
    structural = x["step"] == "S5"
    paths = x["reads"][:2]
    files = [result_of(work.held[path]) for path in paths]
    form = structure_form if structural else result_form
    bad: List[str] = [name for name, path, file in zip(BOTH, paths, files)
                      if not fits(file, form(p, name, path))]
    if not bad and structural:
        bad = [f"{name} {i}" for name, file in zip(BOTH, files)
               for i, row in enumerate(file["body"]["rows"]) if not structure_row(row)]
    if bad:
        raise Stop("form", len(bad), bad)
    control = [sha256(work.held[PROTOCOL]), work.identity["body"]["files"]]
    other = [name for name, file in zip(BOTH, files) if not same(
        [file["header"]["protocol_sha256"], file["header"]["inputs"]], control)]
    if structural:
        if other:
            raise Stop("identity", len(other), other)
        body, stop = structures(files, p)
    else:
        body, stop = results(files, p)
        if stop is None and other:           # a header that differs from the other is rule 15
            raise Stop("identity", len(other), other)
        if stop is None and not whole_result(p, files[0]["body"]):
            raise Stop("form", len(BOTH), BOTH)
    made = x["writes"] or x["regenerates"]
    header = {"schema_version": p["results"]["schema_versions"][Path(made).name],
              "protocol_sha256": control[0], "inputs": control[1],
              "commit": work.commit if x["writes"] else first_commit(work),
              "tools": {"python": platform.python_version()}}
    compared = [{"path": path, "sha256": sha256(work.held[path])} for path in paths]
    return written({"header": header, "body": {"compared": compared, **body}}), stop


def first_commit(work: Work) -> str:
    """The commit in the header of the committed report, where this program and the control records
    have the blobs they have now."""
    p, path = work.protocol, work.x["regenerates"]
    committed = result_of(work.held[path])
    if not fits(committed, {"header": header_form(p, path), "body": dict}):
        raise Stop("form", 1, [Path(path).name])
    commit: str = committed["header"]["commit"]
    mine = {f: blob(work.held[f])
            for f in (work.x["program"], *p["pass_rules"]["control_records"])}
    then = blobs_at(commit, sorted(mine))
    other = [Path(f).name for f in mine if then.get(f) != mine[f]]
    if other:
        raise Stop("identity", len(other), other)
    return commit


def run(work: Work) -> int:
    """The pass, with its records: the run record at the start and at the end, and the completion
    record last, on exit code 0 alone."""
    p, x = work.protocol, work.x
    began, used = time.monotonic(), processor()
    logs = ROOT / p["records"]["folder"]
    logs.mkdir(parents=True, exist_ok=True)
    records = {kind: logs / name for kind, name in x["records"].items()}
    log: Json = {"pass": x["pass"], "command": work.command, "commit": work.commit,
                 "inputs": [told(path, work.held[path]) for path in x["reads"]],
                 "start": now(), "end": None, "exit_code": None, "regenerated": None}
    records["run"].write_bytes(written(log))
    failure: Optional[Json] = None
    try:
        data, stop = report(work)
        if x["writes"]:
            with (ROOT / x["writes"]).open("xb") as file:
                file.write(data)
        else:
            equal = data == work.held[x["regenerates"]]
            log["regenerated"] = {**told(x["regenerates"], data), "equal": equal}
            if not equal:
                (logs / f"{x['pass']}.differs.json").write_bytes(data)
                stop = stop or Stop("regeneration", 1, [Path(x["regenerates"]).name])
        if stop is not None:
            raise stop
    except Stop as stopped:
        failure = {"rule": stopped.rule, "count": stopped.count, "places": stopped.places}
    except BaseException as error:           # its text can quote a value
        failure = {"error": type(error).__name__, "count": 1, "places": [line_of(error)]}
    code = 0 if failure is None else 1
    records["resources"].write_bytes(written({
        "pass": x["pass"], "wall_seconds": round(time.monotonic() - began, 3),
        "processor_seconds": round(processor() - used, 3),
        "peak_resident_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "address_space_limit_kib": work.limit_kib}))
    log.update(end=now(), exit_code=code)
    records["run"].write_bytes(written(log))
    if failure is not None:
        (logs / f"{x['pass']}.failure.json").write_bytes(written({"pass": x["pass"], **failure}))
        return code
    left = [records["run"], records["resources"], *([ROOT / x["writes"]] if x["writes"] else [])]
    files = sorted((told(path.relative_to(ROOT).as_posix(), path.read_bytes()) for path in left),
                   key=lambda f: str(f["path"]))
    records["completion"].write_bytes(written({"pass": x["pass"], "files": files}))
    return code


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def processor() -> float:
    some = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(u.ru_utime + u.ru_stime for u in some)


def line_of(error: BaseException) -> str:
    here = line_of.__code__.co_filename
    lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename == here]
    return f"line {lines[-1] if lines else 0}"


def main(arguments: Sequence[str]) -> int:
    try:
        work = start(arguments)
    except Refused as condition:
        print(f"not started: {condition}")
        return 2
    except Exception as error:
        print(f"not started: the conditions cannot be checked ({type(error).__name__})")
        return 2
    try:
        code = run(work)
    except Exception as error:
        print(f"{work.x['pass']}: the records cannot be written ({type(error).__name__})")
        return 1
    print(f"{work.x['pass']}: exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
