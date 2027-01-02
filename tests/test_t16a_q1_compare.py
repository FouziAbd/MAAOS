"""The comparison of T16A-Q1, its constructed inputs and the two programs end to end (ADR T16A-Q1,
decisions 5 to 7 and 9; `offline_cases` of `protocol.json`). Every file is constructed, in git
repositories made for it outside this one. No stored result is opened.

- The generator writes the three inputs from a known history for each key, and knows what each
  program must return. What the protocol does not let a program ask holds a marker. It is checked
  alone, by rules 1 to 14 as written here by hand, and each corruption breaks the rule it names.
- `TheTwoPrograms` runs the three programs by their registered commands. It is skipped only where
  one of them is absent.

    python -B tests/test_t16a_q1_compare.py rehearse

makes `logs/rehearsal.json` (`records.rehearsal`): every pass, in its order, in a repository of its
own. Exit code 0 when it is complete, else 1.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import gzip
import hashlib
import io
import json
import os
import platform
import random
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from tests import t16a_q1_compare as Q  # noqa: E402

Json = Dict[str, Any]
Key = Tuple[int, str]

P: Json = json.loads((ROOT / Q.PROTOCOL).read_bytes())
PASSES: Dict[str, Json] = {x["pass"]: x for x in P["passes"]}
PATHS: Dict[str, str] = {f["key"]: f["path"] for f in P["inputs"]["files"]}
PROGRAMS: Dict[str, str] = {k: P["programs"][k] for k in ("primary", "second", "comparison")}
LOGS: str = P["records"]["folder"]
RESULTS = str(Path(Q.PROTOCOL).parent)
STATUS: Json = {"never": "never recovered", "kept": "recovered and never lost",
                "returned": "recovered after a return", "lost": "lost and not returned"}
NONE, MARKER = "n/a", "MARKER-not-to-be-asked"
ALL_PRESENT = all((ROOT / path).exists() for path in PROGRAMS.values())

#: The time after which a pass is killed, which bounds each corruption. C1 to C12 have at most three
#: turns (identity, the two structure passes at once, and for C7 to C9 the comparison), C13 to C20
#: and C21 one (two passes at once), C22 one (the comparison).
PASS_SECONDS = 60


# ── known histories ─────────────────────────────────────────────────────────────────────────

class History(NamedTuple):
    """A unit under an arm, from its cell. A mark for each look: `+` and `-` change the document,
    and it is then in the family or not; `.` succeeds without a change; `f` failed; `F` failed and
    had decided a change. `steps`: the steps of each change. `back`: the changes that return to the
    document before the last one."""
    cell: str
    marks: str
    ends: Tuple[int, ...] = tuple(P["looks"]["scheduled_ends"])
    steps: Tuple[int, ...] = (1,) * 12
    back: Tuple[int, ...] = ()

    @property
    def sequences(self) -> List[int]:
        """The sequence in force after each look."""
        return [1 + sum(m not in "fF" for m in self.marks[:j + 1]) for j in range(len(self.marks))]

    @property
    def n(self) -> int:
        return self.sequences[-1]

    @property
    def changes(self) -> List[List[int]]:
        return [[s, j, self.ends[j]] for j, (s, m) in enumerate(zip(self.sequences, self.marks))
                if m in "+-"]

    @property
    def flags(self) -> List[bool]:
        return [(["-"] + [m for m in self.marks[:j + 1] if m in "+-"])[-1] == "+"
                for j in range(len(self.marks))]

    @property
    def first(self) -> Any:
        return next((e for e, x in zip(self.ends, self.flags) if x), NONE)

    def turns(self, to: bool) -> List[int]:
        """The ends of the looks at which the flag becomes `to`."""
        return [e for e, x, y in zip(self.ends, [False, *self.flags], self.flags)
                if x is not to and y is to]

    @property
    def status(self) -> str:
        return str(STATUS["never" if not any(self.flags) else "kept" if not self.turns(False)
                          else "returned" if self.flags[-1] else "lost"])


OFF = (10, 20, 30, 40, 80, 120, 160, 320, 480, 640)
#: The kinds of `offline_cases.histories` by hand: the history, then its n, its changes, its first
#: recovery and its returns, written out. H10 is the z of H1. H11 is a row outside Q, in `extra`.
BY_HAND: List[Tuple[str, History, int, List[List[int]], Any, List[int]]] = [
    ("H1", History("z", "......."), 8, [], NONE, []),
    ("H1", History("a", "+......"), 8, [[2, 0, 10]], 10, []),
    ("H1", History("l", "+-....."), 8, [[2, 0, 10], [3, 1, 20]], 10, []),
    ("H1", History("g", "-+....."), 8, [[2, 0, 10], [3, 1, 20]], 20, []),
    ("H1", History("b", "-......"), 8, [[2, 0, 10]], NONE, []),
    ("H2", History("l", "+-+.-.."), 8, [[2, 0, 10], [3, 1, 20], [4, 2, 40], [6, 4, 160]], 10,
     [40]),
    ("H2", History("b", "-.+-+.-"), 8,
     [[2, 0, 10], [4, 2, 40], [5, 3, 80], [6, 4, 160], [8, 6, 640]], 40, [160]),
    ("H2", History("a", "+-.+..."), 8, [[2, 0, 10], [3, 1, 20], [5, 3, 80]], 10, [80]),
    ("H3", History("a", "f+....."), 7, [[2, 1, 20]], 20, []),
    ("H4", History("g", ".f.-f+."), 6, [[4, 3, 80], [5, 5, 320]], 320, []),
    ("H5", History("b", "-F....F"), 6, [[2, 0, 10]], NONE, []),
    ("H5", History("g", "F-.F+.."), 6, [[2, 1, 20], [4, 4, 160]], 160, []),
    ("H6", History("l", ".f+..-....", OFF), 10, [[3, 2, 30], [6, 5, 120]], 30, []),
    ("H7", History("a", "...+..."), 8, [[5, 3, 80]], 80, []),
    ("H8", History("g", "-..+...", steps=(3, 2)), 8, [[2, 0, 10], [5, 3, 80]], 80, []),
    ("H8", History("a", "+.+..+.", steps=(1, 4, 2), back=(2,)), 8,
     [[2, 0, 10], [4, 2, 40], [7, 5, 320]], 10, []),
    ("H9", History("a", "..f...+"), 7, [[7, 6, 640]], 640, []),
    ("H9", History("b", "......-"), 8, [[8, 6, 640]], NONE, []),
    ("H10", History("z", "fFffffF"), 1, [], NONE, []),
]


def drawn(rng: random.Random, cell: str, lossless: bool) -> History:
    """A history of the cell. `lossless`: no flag turns from true to false."""
    ends = tuple(e for e in P["looks"]["grid"]
                 if e in P["looks"]["scheduled_ends"] or rng.random() < .2)
    marks = [rng.choice("......fF") for _ in ends]
    if cell == "z":
        return History(cell, "".join(marks), ends)
    first, last = cell in "al", cell in "ag"
    total = rng.choice((1, 1, 2, 3, 4) if first == last else (2, 2, 3, 4))
    at = sorted(rng.sample(range(len(ends)), total))
    inner = [rng.random() < .5 for _ in at[2:]]
    if lossless:
        inner = [first and last] * len(inner) if first == last else sorted(inner)
    flags = [False, first] if total == 1 else [False, first, *inner, last]   # of each document
    for j, flag in zip(at, flags[1:]):
        marks[j] = "+" if flag else "-"
    return History(cell, "".join(marks), ends, tuple(rng.choice((1, 1, 1, 2, 3)) for _ in at),
                   tuple(k for k in range(1, total)
                         if flags[k + 1] is flags[k - 1] and rng.random() < .2))


class Known(NamedTuple):
    """The constructed population: the start of each unit, and the history of each key."""
    p: Json
    starts: Dict[int, str]
    histories: Dict[Key, History]

    @property
    def keys(self) -> List[Key]:
        return [(unit, arm) for arm in self.p["population"]["arms"] for unit in sorted(self.starts)]

    def first(self, holds: Callable[[History], Any]) -> Key:
        """The first key in canonical order whose history is so."""
        return next(key for key in self.keys if holds(self.histories[key]))


def generated(p: Json = P) -> Known:
    """Each unit of an arm gets a cell, and from it a history: those by hand first, then drawn ones.
    The last arm has no loss, so that some of its tables are of an empty population."""
    people = p["population"]
    rng = random.Random(p["offline_cases"]["generated"]["seed"])
    units = rng.sample(range(3 * people["units_per_arm"]), people["units_per_arm"])
    names = [f"start {k}/{chr(65 + k % 26)}" for k in range(people["starts"])]
    drawn_starts = names + [names[min(rng.randrange(len(names)), rng.randrange(len(names)))]
                            for _ in units[len(names):]]
    histories: Dict[Key, History] = {}
    for arm in people["arms"]:
        lossless = arm == people["arms"][-1]
        some = [h for _, h, *_ in BY_HAND if not (lossless and h.turns(False))]
        cells = "zagb" if lossless else "zalgb"
        some += [drawn(rng, cells[k % len(cells)], lossless) for k in range(len(units) - len(some))]
        for unit, history in zip(rng.sample(units, len(units)), some, strict=True):
            histories[unit, arm] = history
    return Known(p, dict(zip(units, drawn_starts, strict=True)), histories)


def smaller(units: int = 30, starts: int = 4) -> Json:
    """The protocol with another population, for the cases of a single rule."""
    people = {**P["population"], "units_per_arm": units, "starts": starts,
              "unit_arms": units * len(P["population"]["arms"])}
    return {**P, "population": people}


# ── what the programs must return ───────────────────────────────────────────────────────────

def expected_structure(known: Known) -> List[Json]:
    return [{"unit": unit, "arm": arm, "n": known.histories[unit, arm].n,
             "changes": known.histories[unit, arm].changes} for unit, arm in known.keys]


def expected_rows(known: Known) -> List[Json]:
    made = []
    for unit, arm in known.keys:
        h = known.histories[unit, arm]
        sequence, position, end = h.changes[0] if h.changes else (None, None, None)
        made.append({"unit": unit, "arm": arm, "start": known.starts[unit], "n": h.n,
                     "sequence": sequence, "position": position, "end": end, "cell": h.cell,
                     "in_x": h.cell in "gb" and any(h.flags),
                     "first_change_is_last_look": position == len(h.marks) - 1})
    return made


def published(known: Known) -> Dict[str, List[int]]:
    """The counts of rule 12, one an arm, from the histories."""
    holds: Dict[str, Callable[[History], Any]] = {
        "first recovery at 10 episodes": lambda h: h.first == 10,
        "ever recovered": lambda h: any(h.flags),
        "units with a first loss": lambda h: h.turns(False),
        "recovered at the horizon": lambda h: h.flags[-1],
        **{s: lambda h, s=s: h.status == s for s in STATUS.values()}}
    return {name: [sum(bool(f(known.histories[unit, arm])) for unit in known.starts)
                   for arm in known.p["population"]["arms"]] for name, f in holds.items()}


def over_of(arm: str, risk: bool = False) -> str:
    return f"the {'at-risk ' if risk else ''}units of {arm}, constructed"


def t16_cells(known: Known) -> List[Json]:
    """T1.6 of the D1 file for the four arms: for each row a cell over the units, and one over the
    units in the family before the last look."""
    made: List[Json] = []
    for arm in known.p["population"]["arms"]:
        mine = [known.histories[unit, arm] for unit in known.starts]
        rows: Dict[str, Callable[[History], bool]] = {
            s: lambda h, s=s: h.status == s for s in STATUS.values()}
        losses = sorted({len(h.turns(False)) for h in mine})
        returns = sorted({len(h.turns(True)[1:]) for h in mine})
        rows |= {f"losses: {n}": lambda h, n=n: len(h.turns(False)) == n for n in losses}
        rows |= {f"returns: {n}": lambda h, n=n: len(h.turns(True)[1:]) == n for n in returns}
        for row, holds in rows.items():
            for risk in (False, True):
                some = [h for h in mine if not risk or any(h.flags[:-1])]
                made.append({"arm": arm, "row": row, "column": "units", "over": over_of(arm, risk),
                             "value": sum(map(holds, some)), "denominator": len(some)})
    return made


def expected_result(known: Known) -> Json:
    """The body of a result less `program`."""
    p, rows, tables = known.p, expected_rows(known), known.p["results"]["tables"]
    people, counts = p["population"], published(known)
    made: Dict[str, List[Json]] = {name: [] for name in ("TQ1", "TQ2", "TQ3", "TQ4", "TQ5")}
    sentences, t16 = [], []

    def put(table: str, row: Json, values: Sequence[Tuple[int, int]]) -> None:
        made[table] += [{"row": dict(row), "column": column, "value": value, "denominator": of,
                         "population": "not empty" if of else "empty"}
                        for (column, _), (value, of) in zip(tables[table]["columns"], values,
                                                            strict=True)]

    for k, arm in enumerate(people["arms"]):
        mine = [r for r in rows if r["arm"] == arm]
        hs = [known.histories[unit, arm] for unit in known.starts]
        size = len(mine)
        cells = Counter(r["cell"] for r in mine)
        z, a, lost, g, b = (cells[c] for c in "zalgb")
        x = {c: sum(r["in_x"] and r["cell"] == c for r in mine) for c in "gb"}
        last = {c: sum(r["first_change_is_last_look"] and r["cell"] == c for r in mine)
                for c in "ab"}
        put("TQ1", {"arm": arm}, [
            *((v, size) for v in (z, a, lost, g, b, a + lost, a + g, g - lost)),
            (x["g"] + x["b"], g + b), (x["b"], b), (last["a"], a), (last["b"], b)])
        for end in p["looks"]["grid"]:
            here = Counter(r["cell"] for r in mine if r["end"] == end)
            put("TQ2", {"arm": arm, "end": end}, [
                (here.total(), size - z), (here["a"] + here["l"], here.total()),
                (here["g"] + here["b"], here.total())])
        for start in sorted(set(known.starts.values())):
            here = Counter(r["cell"] for r in mine if r["start"] == start)
            put("TQ3", {"arm": arm, "start": start},
                [(here.total(), size), *((here[c], here.total()) for c in "zalgb")])
        gone = [h for h in hs if h.status == STATUS["lost"]]
        with_return = sum(len(h.turns(True)) > 1 for h in gone)
        put("TQ4", {"arm": arm}, [(with_return, len(gone)), (len(gone) - with_return, len(gone))])
        ever, horizon = counts["ever recovered"][k], counts["recovered at the horizon"][k]
        inside = {"z + a + l + g + b": (size, size), "a + g": (a + g, horizon),
                  "a + l + x": (a + lost + x["g"] + x["b"], ever),
                  "g - l": (g - lost, x["g"] + x["b"] - (ever - horizon)),
                  "sum of the rows returns: n": (size, size),
                  "units lost at the horizon with a return": (with_return, with_return)}
        for rule, check, _, kind in tables["TQ5"]["checks"]:
            value = counts[check][k] if kind == "published" else inside.get(check, (0, 0))[0]
            made["TQ5"].append({
                "row": {"arm": arm, "rule": rule, "check": check}, "computed": value,
                "reference": value, "kind": kind, "equal": True,
                "place": p["published_counts"]["place"] if kind == "published" else None})
        returns = Counter(len(h.turns(True)[1:]) for h in hs)
        t16 += [{"arm": arm, "row": row, "over": over_of(arm), "value": value, "denominator": size}
                for row, value in [(STATUS["returned"], counts[STATUS["returned"]][k]),
                                   *((f"returns: {n}", returns[n]) for n in sorted(returns))]]
        text: str = p["results"]["sentence"]
        for name, shown in (("arm", arm), ("a + l", a + lost), ("a + g", a + g), ("l", lost),
                            ("g", g), ("z", z)):
            text = text.replace("{" + name + "}", str(shown))
        sentences.append(text)
    return {"input_note": p["results"]["privileged_input"], "rows": rows, "tables": made,
            "t16": t16, "sentences": sentences}


# ── the three inputs ────────────────────────────────────────────────────────────────────────

def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def compact(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


class Inputs:
    """The three inputs of a population, as they can still be corrupted. A line of a T15 file is
    found by its key; the lines stand in a drawn order."""

    def __init__(self, known: Known) -> None:
        rng = random.Random(1)
        self.p, self.d1, self.counts = known.p, d1_of(known), published(known)
        self.header_sha: Optional[str] = None
        self.lines: Dict[str, Dict[Any, bytes]] = {}
        for file, rows in (("deployments", deployment_rows(known)),
                           ("unit_arms", unit_arm_rows(known))):
            some = [(key, compact(row)) for key, row in rows]
            rng.shuffle(some)
            self.lines[file] = dict(some)

    def copied(self) -> Inputs:
        other = copy.copy(self)
        other.d1 = json.loads(json.dumps(self.d1))
        other.counts = {name: list(x) for name, x in self.counts.items()}
        other.lines = {file: dict(x) for file, x in self.lines.items()}
        return other

    def edit(self, file: str, key: Any, change: Callable[[Json], Any]) -> None:
        row = json.loads(self.lines[file][key])
        change(row)
        self.lines[file][key] = compact(row)

    def row(self, key: Key) -> Json:
        """The row of a key of Q in the D1 file."""
        return next(r for r in self.d1["body"]["rows"]["unit-arm"]
                    if (r["unit"], r["arm"]) == key)

    def files(self) -> Dict[str, bytes]:
        made = {PATHS[file]: gzip.compress(b"".join(lines.values()), 1, mtime=0)
                for file, lines in self.lines.items()}
        for entry in self.d1["header"]["inputs"]:
            if entry["path"] == PATHS["unit_arms"]:
                entry["sha256"] = self.header_sha or Q.sha256(made[PATHS["unit_arms"]])
        return {PATHS["d1"]: compact(self.d1), **made}


def d1_of(known: Known) -> Json:
    people = known.p["population"]
    rows: List[Json] = []
    for k, unit in enumerate(known.starts):
        rows += [{"unit": unit, "arm": arm, "start": known.starts[unit],
                  "stratum": people["stratum"], "look_ends": list(h.ends),
                  "recovered_at_look": h.flags, "i": h.first, "returns": h.turns(True)[1:],
                  "status_at_the_horizon": h.status, "k": MARKER, "losses": MARKER,
                  "at_risk": MARKER, "stream": MARKER}
                 for arm in people["arms"] for h in [known.histories[unit, arm]]]
        others = {"unit": MARKER, "start": MARKER, "look_ends": MARKER, "recovered_at_look": MARKER}
        rows.append({"arm": "S1", "stratum": MARKER, **others})
        if k % 50 == 0:
            rows.append({"arm": people["arms"][k % 4], "stratum": "M", **others})
    return {"header": {"schema_version": "constructed-d1-1", "protocol_sha256": sha("protocol"),
                       "commit": sha("commit")[:40], "tools": {"python": platform.python_version()},
                       "inputs": [{"path": f"docs/thesis/results/t15/final/{name}",
                                   "sha256": sha(name)} for name in
                                  ("metrics.jsonl", "unit_arms.jsonl.gz", "results.json")]},
            "body": {"rows": {"unit-arm": rows, "arm": MARKER}, "coverage": MARKER,
                     "checks": MARKER, "tables": {"T1.1": MARKER, "T1.7": MARKER, "T1.6": [
                         *({"arm": "S1", "row": MARKER, "column": MARKER, "over": MARKER,
                            "value": MARKER, "denominator": MARKER} for _ in range(3)),
                         *t16_cells(known)]}}}


def extra(known: Known) -> List[Key]:
    """Keys outside Q: of another stratum under the four arms, and of Q under other arms."""
    arms, n = known.p["population"]["arms"], known.p["population"]["units_per_arm"]
    return [*((3 * n + k, arms[k % 4]) for k in range(20)),
            *((unit, arm) for unit in sorted(known.starts)[:20] for arm in ("S1", "START"))]


def deployment_rows(known: Known) -> Iterator[Tuple[Any, Json]]:
    """((unit, arm, sequence), row) for every deployment."""
    for unit, arm in known.keys:
        h = known.histories[unit, arm]
        texts = [f"{unit} {arm} 0"]
        bodies: List[List[Any]] = [[]]
        documents = [sha(texts[0])]
        changed = 0
        for j, mark in enumerate(h.marks):
            if mark in "fF":
                continue
            events: List[Any] = []
            if mark in "+-":
                texts.append(texts[-2] if changed in h.back else f"{unit} {arm} {j + 1}")
                events = [{"kind": kind, "look": j, "operations": MARKER, "status": MARKER}
                          for _ in range(h.steps[changed]) for kind in ("change", "status")]
                changed += 1
            bodies.append([*events, sha(f"look {unit} {arm} {j}")])
            documents.append(sha(texts[-1]))
        for k, (some, document) in enumerate(zip(bodies, documents)):
            yield (unit, arm, k + 1), {
                "unit": unit, "arm": arm, "receipt": {"sequence": k + 1, "head": MARKER},
                "record": {"document": document, "values": MARKER, "lineage": MARKER},
                "bodies": some}
    for unit, arm in extra(known):
        for k in range(2):
            yield (unit, arm, k + 1), {"unit": unit, "arm": arm, "receipt": MARKER,
                                       "record": MARKER, "bodies": MARKER}


def unit_arm_rows(known: Known) -> Iterator[Tuple[Key, Json]]:
    for unit, arm in known.keys:
        h = known.histories[unit, arm]
        yield (unit, arm), {
            "unit": unit, "arm": arm, "evidence": MARKER, "episodes": MARKER, "looks": [
                {"end": e, "failed": "the solver" if m in "fF" else None, "sequence": s,
                 "status": MARKER, "stage": MARKER, "decided": MARKER}
                for e, m, s in zip(h.ends, h.marks, h.sequences)]}
    for key in extra(known):
        yield key, {"unit": key[0], "arm": key[1], "looks": MARKER}


# ── the corruptions ─────────────────────────────────────────────────────────────────────────

def one_change(h: History) -> bool:
    return len(h.changes) == 1 and h.changes[0][1] < len(h.marks) - 1


def set_to(*path: Any, to: Any) -> Callable[[Json], None]:
    """An edit: the value at the path becomes `to`, or `to` of it."""
    def change(row: Any) -> None:
        for part in path[:-1]:
            row = row[part]
        row[path[-1]] = to(row[path[-1]]) if callable(to) else to
    return change


def look_to(to: Callable[[int], int]) -> Callable[[Json], None]:
    def change(row: Json) -> None:
        for body in row["bodies"][:-1]:
            body["look"] = to(body["look"])
    return change


def c1(x: Inputs, known: Known) -> None:
    x.d1["body"]["rows"]["unit-arm"].remove(x.row(known.keys[3]))


def c2(x: Inputs, known: Known) -> None:
    row = x.row(known.first(lambda h: 30 in h.ends))
    row["look_ends"] = [35 if e == 30 else e for e in row["look_ends"]]


def c3(x: Inputs, known: Known) -> None:
    del x.lines["deployments"][(*known.first(lambda h: h.n > 4), 3)]


def c4(x: Inputs, known: Known) -> None:
    x.edit("deployments", (*known.first(lambda h: h.n > 4), 3), set_to("receipt", "sequence", to=2))


def c5(x: Inputs, known: Known) -> None:
    key = known.first(lambda h: h.changes)
    x.edit("deployments", (*key, known.histories[key].changes[0][0]),
           set_to("bodies", 0, "kind", to="withdrawal"))


def c6(x: Inputs, known: Known) -> None:
    key = known.first(one_change)
    h = known.histories[key]
    x.edit("deployments", (*key, h.changes[0][0]), look_to(lambda _: len(h.marks)))


def c7(x: Inputs, known: Known) -> None:
    key = known.first(one_change)
    x.edit("deployments", (*key, known.histories[key].changes[0][0]), look_to(lambda j: j + 1))


def c8(x: Inputs, known: Known) -> None:
    key = known.first(lambda h: "." in h.marks)
    h = known.histories[key]
    x.edit("deployments", (*key, h.sequences[h.marks.index(".")]),
           set_to("record", "document", to=sha("another")))


def c9(x: Inputs, known: Known) -> None:
    key = known.first(lambda h: h.changes)
    x.edit("deployments", (*key, known.histories[key].changes[0][0]),
           set_to("bodies", to=lambda bodies: bodies[-1:]))


def c10(x: Inputs, known: Known) -> None:
    key = known.first(lambda h: "f" in h.marks[1:])
    x.edit("unit_arms", key, set_to("looks", known.histories[key].marks.index("f", 1), "sequence",
                                    to=lambda s: s + 1))


def c11(x: Inputs, known: Known) -> None:
    x.edit("unit_arms", known.keys[5], set_to("looks", 1, "end", to=lambda e: e + 1))


def c12(x: Inputs, _: Known) -> None:
    x.header_sha = sha("another")


def c13(x: Inputs, known: Known) -> None:
    row = x.row(known.first(lambda h: h.changes and h.changes[0][1] > 0))
    row["recovered_at_look"][0] = True


def c14(x: Inputs, known: Known) -> None:
    def after(h: History) -> int:
        start = h.changes[0][1] if h.changes else len(h.marks)
        return next((j for j, m in enumerate(h.marks) if j > start and m == "."), 0)
    key = known.first(after)
    flags, j = x.row(key)["recovered_at_look"], after(known.histories[key])
    flags[j] = not flags[j]


def c15(x: Inputs, known: Known) -> None:
    x.row(known.first(lambda h: h.first == 10))["i"] = 20


def c16(x: Inputs, known: Known) -> None:
    x.row(known.first(lambda h: not h.turns(True)[1:]))["returns"] = [640]


def c17(x: Inputs, known: Known) -> None:
    x.row(known.first(lambda h: h.status == STATUS["kept"]))["status_at_the_horizon"] = (
        STATUS["lost"])


def c18(x: Inputs, _: Known) -> None:
    x.counts["ever recovered"][0] += 1


def units_cell(x: Inputs, row: str) -> Json:
    """The cell over the units of the first arm."""
    people = x.p["population"]
    return next(c for c in x.d1["body"]["tables"]["T1.6"] if c["arm"] == people["arms"][0]
                and c["row"] == row and c["denominator"] == people["units_per_arm"])


def c19(x: Inputs, _: Known) -> None:
    x.d1["body"]["tables"]["T1.6"].remove(units_cell(x, "returns: 1"))


def c20(x: Inputs, _: Known) -> None:
    units_cell(x, "returns: 1")["value"] += 1


#: C21 and C22 are made after a pass, in `TheTwoPrograms`.
CORRUPT: Dict[str, Callable[[Inputs, Known], None]] = {
    f"C{k}": f for k, f in enumerate((c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14,
                                      c15, c16, c17, c18, c19, c20), 1)}
REFUSED: Dict[str, Dict[str, str]] = {
    name: where for name, _, where in P["offline_cases"]["generated"]["corruptions"]}


# ── repositories ────────────────────────────────────────────────────────────────────────────

ENVIRONMENT = {
    **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    **{f"GIT_{who}_{what}": value for who in ("AUTHOR", "COMMITTER")
       for what, value in (("NAME", "t"), ("EMAIL", "t"), ("DATE", "2027-01-02T00:00:00Z"))}}


def limited(kib: Optional[int]) -> Callable[[], None]:
    """`ulimit -v`, for a child, as far as the hard limit here lets it. None: no limit."""
    def limit() -> None:
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        size = hard if kib is None else (
            kib * 1024 if hard == resource.RLIM_INFINITY else min(kib * 1024, hard))
        resource.setrlimit(resource.RLIMIT_AS, (size, hard))
    return limit


class Repository:
    """A git repository made for a test."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "core.compression=0", "-c", "gc.auto=0", *arguments], cwd=self.folder,
            env=ENVIRONMENT, check=True, capture_output=True, text=True).stdout

    def put(self, files: Dict[str, bytes]) -> None:
        for path, data in files.items():
            (self.folder / path).parent.mkdir(parents=True, exist_ok=True)
            (self.folder / path).write_bytes(data)

    def commit(self) -> str:
        self.git("add", "-A", "-f", ".")
        self.git("commit", "-q", "--allow-empty", "--no-verify", "-m", "a pass")
        return self.git("rev-parse", "HEAD").strip()

    def copied(self, folder: Path) -> Repository:
        shutil.copytree(self.folder, folder)
        return Repository(folder)

    def read(self, path: str) -> Any:
        return json.loads((self.folder / path).read_bytes())

    def has(self, path: Optional[str]) -> bool:
        return path is not None and (self.folder / path).exists()

    def started(self, name: str, kib: Optional[int] = P["resource_limits"]["address_space_kib"]
                ) -> subprocess.Popen[str]:
        """The registered command of a pass, its `python` being this interpreter."""
        command = shlex.split(PASSES[name]["command"] if name in PASSES else
                              f"python -B {PROGRAMS['comparison']} {name}")
        return subprocess.Popen(
            [sys.executable, *command[1:]], cwd=self.folder, env=ENVIRONMENT, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=limited(kib))

    def run(self, name: str, **limit: Optional[int]) -> Tuple[int, str]:
        return ended(self.started(name, **limit))

    def failure(self, name: str) -> Json:
        made: Json = self.read(f"{LOGS}{name}.failure.json")
        return made

    def refit(self, name: str) -> None:
        """The completion record of a pass, made to fit the files that stand."""
        x = PASSES[name]
        paths = [LOGS + x["records"]["run"], LOGS + x["records"]["resources"],
                 *([x["writes"]] if x["writes"] else [])]
        self.put({LOGS + x["records"]["completion"]: Q.written({"pass": name, "files": [
            Q.told(path, (self.folder / path).read_bytes()) for path in sorted(paths)]})})


def ended(process: subprocess.Popen[str]) -> Tuple[int, str]:
    try:
        told, _ = process.communicate(timeout=PASS_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        told, _ = process.communicate()
    return process.returncode, told


def identities(files: Dict[str, bytes]) -> Dict[str, Json]:
    return {path: {"path": path, "blob": Q.blob(data), "size": len(data),
                   "sha256": Q.sha256(data)} for path, data in files.items()}


def protocol_of(p: Json, files: Dict[str, bytes], commit: str, counts: Json) -> bytes:
    """`records.rehearsal.constructed_protocol`."""
    known = identities(files)
    made = copy.deepcopy(p)
    made["inputs"]["pinned_commit"] = commit
    for f in made["inputs"]["files"]:
        f.update({k: v for k, v in known[f["path"]].items()
                  if k != "sha256" or f["sha256"] is not None})
    made["published_counts"]["counts"] = counts
    made["records"]["rehearsal"]["required"] = False
    return (json.dumps(made, indent=1) + "\n").encode()


def built(folder: Path, inputs: Inputs, root: Path = ROOT) -> Repository:
    """The constructed repository before the first pass: the inputs, committed, and then the
    protocol that pins them with the programs of `root` that are there."""
    folder.mkdir(parents=True)
    made = Repository(folder)
    made.git("init", "-q")
    files = inputs.files()
    made.put(files)
    commit = made.commit()
    made.put({Q.PROTOCOL: protocol_of(inputs.p, files, commit, inputs.counts),
              **{path: (root / path).read_bytes() for path in PROGRAMS.values()
                 if (root / path).exists()}})
    made.commit()
    return made


def in_order(made: Repository, before: Callable[[str], None] = lambda _: None
             ) -> Tuple[bool, List[Json]]:
    """Every pass once in its order, each committed before the next; then whether each left every
    named record and its output with exit code 0, and what each left. `before` is called with the
    name of a pass before it starts."""
    passes, complete = [], True
    for name, x in PASSES.items():
        before(name)
        code, _ = made.run(name)
        records = [r for r in x["records"].values() if made.has(LOGS + r)]
        complete = (complete and code == 0 and len(records) == len(x["records"])
                    and (x["writes"] is None or made.has(x["writes"])))
        passes.append({"pass": name, "exit_code": code, "records": records})
        made.commit()
    return complete, passes


def rehearse(root: Path, p: Json = P) -> int:
    """`records.rehearsal`, whose record alone is written in `root`."""
    with tempfile.TemporaryDirectory() as folder:
        complete, passes = in_order(
            built(Path(folder) / "repository", Inputs(generated(p)), root))
    programs = [{"path": path, "blob": Q.blob((root / path).read_bytes())
                 if (root / path).exists() else None} for path in PROGRAMS.values()]
    target = root / p["records"]["rehearsal"]["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Q.written({"complete": complete, "programs": programs, "passes": passes,
                                  "python": platform.python_version()}))
    print(f"rehearse: exit code {0 if complete else 1}")
    return 0 if complete else 1


# ── rules 1 to 14 by hand ───────────────────────────────────────────────────────────────────

Lists = Dict[Key, Tuple[int, List[List[int]]]]


def digest(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and set(value) <= set("0123456789abcdef")


def selected(p: Json, d1: Json) -> List[Json]:
    return [r for r in d1["body"]["rows"]["unit-arm"] if r["arm"] in p["population"]["arms"]
            and r["stratum"] == p["population"]["stratum"]]


def population_holds(p: Json, rows: Sequence[Json]) -> bool:
    people = p["population"]
    of = {arm: [r["unit"] for r in rows if r["arm"] == arm] for arm in people["arms"]}
    return (all(len(x) == len(set(x)) == people["units_per_arm"] for x in of.values())
            and len({frozenset(x) for x in of.values()}) == 1
            and len({(r["unit"], r["start"]) for r in rows}) == people["units_per_arm"]
            and len({r["start"] for r in rows}) == people["starts"])


def provenance_holds(d1: Json, unit_arms: bytes) -> bool:
    return [e["sha256"] for e in d1["header"]["inputs"] if e["path"] == PATHS["unit_arms"]] == [
        Q.sha256(unit_arms)]


def chains(rows: Sequence[Json], keys: Sequence[Key]) -> Optional[Dict[Key, List[Json]]]:
    """The deployments of each key by sequence, or None where rule 3 does not hold."""
    made: Dict[Key, List[Json]] = {key: [] for key in keys}
    for r in rows:
        if (r["unit"], r["arm"]) in made:
            made[r["unit"], r["arm"]].append(r)
    for chain in made.values():
        sequences = [r["receipt"]["sequence"] for r in chain]
        if (not chain or any(type(s) is not int for s in sequences)
                or sorted(sequences) != list(range(1, len(chain) + 1))):
            return None
        chain.sort(key=lambda r: int(r["receipt"]["sequence"]))
    return made


def by_events(p: Json, d1: Json, deployments: Sequence[Json]) -> Tuple[str, Lists]:
    """The first of rules 1 to 5 that does not hold, or "passes"; and the lists of changes."""
    rows, looks = selected(p, d1), p["looks"]
    if not population_holds(p, rows):
        return "1", {}
    for r in rows:
        ends, flags = r["look_ends"], r["recovered_at_look"]
        if (any(type(e) is not int for e in ends) or ends != sorted(set(ends)) or ends[-1] != 640
                or not set(looks["scheduled_ends"]) <= set(ends) <= set(looks["grid"])
                or len(flags) != len(ends) or any(type(x) is not bool for x in flags)):
            return "2", {}
    made = chains(deployments, [(r["unit"], r["arm"]) for r in rows])
    if made is None:
        return "3", {}
    for chain in made.values():
        for r in chain:
            kinds = [b["kind"] if isinstance(b, dict) else "text" for b in r["bodies"]]
            steps = len(kinds) // 2
            if kinds != ([] if r is chain[0] else ["change", "status"] * steps + ["text"]) or (
                    kinds and not digest(r["bodies"][-1])):
                return "4", {}
    lists: Lists = {}
    for r in rows:
        chain, ends = made[r["unit"], r["arm"]], r["look_ends"]
        changes: List[List[int]] = []
        for d in chain:
            at = {b["look"] for b in d["bodies"][:-1]}
            if at and (len(at) > 1 or not 0 <= min(at) < len(ends)
                       or changes and changes[-1][1] >= min(at)):
                return "5", {}
            changes += [[d["receipt"]["sequence"], j, ends[j]] for j in at]
        if len(chain) - 1 > len(ends):
            return "5", {}
        lists[r["unit"], r["arm"]] = (len(chain), changes)
    return "passes", lists


def by_documents(p: Json, d1: Json, deployments: Sequence[Json], unit_arms: Sequence[Json]
                 ) -> Tuple[str, Lists]:
    """The same of rules 6 and 7."""
    rows = selected(p, d1)
    made = chains(deployments, [(r["unit"], r["arm"]) for r in rows])
    if not population_holds(p, rows) or made is None or not all(
            digest(d["record"]["document"]) for chain in made.values() for d in chain):
        return "6", {}
    looks = Counter((r["unit"], r["arm"]) for r in unit_arms)
    of = {(r["unit"], r["arm"]): r["looks"] for r in unit_arms}
    lists: Lists = {}
    for r in rows:
        key = (r["unit"], r["arm"])
        running, place = 1, {}
        if looks[key] != 1 or [k["end"] for k in of[key]] != r["look_ends"]:
            return "7", {}
        for j, k in enumerate(of[key]):
            if k["failed"] is None:
                running += 1
                place[running] = [running, j, k["end"]]
            if k["sequence"] != running:
                return "7", {}
        if running != len(made[key]):
            return "7", {}
        documents = [d["record"]["document"] for d in made[key]]
        lists[key] = (running, [place[s] for s in range(2, running + 1)
                                if documents[s - 1] != documents[s - 2]])
    return "passes", lists


def by_flags(p: Json, d1: Json, lists: Lists) -> Tuple[str, Dict[Key, str]]:
    """The first of rules 9 to 14 that does not hold, or "passes"; and the cells."""
    rows, n, arms = selected(p, d1), p["population"]["units_per_arm"], p["population"]["arms"]
    firsts = {key: (x[0][1] if x else None) for key, (_, x) in lists.items()}
    if any(any(r["recovered_at_look"][:firsts[r["unit"], r["arm"]]]) for r in rows):
        return "9", {}
    for r in rows:
        before = [False, *r["recovered_at_look"]]
        turned = {j for j, x in enumerate(r["recovered_at_look"]) if x is not before[j]}
        if not turned <= {j for _, j, _ in lists[r["unit"], r["arm"]][1]}:
            return "10", {}
    cells: Dict[Key, str] = {}
    told: Dict[str, List[Tuple[str, Json, int]]] = {arm: [] for arm in arms}
    for r in rows:
        key, flags = (r["unit"], r["arm"]), r["recovered_at_look"]
        up = [e for e, x, y in zip(r["look_ends"], [False, *flags], flags) if y and not x]
        lost = any(x and not y for x, y in zip(flags, flags[1:]))
        status = ("never recovered" if not up else "recovered and never lost" if not lost else
                  "recovered after a return" if flags[-1] else "lost and not returned")
        if (r["i"], r["returns"], r["status_at_the_horizon"]) != (
                up[0] if up else "n/a", up[1:], status):
            return "11", {}
        j = firsts[key]
        cells[key] = "z" if j is None else {
            (True, True): "a", (True, False): "l", (False, True): "g", (False, False): "b"}[
                flags[j], flags[-1]]
        told[r["arm"]].append((cells[key], r, len(up)))
    for k, arm in enumerate(arms):
        mine = [r for _, r, _ in told[arm]]
        status_of = Counter(r["status_at_the_horizon"] for r in mine)
        never = status_of["never recovered"]
        counts = {**{s: status_of[s] for s in STATUS.values()}, "ever recovered": n - never,
                  "first recovery at 10 episodes": sum(r["i"] == 10 for r in mine),
                  "units with a first loss": n - never - status_of["recovered and never lost"],
                  "recovered at the horizon": sum(r["recovered_at_look"][-1] for r in mine)}
        if counts != {name: x[k] for name, x in p["published_counts"]["counts"].items()}:
            return "12", {}
        size = Counter(cell for cell, _, _ in told[arm])
        x = sum(cell in "gb" and up > 0 for cell, _, up in told[arm])
        ever, horizon = counts["ever recovered"], counts["recovered at the horizon"]
        if (size.total() != n or size["a"] + size["g"] != horizon
                or size["a"] + size["l"] + x != ever
                or size["g"] - size["l"] != x - (ever - horizon)
                or any(r["i"] == 10 and (firsts[r["unit"], arm] != 0 or cell not in "al")
                       for cell, r, _ in told[arm])):
            return "13", {}
        table = [c for c in d1["body"]["tables"]["T1.6"] if c["arm"] == arm]
        used = {c["row"]: c["value"] for c in table
                if c["column"] == "units" and c["denominator"] == n}
        whole = sum(c["denominator"] == n for c in table) == len(used)
        returns = {row: v for row, v in used.items() if row.startswith("returns: ")}
        if (not whole or used.keys() != {c["row"] for c in table} or sum(returns.values()) != n
                or sum(up > 1 and r["status_at_the_horizon"] == "lost and not returned"
                       for _, r, up in told[arm])
                != n - returns["returns: 0"] - used["recovered after a return"]):
            return "14", {}
    return "passes", cells


def by_hand(p: Json, inputs: Inputs) -> Tuple[Dict[str, str], Lists, Lists, Dict[Key, str]]:
    """What rules 1 to 14 say of the three files, by the pass that reads them: the rule broken or
    "passes"; then the two lists of changes and the cells."""
    files = inputs.files()
    d1 = json.loads(files[PATHS["d1"]])
    deployments, unit_arms = ([json.loads(line) for line in gzip.decompress(
        files[PATHS[key]]).splitlines()] for key in ("deployments", "unit_arms"))
    if not provenance_holds(d1, files[PATHS["unit_arms"]]):
        return {"structure_primary": "identity", "structure_audit": "identity"}, {}, {}, {}
    first, events = by_events(p, d1, deployments)
    second, documents = by_documents(p, d1, deployments, unit_arms)
    said = {"structure_primary": first, "structure_audit": second}
    if {first, second} != {"passes"}:
        return said, events, documents, {}
    said["structure_compare"] = "passes" if events == documents else "8b"
    if events != documents:
        return said, events, documents, {}
    p = {**p, "published_counts": {**p["published_counts"], "counts": inputs.counts}}
    outcome, cells = by_flags(p, d1, events)
    return {**said, "outcome_primary": outcome, "outcome_audit": outcome}, events, documents, cells


class TheGenerator(unittest.TestCase):
    """The constructed inputs alone: known by hand, by the rules, and broken as each corruption
    says."""
    known: Known
    small: Known
    inputs: Inputs

    @classmethod
    def setUpClass(cls) -> None:
        cls.known = generated()
        cls.inputs = Inputs(cls.known)
        cls.small = generated(smaller())

    def test_the_histories_by_hand(self) -> None:
        kinds = {name for name, *_ in BY_HAND} | {"H11"}
        self.assertEqual(kinds, set(P["offline_cases"]["histories"]))
        for name, h, n, changes, first, returns in BY_HAND:
            with self.subTest(name, marks=h.marks):
                self.assertEqual(len(h.marks), len(h.ends))
                self.assertEqual((h.n, h.changes, h.first, h.turns(True)[1:]),
                                 (n, changes, first, returns))
        used = list(self.known.histories.values())
        for _, h, *_ in BY_HAND:
            self.assertIn(h, used)

    def test_the_population_is_that_of_the_protocol(self) -> None:
        people = P["population"]
        self.assertEqual(len(self.known.keys), people["unit_arms"])
        per_start = Counter(self.known.starts.values())
        self.assertEqual(len(per_start), people["starts"])
        self.assertGreater(len(set(per_start.values())), 1)
        outside = [r for r in self.inputs.d1["body"]["rows"]["unit-arm"]
                   if r["arm"] not in people["arms"] or r["stratum"] != people["stratum"]]
        self.assertTrue(outside)
        for arm in people["arms"]:
            self.assertIn(arm, [a for unit, a in extra(self.known)
                                if unit not in self.known.starts])

    def test_it_obeys_every_rule_and_gives_the_known_lists_and_cells(self) -> None:
        said, events, documents, cells = by_hand(P, self.inputs)
        self.assertEqual(set(said.values()), {"passes"})
        self.assertEqual(len(said), 5)
        known = {(r["unit"], r["arm"]): (r["n"], r["changes"])
                 for r in expected_structure(self.known)}
        self.assertEqual(events, known)
        self.assertEqual(documents, known)
        self.assertEqual(cells, {key: h.cell for key, h in self.known.histories.items()})

    def test_the_same_seed_gives_the_same_bytes(self) -> None:
        self.assertEqual(Inputs(generated()).files(), self.inputs.files())

    def test_each_corruption_breaks_the_rule_it_names(self) -> None:
        self.assertEqual(set(REFUSED), {*CORRUPT, "C21", "C22"})
        clean = Inputs(self.small)
        for name, corrupt in CORRUPT.items():
            with self.subTest(name):
                inputs = clean.copied()
                corrupt(inputs, self.small)
                said = by_hand(self.small.p, inputs)[0]
                for where, rule in REFUSED[name].items():
                    self.assertEqual(said[where], rule)
        self.assertEqual(set(by_hand(self.small.p, clean)[0].values()), {"passes"})

    def test_the_expected_tables_add_up(self) -> None:
        body, n = expected_result(self.known), P["population"]["units_per_arm"]
        self.assertTrue(Q.whole_result(P, body))
        for arm in P["population"]["arms"]:
            of = {name: [c for c in body["tables"][name] if c["row"]["arm"] == arm]
                  for name in body["tables"]}
            total = {c["column"]: c["value"] for c in of["TQ1"]}
            self.assertEqual(sum(total[c] for c in "zalgb"), n)
            self.assertEqual(sum(c["value"] for c in of["TQ2"] if c["column"] == "units"),
                             n - total["z"])
            for column in "zalgb":
                self.assertEqual(total[column], sum(c["value"] for c in of["TQ3"]
                                                    if c["column"] == column))
            for c in of["TQ5"]:
                self.assertTrue(c["equal"] and c["computed"] == c["reference"])
        empty = [c for name in ("TQ1", "TQ2", "TQ3", "TQ4") for c in body["tables"][name]
                 if c["denominator"] == 0]
        self.assertTrue(empty)
        self.assertEqual({c["population"] for c in empty}, {"empty"})
        self.assertFalse(any("{" in text for text in body["sentences"]))


# ── the files of the two programs, constructed ──────────────────────────────────────────────

def header_of(path: str, inputs: List[Json], protocol: str = "0" * 64, commit: str = "0" * 40
              ) -> Json:
    return {"schema_version": P["results"]["schema_versions"][Path(path).name], "commit": commit,
            "protocol_sha256": protocol, "inputs": inputs,
            "tools": {"python": platform.python_version()}}


def structure_body(known: Known, program: str) -> Json:
    rows = expected_structure(known)
    n = sum(r["n"] for r in rows)
    body: Json = {"program": program, "rows": rows, "totals": {
        "keys": len(rows), "deployments": n, "changes": sum(len(r["changes"]) for r in rows)},
        "routing": {key: {"read": some + 7, "selected": some, "passed_over": 7} for key, some in (
            ("d1", len(rows)), ("deployments", n), ("unit_arms", len(rows)))},
        "violations": dict.fromkeys(("form", "identity", "6", "7"), 0)}
    if program == "primary":
        del body["routing"]["unit_arms"]
        body["violations"] = dict.fromkeys(("form", "identity", "1", "2", "3", "4", "5"), 0)
        body["d1_header"] = d1_of(known)["header"]
    return body


def pair(known: Known) -> List[Json]:
    """The two structure files, the primary's first."""
    return [{"header": header_of(x, []), "body": structure_body(known, name)} for x, name in (
        ("structure_primary.json", "primary"), ("structure_audit.json", "second"))]


def result_pair(known: Known) -> List[Json]:
    body = expected_result(known)
    return [{"header": header_of(x, []), "body": {"program": name, **copy.deepcopy(body)}}
            for x, name in (("q1_first_adoption.json", "primary"), ("q1_audit.json", "second"))]


class TheStructures(unittest.TestCase):
    """Rules 8a to 8d."""
    small: Known
    clean: List[Json]

    @classmethod
    def setUpClass(cls) -> None:
        cls.small = generated(smaller())
        cls.clean = pair(cls.small)

    def setUp(self) -> None:
        self.files = copy.deepcopy(self.clean)
        self.one, self.other = (x["body"] for x in self.files)

    def report(self) -> Tuple[Json, Any]:
        return Q.structures(self.files, self.small.p)

    def refused(self, rule: str) -> Json:
        report, stop = self.report()
        self.assertFalse(report["equal"])
        self.assertEqual(stop.rule, rule)
        self.assertGreater(report["violations"][rule], 0)
        self.assertEqual(stop.count, report["violations"][rule])
        return report

    def settle(self, *bodies: Json) -> None:
        """The totals a file states, made to fit its rows, so that one rule alone is broken."""
        for body in bodies:
            rows = body["rows"]
            n = sum(r["n"] for r in rows)
            body["totals"] = {"keys": len(rows), "deployments": n,
                              "changes": sum(len(r["changes"]) for r in rows)}
            for key, x in body["routing"].items():
                x["selected"] = n if key == "deployments" else len(rows)
                x["read"] = x["selected"] + x["passed_over"]

    def changed(self, body: Json, holds: Callable[[Json], Any] = lambda r: r["changes"]) -> Json:
        return next(r for r in body["rows"] if holds(r))

    def test_two_equal_files(self) -> None:
        report, stop = self.report()
        self.assertIsNone(stop)
        self.assertEqual(report["differences"], [])
        self.assertEqual(report["totals"], self.one["totals"])
        self.assertEqual(report["routing"], {"primary": self.one["routing"],
                                             "second": self.other["routing"]})
        zero = {"primary": 0, "second": 0}
        self.assertEqual(report["violations"], {
            **dict.fromkeys(("1", "2", "3", "4", "5", "6", "7", "8a", "8b", "8c", "8d"), 0),
            "form": zero, "identity": zero})

    def test_the_full_population_and_one_key_removed_from_both(self) -> None:
        known = generated()
        files = pair(known)
        self.assertIsNone(Q.structures(files, P)[1])
        for x in files:
            del x["body"]["rows"][100]
        self.settle(*(x["body"] for x in files))
        report, stop = Q.structures(files, P)
        assert stop is not None
        self.assertEqual(len(files[0]["body"]["rows"]), P["population"]["unit_arms"] - 1)
        self.assertEqual(stop.rule, "8a")
        self.assertEqual(report["violations"]["8b"] + report["violations"]["8c"], 0)
        self.assertIn(100, stop.places)

    def test_8a(self) -> None:
        def twice(rows: List[Json]) -> None:
            rows.insert(4, copy.deepcopy(rows[4]))

        def three_arms(rows: List[Json]) -> None:
            unit = rows[0]["unit"]
            del rows[next(i for i, r in enumerate(rows) if i and r["unit"] == unit)]

        def order(rows: List[Json]) -> None:
            rows[3], rows[4] = rows[4], rows[3]

        def another_unit(rows: List[Json]) -> None:
            rows[2]["unit"] += 10 ** 6

        def another_arm(rows: List[Json]) -> None:
            rows[-1]["arm"] = "S1"

        def a_whole_unit(rows: List[Json]) -> None:
            rows[:] = [r for r in rows if r["unit"] != rows[0]["unit"]]

        def repeated_for_another(rows: List[Json]) -> None:
            rows[5] = copy.deepcopy(rows[4])

        for change in (twice, three_arms, order, another_unit, another_arm, a_whole_unit,
                       repeated_for_another):
            for both in (True, False):
                with self.subTest(change.__name__, both=both):
                    self.setUp()
                    change(self.other["rows"])
                    if both:
                        change(self.one["rows"])
                    self.settle(self.one, self.other)
                    self.refused("8a")

    def test_8b(self) -> None:
        def other_position(r: Json) -> None:
            r["changes"][0][1] += 1

        def other_end(r: Json) -> None:
            r["changes"][0][2] += 10

        def other_sequence(r: Json) -> None:
            r["changes"][0][0] += 1

        def other_n(r: Json) -> None:
            r["n"] += 1

        def empty(r: Json) -> None:
            r["changes"] = []

        def one_more(r: Json) -> None:
            r["changes"].append([9, 9, 640])

        def turned(r: Json) -> None:
            r["changes"].reverse()

        for change in (other_position, other_end, other_sequence, other_n, empty, one_more, turned):
            for k in (0, 1):
                with self.subTest(change.__name__, k=k):
                    self.setUp()
                    body = (self.one, self.other)[k]
                    change(self.changed(body, lambda r: len(r["changes"]) > 1))
                    self.settle(body)
                    report = self.refused("8b")
                    place = [d["place"] for d in report["differences"] if d["rule"] == "8b"]
                    row = self.changed(self.clean[k]["body"], lambda r: len(r["changes"]) > 1)
                    self.assertEqual(place, [self.clean[k]["body"]["rows"].index(row)])

    def test_8c(self) -> None:
        for k, body in enumerate(("one", "other")):
            for total in ("keys", "deployments", "changes"):
                with self.subTest(body, total=total):
                    self.setUp()
                    self.files[k]["body"]["totals"][total] += 1
                    self.assertEqual(self.refused("8c")["violations"]["8c"], 1)

    def test_8d(self) -> None:
        def sums(x: Json) -> None:
            x["read"] += 1

        def selected_rows(x: Json) -> None:
            x["selected"] += 1
            x["read"] += 1

        def passed(x: Json) -> None:
            x["passed_over"] += 1
            x["read"] += 1

        for k in (0, 1):
            for key in self.clean[k]["body"]["routing"]:
                for change in (sums, selected_rows, passed):
                    with self.subTest(change.__name__, k=k, key=key):
                        self.setUp()
                        change(self.files[k]["body"]["routing"][key])
                        if change is passed and key == "unit_arms":      # attribution
                            report, stop = self.report()
                            self.assertIsNone(stop)
                            self.assertNotEqual(report["routing"]["second"],
                                                self.clean[1]["body"]["routing"])
                        else:
                            self.refused("8d")
        for change in (sums, selected_rows):             # the same in both files
            self.setUp()
            for body in (self.one, self.other):
                change(body["routing"]["d1"])
            self.refused("8d")
        self.setUp()
        for body in (self.one, self.other):              # a key without a deployment
            rows = body["rows"]
            i = next(i for i, r in enumerate(rows) if not r["changes"] and r["n"] > 1)
            rows[i + 1]["n"] += rows[i]["n"]
            rows[i]["n"] = 0
        self.settle(self.one, self.other)
        self.refused("8d")

    def test_a_stated_violation_is_repeated_and_stops(self) -> None:
        for k, rule in ((0, "3"), (1, "7"), (0, "form"), (1, "identity")):
            with self.subTest(rule):
                self.setUp()
                self.files[k]["body"]["violations"][rule] = 2
                report, stop = self.report()
                self.assertEqual((report["equal"], stop.rule, stop.count), (False, rule, 2))
                told = report["violations"][rule]
                self.assertEqual(told if rule in "37" else told[Q.BOTH[k]], 2)

    def test_the_report_names_places_alone(self) -> None:
        for r in self.other["rows"]:
            r["n"] += 987654321
        report, stop = self.report()
        self.assertEqual(len(report["differences"]), 100)
        self.assertEqual(len(stop.places), 20)
        self.assertEqual(stop.count, len(self.other["rows"]))
        shown = Q.written({k: v for k, v in report.items() if k not in ("totals", "routing")})
        for value in (b"987654321", b"S0", b"start"):
            self.assertNotIn(value, shown)
        for d in report["differences"]:
            self.assertEqual(set(d), {"rule", "place", "member"})


class TheResults(unittest.TestCase):
    """Rule 15."""
    small: Known
    clean: List[Json]

    @classmethod
    def setUpClass(cls) -> None:
        cls.small = generated(smaller())
        cls.clean = result_pair(cls.small)

    def compared(self, change: Callable[[Json], Any], k: int = 1) -> Tuple[Json, Any]:
        files = copy.deepcopy(self.clean)
        change(files[k])
        return Q.results(files, self.small.p)

    def test_two_equal_results(self) -> None:
        report, stop = Q.results(self.clean, self.small.p)
        self.assertIsNone(stop)
        people = self.small.p["population"]
        self.assertEqual(report["totals"], {
            "rows": people["unit_arms"], "sentences": 4, "t16": len(self.clean[0]["body"]["t16"]),
            "cells": {"TQ1": 48, "TQ2": 144, "TQ3": 4 * people["starts"] * 6, "TQ4": 8,
                      "TQ5": 84}})
        self.assertEqual((report["violations"], report["differences"], report["equal"]),
                         ({"15": 0}, [], True))

    def test_members_that_are_not_compared(self) -> None:
        self.assertIsNone(self.compared(set_to("header", "commit", to="1" * 40))[1])

    def test_each_difference_is_found_and_told_by_its_place(self) -> None:
        body: Tuple[Any, ...] = ("body",)
        rows, tables = (*body, "rows"), (*body, "tables")

        def last(some: List[Json]) -> List[Json]:
            return some[:-1]

        boolean = (*rows, 3, "in_x")
        cases: List[Tuple[Tuple[Any, ...], Any, str, Any, Any]] = [
            ((*rows, 3, "cell"), "?", "rows", 3, "cell"),
            ((*rows, 3, "n"), lambda n: n + 1, "rows", 3, "n"),
            ((*rows, 3, "n"), float, "rows", 3, "n"),                     # 8 and 8.0
            (boolean, int, "rows", 3, "in_x"),                            # false and 0
            ((*rows, 7, "first_change_is_last_look"), int, "rows", 7, "first_change_is_last_look"),
            (rows, last, "rows", len(self.clean[0]["body"]["rows"]) - 1, None),
            (rows, lambda some: [*some, some[0]], "rows", len(self.clean[0]["body"]["rows"]),
             None),
            ((*rows, 2), lambda r: {**r, "more": 1}, "rows", 2, "more"),
            ((*rows, 2), lambda r: {k: v for k, v in r.items() if k != "end"}, "rows", 2, "end"),
            ((*tables, "TQ1", 5, "value"), lambda v: v + 1, "TQ1", 5, "value"),
            ((*tables, "TQ2", 5, "row", "end"), 11, "TQ2", 5, "row"),
            ((*tables, "TQ3", 9, "denominator"), lambda v: v + 1, "TQ3", 9, "denominator"),
            ((*tables, "TQ4", 1, "population"), "?", "TQ4", 1, "population"),
            ((*tables, "TQ5", 0, "equal"), 1, "TQ5", 0, "equal"),         # true and 1
            ((*tables, "TQ5"), last, "TQ5", 83, None),
            ((*body, "t16", 1, "value"), lambda v: v + 1, "t16", 1, "value"),
            ((*body, "t16", 0, "over"), "?", "t16", 0, "over"),
            ((*body, "sentences", 2), "?", "sentences", 2, None),
            ((*body, "input_note"), "?", "header", "input_note", None),
            (("header", "protocol_sha256"), "1" * 64, "header", "protocol_sha256", None),
            (("header", "tools", "python"), "?", "header", "tools", None),
            (("header", "inputs"), ["?"], "header", "inputs", None)]
        for path, to, where, index, member in cases:
            for k in (0, 1):
                with self.subTest(path=path, k=k):
                    report, stop = self.compared(set_to(*path, to=to), k)
                    self.assertEqual((stop.rule, stop.count, report["violations"]),
                                     ("15", 1, {"15": 1}))
                    self.assertFalse(report["equal"])
                    self.assertEqual(report["differences"], [
                        {"rule": "15", "where": where, "index": index, "member": member}])
                    self.assertEqual(stop.places, [f"{where} {index}"])

    def test_a_row_with_two_fields_is_one_violation(self) -> None:
        def change(x: Json) -> None:
            x["body"]["rows"][1].update(n=0, cell="?")
        report, stop = self.compared(change)
        self.assertEqual((stop.count, [d["member"] for d in report["differences"]]),
                         (1, ["cell", "n"]))

    def test_the_form_of_two_equal_results(self) -> None:
        p, body = self.small.p, self.clean[0]["body"]
        self.assertTrue(Q.whole_result(p, body))
        for path, to in (
                (("rows",), lambda some: some[:-1]), (("rows", 3, "in_x"), 0),
                (("rows", 3, "cell"), "q"), (("rows", 1), lambda r: {**r, "more": 1}),
                (("rows",), lambda some: [some[1], some[0], *some[2:]]),
                (("tables", "TQ2"), lambda some: some[:-1]), (("tables", "TQ1", 0, "value"), 1.0),
                (("tables", "TQ5", 0, "equal"), False), (("t16", 0, "denominator"), 1),
                (("sentences",), lambda some: some[:-1]), (("input_note",), "?")):
            with self.subTest(path=path):
                other = copy.deepcopy(body)
                set_to(*path, to=to)(other)
                self.assertFalse(Q.whole_result(p, other))


class TheForms(unittest.TestCase):
    def test_types_are_told_apart(self) -> None:
        for a, b in ((True, 1), (1, 1.0), (False, 0), ("1", 1), (None, False), ([1], [1, 1]),
                     ({"a": 1}, {"a": 1, "b": 1}), ({"a": [True]}, {"a": [1]}), ([], {})):
            self.assertFalse(Q.same(a, b) or Q.same(b, a))
            self.assertFalse(not isinstance(b, list) and Q.fits(a, b))
        self.assertTrue(Q.same({"a": [1, None, "x"]}, {"a": [1, None, "x"]}))
        self.assertFalse(Q.fits(True, int) or Q.fits(1.0, int) or Q.fits("a" * 40 + "\n", Q.HEX40))

    def test_only_the_registered_bytes_are_read(self) -> None:
        good = Q.written({"a": [1, "\u00e9"]})
        self.assertEqual(Q.result_of(good), {"a": [1, "\u00e9"]})
        for bad in (good[:-1], good + b"\n", good.replace(b"1", b" 1"), b"", b"\xff", b"NaN\n",
                    Q.written(float("nan")), b'{\n "a": 1,\n "a": 1\n}\n', good[:5],
                    b"[" * 100000):
            self.assertIsNone(Q.result_of(bad))

    def test_the_program_imports_the_standard_library_alone(self) -> None:
        tree = ast.parse((ROOT / PROGRAMS["comparison"]).read_bytes())
        names = [n.name for x in ast.walk(tree) if isinstance(x, ast.Import) for n in x.names]
        names += [x.module or "." for x in ast.walk(tree) if isinstance(x, ast.ImportFrom)]
        self.assertTrue(names)
        for name in names:
            self.assertIn(name.split(".")[0], sys.stdlib_module_names)
        self.assertNotIn("importlib", names)


# ── the passes of the comparison ────────────────────────────────────────────────────────────

MINE = [name for name, x in PASSES.items() if x["program"] == PROGRAMS["comparison"]]


class ThePasses(unittest.TestCase):
    """The entry, by its registered commands, in a repository where the other passes are told to be
    done: their files are written here, and no program but the comparison is there."""

    folder: tempfile.TemporaryDirectory[str]
    base: Repository

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        known = generated(smaller())
        inputs = Inputs(known)
        cls.base = built(Path(cls.folder.name) / "base", inputs)
        protocol = (cls.base.folder / Q.PROTOCOL).read_bytes()
        files = identities(inputs.files())
        fingerprints = [{"key": key, **files[path]} for key, path in PATHS.items()]
        commit = cls.base.commit()

        def header(path: str) -> Json:
            return header_of(path, fingerprints, Q.sha256(protocol), commit)

        path = PASSES["identity"]["writes"]
        cls.base.put({path: Q.written({"header": header(path), "body": {
            "label": "derived fingerprint", "files": fingerprints,
            "pinned_commit": json.loads(protocol)["inputs"]["pinned_commit"]}})})
        for name, x in PASSES.items():
            if name in MINE:
                continue
            program = "primary" if x["program"] == PROGRAMS["primary"] else "second"
            if name.startswith("structure") and x["writes"]:
                cls.write(x["writes"], header(x["writes"]), structure_body(known, program))
            elif name.startswith("outcome") and x["writes"]:
                cls.write(x["writes"], header(x["writes"]),
                          {"program": program, **expected_result(known)})
            cls.base.put({LOGS + x["records"][kind]: b"{}\n" for kind in ("run", "resources")})
            cls.base.refit(name)
        cls.base.commit()

    @classmethod
    def write(cls, path: str, header: Json, body: Json) -> None:
        cls.base.put({path: Q.written({"header": header, "body": body})})

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.made = self.base.copied(Path(folder.name) / "made")

    def edit(self, name: str, *path: Any, to: Any) -> None:
        """Change the output of a pass, and its completion record with it; commit."""
        value = self.made.read(PASSES[name]["writes"])
        set_to(*path, to=to)(value)
        self.made.put({PASSES[name]["writes"]: Q.written(value)})
        self.made.refit(name)
        self.made.commit()

    def refused(self, name: str, text: str, **limit: Optional[int]) -> None:
        before = self.made.git("status", "--porcelain", "--ignored")
        code, told = self.made.run(name, **limit)
        self.assertEqual(code, 2, told)
        self.assertEqual(told.count("\n"), 1)
        self.assertIn(text, told)
        self.assertEqual(self.made.git("status", "--porcelain", "--ignored"), before)

    def stopped(self, name: str, rule: str, report: bool = False) -> Json:
        """Exit code 1: the two records and the failure, no completion, and the report or not."""
        code, told = self.made.run(name)
        self.assertEqual((code, told), (1, f"{name}: exit code 1\n"))
        x = PASSES[name]
        self.assertFalse(self.made.has(LOGS + x["records"]["completion"]))
        self.assertEqual(self.made.read(LOGS + x["records"]["run"])["exit_code"], 1)
        self.assertEqual(self.made.read(LOGS + x["records"]["resources"])["pass"], name)
        failure = self.made.failure(name)
        self.assertEqual(failure.get("rule", failure.get("error")), rule)
        self.assertEqual(set(failure) - {"rule", "error"}, {"pass", "count", "places"})
        self.assertEqual(self.made.has(x["writes"]), report)
        if report:
            self.assertFalse(self.made.read(x["writes"])["body"]["equal"])
        self.hides()
        return failure

    def hides(self) -> None:
        """No path, and no value of a file, in what the comparison left."""
        for path in [*(self.made.folder / LOGS).glob("*_compare*"),
                     *(self.made.folder / PASSES[n]["writes"] for n in MINE
                       if self.made.has(PASSES[n]["writes"]))]:
            data = path.read_text()
            for text in (str(self.made.folder), self.folder.name, MARKER, "987654321", "S0-1",
                         '"start 0', "Traceback"):
                self.assertNotIn(text, data, path.name)

    def test_every_pass_of_the_comparison(self) -> None:
        for name in MINE:
            code, told = self.made.run(name)
            self.assertEqual((code, told), (0, f"{name}: exit code 0\n"))
            head = self.made.git("rev-parse", "HEAD").strip()
            x = PASSES[name]
            self.assertTrue(all(self.made.has(LOGS + r) for r in x["records"].values()))
            run = self.made.read(LOGS + x["records"]["run"])
            self.assertEqual(set(run), {"pass", "command", "commit", "inputs", "start", "end",
                                        "exit_code", "regenerated"})
            self.assertEqual((run["pass"], run["command"], run["commit"], run["exit_code"]),
                             (name, x["command"], head, 0))
            self.assertEqual([f["path"] for f in run["inputs"]], x["reads"])
            self.assertTrue(run["start"].endswith("+00:00") and run["end"].endswith("+00:00"))
            used = self.made.read(LOGS + x["records"]["resources"])
            self.assertEqual(set(used), {"pass", "wall_seconds", "processor_seconds",
                                         "peak_resident_kib", "address_space_limit_kib"})
            self.assertLessEqual(used["address_space_limit_kib"],
                                 P["resource_limits"]["address_space_kib"])
            listed = self.made.read(LOGS + x["records"]["completion"])
            self.assertEqual(listed["files"], [
                Q.told(f, (self.made.folder / f).read_bytes()) for f in sorted(
                    [LOGS + x["records"]["run"], LOGS + x["records"]["resources"],
                     *([x["writes"]] if x["writes"] else [])])])
            if x["writes"]:
                data = (self.made.folder / x["writes"]).read_bytes()
                report = Q.result_of(data)
                self.assertTrue(report["body"]["equal"])
                self.assertEqual([c["path"] for c in report["body"]["compared"]], x["reads"])
                self.assertEqual((report["header"]["commit"], run["regenerated"]), (head, None))
            else:
                self.assertEqual(run["regenerated"], {
                    **Q.told(x["regenerates"], (self.made.folder / x["regenerates"]).read_bytes()),
                    "equal": True})
            self.hides()
            self.made.commit()

    def test_a_difference_leaves_its_report(self) -> None:
        self.edit("structure_audit", "body", "rows", 2, "n", to=987654321)
        self.assertEqual(self.stopped("structure_compare", "8b", report=True)["places"], [2])
        self.made.commit()
        self.refused("structure_compare", "exists")
        self.refused("structure_compare_regeneration_1", "structure_compare is not complete")
        self.edit("outcome_audit", "body", "rows", 2, "n", to=987654321)
        self.stopped("result_compare", "15", report=True)

    def test_a_header_that_differs_is_rule_15(self) -> None:
        self.edit("outcome_audit", "header", "protocol_sha256", to="1" * 64)
        self.stopped("result_compare", "15", report=True)

    def test_a_file_without_the_form_leaves_no_report(self) -> None:
        cases: List[Tuple[Tuple[Any, ...], Any]] = [
            (("body", "rows", 2, "n"), True), (("body", "rows", 2, "n"), 8.0),
            (("body", "rows", 2, "unit"), "987654321"), (("body", "rows", 2, "changes"), [[2, 0]]),
            (("body", "rows", 2, "changes"), [[2, False, 10]]), (("body", "rows", 2), {}),
            (("body", "rows"), {}), (("body", "program"), "primary"), (("body", "d1_header"), {}),
            (("body", "violations"), {"6": 0}), (("body", "totals", "keys"), None),
            (("body", "routing", "other"), {}), (("header", "schema_version"), "another"),
            (("header", "commit"), "HEAD"), (("body",), [])]
        clean = self.made
        for k, (path, to) in enumerate(cases):
            with self.subTest(path=path, to=to):
                self.made = clean.copied(clean.folder.with_name(f"form-{k}"))
                self.edit("structure_audit", *path, to=to)
                failure = self.stopped("structure_compare", "form")
                self.assertEqual(failure["places"],
                                 ["second 2" if len(path) > 2 and path[1] == "rows" else "second"])
        for k, data in enumerate((b"", b"{}", b"\x1f\x8b", b'{"body": NaN}')):
            with self.subTest(data=data):
                self.made = clean.copied(clean.folder.with_name(f"bytes-{k}"))
                self.made.put({PASSES["outcome_primary"]["writes"]: data})
                self.made.refit("outcome_primary")
                self.made.commit()
                self.assertEqual(self.stopped("result_compare", "form")["places"], ["primary"])

    def test_other_control_records_leave_no_report(self) -> None:
        self.edit("structure_primary", "header", "protocol_sha256", to="1" * 64)
        self.stopped("structure_compare", "identity")
        for name in ("outcome_primary", "outcome_audit"):
            self.edit(name, "header", "inputs", 0, "size", to=987654321)
        self.assertEqual(self.stopped("result_compare", "identity")["places"], list(Q.BOTH))

    def test_two_equal_results_without_the_form(self) -> None:
        for name in ("outcome_primary", "outcome_audit"):
            self.edit(name, "body", "rows", to=lambda rows: rows[:-1])
        self.stopped("result_compare", "form")

    def test_a_regeneration_that_differs_is_kept(self) -> None:
        self.assertEqual(self.made.run("structure_compare")[0], 0)
        self.made.commit()
        self.edit("structure_compare", "header", "tools", "python", to="0")
        name = "structure_compare_regeneration_1"
        self.stopped(name, "regeneration")
        self.assertEqual(self.made.read(f"{LOGS}{name}.differs.json")["header"]["tools"],
                         {"python": platform.python_version()})
        self.assertFalse(self.made.read(f"{LOGS}{name}.run.json")["regenerated"]["equal"])

    def test_a_regeneration_by_another_program(self) -> None:
        self.assertEqual(self.made.run("result_compare")[0], 0)
        self.made.commit()
        program = (self.made.folder / PROGRAMS["comparison"]).read_bytes()
        self.made.put({PROGRAMS["comparison"]: program + b"# another\n"})
        self.made.commit()
        failure = self.stopped("result_compare_regeneration_1", "identity")
        self.assertEqual(failure["places"], [Path(PROGRAMS["comparison"]).name])
        self.edit("result_compare", "header", "commit", to="1" * 40)     # a commit that is not
        for path in (self.made.folder / LOGS).glob("result_compare_regeneration_1.*"):
            path.unlink()
        self.made.commit()
        self.stopped("result_compare_regeneration_1", "identity")

    def test_an_error_is_told_by_its_type_and_line(self) -> None:
        told = io.StringIO()
        limit = P["resource_limits"]["address_space_kib"] * 1024
        with mock.patch.multiple(Q, ROOT=self.made.folder, __file__=str(
                self.made.folder / PROGRAMS["comparison"]), structures=mock.Mock(
                side_effect=ValueError("987654321"))), \
                mock.patch.object(resource, "getrlimit", return_value=(limit, limit)), \
                mock.patch.dict(os.environ, ENVIRONMENT, clear=True), \
                contextlib.redirect_stdout(told):
            self.assertEqual(Q.main(["structure_compare"]), 1)
        self.assertEqual(told.getvalue(), "structure_compare: exit code 1\n")
        failure = self.made.failure("structure_compare")
        self.assertEqual((failure["error"], failure["count"]), ("ValueError", 1))
        self.assertRegex(failure["places"][0], r"\Aline [1-9][0-9]*\Z")
        self.assertFalse(self.made.has(PASSES["structure_compare"]["writes"]))
        self.assertFalse(self.made.has(f"{LOGS}structure_compare.completion.json"))
        self.hides()

    def test_the_limit(self) -> None:
        kib = P["resource_limits"]["address_space_kib"]
        if resource.getrlimit(resource.RLIMIT_AS)[1] == resource.RLIM_INFINITY:
            self.refused("structure_compare", "address-space", kib=None)
            self.refused("structure_compare", "address-space", kib=kib + 1)
        self.assertEqual(self.made.run("structure_compare")[0], 0)

    def test_the_working_tree(self) -> None:
        self.made.put({"new.txt": b"x"})
        self.refused("structure_compare", "not clean")
        (self.made.folder / "new.txt").unlink()
        path = PASSES["structure_audit"]["writes"]
        self.made.git("rm", "-q", "--cached", path)          # there, ignored and not committed
        self.made.put({".gitignore": b"structure_audit.json\n"})
        self.made.git("add", ".gitignore")
        self.made.git("commit", "-q", "-m", "ignored")
        self.assertEqual(self.made.git("status", "--porcelain"), "")
        self.refused("structure_compare", "not committed")

    def test_a_record_of_the_pass_exists(self) -> None:
        name = "structure_compare"
        names = [*PASSES[name]["records"].values(), f"{name}.failure.json", f"{name}.differs.json"]
        for path in [*(LOGS + n for n in names), PASSES[name]["writes"]]:
            with self.subTest(path):
                self.made.put({path: b"{}\n"})
                self.made.commit()
                code, told = self.made.run(name)
                self.assertEqual((code, told.count("\n")), (2, 1))
                self.assertIn("exists", told)
                self.assertEqual(self.made.git("status", "--porcelain"), "")
                (self.made.folder / path).unlink()
                self.made.commit()

    def test_the_passes_before_are_complete(self) -> None:
        clean = self.made
        record = LOGS + PASSES["structure_primary"]["records"]["completion"]

        def removed(path: str) -> Callable[[], None]:
            return lambda: (self.made.folder / path).unlink()

        def changed(path: str) -> Callable[[], None]:
            return lambda: self.made.put({path: (self.made.folder / path).read_bytes() + b"\n"})

        def listed(change: Callable[[List[Json]], List[Json]]) -> Callable[[], None]:
            def rewrite() -> None:
                value = self.made.read(record)
                self.made.put({record: Q.written({**value, "files": change(value["files"])})})
            return rewrite

        output, log = PASSES["structure_primary"]["writes"], f"{LOGS}structure_primary.run.json"
        cases = {
            "no record": removed(record), "no output": removed(output), "no log": removed(log),
            "another output": changed(output), "another log": changed(log),
            "no list": lambda: self.made.put({record: b"{}"}),
            "no JSON": lambda: self.made.put({record: b"{"}),
            "an empty list": listed(lambda _: []), "a file less": listed(lambda some: some[1:]),
            "another size": listed(lambda some: [{**some[0], "size": 1}, *some[1:]])}
        for k, (case, change) in enumerate(cases.items()):
            with self.subTest(case):
                self.made = clean.copied(clean.folder.with_name(f"after-{k}"))
                change()
                self.made.commit()
                self.refused("structure_compare", "structure_primary is not complete")

    def test_the_identity_record(self) -> None:
        clean, path = self.made, PASSES["identity"]["writes"]
        cases: List[Tuple[Tuple[Any, ...], Any]] = [
            (("body", "label"), "?"), (("body", "pinned_commit"), "1" * 40),
            (("body", "files"), lambda some: some[:2]), (("body", "files", 0, "sha256"), "1" * 64),
            (("body", "files", 1, "size"), 1), (("body", "files", 2, "sha256"), "?"),
            (("header", "protocol_sha256"), "1" * 64), (("header", "inputs"), []),
            (("header", "schema_version"), "?"), (("body", "more"), 1)]
        for k, (where, to) in enumerate(cases):
            with self.subTest(where=where):
                self.made = clean.copied(clean.folder.with_name(f"identity-{k}"))
                value = self.made.read(path)
                set_to(*where, to=to)(value)
                self.made.put({path: Q.written(value)})
                self.made.commit()
                self.refused("structure_compare", "identity is not complete")
        self.made = clean
        (self.made.folder / path).unlink()
        self.made.commit()
        self.refused("structure_compare", "identity is not complete")

    def test_no_protocol(self) -> None:
        (self.made.folder / Q.PROTOCOL).unlink()
        self.made.commit()
        self.refused("structure_compare", "cannot be checked")

    def test_a_command_names_one_pass_of_this_program(self) -> None:
        for name in ("identity", "structure_primary", "outcome_audit"):
            code, told = ended(subprocess.Popen(
                [sys.executable, "-B", PROGRAMS["comparison"], name], cwd=self.made.folder,
                env=ENVIRONMENT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
            self.assertEqual((code, told.count("\n")), (2, 1))
        self.refused("another", "one pass")
        self.refused("", "one pass")

    def test_the_files_each_pass_opens(self) -> None:
        """`access.evidence.files`: the control records, its reads, what `after` names, its own
        program and its outputs. What git opens is not counted."""
        watch = ("import runpy, sys\n"
                 "seen = []\n"
                 "sys.addaudithook(lambda e, a: e == 'open' and isinstance(a[0], str) "
                 "and seen.append(a[0]))\n"
                 "sys.argv = sys.argv[1:]\n"
                 "try:\n"
                 "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
                 "except SystemExit as end:\n"
                 "    print('\\n'.join(seen), file=sys.stderr)\n"
                 "    raise\n")
        for name in MINE:
            x = PASSES[name]
            done = subprocess.run(
                [sys.executable, "-B", "-c", watch, PROGRAMS["comparison"], name],
                cwd=self.made.folder, env=ENVIRONMENT, text=True, capture_output=True,
                preexec_fn=limited(P["resource_limits"]["address_space_kib"]))
            self.assertEqual(done.returncode, 0, done.stdout)
            root = str(self.made.folder) + os.sep
            opened = {os.path.normpath(os.path.join(root, f)) for f in done.stderr.splitlines()}
            opened = {f[len(root):] for f in opened if f.startswith(root)}
            allowed = {*P["pass_rules"]["control_records"], *x["reads"], x["program"]}
            for before in (PASSES[b] for b in [*x["after"], name] if b != "identity"):
                allowed |= {LOGS + r for r in before["records"].values()} | {before["writes"]}
            self.assertLessEqual(set(x["reads"]), opened)
            self.assertLessEqual(opened, allowed)
            self.made.commit()


class TheRehearsal(unittest.TestCase):
    def test_what_is_missing_is_told(self) -> None:
        """With the comparison alone no pass can be made: the record says so, and the exit code."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = PROGRAMS["comparison"]
            (root / path).parent.mkdir()
            (root / path).write_bytes((ROOT / path).read_bytes())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rehearse(root, smaller()), 1)
            written = [f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()]
            self.assertEqual(sorted(written), sorted([path, P["records"]["rehearsal"]["file"]]))
            record = Q.result_of((root / P["records"]["rehearsal"]["file"]).read_bytes())
        self.assertEqual(set(record), {"complete", "programs", "python", "passes"})
        self.assertFalse(record["complete"])
        self.assertEqual([x["path"] for x in record["programs"]], list(PROGRAMS.values()))
        self.assertEqual([x["blob"] is None for x in record["programs"]], [True, True, False])
        self.assertEqual([x["pass"] for x in record["passes"]], list(PASSES))
        self.assertEqual({(x["exit_code"], len(x["records"])) for x in record["passes"]}, {(2, 0)})


# ── the two programs ────────────────────────────────────────────────────────────────────────

@unittest.skipUnless(ALL_PRESENT, "one of the two programs is not in this tree")
class TheTwoPrograms(unittest.TestCase):
    """All passes in their order on the generated inputs, each output committed before the next
    pass; then each corruption from the earliest pass it affects. Two processes at most."""
    folder: Path
    known: Known
    inputs: Inputs
    made: Repository
    at: Dict[str, Repository]           # as it stood before some of the passes
    complete: bool
    passes: List[Json]

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.known = generated()
        cls.inputs = Inputs(cls.known)
        cls.made = built(cls.folder / "clean", cls.inputs)
        cls.at = {}

        def keep(name: str) -> None:
            if name in ("structure_primary", "outcome_primary", "result_compare"):
                cls.at[name] = cls.made.copied(cls.folder / f"before-{name}")

        cls.complete, cls.passes = in_order(cls.made, keep)

    def two(self, made: Repository, names: Sequence[str]) -> Dict[str, Repository]:
        """Two passes that do not read each other, at once, each in a copy: where they ran."""
        where = {name: made.copied(made.folder.with_name(f"{made.folder.name}-{name}"))
                 for name in names}
        running = {name: x.started(name) for name, x in where.items()}
        codes = {name: ended(process)[0] for name, process in running.items()}
        for name, x in where.items():
            self.assertIn(codes[name], (0, 1))
            self.assertEqual(codes[name] == 0, x.has(
                LOGS + PASSES[name]["records"]["completion"]))
        return where

    def judged(self, name: str, where: Dict[str, Repository]) -> None:
        """Each pass stopped at the rule that the corruption names, or passed where it says so."""
        for at, made in where.items():
            expected = REFUSED[name].get(at, "passes")
            x = PASSES[at]
            if expected == "passes":
                self.assertTrue(made.has(LOGS + x["records"]["completion"]), at)
                continue
            self.assertTrue(made.has(f"{LOGS}{at}.failure.json"), at)
            failure = made.failure(at)
            self.assertEqual((failure["pass"], failure.get("rule")), (at, expected), failure)
            self.assertGreater(failure["count"], 0)
            self.assertTrue(made.has(LOGS + x["records"]["run"])
                            and made.has(LOGS + x["records"]["resources"]))
            self.assertEqual(made.has(x["writes"]), x["program"] == PROGRAMS["comparison"])
            self.hides(made)

    def hides(self, made: Repository) -> None:
        for path in (made.folder / RESULTS).rglob("*.json"):
            if path.name != Path(Q.PROTOCOL).name:
                data = path.read_text()
                for text in (MARKER, str(self.folder), "Traceback"):
                    self.assertNotIn(text, data, path.name)

    def test_every_pass_is_made_with_its_records(self) -> None:
        self.assertEqual(self.passes, [
            {"pass": name, "exit_code": 0, "records": list(x["records"].values())}
            for name, x in PASSES.items()])
        self.assertTrue(self.complete)
        for x in PASSES.values():
            if x["regenerates"]:
                run = self.made.read(LOGS + x["records"]["run"])
                self.assertIs(run["regenerated"]["equal"], True)
        self.hides(self.made)

    def test_both_programs_return_the_known_lists_and_cells(self) -> None:
        expected = expected_result(self.known)
        for program, structure, outcome in (
                ("primary", "structure_primary", "outcome_primary"),
                ("second", "structure_audit", "outcome_audit")):
            with self.subTest(program):
                body = self.made.read(PASSES[structure]["writes"])["body"]
                self.assertEqual(body["rows"], expected_structure(self.known))
                self.assertEqual(body["routing"]["deployments"]["read"],
                                 len(self.inputs.lines["deployments"]))
                body = self.made.read(PASSES[outcome]["writes"])["body"]
                for member, value in expected.items():
                    self.assertTrue(Q.same(body[member], value), member)
        for name in ("structure_compare", "result_compare"):
            self.assertTrue(self.made.read(PASSES[name]["writes"])["body"]["equal"])

    def test_the_corruptions_seen_at_s5(self) -> None:
        for name in [f"C{k}" for k in range(1, 13)]:
            with self.subTest(name):
                inputs = self.inputs.copied()
                CORRUPT[name](inputs, self.known)
                made = built(self.folder / name, inputs)
                self.assertEqual(made.run("identity")[0], 0)
                made.commit()
                where = self.two(made, ("structure_primary", "structure_audit"))
                self.judged(name, where)
                if "structure_compare" in REFUSED[name]:
                    last = where["structure_audit"]
                    shutil.copytree(where["structure_primary"].folder / RESULTS,
                                    last.folder / RESULTS, dirs_exist_ok=True)
                    last.commit()
                    self.assertEqual(last.run("structure_compare")[0], 1)
                    self.judged(name, {"structure_compare": last})
                self.forget(name)

    def test_the_corruptions_seen_at_the_outcome(self) -> None:
        """The S5 state of the clean run, with its identities made to fit the corrupted files. Both
        programs then make their structure again and must reproduce it to the byte, which is what
        shows that it is the state their own S5 passes would have left."""
        for name in [f"C{k}" for k in range(13, 21)]:
            with self.subTest(name):
                inputs = self.inputs.copied()
                CORRUPT[name](inputs, self.known)
                made = self.at["outcome_primary"].copied(self.folder / name)
                self.fitted(made, inputs)
                self.judged(name, self.two(made, ("outcome_primary", "outcome_audit")))
                self.forget(name)

    def fitted(self, made: Repository, inputs: Inputs) -> None:
        """Other inputs under the S5 state of `made`: the protocol, identity.json, the headers, the
        digests of the two files compared and the completion records, in the order of the work."""
        files = inputs.files()
        made.put(files)
        pinned = made.commit()
        protocol = protocol_of(inputs.p, files, pinned, inputs.counts)
        made.put({Q.PROTOCOL: protocol})
        commit = made.commit()
        found = identities(files)
        path = PASSES["identity"]["writes"]
        identity = made.read(path)
        for f in identity["body"]["files"]:
            f.update(found[f["path"]])
        identity["body"]["pinned_commit"] = pinned
        for name in ("identity", "structure_primary", "structure_audit", "structure_compare"):
            path = PASSES[name]["writes"]
            value = identity if name == "identity" else made.read(path)
            value["header"].update(protocol_sha256=Q.sha256(protocol), commit=commit,
                                   inputs=identity["body"]["files"])
            for f in value["body"].get("compared", ()):
                f["sha256"] = Q.sha256((made.folder / f["path"]).read_bytes())
            made.put({path: Q.written(value)})
            if name == "identity":
                commit = made.commit()
        for name, x in PASSES.items():
            if x["step"] in ("S4", "S5"):
                made.refit(name)
        made.commit()

    def test_c21_a_byte_changed_after_the_identity(self) -> None:
        made = self.at["structure_primary"]
        data = (made.folder / PATHS["d1"]).read_bytes()
        made.put({PATHS["d1"]: data[:-1] + b" "})
        made.commit()
        self.judged("C21", self.two(made, ("structure_primary", "structure_audit")))

    def test_c22_a_row_of_the_second_result(self) -> None:
        made = self.at["result_compare"]
        path = PASSES["outcome_audit"]["writes"]
        value = made.read(path)
        row = value["body"]["rows"][4]
        row["in_x"] = not row["in_x"]
        made.put({path: Q.written(value)})
        made.refit("outcome_audit")
        made.commit()
        self.assertEqual(made.run("result_compare")[0], 1)
        self.judged("C22", {"result_compare": made})
        self.assertEqual(made.failure("result_compare")["places"], ["rows 4"])

    def forget(self, name: str) -> None:
        for folder in self.folder.glob(f"{name}*"):
            if folder.name == name or folder.name.startswith(f"{name}-"):
                shutil.rmtree(folder)


if __name__ == "__main__":
    if sys.argv[1:] == ["rehearse"]:
        sys.exit(rehearse(ROOT))
    unittest.main()
