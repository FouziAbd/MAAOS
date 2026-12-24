"""Phase T13, the verified path to gate G-L (not a test module). ADR
`docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, Amendment 3.

    python -B -m tests.t13_integrity

prints what was compared and then items 5a to 10 of the gate, or the first check that fails and
exits with status 1. `tests.t13_runs --gate` reads the verdicts stored in the result files as they
are and stays for the replay of the frozen protocol. Items 1 to 4 are tests and are not read here;
gate G-L is not met when one of the items 5a to 10 is missed.

    gate(place)          every check below on a directory of result files
    recomputed(files)    every check but the published bytes, on parsed files: for the tests of the
                         checks, and not for a report

What is compared, in order; the first difference is an `Inconsistent`, which names the check, the
file, the record and the two values.

    `check_published`  the bytes of the six result files with the sha256 of the committed ones
    `check_form`       the parts and the columns of the three evaluated files, and the indices of
                       their runs
    `check_protocol`   the clauses, the bootstrap and the gated arm of the protocol with the
                       constants of this module, which are those of the ADR; its number of runs
                       with the design of its plans
    `check_runs`       the starts, the arms and the runs of a set with the protocol: every run of
                       the design once, in the order of the design
    `check_clauses`    every stored clause with the one computed again: on A and B from the raw rows
                       and the stored facts, on C from the raw rows alone. The sums and the verdict
                       of all clauses of a block come before the first interval

The items follow from the clauses computed again, never from a stored verdict. The module imports
the standard library only, and the procedure of the interval and of the bound is written here again.

What this does not prove. The checks replay no run and open neither a true model nor a test episode.
Nothing but the published sha256 protects these values, when each is changed the same way in every
place that holds it:

- every fact of a run: `written back`, the class and its members, `class member written`, `class
  member added`, `class reported`, the elements added and removed, `family`, `priors`, the
  estimation error, the held-out measures, `no worse than the start`, the labels. A fact that no
  clause reads (another column, size, arm or a known case) is compared with nothing;
- the blocks of the evaluation beside the gate: `by start`, `curves`, `paired`, `runs`, `start
  model`, `to the oracle`, `known cases by name`;
- the raw rows themselves: the patches, the documents, the reports, the readings of set C;
- the start documents: the id, the role, the overlap flag, the target and the sha256 of each, when
  it is changed in the protocol, in the raw part and in the stored clauses that it moves;
- the plans and the run counts of the protocol, when the runs and the stored clauses follow them;
- what no check above reads: `development.json`, `validation.json` and the other parts of the
  protocol, its `roles` block among them.

That the facts follow from the truth and the runs from the code is shown by the regeneration
(`MAAOS_T13_FULL=1`; `tests.t13_runs --final-*` and `--evaluate-*` with `--out`), not here.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import itertools
import json
import pathlib
import random
import sys
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

Json = Dict[str, Any]

PLACE = pathlib.Path(__file__).resolve().parent.parent / "docs/thesis/results/t13"
#: The result files as committed: the sha256 of their bytes. `development.json` at `4d1aaa3`,
#: `validation.json` at `b57b6f6`, `protocol.json` at `6fcb384`, the evaluated ones at `8bcd308`.
PUBLISHED: Mapping[str, str] = {
    "applicability.json": "d0497c4c010860f28a82c4d18621c4d13804964cb49db0a7d47245c39b841023",
    "development.json": "73cc4acdfe0c43d20847636b65bab5fab90a68067ccc259518a7e95b504343ee",
    "final_generated.json": "37e0117c2aa45a8d467df5e3d4789d6e29003de64a61dbb0f9b5d37699b3f4e5",
    "final_wedge.json": "2b56afcac2a70b61fd925abc183a4ad9b409178655e546ee4f1bb348ee95f65e",
    "protocol.json": "0a9d21b0391a039434d4261fc6faabf801ec14947abbfac78fd713e73ca3425d",
    "validation.json": "f7d89cb6ead9de22be628cc13ec0599fb97b33b7606d2505a39bbd78cd8562e1"}
PROTOCOL = "protocol.json"
#: The evaluated file of each set.
FILES: Mapping[str, str] = {
    "A": "final_wedge.json", "B": "final_generated.json", "C": "applicability.json"}
FORMAT = "maaos-t13/1"

GATED = "learner, c = 19"
NEW, KNOWN, NULL = "new", "known", "null"
LOOP, DIRECT = "loop", "direct"
MET, MISSED, NO_CASE = "met", "missed", "no case"
AT_LEAST, AT_MOST = ">=", "<="
NOT_SEPARATED = "not separated from the threshold"
#: The interval: percentile bootstrap over whole units, 2.5% of the ratios cut at each end.
RESAMPLES, SEED = 10_000, 13
CUT = Fraction(25, 1000)
ALPHA = 0.05
DECIMALS = 6
UNITS: Mapping[str, str] = {"A": "stream", "B": "model", "C": "stream"}

RUN_COLUMNS = ("start", "evidence", "size", "arm", "patches", "document", "contradicted before",
               "contradicted after", "kinds after", "ties", "limit reached", "better left",
               "inherited inactive", "candidates per sweep", "report")
RUN_COLUMNS_C = ("start", "source", "stream", "size", "patches", "document", "contradicted before",
                 "contradicted after", "removed", "readings")
FACT_COLUMNS = ("written back", "class", "class member written", "class member added",
                "class reported", "elements added", "true elements added", "true elements removed",
                "family", "priors", "estimation error", "contradicted test records",
                "log-likelihood", "no worse than the start", "labels")
#: The readings of a removed precondition that item 10 accepts.
UNTRIED = ("never reached", "withheld by the explorer's gate")


class _Nothing:
    """Stands for a value that is not there, and equals no value a file can hold."""

    def __repr__(self) -> str:
        return "nothing"


NOTHING = _Nothing()


class Inconsistent(RuntimeError):
    """Two values that must be one are not: the check, the file, the record and both values."""

    def __init__(self, check: str, file: str, record: str, found: Any, wanted: Any) -> None:
        def cut(x: Any) -> str:
            text = repr(x)
            return text if len(text) <= 300 else f"{text[:300]}..."
        super().__init__(f"{file}: {check}: {record}: {cut(found)}, not {cut(wanted)}")
        self.check, self.file, self.record = check, file, record
        self.found, self.wanted = found, wanted


def _text(x: Any) -> str:
    """A value as JSON, in which 1, 1.0 and true are three values and a tuple is a list."""
    return json.dumps(x, sort_keys=True)


def _same(check: str, file: str, record: str, found: Any, wanted: Any) -> None:
    absent = found is NOTHING or wanted is NOTHING
    if found is not wanted if absent else _text(found) != _text(wanted):
        raise Inconsistent(check, file, record, found, wanted)


@contextlib.contextmanager
def _reading(file: str, what: str) -> Iterator[None]:
    """A block that has not the form in which it is read is refused as such."""
    try:
        yield
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
        raise Inconsistent("form", file, what, f"{type(e).__name__}: {e}",
                           "as `tests.t13_runs` writes it") from None


def _flag(x: Any) -> bool:
    if not isinstance(x, bool):
        raise TypeError(f"{x!r} is no flag")
    return x


def _count(x: Any) -> int:
    if type(x) is not int or x < 0:
        raise TypeError(f"{x!r} is no count")
    return x


def _at(table: Sequence[Any], index: Any) -> Any:
    """The entry of a table at an index, which does not count from the end."""
    return table[_count(index)]


# ── the registered clauses (ADR T13, "Gate G-L") ────────────────────────────────────────────
@dataclasses.dataclass(frozen=True)
class Run:
    """What the clauses read of a run of the gated arm: its start's role and overlap, its unit, its
    size, whether its target is identifiable, and its facts by column."""
    role: str
    overlap: bool
    unit: str
    size: int
    identifiable: bool
    facts: Json


#: What a run adds to the numerator and to the denominator, and whether it is affected.
Part = Tuple[int, int, bool]
#: Per unit: the sums of its runs, and whether it has an affected run.
Sums = Mapping[str, Part]


@dataclasses.dataclass(frozen=True)
class Clause:
    """A clause of items 5a to 9: the runs that count, by size, role and `of`, and their parts."""
    name: str
    threshold: Fraction
    sense: str
    sizes: Tuple[int, ...]
    roles: Tuple[str, ...]
    part: Callable[[Json], Part]
    of: Callable[[Run], bool] = lambda run: True


def _share(good: Callable[[Json], bool]) -> Callable[[Json], Part]:
    """Every run counts once; a run that is not good is affected."""
    return lambda f: (int(good(f)), 1, not good(f))


def _precision(f: Json) -> Part:
    back, added = int(_flag(f["written back"])), _count(f["elements added"])
    return back, added, added > back


def _labels(which: int) -> Callable[[Json], Part]:
    def part(f: Json) -> Part:
        right, every = map(_count, f["labels"][which])
        return right, every, right < every
    return part


def _false_change(f: Json) -> Part:
    changed = not _flag(f["family"])
    return int(changed), 1, changed


CLAUSES: Tuple[Clause, ...] = (
    Clause("5a recall", Fraction(4, 5), AT_LEAST, (100,), (NEW,),
           _share(lambda f: _flag(f["written back"])), lambda run: run.identifiable),
    Clause("5a precision", Fraction(9, 10), AT_LEAST, (100,), (NEW,), _precision,
           lambda run: run.identifiable),
    Clause("5b", Fraction(4, 5), AT_LEAST, (100,), (NEW,), _share(
        lambda f: _flag(f["class member written"]) & _flag(f["class reported"])),
           lambda run: not run.identifiable),
    Clause("6", Fraction(4, 5), AT_LEAST, (100,), (NEW,), _share(lambda f: _flag(f["family"]))),
    Clause("7", Fraction(19, 20), AT_LEAST, (100,), (NEW,),
           _share(lambda f: _flag(f["no worse than the start"]))),
    Clause("8 supported", Fraction(19, 20), AT_LEAST, (100,), (NEW, NULL), _labels(0)),
    Clause("8 contradicted", Fraction(19, 20), AT_LEAST, (100,), (NEW, NULL), _labels(1)),
    Clause("9", Fraction(1, 20), AT_MOST, (100, 500), (NULL,), _false_change))
#: Item 10, the one clause of set C, by its size: `untried` gives the part of a run.
TEN, TEN_THRESHOLD, TEN_SIZES = "10", Fraction(1), (100, 500)

#: The clauses of every item, on every set it is read on.
ITEMS: Mapping[str, Tuple[str, ...]] = {
    "5a": ("5a recall at 100", "5a precision at 100"), "5b": ("5b at 100",), "6": ("6 at 100",),
    "7": ("7 at 100",), "8": ("8 supported at 100", "8 contradicted at 100"),
    "9": ("9 at 100", "9 at 500"), "10": ("10 at 100", "10 at 500")}


def sets_of(item: str) -> Tuple[str, ...]:
    return ("C",) if item == TEN else ("A", "B")


# ── a clause ────────────────────────────────────────────────────────────────────────────────
def judged(sums: Sums, threshold: Fraction, sense: str, unit: str) -> Json:
    """The sums of a clause over its units and the verdict on their ratio, an exact rational."""
    if sense not in (AT_LEAST, AT_MOST):
        raise Inconsistent("a clause", "the arguments", "sense", sense, f"{AT_LEAST} or {AT_MOST}")
    num, den = (sum(part[i] for part in sums.values()) for i in (0, 1))
    out: Json = {"numerator": num, "denominator": den, "units": len(sums), "unit": unit,
                 "threshold": str(threshold), "sense": sense, "value": None, "verdict": NO_CASE}
    if den:
        ratio = Fraction(num, den)
        reached = ratio >= threshold if sense == AT_LEAST else ratio <= threshold
        out.update(value=round(float(ratio), DECIMALS), verdict=MET if reached else MISSED)
    return out


#: The resamples by the number of units, drawn once: each is the places of the units drawn.
#: A plain table and no `lru_cache`: `tests.test_t14_integrity` holds every memo of a `tests.t13_*`
#: module to be one that its own `forget` empties.
_DRAWN: Dict[int, List[List[int]]] = {}


def _resamples(n: int) -> List[List[int]]:
    if n not in _DRAWN:
        rng = random.Random(SEED)
        _DRAWN[n] = [rng.choices(range(n), k=n) for _ in range(RESAMPLES)]
    return _DRAWN[n]


def percentiles(parts: Tuple[Tuple[int, int], ...]) -> Optional[Tuple[Fraction, Fraction]]:
    """The two ends of the interval of a ratio of sums, over whole units in the order given. A
    resample whose denominator is 0 has no ratio and is left out; None when all are."""
    nums, dens = [a for a, _ in parts], [b for _, b in parts]
    ratios = []
    for drawn in _resamples(len(parts)):
        den = sum(map(dens.__getitem__, drawn))
        if den:
            ratios.append((sum(map(nums.__getitem__, drawn)), den))
    if not ratios:
        return None
    ratios.sort(key=lambda r: r[0] / r[1])        # the quotient is rounded correctly: exact order
    cut = int(len(ratios) * CUT)
    return Fraction(*ratios[cut]), Fraction(*ratios[-1 - cut])


def spread(sums: Sums, threshold: Fraction, unit: str) -> Json:
    """What stands beside the verdict of a clause that has a case: the percentiles; and as
    `interval` the same with the words, or, when none or every unit with a case is affected, the
    exact one-sided 95% bound on the share of affected units."""
    names = sorted(sums)
    ends = percentiles(tuple(sums[u][:2] for u in names))
    shown = None if ends is None else [round(float(x), DECIMALS) for x in ends]
    cases = [sums[u][2] for u in names if sums[u][1]]
    n, affected = len(cases), sum(cases)
    if 0 < affected < n:
        out: Json = {"percentiles": shown, "interval": shown}
        if ends is not None and ends[0] <= threshold <= ends[1]:
            out["words"] = NOT_SEPARATED
        return out
    root = ALPHA ** (1 / n)                       # the share p with p ** n = 0.05
    return {"percentiles": shown, "bound": {
        "text": f"share of {unit}s with an affected run at {'least' if affected else 'most'}",
        "affected": affected, "units": n, "bound": round(root if affected else 1 - root, DECIMALS)}}


def clause(sums: Sums, threshold: Fraction, sense: str, unit: str) -> Json:
    """A clause as the result files store it, but its text."""
    out = judged(sums, threshold, sense, unit)
    return out if out["verdict"] == NO_CASE else {**out, **spread(sums, threshold, unit)}


def items(verdicts: Mapping[str, Mapping[str, str]]) -> Json:
    """The items from the verdicts of the clauses by set: an item is met when every clause with a
    case is met on every set it is read on, and at least one has a case."""
    out: Json = {}
    for item, names in ITEMS.items():
        found = {}
        for which, name in itertools.product(sets_of(item), names):
            verdict = verdicts.get(which, {}).get(name, NOTHING)
            if verdict not in (MET, MISSED, NO_CASE):
                raise Inconsistent("the items", FILES[which], name, verdict,
                                   f"{MET}, {MISSED} or {NO_CASE}")
            found[f"{which}: {name}"] = verdict
        out[item] = {"clauses": found, "verdict": MET if MET in found.values()
                     and MISSED not in found.values() else MISSED}
    return out


# ── the files ───────────────────────────────────────────────────────────────────────────────
def check_published(place: pathlib.Path) -> Dict[str, bytes]:
    """The bytes of the six files, which are the committed ones."""
    out: Dict[str, bytes] = {}
    for name, wanted in PUBLISHED.items():
        try:
            out[name] = (place / name).read_bytes()
        except OSError as e:
            raise Inconsistent("published bytes", name, "the file", type(e).__name__,
                               "a file") from None
        _same("published bytes", name, "sha256", hashlib.sha256(out[name]).hexdigest(), wanted)
    return out


def parsed(contents: Mapping[str, bytes]) -> Dict[str, Json]:
    """The protocol and the three evaluated files, which `recomputed` reads."""
    out: Dict[str, Json] = {}
    for name in (PROTOCOL, *FILES.values()):
        with _reading(name, "the file"):
            out[name] = json.loads(contents[name].decode("utf-8"))
    return out


def check_form(which: str, data: Json) -> None:
    """The parts of an evaluated file, its columns and the indices of its runs."""
    file = FILES[which]
    _same("form", file, "the parts of the file", sorted(data), ["evaluation", "format", "raw",
                                                                "set"])
    _same("form", file, "format", data["format"], FORMAT)
    _same("form", file, "set", data["set"], which.lower())
    raw, found = data["raw"], data["evaluation"]
    columns = RUN_COLUMNS_C if which == "C" else RUN_COLUMNS
    _same("form", file, "columns", raw["columns"], columns)
    # the columns of a run that are an index, or a list of indices, into a table
    tables = {"start": "starts", "patches": "patches", "document": "documents"}
    if which != "C":
        tables.update(arm="arms", report="reports")
    for k, run in enumerate(raw["runs"]):
        if len(run) != len(columns):
            _same("form", file, f"the number of values of run {k}", len(run), len(columns))
        for column, table in tables.items():
            value, n = run[columns.index(column)], len(raw[table])
            for i in value if column == "patches" else () if value is None and column == "report" \
                    else (value,):
                if type(i) is not int or not 0 <= i < n:
                    raise Inconsistent("an index of a run", file, f"{column} of run {k}", i,
                                       f"0 to {n - 1}")
    if which == "C":
        return
    _same("form", file, "fact columns", found["fact columns"], FACT_COLUMNS)
    _same("facts and runs", file, "the number of facts", len(found["facts"]), len(raw["runs"]))
    at, n = FACT_COLUMNS.index("class"), len(found["fact classes"])
    for k, fact in enumerate(found["facts"]):
        if len(fact) != len(FACT_COLUMNS):
            _same("form", file, f"the number of values of fact {k}", len(fact), len(FACT_COLUMNS))
        if type(fact[at]) is not int or not 0 <= fact[at] < n:
            raise Inconsistent("form", file, f"the class of fact {k}", fact[at], f"0 to {n - 1}")
    _same("the gated arm", file, "learner", found["learner"], GATED)


def check_protocol(protocol: Json) -> None:
    """What the protocol registers of the gate, with the constants of this module; and its number
    of runs with its plans."""
    check = "the registered gate"
    _same("form", PROTOCOL, "format", protocol["format"], FORMAT)
    _same(check, PROTOCOL, "stand-in", protocol["stand-in"], False)
    _same(check, PROTOCOL, "the gated arm", protocol["arms"][0]["name"], GATED)
    wanted = [(c.name, c.sense, str(c.threshold), c.sizes, c.roles) for c in CLAUSES]
    wanted.append((TEN, AT_LEAST, str(TEN_THRESHOLD), TEN_SIZES, (NEW,)))
    _same(check, PROTOCOL, "the names of the items", [x["name"] for x in protocol["items"]],
          [x[0] for x in wanted])
    for x, own in zip(protocol["items"], wanted):
        for key, value in zip(("sense", "threshold", "sizes", "starts"), own[1:]):
            _same(check, PROTOCOL, f"{key} of item {own[0]}", x[key], value)
    _same(check, PROTOCOL, "bootstrap", protocol["bootstrap"], {
        "resamples": RESAMPLES, "seed": SEED, "units": {k.lower(): u for k, u in UNITS.items()}})
    for which in FILES:
        _same("the number of runs", PROTOCOL, f"runs of set {which}",
              protocol["runs"][which.lower()], sum(1 for _ in design(which, protocol)))


def design(which: str, protocol: Json) -> Iterator[Tuple[Any, ...]]:
    """The runs that the protocol's plan of a set makes, in order: (start, evidence, size, arm) on A
    and B, (start, source, stream, size) on C."""
    plan = protocol["plans"][which.lower()]
    starts = [s["id"] for s in protocol["starts"][which.lower()]]
    arms = [a["name"] for a in protocol["arms"]]
    if which == "A":
        for d, n, start, arm in itertools.product(plan["train"], plan["sizes"], starts, arms):
            if arm == GATED or n in plan["baseline_sizes"]:
                yield start, f"stream {d}", n, arm
    elif which == "B":
        for model in plan["models"]:
            own = [s for s in starts if s.startswith(f"G{model}:")]
            for k, n, start, arm in itertools.product(range(plan["seeds"]), plan["sizes"], own,
                                                      arms):
                yield start, f"G{model} seed {k}", n, arm
    else:
        for source in (LOOP, DIRECT):
            for d, start, n in itertools.product(plan[f"{source}_streams"], starts,
                                                 plan[f"{source}_sizes"]):
                yield start, source, d, n


def units_of(which: str, protocol: Json) -> List[str]:
    """The units of a set, with or without a run that counts."""
    plan = protocol["plans"][which.lower()]
    return ([f"G{k}" for k in plan["models"]] if which == "B" else
            [f"stream {d}" for d in plan["train" if which == "A" else "loop_streams"]])


def check_runs(which: str, data: Json, protocol: Json) -> None:
    """The starts, the arms and the runs of a set with the protocol. A fact is its run's by its
    place, so the order of the runs is compared too; that every run is there once follows."""
    file, raw = FILES[which], data["raw"]
    wanted = protocol["starts"][which.lower()]
    _same("the starts", file, "the number of starts", len(raw["starts"]), len(wanted))
    for k, (x, y) in enumerate(zip(raw["starts"], wanted)):
        _same("the starts", file, f"start {k}", x, y)
    _same("the arms", file, "arms", raw["arms"], protocol["arms"][:1 if which == "C" else None])
    ids = [s["id"] for s in raw["starts"]]
    arms = [a["name"] for a in raw["arms"]]
    runs = ((ids[r[0]], r[1], r[2], r[3] if which == "C" else arms[r[3]]) for r in raw["runs"])
    for k, (x, y) in enumerate(itertools.zip_longest(runs, design(which, protocol),
                                                     fillvalue=NOTHING)):
        if x != y or [*map(type, x)] != [*map(type, y)]:         # 100.0 is not 100, nor true 1
            raise Inconsistent("the design", file, f"run {k}", x, y)


# ── the clauses again ───────────────────────────────────────────────────────────────────────
#: A clause of a block with what it is computed from: the sums, the threshold and the sense.
Block = Dict[str, Tuple[Sums, Fraction, str]]


def summed(units: Iterable[str], parts: Iterable[Tuple[str, Part]]) -> Sums:
    """The sums per unit; a unit without a run that counts has 0 / 0."""
    out: Dict[str, Part] = {u: (0, 0, False) for u in units}
    for unit, (num, den, affected) in parts:
        a, b, c = out[unit]
        out[unit] = a + num, b + den, c or affected
    return out


def gated_runs(which: str, data: Json) -> List[Run]:
    """The runs of the gated arm on set A or B at the sizes that a clause reads."""
    raw, found = data["raw"], data["evaluation"]
    sizes = {n for c in CLAUSES for n in c.sizes}
    arm = [a["name"] for a in raw["arms"]].index(GATED)
    out = []
    for run, fact in zip(raw["runs"], found["facts"]):
        if run[3] == arm and run[2] in sizes:
            facts, start = dict(zip(FACT_COLUMNS, fact)), raw["starts"][run[0]]
            unit = run[1] if which == "A" else run[1].split()[0]
            out.append(Run(start["role"], _flag(start["overlap"]), unit, run[2],
                           len(found["fact classes"][facts["class"]]) == 1, facts))
    return out


def blocks_of_facts(which: str, data: Json, protocol: Json) -> Dict[str, Block]:
    """The gate of set A or B, and the same without the starts whose removal overlaps a known case;
    the second is empty on a set that has none."""
    units, runs = units_of(which, protocol), gated_runs(which, data)
    overlaps = any(s["overlap"] for s in data["raw"]["starts"])

    def block(rows: List[Run]) -> Block:
        return {f"{c.name} at {n}": (summed(units, (
            (r.unit, c.part(r.facts)) for r in rows
            if r.size == n and r.role in c.roles and c.of(r))), c.threshold, c.sense)
            for c in CLAUSES for n in c.sizes}
    return {"gate": block(runs), "gate without overlaps":
            block([r for r in runs if not r.overlap]) if overlaps else {}}


def _written(literal: Json) -> str:
    return f"{literal['name']}({','.join(literal['args'])})"


def names(operation: Json, skill: str, literal: str) -> bool:
    """Whether an operation of a patch names a precondition of a skill: it is an operation on a
    precondition with that literal, or it writes that literal as an atom on the outcome node."""
    if "precondition" in operation["op"] and operation.get("skill") == skill:
        return _written(operation["literal"]) == literal
    atom = operation.get("atom", {})
    return (operation.get("node") == f"{skill}/outcome" and "literal" in atom
            and _written(atom["literal"]) == literal)


def patches_of(raw: Json) -> List[List[Json]]:
    """The patches of a raw block, each as its operations."""
    out = []
    for patch in raw["patches"]:
        operations = []
        for fields, *values in patch:
            keys = _at(raw["patch fields"], fields)
            if len(keys) != len(values):
                raise ValueError(f"{len(values)} values for the fields {keys}")
            operations.append({k: _at(raw["patch values"], v) for k, v in zip(keys, values)})
        out.append(operations)
    return out


def blocks_of_readings(data: Json, protocol: Json) -> Dict[str, Block]:
    """Item 10 from the raw rows of set C, for the removals that are no known case and for all. The
    two places of a run that hold the reading of its removed precondition are compared, on the
    direct streams too."""
    file, raw = FILES["C"], data["raw"]
    patches = patches_of(raw)
    rows: List[Tuple[int, str, str, Part]] = []
    for k, values in enumerate(raw["runs"]):
        run = dict(zip(RUN_COLUMNS_C, values))
        start = raw["starts"][run["start"]]
        _, skill, sign, literal = start["target"]
        name, *counts = run["readings"][raw["literals"].index([skill, sign, literal])][:3]
        _same("the reading of the removed precondition", file, f"run {k}", run["removed"][:3],
              [_at(raw["reading names"], name), *counts])
        if run["source"] == LOOP:
            good = run["removed"][0] in UNTRIED and not any(
                names(op, skill, literal) for p in run["patches"] for op in patches[p])
            rows.append((run["size"], start["role"], f"stream {run['stream']}",
                         (int(good), 1, not good)))
    units = units_of("C", protocol)
    return {block: {f"{TEN} at {n}": (summed(units, (
        (unit, part) for size, role, unit, part in rows if size == n and role in roles)),
        TEN_THRESHOLD, AT_LEAST) for n in TEN_SIZES}
        for block, roles in (("gate", (NEW,)), ("gate with known cases", (NEW, KNOWN)))}


def check_clauses(which: str, block: str, stored: Json, computed: Block,
                  texts: Mapping[str, str]) -> Dict[str, str]:
    """The stored clauses of a block with the computed ones: the names, then the sums and the
    verdict of every clause, then what stands beside the verdicts. The verdicts, as computed."""
    file, unit = FILES[which], UNITS[which]
    _same("the names of the clauses", file, block, sorted(stored), sorted(computed))
    heads: Dict[str, Json] = {}
    for name, (sums, threshold, sense) in computed.items():
        heads[name] = judged(sums, threshold, sense, unit)
        if name in texts:
            heads[name]["text"] = texts[name]
        for key, value in heads[name].items():
            _same("a clause", file, f"{block} > {name} > {key}", stored[name].get(key, NOTHING),
                  value)
    for name, (sums, threshold, _) in computed.items():
        head = heads[name]
        beside = {} if head["verdict"] == NO_CASE else spread(sums, threshold, unit)
        for key in sorted({*stored[name], *beside} - {*head}):
            _same("beside a verdict", file, f"{block} > {name} > {key}",
                  stored[name].get(key, NOTHING), beside.get(key, NOTHING))
    return {name: head["verdict"] for name, head in heads.items()}


# ── the verified path ───────────────────────────────────────────────────────────────────────
def recomputed(files: Mapping[str, Json]) -> Json:
    """Every check but the published bytes, on the parsed protocol and evaluated files by name, and
    the items from the clauses computed again. Files that were changed to agree with each other pass
    (see the docstring of the module): a report uses `gate`."""
    for which, file in FILES.items():
        with _reading(file, "the file"):
            check_form(which, files[file])
    with _reading(PROTOCOL, "the protocol"):
        protocol = files[PROTOCOL]
        check_protocol(protocol)
    counts: Json = {}
    verdicts: Dict[str, Dict[str, str]] = {}
    for which, file in FILES.items():
        with _reading(file, "the runs"):
            check_runs(which, files[file], protocol)
    for which, file in FILES.items():
        data = files[file]
        with _reading(file, "the clauses"):
            blocks = (blocks_of_readings(data, protocol) if which == "C" else
                      blocks_of_facts(which, data, protocol))
            for block, computed in blocks.items():
                texts = {f"{x['name']} at {n}": x["definition"] for x in protocol["items"]
                         for n in x["sizes"]} if block == "gate" and which != "C" else {}
                found = check_clauses(which, block, data["evaluation"][block], computed, texts)
                if block == "gate":
                    verdicts[which] = found
            counts[f"set {which}"] = {
                "starts": len(data["raw"]["starts"]), "runs": len(data["raw"]["runs"]),
                "facts": 0 if which == "C" else len(data["evaluation"]["facts"]),
                "units": len(units_of(which, protocol)),
                "clauses": {block: len(x) for block, x in blocks.items()}}
    return {"compared": counts, "gate": items(verdicts)}


def gate(place: pathlib.Path = PLACE) -> Json:
    """Items 5a to 10 of gate G-L on verified files, with what was compared. What is read is the
    bytes whose sha256 was compared."""
    contents = check_published(place)
    out = recomputed(parsed(contents))
    return {"compared": {"published files": len(contents), **out["compared"]}, "gate": out["gate"]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m tests.t13_integrity",
        description="Items 5a to 10 of gate G-L on verified files. Items 1 to 4 are tests and are "
                    "not read here; the gate is not met when an item is missed.")
    parser.add_argument("--place", type=pathlib.Path, default=PLACE,
                        help="another directory with the six result files")
    try:
        print(json.dumps(gate(parser.parse_args(argv).place), indent=1))
    except Inconsistent as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
