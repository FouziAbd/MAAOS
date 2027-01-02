"""T16A, deliverable D8: the first loss, with and without the earlier records (ADR T16A, 2.5 A6;
`protocol.json`, `release_D8`, `definitions.D8` and `deliverables.D8`). The primary computation.

    python -B -m tests.t16a_rescore d8_readiness --scratch <folder>
    python -B -m tests.t16a_rescore d8 --scratch <folder>

The readiness check says, for every first loss that D1 gives under an S0 arm, whether its stored
transactions, documents, records and windows are there and linked. It compares no document with the
true one and computes no count of contradicted records, no trial, no price and no order.

The pass d8 starts from the record of that check. It takes the recorded step that broke the family
and compares its two documents by the historical order at the arm's factor, on the records of every
window up to the loss (ALL: a reconciliation, each applied step qualifies or the pass stops) and on
those after the first recovery (POST). No search is run: what another candidate would have done, or
another rule, is not said, and no arm is compared with another.

Privileged inputs: the true document, which selects the step and enters no score, and the true
states of the records, which every comparison reads.
"""
from __future__ import annotations

import functools
import itertools
import json
import math
import traceback
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from pomdp import changes as H
from pomdp.candidates import (
    NEW_PRIOR, DependencyElement, EffectElement, decision_lists, well_typed_atoms,
    well_typed_effects, written_elements)
from pomdp.deployment import _DEPLOYMENT_KEYS, EMPTY_ROOT, canonical, sha256
from pomdp.ground import WILDCARD
from pomdp.patch import AddParameter, NarrowCase, SetDistribution, SplitCase, apply
from shared.skill_ir import (
    Bernoulli, Deterministic, LiftedLiteral, ParameterEquals, Predicate, PredicateName)
from tests import t13_eval as E
from tests import t15_integrity as V
from tests import t16a_inputs as I
from tests.t16a_inputs import Failed, Json, Run, Work, require
from tests.t16a_t14 import coverage_cells

NA = "n/a"
PROTOCOL, ARMS, MADE, TEXTS, RECORDS = (f"final/{n}" for n in (
    "protocol.json", "unit_arms.jsonl.gz", "deployments.jsonl.gz", "texts.jsonl.gz",
    "records.jsonl.gz"))
#: The category of a change of a historical rule (`tests/t15_runs.py::HISTORICAL`).
HISTORICAL = "historical"
LINKS = (
    "every text has its digest",
    "the receipts, the records and the events have their digests and follow from the first one",
    "every event names the deployment and the root before it",
    "the first deployment has the start document",
    "every look names its deployment, and the looks i and k are successful",
    "every event is that of the replay, with its head, its entry and its id_map",
    "the document after every transaction has the digest of its record")
AGREE = "windows and looks agree in number and end"
ALL, POST = "ALL", "POST"
CONTRADICTED, WEIGHT = "contradicted records", "weight"
QUALIFIES, INDETERMINATE = "qualifies on POST", "indeterminate"
CLASSES = (QUALIFIES, *(f"does not, by {x}" for x in (CONTRADICTED, WEIGHT)))
Key = Tuple[int, str]
Window = Mapping[int, int]


def _why(error: Exception) -> str:
    """What may be said of an error: the text of a refusal of this code, or a type and a place. The
    text of any other exception can quote a value."""
    if isinstance(error, I.Refused):
        return str(error)
    place = [f.lineno for f in traceback.extract_tb(error.__traceback__)
             if f.filename == __file__][-1]
    return f"{type(error).__name__} at line {place}"


# ── the order, and what it is made of ───────────────────────────────────────────────────────
class Read(NamedTuple):
    """A document on a set of records: the contradicted ones, and the trials of each parameter."""
    contradicted: int
    trials: Mapping[str, Tuple[int, int]]


@functools.lru_cache(maxsize=4096)
def _rising(base: Fraction, n: int) -> Tuple[int, int]:
    """base (base + 1) ... (base + n - 1), as a numerator and a denominator."""
    p, q = base.numerator, base.denominator
    return math.prod(range(p, p + n * q, q)), int(q ** n)


def weight(read: Read, priors: Mapping[str, Tuple[Fraction, Fraction]], price: int
           ) -> Tuple[int, int]:
    """The marginal likelihood over the price, as a numerator and a denominator."""
    above, below = 1, price
    for name, (u, v) in read.trials.items():
        a, b = priors[name]
        for (n, d) in (_rising(a, u), _rising(b, v), _rising(a + b, u + v)[::-1]):
            above, below = above * n, below * d
    return above, below


def order(after: Tuple[int, Tuple[int, int]], before: Tuple[int, Tuple[int, int]], factor: int
          ) -> Tuple[int, str]:
    """The sign of the historical order, and the condition that decided. A side is its contradicted
    records and its weight."""
    require(type(factor) is int and factor > 0, "D8: a factor that is not a positive integer")
    (wrong, (a, b)), (was, (c, d)) = after, before
    if wrong != was:
        return (1 if wrong < was else -1), CONTRADICTED
    left, right = a * d, factor * c * b
    return (left > right) - (left < right), WEIGHT


class Interface:
    """What every document of a transaction shares, read from its entry document: the calls, the
    state literals and the symbols, and what an added element costs."""

    def __init__(self, document: Json) -> None:
        model = E.RecordModel(document)
        g, self.domain = model._g, model.domain
        self.calls = set(model._calls)
        self.literals = {x for name, p in g.predicates.items() if g.is_state_predicate(name)
                         for x in g.all_groundings(name, (WILDCARD,) * len(p.param_types))}
        self.symbols = [set(c.symbols) for c in model._m.channels]
        self.written = written_elements(self.domain)
        self.atoms = {str(s.name): len(well_typed_atoms(self.domain, s))
                      for s in self.domain.skills}
        self.effects = {str(s.name): len(well_typed_effects(self.domain, s))
                        for s in self.domain.skills}

    def record(self, raw: Sequence[Any]) -> E.Record:
        """The record of a line, when it is one of the interface."""
        states = [V.state_of(x) for x in (raw[1:2] if raw[0] == "initial" else raw[1:4:2])]
        require(all(s <= self.literals for s in states) and (raw[0] == "initial" or (
            raw[2] in self.calls and len(raw[4]) == len(self.symbols)
            and all(x in known for x, known in zip(raw[4], self.symbols)))),
            "D8: a record of another interface")
        return (raw[0], states[0]) if raw[0] == "initial" else (
            raw[0], states[0], raw[2], states[1], tuple(raw[4]))

    def price(self, model: E.RecordModel) -> int:
        """The product over the elements that the document writes and the entry document does not."""
        skill = {x.node: x.skill for x in decision_lists(model.domain)}
        total = 1
        for x in written_elements(model.domain) - self.written:
            if isinstance(x, DependencyElement):
                total *= self.atoms[skill[x.node]]
            else:
                assert isinstance(x, EffectElement)
                total *= self.effects[x.skill]
        return total


class Document:
    """A document of a transaction on records."""

    def __init__(self, text: str) -> None:
        self.model = E.RecordModel(json.loads(text))
        self._told: Dict[E.Record, List[Tuple[str, str, bool]]] = {}

    def read(self, records: Mapping[int, E.Record], counts: Window) -> Read:
        wrong, trials = 0, Counter[Tuple[str, int]]()
        for number, n in counts.items():
            found = self.model(records[number])
            if found is None:
                wrong += n
                continue
            for name, u, v in found:
                trials[name, 0] += u * n
                trials[name, 1] += v * n
        return Read(wrong, {name: (trials[name, 0], trials[name, 1])
                            for name in self.model.priors})

    # the count by use is this code's own: `RecordModel` does not keep the sites apart
    def uses(self) -> Dict[str, List[str]]:
        """Every site of every parameter, in the order of `definitions.use`."""
        out: Dict[str, List[str]] = {name: [] for name in self.model.priors}
        for s in self.model.domain.skills:
            for kind, cases in self._lists(s):
                for n, case in enumerate(cases):
                    if isinstance(case.distribution, Bernoulli):
                        out[str(case.distribution.p)].append(f"{s.name}/{kind}[{n}]")
        for h in self.model.problem.hidden_prior:
            out[str(h.p)].append(self._literal(h))
        return out

    def _lists(self, skill: Any) -> List[Tuple[str, Sequence[Any]]]:
        listed = {c.channel: c.cases for c in skill.observation_cases}
        return [("outcome", skill.outcome_cases), *(
            (f"obs:{c.name}", listed.get(c.name, ())) for c in self.model._m.channels)]

    @staticmethod
    def _literal(h: Any) -> str:
        return f"hidden_prior:{h.literal.name}({','.join(h.literal.args)})"

    def _sites(self, record: E.Record) -> List[Tuple[str, str, bool]]:
        """The trials of a record that is possible: the parameter, the use, whether a success."""
        if record[0] == "initial":
            return [(str(h.p), self._literal(h),
                     (str(h.literal.name), tuple(h.literal.args)) in record[1])
                    for h in self.model.problem.hidden_prior]
        _, pre, call, post, symbols = record
        m, action = self.model._m, self.model._calls[call]
        skill, binding = self.model._g.skill_of(action), self.model._g.binding(action)
        out = []
        for (kind, cases), symbol in zip(self._lists(skill), (None, *symbols)):
            if not cases:
                continue
            case = m.first_case(pre if symbol is None else post, cases, binding)
            d = case.distribution
            if not isinstance(d, Bernoulli):
                continue
            then, other = ((d.then_label, d.else_label) if symbol is not None else
                           (m.apply(pre, action, x) for x in d.labels))
            if then != other:
                n = next(n for n, x in enumerate(cases) if x is case)
                out.append((str(d.p), f"{skill.name}/{kind}[{n}]",
                            then == (post if symbol is None else symbol)))
        return out

    def by_use(self, records: Mapping[int, E.Record], counts: Window
               ) -> Dict[str, Dict[str, List[int]]]:
        """Parameter -> use -> [successes, failures]."""
        out = {name: {use: [0, 0] for use in uses} for name, uses in self.uses().items()}
        for number, n in counts.items():
            record = records[number]
            if self.model(record) is not None:
                if record not in self._told:
                    self._told[record] = self._sites(record)
                for name, use, success in self._told[record]:
                    out[name][use][not success] += n
        return out


# ── what the files hold of the first losses ─────────────────────────────────────────────────
class Stored(NamedTuple):
    """`losses`: the rows of D1 with an i and a k. `arms` and `chains` end at the look k. `absent`:
    every field of a unit-arm that is a defined gap, with the requirements that need it, in the
    order of `stored_fields`."""
    parents: List[Json]
    losses: Dict[Key, Json]
    protocol: Json
    arms: Dict[Key, Json]
    chains: Dict[Key, List[Json]]
    texts: V.Texts
    records: Dict[int, Any]
    coverage: Json
    digests: Dict[Key, Set[str]]
    numbers: Dict[Key, Set[int]]
    absent: Dict[Key, List[Json]]

    def gaps(self, key: Key) -> Dict[str, Tuple[str, str]]:
        """Requirement -> its one omission: the gap, or another reason, and the field."""
        return {o["requirement"]: (o["reason"], o["field"])
                for o in self.coverage["omissions"] if tuple(o["key"]) == key}

    def indeterminate(self, key: Key) -> str:
        """The class of a unit-arm without a comparison on POST, by the first absent field that the
        comparison needs."""
        return next((f"{INDETERMINATE}: {x['gap']}, {x['field']}" for x in self.absent[key]
                     if {"joins", "selected_step", "comparison_post"} & set(x["requirements"])), "")


def _cut(row: Json, k: int) -> Json:
    """The row of a unit-arm up to its look k, with the whole number of its looks and windows."""
    looks, windows = I._items(row, "looks"), I._items(row, "evidence")
    n = next((n for n, x in enumerate(looks, 1) if I._at(x, "end") == k), len(looks))
    out: Json = {x: row[x] for x in ("unit", "arm", "looks", "evidence") if x in row}
    for name, own in (("looks", looks), ("evidence", windows)):
        if type(row.get(name)) is list:
            out[name] = own[:n]
    return {**out, "in all": (len(looks), len(windows))}


def stored(run: Run) -> Stored:
    """One pass over every file. Of a row that is of no first loss nothing but its key is read."""
    p = run.protocol
    rule, protocol = p["populations"]["D8"], I._whole(run, PROTOCOL)
    require(all(protocol.get(x, due) == due for x, due in (
        ("format", V.RAW_FORMAT), ("set", I.T15_SETS[1]))), "D8: another format or another set")
    parents = [r for r in I.opened(run.read(I.HOLDS["D1"]))["body"]["rows"]["unit-arm"]
               if r["arm"] in rule["arms"]]
    units = [u for u in protocol["units"]
             if I._at(protocol, "starts", u["start"], "stratum") == "E"]
    require([(r["unit"], r["arm"]) for r in parents]
            == [(u["unit"], a) for u in units for a in rule["arms"]]
            and len(parents) == rule["parent_expected"],
            "D8: the parent keys of D1 and of the protocol differ")
    losses: Dict[Key, Json] = {(r["unit"], r["arm"]): r for r in parents if r["k"] != NA}
    require(all(I._integer(r["i"]) and I._integer(r["k"]) and r["i"] < r["k"] and r["at_risk"] is True
                for r in losses.values()), "D8: a first loss of D1 without an i before its k")

    c = I.Census(p, "D8", list(losses), PROTOCOL)
    c.fields = [(x["file"], f) for x in p["stored_fields"] if x["deliverable"] == "D8"
                for f in x["fields"]]

    def add(keys: Sequence[Key], file: str, row: Any) -> None:
        """`Census.add` for a row that several keys share."""
        seen = [(n, I._seen(f, row)) for n, (of, f) in enumerate(c.fields) if of == file]
        for key in keys:
            c.rows[key, file] += 1
            for n, bits in seen:
                c.seen[key, n] |= bits

    digests: Dict[Key, Set[str]] = {k: set() for k in losses}
    for u in units:
        mine = [k for k in losses if k[0] == u["unit"]]
        if mine:
            I._unit_of(c, mine, u, protocol, PROTOCOL)
            due = {I._at(protocol, "true"), I._at(protocol, "starts", u["start"], "document")}
            for k in mine:
                digests[k] |= {d for d in due if I._text(d)}
    arms: Dict[Key, Json] = {}
    for row in I._lines(run, ARMS):
        at = I._unit_arm(row)
        if at in c.known:
            assert at is not None
            arms[at] = _cut(row, losses[at]["k"])
            c.add(at, ARMS, arms[at])
    chains: Dict[Key, List[Json]] = {k: [] for k in losses}
    for row in I._lines(run, MADE):
        at, n = I._unit_arm(row), I._at(row, "receipt", "sequence")
        if at in c.known:
            assert at is not None
            last = I._at((I._items(arms.get(at), "looks") or [None])[-1], "sequence")
            if not I._integer(n) or not I._integer(last) or n <= last:
                c.add(at, MADE, row)
                chains[at].append(row)
                digests[at] |= {d for d in (I._at(row, "record", x) for x in (
                    "document", "lineage")) if I._text(d)}
                c.twice |= {at} if [I._at(x, "receipt", "sequence")
                                    for x in chains[at]].count(n) > 1 else set()

    def taken(file: str, rows: Any, due: Mapping[Key, Set[Any]]) -> Any:
        """The rows that the keys refer to, each named by its place or its digest."""
        of: Dict[Any, List[Key]] = {}
        for key, names in due.items():
            for name in names:
                of.setdefault(name, []).append(key)
        times: Counter[Any] = Counter()
        for name, row in rows if of else ():
            if name in of:
                times[name] += 1
                if times[name] > 1:
                    c.twice.update(of[name])
                    continue
                add(of[name], file, row)
                yield name, row
        for name, keys in of.items():
            if not times[name]:
                c.lost.update(keys)
    texts = V.Texts({"digest": d, "text": row.get("text")} for d, row in taken(TEXTS, (
        (d, r) for r in I._lines(run, TEXTS) for d in (I._at(r, "digest"),) if I._text(d)),
        digests))
    numbers = {k: {x[0] for w in I._items(a, "evidence") if type(w) is list for x in w
                   if I._row(I._integer, I._integer)(x)} for k, a in arms.items()}
    records = dict(taken(RECORDS, enumerate(I._lines(run, RECORDS)), numbers))
    for k, a in arms.items():
        windows, last = a.get("evidence"), I._at((I._items(a, "looks") or [None])[-1], "sequence")
        made = {I._at(x, "receipt", "sequence") for x in chains[k]}
        if (type(windows) is list and a["in all"][0] != a["in all"][1]
                or not chains[k] or I._integer(last) and not set(range(1, last + 1)) <= made):
            c.lost.add(k)
    report, fields = c.report()
    absent: Dict[Key, List[Json]] = {k: [
        {"field": x["field"], "gap": x["gap"], "requirements": list(f["needed_for"])}
        for n, (x, (_, f)) in enumerate(zip(fields, c.fields, strict=True))
        if x["gap"] in I.GAPS and c.seen[k, n] & I._MISSING]
        if c._of_the_row(k) is None else [] for k in losses}
    return Stored(parents, losses, protocol, arms, chains, texts, records,
                  {x: report[x] for x in ("original", "observed", "usable", "omissions")},
                  digests, numbers, absent)


# ── the links of a transaction ──────────────────────────────────────────────────────────────
class Walk(NamedTuple):
    """The documents of a unit-arm, as texts: the one in force after the look i, the entry document
    of the look k and the one after each of its steps."""
    at_i: str
    documents: List[str]
    windows: List[Window]
    links: List[str]


def walked(s: Stored, key: Key, links: List[str], windows: bool) -> Walk:
    """The transactions up to the look k made again from their events. The links that hold are put
    into `links`; the first that does not is refused by its name."""
    def held(holds: bool) -> None:
        require(holds, LINKS[len(links)])
        links.append(LINKS[len(links)])
    row, arm, chain = s.losses[key], s.arms[key], s.chains[key]
    looks, start = arm["looks"], s.protocol["starts"][next(
        u["start"] for u in s.protocol["units"] if u["unit"] == key[0])]["document"]
    held(all(sha256(s.texts.written[d]) == d for d in s.digests[key]))
    try:
        V.check_chain(chain, s.texts, "a unit")
    except V.IntegrityError:
        held(False)
    held(not chain[0]["bodies"] and all(
        x["bodies"] and type(x["bodies"][-1]) is str for x in chain[1:]))
    held(all((b["previous_deployment"], b["previous_root"])
             == (before["receipt"]["deployment"], before["receipt"]["root"])
             for before, x in zip(chain, chain[1:]) for b in x["bodies"][:-1]))
    held(chain[0]["record"]["document"] == start)
    good = [x["failed"] is None for x in looks]
    held([x["sequence"] for x in looks] == [1 + sum(good[:n]) for n in range(1, len(good) + 1)]
         and len(chain) == 1 + sum(good)
         and all(x["failed"] is None for x in looks if x["end"] in (row["i"], row["k"])))

    ends = [x["end"] for x in looks]
    counts: List[Window] = []
    for window in arm["evidence"] if windows else ():
        require(all(n > 0 for _, n in window), "D8: a count that is not positive")
        counts.append(Counter[int]())
        for number, n in window:
            counts[-1][number] += n              # type: ignore[index]
    # an episode has one initial record, or none when its reset was not read
    episodes = list(itertools.accumulate(sum(
        n for i, n in w.items() if s.records[i][0] == "initial") for w in counts))
    require(ends[-1] == row["k"] and row["i"] in ends
            and ends == row["look_ends"][:len(ends)]
            and (not windows or len(counts) == len(ends)
                 and all(n <= e for n, e in zip(episodes, ends))), AGREE)

    bench = H.Bench(s.texts[start])
    log: H.Log = ()
    head, documents = bench.project(log), [s.texts.written[chain[0]["record"]["document"]]]
    replayed, same = True, True
    steps: List[str] = []
    for look, k in enumerate(looks):
        if k["failed"] is not None:
            continue
        x = chain[k["sequence"] - 1]
        events = x["bodies"][:-1]
        steps = [head.text]
        require(len(events) % 2 == 0, LINKS[5])
        for change, status in zip(events[::2], events[1::2]):
            n, boundary = len(log), change["boundary"]
            operations = H.Event.from_json(change).operations
            made = (H.Event(n, H.CHANGE, look, boundary, **H.stated(
                head, HISTORICAL, operations, apply(head.lineage, operations))),
                H.Event(n + 1, H.STATUS, look, boundary, refers=n, status=H.PERMANENT))
            for event, body in zip(made, (change, status)):
                own = {x: y for x, y in body.items()
                       if x not in ("previous_deployment", "previous_root")}
                replayed &= canonical(event.to_json()) == canonical(own)
            log += made
            head = bench.project(log)
            replayed &= not head.refused
            steps.append(head.text)
            # the boundary counts the episodes whose reset was read before the look
            require(I._integer(boundary) and 0 <= boundary <= k["end"]
                    and (not windows or boundary == episodes[look]), AGREE)
        same &= head.sha256 == x["record"]["document"]
        documents.append(s.texts.written[x["record"]["document"]])
    held(replayed)
    held(same)
    at_i = looks[ends.index(row["i"])]["sequence"]
    return Walk(documents[at_i - 1].decode(), steps, counts, links)


def checked(run: Run) -> Tuple[Stored, List[Json], Dict[Key, Walk]]:
    """What the files hold, an entry of the readiness record for every first loss, and the documents
    of those without a gap in what these need."""
    s = stored(run)
    names = [x.split(":")[0] for x in run.protocol["release_D8"]["readiness_record_holds"]]
    entries, walks = [], {}
    for key in s.losses:
        omitted, steps = s.gaps(key), None
        links: List[str] = []
        failure = next((f"{reason}" + (f": {field}" if field else "")
                        for reason, field in omitted.values() if reason not in I.GAPS), None)
        windows = "reconciliation_all" not in omitted
        if failure is None and not {"joins", "selected_step"} & set(omitted):
            try:
                walks[key] = walked(s, key, links, windows)
                steps = len(walks[key].documents) - 1
            except MemoryError:
                raise
            except Exception as error:
                failure = _why(error)
        entries.append(dict(zip(names, (
            list(key), links,
            [len(s.digests[key]), sum(d in s.texts for d in s.digests[key])],
            [len(s.numbers.get(key, ())), sum(n in s.records for n in s.numbers.get(key, ()))],
            steps, True if steps is not None and windows else False if failure == AGREE else None,
            s.absent[key], failure), strict=True)))
    return s, entries, walks


def record_of(run: Run, entries: Sequence[Json]) -> Json:
    fields = run.protocol["records"]["check"]
    return dict(zip(fields, (
        "of every first loss that D1 gives under an S0 arm, up to its look k: the stored fields and "
        "their types, the joins, the links of its transactions, and its windows against its looks",
        list(entries), [{"key": x["key"], "kind": x["failure with its kind"]} for x in entries
                        if x["failure with its kind"] is not None]), strict=True))


def _guarded(compute: Callable[[Run], Json]) -> Callable[[Run], Json]:
    def told(run: Run) -> Json:
        try:
            return compute(run)
        except (I.Refused, MemoryError):
            raise
        except Exception as error:
            raise Failed(f"D8: {_why(error)}") from None
    return told


@_guarded
def readiness_of(run: Run) -> Json:
    return record_of(run, checked(run)[1])


def admitted(run: Run, entries: Sequence[Json]) -> None:
    """Refuse a score before the record of the readiness check, or on other files than it saw."""
    p = run.protocol
    name = I._pass(p, "d8_readiness")["records"]["check"]
    found = I.opened(run.root / I.LOGS / name)
    I._fields(p, "check", found)
    _, listed, failures = (found[x] for x in p["records"]["check"])
    require(failures == [], "D8: the readiness check found failures")
    require([set(x) for x in listed] == [set(x) for x in entries]
            and [x["key"] for x in listed] == [x["key"] for x in entries],
            "D8: a readiness record with a key outside its list")
    require(all(g in x["gaps"] for x, mine in zip(listed, entries) for g in mine["gaps"]),
            "D8: a defined gap that the readiness record does not name")
    require(found == json.loads(I.canonical(record_of(run, entries))),
            "D8: the readiness record is not that of these files")


# ── one first loss ──────────────────────────────────────────────────────────────────────────
#: A statement (a check of the deliverable), the key it is about, and whether it holds.
Held = Tuple[int, Tuple[Any, ...], bool]
Family = Callable[[str], bool]


def summed(windows: Sequence[Window]) -> Window:
    out: Counter[int] = Counter()
    for window in windows:
        out.update(window)
    return out


def split_at(ends: Sequence[int], windows: Sequence[Window], i: int) -> Tuple[Window, Window]:
    """POST and PREFIX. ALL is summed apart from them, so that the partition can fail."""
    at = list(zip(ends, windows, strict=True))
    return summed([w for end, w in at if end > i]), summed([w for end, w in at if end <= i])


def one_loss(s: Stored, key: Key, walk: Optional[Walk], factor: int, family: Family
             ) -> Tuple[Dict[str, List[Json]], List[Held]]:
    """The rows of a first loss by their level. What a gap takes away is null, and the row stays."""
    own, (unit, arm) = s.losses[key], key
    name: Json = {"unit": unit, "arm": arm}
    gaps = set(s.gaps(key))
    row: Json = {**name, "i_and_k": [own["i"], own["k"]], **dict.fromkeys((
        "number_of_steps", "crossings", "selected_step", "more_than_one_crossing",
        "class_on_POST", "first_crossing_on_POST", "records_in_ALL_and_POST")),
        "step_another_rule_would_have_taken": "U"}
    rows: Dict[str, List[Json]] = {"unit-arm": [row], "step": [], "crossing": [], "parameter": []}
    held: List[Held] = []
    counts: Dict[str, Window] = {}
    if walk is None:
        row["class_on_POST"] = s.indeterminate(key)
        return rows, held
    amount = "amount_coverage" not in gaps
    if walk.windows:
        ends = [x["end"] for x in s.arms[key]["looks"]]
        counts[ALL] = summed(walk.windows)
        counts[POST], prefix = split_at(ends, walk.windows, own["i"])
        held.append((2, key, all(
            counts[ALL].get(n, 0) == prefix.get(n, 0) + counts[POST].get(n, 0)
            for n in {*counts[ALL], *counts[POST], *prefix})))
        if amount:
            row["records_in_ALL_and_POST"] = [sum(counts[x].values()) for x in (ALL, POST)]

    documents, last = walk.documents, s.chains[key][-2:]
    held.append((3, key, tuple(walk.links) == LINKS and [
        sha256(x.encode()) for x in (documents[0], documents[-1])] == [
            x["record"]["document"] for x in last] and len(documents) - 1 == sum(
                type(b) is dict and b["kind"] == H.CHANGE for b in last[-1]["bodies"])))
    flags = [family(x) for x in documents]
    if not family(walk.at_i) or not flags[0] or flags[-1]:
        said = "a flag of D1 that the documents do not give"
        raise Failed(f"D8: {said}", [{"check": said, "key": list(key)}])
    crossings = [n for n in range(1, len(flags)) if flags[n - 1] and not flags[n]]
    chosen, first = crossings[-1], crossings[0]
    row.update({"number_of_steps": len(documents) - 1, "crossings": crossings,
                "selected_step": chosen, "more_than_one_crossing": len(crossings) > 1})

    face = Interface(json.loads(documents[0]))
    records = {n: face.record(s.records[n]) for n in counts.get(ALL, ())}
    read = [Document(x) for x in documents]
    prices = [face.price(x.model) for x in read]

    def compared(step: int, name: str) -> Tuple[List[int], int, str]:
        """The contradicted records before and after, the order and what decided it."""
        sides = []
        for n in (step, step - 1):
            found = read[n].read(records, counts[name])
            sides.append((found.contradicted, weight(found, read[n].model.priors, prices[n])))
        return [sides[1][0], sides[0][0]], *order(sides[0], sides[1], factor)

    trials = [{x: (d.by_use(records, counts[x]), d.read(records, counts[x]).trials)
               for x in (ALL, POST)} for d in read] if amount else []
    for step in range(1, len(documents)):
        made: Json = {**name, "step": step, **dict.fromkeys((
            "contradicted_before_and_after_on_ALL", "order_on_ALL", "price_before_and_after"))}
        if "reconciliation_all" not in gaps:
            wrong, sign, _ = compared(step, ALL)
            made.update({"contradicted_before_and_after_on_ALL": wrong, "order_on_ALL": sign,
                         "price_before_and_after": prices[step - 1:step + 1]})
            held.append((1, (*key, step), sign > 0))
        rows["step"].append(made)

        # beside each comparison: what either document declares, in both sets
        sides = {"before": step - 1, "after": step}
        for parameter in sorted({x for n in sides.values() for x in read[n].model.priors}):
            there = {side: n for side, n in sides.items() if parameter in read[n].model.priors}
            rows["parameter"].append({
                **name, "step": step, "parameter": parameter,
                "trials_at_each_use_in_ALL_and_POST": {side: {
                    use: {x: trials[n][x][0][parameter][use] for x in (ALL, POST)}
                    for use in read[n].uses()[parameter]} if side in there else NA
                    for side, n in sides.items()} if amount else None})
            if amount:
                held.append((4, (*key, step, parameter), all(
                    [sum(n) for n in zip([0, 0], *uses[parameter].values())]
                    == list(pooled[parameter])
                    for n in there.values() for uses, pooled in trials[n].values())))

    classes = {}
    for step in sorted({first, chosen}):
        made = {**name, "step": step, **dict.fromkeys((
            "contradicted_before_and_after_on_POST", "order_on_POST", "condition_that_decided"))}
        classes[step] = s.indeterminate(key)
        if "comparison_post" not in gaps:
            wrong, sign, decided = compared(step, POST)
            made.update({"contradicted_before_and_after_on_POST": wrong, "order_on_POST": sign,
                         "condition_that_decided": decided})
            classes[step] = QUALIFIES if sign > 0 else f"does not, by {decided}"
        rows["crossing"].append(made)
    row["class_on_POST"] = classes[chosen]
    row["first_crossing_on_POST"] = classes[first] if first != chosen else NA
    return rows, held


# ── the tables and the pass ─────────────────────────────────────────────────────────────────
def tables_of(p: Json, rows: Mapping[str, Sequence[Json]], coverage: Json) -> Json:
    """The cells of T8.1 to T8.5. T8.4 lists rows and has no denominator. A count over what a gap
    left open is null, and so is a denominator that the gap hides."""
    spec = {t["id"]: t for t in p["deliverables"]["D8"]["tables"]}
    made: Dict[str, List[Json]] = {name: [] for name in spec}

    def put(table: str, arm: str, row: str, column: str, value: Any, **more: Any) -> None:
        made[table].append({"arm": arm, "row": row, "column": column,
                            "over": spec[table]["over"][0], "value": value, **more})

    for arm in p["populations"]["D8"]["arms"]:
        mine = [r for r in rows["unit-arm"] if r["arm"] == arm]
        classes = [r["class_on_POST"] for r in mine]
        gaps = sorted(set(classes) - set(CLASSES)) or [INDETERMINATE]
        for name in (*CLASSES, *gaps):
            put("T8.1", arm, name, "first losses", classes.count(name), denominator=len(mine))
        put("T8.1", arm, "sum", "first losses", len(mine), denominator=len(mine))

        steps = [r for r in rows["step"] if r["arm"] == arm]
        known = all(r["number_of_steps"] is not None for r in mine)
        whole = known and all(r["order_on_ALL"] is not None for r in steps)
        number = len(steps) if known else None
        for column, value in (("steps", number), ("qualify on ALL", sum(
                r["order_on_ALL"] == 1 for r in steps) if whole else None)):
            put("T8.2", arm, spec["T8.2"]["rows"], column, value, denominator=number)

        flagged = [(r["first_crossing_on_POST"], r["class_on_POST"]) for r in mine
                   if r["more_than_one_crossing"]]
        names = (*CLASSES, *sorted({x for pair in flagged for x in pair} - set(CLASSES)))
        for one, last in itertools.product(names, names):
            put("T8.3", arm, f"first: {one}; last: {last}", "first losses",
                flagged.count((one, last)) if known else None,
                denominator=len(flagged) if known else None)

        for r in mine:
            at, unit = f"unit {r['unit']}", {"unit": r["unit"]}
            for n, name in enumerate((ALL, POST)):
                amounts = r["records_in_ALL_and_POST"]
                put("T8.4", arm, at, f"records in {name}", amounts and amounts[n], **unit)
            for x in rows["parameter"]:
                if (x["unit"], x["arm"], x["step"]) != (r["unit"], arm, r["selected_step"]):
                    continue
                for side, uses in (x["trials_at_each_use_in_ALL_and_POST"] or {}).items():
                    where = f"{x['parameter']}, {side}"
                    if not uses or uses == NA:
                        put("T8.4", arm, at, where, uses or "none", **unit)
                        continue
                    for use, name in itertools.product(uses, (ALL, POST)):
                        for n, what in enumerate(("successes", "failures")):
                            put("T8.4", arm, at, f"{where}, {use}, {name}, {what}",
                                uses[use][name][n], **unit)
    made["T8.5"] = coverage_cells(p, spec["T8.5"]["over"][0], coverage)
    return made


@_guarded
def d8_of(run: Run) -> Json:
    """The body of d8_rescore.json, when every check holds."""
    p = run.protocol
    s, entries, walks = checked(run)
    admitted(run, entries)
    true = str(s.protocol.get("true"))

    @functools.lru_cache(maxsize=None)
    def family(text: str) -> bool:
        return E.compare_families(s.texts[true], json.loads(text)).family
    rows: Dict[str, List[Json]] = {x["per"]: [] for x in p["deliverables"]["D8"]["rows"]
                                   if x["per"] != "population"}
    held: List[Held] = []
    for key in s.losses:
        made, holds = one_loss(s, key, walks.get(key), p["release_D8"]["factors"][key[1]], family)
        held += holds
        for level, more in made.items():
            rows[level] += more
    # the first losses are read from D1 again, and not from the keys that the rows were made from
    there = Counter((r["unit"], r["arm"], *r["i_and_k"]) for r in rows["unit-arm"])
    due = [(r["unit"], r["arm"], r["i"], r["k"]) for r in s.parents if r["k"] != NA]
    held += [(0, x[:2], there[x] == 1 and x in due) for x in dict.fromkeys([*due, *there])]
    checks = p["deliverables"]["D8"]["checks"]
    bad = [{"check": checks[n], "key": list(key)} for n, key, holds in held if not holds]
    if bad:
        raise Failed("D8: what does not hold: " + "; ".join(
            dict.fromkeys(str(x["check"]) for x in bad)), bad)
    for arm in p["populations"]["D8"]["arms"]:
        lost = sum(key[1] == arm for key in s.losses)
        rows["factor"].append({
            "arm": arm, "first_losses": lost,
            "units_at_risk": sum(r["at_risk"] for r in s.parents if r["arm"] == arm),
            "empty_factor": NA if lost else "no first loss"})
    return {"rows": rows, "coverage": s.coverage, "tables": tables_of(p, rows, s.coverage),
            "checks": [{"check": x, "compared": sum(n == m for m, _, _ in held), "failed": 0}
                       for n, x in enumerate(checks)]}


# ── the constructed input ───────────────────────────────────────────────────────────────────
PRESS = "Press/outcome"
SOFT = LiftedLiteral(Predicate(PredicateName("soft"), ("x",)))
LIT_J = LiftedLiteral(Predicate(PredicateName("lit"), ("j",)))
OF_I, OF_J = ParameterEquals("x", "i"), ParameterEquals("x", "j")
#: The records, by number. 'Press(x)' lights an item or not; that the item j is soft is a state of
#: the interface that no document reaches.
_I, _J, _SI, _SJ = ["lit", ["i"]], ["lit", ["j"]], ["soft", ["i"]], ["soft", ["j"]]
LINES: Sequence[List[Any]] = (
    ["initial", []], ["initial", [_SI]],
    ["step", [], "Press(i)", [_I], ["lo"]], ["step", [], "Press(i)", [], ["lo"]],         # 2, 3
    ["step", [], "Press(j)", [_J], ["lo"]],                                               # 4
    ["step", [_SI], "Press(i)", [_I, _SI], ["lo"]],                                       # 5
    ["step", [_SJ], "Press(j)", [_SJ], ["lo"]],                                           # 6
    ["step", [_J], "Press(i)", [_J], ["lo"]],                                             # 7
    ["step", [], "Press(j)", [], ["lo"]], ["step", [_SJ], "Press(i)", [_I, _SJ], ["lo"]])  # 8, 9
#: A step: the operations at a head.
Step = Callable[[H.Projection], Sequence[Any]]


def split(atom: Any, value: Any, case: int = -1) -> Step:
    return lambda head: (SplitCase(PRESS, head.lineage.ids(PRESS)[case], atom, value),)


def learned(case: int, name: str) -> Step:
    """A case with a new parameter: lit or not."""
    return lambda head: (AddParameter(name, NEW_PRIOR), SetDistribution(
        PRESS, head.lineage.ids(PRESS)[case], Bernoulli(name, "up", "down")))


def narrow(case: int, atom: Any) -> Step:
    return lambda head: (NarrowCase(PRESS, head.lineage.ids(PRESS)[case], atom),)


#: From 'always lights' to the true document: what is soft lights, the rest may.
RECOVER = [learned(-1, "learned_1"), split(SOFT, Deterministic("up"))]
BREAK = split(OF_J, Deterministic("up"))
#: A course: the looks up to the end, each with its end, its steps and its records with their
#: counts, and a stage when it failed. With it its first recovery and its first loss.
Course = Tuple[int, int, Sequence[Tuple[Any, ...]]]
COURSES: Mapping[Key, Course] = {
    # one step, and a failed look in the stretch. Without the prefix it does not qualify
    (0, "S0"): (20, 40, (
        (10, [], [[0, 9], [3, 5]]), (20, RECOVER, [[1, 10], [3, 15], [4, 1]]),
        (30, [], [[0, 10], [3, 4]], "solve"), (40, [BREAK], [[3, 6], [4, 1]]), (80, [], [[2, 1]]))),
    # two steps, of which the first breaks the family; both are priced from the document at 20
    (1, "S0"): (20, 40, (
        (10, [], [[0, 10]]), (20, RECOVER, [[1, 10]]),
        (40, [BREAK, split(LIT_J, Deterministic("down"))], [[2, 10], [4, 10], [7, 10]]))),
    # a tie at the factor 100 on the later records
    (1, "S0-100"): (20, 40, (
        (20, RECOVER, [[0, 20], [3, 1]]), (40, [BREAK], [[3, 798], [4, 1]]))),
    # three steps: the family is broken, comes back, and is broken again
    (2, "S0"): (20, 80, (
        (10, [], [[1, 10]]), (20, RECOVER, [[1, 10], [3, 20], [4, 1]]),
        (80, [learned(0, "learned_2"), split(OF_I, Deterministic("up"), 0), BREAK],
         [[3, 10], [4, 1], [5, 10], [6, 10]])))}


def recorded(key: Key, course: Course, start: Json, texts: Dict[str, Json]) -> Tuple[Json, Any]:
    """What the writer stores of a course: the row of the unit-arm, and its transactions."""
    bench, name = H.Bench(start), {"unit": key[0], "arm": key[1]}
    made: List[Json] = []
    looks: List[Json] = []
    log: H.Log = ()
    episodes = 0

    def deploy(bodies: List[Any]) -> None:
        head, last = bench.project(log), made[-1]["receipt"] if made else None
        root = before = last["root"] if last else EMPTY_ROOT
        bodies = [x if last is None or type(x) is str else {
            **x, "previous_deployment": last["deployment"], "previous_root": root} for x in bodies]
        named = [x if type(x) is str else sha256(canonical(x)) for x in bodies]
        for digest in named:
            root = sha256(bytes.fromhex(root) + bytes.fromhex(digest))
        record: Json = {
            **dict.fromkeys(_DEPLOYMENT_KEYS, "constructed"), "document": head.document(),
            "lineage": head.to_json(), "log_root": root, "parent": last and last["deployment"],
            "restores": None}
        kept = dict(record)
        for x in ("document", "lineage"):
            kept[x] = sha256(canonical(record[x]))
            texts[kept[x]] = record[x]
        made.append({**name, "bodies": bodies, "record": kept, "receipt": {
            "sequence": len(made) + 1, "previous_receipt": last and sha256(canonical(last)),
            "previous_root": before, "root": root, "events": named,
            "deployment": sha256(canonical(record))}})

    deploy([])
    for look, (end, steps, window, *stage) in enumerate(course[2]):
        episodes += sum(n for i, n in window if LINES[i][0] == "initial")
        bodies: List[Any] = []
        for step in steps:
            head = bench.project(log)
            operations = tuple(step(head))
            events = (H.Event(len(log), H.CHANGE, look, episodes, **H.stated(
                head, HISTORICAL, operations, apply(head.lineage, operations))),
                H.Event(len(log) + 1, H.STATUS, look, episodes, refers=len(log),
                        status=H.PERMANENT))
            log += events
            bodies += [e.to_json() for e in events]
        if not stage:
            deploy([*bodies, sha256(f"the look at {end}".encode())])
        looks.append({"end": end, "failed": f"{stage[0]}: no" if stage else None,
                      "stage": stage[0] if stage else None, "sequence": len(made)})
    return {**name, "looks": looks, "evidence": [x[2] for x in course[2]]}, made


def documents() -> Tuple[Json, Json]:
    """The start and the true document, on the toy of T13."""
    from tests.test_t13_score import atom, one, toy, two
    nothing: List[Json] = []
    lo, prior = [(nothing, one("lo"))], {"h": ("1", "1")}
    return (toy([([], one("up"))], lo, prior, "h"),
            toy([([atom("soft", "x")], one("up")), ([], two("p", "up", "down"))], lo,
                {**prior, "p": ("1", "1")}, "h"))


def constructed_set(courses: Mapping[Key, Course] = COURSES) -> Json:
    """A value for every file of the pass, by its key, and the rows of D1. Two more units are at
    risk under S0-1000 and none under S0-10000."""
    p, (start, true) = I.load(), documents()
    texts = {sha256(canonical(x)): x for x in (start, true)}
    first, second = texts
    final = I.constructed_set()[PROTOCOL]
    final.update(format=V.RAW_FORMAT, true=second)
    for x in final["starts"].values():
        x["document"] = first
    made = [recorded(key, course, start, texts) for key, course in courses.items()]
    rows = []
    for u in range(p["populations"]["D1"]["factors"]["units"]):
        for arm in p["populations"]["D1"]["arms"]:
            i, k, looks = courses.get((u, arm), (NA, NA, ()))
            rows.append({"unit": u, "arm": arm, "i": i, "k": k, "look_ends": [x[0] for x in looks],
                         "at_risk": k != NA or arm == "S0-1000" and u < 2})
    other = {"unit": 740, "arm": "S0"}           # a row of which nothing but its key is read
    return {
        PROTOCOL: final, ARMS: [other, *(row for row, _ in made)],
        MADE: [other, *(x for _, chain in made for x in chain)],
        TEXTS: [{"digest": "0" * 64}, *({"digest": d, "text": t} for d, t in texts.items())],
        RECORDS: [*LINES, None], "D1": {"header": {}, "body": {"rows": {"unit-arm": rows}}}}


def constructed_run(folder: Path, key: str) -> Run:
    p = I.load()
    return Run(p, key, folder, {**{i["path"]: None for i in p["inputs"]}, I.HOLDS["D1"]: None})


def write_constructed(folder: Path, files: Any = None) -> None:
    files = files or constructed_set()
    I.write_constructed(folder, files)
    path = folder / I.HOLDS["D1"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(I.canonical(files["D1"]))


def write_constructed_d8(folder: Path, files: Any = None) -> None:
    """The same, with the record of a readiness check on these files."""
    write_constructed(folder, files)
    name = I._pass(I.load(), "d8_readiness")["records"]["check"]
    (folder / I.LOGS).mkdir(parents=True, exist_ok=True)
    (folder / I.LOGS / name).write_bytes(I.canonical(
        readiness_of(constructed_run(folder, "d8_readiness"))))


WORKS: Mapping[str, Work] = {
    "d8_readiness": Work(readiness_of, write_constructed, "thirty minutes"),
    "d8": Work(d8_of, write_constructed_d8, "thirty minutes")}

if __name__ == "__main__":
    I.main(WORKS, __file__)
