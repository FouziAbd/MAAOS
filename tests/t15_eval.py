"""Phase T15 evaluation: what an episode returned, what a deployed model is worth against the true
one, and the gate items (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 11, 12 and 14, subtask S7b.
It reads the true document; no learner calls it. Of a learner it reads the deployed documents, the
form of the changes in the event log, and the traces.

    Rules, attempts_of, episode_return   decision 11: the return of an episode from its trace
    encode, decode                       the attempts of an episode as a short text
    Truth, Look, Course                  14.1: the measures of a deployed model, of a unit
    Prediction                           14.2: the prospective predictor on held-out records
    RawWriter, RawRun                    the raw files of a run, written and read
    measure, evaluate                    raw files -> metrics; metrics -> the items of the gate

The attempts of an evaluation episode. A letter per attempt, by the place of the skill among the
skills of the document in sorted order: a small letter, or a capital when the backend refused it,
followed by `*` when the attempt reached the goal. An attempt that a fault hid is not known to be
refused and is written small. An attempt the loop itself stopped before the backend is not written:
it would cost the step reward, which is what the completion charge takes for the same step.

The structure view. A dependency or an effect is an edge of `pomdp.structure.edge_set` (ADR T11,
decision 1) over the states the true document reaches and every well-typed ground call, the calls
included that the true document does not have. The view reads the meaning of a document, so a
removal can itself give the start an edge the true document lacks. `Look.incorrect` is the measure
as 14.1 defines it and is the one item 8 uses; `Look.introduced` counts the incorrect edges that
the start does not have either, and is reported beside it.
"""
from __future__ import annotations

import collections
import gzip
import itertools
import json
import math
import string
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    Callable,
    Counter,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pomdp.deployment import Transaction, canonical, sha256
from pomdp.fit import Episode
from pomdp.generation import accept, canonical_key
from pomdp.ground import Grounding, State
from pomdp.patch import LOAD_STAMP
from pomdp.store import RecordedEpisode
from pomdp.structure import EdgeSet, edge_set
from tests import t13_eval as E
from tests import t15_stats as T

Json = Dict[str, Any]
#: The kind of the body that records a look (`pomdp.session.LOOK`).
LOOK = "look"
#: The class the backend gives an attempt it refused before any transition.
REFUSED = "rejected_before_transition"


# ── 1. the return of an episode (decision 11) ───────────────────────────────────────────────
@dataclass(frozen=True)
class Attempt:
    """One attempted call: its skill, whether the backend refused it, and whether it led from a
    state that is not a goal state to one that is."""
    skill: str
    refused: bool
    arrived: bool


@dataclass(frozen=True)
class Rules:
    """The reward rule of the problem block, which every document of a unit shares."""
    step: Fraction
    goal: Fraction
    skills: Mapping[str, Fraction]
    discount: Fraction
    budget: int
    goal_literals: FrozenSet[Tuple[str, Tuple[str, ...]]]
    letters: Tuple[str, ...]

    @staticmethod
    def of(document: Mapping[str, Any], budget: int) -> "Rules":
        domain, problem = accept(document, LOAD_STAMP)
        names = tuple(sorted(str(s.name) for s in domain.skills))
        if len(names) > len(string.ascii_lowercase):
            raise ValueError("more skills than letters")
        return Rules(problem.rewards.step, problem.rewards.goal, dict(problem.rewards.skills),
                     problem.discount, budget, frozenset(
                         (str(p.name), tuple(p.args)) for p in problem.goal), names)

    def is_goal(self, state: State) -> bool:
        return self.goal_literals <= state


def attempts_of(rules: Rules, episode: RecordedEpisode) -> Tuple[Attempt, ...]:
    """What an episode attempted, from the typed results and the full states of its trace. The
    attempt of a class-B fault is one of them; its arrival counts when its state was read."""
    def attempt(call: str, pre: State, post: Optional[State], refused: bool) -> Attempt:
        return Attempt(call.split("(")[0], refused, post is not None and rules.is_goal(post)
                       and not rules.is_goal(pre))
    out = [attempt(s.call, s.pre, s.post, s.failure == REFUSED) for s in episode.steps]
    if episode.censored is not None:
        c = episode.censored
        out.append(attempt(c.call, c.pre, c.post, False))
    return tuple(out)


def episode_return(rules: Rules, attempts: Sequence[Attempt]) -> Fraction:
    """The discounted return: the step reward of every attempt; the skill's and the goal's of one
    the backend did not refuse; and, without the goal, the step reward of every step left."""
    if len(attempts) > rules.budget:
        raise ValueError(f"{len(attempts)} attempts in a budget of {rules.budget}")
    total, weight, arrived = Fraction(0), Fraction(1), False
    for a in attempts:
        reward = rules.step
        if not a.refused:
            reward += rules.skills.get(a.skill, Fraction(0)) + (rules.goal if a.arrived else 0)
        total += weight * reward
        weight *= rules.discount
        arrived = arrived or a.arrived
    if not arrived:
        total += rules.step * (weight - rules.discount ** rules.budget) / (1 - rules.discount)
    return total


def encode(rules: Rules, attempts: Iterable[Attempt]) -> str:
    out = ""
    for a in attempts:
        letter = string.ascii_lowercase[rules.letters.index(a.skill)]
        out += (letter.upper() if a.refused else letter) + ("*" if a.arrived else "")
    return out


def decode(rules: Rules, text: str) -> Tuple[Attempt, ...]:
    out: List[Attempt] = []
    for c in text:
        if c == "*":
            out[-1] = Attempt(out[-1].skill, out[-1].refused, True)
        else:
            out.append(Attempt(rules.letters[string.ascii_lowercase.index(c.lower())],
                               c.isupper(), False))
    return tuple(out)


# ── 2. a deployed model against the true document (14.1) ────────────────────────────────────
@dataclass(frozen=True)
class Look:
    """A deployed model. `incorrect`: its edges that the true document does not have; `introduced`:
    those of them that the start does not have either; `distance`: the edges missing or added
    against the true document; `extra`: the declared parameters that the comparison does not match
    to one of the true document, None when the two are not equal in meaning."""
    recovered: bool
    incorrect: int
    introduced: int
    distance: int
    progress: bool
    extra: Optional[int]


class Truth:
    """The true document of a domain and what is computed once against it."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document
        self.states = E.reachable_states(document)
        self.calls = tuple(a.name for a in E.typed_calls(Grounding(*accept(document, LOAD_STAMP))))
        self._edges: Dict[str, EdgeSet] = {}
        self._families: Dict[str, E.FamilyComparison] = {}
        self.edges = self.edges_of(document)

    def edges_of(self, document: Mapping[str, Any]) -> EdgeSet:
        key = canonical_key(document)
        if key not in self._edges:
            self._edges[key] = edge_set(*accept(document, LOAD_STAMP), self.states, self.calls)
        return self._edges[key]

    def family(self, document: Mapping[str, Any]) -> E.FamilyComparison:
        key = canonical_key(document)
        if key not in self._families:
            self._families[key] = E.compare_families(self.document, document)
        return self._families[key]

    def look(self, start: Mapping[str, Any], deployed: Mapping[str, Any]) -> Look:
        edges, before = self.edges_of(deployed), self.edges_of(start)
        family = self.family(deployed)
        extra = None
        if family.matching is not None:
            matched = {name for _, name, _ in family.matching}
            extra = len({p["name"] for p in deployed["domain"]["parameters"]} - matched)
        distance = len(edges ^ self.edges)
        return Look(family.family, len(edges - self.edges), len(edges - self.edges - before),
                    distance, not family.family and distance < len(before ^ self.edges), extra)


@dataclass(frozen=True)
class Course:
    """A unit under one arm, look by look: `ends` are the numbers of episodes at its looks."""
    ends: Tuple[int, ...]
    looks: Tuple[Look, ...]

    @property
    def recovered(self) -> bool:
        """At the horizon."""
        return self.looks[-1].recovered

    @property
    def first_recovery(self) -> Optional[int]:
        return next((e for e, x in zip(self.ends, self.looks) if x.recovered), None)

    @property
    def restricted_time(self) -> int:
        """min(first recovery, horizon); a unit that has not recovered counts the horizon, the
        episodes at its last look."""
        found = self.first_recovery
        return self.ends[-1] if found is None else found

    @property
    def follow_up(self) -> Optional[int]:
        """The episodes after the first recovery."""
        found = self.first_recovery
        return None if found is None else self.ends[-1] - found

    @property
    def at_risk(self) -> bool:
        """Recovered at a look before the last."""
        return any(x.recovered for x in self.looks[:-1])

    @property
    def relapses(self) -> Tuple[int, ...]:
        """The looks at which a recovered unit deploys a model that is not."""
        return tuple(e for e, x, y in zip(self.ends[1:], self.looks, self.looks[1:])
                     if x.recovered and not y.recovered)

    @property
    def ever_incorrect(self) -> bool:
        return any(x.incorrect for x in self.looks)

    @property
    def ever_introduced(self) -> bool:
        return any(x.introduced for x in self.looks)


def exact_interval(k: int, n: int, tail: float = 0.025) -> Tuple[float, float]:
    """The exact two-sided interval of a share: the ends at which the count seen, or one further
    out, has probability `tail`."""
    if not 0 <= k <= n or n == 0:
        raise ValueError(f"{k} of {n}")

    def at_most(j: int, p: float) -> float:
        return math.fsum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(j + 1))

    def where(falls: Callable[[float], bool]) -> float:
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (low, middle) if falls(middle) else (middle, high)
        return (low + high) / 2
    return (0.0 if k == 0 else where(lambda p: 1 - at_most(k - 1, p) >= tail),
            1.0 if k == n else where(lambda p: at_most(k, p) <= tail))


# ── 3. held-out prediction (14.2) ───────────────────────────────────────────────────────────
Records = Counter[E.Record]


def records_of(document: Mapping[str, Any], episodes: Iterable[Episode]) -> Records:
    """The records of a set of episodes. Only the interface of the document is read."""
    return E.records_of(document, episodes)


class Prediction:
    """The prospective predictor of a document after `learned`: every parameter starts from its
    declared prior and the counts of the records the document can explain. No price of structure
    is in it."""

    def __init__(self, document: Mapping[str, Any], learned: Mapping[E.Record, int]) -> None:
        self._model = E.RecordModel(document)
        used = self._exponents(learned)[0]
        self._start = {name: (Fraction(a) + used[name][0], Fraction(b) + used[name][1])
                       for name, (a, b) in self._model.priors.items()}

    def _exponents(self, records: Mapping[E.Record, int]
                   ) -> Tuple[Dict[str, List[int]], int]:
        """Successes and failures of each parameter on the records that are possible, and the
        number of records that are not."""
        found = {name: [0, 0] for name in self._model.priors}
        impossible = 0
        for record, count in records.items():
            monomial = self._model(record)
            if monomial is None:
                impossible += count
                continue
            for name, successes, failures in monomial:
                found[name][0] += successes * count
                found[name][1] += failures * count
        return found, impossible

    def impossible(self, record: E.Record) -> bool:
        return self._model(record) is None

    def _joint(self, exponents: Mapping[str, Sequence[int]]) -> Fraction:
        top = bottom = 1
        for name, (u, v) in exponents.items():
            a, b = self._start[name]
            for base, count in ((a, u), (b, v)):
                for i in range(count):
                    top *= base.numerator + i * base.denominator
                    bottom *= base.denominator
            total = a + b
            for i in range(u + v):
                bottom *= total.numerator + i * total.denominator
                top *= total.denominator
        return Fraction(top, bottom)

    def score(self, held: Mapping[E.Record, int]) -> Fraction:
        """The probability of the held-out records; 0 when one of them is impossible."""
        exponents, impossible = self._exponents(held)
        return Fraction(0) if impossible else self._joint(exponents)

    def log_score(self, held: Mapping[E.Record, int]) -> float:
        """The logarithm of the probability of the records, all of them possible."""
        p = self.score(held)
        return math.log(p.numerator) - math.log(p.denominator)


@dataclass(frozen=True)
class HeldOut:
    """Two arms on one held-out set. `better` is +1, 0 or -1 as the first scores above, equal to
    or below the second; two zeros are a tie. `log_mean`: the mean log probability per record over
    the records that neither makes impossible, None when there is none."""
    better: int
    impossible: Tuple[int, int]
    log_mean: Tuple[Optional[float], Optional[float]]

    @staticmethod
    def of(first: Prediction, second: Prediction, held: Mapping[E.Record, int]) -> "HeldOut":
        x, y = first.score(held), second.score(held)
        shared = {r: n for r, n in held.items() if not (first.impossible(r)
                                                        or second.impossible(r))}
        size = sum(shared.values())
        a, b = ((p.log_score(shared) / size if size else None) for p in (first, second))
        lost = tuple(sum(n for r, n in held.items() if p.impossible(r)) for p in (first, second))
        return HeldOut((x > y) - (x < y), (lost[0], lost[1]), (a, b))


# ── 4. the raw files of a run ───────────────────────────────────────────────────────────────
#: name -> whether it holds one JSON value per line. `open_loop` is there for a set with one.
RAW_FILES = {"protocol.json": False, "texts.jsonl": True, "records.jsonl": True,
             "unit_arms.jsonl": True, "deployments.jsonl": True, "held_out.jsonl": True,
             "open_loop.jsonl": True}


def write_json(path: Path, value: Any, lines: bool) -> None:
    """Canonical JSON; a name that ends in `.gz` is compressed without a time or a name in it."""
    rows = value if lines else [value]
    data = b"".join(canonical(r) + b"\n" for r in rows)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def read_json(folder: Path, name: str, lines: bool) -> Any:
    packed = folder / f"{name}.gz"
    data = gzip.decompress(packed.read_bytes()) if packed.exists() else (folder / name).read_bytes()
    rows = [json.loads(row) for row in data.splitlines()]
    return rows if lines else rows[0]


def record_json(record: E.Record) -> List[Any]:
    def state(s: State) -> List[Any]:
        return [[name, list(args)] for name, args in sorted(s)]
    if record[0] == "initial":
        return ["initial", state(record[1])]
    _, pre, call, post, symbols = record
    return ["step", state(pre), call, state(post), list(symbols)]


def record_from_json(data: Sequence[Any]) -> E.Record:
    def state(s: Any) -> State:
        return frozenset((name, tuple(args)) for name, args in s)
    if data[0] == "initial":
        return ("initial", state(data[1]))
    return ("step", state(data[1]), data[2], state(data[3]), tuple(data[4]))


@dataclass
class RawRun:
    """The raw files, read.

    protocol     {"set", "true": digest, "budget", "looks", "evaluation": {end: episodes},
                 "held_out": episodes, "starts": {id: {"stratum", "gated", "relevant", "null",
                 "document": digest}}, "units": [{"unit", "start", "stream", "arms"}],
                 "selection": {"starts", "units", "confirmatory"}, "open_loop": units}
    texts        digest -> a document or a lineage, as JSON
    records      the distinct records, by number
    unit_arms    one row per unit and arm: "complete", "fault_affected", "looks" [{"end",
                 "sequence", "failed"}], the sequence being that of the deployment in force after
                 the look; "episodes" [[sequence, tables, policy, count], ...] as the loop
                 reported them,
                 "evaluations" [{"end", "sequence", "tables", "policy", "first", "traces"}],
                 "evidence" [[record, count], ...]
    deployments  one row per deployment: "unit", "arm", "receipt", "bodies", and "record", the
                 record with its document and its lineage replaced by the digests of their
                 texts. The bodies are those of the events of its look; the last one, the record
                 of the look itself, may be given by its digest
    held_out     one row per unit: "unit", "records" [[record, count], ...]
    open_loop    one row per unit: "model", "stream", "refused", "changes"
    """
    protocol: Json
    texts: Dict[str, Json]
    records: List[E.Record]
    unit_arms: List[Json]
    deployments: List[Json]
    held_out: Dict[int, List[Tuple[int, int]]]
    open_loop: List[Json]

    @staticmethod
    def load(folder: Path) -> "RawRun":
        got = {name: read_json(folder, name, lines) for name, lines in RAW_FILES.items()}
        return RawRun(got["protocol.json"], {r["digest"]: r["text"] for r in got["texts.jsonl"]},
                      [record_from_json(r) for r in got["records.jsonl"]],
                      got["unit_arms.jsonl"], got["deployments.jsonl"],
                      {r["unit"]: r["records"] for r in got["held_out.jsonl"]},
                      got["open_loop.jsonl"])

    def counts(self, rows: Iterable[Sequence[int]]) -> Records:
        return collections.Counter({self.records[i]: n for i, n in rows})


class RawWriter:
    """Collects the raw rows of a run and writes them. Units are added in the order of the
    protocol, so the same run gives the same bytes."""

    def __init__(self, protocol: Json, documents: Iterable[Mapping[str, Any]] = ()) -> None:
        self.protocol = protocol
        self._texts: Dict[str, Any] = {}
        self._records: Dict[E.Record, int] = {}
        self._rows: Dict[str, List[Any]] = {n: [] for n, lines in RAW_FILES.items() if lines}
        for document in documents:
            self.text(document)

    def text(self, value: Any) -> str:
        """Keep a text once and name it by its digest."""
        digest = sha256(canonical(value))
        self._texts[digest] = value
        return digest

    def _counts(self, records: Mapping[E.Record, int]) -> List[List[int]]:
        ordered = sorted(records, key=lambda r: json.dumps(record_json(r)))
        return [[self._records.setdefault(r, len(self._records)), records[r]] for r in ordered]

    def unit(self, unit: int, arm: str, *, transactions: Sequence[Transaction],
             failed: Sequence[Mapping[str, Any]], episodes: Sequence[Tuple[int, str, str]],
             evaluations: Sequence[Json], evidence: Mapping[E.Record, int], complete: bool,
             fault_affected: bool) -> None:
        """One unit under one arm: its committed transactions, the failed looks of its journal,
        and for every learning episode the deployment the loop reported."""
        looks = [{"end": f["end"], "failed": f["reason"]} for f in failed if f["look"] is not None]
        for t in transactions:
            bodies, record = list(t.events()), t.deployment.to_json()
            looks += [{"end": b["end"], "failed": None} for b in bodies if b["kind"] == LOOK]
            self._rows["deployments.jsonl"].append({
                "unit": unit, "arm": arm, "receipt": t.receipt.to_json(),
                "bodies": [b if is_event(b) else sha256(canonical(b)) for b in bodies],
                "record": {**record, "document": self.text(record["document"]),
                           "lineage": self.text(record["lineage"])}})
        looks.sort(key=lambda k: k["end"])
        sequence = 1
        for k in looks:
            sequence += k["failed"] is None
            k["sequence"] = sequence
        self._rows["unit_arms.jsonl"].append({
            "unit": unit, "arm": arm, "complete": complete, "fault_affected": fault_affected,
            "looks": looks, "evaluations": list(evaluations), "evidence": self._counts(evidence),
            "episodes": [[*key, len(list(same))] for key, same in itertools.groupby(episodes)]})

    def held_out(self, unit: int, records: Mapping[E.Record, int]) -> None:
        self._rows["held_out.jsonl"].append({"unit": unit, "records": self._counts(records)})

    def open_loop(self, model: str, stream: int, refused: bool, changes: Sequence[Any]) -> None:
        self._rows["open_loop.jsonl"].append({"model": model, "stream": stream,
                                              "refused": refused, "changes": list(changes)})

    def write(self, folder: Path, packed: bool = False) -> None:
        self._rows["texts.jsonl"] = [{"digest": d, "text": self._texts[d]}
                                     for d in sorted(self._texts)]
        self._rows["records.jsonl"] = [record_json(r) for r in self._records]
        for name, lines in RAW_FILES.items():
            write_json(folder / (name + (".gz" if packed and lines else "")),
                       self._rows[name] if lines else self.protocol, lines)


# ── 5. metrics ──────────────────────────────────────────────────────────────────────────────
def is_event(body: Any) -> bool:
    """An event of the log, and not the record of a look."""
    return isinstance(body, dict) and body["kind"] != LOOK


def measure(run: RawRun, *, pair: Tuple[str, str] = ("S1", "P")) -> Tuple[List[Json], List[Json]]:
    """Every unit and arm at every look, and the held-out comparison of `pair` for every unit that
    has both arms. Returns are exact fractions."""
    truth = Truth(run.texts[run.protocol["true"]])
    rules, horizon = Rules.of(truth.document, run.protocol["budget"]), run.protocol["looks"][-1]
    memo: Dict[str, Fraction] = {}
    seen: Dict[Tuple[str, str], Look] = {}

    def value(trace: str) -> Fraction:
        if trace not in memo:
            memo[trace] = episode_return(rules, decode(rules, trace))
        return memo[trace]

    def look(start: str, deployed: str) -> Look:
        if (start, deployed) not in seen:
            seen[start, deployed] = truth.look(run.texts[start], run.texts[deployed])
        return seen[start, deployed]
    units = {u["unit"]: u for u in run.protocol["units"]}
    document = {(d["unit"], d["arm"], d["receipt"]["sequence"]): d["record"]["document"]
                for d in run.deployments}
    # Any structural change that was deployed: forced or tested, provisional or rolled back.
    changed = {(d["unit"], d["arm"]) for d in run.deployments if any(map(is_event, d["bodies"]))}
    rows: List[Json] = []
    predictions: Dict[Tuple[int, str], Tuple[str, Records]] = {}
    for x in run.unit_arms:
        unit, arm = x["unit"], x["arm"]
        start = run.protocol["starts"][units[unit]["start"]]["document"]
        row: Json = {"unit": unit, "arm": arm, "start": units[unit]["start"],
                     "stream": units[unit]["stream"], "complete": x["complete"],
                     "fault_affected": x["fault_affected"], "changed": (unit, arm) in changed}
        returned = {e["end"]: sum(map(value, e["traces"]), Fraction(0)) / len(e["traces"])
                    for e in x["evaluations"]}
        # An arm without looks has the deployment it began with at every scheduled one.
        looks = x["looks"] or [{"end": e, "sequence": 1} for e in run.protocol["looks"]]
        course = Course(tuple(k["end"] for k in looks), tuple(
            look(start, document[unit, arm, k["sequence"]]) for k in looks))
        row["looks"] = [{"end": k["end"], "recovered": y.recovered, "incorrect": y.incorrect,
                         "introduced": y.introduced, "distance": y.distance,
                         "progress": y.progress, "extra": y.extra,
                         "return": str(returned[k["end"]]) if k["end"] in returned else None}
                        for k, y in zip(looks, course.looks)]
        row.update(recovered=course.recovered, first_recovery=course.first_recovery,
                   restricted_time=course.restricted_time, follow_up=course.follow_up,
                   at_risk=course.at_risk, relapses=list(course.relapses),
                   ever_incorrect=course.ever_incorrect, ever_introduced=course.ever_introduced,
                   horizon_return=str(returned[horizon]) if horizon in returned else None)
        rows.append(row)
        if arm in pair:
            predictions[unit, arm] = (document[unit, arm, looks[-1]["sequence"]],
                                      run.counts(x["evidence"]))
    held: List[Json] = []
    for unit in sorted(run.held_out):
        if all((unit, arm) in predictions for arm in pair):
            first, second = (Prediction(run.texts[d], learned) for d, learned in
                             (predictions[unit, arm] for arm in pair))
            found = HeldOut.of(first, second, run.counts(run.held_out[unit]))
            held.append({"unit": unit, "better": found.better,
                         "impossible": list(found.impossible), "log_mean": list(found.log_mean)})
    return rows, held


# ── 6. the items of the gate (14.3) ─────────────────────────────────────────────────────────
#: item -> (first arm, second arm, the value of a unit, the strata, only planning-relevant starts)
PAIRED: Dict[str, Tuple[str, str, str, Tuple[str, ...], bool]] = {
    "4": ("S1", "P", "horizon_return", ("E",), True),
    "5": ("S1", "S0", "horizon_return", ("E", "B"), False),
    "6": ("S1", "START", "horizon_return", ("E", "B", "O"), False),
    "7": ("S1", "S0", "recovered", ("E",), False),
    "8": ("S1", "S0", "ever_incorrect", ("E", "B", "O"), False),
    "9": ("S1", "P", "better", ("E", "B", "O"), False),
    "11a": ("H1", "S1h", "horizon_return", ("E", "B", "O"), False),
    "11b": ("H1", "S1h", "restricted_time", ("E",), False),
    "12": ("S1", "P", "horizon_return", ("B",), True),
}
MET, MISSED, NOT_EVALUABLE = "met", "missed", "not evaluable"
#: The most units with an event that items 1, 2 and 3 allow, at their registered sizes.
NULL_LIMITS = {"1": (200, 4), "2": (200, 4), "3": (1_000, 38)}


def differences(protocol: Json, rows: Sequence[Json], held: Sequence[Json], item: str
                ) -> Tuple[List[str], List[List[Fraction]], int]:
    """The paired differences of an item, start by start in the order of their identifiers and
    unit by unit; and the units left out because an arm of theirs is incomplete. A start without a
    pair keeps its place, empty."""
    first, second, name, strata, relevant = PAIRED[item]
    chosen = [s for s, x in sorted(protocol["starts"].items()) if x["gated"]
              and x["stratum"] in strata and (x["relevant"] or not relevant)]
    found = {(r["unit"], r["arm"]): r for r in rows}
    better = {h["unit"]: h["better"] for h in held}
    out: Dict[str, List[Fraction]] = {s: [] for s in chosen}
    listed: Dict[str, int] = {s: 0 for s in chosen}
    incomplete = 0
    for u in sorted(protocol["units"], key=lambda u: u["unit"]):
        if u["start"] not in out or not {first, second} <= set(u["arms"]):
            continue
        listed[u["start"]] += 1
        x, y = found.get((u["unit"], first)), found.get((u["unit"], second))
        if x is None or y is None or not (x["complete"] and y["complete"]):
            incomplete += 1
        elif name == "better":
            out[u["start"]].append(Fraction(better[u["unit"]]))
        else:
            out[u["start"]].append(Fraction(x[name]) - Fraction(y[name]))
    # A start whose units were not run with these arms is not of the population of the item.
    chosen = [s for s in chosen if listed[s]]
    return chosen, [out[s] for s in chosen], incomplete


def outcome_json(outcome: T.Outcome, starts: Sequence[str], units: Sequence[int],
                 incomplete: int) -> Json:
    out: Json = {"starts": list(starts), "units": list(units), "incomplete": incomplete,
                 "not_evaluable": outcome.not_evaluable, "tails": list(outcome.tails),
                 "estimate": None if outcome.estimate is None else str(outcome.estimate),
                 "t": outcome.t, "p": None if outcome.p is None else str(outcome.p)}
    if outcome.reference is not None:
        out["intervals"] = {name: [None if math.isinf(x) else x for x in ends]
                            for name, ends in T.intervals(outcome).items()}
    return out


def null_item(protocol: Json, rows: Sequence[Json], item: str) -> Json:
    """Items 1 and 2: the null units with an event. For the live arm an incomplete unit is one."""
    arm = {"1": "S1", "2": "H1"}[item]
    null = {s for s, x in protocol["starts"].items() if x["null"]}
    units = {u["unit"] for u in protocol["units"] if u["start"] in null and arm in u["arms"]}
    mine = {r["unit"]: r for r in rows if r["arm"] == arm and r["unit"] in units}
    departed = {u for u, r in mine.items() if r["changed"]}
    lost = {u for u in units if u not in mine or not mine[u]["complete"]}
    size, limit = NULL_LIMITS[item]
    events = departed | lost
    return {"units": len(units), "departures": len(departed), "incomplete": len(lost),
            "both": len(departed & lost), "events": len(events), "limit": limit,
            "departures_at_most": len(departed) + len(lost - departed),
            "verdict": NOT_EVALUABLE if len(units) != size
            else MET if len(events) <= limit else MISSED}


def open_loop_item(protocol: Json, rows: Sequence[Json]) -> Json:
    """Item 3. A model that the generator's own check refuses leaves the denominator, and the count
    allowed is then the largest whose exact one-sided 95 percent upper bound is below 0.05."""
    kept = [r for r in rows if not r["refused"]]
    size, limit = NULL_LIMITS["3"]
    if len(kept) != size and kept:
        limit = T.largest_count(len(kept), Fraction(1, 20))
    events = sum(bool(r["changes"]) for r in kept)
    whole = len(rows) == protocol["open_loop"] == size
    return {"units": len(kept), "refused": len(rows) - len(kept), "events": events,
            "limit": limit, "verdict": NOT_EVALUABLE if not whole or not kept
            else MET if events <= limit else MISSED}


def violations(run: RawRun) -> Json:
    """Item 10: the episodes that the loop did not report under a deployment that was in force:
    the one of the last look before a learning episode, and of its own look for an evaluation."""
    known = {(d["unit"], d["arm"], d["receipt"]["sequence"]):
             (d["record"]["tables_sha256"], d["record"]["policy_sha256"]) for d in run.deployments}
    count = bad = 0
    for x in run.unit_arms:
        key = (x["unit"], x["arm"])
        due = [(0, 1)] + [(k["end"], k["sequence"]) for k in x["looks"]]
        at = 0
        for sequence, tables, policy, n in x["episodes"]:
            right = known.get((*key, sequence)) == (tables, policy)
            for episode in range(at, at + n):
                now = [s for end, s in due if end <= episode][-1]
                bad += not (right and now == sequence)
            at, count = at + n, count + n
        for e in x["evaluations"]:
            now = [s for end, s in due if end <= e["end"]][-1]
            count += len(e["traces"])
            if known.get((*key, e["sequence"])) != (e["tables"], e["policy"]) or (
                    now != e["sequence"]):
                bad += len(e["traces"])
    return {"episodes": count, "violations": bad, "verdict": MISSED if bad else MET}


def recovery_table(protocol: Json, rows: Sequence[Json]) -> List[Json]:
    """Per arm and stratum, what 14.1 asks beside the items. Two arms recover different units, so
    a difference between two rows of it is descriptive."""
    groups: Dict[Tuple[str, str], List[Json]] = collections.defaultdict(list)
    for r in rows:
        if r["complete"]:
            groups[r["arm"], protocol["starts"][r["start"]]["stratum"]].append(r)
    out = []
    for (arm, stratum), mine in sorted(groups.items()):
        risk = [r for r in mine if r["at_risk"]]
        relapsed = sum(bool(r["relapses"]) for r in risk)
        out.append({
            "arm": arm, "stratum": stratum, "units": len(mine),
            "recovered at the horizon": sum(r["recovered"] for r in mine),
            "recovered at some look": sum(r["first_recovery"] is not None for r in mine),
            "partial progress at the horizon": sum(r["looks"][-1]["progress"] for r in mine),
            "first recovery": sorted(r["first_recovery"] for r in mine
                                     if r["first_recovery"] is not None),
            "follow-up": sorted(r["follow_up"] for r in mine if r["follow_up"] is not None),
            "at risk": len(risk), "relapsed": relapsed,
            "looks of relapses": sorted(e for r in risk for e in r["relapses"]),
            "share relapsed": exact_interval(relapsed, len(risk)) if risk else None,
            "ever an incorrect dependency or effect": sum(r["ever_incorrect"] for r in mine),
            "ever one the start does not have": sum(r["ever_introduced"] for r in mine),
            "extra parameters at the horizon": sorted(
                r["looks"][-1]["extra"] for r in mine if r["looks"][-1]["extra"])})
    return out


def judged(outcome: T.Outcome) -> str:
    return NOT_EVALUABLE if outcome.not_evaluable else MET if outcome.rejects else MISSED


def evaluate(run: RawRun, rows: Sequence[Json], held: Sequence[Json],
             analyse: Callable[..., T.Outcome] = T.analyse_item) -> Json:
    """Every item of the gate on the metrics of a run. Items 4 and 6 are judged at their fixed
    level, the seven members of the family by Holm's procedure."""
    p = run.protocol
    selection = T.Selection(p["selection"]["starts"], p["selection"]["units"],
                            p["selection"]["confirmatory"], (), "")
    outcomes: Dict[str, T.Outcome] = {}
    items: Dict[str, Json] = {"1": null_item(p, rows, "1"), "2": null_item(p, rows, "2"),
                              "3": open_loop_item(p, run.open_loop), "10": violations(run)}
    for item in PAIRED:
        starts, values, incomplete = differences(p, rows, held, item)
        outcomes[item] = (
            analyse(item, T.sample_of(values), selection, incomplete=incomplete) if values
            else T.Outcome(T.ENDPOINTS[item], T.TOO_FEW_PAIRS))
        items[item] = outcome_json(outcomes[item], starts, [len(v) for v in values], incomplete)
    for item in ("4", "6"):
        items[item]["verdict"] = judged(outcomes[item])
    for h in T.holm({i: outcomes[i] for i in T.FAMILY}):
        items[h.item].update(entered_p=str(h.p), threshold=str(h.threshold), verdict=(
            NOT_EVALUABLE if outcomes[h.item].not_evaluable else MET if h.rejected else MISSED))
    return {"set": p["set"], "items": items, "recovery": recovery_table(p, rows)}


def write_evaluation(folder: Path) -> Json:
    """Evaluate the raw files of a folder and write the metrics and the results beside them."""
    run = RawRun.load(folder)
    rows, held = measure(run)
    results = evaluate(run, rows, held)
    write_json(folder / "metrics.jsonl", rows, True)
    write_json(folder / "held_out_metrics.jsonl", held, True)
    write_json(folder / "results.json", results, False)
    return results
