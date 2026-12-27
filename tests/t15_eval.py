"""Phase T15 evaluation: what an episode returned, what a deployed model is worth against the true
one, and the gate items (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 11, 12 and 14, subtask S7b.
It reads the true document; no learner calls it. Of a learner it reads the deployed documents, the
form of the changes in the event log, and the traces.

    Rules, attempts_of, episode_return   decision 11: the return of an episode from its trace
    encode, decode                       the attempts of an episode as a short text
    Truth, Look, Course                  14.1: the measures of a deployed model, of a unit
    Prediction                           14.2: the prospective predictor on held-out records
    unit_part, RawWriter                 the raw files of a run, written unit by unit
    RawFile, RawRun, units_in            the same files, read unit by unit and again on every pass
    Checks                               A.11, 1 to 5: the records and the attempts that are stored
                                         against what was counted at the boundary of every episode
    measure, evaluate                    raw files -> metrics; metrics -> the items of the gate
    against                              A.16, 4: S1 with S0 at a stricter factor, beside the gate

The attempts of an evaluation episode. A letter per attempt, by the place of the skill among the
skills of the document in sorted order: a small letter, or a capital when the backend refused it,
followed by `*` when the attempt reached the goal. An attempt whose result a fault hid is not known
to be refused and is written small. An attempt the loop itself stopped before the backend is not written:
it would cost the step reward, which is what the completion charge takes for the same step.

Memory (A.19). A run at its full size does not fit into memory. The rows of its units, of their
deployments and of its held-out episodes are read from their files once for every check that goes
over them, and one unit is in memory at a time. The other tables stay small and are read once.

The structure view. A dependency or an effect is an edge of `pomdp.structure.edge_set` (ADR T11,
decision 1) over the states the true document reaches and every well-typed ground call, the calls
included that the true document does not have. The view reads the meaning of a document, so a
removal can itself give the start an edge the true document lacks. With E(M), E(S) and E(T) the
edges of a deployed model, of its start and of the true document:

    Look.introduced     E(M) - (E(T) + E(S)), what the learner added; item 8 counts a unit in which
                        it is not empty at some look, a change that is rolled back later included
    Look.inherited      E(M) & (E(S) - E(T)), what is left of the start's own incorrect edges
    Look.incorrect      E(M) - E(T), the two together; descriptive

Undoing one of two removals can uncover an incorrect edge that the other one causes and that the
start hid. Such an edge counts as introduced (`tests/test_t15_eval.py` lists the starts).
"""
from __future__ import annotations

import collections
import functools
import gzip
import hashlib
import itertools
import json
import math
import re
import string
import zlib
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    Callable,
    Counter,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

from pomdp.changes import STATUS
from pomdp.deployment import Transaction, canonical, sha256
from pomdp.fit import Episode
from pomdp.generation import accept, canonical_key
from pomdp.ground import Grounding, State
from pomdp.patch import LOAD_STAMP
from pomdp.session import GOAL
from pomdp.store import FAULTED, GREEDY, RecordedEpisode
from pomdp.reference import ReferenceModel
from pomdp.structure import EdgeSet, edge_set
from shared.skill_ir import WILDCARD
from tests import t13_eval as E
from tests import t15_loop as L
from tests import t15_stats as T

Json = Dict[str, Any]
#: The kind of the body that records a look (`pomdp.session.LOOK`).
LOOK = "look"
#: The class the backend gives an attempt it refused before any transition.
REFUSED = "rejected_before_transition"
#: The skills whose accepted attempt is one primitive step. The others walk.
ONE_STEP = frozenset(("ClearJam", "CooperateOpen", "Inspect"))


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
        out.append(attempt(c.call, c.pre, c.post, c.refused is True))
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


def mean_return(rules: Rules, traces: Sequence[str]) -> Fraction:
    """The mean return of episodes written as `encode` writes them; a text that is there often is
    read once."""
    return sum((episode_return(rules, decode(rules, text)) * n for text, n in
                collections.Counter(traces).items()), Fraction(0)) / len(traces)


def return_range(rules: Rules) -> Tuple[Fraction, Fraction]:
    """The least and the greatest return that an episode can have (A.10, 5): the whole budget on
    accepted attempts of the dearest skill without the goal, and the goal at the first attempt. For
    a reward rule in which a step costs, no skill gives and the goal gives more than it costs."""
    dearest = min([Fraction(0), *rules.skills.values()])
    best = max([Fraction(0), *(rules.skills.get(name, Fraction(0)) for name in rules.letters)])
    if rules.step >= 0 or best > 0 or rules.goal <= 0:
        raise ValueError("another reward rule than the one that the bound is for")
    least = episode_return(rules, ()) + dearest * (
        1 - rules.discount ** rules.budget) / (1 - rules.discount)
    return least, rules.step + best + rules.goal


def encode(rules: Rules, attempts: Iterable[Attempt]) -> str:
    out = ""
    for a in attempts:
        letter = string.ascii_lowercase[rules.letters.index(a.skill)]
        out += (letter.upper() if a.refused else letter) + ("*" if a.arrived else "")
    return out


def decode(rules: Rules, text: str) -> Tuple[Attempt, ...]:
    """The attempts of an episode from their text, or a `ValueError` when no episode has it: every
    letter is a skill, only an accepted attempt reaches the goal and nothing follows it, and there
    are not more attempts than the budget."""
    out: List[Attempt] = []
    if (type(text) is not str or not re.fullmatch(r"[A-Za-z]*([a-z]\*)?", text)
            or any(ord(c) - ord("a") >= len(rules.letters) for c in text.lower())
            or len(text.rstrip("*")) > rules.budget):
        raise ValueError(f"no episode has the attempts {text!r}")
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
    those of them that the start does not have either; `inherited`: the others; `distance`: the edges missing or added
    against the true document; `extra`: the declared parameters that the comparison does not match
    to one of the true document, None when the two are not equal in meaning."""
    recovered: bool
    incorrect: int
    introduced: int
    inherited: int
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
        wrong = edges - self.edges
        return Look(family.family, len(wrong), len(wrong - before), len(wrong & before), distance, not family.family and distance < len(before ^ self.edges), extra)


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
        """The event of item 8."""
        return any(x.introduced for x in self.looks)

    @property
    def cleared(self) -> Optional[int]:
        """The episodes at the first look at which no incorrect edge of the start is left; None
        when some are left at every look."""
        return next((e for e, x in zip(self.ends, self.looks) if not x.inherited), None)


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


def sequences_of(document: Mapping[str, Any], episodes: Sequence[Optional[Episode]]
                 ) -> List[Tuple[E.Record, ...]]:
    """The records of every episode in their order; none for None. They are those of `records_of`: a
    counter keeps the order in which it met its keys, and two transitions have two records."""
    steps = list(dict.fromkeys(t for e in episodes if e is not None for t in e.transitions))
    made = [r for r in records_of(document, [Episode(frozenset(), tuple(steps))]) if r[0] == "step"]
    if len(made) != len(steps):
        raise ValueError(f"{len(steps)} transitions and {len(made)} records")
    of = dict(zip(steps, made))
    return [() if e is None else (("initial", e.initial), *(of[t] for t in e.transitions))
            for e in episodes]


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

    def means(self) -> Dict[str, Fraction]:
        """The posterior mean of every parameter, from the counts."""
        return {name: a / (a + b) for name, (a, b) in self._start.items()}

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
#: name -> whether it holds one JSON value per line.
RAW_FILES = {"protocol.json": False, "texts.jsonl": True, "records.jsonl": True,
             "unit_arms.jsonl": True, "deployments.jsonl": True, "policies.jsonl": True,
             "requests.jsonl": True, "held_out.jsonl": True, "open_loop.jsonl": True}
#: /1 had neither the evidence of an open-loop unit nor the tallies of the episodes; /2 had neither
#: the evidence of every look, nor its status, nor what a look that failed had decided; /3 had no
#: line for an episode and no sum for the records of a look.
RAW_FORMAT = "maaos-t15-raw/4"


def write_json(path: Path, value: Any, lines: bool) -> None:
    """Canonical JSON; a name that ends in `.gz` is compressed without a time or a name in it."""
    rows = value if lines else [value]
    data = b"".join(canonical(r) + b"\n" for r in rows)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def stored(folder: Path, name: str) -> Path:
    """The file of this name as it is stored: the compressed one where there is one."""
    packed = folder / f"{name}.gz"
    return packed if packed.exists() else folder / name


def read_json(folder: Path, name: str, lines: bool) -> Any:
    path = stored(folder, name)
    data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    rows = [json.loads(row) for row in data.splitlines()]
    return rows if lines else rows[0]


class LineFile:
    """A file of one JSON value per line that is written line by line, so that memory holds one of
    them. It has the bytes that `write_json` gives for all the rows at once. Until `end` it is a cut
    file, and no reader takes it for a whole one."""

    def __init__(self, path: Path) -> None:
        self._pack = zlib.compressobj(9, zlib.DEFLATED, 31) if path.suffix == ".gz" else None
        self._file = open(path, "wb")

    def append(self, row: Any) -> None:
        data = canonical(row) + b"\n"
        self._file.write(data if self._pack is None else self._pack.compress(data))

    def end(self) -> None:
        if self._pack is not None:
            self._file.write(self._pack.flush())
        self._file.close()

    def close(self) -> None:
        """Leave the file as it is."""
        self._file.close()


#: The bytes of a file as stored that are read at once.
CHUNK = 1 << 16


class RawFile:
    """The rows of a raw file, read from it again on every pass, one line at a time (A.19).

    A pass that comes to its end has read the whole file and found what it has to be: one compressed
    block with the right checksum and length and nothing after it, the last line ended; and the
    sha256 of the file as stored is the one that is `stated`, or where none is, that of the first
    pass. A pass that is not taken to its end has checked nothing, so every consumer goes on to it."""

    def __init__(self, path: Path, stated: Optional[str] = None) -> None:
        self.path, self.sha256, self._stated = path, stated, stated is not None

    def __iter__(self) -> Iterator[Any]:
        name, found = self.path.name, hashlib.sha256()
        pack = zlib.decompressobj(31) if self.path.suffix == ".gz" else None
        rest = b""
        with open(self.path, "rb") as f:
            while data := f.read(CHUNK):
                found.update(data)
                if pack is not None:
                    try:
                        data = pack.decompress(data)
                    except zlib.error as error:
                        raise ValueError(f"{name} is damaged: {error}") from error
                    if pack.unused_data:
                        raise ValueError(f"{name} goes on after its end")
                *lines, rest = (rest + data).split(b"\n")
                for line in lines:
                    if b"\r" in line:                     # which the text of a value never has
                        raise ValueError(f"{name} has another end of a line")
                    yield json.loads(line)
        if rest or pack is not None and not pack.eof:
            raise ValueError(f"{name} is cut off")
        if self.sha256 is None:
            self.sha256 = found.hexdigest()
        if found.hexdigest() != self.sha256:
            raise ValueError(f"{name} is not the file that " + (
                "its manifest names" if self._stated else "was read first"))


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


@dataclass(frozen=True)
class HeldRecords:
    """The records of the held-out episodes by unit, read from the file again on every pass. Its
    consumers ask for `items` alone, which a dictionary has too."""
    rows: RawFile

    def items(self) -> Iterator[Tuple[int, List[Tuple[int, int]]]]:
        return ((r["unit"], r["records"]) for r in self.rows)


@dataclass
class RawRun:
    """The raw files, read. The unit-arms, the deployments and the held-out records are not in memory:
    each pass over them reads their file again (`RawFile`). A list or a dictionary in their place has
    the same consumers.

    protocol     {"format": RAW_FORMAT, "set", "benchmark": the sha256 of the manifest of 15.6 or
                 null, "true": digest, "budget", "settings": the sha256 of the solver settings,
                 "looks", "evaluation": {end: episodes}, "held_out": episodes, "starts": {id:
                 {"stratum", "gated", "relevant", "null", "document": digest}}, "units": [{"unit",
                 "start", "stream", "arms"}], "selection": {"starts", "units", "confirmatory"},
                 "uncalibrated": {item: why its calibration does not carry it}, "open_loop": the
                 units of an arm of the open loop, "open_loop_arms": [arm, ...], "sources": the
                 sha256 of the generator and of the sampler of the open loop}
    texts        digest -> a document or a lineage, as JSON
    records      the distinct records, by number
    unit_arms    one row per unit and arm: "complete", which is false when a request of the arm
                 has no answer; "tally" (`tests.t15_loop.Tally`) of its learning episodes: how many,
                 the most primitive steps of one, and every one that met the backend's limit or
                 was ended by a fault; "faults" [[episode, class], ...] of it, and
                 "fault_affected", whether one is of class B; "looks" [{"end", "sequence", "status",
                 "failed", "stage", "decided"}], the sequence being that of the deployment in force
                 after the look and the status what the look says of its head; of a look that failed
                 also the reason, the stage and what it had decided (`pomdp.changes.decided`), of
                 another one null; "deviations", for an arm that asks, the positions of the episodes
                 that `deviates` says of, else null;
                 "episodes" [[sequence, tables, policy, count], ...] as the loop reported them,
                 "evaluations" [{"end", "sequence", "tables", "policy", "first", "traces",
                 "tally"}],
                 "evidence", for every look the records since the look before it, [[record, count],
                 ...]; "sums", for every look the sum of the digests of these records as the harness
                 counted it (`tests.t15_loop.Tally.total`); "sequences", for an arm that asks, for every learning episode its records in
                 their order, none for one whose initial state was not recorded, else null
    deployments  one row per deployment: "unit", "arm", "receipt", "bodies", and "record", the
                 record with its document and its lineage replaced by the digests of their
                 texts. The bodies are those of the events of its look; the last one, the record
                 of the look itself, may be given by its digest
    policies     one row per distinct policy file: "policy", its sha256; "kind"; "bound", the
                 block the solver wrote into it, null when there is none
    requests     one row per logical request of a unit and arm, in the order made: "unit",
                 "arm", "end" of its look, "round", "kind", "request" and "answer", the sha256 of
                 each, the answer null when there is none; "usable", whether the answer is whole
                 and not empty, so that a proposer read it; "reused", whether another arm or look
                 sent the request; "attempts" at the provider, of the one that sent it
    held_out     one row per unit: "unit", "records" [[record, count], ...]; its "tally" is in
                 `held_tallies` and its "sum" in `held_sums`
    open_loop    one row per unit and arm: "model", "stream", "arm", "refused", null or the rule
                 of the generator that the model breaks; "start", the digest of the model's own
                 document; "seed" of the sampler stream; "values", the digest of the true values;
                 "episodes", how many the unit has; "heads" [[end, digest of the head, digest of
                 the evidence that the rule was given], ...] after every look; "changes", the
                 bodies of the events of its log. A refused model has nothing of the rest
    """
    protocol: Json
    texts: Dict[str, Json]
    records: List[E.Record]
    unit_arms: Iterable[Json]
    deployments: Iterable[Json]
    policies: List[Json]
    requests: List[Json]
    held_out: Union[HeldRecords, Dict[int, List[Tuple[int, int]]]]
    open_loop: List[Json]
    held_tallies: Dict[int, Json] = field(default_factory=dict)
    held_sums: Dict[int, str] = field(default_factory=dict)

    @staticmethod
    def load(folder: Path, digests: Optional[Mapping[str, str]] = None) -> "RawRun":
        """The small tables, read once, and the large files, not read yet. `digests`: the sha256 of
        every file by its name as stored, from the manifests that the caller has checked; each pass
        over a file is compared with it."""
        def of(name: str) -> RawFile:
            path = stored(folder, name)
            if digests is not None and path.name not in digests:
                raise ValueError(f"no manifest names {path.name}")
            return RawFile(path, None if digests is None else digests[path.name])
        protocol, *more = of("protocol.json")
        if more or protocol.get("format") != RAW_FORMAT:
            raise ValueError(f"raw files of another format than {RAW_FORMAT}")
        held, tallies, sums = of("held_out.jsonl"), {}, {}
        for r in held:
            tallies[r["unit"]], sums[r["unit"]] = r["tally"], r["sum"]
        return RawRun(protocol, {r["digest"]: r["text"] for r in of("texts.jsonl")},
                      [record_from_json(r) for r in of("records.jsonl")],
                      of("unit_arms.jsonl"), of("deployments.jsonl"), list(of("policies.jsonl")),
                      list(of("requests.jsonl")), HeldRecords(held), list(of("open_loop.jsonl")),
                      tallies, sums)

    def record(self, number: Any) -> E.Record:
        """The record of a number, from 0 to the last one."""
        if type(number) is not int or not 0 <= number < len(self.records):
            raise ValueError(f"there is no record {number!r}")
        return self.records[number]

    def counts(self, rows: Iterable[Sequence[int]]) -> Records:
        out: Records = collections.Counter()
        for i, n in rows:
            out[self.record(i)] += n
        return out

    def evidence(self, row: Json) -> Records:
        """All the evidence of a unit under one arm."""
        return self.counts(x for part in row["evidence"] for x in part)


class Beside:
    """What stands beside the units of another file, unit by unit in the same order. No unit is held
    but the one that comes next."""

    def __init__(self, pairs: Iterable[Tuple[int, Any]]) -> None:
        self._pairs = iter(pairs)
        self._next = next(self._pairs, None)

    def of(self, unit: int) -> Any:
        """What stands beside this unit, None when nothing does."""
        if self._next is None or self._next[0] != unit:
            return None
        found, self._next = self._next[1], next(self._pairs, None)
        return found

    def ended(self, what: str) -> None:
        """Every unit was asked for, and with it the file was read to its end."""
        if self._next is not None:
            raise ValueError(f"unit {self._next[0]}: {what} that are not in their place")


def units_in(run: RawRun) -> Iterator[Tuple[int, List[Json], List[Json]]]:
    """Every unit of a run with the rows of its arms and its deployments. The two files are read side
    by side, so that memory holds one unit and the deployments of the next."""
    def unit(row: Json) -> int:
        return row["unit"]
    beside = Beside((u, list(rows)) for u, rows in itertools.groupby(run.deployments, unit))
    for u, rows in itertools.groupby(run.unit_arms, unit):
        yield u, list(rows), beside.of(u) or []
    beside.ended("deployments")


@functools.lru_cache(maxsize=None)
def record_number(record: E.Record) -> int:
    """The sha256 of a record in its canonical text, as a number."""
    return int(sha256(canonical(record_json(record))), 16)


class Checks:
    """What the stored episodes of a problem have to give (A.11, 1 to 5). A check says what is
    wrong, or None. The model is the true document: its interface, its initial states and its reward
    rule. Whether a model allows a step is not asked."""

    def __init__(self, document: Mapping[str, Any], budget: int) -> None:
        self.rules, self.model = Rules.of(document, budget), ReferenceModel(
            Grounding(*accept(document, LOAD_STAMP)))
        g = self.model.g
        self._initial = {state for state, _ in g.initial_support()}
        self._facts = {fact for name, p in g.predicates.items() if g.is_state_predicate(name)
                       for fact in g.all_groundings(name, (WILDCARD,) * len(p.param_types))}
        self._calls = {a.name for a in E.typed_calls(g)}
        self._symbols = [set(c.symbols) for c in self.model.channels]
        self._known: Dict[E.Record, bool] = {}

    def known(self, record: E.Record) -> bool:
        """An initial state of the fixed problem, or a step in the words of the interface."""
        if record not in self._known:
            if record[0] == "initial":
                self._known[record] = record[1] in self._initial
            else:
                _, pre, call, post, symbols = record
                self._known[record] = (pre | post <= self._facts and call in self._calls
                                       and len(symbols) == len(self._symbols) and all(
                                           s in some for s, some in zip(symbols, self._symbols)))
        return self._known[record]

    def tally(self, said: Any, episodes: int, first: int = 0) -> Optional[str]:
        return L.tally_problem(said, episodes, self.rules.budget, first)

    def evidence(self, records: Mapping[E.Record, int], tally: Json, total: Any,
                 begin: int = 0, end: Optional[int] = None) -> Optional[str]:
        """The counts of the records of the episodes from `begin` to `end` of a sound tally, and the
        sum of their digests."""
        words = L.words_of(tally)[begin:end]
        mine = [s for s in tally["stops"] if begin <= s["episode"] < begin + len(words)]
        lines = [x for x in map(L.line_of, words) if x is not None]
        begun = len(words) - sum(not s["began"] for s in mine)
        if not all(type(n) is int and n > 0 for n in records.values()):
            return "a count that is none"
        if sum(n for r, n in records.items() if r[0] == "initial") != begun:
            return "the records of other episodes than its tally"
        complete = sum(x.complete for x in lines)
        if sum(n for r, n in records.items() if r[0] != "initial") != complete:
            return f"other steps than the {complete} that its episodes completed"
        if not all(map(self.known, records)):
            return "a record that is none of this problem"
        if type(total) is not str or total != f"{sum(record_number(r) * n for r, n in records.items()) % L.MODULUS:064x}":
            return "other records than its episodes had"
        stand: Counter[State] = collections.Counter()
        arrived = moved = 0
        for r, n in records.items():
            if r[0] == "initial":
                stand[r[1]] += n
                continue
            _, pre, _, post, _ = r
            stand[pre] -= n
            stand[post] += n
            moved += n * (pre != post)
            arrived += n * self.rules.is_goal(post)
            if self.rules.is_goal(pre):
                return "a step after the goal"
        if any(n < 0 for n in stand.values()):
            return "a step from where no episode was"
        goals = sum(x.end == L.LETTERS[GOAL] for x in lines)
        if not goals <= arrived <= goals + sum(
                L.arrived_before(lines[s["episode"] - begin], s) for s in mine):
            return "other arrivals at the goal than its episodes have"
        if moved > sum(x.primitive for x in lines):
            return "more changes of the state than primitive steps"
        return None

    def sequences(self, episodes: Sequence[Sequence[E.Record]], tally: Json) -> Optional[str]:
        """The records of every episode in their order, against its line."""
        lines = [L.line_of(word) for word in L.words_of(tally)]
        if len(episodes) != len(lines):
            return "the records of other episodes than its tally"
        stops = {s["episode"]: s for s in tally["stops"]}
        for i, (records, line) in enumerate(zip(episodes, lines)):
            assert line is not None
            steps = [r for r in records if r[0] != "initial"]
            arrived = bool(steps) and self.rules.is_goal(steps[-1][3])
            if len(steps) != line.complete or sum(
                    r[1] != r[3] for r in steps) > line.primitive or (
                    arrived != (line.end == L.LETTERS[GOAL])
                    and not (arrived and i in stops and L.arrived_before(line, stops[i]))):
                return f"episode {i}: the records of another episode than its line"
        return None

    def attempts(self, traces: Any, tally: Json, first: int = 0) -> Optional[str]:
        """The attempts of the episodes of a sound tally (A.11, 4)."""
        words = L.words_of(tally)
        if type(traces) is not list or len(traces) != len(words):
            return "the attempts of other episodes than its tally"
        fault = {s["episode"] - first: s["class"] for s in tally["stops"]}
        seen = {}
        for i, (word, text) in enumerate(zip(words, traces)):
            seen.setdefault((word, text, fault.get(i)), i)
        for (word, text, kind), i in seen.items():
            problem = self._attempts(word, text, kind)
            if problem is not None:
                return f"episode {first + i}, {word}, {text!r}: {problem}"
        return None

    @functools.lru_cache(maxsize=None)
    def _attempts(self, word: str, text: Any, kind: Optional[str]) -> Optional[str]:
        line = L.line_of(word)
        assert line is not None
        try:
            made = decode(self.rules, text)
        except ValueError as error:
            return str(error)
        if len(made) != line.attempts:
            return f"{len(made)} attempts, and its line has {line.attempts}"
        arrived = bool(made) and made[-1].arrived
        if arrived != (line.end == L.LETTERS[GOAL]) and not (arrived and kind == L.CLASS_B):
            return "the goal, and an end without it, or the reverse"
        # A refused attempt takes no primitive step; of one whose result is missing nothing is known,
        # but that an arrival takes one, which a complete short attempt has already (A.12, 3).
        accepted = [a.skill in ONE_STEP for a in made[:line.complete] if not a.refused]
        lost = [a.skill in ONE_STEP for a in made[line.complete:] if not a.refused]
        least = sum(accepted) + (arrived and (bool(lost) or not accepted[-1]))
        most = sum(1 if one else L.LONGEST_WALK for one in (*accepted, *lost))
        return None if least <= line.primitive <= most else (
            "primitive steps that these attempts do not make")

    def evaluation(self, said: Json, episodes: int) -> Optional[str]:
        """One evaluation of a raw row: its tally, then its attempts."""
        return self.tally(said["tally"], episodes, said["first"]) or self.attempts(
            said["traces"], said["tally"], said["first"])

    def part(self, part: Json) -> None:
        """Refuse the raw rows of a unit under one arm, as `unit_part` writes them out."""
        row = part["row"]
        self._row(row, [{record_from_json(r): n for r, n in w} for w in row["evidence"]],
                  None if row["sequences"] is None else [
                      [record_from_json(r) for r in e] for e in row["sequences"]])

    def _row(self, row: Json, evidence: Sequence[Mapping[E.Record, int]],
             sequences: Optional[Sequence[Sequence[E.Record]]]) -> None:
        def need(problem: Optional[str], what: str = "") -> None:
            if problem is not None:
                raise ValueError(f"unit {row['unit']}, {row['arm']}{what}: {problem}")
        ends = [k["end"] for k in row["looks"]]
        need(self.tally(row["tally"], (ends or [0])[-1]))
        need(None if len(evidence) == len(row["sums"]) == len(ends) else "the evidence of other looks")
        for before, end, records, total in zip([0, *ends], ends, evidence, row["sums"]):
            need(self.evidence(records, row["tally"], total, before, end), f", the look at {end}")
        if sequences is not None:
            need(self.sequences(sequences, row["tally"]))
        for e in row["evaluations"]:
            need(self.evaluation(e, len(e["traces"])), f", the evaluation at {e['end']}")

    def run(self, run: RawRun) -> None:
        """Refuse a run whose stored episodes are not what was counted, or in which two evaluations
        of one unit with the same model, policy and seeds differ (A.11, 5; A.12, 1), and one whose rows
        are not in the order of the protocol (A.19). That a row is missing is not seen here."""
        arms = {u["unit"]: u["arms"] for u in run.protocol["units"]}
        due = iter(arms)                                  # a search in it goes on, and never back
        for unit, rows, deployments in units_in(run):
            if unit not in due:
                raise ValueError(f"unit {unit} {NOT_IN_ORDER}")
            in_order(unit, arms[unit], rows, deployments)
            document = {(d["unit"], d["arm"], d["receipt"]["sequence"]): d["record"]["document"]
                        for d in deployments}
            for d in deployments:
                there(run, d["record"], f"unit {unit}, {d['arm']}, the deployment "
                                        f"{d['receipt']['sequence']}")
            calm: Dict[Any, Calm] = {}
            for x in rows:
                self._unit_arm(run, x, document, calm)
        for r in run.open_loop:
            there(run, r, f"{r['model']}, stream {r['stream']}, {r['arm']}")
        due = iter(arms)
        for unit, records in run.held_out.items():
            if unit not in due:
                raise ValueError(f"unit {unit}, held out, {NOT_IN_ORDER}")
            tally = run.held_tallies[unit]
            problem = self.tally(tally, run.protocol["held_out"]) or self.evidence(
                run.counts(records), tally, run.held_sums[unit])
            if problem is not None:
                raise ValueError(f"unit {unit}, held out: {problem}")

    def _unit_arm(self, run: RawRun, x: Json, document: Mapping[Tuple[int, str, int], str],
                  calm: Dict[Any, "Calm"]) -> None:
        """The row of a unit under one arm, and its evaluations beside those of the arms before it."""
        self._row(x, [run.counts(part) for part in x["evidence"]],
                  None if x["sequences"] is None else [
                      [run.record(i) for i in e] for e in x["sequences"]])
        for e in x["evaluations"]:
            where = f"unit {x['unit']}, {x['arm']}, the evaluation at {e['end']}"
            key = (x["unit"], e["first"], len(e["traces"]), e["tables"], e["policy"],
                   document[x["unit"], x["arm"], e["sequence"]])
            other = calm.setdefault(key, Calm()).add(where, e)
            if other is not None:
                raise ValueError(f"{where} differs from {other}, of the same model, policy and seeds")


NOT_IN_ORDER = "is there twice, or is not in the order of the protocol"


def in_order(unit: int, arms: Sequence[str], rows: Sequence[Json], deployments: Sequence[Json]
             ) -> None:
    """Refuse the rows of a unit that are not in the order of its arms, and deployments that are not
    in the order of the arms and of their sequence. Each is there once, and no arm that has a row is
    without a deployment."""
    due = iter(arms)
    for x in rows:
        if x["arm"] not in due:
            raise ValueError(f"unit {unit}, {x['arm']} {NOT_IN_ORDER}")
    due, found = iter(arms), set()
    for arm, chain in itertools.groupby(deployments, lambda d: d["arm"]):
        if arm not in due:
            raise ValueError(f"unit {unit}, {arm}: a chain of deployments {NOT_IN_ORDER}")
        found.add(arm)
        last = 0
        for d in chain:
            before, last = last, d["receipt"]["sequence"]
            if last <= before:
                raise ValueError(f"unit {unit}, {arm}: the deployment {last} {NOT_IN_ORDER}")
    for x in rows:
        if x["arm"] not in found:
            raise ValueError(f"unit {unit}, {x['arm']}: its deployments are not in their place")


def there(run: RawRun, row: Json, where: str) -> None:
    """Refuse a reference to a text that is not there."""
    for name in ("document", "lineage", "start"):
        if row.get(name) is not None and row[name] not in run.texts:
            raise ValueError(f"{where}: its {name} is no text of the run")


class Calm:
    """What evaluations of the same model with the same policy on the same seeds have in common
    (A.12, 1): at every index the first episode that no fault ended, with the evaluation it is of. Two
    of them that differ are found in whatever order they come."""

    def __init__(self) -> None:
        self.episodes: List[Optional[Tuple[str, str]]] = []
        self.origin: List[str] = []

    def add(self, where: str, e: Json) -> Optional[str]:
        """One more, with its "tally" and its "traces". Which one has another episode, and where."""
        found = list(zip(L.words_of(e["tally"]), e["traces"]))
        if not self.origin:
            self.episodes, self.origin = [None] * len(found), [where] * len(found)
        if found == self.episodes:
            return None
        for i, (episode, other) in enumerate(zip(found, self.episodes)):
            if episode[0][0] == L.LETTERS[FAULTED]:
                continue
            if other is None:
                self.episodes[i], self.origin[i] = episode, where
            elif other != episode:
                return f"{self.origin[i]} in the episode at {i}"
        return None


def differ(first: Json, second: Json) -> bool:
    """Whether two evaluations on the same seeds have an episode that no fault ended in either and
    that is another one. Each has its "tally" and its "traces"."""
    calm = Calm()
    return [calm.add("", x) for x in (first, second)] != [None, None]


def bound_block(digest: str, kind: str, read: Callable[[str], bytes]) -> Json:
    """What the solver wrote into a policy file, read from the file itself."""
    data = read(digest)
    if sha256(data) != digest:
        raise ValueError(f"the policy file {digest} has other bytes")
    return {"policy": digest, "kind": kind, "bound": json.loads(data).get("bound")}


def deviates(e: RecordedEpisode) -> bool:
    """Whether an episode gives a look its trigger (16.4): one with a discrepancy, or a greedy one
    that ended without the goal."""
    return e.kind == GREEDY and e.end != GOAL or any(s.discrepancies for s in e.steps)


def ordered(records: Mapping[E.Record, int]) -> List[List[Any]]:
    """Records with their counts, written out, in the order of their text."""
    return [[record_json(r), n] for r, n in sorted(
        records.items(), key=lambda x: json.dumps(record_json(x[0])))]


def unit_part(unit: int, arm: str, *, transactions: Sequence[Transaction],
              failed: Sequence[Mapping[str, Any]], episodes: Sequence[Tuple[int, str, str]],
              evaluations: Sequence[Json], learned: Sequence[Sequence[E.Record]],
              policies: Callable[[str], bytes], tally: L.Tally, requests: Sequence[Json] = (),
              deviations: Optional[Sequence[int]] = None) -> Json:
    """The raw rows of one unit under one arm as JSON, with its texts and records written out, so
    that they can be stored alone: from its committed transactions, the failed looks of its journal,
    for every learning episode the deployment the loop reported and its records in their order
    (`learned`, none for one without a recorded initial state), the tally that the harness kept of
    them, its evaluations and its requests. `deviations`: for an arm that asks, the positions of the episodes that
    `deviates` says of; None for another one. `policies` gives the bytes of a policy file by its
    sha256."""
    faults = [[s["episode"], s["class"]] for s in tally.stops if s["class"]]
    looks = [{"end": f["end"], "failed": f["reason"], "stage": f["stage"], "status": f["status"],
              "decided": f["decided"]} for f in failed if f["look"] is not None]
    rows, solved = [], {}
    for t in transactions:
        bodies, policy = list(t.events()), t.deployment.policy_sha256
        if policy not in solved:
            solved[policy] = bound_block(policy, t.deployment.policy_kind, policies)
        looks += [{"end": b["end"], "failed": None, "stage": None,
                   "status": t.deployment.status, "decided": None}
                  for b in bodies if b["kind"] == LOOK]
        rows.append({"receipt": t.receipt.to_json(), "record": t.deployment.to_json(),
                     "bodies": [b if is_event(b) else sha256(canonical(b)) for b in bodies]})
    looks.sort(key=lambda k: k["end"])
    sequence = 1
    for k in looks:
        sequence += k["failed"] is None
        k["sequence"] = sequence
    ends = [k["end"] for k in looks]
    if len(learned) != len(episodes) or (ends or [0])[-1] != len(learned):
        raise ValueError(f"unit {unit}, {arm}: {len(episodes)} episodes, the records of "
                         f"{len(learned)}, and looks at {ends}")
    windows = [learned[a:b] for a, b in zip([0, *ends], ends)]
    return {
        "unit": unit, "arm": arm, "deployments": rows, "policies": list(solved.values()),
        "requests": [{"unit": unit, "arm": arm, **r} for r in requests],
        "row": {
            "unit": unit, "arm": arm, "complete": all(r["answer"] for r in requests),
            "tally": tally.to_json(), "faults": faults, "fault_affected": any(c == "B" for _, c in faults),
            "looks": looks, "evaluations": list(evaluations),
            "deviations": None if deviations is None else list(deviations),
            "evidence": [ordered(collections.Counter(r for e in w for r in e)) for w in windows],
            "sums": [tally.total(a, b) for a, b in zip([0, *ends], ends)],
            "sequences": None if deviations is None else [
                [record_json(r) for r in e] for e in learned],
            "episodes": [[*key, len(list(same))] for key, same in itertools.groupby(episodes)]}}


#: What a unit of the open loop says of itself, beside its model, its stream and its arm.
OPEN_LOOP = {"refused", "start", "seed", "values", "episodes", "heads", "changes"}


#: The files whose rows are known when a unit is added. Those of the others are known at the end.
BY_UNIT = ("unit_arms.jsonl", "deployments.jsonl", "requests.jsonl", "held_out.jsonl",
           "open_loop.jsonl")


class RawWriter:
    """Writes the raw rows of a run. Units are added in the order of the protocol, so the same run
    gives the same bytes.

    With a `folder` every row goes into its file, compressed where `packed`, when its unit is added
    (A.19): memory holds the unit and the small tables, which are the texts, the numbers of the
    records and the rows of the policies. `finish` writes those. Without a folder the rows are kept,
    and `write` gives the same files."""

    def __init__(self, protocol: Json, documents: Iterable[Mapping[str, Any]] = (),
                 folder: Optional[Path] = None, packed: bool = False) -> None:
        self.protocol = protocol
        self._texts: Dict[str, bytes] = {}
        self._records: Dict[E.Record, int] = {}
        self._policies: Dict[str, Json] = {}
        self._folder, self._packed = folder, packed
        self._rows: Dict[str, Any] = {
            name: [] if folder is None else LineFile(self._path(folder, name, packed))
            for name in BY_UNIT}
        for document in documents:
            self.text(document)

    @staticmethod
    def _path(folder: Path, name: str, packed: bool) -> Path:
        return folder / (name + (".gz" if packed and RAW_FILES[name] else ""))

    def text(self, value: Any) -> str:
        """Keep a text once, as its bytes, and name it by its digest."""
        data = canonical(value)
        digest = sha256(data)
        self._texts[digest] = data
        return digest

    def _counts(self, records: Mapping[E.Record, int]) -> List[List[int]]:
        ordered = sorted(records, key=lambda r: json.dumps(record_json(r)))
        return [[self._records.setdefault(r, len(self._records)), records[r]] for r in ordered]

    def add(self, part: Json) -> None:
        """A unit under one arm, from `unit_part`."""
        for d in part["deployments"]:
            record = d["record"]
            self._rows["deployments.jsonl"].append({
                "unit": part["unit"], "arm": part["arm"], **d,
                "record": {**record, "document": self.text(record["document"]),
                           "lineage": self.text(record["lineage"])}})
        for row in part["policies"]:
            if self._policies.setdefault(row["policy"], row) != row:
                raise ValueError(f"the policy {row['policy']} is told in two ways")
        for row in part["requests"]:
            self._rows["requests.jsonl"].append(row)
        row = part["row"]
        evidence = [self._counts({record_from_json(r): n for r, n in w}) for w in row["evidence"]]
        self._rows["unit_arms.jsonl"].append({
            **row, "evidence": evidence, "sequences": None if row["sequences"] is None else [
                [self._records[record_from_json(r)] for r in e] for e in row["sequences"]]})

    def unit(self, unit: int, arm: str, **given: Any) -> None:
        """`unit_part`, added."""
        self.add(unit_part(unit, arm, **given))

    def held_out(self, unit: int, records: Mapping[E.Record, int], tally: Json, total: str
                 ) -> None:
        self._rows["held_out.jsonl"].append({"unit": unit, "records": self._counts(records),
                                             "tally": tally, "sum": total})

    def whole_unit(self, part: Json) -> None:
        """A unit as the runner stores it: its "arms", then its "held_out" records or None."""
        for arm in part["arms"]:
            self.add(arm)
        held = part["held_out"]
        if held is not None:
            self.held_out(part["unit"], {record_from_json(r): n for r, n in held["records"]},
                          held["tally"], held["sum"])

    def open_loop(self, model: str, stream: int, arm: str, row: Json) -> None:
        """A unit of the open loop under one arm: `refused`, the reason, for a model that the
        generator's rules refuse; else `start`, its document, and the rest of `OPEN_LOOP`."""
        if set(row) != OPEN_LOOP or (row["refused"] is None) != (row["start"] is not None):
            raise ValueError(f"{model}, stream {stream}, {arm}: not a row of the open loop")
        self._rows["open_loop.jsonl"].append({
            **row, "model": model, "stream": stream, "arm": arm,
            "start": None if row["start"] is None else self.text(row["start"])})

    def write(self, folder: Path, packed: bool = False) -> None:
        """All the files of the rows that were kept."""
        for name in BY_UNIT:
            self._lines(folder, name, packed, self._rows[name])
        self._rest(folder, packed)

    def finish(self) -> None:
        """The end of the files that are written since the first unit, and the files of the tables.
        Before it none of them is whole."""
        assert self._folder is not None
        for file in self._rows.values():
            file.end()
        self._rest(self._folder, self._packed)

    def close(self) -> None:
        """Leave the files as they are, after an error too."""
        for file in self._rows.values() if self._folder is not None else ():
            file.close()

    def _lines(self, folder: Path, name: str, packed: bool, rows: Iterable[Any]) -> None:
        file = LineFile(self._path(folder, name, packed))
        for row in rows:
            file.append(row)
        file.end()

    def _rest(self, folder: Path, packed: bool) -> None:
        self._lines(folder, "texts.jsonl", packed, (
            {"digest": d, "text": json.loads(self._texts[d])} for d in sorted(self._texts)))
        self._lines(folder, "policies.jsonl", packed,
                    (self._policies[d] for d in sorted(self._policies)))
        self._lines(folder, "records.jsonl", packed, map(record_json, self._records))
        write_json(folder / "protocol.json", self.protocol, False)


# ── 5. metrics ──────────────────────────────────────────────────────────────────────────────
def is_event(body: Any) -> bool:
    """An event of the log, and not the record of a look."""
    return isinstance(body, dict) and body["kind"] != LOOK


def structural(decided: Json) -> int:
    """How many structural changes a look had decided (A.10, 2): each change it adopted, each
    withdrawal it opened, and each status after which the document is another one."""
    documents = [decided["head"], *decided["documents"]]
    return sum(e["kind"] != STATUS or before != after for e, before, after in zip(
        decided["events"], documents, documents[1:]))


def measure(run: RawRun, *, pair: Tuple[str, str] = ("S1", "P")) -> Tuple[List[Json], List[Json]]:
    """Every unit and arm at every look, and the held-out comparison of `pair` for every unit that
    has both arms. Returns are exact fractions. Memory holds one unit, what is computed once for a
    document or a trace, and the rows of the metrics."""
    truth = Truth(run.texts[run.protocol["true"]])
    rules, horizon = Rules.of(truth.document, run.protocol["budget"]), run.protocol["looks"][-1]
    memo: Dict[str, Fraction] = {}
    seen: Dict[Tuple[str, str], Look] = {}
    models: Dict[str, E.RecordModel] = {}

    def value(trace: str) -> Fraction:
        if trace not in memo:
            memo[trace] = episode_return(rules, decode(rules, trace))
        return memo[trace]

    def look(start: str, deployed: str) -> Look:
        if (start, deployed) not in seen:
            seen[start, deployed] = truth.look(run.texts[start], run.texts[deployed])
        return seen[start, deployed]

    def contradicted(deployed: str, evidence: Records) -> int:
        """The records of a unit that the model deployed in it makes impossible."""
        if deployed not in models:
            models[deployed] = E.RecordModel(run.texts[deployed])
        return sum(n for r, n in evidence.items() if models[deployed](r) is None)
    units = {u["unit"]: u for u in run.protocol["units"]}
    rows: List[Json] = []

    def measured(x: Json, document: Mapping[Tuple[int, str, int], str], changed: Set[str],
                 evidence: Records) -> str:
        """The row of a unit under one arm. Returns the document it has at its last look."""
        unit, arm = x["unit"], x["arm"]
        start = run.protocol["starts"][units[unit]["start"]]["document"]
        row: Json = {"unit": unit, "arm": arm, "start": units[unit]["start"],
                     "stream": units[unit]["stream"], "complete": x["complete"],
                     "fault_affected": x["fault_affected"], "changed": arm in changed,
                     "failed_looks": sum(k["failed"] is not None for k in x["looks"]),
                     "published_looks": sum(k["failed"] is None and k["end"] in run.protocol["looks"]
                                            for k in x["looks"]),
                     "failed_decisions": [[k["end"], k["stage"], n] for k in x["looks"]
                                          if k["failed"] is not None
                                          and (n := structural(k["decided"]))]}
        returned = {e["end"]: sum(map(value, e["traces"]), Fraction(0)) / len(e["traces"])
                    for e in x["evaluations"]}
        # An arm without looks has the deployment it began with at every scheduled one.
        looks = x["looks"] or [{"end": e, "sequence": 1} for e in run.protocol["looks"]]
        # A look that an event brought: a deployment that an arm without event looks lacks.
        extra = [k["end"] for k in looks if k["end"] not in run.protocol["looks"]]
        course = Course(tuple(k["end"] for k in looks), tuple(
            look(start, document[unit, arm, k["sequence"]]) for k in looks))
        row["looks"] = [{"end": k["end"], "recovered": y.recovered, "incorrect": y.incorrect,
                         "introduced": y.introduced, "inherited": y.inherited, "distance": y.distance,
                         "progress": y.progress, "extra": y.extra,
                         "return": str(returned[k["end"]]) if k["end"] in returned else None,
                         "after_event_look": any(e < k["end"] for e in extra)}
                        for k, y in zip(looks, course.looks)]
        own = look(start, start).inherited
        last = document[unit, arm, looks[-1]["sequence"]]
        row.update(event_looks=len(extra), contradicted=contradicted(last, evidence))
        row.update(recovered=course.recovered, first_recovery=course.first_recovery,
                   restricted_time=course.restricted_time, follow_up=course.follow_up,
                   at_risk=course.at_risk, relapses=list(course.relapses),
                   ever_incorrect=course.ever_incorrect, ever_introduced=course.ever_introduced,
                   start_incorrect=own, cleared=course.cleared if own else None,
                   horizon_return=str(returned[horizon]) if horizon in returned else None)
        rows.append(row)
        return last
    held: List[Json] = []
    beside = Beside(run.held_out.items())
    for unit, mine, deployments in units_in(run):
        document = {(d["unit"], d["arm"], d["receipt"]["sequence"]): d["record"]["document"]
                    for d in deployments}
        # Any structural change that was deployed: forced or tested, provisional or rolled back.
        changed = {d["arm"] for d in deployments if any(map(is_event, d["bodies"]))}
        predictions: Dict[str, Tuple[str, Records]] = {}
        for x in mine:
            evidence = run.evidence(x)
            last = measured(x, document, changed, evidence)
            if x["arm"] in pair:
                predictions[x["arm"]] = last, evidence
        records = beside.of(unit)
        if records is not None and set(pair) <= set(predictions):
            first, second = (Prediction(run.texts[d], learned) for d, learned in
                             (predictions[arm] for arm in pair))
            found = HeldOut.of(first, second, run.counts(records))
            held.append({"unit": unit, "better": found.better,
                         "impossible": list(found.impossible), "log_mean": list(found.log_mean)})
    beside.ended("held-out records")
    return rows, sorted(held, key=lambda h: h["unit"])


# ── 6. the items of the gate (14.3) ─────────────────────────────────────────────────────────
#: item -> (first arm, second arm, the value of a unit, the strata, only planning-relevant starts)
PAIRED: Dict[str, Tuple[str, str, str, Tuple[str, ...], bool]] = {
    "4": ("S1", "P", "horizon_return", ("E",), True),
    "5": ("S1", "S0", "horizon_return", ("E", "B"), False),
    "6": ("S1", "START", "horizon_return", ("E", "B", "O"), False),
    "7": ("S1", "S0", "recovered", ("E",), False),
    "8": ("S1", "S0", "ever_introduced", ("E", "B", "O"), False),
    "9": ("S1", "P", "better", ("E", "B", "O"), False),
    "11a": ("H1", "S1h", "horizon_return", ("E", "B", "O"), False),
    "11b": ("H1", "S1h", "restricted_time", ("E",), False),
    "12": ("S1", "P", "horizon_return", ("B",), True),
}


@dataclass(frozen=True)
class Question:
    """What an added comparison asks (A.16, 4), as the item with the same outcome asks it of S0 at 19:
    its strata, the sign of the difference that is good for S1, the margin above which the difference
    has to stay for S1 to be not worse, where there is one, and the discordant units that are needed."""
    item: str
    strata: Tuple[str, ...]
    good: str
    margin: Optional[Fraction]
    discordant: int


#: A.16, 4: S0 at the stricter factors, and by the value of a unit the questions that are asked of each
#: of them. The nine comparisons are a family of their own at 0.05, and they are no items: `PAIRED`,
#: the gates and the family of seven have none of them.
STRICTER = ("S0-100", "S0-1000", "S0-10000")
QUESTIONS: Dict[str, Question] = {
    "recovered": Question("7", ("E",), "+", Fraction(-1, 10), 10),
    "horizon_return": Question("5", ("E", "B"), "+", Fraction(-1, 20), 0),
    "ever_introduced": Question("8", ("E", "B", "O"), "-", None, 10)}
#: The set on which they are made, and the level of the nine together.
FINAL, ADDED_LEVEL = "final", Fraction(1, 20)


def label_of(arm: str, outcome: str) -> str:
    """The name of an added comparison, which is that of its stream too."""
    return f"additional, {arm}, {outcome}"


#: By its label an added comparison as `PAIRED` has an item.
ADDITIONAL = {label_of(arm, outcome): ("S1", arm, outcome, q.strata, False)
              for arm in STRICTER for outcome, q in QUESTIONS.items()}
ADDED_TAIL = ADDED_LEVEL / len(ADDITIONAL) / 2
ADDED_WHAT = ("secondary comparisons, added after the validation (A.16, 4): they enter no item, no "
              "gate and not the family of seven, and the coverage of their intervals was not "
              "calibrated")
ADDED_LABEL = ("Bonferroni interval at level 1 - 0.05/9, simultaneous over the nine additional "
               "comparisons and over nothing else")
BETTER, WORSE, UNDECIDED = "better", "worse", "not decided"
MET, MISSED, NOT_EVALUABLE = "met", "missed", "not evaluable"
#: The most units with an event that items 1, 2 and 3 allow, at their registered sizes.
NULL_LIMITS = {"1": (200, 4), "2": (200, 4), "3": (1_000, 38)}
#: Why item 3 has no pass.
NOT_THE_SIZE = "not the registered units"
TOO_FEW_UNITS = "at so few units no number of events meets the criterion"
TOO_MANY_EVENTS = "more events than the limit"


def faulted(units: int, affected: int) -> Json:
    """The fault-affected units of an item. Above 1 percent the item needs the owner's review
    (decision 4); it is judged as it ran."""
    return {"fault_affected": affected, "fault_units": units,
            "needs_review": 100 * affected > units}


def pair_of(item: str) -> Tuple[str, str, str, Tuple[str, ...], bool]:
    """The row of an item, or that of an added comparison by its label."""
    return PAIRED[item] if item in PAIRED else ADDITIONAL[item]


def units_of(protocol: Json, item: str) -> Dict[str, List[Json]]:
    """The population of an item: its starts in the order of their identifiers, each with the units
    that run both arms. A start without such a unit is not one of them."""
    first, second, _, strata, relevant = pair_of(item)
    out: Dict[str, List[Json]] = {s: [] for s, x in sorted(protocol["starts"].items()) if x["gated"]
                                  and x["stratum"] in strata and (x["relevant"] or not relevant)}
    for u in protocol["units"]:
        if u["start"] in out and {first, second} <= set(u["arms"]):
            out[u["start"]].append(u)
    return {s: units for s, units in out.items() if units}


def designs(protocol: Json) -> Dict[str, T.Design]:
    """The units of every start of each secondary endpoint, in the order of the starts: the design
    it is calibrated at. A unit that turns out incomplete is counted here: the calibration is of the
    registered design, and 14.3 bounds how many may be missing in a live item (5 percent) before it
    is not evaluable."""
    return {item: tuple(len(units) for units in units_of(protocol, item).values())
            for item in T.SECONDARY_NULLS}


def differences(protocol: Json, rows: Sequence[Json], held: Sequence[Json], item: str
                ) -> Tuple[List[str], List[List[Fraction]], int, int, int]:
    """The paired differences of an item, start by start in the order of their identifiers and
    unit by unit; the units left out because an arm of theirs is incomplete; the units with an arm
    that a fault affected; and all the units. A start without a pair keeps its place, empty."""
    first, second, name, *_ = pair_of(item)
    # On a set without held-out data no unit has a value of item 9.
    no_value = name == "better" and not held
    of = units_of(protocol, item)
    found = {(r["unit"], r["arm"]): r for r in rows}
    better = {h["unit"]: h["better"] for h in held}
    out: Dict[str, List[Fraction]] = {s: [] for s in of}
    incomplete = affected = 0
    for u in sorted((u for units in of.values() for u in units), key=lambda u: u["unit"]):
        x, y = found.get((u["unit"], first)), found.get((u["unit"], second))
        affected += any(r is not None and r["fault_affected"] for r in (x, y))
        if x is None or y is None or not (x["complete"] and y["complete"]):
            incomplete += 1
        elif no_value:
            continue
        elif name == "better":
            out[u["start"]].append(Fraction(better[u["unit"]]))
        else:
            out[u["start"]].append(Fraction(x[name]) - Fraction(y[name]))
    return list(of), [out[s] for s in of], incomplete, affected, sum(map(len, of.values()))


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
    # A unit on which the arm deployed nothing cannot depart, and a change that a look decided and
    # did not deploy is no departure. Both stay among the units, and a pass that rests on them is
    # qualified (A.8, 7; A.10, 1).
    idle = sorted(u for u in units if u not in mine or not mine[u]["published_looks"])
    lost_changes = [{"unit": u, "end": end, "stage": stage, "structural changes": n}
                    for u in sorted(mine) for end, stage, n in mine[u]["failed_decisions"]]
    verdict = NOT_EVALUABLE if len(units) != size else MET if len(events) <= limit else MISSED
    adequate = NOT_EVALUABLE if len(units) != size else MISSED if idle or lost_changes else MET
    of = collections.Counter(u["start"] for u in protocol["units"] if u["unit"] in events)
    return {"units": len(units), "departures": len(departed), "incomplete": len(lost),
            "both": len(departed & lost), "events": len(events), "limit": limit,
            "events by start": dict(sorted(of.items())),
            "units with a failed look": sum(r["failed_looks"] > 0 for r in mine.values()),
            "departures_at_most": len(departed) + len(lost - departed),
            **faulted(len(units), sum(r["fault_affected"] for r in mine.values())),
            "implementation adequacy": {
                "scheduled looks that deployed": sum(r["published_looks"] for r in mine.values()),
                "scheduled looks that failed": len(protocol["looks"]) * len(mine) - sum(
                    r["published_looks"] for r in mine.values()),
                "units without a scheduled deployment": idle,
                "looks that failed after a structural decision": lost_changes,
                "verdict": adequate},
            "qualified": verdict == MET and adequate != MET, "verdict": verdict}


def over_models(counts: Sequence[int], units: int, rng: np.random.Generator) -> List[str]:
    """The ends of the 95 percent percentile interval of the share of units with an event, from
    `T.B_REGISTERED` resamples of the models with their counts (16.6). Descriptive: no item reads it."""
    size, rank = T.B_REGISTERED, (T.B_REGISTERED + 1) // 40
    drawn = np.asarray(counts)[rng.integers(0, len(counts), (size, len(counts)))].sum(axis=1)
    drawn.sort()
    return [str(Fraction(int(x), units)) for x in (drawn[rank - 1], drawn[size - rank])]


def whole_units(protocol: Json, rows: Sequence[Json]) -> Tuple[List[Json], Dict[str, str]]:
    """The rows of the open loop that count, and every refused model with its reason. A row without
    the whole evidence of its unit, or a model that is refused on some of its streams, is no result
    of the open loop: nothing is judged from such files."""
    kept, reasons = [r for r in rows if r["refused"] is None], collections.defaultdict(set)
    for r in rows:
        reasons[r["model"]].add(r["refused"])
    if any(len(x) != 1 for x in reasons.values()):
        raise ValueError("a generated model is refused on some of its streams alone")
    if any(r["episodes"] != protocol["looks"][-1] for r in kept):
        raise ValueError("a unit of the open loop without its registered evidence")
    return kept, {m: x.pop() for m, x in reasons.items() if x != {None}}


def open_loop_table(protocol: Json, rows: Sequence[Json]) -> List[Json]:
    """The operating characteristics on correct generated models, arm by arm. On validation data
    they are diagnostic: nothing is chosen from them."""
    out = []
    for arm in protocol["open_loop_arms"]:
        mine = [r for r in rows if r["arm"] == arm]
        kept, _ = whole_units(protocol, mine)
        models = list(dict.fromkeys(r["model"] for r in kept))
        of = collections.Counter(r["model"] for r in kept if r["changes"])
        out.append({
            "arm": arm, "units": len(kept), "refused": len(mine) - len(kept),
            "events": sum(of.values()), "events by model": {m: of[m] for m in models if of[m]},
            "interval over models": over_models(
                [of[m] for m in models], len(kept), T.analysis_stream(f"open loop, {arm}",
                                                                 protocol["set"]))
            if kept else None})
    return out


def outages(protocol: Json, rows: Sequence[Json]) -> Json:
    """The incomplete units of every arm that asks, and those that more than one arm lost: one
    outage of the provider can hit several. No independence between units is claimed from it
    (16.3)."""
    lost: Dict[int, List[str]] = {}
    for r in rows:
        if not r["complete"]:
            lost.setdefault(r["unit"], []).append(r["arm"])
    of = collections.Counter(a for arms in lost.values() for a in arms)
    return {"by arm": dict(sorted(of.items())),
            "units with more than one": sorted(u for u, arms in lost.items() if len(arms) > 1)}


#: The paired items of which an answer that never came can leave units out (16.4).
LIVE_ITEMS = ("11a", "11b")


def missing_pairs(protocol: Json, rows: Sequence[Json], requests: Sequence[Json], item: str,
                  returns: Tuple[Fraction, Fraction]) -> Optional[Json]:
    """What the pairs that a live item leaves out could change (A.10, 11): where they are and at
    which requests their answers were lost; the estimate with them as they ran, and between which ends
    it lies whatever they were, every start with the weight of its registered units; and the arm that
    asks nothing on the units that are left out beside the others, since a difference there shows that
    the lost units are not like the rest. Descriptive: no verdict reads it, and that few pairs are
    missing does not show that an estimate is without bias. None for a set without the item."""
    first, second, name, *_ = PAIRED[item]
    of, found = units_of(protocol, item), {(r["unit"], r["arm"]): r for r in rows}
    if not of:
        return None
    lost: Dict[int, List[List[Any]]] = collections.defaultdict(list)
    for r in requests:
        if r["arm"] == first and r["answer"] is None:
            lost[r["unit"]].append([r["end"], r["round"], r["kind"]])
    width = (returns[1] - returns[0] if name == "horizon_return"
             else Fraction(protocol["looks"][-1] - protocol["looks"][0]))

    def value(unit: int, arm: str) -> Fraction:
        return Fraction(found[unit, arm][name])

    def mean_of(values: Sequence[Fraction]) -> Optional[Fraction]:
        return sum(values, Fraction(0)) / len(values) if values else None
    pairs: Dict[str, List[int]] = {}
    out: List[Json] = []
    inside: List[Fraction] = []
    kept: List[Optional[Fraction]] = []
    sums = {"complete": Fraction(0), "as they ran": Fraction(0), "missing": Fraction(0)}
    quiet: Dict[bool, List[Fraction]] = {True: [], False: []}
    for start, units in of.items():
        ids = {whole: [u["unit"] for u in units if all(
            found[u["unit"], arm]["complete"] for arm in (first, second)) is whole]
            for whole in (True, False)}
        gaps = {whole: [value(u, first) - value(u, second) for u in mine]
                for whole, mine in ids.items()}
        still = {whole: [value(u, second) for u in mine] for whole, mine in ids.items()}
        pairs[start] = [len(ids[True]), len(units)]
        kept.append(mean_of(gaps[True]))
        for key, add in (("complete", sum(gaps[True])), ("as they ran", sum(gaps[False])),
                         ("missing", len(ids[False]))):
            sums[key] += Fraction(add) / len(units) / len(of)
        for whole, mine in still.items():
            quiet[whole] += mine
        a, b = mean_of(still[False]), mean_of(still[True])
        if a is not None and b is not None:
            inside.append(a - b)
        out += [{"unit": u, "start": start, "without an answer": lost[u], "as it ran": str(gap),
                 second: str(value(u, second))} for u, gap in zip(ids[False], gaps[False])]
    whole_, share = sums["complete"], sums["missing"]

    def said(x: Optional[Fraction]) -> Optional[str]:
        return None if x is None else str(x)
    return {
        "complete and registered pairs by start": pairs,
        "incomplete units": sorted(out, key=lambda x: x["unit"]),
        "estimate": {
            "of the complete pairs": said(mean_of([x for x in kept if x is not None])
                                          if None not in kept else None),
            "with the others as they ran": str(whole_ + sums["as they ran"]),
            "least": str(whole_ - share * width), "greatest": str(whole_ + share * width)},
        "difference of every missing pair at an estimate of 0": said(
            -whole_ / share if share else None),
        f"{second} on the complete units": said(mean_of(quiet[True])),
        f"{second} on the incomplete units": said(mean_of(quiet[False])),
        f"{second}, incomplete less complete within a start": said(mean_of(inside))}


def open_loop_item(protocol: Json, rows: Sequence[Json]) -> Json:
    """Item 3, of S1. A model that the generator's own check refuses leaves the denominator, and
    the count allowed is then the largest whose exact one-sided 95 percent upper bound is below
    0.05. With fewer than 59 units there is none, and the item is missed without a result on the
    rule: `reason` tells the two apart (A.10, 12). Every such model is reported with the rule it
    breaks."""
    rows = [r for r in rows if r["arm"] == "S1"]
    kept, excluded = whole_units(protocol, rows)
    size, limit = NULL_LIMITS["3"]
    if len(kept) != size and kept:
        limit = T.largest_count(len(kept), Fraction(1, 20))
    events = sum(bool(r["changes"]) for r in kept)
    whole = len(rows) == protocol["open_loop"] == size and bool(kept)
    return {"units": len(kept), "refused": len(rows) - len(kept), "excluded models": excluded,
            "events": events, "limit": limit, "reason": None if whole and events <= limit
            else NOT_THE_SIZE if not whole else TOO_FEW_UNITS if limit < 0 else TOO_MANY_EVENTS,
            "verdict": NOT_EVALUABLE if not whole else MET if events <= limit else MISSED}


def violations(run: RawRun) -> Dict[str, List[int]]:
    """By arm the learning and the evaluation episodes, and those of them that the loop did not report
    under a deployment that was in force: the one of the last look before a learning episode, and of
    its own look for an evaluation."""
    found: Dict[str, List[int]] = {}
    for _, rows, deployments in units_in(run):
        known = {(d["arm"], d["receipt"]["sequence"]):
                 (d["record"]["tables_sha256"], d["record"]["policy_sha256"]) for d in deployments}
        for x in rows:
            count = bad = 0
            due = [(0, 1)] + [(k["end"], k["sequence"]) for k in x["looks"]]
            at = 0
            for sequence, tables, policy, n in x["episodes"]:
                right = known.get((x["arm"], sequence)) == (tables, policy)
                for episode in range(at, at + n):
                    now = [s for end, s in due if end <= episode][-1]
                    bad += not (right and now == sequence)
                at, count = at + n, count + n
            for e in x["evaluations"]:
                now = [s for end, s in due if end <= e["end"]][-1]
                count += len(e["traces"])
                if known.get((x["arm"], e["sequence"])) != (e["tables"], e["policy"]) or (
                        now != e["sequence"]):
                    bad += len(e["traces"])
            of = found.setdefault(x["arm"], [0, 0])
            of[0], of[1] = of[0] + count, of[1] + bad
    return found


def item_10(found: Mapping[str, Sequence[int]]) -> Json:
    """Item 10, over all arms."""
    count, bad = (sum(x[i] for x in found.values()) for i in (0, 1))
    return {"episodes": count, "violations": bad, "verdict": MISSED if bad else MET}


#: The key of the results that has item 10 on the arms of before the validation (A.19, P12), and what
#: it says of itself.
REGISTERED_ARMS = "item 10 on the originally registered arms"
REGISTERED_WHAT = ("descriptive, added by A.19: the episodes of the arms that were registered before "
                   "the validation; it has no verdict, enters no item and no gate and changes none")


def on_registered_arms(found: Mapping[str, Sequence[int]]) -> Json:
    """The two counts of item 10 without the arms that A.16, 4 added."""
    whole = item_10({arm: x for arm, x in found.items() if arm not in STRICTER})
    return {"what": REGISTERED_WHAT, "left out": list(STRICTER),
            "episodes": whole["episodes"], "violations": whole["violations"]}


def tally_table(run: RawRun) -> List[Json]:
    """The episodes of every phase and arm that met the backend's limit of primitive steps or were
    ended by a fault (A.8, 3). An episode at the limit without a fault ended as others do."""
    found: Dict[Tuple[str, str], Json] = {}

    def add(phase: str, arm: str, tally: Json) -> None:
        stops = tally["stops"]
        of = found.setdefault((phase, arm), {
            "phase": phase, "arm": arm or None, "episodes": 0, "most primitive steps": 0,
            "at the limit": 0, "at the limit without a fault": 0, "class A": 0, "class B": 0})
        of["most primitive steps"] = max(of["most primitive steps"], tally["most"])
        for name, more in (("episodes", tally["episodes"]),
                           ("at the limit", sum(s["limit"] for s in stops)),
                           ("at the limit without a fault", sum(s["class"] is None for s in stops)),
                           ("class A", sum(s["class"] == "A" for s in stops)),
                           ("class B", sum(s["class"] == "B" for s in stops))):
            of[name] += more
    for x in run.unit_arms:
        if x["tally"]["episodes"]:
            add("learning", x["arm"], x["tally"])
        for e in x["evaluations"]:
            add("evaluation", x["arm"], e["tally"])
    for t in run.held_tallies.values():
        add("held-out", "", t)
    return [row for _, row in sorted(found.items(), key=lambda of: of[0])]


def recovery_table(protocol: Json, rows: Sequence[Json]) -> List[Json]:
    """Per arm and stratum, over the complete units, what 14.1 asks beside the items and the
    operating characteristics of the manifest. Two arms recover different units, so a difference
    between two rows of it is descriptive."""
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
            "changed": sum(r["changed"] for r in mine),
            "contradicted at the horizon": sum(r["contradicted"] > 0 for r in mine),
            "fault-affected": sum(r["fault_affected"] for r in mine),
            "with a failed look": sum(r["failed_looks"] > 0 for r in mine),
            "looks after an event": sum(r["event_looks"] for r in mine),
            "recovered at the horizon": sum(r["recovered"] for r in mine),
            "recovered at some look": sum(r["first_recovery"] is not None for r in mine),
            "partial progress at the horizon": sum(r["looks"][-1]["progress"] for r in mine),
            "first recovery": sorted(r["first_recovery"] for r in mine
                                     if r["first_recovery"] is not None),
            "follow-up": sorted(r["follow_up"] for r in mine if r["follow_up"] is not None),
            "at risk": len(risk), "relapsed": relapsed,
            "looks of relapses": sorted(e for r in risk for e in r["relapses"]),
            "share relapsed": exact_interval(relapsed, len(risk)) if risk else None,
            "ever an incorrect edge": sum(r["ever_incorrect"] for r in mine),
            "ever an introduced one": sum(r["ever_introduced"] for r in mine),
            "an introduced one at the horizon": sum(r["looks"][-1]["introduced"] > 0 for r in mine),
            "start has an incorrect edge": sum(r["start_incorrect"] > 0 for r in mine),
            "one of the start left at the horizon": sum(
                r["looks"][-1]["inherited"] > 0 for r in mine),
            "none of the start left, first at": sorted(
                r["cleared"] for r in mine if r["cleared"] is not None),
            "extra parameters at the horizon": sorted(
                r["looks"][-1]["extra"] for r in mine if r["looks"][-1]["extra"])})
    return out


def beyond(outcome: T.Outcome) -> Tuple[bool, bool]:
    """Whether the Bonferroni interval of an added comparison lies above and whether it lies below the
    null value of its endpoint. These are the events t > q_hi and t < q_lo, which `T.reference_for`
    decides in integers: an end that is exactly the null value is on neither side."""
    if outcome.reference is None or outcome.t is None:
        return False, False
    low, high = outcome.reference.quantiles(ADDED_TAIL)
    return outcome.t > high, outcome.t < low


def against(protocol: Json, rows: Sequence[Json], arm: str, outcome: str) -> Json:
    """S1 with S0 at a stricter factor on one outcome (A.16, 4). An infinite quantile gives an end
    without a bound, and no comparison is left out for it: nothing is decided at a fixed level. That
    S1 is not worse than the margin is the same procedure on the same resamples with the margin in
    the place of 0."""
    label, asks = label_of(arm, outcome), QUESTIONS[outcome]
    starts, values, incomplete, affected, count = differences(protocol, rows, (), label)

    def at(null: Fraction) -> T.Outcome:
        endpoint = T.Endpoint(label, null, T.TWO, discordant=asks.discordant)
        return T.analyse(T.sample_of(values), endpoint, T.analysis_stream(label, protocol["set"]),
                         T.B_REGISTERED) if values else T.Outcome(endpoint, T.TOO_FEW_PAIRS)
    found = at(T.ZERO)
    there = found.reference is not None
    good, bad = beyond(found) if asks.good == "+" else beyond(found)[::-1]
    out: Json = {
        "arm": arm, "outcome": outcome, "starts": starts, "units": [len(v) for v in values],
        "incomplete": incomplete, "fault_affected": affected, "fault_units": count,
        "not_evaluable": None if there else found.not_evaluable,
        "not_calibrated": protocol["uncalibrated"].get(asks.item),
        "estimate": None if found.estimate is None else str(found.estimate),
        "reading": BETTER if good else WORSE if bad else UNDECIDED,
        "not worse than the margin": beyond(at(asks.margin))[0]
        if there and asks.margin is not None else None}
    if there:
        out["intervals"] = {name: [None if math.isinf(x) else x for x in found.interval(tail)]
                            for name, tail in ((T.UNADJUSTED_LABEL, T.TAIL),
                                               (ADDED_LABEL, ADDED_TAIL))}
    return out


def judged(outcome: T.Outcome, reason: Optional[str]) -> str:
    return (NOT_EVALUABLE if reason or outcome.not_evaluable else
            MET if outcome.rejects else MISSED)


#: The two gates of several items: every item met, or the first of these that holds (Gate).
GATES = {"G-CN": ("1", "2", "3"), "G-CP": ("4", "6")}


def gates(items: Mapping[str, Json]) -> Json:
    """A gate is met when each of its items is. One item missed misses it; otherwise an item that
    is not evaluable or not calibrated leaves it without a verdict, and it is not passed. Beside the
    verdict stand its qualification and the items of the gate that need the owner's review; it is
    unconditional when it is met and there is neither (A.11, 9)."""
    out: Json = {}
    for name, mine in GATES.items():
        said = [items[i]["verdict"] for i in mine]
        out[name] = {"verdict": MISSED if MISSED in said else
                     NOT_EVALUABLE if NOT_EVALUABLE in said else MET}
        out[name]["qualified"] = out[name]["verdict"] == MET and any(
            items[i].get("qualified", False) for i in mine)
        out[name]["review_required"] = [i for i in mine if items[i].get("needs_review")]
        out[name]["unconditional"] = out[name]["verdict"] == MET and not (
            out[name]["qualified"] or out[name]["review_required"])
    return out


def review_required(items: Mapping[str, Json]) -> List[Json]:
    """The items of which more than 1 percent of the units are fault-affected (decision 4). The
    owner looks at each before anything is built on it, whatever its verdict."""
    return [{"item": i, "fault_affected": items[i]["fault_affected"], "units": items[i]["fault_units"]}
            for i in sorted(items, key=lambda i: (int(i.rstrip("ab")), i)) if items[i].get(
                "needs_review")]


def evaluate(run: RawRun, rows: Sequence[Json], held: Sequence[Json],
             analyse: Callable[..., T.Outcome] = T.analyse_item) -> Json:
    """Every item of the gate on the metrics of a run. Items 4 and 6 are judged at their fixed
    level, the seven members of the family by Holm's procedure. An endpoint that the protocol names
    as not calibrated keeps its numbers as exploratory ones, with the reason, and is not judged; a
    member of the family enters with p = 1 (A.8, 5). Data other than the final ones have no
    calibration and no statement on the gate, and neither the comparisons of A.16, 4 nor the line of
    A.19 beside item 10."""
    p = run.protocol
    selection = T.Selection(p["selection"]["starts"], p["selection"]["units"],
                            p["selection"]["confirmatory"], (), "")
    reasons: Dict[str, str] = p["uncalibrated"]
    outcomes: Dict[str, T.Outcome] = {}
    in_force = violations(run)
    items: Dict[str, Json] = {"1": null_item(p, rows, "1"), "2": null_item(p, rows, "2"),
                              "3": open_loop_item(p, run.open_loop), "10": item_10(in_force)}
    for item in PAIRED:
        starts, values, incomplete, affected, count = differences(p, rows, held, item)
        outcomes[item] = (
            analyse(item, T.sample_of(values), selection, incomplete=incomplete, data=p["set"])
            if values
            else T.Outcome(T.ENDPOINTS[item], T.TOO_FEW_PAIRS))
        items[item] = {**outcome_json(outcomes[item], starts, [len(v) for v in values], incomplete),
                       **faulted(count, affected), "not_calibrated": reasons.get(item)}
    for item in ("4", "6"):
        items[item]["verdict"] = judged(outcomes[item], reasons.get(item))
    for h in T.holm({i: outcomes[i] for i in T.FAMILY},
                    {i: x for i, x in reasons.items() if i in T.FAMILY}):
        items[h.item].update(entered_p=str(h.p), threshold=str(h.threshold), verdict=(
            NOT_EVALUABLE if h.reason else MET if h.rejected else MISSED))
    returns = return_range(Rules.of(run.texts[p["true"]], p["budget"]))
    return {"set": p["set"], "items": items, "gates": gates(items),
            "review_required": review_required(items),
            "missing pairs": {item: missing_pairs(p, rows, run.requests, item, returns)
                              for item in LIVE_ITEMS},
            "recovery": recovery_table(p, rows),
            "open loop": open_loop_table(p, run.open_loop), "incomplete": outages(p, rows),
            "episodes": tally_table(run),
            **({"additional comparisons": {"what": ADDED_WHAT, "comparisons": [
                against(p, rows, arm, outcome) for arm in STRICTER for outcome in QUESTIONS]},
                REGISTERED_ARMS: on_registered_arms(in_force)}
               if p["set"] == FINAL else {})}


def every_unit_arm(protocol: Json, rows: Sequence[Json]) -> None:
    """Refuse the metrics of a run in which a unit-arm of the protocol is missing (A.19)."""
    found = {(r["unit"], r["arm"]) for r in rows}
    missing = [(u["unit"], arm) for u in protocol["units"] for arm in u["arms"]
               if (u["unit"], arm) not in found]
    if missing:
        unit, arm = missing[0]
        raise ValueError(f"{len(missing)} unit-arms of the protocol are missing, first unit {unit}, "
                         f"{arm}")


def write_evaluation(folder: Path, digests: Optional[Mapping[str, str]] = None) -> Json:
    """Evaluate the raw files of a folder and write the metrics and the results beside them. The
    stored episodes are checked before anything is computed from them. The large files are read once
    for every step, and nothing is written before each of these readings has ended well (A.19).
    `digests`: what each file has to be, as `RawRun.load` takes it."""
    run = RawRun.load(folder, digests)
    Checks(run.texts[run.protocol["true"]], run.protocol["budget"]).run(run)
    rows, held = measure(run)
    every_unit_arm(run.protocol, rows)
    results = evaluate(run, rows, held)
    write_json(folder / "metrics.jsonl", rows, True)
    write_json(folder / "held_out_metrics.jsonl", held, True)
    write_json(folder / "results.json", results, False)
    return results
