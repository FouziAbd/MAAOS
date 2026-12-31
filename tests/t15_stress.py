"""T15, amendment A.19 (P8, P9; K4 to K6): a made-up run at the size of the final run.

It shows what the assembly, the evaluation and the verifier need at that size, and that the verifier
reaches its last check on a run with every kind of row. It has no scientific meaning and is not
committed. Nothing of it is a result.

What is real: the registered units with their arms and their order, the start models, the changes (admissible
ones, from the lists of the learner), the documents, lineages, logs, values, tables, digests, chains
and seals, the ledger and the answers of the live pass, the parts, and every step of the runner from
there. What is made up: the episodes, drawn from the true model by a sampler of this file under seeds
of its own; when a change is made; the policies, which are the reference policy with
another `bound` block; the texts of the answers, which have the lengths of those of T14.

    python -B -m tests.t15_stress build --out FOLDER
    python -B -m tests.t15_stress assemble|evaluate|study-input|kill|report --out FOLDER ...

What stands in for something that the final run will have is in `STANDS_IN`, and in the report."""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import dataclasses
import functools
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import resource
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional,
                    Sequence, Set, Tuple, cast)
from unittest import mock

import numpy as np

from pomdp import admissible as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import session as N
from pomdp.bundle import planning_digest
from pomdp.compile import observation_text, problem_digest
from pomdp.fit import Transition, fitted_domain
from pomdp.generation import accept
from pomdp.repair import RepairRequest
from tests import t12_corpus as C
from tests import t13_data as G
from tests import t13_eval as E
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_runs as R
from tests import t15_stats as T
from tests import test_t15_runs as runs
from tests.test_t15_screen import source_now

Json = Dict[str, Any]
Operations = Tuple[P.Operation, ...]
#: Every seed of this file is the digest of a name that begins like this. No registered seed is. The
#: number at its end is the first with which the small set of the tests has every kind of event.
LABEL = "t15|stress|39"
#: The generated models of the open loop stand at other indices than every registered one.
ELSEWHERE = 20_000
#: The arms whose learning episodes are the same ones in another order between two looks: other rows,
#: and where two of them have one model, one policy. So the set has about as many policies as the
#: final run, where the arms of a unit have the same seeds.
SHARED = {**{arm: "S0" for arm in I.HISTORICAL}, "S1h": "S1", "H1": "S1"}
#: What the executive says when a policy has no action to offer, the one fault of the validation run.
NO_ACTION = ("planner_computation_failure: the belief planner chose no action: no alpha vector belongs "
             "to an allowed action")
HIDDEN = "observation_failure: the state after the attempt could not be read"
RESAMPLES = 399
STANDS_IN = (
    "the manifest of the final run is made in memory from the committed files and is not committed",
    "its approval, and that of a live budget, are made up",
    "the files of this folder are not asked of git; every other file is",
    "the units of the open loop are drawn from generated models that no set has, under other seeds",
    f"{RESAMPLES} resamples from a stream of the tests are in the place of the registered ones",
    "the policies are the reference policy with another block `bound`, longer or shorter")


class StressError(RuntimeError):
    """The made-up run cannot be made, or lacks something that it has to have."""


def seed(*names: Any) -> int:
    return int(DP.sha256("|".join(map(str, (LABEL, *names))).encode())[:16], 16)


def numbers(*names: Any) -> np.random.Generator:
    """A random stream of this file, by its name."""
    return np.random.default_rng(seed(*names))


@dataclasses.dataclass(frozen=True)
class Scale:
    """How large and how varied a set is. `pieces`: the episodes that evidence is put together from;
    `traces`: those of the evaluations; `choices`: the changes that a learner of a start chooses
    from; `rare`: how often a look fails, or a fault of class B closes a learner; `faults`: the
    shares of episodes under P that a fault of class A ends, one of them for each unit; `heavy`:
    whether one unit has a fault in every episode."""
    pieces: int
    traces: int
    choices: int
    rare: float
    faults: Tuple[float, ...]
    heavy: bool


FULL = Scale(6_000, 60_000, 12, 0.008, (0.0, 0.05, 0.3, 0.6), True)
SMALL = Scale(300, 600, 4, 0.12, (0.0, 0.2), False)


# ── 1. the episodes ─────────────────────────────────────────────────────────────────────────
class Piece(NamedTuple):
    """An episode as a run records it: its records by number, its line, the sum of the digests of its
    records, what is said of its stop but for its position, and whether it ended at the goal."""
    records: Tuple[int, ...]
    line: str
    digest: int
    stop: Optional[Json]
    arrived: bool


class Walk(NamedTuple):
    records: List[int]
    primitive: List[int]
    skills: List[str]
    goal: bool


def stop_of(end: str, reason: str, primitive: int, class_: Optional[str], began: bool = True) -> Json:
    return {"end": end, "reason": reason, "primitive": primitive, "limit": primitive >= L.BACKEND_STEPS,
            "hidden": class_ == "B", "began": began, "class": class_}


class World:
    """The true model, and episodes of it: `pieces` for the evidence and `traces` for the
    evaluations, each by how well the agent did. An agent that did well follows a shortest way to
    the goal but for one step in ten."""
    QUALITY = {"good": 0.1, "fair": 0.4, "poor": 1.0}

    def __init__(self, scale: Scale) -> None:
        start = D.true_start()
        self.document, self.values = start.document, DP.true_values(D.true_bytes())
        self.model = I.Model(self.document, self.values.by_name())
        self.rules = V.Rules.of(self.document, D.BUDGET)
        self._channels = [c.name for c in self.model.m.channels]
        self.records: List[E.Record] = []
        self.transitions: List[Optional[Transition]] = []
        self._number: Dict[E.Record, int] = {}
        self._rows: Dict[Any, Tuple[List[Tuple[Any, int]], List[float]]] = {}
        self._start = sorted(self.model.g.initial_support(), key=lambda x: sorted(x[0]))
        self._offers = self._graph()
        self.pieces: List[Piece] = []
        self.whole: Dict[str, np.ndarray] = {}
        self.faulted: Dict[str, np.ndarray] = {}
        self.limit = 0                                    # an episode at the limit of the backend
        self.traces: Dict[str, List[Tuple[str, str]]] = {}
        self._make(scale)
        counts = np.zeros((len(self.pieces), len(self.records)), dtype=np.int32)
        for i, piece in enumerate(self.pieces):
            np.add.at(counts[i], list(piece.records), 1)
        self.counts = counts
        self.digests = [V.record_number(r) for r in self.records]

    def _row(self, state: Any, action: Any) -> Tuple[List[Tuple[Any, int]], List[float]]:
        """The states that a call can lead to, each with the number of its record, and their weights."""
        key = state, action.name
        if key not in self._rows:
            found = sorted(self.model.m.step(state, action).items(), key=lambda x: (
                sorted(x[0][0]), sorted(x[0][1][0]), x[0][1][1]))
            out = []
            for (post, (seen, symbols)), _ in found:
                record = ("step", state, action.name, post, symbols)
                out.append((post, self._numbered(record, Transition(
                    state, action.name, post, observation_text(seen, symbols, self._channels)))))
            self._rows[key] = out, [float(p) for _, p in found]
        return self._rows[key]

    def _numbered(self, record: E.Record, transition: Optional[Transition]) -> int:
        if record not in self._number:
            self._number[record] = len(self.records)
            self.records.append(record)
            self.transitions.append(transition)
        return self._number[record]

    def _graph(self) -> Dict[Any, Tuple[List[Any], Any]]:
        """For every state that is not a goal the calls that apply, and one on a shortest way."""
        offers: Dict[Any, List[Any]] = {}
        todo = [s for s, _ in self._start]
        for s in todo:
            self._numbered(("initial", s), None)
        while todo:
            state = todo.pop()
            if state in offers or self.model.g.is_goal(state):
                continue
            offers[state] = [a for a in self.model.g.actions if self.model.m.applicable(state, a)]
            todo += [post for a in offers[state] for post, _ in self._row(state, a)[0]]
        far = {s: math.inf for s in offers}
        for _ in offers:
            for s, actions in offers.items():
                far[s] = 1 + min(far.get(post, 0) for a in actions for post, _ in self._row(s, a)[0])
        return {s: (actions, min(actions, key=lambda a: min(
            far.get(post, 0) for post, _ in self._row(s, a)[0]))) for s, actions in offers.items()}

    def _walk(self, rng: random.Random, astray: float) -> Walk:
        state = rng.choices([s for s, _ in self._start], [float(p) for _, p in self._start])[0]
        out = Walk([self._number["initial", state]], [], [], False)
        while len(out.skills) < D.BUDGET:
            offered, best = self._offers[state]
            action = rng.choice(offered) if rng.random() < astray else best
            posts, weights = self._row(state, action)
            state, record = rng.choices(posts, weights)[0]
            out.records.append(record)
            out.skills.append(action.skill)
            out.primitive.append(1 if action.skill in V.ONE_STEP else rng.randint(1, 3))
            if self.model.g.is_goal(state):
                return out._replace(goal=True)
        return out

    def _make(self, scale: Scale) -> None:
        rng = random.Random(seed("episodes"))
        digests: Dict[int, int] = {}

        def piece(records: Sequence[int], line: str, stop: Optional[Json], arrived: bool = False) -> int:
            for r in records:
                digests.setdefault(r, V.record_number(self.records[r]))
            self.pieces.append(Piece(tuple(records), line, sum(digests[r] for r in records) % L.MODULUS,
                                     stop, arrived))
            return len(self.pieces) - 1
        ended: Dict[str, List[int]] = collections.defaultdict(list)
        for quality, astray in self.QUALITY.items():
            made: List[int] = []
            told: List[Tuple[str, str]] = []
            while len(made) < scale.pieces // 3 or len(told) < scale.traces // 3:
                w = self._walk(rng, astray)
                n, steps = len(w.skills), sum(w.primitive)
                if len(made) < scale.pieces // 3:
                    stop = None
                    if not w.goal and rng.random() < 0.3:         # the limit of the backend as well
                        steps, stop = L.BACKEND_STEPS, stop_of(
                            "budget_exhausted", "budget_exhausted", L.BACKEND_STEPS, None)
                    made.append(piece(w.records, f"{'g' if w.goal else 'b'}{n}.{n}.{steps}", stop, w.goal))
                    cut = rng.randrange(n)
                    before, steps = w.records[:cut + 1], sum(w.primitive[:cut])
                    ended["A"].append(piece(before, f"f{cut}.{cut}.{steps}", stop_of(
                        "faulted", NO_ACTION, steps, "A")))
                    if len(made) % 5 == 0:                        # an episode that ends without a plan
                        made.append(piece(before, f"n{cut}.{cut}.{steps}", None))
                    if len(made) % 7 == 0:                        # the last attempt without its result
                        ended["B"].append(piece(before, f"f{cut + 1}.{cut}.{steps}", stop_of(
                            "faulted", HIDDEN, steps, "B")))
                    if len(made) % 11 == 0:                       # after the last whole attempt
                        ended["B"].append(piece(w.records, f"f{n}.{n}.{sum(w.primitive)}", stop_of(
                            "faulted", HIDDEN, sum(w.primitive), "B")))
                if len(told) < scale.traces // 3:
                    told.append(self._told(rng, w))
            self.whole[quality], self.traces[quality] = np.array(made), told
        ended["B"].append(piece([], "f0.0.0", stop_of("faulted", HIDDEN, 0, "B", began=False)))
        self.faulted = {kind: np.array(found) for kind, found in ended.items()}
        while (w := self._walk(rng, self.QUALITY["poor"])).goal:
            pass
        n = len(w.skills)
        self.limit = piece(w.records, f"b{n}.{n}.{L.BACKEND_STEPS}", stop_of(
            "budget_exhausted", "budget_exhausted", L.BACKEND_STEPS, None))

    def _told(self, rng: random.Random, w: Walk) -> Tuple[str, str]:
        """The attempts of a walk as an evaluation keeps them, with attempts that were refused."""
        letters, steps, room = "", 0, D.BUDGET - len(w.skills)
        for skill, primitive in zip(w.skills, w.primitive):
            while room > 0 and rng.random() < 0.12:
                letters, room = letters + rng.choice("ABCDE"), room - 1
            letters += chr(97 + self.rules.letters.index(skill))
            steps += primitive
        end = "g" if w.goal else "b" if len(letters) == D.BUDGET else "n"
        return letters + "*" * w.goal, f"{end}{len(letters)}.{len(letters)}.{steps}"

    def cut(self, rng: random.Random, text: str, class_: str) -> Tuple[str, str, Json]:
        """The attempts of an evaluation episode that a fault ended before its last one."""
        n = rng.randrange(max(len(text.rstrip("*")), 1))
        text = text[:n]
        steps = sum(1 for c in text if c.islower())
        whole = n - (class_ == "B" and n > 0 and text[-1].isupper())
        return text, f"f{n}.{whole}.{steps}", stop_of(
            "faulted", NO_ACTION if class_ == "A" else HIDDEN, steps, class_)


class Evidence:
    """The learning episodes of some arms of a unit. `seen` and `counts`: up to an end the records
    that are there, and how often. `closed_at`: the first fault of class B, or the horizon. With
    `closes` there is one, and with it every other rare end: an episode at the limit of the backend,
    a fault of class A and an episode that did not begin."""

    def __init__(self, world: World, rng: np.random.Generator, horizon: int, faults: float, closes: bool
                 ) -> None:
        follows = np.array([I.greedy(e) for e in range(horizon)])
        better = "good" if rng.random() < 0.6 else "fair"
        self.at = np.where(follows, rng.choice(world.whole[better], horizon),
                           rng.choice(world.whole["poor"], horizon))
        struck = rng.random(horizon) < faults
        self.at = np.where(struck, rng.choice(world.faulted["A"], horizon), self.at)
        if closes:
            self.at[int(rng.integers(horizon // 4, horizon - 1))] = rng.choice(world.faulted["B"])
            self.at[0], self.at[1] = world.limit, world.faulted["A"][0]
            self.at[-1] = world.faulted["B"][-1]
        self.ends = [e for e in N.GRID if e <= horizon]
        self.counts, self.seen = {}, {}
        so_far, last = np.zeros(len(world.records), dtype=np.int64), 0
        for end in self.ends:
            so_far = so_far + world.counts[self.at[last:end]].sum(axis=0)
            self.counts[end], self.seen[end], last = so_far, so_far > 0, end
        self._read(world)

    def again(self, world: World, rng: np.random.Generator) -> "Evidence":
        """The same episodes between any two looks, in another order."""
        out = copy.copy(self)
        out.at = np.concatenate([rng.permutation(self.at[a:b]) for a, b in zip([0, *self.ends],
                                                                             self.ends)])
        out._read(world)
        return out

    def _read(self, world: World) -> None:
        horizon = len(self.at)
        self.pieces = [world.pieces[i] for i in self.at]
        self.closed_at = next((e for e, p in enumerate(self.pieces) if p.stop is not None
                               and p.stop["class"] == "B"), horizon)
        lines, digests = [p.line for p in self.pieces], [p.digest for p in self.pieces]
        self.tally = L.Tally(horizon, max(int(x.rpartition(".")[2]) for x in set(lines)), [
            {"episode": e, **p.stop} for e, p in enumerate(self.pieces) if p.stop is not None],
            lines, digests)
        self.learned = [tuple(world.records[r] for r in p.records) for p in self.pieces]


# ── 2. a model, a start and a log ───────────────────────────────────────────────────────────
class Judged:
    """What a document says of every record: whether it is impossible, and which parameter it tells
    of on which side."""

    def __init__(self, text: str, world: World) -> None:
        self.model, self._text = E.RecordModel(json.loads(text)), text
        found = [self.model(r) for r in world.records]
        self.names = list(self.model.priors)
        self.against = np.array([x is None for x in found])
        self._u, self._n = (np.zeros((len(found), len(self.names)), dtype=np.int64) for _ in "un")
        for i, x in enumerate(found):
            for name, u, v in x or ():
                self._u[i, self.names.index(name)] += u
                self._n[i, self.names.index(name)] += u + v
        self._belief: Optional[I.Model] = None
        self._surprised: Dict[Tuple[int, ...], bool] = {}

    def values(self, counts: np.ndarray, of: str) -> DP.Values:
        """The posterior means of this evidence, named by a digest of it."""
        out = []
        for name, u, n in zip(self.names, (counts @ self._u).tolist(), (counts @ self._n).tolist()):
            a, b = self.model.priors[name]
            out.append(DP.ParameterValue(name, Fraction(a + u) / (a + b + n), u, n))
        return DP.Values(DP.FITTED, tuple(out), evidence_digest=of)

    def surprised(self, piece: Piece, world: World) -> bool:
        """Whether the belief under the document refutes an observation of the episode. A document
        that allows every record of it allows what was seen."""
        if not self.against[list(piece.records)].any():
            return False
        if piece.records not in self._surprised:
            if self._belief is None:
                self._belief = I.Model(json.loads(self._text))
            self._surprised[piece.records] = self._belief.surprised(
                [world.records[r] for r in piece.records[1:]])
        return self._surprised[piece.records]


class Start:
    """A start model with the changes that its learners choose from: splits and narrowings of the
    pool of the learner, among them some that a later record refutes, some that rest on another
    one, and the change that undoes the removal of the start where there is one."""

    def __init__(self, world: World, name: str, document: Json, choices: int) -> None:
        self.world, self.name, self.bench = world, name, H.Bench(DP.written_form(document))
        self._judged: Dict[str, Judged] = {}
        self._admitted: Dict[Tuple[int, str], Optional[Json]] = {}
        self._forced: Dict[int, List[Tuple[str, Operations]]] = {}
        origin, rng = self.bench.project(()), random.Random(seed(name, "changes"))
        inherited, often = self.judged(origin.text).against, world.counts.sum(axis=0)
        firm: List[Operations] = []
        frail: List[Tuple[float, int, Operations]] = []
        pool = self.bench.pool(origin.lineage)
        for c in rng.sample(pool, min(4 * choices, len(pool))):
            applied = A.admit(origin.lineage, c.operations)
            if isinstance(applied, A.Refusal):
                continue
            more = int(often[self.judged(applied.text).against & ~inherited].sum())
            if more:
                # The ones that about one episode in twenty refutes: they are tried and then rolled back.
                frail.append((abs(more / len(world.pieces) - 0.05), len(frail), c.operations))
            else:
                firm.append(c.operations)
        self.firm, self.frail = firm[:choices], [ops for *_, ops in sorted(frail)[:max(choices // 3, 1)]]
        self.resting: List[Operations] = []
        if self.firm:
            log = Log(self)
            log.adopt(H.TESTED, self.firm[0], 0, 0, {})
            made = [c.operations for c in self.bench.pool(log.head.lineage)
                    if log.head.names_in(c.operations)]
            self.resting = rng.sample(made, min(2, len(made)))
        self.repair: List[Operations] = []
        known = {s.id: s for s in D.starts()}.get(name)
        if known is not None and known.group in (D.SINGLE, D.DOUBLE) and not known.with_r2:
            self.repair = [step for step in D.direct_witness(known)[0]]
        #: The same for an arm that tests: an added effect is a forced repair and no tested change.
        self.tested_repair = [step for step in self.repair if A.tested_refusal(step) is None]

    def judged(self, text: str) -> Judged:
        if text not in self._judged:
            self._judged[text] = Judged(text, self.world)
        return self._judged[text]

    def admitted(self, head: H.Projection, category: str, operations: Operations) -> Optional[Json]:
        """The fields of the event that makes this change at a head, with new names for its
        parameters where the old ones are taken; None when the learner's own rules refuse it."""
        key = id(head), category + A.operations_key(operations)     # the bench keeps every head
        if key not in self._admitted:
            new = [op.name for op in operations if isinstance(op, P.AddParameter)]
            names = dict(zip(new, A.fresh_names(set(self.judged(head.text).names), len(new))))
            operations = tuple(H._with_parameters(op, names) for op in operations)
            applied = (A.tested_refusal(operations) if category == H.TESTED else None) or A.admit(
                head.lineage, operations)
            self._admitted[key] = None if isinstance(applied, A.Refusal) else {
                **H.stated(head, category, operations, applied), "text": applied.text}
        return self._admitted[key]

    def forced(self, record: int) -> List[Tuple[str, Operations]]:
        """The repairs that a record asks for which the start makes impossible, by the lists of the
        learner: those that allow it and refute no more, at most three."""
        if record not in self._forced:
            head, transition = self.bench.project(()), self.world.transitions[record]
            asked = cast(Any, SimpleNamespace(
                contradicted_records=lambda: [(0, 1, None)],
                evidence=SimpleNamespace(records=[transition])))
            reader, before = A.Reader(head.lineage), self.judged(head.text).against
            out: List[Tuple[str, Operations]] = []
            for category, listed in ((A.F1, A.relaxations), (A.F2, A.effects)):
                for operations in listed(reader, asked) if before[record] and transition else ():
                    made = self.admitted(head, category, operations)
                    if made is not None and len(out) < 3:
                        after = self.judged(made["text"]).against
                        if not after[record] and not (after & ~before).any():
                            out.append((category, operations))
            self._forced[record] = out
        return self._forced[record]


class Log:
    """The events of a unit under one arm and the head that they give."""

    def __init__(self, start: Start) -> None:
        self.start = start
        self.events: H.Log = ()
        self._plain: H.Log = ()                      # without what the head does not depend on
        self.head = start.bench.project(())

    def copy(self) -> "Log":
        out = Log(self.start)
        out.events, out._plain, out.head = self.events, self._plain, self.head
        return out

    def add(self, kind: str, look: int, end: int, details: Mapping[str, Any], **fields: Any) -> None:
        e = H.Event(len(self.events), kind, look, end, details=H.canonical_key(details), **fields)
        self.events += (e,)
        self._plain += (dataclasses.replace(e, look=0, boundary=0, details="{}"),)
        self.head = self.start.bench.project(self._plain)

    def adopt(self, category: str, operations: Operations, look: int, end: int,
              details: Mapping[str, Any]) -> bool:
        made = self.start.admitted(self.head, category, operations)
        if made is None:
            return False
        text = made["text"]
        self.add(H.CHANGE, look, end, {**details, "document": DP.sha256(text.encode())},
                 **{k: v for k, v in made.items() if k != "text"})
        if self.head.text != text or self.head.refused:
            raise StressError(f"{self.start.name}: the log gives another document than the change")
        return True

    def active(self, status: Optional[str] = None) -> List[H.Event]:
        now = H.statuses(self.events)
        return [e for e in self.events if e.kind != H.STATUS and now[e.number] in (
            (H.PROVISIONAL, H.PERMANENT) if status is None else (status,))]

    def without(self, e: H.Event) -> H.Projection:
        return self.start.bench.project(self._plain, frozenset({e.number}))

    def against(self, seen: np.ndarray, head: Optional[H.Projection] = None) -> np.ndarray:
        """The records of the evidence that a head makes impossible."""
        found: np.ndarray = self.start.judged((head or self.head).text).against & seen
        return found


# ── 3. the looks ────────────────────────────────────────────────────────────────────────────
class Learner:
    """The looks of an arm that learns: events that its rule can make, at random, and those that the
    evidence asks for. It takes a look between two scheduled ones when `pomdp.session` does. What is
    at random is the `story`: two units with one story and evidence that asks for the same have the
    same models, which is what the learners of a start have too. One story in four `rests`: a change
    is adopted with one that rests on it, and then rolled back. One in four `relaxes`: what refutes the
    start is first allowed by a relaxation, which the change that undoes the start's removal makes
    needless. One in four `fails`, and more where nothing is ever rolled back: it adopts a change that
    a later record refutes. Most learners find no repair of what refutes them, so that they take
    looks between the scheduled ones."""

    def __init__(self, arm: str, start: Start, story: int) -> None:
        self.arm, self.start, self.log = arm, start, Log(start)
        self.witness = start.repair if arm in I.HISTORICAL else start.tested_repair
        self.rng = random.Random(seed(start.name, arm in I.HISTORICAL, story))
        self.status, self.rolled = H.CONSISTENT, False
        self.bent = {0: "rests", 1: "relaxes", 2: "fails", 3: "fails" if arm in I.HISTORICAL else None}[
            story % 4]
        # An arm that asks when nothing refutes its model finds a repair; most of the others stay refuted.
        self.repairs = self.rng.random() < 0.05 or self.bent == "relaxes" or arm == "H1"
        self.first = {"rests": [*start.firm[:1], *start.resting[:1]], "relaxes": list(self.witness),
                      "fails": start.frail[:1]}.get(self.bent or "", [])

    def between(self) -> bool:
        return self.arm not in I.REFIT and (self.rolled or self.status != H.CONSISTENT)

    def look(self, number: int, end: int, evidence: Evidence, answered: Tuple[bool, bool]) -> None:
        """`answered`: whether a usable answer is there at this look, and at this one or before."""
        self.rolled, seen, closed = False, evidence.seen[end], end > evidence.closed_at
        if self.arm in I.HISTORICAL:
            if self.arm != "L" or answered[0]:
                self._historical(number, end, seen)
        elif self.arm not in I.REFIT:
            self._tested(number, end, seen, closed, answered[1])
        self.status = H.UNRESOLVED if self.log.against(seen).any() else H.CONSISTENT

    def _choice(self) -> Operations:
        if self.first:
            return self.first.pop(0)
        s, x = self.start, self.rng.random()
        listed = (s.frail if x < 0.15 else s.resting if x < 0.25 else self.witness if x < 0.5 else s.firm
                  ) or s.firm or s.frail
        # the first ones often, so that two units of a start can have one model
        return listed[min(int(self.rng.expovariate(4 / len(listed))), len(listed) - 1)]

    def _fits(self, operations: Operations, category: str, seen: np.ndarray) -> bool:
        """The change can be made here and refutes no more of the evidence than the head does."""
        made = self.start.admitted(self.log.head, category, operations)
        if made is None or made["text"] == self.log.head.text:
            return False
        after = self.start.judged(made["text"]).against & seen
        return not (after & ~self.log.against(seen)).any()

    def _asked(self, seen: np.ndarray) -> Optional[Tuple[str, Operations, Json]]:
        """A repair of the head for a record of the evidence that it makes impossible."""
        against = np.flatnonzero(self.log.against(seen))
        for record in against[:3] if self.repairs else ():
            listed = [x for x in self.start.forced(int(record)) if self._fits(x[1], x[0], seen)]
            if listed:
                category, operations = listed[0] if self.bent == "relaxes" else self.rng.choice(listed)
                explains = [self._text(int(r)) for r in against[:6]]
                return category, operations, {"before": len(against), "after": 0,
                                              "explains": explains, "tied": []}
        return None

    def _text(self, record: int) -> str:
        transition = self.start.world.transitions[record]
        return A.record_text(self.start.world.records[record][1] if transition is None else transition)

    def _historical(self, number: int, end: int, seen: np.ndarray) -> None:
        for _ in range(3):
            asked = self._asked(seen)
            if asked is None and not self.first and self.rng.random() < 0.55:
                return
            operations = self._choice() if asked is None else asked[1]
            if asked is None and not self._fits(operations, "historical", seen):
                return
            if not self.log.adopt("historical", operations, number, end, {}):
                return
            self.log.add(H.STATUS, number, end, {}, refers=len(self.log.events) - 1,
                         status=H.PERMANENT)

    def _tested(self, number: int, end: int, seen: np.ndarray, closed: bool, proposed: bool) -> None:
        log, rng = self.log, self.rng
        while (e := self._refuted(seen)) is not None:
            bad = np.flatnonzero(log.against(seen) & ~log.against(seen, log.without(e)))
            self._back(e, "R1", {"against": [self._text(int(r)) for r in bad]}, number, end)
        waiting = [e for e in log.active(H.PROVISIONAL) if e.look < number]
        tested = [e for e in waiting if e.category == H.TESTED]
        rests, relaxes = self.bent == "rests" and len(tested) > 1, self.bent == "relaxes"
        if not closed and not self.rolled and tested and (rests or not relaxes and rng.random() < 0.2):
            self._back(tested[0], "R2", {"reverse": f"{rng.uniform(3, 60):.9f}"}, number, end)
            self.bent = None
        elif not closed and not self.rolled:
            for e in waiting:
                if relaxes or rng.random() < 0.6:
                    log.add(H.STATUS, number, end, {"forward": f"{rng.uniform(3, 90):.9f}"}
                            if e.kind == H.CHANGE else self._trials(e), refers=e.number,
                            status=H.PERMANENT)
        for _ in range(3):
            asked = self._asked(seen)
            if asked is None or not log.adopt(asked[0], asked[1], number, end, asked[2]):
                break
        if closed or log.against(seen).any():
            return
        while (self.first or rng.random() < 0.3) and self._fits(operations := self._choice(), H.TESTED, seen):
            log.adopt(H.TESTED, operations, number, end, self._entries(operations, end, proposed))
        relaxed = [e for e in log.active() if e.category == A.F1]
        still = {e.number for e in log.active(H.PROVISIONAL)}
        for e in relaxed[:1]:
            rest = log.without(e)
            if still <= {e.number} and not rest.refused and not log.against(seen, rest).any():
                log.add(H.WITHDRAW, number, end, {
                    "document": rest.sha256, "before": log.head.sha256, "status_before": H.PERMANENT,
                    "warranted_by": json.loads(e.details)["explains"], "explained_by_rest": True},
                    category=A.WITHDRAWAL, refers=e.number)

    def _refuted(self, seen: np.ndarray) -> Optional[H.Event]:
        """The latest provisional change of an earlier look without which a record that the head makes
        impossible is possible."""
        against = self.log.against(seen)
        for e in reversed(self.log.active(H.PROVISIONAL)) if against.any() else ():
            if (against & ~self.log.against(seen, self.log.without(e))).any():
                return e
        return None

    def _back(self, e: H.Event, rule: str, details: Json, number: int, end: int) -> None:
        """Roll a change back, and with it those that rest on it."""
        refused = self.log.without(e).refused
        self.log.add(H.STATUS, number, end, {"rule": rule, **details}, refers=e.number,
                     status=H.ROLLED_BACK)
        for other, reason in refused:
            self.log.add(H.STATUS, number, end, {"with": e.number, "refusal": reason}, refers=other,
                         status=H.WITHDRAWN)
        self.rolled = True

    def _trials(self, e: H.Event) -> Json:
        assert e.refers is not None
        return {"trials": [{"parameter": name, "identified": self.rng.randint(I.TRIALS, 400),
                            "ambiguous": 0, "excluded": 0, "missing": 0, "shortfall": 0}
                           for name, _, _ in self.log.events[e.refers].labels]}

    def _entries(self, operations: Operations, end: int, proposed: bool) -> Json:
        """What a tested change says of its evidence, as long as a real one."""
        ratio = f"{self.rng.uniform(4, 80):.9f}"
        source = "proposal" if proposed and self.rng.random() < 0.5 else "sweep"
        return {"ledger": DP.sha256(self.log.head.text.encode()), "groups_needed": [],
                "entries": [{"weight": f"1/{40 * 6_028}", "start": 0, "source": source, "slot": [0, 0]
                             if source == "proposal" else None, "log_ratio": ratio}],
                "tied": [], "equivalent": [{
                    "operations": A.operations_key(ops), "document": DP.sha256(str(i).encode()),
                    "qualifies": True, "planning": DP.sha256(f"{i}/{end}".encode())}
                    for i, ops in enumerate([operations, *self.start.firm[:1]])]}


# ── 4. the policies ─────────────────────────────────────────────────────────────────────────
class PolicyFiles:
    """The tables of a model at its values, and in the place of the policy that a solver would give for them
    the reference policy with fewer or more vectors and the `bound` block of these tables."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.reference = (D.PROTOCOL / D.REFERENCE).read_bytes()
        whole = json.loads(self.reference)
        many, self._forms = len(whole["alphas"]), []
        for n in (*(many * k // 8 for k in (1, 3, 5, 6, 8, 8, 9)), 1_150):
            at = [i % many for i in range(n)]
            form = {**whole, **{k: [whole[k][i] for i in at] for k in ("alphas", "alpha_actions")}}
            self._forms.append(json.dumps({**form, "bound": None}, separators=(",", ":")))
        self.write(self.reference)
        self._made: Dict[Tuple[str, Tuple[Any, ...]], Tuple[str, str, str]] = {}
        self.settings = D.settings().digest()

    def write(self, data: bytes) -> str:
        name = DP.sha256(data)
        if not (self.folder / name).exists():
            (self.folder / name).write_bytes(data)
        return name

    def read(self, name: str) -> bytes:
        return (self.folder / name).read_bytes()

    def of(self, text: str, values: DP.Values) -> Tuple[str, str, str]:
        """The sha256 of the tables file, the planning digest and the policy."""
        key = text, tuple(p.value for p in values.parameters)
        if key not in self._made:
            tables = DP.deployment_tables(json.loads(text), values)
            file, planning = DP.sha256(DP.solver_input(tables)), planning_digest(tables)
            if values.mode == DP.TRUE_VALUES:
                name = DP.sha256(self.reference)
            else:
                pick = int(file[:6], 16)
                form = self._forms[-1 if pick % 400 == 0 else pick % (len(self._forms) - 1)]
                bound = {"tables_sha256": file, "planning_digest": planning,
                         "settings_sha256": self.settings}
                name = self.write((form[:form.rindex("null")] + json.dumps(
                    bound, separators=(",", ":")) + "}\n").encode())
            self._made[key] = file, planning, name
        return self._made[key]


# ── 5. the requests ─────────────────────────────────────────────────────────────────────────
class Invented(runs.Provider):
    """A provider that is a function of the request: answers with the lengths of those of T14, one
    in some sixty with the largest, some cut, and none for the requests of `gone`."""

    def __init__(self) -> None:
        super().__init__(lambda request, n: self._text())
        self.lengths = sorted(len(answer) for path in sorted(
            (D.ROOT / "docs" / "thesis" / "results" / "t14" / "replies").glob("*.jsonl"))
            for line in path.read_text().splitlines() if (answer := json.loads(line).get("answer")))
        self.now, self.gone = "", False

    def cut(self) -> bool:
        return int(self.now[:4], 16) % 4 == 0

    def _text(self) -> Optional[str]:
        if self.gone:
            return None
        pick = int(self.now[4:12], 16)
        n = self.lengths[-1 if pick % 61 == 0 else pick % len(self.lengths)]
        words = '{"alternatives":[' + ",".join(
            f'"{DP.sha256(f"{self.now}/{i}".encode())}"' for i in range(n // 60 + 1))
        return words[:n]

    def _answer(self, request: Any, sample: int) -> str:
        text = super()._answer(request, sample)
        if self.cut():
            self.records[-1].finish_reason, self.records[-1].cut = "length", True
        return text


@dataclasses.dataclass(frozen=True)
class Made(R.Question):
    """A request of this run: a digest without a text."""
    digest: str = ""
    kind: str = "request"

    @property
    def sha256(self) -> str:
        return self.digest

    def row(self) -> Json:
        return {"unit": self.unit, "arm": self.arm, "end": self.end, "round": self.round,
                "kind": self.kind, "request": self.digest, "sample": self.unit}


class Rounds:
    """The rounds of one arm of a unit, sent by the sender of the runner. The arms of `lost` have no
    answer to their first request of round `at`; when there are several they make one request."""

    def __init__(self, sender: R.Sender, provider: Invented, unit: int, arm: str, together: bool,
                 lost: Sequence[str], at: int) -> None:
        self._sender, self._provider, self.unit, self.arm = sender, provider, unit, arm
        self._together, self._lost, self._at = together or len(lost) > 1, arm in lost, at
        self.rows: List[Json] = []
        self.usable: List[int] = []                       # the looks with an answer to go by
        self.round, self.over = 0, False

    def left(self) -> bool:
        return self.round < I.ROUNDS and not self.over

    def ask(self, end: int) -> None:
        for kind in ("request", "revise"):
            line = self._send(end, kind)
            if line["answer"] is None:
                self.over = True
                return
            if self.rows[-1]["usable"]:
                self.usable.append(end)
                if kind == "request" and int(self.rows[-1]["request"][-2:], 16) < 8:
                    break                                 # a round without a revision
        self.round += 1

    def _send(self, end: int, kind: str) -> Json:
        whose = "all" if self._together and self.round == 0 else self.arm
        digest = DP.sha256(f"{LABEL}|{self.unit}|{whose}|{self.round}|{kind}".encode())
        self._provider.now = digest
        self._provider.gone = self._lost and (self.round, kind) == (self._at, "request")
        q = Made(self.unit, self.arm, end, self.round, RepairRequest(*"inmaefh"), digest, kind)
        line = self._sender.ask(q)
        mine, text = q.row(), line["answer"]
        reused = any(line[k] != mine[k] for k in ("arm", "end", "round", "kind"))
        self.rows.append({**{k: mine[k] for k in ("end", "round", "kind", "request")},
                          "reused": reused, "answer": None if text is None else DP.sha256(text.encode()),
                          "usable": text is not None and line["cut"] is False,
                          "attempts": 0 if reused else len(line["attempts"])})
        return line


def lost_arms(units: Sequence[Json], starts: Mapping[str, Json]) -> Dict[int, Tuple[Tuple[str, ...], int]]:
    """The incomplete units, twelve in a full set: the arms without an answer, and the round. Three of
    each kind of unit that asks: a null start with H1 alone or with all three, a start with an incorrect
    edge with twelve arms or with all fourteen. Two units lose all three arms together. Where H1 asks
    alone it is the one; elsewhere L or H0 is, which ask whatever they think of their model."""
    kinds: Dict[Tuple[int, bool], List[int]] = collections.defaultdict(list)
    for u in units:
        if set(u["arms"]) & set(I.LIVE):
            kinds[len(u["arms"]), starts[u["start"]]["null"]].append(u["unit"])
    out: Dict[int, Tuple[Tuple[str, ...], int]] = {}
    turn = itertools.cycle((("L",), ("H0",)))
    for (count, null), listed in sorted(kinds.items()):
        for i, unit in enumerate(listed[1::max(len(listed) // 3, 1)][:3] or listed[:1]):
            together = i == 0 and (count == 14 or count == 12 and null)
            arms = I.LIVE if together else ("H1",) if count == 10 else next(turn)
            out[unit] = tuple(arms), 0 if together or "H1" in arms else i
    return out


# ── 6. a unit ───────────────────────────────────────────────────────────────────────────────
class Held(NamedTuple):
    """What a unit and arm holds: its committed transactions with the end of their looks, and the
    record of every look that failed."""
    transactions: List[DP.Transaction]
    ends: List[int]
    failed: List[Json]

    def at(self, end: int) -> DP.Transaction:
        """The deployment in force once the look at `end` is over."""
        return self.transactions[sum(e <= end for e in self.ends) - 1]


class Builder:
    """Makes the units of a protocol one after the other, as the parts of a run."""

    def __init__(self, protocol: Json, scale: Scale, files: PolicyFiles, sender: R.Sender,
                 provider: Invented) -> None:
        self.protocol, self.scale, self.files = protocol, scale, files
        self.sender, self.provider = sender, provider
        self.world = World(scale)
        self.horizon = protocol["looks"][-1]
        documents = {s.id: s.document for s in D.starts()}
        # A start keeps every head that its learners had. Its units follow one another, so few are kept.
        self._documents, self._starts = documents, functools.lru_cache(maxsize=4)(self._start)
        self.lost = lost_arms(protocol["units"], protocol["starts"])
        most = max(len(u["arms"]) for u in protocol["units"])
        self.heavy = next(u["unit"] for u in protocol["units"] if len(u["arms"]) == most
                          and u["unit"] not in self.lost) if scale.heavy else None
        self._problem = problem_digest(self.world.model.problem)
        contrast = [u["unit"] for u in protocol["units"] if set(u["arms"]) & set(D.CONTRAST)]
        self.struck = set(contrast[::10]) - {self.heavy}  # the units whose arms have every rare thing

    def _start(self, name: str) -> Start:
        return Start(self.world, name, self._documents[name], self.scale.choices)

    def part(self, unit: Json) -> Json:
        """What `Run.keep` stores of a finished unit."""
        u, evidence = unit["unit"], {}
        out: Json = {"unit": u, "arms": [], "asked": [], "times": {}, "held_out": None}
        for arm in unit["arms"]:
            group = SHARED.get(arm, arm)
            if arm not in I.STATIC and group not in evidence:
                rng = numbers(u, group, "evidence")
                faults = 1.0 if u == self.heavy else float(rng.choice(self.scale.faults)) if (
                    group == "P") else float(rng.choice([0, 0, 0.01]))
                closes = bool(rng.random() < self.scale.rare) or u in self.struck
                evidence[group] = Evidence(self.world, rng, self.horizon, faults,
                                           closes and u != self.heavy)
            made, asked = self.arm(unit, arm, None if arm in I.STATIC else evidence[group].again(
                self.world, numbers(u, arm, "order")))
            out["arms"].append(made)
            out["asked"] += asked
            out["times"][arm] = times_of(made)
        out["asked"] = sorted(set(out["asked"]))
        if self.protocol["held_out"] and {"S1", "P"} <= set(unit["arms"]):
            out["held_out"] = self.held_out(u)
        return out

    def held_out(self, unit: int) -> Json:
        n = self.protocol["held_out"]
        found = Evidence(self.world, numbers(unit, "held out"), n, 0.002, False)
        counts = collections.Counter(r for e in found.learned for r in e)
        return {"tally": found.tally.to_json(), "sum": found.tally.total(),
                "records": V.ordered(counts)}

    def arm(self, unit: Json, arm: str, evidence: Optional[Evidence]) -> Tuple[Json, List[str]]:
        u, start = unit["unit"], self._starts("true" if arm == "T" else unit["start"])
        first = self._deployed([], None, start.bench.project(()), self.world.values if arm == "T"
                               else DP.prior_values(start.bench.origin.document()), H.CONSISTENT)
        held = Held([first], [0], [])
        rounds: Optional[Rounds] = None
        deviations: List[int] = []
        if arm in I.LIVE:
            lost, at = self.lost.get(u, ((), 0))
            rounds = Rounds(self.sender, self.provider, u, arm, u % 9 == 4, lost, at)
        if evidence is not None:
            deviations = self._looks(u, arm, start, evidence, held, rounds)

        def reported(t: DP.Transaction) -> Tuple[int, str, str]:
            return t.receipt.sequence, t.deployment.tables_sha256, t.deployment.policy_sha256
        episodes: List[Tuple[int, str, str]] = []
        for i, end in enumerate(held.ends if evidence is not None else ()):
            until = held.ends[i + 1] if i + 1 < len(held.ends) else self.horizon
            episodes += [reported(held.transactions[i])] * (until - end)
        requests = [] if rounds is None else rounds.rows
        return V.unit_part(
            u, arm, transactions=held.transactions, failed=held.failed, episodes=episodes,
            evaluations=self._evaluations(u, arm, held), policies=self.files.read,
            learned=() if evidence is None else evidence.learned, requests=requests,
            tally=L.Tally() if evidence is None else evidence.tally,
            deviations=deviations if arm in I.LIVE else None), [r["request"] for r in requests]

    def _looks(self, unit: int, arm: str, start: Start, evidence: Evidence, held: Held,
               rounds: Optional[Rounds]) -> List[int]:
        """Every look of an arm. It gives the episodes that are a trigger."""
        rng = random.Random(seed(unit, arm, "looks"))
        both = random.Random(seed(unit, arm in I.HISTORICAL, "stories"))
        told = [both.randrange(1_000) for _ in range(both.randint(1, 2))]        # a unit has one or two
        learner = Learner(arm, start, rng.choice(told))
        last, number, deviations = 0, 0, []
        for end in (e for e in N.GRID if e <= self.horizon):
            if end not in self.protocol["looks"] and not learner.between():
                continue
            if rounds is not None:
                judged = start.judged(learner.log.head.text)
                since = [e for e in range(last, end) if I.greedy(e) and not evidence.pieces[e].arrived
                         or judged.surprised(evidence.pieces[e], self.world)]
                deviations += since
                if arm != "H1" and since and rounds.left():
                    rounds.ask(end)
            before, was = learner.log.copy(), (learner.status, learner.rolled)
            learner.look(number, end, evidence, (False, False) if rounds is None else (
                end in rounds.usable, bool(rounds.usable)))
            if rounds is not None and arm == "H1" and since and rounds.left() and (
                    learner.status == H.CONSISTENT and end <= evidence.closed_at):
                rounds.ask(end)
            events = learner.log.events[len(before.events):]
            if rng.random() < self.scale.rare or number == 1 and unit in self.struck:
                held.failed.append(self._failure(number, end, learner, before, events))
                learner.log, (learner.status, learner.rolled) = before, was
            else:
                values = start.judged(learner.log.head.text).values(evidence.counts[end], DP.sha256(
                    evidence.counts[end].tobytes()))
                bodies = [*(e.to_json() for e in events), {"kind": "look", "end": end,
                                                           "number": number}]
                held.transactions.append(self._deployed(
                    bodies, held.transactions[-1], learner.log.head, values, learner.status))
                held.ends.append(end)
            last, number = end, number + 1
        return deviations

    def _failure(self, number: int, end: int, learner: Learner, before: Log, events: H.Log) -> Json:
        """The journal's record of a look whose model got no policy."""
        after, heads = before.copy(), [before.head.sha256]
        for e in events:
            after.add(e.kind, e.look, e.boundary, json.loads(e.details), **{
                f.name: getattr(e, f.name) for f in dataclasses.fields(e)
                if f.name not in ("number", "kind", "look", "boundary", "details")})
            heads.append(after.head.sha256)
        return {"kind": "failed", "look": number, "end": end, "stage": "solve", "reason":
                "solve: the solver gave no policy", "status": learner.status, "changes": sum(
                    e.kind == H.CHANGE for e in events), "decided": {
                    "head": heads[0], "events": [e.to_json() for e in events],
                    "documents": heads[1:]}}

    def _deployed(self, bodies: Sequence[Json], last: Optional[DP.Transaction], head: H.Projection,
                  values: DP.Values, status: str) -> DP.Transaction:
        """The next committed transaction of a chain."""
        root = DP.EMPTY_ROOT if last is None else last.receipt.root
        parent = None if last is None else last.deployment_digest
        data = tuple(DP.canonical({**b, DP.PREVIOUS_DEPLOYMENT: parent, DP.PREVIOUS_ROOT: root})
                     for b in bodies)
        now, sequence = DP.extend_root(root, data), 1 if last is None else last.receipt.sequence + 1
        tables, planning, policy = self.files.of(head.text, values)
        lineage = DP.canonical(head.to_json())
        d = DP.Deployment(
            document=head.text, log_root=now, lineage=lineage.decode(),
            lineage_digest=DP.sha256(lineage), problem_digest=self._problem, values=values,
            planning_digest=planning, tables_sha256=tables, settings_digest=self.files.settings,
            policy_sha256=policy, policy_kind=DP.JULIA_BOUND, version=f"t15.r{sequence}",
            parent=parent, restores=None, status=status)
        r = DP.Receipt(sequence, None if last is None else last.receipt_digest, root, now,
                       tuple(DP.sha256(b) for b in data), d.digest())
        return DP.Transaction(DP.sha256(r.dumps()), r, d, data)

    def _evaluations(self, unit: int, arm: str, held: Held) -> List[Json]:
        out = []
        ends = self.protocol["looks"]
        for k, end in enumerate(ends):
            t, count = held.at(end), self.protocol["evaluation"][str(end)]
            d, first = t.deployment, 1_000 if end == ends[-1] else 100 * k
            # Two arms with one model and one policy have the same episodes on the same seeds.
            rng = numbers(unit, first, d.document, d.tables_sha256, d.policy_sha256)
            model = numbers(d.document).random()
            listed = self.world.traces["good" if model < 0.5 else "fair" if model < 0.85 else "poor"]
            told = [listed[i] for i in rng.integers(len(listed), size=count)]
            traces, lines, stops = [x for x, _ in told], [x for _, x in told], []
            for i, class_ in self._struck(unit, arm, end, count):
                traces[i], lines[i], stop = self.world.cut(random.Random(seed(unit, arm, end, i)),
                                                           traces[i], class_)
                stops.append({"episode": first + i, **stop})
            out.append({"end": end, "sequence": t.receipt.sequence, "tables": d.tables_sha256,
                        "policy": d.policy_sha256, "first": first, "traces": traces, "tally": {
                            "episodes": count, "stops": stops, "lines": " ".join(lines), "most": max(
                                int(x.rpartition(".")[2]) for x in set(lines))}})
        return out

    def _struck(self, unit: int, arm: str, end: int, count: int) -> List[Tuple[int, str]]:
        """The evaluation episodes that a fault ended, with its class."""
        rng = numbers(unit, arm, end, "faults")
        share = 1.0 if unit == self.heavy else float(numbers(unit, arm, "faults").choice(
            self.scale.faults)) if arm in ("P", "P-nx") else 0.0005
        hit = np.flatnonzero((rng.random(count) < share) | (unit in self.struck) & (np.arange(count) == 0))
        return [(int(i), "B" if rng.random() < 0.004 else "A") for i in hit]


def times_of(part: Json) -> Json:
    """The times that the harness keeps of an arm, made up."""
    looks = part["row"]["looks"]
    return {"episodes": len(part["row"]["tally"]["lines"].split()), "looks": len(looks),
            "evaluated looks": len(part["row"]["evaluations"]), "evaluation episodes": sum(
                len(e["traces"]) for e in part["row"]["evaluations"]), "failed looks": sum(
                k["failed"] is not None for k in looks), "logical requests": len(part["requests"]),
            "opened at": [0], "solves wanted": len(part["deployments"]), "triggered looks": 0,
            "seconds": {"evaluation": 1.5, "learning": 1.5, "looks": 1.5}}


# ── 7. the open loop ────────────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=2)
def generated_model(index: int, allow: Optional[str] = None) -> G.GeneratedModel:
    """In the place of `D.generated_model`: a model of the same generator that is of no set. The
    second of every hundred is refused. The first of every ten lacks one of its elements, with the
    episodes of the whole one, so that the open loop has changes too."""
    if index % 100 == 1:
        raise D.ModelRefused("(G2) a rule that this model is said to break")
    document = C.generated_document(ELSEWHERE + index, beyond=True)
    domain, problem = accept(document, E.LOAD_STAMP)
    rng = random.Random(seed("generated", index))
    values = {p.name: Fraction(rng.randint(2, 18), 20) for p in domain.parameters}
    if index % 10 == 0:
        document = next((r.document for r in D.removals(document)[0]), document)
    return G.GeneratedModel(index, document, fitted_domain(domain, values, D.VERSION), problem)


def generated_seed(index: int, k: int, allow: Optional[str] = None) -> int:
    return seed("generated", index, k)


def generated_episodes(index: int, k: int, n: int = D.HORIZON, allow: Optional[str] = None
                       ) -> Tuple[Any, ...]:
    sampler, rng = G._Sampler(generated_model(index)), random.Random(generated_seed(index, k))
    return tuple(sampler.episode(rng) for _ in range(n))


def redrawn(set_: str, name: str, stream: int, ends: Sequence[int]) -> I.Drawn:
    """In the place of the registered redraw of the verifier: the same units, read with its own
    digest of the evidence."""
    index, out = int(name[1:]), {}
    try:
        model = generated_model(index)
    except D.ModelRefused as refused:
        return I.Drawn(str(refused))
    digest = hashlib.sha256()
    for n, episode in enumerate(generated_episodes(index, stream, max(ends)), 1):
        digest.update(I.line_of(episode))
        if n in ends:
            out[n] = digest.hexdigest()
    return I.Drawn(None, DP.sha256(DP.canonical(model.document)), DP.sha256(DP.canonical(
        D.model_values(model))), generated_seed(index, stream), out)


# ── 8. the folder ───────────────────────────────────────────────────────────────────────────
class Place:
    """The folder of a made-up run: `run/` as the runner has it, the live pass, the manifest and
    its approval, and what was measured."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder = Path(folder).resolve()
        self.run, self.raw, self.live = folder / "run", folder / "run" / "raw", folder / "live"
        self.manifest, self.approved = folder / "manifest.json", folder / "approved.json"
        self.measures, self.phases = folder / "measures", folder / "phases.jsonl"

    def has(self, path: Path) -> bool:
        return Path(path).resolve().is_relative_to(self.folder)

    def protocol(self) -> Json:
        return cast(Json, json.loads((self.raw / "protocol.json").read_bytes()))

    def note(self, phase: str) -> None:
        """What the process that works here is at, for the one that watches it."""
        with open(self.phases, "a") as f:
            f.write(json.dumps({"phase": phase, "time": time.time()}) + "\n")


def _said(what: Any, *_: Any) -> Any:
    return what


@contextlib.contextmanager
def standing(place: Place) -> Iterator[None]:
    """What stands in for the files of the final run that git does not have and for the units of
    Final B. The code of the run is that of the commit; code that is not committed gets the name of a
    commit that no repository has. A small set has other units of the open loop, and its manifest
    follows from no screen and no study, so what compares it with those is left out."""
    asked, source = R.committed, R.source_of

    def committed(paths: Iterable[Path]) -> None:
        asked([p for p in paths if not place.has(p)])

    def source_of(patterns: Sequence[str], registered: bool = True) -> Json:
        found = source(patterns, False)
        return found if found["commit"] is not None else source_now(tuple(patterns))
    registered = [(i, k) for i in D.GENERATED[D.FINAL].models
                  for k in range(D.GENERATED[D.FINAL].streams)]
    units = I.open_loop_units(json.loads(place.manifest.read_bytes()), D.FINAL)[0]
    with contextlib.ExitStack() as held:
        for module, name, stand in (
                (R, "committed", committed), (R, "source_of", source_of),
                (R, "APPROVED", place.approved), (D, "generated_model", generated_model),
                (D, "generated_seed", generated_seed), (D, "generated_episodes", generated_episodes)):
            held.enter_context(mock.patch.object(module, name, stand))
        if units != registered:                           # a small set
            for module, name, given in ((R, "open_loop_units", units), (R, "_behind", None),
                                        (I, "check_handoff", None)):
                held.enter_context(mock.patch.object(module, name, functools.partial(_said, given)))
        yield


def opened(place: Place, protocol: Json) -> R.Run:
    return R.Run(place.run, protocol, R.julia(), allow=D.FINAL, approved=place.approved)


def final_manifest() -> bytes:
    """The manifest of the final run, from the committed files, as `R.designed` makes it."""
    given, found = ((D.DESIGN / name).read_bytes() for name in (D.STUDY_INPUT, D.STUDY_EVIDENCE))
    approved = R.check_approved(R.APPROVED, I.STUDY_APPROVED, DP.sha256(given))
    return R.designed(D.manifest_bytes(), D.DESIGN, given, found, approved)


def build(folder: Path, manifest: bytes, protocol: Json, scale: Scale,
          watch: Callable[[str], None] = lambda text: None) -> Place:
    """The parts, the open loop, the policies, the live pass and the approval of a made-up run."""
    place = Place(folder)
    place.folder.mkdir(parents=True, exist_ok=True)
    if place.run.exists():
        raise StressError(f"{place.run.name} is there: a set is built once")
    place.manifest.write_bytes(manifest)
    budget = {**{k: v for k, v in runs.AUTHORIZED.items() if k not in ("set", "benchmark")},
              "protocol": DP.sha256(DP.canonical(protocol) + b"\n"), "folder": D.LIVE["folder"],
              "US dollars at most": "9000"}
    place.approved.write_bytes(DP.canonical({
        **json.loads(I.APPROVED.read_bytes()), "final": DP.sha256(manifest),
        "live": {"final": budget}}) + b"\n")
    clock, provider = runs.Clock(), Invented()
    with standing(place), mock.patch("os.fsync", lambda _: None):   # a loss of power is no concern
        run = opened(place, protocol)
        ledger, answers = R.Live(place.live).open(
            run.sha256, run.code, R.asked_with({"dspy": "0"}), budget["logical requests"], R.Account(
                place.folder / "account", {**budget, "set": "final", "benchmark": DP.sha256(manifest)}))
        run.answers = answers
        sender = R.Sender(provider, ledger, answers, clock=clock, sleep=clock.sleep)
        builder = Builder(protocol, scale, PolicyFiles(place.run / "blobs"), sender, provider)
        with run.alone():
            run.begin()
            for n, unit in enumerate(protocol["units"], 1):
                run.keep(builder.part(unit))
                if n % 50 == 0:
                    watch(f"{n} units")
            ledger.write("ended", answers=answers.digests())
            run.run_open_loop()
            watch("the open loop")
    return place


# ── 9. the steps of production ──────────────────────────────────────────────────────────────
def noting(place: Place, module: Any, name: str, phase: str) -> Any:
    """A function that notes a phase when it is called, in the place of this one."""
    real = getattr(module, name)

    def noted(*given: Any, **named: Any) -> Any:
        place.note(phase)
        return real(*given, **named)
    return mock.patch.object(module, name, noted)


def assemble(place: Place) -> Json:
    """The raw files from the parts, by the replay of the runner, which finds every unit finished."""
    with standing(place), noting(place, R.Run, "assemble", "assembling"), noting(
            place, V.RawWriter, "write", "writing"):
        R.replay(opened(place, place.protocol()), R.Live(place.live))
    return {"files": hashes(place.raw)}


def stream(item: str) -> Tuple[np.random.Generator, int]:
    return T.generator("test", "stress", item), RESAMPLES


def evaluate(place: Place) -> Json:
    """The command `evaluate` of the runner on the raw files: the open loop again, the evaluation and
    the verification, in one process."""
    verify, protocol = I.verify, DP.sha256((place.raw / "protocol.json").read_bytes())

    def committed(path: Path) -> None:
        if not place.has(path):
            I.committed(path)

    def permit(name: str, given: Optional[str], benchmark: Path, solver: Any) -> Tuple[str, bytes]:
        data = benchmark.read_bytes()
        R.check_approved(place.approved, name, DP.sha256(data))
        return name, data

    def committed_first(*_: Any) -> None:
        R.Live(place.live).read(protocol, R.running_code(), True)

    def verified(folder: Path, **given: Any) -> Json:
        place.note("verifying")
        return cast(Json, verify(folder, **{**given, "stream": stream, "generator": redrawn, "committed":
                                            committed, "live": place.live, "approved": place.approved}))
    given = argparse.Namespace(out=place.run, fixture=False, open=D.FINAL, regeneration=False,
                               benchmark=place.manifest)
    with standing(place), mock.patch.object(R, "permit", permit), mock.patch.object(
            R, "committed_first", committed_first), mock.patch.object(
            T, "analysis_stream", lambda item, data: stream(item)[0]), mock.patch.object(
            T, "B_REGISTERED", RESAMPLES), mock.patch.object(I, "verify", verified), noting(
            place, R, "open_loop_again", "the open loop again"), noting(
            place, V, "write_evaluation", "evaluating"):
        report = R._evaluate(given, R.julia(), L.Watchdog())
    return {"report": report, "files": hashes(place.raw)}


def study_input(place: Place, policies: Path) -> Json:
    """The command `study-input` of the runner on the committed validation run. It gives the
    committed input again. `policies`: the policy files of that run."""
    out = place.folder / "study"
    said = R._study_input(argparse.Namespace(
        benchmark=D.MANIFEST, design=D.DESIGN, run=D.VALIDATION_RUN, policies=policies, out=out),
        R.julia(), L.Watchdog())
    if (out / D.STUDY_INPUT).read_bytes() != (D.DESIGN / D.STUDY_INPUT).read_bytes():
        raise StressError("another study input than the committed one")
    return said


def hashes(raw: Path) -> Dict[str, str]:
    """The files of a run that do not depend on the machine."""
    return {p.name: file_sha256(p) for p in sorted(raw.iterdir())
            if p.is_file() and not p.name.startswith("times_")}


def file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ── 10. what is in it ───────────────────────────────────────────────────────────────────────
def rows(raw: Path, name: str) -> Iterator[Tuple[int, Any]]:
    """The lines of a raw file, one after the other, each with the number of its bytes."""
    path = I.stored(raw, name)
    with gzip.open(path) if path.suffix == ".gz" else open(path, "rb") as f:
        for line in f:
            yield len(line), json.loads(line)


def counted(place: Place) -> Dict[str, int]:
    """What the finished raw files hold, counted from them."""
    raw, protocol = place.raw, place.protocol()
    units = {u["unit"]: u for u in protocol["units"]}
    out: Dict[str, int] = collections.Counter()
    least: Dict[str, int] = {}

    def at_least(name: str, n: int) -> None:
        least[name] = min(least.get(name, n), n)
    for u in protocol["units"]:
        out[f"units of {len(u['arms'])} arms"] += 1
    out["units"] = len(units)
    row = longest = 0
    for u in protocol["units"]:
        row = row + 1 if len(u["arms"]) == 12 else 0
        longest = max(longest, row)
    out["twelve-arm units in a row"] = longest
    due = iter([(u["unit"], a) for u in protocol["units"] for a in u["arms"]])
    size: Dict[int, int] = collections.Counter()
    gone: Dict[int, List[str]] = collections.defaultdict(list)
    for n, x in rows(raw, "unit_arms.jsonl"):
        arm = x["arm"]
        out["unit-arms"] += 1
        out[f"unit-arms under {arm}"] += 1
        out["bytes of the unit-arms"] += n
        size[x["unit"]] += n
        out["unit-arms out of the order of the protocol"] += (x["unit"], arm) != next(due, None)
        if arm not in I.STATIC:
            at_least("learning episodes of an arm that learns", x["tally"]["episodes"])
            at_least("looks of an arm that learns", len(x["looks"]))
        at_least("evaluation episodes of a unit-arm", sum(len(e["traces"]) for e in x["evaluations"]))
        for k in x["looks"]:
            out[f"looks between the scheduled ones, {arm}"] += k["end"] not in protocol["looks"]
            out[f"failed looks, {arm}"] += k["failed"] is not None
            out["failed looks that had decided a change"] += bool(k["failed"] and k["decided"]["events"])
            out[f"looks with the status {k['status']}"] += 1
        for _, class_ in x["faults"]:
            out[f"faults of class {class_}, {arm}"] += 1
        for tally in (x["tally"], *(e["tally"] for e in x["evaluations"])):
            out["episodes at the limit of the backend"] += sum(s["limit"] for s in tally["stops"])
            out["episodes without a start"] += sum(not s["began"] for s in tally["stops"])
            for end, m in collections.Counter(w[0] for w in tally["lines"].split()).items():
                out[f"episodes with the end {end}"] += m
        out["faults in evaluations"] += sum(len(e["tally"]["stops"]) for e in x["evaluations"])
        if not x["complete"]:
            gone[x["unit"]].append(arm)
    out["unit-arms out of the order of the protocol"] += len(list(due))
    top = max(size, key=lambda u: size[u])
    out["bytes of the largest unit"], out["arms of the largest unit"] = size[top], len(units[top]["arms"])
    for unit, arms in gone.items():
        n, null = len(units[unit]["arms"]), protocol["starts"][units[unit]["start"]]["null"]
        out["incomplete units"] += 1
        out[f"incomplete units of {n} arms, {'null' if null else 'gated'}"] += 1
        whose = arms[0] + " alone" if len(arms) == 1 else "several arms"
        out[f"incomplete units, {whose}"] += 1
        out[f"incomplete units of {n} arms, {whose}"] += 1
    models: Set[str] = set()
    for _, x in rows(raw, "deployments.jsonl"):
        out["deployments"] += 1
        models.add(x["record"]["document"])
        for b in x["bodies"]:
            if isinstance(b, dict):
                what = b["category"] if b["kind"] != "status" else b["status"] + (
                    f" {b['details']['rule']}" if "rule" in b["details"] else
                    " with its trials" if "trials" in b["details"] else "")
                out[f"events, {what}"] += 1
    out["deployed models"] = len(models)
    for name, key in (("texts", "texts.jsonl"), ("policies", "policies.jsonl"),
                      ("records", "records.jsonl")):
        out[name] = sum(1 for _ in rows(raw, key))
    out["bytes of the policy files"] = sum((place.run / "blobs" / x["policy"]).stat().st_size
                                           for _, x in rows(raw, "policies.jsonl"))
    for _, x in rows(raw, "held_out.jsonl"):
        out["held-out sets"] += 1
        at_least("episodes of a held-out set", x["tally"]["episodes"])
    for _, x in rows(raw, "open_loop.jsonl"):
        out[f"units of the open loop, {x['arm']}"] += 1
        out["units of the open loop of a refused model"] += x["refused"] is not None
        out["events of the open loop"] += len(x["changes"])
    asking = set()
    for _, x in rows(raw, "requests.jsonl"):
        asking.add((x["unit"], x["arm"]))
        out["requests that two arms make" if x["reused"] else "requests"] += 1
        out["requests without an answer"] += x["answer"] is None and not x["reused"]
        out["requests with a cut answer"] += x["answer"] is not None and not x["usable"]
        out["requests with a second cycle"] += x["attempts"] > I.CYCLE
    for _, arm in asking:
        out[f"unit-arms with a request, {arm}"] += 1
    lengths = [len(json.loads(line)["answer"] or "") for path in sorted((place.live / "answers").iterdir())
               for line in path.read_text().splitlines()]
    out["letters of the longest answer"] = max(lengths, default=0)
    out["answers of the longest length"] = lengths.count(max(lengths, default=0))
    return {**out, **{f"{name}, at least": n for name, n in least.items()}}


#: What every set has at least once.
EVERY_KIND = (
    *(f"units of {n} arms" for n in (9, 10, 12, 14)),
    *(f"unit-arms with a request, {arm}" for arm in I.LIVE),
    *(f"faults of class {c}, {arm}" for c in "AB" for arm in ("P", "S1", "S0", *D.CONTRAST)),
    *(f"looks between the scheduled ones, {arm}" for arm in ("S1", "S0", "S1-nx")),
    *(f"failed looks, {arm}" for arm in ("P", "S1", "S0", *D.CONTRAST)),
    *(f"episodes with the end {end}" for end in I.ENDS),
    *(f"events, {what}" for what in ("T", "F1", "F2", "W", "historical", "permanent",
                                     "permanent with its trials", "rolled back R1", "rolled back R2",
                                     "withdrawn with another")),
    *(f"incomplete units of {kind}" for kind in (
        "10 arms, null", "12 arms, null", "12 arms, gated", "14 arms, gated", "14 arms, several arms")),
    *(f"incomplete units, {whose}" for whose in ("H1 alone", "several arms")),
    "failed looks that had decided a change", f"looks with the status {H.UNRESOLVED}",
    "episodes at the limit of the backend", "episodes without a start", "faults in evaluations",
    "requests that two arms make", "requests with a cut answer", "requests with a second cycle",
    "requests without an answer", "held-out sets", "units of the open loop, S1",
    "units of the open loop of a refused model", "events of the open loop")
#: What the set at the size of the final run has at least, and what it has exactly (A.19).
AT_LEAST: Mapping[str, int] = {
    **{name: 1 for name in EVERY_KIND},
    "incomplete units, L alone": 1, "incomplete units, H0 alone": 1, "incomplete units, several arms": 2,
    "deployments": 93_000, "texts": 10_100, "deployed models": 4_300, "policies": 32_700,
    "bytes of the policy files": 32_700 * 60_000, "bytes of the unit-arms": 11_063 * 48_000,
    **{f"unit-arms with a request, {arm}": n for arm, n in (("H1", 350), ("L", 245), ("H0", 245))},
    "bytes of the largest unit": 4_900_000, "twelve-arm units in a row": 12, "requests": 4_500,
    "answers of the longest length": 10}
EXACTLY: Mapping[str, int] = {
    "units": 1_103, "unit-arms": 11_063, "units of 9 arms": 711, "units of 10 arms": 140,
    "units of 12 arms": 132, "units of 14 arms": 120, "arms of the largest unit": 14,
    "unit-arms under H1": 392, "unit-arms under L": 252, "unit-arms under H0": 252,
    **{f"unit-arms under {arm}": 120 for arm in D.CONTRAST},
    "unit-arms out of the order of the protocol": 0, "units that are not registered": 0,
    "looks of an arm that learns, at least": len(N.SCHEDULED),
    "learning episodes of an arm that learns, at least": 640,
    "evaluation episodes of a unit-arm, at least": 1_100, "incomplete units": 12,
    "held-out sets": 1_103, "episodes of a held-out set, at least": 500,
    "units of the open loop, S1": 1_000}


def unregistered(place: Place) -> int:
    """The units that differ from the registered ones of the final run in a place, a start, a stream,
    an arm or their order."""
    relevant = json.loads((D.DESIGN / D.STUDY_INPUT).read_bytes())["starts"]
    due = [u.to_json() for u in D.with_added(D.final_units([s["start"] for s in relevant], 30))]
    mine = place.protocol()["units"]
    return sum(a != b for a, b in itertools.zip_longest(due, mine))


def properties(place: Place, least: Mapping[str, int], exactly: Mapping[str, int] = {}) -> Dict[str, int]:
    """What the finished raw files hold. A set that lacks something of these is refused."""
    found = counted(place)
    if "units that are not registered" in exactly:
        found["units that are not registered"] = unregistered(place)
    lacks = {name: (found.get(name, 0), n) for name, n in least.items() if found.get(name, 0) < n}
    other = {name: (found.get(name, 0), n) for name, n in exactly.items() if found.get(name, 0) != n}
    if lacks or other:
        raise StressError("the set has not what it has to have: " + "; ".join(
            [f"{name}: {a}, at least {n}" for name, (a, n) in lacks.items()]
            + [f"{name}: {a}, not {n}" for name, (a, n) in other.items()]))
    return found


# ── 11. the steps, each in a process of its own that is watched from outside ────────────────
#: The address space of a step, and what A.19 allows it to have resident.
ADDRESS_SPACE, MOST_RESIDENT = 4_000_000 * 1024, 2 * 1024 ** 3


def status(pid: int) -> Dict[str, int]:
    """The memory of a process in bytes: resident and address space, now and at the most."""
    out = {}
    with contextlib.suppress(FileNotFoundError, ProcessLookupError):
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            name, _, value = line.partition(":")
            if name in ("VmRSS", "VmHWM", "VmSize", "VmPeak"):
                out[name] = int(value.split()[0]) * 1024
    return out


def machine() -> Dict[str, int]:
    """The memory of the machine in bytes: what is in use (all of it less what is available), and
    the swap in use."""
    found = {name: int(value.split()[0]) * 1024 for name, _, value in (
        line.partition(":") for line in Path("/proc/meminfo").read_text().splitlines())}
    return {"in use": found["MemTotal"] - found["MemAvailable"], "of": found["MemTotal"],
            "swap in use": found["SwapTotal"] - found["SwapFree"]}


def disk(folder: Path) -> int:
    """The bytes of a folder on the disk, a file with two names once."""
    seen = {(s.st_dev, s.st_ino): s.st_blocks * 512 for p in folder.rglob("*")
            if (s := _stat(p)) is not None}
    return sum(seen.values())


def _stat(path: Path) -> Optional[os.stat_result]:
    with contextlib.suppress(FileNotFoundError):
        return path.lstat()
    return None


def watched(place: Place, step: str, *more: str, kill: Optional[Tuple[str, float]] = None) -> Json:
    """Run a step in a process of its own and look at it once a second. `kill`: end it by SIGKILL so
    many seconds after it began this phase."""
    place.measures.mkdir(parents=True, exist_ok=True)
    place.phases.unlink(missing_ok=True)
    before, began = machine(), time.time()
    most: Dict[str, int] = collections.Counter()
    working = place.raw.parent
    process = subprocess.Popen(
        [sys.executable, "-B", "-m", "tests.t15_stress", step, "--out", str(place.folder), "--inside",
         *more], cwd=D.ROOT, preexec_fn=lambda: resource.setrlimit(
            resource.RLIMIT_AS, (ADDRESS_SPACE, ADDRESS_SPACE)))
    killed, ended, code, usage, n = False, 0, 0, None, 0
    try:
        while not ended:
            now = {**status(process.pid), **machine()}
            for name, value in now.items():
                most[name] = max(most[name], value)
            if n % 20 == 0:
                most["disk"] = max(most["disk"], disk(working) if kill is None else 0)
            if kill is not None and not killed and any(
                    x["phase"] == kill[0] and time.time() >= x["time"] + kill[1] for x in phases(place)):
                process.send_signal(signal.SIGKILL)
                killed = True
            time.sleep(1.0 if kill is None else 0.05)     # a kill has its moment
            ended, code, usage = os.wait4(process.pid, os.WNOHANG)
            n += 1
    finally:
        if not ended:
            process.kill()
            process.wait()
    process.returncode = os.waitstatus_to_exitcode(code)
    assert usage is not None
    listed = phases(place)
    out = {
        "step": step, "seconds": round(time.time() - began, 1), "exit": process.returncode,
        "most resident": max(most["VmHWM"], usage.ru_maxrss * 1024), "most address space": most["VmPeak"],
        "within 2 GiB resident": max(most["VmHWM"], usage.ru_maxrss * 1024) <= MOST_RESIDENT,
        "processor seconds": round(usage.ru_utime + usage.ru_stime, 1),
        "machine in use before": before["in use"], "most of the machine in use": most["in use"],
        "memory of the machine": before["of"], "most swap in use": most["swap in use"],
        "disk of the run at the most": max(most["disk"], disk(working)),
        "seconds of the phases": {x["phase"]: round(y - x["time"], 1) for x, y in zip(
            listed, [x["time"] for x in listed[1:]])}}
    if kill is not None:
        out["killed"] = {"in the phase": kill[0], "after": kill[1]}
        if process.returncode != -signal.SIGKILL:
            raise StressError(f"{step} ended with {process.returncode} before it was killed")
    elif process.returncode != 0:
        raise StressError(f"{step} ended with {process.returncode}: {json.dumps(out)}")
    return out


def phases(place: Place) -> List[Json]:
    data = place.phases.read_bytes() if place.phases.is_file() else b""
    return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith(b"\n")]


def told(place: Place, name: str, measured: Json) -> Json:
    """A measurement, kept beside the run for the report."""
    (place.measures / f"{name}.json").write_text(json.dumps(measured, indent=1) + "\n")
    return measured


def before_the_assembly(place: Place, folder: Path) -> Place:
    """The run as it stood before its raw files were made, in another folder, with the same files on
    the disk under second names."""
    out = Place(folder)
    names = {I.stored(place.raw, n).name for n in I.MANIFESTS["protocol"]} | {I.manifest_name("protocol")}
    for path in (*(p for part in ("parts", "open", "blobs", "times") for p in (place.run / part).iterdir()),
                 *(place.raw / name for name in sorted(names)),
                 *(p for p in place.live.rglob("*") if p.is_file()), place.manifest, place.approved):
        to = out.folder / path.relative_to(place.folder)
        to.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, to)
    return out


def kills(place: Place) -> Json:
    """A step really killed in the assembly, in the evaluation and in the verifier, each time started
    again: the files at the end are those of the run that nothing cut."""
    due, took = hashes(place.raw), {
        phase: seconds for name in ("assemble", "evaluate") for phase, seconds in json.loads(
            (place.measures / f"{name}.json").read_text())["seconds of the phases"].items()}
    other = before_the_assembly(place, place.folder / "killed")
    out: Json = {"cuts": []}

    def cut(step: str, phase: str, share: float) -> None:
        out["cuts"].append(watched(other, step, kill=(phase, share * took[phase])))
        left = {p.name for p in other.raw.iterdir()}
        out["cuts"][-1]["what the cut left"] = sorted(left)
        if I.manifest_name("deployments" if step == "assemble" else "metrics") in left:
            raise StressError(f"{step} was over when it was killed")
    cut("assemble", "assembling", 0.6)
    out["assembly again"] = watched(other, "assemble")
    cut("evaluate", "evaluating", 0.6)
    cut("evaluate", "verifying", 0.6)
    out["evaluation again"] = watched(other, "evaluate")
    found = hashes(other.raw)
    if found != due:
        raise StressError("other files after the cuts: " + ", ".join(sorted(
            n for n in {*found, *due} if found.get(n) != due.get(n))))
    return {**out, "files": found, "the same files as without a cut": True}


def report(place: Place) -> Json:
    """Everything that was measured, with what the set holds."""
    full = len(place.protocol()["units"]) == EXACTLY["units"]
    return {"properties": properties(place, AT_LEAST if full else {n: 1 for n in EVERY_KIND},
                                     EXACTLY if full else {}),
            "stands in": list(STANDS_IN), "address space of a step": ADDRESS_SPACE,
            "files": hashes(place.raw), "steps": {p.stem: json.loads(p.read_text()) for p in sorted(
                place.measures.glob("*.json"))}}


def built(place: Place, scale: Scale = FULL) -> Json:
    manifest = final_manifest()
    protocol = R.protocol_of(manifest, D.FINAL)
    build(place.folder, manifest, protocol, scale, place.note)
    return {"manifest": DP.sha256(manifest)}


STEPS: Mapping[str, Callable[[Place, Optional[Path]], Json]] = {
    "build": lambda place, policies: built(place), "assemble": lambda place, policies: assemble(place),
    "evaluate": lambda place, policies: evaluate(place),
    "study-input": lambda place, policies: study_input(place, cast(Path, policies))}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t15_stress")
    parser.add_argument("step", choices=(*STEPS, "kill", "report"))
    parser.add_argument("--out", type=Path, required=True, help="the folder of the made-up run")
    parser.add_argument("--policies", type=Path, help="study-input: the policy files of the validation run")
    parser.add_argument("--inside", action="store_true", help="the process that is watched")
    given = parser.parse_args(argv)
    place, more = Place(given.out), () if given.policies is None else (
        "--policies", str(given.policies.resolve()))
    if given.step == "study-input" and given.policies is None:
        parser.error("study-input needs --policies")
    if given.inside:
        said = STEPS[given.step](place, given.policies)
        place.note("over")
        (place.measures / f"{given.step}.said").write_text(json.dumps(said) + "\n")
        return
    if given.step == "report":
        found = report(place)
        (place.folder / "report.json").write_text(json.dumps(found, indent=1) + "\n")
    else:
        found = told(place, given.step, kills(place) if given.step == "kill" else watched(
            place, given.step, *more))
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    from tests import t15_stress                           # one copy of the classes
    t15_stress.main()
