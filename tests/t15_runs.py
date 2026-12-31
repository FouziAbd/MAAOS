"""Phase T15: the arms, the live protocol and the runner (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 8, 9, 15.3 to 15.6 and 16,
subtask S8. The order of the file:

    ARMS                    15.4: how the arms differ, and nowhere else. The historical rules give a
                            transaction of `pomdp.changes`; the proposers ask the language model
    Ledger, Account, Answers, Sender   16.4 and A.8: what was sent and what it can cost at most, the
                            one account of an approved budget, the stored answers, one file for a
                            unit, and the one place that sends
    Policies, solve_batch   decision 8: the wanted policies, from the cache or from one process;
                            `Attempts` decides which models a process is asked for (A.19)
    Team, Hired, execute    the units: their sessions, their evaluation episodes, their workers; the
                            two orders of the work (A.19)
    open_loop               the generated models: the look transaction without a deployment
    Run, Live               the folders of a run and of a live run, and what binds them
    collect, replay         16.3, 16.5: the live pass, and the pass that computes from its answers
    protocol_of, screened   15.6, 15.3: what a run says of itself; the manifest after the screen
    reference               decision 8: the bound policy of the true model beside the frozen one
    permit, main            what opens validation and final data; the commands

One request at a time. A worker does not talk to the provider and does not read a stored answer: it
asks the main process, which looks the answer up in the file of the unit or sends the request. A
live pass and its replay are the same code with another `ask`.

What is on the disk, and in which order:

    a request    `sent` in the ledger with the budgets that it reserves, the call, the answer in the
                 unit's file, `cycle` in the ledger. A `sent` without its `cycle` is an interrupted
                 cycle: it is closed as failed with three attempts, each at the most it can cost.
                 When its answer is there, nothing is sent again
    a stop       at a ceiling, above the approval or for a defect: the last line of the ledger. The
                 run is not continued, replayed or evaluated, and its files stay (A.10, 9)
    a reuse      `shared` in the ledger, by the arm, look and round that makes the request again
    an event     of an approved budget is in the account before it is in the ledger. The account is
                 outside of the live folder; the ledger is what it says, or one event behind
    a pause      `pause`, at least 30 minutes, `resumed`. An interrupted pause is waited again
    a unit       its part, whole or not at all. A unit without one starts from the beginning
    a solve      its policies, each with its entry, or the outcome that there is none, before a unit
                 is told. Of a solver that was stopped from outside nothing (A.19)

Every count of 16.4 is read from the ledger, which refuses an event that its own past does not
allow. Files that do not agree are refused; none is corrected.

Errors. The text of a provider's error can name the account and this repository is public, so a file
has the closed form of `tests.t14_runs.error_said`.

Readings, where the text leaves a choice.

    16.4   an answer that is empty or cut is given to the proposer as an empty text, so the one
           revision of its round follows, as after any answer without a valid content
    16.4   an interrupted cycle takes a pause like any failed one; a run that a defect of the
           binding stopped is not continued, since the request may have had an answer
    16.4   after a request without an answer its arm asks nothing more (`asks_on`): L and H0 then
           change nothing at a triggered look, and H1 has no alternative. The other arms of the
           unit ask on: `complete` is said of a unit and arm, and a lost request of L leaves H1
           complete unless H1 made the same request
    16.4   L and H0 also ask after a class-B fault: decision 4 closes tests, and they have none
    16.4   in a pause a worker of the live pass ends the episode it is in and begins no other
    15.4   an L or H0 look without a round (no trigger, or three asked) makes the search that
           needs none: none for L, the sweep alone for H0

Privileged inputs. The arm T reads the committed true model, the held-out sets are collected under
the gate of the true document, and the screen compares with it. No other arm is given any of it.

    python -B -m tests.t15_runs development --domain jam --out DIR
    python -B -m tests.t15_runs collect | replay | screen | open-loop | evaluate --help
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import functools
import gzip
import itertools
import json
import multiprocessing
import os
import platform
import pwd
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zlib
from dataclasses import dataclass, field, replace
from fractions import Fraction
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

import numpy
from pomdp import anytime as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import hybrid_r1 as R1
from pomdp import learn as K
from pomdp import order_c
from pomdp import patch as P
from pomdp import session as N
from pomdp import store as S
from pomdp.compile import Tables
from pomdp.generation import canonical_key
from pomdp.policy import AlphaVectorPolicy
from pomdp.repair import (
    AnyRepairRequest,
    RepairReviseRequest,
    RepairWriter,
    repair_messages_of,
    repair_prompt_hash,
)
from pomdp.score import AttemptEpisode, Evidence
from tests import t9_live
from tests import t14_runs
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_stats as T
from tests.t8_data import SETUPS
from tests.t14_runs import LLM_ARMS, MODEL, error_said

Json = Dict[str, Any]
Operations = Tuple[P.Operation, ...]


class Refused(RuntimeError):
    """A step whose condition does not hold."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise Refused(message)


def write_durably(path: Path, data: bytes) -> None:
    """The whole file or nothing: a temporary name, fsync, rename, fsync of the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".tmp-{path.name}")
    with open(temporary, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def loaded(data: bytes, name: str) -> Any:
    """The JSON value of a file. The words that Python takes for a number that is not finite, and a
    number that is too large to be finite, are refused like what is no JSON (A.13, 6)."""
    try:
        value = json.loads(data)
        DP.canonical(value)
    except (ValueError, RecursionError) as error:
        raise Refused(f"{name} does not hold a JSON value") from error
    return value


#: What a reader of a file that has not its form can come to.
UNREADABLE = (KeyError, TypeError, AttributeError, IndexError, ValueError, ArithmeticError,
              RecursionError, OSError, EOFError, zlib.error)


def read_canonical(path: Path) -> Any:
    """A file of one canonical JSON value."""
    data = path.read_bytes()
    value = loaded(data, path.name)
    require(DP.canonical(value) == data, f"{path.name} is not in canonical form")
    return value


def read_line(path: Path) -> Any:
    """A file of one canonical JSON value and the end of its line."""
    data = path.read_bytes()
    value = loaded(data, path.name)
    require(DP.canonical(value) + b"\n" == data, f"{path.name} is not in canonical form")
    return value


# ── 1. the historical rules (15.4) ──────────────────────────────────────────────────────────
HISTORICAL = "historical"
FACTOR = 19
STAMP = P.PatchStamp("0", "tests.t15_runs")
#: The fields of an operation that name a case.
CASES = ("case", "keep", "drop", "id", "before")


class Found(Tuple[Operations, ...]):
    """A finished search: the operations of its steps in order, how it ended, and the text of the
    document it leads to."""
    end: str
    text: str

    @staticmethod
    def of(steps: Iterable[Sequence[P.Operation]], end: str, lineage: P.Lineage) -> "Found":
        found = Found(tuple(step) for step in steps)
        found.end, found.text = end, lineage.text
        return found


def carried(operations: Sequence[P.Operation], source: P.Lineage, target: P.Lineage) -> Operations:
    """Operations stated on one lineage, for another one of the same document: a case is named by
    its place in its node. A reference to a case of the patch itself (`new:0`) stays."""
    require(source.text == target.text, "a step is carried to another document")
    of = {case: target.ids(node)[i] for node in source.nodes()
          for i, case in enumerate(source.ids(node))}

    def moved(op: P.Operation) -> P.Operation:
        there: Dict[str, Any] = {f: of[getattr(op, f)] for f in CASES
                                 if getattr(op, f, None) in of}
        return dataclasses.replace(op, **there)
    return tuple(moved(op) for op in operations)


def historical(bench: H.Bench, unit: H.Unit, history: A.History, number: int, found: Found,
               ledgers: A.Ledgers, asked: bool) -> H.Transaction:
    """The transaction of a historical rule: each step of the search is a change, permanent at
    once. It moves no boundary, tests nothing and takes nothing back. The log has to give the
    document the search found, byte for byte."""
    end = history.end
    events: List[H.Event] = []
    head = bench.project(unit.log)
    mine = P.open_lineage(head.document())
    for step in found:
        operations, n = carried(step, mine, head.lineage), len(unit.log) + len(events)
        fields = H.stated(head, HISTORICAL, operations, P.apply(head.lineage, operations))
        mine = P.commit(mine, P.apply(mine, step), STAMP)
        events += [H.Event(n, H.CHANGE, number, end, **fields),
                   H.Event(n + 1, H.STATUS, number, end, refers=n, status=H.PERMANENT)]
        head = bench.project(unit.log + tuple(events))
    require(head.text == found.text and not head.refused,
            "the log does not give the document of the search")
    wrong = bench.score(head.text, history.segment(0, end)).contradictions
    return H.Transaction(
        unit, number, end, tuple(events), unit.closures, ledgers, unit.registrations, head,
        unit.boundary, False, H.UNRESOLVED if wrong else H.CONSISTENT, canonical_key({
            "steps": [[P.operation_to_json(op) for op in step] for step in found],
            "end": found.end, "asked": asked}))


def _order(bench: H.Bench, unit: H.Unit, history: A.History, number: int, factor: int
           ) -> H.Transaction:
    """The historical order at a factor, from the document of the head on all the evidence. At 19
    it is T13's learner itself."""
    document, evidence = bench.project(unit.log).document(), history.segment(0, history.end)
    name = f"{history.end} episodes"
    if factor == FACTOR:
        x = K.learn(document, evidence, name, factor=factor)
        steps, lineage, left = [s.patch.operations for s in x.steps], x.lineage, x.better_left
    else:
        y = order_c.learn(document, evidence, name, factor=factor)
        steps, lineage, left = [c.operations for c in y.patches], y.lineage, y.better_left
    found = Found.of(steps, R1.PATCH_LIMIT if left else R1.NOTHING_BETTER, lineage)
    return historical(bench, unit, history, number, found, unit.ledgers, False)


def look_s0(bench: H.Bench, unit: H.Unit, history: A.History, number: int, **_: Any
            ) -> H.Transaction:
    return _order(bench, unit, history, number, FACTOR)


def look_s0_100(bench: H.Bench, unit: H.Unit, history: A.History, number: int, **_: Any
                ) -> H.Transaction:
    return _order(bench, unit, history, number, D.FACTORS["S0-100"])


def look_s0_1000(bench: H.Bench, unit: H.Unit, history: A.History, number: int, **_: Any
                 ) -> H.Transaction:
    return _order(bench, unit, history, number, D.FACTORS["S0-1000"])


def look_s0_10000(bench: H.Bench, unit: H.Unit, history: A.History, number: int, **_: Any
                  ) -> H.Transaction:
    return _order(bench, unit, history, number, D.FACTORS["S0-10000"])


#: The kind under which T14's reader refuses an alternative for the document that it gives.
GRAMMAR = "grammar"


def _searched(document: Json, evidence: Evidence, writer: Optional[RepairWriter], sample: int,
              arm: str, limit: int = R1.PATCHES, lineage: Optional[P.Lineage] = None
              ) -> R1.HybridRunR1:
    """T14's search with one round, in revision 1, by the rule of an arm of T14 and with or without
    the statistical candidates, as it says. `lineage`: another lineage of the document, whose cases
    the operations then name."""
    rule, statistical = LLM_ARMS[arm]
    bench = R1.Bench(document, evidence)
    bench.lineage = began = bench.lineage if lineage is None else lineage
    found = R1.search(bench, f"{len(evidence.episodes)} episodes", rule=rule,
                      statistical=statistical, writer=writer, sample=sample, factor=FACTOR,
                      limit=limit, rounds=1)
    for reading in (reading for x in found.rounds for reading in x.readings):
        for a in reading.alternatives:
            if a.refusal is not None and a.refusal.kind == GRAMMAR:
                confirmed(P.apply(began, a.operations).document())
    return found


def confirmed(document: Json) -> None:
    """The reader of T14 takes every exception of the loader for a refusal of the model. Before an
    alternative is lost by one, the document has to break a rule that `tests.t15_data.refusal`
    finds; a failure of the software, one that is gone the second time included, stops the unit."""
    if D.refusal(document) is None:
        raise Refused("an alternative was refused as a model that breaks no rule")


def first_valid(lineage: P.Lineage, evidence: Evidence, writer: RepairWriter, sample: int) -> Found:
    """T14's arm L: the first valid alternative, without statistics."""
    x = _searched(lineage.document(), evidence, writer, sample, "L")
    return Found.of([s.operations for s in x.steps], x.end, x.lineage)


def hybrid(lineage: P.Lineage, evidence: Evidence, writer: Optional[RepairWriter], sample: int
           ) -> Found:
    """T14's hybrid: the alternatives and the statistical candidates in one pool. Without a writer
    the statistical search."""
    x = _searched(lineage.document(), evidence, writer, sample, "H")
    return Found.of([s.operations for s in x.steps], x.end, x.lineage)


def alternatives(lineage: P.Lineage, evidence: Evidence, writer: RepairWriter, sample: int
                 ) -> List[Optional[Operations]]:
    """The proposer of H1: the alternatives of one round in the order of the answer, stated on the
    lineage given; None for one that its reading or its price refuses."""
    x = _searched(lineage.document(), evidence, writer, sample, "LS", 1, lineage)
    if x.incomplete is not None or not x.rounds:
        return []
    lost = {r.position for r in x.refused}
    return [None if a.refusal is not None or a.position in lost else a.operations
            for a in x.rounds[0].readings[-1].alternatives[:A.ALTERNATIVES]]


def _asking(bench: H.Bench, unit: H.Unit, history: A.History, number: int,
            propose: Optional[H.Proposer], otherwise: Callable[[P.Lineage, Evidence], Found]
            ) -> H.Transaction:
    """A look of L or H0. With a trigger, which is when a proposer is given, and a round left, the
    proposer makes the search and the round is spent; else `otherwise` makes the one without."""
    lineage, evidence = bench.project(unit.log).lineage, history.segment(0, history.end)
    if propose is None or unit.ledgers.rounds == A.ROUNDS:
        return historical(bench, unit, history, number, otherwise(lineage, evidence),
                          unit.ledgers, False)
    round_, ledgers = unit.ledgers.ask()
    found = propose(lineage, evidence, round_)
    assert isinstance(found, Found)
    return historical(bench, unit, history, number, found, ledgers, True)


def look_l(bench: H.Bench, unit: H.Unit, history: A.History, number: int, *,
           propose: Optional[H.Proposer] = None, **_: Any) -> H.Transaction:
    return _asking(bench, unit, history, number, propose,
                   lambda lineage, evidence: Found.of((), R1.NOTHING_BETTER, lineage))


def look_h0(bench: H.Bench, unit: H.Unit, history: A.History, number: int, *,
            propose: Optional[H.Proposer] = None, **_: Any) -> H.Transaction:
    return _asking(bench, unit, history, number, propose,
                   lambda lineage, evidence: hybrid(lineage, evidence, None, 0))


# ── 2. the arms (15.4) ──────────────────────────────────────────────────────────────────────
#: (the head's lineage, all evidence, the writer, the sample number) -> what the rule is given.
Asks = Callable[[P.Lineage, Evidence, RepairWriter, int], Sequence[Optional[Sequence[P.Operation]]]]


@dataclass(frozen=True)
class How:
    """How an arm learns; what it does with a round, for an arm that asks; and whether it deploys
    the true document at its true values."""
    arm: N.Arm
    asks: Optional[Asks] = None
    true: bool = False


def _how(name: str, rule: Optional[N.LookRule], shares: A.Shares = A.S1, event_looks: bool = True,
         explore: bool = True, asks: Optional[Asks] = None, true: bool = False) -> How:
    return How(N.Arm(name, shares, rule, event_looks, explore), asks, true)


ARMS: Mapping[str, How] = {how.arm.name: how for how in (
    _how("START", None, event_looks=False),
    _how("P", N.refit_only, event_looks=False),
    _how("S0", look_s0),
    _how("S1", H.look),
    _how("S1h", H.look, A.S1H),
    _how("L", look_l, A.H1, asks=first_valid),
    _how("H0", look_h0, A.H1, asks=hybrid),
    _how("H1", H.look, A.H1, asks=alternatives),
    _how("T", None, event_looks=False, true=True),
    _how("P-nx", N.refit_only, event_looks=False, explore=False),
    _how("S1-nx", H.look, explore=False),
    _how("S0-100", look_s0_100),
    _how("S0-1000", look_s0_1000),
    _how("S0-10000", look_s0_10000))}
LIVE = tuple(name for name, how in ARMS.items() if how.asks is not None)


# ── 3. the ledger of a live run (16.4) ──────────────────────────────────────────────────────
#: The binding makes at most this many attempts in a cycle.
CYCLE = 1 + t9_live.TRANSPORT_RETRIES
MOST_REQUESTS: int = D.LIVE["logical requests at most"]
PAUSES: int = D.LIVE["pauses at most"]
PAUSE = 1_800.0                                           # seconds
CEILING, DEFECT = "ceiling", "defect"
Key = Tuple[int, str]                                     # a logical request: unit, sha256


def attempts_for(requests: int) -> int:
    """The ceiling of the attempts: one cycle for each request, and a second one for each pause."""
    return requests * CYCLE + PAUSES * CYCLE


class Prices:
    """The limit in money of an approval, and what an attempt can cost under its assumptions."""

    def __init__(self, approval: Mapping[str, Any]) -> None:
        self.limit = Fraction(approval["US dollars at most"])
        self._each = [Fraction(approval[f"US dollars for a million {kind} tokens"]) / 10 ** 6
                      for kind in ("prompt", "completion")]
        self.most = [int(approval[f"{kind} tokens of an attempt at most"])
                     for kind in ("prompt", "completion")]
        self.largest = self.of(self.most)
        self.template = int(approval["template tokens of an attempt at most"])

    def of(self, tokens: Sequence[int]) -> Fraction:
        return sum((n * each for n, each in zip(tokens, self._each)), Fraction(0))

    def cost(self, cycle: Json) -> Tuple[Fraction, Fraction]:
        """What a cycle cost: what is known from the tokens of its answer, and what is set aside for
        its other attempts. One without an answer, one that an interruption left open or one that
        came without its tokens may have been billed, and counts as the largest."""
        known = cycle["ok"] and not cycle["interrupted"] and None not in cycle["tokens"]
        return (self.of(cycle["tokens"]) if known else Fraction(0),
                (cycle["attempts"] - known) * self.largest)


def counted(tokens: Any) -> bool:
    """What a cycle can say of its tokens: those of the prompt and those of the completion, each a
    whole number from 0 up, or None when the provider did not say it. Nothing else is a count, so
    nothing else is ever turned into money."""
    return type(tokens) is list and len(tokens) == 2 and all(
        n is None or type(n) is int and n >= 0 for n in tokens)


@dataclass(frozen=True)
class Question:
    """A logical request of a unit and arm. Its sample number is the unit's."""
    unit: int
    arm: str
    end: int
    round: int
    request: AnyRepairRequest

    @property
    def sha256(self) -> str:
        return repair_prompt_hash(self.request)

    @property
    def bytes(self) -> int:
        """Of the messages that the binding sends. A token stands for one byte at least, so the
        prompt has at most so many tokens and those of the provider's template."""
        return sum(len(m["content"].encode("utf-8")) for m in repair_messages_of(self.request))

    def row(self) -> Json:
        return {"unit": self.unit, "arm": self.arm, "end": self.end, "round": self.round,
                "kind": "revise" if isinstance(self.request, RepairReviseRequest) else "request",
                "request": self.sha256, "sample": self.unit}


class Ledger:
    """The events of a live run, append-only and numbered, and what follows from them. An event is
    checked against the ones before it, when it is written and again when it is read.

        sent      a cycle begins: the request, the bytes of its messages, the cycle's number, the
                  budgets left when all of its attempts are made and each costs the most. This is
                  what reserves them
        cycle     it ended: the attempts, whether there is an answer, whether it is billed, its
                  tokens
        pause     after a failed first cycle, for the whole run: the unit and arm it hit
        resumed   the pause is over: that request has its second cycle
        shared    another arm or look of the unit makes a request that is over: it has the same
                  outcome, an answer or none
        stopped   a ceiling, with what reached it, or a defect of the binding. Nothing follows it
        ended     every unit of the pass is finished: the sha256 of the answers of each

    A cycle whose tokens, or whose cost with everything before it, are above the approval is a
    `breach`. It follows from the cycles, so a cut before its `stopped` does not hide it, and
    nothing but that `stopped` follows it.

    `run` is the sha256 of the header of the live run; every `sent` names it. With an `account` an
    event is written there first, and the file has to be what the account says: it is behind by the
    event that a cut kept from it, or by nothing."""

    def __init__(self, path: Path, requests: int = MOST_REQUESTS, run: str = "",
                 account: Optional["Spent"] = None) -> None:
        self._journal, self._account = S.Journal(path), account
        self.most, self.run = requests, run
        self.prices = None if account is None else Prices(account.authorization)
        self.breach: List[str] = []                      # what a cycle is above the approval in
        self._money = Fraction(0), Fraction(0)           # `cost` of the cycles that ended
        self.sent: Dict[Key, Json] = {}                  # the last `sent` of every request
        self.cycles: Dict[Key, List[Json]] = {}          # the cycles that ended
        self.open: Optional[Key] = None                  # sent, and not ended
        self.last: Optional[Key] = None                  # sent last
        self.paused: Optional[Key] = None                # the request of a pause not over
        self.resumed: Set[Key] = set()                   # may have its second cycle
        self.uses: Dict[Key, List[Tuple[str, int, int]]] = {}     # the arm, look and round of each
        self.pauses = 0
        self._pause: Dict[Key, int] = {}                 # the pause that a request brought
        self._owed = False                               # a failed cycle waits for its pause
        self.stopped: Optional[Json] = None
        self.ended: Optional[Json] = None
        lines = self._journal.read()
        if account is not None:
            kept = account.events()
            require(kept[:len(lines)] == lines and len(kept) <= len(lines) + 1,
                    f"the ledger has {len(lines)} events and is not what the account says, which "
                    f"has {len(kept)}")
            for line in kept[len(lines):]:
                self._journal.append(line)
            lines = kept
        for n, event in enumerate(lines):
            event = dict(event)
            require(event.pop("n", None) == n, f"line {n} of the ledger is missing")
            self._take(event)

    def write(self, event: str, **fields: Any) -> None:
        line = {"event": event, **fields}
        self._take(json.loads(canonical_key(line)))
        line = {"n": len(self._journal), **line}
        if self._account is not None:
            self._account.append(line)
        self._journal.append(line)

    def answered(self, key: Key) -> bool:
        return any(c["ok"] for c in self.cycles.get(key, ()))

    def over(self, key: Key) -> bool:
        """The request has its answer, or it has none and gets no further cycle."""
        return bool(self.cycles.get(key)) and self.open != key and self.paused != key and (
            self.answered(key) or key not in self.resumed or len(self.cycles[key]) == 2)

    @property
    def attempts(self) -> int:
        """At the provider; those of a cycle that is not over count in full."""
        return sum(c["attempts"] for listed in self.cycles.values() for c in listed) + (
            CYCLE if self.open is not None else 0)

    def cost(self) -> Tuple[Fraction, Fraction]:
        """In US dollars, under the prices of the approval: what is known, and what is set aside for
        the attempts whose billing is not known."""
        known, aside = self._money
        return known, aside + (CYCLE * self.prices.largest if self.prices is not None
                               and self.open is not None else 0)

    def counts(self) -> Json:
        """The counts of 16.4, apart. The provider may have billed any attempt that has no answer
        here: a failed one, and those that an interruption left open."""
        every = [c for listed in self.cycles.values() for c in listed]
        billed = sum(c["billed"] for c in every)
        out: Json = {
            "logical requests": len(self.sent), "provider attempts": self.attempts,
            "attempts known to be billed": billed,
            "attempts whose billing is not known": self.attempts - billed,
            "pauses": self.pauses, "interrupted cycles": sum(c["interrupted"] for c in every)}
        if self.prices is not None:
            known, aside = self.cost()
            out["US dollars"] = {
                "known": float(known), "set aside for attempts whose billing is not known":
                float(aside), "left": float(self.prices.limit - known - aside)}
        return out

    def failed(self, key: Key) -> bool:
        """The request had a cycle without an answer."""
        return any(not c["ok"] for c in self.cycles.get(key, ()))

    def outages(self) -> List[Json]:
        """Every request with a failed cycle: the unit and the arms it hit, its pause, its cycles
        and whether it has an answer in the end."""
        return [{"unit": key[0], "request": key[1],
                 "arms": list(dict.fromkeys(arm for arm, *_ in self.uses[key])),
                 "pause": self._pause.get(key), "cycles": len(self.cycles[key]),
                 "answered": self.answered(key)} for key in self.sent if self.failed(key)]

    def left(self, key: Key, round_: int) -> Json:
        """The budgets left once a cycle of the request is sent, every attempt of it at the most it
        can cost."""
        out: Json = {
            "rounds": A.ROUNDS - round_ - 1,
            "requests": self.most - len(self.sent) - (key not in self.sent),
            "attempts": attempts_for(self.most) - self.attempts - CYCLE}
        if self.prices is not None:
            out["US dollars"] = str(self.prices.limit - sum(self.cost())
                                    - CYCLE * self.prices.largest)
        return out

    def too_long(self, size: int) -> bool:
        """Whether a prompt of so many bytes can have more tokens than the approval assumes."""
        return self.prices is not None and size + self.prices.template > self.prices.most[0]

    def _above(self, key: Key, tokens: Sequence[Optional[int]]) -> List[str]:
        """What is above the approval once a cycle of the request ended with these tokens."""
        if self.prices is None:
            return []
        (prompt, completion), most = tokens, self.prices.most
        size = self.sent[key]["bytes"] + self.prices.template
        return [what for what, n, limit in (
            ("prompt tokens", prompt, most[0]), ("completion tokens", completion, most[1]),
            ("prompt tokens for the bytes sent", prompt, size),
            ("US dollars", sum(self.cost()), self.prices.limit)) if n is not None and n > limit]

    def check_going(self) -> None:
        """Refuse a run that is over without its end: one that was stopped, or one with a breach
        whose stop a cut kept from the file."""
        if self.stopped is not None and self.stopped["reason"] == DEFECT:
            raise Refused("a defect of the binding stopped this run: it is not continued, replayed "
                          "or evaluated")
        if self.stopped is not None or self.breach:
            raise CeilingReached("a ceiling stopped this run: it is not continued, replayed or "
                                 "evaluated")

    def _take(self, e: Json) -> None:
        key: Key = (e["unit"], e["request"]) if "request" in e else (-1, "")
        event, done = e["event"], self.cycles.get(key, [])
        require(self.stopped is None, "the ledger goes on after the run was stopped")
        require(self.ended is None, "the ledger goes on after the end of the pass")
        require(not self.breach or event == "stopped" and e["reason"] == CEILING,
                f"the ledger goes on after a cycle above the approval: {', '.join(self.breach)}")
        require(not self._owed or event in ("pause", "stopped"), "a failed cycle without its pause")
        self._owed = False
        if event == "sent":
            require(self.open is None, "a request is sent while another one is in flight")
            require(self.paused is None, "a request is sent in a pause")
            require(e["run"] == self.run, "a request of another live run")
            require(e["cycle"] == len(done) + 1 and not self.answered(key)
                    and (not done or len(done) == 1 and key in self.resumed),
                    f"unit {key[0]}: a cycle that 16.4 does not give")
            left = self.left(key, e["round"])
            require(e["left"] == left and enough(left), f"other budgets than {left}")
            size = e.get("bytes")
            require(type(size) is int and size > 0 and not self.too_long(size),
                    "a request is sent that can have more tokens than the approval assumes")
            self.sent[key], self.open, self.last = e, key, key
            if (e["arm"], e["end"], e["round"]) not in self.uses.setdefault(key, []):
                self.uses[key].append((e["arm"], e["end"], e["round"]))
        elif event == "cycle":
            require(key == self.open, "a cycle ends that was not sent")
            require(type(e["attempts"]) is int and 1 <= e["attempts"] <= CYCLE and e["attempts"]
                    == (CYCLE if e["interrupted"] else len(e["log"])),
                    f"{e['attempts']} attempts in a cycle")
            require(counted(e.get("tokens")),
                    f"token counts that are none: {e.get('tokens')!r}")
            self.cycles.setdefault(key, []).append(e)
            self.open = None
            if self.prices is not None:
                (known, aside), (more, held) = self._money, self.prices.cost(e)
                self._money = known + more, aside + held
            self.breach = self._above(key, e["tokens"])
            self._owed = not e["ok"] and not done and self.pauses < PAUSES
        elif event == "pause":
            require(key == self.last and self.open is None and self.paused is None
                    and len(done) == 1 and not self.answered(key) and key not in self.resumed
                    and e["pause"] == self.pauses + 1 <= PAUSES
                    and e["arm"] == self.sent[key]["arm"], "a pause that 16.4 does not give")
            self.pauses, self.paused, self._pause[key] = self.pauses + 1, key, e["pause"]
        elif event == "resumed":
            require(self.paused is not None, "the end of a pause that did not begin")
            assert self.paused is not None
            self.resumed.add(self.paused)
            self.paused = None
        elif event == "shared":
            use = (e["arm"], e["end"], e["round"])
            require(self.over(key) and use not in self.uses[key]
                    and e["kind"] == self.sent[key]["kind"], "a request that is not made again")
            self.uses[key].append(use)
        elif event == "ended":
            require(all(map(self.over, self.sent)), "a pass ends with a request that is not over")
            self.ended = e
        else:
            require(event == "stopped" and e["reason"] in (CEILING, DEFECT), f"an event {event!r}")
            self.stopped = e


def enough(left: Json) -> bool:
    return all(Fraction(x) >= 0 for x in left.values())


#: Where the accounts of the live budgets are: outside of the repository and of every live folder,
#: in the home directory that the system has for the user, whatever the environment says.
ACCOUNTS = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".local" / "state" / "maaos-t15"


class Spent(Protocol):
    """What a ledger takes as its account."""
    authorization: Json

    def events(self) -> Tuple[Any, ...]: ...

    def append(self, line: Json) -> None: ...


class Account:
    """What was spent under one authorization (A.8, 15): its identity, then every event of the
    ledger, each before the ledger has it. It is the authority. There is one for a registered set;
    a second approval, benchmark, protocol or folder finds the first one's and is refused.

    It protects against accidents and against a second budget by a second folder, checkout or
    process, a copied or an older ledger, and a deleted folder. It does not protect against somebody
    who removes or sets back this file and the live folder together."""

    def __init__(self, folder: Path, authorization: Json) -> None:
        path = folder / "account.jsonl"
        self._journal, self.authorization = S.Journal(path), authorization
        head = {"authorization": authorization,
                "identity": DP.sha256(DP.canonical(authorization))}
        if not self._journal.lines():
            write_durably(path, DP.canonical(head) + b"\n")
            self._journal = S.Journal(path)
        require(self._journal.read()[0] == head, "the budget of this set is that of another "
                                                 "authorization")

    def events(self) -> Tuple[Any, ...]:
        return self._journal.read()[1:]

    def append(self, line: Json) -> None:
        self._journal.append(line)


# ── 4. the stored answers (16.3) ────────────────────────────────────────────────────────────
ANSWER = frozenset(("unit", "arm", "end", "round", "kind", "request", "sample", "model",
                    "completion", "answer", "attempts", "cycles", "tokens", "finish", "cut"))


class NotStored(Refused):
    """A replay asks for something that the live run did not store."""


class Answers:
    """The stored answers of a live run: a file for each unit, a line for each logical request. An
    answer is looked up in the file of its unit and nowhere else, and a file with a line of another
    unit is refused."""

    def __init__(self, folder: Path, model: str = MODEL) -> None:
        self.folder, self.model = folder, model
        self.sent: Optional[Mapping[Key, Json]] = None    # of the ledger, in a replay
        self._units: Dict[int, Dict[str, Json]] = {}

    def path(self, unit: int) -> Path:
        return self.folder / f"unit_{unit}.jsonl"

    def of(self, unit: int) -> Dict[str, Json]:
        """The lines of a unit by the sha256 of the request."""
        if unit not in self._units:
            found: Dict[str, Json] = {}
            for line in S.Journal(self.path(unit)).read():
                where = f"{self.path(unit).name}: "
                require(set(line) == ANSWER, where + "a line with other fields")
                require(line["unit"] == line["sample"] == unit, where + f"a line of unit "
                                                                        f"{line['unit']}")
                require(line["model"] == self.model, where + f"an answer of {line['model']}")
                require(line["request"] not in found, where + "a request that is there twice")
                found[line["request"]] = line
            self._units[unit] = found
        return self._units[unit]

    def find(self, question: Question) -> Optional[Json]:
        return self.of(question.unit).get(question.sha256)

    def add(self, line: Json) -> None:
        """Store a line before anything reads it."""
        unit = line["unit"]
        require(set(line) == ANSWER and line["model"] == self.model
                and line["request"] not in self.of(unit), "an answer that is stored already")
        S.Journal(self.path(unit)).append(line)
        del self._units[unit]                             # read back from the file

    def units(self) -> Tuple[int, ...]:
        names = sorted(p.name for p in self.folder.iterdir()) if self.folder.is_dir() else []
        found = [int(n[5:-6]) for n in names if n[5:-6].isdigit()]
        require(sorted(self.path(u).name for u in found) == names, f"other files than answers in "
                                                                   f"{self.folder.name}")
        return tuple(sorted(found))

    def digest(self, unit: int) -> Optional[str]:
        """The sha256 of the unit's file, for the part that is computed from it."""
        path = self.path(unit)
        return DP.sha256(path.read_bytes()) if path.is_file() else None

    def digests(self) -> Dict[str, Optional[str]]:
        return {str(unit): self.digest(unit) for unit in self.units()}

    def stored(self, question: Question) -> Json:
        """The `ask` of a replay: it sends nothing. The request that the replay made has the bytes
        that the ledger says were sent."""
        line = self.find(question)
        if line is None:
            raise NotStored(f"unit {question.unit}, {question.arm}, the look at {question.end}: no "
                            f"stored answer to the request {question.sha256[:12]}")
        require(self.sent is None
                or self.sent[question.unit, question.sha256]["bytes"] == question.bytes,
                f"unit {question.unit}: the ledger has other bytes for the request "
                f"{question.sha256[:12]} than its messages")
        return line


def agree(ledger: Ledger, answers: Answers) -> None:
    """The ledger and the answers of a run at rest are two records of one thing."""
    lines = {(u, r): line for u in answers.units() for r, line in answers.of(u).items()}
    require(set(lines) == {k for k in ledger.sent if ledger.over(k)},
            "the ledger and the answers are not of the same requests")
    for key, line in lines.items():
        cycles, sent = ledger.cycles[key], ledger.sent[key]
        require((line["answer"] is not None) == ledger.answered(key)
                and line["cycles"] == len(cycles)
                and all(line[k] == sent[k] for k in ("arm", "end", "round", "kind"))
                and line["attempts"] == [a for c in cycles for a in c["log"]]
                and canonical_key(line["tokens"]) == canonical_key(cycles[-1]["tokens"]),
                f"unit {key[0]}: the ledger and the answer differ")
    require(ledger.ended is None or ledger.ended["answers"] == answers.digests(),
            "an answer is not what it was at the end of the pass")


# ── 5. sending (16.4) ───────────────────────────────────────────────────────────────────────
class Binding(Protocol):
    """`tests.t9_live.LiveRepairWriter`: `records[-1]` is the record of the last call."""
    records: List[Any]

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str: ...


class CeilingReached(Refused):
    """Nothing more may be sent in this run."""


class Defect(RuntimeError):
    """The binding failed in another way than by transport. The run is over."""


class Overlap(AssertionError):
    """A request while another one is in flight."""


#: Work for a pause. It is given the seconds left, as a function, and no live answer.
Meanwhile = Callable[[Callable[[], float]], None]


def encodable(text: Optional[str]) -> Optional[str]:
    """A text a file can hold: a lone surrogate is written as its escape."""
    return None if text is None else text.encode("utf-8", "backslashreplace").decode("utf-8")


def as_told(value: Any) -> str:
    """What the binding gave in the place of a count, as a text for the ledger."""
    try:
        return encodable(repr(value)[:200]) or ""
    except Exception:
        return type(value).__name__


class Sender:
    """The one place that sends. A request that has a stored line is not sent. Opened on the files
    of an interrupted run it first ends what was under way: the open cycle, then its pause. It is
    not opened on those of a run that was stopped. After every cycle the tokens and the money are
    compared with the approval; a check after an answer does not undo what the provider charged."""

    def __init__(self, binding: Binding, ledger: Ledger, answers: Answers, *,
                 meanwhile: Optional[Meanwhile] = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 hold: Callable[[bool], None] = lambda held: None) -> None:
        self._binding, self.ledger, self.answers = binding, ledger, answers
        self._meanwhile, self._clock, self._sleep, self._hold = meanwhile, clock, sleep, hold
        self._flight = threading.Lock()
        self.waited = 0.0
        self._recover()

    def _recover(self) -> None:
        x = self.ledger
        if x.stopped is None:
            self._stop(x.breach)
        x.check_going()
        if x.open is not None:
            line = self.answers.of(x.open[0]).get(x.open[1])
            log = [] if line is None else line["attempts"]
            known = sum(len(c["log"]) for c in x.cycles.get(x.open, []))
            self._ended(x.sent[x.open], log[known:], line is not None,
                        line is not None and line["completion"] is not None, interrupted=True,
                        tokens=(None, None) if line is None else line["tokens"])
        if x.paused is not None:
            self._wait()
        elif x.last is not None and x.over(x.last):
            self._after(x.last)
        agree(x, self.answers)

    def ask(self, question: Question) -> Json:
        """The stored line of a request, which is sent when it has none."""
        if not self._flight.acquire(blocking=False):
            raise Overlap("a second request while one is in flight")
        try:
            self.ledger.check_going()
            while (line := self.answers.find(question)) is None:
                self._cycle(question)
            x, row = self.ledger, question.row()
            if (row["arm"], row["end"], row["round"]) not in x.uses[row["unit"], row["request"]]:
                x.write("shared", **{k: v for k, v in row.items() if k != "sample"})
            return line
        finally:
            self._flight.release()

    def _stop(self, what: Sequence[str]) -> None:
        """End the run for good when something is above the approval, or would be."""
        if what:
            self.ledger.write("stopped", reason=CEILING, what=list(what))
            raise CeilingReached(f"a ceiling of 16.4 is reached: {', '.join(what)}")

    def _cycle(self, question: Question) -> None:
        """One cycle, and what 16.4 makes of its end. The watchdog does not break off a request: an
        answer that arrives is stored and counted before the run stops (A.19)."""
        with L.unbroken():
            key = self._sent(question)
        if key is not None:
            self._after(key)

    def _sent(self, question: Question) -> Optional[Key]:
        """The request, its answer and its cycle. The key of one without an answer."""
        x, row, size = self.ledger, question.row(), question.bytes
        key: Key = (question.unit, row["request"])
        left = x.left(key, question.round)
        self._stop([name for name in left if not enough({name: left[name]})]
                   + ["bytes of the request"] * x.too_long(size))
        x.write("sent", **row, bytes=size, run=x.run, cycle=len(x.cycles.get(key, [])) + 1,
                left=left)
        before, answer = len(self._binding.records), None
        try:
            try:
                answer = encodable(self._binding.complete(question.request, question.unit)) or ""
            except t9_live.TransportError:
                pass
            record = self._last(before)
            if not counted([record.prompt_tokens, record.completion_tokens]):
                raise Defect("the binding gave token counts that are none")
        except Exception as error:
            made = self._binding.records[before:]
            x.write("stopped", reason=DEFECT, unit=question.unit, request=row["request"],
                    error=error_said(f"{type(error).__name__}: {error}"),
                    attempts=len(getattr(made[-1], "attempts", ())) if made else None,
                    completion=encodable(getattr(made[-1], "raw_completion", None)) if made
                    else None,
                    tokens=[as_told(getattr(made[-1], f"{kind}_tokens", None))
                            for kind in ("prompt", "completion")] if made else None)
            raise Defect(f"unit {question.unit}, {question.arm}: {type(error).__name__}: {error}"
                         ) from error
        log = self._log(record, key)
        if answer is None:
            self._ended(x.sent[key], log, False, False)
            return key
        self._store(row, answer, record, log)
        self._ended(x.sent[key], log, True, record.raw_completion is not None,
                    tokens=(record.prompt_tokens, record.completion_tokens))
        return None

    def _last(self, before: int) -> Any:
        records = self._binding.records
        if len(records) != before + 1 or not 1 <= len(records[-1].attempts) <= CYCLE:
            raise Defect("the binding did not record its call as one cycle")
        return records[-1]

    def _log(self, record: Any, key: Key) -> List[Json]:
        cycle = len(self.ledger.cycles.get(key, [])) + 1
        return [{"cycle": cycle, "attempt": i, "seconds": a["seconds"],
                 "error": error_said(a["error"])} for i, a in enumerate(record.attempts)]

    def _ended(self, sent: Json, log: List[Json], ok: bool, billed: bool, *,
               interrupted: bool = False,
               tokens: Sequence[Optional[int]] = (None, None)) -> None:
        self.ledger.write("cycle", unit=sent["unit"], request=sent["request"], cycle=sent["cycle"],
                          attempts=CYCLE if interrupted else len(log), log=log, ok=ok,
                          billed=billed, interrupted=interrupted, tokens=list(tokens))
        self._stop(self.ledger.breach)

    def _store(self, row: Json, answer: Optional[str], record: Any, log: List[Json]) -> None:
        key = (row["unit"], row["request"])
        cycles = self.ledger.cycles.get(key, [])
        said = {name: getattr(record, name, None) for name in (
            "raw_completion", "prompt_tokens", "completion_tokens", "finish_reason", "cut")}
        self.answers.add({
            **{k: row[k] for k in ("unit", "arm", "end", "round", "kind", "request", "sample")},
            "model": self.answers.model, "completion": encodable(said["raw_completion"]),
            "answer": answer, "attempts": [a for c in cycles for a in c["log"]] + log,
            "cycles": len(cycles) + (answer is not None),
            "tokens": [said["prompt_tokens"], said["completion_tokens"]],
            "finish": said["finish_reason"], "cut": said["cut"]})

    def _after(self, key: Key) -> None:
        """After a cycle that ended: nothing when the request has its line; a pause after a failed
        first cycle, while there is one; else the request has no answer."""
        x, row = self.ledger, self.ledger.sent[key]
        if key[1] in self.answers.of(key[0]):
            return
        require(not x.answered(key), f"unit {key[0]}: an answer of the ledger is not stored")
        if row["cycle"] == 1 and x.pauses < PAUSES:
            x.write("pause", unit=key[0], arm=row["arm"], request=key[1], pause=x.pauses + 1)
            self._wait()
        else:
            self._store(row, None, None, [])

    def _wait(self) -> None:
        """At least `PAUSE` seconds, and until the work of the pause is done."""
        began = self._clock()

        def left() -> float:
            return PAUSE - (self._clock() - began)
        self._hold(True)
        if self._meanwhile is not None:
            self._meanwhile(left)
        while (seconds := left()) > 0:
            self._sleep(seconds)
        self.waited += self._clock() - began
        self.ledger.write("resumed")
        self._hold(False)


def spent(line: Json) -> int:
    """The attempts of a stored line: a cycle that failed or was interrupted counts in full."""
    last = sum(a["cycle"] == line["cycles"] for a in line["attempts"])
    return CYCLE * (line["cycles"] - 1) + (CYCLE if line["answer"] is None else last)


def asks_on(rows: Sequence[Json]) -> bool:
    """The stop rule of 16.4, from the rows of one unit and arm: it asks nothing more after a
    request without an answer. The other arms of the unit go on; one that makes the same request
    has the same stored line, so it stops there too."""
    return all(r["answer"] is not None for r in rows)


def usable(line: Json) -> bool:
    """Whether the text of a stored line is given to a proposer. A completion that is empty, that
    was cut, or of which the binding does not say that it is whole is an answer without a valid
    content (16.4): it is stored as it came, is not asked for again as a failure, and what it holds
    is not read, also when it could be."""
    return line["cut"] is False and line["finish"] not in CUT and bool(line["answer"].strip())


#: The ends of a completion that the provider did not let end by itself.
CUT = ("length", "content_filter")


def no_answer(request: AnyRepairRequest, why: str) -> NoReturn:
    """Raise what T14's search takes for a request without an answer, by T14's own writer."""
    line = {"answer": None, "no answer": why}
    t14_runs.Answers({}, lambda *_: line)(request, {"request_sha256": "", "sample": 0})
    raise AssertionError("T14's writer gave an answer")


class Asking:
    """The writer of one unit and arm, and its rows of `requests.jsonl`. When `asks_on` says no it
    has no answer to give. A row is of the occurrence that was sent when the stored line says so,
    and else it reuses the line. An answer that is not `usable` is given as an empty text, live and
    in a replay: the one revision of the round follows as after any answer without a valid
    content. In a unit a row is in `journal` before its answer is given to anybody (A.13, 1)."""

    def __init__(self, unit: int, arm: str, ask: Callable[[Question], Json],
                 journal: Optional[S.Journal] = None) -> None:
        self._unit, self._arm, self._ask, self._journal = unit, arm, ask, journal
        self.at = (0, 0)                                  # the end of the look, and the round
        self.rows: List[Json] = []
        self._again: List[Json] = []                      # of a round that is asked again

    def restore(self, end: int, cut: Optional[int], rounds: int) -> None:
        """The rows that were written, of the first `rounds` rounds. Those of the round `cut` at
        `end`, which is asked again after an interruption, have to come again as they are (A.13, 3)."""
        self.rows = [] if self._journal is None else list(self._journal.read())
        if any(r["round"] >= rounds for r in self.rows):
            raise S.StoreError(f"unit {self._unit}, {self._arm}: a request of a round that was not "
                               f"asked")
        while self.rows and cut is not None and (self.rows[-1]["end"], self.rows[-1]["round"]) == (
                end, cut):
            self._again.insert(0, self.rows.pop())

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str:
        if not asks_on(self.rows):
            no_answer(request, "an earlier request of the unit and arm has no answer")
        question = Question(self._unit, self._arm, *self.at, request)
        require(sample == self._unit, "the sample number of a request is its unit")
        row, line = question.row(), self._ask(question)
        answer: Optional[str] = line["answer"]
        reused = any(line[k] != row[k] for k in ("arm", "end", "round"))
        said = {
            **{k: row[k] for k in ("end", "round", "kind", "request")}, "reused": reused,
            "answer": None if answer is None else DP.sha256(answer.encode("utf-8")),
            "usable": answer is not None and usable(line),
            "attempts": 0 if reused else spent(line)}
        if not self._again:
            if self._journal is not None:
                self._journal.append(said)
        elif said != self._again.pop(0):
            raise S.StoreError(f"unit {self._unit}, {self._arm}: the round at {row['end']} is asked "
                               f"again after an interruption, and is another one")
        self.rows.append(said)
        if answer is None:
            no_answer(request, "no answer after the cycles of 16.4")
        return answer if usable(line) else ""


# ── 6. policies (decision 8) ────────────────────────────────────────────────────────────────
JULIA = os.environ.get("MAAOS_JULIA_BIN",
                       str(Path.home() / ".local/opt/julia-1.10.13/bin/julia"))
JULIA_MEMORY = 4 * 1024 ** 3
#: In front of the command of the solver: the kernel ends the solver together with the thread that waits
#: for it. One whose run was killed would go on beside the solver of the next run.
WITH_ITS_RUN = ("setpriv", "--pdeathsig", "KILL") if shutil.which("setpriv") else ()
#: The signals by which something outside of a run stops its solver, when the run did not send them.
FROM_OUTSIDE = (signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


@dataclass(frozen=True)
class Solver:
    """What gives policies: their kind, the settings a session names, and the solve of a batch of
    tables files, a policy file or None for each. The run sets `stop` to end a batch that another
    thread waits for; the batch then raises `SolverStopped`."""
    kind: str
    settings: DP.SolverSettings
    batch: Callable[[Sequence[bytes], bytes], Sequence[Optional[bytes]]]
    stop: threading.Event = field(default_factory=threading.Event, compare=False, repr=False)


class SolverStopped(RuntimeError):
    """The solver was stopped from outside. Nothing is known of its models: it was no attempt, and
    nothing of it is an outcome (A.19)."""


class Made(List[Optional[bytes]]):
    """The policies of a batch, and what is known of the process that made them: how it ended, its peak
    of resident memory, and when each policy was there. A stand-in gives a plain list."""

    def __init__(self, policies: Iterable[Optional[bytes]], how: str, peak: int,
                 at: Sequence[Optional[float]]) -> None:
        super().__init__(policies)
        self.how, self.peak, self.at = how, peak, at


def _resident(pid: int, what: str = "VmRSS:") -> int:
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except OSError:
        return 0
    return sum(int(x.split()[1]) * 1024 for x in lines if x.startswith(what))


def address_limit() -> Optional[int]:
    """The least limit on the address space of this process, soft or hard. None when it has none."""
    limits = [x for x in resource.getrlimit(resource.RLIMIT_AS) if x != resource.RLIM_INFINITY]
    return min(limits, default=None)


def no_address_limit() -> None:
    """The solver takes the limits of the process that starts it, and it has none on its address space
    (A.19, P4): it reserves more than it uses, and would end where its registered limit does not."""
    limit = address_limit()
    require(limit is None, f"the pinned solver is not started from a process whose address space has a "
                           f"limit: this one has {limit} bytes (ulimit -v)")


def solve_batch(tables: Sequence[bytes], settings: bytes, stop: Optional[threading.Event] = None
                ) -> List[Optional[bytes]]:
    """Every tables file in one process of `julia/solve_bound.jl`, from the repository root. The
    process is stopped above `JULIA_MEMORY`; what it had solved by then is kept. A policy file that it
    did not finish has no end of its line and is none. `stop`: see `Solver`."""
    require(os.environ.get("MAAOS_JULIA") == "1", "opt-in: set MAAOS_JULIA=1")
    no_address_limit()
    stop = stop or threading.Event()
    with tempfile.TemporaryDirectory(prefix="t15-solve-") as folder:
        place = Path(folder)
        (place / "settings.json").write_bytes(settings)
        for i, data in enumerate(tables):
            (place / f"{i:05d}.tables.json").write_bytes(data)
        process = subprocess.Popen(
            [*WITH_ITS_RUN, JULIA, "--project=julia", "julia/solve_bound.jl",
             str(place / "settings.json"), folder],
            cwd=D.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        peak, above = 0, False
        try:
            while process.poll() is None and not above and not stop.is_set():
                now = _resident(process.pid)
                peak, above = max(peak, now, _resident(process.pid, "VmHWM:")), now > JULIA_MEMORY
                if not above:
                    stop.wait(0.2)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
        how = how_it_ended(process.returncode, above, stop.is_set())
        made = [place / f"{i:05d}.policy.json" for i in range(len(tables))]
        found = [p.read_bytes() if p.is_file() else b"" for p in made]
        return Made([x if x.endswith(b"\n") else None for x in found], how, peak,
                    [p.stat().st_mtime if x.endswith(b"\n") else None for p, x in zip(made, found)])


def how_it_ended(code: int, above: bool, stopped: bool) -> str:
    """How a process of the solver ended, by its exit code. `above`: it was found above its own limit,
    which the run then ends with a KILL. `stopped`: by the run, which itself ends. What is no attempt
    is raised (A.19): a stop from outside, also one that the solver answers with the exit code of the
    signal, and a solver that did not start."""
    number = -code if code < 0 else code - 128
    if stopped:
        raise SolverStopped("the solver was stopped with its run")
    if above and code == -signal.SIGKILL:
        return f"stopped at its limit of {JULIA_MEMORY} bytes"
    if number in FROM_OUTSIDE:
        raise SolverStopped(f"the solver was stopped from outside ({signal.Signals(number).name})")
    if WITH_ITS_RUN and code in (126, 127):
        raise OSError(f"the solver did not start (exit code {code})")
    return f"signal {-code}" if code < 0 else f"exit code {code}"


def julia() -> Solver:
    """The pinned solver."""
    stop = threading.Event()
    return Solver(DP.JULIA_BOUND, D.settings(), functools.partial(solve_batch, stop=stop), stop)


def _qmdp_batch(tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
    return [DP.qmdp_policy(Tables.from_json(json.loads(t))) for t in tables]


def qmdp() -> Solver:
    """The policies of the tests. A run on validation or final data refuses them."""
    return Solver(DP.TEST_QMDP, DP.QMDP_SETTINGS, _qmdp_batch)


class Solved(NamedTuple):
    """A policy, or why there is none. The reason is a function of the tables file alone."""
    policy: Optional[bytes]
    reason: str = ""


#: Why a process of the solver is started.
BATCH, AFTER_BREAK, AFTER_REFUSAL = "batch", "alone after a break", "alone after a refusal"
NO_POLICY = "the solver gave no policy"


class Asked(NamedTuple):
    """The models that one process of the solver gets, by the sha256 of their files, and why."""
    digests: Tuple[str, ...]
    why: str


class Attempts:
    """Which models a process of the solver is asked for next, and about which nothing more is asked
    (A.19, "What a failed solve is"). The solver works through a batch in order and ends at the first
    model that fails. The first one without a policy was tried, and is tried once more, alone. The ones
    after it were not tried; they go into the next batch, before newer ones. A model whose policy was
    refused was tried. So "no policy" follows from a failed attempt alone and from nothing else.

    Nothing is read or written here, and a process that was stopped from outside is not told: it was no
    attempt. The two orders of the work and the screen have this one rule."""

    def __init__(self) -> None:
        self._alone: List[Asked] = []
        self._untried: Tuple[str, ...] = ()
        self._newer: Set[str] = set()
        self._under_way: Tuple[str, ...] = ()

    def want(self, digests: Iterable[str]) -> None:
        """Models whose policies are missing. One that is asked for already keeps its place."""
        there = {*self._under_way, *self._untried, *(a.digests[0] for a in self._alone)}
        self._newer |= set(digests) - there

    def next(self) -> Optional[Asked]:
        """A model that is to be tried alone, else all the others; None when there are none."""
        if self._alone:
            asked = self._alone.pop(0)
        else:
            asked = Asked((*self._untried, *sorted(self._newer)), BATCH)
            self._untried, self._newer = (), set()
        self._under_way = asked.digests
        return asked if asked.digests else None

    def over(self, asked: Asked, found: Mapping[str, Solved]) -> List[str]:
        """What the process gave for each of its models. The ones about which nothing more is asked:
        each with a policy, and one without it after its attempt alone."""
        self._under_way = ()
        if asked.why != BATCH:
            return list(asked.digests)
        lost = [d for d in asked.digests if found[d].policy is None]
        none = [d for d in lost if found[d].reason == NO_POLICY]
        self._untried = tuple(none[1:])
        self._alone += [Asked((d,), AFTER_BREAK if d in none else AFTER_REFUSAL)
                        for d in lost if d not in self._untried]
        return [d for d in asked.digests if d not in lost]


class Ended(NamedTuple):
    """What came of one process of the solver: the policies, or the error; when it began and ended, by
    the clock of the machine; and its seconds."""
    made: Sequence[Optional[bytes]]
    error: Optional[BaseException]
    begin: float
    end: float
    seconds: float


class Policies:
    """The policies of a run by the sha256 of the tables file: from the cache, or all the missing
    ones from one batch. `Attempts` says what is tried once more, alone; a model that then has no
    policy has none, and that is an outcome. An outcome that a unit is told is written down first, and
    holds for the whole run (A.13, 4). The model that `reference` is of has that policy and is not
    solved; another one for it in the cache stops the run. `batches.jsonl` says of every process of the
    solver what it was asked for and how it ended; nothing is read from it."""

    def __init__(self, solver: Solver, folder: Path, reference: Optional[bytes] = None) -> None:
        self.solver = solver
        self.blobs = DP.BlobStore(folder / "blobs")
        self._cache = DP.PolicyCache(folder / "cache", self.blobs)
        self._settings = solver.settings.digest()
        self._journal = S.Journal(folder / "unsolved.jsonl")
        self._log = S.Journal(folder / "batches.jsonl")
        self._none: Dict[str, str] = {}
        self.read()
        self.solves = self.batches = self.reused = 0
        self.seconds = 0.0
        self.reference: Dict[str, bytes] = {} if reference is None else {
            DP.read_binding(reference, solver.kind).tables_sha256: reference}

    def read(self) -> None:
        """The outcomes that are written down. A run reads them again when it has its folder: another
        process can have written one since this object was made."""
        self._none = {x["tables"]: x["reason"] for x in self._journal.read()
                      if x["settings"] == self._settings}

    def known(self, wants: Mapping[str, bytes]) -> Dict[str, Solved]:
        """Those that have a policy or an outcome already."""
        out: Dict[str, Solved] = {}
        for digest in sorted(set(wants) & set(self.reference)):
            policy = self.reference[digest]
            self._cache.store(self._settings, digest, policy, self.solver.kind, "the reference")
            out[digest] = Solved(policy)
        for digest in sorted(set(wants) - set(out)):
            found = self._cache.lookup(self._settings, digest)
            if found is not None:
                out[digest] = Solved(self.blobs.get(found.policy_sha256))
                self.reused += 1
            elif digest in self._none:
                out[digest] = Solved(None, self._none[digest])
        return out

    def of(self, wants: Mapping[str, bytes], outcome: bool = False) -> Dict[str, Solved]:
        """`outcome`: units are told, so that a model without a policy has none from here on."""
        out, rule = self.known(wants), Attempts()
        rule.want(set(wants) - set(out))
        while (asked := rule.next()) is not None:
            out.update(self.over(rule, asked, self.solve(asked, wants), outcome))
        return out

    def solve(self, asked: Asked, tables: Mapping[str, bytes]) -> Ended:
        """One process of the solver, to its end. Nothing of the run is read or written, so that
        another thread than the main one can wait for it."""
        begin, began = time.time(), time.perf_counter()
        made: Sequence[Optional[bytes]] = ()
        error: Optional[BaseException] = None
        try:
            made = self.solver.batch([tables[d] for d in asked.digests], self.solver.settings.dumps())
        except BaseException as raised:                   # `over` raises it
            error = raised
        return Ended(made, error, begin, time.time(), time.perf_counter() - began)

    def over(self, rule: Attempts, asked: Asked, ended: Ended, outcome: bool) -> Dict[str, Solved]:
        """After the end of a process: its policies are checked and stored, an outcome is on the disk,
        and the models that have the one or the other are given back. The error of a process that is no
        attempt is raised, and nothing of it is kept."""
        self._note(asked, ended)
        if ended.error is not None:
            raise ended.error
        made, digests = ended.made, asked.digests
        self.seconds += ended.seconds
        self.solves, self.batches = self.solves + len(digests), self.batches + 1
        require(len(made) == len(digests), f"{len(made)} policies for {len(digests)} models")
        found = {d: self._checked(d, policy) for d, policy in zip(digests, made)}
        out = {d: found[d] for d in rule.over(asked, found)}
        for digest, solved in out.items():
            if outcome and solved.policy is None:
                self._none[digest] = solved.reason
                self._journal.append({"settings": self._settings, "tables": digest,
                                      "reason": solved.reason})
        return out

    def _note(self, asked: Asked, ended: Ended) -> None:
        """The line of a process. The seconds of a model are those since the policy before it, of the
        first one since the begin."""
        made, error = ended.made, ended.error
        known = made if isinstance(made, Made) else None
        seconds: List[Optional[float]] = []
        last = ended.begin
        for at in () if known is None else known.at:
            seconds.append(None if at is None else at - last)
            last = last if at is None else at
        self._log.append({
            "begin": ended.begin, "end": ended.end, "models": len(asked.digests),
            "digests": list(asked.digests), "why": asked.why, "seconds": seconds,
            "first policy": next((x for x in seconds if x is not None), None),
            "policies": sum(x is not None for x in made),
            "ended": f"{type(error).__name__}: {error}" if error is not None else
            None if known is None else known.how,
            "peak": None if known is None else known.peak}, durable=False)

    def _checked(self, digest: str, policy: Optional[bytes]) -> Solved:
        if policy is None:
            return Solved(None, NO_POLICY)
        try:
            self._cache.store(self._settings, digest, policy, self.solver.kind, "a solve")
        except DP.DeploymentRefused as error:
            return Solved(None, f"the policy was refused: {error.member}")
        return Solved(policy)


# ── 7. a unit (decisions 9 and 11) ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Job:
    """What a worker is told of a run. `starts` are documents by id; `looks` the scheduled looks up
    to the horizon; `evaluation` the indices of the evaluation episodes of each, None in the live
    pass, which makes none; `allow` opens the set."""
    set: str
    allow: Optional[str]
    domain: str
    true: Json
    starts: Mapping[str, Json]
    looks: Tuple[int, ...]
    budget: int
    evaluation: Optional[Mapping[int, range]]
    held_out: int
    settings: DP.SolverSettings
    final: bool
    protocol: str
    code: str
    work: Path
    answers: Mapping[str, Optional[str]] = field(default_factory=dict)   # of a replay, by unit

    def work_of(self, unit: int) -> Path:
        return self.work / f"{self.set}-{unit}"

    def stamp(self, unit: D.Unit) -> bytes:
        return DP.canonical({"set": self.set, "protocol": self.protocol, "code": self.code,
                             "mode": "live" if self.evaluation is None else "replay",
                             "answers": self.answers.get(str(unit.unit)), **unit.to_json()})

    def arms(self, unit: D.Unit) -> Tuple[str, ...]:
        return unit.arms if self.evaluation is not None else tuple(
            a for a in unit.arms if a in LIVE)


def running() -> Json:
    """What makes the evidence of a run (A.11, 7): the files of the code as they are now, and the
    versions."""
    return {"code": D.run_code(), "python": platform.python_version(), "numpy": numpy.__version__}


#: As it was when this process loaded it.
LOADED = running()


def code_sha256(implementation: Json) -> str:
    """The name of an implementation. The commit is not in it: one that changes documents alone gives
    the same."""
    return DP.sha256(DP.canonical({k: implementation[k] for k in ("code", "python", "numpy")}))


def running_code() -> str:
    """The name of the implementation that this process has loaded, whose files are still those."""
    require(running() == LOADED, "a file of the code changed after this process loaded it")
    return code_sha256(LOADED)


Ask = Callable[[Question], Json]


def _nobody(question: Question) -> Json:
    raise NotStored(f"unit {question.unit}, {question.arm} asks in a run without a live pass")


def locked(folder: Path) -> int:
    """The lock of a folder, which one process has at a time. It ends with the process, or when what
    is given back is closed."""
    folder.mkdir(parents=True, exist_ok=True)
    held = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        os.close(held)
        raise Refused(f"another process works in {folder.name}") from error
    return held


class WorkerFailed(RuntimeError):
    """A worker died, or raised."""


class NoPolicy(Refused):
    """The solver gave no policy for a model of the screen, which stops there."""


#: What stops a piece of work from outside and says nothing of the work itself (A.13, 2).
OUTSIDE = (MemoryError, OSError, EOFError, WorkerFailed, NotStored, CeilingReached, NoPolicy,
           SolverStopped, L.OutOfMemoryBudget)


class Checkpoint:
    """The directory of a piece of work, a unit or a start of the screen, which goes on in it after a
    cut (A.13, 1 and 2). It is stamped with what the work is of. One with another stamp, one with
    files and no stamp, and one whose work had stopped with an error are refused and stay as they are.
    One process at a time has it."""

    def __init__(self, folder: Path, stamp: bytes) -> None:
        self.folder, self._held = folder, locked(folder)
        self._log = S.Journal(folder / "openings.jsonl")
        self.openings: List[Dict[str, int]] = []
        with self.read("the work"):
            path = folder / "unit.json"
            if path.is_file():
                require(path.read_bytes() == stamp, f"the work directory {folder.name} is of another "
                                                    f"unit, another run, other answers or other code")
            else:
                left = {p.name for p in folder.iterdir()}
                require(left <= {".tmp-unit.json"}, f"the work directory {folder.name} is of no unit")
                write_durably(path, stamp)
            for line in self._log.read():
                require("stopped" not in line, f"the work in {folder.name} had stopped with an error, "
                                               f"and the directory stays as it is: {line}")
                self.openings.append({str(name): int(n) for name, n in line["opened"].items()})

    def opened(self, at: Mapping[str, int]) -> None:
        """Note how many episodes each part of the work has now. None can have fewer than before."""
        for before in self.openings[-1:]:
            require(all(at.get(name, 0) >= n for name, n in before.items()),
                    f"{self.folder.name} has fewer episodes than when it was opened before")
        self.openings.append(dict(at))
        self._log.append({"opened": dict(at)})

    @contextlib.contextmanager
    def read(self, what: str) -> Iterator[None]:
        """What is there is read, and nothing of it is changed. When the work cannot go on from it,
        it is refused."""
        try:
            yield
        except BaseException as error:
            self.close()
            if isinstance(error, (Refused, *OUTSIDE)) or not isinstance(error, Exception):
                raise
            raise Refused(f"{what} cannot go on from what is in {self.folder.name}, which stays as it "
                          f"is: {type(error).__name__}: {error}") from error

    @contextlib.contextmanager
    def noted(self) -> Iterator[None]:
        """An error of the work is written down here, and the work does not go on after it."""
        try:
            yield
        except OUTSIDE:
            raise
        except Exception as error:
            self._log.append({"stopped": f"{type(error).__name__}: {error}"})
            raise

    def close(self) -> None:
        if self._held >= 0:
            os.close(self._held)
            self._held = -1


def discard(folder: Path, stamp: bytes) -> None:
    """Remove the work directory of a piece of work whose result is on the disk, its stamp last, so
    that what is left of it says whose it is. One with another stamp stays."""
    path = folder / "unit.json"
    if not folder.is_dir() or (path.read_bytes() != stamp if path.is_file() else
                               any(folder.iterdir())):
        return
    with alone(folder):
        for inner in folder.iterdir():
            if inner.is_dir():
                shutil.rmtree(inner)
            elif inner != path:
                inner.unlink()
        shutil.rmtree(folder)


class Member:
    """One arm of a unit: its session, and what the harness keeps beside it. An episode is written
    down whole in `harness/` before the stores have it and before the session gets it, and a row of a
    request before its answer is read. A member that is opened on such files goes on from them."""

    def __init__(self, unit: "Working", name: str, ask: Ask, hold: Callable[[], None]) -> None:
        job, how, root = unit.job, ARMS[name], unit.folder / name
        self.unit, self.name, self._hold = unit, name, hold
        self.writer = Asking(unit.unit.unit, name, ask, S.Journal(root / "harness" / "requests.jsonl"))
        self.episodes = L.Kept(root / "harness" / "episodes.jsonl", durable=True)
        self._clock = S.Journal(root / "harness" / "clock.jsonl")
        self.ran: List[Tuple[int, str, str]] = []
        self.tally = L.Tally()
        self.deviations: List[int] = []
        self.evaluations: List[Json] = []
        self.wants: Optional[str] = None                  # the tables whose policy it waits for
        self.over = False
        self.spent = {"learning": 0.0, "evaluation": 0.0, "looks": 0.0}
        self.solves = self.evaluated = 0
        self._replay = S.ReplayStore(root / "replay")
        true = D.true_bytes(job.domain) if how.true else None
        self.session = N.Session(
            job.true if how.true else job.starts[unit.unit.start], how.arm,
            S.EvidenceStore(root / "learner"),
            DP.DeploymentStore(root / "deployments", unit.blobs), S.Journal(root / "unit.jsonl"),
            job.settings, final=job.final, true_document=true,
            first=None if true is None else DP.true_values(true),
            propose=None if how.asks is None else self._propose, stored_answers=True,
            horizon=0 if how.arm.rule is None else job.looks[-1])
        self._restore()

    def _of(self) -> str:
        """What the episodes of this member say that they are of."""
        return f"{self.unit.job.set}-{self.unit.unit.unit}/{self.name}"

    def _restore(self) -> None:
        """What the harness keeps, as it was when the work was cut. The session has read its own
        stores. An episode is in `harness/` first and in the evidence last, so one can be missing
        there; the session asks for it, and gets the one that ran."""
        view, states = self.session.evidence.view().episodes, self.session.evidence.states()
        n, told, there = len(view), self._replay.records(), self.episodes.there
        if not n <= len(told) <= len(there) <= n + 1:
            raise S.StoreError(f"{self.name}: {len(there)} episodes were kept, {len(told)} can be "
                               f"replayed and {n} are evidence")
        unit = self.unit.unit
        for i, ran in enumerate(there):
            e = ran.recorded
            if (e.unit, e.stream, e.start) != (self._of(), unit.stream, unit.start):
                raise S.StoreError(f"{self.name}: episode {i} is of another unit, {e.unit}")
            public, hidden, again = S.separate(ran.recorded)
            if ran.recorded.position != i or i < n and (public, hidden) != (view[i], states[i]) \
                    or i < len(told) and again != told[i]:
                raise S.StoreError(f"{self.name}: episode {i} is another one in another store")
        faults = {i: ran.fault for i, ran in enumerate(there) if ran.fault is not None}
        told_of = self.session.faults
        if not {i for i in faults if i < n} <= set(told_of) or any(
                faults.get(i) != kind for i, kind in told_of.items()):
            raise S.StoreError(f"{self.name}: the faults {told_of} are recorded, and the episodes "
                               f"have {faults}")
        rounds = self.session.unit.ledgers.rounds + (self.session.cut_round is not None)
        self.writer.restore(n, self.session.cut_round, rounds)
        looks = self.session.deployments.history() if there else ()
        for i, ran in enumerate(there):
            if i in (self.unit.job.evaluation or {}):     # a look that was over before the episode
                self._evaluate(i, N.deployed(looks[ran.recorded.model - 1], self.unit.blobs))
            if i < n:
                self._note(ran)
        self.episodes.past(n)
        for last in self._clock.read()[-1:]:
            self.spent, self.solves, self.evaluated = (
                last["spent"], last["solves"], last["evaluated"])
            if len(self.session.journal) < last["records"]:
                raise S.StoreError(f"{self.name}: the journal of the unit had {last['records']} "
                                   f"records and has {len(self.session.journal)}")

    def _propose(self, lineage: P.Lineage, evidence: Evidence, round_: int
                 ) -> Sequence[Optional[Sequence[P.Operation]]]:
        asks = ARMS[self.name].asks
        assert asks is not None
        self.writer.at = (len(self.session.evidence), round_)
        return asks(lineage, evidence, self.writer, self.unit.unit.unit)

    def advance(self) -> Optional[bytes]:
        """The tables file of the next policy it needs, or None when it is over."""
        if self.over:
            return None
        began, before = time.perf_counter(), sum(self.spent.values())
        wanted = L.advance(self.session, self._run, self._keep)
        if wanted is None:
            require(not any(f["look"] is None for f in self.session.failures),
                    f"unit {self.unit.unit.unit}, {self.name}: no first deployment")
            for end in self.unit.job.looks if ARMS[self.name].arm.rule is None else (
                    self.unit.job.looks[-1],):
                self._evaluate(end)
        self.spent["looks"] += (time.perf_counter() - began
                                - (sum(self.spent.values()) - before))
        if wanted is None:
            self.wants, self.over = None, True
            return None
        require(wanted.settings == self.unit.job.settings.dumps(), "other settings than the run's")
        self.wants, self.solves = DP.sha256(wanted.tables), self.solves + 1
        return wanted.tables

    def give(self, solved: Solved, kind: str) -> None:
        if solved.policy is None:
            self.session.failed(solved.reason)
        else:
            self.session.deploy(solved.policy, kind)

    def _run(self, wanted: N.EpisodeWanted, here: N.InForce) -> L.Ran:
        """A learning episode. When it is the first after a scheduled look, that look is over: the
        deployment in force is evaluated before it."""
        self._evaluate(wanted.position)
        self._hold()
        job, u = self.unit.job, self.unit.unit
        began = time.perf_counter()
        ran = self.episodes.run(
            SETUPS[job.domain], here, position=wanted.position, kind=wanted.kind,
            seed=D.learning_seed(job.set, u.unit, wanted.position, job.allow),
            unit=self._of(), stream=u.stream, start=u.start)
        self.spent["learning"] += time.perf_counter() - began
        return ran

    def _keep(self, ran: L.Ran) -> None:
        if len(self._replay) == ran.recorded.position:     # not when a cut came right after it
            self._replay.append(ran.replay())
        self._note(ran)
        self._clock.append({"spent": self.spent, "solves": self.solves,
                            "evaluated": self.evaluated, "records": len(self.session.journal)},
                           durable=False)

    def _note(self, ran: L.Ran) -> None:
        self.ran.append((ran.recorded.model, ran.tables_sha256, ran.policy_sha256))
        self.tally.add(ran)
        if V.deviates(ran.recorded):
            self.deviations.append(ran.recorded.position)

    def _evaluate(self, end: int, past: Optional[N.InForce] = None) -> None:
        """The evaluation of a scheduled look, of the deployment in force after it. `past`: the one
        that was, for a look whose evaluation was over before a cut."""
        indices = (self.unit.job.evaluation or {}).get(end)
        if indices is None or any(e["end"] == end for e in self.evaluations):
            return
        began, here, before = (time.perf_counter(), past or self.session.in_force(),
                               self.unit.evaluated)
        traces, tally = self.unit.traces(here, indices, past is not None)
        self.evaluations.append({
            "end": end, "sequence": here.sequence, "tables": here.tables_sha256,
            "policy": here.policy_sha256, "first": indices[0], "traces": traces, "tally": tally})
        self.spent["evaluation"] += time.perf_counter() - began
        self.evaluated += self.unit.evaluated - before

    def part(self) -> Json:
        """The raw rows of the arm. What is said of a look that failed is read from the journal on
        the disk, and it is what the session holds (A.10, 2)."""
        x = self.session
        view, states = x.evidence.view(), x.evidence.states()
        failed = [{k: v for k, v in r.items() if k != "n"}
                  for r in S.Journal(x.journal.path).read() if r["kind"] == "failed"]
        require(DP.canonical(failed) == DP.canonical(list(x.failures)),
                f"unit {self.unit.unit.unit}, {self.name}: the journal tells of other failed looks")
        whole = iter(S.learning_episodes(view, states))
        part = V.unit_part(
            self.unit.unit.unit, self.name, transactions=x.deployments.history(),
            failed=failed, episodes=self.ran, evaluations=self.evaluations,
            learned=V.sequences_of(self.unit.job.true, [
                None if s.initial is None else next(whole) for s in states]),
            policies=x.deployments.blobs.get,
            requests=self.writer.rows, tally=self.tally,
            deviations=None if ARMS[self.name].asks is None else self.deviations)
        self.unit.checks.part(part)
        return part

    def times(self) -> Json:
        """Seconds and counts. A look that failed has no record of its trigger. What a cut lost is not
        in the seconds; `opened at` has the episodes that the arm had at every opening of the unit,
        so that a unit without a cut has one, at 0."""
        return {"seconds": self.spent, "episodes": len(self.ran), "solves wanted": self.solves,
                "opened at": [at.get(self.name, 0) for at in self.unit.place.openings],
                "evaluated looks": len(self.evaluations), "evaluation episodes": self.evaluated,
                "looks": len(self.session.looks),
                "failed looks": len(self.session.failures),
                "triggered looks": sum(b["triggered"] for b in self.session.looks),
                "logical requests": len(self.writer.rows)}


class Working:
    """A unit under way: its arms side by side, in a work directory of its own, which is its
    checkpoint. One that a cut left goes on from what is written there: `L.Kept` has the episodes of
    its evaluations as well, and `part.json` what is kept of the unit once it is over. When what is
    there does not agree with itself, the unit is refused and nothing of it is changed (A.13)."""

    def __init__(self, job: Job, unit: D.Unit, ask: Ask, hold: Callable[[], None]) -> None:
        self.job, self.unit, self.folder = job, unit, job.work_of(unit.unit)
        self.place = Checkpoint(self.folder, job.stamp(unit))
        self.blobs = DP.BlobStore(self.folder / "blobs")
        self.checks = V.Checks(job.true, job.budget)
        self.rules = self.checks.rules
        self._traces: Dict[Tuple[str, str, Tuple[int, ...]], Tuple[List[str], Json]] = {}
        self.evaluated = 0                                # evaluation episodes that were run
        self.members: List[Member] = []
        self.part: Optional[Json] = None
        with self.place.read(f"unit {unit.unit}"):
            if (self.folder / "part.json").exists():
                self.part = read_canonical(self.folder / "part.json")
                require(self.part["unit"] == unit.unit, "its part is of another unit")
                return
            self.kept = L.Kept(self.folder / "evaluation.jsonl")
            self.members += [Member(self, name, ask, hold) for name in job.arms(unit)]
            self.place.opened({m.name: len(m.ran) for m in self.members})

    def close(self) -> None:
        self.place.close()

    def advance(self) -> Dict[str, bytes]:
        """Every arm in turn, until it waits for a policy: the wanted tables files."""
        with self.place.noted():
            found = [m.advance() for m in self.members]
        return {DP.sha256(tables): tables for tables in found if tables is not None}

    def give(self, solved: Mapping[str, Solved], kind: str) -> None:
        with self.place.noted():
            for m in self.members:
                if m.wants is not None:
                    m.give(solved[m.wants], kind)

    def traces(self, here: N.InForce, indices: range, past: bool = False) -> Tuple[List[str], Json]:
        """The letters and the tally of the greedy episodes of a deployment, cached under the key of decision 8:
        the deployment's digest with the sha256 of its policy file, and the seeds. What was
        attempted is read twice, from the record and from the typed results of the trace, and the
        two have to agree. `past`: every episode has to have run before."""
        job, u = self.job, self.unit.unit
        seeds = tuple(D.evaluation_seed(job.set, u, i, job.allow) for i in indices)
        key = (here.digest, here.policy_sha256, seeds)
        if key not in self._traces:
            made, tally = [], L.Tally()
            there = [self.kept.has(here, i, S.GREEDY, seed) for i, seed in zip(indices, seeds)]
            if past and not all(there):
                raise S.StoreError(f"{there.count(False)} episodes of the evaluation from "
                                   f"{indices[0]} are missing")
            for i, seed in zip(indices, seeds):
                ran = self.kept.run(SETUPS[job.domain], here, position=i, kind=S.GREEDY, seed=seed)
                tally.add(ran)
                attempts = V.attempts_of(self.rules, ran.recorded)
                if tuple((a.skill, a.refused, a.arrived) for a in attempts) != ran.witnessed:
                    raise L.HarnessError(f"unit {u}, evaluation episode {i}: the record and the "
                                         f"trace differ in what was attempted")
                made.append(V.encode(self.rules, attempts))
            said = tally.to_json()
            wrong = self.checks.evaluation({"tally": said, "traces": made, "first": indices[0]},
                                           len(indices))
            if wrong is not None:
                raise L.HarnessError(f"unit {u}, the evaluation from {indices[0]}: {wrong}")
            self.kept.settle()                            # before an episode is learned from
            self._traces[key] = made, said
            self.evaluated += there.count(False)
        return self._traces[key]

    def finish(self) -> Json:
        """What is kept of the unit. It is on the disk here before anybody is told of it, and the
        directory stays until the run has it."""
        if self.part is None:
            with self.place.noted():
                self.part = self._made()
                for kept in (self.kept, *(m.episodes for m in self.members)):
                    kept.over()
                write_durably(self.folder / "part.json", DP.canonical(self.part))
        self.close()
        return self.part

    def _made(self) -> Json:
        job, u = self.job, self.unit
        out: Json = {
            "unit": u.unit, "arms": None,
            "asked": sorted({r["request"] for m in self.members for r in m.writer.rows}),
            "held_out": None, "times": {m.name: m.times() for m in self.members}}
        if job.evaluation is not None:
            out["arms"] = [m.part() for m in self.members]
            if job.held_out and {"S1", "P"} <= set(u.arms):
                kept = L.Kept(self.folder / "held_out.jsonl")
                found = D.explore(SETUPS[job.domain], job.true, [
                    D.held_out_seed(job.set, u.unit, i, job.allow) for i in range(job.held_out)],
                    kept.run)
                kept.over()
                held, said, total = (V.records_of(job.true, found.episodes), found.ends.to_json(),
                                     found.ends.total())
                wrong = self.checks.tally(said, job.held_out) or self.checks.evidence(
                    held, said, total)
                if wrong is not None:
                    raise L.HarnessError(f"unit {u.unit}, held out: {wrong}")
                out["held_out"] = {"tally": said, "sum": total, "records": [
                    [V.record_json(r), n] for r, n in sorted(
                        held.items(), key=lambda x: json.dumps(V.record_json(x[0])))]}
        return out


# ── 8. teams and workers ────────────────────────────────────────────────────────────────────
#: The units a worker holds at a time: their wanted policies are solved together.
TEAM = 4
#: The address space of a worker, and of a command that starts no solver: 4,000,000 KiB (A.19, P5).
WORKER_MEMORY = 4_000_000 * 1024
#: What all other processes of a run may have resident when a solver starts beside working hands.
BESIDE_A_SOLVER = 4 * 1024 ** 3
LOOK_ROUND = 5.0                                          # seconds between two looks at the machine


class Team:
    """Units that go on together, in this process. `at` is told the unit whose turn it is."""

    def __init__(self, job: Job, units: Sequence[D.Unit], ask: Ask, *,
                 at: Callable[[int], object] = lambda unit: None,
                 hold: Callable[[], None] = lambda: None) -> None:
        self._job, self._todo, self._ask, self._at, self._hold = job, list(units), ask, at, hold
        self._units: List[Working] = []

    def advance(self) -> Tuple[Dict[str, bytes], List[Json]]:
        """The tables files whose policies the units wait for, and the units that are over."""
        for unit in self._todo:
            self._at(unit.unit)
            self._units.append(Working(self._job, unit, self._ask, self._hold))
        self._todo, wants, over = [], {}, []
        for x in list(self._units):
            self._at(x.unit.unit)
            found = x.advance()
            wants.update(found)
            if not found:
                over.append(x.finish())
                self._units.remove(x)
        return wants, over

    def give(self, solved: Mapping[str, Solved], kind: str) -> None:
        for x in self._units:
            x.give(solved, kind)

    def close(self) -> None:
        """Give the directories of the units back, wherever the work is."""
        for x in self._units:
            x.close()


def _serve(pipe: Connection, running: Any, job: Job) -> None:
    """A worker: teams, one after the other, until it is told to stop."""
    most = resource.getrlimit(resource.RLIMIT_AS)[1]
    limit = WORKER_MEMORY if most == resource.RLIM_INFINITY else min(WORKER_MEMORY, most)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    def ask(question: Question) -> Json:
        pipe.send(("ask", question))
        line: Json = pipe.recv()
        return line

    def hold() -> None:
        while not running.wait(LOOK_ROUND):               # a pause, or nobody is left to end it
            main = multiprocessing.parent_process()
            if main is None or not main.is_alive():
                raise WorkerFailed("the main process ended in a pause")
    try:
        require(running_code() == job.code, "this worker has loaded other code than the run")
        while (units := pipe.recv()) is not None:
            team = Team(job, units, ask, at=lambda u: pipe.send(("at", u)), hold=hold)
            while True:
                wants, over = team.advance()
                pipe.send(("advanced", (wants, over)))
                if not wants:
                    break
                team.give(*pipe.recv())
    except Exception:
        pipe.send(("raised", traceback.format_exc()))


class Hired:
    """A worker process, its pipe and the unit it is at."""

    def __init__(self, job: Job, running: Any) -> None:
        # A new interpreter: nothing of the main process, its threads or its files, is inherited.
        start = multiprocessing.get_context("spawn")
        self.pipe, theirs = start.Pipe()
        self.unit: Optional[int] = None
        self.process = start.Process(target=_serve, args=(theirs, running, job), daemon=True)
        self.process.start()
        theirs.close()

    def tell(self, said: Any) -> None:
        try:
            self.pipe.send(said)
        except OSError as error:
            raise self.died() from error

    def hear(self) -> Tuple[str, Any]:
        try:
            kind, said = self.pipe.recv()
        except (EOFError, OSError) as error:
            raise self.died() from error
        if kind == "raised":
            raise WorkerFailed(f"unit {self.unit}: {said}")
        return kind, said

    def died(self) -> WorkerFailed:
        self.process.join(5)
        return WorkerFailed(f"unit {self.unit}: its worker died (exit code "
                            f"{self.process.exitcode})")

    def stop(self, at_once: bool) -> None:
        """The process is over when this returns. One that does not hear that it is to end is ended."""
        try:
            if not at_once:
                self.tell(None)
        except WorkerFailed:
            at_once = True
            raise
        finally:
            if at_once:
                self.process.terminate()
            self.process.join()
            self.pipe.close()


class Crew:
    """The hands of a run: 1 to 3 workers, or this process when there are none."""

    def __init__(self, job: Job, ask: Ask, workers: int, watch: Callable[[], object]) -> None:
        require(0 <= workers <= L.WORKERS, f"{workers} workers: at most {L.WORKERS}")
        self._job, self._ask, self._watch = job, ask, watch
        self._running = multiprocessing.get_context("spawn").Event()
        self._running.set()
        self._teams: List[Optional[Team]] = [None] * max(workers, 1)
        self.busy: Set[int] = set()
        self.hired: List[Hired] = []
        try:
            for _ in range(workers):
                self.hired.append(Hired(job, self._running))
        except BaseException:
            self.close(True)
            raise

    def hold(self, held: bool) -> None:
        """In a pause no worker begins an episode."""
        (self._running.clear if held else self._running.set)()

    def idle(self) -> List[int]:
        return [i for i in range(len(self._teams)) if i not in self.busy]

    def begin(self, hand: int, units: Sequence[D.Unit]) -> None:
        self.busy.add(hand)
        if self.hired:
            self.hired[hand].unit = units[0].unit
            self.hired[hand].tell(tuple(units))
        else:
            self._teams[hand] = Team(self._job, units, self._ask, at=lambda u: self._watch())

    def advanced(self) -> Iterator[Tuple[int, Dict[str, bytes], List[Json]]]:
        """What every busy hand wants and has finished. Requests are answered one at a time as
        they come."""
        if not self.hired:
            for hand in sorted(self.busy):
                team = self._teams[hand]
                assert team is not None
                yield (hand, *team.advance())
            return
        heard: Dict[int, Tuple[Dict[str, bytes], List[Json]]] = {}
        while set(heard) != self.busy:
            for hand, wants, over in self.hear(self.busy - set(heard)):
                heard[hand] = wants, over
        for hand in sorted(heard):
            yield (hand, *heard[hand])

    def hear(self, hands: Iterable[int], *more: Connection
             ) -> List[Tuple[int, Dict[str, bytes], List[Json]]]:
        """Listen once to these hands, and to `more`, which only ends the waiting: those that wait now or
        are over, with what they want and have finished. Requests are answered on the way."""
        pipes = {self.hired[i].pipe: i for i in sorted(hands)}
        out: List[Tuple[int, Dict[str, bytes], List[Json]]] = []
        for pipe in wait([*pipes, *more], LOOK_ROUND):
            if pipe in more:
                continue
            hand = pipes[pipe]                            # type: ignore[index]
            worker = self.hired[hand]
            kind, said = worker.hear()
            if kind == "at":
                worker.unit = said
            elif kind == "ask":
                worker.tell(self._ask(said))
            else:
                out.append((hand, *said))
        self._watch()
        return out

    def give(self, hand: int, solved: Mapping[str, Solved], kind: str) -> None:
        if self.hired:
            self.hired[hand].tell((dict(solved), kind))
        else:
            team = self._teams[hand]
            assert team is not None
            team.give(solved, kind)

    def close(self, at_once: bool) -> None:
        """No worker is left when this returns, whichever of them had ended by itself."""
        failed: Optional[WorkerFailed] = None
        with L.unbroken():
            for worker in self.hired:
                try:
                    worker.stop(at_once or failed is not None)
                except WorkerFailed as error:
                    failed = error
            for team in self._teams:
                if team is not None:
                    team.close()
        if failed is not None:
            raise failed


class Solving:
    """The solver beside the workers: one process at a time, for which a thread waits. `over` can be
    read when it has ended. The thread touches nothing of the run; what the process gave is checked and
    stored by the main one."""

    def __init__(self, policies: Policies) -> None:
        self._policies = policies
        self.over, self._tell = multiprocessing.Pipe(duplex=False)
        self._thread: Optional[threading.Thread] = None
        self._found: Optional[Tuple[Asked, Ended]] = None

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def start(self, asked: Asked, tables: Mapping[str, bytes]) -> None:
        require(not self.busy, "a second solver beside the first")

        def work() -> None:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {L.HALT})     # which the solver would inherit
            self._found = asked, self._policies.solve(asked, tables)
            self._tell.send(None)
        with L.unbroken():
            self._thread = threading.Thread(target=work, daemon=True, name="solver")
            self._thread.start()

    def ended(self) -> Optional[Tuple[Asked, Ended]]:
        """What came of the process, once, when it has ended."""
        if self._thread is None or not self.over.poll():
            return None
        self.over.recv()
        self._thread.join()
        found, self._thread, self._found = self._found, None, None
        return found

    def close(self) -> None:
        """No solver and no thread is left when this returns."""
        with L.unbroken():
            if self._thread is not None:
                stop = self._policies.solver.stop
                stop.set()
                self._thread.join()
                stop.clear()
                self._thread = None
            self.over.close()
            self._tell.close()


def execute(crew: Crew, units: Sequence[D.Unit], policies: Policies, keep: Callable[[Json], None],
            team: int = TEAM, beside: bool = False) -> None:
    """Run units to their end. `keep` stores a finished unit. All hands go on until they wait; then
    every missing policy is solved in one process. Or, with `beside` and hired workers, the solver works
    while they do (A.19, "The order of work"). What a unit gives is the same in both orders: it is a
    function of the unit, of the stored answers, and of the policies, each a function of its model."""
    todo, done = [list(units[i:i + team]) for i in range(0, len(units), team)], False
    try:
        (_beside if beside and crew.hired else _in_turn)(crew, todo, policies, keep)
        done = True
    finally:
        crew.close(not done)


def _in_turn(crew: Crew, todo: List[List[D.Unit]], policies: Policies, keep: Callable[[Json], None]
             ) -> None:
    while todo or crew.busy:
        for hand in crew.idle()[:len(todo)]:
            crew.begin(hand, todo.pop(0))
        told = list(crew.advanced())
        for _, _, over in told:
            for part in over:
                keep(part)
        solved = policies.of({d: t for _, wants, _ in told for d, t in wants.items()}, True)
        for hand, wants, _ in told:
            if wants:
                crew.give(hand, {d: solved[d] for d in wants}, policies.solver.kind)
            else:
                crew.busy.remove(hand)


def _beside(crew: Crew, todo: List[List[D.Unit]], policies: Policies, keep: Callable[[Json], None]
            ) -> None:
    """The main process listens to the hands and to the solver at once. A hand whose policies are there
    or have an outcome goes on. When some are missing and no solver runs, one starts with all that are
    missing at that moment; beside a hand that works only when the rest of the run leaves it room, and
    otherwise when every hand waits. Policies and outcomes are on the disk before a hand is told."""
    rule, solving = Attempts(), Solving(policies)
    tables: Dict[str, bytes] = {}                         # of the models whose policies are missing
    told: Dict[int, Dict[str, Solved]] = {}               # of a hand that waits: what it gets,
    missing: Dict[int, Set[str]] = {}                     # and what is not there yet
    try:
        while todo or crew.busy:
            for hand in crew.idle()[:len(todo)]:
                crew.begin(hand, todo.pop(0))
            if missing and not solving.busy and (
                    set(missing) == crew.busy or L.memory_use().others <= BESIDE_A_SOLVER):
                asked = rule.next()
                assert asked is not None                  # what a hand waits for is asked for
                solving.start(asked, {d: tables[d] for d in asked.digests})
            for hand, wants, over in crew.hear(crew.busy, solving.over):
                for part in over:
                    keep(part)
                if not wants:
                    crew.busy.remove(hand)
                    continue
                told[hand] = policies.known(wants)
                missing[hand] = set(wants) - set(told[hand])
                tables.update({d: wants[d] for d in missing[hand]})
                rule.want(missing[hand])
            if (found := solving.ended()) is not None:
                for digest, solved in policies.over(rule, *found, True).items():
                    del tables[digest]
                    for hand in missing:
                        if digest in missing[hand]:
                            told[hand][digest] = solved
                            missing[hand].remove(digest)
            for hand in [h for h, left in missing.items() if not left]:
                del missing[hand]
                crew.give(hand, told.pop(hand), policies.solver.kind)
    finally:
        solving.close()


# ── 9. the open loop (15.4, 15.5) ───────────────────────────────────────────────────────────
def open_loop(arm: N.Arm, document: Json, episodes: Sequence[AttemptEpisode], looks: Sequence[int]
              ) -> Json:
    """The unit of a generated model under an arm, as its row has it."""
    return _open_loop_of(arm, document, episodes, looks)[0]


def _open_loop_of(arm: N.Arm, document: Json, episodes: Sequence[AttemptEpisode],
                  looks: Sequence[int]) -> Tuple[Json, Json, str]:
    """The row, and of the last look the document and the status: the rule of the arm on episodes nobody chose, at
    the points where `pomdp.session` takes a look of that arm, each published and none deployed.
    Equivalent hypotheses are recorded without the planning digest that a session adds. The
    evidence has to be whole: every episode up to the last look, each with its initial state. Beside
    every head stands the digest of the episodes that the rule was given at that look."""
    assert arm.rule is not None
    require(len(episodes) == looks[-1], f"{len(episodes)} episodes of an open-loop unit that has "
                                        f"{looks[-1]}")
    require(all(isinstance(e, AttemptEpisode) and isinstance(e.initial, frozenset)
                for e in episodes),
            "an episode of the open loop without its initial state")
    bench = H.Bench(DP.written_form(document))
    unit, heads, taken, rolled = H.Unit.opened(arm.shares), [], 0, False
    last, status = bench.origin.document(), ""
    for end in [n for n in N.GRID if n <= looks[-1]]:
        given = episodes[:end]
        history = A.History(bench.start, given)
        require(history.end == end, f"{history.end} episodes at the look after {end}")
        if end not in looks and not (arm.event_looks and (rolled or bench.score(
                bench.project(unit.log).text, history.segment(0)).contradictions)):
            continue
        t = arm.rule(bench, unit, history, taken)
        unit, taken = H.publish(bench, unit, t), taken + 1
        rolled = any(e.status == H.ROLLED_BACK for e in t.events)
        last, status = t.projection.document(), t.status
        heads.append([end, DP.sha256(DP.canonical(last)), D.evidence_digest(given)])
    return {"start": bench.origin.document(), "episodes": len(episodes), "heads": heads,
            "changes": [e.to_json() for e in unit.log]}, last, status


def open_loop_units(protocol: Json) -> List[Tuple[int, int]]:
    """The generated models and streams of a run: all of its set, in order; on development data
    the first ones."""
    name, count = protocol["set"], protocol["open_loop"]
    every = [(i, k) for i in D.GENERATED[name].models for k in range(D.GENERATED[name].streams)]
    require(count == len(every) or name == D.DEVELOPMENT and count < len(every),
            f"{count} open-loop units, {len(every)} are registered")
    return every[:count]


def open_loop_arms(benchmark: Json, name: str) -> List[str]:
    """The arms of the open loop on a set, as the manifest names them."""
    block = benchmark["final B"] if name == D.FINAL else benchmark["final B"]["validation"]
    arms = block.get("arms")
    if not isinstance(arms, list) or not arms:
        raise Refused(f"the manifest names no arm of the open loop on {name} data")
    require(len(set(arms)) == len(arms) and all(
        a in ARMS and ARMS[a].arm.rule is not None and ARMS[a].asks is None for a in arms),
        f"the arms {arms}: an open loop has arms that learn and ask nothing")
    return arms


def open_loop_rows(index: int, k: int, arms: Sequence[str], looks: Sequence[int],
                   allow: Optional[str]) -> Dict[str, Json]:
    """The row of every arm on the same episodes of a generated model and stream. A model that
    breaks a rule of the generator has the reason and none of the results, and leaves the
    denominator (15.6); any other exception stops the run."""
    try:
        model = D.generated_model(index, allow)
    except D.ModelRefused as refused:
        return {arm: {"refused": str(refused), "start": None, "seed": None, "values": None,
                      "episodes": 0, "heads": [], "changes": []} for arm in arms}
    episodes = D.generated_episodes(index, k, looks[-1], allow)
    of = {"refused": None, "seed": D.generated_seed(index, k, allow),
          "values": DP.sha256(DP.canonical(D.model_values(model)))}
    return {arm: {**of, **open_loop(ARMS[arm].arm, model.document, episodes, looks)}
            for arm in arms}


def open_loop_again(run: V.RawRun, allow: Optional[str], watch: Callable[[], object]) -> int:
    """Every row of the open loop made again by the code of the run, which refuses a difference
    (A.10, 15): an event that is missing from a file, under heads that hide it, is found here and not
    by the verifier. It is the same code run twice, and no second implementation of the rule."""
    p = run.protocol
    stored = {(r["model"], r["stream"], r["arm"]): r for r in run.open_loop}
    count = len(run.open_loop)
    for index, k in open_loop_units(p):
        watch()
        for arm, row in open_loop_rows(index, k, p["open_loop_arms"], p["looks"], allow).items():
            due = {**row, "model": f"G{index}", "stream": k, "arm": arm, "start": None if row[
                "start"] is None else DP.sha256(DP.canonical(row["start"]))}
            found = stored.pop((f"G{index}", k, arm), None)
            require(found is not None and DP.canonical(found) == DP.canonical(due),
                    f"G{index}, stream {k}, {arm}: made again, this unit of the open loop is another")
    require(not stored and count == p["open_loop"] * len(p["open_loop_arms"]),
            "units of the open loop that are not registered")
    return count


def open_loop_control(index: int) -> List[Json]:
    """The open loop of S1 with known errors (A.10, 15): the episodes of a development model, stream
    0, and as the start the model itself, then the model without each of its removable elements. For
    each start the records that contradict it, the changes that were adopted with the look of the
    first, the status of the last look, and whether the model after it has the meaning of the true
    one. A model that the generator refuses has no case."""
    try:
        model = D.generated_model(index)
    except D.ModelRefused:
        return []
    episodes, truth, out = D.generated_episodes(index, 0), V.Truth(model.document), []
    cases = [("none", "none", model.document),
             *((r.id, r.rule, r.document) for r in D.removals(model.document)[0])]
    for removed, rule, document in cases:
        row, last, status = _open_loop_of(ARMS["S1"].arm, document, episodes, N.SCHEDULED)
        bench = H.Bench(DP.written_form(document))
        against = bench.score(bench.origin.text, A.History(bench.start, episodes).segment(0))
        adopted = [e["look"] for e in row["changes"] if e["kind"] == H.CHANGE]
        out.append({"model": f"G{index}", "removed": removed, "rule": rule,
                    "contradictions of the start": against.contradictions,
                    "changes adopted": len(adopted),
                    "first change at": row["heads"][adopted[0]][0] if adopted else None,
                    "status of the last look": status,
                    "has the meaning of the model at the end": truth.family(last).family})
    return out


def control_table(cases: Sequence[Json]) -> Json:
    """By the rule of the removal: the cases, those that the evidence contradicts, those with a
    change, those that the rule reports as refuted without a repair and leaves as they are, and those
    that end with the meaning of the model."""
    out: Json = {}
    for c in cases:
        x = out.setdefault(c["rule"], {"cases": 0, "contradicted by the evidence": 0,
                                       "with a change": 0, "refuted, no change": 0,
                                       "with the meaning of the model": 0})
        for key, add in (("cases", True), (
                "contradicted by the evidence", c["contradictions of the start"] > 0), (
                "with a change", c["changes adopted"] > 0), (
                "refuted, no change", not c["changes adopted"]
                and c["status of the last look"] == H.UNRESOLVED), (
                "with the meaning of the model", c["has the meaning of the model at the end"])):
            x[key] += add
    return out


# ── 10. the folder of a run ─────────────────────────────────────────────────────────────────
def start_documents(protocol: Json) -> Tuple[str, Json, Dict[str, Json]]:
    """The domain of a run, its true document and its starts, by the digests the protocol names."""
    for domain in (D.WEDGE, D.JAM):
        true = D.true_start(domain)
        if true.sha256 == protocol["true"]:
            known = {s.id: s for s in (D.jam_starts() if domain == D.JAM else D.starts())}
            named = {name: known[name] for name in protocol["starts"] if name in known}
            require(all(name in named and named[name].sha256 == x["document"]
                        for name, x in protocol["starts"].items()),
                    "a start of the protocol is not one of the benchmark")
            return domain, true.document, {name: s.document for name, s in named.items()}
    raise Refused("the true document of the protocol is of no domain")


@contextlib.contextmanager
def alone(folder: Path) -> Iterator[None]:
    """One process at a time works in a folder. Two live passes would each count to the ceiling,
    and two runs would each take the other's work for what an interrupted one left."""
    held = locked(folder)
    try:
        yield
    finally:
        os.close(held)


#: The two orders of the work (A.19).
PRESENT, BESIDE = "present", "beside"
IN_TURN = "in the live pass the solver and the workers take turns, and no request is open beside a solver"


class Run:
    """The folder of a run and what is finished in it.

        raw/      what `tests.t15_integrity` checks: the protocol and the implementation, with its
                  source, sealed before the first episode, and at the end the raw files, the
                  deployments and the times
        parts/    a file for each finished unit; `open/` one for each open-loop unit
        blobs/, cache/   the policies of the run; `work/` the units under way

    A part says which protocol, settings, code and answers it was computed from; one of others is
    refused and nothing of it is changed. The way on is then the code of the commit that
    `raw/implementation.json` names, or the owner. In the live pass (`live`) nothing is evaluated and a part says only that its unit is
    over."""

    def __init__(self, folder: Path, protocol: Json, solver: Solver, *,
                 allow: Optional[str] = None, answers: Optional[Answers] = None,
                 live: bool = False, approved: Optional[Path] = None) -> None:
        self.folder, self.protocol, self.solver, self.live = folder, protocol, solver, live
        self.answers, self.allow = answers, allow
        self.sha256 = DP.sha256(DP.canonical(protocol) + b"\n")
        self.raw, name, self.code = folder / "raw", protocol["set"], running_code()
        D.check_open(name, allow)
        require(name == D.DEVELOPMENT or solver.kind == DP.JULIA_BOUND,
                f"a run on {name} data takes the policies of the pinned solver alone")
        if name != D.DEVELOPMENT:
            check_approved(approved or APPROVED, name, protocol["benchmark"])
        require(protocol["settings"] == solver.settings.digest(),
                "the protocol names other solver settings")
        domain, true, starts = start_documents(protocol)
        looks = tuple(protocol["looks"])
        require(looks == tuple(n for n in N.SCHEDULED if n <= looks[-1]), f"the looks {looks}")
        self.units = tuple(D.Unit(u["unit"], u["start"], u["stream"], tuple(u["arms"]))
                           for u in protocol["units"])
        self.job = Job(
            name, allow, domain, true, starts, looks, protocol["budget"],
            None if live else evaluated(looks, protocol["evaluation"]), protocol["held_out"],
            solver.settings, name != D.DEVELOPMENT, self.sha256, self.code, folder / "work")
        self.policies = Policies(solver, folder, registered_reference(solver, domain))
        self.waited, self._mine = 0.0, False
        self._arranged: Json = {"order": None, "workers": None, "team": None}

    @contextlib.contextmanager
    def alone(self) -> Iterator[None]:
        """The folder of the run in the hands of this object alone. What is decided from the state of
        the folder and what is written for it are under one lock (A.13, 9); inside it this is no
        second one."""
        if self._mine:
            yield
            return
        with alone(self.folder):
            self._mine = True
            try:
                self.policies.read()
                yield
            finally:
                self._mine = False

    def begin(self) -> None:
        """Write and seal the protocol and the implementation, or find the same ones."""
        require(not self._sealed("deployments"), "the run is finished")
        self.check_code()
        self.raw.mkdir(parents=True, exist_ok=True)
        path, data = self.raw / "protocol.json", DP.canonical(self.protocol) + b"\n"
        require(not path.exists() or path.read_bytes() == data,
                "the folder is of a run with another protocol")
        stated = self.raw / I.IMPLEMENTATION
        if stated.exists():
            same_code(self.raw, self.code)
        if self._sealed("protocol"):
            I.check_seals(self.raw, ("protocol",))
            return
        source = source_of(D.RUN_CODE, self.protocol["set"] != D.DEVELOPMENT)
        packed = DP.canonical(source) + b"\n"
        write_durably(self.raw / f"{I.SOURCE}.gz", gzip.compress(packed, mtime=0))
        write_durably(stated, DP.canonical({
            "format": I.IMPLEMENTATION_FORMAT, "commit": source["commit"], "tree": source["tree"],
            "source": DP.sha256(packed), **LOADED}) + b"\n")
        write_durably(path, data)
        I.seal(self.raw, "protocol")

    def check_code(self) -> None:
        """Before anything is computed or used again: the code is the one that this run began with."""
        require(running_code() == self.code, "the code is not the one that this run was opened with")

    def _sealed(self, kind: str) -> bool:
        return (self.raw / I.manifest_name(kind)).exists()

    # parts
    def _bound(self, unit: D.Unit) -> Json:
        asks = self.answers is not None and set(unit.arms) & set(LIVE)
        return {"protocol": self.sha256, "settings": self.solver.settings.digest(),
                "live": self.live, "code": self.code,
                "answers": self.answers.digest(unit.unit) if self.answers and asks else None}

    def _stored(self, path: Path, bound: Json) -> Optional[Json]:
        if not path.is_file():
            return None
        part: Json = read_canonical(path)
        of = part.get("of") or {}
        require(of.get("code") == bound["code"], f"{path.name} was computed by other code")
        require(of == bound, f"{path.name} was computed from other files")
        return part

    def part(self, unit: D.Unit) -> Optional[Json]:
        """The part of a finished unit."""
        found = self._stored(self.folder / "parts" / f"unit_{unit.unit}.json", self._bound(unit))
        require(found is None or found["unit"] == unit.unit
                and (self.live or [a["arm"] for a in found["arms"]] == list(unit.arms)),
                f"the part of unit {unit.unit} is of another unit")
        return found

    def keep(self, part: Json) -> None:
        """Store a finished unit. It has to have asked for every answer that is stored for it. When
        its part is on the disk, and not before, its work directory goes."""
        self.check_code()
        unit = next(u for u in self.units if u.unit == part["unit"])
        stored = set(self.answers.of(unit.unit)) if self.answers is not None else set()
        require(stored == set(part["asked"]), f"unit {unit.unit} did not ask for what is stored "
                                              f"for it")
        write_durably(self.folder / "times" / f"unit_{unit.unit}.json",
                      DP.canonical(part["times"]))
        write_durably(self.folder / "parts" / f"unit_{unit.unit}.json", DP.canonical({
            "of": self._bound(unit), "unit": unit.unit, "arms": part["arms"],
            "held_out": part["held_out"]}))
        discard(self.job.work_of(unit.unit), self.job.stamp(unit))

    def unfinished(self, units: Optional[Sequence[D.Unit]] = None) -> List[D.Unit]:
        return [u for u in (self.units if units is None else units)
                if self.job.arms(u) and self.part(u) is None]

    def run(self, ask: Ask = _nobody, units: Optional[Sequence[D.Unit]] = None, *,
            workers: int = 0, team: int = TEAM, watch: Callable[[], object] = lambda: None,
            hired: Callable[[Crew], None] = lambda crew: None, beside: bool = False) -> None:
        """Run the units that are not finished. `beside`: see `execute`."""
        require(not (self.live and beside), IN_TURN)
        with self.alone():
            self._run(ask, units, workers, team, watch, hired, beside)

    def _run(self, ask: Ask, units: Optional[Sequence[D.Unit]], workers: int, team: int,
             watch: Callable[[], object], hired: Callable[[Crew], None], beside: bool) -> None:
        self.check_code()
        self._arranged = {"order": BESIDE if beside and workers else PRESENT, "workers": workers,
                          "team": team}
        if self.answers is not None and not self.live:
            self.job = replace(self.job, answers=self.answers.digests())
        left = {u.unit for u in self.unfinished()}        # which reads every part that is there
        for u in self.units:
            if self.job.arms(u) and u.unit not in left:   # what a cut right after its part left
                discard(self.job.work_of(u.unit), self.job.stamp(u))
        todo = [u for u in (self.units if units is None else units) if u.unit in left]
        self.preflight(todo)

        def timed(question: Question) -> Json:
            began = time.perf_counter()
            try:
                return ask(question)
            finally:
                self.waited += time.perf_counter() - began
        crew = Crew(self.job, timed, workers if todo else 0, watch)
        try:
            hired(crew)
            share = -(-len(todo) // max(workers, 1))      # no hand is left without a team
            execute(crew, todo, self.policies, self.keep, max(1, min(team, share)), beside)
        except BaseException:
            crew.close(True)
            raise

    def preflight(self, units: Sequence[D.Unit]) -> None:
        """Solve the first deployment of every arm before an episode is made or a request is sent.
        A model without a policy stops a run here, where nothing is spent and nothing is known."""
        wants: Dict[str, bytes] = {}
        for start, true in sorted({(u.start, ARMS[a].true) for u in units
                                   for a in self.job.arms(u)}):
            document = self.job.true if true else self.job.starts[start]
            values = DP.true_values(D.true_bytes(self.job.domain)) if true else (
                DP.prior_values(document))
            tables = DP.solver_input(DP.deployment_tables(document, values))
            wants[DP.sha256(tables)] = tables
            require(not true or not self.policies.reference
                    or DP.sha256(tables) in self.policies.reference,
                    "the reference policy is of another model than the arm T deploys")
        missing = sorted(d for d, x in self.policies.of(wants).items() if x.policy is None)
        require(not missing, f"no first deployment: {len(missing)} models have no policy")

    # the open loop
    def _open_path(self, index: int, k: int) -> Path:
        return self.folder / "open" / f"G{index}-{k}.json"

    def run_open_loop(self, watch: Callable[[], object] = lambda: None
                      ) -> List[Tuple[int, int, Dict[str, Json]]]:
        """The rows of the open loop by arm, the missing ones computed and stored after every one
        that is there was found to be of this run and this code."""
        out, bound = [], {"protocol": self.sha256, "code": self.code}
        self.check_code()
        units = open_loop_units(self.protocol)
        stored = [self._stored(self._open_path(index, k), bound) for index, k in units]
        for (index, k), found in zip(units, stored):
            path = self._open_path(index, k)
            if found is None:
                watch()
                found = {"of": bound, "arms": open_loop_rows(
                    index, k, self.protocol["open_loop_arms"], self.job.looks, self.allow)}
                self.check_code()
                write_durably(path, DP.canonical(found))
            out.append((index, k, found["arms"]))
        return out

    # the end
    def assemble(self, rows: Sequence[Tuple[int, int, Dict[str, Json]]]) -> None:
        """Write the raw files from the parts, in the order of the protocol, and seal them. The
        policies stay in `blobs/`, each under its sha256. Files that are sealed are not written
        again: of a run that was cut between its two last seals the missing one is made.

        Memory holds one part (A.19): each is read once to know that it is there and of this run,
        before any file is written, and once more for its rows. The files are made in a folder of
        their own and are put into `raw/` when all of them are whole."""
        self.check_code()
        same_code(self.raw, self.code)
        require(not self._sealed("deployments"), "the run is finished")
        if self._sealed("raw"):
            I.check_seals(self.raw, ("protocol", "raw"))
            I.seal(self.raw, "deployments")
            return

        def finished(unit: D.Unit) -> Json:
            part = self.part(unit)
            if part is None:
                raise Refused("a unit is not finished")
            return part
        for u in self.units:
            finished(u)
        with tempfile.TemporaryDirectory(dir=self.folder, prefix="raw-") as place, \
                contextlib.closing(V.RawWriter(
                    self.protocol, [self.job.true, *self.job.starts.values()], Path(place),
                    packed=True)) as writer:
            for u in self.units:
                writer.whole_unit(finished(u))
            for index, k, found in rows:
                for name in self.protocol["open_loop_arms"]:
                    writer.open_loop(f"G{index}", k, name, found[name])
            writer.finish()
            for path in sorted(Path(place).iterdir()):
                if path.name != "protocol.json":          # sealed before the first episode
                    write_durably(self.raw / path.name, path.read_bytes())
        write_durably(self.raw / "times_raw.json", DP.canonical(self.times()))
        for kind in ("raw", "deployments"):
            I.seal(self.raw, kind)

    def times(self) -> Json:
        """What depends on the machine: the seconds of every phase of work and their counts. Those
        of the solver and of the waiting are of the process that ended the run. The file is
        published, so it has neither the name of the machine nor a path outside of the repository,
        which can name a person."""
        found = self.folder / "times"
        x = self.policies
        inside = self.folder.resolve().is_relative_to(D.ROOT)
        return {
            "machine": platform.platform(), "processors": os.cpu_count(),
            "folder": str(self.folder.resolve().relative_to(D.ROOT)) if inside
            else self.folder.name,
            "python": platform.python_version(), "ended": time.time(), **self._arranged,
            "solver": {"seconds": x.seconds, "solves": x.solves, "batches": x.batches,
                       "reused": x.reused}, "waiting seconds": self.waited,
            "units": {str(u.unit): read_canonical(found / f"unit_{u.unit}.json")
                      for u in self.units if (found / f"unit_{u.unit}.json").is_file()}}


def same_code(raw: Path, code: str) -> None:
    """The raw files of a run are of this implementation."""
    stated = read_line(raw / I.IMPLEMENTATION)
    if code_sha256(stated) != code:
        now = running()
        other = sorted({k for k in {*stated["code"], *now["code"]}
                        if stated["code"].get(k) != now["code"].get(k)} | {
            k for k in ("python", "numpy") if stated[k] != now[k]})
        raise Refused(f"the run was made by other code, in {', '.join(other)}: go on with the code "
                      f"of the commit {stated['commit']}, or ask the owner")


def evaluated(looks: Sequence[int], sizes: Mapping[str, int]) -> Dict[int, range]:
    """The indices of the evaluation episodes of a look: from 100 k at the k-th scheduled one, from
    1,000 at the horizon."""
    first = {end: D.EVALUATED[N.HORIZON][0] if end == looks[-1] else D.EVALUATED[end][0]
             for end in looks}
    require(sorted(map(int, sizes)) == sorted(looks), "the evaluated looks are the scheduled ones")
    return {end: range(first[end], first[end] + sizes[str(end)]) for end in looks}


# ── 11. the live pass and its replay (16.3 to 16.5) ─────────────────────────────────────────
def asked_with(versions: Mapping[str, str]) -> Json:
    """What every request of a live run has in common."""
    of_t14 = t14_runs.asked_with()
    return {**{k: of_t14[k] for k in ("model", "options", "prompt")},
            "prompt_sha256": of_t14["prompt sha256"],
            "attempts of a cycle": CYCLE, "pauses": PAUSES, "seconds of a pause": PAUSE,
            "versions": dict(versions)}


class Closed:
    """In the place of the account when a pass that ended is read, where nothing is spent any more
    and which another machine can do too: the committed ledger itself."""

    def __init__(self, authorization: Json, ledger: Path) -> None:
        self.authorization, self._ledger = authorization, S.Journal(ledger)

    def events(self) -> Tuple[Any, ...]:
        return self._ledger.read()

    def append(self, line: Json) -> NoReturn:
        raise Refused("a pass that ended has no further event")


class Live:
    """The folder of a live run: `header.json`, `ledger.jsonl` and `answers/`, and nothing else."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.header = folder, folder / "header.json"

    def open(self, protocol: str, code: str, asked: Json, requests: int,
             account: Optional[Account] = None) -> Tuple[Ledger, Answers]:
        """The files of a new run, or of this one. A run with another protocol, code, model, prompt,
        ceiling or authorization is another run."""
        require(0 < requests <= MOST_REQUESTS, f"{requests} requests: at most {MOST_REQUESTS}")
        data = DP.canonical({
            "protocol": protocol, "code": code, "asked with": asked,
            "authorization": None if account is None else account.authorization, "ceilings": {
                "logical requests": requests, "provider attempts": attempts_for(requests),
                "pauses": PAUSES}})
        if not self.header.exists():
            there = {p.name for p in self.folder.iterdir()} if self.folder.is_dir() else set()
            require(there <= {f".tmp-{self.header.name}"}, "a live run without its header")
            write_durably(self.header, data)
        require(self.header.read_bytes() == data, "the header is of another live run")
        return self._files(requests, account)

    def _files(self, requests: int, account: Optional[Spent]) -> Tuple[Ledger, Answers]:
        model = read_canonical(self.header)["asked with"]["model"]
        return (Ledger(self.folder / "ledger.jsonl", requests,
                       DP.sha256(self.header.read_bytes()), account),
                Answers(self.folder / "answers", model))

    def read(self, protocol: str, code: str, closed: bool) -> Tuple[Ledger, Answers]:
        """The files of a pass that ended, for its replay: an outcome of a live unit is not made
        while a request can still be sent, nor from a pass that was stopped. `closed`: of a set that
        is not development data; its files are committed before anything reads them (16.5)."""
        require(self.header.is_file(), "no live run: the header is missing")
        if closed:
            committed(p for p in sorted(self.folder.rglob("*")) if p.is_file())
        header = read_canonical(self.header)
        require(header["protocol"] == protocol, "the live run has another protocol")
        require(header["code"] == code, "the live run was made by other code")
        ledger, answers = self._files(
            header["ceilings"]["logical requests"], None if header["authorization"] is None
            else Closed(header["authorization"], self.folder / "ledger.jsonl"))
        ledger.check_going()
        require(ledger.ended is not None, "the live pass has not ended")
        agree(ledger, answers)
        answers.sent = ledger.sent
        return ledger, answers


def offline_work(run: Run) -> Meanwhile:
    """Work for a pause: the units of a run whose arms ask nothing, one after the other while there
    is time. No live answer is given to it."""
    def work(left: Callable[[], float]) -> None:
        for unit in run.units:
            if left() <= 0:
                return
            if not set(unit.arms) & set(LIVE):
                run.run(units=[unit])
    return work


def collect(run: Run, live: Live, binding: Binding, versions: Mapping[str, str], *,
            requests: int = MOST_REQUESTS, authorization: Optional[Json] = None,
            meanwhile: Optional[Meanwhile] = None, clock: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], None] = time.sleep, **how: Any) -> Json:
    """The live pass: the arms that ask, their learning episodes, no evaluation episode. It leaves
    the answers and the ledger in `live`, and gives the counts and nothing of an answer. A
    registered set needs its `authorization` (`permit_live`): it gives the ceilings, the one folder
    and the one account. It keeps the order of work in which no solver runs beside a request."""
    require(run.live and any(set(u.arms) & set(LIVE) for u in run.units), "no arm of the run asks")
    require(not how.get("beside"), IN_TURN)
    name = run.protocol["set"]
    if authorization is None:
        require(name == D.DEVELOPMENT, f"a live pass on {name} data needs its authorization")
        with alone(live.folder):
            return _collect_alone(run, live, binding, versions, requests, None, meanwhile, clock,
                                  sleep, how)
    require((authorization["set"], authorization["protocol"]) == (name, run.sha256),
            "the authorization is of another run")
    require(live.folder.resolve() == (D.ROOT / authorization["folder"]).resolve(),
            f"{live.folder.name} is not the live folder of the authorization")
    place = ACCOUNTS / f"live-{name}"
    with alone(place), alone(live.folder):
        return _collect_alone(run, live, binding, versions, authorization["logical requests"],
                              Account(place, authorization), meanwhile, clock, sleep, how)


def _collect_alone(run: Run, live: Live, binding: Binding, versions: Mapping[str, str],
                   requests: int, account: Optional[Account], meanwhile: Optional[Meanwhile],
                   clock: Callable[[], float], sleep: Callable[[float], None],
                   how: Mapping[str, Any]) -> Json:
    ledger, answers = live.open(run.sha256, run.code, asked_with(versions), requests, account)
    crews: List[Crew] = []

    def hold(held: bool) -> None:
        for crew in crews:
            crew.hold(held)
    sender = Sender(binding, ledger, answers, meanwhile=meanwhile, clock=clock, sleep=sleep,
                    hold=hold)
    run.answers = answers
    run.run(sender.ask, hired=crews.append, **how)
    agree(ledger, answers)
    if ledger.ended is None:
        require(not run.unfinished(), "a unit of the live pass is not finished")
        ledger.write("ended", answers=answers.digests())
    return {**ledger.counts(), "requests without an answer": sum(
        a["answer"] is None for u in answers.units() for a in answers.of(u).values()),
        "seconds paused": sender.waited, "outages": ledger.outages()}


def replay(run: Run, live: Optional[Live] = None, **how: Any) -> None:
    """Every arm of every unit from the stored answers, the open loop, and the raw files, sealed.
    Nothing is sent. `how`: of `Run.run`, the workers, the units for each and the order of the work
    among them; the raw files do not depend on it."""
    require(not run.live, "the live pass is not a replay")
    if live is not None:
        run.answers = live.read(run.sha256, run.code, run.protocol["set"] != D.DEVELOPMENT)[1]
    require(run.answers is not None or not any(set(u.arms) & set(LIVE) for u in run.units),
            "an arm of this run asks, and there is no live run")
    with run.alone():
        run.begin()
        run.run(_nobody if run.answers is None else run.answers.stored, **how)
        run.assemble(run.run_open_loop(how.get("watch", lambda: None)))


#: The manifests of the raw files of a run by their names. With their seals they say what each file is.
Chain = Mapping[str, bytes]


def raw_chain(folder: Path) -> Chain:
    return {name: (folder / name).read_bytes() for name in map(I.manifest_name, I.RAW_KINDS)}


def stated_by(chain: Chain) -> Dict[str, str]:
    """The sha256 of every file that these manifests name, by its name as stored."""
    return {name: digest for data in chain.values()
            for name, digest in json.loads(data)["files"].items()}


def to_evaluate(folder: Path, checked: Optional[Chain] = None) -> Chain:
    """Refuse raw files whose evaluation is not to be made: nothing is computed or written here. The
    whole chain of the seals of the raw files holds, no result is published beside them, and the code
    is the one that made them. `checked`: what this gave before, which the files still have to be;
    another run whose own seals hold is none of it (A.12, 4)."""
    require((folder / I.manifest_name("deployments")).is_file(), "the raw files are not sealed")
    require(not (folder / I.manifest_name("metrics")).exists(),
            "the run is evaluated, and a published result is not replaced")
    I.check_raw(folder)
    same_code(folder, running_code())
    chain = raw_chain(folder)
    other = sorted(name for name in chain if checked is not None and chain[name] != checked[name])
    require(not other, f"the raw files are not the ones that were checked: another "
                       f"{', '.join(other)}")
    return chain


#: The folders in which the runs on the registered sets are committed.
REFERENCE = {D.VALIDATION: D.VALIDATION_RUN, D.FINAL: D.PROTOCOL.parent / "final"}


def committed_first(folder: Path, name: str, again: bool, live: Optional[Live]) -> None:
    """S9d before S9e: the raw files of a registered set are, byte for byte, the ones committed for
    it, and the answers of its live pass are committed and the pass is over. An original evaluation
    finds no result there. A regeneration (`again`) finds the committed ones; its own files are in a
    folder of their own and need no commit."""
    place = REFERENCE[name]
    raw = [I.manifest_name(kind) for kind in I.RAW_KINDS] + [
        I.stored(place, n).name for n in I.RAW]
    require(all((place / n).is_file() for n in raw), f"the raw files of the run on {name} data are "
                                                     f"not in {place.name}/")
    committed(place / n for n in raw)
    for n in raw:
        require((folder / n).is_file() and (folder / n).read_bytes() == (place / n).read_bytes(),
                f"{n} is not the one that is committed")
    results = [I.manifest_name("metrics"), *(I.stored(place, n).name
                                             for n in I.MANIFESTS["metrics"])]
    there = [n for n in results if (place / n).exists()]
    if again:
        require(there == results, "a regeneration needs the committed results of the run")
        committed(place / n for n in results)
    else:
        require(not there, f"the run on {name} data is published: what is made after that is a "
                           f"regeneration, and is asked for as one")
    if live is not None:
        live.read(DP.sha256((folder / "protocol.json").read_bytes()), running_code(), closed=True)


#: What stands beside the folder of a candidate, under its name with this ending, and says whose it is.
OWNER, OWNER_FORMAT = ".owner.json", "maaos-t15-candidate/1"


def owner_of(stage: Path) -> Path:
    return stage.with_name(stage.name + OWNER)


def owned(name: str, folder: Path, checked: Chain) -> bytes:
    """The record of a candidate with this name: it is of the raw files of this folder that have these
    manifests (A.13, 8)."""
    return DP.canonical({"format": OWNER_FORMAT, "candidate": name, "folder": folder.name,
                         "raw": {n: DP.sha256(data) for n, data in checked.items()}}) + b"\n"


def candidate(folder: Path, checked: Chain) -> Path:
    """A new folder for the candidate of an evaluation, with its record. A cut between the two leaves
    an empty folder, which nobody can tell from another one and which stays."""
    stage = Path(tempfile.mkdtemp(dir=folder.parent, prefix=f"evaluation-{folder.name}-"))
    try:
        write_durably(owner_of(stage), owned(stage.name, folder, checked))
    except BaseException:
        stage.rmdir()
        raise
    return stage


def _plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _from(stage: Path, path: Path) -> bool:
    """Whether a file beside the raw files is one that the publication of this candidate had put
    there: it has the bytes of the candidate's file, or their beginning while it was being written."""
    name = path.name.removeprefix(".tmp-")
    if not _plain(path) or not _plain(stage / name):
        return False
    here, whole = path.read_bytes(), (stage / name).read_bytes()
    return whole.startswith(here) if name != path.name else whole == here


def failed_of(folder: Path) -> Path:
    """Where the evaluations of these raw files are kept that did not end."""
    place = folder.parent / "failed"
    require(not os.path.lexists(place) or place.is_dir() and not place.is_symlink(),
            f"{place.name} beside the raw files is no folder")
    return place


def set_aside(folder: Path, stage: Path, reason: str, sealed: bool = False) -> Path:
    """Keep the candidate of an evaluation that did not end, with the reason, in `failed/`, and take
    back what it had put beside the raw files, which it has itself, byte for byte. `sealed`: it had
    put its manifest there too, which goes first. Beside the manifest of somebody else nothing is
    taken."""
    manifest = folder / I.manifest_name("metrics")
    if sealed and _from(stage, manifest):
        manifest.unlink()
    if not manifest.exists():
        for path in I.cut_off(folder):
            if _from(stage, path):
                path.unlink()
    for n in itertools.count(1):
        place = failed_of(folder)                         # each time: a link that leads nowhere is
        try:                                              # "there" for every number
            (place / f"evaluation_{n}").mkdir(parents=True)        # its own: another run has the next
            break
        except FileExistsError:
            continue
    stage.rename(place / f"evaluation_{n}")
    kept = place / f"evaluation_{n}"
    said, n = kept / "reason.txt", 1
    while os.path.lexists(said):                          # one that somebody wrote stays
        n += 1
        said = kept / f"reason_{n}.txt"
    write_durably(said, reason.encode() + b"\n")
    owner_of(stage).unlink(missing_ok=True)
    return kept


def recover(folder: Path, checked: Chain) -> None:
    """Put away what an evaluation of these raw files left when it was cut off: its candidate, whose
    record says that it is of them, and the results beside the raw files that this candidate has. A
    folder without such a record is not touched, whatever its name. Results that no such candidate
    has are somebody's: then nothing is moved and nothing is evaluated (A.13, 8)."""
    mine = []
    for record in sorted(folder.parent.iterdir()):
        stage = record.with_name(record.name.removesuffix(OWNER))
        if record.name.endswith(OWNER) and _plain(record) and record.read_bytes() == owned(
                stage.name, folder, checked):
            mine.append(stage)
    there = [stage for stage in mine if stage.is_dir() and not stage.is_symlink()]
    unknown = [p.name for p in I.cut_off(folder) if not any(_from(stage, p) for stage in there)]
    require(not unknown, f"results without their manifest beside the raw files, and no candidate of "
                         f"this run has them: {', '.join(unknown)}")
    for stage in mine:
        if stage in there:
            set_aside(folder, stage, "the evaluation was cut off")
        elif not os.path.lexists(stage):                  # it was put away, and its record not yet
            owner_of(stage).unlink()


def evaluate(folder: Path, check: Callable[[Path], object] = lambda place: I.verify(
        place, fixture=True), reference: Optional[Path] = None, checked: Optional[Chain] = None
             ) -> Json:
    """The metrics of the sealed raw files, published whole or not at all (A.11, 6). They are made
    in a folder of their own with a copy of the raw files, sealed there and checked there; then they
    are put beside the raw files, the manifest last. A run is evaluated when it has that manifest. What
    fails on the way leaves the raw files as they are and nothing beside them, and is kept under
    `failed/`. `reference`: the committed run that a regeneration has to give again, byte for byte.
    `checked`: the manifests of the raw files that the caller has checked. These, the copy and the
    files beside which the result is put are the same ones (A.12, 4). A program that writes there
    without the lock of the folder, in the moment between the last reading and the manifest, is not
    seen here but by the next reader."""
    require(folder.is_dir(), "the raw files are not sealed: there is no such folder")
    with alone(folder):
        failed_of(folder)
        checked = to_evaluate(folder, checked)
        recover(folder, checked)
        stage, last = candidate(folder, checked), False

        def of_the_checked() -> None:
            require(raw_chain(stage) == checked,
                    "the raw files changed while they were copied: these results are of others")
        try:
            for path in folder.iterdir():
                shutil.copyfile(path, stage / path.name)
            of_the_checked()
            results = V.write_evaluation(stage, stated_by(checked))
            I.seal(stage, "metrics")
            check(stage)
            of_the_checked()
            made = {name: (stage / name).read_bytes() for name in (
                *(I.stored(stage, n).name for n in I.MANIFESTS["metrics"]),
                I.manifest_name("metrics"))}
            for name, data in made.items() if reference is not None else ():
                assert reference is not None
                require(data == (reference / name).read_bytes(),
                        f"the regeneration gives another {name} than the committed one")
            for name, data in made.items():
                to_evaluate(folder, checked)
                last = name == I.manifest_name("metrics")
                write_durably(folder / name, data)
        except BaseException as error:
            set_aside(folder, stage, f"{type(error).__name__}: {error}", last)
            raise
        shutil.rmtree(stage)
        owner_of(stage).unlink()
    return results


# ── 12. protocols (15.6) ────────────────────────────────────────────────────────────────────
def _start_rows(starts: Iterable[Tuple[str, str, str]], strata: Mapping[str, str],
                relevant: Sequence[str]) -> Json:
    return {name: {"stratum": strata[name], "gated": group in (D.SINGLE, D.DOUBLE),
                   "relevant": name in relevant, "null": group == D.NULL, "document": digest}
            for name, group, digest in starts}


def manifest_of(data: bytes) -> Json:
    try:
        return D.read_manifest(data)
    except ValueError as error:
        raise Refused(str(error)) from error


def primary(relevant: Sequence[str]) -> List[str]:
    """The planning-relevant starts of stratum E, in their registered order: S_rel is their number."""
    return [s.id for s in D.expressible() if s.id in relevant]


def designs_at(b: Json, after: Json) -> T.Designs:
    """The designs of the secondary endpoints when a planning-relevant start of E has so many units,
    from the manifest and what its screen gave."""
    rows = _start_rows(((s["id"], s["group"], s["document"]) for s in b["populations"]["starts"]),
                       {**b["strata before the screen"], **after["strata"]},
                       after["planning-relevant"])
    mine = primary(after["planning-relevant"])
    return lambda units: V.designs({"starts": rows, "units": [
        u.to_json() for u in D.final_units(mine, units)]})


def judged(evidence: Any, b: Json, after: Json) -> T.Judged:
    """What the evidence of the calibration and of the power study gives for this screen."""
    try:
        return T.judged(evidence, len(primary(after["planning-relevant"])), designs_at(b, after))
    except T.Malformed as error:
        raise Refused(f"the evidence of the design: {error}") from error


def protocol_of(data: bytes, name: str) -> Json:
    """The protocol of a run on validation or final data, from the bytes of the manifest. All of the
    manifest but the screen has to be what this code makes, and on final data the screen has to be
    in it. The protocol has to be the one that the verifier will expect: a run that it would refuse
    is not begun."""
    b, made = manifest_of(data), json.loads(D.manifest_bytes())
    filled = {"after the screen", *([HANDED_OVER, D.ADDED] if name == D.FINAL else [])}
    other = sorted(k for k in {*b, *made} - filled if b.get(k) != made.get(k))
    require(not other, f"the manifest is not the one that this code makes: {', '.join(other)}")
    strata, after = dict(b["strata before the screen"]), b["after the screen"]
    relevant: List[str] = []
    units, selection = D.validation_units(), {"starts": 0, "units": 0, "confirmatory": False}
    uncalibrated: Mapping[str, str] = {}
    if name == D.FINAL:
        require(after["planning-relevant"] is not None, "the manifest is the one before the screen")
        require(b.get(D.ADDED) == D.added(),
                f"the manifest has not the part {D.ADDED!r} that this code makes")
        strata.update(after["strata"])
        relevant = after["planning-relevant"]
        mine = primary(relevant)
        told = judged(after["calibration"], b, after)
        require(told.selection.units == after[STREAMS],
                f"{after[STREAMS]} streams, and the evidence gives {told.selection.units}")
        units, uncalibrated = D.with_added(D.final_units(mine, after[STREAMS])), told.uncalibrated
        selection = {"starts": len(mine), "units": told.selection.units,
                     "confirmatory": told.selection.confirmatory}
    generated = D.GENERATED[name]
    protocol = {
        "format": V.RAW_FORMAT, "set": name, "benchmark": DP.sha256(data),
        "true": b["populations"]["true document"],
        "budget": D.BUDGET, "settings": D.settings().digest(), "looks": list(N.SCHEDULED),
        "evaluation": {str(end): len(D.EVALUATED[end]) for end in N.SCHEDULED},
        "held_out": len(D.HELD_OUT) if name == D.FINAL else 0,
        "starts": _start_rows(((s["id"], s["group"], s["document"])
                               for s in b["populations"]["starts"]), strata, relevant),
        "units": [u.to_json() for u in units], "selection": selection,
        "uncalibrated": dict(uncalibrated), "open_loop": len(generated.models) * generated.streams,
        "open_loop_arms": open_loop_arms(b, name), "sources": D.sources()}
    due = I.expected(b, name)
    other = sorted(k for k in due if protocol[k] != due[k])
    require(not other, f"the verifier expects another protocol: {', '.join(other)}")
    return protocol


#: The first unit of a development run: two domains share no seed.
FIRST_UNIT = {D.JAM: 0, D.WEDGE: 250}


def development(domain: str, starts: Sequence[str], arms: Sequence[str], *, horizon: int,
                streams: int = 1, episodes: Tuple[int, int] = (20, 100), held_out: int = 0,
                open_loop_units: int = 0, open_loop_arms: Sequence[str] = ("S1",),
                settings: DP.SolverSettings = DP.QMDP_SETTINGS) -> Json:
    """A protocol on development data: some starts of Jam, or regression rows of Wedge. `episodes`:
    the evaluation episodes at a look before the horizon and at it. `settings`: of the solver; a
    run refuses a protocol that names those of another one."""
    known = {s.id: s for s in (D.jam_starts() if domain == D.JAM else D.regression())}
    require(set(starts) <= set(known), "development data are Jam and the regression rows")
    looks = [n for n in N.SCHEDULED if n <= horizon]
    require(looks[-1:] == [horizon], f"{horizon} is not a scheduled look")
    units = [D.Unit(FIRST_UNIT[domain] + u, name, k, tuple(arms)) for u, (name, k) in enumerate(
        (name, k) for name in starts for k in range(streams))]
    return {
        "format": V.RAW_FORMAT, "set": D.DEVELOPMENT, "benchmark": None,
        "true": D.true_start(domain).sha256, "budget": D.BUDGET, "settings": settings.digest(), "looks": looks,
        "evaluation": {str(n): episodes[n == horizon] for n in looks}, "held_out": held_out,
        "starts": _start_rows(((s, known[s].group, known[s].sha256) for s in starts),
                              {s: known[s].stratum for s in starts}, ()),
        "units": [u.to_json() for u in units],
        "selection": {"starts": 0, "units": 0, "confirmatory": False}, "uncalibrated": {},
        "open_loop": open_loop_units, "open_loop_arms": list(open_loop_arms),
        "sources": D.sources()}


# ── 13. the screen (15.3) ───────────────────────────────────────────────────────────────────
STREAMS = "streams of a planning-relevant start"


def screen_start(start: D.Start, place: int, policies: Policies, name: str,
                 allow: Optional[str] = None, *, collected: Sequence[int] = D.COLLECTED,
                 evaluated_on: Sequence[int] = D.SCREENED, run: Optional[L.Running] = None
                 ) -> D.Screened:
    """The stratum and the five gaps of a start, by its place in the list. The ten models of its
    streams are solved together. No learner is in it. `run`: how an episode is run."""
    setup, true = SETUPS[start.domain], D.true_start(start.domain).document

    def seeds(k: int, indices: Sequence[int]) -> List[int]:
        return [D.screen_seed(name, place, k, i, allow) for i in indices]
    found = [D.collect_screen(setup, start, seeds(k, collected), run)
             for k in range(D.VALIDATION_STREAMS)]
    evidence = [x.episodes for x in found]
    tallies: List[L.Tally] = []
    kept: List[Json] = []
    wants = [DP.solver_input(DP.deployment_tables(document, values)) for e in evidence
             for document, values in D.screen_models(true, start.document, e)]
    solved = policies.of({DP.sha256(t): t for t in wants})

    def solve(tables: Tables) -> Tuple[bytes, str]:
        policy = solved[DP.sha256(DP.solver_input(tables))].policy
        if policy is None:
            raise NoPolicy(f"{start.id}: a model of the screen has no policy")
        return policy, policies.solver.kind
    gaps = tuple(D.planning_gap(true, start.document, e, D.evaluator(
        setup, seeds(k, evaluated_on), solve, tallies, kept, run)) for k, e in enumerate(evidence))
    stratum, repairs = start.stratum, None
    if stratum == D.WITH_R2:
        repairs = D.repairs_json(D.screen_repairs(start.document, [x for e in evidence for x in e]))
        stratum = D.O if repairs is None else D.B
    return D.Screened(start.id, stratum, gaps, {
        "collection": [x.ends.to_json() for x in found],
        "evaluation": [t.to_json() for t in tallies]}, [
            {"records": V.ordered(V.records_of(true, e)), "sum": found[k].ends.total(),
             **dict(zip(D.SIDES, kept[2 * k:]))} for k, e in enumerate(evidence)], repairs)


def resumable_start(work: Path, of: Json, start: D.Start, place: int, policies: Policies, name: str,
                    allow: Optional[str] = None, **sizes: Sequence[int]) -> D.Screened:
    """`screen_start` in a work directory of its identity, which stays until the row is stored."""
    here = Checkpoint(work, DP.canonical(of))
    with contextlib.closing(here):
        with here.read(start.id):
            kept = L.Kept(work / "episodes.jsonl")
            here.opened({"episodes": len(kept.there)})
        with here.noted():
            row = screen_start(start, place, policies, name, allow, run=kept.run, **sizes)
            kept.over()
    return row


HANDED_OVER = "handed over"
CONTROL, CONTROL_FILE = D.PROTOCOL.parent / "control", "open_loop_control.json"


def found_by_screen(b: Json, rows: Sequence[D.Screened]) -> Json:
    """What the rows of the screen give to its manifest: the strata of the starts with an R2 component,
    the gaps of every start, the planning-relevant ones and the episodes it took."""
    strata = b["strata before the screen"]
    require([r.start for r in rows] == [s["id"] for s in b["populations"]["starts"]],
            "the screen is not of the starts of the manifest")
    require(all(r.stratum in (D.B, D.O) for r in rows if strata[r.start] == D.WITH_R2),
            "a start with an R2 component has no stratum")
    return {
        "strata": {r.start: r.stratum for r in rows if strata[r.start] == D.WITH_R2},
        "gaps": {r.start: [str(g) for g in r.gaps] for r in rows},
        "planning-relevant": [r.start for r in rows if D.planning_relevant(r.gaps)],
        "episodes": D.screen_totals(rows)}


def screened(data: bytes, rows: Sequence[D.Screened], evidence: Json, handed: Json) -> bytes:
    """The bytes of the manifest with the result of the screen: the strata of the starts with an R2
    component, the gaps of every start and the planning-relevant ones; and with the evidence of
    stage 2 and of the power study, which gives the number of their streams (A.8, 6). Nobody states
    that number. `handed`: the digests of the files that all of it follows from (A.10, 6). What was
    added after the validation is a part of its own, which nothing of the others depends on (A.16, 4)."""
    b = manifest_of(data)
    require(b["after the screen"]["planning-relevant"] is None and not {HANDED_OVER, D.ADDED} & set(b),
            "the manifest has the result of a screen")
    found = {**found_by_screen(b, rows), "calibration": evidence}
    b["after the screen"] = {**found, STREAMS: judged(evidence, b, found).selection.units}
    b[HANDED_OVER], b[D.ADDED] = dict(handed), D.added()
    return DP.canonical(b) + b"\n"


def run_screen(folder: Path, policies: Policies, allow: Optional[str], data: bytes,
               watch: Callable[[], object] = lambda: None, approved: Optional[Path] = None
               ) -> List[D.Screened]:
    """The screen of every start on validation data, a file for each finished one. `data` are the
    bytes of its manifest, which has to be approved and to be the one that this code makes. A file
    is used again when it is a whole row of the same identity (A.8, 9). One of another, one that is
    not whole and one that belongs to no start are refused, and nothing is written over. A start that
    a cut left goes on in its directory in `screen-work/` from the episodes that ran (A.13, 1 and 2).
    """
    check_approved(approved or APPROVED, D.VALIDATION, DP.sha256(data))
    require(data == D.manifest_bytes(), "the manifest is not the one that this code makes")
    place_of = {f"start_{place}.json": (place, start) for place, start in enumerate(D.starts())}
    with alone(folder / "screen"):
        left = sorted(p.name for p in (folder / "screen").iterdir()
                      if p.name not in place_of and not p.name.startswith(".tmp-"))
        require(not left, f"files that are of no start of the screen: {', '.join(left)}")
        solver = policies.solver.kind, policies.solver.settings.digest()
        out: List[Optional[D.Screened]] = [None] * len(place_of)
        # What is stored is read before anything is computed: a folder of another screen stops here.
        for again in (True, False):
            for name, (place, start) in place_of.items():
                path = folder / "screen" / name
                if out[place] is not None or again and not path.is_file():
                    continue
                of = D.screen_identity(DP.sha256(data), place, start, solver)
                work = folder / "screen-work" / f"start_{place}"
                if not path.is_file():
                    watch()
                    row = resumable_start(work, of, start, place, policies, D.VALIDATION, allow)
                    write_durably(path, DP.canonical({"of": of, **row.to_json()}))
                discard(work, DP.canonical(of))
                try:
                    out[place] = D.read_screened(read_canonical(path), of, start)
                except ValueError as error:
                    raise Refused(f"{name}: {error}") from error
    return [row for row in out if row is not None]


def git(*words: str) -> bytes:
    done = subprocess.run(["git", "-C", str(D.ROOT), *words], capture_output=True)
    require(done.returncode == 0, f"git {words[0]}: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def tree_of(commit: str) -> Optional[str]:
    """The root tree of a commit, or None when this repository does not have the commit: a shallow
    clone, or a history that was squashed."""
    require(re.fullmatch("[0-9a-f]{40}", commit) is not None, f"{commit!r} names no commit")
    done = subprocess.run(["git", "-C", str(D.ROOT), "rev-parse", "--verify", "--quiet",
                           f"{commit}^{{tree}}"], capture_output=True)
    return done.stdout.decode().strip() if done.returncode == 0 else None


def source_of(patterns: Sequence[str], registered: bool = True) -> Json:
    """The snapshot of the files that run (A.11, 8), as the commit that is checked out has them. Code
    that is not committed as it is makes no registered evidence; for a development run its snapshot
    names no commit."""
    files = {p.relative_to(D.ROOT).as_posix(): p.read_bytes().decode()
             for files in patterns for p in D.ROOT.glob(files)}
    source = {"format": D.SOURCE_FORMAT, "files": files}
    trees: Dict[str, List[List[str]]] = {}
    commit = git("rev-parse", "HEAD").decode().strip()
    for line in git("ls-tree", "-r", "-t", "-z", commit).split(b"\0")[:-1]:
        meta, path = line.decode().split("\t", 1)
        mode, _, name = meta.split()
        folder, _, entry = path.rpartition("/")
        if any(D.could_hold(folder, p) for p in patterns):
            trees.setdefault(folder, []).append([mode.lstrip("0"), entry, name])
    whole = {**source, "commit": commit, "tree": tree_of(commit), "trees": trees}
    try:
        D.code_of_source(whole, patterns)
    except ValueError as error:
        require(not registered, f"the code of the harness is not committed as it is: {error}")
        return {**source, "commit": None, "tree": None, "trees": {}}
    return whole


def in_history(source: Json) -> bool:
    """Whether the repository has the commit of a snapshot, which then has this tree."""
    tree = tree_of(source["commit"])
    require(tree in (None, source["tree"]), "the source is not that of the commit it names")
    return tree is not None


def source_in(folder: Path) -> Json:
    """The snapshot of the code that is beside a screen."""
    try:
        source = loaded(gzip.decompress((folder / D.SCREEN_SOURCE).read_bytes()), D.SCREEN_SOURCE)
    except (OSError, EOFError, zlib.error) as error:
        raise Refused(f"{D.SCREEN_SOURCE}: {error}") from error
    require(isinstance(source, dict) and {"commit", "tree"} <= set(source),
            f"{D.SCREEN_SOURCE} names no commit")
    return dict(source)


def finish_screen(folder: Path, source: Json, check: Callable[[Path], object] = lambda place: None
                  ) -> Dict[str, bytes]:
    """The files of a screen whose starts are all there, written once. `check` reads them in a folder
    of their own, before one of them is at its place (A.13, 9)."""
    with alone(folder / "screen"), tempfile.TemporaryDirectory(prefix="t15-screen-") as place:
        rows = [read_canonical(folder / "screen" / f"start_{i}.json")
                for i in range(len(D.starts()))]
        if (folder / D.SCREEN_SOURCE).is_file():            # begun or finished before, at its commit
            source = source_in(folder)
        require(D.code_of_source(source, D.SCREEN_CODE) == rows[0]["of"]["code"],
                "the rows of the screen were made with other code than that of its source")
        made = D.screen_files(rows, source)
        for name, data in made.items():
            (Path(place) / name).write_bytes(data)
        check(Path(place))
        for name in reversed(D.SCREEN_FILES):               # the header says that it is finished
            D.write_once(folder / name, made[name])
    return made


def read_screen(folder: Path, data: bytes) -> List[D.Screened]:
    """The rows of a finished screen of this manifest, made with the code of the commit that its
    header names. Nothing is drawn, run or solved."""
    try:
        header, rows = D.read_screen(folder, data)
    except UNREADABLE as error:
        raise Refused(f"the screen: {error!r}" if not isinstance(error, ValueError)
                      else f"the screen: {error}") from error
    in_history(source_in(folder))
    return rows


# ── 13a. from the validation run to the input of the study (13.7; A.10, 8) ──────────────────
STUDY_FORMAT = "maaos-t15-study-input/1"
PAIR = ("S1", "P")


class End(NamedTuple):
    """What a unit has under an arm at the end: its last look, its evaluations at the horizon and its
    last deployment."""
    look: Json
    evaluations: List[Json]
    deployment: Json


def at_the_horizon(raw: V.RawRun, units: Set[int]) -> Dict[Tuple[int, str], End]:
    """The ends of these units under the arms of `PAIR`, from one pass over the run."""
    return {(unit, x["arm"]): End(
        x["looks"][-1], [e for e in x["evaluations"] if e["end"] == D.HORIZON],
        [d for d in deployments if d["arm"] == x["arm"]][-1])
        for unit, rows, deployments in V.units_in(raw) if unit in units
        for x in rows if x["arm"] in PAIR}


def study_input(data: bytes, run: Path, screen: Path) -> bytes:
    """What stage 2 and the power study take from the validation run and the screen, computed from
    their files: for every planning-relevant start of E in order, on each of its five streams, the
    mean return of S1 at the horizon less that of P, on the evaluation seeds that the two share;
    L_floor, the mean of P's five returns less the return of an episode without the goal; and L_max,
    the range of a return. It runs nothing of the study."""
    rows = read_screen(screen, data)
    relevant = primary([r.start for r in rows if D.planning_relevant(r.gaps)])
    try:
        I.check_files(run)                                    # the files are the sealed ones
        sealed = {I.manifest_name(kind): (run / I.manifest_name(kind)).read_bytes()
                  for kind in I.MANIFESTS}
        raw = V.RawRun.load(run, stated_by(sealed))
        p, rules = raw.protocol, V.Rules.of(D.true_start().document, D.BUDGET)
        require((p["set"], p["benchmark"]) == (D.VALIDATION, DP.sha256(data)),
                "the run is not the validation run of this manifest")
        require(p["units"] == [u.to_json() for u in D.validation_units()],
                "the run has other units than registered")
        D.checks_of(D.WEDGE).run(raw)
        ends = at_the_horizon(raw, {u["unit"] for u in p["units"] if u["start"] in relevant})
    except (*UNREADABLE, I.IntegrityError) as error:
        raise Refused(f"the validation run: {error}") from error
    least, most = V.return_range(rules)
    nothing = V.episode_return(rules, ())
    starts, differences, floors = [], [], []
    for name in relevant:
        mine = [u for u in p["units"] if u["start"] == name]
        require([u["stream"] for u in mine] == list(range(D.VALIDATION_STREAMS)),
                f"{name}: not the five streams")
        found: Dict[str, List[Json]] = {arm: [] for arm in PAIR}
        for u, arm in ((u["unit"], arm) for u in mine for arm in PAIR):
            there, where = ends.get((u, arm)), f"unit {u}, {arm}"
            if there is None:
                raise Refused(f"{where}: it is not in the run")
            require(len(there.evaluations) == 1 and there.look["end"] == D.HORIZON,
                    f"{where}: not one evaluation at the horizon")
            e, last = there.evaluations[0], there.deployment["receipt"]["sequence"]
            record = there.deployment["record"]
            require((there.look["sequence"], e["sequence"], e["tables"], e["policy"]) == (
                last, last, record["tables_sha256"], record["policy_sha256"]),
                f"{where}: the evaluation is not of the deployment at the horizon")
            require(type(e["traces"]) is list and (e["first"], len(e["traces"])) == (
                D.EVALUATED[D.HORIZON][0], len(D.EVALUATED[D.HORIZON])),
                f"{where}: other evaluation episodes than registered")
            try:
                mean = V.mean_return(rules, e["traces"])
            except ValueError as error:
                raise Refused(f"{where}: {error}") from error
            found[arm].append({"unit": u, "sequence": e["sequence"], "tables": e["tables"],
                               "policy": e["policy"], "return": str(mean)})
        returned = {arm: [Fraction(x["return"]) for x in found[arm]] for arm in PAIR}
        differences.append([a - b for a, b in zip(*(returned[arm] for arm in PAIR))])
        floors.append(sum(returned["P"], Fraction(0)) / len(returned["P"]) - nothing)
        starts.append({"start": name, **found})
    return DP.canonical({
        "format": STUDY_FORMAT, "benchmark": DP.sha256(data),
        "screen": DP.sha256((screen / D.SCREEN_HEADER).read_bytes()),
        "run": {kind: DP.sha256(sealed[I.manifest_name(kind)]) for kind in I.MANIFESTS},
        "evaluation seeds of a stream": [D.EVALUATED[D.HORIZON][0], D.EVALUATED[D.HORIZON][-1]],
        "return without the goal": str(nothing), "range of a return": [str(least), str(most)],
        "starts": starts,
        "input": T.input_json(T.Validation.of(differences, floors, most - least))}) + b"\n"


def raw_files(run: Path) -> List[Path]:
    """The files of a finished run that are committed: all but the times."""
    return sorted(p for p in run.iterdir() if not p.name.startswith("times_"))


COMPARISON_FORMAT = "maaos-t15-study-comparison/2"


def of_pass(what: str, which: str) -> str:
    """The name of a file of a regeneration of the study."""
    return f"study_{what}_{which.replace(' ', '_')}.json"


#: The files of both regenerations.
AGAIN = tuple(of_pass(what, which) for which in T.PASSES[1:] for what in ("evidence", "comparison"))


def allowed(approved: Json, which: str, original: bytes) -> Json:
    """The entry of the approval for this regeneration of the study with this original evidence."""
    entry = approved.get(I.REGENERATIONS_APPROVED)
    if entry is None:
        raise Refused("no regeneration of the study is approved")
    require(entry["evidence"] == DP.sha256(original),
            "the regenerations are approved for other evidence of the original pass")
    require(which in entry["passes"], f"{which} of the study is not approved")
    return dict(entry)


def record_of(which: str, given: bytes, original: bytes, again: bytes, entry: Json) -> Json:
    """The record of a regeneration (A.12, 5): of what it is, under which entry of the approval it
    ran, and the comparison of its evidence with the original one, made here. Evidence that names
    another pass has none, and none has evidence above the ceiling."""
    try:
        first, second = loaded(original, "the original evidence"), loaded(
            again, f"the evidence of {which}")
        require(DP.canonical(second) + b"\n" == again, f"the evidence of {which} is not in its form")
        require(second["pass"] == which,
                f"the evidence is of the pass {second['pass']!r}, and not of {which!r}")
        require(T.hours_of_study(first) < T.hours_of_study(second),
                f"the evidence of {which} has not more processor-hours than the original one: it is "
                f"no later pass of the same account")
        return {"format": COMPARISON_FORMAT, "pass": which, "original": DP.sha256(original),
                "regeneration": DP.sha256(again), "study input": DP.sha256(given),
                "source": second["source"], "environment": second["environment"],
                "approval": {"input": DP.sha256(given), "evidence": DP.sha256(original),
                             "passes": entry["passes"]},
                "equal": T.compared(first, second), "left out": list(T.LEFT_OUT)}
    except Refused:
        raise
    except UNREADABLE as error:
        raise Refused(f"the evidence of {which}: {error!r}") from error


def charged(which: str, evidence: Json) -> None:
    """The one account has an end of this pass with the total that its evidence says (A.12, 5)."""
    require(T.Account(which=which).finished(evidence["processor-hours"]),
            f"the account of the study has no end of the pass {which!r} at the total that its "
            f"evidence says, {evidence['processor-hours']!r} processor-hours")


def in_agreement(which: str, record: Json) -> None:
    differ = [part for part, equal in record["equal"].items() if not equal]
    require(not differ, f"{which} differs from the original pass in {'; '.join(differ)}")


def regenerated(design: Path, given: bytes, original: bytes, approved: Json) -> Json:
    """The digests of both regenerations of the study and of their records, which are of this input
    and of this original evidence, approved for both, and equal to it. What a record says is made
    again and not relied on."""
    out, hours = {}, []
    for which in T.PASSES[1:]:
        entry = allowed(approved, which, original)
        paths = [design / of_pass(what, which) for what in ("evidence", "comparison")]
        for path in paths:
            require(path.is_file(), f"{which} of the study: {path.name} is not there")
        again, told = (path.read_bytes() for path in paths)
        try:
            ran = loaded(told, paths[1].name)["approval"]["passes"]
            require(which in ran and ran == [x for x in T.PASSES[1:] if x in ran],
                    f"{paths[1].name}: {which} ran without its approval")
        except (KeyError, TypeError, ValueError) as error:
            raise Refused(f"{paths[1].name} is not in its form: {error!r}") from error
        record = record_of(which, given, original, again, {**entry, "passes": ran})
        in_agreement(which, record)
        require(DP.canonical(record) + b"\n" == told,
                f"{paths[1].name} is not the record of these files")
        hours.append(json.loads(again)["processor-hours"])
        out[which] = {"evidence": DP.sha256(again), "comparison": DP.sha256(told)}
    require(len(set(hours)) == len(hours), "two regenerations with the same processor-hours, which "
                                           "are the total of one account")
    return out


def handed_over(data: bytes, design: Optional[Path] = None, run: Optional[Path] = None) -> None:
    """The committed files behind the manifest of the final run: the screen, the validation run, the
    study input, the evidence and both of its regenerations, that its digests name, give exactly this
    manifest, and the study and the regenerations were approved (A.10, 6; A.12, 5)."""
    design, run = design or D.DESIGN, run or D.VALIDATION_RUN
    b = manifest_of(data)
    require(isinstance(b.get(HANDED_OVER), dict), "the manifest names no screen and no study input")
    committed([design / name for name in (*D.SCREEN_FILES, D.STUDY_INPUT, D.STUDY_EVIDENCE, *AGAIN)])
    committed(raw_files(run))
    before = D.manifest_bytes()
    given = (design / D.STUDY_INPUT).read_bytes()
    require(given == study_input(before, run, design),
            "the study input is not what the validation run and the screen give")
    approved = check_approved(APPROVED, I.STUDY_APPROVED, DP.sha256(given))
    require(data == designed(before, design, given, (design / D.STUDY_EVIDENCE).read_bytes(),
                             approved),
            "the manifest is not what the screen, the study input and the evidence give")


def designed(data: bytes, screen: Path, given: bytes, found: bytes, approved: Json) -> bytes:
    """The manifest after the screen, from the files of the screen, the bytes of the study input and
    those of the evidence of the study, which has to be of this input, and from both regenerations of
    it beside the screen, which this approval has to allow."""
    stated, evidence = loaded(given, D.STUDY_INPUT), loaded(found, D.STUDY_EVIDENCE)
    require(DP.canonical(evidence) + b"\n" == found, "the evidence of the design is not in its form")
    require(isinstance(evidence, dict) and (DP.canonical(evidence.get("input")), evidence.get(
        "prepared")) == (DP.canonical(stated["input"]), DP.sha256(given)),
        "the evidence of the design is of another input")
    return screened(data, read_screen(screen, data), evidence, {
        "screen": DP.sha256((screen / D.SCREEN_HEADER).read_bytes()),
        "study input": DP.sha256(given), "study evidence": DP.sha256(found),
        I.HANDED_PASSES: regenerated(screen, given, found, approved)})


# ── 13b. the reference policy of the arm T (decision 8; A.8, 10) ────────────────────────────
def registered_reference(solver: Solver, domain: str) -> Optional[bytes]:
    """The file that the arm T deploys under the pinned solver, which has to be the one that the
    committed manifest names. None for the policies of the tests and for Jam, which has none."""
    if (solver.kind, solver.settings.digest(), domain) != (
            DP.JULIA_BOUND, D.settings().digest(), D.WEDGE):
        return None
    policy = (D.PROTOCOL / D.REFERENCE).read_bytes()
    require(DP.sha256(policy) == manifest_of(D.MANIFEST.read_bytes())["reference policy"]["sha256"],
            f"{D.REFERENCE} is not the reference policy that {D.MANIFEST.name} names")
    return policy


def reference(solver: Solver, domain: str = D.WEDGE) -> Tuple[bytes, Json]:
    """The policy of the true document at its true values with the binding that the solver writes,
    and its comparison with the frozen one, which has no binding and stays as it is."""
    package = Path(str(SETUPS[domain].package.__file__)).parent
    frozen = (package / "artifacts" / "pomdp_policy.json").read_bytes()
    data = D.true_bytes(domain)
    tables = DP.deployment_tables(D.true_start(domain).document, DP.true_values(data))
    with tempfile.TemporaryDirectory(prefix="t15-reference-") as folder:
        found, = Policies(solver, Path(folder)).of(
            {DP.sha256(DP.solver_input(tables)): DP.solver_input(tables)}).values()
    if found.policy is None:
        raise Refused(f"the true model has no policy: {found.reason}")
    first, second = (AlphaVectorPolicy.from_json(json.loads(p)) for p in (frozen, found.policy))
    compared = DP.compare_policies(first, second, tables, DP.registered_beliefs(tables))
    return found.policy, {
        "true document": DP.sha256(data), "tables": DP.sha256(DP.solver_input(tables)),
        "settings": solver.settings.digest(), "frozen policy": DP.sha256(frozen),
        "reference policy": DP.sha256(found.policy), "frozen, reference": compared.to_json()}


# ── 14. what opens a set ────────────────────────────────────────────────────────────────────
#: The variable that holds the name of the set a run may open.
TOKEN = "MAAOS_T15_OPEN"
#: The file that names, for each set, the sha256 of the manifest that is approved for it, and the
#: approved live budget.
APPROVED, APPROVED_FORMAT = I.APPROVED, I.APPROVED_FORMAT


def committed(paths: Iterable[Path]) -> None:
    """Refuse a file that git does not have, or has with another content."""
    for path in paths:
        for question in (["ls-files", "--error-unmatch"], ["diff", "--quiet", "HEAD"]):
            done = subprocess.run(["git", "-C", str(path.parent), *question, "--", path.name],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            require(done.returncode == 0, f"{path.name} is not committed as it is")


def check_approved(path: Path, name: str, digest: str) -> Json:
    """The committed approval of the manifest with this sha256 for this set, or of the study input
    with this one for stage 2."""
    require(path.is_file(), f"no approval: {path.name} is not there")
    committed([path])
    try:
        stated = I.approval_of(path)
    except (I.IntegrityError, ValueError) as error:
        raise Refused(f"{path.name}: {error}") from error
    thing, use = (("study input", "stage 2") if name == I.STUDY_APPROVED
                  else ("manifest", f"{name} data"))
    require(name in stated, f"no {thing} is approved for {use}")
    require(stated[name] == digest, f"another {thing} is approved for {use}")
    return stated


def permit(name: str, given: Optional[str], benchmark: Optional[Path], solver: Solver,
           approved: Optional[Path] = None) -> Tuple[str, bytes]:
    """The `allow` of a run on validation or final data, and the bytes of its manifest. It needs all
    of: the name of the set in the environment and in the flag of the command, the committed
    manifest, its committed approval for the set, the pinned solver. Nothing of the set is made
    before this returns."""
    require(name in I.REGISTERED, f"{name} data have no manifest")
    D.check_open(name, os.environ.get(TOKEN))
    require(given == name, f"a run on {name} data needs --open {name}")
    if benchmark is None:
        raise Refused(f"a run on {name} data needs the committed manifest")
    committed([benchmark])
    data = benchmark.read_bytes()
    manifest_of(data)
    check_approved(approved or APPROVED, name, DP.sha256(data))
    require(solver.kind == DP.JULIA_BOUND, f"a run on {name} data needs the pinned solver")
    return name, data


def permit_live(given: Optional[str], name: str, data: bytes, protocol: str,
                approved: Optional[Path] = None) -> Json:
    """The authorization of a live pass (A.8, 14 and 15): the committed approval of the live budget
    with this name, for this set, this manifest, this protocol and the one folder that the manifest
    has for it. Without the opt-in no request."""
    require(os.environ.get(t9_live.LIVE_ENV) == "1", f"opt-in: set {t9_live.LIVE_ENV}=1")
    registered, benchmark = manifest_of(data)["live"], DP.sha256(data)
    entry = check_approved(approved or APPROVED, name, benchmark).get("live", {}).get(name)
    if entry is None or name != registered["set"]:
        raise Refused(f"no live budget is approved for {name} data")
    require(given == entry["approval"], f"the approved live budget is {entry['approval']!r}, and "
                                        f"--approval says {given!r}")
    require(entry["protocol"] == protocol, f"the live budget is approved for another protocol than "
                                           f"{protocol}")
    require(entry["folder"] == registered["folder"], "the live budget is approved for another "
                                                     "folder than the manifest has")
    require(all(entry[k] <= registered[f"{k} at most"] for k in (
        "logical requests", "provider attempts", "pauses")), "more than the manifest allows")
    require(entry["completion tokens of an attempt at most"] >= t9_live.MAX_TOKENS,
            f"an answer can have {t9_live.MAX_TOKENS} tokens, and the prices assume fewer")
    return {**entry, "set": name, "benchmark": benchmark}


def live_of(run: Run, data: bytes) -> Optional[Live]:
    """The one live folder of a registered set, or None when no arm of the run asks."""
    asks = any(set(u.arms) & set(LIVE) for u in run.units)
    return Live(D.ROOT / manifest_of(data)["live"]["folder"]) if asks else None


# ── 15. the commands ────────────────────────────────────────────────────────────────────────
def _can_solve(solver: Solver) -> None:
    """Before the first unit of a command, and not at its first solve."""
    if solver.kind == DP.JULIA_BOUND:
        no_address_limit()


@contextlib.contextmanager
def limited(space: int = WORKER_MEMORY) -> Iterator[None]:
    """At most so many bytes of address space for what this process does in here. A lower limit stays,
    and no limit is raised."""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    least = min(x for x in (space, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_AS, (least, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


def _registered(given: argparse.Namespace, solver: Solver) -> Tuple[str, bytes]:
    return permit(given.set, given.open, given.benchmark, solver)


def _development(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    known = D.jam_starts() if given.domain == D.JAM else D.regression()
    require(not given.open_loop or given.benchmark is not None,
            "the arms of the open loop are those of --benchmark FILE")
    protocol = development(
        given.domain, [s.id for s in known[:given.starts]],
        [a for a in ARMS if a not in LIVE], horizon=given.horizon, streams=given.streams,
        episodes=(given.episodes, 5 * given.episodes), held_out=given.episodes,
        open_loop_units=given.open_loop, open_loop_arms=() if not given.open_loop else
        open_loop_arms(manifest_of(given.benchmark.read_bytes()), D.VALIDATION),
        settings=solver.settings)
    run = Run(given.out, protocol, solver)
    _can_solve(solver)
    replay(run, workers=given.workers, watch=watch.check)
    return {"folder": str(run.raw), "units": len(run.units)}


def _protocol(data: bytes, name: str) -> Json:
    """The protocol of a registered set, on final data after the files behind its manifest."""
    _behind(data, name)
    return protocol_of(data, name)


def _behind(data: bytes, name: str) -> None:
    """The files behind the manifest of the final run, which the runner and the verifier read each
    with its own code before anything of the set is made or evaluated."""
    if name == D.FINAL:
        handed_over(data)
        I.check_handoff(json.loads(data), D.DESIGN, D.VALIDATION_RUN, APPROVED)


def _collect(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    allow, data = _registered(given, solver)
    protocol = _protocol(data, given.set)
    run = Run(given.out, protocol, solver, allow=allow, live=True)
    authorization = permit_live(given.approval, given.set, data, run.sha256)
    live = live_of(run, data)
    if live is None:
        raise Refused(f"no arm of {given.set} data asks")
    _can_solve(solver)
    offline = None if given.meanwhile is None else Run(given.meanwhile, protocol, solver,
                                                       allow=allow)
    if offline is not None:
        with offline.alone():
            offline.begin()
    from tests import t15_diagnostics                     # A.20: beside the evidence, and read by nobody
    with t15_diagnostics.Observed(t9_live.build_repair_writer(MODEL), t15_diagnostics.Diary(
            run.folder / "diagnostics" / "requests.jsonl", CYCLE)) as writer:
        return collect(run, live, writer, t9_live.versions(), authorization=authorization,
                       meanwhile=None if offline is None else offline_work(offline),
                       workers=given.workers, team=given.team, watch=watch.check)


def _replay(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    allow, data = _registered(given, solver)
    run = Run(given.out, _protocol(data, given.set), solver, allow=allow)
    _can_solve(solver)
    replay(run, live_of(run, data), workers=given.workers, team=given.team,
           beside=given.order == BESIDE, watch=watch.check)
    return {"folder": str(run.raw), "units": len(run.units)}


def _screen(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    require(given.set == D.VALIDATION, "the screen runs on validation data")
    allow, data = _registered(given, solver)
    _can_solve(solver)
    source = source_of(D.SCREEN_CODE)
    rows = run_screen(given.out, Policies(solver, given.out), allow, data, watch.check)
    # The one moment at which the files of the policies are at hand: what is committed names them.
    made = finish_screen(given.out, source, lambda place: I.check_screen(
        manifest_of(data), DP.sha256(data), place, {
            s.sha256: s.document for s in (D.true_start(), *D.starts())}, given.out / "blobs"))
    return {"files": {name: DP.sha256(x) for name, x in made.items()},
            "starts": len(rows), "planning-relevant": [
        r.start for r in rows if D.planning_relevant(r.gaps)], "episodes": D.screen_totals(rows)}


def _handed(given: argparse.Namespace) -> bytes:
    """The bytes of the manifest that is approved for validation, for a command that reads the
    committed files of the validation run and of the screen, and opens no set."""
    committed([given.benchmark, *(given.design / n for n in D.SCREEN_FILES)])
    data: bytes = given.benchmark.read_bytes()
    check_approved(APPROVED, D.VALIDATION, DP.sha256(data))
    require(data == D.manifest_bytes(), "the manifest is not the one that this code makes")
    return data


#: The rates of stage 0, from which the study is forecast.
TIMING = T.RESULTS / "benchmark.json"


def _rate() -> T.Rate:
    return T.rate_of(loaded(TIMING.read_bytes(), TIMING.name)["rows"])


def _study_input(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    """The verified validation run and the screen, both committed, to the input of the study. What
    one pass of the study and three cost for it is told and is not in the file (A.11, 10)."""
    data = _handed(given)
    committed([TIMING, *raw_files(given.run)])
    I.verify(given.run, benchmark=given.benchmark, policies=given.policies)
    made = study_input(data, given.run, given.design)
    I.check_study_input(json.loads(made), json.loads(data), given.run, given.design)
    stated, b = json.loads(made), manifest_of(data)
    prices = T.prices(_rate(), len(stated["starts"]), designs_at(b, found_by_screen(
        b, read_screen(given.design, data))), T.Account().used())
    D.write_once(given.out / D.STUDY_INPUT, made)
    return {"study input": DP.sha256(made), "starts": [s["start"] for s in stated["starts"]],
            "input": stated["input"], "processor-hours of the study": prices}


class Ready(NamedTuple):
    """What a pass of the study begins with: the manifest, what its screen gave, the bytes of the
    study input, and the approvals."""
    manifest: Json
    after: Json
    prepared: bytes
    approved: Json


def _ready(given: argparse.Namespace, made: Sequence[str], *more: Path) -> Ready:
    """What holds before a pass of the study uses any of the ceiling (A.10, 13): the study input is
    approved and is made again from the committed files, the code is the committed one, and no file
    that the pass writes, by the names `made`, is there. `more` has to be committed too."""
    require(given.workers <= T.MOST_WORKERS, f"{given.workers} workers: at most {T.MOST_WORKERS}")
    data, path = _handed(given), given.design / D.STUDY_INPUT
    committed([path, TIMING, *more, *raw_files(given.run), Path(str(T.__file__)),
               Path(str(I.__file__))])
    source_of(D.RUN_CODE)                                 # and every file that reads the input
    prepared = path.read_bytes()
    approved = check_approved(APPROVED, I.STUDY_APPROVED, DP.sha256(prepared))
    _unmade(given, made)
    require(study_input(data, given.run, given.design) == prepared,
            "the study input is not what the committed run and screen give")
    b = manifest_of(data)
    I.check_study_input(loaded(prepared, D.STUDY_INPUT), b, given.run, given.design)
    return Ready(b, found_by_screen(b, read_screen(given.design, data)), prepared, approved)


def _unmade(given: argparse.Namespace, made: Sequence[str]) -> None:
    for name in made:
        require(not (given.out / name).exists() and not (given.design / name).exists(),
                f"{name} is there: this pass of the study is over")


def _passed(given: argparse.Namespace, ready: Ready, account: T.Account) -> Json:
    """The evidence of a pass of the study, charged to the one account, which the caller has."""
    return T.study(T.input_of(loaded(ready.prepared, D.STUDY_INPUT)["input"]),
                   designs_at(ready.manifest, ready.after), account, _rate(),
                   DP.sha256(ready.prepared), max(1, given.workers))


def _not_over(account: T.Account) -> None:
    require(not account.over(), "the study is over: its account is above the ceiling, and it has no "
                                "result")


def _publish(account: T.Account, evidence: Json, path: Path, data: bytes) -> None:
    """Put a file of a pass on the disk: the study is not over, and the account has the end of this
    pass at the total that its evidence says. The caller has the account, so that no other pass adds
    to it or ends the study between this reading and the file (A.13, 7)."""
    _not_over(account)
    charged(account.which, evidence)
    D.write_once(path, data)


def _study(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    """Stage 2 and the power study on the approved input, and their evidence for the owner's review
    (A.10, 13): the original pass. From its first batch until its evidence is on the disk no other
    launch has the account (A.13, 7)."""
    names = [D.STUDY_EVIDENCE]
    ready, account = _ready(given, names), T.Account(
        which=T.PASSES[0], watch=watch.check)
    with account.alone():
        _unmade(given, names)                             # by a launch that has just ended
        evidence = _passed(given, ready, account)
        said, data = judged(evidence, ready.manifest, ready.after), DP.canonical(evidence) + b"\n"
        _publish(account, evidence, given.out / D.STUDY_EVIDENCE, data)
    return {"evidence": DP.sha256(data), "processor-hours": evidence["processor-hours"],
            "units of a start": said.selection.units, "confirmatory": said.selection.confirmatory,
            "endpoints that did not calibrate": sorted(said.uncalibrated)}


def _study_regeneration(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    """The study computed again by a pass that has its own approval, and its evidence beside the
    committed one of the original pass (A.11, 10). What is refused before the pass is refused before
    any of the ceiling is used. Both files are written also when the two passes differ, and that is
    no success. A pass that was cut between its two files is not computed again: its record is made
    from its evidence, which says that it is of this pass (A.12, 6). Until its last file is on the
    disk no other launch has the account (A.13, 7)."""
    which, original = T.PASSES[given.which], given.design / D.STUDY_EVIDENCE
    names = [of_pass(what, which) for what in ("evidence", "comparison")]
    ready = _ready(given, names[1:], original)
    found = original.read_bytes()
    entry, first = allowed(ready.approved, which, found), loaded(found, D.STUDY_EVIDENCE)
    judged(first, ready.manifest, ready.after)            # whole, and of the procedure that runs
    require((first["input"], first["prepared"]) == (
        loaded(ready.prepared, D.STUDY_INPUT)["input"], DP.sha256(ready.prepared)),
        "the evidence of the original pass is of another input")
    require(first["environment"] == T.environment(), f"the original pass was made with "
            f"{first['environment']}, and this is {T.environment()}")
    charged(T.PASSES[0], first)
    account = T.Account(which=which, watch=watch.check)
    with account.alone():                                 # no other launch, and the study is not over
        _unmade(given, names[1:])
        charged(T.PASSES[0], first)
        there = {path.read_bytes() for path in (folder / names[0] for folder in (
            given.design, given.out)) if path.is_file()}
        if there:
            require(len(there) == 1, f"two files of evidence of {which}, which are not the same")
            made, = there
            record = record_of(which, ready.prepared, found, made, entry)
            require(all(record["equal"][part] for part in ("prepared", "source", "environment")),
                    f"the evidence of {which} is of another input, procedure or environment")
            second = loaded(made, names[0])
        else:
            second = _passed(given, ready, account)
            made = DP.canonical(second) + b"\n"
            _publish(account, second, given.out / names[0], made)
            record = record_of(which, ready.prepared, found, made, entry)
        data = DP.canonical(record) + b"\n"
        _publish(account, second, given.out / names[1], data)
    in_agreement(which, record)
    return {"evidence": DP.sha256(made), "comparison": DP.sha256(data),
            "processor-hours": second["processor-hours"], "equal": sorted(record["equal"])}


def _design(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    """The committed run, screen, study input and evidence of stage 2 to the manifest of the final
    run, which is not approved by this. It needs the approval of this study input, as the study, and
    both regenerations of the evidence, committed with their records, approved, and equal to it by
    both readers (A.11, 10; A.12, 5). A study that broke the ceiling, in whichever pass, has none: the
    account is read for the last time, and the manifest written, while no pass can add to it
    (A.13, 7)."""
    data = _handed(given)
    paths = [given.design / name for name in (D.STUDY_INPUT, D.STUDY_EVIDENCE)]
    committed([*paths, *(given.design / name for name in AGAIN), *raw_files(given.run)])
    approved = check_approved(APPROVED, I.STUDY_APPROVED, DP.sha256(paths[0].read_bytes()))
    account = T.Account()
    _not_over(account)
    made = designed(data, given.design, *(path.read_bytes() for path in paths), approved)
    passes = [(which, loaded(path.read_bytes(), path.name)) for which, path in zip(T.PASSES, [
        paths[1], *(given.design / of_pass("evidence", which) for which in T.PASSES[1:])])]
    for which, evidence in passes:                        # and without an account none is begun
        charged(which, evidence)
    I.check_handoff(loaded(made, "the manifest"), given.design, given.run, APPROVED)
    with account.alone():
        _not_over(account)
        for which, evidence in passes:
            charged(which, evidence)
        D.write_once(given.out / "benchmark_screened.json", made)
    return {"manifest": DP.sha256(made), **{k: json.loads(made)["after the screen"][k]
                                            for k in ("planning-relevant", STREAMS)}}


def _open_loop(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    allow, data = _registered(given, solver)
    run = Run(given.out, _protocol(data, given.set), solver, allow=allow)
    with run.alone():
        run.begin()
        return {"open-loop units": len(run.run_open_loop(watch.check))}


def _control(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    _can_solve(solver)
    cases = []
    for index in D.GENERATED[D.DEVELOPMENT].models:
        watch.check()
        cases += open_loop_control(index)
    table = control_table(cases)
    D.write_once(given.out / CONTROL_FILE, DP.canonical({
        "what": "ADR T15, A.10, row 15: the open loop of S1 on the episodes of every development "
                "model, stream 0, from the model and from it without each removable element",
        "looks": list(N.SCHEDULED), "table": table, "cases": cases}) + b"\n")
    return table


def _evaluate(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    """The caller says which mode it is, `--fixture` or the set of `--open`; what the run says of
    itself can only be refused."""
    raw, fixture, reference = given.out / "raw", given.fixture, None
    require(fixture != (given.open is not None),
            "an evaluation needs --open SET, or --fixture for a development run")
    require(not (fixture and given.regeneration), "a regeneration is of a registered set")
    if not fixture:
        data = permit(given.open, given.open, given.benchmark, solver)[1]
        _behind(data, given.open)
    require((raw / "protocol.json").is_file(), "the raw files are not sealed: no protocol.json")
    stated = loaded((raw / "protocol.json").read_bytes(), "protocol.json")
    require(isinstance(stated, dict) and "set" in stated, "protocol.json names no set")
    name = stated["set"]
    require(name not in I.REGISTERED if fixture else name == given.open,
            f"a run on {name} data is not evaluated like this")
    checked = to_evaluate(raw)
    if not fixture:
        asks = any(set(u["arms"]) & set(LIVE) for u in read_line(
            raw / "protocol.json")["units"])
        committed_first(raw, given.open, given.regeneration, Live(
            D.ROOT / manifest_of(data)["live"]["folder"]) if asks else None)
        reference = REFERENCE[given.open] if given.regeneration else None
    open_loop_again(V.RawRun.load(raw, stated_by(checked)), given.open, watch.check)
    check = functools.partial(I.verify, fixture=fixture, policies=given.out / "blobs",
                              benchmark=None if fixture else given.benchmark)
    said: List[Json] = []
    evaluate(raw, lambda place: said.append(check(place)), reference, checked)
    return said[0]


def _reference(given: argparse.Namespace, solver: Solver, watch: L.Watchdog) -> Json:
    require(solver.kind == DP.JULIA_BOUND, "the reference policy is one of the pinned solver")
    _can_solve(solver)
    policy, compared = reference(solver)
    D.write_once(given.out / "reference_policy.json", policy)
    D.write_once(given.out / "reference_comparison.json", DP.canonical(compared) + b"\n")
    return {k: compared[k] for k in ("reference policy", "frozen policy")}


COMMANDS: Mapping[str, Tuple[Callable[[argparse.Namespace, Solver, L.Watchdog], Json], str]] = {
    "development": (_development, "a small run on development data, offline arms"),
    "reference": (_reference, "decision 8: the bound policy of the true model"),
    "collect": (_collect, "the live pass of a registered set: answers and ledger"),
    "replay": (_replay, "every arm of a registered set, from the stored answers: the raw files"),
    "screen": (_screen, "15.3 on validation data: the rows of the starts and their header"),
    "study-input": (_study_input, "13.7: the input of the study, from the committed validation run "
                                  "and screen; it runs nothing"),
    "study": (_study, "13.5 to 13.7: stage 2 and the power study on their approved input"),
    "study-regeneration": (_study_regeneration, "A.11, 10: the study computed again, and compared "
                                                "with the committed evidence"),
    "design": (_design, "15.6: the manifest after the screen, from committed files; it runs nothing"),
    "open-loop": (_open_loop, "the open-loop units of a registered set"),
    "open-loop-control": (_control, "A.10, 15: the open loop with known errors, on development "
                                    "models"),
    "evaluate": (_evaluate, "the metrics of a finished run, and the verifier")}
#: Those that start no solver and work under the limit of a worker (A.19).
LIMITED = ("study-input", "evaluate")


def parsed(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t15_runs")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, text) in COMMANDS.items():
        p = commands.add_parser(name, help=text)
        p.add_argument("--out", type=Path, required=True, metavar="DIR")
        p.add_argument("--solver", choices=("julia", "qmdp"), default="julia")
        p.add_argument("--workers", type=int, default=0)
        if name == "development":
            p.add_argument("--domain", choices=(D.JAM, D.WEDGE), default=D.JAM)
            for flag, number in (("--starts", 3), ("--streams", 1), ("--horizon", 40),
                                 ("--episodes", 20), ("--open-loop", 0)):
                p.add_argument(flag, type=int, default=number)
            p.add_argument("--benchmark", type=Path, metavar="FILE")
            continue
        if name in ("reference", "open-loop-control"):
            continue
        if name in ("study-input", "study", "study-regeneration", "design"):
            p.add_argument("--benchmark", type=Path, metavar="FILE", default=D.MANIFEST)
            p.add_argument("--design", type=Path, metavar="DIR", default=D.DESIGN,
                           help="the committed files of the screen, and then of the study")
            p.add_argument("--run", type=Path, metavar="DIR", default=D.VALIDATION_RUN,
                           help="the committed raw files of the validation run")
            if name == "study-input":
                p.add_argument("--policies", type=Path, metavar="DIR", required=True,
                               help="the policy files of the validation run")
            if name == "study-regeneration":
                p.add_argument("--pass", dest="which", type=int, choices=(1, 2), required=True,
                               help="which of the two regenerations; each has its approval")
            continue
        p.add_argument("--open", choices=I.REGISTERED, help="the set that is to be opened")
        p.add_argument("--benchmark", type=Path, metavar="FILE")
        if name == "evaluate":
            p.add_argument("--fixture", action="store_true", help="a development run: no verdict")
            p.add_argument("--regeneration", action="store_true",
                           help="a registered run made again: its committed results are the reference")
        else:
            p.add_argument("--set", choices=I.REGISTERED, required=True)
        if name in ("collect", "replay"):
            p.add_argument("--team", type=int, default=TEAM, help="the units that a worker holds")
        if name == "replay":
            p.add_argument("--order", choices=(PRESENT, BESIDE), default=PRESENT,
                           help="whether the solver works beside the workers (A.19)")
        if name == "collect":
            p.add_argument("--approval", help="the name of the approved live budget")
            p.add_argument("--meanwhile", type=Path, metavar="DIR",
                           help="the folder of the replay, whose offline units run in a pause")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    given = parsed(argv)
    solver, watch = julia() if given.solver == "julia" else qmdp(), L.Watchdog()
    with limited() if given.command in LIMITED else contextlib.nullcontext(), watch.looking():
        said = COMMANDS[given.command][0](given, solver, watch)
    print(json.dumps(said, indent=1))
    sys.stderr.write(json.dumps({"memory": watch.peaks()}) + "\n")


if __name__ == "__main__":
    from tests import t15_runs                            # one copy of the classes, as in a worker
    t15_runs.main()
