"""T15 S8: `tests.t15_runs`, the arms, the live protocol and the runner (ADR T15, decisions 15.3 to
15.6 and 16; subtask S8, criteria 4 to 8, 10 and 11).

Development data, generated models of no registered set, a stub in the place of the provider and
the policies of the tests. `setUpModule` puts a guard under the whole module: a seed or a model of a
closed set, and a registered analysis stream, raise `Fired`. `MAAOS_T15_FULL=1` adds longer runs,
`MAAOS_JULIA=1` the pinned solver.
"""
from __future__ import annotations

import collections
import argparse
import contextlib
import dataclasses
import functools
import gzip
import hashlib
import itertools
import io
import json
import multiprocessing
import os
import platform
import random
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple
from unittest import mock

from pomdp import anytime as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import hybrid_r1 as R1
from pomdp import learn as K
from pomdp import order_c
from pomdp import patch as P
from pomdp import score
from pomdp import session as N
from pomdp import store as S
from pomdp.candidates import candidates
from pomdp.fit import fitted_domain
from pomdp.generation import accept
from pomdp.policy import AlphaVectorPolicy
from pomdp.repair import RepairRequest, repair_messages_of, repair_prompt_hash
from pomdp.score import AttemptEpisode
from tests import t9_live
from tests import t12_corpus as C
from tests import t14_runs
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_runs as R
from tests import t15_stats as T
from tests.t13_data import GeneratedModel, SetClosed, _Sampler
from tests.t13_injections import removals
from tests.t8_data import SETUPS
from tests.test_t14_hybrid_r1 import all_go_out, deletion, with_reset
from tests.test_t14_proposals import as_written
from tests.test_t15_loop import MonitorFails, PlannerFails
from tests.test_t15_screen import coded, files_of, snapshot, source_now, whole_rows
from tests.test_t15_stats import evidence_with
from tests.test_t14_search import GARBAGE, as_text, document_of, written_back

Json = Dict[str, Any]
#: The name of the implementation that this process has loaded.
CODE = R.running_code()
FULL = os.environ.get("MAAOS_T15_FULL") == "1"


# ── the guard ───────────────────────────────────────────────────────────────────────────────
class Fired(AssertionError):
    """Something of a closed set was about to be used."""


def closed_seed(seed: int) -> bool:
    """In a block of validation or of Final A, the explorer's offset included."""
    return seed < 200_000_000 and 30_000_000 <= seed % 100_000_000 < 80_000_000


def guarded(function: Callable[..., Any], closed: Callable[..., bool]) -> Callable[..., Any]:
    def call(*given: Any, **named: Any) -> Any:
        if closed(*given, **named):
            raise Fired(f"{getattr(function, '__name__', function)}{given}{named}")
        return function(*given, **named)
    return call


def setUpModule() -> None:
    seeds = D._seed

    def of_closed_set(index: int, *_: Any, **__: Any) -> bool:
        return 500 <= index < 540 or 600 <= index < 700

    def put(target: Any, name: str, closed: Callable[..., bool]) -> None:
        patched = mock.patch.object(target, name, guarded(getattr(target, name), closed))
        patched.start()
        unittest.addModuleCleanup(patched.stop)
    put(D, "_seed", lambda *given: closed_seed(seeds(*given)))
    put(D, "generated_seed", of_closed_set)
    put(D, "generated_document", of_closed_set)
    for module in (D, L):
        put(module, "run_episode", lambda *_, **named: closed_seed(named["seed"]))
    put(T, "analysis_stream", lambda item, data=D.FINAL: data in I.REGISTERED)
    # no test needs a disk that survives a power cut; the order of the writes is tested apart
    quick = mock.patch("os.fsync", lambda _: None)
    quick.start()
    unittest.addModuleCleanup(quick.stop)
    # no test may touch the account of a real budget
    place = tempfile.TemporaryDirectory(prefix="t15-accounts-")
    unittest.addModuleCleanup(place.cleanup)
    accounts = mock.patch.object(R, "ACCOUNTS", Path(place.name))
    accounts.start()
    unittest.addModuleCleanup(accounts.stop)
    # one model is solved once in the module: the policy is a function of the tables
    one = functools.lru_cache(maxsize=None)(lambda tables: solve([tables], b"")[0])
    solve = R._qmdp_batch
    known = mock.patch.object(R, "_qmdp_batch", lambda tables, _: [one(t) for t in tables])
    known.start()
    unittest.addModuleCleanup(known.stop)
    # the tests can run under a limit on the address space, which the pinned solver may not have
    free = mock.patch.object(R, "address_limit", lambda: None)
    free.start()
    unittest.addModuleCleanup(free.stop)


class Case(unittest.TestCase):

    def setUp(self) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-runs-")
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)


# ── starts, evidence and a provider ─────────────────────────────────────────────────────────
JAM = {s.id: s for s in D.jam_starts()}
WEDGE = {s.id: s for s in D.regression()}
#: A start whose head a record contradicts from the first look on, until it is changed.
WRONG = "R1:Goto/outcome:agent=A"
#: One where the historical order takes steps at 10 and again at 30 explorer episodes, the later
#: ones on a case that the first look made.
TWICE = "R2:ClearJam:+:at(agent,place)"


@functools.lru_cache(maxsize=None)
def explored(name: str, n: int, place: int = 400) -> Tuple[Any, ...]:
    """The first n explorer episodes of a development start."""
    start = JAM.get(name) or WEDGE[name]
    return D.explore(SETUPS[start.domain], start.document,
                     [D.learning_seed(D.DEVELOPMENT, place, e) for e in range(n)]).episodes


def attempt(record: Any, error: Optional[str] = None) -> None:
    record.attempts.append({"attempt": len(record.attempts), "seconds": 1.5, "error": error})


class Provider:
    """A stand-in for `t9_live.LiveRepairWriter`. `say(request, n)` gives the text of its n-th
    call; None fails every attempt of the cycle, and an exception is raised as it is. A call while
    another one is in flight fails the test."""

    def __init__(self, say: Callable[[Any, int], Any]) -> None:
        self.say = say
        self.records: List[Any] = []
        self.samples: List[int] = []
        self.attempts = 0
        self._flight = False

    def complete(self, request: Any, sample: int, /) -> str:
        assert not self._flight, "two requests in flight"
        self._flight = True
        try:
            return self._answer(request, sample)
        finally:
            self._flight = False

    def _answer(self, request: Any, sample: int) -> str:
        record = t9_live.CallRecord(repair_prompt_hash(request), "repair", sample, "stub", {})
        self.records.append(record)
        self.samples.append(sample)
        said = self.say(request, len(self.records) - 1)
        if said is None:
            for _ in range(3):
                self.attempts += 1
                attempt(record, "ConnectionError: account someone@example.org")
            raise t9_live.TransportError(record)
        self.attempts += 1
        attempt(record)
        if isinstance(said, BaseException):
            record.raw_completion = "a reply"
            raise said
        record.raw_completion = record.answer = said
        record.prompt_tokens, record.completion_tokens = 7, len(said)
        record.finish_reason, record.cut = "stop", False
        return str(said)


def repaired(request: Any, n: int = 0) -> str:
    """A function of the request alone. On the document of a start: the answer that undoes its
    removal. On another one: `drawn`."""
    doc = document_of(request)
    if any(doc == s.document for s in JAM.values()):
        patch = written_back(D.true_start(D.JAM).document, doc)
        return as_text([patch] if patch else [])
    return drawn(request)


def drawn(request: Any) -> str:
    """An alternative that cannot be read, and two candidates drawn by the digest of the
    request."""
    lineage = P.open_lineage(document_of(request))
    rng = random.Random(repair_prompt_hash(request))
    return as_text([[{"op": "replace_skill"}], *(
        as_written(c, lineage, rng) for c in rng.sample(list(candidates(lineage)), 2))])


def nothing(request: Any, n: int = 0) -> str:
    return as_text([])


# ── 1. the arms ─────────────────────────────────────────────────────────────────────────────
class TestArms(Case):

    #: arm: (rule, shares of the sweep and of the proposals, event looks, explores, asks)
    TABLE = {
        "START": (None, (1, 0), False, True, False),
        "P": ("refit_only", (1, 0), False, True, False),
        "S0": ("look_s0", (1, 0), True, True, False),
        "S1": ("look", (1, 0), True, True, False),
        "S1h": ("look", (F(1, 2), 0), True, True, False),
        "L": ("look_l", (F(1, 2), F(1, 2)), True, True, True),
        "H0": ("look_h0", (F(1, 2), F(1, 2)), True, True, True),
        "H1": ("look", (F(1, 2), F(1, 2)), True, True, True),
        "T": (None, (1, 0), False, True, False),
        "P-nx": ("refit_only", (1, 0), False, False, False),
        "S1-nx": ("look", (1, 0), True, False, False),
        "S0-100": ("look_s0_100", (1, 0), True, True, False),
        "S0-1000": ("look_s0_1000", (1, 0), True, True, False),
        "S0-10000": ("look_s0_10000", (1, 0), True, True, False)}

    @staticmethod
    def row(name: str) -> Tuple[Any, ...]:
        how = R.ARMS[name]
        a = how.arm
        return (None if a.rule is None else getattr(a.rule, "__qualname__"),
                (a.shares.sweep, a.shares.proposals), a.event_looks, a.explore,
                how.asks is not None)

    def test_the_table_of_15_4(self) -> None:
        self.assertEqual({name: self.row(name) for name in R.ARMS}, self.TABLE)
        self.assertEqual(set(R.ARMS), {*D.ARMS, *D.CONTRAST, *D.FACTORS})
        self.assertEqual(set(R.LIVE), set(I.LIVE))
        self.assertEqual({a for a, how in R.ARMS.items() if how.true}, {"T"})
        self.assertTrue(all(name == how.arm.name for name, how in R.ARMS.items()))

    def test_two_arms_differ_in_what_15_4_says(self) -> None:
        """"What differs", as the fields of `TABLE` by position."""
        rule, shares, events, explore, asks = range(5)
        for x, y, what in (
                ("S1", "P", {rule, events}), ("H1", "S1h", {shares, asks}), ("S1h", "S1", {shares}),
                ("H1", "S1", {shares, asks}), ("P-nx", "P", {explore}), ("S1-nx", "S1", {explore}),
                ("S0-100", "S0", {rule}), ("S0-1000", "S0", {rule}), ("S0-10000", "S0", {rule}),
                ("H0", "L", {rule})):
            with self.subTest(f"{x} against {y}"):
                self.assertEqual({i for i, (a, b) in enumerate(zip(self.row(x), self.row(y)))
                                  if a != b}, what)
        self.assertEqual(R.ARMS["H1"].arm.shares.sweep, R.ARMS["S1h"].arm.shares.sweep)
        self.assertEqual({R.ARMS[a].asks for a in R.LIVE},
                         {R.first_valid, R.hybrid, R.alternatives})

    def test_a_rule_has_a_name_of_its_own(self) -> None:
        """The session stores the name of its rule, so a rule is no lambda and no closure."""
        rules = {how.arm.rule for how in R.ARMS.values() if how.arm.rule is not None}
        names = {getattr(r, "__qualname__") for r in rules}
        self.assertEqual(len(names), len(rules))
        self.assertTrue(all(name.isidentifier() for name in names))

    def test_the_arm_t_deploys_the_committed_true_model(self) -> None:
        for domain in (D.JAM, D.WEDGE):
            data = D.true_bytes(domain)
            stated = {p["name"]: F(p["value"]) for p in json.loads(data)["domain"]["parameters"]}
            self.assertEqual(DP.true_values(data).by_name(), stated)


# ── 2. the historical rules ─────────────────────────────────────────────────────────────────
Rule = Callable[..., H.Transaction]


class Searched(NamedTuple):
    """A look of a historical rule, and the calls of a learner in it: its module, the document, the
    evidence, the factor and what it found."""
    bench: H.Bench
    unit: H.Unit
    history: A.History
    made: H.Transaction
    calls: List[Tuple[str, Json, Any, int, Any]]


@functools.lru_cache(maxsize=None)
def looks(name: str, rule: Rule, ends: Tuple[int, ...]) -> Tuple[Searched, ...]:
    """The looks of a rule on one stream of explorer episodes, each published."""
    episodes, out = explored(name, max(ends)), []
    bench = H.Bench((JAM.get(name) or WEDGE[name]).document)
    unit = H.Unit.opened(A.S1)
    for number, end in enumerate(ends):
        history = A.History(bench.start, episodes[:end])
        calls: List[Any] = []

        def noting(module: Any) -> Any:
            real = module.learn

            def learn(document: Json, evidence: Any, *given: Any, factor: int) -> Any:
                found = real(document, evidence, *given, factor=factor)
                calls.append((module.__name__, document, evidence, factor, found))
                return found
            return mock.patch.object(module, "learn", learn)
        with noting(K), noting(order_c):
            t = rule(bench, unit, history, number)
        out.append(Searched(bench, unit, history, t, calls))
        unit = H.publish(bench, unit, t)
    return tuple(out)


class TestHistoricalRules(Case):

    def test_a_look_is_the_search_from_the_head(self) -> None:
        """At every look the document is the one the learner gives from the head on all evidence,
        byte for byte, at each of the four factors; at 19 the learner is that of T13."""
        for rule, module, factor, ends in (
                (R.look_s0, K, 19, (10, 30)), (R.look_s0_100, order_c, 100, (10,)),
                (R.look_s0_1000, order_c, 1_000, (10,)), (R.look_s0_10000, order_c, 10_000, (10,))):
            for x in looks(TWICE, rule, ends):
                (name, document, evidence, stated, found), = x.calls
                self.assertEqual((name, stated), (module.__name__, factor))
                self.assertEqual(document, x.bench.project(x.unit.log).document())
                self.assertEqual(evidence.episodes, x.history.segment(0).episodes)
                self.assertEqual(x.made.projection.text, found.lineage.text)
        steps = [sum(e.kind == H.CHANGE for e in x.made.events) for x in looks(
            TWICE, R.look_s0, (10, 30))]
        self.assertEqual(steps, [2, 2])                              # the second look goes on

    def test_the_steps_are_carried_to_the_ids_of_the_head(self) -> None:
        """The second look searches a fresh lineage of the head, whose cases have other names than
        those of the log, and its steps name them."""
        *_, (bench, unit, _, t, _) = looks(TWICE, R.look_s0, (10, 30))

        def ids(lineage: P.Lineage) -> Set[str]:
            return {case for node in lineage.nodes() for case in lineage.ids(node)}
        head = bench.project(unit.log).lineage
        fresh = P.open_lineage(head.document())
        self.assertNotEqual(head.live, fresh.live)
        named = {getattr(op, f, None) for e in t.events for op in e.operations for f in R.CASES}
        self.assertTrue(named & (ids(head) - ids(fresh)))
        self.assertFalse(named & (ids(fresh) - ids(head)))

    def test_the_form_of_the_transaction(self) -> None:
        for _, unit, history, t, _ in looks(TWICE, R.look_s0, (10, 30)):
            changes, statuses = t.events[::2], t.events[1::2]
            self.assertTrue(all((e.kind, e.category) == (H.CHANGE, "historical") for e in changes))
            self.assertEqual([(e.kind, e.status, e.refers) for e in statuses],
                             [(H.STATUS, H.PERMANENT, c.number) for c in changes])
            self.assertEqual([e.number for e in t.log], list(range(len(t.log))))
            self.assertEqual({e.boundary for e in t.events}, {history.end})
            self.assertEqual((t.boundary, t.segment_closed, t.closures, t.ledgers),
                             (0, False, (), unit.ledgers))
            self.assertEqual(len(json.loads(t.audit)["steps"]), len(changes))

    def test_a_document_that_no_step_explains_stays_unresolved(self) -> None:
        last = looks("R3:Enter:arrived:-:at(agent,*)", R.look_s0, (10, 20))[-1]
        self.assertEqual(last.made.status, H.UNRESOLVED)

    def test_the_log_has_to_give_the_document_of_the_search(self) -> None:
        bench = H.Bench(JAM[WRONG].document)
        history = A.History(bench.start, explored(WRONG, 10))
        lineage = P.open_lineage(JAM[WRONG].document)
        step = K.learn(JAM[WRONG].document, history.segment(0), "x", factor=19).steps[0]
        with self.assertRaisesRegex(R.Refused, "does not give the document"):
            R.historical(bench, H.Unit.opened(A.S1), history, 0, R.Found.of(
                [step.patch.operations], "x", lineage), H.Unit.opened(A.S1).ledgers, False)
        with self.assertRaisesRegex(R.Refused, "another document"):
            R.carried(step.patch.operations, lineage, P.open_lineage(JAM[TWICE].document))


# ── 3. the ledger, the answers and the sender ───────────────────────────────────────────────
def question(unit: int, n: int, arm: str = "H1", end: int = 10, round_: int = 0) -> R.Question:
    """The n-th made-up request, which no episode is behind."""
    return R.Question(unit, arm, end, round_, RepairRequest("i", "n", "m", "a", "e", "f", str(n)))


class Clock:
    """A clock that only sleeping moves."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: List[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class Cut(BaseException):
    """The process dies here."""


#: What the tests approve: 4 dollars for a million prompt tokens, 20 for a million tokens of an
#: answer; an attempt costs 0.76 at most. The requests of the starts have up to 20,000 bytes.
AUTHORIZED: Json = {
    "approval": "test-1", "protocol": "0" * 64, "folder": "live", "logical requests": 5_376,
    "provider attempts": 16_137, "pauses": 3, "US dollars at most": "12.5",
    "US dollars for a million prompt tokens": "4",
    "US dollars for a million completion tokens": "20",
    "prompt tokens of an attempt at most": 24_000,
    "completion tokens of an attempt at most": 32_768,
    "template tokens of an attempt at most": 500, "set": "development", "benchmark": None}
MOST_OF_AN_ATTEMPT = F(24_000 * 4 + 32_768 * 20, 10 ** 6)


class TestSending(Case):

    def sender(self, provider: Provider, folder: str = "live", most: int = R.MOST_REQUESTS,
               account: Optional[Json] = None, **given: Any) -> R.Sender:
        """A sender on the files of a folder, as a new process opens them. `account`: an
        authorization, whose account is beside the folder."""
        self.clock = Clock()
        kept = None if account is None else R.Account(self.root / f"{folder}-account", account)
        return R.Sender(provider, R.Ledger(self.root / folder / "ledger.jsonl", most, "", kept),
                        R.Answers(self.root / folder / "answers"), clock=self.clock,
                        sleep=self.clock.sleep, **given)

    def events(self, folder: str = "live") -> List[Json]:
        return list(S.Journal(self.root / folder / "ledger.jsonl").read())

    def test_an_answer_is_stored_and_not_asked_again(self) -> None:
        provider = Provider(nothing)
        x = self.sender(provider)
        line = x.ask(question(3, 0, end=20, round_=1))
        self.assertEqual({k: line[k] for k in (
            "unit", "arm", "end", "round", "kind", "sample", "answer", "completion", "cycles",
            "tokens", "finish", "cut")}, {
                "unit": 3, "arm": "H1", "end": 20, "round": 1, "kind": "request", "sample": 3,
                "answer": as_text([]), "completion": as_text([]), "cycles": 1,
                "tokens": [7, len(as_text([]))], "finish": "stop", "cut": False})
        self.assertEqual(line["attempts"], [{"cycle": 1, "attempt": 0, "seconds": 1.5,
                                             "error": None}])
        self.assertEqual(x.ask(question(3, 0, arm="L")), line)      # another arm of the unit
        again = self.sender(provider)
        self.assertEqual(again.ask(question(3, 0)), line)
        self.assertEqual((provider.samples, self.clock.slept), ([3], []))
        self.assertEqual([(e["event"], e.get("arm"), e.get("end")) for e in self.events()], [
            ("sent", "H1", 20), ("cycle", None, None), ("shared", "L", 10), ("shared", "H1", 10)])

    def test_the_budgets_left_are_logged_with_every_request(self) -> None:
        x = self.sender(Provider(lambda request, n: None if n == 0 else GARBAGE), most=10)
        x.ask(question(0, 0))
        x.ask(question(0, 1, round_=2))
        self.assertEqual([e["left"] for e in self.events() if e["event"] == "sent"], [
            {"rounds": 2, "requests": 9, "attempts": 39 - 3},
            {"rounds": 2, "requests": 9, "attempts": 39 - 6},
            {"rounds": 0, "requests": 8, "attempts": 39 - 3 - 1 - 3}])

    def test_an_empty_or_a_cut_text_is_an_answer(self) -> None:
        for text in ("", '{"diagnosis": ["The mo', "lone \ud83d half"):
            with self.subTest(text=text):
                provider = Provider(lambda request, n: text)
                x = self.sender(provider, f"live-{len(text)}")
                line = x.ask(question(0, 0))
                self.assertEqual(line["answer"].encode("utf-8"),
                                 text.encode("utf-8", "backslashreplace"))
                self.assertEqual((provider.attempts, x.ledger.pauses), (1, 0))
                self.assertEqual(x.ledger.counts()["attempts known to be billed"], 1)

    def test_a_failed_cycle_is_followed_by_a_pause_and_one_more(self) -> None:
        provider = Provider(lambda request, n: None if n in (0, 2, 3) else GARBAGE)
        x = self.sender(provider)
        self.assertEqual(x.ask(question(0, 0))["answer"], GARBAGE)
        self.assertEqual(sum(self.clock.slept), 1_800)
        line = x.ask(question(0, 1))
        self.assertEqual((line["answer"], line["completion"], line["cycles"]), (None, None, 2))
        self.assertEqual([(a["cycle"], a["attempt"]) for a in line["attempts"]],
                         [(c, i) for c in (1, 2) for i in range(3)])
        self.assertEqual([e["event"] for e in self.events()], [
            "sent", "cycle", "pause", "resumed", "sent", "cycle"] * 2)
        self.assertEqual(x.ledger.counts(), {
            "logical requests": 2, "provider attempts": 3 + 1 + 6,
            "attempts known to be billed": 1, "attempts whose billing is not known": 3 + 6,
            "pauses": 2, "interrupted cycles": 0})
        self.assertEqual(x.ledger.attempts, provider.attempts)

    def test_the_ledger_names_the_arms_that_an_outage_hit(self) -> None:
        """Every pause and second cycle with its unit and arm, and every other arm of the unit that
        makes the same request, whatever became of it; once each, also after a restart. The outages
        are the requests that had a failed cycle."""
        provider = Provider(lambda request, n: None if n in (0, 2, 3) else GARBAGE)
        x = self.sender(provider)
        for n, arms in ((0, ("L", "H1", "L")), (1, ("H0", "L")), (2, ("L", "H1"))):
            for arm in arms:
                x.ask(question(0, n, arm))
        x = self.sender(provider)
        x.ask(question(0, 0, "H1"))
        x.ask(question(0, 1, "H1"))
        self.assertEqual([(e["event"], e["arm"]) for e in self.events() if "arm" in e], [
            ("sent", "L"), ("pause", "L"), ("sent", "L"), ("shared", "H1"),
            ("sent", "H0"), ("pause", "H0"), ("sent", "H0"), ("shared", "L"), ("sent", "L"),
            ("shared", "H1"), ("shared", "H1")])
        self.assertEqual([e["request"] for e in self.events()[-2:]],
                         [question(0, n).sha256 for n in (2, 1)])
        self.assertEqual(x.ledger.outages(), [
            {"unit": 0, "request": question(0, n).sha256, "arms": arms, "pause": n + 1,
             "cycles": 2, "answered": n == 0}
            for n, arms in ((0, ["L", "H1"]), (1, ["H0", "L", "H1"]))])
        self.assertEqual(provider.attempts, x.ledger.attempts)

    def test_after_the_third_pause_a_failed_cycle_is_the_last(self) -> None:
        provider = Provider(lambda request, n: None)
        x = self.sender(provider)
        for n in range(5):
            self.assertIsNone(x.ask(question(n, n))["answer"])
        self.assertEqual([R.spent(x.answers.find(question(n, n)) or {}) for n in range(5)],
                         [6, 6, 6, 3, 3])
        self.assertEqual((x.ledger.pauses, sum(self.clock.slept)), (3, 3 * 1_800))
        self.assertEqual(provider.attempts, 6 * 3 + 3 * 2)

    def test_a_provider_that_always_fails_stays_under_the_ceiling(self) -> None:
        """Criterion 5: every logical request of the ceiling, no attempt beyond 16,137, and a
        further request is not sent."""
        provider = Provider(lambda request, n: None)
        with mock.patch("pomdp.store.os.fsync", lambda _: None):
            x = self.sender(provider)
            for n in range(R.MOST_REQUESTS):
                self.assertIsNone(x.ask(question(n % 700, n))["answer"])
            self.assertEqual(provider.attempts, 16_137)
            self.assertEqual(x.ledger.counts(), {
                "logical requests": 5_376, "provider attempts": 16_137,
                "attempts known to be billed": 0, "attempts whose billing is not known": 16_137,
                "pauses": 3, "interrupted cycles": 0})
            with self.assertRaises(R.CeilingReached):
                x.ask(question(0, R.MOST_REQUESTS))
        self.assertEqual(provider.attempts, 16_137)
        self.assertEqual(self.events()[-1]["reason"], "ceiling")
        self.assertEqual((I.MOST_REQUESTS, I.MOST_ATTEMPTS), (R.MOST_REQUESTS, R.attempts_for(
            R.MOST_REQUESTS)))

    def test_the_ceilings_stop_a_run_before_anything_is_sent(self) -> None:
        provider = Provider(nothing)
        x = self.sender(provider, most=2)
        for n in range(2):
            x.ask(question(0, n))
        self.assertEqual(x.ask(question(0, 1))["answer"], nothing(None))
        with self.assertRaises(R.CeilingReached):
            x.ask(question(1, 7))
        self.assertEqual(self.events()[-1]["what"], ["requests"])
        with self.assertRaisesRegex(R.CeilingReached, "not continued"):      # a new process
            self.sender(provider, most=2)
        self.assertEqual(len(provider.records), 2)
        # the attempts alone: interrupted cycles count in full, and three are reserved
        ledger = R.Ledger(self.root / "attempts.jsonl", 1)
        with mock.patch.object(R, "attempts_for", lambda requests: 2):
            y = R.Sender(provider, ledger, R.Answers(self.root / "none"))
            with self.assertRaises(R.CeilingReached):
                y.ask(question(0, 0))
        self.assertEqual(len(provider.records), 2)

    def test_a_defect_of_the_binding_ends_the_run(self) -> None:
        """It is stored with what came back, and the run is not continued: the request may have
        had an answer."""
        provider = Provider(lambda request, n: t9_live.LayoutMismatch("2 LM calls: someone@x.org"))
        with self.assertRaisesRegex(R.Defect, "unit 4, H1: LayoutMismatch"):
            self.sender(provider).ask(question(4, 0))
        last = self.events()[-1]
        self.assertEqual((last["event"], last["reason"], last["unit"], last["completion"],
                          last["attempts"]), ("stopped", "defect", 4, "a reply", 1))
        self.assertEqual(last["error"], {"type": "LayoutMismatch", "kind": "layout",
                                         "status": None})
        with self.assertRaisesRegex(R.Refused, "not continued"):
            self.sender(Provider(nothing))
        self.assertFalse((self.root / "live" / "answers").exists())

    def test_a_binding_that_does_not_record_its_call_is_a_defect(self) -> None:
        class Silent(Provider):
            def complete(self, request: Any, sample: int, /) -> str:
                return GARBAGE
        with self.assertRaisesRegex(R.Defect, "did not record"):
            self.sender(Silent(nothing)).ask(question(0, 0))

    def test_no_file_has_the_text_of_an_error(self) -> None:
        x = self.sender(Provider(lambda request, n: None if n < 6 else RuntimeError("me@x.org")))
        for n in range(3):
            x.ask(question(0, n))
        with self.assertRaises(R.Defect):
            x.ask(question(0, 3))
        for path in (self.root / "live").rglob("*.jsonl"):
            self.assertNotIn(b"@", path.read_bytes())
        self.assertIn(b"ConnectionError", (self.root / "live" / "ledger.jsonl").read_bytes())

    def test_requests_are_serial(self) -> None:
        """A second request while one is in flight is refused, also one from the work of a pause."""
        x: Any = None

        def say(request: Any, n: int) -> Any:
            with self.assertRaises(R.Overlap):
                x.ask(question(1, 1))
            return None if n == 0 else GARBAGE

        def meanwhile(left: Callable[[], float]) -> None:
            with self.assertRaises(R.Overlap):
                x.ask(question(1, 2))
        x = self.sender(Provider(say), meanwhile=meanwhile)
        self.assertEqual(x.ask(question(0, 0))["answer"], GARBAGE)
        self.assertEqual(x.ledger.counts()["logical requests"], 1)

    def test_a_pause_ends_when_its_work_is_done_and_the_time_is_over(self) -> None:
        for work, slept in ((0, 1_800), (700, 1_100), (5_000, 0)):
            left_: List[float] = []

            def meanwhile(left: Callable[[], float]) -> None:
                left_.append(left())
                self.clock.now += work
            held: List[bool] = []
            x = self.sender(Provider(lambda request, n: None if n == 0 else ""), f"live-{work}",
                            meanwhile=meanwhile, hold=held.append)
            x.ask(question(0, 0))
            self.assertEqual((left_, sum(self.clock.slept), held), ([1_800], slept, [True, False]))

    # interruptions
    def script(self, request: Any, n: int) -> Any:
        """By the request, so that a second process sees the same provider: 0 answers, 1 needs a
        second cycle, 2 never answers, 3 answers."""
        which = request.history
        first = self.seen.setdefault(which, 0) == 0
        self.seen[which] += 1
        return {"0": GARBAGE, "1": None if first else GARBAGE, "2": None, "3": ""}[which]

    def test_an_interruption_at_every_write_and_a_restart(self) -> None:
        """The process dies before, in the middle of or right after every line of the ledger and of
        the answers. The next one asks for nothing that has an answer, counts the interrupted cycle
        in full, and no count goes back."""
        every = [question(n // 2, n) for n in range(4)]
        real = S.Journal.append

        def dying(at: int, when: str) -> Any:
            count = iter(range(1_000))

            def append(journal: S.Journal, record: Any) -> None:
                if next(count) == at:
                    whole = journal.path.stat().st_size if journal.path.is_file() else 0
                    if when != "before":
                        real(journal, record)
                    if when == "torn":
                        os.truncate(journal.path, (whole + journal.path.stat().st_size) // 2)
                    raise Cut
                real(journal, record)
            return append
        self.seen: Dict[str, int] = {}
        whole = self.sender(Provider(self.script), "whole", account=AUTHORIZED)
        for q in every:
            whole.ask(q)
        self.assertEqual(len(self.events("whole")), 16)
        # with an account every event is written twice
        cases = [(None, at, when) for at in range(16 + 4) for when in ("before", "torn", "after")]
        cases += [(AUTHORIZED, at, when) for at in range(2 * 16 + 4)
                  for when in ("before", "torn", "after")]
        for account, at, when in cases:
                with self.subTest(at=at, when=when, account=account is not None):
                    name, self.seen = f"cut-{at}-{when}-{account is not None}", {}
                    provider = Provider(self.script)
                    with mock.patch.object(S.Journal, "append", dying(at, when)), \
                            self.assertRaises(Cut):
                        x = self.sender(provider, name, account=account)
                        for q in every:
                            x.ask(q)
                    kept = None if account is None else R.Account(
                        self.root / f"{name}-account", account)
                    before = R.Ledger(self.root / name / "ledger.jsonl", account=kept)
                    counted, lost = before.counts(), before.open is not None
                    self.assertGreaterEqual(before.attempts, provider.attempts)
                    aside = sum(before.cost())
                    stored = R.Answers(self.root / name / "answers")
                    had = {n for n, q in enumerate(every) if stored.find(q) is not None}
                    calls = len(provider.records)
                    x = self.sender(provider, name, account=account)
                    now = x.ledger.counts()
                    self.assertTrue(all(now[k] >= counted[k] for k in counted if k not in (
                        "US dollars", "attempts whose billing is not known")), (counted, now))
                    self.assertEqual(sum(x.ledger.cost()), aside)
                    self.assertEqual(now["interrupted cycles"], lost)
                    lines = [x.ask(q) for q in every]
                    asked = [r.request_sha256 for r in provider.records[calls:]]
                    self.assertFalse({every[n].sha256 for n in had} & set(asked))
                    self.assertGreaterEqual(x.ledger.attempts, provider.attempts)
                    self.assertLessEqual(x.ledger.pauses, 3)
                    self.assertTrue(all(len(c) <= 2 for c in x.ledger.cycles.values()))
                    self.assertEqual([lines[n]["answer"] for n in (0, 3)], [GARBAGE, ""])
                    self.assertIsNone(lines[2]["answer"])
                    R.agree(x.ledger, x.answers)
                    self.assertEqual(self.sender(provider, name, account=account
                                                 ).ledger.counts(), x.ledger.counts())
                    if kept is not None:
                        self.assertEqual(list(kept.events()), self.events(name))

    def test_a_cycle_that_was_interrupted_after_its_answer_is_billed(self) -> None:
        """A cut before the answer is stored loses what the provider may have billed: the count is
        a lower bound, and the interrupted cycle says so."""
        real = S.Journal.append
        for place, due in (("ledger", 1), ("unit_0", 0)):
            seen = [0]

            def append(journal: S.Journal, record: Any, place: str = place,
                       seen: List[int] = seen) -> None:
                if journal.path.stem == place:
                    seen[0] += 1
                    if seen[0] == (2 if place == "ledger" else 1):
                        raise Cut
                real(journal, record)
            provider = Provider(lambda request, n: GARBAGE)
            with mock.patch.object(S.Journal, "append", append), self.assertRaises(Cut):
                self.sender(provider, place).ask(question(0, 0))
            counts = self.sender(provider, place).ledger.counts()
            self.assertEqual((counts["attempts known to be billed"],
                              counts["attempts whose billing is not known"],
                              counts["interrupted cycles"], len(provider.records)),
                             (due, 3 - due, 1, 1))

    def test_an_interrupted_pause_is_waited_again_and_counted_once(self) -> None:
        def cut(left: Callable[[], float]) -> None:
            raise Cut
        provider = Provider(lambda request, n: None if n == 0 else GARBAGE)
        with self.assertRaises(Cut):
            self.sender(provider, meanwhile=cut).ask(question(0, 0))
        x = self.sender(provider)
        self.assertEqual((sum(self.clock.slept), x.ledger.pauses), (1_800, 1))
        # a cut in the middle of the sleep: the time slept before it does not count
        halfway = Provider(lambda request, n: None if n == 0 else GARBAGE)
        x = self.sender(halfway, "sleep")
        with mock.patch.object(x, "_sleep", side_effect=Cut), self.assertRaises(Cut):
            x.ask(question(0, 0))
        self.assertEqual([e["event"] for e in self.events("sleep")], ["sent", "cycle", "pause"])
        self.sender(halfway, "sleep")
        self.assertEqual((sum(self.clock.slept), len(halfway.records)), (1_800, 1))
        x = self.sender(provider)
        # another request may come first now; the one that failed still has its second cycle
        x.ask(question(5, 5))
        self.assertEqual(x.ask(question(0, 0))["cycles"], 2)

    def test_the_ledger_refuses_what_its_past_does_not_allow(self) -> None:
        key = question(0, 0)
        sent = {"event": "sent", **key.row(), "bytes": key.bytes, "run": "", "cycle": 1,
                "left": {"rounds": 2, "requests": 5_375, "attempts": 16_134}}
        end = {"event": "cycle", "unit": 0, "request": key.sha256, "cycle": 1, "attempts": 3,
               "log": [{}, {}, {}], "ok": False, "billed": False, "interrupted": False,
               "tokens": [None, None]}
        pause = {"event": "pause", "unit": 0, "arm": "H1", "request": key.sha256, "pause": 1}
        shared = {"event": "shared", "unit": 0, "arm": "L", "end": 10, "round": 0,
                  "kind": "request", "request": key.sha256}
        resumed = {"event": "resumed"}
        left = {"rounds": 2, "requests": 5_375, "attempts": 16_131}
        second = {**sent, "cycle": 2, "left": left}
        good = [sent, end, pause, resumed, second, {**end, "cycle": 2}]
        over = {"event": "ended", "answers": {}}

        def ledger(name: str, listed: Sequence[Json], numbers: Optional[Sequence[int]] = None
                   ) -> R.Ledger:
            path = self.root / f"{name}.jsonl"
            path.write_bytes(b"")
            for n, line in zip(numbers or range(len(listed)), listed):
                S.Journal(path).append({"n": n, **line})
            return R.Ledger(path)
        self.assertEqual(ledger("good", good).attempts, 6)
        self.assertEqual(ledger("open", [sent]).attempts, 3)
        self.assertEqual(ledger("shared", [*good, shared, {**shared, "arm": "H1", "end": 20}]).uses,
                         {(0, key.sha256): [("H1", 10, 0), ("L", 10, 0), ("H1", 20, 0)]})
        self.assertEqual(ledger("shared, answered", [sent, {**end, "ok": True}, shared]).attempts, 3)
        self.assertEqual(ledger("over", [*good, over]).ended, over)
        stop = {"event": "stopped", "reason": "ceiling"}             # it can come at any time
        for name, listed in (("sent", [sent]), ("failed", [sent, end]), ("pause", good[:3])):
            self.assertEqual(ledger(f"stopped, {name}", [*listed, stop]).stopped, stop)
        other = question(0, 1)
        last = {**sent, **other.row(), "left": {"rounds": 2, "requests": 5_374,
                                                "attempts": 16_128}}
        self.assertEqual(ledger("another", [*good, last]).attempts, 9)
        for name, listed in {
                "two in flight": [sent, {**sent, **other.row()}],
                "sent in a pause": [sent, end, pause, {**sent, **other.row()}],
                "a second cycle without a pause": [sent, end, second],
                "a third cycle": [*good, {**second, "cycle": 3}],
                "a cycle after the answer": [sent, {**end, "ok": True}, second],
                "an end without a beginning": [end],
                "an end twice": [sent, end, end],
                "four attempts": [sent, {**end, "attempts": 4, "log": [{}] * 4}],
                "no attempt": [sent, {**end, "attempts": 0, "log": []}],
                "an attempt less than the log has": [sent, {**end, "attempts": 2}],
                "an attempt that is true": [sent, {**end, "attempts": True, "log": [{}]}],
                "an interruption of two attempts": [sent, {**end, "attempts": 2, "log": [{}] * 2,
                                                           "interrupted": True}],
                "the end of a pass without the pause": [sent, end, over],
                "a pause without a failure": [sent, {**end, "ok": True}, pause],
                "a pause twice": [sent, end, pause, resumed, {**pause, "pause": 2}],
                "a pause with another number": [sent, end, {**pause, "pause": 2}],
                "a pause of another arm": [sent, end, {**pause, "arm": "L"}],
                "shared twice": [*good, shared, shared],
                "shared with the arm that sent it": [*good, {**shared, "arm": "H1"}],
                "shared before its end": [sent, end, pause, shared],
                "shared by a request of another kind": [*good, {**shared, "kind": "revise"}],
                "resumed without a pause": [resumed],
                "another budget": [{**sent, "left": left}],
                "an unknown event": [{"event": "paid"}],
                "a request of another run": [{**sent, "run": "x"}],
                "the end of a pass with an open request": [sent, over],
                "the end of a pass in a pause": [sent, end, pause, over],
                "on after the end of the pass": [*good, over, last],
                "on after a defect": [sent, {"event": "stopped", "reason": "defect"}, end]}.items():
            with self.subTest(name), self.assertRaises(R.Refused):
                ledger(name, listed)
        with self.assertRaisesRegex(R.Refused, "missing"):
            ledger("a line is missing", good, (0, 2, 3, 4, 5, 6))

    def test_a_fourth_pause_is_refused_when_the_file_is_read(self) -> None:
        """Four failed requests, each with the next budgets, and a pause after each."""
        for n in (3, 4):
            path, attempts = self.root / f"pauses_{n}.jsonl", 16_137
            lines: List[Json] = []
            for i in range(n):
                q = question(0, i)
                for cycle in (1, 2):
                    attempts -= 3
                    lines += [{"event": "sent", **q.row(), "bytes": 9, "run": "", "cycle": cycle,
                               "left": {"rounds": 2, "requests": 5_375 - i, "attempts": attempts}},
                        {"event": "cycle", "unit": 0, "request": q.sha256, "cycle": cycle,
                         "attempts": 3, "log": [{}, {}, {}], "ok": False, "billed": False,
                         "interrupted": False, "tokens": [None, None]}]
                    if cycle == 1:
                        lines += [{"event": "pause", "unit": 0, "arm": "H1", "request": q.sha256,
                                   "pause": i + 1}, {"event": "resumed"}]
            for k, line in enumerate(lines):
                S.Journal(path).append({"n": k, **line})
            if n == 3:
                self.assertEqual(R.Ledger(path).pauses, 3)
            else:
                with self.assertRaisesRegex(R.Refused, "a pause that 16.4 does not give"):
                    R.Ledger(path)

    def test_an_older_or_a_missing_file_is_refused(self) -> None:
        """The answers and the ledger are of one time."""
        provider = Provider(lambda request, n: GARBAGE)
        x = self.sender(provider)
        ledger, answers = self.root / "live/ledger.jsonl", self.root / "live/answers/unit_0.jsonl"
        x.ask(question(0, 0))
        old = ledger.read_bytes(), answers.read_bytes()
        x.ask(question(0, 1))
        new = ledger.read_bytes(), answers.read_bytes()
        for name, (a, b) in {"older answers": (new[0], old[1]), "older ledger": (old[0], new[1]),
                             "the last answer alone": (new[0], new[1][len(old[1]):]),
                             "no answers": (new[0], b""), "no ledger": (b"", new[1])}.items():
            with self.subTest(name):
                ledger.write_bytes(a)
                answers.write_bytes(b)
                with self.assertRaises(R.Refused):
                    self.sender(provider)
        ledger.write_bytes(new[0])
        line = {**json.loads(old[1]), "answer": "another", "end": 20}
        answers.write_bytes(DP.canonical(line) + b"\n" + new[1][len(old[1]):])
        with self.assertRaisesRegex(R.Refused, "differ"):
            self.sender(provider)
        self.assertEqual(len(provider.records), 2)


class TestAccount(Case):
    """One budget for one authorization, whatever happens to the folder of the live pass (A.8, 15),
    and money that is reserved before a request is sent (A.8, 14). No provider but a stand-in."""

    def setUp(self) -> None:
        super().setUp()
        self.place = self.root / "accounts" / "live-development"

    def sender(self, provider: Provider, folder: str = "live", changed: Optional[Json] = None
               ) -> R.Sender:
        authorization, clock = {**AUTHORIZED, **(changed or {})}, Clock()
        ledger, answers = R.Live(self.root / folder).open(
            "0" * 64, CODE, R.asked_with({}), authorization["logical requests"],
            R.Account(self.place, authorization))
        return R.Sender(provider, ledger, answers, clock=clock, sleep=clock.sleep)

    def test_nothing_gives_the_budget_a_second_time(self) -> None:
        """Three requests are answered. Then a second folder, a copy, an older ledger, a deleted
        folder, a changed approval and a missing account: each is refused before a request, and the
        run itself goes on with what is left."""
        provider = Provider(lambda request, n: GARBAGE)
        x, live = self.sender(provider), self.root / "live"
        x.ask(question(0, 0))
        shutil.copytree(live, self.root / "older")
        for n in (1, 2):
            x.ask(question(0, n))
        counted, spent = x.ledger.counts(), len(provider.records)
        behind = "is not what the account says"

        def refused(place: str, reason: str, changed: Optional[Json] = None) -> None:
            with self.assertRaisesRegex(R.Refused, reason):
                self.sender(provider, place, changed).ask(question(0, 9))
        with self.subTest("another folder"):
            refused("another", behind)
        with self.subTest("an older copy in another folder"):
            refused("older", behind)
        live.rename(self.root / "kept")
        with self.subTest("the folder was deleted"):
            refused("live", behind)
        (self.root / "live").rename(self.root / "new")
        with self.subTest("an older ledger was restored"):
            shutil.copytree(self.root / "older", live)
            refused("live", behind)
        shutil.rmtree(live)
        (self.root / "kept").rename(live)
        for name, value in {"approval": "test-2", "benchmark": "1" * 64, "protocol": "1" * 64,
                            "folder": "x", "US dollars at most": "13", "logical requests": 5_375,
                            "US dollars for a million prompt tokens": "3"}.items():
            with self.subTest(changed=name):
                refused("live", "another authorization", {name: value})
                refused(f"of-{name}", "another authorization", {name: value})
        with self.subTest("the account is missing"):
            account = self.place / "account.jsonl"
            whole = account.read_bytes()
            account.unlink()
            refused("live", behind)
            account.write_bytes(whole)
        with self.subTest("the account is older"):
            account.write_bytes(b"".join(whole.splitlines(keepends=True)[:-2]))
            refused("live", behind)
            account.write_bytes(whole)
        self.assertEqual(len(provider.records), spent)
        x = self.sender(provider)
        self.assertEqual(x.ledger.counts(), counted)
        x.ask(question(0, 9))
        self.assertEqual(len(provider.records), spent + 1)

    def test_a_copy_that_is_up_to_date_spends_the_same_budget(self) -> None:
        """The folder is copied, and the copy goes on: what it spends is of the one account, and the
        first folder is then behind."""
        provider = Provider(lambda request, n: GARBAGE)
        x = self.sender(provider)
        x.ask(question(0, 0))
        shutil.copytree(self.root / "live", self.root / "copy")
        y = self.sender(provider, "copy")
        y.ask(question(0, 1))
        self.assertEqual(y.ledger.counts()["logical requests"], 2)
        with self.assertRaisesRegex(R.Refused, "is not what the account says"):
            self.sender(provider)

    def test_the_worst_cost_is_reserved_before_the_request_is_sent(self) -> None:
        """When the provider is called, the account and the ledger both have the event, with what is
        left when every attempt of the cycle costs the most."""
        seen: List[Tuple[Any, Any]] = []

        def say(request: Any, n: int) -> str:
            seen.append((S.Journal(self.place / "account.jsonl").read()[-1],
                         S.Journal(self.root / "live" / "ledger.jsonl").read()[-1]))
            return GARBAGE
        x = self.sender(Provider(say))
        for n in range(2):
            x.ask(question(0, n))
        cost = F(7 * 4 + len(GARBAGE) * 20, 10 ** 6)             # of the first answer
        for n, (account, ledger) in enumerate(seen):
            self.assertEqual(account, ledger)
            self.assertEqual((account["event"], F(account["left"]["US dollars"])),
                             ("sent", F("12.5") - n * cost - 3 * MOST_OF_AN_ATTEMPT))

    def test_the_limit_in_money(self) -> None:
        """An attempt can cost 0.76 at most and 5 dollars are approved. The first request fails its
        first cycle and is answered in the second: 3 attempts are set aside, the cost of the answer
        is known. The third cycle fits, and it fails too; the fourth does not fit and is not sent.
        The run is over then."""
        provider = Provider(lambda request, n: GARBAGE if n == 1 else None)
        x = self.sender(provider, changed={"US dollars at most": "5"})
        x.ask(question(0, 0))
        known = F(7 * 4 + len(GARBAGE) * 20, 10 ** 6)
        self.assertEqual(x.ledger.cost(), (known, 3 * MOST_OF_AN_ATTEMPT))
        left = float(F(5) - known - 3 * MOST_OF_AN_ATTEMPT)
        self.assertEqual(x.ledger.counts()["US dollars"], {
            "known": float(known), "left": left,
            "set aside for attempts whose billing is not known": float(3 * MOST_OF_AN_ATTEMPT)})
        with self.assertRaisesRegex(R.CeilingReached, "a ceiling .*US dollars"):
            x.ask(question(0, 1))
        self.assertEqual(len(provider.records), 3)
        self.assertEqual(sum(x.ledger.cost()), known + 6 * MOST_OF_AN_ATTEMPT)
        with self.assertRaisesRegex(R.CeilingReached, "not continued"):
            self.sender(provider, changed={"US dollars at most": "5"})

    def test_an_interrupted_cycle_is_not_taken_for_free(self) -> None:
        """The process dies while a request is in flight. Whether it was billed is not known: all
        of its attempts stay set aside."""
        def dying(request: Any, n: int) -> Any:
            raise Cut
        with self.assertRaises(Cut):
            self.sender(Provider(dying)).ask(question(0, 0))
        x = self.sender(Provider(lambda request, n: GARBAGE))
        counts = x.ledger.counts()
        self.assertEqual((counts["attempts known to be billed"],
                          counts["attempts whose billing is not known"]), (0, 3))
        self.assertEqual(x.ledger.cost(), (0, 3 * MOST_OF_AN_ATTEMPT))

    def test_an_answer_larger_than_the_prices_assume_stops_the_sending(self) -> None:
        most = len(GARBAGE) - 1
        given = {"completion tokens of an attempt at most": most}
        provider = Provider(lambda request, n: GARBAGE)
        x = self.sender(provider, changed=given)
        with self.assertRaisesRegex(R.CeilingReached, "completion tokens"):
            x.ask(question(0, 0))
        self.assertEqual(x.answers.stored(question(0, 0))["answer"], GARBAGE)    # it is kept
        with self.assertRaises(R.CeilingReached):
            x.ask(question(0, 1))
        with self.assertRaises(R.CeilingReached):
            self.sender(provider, changed=given)
        self.assertEqual(len(provider.records), 1)
        # the ledger that sent all the same is refused when it is read
        path, kept = self.root / "more.jsonl", self.place / "account.jsonl"
        lines = [e for e in S.Journal(self.root / "live/ledger.jsonl").read()
                 if e["event"] != "stopped"]
        q = question(0, 1)
        left = str(F(lines[0]["left"]["US dollars"])
                   - F(7 * 4 + len(GARBAGE) * 20, 10 ** 6))
        lines.append({"n": 2, "event": "sent", **q.row(), "bytes": q.bytes, "run": lines[0]["run"],
                      "cycle": 1, "left": {"rounds": 2, "requests": 5_374,
                                           "attempts": 16_137 - 1 - 3, "US dollars": left}})
        head = kept.read_bytes().splitlines(keepends=True)[0]
        for place, first in ((path, b""), (kept, head)):
            place.write_bytes(first + b"".join(DP.canonical(e) + b"\n" for e in lines))
        with self.assertRaisesRegex(R.Refused, "goes on after a cycle above the approval: comp"):
            R.Ledger(path, 5_376, lines[0]["run"], R.Account(self.place, {**AUTHORIZED, **given}))

    # through `collect`
    def pass_(self, name: str, provider: Any, live: str = "live", accounts: str = "accounts",
              **changed: Any) -> Json:
        run = R.Run(self.root / name, small((("L",), ("L", "H1"))), R.qmdp(), live=True)
        authorization = {**AUTHORIZED, "protocol": run.sha256, "folder": str(self.root / "live"),
                         "US dollars at most": "900", **changed}
        with mock.patch.object(R, "ACCOUNTS", self.root / accounts):
            return R.collect(run, R.Live(self.root / live), provider, {},
                             authorization=authorization)

    def verifier(self) -> I.Verifier:
        """The pass replayed where there is no account and evaluated, and what verifies it as a pass
        of registered data."""
        with mock.patch.object(R, "Account", side_effect=Fired):
            R.replay(R.Run(self.root / "replay", small((("L",), ("L", "H1"))), R.qmdp()),
                     R.Live(self.root / "live"))
        evaluated(self.root / "replay" / "raw")
        x = I.Verifier(self.root / "replay" / "raw", stream, True)
        self.assertIsNone(x.check_live())
        x.fixture, x.live, x.committed = False, self.root / "live", lambda path: None
        x.budget = R.read_canonical(self.root / "live" / "header.json")["authorization"]
        x.benchmark = {"live": {**D.LIVE, "set": D.DEVELOPMENT, "folder": x.budget["folder"]}}
        return x

    def test_a_pass_under_an_authorization(self) -> None:
        """It ends, says what it cost, and is replayed where there is no account. Taken again it
        sends nothing; another folder, set or protocol is refused before anything is made."""
        provider = Provider(repaired)
        said = self.pass_("work", provider)
        sent = len(provider.records)
        self.assertEqual(said["US dollars"], {
            "known": float(sum(F(7 * 4 + r.completion_tokens * 20, 10 ** 6)
                               for r in provider.records)),
            "set aside for attempts whose billing is not known": 0.0,
            "left": 900 - said["US dollars"]["known"]})
        header = R.read_canonical(self.root / "live" / "header.json")
        self.assertEqual(header["ceilings"], {
            "logical requests": 5_376, "provider attempts": 16_137, "pauses": 3})
        self.assertEqual(header["authorization"]["approval"], "test-1")
        # the verifier reads the same pass with its own code. It asks this of registered data alone
        x = self.verifier()
        self.assertEqual(self.pass_("work", provider), said)
        self.assertEqual(x.check_live(), {
            **{k: said[k] for k in ("logical requests", "provider attempts", "pauses")},
            "US dollars at most": round(said["US dollars"]["known"], 6)})
        x.requests[1, "H1"].pop()
        with self.assertRaisesRegex(I.IntegrityError, "unit 1, request .*made as"):
            x.check_live()
        for reason, given in (("is not the live folder", {"live": "other"}),
                              ("of another run", {"set": D.VALIDATION}),
                              ("of another run", {"protocol": "0" * 64})):
            with self.subTest(reason, **given), self.assertRaisesRegex(R.Refused, reason):
                self.pass_("work-2", provider, **given)
        with self.assertRaisesRegex(R.Refused, "another live run"):
            R.collect(R.Run(self.root / "work-3", small((("L",), ("L", "H1"))), R.qmdp(),
                            live=True), R.Live(self.root / "live"), provider, {})
        self.assertEqual(len(provider.records), sent)

    def test_a_registered_set_needs_its_authorization(self) -> None:
        run = mock.Mock(live=True, units=[mock.Mock(arms=("L",))], protocol={"set": D.VALIDATION})
        with self.assertRaisesRegex(R.Refused, "needs its authorization"):
            R.collect(run, R.Live(self.root / "live"), mock.Mock(side_effect=Fired), {})
        self.assertFalse((self.root / "live").exists())

    def test_two_processes_with_one_authorization(self) -> None:
        """The second one waits for nothing and sends nothing, whatever folder it is given."""
        (self.root / "accounts").mkdir()
        with R.alone(self.place), self.assertRaisesRegex(R.Refused, "another process works in"):
            self.pass_("work", mock.Mock(side_effect=Fired))
        self.assertFalse((self.root / "live").exists())


class Told(Provider):
    """`Provider`, whose n-th answer comes with these counts of tokens, and after so many failed
    attempts."""

    def __init__(self, say: Callable[[Any, int], Any], tokens: Dict[int, Tuple[Any, Any]],
                 failed: Optional[Dict[int, int]] = None) -> None:
        super().__init__(say)
        self.tokens, self.failed = tokens, failed or {}

    def _answer(self, request: Any, sample: int) -> str:
        text, n = super()._answer(request, sample), len(self.records) - 1
        if n in self.tokens:
            self.records[-1].prompt_tokens, self.records[-1].completion_tokens = self.tokens[n]
        for _ in range(self.failed.get(n, 0)):
            attempt(self.records[-1], "ConnectionError")
        return text


class TestTheLimits(Case):
    """The tokens and the money of the approval hold after every cycle, the last one too, and what
    stops a run is the end of it (A.10, 9). Every case goes to the runner and to the verifier, which
    read the ledger each with its own code."""
    BYTES = question(0, 0).bytes                          # those of all requests of these tests
    BUDGET: Json = {**AUTHORIZED, "US dollars at most": "3",
                    "template tokens of an attempt at most": 40,
                    "prompt tokens of an attempt at most": question(0, 0).bytes + 140}
    PROMPT: int = BUDGET["prompt tokens of an attempt at most"]
    COMPLETION: int = BUDGET["completion tokens of an attempt at most"]
    LONG, WIDE, SENT, MONEY = ("prompt tokens", "completion tokens",
                               "prompt tokens for the bytes sent", "US dollars")

    def files(self, name: str, budget: Optional[Json] = None) -> Tuple[R.Ledger, R.Answers]:
        budget = budget or self.BUDGET
        return R.Live(self.root / name).open(
            "0" * 64, CODE, R.asked_with({}), budget["logical requests"],
            R.Account(self.root / f"{name}-account", budget))

    def sender(self, provider: Provider, name: str = "live", budget: Optional[Json] = None
               ) -> R.Sender:
        clock = Clock()
        return R.Sender(provider, *self.files(name, budget), clock=clock, sleep=clock.sleep)

    def made(self, name: str, provider: Provider, requests: int = 3, budget: Optional[Json] = None
             ) -> R.Ledger:
        """A pass of so many requests, from its beginning to its end."""
        x = self.sender(provider, name, budget)
        for n in range(requests):
            x.ask(question(0, n))
        x.ledger.write("ended", answers=x.answers.digests())
        return x.ledger

    def lines(self, name: str) -> List[Json]:
        return I.lines_of(self.root / name / "ledger.jsonl")

    def events(self, name: str) -> List[str]:
        return [e["event"] for e in self.lines(name)]

    def written(self, name: str, lines: Sequence[Json], of: str) -> None:
        """A live folder like another one, with this ledger."""
        shutil.copytree(self.root / of, self.root / name)
        (self.root / name / "ledger.jsonl").write_bytes(b"".join(
            DP.canonical({**e, "n": n}) + b"\n" for n, e in enumerate(lines)))

    def read(self, name: str, budget: Optional[Json] = None) -> Tuple[Json, Json]:
        """What the runner and the verifier read in a pass that ended."""
        ledger, _ = R.Live(self.root / name).read("0" * 64, CODE, False)
        header = (self.root / name / "header.json").read_bytes()
        return ledger.counts(), I.spending(self.lines(name), DP.sha256(header),
                                           budget or self.BUDGET)[2]

    def refused(self, name: str, runner: str, verifier: str, budget: Optional[Json] = None) -> None:
        """By both, each for its own reason."""
        with self.assertRaisesRegex(R.Refused, runner):
            R.Live(self.root / name).read("0" * 64, CODE, False)
        self.unverified(name, verifier, budget)

    def unverified(self, name: str, verifier: str, budget: Optional[Json] = None) -> None:
        header = (self.root / name / "header.json").read_bytes()
        with self.assertRaisesRegex(I.IntegrityError, verifier):
            I.spending(self.lines(name), DP.sha256(header), budget or self.BUDGET)

    def over(self, name: str, budget: Optional[Json] = None) -> None:
        """The run is over: nothing is sent, resumed, shared or ended, and nothing is read of it."""
        provider = Provider(Fired)
        before = files(self.root / name)
        with self.assertRaisesRegex(R.Refused, "not continued, replayed or evaluated"):
            self.sender(provider, name, budget)
        with self.assertRaisesRegex(R.Refused, "not continued, replayed or evaluated"):
            R.Live(self.root / name).read("0" * 64, CODE, False)
        ledger, answers = self.files(name, budget)
        for event in ({"event": "ended", "answers": answers.digests()}, {"event": "resumed"},
                      {"event": "shared", **question(0, 0, "L").row()},
                      {"event": "stopped", "reason": R.CEILING}):
            with self.assertRaisesRegex(R.Refused, "goes on after"):
                ledger.write(**event)
        shutil.copytree(self.root / f"{name}-account", self.root / f"{name}-2-account")
        with self.assertRaises(R.Refused):                                  # a second folder
            self.sender(provider, f"{name}-2", budget)
        self.assertEqual((files(self.root / name), provider.records), (before, []))

    @staticmethod
    def careless() -> Any:
        """A runner that does not compare what a cycle used with the approval."""
        return mock.patch.object(R.Ledger, "_above", lambda *_: [])

    def test_a_valid_pass(self) -> None:
        """Three answers within the limits, and no request after the last one."""
        self.made("live", Told(lambda request, n: GARBAGE, {}))
        runner, verifier = self.read("live")
        cost = float(3 * F(7 * 4 + len(GARBAGE) * 20, 10 ** 6))
        self.assertEqual(runner["US dollars"], {
            "known": cost, "set aside for attempts whose billing is not known": 0.0,
            "left": float(3 - 3 * F(7 * 4 + len(GARBAGE) * 20, 10 ** 6))})
        self.assertEqual(verifier, {"logical requests": 3, "provider attempts": 3, "pauses": 0,
                                    "US dollars at most": round(cost, 6)})
        self.assertEqual([e["bytes"] for e in self.lines("live") if e["event"] == "sent"],
                         [self.BYTES] * 3)

    def test_an_answer_above_the_approval(self) -> None:
        """The first, the middle and the last answer. The run stops at that cycle, says what is
        above the approval, and keeps the answer. The same pass by a runner that did not stop is
        refused at that cycle by both readers, whether a stop follows, the end or nothing."""
        wide = len(GARBAGE)
        for k, (tokens, runner, verifier) in enumerate((
                ((self.BYTES + 41, wide), [self.SENT], "tokens of the bytes"),
                ((self.PROMPT + 1, wide), [self.LONG, self.SENT],
                 "prompt tokens and tokens of the bytes"),
                ((7, self.COMPLETION + 1), [self.WIDE], "completion tokens"),
                ((None, self.COMPLETION + 1), [self.WIDE], "completion tokens"),
                ((self.PROMPT + 1, None), [self.LONG, self.SENT],
                 "prompt tokens and tokens of the bytes"),
                ((900_000, wide), [self.LONG, self.SENT, self.MONEY],
                 "prompt tokens and tokens of the bytes and US dollars"),
                ((7, 200_000), [self.WIDE, self.MONEY], "completion tokens and US dollars"))):
            for at in range(3):
                with self.subTest(tokens=tokens, at=at):
                    name = f"{k}-{at}"
                    provider = Told(lambda request, n: GARBAGE, {at: tokens})
                    with self.assertRaisesRegex(R.CeilingReached, ", ".join(runner)):
                        self.made(name, provider)
                    lines = self.lines(name)
                    self.assertEqual((lines[-1]["event"], lines[-1]["reason"], lines[-1]["what"]),
                                     ("stopped", "ceiling", runner))
                    self.assertEqual((lines[-2]["event"], lines[-2]["tokens"]),
                                     ("cycle", list(tokens)))
                    self.assertEqual(len(provider.records), at + 1)
                    kept = R.Answers(self.root / name / "answers").stored(question(0, at))
                    self.assertEqual((kept["answer"], kept["tokens"]), (GARBAGE, list(tokens)))
                    above = f"line {2 * at + 1}: above the approval in {verifier}$"
                    self.refused(name, "a ceiling stopped this run", above)
                    self.over(name)
                    cut = f"{name}-cut"                   # between the cycle and its stop
                    self.written(cut, lines[:-1], name)
                    self.refused(cut, "a ceiling stopped this run", above)
                    other = f"{name}-defect"              # a stop for another reason
                    stop = {"event": "stopped", "reason": R.DEFECT}
                    self.written(other, [*lines[:-1], stop], name)
                    self.refused(other, "goes on after a cycle above the approval", above)
        for at in (0, 2):                                 # a runner that went on to the end
            name = f"careless-{at}"
            with self.careless():
                self.made(name, Told(lambda request, n: GARBAGE, {at: (self.PROMPT + 1, 1)}))
            self.assertEqual(self.events(name)[-1], "ended")
            self.refused(name, "after a cycle above the approval: prompt tokens, ",
                         f"line {2 * at + 1}: above the approval in prompt tokens")

    def test_token_counts_that_are_none(self) -> None:
        """The pass stops with what the binding gave as a text, beside the completion. Nothing is
        known of the cost, so all of the reservation is kept, and nothing is credited."""
        for k, bad in enumerate((-1, -900_000, True, False, 7.0, 7.5, "7", [7], {}, float("nan"))):
            for at, tokens in enumerate(((bad, 5), (5, bad))):
                with self.subTest(tokens=tokens):
                    name = f"{k}-{at}"
                    provider = Told(lambda request, n: GARBAGE, {1: tokens})
                    with self.assertRaisesRegex(R.Defect, "token counts that are none"):
                        self.made(name, provider)
                    last = self.lines(name)[-1]
                    self.assertEqual((last["event"], last["reason"], last["completion"],
                                      last["tokens"]), ("stopped", "defect", GARBAGE,
                                                        [repr(x) for x in tokens]))
                    self.assertIsNone(R.Answers(self.root / name / "answers").find(question(0, 1)))
                    known, aside = self.files(name)[0].cost()
                    most = R.Prices(self.BUDGET).largest
                    self.assertEqual((known, aside),
                                     (F(7 * 4 + len(GARBAGE) * 20, 10 ** 6), 3 * most))
                    self.refused(name, "a defect of the binding stopped", "'stopped', 'defect'")
                    self.over(name)
        # the same counts in a line of the ledger, which no runner wrote
        good = self.made("good", Provider(lambda request, n: GARBAGE))
        self.assertEqual(sum(good.cost()), 3 * F(7 * 4 + len(GARBAGE) * 20, 10 ** 6))
        lines = self.lines("good")
        for k, listed in enumerate((
                [-1, 5], [5, -900_000], [True, 5], [5, False], [7.0, 5], [5, 0.5], ["7", 5],
                [[7], 5], [], [7], [7, 5, 0], [None], [None, None, None], None, 7, "75", ...,
                {"0": 7, "1": 5})):
            for at in (3, 5):                             # the middle and the last cycle
                with self.subTest(listed=listed, at=at):
                    name = f"line-{k}-{at}"
                    self.written(name, [e if n != at else {
                        **{x: y for x, y in e.items() if x != "tokens"},
                        **({} if listed is ... else {"tokens": listed})}      # ...: no entry
                        for n, e in enumerate(lines)], "good")
                    self.refused(name, "token counts that are none", "is no usage of tokens")
        for k, (entry, value) in enumerate((           # of the answer
                ("tokens", [7.0, len(GARBAGE)]), ("tokens", [7, None]), ("tokens", [8, len(GARBAGE)]),
                ("cycles", 2), ("attempts", []), ("answer", None))):
            with self.subTest(entry, value=value):
                name = f"answer-{k}"
                self.written(name, lines, "good")
                place = self.root / name / "answers" / "unit_0.jsonl"
                rows = I.lines_of(place)
                rows[-1][entry] = value
                place.write_bytes(b"".join(DP.canonical(e) + b"\n" for e in rows))
                end = {**lines[-1], "answers": R.Answers(place.parent).digests()}
                (self.root / name / "ledger.jsonl").write_bytes(b"".join(
                    DP.canonical(e) + b"\n" for e in [*lines[:-1], end]))
                with self.assertRaisesRegex(R.Refused, "the ledger and the answer differ"):
                    R.Live(self.root / name).read("0" * 64, CODE, False)
        for tokens in ([0, 0], [None, None], [7, None], [None, 5]):
            self.assertTrue(R.counted(tokens))
            self.assertEqual(I.usage(tokens), tuple(tokens))
        self.assertFalse(R.counted((7, 5)))               # no file has a tuple

    def test_tokens_that_are_not_known(self) -> None:
        """They are no defect. The whole reservation of the attempt is kept, and the pass ends."""
        most = R.Prices(self.BUDGET).largest
        for k, tokens in enumerate(((None, None), (7, None), (None, 5))):
            with self.subTest(tokens=tokens):
                self.made(str(k), Told(lambda request, n: GARBAGE, {1: tokens, 2: tokens}), 2)
                runner, verifier = self.read(str(k))
                self.assertEqual(
                    runner["US dollars"]["set aside for attempts whose billing is not known"],
                    float(most))
                self.assertEqual(verifier["US dollars at most"], round(float(
                    most + F(7 * 4 + len(GARBAGE) * 20, 10 ** 6)), 6))

    def test_a_request_that_is_made_again_costs_nothing(self) -> None:
        """Another arm shares the answer, and a second process takes it from the file. After a
        breach neither is given, and a ledger with it is refused at the breach."""
        provider = Provider(lambda request, n: GARBAGE)
        x = self.sender(provider)
        line = x.ask(question(0, 0))
        cost = x.ledger.cost()
        self.assertEqual(x.ask(question(0, 0, "L")), line)               # shared
        x = self.sender(provider)
        self.assertEqual(x.ask(question(0, 0)), line)                    # reused
        self.assertEqual((x.ledger.cost(), len(provider.records)), (cost, 1))
        x.ledger.write("ended", answers=x.answers.digests())
        self.assertEqual(self.events("live"), ["sent", "cycle", "shared", "ended"])
        runner, verifier = self.read("live")
        self.assertEqual((runner["logical requests"], verifier["logical requests"]), (1, 1))
        x = self.sender(Told(lambda request, n: GARBAGE, {0: (self.PROMPT + 1, 1)}), "stopped")
        with self.assertRaises(R.CeilingReached):
            x.ask(question(0, 0))
        for again in (question(0, 0), question(0, 0, "L")):
            with self.assertRaisesRegex(R.CeilingReached, "not continued"):
                x.ask(again)
        with self.careless():
            y = self.sender(Told(lambda request, n: GARBAGE, {0: (self.PROMPT + 1, 1)}), "careless")
            for arm in ("H1", "L"):
                y.ask(question(0, 0, arm))
            y.ledger.write("ended", answers=y.answers.digests())
        self.refused("careless", "after a cycle above the approval", "line 1: above the approval")

    def interrupted(self, name: str, place: str, at: int, provider: Provider, after: bool = False,
                    budget: Optional[Json] = None) -> None:
        """The first request of a pass, whose process dies at a write of a file: the account, the
        ledger or the answers of the unit."""
        real, seen = S.Journal.append, [0]

        def append(journal: S.Journal, record: Any) -> None:
            seen[0] += journal.path.stem == place
            now = journal.path.stem == place and seen[0] == at
            if not now or after:
                real(journal, record)
            if now:
                raise Cut
        with mock.patch.object(S.Journal, "append", append), self.assertRaises(Cut):
            self.sender(provider, name, budget).ask(question(0, 0))

    def test_an_interrupted_request_is_resumed(self) -> None:
        """The process dies while the request is in flight, or after its answer is stored and before
        its cycle is closed. The next one goes on under the same authorization: it keeps the whole
        reservation, sends again only what has no answer, and the pass ends."""
        most, budget = R.Prices(self.BUDGET).largest, {**self.BUDGET, "US dollars at most": "9"}

        def dying(request: Any, n: int) -> str:
            if n == 0:
                raise Cut
            return GARBAGE
        for name, say, sent in (("flight", dying, 2), ("stored", lambda request, n: GARBAGE, 1)):
            with self.subTest(name):
                provider = Provider(say)
                # at the write of its cycle, if it gets there
                self.interrupted(name, "account", 2, provider, budget=budget)
                with self.assertRaisesRegex(R.Refused, "has not ended"):
                    R.Live(self.root / name).read("0" * 64, CODE, False)
                x = self.sender(provider, name, budget)
                self.assertEqual(x.ledger.cost(), (0, 3 * most))
                self.assertEqual(x.ask(question(0, 0))["answer"], GARBAGE)
                x.ledger.write("ended", answers=x.answers.digests())
                self.assertEqual(len(provider.records), sent)
                runner, verifier = self.read(name, budget)
                self.assertEqual((runner["interrupted cycles"], runner["provider attempts"]),
                                 (1, 2 + sent))
                self.assertEqual(verifier["US dollars at most"], round(float(sum(
                    x.ledger.cost())), 6))

    def test_a_cut_does_not_hide_a_breach(self) -> None:
        """The process dies after the answer above the approval is stored, after its cycle, or while
        the stop is written. The next one finds the breach, writes the stop and refuses to go on."""
        for name, given, after, found in (
                ("answer", ("unit_0", 1), True, ["sent"]),
                ("in the account", ("ledger", 2), False, ["sent"]),
                ("cycle", ("ledger", 2), True, ["sent", "cycle"]),
                ("stop in the account", ("ledger", 3), False, ["sent", "cycle"])):
            with self.subTest(name):
                provider = Told(lambda request, n: GARBAGE, {0: (self.PROMPT + 1, 1)})
                self.interrupted(name, *given, provider, after=after)
                self.assertEqual(self.events(name), found)
                with self.assertRaises(R.Refused):
                    R.Live(self.root / name).read("0" * 64, CODE, False)
                with self.assertRaises(R.CeilingReached):
                    self.sender(provider, name)
                self.assertEqual(self.events(name), ["sent", "cycle", "stopped"])
                self.assertEqual(len(provider.records), 1)
                self.refused(name, "a ceiling stopped this run", "line 1: above the approval")
                self.over(name)

    def test_nothing_follows_a_stop(self) -> None:
        """Whatever stopped the run: its ledger with an end, a request, a reuse, a pause's end or
        another cycle after the stop is refused, and so is one that ends with the stop."""
        self.made("good", Provider(lambda request, n: GARBAGE))
        *lines, end = self.lines("good")
        x = self.sender(Provider(lambda request, n: GARBAGE), "more")
        for n in range(4):
            x.ask(question(0, n))
        sent, cycle = self.lines("more")[-2:]
        self.assertEqual(sent["run"], lines[0]["run"])
        shared = {k: v for k, v in question(0, 0, "L").row().items() if k != "sample"}
        for reason in (R.CEILING, R.DEFECT):
            stop = {"event": "stopped", "reason": reason}
            for what, after in {"ended": [end], "sent": [sent], "a request and its end": [
                    sent, cycle, end], "shared": [{"event": "shared", **shared}],
                    "resumed": [{"event": "resumed"}], "stopped twice": [stop]}.items():
                with self.subTest(reason, after=what):
                    self.written(f"{reason}-{what}", [*lines, stop, *after], "good")
                    self.refused(f"{reason}-{what}", "goes on after the run was stopped",
                                 f"line 6: 'stopped', '{reason}'")
            self.written(reason, [*lines, stop], "good")
            self.refused(reason, "stopped this run", f"line 6: 'stopped', '{reason}'")

    def test_the_bytes_of_a_request(self) -> None:
        """A request whose bytes and template fill the approved prompt is sent; one byte more, and
        it is not sent and the run is over. The ledger that sent it all the same is refused."""
        exact = {**self.BUDGET, "prompt tokens of an attempt at most": self.BYTES + 40}
        self.made("exact", Told(lambda request, n: GARBAGE, {
            n: (self.BYTES + 40, 1) for n in range(3)}), budget=exact)
        self.read("exact", exact)
        less = {**exact, "prompt tokens of an attempt at most": self.BYTES + 39}
        provider = Provider(Fired)
        with self.assertRaisesRegex(R.CeilingReached, "bytes of the request"):
            self.made("less", provider, budget=less)
        self.assertEqual((provider.records, [(e["event"], e["what"]) for e in self.lines("less")]),
                         ([], [("stopped", ["bytes of the request"])]))
        self.over("less", less)
        with mock.patch.object(R.Ledger, "too_long", lambda *_: False):
            self.made("careless", Provider(lambda request, n: GARBAGE), budget=less)
        self.refused("careless", "can have more tokens than the approval", "line 0: .* bytes", less)
        good = self.made("good", Provider(lambda request, n: GARBAGE))
        self.assertIsNotNone(good.ended)
        for k, size in enumerate((0, -5, True, 5.0, "5", None)):
            with self.subTest(bytes=size):
                self.written(str(k), [e if n != 4 else {**e, "bytes": size}
                                      for n, e in enumerate(self.lines("good"))], "good")
                self.refused(str(k), "can have more tokens than the approval", "line 4: .* bytes")
        # what is counted is what the binding sends, to the byte, whatever the letters
        x = R.Question(0, "H1", 10, 0, RepairRequest("é", "n", "m", "a", "e", "f", "h"))
        content, = [m["content"] for m in repair_messages_of(x.request)]
        self.assertEqual((x.bytes, x.bytes - len(content)), (len(content.encode("utf-8")), 1))
        # a development run without an approval has no such limit, and says the bytes
        plain = R.Sender(Provider(lambda request, n: GARBAGE), R.Ledger(self.root / "l.jsonl"),
                         R.Answers(self.root / "a"))
        plain.ask(question(0, 0))
        self.assertEqual(plain.ledger.sent[0, question(0, 0).sha256]["bytes"], self.BYTES)

    def test_a_pass_that_ends_at_its_limits(self) -> None:
        """The last request is the last one approved, needs every attempt and has as many tokens as
        an attempt can have: no money and no request is left, all work is done, and the pass ends.
        With a millionth of a dollar or a request less it is stopped before the last request."""
        most = self.BYTES + 40
        each = F(7 * 4 + len(GARBAGE) * 20, 10 ** 6)
        largest = F(most * 4 + self.COMPLETION * 20, 10 ** 6)
        budget = {**self.BUDGET, "prompt tokens of an attempt at most": most, "logical requests": 3,
                  "provider attempts": 18, "US dollars at most": str(float(2 * each + 3 * largest))}
        self.assertEqual(F(budget["US dollars at most"]), 2 * each + 3 * largest)
        ends = {2: (most, self.COMPLETION)}
        ledger = self.made("exact", Told(lambda request, n: GARBAGE, ends, {2: 2}), budget=budget)
        self.assertEqual(ledger.left((0, question(0, 2).sha256), 0)["requests"], 0)
        runner, verifier = self.read("exact", budget)
        self.assertEqual((runner["US dollars"]["left"], runner["provider attempts"]), (0.0, 5))
        self.assertEqual(verifier["US dollars at most"], float(budget["US dollars at most"]))
        less = str(float(F(budget["US dollars at most"]) - F(1, 10 ** 6)))
        for name, changed, what in (("money", {"US dollars at most": less}, "US dollars"),
                                    ("requests", {"logical requests": 2}, "requests")):
            with self.subTest(name):
                provider = Told(lambda request, n: GARBAGE, ends, {2: 2})
                with self.assertRaisesRegex(R.CeilingReached, what):
                    self.made(name, provider, budget={**budget, **changed})
                self.assertEqual((len(provider.records), self.lines(name)[-1]["what"]), (2, [what]))
                self.over(name, {**budget, **changed})

    def test_an_event_that_the_earlier_ones_do_not_allow(self) -> None:
        """One event out of its place or with one wrong entry, and the budgets left written again as
        the changed ledger has them. The first request fails, gets its pause and its second cycle;
        the second one is answered at once."""
        budget = {**self.BUDGET, "US dollars at most": "20"}
        self.made("whole", Provider(lambda request, n: GARBAGE if n else None), requests=2,
                  budget=budget)
        a, failed, pause, resumed, again, answered, b, told, ended = self.lines("whole")
        price = {k: F(budget[f"US dollars for a million {k} tokens"]) / 10 ** 6
                 for k in ("prompt", "completion")}
        largest = self.PROMPT * price["prompt"] + self.COMPLETION * price["completion"]

        def budgets(lines: Sequence[Json]) -> List[Json]:
            made, asked, attempts, cost = [], set(), 0, F(0)
            for e in json.loads(DP.canonical(list(lines))):
                if e["event"] == "sent":
                    asked.add((e["unit"], e["request"]))
                    e["left"] = {"rounds": 2 - e["round"],
                                 "requests": budget["logical requests"] - len(asked),
                                 "attempts": budget["provider attempts"] - attempts - 3,
                                 "US dollars": str(F(budget["US dollars at most"]) - cost
                                                   - 3 * largest)}
                elif e["event"] == "cycle":
                    attempts += e["attempts"]
                    cost += (e["attempts"] - e["ok"]) * largest + (
                        e["tokens"][0] * price["prompt"] + e["tokens"][1] * price["completion"]
                        if e["ok"] else 0)
                made.append(e)
            return made
        first = [a, failed, pause, resumed, again, answered]
        self.assertEqual(budgets([*first, b, told, ended]), self.lines("whole"))
        shared = {"event": "shared", **{k: a[k] for k in ("unit", "round", "kind", "request")},
                  "arm": "L", "end": 20}
        self.written("a reuse", budgets([*first, shared, b, told, ended]), "whole")
        self.read("a reuse", budget)
        sending, cycle, waiting = "a request that 16.4", "the end of another cycle", "a pause that 16"
        reuse, end = "a request that is not made again", "with a request that is not over"
        for name, listed, theirs in (
                ("two in flight", [a, b, failed], sending),
                ("sent in a pause", [a, failed, pause, b], sending),
                ("sent without the pause", [a, failed, b], "without its pause"),
                ("the end without the pause", [a, failed, ended], "without its pause"),
                ("a first cycle numbered 2", [{**b, "cycle": 2}], sending),
                ("a second cycle numbered 1", [a, failed, pause, resumed, {**again, "cycle": 1}],
                 sending),
                ("a cycle after the answer", [b, told, {**b, "cycle": 2}], sending),
                ("a third cycle", [a, failed, pause, resumed, again, {**failed, "cycle": 2},
                                   {**again, "cycle": 3}], sending),
                ("another run", [{**b, "run": "0" * 64}], sending),
                ("an end without a beginning", [failed], cycle),
                ("an end twice", [b, told, told], cycle),
                ("the end of another request", [a, told], cycle),
                ("an end numbered 2", [b, {**told, "cycle": 2}], cycle),
                ("no attempt", [b, {**told, "attempts": 0, "log": []}], cycle),
                ("four attempts", [b, {**told, "attempts": 4, "log": told["log"] * 4}], cycle),
                ("attempts that are true", [b, {**told, "attempts": True}], cycle),
                ("fewer attempts than the log", [b, {**told, "log": told["log"] * 2}], cycle),
                ("an interruption of one attempt", [b, {**told, "interrupted": True}], cycle),
                ("a pause after an answer", [b, told, {**pause, "request": b["request"]}], waiting),
                ("a pause of another request", [a, failed, {**pause, "request": b["request"]}],
                 waiting),
                ("a pause of another arm", [a, failed, {**pause, "arm": "L"}], waiting),
                ("a pause with another number", [a, failed, {**pause, "pause": 2}], waiting),
                ("the end of no pause", [resumed], "the end of no pause"),
                ("made again in flight", [a, shared], reuse),
                ("made again in the pause", [a, failed, pause, shared], reuse),
                ("made again twice", [*first, shared, shared], reuse),
                ("made again by the arm that sent it", [*first, {**shared, "arm": "H1", "end": 10}],
                 reuse),
                ("made again as another kind", [*first, {**shared, "kind": "revise"}], reuse),
                ("a request that nobody sent", [*first, {**shared, "request": "0" * 64}], reuse),
                ("the end in flight", [a, ended], end),
                ("the end in a pause", [a, failed, pause, ended], end),
                ("the end before the second cycle", [a, failed, pause, resumed, ended], end)):
            with self.subTest(name):
                self.written(name, budgets(listed), "whole")
                self.refused(name, "", theirs, budget)
        # the runner does not read this entry, which it writes from the unit
        self.written("another sample", budgets([*first, {**b, "sample": 1}, told, ended]), "whole")
        self.unverified("another sample", sending, budget)

    # through `collect`, the replay and the whole verifier
    def test_the_last_answer_of_a_whole_pass(self) -> None:
        """Three requests through the executive, and the counts of the last answer changed."""
        I.budget_of({k: v for k, v in self.BUDGET.items() if k in I.BUDGET})
        x = TestAccount("test_a_pass_under_an_authorization")
        self.addCleanup(x.doCleanups)
        for tokens, error, reason in (
                ((7, 5), None, None), ((24_001, 5), R.CeilingReached, "ceiling"),
                ((900_000, 5), R.CeilingReached, "ceiling"), ((-900_000, 5), R.Defect, "defect")):
            with self.subTest(tokens=tokens):
                x.setUp()
                provider, given = Told(repaired, {2: tokens}), {"US dollars at most": "3"}
                if error is None:
                    said = x.pass_("work", provider, **given)
                    self.assertGreater(said["US dollars"]["left"], 2.9)
                    x.verifier().check_live()
                    continue
                for again in (False, True):
                    with self.assertRaises(R.Refused if again and reason == "defect" else error):
                        x.pass_("work", provider, **given)
                self.assertEqual(len(provider.records), 3)
                lines = I.lines_of(x.root / "live" / "ledger.jsonl")
                self.assertEqual((lines[-1]["event"], lines[-1]["reason"]), ("stopped", reason))
                with self.assertRaisesRegex(R.Refused, "not continued, replayed or evaluated"):
                    x.verifier()
                self.assertFalse((x.root / "replay" / "raw").exists())
                # a runner that saw nothing: its pass ends, and the verifier refuses it by itself
                x.setUp()
                with self.careless(), mock.patch.object(R, "counted", lambda tokens: True):
                    x.pass_("work", Told(repaired, {2: tokens}), **given)
                    independent = x.verifier()
                    with self.assertRaisesRegex(I.IntegrityError, "above the approval|no usage"):
                        independent.check_live()

    def test_a_replay_compares_the_bytes(self) -> None:
        """The ledger says other bytes for a request than its messages have in the replay."""
        protocol = small((("H1",),))
        R.collect(R.Run(self.root / "work", protocol, R.qmdp(), live=True),
                  R.Live(self.root / "live"), Provider(nothing), {})
        lines = self.lines("live")
        self.assertGreater(lines[0]["bytes"], 10_000)
        self.written("other", [{**e, "bytes": e["bytes"] + 1} if n == 0 else e
                               for n, e in enumerate(lines)], "live")
        R.replay(R.Run(self.root / "same", protocol, R.qmdp()), R.Live(self.root / "live"))
        with self.assertRaisesRegex(R.Refused, "other bytes for the request"):
            R.replay(R.Run(self.root / "changed", protocol, R.qmdp()), R.Live(self.root / "other"))


class TestAnswers(Case):

    def test_a_stored_answer_does_not_cross_units(self) -> None:
        """Criterion 6: one text, two units, two requests; and a file with a line of another unit
        is refused, whoever put it there."""
        provider = Provider(lambda request, n: f"answer {n}")
        ledger, folder = R.Ledger(self.root / "ledger.jsonl"), self.root / "answers"
        x = R.Sender(provider, ledger, R.Answers(folder))
        one, two = question(1, 0), question(2, 0)
        self.assertEqual(one.sha256, two.sha256)
        self.assertEqual([x.ask(q)["answer"] for q in (one, two)], ["answer 0", "answer 1"])
        self.assertEqual(provider.samples, [1, 2])
        with self.assertRaisesRegex(R.NotStored, "unit 3"):
            R.Answers(folder).stored(question(3, 0))
        (folder / "unit_3.jsonl").write_bytes((folder / "unit_1.jsonl").read_bytes())
        with self.assertRaisesRegex(R.Refused, "a line of unit 1"):
            R.Answers(folder).stored(question(3, 0))

    def test_a_file_that_is_not_the_units_is_refused(self) -> None:
        folder = self.root / "answers"
        x = R.Sender(Provider(nothing), R.Ledger(self.root / "ledger.jsonl"), R.Answers(folder))
        x.ask(question(1, 0))
        path = folder / "unit_1.jsonl"
        line = json.loads(path.read_bytes())
        for name, lines in {
                "twice": [line, line], "another sample": [{**line, "sample": 2}],
                "another model": [{**line, "model": "other"}],
                "another field": [{**line, "note": 1}],
                "a missing field": [{k: v for k, v in line.items() if k != "tokens"}]}.items():
            with self.subTest(name), self.assertRaises(R.Refused):
                path.write_bytes(b"".join(DP.canonical(x) + b"\n" for x in lines))
                R.Answers(folder).of(1)
        with self.assertRaisesRegex(R.Refused, "other files"):
            (folder / "unit_x.jsonl").write_bytes(b"")
            R.Answers(folder).units()

    def test_the_rows_of_an_arm_say_who_sent_the_request(self) -> None:
        """The stored line has the arm, the look and the round that sent it. The order of the arms
        and the first look that made the request do not say it: here L makes it at 20, before H1
        has it at 10, and H1 again at 40."""
        x = R.Sender(Provider(lambda request, n: GARBAGE), R.Ledger(self.root / "ledger.jsonl"),
                     R.Answers(self.root / "answers"))
        request = question(3, 0).request
        writers = {arm: R.Asking(3, arm, x.ask) for arm in ("H1", "L")}
        for arm, at in (("L", (20, 1)), ("H1", (10, 0)), ("H1", (40, 2))):
            writers[arm].at = at
            writers[arm].complete(request, 3)
        again = {arm: R.Asking(3, arm, x.answers.stored) for arm in ("H1", "L")}
        for arm, at in (("H1", (10, 0)), ("H1", (40, 2)), ("L", (20, 1))):      # a replay
            again[arm].at = at
            again[arm].complete(request, 3)
        for made in (writers, again):
            self.assertEqual([(r["reused"], r["attempts"]) for r in made["L"].rows], [(False, 1)])
            self.assertEqual([(r["reused"], r["attempts"]) for r in made["H1"].rows],
                             [(True, 0)] * 2)
        self.assertEqual(x.ledger.uses, {(3, question(3, 0).sha256): [
            ("L", 20, 1), ("H1", 10, 0), ("H1", 40, 2)]})


# ── 4. rounds, through the session ──────────────────────────────────────────────────────────
def told(answer: Optional[str], cycles: int = 1) -> Json:
    """The part of a stored line that a writer reads."""
    return {"answer": answer, "cycles": cycles, "attempts": [{"cycle": cycles}], "cut": False,
            "finish": "stop"}


class Asked:
    """An `ask` that answers by `say(question, n)` and keeps the questions. The first one that makes
    a request is the one that sent it."""

    def __init__(self, say: Callable[[Any, int], Optional[str]]) -> None:
        self.say, self.questions = say, [][:0]
        self.sent: Dict[str, Json] = {}

    def __call__(self, question: R.Question) -> Json:
        self.questions.append(question)
        sent = self.sent.setdefault(question.sha256, question.row())
        return {**told(self.say(question.request, len(self.questions) - 1)),
                **{k: sent[k] for k in ("arm", "end", "round")}}

    def of(self, arm: str) -> List[Tuple[int, int, str]]:
        return [(q.end, q.round, q.row()["kind"]) for q in self.questions if q.arm == arm]


class TestRounds(Case):

    def working(self, name: str, arms: Sequence[str], ask: R.Ask, horizon: int = 40) -> R.Working:
        self.run_ = R.Run(self.root / "run", R.development(
            D.JAM, [name], arms, horizon=horizon, episodes=(1, 2)), R.qmdp())
        return R.Working(self.run_.job, self.run_.units[0], ask, lambda: None)

    def go(self, x: R.Working, solved: Optional[Callable[[R.Member, R.Solved], R.Solved]] = None
           ) -> None:
        """Run a unit to its end; `solved` puts another policy in the place of a solved one."""
        while wants := x.advance():
            found = self.run_.policies.of(wants)
            for m in x.members:
                if m.wants is not None:
                    policy = found[m.wants]
                    m.give(policy if solved is None else solved(m, policy), DP.TEST_QMDP)

    def test_one_round_for_a_triggered_look_and_three_in_a_unit(self) -> None:
        """L and H1 on a start that the evidence contradicts and an LLM that sees nothing wrong.
        L is triggered at each of its looks and asks at the first three; the head of H1 is
        repaired, so it is triggered less often, by the same rule."""
        ask = Asked(nothing)
        x = self.working(TWICE, ("L", "H1"), ask)
        self.go(x)
        looks = {m.name: m.session.looks for m in x.members}
        self.assertEqual([k["end"] for k in looks["L"]], [10, 20, 30, 40])
        self.assertTrue(all(k["triggered"] for k in looks["L"]))
        self.assertEqual(ask.of("L"), [(10, 0, "request"), (20, 1, "request"), (30, 2, "request")])
        self.assertEqual([k["rounds_left"] for k in looks["L"]], [2, 1, 0, 0])
        self.assertEqual({q.unit for q in ask.questions}, {0})
        for name in looks:
            asked = [k["end"] for k in looks[name] if k["asked"]]
            self.assertTrue(set(asked) <= {k["end"] for k in looks[name] if k["triggered"]})
            self.assertEqual([end for end, _, kind in ask.of(name) if kind == "request"], asked)
        for m in x.members:                          # the raw data hold what triggered each look
            since = 0
            for k in m.session.looks:
                self.assertEqual(k["triggered"], any(since <= e < k["end"] for e in m.deviations))
                since = k["end"]
        self.assertFalse(any(e.kind == H.CHANGE for e in x.members[0].session.unit.log))

    def test_without_a_trigger_nothing_is_asked(self) -> None:
        """On the true start no episode deviates. H0 is then the statistical search, L does
        nothing."""
        ask = Asked(repaired)
        x = self.working(D.TRUE, ("L", "H0", "H1"), ask, 20)
        self.go(x)
        self.assertEqual(ask.questions, [])
        self.assertTrue(all(len(m.session.looks) == 2 for m in x.members))

    def test_a_look_without_a_round(self) -> None:
        """Without a proposer, or with the three rounds asked: H0 takes the steps of S0 and L
        none; the proposer is not called."""
        def never(*_: Any) -> Any:
            raise AssertionError("a fourth round")
        history = A.History(H.Bench(JAM[TWICE].document).start, explored(TWICE, 10))
        bench, unit = H.Bench(JAM[TWICE].document), H.Unit.opened(A.H1)
        spent = dataclasses.replace(unit, ledgers=dataclasses.replace(unit.ledgers, rounds=3))
        wanted = R.look_s0(bench, unit, history, 0).projection.text
        for state, propose in ((unit, None), (spent, never)):
            t = R.look_h0(bench, state, history, 0, propose=propose)
            self.assertEqual((t.projection.text, t.ledgers), (wanted, state.ledgers))
            t = R.look_l(bench, state, history, 0, propose=propose)
            self.assertEqual((t.events, t.ledgers), ((), state.ledgers))

    def test_l_and_h0_are_the_arms_of_t14(self) -> None:
        """The document of a look is the one that T14's search gives with one round, L with the
        first valid alternative whatever the evidence says of it."""
        document, evidence = JAM[TWICE].document, explored(TWICE, 10)
        start = H.Bench(document)
        history = A.History(start.start, evidence)
        lineage = P.open_lineage(document)
        two = [as_written(c, lineage, random.Random(5)) for c in list(candidates(lineage))[3:5]]
        text = as_text([[{"op": "replace_skill"}], *two])
        for arm, rule, statistical in (("L", R1.FIRST_VALID, False), ("H0", "order", True)):
            with self.subTest(arm):
                provider = Provider(lambda request, n: text)
                x = R1.search(R1.Bench(document, history.segment(0)), "x", rule=rule,
                              statistical=statistical, writer=provider, sample=9, factor=19,
                              rounds=1)
                self.assertTrue(x.steps)
                asks, asked = R.ARMS[arm].asks, Provider(lambda request, n: text)
                assert asks is not None and R.ARMS[arm].arm.rule is not None
                t = R.ARMS[arm].arm.rule(
                    start, H.Unit.opened(A.H1), history, 0,
                    propose=lambda head, seen, n: asks(head, seen, asked, 9))
                self.assertEqual(t.projection.text, x.lineage.text)
                self.assertEqual((asked.samples, t.ledgers.rounds), ([9], 1))
                if arm == "L":
                    first = x.rounds[0].readings[-1].valid[0]
                    self.assertEqual(t.projection.text, first.document)

    def test_the_proposer_of_h1(self) -> None:
        """The alternatives in the order of the answer, None for a refused one, each stated on the
        lineage that was given."""
        evidence = H.Bench(JAM[TWICE].document)
        history = A.History(evidence.start, explored(TWICE, 30))
        t = R.look_s0(evidence, H.Unit.opened(A.S1), history, 0)
        lineage = t.projection.lineage                    # its cases have names of the log
        self.assertNotEqual(lineage.live, P.open_lineage(lineage.document()).live)
        fresh = P.open_lineage(lineage.document())
        mine = {c for n in lineage.nodes() for c in lineage.ids(n)} - {
            c for n in fresh.nodes() for c in fresh.ids(n)}
        chosen = [c for c in candidates(lineage) if any(getattr(op, "case", None) in mine
                                                        for op in c.operations)][:2]
        rng = random.Random(1)
        patches = [as_written(chosen[0], lineage, rng), [{"op": "replace_skill"}],
                   as_written(chosen[1], lineage, rng)]
        provider = Provider(lambda request, n: as_text(patches))
        got = R.alternatives(lineage, history.segment(0), provider, 4)
        self.assertEqual([g is None for g in got], [False, True, False])
        self.assertEqual(provider.samples, [4])
        many = Provider(lambda request, n: as_text([*patches, patches[0]]))
        self.assertEqual(R.alternatives(lineage, history.segment(0), many, 4), [])
        self.assertEqual(len(many.records), 2)            # a fourth one is a whole answer refused
        for operations, candidate in zip((got[0], got[2]), chosen):
            assert operations is not None
            self.assertEqual(P.apply(lineage, operations).text,
                             P.apply(lineage, candidate.operations).text)

    def test_the_proposer_of_h1_when_nothing_is_valid_or_there_is_no_answer(self) -> None:
        document = JAM[TWICE].document
        evidence = A.History(H.Bench(document).start, explored(TWICE, 10)).segment(0)
        lineage = P.open_lineage(document)
        for say, calls, given in ((nothing, 1, []), (lambda request, n: GARBAGE, 2, []),
                                  (lambda request, n: "", 2, [])):
            provider = Provider(say)
            self.assertEqual(R.alternatives(lineage, evidence, provider, 0), given)
            self.assertEqual(len(provider.records), calls)

        class Without:
            def complete(self, request: Any, sample: int, /) -> str:
                R.no_answer(request, "x")
        self.assertEqual(R.alternatives(lineage, evidence, Without(), 0), [])

    def test_a_second_request_of_a_round_without_an_answer(self) -> None:
        """The first answer of the round cannot be read and the second request has none: the round
        has no alternative, and the writer sends nothing more."""
        document = JAM[TWICE].document
        evidence = A.History(H.Bench(document).start, explored(TWICE, 10)).segment(0)
        ask = Asked(lambda request, n: None if n else GARBAGE)
        writer, lineage = R.Asking(4, "H1", ask), P.open_lineage(document)
        for _ in range(2):
            self.assertEqual(R.alternatives(lineage, evidence, writer, 4), [])
            self.assertEqual([(r["kind"], r["answer"] is None) for r in writer.rows],
                             [("request", False), ("revise", True)])
        self.assertEqual([q.unit for q in ask.questions], [4, 4])
        self.assertEqual([R.asks_on(rows) for rows in ([], writer.rows[:1], writer.rows)],
                         [True, True, False])
        # H0: a round without its last answer is no look of the statistics alone
        with_all = R.hybrid(lineage, evidence, None, 4)
        cut = R.hybrid(lineage, evidence, R.Asking(4, "H0", Asked(
            lambda request, n: None if n else GARBAGE)), 4)
        self.assertEqual((len(with_all) > 0, len(cut)), (True, 0))

    def test_an_answer_that_is_not_whole_is_not_read(self) -> None:
        """An alternative that could be read, in a completion that is cut, or of which nothing says
        that it is whole: the proposer gets an empty text, live and in a replay, and asks for the
        one revision. The answer is stored as it came and is not a failure of the provider."""
        document = JAM[TWICE].document
        evidence = A.History(H.Bench(document).start, explored(TWICE, 10)).segment(0)
        lineage = P.open_lineage(document)
        good = as_text([as_written(list(candidates(lineage))[3], lineage, random.Random(5))])
        self.assertEqual(len(R.alternatives(lineage, evidence, Provider(lambda r, n: good), 0)), 1)

        def script(ends: Sequence[Tuple[str, Any, Any]]) -> Provider:
            """The text, the end and the cut of every call."""
            def say(request: Any, n: int) -> str:
                return ends[n][0]
            provider = Provider(say)
            real = provider._answer

            def answer(request: Any, sample: int) -> str:
                text = real(request, sample)
                record = provider.records[-1]
                record.finish_reason, record.cut = ends[len(provider.records) - 1][1:]
                return text
            setattr(provider, "_answer", answer)
            return provider
        whole = (good, "stop", False)
        for n, (first, second, usable, given) in enumerate((
                (whole, None, [True], 1),
                ((good, "length", True), whole, [False, True], 1),
                ((good, "content_filter", False), whole, [False, True], 1),
                ((good, "length", False), whole, [False, True], 1),
                ((good, None, None), whole, [False, True], 1),
                (("", "stop", False), whole, [False, True], 1),
                ((" \n", "stop", False), whole, [False, True], 1),
                ((good[:-9], "length", True), whole, [False, True], 1),
                ((good, "length", True), (good, "length", True), [False, False], 0),
                ((GARBAGE, "stop", False), (good, "length", True), [True, False], 0))):
            with self.subTest(n):
                provider = script([first, *([] if second is None else [second])])
                x = R.Sender(provider, R.Ledger(self.root / str(n) / "ledger.jsonl"),
                             R.Answers(self.root / str(n) / "answers"))
                live, again = R.Asking(4, "H1", x.ask), R.Asking(4, "H1", x.answers.stored)
                for writer in (live, again):
                    self.assertEqual(len(R.alternatives(lineage, evidence, writer, 4)), given)
                    self.assertEqual([r["usable"] for r in writer.rows], usable)
                self.assertEqual(live.rows, again.rows)
                self.assertEqual([x.answers.of(4)[r["request"]]["completion"] for r in live.rows],
                                 [first[0], *([] if second is None else [second[0]])])
                counts = x.ledger.counts()
                self.assertEqual((counts["attempts known to be billed"], counts["pauses"]),
                                 (len(usable), 0))

    def test_a_cut_answer_of_one_arm_is_cut_for_every_arm(self) -> None:
        """The first answer that each arm gets is cut. L and H0 make the same request: it is sent
        once and read by neither, and their revision is one request too. H1 has another one."""
        provider = Provider(repaired)
        real = provider._answer

        def answer(request: Any, sample: int) -> str:
            text = real(request, sample)
            if isinstance(request, RepairRequest):
                provider.records[-1].finish_reason, provider.records[-1].cut = "length", True
            return text
        setattr(provider, "_answer", answer)
        s = R.Sender(provider, R.Ledger(self.root / "ledger.jsonl"),
                     R.Answers(self.root / "answers"))
        x = self.working(WRONG, ("L", "H0", "H1"), s.ask, 10)
        self.go(x)
        rows = {a["arm"]: a["requests"] for a in x.finish()["arms"]}
        self.assertEqual({arm: [(r["kind"], r["usable"], r["reused"]) for r in mine]
                          for arm, mine in rows.items()}, {
            arm: [("request", False, arm == "H0"), ("revise", True, arm == "H0")] for arm in rows})
        self.assertEqual([[r["request"] for r in rows[a]] for a in ("L",)],
                         [[r["request"] for r in rows["H0"]]])
        self.assertEqual(len(provider.records), 4)

    def test_a_failure_of_the_software_is_no_refused_alternative(self) -> None:
        """T14's reader takes every exception of the loader for a refusal of the model. An
        alternative is lost only when its document breaks a rule: here the loader runs out of
        memory at one alternative or at both, in the arms L, H0 and H1; and a document outside of
        the grammar is refused as before."""
        document = JAM[TWICE].document
        evidence = A.History(H.Bench(document).start, explored(TWICE, 10)).segment(0)
        lineage = P.open_lineage(document)
        two = [as_written(c, lineage, random.Random(5)) for c in list(candidates(lineage))[3:5]]
        text = as_text(two)
        real, own = score.accept, P.open_lineage(document).text

        def failing(times: int) -> Callable[..., Any]:
            left = [times]

            def loaded(given: Any, stamp: Any) -> Any:
                if P.open_lineage(given).text != own and left[0]:
                    left[0] -= 1
                    raise MemoryError
                return real(given, stamp)
            return loaded
        for propose in (R.first_valid, R.hybrid, R.alternatives):
            for times in (1, len(two)):
                with self.subTest(propose.__name__, times=times), mock.patch.object(
                        score, "accept", failing(times)), self.assertRaisesRegex(
                        R.Refused, "breaks no rule"):
                    propose(lineage, evidence, Provider(lambda request, n: text), 0)
        broken = {**document, "domain": {**document["domain"], "skills": []}}
        R.confirmed(broken)
        with self.assertRaisesRegex(R.Refused, "breaks no rule"):
            R.confirmed(document)

    def test_an_alternative_without_a_price_is_none(self) -> None:
        document = with_reset()
        text = as_text([[deletion("Reset", "done")], [deletion("Press", "down")]])
        got = R.alternatives(P.open_lineage(document), all_go_out(document),
                             Provider(lambda request, n: text), 0)
        self.assertEqual([g is None for g in got], [True, False])

    def test_an_episode_begins_after_the_hold_and_a_sample_is_its_unit(self) -> None:
        """A worker that is told to hold stands before each episode, and an arm cannot ask under
        the number of another unit."""
        order: List[str] = []
        run = R.Run(self.root / "held", R.development(D.JAM, [WRONG], ("P",), horizon=10,
                                                      episodes=(1, 2)), R.qmdp())
        x, real = R.Working(run.job, run.units[0], R._nobody, lambda: order.append("hold")), \
            L.run_episode
        self.run_ = run

        def noted(*given: Any, **named: Any) -> L.Ran:
            if named.get("unit", "").endswith("/P"):
                order.append("episode")
            return real(*given, **named)
        with mock.patch.object(L, "run_episode", noted):
            self.go(x)
        self.assertEqual(order, ["hold", "episode"] * 10)
        with self.assertRaisesRegex(R.Refused, "sample number"):
            R.Asking(0, "H1", Asked(nothing)).complete(question(0, 0).request, 1)

    def test_a_round_is_spent_when_its_deployment_fails(self) -> None:
        """The look at 10 of every arm asks and is aborted by its solve. No later look asks this
        round again, and the unit still has three rounds and no more."""
        ask = Asked(nothing)
        x = self.working(WRONG, ("L", "H1"), ask)

        def broken(m: R.Member, solved: R.Solved) -> R.Solved:
            return R.Solved(None, "no") if len(m.session.evidence) == 10 else solved
        self.go(x, broken)
        for m in x.members:
            self.assertEqual([(f["look"], f["end"]) for f in m.session.failures], [(0, 10)])
            rounds = [r for _, r, kind in ask.of(m.name) if kind == "request"]
            self.assertEqual(rounds, list(range(len(rounds))))
            self.assertLessEqual(len(rounds), 3)
        self.assertEqual([[e for e, _, _ in ask.of(a)] for a in ("L", "H1")],
                         [[10, 20, 40], [10, 20]])

    def test_a_round_is_not_asked_twice_after_a_restart(self) -> None:
        """The process dies while the first request of L is in flight. A session opened again on
        the same stores asks the same request, whose stored answer the sender gives, as the same
        round: no round is spent twice and none is lost (A.13, 3)."""
        def dying(question: R.Question) -> Json:
            raise Cut
        x = self.working(TWICE, ("L",), dying)
        x.members[0].give(self.run_.policies.of(x.advance()).popitem()[1], DP.TEST_QMDP)
        with self.assertRaises(Cut):
            x.advance()
        ask = Asked(nothing)
        x.members = [R.Member(x, "L", ask, lambda: None)]
        self.go(x)
        self.assertEqual([k["end"] for k in x.members[0].session.looks], [10, 20, 30, 40])
        self.assertEqual(ask.of("L"), [(10, 0, "request"), (20, 1, "request"), (30, 2, "request")])
        self.assertEqual([r["round"] for r in x.members[0].writer.rows], [0, 1, 2])

    def test_faults(self) -> None:
        """An episode of class A and one of class B: a unit reports each with its class. After the
        one of class B nothing is tested, so H1 asks nothing; L has no test and asks on."""
        real, faulty = L.run_episode, {2: PlannerFails, 6: MonitorFails}

        def run(*given: Any, **named: Any) -> L.Ran:
            if named["position"] not in faulty or "unit" not in named:      # not a learning one
                return real(*given, **named)
            return real(*given, **named, loop_class=faulty[named["position"]])
        ask = Asked(nothing)
        x = self.working(TWICE, ("P", "L", "H1"), ask, 20)
        with mock.patch.object(L, "run_episode", run):
            self.go(x)
        self.assertEqual((ask.of("L"), ask.of("H1")),
                         ([(10, 0, "request"), (20, 1, "request")], []))
        for arm in x.finish()["arms"]:
            self.assertEqual((arm["row"]["faults"], arm["row"]["fault_affected"]),
                             ([[2, "A"], [6, "B"]], True))

    def test_an_arm_without_an_answer_asks_nothing_more(self) -> None:
        """16.4: the first request of L has no answer. The unit and arm goes on to the horizon and
        asks nothing more, H0 with the same request is incomplete too, and P is complete."""
        first: List[str] = []

        def say(request: Any, n: int) -> Optional[str]:
            first.append(repair_prompt_hash(request)) if not first else None
            return None if repair_prompt_hash(request) == first[0] else nothing(request)
        ask = Asked(say)
        x = self.working(TWICE, ("P", "L", "H0"), ask, 20)
        self.go(x)
        self.assertEqual((ask.of("L"), ask.of("H0")), ([(10, 0, "request")],) * 2)
        parts = {a["arm"]: a for a in x.finish()["arms"]}
        self.assertEqual({a: p["row"]["complete"] for a, p in parts.items()},
                         {"P": True, "L": False, "H0": False})
        self.assertEqual({a: sum(n for *_, n in p["row"]["episodes"]) for a, p in parts.items()},
                         {"P": 20, "L": 20, "H0": 20})
        self.assertEqual([(r["reused"], r["attempts"], r["answer"]) for a in ("L", "H0")
                          for r in parts[a]["requests"]], [(False, 3, None), (True, 0, None)])


# ── 5. policies, units and workers ──────────────────────────────────────────────────────────
def batches(real: R.Solver, change: Callable[[int, List[Optional[bytes]]], List[Optional[bytes]]]
            ) -> Tuple[R.Solver, List[int]]:
    """A solver whose n-th batch is changed, and the sizes of its batches."""
    sizes: List[int] = []

    def batch(tables: Sequence[bytes], settings: bytes) -> Sequence[Optional[bytes]]:
        sizes.append(len(tables))
        return change(len(sizes) - 1, list(real.batch(tables, settings)))
    return dataclasses.replace(real, batch=batch), sizes


class TestPolicies(Case):

    def wants(self) -> Dict[str, bytes]:
        found = [DP.solver_input(DP.deployment_tables(s.document, DP.prior_values(s.document)))
                 for s in list(JAM.values())[:4]]
        return {DP.sha256(t): t for t in found}

    def test_the_missing_ones_are_solved_in_one_batch_and_kept(self) -> None:
        solver, sizes = batches(R.qmdp(), lambda n, made: made)
        wants = self.wants()
        self.assertGreaterEqual(len(wants), 3)
        x = R.Policies(solver, self.root)
        first = dict(list(wants.items())[:1])
        x.of(first)
        found = x.of(wants)
        self.assertEqual(sizes, [1, len(wants) - 1])
        for digest, solved in found.items():
            assert solved.policy is not None
            self.assertEqual(DP.read_binding(solved.policy, DP.TEST_QMDP).tables_sha256, digest)
        self.assertEqual(R.Policies(solver, self.root).of(wants), found)
        self.assertEqual(len(sizes), 2)

    def test_a_model_without_a_policy_is_solved_once_more_alone(self) -> None:
        for bad, name in ((lambda made: [None, *made[1:]], "none"),
                          (lambda made: [made[1], *made[1:]], "of another model"),
                          (lambda made: [b"{", *made[1:]], "broken off")):
            with self.subTest(name):
                solver, sizes = batches(R.qmdp(), lambda n, made: bad(made) if n == 0 else made)
                found = R.Policies(solver, self.root / name).of(self.wants())
                self.assertEqual(sizes, [len(found), 1])
                self.assertTrue(all(x.policy is not None for x in found.values()))
                for digest, x in found.items():
                    self.assertEqual(DP.read_binding(x.policy or b"", DP.TEST_QMDP).tables_sha256,
                                     digest)

    def test_a_second_failure_is_an_outcome_of_that_model_alone(self) -> None:
        wants = self.wants()
        lost = sorted(wants)[0]
        other = DP.qmdp_policy(R.Tables.from_json(json.loads(wants[sorted(wants)[1]])))
        for policy, reason in ((None, "no policy"), (other, "refused")):
            def batch(tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
                return [policy if DP.sha256(t) == lost else p
                        for t, p in zip(tables, R.qmdp().batch(tables, settings))]
            x = R.Policies(dataclasses.replace(R.qmdp(), batch=batch), self.root / reason)
            alone = R.Policies(x.solver, self.root / f"{reason}-1")
            found = x.of(wants)
            self.assertEqual({d for d, s in found.items() if s.policy is None}, {lost})
            self.assertIn(reason, found[lost].reason)
            self.assertEqual(alone.of({lost: wants[lost]})[lost], found[lost])


    def test_the_process_is_opt_in(self) -> None:
        with mock.patch.dict(os.environ, {"MAAOS_JULIA": "0"}), \
                mock.patch.object(subprocess, "Popen", side_effect=Fired), \
                self.assertRaisesRegex(R.Refused, "MAAOS_JULIA=1"):
            R.solve_batch([b"{}"], b"{}")


class TestUnits(Case):

    def run_(self, folder: str, arms: Sequence[str] = ("P",), names: Sequence[str] = (WRONG,),
             solver: Optional[R.Solver] = None, **given: Any) -> R.Run:
        return R.Run(self.root / folder, R.development(
            D.JAM, names, arms, **{"horizon": 10, "episodes": (1, 2), **given}),
            solver or R.qmdp())

    def test_a_failed_solve_is_an_outcome_of_its_look(self) -> None:
        """The look at 10 has no policy: it is recorded with its reason, the deployment before it
        stays in force and is the one that is evaluated."""
        lost: Set[bytes] = set()

        def batch(tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
            made = R.qmdp().batch(tables, settings)
            lost.update(tables if started else ())
            started.append(True)
            return [None if t in lost else p for t, p in zip(tables, made)]
        started: List[bool] = []
        run = self.run_("a", solver=dataclasses.replace(R.qmdp(), batch=batch))
        run.run()
        part = run.part(run.units[0])
        assert part is not None
        row = part["arms"][0]["row"]
        look, = row["looks"]
        head = part["arms"][0]["deployments"][0]["record"]["document"]
        self.assertEqual({k: x for k, x in look.items() if k != "decided"}, {
            "end": 10, "sequence": 1, "status": "refuted-unresolved", "stage": "solve",
            "failed": "solve: the solver gave no policy"})
        self.assertEqual(look["decided"], {"head": digests(head), "events": [], "documents": []})
        self.assertEqual([e["sequence"] for e in row["evaluations"]], [1])

    def test_episodes_that_are_not_what_was_counted(self) -> None:
        """A.11, 1 to 4, in the runner: a unit whose episodes are told in two ways is not stored. An
        attempt of an evaluation is lost where it is written down; a held-out set loses a record; its
        tally has another count than its lines."""
        encode, records, explore = V.encode, V.records_of, D.explore

        def shorter(rules: Any, attempts: Any) -> str:
            return encode(rules, attempts[1:])

        def lost(document: Json, episodes: Any) -> Any:
            found = records(document, episodes)
            if len(episodes) == 3:                        # the held-out ones
                found[next(r for r in found if r[0] == "step")] -= 1
            return +found

        def more(*given: Any) -> D.Explored:
            found = explore(*given)
            found.ends.most += 1
            return found
        for name, where, change, problem in (
                ("traces", (V, "encode"), shorter, "unit 0, the evaluation from 1000: episode"),
                ("record", (V, "records_of"), lost, "unit 0, held out: other steps than"),
                ("tally", (D, "explore"), more, "unit 0, held out: another greatest number")):
            with self.subTest(name):
                run = self.run_(name, ("P", "S1"), held_out=3)
                with mock.patch.object(*where, change), self.assertRaisesRegex(
                        L.HarnessError, problem):
                    run.run()
                self.assertIsNone(run.part(run.units[0]))
        run = self.run_("sound", ("P", "S1"), held_out=3)
        run.run()
        self.assertIsNotNone(run.part(run.units[0]))

    def test_a_change_whose_solve_fails_is_counted(self) -> None:
        """S1 on a start that a record contradicts: whenever its look holds a structural change the
        solver gives no policy. One document is deployed, and the row says what was decided."""
        run = self.run_("a", ("S1",), horizon=40)
        x = R.Working(run.job, run.units[0], R._nobody, lambda: None)
        decided = []
        while wants := x.advance():
            m, = x.members
            pending = m.session._pending
            assert pending is not None
            t = pending.transaction
            changes = 0 if t is None else V.structural(H.decided(m.session.bench, t))
            if changes:
                decided.append((t.evidence_end, changes, H.decided(m.session.bench, t)))
                m.give(R.Solved(None, "the solver gave no policy"), DP.TEST_QMDP)
            else:
                m.give(*run.policies.of(wants).values(), DP.TEST_QMDP)
        # the row is made from the journal on the disk, which has to be what the session holds
        path = m.session.journal.path
        whole = path.read_bytes()
        for change in (lambda r: r["decided"]["events"].clear(), lambda r: r.update(decided=None),
                       lambda r: r.update(stage="check"), lambda r: r.update(status="another"),
                       lambda r: r.update(kind="another")):
            lines = [json.loads(line) for line in whole.splitlines()]
            change(next(r for r in lines if r["kind"] == "failed"))
            path.write_bytes(b"".join(DP.canonical(r) + b"\n" for r in lines))
            with self.assertRaisesRegex(R.Refused, "the journal tells of other failed looks"):
                m.part()
        path.write_bytes(whole)
        row = x.finish()["arms"][0]
        self.assertTrue(decided)
        self.assertEqual([(k["end"], V.structural(k["decided"]), k["decided"])
                          for k in row["row"]["looks"] if k["failed"]], decided)
        self.assertEqual(len({digests(d["record"]["document"]) for d in row["deployments"]}), 1)
        self.assertTrue(all((k["stage"], k["decided"]) == (None, None)
                            for k in row["row"]["looks"] if not k["failed"]))

    def test_without_a_first_deployment_the_run_stops(self) -> None:
        solver = dataclasses.replace(R.qmdp(), batch=lambda tables, settings: [None] * len(tables))
        run = self.run_("a", solver=solver)
        with self.assertRaisesRegex(R.Refused, "no first deployment: 1 models"):
            run.run()
        self.assertIsNone(run.part(run.units[0]))
        with mock.patch.object(R.Run, "preflight"), \
                self.assertRaisesRegex(R.Refused, "unit 0, P: no first deployment"):
            run.run()                                # a unit does not go on without it either

    def test_every_first_deployment_is_solved_before_an_episode_or_a_request(self) -> None:
        """Of three units the last one has a start that the solver cannot solve: nothing is asked
        and no episode is made. The arm T counts too."""
        good, bad = [s.id for s in D.jam_starts()[:2]]
        for arms, name, true in ((("P", "H1"), bad, False), (("P", "T"), good, True)):
            document = D.true_start(D.JAM).document if true else next(
                s for s in D.jam_starts() if s.id == bad).document
            refused = DP.solver_input(DP.deployment_tables(document, DP.true_values(
                D.true_bytes(D.JAM)) if true else DP.prior_values(document)))

            def batch(tables: Sequence[bytes], settings: bytes) -> List[Optional[bytes]]:
                return [None if t == refused else p
                        for t, p in zip(tables, R._qmdp_batch(tables, settings))]
            for live in (False, True) if not true else (False,):
                run = R.Run(self.root / f"{true}{live}", small(
                    (("P",), ("P", "H1"), arms), (good, good, name)),
                    dataclasses.replace(R.qmdp(), batch=batch), live=live)
                with self.subTest(true=true, live=live), \
                        mock.patch.object(L, "run_episode", side_effect=Fired), \
                        self.assertRaisesRegex(R.Refused, "no first deployment: 1 models"):
                    run.run(mock.Mock(side_effect=Fired))

    def test_two_processes_in_one_folder(self) -> None:
        with R.alone(self.root / "a"):
            with self.assertRaisesRegex(R.Refused, "another process works in a"):
                self.run_("a").run()
            with R.alone(self.root / "b"):
                pass
            code = ("import sys; from pathlib import Path; from tests import t15_runs as R\n"
                    "with R.alone(Path(sys.argv[1])): pass")
            done = subprocess.run([sys.executable, "-B", "-c", code, str(self.root / "a")],
                                  cwd=D.ROOT, capture_output=True, text=True)
            self.assertIn("another process works in a", done.stderr)
        self.run_("a").run()

    def test_the_protocol_names_the_settings_of_the_solver(self) -> None:
        protocol = small((("P",),))
        with self.assertRaisesRegex(R.Refused, "other solver settings"):
            R.Run(self.root, {**protocol, "settings": D.settings().digest()}, R.qmdp())
        R.Run(self.root, protocol, R.qmdp())

    def test_the_two_readings_of_an_evaluation_episode_are_compared(self) -> None:
        """Every evaluation episode: break one reading of one of them, and the unit stops."""
        real, count = L.run_episode, iter(range(100))

        def other(*given: Any, **named: Any) -> L.Ran:
            ran = real(*given, **named)
            if named["seed"] >= D.evaluation_seed(D.DEVELOPMENT, 0, 0) and next(count) == at:
                skill, refused, arrived = ran.witnessed[0]
                ran = dataclasses.replace(ran, witnessed=((skill, refused, not arrived),
                                                          *ran.witnessed[1:]))
            return ran
        for at in (0, 1):
            count = iter(range(100))
            with mock.patch.object(L, "run_episode", other), \
                    self.assertRaisesRegex(L.HarnessError, f"evaluation episode {1_000 + at}"):
                self.run_(f"a{at}").run()

    def test_the_evaluation_is_of_the_registered_episodes(self) -> None:
        """At every scheduled look after it is over, with the registered seeds, once for a
        deployment and seed; START and T with their one deployment."""
        self.assertEqual(R.evaluated(N.SCHEDULED, {str(e): len(r) for e, r in
                                                   D.EVALUATED.items()}), dict(D.EVALUATED))
        real, base = L.run_episode, D.evaluation_seed(D.DEVELOPMENT, 0, 0)
        seeds: List[int] = []
        greedy: List[Tuple[str, str, int]] = []

        def noted(setup: Any, here: N.InForce, **named: Any) -> L.Ran:
            if named["seed"] < base:
                seeds.append(named["seed"])
            else:
                greedy.append((here.digest, here.policy_sha256, named["seed"] - base))
            return real(setup, here, **named)
        run = self.run_("a", ("START", "P", "S1", "T"), horizon=20, episodes=(2, 3))
        with mock.patch.object(L, "run_episode", noted):
            run.run()
        part = run.part(run.units[0])
        assert part is not None
        rows = {a["arm"]: a["row"] for a in part["arms"]}
        for arm, row in rows.items():
            self.assertEqual([(e["end"], e["first"], len(e["traces"]))
                              for e in row["evaluations"]], [(10, 0, 2), (20, 1_000, 3)])
            sequences = [e["sequence"] for e in row["evaluations"]]
            self.assertEqual(sequences, [1, 1] if arm in ("START", "T") else [2, 3])
        due = {(d["receipt"]["deployment"], e["policy"], i) for a in part["arms"]
               for d in a["deployments"] for e in a["row"]["evaluations"]
               if e["sequence"] == d["receipt"]["sequence"]
               for i in ((0, 1) if e["end"] == 10 else (1_000, 1_001, 1_002))}
        self.assertEqual(sorted(greedy), sorted(due))
        self.assertEqual(set(seeds), {D.learning_seed(D.DEVELOPMENT, 0, e) for e in range(20)})
        times = R.read_canonical(self.root / "a" / "times" / "unit_0.json")
        self.assertEqual(sum(x["evaluation episodes"] for x in times.values()), len(greedy))

    def test_the_key_of_an_evaluation(self) -> None:
        """Decision 8: the deployment's digest with the sha256 of its policy file, and the seeds.
        Two deployments of one model with one policy are evaluated each by itself."""
        run = self.run_("a")
        x = R.Working(run.job, run.units[0], R._nobody, lambda: None)
        x.members[0].give(*run.policies.of(x.advance()).values(), DP.TEST_QMDP)
        here = x.members[0].session.in_force()
        for changed, count in (
                ({}, 2), ({}, 2), ({"digest": "0" * 64}, 4), ({"policy_sha256": "0" * 64}, 6)):
            letters = x.traces(dataclasses.replace(here, **changed), range(2))
            self.assertEqual((len(letters), x.evaluated), (2, count))
        x.traces(here, range(1, 3))
        self.assertEqual(x.evaluated, 8)

    def test_a_unit_without_a_static_arm(self) -> None:
        """The arms are those of the rows of the units. Units without START or T, and one with a
        single arm, are run, stored, written, evaluated and verified."""
        protocol = small((("P", "S1", "S1h"), ("S1h", "P"), ("S0-100",)), (WRONG,) * 3, held_out=2,
                         open_loop_units=1)
        run = R.Run(self.root / "a", protocol, R.qmdp())
        R.replay(run)
        self.assertEqual([[a["arm"] for a in (run.part(u) or {})["arms"]] for u in run.units],
                         [["P", "S1", "S1h"], ["S1h", "P"], ["S0-100"]])
        evaluated(run.raw)
        said = I.verify(run.raw, stream, fixture=True, policies=run.folder / "blobs")
        self.assertEqual(said["unit arms"], 6)

    def test_a_work_directory_of_another_unit_is_refused(self) -> None:
        run = self.run_("a", names=(WRONG, TWICE))
        one, two = run.units
        first = R.Working(run.job, one, R._nobody, lambda: None)
        folder = run.job.work_of(one.unit)
        self.assertEqual(folder.name, "development-0")
        with self.assertRaisesRegex(R.Refused, "another process works in development-0"):
            R.Working(run.job, one, R._nobody, lambda: None)
        first.close()
        R.Working(run.job, one, R._nobody, lambda: None).close()    # its own: it goes on
        folder.rename(run.job.work_of(two.unit))
        with self.assertRaisesRegex(R.Refused, "of another unit"):
            R.Working(run.job, two, R._nobody, lambda: None)
        with self.assertRaisesRegex(R.Refused, "of another unit"):
            other = self.run_("a", names=(WRONG, TWICE), horizon=20)
            run.job.work_of(two.unit).rename(folder)
            R.Working(other.job, one, R._nobody, lambda: None)
        with self.assertRaisesRegex(R.Refused, "or other code"):
            R.Working(dataclasses.replace(run.job, code="0" * 64), one, R._nobody, lambda: None)
        (folder / "unit.json").unlink()
        with self.assertRaisesRegex(R.Refused, "of no unit"):
            R.Working(run.job, one, R._nobody, lambda: None)
        self.assertTrue((folder / "P" / "unit.jsonl").is_file())

    def test_a_worker_that_dies_stops_the_run_with_its_unit(self) -> None:
        """Killed from outside between two pieces of work; and one whose memory runs out."""
        run = self.run_("a", names=(WRONG, TWICE), horizon=40)
        begun: List[R.Crew] = []

        def kill() -> None:
            victim = begun[0].hired[1]
            if victim.unit is not None and victim.process.is_alive():
                os.kill(victim.process.pid or 0, signal.SIGKILL)
        with self.assertRaisesRegex(R.WorkerFailed, "unit 1: its worker died"):
            run.run(workers=2, watch=kill, hired=begun.append)
        self.assertFalse(any(w.process.is_alive() for w in begun[0].hired))
        self.assertEqual(multiprocessing.active_children(), [])
        with mock.patch.object(R, "WORKER_MEMORY", 1), \
                self.assertRaisesRegex(R.Refused, "4 workers"):
            run.run(workers=4)

    def test_what_a_worker_raises_is_raised_with_its_unit(self) -> None:
        run = self.run_("a", names=(WRONG,))
        job = dataclasses.replace(run.job, starts={})
        run.job = job
        with mock.patch.object(R.Run, "preflight"), \
                self.assertRaisesRegex(R.WorkerFailed, "(?s)unit 0: .*KeyError"):
            run.run(workers=1)

    def test_the_machine_is_watched_between_pieces_of_work(self) -> None:
        def tired() -> None:
            raise L.OutOfMemoryBudget("x")
        for workers in (0, 1):
            with self.assertRaises(L.OutOfMemoryBudget):
                self.run_("a").run(workers=workers, watch=tired)
        self.assertEqual(multiprocessing.active_children(), [])


# ── 6. the live pass, the replay and the raw files ──────────────────────────────────────────
#: The arms of the two units of the run below: every rule and every way to ask.
MIXED = ("START", "P", "S1", "L", "H0", "T"), ("L", "H1")


def small(arms: Sequence[Sequence[str]], names: Sequence[str] = (WRONG, WRONG), **given: Any
          ) -> Json:
    """A development protocol whose units have the arms given for each."""
    plan = {"horizon": 10, "episodes": (1, 2), **given}
    made = [R.development(D.JAM, [name], a, **plan) for name, a in zip(names, arms)]
    units = [{**m["units"][0], "unit": u, "stream": u} for u, m in enumerate(made)]
    return {**made[0], "starts": {k: v for m in made for k, v in m["starts"].items()},
            "units": units}


def stream(item: str) -> Tuple[Any, int]:
    """A stream of the tests in the place of the registered one."""
    return T.generator("test", "runs", item), 399


def evaluated_by(evaluate: Callable[..., Json]) -> Callable[..., Json]:
    """With the stream of the tests, for the evaluator and for the verifier that it asks."""
    def evaluated_(folder: Path, check: Any = lambda place: I.verify(place, stream, fixture=True),
                   reference: Optional[Path] = None, checked: Optional[R.Chain] = None) -> Json:
        with mock.patch.object(T, "analysis_stream", lambda item, data: stream(item)[0]), \
                mock.patch.object(T, "B_REGISTERED", 399):
            return evaluate(folder, check, reference, checked)
    return evaluated_


def evaluated(folder: Path) -> Json:
    return evaluated_by(R.evaluate)(folder)


def files(folder: Path) -> Dict[str, bytes]:
    """The files of a folder, without the times."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*"))
            if p.is_file() and not p.name.startswith("times_")}


def silent_once(unit: int) -> Provider:
    """`repaired`, but the first request of a unit never has an answer."""
    lost: List[str] = []

    def say(request: Any, n: int) -> Any:
        if provider.samples[-1] == unit and not lost:
            lost.append(repair_prompt_hash(request))
        return None if repair_prompt_hash(request) in lost else repaired(request)
    provider = Provider(say)
    return provider


class TestAWholeRun(unittest.TestCase):
    """A live pass on two units, then its replays."""

    @classmethod
    def setUpClass(cls) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-whole-")
        cls.addClassCleanup(place.cleanup)
        cls.root = Path(place.name)
        cls.protocol = small(MIXED, horizon=20, episodes=(2, 3), held_out=4, open_loop_units=2)
        cls.provider = silent_once(1)
        clock = Clock()
        # the live pass makes no evaluation episode and no held-out one
        with mock.patch.object(D, "evaluation_seed", side_effect=Fired), \
                mock.patch.object(D, "held_out_seed", side_effect=Fired):
            cls.said = R.collect(cls.new("live-work", live=True), R.Live(cls.root / "live"),
                                 cls.provider, {"dspy": "0"}, clock=clock, sleep=clock.sleep)
        cls.sent = len(cls.provider.records)
        cls.one = cls.replayed("one")

    @classmethod
    def new(cls, name: str, **given: Any) -> R.Run:
        return R.Run(cls.root / name, cls.protocol, R.qmdp(), **given)

    @classmethod
    def replayed(cls, name: str, **given: Any) -> R.Run:
        run = cls.new(name)
        R.replay(run, R.Live(cls.root / "live"), **given)
        return run

    @classmethod
    def one_raw(cls) -> V.RawRun:
        return V.RawRun.load(cls.one.raw)

    def test_the_evidence_of_a_look_is_its_own(self) -> None:
        """The raw row of a unit gives each look the records since the one before it."""
        raw, seen = self.one_raw(), 0
        for row in raw.unit_arms:
            ends = [k["end"] for k in row["looks"]]
            begun = [sum(n for i, n in w if raw.records[i][0] == "initial") for w in row["evidence"]]
            self.assertEqual(row["tally"]["stops"], [])
            self.assertEqual(begun, [b - a for a, b in zip([0, *ends], ends)])
            seen += len(ends) > 1
        self.assertGreater(seen, 0)

    def test_the_live_pass_leaves_answers_and_a_ledger(self) -> None:
        """And says counts, and nothing of an answer."""
        self.assertEqual({n.split("/")[0] for n in files(self.root / "live")},
                         {"header.json", "ledger.jsonl", "answers"})
        self.assertFalse((self.root / "live-work" / "raw").exists())
        self.assertEqual(set(self.said), {
            "logical requests", "provider attempts", "attempts known to be billed",
            "attempts whose billing is not known", "pauses", "interrupted cycles",
            "requests without an answer", "seconds paused", "outages"})
        outages = self.said["outages"]
        self.assertEqual([(o["unit"], o["cycles"], o["answered"]) for o in outages],
                         [(1, 2, False)])
        self.assertEqual(set(outages[0]["arms"]), {r["arm"] for r in self.one_raw().requests
                                                   if r["request"] == outages[0]["request"]})
        self.assertTrue(all(isinstance(x, (int, float)) for k, x in self.said.items()
                            if k != "outages"))
        self.assertEqual((self.said["pauses"], self.said["requests without an answer"]), (1, 1))
        self.assertEqual(self.said["provider attempts"], self.provider.attempts)
        self.assertEqual(self.said["attempts known to be billed"],
                         self.said["logical requests"] - 1)
        part = R.read_canonical(self.root / "live-work" / "parts" / "unit_0.json")
        self.assertEqual((part["arms"], part["held_out"], part["of"]["live"]), (None, None, True))

    def test_a_replay_sends_nothing_and_gives_the_same_files(self) -> None:
        """With two workers, each unit alone and in the other order: byte for byte, manifests
        included. No unit is computed again that is finished."""
        other = self.new("two")
        live = R.Live(self.root / "live")
        other.answers = live.read(other.sha256, CODE, False)[1]
        other.begin()
        other.run(other.answers.stored, units=other.units[::-1], workers=2, team=1)
        with mock.patch.object(R, "Hired", side_effect=Fired):
            R.replay(self.new("two"), live, workers=2)
        self.assertEqual(files(self.root / "two" / "raw"), files(self.one.raw))
        self.assertEqual(files(self.root / "two" / "blobs"), files(self.root / "one" / "blobs"))
        self.assertEqual(len(self.provider.records), self.sent)
        self.assertEqual([p.name for p in (self.root / "two" / "work").iterdir()], [])
        with self.assertRaisesRegex(R.Refused, "the run is finished"):
            R.replay(self.new("two"), live)

    def test_the_rows_say_what_16_4_says(self) -> None:
        """The arm that asked for what has no answer is incomplete, and has all its episodes; the
        arm that sent a request carries its attempts, and the ledger has every other use of it."""
        run = V.RawRun.load(self.one.raw)
        rows = {(r["unit"], r["arm"]): r for r in run.unit_arms}
        lost = {(r["unit"], r["arm"]) for r in run.requests if r["answer"] is None}
        self.assertEqual(lost, {(1, "L")})             # the other arm of the unit asked on
        self.assertTrue([r for r in run.requests if (r["unit"], r["arm"]) == (1, "H1")])
        for key, row in rows.items():
            self.assertEqual(row["complete"], key not in lost)
            self.assertEqual(sum(n for *_, n in row["episodes"]),
                             0 if key[1] in ("START", "T") else 20)
        sent = {(r["unit"], r["request"]): r for r in run.requests if not r["reused"]}
        self.assertEqual(len(sent), self.said["logical requests"])
        self.assertEqual(sum(r["attempts"] for r in run.requests), self.provider.attempts)
        ledger = R.Live(self.root / "live").read(self.one.sha256, CODE, False)[0]
        self.assertEqual(
            sorted((r["unit"], r["request"], r["arm"], r["end"], r["round"]) for r in run.requests),
            sorted((*key, *use) for key, uses in ledger.uses.items() for use in uses))
        self.assertEqual({(r["unit"], r["request"], r["arm"], r["end"]) for r in run.requests
                          if not r["reused"]}, {(*key, e["arm"], e["end"])
                                                for key, e in ledger.sent.items()})

    def test_the_verifier_takes_the_run_and_no_changed_number(self) -> None:
        blobs = self.root / "one" / "blobs"
        evaluated(self.one.raw)
        said = I.verify(self.one.raw, stream, fixture=True, policies=blobs)
        self.assertEqual((said["unit arms"], said["policy files read"]),
                         (len(MIXED[0] + MIXED[1]), said["policies"]))

        def values(part: Json) -> None:
            part["arms"][2]["row"]["evidence"][0][0][1] += 1

        def letters(part: Json) -> None:
            part["arms"][2]["row"]["evaluations"][0]["traces"].pop()

        def attempts(part: Json) -> None:
            part["arms"][3]["requests"][0]["attempts"] = 0
        for change in (values, letters, attempts):
            with self.subTest(change.__name__):
                folder = self.root / f"changed-{change.__name__}"
                shutil.copytree(self.root / "one" / "parts", folder / "parts")
                shutil.copytree(self.root / "one" / "times", folder / "times")
                path = folder / "parts" / "unit_0.json"
                part = R.read_canonical(path)
                change(part)
                path.write_bytes(DP.canonical(part))
                run = self.new(folder.name)
                run.answers = self.one.answers
                run.begin()
                run.assemble(run.run_open_loop())
                with self.assertRaises((I.IntegrityError, ValueError, KeyError)):
                    evaluated(run.raw)
                    I.verify(run.raw, stream, fixture=True, policies=blobs)

    def test_a_run_is_evaluated_once_and_after_its_seal(self) -> None:
        run = self.new("unsealed")
        run.begin()
        with self.assertRaisesRegex(R.Refused, "not sealed"):
            R.evaluate(run.raw)

    def test_parts_of_other_files_are_refused(self) -> None:
        """A part is of one protocol, one solver and one file of answers."""
        answers = self.one.answers
        assert answers is not None
        unit = self.one.units[0]
        self.assertIsNotNone(self.one.part(unit))
        for name, change in {
                "other answers": lambda x: setattr(x, "answers", None),
                "other protocol": lambda x: setattr(x, "sha256", "0" * 64),
                "other settings": lambda x: setattr(x, "solver", dataclasses.replace(
                    x.solver, settings=R.julia().settings)),
                "a live pass": lambda x: setattr(x, "live", True)}.items():
            with self.subTest(name), self.assertRaisesRegex(R.Refused, "other files"):
                run = self.new("one", answers=R.Answers(answers.folder))
                change(run)
                run.part(unit)
        parts = self.root / "one" / "parts"
        moved = self.new("moved", answers=answers)
        (self.root / "moved" / "parts").mkdir(parents=True)
        part = R.read_canonical(parts / "unit_1.json")
        (self.root / "moved" / "parts" / "unit_0.json").write_bytes(DP.canonical(
            {**part, "of": self.one._bound(unit)}))
        with self.assertRaisesRegex(R.Refused, "of another unit"):
            moved.part(unit)
        for of in ({}, {"of": None}, {"of": {}}):         # a part that does not say what it is of
            (self.root / "moved" / "parts" / "unit_0.json").write_bytes(DP.canonical(
                {**{k: v for k, v in part.items() if k != "of"}, **of}))
            with self.assertRaisesRegex(R.Refused, "computed by other code"):
                moved.part(unit)
        own = R.read_canonical(parts / "unit_0.json")
        (self.root / "moved" / "parts" / "unit_0.json").write_bytes(DP.canonical(
            {**own, "unit": 1}))                          # its arms are those of unit 0
        with self.assertRaisesRegex(R.Refused, "of another unit"):
            moved.part(unit)
        (self.root / "moved" / "parts" / "unit_0.json").write_bytes(json.dumps(own).encode())
        with self.assertRaises(R.Refused):
            moved.part(unit)

    def test_a_replay_needs_the_end_of_the_pass_and_its_answers(self) -> None:
        """A pass that stands between two requests has open units: nothing is computed from it. An
        answer that changed after the end of the pass is refused."""
        whole = list(S.Journal(self.root / "live" / "ledger.jsonl").read())
        self.assertEqual([e["event"] for e in whole].index("ended"), len(whole) - 1)
        self.assertEqual({e["run"] for e in whole if e["event"] == "sent"}, {DP.sha256(
            (self.root / "live" / "header.json").read_bytes())})
        for name, change, reason in (
                ("not-ended", lambda place: (place / "ledger.jsonl").write_bytes(b"".join(
                    DP.canonical(e) + b"\n" for e in whole[:-1])), "has not ended"),
                ("edited", lambda place: self._edit(place / "answers" / "unit_0.jsonl"),
                 "at the end of the pass"),
                ("other-header", lambda place: (place / "header.json").write_bytes(DP.canonical({
                    **R.read_canonical(place / "header.json"), "more": 1})), "another live run")):
            with self.subTest(name):
                place = self.root / name
                shutil.copytree(self.root / "live", place)
                change(place)
                run = self.new(f"of-{name}")
                with self.assertRaisesRegex(R.Refused, reason):
                    R.replay(run, R.Live(place))
                self.assertFalse((run.folder / "parts").exists())

    @staticmethod
    def _edit(path: Path) -> None:
        lines = [json.loads(x) for x in path.read_bytes().splitlines()]
        path.write_bytes(b"".join(DP.canonical({**x, "completion": f"{x['completion']} "}) + b"\n"
                                  for x in lines))

    def test_a_pass_that_ended_is_taken_again_and_sends_nothing(self) -> None:
        place, clock, provider = self.root / "again", Clock(), Provider(Fired)
        shutil.copytree(self.root / "live", place)
        said = R.collect(self.new("again-work", live=True), R.Live(place), provider,
                         {"dspy": "0"}, clock=clock, sleep=clock.sleep)
        self.assertEqual((said["logical requests"], len(provider.records)),
                         (self.said["logical requests"], 0))
        self.assertEqual(files(place), files(self.root / "live"))
        run = self.new("part-of-it", live=True)
        with self.assertRaisesRegex(R.Refused, "is not finished"):
            R.collect(run, R.Live(self.root / "part"), silent_once(1), {"dspy": "0"}, clock=clock,
                      sleep=clock.sleep, units=run.units[:1])

    def test_a_folder_is_of_one_protocol(self) -> None:
        other = small(MIXED[:1], horizon=20, episodes=(2, 3))
        self.new("bound").begin()
        self.new("bound").begin()                                   # the same one again
        with self.assertRaisesRegex(R.Refused, "another protocol"):
            R.Run(self.root / "bound", other, R.qmdp()).begin()
        with self.assertRaisesRegex(R.Refused, "another protocol"):
            R.Live(self.root / "live").read(R.Run(self.root / "x", other, R.qmdp()).sha256, CODE,
                                            False)
        with self.assertRaisesRegex(R.Refused, "the live run was made by other code"):
            R.Live(self.root / "live").read(self.one.sha256, "0" * 64, False)

    def test_a_header_that_was_being_written(self) -> None:
        """Nothing was sent then, and the same pass begins again."""
        live, asked = R.Live(self.root / "cut header"), R.asked_with({"dspy": "0"})
        with mock.patch.object(os, "replace", side_effect=Cut), self.assertRaises(Cut):
            live.open(self.one.sha256, CODE, asked, R.MOST_REQUESTS)
        self.assertEqual([p.name for p in live.folder.iterdir()], [".tmp-header.json"])
        live.open(self.one.sha256, CODE, asked, R.MOST_REQUESTS)
        self.assertEqual([p.name for p in live.folder.iterdir() if p.is_file()], ["header.json"])
        (self.root / "other files").mkdir()
        (self.root / "other files" / "ledger.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(R.Refused, "without its header"):
            R.Live(self.root / "other files").open(self.one.sha256, CODE, asked, R.MOST_REQUESTS)

    def test_a_live_folder_is_of_one_run(self) -> None:
        live, asked = R.Live(self.root / "live"), R.asked_with({"dspy": "0"})
        live.open(self.one.sha256, CODE, asked, R.MOST_REQUESTS)
        for given in ((("0" * 64), CODE, asked, R.MOST_REQUESTS),
                      (self.one.sha256, "0" * 64, asked, R.MOST_REQUESTS),
                      (self.one.sha256, CODE, asked, 100),
                      (self.one.sha256, CODE, R.asked_with({"dspy": "1"}), R.MOST_REQUESTS)):
            with self.assertRaisesRegex(R.Refused, "another live run"):
                live.open(*given)
        for ceiling in (0, R.MOST_REQUESTS + 1):
            with self.assertRaisesRegex(R.Refused, "at most"):
                R.Live(self.root / "new").open(self.one.sha256, CODE, asked, ceiling)
        (self.root / "strange").mkdir()
        (self.root / "strange" / "ledger.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(R.Refused, "without its header"):
            R.Live(self.root / "strange").open(self.one.sha256, CODE, asked, 100)
        # the prompt is the one of T14's protocol, unchanged
        t14 = json.loads((D.ROOT / "docs/thesis/results/t14/protocol.json").read_bytes())
        self.assertEqual((asked["prompt"], asked["prompt_sha256"]),
                         (t14["prompt"], t14["prompt sha256"]))
        self.assertEqual((asked["model"], asked["options"]),
                         (t14_runs.MODEL, t9_live.repair_options()))

    def test_a_replay_asks_for_what_is_stored_and_for_all_of_it(self) -> None:
        for name, change, reason in (                              # on the unit with fewer arms
                ("fewer", lambda lines: lines[1:], R.NotStored),
                ("more", lambda lines: [*lines, {**lines[0], "request": "0" * 64}], R.Refused)):
            with self.subTest(name):
                folder = self.root / f"answers-{name}"
                shutil.copytree(self.root / "live" / "answers", folder)
                path = folder / "unit_1.jsonl"
                lines = change([json.loads(x) for x in path.read_bytes().splitlines()])
                path.write_bytes(b"".join(DP.canonical(x) + b"\n" for x in lines))
                run = self.new(f"with-{name}", answers=R.Answers(folder))
                with self.assertRaises(reason):
                    run.run(R.Answers(folder).stored, units=run.units[1:])
                self.assertFalse((run.folder / "parts" / "unit_1.json").exists())
        with self.assertRaisesRegex(R.Refused, "there is no live run"):
            R.replay(self.new("without"))
        with self.assertRaisesRegex(R.Refused, "not a replay"):
            R.replay(self.new("w", live=True), R.Live(self.root / "live"))

    def test_the_answers_of_a_closed_set_are_committed_before_they_are_read(self) -> None:
        live = R.Live(self.root / "live")
        with mock.patch.object(R, "read_canonical", side_effect=Fired), \
                self.assertRaisesRegex(R.Refused, "is not committed"):
            live.read(self.one.sha256, CODE, True)
        asked: List[str] = []
        with mock.patch.object(R, "committed", lambda paths: asked.extend(p.name for p in paths)):
            live.read(self.one.sha256, CODE, True)
        self.assertEqual(sorted(asked), ["header.json", "ledger.jsonl", "unit_0.jsonl",
                                         "unit_1.jsonl"])

    def test_the_ceiling_stops_a_live_pass(self) -> None:
        provider, protocol = Provider(repaired), small((("L", "H1"),))
        for _ in range(2):
            with self.assertRaises(R.CeilingReached):
                R.collect(R.Run(self.root / "ceiling", protocol, R.qmdp(), live=True),
                          R.Live(self.root / "few"), provider, {}, requests=1)
        self.assertEqual(len(provider.records), 1)


def in_git(place: Path, *words: str) -> str:
    """In a repository of the test alone."""
    return subprocess.run(["git", "-C", str(place), "-c", "user.name=t", "-c", "user.email=t@t",
                           "-c", "commit.gpgsign=false", *words], check=True,
                          capture_output=True).stdout.decode()


class TestPublication(Case):
    """An evaluation is published whole or not at all, and a run stays ready for the next try
    (A.11, 6). The run has a unit with two arms, held-out episodes and a unit of the open loop."""

    @classmethod
    def setUpClass(cls) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-published-")
        cls.addClassCleanup(place.cleanup)
        cls.whole = Path(place.name) / "whole"
        run = R.Run(cls.whole, small((("P", "S1"),), held_out=2, open_loop_units=1), R.qmdp())
        R.replay(run)
        cls.before = files(cls.whole / "raw")
        shutil.copytree(cls.whole, Path(place.name) / "published")
        cls.results = evaluated(Path(place.name) / "published" / "raw")
        cls.after = files(Path(place.name) / "published" / "raw")

    def setUp(self) -> None:
        super().setUp()
        shutil.copytree(self.whole, self.root / "run")
        self.raw = self.root / "run" / "raw"
        # nothing of an evaluation collects or learns
        self.real = [(target, name, getattr(target, name)) for target, name in (
            (L, "run_episode"), (R, "Hired"), (R, "Team"))]
        for target, name in ((L, "run_episode"), (R, "Hired"), (R, "Team")):
            there = mock.patch.object(target, name, side_effect=Fired(name))
            there.start()
            self.addCleanup(there.stop)

    def failed(self) -> List[Path]:
        return sorted((self.raw.parent / "failed").glob("*"))

    def published(self) -> None:
        """The next try gives what a run without a failure gives."""
        self.assertEqual(evaluated(self.raw), self.results)
        self.assertEqual(files(self.raw), self.after)
        self.assertEqual(self.candidates(), [])

    def candidates(self) -> List[str]:
        return sorted(p.name for p in self.raw.parent.iterdir() if p.name.startswith("evaluation"))

    def test_a_published_result(self) -> None:
        self.assertEqual(set(self.after) - set(self.before), {
            I.manifest_name("metrics"), *I.MANIFESTS["metrics"]})
        self.assertEqual({n: self.after[n] for n in self.before}, self.before)
        self.published()
        self.assertEqual(self.failed(), [])
        with self.assertRaisesRegex(R.Refused, "a published result is not replaced"):
            evaluated(self.raw)
        self.assertEqual(files(self.raw), self.after)
        # and not when one of its files is lost: that is not a run without a result
        (self.raw / "results.json").unlink()
        with self.assertRaisesRegex(R.Refused, "a published result is not replaced"):
            evaluated(self.raw)
        self.assertFalse((self.raw / "results.json").exists())

    def test_damaged_files_give_no_results(self) -> None:
        """C4-03. Every manifest and every file before the metrics, by one byte, one after another;
        nothing is computed, and with the file as it was the evaluation goes on."""
        with mock.patch.object(V, "write_evaluation", side_effect=Fired):
            for name in sorted(self.before):
                path = self.raw / name
                for data in (self.before[name] + b" ", None):
                    if data is None:
                        path.unlink()
                    else:
                        path.write_bytes(data)
                    there = files(self.raw)
                    with self.subTest(name, lost=data is None), self.assertRaises(
                            (I.IntegrityError, R.Refused, FileNotFoundError)):
                        evaluated(self.raw)
                    self.assertEqual(files(self.raw), there)
                    path.write_bytes(self.before[name])
            (self.raw / "more.json").write_bytes(b"{}")
            with self.assertRaisesRegex(I.IntegrityError, "more.json"):
                evaluated(self.raw)
            (self.raw / "more.json").unlink()
        self.assertEqual(self.failed(), [])
        self.published()

    def test_a_manifest_that_was_made_again(self) -> None:
        """Each manifest names the ones before it: a changed protocol under a new manifest of its
        own does not follow."""
        for kind, name in (("protocol", "protocol.json"), ("raw", "unit_arms.jsonl.gz")):
            for n, data in self.before.items():
                (self.raw / n).write_bytes(data)
            (self.raw / name).write_bytes(self.before[name] + b"\n")
            (self.raw / I.manifest_name(kind)).write_bytes(I._sealed(self.raw, kind))
            with self.subTest(kind), self.assertRaisesRegex(I.IntegrityError, "does not follow"):
                evaluated(self.raw)
        self.assertEqual(self.failed(), [])

    def test_a_failure_after_the_metrics(self) -> None:
        """In the evaluation, at its seal and in the verifier: the results stay in `failed/` with the
        reason, and nothing of them is beside the raw files."""
        def no(place: Path) -> None:
            self.assertEqual(files(place), self.after)            # it checks the whole candidate
            raise I.IntegrityError("the verifier says no")
        real = I.seal

        def at_metrics(folder: Path, kind: str) -> None:
            if kind == "metrics":
                raise OSError("no space is left")
            real(folder, kind)
        with self.assertRaisesRegex(I.IntegrityError, "says no"):
            evaluated_by(R.evaluate)(self.raw, no)
        with mock.patch.object(I, "seal", at_metrics), self.assertRaisesRegex(OSError, "no space"):
            evaluated(self.raw)
        with mock.patch.object(V, "evaluate", side_effect=Cut), self.assertRaises(Cut):
            evaluated(self.raw)
        self.assertEqual(files(self.raw), self.before)
        self.assertEqual([p.name for p in self.failed()], [f"evaluation_{n}" for n in (1, 2, 3)])
        self.assertEqual((self.failed()[0] / "reason.txt").read_text(),
                         "IntegrityError: the verifier says no\n")
        self.assertEqual({n: x for n, x in files(self.failed()[0]).items() if n != "reason.txt"},
                         self.after)
        self.assertTrue((self.failed()[1] / "results.json").exists())
        self.assertFalse((self.failed()[2] / "results.json").exists())
        self.published()

    def test_a_publication_that_is_cut_off(self) -> None:
        """Before each of its files, and after the last one, when only the folder is not yet known to
        be on the disk. It takes back what it had put there, and keeps the candidate, which has it."""
        real, count = R.write_durably, len(self.after) - len(self.before)
        self.assertEqual(count, 4)
        for n in range(count + 1):
            left = [n]

            def write(path: Path, data: bytes) -> None:
                if path.parent == self.raw and not left[0]:
                    raise Cut
                real(path, data)
                if path.parent == self.raw:
                    left[0] -= 1
                    if n == count and not left[0]:
                        raise Cut
            with mock.patch.object(R, "write_durably", write), self.assertRaises(Cut):
                evaluated(self.raw)
            self.assertEqual((files(self.raw), self.candidates()), (self.before, []))
        self.assertEqual([{n: x for n, x in files(p).items() if n != "reason.txt"}
                          for p in self.failed()], [self.after] * (count + 1))
        self.published()

    def test_a_process_that_is_killed(self) -> None:
        """At every rename that an evaluation makes: what is there then is what the kernel leaves, a
        file that was being written and the folder of the candidate among it. The next try is not
        stopped by it, keeps the candidate for a diagnosis, takes away its files beside the raw ones
        and publishes the whole."""
        class Killed(BaseException):
            """Nothing of the program runs after it."""
        real, renamed, at = os.replace, [0], [-1]

        def replace(a: Any, b: Any) -> None:
            if Path(b).parent == self.raw:
                if renamed[0] == at[0]:
                    raise Killed
                renamed[0] += 1
            real(a, b)
        with mock.patch.object(os, "replace", replace), mock.patch.object(R, "set_aside") as aside:
            for at[0] in range(len(self.after) - len(self.before)):
                renamed[0] = 0
                with self.assertRaises(Killed):
                    evaluated(self.raw)
                aside.assert_called_once()                # its own, which a kill does not leave time for
                there = files(self.raw)
                self.assertEqual((sum(x.startswith(".tmp-") for x in there), len(there), I.
                                  manifest_name("metrics") in there),
                                 (1, len(self.before) + at[0] + 1, False))
                aside.reset_mock()
                kept = len(self.failed())
                with mock.patch.object(R, "set_aside", self.aside), mock.patch.object(
                        V, "write_evaluation", side_effect=ValueError):
                    with self.assertRaises(ValueError):
                        evaluated(self.raw)               # what is left is put away before anything else
                self.assertEqual((files(self.raw), len(self.failed()) - kept), (self.before, 2))
        self.published()
        self.assertEqual({(p / "reason.txt").read_text().split(":")[0] for p in self.failed()}, {
            "the evaluation was cut off\n", "ValueError"})
        for p in self.failed():
            if (p / "reason.txt").read_text() == "the evaluation was cut off\n":
                self.assertEqual({n: x for n, x in files(p).items() if n != "reason.txt"}, self.after)

    aside = staticmethod(R.set_aside)

    def killed(self, at: int, raw: Optional[Path] = None) -> Path:
        """An evaluation of the raw files whose process is lost before the file `at` of its results
        is in its place, or, at -1, before there are any. Returns its candidate."""
        raw = raw or self.raw
        real, left = R.write_durably, [at]

        def write(path: Path, data: bytes) -> None:
            if path.parent == raw:
                if not left[0]:
                    path.with_name(f".tmp-{path.name}").write_bytes(data[:len(data) // 2])
                    raise Cut
                left[0] -= 1
            real(path, data)
        there = set(raw.parent.iterdir())
        with mock.patch.object(R, "write_durably", write), mock.patch.object(R, "set_aside"), \
                self.assertRaises(Cut), contextlib.ExitStack() as stack:
            if at == -1:
                stack.enter_context(mock.patch.object(V, "write_evaluation", side_effect=Cut))
            evaluated(raw)
        stage, = (p for p in set(raw.parent.iterdir()) - there if p.is_dir())
        return stage

    def test_only_what_is_its_own_is_put_away(self) -> None:
        """A.13, 8. Beside the raw files of a cut evaluation lie folders and files of others, with
        names like those of a candidate: one that has the very form of its name, one of a run with a
        longer name, one with the record of another run, of another folder, of other raw files, with a
        record that is damaged, a link to a folder, a link in the place of a record. Each stays as it
        is, while the cut one is put away and the run is evaluated."""
        stage = self.killed(1)
        record, parent, name = json.loads(R.owner_of(stage).read_bytes()), self.raw.parent, self.raw.name
        self.assertEqual((record["candidate"], record["folder"], set(record["raw"])), (
            stage.name, name, {I.manifest_name(k) for k in I.RAW_KINDS}))
        others: Dict[str, Optional[Callable[[str], bytes]]] = {
            f"evaluation-{name}-20261225": None, f"evaluation-{name}-2-abcdefgh": None,
            f"evaluation-{name}-otherrun": lambda n: R.owned(n, self.raw, {
                **R.raw_chain(self.raw), "manifest_raw.json": b"another"}),
            f"evaluation-{name}-otherdir": lambda n: R.owned(
                n, self.raw.with_name("raw-2"), R.raw_chain(self.raw)),
            f"evaluation-{name}-ofanothe": lambda n: R.owned(
                stage.name, self.raw, R.raw_chain(self.raw)),
            f"evaluation-{name}-damaged_": lambda n: R.owned(
                n, self.raw, R.raw_chain(self.raw))[:-1], "notes": None}
        for n, made in others.items():
            (parent / n).mkdir()
            (parent / n / "reason.txt").write_text(f"kept by hand: {n}")
            if made is not None:
                R.owner_of(parent / n).write_bytes(made(n))
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "mine.txt").write_text("x")
        links = [parent / f"evaluation-{name}-linked__", parent / f"evaluation-{name}-byrecord"]
        links[0].symlink_to(elsewhere)
        R.owner_of(links[0]).write_bytes(R.owned(links[0].name, self.raw, R.raw_chain(self.raw)))
        links[1].mkdir()
        (elsewhere / "record").write_bytes(R.owned(links[1].name, self.raw, R.raw_chain(self.raw)))
        R.owner_of(links[1]).symlink_to(elsewhere / "record")
        (parent / "failed" / "evaluation_1").mkdir(parents=True)           # of another run
        (parent / "failed" / "evaluation_1" / "reason.txt").write_text("of another run")

        def around() -> Dict[str, object]:
            return {str(p.relative_to(self.root)): (
                p.is_symlink(), p.read_bytes() if p.is_file() else None)
                for p in sorted(self.root.rglob("*")) if self.raw not in (p, *p.parents)}
        (stage / "reason.txt").write_text("by hand")
        before = {n: x for n, x in around().items() if stage.name not in n}
        self.assertEqual(evaluated(self.raw), self.results)
        self.assertEqual(files(self.raw), self.after)
        now = around()
        self.assertEqual({n: now.get(n) for n in before}, before)
        self.assertEqual({n.split("/")[3] for n in set(now) - set(before) if n.count("/") > 2} | {
            n.split("/")[-1] for n in set(now) - set(before) if n.count("/") == 2},
            {"evaluation_2", "reason.txt", "reason_2.txt", "times_raw.json", *self.after})
        self.assertEqual((parent / "failed" / "evaluation_2" / "reason.txt").read_text(), "by hand")

    def test_no_folder_for_what_failed(self) -> None:
        """A link or a file in the place of `failed/` stops an evaluation before anything is computed or
        put away, and a folder that is not there is not made."""
        place, elsewhere = self.raw.parent / "failed", self.root / "elsewhere"
        elsewhere.mkdir()
        for make in (lambda: place.symlink_to(self.root / "nowhere"),
                     lambda: place.symlink_to(elsewhere), lambda: place.write_text("x")):
            make()
            with mock.patch.object(V, "write_evaluation") as computed, \
                    self.assertRaisesRegex(R.Refused, "failed beside the raw files is no folder"):
                evaluated(self.raw)
            computed.assert_not_called()
            place.unlink()

            def at_the_end(stage: Path) -> None:           # it is there when the evaluation fails
                if place.is_dir():                        # with the candidate of the case before
                    shutil.rmtree(place)
                make()
                raise MemoryError
            before = files(self.raw)
            with self.assertRaisesRegex(R.Refused, "is no folder"):
                R.evaluate(self.raw, at_the_end)
            self.assertEqual(files(self.raw), before)
            place.unlink()
        self.assertEqual(list(elsewhere.iterdir()), [])
        for missing in (self.root / "none", self.root / "none" / "raw"):
            with self.assertRaisesRegex(R.Refused, "not sealed"):
                evaluated(missing)
        with self.assertRaisesRegex(R.Refused, "not sealed"):
            R.main(["evaluate", "--out", str(self.root / "none"), "--fixture"])
        self.assertFalse((self.root / "none").exists())
        self.assertEqual(evaluated(self.raw), self.results)

    def test_a_cut_while_it_is_put_away(self) -> None:
        """At every change of the disk that the recovery makes: the next one goes on from there, and
        nothing of the candidate is lost."""
        names = ("unlink", "mkdir", "rename")
        for at in itertools.count():
            shutil.rmtree(self.raw.parent)
            shutil.copytree(self.whole, self.raw.parent)
            self.killed(3)
            left = [at]
            with contextlib.ExitStack() as stack:
                for n in names:
                    def one(path: Path, *a: Any, real: Any = getattr(Path, n), **k: Any) -> Any:
                        if not left[0]:
                            raise Cut
                        left[0] -= 1
                        return real(path, *a, **k)
                    stack.enter_context(mock.patch.object(Path, n, one))
                try:
                    with R.alone(self.raw):
                        R.recover(self.raw, R.to_evaluate(self.raw))
                except Cut:
                    pass
            if left[0]:
                break
            with self.subTest(at=at):
                self.published()
                kept = [files(p) for p in self.failed() if files(p)]
                self.assertEqual([{n: x for n, x in p.items() if n != "reason.txt"} for p in kept],
                                 [self.after])
                self.assertEqual([p.name for p in self.raw.parent.iterdir()
                                  if p.name.endswith(R.OWNER)], [])
        self.assertGreaterEqual(at, 7)

    def test_results_that_nobody_can_place(self) -> None:
        """Results beside the raw files without a manifest, and no candidate of this run that has
        them: of a run that was there before, changed by hand, or a link. The evaluation is refused,
        and every file stays where it is."""
        def no_stage(stage: Path) -> None:
            shutil.rmtree(stage)
            R.owner_of(stage).unlink()

        def no_record(stage: Path) -> None:
            R.owner_of(stage).unlink()

        def first() -> Path:
            return next(self.raw / n for n in I.MANIFESTS["metrics"] if (self.raw / n).exists())

        def changed(stage: Path) -> None:
            first().write_bytes(first().read_bytes() + b"mine\n")

        def part(stage: Path) -> None:
            path, = self.raw.glob(".tmp-*")
            path.write_bytes(path.read_bytes() + b"mine")

        def link(stage: Path) -> None:
            path = first()
            path.unlink()
            path.symlink_to(stage / path.name)

        def other_run(stage: Path) -> None:
            self.put_there(self.others()["the same protocol"])
        for change in (no_stage, no_record, changed, part, link, other_run):
            with self.subTest(change.__name__):
                shutil.rmtree(self.raw.parent)
                shutil.copytree(self.whole, self.raw.parent)
                change(self.killed(2))

                def around() -> Dict[str, Tuple[bool, Optional[bytes]]]:
                    return {str(p): (p.is_symlink(), p.read_bytes() if p.is_file() else None)
                            for p in self.raw.parent.rglob("*")}
                there = around()
                with mock.patch.object(V, "write_evaluation", side_effect=Fired), \
                        self.assertRaisesRegex(R.Refused, "no candidate of this run has them"):
                    evaluated(self.raw)
                self.assertEqual(around(), there)

    def test_two_runs_in_one_folder(self) -> None:
        """Two runs whose folders lie side by side, one with the name of the other and more, both cut:
        the evaluation of one leaves what the other left, and the numbers in `failed/` are of both."""
        second = self.raw.with_name(f"{self.raw.name}-20261225")
        shutil.copytree(self.raw, second)
        first, other = self.killed(2), self.killed(3, second)
        self.published_but(other)
        self.assertTrue(other.is_dir() and R.owner_of(other).is_file())
        self.assertEqual((len(files(second)), len(self.failed())), (len(self.before) + 4, 1))
        evaluated(second)
        self.assertEqual((files(second), len(self.failed())), (self.after, 2))
        self.assertFalse(first.exists() or other.exists() or self.candidates())

    def published_but(self, other: Path) -> None:
        self.assertEqual(evaluated(self.raw), self.results)
        self.assertEqual(files(self.raw), self.after)
        self.assertEqual(self.candidates(), [other.name, R.owner_of(other).name])

    def test_two_evaluations_at_once(self) -> None:
        """The second one of the same raw files is refused by the lock, and touches nothing."""
        def second(place: Path) -> None:
            there = {str(p) for p in self.raw.parent.rglob("*")}
            with self.assertRaisesRegex(R.Refused, "another"):
                evaluated(self.raw)
            self.assertEqual({str(p) for p in self.raw.parent.rglob("*")}, there)
            I.verify(place, stream, fixture=True)
        evaluated_by(R.evaluate)(self.raw, second)
        self.assertEqual((files(self.raw), self.failed()), (self.after, []))

    def test_files_that_change_during_an_evaluation(self) -> None:
        def another(place: Path) -> None:
            (self.raw / "unit_arms.jsonl.gz").write_bytes(b"x")
        with self.assertRaises(I.IntegrityError):
            evaluated_by(R.evaluate)(self.raw, another)
        self.assertFalse(set(files(self.raw)) - set(self.before))

    def others(self) -> Dict[str, Dict[str, bytes]]:
        """The raw files of other runs, each whole and of the same code: of the same domain, of the
        same protocol with the same rows in another packing, and of the other domain."""
        run = R.Run(self.root / "another", small((("P",),), held_out=2), R.qmdp())
        with contextlib.ExitStack() as stack:
            for target, name, real in self.real:
                stack.enter_context(mock.patch.object(target, name, real))
            R.replay(run)
        changed, wedge = self.root / "changed", self.root / "wedge"
        shutil.copytree(self.whole / "raw", changed)
        packed = changed / "unit_arms.jsonl.gz"
        packed.write_bytes(gzip.compress(gzip.decompress(packed.read_bytes()), 1, mtime=0))
        wedge.mkdir()
        for name, data in files(D.PROTOCOL.parent / "development_v4" / D.WEDGE).items():
            if name.removesuffix(".gz") in I.RAW:
                (wedge / name).write_bytes(data)
        coded(wedge)
        for place in (changed, wedge):
            for kind in I.RAW_KINDS:
                (place / I.manifest_name(kind)).unlink(missing_ok=True)
            for kind in I.RAW_KINDS:
                I.seal(place, kind)
        out = {name: files(place) for name, place in (
            ("the same domain", run.raw), ("the same protocol", changed), ("the other domain", wedge))}
        for name, place in ((run.raw.name, run.raw), ("changed", changed), ("wedge", wedge)):
            R.to_evaluate(place)                           # each of them could be evaluated
        self.assertEqual(out["the same protocol"][I.manifest_name("protocol")],
                         self.before[I.manifest_name("protocol")])
        return out

    def put_there(self, those: Dict[str, bytes]) -> None:
        """Other raw files in the place of the ones that are there, with what else is there."""
        for name in files(self.raw):
            if name.removeprefix(".tmp-") in I.MANIFESTS["metrics"]:
                continue
            (self.raw / name).unlink()
        for name, data in those.items():
            (self.raw / name).write_bytes(data)

    def test_the_raw_files_of_another_run(self) -> None:
        """A.12, 4. Another run, whose own seals hold, in the place of the raw files: while the
        candidate is verified, and before each of the files that are published. The results of the
        first run get no manifest beside the files of the second one: they are taken away again, they
        are kept with the reason, and the evaluation of either can be made."""
        metrics = [*I.MANIFESTS["metrics"], I.manifest_name("metrics")]
        for name, those in self.others().items():
            for moment in ("the verifier", *metrics):
                self.put_there(self.before)
                failed = len(self.failed())
                real = R.write_durably

                def check(place: Path) -> None:
                    I.verify(place, stream, fixture=True)
                    if moment == "the verifier":
                        self.put_there(those)

                def write(path: Path, data: bytes) -> None:
                    """The files change after the one before this was written."""
                    real(path, data)
                    if path.parent == self.raw and moment in metrics[metrics.index(
                            path.name) + 1:][:1]:
                        self.put_there(those)
                with self.subTest(name, moment=moment):
                    if moment in ("the verifier", *metrics[1:]):
                        with mock.patch.object(R, "write_durably", write), self.assertRaisesRegex(
                                R.Refused, "not the ones that were checked: another manifest_.*raw"):
                            evaluated_by(R.evaluate)(self.raw, check)
                    else:                                  # they change before anything is read
                        with self.assertRaisesRegex(R.Refused, "not the ones that were checked"):
                            before = R.to_evaluate(self.raw)
                            self.put_there(those)
                            evaluated_by(R.evaluate)(self.raw, check, None, before)
                    self.assertEqual((files(self.raw), self.candidates()), (those, []))
                    kept = self.failed()[failed:]
                    self.assertEqual(len(kept), moment != metrics[0])
                    for p in kept:
                        self.assertIn("not the ones that were checked", (p / "reason.txt").read_text())
                        self.assertEqual({n: x for n, x in files(p).items() if n != "reason.txt"},
                                         self.after)
            # what is there now is evaluated as what it is
            evaluated(self.raw)
            I.verify(self.raw, stream, fixture=True)
            self.assertEqual({n: x for n, x in files(self.raw).items() if n not in metrics}, those)
            for n in metrics:
                (self.raw / n).unlink()
        self.put_there(self.before)
        self.published()

    def test_the_raw_files_change_while_they_are_copied(self) -> None:
        """The copy is of another run than the one that was checked, and when the files are as they
        were again nothing beside them would say it."""
        those, real, copy = self.others()["the same domain"], tempfile.mkdtemp, shutil.copyfile
        whole = []

        def made(**named: Any) -> str:
            self.put_there(those)
            return real(**named)

        def copied(source: Path, target: Path) -> None:
            copy(source, target)
            # the times are none of `those`, and may be the last file that the folder lists
            if source.name in those and those == {
                    n: x for n, x in files(target.parent).items() if n in those}:
                I.check_seals(target.parent, I.RAW_KINDS)
                self.put_there(self.before)
                whole.append(target.parent)
        with mock.patch.object(tempfile, "mkdtemp", made), mock.patch.object(
                shutil, "copyfile", copied), self.assertRaisesRegex(
                R.Refused, "changed while they were copied"):
            evaluated_by(R.evaluate)(self.raw)
        self.assertEqual(len(whole), 1)
        self.assertEqual((files(self.raw), len(self.failed())), (self.before, 1))
        self.published()

    def test_other_code_evaluates_nothing(self) -> None:
        with mock.patch.object(R, "running_code", lambda: "0" * 64), \
                self.assertRaisesRegex(R.Refused, "made by other code"):
            evaluated(self.raw)
        self.assertEqual((files(self.raw), self.failed()), (self.before, []))

    def test_the_files_of_a_registered_set_are_committed_first(self) -> None:
        """S9d before S9e, on a repository of the test: an original evaluation needs its raw files
        committed, byte for byte, and no result there; a regeneration needs the committed result and
        gives it again, from files of its own that nobody commits."""
        repository = self.root / "repository"
        place = repository / "final"
        place.mkdir(parents=True)
        in_git(repository, "init", "-q")

        def first(again: bool = False) -> None:
            R.committed_first(self.raw, D.FINAL, again, None)

        def refused(reason: str, again: bool = False) -> None:
            before = files(self.raw)
            with self.assertRaisesRegex(R.Refused, reason):
                first(again)
            self.assertEqual(files(self.raw), before)

        def commit() -> None:
            in_git(repository, "add", "-A")
            in_git(repository, "commit", "-q", "-m", "x")
        with mock.patch.dict(R.REFERENCE, {D.FINAL: place}):
            refused("are not in final/")
            for n, data in self.before.items():
                (place / n).write_bytes(data)
            refused("is not committed as it is")
            in_git(repository, "add", "-A")                       # staged alone
            refused("is not committed as it is")
            commit()
            first()
            refused("needs the committed results", again=True)
            for name in sorted(self.before):                      # changed here, or there
                (self.raw / name).write_bytes(b"x")
                refused("is not the one that is committed")
                (self.raw / name).write_bytes(self.before[name])
                (place / name).write_bytes(b"x")
                refused("is not committed as it is")
                (place / name).write_bytes(self.before[name])
                (self.raw / name).unlink()
                refused("is not the one that is committed")
                (self.raw / name).write_bytes(self.before[name])
            first()
            # the live pass is read, closed, and what stops its reader stops the evaluation
            live = mock.Mock()
            R.committed_first(self.raw, D.FINAL, False, live)
            live.read.assert_called_once_with(DP.sha256(self.before["protocol.json"]),
                                              R.running_code(), closed=True)
            live.read.side_effect = R.Refused("it is not over")
            with self.assertRaisesRegex(R.Refused, "it is not over"):
                R.committed_first(self.raw, D.FINAL, False, live)
            evaluated(self.raw)
            for name in set(self.after) - set(self.before):
                (place / name).write_bytes(self.after[name])
            refused("is published")
            refused("is not committed as it is", again=True)
            commit()
            refused("is published")
            first(again=True)
            # the regeneration, in a folder of its own
            other = self.root / "again" / "raw"
            shutil.copytree(self.whole / "raw", other)
            evaluated_by(R.evaluate)(other, reference=place)
            self.assertEqual(files(other), self.after)
            # one that gives something else is not published, and is kept
            third = self.root / "third" / "raw"
            shutil.copytree(self.whole / "raw", third)
            wrong = self.root / "wrong"
            shutil.copytree(place, wrong)
            (wrong / "results.json").write_bytes(b"{}\n")
            with self.assertRaisesRegex(R.Refused, "gives another results.json"):
                evaluated_by(R.evaluate)(third, reference=wrong)
            self.assertEqual(files(third), self.before)
            self.assertTrue((third.parent / "failed" / "evaluation_1" / "results.json").exists())

    def test_the_order_of_the_command(self) -> None:
        """On a registered set nothing is made before the committed files are found, and the answers
        of a live pass are among them."""
        done: List[str] = []

        def note(name: str, value: Any = None) -> Any:
            return lambda *given, **named: done.append(name) or value
        manifest = {"live": {"folder": "docs/x"}}
        protocol = {"set": D.FINAL, "units": [{"arms": ["P", "H1"]}]}
        (self.raw / "protocol.json").write_bytes(DP.canonical(protocol) + b"\n")
        given = argparse.Namespace(out=self.raw.parent, fixture=False, open=D.FINAL,
                                   benchmark=Path("b"), regeneration=False)
        watch = mock.Mock()
        live: List[Any] = []
        chain = {"the manifests": b'{"files":{"a file":"its digest"}}'}
        with contextlib.ExitStack() as stack:
            for name, value in (("permit", ("x", b"")), ("_behind", None), ("to_evaluate", chain),
                                ("open_loop_again", 0), ("manifest_of", manifest)):
                stack.enter_context(mock.patch.object(R, name, note(name, value)))
            load = stack.enter_context(mock.patch.object(V.RawRun, "load"))
            verify = stack.enter_context(mock.patch.object(
                I, "verify", side_effect=note("verify", {})))

            def committed_first(folder: Path, name: str, again: bool, pass_: Any) -> None:
                done.append("committed")
                live.append((name, again, pass_ and pass_.folder))
            stack.enter_context(mock.patch.object(R, "committed_first", committed_first))
            made = stack.enter_context(mock.patch.object(
                R, "evaluate", side_effect=lambda raw, check, reference, checked: check(raw)))
            R._evaluate(given, R.qmdp(), watch)
            self.assertEqual(done, ["permit", "_behind", "to_evaluate", "manifest_of", "committed",
                                    "open_loop_again", "verify"])
            self.assertEqual(live, [(D.FINAL, False, D.ROOT / "docs/x")])
            self.assertEqual(made.call_args.args[2:], (None, chain))    # what was checked before it
            self.assertEqual(load.call_args, mock.call(self.raw, {"a file": "its digest"}))
            given.regeneration = True
            R._evaluate(given, R.qmdp(), watch)
            self.assertEqual((live[1][1], made.call_args.args[2]), (True, R.REFERENCE[D.FINAL]))
            given.fixture, given.open = True, None
            with self.assertRaisesRegex(R.Refused, "of a registered set"):
                R._evaluate(given, R.qmdp(), watch)
            # the verifier is told the caller's mode, and the manifest of a registered set
            how = {"policies": given.out / "blobs"}
            self.assertEqual(verify.call_args_list, 2 * [
                mock.call(self.raw, fixture=False, benchmark=Path("b"), **how)])
            # a set without an arm that asks has no live pass to read
            protocol["units"] = [{"arms": ["P", "S1"]}, {"arms": ["P"]}]
            (self.raw / "protocol.json").write_bytes(DP.canonical(protocol) + b"\n")
            given.fixture, given.open, given.regeneration = False, D.FINAL, False
            R._evaluate(given, R.qmdp(), watch)
            self.assertEqual(live[2:], [(D.FINAL, False, None)])
            # and a development run has neither committed files nor a manifest
            protocol["set"] = D.DEVELOPMENT
            (self.raw / "protocol.json").write_bytes(DP.canonical(protocol) + b"\n")
            given.fixture, given.open = True, None
            done.clear()
            R._evaluate(given, R.qmdp(), watch)
            self.assertEqual(done, ["to_evaluate", "open_loop_again", "verify"])
            self.assertEqual(verify.call_args, mock.call(
                self.raw, fixture=True, benchmark=None, **how))
        self.assertEqual(R.REFERENCE, {D.VALIDATION: D.VALIDATION_RUN,
                                       D.FINAL: D.PROTOCOL.parent / "final"})


#: What a process does in a copy of the code: a step on the folder of a run of two units. It says
#: what stopped it, and which modules it has loaded.
STEP = """
import contextlib, io, json, sys
from pathlib import Path
from unittest import mock
from tests import t15_data as D, t15_eval as V, t15_integrity as I, t15_runs as R, t15_stats as T
step, folder = sys.argv[1], Path(sys.argv[2])
protocol = R.development(D.JAM, ["R1:Goto/outcome:agent=A"], ("P", "S1"), horizon=10, streams=2,
                         episodes=(1, 2), open_loop_units=2)
run = R.Run(folder, protocol, R.qmdp())
mock.patch("os.fsync", lambda _: None).start()
T.analysis_stream, T.B_REGISTERED = (lambda item, data: T.generator("test", "runs", item)), 399
class Cut(Exception):
    pass
def dying(run, part, real=R.Run.keep):
    if part["unit"] == run.units[1].unit:
        raise Cut
    real(run, part)
said = None
try:
    if step == "cut":                       # one unit is finished, the other one under way
        with mock.patch.object(R.Run, "keep", dying), contextlib.suppress(Cut):
            R.replay(run)
        shape = sorted(p.name for p in (folder / "parts").iterdir())
        assert shape == [f"unit_{run.units[0].unit}.json"], shape
    elif step in ("whole", "all"):
        R.replay(run)
    elif step == "open loop":
        run.run_open_loop()
    if step in ("evaluate", "all"):
        R.evaluate(run.raw, lambda place: I.verify(
            place, lambda item: (T.generator("test", "runs", item), 399), fixture=True))
except R.Refused as error:
    said = str(error)
root = str(D.ROOT) + "/"
print(json.dumps({"said": said, "loaded": sorted(
    m.__file__[len(root):] for m in list(sys.modules.values())
    if (getattr(m, "__file__", None) or "").startswith(root))}))
"""


class TestTheCode(unittest.TestCase):
    """C4-04. A run is bound to the code that makes its evidence. Every implementation here is a real
    one: a copy of the files in a repository of its own, changed in one place, in a process of its own.
    Nothing of this repository is edited, and only development data are made."""

    #: A file, what is changed in it, and whether a run of two units shows the change.
    CHANGES = {
        "learner": ("pomdp/changes.py", "CHANGES_PER_LOOK = 12", "CHANGES_PER_LOOK = 0", True),
        "domain": ("functional_layer/custom_env/cooperative_grid/grid_env_po.py",
                   "jam_prior: float = 1 / 2", "jam_prior: float = 1.0", True),
        "harness": ("tests/t15_loop.py", "LONGEST_WALK = 21", "LONGEST_WALK = 22", False),
        "evaluation": ("tests/t15_eval.py", "100 * affected > units", "90 * affected > units",
                       False)}
    PATTERN = {"learner": "pomdp/*.py", "harness": "tests/t15_loop.py",
               "domain": "functional_layer/custom_env/cooperative_grid/*.py",
               "evaluation": "tests/t15_eval.py"}

    @classmethod
    def setUpClass(cls) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-code-")
        cls.addClassCleanup(place.cleanup)
        cls.root = Path(place.name)
        cls.copy("same")
        cls.copy("changed documents")
        with (cls.root / "changed documents" / "README.md").open("a") as f:
            f.write("more\n")
        in_git(cls.root / "changed documents", "commit", "-q", "-a", "-m", "documents alone")
        for name, (path, old, new, _) in cls.CHANGES.items():
            cls.copy(name)
            text = (cls.root / name / path).read_text()
            assert text.count(old) == 1, (path, old)
            (cls.root / name / path).write_text(text.replace(old, new))
            in_git(cls.root / name, "commit", "-q", "-a", "-m", name)
        cls.together(("same", "cut", "cut"), ("same", "whole", "whole"))

    @classmethod
    def copy(cls, name: str) -> None:
        """The files that git has, as they are in the working tree, in a repository of the test."""
        there = cls.root / name
        if name != "same":
            shutil.copytree(cls.root / "same", there, symlinks=True)
            return
        for path in R.git("ls-files", "-z").decode().split("\0")[:-1]:
            if not path.startswith(("docs/", "legacy/", ".")) and (D.ROOT / path).is_file():
                (there / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(D.ROOT / path, there / path)
        (there / "docs").symlink_to(D.ROOT / "docs")               # read, and never written
        in_git(there, "init", "-q")
        in_git(there, "add", "-A")
        in_git(there, "commit", "-q", "-m", "the code")

    @classmethod
    def together(cls, *steps: Tuple[str, str, str]) -> List[Json]:
        """Steps of (which code, what, which folder), two at a time."""
        out: List[Json] = []
        for i in range(0, len(steps), 2):
            begun = [subprocess.Popen([sys.executable, "-B", "-c", STEP, what, str(
                cls.root / "runs" / folder)], cwd=cls.root / code, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE) for code, what, folder in steps[i:i + 2]]
            for x in begun:
                said, error = x.communicate(timeout=120)
                assert x.returncode == 0, error.decode()[-2_000:]
                out.append(json.loads(said))
        return out

    def like(self, folder: str, name: str) -> Path:
        shutil.copytree(self.root / "runs" / folder, self.root / "runs" / name)
        return self.root / "runs" / name

    def test_a_run_goes_on_with_its_own_code_alone(self) -> None:
        """The run is cut with one unit finished and one under way. With another learner, harness,
        domain or evaluation it stops and nothing of it changes; with documents alone changed, or
        with the code as it was, it gives the bytes of the run that was not cut."""
        whole = files(self.root / "runs" / "whole" / "raw")
        before = files(self.like("cut", "resumed"))
        told = [x for name in self.CHANGES                  # one after the other: a run has one owner
                for x in self.together((name, "whole", "resumed"))]
        for name, x in zip(self.CHANGES, told):
            with self.subTest(name):
                self.assertRegex(x["said"] or "", "made by other code, in ")
                self.assertIn(f"in {self.PATTERN[name]}: go on", x["said"])         # and no other
                self.assertIn(in_git(self.root / "same", "rev-parse", "HEAD").strip(), x["said"])
        self.assertEqual(files(self.root / "runs" / "resumed"), before)
        self.like("cut", "restarted")
        for x in self.together(("same", "whole", "resumed"),
                               ("changed documents", "whole", "restarted")):
            self.assertIsNone(x["said"])
        for name in ("resumed", "restarted"):
            self.assertEqual(files(self.root / "runs" / name / "raw"), whole)
        stated = json.loads(whole[I.IMPLEMENTATION])
        self.assertEqual(stated["commit"], in_git(self.root / "same", "rev-parse", "HEAD").strip())

    def test_two_implementations_give_two_runs(self) -> None:
        """What would be mixed: the second unit under the other learner, and in the other domain, is
        not the one of this code. The two commits have the same protocol, byte for byte."""
        names = [name for name, x in self.CHANGES.items() if x[3]]
        self.together(*((name, "whole", f"by the other {name}") for name in names))
        mine = self.root / "runs" / "whole"
        for name in names:
            other = self.root / "runs" / f"by the other {name}"
            with self.subTest(name):
                self.assertEqual(*((x / "raw" / "protocol.json").read_bytes() for x in (mine, other)))
                one, two = (R.read_canonical(sorted((x / "parts").iterdir())[1])
                            for x in (mine, other))
                self.assertEqual((one["unit"], one["of"]["protocol"]), (
                    two["unit"], two["of"]["protocol"]))
                self.assertNotEqual(one["of"]["code"], two["of"]["code"])
                self.assertNotEqual(one["arms"], two["arms"])

    def test_the_open_loop_and_the_evaluation(self) -> None:
        """The open loop has a command of its own, which finds the rows of the units that are done;
        the evaluation reads the raw files of the run."""
        self.together(("same", "open loop", "open"))
        path = sorted((self.root / "runs" / "open" / "open").iterdir())[0]
        path.unlink()                                             # one is done, one is not
        before = files(self.root / "runs" / "open")
        names = ("evaluated", "evaluated by another")
        raw, _ = (files(self.like("whole", name)) for name in names)
        told = self.together(("learner", "open loop", "open"), ("harness", "open loop", "open"),
                             ("evaluation", "evaluate", "evaluated"),
                             ("learner", "evaluate", "evaluated by another"))
        for x in told[:2]:
            self.assertRegex(x["said"] or "", "was computed by other code")
        for x in told[2:]:
            self.assertRegex(x["said"] or "", "made by other code, in ")
        self.assertEqual(files(self.root / "runs" / "open"), before)
        for name in names:
            self.assertEqual(files(self.root / "runs" / name), raw)
        for x in self.together(("same", "open loop", "open"),
                               ("changed documents", "evaluate", "evaluated")):
            self.assertIsNone(x["said"])
        self.assertEqual(files(self.root / "runs" / "open" / "open"),
                         files(self.root / "runs" / "whole" / "open"))
        self.assertIn("results.json", files(self.root / "runs" / "evaluated" / "raw"))

    def test_a_file_that_changes_under_a_run(self) -> None:
        """The process has loaded the files. When one of them is another one later, nothing that is
        computed after it is kept, and with the file as it was the run gives the same bytes."""
        real, changed = D.run_code, [False]

        def code() -> Json:
            return {**real(), "pomdp/*.py": "0" * 64} if changed[0] else real()

        def change(then: Callable[..., Any]) -> Callable[..., Any]:
            def first(*given: Any, **named: Any) -> Any:
                changed[0] = True
                return then(*given, **named)
            return first

        def new(name: str) -> R.Run:
            return R.Run(self.root / name, small((("P",), ("P",)), open_loop_units=2), R.qmdp())
        R.replay(new("one process"))
        refused = "changed after this process loaded it"
        with mock.patch.object(D, "run_code", code):
            for name, owner, at, after in (
                    ("nothing", R.Run, "begin", set()),
                    ("the protocol", R.Run, "run", {"raw"}),
                    ("no unit", R.Run, "keep", {"raw", "work"}),
                    ("the units", R.Run, "run_open_loop", {"raw", "blobs", "parts", "times"}),
                    ("no row", R, "open_loop_rows", {"raw", "blobs", "parts", "times"}),
                    ("the rows", R.Run, "assemble", {"raw", "blobs", "parts", "times", "open"})):
                with self.subTest(name):
                    changed[0] = False
                    run = new("under way")
                    with mock.patch.object(owner, at, change(getattr(owner, at))), \
                            self.assertRaisesRegex(R.Refused, refused):
                        R.replay(run)
                    there = {x.split("/")[0] for x in files(run.folder)}
                    self.assertLessEqual(after, there | {"work"})
                    self.assertLessEqual(there, after | {"cache", "blobs", "work", "batches.jsonl"})
                    self.assertFalse((run.raw / I.manifest_name("raw")).exists())
        changed[0] = False
        R.replay(new("under way"))
        for place in ("raw", "parts", "open"):
            self.assertEqual(files(self.root / "under way" / place),
                             files(self.root / "one process" / place))

    def test_one_part_of_other_code_stops_every_unit(self) -> None:
        """Also when the units that are asked for are others: nothing is computed beside it."""
        run = R.Run(self.root / "one part", small((("P",), ("P",))), R.qmdp())
        run.begin()
        run.run(units=run.units[:1])
        path, = (run.folder / "parts").iterdir()
        part = json.loads(path.read_bytes())
        part["of"]["code"] = "0" * 64
        path.write_bytes(DP.canonical(part))
        with self.assertRaisesRegex(R.Refused, "unit_0.json was computed by other code"):
            run.run(units=run.units[1:])
        self.assertEqual([p.name for p in (run.folder / "parts").iterdir()], [path.name])

    def test_the_list_has_every_module_that_a_run_loads(self) -> None:
        """A run with its evaluation, in a process that loads nothing else. The verifier is the one
        module that is not in the list."""
        x, = self.together(("same", "all", "listed"))
        loaded = {path for path in x["loaded"] if not path.endswith("/__init__.py") or (
            self.root / "same" / path).stat().st_size}
        self.assertGreater(len(loaded), 60)
        self.assertEqual({path for path in loaded if not D.in_code(path, D.RUN_CODE)},
                         {"tests/t15_integrity.py"})
        self.assertTrue(any(path.startswith("functional_layer/") for path in loaded))


class TestInterruptions(Case):

    def test_two_live_passes_in_one_folder(self) -> None:
        """The second one sends nothing: each would count to the ceiling."""
        run = R.Run(self.root / "work", small((("H1",),)), R.qmdp(), live=True)
        with R.alone(self.root / "live"), self.assertRaisesRegex(
                R.Refused, "another process works in live"):
            R.collect(run, R.Live(self.root / "live"), mock.Mock(side_effect=Fired), {})
        self.assertEqual(files(self.root / "live"), {})

    def test_an_interrupted_replay_goes_on(self) -> None:
        """It dies when the second unit is to be stored. Its work directory has the whole part, so
        the next one runs no episode, stores it and gives the files of a run without the
        interruption. `tests.test_t15_resume` has the other places and what may not go on."""
        protocol = small((("P", "S1"), ("P",)))

        def new(name: str) -> R.Run:
            return R.Run(self.root / name, protocol, R.qmdp())
        R.replay(new("whole"))
        real, seeds = R.Run.keep, [0][:0]

        def dying(run: R.Run, part: Json) -> None:
            if part["unit"] == 1:
                raise Cut
            real(run, part)
        with mock.patch.object(R.Run, "keep", dying), self.assertRaises(Cut):
            R.replay(new("cut"))
        self.assertTrue((self.root / "cut" / "work" / "development-1" / "part.json").is_file())
        episode = L.run_episode

        def noted(*given: Any, **named: Any) -> L.Ran:
            seeds.append(named["seed"])
            return episode(*given, **named)
        with mock.patch.object(L, "run_episode", noted):
            R.replay(new("cut"))
        self.assertEqual(seeds, [])
        self.assertEqual(list((self.root / "cut" / "work").iterdir()), [])
        for place in ("raw", "parts", "blobs"):
            self.assertEqual(files(self.root / "cut" / place), files(self.root / "whole" / place))

    def test_an_interrupted_assembly_goes_on(self) -> None:
        """At every file that the end of a run writes, the seals included."""
        protocol = small((("P",),))

        def new(name: str) -> R.Run:
            return R.Run(self.root / name, protocol, R.qmdp())
        R.replay(new("whole"))

        def finished(name: str) -> R.Run:
            """A run whose units are done and whose raw files are not written."""
            for place in ("parts", "times", "blobs", "cache"):
                if (self.root / "whole" / place).is_dir():
                    shutil.copytree(self.root / "whole" / place, self.root / name / place)
            return new(name)
        real, count = os.replace, [0]

        def dying(source: Any, target: Any) -> None:
            if Path(target).parent.name == "raw":
                count[0] += 1
                if count[0] == at:
                    raise Cut
            real(source, target)
        with mock.patch("os.replace", dying):
            for at in range(1, 30):
                name, count[0] = f"cut-{at}", 0
                run = finished(name)
                try:
                    R.replay(run)
                except Cut:
                    count[0] = 30
                    R.replay(new(name))
                    self.assertEqual(files(self.root / name / "raw"),
                                     files(self.root / "whole" / "raw"), at)
                else:
                    break
        self.assertGreater(at, 8)
        sealed = I.seal
        for kind in ("protocol", "raw", "deployments"):
            def cut(folder: Path, which: str) -> None:
                if which == kind:
                    raise Cut
                sealed(folder, which)
            with mock.patch.object(I, "seal", cut), self.assertRaises(Cut):
                R.replay(finished(kind))
            R.replay(new(kind))
            self.assertEqual(files(self.root / kind / "raw"), files(self.root / "whole" / "raw"))

    def test_an_interrupted_live_pass_asks_for_nothing_twice(self) -> None:
        """The process dies at a call of the second unit, whose first unit is stored. The next one
        uses the stored answers, and every answer is the same as without the interruption. A replay
        in between is refused."""
        protocol, clock = small((("L",), ("L", "H1"))), Clock()

        def new(name: str, live: bool = False) -> R.Run:
            return R.Run(self.root / name, protocol, R.qmdp(), live=live)
        whole = Provider(repaired)
        R.collect(new("whole", True), R.Live(self.root / "all"), whole, {})
        every = R.Answers(self.root / "all" / "answers")
        cut_at = len(every.of(0)) + 1

        def dying(request: Any, n: int) -> Any:
            if n == cut_at:
                raise Cut
            return repaired(request)
        live, first, second = R.Live(self.root / "cut"), Provider(dying), Provider(repaired)
        with self.assertRaises(Cut):
            R.collect(new("work", True), live, first, {}, team=1)
        with self.assertRaisesRegex(R.Refused, "has not ended"):
            R.replay(new("replay"), live)
        self.assertEqual(R.Answers(live.folder / "answers").units(), (0, 1))
        said = R.collect(new("work", True), live, second, {}, clock=clock, sleep=clock.sleep)
        self.assertEqual(len(first.records) - 1 + len(second.records), len(whole.records))
        self.assertEqual((said["interrupted cycles"], said["pauses"]), (1, 1))
        answers = R.Answers(live.folder / "answers")
        for u in (0, 1):
            self.assertEqual([(k, x["answer"]) for k, x in answers.of(u).items()],
                             [(k, x["answer"]) for k, x in every.of(u).items()])


class TestPauses(Case):

    def test_a_pause_runs_offline_units_without_an_answer(self) -> None:
        """While the work of a pause runs, every reader of an answer raises. The part that it made
        is the one of a replay."""
        protocol = small((("H1",), ("P",)))
        offline = R.Run(self.root / "offline", protocol, R.qmdp())
        offline.begin()
        ran: List[float] = []

        def work(left: Callable[[], float]) -> None:
            ran.append(left())
            with mock.patch.multiple(R.Answers, of=mock.DEFAULT, find=mock.DEFAULT,
                                     stored=mock.DEFAULT) as readers:
                for reader in readers.values():
                    reader.side_effect = Fired("an answer is read in a pause")
                R.offline_work(offline)(left)
        provider, clock = Provider(lambda request, n: None if n == 0 else ""), Clock()
        live = R.Live(self.root / "live")
        R.collect(R.Run(self.root / "work", protocol, R.qmdp(), live=True), live, provider, {},
                  meanwhile=work, clock=clock, sleep=clock.sleep)
        self.assertEqual((ran, sum(clock.slept)), ([1_800], 1_800))
        self.assertEqual([u.unit for u in offline.unfinished()], [0])
        made = (offline.folder / "parts" / "unit_1.json").read_bytes()
        plain = R.Run(self.root / "plain", protocol, R.qmdp())
        for run in (offline, plain):
            run = R.Run(run.folder, protocol, R.qmdp())
            R.replay(run, live)
        self.assertEqual(made, (plain.folder / "parts" / "unit_1.json").read_bytes())
        self.assertEqual(files(offline.raw), files(plain.raw))

    def test_without_time_no_unit_is_begun(self) -> None:
        run = R.Run(self.root / "x", R.development(D.JAM, [WRONG], ("P",), horizon=10,
                                                   episodes=(1, 2)), R.qmdp())
        R.offline_work(run)(lambda: 0.0)
        self.assertEqual(len(run.unfinished()), 1)

    def test_workers_ask_one_at_a_time_and_hold_in_a_pause(self) -> None:
        """Two workers, a provider that answers by the request alone: the answers are those of a
        pass without workers. In the pause the workers are told to begin no episode."""
        protocol = small((("L", "H1"), ("L", "H1")), (WRONG, TWICE))
        held: List[bool] = []
        real = R.Crew.hold

        def hold(crew: R.Crew, on: bool) -> None:
            real(crew, on)
            held.append(crew._running.is_set())
        for workers in (0, 2):
            clock, failed = Clock(), [False]

            def say(request: Any, n: int) -> Any:
                if not failed[0]:
                    failed[0] = True
                    return None
                return repaired(request)
            with mock.patch.object(R.Crew, "hold", hold):
                R.collect(R.Run(self.root / f"w{workers}", protocol, R.qmdp(), live=True),
                          R.Live(self.root / f"l{workers}"), Provider(say), {}, workers=workers,
                          clock=clock, sleep=clock.sleep)
        self.assertEqual(held, [False, True] * 2)
        one, two = (R.Answers(self.root / f"l{w}" / "answers") for w in (0, 2))
        self.assertEqual(one.units(), two.units())
        for u in one.units():
            self.assertEqual([(k, x["answer"], x["arm"]) for k, x in one.of(u).items()],
                             [(k, x["answer"], x["arm"]) for k, x in two.of(u).items()])


# ── 7. the open loop ────────────────────────────────────────────────────────────────────────
def made_up(index: int) -> GeneratedModel:
    """A model of the corpus with an index of no registered set, with values of its own."""
    assert index >= 700
    document = C.generated_document(index, beyond=True)
    domain, problem = accept(document, P.LOAD_STAMP)
    rng = random.Random(index)
    values = {p.name: F(rng.randint(2, 18), 20) for p in domain.parameters}
    return GeneratedModel(index, document, fitted_domain(domain, values, D.VERSION), problem)


def sampled(index: int, n: int) -> Tuple[Any, ...]:
    sampler, rng = _Sampler(made_up(index)), random.Random(5)
    return tuple(sampler.episode(rng) for _ in range(n))


def digests(document: Any) -> str:
    return DP.sha256(DP.canonical(document))


#: The arms of the open loop on validation and development data, as the owner decided them.
OPEN = ("S1", "S0", "S0-100", "S0-1000", "S0-10000")


class TestOpenLoop(Case):

    def test_the_looks_and_the_heads_are_those_of_a_session(self) -> None:
        """S1 and a historical rule through the executive, on a start with a look between the
        scheduled ones and on one whose head changes; then the open loop of the arm on the episodes
        that it collected."""
        between, changes = 0, 0
        for u, (arm, name, looks) in enumerate((
                ("S1", TWICE, (10, 20, 40)), ("S1", WRONG, (10, 20)), ("S0", WRONG, (10, 20)))):
            run = R.Run(self.root / str(u), R.development(D.JAM, [name], (arm,), horizon=looks[-1],
                                                          episodes=(1, 2)), R.qmdp())
            x = R.Working(run.job, run.units[0], R._nobody, lambda: None)
            while wants := x.advance():
                x.members[0].give(*run.policies.of(wants).values(), DP.TEST_QMDP)
            session = x.members[0].session
            made = [AttemptEpisode(e.initial, e.transitions, ((),) * len(e.transitions),
                                   (False,) * len(e.transitions)) for e in session._episodes]
            row = R.open_loop(R.ARMS[arm].arm, JAM[name].document, made, looks)
            self.assertEqual([[end, digest] for end, _, digest in row["heads"]], [
                [k["end"], D.evidence_digest(made[:k["end"]])] for k in session.looks])
            self.assertEqual([head for _, head, _ in row["heads"]],
                             [digests(t.deployment.written())
                              for t in session.deployments.history()[1:]])
            self.assertEqual(row["changes"], [e.to_json() for e in session.unit.log])
            self.assertEqual(digests(row["start"]), DP.sha256(DP.canonical(
                DP.written_form(JAM[name].document))))
            between += len(session.looks) - len(looks)
            changes += len(row["changes"])
        self.assertTrue(between and changes)

    def test_a_planted_wrong_start(self) -> None:
        """The records of a true model against the model without one of its atoms: events, another
        head, and a look between the scheduled ones while a record contradicts the head. The true
        model has no event."""
        wrong = {r.id: r.document for r in removals(C.generated_document(715, beyond=True))[0]}
        looks, episodes, s1 = (10, 20, 40, 80, 160), sampled(715, 160), R.ARMS["S1"].arm
        row = R.open_loop(s1, wrong["R1:Nudge/outcome:w=mor2"], episodes, looks)
        self.assertEqual([end for end, *_ in row["heads"]], [10, 20, 30, 40, 80, 160])
        self.assertIn(H.CHANGE, {e["kind"] for e in row["changes"]})
        self.assertNotEqual(row["heads"][-1][1], digests(row["start"]))
        right = R.open_loop(s1, made_up(715).document, episodes, looks)
        self.assertEqual((right["changes"], {head for _, head, _ in right["heads"]}),
                         ([], {digests(right["start"])}))
        self.assertEqual([end for end, *_ in right["heads"]], list(looks))
        quiet = R.open_loop(dataclasses.replace(s1, event_looks=False),
                            wrong["R1:Nudge/outcome:w=mor2"], episodes, looks)
        self.assertEqual([end for end, *_ in quiet["heads"]], list(looks))

    def test_the_control_with_known_errors(self) -> None:
        """A.10, 15. The committed file: no correct model has a change; every model without an atom
        of an effect has one, after which 60 of 125 have another meaning than the model; so has every
        one without a dependency of a probability that its evidence contradicts, but two; six of
        these 142, the two among them, end refuted; and none has one without a precondition, which
        the evidence cannot show. The first models are made again."""
        stated = json.loads((R.CONTROL / R.CONTROL_FILE).read_bytes())
        cases = stated["cases"]
        self.assertEqual(stated["table"], R.control_table(cases))
        self.assertEqual({rule: [x[k] for k in (
            "cases", "contradicted by the evidence", "with a change", "refuted, no change",
            "with the meaning of the model")] for rule, x in stated["table"].items()}, {
                "none": [40, 0, 0, 0, 40], "R1": [125, 69, 125, 0, 65],
                "R2": [77, 0, 0, 0, 18], "R3": [148, 142, 140, 2, 142]})
        self.assertEqual(collections.Counter(
            (c["rule"], c["contradictions of the start"] > 0,
             c["has the meaning of the model at the end"]) for c in cases
            if c["status of the last look"] == H.UNRESOLVED), {("R3", True, False): 6})
        self.assertEqual(dict.fromkeys(c["model"] for c in cases),
                         dict.fromkeys(f"G{i}" for i in D.GENERATED[D.DEVELOPMENT].models))
        for c in cases:
            with self.subTest(c):
                self.assertEqual(c["first change at"] is None, c["changes adopted"] == 0)
                self.assertTrue(c["changes adopted"] or c["contradictions of the start"] == 0
                                or c["status of the last look"] == H.UNRESOLVED)
        for index in (0, 12):                     # G12 has one of the two that are left
            self.assertEqual(R.open_loop_control(index),
                             [c for c in cases if c["model"] == f"G{index}"])
        with mock.patch.object(D, "refusal", return_value="a rule"):
            self.assertEqual(R.open_loop_control(0), [])

    def test_a_rule_that_does_nothing_is_seen_by_the_control(self) -> None:
        """It meets item 3, whose models are correct, and finds none of the known errors."""
        def nothing(bench: H.Bench, unit: H.Unit, history: A.History, number: int) -> Any:
            return H.look(bench, unit, A.History(bench.start, ()), number)      # it sees no episode
        idle = dataclasses.replace(R.ARMS["S1"], arm=dataclasses.replace(R.ARMS["S1"].arm,
                                                                         rule=nothing))
        with mock.patch.dict(R.ARMS, {"S1": idle}):
            table = R.control_table(R.open_loop_control(0))
        self.assertEqual({rule: x["with a change"] for rule, x in table.items()},
                         dict.fromkeys(table, 0))
        self.assertGreater(table["R1"]["cases"], 0)

    def test_the_open_loop_is_made_again(self) -> None:
        """An event that is missing from a file, with heads that hide it: the verifier takes the row,
        since its events and heads agree, and the repetition by the run's own code refuses it. S0 has
        an event on G6, stream 1. The other faults are of a row, of its number and of its name."""
        looks, arms = [10, 20, 40], ["S1", "S0"]
        protocol = {"set": D.DEVELOPMENT, "open_loop": 62, "open_loop_arms": arms, "looks": looks}
        made = R.open_loop_rows(6, 1, arms, looks, None)
        rows = [{**x, "model": "G6", "stream": 1, "arm": arm, "start": digests(x["start"])}
                for arm, x in made.items()]
        self.assertTrue(rows[1]["changes"])
        first = rows[1]["heads"][0][1]
        hidden = {**rows[1], "changes": [], "heads": [[e, first, d] for e, _, d in rows[1]["heads"]]}

        def again(listed: Sequence[Json], **more: Any) -> int:
            with mock.patch.object(R, "open_loop_units", return_value=[(6, 1)]):
                return R.open_loop_again(mock.Mock(protocol={**protocol, "open_loop": 1, **more},
                                                   open_loop=list(listed)), None, lambda: None)
        self.assertEqual(again(rows), 2)
        verifier = mock.Mock(spec=I.Verifier, open_loop=[rows[0], hidden], horizon=40,
                             protocol={**protocol, "sources": I.sources()},
                             generator=I.registered_unit, possible=lambda *_: True)
        document = made["S0"]["start"]
        verifier.head_of = lambda digest: lambda log: (digest, document)
        with mock.patch.object(I, "Events") as events:        # the head of a log without events
            events.return_value.now.return_value = (first, document)
            I.Verifier.check_open_loop(verifier)
        for name, listed, what in (
                ("a hidden event", [rows[0], hidden], "G6, stream 1, S0: made again"),
                ("a head", [{**rows[0], "heads": [*rows[0]["heads"][:2], [40, "0" * 64, rows[0][
                    "heads"][2][2]]]}, rows[1]], "G6, stream 1, S1: made again"),
                ("a unit less", rows[:1], "S0: made again"),
                ("a unit twice", [*rows, rows[0]], "not registered"),
                ("a unit more", [*rows, {**rows[0], "stream": 2}], "not registered")):
            with self.subTest(name), self.assertRaisesRegex(R.Refused, what):
                again(listed)
        with self.assertRaises(MemoryError), mock.patch.object(
                D, "generated_episodes", side_effect=MemoryError):
            again(rows)

    def test_a_unit_needs_its_whole_evidence(self) -> None:
        """A.8, 8. The rule is not asked on a history that is short, too long or without its initial
        records: on an empty one it finds no event, which item 3 would count as a success."""
        document, looks, episodes = made_up(715).document, (10, 20, 40), sampled(715, 41)
        arm, asked = R.ARMS["S1"].arm, []

        def rule(*given: Any) -> Any:
            asked.append(given)
            return H.look(*given)
        watched = dataclasses.replace(arm, rule=rule)
        bare = [dataclasses.replace(e, initial=None) for e in episodes[:40]]
        first = dataclasses.replace(episodes[0], initial=None)
        for given in ([], episodes[:1], episodes[:39], episodes, bare, [first, *episodes[1:40]]):
            with self.subTest(len(given)), self.assertRaises(R.Refused):
                R.open_loop(watched, document, given, looks)
        self.assertEqual(asked, [])
        self.assertEqual(R.open_loop(watched, document, episodes[:40], looks)["episodes"], 40)
        self.assertEqual(len(asked), 3)
        for count in (0, 9, 39):            # and in the run, from the sampler to the row
            with mock.patch.object(D, "generated_episodes", return_value=episodes[:count]), \
                    self.assertRaisesRegex(R.Refused, f"{count} episodes"):
                R.open_loop_rows(2, 0, ["S1"], looks, None)

    def test_a_look_after_a_rollback_is_taken_at_the_next_grid_point(self) -> None:
        document, taken = made_up(715).document, [0][:0]
        real = H.look

        def look(bench: H.Bench, unit: H.Unit, history: A.History, number: int) -> Any:
            taken.append((number, history.end))
            self.assertEqual(unit.ledgers.shares, A.S1H)
            t = real(bench, unit, history, number)
            back = [type("Event", (), {"status": H.ROLLED_BACK})()] if history.end == 20 else []
            return dataclasses.replace(t, events=(*t.events, *back))
        with mock.patch.object(H, "publish", lambda bench, unit, t: unit):
            R.open_loop(dataclasses.replace(R.ARMS["S1h"].arm, rule=look), document,
                        sampled(715, 80), (10, 20, 40, 80))
        self.assertEqual(taken, [(0, 10), (1, 20), (2, 30), (3, 40), (4, 80)])

    def test_a_refused_model_has_a_row(self) -> None:
        """One for every arm of the open loop; and the arms of a model have the same episodes, each
        its own rule and its own test levels."""
        with mock.patch.object(D, "generated_model", side_effect=D.ModelRefused("a rule")):
            nothing_ = {"refused": "a rule", "start": None, "seed": None, "values": None,
                        "episodes": 0, "heads": [], "changes": []}
            self.assertEqual(R.open_loop_rows(0, 0, OPEN, (10,), None),
                             {arm: nothing_ for arm in OPEN})
        # what goes wrong otherwise is no statement on the model, on one stream or on all of them
        for error in (RuntimeError("x"), MemoryError(), ValueError("x"), D.CheckFailed("x")):
            for k in range(3):
                with mock.patch.object(D, "refusal", side_effect=error), \
                        self.assertRaises(type(error)):
                    R.open_loop_rows(0, k, OPEN, (10,), None)
        with mock.patch.object(D, "generated_episodes", wraps=D.generated_episodes) as drawn_:
            rows = R.open_loop_rows(2, 0, OPEN, (10, 20, 40, 80), None)
        self.assertEqual(drawn_.call_count, 1)
        episodes = D.generated_episodes(2, 0, 80)
        unit = I.registered_unit(D.DEVELOPMENT, "G2", 0, I.GRID[:6])
        self.assertEqual(rows, {arm: {
            "refused": None, "seed": unit.seed, "values": unit.values,
            **R.open_loop(R.ARMS[arm].arm, D.generated_model(2).document, episodes,
                          (10, 20, 40, 80))} for arm in OPEN})
        self.assertEqual([{end: x for end, _, x in rows[arm]["heads"]} for arm in OPEN],
                         [{end: unit.evidence[end] for end, *_ in rows[arm]["heads"]}
                          for arm in OPEN])
        self.assertEqual([(len(rows[arm]["changes"]), len(rows[arm]["heads"])) for arm in OPEN],
                         [(0, 4), (6, 5), (6, 5), (0, 4), (0, 4)])

    def test_the_arms_of_the_open_loop_are_those_of_the_manifest(self) -> None:
        b = json.loads(benchmark())
        self.assertEqual([R.open_loop_arms(b, name) for name in (D.FINAL, D.VALIDATION)],
                         [["S1"], list(OPEN)])
        block = b["final B"]["validation"]
        for bad in (None, [], "S1", ["S1", "S1"], ["S1", "S2"], ["S1", "L"], ["S1", "START"]):
            block["arms"] = bad
            with self.subTest(bad), self.assertRaises(R.Refused):
                R.open_loop_arms(b, D.VALIDATION)
        del block["arms"]
        with self.assertRaisesRegex(R.Refused, "names no arm"):
            R.open_loop_arms(b, D.VALIDATION)

    def test_the_rows_of_the_arms_in_the_raw_files(self) -> None:
        """Every arm of every generated unit gets its own row, and the verifier replays each."""
        run = R.Run(self.root, small((("P",),), open_loop_units=1, open_loop_arms=OPEN), R.qmdp())
        given: List[Tuple[Any, ...]] = []

        class Writer(V.RawWriter):
            def open_loop(self, model: str, stream: int, arm: str, row: Json) -> None:
                given.append((model, stream, arm, row))
                super().open_loop(model, stream, arm, row)
        rows = run.run_open_loop()
        with mock.patch.object(V, "RawWriter", Writer):
            run.begin()
            run.run(R._nobody)
            run.assemble(rows)
        self.assertEqual([g[:3] for g in given], [("G0", 0, arm) for arm in OPEN])
        self.assertEqual([rows[0][2][arm] for arm in OPEN], [g[3] for g in given])
        evaluated_by(R.evaluate)(run.raw)
        self.assertEqual([(r["arm"], r["units"]) for r in json.loads(
            (run.raw / "results.json").read_bytes())["open loop"]], [(arm, 1) for arm in OPEN])
        I.verify(run.raw, stream, fixture=True, policies=self.root / "blobs")

    def test_the_units_of_the_open_loop(self) -> None:
        def protocol(name: str, count: int) -> Json:
            return {"set": name, "open_loop": count}
        self.assertEqual(R.open_loop_units(protocol(D.DEVELOPMENT, 12))[8:],
                         [(0, 8), (0, 9), (1, 0), (1, 1)])
        benchmark = json.loads(D.MANIFEST.read_bytes())
        for name in I.REGISTERED:
            due, arms = I.open_loop_units(benchmark, name)
            self.assertEqual(R.open_loop_arms(benchmark, name), arms)
            self.assertEqual(R.open_loop_units(protocol(name, len(due))), due)
            with self.assertRaises(R.Refused):
                R.open_loop_units(protocol(name, len(due) - 1))

    def test_a_finished_row_is_not_computed_again(self) -> None:
        protocol = small((("P",),), open_loop_units=2)
        first = R.Run(self.root, protocol, R.qmdp()).run_open_loop()
        with mock.patch.object(R, "open_loop_rows", side_effect=Fired):
            self.assertEqual(R.Run(self.root, protocol, R.qmdp()).run_open_loop(), first)
            other = R.Run(self.root, small((("P",),), open_loop_units=3), R.qmdp())
            with self.assertRaisesRegex(R.Refused, "other files"):
                other.run_open_loop()
            other = R.Run(self.root, small((("P",),), open_loop_units=2, open_loop_arms=("S0",)),
                          R.qmdp())
            with self.assertRaisesRegex(R.Refused, "other files"):
                other.run_open_loop()


# ── 8. protocols, the screen, guards and commands ───────────────────────────────────────────
@functools.lru_cache(maxsize=None)
def benchmark() -> bytes:
    """The manifest before the screen. Reading it makes no data of any set."""
    return D.MANIFEST.read_bytes()


def screen_rows(relevant: int) -> List[D.Screened]:
    """A made-up result: the first starts of E are planning-relevant, and one regression row."""
    strata = json.loads(benchmark())["strata before the screen"]
    e = [name for name, stratum in strata.items() if stratum == D.E]
    chosen = {*e[:relevant], D.regression()[0].id}
    return [D.Screened(s.id, "BO"[i % 2] if s.stratum == D.WITH_R2 else s.stratum, (
        F(1, 20) if s.id in chosen else F(1, 21),) * 5) for i, s in enumerate(D.starts())]


def evidence_for(rows: Sequence[D.Screened], tried: Any = None, over: Any = ()) -> Json:
    """Made-up evidence of the design for a screen. `tried` as in `evidence_with`; without it the
    first candidate passes, if there is one."""
    b = json.loads(benchmark())
    after = {"planning-relevant": [r.start for r in rows if D.planning_relevant(r.gaps)],
             "strata": {r.start: r.stratum for r in rows
                        if b["strata before the screen"][r.start] == D.WITH_R2}}
    starts = len(R.primary(after["planning-relevant"]))
    return dict(evidence_with(starts, [(u, (), 400) for u in T.candidates(starts)[:1]]
                              if tried is None else tried, R.designs_at(b, after), over))


#: In the place of the digests of the files behind a manifest; `tests.test_t15_screen` has whole ones.
HANDED = {"screen": "5" * 64, "study input": "6" * 64, "study evidence": "7" * 64,
          "study regenerations": {which: {"evidence": "8" * 64, "comparison": "9" * 64}
                                  for which in I.REGENERATIONS}}


@functools.lru_cache(maxsize=None)
def after_the_screen() -> bytes:
    """The manifest of a final run after a made-up screen with 17 planning-relevant starts of E."""
    return R.screened(benchmark(), screen_rows(17), evidence_for(screen_rows(17)), HANDED)


def approve(path: Path, **stated: Any) -> None:
    """An approval of the tests, in a temporary folder."""
    path.write_bytes(DP.canonical({"format": R.APPROVED_FORMAT, **stated}) + b"\n")


class TestProtocols(Case):

    def test_a_protocol_is_the_one_that_the_verifier_expects(self) -> None:
        """Both sets, and on final data every option of the streams, with a confirmatory design
        and without one: the runner and the verifier judge the evidence, each with its own code. No
        data of a set is made."""
        found = set()
        good, weak, failed = ((), 400), ((), 319), (("C5",), 0)
        over = [("6", "C4", T.UPPER), ("11a", "C1", T.LOWER), ("11a", "C1", T.UPPER)]
        cases = [(D.VALIDATION, benchmark(), 0, None)]
        for relevant, tried, streams in (
                (0, [], 10), (16, [], 10), (21, [(40, *good)], 40), (21, [(40, *failed)], 10),
                (24, [(30, *good)], 30), (24, [(30, *weak), (40, *good)], 40),
                (24, [(30, *failed), (40, *weak)], 10), (30, [(30, *failed), (40, *good)], 40)):
            rows = screen_rows(relevant)
            cases.append((D.FINAL, R.screened(benchmark(), rows, evidence_for(
                rows, tried, over if relevant == 24 else ()), HANDED), streams, relevant))
        for name, data, streams, relevant in cases:
            protocol, due = R.protocol_of(data, name), I.expected(json.loads(data), name)
            self.assertEqual(protocol, {
                **due, "set": name, "benchmark": hashlib.sha256(data).hexdigest()})
            self.assertEqual(set(protocol), I.STATED)
            self.assertEqual(protocol["open_loop_arms"], ["S1"] if name == D.FINAL else list(OPEN))
            self.assertEqual(protocol["selection"], {
                "starts": relevant or 0, "units": streams, "confirmatory": streams > 10})
            self.assertEqual(protocol["uncalibrated"], {} if name == D.VALIDATION else {
                "12": "no start is in its population"} if relevant != 24 else {
                "12": "no start is in its population",
                "6": "the calibration does not meet the standard (C4 upper: 344 of 10000)",
                "11a": "the calibration does not meet the standard (C1 lower: 344 of 10000; "
                       "C1 upper: 344 of 10000)"})
            found.add(protocol["selection"]["confirmatory"])
        self.assertEqual(found, {False, True})

    def test_the_arms_added_after_the_validation(self) -> None:
        """A.16, 4: they stand after the others of every unit with S0, and no unit, place, stream,
        design of the calibration or request depends on them. The part of the manifest is demanded
        whole on final data, by the runner and by the verifier, and refused on validation data."""
        for data, relevant, streams in ((after_the_screen(), 17, 40), (R.screened(
                benchmark(), screen_rows(0), evidence_for(screen_rows(0), []), HANDED), 0, 10)):
            b = json.loads(data)
            units = R.protocol_of(data, D.FINAL)["units"]
            mine = R.primary(b["after the screen"]["planning-relevant"])
            self.assertEqual(len(mine), relevant)
            bare = [u.to_json() for u in D.final_units(mine, streams)]
            self.assertEqual(units, [{**u, "arms": u["arms"] + list(D.FACTORS)} for u in bare])
            starts = R.protocol_of(data, D.FINAL)["starts"]
            designs = [V.designs({"starts": starts, "units": x}) for x in (bare, units)]
            self.assertEqual(designs[0], designs[1])
            self.assertEqual(R.designs_at(b, b["after the screen"])(streams), designs[0])
        self.assertFalse({*D.FACTORS} & {*R.LIVE, *I.LIVE})
        self.assertLessEqual({*D.FACTORS}, set(R.ARMS))
        live = [tuple(a for a in u["arms"] if a in R.LIVE) for u in units]
        self.assertEqual(live, [tuple(a for a in u["arms"] if a in R.LIVE) for u in bare])

        whole = json.loads(after_the_screen())
        first = whole[D.ADDED]["comparisons"][0]
        for name, wrong in (
                ("not there", None), ("empty", {}),
                ("an arm less", {**whole[D.ADDED], "arms": ["S0-100", "S0-1000"]}),
                ("another order", {**whole[D.ADDED], "arms": list(D.FACTORS)[::-1]}),
                ("on other units", {**whole[D.ADDED], "on every unit with": "S1"}),
                ("another margin", {**whole[D.ADDED], "comparisons": [
                    {**first, "margin": "-1/20"}, *whole[D.ADDED]["comparisons"][1:]]}),
                ("a comparison less", {**whole[D.ADDED], "comparisons": whole[
                    D.ADDED]["comparisons"][1:]}),
                ("another level", {**whole[D.ADDED], "level of a comparison": "1/20"}),
                ("one more field", {**whole[D.ADDED], "more": 1})):
            b = {**whole, D.ADDED: wrong} if wrong is not None else {
                k: v for k, v in whole.items() if k != D.ADDED}
            with self.subTest(name):
                with self.assertRaisesRegex(R.Refused, f"has not the part '{D.ADDED}'"):
                    R.protocol_of(DP.canonical(b), D.FINAL)
                with self.assertRaisesRegex(I.IntegrityError, "is not that of A.16"):
                    I.expected(b, D.FINAL)
        early = DP.canonical({**json.loads(benchmark()), D.ADDED: D.added()})
        with self.assertRaisesRegex(R.Refused, f"this code makes: {D.ADDED}"):
            R.protocol_of(early, D.VALIDATION)
        with self.assertRaisesRegex(I.IntegrityError, "on validation data"):
            I.expected(json.loads(early), D.VALIDATION)
        with self.assertRaisesRegex(R.Refused, "has the result of a screen"):
            R.screened(early, screen_rows(17), evidence_for(screen_rows(17)), HANDED)

    def test_the_evidence_of_the_design(self) -> None:
        """The runner and the verifier refuse the same evidence, each by its own code. Statements
        of the file are changed one at a time, and what is left would give the same design."""
        rows = screen_rows(24)
        evidence = evidence_for(rows, [(30, (), 319), (40, (), 400)])
        manifest = json.loads(R.screened(benchmark(), rows, evidence, HANDED))
        after = manifest["after the screen"]
        self.assertEqual(I.expected(manifest, D.FINAL)["selection"]["units"], 40)

        def changed(value: Any, *path: Any) -> Json:
            out = json.loads(json.dumps(evidence))
            at = out
            for key in path[:-1]:
                at = at[key]
            if value is None:
                del at[path[-1]]
            else:
                at[path[-1]] = value
            return dict(out)
        first, rule = ("candidates", 0), ("power", "constructions", "a*")
        cells, power = (*first, "cells", 0), (*first, "power")
        sparse = (*power, "constructions", T.SPARSE)
        # a whole row of a calibration with fewer replications than registered
        few = T.as_stored(T.cell_row(T.STANDARD, T.standard_cells(24, 30)[0],
                                     collections.Counter(replications=100)))
        idle = T.as_stored(T.cell_row(T.STANDARD, T.standard_cells(24, 30)[0], collections.Counter({
            "replications": 10_000, T.NO_VARIANCE: 10_000})))       # nothing was evaluable
        OTHER = "C1, 24x30: (other results than its counts|the upper bounds)"
        for value, path, mine, theirs in (
                ("maaos-t15-calibration/2", ("format",), "calibration/4", "another procedure"),
                ("0" * 64, ("source",), "another procedure", "another procedure"),
                (20.5, ("processor-hours",), "the ceiling is 20", "20.5 processor-hours"),
                (None, ("processor-hours",), "calibration/4", "has other fields"),
                ("0" * 63, ("prepared",), "no sha256", "does not name the file of its input"),
                (None, ("prepared",), "calibration/4", "has other fields"),
                (evidence["input"]["floors"][1:], ("input", "floors"), "form|floor", "of 24 starts"),
                (evidence["candidates"][1:], ("candidates",), "candidate", "candidate of 30"),
                (evidence["candidates"][:1], ("candidates",), "candidate", "candidate of 40"),
                (evidence["candidates"][:1] * 2, ("candidates",), "candidate", "candidate of 40"),
                (evidence["candidates"] * 2, ("candidates",), "candidate", "after the selected"),
                (None, (*first, "cells", 8), "cells|rows", "8 rows"),
                ("5", (*cells, "item"), "C1, 24x30: the row", OTHER),
                ("C2", (*cells, "null"), "C1, 24x30: the row", OTHER),
                ("24x40", (*cells, "design"), "C1, 24x30: the row", OTHER),
                (2_000, (*cells, "replications"), "2000 replications", OTHER),
                (0, (*cells, "replications"), "0 replications", OTHER),
                (few, cells, "C1, 24x30: 100 replications", OTHER),
                ([], cells, "not a row of the calibration", "does not have its form"),
                (idle, cells, "which failed", "which failed"),
                ([], (*cells, "not evaluable"), "C1, 24x30", "does not have its form"),
                (999, (*cells, "resamples"), "C1, 24x30: the row", OTHER),
                ("screening", (*cells, "stage"), "C1, 24x30: the row", OTHER),
                (0, (*cells, "rejections", "upper"), "cell|counts", OTHER),
                (10_001, (*cells, "rejections", "upper"), "count|10001", "no count"),
                (True, (*cells, "rejections", "upper"), "count|True", "no count"),
                (344.0, (*cells, "rejections", "upper"), "count|344.0", "no count"),
                (344, (*cells, "rejections", "lower"), "side|rejections", "the sides"),
                (False, (*cells, "at most 0.0375"), "cell|counts", "other results"),
                (True, (*power, "meets the power rule"), "power", "another result"),
                ([400] * 200, (*first, *rule, "rejections"), "power", "another result"),
                ([319] * 199, (*first, *rule, "rejections"), "power|draws", "199 draws"),
                (300, (*first, *rule, "samples of a draw"), "power|samples", "another study"),
                ("trial", (*power, "plan"), "power|plan", "another study"),
                (None, (*sparse,), "constructions", "another study"),
                (400, (*sparse, "samples of a draw"), "sparse", "another study"),
                (201, (*sparse, "rejections", 0), "sparse", "no count"),
                ([200] * 199, (*sparse, "rejections"), "sparse", "199 draws"),
                ("1/7", (*sparse, "90th percentile"), "sparse", "another result"),
                ({"scale": 199}, (*sparse, "draws"), "sparse", "other kinds"),
                (-1, (*sparse, "not evaluable samples"), "sparse", "no count"),
                (None, (*power, "agreement"), "agreement", "other fields"),
                (99, (*power, "resamples"), "24x30", "another study"),
                (2_001, (*power, "agreement", "compared"), "9,999", "no count"),
                (0, (*power, "agreement", "compared"), "9,999", "comparison with 9,999"),
                (21, (*power, "agreement", "differ"), "24x30", "comparison with 9,999"),
                (True, (*power, "agreement", "computed again at 9,999"), "24x30",
                 "comparison with 9,999"),
                ({"scale": 199, T.INFEASIBLE: 1}, (*first, *rule, "draws"), "24x30",
                 "other kinds"),
                (2_001, (*power, "agreement", "differ"), "9,999", "no count"),
                ([0.5] * 24, ("input", "floors"), "form", "not in its form"),
                ("2/2", ("input", "largest"), "form", "not in its form"),
                ([["0"] * 5] * 23 + [["0"] * 4 + [None]], ("input", "differences"), "calibration/4",
                 "does not have its form|not in its form"),
                (evidence["input"]["differences"][1:] + [["1/3", "0", "0", "0", "0"]],
                 ("input", "differences"), "10|multiple|form|round", "not in its form"),
                (evidence["secondary"][1:], ("secondary",), "secondary|rows|cells", "rows of the"),
                ([40] * 24, ("designs", "6"), "design", "other designs")):
            with self.subTest(path=path, value=str(value)[:40]):
                bad = changed(value, *path)
                with self.assertRaisesRegex(R.Refused, mine):
                    R.judged(bad, manifest, after)
                with self.assertRaisesRegex(I.IntegrityError, theirs), I.well_formed():
                    I.expected({**manifest, "after the screen": {**after, "calibration": bad}},
                               D.FINAL)
        for bad in (None, 40, [], {}, {"streams": 40}):
            with self.assertRaises(R.Refused):
                R.judged(bad, manifest, after)
            with self.assertRaises(I.IntegrityError), I.well_formed():
                I.expected({**manifest, "after the screen": {**after, "calibration": bad}}, D.FINAL)
        # and the evidence of a screen with another number of planning-relevant starts
        with self.assertRaisesRegex(R.Refused, "25 starts|24 starts"):
            R.judged(evidence_for(screen_rows(25)), manifest, after)

    def test_a_run_on_final_data_needs_the_screen(self) -> None:
        with self.assertRaisesRegex(R.Refused, "before the screen"):
            R.protocol_of(benchmark(), D.FINAL)
        other = json.loads(benchmark())
        other["units"][D.VALIDATION]["rows"][3]["stream"] += 1
        with self.assertRaisesRegex(R.Refused, "this code makes: units"):
            R.protocol_of(DP.canonical(other), D.VALIDATION)

    def test_a_manifest_that_asks_for_something_else(self) -> None:
        """Every entry but the screen has to be what this code makes, for both sets; what the
        screen filled in has to agree with itself."""
        screened = after_the_screen()
        for path, value in ((("what a run is computed with", "budget"), 49),
                            (("what a run is computed with", "settings sha256"), "0" * 64),
                            (("what a run is computed with", "true values"), {"jam_prior": "1/2"}),
                            (("what a run is computed with", "solver settings", "x"), 1),
                            (("refitting", "scheduled looks"), [10, 640]),
                            (("held-out", "episodes"), 499), (("held-out", "sets"), []),
                            (("seeds", "evaluation indices by look", "640"), [1_001, 1_500]),
                            (("units", D.VALIDATION, "rows"), []),
                            (("units", D.FINAL, "arms of an added unit"), ["S1"]),
                            (("final B", "arms"), ["S1", "S0"]), (("another entry",), 1)):
            for name, data in ((D.VALIDATION, benchmark()), (D.FINAL, screened)):
                other = json.loads(data)
                at = other
                for key in path[:-1]:
                    at = at[key]
                at[path[-1]] = value
                with self.subTest(path=path, set=name), self.assertRaisesRegex(
                        R.Refused, f"this code makes: {path[0]}"):
                    R.protocol_of(DP.canonical(other), name)
        due = I.expected
        with mock.patch.object(I, "expected", lambda b, name: {**due(b, name), "budget": 49}), \
                self.assertRaisesRegex(R.Refused, "expects another protocol: budget"):
            R.protocol_of(benchmark(), D.VALIDATION)
        after = json.loads(screened)
        after["after the screen"]["planning-relevant"].pop()
        with self.assertRaises((R.Refused, I.IntegrityError)):
            R.protocol_of(DP.canonical(after), D.FINAL)

    def test_the_manifest_after_the_screen(self) -> None:
        rows = screen_rows(17)
        evidence = evidence_for(rows)
        data = R.screened(benchmark(), rows, evidence, HANDED)
        before, after = json.loads(benchmark()), json.loads(data)
        told = after.pop("after the screen")
        self.assertEqual((after.pop(R.HANDED_OVER), after.pop(D.ADDED)), (HANDED, D.added()))
        empty = before.pop("after the screen")
        self.assertEqual(after, before)
        self.assertEqual(set(told), set(empty))
        self.assertEqual((empty["calibration"], told["calibration"]), (None, evidence))
        self.assertEqual(set(told["strata"]), set(empty["strata"]))
        self.assertEqual((len(told["gaps"]), len(told["planning-relevant"]), told[R.STREAMS]),
                         (len(rows), 18, 40))
        no_class = [dataclasses.replace(r, stratum=D.WITH_R2) if r.start in told["strata"] else r
                    for r in rows]
        fewer = screen_rows(16)                     # a screen for which there is no candidate
        for given in ((data, rows, evidence), (benchmark(), rows[1:], evidence),
                      (benchmark(), rows, None), (benchmark(), rows, evidence_for(rows, [])),
                      (benchmark(), rows, {**evidence, "source": "0" * 64}),
                      (benchmark(), fewer, evidence), (benchmark(), rows, evidence_for(fewer)),
                      (benchmark(), rows[::-1], evidence), (benchmark(), no_class, evidence)):
            with self.assertRaises(R.Refused):
                R.screened(*given, HANDED)

    def test_the_screen_of_a_start(self) -> None:
        """Development data, a short screen: the gaps are those of every stream by itself."""
        solver, sizes = batches(R.qmdp(), lambda n, made: made)
        start, setup, true = JAM[TWICE], SETUPS[D.JAM], D.true_start(D.JAM).document
        with mock.patch.object(D, "screen_repairs", wraps=D.screen_repairs) as classed:
            row = R.screen_start(start, 3, R.Policies(solver, self.root), D.DEVELOPMENT,
                                 collected=range(6), evaluated_on=range(500, 503))
        self.assertEqual(len(sizes), 1)

        def alone(tables: Any) -> Tuple[bytes, str]:
            return DP.qmdp_policy(tables), DP.TEST_QMDP
        due = []
        for k in range(5):
            seeds = [[D.screen_seed(D.DEVELOPMENT, 3, k, i) for i in x]
                     for x in (range(6), range(500, 503))]
            due.append(D.planning_gap(true, start.document, D.collect_screen(
                setup, start, seeds[0]).episodes, D.evaluator(setup, seeds[1], alone)))
        self.assertEqual((start.stratum, row.gaps), (D.WITH_R2, tuple(due)))
        pooled = [e for k in range(5) for e in D.collect_screen(setup, start, [
            D.screen_seed(D.DEVELOPMENT, 3, k, i) for i in range(6)]).episodes]
        self.assertEqual([[t["episodes"] for t in row.tally[phase]]
                          for phase in ("collection", "evaluation")], [[6] * 5, [3] * 10])
        self.assertEqual(row.stratum, D.screen_class(start.document, pooled))
        classed.assert_called_once_with(start.document, pooled)      # of all five streams
        self.assertEqual(row.repairs, D.repairs_json(D.screen_repairs(start.document, pooled)))
        # what it keeps gives it again, and the reader finds a row of it whole
        of = D.screen_identity("b", 3, start, (solver.kind, "s"), range(6), range(500, 503),
                               D.DEVELOPMENT)
        stored = json.loads(DP.canonical({"of": of, **row.to_json()}))
        self.assertEqual(DP.canonical(D.read_screened(stored, of, start).to_json()),
                         DP.canonical(row.to_json()))
        single = R.screen_start(JAM[WRONG], 4, R.Policies(solver, self.root), D.DEVELOPMENT,
                                collected=range(1), evaluated_on=range(500, 501))
        self.assertEqual(single.stratum, JAM[WRONG].stratum)     # by the witnesses, not the screen
        broken = dataclasses.replace(solver, batch=lambda tables, settings: [None] * len(tables))
        with self.assertRaisesRegex(R.Refused, "no policy"):
            R.screen_start(start, 3, R.Policies(broken, self.root / "b"), D.DEVELOPMENT,
                           collected=range(1), evaluated_on=range(500, 501))

    def screening(self, stop: int = 0) -> Tuple[Callable[..., Any], List[str], Dict[str, Any]]:
        """`run_screen` on a made-up screen: no episode is made. It stops at the call `stop`."""
        solver = R.julia()
        rows = {r["start"]: D.Screened(r["start"], r["stratum"], tuple(map(F, r["gaps"])), r["tally"],
                                       r["streams"], r["repairs"]) for r in whole_rows(2)}
        asked = [""][:0]

        def one(start: D.Start, place: int, policies: Any, name: str, allow: Any, run: Any
                ) -> D.Screened:
            self.assertEqual((D.starts()[place], name, allow), (start, D.VALIDATION, "x"))
            asked.append(start.id)
            if len(asked) == stop:
                raise Cut
            return rows[start.id]
        for target, name, what in ((R, "screen_start", one), (R, "committed", lambda paths: None)):
            there = mock.patch.object(target, name, what)
            there.start()
            self.addCleanup(there.stop)
        approved = self.root / "approved.json"
        approve(approved, validation=DP.sha256(benchmark()))
        folder = self.root / "out"
        return functools.partial(R.run_screen, folder, R.Policies(solver, folder), "x",
                                 approved=approved), asked, rows

    def test_the_screen_goes_on_where_it_stopped(self) -> None:
        run_, asked, rows = self.screening(stop=5)
        (self.root / "approved.json").unlink()
        with self.assertRaisesRegex(R.Refused, "no approval"):
            run_(benchmark())
        approve(self.root / "approved.json", validation=DP.sha256(benchmark()))
        with self.assertRaises(Cut):
            run_(benchmark())
        self.assertEqual(run_(benchmark()), list(rows.values()))
        self.assertEqual(len(asked), len(rows) + 1)
        before = files(self.root)
        self.assertEqual(run_(benchmark()), list(rows.values()))         # nothing is made again
        self.assertEqual((len(asked), files(self.root)), (len(rows) + 1, before))

    def test_a_screen_is_not_mixed_with_another(self) -> None:
        """A.8, 9: what is stored is used for the identity that made it alone. Each thing that a row
        depends on is changed between two calls; nothing is computed, and no file is written over."""
        run_, asked, rows = self.screening(stop=4)
        with self.assertRaises(Cut):
            run_(benchmark())
        before, made = files(self.root), len(asked)
        self.assertEqual(sum(name.startswith("out/screen/start_") for name in before), 3)

        def refused(reason: str, *patches: Any, data: Optional[bytes] = None) -> None:
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                if data is not None:
                    approve(self.root / "approved.json", validation=DP.sha256(data))
                with self.assertRaisesRegex(R.Refused, reason):
                    run_(data or benchmark())
            approve(self.root / "approved.json", validation=DP.sha256(benchmark()))
            self.assertEqual((len(asked), files(self.root)), (made, before))
        # another benchmark, one that this code makes: it is approved, and the rows are of the first
        other = json.loads(benchmark())
        other["intentional pairings"].append("another")
        data = DP.canonical(other) + b"\n"
        refused("not the one that this code makes", data=data)
        refused("another benchmark", mock.patch.object(D, "manifest_bytes", lambda: data), data=data)
        block = D.SCREEN[D.VALIDATION]
        here = R.Policies(dataclasses.replace(R.julia(), settings=dataclasses.replace(
            R.julia().settings, max_steps=499)), self.root / "out")
        real, starts = D.screen_identity, D.starts()
        moved = mock.patch.dict(D.SCREEN, {
            D.VALIDATION: dataclasses.replace(block, base=block.base + 1)})
        refused("not the one that this code makes", moved)      # the manifest has the seeds too,
        refused("another collection, evaluation", moved,        # and so has every row
                mock.patch.object(D, "manifest_bytes", benchmark))
        refused("another settings", mock.patch.object(R, "Policies", lambda *_: here),
                mock.patch.object(run_.args[1], "solver", here.solver))
        refused("another collection, episodes", mock.patch.object(
            D, "screen_identity", lambda *given: real(*given, collected=range(501))))
        refused("another episodes, evaluation", mock.patch.object(
            D, "screen_identity", lambda *given: real(*given, evaluated=range(500, 900))))
        refused("another .*start", mock.patch.object(D, "manifest_bytes", benchmark),
                mock.patch.object(D, "starts", lambda: (starts[1], starts[0], *starts[2:])))
        refused("another code", mock.patch.object(D, "manifest_bytes", benchmark),
                mock.patch.object(D, "screen_code", lambda: {}))

    def test_a_row_that_is_missing_doubled_or_spoiled(self) -> None:
        run_, asked, rows = self.screening()
        run_(benchmark())
        folder, made = self.root / "out" / "screen", len(asked)
        first, second = folder / "start_0.json", folder / "start_1.json"
        whole = first.read_bytes()
        stored = json.loads(whole)

        def refused(reason: str) -> None:
            with self.assertRaisesRegex(R.Refused, reason):
                run_(benchmark())
            self.assertEqual(len(asked), made)
        second.write_bytes(whole)                                     # a row twice
        refused("start_1.json: .*another .*place")
        second.unlink()
        first.write_bytes(DP.canonical({**stored, "gaps": stored["gaps"][:3]}))
        refused("not a gap for every stream")       # found before the missing one is computed
        for data in (b"", b"{", b"[]", whole + b"\n", whole.replace(b"{", b'{"start":"x",', 1),
                     DP.canonical({k: v for k, v in stored.items() if k != "of"})):
            first.write_bytes(data)
            refused("start_0.json")
        first.write_bytes(whole)
        (folder / "start_99.json").write_bytes(whole)
        refused("files that are of no start of the screen: start_99.json")
        (folder / "start_99.json").unlink()
        with R.alone(folder):
            refused("another process works in screen")
        self.assertEqual(len(run_(benchmark())), len(rows))           # the missing one is made
        self.assertEqual(asked[made:], [D.starts()[1].id])

    def test_a_mixed_screen_is_not_finalized(self) -> None:
        """The command that writes the files of the screen reads the same rows with the same check. It
        takes no evidence of a calibration (A.10, 6), and it runs with the code of the commit alone."""
        run_, asked, rows = self.screening()
        run_(benchmark())
        path = self.root / "out" / "screen" / "start_7.json"
        stored = json.loads(path.read_bytes())
        path.write_bytes(DP.canonical({**stored, "of": {**stored["of"], "benchmark": "0" * 64}}))
        given = argparse.Namespace(set=D.VALIDATION, out=self.root / "out")
        watch = type("Watch", (), {"check": staticmethod(lambda: None)})
        source = source_now()
        with mock.patch.object(R, "_registered", return_value=("x", benchmark())), \
                mock.patch.object(I, "check_screen") as opened, \
                mock.patch.object(R, "APPROVED", self.root / "approved.json"):
            with mock.patch.object(R, "tree_of", lambda _: "0" * 40), \
                    self.assertRaisesRegex(R.Refused, "not committed as it is"):
                R._screen(given, R.julia(), watch)
            with mock.patch.object(R, "source_of", return_value=source) as asked_for:
                with self.assertRaisesRegex(R.Refused, "start_7.json: .*another benchmark"):
                    R._screen(given, R.julia(), watch)
                self.assertFalse((given.out / D.SCREEN_HEADER).exists())
                path.write_bytes(DP.canonical(stored))
                opened.assert_not_called()
                said = R._screen(given, R.julia(), watch)
                (b, digest, folder, texts, policies), _ = opened.call_args
                self.assertEqual((b, digest, policies), (
                    json.loads(benchmark()), DP.sha256(benchmark()), given.out / "blobs"))
                self.assertNotEqual(folder, given.out)             # before a file is at its place
                self.assertFalse(folder.exists())
                self.assertEqual(set(texts), {s.sha256 for s in (D.true_start(), *D.starts())})
                asked_for.assert_called_with(D.SCREEN_CODE)
                first = {name: (given.out / name).read_bytes() for name in D.SCREEN_FILES}
                self.assertEqual(said["files"], {n: DP.sha256(x) for n, x in first.items()})
                self.assertEqual(json.loads(first[D.SCREEN_HEADER])["commit"], source["commit"])
                self.assertEqual(json.loads(gzip.decompress(first[D.SCREEN_SOURCE])), source)
                self.assertEqual([r.start for r in R.read_screen(given.out, benchmark())],
                                 list(rows))
                # again, and at another commit with the same code: the same files
                self.assertEqual(R._screen(given, R.julia(), watch), said)
                with mock.patch.object(R, "source_of", return_value=snapshot(
                        files_of(D.SCREEN_CODE), "b" * 40, patterns=D.SCREEN_CODE)):
                    self.assertEqual(R._screen(given, R.julia(), watch), said)
                (given.out / D.SCREEN_ROWS).write_bytes(b"x")
                with self.assertRaises(FileExistsError):
                    R._screen(given, R.julia(), watch)
        self.assertEqual(len(asked), len(rows))
        self.assertEqual([said["episodes"][phase]["episodes"] for phase in (
            "collection", "evaluation")], [len(rows) * 2_500, len(rows) * 5_000])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            R.parsed(["screen", "--out", "x", "--calibration", "y"])


class TestGuards(Case):
    """Nothing of validation or final data is made, solved or sent without all that opens it."""

    def setUp(self) -> None:
        super().setUp()
        self.manifest, self.approval = self.root / D.MANIFEST.name, self.root / "approved.json"
        there = mock.patch.object(R, "APPROVED", self.approval)
        there.start()
        self.addCleanup(there.stop)
        there = mock.patch.object(R, "handed_over")         # `tests.test_t15_screen` has the files
        self.handed = there.start()
        self.addCleanup(there.stop)
        there = mock.patch.object(I, "check_handoff")
        self.verified = there.start()
        self.addCleanup(there.stop)
        there = mock.patch.object(R, "source_of", lambda patterns, *_: source_now(patterns))
        there.start()
        self.addCleanup(there.stop)
        for target, name in ((D, "_seed"), (D, "generated_seed"), (D, "generated_document"),
                             (L, "run_episode"), (D, "run_episode"), (R, "solve_batch"),
                             (t9_live, "build_repair_writer"), (t9_live, "versions")):
            stopped = mock.patch.object(target, name, side_effect=Fired(name))
            stopped.start()
            self.addCleanup(stopped.stop)

    def argv(self, command: str, name: str) -> List[str]:
        out = self.root / "out"
        given = [command, "--out", str(out), "--open", name, "--benchmark", str(self.manifest)]
        if command == "evaluate":
            R.write_durably(out / "raw" / "protocol.json", DP.canonical({
                "set": name, "benchmark": "x"}))
        else:
            given += ["--set", name]
        if command == "collect":
            given += ["--approval", "test-1"]
        return given

    def refused(self, argv: Sequence[str], env: Dict[str, str], reason: str,
                error: Any = R.Refused, committed: bool = True) -> None:
        before = files(self.root)
        with mock.patch.dict(os.environ, env), self.assertRaisesRegex(error, reason):
            for name in {R.TOKEN, t9_live.LIVE_ENV} - set(env):
                os.environ.pop(name, None)
            if committed:
                with mock.patch.object(R, "committed", lambda paths: None):
                    R.main(argv)
            else:
                R.main(argv)
        self.assertEqual(files(self.root), before)

    def test_every_command_on_a_closed_set(self) -> None:
        """Each of the conditions alone is missing, and each time the command stops before anything
        is made; with all of them, the first thing it makes is the guard of this module."""
        for name in I.REGISTERED:
            self.manifest.write_bytes(benchmark() if name == D.VALIDATION else after_the_screen())
            digest = DP.sha256(self.manifest.read_bytes())
            protocol = R.protocol_of(self.manifest.read_bytes(), name)
            budget = {**{k: v for k, v in AUTHORIZED.items() if k not in ("set", "benchmark")},
                      "protocol": DP.sha256(DP.canonical(protocol) + b"\n"), "folder": D.LIVE["folder"]}
            live: Json = {"live": {name: budget}}
            approve(self.approval, **{name: digest}, **live)
            env = {R.TOKEN: name, t9_live.LIVE_ENV: "1"}
            other = next(x for x in I.REGISTERED if x != name)
            for command in ("collect", "replay", "screen", "open-loop", "evaluate"):
                argv = self.argv(command, name)
                self.handed.reset_mock()
                self.verified.reset_mock(side_effect=True)
                with self.subTest(command=command, set=name):
                    if command == "screen" and name == D.FINAL:
                        self.refused(argv, env, "validation data")
                        continue
                    self.refused(argv, {**env, R.TOKEN: other}, name, SetClosed)
                    self.refused(argv, {k: v for k, v in env.items() if k != R.TOKEN}, name,
                                 SetClosed)
                    at = argv.index("--open")
                    self.refused(argv[:at] + argv[at + 2:], env, "needs --open")
                    self.refused([*argv[:at + 1], other, *argv[at + 2:]], env,
                                 *((name, SetClosed) if command == "evaluate" else
                                   ("needs --open",)))
                    at = argv.index("--benchmark")
                    self.refused(argv[:at] + argv[at + 2:], env, "committed manifest")
                    self.refused(argv, env, "benchmark_v2.json is not committed", committed=False)
                    mine = self.manifest.read_bytes()
                    old = (D.PROTOCOL / "benchmark.json").read_bytes()
                    self.manifest.write_bytes(old)          # the first one, and approved
                    approve(self.approval, **{name: DP.sha256(old)}, **live)
                    self.refused(argv, env, "format maaos-t15-benchmark/2")
                    self.manifest.write_bytes(mine)
                    approve(self.approval, **{name: digest}, **live)
                    self.approval.unlink()
                    self.refused(argv, env, "no approval")
                    for stated, reason in (({name: "0" * 64}, "another manifest"),
                                           ({other: digest}, f"no manifest is approved for {name}"),
                                           ({name: digest, "format": "x"}, "not maaos-t15-app"),
                                           ({name: digest.upper()}, "not maaos-t15-app"),
                                           ({name: digest, "mode": "x"}, "not maaos-t15-app")):
                        approve(self.approval, **stated)
                        self.refused(argv, env, reason)
                    self.approval.write_bytes(b"[")
                    self.refused(argv, env, "approved.json")
                    twice = (f'{{"{name}":"{"0" * 64}","format":"{R.APPROVED_FORMAT}",'
                             f'"{name}":"{digest}"}}\n').encode()
                    for data in (twice, DP.canonical({"format": R.APPROVED_FORMAT, name: digest})):
                        self.approval.write_bytes(data)
                        self.refused(argv, env, "not in canonical form")
                    approve(self.approval, **{name: digest}, **live)
                    self.refused([*argv, "--solver", "qmdp"], env, "pinned solver")
                    if command == "collect":
                        self.refused(argv, {R.TOKEN: name}, "opt-in: set MAAOS_LIVE_LM=1")
                        at = argv.index("--approval")
                        none, theirs = f"no live budget is approved for {name}", D.LIVE["set"]
                        self.refused(argv[:at], env, none if name != theirs else "says None")
                        self.refused([*argv[:at + 1], "test-2"], env,
                                     none if name != theirs else "says 'test-2'")
                        form = "ceilings of a live budget|has other entries|name or the protocol|" \
                               "amount of money"
                        for change, reason in (
                                ({"protocol": "0" * 64}, "another protocol"),
                                ({"folder": "elsewhere"}, "another folder"),
                                ({"completion tokens of an attempt at most": 32_767},
                                 "assume fewer"),
                                ({"logical requests": 5_377, "provider attempts": 16_140}, form),
                                ({"logical requests": 0, "provider attempts": 9}, form),
                                ({"logical requests": 100}, form),
                                ({"logical requests": "100"}, form),
                                ({"pauses": 4}, form), ({"US dollars at most": "0"}, form),
                                ({"US dollars at most": 12.5}, form),
                                ({"US dollars at most": "1e3"}, form),
                                ({"US dollars for a million prompt tokens": "-1"}, form),
                                ({"prompt tokens of an attempt at most": 0}, form),
                                ({"completion tokens of an attempt at most": 0}, form),
                                ({"approval": ""}, form), ({"note": "x"}, form)):
                            approve(self.approval, **{name: digest},
                                    live={name: {**budget, **change}})
                            self.refused(argv, env, none if name != theirs and reason != form
                                         else reason)
                        for listed in ({}, {"live": {}}, {"live": {other: budget}}, {"live": 100}):
                            approve(self.approval, **{name: digest}, **listed)
                            self.refused(argv, env, "no live budget is approved|without an approved "
                                                    "manifest")
                        approve(self.approval, **{name: digest}, **live)
                    refused = command == "evaluate" or name == D.FINAL and command == "replay" \
                        or name == D.VALIDATION and command == "collect"        # no arm asks there
                    with mock.patch.dict(os.environ, env), \
                            mock.patch.object(R, "committed", lambda paths: None), \
                            self.assertRaises(R.Refused if refused else Fired):
                        R.main(argv)
                    if name == D.VALIDATION:
                        self.handed.assert_not_called()
                        self.verified.assert_not_called()
                    else:                       # the files behind the manifest, before the run
                        self.handed.assert_called_with(self.manifest.read_bytes())
                        self.verified.assert_called_with(json.loads(self.manifest.read_bytes()),
                                                         D.DESIGN, D.VALIDATION_RUN, R.APPROVED)
                        self.verified.side_effect = I.IntegrityError("of another run")
                        with mock.patch.dict(os.environ, env), \
                                mock.patch.object(R, "committed", lambda paths: None), \
                                self.assertRaisesRegex(I.IntegrityError, "of another run"):
                            R.main(argv)
                    for left in ("out", "live"):
                        shutil.rmtree(self.root / left, ignore_errors=True)

    def test_a_run_on_a_closed_set_by_the_functions(self) -> None:
        """The same without the commands: a run is not opened without its token, and takes the
        pinned solver alone; the screened manifest is needed on final data."""
        data = {D.VALIDATION: benchmark(), D.FINAL: after_the_screen()}
        there = mock.patch.object(R, "committed", lambda paths: None)
        there.start()
        self.addCleanup(there.stop)
        with self.assertRaisesRegex(R.Refused, "no approval"):
            R.Run(self.root / "x", R.protocol_of(benchmark(), D.VALIDATION), R.julia(),
                  allow=D.VALIDATION)
        approve(self.approval, **{name: DP.sha256(x) for name, x in data.items()})
        for name in I.REGISTERED:
            protocol = R.protocol_of(data[name], name)
            for allow in (None, D.DEVELOPMENT, next(x for x in I.REGISTERED if x != name)):
                with self.assertRaises(SetClosed):
                    R.Run(self.root / "x", protocol, R.julia(), allow=allow)
            with self.assertRaisesRegex(R.Refused, "pinned solver"):
                R.Run(self.root / "x", protocol, R.qmdp(), allow=name)
            run = R.Run(self.root / "x", protocol, R.julia(), allow=name)
            self.assertEqual((run.job.final, run.job.held_out), (True, 500 * (name == D.FINAL)))
            self.assertEqual({k: len(x) for k, x in (run.job.evaluation or {}).items()},
                             {e: len(x) for e, x in D.EVALUATED.items()})
            for bad in ({**protocol, "looks": [10, 40]}, {**protocol, "true": "0" * 64},
                        {**protocol, "starts": {**protocol["starts"], D.TRUE: {
                            **protocol["starts"][D.regression()[0].id]}}}):
                with self.assertRaises(R.Refused):
                    R.Run(self.root / "x", bad, R.julia(), allow=name)
            with self.assertRaisesRegex(R.Refused, "the looks"):
                R.Run(self.root / "x", {**protocol, "looks": [10, 40], "evaluation": {
                    "10": 100, "40": 500}}, R.julia(), allow=name)
        self.assertFalse((self.root / "x" / "raw").exists())

    def test_the_approval_is_a_committed_file(self) -> None:
        """One that git does not have does not count."""
        digest = "a" * 64
        approve(self.approval, validation=digest)
        with self.assertRaisesRegex(R.Refused, "approved.json is not committed"):
            R.check_approved(self.approval, D.VALIDATION, digest)
        with mock.patch.object(R, "committed", lambda paths: None):
            R.check_approved(self.approval, D.VALIDATION, digest)

    def test_the_approval_of_the_study(self) -> None:
        """It names a study input; it is another entry than those of the sets; none implies it."""
        digest = "a" * 64
        with mock.patch.object(R, "committed", lambda paths: None):
            for entries, what in (
                    ({D.VALIDATION: digest, D.FINAL: digest}, "no study input is approved for stage 2"),
                    ({D.VALIDATION: digest, "study": "b" * 64}, "another study input is approved"),
                    ({"study": digest}, "without an approved manifest for validation"),
                    ({D.FINAL: digest, "study": digest}, "without an approved manifest"),
                    ({D.VALIDATION: digest, "study": digest[1:]}, f"not {R.APPROVED_FORMAT}"),
                    ({D.VALIDATION: digest, "study": {"input": digest}}, f"not {R.APPROVED_FORMAT}"),
                    ({D.VALIDATION: digest, "Study": digest}, f"not {R.APPROVED_FORMAT}")):
                approve(self.approval, **entries)
                with self.subTest(entries), self.assertRaisesRegex(R.Refused, what):
                    R.check_approved(self.approval, I.STUDY_APPROVED, digest)
            approve(self.approval, validation="b" * 64, study=digest)
            R.check_approved(self.approval, I.STUDY_APPROVED, digest)
            with self.assertRaisesRegex(R.Refused, "no manifest is approved for final"):
                R.check_approved(self.approval, D.FINAL, digest)

    def test_the_mode_of_an_evaluation_is_the_callers(self) -> None:
        """`--fixture` or the set of `--open`, one of them; what the run says of itself opens
        nothing: a registered run is no fixture, and a development run is no registered one."""
        self.manifest.write_bytes(benchmark())
        approve(self.approval, validation=DP.sha256(benchmark()))
        env, path = {R.TOKEN: D.VALIDATION}, self.root / "out" / "raw" / "protocol.json"
        base = ["evaluate", "--out", str(self.root / "out"), "--benchmark", str(self.manifest)]
        for said, flags in ((D.VALIDATION, ["--fixture"]), (D.FINAL, ["--fixture"]),
                            (D.DEVELOPMENT, ["--open", D.VALIDATION]),
                            (D.FINAL, ["--open", D.VALIDATION])):
            R.write_durably(path, DP.canonical({"set": said, "benchmark": None, "fixture": True}))
            self.refused([*base, *flags], env, f"a run on {said} data is not evaluated like this")
        for flags in ([], ["--fixture", "--open", D.VALIDATION]):
            self.refused([*base, *flags], env, "needs --open SET, or --fixture")

    def test_what_is_committed(self) -> None:
        """A frozen file of the repository; a file that git does not have; and a file that differs
        from the one git has, by the second of the two questions."""
        frozen = D.ROOT / "docs" / "decisions" / "P0_V1_DECISIONS.md"
        R.committed([frozen])
        self.manifest.write_bytes(b"x")
        with self.assertRaisesRegex(R.Refused, "benchmark_v2.json is not committed"):
            R.committed([frozen, self.manifest])
        self.assertEqual(R.git("cat-file", "-t", "HEAD"), b"commit\n")
        with self.assertRaisesRegex(R.Refused, "git cat-file"):
            R.git("cat-file", "-t", "0" * 40)
        for question in ("ls-files", "diff"):
            def run(argv: Sequence[str], **_: Any) -> Any:
                return subprocess.CompletedProcess(argv, int(question in argv))
            with mock.patch.object(subprocess, "run", run), self.assertRaises(R.Refused):
                R.committed([frozen])


class TestCommands(Case):

    def test_a_development_run_and_its_evaluation(self) -> None:
        """The command makes the run, the evaluation gives it to the verifier as a fixture."""
        out = self.root / "out"
        argv = ["development", "--out", str(out), "--solver", "qmdp", "--starts", "1",
                "--horizon", "10", "--episodes", "1"]
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            R.main(argv)
        self.assertEqual(json.loads(said.getvalue()), {"folder": str(out / "raw"), "units": 1})
        run = V.RawRun.load(out / "raw")
        self.assertEqual([r["arm"] for r in run.unit_arms], [a for a in R.ARMS if a not in R.LIVE])
        self.assertEqual((run.protocol["set"], run.protocol["benchmark"]), (D.DEVELOPMENT, None))
        self.assertFalse({"mode", "fixture"} & set(run.protocol))
        with self.assertRaisesRegex(R.Refused, "--benchmark FILE"):
            R.main([*argv, "--open-loop", "1"])
        with self.assertRaisesRegex(R.Refused, "format maaos-t15-benchmark/2"):
            R.main([*argv, "--open-loop", "1", "--benchmark", str(D.PROTOCOL / "benchmark.json")])
        times = json.loads((out / "raw" / "times_raw.json").read_bytes())
        self.assertEqual(set(times["units"]["0"]["S1"]["seconds"]),
                         {"learning", "evaluation", "looks"})
        self.assertEqual((times["units"]["0"]["S1"]["episodes"], times["solver"]["solves"]),
                         (10, len(run.policies)))
        for private in (platform.node(), str(Path.home()), str(self.root)):
            self.assertNotIn(private, json.dumps(times))
        given: List[Any] = []
        real = I.verify

        def verify(folder: Path, **named: Any) -> Json:
            given.append((folder, named))
            return real(folder, stream, **named)
        # the open loop is made again first, and what it refuses is not evaluated
        with mock.patch.object(R, "open_loop_again", side_effect=R.Refused("made again")), \
                self.assertRaisesRegex(R.Refused, "made again"):
            R.main(["evaluate", "--out", str(out), "--fixture"])
        self.assertFalse((out / "raw" / "results.json").exists())
        with mock.patch.object(R, "evaluate", evaluated_by(R.evaluate)), \
                mock.patch.object(I, "verify", verify), contextlib.redirect_stdout(said):
            R.main(["evaluate", "--out", str(out), "--fixture"])
        # the candidate is verified, in a folder of its own that is gone when it is published
        (candidate, named), = given
        self.assertEqual((candidate.parent, candidate.exists()), (out, False))
        self.assertEqual(named, {"fixture": True, "benchmark": None, "policies": out / "blobs"})
        I.verify(out / "raw", stream, **named)

    def test_the_earlier_development_runs_are_kept_and_refused(self) -> None:
        """Stage 9a in the raw formats before A.8, which has no tallies of the episodes and no
        evidence of an open-loop unit, before A.10, which has the evidence of a unit and not of its
        looks, and before A.11, which has no line of an episode. The files are what they were: the
        last manifest, whose digest is written here, holds the digests of all of them. The code of
        now reads them as nothing."""
        for run, domain, last, missing in (
                ("development", D.JAM,
                 "7a2ef043b3176edf44f15f06af7ad7a5f6189abda7358b43685630b9e937d473",
                 {"format", "sources", "uncalibrated"}),
                ("development", D.WEDGE,
                 "f61c6322e007deb48b0dd809f7dfc9d9e65cf7df1c0065ed5b180c758dfb1ce2",
                 {"format", "sources", "uncalibrated"}),
                ("development_v2", D.JAM,
                 "62cc0299e9e2091cd0563cc5d160eef5905e2d35102a54e0f731121d9db19a9b", set()),
                ("development_v2", D.WEDGE,
                 "c9c9700fcec481103b37dbe0c451f9a17e721a186cff433472d7319754bb1227", set()),
                ("development_v3", D.JAM,
                 "7112d159f9fc3ec53b4b8e2da7f825d2fc0bf1a447b057af538493399faca497", set()),
                ("development_v3", D.WEDGE,
                 "c66334f33304506c11c566cb98b83de23d236f6577e3a778473a9fb6f23dd21c", set())):
            folder = D.PROTOCOL.parent / run / domain
            there = files(folder)
            self.assertEqual(DP.sha256(there[I.manifest_name("metrics")]), last)
            sealed: Set[str] = set()
            for name in (n for n in there if n.startswith("manifest_")):
                held = json.loads(there[name])
                for file, digest in (*held["files"].items(), *(
                        (I.manifest_name(kind), x) for kind, x in held["after"].items())):
                    self.assertEqual(DP.sha256(there[file]), digest, file)
                    sealed.add(file)
            self.assertEqual(set(there) - sealed, {I.manifest_name("metrics")})
            with self.assertRaisesRegex(ValueError, "another format than maaos-t15-raw/4"):
                V.RawRun.load(folder)
            self.assertEqual(I.STATED ^ set(json.loads(there["protocol.json"])), missing)
            with self.assertRaisesRegex(I.IntegrityError, "differ in .'implementation.json', "):
                I.verify(folder, fixture=True)
            # and with the implementation of now beside it, for what it is
            again = self.root / run / domain
            again.mkdir(parents=True)
            for name in I.RAW:
                if (folder / f"{name}.gz").exists() or (folder / name).exists():
                    shutil.copy(I.stored(folder, name), again)
            for name in I.MANIFESTS["metrics"]:
                shutil.copy(I.stored(folder, name), again)
            coded(again)
            for kind in I.MANIFESTS:
                I.seal(again, kind)
            with self.assertRaisesRegex(I.IntegrityError, "other entries than registered"):
                I.verify(again, fixture=True)

    def test_the_fourth_development_runs(self) -> None:
        """The same runs on the code after A.11. The metrics of the raw files have the same bytes when
        they are computed again, and the verifier takes the run as a fixture. What the third runs
        hold on models, policies, evidence, the open loop and the measures has not changed: those
        files have the same bytes. The arm T of the benchmark's domain deployed the registered
        policy. The runs are of the code of the commit that they name, which need not be that of now."""
        metrics = {*I.MANIFESTS["metrics"], I.manifest_name("metrics")}
        made = set()
        for domain in (D.JAM, D.WEDGE):
            there = files(D.PROTOCOL.parent / "development_v4" / domain)
            third = files(D.PROTOCOL.parent / "development_v3" / domain)
            self.assertEqual(set(there) - set(third), {I.IMPLEMENTATION, f"{I.SOURCE}.gz"})
            for name in ("deployments.jsonl.gz", "held_out_metrics.jsonl", "metrics.jsonl",
                         "open_loop.jsonl.gz", "policies.jsonl.gz", "records.jsonl.gz",
                         "requests.jsonl.gz", "texts.jsonl.gz"):
                self.assertEqual(there[name], third[name], name)
            again = self.root / domain
            again.mkdir()
            for name in set(there) - metrics:
                (again / name).write_bytes(there[name])
            V.write_evaluation(again)
            I.seal(again, "metrics")
            self.assertEqual(files(again), there)
            said = I.verify(again, fixture=True)
            self.assertEqual((said["set"], said["gate"], said["unit arms"], said["review required"]),
                             (D.DEVELOPMENT, None, 33, []))
            made.add(said["code"]["commit"])
        self.assertEqual((len(made), None in made), (1, False))
        deployed = {x["record"]["policy_sha256"] for x in V.RawRun.load(again).deployments
                    if x["arm"] == "T"}
        self.assertEqual(deployed, {json.loads(D.MANIFEST.read_bytes())["reference policy"]["sha256"]})

    def test_the_protocol_of_the_command_names_its_solver(self) -> None:
        for name, settings in (("qmdp", DP.QMDP_SETTINGS), ("julia", D.settings())):
            with mock.patch.object(R, "replay") as replay, \
                    contextlib.redirect_stdout(io.StringIO()):
                R.main(["development", "--out", str(self.root / name), "--solver", name])
            self.assertEqual(replay.call_args.args[0].protocol["settings"], settings.digest())

    def test_a_development_run_does_not_take_starts_of_the_benchmark(self) -> None:
        single = D.singles()[0].id
        with self.assertRaises(R.Refused):
            R.development(D.WEDGE, [single], ("P",), horizon=10)
        with self.assertRaises(R.Refused):
            R.development(D.JAM, [WRONG], ("P",), horizon=30)
        wedge = R.development(D.WEDGE, [D.regression()[0].id], ("P",), horizon=10)
        self.assertEqual(wedge["units"][0]["unit"], 250)


class TestReference(Case):

    def test_the_committed_reference_policy(self) -> None:
        """It is bound to the true model at its true values under the pinned settings, it is the
        one that the arm T deploys, and the committed comparison with the frozen policy is that of
        the two files. The frozen file has the bytes that ADR T7 pinned."""
        policy, stated = ((D.PROTOCOL / name).read_bytes() for name in (
            "reference_policy.json", "reference_comparison.json"))
        solver = dataclasses.replace(R.julia(), batch=lambda tables, settings: [policy])
        self.assertEqual(R.reference(solver), (policy, json.loads(stated)))
        self.assertEqual(stated, DP.canonical(json.loads(stated)) + b"\n")
        for changed in (policy.replace(b'"tables_sha256":"', b'"tables_sha256":"0', 1), policy[1:]):
            other = dataclasses.replace(solver, batch=lambda tables, settings: [changed])
            with self.assertRaisesRegex(R.Refused, "the true model has no policy"):
                R.reference(other)
        found = json.loads(stated)["frozen, reference"]
        self.assertEqual((found["solver_differences"], found["action_differences"],
                          found["alpha_vectors"], found["value_b0_difference"], found["beliefs"]),
                         (["prunethresh"], [], [112, 112], 0.0, 58))

    def test_the_arm_t_deploys_the_registered_file(self) -> None:
        """A run under the pinned solver does not solve the true model: T has the committed file,
        whatever the solver would give. The same policy with the first action at every vector
        loads and has the same binding; it is refused for what it is, in the place of the file, in
        the cache, and as the file of another model."""
        policy = (D.PROTOCOL / D.REFERENCE).read_bytes()
        data = json.loads(policy)
        altered = DP.canonical({**data, "alpha_actions": [data["alpha_actions"][0]] * len(
            data["alphas"])})
        self.assertNotEqual(altered, policy)
        AlphaVectorPolicy.from_json(json.loads(altered))
        bound = DP.read_binding(policy, DP.JULIA_BOUND)
        self.assertEqual(DP.read_binding(altered, DP.JULIA_BOUND), bound)
        solver = dataclasses.replace(R.julia(), batch=lambda tables, settings: [altered] * len(
            tables))

        def run(name: str) -> R.Run:
            return R.Run(self.root / name, R.development(
                D.WEDGE, [D.regression()[0].id], ("T",), horizon=10, episodes=(1, 2),
                settings=solver.settings), solver)
        x = run("a")
        R.replay(x)
        rows = V.read_json(x.raw, "deployments.jsonl", True)
        self.assertEqual([r["record"]["policy_sha256"] for r in rows], [DP.sha256(policy)])
        self.assertEqual(x.policies.solves, 0)
        y = run("b")                                      # an older run left another one there
        DP.PolicyCache(self.root / "b" / "cache", y.policies.blobs).store(
            bound.settings_sha256, bound.tables_sha256, altered, DP.JULIA_BOUND, "a solve")
        with self.assertRaisesRegex(DP.DeploymentRefused, "two solves of one input differ"):
            R.replay(y)
        self.assertEqual(list((self.root / "b").glob("parts/*")), [])
        shutil.copytree(D.PROTOCOL, self.root / "protocol")
        (self.root / "protocol" / D.REFERENCE).write_bytes(altered)
        with mock.patch.object(D, "PROTOCOL", self.root / "protocol"), \
                self.assertRaisesRegex(R.Refused, "is not the reference policy that"):
            run("c")
        z = run("d")
        z.policies.reference = {"0" * 64: policy}
        with self.assertRaisesRegex(R.Refused, "of another model"):
            R.replay(z)
        # no reference is registered for Jam or for the policies of the tests
        self.assertIsNone(R.registered_reference(solver, D.JAM))
        self.assertIsNone(R.registered_reference(R.qmdp(), D.WEDGE))

    def test_the_command_takes_the_pinned_solver_alone(self) -> None:
        with self.assertRaisesRegex(R.Refused, "the pinned solver"):
            R.main(["reference", "--out", str(self.root), "--solver", "qmdp"])
        self.assertEqual(files(self.root), {})


class TestSmallThings(Case):

    def test_a_line_is_in_its_one_form(self) -> None:
        path = self.root / "x.json"
        path.write_bytes(b'{"a":1}\n')
        self.assertEqual(R.read_line(path), {"a": 1})
        for data in (b'{"a":1}', b'{"a": 1}\n', b'{"a":1}\n\n', b'{"a":1,"a":1}\n'):
            path.write_bytes(data)
            with self.assertRaisesRegex(R.Refused, "x.json is not in canonical form"):
                R.read_line(path)

    def test_a_file_is_whole_or_not_there(self) -> None:
        """fsync of the content, then the name, then fsync of the directory."""
        path, order = self.root / "a" / "x.json", [""][:0]
        real = os.replace
        with mock.patch("os.fsync", lambda _: order.append("fsync")), \
                mock.patch("os.replace", lambda a, b: (order.append("name"), real(a, b))):
            R.write_durably(path, b"1")
        self.assertEqual(order, ["fsync", "name", "fsync"])
        with mock.patch("os.replace", side_effect=Cut), self.assertRaises(Cut):
            R.write_durably(path, b"2")
        self.assertEqual(path.read_bytes(), b"1")
        for data in (b"{", b'{"b": 1}'):
            path.write_bytes(data)
            with self.assertRaises(R.Refused):
                R.read_canonical(path)

    def test_a_worker_of_other_code_does_nothing(self) -> None:
        """A new interpreter loads the files as they are when it starts."""
        pipe = mock.Mock()
        with mock.patch.object(R.resource, "setrlimit"), mock.patch.object(R, "Team") as team:
            R._serve(pipe, mock.Mock(), mock.Mock(code="0" * 64))
        (kind, text), = [x.args[0] for x in pipe.send.call_args_list]
        self.assertEqual((kind, pipe.recv.called, team.called), ("raised", False, False))
        self.assertIn("this worker has loaded other code than the run", text)

    def test_a_held_worker_ends_with_the_main_process(self) -> None:
        """In a pause a worker waits; when nobody is left to end the pause it does not stay."""
        pipe, running, alive = mock.Mock(), mock.Mock(), [True, True, False]
        pipe.recv.side_effect = [(1,), None]
        running.wait.return_value = False
        main = mock.Mock(is_alive=lambda: alive.pop(0))

        def team(*_: Any, hold: Callable[[], None], **__: Any) -> Any:
            return mock.Mock(advance=hold)
        with mock.patch.object(R.resource, "setrlimit"), mock.patch.object(R, "Team", team), \
                mock.patch.object(R.multiprocessing, "parent_process", lambda: main):
            R._serve(pipe, running, mock.Mock(code=CODE))
        (kind, text), = [x.args[0] for x in pipe.send.call_args_list]
        self.assertEqual((kind, alive), ("raised", []))
        self.assertIn("the main process ended", text)

    def test_a_worker_has_a_limit_on_its_memory(self) -> None:
        limits: List[Any] = []
        pipe = mock.Mock()
        pipe.recv.return_value = None
        with mock.patch.object(R.resource, "setrlimit", lambda which, x: limits.append((which, x))):
            for most, due in ((resource.RLIM_INFINITY, R.WORKER_MEMORY), (2 ** 30, 2 ** 30)):
                with mock.patch.object(R.resource, "getrlimit", lambda _, most=most: (0, most)):
                    R._serve(pipe, None, mock.Mock(code=CODE))
                self.assertEqual(limits.pop(), (resource.RLIMIT_AS, (due, due)))


@unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
class TestLongerRuns(Case):
    """Every arm of 15.4 on starts of both domains to 40 episodes, a provider that fails now and
    then, and a ceiling that is reached with workers under way."""

    def test_the_same_files_with_every_number_of_workers(self) -> None:
        plans = {D.JAM: [WRONG, TWICE, "R3:Goto:arrived:-:at(agent,*)"],
                 D.WEDGE: ["R1:Goto/observation/status:at(agent,place)",
                           "R1:CooperateOpen/outcome:jammed(door)"]}
        for domain, names in plans.items():
            with self.subTest(domain):
                root = self.root / domain
                protocol = R.development(domain, names, tuple(R.ARMS), horizon=40, streams=1,
                                         episodes=(3, 6), held_out=10, open_loop_units=12)
                lost: Set[str] = set()

                def say(request: Any, n: int) -> Any:
                    digest = repair_prompt_hash(request)
                    if n % 5 == 3 and len(lost) < 5:
                        lost.add(digest)
                    if digest in lost:
                        return None
                    return repaired(request) if domain == D.JAM else drawn(request)
                live, clock, provider = R.Live(root / "live"), Clock(), Provider(say)
                said = R.collect(R.Run(root / "work", protocol, R.qmdp(), live=True), live,
                                 provider, {}, workers=2, clock=clock, sleep=clock.sleep)
                self.assertEqual(said["provider attempts"], provider.attempts)
                made = []
                for workers, team in ((0, 4), (2, 1), (1, 2)):
                    run = R.Run(root / f"replay-{workers}", protocol, R.qmdp())
                    R.replay(run, live, workers=workers, team=team)
                    made.append(files(run.raw))
                self.assertEqual(made[1], made[0])
                self.assertEqual(made[2], made[0])
                evaluated(run.raw)
                I.verify(run.raw, stream, fixture=True, policies=run.folder / "blobs")

    def test_a_ceiling_is_reached_with_workers(self) -> None:
        begun: List[R.Crew] = []
        run = R.Run(self.root / "work", small((("L", "H1"), ("L", "H1"))), R.qmdp(), live=True)
        with mock.patch.object(R.Crew, "close", autospec=True, side_effect=R.Crew.close) as close, \
                self.assertRaises(R.CeilingReached):
            R.collect(run, R.Live(self.root / "live"), Provider(repaired), {}, requests=1,
                      workers=2)
        begun.append(close.call_args.args[0])
        self.assertFalse(any(w.process.is_alive() for w in begun[0].hired))


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1", "opt-in: MAAOS_JULIA=1")
class TestJulia(Case):

    def test_the_reference_policy_regenerates(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            R.main(["reference", "--out", str(self.root)])
        self.assertEqual(files(self.root), {name: (D.PROTOCOL / name).read_bytes() for name in (
            "reference_policy.json", "reference_comparison.json")})

    def test_two_models_in_one_process(self) -> None:
        wants = {}
        for name in (WRONG, TWICE):
            document = JAM[name].document
            tables = DP.solver_input(DP.deployment_tables(document, DP.prior_values(document)))
            wants[DP.sha256(tables)] = tables
        policies = R.Policies(R.julia(), self.root)
        found = policies.of(wants)
        self.assertEqual((policies.batches, policies.solves), (1, 2))
        for digest, solved in found.items():
            assert solved.policy is not None, solved.reason
            self.assertEqual(DP.read_binding(solved.policy, DP.JULIA_BOUND).tables_sha256, digest)
        with mock.patch.object(R, "JULIA_MEMORY", 1):
            self.assertEqual(R.solve_batch(list(wants.values()), R.julia().settings.dumps()),
                             [None, None])


if __name__ == "__main__":
    unittest.main()
