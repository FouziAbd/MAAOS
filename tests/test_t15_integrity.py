"""T15 S7b: `tests.t15_integrity`, the verifier (ADR T15, subtask S7b, criterion 5).

Two runs. A synthetic one with made-up traces and records but real documents, chains and values:
large enough for every item of the gate, and changed file by file. And a small one through the
real executive on development seeds. Neither draws from the registered analysis streams."""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import gzip
import inspect
import itertools
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F
from functools import lru_cache, partial
from pathlib import Path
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
from unittest import mock

import numpy as np

from pomdp import anytime as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import session as N
from pomdp import store as S
from pomdp.belief import initial_belief, observation_likelihood, update
from pomdp.bundle import planning_digest
from pomdp.admissible import record_text
from pomdp.fit import Episode, Transition
from pomdp.repair import RepairRequest
from pomdp.compile import observation_text
from tests import t12_corpus as C
from tests import t13_eval as E
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_runs as R
from tests import t15_stats as T
from tests import test_t15_runs as runs
from tests.t13_injections import removals
from tests.t8_data import SETUPS
from tests.test_t15_changes import FRESH
from tests.test_t15_eval import literal
from tests.test_t15_screen import (coded, files_of, line, lined, snapshot, stopped, total,
                                   with_stops)
from tests.test_t15_stats import evidence_with, validation
from shared.skill_ir import Bernoulli

Json = Dict[str, Any]
RESAMPLES = 399                      # the ranks of the nine additional comparisons need 359
ENDS = (10, 20)
SETTINGS = D.settings().digest()


def stream(item: str) -> Tuple[np.random.Generator, int]:
    return T.generator("test", "integrity", item), RESAMPLES


def evaluated(folder: Path) -> Json:
    """The evaluator with a stream of the tests in the place of the registered one."""
    with mock.patch.object(T, "analysis_stream", lambda item, data: stream(item)[0]), \
            mock.patch.object(T, "B_REGISTERED", RESAMPLES):
        return V.write_evaluation(folder)


def sealed(folder: Path) -> Path:
    if not I.stored(folder, I.IMPLEMENTATION).exists():
        coded(folder)
    for kind in I.MANIFESTS:
        (folder / I.manifest_name(kind)).unlink(missing_ok=True)
    for kind in I.MANIFESTS:
        I.seal(folder, kind)
    return folder


def policy_file(tables: str, planning: str, kind: str = DP.JULIA_BOUND) -> bytes:
    """A stand-in for a policy: what the solver would write into it."""
    return DP.canonical({"of": f"{tables}/{kind}", **({} if kind != DP.JULIA_BOUND else {
        "bound": {"tables_sha256": tables, "planning_digest": planning,
                  "settings_sha256": SETTINGS}})})


POLICIES: Dict[str, bytes] = {}


def policy(tables: str, planning: str, kind: str) -> str:
    data = policy_file(tables, planning, kind)
    return POLICIES.setdefault(DP.sha256(data), data) and DP.sha256(data)


# ── the synthetic run ───────────────────────────────────────────────────────────────────────
#: The first and the third start with an incorrect edge of their own; the second is repaired by an
#: effect, the others by a narrower case.
REMOVALS = ("R1:Goto/outcome:at(B,handle_left)", "R3:ClearJam:freed:-:wedged(door)",
            "R1:Goto/outcome:agent=A")


#: The evidence of a unit is one of three lots of episodes. In the first ten of each a record asks
#: for the effect that the second start does not have.
LOTS = (4, 6, 8)
#: Evidence that gives an arm no reason to ask: every episode reaches the goal and surprises none of
#: the documents. One such unit goes on with a lot of the others after its first look.
QUIET, LATE = -1, -2


#: What a unit can hold at a look: its start; the start with its one repair ("true"); that with a
#: rule the world does not have ("wrong"). On the true model there is nothing to repair.
@lru_cache(maxsize=None)
def bench(start: str) -> H.Bench:
    true = DP.written_form(C.base_document("wedge"))
    return H.Bench(true if start == "true" else DP.written_form(
        next(r for r in removals(true)[0] if r.id == start).document))


@lru_cache(maxsize=None)
def repair(start: str) -> Tuple[P.Operation, ...]:
    """The one operation that undoes a removal; none on the true model."""
    if start == "true":
        return ()
    (step,), reason = D.direct_witness(next(x for x in D.singles() if x.id == start))
    assert not reason
    return step


def wrong(lineage: P.Lineage) -> Tuple[P.Operation, ...]:
    return (P.AddParameter("learned_1", FRESH), P.SplitCase(
        "Goto/outcome", lineage.ids("Goto/outcome")[-1], literal("jammed(door)"),
        Bernoulli("learned_1", "arrived", "refused")))


@lru_cache(maxsize=None)
def log(names: Tuple[str, ...], historical: bool = False) -> Tuple[Tuple[H.Event, ...], ...]:
    """The events of every look of a unit that held these at its start and after each look: a step
    forward is a change, a step back rolls the last change back. A name after `!` is what a look had
    decided that then failed: the unit holds what it held before it."""
    base, out = bench(names[0]), []
    events: Tuple[H.Event, ...] = ()
    was = names[0]

    def level(name: str) -> int:
        return 2 if name == "wrong" else int(name == "true" != names[0])
    for look, now in enumerate(names[1:]):
        failed, now = now.startswith("!"), now.lstrip("!")
        mine: List[H.Event] = []
        n, head = len(events), base.project(events)
        if level(now) > level(was):
            step = repair(names[0]) if level(was) == 0 else ()
            if level(now) == 2:
                step = (*step, *wrong(head.lineage))
            category = ("historical" if historical else
                        "F2" if any(isinstance(op, P.AddEffect) for op in step) else "T")
            mine.append(H.Event(n, H.CHANGE, look, ENDS[look], **H.stated(
                head, category, step, P.apply(head.lineage, step)),
                details='{"entries":[{"source":"sweep"}]}'))
            if historical:
                mine.append(H.Event(n + 1, H.STATUS, look, ENDS[look], refers=n,
                                    status=H.PERMANENT))
        elif level(now) < level(was):
            last = max((e for e in events if e.kind == H.CHANGE), key=lambda e: e.number)
            mine.append(H.Event(n, H.STATUS, look, ENDS[look], refers=last.number,
                                status=H.ROLLED_BACK, details=json.dumps(
                                    {"rule": "R2" if last.category == "T" else "R1"})))
        if not failed:
            events, was = events + tuple(mine), now
        out.append(tuple(mine))
    return tuple(out)


@lru_cache(maxsize=None)
def held(names: Tuple[str, ...], look: int, historical: bool = False) -> H.Projection:
    """What a unit holds after this many looks."""
    return bench(names[0]).project(tuple(
        e for name, x in zip(names[1:look + 1], log(names, historical)) for e in x
        if not name.startswith("!")))


def document(name: str) -> Json:
    """The document of a start, or the true model with the wrong rule."""
    return held(("true", "wrong"), 1).document() if name == "wrong" else bench(
        name).origin.document()


@lru_cache(maxsize=None)
def episodes(seed: int, count: int) -> Tuple[Episode, ...]:
    """Episodes drawn from the true document at a half for every parameter."""
    if seed == LATE:
        return (episodes(QUIET, ENDS[0]) + episodes(LOTS[1], ENDS[-1])[ENDS[0]:])[:count]
    if seed == QUIET:
        return quiet()[:count]
    model = I.Model(document("true"), {n: F(1, 2) for n in I.Model(document("true")).priors})
    rng, out = random.Random(seed), []
    channels = [c.name for c in model.m.channels]
    for _ in range(count):
        state = initial = rng.choice([s for s, _ in model.g.initial_support()])
        steps = []
        for _ in range(5):
            if model.g.is_goal(state):
                break
            action = rng.choice([a for a in model.g.actions if model.m.applicable(state, a)])
            options = sorted(model.m.step(state, action).items(), key=lambda option: (
                sorted(option[0][0]), sorted(option[0][1][0]), option[0][1][1]))
            (post, (visible, symbols)), _ = rng.choice(options)
            steps.append(Transition(state, action.name, post,
                                    observation_text(visible, symbols, channels)))
            state = post
        out.append(Episode(initial, tuple(steps)))
    return tuple(out)


@lru_cache(maxsize=None)
def tables_of(text: str) -> Any:
    return DP.deployment_tables(json.loads(text), DP.prior_values(json.loads(text)))


@lru_cache(maxsize=None)
def surprised(text: str, episode: Episode) -> bool:
    """Whether the belief of the runtime refutes the model in an episode."""
    tables = tables_of(text)
    belief = initial_belief(tables)
    for t in episode.transitions:
        action = tables.actions.index(t.action)
        if t.observation not in tables.observations:
            return True
        seen = tables.observations.index(t.observation)
        if not observation_likelihood(tables, belief, action, seen):
            return True
        belief = update(tables, belief, action, seen)
    return False


def quiet() -> Tuple[Episode, ...]:
    """Episodes of random calls that reach the goal and surprise no document of the tests. In the
    first ten a record asks for the effect that the second start does not have."""
    model = I.Model(document("true"))
    rng, out, channels = random.Random(1), [], [c.name for c in model.m.channels]
    texts = [json.dumps(document(n), sort_keys=True) for n in ("true", "wrong", *REMOVALS)]
    while len(out) < ENDS[-1]:
        state = initial = rng.choice([s for s, _ in model.g.initial_support()])
        steps = []
        while not model.g.is_goal(state) and len(steps) < 30:
            action = rng.choice([a for a in model.g.actions if model.m.applicable(state, a)])
            post, (visible, symbols) = rng.choice(sorted(
                model.m.step(state, action), key=lambda x: (
                    sorted(x[0]), sorted(x[1][0]), x[1][1])))
            steps.append(Transition(state, action.name, post,
                                    observation_text(visible, symbols, channels)))
            state = post
        episode = Episode(initial, tuple(steps))
        asks = any(t.action.startswith("ClearJam") and ("wedged", ("door",)) in t.pre
                   and ("wedged", ("door",)) not in t.post for t in steps)
        if model.g.is_goal(state) and (out or asks) and not any(
                surprised(text, episode) for text in texts):
            out.append(episode)
    return tuple(out)


@lru_cache(maxsize=None)
def sequences(seed: int, count: int) -> Tuple[Tuple[E.Record, ...], ...]:
    return tuple(V.sequences_of(document("true"), episodes(seed, count)))


@lru_cache(maxsize=None)
def contradicted(text: str, seed: int, count: int) -> bool:
    model = E.RecordModel(json.loads(text))
    return any(model(r) is None for r in counted(seed, count))


def status_of(text: str, seed: int, count: int) -> str:
    return "refuted-unresolved" if contradicted(text, seed, count) else "consistent"


@lru_cache(maxsize=None)
def counted(seed: int, count: int) -> "collections.Counter[E.Record]":
    return V.records_of(document("true"), episodes(seed, count))


@lru_cache(maxsize=None)
def values(text: str, seed: Optional[int], count: int = 0) -> DP.Values:
    return (DP.prior_values(json.loads(text)) if seed is None
            else DP.fitted_values(json.loads(text), episodes(seed, count)))


@lru_cache(maxsize=None)
def true_values() -> DP.Values:
    return DP.true_values(D.true_bytes())


def body(event: H.Event, **more: Any) -> Json:
    """An event as a transaction holds it."""
    return {**event.to_json(), **more}


#: A change of a test and one of the historical rule, on the true model at the look at 10.
TESTED = body(log(("true", "wrong"))[0][0])
HISTORICAL = body(log(("true", "wrong"), True)[0][0])


@lru_cache(maxsize=None)
def compiled(text: str, found: DP.Values) -> Tuple[str, str]:
    tables = DP.deployment_tables(json.loads(text), found)
    return DP.sha256(DP.solver_input(tables)), planning_digest(tables)


def chain(names: Sequence[str], seed: int, kind: Callable[[int], str] = lambda i: DP.JULIA_BOUND,
          arm: str = "S1") -> List[DP.Transaction]:
    """The committed transactions of a unit that held these: the first before any episode, one
    more at each look that did not fail, with the events of its look."""
    out: List[DP.Transaction] = []
    root, receipt, parent = DP.EMPTY_ROOT, None, None
    events = log(tuple(names), arm.startswith("S0"))
    for i in range(len(names)):
        if names[i].startswith("!"):
            continue
        now_held = held(tuple(names), i, arm.startswith("S0"))
        bodies = [body(e) for e in events[i - 1]] if i else []
        if i:
            bodies.append({"kind": "look", "end": ENDS[i - 1], "number": i - 1})
        data = tuple(DP.canonical(b) for b in bodies)
        now = DP.extend_root(root, data)
        text = now_held.text
        found = (values(text, seed, ENDS[i - 1]) if i
                 else true_values() if arm == "T" else values(text, None))
        lineage = DP.canonical(now_held.to_json())
        tables, planning = compiled(text, found)
        d = DP.Deployment(
            document=DP.canonical(json.loads(text)).decode(), log_root=now,
            lineage=lineage.decode(), lineage_digest=DP.sha256(lineage), problem_digest="2" * 64,
            values=found, planning_digest=planning, tables_sha256=tables, settings_digest=SETTINGS,
            policy_sha256=policy(tables, planning, kind(i)), policy_kind=kind(i),
            version=f"t15.r{len(out) + 1}", parent=parent, restores=None,
            status=status_of(text, seed, ENDS[i - 1]) if i else "consistent")
        r = DP.Receipt(len(out) + 1, receipt, root, now, tuple(DP.sha256(b) for b in data),
                       d.digest())
        t = DP.Transaction(DP.sha256(r.dumps()), r, d, data)
        out.append(t)
        root, receipt, parent = now, DP.sha256(r.dumps()), t.deployment_digest
    return out


def taken(of: Sequence[Sequence[E.Record]]) -> L.Tally:
    """What the harness would say of made-up episodes with these records, which no fault ended: a
    primitive step for every one of the executive and for every change of the state one more."""
    rules, out = V.Rules.of(document("true"), 50), L.Tally()
    for records in of:
        steps = [r for r in records if r[0] == "step"]
        end = "g" if steps and rules.is_goal(steps[-1][3]) else "n"
        primitive = sum(1 + (r[1] != r[3]) for r in steps)
        out.episodes, out.most = out.episodes + 1, max(out.most, primitive)
        out.lines.append(f"{end}{len(steps)}.{len(steps)}.{primitive}")
        out.digests.append(sum(map(V.record_number, records)))
    return out


def struck(said: Json, *faults: Tuple[int, str], first: int = 0) -> Json:
    """The same episodes, of which these were ended by a fault after their last whole attempt."""
    words, stops = said["lines"].split(" "), []
    for e, kind in faults:
        inside = 0 <= e - first < len(words)
        word = words[e - first] if inside else "n0.0.0"
        if inside:
            words[e - first] = "f" + word[1:]
        stops.append({"episode": e, "end": "faulted", "reason": "made up", "primitive": int(
            word.rpartition(".")[2]), "limit": False, "hidden": kind == "B", "began": True,
            "class": kind})
    return lined(words, *stops)


def ended(row: Json, *faults: Tuple[int, str]) -> None:
    """The learning episodes of a unit and an arm, of which these were ended by a fault."""
    row.update(faults=[list(x) for x in faults], tally=struck(row["tally"], *faults),
               fault_affected=any(c == "B" for _, c in faults))


def attempts(e: Json, *changed: Tuple[int, str]) -> None:
    """Other attempts of these episodes of an evaluation, and the lines that go with them."""
    words = e["tally"]["lines"].split(" ")
    for i, text in changed:
        e["traces"][i], words[i] = text, line(text)
    e["tally"] = lined(words, *e["tally"]["stops"])


def asked(unit: int, arm: str, end: int, round_: int = 0, kind: str = "request",
          answered: bool = True, reused: bool = False, attempts: Optional[int] = None,
          usable: bool = True, first: Optional[int] = None) -> Json:
    """A logical request. Two arms that ask the same of a unit get one answer. `first`: the look at
    which another arm has the same request."""
    text = DP.sha256(f"{unit}/{first or end}/{round_}/{kind}".encode())
    return {"end": end, "round": round_, "kind": kind, "request": text,
            "answer": DP.sha256(f"answer/{text}".encode()) if answered else None,
            "usable": answered and usable, "reused": reused,
            "attempts": attempts if attempts is not None else 0 if reused else 1 if answered else 6}


def lot_of(unit: int, arm: str, arms: Sequence[str], null: int) -> int:
    """The evidence of a unit under an arm."""
    if arm in I.LIVE and unit % 2 and unit > null:
        return QUIET
    return LATE if unit == 1 and arm == "H1" and "L" in arms else LOTS[unit % 3]


@lru_cache(maxsize=None)
def triggers(names: Tuple[str, ...], lot: int) -> Tuple[int, ...]:
    """The episodes that give a look its trigger, by the belief of the runtime."""
    out, true = [], I.Model(document("true"))
    for e, episode in enumerate(episodes(lot, ENDS[-1])):
        text = held(names, sum(end <= e for end in ENDS)).text
        reached = true.g.is_goal(
            episode.transitions[-1].post if episode.transitions else episode.initial)
        if N.kind_of(e) == S.GREEDY and not reached or surprised(text, episode):
            out.append(e)
    return tuple(out)


def decided(names: Tuple[str, ...], look: int, historical: bool = False) -> List[H.Projection]:
    """The heads of a look: before its events and after each of them, whether it failed or not."""
    before = tuple(e for name, x in zip(names[1:look + 1], log(names, historical)) for e in x
                   if not name.startswith("!"))
    mine = log(names, historical)[look]
    return [bench(names[0]).project(before + mine[:n]) for n in range(len(mine) + 1)]


@lru_cache(maxsize=None)
def dues(names: Tuple[str, ...], lot: int, arm: str) -> List[int]:
    """The looks at which an arm asks: one episode since the look before gives the trigger, and for H1
    the head is consistent."""
    if len(names) == 1:
        return []
    found, last, out = triggers(names, lot), 0, []
    for i, end in enumerate(ENDS):
        text = decided(names, i)[-1].text
        if any(last <= e < end for e in found) and (
                arm != "H1" or status_of(text, lot, end) == "consistent"):
            out.append(end)
        last = end
    return out


def requests_of(unit: int, due: Dict[str, List[int]], unanswered: Sequence[int]
                ) -> Dict[str, List[Json]]:
    """The requests of the arms of a unit at the looks where they ask: a first round of two, the first
    answer of an even unit cut, and then rounds of one. The last request has no answer on the units
    `unanswered`; the fourth of them finds no pause any more. The arms of a unit make the same
    requests, and which of them sends goes round. On unit 1, with L and H0, H1 asks at 20 what they
    have at 10, and it is H1 that sent it."""
    mine, out = list(due), {}
    if unit == 1 and len(mine) > 1:
        return {arm: [asked(1, arm, 20, first=10)] if arm == "H1" else [
            asked(1, arm, 10, reused=True), asked(1, arm, 20, 1, reused=arm != mine[0])]
            for arm in mine}
    for arm in mine:
        rows = [asked(unit, arm, end, k, kind, usable=unit % 2 == 1 or (k, kind) != (0, "request"))
                for k, end in enumerate(due[arm])
                for kind in (("request", "revise") if k == 0 else ("request",))]
        if rows and unit in unanswered:
            gone = rows[-1]
            rows[-1] = asked(unit, arm, gone["end"], gone["round"], gone["kind"], answered=False,
                             attempts=I.CYCLE if unit in unanswered[I.SECOND_CYCLES:] else None)
        out[arm] = rows
    sent = set()
    for arm in [*mine[unit % len(mine):], *mine[:unit % len(mine)]] if mine else []:
        for r in out[arm]:
            if r["request"] in sent:
                r.update(reused=True, attempts=0)
            sent.add(r["request"])
    return out


# ── the live pass of a synthetic run ────────────────────────────────────────────────────────
@dataclasses.dataclass(frozen=True)
class MadeUp(R.Question):
    """A request of a synthetic run: a digest without a text."""
    made: Json = dataclasses.field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return str(self.made["request"])

    def row(self) -> Json:
        return {**{k: self.made[k] for k in ("unit", "arm", "end", "round", "kind", "request")},
                "sample": self.unit}


def live_of(folder: Path) -> Path:
    return folder.parent / f"{folder.name}-live"


def live_pass(folder: Path, changed: Optional[Json] = None) -> Path:
    """The live pass that made the requests of a synthetic run on final data, by the ledger, the
    account and the sender of the runner with a provider that has the answers, and the approval of
    its budget beside the run."""
    rows = V.read_json(folder, "requests.jsonl", True)
    benchmark = DP.sha256(beside(folder, "benchmark").read_bytes())
    budget = {**{k: v for k, v in runs.AUTHORIZED.items() if k not in ("set", "benchmark")},
              "protocol": DP.sha256((folder / "protocol.json").read_bytes()),
              "folder": D.LIVE["folder"], "US dollars at most": "9000", **(changed or {})}
    place, clock = live_of(folder), runs.Clock()
    shutil.rmtree(place, ignore_errors=True)
    said: List[Json] = []

    def say(request: Any, n: int) -> Optional[str]:
        return f"answer/{said[-1]['request']}" if said[-1]["answer"] else None
    provider = runs.Provider(say)
    real = provider._answer

    def answer(request: Any, sample: int) -> str:
        text = real(request, sample)
        if not said[-1]["usable"]:
            provider.records[-1].finish_reason, provider.records[-1].cut = "length", True
        return text
    setattr(provider, "_answer", answer)
    with tempfile.TemporaryDirectory() as account, mock.patch("os.fsync", lambda _: None):
        ledger, answers = R.Live(place).open(
            budget["protocol"], R.running_code(), R.asked_with({"dspy": "0"}),
            budget["logical requests"],
            R.Account(Path(account), {**budget, "set": "final", "benchmark": benchmark}))
        x = R.Sender(provider, ledger, answers, clock=clock, sleep=clock.sleep)
        order = {r["request"]: i for i, r in reversed(list(enumerate(rows)))}
        for r in sorted(rows, key=lambda r: (r["unit"], order[r["request"]], r["reused"])):
            said.append(r)
            x.ask(MadeUp(r["unit"], r["arm"], r["end"], r["round"],
                         RepairRequest(*"inmaefh"), r))
        ledger.write("ended", answers=answers.digests())
    write_approval(folder, final=benchmark)
    return place


def failure(names: Tuple[str, ...], look: int, lot: int, historical: bool) -> Json:
    """The journal's record of a look that failed at the solver."""
    mine, heads = log(names, historical)[look], decided(names, look, historical)
    return {"kind": "failed", "look": look, "end": ENDS[look], "stage": "solve",
            "reason": "solve: none", "status": status_of(heads[-1].text, lot, ENDS[look]),
            "changes": sum(e.kind == H.CHANGE for e in mine), "decided": {
                "head": heads[0].sha256, "events": [e.to_json() for e in mine],
                "documents": [h.sha256 for h in heads[1:]]}}


def add_unit(writer: V.RawWriter, unit: int, arm: str, names: Sequence[str], quality: float,
             requests: Sequence[Json] = (), lot: Optional[int] = None,
             kind: Callable[[int], str] = lambda i: DP.JULIA_BOUND) -> None:
    """Traces that reach the goal with a probability `quality`, sooner or later."""
    rng = random.Random(f"{unit}/{arm}")
    lot, names = LOTS[unit % 3] if lot is None else lot, tuple(names)
    transactions = chain(names, lot if arm != "T" else 0, kind, arm)      # one reference for all
    looks = len(names) > 1
    failed = [failure(names, i, lot, arm.startswith("S0")) for i, name in enumerate(names[1:])
              if name.startswith("!")]

    def reported(t: DP.Transaction) -> Tuple[int, str, str]:
        return t.receipt.sequence, t.deployment.tables_sha256, t.deployment.policy_sha256

    def force(end: int) -> DP.Transaction:
        """The deployment in force once the look at `end` is over."""
        done = [t for t in transactions[1:] if json.loads(t.bodies[-1])["end"] <= end]
        return (transactions[:1] + done)[-1]

    def trace() -> str:
        return (rng.choice(("ddb", "dDddb", "dda")) + "c" + ("c*" if rng.random() < quality
                                                              else "eA"))
    evaluations = []
    for k, end in enumerate(ENDS):
        sequence, tables, policy = reported(force(end))
        # Two arms with one document, tables and policy have the same episodes on the same seeds.
        traces = vars(writer).setdefault("played", {}).setdefault(
            (unit, end, force(end).deployment.document, tables, policy),
            [trace() for _ in range(2 + 2 * (end == ENDS[-1]))])
        evaluations.append({"end": end, "sequence": sequence, "tables": tables, "policy": policy,
                            "first": 1_000 if end == ENDS[-1] else 100 * k, "traces": list(traces)})
        evaluations[-1]["tally"] = lined(list(map(line, evaluations[-1]["traces"])))
    writer.unit(unit, arm, transactions=transactions, failed=failed, evaluations=evaluations,
                deviations=None if arm not in I.LIVE else triggers(names, lot) if looks else [],
                episodes=[reported(force(e)) for e in range(ENDS[-1])] if looks else [],
                learned=sequences(lot, ENDS[-1]) if looks else [], requests=requests,
                policies=POLICIES.__getitem__, tally=taken(
                    sequences(lot, ENDS[-1]) if looks else ()))


ARMS = ("START", "P", "S0", "S1", "S1h", "H1")
#: The arms of the open loop of the run, by set.
LOOP_ARMS = {"validation": ("S1", "S0"), "synthetic": ("S1", "S0")}
#: What the row of a unit holds beside the reason when its model is refused.
NOTHING = {"start": None, "seed": None, "values": None, "episodes": 0, "heads": [], "changes": []}
#: The generated model whose check the generator of the tests refuses.
REFUSED = "G601"


def generator(set_: str, name: str, stream: int, ends: Sequence[int]) -> I.Drawn:
    """In the place of the registered generator and sampler, whose units no test makes: the true
    model for every name but one, and evidence that is a name alone."""
    if name == REFUSED:
        return I.Drawn("a rule that it breaks")
    return I.Drawn(None, DP.sha256(DP.canonical(document("true"))), "5" * 64, 10 * int(name[1:])
                   + stream, {end: evidence_of(name, stream, end) for end in ends})


def evidence_of(name: str, stream: int, end: int) -> str:
    return DP.sha256(f"{name}/{stream}/{end}".encode())


def used() -> Json:
    """What the manifest says a run is computed with."""
    return {"budget": 50, "true values": {v.name: str(v.value) for v in true_values().parameters},
            "solver settings": D.settings().canonical(), "settings sha256": SETTINGS}


def design_of(protocol: Json) -> Json:
    """Made-up evidence that gives the design which a synthetic run states, with every secondary
    endpoint calibrated but those that it names."""
    x, designs = protocol["selection"], V.designs(protocol)
    return dict(evidence_with(
        x["starts"], ((x["units"], (), 400),) if x["confirmatory"] else (), lambda units: designs,
        [(item, T.SECONDARY_NULLS[item][0], T.ENDPOINTS[item].tails[0])
         for item in protocol["uncalibrated"]]))


def evidenced(b: Json, tried: Any, over: Any = ()) -> Json:
    """The screened manifest with made-up evidence at the units that it states itself."""
    after = b["after the screen"]
    units = after["streams of a planning-relevant start"]
    with mock.patch.object(I, "selected", lambda evidence, starts: (units, True)), \
            mock.patch.object(I, "exploratory", lambda *given: {}):
        due = I.expected(b, "final")
    after["calibration"] = dict(evidence_with(due["selection"]["starts"], tried,
                                              lambda units: V.designs(due), over))
    return b


def benchmark_of(protocol: Json) -> Json:
    """A manifest in the form of `tests.t15_data.manifest`, with the parts the verifier reads, that
    asks for this protocol. Before the screen the strata B and O are one. The arms that A.16, 4 adds
    are in the part of its own that a final run has, and not in the rows of the units."""
    starts, units = protocol["starts"], [
        {**u, "arms": [a for a in u["arms"] if a not in D.FACTORS]} for u in protocol["units"]]
    before = {s: "R2" if x["stratum"] in ("B", "O") else x["stratum"] for s, x in starts.items()}
    group = {"n": "null", "e": "single", "b": "single", "o": "single", "r": "regression"}
    streams, own = min(10, protocol["open_loop"]), protocol["set"] == "validation"
    models = [f"G{600 + i}" for i in (0, max(protocol["open_loop"] // 10, 1) - 1)]

    def ranges(uses: Any, places: int) -> Json:
        return {use: [[first + step * p + a, first + step * p + b] for p in range(places)
                      for a, b in runs] for use, (first, step, runs) in uses.items()}
    return {
        "format": I.BENCHMARK_FORMAT, **({D.ADDED: D.added()} if protocol["set"] == "final" else {}),
        "populations": {"true document": protocol["true"], "starts": [
            {"id": s, "group": group[s[0]], "document": x["document"]} for s, x in starts.items()]},
        "strata before the screen": before,
        "screen": {"streams": 2},
        "after the screen": {
            "strata": {s: x["stratum"] for s, x in starts.items() if before[s] == "R2"},
            "gaps": {s: ["1/10", "0"] if x["relevant"] else ["1/10", "-1/100"]
                     for s, x in starts.items()},
            "planning-relevant": [s for s, x in starts.items() if x["relevant"]],
            "calibration": None if own else design_of(protocol),
            "streams of a planning-relevant start": protocol["selection"]["units"]},
        "units": {name: {"rows": units, "stream options of a planning-relevant start": [2, 30, 40],
                         "arms of an added unit": list(ARMS[:4])}
                  for name in ("validation", "final")},
        "seeds": {"ranges": {name: ranges(uses, len(units) if name == protocol["set"] else 3)
                             for name, uses in I.LAYOUT.items()},
                  "evaluation indices by look": {"10": [0, 1], "20": [1_000, 1_003]},
                  "generated models": {"final": {m: {"values": i, "streams": [10 + i, 20 + i]}
                                                 for i, m in enumerate(models)}}},
        "refitting": {"scheduled looks": list(ENDS)}, "live": dict(D.LIVE),
        "reference policy": {"sha256": DP.sha256(policy_file(*compiled(
            held(("true",), 0).text, true_values())))},
        "what a run is computed with": used(),
        "held-out": {"episodes": 30, "sets": ["final"]},
        "final B": {"models": models, "sampler streams of a model": streams,
                    "arms": ["another"] if own else protocol["open_loop_arms"],
                    **{name: {"sha256": x} for name, x in I.sources().items()},
                    "validation": {"models": models, "sampler streams of a model": streams,
                                   "arms": protocol["open_loop_arms"] if own else ["another"]}}}


def beside(folder: Path, what: str) -> Path:
    return folder.parent / f"{folder.name}-{what}.json"


def write_approval(folder: Path, **digests: str) -> Path:
    """The approval of these manifests; with one for final data, of the budget too that the live
    pass of the run has in its header."""
    path, header = beside(folder, "approved"), live_of(folder) / "header.json"
    live = {}
    if header.is_file() and "final" in digests:
        entry = json.loads(header.read_bytes())["authorization"]
        live = {"live": {"final": {k: v for k, v in entry.items() if k not in ("set", "benchmark")}}}
    path.write_bytes(DP.canonical({"format": I.APPROVED_FORMAT, **digests, **live}) + b"\n")
    return path


def policy_files(folder: Path) -> Path:
    """The policy files that a run names, beside it."""
    place = folder.parent / f"{folder.name}-policies"
    place.mkdir(exist_ok=True)
    for r in V.read_json(folder, "policies.jsonl", True):
        (place / r["policy"]).write_bytes(POLICIES[r["policy"]])
    return place


def synthetic(folder: Path, *, null: int, injected: int, streams: int, open_loop: int,
              confirmatory: bool = False, set_: str = "synthetic", idle: Sequence[str] = (),
              kind: Callable[[int, str, int], str] = lambda unit, arm, i: DP.JULIA_BOUND,
              holds: Mapping[Tuple[int, str], Sequence[str]] = {},
              undeployable: Sequence[int] = (),
              uncalibrated: Sequence[str] = (), unanswered: Optional[Sequence[int]] = None,
              every: bool = False) -> Path:
    """`null` units of null starts, and `injected` starts of each kind with `streams` units. The
    arms of `idle` never learn on the null units; `kind` is the policy kind of a deployment. `holds`
    says what a unit holds under an arm (`log`), and on the units `undeployable` each look of S1
    failed. The endpoints `uncalibrated` did not meet the standard. The
    last request of H1 has no answer on the units `unanswered`. With `every`, the null units have L,
    H0 and T too. A run on registered data has its benchmark and the approval of it beside it, and one
    on final data its live pass."""
    unanswered = (4, 5, null) if unanswered is None else unanswered
    starts = {"n0": ("null", "true"), **{f"e{i:02d}": ("E", REMOVALS[i % 3])
                                         for i in range(injected)},
              "b0": ("B", REMOVALS[1]), "b1": ("B", REMOVALS[2]), "o0": ("O", REMOVALS[2]),
              "r0": ("E", REMOVALS[0])}
    units: List[Json] = [{"unit": u, "start": "n0", "stream": u,
                          "arms": ["P", "S1", *(("L", "H0") if every else ()), "H1",
                                   *(("T",) if every else ())]}
                         for u in range(null)]
    for s in sorted(starts):
        if s != "n0":
            for k in range(streams):
                units.append({"unit": len(units), "start": s, "stream": k,
                              "arms": list(ARMS) if k < 4 else list(ARMS[:4])})
    if set_ == "validation":                    # no arm asks on validation data
        units = [{**u, "arms": [a for a in u["arms"] if a not in I.LIVE]} for u in units]
    if set_ == "final":                         # what A.16, 4 adds, after the registered arms
        units = [{**u, "arms": [*u["arms"], *(D.FACTORS if "S0" in u["arms"] else ())]} for u in units]
    protocol = {
        "format": V.RAW_FORMAT, "sources": I.sources(), "set": set_, "budget": 50,
        "true": DP.sha256(DP.canonical(document("true"))),
        "looks": list(ENDS), "evaluation": {"10": 2, "20": 4},
        "held_out": 0 if set_ == "validation" else 30,
        "starts": {s: {"stratum": "R2" if set_ == "validation" and stratum in "BO" else stratum,
                       "gated": s[0] in "ebo", "null": s == "n0",
                       "relevant": set_ != "validation" and (s[0] in "eb" or s == "r0"),
                       "document": DP.sha256(DP.canonical(document(name)))}
                   for s, (stratum, name) in starts.items()},
        "units": units, "open_loop": open_loop, "settings": SETTINGS, "uncalibrated": {},
        "open_loop_arms": list(LOOP_ARMS.get(set_, ("S1",))),
        "selection": {"starts": 0, "units": 0, "confirmatory": False} if set_ == "validation" else {
            "starts": injected, "units": streams, "confirmatory": confirmatory}}
    protocol["uncalibrated"] = {item: "the calibration does not meet the standard ("
                                f"{T.SECONDARY_NULLS[item][0]} {T.ENDPOINTS[item].tails[0]}: 344 of "
                                f"10000)" for item in uncalibrated}
    small: Dict[str, List[str]] = {}                        # too small a design for its endpoint
    for cell in () if set_ == "validation" else T.secondary_cells(V.designs(protocol)):
        if T.every_time(cell) is not None:
            small.setdefault(cell.item, []).append(cell.null)
    protocol["uncalibrated"].update(
        {item: f"no evaluable replication under {', '.join(nulls)}" for item, nulls in small.items()})
    folder.mkdir(parents=True, exist_ok=True)
    data = DP.canonical(benchmark_of(protocol)) + b"\n"
    protocol["benchmark"] = DP.sha256(data) if set_ in I.REGISTERED else None
    if set_ in I.REGISTERED:
        beside(folder, "benchmark").write_bytes(data)
        write_approval(folder, **{set_: DP.sha256(data)})
    writer = V.RawWriter(protocol, [document(n) for n in ("true", *REMOVALS)])
    for u in units:
        unit, name = u["unit"], starts[u["start"]][1]
        rng, plan = random.Random(unit), {}
        for arm in u["arms"]:
            names = [name] * 3
            if arm in ("S1", "S1h", "H1") and name != "true":
                names = [name, name, "true"] if rng.random() < 0.8 else [
                    name, "true", "true" if name == REMOVALS[1] else name]
            elif arm.startswith("S0") and name != "true":
                names = [name, rng.choice((name, "wrong", "wrong")), "wrong"]
                names[2] = rng.choice(("true", "wrong", name)) if names[1] == name else "wrong"
            elif unit in (3, 4) and arm in ("S1", "H1"):
                names = [name, "wrong", name]
            quality = {"START": 0.2, "P": 0.4, "S0": 0.6, "S0-100": 0.6, "S0-10000": 0.3}.get(arm, 0.95)
            if arm in I.STATIC or name == "true" and arm in idle:
                names = names[:1]
            if unit == null + 1 and arm == "P":
                names = [*names[:2], "!" + names[1]]
            if arm == "S1" and unit in undeployable:
                names = [names[0], *["!" + names[0]] * len(ENDS)]
            names = list(holds.get((unit, arm), names))
            plan[arm] = names, quality, lot_of(unit, arm, u["arms"], null)
        requests = requests_of(unit, {a: dues(tuple(names), lot, a) for a, (names, _, lot)
                                      in plan.items() if a in I.LIVE}, unanswered)
        for arm, (names, quality, lot) in plan.items():
            add_unit(writer, unit, arm, names, quality, kind=partial(kind, unit, arm), lot=lot,
                     requests=requests.get(arm, ()))
        if protocol["held_out"]:
            held_out = taken(sequences(100 + unit % 5, 30))
            writer.held_out(unit, counted(100 + unit % 5, 30), held_out.to_json(), held_out.total())
    start, moved = writer.text(document("true")), held(("true", "wrong"), 1).sha256
    for u in range(open_loop):
        model = f"G{600 + u // 10}"
        for arm in protocol["open_loop_arms"]:
            every = 40 if arm == "S1" else 4
            events = log(("true", "true", "wrong"), arm != "S1")[1] if u % every == 7 % every else ()
            made = generator(set_, model, u % 10, ENDS)
            row = {"refused": made.refused, "start": None, "seed": None, "values": None,
                   "episodes": 0, "heads": [], "changes": []}
            writer.open_loop(model, u % 10, arm, row if made.refused else {
                **row, "start": document("true"), "seed": made.seed, "values": made.values,
                "episodes": ENDS[-1], "changes": [body(e) for e in events], "heads": [
                    [end, moved if events and end == 20 else start, made.evidence[end]]
                    for end in ENDS]})
    writer.write(folder)
    if set_ == "final":
        live_pass(folder)
    return folder


def stated_triggers() -> Any:
    """What a row says of its triggers taken as it is, for the checks behind it."""
    return mock.patch.object(I.Verifier, "triggers", lambda self, row: sorted(row["deviations"]))


def verify(folder: Path, handoff: Any = None, **given: Any) -> Json:
    """A run on registered data as it is verified in production; another one as a fixture. `handoff`
    stands for the check of the files behind the manifest of a final run, which no run here has:
    `tests.test_t15_screen` has them."""
    if beside(folder, "benchmark").exists():
        given = {"benchmark": beside(folder, "benchmark"), "approved": beside(folder, "approved"),
                 "policies": policy_files(folder), "live": live_of(folder), **given}
    else:
        given = {"fixture": True, **given}
    with mock.patch.object(I, "check_handoff", handoff or (lambda *files: None)):
        return I.verify(folder, stream, **{"generator": generator, "committed": lambda path: None,
                                           **given})


def spoiled(document: Json) -> Iterator[Tuple[Any, Json]]:
    """The document with one entry of it replaced, for every entry and some wrong values."""
    def paths(x: Any, path: Tuple[Any, ...] = ()) -> Iterator[Tuple[Any, ...]]:
        for k in x if isinstance(x, dict) else range(len(x)) if isinstance(x, list) else ():
            yield (*path, k)
            yield from paths(x[k], (*path, k))
    for path in list(paths(document)):
        for new in ("bad name!", -1, [], None):
            out = json.loads(json.dumps(document))
            at = out
            for k in path[:-1]:
                at = at[k]
            at[path[-1]] = new
            yield (path, new), out


def broken(module: Any, name: str, error: Exception) -> Any:
    """A function of a module that raises this instead."""
    return mock.patch.object(module, name, side_effect=error)


def refusals(case: unittest.TestCase, check: Callable[[Json], Optional[str]]) -> None:
    """What a check of a generated model has to do (A.8, 2), for the two that there are."""
    from pomdp import generation
    from shared import skill_ir
    whole = C.generated_document(3, beyond=True)
    case.assertIsNone(check(whole))

    def put(value: Any, *path: Any) -> Json:
        out = json.loads(json.dumps(whole))
        at = out
        for k in path[:-1]:
            at = at[k]
        at[path[-1]] = value
        return dict(out)
    # a rule that the lists name, and refusals that the typed representation alone makes
    prior = put({"beta": ["3", "4"]}, "domain", "parameters", 0, "prior")
    case.assertRegex(check(prior) or "", r"\(G2\)")
    for document, text in (
            (put("bad name!", "domain", "skills", 1, "outcome_label"), "invalid Swap outcome name"),
            (put("another", "problem", "domain"), "problem t12-g3-task is for another")):
        case.assertEqual(generation.rule_problems(document)
                         + generation.generation_problems(document), [])
        case.assertRegex(check(document) or "", f"^ValueError: {text}")
    # a broken rule is one also when its text looks like that of a caught exception
    named = put("malformed document", "domain", "skills", 1, "name")
    named["domain"]["skills"][1]["observation_cases"] = "x"
    said = check(named) or ""
    case.assertTrue(said.startswith("malformed document: observation_cases"), said)
    case.assertEqual(said, "; ".join(generation.rule_problems(named)
                                     + generation.generation_problems(named)))
    # everything else stops the check, whatever it is and wherever it is raised: in the rule lists,
    # whose public forms would give it back as a problem, in the loader and in what the loader calls
    class Odd(ValueError):
        """A ValueError with a class of its own."""
    places = [(generation, "_frac"), (generation, "_named"),
              (generation, "stamped"), (generation, "check_dbn"),
              (skill_ir.DomainIR, "from_canonical"), (skill_ir.ProblemIR, "from_canonical"),
              (skill_ir.ProblemIR, "validate")]
    for place, name in places:
        for error in (RuntimeError("x"), MemoryError(), RecursionError(), OSError(), Odd("x"),
                      AttributeError("x"), KeyError("x"), ValueError("of the test")):
            if name == "_frac" and isinstance(error, (KeyError, ValueError)):
                continue                                # what a rule of the list reads as its answer
            with case.subTest(name, error=repr(error)), broken(place, name, error):
                with case.assertRaises((type(error), RuntimeError)) as caught:
                    check(whole)
                case.assertNotIsInstance(caught.exception, D.ModelRefused)
                case.assertIs(caught.exception.__cause__ or caught.exception, error)
    # a plain ValueError inside the representation is a refusal when a `raise` of its own made it,
    # and nothing else went wrong before; its text is the same in all four
    for body, refused in (
            ("raise ValueError('too few values')", True),
            ("[int(x) for x in 'x']", False), ("a, b = ()", False),
            ("\n try: {}['x']\n except KeyError: raise ValueError('too few values')", False),
            ("\n try: {}['x']\n except KeyError as e: raise ValueError('too few values') from e",
             False)):
        made: Dict[str, Any] = {}
        exec(compile(f"def made(*_, **__): {body}", skill_ir.__file__, "exec"), vars(skill_ir), made)
        with case.subTest(body), mock.patch.object(skill_ir.ProblemIR, "validate", made["made"]):
            if refused:
                case.assertEqual(check(whole), "ValueError: too few values")
            else:
                case.assertRaises(RuntimeError, check, whole)


class Case(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.root = Path(held.name)


# ── the whole gate ──────────────────────────────────────────────────────────────────────────
class TestTheGate(Case):

    def test_every_item_is_recomputed(self) -> None:
        """A run of a size at which every item has a verdict: the verifier finds the evaluator's
        numbers with its own code, with the raw files packed as with plain ones."""
        folder = synthetic(self.root / "run", null=200, injected=22, streams=30, open_loop=1_000,
                           confirmatory=True, set_="final")
        results = evaluated(folder)
        report = verify(sealed(folder))
        self.assertEqual(report["unit arms"], 600 + 26 * ((4 + 3) * 30 + 2 * 4))
        items = results["items"]
        self.assertEqual((report["set"], report["mode"], report["gate"]),
                         ("final", "production", {i: x["verdict"] for i, x in items.items()}))
        self.assertEqual(set(items), {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11a",
                                      "11b", "12"})
        self.assertEqual({i: x["verdict"] for i, x in items.items() if x["verdict"] != V.MET},
                         {"11a": V.MISSED, "11b": V.MISSED})
        self.assertEqual((items["1"]["departures"], items["2"]["events"], items["2"]["both"],
                          items["3"]["events"], items["3"]["refused"]), (2, 3, 1, 25, 10))
        self.assertEqual((items["4"]["starts"], items["4"]["units"]),
                         ([f"e{i:02d}" for i in range(22)], [30] * 22))
        self.assertEqual(items["11a"]["incomplete"], 1)
        away = results["missing pairs"]["11a"]                # of the first unit after the null ones
        self.assertEqual([(x["unit"], len(x["without an answer"])) for x in away["incomplete units"]],
                         [(200, 1)])
        self.assertLess(F(away["estimate"]["least"]), F(items["11a"]["estimate"]))
        self.assertGreater(items["10"]["episodes"], 20 * 1_000)
        met = {"verdict": V.MET, "qualified": False, "review_required": [], "unconditional": True}
        self.assertEqual((report["gates"], results["gates"]), ({"G-CN": met, "G-CP": met},) * 2)
        self.assertEqual([items[i]["implementation adequacy"]["verdict"] for i in "12"], [V.MET] * 2)

    def test_which_item_qualifies_which_gate(self) -> None:
        """A.10, 1. Item 2 alone qualifies a pass of G-CN and nothing of G-CP; and a gate that is
        missed has no qualified pass, though item 1 has one."""
        folder = synthetic(self.root / "one", null=200, injected=22, streams=30, open_loop=1_000,
                           confirmatory=True, set_="final",
                           holds={(12, "H1"): ("true", "!wrong", "true")})
        evaluated(folder)
        gates, rest = verify(sealed(folder))["gates"], {"verdict": V.MET, "review_required": []}
        self.assertEqual(gates, {"G-CN": {**rest, "qualified": True, "unconditional": False},
                                 "G-CP": {**rest, "qualified": False, "unconditional": True}})
        folder = synthetic(self.root / "two", null=200, injected=1, streams=2, open_loop=1_000,
                           set_="final", undeployable=(9,), unanswered=(), holds={
                               (u, "H1"): ("true", "wrong", "wrong") for u in (1, 2, 3, 4, 5)})
        results = evaluated(folder)
        report = verify(sealed(folder))
        self.assertEqual([(results["items"][i]["verdict"], results["items"][i]["qualified"])
                          for i in "12"], [(V.MET, True), (V.MISSED, False)])
        self.assertEqual(report["gates"]["G-CN"], {
            "verdict": V.MISSED, "qualified": False, "review_required": [], "unconditional": False})
        V.write_json(folder / "results.json", {**results, "more": 1}, False)
        with self.assertRaisesRegex(I.IntegrityError, "other results than registered"):
            verify(sealed(folder))

    def test_what_keeps_a_pass_from_being_whole(self) -> None:
        """A null unit of S1 on which nothing was deployed leaves item 1 met and its pass qualified
        (A.8, 7), and so does a look of H1 that had decided a change and failed, for item 2, though the
        next look of the unit deployed (A.10, 1); endpoints without a calibration leave G-CP without a verdict (A.8, 5). The verifier
        finds both by itself, and a result that hides one of them is refused."""
        folder = synthetic(self.root / "run", null=200, injected=22, streams=30, open_loop=1_000,
                           confirmatory=True, set_="final", undeployable=(9, 77),
                           uncalibrated=("5", "6", "11a"),
                           holds={(12, "H1"): ("true", "!wrong", "true")})
        whole = evaluated(folder)
        report, items = verify(sealed(folder)), whole["items"]
        self.assertEqual(items["1"]["implementation adequacy"], {
            "scheduled looks that deployed": 396, "scheduled looks that failed": 4,
            "units without a scheduled deployment": [9, 77],
            "looks that failed after a structural decision": [], "verdict": V.MISSED})
        self.assertEqual([(items[i]["verdict"], items[i]["qualified"], items[i]["units"])
                          for i in "12"], [(V.MET, True, 200), (V.MET, True, 200)])
        lost = "looks that failed after a structural decision"
        self.assertEqual(items["2"]["implementation adequacy"], {
            "scheduled looks that deployed": 399, "scheduled looks that failed": 1,
            "units without a scheduled deployment": [], lost: [
                {"unit": 12, "end": 10, "stage": "solve", "structural changes": 1}],
            "verdict": V.MISSED})
        self.assertEqual((items["2"]["events"], items["2"]["departures"]), (3, 2))
        rest = {"review_required": [], "unconditional": False}
        self.assertEqual(report["gates"], {
            "G-CN": {"verdict": V.MET, "qualified": True, **rest},
            "G-CP": {"verdict": V.NOT_EVALUABLE, "qualified": False, **rest}})
        self.assertEqual([report["gate"][i] for i in "12"], ["met, qualified"] * 2)
        self.assertEqual({i for i, x in items.items() if x["verdict"] == V.NOT_EVALUABLE},
                         {"5", "6", "11a"})
        self.assertEqual([items[i]["entered_p"] for i in ("5", "11a")], ["1", "1"])
        self.assertRegex(items["6"]["not_calibrated"], "C1 upper: 344 of 10000")
        self.assertLess(F(items["6"]["p"]), F(1, 40))       # it is reported, and is no verdict

        def hidden(reason: str, *changes: Tuple[Any, ...]) -> None:
            results = json.loads(json.dumps(whole))
            for *path, last, value in changes:
                at = results
                for k in path:
                    at = at[k]
                at[last] = value
            V.write_json(folder / "results.json", results, False)
            with self.assertRaisesRegex(I.IntegrityError, reason):
                verify(sealed(folder))
        adequacy = ("items", "1", "implementation adequacy")
        hidden("item 1 is not", ("items", "1", "qualified", False))
        hidden("item 1 is not", (*adequacy, "units without a scheduled deployment", []))
        hidden("item 1 is not", (*adequacy, "verdict", V.MET), ("items", "1", "qualified", False))
        second = ("items", "2", "implementation adequacy")
        hidden("item 2 is not", ("items", "2", "qualified", False))
        hidden("item 2 is not", (*second, lost, []))
        hidden("item 2 is not", (*second, lost, []), (*second, "verdict", V.MET),
               ("items", "2", "qualified", False))
        hidden("the verdict of G-CN", ("gates", "G-CN", "qualified", False))
        hidden("the verdict of G-CN", ("gates", "G-CN", "unconditional", True))
        hidden("item 6: its calibration", ("items", "6", "not_calibrated", None),
               ("items", "6", "verdict", V.MET), ("gates", "G-CP", "verdict", V.MET))
        hidden("item 6", ("items", "6", "verdict", V.MET), ("gates", "G-CP", "verdict", V.MET))
        hidden("the verdict of G-CP", ("gates", "G-CP", "verdict", V.MET))
        hidden("the decision of the family|item 5", ("items", "5", "verdict", V.MET))


    def test_an_item_that_needs_the_owners_review(self) -> None:
        """C4-05. Two and three fault-affected units of 200, alone, with a pass that is qualified and
        with a criterion that is missed: the compact report says which item needs the review and why,
        and the verdict and the qualification stay what they are. A result that hides it is refused."""
        affected = (100, 101, 102)              # units on which nothing was tested
        for name, units, undeployable, idle, due in (
                ("two of 200", affected[:2], (), (), (V.MET, False, False, True)),
                ("three of 200", affected, (), (), (V.MET, False, True, False)),
                ("three, and N3 fails", affected, (9,), (), (V.MET, True, True, False)),
                ("none, and N3 fails", (), (9,), (), (V.MET, True, False, False)),
                ("three, and the criterion is missed", affected, (), (1, 2, 3, 4, 5),
                 (V.MISSED, False, True, False))):
            with self.subTest(name):
                folder = synthetic(self.root / name, null=200, injected=1, streams=2, open_loop=1_000,
                                   set_="final", undeployable=undeployable,
                                   unanswered=(), holds={(u, "S1"): ("true", "wrong", "wrong")
                                                         for u in idle})
                rows = V.read_json(folder, "unit_arms.jsonl", True)
                for r in rows:
                    if r["arm"] == "S1" and r["unit"] in units:
                        ended(r, (3, "B"))
                V.write_json(folder / "unit_arms.jsonl", rows, True)
                results = evaluated(folder)
                report = verify(sealed(folder))
                verdict, qualified, review, unconditional = due
                item, gate = results["items"]["1"], report["gates"]["G-CN"]
                self.assertEqual((item["verdict"], item["qualified"], item["needs_review"],
                                  item["fault_affected"], item["fault_units"]),
                                 (verdict, qualified, review, len(units), 200))
                self.assertEqual((gate["verdict"], gate["qualified"], gate["review_required"],
                                  gate["unconditional"]),
                                 (verdict, qualified, ["1"] * review, unconditional))
                self.assertEqual("the owner reviews it" in report["gate"]["1"], review)
                self.assertEqual([x for x in report["review required"] if x["item"] == "1"],
                                 [{"item": "1", "fault_affected": 3, "units": 200}] * review)
                self.assertEqual(report["review required"], results["review_required"])
        for path, value in (
                (("review_required",), []), (("gates", "G-CN", "review_required"), []),
                (("gates", "G-CN", "unconditional"), True),
                (("items", "1", "needs_review"), False), (("items", "1", "fault_units"), 400)):
            made = json.loads(json.dumps(results))
            at = made
            for k in path[:-1]:
                at = at[k]
            at[path[-1]] = value
            V.write_json(folder / "results.json", made, False)
            with self.subTest(hidden=path), self.assertRaisesRegex(
                    I.IntegrityError, "review|the verdict of G-CN|item 1"):
                verify(sealed(folder))


# ── a run that did not happen as registered ─────────────────────────────────────────────────
# ── the comparisons added after the validation (A.16, 4) ────────────────────────────────────
#: In hundredths, a sample whose Bonferroni interval begins at exactly 0 with the stream that the tests
#: have for this comparison: the largest of its values of t* is equal to t.
TOUCHING = ((1, -1, 2, 2), (1, 2, 1, 2), (2, 1, 1, 0), (0, 1, 1, 2))
Starts = Sequence[Sequence[Any]]


class Compared:
    """A made-up final run of S1 and the four arms of S0 of which every difference is 0 but those of
    one added comparison: the metrics as the evaluator has them and as the verifier has them. The
    starts are of stratum E unless `strata` says so."""

    def __init__(self, arm: str, outcome: str, starts: Starts, strata: Sequence[str] = (),
                 incomplete: Sequence[Tuple[int, str]] = (), faults: Sequence[Tuple[int, str]] = (),
                 uncalibrated: Mapping[str, str] = {}, gated: bool = True) -> None:
        self.arm, self.outcome = arm, outcome
        names = [f"s{i}" for i in range(len(starts))]
        units = [(name, F(x)) for name, xs in zip(names, starts) for x in xs]
        self.protocol: Json = {
            "set": "final", "uncalibrated": dict(uncalibrated), "starts": {
                name: {"stratum": stratum, "gated": gated, "relevant": True, "null": False}
                for name, stratum in zip(names, strata or ["E"] * len(names))},
            "units": [{"unit": u, "start": name, "stream": 0, "arms": ["S0", "S1", *D.FACTORS]}
                      for u, (name, _) in enumerate(units)]}
        self.rows, self.mine = [], {}
        ours = {"recovered": "recovered", "horizon_return": "return", "ever_introduced": "introduced"}
        for u, (name, x) in enumerate(units):
            for a in ("S0", "S1", *D.FACTORS):
                value: Json = {"recovered": False, "horizon_return": "0", "ever_introduced": False}
                here = x if a == "S1" else F(0)
                if outcome == "horizon_return":
                    value[outcome] = str(here if a != arm else F(0))
                    if a not in ("S1", arm):               # as S1, so that the others differ in nothing
                        value[outcome] = str(x)
                else:
                    value[outcome] = x < 0 if a == arm else x > 0
                self.rows.append({"unit": u, "start": name, "arm": a, **value,
                                  "complete": (u, a) not in incomplete,
                                  "fault_affected": (u, a) in faults})
                self.mine[u, a] = {ours[k]: F(v) if k == "horizon_return" else v
                                   for k, v in value.items()}
        self.verifier = I.Verifier.__new__(I.Verifier)
        self.verifier.protocol, self.verifier.stream = self.protocol, stream
        self.verifier.units = {u["unit"]: u for u in self.protocol["units"]}
        self.verifier.rows = {(r["unit"], r["arm"]): r for r in self.rows}
        self.verifier.held = {}

    def stated(self) -> Json:
        """The part of the results, as the evaluator writes it."""
        with mock.patch.object(T, "analysis_stream", lambda item, data: stream(item)[0]), \
                mock.patch.object(T, "B_REGISTERED", RESAMPLES):
            return dict(json.loads(DP.canonical({"what": V.ADDED_WHAT, "comparisons": [
                V.against(self.protocol, self.rows, arm, outcome)
                for arm in V.STRICTER for outcome in V.QUESTIONS]})))

    def check(self, stated: Any) -> None:
        with I.well_formed():
            self.verifier.check_additional(stated, self.mine)

    def one(self) -> Json:
        """The comparison itself, once the verifier has found all nine."""
        stated = self.stated()
        self.check(stated)
        found, = (x for x in stated["comparisons"]
                  if (x["arm"], x["outcome"]) == (self.arm, self.outcome))
        return dict(found)


class TestTheAdditionalComparisons(Case):
    INSIDE = "not worse than the margin"

    def test_what_is_asked(self) -> None:
        """The table of A.16, 4: for each factor the three outcomes, each as its item has it but for
        the arm and the null value; the runner and the verifier have it each by itself."""
        self.assertEqual(V.STRICTER, tuple(D.FACTORS))
        self.assertEqual(D.FACTORS, {"S0-100": 100, "S0-1000": 1_000, "S0-10000": 10_000})
        self.assertEqual(
            {k: (q.item, "".join(q.strata), q.good, q.margin, q.discordant)
             for k, q in V.QUESTIONS.items()},
            {"recovered": ("7", "E", "+", F(-1, 10), 10),
             "horizon_return": ("5", "EB", "+", F(-1, 20), 0),
             "ever_introduced": ("8", "EBO", "-", None, 10)})
        for outcome, q in V.QUESTIONS.items():
            item, endpoint = V.PAIRED[q.item], T.ENDPOINTS[q.item]
            self.assertEqual((outcome, q.strata), item[2:4])
            self.assertEqual((q.margin or 0, q.discordant), (endpoint.null, endpoint.discordant))
            self.assertEqual({"+": T.UPPER, "-": T.LOWER}[q.good], endpoint.direction)
            for arm in V.STRICTER:
                self.assertEqual(V.ADDITIONAL[V.label_of(arm, outcome)], ("S1", arm, *item[2:]))
        self.assertEqual([(a, o) for a in V.STRICTER for o in V.QUESTIONS], I.NINE)
        self.assertEqual((V.ADDED_TAIL, *T.ranks(9_999, V.ADDED_TAIL)), (F(1, 360), 27, 9_973))
        self.assertEqual((V.ADDED_LABEL, V.ADDED_WHAT), (I.NINTH, I.SAID))
        self.assertEqual({*V.PAIRED, *I.ITEMS} & {*V.ADDITIONAL, *I.SECONDARY}, set())
        self.assertEqual((len(V.PAIRED), len(T.FAMILY), I.FAMILY), (9, 7, T.FAMILY))

    def test_a_stream_of_its_own(self) -> None:
        """The runner and the verifier have one stream for each comparison, and it is that of no item,
        no interval of the open loop and no other comparison. Nothing is drawn from them."""
        labels = [*V.ADDITIONAL, *V.PAIRED, *(f"open loop, {a}" for a in D.OPEN_LOOP_ARMS)]
        states = []
        for label in labels:
            state = T.analysis_stream(label).bit_generator.state
            self.assertEqual(I.registered_stream(label)[0].bit_generator.state, state)
            states.append(state["state"]["state"])
        self.assertEqual(len(set(states)), len(labels))

    def test_the_reading(self) -> None:
        """Better, worse and not decided for each outcome and factor; for an incorrect addition less is
        better. The other eight, which differ in nothing or have no variance, are not decided."""
        for arm, (outcome, q) in itertools.product(V.STRICTER, V.QUESTIONS.items()):
            up = [[1, 1, 0] * 4] * 4
            for starts, due in ((up, "better"), ([[-x for x in s] for s in up], "worse"),
                                ([[1, -1, 0] * 4] * 4, "not decided")):
                if q.good == "-" and due != "not decided":
                    due = {"better": "worse", "worse": "better"}[due]
                with self.subTest(arm=arm, outcome=outcome, due=due):
                    run = Compared(arm, outcome, starts)
                    x = run.one()
                    self.assertEqual((x["reading"], x["not_evaluable"], x["units"], x["starts"]),
                                     (due, None, [12] * 4, ["s0", "s1", "s2", "s3"]))
                    self.assertEqual(F(x["estimate"]), F(sum(map(sum, starts)), 48))
                    wide, usual = (x["intervals"][k] for k in (V.ADDED_LABEL, T.UNADJUSTED_LABEL))
                    self.assertLess(wide[0], usual[0])
                    self.assertLess(usual[1], wide[1])
                    self.assertEqual(due == "not decided", wide[0] < 0 < wide[1])
                    rest = [y for y in run.stated()["comparisons"]
                            if (y["arm"], y["outcome"]) != (arm, outcome)]
                    self.assertEqual({y["reading"] for y in rest}, {"not decided"})

    def test_the_last_rank_that_decides(self) -> None:
        """With the 9,999 resamples of a registered run the interval at 1 - 0.05/9 is above 0 when at
        most 27 of 10,000 shares are beyond the estimate. By hand 10,000/360 = 27.8: a sample with 27
        is better and one with 28 is not decided, in both programs. At the level 0.05/7 of the family
        of seven, where 10,000/280 = 35.7, both would be better."""
        decides = ((3, 4, 3, -2, -1, 5, 1, 5), (-2, 2, 4, -3, 2, 4, 0, 0), (5, -1, 5, 1, 1, 4, 0, 4))
        not_yet = ((5, -1, 1, 4, -2, 1, -3, 1, 1, 5), (-1, 3, -1, 5, -1, -2, 5, -1, 5, 1),
                   (1, -3, 3, 2, 5, 0, 4, 4, 2, 2))
        label = V.label_of("S0-100", "horizon_return")
        with mock.patch.object(sys.modules[__name__], "RESAMPLES", 9_999):
            for shape, count, due in ((decides, 27, "better"), (not_yet, 28, "not decided")):
                sample = [[F(x, 100) for x in s] for s in shape]
                self.assertEqual(dict(I.tested(sample, label, 0, *stream(label)).sides)["upper"],
                                 F(count, 10_000))
                x = Compared("S0-100", "horizon_return", sample).one()
                self.assertEqual((x["reading"], x["intervals"][V.ADDED_LABEL][0] > 0),
                                 (due, due == "better"))

    def test_an_end_that_is_exactly_zero(self) -> None:
        """It is on no side of 0, whatever the rounding of the end; the smallest unit of the data
        moves it to one. The same at the margin."""
        up = [[F(x, 100) for x in s] for s in TOUCHING]
        for sign, at in ((1, 0), (-1, 1)):
            starts = [[sign * x for x in s] for s in up]
            x = Compared("S0-100", "horizon_return", starts).one()
            self.assertAlmostEqual(x["intervals"][V.ADDED_LABEL][at], 0.0, places=15)
            self.assertNotEqual(x["intervals"][T.UNADJUSTED_LABEL][at], 0.0)
            self.assertEqual(x["reading"], "not decided")
            moved = [[y + sign * F(1, 10 ** 9) for y in s] for s in starts]
            x = Compared("S0-100", "horizon_return", moved).one()
            self.assertEqual(x["reading"], "better" if sign > 0 else "worse")
        for by, inside in ((0, False), (F(1, 10 ** 9), True), (-F(1, 10 ** 9), False)):
            starts = [[y - F(1, 20) + by for y in s] for s in up]
            x = Compared("S0-100", "horizon_return", starts).one()
            self.assertAlmostEqual(x["intervals"][V.ADDED_LABEL][0], -0.05 + float(by), places=15)
            self.assertIs(x[self.INSIDE], inside)

    def test_the_margin(self) -> None:
        """It is said of a reading and is none: S1 can be worse and not worse than the margin, or
        undecided with and without it. An incorrect addition has none."""
        few = [[F(-1, 100), F(-1, 100), F(-1, 50), F(-1, 100), F(-1, 50), F(-1, 100)]] * 4
        some = [[1, -1] * 2 + [0] * 96] * 3
        for outcome, starts, due in (
                ("horizon_return", few, ("worse", True)),
                ("horizon_return", [[F(x, 10) for x in s] for s in [[1, -1, 0, 1, -1, 0]] * 4],
                 ("not decided", False)),
                ("horizon_return", [[-1, -2, -1, -2]] * 4, ("worse", False)),
                ("horizon_return", [[1, 2, 1, 2]] * 4, ("better", True)),
                ("recovered", some, ("not decided", True)),
                ("recovered", [[1, -1, 0, 1, -1, 0]] * 4, ("not decided", False)),
                ("ever_introduced", some, ("not decided", None)),
                ("ever_introduced", [[-1, -1, 0, -1, -1, 0]] * 4, ("better", None))):
            with self.subTest(outcome=outcome, due=due):
                x = Compared("S0-1000", outcome, starts).one()
                self.assertEqual((x["reading"], x[self.INSIDE]), due)

    def test_what_is_not_evaluable(self) -> None:
        """13.3: too few pairs, no variance and too few discordant units, nine of them and not ten.
        Such a comparison is not decided, says why, and has no estimate and no interval."""
        nine, ten = ([[1] * k + [0] * 5, [1] * 5 + [0] * 5] for k in (4, 5))
        for outcome, starts, why in (
                ("recovered", nine, T.FEW_DISCORDANT), ("ever_introduced", nine, T.FEW_DISCORDANT),
                ("recovered", ten, None), ("ever_introduced", ten, None),
                ("horizon_return", nine, None), ("horizon_return", [[1, 0], [1]], T.TOO_FEW_PAIRS),
                ("horizon_return", [[F(1, 5)] * 4, [0] * 4], T.NO_VARIANCE),
                ("recovered", [[1] * 10, [0] * 4], T.NO_VARIANCE), ("recovered", [], T.TOO_FEW_PAIRS)):
            with self.subTest(outcome=outcome, why=why):
                x = Compared("S0-10000", outcome, starts).one()
                self.assertEqual(x["not_evaluable"], why)
                if why is not None:
                    self.assertEqual((x["reading"], x[self.INSIDE], x["estimate"], "intervals" in x),
                                     ("not decided", None, None, False))

    def test_an_end_without_a_bound(self) -> None:
        """An infinite quantile leaves the comparison evaluable: that end is null. The reading asks
        for the other end alone, and S1 is not shown to be inside of the margin without a lower one."""
        up = [[1] * 9 + [2], [1] * 10]
        for sign, ends, due in ((1, (False, True), ("better", True)),
                                (-1, (True, False), ("worse", False))):
            x = Compared("S0-100", "horizon_return", [[sign * y for y in s] for s in up]).one()
            self.assertEqual(tuple(e is None for e in x["intervals"][V.ADDED_LABEL]), ends)
            self.assertEqual((x["not_evaluable"], x["reading"], x[self.INSIDE]), (None, *due))
        x = Compared("S0-100", "horizon_return", [[0] * 9 + [-1], [0] * 10]).one()
        self.assertEqual((x["not_evaluable"], x["reading"], x[self.INSIDE]),
                         (None, "not decided", False))
        self.assertIsNone(x["intervals"][V.ADDED_LABEL][0])

    def test_the_units(self) -> None:
        """The gated units of the strata of the item. An incomplete pair is left out and counted, a
        fault is counted, and what the protocol says of the item with the same outcome is repeated.
        Nothing asks for the owner's review."""
        starts, strata = [[1, 0, 1, 1, 0]] * 4, ("E", "B", "O", "E")
        for outcome, due in (("recovered", ["s0", "s3"]), ("horizon_return", ["s0", "s1", "s3"]),
                             ("ever_introduced", ["s0", "s1", "s2", "s3"])):
            run = Compared("S0-1000", outcome, starts, strata, incomplete=((0, "S0-1000"), (19, "S1"),
                                                                           (1, "S0")),
                           faults=((2, "S0-1000"), (3, "S1"), (4, "S0"), (4, "S0-100")),
                           uncalibrated={"5": "five", "8": "eight", "9": "nine"})
            x = run.one()
            with self.subTest(outcome):
                self.assertEqual(x["starts"], due)
                self.assertEqual(x["units"], [4, *[5] * (len(due) - 2), 4])
                self.assertEqual((x["incomplete"], x["fault_affected"], x["fault_units"]),
                                 (2, 2, 5 * len(due)))
                self.assertEqual(x["not_calibrated"], {
                    "recovered": None, "horizon_return": "five", "ever_introduced": "eight"}[outcome])
                self.assertEqual(set(x) - {"intervals"}, {
                    "arm", "outcome", "starts", "units", "incomplete", "fault_affected", "fault_units",
                    "not_evaluable", "not_calibrated", "estimate", "reading", self.INSIDE})
        x = Compared("S0-100", "recovered", starts, gated=False).one()
        self.assertEqual((x["starts"], x["not_evaluable"]), ([], T.TOO_FEW_PAIRS))
        # a start of which one pair is left: it is not dropped
        x = Compared("S0-100", "horizon_return", [[1, 2, 3], [1, 2]], incomplete=((3, "S1"),)).one()
        self.assertEqual((x["units"], x["not_evaluable"]), ([3, 1], T.TOO_FEW_PAIRS))

    def test_a_changed_comparison(self) -> None:
        """Every value of every comparison changed or left out, a comparison missing, twice, in another
        place or one more, and a field that none has: the verifier refuses each."""
        for starts in ([[1, 1, 0] * 4] * 4, [[1] * 4 + [0] * 5, [0] * 9]):
            run = Compared("S0-1000", "recovered", starts, incomplete=((1, "S0-1000"),))
            whole, tried = run.stated(), 0
            run.check(whole)

            def refused(change: Callable[[Json], Any]) -> None:
                x = json.loads(json.dumps(whole))
                change(x)
                with self.assertRaises(I.IntegrityError):
                    run.check(x)
            for (path, new), x in spoiled(whole):
                at: Any = whole
                for k in path:
                    at = at[k]
                if at == new and type(at) is type(new):
                    continue
                with self.subTest(path=path, new=new), self.assertRaises(I.IntegrityError):
                    run.check(x)
                tried += 1
            self.assertGreater(tried, 300)
            mine = whole["comparisons"].index(next(
                x for x in whole["comparisons"] if (x["arm"], x["outcome"]) == ("S0-1000", "recovered")))
            for reading in {"better", "worse", "not decided"} - {whole["comparisons"][mine]["reading"]}:
                refused(lambda x: x["comparisons"][mine].update(reading=reading))
            for value in {True, False, None} - {whole["comparisons"][mine][self.INSIDE]}:
                refused(lambda x: x["comparisons"][mine].update({self.INSIDE: value}))
            refused(lambda x: x["comparisons"][mine].update({self.INSIDE: 1}))
            for more in ({"p": "1"}, {"verdict": V.MET}, {"needs_review": False}, {"tails": []}):
                refused(lambda x: x["comparisons"][mine].update(more))
            for key in whole["comparisons"][mine]:
                refused(lambda x: x["comparisons"][mine].pop(key))
            refused(lambda x: x["comparisons"].pop())
            refused(lambda x: x["comparisons"].append(x["comparisons"][0]))
            refused(lambda x: x["comparisons"].reverse())
            refused(lambda x: x["comparisons"].append({**x["comparisons"][0], "arm": "S0"}))
            refused(lambda x: x.update(more=1))
            refused(lambda x: x.clear())
            if whole["comparisons"][mine]["not_evaluable"] is None:
                for label, end, by in itertools.product((V.ADDED_LABEL, T.UNADJUSTED_LABEL), (0, 1),
                                                        (1e-4, -1e-4)):
                    refused(lambda x: x["comparisons"][mine]["intervals"][label].__setitem__(
                        end, x["comparisons"][mine]["intervals"][label][end] + by))
                refused(lambda x: x["comparisons"][mine]["intervals"].update(more=[0.0, 1.0]))
            else:
                refused(lambda x: x["comparisons"][mine].update(intervals={}))

    def test_both_programs_on_random_samples(self) -> None:
        """Ties, starts without a variance, one large loss and unequal starts: the verifier finds every
        value of the evaluator, and the reading is that of the ends where they are not near to 0."""
        rng, seen = random.Random(5), collections.Counter[Any]()
        shapes: Dict[str, List[Callable[[F], F]]] = {
            "horizon_return": [lambda by: F(rng.randrange(-3, 4), 100) + by,
                               lambda by: F(1, 50) if rng.random() < 0.95 else F(-9, 10),
                               lambda by: rng.choice((F(0), F(0), by, -by))],
            "recovered": [lambda by: F(rng.choices((-1, 0, 1), (1, 6, 1 + int(20 * abs(by))))[0])]}
        shapes["ever_introduced"] = shapes["recovered"]
        for k in range(150):
            outcome = rng.choice(list(shapes))
            shape, by = rng.choice(shapes[outcome]), F(rng.randrange(-5, 6), 50)
            starts = [[shape(by) for _ in range(rng.choice((3, 8, 20)))] for _ in range(5)]
            if k % 7 == 0:
                starts[0] = [F(0)] * 4
            arm, sign = rng.choice(V.STRICTER), rng.choice((1, -1))
            x = Compared(arm, outcome, [[sign * y for y in s] for s in starts]).one()
            seen[x["reading"]] += 1
            if x["not_evaluable"] is not None:
                seen[x["not_evaluable"]] += 1
                continue
            ends = [math.copysign(math.inf, i - 0.5) if e is None else e
                    for i, e in enumerate(x["intervals"][V.ADDED_LABEL])]
            seen["no bound"] += None in x["intervals"][V.ADDED_LABEL]
            if min(map(abs, ends)) > 1e-9:
                side = "+" if ends[0] > 0 else "-" if ends[1] < 0 else None
                self.assertEqual(x["reading"], "not decided" if side is None else "better"
                                 if side == V.QUESTIONS[outcome].good else "worse")
            margin = V.QUESTIONS[outcome].margin
            if margin is None:
                self.assertIsNone(x[self.INSIDE])
            elif abs(ends[0] - float(margin)) > 1e-9:
                self.assertIs(x[self.INSIDE], ends[0] > margin)
                seen["inside", x[self.INSIDE]] += 1
        for what in ("better", "worse", "not decided", "no bound", T.FEW_DISCORDANT,
                     ("inside", True), ("inside", False)):
            self.assertGreater(seen[what], 5, (what, seen))

    def test_beside_a_whole_run(self) -> None:
        """A final run has the nine and passes the verifier; the same run without the added arms has
        the same items, gates and reviews. Without the part, or with it on other data, the results
        are refused."""
        folder = synthetic(self.root / "run", null=4, injected=16, streams=2, open_loop=20,
                           set_="final")
        results = json.loads(DP.canonical(evaluated(folder)))
        self.assertEqual([(x["arm"], x["outcome"]) for x in results[
            "additional comparisons"]["comparisons"]], I.NINE)
        said = {x["reading"] for x in results["additional comparisons"]["comparisons"]}
        self.assertLessEqual({"better", "not decided"}, said)
        verify(sealed(folder))
        run = V.RawRun.load(folder)
        rows, held_out = V.measure(run)

        def bare(rows: Sequence[Json]) -> List[Json]:
            return [r for r in rows if r["arm"] not in D.FACTORS]
        self.assertEqual(len(rows) - len(bare(rows)), 3 * sum(
            "S0" in u["arms"] for u in run.protocol["units"]))
        less = dataclasses.replace(run, unit_arms=bare(run.unit_arms), protocol={
            **run.protocol, "units": [{**u, "arms": [a for a in u["arms"] if a not in D.FACTORS]}
                                      for u in run.protocol["units"]]})
        self.assertEqual(V.designs(less.protocol), V.designs(run.protocol))
        with mock.patch.object(T, "analysis_stream", lambda item, data: stream(item)[0]), \
                mock.patch.object(T, "B_REGISTERED", RESAMPLES):
            without = json.loads(DP.canonical(V.evaluate(less, bare(rows), held_out)))
        for part in ("set", "gates", "review_required", "missing pairs", "open loop", "incomplete"):
            self.assertEqual(without[part], results[part], part)
        for item in results["items"].keys() - {"10"}:           # which counts every episode of the run
            self.assertEqual(without["items"][item], results["items"][item], item)
        self.assertEqual((without["items"]["10"]["verdict"], results["items"]["10"]["verdict"]),
                         (V.MET, V.MET))
        self.assertEqual(without["recovery"], bare(results["recovery"]))
        self.assertEqual({x["not_evaluable"] for x in without["additional comparisons"]["comparisons"]},
                         {T.TOO_FEW_PAIRS})

        part = results.pop("additional comparisons")
        V.write_json(folder / "results.json", results, False)
        with self.assertRaisesRegex(I.IntegrityError, "other results than registered"):
            verify(sealed(folder))
        for set_ in ("validation", "synthetic"):
            other = synthetic(self.root / set_, null=2, injected=1, streams=2, open_loop=20, set_=set_)
            results = evaluated(other)
            self.assertNotIn("additional comparisons", results)
            verify(sealed(other))
            V.write_json(other / "results.json", {**results, "additional comparisons": part}, False)
            with self.subTest(set_), self.assertRaisesRegex(
                    I.IntegrityError, "other results than registered"):
                verify(sealed(other))


class TestARunThatProvesNothing(Case):
    """Files that agree with each other and do not show what the gate asks. The evaluator's table
    can say `met` on them; the verifier refuses them, and only its report gives a verdict."""

    def test_an_arm_that_never_learned(self) -> None:
        """The null units of an arm without a look and an episode: no departure is to be found, and
        item 1 is met on the evaluator's table."""
        for idle, unit in ((("S1",), "unit 0, S1"), (("H1",), "unit 0, H1"), (("P",), "unit 0, P")):
            folder = synthetic(self.root / idle[0], null=200, injected=1, streams=3, open_loop=4,
                               idle=idle)
            items = evaluated(folder)["items"]
            self.assertEqual({items[i]["verdict"] for i in ("1", "10")}, {V.MET})
            self.assertEqual(items["1"]["departures"], 0 if idle == ("S1",) else 2)
            with self.assertRaisesRegex(I.IntegrityError, f"{unit}: a scheduled look is missing"):
                verify(sealed(folder))

    def run_of(self, name: str, set_: str, kind: Callable[[int, str, int], str] = (
            lambda unit, arm, i: DP.JULIA_BOUND)) -> Path:
        folder = synthetic(self.root / name, null=6, injected=1, streams=2, open_loop=20,
                           set_=set_, kind=kind)
        evaluated(folder)
        return sealed(folder)

    def test_the_policies_are_those_of_the_solver(self) -> None:
        """Decision 8: one policy of the tests anywhere, or all of them, is refused in production.
        A fixture may have them and gets no verdict."""
        def one(at: int) -> Callable[[int, str, int], str]:
            return lambda unit, arm, i: (DP.TEST_QMDP if (unit, arm, i) == (7, "S1", at)
                                         else DP.JULIA_BOUND)

        def every(unit: int, arm: str, i: int) -> str:
            return DP.TEST_QMDP
        for i, (kind, where) in enumerate((
                (one(0), "unit 7, S1"), (one(1), "unit 7, S1"), (one(2), "unit 7, S1"),
                (every, "unit 0, P"))):
            for set_ in I.REGISTERED:
                with self.assertRaisesRegex(I.IntegrityError,
                                            f"{where}: a policy of the kind 'test-qmdp'"):
                    verify(self.run_of(f"{i}-{set_}", set_, kind))
            for set_ in I.FIXTURES:
                report = verify(self.run_of(f"{i}-{set_}", set_, kind))
                self.assertEqual((report["mode"], report["gate"]), ("fixture", None))
        for set_, verdicts in (("final", 13), ("validation", 0)):
            report = verify(self.run_of(f"bound-{set_}", set_))
            self.assertEqual((report["set"], report["mode"], len(report["gate"] or ())),
                             (set_, "production", verdicts))
            self.assertEqual(report["policy files read"], report["policies"])

    def test_a_run_does_not_choose_its_mode(self) -> None:
        """The caller says whether a run is a fixture. A run that gives itself another name, no
        benchmark or another one gains nothing: each is refused in one mode or in both."""
        def renamed(folder: Path, **fields: Any) -> Path:
            protocol = V.read_json(folder, "protocol.json", False)
            V.write_json(folder / "protocol.json", {**protocol, **fields}, False)
            evaluated(folder)
            return sealed(folder)

        def refused(folder: Path, reason: str, **given: Any) -> None:
            with self.assertRaisesRegex(I.IntegrityError, reason):
                verify(folder, **given)
        fixture = {"fixture": True, "benchmark": None}
        for set_ in I.REGISTERED:
            folder = self.run_of(set_, set_)
            verify(folder)
            refused(folder, "is not a fixture", **fixture)
            refused(folder, "is not a fixture", fixture=True)
            refused(folder, "with its benchmark and its policy files", benchmark=None)
            refused(folder, "with its benchmark and its policy files", policies=None)
            other = self.root / "other.json"
            other.write_bytes(beside(folder, "benchmark").read_bytes() + b"\n")
            refused(folder, "not this one", benchmark=other)
            # a run on a manifest of the first format, with everything else in order
            old = self.run_of(f"{set_}-old", set_)
            data = beside(old, "benchmark").read_bytes().replace(
                b"maaos-t15-benchmark/2", b"maaos-t15-benchmark/1")
            beside(old, "benchmark").write_bytes(data)
            write_approval(old, **{set_: DP.sha256(data)})
            refused(renamed(old, benchmark=DP.sha256(data)), "not in the format maaos-t15-bench")
            # the approval: none, of another set, of another manifest, of another form
            mine = DP.sha256(beside(folder, "benchmark").read_bytes())
            rest = next(x for x in I.REGISTERED if x != set_)
            refused(folder, "no benchmark was approved", approved=self.root / "nowhere.json")
            for digests in ({}, {rest: mine}, {set_: "0" * 64, rest: mine}):
                refused(folder, "not the one approved", approved=write_approval(folder, **digests))
            for data, reason in (
                    (DP.canonical({"format": "another", set_: mine}) + b"\n", "not maaos"),
                    (DP.canonical({"format": I.APPROVED_FORMAT, set_: mine}), "canonical form"),
                    (DP.canonical({"format": I.APPROVED_FORMAT, set_: mine, "x": 1}) + b"\n",
                     "not maaos"),
                    (DP.canonical({"format": I.APPROVED_FORMAT, set_: mine.upper()}) + b"\n",
                     "not maaos"),
                    # a key written twice: the first value is what a reader sees
                    (f'{{"{set_}":"{"0" * 64}","format":"{I.APPROVED_FORMAT}","{set_}":"{mine}"}}\n'
                     .encode(), "canonical form"),
                    (b"[]\n", "not maaos|canonical"), (b"", "is no JSON")):
                beside(folder, "approved").write_bytes(data)
                refused(folder, reason)
            write_approval(folder, **{set_: mine})
            verify(folder)
            # the run says that it is something else
            for name in ("development", "synthetic", rest, "Final", " final", ""):
                again = renamed(self.copied(folder, f"{set_} as {name}"), set=name)
                refused(again, "verified as a fixture only" if name not in I.REGISTERED
                        else "not the one approved")
                refused(again, "is not a fixture", **fixture)       # it still names a benchmark
                if name in I.FIXTURES:      # without one it is a fixture, and has no verdict
                    bare = renamed(again, benchmark=None)
                    self.assertIsNone(verify(bare, **fixture)["gate"])
                    refused(bare, "verified as a fixture only")
            refused(renamed(self.copied(folder, f"{set_} bare"), benchmark=None), "names the benchmark")
            refused(renamed(self.copied(folder, f"{set_} more"), fixture=True), "other entries")
        plain = self.run_of("plain", "synthetic")
        refused(plain, "is not a fixture", benchmark=other)     # a fixture has no manifest
        for name in ("Synthetic", " synthetic", ""):
            refused(renamed(self.run_of(f"named {name}", "synthetic"), set=name), "is not a fixture")

    def test_the_approval_and_the_benchmark_are_committed(self) -> None:
        """In production git has both, as they are. A real approval stands at `I.APPROVED`; here it is
        in a repository of the test, so that the file of this one, there or not, plays no part."""
        folder = self.run_of("final", "final")
        for made in (I.verify, I.Verifier.__init__):
            given = inspect.signature(made).parameters
            self.assertIs(given["committed"].default, I.committed)
            self.assertIsNone(given["live"].default)
        for name, path in (("approved", I.APPROVED), ("design", I.DESIGN),
                           ("validation", I.VALIDATION_RUN)):
            self.assertEqual(inspect.signature(I.verify).parameters[name].default, path)

        def git(*said: str) -> None:
            subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t",
                            "-c", "commit.gpgsign=false", *said], check=True,
                           stdout=subprocess.DEVNULL)

        def refused(name: str) -> None:
            with self.assertRaisesRegex(I.IntegrityError, f"{name}.json is not committed as it is"):
                verify(folder, committed=I.committed)
        approved, benchmark = beside(folder, "approved"), beside(folder, "benchmark")
        refused("approved")                             # no repository at all
        git("init", "-q")
        git("add", approved.name)
        refused("approved")                             # added, and in no commit
        git("commit", "-qm", "the approval")
        refused("benchmark")
        git("add", benchmark.name)
        git("commit", "-qm", "the benchmark")
        design = {"design": self.root / "design", "validation": self.root / "validation"}
        for path in (*(design["design"] / n for n in (*I.SCREEN_FILES, I.STUDY_INPUT,
                                                      I.STUDY_EVIDENCE)),
                     *(design["design"] / f"study_{what}_regeneration_{k}.json"
                       for k in (1, 2) for what in ("evidence", "comparison")),
                     *(design["validation"] / n for kind, files in I.MANIFESTS.items()
                       for n in (*files, I.manifest_name(kind)))):
            with self.assertRaisesRegex(I.IntegrityError, "is not committed as it is"):
                verify(folder, committed=I.committed, **design)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"{}")
            git("add", str(path.relative_to(self.root)))
        git("commit", "-qm", "the validation run and the design")
        for name in ("answers/unit_0.jsonl", "header.json", "ledger.jsonl"):
            with self.assertRaisesRegex(I.IntegrityError, "is not committed as it is"):
                verify(folder, committed=I.committed, **design)     # the live pass is not whole
            git("add", str((live_of(folder) / name).relative_to(self.root)))
            git("commit", "-qm", name)
        git("add", str(live_of(folder).relative_to(self.root)))
        git("commit", "-qm", "the live pass")
        verify(folder, committed=I.committed, **design)
        whole = approved.read_bytes()
        stated = json.loads(whole)
        approved.write_bytes(DP.canonical({**stated, "validation": "0" * 64}) + b"\n")
        refused("approved")                             # changed after its commit, and it still fits
        git("add", approved.name)
        refused("approved")
        approved.write_bytes(whole)
        verify(folder, committed=I.committed, **design)

    def test_the_command_has_no_way_around_the_commit(self) -> None:
        """What the tests replace has no flag, and the command calls `verify` without it."""
        with mock.patch.object(I, "verify", return_value={}) as verify_, \
                mock.patch("builtins.print"):
            I.main([str(self.root), "--benchmark", "b", "--policies", "p"])
        self.assertEqual(verify_.call_args.kwargs, {
            "fixture": False, "benchmark": Path("b"), "policies": Path("p")})
        for flag in ("--committed", "--approved", "--generator", "--live", "--design",
                     "--validation"):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                I.main([str(self.root), flag, "x"])

    def copied(self, folder: Path, name: str) -> Path:
        """A run with what stands beside it, under another name."""
        new = self.root / name
        shutil.copytree(folder, new)
        for what in ("benchmark", "approved"):
            shutil.copy(beside(folder, what), beside(new, what))
        return new


class TestTheReferencePolicy(Case):

    def test_the_arm_t_deploys_the_registered_policy(self) -> None:
        """A policy that the solver would have bound to the same files and that says something else
        is refused for what it is, in production; the run is in order but for it."""
        reference = compiled(held(("true",), 0).text, true_values())

        def altered(tables: str, planning: str, kind: str) -> str:
            data = policy_file(tables, planning, kind)
            if (tables, planning) == reference:
                data = DP.canonical({**json.loads(data), "of": "another action for every vector"})
            return POLICIES.setdefault(DP.sha256(data), data) and DP.sha256(data)
        for name, given in (("same", policy), ("altered", altered)):
            with mock.patch(f"{__name__}.policy", given):
                folder = synthetic(self.root / name, null=2, injected=1, streams=2, open_loop=20,
                                   set_="final", every=True)
            evaluated(folder)
            sealed(folder)
            rows = [r for r in V.read_json(folder, "deployments.jsonl", True) if r["arm"] == "T"]
            self.assertEqual(len(rows), 2)
            if given is policy:
                verify(folder)
            else:
                with self.assertRaisesRegex(I.IntegrityError,
                                            "unit 0, T: another policy than the registered ref"):
                    verify(folder)


class TestTheLivePass(Case):
    """The verifier reads the live pass itself (A.8, 13): what the raw rows say of the requests is
    what the ledger, the answers and the triggers give, and what the ledger says is what 16.4 and
    the approved budget give."""

    @classmethod
    def setUpClass(cls) -> None:
        held = tempfile.TemporaryDirectory()
        cls.addClassCleanup(held.cleanup)
        cls.whole = synthetic(Path(held.name) / "run", null=6, injected=1, streams=2, open_loop=20,
                              set_="final", every=True, unanswered=(2, 4, 5))
        evaluated(cls.whole)
        sealed(cls.whole)

    def copy(self, name: str = "run") -> Path:
        """The run with what stands beside it."""
        folder = self.root / name
        shutil.copytree(self.whole, folder)
        shutil.copytree(live_of(self.whole), live_of(folder))
        for what in ("benchmark", "approved"):
            shutil.copy(beside(self.whole, what), beside(folder, what))
        return folder

    def test_what_is_spent_is_recounted(self) -> None:
        folder = self.copy()
        rows = V.read_json(folder, "requests.jsonl", True)
        self.assertEqual({r["arm"] for r in rows}, {"L", "H0", "H1"})
        sent = [r for r in rows if not r["reused"]]
        self.assertEqual({r["arm"] for r in sent}, {"L", "H0", "H1"})
        header = json.loads((live_of(folder) / "header.json").read_bytes())
        ledger, _ = R.Live(live_of(folder)).read(header["protocol"], header["code"], False)
        self.assertEqual(verify(folder)["live"], {
            "logical requests": len(sent), "provider attempts": sum(r["attempts"] for r in sent),
            "pauses": 3, "US dollars at most": round(float(sum(ledger.cost())), 6)})
        # the request that L and H0 have at 10 and H1 at 20 was sent by H1, the later look
        one = [r for r in rows if r["unit"] == 1 and r["round"] == 0]
        self.assertEqual([(r["arm"], r["end"], r["reused"]) for r in one],
                         [("L", 10, True), ("H0", 10, True), ("H1", 20, False)])
        self.assertEqual(len({r["request"] for r in one}), 1)

    def test_a_request_without_an_answer_cannot_be_left_out(self) -> None:
        """Two departures and four units without an answer, one of them in both: five events in 200
        units, item 2 is missed. Without the last request of unit 198, and its arm called complete,
        the files agree with each other and item 2 would be met; the ledger has the request."""
        folder = synthetic(self.root / "run", null=200, injected=1, streams=2, open_loop=20,
                           set_="final", unanswered=(4, 5, 100, 198))
        item = evaluated(folder)["items"]["2"]
        self.assertEqual(item["verdict"], V.MISSED)
        self.assertEqual(verify(sealed(folder))["gate"]["2"], V.MISSED)

        def without(rows: List[Json]) -> List[Json]:
            return [r for r in rows if not (r["unit"] == 198 and r["answer"] is None)]

        def whole(rows: List[Json]) -> List[Json]:
            row = next(r for r in rows if (r["unit"], r["arm"]) == (198, "H1"))
            row["complete"] = True
            return rows

        def never(rows: List[Json]) -> List[Json]:
            next(r for r in whole(rows) if (r["unit"], r["arm"]) == (198, "H1"))["deviations"] = [9]
            return rows
        for change, reason in ((whole, "gives|give"), (never, "unit 198, request .*made as")):
            for name, edit in (("requests.jsonl", without), ("unit_arms.jsonl", change)):
                V.write_json(folder / name, edit(V.read_json(folder, name, True)), True)
            again = evaluated(folder)["items"]["2"]
            self.assertEqual(again["verdict"], V.MET)           # the evaluator reads the rows
            if change is never:                                 # the records of the episodes say it
                with self.assertRaisesRegex(I.IntegrityError, "198, H1: the episodes that give"):
                    verify(sealed(folder))
            with stated_triggers() if change is never else contextlib.nullcontext():
                with self.assertRaisesRegex(I.IntegrityError, reason):
                    verify(sealed(folder))

    def rows(self, change: Callable[[List[Json]], Any], reason: str,
             arms: Optional[Callable[[List[Json]], Any]] = None) -> None:
        """The raw rows changed, and everything after them made again: the live pass is as it was."""
        folder = self.copy(f"r{len(list(self.root.iterdir()))}")
        for name, edit in (("requests.jsonl", change), *(
                [("unit_arms.jsonl", arms)] if arms is not None else [])):
            rows = V.read_json(folder, name, True)
            edit(rows)
            V.write_json(folder / name, rows, True)
        evaluated(folder)
        if arms is not None:                                # the records of the episodes say it
            with self.assertRaisesRegex(I.IntegrityError, "the episodes that give a trigger"):
                verify(sealed(folder))
        with stated_triggers():
            with self.assertRaisesRegex(I.IntegrityError, reason):
                verify(sealed(folder))

    def test_rows_that_the_ledger_does_not_give(self) -> None:
        def of(rows: List[Json], unit: int, end: int, kind: str = "request") -> List[Json]:
            return [r for r in rows if (r["unit"], r["end"], r["kind"]) == (unit, end, kind)]

        def every(unit: int, end: int, kind: str = "request", **fields: Any
                  ) -> Callable[[List[Json]], None]:
            return lambda rows: [r.update(fields) for r in of(rows, unit, end, kind)] and None

        def other_sender(rows: List[Json]) -> None:
            same = of(rows, 0, 20)
            sent = next(r for r in same if not r["reused"])
            other = next(r for r in same if r["reused"])
            sent["attempts"], other["attempts"] = 0, sent["attempts"]
            sent["reused"], other["reused"] = True, False

        def earliest(rows: List[Json]) -> None:      # what the order of the looks would say
            same = [r for r in rows if r["unit"] == 1 and r["round"] == 0]
            for r in same:
                r["reused"], r["attempts"] = r["arm"] != "L", int(r["arm"] == "L")

        def another_unit(rows: List[Json]) -> None:
            for r, x in zip(of(rows, 3, 20), of(rows, 0, 20)):
                r["request"], r["answer"] = x["request"], x["answer"]

        def out(arm: str) -> Tuple[Callable[[List[Json]], Any], Callable[[List[Json]], Any]]:
            """An arm that reused a request says that it never made it, and had no trigger."""
            def rows_(rows: List[Json]) -> None:
                rows.remove(next(r for r in of(rows, 0, 20) if r["arm"] == arm))

            def arms(rows: List[Json]) -> None:
                next(r for r in rows if (r["unit"], r["arm"]) == (0, arm))["deviations"] = [9]
            return rows_, arms

        def more(rows: List[Json]) -> None:          # H1 of unit 7 asks nothing
            source = next(r for r in rows if r["arm"] == "H1" and r["end"] == 10)
            rows.append({**source, "unit": 7, "end": 20, "request": "7" * 64, "usable": True,
                         "reused": False, "attempts": 1})

        def trigger(rows: List[Json]) -> None:
            next(r for r in rows if (r["unit"], r["arm"]) == (7, "H1"))["deviations"] = [13]
        for name, (change, reason, *arms) in {
                "another answer": (every(0, 20, answer="0" * 64), "another outcome"),
                "an answer that is whole": (every(0, 10, usable=True), "another outcome"),
                "an answer that is cut": (every(3, 10, usable=False), "another outcome"),
                "another arm sent it": (other_sender, "another outcome"),
                "the earliest look sent it": (earliest, "another outcome"),
                "more attempts": (lambda rows: next(
                    r for r in of(rows, 0, 20) if not r["reused"]).update(attempts=2),
                                  "another outcome"),
                "another request": (every(0, 20, request="0" * 64), "made as|does not have it"),
                "of another unit": (another_unit, "made as|does not have it"),
                "a reuse left out": (*out("H0")[:1], "request .*made as", *out("H0")[1:]),
                "a request too many": (more, "does not have it", trigger)}.items():
            with self.subTest(name):
                self.rows(change, reason, *arms)

    def live(self, change: Callable[[Path], Any], reason: str) -> None:
        folder = self.copy(f"l{len(list(self.root.iterdir()))}")
        change(live_of(folder))
        with self.assertRaisesRegex(I.IntegrityError, reason):
            verify(folder)

    @staticmethod
    def lines(name: str, change: Callable[[List[Json]], Any], ended: bool = False
              ) -> Callable[[Path], None]:
        """A file of the live pass with its lines changed. `ended`: the end of the ledger names the
        answers as they then are."""
        def edit(place: Path) -> None:
            path = place / name
            rows = [json.loads(x) for x in path.read_bytes().splitlines()]
            rows = change(rows) or rows
            path.write_bytes(b"".join(DP.canonical(r) + b"\n" for r in rows))
            if ended:
                ledger = [json.loads(x) for x in (place / "ledger.jsonl").read_bytes().splitlines()]
                ledger[-1]["answers"][path.stem[5:]] = DP.sha256(path.read_bytes())
                (place / "ledger.jsonl").write_bytes(b"".join(
                    DP.canonical(r) + b"\n" for r in ledger))
        return edit

    def test_a_live_pass_that_is_not_what_16_4_gives(self) -> None:
        """Each file of the pass changed alone or with the others after it."""
        def header(**fields: Any) -> Callable[[Path], None]:
            def edit(place: Path) -> None:
                x = json.loads((place / "header.json").read_bytes())
                (place / "header.json").write_bytes(DP.canonical({**x, **fields}))
            return edit

        def spaced(place: Path) -> None:
            data = (place / "header.json").read_bytes()
            (place / "header.json").write_bytes(json.dumps(json.loads(data), indent=1).encode())

        def numbered(rows: List[Json]) -> List[Json]:
            return [{**r, "n": i} for i, r in enumerate(rows)]

        def event(kind: str, **fields: Any) -> Callable[[List[Json]], None]:
            return lambda rows: next(r for r in rows if r["event"] == kind).update(fields)

        def without(kind: str, last: bool = False) -> Callable[[List[Json]], List[Json]]:
            def change(rows: List[Json]) -> List[Json]:
                gone = [r for r in rows if r["event"] == kind][-1 if last else 0]
                return numbered([r for r in rows if r is not gone])
            return change

        def second_sent(rows: List[Json]) -> List[Json]:       # one request less, with its end
            at = next(i for i, r in enumerate(rows) if r["event"] == "sent" and i)
            return numbered(rows[:at] + rows[at + 2:])

        def a_fourth_pause(rows: List[Json]) -> List[Json]:
            return numbered([r if r["event"] != "ended" else {
                "event": "pause", "unit": rows[-2]["unit"], "arm": "L", "pause": 4,
                "request": rows[-2].get("request", "")} for r in rows])

        def answer(**fields: Any) -> Callable[[List[Json]], None]:
            return lambda rows: rows[-1].update(fields)
        ledger, unit = partial(self.lines, "ledger.jsonl"), partial(self.lines,
                                                                    "answers/unit_0.jsonl")
        for name, (change, reason) in {
                "no header": (lambda x: (x / "header.json").unlink(), "live pass is not in"),
                "no ledger": (lambda x: (x / "ledger.jsonl").unlink(), "live pass is not in"),
                "another protocol": (header(protocol="0" * 64), "of another run, other code or another budget"),
                "other code": (header(code="0" * 64), "of another run, other code or another budget"),
                "no authorization": (header(authorization=None), "of another run, other code or another budget"),
                "other ceilings": (header(ceilings={}), "of another run, other code or another budget"),
                "more in the header": (header(more=1), "of another run, other code or another budget"),
                "a header in another form": (spaced, "of another run, other code or another budget"),
                "another model": (header(**{"asked with": {"model": "x"}}), "ledger, line 0"),
                "a file more": (lambda x: (x / "note").write_bytes(b""), "other files"),
                "a unit more": (lambda x: (x / "answers/unit_99.jsonl").write_bytes(b""),
                                "other files"),
                "a unit less": (lambda x: (x / "answers/unit_0.jsonl").unlink(), "other files"),
                "not ended": (ledger(without("ended")), "has not ended"),
                "on after its end": (ledger(lambda rows: [*rows, {
                    "event": "resumed", "n": len(rows)}]), "after the end"),
                "a line lost": (ledger(lambda rows: rows[:3] + rows[4:]), "a line is missing"),
                "a request lost": (ledger(second_sent), "other budgets than|does not give|not made"),
                "a reuse lost": (ledger(without("shared")), "made as"),
                "a pause lost": (ledger(without("pause")), "without its pause"),
                "a pause too many": (ledger(a_fourth_pause), "does not give|without its pause"),
                "a pause that goes on": (ledger(without("resumed")), "does not give|end of no"),
                "another run": (ledger(event("sent", run="0" * 64)), "does not give"),
                "a budget left": (ledger(event("sent", left={
                    "rounds": 2, "requests": 5_375, "attempts": 16_134, "US dollars": "9000"})),
                                  "other budgets than"),
                "fewer attempts": (ledger(event("cycle", attempts=0)), "the end of another cycle"),
                "attempts of an interruption": (ledger(event("cycle", interrupted=True)),
                                                "the end of another cycle"),
                "fewer tokens": (ledger(event("cycle", tokens=[1, 1])), "other budgets than"),
                "a defect": (ledger(lambda rows: numbered([*rows[:-1], {
                    "event": "stopped", "reason": "defect"}, rows[-1]])), "'defect'"),
                "an answer changed": (unit(answer(answer="x")), "not what it was at the end"),
                "an answer changed, and the end": (unit(answer(answer="x"), True),
                                                   "another outcome"),
                "no answer, and the end": (unit(answer(answer=None), True),
                                           "the ledger and the answer differ"),
                "other tokens, and the end": (unit(answer(tokens=[1, 1]), True),
                                              "the ledger and the answer differ"),
                "tokens that are no numbers of them, and the end": (unit(
                    lambda rows: rows[-1].update(tokens=[7.0, rows[-1]["tokens"][1]]), True),
                                                                    "no usage of tokens"),
                "a cut answer, and the end": (unit(answer(cut=True), True), "another outcome"),
                "a length, and the end": (unit(answer(finish="length"), True), "another outcome"),
                "another number of cycles, and the end": (unit(answer(cycles=2), True),
                                                          "the ledger and the answer differ"),
                "other attempts, and the end": (unit(lambda rows: rows[-1].update(
                    attempts=rows[-1]["attempts"] * 2), True), "the ledger and the answer differ"),
                "sent by another, and the end": (unit(answer(end=10), True),
                                                 "the ledger and the answer differ"),
                "of another model, and the end": (unit(answer(model="x"), True), "not of this"),
                "of another unit, and the end": (unit(answer(unit=3), True), "not of this"),
                "twice, and the end": (unit(lambda rows: [*rows, rows[-1]], True), "not of this"),
                "one lost, and the end": (unit(lambda rows: rows[:-1], True),
                                          "not of the same requests")}.items():
            with self.subTest(name):
                self.live(change, reason)

    def test_the_tokens_and_the_money_of_the_last_cycles(self) -> None:
        """The last answered cycle of the whole pass, after which nothing is sent that a check
        before a request could refuse; and a stop in the place of the end, or before it."""
        budget = json.loads((live_of(self.whole) / "header.json").read_bytes())["authorization"]
        prompt, completion, template = (budget[f"{k} tokens of an attempt at most"]
                                        for k in ("prompt", "completion", "template"))
        rows = [json.loads(x) for x in (live_of(self.whole) / "ledger.jsonl").read_bytes(
            ).splitlines()]
        at = max(n for n, e in enumerate(rows) if e["event"] == "cycle" and e["ok"])
        size = next(e["bytes"] for e in rows if e["event"] == "sent"
                    and e["request"] == rows[at]["request"])
        ledger = partial(self.lines, "ledger.jsonl")
        for tokens, reason in (
                ([size + template + 1, 5], "in tokens of the bytes$"),
                ([prompt + 1, 5], "in prompt tokens and tokens of the bytes$"),
                ([7, completion + 1], "in completion tokens$"),
                ([None, completion + 1], "in completion tokens$"),
                ([7, 450_000_000], "in completion tokens and US dollars$"),
                ([-900_000, 5], "no usage"), ([True, 5], "no usage"), ([7, 5.0], "no usage"),
                ([7, 5, 5], "no usage"), ([7], "no usage"), ("75", "no usage"),
                (None, "no usage")):
            with self.subTest(tokens=tokens):
                self.live(ledger(lambda rows: rows[at].update(tokens=tokens)),
                          f"line {at}: .*{reason}" if reason.startswith("in") else reason)
        self.live(ledger(lambda rows: next(
            e for e in rows if e["event"] == "sent").update(bytes=prompt - template + 1)),
            "line 0: .* bytes, which can be more tokens than approved")
        for reason in ("ceiling", "defect"):
            stop = {"event": "stopped", "reason": reason, "n": len(rows) - 1}
            for after in ([], [{**rows[-1], "n": len(rows)}]):
                with self.subTest(reason, ended=bool(after)):
                    self.live(ledger(lambda rows: [*rows[:-1], stop, *after]),
                              f"line {len(rows) - 1}: 'stopped', '{reason}': a pass that was st")

    def test_the_budget_is_the_approved_one(self) -> None:
        """A pass within its ceilings; one whose money or requests do not reach is refused, also
        when the pass itself was made with them. The approval is of this protocol and folder."""
        folder = self.copy()
        verify(folder)
        approved = json.loads(beside(folder, "approved").read_bytes())
        entry = approved["live"]["final"]
        for change, reason in (
                ({"US dollars at most": "8999"}, "of another run, other code or another budget"),
                ({"approval": "test-2"}, "of another run, other code or another budget"),
                ({"protocol": "0" * 64}, "another protocol or folder"),
                ({"folder": "elsewhere"}, "another protocol or folder"),
                ({"logical requests": 10}, "are not those of 16.4"),
                ({"pauses": 4, "provider attempts": 16_140}, "are not those of 16.4"),
                ({"US dollars at most": 9000}, "other entries"), ({"x": 1}, "other entries"),
                ({"template tokens of an attempt at most": 501}, "of another run, other code or another budget"),
                ({"template tokens of an attempt at most": 0}, "are not those of 16.4"),
                ({"template tokens of an attempt at most": 24_000}, "are not those of 16.4"),
                ({"template tokens of an attempt at most": 500.0}, "other entries")):
            beside(folder, "approved").write_bytes(DP.canonical({
                **approved, "live": {"final": {**entry, **change}}}) + b"\n")
            with self.subTest(change=change), self.assertRaisesRegex(I.IntegrityError, reason):
                verify(folder)
        for live in ({}, {"validation": entry}):
            beside(folder, "approved").write_bytes(DP.canonical({**approved, "live": live}) + b"\n")
            with self.assertRaisesRegex(I.IntegrityError, "no live budget is approved|without an"):
                verify(folder)
        with self.assertRaises(R.CeilingReached):
            live_pass(folder, {"US dollars at most": "10"})
        live_pass(folder, {"folder": "elsewhere"})              # approved and sent, elsewhere
        with self.assertRaisesRegex(I.IntegrityError, "another protocol or folder"):
            verify(folder)

    def test_a_ledger_past_the_money(self) -> None:
        """Written by hand, since the runner does not send it: the budgets left are what the prices
        give, and the last request does not fit."""
        place = live_of(self.copy())
        lines = [json.loads(x) for x in (place / "ledger.jsonl").read_bytes().splitlines()]
        header = json.loads((place / "header.json").read_bytes())
        budget, run = header["authorization"], DP.sha256((place / "header.json").read_bytes())
        _, _, spent = I.spending(lines, run, budget)
        last = min(F(e["left"]["US dollars"]) for e in lines if e["event"] == "sent")
        for limit, fits in ((F(9000) - last, True), (F(9000) - last - F(1, 10 ** 6), False)):
            for e in lines:
                if e["event"] == "sent":
                    e["left"]["US dollars"] = str(F(e["left"]["US dollars"]) + limit - F(
                        budget["US dollars at most"]))
            budget = {**budget, "US dollars at most": str(limit)}
            if fits:
                self.assertEqual(I.spending(lines, run, budget)[2], spent)
            else:
                with self.assertRaisesRegex(I.IntegrityError, "other budgets than"):
                    I.spending(lines, run, budget)


# ── what is refused ─────────────────────────────────────────────────────────────────────────
class TestRefusals(Case):

    @classmethod
    def setUpClass(cls) -> None:
        held = tempfile.TemporaryDirectory()
        cls.addClassCleanup(held.cleanup)
        cls.whole = synthetic(Path(held.name) / "run", null=6, injected=2, streams=5,
                              open_loop=20)
        evaluated(cls.whole)
        sealed(cls.whole)

    def copy(self, name: str = "copy") -> Path:
        folder = self.root / name
        shutil.copytree(self.whole, folder)
        return folder

    def test_the_run_is_accepted(self) -> None:
        report = verify(self.copy())
        self.assertEqual(report["files"], 14)
        self.assertEqual(report["code"], {"commit": "a" * 40, "at hand": False})
        items = json.loads((self.whole / "results.json").read_bytes())["items"]
        self.assertEqual({items[i]["verdict"] for i in "1234"}, {V.NOT_EVALUABLE})

    def test_the_looks_after_an_event_look(self) -> None:
        """The look that an event brought is not after itself, in both readings of the raw files."""
        folder = self.copy()
        rows = V.read_json(folder, "unit_arms.jsonl", True)
        row = next(x for x in rows if x["arm"] == "S1")
        ends = [k["end"] for k in row["looks"]]
        row["looks"].insert(1, {"end": 15, "failed": "x", "stage": "solve", "status": "consistent",
                                "decided": {"head": "", "events": [], "documents": []},
                                "sequence": row["looks"][0]["sequence"]})
        V.write_json(folder / "unit_arms.jsonl", rows, True)
        found = next(x for x in V.measure(V.RawRun.load(folder))[0]
                     if (x["unit"], x["arm"]) == (row["unit"], "S1"))["looks"]
        self.assertEqual([(k["end"], k["after_event_look"]) for k in found],
                         [(ends[0], False), (15, False), *((e, True) for e in ends[1:])])
        verifier = I.Verifier(sealed(folder), stream, True, generator=generator)
        mine = verifier.measured()[row["unit"], "S1"]["looks"]
        self.assertEqual([k["after_event_look"] for k in mine],
                         [k["after_event_look"] for k in found])

    def test_a_changed_file(self) -> None:
        """Any byte of any file, a file too many, a file missing."""
        for name in I.RAW + I.EVALUATED:
            folder = self.copy(name)
            path = I.stored(folder, name)
            path.write_bytes(path.read_bytes()[:-1] + b" \n")
            with self.assertRaisesRegex(I.IntegrityError, "not the file of the manifest"):
                verify(folder)
            path.unlink()
            with self.assertRaisesRegex(I.IntegrityError, "manifests differ"):
                verify(folder)
        folder = self.copy()
        (folder / "more.json").write_bytes(b"{}\n")
        with self.assertRaisesRegex(I.IntegrityError, "more.json"):
            verify(folder)

    def test_the_code_of_a_run(self) -> None:
        """A.11, 7 and 8. What a run says of its code is what its source gives, and the source is all
        of the list in the tree that it names. Every manifest is written again."""
        files, zero = files_of(D.RUN_CODE), "0" * 64
        stated = V.read_json(self.whole, I.IMPLEMENTATION, False)

        def refused(folder: Path, reason: str) -> None:
            with self.assertRaisesRegex(I.IntegrityError, reason):
                verify(sealed(folder))
        for n, (fields, reason) in enumerate((
                ({"code": {**stated["code"], "pomdp/*.py": zero}}, "not that of its source"),
                ({"code": {p: x for p, x in stated["code"].items() if p != "pomdp/*.py"}},
                 "not that of its source"),
                ({"commit": "b" * 40}, "names another source"), ({"commit": None}, "another source"),
                ({"tree": "b" * 40}, "names another source"), ({"source": zero}, "another source"),
                ({"python": ""}, "in another form"), ({"numpy": None}, "in another form"),
                ({"python": 3}, "in another form"),
                ({"format": "x"}, "in another form"), ({"more": 1}, "in another form"))):
            folder = self.copy(f"stated {n}")
            V.write_json(folder / I.IMPLEMENTATION, {**stated, **fields}, False)
            with self.subTest(fields=list(fields)):
                refused(folder, reason)
        # a source that agrees with what is stated, and is not all of the code of its commit
        fewer = {p: text for p, text in files.items() if p != "pomdp/session.py"}
        for n, (source, reason) in enumerate((
                (snapshot(fewer, more=("pomdp/session.py",)), "other files than its tree"),
                ({**snapshot(files), "tree": "b" * 40}, "the tree of the root"),
                ({**snapshot(files), "commit": R.git("rev-parse", "HEAD").decode().strip()},
                 "not that of the commit it names"))):
            folder, packed = self.copy(f"source {n}"), DP.canonical(source) + b"\n"
            (folder / f"{I.SOURCE}.gz").write_bytes(gzip.compress(packed, mtime=0))
            text = source["files"]
            V.write_json(folder / I.IMPLEMENTATION, {
                **stated, "commit": source["commit"], "tree": source["tree"],
                "source": DP.sha256(packed), "code": {p: DP.sha256(DP.canonical([
                    [path, DP.sha256(text[path].encode())] for path in sorted(
                        text, key=lambda path: path.split("/")) if D.in_code(path, [p])]))
                    for p in D.RUN_CODE}}, False)
            with self.subTest(reason):
                refused(folder, reason)
        # a run on code that is not committed is a fixture, and no more
        folder = coded(self.copy("no commit"), snapshot(files, None))
        self.assertEqual(verify(sealed(folder))["code"], {"commit": None, "at hand": False})
        final = synthetic(self.root / "final", null=2, injected=1, streams=2, open_loop=20,
                          set_="final")
        coded(final)
        evaluated(final)
        verify(sealed(final))
        coded(final, snapshot(files, None))
        refused(final, "of no commit")

    def changed(self, name: str, change: Callable[[List[Any]], Any], reason: str) -> None:
        """A file changed and the manifest written again: the content itself is refused."""
        folder = self.copy(f"c{len(list(self.root.iterdir()))}")
        lines = name.endswith("l")
        rows = V.read_json(folder, name, lines)
        rows = rows if lines else [rows]
        change(rows)
        V.write_json(folder / name, rows if lines else rows[0], lines)
        with self.assertRaisesRegex(I.IntegrityError, reason):
            verify(sealed(folder))

    def test_every_value_of_the_results(self) -> None:
        """Each value of `results.json` changed alone, and each field left out: all are found."""
        verifier = I.Verifier(self.copy(), stream, True, generator=generator)
        verifier.verify()
        mine, better = verifier.measured(), verifier.predicted()
        whole = json.loads((self.whole / "results.json").read_bytes())
        found = ps = 0

        def refused(results: Json, path: Tuple[Any, ...]) -> None:
            V.write_json(verifier.folder / "results.json", results, False)
            with self.assertRaises(I.IntegrityError, msg=path), I.well_formed():
                verifier.check_results(mine, better)
        for path, value in self.values(whole):
            results = json.loads(json.dumps(whole))
            *above, last = path
            at = results
            for k in above:
                at = at[k]
            at[last] = (0.5 if value is None else value + 1 if isinstance(value, int)
                        else value + 0.01 if isinstance(value, float) else "1" + value)
            refused(results, path)
            if last == "p" and value is not None:       # one resample more
                at[last] = str(F(value) + F(1, 10_000))
                refused(results, path)
                ps += 1
            if isinstance(at, dict):
                del at[last]
                refused(results, path)
            found += 1
        self.assertGreater(found, 600)
        self.assertGreater(ps, 3)

    def values(self, x: Any, path: Tuple[Any, ...] = ()) -> Iterable[Tuple[Tuple[Any, ...], Any]]:
        if isinstance(x, (dict, list)):
            for k, below in x.items() if isinstance(x, dict) else enumerate(x):
                yield from self.values(below, (*path, k))
        else:
            yield path, x

    def test_changed_metrics(self) -> None:
        def look(key: str, value: Any) -> Callable[[List[Any]], None]:
            def change(rows: List[Any]) -> None:
                x = next(r for r in rows if r["arm"] == "S1" and r["start"] == "e00")
                self.assertNotEqual(x["looks"][-1][key], value)
                x["looks"][-1][key] = value
            return change
        for key, value in (("recovered", None), ("incorrect", 9), ("introduced", 9),
                           ("inherited", 9),
                           ("distance", 99), ("extra", 9), ("return", "1/3")):
            self.changed("metrics.jsonl", look(key, value), "measures at the looks")
        for key, value in (("horizon_return", "1/3"), ("follow_up", 99), ("changed", None),
                           ("restricted_time", 1), ("relapses", [1]), ("first_recovery", 1),
                           ("start_incorrect", 9), ("cleared", 99), ("failed_looks", 9),
                           ("event_looks", 9), ("contradicted", None),
                           ("ever_introduced", None)):
            def change(rows: List[Any]) -> None:
                x = next(r for r in rows if r["arm"] == "S1" and r["start"] == "e00")
                self.assertNotEqual(x[key], value)
                x[key] = value
            self.changed("metrics.jsonl", change, "differ|return|follow-up")

        def better(rows: List[Any]) -> None:
            rows[-1]["better"] = -1 if rows[-1]["better"] == 1 else 1
        self.changed("held_out_metrics.jsonl", better, "held-out comparison")
        # one row for a unit, with two means and nothing else (a second row was not looked at)
        for change, reason in (
                (lambda rows: rows.append(dict(rows[-1])), "or one twice"),
                (lambda rows: rows.insert(0, {**rows[0], "better": -rows[0]["better"]}),
                 "or one twice"),
                (lambda rows: rows.reverse(), "or one twice"),
                (lambda rows: rows.pop(), "or one twice"),
                (lambda rows: rows[2]["log_mean"].append(0.5), "held-out comparison"),
                (lambda rows: rows[2]["log_mean"].pop(), "held-out comparison"),
                (lambda rows: rows[2].update(more=1), "held-out comparison")):
            self.changed("held_out_metrics.jsonl", change, reason)

    def test_changed_raw_files(self) -> None:
        """The raw files are the ground of the rest: a change of one of them is found by the
        chain, by the registered counts, or because the metrics no longer follow."""
        def arm(rows: List[Any], name: str = "S1") -> Json:
            return next(r for r in rows if r["arm"] == name and r["unit"] > 6)

        def alone(rows: List[Any]) -> None:         # another arm has the same model and seeds
            attempts(arm(rows)["evaluations"][-1], (0, "ddddddd"))

        def trace(rows: List[Any]) -> None:
            one = arm(rows)
            for r in rows:
                for e, mine in zip(r["evaluations"], one["evaluations"]):
                    if e is not mine and r["unit"] == one["unit"] and all(
                            e[k] == mine[k] for k in ("first", "tables", "policy")):
                        attempts(e, (0, "ddddddd"))
            for e in one["evaluations"]:
                attempts(e, (0, "ddddddd"))

        def other_attempts(rows: List[Any]) -> None:    # and no line that goes with them
            arm(rows)["evaluations"][-1]["traces"][0] = "ddddddd"

        def count(rows: List[Any]) -> None:
            arm(rows)["evaluations"][-1]["traces"].pop()

        def seeds(rows: List[Any]) -> None:
            arm(rows)["evaluations"][0]["first"] = 100

        def look(rows: List[Any]) -> None:
            arm(rows)["looks"].pop(0)

        written = V.read_json(self.whole, "records.jsonl", True)

        def evidence(rows: List[Any]) -> None:
            arm(rows)["evidence"][-1][-1][1] += 1           # one more step record

        def exchanged(rows: List[Any]) -> None:             # as many steps, and one is another
            part = arm(rows)["evidence"][-1]
            still = [x for x in part if written[x[0]][0] == "step"
                     and written[x[0]][1] == written[x[0]][3] and x[1] > 1]
            still[0][1] += 1
            still[1][1] -= 1

        def followed(rows: List[Any]) -> None:
            """One more shake that freed nothing, with its line and its sum: the posterior moves."""
            x = arm(rows)
            part = x["evidence"][-1]
            next(y for y in part if written[y[0]][0] == "step" and written[y[0]][2].startswith(
                "ClearJam") and written[y[0]][1] == written[y[0]][3])[1] += 1
            x["sums"][-1] = total([[written[i], n] for i, n in part])
            words = x["tally"]["lines"].split(" ")
            made = [int(n) for n in words[-1][1:].split(".")]
            words[-1] = words[-1][0] + ".".join(str(n + 1) for n in made)
            x["tally"] = lined(words)

        def initial(rows: List[Any]) -> None:
            arm(rows)["evidence"][0].pop(0)     # sorted: the initial records come first

        def moved(rows: List[Any]) -> None:     # the same evidence, and none of it at the first look
            x = arm(rows)["evidence"]
            x[:] = [[], [[i, n] for part in x for i, n in part]]

        def fewer(rows: List[Any]) -> None:
            arm(rows)["episodes"][0][3] -= 1

        def negative(rows: List[Any]) -> None:
            x = arm(rows)["episodes"]
            x.append([*x[-1][:3], -1])          # the sum is what it was
            x[0][3] += 1

        def none(rows: List[Any]) -> None:
            x = arm(rows)["episodes"]
            x.append([*x[-1][:3], 0])

        def shorter(rows: List[Any]) -> None:
            arm(rows)["episodes"][0][3] -= 1

        def longer(rows: List[Any]) -> None:
            arm(rows)["episodes"][-1][3] += 1

        def unlearned(rows: List[Any]) -> None:
            arm(rows).update(looks=[], episodes=[], evidence=[])

        def learned(rows: List[Any]) -> None:
            arm(rows, "START")["looks"] = arm(rows)["looks"]

        def dropped(rows: List[Any]) -> None:
            rows.remove(arm(rows))

        def ran_elsewhere(rows: List[Any]) -> None:
            arm(rows)["episodes"][1][1] = "0" * 64

        def unordered(rows: List[Any]) -> None:
            arm(rows)["looks"].reverse()

        def between(rows: List[Any]) -> None:
            arm(rows)["looks"].insert(1, {"end": 15, "failed": "x", "sequence": 2})

        def beyond(rows: List[Any]) -> None:
            arm(rows)["looks"].append({"end": 30, "failed": "x", "sequence": 3})

        def real(rows: List[Any]) -> None:
            arm(rows)["episodes"][0][3] = float(arm(rows)["episodes"][0][3])

        def there_twice(rows: List[Any]) -> None:
            rows.append(arm(rows))

        def evaluated_twice(rows: List[Any]) -> None:
            arm(rows)["evaluations"].insert(0, arm(rows)["evaluations"][0])
        for change, reason in (
                (trace, "measures at the looks"), (alone, "two outcomes"),
                (other_attempts, "attempts in its line"), (count, "evaluation episodes"),
                (seeds, "other seeds"), (look, "scheduled look"),
                (evidence, "steps, and its episodes completed"),
                (exchanged, "other records than its episodes had"), (followed, "posterior mean"),
                (initial, "its evidence is of"), (moved, "its evidence is of 0 episodes"),
                (fewer, "episodes"),
                (negative, "not positive"), (none, "not positive"),
                (shorter, "S1: 19 episodes"), (longer, "S1: 21 episodes"),
                (unlearned, "scheduled look"), (learned, "never learns"),
                (dropped, "units or arms differ"), (ran_elsewhere, "item 10"),
                (unordered, "looks"), (between, "looks"), (beyond, "looks"),
                (real, "not positive"), (there_twice, "there twice"),
                (evaluated_twice, "evaluation episodes")):
            with self.subTest(change.__name__):
                self.changed("unit_arms.jsonl", change, reason)

        def values_(rows: List[Any]) -> None:
            arm(rows)["record"]["values"]["parameters"][0]["value"] = "1/7"

        def event(rows: List[Any]) -> None:
            next(r for r in rows if len(r["bodies"]) == 2)["bodies"].pop(0)

        def hidden(rows: List[Any]) -> None:
            x = next(r for r in rows if len(r["bodies"]) == 2)["bodies"]
            x[0] = DP.sha256(DP.canonical(x[0]))

        def receipt(rows: List[Any]) -> None:
            next(r for r in rows if len(r["bodies"]) == 2)["receipt"]["root"] = "0" * 64

        def another(rows: List[Any]) -> None:
            x = [r for r in rows if r["arm"] == "S1" and r["unit"] > 6]
            x[1]["record"]["document"] = x[0]["record"]["lineage"]

        def last(rows: List[Any]) -> None:
            rows.remove([r for r in rows if r["arm"] == "S1"][-1])
        for change, reason in (
                (values_, "not the one received"), (event, "other events"),
                (hidden, "by its digest"), (receipt, "another root|does not follow"),
                (another, "not the one received"), (last, "deployment")):
            with self.subTest(change.__name__):
                self.changed("deployments.jsonl", change, reason)

        def text(rows: List[Any]) -> None:
            next(r for r in rows if "problem" in r["text"])["text"]["problem"]["discount"] = "1/2"
        self.changed("texts.jsonl", text, "is another one")

        self.changed("held_out.jsonl", lambda rows: rows.pop(), "held-out set")

        def held_fewer(rows: List[Any]) -> None:
            rows[0]["records"][0][1] -= 1       # sorted: the initial records come first
        self.changed("held_out.jsonl", held_fewer, "its evidence is of 29 episodes")

        def lost(primitive: int, kind: str = "B", began: Any = False
                 ) -> Callable[[List[Any]], None]:
            """The episode at 3 as one of which nothing was recorded."""
            def change(rows: List[Any]) -> None:
                counts = {i: n for i, n in rows[0]["records"]}
                for record in sequences(100 + rows[0]["unit"] % 5, 30)[3]:
                    counts[written.index(V.record_json(record))] -= 1
                rows[0]["records"] = [[i, n] for i, n in counts.items() if n]
                rows[0]["sum"] = total([[written[i], n] for i, n in counts.items()])
                words = rows[0]["tally"]["lines"].split(" ")
                words[3] = f"f0.0.{primitive}"
                rows[0]["tally"] = lined(words, {
                    "episode": 3, "end": "faulted", "reason": "x", "primitive": primitive,
                    "limit": False, "hidden": kind == "B", "began": began, "class": kind})
            return change
        # a fault of class B at the reset alone can cost an episode the record of its start, and it
        # is one that says so
        self.changed("held_out.jsonl", lost(0), "another held-out comparison")
        self.changed("held_out.jsonl", lost(0, began=True), "its evidence is of 29 episodes")
        for bad in (lost(5), lost(0, "A"), lost(0, began=None), lost(0, began=0)):
            self.changed("held_out.jsonl", bad, "the episode 3")

        def unit(rows: List[Any]) -> None:
            rows[0]["units"].pop()
        self.changed("protocol.json", unit, "units or arms differ")
        self.changed("protocol.json", lambda rows: rows[0]["units"].append(rows[0]["units"][0]),
                     "there twice")
        self.changed("open_loop.jsonl", lambda rows: rows.pop(), "open-loop units differ")
        self.changed("protocol.json", lambda rows: rows[0].update(settings="0" * 64),
                     "other solver settings than the run's")
        self.changed("open_loop.jsonl", lambda rows: rows.append(rows.pop(0)) or rows.__setitem__(
            0, rows[-1]), "open-loop units differ")

        def loop(rows: List[Any]) -> None:              # two arms change places
            for r in rows:
                r["arm"] = {"S1": "S0", "S0": "S1"}[r["arm"]]
        self.changed("open_loop.jsonl", loop, "as a change|of the kind")

        def loops(rows: List[Any]) -> None:             # a unit without an event gets one
            x = next(r for r in rows if r["arm"] == "S1" and not r["changes"] and not r["refused"])
            x["changes"] = [body(log(("true", "true", "wrong"))[1][0])]
            x["heads"][1][1] = held(("true", "wrong"), 1).sha256
        self.changed("open_loop.jsonl", loops, "item 3")

    def test_changed_requests(self) -> None:
        """Decision 16.4 in the rows of the requests, and the flag of a unit against them."""
        def of(rows: List[Any], unit: int) -> List[Json]:
            return [r for r in rows if (r["unit"], r["arm"]) == (unit, "H1")]

        def put(i: int, **fields: Any) -> Callable[[List[Any]], None]:
            return lambda rows: of(rows, 0)[i].update(fields)

        def dropped(rows: List[Any]) -> None:
            rows.remove(of(rows, 4)[-1])            # the one without an answer

        def another_arm(rows: List[Any]) -> None:
            rows.append(dict(of(rows, 0)[0], arm="S1"))

        def no_unit(rows: List[Any]) -> None:
            rows.append(dict(of(rows, 0)[0], unit=999))

        def twice(rows: List[Any]) -> None:
            rows.append(dict(of(rows, 0)[-1], round=2, end=20))

        def after(rows: List[Any]) -> None:
            of(rows, 4)[1].update(answer=None, attempts=6)

        def crossed(rows: List[Any]) -> None:       # the answer of another unit, taken again
            of(rows, 0)[0].update(reused=True, attempts=0)

        def many(rows: List[Any]) -> None:
            for r in rows:
                if r["round"] == 0 and r["kind"] == "request":
                    r["attempts"] = 4

        def untriggered(rows: List[Any]) -> None:   # no episode of unit 7 triggers a request
            rows.append(dict(of(rows, 0)[2], unit=7, round=0, request="0" * 64))
        for change, reason in (
                (dropped, "unit 4, H1: complete is False"), (another_arm, "asks nothing"),
                (no_unit, "no unit and arm"), (twice, "other rounds"),
                (after, "after one without an answer"), (crossed, "not one request"),
                (many, "4 second cycles|second cycles"),
                (put(0, attempts=7), "7 attempts"), (put(0, attempts=0), "0 attempts"),
                (put(1, round=1), "other rounds"), (put(1, kind="request"), "other rounds"),
                (put(2, round=2), "other rounds"), (put(2, end=10), "other rounds"),
                (put(2, end=15), "other rounds"), (put(1, end=20), "other rounds"),
                (put(0, answer=None), "complete is True"),
                (lambda rows: of(rows, 4)[-1].update(attempts=3), "given up after one"),
                (put(1, usable=1), "the form of a request"),
                (lambda rows: of(rows, 4)[-1].update(usable=True), "the form of a request"),
                (lambda rows: rows.remove(of(rows, 0)[1]), "and no revision"),
                (lambda rows: rows.remove(of(rows, 0)[2]), "asks at the looks"),
                (untriggered, r"unit 7, H1: asks at the looks \[20\], and .* give \[\]")):
            with self.subTest(reason):
                self.changed("requests.jsonl", change, reason)

        def flag(rows: List[Any]) -> None:
            next(r for r in rows if (r["unit"], r["arm"]) == (4, "H1"))["complete"] = True
        self.changed("unit_arms.jsonl", flag, "complete is True")

        def triggers(value: Any, arm: str = "H1") -> Callable[[List[Any]], None]:
            return lambda rows: next(r for r in rows if (r["unit"], r["arm"]) == (
                0, arm)).update(deviations=value)

        def status(rows: List[Any]) -> None:
            next(r for r in rows if (r["unit"], r["arm"]) == (0, "H1"))["looks"][1][
                "status"] = "refuted-unresolved"
        # H1 of unit 0 asks at 10 and at 20: a trigger that is not there, one that was not taken,
        # one of no episode, and none said; an arm that asks nothing says none
        for change, reason in (
                (triggers([9]), "give a trigger"),
                (triggers([19]), "give a trigger"), (triggers([]), "give a trigger"),
                (triggers([10, 9]), "give a trigger"), (triggers([9, 9, 15]), "give a trigger"),
                (triggers([9, 20]), "give a trigger"), (triggers([-1, 9]), "give a trigger"),
                (triggers([9, True]), "give a trigger"),
                (triggers(None), "the triggers of H1"), (triggers([], "S1"), "the triggers of S1"),
                (status, "status")):
            with self.subTest(reason):
                self.changed("unit_arms.jsonl", change, reason)
        # three arms of a unit that ask the same get one answer, and an arm has three rounds
        rows = [dict(asked(0, a, 10, reused=a != "H1"), unit=0, arm=a) for a in ("H1", "L", "H0")]
        self.requests(rows, None)
        self.requests([dict(r, reused=False, attempts=1) for r in rows], "not one request")
        self.requests([rows[0], dict(rows[1], answer="0" * 64)], "not one request")
        late = dict(asked(0, "L", 20), unit=0, arm="L", request=rows[0]["request"],
                    answer=rows[0]["answer"])           # the first look at it is the one that asks
        self.requests([rows[0], dict(late, reused=True, attempts=0)], None)
        # which look sent it is for the ledger to say, and not for the order of the looks
        self.requests([dict(rows[0], reused=True, attempts=0), late], None)
        gone = dict(asked(0, "H1", 10, answered=False, attempts=I.CYCLE), unit=0, arm="H1")
        self.requests([gone], "given up after one", False)
        for n, refused in ((1, "1 attempts"), (2, "2 attempts"), (4, "4 attempts"),
                           (5, "5 attempts"), (6, None), (7, "7 attempts"), (0, "0 attempts")):
            self.requests([dict(gone, attempts=n)], refused, False)
        for count, refused in ((3, None), (4, "4 second cycles")):      # three pauses in a run
            with mock.patch.object(I, "ROUNDS", 4):
                self.requests([dict(asked(u, "H1", 10), unit=0, arm="H1", attempts=4,
                                    end=10 * (u + 1), round=u) for u in range(count)], refused)
        with mock.patch.object(I, "SECOND_CYCLES", 0):
            self.requests([gone], None, False)
        self.requests([dict(rows[0], attempts=1), dict(rows[1], attempts=1)], "not one request")
        four = [dict(asked(0, "H1", e, k), unit=0, arm="H1") for k, e in enumerate((10, 20, 30, 40))]
        self.requests(four[:3], None)
        self.requests(four, "other rounds")
        with mock.patch.object(I, "MOST_REQUESTS", 2):
            self.requests(four[:2], None)
            self.requests(four[:3], "3 requests, 3 attempts")
        with mock.patch.object(I, "MOST_ATTEMPTS", 3):
            self.requests(four[:3], None)
            self.requests([dict(four[0], attempts=2), *four[1:3]], "3 requests, 4 attempts")

    def requests(self, rows: List[Json], refused: Optional[str], complete: bool = True) -> None:
        verifier = I.Verifier.__new__(I.Verifier)
        arms = list(dict.fromkeys(r["arm"] for r in rows))
        verifier.horizon = 40
        verifier.rows = {(0, a): {
            "complete": complete, "faults": [], "unit": 0, "arm": a, "episodes": [[1, "", "", 40]],
            "deviations": sorted({r["end"] - 1 for r in rows if r["arm"] == a}), "looks": [
                {"end": e, "status": "consistent"} for e in (10, 20, 30, 40)]} for a in arms}
        verifier.requests = {(0, a): [r for r in rows if r["arm"] == a] for a in arms}
        with stated_triggers():
            if refused is None:
                verifier.check_requests()
            else:
                with self.assertRaisesRegex(I.IntegrityError, refused):
                    verifier.check_requests()

    def test_changed_policies(self) -> None:
        """What the solver wrote of the files it read, against what a deployment names; and the
        policy files themselves, where they are given."""
        def bound(name: str) -> Callable[[List[Any]], None]:
            return lambda rows: rows[3]["bound"].update({name: "0" * 64})
        for name in ("tables_sha256", "planning_digest", "settings_sha256"):
            self.changed("policies.jsonl", bound(name), "solved from other files")
        self.changed("policies.jsonl", lambda rows: rows[3].update(bound=None), "other files")
        self.changed("policies.jsonl", lambda rows: rows[3].update(kind="test-qmdp"), "its kind")
        self.changed("policies.jsonl", lambda rows: rows.pop(), "other policies")
        self.changed("policies.jsonl", lambda rows: rows.append(rows[0]), "there twice")
        folder = self.copy()
        files = policy_files(folder)
        named = [r["policy"] for r in V.read_json(folder, "policies.jsonl", True)]
        report = verify(folder, policies=files)
        self.assertEqual((report["policy files read"], report["policies"]), (len(named),) * 2)
        self.assertEqual(verify(folder)["policy files read"], 0)
        (files / named[5]).write_bytes(POLICIES[named[5]] + b" ")
        with self.assertRaisesRegex(I.IntegrityError, "its file says something else"):
            verify(folder, policies=files)
        # a row that agrees with its deployment and not with the file the solver wrote
        other = DP.canonical({"of": "another", "bound": json.loads(POLICIES[named[5]])["bound"]})
        (files / named[5]).write_bytes(other)
        with self.assertRaisesRegex(I.IntegrityError, "its file says something else"):
            verify(folder, policies=files)
        # a file with the right name that the solver wrote for other tables
        digest, mine = DP.sha256(other), {"tables_sha256": "a", "planning_digest": "b",
                                          "settings_sha256": "c"}
        (files / digest).write_bytes(other)
        verifier = I.Verifier.__new__(I.Verifier)
        verifier.files, verifier.chains = files, {(0, "P"): [{"record": {
            "policy_sha256": digest, "policy_kind": I.BOUND_POLICY, "tables_sha256": "a",
            "planning_digest": "b", "settings_digest": "c"}}]}
        verifier.policies = {digest: {"policy": digest, "kind": I.BOUND_POLICY, "bound": mine}}
        with self.assertRaisesRegex(I.IntegrityError, "its file says something else"):
            verifier.check_policies()
        verifier.files = None
        verifier.check_policies()

    def test_the_events_an_arm_can_make(self) -> None:
        """`Events` after nothing, after a change in effect and after one that was rolled back; with
        and without a class-B fault before the look. A head is here the numbers of the changes in
        effect; the record `against(n)` is impossible while the change n is in effect, `asks(n)`
        while fewer than n are."""
        def ops(*names: str) -> List[Json]:
            return [{"op": n} for n in names]

        def event(kind: str, number: int = 0, **fields: Any) -> Json:
            return {**TESTED, "kind": kind, "number": number, "look": number, "details": {},
                    "names": [], **fields}

        def head(log: Sequence[Json]) -> I.Head:
            now = [e["number"] for e in I.in_effect(log)]
            out = {e["number"] for e in I.in_effect(log)
                   if any(n not in now for _, n, _ in e["names"])}
            return json.dumps([n for n in now if n not in out]), [], frozenset(out)

        def possible(digest: str, record: Sequence[Any]) -> bool:
            now, ((name, (n,)),) = json.loads(digest), record[1]
            return len(now) >= int(n) if name == "asks" else int(n) not in now

        def initial(text: str) -> str:
            return json.dumps({"initial": text})
        T_, F1 = event("change"), event("change", category="F1", operations=ops(
            "add_parameter", "set_distribution"))
        F2 = event("change", category="F2", operations=ops("add_effect"))
        old = event("change", category="historical", operations=ops("remove_effect"))
        resting = event("change", 1, names=[["a case", 0, 0]])

        def status(name: str, number: int = 1, refers: int = 0, **details: Any) -> Json:
            return event("status", number, refers=refers, status=name, details=details)

        def r1(number: int = 1, refers: int = 0, *against: str) -> Json:
            return status("rolled back", number, refers, rule="R1",
                          against=[initial(x) for x in against or (f"against({refers})",)])
        forward = status("permanent", forward="20")
        away = event("withdrawal", 1, refers=0, category="W")

        def counts(*trials: Tuple[int, int]) -> Json:
            return status("permanent", 2, 1, trials=[
                {"parameter": "p", "identified": n, "ambiguous": 5, "excluded": x, "missing": 0}
                for n, x in trials])

        def with_(number: int, refers: int, cause: int, look: int = 2) -> Json:
            return {**status("withdrawn with another", number, refers, **{"with": cause}),
                    "look": look}
        third = [T_, r1(), event("change", 2)]       # a head that every record of the unit allows
        twelve = [{**T_, "number": n} for n in range(12)]
        none, late, no_reason = "not in effect", "after a fault", "without its reason"
        apart = "that it does not rest on"
        # arm, the log before, the event; refused in any case; refused after a fault
        cases = [
            ("S1", [], T_, "", "tested after"), ("S1", [], F1, "", ""), ("S1h", [], F2, "", ""),
            ("S1", [], event("change", operations=ops("narrow_case")), "", "tested after"),
            ("S1", [T_], {**F1, "number": 1}, "", ""),
            ("S1", third, {**F1, "number": 3}, "no record asks", ""),
            ("H1", third, {**F2, "number": 3}, "no record asks", ""),
            ("H1", third, event("change", 3), "", "tested after"),
            ("S1", twelve[:11], {**T_, "number": 11}, "", "tested after"),
            ("S1", twelve, {**T_, "number": 12}, "more than 12 changes", "tested after"),
            ("S1", twelve, event("change", 12), "", "tested after"),
            ("H1", [T_], forward, "", late), ("S1", [F1], forward, "", late),
            ("S1", [T_], status("permanent"), no_reason, late),
            ("S1", [T_], status("permanent", rule="R1"), no_reason, late),
            ("S1", [T_], status("permanent", forward="20", rule="R1"), no_reason, late),
            ("S1", [T_], {**forward, "look": 0}, "in the look that made it", ""),
            ("S1", [T_], r1(), "", ""), ("S1", [F1], r1(), "", ""), ("S1", [F2], r1(), "", ""),
            ("S1", [T_], {**r1(), "look": 0}, "in the look that made it", ""),
            ("S1", [T_], status("rolled back", rule="R1", against=[]), "no record against", ""),
            ("S1", [T_], r1(1, 0, "against(7)"), "no record against", ""),
            ("S1", [T_], r1(1, 0, "against(0)", "against(7)"), "no record against", ""),
            ("S1", [T_], r1(1, 0, "asks(2)"), "no record against", ""),
            ("S1", [T_], r1(1, 0, "other(0)"), "that the unit does not have", ""),
            ("S1", [T_], r1(1, 0, "against(0)", "other(0)"), "that the unit does not have", ""),
            ("S1", [T_], status("rolled back", rule="R2"), "", "reversed after"),
            ("S1", [F1], status("rolled back", rule="R2"), "that was not tested", "reversed after"),
            ("S1", [T_], status("rolled back", rule="R3"), "the status", ""),
            ("S1", [F1], away, "", "withdrawn after"), ("S1", [T_], away, "no relaxation", ""),
            ("S1", [F2], away, "no relaxation", ""), ("S0", [old], away, "no relaxation", ""),
            ("S1", [F1, r1()], event("withdrawal", 2, refers=0, category="W"), "no relaxation", ""),
            ("S1", [F1, away], event("withdrawal", 2, refers=0, category="W"), "no relaxation", ""),
            ("S1", [F1, event("change", 1)], event("withdrawal", 2, refers=0, category="W"),
             "while another change is provisional", "withdrawn after"),
            ("S1", [F1, event("change", 1), status("permanent", 2, 1, forward="20")],
             event("withdrawal", 3, refers=0, category="W"), "", "withdrawn after"),
            ("S1", [F1, away], status("rolled back", 2, 1, rule="R2"), "that was not tested", late),
            ("S1", [F1, away], counts((59, 0)), "", late),
            ("S1", [F1, away], counts((60, 0), (58, 0)), no_reason, late),
            ("S1", [F1, away], counts((200, 1)), no_reason, late),
            ("S1", [F1, away], counts(), no_reason, late),
            ("S0", [], old, "", ""), ("L", [], old, "", ""), ("H0", [], old, "", ""),
            ("S0-100", [], old, "", ""), ("S0", [old], status("permanent"), "the status", ""),
            ("S0", [old], {**r1(), "look": 0}, "the status", ""),
            ("S0", [old, status("permanent")], status("permanent", 2), "the status", ""),
            ("S0", [old, event("change", 1)], {**status("permanent", 2), "look": 1}, "the status", ""),
            ("S0", [old], {**status("permanent"), "look": 0}, "", ""),
            ("S0", [], T_, "as a change 'T'", ""), ("S1", [], old, "as a change 'historical'", ""),
            ("S1", [], event("change", category="F2"), "as a change 'F2'", ""),
            ("S1", [], event("change", operations=ops("add_effect")), "as a change 'T'", ""),
            ("S1", [], event("change", operations=ops("set_distribution")), "as a change 'T'", ""),
            ("H1", [], event("change", operations=ops("remove_case")), "as a change 'T'", ""),
            ("S1", [], event("change", operations=[]), "as a change 'T'", ""),
            ("S1", [], event("change", 1), "in the place of 0", ""),
            ("S1", [T_], event("change", 0), "in the place of 1", ""),
            ("S1", [], event("merge"), "of the kind 'merge'", ""),
            ("S1", [], status("permanent", 0, 7), none, ""),
            ("S1", [T_, forward], r1(2, 1), none, ""), ("S1", [T_, r1()], status("permanent", 2), none, ""),
            ("S1", [T_, forward], r1(2), "not provisional", ""),
            ("S1", [T_, forward], {**forward, "number": 2, "look": 2}, "not provisional", ""),
            ("S1", [T_], status("superseded"), "the status", ""),
            ("S1", [T_, resting, r1(2)], with_(3, 1, 0), "", ""),
            ("S1", [T_, resting, status("permanent", 2, 1, forward="20"), {**r1(3), "look": 2}],
             with_(4, 1, 0), "", ""),
            ("S1", [T_, event("change", 1), r1(2)], with_(3, 1, 0), apart, ""),
            ("S1", [T_, event("change", 1), status("permanent", 2, 1, forward="20"),
                    {**r1(3), "look": 2}], with_(4, 1, 0), apart, ""),
            ("S1", [T_, resting, r1(2)], with_(3, 1, 0, look=3), apart, ""),
            ("S1", [T_, resting], with_(2, 1, 0), apart, ""),
            ("S1", [T_, resting, r1(2)], with_(3, 1, 5), apart, ""),
            ("S1", [T_, resting, {**r1(2, 1), "look": 2}], with_(3, 0, 1), apart, ""),
            ("S0", [old, event("change", 1), r1(2)], with_(3, 1, 0), "the status", "")]
        cases += [(arm, [], T_, "changes nothing", "") for arm in ("P", "P-nx", "START", "T")]
        records = [json.loads(json.dumps(I.told(initial(x)))) for x in (
            "asks(1)", "against(0)", "against(1)")]
        for arm, before, e, always, closed in cases:
            for after_fault, reason in ((False, always), (True, closed or always)):
                with self.subTest(arm=arm, before=before, event=e, fault=after_fault):
                    events = I.Events(arm, head, possible, records)
                    events.log = list(before)
                    if reason:
                        with self.assertRaisesRegex(I.IntegrityError, reason):
                            events.add(e, after_fault, "here")
                    else:
                        events.add(e, after_fault, "here")
                        self.assertEqual(events.log, [*before, e])
        events.log = [T_, resting, r1(2)]
        with self.assertRaisesRegex(I.IntegrityError, "rests on one that is gone"):
            events.now("here")
        events.log.append(with_(3, 1, 0))
        self.assertEqual(events.now("here"), ("[]", []))
        historical = I.Events("S0", head, possible, records)
        historical.log = [old]
        with self.assertRaisesRegex(I.IntegrityError, "a historical change without its status"):
            historical.now("here")
        historical.log.append({**status("permanent"), "look": 0})
        self.assertEqual(historical.now("here"), ("[0]", []))
        # without the records of a unit (the open loop) only what a document says can be asked
        events = I.Events("S1", head, possible, None)
        for e in (T_, {**F2, "number": 1}, r1(2)):
            events.add(e, False, "here")

    def test_a_record_as_a_rollback_gives_it(self) -> None:
        """The text of every record of a unit is read back as the raw files have it."""
        told = {json.dumps(I.told(record_text(x)))
                for e in episodes(LOTS[0], 20) for x in (e.initial, *e.transitions)}
        self.assertEqual(told, {json.dumps(V.record_json(x)) for x in counted(LOTS[0], 20)})
        self.assertGreater(len(told), 10)
        self.assertEqual(I.told('{"initial":"{}"}'), ["initial", []])

    def test_the_source_of_a_change(self) -> None:
        """A change of a language model stands beside an answer of the look or of one before. A look
        that failed has a number too."""
        for arm, source, answered, refused in (       # a negative end: an answer that is not whole
                ("H1", "proposal", (-10,), "nobody proposed"),
                ("L", "sweep", (-10,), "without an answer"),
                ("S1", "sweep", (), ""), ("H1", "proposal", (10,), ""), ("H1", "sweep", (), ""),
                ("H1", "proposal", (), "nobody proposed"),
                ("H1", "proposal", (20,), "nobody proposed"),
                ("S1", "proposal", (10,), "nobody proposed"), ("L", "sweep", (10,), ""),
                ("L", "sweep", (20,), "without an answer"), ("L", "sweep", (), "without an answer"),
                ("H0", "sweep", (), "")):
            verifier = I.Verifier.__new__(I.Verifier)
            old = arm in I.HISTORICAL
            e = dict(HISTORICAL if old else TESTED, look=1,
                     details={"entries": [{"source": source}]})
            verifier.horizon, verifier.texts, verifier._replayed = 20, {}, {}
            verifier._documents, verifier._models, verifier.records = {}, {}, []
            head = held(("true", "wrong"), 0, old).sha256
            verifier.rows = {(0, arm): {"faults": [], "evidence": [[], []], "looks": [
                {"end": 5, "sequence": 1, "failed": "a solve", "status": "consistent",
                 "decided": {"head": head, "events": [], "documents": []}},
                {"end": 10, "sequence": 2, "failed": None, "status": "consistent"}]}}
            verifier.requests = {(0, arm): [{"end": abs(n), "answer": "a", "usable": n > 0}
                                                 for n in answered]}
            verifier.chains = {(0, arm): []}
            status = [body(log(("true", "wrong"), True)[0][1], look=1)] if old else []
            for i, bodies in enumerate(([], [e, *status])):
                x = held(("true", "wrong"), i, old)
                lineage = DP.canonical(x.to_json())
                verifier.texts.update({x.sha256: json.loads(x.text),
                                       DP.sha256(lineage): json.loads(lineage)})
                verifier.chains[0, arm].append({
                    "receipt": {"sequence": i + 1}, "bodies": bodies,
                    "record": {"document": x.sha256, "lineage": DP.sha256(lineage)}})
            with self.subTest(arm=arm, source=source, answered=answered):
                if refused:
                    with self.assertRaisesRegex(I.IntegrityError, refused):
                        verifier.check_changes()
                else:
                    verifier.check_changes()

    def rechained(self, unit: int, arm: str, change: Callable[[List[Json], Dict[str, Json]], None]
                  ) -> Path:
        """A run in which the deployments of one arm were changed, with every digest, receipt and
        pointer written again after it: only what the rows mean is left to find."""
        folder = self.copy(f"forged{len(list(self.root.iterdir()))}")
        rows = V.read_json(folder, "deployments.jsonl", True)
        texts = {t["digest"]: t["text"] for t in V.read_json(folder, "texts.jsonl", True)}
        chain_ = [d for d in rows if (d["unit"], d["arm"]) == (unit, arm)]
        change(chain_, texts)
        arms = V.read_json(folder, "unit_arms.jsonl", True)
        policies = {r["policy"]: r for r in V.read_json(folder, "policies.jsonl", True)}
        row = next(r for r in arms if (r["unit"], r["arm"]) == (unit, arm))
        for i, d in enumerate(chain_):
            record, text = d["record"], json.dumps(texts[d["record"]["document"]])
            found = values(text, LOTS[unit % 3] if i else None, ENDS[i - 1] if i else 0)
            tables, planning = compiled(text, found)
            named = policy(tables, planning, DP.JULIA_BOUND)
            record.update(values=found.to_json(), tables_sha256=tables, planning_digest=planning,
                          policy_sha256=named, status=status_of(
                              text, LOTS[unit % 3], ENDS[i - 1]) if i else "consistent")
            policies[named] = {"policy": named, "kind": DP.JULIA_BOUND, "bound": json.loads(
                POLICIES[named])["bound"]}
            for k in row["looks"]:
                k["status"] = record["status"] if k["sequence"] == i + 1 else k["status"]
            for e in row["episodes"]:
                e[1:3] = [tables, named] if e[0] == i + 1 else e[1:3]
            for e in row["evaluations"]:
                e.update({"tables": tables, "policy": named} if e["sequence"] == i + 1 else {})
        documents = {(d["unit"], d["arm"], d["receipt"]["sequence"]): d["record"]["document"]
                     for d in rows}
        for e, other, r in ((e, x, r) for e in row["evaluations"] for r in arms
                            if r["unit"] == unit and r is not row for x in r["evaluations"]):
            if all(e[k] == other[k] for k in ("first", "tables", "policy")) and documents[
                    unit, arm, e["sequence"]] == documents[unit, r["arm"], other["sequence"]]:
                e.update(traces=other["traces"], tally=other["tally"])  # it has that model now
        V.write_json(folder / "unit_arms.jsonl", arms, True)
        named = {d["record"]["policy_sha256"] for d in rows}
        V.write_json(folder / "policies.jsonl", [policies[p] for p in sorted(named)], True)
        root, receipt, parent = DP.EMPTY_ROOT, None, None
        for d in chain_:
            record = d["record"]
            known = [b if isinstance(b, str) else DP.sha256(DP.canonical(b)) for b in d["bodies"]]
            before = root
            for x in known:
                root = DP.sha256(bytes.fromhex(root) + bytes.fromhex(x))
            lineage = DP.sha256(DP.canonical(texts[record["lineage"]]))
            record.update(log_root=root, parent=parent, lineage_digest=lineage)
            parent = DP.sha256(DP.canonical({**record, "document": texts[record["document"]],
                                             "lineage": texts[record["lineage"]]}))
            d["receipt"].update(previous_receipt=receipt, previous_root=before, root=root,
                                events=known, deployment=parent)
            receipt = DP.sha256(DP.canonical(d["receipt"]))
        V.write_json(folder / "deployments.jsonl", rows, True)
        V.write_json(folder / "texts.jsonl", [{"digest": k, "text": x} for k, x in sorted(
            texts.items())], True)
        evaluated(folder)
        return sealed(folder)

    def test_changes_that_the_log_does_not_hold(self) -> None:
        """Runs forged with every digest and receipt written again. The unit is one of S1 that was
        repaired at the look at 20: the change stands in the log, the lineage and the document."""
        whole = V.read_json(self.whole, "deployments.jsonl", True)
        unit = next(d["unit"] for d in whole if d["arm"] == "S1" and d["unit"] > 6
                    and d["receipt"]["sequence"] == 3 and len(d["bodies"]) == 2
                    and d["bodies"][0]["kind"] == "change")
        verify(self.rechained(unit, "S1", lambda chain_, texts: None))      # the forgery itself

        def silent(chain_: List[Json], texts: Json) -> None:
            chain_[2]["bodies"].pop(0)

        def undone(chain_: List[Json], texts: Json) -> None:        # a status and no change
            chain_[2]["record"]["document"] = chain_[1]["record"]["document"]
            chain_[2]["record"]["lineage"] = chain_[1]["record"]["lineage"]

        def another(chain_: List[Json], texts: Json) -> None:
            n = next(n for n in REMOVALS if document(n) != texts[chain_[0]["record"]["document"]])
            x = held((n, "true"), 1)
            digest = DP.sha256(DP.canonical(x.to_json()))
            texts.update({x.sha256: x.document(), digest: json.loads(DP.canonical(x.to_json()))})
            chain_[2]["record"].update(document=x.sha256, lineage=digest)

        def early(chain_: List[Json], texts: Json) -> None:         # before its change
            for part in ("document", "lineage"):
                chain_[1]["record"][part] = chain_[2]["record"][part]

        def inner(chain_: List[Json], texts: Json) -> None:         # the lineage's own document
            lineage = {**texts[chain_[2]["record"]["lineage"]],
                       "document": chain_[0]["record"]["document"]}
            chain_[2]["record"]["lineage"] = DP.sha256(DP.canonical(lineage))
            texts[chain_[2]["record"]["lineage"]] = lineage

        def another_look(chain_: List[Json], texts: Json) -> None:
            chain_[2]["bodies"][0]["look"] = 0

        def alone(chain_: List[Json], texts: Json) -> None:         # the lineage as it was
            chain_[2]["record"]["document"] = chain_[0]["record"]["document"]

        def another_start(chain_: List[Json], texts: Json) -> None:
            x = held(("true",), 0)
            digest = DP.sha256(DP.canonical(x.to_json()))
            texts.update({x.sha256: x.document(), digest: json.loads(DP.canonical(x.to_json()))})
            chain_[0]["record"].update(document=x.sha256, lineage=digest)

        def settings(chain_: List[Json], texts: Json) -> None:      # one solve by another solver
            chain_[1]["record"]["settings_digest"] = "9" * 64

        def relabelled(chain_: List[Json], texts: Json) -> None:
            lineage = json.loads(json.dumps(texts[chain_[2]["record"]["lineage"]]))
            lineage["entries"][0]["event"] = 5
            digest = DP.sha256(DP.canonical(lineage))
            texts[digest] = lineage
            chain_[2]["record"]["lineage"] = digest

        def renumbered(chain_: List[Json], texts: Json) -> None:
            chain_[2]["bodies"][0]["number"] = 1

        def kept(chain_: List[Json], texts: Json) -> None:          # what the log took back
            for part in ("document", "lineage"):
                chain_[2]["record"][part] = chain_[1]["record"][part]

        def rolled_back(chain_: List[Json], texts: Json) -> None:   # in the look that made it
            change = chain_[2]["bodies"][0]
            chain_[2]["bodies"].insert(1, {**change, "kind": "status", "number": 1, "refers": 0,
                                           "status": "rolled back", "details": {"rule": "R2"}})
        for change, reason in ((silent, "another document"), (undone, "another document"),
                               (another, "other changes than the log"),
                               (alone, "another document"), (another_start, "another start"),
                               (settings, "other solver settings|other files"),
                               (relabelled, "other changes than the log"),
                               (renumbered, "in the place of"),
                               (rolled_back, "in the look that made it"),
                               (kept, "another document"), (early, "another document"),
                               (inner, "another document"),
                               (another_look, "an event of the look 0")):
            with self.subTest(change.__name__):
                with self.assertRaisesRegex(I.IntegrityError, reason):
                    verify(self.rechained(3 if change is kept else unit, "S1", change))

    def test_a_fault_closes_the_tests_of_a_unit(self) -> None:
        """After a class-B fault a tested change, its confirmation and its reversal are refused in
        the files of a run; the same events before the fault are accepted."""
        def faulted_at(folder: Path, unit: int, at: int, kind: str = "B", arm: str = "S1"
                       ) -> Path:
            rows = V.read_json(folder, "unit_arms.jsonl", True)
            x = next(r for r in rows if (r["unit"], r["arm"]) == (unit, arm))
            ended(x, (at, kind))
            V.write_json(folder / "unit_arms.jsonl", rows, True)
            evaluated(folder)
            return sealed(folder)

        def permanent(chain_: List[Json], texts: Json) -> None:
            change = chain_[1]["bodies"][0]
            chain_[2]["bodies"][:-1] = [{
                **change, "kind": "status", "number": 1, "look": 1, "refers": 0,
                "status": "permanent", "details": {"forward": "20"}}]
            for part in ("document", "lineage"):
                chain_[2]["record"][part] = chain_[1]["record"][part]
        # a null unit whose S1 took a wrong rule at 10 and gave it back at 20
        with self.assertRaisesRegex(I.IntegrityError, "reversed after a fault"):
            verify(faulted_at(self.copy("reversed"), 3, 15))
        for at in (5, 9):                       # the look at 10 is after the episodes 0 to 9
            with self.assertRaisesRegex(I.IntegrityError, "tested after a fault"):
                verify(faulted_at(self.copy(f"tested{at}"), 3, at))
        with self.assertRaisesRegex(I.IntegrityError, "reversed after a fault"):
            verify(faulted_at(self.copy("between"), 3, 10))
        verify(faulted_at(self.copy("class A"), 3, 5, "A"))         # it closes nothing
        # H1 of a null unit asks at 10 and at 20, and changes nothing
        with self.assertRaisesRegex(I.IntegrityError, "a proposal asked for after a fault"):
            verify(faulted_at(self.copy("asked"), 0, 15, arm="H1"))
        verify(faulted_at(self.copy("asked at A"), 0, 15, "A", "H1"))
        verify(self.rechained(3, "S1", permanent))
        with self.assertRaisesRegex(I.IntegrityError, "confirmed after a fault"):
            verify(faulted_at(self.rechained(3, "S1", permanent), 3, 15))

        # the same two events under the name of the rule that goes on after a fault
        def labelled(chain_: List[Json], texts: Json) -> None:
            permanent(chain_, texts)
            chain_[2]["bodies"][0]["details"] = {"rule": "R1"}

        def back(*against: str) -> Callable[[List[Json], Dict[str, Json]], None]:
            def change(chain_: List[Json], texts: Json) -> None:
                chain_[2]["bodies"][0]["details"] = {"rule": "R1", "against": list(against)}
            return change

        def relaxed(chain_: List[Json], texts: Json) -> None:       # a repair of the true model
            base = bench("true")
            node = "Goto/outcome"
            step = (P.AddParameter("learned_1", FRESH), P.SetDistribution(
                node, base.origin.ids(node)[0], Bernoulli("learned_1", "arrived", "refused")))
            e = H.Event(0, H.CHANGE, 0, 10, details='{"entries":[]}', **H.stated(
                base.project(()), "F1", step, P.apply(base.origin, step)))
            x = base.project((e,))
            lineage = json.loads(DP.canonical(x.to_json()))
            texts.update({x.sha256: x.document(), DP.sha256(DP.canonical(lineage)): lineage})
            chain_[1]["bodies"][0], chain_[2]["bodies"][:-1] = body(e), []
            for d in chain_[1:]:
                d["record"].update(document=x.sha256, lineage=DP.sha256(DP.canonical(lineage)))
        with self.assertRaisesRegex(I.IntegrityError, "a repair that no record asks for"):
            verify(self.rechained(3, "S1", relaxed))
        record = record_text(episodes(LOTS[0], 1)[0].initial)
        for forged, reason in ((labelled, "confirmed after a fault"),
                               (back(), "no record against it"),
                               (back(record), "no record against it")):
            for at in (15, None):
                folder = self.rechained(3, "S1", forged)
                with self.assertRaisesRegex(I.IntegrityError, reason if at else
                                            "without its reason|no record against it"):
                    verify(faulted_at(folder, 3, at) if at else folder)

    def test_the_looks_at_which_an_arm_has_to_ask(self) -> None:
        """16.4 on rows written by hand: a trigger since the look before, at most three rounds, and
        for H1 a head that is not contradicted and no class-B fault before the look. L and H0 test
        nothing and ask at every triggered look."""
        verifier = I.Verifier(self.copy(), stream, True, generator=generator)
        ends, fine = (10, 20, 30, 40, 50), "consistent"
        verifier.horizon = ends[-1]

        def due(arm: str, deviations: Sequence[int], statuses: Sequence[str] = (fine,) * 5,
                faults: Any = ()) -> List[int]:
            with stated_triggers():
                return verifier.due(arm, {
                    "unit": 0, "deviations": list(deviations), "episodes": [[1, "", "", 50]],
                    "faults": [list(f) for f in faults],
                    "looks": [{"end": e, "status": s} for e, s in zip(ends, statuses)]})
        every = [0, 10, 29, 39, 49]
        for arm in ("L", "H0", "H1"):
            self.assertEqual(due(arm, []), [])
            self.assertEqual(due(arm, [9]), [10])                  # the last episode before a look
            self.assertEqual(due(arm, [10, 11, 19]), [20])         # the first one after it
            self.assertEqual(due(arm, [0, 45]), [10, 50])
            self.assertEqual(due(arm, every), [10, 20, 30])        # three rounds
        for status in ("refuted-unresolved", "repair pending"):
            statuses = (fine, status, fine, status, fine)
            self.assertEqual(due("H1", every, statuses), [10, 30, 50])
            self.assertEqual([due(a, every, statuses) for a in ("L", "H0")], [[10, 20, 30]] * 2)
        for faults, asks in (([(25, "B")], [10, 20]), ([(20, "B")], [10, 20]),
                             ([(19, "B")], [10]), ([(25, "A")], [10, 20, 30])):
            self.assertEqual(due("H1", every, faults=faults), asks)
            self.assertEqual([due(a, every, faults=faults) for a in ("L", "H0")],
                             [[10, 20, 30]] * 2)

    def test_a_change_that_a_failed_look_did_not_deploy(self) -> None:
        """It is no departure of item 1, whose measure is a deployment. The raw row says what the look
        had decided, the results list it, and the verifier applies the events to the log of the unit
        itself. Unit 2: an adoption at the last look; 5: one at the first, and the next look deploys;
        3: the withdrawal of a change that was deployed; 1: a look that decided nothing."""
        true, wrong = "true", "wrong"
        folder = synthetic(self.root / "run", null=6, injected=2, streams=2, open_loop=20, holds={
            (2, "S1"): (true, true, "!wrong"), (5, "S1"): (true, "!wrong", true),
            (3, "S1"): (true, wrong, "!true"), (1, "S1"): (true, "!true", true),
            (0, "P"): (true, "!true", true)})
        item = evaluated(folder)["items"]["1"]
        name = "looks that failed after a structural decision"
        self.assertEqual((item["implementation adequacy"][name], item["departures"]), ([
            {"unit": u, "end": e, "stage": "solve", "structural changes": 1}
            for u, e in ((2, 20), (3, 20), (5, 10))], 2))               # the units 3 and 4 departed
        self.assertEqual((item["units with a failed look"], item["events"]), (4, 2))
        verify(sealed(folder))
        whole = (folder / "unit_arms.jsonl").read_bytes()

        def look(rows: List[Json], unit: int, i: int) -> Any:
            return next(r for r in rows if (r["unit"], r["arm"]) == (unit, "S1"))["looks"][i]

        def put(unit: int, i: int, *path: Any, value: Any) -> Callable[[List[Json]], Any]:
            def change(rows: List[Json]) -> None:
                at = look(rows, unit, i)
                for k in path[:-1]:
                    at = at[k]
                at[path[-1]] = value
            return change

        def another(rows: List[Json]) -> None:          # a rollback of a change that is not there
            look(rows, 1, 0)["decided"] = look(rows, 3, 1)["decided"]

        def twice(rows: List[Json]) -> None:
            x = look(rows, 2, 1)["decided"]
            x["events"], x["documents"] = x["events"] * 2, x["documents"] * 2
        other = DP.sha256(b"another")
        for change, reason in (
                (put(2, 1, "decided", "documents", value=[other]), "give other documents"),
                (put(2, 1, "decided", "documents", value=[]), "give other documents|index"),
                (put(2, 1, "decided", "events", value=[]), "give other documents|index"),
                (put(2, 1, "decided", "head", value=other), "what it decided"),
                (put(3, 1, "decided", "head", value=other), "what it decided"),
                (put(2, 1, "decided", "note", value=1), "what it decided"),
                (put(2, 1, "decided", "events", 0, "look", value=0), "an event of the look 0"),
                (put(2, 1, "decided", "events", 0, "number", value=1), "in the place of"),
                (put(2, 1, "decided", "events", 0, "category", value="F1"), "as a change 'F1'"),
                (put(2, 1, "decided", value=None), "the failure of the look at 20"),
                (put(2, 1, "stage", value="solved"), "the failure of the look at 20"),
                (put(2, 1, "another", value=1), "the failure of the look at 20"),
                (put(2, 0, "another", value=1), "the failure of the look at 10"),
                (put(2, 1, "stage", value="check"), "the failure of the look at 20"),
                (put(2, 1, "failed", value="none"), "the failure of the look at 20"),
                (put(2, 0, "stage", value="solve"), "the failure of the look at 10"),
                (put(2, 0, "decided", value={"head": other, "events": [], "documents": []}),
                 "the failure of the look at 10"),
                (another, "not in effect|what it decided"), (twice, "in the place of")):
            rows = [json.loads(line) for line in whole.splitlines()]
            change(rows)
            V.write_json(folder / "unit_arms.jsonl", rows, True)
            with self.subTest(reason):
                with contextlib.suppress(Exception):    # the evaluator can refuse the row as well
                    evaluated(folder)
                with self.assertRaisesRegex(I.IntegrityError, reason):
                    verify(sealed(folder))
        # what a look says of its head is what the records up to it say
        self.assertEqual(set(I.STATUSES), {H.CONSISTENT, H.REPAIR_PENDING, H.UNRESOLVED})
        for unit in (2, 6):                             # one that failed, and one that deployed
            for status in (*I.STATUSES, "pending", None):
                rows = [json.loads(line) for line in whole.splitlines()]
                at, right = look(rows, unit, 1), look(rows, unit, 1)["status"]
                at["status"] = status
                V.write_json(folder / "unit_arms.jsonl", rows, True)
                evaluated(folder)
                with self.subTest(unit=unit, status=status):
                    if status == right:
                        verify(sealed(folder))
                        continue
                    with self.assertRaisesRegex(I.IntegrityError, "the status "):
                        verify(sealed(folder))
        (folder / "unit_arms.jsonl").write_bytes(whole)
        results = evaluated(folder)
        results["items"]["1"]["implementation adequacy"][name].pop()
        V.write_json(folder / "results.json", results, False)
        with self.assertRaisesRegex(I.IntegrityError, "item 1 is not what the raw files give"):
            verify(sealed(folder))

    def test_changed_episodes(self) -> None:
        """What is said of the episodes of every phase (A.8, 3): one at the limit is named, with
        whether its outcome may be hidden, and the table is counted from the rows."""
        limit, base = I.BACKEND_STEPS, {"episode": 1, "end": "faulted", "reason": "x", "primitive": 200,
                                        "limit": True, "hidden": False, "began": True, "class": "A"}
        self.assertEqual((limit, L.BACKEND_STEPS), (200, 200))

        def of(count: int, *stops: Json, most: int = 200, first: int = 0, **more: Any) -> Json:
            few = most if type(most) is int and 0 <= most < 200 else 9
            return with_stops(lined([f"n9.9.{few}"] * count), *(
                {**base, **s, "episode": first + s.get("episode", 1)} for s in stops),
                first=first, most=most, **more)
        no, count, which = "is not of it", "the count of episodes", "the episode 1$"
        cases = [(of(20, {}), ""), (of(20, {"class": "B", "hidden": True}), ""),
                 (of(20, {"primitive": 7, "limit": False}, most=9), ""),
                 (of(20, {"class": None, "end": "goal_reached"}), ""),
                 (of(20, {"class": "B", "hidden": True, "began": False, "primitive": 0,
                          "limit": False}, most=9), ""),
                 (of(20, {"class": "B", "hidden": True, "began": False, "primitive": 1,
                          "limit": False}, most=9), which),
                 (of(20, {"began": False}), which), (of(20, {}, most=201), count),
                 (of(19, {}), count), (of(21, {}), count), (of(20, {}, more=1), count),
                 (of(20, {}, most=-1), count), (of(20, {}, most=True), count),
                 (of(20, {}, {}), no), (of(20, {"episode": 20}), no),
                 (of(20, {"primitive": 199}), which), (of(20, {"limit": False}), which),
                 (of(20, {"primitive": 201}), which), (of(20, {"class": "B"}), which),
                 (of(20, {"hidden": True}), which), (of(20, {"class": "C"}), which),
                 (of(20, {"class": None}), which), (of(20, {"end": "goal_reached"}), which),
                 (of(20, {"primitive": 7, "limit": False, "class": None, "end": "goal_reached"},
                     most=9), which), (of(20, {"note": 1}), which),
                 (of(20), "an episode at the limit that is not named")]
        for stated, reason in cases:
            with self.subTest(stated=stated):
                if not reason:
                    I.check_tally(stated, 20, "x")
                    continue
                with self.assertRaisesRegex(I.IntegrityError, reason):
                    I.check_tally(stated, 20, "x")
        I.check_tally(of(4, {}, first=1_000), 4, "x", 1_000)
        with self.assertRaisesRegex(I.IntegrityError, no):
            I.check_tally(of(4, {}, first=1_000), 4, "x")
        # in a run: each phase has its own, and the table counts them
        folder = self.copy("tallied")
        rows = V.read_json(folder, "unit_arms.jsonl", True)
        x, at, word = next((r, i, w) for r in rows if r["arm"] in I.LIVE
                           for i, w in enumerate(r["tally"]["lines"].split(" "))
                           if w[0] == "g" and int(w[1:].split(".")[0]) > 9)
        limit_, words = {**base, "class": None, "end": "goal_reached", "episode": at}, x["tally"][
            "lines"].split(" ")
        words[at] = f"{word.rpartition('.')[0]}.200"
        x["tally"] = lined(words, limit_)
        for e, stop, lost in zip(next(r for r in rows if r["arm"] == "S1" and r["unit"] == 8)[
                "evaluations"], ({}, {"class": "B", "hidden": True}), (0, 1)):
            attempts(e, (1, "d" * 12))
            words = e["tally"]["lines"].split(" ")
            words[1] = f"f12.{12 - lost}.200"
            e["tally"] = lined(words, {**base, **stop, "episode": e["first"] + 1})
        V.write_json(folder / "unit_arms.jsonl", rows, True)
        held = V.read_json(folder, "held_out.jsonl", True)
        calm = next(i for i, w in enumerate(held[0]["tally"]["lines"].split(" ")) if w[0] == "n")
        held[0]["tally"] = struck(held[0]["tally"], (calm, "A"))
        V.write_json(folder / "held_out.jsonl", held, True)
        most = {phase: max(t["most"] for t in found) for phase, found in (
            ("held-out", [r["tally"] for r in held]),
            ("P", [r["tally"] for r in rows if r["arm"] == "P"]))}
        table = {(r["phase"], r["arm"]): r for r in evaluated(folder)["episodes"]}
        verify(sealed(folder))
        names = ("most primitive steps", "at the limit", "at the limit without a fault", "class A",
                 "class B")
        self.assertEqual([table[key][n] for key in (
            ("learning", x["arm"]), ("evaluation", "S1"), ("held-out", None), ("learning", "P"))
            for n in names], [200, 1, 1, 0, 0, 200, 2, 0, 1, 1,
                               most["held-out"], 0, 0, 1, 0, most["P"], 0, 0, 0, 0])
        self.assertNotIn(("learning", "START"), table)
        whole = json.loads((folder / "results.json").read_bytes())
        for i, name in ((0, names[0]), (1, names[1]), (2, "episodes")):
            wrong = json.loads(json.dumps(whole))
            wrong["episodes"][i][name] += 1
            V.write_json(folder / "results.json", wrong, False)
            with self.assertRaisesRegex(I.IntegrityError, "the table of episodes"):
                verify(sealed(folder))
        V.write_json(folder / "results.json", {**whole, "episodes": whole["episodes"][1:]}, False)
        with self.assertRaisesRegex(I.IntegrityError, "the table of episodes"):
            verify(sealed(folder))

        def fewer(rows: List[Any]) -> None:
            rows[0]["evaluations"][0]["tally"]["episodes"] -= 1
        self.changed("unit_arms.jsonl", fewer, "the evaluation at 10: the count of episodes")

        def other(rows: List[Any]) -> None:
            rows[0]["tally"]["episodes"] += 1
        self.changed("held_out.jsonl", other, "held out: the count of episodes")

    def test_the_attempts_of_a_raw_evaluation(self) -> None:
        """A.11, 4: the attempts of the horizon evaluation of S1 against its tally, at the index less
        the first one. Each case is refused before anything is computed; and once the metrics were
        computed without that check and every digest was written again, by the verifier."""
        first, unit = 1_000, 8
        reset = {"end": "faulted", "reason": "reset", "primitive": 0, "limit": False,
                 "hidden": True, "began": False, "class": "B"}
        late = {**reset, "began": True, "primitive": 9}
        whole = {**late, "hidden": False, "class": "A"}
        e = next(r for r in V.read_json(self.whole, "unit_arms.jsonl", True) if (
            r["unit"], r["arm"]) == (unit, "S1"))["evaluations"][-1]
        self.assertEqual((e["first"], len(e["traces"])), (first, 4))
        goal = next(i for i, t in enumerate(e["traces"]) if t.endswith("*"))
        n = len(e["traces"][goal]) - 1

        def of(at: Dict[int, Tuple[Optional[str], Optional[str], Optional[Json]]], **fields: Any
               ) -> Callable[[Json], None]:
            """Other attempts, another line and a stop for these episodes."""
            def change(here: Json) -> None:
                words, stops = here["tally"]["lines"].split(" "), []
                for i, (text, word, stop) in sorted(at.items()):
                    here["traces"][i] = here["traces"][i] if text is None else text
                    words[i] = words[i] if word is None else word
                    stops += [] if stop is None else [{"episode": first + i, **stop}]
                here["tally"] = {**lined(words, *stops), **fields}
            return change
        every, few, none = range(4), "attempts, and its line has 0", "0 attempts in its line"
        for name, change, mine, theirs in (
                # legitimate ones
                ("a failed reset", of({goal: ("", "f0.0.0", reset)}), None, None),
                ("a fault that hid the last attempt", of({goal: ("ddd", "f3.2.9", late)}), None, None),
                ("a fault that left whole attempts", of({goal: ("ddd", "f3.3.9", whole)}), None,
                 None),
                ("a fault after the goal was seen", of({goal: (None, f"f{n}.{n}.9", late)}), None,
                 None),
                ("every reset failed", of({i: ("", "f0.0.0", reset) for i in every}), None, None),
                # and others
                ("one failed reset that keeps its goal", of({goal: (None, "f0.0.0", reset)}), few,
                 none),
                ("the same, and the line as it was", of({goal: (None, None, reset)}),
                 "and no stop, or the reverse", "one of no stopped episode"),
                ("every reset failed, and the goals", of({i: (None, "f0.0.0", reset) for i in every}),
                 few, none),
                ("every reset failed, and no primitive step", of(
                    {i: (None, None, reset) for i in every}, most=0), "and no stop, or the reverse",
                 "one of no stopped episode"),
                ("no attempts at all", of({i: ("", None, None) for i in every}),
                 "0 attempts, and its line has", "attempts in its line"),
                ("one goal less", of({goal: ("", None, None)}), "0 attempts, and its line has",
                 "attempts in its line"),
                ("a goal and an end without a plan", of({goal: (None, f"n{n}.{n}.9", None)}),
                 "the goal, and an end", "the goal, and an end"),
                ("a goal and a fault that drew nothing", of({goal: (None, f"f{n}.{n}.9", whole)}),
                 "the goal, and an end", "the goal, and an end"),
                ("the index without the first one", of({goal: ("", "f0.0.0", {
                    **reset, "episode": goal})}), "a stop of no episode", "is not of it"),
                ("other attempts that are as many", of({goal: (
                    e["traces"][goal].replace("c", "d", 1), None, None)}), "differs from",
                 "two outcomes")):
            folder = self.copy(name)
            rows = V.read_json(folder, "unit_arms.jsonl", True)
            change(next(r for r in rows if (r["unit"], r["arm"]) == (unit, "S1"))["evaluations"][-1])
            V.write_json(folder / "unit_arms.jsonl", rows, True)
            with self.subTest(name):
                if mine is None:
                    evaluated(folder)
                    verify(sealed(folder))
                    continue
                before = (folder / "metrics.jsonl").read_bytes()
                with self.assertRaisesRegex(ValueError, mine):
                    evaluated(folder)
                self.assertEqual((folder / "metrics.jsonl").read_bytes(), before)
                with mock.patch.object(V.Checks, "run"):
                    evaluated(folder)
                with self.assertRaisesRegex(I.IntegrityError, theirs):
                    verify(sealed(folder))
        reward = I.Reward(I.Model(document("true")), 50)
        self.assertEqual(reward(""), -(1 - F(49, 50) ** 50))      # the completion charge of a reset

    def test_two_evaluations_with_one_key(self) -> None:
        """A.11, 5: which evaluations have to be equal, and which not. Both readers."""
        def evaluation(*episodes_: Tuple[str, str]) -> Json:
            return {"traces": [t for t, _ in episodes_], "tally": {
                "lines": " ".join(w for _, w in episodes_)}}
        one = evaluation(("dc*", "g2.2.5"), ("dd", "n2.2.7"))
        for name, other, same in (
                ("itself", one, True),
                ("another attempt", evaluation(("ec*", "g2.2.5"), ("dd", "n2.2.7")), False),
                ("another primitive count", evaluation(("dc*", "g2.2.6"), ("dd", "n2.2.7")), False),
                ("one lost to a fault", evaluation(("", "f0.0.0"), ("dd", "n2.2.7")), True),
                ("one lost, and another attempt", evaluation(("", "f0.0.0"), ("de", "n2.2.7")),
                 False),
                ("a fault in the last call", evaluation(("dc*", "g2.2.5"), ("d", "f1.1.3")), True)):
            with self.subTest(name):
                self.assertEqual(V.differ(one, other), not same)
                self.assertEqual(V.differ(other, one), not same)
                I.check_twins([("a", 1, one), ("b", 2, other)])       # another key asks nothing
                if same:
                    I.check_twins([("a", 1, one), ("b", 1, other)])
                    continue
                with self.assertRaisesRegex(I.IntegrityError, "two outcomes"):
                    I.check_twins([("a", 1, one), ("b", 1, other)])
        # in the run: some of one unit are equal, and others with the same seeds are of other models
        found: Dict[Any, set] = {}
        for r in V.read_json(self.whole, "unit_arms.jsonl", True):
            for x in r["evaluations"]:
                found.setdefault((r["unit"], x["first"], len(x["traces"])), set()).add(
                    (x["tables"], tuple(x["traces"])))
        self.assertTrue(any(len(x) > 1 for x in found.values()))
        self.assertTrue(all(len({t for t, _ in x}) == len(x) for x in found.values()))

    def test_a_fault_excuses_its_own_episode_alone(self) -> None:
        """A.12, 1, in a whole run: three arms of a unit deployed the same model and policy, and one
        episode of their evaluation is lost to a failed reset in one of them. In whatever order the
        three come, the other two have to agree on it: the runner makes no metrics of a run in which
        they do not, and the verifier refuses the metrics that were made of it all the same."""
        unit, arms, first = 8, ("S1", "S1h", "H1"), 1_000
        reset = {"end": "faulted", "reason": "reset", "primitive": 0, "limit": False,
                 "hidden": True, "began": False, "class": "B"}
        kinds = {"lost": ("f0.0.0", ""), "no plan": ("n0.0.0", ""), "another trace": ("g5.5.5", "dbacc*"),
                 "another line": ("g5.5.6", "ddacc*"), "as it was": ("g5.5.5", "ddacc*")}

        def written(name: str, *what: Dict[int, str]) -> Path:
            """The run with these episodes in the last evaluation of the three arms."""
            folder = self.copy(name)
            rows = V.read_json(folder, "unit_arms.jsonl", True)
            for arm, those in zip(arms, what, strict=True):
                e = next(r for r in rows if (r["unit"], r["arm"]) == (unit, arm))["evaluations"][-1]
                self.assertEqual((e["first"], e["traces"][:2], e["tally"]["stops"]),
                                 (first, ["ddacc*"] * 2, []))
                words = e["tally"]["lines"].split(" ")
                for i, kind in those.items():
                    words[i], e["traces"][i] = kinds[kind]
                e["tally"] = lined(words, *({**reset, "episode": first + i} for i, kind in sorted(
                    those.items()) if kind == "lost"))
            V.write_json(folder / "unit_arms.jsonl", rows, True)
            return folder
        fine = [*itertools.permutations(({0: "lost"}, {}, {})), *itertools.permutations(
            ({0: "lost"}, {0: "lost"}, {})), ({0: "lost"}, {1: "lost"}, {}),
            ({0: "lost", 1: "lost"}, {0: "lost"}, {1: "lost"}),
            ({0: "lost"}, {0: "no plan"}, {0: "no plan"}), ({0: "lost"},) * 3]
        bad = [*(x for other in ("no plan", "another trace", "another line")
                 for x in itertools.permutations(({0: "lost"}, {0: other}, {}))),
               ({0: "lost", 1: "lost"}, {0: "lost"}, {1: "no plan"})]
        for n, what in enumerate(x for x in dict.fromkeys(map(DP.canonical, [*fine, *bad]))):
            case = [{int(i): kind for i, kind in x.items()} for x in json.loads(what)]
            folder, good = written(f"case {n}", *case), tuple(case) in fine
            with self.subTest(case):
                if good:
                    evaluated(folder)
                    verify(sealed(folder))
                    continue
                with self.assertRaisesRegex(ValueError, "differs from .* in the episode at [01], of"):
                    evaluated(folder)
                with mock.patch.object(V.Checks, "run"):
                    evaluated(folder)
                with self.assertRaisesRegex(I.IntegrityError, "two outcomes"):
                    verify(sealed(folder))

    def test_an_arrival_that_a_fault_hid_in_a_look(self) -> None:
        """A.12, 2, in a whole run, in the first look of an arm and in the later one: an episode that
        reached the goal, and then a fault of class B, is taken by both readers with the records that
        it has; with an attempt after the arrival, or a fault of class A, it is refused."""
        rows = V.read_json(self.whole, "unit_arms.jsonl", True)
        row = next(r for r in rows if (r["unit"], r["arm"]) == (7, "H1"))
        looks, words = [x["end"] for x in row["looks"]], row["tally"]["lines"].split(" ")
        self.assertEqual((looks, row["tally"]["stops"], row["faults"]), ([10, 20], [], []))
        read = I.read_lines(row["tally"], "the arm")
        for look, (begin, end) in enumerate(((0, 10), (10, 20))):
            # a greedy episode of this arm that ended without the goal would be a trigger as well
            at = next(i for i in range(begin, end) if read[i].end == "g" and not I.greedy(i))
            made, whole, steps = read[at].made, read[at].whole, read[at].steps
            for kind, word, reason in (("B", f"f{made}.{whole}.{steps}", None),
                                       ("B", f"f{made + 1}.{whole}.{steps}", "arrivals at the goal"),
                                       ("A", f"f{made}.{whole}.{steps}", "arrivals at the goal")):
                folder = self.copy(f"look {look} {kind} {word}")
                changed = json.loads(json.dumps(rows))
                here = next(r for r in changed if (r["unit"], r["arm"]) == (7, "H1"))
                here["tally"] = lined([*words[:at], word, *words[at + 1:]], stopped(
                    at, primitive=steps, hidden=kind == "B", **{"class": kind}))
                here.update(faults=[[at, kind]], fault_affected=kind == "B")
                V.write_json(folder / "unit_arms.jsonl", changed, True)
                with self.subTest(look=look, line=word, kind=kind):
                    if reason is None:
                        evaluated(folder)
                        verify(sealed(folder))
                        continue
                    with self.assertRaisesRegex(ValueError, "other arrivals at the goal"):
                        evaluated(folder)
                    with mock.patch.object(V.Checks, "run"):
                        evaluated(folder)
                    with self.assertRaisesRegex(I.IntegrityError, reason):
                        verify(sealed(folder))

    def test_the_committed_development_run(self) -> None:
        """The two cases of the review of these rules on the evidence of a real run, `development_v4`,
        in memory. Three evaluations with one key, one episode lost to a reset in one of them and
        another one in the other two, in every order. And the records of a look with eight arrivals,
        of which a line says that it had none, beside a reset that failed: in the first look and in
        every later one."""
        run = V.RawRun.load(D.PROTOCOL.parent / "development_v4" / D.WEDGE)
        checks = V.Checks(run.texts[run.protocol["true"]], run.protocol["budget"])
        verifier = I.Verifier(D.PROTOCOL.parent / "development_v4" / D.WEDGE, stream, True,
                              generator=generator)
        chains = {key: {d["receipt"]["sequence"]: d["record"] for d in chain}
                  for key, chain in verifier.chains.items()}
        rows = [x for x in run.unit_arms if x["unit"] == 252 and x["arm"] in ("P", "S1", "S1h")]
        self.assertEqual([x["arm"] for x in rows], ["P", "S1", "S1h"])
        deployed = [d for d in run.deployments if d["unit"] == 252]
        of_unit = {252: dict(run.held_out.items())[252]}

        def alone(order: Sequence[Json]) -> V.RawRun:
            """The run of these rows alone, whose protocol has their arms in this order (A.19)."""
            arms = [x["arm"] for x in order]
            return dataclasses.replace(
                run, unit_arms=list(order), held_out=of_unit, protocol={
                    **run.protocol, "units": [{"unit": 252, "arms": arms}]},
                deployments=[d for arm in arms for d in deployed if d["arm"] == arm])
        reset = {"end": "faulted", "reason": "reset", "primitive": 0, "limit": False,
                 "hidden": True, "began": False, "class": "B"}

        def with_first(row: Json, word: str, text: str) -> Json:
            """The row with another first episode in its last evaluation."""
            e = row["evaluations"][-1]
            stops = [{**reset, "episode": e["first"]}] if word[0] == "f" else []
            return {**row, "evaluations": [*row["evaluations"][:-1], {
                **e, "traces": [text, *e["traces"][1:]], "tally": lined(
                    [word, *e["tally"]["lines"].split(" ")[1:]], *stops, *e["tally"]["stops"])}]}
        lost, none = ("f0.0.0", ""), ("n0.0.0", "")
        for changed, fine in (((lost, None, None), True), ((lost, none, none), True),
                              ((lost, lost, none), True), ((lost, None, none), False)):
            made = [x if how is None else with_first(x, *how) for x, how in zip(rows, changed)]
            for order in itertools.permutations(made):
                with self.subTest(changed=changed, order=[x["arm"] for x in order]):
                    for read, error, what in (
                            (lambda: checks.run(alone(order)), ValueError, "differs from"),
                            (lambda: I.check_evaluations(list(order), chains, verifier.reward),
                             I.IntegrityError, "two outcomes")):
                        if fine:
                            read()
                            continue
                        with self.assertRaisesRegex(error, what):
                            read()
        # the records of each look of P, with a reset that failed after its last episode
        row, before = rows[0], 0
        for look, part, summed in zip(row["looks"], row["evidence"], row["sums"], strict=True):
            end, counts = look["end"], run.counts(part)
            words = row["tally"]["lines"].split(" ")[:end]
            stops = [s for s in row["tally"]["stops"] if s["episode"] < end]
            goal = next(i for i, w in enumerate(words) if i >= before and w[0] == "g")
            made, whole, steps = words[goal][1:].split(".")
            for word, stop, fine in (
                    (words[goal], None, True), (f"n{words[goal][1:]}", None, False),
                    (f"f{made}.{whole}.{steps}", {"primitive": int(steps), "began": True}, True),
                    (f"f{int(made) + 1}.{whole}.{steps}", {"primitive": int(steps), "began": True},
                     False)):
                mine = [*stops, *([] if stop is None else [{**reset, **stop, "episode": goal}]),
                        {**reset, "episode": end}]
                told = lined([*words[:goal], word, *words[goal + 1:], "f0.0.0"],
                             *sorted(mine, key=lambda s: s["episode"]))
                with self.subTest(look=end, word=word):
                    self.assertIsNone(checks.tally(told, end + 1))
                    I.check_tally(told, end + 1, "x")
                    self.assertEqual(checks.evidence(counts, told, summed, before, end + 1) is None,
                                     fine)

                    def read() -> None:
                        verifier.words.check(
                            [(I.fixed(V.record_json(r)), n) for r, n in counts.items()],
                            I.read_lines(told, "x")[before:],
                            [s for s in told["stops"] if s["episode"] >= before], summed, "x", before)
                    if fine:
                        read()
                        continue
                    with self.assertRaisesRegex(I.IntegrityError, "arrivals at the goal"):
                        read()
            before = end

    def test_changed_faults(self) -> None:
        """A flag without a fault, a start that is missing without one, and the share of an item."""
        def arm(rows: List[Any]) -> Json:
            return next(r for r in rows if r["arm"] == "P" and r["unit"] > 7)
        def of(*faults: Tuple[int, str], **fields: Any) -> Callable[[List[Any]], None]:
            def change(rows: List[Any]) -> None:
                ended(arm(rows), *faults)
                arm(rows).update(fields)
            return change
        whole, no = arm(V.read_json(self.whole, "unit_arms.jsonl", True))["tally"], "is not of it"
        for change, reason in (
                (of(fault_affected=True), "the faults"),
                (of((3, "B"), fault_affected=False), "the faults"),
                (of((3, "C")), "the episode 3"), (of((20, "A")), no), (of((-1, "A")), no),
                (of((3, "A"), (3, "A")), no), (of((4, "A"), (3, "A")), no),
                (of((3, "B")), "measures of the unit"),
                # the faults and the episodes are two statements of the row
                (of((3, "A"), faults=[]), "other faults"), (of((3, "A"), tally=whole), "other faults"),
                (of((3, "A"), faults=[[3, "B"]]), "other faults")):
            self.changed("unit_arms.jsonl", change, reason)

        def lost(count: int) -> Callable[[List[Any]], None]:
            def change(rows: List[Any]) -> None:
                x = arm(rows)
                ended(x, (3, "B"))
                x["evidence"][0][0][1] -= count
            return change
        first = arm(V.read_json(self.whole, "unit_arms.jsonl", True))["evidence"][0][0]
        self.assertGreater(first[1], 2)
        self.changed("unit_arms.jsonl", lost(2), "its evidence is of 8 episodes")
        self.changed("unit_arms.jsonl", lost(1), "its evidence is of 9 episodes")   # it says it began
        folder = self.copy("affected")
        rows = V.read_json(folder, "unit_arms.jsonl", True)
        x = arm(rows)
        ended(x, (3, "A"), (7, "B"))
        V.write_json(folder / "unit_arms.jsonl", rows, True)
        items = evaluated(folder)["items"]
        verify(sealed(folder))
        self.assertEqual({i for i, x in items.items() if x.get("needs_review")}, {"9", "12"})
        self.assertEqual({i: x.get("fault_affected") for i, x in items.items()}, {
            **{i: 0 for i in items if i not in ("3", "10")}, "3": None, "10": None, "9": 1, "12": 1})
        for count, due in ((0, False), (2, False), (3, True)):
            said = {"fault_affected": count, "fault_units": 200, "needs_review": due}
            self.assertEqual((V.faulted(200, count), I.Verifier.faulted(200, count)), (said, said))
        self.assertEqual([I.Verifier.faulted(n, k) for n, k in ((200, 2), (200, 3), (0, 0))],
                         [V.faulted(n, k) for n, k in ((200, 2), (200, 3), (0, 0))])

    def test_a_record_that_was_lost_or_counted_wrongly(self) -> None:
        """A.11, 2, in the files of a run: a step less, a step more and one in the place of another,
        in the evidence of a look and in a held-out set. The writer kept the line and the sum. The
        evaluator refuses it before it computes anything, and the verifier too."""
        steps = [i for i, r in enumerate(V.read_json(self.whole, "records.jsonl", True))
                 if r[0] == "step"]

        def counts(name: str, rows: List[Any]) -> List[List[int]]:
            found = rows[0]["records"] if name == "held_out.jsonl" else next(
                r for r in rows if r["arm"] == "S1" and r["unit"] == 7)["evidence"][1]
            return [c for c in found if c[0] in steps]

        def less(found: List[List[int]]) -> None:
            next(c for c in found if c[1] > 1)[1] -= 1

        def more(found: List[List[int]]) -> None:
            found[0][1] += 1

        def another(found: List[List[int]]) -> None:
            a = next(c for c in found if c[1] > 1)
            b = next(c for c in found if c is not a)
            a[1], b[1] = a[1] - 1, b[1] + 1
        for name in ("unit_arms.jsonl", "held_out.jsonl"):
            for how, mine, theirs in (
                    (less, "other steps than", "its episodes completed"),
                    (more, "other steps than", "its episodes completed"),
                    (another, "other records than|no episode was", "other records than|no episode was")):
                with self.subTest(name=name, how=how.__name__):
                    def change(rows: List[Any]) -> None:
                        how(counts(name, rows))
                    self.changed(name, change, theirs)
                    folder = max(self.root.glob("c*"), key=lambda p: int(p.name[1:]))
                    run = V.RawRun.load(folder)
                    checks = V.Checks(run.texts[run.protocol["true"]], run.protocol["budget"])
                    with self.assertRaisesRegex(ValueError, mine):
                        checks.run(run)

    def test_a_reset_in_the_second_look(self) -> None:
        """A.11, 1 to 3: an episode of the second look that has no initial state. The first look has
        all of its records and the second one those of nine episodes. Both readers take the row, and
        neither takes it when the reset is said to be of the first look."""
        run = V.RawRun.load(self.whole)
        checks = V.Checks(run.texts[run.protocol["true"]], run.protocol["budget"])
        verifier = I.Verifier(self.copy("reset"), stream, True, generator=generator)
        whole, gone = verifier.rows[7, "H1"], 12
        lost = collections.Counter(whole["sequences"][gone])
        total = (int(whole["sums"][1], 16) - sum(
            V.record_number(run.records[i]) * n for i, n in lost.items())) % L.MODULUS
        for at in (gone, 2):
            words = whole["tally"]["lines"].split(" ")
            words[at] = "f0.0.0"
            row = {**whole, "faults": [[at, "B"]], "fault_affected": True, "tally": lined(words, {
                "episode": at, "end": "faulted", "reason": "reset", "primitive": 0, "limit": False,
                "hidden": True, "began": False, "class": "B"}),
                "sequences": [[] if i == gone else e for i, e in enumerate(whole["sequences"])],
                "sums": [whole["sums"][0], f"{total:064x}"],
                "evidence": [whole["evidence"][0], [
                    [i, n - lost[i]] for i, n in whole["evidence"][1] if n > lost[i]]]}
            verifier.rows[7, "H1"] = row

            def mine(row: Json = row) -> None:
                checks._row(row, [run.counts(x) for x in row["evidence"]],
                            [[run.records[i] for i in e] for e in row["sequences"]])
            with self.subTest(at):
                if at == gone:
                    mine()
                    verifier.check_coverage()
                else:
                    with self.assertRaisesRegex(ValueError, "the look at 10: the records of other"):
                        mine()
                    with self.assertRaisesRegex(I.IntegrityError, "the look at 10"):
                        verifier.check_coverage()

    def test_changed_records_of_the_episodes(self) -> None:
        """A.10, 3: the records of every episode of an arm that asks are in the order in which they
        came, are the evidence of the looks, and give the triggers."""
        records = V.read_json(self.whole, "records.jsonl", True)

        def of(name: str, change: Callable[[List[List[int]]], Any]) -> Callable[[List[Any]], None]:
            def apply(rows: List[Any]) -> None:
                x = next(r for r in rows if r["arm"] == name and r["unit"] == 7)
                x["sequences"] = change(x["sequences"]) or x["sequences"]
            return apply
        whole = next(r for r in V.read_json(self.whole, "unit_arms.jsonl", True)
                     if (r["unit"], r["arm"]) == (7, "H1"))["sequences"]
        long = next(i for i, e in enumerate(whole) if len(e) > 2)
        ends = max(range(20), key=lambda i: len(whole[i]))
        first = next(i for i, r in enumerate(records) if r[0] == "initial" and i != whole[long][0]
                     and r[1] != records[whole[long][0]][1])
        for name, change, reason in (
                ("H1", lambda x: [None] and x.clear(), "records of other episodes"),
                ("H1", lambda x: x[:-1], "records of other episodes"),
                ("H1", lambda x: x + [x[0]], "records of other episodes"),
                ("H1", lambda x: x[long].clear(), "records of other episodes"),
                ("H1", lambda x: x[long].reverse(), f"episode {long}: its records"),
                ("H1", lambda x: x[long].pop(0) and None, f"episode {long}: its records"),
                ("H1", lambda x: x[long].append(x[long][0]), f"episode {long}: its records"),
                ("H1", lambda x: x[long].__setitem__(0, first), "does not follow the one before"),
                ("H1", lambda x: x[long].pop(1) and None, "does not follow|tell two episodes"),
                ("H1", lambda x: x[ends].append(x[ends][-1]), "does not follow|tell two episodes"),
                ("H1", lambda x: x.reverse(), "tell two episodes")):
            with self.subTest(reason):
                self.changed("unit_arms.jsonl", of(name, change), reason)
        # two episodes of as many attempts and primitive steps change places, over a look
        def over(rows: List[Any]) -> None:
            x, i, j = next((r, i, j) for r in rows if r["arm"] in I.LIVE
                           for words in [r["tally"]["lines"].split(" ")]
                           for i in range(10) for j in range(10, 20) if words[i] == words[j]
                           and sorted(r["sequences"][i]) != sorted(r["sequences"][j]))
            x["sequences"][i], x["sequences"][j] = x["sequences"][j], x["sequences"][i]
        self.changed("unit_arms.jsonl", over, "the evidence of the look at 10 is not that")

        # the evaluator reads them against the lines with its own code
        run = V.RawRun.load(self.whole)
        checks = V.Checks(run.texts[run.protocol["true"]], run.protocol["budget"])
        row = next(r for r in run.unit_arms if (r["unit"], r["arm"]) == (7, "H1"))
        told, moving = row["tally"], next(i for i, e in enumerate(whole) if any(
            records[r][0] == "step" and records[r][1] != records[r][3] for r in e))
        goal = next(i for i, x in enumerate(told["lines"].split(" ")) if x[0] == "g")

        def said(i: int, word: str, *stops: Json) -> Json:
            words = told["lines"].split(" ")
            return {**told, "stops": list(stops), "lines": " ".join([*words[:i], word, *words[i + 1:]])}
        read = I.read_lines(told, "the arm")
        at, here = read[goal], read[moving]
        none, late = f"n{at.made}.{at.whole}.{at.steps}", f"f{at.made}.{at.whole}.{at.steps}"
        verifier = I.Verifier(self.copy("lines"), stream, True, generator=generator)
        held = verifier.rows[7, "H1"]
        for name, sequences, tally, problem in (
                ("as it is", whole, told, None),
                ("a fault after the goal was seen", whole, said(goal, late, {
                    "episode": goal, "class": "B", "began": True}), None),
                ("a fault that hid nothing, after the goal", whole, said(goal, late, {
                    "episode": goal, "class": "A", "began": True}), f"episode {goal}: "),
                ("a fault in an attempt after the goal", whole, said(
                    goal, f"f{at.made + 1}.{at.whole}.{at.steps}",
                    {"episode": goal, "class": "B", "began": True}), f"episode {goal}: "),
                ("the goal, and another end", whole, said(goal, none), f"episode {goal}: "),
                ("a step less", [e[:-1] if i == long else e for i, e in enumerate(whole)], told,
                 f"episode {long}: "),
                ("a step less, and the last one is there", [
                    [*e[:1], *e[2:]] if i == long else e for i, e in enumerate(whole)], told,
                 f"episode {long}: "),
                ("moves without a primitive step", whole, said(moving, f"{here.end}{here.made}."
                                                               f"{here.whole}.0"), f"episode {moving}: "),
                ("an episode less", whole[:-1], told, "the records of other episodes")):
            with self.subTest(name):
                found = checks.sequences([[run.records[i] for i in e] for e in sequences], tally)
                if problem is None:
                    self.assertIsNone(found)
                    verifier.check_sequences("H1", {**held, "sequences": sequences, "tally": tally},
                                             set(), "here")
                    continue
                self.assertTrue(str(found).startswith(problem), found)
                with self.assertRaisesRegex(I.IntegrityError, "tell two episodes|the records of|"
                                                              "does not follow"):
                    verifier.check_sequences("H1", {**held, "sequences": sequences, "tally": tally},
                                             set(), "here")

        # an arm that asks nothing states none, and one that asks cannot be silent
        def swapped(rows: List[Any]) -> None:
            x = {r["arm"]: r for r in rows if r["unit"] == 7}
            x["S1"]["sequences"] = x["H1"]["sequences"]

        def silent(rows: List[Any]) -> None:
            next(r for r in rows if r["arm"] == "H1" and r["unit"] == 7)["sequences"] = None
        for bad in (swapped, silent):
            self.changed("unit_arms.jsonl", bad, "the records of its episodes")
        # the calls of an episode are at most the budget's
        verifier = I.Verifier(self.copy("budget"), stream, True, generator=generator)
        row = verifier.rows[7, "H1"]
        most = max(len(e) for e in whole) - 1
        verifier.protocol["budget"] = most
        verifier.check_sequences("H1", row, set(), "here")
        verifier.protocol["budget"] = most - 1
        with self.assertRaisesRegex(I.IntegrityError, "its records"):
            verifier.check_sequences("H1", row, set(), "here")

    def test_what_the_evaluator_refuses_in_a_run(self) -> None:
        """A.11, 1 to 4, where the evaluator reads the rows of a run, and where the runner reads the
        rows of a unit before it writes them: everything that `Checks` can say of a row stops both."""
        run = V.RawRun.load(self.whole)
        checks = V.Checks(run.texts[run.protocol["true"]], run.protocol["budget"])
        checks.run(run)

        def written(row: Json) -> Json:
            """The row of one unit alone, with its records written out (`V.unit_part`)."""
            return {**row, "evidence": [[[V.record_json(run.records[i]), n] for i, n in look]
                                        for look in row["evidence"]],
                    "sequences": None if row["sequences"] is None else [
                        [V.record_json(run.records[i]) for i in e] for e in row["sequences"]]}

        def shorter(x: Json) -> None:
            next(e for e in x["sequences"] if len(e) > 2).pop()

        def held(x: Json) -> None:
            x["tally"]["most"] += 1
        for arm, change, problem in (
                ("H1", None, None), ("S1", None, None),
                ("H1", shorter, "the records of another episode than its line"),
                ("H1", lambda x: x["sequences"].pop(), "the records of other episodes"),
                *((arm, lambda x: x["sums"].pop(), "the evidence of other looks")
                  for arm in ("H1", "S1")),
                ("S1", lambda x: x["evidence"].pop(), "the evidence of other looks"),
                ("S1", lambda x: (x["sums"].pop(), x["evidence"].pop()), "the evidence of other"),
                ("S1", lambda x: x["sums"].reverse(), "the look at 10: other records than"),
                ("S1", held, "another greatest number"),
                ("S1", lambda x: held(x["evaluations"][0]), "the evaluation at 10: another greatest"),
                ("S1", lambda x: x["evaluations"][0]["traces"].__setitem__(0, ""),
                 "the evaluation at 10: episode")):
            rows = json.loads(json.dumps(list(run.unit_arms)))
            row = next(r for r in rows if (r["unit"], r["arm"]) == (7, arm))
            if change is not None:
                change(row)
            for name, read in (
                    ("run", lambda: checks.run(dataclasses.replace(run, unit_arms=rows))),
                    ("part", lambda: checks.part({"row": written(row)}))):
                with self.subTest(arm=arm, problem=problem, name=name):
                    if problem is None:
                        read()
                        continue
                    with self.assertRaisesRegex(ValueError, f"^unit 7, {arm}.*{problem}"):
                        read()
        held_out = dict(run.held_out.items())
        unit = min(held_out)
        for change, problem in ((held, "another greatest number"),
                                (lambda x: x["records"].pop(), "the records of|other steps than")):
            x = json.loads(json.dumps({"tally": run.held_tallies[unit],
                                       "records": held_out[unit]}))
            change(x)
            with self.assertRaisesRegex(ValueError, f"^unit {unit}, held out: ({problem})"):
                checks.run(dataclasses.replace(
                    run, held_out={**held_out, unit: x["records"]},
                    held_tallies={**run.held_tallies, unit: x["tally"]}))

        # the verifier too, where a row has the evidence of fewer looks
        for change in (lambda x: x["sums"].pop(), lambda x: x["evidence"].pop(),
                       lambda x: (x["sums"].pop(), x["evidence"].pop())):
            def fewer(rows: List[Any]) -> None:
                change(next(r for r in rows if (r["unit"], r["arm"]) == (7, "S1")))
            self.changed("unit_arms.jsonl", fewer, "the evidence of other looks")

    def test_what_gives_a_trigger(self) -> None:
        """16.4, from the records alone and against the belief of the runtime: a greedy episode that
        did not reach the goal, one lost to a fault, and one that the model in force cannot explain."""
        verifier = I.Verifier(self.copy(), stream, True, generator=generator)
        row = verifier.rows[7, "H1"]
        found = verifier.triggers(row)
        self.assertEqual(found, row["deviations"])
        self.assertEqual([I.greedy(e) for e in range(641)],
                         [N.kind_of(e) == S.GREEDY for e in range(641)])
        greedy = [e for e in range(20) if I.greedy(e)]
        calm = next(e for e in greedy if e not in found)
        lost = verifier.triggers({**row, "faults": [[calm, "A"]]})
        self.assertEqual(lost, sorted([*found, calm]))
        other = next(e for e in range(20) if e not in greedy and e not in found)
        self.assertEqual(verifier.triggers({**row, "faults": [[other, "A"]]}), found)
        none = [list(e) for e in row["sequences"]]
        none[calm] = []                                     # nothing was recorded of it
        self.assertEqual(verifier.triggers({**row, "sequences": none}), lost)

    def test_tables_of_other_values(self) -> None:
        """A deployment whose tables file or planning digest is of other values than it states, with
        every digest, receipt and pointer written again."""
        real, here = compiled, sys.modules[__name__]
        verify(self.rechained(7, "S1", lambda chain_, texts: None))
        for wrong in (lambda a, b: (DP.sha256(b"other"), b), lambda a, b: (a, DP.sha256(b"other"))):
            with mock.patch.object(here, "compiled", lambda text, found: wrong(*real(text, found))):
                folder = self.rechained(7, "S1", lambda chain_, texts: None)
            with self.assertRaisesRegex(I.IntegrityError, "S1, deployment 1: the tables of another"):
                verify(folder)

    def test_changed_open_loop(self) -> None:
        """The heads and the log of a unit are two records: neither changes alone."""
        def unit(rows: List[Any], changed: bool) -> Json:
            return next(r for r in rows if bool(r["changes"]) == changed and not r["refused"])

        def silent(rows: List[Any]) -> None:
            unit(rows, True)["changes"] = []

        def moved(rows: List[Any]) -> None:
            unit(rows, False)["heads"][0][1] = "6" * 64

        def earlier(rows: List[Any]) -> None:
            x = unit(rows, True)
            x["heads"][0][1] = x["heads"][1][1]

        def nowhere(rows: List[Any]) -> None:
            unit(rows, True)["changes"][0]["look"] = 2

        def fewer(rows: List[Any]) -> None:
            unit(rows, False)["heads"].pop()

        def unordered(rows: List[Any]) -> None:
            unit(rows, False)["heads"].reverse()

        def beyond(rows: List[Any]) -> None:
            x = unit(rows, False)
            x["heads"].append([30, x["start"], evidence_of(x["model"], x["stream"], 30)])

        def other(rows: List[Any]) -> None:
            unit(rows, False)["start"] = "7" * 64

        def refused(rows: List[Any]) -> None:
            unit(rows, True)["refused"] = "a rule that it breaks"

        def not_moved(rows: List[Any]) -> None:         # an event, and the head as it was
            x = unit(rows, True)
            x["heads"][1][1] = x["start"]

        def one_arm(rows: List[Any]) -> None:           # a model refused in every unit
            x = unit(rows, False)
            for r in rows:
                if r["model"] == x["model"]:
                    r.update(NOTHING, refused="another rule")

        def more(rows: List[Any]) -> None:
            next(r for r in rows if r["refused"])["heads"].append([10, "6" * 64, "6" * 64])

        def arm(rows: List[Any]) -> None:
            unit(rows, False)["arm"] = "S0-100"
        def extra_arm(rows: List[Any]) -> None:         # the others are as registered
            rows.extend([{**r, "arm": "P"} for r in rows if r["arm"] == "S1" and not r["changes"]])
        for change, reason in ((extra_arm, "open-loop units differ"),
                               (silent, "another document"), (moved, "another document"),
                               (earlier, "another document"), (nowhere, "event of no look"),
                               (fewer, "looks"), (unordered, "looks"),
                               (beyond, "a look on other evidence"),
                               (other, "without its text|another model"),
                               (refused, "another model|refused"), (not_moved, "another document"),
                               (one_arm, "another model"), (more, "model that was refused"),
                               (arm, "open-loop units differ")):
            with self.subTest(change.__name__):
                self.changed("open_loop.jsonl", change, reason)

    def test_an_arm_that_refits_takes_the_scheduled_looks(self) -> None:
        """A look that an event brought is one of an arm that can answer the event, and it stands
        at a grid point up to the horizon."""
        verifier = I.Verifier.__new__(I.Verifier)
        verifier.protocol = {"looks": [10, 20, 40], "evaluation": {}, "held_out": 0, "open_loop": 0,
                             "open_loop_arms": [], "budget": 50}
        verifier.records, verifier.held, verifier.open_loop = [("initial", ())], {}, []
        true = I.Model(document("true"))
        verifier.reward, verifier.words, verifier.chains = I.Reward(true, 50), I.Words(true), {}
        verifier.horizon = 40
        between, grid = "between the scheduled ones", r"looks \["
        self.assertTrue({30, 60} <= set(I.GRID) and 15 not in I.GRID)
        for arm, ends, refused in (("P", (10, 20, 40), ""), ("P", (10, 20, 30, 40), between),
                                   ("P-nx", (10, 20, 30, 40), between), ("S1", (10, 20, 30, 40), ""),
                                   ("L", (10, 20, 30, 40), ""), ("S1", (10, 15, 20, 40), grid),
                                   ("S1", (10, 20, 40, 60), grid), ("S1", (10, 20, 40, 30), grid),
                                   ("S1", (10, 20, 20, 40), grid)):
            verifier.units = {0: {"unit": 0, "arms": [arm]}}
            verifier.held_tallies = {}
            verifier.rows = {(0, arm): {
                "tally": lined(["n0.0.0"] * 40), "complete": True, "faults": [], "fault_affected": False, "evaluations": [],
                "looks": [{"end": e} for e in ends], "episodes": [[1, "t", "p", 40]],
                "evidence": [[[0, b - a]] for a, b in zip((0, *ends), ends)],
                "sums": [total([[["initial", []], b - a]]) for a, b in zip((0, *ends), ends)],
                "sequences": [[0]] * 40 if arm in I.LIVE else None}}
            if refused:
                with self.assertRaisesRegex(I.IntegrityError, refused):
                    verifier.check_coverage()
            else:
                verifier.check_coverage()

    def test_the_edges_of_a_unit_in_its_row(self) -> None:
        """What the row of a unit says of its incorrect edges, against values set by hand: a wrong
        rule at one look that is taken back counts; an edge of the start does not, and its row says
        at which look it was gone; a start without one has no such look."""
        rows = {(r["unit"], r["arm"]): r for r in V.read_json(self.whole, "metrics.jsonl", True)}
        said = {k: (r["ever_introduced"], r["ever_incorrect"], r["start_incorrect"] > 0, r["cleared"])
                for k, r in rows.items()}
        self.assertEqual(said[3, "S1"], (True, True, False, None))
        self.assertEqual(said[0, "S1"], (False, False, False, None))
        repaired = {r["start"]: said[k] for k, r in rows.items() if r["arm"] == "S1"
                    and r["unit"] > 5 and r["recovered"]}
        self.assertEqual({s: x[:3] for s, x in repaired.items() if s in ("e00", "e01")}, {
            "e00": (False, True, True), "e01": (False, False, False)})
        self.assertIn(repaired["e00"][3], ENDS)
        self.assertIsNone(repaired["e01"][3])

    def test_every_set_has_its_own_stream(self) -> None:
        """The evaluator and the verifier name the set of the run in the stream of each analysis and of
        each interval of the open loop. Streams of the tests stand in for them."""
        folder, asked = self.copy(), []

        def instead(item: str, data: str = "final") -> Tuple[np.random.Generator, int]:
            asked.append((item, data))
            return stream(item)
        with mock.patch.object(T, "analysis_stream", lambda *of: instead(*of)[0]), \
                mock.patch.object(T, "B_REGISTERED", RESAMPLES):
            V.write_evaluation(folder)
        mine, asked[:] = list(asked), []
        with mock.patch.object(I, "registered_stream", instead):
            I.verify(sealed(folder), fixture=True, generator=generator)
        self.assertEqual({data for _, data in (*mine, *asked)}, {"synthetic"})
        self.assertLessEqual(set(mine), set(asked))
        self.assertTrue({f"open loop, {arm}" for arm in ("S1", "S0")} < {item for item, _ in mine})
        for item, data in mine:
            self.assertEqual(I.registered_stream(item, data)[0].bit_generator.state,
                             T.analysis_stream(item, data).bit_generator.state)
            self.assertNotEqual(I.registered_stream(item, data)[0].bit_generator.state,
                                I.registered_stream(item)[0].bit_generator.state)

    def test_the_order_of_the_manifests(self) -> None:
        """Each is written once, after the ones before it, and names them; times stand beside
        them and are not compared."""
        folder = self.copy()
        (folder / "times_raw.json").write_bytes(b'{"seconds": 3}\n')
        verify(folder)
        for kind in I.MANIFESTS:
            with self.assertRaises(FileExistsError):
                I.seal(folder, kind)
        (folder / I.manifest_name("metrics")).unlink()
        with self.assertRaisesRegex(FileExistsError, "deployments"):
            I.seal(folder, "deployments")
        with mock.patch.object(Path, "rename", side_effect=OSError(28, "no space")), \
                self.assertRaises(OSError):
            I.seal(folder, "metrics")                       # a cut leaves no half of a manifest
        self.assertFalse((folder / I.manifest_name("metrics")).exists())
        I.seal(folder, "metrics")
        verify(folder)
        (folder / I.manifest_name("deployments")).unlink()
        with self.assertRaisesRegex(I.IntegrityError, "manifests differ"):
            verify(folder)
        with self.assertRaises(FileExistsError):
            I.seal(folder, "deployments")
        path = folder / I.manifest_name("raw")          # an older manifest of the raw files
        stated = json.loads(path.read_bytes())
        shutil.copy(self.whole / I.manifest_name("deployments"), folder)
        stated["after"]["protocol"] = "0" * 64
        path.write_bytes(DP.canonical(stated) + b"\n")
        with self.assertRaisesRegex(I.IntegrityError, "manifest of raw does not follow"):
            verify(folder)
        before: List[str] = []                          # every one names all those before it
        for kind in I.MANIFESTS:
            stated = json.loads((self.whole / I.manifest_name(kind)).read_bytes())
            self.assertEqual(stated["after"], {k: DP.sha256(
                (self.whole / I.manifest_name(k)).read_bytes()) for k in before})
            before.append(kind)

    def test_item_10_counts_a_violation(self) -> None:
        """An episode under another deployment than the one in force is counted by both, and the
        item is missed."""
        folder = self.copy()
        rows = V.read_json(folder, "unit_arms.jsonl", True)
        x = next(r for r in rows if r["arm"] == "S1")
        first, second = x["episodes"][0], x["episodes"][1]
        first[3], second[3] = first[3] + 1, second[3] - 1          # one episode too long
        V.write_json(folder / "unit_arms.jsonl", rows, True)
        item = evaluated(folder)["items"]["10"]
        self.assertEqual((item["violations"], item["verdict"]), (1, V.MISSED))
        verify(sealed(folder))


# ── the benchmark ───────────────────────────────────────────────────────────────────────────
class TestTheBenchmark(Case):

    def run_of(self, set_: str = "final") -> Tuple[Path, Json]:
        """A small run on made-up data that is called final or validation, and its benchmark."""
        folder = synthetic(self.root / f"run-{set_}", null=2, injected=1, streams=2, open_loop=20,
                           set_=set_)
        evaluated(folder)
        path = beside(sealed(folder), "benchmark")
        self.assertEqual(verify(folder)["benchmark"], DP.sha256(path.read_bytes()))
        return folder, json.loads(path.read_bytes())

    def changed(self, name: str, change: Callable[[List[Any]], Any], reason: str,
                set_: str = "final", more: Callable[[Path], None] = lambda folder: None) -> None:
        """A file of a registered run changed, with `more` that has to follow it, and the evaluation and
        the manifests written again after it: the files agree with each other."""
        folder, _ = self.run_of(set_)
        lines = name.endswith("l")
        rows = V.read_json(folder, name, lines)
        rows = rows if lines else [rows]
        change(rows)
        V.write_json(folder / name, rows if lines else rows[0], lines)
        more(folder)
        evaluated(folder)
        with self.assertRaisesRegex(I.IntegrityError, reason):
            verify(sealed(folder))

    def test_what_a_run_is_computed_with(self) -> None:
        """Another step budget, other solver settings and other values of the true model."""
        for budget in (49, 51, 100):
            self.changed("protocol.json", lambda rows: rows[0].update(budget=budget),
                         "budget of the protocol")
        self.changed("protocol.json", lambda rows: rows[0].update(settings="0" * 64),
                     "settings of the protocol")

        def one(rows: List[Any]) -> None:
            rows[0]["settings"] = rows[0]["settings"].upper()
        self.changed("protocol.json", one, "settings of the protocol")

    def test_a_refused_model_is_refused_by_the_generator(self) -> None:
        """Item 3 leaves out the units of a refused model: the flag is the generator's answer and
        not the run's, in the units with an event above all."""
        def whole_model(rows: List[Any]) -> None:
            for r in rows:
                if r["model"] == "G600":
                    r.update(NOTHING, refused="a rule that it breaks")

        def another_rule(rows: List[Any]) -> None:
            for r in rows:
                if r["model"] == REFUSED:
                    r.update(refused="another rule")

        def not_flagged(rows: List[Any]) -> None:
            of = next(x for x in rows if x["refused"] is None and not x["changes"])
            for r in rows:
                if r["model"] == REFUSED:
                    r.update({k: of[k] for k in ("refused", *NOTHING)})

        def another_start(rows: List[Any]) -> None:
            rows[0].update(start=rows[7]["heads"][1][1])
            rows[0]["heads"] = [[end, rows[0]["start"], x] for end, _, x in rows[0]["heads"]]
        for change in (whole_model, another_rule, not_flagged, another_start):
            with self.subTest(change.__name__):
                self.changed("open_loop.jsonl", change, "the generator gives another model")

    def test_a_model_is_refused_on_all_of_its_streams(self) -> None:
        """One that is refused where it has an event alone is no result: the evaluator stops, and so
        does the verifier on files that somebody evaluated otherwise."""
        folder, _ = self.run_of()
        rows = V.read_json(folder, "open_loop.jsonl", True)
        event = next(r for r in rows if r["changes"])
        event.update(NOTHING, refused="a rule that it breaks")
        V.write_json(folder / "open_loop.jsonl", rows, True)
        with self.assertRaisesRegex(ValueError, "refused on some of its streams"):
            evaluated(folder)
        with self.assertRaisesRegex(I.IntegrityError, "the generator gives another model"):
            verify(sealed(folder))

    def test_the_open_loop_has_every_arm_of_the_benchmark(self) -> None:
        """On validation data the units of one arm left out, with the protocol that says so."""
        folder, _ = self.run_of("validation")
        rows = [r for r in V.read_json(folder, "open_loop.jsonl", True) if r["arm"] == "S1"]
        V.write_json(folder / "open_loop.jsonl", rows, True)
        evaluated(folder)
        with self.assertRaisesRegex(I.IntegrityError, "open-loop units"):
            verify(sealed(folder))
        verifier = I.Verifier.__new__(I.Verifier)       # and beside the benchmark itself
        verifier.benchmark = json.loads(beside(folder, "benchmark").read_bytes())
        verifier.protocol = V.read_json(folder, "protocol.json", False)
        verifier.units = {}
        whole = [{**r, "arm": arm} for r in rows for arm in LOOP_ARMS["validation"]]
        verifier.open_loop = whole
        verifier.check_benchmark()
        for wrong_ in (rows, whole[1:], [*whole, dict(whole[0], stream=99)]):
            verifier.open_loop = wrong_
            with self.assertRaisesRegex(I.IntegrityError, "not those of the benchmark"):
                verifier.check_benchmark()

    def test_a_unit_shows_the_evidence_that_is_registered(self) -> None:
        """Item 3 is met by the absence of events, so a unit has to show what it was given: every
        episode, from its own seed, model and values. The heads stay those of the start here, as
        those of an empty unit would be."""
        def unit(change: Callable[[Json], Any], first: int = 0) -> Callable[[List[Any]], None]:
            def changed(rows: List[Any]) -> None:
                change([r for r in rows if r["refused"] is None and not r["changes"]][first])
            return changed

        def looks(**fields: Any) -> Callable[[Json], None]:
            """Evidence of another name, another stream or another end at both looks."""
            def change(r: Json) -> None:
                of = {"name": r["model"], "stream": r["stream"], **fields}
                r["heads"] = [[end, head, evidence_of(of["name"], of["stream"], of.get("end", end))]
                              for end, head, _ in r["heads"]]
            return change

        def twice(rows: List[Any]) -> None:             # a stream in the place of the next one
            first = next(r for r in rows if r["stream"] == 0)
            second = next(r for r in rows if r["stream"] == 1 and r["model"] == first["model"])
            second.update({k: v for k, v in first.items() if k != "stream"})
        cases = {
            "no episode": (unit(lambda r: r.update(episodes=0)), "0 episodes"),
            "one": (unit(lambda r: r.update(episodes=1)), "1 episodes"),
            "all but one": (unit(lambda r: r.update(episodes=ENDS[-1] - 1)), "19 episodes"),
            "one too many": (unit(lambda r: r.update(episodes=ENDS[-1] + 1)), "21 episodes"),
            "another seed": (unit(lambda r: r.update(seed=r["seed"] + 1)), "another seed"),
            "a stream repeated": (twice, "another seed"),
            "other true values": (unit(lambda r: r.update(values="6" * 64)), "other true values"),
            "another stream's evidence": (unit(looks(stream=9)), "a look on other evidence"),
            "another model's evidence": (unit(looks(name="G699")), "a look on other evidence"),
            "the first look's evidence at both": (unit(looks(end=10)), "a look on other evidence"),
            "no evidence": (unit(lambda r: r.update(heads=[
                [e, h, DP.sha256(b"")] for e, h, _ in r["heads"]])), "a look on other evidence"),
            "an unnamed look": (unit(lambda r: r.update(heads=[
                [e, h, None] for e, h, _ in r["heads"]])), "a look on other evidence"),
            "another field": (unit(lambda r: r.update(note="whole")), "other fields")}
        folder, _ = self.run_of()
        whole = (folder / "open_loop.jsonl").read_bytes()
        for name, (change, reason) in cases.items():
            with self.subTest(name):
                rows = [json.loads(line) for line in whole.splitlines()]
                change(rows)
                V.write_json(folder / "open_loop.jsonl", rows, True)
                if "episodes" in reason:
                    with self.assertRaisesRegex(ValueError, "without its registered evidence"):
                        evaluated(folder)
                else:
                    evaluated(folder)
                with self.assertRaisesRegex(I.IntegrityError, reason):
                    verify(sealed(folder))
        (folder / "open_loop.jsonl").write_bytes(whole)
        evaluated(folder)
        verify(sealed(folder))
        # another sampler, or another generator, than the one that the verifier draws with
        for name in I.SOURCES:
            with mock.patch.object(I, "sources", return_value={**I.sources(), name: "0" * 64}):
                with self.assertRaisesRegex(I.IntegrityError, "the generator or the sampler"):
                    verify(folder)
        for name in I.SOURCES:
            self.changed("protocol.json", lambda rows: rows[0]["sources"].update({name: "0" * 64}),
                         "sources of the protocol")

    def test_the_units_are_drawn_by_the_registered_generator_and_sampler(self) -> None:
        """`registered_unit` on development models: what the runner draws, by code of its own."""
        self.assertIs(inspect.signature(I.Verifier.__init__).parameters["generator"].default, I.registered_unit)
        self.assertIs(inspect.signature(I.verify).parameters["generator"].default, I.registered_unit)
        ends, digests = (1, 10, 40), set()
        for index, k in ((0, 0), (0, 1), (7, 9), (39, 3)):
            model = D.generated_model(index)
            drawn = I.registered_unit("development", f"G{index}", k, ends)
            episodes = D.generated_episodes(index, k, 40)
            self.assertEqual(drawn, I.Drawn(
                None, DP.sha256(DP.canonical(model.document)),
                DP.sha256(DP.canonical(D.model_values(model))), D.generated_seed(index, k),
                {n: D.evidence_digest(episodes[:n]) for n in ends}))
            digests |= set(drawn.evidence.values())
        self.assertEqual(len(digests), 12)
        self.assertEqual(I.sources(), D.sources())
        for set_, name in (("development", "G40"), ("development", "G600"), ("development", "G-1"),
                           ("development", "G007"), ("final", "G599"), ("final", "G500"),
                           ("validation", "G600"), ("synthetic", "G0")):
            with self.assertRaises((I.IntegrityError, KeyError)):
                I.registered_unit(set_, name, 0, ends)

    def test_the_digest_of_the_evidence_reads_every_part(self) -> None:
        """Two episodes that differ in one field, or in their order, have two digests."""
        episodes = D.generated_episodes(3, 0, 6)
        long = next(e for e in episodes if e.transitions)
        t = long.transitions[0]
        step = [dataclasses.replace(t, **x) for x in (
            {"pre": frozenset({("x", ())})}, {"action": "Other"}, {"post": frozenset({("x", ())})},
            {"observation": "x"})]
        others = [dataclasses.replace(long, initial=frozenset({("x", ())})),
                  dataclasses.replace(long, offered=((), *long.offered[1:])),
                  dataclasses.replace(long, refused=(not long.refused[0], *long.refused[1:])),
                  *(dataclasses.replace(long, transitions=(x, *long.transitions[1:])) for x in step)]
        for digest in (D.evidence_digest, lambda es: DP.sha256(b"".join(map(I.line_of, es)))):
            self.assertEqual(len({digest([e]) for e in (long, *others)}), 8)
            self.assertNotEqual(digest(episodes), digest(episodes[::-1]))
            self.assertEqual(digest(episodes), D.evidence_digest(episodes))

    def test_what_refuses_a_generated_model(self) -> None:
        """A rule of the generator, or a refusal of the typed representation. Everything else that
        goes wrong stops the verifier, and it says nothing of the model."""
        refusals(self, I.broken_rule)

    def test_the_runner_and_the_verifier_refuse_the_same_models(self) -> None:
        """A generated document with one entry replaced: both name the same rule, both accept it, or
        both stop."""
        def said(check: Callable[[Json], Optional[str]], document: Json) -> Any:
            try:
                return check(document)
            except Exception as error:
                return type(error.__cause__ or error)
        kinds: Dict[str, int] = collections.Counter()
        for change, document_ in spoiled(C.generated_document(3, beyond=True)):
            mine = said(I.broken_rule, document_)
            self.assertEqual(mine, said(D.refusal, document_), change)
            kinds["stopped" if isinstance(mine, type) else "valid" if mine is None else
                  "loader" if mine.startswith("ValueError") else "rule"] += 1
        self.assertTrue(all(kinds[k] >= 25 for k in ("stopped", "valid", "loader", "rule")), kinds)

    def test_every_entry_that_the_run_must_have(self) -> None:
        """An entry of the manifest changed alone: the run is not the one it asks for."""
        folder, whole = self.run_of()
        verifier = I.Verifier(folder, stream, benchmark=beside(folder, "benchmark"),
                              policies=policy_files(folder), approved=beside(folder, "approved"),
                              committed=lambda path: None)

        def refused(change: Callable[[Json], Any], reason: str) -> None:
            verifier.benchmark = json.loads(json.dumps(whole))
            change(verifier.benchmark)
            # The evidence of the design is that of the changed manifest: it hides nothing.
            if re.match("starts|units", reason):
                verifier.benchmark = evidenced(verifier.benchmark, ())
            with self.assertRaisesRegex(I.IntegrityError, reason), I.well_formed():
                verifier.check_benchmark()
        verifier.check_benchmark()
        places = whole["seeds"]["ranges"]["final"]
        for reason, change in (
                ("true of the protocol", lambda b: b["populations"].update({
                    "true document": "0" * 64})),
                ("starts of the protocol", lambda b: b["populations"]["starts"][1].update(
                    document="0" * 64)),
                ("starts of the protocol", lambda b: b["populations"]["starts"][1].update(
                    group="regression")),
                ("starts of the protocol", lambda b: b["populations"]["starts"][0].update(
                    group="single")),
                ("starts of the protocol", lambda b: (
                    b["populations"]["starts"].pop(), b["units"]["final"].update(rows=[
                        r for r in b["units"]["final"]["rows"] if r["start"] != "r0"]))),
                ("starts of the protocol", lambda b: b["strata before the screen"].update(n0="E")),
                ("starts of the protocol", lambda b: b["after the screen"]["strata"].update(
                    b0="O")),
                ("planning-relevant starts than", lambda b: b["after the screen"]["gaps"].update(
                    e00=["1/100", "0"])),
                ("planning-relevant starts than", lambda b: b["after the screen"][
                    "planning-relevant"].pop()),
                ("a gap is missing", lambda b: b["after the screen"]["gaps"].pop("o0")),
                ("a gap is missing", lambda b: b["after the screen"]["gaps"]["o0"].pop()),
                ("not screened", lambda b: b["after the screen"]["strata"].pop("o0")),
                ("not screened", lambda b: b["after the screen"]["strata"].update(o0="E")),
                ("5 streams", lambda b: b["after the screen"].update({
                    "streams of a planning-relevant start": 5})),
                ("30 streams, which the evidence", lambda b: b["after the screen"].update({
                    "streams of a planning-relevant start": 30})),
                ("evidence of the design is not of 0 starts", lambda b: b["populations"]["starts"][
                    1].update(group="regression")),
                ("calibrated at other designs", lambda b: b["units"]["final"]["rows"][2].update(
                    stream=9, arms=[])),
                ("units of the protocol", lambda b: b["units"]["final"]["rows"][2].update(
                    stream=9)),
                ("units of the protocol", lambda b: b["units"]["final"]["rows"][2]["arms"].pop()),
                ("looks of the protocol", lambda b: b["refitting"]["scheduled looks"].pop()),
                ("evaluation of the protocol", lambda b: b["seeds"][
                    "evaluation indices by look"].update({"20": [1_000, 1_004]})),
                ("held_out of the protocol", lambda b: b["held-out"].update(episodes=31)),
                ("held_out of the protocol", lambda b: b["held-out"].update(sets=[])),
                ("open_loop of the protocol", lambda b: b["final B"].update({
                    "sampler streams of a model": 3})),
                ("open-loop units", lambda b: b["final B"].update(models=["G602", "G603"])),
                ("open_loop_arms of the protocol", lambda b: b["final B"].update(arms=["S0"])),
                ("budget of the protocol", lambda b: b[
                    "what a run is computed with"].update(budget=49)),
                ("another digest", lambda b: b["what a run is computed with"][
                    "solver settings"].update(max_steps=499)),
                ("settings of the protocol", lambda b: b["what a run is computed with"].update({
                    "solver settings": {}, "settings sha256": DP.sha256(b"{}")})),
                ("beyond the", lambda b: b["seeds"]["ranges"].update(final={
                    use: x[:len(x) // len(places["learning"])] for use, x in places.items()})),
                ("form", lambda b: b.pop("held-out"))):
            with self.subTest(reason):
                refused(change, reason)

    def test_the_values_of_the_first_deployment(self) -> None:
        """Arm T has the true values of the manifest, every other arm the prior means; what is
        deployed later is fitted."""
        folder, whole = self.run_of()
        verifier = I.Verifier(folder, stream, benchmark=beside(folder, "benchmark"),
                              policies=policy_files(folder), approved=beside(folder, "approved"),
                              committed=lambda path: None)

        def record(name: str, values_: DP.Values) -> Json:
            return {"record": {"document": bench(name).project(()).sha256,
                               "policy_sha256": whole["reference policy"]["sha256"],
                               "values": json.loads(DP.canonical(values_.to_json()))}}
        true, start = document("true"), document(REMOVALS[0])
        fitted = DP.fitted_values(true, episodes(1, 10))
        t, prior = record("true", true_values()), record("true", DP.prior_values(true))
        mine = record(REMOVALS[0], DP.prior_values(start))
        again = record("true", fitted)
        verifier.check_modes("T", [t], "x")
        verifier.check_modes("S1", [mine, again, again], "x")
        moved = json.loads(json.dumps(t))
        moved["record"]["values"]["parameters"][0]["value"] = "1/3"
        shifted = json.loads(json.dumps(mine))
        shifted["record"]["values"]["parameters"][0]["value"] = "1/3"
        named, called = json.loads(json.dumps(t)), json.loads(json.dumps(mine))
        named["record"]["values"]["mode"] = "prior means"       # the right values, a wrong name
        called["record"]["values"]["mode"] = "true values"
        for arm, chain_ in (("T", [named]), ("S1", [called]), ("T", [prior]), ("T", [moved]), ("T", [again]), ("S1", [t]),
                            ("P", [again]), ("START", [shifted]), ("S1", [mine, prior]),
                            ("S1", [mine, again, t])):
            with self.assertRaisesRegex(I.IntegrityError, "values of another mode"):
                verifier.check_modes(arm, chain_, "x")
        other = json.loads(json.dumps(t))
        other["record"]["policy_sha256"] = "0" * 64
        with self.assertRaisesRegex(I.IntegrityError, "than the registered reference"):
            verifier.check_modes("T", [other], "x")
        verifier.check_modes("S1", [{"record": {**mine["record"], "policy_sha256": "0" * 64}}], "x")
        verifier.benchmark = None                   # a fixture has no manifest to compare with
        verifier.check_modes("T", [moved], "x")

    def test_the_files_behind_the_manifest(self) -> None:
        """A.10, 6: a final run is verified after the committed files that its manifest follows from,
        and no other run has such files."""
        folder, b = self.run_of()
        checked, asked = mock.Mock(), []
        places = {"design": Path("some/design"), "validation": Path("some/run")}
        verify(folder, checked, committed=asked.append, **places)
        checked.assert_called_once_with(b, places["design"], places["validation"],
                                        beside(folder, "approved"))
        due = {places["design"] / n for n in (
            "screen.json", "screen_rows.jsonl.gz", "screen_source.json.gz", "study_input.json",
            "study_evidence.json", "study_evidence_regeneration_1.json",
            "study_comparison_regeneration_1.json", "study_evidence_regeneration_2.json",
            "study_comparison_regeneration_2.json")}
        due |= {places["validation"] / n for kind, files in I.MANIFESTS.items()
                for n in (*files, f"manifest_{kind}.json")}
        self.assertEqual({p for p in asked if self.root not in p.parents}, due)
        for path in sorted(due):
            def refusing(given: Path) -> None:
                I.require(given != path, f"{given.name} is not committed as it is")
            with self.assertRaisesRegex(I.IntegrityError, f"{path.name} is not committed"):
                verify(folder, checked, committed=refusing, **places)
        with self.assertRaisesRegex(I.IntegrityError, "the screen is another"):
            verify(folder, mock.Mock(side_effect=I.IntegrityError("the screen is another")))
        checked.reset_mock()
        verify(self.run_of("validation")[0], checked)
        fixture = synthetic(self.root / "fixture", null=2, injected=1, streams=2, open_loop=20)
        evaluated(fixture)
        verify(sealed(fixture), checked)
        checked.assert_not_called()
        # by default, the registered places
        self.assertEqual((I.DESIGN, I.VALIDATION_RUN), (D.DESIGN, D.VALIDATION_RUN))
        self.assertEqual(I.DESIGN.relative_to(I.ROOT).as_posix(), "docs/thesis/results/t15/design")

    def test_added_units_and_the_design(self) -> None:
        """The units of the planning-relevant starts of stratum E stand after the others, and a
        design is confirmatory where 13.6 has it."""
        _, b = self.run_of()
        b["after the screen"]["streams of a planning-relevant start"] = 30
        count = len(b["units"]["final"]["rows"])
        with mock.patch.object(I, "selected", lambda evidence, starts: (30, True)), \
                mock.patch.object(I, "exploratory", lambda *given: {}):
            found = I.expected(b, "final")
        self.assertEqual([(u["unit"], u["start"], u["stream"]) for u in found["units"][count:]],
                         [(count + i, "e00", 2 + i) for i in range(28)])
        self.assertEqual({tuple(u["arms"]) for u in found["units"][count:]},
                         {(*ARMS[:4], *D.FACTORS)})
        # 13.6 has no candidate for one start, whatever the evidence says of the units.
        evidenced(b, [])["after the screen"]["calibration"]["candidates"] = [
            {"units": 30, "cells": [], "power": None}]
        with self.assertRaisesRegex(I.IntegrityError, "no candidate"):
            I.expected(b, "final")

        def screened(starts: int, streams: int) -> Json:
            ids = [f"e{i:02d}" for i in range(starts)]
            c = json.loads(json.dumps(b))
            c["populations"]["starts"] = [{"id": s, "group": "single", "document": ""} for s in ids]
            c["strata before the screen"] = {s: "E" for s in ids}
            c["units"]["final"]["rows"] = [{"unit": 0, "start": ids[0], "stream": 1, "arms": []}]
            c["after the screen"] = {"strata": {}, "gaps": {s: ["1/20", "1/20"] for s in ids},
                                     "planning-relevant": ids, "calibration": None,
                                     "streams of a planning-relevant start": streams}
            return c
        good, weak, failed = ((), 400), ((), 319), (("C3",), 0)
        for starts, streams, tried in ((17, 40, [(40, *good)]), (22, 30, [(30, *good)]),
                                       (22, 40, [(30, *weak), (40, *good)]), (16, 2, []),
                                       (22, 2, [(30, *weak), (40, *failed)])):
            got = I.expected(evidenced(screened(starts, streams), tried), "final")
            self.assertEqual(got["selection"], {"starts": starts, "units": streams,
                                                "confirmatory": streams > 2})
            self.assertEqual(len(got["units"]), 1 + starts * (streams - 2))
        # streams that the evidence does not give, and evidence of other candidates than 13.6's
        for starts, streams, tried, reason in (
                (17, 2, [(40, *good)], "2 streams, which the evidence"),
                (17, 40, [(40, *weak)], "40 streams, which the evidence"),
                (22, 40, [(30, *good)], "40 streams, which the evidence"),
                (22, 40, [(40, *good)], "no evidence for the candidate of 30"),
                (22, 2, [(30, *weak)], "no evidence for the candidate of 40"),
                (22, 30, [(30, *good), (40, *good)], "after the selected one")):
            with self.assertRaisesRegex(I.IntegrityError, reason):
                I.expected(evidenced(screened(starts, streams), tried), "final")
        # a power study of a candidate whose calibration did not meet the standard
        c = evidenced(screened(22, 40), [(30, *failed), (40, *good)])
        first, second = c["after the screen"]["calibration"]["candidates"]
        self.assertIsNone(first["power"])
        I.expected(c, "final")
        first["power"] = second["power"]
        with self.assertRaisesRegex(I.IntegrityError, "a power study of 30 units, which failed"):
            I.expected(c, "final")
        for starts, units, reason in ((17, 30, "no evidence for the candidate of 40"),
                                      (16, 40, "no candidate")):
            c = evidenced(screened(starts, units), [])
            c["after the screen"]["calibration"]["candidates"] = [
                {"units": units, "cells": [], "power": None}]
            with self.assertRaisesRegex(I.IntegrityError, reason):
                I.expected(c, "final")

    def test_what_was_added_after_the_validation(self) -> None:
        """A.16, 4: the part of the manifest is demanded whole on final data, by what gives the units
        and before the files behind the manifest are read, and it is refused on validation data. The
        added arms stand after the others of every unit with S0; nothing else of a unit changes."""
        folder, b = self.run_of()
        rows, units = b["units"]["final"]["rows"], I.expected(b, "final")["units"]
        self.assertEqual(units, V.read_json(folder, "protocol.json", False)["units"])
        self.assertEqual([{**u, "arms": u["arms"][:len(r["arms"])]} for r, u in zip(rows, units)], rows)
        self.assertEqual([u["arms"][len(r["arms"]):] for r, u in zip(rows, units)],
                         [list(D.FACTORS) if "S0" in r["arms"] else [] for r in rows])
        self.assertEqual({"S0" in r["arms"] for r in rows}, {True, False})
        without = {k: v for k, v in b.items() if k != I.ADDED}
        self.assertEqual(I.before_the_screen(b), I.before_the_screen(without))
        self.assertEqual((I.ADDED, I.ADDED in json.loads(I.before_the_screen(b))), (D.ADDED, False))

        def changed(change: Callable[[Json], Any]) -> Json:
            out = json.loads(json.dumps(b))
            change(out[I.ADDED])
            return dict(out)
        wrong: List[Json] = [without, {**b, I.ADDED: None}, {**b, I.ADDED: {}}]
        wrong += [out for _, out in ((path, {**b, I.ADDED: x}) for path, x in spoiled(b[I.ADDED])
                                     if x != b[I.ADDED])]
        wrong += list(map(changed, (
            lambda x: x["arms"].remove("S0-1000"), lambda x: x["arms"].reverse(),
            lambda x: x["arms"].append("S0"), lambda x: x["comparisons"].pop(),
            lambda x: x["comparisons"].append(x["comparisons"][0]),
            lambda x: x["comparisons"][0].update(margin="-1/20"),
            lambda x: x["comparisons"][0].update({"discordant units at least": 10.0}),
            lambda x: x["comparisons"][1].update(strata=["E"]),
            lambda x: x.update({"level of a comparison": "1/140"}), lambda x: x.update(more=1))))
        self.assertGreater(len(wrong), 200)
        for x in wrong:
            for check in (lambda: I.expected(x, "final"),
                          lambda: I.check_handoff(x, Path("no/folder"), Path("no/run"))):
                with self.assertRaisesRegex(I.IntegrityError, "is not that of A.16"):
                    check()
        _, first = self.run_of("validation")
        self.assertNotIn(I.ADDED, first)
        with self.assertRaisesRegex(I.IntegrityError, "on validation data"):
            I.expected({**first, I.ADDED: b[I.ADDED]}, "validation")

        def one_less(rows: List[Any]) -> None:
            for u in rows[0]["units"]:
                u["arms"] = [a for a in u["arms"] if a != "S0-1000"]

        def none(rows: List[Any]) -> None:
            for u in rows[0]["units"]:
                u["arms"] = [a for a in u["arms"] if a not in D.FACTORS]

        def in_front(rows: List[Any]) -> None:
            for u in rows[0]["units"]:
                u["arms"].sort(key=lambda a: a not in D.FACTORS)

        def as_the_protocol(folder: Path) -> None:
            """The rows of the run too are those of these arms, in their order (A.19)."""
            place = {(u["unit"], arm): (n, i) for n, u in enumerate(V.read_json(
                folder, "protocol.json", False)["units"]) for i, arm in enumerate(u["arms"])}
            for name in ("unit_arms.jsonl", "deployments.jsonl"):
                rows = [r for r in V.read_json(folder, name, True) if (r["unit"], r["arm"]) in place]
                V.write_json(folder / name, sorted(
                    rows, key=lambda r: place[r["unit"], r["arm"]]), True)
        for change in (one_less, none, in_front):
            with self.subTest(change.__name__):
                self.changed("protocol.json", change, "the units of the protocol are not those",
                             more=as_the_protocol)

    def test_the_seeds(self) -> None:
        """Every range moved by one seed or onto another block is found, and a shared one between
        any two uses is found where the layout does not say what a use is."""
        _, whole = self.run_of()
        I.check_seeds(whole)

        def refused(change: Callable[[Json], Any], reason: str) -> None:
            b = json.loads(json.dumps(whole))
            change(b["seeds"])
            with self.assertRaisesRegex(I.IntegrityError, reason):
                I.check_seeds(b)
        for name, uses in whole["seeds"]["ranges"].items():
            for use in uses:
                refused(lambda s: s["ranges"][name].pop(use), "without its seeds")
                if name != "development":
                    refused(lambda s: s["ranges"][name].update(more=[[1, 2]]), "one too many")
                refused(lambda s: s["ranges"][name].update({use: []}), "without")
                for end in (0, 1):
                    def by_one(s: Json) -> None:
                        s["ranges"][name][use][-1][end] += 1
                    refused(by_one, "other seeds than registered")
        for seeds, reason in (([[20_000_639, 20_000_640]], "share the seed 20000639"),
                              ([[70_000_000, 70_000_000]], "share the seed 70000000"),
                              ([[5, 4]], "ends before"), ([[1, 9], [9, 12]], "share the seed 9")):
            refused(lambda s: s["ranges"]["development"].update(more=seeds), reason)
        refused(lambda s: s["generated models"]["final"]["G600"].update(streams=[7, 7]),
                "generated streams")
        for seed in (20_000_000, 20_000_639, 70_000_000):
            refused(lambda s: s["generated models"]["final"]["G600"].update(streams=[8, seed]),
                    f"a generated stream has the seed {seed}")
        refused(lambda s: s["ranges"].pop("validation"), "other sets than registered")
        refused(lambda s: s["ranges"].update(another={}), "other sets than registered")
        b = json.loads(json.dumps(whole))
        b["seeds"]["ranges"]["development"]["more"] = [[3, 5], [6, 8]]
        I.check_seeds(b)


# ── the two implementations, apart ──────────────────────────────────────────────────────────
class TestAgreement(unittest.TestCase):
    """What the verifier computes its own way, against the evaluator, on more documents than a run
    has."""

    def test_equivalence_and_structure(self) -> None:
        for name in ("wedge", "jam"):
            true = C.base_document(name)
            truth, mine = V.Truth(true), I.Model(true)
            states, calls = mine.reachable(), I.all_calls(mine)
            self.assertEqual((set(states), set(calls)), (set(truth.states), set(truth.calls)))
            documents = [true, *(r.document for r in removals(true)[0]), *self.changed(true)]
            recovered = 0
            for d in documents:
                family, used = truth.family(d), I.equal_in_meaning(mine, I.Model(d), states, calls)
                self.assertEqual(family.family, used is not None)
                if family.matching is not None:
                    recovered += 1
                    self.assertEqual(used, {n for _, n, _ in family.matching})
                self.assertEqual(
                    {(c, t.removeprefix("change:") if t.startswith("change") else t, x)
                     for c, t, x in truth.edges_of(d)},
                    {(c, t if t == "applicable" or t.startswith("obs:") else self.shown(t),
                      f"{x[0]}({','.join(x[1])})")
                     for c, t, x in I.structure(I.Model(d), states, calls)})
            self.assertGreater(recovered, 5)
            self.assertGreater(len(documents) - recovered, 20)

    def test_every_episode_that_an_executive_can_have(self) -> None:
        """A.11, 1. A small executive, three attempts and a backend with a limit of 30 steps, is
        followed through everything that can happen to it. Each implementation accepts exactly the
        episodes that this gives, among every end, number of attempts, of whole attempts and of
        primitive steps with every kind of stop."""
        budget, limit, walk = 3, 30, 21
        can = set()

        def end(letter: str, made: int, whole: int, steps: int, kind: Optional[str],
                began: bool = True) -> None:
            stop = (kind, began) if kind or steps == limit else None
            can.add((letter, made, whole, steps, stop))

        def follow(made: int, steps: int) -> None:
            """After so many whole attempts, not at the goal."""
            end("f", made, made, steps, "B")
            if made == budget:
                end("b", made, made, steps, None)
                return
            end("n", made, made, steps, None)
            end("f", made, made, steps, "A")
            for more in range(min(walk, limit - steps) + 1):
                end("f", made + 1, made, steps + more, "B")        # its result is missing
                if more:
                    end("g", made + 1, made + 1, steps + more, None)
                    end("f", made + 1, made + 1, steps + more, "B")
                if (made + 1, steps + more) not in seen:
                    seen[made + 1, steps + more] = True
                    follow(made + 1, steps + more)
        seen: Dict[Tuple[int, int], bool] = {}
        end("f", 0, 0, 0, "B", began=False)
        follow(0, 0)
        kinds = (None, (None, True), ("A", True), ("B", True), ("B", False))
        with mock.patch.object(I, "BACKEND_STEPS", limit), mock.patch.object(
                L, "BACKEND_STEPS", limit):
            for x in itertools.product("gnbf", range(6), range(6), range(limit + 2), kinds):
                letter, made, whole, steps, stop = x
                said = {"episodes": 1, "most": steps, "lines": f"{letter}{made}.{whole}.{steps}",
                        "stops": [] if stop is None else [{
                            "episode": 0, "end": I.ENDS[letter], "reason": "", "primitive": steps,
                            "limit": steps == limit, "hidden": stop[0] == "B", "began": stop[1],
                            "class": stop[0]}]}
                self.assertEqual(L.tally_problem(said, 1, budget) is None, x in can, x)
                try:
                    I.check_tally(said, 1, "a tally", budget=budget)
                except I.IntegrityError:
                    self.assertNotIn(x, can)
                else:
                    self.assertIn(x, can)
        self.assertGreater(len(can), 300)

    def test_what_no_tally_is(self) -> None:
        """A.11, 1. A tally of three episodes from episode 5, with one thing wrong at a time: the
        runner's reader says what, and the verifier refuses it too."""
        def stop(**more: Any) -> Json:
            return {"episode": 6, "end": "faulted", "reason": "x", "primitive": 5, "limit": False,
                    "hidden": False, "began": True, "class": "A", **more}
        whole = {"episodes": 3, "most": 7, "stops": [stop()], "lines": "g3.3.7 f2.2.5 n1.1.0"}
        none = {"episodes": 0, "most": 0, "stops": [], "lines": ""}
        for said, n in ((whole, 3), (none, 0)):
            self.assertIsNone(L.tally_problem(said, n, 50, 5))
            I.check_tally(said, n, "a tally", 5)
        fields, form = "other fields", "a line that is not in its form"
        many, most = "lines for 3 episodes", "primitive steps"
        greatest, place = "another greatest number", "a stop of no episode"
        shape = "a stop that is not in its form"
        for said, reason in (
                *((x, fields) for x in (None, 3, [], list(whole), "x", {**whole, "more": 1},
                                        {k: v for k, v in whole.items() if k != "most"})),
                *(({**whole, "episodes": x}, "other episodes") for x in (2, 4, 3.0, "3", None)),
                *(({**whole, "most": x}, most) for x in (7.0, -1, 201, "7", None)),
                *(({**whole, "most": x}, greatest) for x in (6, 8)),
                *(({**whole, "lines": x}, form) for x in (
                    None, 5, whole["lines"].split(" "), "g3.3.7  f2.2.5 n1.1.0",
                    " g3.3.7 f2.2.5 n1.1.0", "g3.3.7 f2.2.5 n1.1.0 ", "g3.3.7\tf2.2.5 n1.1.0",
                    "g3.3.7 f2.2.5 n1.1.0\n", "g3.3.7 f2.2.5 n01.1.0", "g3.3.7 f2.2.5 x1.1.0",
                    "g3.3.7 f2.2.5 n1.1", "g3.3.7 f2.2.5 n1.1.0.0", "g3.3.7 f2.2.5 n1.1.-0",
                    "g3.3.7 f2.2.5 n1.1.\u0660", "g3.3.7 f2.2.5 n1.1.\u00b2", "g3.3.7 f2.2.5 N1.1.0")),
                *(({**whole, "lines": x}, many) for x in (
                    "", "g3.3.7 f2.2.5", "g3.3.7 f2.2.5 n1.1.0 n1.1.0")),
                *(({**whole, "stops": x}, shape) for x in (
                    None, {}, [None], [list(stop())], [stop(more=1)], [stop(reason=None)],
                    [stop(primitive=5.0)], [stop(episode="6")], [stop(limit=0)],
                    [stop(began=1)], [stop(hidden=None)])),
                *(({**whole, "stops": x}, place) for x in (
                    [stop(), stop()], [stop(episode=4)], [stop(episode=8)],
                    [stop(episode=7), stop()])),
                *(({**whole, "stops": [stop(**x)]}, "the stop of episode 6") for x in (
                    {"class": "C"}, {"class": None}, {"end": "goal_reached"}, {"end": "other"},
                    {"hidden": True}, {"class": "B"}, {"primitive": 8}, {"primitive": -1},
                    {"limit": True}, {"began": False},
                    {"class": "B", "hidden": True, "began": False})),
                ({**whole, "most": 200, "lines": "g12.12.200 f2.2.5 n1.1.0"}, "at the limit")):
            with self.subTest(said=said):
                self.assertRegex(L.tally_problem(said, 3, 50, 5) or "", reason)
                with self.assertRaises(I.IntegrityError), I.well_formed():
                    I.check_tally(said, 3, "a tally", 5)
        # a tally of no episode has a text of no line, and not no text
        for lines in (None, 0, [], False):
            self.assertEqual(L.tally_problem({**none, "lines": lines}, 0, 50), form)
            with self.assertRaises(I.IntegrityError), I.well_formed():
                I.check_tally({**none, "lines": lines}, 0, "a tally")

        # the verifier's reader of the lines says it by itself, before anything else reads them
        for lines in (None, 5, ["n1.1.0"], "n1.1", "n1.1.0.0", "n1.1.-1", "n-1.1.0", "n1.1.0 ",
                      "n1.1.\u00b2"):
            with self.subTest(lines=lines), self.assertRaisesRegex(I.IntegrityError, "a tally"):
                I.read_lines({"lines": lines}, "a tally")

    def test_the_least_that_attempts_make(self) -> None:
        """A.11, 4. An accepted attempt of a short skill is one primitive step, and a walk is none or
        more; the walk that arrived is at least one; of an attempt whose result is missing nothing is
        known. Both readers, with the legitimate case beside the one that is not."""
        true = C.base_document("wedge")
        checks, reward = V.Checks(true, 50), I.Reward(I.Model(true), 50)
        short, walk = (next(chr(97 + i) for i, s in enumerate(reward.skills) if (s in I.SHORT) is x)
                       for x in (True, False))
        after = {"episode": 0, "class": "B"}
        for told, stops, text, fine in (
                ("g2.2.1", [], f"{walk}{walk}*", True),       # the first walk was of no step
                ("g2.2.1", [], f"{short}{walk}*", False), ("g2.2.2", [], f"{short}{walk}*", True),
                ("g2.2.23", [], f"{short}{walk}*", False), ("g2.2.22", [], f"{short}{walk}*", True),
                ("f1.0.0", [after], short, True), ("f1.0.1", [after], short, True),
                ("f1.0.2", [after], short, False), ("f1.1.0", [after], short, False),
                ("f1.1.0", [after], f"{walk}*", False), ("f1.1.1", [after], f"{walk}*", True),
                ("f1.1.0", [after], walk, True), ("f1.1.1", [{**after, "class": "A"}], f"{walk}*",
                                                  False),
                ("n1.1.0", [], short.upper(), True), ("n1.1.1", [], short.upper(), False),
                ("f1.0.0", [after], short.upper(), True), ("f1.0.1", [after], short.upper(), False)):
            said = {"episodes": 1, "lines": told, "stops": stops}
            with self.subTest(line=told, text=text):
                self.assertEqual(checks.attempts([text], said) is None, fine)
                if fine:
                    I.check_attempts(reward, [text], said, "an episode")
                else:
                    with self.assertRaises(I.IntegrityError):
                        I.check_attempts(reward, [text], said, "an episode")

    def test_every_attempt_that_an_executive_can_make(self) -> None:
        """A.11, 1 and 4; A.12, 3. An executive with two attempts, whose walks take two primitive steps
        at most, is followed through everything that can happen to it, with every skill of the problem.
        Each reader accepts exactly what this gives, among all attempts of up to two letters, every
        end, every number of complete attempts and of primitive steps, and every kind of fault."""
        budget, walk = 2, 2
        true = C.base_document("wedge")
        reward = I.Reward(I.Model(true), budget)
        letters = [(chr(97 + i), s in ("ClearJam", "CooperateOpen", "Inspect"))
                   for i, s in enumerate(reward.skills)]
        self.assertEqual(sorted({short for _, short in letters}), [False, True])
        can = set()

        def follow(text: str, steps: int) -> None:
            """After these complete attempts, not at the goal."""
            n = len(text)
            can.add((text, "f", n, steps, "B"))
            if n == budget:
                can.add((text, "b", n, steps, None))
                return
            can.update({(text, "n", n, steps, None), (text, "f", n, steps, "A")})
            for letter, short in letters:
                refused = text + letter.upper()
                can.add((refused, "f", n, steps, "B"))        # refused, and not observed
                follow(refused, steps)
                for more in range((1 if short else walk) + 1):
                    now = text + letter
                    can.add((now, "f", n, steps + more, "B"))           # no result or no observation
                    if more:                                            # and it was seen to arrive
                        can.add((f"{now}*", "f", n, steps + more, "B"))
                        can.add((f"{now}*", "g", n + 1, steps + more, None))
                        can.add((f"{now}*", "f", n + 1, steps + more, "B"))
                    if more or not short:
                        follow(now, steps + more)
        follow("", 0)
        every = [c for x, _ in letters for c in (x, x.upper())]
        texts = ["", *every, *(a + b for a in every for b in every)]
        texts += [f"{x}*" for x in texts if x and x[-1].islower()]
        tried = 0
        with mock.patch.object(I, "WALK", walk), mock.patch.object(L, "LONGEST_WALK", walk):
            checks = V.Checks(true, budget)                  # inside, since it keeps what it answers
            for text, end, less, steps, kind in itertools.product(
                    texts, "gnbf", (0, 1), range(2 * walk + 2), (None, "A", "B")):
                made = len(text.rstrip("*"))
                said = {"episodes": 1, "most": steps, "lines": f"{end}{made}.{made - less}.{steps}",
                        "stops": [] if kind is None else [{
                            "episode": 0, "end": I.ENDS[end], "reason": "", "primitive": steps,
                            "limit": False, "hidden": kind == "B", "began": True, "class": kind}]}
                fine, tried = (text, end, made - less, steps, kind) in can, tried + 1
                mine = made >= less and (checks.tally(said, 1) or checks.attempts([text], said)) is None
                try:
                    I.check_tally(said, 1, "x", budget=budget)
                    I.check_attempts(reward, [text], said, "x")
                    theirs = True
                except I.IntegrityError:
                    theirs = False
                self.assertEqual((mine, theirs), (fine, fine), (text, said))
                can.discard((text, end, made - less, steps, kind))
        self.assertFalse(can)                                # all that can happen was tried
        self.assertGreater(tried, 10_000)

    def test_a_short_skill_that_arrives_without_its_result(self) -> None:
        """The case of A.12, 3 by hand, for every skill: a fault of class B in the attempt that was
        seen to arrive. Without a primitive step it is no episode."""
        true = C.base_document("wedge")
        checks, reward = V.Checks(true, 50), I.Reward(I.Model(true), 50)
        for i, skill in enumerate(reward.skills):
            text = f"{chr(97 + i)}*"
            for steps, whole, fine in ((0, 0, False), (1, 0, True), (0, 1, False), (1, 1, True),
                                       (2, 1, skill not in I.SHORT), (2, 0, skill not in I.SHORT)):
                said = {"episodes": 1, "most": steps, "lines": f"f1.{whole}.{steps}", "stops": [{
                    "episode": 0, "end": "faulted", "reason": "", "primitive": steps, "limit": False,
                    "hidden": True, "began": True, "class": "B"}]}
                with self.subTest(skill=skill, steps=steps, whole=whole):
                    self.assertIsNone(checks.tally(said, 1))
                    I.check_tally(said, 1, "x")
                    self.assertEqual(checks.attempts([text], said) is None, fine)
                    if fine:
                        I.check_attempts(reward, [text], said, "x")
                        continue
                    with self.assertRaisesRegex(I.IntegrityError, "primitive steps, which these"):
                        I.check_attempts(reward, [text], said, "x")

    def test_equal_evaluations_in_every_order(self) -> None:
        """A.12, 1. Every three evaluations of two episodes, in every order, and larger sets with other
        keys between them. Both readers accept exactly the sets in which no index has two different
        episodes that no fault ended, so that the order decides nothing."""
        def evaluation(episodes_: Sequence[Tuple[str, str]]) -> Json:
            return {"traces": [t for _, t in episodes_], "tally": {
                "lines": " ".join(w for w, _ in episodes_)}}

        def fine(found: Sequence[Tuple[Any, Sequence[Tuple[str, str]]]]) -> bool:
            calm: Dict[Any, set] = {}
            for key, episodes_ in found:
                for i, x in enumerate(episodes_):
                    if x[0][0] != "f":
                        calm.setdefault((key, i), set()).add(x)
            return all(len(x) == 1 for x in calm.values())

        def both(found: Sequence[Tuple[Any, Sequence[Tuple[str, str]]]]) -> bool:
            made = [(f"evaluation {n}", key, evaluation(x)) for n, (key, x) in enumerate(found)]
            calm: Dict[Any, V.Calm] = {}
            mine = [calm.setdefault(key, V.Calm()).add(where, e) for where, key, e in made]
            try:
                I.check_twins(made)
            except I.IntegrityError as error:
                self.assertIn("two outcomes", str(error))
                self.assertNotEqual(set(mine), {None}, found)
                return False
            self.assertEqual(set(mine), {None}, found)
            return True
        # a fault before anything and one later; an episode; another trace; another line; both others
        kinds = (("f0.0.0", ""), ("f1.0.3", "d"), ("g2.2.5", "dc*"), ("g2.2.5", "ec*"),
                 ("g2.2.6", "dc*"), ("n0.0.0", ""))
        every = list(itertools.product(kinds, repeat=2))
        decided = collections.Counter()
        for three in itertools.combinations_with_replacement(every, 3):
            due = fine([("k", x) for x in three])
            decided[due] += 1
            for order in set(itertools.permutations(three)):
                self.assertEqual(both([("k", x) for x in order]), due, order)
        self.assertGreater(min(decided[True], decided[False]), 1_000)
        rng, seen = random.Random(151), collections.Counter()
        for _ in range(3_000):
            some = [(rng.choice("ab"), [rng.choices(kinds, (6, 3, 12, 1, 1, 1))[0] for _ in range(3)])
                    for _ in range(rng.randint(2, 6))]
            due = fine(some)
            seen[due] += 1
            for _ in range(3):
                rng.shuffle(some)
                self.assertEqual(both(some), due, some)
        self.assertGreater(min(seen[True], seen[False]), 300)
        # what is said of two that differ names both, and not the one with the fault between them
        a, b, c = (evaluation([x]) for x in (kinds[2], kinds[0], kinds[5]))
        calm = V.Calm()
        self.assertEqual([calm.add(n, e) for n, e in (("one", b), ("two", a), ("three", c))],
                         [None, None, "two in the episode at 0"])
        with self.assertRaisesRegex(I.IntegrityError, "at 0: another one in two than in three"):
            I.check_twins([("one", 1, b), ("two", 1, a), ("three", 1, c)])

    def test_every_arrival_that_a_fault_can_hide(self) -> None:
        """A.12, 2. Collections of up to three episodes, of every kind that has a line, with every
        number of arrivals among their records. Both readers accept exactly those of episodes that
        the executive can have: all that ended at the goal, and none, some or all of those that a
        fault of class B ended after a whole attempt that moved something."""
        true = C.base_document("wedge")
        checks, words = V.Checks(true, 50), I.Words(I.Model(true))
        start = min(words.starts, key=sorted)
        goal = next(s for s in I.Model(true).reachable() if words.true.g.is_goal(s))
        call, good = sorted(words.calls)[0], tuple(sorted(some)[0] for some in words.symbols)
        idle, arriving = (("step", start, call, post, good) for post in (start, goal))
        # an episode: its line, the class of its fault, whether it began, and whether its records arrive
        kinds: Sequence[Tuple[str, Optional[str], bool, Tuple[bool, ...]]] = (
            ("g2.2.3", None, True, (True,)), ("g1.1.1", None, True, (True,)),
            ("n2.2.3", None, True, (False,)), ("n0.0.0", None, True, (False,)),
            ("f0.0.0", "B", False, (False,)),                       # the reset failed
            ("f0.0.0", "B", True, (False,)),                        # before an attempt
            ("f1.0.2", "B", True, (False,)),                        # in the first attempt
            ("f3.2.5", "B", True, (False,)),                        # in an attempt after others
            ("f2.2.0", "B", True, (False,)),                        # nothing was moved
            ("f2.2.3", "A", True, (False,)),                        # nothing was drawn
            ("f2.2.3", "B", True, (False, True)), ("f1.1.1", "B", True, (False, True)))
        decided = collections.Counter()
        for some in itertools.chain.from_iterable(
                itertools.combinations_with_replacement(kinds, n) for n in (1, 2, 3)):
            lines = [x[0] for x in some]
            stops = [{"episode": i, "end": "faulted", "reason": "", "primitive": int(
                w.rpartition(".")[2]), "limit": False, "hidden": kind == "B", "began": began,
                "class": kind} for i, (w, kind, began, _) in enumerate(some) if kind is not None]
            said, first = lined(lines, *stops), 640              # the same slice of a longer tally
            before = lined(["n0.0.0"] * first + lines, *({**s, "episode": s["episode"] + first}
                                                         for s in stops))
            told = I.read_lines(said, "x")
            begun, whole = sum(x[2] for x in some), sum(x.whole for x in told)
            can = {sum(x) for x in itertools.product(*(x[3] for x in some))}
            for arrivals in range(min(begun, whole) + 1):
                records = {r: n for r, n in ((("initial", start), begun), (arriving, arrivals),
                                             (idle, whole - arrivals)) if n}
                added = total([[V.record_json(r), n] for r, n in records.items()])
                mine = [checks.evidence(records, said, added) is None,
                        checks.evidence(records, before, added, first, first + len(some)) is None]
                for tally, at in ((said, 0), (before, first)):
                    try:
                        words.check([(I.fixed(V.record_json(r)), n) for r, n in records.items()],
                                    told, tally["stops"], added, "x", at)
                        mine.append(True)
                    except I.IntegrityError:
                        mine.append(False)
                self.assertEqual(mine, [arrivals in can] * 4, (some, arrivals))
                decided[arrivals in can] += 1
        self.assertGreater(min(decided.values()), 500)
        self.assertIsNone(checks.tally(said, len(some)))
        # by episode: the records of each in their order, where two whole attempts are one step and
        # another, and the second one arrives
        for line_, kind, began, arrive in kinds:
            told, = I.read_lines({"lines": line_}, "x")
            if told.whole != 2:
                continue
            stop = [] if kind is None else [{"episode": 0, "class": kind, "began": began}]
            for last, arrives in ((idle, False), (arriving, True)):
                with self.subTest(line=line_, kind=kind, arrives=arrives):
                    self.assertEqual(checks.sequences(
                        [[("initial", start), idle, last]], {"lines": line_, "stops": stop}) is None,
                        arrives in arrive)

    def test_what_no_record_is(self) -> None:
        """A.11, 3. A step of the fixed problem with one word of it changed, and what a start model
        would contradict, which stays a record."""
        true = C.base_document("wedge")
        checks, words = V.Checks(true, 50), I.Words(I.Model(true))
        start = next(iter(words.starts))
        at = next(f for f in sorted(words.facts) if f[1])
        call = sorted(words.calls)[0]
        good = tuple(sorted(some)[0] for some in words.symbols)
        self.assertGreater(len(good), 0)
        self.assertEqual(checks._initial, words.starts)
        self.assertEqual((checks._facts, checks._calls), (words.facts, words.calls))
        self.assertEqual(checks._symbols, [set(s) for s in words.symbols])

        def both(record: E.Record) -> bool:
            mine = checks.known(record)
            try:
                words.read(I.fixed(V.record_json(record)), "a record")
            except I.IntegrityError:
                self.assertFalse(mine, record)
            else:
                self.assertTrue(mine, record)
            return mine
        other = frozenset({(at[0], ("nobody", *at[1][1:]))})
        named = frozenset({("nothing", at[1])})
        self.assertTrue(both(("initial", start)))
        self.assertFalse(both(("initial", frozenset(words.facts))))
        self.assertTrue(both(("step", start, call, start, good)))
        self.assertTrue(both(("step", start, call, frozenset(words.facts), good)))   # no model's rule
        for pre, name, post, symbols in (
                (start | other, call, start, good), (start, call, start | other, good),
                (start | named, call, start, good), (start, call, start | named, good),
                (start, "Nothing()", start, good), (start, call, start, ()),
                (start, call, start, good[:-1]), (start, call, start, (*good, good[-1])),
                (start, call, start, (*good[:-1], "nothing"))):
            self.assertFalse(both(("step", pre, name, post, symbols)), (pre, name, post, symbols))
        # as the files have them, a record of another kind and one with more in it
        step = V.record_json(("step", start, call, start, good))
        words.read(I.fixed(step), "a record")
        for wrong in (["move", *step[1:]], [*V.record_json(("initial", start)), "x"]):
            with self.assertRaisesRegex(I.IntegrityError, "cannot have"):
                words.read(I.fixed(wrong), "a record")

    def test_episodes_without_a_step(self) -> None:
        """The records in their order, of an episode that had no plan and of one that a fault ended
        at the reset: neither has a step, and a step in one of them is another episode's."""
        checks = V.Checks(C.base_document("wedge"), 50)
        words = I.Words(I.Model(C.base_document("wedge")))
        start = next(iter(words.starts))
        step = ("step", start, sorted(words.calls)[0], start,
                tuple(sorted(some)[0] for some in words.symbols))
        said = {"episodes": 2, "most": 0, "lines": "n0.0.0 f0.0.0", "stops": [{
            "episode": 1, "end": "faulted", "reason": "x", "primitive": 0, "limit": False,
            "hidden": True, "began": False, "class": "B"}]}
        self.assertIsNone(checks.tally(said, 2))
        self.assertIsNone(checks.sequences([[("initial", start)], []], said))
        for bad in ([[("initial", start), step], []], [[("initial", start)], [step]]):
            self.assertIn("another episode than its line", checks.sequences(bad, said) or "")
        self.assertIn("other episodes", checks.sequences([[("initial", start)]], said) or "")
        # the two episodes in looks of their own: the reset is of the second one alone
        begun = {("initial", start): 1}
        one, none = f"{V.record_number(('initial', start)):064x}", "0" * 64
        self.assertIsNone(checks.evidence(begun, said, one, 0, 1))
        self.assertIsNone(checks.evidence({}, said, none, 1, 2))
        for records, digest, at in (({}, none, 0), (begun, one, 1)):
            self.assertIn("other episodes",
                          checks.evidence(records, said, digest, at, at + 1) or "")

    @staticmethod
    def shown(target: str) -> str:
        import ast
        name, args = ast.literal_eval(target)
        return f"{name}({','.join(args)})"

    @staticmethod
    def changed(true: Json) -> Iterable[Json]:
        """Every outcome case relaxed, alone and with a second parameter for one of the first."""
        lineage = P.open_lineage(true)
        labels = {"Goto/outcome": ("arrived", "refused"),
                  "ClearJam/outcome": ("freed", "unchanged"),
                  "CooperateOpen/outcome": ("opened", "stuck")}
        for node, pair in labels.items():
            for case in lineage.ids(node):
                for way in (pair, pair[::-1]):
                    applied = P.apply(lineage, (P.AddParameter("learned_1", FRESH),
                                                P.SetDistribution(node, case, Bernoulli(
                                                    "learned_1", *way))))
                    if isinstance(applied, P.Applied):
                        yield applied.document()

    def agree(self, start: str, events: Tuple[H.Event, ...]) -> List[Json]:
        """The verifier's replay of a log against the projection of `pomdp.changes`, with the
        changes that rest on one that is gone."""
        shown = bench(start).project(events)
        got, entries, out = I.replayed(document(start), I.in_effect([e.to_json() for e in events]))
        self.assertEqual((DP.sha256(DP.canonical(got)), entries, out), (
            shown.sha256, shown.to_json()["entries"], {n for n, _ in shown.refused}))
        return entries

    def test_the_replay_of_a_log(self) -> None:
        """Random logs with everything the rules write: relaxations, tested changes on the cases
        that other changes made, withdrawals, rollbacks of each and of what depends on them. After
        every event the verifier's own replay gives the document and the lineage entries of
        `pomdp.changes`."""
        rng, seen = random.Random(15), collections.Counter()
        for name in REMOVALS:
            for _ in range(8):
                events: Tuple[H.Event, ...] = ()
                for _ in range(10):
                    for e in self.one_more(bench(name), events, rng, seen):
                        events += (e,)
                        self.agree(name, events)
        for x in ("F1", "T", "on a made case", "withdrawal", "rolled back",
                  "withdrawn with another"):
            self.assertGreater(seen[x], 0, x)

    def test_the_replay_states_a_change_again(self) -> None:
        """Two hand-built logs. A change on a case that another change made, when a change before
        both goes: the case has another identifier. And a new parameter whose name a restored
        relaxation takes back: it has another name."""
        base = bench("true")

        def change(events: Tuple[H.Event, ...], category: str, name: str, last: Callable[
                [P.Lineage], P.Operation]) -> Tuple[H.Event, ...]:
            head = base.project(events)
            step = (P.AddParameter(name, FRESH), last(head.lineage))
            return events + (H.Event(len(events), H.CHANGE, 0, 10, **H.stated(
                head, category, step, P.apply(head.lineage, step))),)

        def split(node: str, at: int, name: str, atom: str) -> Callable[[P.Lineage], P.Operation]:
            pair = ("arrived", "refused") if node[0] == "G" else ("freed", "unchanged")
            return lambda lineage: P.SplitCase(node, lineage.ids(node)[at], literal(atom),
                                               Bernoulli(name, *pair))

        def back(events: Tuple[H.Event, ...], refers: int) -> Tuple[H.Event, ...]:
            return events + (H.Event(len(events), H.STATUS, 0, 10, refers=refers,
                                     status=H.ROLLED_BACK, details='{"rule":"R1"}'),)
        log_ = change((), "T", "learned_1", split("ClearJam/outcome", -1, "learned_1", "open(door)"))
        log_ = change(log_, "T", "learned_2", split("Goto/outcome", -1, "learned_2", "open(door)"))
        made = base.project(log_).lineage.entries[-1].id_map.created[0]
        at = base.project(log_).lineage.ids("Goto/outcome").index(made)
        log_ = change(log_, "T", "learned_3", split("Goto/outcome", at, "learned_3",
                                                    "jammed(door)"))
        self.assertEqual([n[1] for n in log_[2].names], [1])
        before, after = self.agree("true", log_), self.agree("true", back(log_, 0))
        self.assertEqual([x["event"] for x in after], [1, 2])
        self.assertNotEqual(before[2]["operations"], after[1]["operations"])

        for name, other in (("learned_1", "learned_2"), ("learned_2", "learned_1")):
            relax = change((), "F1", name, lambda lineage: P.SetDistribution(
                "Goto/outcome", lineage.ids("Goto/outcome")[0],
                Bernoulli(name, "arrived", "refused")))
            gone = relax + (H.Event(1, H.WITHDRAW, 0, 10, refers=0, category="W"),)
            self.assertEqual(self.agree("true", gone), [])
            with_ = change(gone, "T", name, split("ClearJam/outcome", -1, name, "open(door)"))
            restored = self.agree("true", back(with_, 1))
            self.assertEqual([x["operations"][0]["name"] for x in restored], [name, other])

        # a change with the parameter of another one, which `apply` refuses without that one
        first = change((), "T", "learned_1", split("ClearJam/outcome", -1, "learned_1", "open(door)"))
        head = base.project(first)
        step = (split("Goto/outcome", -1, "learned_1", "open(door)")(head.lineage),)
        both = first + (H.Event(1, H.CHANGE, 0, 10, **H.stated(
            head, "T", step, P.apply(head.lineage, step))),)
        self.assertEqual([x["event"] for x in self.agree("true", both)], [0, 1])
        self.assertEqual(self.agree("true", back(both, 0)), [])
        self.assertEqual(base.project(back(both, 0)).refused[0][0], 1)

    @staticmethod
    def one_more(base: H.Bench, events: Tuple[H.Event, ...], rng: random.Random,
                 seen: "collections.Counter[str]") -> Tuple[H.Event, ...]:
        """The next events of a random log."""
        head, n = base.project(events), len(events)
        got = [e.to_json() for e in events]
        live = I.in_effect(got)
        now = I.statuses(got)
        off = [e for e in got if e["kind"] == "withdrawal" and now[e["number"]] in I.IN_EFFECT]
        relaxed = [e for e in live if e["category"] == "F1"]
        what = rng.choice(["F1", "T", "T", "back", "withdraw"])
        if what == "back" and live + off:
            free = [x for x in live[:-1] if not base.project(events, frozenset({
                x["number"]})).refused]             # nothing after it names a case of it
            e = rng.choice(free) if free and rng.random() < 0.5 else (live + off)[0]
            seen["withdrawal rolled back" if e in off else "rolled back"] += 1
            out = [H.Event(n, H.STATUS, 0, 10, refers=e["number"], status=H.ROLLED_BACK,
                           details='{"rule":"R1"}')]
            for dependent, _ in base.project(events, frozenset({e["number"]})).refused:
                seen["withdrawn with another"] += 1
                out.append(H.Event(n + len(out), H.STATUS, 0, 10, refers=dependent,
                                   status=H.WITHDRAWN, details=json.dumps({"with": e["number"]})))
            return tuple(out)
        if what == "withdraw" and relaxed:
            e = rng.choice(relaxed)
            if base.project(events + (H.Event(n, H.WITHDRAW, 0, 10, refers=e["number"],
                                              category="W"),)).refused:
                return ()
            seen["withdrawal"] += 1
            return (H.Event(n, H.WITHDRAW, 0, 10, refers=e["number"], category="W"),)
        lineage = head.lineage
        node = rng.choice(("Goto/outcome", "ClearJam/outcome"))
        made = [c for c in lineage.ids(node) if "#" not in c]        # by another change
        case, pair = rng.choice(made or lineage.ids(node)), {
            "Goto/outcome": ("arrived", "refused"), "ClearJam/outcome": ("freed", "unchanged")}[node]
        name = f"learned_{rng.randint(1, 3)}"
        taken = {p["name"] for p in head.document()["domain"].get("parameters") or []}
        relax = what == "F1"
        if name in taken or relax and len(H.case_distributions(lineage)[node, case].labels) != 1:
            return ()                       # a relaxation is of a case with one label
        step: Tuple[P.Operation, ...] = (P.AddParameter(name, FRESH), (
            P.SetDistribution(node, case, Bernoulli(name, *pair)) if relax else P.SplitCase(
                node, case, literal(rng.choice(("jammed(door)", "open(door)"))),
                Bernoulli(name, *pair))))
        try:
            fields = H.stated(head, "F1" if relax else "T", step, P.apply(lineage, step))
        except P.PatchRefused:
            return ()
        seen["F1" if relax else "T"] += 1
        seen["on a made case"] += bool(fields["names"])
        return (H.Event(n, H.CHANGE, 0, 10, **fields),)

    def test_returns_and_predictions(self) -> None:
        rules = V.Rules.of(C.base_document("wedge"), 50)
        reward = I.Reward(I.Model(C.base_document("wedge")), 50)
        rng = random.Random(1)
        for _ in range(300):
            text = "".join(rng.choice("abcdeABCDE") for _ in range(rng.randrange(50)))
            for t in (text, text + rng.choice("abcde") + "*"):
                self.assertEqual(reward(t), V.episode_return(rules, V.decode(rules, t)))
        for bad in ("a*b", "z", "A*", "a" * 51, "1", "*", "*a", "a**", "a*b*", "a ", "f", "F", "a\n",
                    "\u0430", 7, None, ["a"]):
            with self.assertRaises(I.IntegrityError), I.well_formed():
                reward(bad)                               # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "no episode has the attempts"):
                V.decode(rules, bad)                      # type: ignore[arg-type]
        for name in ("true", "wrong", *REMOVALS):
            model = I.Model(document(name))
            for seed in range(3):
                learned, held = counted(seed, 20), counted(50 + seed, 30)
                rows = [[(V.record_json(r), n) for r, n in x.items()] for x in (learned, held)]
                counts, (exponents, impossible) = (I.tally(model, rows[0])[0],
                                                   I.tally(model, rows[1]))
                theirs = V.Prediction(document(name), learned)
                self.assertEqual(impossible, sum(n for r, n in held.items()
                                                 if theirs.impossible(r)))
                shared = {r: n for r, n in held.items() if not theirs.impossible(r)}
                self.assertEqual(I.predictive(model.priors, counts, exponents),
                                 theirs.score(shared))

    def test_the_statistics(self) -> None:
        """Samples of the shapes the endpoints have: ties, starts without variance, one large
        loss."""
        rng = random.Random(3)
        shapes: List[Callable[[], F]] = [
            lambda: F(rng.randrange(-3, 5), 10), lambda: F(rng.choice((-1, 0, 0, 1, 1))),
            lambda: F(1, 20) if rng.random() < 0.97 else F(-9, 10)]
        judged = 0
        for item in I.ITEMS:
            for k, shape in enumerate(shapes * 2):
                sample = [[shape() for _ in range(rng.choice((4, 12)))] for _ in range(6)]
                if k == 3:
                    sample[0] = [F(0)] * 5
                label = ("test", "agreement", item, str(k))
                theirs = T.analyse(T.sample_of(sample), T.ENDPOINTS[item], T.generator(*label), 399)
                mine = I.tested(sample, item, 0, T.generator(*label), 399)
                self.assertEqual(theirs.not_evaluable, mine.refused)
                if theirs.p is not None and not mine.refused:
                    judged += 1
                    self.assertEqual(theirs.p, mine.p, (item, k))
                    self.assertAlmostEqual(theirs.t, mine.t, 6)
                    self.assertEqual(theirs.estimate, mine.estimate)
        self.assertGreater(judged, 40)
        self.assertEqual({s: T.candidates(s) for s in range(1, 31) if T.candidates(s)}, I.DESIGNS)
        self.assertEqual([I.Verifier.allowed(n) for n in (1_000, 990, 980, 59, 58)],
                         [T.largest_count(n, F(1, 20)) for n in (1_000, 990, 980, 59, 58)])
        self.assertEqual(I.Verifier.allowed(1_000), 38)

    def test_differences_of_one_unit_of_the_lattice(self) -> None:
        """Differences of 10^-9 are differences. Alternating 0 and 1 at that scale gives what it
        gives at the scale 1, in both directions, with starts of unequal size, and where the shifts
        of two starts cancel. By hand: of four pairs, 0 1 0 1, a resample draws four times 1 with
        probability 1/16; it has no spread and lies above the mean, so it is infinite, and the
        endpoint is not evaluable."""
        shapes: Dict[str, List[List[int]]] = {
            "four": [[0, 1, 0, 1]], "ten": [[0, 1] * 5], "unequal": [[0, 1] * 2, [1, 0, 0] * 3],
            "cancels": [[0, 1] * 5, [0, -1] * 5], "one": [[0] * 9 + [1], [0, 1] * 5]}
        judged = 0
        for name, shape in shapes.items():
            for item, sign in (("6", 1), ("6", -1), ("11a", 1), ("9", 1), ("5", -1)):
                results = []
                for scale in (1, 10 ** 9):
                    sample = [[F(sign * x, scale) for x in s] for s in shape]
                    label = ("test", "lattice", name, item, str(sign))
                    theirs = T.analyse(T.sample_of(sample), T.ENDPOINTS[item],
                                       T.generator(*label), 9_999)
                    mine = I.tested(sample, item, 0, T.generator(*label), 9_999)
                    self.assertEqual((theirs.not_evaluable, theirs.p, theirs.estimate, theirs.tails),
                                     (mine.refused, mine.p, mine.estimate, tuple(
                                         n for n, p in mine.sides if p <= F(1, 40))), name)
                    results.append((mine.refused, mine.p))
                    judged += 1
                if I.ITEMS[item][5] == 0:           # a null value of 0 has no scale
                    self.assertEqual(results[0], results[1], (name, item, sign))
                if (name, item, sign) == ("four", "6", 1):
                    self.assertIn("infinite", str(results[1][0]))
        self.assertEqual(judged, 50)

    def test_values_that_are_large_against_their_spread(self) -> None:
        """Differences that agree to many digits, a start on each side of 0 and one with an
        outlier: the variance of a resample keeps its digits."""
        low, high = [F(k, 10 ** 9) for k in (-5, 85, 65, -5)], [
            F(k, 10 ** 9) for k in (75, 85, 35, 65)]
        shapes = [[[F(-49_999_998, 10 ** 9), F(-1, 20), F(-1, 20)]],
                  [[10 + x for x in low], [-10 + x for x in high]],
                  [[-10 + x for x in low], [10 + x for x in high]],
                  [[F(-10), *(10 + x for x in low)], [F(10), *(-10 + x for x in high)]]]
        judged = 0
        for i, sample in enumerate(shapes):
            for item in ("4", "5", "6", "9", "11a"):
                for seed in range(5):
                    label = ("test", "offset", str(i), item, str(seed))
                    theirs = T.analyse(T.sample_of(sample), T.ENDPOINTS[item],
                                       T.generator(*label), 9_999)
                    mine = I.tested(sample, item, 0, T.generator(*label), 9_999)
                    self.assertEqual((theirs.not_evaluable, theirs.p, theirs.estimate),
                                     (mine.refused, mine.p, mine.estimate), label)
                    judged += theirs.not_evaluable is None
        self.assertGreater(judged, 40)
        # an outlier in each start: the least value of the start would not do
        sample = [[F(x) for x in s] for s in (
            ("-2.999999963", "-2.999999981", "-3.000000082", "-2.999999993", "-2.999999921",
             "-60003"),
            ("20003.000000047", "20003.00000001", "20003.000000012", "20002.999999974",
             "20002.999999954", "80003"))]
        label = ("review2", "startmin", "case", "5", "5", "7")
        found = I.tested(sample, "5", 0, T.generator(*label), 9_999).p
        self.assertEqual((found, T.analyse(T.sample_of(sample), T.ENDPOINTS["5"],
                                           T.generator(*label), 9_999).p), (F(1_051, 10_000),) * 2)

    def test_a_tie_is_counted_once(self) -> None:
        """Resamples whose statistic equals the observed one, with the same and with another
        variance: one p-value, the evaluator's, at every seed."""
        for rows in ([[-5, 85, 65, -5], [75, 85, 35, 65]], [[35, 105, 95, 5], [-5, 95, 95, 55]]):
            sample, tied = [[F(x) for x in s] for s in rows], 0
            for seed in range(40):
                label = ("test", "tie", str(seed))
                for item in ("6", "8", "11a"):
                    theirs = T.analyse(T.sample_of(sample), T.ENDPOINTS[item],
                                       T.generator(*label), 999)
                    mine = I.tested(sample, item, 0, T.generator(*label), 999)
                    if not mine.refused:
                        self.assertEqual((theirs.p, theirs.estimate), (mine.p, mine.estimate))
                    if len(mine.sides) == 2:        # both sides count a tie
                        tied += int(sum(p for _, p in mine.sides) * 1_000) - 2 - 999
            self.assertGreater(tied, 0)

    def test_the_registered_stream(self) -> None:
        """The same stream as the statistics register for the final analysis: its state is
        compared and nothing is drawn from it."""
        for item in I.ITEMS:
            rng, count = I.registered_stream(item)
            self.assertEqual(rng.bit_generator.state, T.analysis_stream(item).bit_generator.state)
            self.assertEqual(count, T.B_REGISTERED)
        self.assertEqual({i: (x[5], x[6], x[7], x[8]) for i, x in I.ITEMS.items()},
                         {i: (e.null, e.direction, e.discordant, e.live)
                          for i, e in T.ENDPOINTS.items()})

    def test_it_shares_no_code_with_what_it_verifies(self) -> None:
        """At the top it imports the meaning of a document and the application of a patch; in
        `broken_rule` the rules of the generator, in `registered_model` the registered generator and
        sampler, in `compiled` the compiler of the tables files, and in `repaired` the lists of the
        repairs that stage F can propose. Nothing else."""
        import ast

        def ours(nodes: Iterable[ast.AST]) -> Any:
            named = [m for n in nodes for m in (
                [n.module] if isinstance(n, ast.ImportFrom)
                else [a.name for a in n.names] if isinstance(n, ast.Import) else [])]
            return {n for n in named if n and n.split(".")[0] in (
                "pomdp", "tests", "shared", "runtime", "domains", "kit", "app")}
        tree = ast.parse(Path(I.__file__).read_text())
        top = {"pomdp.generation", "pomdp.ground", "pomdp.patch", "pomdp.reference",
               "shared.skill_ir"}
        self.assertEqual(ours(tree.body), top)
        inside = {"broken_rule": {"pomdp", "shared"},      # both rule lists, and two file names
                  "compiled": {"pomdp.bundle", "pomdp.compile", "pomdp.deployment"},   # A.10, 3
                  "repaired": {"pomdp.admissible", "pomdp.compile", "pomdp.fit"},  # A.10, 4
                  "registered_model": {"tests.t12_corpus", "tests.t13_data"}}
        for n in tree.body:
            if n not in tree.body or isinstance(n, (ast.Import, ast.ImportFrom)):
                continue
            self.assertEqual(ours(ast.walk(n)), inside.get(getattr(n, "name", ""), set()))


# ── the power study, draw by draw (13.7; A.10, 7) ───────────────────────────────────────────
def few_values() -> Json:
    """An input of 24 starts of which two have two nonzero values each: of its 200 draws some have
    only zeros and some have no population in the range, few enough for the rule of 13.7."""
    differences = [[F(1, 2) if i in (3, 7) and k < 2 else F(0) for k in range(5)] for i in range(24)]
    return T.input_json(T.Validation.of(differences, [F(1, 2)] * 23 + [F(0)], 4))


class TestThePowerEvidence(unittest.TestCase):
    """The runner's reader (`tests.t15_stats.judged`) and the verifier's (`selected`), each by itself,
    on made-up evidence. No sample is drawn and nothing is tested."""
    EMPTY = {"only zeros": 1, "infeasible": 7}

    def designs(self, units: int) -> Dict[str, T.Design]:
        return {**{item: (30,) * 24 for item in T.SECONDARY_NULLS}, "5": (units,) * 24}

    def evidence(self, given: Optional[Json] = None) -> Json:
        return dict(evidence_with(24, [(30, (), 400)], self.designs,
                                  input=few_values() if given is None else given))

    def both(self, evidence: Json) -> None:
        mine = T.judged(evidence, 24, self.designs).selection
        self.assertEqual((mine.units, mine.confirmatory), (30, True))
        self.assertEqual(I.selected(evidence, 24), (30, True))

    def refused(self, evidence: Json, mine: str, theirs: str) -> None:
        with self.assertRaisesRegex(T.Malformed, mine):
            T.judged(evidence, 24, self.designs)
        with I.well_formed(), self.assertRaisesRegex(I.IntegrityError, theirs):
            I.selected(evidence, 24)

    def kinds(self, name: str = "a*", given: Optional[Json] = None) -> Tuple[str, ...]:
        return T.kinds_of(T.input_of(few_values() if given is None else given), T.REGISTERED, name)

    def test_what_is_whole(self) -> None:
        """The made-up studies of the tests; one with draws of every kind; and one of whose draws
        with a population one has no rejection."""
        self.both(self.evidence(T.input_json(validation(24))))
        evidence = self.evidence()
        found = collections.Counter(self.kinds())
        self.assertEqual({k: found[k] for k in I.NO_POPULATION}, self.EMPTY)
        self.assertEqual(set(found), {*self.EMPTY, "scale"})
        self.assertEqual(evidence["candidates"][0]["power"]["constructions"]["a*"]["draws"],
                         dict(found))
        self.both(evidence)
        x = evidence["candidates"][0]["power"]["constructions"]["a*"]
        x["rejections"][self.kinds().index("scale")] = 0
        self.both(evidence)

    def test_what_the_evidence_was_made_with(self) -> None:
        """The procedure, by the digest of its source, and the versions of Python and of numpy."""
        whole = self.evidence()
        self.both(whole)
        now = whole["environment"]
        for fields, theirs in (
                ({"format": "maaos-t15-calibration/2"}, "of another procedure"),
                ({"source": "0" * 64}, "of another procedure"), ({"source": None}, "of another"),
                *(({"environment": x}, "names no version") for x in (
                    None, [], ["numpy", "python"], {}, {"python": now["python"]},
                    {**now, "more": "1.0"}, {**now, "python": 3}, {**now, "python": 3.12},
                    {**now, "python": "3"}, {**now, "numpy": ""}, {**now, "numpy": "2.4.0 "},
                    {**now, "numpy": None}))):
            with self.subTest(fields=fields):
                with self.assertRaises(T.Malformed):
                    T.judged({**whole, **fields}, 24, self.designs)
                with self.assertRaisesRegex(I.IntegrityError, theirs):
                    I.selected({**whole, **fields}, 24)

    def test_the_rule_at_its_ranks(self) -> None:
        """The 100th and the 20th smallest of 200 draws, one draw to each side of the rule, for the
        runner and the verifier."""
        given = T.input_json(validation(24))
        self.assertEqual(set(self.kinds(given=given)), {"scale"})
        for low, median, meets in ((0, 99, True), (0, 100, False), (19, 0, True), (20, 0, False),
                                   (19, 80, True), (19, 81, False)):
            evidence = self.evidence(given)
            row = evidence["candidates"][0]["power"]
            x, counts = row["constructions"]["a*"], [199] * low + [319] * median
            counts += [320] * (200 - len(counts))
            x["rejections"] = counts[::-1]
            x.update({name: str(F(counts[at - 1], 400)) for name, at in (
                ("10th percentile", 20), ("median", 100), ("90th percentile", 180))})
            row["meets the power rule"] = meets
            with self.subTest(low=low, median=median):
                self.assertIs(T.stored_power(row, T.input_of(given), 30), meets)
                self.assertIs(I.powered(row, 24, 30, given), meets)
                row["meets the power rule"] = not meets
                with self.assertRaises(T.Malformed):
                    T.stored_power(row, T.input_of(given), 30)
                with self.assertRaisesRegex(I.IntegrityError, "another result than its draws"):
                    I.powered(row, 24, 30, given)

    def test_what_is_not(self) -> None:
        """One thing changed at a time. What the percentiles, the totals and the rule follow from is
        as it was, unless the case says it."""
        kinds = self.kinds()
        full = [i for i, k in enumerate(kinds) if k not in I.NO_POPULATION]
        zeros, out = kinds.index("only zeros"), kinds.index("infeasible")

        def rule(x: Json) -> Json:
            return dict(x["candidates"][0]["power"]["constructions"]["a*"])

        def swapped(at: int, name: str = "a*") -> Callable[[Json], None]:
            def change(x: Json) -> None:
                counts = x["candidates"][0]["power"]["constructions"][name]["rejections"]
                self.assertEqual(counts[at], 0)
                before = sorted(counts)
                j = next((i for i, k in enumerate(counts) if k), None)
                if j is None:                              # no draw of it has a variance
                    counts[at] = 100
                    return
                counts[at], counts[j] = counts[j], counts[at]
                self.assertEqual(sorted(counts), before)
            return change

        def draws(name: str = "a*", **found: int) -> Callable[[Json], None]:
            return lambda x: x["candidates"][0]["power"]["constructions"][name]["draws"].update(found)

        def power(**fields: Any) -> Callable[[Json], None]:
            return lambda x: x["candidates"][0]["power"].update(fields)

        def compared(**fields: Any) -> Callable[[Json], None]:
            return lambda x: x["candidates"][0]["power"]["agreement"].update(
                {k.replace("_", " ").replace("9999", "9,999"): v for k, v in fields.items()})

        def study(**fields: Any) -> Callable[[Json], None]:
            return lambda x: x["candidates"][0]["power"]["constructions"]["a*"].update(
                {k.replace("_", " "): v for k, v in fields.items()})

        def zero(x: Json) -> None:                      # the counterexample of the third review
            x["input"]["differences"] = [["0"] * 5 for _ in range(24)]

        def unknown(x: Json) -> None:
            found = x["candidates"][0]["power"]["constructions"]["a*"]["draws"]
            found["another"] = found.pop("scale")

        def fewer(x: Json) -> None:
            x["candidates"][0]["power"]["constructions"]["a*"]["draws"].pop("only zeros")
        empty = "a draw without a population"
        self.assertEqual(len(full), 192)
        for name, change, mine, theirs in (
                ("an input of zeros under the same study", zero, empty, empty),
                ("the count of a draw of zeros and of another change places", swapped(zeros), empty,
                 empty),
                ("the same for a draw out of the range", swapped(out), empty, empty),
                ("the same in the sparse construction", swapped(zeros, "sparse"), empty, empty),
                ("the same in the null check", swapped(zeros, "null check"), empty, empty),
                ("the same under rare losses", swapped(zeros, "rare loss q=0.02 L=L_max"), empty,
                 empty),
                ("a kind that is none", unknown, "not what its draws give", "other kinds"),
                ("another kind", draws(scale=191, shift=1), "not what its draws give", "other kinds"),
                ("another kind of no population", draws(**{"only zeros": 2, "infeasible": 6}),
                 "not what its draws give", "other kinds"),
                ("a draw less in the totals", draws(scale=191), "not what its draws give",
                 "other kinds"),
                ("a draw more in the totals", draws(scale=193), "not what its draws give",
                 "other kinds"),
                ("a kind with no draw", draws(shift=0), "not what its draws give", "other kinds"),
                ("a total without one kind", fewer, "not what its draws give", "other kinds"),
                ("a median in other terms", study(median="400/400"), "not what its draws give",
                 "another result"),
                ("a median that is a number", study(median=1), "not what its draws give",
                 "another result"),
                ("0.0 samples that are not evaluable", study(not_evaluable_samples=0.0),
                 "samples that are not evaluable", "0.0"),
                ("another median", study(median="399/400"), "not what its draws give",
                 "another result"),
                ("another 10th percentile", study(**{"10th_percentile": "399/400"}),
                 "not what its draws give", "another result"),
                ("fewer comparisons", compared(compared=1_999), "comparison with 9,999",
                 "comparison with 9,999"),
                ("more that differ than were compared", compared(differ=2_001),
                 "comparison with 9,999", "no count|comparison"),
                ("21 that differ and no second study", compared(differ=21), "do not agree",
                 "comparison with 9,999"),
                ("20 that differ and a second study", compared(differ=20, computed_again_at_9999=True),
                 "do not agree", "comparison with 9,999"),
                ("a sample of a draw without a population", study(not_evaluable_samples=1),
                 "not evaluable", "no count"),
                ("other loss sizes", power(**{"starts without a loss at L_floor": 0}),
                 "do not agree", "other loss sizes"),
                ("another rule", power(**{"meets the power rule": False}), "do not agree",
                 "another result"),
                ("a field more", lambda x: x.update(more=1), "not maaos-t15-cal", "other fields"),
                ("a field more of a candidate", lambda x: x["candidates"][0].update(more=1),
                 "other fields of a candidate", "other fields"),
                ("a field more of a study", power(more=1), "do not agree", "other fields"),
                ("a field more of a comparison", compared(more=1), "do not agree", "other fields"),
                ("a field more of a construction", study(more=1), "not what its draws give",
                 "other fields")):
            evidence = self.evidence()
            self.assertEqual(rule(evidence)["rejections"].count(0), 8)
            change(evidence)
            with self.subTest(name):
                self.refused(evidence, mine, theirs)

    def test_a_change_of_the_input_alone(self) -> None:
        """An input that gives every draw the same kind is another one, and nothing in the study
        shows it: the digest of the committed input does (`tests.test_t15_screen`)."""
        evidence = self.evidence()
        evidence["input"]["differences"][3][0] = "499/1000"
        self.assertEqual(self.kinds(given=evidence["input"]), self.kinds())
        self.both(evidence)

    def test_the_kinds_of_generated_inputs(self) -> None:
        """The two codes give every draw the same kind, over inputs that reach every kind of every
        construction: small and large ranges, ties, values beyond the range, and losses of no size."""
        rng, seen = random.Random(20_261_225), collections.Counter()
        for i in range(14):
            starts, share = rng.choice((1, 2, 3, 5, 17)), rng.random()
            width, mean = F(rng.choice((1, 2, 7)), rng.choice((1, 5, 20))), rng.choice(
                (F(0), F(1, 10), F(1, 50), F(-1, 50)))
            values = [[F(0) if rng.random() < share else mean + width * F(rng.randint(-1_000, 1_000),
                                                                          1_000)
                       for _ in range(5)] for _ in range(starts)]
            if i % 3 == 0:                                                  # ties of the starts
                values = [[rng.choice((F(0), F(1, 20), F(1, 10))) for _ in range(5)]
                          for _ in range(starts)]
            given = T.Validation.of(values, [F(rng.randint(-300, 1_500), 1_000) for _ in values],
                                    rng.choice((F(1, 10), F(1, 2), F(1), F(1_477, 200))))
            mine = I.kinds_of(I.canonical(T.input_json(given)))
            for name in T.CONSTRUCTIONS:
                self.assertEqual(mine[name], tuple(zip(
                    T.kinds_of(given, T.REGISTERED, name), T.still_of(given, T.REGISTERED, name))),
                    (i, name))
                seen.update({(name.split(" q")[0], kind) for kind, _ in mine[name]})
        self.assertEqual(set(seen), {
            *((name, kind) for name in ("a*", "sparse", "null check", "rare loss")
              for kind in ("only zeros", "infeasible")), ("a*", "scale"), ("a*", "shift"),
            ("sparse", "scale"), ("sparse", "shift"), ("null check", "shift"),
            ("rare loss", "mixture")})


# ── a real run ──────────────────────────────────────────────────────────────────────────────
class TestARealRun(Case):

    def test_two_units_through_the_executive(self) -> None:
        """Development units with a horizon of 40: collected, evaluated on their own seeds, and
        verified. The deployed values are the verifier's own posterior means."""
        ends, sizes = (10, 20, 40), {"10": 4, "20": 4, "40": 12}
        names = ("R1:Goto/outcome:agent=A", "R2:Goto:+:handle(place)")
        true, setup = C.base_document("wedge"), SETUPS["wedge"]
        starts = {n: DP.written_form(next(r for r in removals(true)[0] if r.id == n).document)
                  for n in names}
        written = DP.written_form(true)
        protocol = {
            "format": V.RAW_FORMAT, "sources": I.sources(), "set": "development",
            "benchmark": None, "true": DP.sha256(DP.canonical(written)), "budget": 50,
            "looks": list(ends), "evaluation": sizes, "held_out": 20, "open_loop": 0,
            "open_loop_arms": [], "settings": DP.QMDP_SETTINGS.digest(),
            "starts": {n: {"stratum": "E" if n[1] == "1" else "B", "gated": True, "null": False,
                           "relevant": True, "document": DP.sha256(DP.canonical(d))}
                       for n, d in starts.items()},
            "units": [{"unit": u, "start": n, "stream": 0, "arms": ["START", "P", "S1"]}
                      for u, n in enumerate(names)],
            "selection": {"starts": 1, "units": 10, "confirmatory": False}, "uncalibrated": {}}
        arms = {"START": N.Arm("START", A.S1, None, False),
                "P": N.Arm("P", A.S1, N.refit_only, False), "S1": N.Arm("S1", A.S1, H.look, True)}
        writer, rules = V.RawWriter(protocol, [written, *starts.values()]), V.Rules.of(written, 50)
        for u, name in enumerate(names):
            for arm, how in arms.items():
                self.run_unit(writer, rules, setup, u, starts[name], how, ends, sizes)
            held, ended = [], L.Tally()
            here = self.first(starts[name])
            for i in range(20):
                ran = L.run_episode(setup, here, position=i, kind=S.EXPLORATION,
                                    seed=25_000_000 + 1_000 * u + i)
                ended.add(ran)
                held += S.learning_episodes(S.ObservationView((S.separate(ran.recorded)[0],)),
                                            [S.separate(ran.recorded)[1]])
            writer.held_out(u, V.records_of(written, held), ended.to_json(), ended.total())
        folder = self.root / "real"
        folder.mkdir()
        writer.write(folder, packed=True)
        results = evaluated(folder)
        with self.assertRaisesRegex(I.IntegrityError, "verified as a fixture only"):
            verify(sealed(folder), fixture=False)
        report = verify(sealed(folder))
        self.assertIsNone(report["gate"])
        self.assertEqual(report["episodes"], 2 * (2 * 40 + 3 * 20))
        self.assertEqual(results["items"]["10"]["violations"], 0)
        rows = {(r["unit"], r["arm"]): r for r in V.read_json(folder, "metrics.jsonl", True)}
        self.assertTrue(rows[0, "S1"]["changed"])
        self.assertFalse(rows[0, "P"]["changed"] or rows[0, "START"]["changed"])

    def first(self, document: Json) -> N.InForce:
        x = self.session("first", document, N.Arm("START", A.S1, None, False), 1)
        if isinstance(x.next(), N.PolicyWanted):
            self.solve(x)
        return x.in_force()

    def session(self, name: str, document: Json, arm: N.Arm, horizon: int) -> N.Session:
        root = self.root / name / DP.sha256(DP.canonical(document))[:8] / arm.name
        return N.Session(document, arm, S.EvidenceStore(root / "learner"), DP.DeploymentStore(
            root / "deployments", DP.BlobStore(root / "blobs")), S.Journal(root / "unit.jsonl"),
            DP.QMDP_SETTINGS, final=False, horizon=horizon)

    def solve(self, x: N.Session) -> None:
        pending = x._pending
        assert pending is not None
        self.assertTrue(x.deploy(DP.qmdp_policy(pending.tables), DP.TEST_QMDP), x.failures)

    def run_unit(self, writer: V.RawWriter, rules: V.Rules, setup: Any, unit: int, document: Json,
                 arm: N.Arm, ends: Sequence[int], sizes: Dict[str, int]) -> None:
        x = self.session("unit", document, arm, ends[-1] if arm.rule else 0)
        ran: List[Tuple[int, str, str]] = []
        evaluations: List[Json] = []

        def evaluate(end: int) -> None:
            here, k = x.in_force(), ends.index(end)
            first = 1_000 if end == ends[-1] else 100 * k
            traces, ended = [], L.Tally()
            for i in range(sizes[str(end)]):
                r = L.run_episode(setup, here, position=first + i, kind=S.GREEDY,
                                  seed=26_000_000 + 2_000 * unit + first + i)
                ended.add(r)
                traces.append(V.encode(rules, V.attempts_of(rules, r.recorded)))
            evaluations.append({"end": end, "sequence": here.sequence, "first": first,
                                "tables": here.tables_sha256, "policy": here.policy_sha256,
                                "traces": traces, "tally": ended.to_json()})

        def one(wanted: N.EpisodeWanted, here: N.InForce) -> L.Ran:
            if wanted.position in ends:
                evaluate(wanted.position)
            return L.run_episode(setup, here, position=wanted.position, kind=wanted.kind,
                                 seed=20_000_000 + 10_000 * unit + wanted.position)
        learned = L.Tally()

        def keep(r: L.Ran) -> None:
            ran.append((r.recorded.model, r.tables_sha256, r.policy_sha256))
            learned.add(r)
        while L.advance(x, one, keep) is not None:
            self.solve(x)
        for end in ends if arm.rule is None else ends[-1:]:
            evaluate(end)
        self.assertFalse(x.fault_affected)
        writer.unit(unit, arm.name, transactions=x.deployments.history(), failed=x.failures,
                    episodes=ran, evaluations=evaluations,
                    learned=V.sequences_of(document, x._episodes), tally=learned,
                    policies=x.deployments.blobs.get)


if __name__ == "__main__":
    unittest.main()
