"""T15 S7b: `tests.t15_integrity`, the verifier (ADR T15, subtask S7b, criterion 5).

Two runs. A synthetic one with made-up traces and records but real documents, chains and values:
large enough for every item of the gate, and changed file by file. And a small one through the
real executive on development seeds. Neither draws from the registered analysis streams."""
from __future__ import annotations

import collections
import json
import random
import shutil
import tempfile
import unittest
from fractions import Fraction as F
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

from pomdp import anytime as A
from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import session as N
from pomdp import store as S
from pomdp.fit import Episode, Transition
from pomdp.compile import observation_text
from tests import t12_corpus as C
from tests import t13_eval as E
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_stats as T
from tests.t13_injections import removals
from tests.t8_data import SETUPS
from tests.test_t15_changes import FRESH
from shared.skill_ir import Bernoulli

Json = Dict[str, Any]
RESAMPLES = 399                      # the least at which the Bonferroni ranks exist is 279
ENDS = (10, 20)


def stream(item: str) -> Tuple[np.random.Generator, int]:
    return T.generator("test", "integrity", item), RESAMPLES


def evaluated(folder: Path) -> Json:
    """The evaluator with a stream of the tests in the place of the registered one."""
    with mock.patch.object(T, "analysis_stream", lambda item: stream(item)[0]), \
            mock.patch.object(T, "B_REGISTERED", RESAMPLES):
        return V.write_evaluation(folder)


def sealed(folder: Path) -> Path:
    (folder / I.MANIFEST).unlink(missing_ok=True)
    I.seal(folder, I.RAW + I.EVALUATED)
    return folder


# ── the synthetic run ───────────────────────────────────────────────────────────────────────
REMOVALS = ("R1:Goto/outcome:at(B,handle_left)", "R1:ClearJam/outcome:wedged(door)",
            "R1:Inspect/observation/indicator:jammed(door)")


@lru_cache(maxsize=None)
def document(name: str) -> Json:
    """A true document, a removal, or the start with a rule the world does not have."""
    true = DP.written_form(C.base_document("wedge"))
    if name == "true":
        return true
    if name == "wrong":
        lineage = P.open_lineage(true)
        from tests.test_t15_eval import literal
        applied = P.apply(lineage, (P.AddParameter("learned_1", FRESH), P.SplitCase(
            "Goto/outcome", lineage.ids("Goto/outcome")[-1], literal("jammed(door)"),
            Bernoulli("learned_1", "arrived", "refused"))))
        assert isinstance(applied, P.Applied)
        return applied.document()
    return DP.written_form(next(r for r in removals(true)[0] if r.id == name).document)


@lru_cache(maxsize=None)
def episodes(seed: int, count: int) -> Tuple[Episode, ...]:
    """Episodes drawn from the true document at a half for every parameter."""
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
def counted(seed: int, count: int) -> "collections.Counter[E.Record]":
    return V.records_of(document("true"), episodes(seed, count))


@lru_cache(maxsize=None)
def values(name: str, seed: Optional[int], count: int = 0) -> DP.Values:
    return (DP.prior_values(document(name)) if seed is None
            else DP.fitted_values(document(name), episodes(seed, count)))


def chain(names: Sequence[str], seed: int, kind: Callable[[int], str] = lambda i: DP.JULIA_BOUND
          ) -> List[DP.Transaction]:
    """The committed transactions of a unit that deployed these documents: the first before any
    episode, one more at each look. A changed document has an event of its look."""
    out: List[DP.Transaction] = []
    root, receipt, parent = DP.EMPTY_ROOT, None, None
    for i, name in enumerate(names):
        bodies = []
        if i and names[i - 1] != name:
            bodies.append({"kind": "change", "category": "T", "look": i - 1})
        if i:
            bodies.append({"kind": "look", "end": ENDS[i - 1], "number": i - 1})
        data = tuple(DP.canonical(b) for b in bodies)
        now = DP.extend_root(root, data)
        found = values(name, None) if i == 0 else values(name, seed, ENDS[i - 1])
        d = DP.Deployment(
            document=DP.canonical(document(name)).decode(), log_root=now, lineage="{}",
            lineage_digest="1" * 64, problem_digest="2" * 64, values=found,
            planning_digest="3" * 64, tables_sha256=DP.sha256(f"{name}/{i}/{seed}".encode()),
            settings_digest="4" * 64, policy_sha256=DP.sha256(f"p{name}/{i}/{seed}".encode()),
            policy_kind=kind(i), version=f"t15.r{i + 1}", parent=parent, restores=None,
            status="consistent")
        r = DP.Receipt(i + 1, receipt, root, now, tuple(DP.sha256(b) for b in data), d.digest())
        t = DP.Transaction(DP.sha256(r.dumps()), r, d, data)
        out.append(t)
        root, receipt, parent = now, DP.sha256(r.dumps()), t.deployment_digest
    return out


def add_unit(writer: V.RawWriter, unit: int, arm: str, names: Sequence[str], quality: float,
             complete: bool = True, failed: Sequence[Json] = (),
             kind: Callable[[int], str] = lambda i: DP.JULIA_BOUND) -> None:
    """Traces that reach the goal with a probability `quality`, sooner or later."""
    rng = random.Random(f"{unit}/{arm}")
    transactions = chain(names, unit % 3, kind)
    looks = len(names) > 1 or bool(failed)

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
        evaluations.append({"end": end, "sequence": sequence, "tables": tables, "policy": policy,
                            "first": 1_000 if end == ENDS[-1] else 100 * k,
                            "traces": [trace() for _ in range(2 + 2 * (end == ENDS[-1]))]})
    writer.unit(unit, arm, transactions=transactions, failed=failed, evaluations=evaluations,
                episodes=[reported(force(e)) for e in range(ENDS[-1])] if looks else [],
                evidence=counted(unit % 3, ENDS[-1]) if looks else {}, complete=complete,
                fault_affected=False)


ARMS = ("START", "P", "S0", "S1", "S1h", "H1")


def synthetic(folder: Path, *, null: int, injected: int, streams: int, open_loop: int,
              confirmatory: bool = False, set_: str = "synthetic", idle: Sequence[str] = (),
              kind: Callable[[int, str, int], str] = lambda unit, arm, i: DP.JULIA_BOUND) -> Path:
    """`null` units of null starts, and `injected` starts of each kind with `streams` units. The
    arms of `idle` never learn on the null units; `kind` is the policy kind of a deployment."""
    starts = {"n0": ("null", "true"), **{f"e{i:02d}": ("E", REMOVALS[i % 3])
                                         for i in range(injected)},
              "b0": ("B", REMOVALS[1]), "b1": ("B", REMOVALS[2]), "o0": ("O", REMOVALS[2]),
              "r0": ("E", REMOVALS[0])}
    units: List[Json] = [{"unit": u, "start": "n0", "stream": u, "arms": ["P", "S1", "H1"]}
                         for u in range(null)]
    for s in sorted(starts):
        if s != "n0":
            for k in range(streams):
                units.append({"unit": len(units), "start": s, "stream": k,
                              "arms": list(ARMS) if k < 4 else list(ARMS[:4])})
    protocol = {
        "set": set_, "true": DP.sha256(DP.canonical(document("true"))), "budget": 50,
        "looks": list(ENDS), "evaluation": {"10": 2, "20": 4}, "held_out": 30,
        "starts": {s: {"stratum": stratum, "gated": s[0] in "ebo", "null": s == "n0",
                       "relevant": s[0] in "eb" or s == "r0",
                       "document": DP.sha256(DP.canonical(document(name)))}
                   for s, (stratum, name) in starts.items()},
        "units": units, "open_loop": open_loop,
        "selection": {"starts": injected, "units": streams, "confirmatory": confirmatory}}
    writer = V.RawWriter(protocol, [document(n) for n in ("true", *REMOVALS)])
    for u in units:
        unit, name = u["unit"], starts[u["start"]][1]
        rng = random.Random(unit)
        for arm in u["arms"]:
            names = [name] * 3
            if arm in ("S1", "S1h", "H1") and name != "true":
                names = [name, name, "true"] if rng.random() < 0.8 else [name, "true", name]
            elif arm == "S0" and name != "true":
                names = [name, rng.choice((name, "wrong", "wrong")),
                         rng.choice(("true", "wrong", name))]
            elif unit in (3, 4) and arm in ("S1", "H1"):
                names = [name, "wrong", name]
            quality = {"START": 0.2, "P": 0.4, "S0": 0.6}.get(arm, 0.95)
            if arm == "START" or name == "true" and arm in idle:
                names = names[:1]
            failed: List[Json] = []
            if unit == null + 1 and arm == "P":
                names, failed = names[:2], [{"look": 1, "end": 20, "reason": "solve: none"}]
            add_unit(writer, unit, arm, names, quality, failed=failed, kind=partial(kind, unit, arm),
                     complete=(unit, arm) not in ((5, "H1"), (4, "H1"), (null, "H1")))
        writer.held_out(unit, counted(100 + unit % 5, 30))
    for u in range(open_loop):
        writer.open_loop(f"G{600 + u // 10}", u % 10, False, ["F1"] if u % 40 == 7 else [])
    folder.mkdir(parents=True, exist_ok=True)
    writer.write(folder)
    return folder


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
        report = I.verify(sealed(folder), stream)
        self.assertEqual(report["unit arms"], 600 + 26 * (4 * 30 + 2 * 4))
        items = results["items"]
        self.assertEqual((report["set"], report["fixture"], report["gate"]),
                         ("final", False, {i: x["verdict"] for i, x in items.items()}))
        self.assertEqual(set(items), {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11a",
                                      "11b", "12"})
        self.assertEqual({i: x["verdict"] for i, x in items.items() if x["verdict"] != V.MET},
                         {"11a": V.MISSED, "11b": V.MISSED})
        self.assertEqual((items["1"]["departures"], items["2"]["events"], items["2"]["both"],
                          items["3"]["events"]), (2, 3, 1, 25))
        self.assertEqual((items["4"]["starts"], items["4"]["units"]),
                         ([f"e{i:02d}" for i in range(22)], [30] * 22))
        self.assertEqual(items["11a"]["incomplete"], 1)
        self.assertGreater(items["10"]["episodes"], 20 * 1_000)


# ── a run that did not happen as registered ─────────────────────────────────────────────────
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
                I.verify(sealed(folder), stream)

    def test_the_policies_are_those_of_the_solver(self) -> None:
        """Decision 8: one policy of the tests anywhere, or all of them, is refused; a fixture is
        accepted when it is called one, and never on registered data. Only a run on final data has
        a verdict."""
        def run(name: str, set_: str, kind: Callable[[int, str, int], str]) -> Path:
            folder = synthetic(self.root / name, null=6, injected=1, streams=2, open_loop=4,
                               set_=set_, kind=kind)
            evaluated(folder)
            return sealed(folder)

        def one(at: int) -> Callable[[int, str, int], str]:
            return lambda unit, arm, i: (DP.TEST_QMDP if (unit, arm, i) == (7, "S1", at)
                                         else DP.JULIA_BOUND)

        def every(unit: int, arm: str, i: int) -> str:
            return DP.TEST_QMDP
        for i, (kind, where) in enumerate((
                (one(0), "unit 7, S1"), (one(1), "unit 7, S1"), (one(2), "unit 7, S1"),
                (every, "unit 0, P"))):
            for set_ in ("final", "validation", "development", "synthetic"):
                folder = run(f"{i}-{set_}", set_, kind)
                with self.assertRaisesRegex(I.IntegrityError,
                                            f"{where}: a policy of the kind 'test-qmdp'"):
                    I.verify(folder, stream)
                if set_ == "synthetic" and i == 3:          # the name is taken as it is
                    for other in ("Synthetic", " synthetic", ""):
                        renamed = run(f"named-{other}", other, kind)
                        with self.assertRaisesRegex(I.IntegrityError, "is not a fixture"):
                            I.verify(renamed, stream, fixture=True)
                if set_ in I.FIXTURES:
                    report = I.verify(folder, stream, fixture=True)
                    self.assertEqual((report["fixture"], report["gate"]), (True, None))
                else:
                    with self.assertRaisesRegex(I.IntegrityError, "is not a fixture"):
                        I.verify(folder, stream, fixture=True)
        for set_, verdicts in (("final", 13), ("validation", 0), ("development", 0),
                               ("synthetic", 0), ("Final", 0)):
            bound = I.verify(run(f"bound-{set_}", set_, lambda unit, arm, i: DP.JULIA_BOUND), stream)
            self.assertEqual((bound["set"], bound["fixture"], len(bound["gate"] or ())),
                             (set_, False, verdicts))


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
        report = I.verify(self.copy(), stream)
        self.assertEqual(report["files"], 10)
        items = json.loads((self.whole / "results.json").read_bytes())["items"]
        self.assertEqual({items[i]["verdict"] for i in "1234"}, {V.NOT_EVALUABLE})

    def test_a_changed_file(self) -> None:
        """Any byte of any file, a file too many, a file missing."""
        for name in I.RAW + I.EVALUATED:
            folder = self.copy(name)
            data = (folder / name).read_bytes()
            (folder / name).write_bytes(data[:-1] + b" \n")
            with self.assertRaisesRegex(I.IntegrityError, "not the file of the manifest"):
                I.verify(folder, stream)
            (folder / name).unlink()
            with self.assertRaisesRegex(I.IntegrityError, "manifest differ"):
                I.verify(folder, stream)
        folder = self.copy()
        (folder / "more.json").write_bytes(b"{}\n")
        with self.assertRaisesRegex(I.IntegrityError, "more.json"):
            I.verify(folder, stream)

    def changed(self, name: str, change: Callable[[List[Any]], Any], reason: str) -> None:
        """A file changed and the manifest written again: the content itself is refused."""
        folder = self.copy(f"c{len(list(self.root.iterdir()))}")
        lines = name.endswith("l")
        rows = V.read_json(folder, name, lines)
        rows = rows if lines else [rows]
        change(rows)
        V.write_json(folder / name, rows if lines else rows[0], lines)
        with self.assertRaisesRegex(I.IntegrityError, reason):
            I.verify(sealed(folder), stream)

    def test_every_value_of_the_results(self) -> None:
        """Each value of `results.json` changed alone, and each field left out: all are found."""
        verifier = I.Verifier(self.copy(), stream)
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
                           ("distance", 99), ("extra", 9), ("return", "1/3")):
            self.changed("metrics.jsonl", look(key, value), "measures at the looks")
        for key, value in (("horizon_return", "1/3"), ("follow_up", 99), ("changed", None),
                           ("restricted_time", 1), ("relapses", [1]), ("first_recovery", 1)):
            def change(rows: List[Any]) -> None:
                x = next(r for r in rows if r["arm"] == "S1" and r["start"] == "e00")
                self.assertNotEqual(x[key], value)
                x[key] = value
            self.changed("metrics.jsonl", change, "differ|return|follow-up")

        def better(rows: List[Any]) -> None:
            rows[-1]["better"] = -1 if rows[-1]["better"] == 1 else 1
        self.changed("held_out_metrics.jsonl", better, "held-out comparison")

    def test_changed_raw_files(self) -> None:
        """The raw files are the ground of the rest: a change of one of them is found by the
        chain, by the registered counts, or because the metrics no longer follow."""
        def arm(rows: List[Any], name: str = "S1") -> Json:
            return next(r for r in rows if r["arm"] == name and r["unit"] > 6)

        def trace(rows: List[Any]) -> None:
            arm(rows)["evaluations"][-1]["traces"][0] = "ddddddd"

        def count(rows: List[Any]) -> None:
            arm(rows)["evaluations"][-1]["traces"].pop()

        def seeds(rows: List[Any]) -> None:
            arm(rows)["evaluations"][0]["first"] = 100

        def look(rows: List[Any]) -> None:
            arm(rows)["looks"].pop(0)

        def evidence(rows: List[Any]) -> None:
            x = arm(rows)["evidence"]
            x[-1][1] += 1                       # one more step record: the posterior moves

        def initial(rows: List[Any]) -> None:
            arm(rows)["evidence"].pop(0)        # sorted: the initial records come first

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
        for change, reason in (
                (trace, "measures at the looks"), (count, "evaluation episodes"),
                (seeds, "other seeds"), (look, "scheduled look"), (evidence, "posterior mean"),
                (initial, "records of a start"), (fewer, "episodes"),
                (negative, "not positive"), (none, "not positive"),
                (shorter, "S1: 19 episodes"), (longer, "S1: 21 episodes"),
                (unlearned, "scheduled look"), (learned, "never learns"),
                (dropped, "units or arms differ"), (ran_elsewhere, "item 10")):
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

        def held(rows: List[Any]) -> None:
            rows.pop()
        self.changed("held_out.jsonl", held, "held-out set")

        def unit(rows: List[Any]) -> None:
            rows[0]["units"].pop()
        self.changed("protocol.json", unit, "units or arms differ")

        def loop(rows: List[Any]) -> None:
            rows[0]["changes"] = ["T"]
        self.changed("open_loop.jsonl", loop, "item 3")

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
        I.verify(sealed(folder), stream)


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

    def test_returns_and_predictions(self) -> None:
        rules = V.Rules.of(C.base_document("wedge"), 50)
        reward = I.Reward(I.Model(C.base_document("wedge")), 50)
        rng = random.Random(1)
        for _ in range(300):
            text = "".join(rng.choice("abcdeABCDE") for _ in range(rng.randrange(50)))
            for t in (text, text + rng.choice("abcde") + "*"):
                self.assertEqual(reward(t), V.episode_return(rules, V.decode(rules, t)))
        for bad in ("a*b", "z", "A*", "a" * 51, "1"):
            with self.assertRaises(I.IntegrityError):
                reward(bad)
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
        import ast
        tree = ast.parse(Path(I.__file__).read_text())
        named = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual({n for n in named if n and n.split(".")[0] in (
            "pomdp", "tests", "shared", "runtime", "domains", "kit", "app")},
            {"pomdp.generation", "pomdp.ground", "pomdp.patch", "pomdp.reference",
             "shared.skill_ir"})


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
            "set": "development", "true": DP.sha256(DP.canonical(written)), "budget": 50,
            "looks": list(ends), "evaluation": sizes, "held_out": 20, "open_loop": 0,
            "starts": {n: {"stratum": "E" if n[1] == "1" else "B", "gated": True, "null": False,
                           "relevant": True, "document": DP.sha256(DP.canonical(d))}
                       for n, d in starts.items()},
            "units": [{"unit": u, "start": n, "stream": 0, "arms": ["START", "P", "S1"]}
                      for u, n in enumerate(names)],
            "selection": {"starts": 1, "units": 10, "confirmatory": False}}
        arms = {"START": N.Arm("START", A.S1, None, False),
                "P": N.Arm("P", A.S1, N.refit_only, False), "S1": N.Arm("S1", A.S1, H.look, True)}
        writer, rules = V.RawWriter(protocol, [written, *starts.values()]), V.Rules.of(written, 50)
        for u, name in enumerate(names):
            for arm, how in arms.items():
                self.run_unit(writer, rules, setup, u, starts[name], how, ends, sizes)
            held = []
            here = self.first(starts[name])
            for i in range(20):
                ran = L.run_episode(setup, here, position=i, kind=S.EXPLORATION,
                                    seed=25_000_000 + 1_000 * u + i)
                held += S.learning_episodes(S.ObservationView((S.separate(ran.recorded)[0],)),
                                            [S.separate(ran.recorded)[1]])
            writer.held_out(u, V.records_of(written, held))
        folder = self.root / "real"
        folder.mkdir()
        writer.write(folder, packed=True)
        results = evaluated(folder)
        with self.assertRaisesRegex(I.IntegrityError, "test-qmdp"):
            I.verify(sealed(folder), stream)
        report = I.verify(sealed(folder), stream, fixture=True)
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
            traces = []
            for i in range(sizes[str(end)]):
                r = L.run_episode(setup, here, position=i, kind=S.GREEDY,
                                  seed=26_000_000 + 2_000 * unit + first + i)
                traces.append(V.encode(rules, V.attempts_of(rules, r.recorded)))
            evaluations.append({"end": end, "sequence": here.sequence, "first": first,
                                "tables": here.tables_sha256, "policy": here.policy_sha256,
                                "traces": traces})

        def one(wanted: N.EpisodeWanted, here: N.InForce) -> L.Ran:
            if wanted.position in ends:
                evaluate(wanted.position)
            return L.run_episode(setup, here, position=wanted.position, kind=wanted.kind,
                                 seed=20_000_000 + 10_000 * unit + wanted.position)
        while L.advance(x, one, lambda r: ran.append((
                r.recorded.model, r.tables_sha256, r.policy_sha256))) is not None:
            self.solve(x)
        for end in ends if arm.rule is None else ends[-1:]:
            evaluate(end)
        writer.unit(unit, arm.name, transactions=x.deployments.history(), failed=x.failures,
                    episodes=ran, evaluations=evaluations,
                    evidence=V.records_of(document, x._episodes), complete=True,
                    fault_affected=x.fault_affected)


if __name__ == "__main__":
    unittest.main()
