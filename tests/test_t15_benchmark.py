"""T15, A.19: `tests.t15_benchmark`, the units and the invented answers of the benchmark, the rule that
chooses an order of work, and the forecast of the final run (P11, P16; B1 to B6).

Made-up measurements, development data and the policies of the tests. The guard of the runner's tests
is under the whole module: a seed of a closed set raises. `MAAOS_T15_FULL=1` adds the short live pass
and the short runs in processes of their own, whole and killed at the five points, and three long tests.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple
from unittest import mock

from pomdp import deployment as DP
from pomdp import patch as P
from pomdp.fit import Episode
from pomdp.generation import accept
from pomdp.ground import Grounding
from pomdp.repair import AnyRepairRequest, RepairRequest, repair_prompt_hash
from pomdp.score import Evidence, start_model
from tests import t15_benchmark as B
from tests import t15_data as D
from tests import t15_integrity as I
from tests import t15_runs as R
from tests.test_t15_runs import closed_seed, evaluated, guarded, stream

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
SETTINGS = R.qmdp().settings
CODE = R.running_code()


def setUpModule() -> None:
    seeds = D._seed
    guard = mock.patch.object(D, "_seed", guarded(D._seed, lambda *given: closed_seed(seeds(*given))))
    guard.start()
    unittest.addModuleCleanup(guard.stop)


class Case(unittest.TestCase):

    def setUp(self) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-benchmark-")
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)


# ── the units and the protocols ─────────────────────────────────────────────────────────────
NINE = {"START", "P", "S0", "S1", "S1h", "T", "S0-100", "S0-1000", "S0-10000"}


class TestUnits(Case):

    def test_the_units_are_those_of_the_design(self) -> None:
        """A.19: 24 units on the 11 development starts, 264 unit-arms; first 8 with all 14 arms on 8
        starts, then 12 with nine, 2 with ten and 2 with twelve, mixed; the starts spread evenly."""
        given = B.units()
        self.assertEqual((len(given), sum(len(u.arms) for u in given)), (24, 264))
        self.assertEqual([set(u.arms) for u in given[:8]], [set(R.ARMS)] * 8)
        self.assertEqual(len({u.start for u in given[:8]}), 8)
        self.assertEqual(sorted(sorted(set(u.arms) - NINE) for u in given[8:]),
                         [[]] * 12 + [["H0", "H1", "L"]] * 2 + [["H1"]] * 2)
        self.assertTrue(all(NINE <= set(u.arms) and len(set(u.arms)) == len(u.arms) for u in given))
        self.assertGreater(len({len(u.arms) for u in given[8:16]}), 1)            # mixed
        uses = collections.Counter(u.start for u in given)
        self.assertEqual(set(uses), {s.id for s in D.regression()})
        self.assertLessEqual(max(uses.values()) - min(uses.values()), 1)
        self.assertEqual(len({(u.start, u.stream) for u in given}), 24)
        short = B.short_units()
        self.assertEqual(sorted(len(u.arms) for u in short), [9, 9, 10, 10, 12, 12, 14, 14])

    def test_no_seed_is_of_a_closed_set_or_of_another_development_run(self) -> None:
        mine = [u.unit for u in (*B.units(), *B.short_units())]
        self.assertEqual(len(set(mine)), 32)
        used = set()
        for path in D.PROTOCOL.parent.glob("development*/*/protocol.json"):
            units = json.loads(path.read_bytes())["units"]
            if type(units) is int:                        # the live sample (A.21) says how many: they are
                of = {int(p.stem.removeprefix("unit_"))   # those of its stored answers
                      for p in (path.parent / "live" / "answers").glob("unit_*.jsonl")}
                self.assertEqual(len(of), units, path)
            else:
                of = {u["unit"] for u in units}
            self.assertTrue(of, path)
            used |= of
        self.assertTrue(used)
        self.assertFalse(used & set(mine))
        self.assertLess(max(mine), D.MOST_UNITS[D.DEVELOPMENT])
        for unit in mine:                                 # the guard raises at a closed one
            seeds = {D.learning_seed(D.DEVELOPMENT, unit, e) for e in range(640)}
            seeds |= {D.evaluation_seed(D.DEVELOPMENT, unit, i) for x in D.EVALUATED.values() for i in x}
            seeds |= {D.held_out_seed(D.DEVELOPMENT, unit, i) for i in D.HELD_OUT}
            self.assertFalse(any(map(closed_seed, seeds)))
        with self.assertRaises(D.SetClosed):
            D.learning_seed(D.VALIDATION, 0, 0)

    def test_the_protocol_has_the_schedule_of_the_registered_runs(self) -> None:
        given = B.protocol(B.units())
        self.assertEqual(given["looks"], [10, 20, 40, 80, 160, 320, 640])
        self.assertEqual({int(n): count for n, count in given["evaluation"].items()},
                         {n: len(indices) for n, indices in D.EVALUATED.items()})
        self.assertEqual(sum(given["evaluation"].values()), 1_100)
        self.assertEqual((given["held_out"], given["open_loop"], given["open_loop_arms"]),
                         (500, 40, ["S1"]))
        self.assertEqual((given["set"], given["settings"]), (D.DEVELOPMENT, D.settings().digest()))
        self.assertEqual(given["units"], [u.to_json() for u in B.units()])
        short = B.short()
        self.assertEqual((short["looks"], len(short["units"])), ([10, 20, 40], 8))

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_the_verifier_accepts_units_with_different_arms(self) -> None:
        """A run of the arms of the benchmark, so short that nothing is learned, is evaluated and
        verified as a fixture."""
        given = [dataclasses.replace(u, arms=arms) for u, arms in zip(
            B.short_units(), (("START", "P", "S1", "T"), ("P", "S1", "S0-100"), ("START", "S0")))]
        run = R.Run(self.root / "run", B.protocol(
            given, horizon=10, episodes=(1, 2), held_out=2, open_loop=1, settings=SETTINGS), R.qmdp())
        with mock.patch("os.fsync", lambda _: None):
            R.replay(run)
            evaluated(run.raw)
            said = I.verify(run.raw, stream, fixture=True, policies=run.folder / "blobs")
        self.assertEqual((said["unit arms"], said["mode"]), (9, "fixture"))


# ── the rule: correctness ───────────────────────────────────────────────────────────────────
MIB = 1024 ** 2


def peaks(**other: int) -> Json:
    return {"resident": 6_000 * MIB, "solver resident": 2_000 * MIB, "worker address space": 2_000 * MIB,
            "in use in WSL": 7_000 * MIB, "swap": 0, "workers at once": 2, "solvers at once": 1,
            "resident without the solver": 3_000 * MIB, "available": 8_000 * MIB, **other}


def measured(arrangement: int, block: int, **other: Any) -> Json:
    """The record of a run with two units, as far as the rule reads it."""
    return {"arrangement": arrangement, "block": block, "code": CODE, "ended": None,
            "seconds": 100.0, "played": 90.0,
            "raw": {f"{n}.jsonl.gz": n for n in B.RAW}, "parts": {"300": "p", "301": "q"},
            "told": {"300": "t", "301": "u"}, "writes": {"300": {"episodes": 640}, "301": {"episodes": 9}},
            "stores": {"300": {"part": 1}, "301": {"part": 1}},
            "policies": {"m1": "one", "m2": "two"}, "without": {"m3": "none"}, "alone": ["m3"],
            "content": [{"unit": 300, "arms": []}, {"unit": 301, "arms": []}],
            "peaks": peaks(), "limits": {"worker": [4_096_000_000], "solver": [None]}, **other}


def eight(**other: Any) -> List[Json]:
    return [measured(a, b, **other) for a, b in B.ORDER]


def short_runs() -> List[Json]:
    return [{**measured(a, 1), "killed": list(killed)} for a in B.ARRANGEMENTS for killed in ((), B.KILLS)]


class TestCorrectness(unittest.TestCase):

    def refused(self, criterion: str, runs: Sequence[Json], recovery: Optional[Sequence[Json]] = None
                ) -> None:
        with self.assertRaises(B.Incorrect) as raised:
            B.correct(runs, short_runs() if recovery is None else recovery)
        self.assertTrue(str(raised.exception).startswith(criterion), str(raised.exception))

    def test_equal_runs_are_accepted(self) -> None:
        said = B.correct(eight(), short_runs())
        self.assertEqual((said["B1 and B2"]["runs"], said["B5"]["arrangements"]), (8, [1, 2, 3, 4]))
        self.assertGreater(said["B1 and B2"]["equal"], 0)

    def test_every_difference_stops_whichever_run_it_is_in(self) -> None:
        """In each of the eight runs, one at a time, each thing that B1 and B2 name is made another
        one, is taken away, or is added."""
        changes: List[Tuple[str, str, Any]] = [
            *(("B1", "raw", {**measured(1, 1)["raw"], f"{n}.jsonl.gz": "x"}) for n in B.RAW),
            ("B1", "raw", {k: v for k, v in measured(1, 1)["raw"].items() if "texts" not in k}),
            ("B1", "raw", {**measured(1, 1)["raw"], "more.json": "x"}),
            ("B1", "parts", {"300": "p", "301": "x"}), ("B1", "parts", {"300": "p"}),
            ("B2", "told", {"300": "x", "301": "u"}),
            ("B2", "writes", {"300": {"episodes": 641}, "301": {"episodes": 9}}),
            ("B2", "stores", {"300": {"part": 2}, "301": {"part": 1}}), ("B2", "stores", {}),
            ("B2", "policies", {"m1": "one", "m2": "x"}), ("B2", "policies", {"m1": "one"}),
            ("B2", "policies", {"m1": "one", "m2": "two", "m3": "three"}),
            ("B2", "without", {}), ("B2", "without", {"m3": "none", "m2": "none"}),
            ("B2", "alone", []),
            ("B2", "content", [{"unit": 300, "arms": [1]}, {"unit": 301, "arms": []}])]
        for i, (a, b) in enumerate(B.ORDER):
            for criterion, what, value in changes:
                with self.subTest(arrangement=a, block=b, what=what, value=value):
                    runs = eight()
                    runs[i][what] = value
                    self.refused(criterion, runs)

    def test_the_times_file_is_the_only_one_left_out(self) -> None:
        self.refused("B1", eight(raw={**measured(1, 1)["raw"], B.TIMES: "x"}))
        self.refused("B1", [])
        self.refused("B1", [*eight(), measured(1, 1)])

    def test_of_a_run_that_a_limit_ended_the_finished_units_are_compared(self) -> None:
        def with_one(**other: Any) -> List[Json]:
            ended = measured(4, 1, ended="9.1 GiB", seconds=None, played=None, raw={}, without={}, alone=[],
                             parts={"300": "p"}, told={"300": "t"}, writes={"300": {"episodes": 640}}, stores={},
                             policies={"m1": "one"}, content=[{"unit": 300, "arms": []}])
            return [r for r in eight() if r["arrangement"] != 4] + [{**ended, **other}]
        recovery = [r for r in short_runs() if r["arrangement"] != 4]
        self.assertEqual(B.correct(with_one(), recovery)["B1 and B2"]["ended by a limit"], 1)
        self.refused("B1", with_one(parts={"300": "x"}), recovery)
        self.refused("B2", with_one(told={"300": "x"}), recovery)
        self.refused("B2", with_one(policies={"m1": "x"}), recovery)

    def test_recovery_needs_every_arrangement_and_every_point(self) -> None:
        for i in range(8):
            with self.subTest(missing=i):
                self.refused("B5", eight(), short_runs()[:i] + short_runs()[i + 1:])
        self.refused("B5", eight(), [r for r in short_runs() if r["arrangement"] != 2])
        self.refused("B5", eight(), [])
        for i, run in enumerate(short_runs()):
            for what, value in (("raw", {**run["raw"], "texts.jsonl.gz": "x"}), ("policies", {"m1": "one"}),
                                ("without", {}), ("alone", []),
                                *((("killed", list(B.KILLS[:4])),) if run["killed"] else ())):
                with self.subTest(run=i, what=what):
                    changed = short_runs()
                    changed[i][what] = value
                    self.refused("B5", eight(), changed)


# ── the rule: engineering and the choice ────────────────────────────────────────────────────
class TestChoice(unittest.TestCase):

    def test_what_makes_an_arrangement_ineligible(self) -> None:
        """B3 and B4, for the arrangement alone in which it is found, in either block. A value on the
        limit is no miss, one more is."""
        self.assertEqual(B.engineering(eight()), {a: [] for a in B.ARRANGEMENTS})
        cases: List[Tuple[str, Json, Json]] = [
            ("B3", {"resident": 8 * B.GIB}, {"resident": 8 * B.GIB + 1}),
            ("B3", {"solver resident": 4 * B.GIB}, {"solver resident": 4 * B.GIB + 1}),
            ("B3", {"worker address space": 4_096_000_000}, {"worker address space": 4_096_000_001}),
            ("B3", {"swap": 256 * MIB}, {"swap": 256 * MIB + 1}),
            ("B3", {"available": 4 * B.GIB}, {"available": 4 * B.GIB - 1}),
            ("B3", {"workers at once": 3}, {"workers at once": 4}),
            ("B3", {}, {"solvers at once": 2}),
            ("B4", {"in use in WSL": 17 * B.GIB // 2}, {"in use in WSL": 17 * B.GIB // 2 + 1}),
            ("B4", {"resident without the solver": 7 * B.GIB // 2},
             {"resident without the solver": 7 * B.GIB // 2 + 1})]
        for criterion, good, bad in cases:
            for i, (a, _) in enumerate(B.ORDER):
                with self.subTest(what=bad, run=i):
                    runs = eight()
                    runs[i]["peaks"] = peaks(**good)
                    self.assertEqual(B.engineering(runs)[a], [])
                    runs[i]["peaks"] = peaks(**bad)
                    found = B.engineering(runs)
                    self.assertTrue(found.pop(a)[0].startswith(criterion))
                    self.assertFalse(any(found.values()))

    def test_a_missing_or_ended_run_and_other_limits_make_it_ineligible(self) -> None:
        runs = eight()
        self.assertEqual([a for a, x in B.engineering(runs[1:]).items() if x], [1])
        for change in ({"ended": "9.1 GiB"}, {"limits": {"worker": [4_096_000_000], "solver": [4_096_000_000]}},
                       {"limits": {"worker": [None], "solver": [None]}},
                       {"limits": {"worker": [4_096_000_000], "solver": []}}):
            with self.subTest(change=change):
                self.assertEqual([a for a, x in B.engineering(
                    [{**runs[0], **change}, *runs[1:]]).items() if x], [1])

    def choice(self, *times: Any, missed: Sequence[int] = ()) -> Tuple[Optional[int], str]:
        """The choice for the times of the four arrangements, a number for both blocks or a pair."""
        self.assertEqual(len(times), 4)
        found = B.choose({a: x if isinstance(x, tuple) else (x, x) for a, x in enumerate(
            times, start=1)}, {a: ["B4"] if a in missed else [] for a in B.ARRANGEMENTS})
        self.assertEqual(found.arrangement is None, B.OWNER in found.why)
        return found.arrangement, found.why

    def test_the_rules(self) -> None:
        for times, missed, due in (
                ((100, 95, 80, 72), (), 4),               # 72 = 0.9 of 80
                ((100, 95, 80, 72.1), (), 3),             # 4 is not 10 percent under 3
                ((100, 72, 80, 72), (), 2),               # 4 has not less time than 2
                ((100, 72.1, 80.2, 72), (), 4),
                ((80, 95, 95, 72.1), (), 1),              # 4 is not 10 percent under 1
                ((100, 85, 80, 70), (4,), 3), ((100, 80, 85, 70), (4,), 2),
                ((100, 90, 95, 99), (), 2), ((100, 95, 90, 99), (), 3),
                ((100, 90.1, 90.1, 99), (), 1),           # neither is 10 percent under 1
                ((100, 85, 85, 99), (), 3),               # 2 has not less time in both blocks
                ((100, 80, 85, 99), (2,), 3), ((100, 80, 85, 99), (3,), 2),
                ((100, 80, 85, 60), (2, 3, 4), 1)):
            with self.subTest(times=times, missed=missed):
                self.assertEqual(self.choice(*times, missed=missed)[0], due)

    def test_less_time_is_in_both_blocks(self) -> None:
        self.assertEqual(self.choice(100, 95, 80, (70, 72.1))[0], 3)
        self.assertEqual(self.choice(100, (70, 73), 85, (71, 72))[0], 2)          # 4 above 2 in block 1
        self.assertEqual(self.choice(100, (90, 91), 95, 99)[0], 1)
        self.assertEqual(self.choice(100, (80, 86), (85, 84), 99)[0], 3)          # 2 and 3 disagree
        self.assertEqual(self.choice(100, (84, 85), (85, 86), 99)[0], 2)

    def test_what_the_project_owner_decides(self) -> None:
        self.assertIn("engineering", self.choice(100, 80, 80, 60, missed=(1, 2, 3, 4))[1])
        self.assertIn("rule 3", self.choice(100, 95, 95, 95, missed=(1,))[1])
        for a in range(4):                                # whichever arrangement it is, chosen or not
            times: List[Any] = [100, 80, 85, 60]
            times[a] = (times[a], times[a] * 1.11)
            self.assertIn("differ by more than 10 percent", self.choice(*times)[1])

    def test_a_missing_time_counts_when_the_answer_depends_on_it(self) -> None:
        for times, missed, due in (
                ((None, 80, 85, 60), (1,), None), ((100, None, 85, 60), (2,), None),
                ((100, 80, None, 60), (3,), None), ((100, 95, (80, None), 72), (3,), None),
                ((100, None, 80, 75), (2,), 3),           # 4 is not enough under 3, whatever 2 has
                ((100, 95, (80, None), (79, 75)), (3,), 1),               # nor in the block that is there
                ((None, 80, 85, 99), (1, 4), None),
                # the time of an arrangement that cannot be chosen is not needed by the later rules
                ((100, None, 85, 99), (2,), 3), ((100, 95, 95, None), (4,), 1)):
            with self.subTest(times=times):
                found, why = self.choice(*times, missed=missed)
                self.assertEqual(found, due)
                self.assertEqual(found is None, "missing" in why)

    def test_the_borders_are_exact(self) -> None:
        """No rounding before a comparison: at the border of 10 percent the next number of the machine
        decides otherwise."""
        up, down = (lambda x: math.nextafter(x, math.inf)), (lambda x: math.nextafter(x, 0))
        self.assertEqual(self.choice(160, 159, 80, 72)[0], 4)
        self.assertEqual(self.choice(160, 159, 80, up(72.0))[0], 3)
        self.assertEqual(self.choice(80, 79, 159, 72)[0], 4)
        self.assertEqual(self.choice(2, 1.9, 1, 0.9)[0], 3)                       # the 0.9 of the machine is above 9/10
        self.assertEqual(self.choice(80, 72, 159, 159)[0], 2)
        self.assertEqual(self.choice(80, up(72.0), 159, 159)[0], 1)
        self.assertEqual(self.choice((10, 11), 11, 11, 11)[0], 1)                 # exactly 10 percent
        self.assertIn("differ", self.choice((10, up(11.0)), 11, 11, 11)[1])
        self.assertIn("differ", self.choice((down(10.0), 11), 11, 11, 11)[1])


# ── the forecast: the order of work ─────────────────────────────────────────────────────────
WHOLE = B.Costs(3, 2, collections.defaultdict(lambda: 5), 7, 1, 1, 4, 2)          # whole seconds


def drawn_units(rng: random.Random, count: int) -> List[B.Content]:
    """Units with one to three arms that share some of their policies."""
    out = []
    for u in range(count):
        arms = []
        for k in range(rng.randint(1, 3)):
            looks = rng.randint(1, 4)
            steps = [B.Step(0, 0, 0), *(B.Step(rng.randint(1, 4), rng.randint(0, 3), 1)
                                        for _ in range(looks)), B.Step(0, rng.randint(1, 3), 0)]
            wants = (f"first {u % 2}", *(rng.choice((f"{u} {rng.randint(0, 5)}", f"shared {rng.randint(0, 3)}"))
                                         for _ in range(looks)))
            arms.append(B.Work(f"arm {k}", tuple(steps), wants))
        out.append(B.Content(u, tuple(arms), rng.randint(0, 1), len(arms)))
    return out


def seconds_of(x: B.Content, step: int, c: B.Costs) -> int:
    last = max(len(w.steps) for w in x.arms) - 1
    total: Any = sum(w.steps[step].learned * c.learning + w.steps[step].evaluated * c.evaluation
                     + w.steps[step].looks * 5 for w in x.arms if step < len(w.steps))
    return int(total + (x.held_out * c.held_out + x.ends * c.end if step == last else 0))


def slowly(units: Sequence[B.Content], workers: int, team: int, beside: bool, c: B.Costs) -> int:
    """The order of work second by second, written after the text of A.19 and of the runner."""
    size = max(1, min(team, math.ceil(len(units) / workers)))
    teams = [list(units[i:i + size]) for i in range(0, len(units), size)]
    known: Set[str] = set()
    first = {w.wants[0] for x in units for w in x.arms}
    clock = int(c.start + c.model * len(first))
    known |= first
    mine: List[Optional[List[B.Content]]] = [None] * workers
    step, left = [0] * workers, [0] * workers
    solver: Optional[Tuple[int, Set[str]]] = None

    def wants(h: int) -> Set[str]:
        return {w.wants[step[h]] for x in mine[h] or () for w in x.arms if step[h] < len(w.wants)}

    def begin(h: int, at: int) -> None:
        step[h] = at
        left[h] = sum(seconds_of(x, at, c) for x in mine[h] or ()
                      if at < max(len(w.steps) for w in x.arms))
    while True:
        moved = True
        while moved:                                      # everything that is over at this second
            moved = False
            if solver is not None and solver[0] == 0:
                known, solver, moved = known | solver[1], None, True
            together = solver is None and not any(left) and all(
                mine[h] is None or wants(h) <= known for h in range(workers))
            for h in range(workers) if beside or together else ():
                if mine[h] is not None and left[h] == 0:
                    if not wants(h):
                        mine[h], moved = None, True
                    elif wants(h) <= known:
                        begin(h, step[h] + 1)
                        moved = True
                if mine[h] is None and teams:
                    mine[h] = teams.pop(0)
                    begin(h, 0)
                    moved = True
        if not teams and all(m is None for m in mine):
            return clock
        missing = {d for h in range(workers) if mine[h] is not None and left[h] == 0 for d in wants(h)} - known
        if solver is None and missing and (beside or not any(left)):
            solver = int(c.start + c.model * len(missing)), missing
        clock += 1
        left[:] = [max(0, x - 1) for x in left]
        solver = None if solver is None else (solver[0] - 1, solver[1])


class TestOrderOfWork(unittest.TestCase):

    def test_it_agrees_with_a_replay_second_by_second(self) -> None:
        rng = random.Random(1_519)
        for case in range(300):
            units = drawn_units(rng, rng.randint(1, 7))
            workers, team, beside = rng.randint(1, 3), rng.randint(1, 4), bool(case % 2)
            price = WHOLE._replace(start=rng.randint(1, 9), model=rng.randint(0, 4),
                                   learning=rng.randint(1, 5))
            with self.subTest(case=case, workers=workers, team=team, beside=beside):
                self.assertEqual(B.play(units, workers, team, beside, price).seconds,
                                 slowly(units, workers, team, beside, price))

    def test_more_work_never_gives_less_time_in_the_present_order(self) -> None:
        rng = random.Random(1_520)
        for case in range(300):
            units = drawn_units(rng, rng.randint(1, 7))
            i = rng.randrange(len(units))
            arms = list(units[i].arms)
            k = rng.randrange(len(arms))
            steps = list(arms[k].steps)
            at = rng.randrange(1, len(steps))
            steps[at] = steps[at]._replace(learned=steps[at].learned + rng.randint(1, 3))
            arms[k] = arms[k]._replace(steps=tuple(steps))
            more = [*units[:i], units[i]._replace(arms=tuple(arms)), *units[i + 1:]]
            how = rng.randint(1, 3), rng.randint(1, 4), False, WHOLE
            with self.subTest(case=case):
                self.assertGreaterEqual(B.elapsed(more, *how), B.elapsed(units, *how))
                self.assertGreaterEqual(
                    B.elapsed(units, *how[:3], WHOLE._replace(model=3)), B.elapsed(units, *how))

    def test_one_worker_without_a_solver_gives_the_sum(self) -> None:
        rng, free = random.Random(1_521), WHOLE._replace(start=0, model=0, factor=1.5)
        for _ in range(50):
            units = drawn_units(rng, rng.randint(1, 6))
            due = 1.5 * sum(seconds_of(x, i, free) for x in units
                            for i in range(max(len(w.steps) for w in x.arms)))
            for beside in (False, True):
                found = B.play(units, 1, rng.randint(1, 4), beside, free)
                self.assertAlmostEqual(found.seconds, due, places=9)
                self.assertAlmostEqual(found.working, due, places=9)
                self.assertAlmostEqual(B.elapsed(units, 1, 2, beside, free), due / 3_600, places=12)

    def test_a_case_that_can_be_done_by_hand(self) -> None:
        """Two units of one arm. The first deployment costs 4 + 2. The one works 3, the other 30; each
        waits then for a policy of its own, and works 2 to its end."""
        def unit(u: int, learned: int) -> B.Content:
            return B.Content(u, (B.Work("a", (B.Step(0, 0, 0), B.Step(learned, 0, 0), B.Step(0, 1, 0)),
                                        ("first", f"own {u}")),), 0, 0)
        units = [unit(0, 1), unit(1, 10)]
        # all wait for the slow one, then one process solves both: 6 + 30 + 8 + 2
        self.assertEqual(B.play(units, 2, 1, False, WHOLE), (46, 37, 14, 2, 3))
        # the first is solved beside the second: 6 + 30 + 6 + 2
        self.assertEqual(B.play(units, 2, 1, True, WHOLE), (44, 37, 18, 3, 3))


# ── the forecast: the costs, the check and the correction ───────────────────────────────────
def price(scale: float = 1.0) -> B.Costs:
    return B.Costs(0.02 * scale, 0.01 * scale, {a: 0.1 * i * scale for i, a in enumerate(R.ARMS, start=1)
                                                if a not in B.STILL}, 5 * scale, 0.3 * scale, 1.1, 5.0, 0.7)


def simulated(a: int, b: int, units: Sequence[B.Content], c: B.Costs, played: float = 1.0) -> Json:
    """The record of a run whose every piece of work took what `c` says; the run took `played` times
    what the order of work gives with it."""
    how = B.ARRANGEMENTS[a]
    seconds: Json = {}
    for x in units:
        arms = {w.arm: [c.learning * sum(s.learned for s in w.steps),
                        c.evaluation * sum(s.evaluated for s in w.steps),
                        c.look.get(w.arm, 0.0) * sum(s.looks for s in w.steps)] for w in x.arms}
        held, ends = c.held_out * x.held_out, c.end * x.ends
        seconds[str(x.unit)] = {"arms": arms, "held_out": held, "ends": ends,
                                "whole": c.factor * (sum(map(sum, arms.values())) + held + ends)}
    solving = [{"models": n, "first": c.start + 0.9 * c.model, "last": c.start + 0.9 * c.model * n,
                "seconds": c.start + 0.9 * c.model * n, "stored": 0.1 * c.model * n} for n in (3, 1, 8)]
    whole = played * B.play(units, how.workers, how.team, how.beside, c).seconds
    return {**measured(a, b), "content": [x.to_json() for x in units], "units": seconds, "batches": solving,
            "played": whole, "seconds": whole + 60, "open loop": 80.0, "assembly": 3.0}


class Forecast(unittest.TestCase):
    units: List[B.Content]

    @classmethod
    def setUpClass(cls) -> None:
        cls.units = [B.content(u, B.table()) for u in B.units()]

    def runs(self, played: Mapping[Tuple[int, int], float] = {}, scale: Mapping[int, float] = {}
             ) -> List[Json]:
        return [simulated(a, b, self.units, price(scale.get(b, 1.0)), played.get((a, b), 1.0))
                for a, b in B.ORDER]


class TestCosts(Forecast):

    def close(self, one: B.Costs, two: B.Costs) -> None:
        for name in B.Costs._fields:
            x, y = getattr(one, name), getattr(two, name)
            for key in x if name == "look" else (None,):
                self.assertAlmostEqual(*((x[key], y[key]) if name == "look" else (x, y)), places=9)
        self.assertEqual(set(one.look), set(two.look))

    def test_the_costs_of_a_run_are_found_again(self) -> None:
        run = simulated(2, 1, self.units, price())
        self.close(B.costs([run], [x.unit for x in self.units]), price())
        for half in B.halves(self.units):
            self.close(B.costs([run], half), price())
        self.close(B.mean([price(1), price(3)]), price(2))

    def test_the_halves_are_alternate_units_within_each_kind(self) -> None:
        one, two = B.halves(self.units)
        self.assertEqual(sorted((*one, *two)), [u.unit for u in B.units()])
        for half in (one, two):
            self.assertEqual(sorted(len(x.arms) for x in self.units if x.unit in half),
                             [9] * 6 + [10, 12] + [14] * 4)
        self.assertEqual(one[:4], (300, 302, 304, 306))

    def test_every_run_is_predicted_when_all_costs_are_the_same(self) -> None:
        for row in B.check(self.runs()):
            self.assertAlmostEqual(row["error"], 0, places=9)
            self.assertEqual(row["size of the error"], abs(row["error"]))
        self.assertEqual([(r["arrangement"], r["block"]) for r in B.check(self.runs())], sorted(B.ORDER))

    def test_the_error_has_its_sign(self) -> None:
        rows = {(r["arrangement"], r["block"]): r["error"]
                for r in B.check(self.runs({(1, 1): 1.08, (3, 2): 0.8}))}
        self.assertAlmostEqual(rows.pop((1, 1)), 0.08, places=9)
        self.assertAlmostEqual(rows.pop((3, 2)), -0.2, places=9)
        self.assertLess(max(map(abs, rows.values())), 1e-9)

    def test_no_time_of_the_predicted_run_is_read(self) -> None:
        """Every number that the run measured is another one, and the prediction stays to the last bit."""
        rng = random.Random(1_522)

        def other(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: other(v) for k, v in x.items()}
            return [other(v) for v in x] if isinstance(x, list) else x * rng.uniform(2, 9)
        run, partner = simulated(4, 1, self.units, price()), simulated(4, 2, self.units, price())
        changed = {**run, **{k: other(run[k]) for k in ("units", "batches", "seconds", "played")}}
        self.assertEqual(B.predicted(changed, partner), B.predicted(run, partner))
        for what in ("units", "batches"):                 # and those of the other block are read
            self.assertNotEqual(B.predicted(run, {**partner, what: other(partner[what])}),
                                B.predicted(run, partner))

    def test_no_time_that_was_measured_on_the_predicted_unit_is_read(self) -> None:
        """For each unit in turn: with other seconds of it in the other block its own costs stay, and
        those of the units of the other half are others."""
        run, partner = simulated(3, 1, self.units, price()), simulated(3, 2, self.units, price())

        def costs_of(other: Json) -> Dict[int, B.Costs]:
            with mock.patch.object(B, "play", wraps=B.play) as seen:
                B.predicted(run, other)
            own: Dict[int, B.Costs] = seen.call_args.args[5]
            return own
        before = costs_of(partner)
        self.assertEqual(set(before), {x.unit for x in self.units})
        for half in B.halves(self.units):
            for unit in half:
                changed = copy.deepcopy(partner)
                spent = changed["units"][str(unit)]
                spent.update(whole=99 * spent["whole"], ends=7.0, held_out=70.0,
                             arms={a: [2 * v + 1 for v in x] for a, x in spent["arms"].items()})
                after = costs_of(changed)
                self.assertEqual({u: after[u] for u in half}, {u: before[u] for u in half})
                self.assertFalse(any(after[u] == before[u] for u in before if u not in half))


class TestForecast(Forecast):
    extras = B.Extras(2.0, 600.0, 3_000.0)

    def forecast(self, runs: Sequence[Json], chosen: int = 4) -> Json:
        return B.forecast(chosen, runs, self.extras, self.units)

    def test_the_correction(self) -> None:
        """An error of 8 percent makes P 8 percent longer, whichever run has it. A run that was forecast
        too long changes nothing, there or anywhere else."""
        plain = self.forecast(self.runs())
        self.assertAlmostEqual(plain["P"], plain["P0"], places=9)
        for at in ((1, 2), (4, 1)):
            found = self.forecast(self.runs({at: 1.08}))
            self.assertAlmostEqual(found["P"], 1.08 * plain["P0"], places=9)
            self.assertEqual(found["P0"], plain["P0"])
            for low in ((2, 1), (3, 2)):
                self.assertAlmostEqual(self.forecast(self.runs({at: 1.08, low: 0.5}))["P"], found["P"],
                                       places=9)
        less = self.forecast(self.runs({at: 0.9 for at in B.ORDER}))
        self.assertEqual((less["P"], less["P0"]), (plain["P0"], plain["P0"]))
        self.assertEqual([B.corrected(100, e) for e in ((), (-0.5,), (0.25, 0.5, -1))], [100, 100, 150])

    def test_what_the_forecast_is_made_of(self) -> None:
        """P0: the units with the mean costs of both blocks, 1,000 units of the open loop made twice, the
        assembly and the evaluation, and nothing more."""
        found = self.forecast(self.runs(scale={2: 1.5}))
        units = B.play(self.units, 3, 2, True, price(1.25)).seconds
        self.assertAlmostEqual(found["P0"], (units + 2 * 1_000 * 2.0 + 600 + 3_000) / 3_600, places=9)
        self.assertGreater(found["largest signed error"], 0.05)       # the spread of the blocks
        self.assertEqual(found["P"], found["P0"] * (1 + found["largest signed error"]))
        for percent, hours in found["P with further percent"].items():
            self.assertAlmostEqual(hours, found["P"] * (1 + int(percent) / 100), places=9)
        self.assertEqual(sorted(found["P with further percent"], key=int), ["5", "10", "20"])
        self.assertEqual((found["runs without a check"], len(found["check"])), (0, 8))
        with self.assertRaises(R.Refused):
            self.forecast([r for r in self.runs() if (r["arrangement"], r["block"]) != (4, 2)])

    def test_the_calendar(self) -> None:
        said = B.calendar(30, 36, 0)
        self.assertEqual((said["H + 3 P"], said["both regenerations go ahead"], said["largest P for this H"]),
                         (138, True, 36))
        self.assertIs(B.calendar(30, math.nextafter(36, 99), 0)["both regenerations go ahead"], False)
        for hours in (1, 36, 99):                         # one of the eight errors is missing
            self.assertIsNone(B.calendar(30, hours, 1)["both regenerations go ahead"])

    def test_the_live_pass_is_in_the_present_order(self) -> None:
        asks = [B.content(u, B.table(), live=True) for u in B.units() if set(u.arms) & set(R.LIVE)]
        self.assertEqual({w.arm for x in asks for w in x.arms}, set(R.LIVE))
        self.assertFalse(any(s.evaluated for x in asks for w in x.arms for s in w.steps))
        found = B.live_pass(4, self.runs(), asks, 900, 8.0)
        self.assertAlmostEqual(found["hours"], B.elapsed(asks, 3, 2, False, price()) + 2, places=9)


class TestContent(unittest.TestCase):

    def test_the_content_of_the_validation_is_what_its_run_counted(self) -> None:
        """For all 2,240 unit-arms: the learning episodes, the evaluation episodes that were run, the
        looks and the policies that were asked for, as the times file of the run has them."""
        counted = json.loads((D.VALIDATION_RUN / B.TIMES).read_bytes())["units"]
        units = json.loads((D.VALIDATION_RUN / "protocol.json").read_bytes())["units"]
        rows = 0
        for u in units:
            unit = D.Unit(u["unit"], u["start"], u["stream"], tuple(u["arms"]))
            for work in B.content(unit, B.table()).arms:
                x = counted[str(unit.unit)][work.arm]
                self.assertEqual(
                    [sum(s[i] for s in work.steps) for i in range(3)] + [len(work.wants)],
                    [x["episodes"], x["evaluation episodes"], x["looks"] + x["failed looks"],
                     x["solves wanted"]], (unit.unit, work.arm))
                rows += 1
        self.assertEqual((len(units), rows), (320, 2_240))

    def test_the_final_run_has_its_registered_units(self) -> None:
        units = B.registered(B.relevant())
        self.assertEqual((len(units), sum(len(u.arms) for u in units)), (1_103, 11_063))
        self.assertEqual(units, D.with_added(D.final_units(B.relevant(), 30)))

    def test_an_arm_that_the_validation_lacks_has_the_content_of_another_and_its_own_policies(self) -> None:
        unit = B.units()[0]
        works = {w.arm: w for w in B.content(unit, B.table()).arms}
        for arm, like in {"L": "S0", "H0": "S0", "H1": "S1", "S1-nx": "S1", "P-nx": "P"}.items():
            mine, other = works[arm], works[like]
            self.assertEqual([(s.learned, s.looks) for s in mine.steps],
                             [(s.learned, s.looks) for s in other.steps])
            self.assertEqual(mine.wants[0], other.wants[0])
            self.assertFalse({w for w in mine.wants if w != mine.wants[0]} & {
                w for a, x in works.items() if a != arm for w in x.wants})
        self.assertEqual([i for i, s in enumerate(works["P"].steps) if s.evaluated], list(range(2, 9)))
        self.assertEqual(works["T"].wants, (B.REFERENCE,))
        self.assertEqual(sum(s.evaluated for s in works["T"].steps), 1_100)

    def test_the_eight_predictions_of_the_validation_alone(self) -> None:
        """They are stated here, and with this commit, before the first run of the benchmark."""
        due = {1: 3486.805756507675, 2: 2658.8889935678635, 3: 2949.8516869477116, 4: 2000.8227903910342}
        found = B.before()
        self.assertEqual([(x["arrangement"], x["block"]) for x in found], sorted(B.ORDER))
        for x in found:
            self.assertAlmostEqual(x["predicted"], due[x["arrangement"]], places=6)


# ── the stand-in for the language model ─────────────────────────────────────────────────────
WRONG = {s.id: s for s in D.regression()}[B.units()[0].start]


class Says:
    """A writer that gives one answer to every request, and keeps the requests."""

    def __init__(self, text: str) -> None:
        self.text, self.asked = text, []                  # type: str, List[AnyRepairRequest]

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str:
        self.asked.append(request)
        return self.text


def read(text: str) -> Tuple[Any, List[AnyRepairRequest]]:
    """What the search of the arms that ask makes of an answer, and the requests that it sent."""
    began = Grounding(*accept(WRONG.document, P.LOAD_STAMP)).initial_support()[0][0]
    writer = Says(text)
    found = R._searched(WRONG.document, Evidence(start_model(WRONG.document), [Episode(began, ())]),
                        writer, 0, "L", 1)
    return found.rounds[0].readings[0], writer.asked


@functools.lru_cache(maxsize=None)
def shown() -> str:
    """The model as a request of that search shows it."""
    asked = read("")[1][0]
    assert isinstance(asked, RepairRequest)
    return asked.model


def request(text: str) -> RepairRequest:
    return RepairRequest("what to do", "the interface", shown(), "arm", text, "the fit", "")


class TestStandIn(Case):

    def test_an_answer_depends_on_what_is_sent_alone(self) -> None:
        for i in range(6):
            one = B.reply(request(str(i)), 300, (301,))
            random.seed(i)
            self.assertEqual(B.reply(request(str(i)), 300, (301,)), one)
        self.assertGreater(len({B.reply(request(str(i)), 300, ()) for i in range(6)}), 4)
        self.assertIsNone(B.reply(request("0"), 301, (301,)).text)

    def test_the_kinds_have_their_parts(self) -> None:
        self.assertEqual(sum(part for _, part in B.PARTS), 100)
        found = collections.Counter(B.kind_of(DP.sha256(str(i).encode()), 300, ()) for i in range(5_000))
        self.assertEqual(set(found), {kind for kind, _ in B.PARTS})
        for kind, part in B.PARTS:
            self.assertLess(abs(found[kind] - 50 * part), 4 * math.sqrt(50 * part), kind)
        self.assertEqual(B.kind_of("0" * 64, 7, (7,)), B.SILENT)

    def test_every_kind_is_what_it_says(self) -> None:
        """Three requests of every kind: the length and the seconds of stored answers, and what the reader
        of the answers makes of the text."""
        stored = B._stored()
        self.assertEqual(len(stored), 1_385)
        slowest, times = max(x.seconds for x in stored), {x.seconds for x in stored}
        found: Dict[str, List[B.Reply]] = collections.defaultdict(list)
        for i in range(400):
            x = request(str(i))
            kind = B.kind_of(repair_prompt_hash(x), 300, ())
            if len(found[kind]) < 3:
                found[kind].append(B.reply(x, 300, ()))
        self.assertEqual({kind: len(x) for kind, x in found.items()}, {kind: 3 for kind, _ in B.PARTS})
        for kind, replies in found.items():
            for said in replies:
                self.assertEqual((said.kind, len(said.seconds)), (kind, 1))
                self.assertTrue(said.seconds[0] in times and (kind != B.SLOWEST or said.seconds[0] == slowest))
                assert said.text is not None
                reading, asked = read(said.text)
                if kind in (B.CHANGES, B.SLOWEST):        # two alternatives, each another model
                    self.assertEqual((len(reading.alternatives), len(reading.valid)), (2, 2))
                    self.assertTrue(all(json.loads(a.document or "") != WRONG.document for a in reading.valid))
                elif kind == B.NOTHING:
                    self.assertTrue(reading.no_repair)
                else:
                    self.assertIsNotNone(reading.refusal)
                # an answer without anything valid is asked for once more
                self.assertEqual(len(asked), 2 if kind in (B.MALFORMED, B.TRUNCATED, B.EMPTY) else 1)
                self.assertEqual(said.text == "", kind == B.EMPTY)
        lengths = [x.length for x in stored]
        for said in found[B.NOTHING]:                     # as long as a stored one, but for a whole sentence
            self.assertTrue(any(0 < len(said.text or "") - n <= 20 for n in lengths) or len(said.text or "") < 60)

    def test_the_units_without_an_answer_ask_with_h1_alone(self) -> None:
        for given in (B.units(), B.short_units()):
            never = B.silent(given)
            self.assertEqual(len(never), 2)
            self.assertEqual({len(u.arms) for u in given if u.unit in never}, {10})
        self.assertNotIn(B.INTERRUPTED, B.silent(B.units()))

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_a_live_pass_treats_every_answer_as_registered(self) -> None:
        """In this process, with two units: every stored line is what 16.4 makes of its kind, and is not
        what it makes of another one. The pauses take no time."""
        given = [dataclasses.replace(u, arms=arms) for u, arms in zip(B.short_units(), (("L", "H0"), ("H1",)))]
        protocol = B.protocol(given, horizon=40, episodes=(1, 2), held_out=2, open_loop=1, settings=SETTINGS)
        run = R.Run(self.root / "run", protocol, R.qmdp(), live=True)
        clock, waited = B.Clock(), []                     # type: B.Clock, List[float]
        never = (given[1].unit,)
        binding = B.StandIn(self.root / "asked.jsonl", never, sleep=waited.append)
        with mock.patch("os.fsync", lambda _: None), mock.patch.object(B, "REAL_SYNC", lambda _: None):
            R.collect(run, R.Live(self.root / "live"), binding, {"stand-in": "1"}, clock=clock,
                      sleep=clock.sleep)
        answers = R.Answers(self.root / "live" / "answers", R.read_canonical(
            self.root / "live" / "header.json")["asked with"]["model"])
        lines = [(u, digest, line) for u in answers.units() for digest, line in answers.of(u).items()]
        self.assertGreaterEqual(len(lines), 3)
        self.assertGreaterEqual(clock.now, 1_800)
        for unit, digest, line in lines:
            kind = B.kind_of(digest, unit, never)
            self.assertTrue(B._as_registered(line, kind), kind)
            self.assertFalse(B._as_registered(line, B.CHANGES if kind == B.SILENT else B.SILENT))
            changes: List[Json] = [{"cycles": 3, "answer": None, "attempts": []}, {"answer": None}]
            for changed in changes:
                self.assertFalse(B._as_registered({**line, **changed}, kind) and kind != B.SILENT)
        calls = B._calls(self.root)
        self.assertEqual(len(calls), len(waited))
        self.assertEqual(len({(x["unit"], x["request"]) for x in calls}), len(lines))
        self.assertTrue(all(x["end"] >= x["begin"] for x in calls))


# ── the measuring from outside ──────────────────────────────────────────────────────────────
@contextlib.contextmanager
def put_back() -> Iterator[None]:
    """A worker changes the code of its process for good. Here it is as before in the end."""
    kept = {name: getattr(R.Working, name) for name in ("__init__", "advance", "give", "finish")}
    with mock.patch.multiple(R.Working, **kept), mock.patch.object(R.Member, "advance", R.Member.advance), \
            mock.patch.object(D, "explore", D.explore):
        yield


class TestMeasuring(Case):

    def test_the_kind_of_a_file(self) -> None:
        root = self.root
        for folder in ("cache", "work/development-341/S1/harness"):
            (root / folder).mkdir(parents=True)
        digest = "a" * 64
        for path, unit, kind in (
                ("work/development-341/S1/harness/episodes.jsonl", 341, "work/harness/episodes.jsonl"),
                ("work/development-341/evaluation.jsonl", 341, "work/evaluation.jsonl"),
                (f"cache/.tmp-{digest}-{digest}.json", None, "cache/*"), ("cache", None, "cache/"),
                ("parts/.tmp-unit_341.json", 341, "parts/unit.json"),
                (f"blobs/.tmp-{digest}", None, "blobs/*"), ("raw/texts.jsonl.gz", None, "raw/texts.jsonl.gz")):
            with self.subTest(path=path):
                self.assertEqual(B.kind_of_file(root / path, root), (unit, kind))
        self.assertEqual(B.kind_of_file(Path("/elsewhere/a"), root), (None, "beside the run"))

    @unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
    def test_the_work_of_a_worker_is_seen_as_the_run_counts_it(self) -> None:
        """Two units through the code of a worker, in this process: the content that is seen from
        outside is what the run counts, and the seconds of the units are the working time."""
        given = [dataclasses.replace(u, arms=arms) for u, arms in zip(
            B.short_units(), (("START", "P", "S1", "T"), ("P", "S1")))]
        run = R.Run(self.root / "run", B.protocol(
            given, horizon=20, episodes=(2, 3), held_out=4, open_loop=1, settings=SETTINGS), R.qmdp())
        synced = mock.Mock()
        with put_back(), mock.patch.object(B, "REAL_SYNC", synced):
            writes = B.Writes(self.root, None)
            hand = B.Hand(self.root, writes, False)
            with mock.patch("os.fsync", writes):
                team, parts = R.Team(run.job, run.units, R._nobody), []      # type: R.Team, List[Json]
                while True:
                    wants, over = team.advance()
                    parts += over
                    hand.waits()
                    if not wants:
                        break
                    solved = run.policies.of(wants, True)
                    hand.goes_on()
                    team.give(solved, run.solver.kind)
            hand.over()
        self.assertGreater(synced.call_count, 50)
        rows = {x["content"]["unit"]: x for x in B._lines(self.root / "units.jsonl")}
        self.assertEqual(set(rows), {u.unit for u in given})
        for part in parts:
            x, seconds = B.Content.of(rows[part["unit"]]["content"]), rows[part["unit"]]["seconds"]
            self.assertEqual((x.held_out, x.ends), (1, len(x.arms)))
            for work in x.arms:
                counted = part["times"][work.arm]
                self.assertEqual(
                    [sum(s[i] for s in work.steps) for i in range(3)] + [len(work.wants)],
                    [counted["episodes"], counted["evaluation episodes"], counted["looks"],
                     counted["solves wanted"]], work.arm)
                self.assertEqual(len(work.steps), len(work.wants) + 1)
                if work.arm in ("START", "P"):            # a look is evaluated with the step after its own
                    self.assertEqual([i for i, s in enumerate(work.steps) if s.evaluated],
                                     [1] if work.arm == "START" else [2, 3])
                for got, due in zip(seconds["arms"][work.arm], counted["seconds"].values()):
                    self.assertAlmostEqual(got, due, delta=0.05)
            timed = sum(map(sum, seconds["arms"].values())) + seconds["held_out"] + seconds["ends"]
            self.assertGreaterEqual(seconds["whole"], timed)
            self.assertGreater(min(seconds["held_out"], seconds["ends"]), 0)
        worker = B._lines(self.root / "workers.jsonl")[0]
        self.assertAlmostEqual(sum(x["seconds"]["whole"] for x in rows.values()), worker["working"], delta=0.05)
        self.assertEqual(worker["largest team"], 2)
        episodes = {(x["unit"], x["kind"]): x["number"] for x in worker["writes"]}
        for part in parts:
            self.assertGreaterEqual(episodes[part["unit"], "work/harness/episodes.jsonl"],
                                    sum(t["episodes"] for t in part["times"].values()))

    def test_the_waiting_is_no_work(self) -> None:
        """A round is over when it is told. What a worker waits, between two rounds or for an answer in the
        middle of a unit, is in the seconds of no unit."""
        with put_back():
            hand = B.Hand(self.root, B.Writes(self.root, None), True)
        pipe = B._Pipe(mock.Mock(poll=lambda _: time.sleep(0.2)), hand)
        pipe.send(("at", 340))
        self.assertEqual(hand.phases, [])
        for _ in range(3):
            hand._in(340, pipe.recv)
            pipe.send(("advanced", ({}, [])))
            pipe.recv()
        times = [t for phase in hand.phases for t in phase]
        self.assertEqual((len(times), times), (6, sorted(times)))
        self.assertEqual((hand.waits_, len(hand.teams)), (6, 3))
        self.assertGreaterEqual(hand.waiting, 1.2)
        self.assertLess(max(hand.working, hand.whole[340]), 0.5)

    def test_a_process_is_killed_once_for_each_point(self) -> None:
        with mock.patch.object(B.os, "kill") as kill:
            for point in (*B.KILLS, *B.KILLS):
                B.die(self.root, point)
        self.assertEqual(kill.call_count, 5)
        self.assertEqual([x["point"] for x in B._lines(self.root / "kills.jsonl")], list(B.KILLS))

    def test_the_points_of_the_kills_are_where_they_say(self) -> None:
        """Between the policy file and its entry: the first is durable under its name and the second is
        not there. Between the entry and the answer: both are there."""
        blobs = DP.BlobStore(self.root / "run" / "blobs")
        cache = DP.PolicyCache(self.root / "run" / "cache", blobs)
        policies = R.Policies(R.qmdp(), self.root / "other")
        document = WRONG.document
        tables = DP.solver_input(DP.deployment_tables(document, DP.prior_values(document)))
        digest = DP.sha256(tables)
        policy = policies.of({digest: tables})[digest].policy
        assert policy is not None
        settings = SETTINGS.digest()

        class Killed(BaseException):
            pass
        for point, entry in ((B.KILLS[1], False), (B.KILLS[2], True)):
            with self.subTest(point=point), mock.patch("os.fsync", B.Writes(self.root, point)), \
                    mock.patch.object(B, "die", side_effect=Killed) as died:
                with self.assertRaises(Killed):
                    cache.store(settings, digest, policy, DP.TEST_QMDP, "a solve")
                self.assertEqual(died.call_args.args[1], point)
                self.assertEqual(blobs.get(DP.sha256(policy)), policy)
                self.assertEqual(any(p.suffix == ".json" and not p.name.startswith(".")
                                     for p in cache_files(self.root / "run" / "cache")), entry)


def cache_files(folder: Path) -> List[Path]:
    return sorted(folder.iterdir()) if folder.is_dir() else []


# ── the steps, the committed file and K3 ────────────────────────────────────────────────────
class TestSteps(Case):

    def test_a_step_is_made_once_and_again_when_it_was_cut(self) -> None:
        steps, made = B.Steps(self.root), []              # type: B.Steps, List[str]

        def make(place: Path) -> int:
            place.mkdir(parents=True)
            made.append(place.name)
            if len(made) < 3:
                raise OSError("cut")
            return 7
        for _ in range(2):
            with self.assertRaises(OSError):
                steps.step("run-1-1", make)
        self.assertIsNone(steps.get("run-1-1"))
        self.assertEqual([B.Steps(self.root).step("run-1-1", make) for _ in range(2)], [7, 7])
        self.assertEqual(made, ["run-1-1", "run-1-1-again-1", "run-1-1-again-2"])
        self.assertEqual((steps.notes(), steps.place("run-1-1").name),
                         ({"run-1-1": 2}, "run-1-1-again-2"))

    def sequence(self, **found: Any) -> Tuple[List[str], Any]:
        """The sequence with made-up steps: the names of those it asks for, and what came of it."""
        asked: List[str] = []
        a_run = {f"run-{a}-{b}": measured(a, b) for a, b in B.ORDER}
        short = {f"short-{a}-{k}": {**measured(a, 1), "killed": list(killed)} for a in B.ARRANGEMENTS
                 for k, killed in (("whole", ()), ("killed", B.KILLS))}
        given = {"live": {"holds": True, "points": []}, "live-chosen": {"holds": True},
                 "replay-chosen": measured(1, 1), **a_run, **short, **found}

        def step(_: Any, name: str, make: Any) -> Any:
            asked.append(name)
            return given.get(name, 0)
        with mock.patch.object(B.Steps, "step", step), mock.patch.object(B.Steps, "place", lambda *_: self.root):
            try:
                return asked, B.sequence(self.root)
            except (B.Stopped, B.Incorrect) as error:
                return asked, error

    def test_the_order_of_the_benchmark(self) -> None:
        asked, said = self.sequence()
        self.assertEqual(asked, [
            "before", "live", "short-live", "warm-up", *(f"run-{a}-1" for a in (1, 2, 3, 4)),
            *(f"run-{a}-2" for a in (4, 3, 2, 1)), "solver",
            *(f"short-{a}-{k}" for a in (1, 2, 3, 4) for k in ("whole", "killed")),
            "live-chosen", "replay-chosen", "evaluation"])
        self.assertEqual(said["choice"]["arrangement"], 1)
        fast = {f"run-4-{b}": measured(4, b, seconds=50.0) for b in B.BLOCKS}
        asked, said = self.sequence(**fast)               # the pass of 4 was made before the runs
        self.assertEqual((said["choice"]["arrangement"], asked[-2:]), (4, ["short-4-killed", "evaluation"]))

    def test_where_it_stops(self) -> None:
        asked, said = self.sequence(live={"holds": False, "points": [{"what": "x", "holds": False}]})
        self.assertEqual((asked[-1], type(said)), ("live", B.Stopped))
        other = {"parts": {"300": "x", "301": "q"}}
        asked, said = self.sequence(**{"run-3-1": measured(3, 1, **other)})
        self.assertEqual((asked[-1], type(said)), ("run-3-1", B.Incorrect))
        asked, said = self.sequence(**{"replay-chosen": measured(1, 1, raw={"texts.jsonl.gz": "x"})})
        self.assertEqual((asked[-1], type(said)), ("replay-chosen", B.Incorrect))
        bad = {**measured(2, 1), "killed": list(B.KILLS), "raw": {}}
        asked, said = self.sequence(**{"short-2-killed": bad})
        self.assertEqual((asked[-1], type(said)), ("short-2-killed", B.Incorrect))

        def ended(a: int, b: int) -> Json:
            return measured(a, b, ended="a limit", seconds=None, played=None)
        asked, said = self.sequence(**{"run-4-1": ended(4, 1)})
        self.assertNotIn("run-4-2", asked)                # it is not run again, and the others go on
        self.assertNotIn("short-4-whole", asked)
        self.assertEqual(said["choice"]["arrangement"], 1)
        for second, last in (((2, 1), "run-4-1"), ((1, 2), "run-1-2")):
            found = {"run-4-1": ended(4, 1), "run-{}-{}".format(*second): ended(*second)}
            asked, said = self.sequence(**found)
            self.assertEqual((asked[-1], type(said)), (last, B.Stopped))


class TestEvidence(Case):

    def finished(self) -> Path:
        """The folder of a benchmark with made-up measurements at their real size."""
        steps, given = B.Steps(self.root), [B.content(u, B.table()) for u in B.units()]
        many = {f"{i:064x}": f"{i:064x}" for i in range(1_500)}
        found: Json = {
            "before": B.before(), "evaluation": {"seconds": 60.0},
            "solver": {"peaks": {"solver address space": 5 * B.GIB}},
            "live": {"holds": True, "said": {"logical requests": 128},
                     "stood in for": {"unit-arms that can ask": 32}},
            **{f"run-{a}-{b}": {**simulated(a, b, given, price(), 1.0 if a != 4 else 0.99),
                                "policies": many, "peaks": peaks(**{"solver address space": 3 * B.GIB}),
                                "parts": {str(u.unit): "p" for u in B.units()}} for a, b in B.ORDER},
            **{f"short-{r['arrangement']}-{'killed' if r['killed'] else 'whole'}": r for r in short_runs()}}
        for name, x in found.items():
            steps.step(name, mock.Mock(return_value=x))
        return self.root

    def test_the_file_gives_its_decision_and_its_forecast_again(self) -> None:
        with mock.patch.object(R, "write_durably", lambda path, data: path.write_bytes(data)):
            data = B.evidence(self.finished(), 30.0, 600.0, 3_000.0)
            with mock.patch.object(R, "running_code", lambda: "0" * 64), self.assertRaises(R.Refused):
                B.evidence(self.root, 30.0, 600.0, 3_000.0)
        text = DP.canonical(data)
        B.publishable(text, self.root)
        for place in (self.root, D.ROOT):
            with self.assertRaises(R.Refused):
                B.publishable(text + str(place).encode(), self.root)
        with self.assertRaises(R.Refused):
            B.publishable(b"x" * (B.MOST_BYTES + 1), self.root)
        chosen = data["decided"]["choice"]["arrangement"]
        self.assertEqual(chosen, 4)
        self.assertEqual(data["decided"]["forecast"]["unit-arms"], 11_063)
        self.assertEqual(data["inputs"]["requests of the final run"], 4 * sum(
            a in R.LIVE for u in B.registered(B.relevant()) for a in u.arms))
        self.assertEqual(data["decided"]["calendar"]["P"], data["decided"]["forecast"]["P"])
        self.assertEqual(len(data["decided"]["check before"]), 8)
        file = self.root / "file.json"
        file.write_bytes(text + b"\n")
        self.assertTrue(B.numbers(file)["as the file says"])
        again = json.loads(text)
        again["runs"][0]["played"] *= 2
        file.write_bytes(DP.canonical(again) + b"\n")
        self.assertFalse(B.numbers(file)["as the file says"])
        again = json.loads(text)
        again["shared"][again["runs"][0]["content"]][0]["arms"][0][1][1][0] += 1
        file.write_bytes(DP.canonical(again) + b"\n")
        with self.assertRaises(R.Refused):
            B.numbers(file)

    def git(self, *words: str) -> str:
        done = subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t",
                               *words], capture_output=True, check=True, text=True)
        return done.stdout.strip()

    def put(self, path: str, text: str) -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "a")
        return self.git("rev-parse", "HEAD")

    def test_k3_allows_the_one_new_file_and_nothing_else(self) -> None:
        mine = B.EVIDENCE.relative_to(D.ROOT).as_posix()
        self.assertEqual(mine, "docs/thesis/results/t15/development/schedule_benchmark.json")
        self.git("init", "-q")
        old = "docs/thesis/results/t15/a.json"
        there = (old, "tests/t15_stats.py", "tests/t15_runs.py", "pomdp/a.py", "julia/a.jl", "shared/a.py",
                 "runtime/a.py", "domain/a.py", "domains/box_push/a.py", "uv.lock")
        for path in there:
            self.put(path, f"some lines of {path}\n" * 20)
        base = self.commit()
        self.assertFalse(B.unchanged(base, self.root)["holds"])                   # the file is not there
        self.put(mine, "new")
        self.put("tests/t15_runs.py", "changed")
        self.assertFalse(B.unchanged(base, self.root)["holds"])                   # it is not committed
        good = self.commit()
        said = B.unchanged(base, self.root)
        self.assertEqual((said["holds"], said["differences"], said["commit"]), (True, [[mine, "A"]], good))
        for path in there:
            if path == "tests/t15_runs.py":
                continue
            with self.subTest(changed=path):
                self.put(path, "changed")
                self.assertFalse(B.unchanged(base, self.root)["holds"])
                self.commit()
                self.assertIn([path, "M"], B.unchanged(base, self.root)["differences"])
                self.git("checkout", "-q", good)
        for what in ("deleted", "renamed", "added", "loose"):
            with self.subTest(what=what):
                if what == "deleted":
                    (self.root / old).unlink()
                elif what == "renamed":
                    self.git("mv", old, old + "l")
                else:
                    self.put("docs/thesis/results/t15/b.json", "b")
                if what != "loose":
                    self.commit()
                self.assertFalse(B.unchanged(base, self.root)["holds"])
                if what != "loose":
                    self.git("checkout", "-q", good)


# ── the runs in processes of their own ──────────────────────────────────────────────────────
@unittest.skipUnless(FULL, "MAAOS_T15_FULL=1: the short live passes and runs, with the policies of the tests")
class TestRuns(Case):

    def test_the_live_pass_in_two_arrangements(self) -> None:
        """Both are killed once and store the same answers. 18 requests are too few to have every kind of
        answer; everything else that is checked holds."""
        one = B.live(self.root / "one", 4, B.short(SETTINGS), solver="qmdp", interrupted=B.FIRST_SHORT)
        two = B.live(self.root / "two", 1, B.short(SETTINGS), solver="qmdp", interrupted=B.FIRST_SHORT,
                     others=[self.root / "one"])
        self.assertEqual(one["answers"], two["answers"])
        for said in (one, two):
            self.assertLessEqual({p["what"] for p in said["points"] if not p["holds"]},
                                 {"every kind of answer is there"}, said)
        self.assertFalse((self.root / "one" / "run" / "diagnostics").exists())     # A.20, 4

    def run_(self, name: str, a: int) -> Path:
        return B.planned(self.root / name, B.short(SETTINGS), a, answers=self.root / "live" / "live",
                         solver="qmdp", faults=True)

    def test_the_short_runs_whole_killed_and_ended_by_a_limit(self) -> None:
        B.whole(B.planned(self.root / "live", B.short(SETTINGS), 4, solver="qmdp", faults=True,
                          how=B.Arrangement(3, 2, False)))
        recovery: List[Json] = []
        for a in (1, 4):
            for name, make in (("whole", B.whole), ("killed", B.killed)):
                place = make(self.run_(f"{a}-{name}", a))
                recovery.append({**B.record(place, 1), "killed": [
                    x["point"] for x in B._lines(place / "kills.jsonl")]})
        self.assertEqual(B.recovered(recovery)["arrangements"], [1, 4])
        whole = recovery[::2]
        for run in whole:                                 # what the whole ones measured
            self.assertGreater(len(run["without"]), 0)
            self.assertEqual((run["ended"], run["limits"]["worker"]), (None, [R.WORKER_MEMORY]))
            self.assertEqual(run["peaks"]["workers at once"], B.ARRANGEMENTS[run["arrangement"]].workers)
            self.assertEqual({x["unit"] for x in run["content"]}, {u.unit for u in B.short_units()})
            self.assertAlmostEqual(sum(x["whole"] for x in run["units"].values()),
                                   sum(x["working"] for x in run["workers"]), delta=1)
        self.assertGreater(B.same(whole)["equal"], 100)   # B1 and B2 on them
        with mock.patch.object(B, "program", lambda module, *words: [
                sys.executable, "-B", "-c", TOO_MUCH, *words]):
            ended = B.record(B.whole(self.run_("ended", 4)), 2)
        self.assertIn("GiB resident", ended["ended"])
        self.assertIsNone(ended["seconds"])               # what a run seals at its beginning is there, no result
        self.assertLessEqual(ended["raw"].items(), whole[0]["raw"].items())
        self.assertFalse(any(name.startswith("unit_arms") for name in ended["raw"]))
        self.assertTrue(2 <= len(ended["parts"]) < 8 and ended["writes"])
        self.assertEqual(B.same([*whole, ended])["ended by a limit"], 1)
        missed = B.engineering([*whole, ended])[4]
        self.assertTrue(any("ended" in x for x in missed))
        self.assertTrue(any("resident" in x for x in missed))


#: A run that the watchdog ends: when two units are finished it is told of 1,024 GiB.
TOO_MUCH = """
import dataclasses, sys
from pathlib import Path
from tests import t15_benchmark, t15_loop
place, real = Path(sys.argv[-1]), t15_loop.memory_use
def measure():
    now, done = real(), len(list((place / "run" / "parts").glob("unit_*.json")))
    return dataclasses.replace(now, resident=2 ** 40) if done > 1 else now
t15_loop.memory_use = measure
t15_benchmark.work(place)
"""


if __name__ == "__main__":
    unittest.main()
