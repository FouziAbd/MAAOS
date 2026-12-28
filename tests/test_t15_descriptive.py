"""T15, A.21, 3: `tests.t15_descriptive`. Every outcome here is made up; the one committed run that is read
is a development run."""
from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import platform
import random
import tempfile
import unittest
import unittest.mock
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from tests import (
    t15_data as D,
    t15_descriptive as X,
    t15_eval as V,
    t15_integrity as I,
    t15_loop as L,
    t15_stats as T,
)

Json = Dict[str, Any]
RUN = D.PROTOCOL.parent / "development_v4" / "wedge"
RULES = V.Rules.of(D.true_start().document, D.BUDGET)
CENT, STEP, GOAL, JAM = Fraction(1, 100), Fraction(-1, 50), Fraction(2), Fraction(-3, 20)


def protocol(starts: Mapping[str, Tuple[str, int]], arms: Sequence[str] = ("H1", "S1"), **more: Any) -> Json:
    """Starts by name with their stratum and their number of units."""
    number = itertools.count(1)
    return {"starts": {s: {"stratum": stratum, "gated": True, "null": False, "relevant": True, **more}
                       for s, (stratum, _) in starts.items()},
            "units": [{"unit": next(number), "start": s, "stream": k, "arms": list(arms)}
                      for s, (_, n) in starts.items() for k in range(n)]}


def row(unit: int, arm: str, value: Any = 0, complete: bool = True, fault: bool = False) -> Json:
    return {"unit": unit, "arm": arm, "complete": complete, "fault_affected": fault,
            "horizon_return": str(Fraction(value))}


def made(p: Json, value: Mapping[Tuple[int, str], Any], lost: Sequence[Tuple[int, str]] = (),
         requests: Sequence[Json] = (), label: Tuple[str, str] = ("a", "b")) -> Json:
    rows = {(u["unit"], a): row(u["unit"], a, value.get((u["unit"], a), 0), (u["unit"], a) not in lost)
            for u in p["units"] for a in u["arms"]}
    return X.contrast(p, rows, requests, "H1", "S1", X.of_rows(rows, "horizon_return"), label, X.INJECTED)


class TestAContrast(unittest.TestCase):

    def test_every_start_has_the_same_weight(self) -> None:
        p = protocol({"a": ("E", 2), "b": ("E", 4)})
        found = made(p, {(1, "H1"): 1, (2, "H1"): 3, (3, "H1"): 1, (6, "S1"): 5})
        self.assertEqual(found["estimate"], float((Fraction(4, 2) + Fraction(1 - 5, 4)) / 2))
        self.assertEqual((found["starts"], found["registered units"], found["pairs"]), (2, 6, 6))
        self.assertEqual(found["contrast"], "H1 - S1")
        self.assertIsNone(found["interval not available"])

    def test_the_interval_is_that_of_the_registered_procedure_and_stream(self) -> None:
        r = random.Random(3)
        p = protocol({"a": ("E", 5), "b": ("B", 7), "c": ("O", 5)})
        value = {(u["unit"], a): Fraction(r.randint(-900, 900), 700) for u in p["units"] for a in ("H1", "S1")}
        gaps = [[value[u["unit"], "H1"] - value[u["unit"], "S1"] for u in p["units"] if u["start"] == s]
                for s in "abc"]
        own = T.analyse(T.sample_of(gaps), T.ENDPOINTS["11a"], T.generator("descriptive", "x", "y"), 9_999)
        found = made(p, value, label=("x", "y"))
        self.assertEqual(found["interval"], list(own.interval()))
        assert own.estimate is not None
        self.assertAlmostEqual(found["estimate"], float(own.estimate), places=8)
        self.assertEqual(found["stream"], "t15|descriptive|x|y")
        self.assertNotEqual(made(p, value, label=("x", "z"))["interval"], found["interval"])
        self.assertEqual(made(p, value, label=("x", "y")), found)

    def test_a_start_without_a_pair_is_not_dropped_and_not_reweighted(self) -> None:
        p = protocol({"a": ("E", 2), "b": ("E", 2)})
        found = made(p, {(1, "H1"): 1}, lost=[(3, "H1"), (4, "S1")])
        self.assertIsNone(found["estimate"])
        self.assertIsNone(found["interval"])
        self.assertEqual(found["estimate not available"], X.NO_PAIR)
        self.assertEqual(found["pairs of each start"], {"a": 2, "b": 0})
        self.assertEqual((found["starts"], found["pairs"]), (2, 2))

    def test_a_start_with_one_pair_gives_the_estimate_alone(self) -> None:
        p = protocol({"a": ("E", 2), "b": ("E", 2)})
        found = made(p, {(1, "H1"): 1, (3, "H1"): 4}, lost=[(4, "S1")])
        self.assertEqual(found["estimate"], (0.5 + 4) / 2)
        self.assertIsNone(found["interval"])
        self.assertEqual(found["interval not available"], T.TOO_FEW_PAIRS)

    def test_equal_differences_have_no_interval(self) -> None:
        p = protocol({"a": ("E", 3), "b": ("E", 3)})
        found = made(p, {(u, "H1"): 1 for u in (1, 2, 3)})
        self.assertEqual((found["estimate"], found["interval"]), (0.5, None))
        self.assertEqual(found["interval not available"], T.NO_VARIANCE)

    def test_no_unit_at_all(self) -> None:
        found = made(protocol({"a": ("E", 3)}, arms=("S1", "P")), {})
        self.assertEqual((found["starts"], found["estimate"], found["interval"]), (0, None, None))

    def test_who_is_in_it(self) -> None:
        p = protocol({"e": ("E", 2), "b": ("B", 2), "o": ("O", 2), "null": ("E", 2), "known": ("E", 2)})
        p["starts"]["null"]["null"], p["starts"]["known"]["gated"] = True, False
        p["units"][0]["arms"] = ["S1"]                    # a unit that is not live
        self.assertEqual(X.units_of(p, ("H1", "S1"), X.INJECTED), {"b": [3, 4], "e": [2], "o": [5, 6]})
        self.assertEqual(X.units_of(p, ("H1", "S1"), ("E",)), {"e": [2]})
        self.assertEqual(X.units_of(p, ("S1",), X.INJECTED, ["o", "null"]), {"o": [5, 6]})

    def test_the_incomplete_units_by_arm_start_and_cause(self) -> None:
        p = protocol({"a": ("E", 3), "b": ("E", 3)})
        none = {"unit": 1, "arm": "H1", "end": 40, "round": 2, "kind": "revision", "answer": None}
        requests = [{**none, "unit": 2, "answer": "f" * 64}, none, {**none, "end": 80, "round": 1}]
        found = made(p, {(3, "H1"): 7}, lost=[(1, "H1"), (1, "S1"), (4, "H1")], requests=requests)
        cause = "no answer to a revision at 40 episodes, round 2"
        other = "incomplete, and no request without an answer"
        self.assertEqual(found["incomplete"], {"H1": {"a": {cause: 1}, "b": {other: 1}},
                                               "S1": {"a": {other: 1}}})
        self.assertEqual((found["pairs"], found["registered units"]), (4, 6))
        self.assertEqual(found["estimate"], 7 / 2 / 2)

    def test_an_absent_row_is_incomplete_and_a_fault_is_counted(self) -> None:
        p = protocol({"a": ("E", 3)})
        rows = {(u, a): row(u, a, u, fault=(u, a) == (2, "S1")) for u in (1, 2, 3) for a in ("H1", "S1")}
        del rows[3, "S1"]
        found = X.contrast(p, rows, [], "H1", "S1", X.of_rows(rows, "horizon_return"), ("a", "b"), "E")
        self.assertEqual((found["pairs"], found["pairs with a fault"]), (2, 1))
        self.assertEqual(found["incomplete"]["S1"], {"a": {"no result": 1}})

    def test_a_value_between_two_ends(self) -> None:
        p = protocol({"a": ("E", 2), "b": ("E", 2)})
        rows = {(u["unit"], a): row(u["unit"], a) for u in p["units"] for a in u["arms"]}
        value = {key: X.Range(Fraction(key[0]), Fraction(key[0])) for key in rows}
        value[1, "H1"], value[4, "S1"] = X.Range(Fraction(0), Fraction(5)), X.Range(Fraction(1), Fraction(4))
        found = X.contrast(p, rows, [], "H1", "S1", value, ("a", "b"), "E", parts=100)
        self.assertNotIn("estimate", found)
        ends = found["a value is known as a range"]
        self.assertEqual(ends["at the least"]["estimate"], (-1 / 2 + 0) / 2)
        self.assertEqual(ends["at the most"]["estimate"], (4 / 2 + 3 / 2) / 2)

    def test_totals_are_not_rounded(self) -> None:
        r = random.Random(5)
        gaps = [[r.randint(-300_000, 300_000) * CENT for _ in range(n)] for n in (30, 5, 10, 30)]
        found = X.summed(gaps, ("a", "b"), 100)
        self.assertEqual(found["estimate"], float(sum(sum(g) / len(g) for g in gaps) / 4))
        low, high = found["interval"]
        self.assertTrue(low < found["estimate"] < high)
        # The same through the rounding of the evaluator, a thousandth of the size.
        small = X.summed([[x / 1_000 for x in g] for g in gaps], ("a", "b"))["interval"]
        self.assertAlmostEqual(low, 1_000 * small[0], places=4)
        self.assertAlmostEqual(high, 1_000 * small[1], places=4)
        with self.assertRaisesRegex(ValueError, "no multiple"):
            X.summed([[CENT / 3, CENT]], ("a", "b"), 100)


class TestTheGroups(unittest.TestCase):

    def test_they_are_the_22_starts(self) -> None:
        listed = [s for group in X.GROUPS.values() for s in group]
        self.assertEqual({g: len(v) for g, v in X.GROUPS.items()}, {"F": 11, "N": 4, "G": 7})
        # By their parts, as A.21 says them: every start of N has the arrival of Goto; every one of F has the
        # opening of the door or the arrival of Enter, or is the one double of two R1 removals.
        ends = {g: [set(s.split(" & ")) for s in v] for g, v in X.GROUPS.items()}
        self.assertTrue(all(X.GOTO in s for s in ends["N"]))
        odd = {X.A, X.LEFT}
        self.assertTrue(all((s & {X.OPEN, X.ENTER} or s == odd) and X.GOTO not in s for s in ends["F"]))
        self.assertEqual(sum(s == odd for s in ends["F"]), 1)
        self.assertFalse(any(s & {X.OPEN, X.ENTER, X.GOTO} for s in ends["G"]))
        self.assertEqual(len(set(listed)), 22)
        known = {s.id for s in D.starts()}
        self.assertLessEqual(set(listed), known)

    def test_what_is_reported(self) -> None:
        self.assertEqual(X.SHOWN, {"F": ("F",), "N and G": ("N", "G"), "N": ("N",), "G": ("G",)})


# ── the return of the learning episodes, against every way in which the episodes can have gone ──
Skill = Tuple[str, str]                                   # its name and its status


def goes(attempts: Sequence[Skill], arrived: bool) -> Fraction:
    """The return without discount of one episode, by the text of A.21."""
    total = STEP * (len(attempts) if arrived else D.BUDGET) + (GOAL if arrived else 0)
    return total + sum(JAM for name, status in attempts if name == "ClearJam" and status == "ok")


class TestTheTrainingReturn(unittest.TestCase):
    inside = frozenset(RULES.goal_literals)

    def records(self, attempts: Sequence[Skill], arrived: bool) -> List[Tuple[Any, ...]]:
        out: List[Tuple[Any, ...]] = [("initial", frozenset())]
        for i, (name, status) in enumerate(attempts):
            last = arrived and i == len(attempts) - 1
            out.append(("step", frozenset(), f"{name}(A)", self.inside if last else frozenset(),
                        (status, "none")))
        return out

    def told(self, episodes: Sequence[Tuple[Sequence[Skill], str, bool, bool]]) -> X.Range:
        """Episodes as (attempts, letter of the end, arrived, whether the last attempt has no record)."""
        words, stops, counts = [], [], V.collections.Counter()
        for i, (attempts, end, arrived, lost) in enumerate(episodes):
            known = attempts[:-1] if lost else attempts
            words.append(f"{end}{len(attempts)}.{len(known)}.{len(attempts)}")
            counts.update(self.records(known, arrived))
            if end == "f":
                stops.append({"episode": i, "end": L.FAULTED, "reason": "", "class": L.CLASS_B, "hidden": True,
                              "limit": False, "primitive": len(attempts), "began": True})
        most = max((len(e[0]) for e in episodes), default=0)
        tally = {"episodes": len(words), "most": most, "stops": stops, "lines": " ".join(words)}
        self.assertIsNone(L.tally_problem(tally, len(words), D.BUDGET))
        return X.training_return(RULES, tally, counts)

    def test_the_prices_are_those_of_the_text(self) -> None:
        self.assertEqual((RULES.step, RULES.goal, dict(RULES.skills)), (STEP, GOAL, {"ClearJam": JAM}))

    def test_by_hand(self) -> None:
        walk, jam, refused = ("Goto", "ok"), ("ClearJam", "ok"), ("Goto", "fail")
        self.assertEqual(self.told([([walk, jam, walk], "g", True, False)]), (Fraction(179, 100),) * 2)
        self.assertEqual(self.told([([walk, refused], "n", False, False)]), (Fraction(-1),) * 2)
        self.assertEqual(self.told([([jam] * 50, "b", False, False)]), (Fraction(-17, 2),) * 2)
        self.assertEqual(self.told([]), (Fraction(0),) * 2)

    def test_an_attempt_without_a_record_is_a_range(self) -> None:
        walk = ("Goto", "ok")
        self.assertEqual(self.told([([walk, walk], "f", False, True), ([walk], "g", True, False)]),
                         (Fraction(83, 100), Fraction(98, 100)))

    def test_it_holds_what_the_episodes_can_have_given(self) -> None:
        """Random episodes. What no file says, which is the skill of a lost attempt and which of the
        stopped episodes arrived, is tried in every way: the two ends are the least and the greatest."""
        r = random.Random(11)
        ranges = 0
        for _ in range(150):
            episodes, open_ones, free = [], [], []
            for _ in range(r.randint(1, 5)):
                n = r.choice((1, 2, 5, 50))
                attempts = [(r.choice(("Goto", "ClearJam", "Enter")), r.choice(("ok", "fail")))
                            for _ in range(n)]
                end = r.choice("gnf") if n < 50 else r.choice("gbf")
                lost = end == "f" and r.random() < 0.5
                arrived = end == "g" or end == "f" and not lost and r.random() < 0.5
                if arrived:
                    attempts[-1] = ("Enter", "ok")
                episodes.append((attempts, end, arrived, lost))
                if end == "f" and not lost:
                    open_ones.append(len(episodes) - 1)
                if lost:
                    free.append(len(episodes) - 1)
            came = sum(episodes[i][2] for i in open_ones)
            totals = []
            for these in itertools.combinations(open_ones, came):
                for skills in itertools.product((("Goto", "ok"), ("ClearJam", "ok")), repeat=len(free)):
                    at = dict(zip(free, skills))
                    totals.append(sum((goes([*a[:-1], at[i]] if i in at else a,
                                            i in these if i in open_ones else arrived)
                                       for i, (a, _, arrived, _) in enumerate(episodes)), Fraction(0)))
            self.assertEqual(self.told(episodes), (min(totals), max(totals)), episodes)
            ranges += min(totals) < max(totals)
        self.assertGreater(ranges, 20)

    def test_records_that_do_not_fit_are_refused(self) -> None:
        tally = {"episodes": 1, "most": 3, "stops": [], "lines": "n1.1.3"}
        with self.assertRaisesRegex(ValueError, "further arrivals"):
            X.training_return(RULES, tally, V.collections.Counter(self.records([("Enter", "ok")], True)))
        with self.assertRaisesRegex(ValueError, "further arrivals"):
            X.training_return(RULES, {**tally, "lines": "g1.1.3"}, V.collections.Counter())
        with self.assertRaisesRegex(ValueError, "has a reward"):
            X.training_return(dataclasses.replace(RULES, skills={"Enter": STEP}), tally, V.collections.Counter())

    def test_on_a_development_run_it_is_the_return_that_the_traces_give(self) -> None:
        """The evaluation episodes of a real run keep their attempts in order, which gives the reference."""
        run, checked = V.RawRun.load(RUN), 0
        rules = V.Rules.of(run.texts[run.protocol["true"]], run.protocol["budget"])
        for x in itertools.islice(run.unit_arms, 6):
            for e in x["evaluations"]:
                counts: "V.collections.Counter[Any]" = V.collections.Counter()
                total = Fraction(0)
                for text in e["traces"]:
                    made_ = V.decode(rules, text)
                    here = [(a.skill, "fail" if a.refused else "ok") for a in made_]
                    counts.update(self.records(here, bool(made_) and made_[-1].arrived))
                    total += sum((rules.step + (0 if a.refused else rules.skills.get(a.skill, 0) + (
                        rules.goal if a.arrived else 0)) for a in made_), Fraction(0))
                    total += 0 if made_ and made_[-1].arrived else rules.step * (rules.budget - len(made_))
                self.assertEqual(X.training_return(rules, e["tally"], counts), (total, total))
                checked += 1
        self.assertGreater(checked, 20)


class TestTheWhole(unittest.TestCase):

    def one_run(self, lost: Optional[int] = None) -> Tuple[V.RawRun, List[Json]]:
        """The development run with its units given to two injected starts, and made-up arms and values."""
        run = V.RawRun.load(RUN)
        p = protocol({X.OPEN: ("E", 3), X.GOTO: ("E", 3)}, arms=("P", "S0", "S1", "S1h", "L", "H0", "H1"))
        run.protocol = {**run.protocol, "starts": p["starts"], "units": p["units"]}
        source = [x for x in run.unit_arms if x["arm"] == "S1"]
        arms, metrics = [], []
        for u in p["units"]:
            for k, arm in enumerate(u["arms"]):
                arms.append({**source[(u["unit"] + k) % len(source)], "unit": u["unit"], "arm": arm})
                metrics.append({**row(u["unit"], arm, (u["unit"] * (k + 2)) % 5, not (
                    arm == "H1" and u["unit"] == lost)), "restricted_time": 640 if k == 6 else 10 * u["unit"]})
        run.unit_arms = arms
        return run, metrics

    def test_the_three_together(self) -> None:
        run, metrics = self.one_run()
        found = X.analysed(run, metrics, RULES)
        self.assertEqual(set(found), {"h1-s1", "by-stop", "training"})
        streams = [c["stream"] for part in (found["h1-s1"], found["by-stop"], found["training"]["contrasts"])
                   for c in part.values()]
        self.assertEqual(streams, [f"t15|descriptive|{x}" for x in (
            "h1-s1|horizon return", "h1-s1|first recovery", "by-stop|F", "by-stop|N and G", "by-stop|N",
            "by-stop|G", "training|S1 - P", "training|S1 - S0", "training|H1 - S1")])
        time = found["h1-s1"]["episodes to the first recovery, stratum E"]
        self.assertEqual(time["estimate"], 640 - (20 + 50) / 2)
        self.assertEqual(found["by-stop"]["F"]["pairs"], 3)
        self.assertEqual(found["by-stop"]["N and G"]["estimate"], found["by-stop"]["N"]["estimate"])
        self.assertIsNone(found["by-stop"]["G"]["estimate"])
        self.assertEqual(set(found["training"]["arms"]), set(X.LEARNERS))
        gap = found["training"]["contrasts"]["S1 - P"]
        arms = found["training"]["arms"]
        self.assertAlmostEqual(gap["estimate"], arms["S1"]["estimate"] - arms["P"]["estimate"], places=9)
        self.assertEqual(arms["S1"]["estimate for one episode"], arms["S1"]["estimate"] / 640)
        self.assertEqual(found["training"]["attempts without a record"], dict.fromkeys(X.LEARNERS, 0))
        json.dumps(found, allow_nan=False)

    def test_the_arms_the_strata_and_the_weights_of_every_number(self) -> None:
        """Against sums made here, on starts of unequal size with other values in every arm and stratum."""
        run, _ = self.one_run()
        arms = ("P", "S0", "S1", "S1h", "L", "H0", "H1")
        p = protocol({X.OPEN: ("E", 2), X.GOTO: ("E", 4), X.WEDGE: ("E", 3), "b": ("B", 5), "o": ("O", 2)}, arms)
        p["starts"]["n"] = {"stratum": "E", "gated": True, "null": True, "relevant": False}
        p["units"].append({"unit": 99, "start": "n", "stream": 0, "arms": list(arms)})
        run.protocol = {**run.protocol, "starts": p["starts"], "units": p["units"]}
        words = L.words_of(next(x for x in run.unit_arms if x["arm"] == "S1")["tally"])
        r, rows, tallies, value = random.Random(8), [], [], {}
        for u in p["units"]:
            for arm in arms:
                # k goals after one attempt, and every other episode without the goal
                k = r.randint(1, 600)
                lines = ["g1.1.1"] * k + ["n1.1.1"] * (len(words) - k)
                records = [[["initial", []], 640], [["step", [], "Enter(A)", None, ["ok", "none"]], k]]
                tallies.append((u["unit"], arm, lines, records))
                mine = {"horizon_return": Fraction(r.randint(-99, 99), 64),
                        "restricted_time": 10 * r.randint(1, 64), "training": k * (GOAL + STEP) + (640 - k) * 50 * STEP}
                value[u["unit"], arm] = mine
                rows.append({**row(u["unit"], arm, mine["horizon_return"]),
                             "restricted_time": mine["restricted_time"]})
        learned = {(u, arm): X.Range(*[value[u, arm]["training"]] * 2) for u, arm, *_ in tallies}
        with unittest.mock.patch.object(X, "trained", return_value=(learned, dict.fromkeys(arms, 0))):
            found = X.analysed(run, rows, RULES)

        def mean(name: str, first: str, second: Optional[str], *starts: str) -> float:
            means = []
            for s in starts:
                units = [u["unit"] for u in p["units"] if u["start"] == s]
                means.append(sum(Fraction(value[u, first][name]) - (
                    0 if second is None else value[u, second][name]) for u in units) / len(units))
            return float(sum(means) / len(means))
        injected, e = (X.OPEN, X.GOTO, X.WEDGE, "b", "o"), (X.OPEN, X.GOTO, X.WEDGE)
        live, stops, contrasts = found["h1-s1"], found["by-stop"], found["training"]["contrasts"]
        self.assertEqual(live["horizon return"]["estimate"], mean("horizon_return", "H1", "S1", *injected))
        self.assertEqual(live["episodes to the first recovery, stratum E"]["estimate"],
                         mean("restricted_time", "H1", "S1", *e))
        self.assertEqual({g: c["pairs"] for g, c in stops.items()}, {"F": 2, "N and G": 7, "N": 4, "G": 3})
        for name, starts in (("F", e[:1]), ("N and G", e[1:]), ("N", e[1:2]), ("G", e[2:])):
            self.assertEqual(stops[name]["estimate"], mean("horizon_return", "S1", "P", *starts), name)
        for first, second in (("S1", "P"), ("S1", "S0"), ("H1", "S1")):
            made_ = contrasts[f"{first} - {second}"]
            self.assertEqual(made_["estimate"], mean("training", first, second, *injected))
            self.assertEqual(made_["estimate for one episode"], made_["estimate"] / 640)
            self.assertIsNotNone(made_["interval"])
        self.assertEqual(tuple(found["training"]["arms"]), arms)
        for arm, said in found["training"]["arms"].items():
            self.assertEqual(said["estimate"], mean("training", arm, None, *injected))
            low, high = said["interval"]
            self.assertTrue(low < said["estimate"] < high)

    def test_an_incomplete_live_unit_leaves_the_live_contrasts_alone(self) -> None:
        (run, metrics), (other, whole) = self.one_run(lost=2), self.one_run()
        found, before = X.analysed(run, metrics, RULES), X.analysed(other, whole, RULES)
        self.assertEqual(found["by-stop"], before["by-stop"])
        self.assertEqual(found["training"]["contrasts"]["S1 - P"], before["training"]["contrasts"]["S1 - P"])
        self.assertEqual(found["h1-s1"]["horizon return"]["pairs"], 5)
        self.assertEqual(found["training"]["contrasts"]["H1 - S1"]["pairs"], 5)
        self.assertEqual(found["training"]["arms"]["H1"]["complete units"], 5)

    def test_a_unit_without_all_its_episodes_is_refused(self) -> None:
        run, metrics = self.one_run()
        arms = list(run.unit_arms)
        arms[0] = {**arms[0], "tally": {**arms[0]["tally"], "episodes": 639}}
        run.unit_arms = arms
        with self.assertRaisesRegex(ValueError, "learning episodes"):
            X.analysed(run, metrics, RULES)
        with self.assertRaisesRegex(ValueError, "two rows"):
            X.analysed(self.one_run()[0], metrics + metrics[:1], RULES)


class TestTheCommand(unittest.TestCase):

    def test_twice_the_same_file_and_nothing_is_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for name in ("one", "two"):
                X.main(["--fixture", "--run", str(RUN), "--out", str(out / name)])
            self.assertEqual((out / "one").read_bytes(), (out / "two").read_bytes())
            said = json.loads((out / "one").read_bytes())
            self.assertEqual((said["format"], said["set"], said["resamples"]), (X.FORMAT, "development", 9_999))
            self.assertEqual((said["python"], said["numpy"]), (platform.python_version(), T.np.__version__))
            (out / "two").write_text("other")
            with self.assertRaises(FileExistsError):
                X.main(["--fixture", "--run", str(RUN), "--out", str(out / "two")])

    def test_a_development_run_is_none_of_the_final_set(self) -> None:
        with self.assertRaisesRegex(ValueError, "development data"):
            X.read(RUN, False)

    def test_final_data_with_other_planning_relevant_starts_are_refused(self) -> None:
        listed = [s for group in X.GROUPS.values() for s in group]
        with tempfile.TemporaryDirectory() as folder:
            for k, (starts, holds) in enumerate(((listed, True), (listed[1:], False), ([*listed, "one"], False))):
                place = Path(folder) / str(k)
                place.mkdir()
                for path in RUN.iterdir():
                    if not path.name.startswith("manifest_"):
                        (place / path.name).write_bytes(path.read_bytes())
                stated = {**json.loads((place / "protocol.json").read_bytes()), "set": D.FINAL,
                          "starts": protocol(dict.fromkeys(starts, ("E", 1)))["starts"], "units": []}
                (place / "protocol.json").write_bytes(D.canonical(stated) + b"\n")
                for kind in I.MANIFESTS:
                    I.seal(place, kind)
                if holds:
                    self.assertEqual(X.read(place, False)[0].protocol["set"], D.FINAL)
                else:
                    with self.assertRaisesRegex(ValueError, "the groups are not"):
                        X.read(place, False)
                with self.assertRaisesRegex(ValueError, "final data"):
                    X.read(place, True)

    def test_another_file_than_the_sealed_one_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder)
            for path in RUN.iterdir():
                (place / path.name).write_bytes(path.read_bytes())
            X.read(place, True)
            with open(place / "metrics.jsonl", "ab") as f:
                f.write(b"\n")
            with self.assertRaises(I.IntegrityError):
                X.read(place, True)


class TestWhereItStands(unittest.TestCase):

    def test_nothing_that_makes_judges_or_checks_evidence_imports_it(self) -> None:
        for path in sorted((D.ROOT / "tests").glob("t15_*.py")):
            if path.name != "t15_descriptive.py":
                self.assertNotIn("t15_descriptive", path.read_text("utf-8"), path.name)

    def test_it_is_no_part_of_the_code_of_a_run(self) -> None:
        for name in ("tests/t15_descriptive.py", "tests/test_t15_descriptive.py"):
            self.assertFalse(D.in_code(name, D.RUN_CODE))

    def test_it_names_no_gate_and_uses_no_registered_stream(self) -> None:
        tree = ast.parse((D.ROOT / "tests" / "t15_descriptive.py").read_text("utf-8"))
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(used & {"analysis_stream", "analyse_item", "ENDPOINTS", "holm", "rejects", "tails"})

    def test_its_streams_are_its_own(self) -> None:
        first = T.generator("descriptive", "h1-s1", "horizon return").integers(0, 2 ** 62, 4).tolist()
        self.assertNotEqual(first, T.analysis_stream("11a").integers(0, 2 ** 62, 4).tolist())
        whole = T.generator("descriptive|h1-s1|horizon return")
        self.assertEqual(first, whole.integers(0, 2 ** 62, 4).tolist())


if __name__ == "__main__":
    unittest.main()
