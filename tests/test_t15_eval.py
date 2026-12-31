"""T15 S7b: `tests.t15_eval`, the return, the measures, the held-out prediction and the items (ADR
T15, subtask S7b; decisions 11 and 14). Development data and hand-built data only."""
from __future__ import annotations

import collections
import dataclasses
import itertools
import json
import tempfile
import unittest
from unittest import mock
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import session as N
from pomdp import store as S
from shared.faults import FaultKind
from shared.skill_ir import Bernoulli, Deterministic, LiftedLiteral, Predicate
from tests import t12_corpus as C
from tests import t13_eval as E
from tests import t15_eval as V
from tests import t15_loop as L
from tests import t15_stats as T
from tests.t13_injections import removals
from tests.t8_data import SETUPS
from tests.test_t13_score import FIRM, atom, one, toy, two
from tests.test_t15_changes import FRESH, beta

Json = Dict[str, Any]
STEP, GOAL, SHAKE, D = F(-1, 50), F(2), F(-3, 20), F(49, 50)


@lru_cache(maxsize=None)
def rules() -> V.Rules:
    return V.Rules.of(C.base_document("wedge"), 50)


@lru_cache(maxsize=None)
def truth() -> V.Truth:
    return V.Truth(C.base_document("wedge"))


def start(removal: str) -> Json:
    return next(r for r in removals(C.base_document("wedge"))[0] if r.id == removal).document


def patched(document: Json, *operations: P.Operation) -> Json:
    applied = P.apply(P.open_lineage(document), operations)
    assert isinstance(applied, P.Applied), applied
    return applied.document()


def literal(text: str) -> LiftedLiteral:
    name, args = text[:-1].split("(")
    return LiftedLiteral(Predicate(name, tuple(args.split(","))))


# ── 1. returns ──────────────────────────────────────────────────────────────────────────────
OPEN, CLOSED = frozenset({("open", ("door",))}), frozenset({("jammed", ("door",))})
DONE = OPEN | {("at", ("A", "goal")), ("at", ("B", "goal"))}
ALMOST = OPEN | {("at", ("A", "goal")), ("at", ("B", "hall"))}


def step(call: str, pre: frozenset = CLOSED, post: Optional[frozenset] = None,
         failure: Optional[str] = None) -> S.RecordedStep:
    return S.RecordedStep((call,), call, pre, pre if post is None else post, frozenset(), (),
                          "failure" if failure else "success", (), failure)


def episode(steps: Sequence[S.RecordedStep], end: str = "halted_no_plan",
            censored: Optional[S.Censored] = None) -> S.RecordedEpisode:
    return S.RecordedEpisode(0, S.GREEDY, 1, CLOSED, tuple(steps), end, "u", 0, "s", 1, None, None,
                             "", "", None, 0.0, censored)


class TestReturn(unittest.TestCase):

    def value(self, *steps: S.RecordedStep, **more: Any) -> F:
        return V.episode_return(rules(), V.attempts_of(rules(), episode(steps, **more)))

    def test_an_episode_of_step_costs(self) -> None:
        """No goal, 50 steps: -(1 - 0.98^50) = -0.6358303."""
        walked = self.value(*[step("Goto(A,handle_left)")] * 50, end="budget_exhausted")
        self.assertEqual(walked, -(1 - D ** 50))
        self.assertEqual(f"{float(walked):.7f}", "-0.6358303")

    def test_a_halt_is_worth_its_idle_continuation(self) -> None:
        """Stopping early does not raise the return, and a skill's cost lowers it."""
        walk, shake = step("Goto(A,handle_left)"), step("ClearJam(A,handle_left,door)")
        for prefix in ([], [walk], [walk, shake], [shake, shake, walk]):
            halted = self.value(*prefix)
            idle = self.value(*prefix, *[walk] * (50 - len(prefix)), end="budget_exhausted")
            self.assertEqual(halted, idle)
            by_hand = -(1 - D ** 50) + sum(
                (D ** i * SHAKE for i, s in enumerate(prefix) if s is shake), F(0))
            self.assertEqual(halted, by_hand)

    def test_a_refused_call_costs_the_step(self) -> None:
        refused = step("ClearJam(A,handle_left,door)", failure="rejected_before_transition")
        failed = step("ClearJam(A,handle_left,door)", failure="unchanged")
        partial = step("ClearJam(A,handle_left,door)", failure="partial_execution")
        self.assertEqual(self.value(refused), -(1 - D ** 50))
        for tried in (failed, partial):
            self.assertEqual(self.value(tried), -(1 - D ** 50) + SHAKE)

    def test_the_goal_at_the_first_a_middle_and_the_last_step(self) -> None:
        walk, arrive = step("Goto(A,handle_left)"), step("Enter(B)", ALMOST, DONE)
        for before in (0, 7, 49):
            got = self.value(*[walk] * before, arrive, end="goal_reached")
            self.assertEqual(got, sum((STEP * D ** i for i in range(before + 1)), F(0))
                             + GOAL * D ** before)
        self.assertEqual(self.value(arrive, end="goal_reached"), F(99, 50))
        self.assertEqual(self.value(step("Enter(B)", ALMOST, DONE)), F(99, 50))    # not the label

    def test_the_faults(self) -> None:
        """Class A: nothing was drawn, and the steps left are charged. Class B: the hidden attempt
        is an attempt, not known to be refused; its arrival counts when its state was read."""
        shake = step("ClearJam(A,handle_left,door)")
        self.assertEqual(self.value(shake, end=S.FAULTED), -(1 - D ** 50) + SHAKE)

        def hidden(call: str, pre: frozenset, post: Optional[frozenset]) -> S.Censored:
            return S.Censored(call, pre, post, str(FaultKind.BACKEND_API_EXCEPTION.value), "s", "m")
        for post in (None, CLOSED):
            got = self.value(shake, end=S.FAULTED, censored=hidden(shake.call, CLOSED, post))
            self.assertEqual(got, -(1 - D ** 50) + SHAKE + D * SHAKE)
        arrived = hidden("Enter(B)", ALMOST, DONE)
        self.assertEqual(self.value(shake, end=S.FAULTED, censored=arrived),
                         STEP + SHAKE + D * (STEP + GOAL))
        self.assertEqual(self.value(end=S.FAULTED), -(1 - D ** 50))
        # a fault after a refusal that was read: the attempt costs the step and no more
        for refused, cost in ((True, F(0)), (False, SHAKE), (None, SHAKE)):
            censored = dataclasses.replace(hidden(shake.call, CLOSED, CLOSED), refused=refused)
            self.assertEqual(S.Censored.from_json(censored.to_json()), censored)
            self.assertEqual(self.value(shake, end=S.FAULTED, censored=censored),
                             -(1 - D ** 50) + SHAKE + D * cost)

    def test_a_call_the_true_model_does_not_have(self) -> None:
        """`Goto(A,goal)` in no table of the true model: refused it costs the step, walked it is
        scored by the same rule, and it can arrive."""
        call = "Goto(A,goal)"
        self.assertNotIn(call, DP.deployment_tables(
            C.base_document("wedge"), DP.prior_values(C.base_document("wedge"))).actions)
        self.assertEqual(self.value(step(call, failure="rejected_before_transition")),
                         -(1 - D ** 50))
        before = frozenset({("at", ("B", "goal"))})
        self.assertEqual(self.value(step(call, before, DONE)), F(99, 50))

    def test_the_text_of_the_attempts(self) -> None:
        attempts = (V.Attempt("ClearJam", False, False), V.Attempt("Goto", True, False),
                    V.Attempt("CooperateOpen", False, False), V.Attempt("Enter", False, True))
        self.assertEqual(rules().letters, ("ClearJam", "CooperateOpen", "Enter", "Goto", "Inspect"))
        self.assertEqual(V.encode(rules(), attempts), "aDbc*")
        self.assertEqual(V.decode(rules(), "aDbc*"), attempts)
        self.assertEqual(V.decode(rules(), ""), ())
        with self.assertRaises(ValueError):
            V.episode_return(rules(), attempts * 13)

    def test_on_the_real_executive(self) -> None:
        """Episodes of a start whose gate offers calls the backend refuses: the return summed here
        from the backend's own rewards of each skill, step by step."""
        document = start("R2:Goto:+:handle(place)")
        written = DP.written_form(document)
        tables = DP.deployment_tables(written, DP.prior_values(written))
        policy = DP.load_policy(DP.qmdp_policy(tables), DP.TEST_QMDP)
        here = N.InForce(1, "0" * 64, written, DP.prior_values(written), tables, policy,
                         P.LOAD_STAMP.version, "", "")
        refused = arrived = 0
        for e in range(40):
            ran = L.run_episode(SETUPS["wedge"], here, position=e, kind=N.kind_of(e),
                                seed=20_000_000 + e).recorded
            total = F(0)
            for i, s in enumerate(ran.steps):
                turned_away = s.failure == "rejected_before_transition"
                refused += turned_away
                total += D ** i * (STEP + (SHAKE if s.call.startswith("ClearJam")
                                           and not turned_away else 0))
            if ran.end == "goal_reached":
                arrived += 1
                total += D ** (len(ran.steps) - 1) * GOAL
            else:
                total += sum((D ** i * STEP for i in range(len(ran.steps), 50)), F(0))
            self.assertEqual(V.episode_return(rules(), V.attempts_of(rules(), ran)), total)
        self.assertGreater(min(refused, arrived), 0)


# ── 2. the measures ─────────────────────────────────────────────────────────────────────────
class TestMeasures(unittest.TestCase):
    REMOVAL = "R1:Goto/outcome:at(B,handle_left)"

    def setUp(self) -> None:
        """The restoring-split witness of S2: the start, the relaxation of its case, the split on
        top of the relaxation, and the split alone."""
        self.start = start(self.REMOVAL)
        case = P.open_lineage(self.start).ids("Goto/outcome")[0]
        relax = (P.AddParameter("learned_1", FRESH), P.SetDistribution(
            "Goto/outcome", case, Bernoulli("learned_1", "arrived", "refused")))
        split = P.SplitCase("Goto/outcome", case, dataclasses.replace(
            literal("at(B,handle_left)"), positive=False), Deterministic("arrived"))
        self.relaxed = patched(self.start, *relax)
        lineage = P.open_lineage(self.start)
        lineage = P.commit(lineage, P.apply(lineage, relax), P.PatchStamp("1", "t"))
        self.both = P.apply(lineage, (split,)).document()
        self.alone = patched(self.start, split)

    def test_the_restoring_split(self) -> None:
        """Criterion 4: on the evaluator's own path, only the split without the relaxation is the
        true document, and the one with it is progress without recovery or none."""
        look = {name: truth().look(self.start, d) for name, d in (
            ("start", self.start), ("relaxed", self.relaxed), ("both", self.both),
            ("alone", self.alone))}
        self.assertEqual([x.recovered for x in look.values()], [False, False, False, True])
        self.assertEqual((look["alone"].incorrect, look["alone"].distance, look["alone"].extra),
                         (0, 0, 0))
        self.assertIsNone(look["both"].extra)
        self.assertFalse(look["start"].progress)
        self.assertFalse(look["alone"].progress)                    # recovered is not partial

    def test_a_sequence_of_deployments(self) -> None:
        def course(*documents: Json) -> V.Course:
            return V.Course((10, 20, 40, 80, 160)[:len(documents)], tuple(
                truth().look(self.start, d) for d in documents))
        x = course(self.start, self.relaxed, self.alone, self.relaxed, self.alone)
        self.assertEqual((x.first_recovery, x.restricted_time, x.follow_up), (40, 40, 120))
        self.assertEqual((x.at_risk, x.relapses, x.recovered), (True, (80,), True))
        x = course(self.start, self.alone, self.alone)
        self.assertEqual((x.at_risk, x.relapses, x.follow_up), (True, (), 20))
        x = course(self.start, self.relaxed, self.alone)                 # at the last look alone
        self.assertEqual((x.recovered, x.at_risk, x.follow_up), (True, False, 0))
        x = course(self.start, self.start, self.relaxed)
        self.assertEqual((x.first_recovery, x.restricted_time, x.follow_up, x.at_risk, x.relapses),
                         (None, 40, None, False, ()))
        x = course(self.alone, self.start, self.alone, self.start)
        self.assertEqual(x.relapses, (20, 80))

    def test_a_parameter_that_does_not_matter(self) -> None:
        """At a site no reachable state gets to: recovered, and counted. At a site where the true
        document has one label: not recovered."""
        true = C.base_document("wedge")
        case = P.open_lineage(true).ids("ClearJam/outcome")[2]
        new = P.AddParameter("learned_1", FRESH)
        unreachable = patched(true, new, P.SplitCase(
            "ClearJam/outcome", case, literal("open(door)"),
            Bernoulli("learned_1", "freed", "unchanged")))
        x = truth().look(self.start, unreachable)
        self.assertEqual((x.recovered, x.extra, x.incorrect), (True, 1, 0))
        first = P.open_lineage(true).ids("Goto/outcome")[0]
        reachable = patched(true, new, P.SetDistribution(
            "Goto/outcome", first, Bernoulli("learned_1", "arrived", "refused")))
        x = truth().look(self.start, reachable)
        self.assertEqual((x.recovered, x.extra), (False, None))

    def test_an_incorrect_dependency(self) -> None:
        """A rule the world does not have, on a reachable state."""
        true = C.base_document("wedge")
        case = P.open_lineage(true).ids("Goto/outcome")[-1]
        wrong = patched(true, P.AddParameter("learned_1", FRESH), P.SplitCase(
            "Goto/outcome", case, literal("jammed(door)"),
            Bernoulli("learned_1", "arrived", "refused")))
        x = truth().look(true, wrong)
        self.assertGreater(x.incorrect, 0)
        self.assertEqual((x.introduced, x.recovered, x.progress), (x.incorrect, False, False))
        self.assertEqual({e[2] for e in truth().edges_of(wrong) - truth().edges}, {"jammed(door)"})
        course = V.Course((10, 20, 40), tuple(truth().look(true, d) for d in (true, wrong, true)))
        self.assertTrue(course.ever_incorrect and course.ever_introduced)
        self.assertEqual(course.relapses, (20,))

    def test_a_start_can_have_an_incorrect_edge_of_its_own(self) -> None:
        """The view reads the meaning: this removal gives the start an edge the true document does
        not have. It is inherited, and not one that a learner introduced (item 8 as amended on
        2026-12-25)."""
        document = start("R1:Goto/outcome:agent=A")
        x = truth().look(document, document)
        self.assertEqual((x.incorrect, x.introduced, x.inherited), (1, 0, 1))
        counts = {r.id: truth().look(r.document, r.document) for r in
                  removals(C.base_document("wedge"))[0]}
        self.assertEqual(sum(x.incorrect > 0 for x in counts.values()), 9)
        self.assertEqual({x.introduced for x in counts.values()}, {0})
        self.assertTrue(all(x.inherited == x.incorrect for x in counts.values()))
        self.assertEqual({x.progress for x in counts.values()}, {False})

    def test_inherited_and_introduced_edges_over_the_looks(self) -> None:
        """A start with an incorrect edge of its own. Kept to the end it is inherited, and no event
        of item 8; repaired, the look says when; with a wrong rule at one look and not after it,
        the unit is an event."""
        name = "R1:Goto/outcome:agent=A"
        mine, true = start(name), C.base_document("wedge")
        case = P.open_lineage(mine).ids("Goto/outcome")[-1]
        wrong = patched(mine, P.AddParameter("learned_1", FRESH), P.SplitCase(
            "Goto/outcome", case, literal("jammed(door)"),
            Bernoulli("learned_1", "arrived", "refused")))

        def course(*documents: Json) -> V.Course:
            return V.Course((10, 20, 40)[:len(documents)], tuple(
                truth().look(mine, d) for d in documents))
        kept, repaired, back = (course(mine, mine, mine), course(mine, true, true),
                                course(mine, wrong, mine))
        for x, expected in ((kept, (True, False, None)), (repaired, (True, False, 20)),
                            (back, (True, True, None))):
            self.assertEqual((x.ever_incorrect, x.ever_introduced, x.cleared), expected)
        again = course(true, mine, true)                # an edge of the start that comes back
        self.assertEqual((again.ever_introduced, again.cleared), (False, 10))
        x = back.looks[1]
        self.assertEqual((x.introduced > 0, x.inherited, x.incorrect),
                         (True, 1, x.introduced + 1))

    def test_a_correct_partial_repair_can_uncover_an_incorrect_edge(self) -> None:
        """The stated limit of item 8: in this double the edge that the first removal gives is not
        seen while the second removal hides it. Undoing the second alone is a correct repair, and
        the edge then counts as introduced, for every arm alike."""
        first, second = "R1:Goto/outcome:at(A,handle_right)", "R3:Goto:arrived:+:at(agent,place)"
        one = next(r for r in removals(C.base_document("wedge"))[0] if r.id == first).document
        both = next(r for r in removals(one)[0] if r.id == second).document
        self.assertEqual(truth().look(both, both).inherited, 0)
        self.assertGreater(truth().look(both, one).introduced, 0)

    def test_partial_progress(self) -> None:
        """Two removals, one of them restored."""
        both = json.loads(json.dumps(self.start))
        other = start("R1:Goto/observation/status:at(agent,place)")
        goto = next(s for s in both["domain"]["skills"] if s["name"] == "Goto")
        goto["observation_cases"] = next(s for s in other["domain"]["skills"]
                                         if s["name"] == "Goto")["observation_cases"]
        for restored in (self.start, other):
            x = truth().look(both, restored)
            self.assertTrue(x.progress)
            self.assertLess(x.distance, truth().look(both, both).distance)
        self.assertFalse(truth().look(self.start, both).progress)

    def test_the_exact_interval(self) -> None:
        """Against the published table of the exact limits of 3 of 10, and the closed form at 0."""
        low, high = V.exact_interval(3, 10)
        self.assertAlmostEqual(low, 0.0667, 4)
        self.assertAlmostEqual(high, 0.6525, 4)
        low, high = V.exact_interval(0, 12)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 12), 9)
        self.assertEqual(V.exact_interval(12, 12)[1], 1.0)


# ── 3. held-out prediction ──────────────────────────────────────────────────────────────────
def pressed(up: bool, symbol: str = "lo", pre: frozenset = FIRM) -> E.Record:
    post = pre | {("lit", ("i",))} if up else pre
    return ("step", pre, "Press(i)", post, (symbol,))


class TestPrediction(unittest.TestCase):
    ONE = toy([([], two("p", "up", "down"))], [([], one("lo"))])

    def counts(self, **more: int) -> "collections.Counter[E.Record]":
        return collections.Counter({pressed(name == "up"): n for name, n in more.items()})

    def test_by_hand(self) -> None:
        """Beta(1,1) after two successes and a failure: 3/5, then 3/5 · 4/6, then the order does
        not matter."""
        x = V.Prediction(self.ONE, self.counts(up=2, down=1))
        self.assertEqual(x.score(self.counts(up=1)), F(3, 5))
        self.assertEqual(x.score(self.counts(up=2)), F(3, 5) * F(4, 6))
        self.assertEqual(x.score(self.counts(up=1, down=1)), F(3, 5) * F(2, 6))
        prior = toy([([], two("p", "up", "down"))], [([], one("lo"))],
                    {"p": ("5/2", "1/2"), "q": ("1", "1")})
        self.assertEqual(V.Prediction(prior, {}).score(self.counts(up=1, down=1)),
                         F(5, 6) * F(1, 8))

    def test_an_impossible_record_gives_zero(self) -> None:
        certain = toy([([], one("up"))], [([], one("lo"))])
        x, y = V.Prediction(certain, self.counts(up=5)), V.Prediction(self.ONE, self.counts(up=5))
        held = self.counts(up=3, down=1)
        self.assertEqual(x.score(held), 0)
        self.assertEqual(V.HeldOut.of(x, y, held), V.HeldOut(-1, (1, 0), (
            0.0, V.HeldOut.of(y, y, self.counts(up=3)).log_mean[0])))
        self.assertEqual(V.HeldOut.of(x, x, held).better, 0)                 # two zeros: a tie
        self.assertEqual(V.HeldOut.of(x, y, self.counts(up=3)).better, 1)

    def test_a_learned_record_it_cannot_explain_is_not_counted(self) -> None:
        split = toy([([atom("soft", "x")], one("up")), ([], two("p", "up", "down"))],
                    [([], one("lo"))])
        soft = frozenset({("soft", ("i",))})
        learned = self.counts(up=1) + collections.Counter({pressed(False, pre=soft): 7})
        self.assertEqual(V.Prediction(split, learned).score(self.counts(up=1)), F(2, 3))

    def test_no_price_of_structure(self) -> None:
        """A document with more parameters and the same predictions scores the same, exactly."""
        both = [atom("lit", "x"), atom("soft", "x")]
        wider = toy([(both, two("r", "up", "down")), ([], two("p", "up", "down"))],
                    [([], one("lo"))], {**beta("p", "q", "r")})
        learned, held = self.counts(up=4, down=2), self.counts(up=9, down=3)
        x, y = V.Prediction(self.ONE, learned), V.Prediction(wider, learned)
        self.assertEqual(x.score(held), y.score(held))
        self.assertEqual(V.HeldOut.of(x, y, held).better, 0)

    def test_the_comparison_is_exact(self) -> None:
        """Two scores that agree in every digit of a double, and two below its range."""
        many = 10 ** 20
        x = V.Prediction(self.ONE, {pressed(True): many + 1})
        y = V.Prediction(self.ONE, {pressed(True): many})
        self.assertEqual(float(x.score(self.counts(up=1))), float(y.score(self.counts(up=1))))
        self.assertEqual(V.HeldOut.of(x, y, self.counts(up=1)).better, 1)
        self.assertEqual(V.HeldOut.of(y, x, self.counts(up=1)).better, -1)
        held = self.counts(up=900, down=900)
        x, y = V.Prediction(self.ONE, self.counts(up=1, down=1)), V.Prediction(self.ONE, {})
        self.assertEqual((float(x.score(held)), float(y.score(held))), (0.0, 0.0))
        self.assertEqual(V.HeldOut.of(x, y, held).better, 1)

    def test_the_initial_records(self) -> None:
        soft = frozenset({("soft", ("i",))})
        x = V.Prediction(self.ONE, {("initial", soft): 3})
        self.assertEqual(x.score({("initial", FIRM): 1, ("initial", soft): 1}), F(4, 5) * F(1, 6))


# ── 4. the items ────────────────────────────────────────────────────────────────────────────
def protocol(**more: Any) -> Json:
    def entry(stratum: str, gated: bool, relevant: bool = False, null: bool = False) -> Json:
        return {"stratum": stratum, "gated": gated, "relevant": relevant, "null": null}
    return {"set": "synthetic", "starts": {
        "e2": entry("E", True), "e1": entry("E", True, True), "b1": entry("B", True, True),
        "o1": entry("O", True), "r1": entry("E", False, True),
        "n1": entry("null", False, null=True)}, "units": [], "open_loop": 0,
        "looks": list(N.SCHEDULED), "uncalibrated": {}, **more}


def row(unit: int, arm: str, value: Any = 0, complete: bool = True, **more: Any) -> Json:
    return {"unit": unit, "arm": arm, "complete": complete, "horizon_return": str(value),
            "recovered": False, "ever_incorrect": False, "ever_introduced": False,
            "restricted_time": 640, "changed": False, "fault_affected": False, "failed_looks": 0,
            "failed_decisions": [], "published_looks": 7, **more}


class TestItems(unittest.TestCase):

    def test_the_population_of_each_item(self) -> None:
        """Strata, planning relevance, the starts that are not gated and the null starts."""
        arms = ["P", "S0", "S1", "START", "S1h", "H1"]
        starts = ["o1", "b1", "e1", "e2", "r1", "n1"]
        p = protocol(units=[{"unit": 10 * k + i, "start": s, "stream": i, "arms": arms}
                            for k, s in enumerate(starts) for i in range(2)])
        rows = [row(u["unit"], arm) for u in p["units"] for arm in arms]
        held = [{"unit": u["unit"], "better": 0} for u in p["units"]]
        everything = ["b1", "e1", "e2", "o1"]
        for item, expected in (("4", ["e1"]), ("5", ["b1", "e1", "e2"]), ("6", everything),
                               ("7", ["e1", "e2"]), ("8", everything), ("9", everything),
                               ("11a", everything), ("11b", ["e1", "e2"]), ("12", ["b1"])):
            found, values, incomplete, affected, count = V.differences(p, rows, held, item)
            self.assertEqual((found, [len(v) for v in values], incomplete, affected, count),
                             (expected, [2] * len(expected), 0, 0, 2 * len(expected)), item)
        found, values, *counts = V.differences(p, rows, [], "9")       # a set without held-out data
        self.assertEqual((found, values, counts), (everything, [[]] * 4, [0, 0, 8]))

    def test_the_fault_affected_units_of_an_item(self) -> None:
        """A unit counts once when either arm of the item was affected, also when it is
        incomplete, and not for an arm the item does not read."""
        p = protocol(units=[{"unit": u, "start": "e1", "stream": u, "arms": ["H1", "S1h", "S1"]}
                            for u in range(5)])
        hit = {(0, "H1"), (0, "S1h"), (1, "S1h"), (2, "S1"), (3, "H1")}
        rows = [row(u, arm, fault_affected=(u, arm) in hit, complete=(u, arm) != (3, "H1"))
                for u in range(5) for arm in ("H1", "S1h", "S1")]
        self.assertEqual(V.differences(p, rows, [], "11a")[2:], (1, 3, 5))
        self.assertEqual(V.null_item(protocol(units=[
            {"unit": u, "start": "n1", "stream": u, "arms": ["S1"]} for u in range(5)]),
            rows, "1")["fault_affected"], 1)

    def test_the_direction_and_the_order_of_a_difference(self) -> None:
        p = protocol(units=[{"unit": u, "start": s, "stream": 0, "arms": ["S1", "S0", "P"]}
                            for u, s in ((3, "e1"), (1, "e2"), (2, "e1"))])
        rows = [row(3, "S1", F(1, 2), recovered=True), row(3, "S0", F(1, 3)), row(1, "S1", 4),
                row(1, "S0", 1), row(2, "S1", 0, ever_introduced=True, ever_incorrect=True),
                row(2, "S0", 5, ever_incorrect=True)]
        self.assertEqual(V.differences(p, rows, [], "5")[:2], (
            ["e1", "e2"], [[F(-5), F(1, 6)], [F(3)]]))
        self.assertEqual(V.differences(p, rows, [], "7")[1], [[F(0), F(1)], [F(0)]])
        # item 8 reads the introduced edges: the S0 of unit 2 has only one of its start
        self.assertEqual(V.differences(p, rows, [], "8")[1], [[F(1), F(0)], [F(0)]])

    def test_an_incomplete_unit_leaves_both_arms(self) -> None:
        """It is counted, its start keeps its place, and a start left with one pair makes the item
        not evaluable; no start is dropped or reweighted."""
        p = protocol(units=[{"unit": u, "start": s, "stream": u, "arms": ["H1", "S1h"]}
                            for u, s in ((0, "e1"), (1, "e1"), (2, "e2"), (3, "e2"))])
        rows = [row(u, arm, u, complete=(u, arm) != (3, "H1")) for u in range(4)
                for arm in ("H1", "S1h")]
        starts, values, incomplete, _, _ = V.differences(p, rows, [], "11a")
        self.assertEqual((starts, [len(v) for v in values], incomplete), (["e1", "e2"], [2, 1], 1))
        outcome = T.analyse(T.sample_of(values), T.ENDPOINTS["11a"], T.generator("test"), 99)
        self.assertEqual(outcome.not_evaluable, T.TOO_FEW_PAIRS)
        rows = [r for r in rows if r["unit"] != 2]                     # not run at all: missing
        self.assertEqual(V.differences(p, rows, [], "11a")[2], 2)

    def test_the_null_items(self) -> None:
        """4 of 200 pass and 5 do not; a unit that departed and is incomplete is one event; a
        smaller set does not give a verdict."""
        def item(departed: Sequence[int], lost: Sequence[int], units: int = 200,
                 which: str = "2") -> Json:
            arm = "H1" if which == "2" else "S1"
            p = protocol(units=[{"unit": u, "start": "n1", "stream": u, "arms": [arm]}
                                for u in range(units)])
            return V.null_item(p, [row(u, arm, changed=u in departed, complete=u not in lost)
                                   for u in range(units)], which)
        self.assertEqual(item([1, 2], [3, 4])["verdict"], V.MET)
        self.assertEqual(item([1, 2, 3], [4, 5])["verdict"], V.MISSED)
        x = item([1, 2, 3], [3, 4])
        self.assertEqual((x["events"], x["both"], x["departures"], x["departures_at_most"],
                          x["verdict"]), (4, 1, 3, 4, V.MET))
        self.assertEqual(item([], [], 199)["verdict"], V.NOT_EVALUABLE)
        self.assertEqual(item(range(5), [], which="1")["verdict"], V.MISSED)

    def test_the_open_loop_item(self) -> None:
        def item(events: int, refused: int = 0, units: int = 1_000) -> Json:
            return V.open_loop_item({"open_loop": 1_000, "looks": [640]}, [
                {"model": f"G{u // 10}", "refused": "a rule" if u < refused else None,
                 "arm": arm, "episodes": 0 if u < refused else 640,
                 "changes": ["F1"] if units - u <= events or arm != "S1" else []}
                for u in range(units) for arm in ("S1", "S0")])         # S0 is not read
        self.assertEqual([item(k)["verdict"] for k in (38, 39)], [V.MET, V.MISSED])
        x = item(37, refused=20)
        self.assertEqual((x["units"], x["refused"], x["limit"]), (980, 20, 37))
        self.assertEqual((x["verdict"], x["excluded models"]),
                         (V.MET, {"G0": "a rule", "G1": "a rule"}))
        self.assertEqual(item(0)["excluded models"], {})
        self.assertEqual(item(0, units=999)["verdict"], V.NOT_EVALUABLE)

    def test_a_unit_without_its_evidence_gives_no_result(self) -> None:
        """Item 3 is met by the absence of events, which an empty unit has too (A.8, 8)."""
        def rows(**first: Any) -> List[Json]:
            return [{"model": f"G{u // 10}", "arm": "S1", "refused": None, "episodes": 640,
                     "changes": [], **(first if u == 0 else {})} for u in range(1_000)]
        p = {"open_loop": 1_000, "looks": [10, 640], "open_loop_arms": ["S1"], "set": "x"}
        self.assertEqual(V.open_loop_item(p, rows())["verdict"], V.MET)
        for judged in (V.open_loop_item, V.open_loop_table):
            for episodes in (0, 1, 639, 641):
                with self.assertRaisesRegex(ValueError, "without its registered evidence"):
                    judged(p, rows(episodes=episodes))
            for first in ({"refused": "a rule", "episodes": 0}, {"refused": "a rule"}):
                with self.assertRaisesRegex(ValueError, "on some of its streams alone"):
                    judged(p, rows(**first))

    def test_the_open_loop_table(self) -> None:
        """Per arm the units, the refused ones, the events, and an interval that resamples the
        models: when all events are one model's it is much wider than one over units."""
        def rows(arm: str, events: Any, refused: int = 0) -> List[Json]:
            return [{"arm": arm, "model": f"G{m}", "refused": "a rule" if m < refused else None,
                     "episodes": 0 if m < refused else 640,
                     "changes": ["F1"] if events(m, k) else []}
                    for m in range(20) for k in range(10)]
        p = protocol(open_loop=200, open_loop_arms=["S1", "S0", "S0-100"], looks=[640])
        table = {r["arm"]: r for r in V.open_loop_table(p, [
            *rows("S1", lambda m, k: m == 7), *rows("S0", lambda m, k: k == 0),
            *rows("S0-100", lambda m, k: False, refused=20)])}
        one, spread, none = table["S1"], table["S0"], table["S0-100"]
        self.assertEqual((one["units"], one["events"], one["events by model"]),
                         (200, 10, {"G7": 10}))
        self.assertEqual((spread["events"], len(spread["events by model"])), (20, 20))
        self.assertEqual((none["units"], none["refused"], none["interval over models"]),
                         (0, 200, None))
        low, high = map(F, one["interval over models"])
        self.assertEqual((low, high >= F(3, 20)), (0, True))         # 0 to 3 or 4 draws of G7
        self.assertEqual(spread["interval over models"], ["1/10", "1/10"])   # every model the same
        partly = V.open_loop_table({**p, "open_loop_arms": ["S1"]},
                                   rows("S1", lambda m, k: m < 5 and k == 1, refused=4))[0]
        self.assertEqual((partly["units"], partly["refused"], partly["events"]), (160, 40, 1))

    def test_the_incomplete_units_and_what_they_share(self) -> None:
        """Incomplete is a word on a unit and an arm. One outage can hit several arms of a unit,
        and those units are listed; the unit of an arm that has its answers stays complete, and
        item 2 counts H1 alone."""
        p = protocol(units=[{"unit": u, "start": "n1", "stream": u, "arms": ["H1", "L", "H0"]}
                            for u in range(5)])
        lost = {(1, "L"), (1, "H0"), (2, "H1"), (2, "L"), (4, "L")}
        rows = [row(u, a, complete=(u, a) not in lost) for u in range(5) for a in ("H1", "L", "H0")]
        self.assertEqual(V.outages(p, rows), {
            "by arm": {"H0": 1, "H1": 1, "L": 3}, "units with more than one": [1, 2]})
        x = V.null_item(p, rows, "2")
        self.assertEqual((x["incomplete"], x["events"], x["events by start"]), (1, 1, {"n1": 1}))

    def test_what_the_missing_pairs_could_change(self) -> None:
        """By hand: three starts, of 4, 2 and 2 units; H1 lost an answer on one unit of the first and
        on both of the third. A start has a third of the weight, however many pairs it lost."""
        starts = ["e1"] * 4 + ["e2"] * 2 + ["b1"] * 2
        p = protocol(units=[{"unit": u, "start": s, "stream": u, "arms": ["H1", "S1h"]}
                            for u, s in enumerate(starts)])
        h1, s1h, lost = [4, 3, 2, 9, 1, 1, 0, 6], [1, 1, 1, 2, 1, 1, 2, 2], {3, 6, 7}
        rows = [r for u in range(8) for r in (
            row(u, "H1", h1[u], complete=u not in lost, restricted_time=[640, 40][u == 0]),
            row(u, "S1h", s1h[u], restricted_time=[640, 80][u == 5]))]
        requests = [{"unit": 3, "arm": "H1", "end": 40, "round": 0, "kind": "request", "answer": None},
                    {"unit": 3, "arm": "L", "end": 20, "round": 0, "kind": "request", "answer": None},
                    {"unit": 6, "arm": "H1", "end": 10, "round": 0, "kind": "request", "answer": "x"},
                    {"unit": 6, "arm": "H1", "end": 10, "round": 0, "kind": "revise", "answer": None}]
        got = V.missing_pairs(p, rows, requests, "11a", (F(-5), F(2)))
        # sums over 4, 2 and 2: complete 6/4 + 0 + 0; as they ran 7/4 and (-2 + 4)/2; missing 1/4 + 1
        self.assertEqual(got, {
            "complete and registered pairs by start": {"b1": [0, 2], "e1": [3, 4], "e2": [2, 2]},
            "incomplete units": [
                {"unit": 3, "start": "e1", "without an answer": [[40, 0, "request"]],
                 "as it ran": "7", "S1h": "2"},
                {"unit": 6, "start": "b1", "without an answer": [[10, 0, "revise"]],
                 "as it ran": "-2", "S1h": "2"},
                {"unit": 7, "start": "b1", "without an answer": [], "as it ran": "4", "S1h": "2"}],
            "estimate": {"of the complete pairs": None,
                         "with the others as they ran": str(F(6 + 7, 12) + F(2, 6)),
                         "least": str(F(1, 2) - F(5, 12) * 7),
                         "greatest": str(F(1, 2) + F(5, 12) * 7)},
            "difference of every missing pair at an estimate of 0": str(-F(1, 2) / F(5, 12)),
            "S1h on the complete units": "1", "S1h on the incomplete units": "2",
            "S1h, incomplete less complete within a start": "1"})
        assert got is not None
        zero = F(got["difference of every missing pair at an estimate of 0"])
        self.assertEqual(F(1, 2) + F(5, 12) * zero, 0)

        times = V.missing_pairs(p, rows, requests, "11b", (F(-5), F(2)))       # of E alone
        assert times is not None
        self.assertEqual(times["complete and registered pairs by start"], {"e1": [3, 4], "e2": [2, 2]})
        self.assertEqual(times["estimate"], {
            "of the complete pairs": str((F(-600, 3) + F(560, 2)) / 2),
            "with the others as they ran": str((F(-600, 4) + F(560, 2)) / 2),
            "least": str((F(-600, 4) + F(560, 2)) / 2 - F(630, 8)),
            "greatest": str((F(-600, 4) + F(560, 2)) / 2 + F(630, 8))})

        whole = V.missing_pairs(p, [{**r, "complete": True} for r in rows], [], "11a", (F(-5), F(2)))
        assert whole is not None
        self.assertEqual(set(whole["estimate"].values()), {str(F(6 + 7, 12) + F(2, 6))})
        self.assertEqual((whole["incomplete units"], whole["S1h on the incomplete units"], whole[
            "difference of every missing pair at an estimate of 0"], whole[
                "S1h, incomplete less complete within a start"]), ([], None, None, None))
        self.assertIsNone(V.missing_pairs(protocol(units=[
            {"unit": 0, "start": "e1", "stream": 0, "arms": ["S1", "P"]}]), [], [], "11a",
            (F(-5), F(2))))

    def test_failed_looks_are_counted_beside_the_verdict(self) -> None:
        """A unit whose looks all failed has no departure: item 1 is met, and the count of such
        units stands beside it."""
        p = protocol(units=[{"unit": u, "start": "n1", "stream": u, "arms": ["S1"]}
                            for u in range(200)])
        x = V.null_item(p, [row(u, "S1", failed_looks=7, failed_decisions=[[20, "solve", 2]] * (
            u in (5, 8)), published_looks=0) for u in range(200)], "1")
        self.assertEqual((x["verdict"], x["units with a failed look"], x["events"]),
                         (V.MET, 200, 0))
        self.assertEqual(
            x["implementation adequacy"]["looks that failed after a structural decision"],
            [{"unit": u, "end": 20, "stage": "solve", "structural changes": 2} for u in (5, 8)])
        self.assertEqual((x["qualified"], x["implementation adequacy"]["verdict"]),
                         (True, V.MISSED))

    def test_an_unqualified_pass_needs_a_deployment_on_every_unit(self) -> None:
        """A.8, 7. Every one of the 200 units needs one scheduled look that deployed. A unit without
        one keeps its place, is listed, and is no event; the verdict of the item stays."""
        for item, arm in (("1", "S1"), ("2", "H1")):
            p = protocol(units=[{"unit": u, "start": "n1", "stream": u, "arms": [arm]}
                                for u in range(200)])

            def judged(published: Dict[int, int], changed: Sequence[int] = ()) -> Json:
                x = V.null_item(p, [row(u, arm, published_looks=published.get(u, 7), changed=u in
                                        changed) for u in range(200)], item)
                self.assertEqual((x["units"], x["events"]), (200, len(changed)))
                return x
            for published, idle, looks in (({}, [], 0), ({3: 1}, [], 6), ({3: 0}, [3], 7),
                                           ({3: 0, 150: 0, 7: 6}, [3, 150], 15)):
                x = judged(published)
                self.assertEqual(x["implementation adequacy"], {
                    "scheduled looks that deployed": 1_400 - looks,
                    "scheduled looks that failed": looks,
                    "units without a scheduled deployment": idle,
                    "looks that failed after a structural decision": [],
                    "verdict": V.MISSED if idle else V.MET})
                self.assertEqual((x["verdict"], x["qualified"]), (V.MET, bool(idle)))
            # a missed item is missed, and nothing about it is qualified
            x = judged({3: 0}, range(5))
            self.assertEqual((x["verdict"], x["qualified"]), (V.MISSED, False))
            # another number of units has neither verdict
            x = V.null_item({**p, "units": p["units"][1:]}, [row(u, arm) for u in range(1, 200)],
                            item)
            self.assertEqual((x["verdict"], x["implementation adequacy"]["verdict"],
                              x["qualified"]), (V.NOT_EVALUABLE, V.NOT_EVALUABLE, False))

    def test_a_decision_that_was_not_deployed_qualifies_a_pass(self) -> None:
        """A.10, 1: the cases that the ADR asks for. The events, the limit and the verdict are what
        they are without the failed look, wherever it is; a pass with one is qualified, through the
        gate; a miss is a miss."""
        scheduled, event = [40, "solve", 1], [30, "check", 1]
        cases: List[Tuple[Any, ...]] = [
            # departures, incomplete units, the failed looks of units, verdict, qualified
            (0, (), {}, V.MET, False), (4, (), {}, V.MET, False), (5, (), {}, V.MISSED, False),
            (0, (), {9: [scheduled]}, V.MET, True), (4, (), {9: [scheduled]}, V.MET, True),
            (4, (), {2: [scheduled]}, V.MET, True),     # in a unit that departed anyway
            (5, (), {9: [scheduled]}, V.MISSED, False), (1, (), {9: [event]}, V.MET, True),
            (1, (), {9: [scheduled, event], 3: [event]}, V.MET, True)]
        live = [(3, (2,), {}, V.MET, False), (3, (2, 3), {}, V.MET, False),
                (3, (2, 3, 4), {}, V.MISSED, False), (3, (2, 3), {9: [event]}, V.MET, True),
                (3, (2, 3), {2: [event]}, V.MET, True), (4, (7,), {7: [event]}, V.MISSED, False)]
        for item, arm, mine in (("1", "S1", cases), ("2", "H1", cases + live)):
            p = protocol(units=[{"unit": u, "start": "n1", "stream": u, "arms": [arm]}
                                for u in range(200)])
            for departed, lost, failed, verdict, qualified in mine:
                # a failed look is one of the seven that did not deploy, and the others did
                x = V.null_item(p, [row(u, arm, changed=u < departed, complete=u not in lost,
                                        failed_looks=len(failed.get(u, ())),
                                        failed_decisions=failed.get(u, []),
                                        published_looks=7 - sum(k == scheduled for k in failed.get(
                                            u, ()))) for u in range(200)], item)
                with self.subTest(item=item, departed=departed, lost=lost, failed=failed):
                    self.assertEqual((x["events"], x["limit"], x["verdict"], x["qualified"]), (
                        len(set(range(departed)) | set(lost)), 4, verdict, qualified))
                    adequacy = x["implementation adequacy"]
                    self.assertEqual(adequacy["verdict"], V.MISSED if failed else V.MET)
                    self.assertEqual(
                        adequacy["looks that failed after a structural decision"],
                        [{"unit": u, "end": e, "stage": s, "structural changes": n}
                         for u in sorted(failed) for e, s, n in failed[u]])
                    self.assertEqual(adequacy["units without a scheduled deployment"], [])
                    gate = V.gates({**{i: {"verdict": V.MET, "qualified": False}
                                       for i in ("1", "2", "3", "4", "6")}, item: x})
                    self.assertEqual(gate["G-CN"], {
                        "verdict": verdict, "qualified": qualified, "review_required": [],
                        "unconditional": verdict == V.MET and not qualified})
                    self.assertEqual(gate["G-CP"], {"verdict": V.MET, "qualified": False,
                                                    "review_required": [], "unconditional": True})

    def test_what_is_a_structural_decision(self) -> None:
        """A.10, 2: an adoption, a withdrawal, and a status after which the document is another one.
        Two that cancel are two; a refit and a status alone are none."""
        change, away, status = ({"kind": k} for k in (H.CHANGE, H.WITHDRAW, H.STATUS))
        for events, documents, count in (
                ([], [], 0), ([status], ["a"], 0), ([status], ["b"], 1), ([change], ["b"], 1),
                ([away], ["b"], 1), ([change, status], ["b", "b"], 1),
                ([change, status], ["b", "a"], 2),              # taken back in the same look
                ([status, status, change], ["b", "b", "a"], 2), ([status, status], ["b", "a"], 2)):
            self.assertEqual(V.structural({"head": "a", "events": events, "documents": documents}),
                             count, (events, documents))

    def test_why_item_3_is_not_met(self) -> None:
        """A.10, 12: more events than the limit is a result on the rule; so few units that no count
        could be allowed is none. The cutoff and the verdict are what they were."""
        def judged(kept: int, events: int, size: int = 1_000) -> Json:
            units = [{"arm": "S1", "model": f"G{u}", "episodes": 640,
                      "refused": None if u < kept else "(G2)", "changes": [1] * (u < events)}
                     for u in range(size)]
            return V.open_loop_item(protocol(looks=[640], open_loop=size), units)
        for given, limit, verdict, reason in (
                ((1_000, 38), 38, V.MET, None), ((1_000, 39), 38, V.MISSED, V.TOO_MANY_EVENTS),
                ((59, 0), 0, V.MET, None), ((59, 1), 0, V.MISSED, V.TOO_MANY_EVENTS),
                ((58, 0), -1, V.MISSED, V.TOO_FEW_UNITS), ((58, 3), -1, V.MISSED, V.TOO_FEW_UNITS),
                ((0, 0), 38, V.NOT_EVALUABLE, V.NOT_THE_SIZE),
                ((999, 0, 999), None, V.NOT_EVALUABLE, V.NOT_THE_SIZE)):
            x = judged(*given)
            self.assertEqual((x["verdict"], x["reason"]), (verdict, reason), given)
            self.assertIn(limit, (None, x["limit"]))

    def test_the_two_gates(self) -> None:
        met = {i: {"verdict": V.MET, "qualified": False} for i in ("1", "2", "3", "4", "6")}

        def said(**changed: Any) -> List[Any]:
            got = V.gates({**met, **{i[1:]: {**met[i[1:]], **x} for i, x in changed.items()}})
            return [(got[g]["verdict"], got[g]["qualified"]) for g in ("G-CN", "G-CP")]
        good, out, no = (V.MET, False), {"verdict": V.NOT_EVALUABLE}, {"verdict": V.MISSED}
        self.assertEqual(said(), [good, good])
        self.assertEqual(said(_2={"qualified": True}), [(V.MET, True), good])
        for item, at in (("_1", 0), ("_3", 0), ("_4", 1), ("_6", 1)):
            for how in (out, no):
                due = [good, good]
                due[at] = (how["verdict"], False)
                self.assertEqual(said(**{item: how}), due)
        self.assertEqual(said(_4=out, _6=no)[1], (V.MISSED, False))
        self.assertEqual(said(_1={"qualified": True}, _3=no)[0], (V.MISSED, False))

    def test_the_review_stands_beside_the_verdict(self) -> None:
        """A.11, 9. The criterion, the qualification and the review are three statements: none of
        them changes another, and a gate is unconditional with the first alone."""
        for verdict, qualified, review in itertools.product(
                (V.MET, V.MISSED, V.NOT_EVALUABLE), (False, True), (False, True)):
            items = {i: {"verdict": V.MET, "qualified": False, **V.faulted(200, 2)} for i in "12"}
            items.update({"3": {"verdict": V.MET}, "4": {"verdict": V.MET, **V.faulted(660, 6)},
                          "6": {"verdict": V.MET, **V.faulted(660, 6)},
                          "11a": {"verdict": V.MISSED, **V.faulted(100, 2)},
                          "9": {"verdict": V.MET, **V.faulted(50, 1)}})
            items["2"] = {"verdict": verdict, "qualified": qualified,
                          **V.faulted(200, 3 if review else 2)}
            with self.subTest(verdict, qualified=qualified, review=review):
                got = V.gates(items)
                self.assertEqual(got["G-CN"], {
                    "verdict": verdict, "qualified": verdict == V.MET and qualified,
                    "review_required": ["2"] * review,
                    "unconditional": verdict == V.MET and not qualified and not review})
                self.assertTrue(got["G-CP"]["unconditional"])
                self.assertEqual(V.review_required(items), [
                    *[{"item": "2", "fault_affected": 3, "units": 200}] * review,
                    {"item": "9", "fault_affected": 1, "units": 50},
                    {"item": "11a", "fault_affected": 2, "units": 100}])

    def test_an_endpoint_without_its_calibration(self) -> None:
        """A.8, 5. It keeps its numbers, says why, and is not judged: a member of the family with
        p = 1 in its place, item 6 and with it G-CP by itself."""
        arms = ["P", "S0", "S1", "START", "S1h", "H1"]
        p = protocol(units=[{"unit": u, "start": ("e1", "e2")[u % 2], "stream": u, "arms": arms}
                            for u in range(40)],
                     selection={"starts": 1, "units": 20, "confirmatory": True}, open_loop_arms=[],
                     true="the true one", budget=50)
        rows = [row(u, arm, F(1 + (7 * u + 3 * k) % 5, 100) + (arm in ("S1", "H1")), recovered=arm
                    == "S1" and u % 5 > 0, start=("e1", "e2")[u % 2]) for u in range(40) for k, arm in enumerate(arms)]
        run = mock.Mock(protocol=p, open_loop=[], deployments=[], unit_arms=[], held_tallies={},
                        requests=[], texts={"the true one": C.base_document("wedge")})

        def items(**reasons: str) -> Json:
            run.protocol = {**p, "uncalibrated": {i[1:]: x for i, x in reasons.items()}}
            with mock.patch.object(V, "recovery_table", lambda *given: None):
                return V.evaluate(run, rows, [], lambda item, sample, chosen, incomplete, data:
                                  T.analyse(sample, T.ENDPOINTS[item], T.generator("test", item),
                                            399, incomplete=incomplete))
        whole = items()["items"]
        self.assertEqual({i: whole[i]["verdict"] for i in ("5", "6", "7", "11a")},
                         dict.fromkeys(("5", "6", "7", "11a"), V.MET))
        self.assertEqual({whole[i]["not_calibrated"] for i in V.PAIRED}, {None})
        for item in ("5", "7", "11a"):
            got = items(**{f"_{item}": "the reason"})["items"]
            self.assertEqual((got[item]["verdict"], got[item]["entered_p"], got[item]["threshold"],
                              got[item]["not_calibrated"]),
                             (V.NOT_EVALUABLE, "1", got[item]["threshold"], "the reason"))
            for key in ("estimate", "p", "t", "intervals", "tails", "not_evaluable"):
                self.assertEqual(got[item][key], whole[item][key])
            self.assertEqual(sorted(got[i]["threshold"] for i in T.FAMILY),
                             sorted(whole[i]["threshold"] for i in T.FAMILY))
        got = items(_6="the reason")
        self.assertEqual((got["items"]["6"]["verdict"], got["gates"]["G-CP"]["verdict"]),
                         (V.NOT_EVALUABLE, V.NOT_EVALUABLE))
        self.assertEqual(got["items"]["6"]["p"], whole["6"]["p"])


class TestRawFiles(unittest.TestCase):

    def test_a_record_and_a_file_are_read_back(self) -> None:
        for record in (pressed(True, "hi"), ("initial", FIRM)):
            self.assertEqual(V.record_from_json(json.loads(json.dumps(V.record_json(record)))),
                             record)
        with tempfile.TemporaryDirectory() as folder:
            for packed in (False, True):
                writer = V.RawWriter({"set": "x", "format": V.RAW_FORMAT},
                                     [C.base_document("wedge")])
                tally = {"episodes": 3, "most": 9, "stops": [], "lines": "n1.1.9 n1.1.0 n1.1.0"}
                writer.held_out(3, {pressed(True): 2, pressed(False): 1}, tally, "the sum")
                whole = {"refused": None, "start": C.base_document("wedge"), "seed": 5,
                         "values": "v", "episodes": 640, "heads": [[10, "a", "x"], [20, "b", "y"]],
                         "changes": [{"look": 1}]}
                nothing = {"refused": "a rule", "start": None, "seed": None, "values": None,
                           "episodes": 0, "heads": [], "changes": []}
                writer.open_loop("G1", 0, "S1", whole)
                writer.open_loop("G2", 0, "S0", nothing)
                for wrong in ({**whole, "more": 1}, {k: v for k, v in whole.items() if k != "seed"}):
                    with self.assertRaises(ValueError):
                        writer.open_loop("G3", 0, "S0", wrong)
                writer.write(Path(folder), packed)
                run = V.RawRun.load(Path(folder))
                self.assertEqual(run.counts(dict(run.held_out.items())[3]), {pressed(True): 2, pressed(False): 1})
                self.assertEqual((run.held_tallies, run.held_sums), ({3: tally}, {3: "the sum"}))
                self.assertEqual(list(run.texts.values()), [C.base_document("wedge")])
                start, = run.texts
                self.assertEqual(run.open_loop, [
                    {"model": "G1", "stream": 0, "arm": "S1", **whole, "start": start},
                    {"model": "G2", "stream": 0, "arm": "S0", **nothing}])
            self.assertEqual(len(list(Path(folder).iterdir())), 17)
            for format_ in ({}, *({"format": f"maaos-t15-raw/{n}"} for n in (1, 2, 3))):
                # files of the older forms
                V.write_json(Path(folder) / "protocol.json", {"set": "x", **format_}, False)
                (Path(folder) / "protocol.json.gz").unlink(missing_ok=True)
                with self.assertRaisesRegex(ValueError, "of another format"):
                    V.RawRun.load(Path(folder))

    def test_the_episodes_that_give_a_trigger(self) -> None:
        """16.4: one with a discrepancy, whoever chose its calls, or a greedy one that did not reach
        the goal."""
        good = step("Inspect(A,door)")
        odd = dataclasses.replace(good, discrepancies=("observation_mismatch",))
        for kind, end, steps, gives in (
                (S.GREEDY, N.GOAL, [good, good], False), (S.GREEDY, N.GOAL, [good, odd], True),
                (S.GREEDY, "budget_exhausted", [good], True), (S.GREEDY, S.FAULTED, [], True),
                (S.EXPLORATION, "budget_exhausted", [good], False),
                (S.EXPLORATION, "budget_exhausted", [odd, good], True)):
            e = dataclasses.replace(episode(steps, end), kind=kind)
            self.assertIs(V.deviates(e), gives, (kind, end))

    def test_the_fault_flag_is_for_class_b(self) -> None:
        for faults, flag in (((), False), (((3, "A"),), False), (((3, "B"),), True),
                             (((3, "A"), (5, "B")), True)):
            tally = L.Tally(9, 200, [{"episode": e, "class": c} for e, c in (*faults, (8, None))],
                            ["n0.0.0"] * 9, [0] * 9)
            row_ = V.unit_part(0, "S1", transactions=(), failed=(), episodes=(), evaluations=(),
                               learned=(), policies=lambda _: b"", tally=tally)["row"]
            self.assertEqual((row_["fault_affected"], row_["faults"], row_["tally"]),
                             (flag, [list(f) for f in faults], tally.to_json()))

    def test_a_policy_is_read_from_its_file(self) -> None:
        """What the solver wrote is taken from the file; other bytes are refused, and so is a
        policy that two units tell in two ways."""
        data = b'{"bound":{"x":1},"q":[]}'
        row = V.bound_block(DP.sha256(data), "julia-bound", lambda _: data)
        self.assertEqual(row, {"policy": DP.sha256(data), "kind": "julia-bound", "bound": {"x": 1}})
        with self.assertRaises(ValueError):
            V.bound_block("0" * 64, "julia-bound", lambda _: data)
        part = {"unit": 0, "arm": "P", "deployments": [], "policies": [row], "requests": [],
                "row": {"unit": 0, "arm": "P", "sequences": None, "evidence": [
                    [[V.record_json(pressed(True)), 2]], [[V.record_json(pressed(True)), 1]]]}}
        writer = V.RawWriter({"set": "x", "format": V.RAW_FORMAT})
        writer.add(part)
        writer.add(json.loads(json.dumps(part)))
        with self.assertRaises(ValueError):
            writer.add({**part, "policies": [{**row, "bound": None}]})
        with tempfile.TemporaryDirectory() as folder:
            writer.write(Path(folder))
            run = V.RawRun.load(Path(folder))
            self.assertEqual(run.policies, [row])
            self.assertEqual([run.evidence(r) for r in list(run.unit_arms)[:2]], [{pressed(True): 3}] * 2)


if __name__ == "__main__":
    unittest.main()
