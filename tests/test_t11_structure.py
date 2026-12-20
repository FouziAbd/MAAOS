"""Thesis phase T11: the structure view `pomdp.structure` (ADR
`docs/decisions/T11_STRUCTURE_LEARNING.md`, decisions 1, 2 and 5) and gate G-S item 2.

Offline and fast: the edge sets are computed from the fixtures and committed T10 summaries, no
episode data is loaded.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import itertools
import sys
import unittest
from fractions import Fraction

from pomdp import structure as st
from pomdp.dbn import dbn_view
from pomdp.generation import accept
from shared.skill_ir import (
    ActionSignature,
    Bernoulli,
    BetaPrior,
    ChannelObservations,
    Deterministic,
    DomainIR,
    Effect,
    LiftedLiteral,
    ObjectDecl,
    ObservationCase,
    ObservationChannelDecl,
    Outcome,
    OutcomeCase,
    ParameterDecl,
    Predicate,
    PredicateDecl,
    ProblemIR,
    RewardModel,
    SkillIR,
)
from shared.versioning import ModelVersion, Provenance
from tests import t5_artifacts, t9_curves
from tests import t11_runs as r11
from tests import t11_structure as h
from tests.fixture_ir_coopgrid_jam_po import PROBLEM as JAM_PROBLEM

# ── a small hand-made model: one switch, one light, one hidden fuse ─────────────────────────
VERSION = ModelVersion(1, "t11-lamp")
PROV = Provenance(source="tests/test_t11_structure.py", model_version=VERSION)


def _p(name: str, *args: str) -> Predicate:
    return Predicate(name, args)


def lamp(*, fuse_matters: bool = True, guarded: bool = True, extra_outcome: bool = False,
         values=(Fraction(9, 10), Fraction(4, 5)),
         names=("flip_ok", "sensor")) -> DomainIR:
    """`Flip(s)`: turns `on(s)` on with `flip_ok` unless `blown(s)` (hidden); applicable only
    while `on(s)` is false (when `guarded`). The `light` channel reads `on(s)` after the call
    with accuracy `sensor`."""
    flip_ok, sensor = names
    outcomes = [Outcome("lit", (Effect(_p("on", "s")),)), Outcome("dark")]
    if extra_outcome:
        outcomes.append(Outcome("spare", (Effect(_p("blown", "s")),)))
    cases = [OutcomeCase((LiftedLiteral(_p("blown", "s")),), Deterministic("dark")),
             OutcomeCase((), Bernoulli(flip_ok, "lit", "dark"))]
    if not fuse_matters:
        cases = [OutcomeCase((), Bernoulli(flip_ok, "lit", "dark"))]
    light = [ObservationCase((LiftedLiteral(_p("on", "s")),), Bernoulli(sensor, "bright", "dim")),
             ObservationCase((), Bernoulli(sensor, "dim", "bright"))]
    flip = SkillIR(signature=ActionSignature("Flip"), parameters=("s",),
                   parameter_types=("switch",), effects=(), provenance=PROV,
                   preconditions=(),
                   negative_preconditions=(_p("on", "s"),) if guarded else (),
                   outcome_label="lit", outcomes=tuple(outcomes), outcome_cases=tuple(cases),
                   observation_cases=(ChannelObservations("light", tuple(light)),))
    return DomainIR(
        name="t11-lamp", model_version=VERSION, types=("switch",),
        constants=(ObjectDecl("s1", "switch"),),
        parameters=tuple(ParameterDecl(n, BetaPrior(Fraction(1), Fraction(1)), v)
                         for n, v in zip(names, values)),
        observation_channels=(ObservationChannelDecl("light", ("none", "bright", "dim")),),
        predicates=(PredicateDecl("on", ("switch",)),
                    PredicateDecl("blown", ("switch",), observable=False)),
        skills=(flip,), provenance=PROV)


LAMP_PROBLEM = ProblemIR(name="light", domain="t11-lamp", init=(), hidden_prior=(),
                         goal=(_p("on", "s1"),),
                         rewards=RewardModel(step=Fraction(-1, 10), skills=(), goal=Fraction(1)),
                         discount=Fraction(9, 10))
ON, BLOWN = ("on", ("s1",)), ("blown", ("s1",))
LAMP_STATES: tuple = tuple(frozenset(s) for s in ((), (ON,), (BLOWN,), (ON, BLOWN)))
FLIP = ("Flip(s1)",)


def lamp_edges(domain: DomainIR) -> st.EdgeSet:
    return st.edge_set(domain, LAMP_PROBLEM, LAMP_STATES, FLIP)


class TestStandIns(unittest.TestCase):
    def test_the_odd_primes(self):
        self.assertEqual(st.odd_primes(8), [3, 5, 7, 11, 13, 17, 19, 23])

    def test_sorted_by_name(self):
        self.assertEqual(st.stand_in_values(["b", "a", "c"]),
                         {"a": Fraction(1, 3), "b": Fraction(1, 5), "c": Fraction(1, 7)})

    def test_distinct_no_complement_no_special_value(self):
        for count in (1, 12, 40):
            values = list(st.stand_in_values(f"p{i:02d}" for i in range(count)).values())
            self.assertEqual(len(set(values)), count)
            for v in values:
                self.assertNotIn(v, (Fraction(0), Fraction(1, 2), Fraction(1)))
            for a, b in itertools.combinations(values, 2):
                self.assertNotEqual(a, 1 - b)

    def test_declared_values_are_not_read(self):
        a = lamp(values=(Fraction(9, 10), Fraction(4, 5)))
        b = lamp(values=(Fraction(1, 10), Fraction(3, 5)))
        self.assertEqual(lamp_edges(a), lamp_edges(b))
        # A declared accuracy of 1/2 makes both readings the same distribution; read, it would
        # lose (Flip(s1), obs:light, on(s1)).
        half = lamp(values=(Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(lamp_edges(half), lamp_edges(lamp()))
        self.assertIn(("Flip(s1)", "obs:light", "on(s1)"), lamp_edges(half))


class TestProbabilityConstants(unittest.TestCase):
    def test_the_fixtures_have_none(self):
        for key in (h.WEDGE, h.JAM):
            self.assertEqual(st.probability_constants(h.true_model(key)[0]), [])
        self.assertEqual(st.probability_constants(lamp()), [])

    def test_an_outcome_constant_is_refused(self):
        domain = lamp()
        flip = domain.skills[0]
        cases = (OutcomeCase((LiftedLiteral(_p("blown", "s")),),
                             Bernoulli(Fraction(1, 3), "lit", "dark")),) + flip.outcome_cases[1:]
        model = dataclasses.replace(domain, skills=(dataclasses.replace(
            flip, outcome_cases=cases),))
        self.assertEqual(st.probability_constants(model), ["Flip: outcome case 0: p = 1/3"])
        with self.assertRaisesRegex(ValueError, "probability constants: Flip: outcome case 0"):
            lamp_edges(model)

    def test_an_observation_constant_is_refused(self):
        domain = lamp()
        flip = domain.skills[0]
        [co] = flip.observation_cases
        obs = ChannelObservations("light", (co.cases[0], ObservationCase(
            (), Bernoulli(Fraction(2, 7), "dim", "bright"))))
        model = dataclasses.replace(domain, skills=(dataclasses.replace(
            flip, observation_cases=(obs,)),))
        with self.assertRaisesRegex(ValueError, "observation case of light 1: p = 2/7"):
            lamp_edges(model)


class TestEdgeSet(unittest.TestCase):
    def test_the_lamp(self):
        self.assertEqual(lamp_edges(lamp()), {
            ("Flip(s1)", "applicable", "on(s1)"),
            ("Flip(s1)", "change:on(s1)", "on(s1)"),
            ("Flip(s1)", "change:on(s1)", "blown(s1)"),
            ("Flip(s1)", "obs:light", "on(s1)"),
        })

    def test_a_dropped_case_loses_its_parent(self):
        self.assertEqual(lamp_edges(lamp()) - lamp_edges(lamp(fuse_matters=False)),
                         {("Flip(s1)", "change:on(s1)", "blown(s1)")})

    def test_a_dropped_precondition_loses_the_applicability_edge(self):
        missing = lamp_edges(lamp()) - lamp_edges(lamp(guarded=False))
        self.assertIn(("Flip(s1)", "applicable", "on(s1)"), missing)

    def test_an_unreached_outcome_adds_nothing(self):
        self.assertEqual(lamp_edges(lamp(extra_outcome=True)), lamp_edges(lamp()))

    def test_parameter_names_do_not_matter(self):
        self.assertEqual(lamp_edges(lamp(names=("z_flip", "a_sensor"))), lamp_edges(lamp()))

    def test_an_action_the_model_lacks_has_no_edge(self):
        self.assertEqual(st.edge_set(lamp(), LAMP_PROBLEM, LAMP_STATES, ("Flip(s9)",)),
                         frozenset())

    def test_minimal_sets(self):
        a, ab, c = frozenset("a"), frozenset("ab"), frozenset("c")
        self.assertEqual(st.minimal_sets([ab, a, c, ab]), [a, c])

    def test_a_literal_that_never_varies_alone_is_named_with_its_partner(self):
        # Two states only, differing in two literals: the one difference set is minimal.
        states: tuple = (frozenset(), frozenset({ON, BLOWN}))
        edges = st.edge_set(lamp(), LAMP_PROBLEM, states, FLIP)
        self.assertIn(("Flip(s1)", "applicable", "blown(s1)"), edges)
        self.assertIn(("Flip(s1)", "applicable", "on(s1)"), edges)


class TestScores(unittest.TestCase):
    E1 = ("a", "applicable", "x")
    E2 = ("a", "change:y", "x")
    E3 = ("a", "obs:c", "y")

    def test_precision_recall(self):
        s = st.scores(frozenset({self.E1, self.E3}), frozenset({self.E1, self.E2}))
        self.assertEqual((s.precision, s.recall), (Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual((s.missing, s.extra), ((self.E2,), (self.E3,)))
        self.assertFalse(s.recovered)
        self.assertEqual(s.missing_applicability, ())

    def test_empty_model(self):
        s = st.scores(frozenset(), frozenset({self.E1}))
        self.assertIsNone(s.precision)
        self.assertEqual(s.recall, 0)
        self.assertEqual(s.missing_applicability, (self.E1,))

    def test_trajectory(self):
        true = frozenset({self.E1, self.E2})
        injection = frozenset({self.E1})
        t = st.trajectory_scores(injection, frozenset({self.E1, self.E2, self.E3}), true)
        self.assertEqual(t.target, (self.E2,))
        self.assertEqual(t.added, (self.E2, self.E3))
        self.assertEqual((t.target_recall, t.added_precision), (Fraction(1), Fraction(1, 2)))
        self.assertFalse(t.recovered)

    def test_trajectory_no_change(self):
        true = frozenset({self.E1, self.E2})
        t = st.trajectory_scores(frozenset({self.E2}), frozenset({self.E2}), true)
        self.assertIsNone(t.added_precision)
        self.assertEqual(t.target_recall, 0)
        self.assertEqual(t.missing_applicability, (self.E1,))

    def test_trajectory_recovered(self):
        true = frozenset({self.E1, self.E2})
        t = st.trajectory_scores(frozenset({self.E2}), true, true)
        self.assertTrue(t.recovered)
        self.assertEqual((t.target_recall, t.added_precision), (Fraction(1), Fraction(1)))


class TestSelection(unittest.TestCase):
    def test_the_score_is_rounded_to_six_decimals(self):
        import math
        x = st.selection_score(-100.12345678, 4, 1000)
        self.assertEqual(x, round(-100.12345678 - 2 * math.log(1000), 6))
        self.assertEqual(st.selection_score(-1.0000004, 0, 10),
                         st.selection_score(-1.0000001, 0, 10))

    def test_more_parameters_cost(self):
        self.assertLess(st.selection_score(-10.0, 5, 100), st.selection_score(-10.0, 4, 100))

    def test_ties_and_the_tie_breaks(self):
        scores = {1: -5.0, 2: -4.0, 3: -4.0, 4: -4.0, 5: -4.0}
        self.assertEqual(st.top_set(scores), (2, 3, 4, 5))
        self.assertEqual(st.select(scores, {1: 0, 2: 3, 3: 1, 4: 1, 5: 2}), 3)
        self.assertEqual(st.select(scores, {1: 0, 2: 1, 3: 1, 4: 1, 5: 1}), 2)

    def test_rounding_creates_the_tie(self):
        scores = {s: st.selection_score(ll, 1, 100) for s, ll in
                  ((7, -10.0000001), (8, -10.0000004), (9, -10.00001))}
        self.assertEqual(st.top_set(scores), (7, 8))
        self.assertEqual(st.select(scores, {7: 2, 8: 2, 9: 0}), 7)

    def test_changed_edges(self):
        a, b, c = ("x", "applicable", "p"), ("x", "applicable", "q"), ("x", "obs:c", "p")
        self.assertEqual(st.changed_edges(frozenset({a, b}), frozenset({b, c})), 2)

    def test_empty(self):
        self.assertEqual(st.top_set({}), ())
        self.assertIsNone(st.select({}, {}))


# ── gate G-S item 2: the known cases ────────────────────────────────────────────────────────
def wedge_scores(document) -> st.Scores:
    return h.document_scores(document, h.WEDGE)


class TestTheTrueModels(unittest.TestCase):
    def test_the_states_and_true_actions_are_t9s(self):
        states, actions = t9_curves.true_universe()
        self.assertEqual(h.universe(h.WEDGE)[0], states)
        self.assertEqual(h.true_actions(h.WEDGE), actions)

    def test_the_universes(self):
        # ADR T11, Amendment 1 (b): the action list is the interface's typed groundings.
        self.assertEqual([len(x) for x in h.universe(h.WEDGE)], [20, 20])
        self.assertEqual([len(x) for x in h.universe(h.JAM)], [19, 18])
        self.assertEqual([len(h.true_actions(k)) for k in (h.WEDGE, h.JAM)], [16, 14])
        for key in (h.WEDGE, h.JAM):
            self.assertLessEqual(set(h.true_actions(key)), set(h.universe(key)[1]))

    def test_the_true_edges_do_not_depend_on_the_wider_list(self):
        for key, count in ((h.WEDGE, 151), (h.JAM, 137)):
            with self.subTest(domain=key):
                narrow = st.edge_set(*h.true_model(key), h.universe(key)[0], h.true_actions(key))
                self.assertEqual(h.true_edges(key), narrow)
                self.assertEqual(len(narrow), count)

    def test_a_dropped_static_precondition_is_seen_through_the_wider_list(self):
        # The true Goto requires the static fact handle(place); handle(goal) is not in `init`,
        # so the grounding Goto(A,goal) is dropped and is not among the 16 true actions.
        self.assertNotIn("Goto(A,goal)", h.true_actions(h.WEDGE))
        self.assertIn("Goto(A,goal)", h.universe(h.WEDGE)[1])
        doc = t9_curves.written(*h.true_model(h.WEDGE))
        t9_curves.skill_of(doc, "Goto")["preconditions"] = []
        domain, problem = accept(doc, h.STAMP)
        states, actions = h.universe(h.WEDGE)
        wide = st.scores(st.edge_set(domain, problem, states, actions), h.true_edges(h.WEDGE))
        narrow = st.scores(st.edge_set(domain, problem, states, h.true_actions(h.WEDGE)),
                           h.true_edges(h.WEDGE))
        self.assertTrue(narrow.recovered)
        self.assertFalse(wide.recovered)
        self.assertEqual(wide.missing, ())
        self.assertIn(("Goto(A,goal)", "applicable", "at(A,goal)"), wide.extra)
        self.assertEqual({e[0] for e in wide.extra}, {"Goto(A,goal)", "Goto(B,goal)"})

    def test_every_rewrite_has_precision_and_recall_one(self):
        for key in (h.WEDGE, h.JAM):
            for name, doc in h.rewrites(key).items():
                with self.subTest(domain=key, rewrite=name):
                    s = h.document_scores(doc, key)
                    self.assertEqual((s.precision, s.recall), (1, 1))
                    self.assertTrue(s.recovered)

    def test_the_rewrites_change_the_wording(self):
        for key in (h.WEDGE, h.JAM):
            true = t9_curves.written(*h.true_model(key))
            for name, doc in h.rewrites(key).items():
                with self.subTest(domain=key, rewrite=name):
                    self.assertNotEqual(doc, true)

    def test_the_t9_measure_sees_the_unused_outcome(self):
        for key in (h.WEDGE, h.JAM):
            doc = h.rewrites(key)["unused_outcome"]
            domain, _ = accept(doc, h.STAMP)
            self.assertNotEqual(t9_curves.edges(domain), t9_curves.edges(h.true_model(key)[0]))

    def test_an_order_dependent_swap_is_seen(self):
        # Control: ClearJam's wedged and jammed cases can both hold; swapping them changes the
        # meaning, and the view sees it.
        doc = copy.deepcopy(t9_curves.written(*h.true_model(h.WEDGE)))
        cases = next(s for s in doc["domain"]["skills"] if s["name"] == "ClearJam")[
            "outcome_cases"]
        cases[0], cases[1] = cases[1], cases[0]
        self.assertLess(wedge_scores(doc).recall, 1)


class TestPreconditionDifferences(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(h.precondition_differences(lamp(), lamp(values=(Fraction(1, 3),
                                                                         Fraction(1, 5)))), [])
        for key in (h.WEDGE, h.JAM):
            for doc in h.rewrites(key).values():
                domain, _ = accept(doc, h.STAMP)
                self.assertEqual(h.precondition_differences(domain, h.true_model(key)[0]), [])

    def test_removed_and_added(self):
        self.assertEqual(h.precondition_differences(lamp(guarded=False), lamp()),
                         [("Flip", "negative", "on(s)", "removed")])
        self.assertEqual(h.precondition_differences(lamp(), lamp(guarded=False)),
                         [("Flip", "negative", "on(s)", "added")])

    def test_the_known_wedge_cases(self):
        true = h.true_model(h.WEDGE)[0]
        anywhere, _ = accept(h.known_cases()["inspect_anywhere"], h.STAMP)
        self.assertEqual(h.precondition_differences(anywhere, true),
                         [("Inspect", "negative", "at(agent,*)", "removed")])
        never, _ = accept(h.known_cases()["never_wedges"], h.STAMP)
        self.assertEqual(h.precondition_differences(never, true), [])

    def test_a_dropped_static_precondition(self):
        true = h.true_model(h.WEDGE)[0]
        doc = t9_curves.written(*h.true_model(h.WEDGE))
        t9_curves.skill_of(doc, "ClearJam")["preconditions"] = [
            {"name": "at", "args": ["agent", "place"]}]
        domain, _ = accept(doc, h.STAMP)
        self.assertEqual(h.precondition_differences(domain, true),
                         [("ClearJam", "positive", "handle(place)", "removed")])


class TestTheKnownCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = {name: wedge_scores(doc) for name, doc in h.known_cases().items()}

    def missing(self, name):
        return set(self.scores[name].missing)

    def test_every_case_has_recall_below_one(self):
        for name, s in self.scores.items():
            with self.subTest(case=name):
                assert s.recall is not None
                self.assertLess(s.recall, 1)

    def test_one_shake(self):
        self.assertEqual(self.missing("one_shake"), {
            ("ClearJam(A,handle_left,door)", "change:jammed(door)", "wedged(door)"),
            ("ClearJam(B,handle_right,door)", "change:jammed(door)", "wedged(door)")})

    def test_never_wedges(self):
        self.assertEqual(self.missing("never_wedges"), {
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "at(A,handle_left)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "at(B,handle_right)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "jammed(door)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "wedged(door)")})
        self.assertEqual(self.scores["never_wedges"].precision, 1)

    def test_inspect_anywhere(self):
        self.assertEqual(self.missing("inspect_anywhere"), {
            (f"Inspect({a},door)", "applicable", f"at({a},{place})")
            for a in "AB" for place in ("goal", "handle_left", "handle_right")})

    def test_the_control(self):
        self.assertEqual(self.missing("control"), {
            ("ClearJam(A,handle_left,door)", "change:jammed(door)", "wedged(door)"),
            ("ClearJam(A,handle_left,door)", "change:wedged(door)", "wedged(door)"),
            ("ClearJam(B,handle_right,door)", "change:jammed(door)", "wedged(door)"),
            ("ClearJam(B,handle_right,door)", "change:wedged(door)", "wedged(door)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "at(A,handle_left)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "at(B,handle_right)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "jammed(door)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "wedged(door)")})

    def test_typed_sample_4_of_t10test1(self):
        self.assertEqual(self.missing("t10test1_typed_s04"), {
            ("CooperateOpen(A,door,B)", "applicable", "at(B,handle_right)"),
            ("CooperateOpen(A,door,B)", "change:open(door)", "at(B,handle_right)"),
            ("CooperateOpen(A,door,B)", "change:wedged(door)", "at(B,handle_right)")})
        self.assertEqual(self.scores["t10test1_typed_s04"].missing_applicability,
                         (("CooperateOpen(A,door,B)", "applicable", "at(B,handle_right)"),))


class TestTheMinimalSetRule(unittest.TestCase):
    def test_r1_lacks_the_goal_room_edges_of_goto(self):
        true = h.true_edges(h.JAM)
        s = st.scores(h.edges_of(t5_artifacts.R1, JAM_PROBLEM, h.JAM), true)
        self.assertEqual(set(s.missing), {
            ("Goto(A,handle_right)", "change:at(A,handle_right)", "at(A,goal)"),
            ("Goto(A,handle_right)", "change:at(A,handle_right)", "open(door)"),
            ("Goto(B,handle_left)", "change:at(B,handle_left)", "at(B,goal)"),
            ("Goto(B,handle_left)", "change:at(B,handle_left)", "open(door)")})
        self.assertEqual(s.extra, ())

    def test_at_goal_never_varies_alone(self):
        states, _ = h.universe(h.JAM)
        goal = ("at", ("A", "goal"))
        for a, b in itertools.combinations(states, 2):
            self.assertNotEqual(a ^ b, frozenset({goal}))


# ── ADR T11, Amendment 4: the written view ──────────────────────────────────────────────────
def written(document) -> st.EdgeSet:
    return st.written_edges(h.accepted(document)[0])


def from_dbn_view(domain: DomainIR) -> st.EdgeSet:
    """The written edges read from `pomdp.dbn.dbn_view`'s atoms: the sign prefix stripped, the
    equalities (`p = c`, no parenthesis) removed. The cross-check of `st.written_edges`."""
    out = set()
    for s in dbn_view(domain):
        out |= {(s.skill, "outcome", a.removeprefix("not ")) for a in s.outcome_parents
                if "(" in a}
        out |= {(s.skill, f"obs:{c}", a.removeprefix("not ")) for c, atoms in
                s.observation_parents for a in atoms if "(" in a}
        out |= {(s.skill, "child", p) for p in s.children}
    return frozenset(out)


#: The true CoopGrid-Wedge-PO written edges, read by hand: CooperateOpen, ClearJam and Inspect
#: from `tests/fixture_ir_coopgrid_wedge_po.py`; Goto and Enter (`tests.t5_artifacts`'s r2) from
#: `tests.t9_curves.written` of the true model.
WEDGE_WRITTEN = frozenset({
    # Goto: handle(place), not at(*,place); the refusal cases at(B,handle_left),
    # at(A,handle_right), not at(agent,goal); status reads at(agent,place); moves `at`.
    ("Goto", "outcome", "handle(place)"),
    ("Goto", "outcome", "at(*,place)"),
    ("Goto", "outcome", "at(B,handle_left)"),
    ("Goto", "outcome", "at(A,handle_right)"),
    ("Goto", "outcome", "at(agent,goal)"),
    ("Goto", "obs:status", "at(agent,place)"),
    ("Goto", "child", "at"),
    # Enter: open(door), not at(agent,goal); moves `at`.
    ("Enter", "outcome", "open(door)"),
    ("Enter", "outcome", "at(agent,goal)"),
    ("Enter", "child", "at"),
    # CooperateOpen: both handles, not open(door), the jammed case; status reads open(door).
    ("CooperateOpen", "outcome", "at(agent,handle_left)"),
    ("CooperateOpen", "outcome", "at(partner,handle_right)"),
    ("CooperateOpen", "outcome", "open(door)"),
    ("CooperateOpen", "outcome", "jammed(door)"),
    ("CooperateOpen", "obs:status", "open(door)"),
    ("CooperateOpen", "child", "open"),
    ("CooperateOpen", "child", "wedged"),
    # ClearJam: at(agent,place), handle(place), not open(door), the wedged and jammed cases.
    ("ClearJam", "outcome", "at(agent,place)"),
    ("ClearJam", "outcome", "handle(place)"),
    ("ClearJam", "outcome", "open(door)"),
    ("ClearJam", "outcome", "wedged(door)"),
    ("ClearJam", "outcome", "jammed(door)"),
    ("ClearJam", "child", "jammed"),
    ("ClearJam", "child", "wedged"),
    # Inspect: not at(agent,*), not open(door); indicator reads jammed(door); no effect.
    ("Inspect", "outcome", "at(agent,*)"),
    ("Inspect", "outcome", "open(door)"),
    ("Inspect", "obs:indicator", "jammed(door)"),
})

#: Amendment 4's table: the one written edge each injection lacks; W6, W7, W8 lack none.
WRITTEN_TARGETS = {
    "J1": {("ClearJam", "obs:rattle", "jammed(door)")},
    "J2": {("CooperateOpen", "outcome", "jammed(door)")},
    "W1": {("Inspect", "obs:indicator", "jammed(door)")},
    "W2": {("CooperateOpen", "obs:status", "open(door)")},
    "W3": {("Goto", "outcome", "at(B,handle_left)")},
    "W4": {("Goto", "outcome", "at(agent,goal)")},
    "W5": {("Goto", "obs:status", "at(agent,place)")},
    "W6": set(),
    "W7": set(),
    "W8": set(),
    "W9": {("ClearJam", "outcome", "jammed(door)")},
    "P1": {("CooperateOpen", "outcome", "at(partner,handle_right)")},
    "P2": {("Goto", "outcome", "at(*,place)")},
}


def kinds(edges) -> tuple:
    return (sum(e[1] == "outcome" for e in edges), sum(e[1].startswith("obs:") for e in edges),
            sum(e[1] == "child" for e in edges))


class TestTheWrittenView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.true = {key: st.written_edges(h.true_model(key)[0]) for key in (h.WEDGE, h.JAM)}

    def test_the_true_models(self):
        self.assertEqual((len(self.true[h.WEDGE]), kinds(self.true[h.WEDGE])), (27, (18, 3, 6)))
        self.assertEqual((len(self.true[h.JAM]), kinds(self.true[h.JAM])), (22, (15, 3, 4)))
        self.assertEqual(self.true[h.WEDGE], WEDGE_WRITTEN)

    def test_equal_to_the_dbn_view(self):
        for key in (h.WEDGE, h.JAM):
            with self.subTest(domain=key):
                domain = h.true_model(key)[0]
                self.assertEqual(st.written_edges(domain), from_dbn_view(domain))
        for inj in r11.INJECTIONS:
            with self.subTest(injection=inj.id):
                domain = h.accepted(r11.injection_document(inj.id))[0]
                self.assertEqual(st.written_edges(domain), from_dbn_view(domain))

    def test_each_injection_lacks_its_written_target(self):
        self.assertEqual(sorted(WRITTEN_TARGETS), sorted(i.id for i in r11.INJECTIONS))
        for inj in r11.INJECTIONS:
            with self.subTest(injection=inj.id):
                s = st.scores(written(r11.injection_document(inj.id)), self.true[inj.domain])
                self.assertEqual(set(s.missing), WRITTEN_TARGETS[inj.id])
                self.assertEqual(s.extra, ())
                self.assertEqual(s.recovered, not WRITTEN_TARGETS[inj.id])

    def test_w3_and_w4_have_different_written_targets(self):
        w3, w4 = (self.true[h.WEDGE] - written(r11.injection_document(i)) for i in ("W3", "W4"))
        self.assertNotEqual(w3, w4)
        self.assertEqual(w3 & w4, frozenset())

    def test_the_rewrites(self):
        for key, n in ((h.WEDGE, 27), (h.JAM, 22)):
            docs = h.rewrites(key)
            for name in ("swapped_cases", "renamed_parameter"):
                with self.subTest(domain=key, rewrite=name):
                    s = st.scores(written(docs[name]), self.true[key])
                    self.assertEqual((s.precision, s.recall, s.recovered), (1, 1, True))
            with self.subTest(domain=key, rewrite="unused_outcome"):
                s = st.scores(written(docs["unused_outcome"]), self.true[key])
                self.assertEqual((s.precision, s.recall), (Fraction(n, n + 1), 1))
                self.assertEqual(s.extra, (("CooperateOpen", "child", "at"),))

    def test_the_known_cases(self):
        true = self.true[h.WEDGE]
        s = {name: st.scores(written(doc), true) for name, doc in h.known_cases().items()}
        # The view's stated limit (Amendment 4): the literal is still written, what is wrong is
        # what its case does, so the written view does not see these two.
        for name in ("never_wedges", "one_shake"):
            self.assertTrue(s[name].recovered, name)
        self.assertEqual((s["inspect_anywhere"].recall, s["inspect_anywhere"].precision),
                         (Fraction(26, 27), 1))
        self.assertEqual(s["inspect_anywhere"].missing, (("Inspect", "outcome", "at(agent,*)"),))
        self.assertEqual((s["inspect_at_handle"].precision, s["inspect_at_handle"].recall),
                         (Fraction(26, 27), Fraction(26, 27)))
        self.assertEqual((s["control"].recall, s["control"].precision), (Fraction(24, 27), 1))
        self.assertEqual(set(s["control"].missing), {
            ("ClearJam", "child", "wedged"), ("ClearJam", "outcome", "wedged(door)"),
            ("CooperateOpen", "child", "wedged")})
        self.assertEqual(s["t10test1_typed_s04"].recall, Fraction(26, 27))
        self.assertEqual(s["t10test1_typed_s04"].missing,
                         (("CooperateOpen", "outcome", "at(partner,handle_right)"),))

    def test_the_sign_is_dropped(self):
        # The status channel written with the complementary case first: not open(door) gives
        # fail, the default ok. Same meaning, same written edges.
        doc = copy.deepcopy(t9_curves.written(*h.true_model(h.WEDGE)))
        t9_curves.skill_of(doc, "CooperateOpen")["observation_cases"]["status"] = [
            {"when": [{"literal": {"name": "open", "args": ["door"]}, "positive": False}],
             "distribution": {"deterministic": "fail"}},
            {"when": [], "distribution": {"deterministic": "ok"}}]
        self.assertNotEqual(doc, t9_curves.written(*h.true_model(h.WEDGE)))
        self.assertTrue(st.scores(written(doc), self.true[h.WEDGE]).recovered)

    def test_equalities_are_not_counted(self):
        doc = copy.deepcopy(t9_curves.written(*h.true_model(h.WEDGE)))
        first = t9_curves.skill_of(doc, "Goto")["outcome_cases"][0]
        self.assertIn({"equals": ["place", "handle_right"]}, first["when"])
        first["when"].remove({"equals": ["place", "handle_right"]})
        self.assertEqual(written(doc), self.true[h.WEDGE])

    def test_the_target_recall_of_a_final_model(self):
        # trajectory_scores is generic over the edge type: W1 as the injection, the true
        # written edges standing in for a final model that restores it.
        injection = written(r11.injection_document("W1"))
        t = st.trajectory_scores(injection, self.true[h.WEDGE], self.true[h.WEDGE])
        self.assertEqual(t.target, (("Inspect", "obs:indicator", "jammed(door)"),))
        self.assertEqual((t.target_recall, t.recovered), (1, True))


class TestImportBoundary(unittest.TestCase):
    def test_structure_imports_only_stdlib_shared_and_pomdp(self):
        path = h.REPO / "pomdp" / "structure.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                roots.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__", "shared", "pomdp"}
        self.assertEqual(roots - allowed, set())
        self.assertFalse(roots & {"dspy", "litellm", "openai", "ollama", "requests"})
        # Every import is at module level: none inside a function or a class.
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = [n for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom))]
                self.assertEqual(inner, [], node.name)


if __name__ == "__main__":
    unittest.main()
