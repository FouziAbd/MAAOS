"""T15 S1: `pomdp.anytime` (ADR T15, decisions 1 to 5; subtask S1, acceptance criteria 1 to 7).

Four groups. (1) The law: the kernels at fixed values against `pomdp.reference`, the integrated
likelihood against Beta integrals expanded here, and the conventions that differ from the
planner's on purpose. (2) The statistic: the 20-record case, Lemma 1, the predictor, exact
comparisons. (3) The ledger. (4) The seven enumeration tests of decision 5: exact probabilities,
by dynamic programming on integers, of toy models with two contexts and a binary outcome, under
an adversary that chooses the actions, the registrations and the stopping; and the deliberately
broken variants of the rule, each of which one of them rejects.

The toy. A record is an outcome (up or down) in a context (a or b). A document gives each context
a parameter, the complement of a parameter, or one label. The statistics are computed by the
module under test from stub scores that hold the exponents of the counts; one test compares the
stubs with `pomdp.score` on real documents and records. Every record is a look, which only gives
the adversary more looks than the phase has.

`MAAOS_T15_FULL=1` runs the enumerations at the longer horizons of decision 5.
"""
from __future__ import annotations

import ast
import copy
import itertools
import math
import os
import random
import sys
import time
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
from unittest import mock

from pomdp import anytime as A
from pomdp import candidates as K
from pomdp import patch as P
from pomdp import score as S
from pomdp.compile import observation_text
from pomdp.fit import Episode, SampleChecker, Transition
from pomdp.generation import accept
from pomdp.ground import GroundAction, Grounding, State
from pomdp.reference import ReferenceModel
from shared.skill_ir import WILDCARD, BetaPrior
from tests import t12_corpus as C
from tests import t13_data as D
from tests.test_t13_candidates import BASES
from tests.test_t13_score import (
    FIRM,
    LIT,
    SOFT,
    atom,
    lit,
    one,
    press,
    sampled_records,
    toy,
    two,
)

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
ONE = BetaPrior(Fraction(1), Fraction(1))


def F(a: int, b: int = 1) -> Fraction:
    return Fraction(a, b)


# ── 1. the law ──────────────────────────────────────────────────────────────────────────────
def integrated(a: Fraction, b: Fraction, u: int, v: int) -> Fraction:
    """The integral of theta^u (1 - theta)^v under Beta(a, b), by expanding (1 - theta)^v and
    using the moments of the prior: E[theta^m] is the product of (a + i) / (a + b + i), i < m."""
    def moment(m: int) -> Fraction:
        return math.prod(((a + i) / (a + b + i) for i in range(m)), start=F(1))
    return sum(((-1) ** k * math.comb(v, k) * moment(u + k) for k in range(v + 1)), F(0))


class Law:
    """The law of a document at the values of its IR, one record at a time."""

    def __init__(self, domain: Any, problem: Any, document: Json) -> None:
        self.values = {p.name: p.value for p in domain.parameters}
        self.start = S.start_model(document)
        self.lineage = P.open_lineage(document)
        self.support = Grounding(domain, problem).initial_support()

    def _score(self, episode: Episode) -> S.Score:
        return S.Scorer(self.start, S.Evidence(self.start, [episode]), self.lineage).current

    def initial(self, state: State) -> Fraction:
        return A.law(self._score(Episode(state, ())), self.values)

    def step(self, t: Transition) -> Fraction:
        """The probability of the step alone: an initial state outside the support would make the
        episode impossible, so one inside it is used and divided out."""
        first, _ = self.support[0]
        return A.law(self._score(Episode(first, (t,))), self.values) / self.initial(first)


def reachable(g: Grounding, m: ReferenceModel) -> List[State]:
    seen = [s for s, _ in g.initial_support()]
    known = set(seen)
    for s in seen:                                           # grows while it is walked
        if g.is_goal(s):
            continue
        for a in g.actions:
            if m.applicable(s, a):
                for post, _ in m.step(s, a):
                    if post not in known:
                        known.add(post)
                        seen.append(post)
    return seen


class TestKernelsAtFixedValues(unittest.TestCase):
    """Criterion 1a."""

    def models(self) -> List[Tuple[str, Any, Any, Json]]:
        out = []
        for i in range(6):                                   # development models
            g = D.generated_model(i)
            out.append((f"G{i}", g.domain, g.problem, g.document))
        for name in C.DOORS:
            domain, problem = C.base_model(name)
            out.append((name, domain, problem, C.base_document(name)))
        return out

    def test_the_kernels_are_those_of_the_reference_model(self) -> None:
        for name, domain, problem, document in self.models():
            law = Law(domain, problem, document)
            g = Grounding(domain, problem)
            m = ReferenceModel(g)
            channels = [c.name for c in m.channels]
            support = dict(g.initial_support())
            self.assertEqual({s: law.initial(s) for s in support}, support, name)
            self.assertEqual(sum(support.values()), 1)
            literals = [x for p, d in sorted(g.predicates.items()) if g.is_state_predicate(p)
                        for x in g.all_groundings(p, (WILDCARD,) * len(d.param_types))]
            checked = 0
            for s in reachable(g, m):
                if g.is_goal(s):
                    continue
                for a in g.actions:
                    if not m.applicable(s, a):
                        continue
                    total = F(0)
                    row = m.step(s, a)
                    for (post, (seen, symbols)), p in row.items():
                        t = Transition(s, a.name, post, observation_text(seen, symbols, channels))
                        self.assertEqual(law.step(t), p, f"{name}: {t}")
                        total += law.step(t)
                        checked += 1
                    self.assertEqual(total, 1, f"{name}: {a.name}")
                # a post-state no outcome gives has probability 0
                posts = {post for post, _ in row} if g.actions else set()
                other = next((s ^ {x} for x in literals if s ^ {x} not in posts), None)
                if other is not None and m.applicable(s, a):
                    t = Transition(s, a.name, other, observation_text(
                        m.visible(other), m.default_symbols(), channels))
                    self.assertEqual(law.step(t), 0)
            self.assertGreater(checked, 30, name)

    def test_the_initial_law_over_the_hidden_completions(self) -> None:
        """An initial state with another observable part has probability 0."""
        domain, problem = C.base_model("wedge")
        law = Law(domain, problem, C.base_document("wedge"))
        state = law.support[0][0]
        self.assertEqual(law.initial(state | {("open", ("door",))}), 0)
        self.assertEqual(sum(law.initial(s) for s, _ in law.support), 1)


class TestIntegratedLikelihood(unittest.TestCase):
    """Criterion 1b."""

    def test_two_successes_of_one_parameter(self) -> None:
        """E[theta^2] = 1/3 under Beta(1, 1), and not the square of the prior mean."""
        doc = toy([([], two("p", "up", "down"))])
        self.assertEqual(self.marginal(doc, [press(FIRM, True)] * 2), F(1, 3) * F(1, 2))
        # the hidden prior's own parameter q has one failure: 1/2

    @staticmethod
    def marginal(doc: Json, steps: Sequence[Transition], initial: State = FIRM) -> Fraction:
        start = S.start_model(doc)
        score = S.score_document(start, S.Evidence(start, [Episode(initial, tuple(steps))]), doc)
        return A.likelihood(A.structure(doc), score)

    def test_a_parameter_used_by_several_records_and_sites(self) -> None:
        """`p` names an outcome case, its complement in the other, and the channel: the exponents
        are counted by hand and the integral is expanded here."""
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], two("p", "down", "up"))],
                  [([], two("p", "hi", "lo"))], {"p": ("1/2", "3/2"), "q": ("1/4", "1")})
        steps = [press(SOFT, True, "hi")] * 3 + [press(SOFT, False, "lo"),
                                                 press(FIRM, True, "lo"), press(FIRM, False, "hi")]
        # outcomes: soft up 3 (u), soft down 1 (v), firm up 1 (v), firm down 1 (u)
        # channel: hi 4 (u), lo 2 (v)
        expected = (integrated(F(1, 2), F(3, 2), 3 + 1 + 4, 1 + 1 + 2)
                    * integrated(F(1, 4), F(1), 1, 0))
        self.assertEqual(self.marginal(doc, steps, SOFT), expected)

    def test_an_impossible_record_gives_zero(self) -> None:
        doc = toy([([], one("up"))])
        steps = [press(FIRM, True)] * 5
        self.assertEqual(self.marginal(doc, steps), F(1, 2))
        self.assertEqual(self.marginal(doc, steps + [press(FIRM, False)]), 0)

    def test_random_counts(self) -> None:
        rng = random.Random(15)
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], two("r", "up", "down"))],
                  parameters={"p": ("1", "1"), "q": ("1", "1"), "r": ("3/2", "1/2")})
        for _ in range(20):
            n = [rng.randrange(6) for _ in range(4)]
            steps = [press(pre, up) for (pre, up), k in
                     zip(((SOFT, True), (SOFT, False), (FIRM, True), (FIRM, False)), n)
                     for _ in range(k)]
            self.assertEqual(self.marginal(doc, steps),
                             integrated(F(1), F(1), *n[:2]) * integrated(F(3, 2), F(1, 2), *n[2:])
                             * F(1, 2))


class TestConventions(unittest.TestCase):
    """Criterion 1c: where the evidence law and the planner's model differ on purpose."""

    def law(self, doc: Json, t: Transition) -> Tuple[Fraction, Dict[Any, Fraction]]:
        """The law of a step at the value 1/3 of every parameter, and the reference's row."""
        domain, problem = accept(doc, P.LOAD_STAMP)
        values = {p.name: F(1, 3) for p in domain.parameters}
        start = S.start_model(doc)
        first = Grounding(domain, problem).initial_support()[0][0]
        both = S.score_document(start, S.Evidence(start, [Episode(first, (t,))]), doc)
        alone = S.score_document(start, S.Evidence(start, [Episode(first, ())]), doc)
        from pomdp.fit import fitted_domain
        from shared.versioning import ModelVersion
        g = Grounding(fitted_domain(domain, values, ModelVersion(0, "third")), problem)
        name, _, args = t.action[:-1].partition("(")
        row = ReferenceModel(g).step(t.pre, GroundAction(name, tuple(args.split(","))))
        return A.law(both, values) / A.law(alone, values), row

    def test_a_goal_pre_state(self) -> None:
        doc = toy([([], two("p", "up", "down"))])
        goal = frozenset({LIT, ("lit", ("j",))})
        t = Transition(goal, "Press(i)", goal, "lit(i) lit(j) | signal=lo")
        found, row = self.law(doc, t)
        self.assertEqual(list(row.values()), [1])            # absorbing for the planner
        self.assertEqual(found, 0)

    def test_a_call_that_is_not_applicable(self) -> None:
        doc = toy([([], two("p", "up", "down"))])
        doc["domain"]["skills"][0]["preconditions"] = [lit("lit", "x")]
        t = press(FIRM, False)
        found, row = self.law(doc, t)
        self.assertEqual(list(row.values()), [1])            # a no-op with default symbols
        self.assertEqual(found, 0)

    def test_an_unknown_call(self) -> None:
        """A grounding whose static precondition fails is no action of the model."""
        doc = C.base_document("wedge")
        domain, problem = accept(doc, P.LOAD_STAMP)
        g = Grounding(domain, problem)
        pre = g.initial_support()[0][0]
        self.assertNotIn("Goto(A,goal)", [a.name for a in g.actions])
        m = ReferenceModel(g)
        t = Transition(pre, "Goto(A,goal)", pre, observation_text(
            m.visible(pre), m.default_symbols(), [c.name for c in m.channels]))
        start = S.start_model(doc)
        score = S.score_document(start, S.Evidence(start, [Episode(pre, (t,))]), doc)
        self.assertEqual(score.contradicted_by_kind().keys(), {"unknown_action"})
        self.assertEqual(A.law(score, {p.name: F(1, 2) for p in domain.parameters}), 0)
        self.assertEqual(A.likelihood(A.structure(doc), score), 0)

    def test_a_refusal_of_an_applicable_call(self) -> None:
        """The state does not change and the call was applicable: the outcome `down`, with the
        probability the model gives it."""
        doc = toy([([], two("p", "up", "down"))])
        found, row = self.law(doc, press(FIRM, False))
        self.assertEqual(found, F(2, 3))
        self.assertEqual(row[FIRM, (frozenset(), ("lo",))], F(2, 3))


# ── 2. the statistic ────────────────────────────────────────────────────────────────────────
#: The documents of the toy on real records: the head, with one parameter for both contexts, and
#: its rivals. The contexts are `soft(x)` (a) and its absence (b).
def written(a: Json, b: Json, parameters: Sequence[str] = ("p", "h")) -> Json:
    same = a == b
    cases = [([], b)] if same else [([atom("soft", "x")], a), ([], b)]
    return toy(cases, parameters={n: ("1", "1") for n in parameters}, prior="h")


UP_DOWN = two("p", "up", "down")
HEAD = written(UP_DOWN, UP_DOWN)


def segment_scores(steps: Sequence[Transition], before: Sequence[Transition], *docs: Json
                   ) -> List[Tuple[A.Structure, S.Score, S.Score]]:
    """Per document its structure, its score on `before` and its score on `steps`, each set of
    records one episode of a history."""
    start = S.start_model(HEAD)
    history = A.History(start, [Episode(FIRM, tuple(before)), Episode(FIRM, tuple(steps))])
    out = []
    for doc in docs:
        lineage = P.open_lineage(doc)
        out.append((A.structure(doc),
                    S.Scorer(start, history.segment(0, 1), lineage).current,
                    S.Scorer(start, history.segment(1), lineage).current))
    return out


class TestTwentyRecords(unittest.TestCase):
    """Criterion 2: ten records up and ten down, and a candidate that knows one label only."""
    STEPS = [press(SOFT, True)] * 10 + [press(SOFT, False)] * 10

    def test_the_frozen_marginal_is_one_and_the_likelihood_is_zero(self) -> None:
        rival = written(one("up"), UP_DOWN)
        (x, _, on), (m, _, head) = segment_scores(self.STEPS, [], rival, HEAD)
        self.assertEqual(on.contradictions, 10)
        self.assertEqual(on.marginal_likelihood / F(1, 2), 1)   # 1/2 is the initial record's
        self.assertEqual(A.likelihood(x, on), 0)
        self.assertGreater(A.likelihood(m, head), 0)

    def test_it_does_not_cross_in_any_role(self) -> None:
        rival = written(one("up"), UP_DOWN)
        both = written(one("up"), two("q", "up", "down"), ("p", "h", "q"))
        for name, doc in (("a swept entry or a proposal", rival), ("a union", both)):
            (x, _, on), (m, _, head) = segment_scores(self.STEPS, [], doc, HEAD)
            found = A.statistic(x, None, on, m, head)
            self.assertTrue(found.zero, name)
            self.assertEqual(found.value, 0)
            for weight in (F(1), F(1, 3007), F(1, 36)):
                self.assertFalse(A.crosses([(weight, found)]), name)
                self.assertFalse(A.crosses([(weight, found)] * 5, F(99, 100)))
            # as the confirmation statistic of an adopted change, against its predecessor
            self.assertFalse(found.at_least(A.CONFIRMATION))
            self.assertFalse(found.at_least(F(1, 10 ** 9)))

    def test_as_a_proposal_registered_before_the_first_contradiction(self) -> None:
        rival = written(one("up"), UP_DOWN)
        for cut in range(0, 21, 5):
            (x, before, on), (m, _, head) = segment_scores(self.STEPS[cut:], self.STEPS[:cut],
                                                           rival, HEAD)
            found = A.statistic(x, before, on, m, head)
            self.assertEqual(found.zero, cut < 20)
            self.assertFalse(A.crosses([(F(1), found)], F(1, 5)))


def supported(name: str, index: int, documents: Sequence[Json]) -> Tuple[Any, List[Episode]]:
    """The sampled records of a base that no document contradicts, each step an episode of its own
    with a supported initial state."""
    checkers = [SampleChecker(*accept(d, P.LOAD_STAMP)) for d in documents]
    episodes = sampled_records(name, index)
    initial = next(e.initial for e in episodes
                   if all(c.check_initial(e.initial).kind is None for c in checkers))
    steps = [t for e in episodes for t in e.transitions
             if all(c.check_transition(t).kind is None for c in checkers)]
    return S.start_model(documents[0]), [Episode(initial, (t,)) for t in steps]


class TestLemma(unittest.TestCase):
    """Criterion 3."""

    def test_untouched_parameters_have_equal_exponents(self) -> None:
        """On generated models and the door models, one-patch and two-patch neighbours, on
        histories both documents support."""
        differing = compared = 0
        for name in BASES:
            doc = C.base_document(name)
            lineage = P.open_lineage(doc)
            rng = random.Random(C.seed_for(name, "t15:lemma", 0))
            listed = [c for c in K.candidates(lineage)
                      if not isinstance(c.operations[0], P.RemovePrecondition)]
            for c in rng.sample(listed, 25):
                other = P.apply(lineage, c.operations)
                if rng.random() < 0.5:
                    nearer = P.commit(lineage, other, P.PatchStamp("1", "test"))
                    second = rng.choice(list(itertools.islice(K.candidates(nearer), 400)))
                    other = P.apply(nearer, second.operations)
                x, m = A.structure(other.document()), A.structure(doc)
                theta = A.touched(x, m)
                start, episodes = supported(name, 0, [doc, other.document()])
                if not episodes:
                    continue
                evidence = S.Evidence(start, episodes)
                a = S.score_document(start, evidence, other.document())
                b = S.score_document(start, evidence, doc)
                self.assertEqual((a.contradictions, b.contradictions), (0, 0))
                ea, eb = a.exponents(), b.exponents()
                for p in set(ea) | set(eb):
                    if p not in theta:
                        self.assertEqual(ea[p], eb[p], f"{name}: {c.key}: {p}")
                        compared += 1
                differing += any(ea.get(p) != eb.get(p) for p in theta)
        self.assertGreater(compared, 200)
        self.assertGreater(differing, 20)                    # the touched ones do differ

    def test_what_is_touched(self) -> None:
        """A parameter another item also names is touched when a changed item names it."""
        doc = C.base_document("wedge")
        lineage = P.open_lineage(doc)
        m = A.structure(doc)
        self.assertEqual(A.touched(m, m), frozenset())
        split = next(c for c in K.candidates(lineage)
                     if isinstance(c.operations[0], P.AddParameter))
        x = A.structure(P.apply(lineage, split.operations).document())
        item, = A.differing_items(x, m)
        fresh = split.operations[0].name
        self.assertEqual(A.touched(x, m), m.names[item] | {fresh})
        self.assertEqual(A.touched(x, m), A.touched(m, x))
        with self.assertRaises(A.AnytimeError):
            A.differing_items(m, A.structure(HEAD))

    def test_the_hidden_prior_is_an_item(self) -> None:
        doc = copy.deepcopy(HEAD)
        doc["problem"]["hidden_prior"][0]["p"] = {"parameter": "p"}
        self.assertEqual(A.differing_items(A.structure(doc), A.structure(HEAD)),
                         (A.HIDDEN_PRIOR,))
        self.assertEqual(A.touched(A.structure(doc), A.structure(HEAD)), {"p", "h"})

    def test_a_contradicted_segment_is_decided_by_the_zero_rule(self) -> None:
        """No exponent of a score with a contradicted record is read, on either side."""
        class Unread:
            contradictions = 1
            evidence = None

            def exponents(self) -> Any:
                raise AssertionError("an exponent of a contradicted segment was read")

        x, m = A.structure(written(one("up"), UP_DOWN)), A.structure(HEAD)
        self.assertEqual(A.predictor(x, None, Unread(), {"p"}), A.IMPOSSIBLE)  # type: ignore
        self.assertEqual(A.maximised(m, Unread(), {"p"}), A.IMPOSSIBLE)        # type: ignore
        with self.assertRaises(A.AnytimeError):
            A.statistic(x, None, Unread(), m, Unread()).value                  # type: ignore
        # with real records: the two sides' raw exponents differ outside Theta, and do not enter
        steps = [press(SOFT, False), press(FIRM, True)]
        (x, _, on), (m, _, head) = segment_scores(steps, [], written(one("up"), UP_DOWN), HEAD)
        self.assertNotEqual(on.exponents()["p"], head.exponents()["p"])
        self.assertEqual(A.statistic(x, None, on, m, head).value, 0)


class TestPredictor(unittest.TestCase):
    """Criterion 4."""

    def histories(self, seed: int) -> Tuple[List[Transition], List[Transition], List[Transition]]:
        rng = random.Random(seed)
        steps = [press(rng.choice((SOFT, FIRM)), rng.random() < 0.6) for _ in range(9)]
        a, b = sorted(rng.sample(range(10), 2))
        return steps[:a], steps[a:b], steps[b:]

    DOCS = (HEAD, written(one("up"), UP_DOWN), written(UP_DOWN, one("down")),
            written(two("q", "up", "down"), UP_DOWN, ("p", "h", "q")))

    def test_defined_and_a_probability_for_every_document_and_boundary(self) -> None:
        contradicted_prefix = 0
        for seed in range(40):
            before, middle, late = self.histories(seed)
            for doc in self.DOCS:
                (x, at_r, on), = segment_scores(middle + late, before, doc)
                contradicted_prefix += bool(at_r.contradictions)
                for theta in (frozenset(x.parameters), {"p"}, frozenset()):
                    value = A.predictor(x, at_r, on, theta).value
                    self.assertIsInstance(value, Fraction)
                    self.assertTrue(0 <= value <= 1)
                    self.assertEqual(value == 0, on.contradictions > 0)
        self.assertGreater(contradicted_prefix, 20)

    def test_ordinary_conditioning_when_the_prefix_is_supported(self) -> None:
        """Pred = L15(D_n) / L15(D_r) when the document contradicts nothing."""
        start = S.start_model(HEAD)
        compared = 0
        for seed in range(40):
            before, middle, _ = self.histories(seed)
            for doc in self.DOCS:
                (x, at_r, on), = segment_scores(middle, before, doc)
                if at_r.contradictions or on.contradictions:
                    continue
                both = S.score_document(start, S.Evidence(start, [
                    Episode(FIRM, tuple(before)), Episode(FIRM, tuple(middle))]), doc)
                self.assertEqual(A.predictor(x, at_r, on, frozenset(x.parameters)).value,
                                 A.likelihood(x, both) / A.likelihood(x, at_r))
                compared += 1
        self.assertGreater(compared, 40)

    def test_the_prefix_a_document_contradicts_leaves_its_usable_counts(self) -> None:
        """The predictor starts from the records the document can explain."""
        doc = written(one("up"), UP_DOWN)
        before = [press(SOFT, False)] * 3 + [press(FIRM, True)] * 4 + [press(FIRM, False)]
        (x, at_r, on), = segment_scores([press(FIRM, True)] * 2, before, doc)
        self.assertEqual(at_r.contradictions, 3)
        # Beta(1 + 4, 1 + 1), two successes: 5/7 * 6/8
        self.assertEqual(A.predictor(x, at_r, on, {"p"}).value, F(5, 7) * F(6, 8))

    def test_a_zero_stays_on_the_segment(self) -> None:
        doc = written(one("up"), UP_DOWN)
        steps = [press(SOFT, True), press(SOFT, False)] + [press(SOFT, True)] * 6
        values = []
        for n in range(len(steps) + 1):
            (x, at_r, on), = segment_scores(steps[:n], [press(FIRM, True)], doc)
            values.append(A.predictor(x, at_r, on, {"p"}).value)
        self.assertEqual([v == 0 for v in values], [False] * 2 + [True] * 7)

    def test_no_trial_no_factor(self) -> None:
        """0^0 = 1: a touched parameter without a trial has the maximised factor 1."""
        self.assertEqual(A.MaximumFactor(0, 0).value(), 1)
        self.assertEqual(A.MaximumFactor(3, 0).value(), 1)
        self.assertEqual(A.MaximumFactor(2, 1).value(), F(4, 27))
        (m, _, on), = segment_scores([], [], HEAD)
        self.assertEqual(A.maximised(m, on, {"p"}).value, 1)
        self.assertEqual(A.predictor(m, None, on, {"p"}).value, 1)

    def test_the_maximum_is_not_below_any_value(self) -> None:
        for u, v in itertools.product(range(6), repeat=2):
            for k in range(1, 20):
                theta = F(k, 20)
                self.assertGreaterEqual(A.MaximumFactor(u, v).value(),
                                        theta ** u * (1 - theta) ** v)

    def test_the_history(self) -> None:
        start = S.start_model(HEAD)
        history = A.History(start, [Episode(FIRM, (press(FIRM, True),)), Episode(FIRM, ()),
                                    Episode(SOFT, (press(SOFT, True), press(SOFT, False)))])
        self.assertEqual([history.records(b) for b in range(4)], [0, 2, 3, 6])
        self.assertIs(history.segment(1), history.segment(1, 3))
        self.assertEqual(sum(history.segment(0, 2).multiplicity), 3)
        self.assertEqual(history.segment(3).records, ())
        for bad in ((4, None), (-1, None), (2, 1), (0, 4)):
            with self.assertRaises(A.AnytimeError):
                history.segment(*bad)


class TestExactComparisons(unittest.TestCase):
    """The logarithms decide nothing the fractions would decide otherwise."""

    def test_at_the_threshold(self) -> None:
        """A sum that equals 1/alpha crosses, and the next smaller rational does not."""
        ratio = A.Ratio(A.Quantity(False, (A.BetaFactor(ONE, 300, 0),)),
                        A.Quantity(False, (A.MaximumFactor(300, 300),)))
        value = ratio.value
        weight = 5 / value                                   # so that w * lambda = 5 exactly
        tiny = 1 - F(1, 10 ** 40)
        self.assertTrue(A.crosses([(weight, ratio)], F(1, 5)))
        self.assertFalse(A.crosses([(weight * tiny, ratio)], F(1, 5)))
        self.assertTrue(A.crosses([(weight / 2, ratio)] * 2, F(1, 5)))
        self.assertFalse(A.crosses([(weight / 2, ratio), (weight * tiny / 2, ratio)], F(1, 5)))
        self.assertTrue(ratio.at_least(value))
        self.assertFalse(ratio.at_least(value / tiny))

    def test_against_fractions_alone(self) -> None:
        rng = random.Random(1515)
        verdicts = set()
        for _ in range(400):
            pairs = []
            for _ in range(rng.randrange(1, 4)):
                a, b, c, d = (rng.randrange(12) for _ in range(4))
                pairs.append((F(1, rng.choice((1, 2, 5))), A.Ratio(
                    A.Quantity(rng.random() < 0.1, (A.BetaFactor(BetaPrior(F(1, 2), F(2)), a, b),
                                                    A.BetaFactor(ONE, c, d))),
                    A.Quantity(False, (A.MaximumFactor(a + c, b + d),)))))
            total = A.wealth(pairs)
            self.assertEqual(total, sum(w * r.value for w, r in pairs))
            for alpha in (F(1, 5), F(1, 20)):
                verdict = A.crosses(pairs, alpha)
                self.assertEqual(verdict, total >= 1 / alpha)
                verdicts.add(verdict)
        self.assertEqual(verdicts, {True, False})

    def test_weights_and_thresholds_of_thousands_of_digits(self) -> None:
        """The logarithm of such a fraction is a small difference of two large numbers: the
        margin follows their size and not that of the difference."""
        one = A.Ratio(A.Quantity(False, ()), A.Quantity(False, ()))
        n = 10 ** 3999 + 1
        self.assertFalse(A.crosses([(F(n + 11 * n // 10 ** 13, n), one)],
                                   1 / F(n + 12 * n // 10 ** 13, n)))
        rng, seen = random.Random(1516), set()
        for digits in (400, 4000):
            for _ in range(300):
                n = rng.randrange(10 ** (digits - 1), 10 ** digits)
                w, bar = (F(n + rng.randrange(1, 40) * n // 10 ** 13, n) for _ in range(2))
                self.assertEqual(A.crosses([(w, one)], 1 / bar), w >= bar)
                seen.add(w >= bar)
        self.assertEqual(seen, {True, False})

    def test_the_size_bounds_the_error_of_a_logarithm(self) -> None:
        """Against 60 digits: also for a lopsided count, whose logarithm is small while the
        error of its terms grows with the count."""
        with localcontext() as context:
            context.prec = 60
            for u, v in ((3, 5), (640, 1), (10 ** 5, 1), (10 ** 7, 1), (10 ** 8 + 7, 3)):
                exact = sum(k * (Decimal(k) / (u + v)).ln() for k in (u, v))
                found, size = A.MaximumFactor(u, v).log()
                error = abs(Decimal(found) - exact)
                self.assertLess(error, Decimal(A.TOLERANCE * size) / 100, (u, v))
            for a, b, u, v in ((1, 1, 300, 2), (F(1, 3), F(5, 3), 10 ** 4, 1), (1, 1, 7, 3000),
                               (F(1, 10 ** 300), 1, 2, 2), (10 ** 9, 1, 5, 1)):
                exact = Decimal(0)
                for i in range(u):
                    exact += self.ln(F(a) + i) - self.ln(F(a) + b + i)
                for i in range(v):
                    exact += self.ln(F(b) + i) - self.ln(F(a) + b + u + i)
                found, size = A.BetaFactor(BetaPrior(F(a), F(b)), u, v).log()
                self.assertLess(abs(Decimal(found) - exact),
                                Decimal(A.TOLERANCE * size) / 100, (a, b, u, v))

    @staticmethod
    def ln(x: F) -> Decimal:
        return (Decimal(x.numerator) / Decimal(x.denominator)).ln()

    def test_a_prior_without_the_full_precision_of_a_float(self) -> None:
        """A subnormal float has fewer digits, and one below it is 0."""
        for a in (F(3, 10 ** 320), F(1, 10 ** 400)):
            ratio = A.Ratio(A.Quantity(False, (A.BetaFactor(BetaPrior(a, F(1)), 1, 1),)),
                            A.Quantity(False, ()))
            for shift in (F(1, 10 ** 7), F(1, 10 ** 40)):
                self.assertTrue(ratio.at_least(ratio.value * (1 - shift)))
                self.assertFalse(ratio.at_least(ratio.value * (1 + shift)))

    def test_a_prior_too_small_for_a_float(self) -> None:
        tiny = BetaPrior(F(1, 10 ** 400), F(1))
        ratio = A.Ratio(A.Quantity(False, (A.BetaFactor(tiny, 1, 0),)), A.Quantity(False, ()))
        self.assertTrue(ratio.at_least(ratio.value))
        self.assertFalse(ratio.at_least(ratio.value * 2))

    def test_zero_and_infinity(self) -> None:
        some = A.Quantity(False, (A.BetaFactor(ONE, 1, 0),))
        self.assertTrue(A.Ratio(some, A.IMPOSSIBLE).infinite)
        self.assertTrue(A.Ratio(some, A.IMPOSSIBLE).at_least(F(10 ** 30)))
        with self.assertRaises(A.AnytimeError):
            A.crosses([(F(1), A.Ratio(some, A.IMPOSSIBLE))])    # the head is contradicted
        for ask in (lambda r: r.zero, lambda r: r.value, lambda r: r.at_least(F(1))):
            with self.assertRaises(A.AnytimeError):
                ask(A.Ratio(A.IMPOSSIBLE, A.IMPOSSIBLE))
        self.assertFalse(A.crosses([]))

    def test_scores_of_two_evidence_sets_are_refused(self) -> None:
        (x, before, on), = segment_scores([press(FIRM, True)], [], HEAD)
        with self.assertRaises(A.AnytimeError):
            A.statistic(x, None, on, x, before)


# ── 3. the ledger ───────────────────────────────────────────────────────────────────────────
class TestLedger(unittest.TestCase):
    """Criterion 5."""

    def test_the_thresholds_of_decision_5(self) -> None:
        """1 / (alpha * weight) for the entries of the table on the true Wedge document."""
        pool = 3007
        def bar(w: Fraction) -> Fraction:
            return 1 / (A.ALPHA * w)
        self.assertEqual(bar(A.Ledger("m", A.S1, pool).swept("x").weight), 300_700)
        for shares in (A.S1H, A.H1):
            self.assertEqual(bar(A.Ledger("m", shares, pool).swept("x").weight), 601_400)
        others = [A.UnionOf(f"u{i}", (i,)) for i in range(2 ** 6 - 2)]     # 6 groups
        ledger = A.Ledger("m", A.H1, pool).register(
            A.Slot(0, 0), 1, 10, A.UnionOf("all", tuple(range(6))), others)
        self.assertEqual(bar(ledger.entries[0].weight), 3_600)
        self.assertEqual({bar(e.weight) for e in ledger.entries[1:]}, {F(223_200)})

    def test_an_empty_pool(self) -> None:
        ledger = A.Ledger("m", A.S1, 0)
        self.assertEqual(ledger.total, 0)                    # the share is unused, not divided
        self.assertEqual(ledger.entries_of("x", False), ())
        with self.assertRaises(A.LedgerError):
            ledger.swept("x")

    def test_the_weights_sum_to_at_most_one(self) -> None:
        """Generated registration sequences over several heads, with refused alternatives, empty
        rounds, duplicates and slots asked for twice."""
        rng = random.Random(152)
        refused = full = 0
        for _ in range(300):
            shares = rng.choice((A.S1, A.S1H, A.H1, A.Shares(F(0), F(1))))
            unit = A.Ledgers(shares)
            for look in range(8):
                head = rng.choice("mno")
                unit = unit.opened(head, {"m": 3, "n": 0, "o": 50}[head])
                if unit.rounds < A.ROUNDS and rng.random() < 0.7:
                    _, unit = unit.ask()
                slot = A.Slot(rng.randrange(4), rng.randrange(4))
                union = rng.choice((None, A.UnionOf("x", (0, 1))))
                others = [A.UnionOf(rng.choice("xyz"), (i,)) for i in range(rng.randrange(4))]
                before = unit
                try:
                    unit = unit.register(head, slot, look, look, union, others)
                except A.LedgerError:
                    refused += 1
                    self.assertEqual(unit, before)
                for x in unit.ledgers:
                    self.assertLessEqual(x.total, 1)
                    self.assertLessEqual(sum(e.weight for e in x.entries), shares.proposals)
                    listed = [x.entries_of(d, False) for d in "xyz"]
                    self.assertEqual(sum(len(e) for e in listed), len(x.entries))
            slots = [s for x in unit.ledgers for s in x.spent]
            self.assertEqual(len(slots), len(set(slots)))
            full += any(x.entries for x in unit.ledgers)
        self.assertGreater(refused, 100)
        self.assertGreater(full, 50)

    def test_a_full_reserve_reaches_its_share_exactly(self) -> None:
        ledger = A.Ledger("m", A.H1, 7)
        for r, a in itertools.product(range(A.ROUNDS), range(A.ALTERNATIVES)):
            ledger = ledger.register(A.Slot(r, a), r, r, A.UnionOf("all", (0, 1, 2)),
                                     [A.UnionOf("a", (0,)), A.UnionOf("b", (1, 2))])
        self.assertEqual(ledger.total, 1)
        with self.assertRaises(A.LedgerError):
            ledger.register(A.Slot(0, 0), 4, 4, None, [])

    def test_unused_weight_is_void(self) -> None:
        """Nothing that is refused, absent or inadmissible raises another entry's weight."""
        ledger = A.Ledger("m", A.H1, 7)
        share = A.H1.alternative
        alone = ledger.register(A.Slot(0, 0), 1, 3, A.UnionOf("all", (0,)), [])
        self.assertEqual([e.weight for e in alone.entries], [share / 2])
        others = ledger.register(A.Slot(0, 0), 1, 3, None, [A.UnionOf("a", (0,))])
        self.assertEqual([e.weight for e in others.entries], [share / 2])
        refused = ledger.register(A.Slot(0, 0), 1, 3, A.UnionOf("all", (0, 1)),
                                  [None, A.UnionOf("a", (0,)), None])
        self.assertEqual([e.weight for e in refused.entries], [F(1, 36), F(1, 108)])
        void = ledger.register(A.Slot(0, 0), 1, 3, None, [])
        self.assertEqual((void.entries, void.spent), ((), (A.Slot(0, 0),)))
        after = void.register(A.Slot(0, 1), 1, 3, A.UnionOf("all", (0,)), [])
        self.assertEqual(after.entries[0].weight, share / 2)
        self.assertEqual(after.swept("x").weight, ledger.swept("x").weight)
        # an arm without a reserve registers nothing
        self.assertEqual(A.Ledger("m", A.S1H, 7).register(
            A.Slot(0, 0), 1, 3, A.UnionOf("all", (0,)), []).entries, ())

    def test_a_duplicate_is_a_new_entry(self) -> None:
        ledger = A.Ledger("m", A.H1, 7)
        for r in (0, 1):
            ledger = ledger.register(A.Slot(r, 2), 4 + r, 20 * (r + 1), A.UnionOf("x", (0, 1)), [])
        found = ledger.entries_of("x", in_pool=True)
        self.assertEqual([e.start for e in found], [0, 20, 40])
        self.assertEqual([e.provenance.source for e in found], [A.SWEEP, A.PROPOSAL, A.PROPOSAL])
        self.assertEqual(found[2].provenance, A.Provenance(A.PROPOSAL, 5, A.Slot(1, 2), (0, 1)))
        ratio = A.Ratio(A.Quantity(False, (A.BetaFactor(ONE, 4, 0),)),
                        A.Quantity(False, (A.MaximumFactor(4, 4),)))
        self.assertEqual(A.wealth([(e.weight, ratio) for e in found]),
                         ratio.value * sum(e.weight for e in found))

    def test_a_head_reached_again_resumes_its_ledger(self) -> None:
        _, unit = A.Ledgers(A.H1).opened("m", 7).ask()
        unit = unit.register("m", A.Slot(0, 0), 1, 3, A.UnionOf("x", (0,)), [])
        mine = unit.of("m")
        _, unit = unit.opened("n", 9).ask()
        unit = unit.register("n", A.Slot(1, 0), 2, 5, A.UnionOf("y", (0,)), [])
        again = unit.opened("m", 7)
        self.assertEqual(again.of("m"), mine)
        self.assertEqual(again, unit)                        # and no new reserve
        with self.assertRaises(A.LedgerError):
            again.register("m", A.Slot(0, 0), 3, 9, None, [])
        with self.assertRaises(A.LedgerError):               # a slot is the unit's, not the head's
            again.register("n", A.Slot(0, 0), 3, 9, None, [])
        with self.assertRaises(A.LedgerError):
            unit.opened("m", 8)

    def test_rounds_are_the_units(self) -> None:
        unit = A.Ledgers(A.H1).opened("m", 7)
        with self.assertRaises(A.LedgerError):
            unit.register("m", A.Slot(0, 0), 1, 3, None, [])   # not asked
        for r in range(A.ROUNDS):
            asked, unit = unit.ask()
            self.assertEqual(asked, r)
        with self.assertRaises(A.LedgerError):
            unit.ask()

    def test_a_closed_unit_does_not_cross(self) -> None:
        sure = [(F(1), A.Ratio(A.Quantity(False, ()), A.Quantity(False, (A.MaximumFactor(9, 9),))))]
        unit = A.Ledgers(A.S1)
        self.assertTrue(unit.crosses(sure))
        self.assertFalse(unit.close().crosses(sure))
        self.assertTrue(unit.close().close().closed)

    def test_shares_that_are_not_weights(self) -> None:
        for bad in ((F(1), F(1, 2)), (F(-1, 2), F(1))):
            with self.assertRaises(A.LedgerError):
                A.Shares(*bad)


# ── 4. the enumeration tests ────────────────────────────────────────────────────────────────
#: (up in a, down in a, up in b, down in b)
Counts = Tuple[int, int, int, int]
ZERO: Counts = (0, 0, 0, 0)
#: A document: what each context has: "p" or "q" (the probability of up), "~p" (its complement),
#: "up" or "down" (one label).
Doc = Tuple[str, str]
POOLED: Doc = ("p", "p")
SWEPT: Tuple[Doc, ...] = (("q", "p"), ("up", "p"), ("down", "p"), ("p", "up"), ("p", "down"))
SURE: Tuple[Doc, ...] = (("up", "down"), ("down", "up"))
#: The structure of every toy document: the statistic is given Theta, so only the priors matter.
TOY = A.Structure("toy", "toy", {"p": ONE, "q": ONE}, {}, {})
THETA = frozenset({"p", "q"})


class Counted:
    """The score of a toy document on counts, as `pomdp.score` would give it."""

    def __init__(self, doc: Doc, counts: Counts) -> None:
        self.evidence = counts
        self.contradictions = 0
        self._e = {"p": [0, 0], "q": [0, 0]}
        for spec, u, d in ((doc[0], *counts[:2]), (doc[1], *counts[2:])):
            if spec in ("up", "down"):
                self.contradictions += d if spec == "up" else u
            else:
                name, turned = spec[-1], spec[0] == "~"
                self._e[name][turned] += u
                self._e[name][not turned] += d

    def exponents(self) -> Dict[str, Tuple[int, int]]:
        return {n: (u, v) for n, (u, v) in self._e.items()}


def minus(now: Counts, base: Counts) -> Counts:
    return tuple(n - b for n, b in zip(now, base))           # type: ignore[return-value]


def grown(c: Counts, i: int) -> Counts:
    return (*c[:i], c[i] + 1, *c[i + 1:])                    # type: ignore[return-value]


class Rule:
    """The rule of decisions 1 to 3 on the toy, through the module under test."""

    def __init__(self) -> None:
        self.statistic = lru_cache(maxsize=1 << 16)(self._statistic)
        self._pools: Dict[Any, Tuple[Doc, ...]] = {}

    def _statistic(self, doc: Doc, base: Counts, now: Counts, head: Doc = POOLED
                   ) -> A.Ratio:
        on = Counted(doc, minus(now, base))
        other = Counted(head, minus(now, base))
        other.evidence = on.evidence
        return A.statistic(TOY, Counted(doc, base), on, TOY, other, THETA)  # type: ignore

    def crosses(self, pairs: Sequence[Tuple[Fraction, A.Ratio]], alpha: Fraction) -> bool:
        return A.crosses(pairs, alpha)

    def pool_crosses(self, docs: Tuple[Doc, ...], now: Counts, alpha: Fraction,
                     head: Doc = POOLED) -> Tuple[Doc, ...]:
        """The members of the pool that cross at these counts. It does not depend on the true
        probabilities, so games that differ in them only share it."""
        key = (docs, now, alpha, head)
        found = self._pools.get(key)
        if found is None:
            ledger = A.Ledger("toy", A.S1, len(docs))
            found = self._pools[key] = tuple(d for d in docs if self.crosses(
                [(self.weight(e), self._statistic(d, ZERO, now, head))
                 for e in ledger.entries_of(" ".join(d), True)], alpha))
        return found

    def weight(self, entry: A.Entry) -> Fraction:
        return entry.weight

    def start_of(self, now: Counts) -> Counts:
        """The evidence start of a registration made now."""
        return now


class Halves(NamedTuple):
    """The probability of n records at the prior mean 1/2."""
    n: int

    def value(self) -> Fraction:
        return F(1, 2 ** self.n)

    def log(self) -> Tuple[float, float]:
        return -self.n * math.log(2), self.n * math.log(2)


class PriorMeanDenominator(Rule):
    """Broken: the head at its prior mean, not at its maximum."""

    def _statistic(self, doc: Doc, base: Counts, now: Counts, head: Doc = POOLED
                   ) -> A.Ratio:
        found = super()._statistic(doc, base, now, head)
        records = sum(f.u + f.v for f in found.denominator.factors)
        return A.Ratio(found.numerator, A.Quantity(False, (Halves(records),)))  # type: ignore


class MovedStart(Rule):
    """Broken: a registration counts the evidence before it."""

    def start_of(self, now: Counts) -> Counts:
        return ZERO


class LeaderTakesAll(Rule):
    """Broken: the weight of the pool goes to the entry that leads."""

    def weight(self, entry: A.Entry) -> Fraction:
        return F(1)


class SkipsTheImpossible(Rule):
    """Broken: a record a document contradicts is left out, as the frozen marginal does."""

    def _statistic(self, doc: Doc, base: Counts, now: Counts, head: Doc = POOLED
                   ) -> A.Ratio:
        with mock.patch.object(Counted, "__init__", _forgiving):
            on = Counted(doc, minus(now, base))
            before = Counted(doc, base)
        other = Counted(head, minus(now, base))
        other.evidence = on.evidence
        return A.statistic(TOY, before, on, TOY, other, THETA)  # type: ignore


_strict = Counted.__init__


def _forgiving(self: Counted, doc: Doc, counts: Counts) -> None:
    _strict(self, doc, counts)
    self.contradictions = 0


#: The rule under test, shared by the tests: what it has computed does not depend on a test.
RULE = Rule()


class Truth:
    """An outcome's true probabilities: up with probability `n` / `d`, in both contexts (the head
    `POOLED` is correct). Values of the games are integers over d^(records left)."""

    def __init__(self, theta: Fraction) -> None:
        self.n, self.d = theta.numerator, theta.denominator

    def mean(self, up: int, down: int) -> int:
        return self.n * up + (self.d - self.n) * down


def swept_game(rule: Rule, docs: Tuple[Doc, ...], theta: Fraction, alpha: Fraction, horizon: int
               ) -> Fraction:
    """Test 1: the largest probability, over the policies that choose each context from the past,
    that a document of the pool crosses at some record."""
    truth = Truth(theta)
    memo: Dict[Counts, int] = {}

    def value(c: Counts, left: int) -> int:
        found = memo.get(c)
        if found is None:
            if rule.pool_crosses(docs, c, alpha):
                found = truth.d ** left
            elif not left:
                found = 0
            else:
                found = max(truth.mean(value(grown(c, i), left - 1),
                                       value(grown(c, i + 1), left - 1)) for i in (0, 2))
            memo[c] = found
        return found
    return Fraction(value(ZERO, horizon), truth.d ** horizon)


GRID = 4                                         # a registration is made at every fourth record


class Registrations:
    """Tests 2 and 4: a session that may register, at each look, a document of the menu in the
    next free slot. A state is the counts, the ledger (every entry with its document, weight and
    the counts at its registration, and the slots spent) and whether a crossing has happened. The
    ledger is the module's, with one round of two alternatives and the whole weight in the
    reserve, so that a slot has the weight 1/2; the evidence start of an entry is a position in
    `starts`, whose value is the counts."""

    def __init__(self, rule: Rule, menu: Sequence[Doc], theta: Fraction, alpha: Fraction,
                 horizon: int, *, failures_of: Optional["Registrations"] = None) -> None:
        self.rule, self.menu, self.truth = rule, menu, Truth(theta)
        self.alpha, self.horizon = alpha, horizon
        self.failures = failures_of is not None
        self.starts: List[Counts] = []
        self.index: Dict[Counts, int] = {}
        self.ledgers: List[A.Ledger] = [A.Ledger("toy", A.Shares(F(0), F(1)), 0)]
        self.numbers: Dict[A.Ledger, int] = {self.ledgers[0]: 0}
        self.moves: Dict[Tuple[int, Doc, Counts], int] = {}
        self.memo: Dict[int, int] = {}
        self.verdicts: Dict[int, bool] = {}
        if failures_of is not None:                          # the same session, with failures
            same = failures_of
            assert (rule, menu, alpha) == (same.rule, same.menu, same.alpha)
            self.starts, self.index, self.ledgers = same.starts, same.index, same.ledgers
            self.numbers, self.moves, self.verdicts = same.numbers, same.moves, same.verdicts

    def register(self, number: int, doc: Doc, now: Counts) -> int:
        """The number of the ledger after a registration made at the counts `now`."""
        key = (number, doc, now)
        if key not in self.moves:
            base = self.rule.start_of(now)
            if base not in self.index:
                self.index[base] = len(self.starts)
                self.starts.append(base)
            ledger = self.ledgers[number]
            slot = A.Slot(0, len(ledger.spent))
            whole = A.UnionOf(" ".join(doc), (0, 1))
            new = ledger.register(slot, 0, self.index[base], whole, [whole])
            if new not in self.numbers:
                self.numbers[new] = len(self.ledgers)
                self.ledgers.append(new)
            self.moves[key] = self.numbers[new]
        return self.moves[key]

    @staticmethod
    def state(c: Counts, number: int, ever: bool = False) -> int:
        """A state as one integer (a count is below 32): there are millions."""
        return ((((number << 5 | c[0]) << 5 | c[1]) << 5 | c[2]) << 5 | c[3]) << 1 | ever

    def crossed(self, c: Counts, number: int) -> bool:
        key = self.state(c, number)
        if key not in self.verdicts:
            by_document: Dict[str, List[Tuple[Fraction, A.Ratio]]] = {}
            for e in self.ledgers[number].entries:
                a, b = e.document.split(" ")
                by_document.setdefault(e.document, []).append(
                    (e.weight, self.rule.statistic((a, b), self.starts[e.start], c)))
            self.verdicts[key] = any(self.rule.crosses(pairs, self.alpha)
                                     for pairs in by_document.values())
        return self.verdicts[key]

    def value(self, c: Counts, number: int, left: int, ever: bool = False) -> int:
        """The largest probability that some document has crossed at some look. With `failures`
        the deployment of a document that crossed fails, the session goes on with the ledger it
        has, and the event is remembered; without, the first crossing ends the game."""
        crossed = self.crossed(c, number)
        if crossed and not self.failures:
            return self.truth.d ** left
        ever = ever or crossed
        if not left:
            return int(ever)
        key = self.state(c, number, ever)
        found = self.memo.get(key)
        if found is None:
            found = max(self.truth.mean(self.value(grown(c, i), number, left - 1, ever),
                                        self.value(grown(c, i + 1), number, left - 1, ever))
                        for i in (0, 2))
            if len(self.ledgers[number].spent) < 2 and sum(c) % GRID == 0:
                found = max([found] + [self.value(c, self.register(number, d, c), left, ever)
                                       for d in self.menu])
            self.memo[key] = found
        return found

    def probability(self) -> Fraction:
        with mock.patch.object(A, "ROUNDS", 1), mock.patch.object(A, "ALTERNATIVES", 2):
            found = Fraction(self.value(ZERO, 0, self.horizon), self.truth.d ** self.horizon)
        self.memo.clear()                                    # millions of states at horizon 16
        return found


@lru_cache(maxsize=None)
def adaptive(theta: Fraction, alpha: Fraction) -> Tuple[Registrations, Fraction]:
    """Test 2's game, which test 4 compares with."""
    game = Registrations(RULE, SURE, theta, alpha, SHORT)
    return game, game.probability()


def head_game(rule: Rule, first: Tuple[Doc, ...], second: Tuple[Doc, ...], theta: Fraction,
              alpha: Fraction, horizon: int, free: bool) -> Tuple[Fraction, Fraction]:
    """Test 5: the session starts on a wrong head (one parameter, turned in b) whose pool is
    `first`. It reaches the correct head `POOLED` when that document crosses in the wrong head's
    ledger, or, with `free`, also whenever the adversary likes. The event is that a document of
    `second`, the correct head's pool, crosses there, which is when the session leaves it.
    Returns the largest probability of the event, not conditional on reaching the head, and the
    largest probability of reaching the head."""
    truth = Truth(theta)
    wrong: Doc = ("p", "~p")
    memo: Dict[Tuple[Counts, bool, bool], int] = {}

    def value(c: Counts, reached: bool, left: int, only_reach: bool) -> int:
        key = (c, reached, only_reach)
        found = memo.get(key)
        if found is not None:
            return found
        if not reached and POOLED in rule.pool_crosses(first, c, alpha, wrong):
            found = value(c, True, left, only_reach)
        elif reached and (only_reach or rule.pool_crosses(second, c, alpha)):
            found = truth.d ** left
        elif not left:
            found = 0
        else:
            found = max(truth.mean(value(grown(c, i), reached, left - 1, only_reach),
                                   value(grown(c, i + 1), reached, left - 1, only_reach))
                        for i in (0, 2))
            if free and not reached:
                found = max(found, value(c, True, left, only_reach))
        memo[key] = found
        return found
    size = truth.d ** horizon
    return Fraction(value(ZERO, False, horizon, False), size), Fraction(
        value(ZERO, False, horizon, True), size)


def censored_game(rule: Rule, theta: Fraction, alpha: Fraction, horizon: int, closes: bool
                  ) -> Fraction:
    """Test 6: a fault hides a record, and the adversary decides it from the outcome. With
    `closes` nothing is evaluated after the first hidden record (`Ledgers.close`); otherwise the
    test goes on with the records it has. For the variant that goes on one policy is enough: it
    alternates the contexts and hides every down in a and every up in b."""
    truth = Truth(theta)
    if closes:
        memo: Dict[Counts, int] = {}
        unit = A.Ledgers(A.S1).close()
        sure = [(F(1), A.Ratio(A.Quantity(False, ()), A.Quantity(False, (A.MaximumFactor(9, 9),))))]
        after_a_fault = int(unit.crosses(sure))              # 0: nothing crosses in a closed unit

        def value(c: Counts, left: int) -> int:
            if c not in memo:
                if rule.pool_crosses(SWEPT, c, alpha):
                    memo[c] = truth.d ** left
                elif not left:
                    memo[c] = 0
                else:
                    hidden = after_a_fault * truth.d ** (left - 1)
                    memo[c] = max(truth.mean(max(hidden, value(grown(c, i), left - 1)),
                                             max(hidden, value(grown(c, i + 1), left - 1)))
                                  for i in (0, 2))
            return memo[c]
        return Fraction(value(ZERO, horizon), truth.d ** horizon)
    row = {ZERO: F(1)}
    total = F(0)
    for step in range(horizon):
        new: Dict[Counts, Fraction] = {}
        for c, p in row.items():
            seen, chance = (grown(c, 0), theta) if step % 2 == 0 else (grown(c, 3), 1 - theta)
            new[seen] = new.get(seen, F(0)) + p * chance
            new[c] = new.get(c, F(0)) + p * (1 - chance)
        row = {}
        for c, p in new.items():
            if rule.pool_crosses(SWEPT, c, alpha):
                total += p
            else:
                row[c] = p
    return total


def adoption_game(rule: Rule, docs: Tuple[Doc, ...], theta: Fraction, alpha: Fraction,
                  factor: Fraction, horizon: int) -> Fraction:
    """Test 7: the largest probability that a document is adopted and then confirmed against the
    initial model on the one segment after its adoption."""
    truth = Truth(theta)
    memo: Dict[Any, int] = {}

    def confirming(d: Doc, base: Counts, c: Counts, left: int) -> int:
        key = (d, base, c)
        if key not in memo:
            if rule.statistic(d, base, c).at_least(factor):
                memo[key] = truth.d ** left
            elif not left:
                memo[key] = 0
            else:
                memo[key] = max(truth.mean(confirming(d, base, grown(c, i), left - 1),
                                           confirming(d, base, grown(c, i + 1), left - 1))
                                for i in (0, 2))
        return memo[key]

    def value(c: Counts, left: int) -> int:
        if c not in memo:
            adopted = rule.pool_crosses(docs, c, alpha)
            if adopted:
                memo[c] = max(confirming(d, rule.start_of(c), c, left) for d in adopted)
            elif not left:
                memo[c] = 0
            else:
                memo[c] = max(truth.mean(value(grown(c, i), left - 1),
                                         value(grown(c, i + 1), left - 1)) for i in (0, 2))
        return memo[c]
    return Fraction(value(ZERO, horizon), truth.d ** horizon)


LEVELS = (F(1, 5), F(1, 20))
LONG = 60 if FULL else 32
SHORT = 16 if FULL else 12
#: The probabilities each enumeration gave, printed with `-v` runs of the opt-in horizons.
MEASURED: List[Tuple[str, Fraction, Fraction]] = []


class Enumeration(unittest.TestCase):

    def within(self, name: str, found: Fraction, bound: Fraction) -> None:
        """The exact probability is positive and at most its bound."""
        MEASURED.append((name, found, bound))
        self.assertGreater(found, 0, name)
        self.assertLessEqual(found, bound, name)


class TestEnumeration(Enumeration):
    """Criterion 6: the tests of decision 5, and the broken variants each rejects."""

    def test_the_toy_is_the_module_on_real_documents(self) -> None:
        """The stub scores give the statistic `pomdp.score` gives on documents and records."""
        docs = {("p", "p"): HEAD, ("up", "p"): written(one("up"), UP_DOWN),
                ("p", "down"): written(UP_DOWN, one("down")),
                ("up", "down"): written(one("up"), one("down")),
                ("q", "p"): written(two("q", "up", "down"), UP_DOWN, ("p", "h", "q"))}
        rng = random.Random(4)
        rule = RULE
        values = set()
        for doc, real in docs.items():
            for _ in range(20):
                before, now = (tuple(rng.randrange(3) for _ in range(4)) for _ in range(2))

                def steps(c: Any) -> List[Transition]:
                    return [press(pre, up) for (pre, up), k in zip(
                        ((SOFT, True), (SOFT, False), (FIRM, True), (FIRM, False)), c)
                        for _ in range(k)]
                (x, at_r, on), (m, _, head) = segment_scores(steps(now), steps(before), real, HEAD)
                found = A.statistic(x, at_r, on, m, head)
                total = tuple(a + b for a, b in zip(before, now))
                expected = rule.statistic(doc, before, total).value          # type: ignore
                if doc != ("p", "p"):                        # there Theta is empty: 1
                    self.assertEqual(found.value, expected, (doc, before, now))
                values.add(found.value)
        self.assertGreater(len(values), 20)

    def test_1_an_adversarial_action_policy(self) -> None:
        for theta in (F(1, 2), F(4, 5), F(1, 10)):
            for alpha in LEVELS:
                self.within(f"1: theta {theta}, alpha {alpha}",
                            swept_game(RULE, SWEPT, theta, alpha, LONG), alpha)

    def test_1_rejects_a_denominator_at_the_prior_mean(self) -> None:
        self.assertGreater(swept_game(PriorMeanDenominator(), SWEPT, F(9, 10), F(1, 5), 12),
                           F(1, 5))

    def test_1_rejects_weight_moved_to_the_leader(self) -> None:
        self.assertGreater(swept_game(LeaderTakesAll(), SWEPT, F(1, 2), F(1, 5), 16), F(1, 5))
        self.assertGreater(swept_game(LeaderTakesAll(), SWEPT, F(1, 2), F(1, 20), 32), F(1, 20))

    def test_2_adaptive_registration(self) -> None:
        for theta, alpha in ((F(1, 2), F(1, 5)), (F(4, 5), F(1, 20))):
            game, probability = adaptive(theta, alpha)
            self.within(f"2: theta {theta}, alpha {alpha}", probability, alpha)
            used = {len(x.entries) for x in game.ledgers}
            self.assertEqual(used, {0, 2, 4})                # none, one and two slots registered
            self.assertTrue(all(x.total <= 1 for x in game.ledgers))
            self.assertGreater(len(game.starts), 30)         # at many counts

    def test_2_rejects_an_evidence_start_before_the_registration(self) -> None:
        game = Registrations(MovedStart(), SWEPT + SURE, F(1, 2), F(1, 5), 12)
        self.assertGreater(game.probability(), F(1, 5))

    def test_3_support_mismatch(self) -> None:
        """On every history of the horizon that holds a record a document contradicts, the
        document does not cross, at any level; the 20-record case is one of them."""
        rule, broken = RULE, SkipsTheImpossible()
        horizon = LONG
        checked = crossing = 0
        for n in range(1, horizon + 1):
            for u in range(n + 1):
                c: Counts = (u, n - u, 0, 0)
                for doc in (("up", "p"), ("down", "p"), ("up", "down"), ("down", "up")):
                    if Counted(doc, c).contradictions:
                        self.assertFalse(rule.crosses([(F(1), rule.statistic(doc, ZERO, c))],
                                                      F(99, 100)))
                        checked += 1
                        crossing += broken.crosses(
                            [(F(1), broken.statistic(doc, ZERO, c))], F(1, 5))
        self.assertGreater(checked, 1000)
        self.assertGreater(crossing, 500)                    # the frozen marginal would cross
        ten: Counts = (10, 10, 0, 0)
        self.assertEqual(rule.statistic(("up", "p"), ZERO, ten).value, 0)
        self.assertEqual(broken.statistic(("up", "p"), ZERO, ten).numerator.value, 1)
        self.assertTrue(broken.crosses([(F(1), broken.statistic(("up", "p"), ZERO, ten))],
                                       F(1, 100)))

    def test_1_rejects_a_skipped_record(self) -> None:
        self.assertGreater(swept_game(SkipsTheImpossible(), SWEPT, F(1, 2), F(1, 5), 12), F(1, 5))

    def test_4_failed_deployments_and_retries(self) -> None:
        """A document that crossed is not deployed, the session goes on: the ledgers, their
        weights and the probability that anything crosses are those of the session without a
        failure."""
        for theta, alpha in ((F(1, 2), F(1, 5)), (F(4, 5), F(1, 20))):
            plain, probability = adaptive(theta, alpha)
            failing = Registrations(RULE, SURE, theta, alpha, SHORT, failures_of=plain)
            found = failing.probability()
            self.within(f"4: theta {theta}, alpha {alpha}", found, alpha)
            self.assertEqual(found, probability)
            crossed = {key >> 21 for key, verdict in failing.verdicts.items() if verdict}
            self.assertTrue(crossed)
            for n in crossed:                                # the state after a failure
                ledger = failing.ledgers[n]
                self.assertEqual(ledger.total, F(len(ledger.spent), 2))
                self.assertEqual(len(ledger.entries), 2 * len(ledger.spent))

    def test_5_a_correct_head_reached_and_left(self) -> None:
        narrow = ((POOLED,), (("up", "p"),))                 # both crossings within 12 records
        wide = ((POOLED, ("q", "p"), ("up", "down")), SWEPT + SURE)
        for (first, second), theta, alpha, free in (
                (narrow, F(4, 5), F(1, 5), False), (narrow, F(9, 10), F(1, 5), False),
                (narrow, F(4, 5), F(1, 5), True), (wide, F(4, 5), F(1, 5), True),
                (wide, F(4, 5), F(1, 20), True)):
            event, reached = head_game(RULE, first, second, theta, alpha, SHORT, free)
            self.within(f"5: pools {len(first)} and {len(second)}, theta {theta}, alpha {alpha}, "
                        f"free {free}", event, alpha)
            self.assertGreater(reached, event)

    def test_6_censoring_that_depends_on_the_hidden_value(self) -> None:
        for alpha in LEVELS:
            closed = censored_game(RULE, F(1, 2), alpha, LONG, closes=True)
            self.within(f"6: closes, alpha {alpha}", closed, alpha)
            self.assertEqual(closed, swept_game(RULE, SWEPT, F(1, 2), alpha, LONG))
            goes_on = censored_game(RULE, F(1, 2), alpha, LONG, closes=False)
            MEASURED.append((f"6: goes on, alpha {alpha}", goes_on, alpha))
            self.assertGreater(goes_on, alpha)               # the variant that goes on is rejected

    def test_7_a_first_adoption_confirmed_on_one_segment(self) -> None:
        for theta, alpha, factor in ((F(1, 2), F(1, 5), F(4)), (F(1, 2), F(1, 5), A.CONFIRMATION),
                                     (F(4, 5), F(1, 5), A.CONFIRMATION),
                                     (F(1, 2), F(1, 20), F(4))):
            for docs in (SURE, SWEPT + SURE):
                found = adoption_game(RULE, docs, theta, alpha, factor, SHORT)
                if docs is SURE:
                    self.within(f"7: theta {theta}, alpha {alpha}, factor {factor}", found,
                                alpha / factor)
                self.assertLessEqual(found, alpha / factor)

    def test_7_rejects_a_confirmation_on_the_evidence_of_the_adoption(self) -> None:
        found = adoption_game(MovedStart(), SURE, F(1, 2), F(1, 5), F(4), 12)
        self.assertGreater(found, F(1, 5) / 4)


# ── 5. the first adoption, the module ───────────────────────────────────────────────────────
class TestFirstAdoption(unittest.TestCase):
    """Criterion 7."""

    def test_inside_and_outside(self) -> None:
        inside = A.FirstAdoption("m", ("e1",), True, 20)
        self.assertTrue(inside.inside)
        self.assertEqual(inside.to_json()["confirmed"], None)
        for event, words in (
                (A.FirstAdoption("m", ("e1", "e2"), True, 20), "2 changes"),
                (A.FirstAdoption("m", ("e1",), False, 20), "forced"),
                (A.FirstAdoption("m", ("e1",), True, 20, restarted=True), "restarted"),
                (A.FirstAdoption("m", ("e1",), True, 20, retried=True), "retry")):
            self.assertFalse(event.inside)
            self.assertIn(words, event.to_json()["outside"][0])

    def test_the_docstring_states_the_proof_and_the_scope(self) -> None:
        text = " ".join((A.__doc__ or "").split())
        for needed in ("not a law over complete records",
                       "Restore the untouched factors at their TRUE values",
                       "Only now R cancels", "Ville's inequality",
                       "The bound is for that event only"):
            self.assertIn(needed, text)


class TestModule(unittest.TestCase):

    def test_it_imports_only_the_standard_library_shared_and_pomdp(self) -> None:
        tree = ast.parse(Path(A.__file__).read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add((node.module or "").split(".")[0])
        self.assertLessEqual(roots - set(sys.stdlib_module_names), {"shared", "pomdp"})
        self.assertNotIn("importlib", roots)


if __name__ == "__main__":
    began = time.perf_counter()
    program = unittest.main(exit=False)
    for name, found, bound in MEASURED:
        print(f"{name}: {float(found):.6f} (bound {float(bound):.6f})")
    print(f"{time.perf_counter() - began:.1f} s")
    sys.exit(not program.result.wasSuccessful())
