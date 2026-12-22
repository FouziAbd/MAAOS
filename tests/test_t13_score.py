"""T13 S1: `pomdp.score` (ADR T13, decisions 1 to 3 and 6; gate item 1).

The independent side is `Slow`: the patch is applied, the document loaded with `accept`, the
exponents are `pomdp.fit.fit_parameters` counts, the verdict on each record is
`pomdp.fit.SampleChecker`'s, and the marginal likelihood and the structure prior are products
written here. The records are drawn here, by walking the reference model from seeded states and
calls; many are contradicted on purpose. `MAAOS_T13_FULL=1` scores every candidate.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from pomdp import candidates as K
from pomdp import patch as P
from pomdp import score as S
from pomdp.compile import observation_text
from pomdp.fit import Episode, SampleChecker, Transition, fit_parameters
from pomdp.generation import accept
from pomdp.ground import GroundAction, Grounding, literal_text
from pomdp.reference import ReferenceModel
from pomdp.structure import selection_score
from shared.skill_ir import WILDCARD, Bernoulli, BetaPrior, Deterministic, LiftedLiteral, Predicate
from shared.versioning import ModelVersion
from tests import t12_corpus as C
from tests.test_t13_candidates import (
    BASES,
    FULL,
    brute_atoms,
    brute_effects,
    commit,
    elements,
    lists_of,
)

Json = Dict[str, Any]
#: Candidates per base and per kind of operation compared by default (twice as many splits).
PER_KIND = 8


# ── records ─────────────────────────────────────────────────────────────────────────────────
def sampled_records(name: str, index: int, episodes: int = 14, length: int = 12) -> List[Episode]:
    """Episodes of the reference model of a base (stand-in values): half start in its initial
    support and half in a random state; three calls in four are applicable and one is any
    well-typed call; some post-states and symbols are replaced. Every third episode is given
    twice, so that records have multiplicities."""
    domain, problem = C.base_model(name)
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    rng = random.Random(C.seed_for(name, "t13:records", index))
    literals = [x for p, d in sorted(g.predicates.items()) if g.is_state_predicate(p)
                for x in g.all_groundings(p, (WILDCARD,) * len(d.param_types))]
    calls = [GroundAction(str(s.name), args) for s in domain.skills
             for args in _tuples([g.by_type[t] for t in s.parameter_types])]

    def state() -> frozenset:
        return frozenset(x for x in literals if rng.random() < 0.3)
    channels = [c.name for c in m.channels]
    out: List[Episode] = []
    for e in range(episodes):
        s = initial = rng.choice(g.initial_support())[0] if e % 2 else state()
        steps = []
        for _ in range(length):
            allowed = [a for a in g.actions if m.applicable(s, a) and not g.is_goal(s)]
            if allowed and rng.random() < 0.75:
                a = rng.choice(allowed)
                options = list(m.step(s, a).items())
                (post, (_, symbols)), _ = rng.choices(options,
                                                      [float(p) for _, p in options])[0]
            else:
                a, post, symbols = rng.choice(calls), s, m.default_symbols()
            if rng.random() < 0.06:
                post = state()
            if rng.random() < 0.06:
                symbols = tuple(rng.choice(c.symbols) for c in m.channels)
            steps.append(Transition(s, a.name, post, observation_text(m.visible(post), symbols,
                                                                      channels)))
            s = post if not g.is_goal(post) or rng.random() < 0.3 else initial
        out += [Episode(initial, tuple(steps))] * (2 if e % 3 == 0 else 1)
    return out


def _tuples(pools: Sequence[Sequence[str]]) -> List[Tuple[str, ...]]:
    out: List[Tuple[str, ...]] = [()]
    for pool in pools:
        out = [t + (x,) for t in out for x in pool]
    return out


# ── the slow side ───────────────────────────────────────────────────────────────────────────
def beta_ratio(a: Fraction, b: Fraction, u: int, v: int) -> Fraction:
    out = Fraction(1)
    for i in range(u):
        out *= (a + i) / (a + b + i)
    for i in range(v):
        out *= (b + i) / (a + b + u + i)
    return out


class Slow:
    """The score of a document, from the fitter's counts and verdicts."""

    def __init__(self, start: Json, doc: Json, evidence: S.Evidence) -> None:
        domain, problem = accept(doc, P.LOAD_STAMP)
        fit = fit_parameters(domain, problem, evidence.episodes, version=ModelVersion(0, "slow"))
        self.exponents = {p.name: (p.successes, p.trials - p.successes) for p in fit.parameters}
        self.unidentified = fit.unidentified
        self.marginal = Fraction(1)
        for p in fit.parameters:
            self.marginal *= beta_ratio(p.prior.a, p.prior.b, *self.exponents[p.name])
        checker = SampleChecker(domain, problem)
        self.contradicted = []
        rows: Dict[str, Dict[int, List[int]]] = {}
        for r, record in enumerate(evidence.records):
            check = (checker.check_transition(record) if isinstance(record, Transition)
                     else checker.check_initial(record))
            if check.kind is not None:
                self.contradicted.append((r, evidence.multiplicity[r], check.kind))
                continue
            for x in check.samples:
                rows.setdefault(x.parameter, {}).setdefault(r, [0, 0])[not x.success] += 1
        self.contradictions = fit.unexplained
        priors = {p.name: (p.prior.a, p.prior.b) for p in domain.parameters}
        self.signatures = sorted(both_ways(priors[n], [(r, u, v) for r, (u, v) in x.items()])
                                 for n, x in rows.items())
        self.weight = self.marginal
        skills = {s["name"]: s for s in doc["domain"]["skills"]}
        for kind, where, *_ in elements(doc) - elements(start):
            if kind == "dependency":
                self.weight /= len(brute_atoms(doc, skills[where.split("/")[0]]))
            elif kind == "effect":
                self.weight /= len(brute_effects(doc, skills[where]))


def both_ways(prior: Tuple[Fraction, Fraction], rows: List[Tuple[int, int, int]]) -> Any:
    """A signature in the form of this module: the smaller of its two orientations."""
    return min((prior, tuple(sorted(rows))),
               (prior[::-1], tuple(sorted((r, v, u) for r, u, v in rows))))


def main_kind(c: K.Candidate) -> str:
    return next(op.NAME for op in c.operations
                if not isinstance(op, (P.AddParameter, P.RemoveParameter)))


def seeded(found: Sequence[K.Candidate], rng: random.Random) -> List[K.Candidate]:
    """A sample of the candidates with every kind of operation in it."""
    if FULL:
        return list(found)
    kinds: Dict[str, List[K.Candidate]] = {}
    for c in found:
        kinds.setdefault(main_kind(c), []).append(c)
    return [c for kind, listed in sorted(kinds.items()) for c in rng.sample(
        listed, min(len(listed), PER_KIND * (2 if kind == "split_case" else 1)))]


class TestFastAgainstSlow(unittest.TestCase):

    def same(self, fast: S.Score, slow: Slow, what: str) -> None:
        self.assertEqual(fast.contradicted_records(), tuple(slow.contradicted), what)
        self.assertEqual(fast.contradictions, slow.contradictions, what)
        self.assertEqual(fast.exponents(), slow.exponents, what)
        self.assertEqual(fast.unidentified, slow.unidentified, what)
        self.assertEqual(fast.marginal_likelihood, slow.marginal, what)
        self.assertEqual(fast.weight, slow.weight, what)
        found = sorted(both_ways((Fraction(*x.prior[:2]), Fraction(*x.prior[2:])),
                                 list(x.exponents())) for x in fast.signatures())
        self.assertEqual(found, slow.signatures, what)

    def test_gate_item_1(self) -> None:
        """On G0 to G3 and the door models, at the start model and three patches away from it."""
        for name in BASES:
            doc = C.base_document(name)
            start = S.start_model(doc)
            evidence = S.Evidence(start, sampled_records(name, 0))
            lineage = P.open_lineage(doc)
            rng = random.Random(C.seed_for(name, "t13:score", 0))
            for step in range(2):
                scorer = S.Scorer(start, evidence, lineage)
                self.same(scorer.current, Slow(doc, lineage.document(), evidence), name)
                self.assertGreater(scorer.current.contradictions, 10)
                self.assertGreater(scorer.current.steps, 40)
                listed = list(K.candidates(lineage))
                for c in seeded(listed, rng):
                    after = P.apply(lineage, c.operations).document()
                    self.same(scorer.score(c.operations), Slow(doc, after, evidence),
                              f"{name}: {c.key}")
                splits = [c for c in listed if main_kind(c) == "split_case" and c.adds]
                lineage = commit(lineage, rng.choice(splits))
                lineage = commit(lineage, rng.choice([c for c in K.candidates(lineage)
                                                      if main_kind(c) == "add_effect"]))
                lineage = commit(lineage, rng.choice([c for c in K.candidates(lineage)
                                                      if main_kind(c) == "split_case"]))

    def test_the_first_reason_is_the_kind(self) -> None:
        """Every kind of the fitter occurs in the sampled records."""
        kinds = set()
        for name in BASES:
            doc = C.base_document(name)
            start = S.start_model(doc)
            kinds |= set(S.score_document(start, S.Evidence(start, sampled_records(name, 0)),
                                          doc).contradicted_by_kind())
        self.assertEqual(kinds, set(S.KINDS))


# ── a small model, by hand ──────────────────────────────────────────────────────────────────
def lit(name: str, *args: str) -> Json:
    return {"name": name, "args": list(args)}


def atom(name: str, *args: str, positive: bool = True) -> Json:
    return {"literal": lit(name, *args), "positive": positive}


def one(label: str) -> Json:
    return {"deterministic": label}


def two(p: str, then: str, else_: str) -> Json:
    return {"bernoulli": {"p": {"parameter": p}, "then": then, "else": else_}}


def toy(cases: Sequence[Tuple[List[Json], Json]], signal: Sequence[Tuple[List[Json], Json]] = (),
        parameters: Mapping[str, Sequence[str]] = {"p": ("1", "1"), "q": ("1", "1")},
        prior: str = "q") -> Json:
    """`Press(x)` on two items: the outcome `up` lights the item, `down` does nothing; `soft` is
    hidden; the channel `signal` says `lo` or `hi`."""
    skill: Json = {
        "name": "Press", "parameters": ["x"], "parameter_types": ["item"], "preconditions": [],
        "effects": [], "outcome_label": "up",
        "outcomes": [{"label": "up", "effects": [{"predicate": lit("lit", "x"),
                                                  "positive": True}]},
                     {"label": "down", "effects": []}],
        "outcome_cases": [{"when": w, "distribution": d} for w, d in cases]}
    if signal:
        skill["observation_cases"] = {"signal": [{"when": w, "distribution": d}
                                                 for w, d in signal]}
    base = C.base_document("G0")["domain"]
    return {
        "domain": {
            "name": "toy", "model_version": base["model_version"], "types": ["item"],
            "predicates": [{"name": "lit", "param_types": ["item"], "fluent": True},
                           {"name": "soft", "param_types": ["item"], "fluent": True,
                            "observable": False}],
            "skills": [skill], "constants": [{"name": n, "type": "item"} for n in ("i", "j")],
            "parameters": [{"name": n, "prior": {"beta": list(b)}}
                           for n, b in parameters.items()],
            "observation_channels": [{"name": "signal", "symbols": ["lo", "hi"]}],
            "provenance": base["provenance"]},
        "problem": {"name": "toy-task", "domain": "toy", "objects": [], "init": [],
                    "hidden_prior": [{"literal": lit("soft", "i"), "p": {"parameter": prior}}],
                    "goal": [lit("lit", "i"), lit("lit", "j")],
                    "rewards": {"step": "0", "goal": "1", "skills": {}}, "discount": "9/10"}}


SOFT = frozenset({("soft", ("i",))})
FIRM: frozenset = frozenset()
LIT = ("lit", ("i",))


def press(pre: frozenset, up: bool, symbol: str = "lo") -> Transition:
    """`Press(i)` from `pre`."""
    post = pre | {LIT} if up else pre
    seen = " ".join(sorted(literal_text(x) for x in post if x[0] == "lit")) or "{}"
    return Transition(pre, "Press(i)", post, f"{seen} | signal={symbol}")


def scored(doc: Json, steps: Sequence[Transition], initial: frozenset = FIRM) -> S.Score:
    start = S.start_model(doc)
    return S.score_document(start, S.Evidence(start, [Episode(initial, tuple(steps))]), doc)


class TestByHand(unittest.TestCase):

    def test_pooling_over_sites_and_label_orders(self) -> None:
        """`p` in a case (up first), in another (down first), in the channel (hi first) and in
        the hidden prior: one variable, its exponents add."""
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], two("p", "down", "up"))],
                  [([], two("p", "hi", "lo"))], {"p": ("1/2", "1")}, prior="p")
        steps = [press(SOFT, True, "hi")] * 2 + [press(SOFT, False, "lo"),
                                                 press(FIRM, False, "hi"),
                                                 press(FIRM, True, "lo")]
        s = scored(doc, steps, SOFT)
        # outcomes: 2 + 0 successes on soft, 0 + 1 on soft; firm: down is a success (1), up not (1)
        # channel: hi 3, lo 2; prior: soft holds, 1 success
        self.assertEqual(s.exponents(), {"p": (2 + 1 + 3 + 1, 1 + 1 + 2)})
        self.assertEqual(s.marginal_likelihood, beta_ratio(Fraction(1, 2), Fraction(1), 7, 4))
        self.assertEqual(S.beta_ratio(BetaPrior(Fraction(1, 2), Fraction(1)), 7, 4),
                         s.marginal_likelihood)
        self.assertEqual(s.contradictions, 0)
        signature, = s.signatures()
        rows = dict((r, (u, v)) for r, u, v in signature.exponents())
        # the smaller way round is the reversed one: Beta(1, 1/2) for 1 - p, v before u
        self.assertEqual(signature.prior, (1, 1, 1, 2))
        by_record = {s.evidence.records[r]: e for r, e in rows.items()}
        self.assertEqual(by_record, {SOFT: (0, 1), steps[0]: (0, 2), steps[2]: (2, 0),
                                     steps[3]: (0, 2), steps[4]: (2, 0)})

    def test_an_unidentified_outcome_adds_no_trial(self) -> None:
        """The item is lit already: both labels give the state. The channel still counts."""
        doc = toy([([], two("p", "up", "down"))], [([], two("q", "hi", "lo"))])
        s = scored(doc, [press(frozenset({LIT}), True, "hi"), press(FIRM, True, "lo")])
        self.assertEqual(s.unidentified, 1)
        self.assertEqual(s.exponents(), {"p": (1, 0), "q": (1, 2)})    # q: the prior, not soft

    def test_a_parameter_without_a_trial(self) -> None:
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], one("up"))])
        s = scored(doc, [press(FIRM, True)])
        self.assertEqual(s.exponents()["p"], (0, 0))
        self.assertEqual(s.marginal_likelihood, Fraction(1, 2))          # q alone: one failure
        self.assertEqual(len(s.signatures()), 1)

    def test_merge_ratio(self) -> None:
        """Decision 3's ratio for two sides (k1, n1), (k0, n0): B(5, 5) / B(3, 3)^2 = 900/630
        above 1; B(5, 5) / B(5, 1)^2 = 25/630 below 1; 1 when a side has no trial."""
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], two("r", "up", "down"))],
                  parameters={"p": ("1", "1"), "q": ("1", "1"), "r": ("1", "1")})
        start = S.start_model(doc)
        for (k1, n1), (k0, n0), ratio in (((2, 4), (2, 4), Fraction(10, 7)),
                                          ((4, 4), (0, 4), Fraction(5, 126)),
                                          ((0, 0), (3, 4), Fraction(1))):
            steps = [press(SOFT, i < k1) for i in range(n1)] + [press(FIRM, i < k0)
                                                               for i in range(n0)]
            evidence = S.Evidence(start, [Episode(FIRM, tuple(steps))])
            lineage = P.open_lineage(doc)
            scorer = S.Scorer(start, evidence, lineage)
            merge = next(c for c in K.candidates(lineage)
                         if main_kind(c) == "remove_case" and c.case == "Press/outcome#0")
            merged = scorer.score(merge.operations)
            self.assertEqual(merged.weight / scorer.current.weight, ratio)
            self.assertEqual(S.better(merged, scorer.current), ratio > 1)
            self.assertFalse(S.better(merged, scorer.current, 19))
            self.assertEqual(S.weight_order(merged, scorer.current),
                             (ratio > 1) - (ratio < 1))

    def test_one_label_against_two(self) -> None:
        """The isolated comparison: n + 1 on n records that show the one label. At n = 18 the
        ratio is 19 exactly, and 19 is not better than 19 times 1."""
        doc = toy([([], two("p", "up", "down"))])
        start = S.start_model(doc)
        change = (P.SetDistribution("Press/outcome", "Press/outcome#0", Deterministic("up")),
                  P.RemoveParameter("p"))
        for n in (1, 7, 18, 19, 5000):
            evidence = S.Evidence(start, [Episode(FIRM, (press(FIRM, True),) * n)])
            scorer = S.Scorer(start, evidence, P.open_lineage(doc))
            single = scorer.score(change)
            self.assertEqual(single.weight / scorer.current.weight, n + 1)
            self.assertTrue(S.better(single, scorer.current))
            self.assertEqual(S.better(single, scorer.current, 19), n > 18)
        evidence = S.Evidence(start, [Episode(FIRM, (press(FIRM, True), press(FIRM, False)))])
        scorer = S.Scorer(start, evidence, P.open_lineage(doc))
        self.assertEqual(scorer.score(change).contradicted_by_kind().keys(), {"no_outcome"})
        self.assertTrue(S.better(scorer.current, scorer.score(change), 19))

    def test_a_contradicted_record_leaves_every_site(self) -> None:
        """Its outcome and its parameter are fine and its symbol is impossible: `p` keeps the
        exponents of the good record only."""
        doc = toy([([], two("p", "up", "down"))], [([], one("lo"))])
        s = scored(doc, [press(FIRM, True, "lo"), press(FIRM, True, "hi"),
                         press(FIRM, False, "hi"), press(FIRM, False, "hi")])
        self.assertEqual(s.exponents()["p"], (1, 0))
        self.assertEqual((s.contradictions, s.steps), (3, 1))
        self.assertEqual({kind for _, _, kind in s.contradicted_records()}, {"no_observation"})
        self.assertEqual(sorted(n for _, n, _ in s.contradicted_records()), [1, 2])

    def test_a_contradicted_initial_state(self) -> None:
        """A lit item at reset is outside the support: no exponent for the hidden prior."""
        s = scored(toy([([], two("p", "up", "down"))]), [], frozenset({LIT}))
        self.assertEqual((s.exponents()["q"], s.contradictions), ((0, 0), 1))
        self.assertEqual(s.contradicted_by_kind().keys(), {"initial_state"})

    def test_the_structure_prior(self) -> None:
        """An atom costs the skill's atoms once, however many cases test it; an effect its
        (outcome, sign, literal) triples; an element of the start model nothing, also when it
        comes back."""
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], one("up"))])
        start = S.start_model(doc)
        # lit and soft over x, i, j; x = i, x = j; two outcomes, two signs, six literals
        self.assertEqual((start.atoms, start.effects), ({"Press": 8}, {"Press": 24}))
        evidence = S.Evidence(start, [Episode(FIRM, (press(FIRM, True),))])
        node, new = "Press/outcome", LiftedLiteral(Predicate("lit", ("j",)))
        lineage = P.open_lineage(doc)

        def go(*ops: P.Operation) -> S.Score:
            nonlocal lineage
            found = S.Scorer(start, evidence, lineage).score(ops)
            lineage = commit(lineage, K.Candidate(ops))
            again = S.Scorer(start, evidence, lineage).current
            self.assertEqual((again.cost, again.weight), (found.cost, found.weight))
            return found
        first, last = lineage.ids(node)
        self.assertEqual(go(P.NarrowCase(node, first, new)).cost, 8)
        self.assertEqual(go(P.SplitCase(node, last, LiftedLiteral(new.predicate, False),
                                        Deterministic("down"))).cost, 8)
        self.assertEqual(go(P.AddEffect("Press", "down", False, new.predicate)).cost, 8 * 24)
        self.assertEqual(go(P.WidenCase(node, first, new)).cost, 8 * 24)
        self.assertEqual(go(P.RemoveCase(node, lineage.ids(node)[1])).cost, 24)
        self.assertEqual(go(P.RemoveEffect("Press", "down", False, new.predicate)).cost, 1)
        gone = LiftedLiteral(Predicate("soft", ("x",)))
        self.assertEqual(go(P.WidenCase(node, first, gone)).cost, 1)
        self.assertEqual(go(P.NarrowCase(node, first, gone)).cost, 1)

    def test_a_static_precondition(self) -> None:
        """A call whose static precondition fails is a call of the interface and no action of the
        model: contradicted, and explained once the precondition is removed."""
        doc = C.base_document("wedge")
        start = S.start_model(doc)
        domain, problem = accept(doc, P.LOAD_STAMP)
        g = Grounding(domain, problem)
        g.actions += (GroundAction("Goto", ("A", "goal")),)
        m = ReferenceModel(g)
        pre = g.initial_support()[0][0]
        (post, (seen, symbols)), = m.step(pre, g.actions[0])
        away = GroundAction("Goto", ("A", "goal"))
        post = m.apply(pre, away, "arrived")
        t = Transition(pre, away.name, post, observation_text(m.visible(post), symbols,
                                                              [c.name for c in m.channels]))
        scorer = S.Scorer(start, S.Evidence(start, [Episode(pre, (t,))]), P.open_lineage(doc))
        self.assertEqual(scorer.current.contradicted_by_kind().keys(), {"unknown_action"})
        removed = scorer.score((P.RemovePrecondition("Goto", True, Predicate("handle",
                                                                             ("place",))),))
        self.assertEqual(removed.contradictions, 0)


class TestRecordedFixes(unittest.TestCase):

    def test_a_merge_scores_as_its_document(self) -> None:
        """`candidates` gives a removal in the place of every merge; the scorer takes both."""
        for name in BASES:
            doc = C.base_document(name)
            start = S.start_model(doc)
            evidence = S.Evidence(start, sampled_records(name, 3))
            lineage = P.open_lineage(doc)
            scorer = S.Scorer(start, evidence, lineage)
            merged = 0
            for node, _, _, cases in lists_of(doc):
                ids = lineage.ids(node)
                for i in range(len(ids) - 1):
                    ops = (P.MergeCases(node, ids[i + 1], ids[i]),)
                    try:
                        after = P.apply(lineage, ops).document()
                    except P.PatchRefused:
                        continue
                    slow = Slow(doc, after, evidence)
                    fast = scorer.score(ops)
                    self.assertEqual((fast.exponents(), fast.contradicted_records(), fast.weight),
                                     (slow.exponents, tuple(slow.contradicted), slow.weight))
                    merged += 1
            self.assertGreater(merged, 0, name)

    def test_an_undeclared_parameter(self) -> None:
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], one("up"))])
        start = S.start_model(doc)
        lineage = P.open_lineage(doc)
        scorer = S.Scorer(start, S.Evidence(start, []), lineage)
        node = "Press/outcome"
        first, last = lineage.ids(node)
        other = Bernoulli("other", "up", "down")
        new = P.AddParameter("other", K.NEW_PRIOR)
        soft = LiftedLiteral(Predicate("soft", ("i",)))
        scorer.score((new, P.SetDistribution(node, last, other)))
        for ops in ((P.SetDistribution(node, last, other),),
                    (P.SplitCase(node, last, soft, other),),
                    (P.SetDistribution(node, last, Bernoulli("p", "up", "down")),
                     P.RemoveParameter("p")),
                    (P.NarrowCase(node, first, soft), P.RemoveParameter("p")),
                    (P.NarrowCase(node, first, soft), P.RemoveParameter("other")),
                    (P.AddParameter("p", K.NEW_PRIOR), P.NarrowCase(node, first, soft))):
            with self.assertRaises(S.UnsupportedPatch):
                scorer.score(ops)

    def test_a_prior_too_small_for_a_float(self) -> None:
        """Beta(a, 1) with a = 10^-400, which is 0 as a float: the logarithms do not decide, the
        rationals do."""
        tiny = "1/1" + "0" * 400
        doc = toy([([], two("p", "up", "down"))], parameters={"p": (tiny, "1"),
                                                              "q": ("1", "1")})
        start = S.start_model(doc)
        evidence = S.Evidence(start, [Episode(FIRM, (press(FIRM, True), press(FIRM, False)))])
        lineage = P.open_lineage(doc)
        scorer = S.Scorer(start, evidence, lineage)
        fresh = scorer.score((P.AddParameter("n", K.NEW_PRIOR), P.SetDistribution(
            "Press/outcome", lineage.ids("Press/outcome")[0], Bernoulli("n", "up", "down")),
                              P.RemoveParameter("p")))
        self.assertEqual(fresh.marginal_likelihood, Fraction(1, 12))
        self.assertIsNone(S.float_order(fresh, scorer.current))
        self.assertTrue(S.better(fresh, scorer.current, 19))
        self.assertFalse(S.better(scorer.current, fresh))

    def test_no_result_depends_on_the_hash_seed(self) -> None:
        """The candidates, the records, the scores and the order between them, on G1, in fresh
        interpreters."""
        code = (
            "import hashlib\n"
            "from pomdp import candidates as K, patch as P, score as S\n"
            "from tests import t12_corpus as C\n"
            "from tests.test_t13_score import sampled_records\n"
            "doc = C.base_document('G1')\n"
            "start = S.start_model(doc)\n"
            "evidence = S.Evidence(start, sampled_records('G1', 0))\n"
            "lineage = P.open_lineage(doc)\n"
            "scorer = S.Scorer(start, evidence, lineage)\n"
            "found = list(K.candidates(lineage))\n"
            "scores = [scorer.score(c.operations) for c in found]\n"
            "text = [(c.key, x.contradicted, x.log_weight(), x.signatures(), S.bic_score(x),\n"
            "         S.weight_order(x, y), S.weight_order(x, y, 19))\n"
            "        for c, x, y in zip(found, scores, scores[1:])]\n"
            "print(hashlib.sha256(repr(text).encode()).hexdigest())\n")
        found = [subprocess.run([sys.executable, "-B", "-c", code], cwd=C.ROOT, text=True,
                                env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                capture_output=True).stdout for seed in ("0", "1", "77")]
        self.assertEqual(len(found[0].strip()), 64)
        self.assertEqual(len(set(found)), 1)


# ── the order ───────────────────────────────────────────────────────────────────────────────
def with_cost(x: S.Score, cost: int) -> S.Score:
    """`x` with another structure prior."""
    made = copy.copy(x)
    made.cost = cost
    return made


class TestOrder(unittest.TestCase):

    def setUp(self) -> None:
        doc = C.base_document("wedge")
        self.start = S.start_model(doc)
        self.lineage = P.open_lineage(doc)
        evidence = S.Evidence(self.start, sampled_records("wedge", 1))
        self.scorer = S.Scorer(self.start, evidence, self.lineage)

    def test_the_two_ways_agree(self) -> None:
        """On seeded pairs of candidates: the logarithms leave the exact ties to the rational
        comparison, and where they decide they give its sign."""
        rng = random.Random(C.seed_for("wedge", "t13:order", 0))
        scores = [self.scorer.score(c.operations) for c in rng.sample(
            list(K.candidates(self.lineage)), 4000 if FULL else 700)]
        ties = decided = 0
        for x, y in zip(scores, [self.scorer.current, *scores]):
            for c in S.FACTORS:
                exact = (x.weight > c * y.weight) - (x.weight < c * y.weight)
                self.assertEqual(S.exact_order(x, y, c), exact)
                self.assertEqual(S.weight_order(x, y, c), exact)
                quick = S.float_order(x, y, c)
                if exact == 0:
                    ties += 1
                    self.assertIsNone(quick)
                elif quick is not None:
                    decided += 1
                    self.assertEqual(quick, exact)
        self.assertGreater(ties, 10)
        self.assertGreater(decided, 500)

    def test_near_ties_fall_back(self) -> None:
        """Weights that differ by one part in 10^15 (and by the factor 19 and one part in
        10^15): the logarithms do not decide, the rationals do."""
        x, big = self.scorer.current, 10 ** 15
        for c in S.FACTORS:
            for d, sign in ((-1, 1), (0, 0), (1, -1)):
                near, far = with_cost(x, big + d), with_cost(x, c * big)
                self.assertIsNone(S.float_order(near, far, c))
                self.assertEqual(S.weight_order(near, far, c), sign)
                self.assertEqual(S.better(near, far, c), sign > 0)
        self.assertEqual(S.float_order(with_cost(x, 1), with_cost(x, 2)), 1)

    def test_contradicted_records_come_first(self) -> None:
        """Fewer contradicted records win against any weight."""
        x = self.scorer.current
        for c in K.candidates(self.lineage):
            y = self.scorer.score(c.operations)
            if y.contradictions > x.contradictions and S.weight_order(y, x) > 0:
                self.assertFalse(S.better(y, x))
                self.assertTrue(S.better(x, y, 19))
                return
        self.fail("no candidate with more contradicted records and a larger weight")

    def test_refused_comparisons(self) -> None:
        other = S.Scorer(self.start, S.Evidence(self.start, sampled_records("wedge", 2)),
                         self.lineage).current
        with self.assertRaises(S.ScoreError):
            S.better(self.scorer.current, other)
        with self.assertRaises(ValueError):
            S.better(self.scorer.current, self.scorer.current, 2)

    def test_evidence_equivalence(self) -> None:
        """A renamed parameter and a reversed pair are the same family on every record; another
        distribution is not."""
        node = "Inspect/observation/indicator"
        case, last = self.lineage.ids(node)
        names = "shows_jam", "shows_free"

        def scored(*ops: P.Operation) -> S.Score:
            return self.scorer.score(ops)
        new = P.AddParameter("learned_1", K.NEW_PRIOR)
        x = scored(new, P.SetDistribution(node, case, Bernoulli("learned_1", *names)))
        y = scored(new, P.SetDistribution(node, case, Bernoulli("learned_1", *names[::-1])))
        z = scored(new, P.SetDistribution(node, last, Bernoulli("learned_1", *names)))
        self.assertGreater(min(x.exponents()["learned_1"]), 0)
        self.assertNotEqual(x.exponents(), y.exponents())
        self.assertTrue(S.evidence_equivalent(x, y))
        self.assertEqual(x.weight, y.weight)
        # untying either of the two cases leaves the same two groups of records
        self.assertTrue(S.evidence_equivalent(x, z))
        self.assertFalse(S.evidence_equivalent(x, self.scorer.current))


class TestBaselineScores(unittest.TestCase):

    def test_by_hand(self) -> None:
        """Three of four up; one step contradicted; `q` has the initial state alone (0 ln 0)."""
        doc = toy([([], two("p", "up", "down"))], [([], one("lo"))])
        s = scored(doc, [press(FIRM, True)] * 3 + [press(FIRM, False), press(FIRM, True, "hi")])
        by_hand = 3 * math.log(3 / 4) + math.log(1 / 4)
        self.assertAlmostEqual(S.maximum_log_likelihood(s), by_hand, places=12)
        self.assertEqual(S.likelihood_score(s), round(by_hand, 6))
        self.assertEqual((s.declared, s.steps), (2, 4))
        self.assertEqual(S.bic_score(s), round(by_hand - math.log(4), 6))
        self.assertEqual(S.bic_score(s), selection_score(by_hand, 2, 4))

    def test_no_penalty_without_steps_and_declared_parameters(self) -> None:
        doc = toy([([], two("p", "up", "down"))])
        for steps in ([], [press(FIRM, True)]):
            self.assertEqual(S.bic_score(scored(doc, steps)), 0.0)
        start = S.start_model(doc)
        scorer = S.Scorer(start, S.Evidence(start, [Episode(FIRM, (press(FIRM, True),) * 9)]),
                          P.open_lineage(doc))
        single = scorer.score((P.SetDistribution("Press/outcome", "Press/outcome#0",
                                                 Deterministic("up")), P.RemoveParameter("p")))
        self.assertEqual((scorer.current.declared, single.declared), (2, 1))
        self.assertEqual(S.bic_score(single), round(-math.log(9) / 2, 6))


# ── the evidence and the refusals ───────────────────────────────────────────────────────────
class TestEvidence(unittest.TestCase):

    def setUp(self) -> None:
        self.doc = C.base_document("G3")
        self.start = S.start_model(self.doc)
        self.episodes = sampled_records("G3", 0)

    def attempts(self, refused: bool) -> List[Episode]:
        return [S.AttemptEpisode(e.initial, e.transitions, tuple((t.action,)
                                                                 for t in e.transitions),
                                 (refused,) * len(e.transitions)) for e in self.episodes]

    def test_what_an_attempt_holds(self) -> None:
        """Decision 1: the offered calls and one flag, and nothing else of the backend."""
        self.assertEqual({f.name for f in dataclasses.fields(S.AttemptEpisode)},
                         {"initial", "transitions", "offered", "refused"})
        self.assertEqual({f.name for f in dataclasses.fields(Transition)},
                         {"pre", "action", "post", "observation"})
        e = self.episodes[0]
        n = len(e.transitions)
        for offered, refused in ((((),) * (n - 1), (False,) * n), (((),) * n, (False,) * (n + 1)),
                                 (((),) * n, ("a failure",) * n)):
            with self.assertRaises(ValueError):
                S.AttemptEpisode(e.initial, e.transitions, offered, refused)  # type: ignore

    def test_the_flag_and_the_offers_enter_no_likelihood(self) -> None:
        plain = S.score_document(self.start, S.Evidence(self.start, self.episodes), self.doc)
        for flag in (True, False):
            evidence = S.Evidence(self.start, self.attempts(flag))
            found = S.score_document(self.start, evidence, self.doc)
            self.assertEqual((found.weight, found.contradicted, found.exponents()),
                             (plain.weight, plain.contradicted, plain.exponents()))
            self.assertEqual(evidence.episodes[0].refused[0], flag)         # type: ignore

    def test_equal_records_are_one_with_a_multiplicity(self) -> None:
        evidence = S.Evidence(self.start, self.episodes)
        steps = [t for e in self.episodes for t in e.transitions]
        self.assertEqual(len(evidence.records),
                         len(set(steps)) + len({e.initial for e in self.episodes}))
        self.assertEqual(sum(evidence.multiplicity), len(steps) + len(self.episodes))
        self.assertGreater(max(evidence.multiplicity), 1)
        for r, record in enumerate(evidence.records):
            count = (steps.count(record) if isinstance(record, Transition)
                     else sum(e.initial == record for e in self.episodes))
            self.assertEqual(evidence.multiplicity[r], count)
            self.assertEqual(evidence.weight(1 << r), count)

    def test_the_order_of_the_episodes_does_not_matter(self) -> None:
        shuffled = list(self.episodes)
        random.Random(3).shuffle(shuffled)
        x, y = (S.Evidence(self.start, e) for e in (self.episodes, shuffled))
        self.assertEqual((x.records, x.multiplicity), (y.records, y.multiplicity))

    def refused(self, kind: str, episode: Episode, step: Any) -> None:
        with self.assertRaises(S.RecordRefused) as caught:
            S.Evidence(self.start, [self.episodes[0], episode])
        self.assertEqual((caught.exception.kind, caught.exception.episode, caught.exception.step),
                         (kind, 1, step))

    def test_records_of_another_interface(self) -> None:
        s = frozenset({("fen", ("kib1",))})
        good = Transition(s, "Nudge(kib2)", s, "fen(kib1) | signal=hush")
        S.Evidence(self.start, [Episode(s, (good,))])
        change = dataclasses.replace
        for action in ("Shove(kib2)", "Nudge(mor1)", "Nudge(kib1,kib2)", "Nudge"):
            self.refused("unknown_action", Episode(s, (good, change(good, action=action))), 1)
        for state in (frozenset({("fen", ("kib9",))}), frozenset({("fen", ("mor1",))}),
                      frozenset({("rask", ("kib1",))}), frozenset({("lum", ("kib1", "kib2"))})):
            self.refused("unknown_literal", Episode(state, ()), None)
            self.refused("unknown_literal", Episode(s, (change(good, pre=state),)), 0)
            self.refused("unknown_literal", Episode(s, (change(good, post=state),)), 0)
        for name in ("fen(kib1) | signal=loud", "fen(kib2) | signal=hush", "fen(kib1)", ""):
            self.refused("unknown_observation", Episode(s, (change(good, observation=name),)), 0)
        self.refused("unknown_action", S.AttemptEpisode(s, (good,), (("Shove(kib1)",),), (True,)),
                     0)

    def test_another_interface(self) -> None:
        other = S.start_model(C.base_document("G2"))
        with self.assertRaises(S.InterfaceMismatch):
            S.Scorer(other, S.Evidence(self.start, []), P.open_lineage(self.doc))
        with self.assertRaises(S.InterfaceMismatch):
            S.Scorer(self.start, S.Evidence(self.start, []),
                     P.open_lineage(C.base_document("G2")))

    def test_no_record(self) -> None:
        s = S.score_document(self.start, S.Evidence(self.start, []), self.doc)
        self.assertEqual((s.weight, s.contradictions, s.signatures()), (1, 0, ()))


class TestGrammar(unittest.TestCase):

    def test_documents_outside_the_grammar(self) -> None:
        def value(d: Json) -> None:
            d["domain"]["parameters"][0]["value"] = "1/2"

        def prior(d: Json) -> None:
            d["domain"]["parameters"][0]["prior"] = {"beta": ["2", "1"]}

        def zero(d: Json) -> None:
            d["domain"]["parameters"][0]["prior"] = {"beta": ["0", "1"]}

        def constant(d: Json) -> None:
            case = next(c for _, _, _, cases in lists_of(d) for c in cases
                        if "bernoulli" in c["distribution"])
            case["distribution"]["bernoulli"]["p"] = {"value": "1/3"}

        def hidden(d: Json) -> None:
            d["problem"]["hidden_prior"][0]["p"] = {"value": "1/3"}

        def equal(d: Json) -> None:
            case = next(c for _, _, _, cases in lists_of(d) for c in cases
                        if "bernoulli" in c["distribution"])
            b = case["distribution"]["bernoulli"]
            b["else"] = b["then"]

        def label(d: Json) -> None:
            d["domain"]["skills"][0]["outcome_cases"][-1]["distribution"] = one("nowhere")
        for change in (value, prior, zero, constant, hidden, equal, label):
            doc = C.base_document("G3")
            S.start_model(doc)
            change(doc)
            with self.subTest(change=change.__name__), self.assertRaises(S.GrammarRefused) as e:
                S.start_model(doc)
            self.assertTrue(e.exception.problems)
        for thing in ({}, {"domain": {}, "problem": {}}, None):
            with self.assertRaises(S.GrammarRefused):
                S.start_model(thing)  # type: ignore[arg-type]

    def test_patches_that_are_no_candidate(self) -> None:
        doc = C.base_document("G0")
        start = S.start_model(doc)
        lineage = P.open_lineage(doc)
        scorer = S.Scorer(start, S.Evidence(start, []), lineage)
        first = lineage.ids("Tweak/outcome")[0]
        for ops in ((), (P.AddParameter("n", K.NEW_PRIOR),),
                    (P.MoveCase("Tweak/outcome", first, 1),),
                    (P.RemoveCase("Tweak/outcome", first),) * 2,
                    (P.RemoveCase("Tweak/outcome", "gone"),),
                    (P.RemoveCase("Nowhere/outcome", first),),
                    (P.RemoveEffect("Tweak", "took", False, Predicate("lum", ("u",))),),
                    (P.AddEffect("Tweak", "took", True, Predicate("lum", ("u",))),),
                    (P.RemovePrecondition("Tweak", True, Predicate("lum", ("u",))),)):
            with self.assertRaises(S.UnsupportedPatch):
                scorer.score(ops)


if __name__ == "__main__":
    unittest.main()
