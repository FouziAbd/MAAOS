"""T13 S3: `pomdp.learn` (ADR T13, decisions 5 to 8) and the exactness of the class criterion (gate
item 3).

The independent sides: `Expanded`, which writes every record's probability as a polynomial and
tries every matching of the parameters and every reversal; `Judge`, which recomputes an element's
report from the documents of its two explanations, record by record; `counted`, which recomputes
the readings of decision 8 attempt by attempt. Development data only.
"""
from __future__ import annotations

import ast
import collections
import dataclasses
import itertools
import json
import math
import os
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pomdp import candidates as K
from pomdp import learn as L
from pomdp import patch as P
from pomdp import score as S
from pomdp.fit import Episode, SampleChecker, Transition
from pomdp.generation import accept
from pomdp.graph import build_graph, dependencies
from pomdp.ground import GroundAction, Grounding, literal_text, resolve
from pomdp.reference import ReferenceModel
from shared.skill_ir import Bernoulli, LiftedLiteral, ParameterEquals, Predicate
from tests import t12_corpus as C
from tests import t13_data as D
from tests.t13_eval import alternatives, compare_families
from tests.t13_injections import R2, removals
from tests.test_t13_candidates import FULL
from tests.test_t13_eval import Polynomial, expanded
from tests.test_t13_score import (
    BASES,
    FIRM,
    LIT,
    SOFT,
    atom,
    one,
    press,
    sampled_records,
    toy,
    two,
)

Json = Dict[str, Any]
NODE, SIGNAL = "Press/outcome", "Press/observation/signal"
SOFT_X = K.DependencyElement(SIGNAL, Predicate("soft", ("x",)))
SOFT_I = K.DependencyElement(SIGNAL, Predicate("soft", ("i",)))


# ── gate item 3: the class criterion ────────────────────────────────────────────────────────
class Expanded:
    """A document on an evidence set, as polynomials: per distinct record its probability as a
    function of the parameters (None when it is 0), from the fitter's per-record samples."""

    def __init__(self, doc: Json, evidence: S.Evidence) -> None:
        domain, problem = accept(doc, P.LOAD_STAMP)
        checker = SampleChecker(domain, problem)
        self.monomials: List[Optional[Tuple[Tuple[str, int, int], ...]]] = []
        for record in evidence.records:
            check = (checker.check_transition(record) if isinstance(record, Transition)
                     else checker.check_initial(record))
            if check.kind is not None:
                self.monomials.append(None)
                continue
            powers: Dict[str, List[int]] = {}
            for x in check.samples:
                powers.setdefault(x.parameter, [0, 0])[not x.success] += 1
            self.monomials.append(tuple((n, u, v) for n, (u, v) in sorted(powers.items())))
        self.tried = sorted({n for m in self.monomials if m for n, _, _ in m})
        self.priors = {p.name: (p.prior.a, p.prior.b) for p in domain.parameters}
        same = {n: (n, False) for n in self.tried}
        self.polynomials: List[Optional[Polynomial]] = [
            None if m is None else expanded(m, same) for m in self.monomials]

    def equivalent(self, other: "Expanded") -> bool:
        """Decision 6's definition, by trying every one-to-one matching and every reversal."""
        if [m is None for m in self.monomials] != [m is None for m in other.monomials] \
                or len(self.tried) != len(other.tried):
            return False
        for order in itertools.permutations(self.tried):
            for ways in itertools.product((False, True), repeat=len(order)):
                rename = {q: (p, w) for q, p, w in zip(other.tried, order, ways)}
                if all(self.priors[p] == (other.priors[q][::-1] if w else other.priors[q])
                       for q, (p, w) in rename.items()) \
                        and all(m is None or expanded(m, rename) == p
                                for m, p in zip(other.monomials, self.polynomials)):
                    return True
        return False


class TestClassCriterion(unittest.TestCase):

    def test_gate_item_3(self) -> None:
        """On pairs of candidate results with at most four parameters that have a trial: pairs the
        signatures call equivalent, pairs with the same marginal likelihood that they do not,
        and any pairs."""
        verdicts: collections.Counter = collections.Counter()
        for name in BASES:
            doc = C.base_document(name)
            start = S.start_model(doc)
            lineage = P.open_lineage(doc)
            for index, (episodes, length) in enumerate(((14, 12), (3, 3))):
                evidence = S.Evidence(start, sampled_records(name, 10 + index, episodes, length))
                scorer = S.Scorer(start, evidence, lineage)
                rng = random.Random(C.seed_for(name, "t13:classes", index))
                listed = list(K.candidates(lineage))
                chosen = rng.sample(listed, min(len(listed), 3000 if FULL else 800))
                scored = [(c, scorer.score(c.operations)) for c in chosen]
                scored = [(c, s) for c, s in scored if len(s.signatures()) <= 4]
                groups: Dict[Any, List[int]] = {}
                for i, (_, s) in enumerate(scored):
                    groups.setdefault((s.contradictions, tuple(sorted(s.terms()))), []).append(i)
                close = [pair for g in groups.values() if len(g) > 1
                         for pair in itertools.combinations(g[:12], 2)]
                pairs = rng.sample(close, min(len(close), 200 if FULL else 24))
                pairs += [tuple(rng.sample(range(len(scored)), 2)) for _ in range(12)
                          if len(scored) > 1]
                documents: Dict[int, Expanded] = {}
                for i, j in pairs:
                    for k in (i, j):
                        if k not in documents:
                            documents[k] = Expanded(P.apply(
                                lineage, scored[k][0].operations).document(), evidence)
                    found = S.evidence_equivalent(scored[i][1], scored[j][1])
                    self.assertEqual(found, documents[i].equivalent(documents[j]),
                                     (name, scored[i][0].key, scored[j][0].key))
                    verdicts[found, (i, j) in close] += 1
        self.assertGreater(verdicts[True, True], 50)
        self.assertGreater(verdicts[False, True], 5)       # the same likelihood by coincidence
        self.assertGreater(verdicts[False, False], 20)

    def test_by_hand(self) -> None:
        """Sharing, reversal and the priors."""
        three = {"p": ("1", "1"), "q": ("1", "1"), "r": ("1", "1"), "h": ("1/2", "1"),
                 "g": ("1", "1/2")}

        def model(soft: Json, firm: Json) -> Json:
            return toy([([atom("soft", "x")], soft), ([], firm)], parameters=three)
        steps = [press(SOFT, True), press(SOFT, False), press(SOFT, True), press(FIRM, True)]
        untied = model(two("p", "up", "down"), two("r", "up", "down"))
        start = S.start_model(untied)
        evidence = S.Evidence(start, [Episode(FIRM, tuple(steps))])
        for name, doc, expected in (
                ("exchanged names", model(two("r", "up", "down"), two("p", "up", "down")), True),
                ("one reversed", model(two("p", "down", "up"), two("r", "up", "down")), True),
                ("both reversed", model(two("p", "down", "up"), two("r", "down", "up")), True),
                ("tied", model(two("p", "up", "down"), two("p", "up", "down")), False),
                ("tied, one reversed", model(two("p", "up", "down"), two("p", "down", "up")),
                 False),
                ("another prior", model(two("h", "up", "down"), two("r", "up", "down")), False),
                ("one label", model(two("p", "up", "down"), one("up")), False)):
            with self.subTest(case=name):
                x, y = (S.score_document(start, evidence, d) for d in (untied, doc))
                self.assertEqual(S.evidence_equivalent(x, y), expected)
                self.assertEqual(Expanded(untied, evidence).equivalent(Expanded(doc, evidence)),
                                 expected)
        a = model(two("h", "up", "down"), one("up"))
        for d, expected in ((model(two("g", "down", "up"), one("up")), True),
                            (model(two("g", "up", "down"), one("up")), False),
                            (model(two("h", "down", "up"), one("up")), False)):
            x, y = (S.score_document(start, evidence, z) for z in (a, d))
            self.assertEqual(S.evidence_equivalent(x, y), expected)
            self.assertEqual(Expanded(a, evidence).equivalent(Expanded(d, evidence)), expected)


# ── the search ──────────────────────────────────────────────────────────────────────────────
def seen(pre: frozenset, symbol: str, item: str = "i", up: bool = False) -> Transition:
    """`Press(item)` from `pre`; nothing changes unless `up`."""
    post = pre | {("lit", (item,))} if up else pre
    text = " ".join(sorted(literal_text(x) for x in post if x[0] == "lit")) or "{}"
    return Transition(pre, f"Press({item})", post, f"{text} | signal={symbol}")


def evidence_of(doc: Json, steps: Sequence[Transition]) -> S.Evidence:
    return S.Evidence(S.start_model(doc), [Episode(FIRM, tuple(steps))])


def watcher(cases: Sequence[Tuple[List[Json], Json]], **more: Any) -> Json:
    """`Press` always fails; the channel's list is given."""
    return toy([([], one("down"))], cases, **more)


class TestSearch(unittest.TestCase):

    def test_it_writes_back_a_removed_dependency(self) -> None:
        """On injections of the generated models at development sizes: the best of a sweep is
        applied, and the final model is the true family."""
        found: collections.Counter = collections.Counter()
        for i in range(12):
            true = C.generated_document(i)
            episodes = D.generated_training(i, 0, 100)
            evidence = S.Evidence(S.start_model(true), episodes)
            for r in removals(true)[0]:
                if r.rule == R2 or not r.changing:
                    continue
                run = L.learn(r.document, evidence, "development", factor=19)
                family = compare_families(true, run.document).family
                found["family" if family else "other"] += 1
                self.assertLessEqual(run.last.contradictions, run.first.contradictions)
                self.assertFalse(run.limit_reached)
                self.check_run(run, r.document)
        self.assertGreater(found["family"], 3 * found["other"])

    def check_run(self, run: L.Learned, document: Json) -> None:
        """The record of a run replays to its document, and each step is an improvement."""
        lineage = P.open_lineage(document)
        self.assertEqual(len(run.sweeps), len(run.steps) + 1)
        for step, entry in zip(run.steps, run.lineage.entries):
            applied = P.apply(lineage, step.patch.operations)
            self.assertEqual((applied.entry, entry.id), (step.entry, step.entry))
            lineage = P.commit(lineage, applied, entry.stamp)
            self.assertEqual((entry.stamp.evidence, entry.stamp.status), ("development",
                                                                          P.COMMITTED))
            self.assertIn("pomdp.learn", entry.stamp.source)
            self.assertIn(f"{step.before.log_weight:.6f}", dict(entry.stamp.validation)["before"])
            self.assertIn(f"{step.after.log_weight:.6f}", dict(entry.stamp.validation)["after"])
            self.assertTrue(step.after.contradictions < step.before.contradictions or (
                step.after.contradictions == step.before.contradictions
                and step.after.log_weight > step.before.log_weight + math.log(run.factor)))
            self.assertIn(step.patch, step.equivalent)
        self.assertEqual(lineage, run.lineage)

    def test_nothing_changes_without_a_better_candidate(self) -> None:
        """Without a record every candidate ties with the model or pays for an element, and an
        exact tie (a renamed parameter) changes nothing; with records that the one-label model
        predicts, nothing is better either."""
        doc = watcher([([], two("p", "hi", "lo"))])
        run = L.learn(doc, evidence_of(doc, []), "none")
        self.assertEqual((run.steps, run.document, run.better_left), ((), doc, False))
        sure = watcher([([], one("lo"))])
        steps = [seen(SOFT, "lo"), seen(FIRM, "lo"), seen(FIRM, "lo", "j")] * 5
        for selection in L.SELECTIONS:
            run = L.learn(sure, evidence_of(sure, steps), "sure", selection=selection)
            self.assertEqual((run.steps, run.document), ((), sure))
        # a tie with records: the candidate that renames `p` has the same weight
        half = [seen(FIRM, "hi"), seen(FIRM, "lo")]
        evidence = evidence_of(doc, half)
        lineage = P.open_lineage(doc)
        scorer = S.Scorer(S.start_model(doc), evidence, lineage)
        ties = [c for c in K.candidates(lineage)
                if S.weight_order(scorer.score(c.operations), scorer.current) == 0]
        self.assertTrue(ties)
        self.assertEqual(L.learn(doc, evidence, "tie").steps, ())

    def test_the_order_of_a_sweep(self) -> None:
        """The first patch against a plain reading of decision 5 with exact weights, for each
        selection and factor."""
        doc = C.base_document("G1")
        start = S.start_model(doc)
        for index in range(2):
            evidence = S.Evidence(start, sampled_records("G1", 20 + index))
            lineage = P.open_lineage(doc)
            scorer = S.Scorer(start, evidence, lineage)
            now = scorer.current
            listed = [(c, scorer.score(c.operations)) for c in K.candidates(lineage)]
            for selection, factor in ((L.MARGINAL, 1), (L.MARGINAL, 19), (L.BIC, 1),
                                      (L.LIKELIHOOD, 1)):
                value = {L.MARGINAL: lambda s: s.weight, L.BIC: S.bic_score,
                         L.LIKELIHOOD: S.likelihood_score}[selection]
                good = [(s.contradictions, -value(s), c.key) for c, s in listed
                        if s.contradictions < now.contradictions
                        or (s.contradictions == now.contradictions
                            and value(s) > factor * value(now))]
                run = L.learn(doc, evidence, "x", factor=factor, selection=selection, limit=1)
                self.assertEqual([s.patch.key for s in run.steps], [min(good)[2]])
                tied = sorted(k for n, v, k in good if (n, v) == min(good)[:2])
                self.assertEqual(run.steps[0].tie and list(run.steps[0].tie.candidates),
                                 tied if len(tied) > 1 else None)

    def test_a_tie_that_is_a_class(self) -> None:
        """`soft(x)` and `soft(i)` select the same records when only `Press(i)` occurs."""
        doc = watcher([([], two("p", "hi", "lo"))])
        run = L.learn(doc, evidence_of(doc, [seen(SOFT, "hi")] * 20
                                       + [seen(FIRM, "lo")] * 14), "x", factor=19)
        tie = run.steps[0].tie
        assert tie is not None
        self.assertTrue(tie.one_class)
        self.assertEqual(run.steps[0].patch.key, tie.candidates[0])
        written = {e for c in run.steps[0].equivalent for e in c.adds}
        self.assertLessEqual({SOFT_X, SOFT_I}, written)

    def test_a_tie_by_coincidence(self) -> None:
        """`hi` with a soft item or with the other item lit, `lo` with neither, as often each: the
        two splits have the same weight and different records."""
        doc = watcher([([], two("p", "hi", "lo"))])
        other = frozenset({("lit", ("j",))})
        steps = [seen(SOFT, "hi"), seen(other, "hi"), seen(FIRM, "lo"), seen(FIRM, "lo")] * 15
        run = L.learn(doc, evidence_of(doc, steps), "x", factor=19, limit=1)
        tie = run.steps[0].tie
        assert tie is not None
        self.assertFalse(tie.one_class)
        atoms = [{json.dumps(json.loads(k)[-1]["atom"], sort_keys=True) for k in group}
                 for group in tie.classes]
        self.assertTrue(any("soft" in a for g in atoms for a in g))
        self.assertTrue(any('"lit"' in a for g in atoms for a in g))

    def test_the_limit(self) -> None:
        """A run that needs two patches, stopped after one; a run of exactly the limit whose last
        sweep finds nothing."""
        true = C.base_document("wedge")
        document = next(r.document for r in removals(true)[0]
                        if r.id == "R3:Enter:arrived:-:at(agent,*)")
        evidence = S.Evidence(S.start_model(true), D.stream(D.DEVELOPMENT, "wedge", 0, 20))
        whole = L.learn(document, evidence, "development", factor=19)
        self.assertEqual(len(whole.steps), 2)
        self.assertEqual((whole.limit_reached, whole.better_left), (False, False))
        cut = L.learn(document, evidence, "development", factor=19, limit=1)
        self.assertEqual((len(cut.steps), cut.limit_reached, cut.better_left), (1, True, True))
        exact = L.learn(document, evidence, "development", factor=19, limit=2)
        self.assertEqual((exact.limit_reached, exact.better_left), (True, False))
        self.assertEqual(exact.lineage, whole.lineage)

    def test_reuse_changes_nothing(self) -> None:
        """One evidence object for many starts, selections and factors, against a fresh one for
        each run; and an evidence set beside its own prefixes."""
        true = C.base_document("G3")
        episodes = D.generated_training(3, 1, 30)
        starts = [r.document for r in removals(true)[0] if r.changing and r.rule != R2][::4]
        shared = {n: S.Evidence(S.start_model(true), episodes[:n]) for n in (10, 30)}
        for doc in starts:
            for selection, factor in ((L.MARGINAL, 1), (L.MARGINAL, 19), (L.BIC, 1),
                                      (L.LIKELIHOOD, 1)):
                for n in (30, 10):
                    a = L.learn(doc, shared[n], "x", factor=factor, selection=selection)
                    b = L.learn(doc, S.Evidence(S.start_model(doc), episodes[:n]), "x",
                                factor=factor, selection=selection)
                    self.assertEqual(a, b)
        run = L.learn(starts[0], shared[10], "x")
        self.assertEqual(L.report(run.start, shared[10], run.lineage),
                         L.report(run.start, S.Evidence(run.start, episodes[:10]), run.lineage))

    def test_inherited_elements_and_contradicted_records(self) -> None:
        """A redundant and a contradictory test of the start model stay and are reported with T12's
        label; what no candidate explains is left with its kind."""
        never = [atom("lit", "j"), atom("lit", "j", positive=False)]
        doc = watcher([(never, one("hi")), ([atom("soft", "x")], one("lo")), ([], one("lo"))])
        stray = dataclasses.replace(seen(FIRM, "lo"), post=SOFT)     # no effect gives it
        evidence = evidence_of(doc, [seen(FIRM, "lo")] * 3 + [stray] * 2)
        run = L.learn(doc, evidence, "x", limit=0)
        self.assertEqual({(L.element_text(i.element), i.label) for i in run.inherited}, {
            (L.element_text(K.DependencyElement(SIGNAL, Predicate("lit", ("j",)))),
             "contradictory"), (L.element_text(SOFT_X), "redundant")})
        self.assertEqual([(n, kind) for _, n, kind in run.contradicted], [(2, "no_outcome")])
        self.assertEqual(run.last.kinds, (("no_outcome", 2),))
        for name in C.FULL_BASES:                          # the labels, against the graph's
            base = C.base_document(name)
            for x in (base, *(r.document for r in removals(base)[0])):
                domain, problem = accept(x, P.LOAD_STAMP)
                graph = build_graph(domain, problem)
                self.assertEqual(
                    {(i.element.node, i.element.atom, i.label)
                     for i in L.inactive_elements(domain)},
                    {(d.node, d.atom, d.inactive) for y in K.decision_lists(domain)
                     for d in dependencies(graph, y.node) if not d.effective})
        domain, problem = accept(doc, P.LOAD_STAMP)
        graph = build_graph(domain, problem)
        self.assertEqual({(i.element.atom, i.label) for i in L.inactive_elements(domain)},
                         {(d.atom, d.inactive) for d in dependencies(graph, SIGNAL)
                          if not d.effective})

    def test_refused_options(self) -> None:
        doc = watcher([([], one("lo"))])
        evidence = evidence_of(doc, [])
        for options in ({"factor": 2}, {"selection": "best"}, {"selection": L.BIC, "factor": 19},
                        {"limit": -1}):
            with self.assertRaises(ValueError):
                L.learn(doc, evidence, "x", **options)
        with self.assertRaises(S.GrammarRefused):
            L.learn({}, evidence, "x")

    def test_no_result_depends_on_the_hash_seed(self) -> None:
        code = (
            "import hashlib\n"
            "from pomdp import learn as L, score as S\n"
            "from tests import t12_corpus as C\n"
            "from tests.test_t13_score import sampled_records\n"
            "doc = C.base_document('G1')\n"
            "start = S.start_model(doc)\n"
            "evidence = S.Evidence(start, sampled_records('G1', 0))\n"
            "run = L.learn(doc, evidence, 'x')\n"
            "report = L.report(start, evidence, run.lineage)\n"
            "text = [run.lineage.text, run.lineage.head, run.steps, run.first, run.last,\n"
            "        run.contradicted, report, L.applicability(start, evidence)]\n"
            "print(hashlib.sha256(repr(text).encode()).hexdigest())\n")
        found = [subprocess.run([sys.executable, "-B", "-c", code], cwd=C.ROOT, text=True,
                                env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                capture_output=True).stdout for seed in ("0", "1", "77")]
        self.assertEqual(len(found[0].strip()), 64)
        self.assertEqual(len(set(found)), 1)


# ── the evidence report ─────────────────────────────────────────────────────────────────────
class Judge:
    """An element's report again, from the two explanations' documents."""

    def __init__(self, start: S.StartModel, evidence: S.Evidence, lineage: P.Lineage) -> None:
        self.start, self.evidence, self.lineage = start, evidence, lineage

    def after(self, patches: Sequence[str]) -> P.Lineage:
        lineage = self.lineage
        for key in patches:
            ops = tuple(P.operation_from_json(op) for op in json.loads(key))
            lineage = P.commit(lineage, P.apply(lineage, ops), P.PatchStamp("v", "judge"))
        return lineage

    @staticmethod
    def best(found: List[Tuple[Tuple[str, ...], S.Score]]) -> Tuple[str, ...]:
        return min((s.contradictions, -s.marginal_likelihood, path) for path, s in found)[2]

    def explanations(self, x: K.Element, node: str) -> Tuple[Any, Any]:
        """The paths of X1 and X0 by the reading of the brief, from the scores alone."""
        def scored(path: Tuple[str, ...]) -> Tuple[Any, S.Scorer, List[K.Candidate]]:
            lineage = self.after(path)
            return (S.Scorer(self.start, self.evidence, lineage), path,
                    list(K.candidates(lineage)))

        def pick(which: Any, keep: Any) -> List[Tuple[Tuple[str, ...], S.Score]]:
            scorer, path, listed = which
            return [((*path, c.key), scorer.score(c.operations)) for c in listed if keep(c)]

        def refit(c: K.Candidate) -> bool:
            return c.node == node and any(isinstance(o, P.SetDistribution) for o in c.operations)
        final = scored(())
        held = x in K.written_elements(accept(self.lineage.document(), P.LOAD_STAMP)[0])
        base = final
        if held:
            gone = pick(final, lambda c: x in c.removes and not c.adds)
            if not gone:
                return None, None
            base = scored(self.best(gone))
        x0 = self.best([(base[1], base[0].current), *pick(base, refit)])
        with_it = pick(base, lambda c: c.adds == (x,) and not c.removes)
        if held:
            with_it += [((), final[0].current), *pick(final, refit)]
        return (self.best(with_it) if with_it else None), x0

    def records(self, x: K.Element, node: str, skill: str, x1: Tuple[str, ...],
                x0: Tuple[str, ...]) -> Tuple[int, ...]:
        """The concerned records per side, one record at a time."""
        domain, problem = accept(self.after(x1).document(), P.LOAD_STAMP)
        checkers = [SampleChecker(domain, problem),
                    SampleChecker(*accept(self.after(x0).document(), P.LOAD_STAMP))]
        g = Grounding(domain, problem)
        m = ReferenceModel(g)
        found = {y.node: y for y in K.decision_lists(domain)}.get(node)
        sides: collections.Counter = collections.Counter()
        for r, t in enumerate(self.evidence.records):
            if not isinstance(t, Transition) or not t.action.startswith(f"{skill}("):
                continue
            if all(c.check_transition(t).kind is not None for c in checkers):
                continue
            action = GroundAction(skill, tuple(t.action[len(skill) + 1:-1].split(",")))
            binding = g.binding(action)
            state = t.pre if found is None or found.channel is None else t.post

            def holds(a: Any) -> bool:
                if isinstance(a, ParameterEquals):
                    return binding[a.parameter] == a.constant
                return g.holds(state, (str(a.name), resolve(a, binding)))

            def select(flip: Any, value: bool) -> Any:
                for own, d in found.cases:                               # type: ignore[union-attr]
                    if all((value if K.unsigned(a) == flip else holds(K.unsigned(a)))
                           == (not isinstance(a, LiftedLiteral) or a.positive) for a in own):
                        return d
                raise AssertionError("no case")

            def silent(labels: Any) -> bool:
                return all(m.apply(t.pre, action, label) == t.post for label in labels)
            n = self.evidence.multiplicity[r]
            if isinstance(x, K.EffectElement):
                if found is None:
                    sides[True] += n
                    continue
                d = select(None, True)
                if x.outcome in d.labels and not (isinstance(d, Bernoulli) and silent(d.labels)):
                    sides[True] += n
                continue
            assert isinstance(x, K.DependencyElement)
            actual = holds(x.atom)
            d, d0 = select(x.atom, actual), select(x.atom, not actual)
            if d == d0:
                continue
            if found is not None and found.channel is None and (
                    silent({*d.labels, *d0.labels})
                    or (isinstance(d, Bernoulli) and silent(d.labels))):
                continue
            sides[actual] += n
        if isinstance(x, K.EffectElement):
            return (sides[True],)
        return sides[True], sides[False]

    def members(self, x: K.Element, x1: Tuple[str, ...]) -> Tuple[K.Element, ...]:
        """The class of x: what a patch writes that gives a model evidence-equivalent to X1, or to
        the final model when that holds x, from every document without x that is one patch away,
        by the documents and the JSON of the patches."""
        lineage, start = self.lineage, self.start
        ways = [S.score_document(start, self.evidence, self.after(x1).document())]

        def written(document: Json) -> Any:
            return K.written_elements(accept(document, P.LOAD_STAMP)[0])
        now = written(lineage.document())
        bases = [lineage]
        if x in now:
            ways.append(S.score_document(start, self.evidence, lineage.document()))
            bases = [self.after((c.key,)) for c in K.candidates(lineage)
                     if any(op["op"] in ("widen_case", "remove_case", "remove_effect")
                            for op in json.loads(c.key))]
            bases = [b for b in bases if x not in written(b.document())]
        found = {x}
        for base in bases:
            scorer = S.Scorer(start, self.evidence, base)
            for c in K.candidates(base):
                score = scorer.score(c.operations)
                if not any(S.evidence_equivalent(score, way) for way in ways):
                    continue
                for op in c.operations:
                    if isinstance(op, (P.SplitCase, P.NarrowCase)):
                        found.add(K.DependencyElement(op.node, K.unsigned(op.atom)))
                    elif isinstance(op, P.AddEffect):
                        found.add(K.EffectElement(op.skill, op.outcome, op.positive, op.literal))
        return tuple(sorted(found, key=L.element_text))

    def label(self, x: L.ElementReport) -> Tuple[str, int]:
        """Decision 7's label with exact ratios, "not distinguishable" apart, and the price."""
        start = self.start
        price = 1
        if x.element not in start.elements:
            price = (start.effects[x.element.skill] if isinstance(x.element, K.EffectElement)
                     else start.atoms[x.element.node.split("/")[0]])   # type: ignore[union-attr]
        assert x.with_it and x.without_it and x.records is not None
        x1, x0 = (S.score_document(start, self.evidence, self.after(e.patches).document())
                  for e in (x.with_it, x.without_it))
        if not all(x.records):
            return L.NOT_ENOUGH, price
        if x1.contradictions != x0.contradictions:
            return ((L.SUPPORTED if x1.contradictions < x0.contradictions else L.NOT_SUPPORTED),
                    price)
        if x1.contradicted != x0.contradicted:
            return L.NOT_ENOUGH, price
        ratio = x1.marginal_likelihood / x0.marginal_likelihood
        return (L.NOT_SUPPORTED if ratio <= Fraction(1, 19) else
                L.SUPPORTED if ratio >= 19 * price else L.NOT_ENOUGH), price


def element_tuple(x: K.Element) -> Tuple[str, ...]:
    """A dependency in the form of `tests.t13_eval`."""
    assert isinstance(x, K.DependencyElement)
    a = x.atom
    return ("dependency", x.node, f"{a.parameter}={a.constant}" if isinstance(a, ParameterEquals)
            else literal_text((str(a.name), a.args)))


def place(x: K.Element) -> Tuple[str, str]:
    node = x.node if isinstance(x, K.DependencyElement) else f"{x.skill}/outcome"
    return node, node.split("/")[0]


class TestReport(unittest.TestCase):

    def test_against_the_documents(self) -> None:
        """Every element of G1, and a sample of G0, G3 and Jam, on the final model of a run from an
        injection."""
        labels: collections.Counter = collections.Counter()
        for name, size in (("G1", 0), ("G0", 30), ("G3", 30), ("jam", 14)):
            true = C.base_document(name)
            document = next(r.document for r in removals(true)[0] if r.changing)
            start = S.start_model(document)
            episodes = (D.stream(D.DEVELOPMENT, "jam", 4, 20) if name == "jam"
                        else D.generated_training(int(name[1:]), 5, 30))
            evidence = S.Evidence(start, episodes)
            run = L.learn(document, evidence, "x")
            report = L.report(start, evidence, run.lineage)
            judge = Judge(start, evidence, run.lineage)
            rng = random.Random(C.seed_for(name, "t13:report", 0))
            chosen = list(report.elements)
            if size and not FULL:
                chosen = rng.sample(chosen, size) + rng.sample([x for x in chosen if x.held], 4)
            for x in chosen:
                node, skill = place(x.element)
                x1, x0 = judge.explanations(x.element, node)
                self.assertEqual((x.with_it and x.with_it.patches),
                                 x1 if x0 is not None else None, L.element_text(x.element))
                labels[x.label, x.note] += 1
                if x1 is None:
                    self.assertIn(x.note, (L.NO_ADDITION, L.NO_REMOVAL))
                    continue
                assert x.without_it is not None
                self.assertEqual(x.without_it.patches, x0)
                self.assertEqual(x.records, judge.records(x.element, node, skill, x1, x0),
                                 L.element_text(x.element))
                label, price = judge.label(x)
                self.assertEqual(x.price, price)
                members: Tuple[K.Element, ...] = ()
                if label == L.SUPPORTED:
                    members = judge.members(x.element, x1)
                    if len(members) > 1:
                        label = L.NOT_DISTINGUISHABLE
                    else:
                        members = ()
                self.assertEqual((x.label, x.members), (label, members),
                                 L.element_text(x.element))
        self.assertGreater(labels[L.NOT_DISTINGUISHABLE, ""], 0)
        self.assertGreater(min(labels[L.SUPPORTED, ""], labels[L.NOT_SUPPORTED, ""],
                               labels[L.NOT_ENOUGH, L.NO_RECORD],
                               labels[L.NOT_ENOUGH, L.UNDECIDED]), 3)

    def of(self, doc: Json, steps: Sequence[Transition], x: K.Element) -> L.ElementReport:
        """The report of x with `doc` as the start and the final model; its whole entry is checked
        against the documents."""
        start = S.start_model(doc)
        evidence = evidence_of(doc, steps)
        lineage = P.open_lineage(doc)
        report = L.report(start, evidence, lineage)
        self.assertEqual({y.element for y in report.elements}, {
            K.DependencyElement(y.node, a) for y in K.decision_lists(start.domain)
            for a in K.well_typed_atoms(start.domain, start.domain.skill("Press"))}
            | set(K.well_typed_effects(start.domain, start.domain.skill("Press"))))
        found = report.of(x)
        if found.with_it is not None and found.without_it is not None:
            judge = Judge(start, evidence, lineage)
            self.assertEqual(found.records, judge.records(x, *place(x), found.with_it.patches,
                                                          found.without_it.patches))
        return found

    #: `hi` from a soft item, `lo` otherwise; `Press(j)` beside a soft `i` tells x from i.
    SPLIT = [seen(SOFT, "hi"), seen(FIRM, "lo"), seen(SOFT, "lo", "j")] * 20

    def test_supported(self) -> None:
        doc = watcher([([], two("p", "hi", "lo"))])
        x = self.of(doc, self.SPLIT, SOFT_X)
        self.assertEqual((x.label, x.held, x.price, x.members), (L.SUPPORTED, False, 8, ()))
        self.assertEqual(x.records, (20, 40))
        self.assertGreater(x.log_ratio, math.log(19 * 8))
        # the same evidence on the model that holds it: an element of the start model has A = 1
        held = watcher([([atom("soft", "x")], two("p", "hi", "lo")), ([], one("lo"))])
        y = self.of(held, self.SPLIT, SOFT_X)
        self.assertEqual((y.label, y.held, y.inherited, y.price), (L.SUPPORTED, True, True, 1))
        self.assertEqual(y.records, (20, 40))

    def test_not_distinguishable(self) -> None:
        """Only `Press(i)`: `soft(x)` and `soft(i)` are one class; no member is named as found."""
        doc = watcher([([], two("p", "hi", "lo"))])
        steps = [seen(SOFT, "hi"), seen(FIRM, "lo")] * 20
        for element in (SOFT_X, SOFT_I):
            x = self.of(doc, steps, element)
            self.assertEqual((x.label, x.members), (L.NOT_DISTINGUISHABLE, (SOFT_I, SOFT_X)))
        held = watcher([([atom("soft", "i")], one("hi")), ([], one("lo"))])
        x = self.of(held, steps, SOFT_I)
        self.assertEqual((x.label, x.held, x.members), (L.NOT_DISTINGUISHABLE, True,
                                                        (SOFT_I, SOFT_X)))

    def test_a_class_through_the_removal_of_a_case(self) -> None:
        """A learned atom in a case with another one: the best model without it has no such case, so
        its twin is two patches from there and one from the widened model."""
        both = SOFT | {("lit", ("j",))}
        doc = watcher([([atom("lit", "j")], one("hi")), ([], two("p", "hi", "lo"))])
        steps = [seen(both, "hi")] * 30 + [seen(x, y) for y in ("hi", "lo") for x in (
            SOFT, FIRM, frozenset({("lit", ("j",))}))] * 10
        evidence = evidence_of(doc, steps)
        run = L.learn(doc, evidence, "x", factor=19)
        self.assertEqual([s.patch.adds for s in run.steps], [(SOFT_I,)])
        x = L.report(run.start, evidence, run.lineage).of(SOFT_I)
        assert x.without_it is not None
        self.assertIn("remove_case", x.without_it.patches[0])
        self.assertEqual((x.label, x.members), (L.NOT_DISTINGUISHABLE, (SOFT_I, SOFT_X)))

    def test_a_member_the_node_already_tests(self) -> None:
        """`soft(x)` stands in another case: the patch that writes it in the place of `soft(i)` adds
        no element, and it is a member. On Wedge's true document, stream 3, 20 episodes,
        `agent = B` has `agent = A` in its class."""
        doc = watcher([([atom("soft", "x"), atom("lit", "j")], one("hi")),
                       ([atom("soft", "i")], one("lo")), ([], two("p", "hi", "lo"))])
        lit = frozenset({("lit", ("j",))})
        steps = [seen(SOFT | lit, "hi")] * 20 + [seen(SOFT, "lo")] * 20 + [
            seen(FIRM, "hi"), seen(lit, "lo"), seen(FIRM, "lo"), seen(lit, "hi")] * 10
        for x in (SOFT_I, SOFT_X):
            found = self.of(doc, steps, x)
            self.assertEqual((found.label, set(found.members) >= {SOFT_I, SOFT_X}),
                             (L.NOT_DISTINGUISHABLE, True))
        self.assertEqual(self.of(doc, steps, SOFT_I).members, (SOFT_I, SOFT_X))
        true = C.base_document("wedge")
        start = S.start_model(true)
        evidence = S.Evidence(start, D.stream(D.DEVELOPMENT, "wedge", 3, 20))
        node = "Goto/outcome"
        a, b = (K.DependencyElement(node, ParameterEquals("agent", n)) for n in "AB")
        reporter = L._Reporter(start, evidence, P.open_lineage(true))
        self.assertEqual(set(reporter.element(b).members), {a, b, K.DependencyElement(
            node, Predicate("at", ("agent", "handle_right")))})
        self.assertEqual(set(reporter.element(a).members), {a, b, K.DependencyElement(
            node, Predicate("at", ("agent", "handle_left")))})

    def test_every_twin_is_a_member(self) -> None:
        """On final models of development runs: another atom that, written in the place of x in the
        final model, gives an evidence-equivalent model is in the class of x, also when X1 is the
        final model with another distribution. One kind is missed: x alone in a case with a
        conditional case after it (the module docstring says why)."""
        seen_: collections.Counter = collections.Counter()
        for i in range(12, 40, 1 if FULL else 3):
            true = D.generated_model(i).document
            evidence = S.Evidence(S.start_model(true), D.generated_training(i, 3, 100))
            for r in removals(true)[0]:
                if r.rule != "R1" or not r.changing:
                    continue
                run = L.learn(r.document, evidence, "x", factor=19)
                reporter = L._Reporter(run.start, evidence, run.lineage)
                final = S.score_document(run.start, evidence, run.document)
                for e in sorted(reporter.held, key=L.element_text):
                    if not isinstance(e, K.DependencyElement):
                        continue
                    x = reporter.element(e)
                    if x.label not in (L.SUPPORTED, L.NOT_DISTINGUISHABLE):
                        continue
                    assert x.with_it is not None
                    twins = set()
                    for other, document in alternatives(run.document, element_tuple(e)):
                        try:
                            score = S.score_document(run.start, evidence, document)
                        except (S.ScoreError, P.PatchRefused):
                            continue
                        if S.evidence_equivalent(score, final):
                            twins.add(other)
                    missed = twins - {element_tuple(m) for m in x.members}
                    refitted = x.with_it.patches != ()
                    seen_[bool(twins), bool(missed), refitted] += 1
                    cases = reporter.model.lists[e.node].cases
                    alone = [k for k, (own, _) in enumerate(cases)
                             if [K.unsigned(a) for a in own] == [e.atom] and cases[k + 1][0]]
                    self.assertTrue(alone or not missed, (i, r.id, e, missed))
        self.assertGreater(min(seen_[True, False, False], seen_[True, False, True]), 3)
        self.assertLess(seen_[True, True, False] + seen_[True, True, True], 4)

    def test_contradicted_by_the_ratio(self) -> None:
        """Three `hi` in ten on both sides, 2,000 records a side."""
        doc = watcher([([], two("p", "hi", "lo"))])
        steps = [seen(s, "hi" if i % 10 < 3 else "lo") for s in (SOFT, FIRM) for i in range(2000)]
        x = self.of(doc, steps, SOFT_X)
        self.assertEqual((x.label, x.records), (L.NOT_SUPPORTED, (2000, 2000)))
        self.assertLess(x.log_ratio, -math.log(19))
        x = self.of(doc, steps[::200], SOFT_X)
        self.assertEqual((x.label, x.note), (L.NOT_ENOUGH, L.UNDECIDED))

    def test_supported_and_contradicted_by_counts(self) -> None:
        """An effect that every record shows, and one that every record of its outcome lacks:
        stated as counts, without a ratio."""
        doc = toy([([], one("up"))])
        lights = K.EffectElement("Press", "up", True, Predicate("lit", ("x",)))
        other = K.EffectElement("Press", "up", True, Predicate("lit", ("j",)))
        steps = [press(FIRM, True), press(SOFT, True)] * 3
        x = self.of(doc, steps, lights)
        self.assertEqual((x.label, x.log_ratio, x.records), (L.NOT_DISTINGUISHABLE, None, (6,)))
        self.assertIn(K.EffectElement("Press", "up", True, Predicate("lit", ("i",))), x.members)
        assert x.with_it and x.without_it
        self.assertEqual((x.with_it.contradictions, x.without_it.contradictions), (0, 6))
        x = self.of(doc, steps, other)
        self.assertEqual((x.label, x.log_ratio, x.records), (L.NOT_SUPPORTED, None, (6,)))
        assert x.with_it and x.without_it
        self.assertEqual((x.with_it.contradictions, x.without_it.contradictions), (6, 0))
        x = self.of(doc, steps + [dataclasses.replace(
            press(FIRM, True), action="Press(j)", post=frozenset({("lit", ("j",))}),
            observation="lit(j) | signal=lo")], lights)
        self.assertEqual((x.label, x.members), (L.SUPPORTED, ()))

    def test_no_coverage_gives_no_label(self) -> None:
        """Every record on one side. The price of the atom would make its weight a tenth, the ratio
        says nothing, and neither becomes a label."""
        doc = watcher([([], two("p", "hi", "lo"))])
        for steps in ([seen(FIRM, "lo")] * 200, []):
            x = self.of(doc, steps, SOFT_X)
            self.assertEqual((x.label, x.note, x.records), (L.NOT_ENOUGH, L.NO_RECORD,
                                                            (0, len(steps))))
            self.assertEqual(x.price, 8)
        held = watcher([([atom("soft", "x")], two("p", "hi", "lo")), ([], one("lo"))])
        x = self.of(held, [seen(FIRM, "lo")] * 200, SOFT_X)
        self.assertEqual((x.label, x.note, x.records), (L.NOT_ENOUGH, L.NO_RECORD, (0, 200)))

    def test_an_unidentified_outcome_is_not_informative(self) -> None:
        """The item is lit already: `up` and `down` give the same state, on the soft side only."""
        doc = toy([([atom("soft", "x")], two("p", "up", "down")), ([], one("up"))])
        x = K.DependencyElement(NODE, Predicate("soft", ("x",)))
        found = self.of(doc, [press(SOFT | {LIT}, True)] * 9 + [press(FIRM, True)] * 9, x)
        self.assertEqual((found.label, found.note, found.records), (L.NOT_ENOUGH, L.NO_RECORD,
                                                                    (0, 9)))
        found = self.of(doc, [press(SOFT, True)] * 9 + [press(FIRM, True)] * 9, x)
        self.assertEqual(found.records, (9, 9))

    def test_different_contradicted_records(self) -> None:
        """Three steps leave the item soft and three do not: with the effect the one half is
        contradicted, without it the other."""
        doc = toy([([], one("up"))])
        x = K.EffectElement("Press", "up", True, Predicate("soft", ("x",)))
        lit = press(FIRM, True)
        steps = [lit, dataclasses.replace(lit, post=lit.post | SOFT)] * 3
        doc["domain"]["skills"][0]["outcomes"][0]["effects"] = [
            {"predicate": {"name": "lit", "args": ["x"]}, "positive": True}]
        found = self.of(doc, steps, x)
        self.assertEqual((found.label, found.note, found.records, found.log_ratio),
                         (L.NOT_ENOUGH, L.OTHER_RECORDS, (6,), None))

    def test_a_refitted_distribution_explains_as_well(self) -> None:
        """The model says `lo`; `hi` occurs on both sides alike. A split on `soft` contradicts fewer
        records (8) than the model (16), and another distribution alone contradicts none: the
        dependency is not supported, and the change is reported on the case. With `hi` on the soft
        side only, the split is as good as the change in records, and better by the ratio."""
        doc = watcher([([], one("lo"))])
        steps = [seen(s, y) for s in (SOFT, FIRM) for y in ("hi", "lo", "lo")] * 8
        x = self.of(doc, steps, SOFT_X)
        assert x.with_it and x.without_it
        self.assertEqual((x.label, x.with_it.contradictions, x.without_it.contradictions,
                          len(x.without_it.patches)), (L.NOT_SUPPORTED, 8, 0, 1))
        few = [seen(SOFT, "hi"), seen(SOFT, "lo"), seen(FIRM, "lo"), seen(FIRM, "lo"),
               seen(SOFT, "lo", "j")]
        y = self.of(doc, few, SOFT_X)
        self.assertEqual((y.label, y.note), (L.NOT_ENOUGH, L.UNDECIDED))
        self.assertEqual(self.of(doc, few * 20, SOFT_X).label, L.SUPPORTED)
        report = L.report(S.start_model(doc), evidence_of(doc, steps), P.open_lineage(doc))
        change, = report.distribution_changes
        self.assertEqual((change.node, change.case, change.contradictions, change.log_ratio),
                         (SIGNAL, f"{SIGNAL}#0", (16, 0), None))
        self.assertIn("set_distribution", change.patch)

    def test_a_refit_of_other_records_hides_no_change(self) -> None:
        """Three outcomes. `p` has a prior far from the data; 30 steps show `up`, two `down` and two
        `aside`. A new parameter for the same labels contradicts the same two records and is
        better by far; a pair of `up` and `aside` contradicts as many others with the same
        likelihood, and its canonical JSON is smaller. The first kind is reported."""
        doc = toy([([], two("p", "up", "down"))], parameters={"p": ("1/1000", "1"),
                                                              "q": ("1", "1")})
        doc["domain"]["skills"][0]["outcomes"].append({"label": "aside", "effects": [
            {"predicate": {"name": "soft", "args": ["j"]}, "positive": True}]})
        moved = dataclasses.replace(press(FIRM, False), post=frozenset({("soft", ("j",))}))
        steps = [press(FIRM, True)] * 30 + [press(FIRM, False)] * 2 + [moved] * 2
        evidence, lineage = evidence_of(doc, steps), P.open_lineage(doc)
        reporter = L._Reporter(S.start_model(doc), evidence, lineage)
        final = reporter.model
        best = L._best(final_ for final_ in reporter._own(final, (), final.refits[NODE]))
        assert best is not None
        self.assertEqual(best.score.contradictions, final.score.contradictions)
        self.assertNotEqual(best.score.contradicted, final.score.contradicted)
        change, = reporter.distribution_changes()
        self.assertEqual((change.node, change.contradictions), (NODE, (2, 2)))
        written = json.loads(change.patch)
        pair = next(op["distribution"]["bernoulli"] for op in written if "distribution" in op)
        self.assertEqual({pair["then"], pair["else"]}, {"up", "down"})
        self.assertGreater(change.log_ratio, math.log(19))

    def test_both_kinds_of_change_of_one_case(self) -> None:
        """Three `up` with a prior far from them, and one `aside`: `up` or `aside` contradicts fewer
        records; `up` or `down` with a new parameter the same one, at a better ratio."""
        doc = toy([([], two("p", "up", "down"))], parameters={"p": ("1/1000", "1"),
                                                              "q": ("1", "1")})
        doc["domain"]["skills"][0]["outcomes"].append({"label": "aside", "effects": [
            {"predicate": {"name": "soft", "args": ["j"]}, "positive": True}]})
        moved = dataclasses.replace(press(FIRM, False), post=frozenset({("soft", ("j",))}))
        report = L.report(S.start_model(doc), evidence_of(doc, [press(FIRM, True)] * 3 + [moved]),
                          P.open_lineage(doc))
        self.assertEqual([(c.contradictions, c.log_ratio is None)
                          for c in report.distribution_changes], [((1, 0), True), ((1, 1), False)])

    def test_a_distribution_change_by_the_ratio(self) -> None:
        """One label against two on n equal records: n + 1, which is 19 at 18."""
        doc = watcher([([], two("p", "hi", "lo"))])
        for n, reported in ((17, 0), (18, 1)):
            report = L.report(S.start_model(doc), evidence_of(doc, [seen(FIRM, "lo")] * n),
                              P.open_lineage(doc))
            self.assertEqual(len(report.distribution_changes), reported)
            for change in report.distribution_changes:
                self.assertAlmostEqual(change.log_ratio, math.log(19), places=9)

    def test_nothing_to_compare(self) -> None:
        """An atom of two cases, which no one patch removes; an effect the outcome deletes."""
        doc = watcher([([atom("soft", "x"), atom("lit", "j")], one("hi")),
                       ([atom("soft", "x")], two("p", "hi", "lo")), ([], one("lo"))])
        doc["domain"]["skills"][0]["outcomes"][0]["effects"] = [
            {"predicate": {"name": "lit", "args": ["x"]}, "positive": True}]
        x = self.of(doc, self.SPLIT, SOFT_X)
        self.assertEqual((x.label, x.note, x.records), (L.NOT_ENOUGH, L.NO_REMOVAL, None))
        x = self.of(doc, self.SPLIT, K.EffectElement("Press", "up", False,
                                                     Predicate("lit", ("x",))))
        self.assertEqual((x.label, x.note, x.records), (L.NOT_ENOUGH, L.NO_ADDITION, None))

    def test_the_contexts(self) -> None:
        doc = watcher([([atom("soft", "x"), atom("lit", "j", positive=False)], one("hi")),
                       ([], one("lo"))])
        report = L.report(S.start_model(doc), evidence_of(doc, self.SPLIT), P.open_lineage(doc))
        outcome, signal = report.contexts
        self.assertEqual((outcome.node, outcome.atoms, outcome.rows), (NODE, (), (((), 60),)))
        self.assertEqual(signal.atoms, (Predicate("soft", ("x",)), Predicate("lit", ("j",))))
        self.assertEqual(signal.rows, (((True, False), 20), ((False, False), 40)))


# ── applicability ───────────────────────────────────────────────────────────────────────────
def counted(start: S.StartModel, evidence: S.Evidence, skill: str, x: L.SignedLiteral
            ) -> Tuple[str, int, int, frozenset]:
    """A reading again, one visit, call and attempt at a time: the reading, n, k and the attempts."""
    g = Grounding(start.domain, start.problem)
    ir = start.domain.skill(skill)
    calls = [GroundAction(skill, args) for args in itertools.product(
        *(g.by_type[t] for t in ir.parameter_types))]
    reached = offered_there = False
    made = []
    for i, e in enumerate(evidence.episodes):
        for j, (t, offered, refused) in enumerate(zip(e.transitions, e.offered, e.refused)):
            for call in calls:
                args = resolve(x.literal, g.binding(call))
                if g.any_holds(t.pre, str(x.literal.name), args) == x.positive:
                    continue
                reached = True
                offered_there |= call.name in offered
                if t.action == call.name:
                    made.append((i, j, refused))
    n, k = len(made), sum(r for _, _, r in made)
    reading = ((L.ALL_REFUSED if k == n else L.SOME_REFUSED if k else L.NO_REFUSAL) if n else
               L.NOT_ATTEMPTED if offered_there else L.WITHHELD if reached else L.NEVER_REACHED)
    return reading, n, k, frozenset(made)


class TestApplicability(unittest.TestCase):

    def attempts(self, rows: Sequence[Tuple[frozenset, Tuple[str, ...], str, bool]]
                 ) -> Tuple[S.StartModel, S.Evidence]:
        """Attempts that change nothing: (state, offered items, item, refused)."""
        doc = watcher([([], two("p", "hi", "lo"))])
        doc["domain"]["skills"][0]["preconditions"] = [{"name": "lit", "args": ["x"]}]
        start = S.start_model(doc)
        episode = S.AttemptEpisode(
            FIRM, tuple(seen(s, "lo", item) for s, _, item, _ in rows),
            tuple(tuple(f"Press({o})" for o in offered) for _, offered, _, _ in rows),
            tuple(r for *_, r in rows))
        return start, S.Evidence(start, [episode])

    def reading(self, rows: Sequence[Any], positive: bool, *args: str) -> L.ApplicabilityReading:
        start, evidence = self.attempts(rows)
        wanted = L.SignedLiteral(positive, Predicate("lit", args))
        return next(r for r in L.applicability(start, evidence) if r.literal == wanted)

    def test_each_reading(self) -> None:
        on = frozenset({LIT})
        # `not lit(j)`: no visited state has j lit
        self.assertEqual(self.reading([(on, ("i",), "i", False)], False, "j").reading,
                         L.NEVER_REACHED)
        # `lit(x)`: false for Press(j), which was withheld, offered, or tried
        x = self.reading([(on, ("i",), "i", False)], True, "x")
        self.assertEqual((x.reading, x.written, x.attempts, x.lower, x.upper),
                         (L.WITHHELD, True, 0, None, None))
        x = self.reading([(on, ("i", "j"), "i", False)], True, "x")
        self.assertEqual((x.reading, x.attempts), (L.NOT_ATTEMPTED, 0))
        tried = [(on, ("i", "j"), "j", False)]
        x = self.reading(tried * 18 + [(on, ("i", "j"), "i", True)], True, "x")
        self.assertEqual((x.reading, x.attempts, x.refused, x.lower), (L.NO_REFUSAL, 18, 0, None))
        self.assertAlmostEqual(x.upper, 1 - 0.05 ** (1 / 18), places=12)
        refused = [(on, ("i", "j"), "j", True)]
        x = self.reading(refused * 18, True, "x")
        self.assertEqual((x.reading, x.attempts, x.refused, x.upper), (L.ALL_REFUSED, 18, 18, None))
        self.assertAlmostEqual(x.lower, 0.847, places=3)
        self.assertAlmostEqual(self.reading(refused * 59, True, "x").lower, 0.950, places=3)
        x = self.reading(refused * 3 + tried * 7, True, "x")
        self.assertEqual((x.reading, x.attempts, x.refused), (L.SOME_REFUSED, 10, 3))
        self.assertAlmostEqual(x.lower, 0.0667, places=4)          # the tabled 95% interval of 3/10
        self.assertAlmostEqual(x.upper, 0.6525, places=4)

    def test_the_same_attempts(self) -> None:
        """Only Press(j) was tried where j is unlit: `lit(x)` and `lit(j)` are one class."""
        x = self.reading([(frozenset({LIT}), ("i", "j"), "j", True)] * 4, True, "x")
        self.assertEqual(set(x.alike), {L.SignedLiteral(True, Predicate("lit", ("j",))),
                                        L.SignedLiteral(False, Predicate("lit", ("i",))),
                                        L.SignedLiteral(False, Predicate("lit", (WILD,)))})

    def test_offers_unknown(self) -> None:
        """A plain episode among the attempts: no reading."""
        start, evidence = self.attempts([(FIRM, ("i",), "i", True)])
        mixed = S.Evidence(start, [*evidence.episodes, Episode(FIRM, (seen(FIRM, "lo"),))])
        found = L.applicability(start, mixed)
        self.assertEqual({(x.reading, x.attempts, x.alike) for x in found},
                         {(L.OFFERS_UNKNOWN, 0, ())})

    def test_the_literals(self) -> None:
        """Observable, of the right types, a wildcard in a negative one only; every written
        precondition is among them."""
        for name in C.FULL_BASES:
            domain, _ = accept(C.base_document(name), P.LOAD_STAMP)
            hidden = {str(p.name) for p in domain.predicates if not p.observable}
            for s in domain.skills:
                found = L.precondition_literals(domain, s)
                self.assertEqual(len(set(found)), len(found))
                self.assertFalse({str(x.literal.name) for x in found} & hidden)
                self.assertFalse(any(x.positive and WILD in x.literal.args for x in found))
                self.assertLessEqual({L.SignedLiteral(True, p) for p in s.preconditions}
                                     | {L.SignedLiteral(False, p)
                                        for p in s.negative_preconditions}, set(found))

    def test_a_wildcard_needs_no_term_of_its_type(self) -> None:
        """A predicate over a type that neither a parameter nor a constant of the skill has: no plain
        literal of it, and its negative literal with a wildcard. On G0 to G39 every observable
        predicate has a negative literal for every skill."""
        doc = toy([([], one("up"))])
        doc["domain"]["types"].append("room")
        doc["domain"]["predicates"] += [
            {"name": "dark", "param_types": ["room"], "fluent": True},
            {"name": "near", "param_types": ["item", "room"], "fluent": True}]
        domain, _ = accept(doc, P.LOAD_STAMP)
        found = L.precondition_literals(domain, domain.skill("Press"))
        self.assertEqual({(x.positive, x.literal.args) for x in found
                          if str(x.literal.name) == "dark"}, {(False, (WILD,))})
        self.assertEqual({(x.positive, x.literal.args) for x in found
                          if str(x.literal.name) == "near"},
                         {(False, (a, WILD)) for a in (WILD, "x", "i", "j")})
        for i in range(40):
            domain, _ = accept(C.generated_document(i, beyond=True), P.LOAD_STAMP)
            for s in domain.skills:
                literals = L.precondition_literals(domain, s)
                self.assertEqual({x.literal.name for x in literals if not x.positive},
                                 {p.name for p in domain.predicates if p.observable})

    def test_against_a_count_of_the_attempts(self) -> None:
        """On direct exploration from removed preconditions of both door models."""
        readings: collections.Counter = collections.Counter()
        for domain in C.DOORS:
            for r in removals(C.base_document(domain))[0]:
                if r.rule != R2:
                    continue
                start = S.start_model(r.document)
                evidence = S.Evidence(start, D.direct_stream(
                    D.DEVELOPMENT, domain, D.StartGate(r.document), 2, 3))
                sets: Dict[Any, Any] = {}
                found = L.applicability(start, evidence)
                for x in found:
                    reading, n, k, made = counted(start, evidence, x.skill, x.literal)
                    self.assertEqual((x.reading, x.attempts, x.refused), (reading, n, k))
                    sets[x.skill, x.literal] = made
                    readings[reading] += 1
                for x in found:
                    made = sets[x.skill, x.literal]
                    self.assertEqual(set(x.alike), {o for (s, o), other in sets.items()
                                                    if s == x.skill and other == made and made
                                                    and o != x.literal})
        self.assertEqual(set(readings), set(L.READINGS) - {L.OFFERS_UNKNOWN})

    def test_a_removed_precondition_under_the_true_gate(self) -> None:
        """Development side of gate item 10: behind the hand-written twin's gate every removed
        precondition reads "never reached" or "withheld", and no accepted patch names it."""
        true = C.base_document("wedge")
        evidence = S.Evidence(S.start_model(true), D.stream(D.DEVELOPMENT, "wedge", 6, 40))
        for r in removals(true)[0]:
            if r.rule != R2 or not r.changing:
                continue
            start = S.start_model(r.document)
            _, skill, sign, text = r.element
            found = next(x for x in L.applicability(start, evidence)
                         if x.skill == skill and x.literal.positive == (sign == "+")
                         and literal_text((str(x.literal.literal.name),
                                           x.literal.literal.args)) == text)
            self.assertFalse(found.written)
            self.assertIn(found.reading, (L.NEVER_REACHED, L.WITHHELD), r.id)
            run = L.learn(r.document, evidence, "x", factor=19)
            self.assertFalse(any(isinstance(op, P.AddPrecondition) for s in run.steps
                                 for op in s.patch.operations))

    def test_the_interval_is_exact(self) -> None:
        """The two tails at the bounds, by rational arithmetic; the largest case of the data."""
        for n in (2, 3, 10, 57, 400):
            for k in {1, n // 3 or 1, n // 2, n - 1}:
                low, high = (Fraction(x) for x in L.clopper_pearson(k, n))
                above = sum(math.comb(n, i) * low ** i * (1 - low) ** (n - i)
                            for i in range(k, n + 1))
                below = sum(math.comb(n, i) * high ** i * (1 - high) ** (n - i)
                            for i in range(k + 1))
                self.assertAlmostEqual(float(above), 0.025, places=9)
                self.assertAlmostEqual(float(below), 0.025, places=9)
                self.assertTrue(low < Fraction(k, n) < high)
        low, high = L.clopper_pearson(1500, 5000)
        self.assertTrue(0.28 < low < 0.3 < high < 0.32)
        for k, n in ((0, 5), (5, 5), (6, 5)):
            with self.assertRaises(ValueError):
                L.clopper_pearson(k, n)


WILD = "*"


class TestImports(unittest.TestCase):

    def test_the_module_imports_only_the_standard_library_shared_and_pomdp(self) -> None:
        source = (C.ROOT / "pomdp" / "learn.py").read_text(encoding="utf-8")
        roots = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add((node.module or "").split(".")[0])
        self.assertLessEqual(roots, set(sys.stdlib_module_names) | {"shared", "pomdp"})
        self.assertFalse(roots & {"time", "datetime", "random", "os"})
        for word in ("door", "agent", "wedge", "jam", "handle", "shake"):
            self.assertNotIn(word, source.lower())


if __name__ == "__main__":
    unittest.main()
