"""T15 S3: `pomdp.order_c`, T13's order with any positive integer factor (ADR T15, subtask S3).

The independent sides: the frozen `pomdp.score.better` and `pomdp.learn.learn` at the factors 1 and
19, and `by_fractions`, which reads the order off the exact weights. Development data only.
"""
from __future__ import annotations

import ast
import hashlib
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from pomdp import learn as L
from pomdp import order_c as O
from pomdp import patch as P
from pomdp import score as S
from pomdp.candidates import candidates
from pomdp.fit import Episode
from tests import t12_corpus as C
from tests import t13_data as D
from tests.t13_injections import removals
from tests.test_t13_score import FIRM, SOFT, one, press, toy, two

Json = Dict[str, Any]
FACTORS = (100, 10 ** 3, 10 ** 4)
#: Thirty soft items that stay dark and thirty firm ones that light up.
SEPARATED = [Episode(pre, (press(pre, up),)) for pre, up in ((SOFT, False), (FIRM, True))
             for _ in range(30)]


def by_fractions(x: S.Score, y: S.Score, factor: int) -> int:
    """The order of the ADR, on exact weights: marginal likelihood over price."""
    if x.contradictions != y.contradictions:
        return 1 if x.contradictions < y.contradictions else -1
    left = x.marginal_likelihood / x.cost
    right = factor * y.marginal_likelihood / y.cost
    return (left > right) - (left < right)


def injected(models: range, episodes: int) -> Iterator[Tuple[Json, S.Evidence]]:
    """Start models with one dependency removed, on development episodes of the generated ones."""
    for i in models:
        true = C.generated_document(i)
        evidence = S.Evidence(S.start_model(true), D.generated_training(i, 0, episodes))
        for r in removals(true)[0]:
            if r.changing:
                yield r.document, evidence


def scored(document: Json, evidence: S.Evidence) -> Tuple[S.Score, List[S.Score]]:
    lineage = P.open_lineage(document)
    scorer = S.Scorer(S.start_model(document), evidence, lineage)
    return scorer.current, [scorer.score(c.operations) for c in candidates(lineage)]


class TestOrder(unittest.TestCase):

    def test_it_is_the_frozen_order_at_1_and_19(self) -> None:
        """Every candidate against its start model, both ways, and random pairs of candidates.
        The pairs hold exact ties, other numbers of contradicted records, and pairs that the
        factor decides."""
        rng = random.Random(0)
        seen = {"ties": 0, "contradictions": 0, "decided by the factor": 0, "pairs": 0}
        for document, evidence in injected(range(6), 25):
            current, scores = scored(document, evidence)
            pairs = [(s, current) for s in scores] + [(current, s) for s in scores]
            pairs += [(rng.choice(scores), rng.choice(scores)) for _ in range(100)]
            for x, y in pairs:
                for c in S.FACTORS:
                    self.assertEqual(O.better(x, y, c), S.better(x, y, c))
                seen["pairs"] += 1
                if x.contradictions != y.contradictions:
                    seen["contradictions"] += 1
                else:
                    seen["ties"] += O.order(x, y, 1) == 0
                    seen["decided by the factor"] += S.better(x, y, 1) != S.better(x, y, 19)
        self.assertGreater(min(seen.values()), 20, seen)

    def test_it_is_the_order_of_the_exact_weights(self) -> None:
        """At every factor of the phase, on pairs of which each factor decides some."""
        for document, evidence in injected(range(3), 25):
            current, scores = scored(document, evidence)
            for x in scores:
                for c in (1, 2, 19, *FACTORS, 10 ** 30):
                    self.assertEqual(O.order(x, current, c), by_fractions(x, current, c))
        x, y = self.separated()
        ratio = x.marginal_likelihood / x.cost / (y.marginal_likelihood / y.cost)
        for c in FACTORS:
            self.assertGreater(ratio, 10 ** 4)
            self.assertTrue(O.better(x, y, c))
        self.assertFalse(O.better(x, y, int(ratio) + 1))
        self.assertTrue(O.better(x, y, int(ratio)))

    @staticmethod
    def separated() -> Tuple[S.Score, S.Score]:
        """Two outcomes that a literal separates, against one distribution for both."""
        document = toy([([], two("p", "up", "down"))], [([], two("r", "lo", "hi"))],
                       {"p": ("1", "1"), "r": ("1", "1")}, "p")
        evidence = S.Evidence(S.start_model(document), SEPARATED)
        current, scores = scored(document, evidence)
        found = [s for s in scores if O.better(s, current, 10 ** 4)]
        return found[0], current

    def test_an_exact_tie_at_a_factor(self) -> None:
        """W(x) = c W(y) is no improvement at c, and one at c - 1."""
        x, y = self.separated()
        ratio = x.marginal_likelihood / x.cost / (y.marginal_likelihood / y.cost)
        ties = 0
        for document, evidence in injected(range(6), 25):
            current, scores = scored(document, evidence)
            for s in scores:
                if s.contradictions != current.contradictions or s.marginal_likelihood == 0:
                    continue
                r: Fraction = s.marginal_likelihood / s.cost / (
                    current.marginal_likelihood / current.cost)
                if r.denominator == 1 and r > 1:
                    ties += 1
                    self.assertEqual(O.order(s, current, int(r)), 0)
                    self.assertTrue(O.better(s, current, int(r) - 1))
        self.assertGreater(ties, 0)
        self.assertGreater(ratio, 1)

    def test_what_is_refused(self) -> None:
        x, y = self.separated()
        for c in (0, -1, 1.5, "19", True, None):
            for call in (lambda: O.order(x, y, c), lambda: O.best([x], y, c),  # type: ignore
                         lambda: O.learn({}, x.evidence, "", factor=c)):       # type: ignore
                with self.assertRaises(ValueError):
                    call()
        other, _ = self.separated()
        with self.assertRaises(S.ScoreError):
            O.order(x, other, 19)


class TestLearn(unittest.TestCase):

    def same(self, document: Json, evidence: S.Evidence, limit: int = L.LIMIT) -> int:
        """The patches of the frozen search, step by step, at both factors. Whether the factor
        made a difference."""
        runs = []
        for c in S.FACTORS:
            frozen = L.learn(document, evidence, "development", factor=c, limit=limit)
            found = O.learn(document, evidence, "development", factor=c, limit=limit)
            self.assertEqual(found.patches, tuple(s.patch for s in frozen.steps))
            self.assertEqual([e.id for e in found.lineage.entries],
                             [s.entry for s in frozen.steps])
            self.assertEqual(found.lineage.document(), frozen.document)
            self.assertEqual(found.better_left, frozen.better_left)
            runs.append(found.patches)
        return runs[0] != runs[1]

    def test_it_is_the_frozen_search_on_generated_models(self) -> None:
        steps = [self.same(d, e) for d, e in injected(range(5), 60)]
        self.assertGreater(sum(steps), 0)                       # the factor decides in some run
        self.assertGreater(len(steps), 10)

    def test_it_is_the_frozen_search_on_both_door_documents(self) -> None:
        """One removal of each, and one patch: a sweep has thousands of candidates."""
        for model in ("wedge", "jam"):
            true = C.base_document(model)
            removal = next(r for r in removals(true)[0] if r.changing)
            evidence = S.Evidence(S.start_model(true), D.direct_stream(
                "development", model, D.StartGate(true), 0, 20))
            self.same(removal.document, evidence, limit=1)
            self.assertEqual(len(O.learn(removal.document, evidence, "development", factor=19,
                                         limit=1).patches), 1)

    def test_the_other_factors(self) -> None:
        """A larger factor adopts no more patches here, and every adopted one passes its order."""
        changed = 0
        for document, evidence in injected(range(4), 60):
            lengths = []
            for c in FACTORS:
                run = O.learn(document, evidence, "development", factor=c)
                lineage = P.open_lineage(document)
                start = S.start_model(document)
                for patch in run.patches:
                    scorer = S.Scorer(start, evidence, lineage)
                    self.assertEqual(by_fractions(scorer.score(patch.operations),
                                                  scorer.current, c), 1)
                    lineage = P.commit(lineage, P.apply(lineage, patch.operations),
                                       P.PatchStamp("x", "x"))
                lengths.append(len(run.patches))
            self.assertEqual(lengths, sorted(lengths, reverse=True))
            changed += lengths[0] > 0
        self.assertGreater(changed, 0)

    def test_the_limit(self) -> None:
        document, evidence = next((d, e) for d, e in injected(range(4), 60)
                                  if O.learn(d, e, "development", factor=19).patches)
        none = O.learn(document, evidence, "development", factor=19, limit=0)
        self.assertEqual((none.patches, none.better_left), ((), True))
        with self.assertRaises(ValueError):
            O.learn(document, evidence, "development", factor=19, limit=-1)

    def test_a_removed_condition(self) -> None:
        """The toy of T13: the search writes the lost case at every factor of the phase."""
        start = toy([([], one("up"))], [([], two("r", "lo", "hi"))], {"h": ("1", "1"),
                                                                     "r": ("1", "1")}, "h")
        evidence = S.Evidence(S.start_model(start), SEPARATED)
        for c in (1, 19, *FACTORS):
            run = O.learn(start, evidence, "development", factor=c)
            scorer = S.Scorer(S.start_model(start), evidence, run.lineage)
            self.assertEqual(scorer.current.contradictions, 0)


class TestTheModule(unittest.TestCase):

    def test_the_frozen_modules_are_as_t13_left_them(self) -> None:
        """The bytes of `pomdp/score.py` and `pomdp/learn.py` at the commit the phase started
        from."""
        for module, digest in ((S, SCORE), (L, LEARN)):
            self.assertEqual(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                             digest)

    def test_imports(self) -> None:
        for node in ast.walk(ast.parse(Path(O.__file__).read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                self.assertIn(name.split(".")[0], set(sys.stdlib_module_names)
                              | {"shared", "pomdp"})


SCORE = "72e7ba68ecfc7520b76d591bcb7989deac4d809b080e04e115270144f7c7845b"
LEARN = "7089ad888d90ead741df4f0869428958016d7c54e77829f4c221bb7402c2c4d7"

if __name__ == "__main__":
    unittest.main()
