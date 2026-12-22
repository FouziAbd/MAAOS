"""T13 S2: the family equivalence of ADR T13, decision 11 (`tests.t13_eval`).

The independent side: the table's monomials evaluated at rational values against the reference
evaluator, and the matching against an exhaustive search (`exhaustive`): every entry expanded as a
polynomial with integer coefficients, every one-to-one matching and every reversal tried."""
from __future__ import annotations

import ast
import copy
import itertools
import random
import unittest
from collections import Counter
from fractions import Fraction
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from pomdp.fit import fitted_domain
from pomdp.generation import accept
from pomdp.ground import Grounding
from pomdp.patch import LOAD_STAMP
from pomdp.reference import ReferenceModel
from shared.versioning import ModelVersion
from tests import t12_corpus as C
from tests import t13_eval as E
from tests.t13_injections import removals
from tests.test_t13_score import atom, one, toy, two

Json = Dict[str, Any]
#: A polynomial: exponents (parameter, power) -> coefficient.
Polynomial = Dict[FrozenSet[Tuple[str, int]], int]


# ── the exhaustive check ────────────────────────────────────────────────────────────────────
def multiplied(x: Polynomial, y: Polynomial) -> Polynomial:
    out: Counter = Counter()
    for (e, c), (f, d) in itertools.product(x.items(), y.items()):
        powers = Counter(dict(e))
        powers.update(dict(f))
        out[frozenset(powers.items())] += c * d
    return {k: v for k, v in out.items() if v}


def expanded(monomial: E.Monomial, rename: Dict[str, Tuple[str, bool]]) -> Polynomial:
    """The monomial after each parameter is replaced by another one or by 1 minus it."""
    out: Polynomial = {frozenset(): 1}
    for name, u, v in monomial:
        to, reverse = rename[name]
        theta: Polynomial = {frozenset({(to, 1)}): 1}
        rest: Polynomial = {frozenset(): 1, frozenset({(to, 1)}): -1}
        for factor, n in ((theta, v if reverse else u), (rest, u if reverse else v)):
            for _ in range(n):
                out = multiplied(out, factor)
    return out


def exhaustive(x: E.FamilyTable, y: E.FamilyTable) -> Tuple[bool, bool]:
    """(family-equivalent, prior-equivalent) by trying every matching and every reversal."""
    if x.applicable != y.applicable:
        return False, False
    mine = sorted({n for m in x.entries.values() for n, _, _ in m})
    other = sorted({n for m in y.entries.values() for n, _, _ in m})
    if len(mine) != len(other):
        return False, False
    keys = set(x.entries) | set(y.entries)
    zero: Polynomial = {}
    same = {n: (n, False) for n in mine}
    left = {k: expanded(x.entries[k], same) if k in x.entries else zero for k in keys}
    family = priors = False
    for order in itertools.permutations(mine):
        for ways in itertools.product((False, True), repeat=len(mine)):
            rename = {q: (p, w) for q, p, w in zip(other, order, ways)}
            if all((expanded(y.entries[k], rename) if k in y.entries else zero) == left[k]
                   for k in keys):
                family = True
                priors |= all(x.priors[p] == (y.priors[q][::-1] if w else y.priors[q])
                              for q, (p, w) in rename.items())
    return family, priors


def value(monomial: E.Monomial, values: Dict[str, Fraction]) -> Fraction:
    out = Fraction(1)
    for name, u, v in monomial:
        out *= values[name] ** u * (1 - values[name]) ** v
    return out


# ── edits of a document ─────────────────────────────────────────────────────────────────────
def named_cases(doc: Json) -> List[Json]:
    """Every place of a document that names a parameter."""
    out = [h["p"] for h in doc["problem"]["hidden_prior"]]
    for s in doc["domain"]["skills"]:
        for cases in (s.get("outcome_cases", []), *s.get("observation_cases", {}).values()):
            out += [c["distribution"]["bernoulli"]["p"] for c in cases
                    if "bernoulli" in c["distribution"]]
    return out


def renamed(doc: Json, name: str, to: str) -> Json:
    out = copy.deepcopy(doc)
    for p in named_cases(out):
        if p["parameter"] == name:
            p["parameter"] = to
    for q in out["domain"]["parameters"]:
        if q["name"] == name:
            q["name"] = to
    return out


def reversed_pair(doc: Json, name: str) -> Json:
    """Every case of `name` with its two labels exchanged (not the hidden prior's)."""
    out = copy.deepcopy(doc)
    for s in out["domain"]["skills"]:
        for cases in (s.get("outcome_cases", []), *s.get("observation_cases", {}).values()):
            for c in cases:
                b = c["distribution"].get("bernoulli")
                if b and b["p"]["parameter"] == name:
                    b["then"], b["else"] = b["else"], b["then"]
    return out


def with_prior(doc: Json, name: str, a: str, b: str) -> Json:
    out = copy.deepcopy(doc)
    next(q for q in out["domain"]["parameters"] if q["name"] == name)["prior"] = {"beta": [a, b]}
    return out


THREE = {"p": ("1", "1"), "q": ("1", "1"), "r": ("1/2", "1")}


def base() -> Json:
    """`p` when the item is soft, `r` when it is firm."""
    return toy([([atom("soft", "x")], two("p", "up", "down")), ([], two("r", "up", "down"))],
               [([], one("lo"))], THREE)


# ── the tests ───────────────────────────────────────────────────────────────────────────────
class TestTable(unittest.TestCase):

    def test_every_entry_is_the_reference_evaluators(self) -> None:
        """At random rational values, on G0 to G11 and the door models: the applicable calls, the
        initial distribution and every entry of the joint, the zero ones by their absence. The
        case of two labels with one next state, whose sum is 1, occurs."""
        rng = random.Random(C.seed_for("all", "t13:table", 0))
        both = 0
        for name in C.FULL_BASES:
            doc = C.base_document(name)
            domain, problem = accept(doc, LOAD_STAMP)
            values = {p.name: Fraction(rng.randint(1, 96), 97) for p in domain.parameters}
            g = Grounding(fitted_domain(domain, values, ModelVersion(0, "t")), problem)
            m = ReferenceModel(g)
            states = E.reachable_states(doc)
            self.assertEqual(set(states), set(C.reference_closure(domain, problem)))
            table = E.family_table(doc, states)
            expected = {(E.INITIAL, s): p for s, p in g.initial_support()}
            applicable = set()
            for s, a in itertools.product(states, g.actions):
                if m.applicable(s, a):
                    applicable.add((s, a.name))
                    if not g.is_goal(s):
                        for (post, (_, symbols)), p in m.step(s, a).items():
                            expected[E.JOINT, s, a.name, post, symbols] = p
                        posts = [m.apply(s, a, label) for label, _ in m.outcomes(s, a)]
                        both += len(posts) == 2 and posts[0] == posts[1]
            self.assertEqual({k: value(x, values) for k, x in table.entries.items()}, expected)
            self.assertEqual(table.applicable, applicable)
        self.assertGreater(both, 0)

    def test_it_shares_no_code_with_the_learner(self) -> None:
        tree = ast.parse((C.ROOT / "tests" / "t13_eval.py").read_text(encoding="utf-8"))
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse(modules & {"pomdp", "pomdp.score", "pomdp.candidates", "pomdp.learn"})


class TestComparison(unittest.TestCase):

    def both(self, x: Json, y: Json) -> E.FamilyComparison:
        """The comparison, checked against the exhaustive one and for symmetry of the verdict."""
        states = E.reachable_states(x)
        a, b = E.family_table(x, states), E.family_table(y, states)
        found = E.compare_tables(a, b)
        self.assertEqual((found.family, found.priors), exhaustive(a, b))
        back = E.compare_tables(b, a)
        self.assertEqual((back.family, back.priors), (found.family, found.priors))
        self.assertEqual(found.difference == "", found.family)
        if found.matching is not None:
            rename = {q: (p, w) for p, q, w in found.matching}
            for k, monomial in a.entries.items():
                self.assertEqual(expanded(monomial, {n: (n, False) for n, _, _ in monomial}),
                                 expanded(b.entries[k], rename))
        self.assertEqual(found, E.compare_families(x, y))
        return found

    def test_the_cases_by_hand(self) -> None:
        x = base()
        cases: List[Tuple[str, Json, Tuple[bool, bool], Optional[Tuple]]] = [
            ("the same", x, (True, True),
             (("p", "p", False), ("q", "q", False), ("r", "r", False))),
            ("renamed", renamed(x, "p", "s"), (True, True),
             (("p", "s", False), ("q", "q", False), ("r", "r", False))),
            ("reversed, uniform prior", reversed_pair(x, "p"), (True, True),
             (("p", "p", True), ("q", "q", False), ("r", "r", False))),
            ("reversed, the prior not", reversed_pair(x, "r"), (True, False),
             (("p", "p", False), ("q", "q", False), ("r", "r", True))),
            ("reversed, and the prior", with_prior(reversed_pair(x, "r"), "r", "1", "1/2"),
             (True, True), (("p", "p", False), ("q", "q", False), ("r", "r", True))),
            ("another prior", with_prior(x, "p", "1/2", "1/2"), (True, False),
             (("p", "p", False), ("q", "q", False), ("r", "r", False))),
            ("two tied", renamed(x, "r", "p"), (False, False), None),
            ("two exchanged", renamed(renamed(renamed(x, "p", "t"), "r", "p"), "t", "r"),
             (True, True), (("p", "r", False), ("q", "q", False), ("r", "p", False)))]
        cases[6][1]["domain"]["parameters"].pop()              # `p` is declared twice otherwise
        for name, y, verdict, matching in cases:
            with self.subTest(case=name):
                found = self.both(x, y)
                self.assertEqual((found.family, found.priors), verdict)
                self.assertEqual(found.matching, matching)

    def test_equal_numbers_are_not_equal_families(self) -> None:
        """With p = r the two joints are the same numbers; the families differ."""
        x = base()
        tied = renamed(x, "r", "p")
        tied["domain"]["parameters"].pop()
        states = E.reachable_states(x)
        half = dict.fromkeys(("p", "q", "r"), Fraction(2, 5))
        a, b = E.family_table(x, states), E.family_table(tied, states)
        self.assertEqual({k: value(m, half) for k, m in a.entries.items()},
                         {k: value(m, half) for k, m in b.entries.items()})
        self.assertFalse(self.both(x, tied).family)

    def test_an_entry_that_is_zero_in_one_document_only(self) -> None:
        x = base()
        y = copy.deepcopy(x)
        y["domain"]["skills"][0]["outcome_cases"][1]["distribution"] = one("up")
        found = self.both(x, y)
        self.assertFalse(found.family)
        self.assertIn("is zero in the second", found.difference)
        self.assertIn("is zero in the first", self.both(y, x).difference)

    def test_what_does_not_count(self) -> None:
        """An unused parameter, and a difference in a state the true model does not reach. Taken
        the other way round the second is reached, and counts."""
        x = base()
        x["domain"]["parameters"].append({"name": "idle", "prior": {"beta": ["1", "1"]}})
        self.assertEqual(self.both(base(), x).matching, self.both(x, base()).matching)
        never = copy.deepcopy(x)
        never["domain"]["skills"][0]["outcome_cases"].insert(
            0, {"when": [atom("soft", "j")], "distribution": one("down")})
        self.assertTrue(self.both(x, never).priors)            # soft(j) has no prior: never true
        never["domain"]["skills"][0]["outcomes"][1]["effects"].append(
            {"predicate": {"name": "soft", "args": ["j"]}, "positive": True})
        self.assertFalse(self.both(never, x).family)

    def test_applicability(self) -> None:
        """A call is compared also when a static precondition keeps it out of the actions of one
        document."""
        x = C.base_document("wedge")
        y = copy.deepcopy(x)
        skill = next(s for s in y["domain"]["skills"] if s["name"] == "Goto")
        skill["preconditions"] = []
        found = E.compare_families(x, y)
        self.assertFalse(found.family)
        self.assertIn("applicable: Goto(A,goal)", found.difference)

    def test_against_the_exhaustive_search(self) -> None:
        """On every removal from G0 to G11, and on random edits of the parameters of G0 to G3 and
        the door models."""
        verdicts: Counter = Counter()
        for name in C.GENERATED:
            doc = C.base_document(name)
            for r in removals(doc)[0]:
                found = self.both(doc, r.document)
                self.assertEqual(found, r.comparison)
                verdicts["removal", found.family, found.priors] += 1
        rng = random.Random(C.seed_for("all", "t13:edits", 0))
        for name in (*C.GENERATED[:4], "jam"):
            for _ in range(12):
                doc = C.base_document(name)
                declared = [q["name"] for q in doc["domain"]["parameters"]]
                edits: List[Callable[[Json], Json]] = [
                    lambda d, n=n: reversed_pair(d, n) for n in declared]
                edits += [lambda d, n=n: renamed(d, n, f"new_{n}") for n in declared]
                edits += [lambda d, n=n: with_prior(d, n, "1/2", "1") for n in declared]
                y = doc
                for n in rng.sample(declared, rng.randint(1, len(declared))):
                    y = rng.choice([e for e in edits if e.__defaults__ == (n,)])(y)
                if rng.random() < 0.4:                       # one case takes another parameter
                    p = rng.choice(named_cases(y))
                    p["parameter"] = rng.choice([q["name"] for q in y["domain"]["parameters"]])
                found = self.both(doc, y)
                verdicts["edit", found.family, found.priors] += 1
        for key in (("removal", False, False), ("removal", True, True), ("edit", False, False),
                    ("edit", True, False), ("edit", True, True)):
            self.assertGreater(verdicts[key], 3, key)

    def test_another_interface_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            E.compare_families(C.base_document("G0"), C.base_document("G1"))


if __name__ == "__main__":
    unittest.main()
