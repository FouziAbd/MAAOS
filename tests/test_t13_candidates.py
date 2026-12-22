"""T13 S1: `pomdp.candidates` (ADR T13, decision 4; gate item 2).

The independent side of this module is `proposed` below: every patch of decision 4's forms,
written as JSON from the document alone, with `brute_atoms` for the atoms, the parameters each
patch adds and removes, `pomdp.patch.apply` for what is accepted and `pomdp.graph` (`case_status`,
`dependencies`) for what is inactive. On G0 to G3 the candidates are compared with all of it; on
the door models with a seeded sample (all of it with `MAAOS_T13_FULL=1`). `tests.test_t13_score`
uses the helpers here.
"""
from __future__ import annotations

import ast
import collections
import copy
import itertools
import os
import random
import sys
import unittest
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple

from pomdp import candidates as K
from pomdp import patch as P
from pomdp.generation import accept, canonical_key
from pomdp.graph import build_graph, case_status, dependencies
from shared.skill_ir import Bernoulli, Deterministic, LiftedLiteral, ParameterEquals, Predicate
from tests import t12_corpus as C

FULL = os.environ.get("MAAOS_T13_FULL") == "1"
SMALL = ("G0", "G1", "G2", "G3")
BASES = SMALL + C.DOORS
#: Of the patches of a door model, how many are compared by default.
DOOR_SAMPLE = 450
Json = Dict[str, Any]


# ── the independent side, on the written document ───────────────────────────────────────────
def brute_atoms(doc: Json, skill: Json) -> List[Json]:
    """The well-typed unsigned atoms of a skill: every tuple of names, kept when the types fit."""
    types = {c["name"]: c["type"] for c in doc["domain"].get("constants", [])}
    constants = dict(types)
    own = dict(zip(skill["parameters"], skill["parameter_types"]))
    types.update(own)                                       # a parameter shadows a constant
    out = []
    for p in doc["domain"]["predicates"]:
        for args in itertools.product(sorted(types), repeat=len(p["param_types"])):
            if [types[a] for a in args] == p["param_types"]:
                out.append({"literal": {"name": p["name"], "args": list(args)}})
    out += [{"equals": [x, c]} for x in own for c in constants if constants[c] == own[x]]
    return out


def brute_effects(doc: Json, skill: Json) -> List[Tuple[str, bool, Json]]:
    """The well-typed (outcome, sign, literal) triples of a skill."""
    fluent = {p["name"] for p in doc["domain"]["predicates"] if p.get("fluent", True)}
    labels = [o["label"] for o in skill.get("outcomes", [])] or [skill["outcome_label"]]
    return [(label, sign, a["literal"]) for label in labels for sign in (True, False)
            for a in brute_atoms(doc, skill) if "literal" in a and a["literal"]["name"] in fluent]


def lists_of(doc: Json) -> List[Tuple[str, Json, Tuple[str, ...], List[Json]]]:
    """(node, skill, labels, cases) of every written decision list."""
    symbols = {c["name"]: tuple(c["symbols"]) for c in doc["domain"].get("observation_channels",
                                                                       [])}
    out = []
    for s in doc["domain"]["skills"]:
        if s.get("outcome_cases"):
            out.append((f"{s['name']}/outcome", s, tuple(o["label"] for o in s["outcomes"]),
                        s["outcome_cases"]))
        for channel in symbols:
            if channel in s.get("observation_cases", {}):
                out.append((f"{s['name']}/observation/{channel}", s, symbols[channel],
                            s["observation_cases"][channel]))
    return out


def bare(atom: Json) -> str:
    """An atom with its sign dropped, as text."""
    return canonical_key({k: v for k, v in atom.items() if k != "positive"})


def elements(doc: Json) -> Set[Tuple[str, ...]]:
    """The dependencies and the effects of a document, and its preconditions."""
    out: Set[Tuple[str, ...]] = {("dependency", node, bare(a)) for node, _, _, cases in
                                 lists_of(doc) for c in cases for a in c["when"]}
    for s in doc["domain"]["skills"]:
        groups = [(o["label"], o["effects"]) for o in s.get("outcomes", [])]
        for label, effects in groups or [(s["outcome_label"], s.get("effects", []))]:
            out |= {("effect", s["name"], label, str(e["positive"]),
                     canonical_key(e["predicate"])) for e in effects}
        for key in ("preconditions", "negative_preconditions"):
            out |= {("precondition", s["name"], str(key == "preconditions"), canonical_key(p))
                    for p in s.get(key, [])}
    return out


def element_text(e: K.Element) -> Tuple[str, ...]:
    if isinstance(e, K.DependencyElement):
        atom = (e.atom.canonical() if isinstance(e.atom, ParameterEquals)
                else {"literal": e.atom.canonical()})
        return ("dependency", e.node, canonical_key(atom))
    if isinstance(e, K.EffectElement):
        return ("effect", e.skill, e.outcome, str(e.positive), canonical_key(e.literal.canonical()))
    return ("precondition", e.skill, str(e.positive), canonical_key(e.literal.canonical()))


def named(doc: Json) -> collections.Counter:
    """How often each parameter is named by a case or by the hidden prior."""
    dists = [c["distribution"] for _, _, _, cases in lists_of(doc) for c in cases]
    found = [d["bernoulli"]["p"]["parameter"] for d in dists if "bernoulli" in d]
    return collections.Counter(found + [h["p"]["parameter"]
                                        for h in doc["problem"].get("hidden_prior", [])])


def proposed(lineage: P.Lineage) -> Iterator[List[Json]]:  # noqa: C901 - one branch per form
    """Every patch of the forms of decision 4, as JSON, accepted or not."""
    doc = lineage.document()
    declared = [q["name"] for q in doc["domain"].get("parameters", [])]
    uses, fresh = named(doc), K.new_parameter(accept(doc, lineage.stamp)[0])
    new = {"op": "add_parameter", "name": fresh, "prior": {"beta": ["1", "1"]}, "at": None,
           "note": ""}

    def patch(op: Json, dist: Optional[Json], old: Optional[Json]) -> List[Json]:
        def parameter(d: Optional[Json]) -> Optional[str]:
            return d["bernoulli"]["p"]["parameter"] if d and "bernoulli" in d else None
        out = ([new] if parameter(dist) == fresh else []) + [op]
        gone = parameter(old)
        if gone and gone != parameter(dist) and uses[gone] == 1:
            out.append({"op": "remove_parameter", "name": gone, "drop_keys": []})
        return out

    def bernoulli(q: str, x: str, y: str) -> Json:
        return {"bernoulli": {"p": {"parameter": q}, "then": x, "else": y}}
    for node, skill, labels, cases in lists_of(doc):
        dists = [{"deterministic": x} for x in labels]
        for x, y in itertools.product(labels, labels):
            if x != y:
                dists += [bernoulli(q, x, y) for q in declared]
                if labels.index(x) < labels.index(y):
                    dists.append(bernoulli(fresh, x, y))
        atoms = []
        for a in brute_atoms(doc, skill):
            atoms += [a] if "equals" in a else [dict(a, positive=s) for s in (True, False)]
        ids = lineage.ids(node)
        for i, case in enumerate(cases):
            here = {"node": node, "case": ids[i]}
            for a in atoms:
                yield [dict(here, op="narrow_case", atom=a, at=None)]
                for d in dists:
                    yield patch(dict(here, op="split_case", atom=a, distribution=d), d, None)
            for a in case["when"]:
                yield [dict(here, op="widen_case", atom=a)]
            for d in dists:
                yield patch(dict(here, op="set_distribution", distribution=d), d,
                            case["distribution"])
            yield patch(dict(here, op="remove_case", drop_keys=[]), None, case["distribution"])
            if i + 1 < len(ids):
                yield patch({"op": "merge_cases", "node": node, "keep": ids[i + 1],
                             "drop": ids[i]}, None, case["distribution"])
    for s in doc["domain"]["skills"]:
        name = s["name"]
        for label, sign, literal in brute_effects(doc, s):
            yield [{"op": "add_effect", "skill": name, "outcome": label, "positive": sign,
                    "literal": literal, "at": None}]
        groups = [(o["label"], o["effects"]) for o in s.get("outcomes", [])]
        for label, effects in groups or [(s["outcome_label"], s.get("effects", []))]:
            for e in effects:
                yield [{"op": "remove_effect", "skill": name, "outcome": label,
                        "positive": e["positive"], "literal": e["predicate"], "drop_keys": []}]
        for key in ("preconditions", "negative_preconditions"):
            for p in s.get(key, []):
                yield [{"op": "remove_precondition", "skill": name,
                        "positive": key == "preconditions", "literal": p, "drop_keys": []}]


def inactive(doc: Json, nodes: Dict[str, Tuple[str, ...]]) -> FrozenSet[Tuple[str, str]]:
    """The inactive cases (by id) and tests (by node and atom) of the lists `nodes` (node ->
    live case ids) of a document, as T12's graph labels them."""
    graph = build_graph(*accept(doc, P.LOAD_STAMP))
    out = set()
    for node, ids in nodes.items():
        out |= {(node, i) for i, s in zip(ids, case_status(graph, node)) if s != "possible"}
        out |= {(node, repr(d.atom)) for d in dependencies(graph, node) if not d.effective}
    return frozenset(out)


def all_inactive(lineage: P.Lineage) -> FrozenSet[Tuple[str, str]]:
    doc = lineage.document()
    return inactive(doc, {node: lineage.ids(node) for node, _, _, _ in lists_of(doc)})


def commit(lineage: P.Lineage, candidate: K.Candidate) -> P.Lineage:
    return P.commit(lineage, P.apply(lineage, candidate.operations), P.PatchStamp("v", "a test"))


def admitted(lineage: P.Lineage, before: FrozenSet[Tuple[str, str]], patch: List[Json]
             ) -> Optional[P.Applied]:
    """What `apply` gives for the patch, or None when it refuses it, when it changes nothing and
    when it makes a case or a test inactive that was not."""
    operations = tuple(P.operation_from_json(op) for op in patch)
    try:
        applied = P.apply(lineage, operations)
    except P.PatchRefused:
        return None
    if not applied.changes_structure:
        return None
    # only the lists the patch touched can have changed; a patch of a skill touches none
    touched = {node: tuple(i for i, _ in status) for node, status in applied.statuses}
    if touched and not inactive(applied.document(), touched) <= before:
        return None
    return applied


def key(patch: List[Json]) -> str:
    return canonical_key(patch)


# ── the tests ───────────────────────────────────────────────────────────────────────────────
class TestAtoms(unittest.TestCase):

    def test_the_atoms_and_the_effects_are_the_brute_force_lists(self) -> None:
        for name in C.FULL_BASES:
            doc = C.base_document(name)
            domain, _ = accept(doc, P.LOAD_STAMP)
            for s, ir in zip(doc["domain"]["skills"], domain.skills):
                with self.subTest(base=name, skill=s["name"]):
                    found = [element_text(K.DependencyElement("", a))[2]
                             for a in K.well_typed_atoms(domain, ir)]
                    self.assertEqual(sorted(found), sorted(map(canonical_key,
                                                               brute_atoms(doc, s))))
                    self.assertEqual(len(set(found)), len(found))
                    self.assertNotIn("*", "".join(found))
                    effects = [element_text(e)[2:] for e in K.well_typed_effects(domain, ir)]
                    self.assertEqual(sorted(effects), sorted(
                        (label, str(sign), canonical_key(x))
                        for label, sign, x in brute_effects(doc, s)))

    def test_hidden_static_shadowed_and_equality(self) -> None:
        """By hand on the wedge model: `Enter(agent, door)`, whose parameter `door` shadows the
        constant `door`."""
        domain, _ = accept(C.base_document("wedge"), P.LOAD_STAMP)
        enter = domain.skill("Enter")
        atoms = K.well_typed_atoms(domain, enter)
        # at: 3 agents x 3 places; handle: 3 places; open, jammed, wedged: 1 door each;
        # agent = A, agent = B, door = door
        self.assertEqual(len(atoms), 9 + 3 + 3 + 3)
        self.assertIn(Predicate("wedged", ("door",)), atoms)           # hidden
        self.assertIn(Predicate("handle", ("goal",)), atoms)           # static
        self.assertIn(ParameterEquals("door", "door"), atoms)
        # one outcome, two signs, the fluents: at, open, jammed, wedged
        self.assertEqual(len(K.well_typed_effects(domain, enter)), 2 * (9 + 3))


class TestCandidates(unittest.TestCase):

    def compare(self, lineage: P.Lineage) -> int:
        """The candidates against all of `proposed`: the same documents, each once, under the
        smallest key, with the elements the documents differ in."""
        expected: Dict[str, str] = {}
        by_key: Dict[str, P.Applied] = {}
        before, start = all_inactive(lineage), elements(lineage.document())
        for patch in proposed(lineage):
            applied = admitted(lineage, before, patch)
            if applied is not None:
                by_key[key(patch)] = applied
                expected[applied.text] = min(key(patch), expected.get(applied.text, "~"))
        found = {}
        for c in K.candidates(lineage):
            applied = by_key.get(c.key) or P.apply(lineage, c.operations)     # never refused
            self.assertEqual(applied.operations, c.operations)
            self.assertNotIn(applied.text, found)
            found[applied.text] = c.key
            now = elements(applied.document())
            self.assertEqual(({element_text(e) for e in c.adds}, {element_text(e)
                                                                 for e in c.removes}),
                             (now - start, start - now), c.key)
        self.assertEqual(found, expected)
        return len(found)

    def test_every_candidate_of_the_small_models(self) -> None:
        """Gate item 2 on G0 to G3, whole: accepted, complete, nothing newly inactive."""
        sizes = {n: self.compare(P.open_lineage(C.base_document(n))) for n in SMALL}
        self.assertEqual(sizes, {"G0": 1449, "G1": 620, "G2": 873, "G3": 1320})

    def sampled(self, lineage: P.Lineage, name: str, size: int) -> None:
        """The candidates against a seeded sample of `proposed`: a patch is a candidate exactly
        when it is admitted (a merge never is: its removal stands for it)."""
        if FULL:
            self.compare(lineage)
            return
        found = {c.key for c in K.candidates(lineage)}
        before, patches = all_inactive(lineage), list(proposed(lineage))
        rare = [p for p in patches if not any(o["op"] == "split_case" for o in p)]
        rng = random.Random(C.seed_for(name, "t13:candidates", 0))
        verdicts = collections.Counter()
        for patch in rng.sample(patches, size) + rng.sample(rare, size // 3):
            good = (admitted(lineage, before, patch) is not None
                    and not any(o["op"] == "merge_cases" for o in patch))
            verdicts[good] += 1
            self.assertEqual(key(patch) in found, good, key(patch))
        self.assertGreater(min(verdicts[True], verdicts[False]), 20, name)

    def test_the_door_models(self) -> None:
        """The same on a seeded sample of the patches of the door models."""
        for name in C.DOORS:
            self.sampled(P.open_lineage(C.base_document(name)), name, DOOR_SAMPLE)

    def test_after_accepted_patches(self) -> None:
        """The same on documents three random candidates away from G1 (and G2, opt-in): live
        ids, learned parameters, new cases."""
        for name in ("G1", "G2") if FULL else ("G1",):
            lineage = P.open_lineage(C.base_document(name))
            rng = random.Random(C.seed_for(name, "t13:patched", 0))
            for _ in range(3):
                fresh = [c for c in K.candidates(lineage) if any(
                    isinstance(op, P.AddParameter) for op in c.operations)]
                lineage = commit(lineage, rng.choice(fresh))
            self.assertGreater(self.compare(lineage), 0)

    def test_only_the_operations_of_decision_4(self) -> None:
        changes = {P.SplitCase, P.NarrowCase, P.WidenCase, P.MergeCases, P.RemoveCase,
                   P.SetDistribution, P.AddEffect, P.RemoveEffect, P.RemovePrecondition}
        for name in BASES:
            lineage = P.open_lineage(C.base_document(name))
            for c in K.candidates(lineage):
                kinds = [type(op) for op in c.operations
                         if not isinstance(op, (P.AddParameter, P.RemoveParameter))]
                self.assertEqual(len(kinds), 1)
                self.assertIn(kinds[0], changes)
                self.assertNotIn(P.AddPrecondition, kinds)

    def test_the_order_is_fixed(self) -> None:
        keys = [[c.key for c in K.candidates(P.open_lineage(C.base_document("G3")))]
                for _ in range(2)]
        self.assertEqual(keys[0], keys[1])

    def test_a_redundant_test_of_the_start_model_excludes_nothing(self) -> None:
        """A case that repeats the distribution of the case after it does nothing: its test is
        redundant (T12). The patches elsewhere are still proposed, and so is its removal."""
        clean = P.open_lineage(C.base_document("G3"))
        doc = C.base_document("G3")
        node, _, _, cases = next(x for x in lists_of(doc) if x[0].endswith("signal"))
        extra = next(a for a in brute_atoms(doc, doc["domain"]["skills"][1])
                     if a.get("literal", {}).get("name") == "fen")
        cases.insert(0, {"when": [dict(extra, positive=True)],
                         "distribution": copy.deepcopy(cases[0]["distribution"])})
        cases[1]["when"].append(dict(extra, positive=False))
        idle = P.open_lineage(doc)
        cases.insert(1, copy.deepcopy(cases[0]))                       # and a shadowed case
        shadowed = P.open_lineage(doc)
        self.assertEqual(all_inactive(clean), frozenset())
        self.assertTrue(any(i.startswith(node) for _, i in all_inactive(shadowed)))
        self.sampled(shadowed, "G3", 200)
        for lineage in (idle, shadowed):
            found = {c.key for c in K.candidates(lineage)}
            elsewhere = {c.key for c in K.candidates(clean) if c.node != node}
            self.assertLessEqual(elsewhere, found)

    def test_a_declared_depends_on_bounds_the_new_atoms(self) -> None:
        """`apply` refuses an atom outside a declared `depends_on`; none is proposed."""
        doc = C.base_document("G0")
        skill = doc["domain"]["skills"][0]
        skill["depends_on"] = [{"name": n, "args": ["*"] * k}
                               for n, k in (("rask", 1), ("lum", 1), ("vey", 1), ("brim", 2))]
        everything = sum(1 for _ in K.candidates(P.open_lineage(doc)))
        self.assertEqual(everything, 1449)
        skill["depends_on"][0]["args"] = ["u"]
        self.assertLess(self.compare(P.open_lineage(doc)), everything)

    def test_parameters_of_a_patch(self) -> None:
        """By hand on G0 (`kappa` in two outcome cases, `sigma` in two observation cases, `zeta`
        in the hidden prior): one last use is removed with its parameter, and a parameter unused
        in the start model is left."""
        doc = C.base_document("G0")
        doc["domain"]["parameters"].append({"name": "learned_1", "prior": {"beta": ["1", "1"]}})
        lineage = P.open_lineage(doc)
        node = "Tweak/outcome"
        first, _, last = lineage.ids(node)
        by_key = {c.key: c for c in K.candidates(lineage)}
        self.assertEqual({op.name for c in by_key.values() for op in c.operations
                          if isinstance(op, P.AddParameter)}, {"learned_2"})
        self.assertFalse(any(isinstance(op, P.RemoveParameter) for c in by_key.values()
                             for op in c.operations))
        lineage = commit(lineage, K.Candidate((P.SetDistribution(node, first,
                                                                 Deterministic("took")),)))
        gone = [c for c in K.candidates(lineage) if P.RemoveParameter("kappa") in c.operations]
        self.assertTrue(gone)
        self.assertTrue(all(c.case == last and c.operations[-1] == P.RemoveParameter("kappa")
                            for c in gone))
        self.assertIn((P.AddParameter("learned_2", K.NEW_PRIOR),
                       P.SetDistribution(node, last, Bernoulli("learned_2", "took", "slid")),
                       P.RemoveParameter("kappa")), [c.operations for c in gone])


class TestActivity(unittest.TestCase):

    def test_against_the_graph_on_random_lists(self) -> None:
        """`activity` against `case_status` and `dependencies` on random lists over the atoms of a
        skill, contradictory and shadowed cases included."""
        doc = C.base_document("wedge")
        k = next(i for i, s in enumerate(doc["domain"]["skills"]) if s["name"] == "Goto")
        skill = doc["domain"]["skills"][k]
        rng = random.Random(C.seed_for("wedge", "t13:activity", 0))
        seen = collections.Counter()
        for _ in range(400):
            pool = rng.sample(brute_atoms(doc, skill), 4)
            if rng.random() < 0.5:
                pool[:2] = [{"equals": ["place", p]} for p in ("goal", "handle_left")]
            cases = [{"when": [dict(a, positive=rng.random() < 0.5) if "literal" in a else a
                               for a in rng.sample(pool, rng.randint(1, 3))],
                      "distribution": {"deterministic": rng.choice(["arrived", "refused"])}}
                     for _ in range(rng.randint(1, 4))]
            cases.append({"when": [], "distribution": {"deterministic": "arrived"}})
            skill["outcome_cases"] = cases
            domain, problem = accept(doc, P.LOAD_STAMP)
            graph = build_graph(domain, problem)
            status, effective = K.activity([(c.when, c.distribution)
                                            for c in domain.skill("Goto").outcome_cases])
            self.assertEqual(status, case_status(graph, "Goto/outcome"))
            self.assertEqual(effective, {d.atom: d.effective
                                         for d in dependencies(graph, "Goto/outcome")})
            seen.update(status)
            seen.update(effective.values())
        self.assertGreater(min(seen[x] for x in ("possible", "shadowed", "contradictory", True,
                                                 False)), 20)

    def test_an_equality_excludes_the_others(self) -> None:
        """By hand: a parameter equals one constant only; the sign of a literal is dropped."""
        p = LiftedLiteral(Predicate("p", ("x",)))
        one, two = ParameterEquals("x", "c"), ParameterEquals("x", "d")
        status, effective = K.activity([((one, two), 1), ((p,), 2), ((one, p), 3), ((), 2)])
        self.assertEqual(status, ("contradictory", "possible", "shadowed", "possible"))
        self.assertEqual(effective, {one: False, two: False, p.predicate: False})


class TestImports(unittest.TestCase):

    def test_the_new_modules_import_only_the_standard_library_shared_and_pomdp(self) -> None:
        for module in ("candidates", "score"):
            source = (C.ROOT / "pomdp" / f"{module}.py").read_text(encoding="utf-8")
            tree = ast.parse(source)
            roots = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0)
                    roots.add((node.module or "").split(".")[0])
            self.assertLessEqual(roots, set(sys.stdlib_module_names) | {"shared", "pomdp"})
            self.assertFalse(roots & {"time", "datetime", "random", "os"}, module)
            for word in ("door", "agent", "wedge", "jam", "handle", "shake"):
                self.assertNotIn(word, source.lower(), module)


if __name__ == "__main__":
    unittest.main()
