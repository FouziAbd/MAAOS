"""T12 subtask S1-corpus: the generated base models and the stored models, checked with the
existing tools only and frozen before any graph code exists (ADR T12, decision 11, "The
generated test space"). Offline; standard library and the repository.

The variety and liveness checks read the documents and the loaded models, never the generator's
design table.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unittest
from fractions import Fraction
from typing import Any, Dict, Iterator, List, Set, Tuple
from unittest import mock

from pomdp.compile import compile_tables
from pomdp.dbn import check_dbn
from pomdp.generation import (
    PLACEHOLDER_PROVENANCE,
    PLACEHOLDER_VERSION,
    Stamp,
    accept,
    canonical_key,
    check_document,
    generation_problems,
    interface_of,
)
from pomdp.ground import Grounding, resolve
from pomdp.reference import ReferenceModel
from pomdp.structure import stand_in_domain
from shared.skill_ir import WILDCARD, DomainIR, LiftedLiteral, OutcomeCase, ProblemIR
from shared.versioning import ModelVersion
from tests import t12_corpus as corpus
from tests.t9_curves import written
from tests.t11_structure import reachable

INDICES = tuple(range(12))
DEFAULT_GENERATED = (0, 1, 2, 3)

#: `int.from_bytes(hashlib.sha256(b"t12|G0|model|0").digest()[:8], "big")`.
SEED_G0_MODEL_0 = 13183259889509199044

#: THE FREEZE: sha256 of `canonical_key(generated_document(i))`, i = 0 to 11.
FROZEN_SHA256 = (
    "0b5b1f4d2cfe1291c6a2287e56d513f475491de1fad49ab93cab55aedda7cb3f",  # G0
    "dba1b47b37e4027d6cbc0c293c493a928da4e72c05b17b01f21bd03685f1187d",  # G1
    "01c7edf51694f25dda27172bd6fd4579cc4a8e4bc9d1269a0af9bd928b1352a9",  # G2
    "f58cb3d31f5cf1aa75309e3d5392a6d02ea632519b03407a99404b406f813053",  # G3
    "3b1bb3bb395c639e38fc15b9eddeec47efa933f7d42d5ea196ea94419cf142f8",  # G4
    "9fb74086ff863dceaa422c1816cbaf9d1c80aeec6b7db42dca254a22c0f411dc",  # G5
    "e530e3e79f7658594f2b520b83e97b6c0c533903193fd04d3533ec09a141e2f1",  # G6
    "33d6041e34266c8a21116bb4f5f370f8a39f3c4458ef855ba578a6e4b20d06df",  # G7
    "c0f53544b10ec18f111a7d1a01e57352a7fd406dbec5dabc07111acc79d14d2e",  # G8
    "0e784c07909183a2e4797cb517a2a64a98f2cd364860a7bd9ac0d5152e97fe77",  # G9
    "e92512b8150f132d4bfa28fa912ee3249d301da394151d8b6e9cad7303058e6b",  # G10
    "847ecdb2ca261eace9b25b1c02ba75260375279d6642386613e3c64420bb4167",  # G11
)

#: The stored model documents that `accept` loads, de-duplicated (gate item 2), and how each was
#: first found: an object of a file, an object in a string that is whole JSON, an object found by
#: scanning a string that is not.
STORED_COUNT = 1010
STORED_SPLIT: Dict[str, int] = {"object": 291, "string": 297, "scan": 422}

STAMP = Stamp(ModelVersion(0, "t12-corpus-test"), "a T12 corpus document under test")


def _sha(document: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_key(document).encode("utf-8")).hexdigest()


# ── the variety list, read from a written document ──────────────────────────────────────────
def _effects(skill: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    yield from skill.get("effects", [])
    for o in skill.get("outcomes", []):
        yield from o["effects"]


def _lists(skill: Dict[str, Any]) -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    if skill.get("outcome_cases"):
        yield "outcome", skill["outcome_cases"]
    for cases in skill.get("observation_cases", {}).values():
        yield "observation", cases


def constructs(doc: Dict[str, Any]) -> Set[str]:
    """The constructs of the variety list a written document has, read from the document."""
    d, p = doc["domain"], doc["problem"]
    preds = {x["name"]: x for x in d["predicates"]}
    hidden = {n for n, x in preds.items() if x.get("observable", True) is False}
    static = {n for n, x in preds.items() if x["fluent"] is False}
    constants = {c["name"] for c in d.get("constants", [])}
    F: Set[str] = set()
    if hidden and p["hidden_prior"]:
        F.add("hidden predicate with a hidden prior")
    if static - hidden:
        F.add("observable static predicate")
    if len(d["types"]) == 2:
        F.add("two types")
    for n in hidden & static:
        if not any(e["predicate"]["name"] == n for s in d["skills"] for e in _effects(s)):
            F.add("hidden static predicate")
    for x in d["predicates"]:
        if len(x["param_types"]) == 2 and x["param_types"][0] == x["param_types"][1]:
            F.add("binary predicate over one type")
    uses: Dict[str, int] = {}
    obs_skills = 0
    for s in d["skills"]:
        params = set(s["parameters"])
        if len(s["parameters"]) == 2 and s["parameter_types"][0] == s["parameter_types"][1]:
            F.add("skill with two parameters of the same type")
        if len(s["preconditions"]) >= 2:
            F.add("two positive preconditions")
        neg = s.get("negative_preconditions", [])
        if neg:
            F.add("negative precondition")
        if any("*" in lit["args"] for lit in neg) or any(
                "*" in e["predicate"]["args"] for e in _effects(s) if not e["positive"]):
            F.add("wildcard argument")
        args = [a for lit in list(s["preconditions"]) + list(neg) for a in lit["args"]]
        args += [a for e in _effects(s) for a in e["predicate"]["args"]]
        for _, cases in _lists(s):
            for case in cases:
                for at in case["when"]:
                    args += [at["equals"][1]] if "equals" in at else at["literal"]["args"]
        if any(a in constants and a not in params for a in args):
            F.add("declared constant used in a skill")
        if any(e["positive"] and e["predicate"]["name"] in hidden for e in _effects(s)):
            F.add("effect adds a hidden literal")
        outs = s.get("outcomes", [])
        nominal = s["outcome_label"]
        if outs and outs[0]["label"] != nominal:
            F.add("nominal label not first")
        for o in outs:
            if o["label"] != nominal and o["effects"]:
                F.add("non-nominal outcome with an effect")
            if any(not e["positive"] for e in o["effects"]):
                F.add("named outcome with a delete effect")
            if len(o["effects"]) >= 2:
                F.add("named outcome with two effects")
        oc = s.get("outcome_cases", [])
        if len(outs) == 2 and any("bernoulli" in c["distribution"] for c in oc):
            F.add("two outcomes and a Bernoulli case")
        if len(outs) <= 1 and not oc:
            F.add("single outcome or plain effects")
        if sum(1 for c in oc if c["when"]) >= 2:
            F.add("two conditional outcome cases")
        for i, c in enumerate(oc):
            dist = c["distribution"]
            if c["when"] and "deterministic" in dist:
                F.add("deterministic conditional outcome case")
                if dist["deterministic"] != nominal:
                    F.add("deterministic case to the non-nominal label")
            if "bernoulli" in dist and dist["bernoulli"]["then"] != nominal:
                F.add("Bernoulli whose then is non-nominal")
            if (not c["when"] and i == len(oc) - 1 and "deterministic" in dist
                    and any(o["when"] and "bernoulli" in o["distribution"] for o in oc[:i])):
                F.add("deterministic last case after a conditional Bernoulli")
            if any("literal" in a and a["literal"]["name"] in hidden for a in c["when"]):
                F.add("outcome case tests a hidden predicate")
        if s.get("observation_cases"):
            obs_skills += 1
        else:
            F.add("skill lists no observation case")
        for kind, cases in _lists(s):
            for c in cases:
                if len(c["when"]) >= 2:
                    F.add("case with two atoms")
                for a in c["when"]:
                    if "equals" in a:
                        F.add("parameter = constant atom")
                        if kind == "observation":
                            F.add("parameter = constant in an observation case")
                    else:
                        if not a["positive"]:
                            F.add("negative literal atom")
                        if a["literal"]["name"] in static:
                            F.add("case atom on a static predicate")
                        if kind == "observation" and a["literal"]["name"] in hidden:
                            F.add("observation case tests a hidden predicate")
                        if kind == "observation" and any(
                                e["predicate"]["name"] == a["literal"]["name"]
                                for e in _effects(s)):
                            F.add("observation case tests a predicate the same skill writes")
                bern = c["distribution"].get("bernoulli")
                if bern:
                    q = bern["p"]["parameter"]
                    uses[q] = uses.get(q, 0) + 1
    if obs_skills >= 2:
        F.add("two skills with observation cases")
    if any(v >= 2 for v in uses.values()):
        F.add("named parameter shared by two cases")
    return F


VARIETY = (
    "hidden predicate with a hidden prior", "observable static predicate", "two types",
    "declared constant used in a skill", "negative precondition", "wildcard argument",
    "two outcomes and a Bernoulli case", "deterministic conditional outcome case",
    "parameter = constant atom", "single outcome or plain effects",
    "outcome case tests a hidden predicate", "observation case tests a hidden predicate",
    "skill lists no observation case", "named parameter shared by two cases",
    "two conditional outcome cases",
    "case with two atoms", "negative literal atom", "non-nominal outcome with an effect",
    "nominal label not first", "named outcome with a delete effect",
    "named outcome with two effects", "effect adds a hidden literal", "hidden static predicate",
    "skill with two parameters of the same type", "binary predicate over one type",
    "two positive preconditions", "deterministic case to the non-nominal label",
    "Bernoulli whose then is non-nominal", "case atom on a static predicate",
    "parameter = constant in an observation case", "two skills with observation cases",
    "deterministic last case after a conditional Bernoulli",
    "observation case tests a predicate the same skill writes",
)
DEFAULT_ONLY = ("case with two atoms", "negative literal atom", "non-nominal outcome with an effect",
                "observation case tests a predicate the same skill writes")
#: The (D) items that must also occur in at least three models.
IN_THREE = ("observation case tests a predicate the same skill writes",)


# ── liveness, read from a loaded model with the existing evaluator ─────────────────────────
def _holds(m: ReferenceModel, state: Any, case: Any, binding: Dict[str, str]) -> bool:
    sentinel = OutcomeCase((), case.distribution)
    return m.first_case(state, [case, sentinel], binding) is case


def liveness(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
    """Properties of a model with valued parameters, on its reachable states. A step is
    `executed` when its state is reachable, not a goal state, and the action applies there."""
    states, _ = reachable(domain, problem)
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    executed = [(s, a) for s in states for a in g.actions
                if not g.is_goal(s) and m.applicable(s, a)]
    out: Dict[str, Any] = {"states": len(states), "executed": len(executed)}
    out["every skill executes"] = ({a.skill for _, a in executed}
                                   == {str(sk.name) for sk in domain.skills})
    hidden = {n for n, d in g.predicates.items() if not d.observable}
    if hidden:
        def seen(s: Any, a: Any) -> Dict[Any, Fraction]:
            dist: Dict[Any, Fraction] = {}
            for (post, o), w in m.step(s, a).items():
                key = (frozenset(lit for lit in post if lit[0] not in hidden), o)
                dist[key] = dist.get(key, Fraction(0)) + w
            return dist
        out["hidden matters"] = any(
            s1 != s2 and all(lit[0] in hidden for lit in s1 ^ s2)
            and any(seen(s1, a) != seen(s2, a) for a in g.actions)
            for s1 in states for s2 in states)
    dead: List[str] = []
    order = False
    dependent = False
    for sk in domain.skills:
        name = str(sk.name)
        mine = [(s, a) for s, a in executed if a.skill == name]
        lists = []
        if sk.outcome_cases:
            lists.append(("outcome", sk.outcome_cases, mine))
        posts = [(m.apply(s, a, label), a) for s, a in mine
                 for label, w in m.outcomes(s, a) if w > 0]
        for co in sk.observation_cases:
            lists.append((f"observation {co.channel}", co.cases, posts))
        for kind, cases, pairs in lists:
            conditional = [c for c in cases if c.when]
            for i, case in enumerate(conditional):
                if not any(m.first_case(s, cases, g.binding(a)) is case for s, a in pairs):
                    dead.append(f"{name} {kind} case {i}")
            for i, ci in enumerate(conditional):
                for cj in conditional[i + 1:]:
                    order = order or any(_holds(m, s, ci, g.binding(a))
                                         and _holds(m, s, cj, g.binding(a)) for s, a in pairs)
        # Two executed states of one ground action whose selected distributions differ, and an
        # atom on an observable fluent, in one of the two selected cases, that tells them apart.
        for action in {a for _, a in mine} if sk.outcome_cases else ():
            binding = g.binding(action)
            here = [s for s, a in mine if a == action]
            for s1 in here:
                for s2 in here:
                    if dependent or m.outcomes(s1, action) == m.outcomes(s2, action):
                        continue
                    for case in (m.first_case(s1, sk.outcome_cases, binding),
                                 m.first_case(s2, sk.outcome_cases, binding)):
                        for atom in case.when:
                            if not isinstance(atom, LiftedLiteral):
                                continue
                            decl = g.predicates[str(atom.predicate.name)]
                            lit = (str(atom.predicate.name), resolve(atom.predicate, binding))
                            if (decl.observable and decl.fluent
                                    and (lit in s1) != (lit in s2)):
                                dependent = True
    # The observation is read on the successor: some executed step selects, on its successor,
    # another observation case than the one its own state selects.
    differs = False
    # The joint of successor and channel symbols from `step` is not the product of its two
    # marginals. The symbols only: the visible part of an observation is the successor's
    # observable literals, so it always varies with the successor.
    joint = False
    for s, a in executed:
        sk = next(x for x in domain.skills if str(x.name) == a.skill)
        binding = g.binding(a)
        for co in sk.observation_cases:
            before = m.first_case(s, co.cases, binding)
            differs = differs or any(
                w > 0 and m.first_case(m.apply(s, a, label), co.cases, binding) is not before
                for label, w in m.outcomes(s, a))
        step = m.step(s, a)
        posts: Dict[Any, Fraction] = {}
        obs: Dict[Any, Fraction] = {}
        pairs: Dict[Any, Fraction] = {}
        for (post, (_, symbols)), w in step.items():
            posts[post] = posts.get(post, Fraction(0)) + w
            obs[symbols] = obs.get(symbols, Fraction(0)) + w
            pairs[(post, symbols)] = pairs.get((post, symbols), Fraction(0)) + w
        joint = joint or any(pairs.get((post, o), Fraction(0)) != wp * wo
                             for post, wp in posts.items() for o, wo in obs.items())
    out["observation case differs pre/post"] = differs
    out["joint not a product"] = joint
    out["dead cases"] = dead
    out["order decides"] = order
    out["state-dependent outcome"] = dependent
    return out


def state_literals(domain: DomainIR, problem: ProblemIR) -> int:
    """The ground literals of the state predicates (fluents and hidden statics)."""
    g = Grounding(domain, problem)
    return sum(len(g.all_groundings(name, (WILDCARD,) * decl.arity))
               for name, decl in g.predicates.items() if g.is_state_predicate(name))


def bound_problems(doc: Dict[str, Any]) -> List[str]:
    """The ADR's bounds, counted on a written document."""
    d, p = doc["domain"], doc["problem"]
    errs: List[str] = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            errs.append(what)
    predicates = d["predicates"]
    check(len(d["types"]) in (1, 2), "types")
    check(len(d.get("constants", [])) + len(p["objects"]) <= 4, "objects")
    check(3 <= len(predicates) <= 5, "predicates")
    check(all(len(pr["param_types"]) in (1, 2) for pr in predicates), "arity")
    check(sum(1 for pr in predicates if pr.get("observable", True) is False) <= 1, "hidden")
    check(sum(1 for pr in predicates if pr["fluent"] is False) <= 1, "static")
    channels = d["observation_channels"]
    check(len(channels) == 1 and len(channels[0]["symbols"]) == 2, "channel")
    check(len(d["skills"]) in (2, 3), "skills")
    for s in d["skills"]:
        check(len(s["parameters"]) in (1, 2), f"{s['name']} parameters")
        check(len(s["preconditions"]) + len(s.get("negative_preconditions", [])) <= 2,
              f"{s['name']} preconditions")
        check((len(s.get("outcomes", [])) or 1) in (1, 2), f"{s['name']} outcomes")
        cases = s.get("outcome_cases", [])
        check(sum(1 for c in cases if c["when"]) <= 2, f"{s['name']} outcome cases")
        if len(s.get("outcomes", [])) == 2:
            check(cases[-1]["when"] == [], f"{s['name']} last outcome case")
        for listed in s.get("observation_cases", {}).values():
            check(sum(1 for c in listed if c["when"]) <= 2, f"{s['name']} observation cases")
            check(listed[-1]["when"] == [], f"{s['name']} last observation case")
    check(len(d.get("parameters", [])) <= 3, "named parameters")
    check(len(p["goal"]) == 1, "goal")
    return errs


_WORD = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")


def words(name: str) -> Set[str]:
    """The words of a name: its parts split on `_`, `-` and CamelCase, lower-cased."""
    return {w.lower() for part in re.split(r"[_\-]", name) for w in _WORD.findall(part)}


def vocabulary(doc: Dict[str, Any]) -> Set[str]:
    """Every name a document declares or uses as a name: domain, problem, types, objects,
    predicates, skills, skill parameters, named parameters, channels, symbols, outcome labels."""
    d, p = doc["domain"], doc["problem"]
    names = {d["name"], p["name"]} | set(d["types"])
    names |= {c["name"] for c in d.get("constants", [])} | {o["name"] for o in p["objects"]}
    names |= {pr["name"] for pr in d["predicates"]} | {q["name"] for q in d.get("parameters", [])}
    for ch in d.get("observation_channels", []):
        names |= {ch["name"], *ch["symbols"]}
    for s in d["skills"]:
        names |= {s["name"], s["outcome_label"], *s["parameters"]}
        names |= {o["label"] for o in s.get("outcomes", [])}
    return names


def _loaded(index: int) -> Tuple[DomainIR, ProblemIR]:
    domain, problem = accept(corpus.generated_document(index), STAMP)
    return stand_in_domain(domain), problem


class TestSeedRule(unittest.TestCase):

    def test_seed_of_g0_model_0_is_the_hashlib_value(self) -> None:
        self.assertEqual(corpus.seed_for("G0", "model", 0), SEED_G0_MODEL_0)

    def test_different_texts_give_different_seeds(self) -> None:
        seeds = {corpus.seed_for(b, purpose, i) for b in ("G0", "G1", "jam")
                 for purpose in ("model", "walk") for i in (0, 1)}
        self.assertEqual(len(seeds), 12)

    def test_bases_follow_the_environment_variable(self) -> None:
        self.assertEqual(corpus.DEFAULT_BASES, ("jam", "wedge", "G0", "G1", "G2", "G3"))
        self.assertEqual(corpus.FULL_BASES,
                         ("jam", "wedge") + tuple(f"G{i}" for i in range(12)))
        with mock.patch.dict(os.environ, {corpus.FULL_ENV: "1"}):
            self.assertTrue(corpus.full_run())
            self.assertEqual(corpus.bases(), corpus.FULL_BASES)
            self.assertEqual(len(corpus.bases()), 14)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(corpus.FULL_ENV, None)
            self.assertFalse(corpus.full_run())
            self.assertEqual(corpus.bases(), corpus.DEFAULT_BASES)

    def test_index_out_of_range_is_refused(self) -> None:
        for index in (-1, 12, True):
            with self.assertRaises(ValueError):
                corpus.generated_document(index)


class TestDeterminismAndFreeze(unittest.TestCase):

    def test_two_calls_are_equal(self) -> None:
        for i in INDICES:
            self.assertEqual(canonical_key(corpus.generated_document(i)),
                             canonical_key(corpus.generated_document(i)))

    def test_global_random_state_is_not_read(self) -> None:
        saved = random.getstate()
        try:
            before = [canonical_key(corpus.generated_document(i)) for i in INDICES]
            random.seed(12345)
            after = [canonical_key(corpus.generated_document(i)) for i in INDICES]
        finally:
            random.setstate(saved)
        self.assertEqual(before, after)

    def test_twelve_documents_are_pairwise_different(self) -> None:
        keys = {canonical_key(corpus.generated_document(i)) for i in INDICES}
        self.assertEqual(len(keys), 12)

    def test_the_freeze(self) -> None:
        found = tuple(_sha(corpus.generated_document(i)) for i in INDICES)
        _REPORT["generated documents sha256"] = {f"G{i}": found[i] for i in INDICES}
        self.assertEqual(found, FROZEN_SHA256)


class TestValidity(unittest.TestCase):

    def test_rules_and_generation_rules(self) -> None:
        for i in INDICES:
            document = corpus.generated_document(i)
            self.assertEqual(check_document(document), [], f"G{i}")
            self.assertEqual(generation_problems(document), [], f"G{i}")

    def test_accept_interface_check_dbn_and_tables(self) -> None:
        for i in INDICES:
            with self.subTest(model=f"G{i}"):
                document = corpus.generated_document(i)
                domain, problem = accept(document, STAMP)
                self.assertEqual(check_document(document, interface_of(domain, problem)), [])
                check_dbn(domain)
                valued = stand_in_domain(domain)
                tables = compile_tables(valued, problem)
                states, actions = reachable(valued, problem)
                self.assertEqual(tables.actions, actions)
                # A compiled state is a reachable literal state with its no-op bit (ADR T1
                # Amendment 1): bit off for an initial state or a successor of an executed
                # step, bit on for a state where some action is a no-op (a goal state, or an
                # action that does not apply). So each reachable state is there once or twice.
                self.assertTrue(len(states) <= len(tables.states) <= 2 * len(states))
                g = Grounding(valued, problem)
                m = ReferenceModel(g)
                off = {s for s, _ in g.initial_support()} | {
                    m.apply(s, a, label) for s in states for a in g.actions
                    if not g.is_goal(s) and m.applicable(s, a)
                    for label, w in m.outcomes(s, a) if w > 0}
                on = {s for s in states
                      if g.is_goal(s) or not all(m.applicable(s, a) for a in g.actions)}
                self.assertEqual(len(tables.states), len(off) + len(on))
                self.assertEqual(len(tables.T), len(actions))

    def test_written_form_of_the_loaded_model_is_the_document(self) -> None:
        # `accept` stamps model_version and provenance; they are put back to the interface's
        # placeholders as `tests.t11_runs.true_document` does.
        for i in INDICES:
            again = written(*accept(corpus.generated_document(i), STAMP))
            again["domain"]["model_version"] = PLACEHOLDER_VERSION
            again["domain"]["provenance"] = dict(PLACEHOLDER_PROVENANCE)
            self.assertEqual(canonical_key(again), canonical_key(corpus.generated_document(i)),
                             f"G{i}")


class TestBounds(unittest.TestCase):

    def test_bounds_on_the_document(self) -> None:
        for i in INDICES:
            self.assertEqual(bound_problems(corpus.generated_document(i)), [], f"G{i}")

    def test_at_most_six_ground_state_literals(self) -> None:
        for i in INDICES:
            self.assertLessEqual(state_literals(*_loaded(i)), 6, f"G{i}")

    def test_reachable_states_actions_and_non_degeneracy(self) -> None:
        for i in INDICES:
            with self.subTest(model=f"G{i}"):
                valued, problem = _loaded(i)
                states, actions = reachable(valued, problem)
                self.assertTrue(2 <= len(states) <= 64, len(states))
                self.assertGreaterEqual(len(actions), 2)
                g = Grounding(valued, problem)
                m = ReferenceModel(g)
                initial = [s for s, _ in g.initial_support()]
                self.assertFalse(any(g.is_goal(s) for s in initial))
                self.assertTrue(any(m.applicable(s, a) and any(
                    w > 0 and m.apply(s, a, label) != s for label, w in m.outcomes(s, a))
                    for s in initial for a in g.actions))


class TestLiveness(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.found = {i: liveness(*_loaded(i)) for i in INDICES}

    def test_every_skill_executes(self) -> None:
        for i in INDICES:
            self.assertTrue(self.found[i]["every skill executes"], f"G{i}")

    def test_the_hidden_predicate_matters(self) -> None:
        for i in INDICES:
            if "hidden matters" in self.found[i]:
                self.assertTrue(self.found[i]["hidden matters"], f"G{i}")

    def test_every_conditional_case_is_selected(self) -> None:
        for i in INDICES:
            self.assertEqual(self.found[i]["dead cases"], [], f"G{i}")

    def test_default_bases_are_state_dependent_and_order_decides(self) -> None:
        for i in DEFAULT_GENERATED:
            with self.subTest(model=f"G{i}"):
                found = self.found[i]
                self.assertTrue(found["state-dependent outcome"])
                self.assertTrue(found["order decides"])
                self.assertGreaterEqual(found["states"], 8)
                self.assertGreaterEqual(found["executed"], 10)

    def test_the_observation_case_changes_across_the_step(self) -> None:
        # Gate item 5 is about the two slices: in at least three models, one of G0 to G3 among
        # them, an executed step selects another observation case on its successor than on
        # its own state.
        holds = [i for i in INDICES if self.found[i]["observation case differs pre/post"]]
        self.assertGreaterEqual(len(holds), 3, holds)
        self.assertTrue(set(holds) & set(DEFAULT_GENERATED), holds)

    def test_the_joint_of_successor_and_observation_is_not_a_product(self) -> None:
        holds = [i for i in INDICES if self.found[i]["joint not a product"]]
        self.assertGreaterEqual(len(holds), 3, holds)
        self.assertTrue(set(holds) & set(DEFAULT_GENERATED), holds)

    def test_eight_models_are_state_dependent(self) -> None:
        self.assertGreaterEqual(sum(1 for i in INDICES
                                    if self.found[i]["state-dependent outcome"]), 8)


class TestVocabularyAndVariety(unittest.TestCase):

    def test_no_word_is_shared_with_the_door_models(self) -> None:
        doors = {w for key in corpus.DOORS for n in vocabulary(corpus.base_document(key))
                 for w in words(n)}
        self.assertIn("stuck", doors)
        for i in INDICES:
            mine = {w for n in vocabulary(corpus.generated_document(i)) for w in words(n)}
            self.assertEqual(mine & doors, set(), f"G{i}")

    def test_words(self) -> None:
        self.assertEqual(words("stuck_on"), {"stuck", "on"})
        self.assertEqual(words("CooperateOpen"), {"cooperate", "open"})
        self.assertEqual(words("t12-g0-task"), {"t12", "g0", "task"})

    def test_each_construct_occurs_in_at_least_two_models(self) -> None:
        found = [constructs(corpus.generated_document(i)) for i in INDICES]
        for construct in VARIETY:
            models = [i for i in INDICES if construct in found[i]]
            self.assertGreaterEqual(len(models), 2, f"{construct}: {models}")
            if construct in DEFAULT_ONLY:
                self.assertTrue(set(models) & set(DEFAULT_GENERATED), construct)
            if construct in IN_THREE:
                self.assertGreaterEqual(len(models), 3, f"{construct}: {models}")


class TestBaseModels(unittest.TestCase):

    def test_every_parameter_has_its_stand_in_value(self) -> None:
        # One over the odd primes, by parameter name (ADR T11, decision 1), written out.
        domain, problem = corpus.base_model("jam")
        problem.validate(domain)
        self.assertEqual({q.name: q.value for q in domain.parameters},
                         {"jam_prior": Fraction(1, 3), "pull_success": Fraction(1, 5),
                          "rattle_accuracy": Fraction(1, 7), "shake_success": Fraction(1, 11)})
        domain, _ = corpus.base_model("G0")
        self.assertEqual({q.name: q.value for q in domain.parameters},
                         {"kappa": Fraction(1, 3), "sigma": Fraction(1, 5),
                          "zeta": Fraction(1, 7)})
        for name in corpus.FULL_BASES:
            domain, problem = corpus.base_model(name)
            problem.validate(domain)
            self.assertTrue(all(q.value is not None for q in domain.parameters), name)

    def test_base_document_is_a_fresh_copy(self) -> None:
        for name in ("jam", "G0"):
            first = corpus.base_document(name)
            key = canonical_key(first)
            first["domain"]["skills"].clear()
            first["problem"]["goal"] = []
            self.assertEqual(canonical_key(corpus.base_document(name)), key)

    def test_unknown_base_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            corpus.base_document("G12")


class TestStoredDocuments(unittest.TestCase):

    def test_count_and_split_are_pinned(self) -> None:
        self.assertEqual(len(corpus.stored_documents()), STORED_COUNT)
        split: Dict[str, int] = {}
        for _, _, kind in corpus._stored():
            split[kind] = split.get(kind, 0) + 1
        _REPORT["stored documents"] = {"count": len(corpus.stored_documents()), "split": split}
        self.assertEqual(split, STORED_SPLIT)

    def test_closed_list_of_roots(self) -> None:
        for path in ("docs/thesis/results/t9/a.json", "docs/thesis/results/t10/runs/a.jsonl",
                     "docs/thesis/results/t11/results.json", "docs/thesis/spikes/g0/x.json",
                     "domains/cooperative_grid_po/artifacts/a.json",
                     "tests/pomdp_artifacts/a.json"):
            self.assertTrue(corpus.is_walked(path), path)
        for path in ("docs/thesis/results/t12/results.json", "docs/thesis/results/t13/a.json",
                     "docs/thesis/results/t8/a.json", "docs/thesis/results/t11/notes.md",
                     "domains/cooperative_grid_po/model.json", "tests/a.json"):
            self.assertFalse(corpus.is_walked(path), path)
        self.assertTrue(all(corpus.is_walked(n.split("#")[0])
                            for n, _ in corpus.stored_documents()))

    def test_strings_are_scanned_for_every_object(self) -> None:
        model = corpus.base_document("G2")
        reply = ("Current model: " + json.dumps({"note": 1}) + " and then "
                 + json.dumps(model) + "\n```json\n" + json.dumps(model) + "\n``` done {")
        found: List[Tuple[str, Dict[str, Any]]] = []
        corpus._candidates({"answer": reply, "whole": json.dumps(model)}, found)
        self.assertEqual([k for k, _ in found], ["scan", "scan", "string"])
        self.assertTrue(all(canonical_key(d) == canonical_key(model) for _, d in found))

    def test_every_entry_loads_through_accept(self) -> None:
        for name, document in corpus.stored_documents():
            with self.subTest(stored=name):
                accept(document, STAMP)

    def test_names_unique_and_keys_unique(self) -> None:
        stored = corpus.stored_documents()
        self.assertEqual(len({n for n, _ in stored}), len(stored))
        self.assertEqual(len({canonical_key(d) for _, d in stored}), len(stored))

    def test_two_walks_give_the_same_list(self) -> None:
        first = corpus.stored_documents()
        walked = corpus._stored.__wrapped__()  # a second walk, past the cache
        self.assertEqual([(n, canonical_key(d)) for n, d in first],
                         [(n, key) for n, key, _ in walked])

    def test_entries_are_fresh_copies(self) -> None:
        first = corpus.stored_documents()
        _, document = first[0]
        key = canonical_key(document)
        document["domain"].clear()
        self.assertEqual(canonical_key(corpus.stored_documents()[0][1]), key)


#: What the module writes to `MAAOS_T12_REPORT` (S4, the results file of the gate): the counts
#: and digests it already pins, as computed.
_REPORT: Dict[str, Any] = {}


def tearDownModule() -> None:
    import os
    path = os.environ.get("MAAOS_T12_REPORT")
    if path and _REPORT:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_REPORT, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
