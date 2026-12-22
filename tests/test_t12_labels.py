"""T12 S1b: the activity of a case, the dependency labels, the coverage of `depends_on` and the
parents the graph lists for a target (`pomdp/graph.py`), gate G-C items 4, 11a and 11b (ADR T12,
decisions 4 and 6; Amendment 1).

Data: items 4 and 11a are `built`: small documents written in this file and loaded by `accept`
(the frozen base models have no contradictory, shadowed or redundant case). Item 11b runs on
the base models of `tests.t12_corpus.bases()` (the door models and `G0` to `G3` by default,
`G0` to `G11` with `MAAOS_T12_FULL=1`). The old side of item 11b is `pomdp.structure` (`_View`,
`minimal_sets`, `edge_set`) on the states the reference evaluator reaches; `pomdp.graph`
imports neither.

Every expected value below is a literal of this file or a value computed by the other side.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import unittest
from collections import deque
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from pomdp import case_activity as package_case_activity
from pomdp import check_coverage as package_check_coverage
from pomdp import listed_parents as package_listed_parents
from pomdp import case_status as package_case_status
from pomdp.generation import Stamp, accept
from pomdp.graph import (
    Coverage,
    Dependency,
    Graph,
    GraphError,
    ObservationModel,
    OutcomeModel,
    build_graph,
    case_activity,
    case_status,
    check_coverage,
    coverage,
    covers,
    dependencies,
    listed_parents,
    written_edge_triples,
    written_view,
)
from pomdp.ground import GroundAction, GroundLiteral, Grounding, State, literal_text
from pomdp.reference import ReferenceModel
from pomdp.structure import CHANGE, _View, edge_set, minimal_sets, stand_in_domain
from shared.skill_ir import DomainIR, ParameterEquals, Predicate, ProblemIR
from shared.versioning import ModelVersion
from tests import t12_corpus as corpus

BASES = corpus.bases()
STAMP = Stamp(ModelVersion(0, "t12-labels-test"), "a T12 labels test model")

#: Per default base model, sha256 over the sorted list of its node digests, recorded from the
#: graph module as committed in S1a (3178d2f), before S1b touched it.
NODE_DIGESTS = {
    "jam": "ade83cd2facc31b63f1198d722ea5622c4852de3d69797c62eba8c5a7d92e714",
    "wedge": "c3380730a27adf82e9e88811d06a8ef4d2613425ec782f287e33d2f9c6ac5ce1",
    "G0": "a23db0409be0dc1dac1c6252ccfde950de233282873a759cae50d843b4864186",
    "G1": "0a778716d2d778f993ed913d3b3935f368817073fb3ec2734e7597445223fe92",
    "G2": "80f7b4b0a85af39e00572a1c34ebd2ad671bf498960a75632f68dfa3894f3ab6",
    "G3": "3842380898975e2740cf191299aa67650f7d4feef05201514a50a8edf5a4b525",
}
#: Per base model (measured in S1b; the base models are frozen): the minimal difference sets
#: of the edge view on the reachable states, the cases of its decision lists (all active),
#: the written dependencies of its applicable, outcome and observation nodes (all effective).
MINIMAL_SETS = {"jam": 115, "wedge": 127, "G0": 21, "G1": 17, "G2": 16, "G3": 24, "G4": 20,
                "G5": 25, "G6": 19, "G7": 16, "G8": 12, "G9": 30, "G10": 22, "G11": 16}
ACTIVE_CASES = {"jam": 15, "wedge": 17, "G0": 7, "G1": 6, "G2": 7, "G3": 6, "G4": 6, "G5": 7,
                "G6": 6, "G7": 8, "G8": 4, "G9": 5, "G10": 3, "G11": 5}
DEPENDENCIES = {"jam": 22, "wedge": 25, "G0": 7, "G1": 6, "G2": 5, "G3": 8, "G4": 7, "G5": 7,
                "G6": 7, "G7": 8, "G8": 3, "G9": 5, "G10": 3, "G11": 5}
WEDGE_JSON_SHA = "c8d13ffafa8c64930b9e5fcd78f95fe564e229e007a5b26ea2f3880d710c8c1e"


# ── the built documents ─────────────────────────────────────────────────────────────────────
def lit(name: str, *args: str, pos: bool = True) -> Dict[str, Any]:
    return {"literal": {"name": name, "args": list(args)}, "positive": pos}


def eq(parameter: str, constant: str) -> Dict[str, Any]:
    return {"equals": [parameter, constant]}


def det(label: str) -> Dict[str, Any]:
    return {"deterministic": label}


def ber(p: str, then: str, other: str) -> Dict[str, Any]:
    return {"bernoulli": {"p": {"parameter": p}, "then": then, "else": other}}


def pat(name: str, *args: str) -> Dict[str, Any]:
    return {"name": name, "args": list(args)}


Cases = Sequence[Tuple[List[Dict[str, Any]], Dict[str, Any]]]


def document(cases: Cases, obs: Optional[Cases] = None, pre: Sequence[Dict[str, Any]] = (),
             neg: Optional[Sequence[Dict[str, Any]]] = None,
             depends_on: Optional[List[Dict[str, Any]]] = None,
             extra_predicates: Sequence[str] = (), horn: Optional[Cases] = None,
             mark_pre: Sequence[Dict[str, Any]] = (),
             mark_depends_on: Optional[List[Dict[str, Any]]] = None,
             extra_skills: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """A small declared model. Predicates: `p`, `q` fluents and `h` a hidden static over `cell`;
    `s` an observable static over `cell` (true of `c1`); `r` a fluent over `one`, a type with
    the single constant `o1`. `Act(x)` carries the written parts under test (outcomes `yes`,
    which adds `q(x)`, and `no`); `Mark`, `Unmark` and `Reset` change `p` and `q`; `Poke(y)`
    reads `r(y)` and `not r(o1)`, the same ground literal under the only binding there is.
    `flag` is a fluent with no argument that no skill reads. Two channels: `bell` (Act's `obs`)
    and `horn` (Act's `horn`). `Mark` may carry preconditions and a declaration of its own."""
    act: Dict[str, Any] = {
        "name": "Act", "parameters": ["x"], "parameter_types": ["cell"],
        "preconditions": list(pre), "effects": [], "outcome_label": "yes",
        "outcomes": [{"label": "yes", "effects": [{"predicate": pat("q", "x"), "positive": True}]},
                     {"label": "no", "effects": []}],
        "outcome_cases": [{"when": w, "distribution": d} for w, d in cases]}
    if neg is not None:
        act["negative_preconditions"] = list(neg)
    observation: Dict[str, Any] = {}
    if obs is not None:
        observation["bell"] = [{"when": w, "distribution": d} for w, d in obs]
    if horn is not None:
        observation["horn"] = [{"when": w, "distribution": d} for w, d in horn]
    if observation:
        act["observation_cases"] = observation
    if depends_on is not None:
        act["depends_on"] = depends_on

    def simple(name: str, predicate: str, positive: bool) -> Dict[str, Any]:
        return {"name": name, "parameters": ["x"], "parameter_types": ["cell"],
                "preconditions": [], "outcome_label": "done",
                "effects": [{"predicate": pat(predicate, "x"), "positive": positive}]}

    poke = {"name": "Poke", "parameters": ["y"], "parameter_types": ["one"], "preconditions": [],
            "effects": [], "outcome_label": "yes",
            "outcomes": [{"label": "yes",
                          "effects": [{"predicate": pat("r", "y"), "positive": True}]},
                         {"label": "no", "effects": []}],
            "outcome_cases": [{"when": [lit("r", "y"), lit("r", "o1", pos=False)],
                               "distribution": det("yes")},
                              {"when": [], "distribution": ber("kappa", "yes", "no")}]}
    predicates = [{"name": "p", "param_types": ["cell"], "fluent": True},
                  {"name": "q", "param_types": ["cell"], "fluent": True},
                  {"name": "h", "param_types": ["cell"], "fluent": False, "observable": False},
                  {"name": "s", "param_types": ["cell"], "fluent": False},
                  {"name": "r", "param_types": ["one"], "fluent": True}]
    predicates += [{"name": n, "param_types": ["cell"], "fluent": True} for n in extra_predicates]
    predicates += [{"name": "flag", "param_types": [], "fluent": True}]
    mark = simple("Mark", "p", True)
    mark["preconditions"] = list(mark_pre)
    if mark_depends_on is not None:
        mark["depends_on"] = mark_depends_on
    return {
        "domain": {
            "name": "t12-labels", "model_version": "built.r0", "types": ["cell", "one"],
            "predicates": predicates,
            "skills": [act, mark, simple("Unmark", "p", False),
                       simple("Reset", "q", False), poke] + list(extra_skills),
            "constants": [{"name": "c1", "type": "cell"}, {"name": "c2", "type": "cell"},
                          {"name": "o1", "type": "one"}],
            "parameters": [{"name": n, "prior": {"beta": ["1", "1"]}}
                           for n in ("kappa", "sigma", "zeta")],
            "observation_channels": [{"name": "bell", "symbols": ["ding", "dong"]},
                                     {"name": "horn", "symbols": ["toot", "hush"]}],
            "provenance": {"source": "built", "model_version": "built.r0"}},
        "problem": {
            "name": "t12-labels-task", "domain": "t12-labels", "objects": [],
            "init": [pat("s", "c1")],
            "hidden_prior": [{"literal": pat("h", "c1"), "p": {"parameter": "zeta"}}],
            "goal": [pat("q", "c1")],
            "rewards": {"step": "-1/20", "goal": "1", "skills": {}}, "discount": "9/10"}}


def loaded(doc: Dict[str, Any]) -> Tuple[DomainIR, ProblemIR]:
    domain, problem = accept(doc, STAMP)
    return stand_in_domain(domain), problem


def built(doc: Dict[str, Any]) -> Tuple[Graph, Grounding]:
    domain, problem = loaded(doc)
    return build_graph(domain, problem), Grounding(domain, problem)


def reachable(domain: DomainIR, problem: ProblemIR) -> List[State]:
    """The literal states the reference evaluator reaches from `initial_support`, every state
    expanded with every ground action; in discovery order."""
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    seen = [s for s, _ in g.initial_support()]
    known = set(seen)
    queue = deque(seen)
    while queue:
        s = queue.popleft()
        for a in g.actions:
            for (post, _), _p in m.step(s, a).items():
                if post not in known:
                    known.add(post)
                    seen.append(post)
                    queue.append(post)
    return seen


def activity(doc: Dict[str, Any], node: str) -> Tuple[str, ...]:
    domain, problem = loaded(doc)
    graph = build_graph(domain, problem)
    return case_activity(graph, Grounding(domain, problem), node, reachable(domain, problem))


def P(name: str, *args: str) -> Predicate:
    return Predicate(name, tuple(args))  # type: ignore[arg-type]


def dep(node: str, atom: Any, effective: bool, inactive: Optional[str],
        declared: str = "not_declared") -> Dependency:
    return Dependency(node, atom, True, effective, inactive, declared)


OUT = "Act/outcome"
OBS = "Act/observation/bell"
APP = "Act/applicable"


# ── item 4: the activity of a case ──────────────────────────────────────────────────────────
class TestActivity(unittest.TestCase):

    def test_package_exports_the_four_functions(self) -> None:
        self.assertIs(package_case_status, case_status)
        self.assertIs(package_case_activity, case_activity)
        self.assertIs(package_check_coverage, check_coverage)
        self.assertIs(package_listed_parents, listed_parents)
        import pomdp
        for name in ("dependencies", "coverage", "Dependency", "Coverage"):
            self.assertNotIn(name, pomdp.__all__)
            self.assertFalse(hasattr(pomdp, name), name)

    def test_contradictory_literal(self) -> None:
        doc = document([([lit("p", "x"), lit("p", "x", pos=False)], det("yes")), ([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("contradictory", "possible"))
        self.assertEqual(activity(doc, OUT), ("contradictory", "active"))
        self.assertEqual(dependencies(graph, OUT),
                         (dep(OUT, P("p", "x"), False, "contradictory"),))
        act = [w for w in written_view(graph) if w.skill == "Act"][0]
        self.assertEqual(act.outcome_parents, ("p(x)", "not p(x)"))
        self.assertIn(("Act", "outcome", "p(x)"), written_edge_triples(graph))

    def test_contradictory_parameter(self) -> None:
        doc = document([([eq("x", "c1"), eq("x", "c2")], det("yes")), ([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("contradictory", "possible"))
        self.assertEqual(activity(doc, OUT), ("contradictory", "active"))
        self.assertEqual(dependencies(graph, OUT),
                         (dep(OUT, ParameterEquals("x", "c1"), False, "contradictory",
                              "not_applicable"),
                          dep(OUT, ParameterEquals("x", "c2"), False, "contradictory",
                              "not_applicable")))
        act = [w for w in written_view(graph) if w.skill == "Act"][0]
        self.assertEqual(act.outcome_parents, ("x = c1", "x = c2"))

    def test_one_parameter_test_alone_is_possible(self) -> None:
        # The other side of "a parameter equals at most one constant": one test, two values.
        doc = document([([eq("x", "c1")], det("yes")), ([eq("x", "c2")], det("no")),
                        ([], det("yes"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible", "possible", "possible"))
        self.assertEqual(activity(doc, OUT), ("active", "active", "unreached"))

    def test_shadowed_by_one_earlier_case(self) -> None:
        doc = document([([lit("p", "x")], det("yes")),
                        ([lit("p", "x"), lit("q", "x")], det("no")),
                        ([], ber("kappa", "yes", "no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible", "shadowed", "possible"))
        self.assertEqual(activity(doc, OUT), ("active", "shadowed", "active"))
        self.assertEqual(dependencies(graph, OUT),
                         (dep(OUT, P("p", "x"), True, None),
                          dep(OUT, P("q", "x"), False, "shadowed")))
        self.assertIn(("Act", "outcome", "q(x)"), written_edge_triples(graph))
        act = [w for w in written_view(graph) if w.skill == "Act"][0]
        self.assertEqual(act.outcome_parents, ("p(x)", "q(x)"))

    def test_shadowed_by_several_together_on_a_hidden_static(self) -> None:
        # `h` is a hidden static; the second case reads its negation. No single earlier case
        # covers the third case, the first two together do.
        doc = document([([lit("h", "x")], det("yes")), ([lit("h", "x", pos=False)], det("no")),
                        ([lit("q", "x")], det("yes")), ([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible", "possible", "shadowed", "shadowed"))
        self.assertEqual(activity(doc, OUT), ("active", "active", "shadowed", "shadowed"))
        self.assertEqual(dependencies(graph, OUT),
                         (dep(OUT, P("h", "x"), True, None),
                          dep(OUT, P("q", "x"), False, "shadowed")))
        self.assertIn(("Act", "outcome", "q(x)"), written_edge_triples(graph))
        act = [w for w in written_view(graph) if w.skill == "Act"][0]
        self.assertEqual(act.outcome_parents, ("h(x)", "not h(x)", "q(x)"))

    def test_negative_hidden_static_alone_is_active(self) -> None:
        # `not h(x)` first: `h(c2)` has no prior, so Act(c2) selects it; Act(c1) with h(c1)
        # selects the default.
        doc = document([([lit("h", "x", pos=False)], det("no")), ([], det("yes"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible", "possible"))
        self.assertEqual(activity(doc, OUT), ("active", "active"))

    def test_possible_and_unreached(self) -> None:
        # `h(c2)` has no prior: it never holds on the instance.
        doc = document([([lit("h", "c2")], det("yes")), ([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible", "possible"))
        self.assertEqual(activity(doc, OUT), ("unreached", "active"))
        self.assertEqual(dependencies(graph, OUT), (dep(OUT, P("h", "c2"), True, None),))
        self.assertIn(("Act", "outcome", "h(c2)"), written_edge_triples(graph))
        act = [w for w in written_view(graph) if w.skill == "Act"][0]
        self.assertEqual(act.outcome_parents, ("h(c2)",))

    def test_unreached_because_two_patterns_are_one_ground_literal(self) -> None:
        # Poke(y): `r(y)` and `not r(o1)` are two patterns, so possible over the atoms; `one`
        # has the single object `o1`, so under every binding they are one ground literal.
        doc = document([([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, "Poke/outcome"), ("possible", "possible"))
        self.assertEqual(activity(doc, "Poke/outcome"), ("unreached", "active"))
        self.assertEqual(dependencies(graph, "Poke/outcome"),
                         (dep("Poke/outcome", P("r", "y"), True, None),
                          dep("Poke/outcome", P("r", "o1"), True, None)))
        poke = [w for w in written_view(graph) if w.skill == "Poke"][0]
        self.assertEqual(poke.outcome_parents, ("r(y)", "not r(o1)"))
        self.assertLessEqual({("Poke", "outcome", "r(y)"), ("Poke", "outcome", "r(o1)")},
                             written_edge_triples(graph))

    def test_active(self) -> None:
        doc = document([([lit("p", "x")], det("yes")), ([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible", "possible"))
        self.assertEqual(activity(doc, OUT), ("active", "active"))

    def test_observation_cases_are_read_on_the_next_state(self) -> None:
        # The outcome always adds q(x): on the next state `not q(x)` never holds, though it
        # holds on many pre-states.
        doc = document([([], det("yes"))],
                       obs=[([lit("q", "x", pos=False)], det("dong")), ([], det("ding"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OBS), ("possible", "possible"))
        self.assertEqual(activity(doc, OBS), ("unreached", "active"))

    def test_observation_cases_shadowed_and_active(self) -> None:
        doc = document([([], ber("kappa", "yes", "no"))],
                       obs=[([lit("q", "x")], det("ding")), ([lit("q", "x", pos=False)], det("dong")),
                            ([], det("ding"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OBS), ("possible", "possible", "shadowed"))
        self.assertEqual(activity(doc, OBS), ("active", "active", "shadowed"))

    def test_a_node_without_a_list_has_no_status(self) -> None:
        graph, _ = built(document([([], det("no"))]))
        with self.assertRaises(GraphError):
            case_status(graph, "Mark/outcome")
        with self.assertRaises(GraphError):
            case_status(graph, APP)

    def test_more_than_sixteen_atoms_are_refused(self) -> None:
        names = [f"z{i}" for i in range(17)]
        doc = document([([lit(n, "x")], det("yes")) for n in names] + [([], det("no"))],
                       extra_predicates=names)
        graph, _ = built(doc)
        with self.assertRaisesRegex(GraphError, "17 distinct atoms"):
            case_status(graph, OUT)
        with self.assertRaisesRegex(GraphError, "17 distinct atoms"):
            dependencies(graph, OUT)
        pre = document([([], det("no"))], pre=[pat(n, "x") for n in names],
                       extra_predicates=names)
        with self.assertRaisesRegex(GraphError, "17 distinct atoms"):
            dependencies(built(pre)[0], APP)

    def test_sixteen_atoms_are_enumerated(self) -> None:
        names = [f"z{i}" for i in range(16)]
        doc = document([([lit(n, "x")], det("yes")) for n in names] + [([], det("no"))],
                       extra_predicates=names)
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible",) * 17)

    def test_activity_on_the_base_models(self) -> None:
        # The frozen base models: every case of every list is active on the reachable states.
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                graph = _graph(name)
                g = Grounding(domain, problem)
                states = _states(name)
                found: List[str] = []
                for node in graph.nodes:
                    m = node.model
                    if isinstance(m, (OutcomeModel, ObservationModel)) and m.cases:
                        values = case_activity(graph, g, node.id, states)
                        self.assertEqual(len(values), len(m.cases))
                        found += values
                self.assertEqual(len(found), ACTIVE_CASES[name])
                self.assertEqual(set(found), {"active"})

    def test_every_written_dependency_of_the_base_models_is_effective(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                graph = _graph(name)
                found = [d for node in graph.nodes
                         if node.kind in ("applicable", "outcome", "observation")
                         for d in dependencies(graph, node.id)]
                self.assertEqual(len(found), DEPENDENCIES[name])
                self.assertTrue(all(d.effective and d.inactive is None for d in found))

    def test_wrong_grounding_is_refused(self) -> None:
        graph = _graph("wedge")
        jam = Grounding(*_model("jam"))
        with self.assertRaisesRegex(GraphError, "grounding"):
            case_activity(graph, jam, "Goto/outcome", [])
        with self.assertRaisesRegex(GraphError, "grounding"):
            listed_parents(graph, jam, jam.actions[0], "applicable")
        domain, problem = _model("wedge")
        renamed = Grounding(domain, dataclasses.replace(problem, name="another-task"))
        with self.assertRaisesRegex(GraphError, "grounding"):
            case_activity(graph, renamed, "Goto/outcome", [])
        with self.assertRaisesRegex(GraphError, "grounding"):
            listed_parents(graph, renamed, renamed.actions[0], "applicable")


# ── item 11a: the dependency labels and the coverage of `depends_on` ─────────────────────────
class TestLabels(unittest.TestCase):

    def test_redundant_deterministic(self) -> None:
        graph, _ = built(document([([lit("p", "x")], det("yes")), ([], det("yes"))]))
        self.assertEqual(dependencies(graph, OUT), (dep(OUT, P("p", "x"), False, "redundant"),))

    def test_distribution_compared_by_form_labels_and_parameter(self) -> None:
        same = document([([lit("p", "x")], ber("kappa", "yes", "no")),
                         ([], ber("kappa", "yes", "no"))])
        other_parameter = document([([lit("p", "x")], ber("sigma", "yes", "no")),
                                    ([], ber("kappa", "yes", "no"))])
        other_labels = document([([lit("p", "x")], ber("kappa", "no", "yes")),
                                 ([], ber("kappa", "yes", "no"))])
        other_form = document([([lit("p", "x")], det("yes")), ([], ber("kappa", "yes", "no"))])
        self.assertEqual(dependencies(built(same)[0], OUT),
                         (dep(OUT, P("p", "x"), False, "redundant"),))
        for doc in (other_parameter, other_labels, other_form):
            self.assertEqual(dependencies(built(doc)[0], OUT),
                             (dep(OUT, P("p", "x"), True, None),))

    def test_each_reason(self) -> None:
        graph, _ = built(document([([lit("q", "x")], det("yes")),
                                   ([lit("q", "x", pos=False)], det("no")),
                                   ([lit("p", "x")], det("yes")),
                                   ([lit("s", "x"), lit("s", "x", pos=False)], det("yes")),
                                   ([], det("no"))]))
        self.assertEqual(dependencies(graph, OUT),
                         (dep(OUT, P("q", "x"), True, None),
                          dep(OUT, P("p", "x"), False, "shadowed"),
                          dep(OUT, P("s", "x"), False, "contradictory")))

    def test_an_atom_in_a_contradictory_and_a_shadowed_case_is_shadowed(self) -> None:
        graph, _ = built(document([([lit("q", "x")], det("yes")),
                                   ([lit("q", "x", pos=False)], det("no")),
                                   ([lit("p", "x"), lit("p", "x", pos=False)], det("yes")),
                                   ([lit("p", "x")], det("no")),
                                   ([], det("no"))]))
        self.assertEqual(case_status(graph, OUT),
                         ("possible", "possible", "contradictory", "shadowed", "shadowed"))
        self.assertEqual(dependencies(graph, OUT),
                         (dep(OUT, P("q", "x"), True, None),
                          dep(OUT, P("p", "x"), False, "shadowed")))

    def test_observation_node_labels(self) -> None:
        graph, _ = built(document([([], det("yes"))],
                                  obs=[([lit("q", "x")], det("ding")),
                                       ([lit("p", "x")], det("ding")), ([], det("dong"))]))
        self.assertEqual(dependencies(graph, OBS),
                         (dep(OBS, P("q", "x"), True, None), dep(OBS, P("p", "x"), True, None)))
        self.assertEqual(dependencies(graph, "Mark/observation/bell"), ())

    def test_applicable_satisfiable(self) -> None:
        graph, _ = built(document([([], det("no"))], pre=[pat("p", "x"), pat("s", "x")],
                                  neg=[pat("q", "x")]))
        self.assertEqual(dependencies(graph, APP),
                         (dep(APP, P("p", "x"), True, None), dep(APP, P("s", "x"), True, None),
                          dep(APP, P("q", "x"), True, None)))

    def test_applicable_with_p_and_not_p(self) -> None:
        graph, _ = built(document([([], det("no"))], pre=[pat("p", "x"), pat("s", "x")],
                                  neg=[pat("p", "x")]))
        self.assertEqual(dependencies(graph, APP),
                         (dep(APP, P("p", "x"), False, "contradictory"),
                          dep(APP, P("s", "x"), False, "contradictory")))
        act = [w for w in written_view(graph) if w.skill == "Act"][0]
        self.assertEqual(act.outcome_parents, ("p(x)", "s(x)", "not p(x)"))

    def test_other_nodes_are_not_labelled(self) -> None:
        graph, _ = built(document([([], det("no"))]))
        for id_ in ("Act/executed", "Act/next/q", "state/current/p"):
            with self.assertRaises(GraphError):
                dependencies(graph, id_)

    # declared
    # The IR refuses a hidden predicate in a precondition: `h` is read in an outcome case.
    WRITTEN = dict(cases=[([lit("h", "x"), eq("x", "c1")], det("yes")), ([], det("no"))],
                   obs=[([lit("q", "x")], det("ding")), ([], det("dong"))],
                   pre=[pat("s", "x")], neg=[pat("p", "x")])

    def _labels(self, depends_on: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[Any, str]]:
        graph, _ = built(document(depends_on=depends_on, **self.WRITTEN))  # type: ignore[arg-type]
        return {n: {d.atom: d.declared for d in dependencies(graph, n)} for n in (APP, OUT, OBS)}

    def test_not_declared(self) -> None:
        self.assertEqual(self._labels(None), {
            APP: {P("s", "x"): "not_declared", P("p", "x"): "not_declared"},
            OUT: {P("h", "x"): "not_declared", ParameterEquals("x", "c1"): "not_applicable"},
            OBS: {P("q", "x"): "not_declared"}})
        graph, _ = built(document(**self.WRITTEN))  # type: ignore[arg-type]
        check_coverage(graph)

    def test_covered_with_sign_ignored_and_wildcard(self) -> None:
        # `p(*)` covers the negative precondition `not p(x)`: the wildcard, the sign ignored.
        labels = self._labels([pat("p", "*"), pat("q", "x"), pat("h", "x"), pat("s", "x")])
        self.assertEqual(labels, {
            APP: {P("s", "x"): "covered", P("p", "x"): "covered"},
            OUT: {P("h", "x"): "covered", ParameterEquals("x", "c1"): "not_applicable"},
            OBS: {P("q", "x"): "covered"}})
        graph, _ = built(document(depends_on=[pat("p", "*"), pat("q", "x"), pat("h", "x"),
                                              pat("s", "x")],
                                  **self.WRITTEN))  # type: ignore[arg-type]
        check_coverage(graph)

    def test_not_covered_is_refused_by_name(self) -> None:
        declared = [pat("p", "x"), pat("h", "x")]
        labels = self._labels(declared)
        self.assertEqual(labels[OBS], {P("q", "x"): "not_covered"})
        self.assertEqual(labels[APP][P("p", "x")], "covered")
        self.assertEqual(labels[OUT][P("h", "x")], "covered")
        graph, _ = built(document(depends_on=declared, **self.WRITTEN))  # type: ignore[arg-type]
        with self.assertRaisesRegex(GraphError, r"skill Act .*q\(x\)"):
            check_coverage(graph)
        self.assertEqual(coverage(graph)[0],
                         Coverage("Act", (P("p", "x"), P("h", "x")), (P("s", "x"), P("q", "x")),
                                  ()))

    def test_a_specific_pattern_does_not_cover_another_constant(self) -> None:
        graph, _ = built(document(depends_on=[pat("p", "c1"), pat("q", "x"), pat("h", "x"),
                                              pat("s", "x")],
                                  **self.WRITTEN))  # type: ignore[arg-type]
        with self.assertRaisesRegex(GraphError, r"skill Act .*p\(x\)"):
            check_coverage(graph)

    def test_a_wildcard_atom_is_covered_only_by_a_wildcard(self) -> None:
        # The IR allows a wildcard in a negative precondition only: `not p(*)`.
        specific, _ = built(document([([], det("no"))], neg=[pat("p", "*")],
                                     depends_on=[pat("p", "x")]))
        self.assertEqual(dependencies(specific, APP),
                         (dep(APP, P("p", "*"), True, None, "not_covered"),))
        with self.assertRaisesRegex(GraphError, r"skill Act .*p\(\*\)"):
            check_coverage(specific)
        wildcard, _ = built(document([([], det("no"))], neg=[pat("p", "*")],
                                     depends_on=[pat("p", "*")]))
        self.assertEqual(dependencies(wildcard, APP),
                         (dep(APP, P("p", "*"), True, None, "covered"),))
        check_coverage(wildcard)

    def test_cover_rule(self) -> None:
        self.assertTrue(covers(P("p", "*"), P("p", "x")))
        self.assertTrue(covers(P("p", "*"), P("p", "*")))
        self.assertTrue(covers(P("p", "x"), P("p", "x")))
        self.assertFalse(covers(P("p", "x"), P("p", "*")))
        self.assertFalse(covers(P("p", "c1"), P("p", "x")))
        self.assertFalse(covers(P("q", "x"), P("p", "x")))
        self.assertFalse(covers(P("r", "*", "*"), P("r", "x")))

    def test_declared_none(self) -> None:
        with_atoms, _ = built(document(depends_on=[], **self.WRITTEN))  # type: ignore[arg-type]
        self.assertEqual(coverage(with_atoms)[0],
                         Coverage("Act", (), (P("s", "x"), P("p", "x"), P("h", "x"),
                                              P("q", "x")), ()))
        with self.assertRaisesRegex(GraphError,
                                    r"skill Act .*s\(x\).*p\(x\).*h\(x\).*q\(x\)"):
            check_coverage(with_atoms)
        no_atoms, _ = built(document([([eq("x", "c1")], det("yes")), ([], det("no"))],
                                     depends_on=[]))
        check_coverage(no_atoms)
        self.assertEqual(coverage(no_atoms)[0], Coverage("Act", (), (), ()))

    def test_not_declared_differs_from_declared_none(self) -> None:
        none, _ = built(document([([], det("no"))]))
        empty, _ = built(document([([], det("no"))], depends_on=[]))
        self.assertEqual(coverage(none)[0], Coverage("Act", None, (), ()))
        self.assertEqual(coverage(empty)[0], Coverage("Act", (), (), ()))
        self.assertNotEqual(coverage(none)[0], coverage(empty)[0])
        written_none, _ = built(document([([lit("p", "x")], det("yes")), ([], det("no"))]))
        written_empty, _ = built(document([([lit("p", "x")], det("yes")), ([], det("no"))],
                                          depends_on=[]))
        self.assertEqual(coverage(written_none)[0], Coverage("Act", None, (), ()))
        self.assertEqual(coverage(written_empty)[0], Coverage("Act", (), (P("p", "x"),), ()))
        check_coverage(written_none)
        with self.assertRaises(GraphError):
            check_coverage(written_empty)

    def test_unused_pattern_is_reported_not_refused(self) -> None:
        declared = [pat("p", "x"), pat("q", "x"), pat("h", "x"), pat("s", "x"), pat("p", "c2"),
                    pat("r", "*")]
        graph, _ = built(document(depends_on=declared, **self.WRITTEN))  # type: ignore[arg-type]
        check_coverage(graph)
        self.assertEqual(coverage(graph)[0],
                         Coverage("Act", (P("p", "x"), P("q", "x"), P("h", "x"), P("s", "x"),
                                          P("p", "c2"), P("r", "*")),
                                  (), (P("p", "c2"), P("r", "*"))))

    def test_an_observable_static_atom_must_be_declared(self) -> None:
        # Decision 6: an atom on an observable static predicate (`s`) is a written atom the
        # declaration must cover, in a precondition, an outcome case and an observation case.
        places = {APP: dict(cases=[([], det("no"))], pre=[pat("s", "x")]),
                  OUT: dict(cases=[([lit("s", "x")], det("yes")), ([], det("no"))]),
                  OBS: dict(cases=[([], det("no"))],
                            obs=[([lit("s", "x")], det("ding")), ([], det("dong"))])}
        for node, parts in places.items():
            with self.subTest(node=node):
                none, _ = built(document(depends_on=[], **parts))  # type: ignore[arg-type]
                self.assertEqual(dependencies(none, node),
                                 (dep(node, P("s", "x"), True, None, "not_covered"),))
                self.assertEqual(coverage(none)[0], Coverage("Act", (), (P("s", "x"),), ()))
                with self.assertRaisesRegex(GraphError, r"skill Act .*s\(x\)"):
                    check_coverage(none)
                declared, _ = built(document(depends_on=[pat("s", "x")],
                                             **parts))  # type: ignore[arg-type]
                self.assertEqual(dependencies(declared, node),
                                 (dep(node, P("s", "x"), True, None, "covered"),))
                self.assertEqual(coverage(declared)[0],
                                 Coverage("Act", (P("s", "x"),), (), ()))
                check_coverage(declared)

    def test_build_graph_does_not_check_coverage(self) -> None:
        graph, _ = built(document([([lit("p", "x")], det("yes")), ([], det("no"))],
                                  depends_on=[]))
        self.assertEqual(coverage(graph)[0].uncovered, (P("p", "x"),))

    def test_coverage_of_every_skill_in_order(self) -> None:
        graph, _ = built(document([([], det("no"))]))
        self.assertEqual([c.skill for c in coverage(graph)],
                         ["Act", "Mark", "Unmark", "Reset", "Poke"])


# ── item 11b: the listed parents against the edge view ──────────────────────────────────────
def _model(name: str) -> Tuple[DomainIR, ProblemIR]:
    return _cached_model(name)


@lru_cache(maxsize=None)
def _cached_model(name: str) -> Tuple[DomainIR, ProblemIR]:
    return corpus.base_model(name)


@lru_cache(maxsize=None)
def _graph(name: str) -> Graph:
    return build_graph(*_model(name))


@lru_cache(maxsize=None)
def _states(name: str) -> Tuple[State, ...]:
    return tuple(reachable(*_model(name)))


def _texts(literals: FrozenSet[GroundLiteral]) -> FrozenSet[str]:
    return frozenset(literal_text(lit) for lit in literals)


@lru_cache(maxsize=None)
def _minimal(name: str) -> Dict[Tuple[str, str], Tuple[FrozenSet[str], ...]]:
    """Per (ground action name, target): the minimal difference sets of the edge view, as
    `pomdp.structure.edge_set` computes them, on the reachable states."""
    view = _View(*_model(name))
    states = _states(name)
    texts = [frozenset(literal_text(lit) for lit in s) for s in states]
    out: Dict[Tuple[str, str], Tuple[FrozenSet[str], ...]] = {}
    for a in view.g.actions:
        rows = [view.values(s, a.name) for s in states]
        for target in view.targets():
            values = [r[target] for r in rows]
            differences = {texts[i] ^ texts[j] for i in range(len(values))
                           for j in range(i + 1, len(values)) if values[i] != values[j]}
            out[(a.name, target)] = tuple(minimal_sets(differences))
    return out


def _actions(name: str) -> Dict[str, GroundAction]:
    return {a.name: a for a in Grounding(*_model(name)).actions}


def _unexplained(name: str, empty: Optional[Tuple[str, str]] = None) -> List[Tuple[str, str]]:
    graph = _graph(name)
    g = Grounding(*_model(name))
    actions = _actions(name)
    out = []
    for (action, target), sets in _minimal(name).items():
        listed = (frozenset() if (action, target) == empty
                  else _texts(listed_parents(graph, g, actions[action], target)))
        out += [(action, target) for s in sets if not s & listed]
    return out


class TestListedParents(unittest.TestCase):

    def test_every_minimal_set_has_a_listed_parent(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                count = sum(len(sets) for sets in _minimal(name).values())
                self.assertEqual(count, MINIMAL_SETS[name])
                self.assertEqual(_unexplained(name), [])

    def test_negative_control(self) -> None:
        # The wedge model: with the list of one target emptied, a set is left unexplained.
        key = ("Inspect(A,door)", "applicable")
        self.assertIn(key, _minimal("wedge"))
        self.assertTrue(_minimal("wedge")[key])
        self.assertIn(key, _unexplained("wedge", empty=key))

    def test_edge_kinds_partition_the_edge_set(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                states = list(_states(name))
                kinds = corpus.edge_kinds(domain, problem, states)
                edges = edge_set(domain, problem, states,
                                 sorted(a.name for a in Grounding(domain, problem).actions))
                every = [e for k in ("written", "implicit", "confounded") for e in kinds[k]]
                self.assertEqual(len(every), len(set(every)))
                self.assertEqual(set(every), set(edges))
                for _, target, parent in kinds["implicit"]:
                    self.assertEqual(target, CHANGE + parent)

    def test_built_lists(self) -> None:
        # Act(c1): preconditions `s(x)` and `not p(x)`; outcome cases on `h(x)`, `q(c2)` and
        # the observable static `s(c2)`; observation cases on `q(x)` and `s(x)`. So, for
        # Act(c1): applicable {s(c1), p(c1)}; change:q(c1) adds h(c1), q(c2), s(c2) and q(c1);
        # obs:bell {q(c1), s(c1)}.
        doc = document([([lit("h", "x")], det("yes")), ([lit("q", "c2")], det("no")),
                        ([lit("s", "c2")], det("yes")), ([], det("no"))],
                       obs=[([lit("q", "x")], det("ding")), ([lit("s", "x")], det("dong")),
                            ([], det("ding"))],
                       pre=[pat("s", "x")], neg=[pat("p", "x")])
        graph, g = built(doc)
        act = {a.name: a for a in g.actions}["Act(c1)"]
        self.assertEqual(_texts(listed_parents(graph, g, act, "applicable")),
                         {"s(c1)", "p(c1)"})
        self.assertEqual(_texts(listed_parents(graph, g, act, "change:q(c1)")),
                         {"s(c1)", "p(c1)", "h(c1)", "q(c2)", "s(c2)", "q(c1)"})
        self.assertEqual(_texts(listed_parents(graph, g, act, "change:p(c2)")),
                         {"s(c1)", "p(c1)", "h(c1)", "q(c2)", "s(c2)", "p(c2)"})
        self.assertEqual(_texts(listed_parents(graph, g, act, "obs:bell")), {"q(c1)", "s(c1)"})
        poke = {a.name: a for a in g.actions}["Poke(o1)"]
        self.assertEqual(_texts(listed_parents(graph, g, poke, "applicable")), set())
        self.assertEqual(_texts(listed_parents(graph, g, poke, "change:r(o1)")), {"r(o1)"})
        self.assertEqual(listed_parents(graph, g, act, "change:q(c1)"),
                         frozenset({("s", ("c1",)), ("p", ("c1",)), ("h", ("c1",)),
                                    ("q", ("c2",)), ("s", ("c2",)), ("q", ("c1",))}))
        for target in ("goal", "obs:nothing", "change:q"):
            with self.assertRaises(GraphError):
                listed_parents(graph, g, act, target)

    def test_a_wildcard_grounds_to_every_match(self) -> None:
        graph, g = built(document([([], det("no"))], neg=[pat("p", "*")]))
        act = {a.name: a for a in g.actions}["Act(c1)"]
        self.assertEqual(_texts(listed_parents(graph, g, act, "applicable")),
                         {"p(c1)", "p(c2)"})

    def test_goal_literals_are_not_listed(self) -> None:
        # The goal is `q(c1)`; Act(c2) reads nothing of `q(c1)`.
        graph, g = built(document([([lit("p", "x")], det("yes")), ([], det("no"))]))
        act = {a.name: a for a in g.actions}["Act(c2)"]
        self.assertEqual(_texts(listed_parents(graph, g, act, "change:q(c2)")),
                         {"p(c2)", "q(c2)"})


# ── nothing of S1a changes ──────────────────────────────────────────────────────────────────
class TestUnchanged(unittest.TestCase):

    def test_node_digests(self) -> None:
        for name, expected in NODE_DIGESTS.items():
            with self.subTest(model=name):
                digests = sorted(n.digest for n in _graph(name).nodes)
                self.assertEqual(hashlib.sha256(json.dumps(digests).encode()).hexdigest(),
                                 expected)

    def test_wedge_json(self) -> None:
        text = json.dumps(_graph("wedge").to_json(), sort_keys=True)
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), WEDGE_JSON_SHA)

    def test_labels_do_not_change_the_graph(self) -> None:
        graph = build_graph(*_model("wedge"))
        before = json.dumps(graph.to_json(), sort_keys=True)
        g = Grounding(*_model("wedge"))
        for node in graph.nodes:
            if node.kind in ("applicable", "outcome", "observation"):
                dependencies(graph, node.id)
            m = node.model
            if isinstance(m, (OutcomeModel, ObservationModel)) and m.cases:
                case_status(graph, node.id)
                case_activity(graph, g, node.id, _states("wedge"))
        coverage(graph)
        check_coverage(graph)
        for a in g.actions:
            listed_parents(graph, g, a, "applicable")
        self.assertEqual(json.dumps(graph.to_json(), sort_keys=True), before)


# ── item 4 on an instance: the reason `unreached` (gate item 4 as written) ──────────────────
class TestUnreachedLabel(unittest.TestCase):

    def _both(self, doc: Dict[str, Any], node: str) -> Tuple[Tuple[str, ...], Graph]:
        """The cases' activity on the reachable states and the graph; `self.on` holds the
        grounding and the states that `dependencies` is given."""
        domain, problem = loaded(doc)
        graph = build_graph(domain, problem)
        self.on = (Grounding(domain, problem), reachable(domain, problem))
        return activity(doc, node), graph

    def test_an_unreached_case_labels_its_atom(self) -> None:
        found, graph = self._both(document([([lit("h", "c2")], det("yes")), ([], det("no"))]),
                                  OUT)
        self.assertEqual(found, ("unreached", "active"))
        self.assertEqual(dependencies(graph, OUT), (dep(OUT, P("h", "c2"), True, None),))
        self.assertEqual(dependencies(graph, OUT, *self.on),
                         (dep(OUT, P("h", "c2"), True, "unreached"),))

    def test_two_patterns_one_ground_literal(self) -> None:
        found, graph = self._both(document([([], det("no"))]), "Poke/outcome")
        self.assertEqual(found, ("unreached", "active"))
        self.assertEqual(dependencies(graph, "Poke/outcome", *self.on),
                         (dep("Poke/outcome", P("r", "y"), True, "unreached"),
                          dep("Poke/outcome", P("r", "o1"), True, "unreached")))
        self.assertEqual(dependencies(graph, "Poke/outcome"),
                         (dep("Poke/outcome", P("r", "y"), True, None),
                          dep("Poke/outcome", P("r", "o1"), True, None)))

    def test_an_atom_also_tested_by_an_active_case_is_not_labelled(self) -> None:
        found, graph = self._both(document([([lit("h", "c2"), lit("p", "x")], det("yes")),
                                            ([lit("p", "x")], det("no")), ([], det("yes"))]),
                                  OUT)
        self.assertEqual(found, ("unreached", "active", "active"))
        self.assertEqual(dependencies(graph, OUT, *self.on),
                         (dep(OUT, P("h", "c2"), True, "unreached"),
                          dep(OUT, P("p", "x"), True, None)))

    def test_an_observation_node_reads_its_own_activity(self) -> None:
        # The outcome always adds q(x): the case on `not q(x)` is never selected on a next
        # state; the outcome node's single case is active.
        found, graph = self._both(document([([], det("yes"))],
                                           obs=[([lit("q", "x", pos=False)], det("dong")),
                                                ([], det("ding"))]), OBS)
        self.assertEqual(found, ("unreached", "active"))
        self.assertEqual(dependencies(graph, OBS, *self.on),
                         (dep(OBS, P("q", "x"), True, "unreached"),))

    def test_a_model_reason_is_kept(self) -> None:
        found, graph = self._both(document([([lit("p", "x")], det("yes")),
                                            ([lit("p", "x"), lit("q", "x")], det("no")),
                                            ([], ber("kappa", "yes", "no"))]), OUT)
        self.assertEqual(found, ("active", "shadowed", "active"))
        self.assertEqual(dependencies(graph, OUT, *self.on),
                         (dep(OUT, P("p", "x"), True, None),
                          dep(OUT, P("q", "x"), False, "shadowed")))

    def test_a_redundant_atom_of_an_unreached_case_stays_redundant(self) -> None:
        found, graph = self._both(document([([lit("h", "c2"), lit("p", "x")], det("yes")),
                                            ([], det("yes"))]), OUT)
        self.assertEqual(found, ("unreached", "active"))
        self.assertEqual(dependencies(graph, OUT, *self.on),
                         (dep(OUT, P("h", "c2"), False, "redundant"),
                          dep(OUT, P("p", "x"), False, "redundant")))

    def test_a_shadowed_and_an_unreached_case(self) -> None:
        # `q(x)` is tested by a shadowed case and by an unreached one (`h(c2)` never holds).
        found, graph = self._both(document([([lit("p", "x")], det("yes")),
                                            ([lit("p", "x"), lit("q", "x")], det("no")),
                                            ([lit("h", "c2"), lit("q", "x")], det("no")),
                                            ([], det("yes"))]), OUT)
        self.assertEqual(found, ("active", "shadowed", "unreached", "active"))
        self.assertEqual(dependencies(graph, OUT, *self.on),
                         (dep(OUT, P("p", "x"), True, None),
                          dep(OUT, P("q", "x"), True, "unreached"),
                          dep(OUT, P("h", "c2"), True, "unreached")))

    def test_refusals(self) -> None:
        doc = document([([lit("p", "x")], det("yes")), ([], det("no"))], pre=[pat("s", "x")])
        found, graph = self._both(doc, OUT)
        g, states = self.on
        with self.assertRaisesRegex(GraphError, "computed only for a decision list"):
            dependencies(graph, APP, g, states)
        self.assertEqual(dependencies(graph, OUT, g, states),
                         (dep(OUT, P("p", "x"), True, None),))

    def test_one_argument_without_the_other_is_refused(self) -> None:
        found, graph = self._both(document([([lit("h", "c2")], det("yes")), ([], det("no"))]),
                                  OUT)
        g, states = self.on
        with self.assertRaisesRegex(GraphError, "together"):
            dependencies(graph, OUT, g)
        with self.assertRaisesRegex(GraphError, "together"):
            dependencies(graph, OUT, states=states)

    def test_a_grounding_of_another_model_is_refused(self) -> None:
        graph = _graph("wedge")
        jam = Grounding(*_model("jam"))
        with self.assertRaisesRegex(GraphError, "grounding"):
            dependencies(graph, "Goto/outcome", jam, _states("jam"))
        domain, problem = _model("wedge")
        renamed = Grounding(domain, dataclasses.replace(problem, name="another-task"))
        with self.assertRaisesRegex(GraphError, "grounding"):
            dependencies(graph, "Goto/outcome", renamed, _states("wedge"))

    def test_a_node_whose_list_is_absent(self) -> None:
        """No decision list, no written atom: `()` with or without a grounding and states."""
        graph = _graph("jam")
        g = Grounding(*_model("jam"))
        for node in ("Goto/observation/rattle", "Enter/outcome"):
            with self.subTest(node=node):
                self.assertEqual(dependencies(graph, node), ())
                self.assertEqual(dependencies(graph, node, g, _states("jam")), ())
        with self.assertRaisesRegex(GraphError, "decision list"):
            dependencies(graph, "Goto/applicable", g, _states("jam"))

    def test_no_dependency_of_the_base_models_is_unreached(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                graph = _graph(name)
                g = Grounding(domain, problem)
                unreached = 0
                for node in graph.nodes:
                    m = node.model
                    if isinstance(m, (OutcomeModel, ObservationModel)) and m.cases:
                        unreached += sum(d.inactive == "unreached"
                                         for d in dependencies(graph, node.id, g,
                                                               _states(name)))
                self.assertEqual(unreached, 0)


# ── a second declaring skill and a second channel ───────────────────────────────────────────
class TestSecondSkillAndChannel(unittest.TestCase):

    def test_each_skill_reads_its_own_declaration(self) -> None:
        # Act declares `s(x)` and writes it; Mark declares `p(x)` and writes `p(x)` and `q(x)`.
        graph, _ = built(document([([], det("no"))], pre=[pat("s", "x")],
                                  depends_on=[pat("s", "x")],
                                  mark_pre=[pat("p", "x"), pat("q", "x")],
                                  mark_depends_on=[pat("p", "x")]))
        self.assertEqual(dependencies(graph, APP), (dep(APP, P("s", "x"), True, None,
                                                        "covered"),))
        mark = "Mark/applicable"
        self.assertEqual(dependencies(graph, mark),
                         (dep(mark, P("p", "x"), True, None, "covered"),
                          dep(mark, P("q", "x"), True, None, "not_covered")))
        self.assertEqual(coverage(graph)[:2],
                         (Coverage("Act", (P("s", "x"),), (), ()),
                          Coverage("Mark", (P("p", "x"),), (P("q", "x"),), ())))
        with self.assertRaisesRegex(GraphError, r"skill Mark .*q\(x\)"):
            check_coverage(graph)

    def test_every_channel_is_read_for_coverage(self) -> None:
        graph, _ = built(document([([], det("no"))],
                                  obs=[([lit("q", "x")], det("ding")), ([], det("dong"))],
                                  horn=[([lit("h", "x")], det("toot")), ([], det("hush"))],
                                  depends_on=[pat("q", "x")]))
        self.assertEqual(coverage(graph)[0], Coverage("Act", (P("q", "x"),), (P("h", "x"),), ()))
        with self.assertRaisesRegex(GraphError, r"skill Act .*h\(x\)"):
            check_coverage(graph)

    def test_each_channel_lists_its_own_atoms(self) -> None:
        graph, g = built(document([([], det("no"))],
                                  obs=[([lit("q", "x")], det("ding")), ([], det("dong"))],
                                  horn=[([lit("h", "x")], det("toot")), ([], det("hush"))]))
        act = {a.name: a for a in g.actions}["Act(c1)"]
        self.assertEqual(_texts(listed_parents(graph, g, act, "obs:bell")), {"q(c1)"})
        self.assertEqual(_texts(listed_parents(graph, g, act, "obs:horn")), {"h(c1)"})


# ── `case_activity` reads its states once; `change:` names a literal of the instance ────────
class TestRoundThreeChecks(unittest.TestCase):

    def test_an_iterator_of_states(self) -> None:
        # The first case is selected by Act(c2) only, the second ground action of the skill.
        doc = document([([eq("x", "c2")], det("no")), ([], det("yes"))],
                       obs=[([lit("q", "x")], det("ding")), ([lit("p", "x")], det("dong")),
                            ([], det("ding"))])
        domain, problem = loaded(doc)
        graph, g = build_graph(domain, problem), Grounding(domain, problem)
        states = reachable(domain, problem)
        for node in (OUT, OBS):
            with self.subTest(node=node):
                self.assertEqual(case_activity(graph, g, node, iter(states)),
                                 case_activity(graph, g, node, states))
                self.assertEqual(case_activity(graph, g, node, iter(states)),
                                 ("active", "active") if node == OUT
                                 else ("active", "active", "active"))

    def test_a_change_target_must_name_a_literal_of_the_instance(self) -> None:
        graph, g = built(document([([], det("no"))]))
        act = {a.name: a for a in g.actions}["Act(c1)"]
        for target in ("change:nosuch(c1)", "change:q(c1,c2)", "change:q(c9)", "change:s(c1)",
                       "change:r(c1)"):
            with self.subTest(target=target):
                with self.assertRaises(GraphError):
                    listed_parents(graph, g, act, target)
        self.assertEqual(_texts(listed_parents(graph, g, act, "change:h(c1)")), {"h(c1)"})
        self.assertEqual(listed_parents(graph, g, act, "change:flag()"),
                         frozenset({("flag", ())}))

    def test_two_parameters_tested_in_one_case_are_not_exclusive(self) -> None:
        pair = {"name": "Pair", "parameters": ["x", "y"], "parameter_types": ["cell", "one"],
                "preconditions": [], "effects": [], "outcome_label": "yes",
                "outcomes": [{"label": "yes",
                              "effects": [{"predicate": pat("q", "x"), "positive": True}]},
                             {"label": "no", "effects": []}],
                "outcome_cases": [{"when": [eq("x", "c1"), eq("y", "o1")],
                                   "distribution": det("yes")},
                                  {"when": [], "distribution": det("no")}]}
        doc = document([([], det("no"))], extra_skills=[pair])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, "Pair/outcome"), ("possible", "possible"))
        self.assertEqual(activity(doc, "Pair/outcome"), ("active", "active"))
        self.assertEqual([d.inactive for d in dependencies(graph, "Pair/outcome")], [None, None])

    def test_an_observation_case_selected_on_either_next_state(self) -> None:
        # One executed step only (Act(c2) is not applicable: `s(c2)` is false) from the empty
        # state, with two next states: q(c1) added (`yes`) or not (`no`). Each of the first two
        # cases holds on one of them.
        doc = document([([], ber("kappa", "yes", "no"))],
                       obs=[([lit("q", "x")], det("ding")), ([lit("q", "x", pos=False)], det("dong")),
                            ([], det("ding"))],
                       pre=[pat("s", "x")])
        domain, problem = loaded(doc)
        graph, g = build_graph(domain, problem), Grounding(domain, problem)
        self.assertEqual(case_activity(graph, g, OBS, [frozenset()]),
                         ("active", "active", "shadowed"))

    def test_the_default_case_alone(self) -> None:
        doc = document([([], det("no"))])
        graph, _ = built(doc)
        self.assertEqual(case_status(graph, OUT), ("possible",))
        self.assertEqual(dependencies(graph, OUT), ())
        self.assertEqual(activity(doc, OUT), ("active",))
        domain, problem = loaded(doc)
        self.assertEqual(dependencies(graph, OUT, Grounding(domain, problem),
                                      reachable(domain, problem)), ())


# ── the edge kinds of `tests.t12_corpus.edge_kinds` ─────────────────────────────────────────
#: Per base model: written / implicit / confounded edges of the edge view on the reachable
#: states (measured in S1b and recounted by the independent review).
EDGE_KINDS = {"jam": (93, 6, 38), "wedge": (106, 7, 38), "G0": (17, 4, 0), "G1": (11, 6, 0),
              "G2": (8, 8, 0), "G3": (20, 4, 0), "G4": (12, 8, 0), "G5": (23, 2, 0),
              "G6": (9, 10, 0), "G7": (10, 6, 0), "G8": (8, 4, 0), "G9": (22, 8, 0),
              "G10": (15, 7, 0), "G11": (12, 4, 0)}


class TestEdgeKinds(unittest.TestCase):

    def test_built_example(self) -> None:
        # Go(x): precondition a(x); outcome `done` (delete a(x), add b(x)) when c(x), else
        # `miss`. States {}, {a, c}, {a, b, c} of c1. By hand:
        # applicable: F, T, T; the minimal set {a, c}: a written (precondition), c confounded.
        # change:a(c1): 0, 1, 1; {a, c}: a written (a precondition and the literal itself),
        # c written (an outcome case atom).
        # change:b(c1): 0, 1, 0; {a, c} and {b}: a and c written, b implicit.
        kinds = {
            "domain": {
                "name": "t12-kinds", "model_version": "built.r0", "types": ["cell"],
                "predicates": [{"name": n, "param_types": ["cell"], "fluent": True}
                               for n in ("a", "b", "c")],
                "skills": [{"name": "Go", "parameters": ["x"], "parameter_types": ["cell"],
                            "preconditions": [pat("a", "x")], "effects": [],
                            "outcome_label": "done",
                            "outcomes": [{"label": "done", "effects": [
                                {"predicate": pat("a", "x"), "positive": False},
                                {"predicate": pat("b", "x"), "positive": True}]},
                                {"label": "miss", "effects": []}],
                            "outcome_cases": [{"when": [lit("c", "x")],
                                               "distribution": det("done")},
                                              {"when": [], "distribution": det("miss")}]}],
                "constants": [{"name": "c1", "type": "cell"}], "parameters": [],
                "observation_channels": [],
                "provenance": {"source": "built", "model_version": "built.r0"}},
            "problem": {"name": "t12-kinds-task", "domain": "t12-kinds", "objects": [],
                        "init": [], "goal": [pat("b", "c1")],
                        "rewards": {"step": "-1/20", "goal": "1", "skills": {}},
                        "discount": "9/10"}}
        domain, problem = accept(kinds, STAMP)

        def state(*names: str) -> State:
            return frozenset((n, ("c1",)) for n in names)
        found = corpus.edge_kinds(domain, problem, [state(), state("a", "c"),
                                                     state("a", "b", "c")])
        self.assertEqual(found, {
            "written": [("Go(c1)", "applicable", "a(c1)"), ("Go(c1)", "change:a(c1)", "a(c1)"),
                        ("Go(c1)", "change:a(c1)", "c(c1)"), ("Go(c1)", "change:b(c1)", "a(c1)"),
                        ("Go(c1)", "change:b(c1)", "c(c1)")],
            "implicit": [("Go(c1)", "change:b(c1)", "b(c1)")],
            "confounded": [("Go(c1)", "applicable", "c(c1)")]})

    def test_counts_on_the_base_models(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                kinds = corpus.edge_kinds(domain, problem, list(_states(name)))
                self.assertEqual((len(kinds["written"]), len(kinds["implicit"]),
                                  len(kinds["confounded"])), EDGE_KINDS[name])


if __name__ == "__main__":
    unittest.main()
