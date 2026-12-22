"""T12 S1a: the canonical graph (`pomdp/graph.py`), gate G-C items 1, 2, 3, 5 and 15 (ADR T12,
decisions 4 and 11; Amendment 1).

Data: `fixtures` are the two door models and BoxPush V1 (items 1 and 2 only: a registry domain
has no ground view); `generated` are the base models of `tests.t12_corpus.bases()` (the door
models and `G0` to `G3` by default, `G0` to `G11` with `MAAOS_T12_FULL=1`); `stored` are the
stored models of `tests.t12_corpus.stored_models()`. The old side of every equality is
`pomdp.dbn`, `pomdp.structure`, `pomdp.reference` and `pomdp.compile`; `pomdp.graph` imports
none of them (item 15).
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import json
import sys
import unittest
from collections import deque
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from domain.box_push_v1 import DOMAIN_IR as BOX_PUSH_V1
from pomdp.compile import NO_OP_SUFFIX, compile_tables, observation_text
from pomdp.dbn import dbn_view
from pomdp.generation import Stamp, accept
from pomdp.graph import (
    CARRIED,
    MAPPED,
    NODE_KINDS,
    Case,
    Context,
    Edge,
    Graph,
    GraphError,
    LabelEffects,
    NextModel,
    ObservationModel,
    build_graph,
    case_digest,
    check_graph,
    evaluate,
    initial,
    node_digest,
    node_value,
    same_structure,
    selected_case,
    written_edge_triples,
    written_view,
)
from pomdp.ground import Grounding, State, state_text
from pomdp.reference import ReferenceModel
from pomdp.structure import stand_in_domain, written_edges
from shared.skill_ir import (
    ActionSignature,
    BetaPrior,
    Deterministic,
    DomainIR,
    Effect,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
    PredicateDecl,
    ProblemIR,
    SkillIR,
)
from shared.skills import SkillSignature
from shared.versioning import ModelVersion, Provenance
from tests import t12_corpus as corpus

ROOT = Path(__file__).resolve().parents[1]
BASES = corpus.bases()
STAMP = Stamp(ModelVersion(0, "t12-graph-test"), "a T12 graph test model")


@lru_cache(maxsize=None)
def _model(name: str) -> Tuple[DomainIR, ProblemIR]:
    return corpus.base_model(name)


@lru_cache(maxsize=None)
def _graph(name: str) -> Graph:
    return build_graph(*_model(name))


def _loaded(document: Dict[str, Any], stamp: Stamp = STAMP) -> Tuple[DomainIR, ProblemIR]:
    domain, problem = accept(document, stamp)
    return stand_in_domain(domain), problem


def _fields(view: Any) -> Tuple[Any, ...]:
    return tuple((v.skill, v.outcome_parents, v.children, v.observation_parents) for v in view)


def _reference_closure(domain: DomainIR, problem: ProblemIR) -> List[State]:
    """The reachable literal states by `ReferenceModel.step`, every state expanded with every
    action, from `initial_support`; in discovery order."""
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


def _graph_closure(graph: Graph, g: Grounding) -> Set[State]:
    known = {s for s, _ in initial(graph, g)}
    queue = deque(known)
    while queue:
        s = queue.popleft()
        for a in g.actions:
            for (post, _), _p in evaluate(graph, g, s, a).joint.items():
                if post not in known:
                    known.add(post)
                    queue.append(post)
    return known


def _index(cases: Tuple[Any, ...], chosen: Any) -> int:
    return next(i for i, c in enumerate(cases) if c is chosen)


def _without(graph: Graph, edge: Edge) -> Graph:
    return dataclasses.replace(graph, edges=tuple(e for e in graph.edges if e != edge))


# ── item 1: mapping ─────────────────────────────────────────────────────────────────────────
class TestMapping(unittest.TestCase):
    """Gate item 1: every model is mapped; every IR field is mapped or carried."""

    def test_every_ir_field_is_mapped_or_carried_exactly_once(self) -> None:
        # A field added to the IR later fails here until it is classified.
        records = (DomainIR, SkillIR, ProblemIR, SkillSignature, ActionSignature, PredicateDecl,
                   Provenance)
        self.assertEqual(set(MAPPED), {r.__name__ for r in records})
        self.assertEqual(set(CARRIED), {r.__name__ for r in records})
        for record in records:
            name = record.__name__
            names = {f.name for f in dataclasses.fields(record)}
            for f in dataclasses.fields(record):
                with self.subTest(record=name, field=f.name):
                    self.assertEqual((f.name in MAPPED[name]) + (f.name in CARRIED[name]), 1)
            self.assertLessEqual(MAPPED[name] | CARRIED[name], names, name)
        self.assertTrue({"dependencies", "observations",
                         "predicted_world_effects"} <= CARRIED["SkillIR"])
        self.assertIn("cost", CARRIED["SkillSignature"] & CARRIED["ActionSignature"])
        self.assertEqual(CARRIED["ProblemIR"], frozenset({"rewards", "discount"}))
        self.assertEqual(CARRIED["PredicateDecl"], frozenset({"description"}))
        self.assertEqual(CARRIED["Provenance"], frozenset({"note"}))

    def test_the_graph_names_what_it_carries(self) -> None:
        # Written out: moving a field between the two lists must fail here.
        listed = (
            "SkillIR.dependencies", "SkillIR.observations", "SkillIR.predicted_world_effects",
            "ProblemIR.discount", "ProblemIR.rewards",
            "SkillSignature.backend_dispatch_key", "SkillSignature.backend_mapping",
            "SkillSignature.cost", "SkillSignature.description",
            "SkillSignature.in_symbolic_action_set", "SkillSignature.parameters",
            "ActionSignature.cost", "PredicateDecl.description", "Provenance.note")
        self.assertEqual(_graph("wedge").carried, listed)
        # A registry domain's own provenance is not in its canonical form.
        registry = build_graph(BOX_PUSH_V1)
        self.assertIsNone(registry.provenance)
        self.assertEqual(registry.carried, ("DomainIR.provenance",) + listed)

    def test_the_mapped_fields_are_pinned(self) -> None:
        self.assertEqual(MAPPED["DomainIR"], {
            "name", "model_version", "predicates", "skills", "provenance", "types",
            "constants", "parameters", "observation_channels"})
        self.assertEqual(MAPPED["SkillIR"], {
            "signature", "parameters", "parameter_types", "preconditions", "effects",
            "provenance", "outcome_label", "negative_preconditions", "outcomes",
            "outcome_cases", "observation_cases", "depends_on"})
        self.assertEqual(MAPPED["ProblemIR"], {
            "name", "domain", "objects", "init", "hidden_prior", "goal"})

    def test_every_model_builds_and_passes_the_check(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                check_graph(_graph(name))
                check_graph(build_graph(_model(name)[0]))
        check_graph(build_graph(BOX_PUSH_V1))
        count = 0
        for name, domain, problem in corpus.stored_models():
            with self.subTest(model=name):
                check_graph(build_graph(domain, problem))
                count += 1
        self.assertEqual(count, len(corpus.stored_documents()))

    def test_box_push_v1_is_the_lifted_fragment_only(self) -> None:
        graph = build_graph(BOX_PUSH_V1)
        self.assertIsNone(graph.problem)
        self.assertEqual(graph.scope("problem"), ())
        kinds = {n.kind for n in graph.nodes}
        self.assertFalse(kinds & {"goal", "prior", "observation", "visible"})
        for skill in BOX_PUSH_V1.skills:
            s = str(skill.name)
            self.assertEqual([e.parent for e in graph.parents(f"{s}/executed")],
                             [f"{s}/applicable"])
            outcome = graph.node(f"{s}/outcome").model
            self.assertEqual((outcome.nominal, outcome.cases), (skill.outcome_label, ()))
        # Seven predicates: four fluents with current and next nodes, three observable statics.
        _REPORT["box_push_v1 current and static nodes"] = [
            sum(n.kind == "current" for n in graph.nodes),
            sum(n.kind == "static" for n in graph.nodes)]
        self.assertEqual(sum(n.kind == "current" for n in graph.nodes), 4)
        self.assertEqual(sum(n.kind == "static" for n in graph.nodes), 3)
        jam = Grounding(*_model("jam"))
        action = jam.actions[0]
        state = jam.initial_support()[0][0]
        for call in (lambda: evaluate(graph, jam, state, action),
                     lambda: initial(graph, jam),
                     lambda: selected_case(graph, jam, "Goto/outcome", action, state)):
            with self.assertRaises(GraphError):
                call()
        with self.assertRaises(GraphError):
            build_graph(BOX_PUSH_V1, _model("jam")[1])

    def test_a_domain_alone_is_the_graph_without_the_problem_scope(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                full = _graph(name)
                alone = build_graph(_model(name)[0])
                self.assertEqual(alone.scope("problem"), ())
                self.assertEqual({n.id for n in alone.nodes},
                                 {n.id for n in full.nodes if n.scope != "problem"})
                for skill in alone.skills:
                    self.assertEqual([e.parent for e in alone.parents(f"{skill.name}/executed")],
                                     [f"{skill.name}/applicable"])
                kept = {(e.parent, e.child) for e in full.edges
                        if not e.parent.startswith("problem/")
                        and not e.child.startswith("problem/")}
                self.assertEqual({(e.parent, e.child) for e in alone.edges}, kept)


# ── item 2: the graph and the written views ─────────────────────────────────────────────────
class TestWrittenViews(unittest.TestCase):
    """Gate item 2: the graph exposes nodes, edges and local models; it reproduces `dbn_view`
    and `written_edges` exactly."""

    def _assert_views(self, graph: Graph, domain: DomainIR) -> None:
        self.assertEqual(_fields(written_view(graph)), _fields(dbn_view(domain)))
        self.assertEqual(written_edge_triples(graph), written_edges(domain))

    def _assert_structure(self, graph: Graph) -> None:
        ids = {n.id for n in graph.nodes}
        skills = [s.name for s in graph.skills]
        for p in graph.predicates:
            if p.fluent or not p.observable:
                current = f"state/current/{p.name}"
                self.assertIn(current, ids)
                for s in skills:
                    persistence = [e for e in graph.parents(f"{s}/next/{p.name}")
                                   if e.persistence]
                    self.assertEqual([(e.parent, e.atoms) for e in persistence],
                                     [(current, ())])
            else:
                self.assertIn(f"state/static/{p.name}", ids)
        for n in graph.nodes:
            if n.kind == "observation":
                for e in graph.parents(n.id):
                    self.assertIn(graph.node(e.parent).kind,
                                  ("command", "executed", "next", "static"))
            self.assertEqual(graph.parents(n.id),
                             tuple(e for e in graph.edges if e.child == n.id))
            self.assertEqual(graph.children(n.id),
                             tuple(e for e in graph.edges if e.parent == n.id))
            self.assertEqual({e.parent for e in graph.parents(n.id)},
                             {e.parent for e in n.reads()})
        self.assertEqual(len(ids), len(graph.nodes))

    def test_fixtures_and_generated(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, _ = _model(name)
                self._assert_views(_graph(name), domain)
                self._assert_views(build_graph(domain), domain)
                self._assert_structure(_graph(name))
        self._assert_views(build_graph(BOX_PUSH_V1), BOX_PUSH_V1)
        self._assert_structure(build_graph(BOX_PUSH_V1))

    def test_stored(self) -> None:
        for name, domain, problem in corpus.stored_models():
            with self.subTest(model=name):
                graph = build_graph(domain, problem)
                self._assert_views(graph, domain)
                self._assert_structure(graph)

    def test_a_case_never_selected_keeps_its_written_parents(self) -> None:
        # Built: a contradictory first case on `wedged`, a predicate CooperateOpen reads nowhere
        # else, put before the wedge model's own cases. It is never selected; its atoms stay in
        # the written view and its edge stays in the graph.
        document = corpus.base_document("wedge")
        skill = next(s for s in document["domain"]["skills"] if s["name"] == "CooperateOpen")
        wedged = {"name": "wedged", "args": ["door"]}
        skill["outcome_cases"].insert(0, {
            "when": [{"literal": wedged, "positive": True},
                     {"literal": wedged, "positive": False}],
            "distribution": {"deterministic": "stuck"}})
        domain, problem = _loaded(document)
        graph = build_graph(domain, problem)
        self._assert_views(graph, domain)
        view = next(v for v in written_view(graph) if v.skill == "CooperateOpen")
        self.assertIn("wedged(door)", view.outcome_parents)
        self.assertIn("not wedged(door)", view.outcome_parents)
        edge = next(e for e in graph.parents("CooperateOpen/outcome")
                    if e.parent == "state/current/wedged")
        self.assertEqual(len(edge.atoms), 2)
        g = Grounding(domain, problem)
        positions = {evaluate(graph, g, s, a).outcome_case
                     for s in _reference_closure(domain, problem) for a in g.actions
                     if a.skill == "CooperateOpen"}
        self.assertNotIn(0, positions)
        self.assertTrue(positions - {None})

    def test_a_declared_outcome_no_case_names_is_in_the_graph(self) -> None:
        document = corpus.base_document("wedge")
        skill = next(s for s in document["domain"]["skills"] if s["name"] == "ClearJam")
        skill["outcomes"].append({"label": "blocked", "effects": []})
        graph = build_graph(*_loaded(document))
        self.assertEqual(graph.node("ClearJam/outcome").model.labels,
                         ("freed", "unchanged", "blocked"))
        self.assertFalse(same_structure(graph, _graph("wedge")))

    def test_the_graph_is_a_function_of_the_ir_pair(self) -> None:
        """`build_graph` has no other input. The comparison "whatever the patch log", with real
        logs, is added in S2, when the log exists."""
        self.assertEqual(list(inspect.signature(build_graph).parameters), ["domain", "problem"])
        domain, problem = _model("wedge")
        one, two = build_graph(domain, problem), build_graph(domain, problem)
        self.assertEqual(one, two)
        self.assertEqual(json.dumps(one.to_json(), sort_keys=True),
                         json.dumps(two.to_json(), sort_keys=True))

    def test_another_version_stamp_changes_the_stamp_table_only(self) -> None:
        document = corpus.base_document("wedge")
        # Loaded by `accept` alone: `stand_in_domain` would restamp both the same way.
        a = build_graph(*accept(document, STAMP))
        b = build_graph(*accept(document, Stamp(ModelVersion(7, "other"), "another stamp")))
        self.assertNotEqual(a, b)
        self.assertEqual([n.id for n in a.nodes], [n.id for n in b.nodes])
        self.assertTrue(same_structure(a, b))

        def unstamped(graph: Graph) -> Dict[str, Any]:
            data = graph.to_json()
            del data["model_version"], data["provenance"]
            for skill in data["skills"]:
                del skill["provenance"]
            return data
        self.assertEqual(unstamped(a), unstamped(b))
        self.assertNotEqual(a.to_json()["model_version"], b.to_json()["model_version"])

    def test_same_structure_ignores_free_order_and_keeps_case_order(self) -> None:
        base = corpus.base_document("wedge")
        reference = build_graph(*_loaded(base))

        def skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
            return next(s for s in doc["domain"]["skills"] if s["name"] == name)

        permuted = copy.deepcopy(base)
        skill(permuted, "CooperateOpen")["preconditions"].reverse()
        skill(permuted, "Goto")["outcome_cases"][0]["when"].reverse()
        skill(permuted, "Goto")["outcomes"][0]["effects"].reverse()
        other = build_graph(*_loaded(permuted))
        self.assertNotEqual(other.to_json(), reference.to_json())
        self.assertTrue(same_structure(reference, other))

        swapped = copy.deepcopy(base)
        cases = skill(swapped, "ClearJam")["outcome_cases"]
        cases[0], cases[1] = cases[1], cases[0]
        self.assertFalse(same_structure(reference, build_graph(*_loaded(swapped))))

        case = reference.node("Goto/outcome").model.cases[0]
        self.assertEqual(case_digest(tuple(reversed(case.atoms)), case.distribution),
                         case.digest)

    def test_mutations_of_the_graph_object_are_refused(self) -> None:
        for name in ("wedge", "G0"):
            graph = _graph(name)
            for edge in graph.edges:
                with self.subTest(model=name, removed=(edge.parent, edge.child)):
                    with self.assertRaises(GraphError):
                        check_graph(_without(graph, edge))
            for edge in graph.edges:
                literal = [i for i, a in enumerate(edge.atoms) if isinstance(a, LiftedLiteral)]
                if not literal:
                    continue
                atoms = list(edge.atoms)
                atom = atoms[literal[0]]
                atoms[literal[0]] = LiftedLiteral(atom.predicate, not atom.positive)
                changed = dataclasses.replace(edge, atoms=tuple(atoms))
                mutated = dataclasses.replace(graph, edges=tuple(
                    changed if e == edge else e for e in graph.edges))
                with self.subTest(model=name, changed=(edge.parent, edge.child)):
                    with self.assertRaises(GraphError):
                        check_graph(mutated)
        graph = _graph("wedge")
        for extra in (Edge("state/current/open", "Goto/applicable"),
                      Edge("Goto/command", "Enter/applicable"),
                      graph.edges[0]):
            with self.subTest(added=(extra.parent, extra.child)):
                with self.assertRaises(GraphError):
                    check_graph(dataclasses.replace(graph, edges=graph.edges + (extra,)))
        equals = next(e for e in graph.edges if any(isinstance(a, ParameterEquals)
                                                    for a in e.atoms))
        dropped = dataclasses.replace(equals, atoms=equals.atoms[1:])
        with self.assertRaises(GraphError):
            check_graph(dataclasses.replace(graph, edges=tuple(
                dropped if e == equals else e for e in graph.edges)))
        # An observation node whose case atom is read on the current slice.
        node = graph.node("CooperateOpen/observation/status")
        model = node.model
        moved = dataclasses.replace(model, sources=tuple(
            (name, f"state/current/{name}") for name, _ in model.sources))
        changed = dataclasses.replace(node, model=moved)
        changed = dataclasses.replace(changed, digest=node_digest(changed.id, changed.kind, moved))
        current_slice = dataclasses.replace(
            graph, nodes=tuple(changed if n.id == node.id else n for n in graph.nodes),
            edges=tuple(e for e in graph.edges if e.child != node.id) + changed.reads())
        with self.assertRaisesRegex(GraphError, "not a next or a static node"):
            check_graph(current_slice)
        # A cycle: an edge from a next node back into the applicable node of its skill.
        with self.assertRaisesRegex(GraphError, "cycle"):
            check_graph(dataclasses.replace(graph, edges=graph.edges + (
                Edge("Goto/next/at", "Goto/command"),)))
        with self.assertRaisesRegex(GraphError, "duration"):
            dataclasses.replace(graph.nodes[0], kind="duration")
        _REPORT["node kinds"] = len(NODE_KINDS)
        self.assertEqual(len(NODE_KINDS), 11)


# ── item 3: first match ─────────────────────────────────────────────────────────────────────
class TestFirstMatch(unittest.TestCase):
    """Gate item 3: the case the graph selects by context is the case `first_case` selects,
    on every reachable literal state and ground action; so the contexts of a node are exclusive
    and cover every state (`selected_case` never raises here)."""

    def test_outcome_and_observation_cases(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                graph = _graph(name)
                g = Grounding(domain, problem)
                m = ReferenceModel(g)
                compared = 0
                for s in _reference_closure(domain, problem):
                    for a in g.actions:
                        skill = g.skill_of(a)
                        binding = g.binding(a)
                        found = evaluate(graph, g, s, a)
                        cases = skill.outcome_cases if len(skill.outcomes) >= 2 else ()
                        if found.executed and cases:
                            self.assertEqual(found.outcome_case,
                                             _index(cases, m.first_case(s, cases, binding)))
                            self.assertEqual(selected_case(graph, g, f"{a.skill}/outcome", a, s),
                                             found.outcome_case)
                            compared += 1
                        else:
                            self.assertIsNone(found.outcome_case)
                        posts = {post for (post, _), p in m.step(s, a).items() if p > 0}
                        for co in skill.observation_cases:
                            for post in posts:
                                self.assertEqual(
                                    selected_case(graph, g, f"{a.skill}/observation/{co.channel}",
                                                  a, post),
                                    _index(co.cases, m.first_case(post, co.cases, binding)))
                                compared += 1
                self.assertGreater(compared, 0)


# ── item 5: meaning ─────────────────────────────────────────────────────────────────────────
class TestMeaning(unittest.TestCase):
    """Gate item 5: the joint distribution of next state and observation, computed by
    evaluating each node of the graph from the values of its parents only, equals
    `ReferenceModel.step` exactly on every reachable literal state and ground action, and the
    compiled tables equal it as the T4 test compares them. Rewards are not compared: the graph
    has no reward node (decision 4; the rewards are carried, not mapped)."""

    def test_reachable_states_steps_and_initial_distribution(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                graph = _graph(name)
                g = Grounding(domain, problem)
                m = ReferenceModel(g)
                states = _reference_closure(domain, problem)
                self.assertEqual(_graph_closure(graph, g), set(states))
                self.assertEqual(dict(initial(graph, g)), dict(g.initial_support()))
                for s in states:
                    for a in g.actions:
                        found = evaluate(graph, g, s, a)
                        self.assertEqual(found.joint, m.step(s, a), (state_text(s), a.name))
                        self.assertEqual(found.applicable, m.applicable(s, a))
                        self.assertEqual(found.executed, found.applicable and not g.is_goal(s))
                        if found.executed:
                            self.assertEqual(list(found.outcome), m.outcomes(s, a))
                        else:
                            self.assertEqual(found.outcome, ())

    def test_compiled_tables(self) -> None:
        for name in BASES:
            with self.subTest(model=name):
                domain, problem = _model(name)
                graph = _graph(name)
                g = Grounding(domain, problem)
                tables = compile_tables(domain, problem)
                channels = [c.name for c in domain.observation_channels]
                literal = {state_text(s): s for s in _graph_closure(graph, g)}

                def base(text: str) -> str:
                    return text[:-len(NO_OP_SUFFIX)] if text.endswith(NO_OP_SUFFIX) else text
                self.assertEqual({base(n) for n in tables.states}, set(literal))
                self.assertEqual(tables.actions, tuple(a.name for a in g.actions))
                for i, state_name in enumerate(tables.states):
                    s = literal[base(state_name)]
                    for ai, a in enumerate(g.actions):
                        found = evaluate(graph, g, s, a)
                        joint: Dict[Tuple[str, str], Fraction] = {}
                        for j, p in tables.T[ai][i]:
                            target = tables.states[j]
                            self.assertEqual(target.endswith(NO_OP_SUFFIX), not found.executed)
                            for o, q in tables.Z[ai][j]:
                                key = (base(target), tables.observations[o])
                                joint[key] = joint.get(key, Fraction(0)) + p * q
                        expected = {(state_text(sp), observation_text(vis, syms, channels)): p
                                    for (sp, (vis, syms)), p in found.joint.items()}
                        self.assertEqual(joint, expected, (state_name, a.name))
                self.assertEqual({tables.states[i]: p for i, p in tables.b0},
                                 {state_text(s): p for s, p in initial(graph, g)})

    # ── "from the values of its parents only", shown by substitution on the wedge graph ──
    def _wedge(self) -> Tuple[Graph, Grounding, List[State]]:
        domain, problem = _model("wedge")
        return _graph("wedge"), Grounding(domain, problem), _reference_closure(domain, problem)

    def _replace(self, graph: Graph, node_id: str, model: Any) -> Graph:
        node = dataclasses.replace(graph.node(node_id), model=model)
        nodes = tuple(node if n.id == node_id else n for n in graph.nodes)
        edges = tuple(e for e in graph.edges if e.child != node_id) + node.reads()
        return dataclasses.replace(graph, nodes=nodes, edges=edges)

    def test_a_next_node_that_deletes_everything(self) -> None:
        graph, g, states = self._wedge()
        steps = [(s, a) for s in states for a in g.actions
                 if a.skill == "Inspect" and evaluate(graph, g, s, a).executed]
        # A predicate Inspect never writes, with literals in some state where Inspect executes.
        name = next(p.name for p in graph.predicates if (p.fluent or not p.observable)
                    and any(lit[0] == p.name for s, _ in steps for lit in s))
        old = graph.node(f"Inspect/next/{name}").model
        self.assertEqual(old.effects, ())
        arity = len(graph.predicate(name).param_types)
        model = NextModel(name, old.current, "Inspect/command", "Inspect/executed",
                          "Inspect/outcome",
                          (LabelEffects("seen", (("*",) * arity,), ()),))
        changed = self._replace(graph, f"Inspect/next/{name}", model)
        touched = 0
        for s, a in steps:
            before = {post for post, _ in evaluate(graph, g, s, a).joint}
            after = {post for post, _ in evaluate(changed, g, s, a).joint}
            self.assertEqual(after, {frozenset(lit for lit in post if lit[0] != name)
                                     for post in before})
            touched += any(lit[0] == name for lit in s)
        self.assertGreater(touched, 0)

    def test_an_observation_node_with_another_list(self) -> None:
        graph, g, states = self._wedge()
        node = "Inspect/observation/indicator"
        old = graph.node(node).model
        self.assertIsInstance(old, ObservationModel)
        only = Case(0, (), Deterministic("shows_jam"), Context((), ()),
                    case_digest((), Deterministic("shows_jam")))
        changed = self._replace(graph, node, dataclasses.replace(old, cases=(only,)))
        compared = 0
        for s in states:
            for a in g.actions:
                if a.skill != "Inspect":
                    continue
                before = evaluate(graph, g, s, a)
                if not before.executed:
                    continue
                symbols = {o[1] for _, o in evaluate(changed, g, s, a).joint}
                self.assertEqual({sym[1] for sym in symbols}, {"shows_jam"})
                self.assertIn("shows_free", {o[1][1] for _, o in before.joint})
                compared += 1
        self.assertGreater(compared, 0)

    def test_a_removed_edge_stops_the_evaluation(self) -> None:
        graph, g, states = self._wedge()
        edge = next(e for e in graph.parents("CooperateOpen/applicable")
                    if e.parent == "state/current/open")
        broken = _without(graph, edge)
        action = next(a for a in g.actions if a.skill == "CooperateOpen")
        with self.assertRaisesRegex(GraphError, "CooperateOpen/applicable"):
            evaluate(broken, g, states[0], action)
        other = next(a for a in g.actions if a.skill == "Goto")
        self.assertTrue(evaluate(broken, g, states[0], other).joint)

    def test_node_value_from_made_up_parent_values(self) -> None:
        graph = _graph("wedge")
        values = graph.parameter_values()
        applicable = graph.node("Goto/applicable")
        parents: Dict[str, Any] = {
            "Goto/command": (("agent", "A"), ("place", "handle_left")),
            "state/static/handle": frozenset({("handle_left",), ("handle_right",)}),
            "state/current/at": frozenset(),
        }
        self.assertEqual(node_value(applicable, parents, values), ((True, Fraction(1)),))
        parents["state/current/at"] = frozenset({("B", "handle_left")})
        self.assertEqual(node_value(applicable, parents, values), ((False, Fraction(1)),))
        parents["state/static/handle"] = frozenset({("handle_right",)})
        parents["state/current/at"] = frozenset()
        self.assertEqual(node_value(applicable, parents, values), ((False, Fraction(1)),))
        with self.assertRaises(GraphError):
            node_value(applicable, {"Goto/command": parents["Goto/command"]}, values)

        nxt = graph.node("Goto/next/at")
        parents = {"state/current/at": frozenset({("A", "goal"), ("B", "handle_right")}),
                   "Goto/command": (("agent", "A"), ("place", "handle_left")),
                   "Goto/executed": True, "Goto/outcome": "arrived"}
        self.assertEqual(node_value(nxt, parents, values),
                         ((frozenset({("A", "handle_left"), ("B", "handle_right")}),
                           Fraction(1)),))
        for executed, label in ((False, None), (True, "refused")):
            parents.update({"Goto/executed": executed, "Goto/outcome": label})
            self.assertEqual(node_value(nxt, parents, values),
                             ((parents["state/current/at"], Fraction(1)),))
        identity = graph.node("Goto/next/open")
        self.assertEqual(node_value(identity, {"state/current/open": frozenset({("door",)})},
                                    values), ((frozenset({("door",)}), Fraction(1)),))
        with self.assertRaises(GraphError):
            node_value(graph.node("Goto/command"), {}, values)


# ── round two: refusals, tables, free orders, canonical content ─────────────────────────────
def _skill(document: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in document["domain"]["skills"] if s["name"] == name)


class TestRefusals(unittest.TestCase):
    """What the node table cannot hold is refused by name, never dropped."""

    def test_a_registry_effect_on_an_observable_static_is_refused(self) -> None:
        # The IR loads it (its registry check tests declaration, arity and types).
        for skill in BOX_PUSH_V1.skills:
            for positive in (True, False):
                effect = Effect(Predicate("light", ("box",)), positive)
                changed = dataclasses.replace(skill, effects=tuple(skill.effects) + (effect,))
                domain = dataclasses.replace(BOX_PUSH_V1, skills=tuple(
                    changed if s is skill else s for s in BOX_PUSH_V1.skills))
                with self.subTest(skill=str(skill.name), add=positive):
                    with self.assertRaisesRegex(GraphError, rf"{skill.name}.*light"):
                        build_graph(domain)

    def test_a_declared_outcome_on_a_static_is_refused_by_the_ir_first(self) -> None:
        document = corpus.base_document("wedge")
        _skill(document, "Goto")["outcomes"][0]["effects"].append(
            {"predicate": {"name": "handle", "args": ["place"]}, "positive": True})
        with self.assertRaisesRegex(ValueError, "static predicate handle"):
            accept(document, STAMP)

    def test_the_scope_names_are_reserved(self) -> None:
        for reserved in ("state", "problem"):
            document = corpus.base_document("wedge")
            _skill(document, "Goto")["name"] = reserved
            domain, problem = _loaded(document)          # the IR loads it
            with self.subTest(name=reserved):
                with self.assertRaisesRegex(GraphError, f"skill {reserved}"):
                    build_graph(domain, problem)
                with self.assertRaisesRegex(GraphError, f"skill {reserved}"):
                    build_graph(domain)


class TestFreeOrders(unittest.TestCase):
    """The content digest ignores exactly the three free orders of decision 4."""

    def test_the_order_of_the_outcomes_is_kept(self) -> None:
        document = corpus.base_document("wedge")
        _skill(document, "ClearJam")["outcomes"].reverse()
        other = build_graph(*_loaded(document))
        reference = build_graph(*_loaded(corpus.base_document("wedge")))
        self.assertNotEqual(other.to_json(), reference.to_json())
        self.assertFalse(same_structure(other, reference))

    def test_the_order_of_the_outcomes_is_kept_in_a_next_node(self) -> None:
        # Built: ClearJam's `unchanged` outcome also deletes `wedged(door)`, so the next node of
        # `wedged` holds effects of two outcomes; their order is the outcomes' order.
        def built(reverse: bool) -> Graph:
            document = corpus.base_document("wedge")
            outcomes = _skill(document, "ClearJam")["outcomes"]
            outcomes[1]["effects"] = [{"predicate": {"name": "wedged", "args": ["door"]},
                                       "positive": False}]
            if reverse:
                outcomes.reverse()
            return build_graph(*_loaded(document))
        one, two = built(False), built(True)
        self.assertNotEqual(one.node("ClearJam/next/wedged").digest,
                            two.node("ClearJam/next/wedged").digest)

    def test_the_order_of_the_goal_literals_is_kept(self) -> None:
        document = corpus.base_document("wedge")
        self.assertEqual(len(document["problem"]["goal"]), 2)
        document["problem"]["goal"].reverse()
        self.assertFalse(same_structure(build_graph(*_loaded(document)),
                                        build_graph(*_loaded(corpus.base_document("wedge")))))

    def test_the_order_of_the_prior_entries_is_kept(self) -> None:
        document = corpus.base_document("G1")
        self.assertEqual(len(document["problem"]["hidden_prior"]), 2)
        document["problem"]["hidden_prior"].reverse()
        self.assertFalse(same_structure(build_graph(*_loaded(document)),
                                        build_graph(*_loaded(corpus.base_document("G1")))))

    def test_the_order_of_the_declarations_is_in_no_node(self) -> None:
        # Two observable fluents (`at`, `open`) exchanged: the tables differ, no node does.
        document = corpus.base_document("wedge")
        predicates = document["domain"]["predicates"]
        i, j = (k for k, p in enumerate(predicates) if p["name"] in ("at", "open"))
        predicates[i], predicates[j] = predicates[j], predicates[i]
        other = build_graph(*_loaded(document))
        reference = build_graph(*_loaded(corpus.base_document("wedge")))
        self.assertTrue(same_structure(other, reference))
        self.assertNotEqual(other.to_json(), reference.to_json())
        # The `visible` node lists its sources sorted by name, here against the declarations.
        self.assertEqual([p["name"] for p in other.to_json()["predicates"]
                          if p["name"] in ("at", "open")], ["open", "at"])
        for graph in (other, reference):
            sources = graph.node("Goto/visible").to_json()["model"]["sources"]
            self.assertEqual([name for name, _ in sources], ["at", "open"])

    def test_two_effects_of_one_sign_on_one_predicate_are_free(self) -> None:
        # Built: a second add on `at` in Goto's `arrived` outcome (no base model has one).
        def built(first: List[str], second: List[str]) -> Graph:
            document = corpus.base_document("wedge")
            effects = _skill(document, "Goto")["outcomes"][0]["effects"]
            effects[1:] = [{"predicate": {"name": "at", "args": first}, "positive": True},
                           {"predicate": {"name": "at", "args": second}, "positive": True}]
            return build_graph(*_loaded(document))
        one = built(["agent", "place"], ["B", "goal"])
        self.assertTrue(same_structure(one, built(["B", "goal"], ["agent", "place"])))
        self.assertFalse(same_structure(one, built(["agent", "place"], ["A", "goal"])))


class TestTables(unittest.TestCase):
    """The builder's tables hold the IR's values (gate item 1)."""

    def test_the_three_values_of_depends_on(self) -> None:
        domain, problem = _model("wedge")
        patterns = (Predicate("open", ("door",)), Predicate("at", ("agent", "*")))
        values = {"Goto": None, "Enter": (), "CooperateOpen": patterns}
        domain = dataclasses.replace(domain, skills=tuple(
            dataclasses.replace(s, depends_on=values.get(str(s.name), s.depends_on))
            for s in domain.skills))
        graph = build_graph(domain, problem)
        stored = {s.name: s.depends_on for s in graph.skills}
        self.assertIsNone(stored["Goto"])
        self.assertEqual(stored["Enter"], ())
        self.assertEqual(stored["CooperateOpen"], patterns)
        self.assertEqual(graph.to_json()["skills"][2]["depends_on"],
                         [p.canonical() for p in patterns])

    def test_the_tables_equal_the_ir(self) -> None:
        # G1 beside wedge and G0: neither of those two has a problem object.
        with_objects = with_init = 0
        for name in ("wedge", "G0", "G1"):
            with self.subTest(model=name):
                domain, problem = _model(name)
                first = domain.skills[0]
                own = Provenance("a skill of its own", ModelVersion(5, "skill"))
                # A prior that is not symmetric and a note, which no base model has.
                skewed = dataclasses.replace(domain.parameters[0],
                                             prior=BetaPrior(Fraction(2), Fraction(5)),
                                             note="a parameter note")
                domain = dataclasses.replace(
                    domain, skills=(dataclasses.replace(first, provenance=own),)
                    + domain.skills[1:], parameters=(skewed,) + domain.parameters[1:])
                graph = build_graph(domain, problem)
                self.assertEqual(graph.types, domain.types)
                self.assertEqual(graph.constants, tuple((c.name, c.type)
                                                        for c in domain.constants))
                self.assertTrue(graph.constants)
                self.assertEqual([(p.name, p.param_types, p.fluent, p.observable)
                                  for p in graph.predicates],
                                 [(str(p.name), p.param_types, p.fluent, p.observable)
                                  for p in domain.predicates])
                self.assertEqual([(c.name, c.symbols) for c in graph.channels],
                                 [(c.name, c.symbols) for c in domain.observation_channels])
                self.assertEqual([(p.name, p.prior, p.value, p.note) for p in graph.parameters],
                                 [(p.name, (p.prior.a, p.prior.b), p.value, p.note)
                                  for p in domain.parameters])
                self.assertEqual((graph.parameters[0].prior, graph.parameters[0].note),
                                 ((Fraction(2), Fraction(5)), "a parameter note"))
                assert graph.problem is not None
                self.assertEqual(graph.problem.objects, tuple((o.name, o.type)
                                                              for o in problem.objects))
                with_objects += bool(graph.problem.objects)
                self.assertEqual(graph.problem.init, problem.init)
                with_init += bool(graph.problem.init)
                self.assertEqual((graph.problem.name, graph.problem.domain),
                                 (problem.name, problem.domain))
                for entry, skill in zip(graph.skills, domain.skills):
                    p = skill.provenance
                    self.assertEqual((entry.provenance.source, entry.provenance.revision,
                                      entry.provenance.label),
                                     (p.source, p.model_version.revision,
                                      p.model_version.label))
                self.assertEqual(graph.skills[0].provenance.source, "a skill of its own")
                self.assertNotEqual(graph.skills[1].provenance, graph.skills[0].provenance)
                assert graph.provenance is not None
                self.assertEqual((graph.provenance.source, graph.model_version),
                                 (domain.provenance.source, (domain.model_version.revision,
                                                             domain.model_version.label)))
        self.assertGreater(with_objects, 0)
        self.assertGreater(with_init, 0)

    def test_the_json_tables_equal_the_canonical_forms(self) -> None:
        for name in ("wedge", "G0", "G1"):
            with self.subTest(model=name):
                domain, problem = _model(name)
                # One skill with a stamp of its own (in every base model all skills share the
                # domain's).
                own = Provenance("a skill of its own", ModelVersion(5, "skill"))
                # And a first named parameter with a prior that is not symmetric and a note.
                skewed = dataclasses.replace(domain.parameters[0],
                                             prior=BetaPrior(Fraction(2), Fraction(5)),
                                             note="a parameter note")
                domain = dataclasses.replace(
                    domain, skills=(dataclasses.replace(domain.skills[0], provenance=own),)
                    + domain.skills[1:], parameters=(skewed,) + domain.parameters[1:])
                data = build_graph(domain, problem).to_json()
                self.assertEqual((data["parameters"][0]["prior"], data["parameters"][0]["note"]),
                                 (["2", "5"], "a parameter note"))
                d, p = domain.canonical(), problem.canonical()
                self.assertEqual(data["domain"], d["name"])
                self.assertEqual("{1}.r{0}".format(*data["model_version"]), d["model_version"])
                self.assertEqual(data["types"], d["types"])
                self.assertEqual(data["constants"], [[c["name"], c["type"]]
                                                     for c in d.get("constants", [])])
                self.assertEqual(
                    [(x["name"], x["param_types"], x["fluent"], x["observable"])
                     for x in data["predicates"]],
                    [(x["name"], x["param_types"], x["fluent"], x.get("observable", True))
                     for x in d["predicates"]])
                self.assertIn(False, [x["observable"] for x in data["predicates"]])
                self.assertIn(False, [x["fluent"] for x in data["predicates"]])
                self.assertEqual(data["channels"], [{"name": c["name"], "symbols": c["symbols"]}
                                                    for c in d["observation_channels"]])
                self.assertEqual(
                    [(x["name"], x["prior"], x["value"], x["note"]) for x in data["parameters"]],
                    [(x["name"], x["prior"]["beta"], x.get("value"), x.get("note", ""))
                     for x in d["parameters"]])
                self.assertEqual(
                    [(x["name"], x["declared"], x["provenance"]["source"],
                      "{label}.r{revision}".format(**x["provenance"]), x["depends_on"])
                     for x in data["skills"]],
                    [(x["name"], "provenance" in d, x["provenance"]["source"],
                      x["provenance"]["model_version"], x.get("depends_on"))
                     for x in d["skills"]])
                self.assertEqual((data["provenance"]["source"],
                                  "{label}.r{revision}".format(**data["provenance"])),
                                 (d["provenance"]["source"], d["provenance"]["model_version"]))
                self.assertEqual(data["problem"], {
                    "name": p["name"], "domain": p["domain"],
                    "objects": [[o["name"], o["type"]] for o in p["objects"]],
                    "init": p["init"]})

    def test_nothing_that_is_not_canonical(self) -> None:
        domain, problem = _model("wedge")
        described = dataclasses.replace(
            domain,
            predicates=(dataclasses.replace(domain.predicates[0], description="a description"),)
            + domain.predicates[1:],
            provenance=dataclasses.replace(domain.provenance, note="a note"),
            skills=(dataclasses.replace(domain.skills[0], provenance=dataclasses.replace(
                domain.skills[0].provenance, note="a skill note")),) + domain.skills[1:])
        self.assertNotEqual(described, domain)
        self.assertEqual(described.canonical(), domain.canonical())
        self.assertEqual(build_graph(described, problem).to_json(),
                         build_graph(domain, problem).to_json())


class TestRoundTwoChecks(unittest.TestCase):

    def test_observation_parents_without_repeats(self) -> None:
        # Built: `open(door)` twice in CooperateOpen's `status` list, in two cases.
        document = corpus.base_document("wedge")
        cases = _skill(document, "CooperateOpen")["observation_cases"]["status"]
        cases.insert(0, {"when": [{"literal": {"name": "open", "args": ["door"]},
                                   "positive": True},
                                  {"literal": {"name": "at", "args": ["agent", "handle_left"]},
                                   "positive": True}],
                         "distribution": {"deterministic": "ok"}})
        domain, problem = _loaded(document)
        graph = build_graph(domain, problem)
        self.assertEqual(_fields(written_view(graph)), _fields(dbn_view(domain)))
        view = next(v for v in written_view(graph) if v.skill == "CooperateOpen")
        self.assertEqual(view.observation_parents,
                         (("status", ("open(door)", "at(agent,handle_left)")),))

    def test_the_nominal_label_of_a_list(self) -> None:
        later = []
        for name in BASES:
            domain, _ = _model(name)
            graph = _graph(name)
            for skill in domain.skills:
                if len(skill.outcomes) >= 2:
                    nominal = graph.node(f"{skill.name}/outcome").model.nominal
                    self.assertEqual(nominal, skill.outcome_label, (name, str(skill.name)))
                    if skill.outcome_label != skill.outcomes[0].label:
                        later.append((name, str(skill.name)))
        self.assertTrue(later)

    def test_exactly_one_context_holds(self) -> None:
        graph = _graph("wedge")
        node = graph.node("ClearJam/outcome")
        cases = node.model.cases
        wedged, jammed = (c.atoms for c in cases[:2])
        self.assertEqual([(c.context.own, c.context.earlier) for c in cases],
                         [(wedged, ()), (jammed, (wedged,)), ((), (wedged, jammed))])
        loose = dataclasses.replace(cases[2], context=Context((), ()))
        model = dataclasses.replace(node.model, cases=cases[:2] + (loose,))
        broken = dataclasses.replace(graph, nodes=tuple(
            dataclasses.replace(n, model=model) if n.id == node.id else n for n in graph.nodes))
        g = Grounding(*_model("wedge"))
        action = next(a for a in g.actions if a.skill == "ClearJam")
        state = frozenset({("wedged", ("door",))})
        self.assertEqual(selected_case(graph, g, node.id, action, state), 0)
        with self.assertRaisesRegex(GraphError, "2 case contexts hold"):
            selected_case(broken, g, node.id, action, state)

    def test_the_grounding_must_be_of_the_graph(self) -> None:
        graph = _graph("wedge")
        jam = Grounding(*_model("jam"))
        state = jam.initial_support()[0][0]
        for call in (lambda: evaluate(graph, jam, state, jam.actions[0]),
                     lambda: initial(graph, jam),
                     lambda: selected_case(graph, jam, "Goto/outcome", jam.actions[0], state)):
            with self.assertRaisesRegex(GraphError, "grounding"):
                call()
        # The problem's name alone differs (jam and wedge share their problem name).
        domain, problem = _model("wedge")
        renamed = Grounding(domain, dataclasses.replace(problem, name="another-problem"))
        state = renamed.initial_support()[0][0]
        action = renamed.actions[0]
        for call in (lambda: evaluate(graph, renamed, state, action),
                     lambda: initial(graph, renamed),
                     lambda: selected_case(graph, renamed, "Goto/outcome", action, state)):
            with self.assertRaisesRegex(GraphError, "grounding"):
                call()

    def test_missing_sources_raise_graph_error(self) -> None:
        graph = _graph("wedge")
        node = graph.node("ClearJam/outcome")
        model = dataclasses.replace(node.model, sources=tuple(
            (name, "state/current/nothing") for name, _ in node.model.sources))
        broken = dataclasses.replace(graph, nodes=tuple(
            dataclasses.replace(n, model=model) if n.id == node.id else n for n in graph.nodes))
        g = Grounding(*_model("wedge"))
        action = next(a for a in g.actions if a.skill == "ClearJam")
        with self.assertRaisesRegex(GraphError, "no value"):
            selected_case(broken, g, node.id, action, frozenset())


# ── determinism ─────────────────────────────────────────────────────────────────────────────
class TestDeterminism(unittest.TestCase):

    def test_order_and_json_do_not_depend_on_dict_or_set_order(self) -> None:
        # The same text from the model and from its canonical form read back; the module also
        # passes under PYTHONHASHSEED=1 and =2 (run by the reviewer), with one sha256 of the text.
        domain, problem = _model("wedge")
        again = DomainIR.from_canonical(json.loads(json.dumps(domain.canonical())))
        texts = {json.dumps(build_graph(d, problem).to_json(), sort_keys=True)
                 for d in (domain, again)}
        self.assertEqual(len(texts), 1)
        graph = _graph("wedge")
        self.assertEqual([n.id for n in graph.nodes][:3],
                         ["state/current/at", "state/current/open", "state/current/jammed"])


# ── item 15 for this module ─────────────────────────────────────────────────────────────────
class TestImports(unittest.TestCase):

    def test_graph_imports_only_the_standard_library_shared_and_pomdp_ground(self) -> None:
        tree = ast.parse((ROOT / "pomdp" / "graph.py").read_text(encoding="utf-8"))
        allowed = {"shared.skill_ir", "shared.versioning", "pomdp.ground"}
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                found.append(node.module or "")
        self.assertTrue(found)
        for name in found:
            with self.subTest(module=name):
                self.assertTrue(name in allowed or name == "__future__"
                                or name.split(".")[0] in sys.stdlib_module_names, name)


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
