"""T12 S2b, second part (ADR `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`): the adapter to
`shared.versioning.ModelPatch` (decision 8, last bullet), `equivalent_on_instance` (decision 5,
the last row of the table of events) and gate item 11b on the results of accepted operations.

The expected values are literals of this file or values of the other side: for item 11b the
minimal difference sets of `pomdp.structure` (`tests.t12_corpus.minimal_difference_sets`), which
imports no `pomdp.graph`. The results of item 11b are the results the two meaning tests make
(`tests/test_t12_patch.py` `TestMeaning`, seed `meaning`; `tests/test_t12_operations.py`
`TestMeaningOnResults`, seed `meaning-ops`), made again here by the same calls. Offline and
deterministic; the opt-in sizes run with `MAAOS_T12_FULL=1`.
"""
from __future__ import annotations

import copy
import json
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Tuple

import pomdp
from pomdp import patch as P
from pomdp.generation import Stamp, accept
from pomdp.graph import GraphError, build_graph, case_activity, equivalent_cases
from pomdp.ground import Grounding
from pomdp.structure import stand_in_domain
from shared.skill_ir import (
    Bernoulli,
    BetaPrior,
    Deterministic,
    HiddenPrior,
    LiftedLiteral,
    ParameterEquals,
    Predicate,
)
from shared.versioning import ModelPatch, ModelVersion
from tests import t12_corpus as C

T10_STAMP = Stamp(ModelVersion(0, "t12-adapter-test"), "the T12 adapter test")
_REPORT: Dict[str, Any] = {}


def _lit(name: str, *args: str, positive: bool = True) -> LiftedLiteral:
    return LiftedLiteral(Predicate(name, tuple(args)), positive)


# ── 1. the adapter to `shared.versioning.ModelPatch` ────────────────────────────────────────
INDICATOR = "Inspect/observation/indicator"
COOPERATE = "CooperateOpen/outcome"
COOPERATE_STATUS = "CooperateOpen/observation/status"


def _adapter_lineage(stamp: Stamp = P.LOAD_STAMP) -> Tuple[P.Lineage, P.Applied]:
    """The wedge model and four committed entries: (1) one operation on one skill's decision
    list; (2) a patch with several targets, a parameter among them, one skill named twice;
    (3) the empty patch; (4) the committed inverse of (1). Returns the lineage and (1)'s result."""
    lineage = P.open_lineage(C.base_document("wedge"), stamp)
    first = P.apply(lineage, (P.SetDistribution(INDICATOR, INDICATOR + "#0",
                                                Deterministic("shows_jam")),))
    lineage = P.commit(lineage, first, P.PatchStamp("v-one", "proposer-a",
                                                    evidence="round 1, evidence e1"))
    several = (P.AddParameter("novel", BetaPrior(Fraction(1), Fraction(1))),
               P.SetDistribution(COOPERATE, COOPERATE + "#1",
                                 Bernoulli("novel", "opened", "stuck")),
               P.SetHiddenPrior((HiddenPrior(Predicate("jammed", ("door",)), "novel"),)),
               P.SetDistribution(COOPERATE_STATUS, COOPERATE_STATUS + "#1",
                                 Deterministic("ok")))
    lineage = P.commit(lineage, P.apply(lineage, several), P.PatchStamp("v-two", "proposer-b"))
    lineage = P.commit(lineage, P.apply(lineage, ()), P.PatchStamp("v-three", "proposer-c"))
    lineage = P.commit(lineage, P.apply(lineage, first.inverse),
                       P.PatchStamp("v-four", "proposer-a", evidence="undo of v-one"))
    return lineage, first


#: The entry ids of `_adapter_lineage` (sha256 of the head and the operations; decision 5).
ENTRY_IDS = (
    "23310e3edb949575bd63de2271816157f80c500c11cf6db30f6b50d5d8663784",
    "996689bf2c57ad3bac5452b091fb7fef63fd1114485bbacf8bf2578a5f84ccb2",
    "c8384096b6fbbe7b470d6918609fd6bf78e4509edff8ccaf3c2dac7595ab08fb",
    "020a23949b030006fa1c7d383e405ef58828f005a2a7c495f4db57523f180f31",
)


class TestModelPatchRecord(unittest.TestCase):

    def test_every_field_of_four_entries(self) -> None:
        lineage, _ = _adapter_lineage()
        ids = [e.id for e in lineage.entries]
        self.assertEqual(len(ids), 4)
        records = [P.model_patch_record(lineage, i) for i in ids]
        v = "t12-lineage"
        self.assertEqual(records[0], ModelPatch(
            target="skill:Inspect", rationale="round 1, evidence e1",
            from_version=ModelVersion(0, v), to_version=ModelVersion(1, v), applied=True,
            tags=(f"entry:{ids[0]}", "source:proposer-a", "version:v-one",
                  "op:set_distribution")))
        self.assertEqual(records[1], ModelPatch(
            target="parameter:novel; skill:CooperateOpen; hidden_prior",
            rationale="proposer-b",
            from_version=ModelVersion(1, v), to_version=ModelVersion(2, v), applied=True,
            tags=(f"entry:{ids[1]}", "source:proposer-b", "version:v-two", "op:add_parameter",
                  "op:set_distribution", "op:set_hidden_prior", "op:set_distribution")))
        self.assertEqual(records[2], ModelPatch(
            target="model", rationale="proposer-c",
            from_version=ModelVersion(2, v), to_version=ModelVersion(3, v), applied=True,
            tags=(f"entry:{ids[2]}", "source:proposer-c", "version:v-three")))
        self.assertEqual(records[3], ModelPatch(
            target="skill:Inspect", rationale="undo of v-one",
            from_version=ModelVersion(3, v), to_version=ModelVersion(4, v), applied=True,
            tags=(f"entry:{ids[3]}", "source:proposer-a", "version:v-four",
                  "op:set_distribution")))
        self.assertEqual(tuple(ids), ENTRY_IDS)
        for k, r in enumerate(records):
            self.assertEqual(r.to_version.revision, r.from_version.revision + 1)
            self.assertEqual(r.from_version, ModelVersion(k, v))

    def test_the_inverse_is_a_new_record(self) -> None:
        lineage, first = _adapter_lineage()
        one = P.open_lineage(C.base_document("wedge"))
        one = P.commit(one, first, P.PatchStamp("v-one", "proposer-a",
                                                evidence="round 1, evidence e1"))
        before = P.model_patch_record(one, first.entry)
        self.assertEqual(P.model_patch_record(lineage, first.entry), before)
        inverse = P.model_patch_record(lineage, lineage.entries[3].id)
        self.assertNotEqual(inverse, before)
        self.assertNotEqual(lineage.entries[3].id, first.entry)
        self.assertEqual(inverse.target, before.target)
        self.assertGreater(inverse.from_version, before.to_version)

    def test_another_load_stamp(self) -> None:
        lineage, _ = _adapter_lineage(Stamp(ModelVersion(7, "thesis"), "another load"))
        records = [P.model_patch_record(lineage, e.id) for e in lineage.entries]
        self.assertEqual([(r.from_version, r.to_version) for r in records],
                         [(ModelVersion(7 + k, "thesis"), ModelVersion(8 + k, "thesis"))
                          for k in range(4)])

    def test_unknown_id_and_no_change(self) -> None:
        lineage, first = _adapter_lineage()
        frozen = copy.deepcopy(lineage)
        for e in lineage.entries:
            P.model_patch_record(lineage, e.id)
        for bad in ("nope", lineage.head[:12], lineage.origin_digest):
            with self.assertRaises(ValueError) as caught:
                P.model_patch_record(lineage, bad)
            self.assertIn(repr(bad), str(caught.exception))
        # A patch that was applied and not committed has no entry and so no record.
        pending = P.apply(lineage, (P.SetDistribution(INDICATOR, INDICATOR + "#1",
                                                      Deterministic("shows_jam")),))
        with self.assertRaises(ValueError):
            P.model_patch_record(lineage, pending.entry)
        self.assertEqual(lineage, frozen)
        with self.assertRaises(TypeError):
            P.model_patch_record(lineage.document(), first.entry)  # type: ignore[arg-type]

    def test_exports(self) -> None:
        for name in ("model_patch_record", "equivalent_on_instance"):
            self.assertIs(getattr(pomdp, name), getattr(P, name))
            self.assertIn(name, P.__all__)
        self.assertIs(pomdp.equivalent_cases, equivalent_cases)

    def test_every_entry_of_the_seq_all_walks(self) -> None:
        from tests.test_t12_operations import walks
        records = 0
        for base, index, walk in walks():
            with self.subTest(base=base, index=index):
                for k, e in enumerate(walk.entries):
                    r = P.model_patch_record(walk, e.id)
                    self.assertIsInstance(r, ModelPatch)
                    self.assertEqual(r.from_version.revision, k)
                    self.assertTrue(r.applied)
                    self.assertEqual(r.tags[0], f"entry:{e.id}")
                    records += 1
        _REPORT["records of the seq-all walks"] = records
        if not C.full_run():
            self.assertEqual(records, WALK_RECORDS)


    def test_targets_and_a_refit(self) -> None:
        """Cleanup point 8: the target of an operation on a skill, of a `replace_skill` and of
        a `remove_parameter`, each on a built entry; a refit recorded between two entries moves
        no version."""
        lineage = P.open_lineage(C.base_document("G8"))
        one = BetaPrior(Fraction(1), Fraction(1))
        peek = {k: v for k, v in C.skill_named(lineage.document(), "Peek").items()
                if k in P.WRITTEN_FIELDS}
        peek["preconditions"] = []
        patches = ((P.AddPrecondition("Swap", True, Predicate("tusk", ("w",))),),
                   (P.ReplaceSkill("Peek", peek),),
                   (P.AddParameter("spare", one),),
                   (P.RemoveParameter("spare"),))
        for k, ops in enumerate(patches):
            lineage = P.commit(lineage, P.apply(lineage, ops), P.PatchStamp(f"v{k}", "built"))
            if k == 1:                                 # a refit between the second and third
                lineage = P.record_refit(lineage, P.PatchStamp("refit", "fitter"))
        self.assertEqual(len(lineage.refits), 1)
        records = [P.model_patch_record(lineage, e.id) for e in lineage.entries]
        self.assertEqual([r.target for r in records],
                         ["skill:Swap", "skill:Peek", "parameter:spare", "parameter:spare"])
        self.assertEqual([(r.from_version.revision, r.to_version.revision) for r in records],
                         [(0, 1), (1, 2), (2, 3), (3, 4)])
        self.assertEqual([r.tags[-1] for r in records],
                         ["op:add_precondition", "op:replace_skill", "op:add_parameter",
                          "op:remove_parameter"])


#: The committed entries of the default `seq-all` walks (`WALK_COUNTS["steps"]` of
#: `tests/test_t12_operations.py`): one record each.
WALK_RECORDS = 208


# ── 2. `equivalent_on_instance` ─────────────────────────────────────────────────────────────
def _instance(lineage: P.Lineage) -> Tuple[Any, Grounding, List[Any]]:
    """The graph, the grounding (every parameter at its stand-in value) and the reachable
    states of the lineage's document."""
    domain, problem = accept(lineage.document(), T10_STAMP)
    domain = stand_in_domain(domain)
    return build_graph(domain, problem), Grounding(domain, problem), \
        C.reference_closure(domain, problem)


def _equivalent(lineage: P.Lineage) -> Tuple[Tuple[str, str], ...]:
    _, g, states = _instance(lineage)
    return P.equivalent_on_instance(lineage, g, states)


#: `CooperateOpen` is executed only where `at(agent, handle_left)` holds (a precondition).
JAMMED = _lit("jammed", "door")
AT_LEFT = _lit("at", "agent", "handle_left")
WEDGE = Deterministic("wedge")


def _with_case(atoms: Tuple[Any, ...], distribution: Any = WEDGE
               ) -> Tuple[P.Lineage, str]:
    """The wedge model with a case added at position 1 of `CooperateOpen/outcome`."""
    lineage = P.open_lineage(C.base_document("wedge"))
    res = P.apply(lineage, (P.AddCase(COOPERATE, atoms, distribution, 1),))
    return P.commit(lineage, res, C.harness_stamp("t12-adapter")), res.id_map.created[0]


#: Per default base model: the pairs `equivalent_on_instance` reports at the origin.
BASE_PAIRS = {"jam": 0, "wedge": 0, "G0": 0, "G1": 0, "G2": 0, "G3": 0}


class TestEquivalentOnInstance(unittest.TestCase):

    def test_a_written_differently_equal_on_the_instance(self) -> None:
        # (a) `jammed(door)` and `jammed(door), at(agent, handle_left)`: the second atom holds
        # on every executed step, so both hold on the same points, with one distribution.
        lineage, new = _with_case((JAMMED, AT_LEFT))
        self.assertEqual(_equivalent(lineage), ((COOPERATE + "#0", new),))
        graph, g, states = _instance(lineage)
        self.assertEqual(equivalent_cases(graph, g, COOPERATE, states), ((0, 1),))
        self.assertEqual(P.duplicate_of(lineage), {})

    def test_b_after_a_change_on_one_reachable_point(self) -> None:
        # (b) `wedged(door)` added to the new case: at the first CooperateOpen with the door
        # jammed and not wedged, the first case holds and the new one does not.
        lineage, new = _with_case((JAMMED, AT_LEFT))
        lineage = P.commit(lineage, P.apply(lineage, (P.NarrowCase(
            COOPERATE, new, _lit("wedged", "door")),)), C.harness_stamp("t12-adapter"))
        self.assertEqual(_equivalent(lineage), ())

    def test_c_same_conditions_other_distribution(self) -> None:
        lineage, _ = _with_case((JAMMED, AT_LEFT), Deterministic("stuck"))
        self.assertEqual(_equivalent(lineage), ())

    def test_d_equal_content_is_a_duplicate(self) -> None:
        lineage, new = _with_case((JAMMED,))
        self.assertEqual(P.duplicate_of(lineage), {new: COOPERATE + "#0"})
        self.assertEqual(_equivalent(lineage), ())

    def test_e_nothing_changes(self) -> None:
        lineage, _ = _with_case((JAMMED, AT_LEFT))
        frozen = copy.deepcopy(lineage)
        graph, g, states = _instance(lineage)
        digests = [n.digest for n in graph.nodes]
        text = json.dumps(graph.to_json(), sort_keys=True)
        P.equivalent_on_instance(lineage, g, iter(states))
        for node in lineage.nodes():
            equivalent_cases(graph, g, node, states)
        self.assertEqual(lineage, frozen)
        self.assertEqual([n.digest for n in graph.nodes], digests)
        self.assertEqual(json.dumps(graph.to_json(), sort_keys=True), text)

    def test_the_points_and_the_errors(self) -> None:
        lineage, _ = _with_case((JAMMED, AT_LEFT))
        graph, g, states = _instance(lineage)
        # No evaluation point: no pair.
        self.assertEqual(equivalent_cases(graph, g, COOPERATE, ()), ())
        self.assertEqual(P.equivalent_on_instance(lineage, g, ()), ())
        # A node of another kind, an unknown node: the error `case_activity` gives.
        for node in ("CooperateOpen/applicable", "CooperateOpen/nowhere"):
            with self.assertRaises(GraphError) as theirs:
                case_activity(graph, g, node, states)
            with self.assertRaises(GraphError) as mine:
                equivalent_cases(graph, g, node, states)
            self.assertEqual(str(mine.exception), str(theirs.exception))
        # A list with one case (Enter's status channel) gives no pair.
        self.assertEqual(equivalent_cases(graph, g, "Enter/observation/status", states), ())

    def test_an_observation_list(self) -> None:
        # Inspect's indicator: a case `jammed(door), not open(door)` beside `jammed(door)`.
        # Inspect requires `not open(door)`, and an executed Inspect keeps the door closed, so
        # on every next state both hold together.
        lineage = P.open_lineage(C.base_document("wedge"))
        dist = Bernoulli("inspect_accuracy", "shows_jam", "shows_free")
        res = P.apply(lineage, (P.AddCase(INDICATOR, (JAMMED, _lit("open", "door",
                                                                    positive=False)),
                                          dist, 1),))
        lineage = P.commit(lineage, res, C.harness_stamp("t12-adapter"))
        self.assertEqual(_equivalent(lineage), ((INDICATOR + "#0", res.id_map.created[0]),))

    def test_five_wrong_versions(self) -> None:
        """Cleanup point 9: one built row per wrong version of `equivalent_cases` the read
        named, each a literal that the wrong version does not give: (1) the earlier case's
        points a subset of the later one's; (2) an observation list read on the state before
        the step; (3) only the first next state of a step; (4) a point keyed by the state alone;
        (5) no pair for a list of exactly two cases."""
        ok, refused = Deterministic("ok"), Deterministic("refused")
        status = COOPERATE_STATUS
        free = _lit("jammed", "door", positive=False)
        rows = {
            # (1) `jammed, wedged` holds on a strict subset of the points of `jammed`
            "subset": (COOPERATE, ((COOPERATE, (JAMMED, _lit("wedged", "door")), WEDGE, 0),),
                       ()),
            # (2) `open, wedged` holds on no next state, `open` on some; before the step
            # (CooperateOpen requires the door closed) neither holds
            "before the step": (status, ((status, (_lit("open", "door"), _lit("wedged", "door")),
                                          ok, 1),), ()),
            # (3) on a free door the step has two next states; `not jammed` holds on both,
            # `not jammed, open` on the opened one only
            "first next state": (status, ((status, (free,), ok, 0),
                                          (status, (free, _lit("open", "door")), ok, 1)),
                                 ((1, 2),)),
            # (4) `agent = A` and `place = handle_left` differ by action, on the same states
            "keyed by the state": ("Goto/outcome", (
                ("Goto/outcome", (ParameterEquals("agent", "A"),), refused, 0),
                ("Goto/outcome", (ParameterEquals("place", "handle_left"),), refused, 1)),
                ((2, 3),)),
            # (5) Enter requires `open(door)` and keeps it: a list of exactly two cases
            "two cases": ("Enter/observation/status",
                          (("Enter/observation/status", (_lit("open", "door"),), ok, 0),),
                          ((0, 1),)),
        }
        for name, (node, adds, want) in rows.items():
            with self.subTest(row=name):
                lineage = P.open_lineage(C.base_document("wedge"))
                res = P.apply(lineage, tuple(P.AddCase(n, atoms, d, at)
                                             for n, atoms, d, at in adds))
                lineage = P.commit(lineage, res, C.harness_stamp("t12-adapter"))
                graph, g, states = _instance(lineage)
                self.assertEqual(equivalent_cases(graph, g, node, states), want)

    def test_pairs_in_two_lists(self) -> None:
        """Cleanup point 10: pairs in three lists of the wedge model, two of them in one list;
        the report is in node order (Goto, Enter, CooperateOpen, ClearJam, Inspect), then in
        list order."""
        lineage = P.open_lineage(C.base_document("wedge"))
        res = P.apply(lineage, (
            P.AddCase(INDICATOR, (JAMMED, _lit("open", "door", positive=False)),
                      Bernoulli("inspect_accuracy", "shows_jam", "shows_free"), 1),
            P.AddCase(COOPERATE, (JAMMED, AT_LEFT), WEDGE, 1),
            P.AddCase(COOPERATE, (JAMMED, _lit("at", "partner", "handle_right")), WEDGE, 2),
            P.AddCase("Enter/observation/status", (_lit("open", "door"),),
                      Deterministic("ok"), 0)))
        lineage = P.commit(lineage, res, C.harness_stamp("t12-adapter"))
        indicator, n1, n2, enter = res.id_map.created
        self.assertEqual(_equivalent(lineage), (
            (enter, "Enter/observation/status#0"),
            (COOPERATE + "#0", n1), (COOPERATE + "#0", n2), (n1, n2),
            (INDICATOR + "#0", indicator)))

    def test_counts_on_the_base_models(self) -> None:
        found = {}
        for base in C.bases():
            found[base] = len(_equivalent(P.open_lineage(C.base_document(base))))
        _REPORT["equivalent_on_instance pairs per base"] = found
        if not C.full_run():
            self.assertEqual(found, BASE_PAIRS)


# ── 3. gate item 11b on the results of accepted operations ──────────────────────────────────
#: Per default base model and set of results (the first 20 accepted results of the list kinds,
#: seed `meaning`, and of the element kinds, seed `meaning-ops`): the minimal difference sets
#: over every ground action and target on the reachable states of each result, summed.
RESULT_SETS = {
    "list": {"jam": 2298, "wedge": 2490, "G0": 395, "G1": 325, "G2": 329, "G3": 464},
    "new": {"jam": 1937, "wedge": 2239, "G0": 402, "G1": 352, "G2": 308, "G3": 436},
}
#: Per default base model and set of results: the pairs `equivalent_on_instance` reports on the
#: results, summed (reported, not gated; pinned so that a wrong version shows, cleanup point 9).
RESULT_PAIRS = {
    "list": {"jam": 0, "wedge": 0, "G0": 0, "G1": 0, "G2": 0, "G3": 0},
    "new": {"jam": 0, "wedge": 0, "G0": 0, "G1": 0, "G2": 0, "G3": 0},
}
#: The two sets of results: (kinds, seed purpose), as the two meaning tests make them.
RESULT_KINDS = {"list": (C.LIST_KINDS, "meaning"), "new": (C.ELEMENT_KINDS, "meaning-ops")}


def _results(base: str, which: str) -> List[Tuple[Any, Any]]:
    count = (500 if base in C.DOORS else 100) if C.full_run() else 20
    kinds, purpose = RESULT_KINDS[which]
    return C.mixed_operations(P.open_lineage(C.base_document(base)), base, count,
                              C.sample_budget()[2], kinds, purpose)


def _sets_of(doc: Dict[str, Any]) -> Tuple[Any, Any, Dict[Tuple[str, str], Any]]:
    domain, problem = accept(doc, T10_STAMP)
    domain = stand_in_domain(domain)
    states = C.reference_closure(domain, problem)
    return domain, problem, C.minimal_difference_sets(domain, problem, states)


class TestListedParentsOnResults(unittest.TestCase):

    def test_every_minimal_set_has_a_listed_parent(self) -> None:
        sets: Dict[str, Dict[str, int]] = {"list": {}, "new": {}}
        pairs: Dict[str, Dict[str, int]] = {"list": {}, "new": {}}
        for which in ("list", "new"):
            for base in C.bases():
                done = _results(base, which)
                self.assertEqual(len(done), (500 if base in C.DOORS else 100)
                                 if C.full_run() else 20)
                sets[which][base] = pairs[which][base] = 0
                origin = P.open_lineage(C.base_document(base))
                for op, res in done:
                    with self.subTest(base=base, which=which, op=op):
                        domain, problem, minimal = _sets_of(res.document())
                        sets[which][base] += sum(len(s) for s in minimal.values())
                        self.assertEqual(C.unexplained_sets(domain, problem, minimal), [])
                    # the count of `equivalent_on_instance` pairs is not part of item 11b: its
                    # own subtest (cleanup point 11)
                    with self.subTest(base=base, which=which, op=op, part="pairs"):
                        after = P.commit(origin, res, C.harness_stamp("t12-adapter"))
                        pairs[which][base] += len(_equivalent(after))
        _REPORT["item 11b minimal sets on the results"] = sets
        _REPORT["equivalent_on_instance pairs on the results"] = pairs
        if not C.full_run():
            self.assertEqual(sets, RESULT_SETS)
            self.assertEqual(pairs, RESULT_PAIRS)

    def test_negative_control(self) -> None:
        # The first list-kind result of the wedge model: with the list of one target emptied
        # (the first key, in sorted order, that has a minimal set), a set is left unexplained.
        op, res = _results("wedge", "list")[0]
        domain, problem, minimal = _sets_of(res.document())
        key = min(k for k, s in minimal.items() if s)
        self.assertNotIn(key, C.unexplained_sets(domain, problem, minimal))
        self.assertIn(key, C.unexplained_sets(domain, problem, minimal, empty=key))


def tearDownModule() -> None:
    import os
    path = os.environ.get("MAAOS_T12_REPORT")
    if path and _REPORT:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_REPORT, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
