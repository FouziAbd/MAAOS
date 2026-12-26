"""T15 S2: `pomdp.admissible` (ADR T15, decision 6; subtask S2, acceptance criteria 1 to 3, the
forced repairs of 10 and the groups).

The rules on complete documents are checked against counts made here from the JSON, not against
the module's own, on generated patches of the base models of T13.
"""
from __future__ import annotations

import ast
import copy
import itertools
import random
import sys
import unittest
from collections import Counter
from fractions import Fraction
from typing import Any, Dict, List, Sequence, Tuple

from pomdp import admissible as M
from pomdp import candidates as K
from pomdp import patch as P
from pomdp import score as S
from pomdp.fit import Episode, Transition
from shared.skill_ir import Bernoulli, Deterministic, LiftedLiteral, Predicate
from tests import t12_corpus as C
from tests.test_t13_candidates import BASES
from tests.test_t13_score import FIRM, LIT, SOFT, atom, one, press, sampled_records, toy, two

Json = Dict[str, Any]
NODE = "Press/outcome"
SOFT_X = LiftedLiteral(Predicate("soft", ("x",)))
LIT_X = LiftedLiteral(Predicate("lit", ("x",)))


# ── counted here, from the JSON ─────────────────────────────────────────────────────────────
def named(document: Json) -> Counter:
    """How often each declared parameter is written in a probability."""
    declared = document["domain"].get("parameters") or []
    out: Counter = Counter({p["name"]: 0 for p in declared})

    def walk(data: Any) -> None:
        if isinstance(data, dict):
            if set(data) == {"parameter"}:
                out[data["parameter"]] += 1
            for v in data.values():
                walk(v)
        elif isinstance(data, list):
            for v in data:
                walk(v)
    walk(document["domain"]["skills"])
    walk(document["problem"].get("hidden_prior"))
    return out


def preconditions(document: Json) -> Dict[str, Any]:
    return {s["name"]: (s.get("preconditions"), s.get("negative_preconditions"))
            for s in document["domain"]["skills"]}


def possible(document: Json) -> Dict[Tuple[str, str], int]:
    """How many labels each written list can give, summed over its cases."""
    out = {}
    for s in document["domain"]["skills"]:
        lists = {"outcome": s.get("outcome_cases") or [], **(s.get("observation_cases") or {})}
        for node, cases in lists.items():
            out[s["name"], node] = sum(1 if "deterministic" in c["distribution"] else 2
                                       for c in cases)
    return out


def names(operations: Sequence[P.Operation]) -> List[str]:
    return [op.NAME for op in operations]


class TestPool(unittest.TestCase):
    """Criterion 1."""

    def counted(self, base: str) -> Tuple[Dict[str, int], Dict[str, Tuple[int, int]]]:
        forms: Counter = Counter()
        skills: Dict[str, List[int]] = {}
        for c in M.pool(P.open_lineage(C.base_document(base))):
            op = c.operations[-1]
            narrow = isinstance(op, P.NarrowCase)
            forms["narrow" if narrow else type(op.distribution).__name__] += 1
            skills.setdefault(op.node.split("/")[0], [0, 0])[narrow] += 1
        return dict(forms), {s: (a, b) for s, (a, b) in skills.items()}

    def test_the_pins_of_6_3(self) -> None:
        forms, skills = self.counted("wedge")
        self.assertEqual(forms, {"Deterministic": 1243, "Bernoulli": 1463, "narrow": 301})
        self.assertEqual(sum(forms.values()), 3007)
        self.assertEqual(skills, {"Goto": (639, 109), "Enter": (165, 0),
                                  "CooperateOpen": (819, 78), "ClearJam": (546, 83),
                                  "Inspect": (537, 31)})
        forms, _ = self.counted("jam")
        self.assertEqual((sum(forms.values()), forms["narrow"]), (2464, 257))

    def test_it_is_the_filter_of_the_candidates(self) -> None:
        """Every candidate that is a split or a narrowing and passes the gate on its complete
        document is a member, and no other: checked with `admit` on all candidates of the small
        models and on a sample of the door models."""
        for base in BASES:
            lineage = P.open_lineage(C.base_document(base))
            listed = list(K.candidates(lineage))
            members = {c.key for c in M.pool(lineage)}
            if len(listed) > 400:
                listed = random.Random(C.seed_for(base, "t15:pool", 0)).sample(listed, 400)
            for c in listed:
                expected = (any(n in ("split_case", "narrow_case") for n in names(c.operations))
                            and isinstance(M.admit(lineage, c.operations), P.Applied))
                self.assertEqual(c.key in members, expected, c.key)

    def test_it_is_computed_again_for_every_head(self) -> None:
        lineage = P.open_lineage(C.base_document("G0"))
        first = M.pool(lineage)
        after = P.commit(lineage, P.apply(lineage, first[0].operations), P.PatchStamp("1", "t"))
        self.assertNotEqual({c.key for c in M.pool(after)}, {c.key for c in first})
        self.assertEqual(M.pool(P.open_lineage(C.base_document("G0"))), first)


class TestTheTable(unittest.TestCase):
    """Criteria 2 and 3."""

    def test_every_kind_of_operation_has_its_class(self) -> None:
        """A new kind of the patch language is outside until it is admitted by name."""
        admitted = {"split_case", "narrow_case", "set_distribution", "add_effect", "add_parameter"}
        restricted = {"merge_cases", "remove_case", "widen_case", "remove_effect",
                      "add_precondition", "remove_parameter"}
        lineage = P.open_lineage(toy([([atom("lit", "x")], one("up")), ([], one("down"))]))
        first, last = lineage.ids(NODE)
        lit = Predicate("lit", ("x",))
        examples = [
            P.SplitCase(NODE, last, SOFT_X, Deterministic("up")), P.NarrowCase(NODE, first, SOFT_X),
            P.MergeCases(NODE, last, first), P.WidenCase(NODE, first, LIT_X),
            P.AddCase(NODE, (LIT_X,), Deterministic("up")), P.RemoveCase(NODE, first),
            P.RestoreCase(NODE, first), P.MoveCase(NODE, first, 0),
            P.AddPrecondition("Press", True, lit), P.RemovePrecondition("Press", True, lit),
            P.AddOutcome("Press", "more", ()), P.RemoveOutcome("Press", "down"),
            P.AddEffect("Press", "down", True, lit), P.RemoveEffect("Press", "up", True, lit),
            P.SetNominalOutcome("Press", "down"), P.AddParameter("r", K.NEW_PRIOR),
            P.RemoveParameter("p"), P.SetHiddenPrior(()), P.SetDistribution(
                NODE, first, Deterministic("down"))]
        for op in examples:
            found = M.form_refusal(lineage, [op])
            if op.NAME in restricted or op.NAME == "set_distribution":
                self.assertEqual(found.kind, M.RESTRICTION, op.NAME)
            elif op.NAME == "remove_precondition":
                self.assertEqual(found.kind, M.INERT)
            elif op.NAME in admitted:
                self.assertIsNone(found, op.NAME)
            else:
                self.assertEqual(found.kind, M.OUTSIDE, op.NAME)
        known = {op.NAME for op in examples} | {"declare_dependency", "undeclare_dependency",
                                                "replace_skill"}
        self.assertEqual(known, {c.NAME for c in vars(P).values() if isinstance(c, type)
                                 and isinstance(getattr(c, "NAME", None), str)})

    def test_the_forms_of_set_distribution(self) -> None:
        lineage = P.open_lineage(toy([([atom("lit", "x")], one("up")),
                                      ([], two("p", "up", "down"))]))
        first, last = lineage.ids(NODE)
        fresh = P.AddParameter("r", K.NEW_PRIOR)

        def kind(case: str, d: Any, *before: P.Operation) -> Any:
            found = M.form_refusal(lineage, [*before, P.SetDistribution(NODE, case, d)])
            return None if found is None else found.kind
        self.assertIsNone(kind(first, Bernoulli("r", "up", "down"), fresh))
        self.assertIsNone(kind(first, Bernoulli("r", "down", "up"), fresh))
        self.assertEqual(kind(first, Bernoulli("p", "up", "down")), M.PARAMETER_RULE)
        self.assertEqual(kind(first, Bernoulli(Fraction(1, 2), "up", "down")), M.OUTSIDE)
        self.assertEqual(kind(first, Deterministic("down")), M.RESTRICTION)
        self.assertEqual(kind(last, Deterministic("up")), M.RESTRICTION)
        self.assertEqual(kind(last, Bernoulli("r", "up", "down"), fresh), M.RESTRICTION)

    def test_a_case_the_patch_writes_itself(self) -> None:
        lineage = P.open_lineage(toy([([], two("p", "up", "down"))]))
        last, = lineage.ids(NODE)
        split = P.SplitCase(NODE, last, SOFT_X, Deterministic("up"))
        relax = (P.AddParameter("r", K.NEW_PRIOR),
                 P.SetDistribution(NODE, "new:0", Bernoulli("r", "up", "down")))
        self.assertIsNone(M.form_refusal(lineage, [split, *relax]))
        self.assertEqual(M.form_refusal(lineage, [split, P.SetDistribution(
            NODE, "new:0", Deterministic("down"))]).kind, M.RESTRICTION)

    def test_a_split_that_names_a_declared_parameter(self) -> None:
        lineage = P.open_lineage(toy([([], two("p", "up", "down"))]))
        last, = lineage.ids(NODE)
        found = M.admit(lineage, [P.SplitCase(NODE, last, SOFT_X, Bernoulli("p", "down", "up"))])
        self.assertEqual(found.kind, M.PARAMETER_RULE)
        group, = M.unions(lineage, [P.SplitCase(NODE, last, SOFT_X,
                                                Bernoulli("p", "down", "up"))]).groups
        self.assertEqual(group.refusal.kind, M.PARAMETER_RULE)

    def test_a_union_that_names_its_new_parameter_twice(self) -> None:
        """Each operation passes alone; the complete document does not."""
        lineage = P.open_lineage(toy([([], two("p", "up", "down"))], [([], one("lo"))]))
        case, = lineage.ids(NODE)
        seen, = lineage.ids("Press/observation/signal")
        patch = [P.AddParameter("r", K.NEW_PRIOR),
                 P.SplitCase(NODE, case, SOFT_X, Bernoulli("r", "up", "down")),
                 P.SetDistribution("Press/observation/signal", seen, Bernoulli("r", "lo", "hi"))]
        self.assertIsNone(M.form_refusal(lineage, patch))
        self.assertEqual(M.admit(lineage, patch).kind, M.PARAMETER_RULE)
        found = M.unions(lineage, patch)
        self.assertEqual([(g.operations, g.refusal.kind) for g in found.groups],
                         [((0, 1, 2), M.PARAMETER_RULE)])
        self.assertEqual((found.whole, found.others), (None, ()))
        self.assertEqual(M.admit(lineage, patch[:1]).kind, M.PARAMETER_RULE)     # named nowhere

    def test_a_committed_patch_restricts_nothing(self) -> None:
        """Property test over patches of one and of two candidates: what `admit` lets through
        leaves the sites of every declared parameter, names each new one once, takes no label
        from a list, no effect and no applicability away; every candidate of a restricted kind
        is refused."""
        admitted = refused = 0
        for base in BASES:
            document = C.base_document(base)
            lineage = P.open_lineage(document)
            rng = random.Random(C.seed_for(base, "t15:admit", 0))
            listed = list(K.candidates(lineage))
            kinds: Dict[str, List[K.Candidate]] = {}
            for c in listed:
                kinds.setdefault(names([op for op in c.operations if op.NAME not in (
                    "add_parameter", "remove_parameter")])[0], []).append(c)
            sample = [c for found in kinds.values() for c in rng.sample(found, min(12, len(found)))]
            for c in sample:
                other = rng.choice(sample)
                for patch in (c.operations, self.joined(c, other)):
                    found = M.admit(lineage, patch)
                    if isinstance(found, M.Refusal):
                        refused += 1
                        continue
                    admitted += 1
                    after = found.document()
                    self.assertTrue(set(names(patch)) <= {"split_case", "narrow_case",
                                                          "set_distribution", "add_effect",
                                                          "add_parameter"}, patch)
                    old, new = named(document), named(after)
                    self.assertEqual({p: new[p] for p in old}, dict(old))
                    self.assertEqual({new[p] for p in new if p not in old} - {1}, set())
                    self.assertEqual(preconditions(after), preconditions(document))
                    for node, n in possible(document).items():
                        self.assertGreaterEqual(possible(after)[node], n)
        self.assertGreater(admitted, 100)
        self.assertGreater(refused, 100)

    @staticmethod
    def joined(c: K.Candidate, other: K.Candidate) -> Tuple[P.Operation, ...]:
        """Two candidates as one patch, the second one's new parameter under another name."""
        text = [P.operation_to_json(op) for op in other.operations]
        fresh = {op.name for op in other.operations if isinstance(op, P.AddParameter)}

        def renamed(data: Any) -> Any:
            if isinstance(data, dict):
                return {k: renamed(v) for k, v in data.items()}
            if isinstance(data, list):
                return [renamed(v) for v in data]
            return f"{data}_b" if isinstance(data, str) and data in fresh else data
        return c.operations + tuple(P.operation_from_json(renamed(x)) for x in text)

    def test_the_document_rules_on_their_own(self) -> None:
        before = toy([([], two("p", "up", "down"))])
        after = copy.deepcopy(before)
        after["domain"]["skills"][0]["preconditions"] = [{"name": "lit", "args": ["x"]}]
        self.assertEqual(M.document_refusal(before, after).kind, M.APPLICABILITY)
        self.assertIsNone(M.document_refusal(after, before))
        self.assertTrue(M.applicability_kept(after, before))
        self.assertIsNone(M.document_refusal(before, before))
        for base in BASES:
            document = C.base_document(base)
            self.assertEqual(M.sites(document), named(document))


# ── forced repairs ──────────────────────────────────────────────────────────────────────────
def repair(document: Json, steps: Sequence[Transition], initial: frozenset = FIRM, **more: Any
           ) -> Any:
    start = S.start_model(document)
    return M.forced_repair(start, S.Evidence(start, [Episode(initial, tuple(steps))]),
                           P.open_lineage(document), **more)


class TestForcedRepairs(unittest.TestCase):

    def test_a_relaxation(self) -> None:
        """The selecting case gets the pair of its label and the one that gives the record, in
        declaration order, with a new Beta(1, 1) parameter."""
        document = toy([([atom("soft", "x")], one("up")), ([], one("up"))])
        steps = [press(FIRM, True)] * 4 + [press(FIRM, False)] * 3
        found = repair(document, steps)
        last = P.open_lineage(document).ids(NODE)[1]
        self.assertEqual(found.operations, (
            P.AddParameter("learned_1", K.NEW_PRIOR),
            P.SetDistribution(NODE, last, Bernoulli("learned_1", "up", "down"))))
        self.assertEqual((found.category, found.before, found.after), (M.F1, 3, 0))
        self.assertEqual(found.explains, (M.record_text(press(FIRM, False)),))

    def test_it_takes_the_repair_that_explains_most(self) -> None:
        document = toy([([atom("soft", "x")], one("up")), ([], one("up"))])
        steps = [press(SOFT, False)] * 2 + [press(FIRM, False)] * 3
        found = repair(document, steps)
        first, last = P.open_lineage(document).ids(NODE)
        self.assertEqual(found.operations[1].case, last)
        self.assertEqual((found.before, found.after, len(found.tied)), (5, 2, 1))
        tied = repair(document, steps + [press(SOFT, False)])
        self.assertEqual(len(tied.tied), 2)
        self.assertEqual(M.operations_key(tied.operations), min(tied.tied))
        self.assertEqual(tied.operations[1].case, first)

    def test_a_record_with_two_factors_at_zero_is_one_repair(self) -> None:
        document = toy([([], one("up"))], [([], one("lo"))], prior="p", parameters={
            "p": ("1", "1")})
        found = repair(document, [press(FIRM, True), press(FIRM, False, "hi")])
        self.assertEqual(names(found.operations), ["add_parameter", "set_distribution"] * 2)
        self.assertEqual([op.name for op in found.operations[::2]], ["learned_1", "learned_2"])
        self.assertEqual({op.node for op in found.operations[1::2]},
                         {NODE, "Press/observation/signal"})
        self.assertEqual(found.after, 0)

    def test_no_repair_where_no_label_can_be_added(self) -> None:
        """A case that already has two labels, an unlisted channel and an initial state outside
        the support have no F1 repair."""
        skill = toy([([], two("p", "up", "down"))])
        skill["domain"]["skills"][0]["outcomes"].append({"label": "off", "effects": [
            {"predicate": {"name": "soft", "args": ["x"]}, "positive": True}]})
        after = Transition(FIRM, "Press(i)", SOFT, "{} | signal=lo")
        self.assertIsNone(repair(skill, [after]))
        self.assertIsNone(repair(toy([([], one("up"))]), [press(FIRM, True, "hi")]))
        self.assertIsNone(repair(toy([([], one("up"))]), [], frozenset({LIT})))

    def test_an_effect_only_when_no_relaxation_helps(self) -> None:
        """`up` lost its effect: no label gives the lit post-state, and the effect is added to a
        declared label. With a contradiction a relaxation explains, that goes first."""
        document = toy([([], one("up"))], [([], one("lo"))], prior="p",
                       parameters={"p": ("1", "1")})
        document["domain"]["skills"][0]["outcomes"][0]["effects"] = []
        other = frozenset({("lit", ("j",))})
        steps = [press(FIRM, True)] * 2 + [
            Transition(FIRM, "Press(j)", other, "lit(j) | signal=lo")]
        found = repair(document, steps)
        self.assertEqual(found.operations, (P.AddEffect("Press", "up", True, LIT_X.predicate),))
        self.assertEqual((found.category, found.before, found.after), (M.F2, 3, 0))
        # one item alone does not separate the effect on it from the effect on the argument
        self.assertEqual(len(repair(document, steps[:2]).tied), 2)
        first = repair(document, [press(FIRM, True)] * 3 + [press(FIRM, False, "hi")])
        self.assertEqual((first.category, first.before, first.after), (M.F1, 4, 3))

    def test_a_closed_change_is_passed_over(self) -> None:
        document = toy([([], one("up"))])
        self.assertIsNone(repair(document, [press(FIRM, False)], closed=lambda _: True))

    def test_on_sampled_records(self) -> None:
        """Against a search over all candidates of the forced forms: the repair explains as many
        records as the best of them, and more than none."""
        checked = 0
        for base in BASES:
            document = C.base_document(base)
            start = S.start_model(document)
            lineage = P.open_lineage(document)
            for index in range(2):
                evidence = S.Evidence(start, sampled_records(base, index))
                scorer = S.Scorer(start, evidence, lineage)
                found = M.forced_repair(start, evidence, lineage)
                forced = [c for c in K.candidates(lineage) if names(c.operations)
                          in (["add_parameter", "set_distribution"], ["add_effect"])
                          and M.form_refusal(lineage, c.operations) is None]
                best = {kind: min((scorer.score(c.operations).contradictions for c in forced
                                   if names(c.operations)[-1] == kind), default=10 ** 9)
                        for kind in ("set_distribution", "add_effect")}
                now = scorer.current.contradictions
                if found is None:
                    self.assertGreaterEqual(min(best.values()), now, base)
                    continue
                self.assertEqual(found.before, now)
                self.assertLess(found.after, now)
                kind = names(found.operations)[-1]
                self.assertLessEqual(found.after, best[kind], base)
                if kind == "add_effect":
                    self.assertGreaterEqual(best["set_distribution"], now)
                checked += 1
        self.assertGreater(checked, 5)


# ── groups ──────────────────────────────────────────────────────────────────────────────────
class TestGroups(unittest.TestCase):

    def setUp(self) -> None:
        self.document = toy([([atom("lit", "x")], one("down")), ([], two("p", "up", "down"))],
                            [([], one("lo"))])
        self.lineage = P.open_lineage(self.document)
        self.first, self.last = self.lineage.ids(NODE)
        self.seen, = self.lineage.ids("Press/observation/signal")

    def test_names_link_operations(self) -> None:
        """A local case and a new parameter link; an operation on its own is its own group."""
        patch = (P.AddParameter("r", K.NEW_PRIOR),
                 P.SplitCase(NODE, self.last, SOFT_X, Bernoulli("r", "up", "down")),
                 P.NarrowCase(NODE, "new:1", LiftedLiteral(Predicate("lit", ("j",)))),
                 P.NarrowCase(NODE, self.first, SOFT_X))
        found = M.unions(self.lineage, patch)
        self.assertEqual([g.operations for g in found.groups], [(0, 1, 2), (3,)])
        self.assertEqual(found.whole.groups, (0, 1))
        self.assertEqual([p.groups for p in found.others], [(0,), (1,)])

    def test_a_refusal_of_apply_links_operations(self) -> None:
        """The second effect is refused without the removal of its opposite: nothing in the two
        operations names the other. The removal is a restriction, so the group is dropped and the
        independent one stays."""
        lit = LIT_X.predicate
        patch = (P.RemoveEffect("Press", "up", True, lit), P.AddEffect("Press", "up", False, lit),
                 P.NarrowCase(NODE, self.first, SOFT_X))
        self.assertIsNone(M._applies(self.lineage, patch))
        self.assertIsNotNone(M._applies(self.lineage, patch[1:]))
        found = M.unions(self.lineage, patch)
        self.assertEqual([(g.operations, g.refusal and g.refusal.kind) for g in found.groups],
                         [((0, 1), M.RESTRICTION), ((2,), None)])
        self.assertEqual((found.whole.groups, found.others), ((1,), ()))
        self.assertEqual(found.whole.operations, patch[2:])

    def test_a_proposal_holds_splits_and_narrowings_alone(self) -> None:
        """Each form of F1 and F2, admissible in stage F, is dropped from a proposal, alone and
        beside a group that stays; a group that holds one is dropped whole. The pool of a sweep
        has no such member."""
        lit, good = LIT_X.predicate, P.NarrowCase(NODE, self.first, SOFT_X)
        relax = (P.AddParameter("r", K.NEW_PRIOR), P.SetDistribution(
            NODE, self.first, Bernoulli("r", "up", "down")))
        effect = (P.AddEffect("Press", "down", True, lit),)
        on_new = (P.AddParameter("r", K.NEW_PRIOR),
                  P.SplitCase(NODE, self.last, SOFT_X, Deterministic("up")),
                  P.SetDistribution(NODE, "new:1", Bernoulli("r", "up", "down")))
        for forced in (relax, effect, on_new):
            self.assertIsInstance(M.admit(self.lineage, forced), P.Applied)
            alone = M.unions(self.lineage, forced)
            self.assertEqual([g.refusal and g.refusal.kind for g in alone.groups],
                             [M.FORCED_ONLY])
            self.assertEqual((alone.whole, alone.others), (None, ()))
        both = M.unions(self.lineage, (*effect, good))
        self.assertEqual([g.refusal and g.refusal.kind for g in both.groups],
                         [M.FORCED_ONLY, None])
        assert both.whole is not None
        self.assertEqual((both.whole.operations, both.others), ((good,), ()))
        for base in BASES:
            for c in M.pool(P.open_lineage(C.base_document(base))):
                self.assertIsNone(M.tested_refusal(c.operations))

    def test_a_union_has_the_form_and_the_document_of_the_sweep(self) -> None:
        """A dropped group leaves no trace in the names: the new parameter is the first free
        one, so the document is, byte for byte, the one of the member of the pool."""
        patch = (P.AddParameter("learned_1", K.NEW_PRIOR), P.SplitCase(
                     NODE, self.first, SOFT_X, Bernoulli("learned_1", "up", "down")),
                 P.AddParameter("learned_2", K.NEW_PRIOR), P.SplitCase(
                     NODE, self.last, SOFT_X, Bernoulli("learned_2", "up", "down")))
        members = {c.key: c for c in M.pool(self.lineage)}
        found = M.unions(self.lineage, patch)
        self.assertEqual(len(found.others), 2)
        for part in found.others:
            c = members[M.operations_key(part.operations)]
            self.assertEqual(part.text, P.apply(self.lineage, c.operations).text)
        self.assertEqual(len(found.whole.operations), 4)

    def test_six_groups_have_62_smaller_unions(self) -> None:
        """The count behind the threshold 223,200 of decision 5."""
        lineage = P.open_lineage(C.base_document("wedge"))
        patch: List[P.Operation] = []
        nodes: Dict[str, int] = {}
        for c in M.pool(lineage):
            op = c.operations[-1]
            if isinstance(op, P.SplitCase) and len(c.operations) == 1 and len(patch) < 6 \
                    and nodes.get(op.case, 0) < 1:
                nodes[op.case] = 1
                patch.append(op)
        found = M.unions(lineage, patch)
        self.assertEqual(len(found.groups), 6)
        self.assertEqual(len(found.others), 62)
        self.assertEqual(len({p.sha256 for p in (found.whole, *found.others)}), 63)

    def test_a_patch_that_does_not_apply(self) -> None:
        found = M.unions(self.lineage, [P.NarrowCase(NODE, "no such case", SOFT_X)])
        self.assertEqual(found.groups[0].refusal.kind, M.NOT_APPLIED)
        self.assertIsNone(found.whole)

    def test_the_groups_do_not_depend_on_each_other(self) -> None:
        """Property test: every union of the groups of a random patch applies where the whole
        applies, unless `admit` gives a reason of its own."""
        seen = 0
        for base in BASES:
            lineage = P.open_lineage(C.base_document(base))
            rng = random.Random(C.seed_for(base, "t15:groups", 0))
            listed = list(itertools.islice(K.candidates(lineage), 3000))
            for _ in range(15):
                patch = TestTheTable.joined(*rng.sample(listed, 2))
                if M._applies(lineage, patch) is not None:
                    continue
                groups = M.dependency_groups(lineage, patch)
                self.assertEqual(sorted(i for g in groups for i in g), list(range(len(patch))))
                declared = frozenset(named(lineage.document()))
                for g in groups:
                    rest = [i for i in range(len(patch)) if i not in g]
                    self.assertIsNone(M._applies(lineage, M.select(patch, rest, declared)))
                seen += len(groups) > 1
        self.assertGreater(seen, 20)


class TestModule(unittest.TestCase):

    def test_the_modules_import_only_the_standard_library_shared_and_pomdp(self) -> None:
        for module in ("admissible", "changes"):
            source = (C.ROOT / "pomdp" / f"{module}.py").read_text(encoding="utf-8")
            roots = set()
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Import):
                    roots |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0)
                    roots.add((node.module or "").split(".")[0])
            self.assertLessEqual(roots, set(sys.stdlib_module_names) | {"shared", "pomdp"})
            self.assertFalse(roots & {"time", "datetime", "random", "os"}, module)
            for word in ("door", "agent", "wedge", "handle"):
                self.assertNotIn(word, source.lower(), module)


if __name__ == "__main__":
    unittest.main()
