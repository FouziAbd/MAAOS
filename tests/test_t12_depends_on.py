"""T12 subtask S0: the optional `depends_on` of a declared skill (ADR T12, decision 6).

The field has three values (not declared, declared none, declared patterns), is refused on a
registry skill whatever its value, gets the form checks of a negative precondition pattern, and
is written only when present, so every existing canonical form and digest is unchanged (gate
G-C item 16). Offline, standard library and repository only.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import unittest
from typing import Any, Dict, List

from domain.box_push_v1 import DOMAIN_IR as BOX_PUSH
from pomdp.generation import Stamp, accept, check_document, interface_of
from shared.skill_ir import WILDCARD, ActionSignature, DomainIR, LiftedLiteral, Predicate, SkillIR
from shared.versioning import ModelVersion
from tests.t11_runs import true_document
from tests.t11_structure import true_model

#: Digests taken from the tree before the field was added (BoxPush's is also pinned, by its
#: first 16 hex digits, in `tests/test_contract_invariants.py`).
DIGEST_BOX_PUSH = "b41503536b3bcbe1be236be839bc6374bf00d97bfa1782aa86f0baa7250aff3e"
DIGEST_JAM = "d84deacd5964f07580de365ffc768644e450068ad6ca103f75a8a29ed77eb3fa"
DIGEST_WEDGE = "1722a483b2c0a122124f530d47747eeaf1a21b671076a44f5ca520d2cc7ed4b2"

#: Two patterns over the wedge model's first skill, `Goto(agent, place)`: the static `handle`
#: and the wildcard `at`.
TWO_PATTERNS: List[Dict[str, Any]] = [
    {"name": "handle", "args": ["place"]},
    {"name": "at", "args": [WILDCARD, "place"]},
]

STAMP = Stamp(ModelVersion(0, "t12-depends-on"), "a written document with depends_on")


def _wedge() -> DomainIR:
    return true_model("wedge")[0]


def _keys_anywhere(data: Any) -> List[str]:
    found: List[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            found.append(k)
            found.extend(_keys_anywhere(v))
    elif isinstance(data, list):
        for v in data:
            found.extend(_keys_anywhere(v))
    return found


def _with_first_skill(depends_on: Any, *, present: bool = True) -> Dict[str, Any]:
    """The wedge true model's canonical form, its first skill's `depends_on` set (or absent)."""
    data = copy.deepcopy(_wedge().canonical())
    skill = data["skills"][0]
    skill.pop("depends_on", None)
    if present:
        skill["depends_on"] = copy.deepcopy(depends_on)
    return data


def _declared(**changes: Any) -> SkillIR:
    """The wedge model's first skill with `changes`, then checked inside its domain."""
    wedge = _wedge()
    skill = dataclasses.replace(wedge.skills[0], **changes)
    dataclasses.replace(wedge, skills=(skill,) + wedge.skills[1:])
    return skill


class TestDefaultIsNotDeclared(unittest.TestCase):

    def test_existing_skills_have_depends_on_none(self) -> None:
        for domain in (BOX_PUSH, true_model("jam")[0], _wedge()):
            for skill in domain.skills:
                self.assertIsNone(skill.depends_on, f"{domain.name} {skill.name}")

    def test_existing_canonical_forms_carry_no_depends_on_key(self) -> None:
        for domain in (BOX_PUSH, true_model("jam")[0], _wedge()):
            self.assertNotIn("depends_on", _keys_anywhere(domain.canonical()), domain.name)

    def test_existing_digests_are_byte_identical(self) -> None:
        _REPORT["domain digests"] = {"box_push": BOX_PUSH.digest(),
                                     "jam": true_model("jam")[0].digest(),
                                     "wedge": _wedge().digest()}
        self.assertEqual(BOX_PUSH.digest(), DIGEST_BOX_PUSH)
        self.assertEqual(true_model("jam")[0].digest(), DIGEST_JAM)
        self.assertEqual(_wedge().digest(), DIGEST_WEDGE)


class TestThreeValues(unittest.TestCase):

    def test_three_values_round_trip(self) -> None:
        cases = (
            (_with_first_skill(None, present=False), None),
            (_with_first_skill([]), ()),
            (_with_first_skill(TWO_PATTERNS),
             (Predicate("handle", ("place",)), Predicate("at", (WILDCARD, "place")))),
        )
        digests = []
        for data, expected in cases:
            domain = DomainIR.from_canonical(data)
            self.assertEqual(domain.skills[0].depends_on, expected)
            self.assertEqual(domain.skills[0].canonical(), data["skills"][0])
            self.assertEqual(domain.canonical(), data)
            digests.append(domain.digest())
        self.assertEqual(digests[0], DIGEST_WEDGE)
        self.assertEqual(len(set(digests)), 3)

    def test_declared_none_differs_from_not_declared(self) -> None:
        absent = DomainIR.from_canonical(_with_first_skill(None, present=False))
        empty = DomainIR.from_canonical(_with_first_skill([]))
        self.assertNotIn("depends_on", absent.skills[0].canonical())
        self.assertEqual(empty.skills[0].canonical()["depends_on"], [])
        self.assertNotEqual(absent.canonical(), empty.canonical())
        self.assertNotEqual(absent.digest(), empty.digest())

    def test_written_order_is_kept(self) -> None:
        # By name: handle, at, open is neither sorted (at, handle, open) nor reverse-sorted
        # (open, handle, at); the same holds for the canonical JSON of each pattern.
        patterns = [{"name": "handle", "args": ["place"]},
                    {"name": "at", "args": [WILDCARD, "place"]},
                    {"name": "open", "args": ["door"]}]
        for key in (lambda p: p["name"], lambda p: json.dumps(p, sort_keys=True)):
            self.assertNotEqual(patterns, sorted(patterns, key=key))
            self.assertNotEqual(patterns, sorted(patterns, key=key, reverse=True))
        domain = DomainIR.from_canonical(_with_first_skill(patterns))
        self.assertEqual(domain.skills[0].canonical()["depends_on"], patterns)

    def test_replace_with_none_returns_to_the_wedge_digest(self) -> None:
        wedge = _wedge()
        declared = dataclasses.replace(wedge.skills[0], depends_on=(Predicate("handle", ("place",)),))
        back = dataclasses.replace(declared, depends_on=None)
        self.assertIsNone(back.depends_on)
        domain = dataclasses.replace(wedge, skills=(back,) + wedge.skills[1:])
        self.assertEqual(domain.digest(), DIGEST_WEDGE)

    def test_non_list_values_are_refused_by_the_parser(self) -> None:
        # `null` is not "not declared": only an absent key is.
        for value in (None, {}, "at", 0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "depends_on: expected a list"):
                    DomainIR.from_canonical(_with_first_skill(value))

    def test_non_object_entries_are_refused_by_the_parser(self) -> None:
        for value in ([None], ["handle(place)"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "depends_on: expected an object"):
                    DomainIR.from_canonical(_with_first_skill(value))

    def test_a_list_is_normalised_to_a_tuple(self) -> None:
        skill = _declared(depends_on=[Predicate("handle", ("place",))])
        self.assertEqual(skill.depends_on, (Predicate("handle", ("place",)),))
        self.assertIsInstance(skill.depends_on, tuple)


class TestRegistryRefusal(unittest.TestCase):

    def test_registry_skill_with_empty_depends_on_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "registry skill.*depends_on"):
            dataclasses.replace(BOX_PUSH.skills[0], depends_on=())

    def test_registry_skill_with_patterns_is_refused(self) -> None:
        skill = BOX_PUSH.skills[0]
        pattern = skill.preconditions[0]
        with self.assertRaisesRegex(ValueError, "registry skill.*depends_on"):
            dataclasses.replace(skill, depends_on=(pattern,))

    def test_registry_canonical_form_with_the_key_is_refused(self) -> None:
        data = BOX_PUSH.canonical()
        loaded = DomainIR.from_canonical(data, provenance=BOX_PUSH.provenance)
        self.assertEqual(loaded.digest(), DIGEST_BOX_PUSH)
        for value in ([], [BOX_PUSH.skills[0].preconditions[0].canonical()]):
            bad = copy.deepcopy(data)
            bad["skills"][0]["depends_on"] = value
            with self.assertRaisesRegex(ValueError, "depends_on"):
                DomainIR.from_canonical(bad, provenance=BOX_PUSH.provenance)

    def test_registry_canonical_form_is_refused_by_the_key_check(self) -> None:
        # The parser's own refusal, before any constructor runs: the key is not allowed in a
        # registry skill, whatever its value.
        for value in ([], [BOX_PUSH.skills[0].preconditions[0].canonical()]):
            bad = copy.deepcopy(BOX_PUSH.canonical())
            bad["skills"][0]["depends_on"] = value
            with self.assertRaisesRegex(ValueError,
                                        re.escape("unknown keys ['depends_on']")):
                DomainIR.from_canonical(bad, provenance=BOX_PUSH.provenance)


class TestFormRefusals(unittest.TestCase):

    def test_entry_that_is_not_a_predicate_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "depends_on pattern must be a Predicate"):
            _declared(depends_on=("handle(place)",))

    def test_duplicate_pattern_is_refused(self) -> None:
        pattern = Predicate("handle", ("place",))
        with self.assertRaisesRegex(ValueError, "depends_on pattern is listed twice"):
            _declared(depends_on=(pattern, Predicate("handle", ("place",))))

    def test_duplicate_pattern_is_refused_by_the_parser(self) -> None:
        with self.assertRaisesRegex(ValueError, "listed twice"):
            DomainIR.from_canonical(_with_first_skill(TWO_PATTERNS + TWO_PATTERNS[:1]))

    def test_undeclared_predicate_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "depends_on: undeclared predicate nowhere"):
            _declared(depends_on=(Predicate("nowhere", ("place",)),))

    def test_wrong_arity_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "depends_on: at used with arity 1"):
            _declared(depends_on=(Predicate("at", ("agent",)),))

    def test_argument_neither_parameter_constant_nor_wildcard_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "depends_on: handle argument 'there' is neither"):
            _declared(depends_on=(Predicate("handle", ("there",)),))

    def test_argument_of_the_wrong_type_is_refused(self) -> None:
        # `agent` is a parameter of type agent; `handle` takes a place.
        with self.assertRaisesRegex(ValueError, "depends_on: handle argument 'agent' has type"):
            _declared(depends_on=(Predicate("handle", ("agent",)),))

    def test_constant_of_the_wrong_type_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "depends_on: open argument 'goal' has type"):
            _declared(depends_on=(Predicate("open", ("goal",)),))

    def test_another_skills_parameter_is_refused(self) -> None:
        # `partner` is a parameter of `CooperateOpen`, not of `Goto`, and not a constant.
        self.assertIn("partner", _wedge().skill("CooperateOpen").parameters)
        self.assertNotIn("partner", _wedge().skills[0].parameters)
        with self.assertRaisesRegex(ValueError,
                                    "depends_on: at argument 'partner' is neither"):
            _declared(depends_on=(Predicate("at", ("partner", "place")),))

    def test_lifted_literal_entry_is_refused(self) -> None:
        entry = LiftedLiteral(Predicate("handle", ("place",)), True)
        with self.assertRaisesRegex(ValueError, "depends_on pattern must be a Predicate"):
            _declared(depends_on=(entry,))


class TestAllowedPatterns(unittest.TestCase):

    def test_wildcard_is_allowed_in_any_position(self) -> None:
        skill = _declared(depends_on=(Predicate("at", (WILDCARD, "place")),
                                      Predicate("at", ("agent", WILDCARD)),
                                      Predicate("at", (WILDCARD, WILDCARD))))
        self.assertEqual(len(skill.depends_on or ()), 3)

    def test_hidden_predicate_is_allowed(self) -> None:
        jammed = next(p for p in _wedge().predicates if str(p.name) == "jammed")
        self.assertFalse(jammed.observable)
        skill = _declared(depends_on=(Predicate("jammed", ("door",)),))
        self.assertEqual(skill.depends_on, (Predicate("jammed", ("door",)),))

    def test_static_predicate_is_allowed(self) -> None:
        wedge = _wedge()
        handle = next(p for p in wedge.predicates if str(p.name) == "handle")
        self.assertFalse(handle.fluent)
        skill = _declared(depends_on=(Predicate("handle", ("place",)),))
        self.assertEqual(skill.depends_on, (Predicate("handle", ("place",)),))

    def test_declared_constant_argument_is_allowed(self) -> None:
        skill = _declared(depends_on=(Predicate("open", ("door",)),))
        self.assertEqual(skill.depends_on, (Predicate("open", ("door",)),))

    def test_parameter_named_as_a_constant_is_accepted(self) -> None:
        # In the wedge model `CooperateOpen` has a parameter `door` of type door and the domain
        # a constant `door` of type door: the pattern is accepted, but both readings agree.
        wedge = _wedge()
        coop = wedge.skill("CooperateOpen")
        self.assertEqual(coop.type_of("door"), "door")
        self.assertIn(("door", "door"), [(c.name, c.type) for c in wedge.constants])
        skill = dataclasses.replace(coop, depends_on=(Predicate("open", ("door",)),))
        skills = tuple(skill if s.name == "CooperateOpen" else s for s in wedge.skills)
        dataclasses.replace(wedge, skills=skills)

    def test_parameter_shadows_a_constant_of_another_type(self) -> None:
        # A built skill whose parameter `door` has type place: the parameter's type is used,
        # so `handle(door)` is accepted and `open(door)` is refused.
        wedge = _wedge()

        def probe(pattern: Predicate) -> DomainIR:
            skill = SkillIR(signature=ActionSignature("Probe"), parameters=("door",),
                            parameter_types=("place",), preconditions=(), effects=(),
                            provenance=wedge.provenance, depends_on=(pattern,))
            return dataclasses.replace(wedge, skills=wedge.skills + (skill,))

        self.assertEqual(probe(Predicate("handle", ("door",))).skill("Probe").depends_on,
                         (Predicate("handle", ("door",)),))
        with self.assertRaisesRegex(ValueError, "depends_on: open argument 'door' has type place"):
            probe(Predicate("open", ("door",)))

    def test_replace_reruns_the_checks(self) -> None:
        wedge = _wedge()
        skill = dataclasses.replace(wedge.skills[0], depends_on=(Predicate("handle", ("place",)),))
        self.assertEqual(skill.depends_on, (Predicate("handle", ("place",)),))
        domain = dataclasses.replace(wedge, skills=(skill,) + wedge.skills[1:])
        self.assertNotEqual(domain.digest(), DIGEST_WEDGE)
        with self.assertRaisesRegex(ValueError, "listed twice"):
            dataclasses.replace(skill, depends_on=skill.depends_on * 2)
        bad = dataclasses.replace(skill, depends_on=(Predicate("handle", ("there",)),))
        with self.assertRaisesRegex(ValueError, "depends_on"):
            dataclasses.replace(wedge, skills=(bad,) + wedge.skills[1:])


class TestGenerationPathWithTheKey(unittest.TestCase):
    """The T9 generation path and the new key. The interface check test is an invariance test:
    `check_document` is unchanged and still refuses the key. The `accept` test pins new
    behaviour: the load path now accepts the key and keeps it."""

    def test_interface_check_refuses_the_key_and_rules_only_accept_it(self) -> None:
        document = true_document("wedge")
        interface = interface_of(*true_model("wedge"))
        self.assertEqual(check_document(document, interface), [])
        with_key = copy.deepcopy(document)
        with_key["domain"]["skills"][0]["depends_on"] = []
        problems = check_document(with_key, interface)
        self.assertTrue(problems)
        self.assertTrue(any("depends_on" in p for p in problems), problems)
        self.assertEqual(check_document(with_key), [])

    def test_accept_loads_a_written_document_with_depends_on(self) -> None:
        document = true_document("wedge")
        document["domain"]["skills"][0]["depends_on"] = copy.deepcopy(TWO_PATTERNS)
        domain, _problem = accept(document, STAMP)
        self.assertEqual(domain.skills[0].depends_on,
                         (Predicate("handle", ("place",)), Predicate("at", (WILDCARD, "place"))))
        for skill in domain.skills[1:]:
            self.assertIsNone(skill.depends_on)
        # The key survives the canonical form, in the written order.
        self.assertEqual(json.loads(json.dumps(domain.canonical()))["skills"][0]["depends_on"],
                         TWO_PATTERNS)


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
