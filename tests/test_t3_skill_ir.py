"""Thesis phase T3: the declared-domain skill IR in `shared/skill_ir.py`.

Authority: `docs/decisions/T1_PROBABILISTIC_SKILL_IR.md` (ADR T1, Accepted), section
"Acceptance evidence (T3)". The standing gate is that every registry (V1) domain is unchanged:
BoxPush's canonical form carries none of the new keys and its golden digest is the V1 one
(`tests/test_contract_invariants.py` pins the digest itself).

The rejection table mutates the canonical JSON of the CoopGrid-Jam-PO true model one rule at a
time, so every case starts from a document that is otherwise valid.
"""
from __future__ import annotations

import copy
import json
import pathlib
import unittest
from fractions import Fraction

from domain.box_push_v1 import DOMAIN_IR
from shared.skill_ir import (
    TYPE_UNIVERSE,
    ActionSignature,
    Bernoulli,
    BetaPrior,
    ChannelObservations,
    Deterministic,
    DomainIR,
    Effect,
    HiddenPrior,
    LiftedLiteral,
    ObjectDecl,
    ObservationCase,
    ObservationChannelDecl,
    Outcome,
    OutcomeCase,
    ParameterDecl,
    ParameterEquals,
    Predicate,
    PredicateDecl,
    ProblemIR,
    RewardModel,
    SkillIR,
)
from shared.skills import SkillName
from shared.versioning import Provenance
from tests.fixture_ir_coopgrid_jam_po import CLEAR_JAM, DOMAIN, PROBLEM, PROVENANCE

_REPO = pathlib.Path(__file__).resolve().parents[1]
_TRUE_MODEL = _REPO / "docs/thesis/spikes/g0_structure/coopgrid_jam_po_true.json"
_CORPUS = _REPO / "docs/thesis/spikes/g0_dspy/corpus.json"

_T1_DOMAIN_KEYS = {"constants", "parameters", "observation_channels", "provenance"}
_T1_SKILL_KEYS = {"negative_preconditions", "outcomes", "outcome_cases", "observation_cases"}


def _doc():
    """A fresh, mutable copy of the true model's canonical document."""
    return {"domain": copy.deepcopy(DOMAIN.canonical()),
            "problem": copy.deepcopy(PROBLEM.canonical())}


def _load(doc):
    domain = DomainIR.from_canonical(doc["domain"])
    problem = ProblemIR.from_canonical(doc["problem"])
    problem.validate(domain)
    return domain, problem


def _skill(doc, name):
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _replace_skill(skill: SkillIR, **changes) -> SkillIR:
    fields = {f: getattr(skill, f) for f in SkillIR.__dataclass_fields__}
    fields.update(changes)
    return SkillIR(**fields)


def _replace_domain(domain: DomainIR, **changes) -> DomainIR:
    fields = {f: getattr(domain, f) for f in DomainIR.__dataclass_fields__}
    fields.update(changes)
    return DomainIR(**fields)


class TestRegistryDomainIsUnchanged(unittest.TestCase):
    def test_boxpush_canonical_form_has_none_of_the_new_keys(self):
        canonical = DOMAIN_IR.canonical()
        self.assertEqual(set(canonical) & _T1_DOMAIN_KEYS, set())
        for predicate in canonical["predicates"]:
            self.assertNotIn("observable", predicate)
        for skill in canonical["skills"]:
            with self.subTest(skill=skill["name"]):
                self.assertEqual(set(skill) & _T1_SKILL_KEYS, set())

    def test_boxpush_is_a_registry_domain_with_the_v1_digest(self):
        self.assertTrue(DOMAIN_IR.is_registry_domain)
        self.assertTrue(DOMAIN_IR.digest().startswith("b41503536b3bcbe1"))

    def test_boxpush_round_trips_through_its_canonical_form(self):
        rebuilt = DomainIR.from_canonical(DOMAIN_IR.canonical(), provenance=DOMAIN_IR.provenance)
        self.assertEqual(rebuilt.digest(), DOMAIN_IR.digest())
        for original, again in zip(DOMAIN_IR.skills, rebuilt.skills):
            self.assertIs(again.signature, original.signature)    # the registry object itself

    def test_a_registry_from_canonical_needs_the_callers_provenance(self):
        with self.assertRaises(ValueError):
            DomainIR.from_canonical(DOMAIN_IR.canonical())

    def test_a_registry_canonical_cost_must_match_the_registry(self):
        canonical = copy.deepcopy(DOMAIN_IR.canonical())
        canonical["skills"][0]["cost"] = 7
        with self.assertRaises(ValueError):
            DomainIR.from_canonical(canonical, provenance=DOMAIN_IR.provenance)

    def test_a_registry_domain_may_not_use_any_declared_feature(self):
        cases = {
            "constants": dict(constants=(ObjectDecl("x", "box"),)),
            "parameters": dict(parameters=(ParameterDecl("q", BetaPrior(1, 1)),)),
            "channels": dict(observation_channels=(ObservationChannelDecl("c", ("a", "b")),)),
            "hidden predicate": dict(predicates=DOMAIN_IR.predicates + (
                PredicateDecl("secret", ("box",), observable=False),)),
            "own types": dict(types=TYPE_UNIVERSE + ("door",)),
        }
        for label, change in cases.items():
            with self.subTest(feature=label), self.assertRaises(ValueError):
                _replace_domain(DOMAIN_IR, **change)

    def test_a_registry_skill_may_not_use_any_declared_field(self):
        push = DOMAIN_IR.skill(SkillName.PUSH)
        cases = {
            "negative_preconditions": (Predicate("delivered", ("box",)),),
            "outcomes": (Outcome("success"),),
            "outcome_cases": (OutcomeCase((), Deterministic("success")),),
            "observation_cases": (ChannelObservations(
                "c", (ObservationCase((), Deterministic("a")),)),),
        }
        for name, value in cases.items():
            with self.subTest(field=name), self.assertRaises(ValueError):
                _replace_skill(push, **{name: value})

    def test_a_domain_mixing_the_two_kinds_raises(self):
        with self.assertRaises(ValueError):
            _replace_domain(DOMAIN_IR, skills=DOMAIN_IR.skills + (CLEAR_JAM,))


class TestTheCoopGridTrueModel(unittest.TestCase):
    def test_it_builds_as_a_declared_domain_and_its_problem_validates(self):
        self.assertFalse(DOMAIN.is_registry_domain)
        PROBLEM.validate(DOMAIN)

    def test_the_typed_fixture_is_the_committed_g0_document(self):
        doc = json.loads(_TRUE_MODEL.read_text(encoding="utf-8"))
        domain, problem = _load(doc)
        self.assertEqual(domain.digest(), DOMAIN.digest())
        self.assertEqual(problem, PROBLEM)

    def test_domain_and_problem_round_trip(self):
        self.assertEqual(DomainIR.from_canonical(DOMAIN.canonical()).digest(), DOMAIN.digest())
        self.assertEqual(DomainIR.from_canonical(DOMAIN.canonical()), DOMAIN)
        self.assertEqual(ProblemIR.from_canonical(PROBLEM.canonical()), PROBLEM)

    def test_a_declared_domain_carries_its_own_provenance(self):
        self.assertEqual(DOMAIN.canonical()["provenance"],
                         {"source": PROVENANCE.source, "model_version": "coopgrid-jam-po.r1"})
        self.assertEqual(DomainIR.from_canonical(DOMAIN.canonical()).provenance, PROVENANCE)
        with self.assertRaises(ValueError):
            DomainIR.from_canonical(DOMAIN.canonical(), provenance=PROVENANCE)

    def test_the_canonical_form_is_independent_of_the_channel_key_order(self):
        doc = _doc()
        clear = _skill(doc, "ClearJam")
        clear["observation_cases"] = dict(reversed(list(clear["observation_cases"].items())))
        self.assertEqual(DomainIR.from_canonical(doc["domain"]).digest(), DOMAIN.digest())

    def test_a_skill_may_omit_its_bookkeeping_keys(self):
        doc = _doc()
        for skill in doc["domain"]["skills"]:
            for key in ("cost", "effects", "dependencies", "observations",
                        "predicted_world_effects", "provenance"):
                skill.pop(key)
        self.assertEqual(DomainIR.from_canonical(doc["domain"]).digest(), DOMAIN.digest())

    def test_every_training_corpus_model_loads_validates_and_round_trips(self):
        """The 40 T2b corpus models were written to the T1 rules and passed the spike checker."""
        corpus = json.loads(_CORPUS.read_text(encoding="utf-8"))
        self.assertEqual(len(corpus), 40)
        for item in corpus:
            with self.subTest(item=item["id"]):
                domain, problem = _load(item["model"])
                self.assertEqual(DomainIR.from_canonical(domain.canonical()).digest(),
                                 domain.digest())
                self.assertEqual(ProblemIR.from_canonical(problem.canonical()), problem)


def _set(path_fn, value):
    def mutate(doc):
        container, key = path_fn(doc)
        container[key] = value
    return mutate


def _append(path_fn, value):
    def mutate(doc):
        container, key = path_fn(doc)
        container.setdefault(key, []).append(value)
    return mutate


def _remove(path_fn):
    def mutate(doc):
        container, key = path_fn(doc)
        del container[key]
    return mutate


def _sk(name, key):
    return lambda doc: (_skill(doc, name), key)


def _dom(key):
    return lambda doc: (doc["domain"], key)


def _prob(key):
    return lambda doc: (doc["problem"], key)


def _param(index, key):
    return lambda doc: (doc["domain"]["parameters"][index], key)


def _lit(name, *args, positive=True):
    return {"literal": {"name": name, "args": list(args)}, "positive": positive}


_JAMMED = {"name": "jammed", "args": ["door"]}
_CASE_FREE = {"when": [], "distribution": {"deterministic": "unchanged"}}


def _first_case(skill, key="outcome_cases"):
    return lambda doc: (_skill(doc, skill)[key][0], "distribution")


def _rattle_case(index):
    return lambda doc: (_skill(doc, "ClearJam")["observation_cases"]["rattle"][index],
                        "distribution")


#: (rule, mutation) — each document breaks exactly one T1 rule and must raise ValueError.
_REJECTED = [
    ("hidden predicate in a precondition",
     _append(_sk("CooperateOpen", "preconditions"), _JAMMED)),
    ("hidden predicate in a negative precondition",
     _append(_sk("CooperateOpen", "negative_preconditions"), _JAMMED)),
    ("wildcard in a positive precondition",
     _set(_sk("Goto", "preconditions"), [{"name": "handle", "args": ["*"]}])),
    ("wildcard in a positive effect",
     _set(_sk("Enter", "outcomes"), [{"label": "arrived", "effects": [
         {"predicate": {"name": "at", "args": ["agent", "*"]}, "positive": True}]}])),
    ("wildcard in a case condition",
     _set(_sk("CooperateOpen", "outcome_cases"), [
         {"when": [_lit("at", "*", "handle_left")], "distribution": {"deterministic": "stuck"}},
         {"when": [], "distribution": {"deterministic": "opened"}}])),
    ("equals outside a case (in a precondition)",
     _append(_sk("Goto", "preconditions"), {"equals": ["agent", "A"]})),
    ("last outcome case is conditional",
     _set(_sk("ClearJam", "outcome_cases"), [
         {"when": [_lit("jammed", "door")], "distribution": {"deterministic": "freed"}}])),
    ("last observation case is conditional",
     lambda doc: _skill(doc, "ClearJam")["observation_cases"]["rattle"].pop()),
    ("empty observation decision list",
     _set(_sk("Enter", "observation_cases"), {"status": []})),
    ("two outcomes with no outcome cases", _remove(_sk("CooperateOpen", "outcome_cases"))),
    ("a single outcome with cases", _set(_sk("Enter", "outcome_cases"), [
        {"when": [], "distribution": {"deterministic": "arrived"}}])),
    ("outcome cases without outcomes", lambda doc: (
        _skill(doc, "Enter").update(
            effects=_skill(doc, "Enter")["outcomes"][0]["effects"],
            outcome_cases=[{"when": [], "distribution": {"deterministic": "arrived"}}]),
        _skill(doc, "Enter").pop("outcomes"))),
    ("unknown outcome label", _set(_first_case("CooperateOpen"), {"deterministic": "exploded"})),
    ("unknown channel symbol", _set(_rattle_case(1), {"deterministic": "loud"})),
    ("undeclared channel",
     _set(_sk("Enter", "observation_cases"), {"smell": [{"when": [], "distribution": {
         "deterministic": "ok"}}]})),
    ("undeclared parameter", _set(_first_case("ClearJam"), {"bernoulli": {
        "p": {"parameter": "luck"}, "then": "freed", "else": "unchanged"}})),
    ("parameter value 0", _set(_param(0, "value"), "0")),
    ("parameter value 1", _set(_param(0, "value"), "1")),
    ("parameter value above 1", _set(_param(0, "value"), "3/2")),
    ("parameter value below 0", _set(_param(0, "value"), "-1/2")),
    ("non-positive beta prior", _set(_param(0, "prior"), {"beta": ["0", "1"]})),
    ("bernoulli constant 0", _set(_first_case("ClearJam"), {"bernoulli": {
        "p": {"value": "0"}, "then": "freed", "else": "unchanged"}})),
    ("bernoulli constant 1", _set(_first_case("ClearJam"), {"bernoulli": {
        "p": {"value": "1"}, "then": "freed", "else": "unchanged"}})),
    ("bernoulli constant above 1", _set(_first_case("ClearJam"), {"bernoulli": {
        "p": {"value": "5/4"}, "then": "freed", "else": "unchanged"}})),
    ("bernoulli with equal labels", _set(_first_case("ClearJam"), {"bernoulli": {
        "p": {"parameter": "shake_success"}, "then": "freed", "else": "freed"}})),
    ("duplicate outcome label", _append(_sk("ClearJam", "outcomes"),
                                        {"label": "freed", "effects": []})),
    ("nominal label is not an outcome", _set(_sk("ClearJam", "outcome_label"), "success")),
    ("outcomes together with plain effects", _set(_sk("ClearJam", "effects"), [
        {"predicate": _JAMMED, "positive": False}])),
    ("effect on a static predicate", _set(_sk("ClearJam", "outcomes"), [
        {"label": "freed", "effects": [{"predicate": {"name": "handle", "args": ["place"]},
                                        "positive": False}]},
        {"label": "unchanged", "effects": []}])),
    ("undeclared constant in a literal",
     _set(_sk("CooperateOpen", "preconditions"), [{"name": "at", "args": ["agent", "nowhere"]},
                                                  {"name": "at",
                                                   "args": ["partner", "handle_right"]}])),
    ("undeclared constant in an equals", _set(lambda doc: (
        _skill(doc, "Goto")["outcome_cases"][0]["when"], 0), {"equals": ["agent", "C"]})),
    ("equals across types", _set(lambda doc: (
        _skill(doc, "Goto")["outcome_cases"][0]["when"], 0), {"equals": ["agent", "door"]})),
    ("equals on a non-parameter", _set(lambda doc: (
        _skill(doc, "Goto")["outcome_cases"][0]["when"], 0), {"equals": ["robot", "A"]})),
    ("argument of the wrong type",
     _set(_sk("Enter", "preconditions"), [{"name": "open", "args": ["agent"]}])),
    ("undeclared predicate",
     _set(_sk("Enter", "preconditions"), [{"name": "ajar", "args": ["door"]}])),
    ("undeclared constant type",
     _append(_dom("constants"), {"name": "R2", "type": "robot"})),
    ("undeclared parameter type", _set(_sk("Enter", "parameter_types"), ["robot", "door"])),
    ("undeclared predicate type", _append(_dom("predicates"),
                                          {"name": "near", "param_types": ["robot"]})),
    ("duplicate constant", _append(_dom("constants"), {"name": "A", "type": "agent"})),
    ("duplicate parameter", _append(_dom("parameters"), {"name": "jam_prior",
                                                         "prior": {"beta": ["1", "1"]}})),
    ("duplicate channel", _append(_dom("observation_channels"),
                                  {"name": "status", "symbols": ["x", "y"]})),
    ("channel with one symbol", _append(_dom("observation_channels"),
                                        {"name": "beep", "symbols": ["none"]})),
    ("hidden literal in init", _append(_prob("init"), _JAMMED)),
    ("hidden prior on an observable predicate", _set(_prob("hidden_prior"), [
        {"literal": {"name": "open", "args": ["door"]}, "p": {"parameter": "jam_prior"}}])),
    ("hidden prior listed twice", _append(_prob("hidden_prior"), {
        "literal": _JAMMED, "p": {"value": "1/3"}})),
    ("hidden prior with an undeclared parameter", _set(_prob("hidden_prior"), [
        {"literal": _JAMMED, "p": {"parameter": "luck"}}])),
    ("unknown object in init", _append(_prob("init"), {"name": "handle", "args": ["porch"]})),
    ("object of an undeclared type", _append(_prob("objects"), {"name": "R2", "type": "robot"})),
    ("object redeclaring a constant", _append(_prob("objects"), {"name": "A", "type": "agent"})),
    ("reward for an unknown skill", _set(lambda doc: (doc["problem"]["rewards"], "skills"),
                                         {"Teleport": "-1"})),
    ("discount 1", _set(_prob("discount"), "1")),
    ("discount 0", _set(_prob("discount"), "0")),
    ("empty goal", _set(_prob("goal"), [])),
    ("problem for another domain", _set(_prob("domain"), "box-push-po-lite")),
    ("unknown skill key", _set(_sk("Enter", "negative_precondition"), [])),
    ("unknown domain key", _set(_dom("hidden"), [])),
    ("rational written as a number", _set(_prob("discount"), 0.95)),
    ("rational written as an int", _set(_param(0, "value"), 1)),
    ("bad model version", _set(_dom("model_version"), "1.0")),
    ("provenance without a version", _set(_dom("provenance"), {"source": "description"})),
]


class TestTheT1RulesAreEnforced(unittest.TestCase):
    def test_the_unmutated_document_is_valid(self):
        _load(_doc())

    def test_every_rule_violation_raises_value_error(self):
        for rule, mutate in _REJECTED:
            doc = _doc()
            mutate(doc)
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                _load(doc)

    def test_the_table_has_no_duplicate_rules(self):
        rules = [rule for rule, _ in _REJECTED]
        self.assertEqual(len(rules), len(set(rules)))


class TestRulesOnlyTheTypedConstructorsCanBreak(unittest.TestCase):
    """The canonical reader cannot express these (a JSON object has unique keys, the reader
    sorts channels, a `Predicate` field cannot hold an atom), so they are built directly."""

    def test_a_channel_listed_twice_in_one_skill_raises(self):
        status = CLEAR_JAM.observation_cases[0]
        with self.assertRaises(ValueError):
            _replace_skill(CLEAR_JAM, observation_cases=(status, status))

    def test_channels_out_of_declaration_order_raise(self):
        status, rattle = CLEAR_JAM.observation_cases
        reordered = _replace_skill(CLEAR_JAM, observation_cases=(rattle, status))
        skills = tuple(reordered if s is CLEAR_JAM else s for s in DOMAIN.skills)
        with self.assertRaises(ValueError):
            _replace_domain(DOMAIN, skills=skills)

    def test_an_equals_atom_in_a_precondition_raises(self):
        with self.assertRaises(ValueError):
            _replace_skill(CLEAR_JAM, preconditions=(ParameterEquals("agent", "A"),))

    def test_a_float_probability_is_refused(self):
        with self.assertRaises(TypeError):
            Bernoulli(0.5, "a", "b")
        with self.assertRaises(TypeError):
            ParameterDecl("q", BetaPrior(1, 1), 0.5)

    def test_names_must_be_identifiers(self):
        for bad in ("", "*", "two words", "a.b"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                ActionSignature(bad)

    def test_a_negative_cost_is_refused(self):
        with self.assertRaises(ValueError):
            ActionSignature("Act", cost=-1)


class TestBindingAndLookup(unittest.TestCase):
    def test_bind_values_binds_positionally(self):
        self.assertEqual(CLEAR_JAM.bind_values(("A", "handle_left", "door")),
                         {"agent": "A", "place": "handle_left", "door": "door"})
        with self.assertRaises(ValueError):
            CLEAR_JAM.bind_values(("A",))

    def test_bind_and_unbind_raise_type_error_on_a_declared_skill(self):
        from domain.box_push_v1 import AGENT_0, BOX_LIGHT, DELIVERY_ZONE
        from shared.skills import GroundedSkillCall
        call = GroundedSkillCall(SkillName.PUSH, (AGENT_0,), BOX_LIGHT, DELIVERY_ZONE)
        with self.assertRaises(TypeError):
            CLEAR_JAM.bind(call)
        with self.assertRaises(TypeError):
            CLEAR_JAM.unbind({"agent": "A", "place": "handle_left", "door": "door"})

    def test_a_declared_domain_never_consults_the_registry(self):
        self.assertIs(DOMAIN.resolve("ClearJam"), CLEAR_JAM)
        for registry_name in ("Explore", "Push", SkillName.WAIT):
            with self.subTest(name=registry_name), self.assertRaises(KeyError):
                DOMAIN.resolve(registry_name)

    def test_the_registry_domain_still_types_its_out_of_model_skills(self):
        from shared.skills import OutsideSymbolicModel
        outside = DOMAIN_IR.resolve(SkillName.EXPLORE)
        self.assertIsInstance(outside, OutsideSymbolicModel)
        self.assertIs(outside.skill, SkillName.EXPLORE)

    def test_declared_skills_report_their_name_and_cost(self):
        self.assertEqual(CLEAR_JAM.name, "ClearJam")
        self.assertEqual(CLEAR_JAM.cost, 1)
        self.assertEqual(DOMAIN.action_set(), ("Goto", "Enter", "CooperateOpen", "ClearJam"))


class TestBoxPushPoLiteShape(unittest.TestCase):
    """A hidden STATIC predicate, `heavy(box)`, as BoxPush-PO-lite will declare it (ADR T1
    decision 4). Whether the enumerator treats it as a state variable is checked in T4."""

    def _domain(self, effects=()):
        prov = PROVENANCE
        push = SkillIR(
            signature=ActionSignature("Push"),
            parameters=("agent", "box"), parameter_types=("agent", "box"),
            preconditions=(Predicate("at", ("agent", "box")),),
            effects=(), provenance=prov, outcome_label="moved",
            outcomes=(Outcome("moved", (Effect(Predicate("delivered", ("box",))),) + effects),
                      Outcome("stuck")),
            outcome_cases=(
                OutcomeCase((LiftedLiteral(Predicate("heavy", ("box",))),),
                            Deterministic("stuck")),
                OutcomeCase((), Bernoulli(Fraction(19, 20), "moved", "stuck")),
            ),
        )
        return DomainIR(
            name="box-push-po-lite-shape", model_version=prov.model_version,
            types=("agent", "box"),
            constants=(ObjectDecl("a0", "agent"), ObjectDecl("b0", "box"), ObjectDecl("b1", "box")),
            parameters=(ParameterDecl("heavy_prior", BetaPrior(1, 1)),),
            predicates=(PredicateDecl("at", ("agent", "box")),
                        PredicateDecl("delivered", ("box",)),
                        PredicateDecl("heavy", ("box",), fluent=False, observable=False)),
            skills=(push,), provenance=prov,
        )

    def test_a_hidden_static_predicate_builds_and_takes_a_prior(self):
        domain = self._domain()
        problem = ProblemIR(
            name="deliver", domain=domain.name,
            init=(Predicate("at", ("a0", "b0")),),
            hidden_prior=(HiddenPrior(Predicate("heavy", ("b0",)), "heavy_prior"),
                          HiddenPrior(Predicate("heavy", ("b1",)), Fraction(1, 4))),
            goal=(Predicate("delivered", ("b0",)),),
            rewards=RewardModel(step=Fraction(-1, 100), goal=Fraction(1)),
            discount=Fraction(19, 20),
        )
        problem.validate(domain)
        self.assertEqual(DomainIR.from_canonical(domain.canonical()).digest(), domain.digest())

    def test_no_effect_may_change_the_hidden_static_predicate(self):
        with self.assertRaises(ValueError):
            self._domain(effects=(Effect(Predicate("heavy", ("box",)), positive=False),))


class TestNewCanonicalKeysAreFaithful(unittest.TestCase):
    """`SkillIR` and `DomainIR` are verified elsewhere for their V1 keys; the keys T3 added get
    the same per-key sensitivity property here, plus value pins for transposable pairs."""

    def test_each_new_skill_key_varies_with_its_source(self):
        base = CLEAR_JAM.canonical()
        variants = {
            "negative_preconditions": _replace_skill(
                CLEAR_JAM, negative_preconditions=(Predicate("open", ("door",)),
                                                   Predicate("at", ("*", "goal")))),
            "outcomes": _replace_skill(CLEAR_JAM, outcomes=(
                Outcome("freed", ()), Outcome("unchanged"))),
            "outcome_cases": _replace_skill(CLEAR_JAM, outcome_cases=(
                OutcomeCase((), Bernoulli("shake_success", "freed", "unchanged")),)),
            "observation_cases": _replace_skill(CLEAR_JAM, observation_cases=(
                CLEAR_JAM.observation_cases[0],)),
        }
        for key, variant in variants.items():
            with self.subTest(key=key):
                self.assertNotEqual(base[key], variant.canonical()[key])

    def test_each_new_domain_key_varies_with_its_source(self):
        base = DOMAIN.canonical()
        variants = {
            "constants": _replace_domain(DOMAIN, constants=DOMAIN.constants + (
                ObjectDecl("C", "agent"),)),
            "parameters": _replace_domain(DOMAIN, parameters=(
                ParameterDecl("jam_prior", BetaPrior(1, 1), Fraction(1, 3)),)
                + DOMAIN.parameters[1:]),
            "observation_channels": _replace_domain(DOMAIN, observation_channels=(
                DOMAIN.observation_channels[0],
                ObservationChannelDecl("rattle", ("none", "rattle_jam", "rattle_free", "thud")))),
            "provenance": _replace_domain(DOMAIN, provenance=Provenance(
                source="elsewhere", model_version=PROVENANCE.model_version)),
        }
        for key, variant in variants.items():
            with self.subTest(key=key):
                self.assertNotEqual(base[key], variant.canonical()[key])

    def test_the_hidden_flag_reaches_the_predicate_entry(self):
        entries = {p["name"]: p for p in DOMAIN.canonical()["predicates"]}
        self.assertIs(entries["jammed"]["observable"], False)
        self.assertNotIn("observable", entries["open"])

    def test_bernoulli_fields_are_each_carried(self):
        base = Bernoulli("q", "a", "b").canonical()
        self.assertEqual(base, {"bernoulli": {"p": {"parameter": "q"}, "then": "a", "else": "b"}})
        for variant in (Bernoulli("r", "a", "b"), Bernoulli(Fraction(1, 2), "a", "b"),
                        Bernoulli("q", "b", "a"), Bernoulli("q", "a", "c")):
            with self.subTest(variant=variant):
                self.assertNotEqual(variant.canonical(), base)

    def test_transposable_pairs_are_pinned_by_value(self):
        self.assertEqual(BetaPrior(1, 2).canonical(), {"beta": ["1", "2"]})
        self.assertEqual(ParameterEquals("agent", "A").canonical(), {"equals": ["agent", "A"]})
        self.assertEqual(ObjectDecl("A", "agent").canonical(), {"name": "A", "type": "agent"})
        self.assertEqual(
            RewardModel(step=Fraction(-1, 50), goal=Fraction(2)).canonical(),
            {"step": "-1/50", "goal": "2", "skills": {}},
        )

    def test_reward_skill_order_does_not_matter(self):
        a = RewardModel(step=Fraction(0), skills=(("X", Fraction(1)), ("Y", Fraction(2))))
        b = RewardModel(step=Fraction(0), skills=(("Y", Fraction(2)), ("X", Fraction(1))))
        self.assertEqual(a, b)
        self.assertEqual(a.skill_reward("Y"), Fraction(2))
        self.assertEqual(a.skill_reward("Z"), Fraction(0))

    def test_a_parameter_without_a_value_uses_its_prior_mean(self):
        self.assertEqual(ParameterDecl("q", BetaPrior(1, 3)).effective_value, Fraction(1, 4))
        self.assertEqual(ParameterDecl("q", BetaPrior(1, 3), Fraction(2, 3)).effective_value,
                         Fraction(2, 3))

    def test_the_first_channel_symbol_is_the_default(self):
        self.assertEqual(DOMAIN.observation_channels[1].default, "none")


if __name__ == "__main__":
    unittest.main()
