"""Phase T10, subtask S1: the repair core `pomdp/repair.py` (ADR `docs/decisions/T10_REPAIR.md`,
decisions 3-6). Offline and deterministic: no LLM, no Julia.

Fixtures, on CoopGrid-Wedge-PO (`tests.fixture_ir_coopgrid_wedge_po`) and the T8 stage-A data
(`tests.t8_data`):

    no-wedge model   the true document with CooperateOpen without the `wedge` outcome (its
                     jammed case deterministic `stuck`), ClearJam's `freed` deleting only
                     `jammed` and its wedged case removed, `wedged_shake_success` removed
    patch A          the wedge: CooperateOpen's true body; ClearJam with `freed` deleting both
                     facts and still ONE jammed case (numerically T9's stand-in `one_shake`)
    patch B          the split: add `wedged_shake_success`; ClearJam's true body

Evidence = `stream(0, 100)`. Held-out = the first 100 episodes of streams 1-4 (ADR: all of
streams 1-19; cut down here for speed). The pool (10,000 episodes, `tests.t9_curves.pool`, the
same per-process cache as the T9 tests) is used by the tests of `TestPool` only.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import math
import pathlib
import sys
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Tuple
from unittest import mock

from pomdp import compile_tables
from pomdp import repair as rp
from pomdp.compile import observation_text
from pomdp.fit import Episode, SampleChecker, Transition, fit_parameters
from pomdp.generation import (
    RecordedWriter,
    Stamp,
    accept,
    check_document,
    interface_of,
    render,
)
from shared.versioning import ModelVersion
from tests import t8_data
from tests import t9_curves as curves
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM
from tests.t10_repair import control_document as no_wedge

REPO = pathlib.Path(__file__).resolve().parents[1]
STAMP = Stamp(ModelVersion(0, "t10-test"), "test")
INTERFACE = interface_of(DOMAIN, PROBLEM)
LABEL = "coopgrid-wedge-po"
MODEL = "gemma4:31b-cloud"
HELD_OUT_STREAMS = (1, 2, 3, 4)


# ── fixtures ────────────────────────────────────────────────────────────────────────────────
def true_doc() -> Dict[str, Any]:
    return curves.written(DOMAIN, PROBLEM)


def _mentions(case: Mapping[str, Any], name: str) -> bool:
    return any(a.get("literal", {}).get("name") == name for a in case["when"])


def body(doc: Dict[str, Any], skill: str) -> Dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in curves.skill_of(doc, skill).items()
            if k not in ("name", "parameters", "parameter_types")}


def patch_a() -> Dict[str, Any]:
    t = true_doc()
    cj = body(t, "ClearJam")
    cj["outcome_cases"] = [c for c in cj["outcome_cases"] if not _mentions(c, "wedged")]
    return {"diagnosis": ["A pull on a jammed door wedges it, and a shake frees both facts."],
            "patch": [{"op": "replace_skill", "skill": "CooperateOpen",
                       "body": body(t, "CooperateOpen")},
                      {"op": "replace_skill", "skill": "ClearJam", "body": cj}]}


def patch_b() -> Dict[str, Any]:
    return {"diagnosis": ["The shake succeeds less often on a wedged door."],
            "patch": [{"op": "add_parameter", "name": "wedged_shake_success",
                       "prior": {"beta": ["1", "1"]}},
                      {"op": "replace_skill", "skill": "ClearJam",
                       "body": body(true_doc(), "ClearJam")}]}


def patch_useless() -> Dict[str, Any]:
    """A split of the true jammed case of ClearJam along `at(B, handle_right)`, which the data
    do not support (measured: held-out gain +0.722 against a penalty of 4.517)."""
    cj = body(true_doc(), "ClearJam")
    jammed = cj["outcome_cases"][1]
    cj["outcome_cases"].insert(1, {
        "when": jammed["when"] + [{"literal": {"name": "at", "args": ["B", "handle_right"]},
                                   "positive": True}],
        "distribution": {"bernoulli": {"p": {"parameter": "extra_shake_success"},
                                       "then": "freed", "else": "unchanged"}}})
    return {"diagnosis": ["The shake depends on where B stands."],
            "patch": [{"op": "add_parameter", "name": "extra_shake_success",
                       "prior": {"beta": ["1", "1"]}},
                      {"op": "replace_skill", "skill": "ClearJam", "body": cj}]}


def patch_useless_inspect(doc: Dict[str, Any]) -> Dict[str, Any]:
    """On the patch-A model: Inspect's not-jammed reading case split along
    `at(B, handle_left)` with a new parameter (measured on the held-out data: gain +0.526,
    between 1/2 ln 2 and the penalty 1/2 ln 8386)."""
    b = body(doc, "Inspect")
    cases = b["observation_cases"]["indicator"]
    split = copy.deepcopy(cases[1])
    split["when"] = split["when"] + [{"literal": {"name": "at", "args": ["B", "handle_left"]},
                                      "positive": True}]
    split["distribution"]["bernoulli"]["p"] = {"parameter": "extra_accuracy"}
    cases.insert(1, split)
    return {"diagnosis": ["The reading depends on where B stands."],
            "patch": [{"op": "add_parameter", "name": "extra_accuracy",
                       "prior": {"beta": ["1", "1"]}},
                      {"op": "replace_skill", "skill": "Inspect", "body": b}]}


def ir_disagreeing_patch() -> Dict[str, Any]:
    """The list checker passes it, the IR refuses it (an `equals` atom across types)."""
    b = body(no_wedge(), "ClearJam")
    b["outcome_cases"][0]["when"].append({"equals": ["agent", "door"]})
    return {"diagnosis": ["d"], "patch": [{"op": "replace_skill", "skill": "ClearJam",
                                           "body": b}]}


# A tiny synthetic IR: one object x, hidden fluents a, b, f, observable g (the goal), one
# channel `sensor`.
BETA = {"beta": ["1", "1"]}


def _lit(name: str) -> Dict[str, Any]:
    return {"name": name, "args": ["t"]}


def tiny(hidden_prior: List[Any], parameters: List[Any], skills: List[Any]) -> Dict[str, Any]:
    return {"domain": {
        "name": "tiny", "model_version": "tiny.r0",
        "provenance": {"source": "test", "model_version": "tiny.r0"},
        "types": ["thing"], "constants": [{"name": "x", "type": "thing"}],
        "parameters": parameters,
        "observation_channels": [{"name": "sensor", "symbols": ["none", "on", "off"]}],
        "predicates": [{"name": n, "param_types": ["thing"], "fluent": True,
                        "observable": n == "g"} for n in ("a", "b", "f", "g")],
        "skills": skills},
        "problem": {"name": "p", "domain": "tiny", "objects": [], "init": [],
                    "hidden_prior": hidden_prior, "goal": [{"name": "g", "args": ["x"]}],
                    "rewards": {"step": "-1", "goal": "1"}, "discount": "9/10"}}


#: Flip toggles f; its reading is right with `look_ok`.
FLIP = {"name": "Flip", "parameters": ["t"], "parameter_types": ["thing"], "preconditions": [],
        "outcomes": [{"label": "set", "effects": [{"predicate": _lit("f"), "positive": True}]},
                     {"label": "clear",
                      "effects": [{"predicate": _lit("f"), "positive": False}]}],
        "outcome_label": "set",
        "outcome_cases": [{"when": [{"literal": _lit("f"), "positive": True}],
                           "distribution": {"deterministic": "clear"}},
                          {"when": [], "distribution": {"deterministic": "set"}}],
        "observation_cases": {"sensor": [{"when": [], "distribution": {"bernoulli": {
            "p": {"parameter": "look_ok"}, "then": "on", "else": "off"}}}]}}
#: Poke sets f with `pp`; both outcomes give the same post-state when f already holds.
POKE = {"name": "Poke", "parameters": ["t"], "parameter_types": ["thing"], "preconditions": [],
        "outcomes": [{"label": "hit", "effects": [{"predicate": _lit("f"), "positive": True}]},
                     {"label": "miss", "effects": []}],
        "outcome_label": "hit",
        "outcome_cases": [{"when": [], "distribution": {"bernoulli": {
            "p": {"parameter": "pp"}, "then": "hit", "else": "miss"}}}]}


def _state(*names: str):
    return frozenset((n, ("x",)) for n in names)


def one_shake_doc() -> Dict[str, Any]:
    return curves.stand_in_documents()["one_shake"]


def accepted(doc: Mapping[str, Any]):
    return accept(doc, STAMP)


def patched(doc: Mapping[str, Any], answer: Mapping[str, Any]):
    checked = rp.check_patch_answer(json.dumps(answer), doc, STAMP, INTERFACE)
    assert not checked.problems, checked.problems
    assert checked.domain is not None and checked.problem is not None
    assert checked.document is not None
    return checked.document, checked.domain, checked.problem


def evidence_episodes() -> Tuple[Episode, ...]:
    return t8_data.stream(0, 100)


def held_out_episodes() -> Tuple[Episode, ...]:
    return tuple(e for d in HELD_OUT_STREAMS for e in t8_data.stream(d, 100))


def fitted(domain, problem, episodes):
    return fit_parameters(domain, problem, episodes, version=ModelVersion(1, "t10-test-fit"))


def tables_key(domain, problem, episodes) -> str:
    return curves.model_key(compile_tables(fitted(domain, problem, episodes).domain, problem))


class ScriptedWriter:
    """Gives the scripted answers in call order and records every (request, sample) -> answer."""

    def __init__(self, answers: List[str]) -> None:
        self.answers = list(answers)
        self.calls: List[Tuple[Any, int]] = []
        self.recorded: Dict[Tuple[Any, int], str] = {}

    def complete(self, request, sample: int, /) -> str:
        if not self.answers:
            raise AssertionError("the script has no answer left")
        answer = self.answers.pop(0)
        self.calls.append((request, sample))
        self.recorded[(request, sample)] = answer
        return answer


def run(answers: List[str], start=None, *, arm=rp.TYPED, rounds=None, writer=None,
        prompt="v1"):
    """The loop on the scripted answers; prompt version v1 unless named (the S1 tests pin v1;
    `TestPromptV2` runs v2)."""
    doc = no_wedge() if start is None else start
    domain, problem = accepted(doc)
    writer = ScriptedWriter(answers) if writer is None else writer
    result = rp.repair(writer, domain, problem, doc, arm=arm, sample=3, model=MODEL,
                       domain_label=LABEL, interface=INTERFACE,
                       evidence_episodes=evidence_episodes(),
                       held_out_episodes=held_out_episodes(), prompt=prompt, rounds=rounds)
    return result, writer


A, B = json.dumps(patch_a()), json.dumps(patch_b())
EMPTY = json.dumps({"diagnosis": ["Nothing to change."], "patch": []})


# ── the instructions ────────────────────────────────────────────────────────────────────────
class TestInstructions(unittest.TestCase):
    def test_the_instructions_are_pinned(self):
        digest = hashlib.sha256(rp.REPAIR_INSTRUCTIONS.encode("utf-8")).hexdigest()
        self.assertEqual(digest,
                         "f8e41ae07992c845c06eb9ea7437c933044ffa4e9106ffae9b99f9b5ad7602b0")
        self.assertTrue(rp.REPAIR_INSTRUCTIONS.startswith("You are a POMDP modeling engineer."))
        self.assertTrue(rp.REPAIR_INSTRUCTIONS.endswith('answer with "patch": [].'))

    def test_the_v2_instructions_are_pinned(self):
        """ADR T10, Amendment 1: v2 is v1 with rule R4 replaced, and nothing else."""
        digest = hashlib.sha256(rp.REPAIR_INSTRUCTIONS_V2.encode("utf-8")).hexdigest()
        self.assertEqual(digest,
                         "00767ec60e6229a4b1b976f65d5ddb2310c85b5f3d844a87c2877557e5a09c89")
        old = "R4  Change only what the evidence calls for. Leave every other skill untouched.\n"
        self.assertIn(old, rp.REPAIR_INSTRUCTIONS)
        self.assertNotIn(old, rp.REPAIR_INSTRUCTIONS_V2)
        self.assertEqual(rp.REPAIR_INSTRUCTIONS_V2,
                         rp.REPAIR_INSTRUCTIONS.replace(old, rp.R4_V2))
        self.assertEqual(rp.R4_V2.splitlines()[0],
                         "R4  Fix ONE problem per answer: the one the evidence shows most "
                         "clearly. The data accept or")
        self.assertEqual(len(rp.R4_V2.splitlines()), 5)

    def test_the_prompt_versions(self):
        # S6 (ADR T10, Amendment 6): v3 added and made the latest; v1 and v2 pinned as before.
        self.assertEqual(rp.PROMPTS, ("v1", "v2", "v3"))
        self.assertEqual(rp.LATEST_PROMPT, "v3")
        self.assertEqual((rp.ROUNDS, rp.ROUNDS_V2), (4, 6))
        self.assertEqual([rp.prompt_rounds(p) for p in rp.PROMPTS], [4, 6, 6])
        self.assertIs(rp.prompt_instructions("v1"), rp.REPAIR_INSTRUCTIONS)
        self.assertIs(rp.prompt_instructions("v2"), rp.REPAIR_INSTRUCTIONS_V2)
        self.assertIs(rp.prompt_instructions("v3"), rp.REPAIR_INSTRUCTIONS_V2)
        self.assertEqual([rp.prompt_guard(p) for p in rp.PROMPTS], [False, False, True])
        for f in (rp.prompt_rounds, rp.prompt_instructions, rp.prompt_guard):
            with self.assertRaises(ValueError):
                f("v4")
        with self.assertRaises(ValueError):
            rp.prompt_history_text("v0", [])

    def test_the_adr_constants(self):
        """ADR T10, decisions 4 and 6, as literals."""
        self.assertEqual(rp.EPSILON, 1e-6)
        self.assertEqual(rp.SPLIT_MARGIN, 2)
        self.assertEqual(rp.ROUNDS, 4)
        self.assertEqual(rp.CONDITIONS, 5)
        self.assertEqual(rp.EXAMPLES_PER_CONDITION, 5)
        self.assertEqual(rp.PAIRS, 5)
        self.assertEqual(rp.LOG_EPISODES, 5)
        self.assertEqual(rp.ARMS, ("typed", "prose", "public_log"))

    def test_the_add_parameter_line_can_be_copied_literally(self):
        """The instructions' `add_parameter` line, with a name filled in, passes `apply_patch`
        and `check_document` when the parameter is also used."""
        [line] = [x for x in rp.REPAIR_INSTRUCTIONS.splitlines() if '"add_parameter"' in x]
        op = json.loads(line.strip().replace("<new name>", "wedged_shake_success"))
        self.assertEqual(op["prior"], true_doc()["domain"]["parameters"][0]["prior"])
        answer = {"diagnosis": ["d"], "patch": [
            op, {"op": "replace_skill", "skill": "ClearJam", "body": body(true_doc(), "ClearJam")}]}
        out, errs = rp.apply_patch(one_shake_doc(), answer)
        self.assertEqual(errs, [])
        self.assertEqual(check_document(out, INTERFACE), [])
        checked = rp.check_patch_answer(json.dumps(answer), one_shake_doc(), STAMP, INTERFACE)
        self.assertEqual(checked.problems, ())


# ── decision 3: the typed patch ─────────────────────────────────────────────────────────────
class TestApplyPatch(unittest.TestCase):
    def problems(self, answer: Any, doc=None) -> List[str]:
        result, errs = rp.apply_patch(true_doc() if doc is None else doc, answer)
        self.assertIsNone(result)
        return errs

    def test_the_answer_shape(self):
        self.assertEqual(len(self.problems([1, 2])), 1)
        self.assertIn('"diagnosis"', self.problems({"patch": []})[0])
        self.assertIn('"patch"', self.problems({"diagnosis": []})[0])
        self.assertIn("list of sentences", self.problems({"diagnosis": "x", "patch": []})[0])
        self.assertIn("list of operations", self.problems({"diagnosis": [], "patch": {}})[0])
        self.assertIn("not allowed", self.problems({"diagnosis": [], "patch": [],
                                                    "note": 1})[0])

    def test_every_operation_problem_at_once(self):
        answer = {"diagnosis": ["d"], "patch": [
            "replace_skill",
            {"op": "rename_skill", "skill": "Goto"},
            {"op": "replace_skill", "skill": "Fly", "body": {}},
            {"op": "replace_skill", "skill": "Goto", "body": {"name": "Goto", "cost": 1}},
            {"op": "replace_skill", "skill": "Goto", "body": []},
            {"op": "replace_skill", "skill": "Goto"},
            {"op": "add_parameter", "name": "pull_success", "prior": {"beta": ["1", "1"]}},
            {"op": "add_parameter", "name": "q", "prior": {"beta": ["1", "1"]},
             "value": "1/2"},
            {"op": "remove_parameter", "name": "missing"},
            {"op": "set_hidden_prior", "hidden_prior": {}},
            {"op": "remove_parameter", "name": "jam_prior", "extra": True},
        ]}
        errs = self.problems(answer)
        expected = [
            'operation 1: must be an object with an "op"',
            "operation 2: unknown operation 'rename_skill'",
            "operation 3 (replace_skill): unknown skill 'Fly'",
            "operation 4 (replace_skill): the body may not contain 'name'",
            "operation 4 (replace_skill): 'cost' is not a written field",
            "operation 5 (replace_skill): the body must be an object",
            "operation 6 (replace_skill): field 'body' is missing",
            "operation 7 (add_parameter): parameter pull_success is already declared",
            "operation 8 (add_parameter): a parameter takes no value",
            "operation 9 (remove_parameter): parameter 'missing' is not declared",
            "operation 10 (set_hidden_prior): hidden_prior must be a list",
            "operation 11 (remove_parameter): field 'extra' is not allowed",
        ]
        self.assertEqual(len(errs), len(expected), errs)
        for err, prefix in zip(errs, expected):
            self.assertTrue(err.startswith(prefix), (err, prefix))

    def test_parameters_and_parameter_types_are_fixed(self):
        for key in ("parameters", "parameter_types"):
            answer = {"diagnosis": [], "patch": [
                {"op": "replace_skill", "skill": "Goto",
                 "body": dict(body(true_doc(), "Goto"), **{key: ["agent"]})}]}
            self.assertIn(f"may not contain {key!r}", self.problems(answer)[0])

    def test_input_is_never_mutated(self):
        doc, answer = no_wedge(), patch_a()
        before_doc, before_answer = copy.deepcopy(doc), copy.deepcopy(answer)
        out, errs = rp.apply_patch(doc, answer)
        self.assertEqual(errs, [])
        self.assertEqual(doc, before_doc)
        self.assertEqual(answer, before_answer)
        assert out is not None
        curves.skill_of(out, "ClearJam")["outcome_cases"].clear()
        self.assertEqual(answer, before_answer)

    def test_replace_skill_removes_an_omitted_field_and_keeps_the_fixed_ones(self):
        b = body(true_doc(), "Goto")
        self.assertIn("observation_cases", b)
        del b["observation_cases"]
        out, errs = rp.apply_patch(true_doc(), {"diagnosis": [], "patch": [
            {"op": "replace_skill", "skill": "Goto", "body": b}]})
        self.assertEqual(errs, [])
        assert out is not None
        goto = curves.skill_of(out, "Goto")
        self.assertNotIn("observation_cases", goto)
        old = curves.skill_of(true_doc(), "Goto")
        for key in ("name", "parameters", "parameter_types"):
            self.assertEqual(goto[key], old[key])
        self.assertEqual([s["name"] for s in out["domain"]["skills"]],
                         [s["name"] for s in true_doc()["domain"]["skills"]])

    def test_an_empty_patch_returns_the_document_unchanged(self):
        out, errs = rp.apply_patch(no_wedge(), {"diagnosis": ["fine"], "patch": []})
        self.assertEqual((out, errs), (no_wedge(), []))

    def test_operations_apply_in_order(self):
        answer = {"diagnosis": [], "patch": [
            {"op": "add_parameter", "name": "q", "prior": {"beta": ["1", "1"]}},
            {"op": "remove_parameter", "name": "q"}]}
        out, errs = rp.apply_patch(true_doc(), answer)
        self.assertEqual((out, errs), (true_doc(), []))
        reverse = {"diagnosis": [], "patch": list(reversed(answer["patch"]))}
        self.assertIn("is not declared", self.problems(reverse)[0])

    def test_patch_a_and_b_give_the_stand_ins(self):
        a_doc, _, _ = patched(no_wedge(), patch_a())
        self.assertEqual(check_document(a_doc, INTERFACE), [])
        b_doc, b_domain, _ = patched(one_shake_doc(), patch_b())
        self.assertEqual({q["name"] for q in b_doc["domain"]["parameters"]},
                         {q["name"] for q in true_doc()["domain"]["parameters"]})
        self.assertEqual(curves.skill_of(b_doc, "ClearJam"),
                         curves.skill_of(true_doc(), "ClearJam"))


    def test_an_identity_replacement_leaves_the_text_unchanged(self):
        for doc in (true_doc(), no_wedge(), one_shake_doc()):
            answer = {"diagnosis": [], "patch": [
                {"op": "replace_skill", "skill": s["name"], "body": body(doc, s["name"])}
                for s in doc["domain"]["skills"]]}
            out, errs = rp.apply_patch(doc, answer)
            self.assertEqual(errs, [])
            self.assertEqual(render(out), render(doc))

    def test_key_order_on_replacement(self):
        doc = true_doc()
        b = body(doc, "Goto")
        del b["effects"]
        b["effects"] = []                       # given last in the body: keeps its old place
        b.pop("observation_cases", None)
        b["outcome_cases"] = [{"when": [], "distribution": {"deterministic": "x"}}]
        out, _ = rp.apply_patch(doc, {"diagnosis": [], "patch": [
            {"op": "replace_skill", "skill": "Goto", "body": b}]})
        assert out is not None
        old_keys = [k for k in curves.skill_of(doc, "Goto") if k != "observation_cases"]
        new_keys = list(curves.skill_of(out, "Goto"))
        self.assertEqual(new_keys[:len(old_keys)], old_keys)
        self.assertEqual(new_keys[len(old_keys):],
                         [k for k in rp.WRITTEN_FIELDS if k in b and k not in old_keys])

    def test_parameters_appear_only_for_parameter_operations(self):
        doc = true_doc()
        del doc["domain"]["parameters"]
        out, errs = rp.apply_patch(doc, {"diagnosis": [], "patch": [
            {"op": "set_hidden_prior", "hidden_prior": []},
            {"op": "replace_skill", "skill": "Goto", "body": body(doc, "Goto")}]})
        self.assertEqual(errs, [])
        assert out is not None
        self.assertNotIn("parameters", out["domain"])
        out, errs = rp.apply_patch(doc, {"diagnosis": [], "patch": [
            {"op": "add_parameter", "name": "q", "prior": {"beta": ["1", "1"]}}]})
        assert out is not None
        self.assertEqual(out["domain"]["parameters"], [{"name": "q",
                                                        "prior": {"beta": ["1", "1"]}}])

    def test_a_non_dict_skill_is_skipped(self):
        doc = true_doc()
        doc["domain"]["skills"].insert(0, "junk")
        out, errs = rp.apply_patch(doc, {"diagnosis": [], "patch": [
            {"op": "replace_skill", "skill": "Goto", "body": body(true_doc(), "Goto")}]})
        self.assertEqual(errs, [])
        assert out is not None
        self.assertEqual(out["domain"]["skills"][0], "junk")
        self.assertEqual(out["domain"]["skills"][1], curves.skill_of(true_doc(), "Goto"))

    def test_malformed_operations_never_raise(self):
        junk: List[Any] = [None, 7, 2.5, "text", ["a", 1], {"k": [1]}, True, False]
        templates = [
            {"op": "replace_skill", "skill": "Goto", "body": body(true_doc(), "Goto")},
            {"op": "add_parameter", "name": "q", "prior": {"beta": ["1", "1"]}},
            {"op": "remove_parameter", "name": "jam_prior"},
            {"op": "set_hidden_prior", "hidden_prior": []},
        ]
        tried = 0
        for template in templates:
            for field in template:
                for value in junk:
                    op = dict(template, **{field: value})
                    for answer in ({"diagnosis": ["d"], "patch": [op]},
                                   {"diagnosis": value, "patch": [op]},
                                   {"diagnosis": ["d"], "patch": value},
                                   value):
                        out, errs = rp.apply_patch(true_doc(), answer)
                        self.assertTrue(out is not None or errs)
                        c = rp.check_patch_answer(json.dumps(answer), true_doc(), STAMP,
                                                  INTERFACE)
                        self.assertIsInstance(c.problems, tuple)
                        tried += 1
        self.assertGreater(tried, 300)
        for text in ("", "[]", "[1, 2]", '"a string"', "42", "null", "{", "[{}]"):
            c = rp.check_patch_answer(text, true_doc(), STAMP, INTERFACE)
            self.assertTrue(c.problems, text)


class TestCheckPatchAnswer(unittest.TestCase):
    def check(self, answer: Any, doc=None) -> rp.PatchCheck:
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return rp.check_patch_answer(text, true_doc() if doc is None else doc, STAMP, INTERFACE)

    def test_not_json(self):
        c = self.check("I would add a wedge.")
        self.assertEqual(len(c.problems), 1)
        self.assertTrue(c.problems[0].startswith("the reply is not valid JSON"))
        self.assertIsNone(c.domain)

    def test_a_fenced_answer_is_accepted_and_stamped(self):
        c = self.check("Here it is:\n```json\n" + A + "\n```", no_wedge())
        self.assertEqual(c.problems, ())
        self.assertEqual(c.diagnosis, tuple(patch_a()["diagnosis"]))
        self.assertEqual(len(c.patch), 2)
        assert c.domain is not None
        self.assertEqual(c.domain.model_version, STAMP.version)
        assert c.document is not None
        self.assertEqual(c.document["domain"]["model_version"],
                         no_wedge()["domain"]["model_version"])     # the document is unstamped

    def test_an_interface_edit_is_caught(self):
        b = body(true_doc(), "ClearJam")
        b["preconditions"].append({"name": "stuck_door", "args": ["door"]})
        c = self.check({"diagnosis": [], "patch": [
            {"op": "replace_skill", "skill": "ClearJam", "body": b}]})
        self.assertTrue(any("undeclared predicate stuck_door" in p for p in c.problems),
                        c.problems)
        c = self.check({"diagnosis": [], "patch": [
            {"op": "set_hidden_prior", "hidden_prior": [
                {"literal": {"name": "open", "args": ["door"]},
                 "p": {"parameter": "jam_prior"}}]}]})
        self.assertIn("hidden_prior: open is observable", c.problems)

    def test_a_number_is_caught(self):
        b = body(true_doc(), "ClearJam")
        b["outcome_cases"][0]["distribution"]["bernoulli"]["p"] = {"value": "1/10"}
        g3 = self.check({"diagnosis": [], "patch": [
            {"op": "replace_skill", "skill": "ClearJam", "body": b},
            {"op": "remove_parameter", "name": "wedged_shake_success"}]})
        self.assertTrue(any("(G3)" in p for p in g3.problems), g3.problems)
        g2 = self.check({"diagnosis": [], "patch": [
            {"op": "remove_parameter", "name": "wedged_shake_success"},
            {"op": "add_parameter", "name": "wedged_shake_success",
             "prior": {"beta": ["1", "9"]}}]})
        self.assertTrue(any("(G2)" in p for p in g2.problems), g2.problems)
        g1 = self.check({"diagnosis": [], "patch": [
            {"op": "add_parameter", "name": "q", "prior": {"beta": ["1", "1"]},
             "value": "1/2"}]})
        self.assertTrue(any("takes no value" in p for p in g1.problems), g1.problems)

    def test_an_ir_refusal_is_the_one_problem(self):
        b = body(true_doc(), "ClearJam")
        b["outcome_cases"][0]["when"].append({"equals": ["agent", "door"]})
        c = self.check({"diagnosis": ["d"], "patch": [
            {"op": "replace_skill", "skill": "ClearJam", "body": b}]})
        self.assertTrue(c.disagreement)
        self.assertEqual(len(c.problems), 1)
        self.assertIn("compares different types", c.problems[0])


# ── decision 4: the evidence ────────────────────────────────────────────────────────────────
class TestFitterHelper(unittest.TestCase):
    def test_the_no_wedge_model(self):
        doc = no_wedge()
        self.assertEqual(check_document(doc, INTERFACE), [])
        domain, problem = accepted(doc)
        fit = fitted(domain, problem, evidence_episodes())
        self.assertEqual(fit.unexplained, 18)
        first = fit.unexplained_examples[0]
        self.assertEqual((first.episode, first.transition), (0, 7))
        self.assertEqual(first.reason,
                         "no outcome of CooperateOpen(A,door,B) produces the post-state")
        self.assertEqual(fit.counts, {"jam_prior": (55, 100), "pull_success": (100, 112),
                                      "shake_success": (46, 118),
                                      "inspect_accuracy": (258, 297)})

    def test_the_checker_agrees_with_the_fitter(self):
        domain, problem = accepted(no_wedge())
        checker = SampleChecker(domain, problem)
        episodes = evidence_episodes()
        kinds = [checker.check_transition(t).kind for e in episodes for t in e.transitions]
        self.assertEqual(sum(k is not None for k in kinds), 18)
        self.assertEqual({k for k in kinds if k is not None}, {"no_outcome"})
        t = episodes[0].transitions[7]
        checked = checker.check_transition(t)
        self.assertNotIn(t.post, checked.allowed)
        self.assertEqual(len(checked.allowed), 1)                  # deterministic `stuck`


class TestKindOne(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.domain, cls.problem = accepted(no_wedge())
        cls.evidence = rp.evidence_for(cls.domain, cls.problem, evidence_episodes())

    def test_conditions_on_the_no_wedge_model(self):
        e = self.evidence
        assert e is not None
        self.assertEqual(e.kind, rp.IMPOSSIBLE_STEPS)
        self.assertEqual([(c.skill, c.reason, c.count, len(c.examples)) for c in e.conditions],
                         [("ClearJam", "no_outcome", 9, 5), ("CooperateOpen", "no_outcome", 9, 5)])
        co = e.conditions[1]
        first = co.examples[0]
        self.assertEqual((first.episode, first.transition, first.call),
                         (0, 7, "CooperateOpen(A,door,B)"))
        self.assertIn("wedged(door)", first.post)
        self.assertEqual(len(first.allowed), 1)
        positions = [(x.episode, x.transition) for c in e.conditions for x in c.examples]
        for c in e.conditions:
            order = [(x.episode, x.transition) for x in c.examples]
            self.assertEqual(order, sorted(order))
        self.assertEqual(len(set(positions)), len(positions))

    def test_limits_and_order(self):
        """Seven synthetic conditions: at most 5, most frequent first, ties by skill then kind;
        at most 5 examples each, the first in episode order; the total count kept."""
        domain, problem = self.domain, self.problem
        start = frozenset()
        episodes = []
        for name in ["Zap", "Fly", "Dig", "Hop", "Run", "Ski", "Bob"]:
            for _ in range({"Zap": 7, "Fly": 3, "Dig": 3, "Hop": 2, "Run": 6, "Ski": 1,
                            "Bob": 1}[name]):
                t = Transition(start, f"{name}(A)", start, "{} | status=none indicator=none")
                episodes.append(Episode(start, (t,)))
        for _ in range(2):          # ties with Hop (2) and wins on the skill name ""
            episodes.append(Episode(frozenset({("open", ("door",))}), ()))
        conditions, log = rp.impossible_steps(domain, problem, episodes)
        self.assertEqual([(c.skill, c.reason, c.count) for c in conditions],
                         [("Zap", "unknown_action", 7), ("Run", "unknown_action", 6),
                          ("Dig", "unknown_action", 3), ("Fly", "unknown_action", 3),
                          ("", "initial_state", 2)])
        zap = conditions[0]
        self.assertEqual([x.episode for x in zap.examples], [0, 1, 2, 3, 4])
        self.assertEqual(len(log), 5 + 5 + 3 + 3 + 2)
        self.assertEqual([le.episode for le in log[:5]], [0, 1, 2, 3, 4])
        self.assertTrue(log[-1].start_marked)
        typed = json.loads(rp.render_evidence(rp.Evidence(rp.IMPOSSIBLE_STEPS, conditions, (),
                                                          log), rp.TYPED))
        self.assertEqual(typed["conditions"][-1]["examples"][0]["initial_state"],
                         ["open(door)"])
        self.assertIsNone(typed["conditions"][-1]["skill"])

    def test_typed_and_prose_carry_the_same_content(self):
        e = self.evidence
        assert e is not None
        typed = json.loads(rp.render_evidence(e, rp.TYPED))
        prose = rp.render_evidence(e, rp.PROSE)
        self.assertEqual(typed["kind"], "impossible_steps")
        for c in typed["conditions"]:
            self.assertIn(f"{c['count']} recorded transitions of {c['skill']}", prose)
            for x in c["examples"]:
                self.assertIn(f"In episode {x['episode']}, step {x['transition']}, the call "
                              f"{x['call']} took the true state "
                              f"[{', '.join(x['pre_state'])}] to "
                              f"[{', '.join(x['post_state'])}] with the observation "
                              f"\"{x['observation']}\"", prose)
                for s in x["allowed_post_states"]:
                    self.assertIn("[" + ", ".join(s) + "]", prose)
        self.assertIn("wedged(door)", prose)

    def test_the_public_log(self):
        e = self.evidence
        assert e is not None
        log = rp.render_evidence(e, rp.PUBLIC_LOG)
        for word in ("jammed", "wedged", "no_outcome", "reason", "allowed", "true state"):
            self.assertNotIn(word, log)
        marked = [line for line in log.splitlines() if line.endswith(rp.IMPOSSIBLE_MARK)]
        self.assertEqual(len(marked), sum(len(c.examples) for c in e.conditions))
        self.assertIn("episode 0\n", log)
        self.assertIn("  step 7: CooperateOpen(A,door,B) -> ", log)
        episodes = evidence_episodes()
        first = episodes[0].transitions[7]
        self.assertIn(f"  step 7: {first.action} -> {first.observation}{rp.IMPOSSIBLE_MARK}",
                      log)

    def test_observation_names_carry_no_hidden_literal(self):
        for e in evidence_episodes() + held_out_episodes():
            for t in e.transitions:
                self.assertNotIn("jammed", t.observation)
                self.assertNotIn("wedged", t.observation)
        self.assertEqual(observation_text(frozenset(), ("ok", "none"), ("status", "indicator")),
                         "{} | status=ok indicator=none")


class TestKindTwo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.domain, cls.problem = patched(no_wedge(), patch_a())

    def test_patch_a_is_one_shake(self):
        episodes = evidence_episodes()
        fit = fitted(self.domain, self.problem, episodes)
        self.assertEqual(fit.unexplained, 0)
        self.assertEqual(fit.counts["shake_success"], (55, 127))
        os_domain, os_problem = accepted(one_shake_doc())
        self.assertEqual(tables_key(self.domain, self.problem, episodes),
                         tables_key(os_domain, os_problem, episodes))

    def test_the_top_pair(self):
        evidence = rp.evidence_for(self.domain, self.problem, evidence_episodes())
        assert evidence is not None
        self.assertEqual(evidence.kind, rp.SPLIT)
        top = evidence.pairs[0]
        self.assertEqual((top.parameter, top.literal), ("shake_success", "wedged(door)"))
        self.assertEqual((top.k1, top.n1, top.k0, top.n0), (9, 58, 46, 69))
        self.assertEqual(round(top.score, 2), 15.52)
        self.assertAlmostEqual(top.score, rp.split_score(9, 58, 46, 69), places=12)
        self.assertLessEqual(len(evidence.pairs), rp.PAIRS)
        scores = [p.score for p in evidence.pairs]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(p.flagged for p in evidence.pairs))

    def test_the_hidden_prior_does_not_split_on_its_own_literal(self):
        pairs = rp.split_scores(self.domain, self.problem, evidence_episodes())
        self.assertNotIn(("jam_prior", "jammed(door)"),
                         [(p.parameter, p.literal) for p in pairs])

    def test_flagged_on_every_stream(self):
        for d in range(t8_data.STREAMS):
            pairs = rp.split_scores(self.domain, self.problem, t8_data.stream(d, 100))
            top = rp.flagged_pairs(pairs)
            self.assertTrue(top, d)
            self.assertEqual((top[0].parameter, top[0].literal),
                             ("shake_success", "wedged(door)"), d)

    def test_the_true_structure_has_nothing_large_on_any_stream(self):
        best = []
        for d in range(t8_data.STREAMS):
            pairs = rp.split_scores(DOMAIN, PROBLEM, t8_data.stream(d, 100))
            self.assertFalse(rp.flagged_pairs(pairs), d)
            self.assertIsNone(rp.evidence_for(DOMAIN, PROBLEM, t8_data.stream(d, 100)), d)
            best.append(pairs[0].score)
        # Measured: the largest is 0.8009 (stream 19, inspect_accuracy / at(A,handle_right)).
        self.assertEqual(round(max(best), 4), 0.8009)
        self.assertEqual(best.index(max(best)), 19)

    def test_the_renderings(self):
        evidence = rp.evidence_for(self.domain, self.problem, evidence_episodes())
        assert evidence is not None
        typed = json.loads(rp.render_evidence(evidence, rp.TYPED))
        prose = rp.render_evidence(evidence, rp.PROSE)
        self.assertEqual(typed["kind"], "split")
        self.assertEqual(typed["pairs"][0]["sites"],
                         [{"kind": "outcome", "skill": "ClearJam", "case": 0}])
        for p in typed["pairs"]:
            w, wo = p["with_literal"], p["without_literal"]
            self.assertIn(f"The parameter {p['parameter']} (used by ClearJam outcome case 0) "
                          f"succeeded in {w['successes']} of {w['trials']} trials when "
                          f"{p['literal']} held and in {wo['successes']} of {wo['trials']} "
                          f"trials when it did not.", prose)
            self.assertNotIn("score", p)
        self.assertNotIn("score", prose)
        log = rp.render_evidence(evidence, rp.PUBLIC_LOG)
        for word in ("wedged", "jammed", "shake_success", "score", "58", "trials"):
            self.assertNotIn(word, log)
        episodes = [int(line.split()[1]) for line in log.splitlines()
                    if line.startswith("episode")]
        self.assertEqual(episodes, sorted(episodes))
        self.assertLessEqual(len(episodes), 2 * rp.LOG_EPISODES)
        for line in log.splitlines():
            if line.startswith("  step "):
                self.assertEqual(line.endswith(rp.SPLIT_MARK), ": ClearJam(" in line, line)
        self.assertNotIn(rp.SPLIT_START_MARK, log)
        with self.assertRaises(ValueError):
            rp.render_evidence(evidence, "email")

    def test_the_public_log_takes_episodes_from_both_sides(self):
        episodes = evidence_episodes()
        checker = SampleChecker(self.domain, self.problem)
        sides: Dict[bool, List[int]] = {True: [], False: []}
        for ei, e in enumerate(episodes):
            held = {("wedged", ("door",)) in s.state for t in e.transitions
                    for s in checker.check_transition(t).samples
                    if s.parameter == "shake_success"}
            for side in held:
                if len(sides[side]) < rp.LOG_EPISODES:
                    sides[side].append(ei)
        self.assertEqual((len(sides[True]), len(sides[False])), (5, 5))
        self.assertNotEqual(set(sides[True]), set(sides[False]))
        evidence = rp.evidence_for(self.domain, self.problem, episodes)
        assert evidence is not None
        self.assertEqual([le.episode for le in evidence.log],
                         sorted(set(sides[True]) | set(sides[False])))
        for le in evidence.log:                 # every ClearJam call, whatever the hidden state
            steps = episodes[le.episode].transitions
            self.assertEqual(le.marked, tuple(i for i, t in enumerate(steps)
                                              if t.action.startswith("ClearJam(")))

    def test_split_score_edges(self):
        self.assertEqual(rp._ll(0, 0), 0.0)
        self.assertEqual(rp._ll(5, 5), 0.0)
        with self.assertRaises(ValueError):
            rp.split_score(1, 0, 1, 2)
        self.assertAlmostEqual(rp.split_score(5, 10, 5, 10), -0.5 * math.log(20), places=12)


class TestSyntheticSplits(unittest.TestCase):
    def test_observation_trials_split_on_the_post_state_and_priors_on_the_start(self):
        doc = tiny([{"literal": {"name": "a", "args": ["x"]}, "p": {"parameter": "pa"}},
                    {"literal": {"name": "b", "args": ["x"]}, "p": {"parameter": "pb"}}],
                   [{"name": "pa", "prior": BETA}, {"name": "pb", "prior": BETA},
                    {"name": "look_ok", "prior": BETA}], [FLIP])
        domain, problem = accepted(doc)

        def flip(pre, post, symbol):
            return Transition(pre, "Flip(x)", post, f"{{}} | sensor={symbol}")
        none, f = _state(), _state("f")
        episodes = [
            Episode(_state("a", "b"), (flip(none, f, "on"), flip(f, none, "off"))),
            Episode(_state("a"), (flip(none, f, "on"), flip(f, none, "on"))),
            Episode(_state("b"), ()), Episode(_state(), ()), Episode(_state("a", "b"), ()),
        ]
        self.assertEqual(fitted(domain, problem, episodes).unexplained, 0)
        pairs = {(p.parameter, p.literal): (p.k1, p.n1, p.k0, p.n0)
                 for p in rp.split_scores(domain, problem, episodes)}
        self.assertEqual(pairs, {
            ("look_ok", "f(x)"): (2, 2, 1, 2),        # post-state: f after both successes
            ("pa", "b(x)"): (2, 3, 1, 2),             # start: a in 2 of the 3 starts with b
            ("pb", "a(x)"): (2, 3, 1, 2),
        })
        sites = rp.parameter_sites(domain, problem)
        self.assertEqual(sites["look_ok"], (rp.Site("observation", "Flip", "sensor", 0),))
        self.assertEqual(sites["pb"], (rp.Site("hidden_prior", "", "", 1),))

    def test_goal_state_and_not_applicable_in_every_arm(self):
        goal = frozenset({("at", ("A", "goal")), ("at", ("B", "goal"))})
        handle = frozenset({("at", ("A", "handle_left"))})
        obs = "at(A,handle_left) | status=ok indicator=shows_free"
        episodes = [Episode(frozenset(), (
            Transition(goal, "Goto(A,handle_left)", goal, "x"),
            Transition(handle, "Inspect(A,door)", handle, obs)))]
        conditions, log = rp.impossible_steps(DOMAIN, PROBLEM, episodes)
        self.assertEqual([(c.skill, c.reason) for c in conditions],
                         [("Goto", "goal_state"), ("Inspect", "not_applicable")])
        evidence = rp.Evidence(rp.IMPOSSIBLE_STEPS, conditions, (), log)
        typed = json.loads(rp.render_evidence(evidence, rp.TYPED))
        self.assertEqual([c["examples"][0]["reason"] for c in typed["conditions"]],
                         ["goal_state", "not_applicable"])
        prose = rp.render_evidence(evidence, rp.PROSE)
        self.assertIn("1 recorded transitions of Goto start in a state the model treats as an "
                      "absorbing goal", prose)
        self.assertIn("the model does not allow this call in the state before it", prose)
        public = rp.render_evidence(evidence, rp.PUBLIC_LOG)
        self.assertEqual(public.count(rp.IMPOSSIBLE_MARK), 2)
        for word in ("goal_state", "not_applicable", "absorbing", "allow"):
            self.assertNotIn(word, public)


# ── decision 5: the requests ────────────────────────────────────────────────────────────────
class TestRequests(unittest.TestCase):
    def request(self, history: str = "") -> rp.RepairRequest:
        return rp.RepairRequest(rp.REPAIR_INSTRUCTIONS, "IFACE", "MODEL", rp.TYPED, "EVID",
                                "FIT", history)

    def test_messages(self):
        [message] = rp.repair_messages_of(self.request())
        self.assertEqual(message["role"], "user")
        self.assertEqual(message["content"], "\n\n".join([
            rp.REPAIR_INSTRUCTIONS, "INTERFACE\nIFACE", "CURRENT MODEL\nMODEL", "FIT REPORT\nFIT",
            "EVIDENCE\nEVID"]))
        [message] = rp.repair_messages_of(rp.RepairReviseRequest(self.request("H"), "PREV",
                                                                 "PROBS"))
        self.assertTrue(message["content"].endswith(
            "EVIDENCE\nEVID\n\nHISTORY\nH\n\nYOUR PREVIOUS ANSWER\nPREV\n\nPROBLEMS\nPROBS"))

    def test_keys_and_hash(self):
        r = self.request()
        data = json.loads(r.key())
        self.assertEqual(data["kind"], "repair")
        self.assertEqual(r.key(), self.request().key())
        self.assertNotEqual(r.key(), self.request("H").key())
        revise = rp.RepairReviseRequest(r, "a", "p")
        self.assertEqual(json.loads(revise.key())["kind"], "repair_revise")
        self.assertEqual(rp.repair_prompt_hash(r),
                         hashlib.sha256(r.key().encode("utf-8")).hexdigest())

    def test_the_recorded_writer_replays_repair_requests(self):
        r = self.request()
        revise = rp.RepairReviseRequest(r, "a", "p")
        writer = RecordedWriter.of({(r, 1): "one", (revise, 1): "two"})
        self.assertEqual(writer.complete(r, 1), "one")
        self.assertEqual(writer.complete(revise, 1), "two")

    def test_fit_report(self):
        domain, problem = accepted(no_wedge())
        text = rp.fit_report_text(fitted(domain, problem, evidence_episodes()))
        self.assertEqual(text.splitlines(), [
            "jam_prior: no flags", "pull_success: no flags", "shake_success: no flags",
            "inspect_accuracy: no flags"])
        empty = rp.fit_report_text(fitted(domain, problem, ()))
        self.assertEqual(empty.splitlines()[0], "jam_prior: no_data")
        flagged = rp.fit_report_text(fitted(domain, problem, evidence_episodes()[:1]))
        self.assertIn("jam_prior: boundary", flagged.splitlines())

    def test_feedback_text(self):
        text = rp.repair_feedback_text([f"p{i}" for i in range(15)])
        self.assertIn("- p11\n- ... and 3 more", text)
        self.assertNotIn("p12", text)
        self.assertTrue(text.endswith('{"diagnosis": [...], "patch": [...]}.'))

    def test_history_text(self):
        text = rp.history_text([
            rp.HistoryEntry(1, ("a", "b"), rp.COMMITTED, rp.Numbers(3, 0, -10.0, -5.25, 0.5)),
            rp.HistoryEntry(2, (), rp.INVALID)])
        self.assertEqual(text, "Round 1: committed. Diagnosis: a b\nHeld-out data: unexplained "
                               "3 -> 0, log-likelihood -10.000 -> -5.250, penalty 0.500\n"
                               "Round 2: invalid. Diagnosis: (none)")
        self.assertEqual(rp.history_text([]), "")

    def test_patch_summary(self):
        self.assertEqual(rp.patch_summary(patch_a()["patch"]),
                         (("CooperateOpen", "ClearJam"), (), ()))
        self.assertEqual(rp.patch_summary(patch_b()["patch"]),
                         (("ClearJam",), ("wedged_shake_success",), ()))
        ops = [{"op": "set_hidden_prior", "hidden_prior": []},
               {"op": "replace_skill", "skill": "Goto", "body": {}},
               {"op": "remove_parameter", "name": "p"},
               {"op": "replace_skill", "skill": "Goto", "body": {}},
               {"op": "add_parameter", "name": "q", "prior": {}},
               {"op": "remove_parameter", "name": "p"},
               {"op": "no_such_op"}]
        self.assertEqual(rp.patch_summary(ops),
                         (("the hidden prior", "Goto"), ("q",), ("p",)))
        self.assertEqual(rp.patch_summary([]), ((), (), ()))

    def test_history_text_v2(self):
        n = rp.Numbers(3, 0, -10.0, -5.25, 0.5)
        text = rp.history_text_v2([
            rp.HistoryEntry(1, ("a", "b"), rp.COMMITTED, n, ("ClearJam",), ("p",), ()),
            rp.HistoryEntry(2, ("c",), rp.ROLLED_BACK, rp.Numbers(0, 2, -5.25, -9.0, 0.0),
                            ("Goto", "the hidden prior"), (), ("p", "q")),
            rp.HistoryEntry(3, (), rp.INVALID),
            rp.HistoryEntry(4, ("d",), rp.EMPTY)])
        self.assertEqual(text.split("\n"), [
            "Round 1: ACCEPTED and now part of the CURRENT MODEL. It replaced: ClearJam; added: "
            "p; removed: nothing. Diagnosis: a b",
            "Held-out data: unexplained 3 -> 0, log-likelihood -10.000 -> -5.250, penalty 0.500",
            "Round 2: REJECTED by held-out data and undone. It replaced: Goto, the hidden prior; "
            "added: nothing; removed: p, q. Diagnosis: c",
            "Held-out data: unexplained 0 -> 2, log-likelihood -5.250 -> -9.000, penalty 0.000",
            "Do not send this patch again.",
            "Round 3: INVALID, not applied. Diagnosis: (none)",
            "Round 4: no change proposed. Diagnosis: d"])
        self.assertEqual(rp.history_text_v2([]), "")
        with self.assertRaises(ValueError):
            rp.history_text_v2([rp.HistoryEntry(1, (), "other")])
        # v1 ignores the operation summary.
        self.assertEqual(rp.history_text([rp.HistoryEntry(3, (), rp.INVALID, None, ("X",))]),
                         "Round 3: invalid. Diagnosis: (none)")

    def test_the_stamp(self):
        s = rp.repair_stamp(LABEL, MODEL, 3, rp.PUBLIC_LOG, 2, "ab" * 32)
        self.assertEqual(str(s.version),
                         "coopgrid-wedge-po-rep-gemma4-31b-cloud-s03-public_log-r2.r0")
        self.assertEqual(s.source, "repaired by gemma4:31b-cloud, sample 3, arm public_log, "
                                   "round 2, prompt abababababab")


# ── decision 6: held-out likelihood and the commit rule ─────────────────────────────────────
class TestHeldOut(unittest.TestCase):
    def test_a_hand_computed_micro_case(self):
        """The true model with its own values: start not jammed (1 - 1/2), Inspect from the hall
        reads shows_free with 17/20, an unknown action counts EPSILON."""
        start = frozenset()
        inspect = Transition(start, "Inspect(A,door)", start,
                             observation_text(frozenset(), ("ok", "shows_free"),
                                              ("status", "indicator")))
        unknown = Transition(start, "Fly(A)", start, "{} | status=none indicator=none")
        h = rp.held_out(DOMAIN, PROBLEM, [Episode(start, (inspect, unknown))])
        self.assertEqual((h.unexplained, h.transitions), (1, 2))
        self.assertAlmostEqual(h.log_likelihood,
                               math.log(0.5) + math.log(17 / 20) + math.log(rp.EPSILON),
                               places=12)
        bad = rp.held_out(DOMAIN, PROBLEM, [Episode(frozenset({("open", ("door",))}), ())])
        self.assertEqual(bad, rp.HeldOut(1, math.log(rp.EPSILON), 0))

    def test_each_step_is_the_reference_evaluators_probability(self):
        """Every explained transition's term is ln of `ReferenceModel.step`'s joint probability
        of (post, observation), under the fitted values (patch A: Bernoulli outcomes, noisy
        readings)."""
        _, domain, problem = patched(no_wedge(), patch_a())
        fit = fitted(domain, problem, evidence_episodes())
        checker = SampleChecker(fit.domain, problem)
        ref = checker.ref
        seen = 0
        for e in evidence_episodes():
            for t in e.transitions:
                checked = checker.check_transition(t)
                self.assertIsNone(checked.kind)
                assert checked.symbols is not None
                joint = ref.step(t.pre, checker.actions[t.action])
                p = joint[(t.post, (ref.visible(t.post), checked.symbols))]
                term = rp._transition_log(checker, t)
                assert term is not None
                self.assertAlmostEqual(term, math.log(p), places=12)
                seen += 1
        self.assertEqual(seen, sum(len(e.transitions) for e in evidence_episodes()))

    def test_same_post_state_from_two_labels_and_a_start_of_weight_zero(self):
        doc = tiny([{"literal": {"name": "a", "args": ["x"]}, "p": {"value": "1/2"}}],
                   [{"name": "pp", "prior": BETA, "value": "1/3"}], [POKE])
        domain, problem = accepted(doc)
        # The IR refuses a hidden prior of 0 or 1; force one to reach the weight-0 branch.
        object.__setattr__(problem.hidden_prior[0], "p", Fraction(1))
        quiet = "{} | sensor=none"
        a, af = _state("a"), _state("a", "f")
        h = rp.held_out(domain, problem, [
            Episode(a, (Transition(a, "Poke(x)", af, quiet),      # hit: 1/3
                        Transition(af, "Poke(x)", af, quiet))),   # hit or miss: 1/3 + 2/3
            Episode(_state(), ()),                                 # weight 0
        ])
        self.assertEqual((h.unexplained, h.transitions), (1, 2))
        self.assertAlmostEqual(h.log_likelihood, math.log(1 / 3) + math.log(1e-6),
                               places=12)

    def test_unexplained_agrees_with_the_fitter(self):
        domain, problem = accepted(no_wedge())
        fit = fitted(domain, problem, evidence_episodes())
        h = rp.held_out(fit.domain, problem, evidence_episodes())
        self.assertEqual(h.unexplained, fit.unexplained)
        self.assertEqual(h.transitions,
                         sum(len(e.transitions) for e in evidence_episodes()))

    def test_commit_rule(self):
        old = rp.HeldOut(2, -100.0, 100)
        self.assertTrue(rp.commit(old, rp.HeldOut(2, -99.0, 100), 4, 4, 100))
        self.assertFalse(rp.commit(old, rp.HeldOut(2, -100.0, 100), 4, 4, 100))
        self.assertFalse(rp.commit(old, rp.HeldOut(3, -10.0, 100), 4, 4, 100))
        pen = 0.5 * math.log(100)
        zero = rp.HeldOut(2, 0.0, 100)
        self.assertFalse(rp.commit(zero, rp.HeldOut(2, pen, 100), 4, 5, 100))
        self.assertTrue(rp.commit(zero, rp.HeldOut(2, pen + 1e-9, 100), 4, 5, 100))
        self.assertFalse(rp.commit(zero, rp.HeldOut(2, 2 * pen, 100), 4, 6, 100))
        self.assertTrue(rp.commit(old, rp.HeldOut(1, -99.5, 100), 5, 4, 100))
        self.assertEqual(rp.penalty(5, 4, 100), 0.0)


class TestCommitOnData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.held = held_out_episodes()
        cls.n = sum(len(e.transitions) for e in cls.held)

    def numbers(self, domain, problem):
        fit = fitted(domain, problem, evidence_episodes())
        return rp.held_out(fit.domain, problem, self.held), len(domain.parameters)

    def decide(self, old_doc, new_doc) -> Tuple[bool, rp.HeldOut, rp.HeldOut]:
        old, k_old = self.numbers(*accepted(old_doc))
        new, k_new = self.numbers(*accepted(new_doc))
        return rp.commit(old, new, k_old, k_new, self.n), old, new

    def test_held_out_size(self):
        self.assertEqual(self.n, 8386)

    def test_patch_a_commits_against_no_wedge(self):
        a_doc, _, _ = patched(no_wedge(), patch_a())
        ok, old, new = self.decide(no_wedge(), a_doc)
        self.assertTrue(ok)
        self.assertEqual((old.unexplained, new.unexplained), (66, 0))

    def test_patch_b_commits_against_one_shake(self):
        b_doc, _, _ = patched(one_shake_doc(), patch_b())
        ok, old, new = self.decide(one_shake_doc(), b_doc)
        self.assertTrue(ok)
        self.assertGreater(new.log_likelihood - old.log_likelihood,
                           10 * rp.penalty(4, 5, self.n))

    def test_a_useless_parameter_is_rolled_back_by_the_penalty(self):
        u_doc, _, _ = patched(true_doc(), patch_useless())
        ok, old, new = self.decide(true_doc(), u_doc)
        gain = new.log_likelihood - old.log_likelihood
        self.assertFalse(ok)
        self.assertGreater(gain, 0)                                   # it is the penalty
        self.assertLess(gain, rp.penalty(5, 6, self.n))
        self.assertEqual(round(gain, 3), 0.722)

    def test_a_patch_that_makes_something_unexplained_is_rolled_back(self):
        ok, old, new = self.decide(true_doc(), no_wedge())
        self.assertFalse(ok)
        self.assertGreater(new.unexplained, old.unexplained)


# ── the loop ────────────────────────────────────────────────────────────────────────────────
class TestLoop(unittest.TestCase):
    def test_a_then_b(self):
        result, writer = run([A, B])
        self.assertEqual([r.verdict for r in result.rounds], [rp.COMMITTED, rp.COMMITTED])
        self.assertEqual([r.evidence_kind for r in result.rounds],
                         [rp.IMPOSSIBLE_STEPS, rp.SPLIT])
        self.assertEqual(result.stop, rp.NO_EVIDENCE)
        self.assertEqual(len(writer.calls), 2)
        self.assertEqual({s for _, s in writer.calls}, {3})
        episodes = evidence_episodes()
        self.assertEqual(tables_key(result.domain, result.problem, episodes),
                         tables_key(DOMAIN, PROBLEM, episodes))
        self.assertEqual(result.committed, 2)
        second = writer.calls[1][0]
        self.assertIn("Round 1: committed.", second.history)
        self.assertIn("Held-out data: unexplained 66 -> 0", second.history)
        self.assertEqual(second.model, json.dumps(patched(no_wedge(), patch_a())[0], indent=1))
        self.assertEqual(str(result.domain.model_version),
                         f"{LABEL}-rep-gemma4-31b-cloud-s03-typed-r2.r0")
        self.assertEqual(result.stamps[1].source,
                         f"repaired by {MODEL}, sample 3, arm typed, round 2, prompt "
                         f"{result.rounds[1].prompt_hash[:12]}")
        for r, (request, _) in zip(result.rounds, writer.calls):
            self.assertEqual(r.request_key, request.key())
            self.assertEqual(r.prompt_hash, rp.repair_prompt_hash(request))

    def test_prompt_v2_in_the_loop(self):
        """v2: its instructions, six rounds by default, and the history names what each decided
        round touched; the default prompt is v2."""
        result, writer = run([A] * 6, prompt="v2")
        self.assertEqual([r.verdict for r in result.rounds],
                         [rp.COMMITTED] + [rp.ROLLED_BACK] * 5)
        self.assertEqual(result.stop, rp.ROUNDS_SPENT)
        self.assertEqual(len(writer.calls), 6)
        requests = [request for request, _ in writer.calls]
        self.assertTrue(all(r.instructions == rp.REPAIR_INSTRUCTIONS_V2 for r in requests))
        self.assertEqual(requests[0].history, "")
        touched = "It replaced: CooperateOpen, ClearJam; added: nothing; removed: nothing."
        lines = requests[2].history.split("\n")
        self.assertEqual(lines[0], "Round 1: ACCEPTED and now part of the CURRENT MODEL. "
                                   f"{touched} Diagnosis: {patch_a()['diagnosis'][0]}")
        self.assertTrue(lines[1].startswith("Held-out data: unexplained 66 -> 0"))
        self.assertEqual(lines[2], "Round 2: REJECTED by held-out data and undone. "
                                   f"{touched} Diagnosis: {patch_a()['diagnosis'][0]}")
        self.assertEqual(lines[4], "Do not send this patch again.")
        self.assertEqual(len(lines), 5)
        # The same answers under v1: four rounds, the v1 wording.
        result, writer = run([A] * 4)
        self.assertEqual(len(result.rounds), 4)
        self.assertTrue(all(r.instructions == rp.REPAIR_INSTRUCTIONS for r, _ in writer.calls))
        self.assertIn("Round 2: rolled_back. Diagnosis:", writer.calls[2][0].history)
        # The default is the newest version.
        doc = no_wedge()
        domain, problem = accepted(doc)
        writer = ScriptedWriter([A] * 6)
        result = rp.repair(writer, domain, problem, doc, arm=rp.TYPED, sample=3, model=MODEL,
                           domain_label=LABEL, interface=INTERFACE,
                           evidence_episodes=evidence_episodes(),
                           held_out_episodes=held_out_episodes())
        self.assertEqual(len(result.rounds), 6)
        self.assertEqual(writer.calls[0][0].instructions, rp.REPAIR_INSTRUCTIONS_V2)
        with self.assertRaises(ValueError):
            run([A], prompt="v9")

    def test_replay_is_deterministic(self):
        first, writer = run([A, B])
        again, _ = run([A, B])
        self.assertEqual(first, again)
        replayed, _ = run([], writer=RecordedWriter.of(writer.recorded))
        self.assertEqual(first, replayed)

    def test_arms_differ_only_in_the_evidence(self):
        keys = {}
        for arm in rp.ARMS:
            result, writer = run([EMPTY], arm=arm, rounds=1)
            request = writer.calls[0][0]
            keys[arm] = request
        typed = keys[rp.TYPED]
        for arm, request in keys.items():
            self.assertEqual((request.instructions, request.interface, request.model,
                              request.fit_report, request.history),
                             (typed.instructions, typed.interface, typed.model,
                              typed.fit_report, typed.history))
            self.assertEqual(request.arm, arm)
        self.assertEqual(len({r.evidence for r in keys.values()}), 3)

    def test_invalid_then_valid_revise(self):
        result, writer = run(["no JSON here", A], rounds=1)
        [r] = result.rounds
        self.assertEqual(r.verdict, rp.COMMITTED)
        self.assertEqual(len(r.answers), 2)
        self.assertEqual(r.problems[1], ())
        self.assertTrue(r.problems[0][0].startswith("the reply is not valid JSON"))
        revise = writer.calls[1][0]
        self.assertIsInstance(revise, rp.RepairReviseRequest)
        self.assertEqual(revise.request, writer.calls[0][0])
        self.assertEqual(revise.problems, rp.repair_feedback_text(list(r.problems[0])))
        self.assertEqual(result.stop, rp.ROUNDS_SPENT)

    def test_invalid_twice_spends_the_round(self):
        bad = json.dumps({"diagnosis": ["x"], "patch": [{"op": "drop_skill"}]})
        result, writer = run([bad, bad, A], rounds=2)
        self.assertEqual([r.verdict for r in result.rounds], [rp.INVALID, rp.COMMITTED])
        self.assertEqual(len(result.rounds[0].answers), 2)
        self.assertIsNone(result.rounds[0].numbers)
        self.assertIn("Round 1: invalid. Diagnosis: x", writer.calls[2][0].history)

    def test_an_empty_patch(self):
        result, _ = run([EMPTY], rounds=1)
        [r] = result.rounds
        self.assertEqual(r.verdict, rp.EMPTY)
        self.assertEqual(result.document, no_wedge())
        self.assertEqual(result.domain.model_version, accepted(no_wedge())[0].model_version)

    def test_only_patch_a_ends_at_one_shake(self):
        result, writer = run([A, A, A, A])
        self.assertEqual([r.verdict for r in result.rounds],
                         [rp.COMMITTED, rp.ROLLED_BACK, rp.ROLLED_BACK, rp.ROLLED_BACK])
        self.assertEqual(result.stop, rp.ROUNDS_SPENT)
        episodes = evidence_episodes()
        os_domain, os_problem = accepted(one_shake_doc())
        self.assertEqual(tables_key(result.domain, result.problem, episodes),
                         tables_key(os_domain, os_problem, episodes))
        rolled = result.rounds[1].numbers
        assert rolled is not None
        self.assertEqual(rolled.ll_old, rolled.ll_new)
        # `repaired` on the evidence episodes here; on the pool in `TestPool`.
        verdict = rp.repaired(result.domain, result.problem, episodes)
        self.assertEqual(verdict["unexplained"], 0)
        self.assertFalse(verdict["repaired"])
        self.assertEqual(verdict["flagged"][0]["literal"], "wedged(door)")

    def test_a_rolled_back_round_keeps_the_current_model(self):
        """Round 1: a valid useless patch, rolled back by the penalty (gain above 1/2 ln 2,
        below 1/2 ln n); round 2: patch B commits on top of the OLD model."""
        a_doc = patched(no_wedge(), patch_a())[0]
        useless = json.dumps(patch_useless_inspect(a_doc))
        result, writer = run([useless, B], start=a_doc)
        first, second = result.rounds
        self.assertEqual((first.verdict, second.verdict), (rp.ROLLED_BACK, rp.COMMITTED))
        n1 = first.numbers
        assert n1 is not None
        gain = n1.ll_new - n1.ll_old
        self.assertGreater(gain, 0.5 * math.log(2))
        self.assertLess(gain, n1.penalty)
        self.assertEqual(round(gain, 3), 0.526)
        self.assertEqual(n1.penalty, 0.5 * math.log(8386))
        req1, req2 = writer.calls[0][0], writer.calls[1][0]
        self.assertEqual(req2.model, req1.model)                 # the current model stayed
        self.assertEqual(req2.model, render(a_doc))
        n2 = second.numbers
        assert n2 is not None
        self.assertEqual((n2.u_old, n2.ll_old), (n1.u_old, n1.ll_old))
        self.assertEqual(len(result.domain.parameters), 5)
        self.assertNotIn("extra_accuracy", render(result.document))
        episodes = evidence_episodes()
        self.assertEqual(tables_key(result.domain, result.problem, episodes),
                         tables_key(DOMAIN, PROBLEM, episodes))
        self.assertEqual(result.stop, rp.NO_EVIDENCE)

    def test_an_ir_refusal_in_the_loop(self):
        bad = json.dumps(ir_disagreeing_patch())
        result, writer = run([bad, bad], rounds=1)
        [r] = result.rounds
        self.assertEqual(r.verdict, rp.INVALID)
        self.assertTrue(r.disagreement)
        self.assertEqual([len(p) for p in r.problems], [1, 1])
        self.assertIn("compares different types", r.problems[0][0])
        self.assertEqual(len(writer.calls), 2)
        self.assertIsInstance(writer.calls[1][0], rp.RepairReviseRequest)

    def test_malformed_answers_in_the_loop(self):
        result, _ = run(["[1, 2]", '"a string"', "no json", "{\"patch\": 3}"], rounds=2)
        self.assertEqual([r.verdict for r in result.rounds], [rp.INVALID, rp.INVALID])
        self.assertEqual(result.document, no_wedge())

    def test_the_stop_reason_after_the_last_round(self):
        result, _ = run([A], rounds=1)
        self.assertEqual(result.stop, rp.ROUNDS_SPENT)            # kind-2 evidence is left
        result, writer = run([A, B], rounds=2)
        self.assertEqual(result.stop, rp.NO_EVIDENCE)
        self.assertEqual(len(writer.calls), 2)

    def test_the_public_log_request_leaks_no_count_and_no_hidden_literal(self):
        result, writer = run([A, B], arm=rp.PUBLIC_LOG)
        self.assertEqual([r.verdict for r in result.rounds], [rp.COMMITTED, rp.COMMITTED])
        counts = set()
        for doc in (no_wedge(), patched(no_wedge(), patch_a())[0]):
            fit = fitted(*accepted(doc), evidence_episodes())
            counts |= {f"{k}/{n}" for k, n in fit.counts.values()}
        self.assertIn("55/100", counts)
        for request, _ in writer.calls:
            [message] = rp.repair_messages_of(request)
            text = message["content"]
            for count in counts:
                self.assertNotIn(count, text)
            for literal in ("jammed(door)", "wedged(door)"):
                self.assertNotIn(literal, text)

    def test_stops_when_there_is_no_evidence(self):
        result, writer = run([], start=true_doc())
        self.assertEqual((result.rounds, result.stop), ((), rp.NO_EVIDENCE))
        self.assertEqual(writer.calls, [])

    def test_an_unknown_arm(self):
        with self.assertRaises(ValueError):
            run([], arm="email")


# ── the pool (10,000 episodes; the T9 tests' cache) ─────────────────────────────────────────
# ── the precondition guard, prompt v3 (ADR T10, Amendment 6; S6) ────────────────────────────
GUARD_LIT = "at(partner, handle_right)"


def removing(skill: str = "CooperateOpen", positive: bool = True, index: int = 1,
             replace: Any = None) -> Dict[str, Any]:
    """Patch A with one precondition literal of `skill` (index `index`) dropped from its body,
    or replaced by `replace`."""
    answer = patch_a()
    op = next((o for o in answer["patch"] if o.get("skill") == skill), None)
    if op is None:
        op = {"op": "replace_skill", "skill": skill, "body": body(true_doc(), skill)}
        answer["patch"].append(op)
    key = "preconditions" if positive else "negative_preconditions"
    if replace is None:
        del op["body"][key][index]
    else:
        op["body"][key][index] = replace
    return answer


def _new_domain(answer: Mapping[str, Any]):
    checked = rp.check_patch_answer(json.dumps(answer), no_wedge(), STAMP, INTERFACE)
    assert not checked.problems and checked.domain is not None, checked.problems
    return checked.domain


def _at(*pairs: Tuple[str, str]):
    return frozenset(("at", p) for p in pairs)


def _episode(action: str, pre) -> Episode:
    return Episode(pre, (Transition(pre, action, pre, "x"),))


#: The call of CooperateOpen with A at the left handle and B at the right one (no witness of
#: any removed literal) and with B elsewhere (a witness of `at(partner, handle_right)`).
CO_BOTH = _episode("CooperateOpen(A,door,B)", _at(("A", "handle_left"), ("B", "handle_right")))
CO_ONLY_A = _episode("CooperateOpen(A,door,B)", _at(("A", "handle_left"), ("B", "goal")))


def guard_line(positive: bool, skill: str, literal: str) -> str:
    return (rp.GUARD_POSITIVE if positive else rp.GUARD_NEGATIVE).format(S=skill, L=literal)


class TestPreconditionGuard(unittest.TestCase):
    """The pure guard on micro data (S6, item 9)."""

    def guard(self, answer: Mapping[str, Any], witnesses: Any = ()):
        domain, problem = accepted(no_wedge())
        return rp.precondition_guard(domain, problem, _new_domain(answer), witnesses)

    def test_the_sentences_are_the_amendments(self):
        self.assertEqual(
            guard_line(True, "S", "L"),
            "skill S: the patch removes the precondition L, and the data hold no call of S made "
            "while L was false. A precondition may be removed only when the data show the call "
            "made without it. Keep L.")
        self.assertEqual(
            guard_line(False, "S", "L"),
            "skill S: the patch removes the negative precondition L, and the data hold no call "
            "of S made while L was true. A negative precondition may be removed only when the "
            "data show the call made while it was true. Keep it.")

    def test_a_positive_literal_without_and_with_a_witness(self):
        self.assertEqual(self.guard(removing(), [CO_BOTH]),
                         (guard_line(True, "CooperateOpen", GUARD_LIT),))
        self.assertEqual(self.guard(removing(), []),
                         (guard_line(True, "CooperateOpen", GUARD_LIT),))
        self.assertEqual(self.guard(removing(), [CO_BOTH, CO_ONLY_A]), ())

    def test_a_negative_literal_without_and_with_a_witness(self):
        answer = removing("CooperateOpen", positive=False, index=0)
        line = guard_line(False, "CooperateOpen", "open(door)")
        self.assertEqual(self.guard(answer, [CO_BOTH]), (line,))
        opened = _episode("CooperateOpen(A,door,B)",
                          _at(("A", "handle_left"), ("B", "handle_right"))
                          | {("open", ("door",))})
        self.assertEqual(self.guard(answer, [CO_BOTH, opened]), ())

    def test_a_wildcard_literal(self):
        """Goto's `at(*, place)`: B at the target place is a witness; B elsewhere is not."""
        answer = removing("Goto", positive=False, index=0)
        line = guard_line(False, "Goto", "at(*, place)")
        elsewhere = _episode("Goto(A,handle_right)", _at(("B", "handle_left")))
        there = _episode("Goto(A,handle_right)", _at(("B", "handle_right")))
        self.assertEqual(self.guard(answer, [elsewhere]), (line,))
        self.assertEqual(self.guard(answer, [elsewhere, there]), ())

    def test_a_changed_literal_is_removed(self):
        changed = removing(replace={"name": "at", "args": ["partner", "goal"]})
        self.assertEqual(self.guard(changed, [CO_BOTH]),
                         (guard_line(True, "CooperateOpen", GUARD_LIT),))
        self.assertEqual(self.guard(changed, [CO_ONLY_A]), ())

    def test_an_omitted_field(self):
        """Without `negative_preconditions` (the checks accept it) every negative literal is
        removed. Without `preconditions` the checks already refuse the body (a missing key), so
        the guard never sees it through a patch; on the IR it removes every positive literal."""
        answer = patch_a()
        del answer["patch"][0]["body"]["negative_preconditions"]
        self.assertEqual(self.guard(answer), (guard_line(False, "CooperateOpen", "open(door)"),))
        omitted = patch_a()
        del omitted["patch"][0]["body"]["preconditions"]
        checked = rp.check_patch_answer(json.dumps(omitted), no_wedge(), STAMP, INTERFACE)
        self.assertEqual(checked.problems, ("skill: missing keys ['preconditions'], unknown "
                                            "keys []",))
        domain, problem = accepted(no_wedge())
        skills = tuple(dataclasses.replace(k, preconditions=())
                       if str(k.name) == "CooperateOpen" else k for k in domain.skills)
        self.assertEqual(
            rp.precondition_guard(domain, problem, dataclasses.replace(domain, skills=skills),
                                  ()),
            (guard_line(True, "CooperateOpen", "at(agent, handle_left)"),
             guard_line(True, "CooperateOpen", GUARD_LIT)))

    def test_a_literal_re_added_by_a_second_replace_skill(self):
        answer = removing()
        answer["patch"].append({"op": "replace_skill", "skill": "CooperateOpen",
                                "body": body(true_doc(), "CooperateOpen")})
        self.assertEqual(self.guard(answer), ())

    def test_a_witness_only_in_the_held_out_part(self):
        domain, problem = accepted(no_wedge())
        new = _new_domain(removing())
        evidence = (CO_BOTH,)
        held = (CO_ONLY_A,)
        self.assertEqual(rp.precondition_guard(domain, problem, new, evidence),
                         (guard_line(True, "CooperateOpen", GUARD_LIT),))
        self.assertEqual(rp.precondition_guard(domain, problem, new,
                                               rp.recorded_calls(evidence + held)), ())

    def test_two_removed_literals_in_order(self):
        answer = removing()
        del answer["patch"][0]["body"]["preconditions"][0]
        answer["patch"][0]["body"]["negative_preconditions"] = []
        goto = removing("Goto", positive=True, index=0)["patch"][-1]
        answer["patch"].insert(0, goto)                  # Goto replaced first in the patch
        self.assertEqual(self.guard(answer, [CO_BOTH]), (
            guard_line(True, "Goto", "handle(place)"),
            guard_line(True, "CooperateOpen", "at(agent, handle_left)"),
            guard_line(True, "CooperateOpen", GUARD_LIT),
            guard_line(False, "CooperateOpen", "open(door)")))
        self.assertEqual([str(s.name) for s in accepted(no_wedge())[0].skills][:3],
                         ["Goto", "Enter", "CooperateOpen"])

    def test_a_duplicate_literal_is_listed_once(self):
        domain, problem = accepted(no_wedge())
        skills = tuple(dataclasses.replace(k, preconditions=k.preconditions
                                           + k.preconditions[1:])
                       if str(k.name) == "CooperateOpen" else k for k in domain.skills)
        old = dataclasses.replace(domain, skills=skills)
        new = _new_domain(removing())
        self.assertEqual([str(lit) for _, lit, _ in rp.removed_preconditions(old, new)],
                         [GUARD_LIT])
        self.assertEqual(rp.precondition_guard(old, problem, new, ()),
                         (guard_line(True, "CooperateOpen", GUARD_LIT),))

    def test_untouched_skills_give_nothing(self):
        self.assertEqual(self.guard(patch_a()), ())
        self.assertEqual(rp.removed_preconditions(accepted(no_wedge())[0],
                                                  _new_domain(patch_a())), ())
        a_doc, a_domain, a_problem = patched(no_wedge(), patch_a())
        b = rp.check_patch_answer(B, a_doc, STAMP, INTERFACE)
        self.assertEqual(rp.precondition_guard(a_domain, a_problem, b.domain, ()), ())

    def test_the_real_data_hold_no_witness(self):
        """Every precondition literal of the control model, removed alone, gets its line on
        the test's evidence and held-out data (the data are made by calls the true model
        allows)."""
        domain, problem = accepted(no_wedge())
        calls = rp.recorded_calls(evidence_episodes() + held_out_episodes())
        self.assertEqual(sorted(calls.by_skill),
                         sorted(str(s.name) for s in domain.skills))
        for skill in domain.skills:
            for positive, lits in ((True, skill.preconditions),
                                   (False, skill.negative_preconditions)):
                for i, lit in enumerate(lits):
                    key = "preconditions" if positive else "negative_preconditions"
                    smaller = dataclasses.replace(skill, **{key: lits[:i] + lits[i + 1:]})
                    new = dataclasses.replace(domain, skills=tuple(
                        smaller if k is skill else k for k in domain.skills))
                    self.assertEqual(rp.precondition_guard(domain, problem, new, calls),
                                     (guard_line(positive, str(skill.name), str(lit)),))


R = json.dumps(removing())


class TestPromptV3(unittest.TestCase):
    """The loop under v3 with recorded writers (S6, item 10)."""

    def test_a_removal_without_a_witness_is_revised(self):
        result, writer = run([R, A, B], prompt="v3")
        first = result.rounds[0]
        line = guard_line(True, "CooperateOpen", GUARD_LIT)
        self.assertEqual(first.answers, (R, A))
        self.assertEqual(first.problems, ((line,), ()))
        revise = writer.calls[1][0]
        self.assertIsInstance(revise, rp.RepairReviseRequest)
        self.assertEqual(revise.problems, rp.repair_feedback_text([line]))
        self.assertIn(rp.PROBLEMS_HEADING + "\n" + rp.repair_feedback_text([line]),
                      rp.repair_messages_of(revise)[-1]["content"])
        reference, _ = run([A, B], prompt="v2")             # the unchanged commit rule
        self.assertEqual((first.verdict, first.numbers),
                         (reference.rounds[0].verdict, reference.rounds[0].numbers))
        self.assertEqual(result.document, reference.document)

    def test_two_removals_are_invalid(self):
        result, writer = run([R, R, EMPTY], prompt="v3", rounds=2)
        first = result.rounds[0]
        self.assertEqual(first.verdict, rp.INVALID)
        self.assertIsNone(first.numbers)
        self.assertEqual(result.document, no_wedge())          # the model unchanged
        second = writer.calls[2][0]
        self.assertEqual(second.history,
                         "Round 1: INVALID, not applied. Diagnosis: "
                         + " ".join(patch_a()["diagnosis"]))

    def test_a_removal_with_a_witness_is_applied(self):
        doc = no_wedge()
        domain, problem = accepted(doc)
        writer = ScriptedWriter([R])
        result = rp.repair(writer, domain, problem, doc, arm=rp.TYPED, sample=3, model=MODEL,
                           domain_label=LABEL, interface=INTERFACE,
                           evidence_episodes=evidence_episodes(),
                           held_out_episodes=held_out_episodes() + (CO_ONLY_A,),
                           prompt="v3", rounds=1)
        first = result.rounds[0]
        self.assertEqual((first.answers, first.problems), ((R,), ((),)))
        self.assertIn(first.verdict, (rp.COMMITTED, rp.ROLLED_BACK))

    def test_a_witness_only_in_the_evidence_is_read(self):
        doc = no_wedge()
        domain, problem = accepted(doc)
        writer = ScriptedWriter([R])
        result = rp.repair(writer, domain, problem, doc, arm=rp.TYPED, sample=3, model=MODEL,
                           domain_label=LABEL, interface=INTERFACE,
                           evidence_episodes=evidence_episodes() + (CO_ONLY_A,),
                           held_out_episodes=held_out_episodes(), prompt="v3", rounds=1)
        first = result.rounds[0]
        self.assertEqual((first.answers, first.problems), ((R,), ((),)))
        self.assertIn(first.verdict, (rp.COMMITTED, rp.ROLLED_BACK))

    def test_v2_applies_the_same_answers(self):
        result, _ = run([R, A, B], prompt="v2", rounds=1)
        first = result.rounds[0]
        self.assertEqual((first.answers, first.problems), ((R,), ((),)))
        self.assertIn(first.verdict, (rp.COMMITTED, rp.ROLLED_BACK))
        self.assertIsNotNone(first.numbers)

    def test_the_current_model_is_the_guards_old_model(self):
        """Round 2 compares against the model round 1 committed: round 1 commits patch A with
        the static `handle(handle_left)` added to CooperateOpen's preconditions (every call
        satisfies it); round 2's patch B with CooperateOpen's true body drops it, which only the
        current model has (the start model never had it: against it nothing is removed)."""
        a = patch_a()
        a["patch"][0]["body"]["preconditions"].append({"name": "handle",
                                                       "args": ["handle_left"]})
        b = patch_b()
        b["patch"].append({"op": "replace_skill", "skill": "CooperateOpen",
                           "body": body(true_doc(), "CooperateOpen")})
        result, _ = run([json.dumps(a), json.dumps(b), B], prompt="v3", rounds=2)
        self.assertEqual(result.rounds[0].verdict, rp.COMMITTED)
        self.assertEqual(result.rounds[1].problems,
                         ((guard_line(True, "CooperateOpen", "handle(handle_left)"),), ()))
        self.assertEqual(result.rounds[1].verdict, rp.COMMITTED)
        start, _ = accepted(no_wedge())
        self.assertEqual(rp.removed_preconditions(start, _new_domain(b)), ())

    def test_an_empty_patch_stays_empty_and_problems_are_not_guarded(self):
        result, _ = run([EMPTY], prompt="v3", rounds=1)
        self.assertEqual(result.rounds[0].verdict, rp.EMPTY)
        with mock.patch.object(rp, "precondition_guard",
                               side_effect=AssertionError("guarded")):
            result, _ = run(["no JSON", "no JSON"], prompt="v3", rounds=1)
        self.assertEqual(result.rounds[0].verdict, rp.INVALID)

    def test_the_witnesses_are_read_once_per_repair(self):
        real = rp.recorded_calls
        with mock.patch.object(rp, "recorded_calls", side_effect=real) as counted:
            run([R, A, B], prompt="v3", rounds=2)
        self.assertEqual(counted.call_count, 1)
        with mock.patch.object(rp, "recorded_calls", side_effect=real) as counted:
            run([R], prompt="v2", rounds=1)
        self.assertEqual(counted.call_count, 0)


class TestHistoryV2Mutants(unittest.TestCase):
    """The reviewer's surviving mutants m9, m10, m11 (DEBT-T10-V2-TESTS, Amendment 6 point 7)."""

    def entry(self, verdict: str, patch: List[Mapping[str, Any]]) -> rp.HistoryEntry:
        return rp.HistoryEntry(1, ("d",), verdict, None, *rp.patch_summary(patch))

    def test_m9_a_set_hidden_prior_is_named(self):
        patch = [{"op": "set_hidden_prior", "hidden_prior": []}]
        self.assertEqual(rp.patch_summary(patch), ((rp.HIDDEN_PRIOR_PART,), (), ()))
        text = rp.history_text_v2([self.entry(rp.COMMITTED, patch)])
        self.assertIn(f"It replaced: {rp.HIDDEN_PRIOR_PART}; added: nothing; removed: nothing.",
                      text)

    def test_m10_an_empty_round_is_not_an_invalid_one(self):
        text = rp.history_text_v2([self.entry(rp.EMPTY, [])])
        self.assertEqual(text, "Round 1: no change proposed. Diagnosis: d")
        self.assertNotIn("INVALID", text)

    # The loop site (pomdp/repair.py, `HistoryEntry(...)` in `repair`): the HISTORY block of
    # the next round's request, under v2, with a recorded writer.
    def next_history(self, answer: Mapping[str, Any]) -> str:
        _, writer = run([json.dumps(answer), EMPTY], prompt="v2", rounds=2)
        return writer.calls[1][0].history

    def test_m9_the_loop_names_a_set_hidden_prior(self):
        prior = {"diagnosis": ["prior"], "patch": [
            {"op": "set_hidden_prior",
             "hidden_prior": copy.deepcopy(no_wedge()["problem"]["hidden_prior"])}]}
        self.assertTrue(self.next_history(prior).startswith(
            "Round 1: REJECTED by held-out data and undone. It replaced: the hidden prior; "
            "added: nothing; removed: nothing. Diagnosis: prior"))

    def test_m11_the_loop_names_a_removed_parameter(self):
        clear = json.dumps(body(no_wedge(), "ClearJam")).replace('"shake_success"',
                                                                 '"shake_rate"')
        rename = {"diagnosis": ["rename"], "patch": [
            {"op": "add_parameter", "name": "shake_rate", "prior": {"beta": ["1", "1"]}},
            {"op": "replace_skill", "skill": "ClearJam", "body": json.loads(clear)},
            {"op": "remove_parameter", "name": "shake_success"}]}
        self.assertIn("It replaced: ClearJam; added: shake_rate; removed: shake_success.",
                      self.next_history(rename))

    def test_m10_the_loop_enters_an_empty_round_as_empty(self):
        history = self.next_history(json.loads(EMPTY))
        self.assertEqual(history, "Round 1: no change proposed. Diagnosis: Nothing to change.")
        self.assertNotIn("INVALID", history)

    def test_m11_a_removed_parameter_is_named(self):
        patch = [{"op": "remove_parameter", "name": "shake_success"}]
        self.assertEqual(rp.patch_summary(patch), ((), (), ("shake_success",)))
        text = rp.history_text_v2([self.entry(rp.ROLLED_BACK, patch)])
        self.assertIn("It replaced: nothing; added: nothing; removed: shake_success.", text)


class TestPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = curves.pool(curves.streams())

    def test_the_true_structure_and_the_repaired_loop(self):
        self.assertEqual(len(self.pool), 10_000)
        pairs = rp.split_scores(DOMAIN, PROBLEM, self.pool)
        self.assertLessEqual(pairs[0].score, 0)
        verdict = rp.repaired(DOMAIN, PROBLEM, self.pool)
        self.assertEqual((verdict["unexplained"], verdict["flagged"], verdict["repaired"]),
                         (0, [], True))
        result, _ = run([A, B])
        self.assertTrue(rp.repaired(result.domain, result.problem, self.pool)["repaired"])

    def test_one_shake_on_the_pool(self):
        domain, problem = accepted(one_shake_doc())
        top = rp.split_scores(domain, problem, self.pool)[0]
        self.assertEqual((top.parameter, top.literal), ("shake_success", "wedged(door)"))
        self.assertEqual((top.k1, top.n1, top.k0, top.n0), (755, 7323, 4254, 6070))
        self.assertEqual(round(top.score, 2), 2714.93)
        self.assertEqual([s.case for s in top.sites], [0, 1])
        # loop case (e): a writer that only ever gives patch A ends at one_shake, not repaired
        result, _ = run([A, A, A, A])
        verdict = rp.repaired(result.domain, result.problem, self.pool)
        self.assertEqual(verdict["unexplained"], 0)
        self.assertFalse(verdict["repaired"])
        self.assertEqual((verdict["flagged"][0]["parameter"], verdict["flagged"][0]["literal"]),
                         ("shake_success", "wedged(door)"))


# ── the import boundary ─────────────────────────────────────────────────────────────────────
class TestImportBoundary(unittest.TestCase):
    def test_repair_imports_only_stdlib_shared_and_pomdp(self):
        path = REPO / "pomdp" / "repair.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                roots.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__", "shared", "pomdp"}
        self.assertEqual(roots - allowed, set())
        self.assertFalse(roots & {"dspy", "litellm", "openai", "ollama", "requests"})
        self.assertNotIn("dspy", sys.modules)

    def test_exports(self):
        import pomdp
        for name in ("apply_patch", "check_patch_answer", "evidence_for", "held_out", "commit",
                     "repaired", "RepairRequest", "RepairReviseRequest",
                     "repair_messages_of", "repair_prompt_hash", "REPAIR_INSTRUCTIONS"):
            self.assertIs(getattr(pomdp, name), getattr(rp, name))
        self.assertIs(pomdp.repair, rp)          # the module, not shadowed by the loop


if __name__ == "__main__":
    unittest.main()
