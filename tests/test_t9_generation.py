"""Thesis phase T9, subtask S1: the generation core (`pomdp/generation.py`); gate G-G item 1
offline (`docs/thesis/THESIS_IMPLEMENTATION.md`). ADR `docs/decisions/T9_GENERATION.md`,
decisions 1-7.

- The interface (decision 1): the same for the true and the untrained model; every item of the
  wedge interface is fixed by the domain package without the model.
- The instructions (decision 2): pinned by sha256; the three replaced rules read from the ADR.
- `extract`, the list checker, the interface check, G1-G3, acceptance (decisions 4 and 6).
- The checker agrees with `shared.skill_ir` on every recorded G0 answer, the 40 corpus models,
  the true models and one mutant per rule; the T2e rounds replay through `generate` with their
  recorded verdicts and problem lists.
- The authority: a document the list checker passes and the IR refuses.
- The recorded writer (decision 3) and the fitter's vocabulary guarantee (decision 7).

Offline and deterministic: the recorded answers are read from the spike result files; no LLM
library is imported. Spike code is read as data, never imported.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import pathlib
import re
import unittest
from typing import Any, Dict, Iterator, List, Tuple

from domains.cooperative_grid_wedge_po.observation import CHANNELS, ENCODER
from domains.cooperative_grid_wedge_po.types import (
    DOOR,
    HANDLES,
    AgentPose,
    Call,
    Door,
    Observation,
    Op,
    Place,
    State,
)
from functional_layer.custom_env.cooperative_grid.grid_env_wedge import (
    READING_FREE,
    READING_JAM,
    READING_NONE,
)
from pomdp import generation as gen
from pomdp.fit import fit_parameters
from shared.execution import ExecutionOutcome
from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion
from tests import t5_artifacts, t8_data
from tests.fixture_ir_coopgrid_jam_po import PROBLEM as JAM_PROBLEM
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED
from tests.t7_evaluation import literal_state

REPO = pathlib.Path(__file__).resolve().parents[1]
SPIKES = REPO / "docs" / "thesis" / "spikes"
ADR = REPO / "docs" / "decisions" / "T9_GENERATION.md"
INSTRUCTIONS_SHA256 = "7fde80b78a41f77a66e85b9f97d5dbd7a826d3986acbbe1982373a18b320bbcd"
STAMP = gen.stamp_for("test", "recorded", 1, "0" * 64)

#: The skill keys of `DomainIR.canonical()` that a written model does not carry (F4, F7, F9).
_CANONICAL_ONLY = ("cost", "dependencies", "observations", "predicted_world_effects",
                   "provenance")


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def written(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
    """The model as the LLM is asked to write it: the canonical form without the canonical-only
    skill keys and without parameter values."""
    d = domain.canonical()
    for s in d["skills"]:
        for k in _CANONICAL_ONLY:
            s.pop(k, None)
    for q in d.get("parameters", []):
        q.pop("value", None)
    return {"domain": d, "problem": problem.canonical()}


def _skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _loads(doc: Any) -> bool:
    try:
        gen.accept(doc, STAMP)
    except Exception:
        return False
    return True


def _masked(domain: DomainIR) -> Dict[str, Any]:
    canon = domain.canonical()
    canon["model_version"] = "*"
    canon["provenance"] = "*"
    for skill in canon["skills"]:
        skill["provenance"] = "*"
    return canon


WEDGE_INTERFACE = gen.interface_of(DOMAIN, PROBLEM)
WEDGE_DOC = written(DOMAIN, PROBLEM)
LAMP_DOC = _load(SPIKES / "g0_structure" / "example_lamp.json")
JAM_R1_DOC = _load(SPIKES / "g0_structure" / "coopgrid_jam_po_true.json")


# ── 1. the interface ────────────────────────────────────────────────────────────────────────
class TestInterface(unittest.TestCase):
    def test_true_and_untrained_wedge_give_the_same_interface(self):
        self.assertEqual(gen.interface_of(UNTRAINED, PROBLEM), WEDGE_INTERFACE)
        self.assertNotEqual(UNTRAINED.canonical(), DOMAIN.canonical())

    def test_jam_r2_and_lamp_interfaces(self):
        r2 = t5_artifacts.true_model_r2()
        jam = gen.interface_of(r2, JAM_PROBLEM)
        self.assertEqual([s["name"] for s in jam["domain"]["skills"]],
                         ["Goto", "Enter", "CooperateOpen", "ClearJam"])
        self.assertEqual(jam["domain"]["name"], r2.name)
        lamp = gen.interface_of(DomainIR.from_canonical(LAMP_DOC["domain"]),
                                ProblemIR.from_canonical(LAMP_DOC["problem"]))
        self.assertEqual([s["name"] for s in lamp["domain"]["skills"]],
                         ["Switch", "Inspect", "Replace"])
        self.assertEqual(lamp["domain"]["constants"], LAMP_DOC["domain"]["constants"])

    def test_it_holds_no_body_parameter_or_prior(self):
        for interface in (WEDGE_INTERFACE,
                          gen.interface_of(t5_artifacts.true_model_r2(), JAM_PROBLEM)):
            d, p = interface["domain"], interface["problem"]
            self.assertEqual(list(d), ["name", "model_version", "provenance", "types",
                                       "constants", "observation_channels", "predicates",
                                       "skills"])
            self.assertEqual(list(p), ["name", "domain", "objects", "init", "goal", "rewards",
                                       "discount"])
            for s in d["skills"]:
                self.assertEqual(list(s), ["name", "parameters", "parameter_types"])
            self.assertEqual(d["model_version"], gen.PLACEHOLDER_VERSION)
            self.assertEqual(d["provenance"], gen.PLACEHOLDER_PROVENANCE)
            self.assertNotIn('"value"', json.dumps(interface))
            self.assertNotIn('"beta"', json.dumps(interface))

    def test_skill_names_arities_and_argument_order_come_from_the_package(self):
        d = WEDGE_INTERFACE["domain"]
        self.assertEqual([s["name"] for s in d["skills"]], [str(op) for op in Op])
        type_of = {c["name"]: c["type"] for c in d["constants"]}
        pick = {"agent": ["A", "B"], "place": ["handle_left"], "door": ["door"]}
        for s in d["skills"]:
            used: Dict[str, int] = {}
            args = []
            for t in s["parameter_types"]:
                args.append(pick[t][used.get(t, 0)])
                used[t] = used.get(t, 0) + 1
            name = f"{s['name']}({','.join(args)})"
            call = ENCODER.call_of(name)
            self.assertEqual(call.ir_args(), tuple(args))
            self.assertEqual(ENCODER.action_name(call), name)
            # The argument order agrees with the call's typed fields.
            want = {"agent": "agent", "partner": "agent", "place": "place",
                    "target": "place" if call.op is Op.GOTO else "door"}
            for field in ("agent", "target", "partner", "place"):
                value = getattr(call, field)
                if value is not None:
                    self.assertEqual(type_of[value], want[field], (name, field))

    def test_channels_and_symbols_come_from_the_encoder(self):
        channels = {ch["name"]: ch["symbols"]
                    for ch in WEDGE_INTERFACE["domain"]["observation_channels"]}
        self.assertEqual(tuple(channels), CHANNELS)
        emitted: Dict[str, set] = {name: set() for name in CHANNELS}
        observations = [Observation((("A", "hall"), ("B", "hall")), False, reading)
                        for reading in (READING_NONE, READING_JAM, READING_FREE)]
        calls = [ENCODER.call_of(n) for n in ("Goto(A,handle_left)", "Enter(A,door)",
                                              "CooperateOpen(A,door,B)",
                                              "ClearJam(A,handle_left,door)", "Inspect(A,door)")]
        for call in calls:
            for outcome in ExecutionOutcome:
                for observation in observations:
                    _, symbols = ENCODER.encode(call, outcome, observation)
                    for name, symbol in symbols.items():
                        emitted[name].add(symbol)
        for name, symbols in channels.items():
            self.assertEqual(symbols[0], "none")
            self.assertEqual(set(symbols), emitted[name] | {"none"}, name)

    def test_predicates_come_from_the_logged_state_vocabulary(self):
        cells = {"handle_left": (1, 1), "handle_right": (3, 1), "goal": (2, 3)}
        places = tuple(Place(n, (c,)) for n, c in cells.items())
        names = set()
        for door in (Door(DOOR, 2, 2, True, False, False), Door(DOOR, 2, 2, False, True, True)):
            for a, b in (("handle_left", "handle_right"), ("goal", "goal")):
                state = State((AgentPose("A", *cells[a]), AgentPose("B", *cells[b])), door,
                              places)
                names |= {lit[0] for lit in literal_state(state)}
        predicates = WEDGE_INTERFACE["domain"]["predicates"]
        self.assertEqual({p["name"] for p in predicates if p["fluent"]}, names)
        static = [p for p in predicates if not p["fluent"]]
        self.assertEqual([p["name"] for p in static], ["handle"])
        self.assertEqual({tuple(lit["args"]) for lit in WEDGE_INTERFACE["problem"]["init"]
                          if lit["name"] == "handle"}, {(h,) for h in HANDLES})
        hidden = {p["name"] for p in predicates if p.get("observable", True) is False}
        self.assertEqual(hidden, {"jammed", "wedged"})
        visible, _ = ENCODER.encode(Call(Op.GOTO, "A", "goal"), ExecutionOutcome.SUCCESS,
                                    Observation((("A", "goal"), ("B", "goal")), True,
                                                READING_NONE))
        self.assertFalse({lit[0] for lit in visible} & hidden)


# ── 2. the instructions ─────────────────────────────────────────────────────────────────────
class TestInstructions(unittest.TestCase):
    def test_pinned_hash(self):
        self.assertEqual(hashlib.sha256(gen.INSTRUCTIONS.encode("utf-8")).hexdigest(),
                         INSTRUCTIONS_SHA256)

    def test_the_replaced_rules_are_the_adr_text(self):
        block = re.search(r"```text\n(.*?)```", ADR.read_text(encoding="utf-8"), re.S)
        assert block is not None
        rules = re.split(r"\n(?=F\d+ )", block.group(1).rstrip("\n"))
        self.assertEqual([r.split()[0] for r in rules], ["F7", "F9", "F11"])
        for rule in rules:
            self.assertIn(rule + "\n", gen.INSTRUCTIONS + "\n")
        self.assertTrue(gen.INSTRUCTIONS.endswith(rules[-1]))

    def test_the_kept_parts_are_the_spike_prompt(self):
        prompt = (SPIKES / "g0_structure" / "prompt.md").read_text(encoding="utf-8")
        head = prompt.split("\nFORMAT RULES\n")[0]
        self.assertTrue(gen.INSTRUCTIONS.startswith(head + "\nFORMAT RULES\nF1  "))
        for rule in ("F1", "F2", "F3", "F4", "F5", "F6", "F8", "F10"):
            text = re.search(rf"\n({rule} .*?)\n(?=F\d+ |\n)", prompt, re.S)
            assert text is not None
            self.assertIn("\n" + text.group(1) + "\n", gen.INSTRUCTIONS)
        self.assertNotIn("EXAMPLE", gen.INSTRUCTIONS)
        self.assertNotIn("{{", gen.INSTRUCTIONS)


# ── 3. extract ──────────────────────────────────────────────────────────────────────────────
class TestExtract(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(gen.extract('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(gen.extract('{"a": {"b": 2}}'), {"a": {"b": 2}})
        self.assertEqual(gen.extract('Here it is:\n{"a": 1}\nDone.'), {"a": 1})
        self.assertEqual(gen.extract('Intro {"x": 0}\n```json\n{"a": 1}\n```\n'), {"a": 1})

    def test_no_json(self):
        with self.assertRaises(gen.ExtractError):
            gen.extract("I cannot do that.")
        checked = gen.check_answer("no json here", STAMP)
        self.assertEqual(checked.problems,
                         ("the reply is not valid JSON: Expecting value: line 1 column 1 "
                          "(char 0)",))


# ── 4. the list checker agrees with the IR (rules only) ─────────────────────────────────────
def recorded_replies() -> Iterator[Tuple[str, str]]:
    """Every recorded G0 answer: the sources `ir_agreement.py::replies()` iterates."""
    for f in sorted((SPIKES / "g0_structure/results").glob("*/seed*.txt")):
        yield str(f.relative_to(SPIKES)), f.read_text(encoding="utf-8")
    for pattern in ("g0_dspy/results/*.json", "g0_lora/results/*.json"):
        for f in sorted(SPIKES.glob(pattern)):
            if f.name.endswith(".program.json") or "log" in f.name:
                continue
            data = _load(f)
            for split in ("val", "test"):
                for i, row in enumerate(data.get(split, [])):
                    yield f"{f.relative_to(SPIKES)}:{split}:{i}", row.get("reply") or ""
    for f in sorted(SPIKES.glob("g0_feedback/results/*/seed*.json")):
        for h in _load(f)["history"]:
            yield f"{f.relative_to(SPIKES)}:round{h['round']}", h["reply"]


def _mutants() -> Dict[str, Dict[str, Any]]:
    """One document per list-checker rule, each breaking that rule of the true wedge model."""
    out: Dict[str, Dict[str, Any]] = {}

    def mutant(name: str) -> Dict[str, Any]:
        out[name] = copy.deepcopy(WEDGE_DOC)
        return out[name]

    d = mutant("no catch-all outcome case")["domain"]
    _skill({"domain": d}, "CooperateOpen")["outcome_cases"][-1]["when"] = [
        {"literal": {"name": "open", "args": ["door"]}, "positive": False}]
    m = mutant("no catch-all observation case")
    _skill(m, "Inspect")["observation_cases"]["indicator"].pop()
    m = mutant("equals as a predicate")
    _skill(m, "Goto")["outcome_cases"][0]["when"][0] = {
        "literal": {"name": "equals", "args": ["agent", "A"]}, "positive": True}
    m = mutant("wildcard in a positive effect")
    _skill(m, "Goto")["outcomes"][0]["effects"][1]["predicate"]["args"] = ["agent", "*"]
    m = mutant("wildcard in a case condition")
    _skill(m, "ClearJam")["outcome_cases"][0]["when"][0]["literal"]["args"] = ["*"]
    m = mutant("hidden predicate in a precondition")
    _skill(m, "ClearJam")["preconditions"].append({"name": "jammed", "args": ["door"]})
    m = mutant("undeclared predicate")
    _skill(m, "Enter")["preconditions"].append({"name": "ajar", "args": ["door"]})
    m = mutant("arity mismatch")
    _skill(m, "Enter")["preconditions"].append({"name": "open", "args": []})
    m = mutant("argument neither parameter nor constant")
    _skill(m, "Enter")["preconditions"].append({"name": "open", "args": ["gate"]})
    m = mutant("argument of the wrong type")
    _skill(m, "Enter")["preconditions"].append({"name": "open", "args": ["agent"]})
    m = mutant("undeclared parameter")
    _skill(m, "CooperateOpen")["outcome_cases"][-1]["distribution"]["bernoulli"]["p"] = {
        "parameter": "pull_luck"}
    m = mutant("outcome label not an outcome")
    _skill(m, "CooperateOpen")["outcome_label"] = "success"
    m = mutant("unknown label in a case")
    _skill(m, "CooperateOpen")["outcome_cases"][0]["distribution"] = {"deterministic": "jam"}
    m = mutant("bernoulli labels equal")
    _skill(m, "CooperateOpen")["outcome_cases"][-1]["distribution"]["bernoulli"]["else"] = \
        "opened"
    m = mutant("two outcomes without cases")
    del _skill(m, "CooperateOpen")["outcome_cases"]
    m = mutant("a single outcome with cases")
    _skill(m, "Inspect")["outcome_cases"] = [{"when": [], "distribution":
                                              {"deterministic": "seen"}}]
    m = mutant("outcomes together with effects")
    _skill(m, "Inspect")["effects"] = [{"predicate": {"name": "open", "args": ["door"]},
                                        "positive": True}]
    m = mutant("effect on a static predicate")
    _skill(m, "Enter")["outcomes"][0]["effects"].append(
        {"predicate": {"name": "handle", "args": ["goal"]}, "positive": True})
    m = mutant("undeclared channel")
    _skill(m, "Enter")["observation_cases"] = {"smell": [{"when": [], "distribution":
                                                          {"deterministic": "ok"}}]}
    m = mutant("unknown channel symbol")
    _skill(m, "Inspect")["observation_cases"]["status"][0]["distribution"] = {
        "deterministic": "good"}
    m = mutant("duplicate skill")
    m["domain"]["skills"].append(copy.deepcopy(_skill(m, "Enter")))
    m = mutant("duplicate constant")
    m["domain"]["constants"].append({"name": "A", "type": "agent"})
    m = mutant("constant of an unknown type")
    m["domain"]["constants"].append({"name": "key", "type": "key"})
    m = mutant("channel with one symbol")
    m["domain"]["observation_channels"][1]["symbols"] = ["none"]
    m = mutant("non-positive prior")
    m["domain"]["parameters"][0]["prior"] = {"beta": ["0", "1"]}
    m = mutant("value outside (0, 1)")
    m["domain"]["parameters"][0]["value"] = "1"
    m = mutant("hidden literal in init")
    m["problem"]["init"].append({"name": "jammed", "args": ["door"]})
    m = mutant("observable literal in the hidden prior")
    m["problem"]["hidden_prior"][0]["literal"] = {"name": "open", "args": ["door"]}
    m = mutant("unknown object in the goal")
    m["problem"]["goal"][0]["args"] = ["C", "goal"]
    m = mutant("empty goal")
    m["problem"]["goal"] = []
    m = mutant("discount outside (0, 1)")
    m["problem"]["discount"] = "1"
    m = mutant("reward for an unknown skill")
    m["problem"]["rewards"]["skills"]["Kick"] = "-1"
    m = mutant("number not a string")
    m["problem"]["rewards"]["step"] = -0.02
    out["not an object"] = {"domain": [], "problem": {}}
    return out


class TestChecker(unittest.TestCase):
    def test_agreement_on_the_recorded_answers(self):
        total = parsed = empty = 0
        for where, text in recorded_replies():
            total += 1
            try:
                doc = gen.extract(text)
            except gen.ExtractError:
                continue
            if not (isinstance(doc, dict) and isinstance(doc.get("domain"), dict)
                    and isinstance(doc.get("problem"), dict)):
                continue
            parsed += 1
            listed = gen.rule_problems(doc) == []
            self.assertEqual(listed, _loads(doc), where)
            empty += listed
        # The T3 record: 114 parseable documents; 41 valid, 73 invalid with bookkeeping
        # normalized. Measured here with the production checker and acceptance.
        self.assertEqual((total, parsed, empty, parsed - empty), (209, 114, 41, 73))

    def test_agreement_on_the_corpus(self):
        corpus = _load(SPIKES / "g0_dspy" / "corpus.json")
        self.assertEqual(len(corpus), 40)
        for entry in corpus:
            self.assertEqual(gen.rule_problems(entry["model"]), [], entry["id"])
            self.assertTrue(_loads(entry["model"]), entry["id"])

    def test_agreement_on_the_true_models(self):
        r2 = {"domain": t5_artifacts.true_model_r2().canonical(),
              "problem": JAM_PROBLEM.canonical()}
        wedge = {"domain": DOMAIN.canonical(), "problem": PROBLEM.canonical()}
        for name, doc in (("jam r1", JAM_R1_DOC), ("jam r2", r2), ("wedge", wedge),
                          ("wedge written", WEDGE_DOC), ("lamp", LAMP_DOC)):
            self.assertEqual(gen.rule_problems(doc), [], name)
            self.assertTrue(_loads(doc), name)

    def test_agreement_on_the_mutants(self):
        mutants = _mutants()
        self.assertEqual(len(mutants), 34)
        for name, doc in mutants.items():
            self.assertNotEqual(gen.rule_problems(doc), [], name)
            self.assertFalse(_loads(doc), name)

    def test_never_raises(self):
        for doc in (None, 3, "x", [], {"domain": {}, "problem": {}},
                    {"domain": {"skills": [1, {"name": "S", "outcomes": [3]}]}, "problem": {}},
                    {"domain": {"types": "abc", "predicates": [{"name": []}]},
                     "problem": {"goal": [7]}}):
            self.assertIsInstance(gen.check_document(doc, WEDGE_INTERFACE), list)
            self.assertNotEqual(gen.rule_problems(doc), [])


# ── 5. the T2e replay through the production pipeline ───────────────────────────────────────
T2E_REMINDER = ("Fix exactly these problems and change nothing else. Remember: a decision list's "
                "LAST case must have \"when\": [] (an unconditional catch-all); \"equals\" is an "
                "atom {\"equals\": [parameter, constant]}, not a predicate; \"*\" is allowed only "
                "in a negative precondition or a negative effect. Output the complete corrected "
                "JSON object only.")


def t2e_feedback(problems: List[str]) -> str:
    """T2e's `feedback_round.py::feedback_text`, copied as data."""
    lines = "\n".join(f"- {p}" for p in problems[:12])
    more = f"\n- ... and {len(problems) - 12} more" if len(problems) > 12 else ""
    return ("A deterministic checker of the MAAOS skill-IR rules found these problems in your "
            f"JSON:\n{lines}{more}\n\n{T2E_REMINDER}")


class SequenceWriter:
    """A test double: the recorded answers of one sample, in order."""

    def __init__(self, answers: List[str]) -> None:
        self.answers = list(answers)
        self.calls: List[Tuple[gen.Request, int]] = []

    def complete(self, request: gen.Request, sample: int, /) -> str:
        self.calls.append((request, sample))
        return self.answers.pop(0)


class TestT2eReplay(unittest.TestCase):
    REQUEST = gen.WriteRequest("instructions", "example interface", "example model", "",
                               "description")

    def test_the_recorded_verdicts_and_problem_lists(self):
        results = {}
        for mode in ("gemma4_31b-cloud", "gemma4_31b-cloud_free"):
            files = sorted((SPIKES / "g0_feedback" / "results" / mode).glob("seed*.json"))
            self.assertEqual(len(files), 10)
            first = final = 0
            for f in files:
                record = _load(f)
                history = record["history"]
                writer = SequenceWriter([h["reply"] for h in history])
                g = gen.generate(writer, self.REQUEST, record["seed"], model=record["model"],
                                 domain_label="coopgrid-jam-po")
                where = f"{mode}/{f.name}"
                self.assertEqual(len(g.rounds), len(history), where)
                self.assertEqual(writer.answers, [], where)
                for r, h in zip(g.rounds, history):
                    self.assertEqual(list(r.problems), h["problems"], (where, h["round"]))
                    self.assertEqual(len(r.problems), h["n_problems"], (where, h["round"]))
                    self.assertEqual(not r.problems, h["valid"], (where, h["round"]))
                self.assertFalse(g.disagreement, where)
                if len(g.rounds) == 2:
                    revise = writer.calls[1][0]
                    assert isinstance(revise, gen.ReviseRequest)
                    self.assertEqual(revise.problems, t2e_feedback(history[0]["problems"]))
                    self.assertEqual(revise.previous_answer, history[0]["reply"])
                    self.assertEqual(revise.write, self.REQUEST)
                self.assertTrue(all(s == record["seed"] for _, s in writer.calls))
                first += not g.rounds[0].problems
                final += g.usable
                self.assertEqual(g.verdict, gen.USABLE if g.usable else gen.REJECTED)
            results[mode] = (first, final)
        self.assertEqual(results, {"gemma4_31b-cloud": (4, 10),
                                   "gemma4_31b-cloud_free": (7, 10)})


# ── 6. the interface check ──────────────────────────────────────────────────────────────────
class TestInterfaceCheck(unittest.TestCase):
    def problems(self, doc: Dict[str, Any]) -> List[str]:
        return gen.interface_problems(doc, WEDGE_INTERFACE)

    def test_the_true_model_passes(self):
        self.assertEqual(self.problems(WEDGE_DOC), [])
        self.assertEqual(gen.check_document(WEDGE_DOC, WEDGE_INTERFACE), [])

    def test_each_fixed_field_changed_once(self):
        changes = {
            "domain.name": lambda d: d["domain"].update(name="other"),
            "domain.types": lambda d: d["domain"]["types"].reverse(),
            "domain.constants": lambda d: d["domain"]["constants"].pop(),
            "domain.observation_channels":
                lambda d: d["domain"]["observation_channels"][1]["symbols"].reverse(),
            "domain.predicates": lambda d: d["domain"]["predicates"][2].update(fluent=False),
            "Goto.parameters": lambda d: _skill(d, "Goto").update(parameters=["a", "place"]),
            "ClearJam.parameter_types":
                lambda d: _skill(d, "ClearJam").update(parameter_types=["agent", "door",
                                                                        "place"]),
            "problem.name": lambda d: d["problem"].update(name="other"),
            "problem.domain": lambda d: d["problem"].update(domain="other"),
            "problem.objects": lambda d: d["problem"].update(objects=[{"name": "C",
                                                                       "type": "agent"}]),
            "problem.init": lambda d: d["problem"]["init"].pop(),
            "problem.goal": lambda d: d["problem"]["goal"].pop(),
            "problem.rewards": lambda d: d["problem"]["rewards"].update(goal="3"),
            "problem.discount": lambda d: d["problem"].update(discount="9/10"),
        }
        for field, change in changes.items():
            doc = copy.deepcopy(WEDGE_DOC)
            change(doc)
            problems = self.problems(doc)
            self.assertEqual(len(problems), 1, (field, problems))
            self.assertIn(field, problems[0])

    def test_defaults_are_filled_in(self):
        doc = copy.deepcopy(WEDGE_DOC)
        for p in doc["domain"]["predicates"]:
            p.setdefault("observable", True)
        del doc["domain"]["predicates"][0]["fluent"]
        self.assertEqual(self.problems(doc), [])
        missing = copy.deepcopy(WEDGE_DOC)
        del missing["problem"]["objects"]            # [] in the interface: the IR default
        self.assertEqual(self.problems(missing), [])

    def test_skills(self):
        doc = copy.deepcopy(WEDGE_DOC)
        _skill(doc, "Enter")["cost"] = 1
        self.assertEqual(self.problems(doc),
                         ["Enter: key 'cost' is not allowed in a skill (F4, F7, F9)"])
        doc = copy.deepcopy(WEDGE_DOC)
        doc["domain"]["skills"].pop(4)
        self.assertEqual(self.problems(doc), ["skill Inspect is missing; the INTERFACE lists it"])
        doc = copy.deepcopy(WEDGE_DOC)
        extra = copy.deepcopy(_skill(doc, "Enter"))
        extra["name"] = "Leave"
        doc["domain"]["skills"].append(extra)
        self.assertEqual(self.problems(doc), ["skill Leave is not in the INTERFACE"])
        doc = copy.deepcopy(WEDGE_DOC)
        doc["domain"]["skills"].reverse()
        problems = self.problems(doc)
        self.assertEqual(len(problems), 1)
        self.assertIn("domain.skills are not in the order of the INTERFACE", problems[0])

    def test_extra_domain_and_problem_keys(self):
        doc = copy.deepcopy(WEDGE_DOC)
        doc["domain"]["notes"] = "x"
        doc["problem"]["horizon"] = 10
        self.assertEqual(self.problems(doc), ["domain: key 'notes' is not allowed (F1)",
                                              "problem: key 'horizon' is not allowed (F1)"])

    def test_placeholders_are_not_compared(self):
        doc = copy.deepcopy(WEDGE_DOC)
        doc["domain"]["model_version"] = "anything.r7"
        doc["domain"]["provenance"] = {"source": "me", "model_version": "anything.r7"}
        self.assertEqual(self.problems(doc), [])
        del doc["domain"]["model_version"]
        del doc["domain"]["provenance"]
        self.assertEqual(self.problems(doc), [])


# ── 7. the generation rules ─────────────────────────────────────────────────────────────────
class TestGenerationRules(unittest.TestCase):
    def test_g1_g2_g3(self):
        self.assertEqual(gen.generation_problems(WEDGE_DOC), [])
        g1 = copy.deepcopy(WEDGE_DOC)
        g1["domain"]["parameters"][1]["value"] = "9/10"
        g2 = copy.deepcopy(WEDGE_DOC)
        g2["domain"]["parameters"][2]["prior"] = {"beta": ["2", "1"]}
        g3 = copy.deepcopy(WEDGE_DOC)
        _skill(g3, "Inspect")["observation_cases"]["indicator"][0]["distribution"][
            "bernoulli"]["p"] = {"value": "17/20"}
        for doc, rule in ((g1, "(G1)"), (g2, "(G2)"), (g3, "(G3)")):
            self.assertEqual(gen.rule_problems(doc), [], rule)   # IR-valid, but not generated
            problems = gen.generation_problems(doc)
            self.assertEqual(len(problems), 1, problems)
            self.assertTrue(problems[0].endswith(rule), problems)
        self.assertIn("pull_success", gen.generation_problems(g1)[0])
        self.assertIn("Inspect.obs.indicator[0]", gen.generation_problems(g3)[0])
        g3p = copy.deepcopy(WEDGE_DOC)
        g3p["problem"]["hidden_prior"][0]["p"] = {"value": "1/2"}
        self.assertEqual(gen.generation_problems(g3p),
                         ["hidden_prior[0]: the probability is not a named parameter (G3)"])


# ── 8. acceptance ───────────────────────────────────────────────────────────────────────────
class TestAcceptance(unittest.TestCase):
    def check_usable(self, doc, interface, untrained: DomainIR, label: str) -> None:
        writer = gen.RecordedWriter.of({(REQUEST, 3): json.dumps(doc)})
        g = gen.generate(writer, REQUEST, 3, model="recorded", domain_label=label,
                         interface=interface)
        self.assertTrue(g.usable, g.rounds)
        self.assertEqual(len(g.rounds), 1)
        assert g.domain is not None and g.problem is not None
        self.assertEqual(_masked(g.domain), _masked(untrained))
        version = ModelVersion(0, f"{label}-gen-recorded-s03")
        self.assertEqual(g.stamp.version, version)
        self.assertEqual(g.domain.model_version, version)
        self.assertEqual(g.domain.provenance.model_version, version)
        self.assertEqual(g.domain.provenance.source,
                         f"generated by recorded, sample 3, prompt {gen.prompt_hash(REQUEST)[:12]}")
        for s in g.domain.skills:
            self.assertEqual(s.provenance, g.domain.provenance)
        self.assertTrue(all(p.value is None for p in g.domain.parameters))

    def test_wedge(self):
        self.check_usable(WEDGE_DOC, WEDGE_INTERFACE, UNTRAINED, "coopgrid-wedge-po")
        g = gen.generate(gen.RecordedWriter.of({(REQUEST, 3): json.dumps(WEDGE_DOC)}),
                         REQUEST, 3, model="recorded", domain_label="coopgrid-wedge-po",
                         interface=WEDGE_INTERFACE)
        self.assertEqual(g.problem, PROBLEM)

    def test_jam_r2(self):
        r2 = t5_artifacts.true_model_r2()
        untrained = dataclasses.replace(
            r2, parameters=tuple(dataclasses.replace(p, value=None) for p in r2.parameters))
        self.check_usable(written(r2, JAM_PROBLEM), gen.interface_of(r2, JAM_PROBLEM),
                          untrained, "coopgrid-jam-po")

    def test_a_stamped_skill_provenance_is_replaced(self):
        doc = copy.deepcopy(WEDGE_DOC)
        _skill(doc, "Enter")["provenance"] = {"source": "llm", "model_version": "bad"}
        domain, _ = gen.accept(doc, STAMP)
        self.assertEqual(domain.skill("Enter").provenance.model_version, STAMP.version)

    def test_a_rejected_sample_keeps_its_problems(self):
        bad = copy.deepcopy(WEDGE_DOC)
        bad["domain"]["parameters"][0]["value"] = "1/2"
        writer = gen.RecordedWriter.of({(REQUEST, 1): json.dumps(bad)})
        revise = gen.ReviseRequest(REQUEST, json.dumps(bad), gen.feedback_text(
            gen.check_document(bad, WEDGE_INTERFACE), interface=True))
        writer = gen.RecordedWriter(writer.answers + ((revise.key(), 1, "still not json"),))
        g = gen.generate(writer, REQUEST, 1, model="recorded", domain_label="w",
                         interface=WEDGE_INTERFACE)
        self.assertEqual(g.verdict, gen.REJECTED)
        self.assertIsNone(g.domain)
        self.assertEqual([len(r.problems) for r in g.rounds], [1, 1])
        self.assertIn("(G1)", g.rounds[0].problems[0])
        self.assertTrue(g.rounds[1].problems[0].startswith("the reply is not valid JSON"))

    def test_feedback_text(self):
        problems = [f"p{i}" for i in range(14)]
        self.assertEqual(gen.feedback_text(problems, interface=False), t2e_feedback(problems))
        with_interface = gen.feedback_text(problems, interface=True)
        self.assertEqual(with_interface.replace(
            "Copy every INTERFACE field into your answer unchanged and in the same order. ", ""),
            t2e_feedback(problems))
        self.assertIn("- ... and 2 more", with_interface)


# ── 9. the authority ────────────────────────────────────────────────────────────────────────
class TestAuthority(unittest.TestCase):
    def test_the_ir_refuses_what_the_list_passes(self):
        # A literal both added and deleted by one outcome: only `check_dbn` refuses it.
        doc = copy.deepcopy(WEDGE_DOC)
        _skill(doc, "ClearJam")["outcomes"][0]["effects"].append(
            {"predicate": {"name": "jammed", "args": ["door"]}, "positive": True})
        self.assertEqual(gen.check_document(doc, WEDGE_INTERFACE), [])
        bad_text = json.dumps(doc)
        message = ("ClearJam outcome freed: literal both added and deleted: "
                   "[('jammed', ('door',))]")
        revise = gen.ReviseRequest(REQUEST, bad_text,
                                   gen.feedback_text([message], interface=True))
        writer = gen.RecordedWriter(((REQUEST.key(), 2, bad_text),
                                     (revise.key(), 2, json.dumps(WEDGE_DOC))))
        g = gen.generate(writer, REQUEST, 2, model="recorded", domain_label="w",
                         interface=WEDGE_INTERFACE)
        self.assertEqual(g.rounds[0].problems, (message,))
        self.assertTrue(g.rounds[0].disagreement)
        self.assertTrue(g.disagreement)
        self.assertTrue(g.usable)

    def test_gaps_the_ir_closes_even_with_an_interface(self):
        """Rules the list checker lacks: each document passes steps 2-4 under the wedge
        interface, the IR refuses it, and its message is the one problem of the round."""
        def equals_types(d):
            # `equals` compares a parameter and a constant of different types.
            _skill(d, "Goto")["outcome_cases"][0]["when"][0] = {"equals": ["agent", "goal"]}

        def effect_positive(d):
            # A non-boolean `positive` in an effect (the list checker reads its truth value).
            _skill(d, "Goto")["outcomes"][0]["effects"][1]["positive"] = 1

        def atom_positive(d):
            # A non-boolean `positive` in a case atom (the list checker does not read it).
            _skill(d, "ClearJam")["outcome_cases"][0]["when"][0]["positive"] = "yes"

        def predicate_fluent(d):
            # `"fluent": 1`: the interface check compares 1 == True as equal in Python, so the
            # fixed predicate field passes; "fluent": "yes" would be caught by the interface.
            d["domain"]["predicates"][0]["fluent"] = 1

        def predicate_observable(d):
            # `"observable": 1` on an observable predicate: same reason as `fluent`.
            d["domain"]["predicates"][0]["observable"] = 1

        def label_name(d):
            # An outcome label that is not a name. (A bad channel symbol is fixed by the
            # interface, which catches it; see TestInterfaceCheck.)
            s = _skill(d, "CooperateOpen")
            s["outcomes"][1]["label"] = "not stuck"
            s["outcome_cases"][1]["distribution"]["bernoulli"]["else"] = "not stuck"

        def parameter_key(d):
            # An unknown key inside a parameter.
            d["domain"]["parameters"][0]["description"] = "the jam prior"

        def case_key(d):
            # An unknown key inside a case.
            _skill(d, "Goto")["outcome_cases"][0]["why"] = "corridor"

        def outcome_key(d):
            # An unknown key inside an outcome.
            _skill(d, "Goto")["outcomes"][1]["note"] = "blocked"

        def atom_key(d):
            # An unknown key inside an atom.
            _skill(d, "ClearJam")["outcome_cases"][0]["when"][0]["why"] = "wedged first"

        def hidden_prior_type(d):
            # A hidden-prior literal whose argument has the wrong type.
            d["problem"]["hidden_prior"][0]["literal"]["args"] = ["A"]

        gaps = (equals_types, effect_positive, atom_positive, predicate_fluent,
                predicate_observable, label_name, parameter_key, case_key, outcome_key,
                atom_key, hidden_prior_type)
        for make in gaps:
            with self.subTest(make.__name__):
                doc = copy.deepcopy(WEDGE_DOC)
                make(doc)
                self.assertEqual(gen.check_document(doc, WEDGE_INTERFACE), [])
                with self.assertRaises(Exception) as refused:
                    gen.accept(doc, STAMP)
                checked = gen.check_answer(json.dumps(doc), STAMP, WEDGE_INTERFACE)
                self.assertEqual(checked.problems, (str(refused.exception),))
                self.assertTrue(checked.disagreement)
                self.assertIsNone(checked.domain)

    def test_unknown_skill_key_in_rules_only_mode(self):
        # Another gap: the list checker reads no key list; the IR's reader refuses unknown keys.
        doc = copy.deepcopy(WEDGE_DOC)
        _skill(doc, "Enter")["duration"] = 3
        self.assertEqual(gen.rule_problems(doc), [])
        checked = gen.check_answer(json.dumps(doc), STAMP)
        self.assertTrue(checked.disagreement)
        self.assertEqual(checked.problems,
                         ("skill: missing keys [], unknown keys ['duration']",))
        self.assertNotEqual(gen.interface_problems(doc, WEDGE_INTERFACE), [])


# ── the stamp ───────────────────────────────────────────────────────────────────────────────
class TestStamp(unittest.TestCase):
    def test_the_label_is_a_file_name_and_the_source_keeps_the_model(self):
        slugs = {"gemma4:31b-cloud": "gemma4-31b-cloud", "glm-5.3:cloud": "glm-5-3-cloud",
                 "kimi-k3:cloud": "kimi-k3-cloud"}
        for model, slug in slugs.items():
            with self.subTest(model):
                self.assertEqual(gen.model_slug(model), slug)
                stamp = gen.stamp_for("coopgrid-wedge-po", model, 3, "ab" * 32)
                self.assertEqual(str(stamp.version), f"coopgrid-wedge-po-gen-{slug}-s03.r0")
                self.assertRegex(stamp.version.label, r"\A[A-Za-z0-9_-]+\Z")
                self.assertEqual(stamp.source,
                                 f"generated by {model}, sample 3, prompt {'ab' * 6}")
                domain, _ = gen.accept(WEDGE_DOC, stamp)
                self.assertEqual(domain.model_version, stamp.version)
                again = DomainIR.from_canonical(domain.canonical())
                self.assertEqual(again.digest(), domain.digest())
                self.assertEqual(again.provenance.source, stamp.source)


# ── 10. the recorded writer ─────────────────────────────────────────────────────────────────
REQUEST = gen.write_request(WEDGE_INTERFACE, "a description", LAMP_DOC)


class TestRecordedWriter(unittest.TestCase):
    def test_exact_match_and_miss(self):
        writer = gen.RecordedWriter.of({(REQUEST, 1): "one", (REQUEST, 2): "two"})
        self.assertEqual(writer.complete(REQUEST, 1), "one")
        self.assertEqual(writer.complete(REQUEST, 2), "two")
        with self.assertRaises(gen.UnrecordedRequestError):
            writer.complete(REQUEST, 3)
        other = gen.WriteRequest(REQUEST.instructions, REQUEST.example_interface,
                                 REQUEST.example_model, REQUEST.interface, "a description.")
        with self.assertRaises(gen.UnrecordedRequestError):
            writer.complete(other, 1)
        revise = gen.ReviseRequest(REQUEST, "one", "problems")
        with self.assertRaises(gen.UnrecordedRequestError):
            writer.complete(revise, 1)

    def test_the_key_is_canonical(self):
        shuffled = json.dumps(dict(reversed(list(REQUEST.canonical().items()))), indent=2)
        self.assertNotEqual(shuffled, REQUEST.key())
        writer = gen.RecordedWriter(((shuffled, 1, "answer"),))
        self.assertEqual(writer.complete(REQUEST, 1), "answer")
        self.assertEqual(json.loads(REQUEST.key())["kind"], "write")
        self.assertEqual(json.loads(gen.ReviseRequest(REQUEST, "a", "p").key())["kind"],
                         "revise")

    def test_the_write_request(self):
        lamp = json.loads(REQUEST.example_model)
        self.assertEqual(lamp["domain"]["model_version"], gen.PLACEHOLDER_VERSION)
        self.assertEqual(lamp["domain"]["provenance"], gen.PLACEHOLDER_PROVENANCE)
        lamp["domain"]["model_version"] = LAMP_DOC["domain"]["model_version"]
        lamp["domain"]["provenance"] = LAMP_DOC["domain"]["provenance"]
        self.assertEqual(lamp, LAMP_DOC)
        lamp_interface = json.loads(REQUEST.example_interface)
        self.assertEqual(lamp_interface["domain"]["name"], "lamp-fault-po")
        self.assertEqual(json.loads(REQUEST.interface), WEDGE_INTERFACE)
        self.assertEqual(REQUEST.instructions, gen.INSTRUCTIONS)
        self.assertEqual(REQUEST.description, "a description")
        self.assertEqual(gen.interface_problems(json.loads(REQUEST.example_model),
                                                lamp_interface), [])


# ── 11. the fitter's vocabulary guarantee (ADR decision 7) ──────────────────────────────────
NEVER_WEDGES_UNEXPLAINED = 2


class TestFitterVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = t8_data.stream(0, 20)

    def unexplained(self, doc: Dict[str, Any]) -> int:
        self.assertEqual(gen.check_document(doc, WEDGE_INTERFACE), [])
        domain, problem = gen.accept(doc, STAMP)
        return fit_parameters(domain, problem, self.episodes,
                              version=ModelVersion(1, "t9-test")).unexplained

    def test_structures_that_pass_every_check_can_be_fitted(self):
        # The true structure: the data are its own, so nothing is unexplained.
        self.assertEqual(self.unexplained(WEDGE_DOC), 0)

        # A pull never wedges (the CoopGrid-Jam-PO behaviour): on a jammed door the pull is
        # deterministically `stuck`; the `wedge` outcome stays declared and unused. In the data
        # a pull on a jammed door wedges it, a post-state this structure gives probability 0.
        never = copy.deepcopy(WEDGE_DOC)
        _skill(never, "CooperateOpen")["outcome_cases"][0]["distribution"] = {
            "deterministic": "stuck"}
        self.assertEqual(self.unexplained(never), NEVER_WEDGES_UNEXPLAINED)

        # One shake parameter for both cases: coarser, but it contradicts no single transition.
        one = copy.deepcopy(WEDGE_DOC)
        for case in _skill(one, "ClearJam")["outcome_cases"]:
            if "bernoulli" in case["distribution"]:
                case["distribution"]["bernoulli"]["p"] = {"parameter": "shake_success"}
        one["domain"]["parameters"] = [q for q in one["domain"]["parameters"]
                                       if q["name"] != "wedged_shake_success"]
        self.assertEqual(self.unexplained(one), 0)

        # Inspect allowed anywhere: looser than the backend; exploration never tries the extra
        # calls, so the data cannot reject it.
        anywhere = copy.deepcopy(WEDGE_DOC)
        _skill(anywhere, "Inspect")["negative_preconditions"] = [
            {"name": "open", "args": ["door"]}]
        self.assertEqual(self.unexplained(anywhere), 0)

        # Inspect only at a handle (the interface fixes Inspect(agent, door), so the handle is
        # a constant: handle_left): the recorded inspections from the hall are not applicable.
        handle = copy.deepcopy(anywhere)
        _skill(handle, "Inspect")["preconditions"] = [
            {"name": "at", "args": ["agent", "handle_left"]}]
        self.assertEqual(self.unexplained(handle), 69)


if __name__ == "__main__":
    unittest.main()
