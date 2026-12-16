"""Model generation: the LLM writes the structure, the checks decide whether it is usable
(thesis phase T9; ADR `docs/decisions/T9_GENERATION.md`, decisions 1-6).

Standard library, `shared` and `pomdp` only. No LLM library: the LLM is reached through the
`ModelWriter` protocol, and the one implementation here is the `RecordedWriter`, a table of
recorded answers. The opt-in DSPy writer lives outside the guarded packages.

    interface_of(domain, problem)   the declaration part of a model, fixed for the LLM (decision 1)
    INSTRUCTIONS                    part 1 of the prompt (decision 2)
    WriteRequest, ReviseRequest     the two request kinds; `key()` is the canonical JSON (decision 3)
    extract(text)                   the JSON object of a reply (decision 4, step 1)
    rule_problems(document)         the IR rules as a list (step 2; ported from the G0 spike's
                                    `validate.py`, problem wording kept)
    interface_problems(...)         the interface check (step 3)
    generation_problems(document)   the generation rules G1-G3 (step 4)
    accept(document, stamp)         stamp and load through `shared.skill_ir` and `check_dbn`
                                    (step 5; decision 6)
    feedback_text(problems, ...)    the problems text of the revise request (decision 5)
    generate(...)                   write, check, at most one revise, accept or reject

Steps 3 and 4 need an interface. Without one ("rules only") they are skipped; that mode
replays the G0 and T2e answers, which were written without an interface.

`shared.skill_ir` is the authority: a sample is usable only if `accept` loads it. If it refuses
a document that steps 1-4 passed, its message is the one problem of the round and the round's
`disagreement` flag is set.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Protocol, Set, Tuple, Union

from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion

from pomdp.dbn import check_dbn

#: The placeholders the interface carries for the LLM to copy; `accept` overwrites both.
PLACEHOLDER_VERSION = "generated.r0"
PLACEHOLDER_PROVENANCE: Dict[str, str] = {"source": "generated",
                                          "model_version": PLACEHOLDER_VERSION}

#: Part 1 of the prompt: the first paragraph and rules F1-F11 of
#: `docs/thesis/spikes/g0_structure/prompt.md`, with F5, F7, F9 and F11 replaced by the text of
#: ADR T9 decision 2 (F5 and F7 as Amendment 3 extended them).
INSTRUCTIONS = """You are a POMDP modeling engineer. Convert the ENVIRONMENT DESCRIPTION below into a factored
POMDP model written ONLY as one JSON object {"domain": {...}, "problem": {...}} in the MAAOS
skill-IR format. A deterministic compiler (not you) turns it into tables for a POMDP solver, and
a statistical fitter (not you) estimates every probability from data. YOUR JOB IS STRUCTURE.

FORMAT RULES
F1  domain keys: name, model_version, types, constants, parameters, observation_channels,
    predicates, skills, provenance. problem keys: name, domain, objects, init, hidden_prior,
    goal, rewards, discount.
F2  Every object you mention is a constant {"name","type"} with a declared type.
F3  Predicates are boolean: {"name","param_types","fluent"} plus "observable": false for a
    variable that is never shown. fluent=false means the value never changes.
F4  A skill has "name", "parameters" (names), "parameter_types" (parallel types),
    "preconditions" and optional "negative_preconditions" (lists of {"name","args"}), and either
    plain "effects" (one certain outcome) or "outcomes": [{"label","effects"}] with
    "outcome_label" naming the outcome a planner should hope for. An effect is
    {"predicate": {"name","args"}, "positive": true|false}. Args are parameter names or constants.
F5  "*" as an argument is allowed ONLY in a negative precondition (no grounding holds) or a
    negative effect (delete every grounding), e.g. not at(agent, *) before adding at(agent, place).
    An effect changes only the literals it names; every other literal stays as it was. A skill
    that moves an object MUST therefore delete the old position first, with
    {"predicate": {"name": "at", "args": ["agent", "*"]}, "positive": false}, and then add the
    new position. Without the delete the object is at two places at once.
F6  Hidden (observable=false) predicates must NEVER appear in preconditions. They may appear in
    outcome cases, effects and observation cases.
F7  With two or more outcomes, give "outcome_cases": a decision list
    [{"when": [atoms], "distribution": D}]. The first case whose atoms all hold is used. The
    list MUST end with a case whose "when" is the empty list []. Write this catch-all case even
    when the earlier cases already cover every situation.
    An atom is {"literal": {"name","args"}, "positive": bool} or {"equals": [parameter, constant]}.
    "equals" is an atom, never a predicate.
    A rule about one particular object needs "equals" atoms on the skill's own parameters: they
    say WHO acts and ON WHAT. A literal says where ANOTHER object is. Example: "X cannot go to p
    while Y is at q" is the case {"when": [{"equals": ["agent", "X"]}, {"equals": ["place", "p"]},
    {"literal": {"name": "at", "args": ["Y", "q"]}, "positive": true}], "distribution":
    {"deterministic": <the outcome in which nothing changes>}}. A case without "equals" atoms
    applies to every object.
F8  D is {"deterministic": label} or
    {"bernoulli": {"p": {"parameter": name}, "then": label1, "else": label2}}.
    Every probability you were not given is a NAMED PARAMETER declared in "parameters" as
    {"name": ..., "prior": {"beta": ["1", "1"]}}. Never write a number for it.
F9  "observation_channels": [{"name", "symbols"}]; the first symbol is "none". A skill's
    "observation_cases" is an object {channel: decision list}. Each list follows F7 and MUST
    also end with a case whose "when" is []. Conditions are read on the state AFTER the skill.
    A channel that a skill does not mention reads "none". Positions and other observable
    predicates are observed automatically.
F10 problem: "init" = observable ground literals true at the start (static ones included);
    "hidden_prior" = [{"literal": {"name","args"}, "p": {"parameter": name}}];
    "goal" = ground literals; "rewards" = {"step": r, "skills": {skill: extra}, "goal": r} as
    exact fraction strings such as "-1/50"; "discount" as a fraction string.
F11 The INTERFACE is fixed. Copy these fields into your answer unchanged and in the same
    order: the domain's name, model_version, provenance, types, constants, observation_channels
    and predicates; each skill's name, parameters and parameter_types; the problem's name,
    domain, objects, init, goal, rewards and discount. You write: "parameters"; each skill's
    preconditions, negative_preconditions, outcomes (or effects), outcome_label, outcome_cases
    and observation_cases; and the problem's "hidden_prior". Add no skill, predicate, constant,
    type or channel. Output ONLY the JSON."""

#: How many problems the feedback text lists (T2e).
FEEDBACK_LIMIT = 12

_DOMAIN_KEYS = ("name", "model_version", "types", "constants", "parameters",
                "observation_channels", "predicates", "skills", "provenance")          # F1
_PROBLEM_KEYS = ("name", "domain", "objects", "init", "hidden_prior", "goal", "rewards",
                 "discount")                                                           # F1
_SKILL_KEYS = ("name", "parameters", "parameter_types", "preconditions",
               "negative_preconditions", "effects", "outcomes", "outcome_label",       # F4
               "outcome_cases",                                                        # F7
               "observation_cases")                                                    # F9
_DOMAIN_FIXED = ("name", "types", "constants", "observation_channels", "predicates")
_PROBLEM_FIXED = ("name", "domain", "objects", "init", "goal", "rewards", "discount")


# ── decision 1: the interface ───────────────────────────────────────────────────────────────
def interface_of(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
    """The declaration part of a declared domain and its problem, as JSON: no skill body, no
    parameter and no prior; placeholder `model_version` and `provenance`."""
    canon = domain.canonical()
    pcanon = problem.canonical()
    return {
        "domain": {
            "name": canon["name"],
            "model_version": PLACEHOLDER_VERSION,
            "provenance": dict(PLACEHOLDER_PROVENANCE),
            "types": list(canon["types"]),
            "constants": [c.canonical() for c in domain.constants],
            "observation_channels": [ch.canonical() for ch in domain.observation_channels],
            "predicates": canon["predicates"],
            "skills": [{"name": s["name"], "parameters": s["parameters"],
                        "parameter_types": s["parameter_types"]} for s in canon["skills"]],
        },
        "problem": {key: pcanon[key] for key in _PROBLEM_FIXED},
    }


def render(document: Any) -> str:
    """The text form of a JSON part of the prompt."""
    return json.dumps(document, indent=1)


# ── decision 3: the requests and the writer seam ────────────────────────────────────────────
def canonical_key(data: Any) -> str:
    """Canonical JSON: sorted keys, no spaces. Field order does not matter."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class WriteRequest:
    """Write a model: the instructions, the example (its interface and its model), the target's
    interface and description, all as text."""
    instructions: str
    example_interface: str
    example_model: str
    interface: str
    description: str

    def canonical(self) -> Dict[str, Any]:
        return {"kind": "write", "instructions": self.instructions,
                "example_interface": self.example_interface,
                "example_model": self.example_model,
                "interface": self.interface, "description": self.description}

    def key(self) -> str:
        return canonical_key(self.canonical())


@dataclass(frozen=True)
class ReviseRequest:
    """Revise a model: the write request, the previous answer and the problems text."""
    write: WriteRequest
    previous_answer: str
    problems: str

    def canonical(self) -> Dict[str, Any]:
        return {"kind": "revise", "write": self.write.canonical(),
                "previous_answer": self.previous_answer, "problems": self.problems}

    def key(self) -> str:
        return canonical_key(self.canonical())


Request = Union[WriteRequest, ReviseRequest]


#: The block headings of the one-user-message layout (ADR T9 decision 3, Amendment 3).
EXAMPLE_INTERFACE_HEADING = "EXAMPLE INTERFACE (a different domain)"
EXAMPLE_MODEL_HEADING = "EXAMPLE MODEL (written for the example's INTERFACE)"
INTERFACE_HEADING = "INTERFACE"
DESCRIPTION_HEADING = "ENVIRONMENT DESCRIPTION"


def _user_message(request: WriteRequest) -> Dict[str, str]:
    blocks = [request.instructions,
              EXAMPLE_INTERFACE_HEADING + "\n" + request.example_interface,
              EXAMPLE_MODEL_HEADING + "\n" + request.example_model,
              INTERFACE_HEADING + "\n" + request.interface,
              DESCRIPTION_HEADING + "\n" + request.description]
    return {"role": "user", "content": "\n\n".join(blocks)}


def messages_of(request: Request) -> List[Dict[str, str]]:
    """The chat messages of a request (ADR T9 Amendment 3, item 1). A write request is ONE user
    message: the instructions, then each part under its heading line, blocks separated by a blank
    line. A revise request is three messages: that user message, the previous answer as the
    assistant's message and the problems text as a second user message. No system message."""
    if isinstance(request, ReviseRequest):
        return [_user_message(request.write),
                {"role": "assistant", "content": request.previous_answer},
                {"role": "user", "content": request.problems}]
    return [_user_message(request)]


def prompt_hash(request: WriteRequest) -> str:
    """The sha256 of the write request's key (the four prompt parts)."""
    return hashlib.sha256(request.key().encode("utf-8")).hexdigest()


def write_request(interface: Mapping[str, Any], description: str,
                  example: Mapping[str, Any], *, instructions: str = INSTRUCTIONS
                  ) -> WriteRequest:
    """The write request for a target `interface` and `description`. `example` is a domain
    document {"domain", "problem"}; the request carries its interface and, as its model, the
    document with the interface's placeholder `model_version` and `provenance` (F11)."""
    example_domain = DomainIR.from_canonical(example["domain"])
    example_problem = ProblemIR.from_canonical(example["problem"])
    model = copy.deepcopy(dict(example))
    model["domain"] = _with_bookkeeping(model["domain"], PLACEHOLDER_VERSION,
                                        dict(PLACEHOLDER_PROVENANCE))
    return WriteRequest(instructions=instructions,
                        example_interface=render(interface_of(example_domain, example_problem)),
                        example_model=render(model),
                        interface=render(interface), description=description)


class ModelWriter(Protocol):
    """The LLM seam: one answer per call. `sample` is the sample number (the seed, 1..K)."""

    def complete(self, request: Request, sample: int, /) -> str: ...


class UnrecordedRequestError(LookupError):
    """The recorded writer has no answer for this (request, sample)."""

    def __init__(self, key: str, sample: int) -> None:
        super().__init__(f"no recorded answer for sample {sample}; request key: {key[:200]}")
        self.key = key
        self.sample = sample


@dataclass(frozen=True)
class RecordedWriter:
    """A table from (request key, sample) to the answer. Exact match; a miss raises. A key given
    as JSON text is made canonical, so its field order does not matter."""
    answers: Tuple[Tuple[str, int, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "answers", tuple(
            (canonical_key(json.loads(key)), int(sample), str(answer))
            for key, sample, answer in self.answers))

    @classmethod
    def of(cls, recorded: Mapping[Tuple[Request, int], str]) -> "RecordedWriter":
        return cls(tuple((request.key(), sample, answer)
                         for (request, sample), answer in recorded.items()))

    def complete(self, request: Request, sample: int, /) -> str:
        key = request.key()
        for k, s, answer in self.answers:
            if k == key and s == sample:
                return answer
        raise UnrecordedRequestError(key, sample)


# ── decision 4, step 1: extract ─────────────────────────────────────────────────────────────
_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S)


class ExtractError(ValueError):
    """The reply holds no JSON object."""


def extract(text: str) -> Any:
    """The JSON object of a reply: a fenced block if there is one, otherwise the text from the
    first `{` to the last `}`. Raises `ExtractError` with the JSON reader's message."""
    text = text.strip()
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise ExtractError(str(e)) from None


# ── decision 4, step 2: the IR rules as a list (ported from the G0 spike's validate.py) ─────
_WILD = "*"


def _frac(x: Any) -> Fraction:
    if not isinstance(x, str):
        raise ValueError(f"number {x!r} must be a string")
    return Fraction(x)


def rule_problems(document: Any) -> List[str]:
    """Every IR rule problem of a document at once. Never raises on malformed input: anything
    the rules do not anticipate is reported."""
    try:
        return _rule_problems(document)
    except Exception as e:  # a generated document can be malformed in ways no rule names
        return [f"malformed document: {e!r}"]


def _rule_problems(doc: Any) -> List[str]:  # noqa: C901 - a flat rule list reads best here
    errs: List[str] = []
    if not isinstance(doc, dict) or not isinstance(doc.get("domain"), dict) \
            or not isinstance(doc.get("problem"), dict):
        return ["top level must be {\"domain\": {...}, \"problem\": {...}}"]
    d, p = doc["domain"], doc["problem"]
    types = d.get("types") or []
    if not isinstance(types, list) or not types:
        errs.append("domain.types missing")
        types = []
    consts: Dict[str, str] = {}
    for c in d.get("constants", []) or []:
        try:
            if c["type"] not in types:
                errs.append(f"constant {c['name']}: unknown type {c['type']}")
            if c["name"] in consts:
                errs.append(f"duplicate constant {c['name']}")
            consts[c["name"]] = c["type"]
        except (KeyError, TypeError):
            errs.append(f"bad constant {c!r}")
    params: Set[str] = set()
    for q in d.get("parameters", []) or []:
        try:
            if q["name"] in params:
                errs.append(f"duplicate parameter {q['name']}")
            params.add(q["name"])
            a, b = q["prior"]["beta"]
            if _frac(a) <= 0 or _frac(b) <= 0:
                errs.append(f"parameter {q['name']}: beta prior must be positive")
            if "value" in q and not 0 < _frac(q["value"]) < 1:
                errs.append(f"parameter {q['name']}: value must be strictly between 0 and 1")
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            errs.append(f"bad parameter {q!r}: {e}")
    channels: Dict[str, List[str]] = {}
    for ch in d.get("observation_channels", []) or []:
        try:
            syms = list(ch["symbols"])
            if ch["name"] in channels:
                errs.append(f"duplicate channel {ch['name']}")
            if len(syms) < 2 or len(set(syms)) != len(syms):
                errs.append(f"channel {ch['name']}: needs two or more distinct symbols")
            channels[ch["name"]] = syms
        except (KeyError, TypeError):
            errs.append(f"bad channel {ch!r}")
    preds: Dict[str, Dict[str, Any]] = {}
    for pr in d.get("predicates", []) or []:
        try:
            if pr["name"] in preds:
                errs.append(f"duplicate predicate {pr['name']}")
            for t in pr["param_types"]:
                if t not in types:
                    errs.append(f"predicate {pr['name']}: unknown type {t}")
            preds[pr["name"]] = {"types": list(pr["param_types"]),
                                 "fluent": bool(pr.get("fluent", True)),
                                 "hidden": pr.get("observable", True) is False}
        except (KeyError, TypeError):
            errs.append(f"bad predicate {pr!r}")

    def check_args(where: str, lit: Any, ptypes: Dict[str, str], wild_ok: bool) -> str:
        if not isinstance(lit, dict) or "name" not in lit:
            errs.append(f"{where}: bad literal {lit!r}")
            return ""
        if not isinstance(lit["name"], str):
            errs.append(f"{where}: predicate name {lit['name']!r} must be a string")
            return ""
        decl = preds.get(lit["name"])
        if decl is None:
            errs.append(f"{where}: undeclared predicate {lit['name']}")
            return ""
        args = list(lit.get("args", []))
        if len(args) != len(decl["types"]):
            errs.append(f"{where}: {lit['name']} arity {len(args)}, declared {len(decl['types'])}")
            return str(lit["name"])
        for arg, want in zip(args, decl["types"]):
            if not isinstance(arg, str):
                errs.append(f"{where}: {lit['name']} argument {arg!r} must be a name")
                continue
            if arg == _WILD:
                if not wild_ok:
                    errs.append(f"{where}: wildcard not allowed here")
                continue
            got = ptypes.get(arg) or consts.get(arg)
            if got is None:
                errs.append(
                    f"{where}: {lit['name']} argument {arg!r} is not a parameter or constant")
            elif got != want:
                errs.append(f"{where}: {lit['name']} argument {arg!r} has type {got}, needs {want}")
        return str(lit["name"])

    def check_dist(where: str, dist: Any, labels: List[Any]) -> None:
        if not isinstance(dist, dict) or len(dist) != 1:
            errs.append(f"{where}: bad distribution {dist!r}")
            return
        if "deterministic" in dist:
            if dist["deterministic"] not in labels:
                errs.append(f"{where}: unknown label {dist['deterministic']!r}")
            return
        bern = dist.get("bernoulli")
        if not isinstance(bern, dict):
            errs.append(f"{where}: unknown distribution form {list(dist)}")
            return
        for k in ("then", "else"):
            if bern.get(k) not in labels:
                errs.append(f"{where}: unknown label {bern.get(k)!r}")
        if bern.get("then") == bern.get("else"):
            errs.append(f"{where}: bernoulli labels must differ")
        pp = bern.get("p")
        if isinstance(pp, dict) and "parameter" in pp:
            if pp["parameter"] not in params:
                errs.append(f"{where}: undeclared parameter {pp['parameter']}")
        elif isinstance(pp, dict) and "value" in pp:
            try:
                if not 0 < _frac(pp["value"]) < 1:
                    errs.append(f"{where}: constant probability must be strictly between 0 and 1")
            except (ValueError, ZeroDivisionError):
                errs.append(f"{where}: bad constant {pp['value']!r}")
        else:
            errs.append(f"{where}: bad bernoulli p {pp!r}")

    def check_cases(where: str, cases: Any, ptypes: Dict[str, str], labels: List[Any]) -> None:
        if not isinstance(cases, list) or not cases:
            errs.append(f"{where}: decision list must be a non-empty list")
            return
        for i, c in enumerate(cases):
            if not isinstance(c, dict):
                errs.append(f"{where}[{i}]: bad case")
                continue
            when = c.get("when", [])
            if i == len(cases) - 1 and when:
                errs.append(f"{where}: last case must have an empty 'when'")
            for atom in when or []:
                if isinstance(atom, dict) and "equals" in atom:
                    try:
                        par, con = atom["equals"]
                        if par not in ptypes or con not in consts:
                            errs.append(f"{where}[{i}]: bad equals {atom['equals']!r}")
                    except (TypeError, ValueError):
                        errs.append(f"{where}[{i}]: bad equals {atom!r}")
                elif isinstance(atom, dict) and "literal" in atom:
                    check_args(f"{where}[{i}]", atom["literal"], ptypes, wild_ok=False)
                else:
                    errs.append(f"{where}[{i}]: bad atom {atom!r}")
            check_dist(f"{where}[{i}]", c.get("distribution"), labels)

    skill_names: Set[str] = set()
    for s in d.get("skills", []) or []:
        if not isinstance(s, dict) or "name" not in s:
            errs.append(f"bad skill {s!r}")
            continue
        n = s["name"]
        if n in skill_names:
            errs.append(f"duplicate skill {n}")
        skill_names.add(n)
        names, ptys = list(s.get("parameters", [])), list(s.get("parameter_types", []))
        if len(names) != len(ptys) or len(set(names)) != len(names):
            errs.append(f"{n}: parameters and parameter_types must be parallel and unique")
        for t in ptys:
            if t not in types:
                errs.append(f"{n}: unknown parameter type {t}")
        ptypes = dict(zip(names, ptys))
        for lit in s.get("preconditions", []) or []:
            if preds.get(check_args(f"{n}.pre", lit, ptypes, wild_ok=False), {}).get("hidden"):
                errs.append(f"{n}: hidden predicate {lit['name']} in a precondition")
        for lit in s.get("negative_preconditions", []) or []:
            if preds.get(check_args(f"{n}.negpre", lit, ptypes, wild_ok=True), {}).get("hidden"):
                errs.append(f"{n}: hidden predicate {lit['name']} in a precondition")

        def check_effects(where: str, effects: Any) -> None:
            for e in effects or []:
                try:
                    name = check_args(where, e["predicate"], ptypes, wild_ok=not e["positive"])
                except (KeyError, TypeError):
                    errs.append(f"{where}: bad effect {e!r}")
                    continue
                if name and not preds[name]["fluent"]:
                    errs.append(f"{where}: effect on static predicate {name}")
        outcomes = s.get("outcomes") or []
        if outcomes:
            if s.get("effects"):
                errs.append(f"{n}: outcomes together with plain effects")
            labels = [o.get("label") for o in outcomes if isinstance(o, dict)]
            if len(set(labels)) != len(labels):
                errs.append(f"{n}: duplicate outcome labels")
            if s.get("outcome_label") not in labels:
                errs.append(f"{n}: outcome_label must name one of the outcomes")
            for o in outcomes:
                check_effects(f"{n}.{o.get('label')}", o.get("effects"))
            if len(outcomes) >= 2:
                if not s.get("outcome_cases"):
                    errs.append(f"{n}: two or more outcomes need outcome_cases")
                else:
                    check_cases(f"{n}.outcome_cases", s["outcome_cases"], ptypes, labels)
            elif s.get("outcome_cases"):
                errs.append(f"{n}: a single outcome takes no outcome_cases")
        else:
            check_effects(f"{n}.effects", s.get("effects"))
            if s.get("outcome_cases"):
                errs.append(f"{n}: outcome_cases without outcomes")
        obs = s.get("observation_cases") or {}
        if not isinstance(obs, dict):
            errs.append(f"{n}: observation_cases must be an object keyed by channel")
            obs = {}
        for ch, cases in obs.items():
            if ch not in channels:
                errs.append(f"{n}: undeclared channel {ch}")
                continue
            check_cases(f"{n}.obs.{ch}", cases, ptypes, list(channels[ch]))

    objects = dict(consts)
    for o in p.get("objects", []) or []:
        try:
            objects[o["name"]] = o["type"]
        except (KeyError, TypeError):
            errs.append(f"bad problem object {o!r}")

    def check_ground(where: str, lit: Any) -> str:
        if not isinstance(lit, dict) or lit.get("name") not in preds:
            errs.append(f"{where}: bad or undeclared literal {lit!r}")
            return ""
        for a in lit.get("args", []):
            if a not in objects:
                errs.append(f"{where}: unknown object {a!r}")
        if len(lit.get("args", [])) != len(preds[lit["name"]]["types"]):
            errs.append(f"{where}: arity mismatch for {lit['name']}")
        return str(lit["name"])
    for lit in p.get("init", []) or []:
        if preds.get(check_ground("init", lit), {}).get("hidden"):
            errs.append(f"init: hidden literal {lit['name']}")
    seen: Set[str] = set()
    for h in p.get("hidden_prior", []) or []:
        try:
            name = check_ground("hidden_prior", h["literal"])
            key = repr(h["literal"])
            if key in seen:
                errs.append("hidden_prior: literal listed twice")
            seen.add(key)
            if name and not preds[name]["hidden"]:
                errs.append(f"hidden_prior: {name} is observable")
            pp = h["p"]
            if "parameter" in pp and pp["parameter"] not in params:
                errs.append(f"hidden_prior: undeclared parameter {pp['parameter']}")
        except (KeyError, TypeError):
            errs.append(f"bad hidden_prior entry {h!r}")
    if not p.get("goal"):
        errs.append("problem.goal missing")
    for lit in p.get("goal", []) or []:
        check_ground("goal", lit)
    try:
        r = p["rewards"]
        _frac(r["step"])
        _frac(r["goal"])
        for k, v in (r.get("skills") or {}).items():
            _frac(v)
            if k not in skill_names:
                errs.append(f"rewards.skills: unknown skill {k}")
        if not 0 < _frac(p["discount"]) < 1:
            errs.append("discount must be strictly between 0 and 1")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        errs.append(f"rewards/discount: {e!r}")
    return errs


# ── decision 4, step 3: the interface check ─────────────────────────────────────────────────
def interface_problems(document: Any, interface: Mapping[str, Any]) -> List[str]:
    """Ordered equality of every fixed field of the interface, with the IR's defaults filled in
    on both sides; the keys a skill (F4, F7, F9), the domain and the problem (F1) may carry.
    `model_version` and `provenance` are placeholders and are not compared. Never raises."""
    try:
        return _interface_problems(document, interface)
    except Exception as e:  # a generated document can be malformed in ways no rule names
        return [f"malformed document: {e!r}"]


def _with_defaults(field: str, value: Any) -> Any:
    """A fixed field with the IR's defaults filled in."""
    if field == "predicates" and isinstance(value, list):
        out = []
        for p in value:
            if isinstance(p, dict):
                p = dict(p)
                p.setdefault("fluent", True)
                p.setdefault("observable", True)
            out.append(p)
        return out
    if field in ("init", "goal") and isinstance(value, list):
        return [dict(lit, args=lit.get("args", [])) if isinstance(lit, dict) else lit
                for lit in value]
    if field == "rewards" and isinstance(value, dict):
        return dict(value, skills=value.get("skills", {}))
    return value


_DEFAULT_EMPTY = ("constants", "observation_channels", "objects", "init")


def _compare(where: str, got: Mapping[str, Any], want: Mapping[str, Any],
             fields: Tuple[str, ...]) -> List[str]:
    errs = []
    for f in fields:
        if f not in got and f not in _DEFAULT_EMPTY:
            errs.append(f"{where}.{f} is missing; copy it from the INTERFACE")
            continue
        value = got.get(f, [])
        if _with_defaults(f, value) != _with_defaults(f, want[f]):
            errs.append(f"{where}.{f} differs from the INTERFACE; it must be "
                        f"{json.dumps(want[f])}")
    return errs


def _interface_problems(doc: Any, interface: Mapping[str, Any]) -> List[str]:
    if not isinstance(doc, dict) or not isinstance(doc.get("domain"), dict) \
            or not isinstance(doc.get("problem"), dict):
        return []                      # the rule list reports the top level
    d, p = doc["domain"], doc["problem"]
    want_d, want_p = interface["domain"], interface["problem"]
    errs: List[str] = []
    for where, keys, allowed in (("domain", d, _DOMAIN_KEYS), ("problem", p, _PROBLEM_KEYS)):
        for k in keys:
            if k not in allowed:
                errs.append(f"{where}: key {k!r} is not allowed (F1)")
    errs += _compare("domain", d, want_d, _DOMAIN_FIXED)

    want_skills = [s["name"] for s in want_d["skills"]]
    skills = d.get("skills")
    if not isinstance(skills, list):
        errs.append("domain.skills is missing; copy the skills of the INTERFACE")
        skills = []
    got = [s for s in skills if isinstance(s, dict)]
    got_names = [s.get("name") for s in got]
    for name in want_skills:
        if name not in got_names:
            errs.append(f"skill {name} is missing; the INTERFACE lists it")
    for name in got_names:
        if name not in want_skills:
            errs.append(f"skill {name} is not in the INTERFACE")
    common = [n for n in got_names if n in want_skills]
    if common != [n for n in want_skills if n in got_names]:
        errs.append(f"domain.skills are not in the order of the INTERFACE: {want_skills}")
    wanted = {s["name"]: s for s in want_d["skills"]}
    for s in got:
        name = s.get("name")
        for k in s:
            if k not in _SKILL_KEYS:
                errs.append(f"{name}: key {k!r} is not allowed in a skill (F4, F7, F9)")
        if name in wanted:
            for f in ("parameters", "parameter_types"):
                if s.get(f) != wanted[name][f]:
                    errs.append(f"{name}.{f} differs from the INTERFACE; it must be "
                                f"{json.dumps(wanted[name][f])}")
    errs += _compare("problem", p, want_p, _PROBLEM_FIXED)
    return errs


# ── decision 4, step 4: the generation rules ────────────────────────────────────────────────
def generation_problems(document: Any) -> List[str]:
    """(G1) no parameter has a value; (G2) every Beta prior has a + b at most 2; (G3) every
    probability names a parameter. Never raises."""
    try:
        return _generation_problems(document)
    except Exception as e:  # a generated document can be malformed in ways no rule names
        return [f"malformed document: {e!r}"]


def _named(p: Any) -> bool:
    return isinstance(p, dict) and "parameter" in p


def _generation_problems(doc: Any) -> List[str]:
    if not isinstance(doc, dict) or not isinstance(doc.get("domain"), dict) \
            or not isinstance(doc.get("problem"), dict):
        return []
    d, p = doc["domain"], doc["problem"]
    errs: List[str] = []
    for q in d.get("parameters") or []:
        if not isinstance(q, dict):
            continue
        name = q.get("name")
        if "value" in q:
            errs.append(f"parameter {name}: has a value; the description gives no number, so "
                        f"leave every value to the fitter (G1)")
        prior = q.get("prior")
        beta = prior.get("beta") if isinstance(prior, dict) else None
        if isinstance(beta, list) and len(beta) == 2:
            try:
                total = _frac(beta[0]) + _frac(beta[1])
            except (ValueError, ZeroDivisionError):
                continue
            if total > 2:
                errs.append(f"parameter {name}: the prior Beta({beta[0]}, {beta[1]}) has "
                            f"a + b above 2; use [\"1\", \"1\"] (G2)")

    def cases(where: str, listed: Any) -> None:
        for i, c in enumerate(listed if isinstance(listed, list) else []):
            dist = c.get("distribution") if isinstance(c, dict) else None
            bern = dist.get("bernoulli") if isinstance(dist, dict) else None
            if isinstance(bern, dict) and not _named(bern.get("p")):
                errs.append(f"{where}[{i}]: the probability is not a named parameter (G3)")
    for s in d.get("skills") or []:
        if not isinstance(s, dict):
            continue
        n = s.get("name")
        cases(f"{n}.outcome_cases", s.get("outcome_cases"))
        obs = s.get("observation_cases")
        for ch, listed in (obs.items() if isinstance(obs, dict) else ()):
            cases(f"{n}.obs.{ch}", listed)
    for i, h in enumerate(p.get("hidden_prior") or []):
        if isinstance(h, dict) and not _named(h.get("p")):
            errs.append(f"hidden_prior[{i}]: the probability is not a named parameter (G3)")
    return errs


def check_document(document: Any, interface: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Steps 2-4, joined. Without an interface only step 2 runs (rules only)."""
    errs = rule_problems(document)
    if interface is not None:
        errs += interface_problems(document, interface)
        errs += generation_problems(document)
    return errs


# ── decision 4, step 5 and decision 6: stamp and accept ─────────────────────────────────────
@dataclass(frozen=True)
class Stamp:
    """The model version and provenance source the pipeline writes into a document."""
    version: ModelVersion
    source: str


_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def model_slug(model: str) -> str:
    """The model name safe as a file name: every character outside `[A-Za-z0-9_-]` becomes
    `-` (`gemma4:31b-cloud` -> `gemma4-31b-cloud`)."""
    return _UNSAFE.sub("-", model)


def stamp_for(domain_label: str, model: str, sample: int, prompt_sha256: str) -> Stamp:
    """`<domain label>-gen-<model slug>-s<NN>` at revision 0; the source names the exact model,
    the sample and the first 12 hex digits of the prompt hash."""
    label = f"{domain_label}-gen-{model_slug(model)}-s{sample:02d}"
    return Stamp(version=ModelVersion(revision=0, label=label),
                 source=f"generated by {model}, sample {sample}, prompt {prompt_sha256[:12]}")


def _with_bookkeeping(domain: Mapping[str, Any], version: str,
                      provenance: Dict[str, str]) -> Dict[str, Any]:
    out = dict(domain)
    out["model_version"] = version
    out["provenance"] = dict(provenance)
    if isinstance(out.get("skills"), list):
        out["skills"] = [dict(s, provenance=dict(provenance))
                         if isinstance(s, dict) and "provenance" in s else s
                         for s in out["skills"]]
    return out


def stamped(document: Mapping[str, Any], stamp: Stamp) -> Dict[str, Any]:
    """A copy of `document` with the domain's `model_version` and every `provenance` replaced."""
    version = str(stamp.version)
    out = copy.deepcopy(dict(document))
    out["domain"] = _with_bookkeeping(out["domain"], version,
                                      {"source": stamp.source, "model_version": version})
    return out


def accept(document: Mapping[str, Any], stamp: Stamp) -> Tuple[DomainIR, ProblemIR]:
    """Stamp, then load through `DomainIR.from_canonical`, `ProblemIR.from_canonical`,
    `ProblemIR.validate` and `check_dbn`. Raises whatever they raise."""
    doc = stamped(document, stamp)
    domain = DomainIR.from_canonical(doc["domain"])
    problem = ProblemIR.from_canonical(doc["problem"])
    problem.validate(domain)
    check_dbn(domain)
    return domain, problem


# ── decision 5: the feedback text ───────────────────────────────────────────────────────────
def feedback_text(problems: List[str], *, interface: bool) -> str:
    """T2e's problems text; with an interface the reminder gains one sentence about it."""
    lines = "\n".join(f"- {p}" for p in problems[:FEEDBACK_LIMIT])
    more = (f"\n- ... and {len(problems) - FEEDBACK_LIMIT} more"
            if len(problems) > FEEDBACK_LIMIT else "")
    reminder = ("Fix exactly these problems and change nothing else. Remember: a decision list's "
                "LAST case must have \"when\": [] (an unconditional catch-all); \"equals\" is an "
                "atom {\"equals\": [parameter, constant]}, not a predicate; \"*\" is allowed only "
                "in a negative precondition or a negative effect. ")
    if interface:
        reminder += "Copy every INTERFACE field into your answer unchanged and in the same order. "
    return ("A deterministic checker of the MAAOS skill-IR rules found these problems in your "
            f"JSON:\n{lines}{more}\n\n{reminder}Output the complete corrected JSON object only.")


# ── the pipeline ────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Round:
    """One answer and its problems (empty: the round's document was accepted).
    `disagreement`: steps 1-4 found nothing and `shared.skill_ir` refused the document."""
    answer: str
    problems: Tuple[str, ...]
    disagreement: bool = False


@dataclass(frozen=True)
class Checked:
    """The verdict on one answer."""
    problems: Tuple[str, ...]
    disagreement: bool
    domain: Optional[DomainIR]
    problem: Optional[ProblemIR]


def check_answer(answer: str, stamp: Stamp,
                 interface: Optional[Mapping[str, Any]] = None) -> Checked:
    """Steps 1-5 on one answer."""
    try:
        document = extract(answer)
    except ExtractError as e:
        return Checked((f"the reply is not valid JSON: {e}",), False, None, None)
    problems = check_document(document, interface)
    if problems:
        return Checked(tuple(problems), False, None, None)
    try:
        domain, problem = accept(document, stamp)
    except Exception as e:  # the IR is the authority, whatever it raises
        return Checked((str(e),), True, None, None)
    return Checked((), False, domain, problem)


USABLE = "usable"
REJECTED = "rejected"


@dataclass(frozen=True)
class Generation:
    """One sample: every round, the verdict and, when usable, the candidate (no parameter
    values)."""
    sample: int
    stamp: Stamp
    rounds: Tuple[Round, ...]
    domain: Optional[DomainIR]
    problem: Optional[ProblemIR]

    @property
    def usable(self) -> bool:
        return self.domain is not None

    @property
    def verdict(self) -> str:
        return USABLE if self.usable else REJECTED

    @property
    def disagreement(self) -> bool:
        return any(r.disagreement for r in self.rounds)


def generate(writer: ModelWriter, request: WriteRequest, sample: int, *, model: str,
             domain_label: str, interface: Optional[Mapping[str, Any]] = None) -> Generation:
    """Write, check, revise at most once, accept or reject. Without `interface` only the IR
    rules are checked (rules only)."""
    stamp = stamp_for(domain_label, model, sample, prompt_hash(request))
    rounds: List[Round] = []
    answer = writer.complete(request, sample)
    checked = check_answer(answer, stamp, interface)
    rounds.append(Round(answer, checked.problems, checked.disagreement))
    if checked.problems:
        revise = ReviseRequest(request, answer,
                               feedback_text(list(checked.problems),
                                             interface=interface is not None))
        answer = writer.complete(revise, sample)
        checked = check_answer(answer, stamp, interface)
        rounds.append(Round(answer, checked.problems, checked.disagreement))
    return Generation(sample=sample, stamp=stamp, rounds=tuple(rounds),
                      domain=checked.domain, problem=checked.problem)


__all__ = [
    "ExtractError", "FEEDBACK_LIMIT", "Generation", "INSTRUCTIONS", "ModelWriter",
    "PLACEHOLDER_PROVENANCE", "PLACEHOLDER_VERSION", "REJECTED", "RecordedWriter",
    "Request", "ReviseRequest", "Round", "Checked", "Stamp", "USABLE",
    "UnrecordedRequestError", "WriteRequest", "accept", "canonical_key", "check_answer",
    "check_document", "extract", "feedback_text", "generate", "generation_problems",
    "interface_of", "interface_problems", "messages_of", "model_slug", "prompt_hash", "render",
    "rule_problems",
    "stamp_for", "stamped", "write_request",
]
