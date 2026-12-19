"""Model repair: the LLM proposes a typed patch, held-out data decides (thesis phase T10; ADR
`docs/decisions/T10_REPAIR.md`, decisions 3-6).

Standard library, `shared` and `pomdp` only. No LLM library: the LLM is reached through the
`RepairWriter` protocol; `pomdp.generation.RecordedWriter` replays stored answers unchanged (it
only reads `request.key()`).

    apply_patch(document, answer)     the typed patch on a written document (decision 3)
    check_patch_answer(...)           extract, apply, the T9 checks, the IR's acceptance
    evidence_for(...)                 kind 1 (impossible steps) or kind 2 (split scores), or None
                                      (decision 4)
    render_evidence(evidence, arm)    the evidence block of one arm: typed, prose, public_log
    RepairRequest, RepairReviseRequest, repair_messages_of, repair_prompt_hash   (decision 5)
    held_out(...), commit(...)        the held-out numbers and the commit rule (decision 6)
    repair(...)                       the loop: at most the prompt version's rounds per sample
                                      and arm
    PROMPTS, LATEST_PROMPT            the named prompt versions (Amendment 1): `v1` (t10dev1)
                                      and `v2` (from t10dev2 on): instructions, history text,
                                      rounds; `v3` (Amendment 6): v2 plus the precondition guard
    precondition_guard(...)           the guard of Amendment 6: a removed precondition needs a
                                      recorded call that shows the skill called without it
    repaired(...)                     the verdict on a final model over the pool

Floats. The split scores and the held-out log-likelihood are floats (`math.log`, summed with
`math.fsum`). Every float that enters a request text is printed with a fixed number of
decimals, so the request keys do not depend on the last bit of a libm.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
)

from shared.skill_ir import Bernoulli, DomainIR, Predicate, ProblemIR
from shared.versioning import ModelVersion

from pomdp.fit import (
    HIDDEN_PRIOR_SITE,
    INITIAL_STATE,
    NO_OUTCOME,
    OBSERVATION_SITE,
    OUTCOME_SITE,
    UNKNOWN_ACTION,
    Episode,
    FitResult,
    Sample,
    SampleChecker,
    Site,
    Transition,
    fit_parameters,
)
from pomdp.generation import (
    FEEDBACK_LIMIT,
    ExtractError,
    Stamp,
    accept,
    canonical_key,
    check_document,
    extract,
    model_slug,
    render,
)
from pomdp.ground import GroundLiteral, Grounding, State, literal_text
from pomdp.reference import ReferenceModel

# ── constants (ADR T10; fixed, not tuned on the test domain) ────────────────────────────────
#: A pair is flagged when its split score is above this (decision 4, kind 2).
SPLIT_MARGIN = 2.0
#: The probability an unexplained held-out sample counts as (decision 6).
EPSILON = 1e-6
#: Repair rounds per sample and arm (decision 6): prompt version v1 (`ROUNDS`) and v2
#: (Amendment 1, `ROUNDS_V2`).
ROUNDS = 4
ROUNDS_V2 = 6
#: Kind 1: at most this many conditions, and this many examples per condition.
CONDITIONS = 5
EXAMPLES_PER_CONDITION = 5
#: Kind 2: at most this many flagged pairs; the public log shows at most this many episodes
#: from each side of the top pair's split.
PAIRS = 5
LOG_EPISODES = 5

#: The evidence arms (decision 4).
TYPED = "typed"
PROSE = "prose"
PUBLIC_LOG = "public_log"
ARMS = (TYPED, PROSE, PUBLIC_LOG)

#: The evidence kinds.
IMPOSSIBLE_STEPS = "impossible_steps"
SPLIT = "split"

#: The verdicts of a round.
COMMITTED = "committed"
ROLLED_BACK = "rolled_back"
INVALID = "invalid"
EMPTY = "empty"

#: Why the loop stopped: the current model has no evidence left on the evidence episodes (also
#: checked after the last round), or every round was spent with evidence left.
NO_EVIDENCE = "no_evidence"
ROUNDS_SPENT = "rounds_spent"

#: The public log's marks.
IMPOSSIBLE_MARK = "  <-- the model gives this step probability 0"
IMPOSSIBLE_START_MARK = "  <-- the model gives this start probability 0"
SPLIT_MARK = ("  <-- a call of a skill whose probability the model keeps the same in every "
              "situation; the data disagree")
SPLIT_START_MARK = ("  <-- the start: the model keeps this probability the same in every "
                    "situation; the data disagree")

#: The repair instructions (ADR T10, decision 5), verbatim from the S1 brief; a test pins the
#: sha256.
REPAIR_INSTRUCTIONS = """You are a POMDP modeling engineer. The CURRENT MODEL below was written from an incomplete
description of an environment. Data recorded in the real environment disagree with it. The
EVIDENCE section shows where. Propose the SMALLEST structural change to the model that makes
it agree with the evidence.

Output ONLY one JSON object:
{"diagnosis": ["<one sentence per problem you found>"], "patch": [<operations>]}

The operations, applied in order:
  {"op": "replace_skill", "skill": "<skill name>", "body": {...}}
      "body" holds the skill's written fields: preconditions, negative_preconditions, outcomes
      (or effects), outcome_label, outcome_cases, observation_cases. It REPLACES all of them:
      write the complete new body, not only the part that changes. Do not put name, parameters
      or parameter_types into the body.
  {"op": "add_parameter", "name": "<new name>", "prior": {"beta": ["1", "1"]}}
  {"op": "remove_parameter", "name": "<name>"}
  {"op": "set_hidden_prior", "hidden_prior": [...]}

RULES
R1  The INTERFACE is fixed: types, constants, predicates, observation channels, the skills'
    names and parameters, the problem's objects, init, goal, rewards and discount. You cannot
    change them and no operation can.
R2  Never write a number for a probability. Every probability names a parameter; the numbers
    are estimated from data afterwards. If a probability is different in two situations, it
    needs two parameters and two cases.
R3  The patched model must follow the same format as the CURRENT MODEL: decision lists end with
    a case whose "when" is [], an effect changes only the literals it names, every parameter
    you use is declared and every declared parameter is used.
R4  Change only what the evidence calls for. Leave every other skill untouched.
R5  Every predicate of the INTERFACE is real, also one the description never mentioned. If the
    evidence shows a fact changing, some skill changes it.
R6  If the evidence does not call for a structural change, answer with "patch": []."""

#: Rule R4 of prompt version v2 (ADR T10, Amendment 1), verbatim.
R4_V2 = """R4  Fix ONE problem per answer: the one the evidence shows most clearly. The data accept or
    reject your patch as a whole, so a wrong change to one skill also undoes a right change
    to another. You will be asked again for what is left. Leave every other skill untouched.
    An example shows that something CAN happen in one situation; keep what the model already
    gets right in the other situations.
"""
#: The repair instructions of prompt version v2: v1 with rule R4 replaced (a test pins the
#: sha256).
REPAIR_INSTRUCTIONS_V2 = REPAIR_INSTRUCTIONS.replace(
    "R4  Change only what the evidence calls for. Leave every other skill untouched.\n", R4_V2)


# ── decision 3: the typed patch ─────────────────────────────────────────────────────────────
#: A skill's written fields, in the order a replaced skill writes them.
WRITTEN_FIELDS = ("preconditions", "negative_preconditions", "effects", "outcomes",
                  "outcome_label", "outcome_cases", "observation_cases")
#: The skill fields the INTERFACE fixes.
FIXED_SKILL_FIELDS = ("name", "parameters", "parameter_types")
#: The operations and their fields.
OPERATIONS: Dict[str, Tuple[str, ...]] = {
    "replace_skill": ("skill", "body"),
    "add_parameter": ("name", "prior"),
    "remove_parameter": ("name",),
    "set_hidden_prior": ("hidden_prior",),
}


def _answer_shape(answer: Any) -> List[str]:
    if not isinstance(answer, dict):
        return ['the answer must be one JSON object {"diagnosis": [...], "patch": [...]}']
    errs = []
    if "diagnosis" not in answer:
        errs.append('the answer has no "diagnosis"; give a list with one sentence per problem')
    elif not isinstance(answer["diagnosis"], list) \
            or not all(isinstance(x, str) for x in answer["diagnosis"]):
        errs.append('"diagnosis" must be a list of sentences')
    if "patch" not in answer:
        errs.append('the answer has no "patch"; give a list of operations ([] for none)')
    elif not isinstance(answer["patch"], list):
        errs.append('"patch" must be a list of operations')
    for key in answer:
        if key not in ("diagnosis", "patch"):
            errs.append(f'key {key!r} is not allowed in the answer; it has only "diagnosis" '
                        f'and "patch"')
    return errs


def _operation(i: int, op: Any, doc: Dict[str, Any]) -> List[str]:
    """The problems of operation `i` (1-based) against `doc`; applies it to `doc` when it has
    none. Never raises on a malformed operation."""
    where = f"operation {i}"
    if not isinstance(op, dict) or "op" not in op:
        return [f'{where}: must be an object with an "op"']
    kind = op["op"]
    if not isinstance(kind, str) or kind not in OPERATIONS:
        return [f"{where}: unknown operation {kind!r}; the operations are "
                f"{', '.join(OPERATIONS)}"]
    where = f"{where} ({kind})"
    errs: List[str] = []
    fields = OPERATIONS[kind]
    for key in op:
        if key == "op" or key in fields:
            continue
        if key == "value" and kind == "add_parameter":
            errs.append(f"{where}: a parameter takes no value; the fitter estimates every "
                        f"probability from data")
        else:
            errs.append(f"{where}: field {key!r} is not allowed; it takes {', '.join(fields)}")
    for key in fields:
        if key not in op:
            errs.append(f"{where}: field {key!r} is missing")
    if errs:
        return errs

    domain, problem = doc["domain"], doc["problem"]
    if kind == "replace_skill":
        skills = domain.get("skills")
        skills = skills if isinstance(skills, list) else []
        positions = {s["name"]: at for at, s in enumerate(skills)
                     if isinstance(s, dict) and isinstance(s.get("name"), str)}
        name, body = op["skill"], op["body"]
        if not isinstance(name, str) or name not in positions:
            errs.append(f"{where}: unknown skill {name!r}; the skills are "
                        f"{', '.join(positions)}")
        if not isinstance(body, dict):
            errs.append(f"{where}: the body must be an object of written fields")
            return errs
        for key in body:
            if key in FIXED_SKILL_FIELDS:
                errs.append(f"{where}: the body may not contain {key!r}; the INTERFACE fixes "
                            f"it")
            elif key not in WRITTEN_FIELDS:
                errs.append(f"{where}: {key!r} is not a written field; the written fields "
                            f"are {', '.join(WRITTEN_FIELDS)}")
        if errs:
            return errs
        assert isinstance(name, str)
        old = skills[positions[name]]
        # Keys that stay keep their order; omitted written fields go; new written fields are
        # appended in `WRITTEN_FIELDS` order.
        new = {k: (copy.deepcopy(body[k]) if k in WRITTEN_FIELDS else v)
               for k, v in old.items() if k not in WRITTEN_FIELDS or k in body}
        new.update({k: copy.deepcopy(body[k]) for k in WRITTEN_FIELDS
                    if k in body and k not in new})
        skills[positions[name]] = new
        return []

    if kind == "set_hidden_prior":
        if not isinstance(op["hidden_prior"], list):
            return [f"{where}: hidden_prior must be a list"]
        problem["hidden_prior"] = copy.deepcopy(op["hidden_prior"])
        return []

    parameters = domain.setdefault("parameters", [])
    if not isinstance(parameters, list):
        return [f"{where}: the model's parameters are not a list"]
    declared = [q.get("name") for q in parameters if isinstance(q, dict)]
    name = op["name"]
    if kind == "add_parameter":
        if not isinstance(name, str) or not name:
            return [f"{where}: the name must be a non-empty string"]
        if name in declared:
            return [f"{where}: parameter {name} is already declared"]
        parameters.append({"name": name, "prior": copy.deepcopy(op["prior"])})
        return []
    assert kind == "remove_parameter"
    if not isinstance(name, str) or name not in declared:
        return [f"{where}: parameter {name!r} is not declared"]
    domain["parameters"] = [q for q in parameters
                            if not (isinstance(q, dict) and q.get("name") == name)]
    return []


def apply_patch(document: Mapping[str, Any], answer: Any
                ) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """The patched written document and no problem, or None and every problem at once.
    `answer` is the whole JSON object {"diagnosis": [...], "patch": [...]}; the operations
    apply in order, each to the result of the ones before it. `document` is never mutated. An
    empty patch returns an unchanged copy."""
    errs = _answer_shape(answer)
    if errs:
        return None, errs
    doc = copy.deepcopy(dict(document))
    for i, op in enumerate(answer["patch"], start=1):
        errs += _operation(i, op, doc)
    return (None, errs) if errs else (doc, [])


@dataclass(frozen=True)
class PatchCheck:
    """The verdict on one repair answer. `problems` empty: `document` (written, unstamped) was
    accepted as `domain`, `problem`. `disagreement`: the checks found nothing and the IR refused
    the patched document."""
    problems: Tuple[str, ...]
    disagreement: bool
    diagnosis: Tuple[str, ...]
    patch: Tuple[Dict[str, Any], ...]
    document: Optional[Dict[str, Any]]
    domain: Optional[DomainIR]
    problem: Optional[ProblemIR]


def _diagnosis(answer: Any) -> Tuple[str, ...]:
    if isinstance(answer, dict) and isinstance(answer.get("diagnosis"), list):
        return tuple(x for x in answer["diagnosis"] if isinstance(x, str))
    return ()


def check_patch_answer(answer: str, document: Mapping[str, Any], stamp: Stamp,
                       interface: Mapping[str, Any]) -> PatchCheck:
    """Extract the JSON, apply the patch, then the T9 checks (`check_document` with the
    interface) and `accept`, as `pomdp.generation.check_answer` does: the IR is the authority."""
    try:
        data = extract(answer)
    except ExtractError as e:
        return PatchCheck((f"the reply is not valid JSON: {e}",), False, (), (), None, None,
                          None)
    diagnosis = _diagnosis(data)
    try:
        patched, errs = apply_patch(document, data)
    except Exception as e:  # an answer can be malformed in ways no rule names
        return PatchCheck((f"malformed answer: {e!r}",), False, diagnosis, (), None, None,
                          None)
    if patched is None:
        return PatchCheck(tuple(errs), False, diagnosis, (), None, None, None)
    ops = tuple(copy.deepcopy(op) for op in data["patch"])
    errs = check_document(patched, interface)
    if errs:
        return PatchCheck(tuple(errs), False, diagnosis, ops, None, None, None)
    try:
        domain, problem = accept(patched, stamp)
    except Exception as e:  # the IR is the authority, whatever it raises
        return PatchCheck((str(e),), True, diagnosis, ops, None, None, None)
    return PatchCheck((), False, diagnosis, ops, patched, domain, problem)


# ── decision 4: the evidence ────────────────────────────────────────────────────────────────
def _literals(state: State) -> Tuple[str, ...]:
    return tuple(sorted(literal_text(lit) for lit in state))


@dataclass(frozen=True)
class Example:
    """One unexplained sample. `transition` None: the episode's initial state (`pre` holds it,
    `call`, `post` and `observation` are empty). `allowed`: for `no_outcome`, the post-states
    the model allows."""
    episode: int
    transition: Optional[int]
    call: Optional[str]
    pre: Tuple[str, ...]
    post: Tuple[str, ...]
    observation: Optional[str]
    reason: str
    allowed: Tuple[Tuple[str, ...], ...] = ()

    def canonical(self) -> Dict[str, Any]:
        if self.transition is None:
            return {"episode": self.episode, "transition": None,
                    "initial_state": list(self.pre), "reason": self.reason}
        out: Dict[str, Any] = {"episode": self.episode, "transition": self.transition,
                               "call": self.call, "pre_state": list(self.pre),
                               "post_state": list(self.post), "observation": self.observation,
                               "reason": self.reason}
        if self.reason == NO_OUTCOME:
            out["allowed_post_states"] = [list(s) for s in self.allowed]
        return out


@dataclass(frozen=True)
class Condition:
    """One (skill, reason kind) with its total count and its first examples. `skill` is "" for
    an initial state."""
    skill: str
    reason: str
    count: int
    examples: Tuple[Example, ...]

    def canonical(self) -> Dict[str, Any]:
        return {"skill": self.skill or None, "reason": self.reason, "count": self.count,
                "examples": [e.canonical() for e in self.examples]}


@dataclass(frozen=True)
class SplitPair:
    """A parameter's counted trials split by a ground literal: `k1/n1` with it, `k0/n0`
    without; `sites` are the places of the model that use the parameter."""
    parameter: str
    sites: Tuple[Site, ...]
    literal: str
    k1: int
    n1: int
    k0: int
    n0: int
    score: float

    @property
    def flagged(self) -> bool:
        return self.score > SPLIT_MARGIN

    def canonical(self) -> Dict[str, Any]:
        return {"parameter": self.parameter, "sites": [_site_record(s) for s in self.sites],
                "literal": self.literal,
                "with_literal": {"successes": self.k1, "trials": self.n1},
                "without_literal": {"successes": self.k0, "trials": self.n0}}


def _site_record(site: Site) -> Dict[str, Any]:
    if site.kind == HIDDEN_PRIOR_SITE:
        return {"kind": site.kind, "entry": site.case}
    out: Dict[str, Any] = {"kind": site.kind, "skill": site.skill, "case": site.case}
    if site.kind == OBSERVATION_SITE:
        out["channel"] = site.channel
    return out


@dataclass(frozen=True)
class LogEpisode:
    """An episode as the public log shows it: per executed call the action name and the
    recorded observation name; `marked` are the transition indices that carry the mark,
    `start_marked` marks the episode's start."""
    episode: int
    steps: Tuple[Tuple[str, str], ...]
    marked: Tuple[int, ...]
    start_marked: bool = False


@dataclass(frozen=True)
class Evidence:
    """The evidence of one round: kind 1 (`conditions`) or kind 2 (`pairs`), and the episodes
    of the public log."""
    kind: str
    conditions: Tuple[Condition, ...]
    pairs: Tuple[SplitPair, ...]
    log: Tuple[LogEpisode, ...]


def _skill_name(action: str) -> str:
    return action.split("(", 1)[0]


def impossible_steps(domain: DomainIR, problem: ProblemIR, episodes: Sequence[Episode]
                     ) -> Tuple[Tuple[Condition, ...], Tuple[LogEpisode, ...]]:
    """Kind 1: the unexplained initial states and transitions grouped by (skill, reason kind),
    the most frequent first (ties: skill name, then kind), at most `CONDITIONS`, each with its
    total count and its first `EXAMPLES_PER_CONDITION` examples in episode order; and the
    public-log episodes of those examples."""
    checker = SampleChecker(domain, problem)
    counts: Dict[Tuple[str, str], int] = {}
    examples: Dict[Tuple[str, str], List[Example]] = {}

    def note(key: Tuple[str, str], example: Example) -> None:
        counts[key] = counts.get(key, 0) + 1
        listed = examples.setdefault(key, [])
        if len(listed) < EXAMPLES_PER_CONDITION:
            listed.append(example)

    for ei, episode in enumerate(episodes):
        start = checker.check_initial(episode.initial)
        if start.kind is not None:
            note(("", INITIAL_STATE), Example(ei, None, None, _literals(episode.initial), (),
                                              None, INITIAL_STATE))
        for ti, t in enumerate(episode.transitions):
            checked = checker.check_transition(t)
            if checked.kind is None:
                continue
            note((_skill_name(t.action), checked.kind),
                 Example(ei, ti, t.action, _literals(t.pre), _literals(t.post), t.observation,
                         checked.kind, tuple(_literals(s) for s in checked.allowed)))
    order = sorted(counts, key=lambda key: (-counts[key], key[0], key[1]))[:CONDITIONS]
    conditions = tuple(Condition(key[0], key[1], counts[key], tuple(examples[key]))
                       for key in order)
    marks: Dict[int, List[int]] = {}
    starts: Dict[int, bool] = {}
    for c in conditions:
        for e in c.examples:
            marks.setdefault(e.episode, [])
            starts.setdefault(e.episode, False)
            if e.transition is None:
                starts[e.episode] = True
            else:
                marks[e.episode].append(e.transition)
    log = tuple(LogEpisode(ei, _steps(episodes[ei]), tuple(sorted(set(marks[ei]))), starts[ei])
                for ei in marks)
    return conditions, log


def _steps(episode: Episode) -> Tuple[Tuple[str, str], ...]:
    return tuple((t.action, t.observation) for t in episode.transitions)


def _ll(k: int, n: int) -> float:
    """The binomial log-likelihood at the maximum-likelihood rate (0 when n = 0 or k in
    {0, n})."""
    if n == 0 or k in (0, n):
        return 0.0
    q = k / n
    return k * math.log(q) + (n - k) * math.log(1 - q)


def split_score(k1: int, n1: int, k0: int, n0: int) -> float:
    """ll(k1, n1) + ll(k0, n0) - ll(k1 + k0, n1 + n0) - 1/2 ln(n1 + n0) (ADR T10, decision 4);
    defined for n1 > 0 and n0 > 0."""
    if n1 <= 0 or n0 <= 0:
        raise ValueError("a split score needs trials on both sides")
    return math.fsum((_ll(k1, n1), _ll(k0, n0), -_ll(k1 + k0, n1 + n0),
                      -0.5 * math.log(n1 + n0)))


def parameter_sites(domain: DomainIR, problem: ProblemIR) -> Dict[str, Tuple[Site, ...]]:
    """Parameter name -> the places of the model whose probability names it, in model order."""
    out: Dict[str, List[Site]] = {p.name: [] for p in domain.parameters}
    for skill in domain.skills:
        for i, case in enumerate(skill.outcome_cases):
            d = case.distribution
            if isinstance(d, Bernoulli) and isinstance(d.p, str) and d.p in out:
                out[d.p].append(Site(OUTCOME_SITE, str(skill.name), "", i))
        for co in skill.observation_cases:
            for i, ocase in enumerate(co.cases):
                d = ocase.distribution
                if isinstance(d, Bernoulli) and isinstance(d.p, str) and d.p in out:
                    out[d.p].append(Site(OBSERVATION_SITE, str(skill.name), co.channel, i))
    for i, h in enumerate(problem.hidden_prior):
        if isinstance(h.p, str) and h.p in out:
            out[h.p].append(Site(HIDDEN_PRIOR_SITE, "", "", i))
    return {name: tuple(sites) for name, sites in out.items()}


def split_scores(domain: DomainIR, problem: ProblemIR, episodes: Sequence[Episode]
                 ) -> Tuple[SplitPair, ...]:
    """Every scored (parameter, ground literal) pair over the counted samples of `episodes`,
    highest score first (ties: parameter name, then literal text). The literals are those of
    any recorded state; outcome trials split on the pre-state, observation trials on the
    post-state, hidden-prior trials on the initial state. Unexplained samples count nothing."""
    checker = SampleChecker(domain, problem)
    universe: set[GroundLiteral] = set()
    totals: Dict[str, List[int]] = {}
    tally: Dict[Tuple[str, GroundLiteral], List[int]] = {}

    # A hidden-prior trial's success IS its own literal holding at the start; that literal
    # cannot split it.
    own = {i: (str(h.literal.name), tuple(h.literal.args))
           for i, h in enumerate(problem.hidden_prior)}
    excluded: set[Tuple[str, GroundLiteral]] = set()

    def add(sample: Sample) -> None:
        total = totals.setdefault(sample.parameter, [0, 0])
        total[0] += sample.success
        total[1] += 1
        skip = own.get(sample.site.case) if sample.site.kind == HIDDEN_PRIOR_SITE else None
        if skip is not None:
            excluded.add((sample.parameter, skip))
        for lit in sample.state:
            if lit == skip:
                continue
            t = tally.setdefault((sample.parameter, lit), [0, 0])
            t[0] += sample.success
            t[1] += 1

    for episode in episodes:
        universe.update(episode.initial)
        for s in checker.check_initial(episode.initial).samples:
            add(s)
        for t in episode.transitions:
            universe.update(t.pre)
            universe.update(t.post)
            for s in checker.check_transition(t).samples:
                add(s)
    sites = parameter_sites(domain, problem)
    pairs = []
    for parameter, (k, n) in totals.items():
        for lit in universe:
            if (parameter, lit) in excluded:
                continue
            k1, n1 = tally.get((parameter, lit), (0, 0))
            k0, n0 = k - k1, n - n1
            if n1 == 0 or n0 == 0:
                continue
            pairs.append(SplitPair(parameter, sites.get(parameter, ()), literal_text(lit),
                                   k1, n1, k0, n0, split_score(k1, n1, k0, n0)))
    return tuple(sorted(pairs, key=lambda p: (-p.score, p.parameter, p.literal)))


def flagged_pairs(pairs: Sequence[SplitPair], limit: Optional[int] = PAIRS
                  ) -> Tuple[SplitPair, ...]:
    """The flagged pairs (score above `SPLIT_MARGIN`), in the order of `split_scores`, at most
    `limit` (None: all)."""
    out = tuple(p for p in pairs if p.flagged)
    return out if limit is None else out[:limit]


def _split_log(domain: DomainIR, problem: ProblemIR, episodes: Sequence[Episode],
               pair: SplitPair) -> Tuple[LogEpisode, ...]:
    """Up to `LOG_EPISODES` episodes with a trial of the pair's parameter where the literal
    holds and up to as many where it does not, the first in episode order. In them EVERY
    executed call of a skill with a site of the parameter is marked (marking only the trial
    steps would reveal the hidden case of each call); a hidden-prior site marks the start."""
    checker = SampleChecker(domain, problem)
    skills = {site.skill for site in pair.sites if site.kind != HIDDEN_PRIOR_SITE}
    start_site = any(site.kind == HIDDEN_PRIOR_SITE for site in pair.sites)
    sides: Dict[bool, List[int]] = {True: [], False: []}
    chosen: List[int] = []
    for ei, episode in enumerate(episodes):
        if len(sides[True]) >= LOG_EPISODES and len(sides[False]) >= LOG_EPISODES:
            break
        held: set[bool] = set()
        for s in checker.check_initial(episode.initial).samples:
            if s.parameter == pair.parameter:
                held.add(_holds(s.state, pair.literal))
        for t in episode.transitions:
            for s in checker.check_transition(t).samples:
                if s.parameter == pair.parameter:
                    held.add(_holds(s.state, pair.literal))
        take = False
        for side in (True, False):
            if side in held and len(sides[side]) < LOG_EPISODES:
                sides[side].append(ei)
                take = True
        if take:
            chosen.append(ei)
    return tuple(LogEpisode(ei, _steps(episodes[ei]),
                            tuple(ti for ti, t in enumerate(episodes[ei].transitions)
                                  if _skill_name(t.action) in skills),
                            start_site)
                 for ei in chosen)


def _holds(state: State, literal: str) -> bool:
    return literal in {literal_text(lit) for lit in state}


def evidence_for(domain: DomainIR, problem: ProblemIR, episodes: Sequence[Episode]
                 ) -> Optional[Evidence]:
    """Kind 1 when something is unexplained on `episodes`; otherwise kind 2 when a pair is
    flagged; otherwise None."""
    conditions, log = impossible_steps(domain, problem, episodes)
    if conditions:
        return Evidence(IMPOSSIBLE_STEPS, conditions, (), log)
    pairs = flagged_pairs(split_scores(domain, problem, episodes))
    if not pairs:
        return None
    return Evidence(SPLIT, (), pairs, _split_log(domain, problem, episodes, pairs[0]))


# ── the three renderings ────────────────────────────────────────────────────────────────────
def _state_words(literals: Sequence[str]) -> str:
    return "[" + ", ".join(literals) + "]"


_CONDITION_PHRASES = {
    UNKNOWN_ACTION: "call an action the model does not have",
    "goal_state": "start in a state the model treats as an absorbing goal",
    "not_applicable": "are calls the model does not allow in their pre-state",
    NO_OUTCOME: "end in a post-state that no outcome of the model produces",
    "no_observation": "give an observation the model cannot produce in their post-state",
}
_EXAMPLE_CLAUSES = {
    UNKNOWN_ACTION: "the model does not have this action",
    "goal_state": "the model treats the state before the call as an absorbing goal",
    "not_applicable": "the model does not allow this call in the state before it",
    NO_OUTCOME: "no outcome of the model produces the state after it",
    "no_observation": "the model cannot produce this observation in the state after the call",
}


def _site_words(site: Site) -> str:
    if site.kind == HIDDEN_PRIOR_SITE:
        return f"hidden prior entry {site.case}"
    if site.kind == OBSERVATION_SITE:
        return f"{site.skill} observation case {site.case} of channel {site.channel}"
    return f"{site.skill} outcome case {site.case}"


def _prose_condition(c: Condition) -> List[str]:
    if c.reason == INITIAL_STATE:
        lines = [f"{c.count} recorded episodes start in a true state outside the model's "
                 f"initial-state support; the first {len(c.examples)} follow."]
    else:
        lines = [f"{c.count} recorded transitions of {c.skill} {_CONDITION_PHRASES[c.reason]}"
                 f" (reason {c.reason}); the first {len(c.examples)} follow."]
    for e in c.examples:
        if e.transition is None:
            lines.append(f"Episode {e.episode} starts in the true state {_state_words(e.pre)}, "
                         f"which the model's initial-state support does not contain.")
            continue
        clause = _EXAMPLE_CLAUSES[e.reason]
        if e.reason == NO_OUTCOME:
            allowed = " or ".join(_state_words(s) for s in e.allowed)
            clause += f"; the model allows only {allowed}"
        lines.append(f"In episode {e.episode}, step {e.transition}, the call {e.call} took the "
                     f"true state {_state_words(e.pre)} to {_state_words(e.post)} with the "
                     f"observation \"{e.observation}\"; {clause}.")
    return lines


def _prose_pair(p: SplitPair) -> str:
    sites = " and ".join(_site_words(s) for s in p.sites) or "no site"
    return (f"The parameter {p.parameter} (used by {sites}) succeeded in {p.k1} of {p.n1} "
            f"trials when {p.literal} held and in {p.k0} of {p.n0} trials when it did not.")


def _log_lines(log: Sequence[LogEpisode], mark: str, start_mark: str) -> List[str]:
    lines: List[str] = []
    for le in log:
        lines.append(f"episode {le.episode}" + (start_mark if le.start_marked else ""))
        marked = set(le.marked)
        for ti, (action, observation) in enumerate(le.steps):
            lines.append(f"  step {ti}: {action} -> {observation}"
                         + (mark if ti in marked else ""))
    return lines


def render_evidence(evidence: Evidence, arm: str) -> str:
    """The evidence block of one arm. `typed`: JSON (`pomdp.generation.render`); `prose`: one
    fixed-template sentence per record, the same content; `public_log`: the episodes as the
    runtime shows them, with marks, no hidden literal, no reason, no count."""
    if arm == TYPED:
        if evidence.kind == IMPOSSIBLE_STEPS:
            return render({"kind": evidence.kind,
                           "conditions": [c.canonical() for c in evidence.conditions]})
        return render({"kind": evidence.kind, "pairs": [p.canonical() for p in evidence.pairs]})
    if arm == PROSE:
        if evidence.kind == IMPOSSIBLE_STEPS:
            return "\n".join(line for c in evidence.conditions for line in _prose_condition(c))
        return "\n".join(_prose_pair(p) for p in evidence.pairs)
    if arm == PUBLIC_LOG:
        if evidence.kind == IMPOSSIBLE_STEPS:
            return "\n".join(_log_lines(evidence.log, IMPOSSIBLE_MARK, IMPOSSIBLE_START_MARK))
        return "\n".join(_log_lines(evidence.log, SPLIT_MARK, SPLIT_START_MARK))
    raise ValueError(f"unknown arm {arm!r}; the arms are {', '.join(ARMS)}")


# ── decision 5: the requests ────────────────────────────────────────────────────────────────
INTERFACE_HEADING = "INTERFACE"
MODEL_HEADING = "CURRENT MODEL"
FIT_REPORT_HEADING = "FIT REPORT"
EVIDENCE_HEADING = "EVIDENCE"
HISTORY_HEADING = "HISTORY"
PREVIOUS_ANSWER_HEADING = "YOUR PREVIOUS ANSWER"
PROBLEMS_HEADING = "PROBLEMS"


@dataclass(frozen=True)
class RepairRequest:
    """Repair a model: the instructions, the interface, the current model, the arm, the
    evidence block, the fit report and the history, all as text."""
    instructions: str
    interface: str
    model: str
    arm: str
    evidence: str
    fit_report: str
    history: str

    def canonical(self) -> Dict[str, Any]:
        return {"kind": "repair", "instructions": self.instructions,
                "interface": self.interface, "model": self.model, "arm": self.arm,
                "evidence": self.evidence, "fit_report": self.fit_report,
                "history": self.history}

    def key(self) -> str:
        return canonical_key(self.canonical())


@dataclass(frozen=True)
class RepairReviseRequest:
    """Revise a repair answer: the request, the previous answer and the problems text."""
    request: RepairRequest
    previous_answer: str
    problems: str

    def canonical(self) -> Dict[str, Any]:
        return {"kind": "repair_revise", "request": self.request.canonical(),
                "previous_answer": self.previous_answer, "problems": self.problems}

    def key(self) -> str:
        return canonical_key(self.canonical())


AnyRepairRequest = Union[RepairRequest, RepairReviseRequest]


class RepairWriter(Protocol):
    """The LLM seam of the repair: one answer per call; `sample` is passed through unchanged.
    `pomdp.generation.RecordedWriter` satisfies it at run time (it reads only `key()`); its
    annotation names the generation requests, so a static checker does not see that."""

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str: ...


def repair_messages_of(request: AnyRepairRequest) -> List[Dict[str, str]]:
    """ONE user message: the instructions, then INTERFACE, CURRENT MODEL, FIT REPORT, EVIDENCE,
    HISTORY (omitted when empty), and for a revise request YOUR PREVIOUS ANSWER and PROBLEMS,
    each under its heading line, blocks separated by a blank line. No system message."""
    base = request.request if isinstance(request, RepairReviseRequest) else request
    blocks = [base.instructions,
              INTERFACE_HEADING + "\n" + base.interface,
              MODEL_HEADING + "\n" + base.model,
              FIT_REPORT_HEADING + "\n" + base.fit_report,
              EVIDENCE_HEADING + "\n" + base.evidence]
    if base.history:
        blocks.append(HISTORY_HEADING + "\n" + base.history)
    if isinstance(request, RepairReviseRequest):
        blocks.append(PREVIOUS_ANSWER_HEADING + "\n" + request.previous_answer)
        blocks.append(PROBLEMS_HEADING + "\n" + request.problems)
    return [{"role": "user", "content": "\n\n".join(blocks)}]


def repair_prompt_hash(request: AnyRepairRequest) -> str:
    """The sha256 of the request's key."""
    return hashlib.sha256(request.key().encode("utf-8")).hexdigest()


def fit_report_text(fit: FitResult) -> str:
    """One line per parameter: its name and its flags (`no_data`, `boundary`), "no flags" when
    none. No count and no value: the counts are read from hidden states, and the report is the
    same text in every arm."""
    return "\n".join(f"{p.name}: {', '.join(p.flags) if p.flags else 'no flags'}"
                     for p in fit.parameters)


def repair_feedback_text(problems: Sequence[str]) -> str:
    """The problems text of the revise request: the first `FEEDBACK_LIMIT` problems, the number
    of the others, one reminder sentence."""
    lines = "\n".join(f"- {p}" for p in problems[:FEEDBACK_LIMIT])
    more = (f"\n- ... and {len(problems) - FEEDBACK_LIMIT} more"
            if len(problems) > FEEDBACK_LIMIT else "")
    return ("A deterministic checker found these problems in your answer or in the model it "
            f"produces:\n{lines}{more}\n\nOutput ONLY the corrected JSON object "
            '{"diagnosis": [...], "patch": [...]}.')


@dataclass(frozen=True)
class Numbers:
    """The held-out numbers of a decided round."""
    u_old: int
    u_new: int
    ll_old: float
    ll_new: float
    penalty: float


@dataclass(frozen=True)
class HistoryEntry:
    """One earlier round. `replaced`, `added`, `removed`: the patch's operation summary
    (`patch_summary`; read by the v2 history text only)."""
    round: int
    diagnosis: Tuple[str, ...]
    verdict: str
    numbers: Optional[Numbers] = None
    replaced: Tuple[str, ...] = ()
    added: Tuple[str, ...] = ()
    removed: Tuple[str, ...] = ()


#: How `patch_summary` names a `set_hidden_prior` operation among the replaced parts.
HIDDEN_PRIOR_PART = "the hidden prior"


def patch_summary(patch: Sequence[Mapping[str, Any]]
                  ) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """(replaced skills, added parameters, removed parameters) of a patch, in operation order
    without repeats; a `set_hidden_prior` counts as replacing `HIDDEN_PRIOR_PART`."""
    replaced: List[str] = []
    added: List[str] = []
    removed: List[str] = []
    for op in patch:
        kind = op.get("op")
        if kind == "replace_skill":
            target, name = replaced, str(op.get("skill"))
        elif kind == "set_hidden_prior":
            target, name = replaced, HIDDEN_PRIOR_PART
        elif kind == "add_parameter":
            target, name = added, str(op.get("name"))
        elif kind == "remove_parameter":
            target, name = removed, str(op.get("name"))
        else:
            continue
        if name not in target:
            target.append(name)
    return tuple(replaced), tuple(added), tuple(removed)


def _numbers_line(n: Numbers) -> str:
    return (f"\nHeld-out data: unexplained {n.u_old} -> {n.u_new}, log-likelihood "
            f"{n.ll_old:.3f} -> {n.ll_new:.3f}, penalty {n.penalty:.3f}")


def history_text(history: Sequence[HistoryEntry]) -> str:
    """Prompt version v1: the earlier rounds of the sample, one paragraph each; "" when there
    is none."""
    out = []
    for h in history:
        diagnosis = " ".join(h.diagnosis) if h.diagnosis else "(none)"
        line = f"Round {h.round}: {h.verdict}. Diagnosis: {diagnosis}"
        if h.numbers is not None:
            line += _numbers_line(h.numbers)
        out.append(line)
    return "\n".join(out)


def _listed(names: Sequence[str]) -> str:
    return ", ".join(names) if names else "nothing"


def history_text_v2(history: Sequence[HistoryEntry]) -> str:
    """Prompt version v2 (Amendment 1): what happened to each earlier round and what its patch
    touched; "" when there is none."""
    out = []
    for h in history:
        diagnosis = " ".join(h.diagnosis) if h.diagnosis else "(none)"
        touched = (f"It replaced: {_listed(h.replaced)}; added: {_listed(h.added)}; "
                   f"removed: {_listed(h.removed)}.")
        if h.verdict == COMMITTED:
            line = (f"Round {h.round}: ACCEPTED and now part of the CURRENT MODEL. {touched} "
                    f"Diagnosis: {diagnosis}")
        elif h.verdict == ROLLED_BACK:
            line = (f"Round {h.round}: REJECTED by held-out data and undone. {touched} "
                    f"Diagnosis: {diagnosis}")
        elif h.verdict == INVALID:
            line = f"Round {h.round}: INVALID, not applied. Diagnosis: {diagnosis}"
        elif h.verdict == EMPTY:
            line = f"Round {h.round}: no change proposed. Diagnosis: {diagnosis}"
        else:
            raise ValueError(f"no history wording for the verdict {h.verdict!r}")
        if h.numbers is not None:
            line += _numbers_line(h.numbers)
        if h.verdict == ROLLED_BACK:
            line += "\nDo not send this patch again."
        out.append(line)
    return "\n".join(out)


# ── the precondition guard (ADR T10, Amendment 6; prompt version v3 only) ──────────────────
#: The problem line of a removed positive precondition without a witness (`S` the skill's name,
#: `L` the literal as the model document prints it, e.g. `at(partner, handle_right)`).
GUARD_POSITIVE = ("skill {S}: the patch removes the precondition {L}, and the data hold no call "
                  "of {S} made while {L} was false. A precondition may be removed only when the "
                  "data show the call made without it. Keep {L}.")
#: The problem line of a removed negative precondition without a witness.
GUARD_NEGATIVE = ("skill {S}: the patch removes the negative precondition {L}, and the data hold "
                  "no call of {S} made while {L} was true. A negative precondition may be "
                  "removed only when the data show the call made while it was true. Keep it.")


@dataclass(frozen=True)
class RecordedCalls:
    """The witnesses of the guard: per skill name, the distinct (arguments, pre-state) of every
    recorded call, in first-seen order (`recorded_calls`)."""
    by_skill: Mapping[str, Tuple[Tuple[Tuple[str, ...], State], ...]]


def _call_parts(action: str) -> Tuple[str, Tuple[str, ...]]:
    """`Skill(a,b)` -> ("Skill", ("a", "b")) (`pomdp.ground.GroundAction.name` printed)."""
    name, _, rest = action.partition("(")
    inner = rest[:-1] if rest.endswith(")") else rest
    return name, tuple(inner.split(",")) if inner else ()


def recorded_calls(episodes: Sequence[Episode]) -> RecordedCalls:
    """Every recorded call of `episodes`, by skill: its arguments and its pre-state."""
    seen: Dict[str, Dict[Tuple[Tuple[str, ...], State], None]] = {}
    for episode in episodes:
        for t in episode.transitions:
            name, args = _call_parts(t.action)
            seen.setdefault(name, {})[(args, t.pre)] = None
    return RecordedCalls({name: tuple(calls) for name, calls in seen.items()})


def removed_preconditions(old_domain: DomainIR, new_domain: DomainIR
                          ) -> Tuple[Tuple[str, Predicate, bool], ...]:
    """(skill, literal, positive) of every precondition literal of `old_domain` that the same
    skill of `new_domain` does not have, compared as IR with the skill's own parameter names (a
    changed literal is removed): the skills in `old_domain`'s order, then its positive
    preconditions, then its negative ones, each in the old skill's order."""
    new = {str(s.name): s for s in new_domain.skills}
    out: List[Tuple[str, Predicate, bool]] = []
    for skill in old_domain.skills:
        name = str(skill.name)
        other = new.get(name)
        for positive, old_lits, new_lits in (
                (True, skill.preconditions, other.preconditions if other else ()),
                (False, skill.negative_preconditions,
                 other.negative_preconditions if other else ())):
            kept = set(new_lits)
            listed: set = set()
            for lit in old_lits:
                if lit not in kept and lit not in listed:
                    listed.add(lit)
                    out.append((name, lit, positive))
    return tuple(out)


def precondition_guard(old_domain: DomainIR, old_problem: ProblemIR, new_domain: DomainIR,
                       witnesses: Union[RecordedCalls, Sequence[Episode]]) -> Tuple[str, ...]:
    """ADR T10, Amendment 6, point 1: one problem line (`GUARD_POSITIVE`, `GUARD_NEGATIVE`) per
    precondition literal the patch removes (`removed_preconditions`) that no witness shows. A
    witness is a recorded call of the skill whose pre-state violates the literal (a positive
    literal false, the literal of a negative one true), the skill's parameters bound to the
    call's arguments, read by the reference evaluator of the model before the patch
    (`ReferenceModel._literal`, the evaluation behind `applicable` and so behind
    `SampleChecker`: wildcards, statics and constants as the IR reads them)."""
    removed = removed_preconditions(old_domain, new_domain)
    if not removed:
        return ()
    calls = witnesses if isinstance(witnesses, RecordedCalls) else recorded_calls(witnesses)
    ref = ReferenceModel(Grounding(old_domain, old_problem))
    skills = {str(s.name): s for s in old_domain.skills}
    lines: List[str] = []
    for name, lit, positive in removed:
        skill = skills[name]
        witnessed = any(
            ref._literal(pre, lit, skill.bind_values(args)) != positive
            for args, pre in calls.by_skill.get(name, ())
            if len(args) == len(skill.parameters))
        if not witnessed:
            template = GUARD_POSITIVE if positive else GUARD_NEGATIVE
            lines.append(template.format(S=name, L=str(lit)))
    return tuple(lines)


# ── the prompt versions (ADR T10, Amendments 1 and 6) ──────────────────────────────────────
#: v1: the instructions `REPAIR_INSTRUCTIONS`, `history_text`, `ROUNDS` (t10dev1); v2: the
#: instructions `REPAIR_INSTRUCTIONS_V2`, `history_text_v2`, `ROUNDS_V2` (from t10dev2 on); v3:
#: v2's instructions (the same object), history text and rounds, plus `precondition_guard`.
PROMPTS: Tuple[str, ...] = ("v1", "v2", "v3")
LATEST_PROMPT = "v3"


def _prompt(prompt: str) -> str:
    if prompt not in PROMPTS:
        raise ValueError(f"unknown prompt version {prompt!r}; the versions are "
                         f"{', '.join(PROMPTS)}")
    return prompt


def prompt_instructions(prompt: str) -> str:
    """The instructions of a prompt version (read from the module at call time)."""
    return REPAIR_INSTRUCTIONS if _prompt(prompt) == "v1" else REPAIR_INSTRUCTIONS_V2


def prompt_rounds(prompt: str) -> int:
    return ROUNDS if _prompt(prompt) == "v1" else ROUNDS_V2


def prompt_history_text(prompt: str, history: Sequence[HistoryEntry]) -> str:
    """The history paragraph of a prompt version (the function looked up at call time)."""
    return history_text(history) if _prompt(prompt) == "v1" else history_text_v2(history)


def prompt_guard(prompt: str) -> bool:
    """Whether a prompt version runs the precondition guard (v3)."""
    return _prompt(prompt) == "v3"


# ── decision 6: held-out likelihood and the commit rule ─────────────────────────────────────
class HeldOut(NamedTuple):
    """`unexplained`: unexplained initial states and transitions; `log_likelihood`; the number
    of held-out `transitions`."""
    unexplained: int
    log_likelihood: float
    transitions: int


def held_out(domain_fitted: DomainIR, problem: ProblemIR, episodes: Sequence[Episode]
             ) -> HeldOut:
    """The held-out numbers of a fitted model. Every episode adds ln P(initial) and, per
    transition, ln(P(post | pre, action) * P(observation symbols | post, action)) under the
    fitted values, by the fitter's rules (`pomdp.fit.SampleChecker`) and the reference
    evaluator's probabilities; an unexplained initial state or transition adds ln(`EPSILON`)
    and counts 1 in `unexplained`. The exact `Fraction` probabilities are logged as floats with
    `math.log` and summed with `math.fsum`."""
    checker = SampleChecker(domain_fitted, problem)
    initial: Dict[State, Fraction] = dict(checker.g.initial_support())
    log_eps = math.log(EPSILON)
    terms: List[float] = []
    u = n = 0
    cache: Dict[Transition, Optional[float]] = {}
    for episode in episodes:
        if checker.check_initial(episode.initial).kind is not None \
                or not initial[episode.initial]:      # a weight 0 from a constant prior
            u += 1
            terms.append(log_eps)
        else:
            terms.append(math.log(initial[episode.initial]))
        for t in episode.transitions:
            n += 1
            if t not in cache:
                cache[t] = _transition_log(checker, t)
            value = cache[t]
            if value is None:
                u += 1
                terms.append(log_eps)
            else:
                terms.append(value)
    return HeldOut(u, math.fsum(terms), n)


def _transition_log(checker: SampleChecker, t: Transition) -> Optional[float]:
    """ln P(post, observation | pre, action) of an explained transition; None if unexplained."""
    checked = checker.check_transition(t)
    if checked.kind is not None:
        return None
    assert checked.symbols is not None
    action = checker.actions[t.action]
    ref = checker.ref
    p_post = sum((p for label, p in ref.outcomes(t.pre, action)
                  if p != 0 and ref.apply(t.pre, action, label) == t.post), Fraction(0))
    p_obs = Fraction(1)
    for options, symbol in zip(ref.symbols(action, t.post), checked.symbols):
        p_obs *= sum((q for s, q in options if s == symbol), Fraction(0))
    return math.log(p_post * p_obs)


def penalty(k_old: int, k_new: int, n: int) -> float:
    """max(0, 1/2 (k_new - k_old) ln n)."""
    if n <= 0:
        return 0.0
    return max(0.0, 0.5 * (k_new - k_old) * math.log(n))


def commit(old: HeldOut, new: HeldOut, k_old: int, k_new: int, n: int) -> bool:
    """`u_new <= u_old` and `LL_new - LL_old > max(0, 1/2 (k_new - k_old) ln n)`."""
    return (new.unexplained <= old.unexplained
            and new.log_likelihood - old.log_likelihood > penalty(k_old, k_new, n))


# ── the loop ────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RepairRound:
    """One round: the request key and prompt hash, the stamp, every answer with its problems,
    the diagnosis and the patch of the last answer, the verdict and, when decided by the
    commit rule, the numbers."""
    round: int
    evidence_kind: str
    request_key: str
    prompt_hash: str
    stamp: Stamp
    answers: Tuple[str, ...]
    problems: Tuple[Tuple[str, ...], ...]
    disagreement: bool
    diagnosis: Tuple[str, ...]
    patch: Tuple[Dict[str, Any], ...]
    verdict: str
    numbers: Optional[Numbers] = None


@dataclass(frozen=True)
class Repair:
    """One sample and arm: every round, why the loop stopped, the final written document and
    its (DomainIR, ProblemIR) (the start model when nothing was committed)."""
    sample: int
    arm: str
    model: str
    rounds: Tuple[RepairRound, ...]
    stop: str
    document: Dict[str, Any]
    domain: DomainIR
    problem: ProblemIR

    @property
    def stamps(self) -> Tuple[Stamp, ...]:
        return tuple(r.stamp for r in self.rounds)

    @property
    def committed(self) -> int:
        return sum(r.verdict == COMMITTED for r in self.rounds)


def repair_stamp(domain_label: str, model: str, sample: int, arm: str, round_: int,
                 prompt_sha256: str) -> Stamp:
    """`<domain label>-rep-<model slug>-s<NN>-<arm>-r<round>` at revision 0; the source names
    the model, the sample, the arm, the round and the first 12 hex digits of the prompt hash."""
    label = f"{domain_label}-rep-{model_slug(model)}-s{sample:02d}-{arm}-r{round_}"
    return Stamp(version=ModelVersion(revision=0, label=label),
                 source=f"repaired by {model}, sample {sample}, arm {arm}, round {round_}, "
                        f"prompt {prompt_sha256[:12]}")


def _checked(answer: str, document: Mapping[str, Any], domain: DomainIR, problem: ProblemIR,
             stamp: Stamp, interface: Mapping[str, Any], calls: Optional[RecordedCalls]
             ) -> PatchCheck:
    """`check_patch_answer`; under v3 (`calls` given) an answer the checks accept with a
    non-empty patch then goes through `precondition_guard`, whose lines become its problems."""
    checked = check_patch_answer(answer, document, stamp, interface)
    if calls is None or checked.problems or not checked.patch:
        return checked
    assert checked.domain is not None
    lines = precondition_guard(domain, problem, checked.domain, calls)
    if not lines:
        return checked
    return dataclasses.replace(checked, problems=lines, document=None, domain=None,
                               problem=None)


def _fit(domain: DomainIR, problem: ProblemIR, episodes: Sequence[Episode],
         label: str) -> FitResult:
    return fit_parameters(domain, problem, episodes, version=ModelVersion(1, f"{label}-fit"))


def repair(writer: RepairWriter, start_domain: DomainIR, start_problem: ProblemIR,
           start_document: Mapping[str, Any], *, arm: str, sample: int, model: str,
           domain_label: str, interface: Mapping[str, Any],
           evidence_episodes: Sequence[Episode], held_out_episodes: Sequence[Episode],
           prompt: str = LATEST_PROMPT, rounds: Optional[int] = None) -> Repair:
    """At most `rounds` repair rounds (ADR T10, decision 6). Per round: fit the current model
    on the evidence episodes; build the evidence; none: stop; ask; on problems one revise;
    still invalid: `invalid`; an empty patch: `empty`; otherwise the provisional model is
    `committed` or `rolled_back` by `commit` on the held-out episodes, both models fitted on
    the evidence episodes. Every verdict spends the round. `prompt` names the prompt version
    (its instructions, history text and, unless `rounds` is given, its round limit)."""
    if rounds is None:
        rounds = prompt_rounds(prompt)
    instructions = prompt_instructions(prompt)
    # v3: the witnesses of the guard, once per repair (evidence and held-out episodes).
    calls = (recorded_calls(tuple(evidence_episodes) + tuple(held_out_episodes))
             if prompt_guard(prompt) else None)
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; the arms are {', '.join(ARMS)}")
    domain, problem = start_domain, start_problem
    document: Dict[str, Any] = copy.deepcopy(dict(start_document))
    interface_text = render(interface)
    n = sum(len(e.transitions) for e in held_out_episodes)
    current_held: Optional[HeldOut] = None
    history: List[HistoryEntry] = []
    out: List[RepairRound] = []
    stop = ROUNDS_SPENT
    for r in range(1, rounds + 1):
        fit = _fit(domain, problem, evidence_episodes, domain_label)
        evidence = evidence_for(domain, problem, evidence_episodes)
        if evidence is None:
            stop = NO_EVIDENCE
            break
        request = RepairRequest(instructions, interface_text, render(document), arm,
                                render_evidence(evidence, arm), fit_report_text(fit),
                                prompt_history_text(prompt, history))
        digest = repair_prompt_hash(request)
        stamp = repair_stamp(domain_label, model, sample, arm, r, digest)
        answer = writer.complete(request, sample)
        checked = _checked(answer, document, domain, problem, stamp, interface, calls)
        answers, problems = [answer], [checked.problems]
        disagreement = checked.disagreement
        if checked.problems:
            revise = RepairReviseRequest(request, answer,
                                         repair_feedback_text(list(checked.problems)))
            answer = writer.complete(revise, sample)
            checked = _checked(answer, document, domain, problem, stamp, interface, calls)
            answers.append(answer)
            problems.append(checked.problems)
            disagreement = disagreement or checked.disagreement
        numbers: Optional[Numbers] = None
        if checked.problems:
            verdict = INVALID
        elif not checked.patch:
            verdict = EMPTY
        else:
            assert checked.domain is not None and checked.problem is not None
            assert checked.document is not None
            if current_held is None:
                current_held = held_out(fit.domain, problem, held_out_episodes)
            new_fit = _fit(checked.domain, checked.problem, evidence_episodes, domain_label)
            new_held = held_out(new_fit.domain, checked.problem, held_out_episodes)
            k_old, k_new = len(domain.parameters), len(checked.domain.parameters)
            numbers = Numbers(current_held.unexplained, new_held.unexplained,
                              current_held.log_likelihood, new_held.log_likelihood,
                              penalty(k_old, k_new, n))
            if commit(current_held, new_held, k_old, k_new, n):
                verdict = COMMITTED
                domain, problem, document = checked.domain, checked.problem, checked.document
                current_held = new_held
            else:
                verdict = ROLLED_BACK
        history.append(HistoryEntry(r, checked.diagnosis, verdict, numbers,
                                    *(patch_summary(checked.patch)
                                      if verdict in (COMMITTED, ROLLED_BACK) else ((), (), ()))))
        out.append(RepairRound(r, evidence.kind, request.key(), digest, stamp, tuple(answers),
                               tuple(problems), disagreement, checked.diagnosis, checked.patch,
                               verdict, numbers))
    else:
        # Every round was spent: `rounds_spent` only when evidence is still left.
        if evidence_for(domain, problem, evidence_episodes) is None:
            stop = NO_EVIDENCE
    return Repair(sample=sample, arm=arm, model=model, rounds=tuple(out), stop=stop,
                  document=document, domain=domain, problem=problem)


def repaired(domain: DomainIR, problem: ProblemIR, pool_episodes: Sequence[Episode]
             ) -> Dict[str, Any]:
    """The verdict on a final model (decision 6): fitted on the pool, its unexplained count,
    every flagged pair, and `repaired` (0 unexplained and no flagged pair)."""
    fit = fit_parameters(domain, problem, pool_episodes,
                         version=ModelVersion(1, "repair-verdict-fit"))
    pairs = flagged_pairs(split_scores(domain, problem, pool_episodes), limit=None)
    return {"episodes": len(pool_episodes), "unexplained": fit.unexplained,
            "flagged": [dict(p.canonical(), score=p.score) for p in pairs],
            "repaired": fit.unexplained == 0 and not pairs}


__all__ = [
    "ARMS", "AnyRepairRequest", "GUARD_NEGATIVE", "GUARD_POSITIVE", "HIDDEN_PRIOR_PART",
    "LATEST_PROMPT", "PROMPTS", "RecordedCalls", "precondition_guard", "prompt_guard",
    "recorded_calls", "removed_preconditions",
    "REPAIR_INSTRUCTIONS_V2", "ROUNDS_V2", "R4_V2", "history_text_v2", "patch_summary",
    "prompt_history_text", "prompt_instructions", "prompt_rounds", "COMMITTED", "CONDITIONS", "Condition", "EMPTY", "EPSILON",
    "EXAMPLES_PER_CONDITION", "Evidence", "Example", "HeldOut", "HistoryEntry",
    "IMPOSSIBLE_STEPS", "INVALID", "LOG_EPISODES", "LogEpisode", "NO_EVIDENCE", "Numbers",
    "OPERATIONS", "PAIRS", "PROSE", "PUBLIC_LOG", "PatchCheck", "REPAIR_INSTRUCTIONS",
    "ROLLED_BACK", "ROUNDS", "ROUNDS_SPENT", "Repair", "RepairRequest", "RepairReviseRequest",
    "RepairRound", "RepairWriter", "SPLIT", "SPLIT_MARGIN", "SplitPair", "TYPED",
    "WRITTEN_FIELDS", "apply_patch", "check_patch_answer", "commit", "evidence_for",
    "fit_report_text", "flagged_pairs", "held_out", "history_text", "impossible_steps",
    "parameter_sites", "penalty", "render_evidence", "repair", "repair_feedback_text",
    "repair_messages_of", "repair_prompt_hash", "repair_stamp", "repaired", "split_score",
    "split_scores",
]
