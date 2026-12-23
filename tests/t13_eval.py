"""Phase T13 evaluation: what is compared with the truth (not a test module).

ADR `docs/decisions/T13_STATISTICAL_STRUCTURE_LEARNING.md`, decision 11. It reads the true model
and shares no code with the learner: nothing here imports `pomdp.score`, `pomdp.candidates` or
`pomdp.learn`. What the learner SAID (the labels of its report, its readings) is an input to the
gate items 5b, 8 and 10, as text; no class, weight or score of it is evidence of a success.

    family_table(document, states)   the full table of a document as functions of its parameters
    compare_families(true, other)    `FamilyComparison`: family-equivalent or the first
                                     difference, the matching, prior-equivalent
    elements, rebuild                the written elements of a document; a run's final document
                                     from its start document and its patches
    RecordModel, records_of          a document's probability of a record, a monomial or 0
    Truth                            a true model: identifiability of a target on an evidence set,
                                     family equivalence, the held-out measure, the tabular baseline
    clause, interval, paired         the ratio of sums over units, its verdict, the bootstrap over
                                     whole units, the exact bound in the degenerate case
    evaluate, evaluate_applicability the gate items of the ADR on the facts of the runs, and what
                                     is reported beside them

The table. For every reachable state of the TRUE model and every well-typed ground call: whether
the call is applicable, and for an applicable call in a state that is not a goal the joint of next
state and symbols; and the initial distribution. An entry that is absent is zero for every value
of the parameters.

Why an entry is a monomial with coefficient 1. By G3 every probability names a parameter, and a
case gives one label, or two different labels with probabilities p and 1 - p. An entry (s', o) of
the joint is the sum, over the labels whose effects give s', of the label's probability, times the
probability of each channel's symbol given s' and the call. The channel factors do not depend on
the label, so they come out of the sum; two different symbols never fall into one entry, so each
is p, 1 - p or 1. The sum over the labels has one term, p or 1 - p or 1, or both terms of one case,
p + (1 - p) = 1. So the entry is a product of powers of p and 1 - p. `family_table` builds it that
way, and the tests compare it with the reference evaluator at rational values. The initial
distribution is a product over the hidden prior.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pomdp.compile import compile_tables, observation_text
from pomdp.fit import Episode, fit_parameters
from pomdp.generation import accept, canonical_key, interface_of
from pomdp.ground import GroundAction, Grounding, State, state_text
from pomdp.patch import (
    LOAD_STAMP,
    PatchStamp,
    apply,
    commit,
    open_lineage,
    operation_from_json,
)
from pomdp.reference import ReferenceModel
from pomdp.tabular import reward_rule, tabular_tables
from shared.skill_ir import Bernoulli, Deterministic, Distribution
from shared.versioning import ModelVersion

#: A product of powers: (parameter, exponent of p, exponent of 1 - p), sorted by name.
Monomial = Tuple[Tuple[str, int, int], ...]
ONE: Monomial = ()

INITIAL, APPLICABLE, JOINT = "initial", "applicable", "joint"
#: The keys of an entry: ("initial", state) or ("joint", state, call, next state, symbols).
Entry = Tuple[Hashable, ...]


def times(x: Monomial, y: Monomial) -> Monomial:
    out: Dict[str, List[int]] = {}
    for name, u, v in x + y:
        pair = out.setdefault(name, [0, 0])
        pair[0] += u
        pair[1] += v
    return tuple((name, u, v) for name, (u, v) in sorted(out.items()))


def _branches(distribution: Distribution) -> List[Tuple[str, Monomial]]:
    if isinstance(distribution, Deterministic):
        return [(distribution.label, ONE)]
    assert isinstance(distribution, Bernoulli) and isinstance(distribution.p, str)     # G3
    return [(distribution.then_label, ((distribution.p, 1, 0),)),
            (distribution.else_label, ((distribution.p, 0, 1),))]


@dataclass(frozen=True)
class FamilyTable:
    """The table of a document over a set of states: the applicable (state, call) pairs and the
    entries that are not zero, each a monomial."""
    applicable: FrozenSet[Tuple[State, str]]
    entries: Mapping[Entry, Monomial]
    priors: Mapping[str, Tuple[Fraction, Fraction]]


def typed_calls(g: Grounding) -> List[GroundAction]:
    """Every well-typed call of the interface; `g.actions` lacks those a static precondition of
    the document excludes."""
    return [GroundAction(str(s.name), args) for s in g.domain.skills
            for args in itertools.product(*(g.by_type[t] for t in s.parameter_types))]


def family_table(document: Mapping[str, Any], states: Sequence[State]) -> FamilyTable:
    domain, problem = accept(document, LOAD_STAMP)
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    entries: Dict[Entry, Monomial] = {}
    literals = [(str(h.literal.name), tuple(h.literal.args)) for h in problem.hidden_prior]
    for held in itertools.product((True, False), repeat=len(literals)):
        weight = ONE
        for h, yes in zip(problem.hidden_prior, held):
            assert isinstance(h.p, str)                                                # G3
            weight = times(weight, ((h.p, int(yes), int(not yes)),))
        state = g.init_fluents | {x for x, yes in zip(literals, held) if yes}
        entries[INITIAL, state] = weight
    applicable = set()
    for state, action in itertools.product(states, typed_calls(g)):
        if not m.applicable(state, action):
            continue
        applicable.add((state, action.name))
        if g.is_goal(state):
            continue                                          # absorbing: no call is executed
        skill, binding = g.skill_of(action), g.binding(action)
        labels = (_branches(m.first_case(state, skill.outcome_cases, binding).distribution)
                  if skill.outcome_cases else
                  [(skill.outcomes[0].label if skill.outcomes else skill.outcome_label, ONE)])
        outcomes: Dict[State, Monomial] = {}
        for label, p in labels:
            post = m.apply(state, action, label)
            outcomes[post] = ONE if post in outcomes else p             # p + (1 - p) = 1
        listed = {c.channel: c.cases for c in skill.observation_cases}
        for post, p in outcomes.items():
            channels = [_branches(m.first_case(post, listed[c.name], binding).distribution)
                        if c.name in listed else [(c.default, ONE)] for c in m.channels]
            for symbols in itertools.product(*channels):
                weight = p
                for _, q in symbols:
                    weight = times(weight, q)
                key = (JOINT, state, action.name, post, tuple(s for s, _ in symbols))
                entries[key] = weight
    return FamilyTable(frozenset(applicable), entries,
                       {p.name: (p.prior.a, p.prior.b) for p in domain.parameters})


def reachable_states(document: Mapping[str, Any]) -> Tuple[State, ...]:
    """The states a document reaches with positive probability, from its initial support, sorted by
    text. A parameter lies strictly between 0 and 1, so its value does not matter."""
    g = Grounding(*accept(document, LOAD_STAMP))
    m = ReferenceModel(g)
    found = {s for s, _ in g.initial_support()}
    left = list(found)
    while left:
        state = left.pop()
        for action in g.actions:
            for post, _ in m.step(state, action):
                if post not in found:
                    found.add(post)
                    left.append(post)
    return tuple(sorted(found, key=state_text))


@dataclass(frozen=True)
class FamilyComparison:
    """Whether two documents are family-equivalent and prior-equivalent. `matching` holds
    (parameter of the first, parameter of the second, reversed) for the parameters that occur in
    an entry, None when the families differ; it respects the priors when one matching does.
    `difference` names the first difference, "" when there is none."""
    family: bool
    priors: bool
    matching: Optional[Tuple[Tuple[str, str, bool], ...]]
    difference: str


#: A parameter's exponents over the entries it occurs in.
_Use = FrozenSet[Tuple[Entry, int, int]]


@dataclass(frozen=True)
class _Oriented:
    """A parameter the way round its use fixes: `key` is equal for two parameters exactly when
    they can be matched; `way` is False when the parameter is written the first way round of its
    key; `free` when both ways are the same; `prior` is the prior that way round."""
    name: str
    key: FrozenSet[_Use]
    way: bool
    free: bool
    prior: Tuple[Fraction, Fraction]


def _oriented(table: FamilyTable, order: Dict[FrozenSet[_Use], _Use]) -> List[_Oriented]:
    """Every parameter that occurs in an entry. `order` remembers, for the two tables together,
    which of the two uses of a key counts as the first."""
    uses: Dict[str, List[Tuple[Entry, int, int]]] = {}
    for entry, monomial in table.entries.items():
        for name, u, v in monomial:
            uses.setdefault(name, []).append((entry, u, v))
    out = []
    for name in sorted(uses):
        use = frozenset(uses[name])
        other = frozenset((e, v, u) for e, u, v in uses[name])
        key = frozenset({use, other})
        way = order.setdefault(key, use) != use
        a, b = table.priors[name]
        free = use == other
        prior = (min(a, b), max(a, b)) if free else (b, a) if way else (a, b)
        out.append(_Oriented(name, key, way, free, prior))
    return out


def _first_difference(x: FamilyTable, y: FamilyTable) -> str:
    """The first applicability or zero entry the tables differ in, by text."""
    def text(state: Any) -> str:
        return state_text(state)
    for (state, call) in sorted(x.applicable ^ y.applicable, key=lambda p: (text(p[0]), p[1])):
        which = "first" if (state, call) in x.applicable else "second"
        return f"applicable: {call} in {text(state)} only in the {which}"
    odd = [k for k in x.entries.keys() ^ y.entries.keys()]
    names = sorted(" ".join(text(p) if isinstance(p, frozenset) else str(p) for p in k)
                   + (" is zero in the second" if k in x.entries else " is zero in the first")
                   for k in odd)
    return names[0] if names else ""


def compare_tables(x: FamilyTable, y: FamilyTable) -> FamilyComparison:
    """Family equivalence of two tables over the same states. The entries that are zero must be the
    same. Then two monomials with coefficient 1 are the same function under a one-to-one matching
    exactly when the exponents of every matched pair are equal, so the tables are the same function
    under a matching exactly when every matched pair has the same use, one of them reversed where
    the matching reverses it."""
    difference = _first_difference(x, y)
    if difference:
        return FamilyComparison(False, False, None, difference)
    order: Dict[FrozenSet[_Use], _Use] = {}
    mine, other = _oriented(x, order), _oriented(y, order)
    counts, others = Counter(p.key for p in mine), Counter(p.key for p in other)
    if counts != others:
        lone = sorted({p.name for p in mine if counts[p.key] != others[p.key]}
                      | {p.name for p in other if counts[p.key] != others[p.key]})
        return FamilyComparison(False, False, None, f"parameters: no matching for {lone}")
    index = {key: i for i, key in enumerate(order)}

    def rank(p: _Oriented) -> Tuple[int, Tuple[Fraction, Fraction], str]:
        return (index[p.key], p.prior, p.name)
    pairs = list(zip(sorted(mine, key=rank), sorted(other, key=rank)))
    # Matched in the order of the priors, two groups have equal priors when any matching does.
    priors = all(p.prior == q.prior for p, q in pairs)
    matching = []
    for p, q in pairs:
        reverse = p.way != q.way
        if p.free:                           # both ways hold: the way round that fits the priors
            reverse = x.priors[p.name] != y.priors[q.name]
        matching.append((p.name, q.name, reverse))
    return FamilyComparison(True, priors, tuple(sorted(matching)), "")


def compare_families(true: Mapping[str, Any], other: Mapping[str, Any]) -> FamilyComparison:
    """Decision 11 on two documents of one interface, over the reachable states of the first."""
    if canonical_key(interface_of(*accept(true, LOAD_STAMP))) != canonical_key(
            interface_of(*accept(other, LOAD_STAMP))):
        raise ValueError("the two documents are not of one interface")
    states = reachable_states(true)
    return compare_tables(family_table(true, states), family_table(other, states))


# ── written elements and documents ──────────────────────────────────────────────────────────
Json = Dict[str, Any]
#: `("dependency", node, atom)`, `("effect", skill, outcome, sign, literal)`; the atom or the
#: literal as text, the sign of an atom dropped (the form of `tests.t13_injections`).
Element = Tuple[str, ...]


def _literal(data: Mapping[str, Any]) -> str:
    return f"{data['name']}({','.join(data.get('args', []))})"


def _atom(data: Mapping[str, Any]) -> str:
    return "=".join(data["equals"]) if "equals" in data else _literal(data["literal"])


def _case_lists(document: Mapping[str, Any]) -> Dict[str, List[Json]]:
    out: Dict[str, List[Json]] = {}
    for s in document["domain"]["skills"]:
        if s.get("outcome_cases"):
            out[f"{s['name']}/outcome"] = s["outcome_cases"]
        for channel, cases in (s.get("observation_cases") or {}).items():
            out[f"{s['name']}/observation/{channel}"] = cases
    return out


def _effect_lists(skill: Json) -> Dict[str, List[Json]]:
    if skill.get("outcomes"):
        return {o["label"]: o["effects"] for o in skill["outcomes"]}
    return {skill["outcome_label"]: skill.setdefault("effects", [])}


def elements(document: Mapping[str, Any]) -> FrozenSet[Element]:
    """The written dependencies and effects of a document."""
    out = {("dependency", node, _atom(a)) for node, cases in _case_lists(document).items()
           for c in cases for a in c["when"]}
    for s in copy.deepcopy(document["domain"]["skills"]):
        for label, effects in _effect_lists(s).items():
            out |= {("effect", s["name"], label, "+" if e["positive"] else "-",
                     _literal(e["predicate"])) for e in effects}
    return frozenset(out)


def digest(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_key(document).encode("utf-8")).hexdigest()


#: In a stored patch `@k.` stands for the id of the run's patch k (0 the first) in a case id.
_STEP = re.compile(r"@(\d+)\.")


def rebuild(start: Mapping[str, Any], patches: Sequence[str]) -> Json:
    """The document a run ends with: its patches (canonical JSON, with `@k`) applied to its start
    document by `pomdp.patch`."""
    lineage = open_lineage(start)
    stamp = PatchStamp("replay", "tests.t13_eval")
    for text in patches:
        entries = lineage.entries
        text = _STEP.sub(lambda m: f"{entries[int(m[1])].id}.", text)
        operations = [operation_from_json(op) for op in json.loads(text)]
        lineage = commit(lineage, apply(lineage, operations), stamp)
    return lineage.document()


# ── a document on records ───────────────────────────────────────────────────────────────────
#: `("initial", state)` or `("step", pre, call, post, symbols)`.
Record = Tuple[Any, ...]


def records_of(document: Mapping[str, Any], episodes: Iterable[Episode]) -> "Counter[Record]":
    """The records of an evidence set with their multiplicities. Only the interface of the document
    is read: the symbols are found from the observation name and the visible part of the state."""
    m = ReferenceModel(Grounding(*accept(document, LOAD_STAMP)))
    channels = [c.name for c in m.channels]
    names: Dict[State, Dict[str, Tuple[str, ...]]] = {}
    out: Counter[Record] = Counter()
    for e in episodes:
        out["initial", e.initial] += 1
        for t in e.transitions:
            if t.post not in names:
                names[t.post] = {observation_text(m.visible(t.post), x, channels): x
                                 for x in itertools.product(*(c.symbols for c in m.channels))}
            out["step", t.pre, t.action, t.post, names[t.post][t.observation]] += 1
    return out


class RecordModel:
    """A document's probability of a record: a monomial (as `family_table` builds an entry), or
    None when it is 0 for every value of the parameters."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.domain, self.problem = accept(document, LOAD_STAMP)
        self._g = Grounding(self.domain, self.problem)
        self._m = ReferenceModel(self._g)
        self._calls = {a.name: a for a in typed_calls(self._g)}
        self._memo: Dict[Record, Optional[Monomial]] = {}
        self.priors = {p.name: (p.prior.a, p.prior.b) for p in self.domain.parameters}

    def __call__(self, record: Record) -> Optional[Monomial]:
        if record not in self._memo:
            self._memo[record] = (self._initial(record[1]) if record[0] == "initial"
                                  else self._step(*record[1:]))
        return self._memo[record]

    def _initial(self, state: State) -> Optional[Monomial]:
        out, held = ONE, set(state)
        for h in self.problem.hidden_prior:
            literal = (str(h.literal.name), tuple(h.literal.args))
            assert isinstance(h.p, str)
            out = times(out, ((h.p, int(literal in state), int(literal not in state)),))
            held.discard(literal)
        return out if held == self._g.init_fluents else None

    def _step(self, pre: State, call: str, post: State, symbols: Tuple[str, ...]
              ) -> Optional[Monomial]:
        g, m, action = self._g, self._m, self._calls[call]
        if g.is_goal(pre) or not m.applicable(pre, action):
            return None
        skill, binding = g.skill_of(action), g.binding(action)
        labels = (_branches(m.first_case(pre, skill.outcome_cases, binding).distribution)
                  if skill.outcome_cases else
                  [(skill.outcomes[0].label if skill.outcomes else skill.outcome_label, ONE)])
        found = [p for label, p in labels if m.apply(pre, action, label) == post]
        if not found:
            return None
        out = found[0] if len(found) == 1 else ONE                      # p + (1 - p) = 1
        listed = {c.channel: c.cases for c in skill.observation_cases}
        for channel, symbol in zip(m.channels, symbols):
            options = dict(_branches(m.first_case(post, listed[channel.name], binding)
                                     .distribution) if channel.name in listed
                           else [(channel.default, ONE)])
            if symbol not in options:
                return None
            out = times(out, options[symbol])
        return out


def on_records(model: RecordModel, records: Iterable[Record]) -> FamilyTable:
    """The table of a document on records: the entry of a record of probability 0 is absent."""
    entries = {r: p for r in records if (p := model(r)) is not None}
    return FamilyTable(frozenset(), entries, model.priors)


# ── a true model ────────────────────────────────────────────────────────────────────────────
def _names(document: Mapping[str, Any], skill: Json) -> Dict[str, str]:
    """What an argument may name, with its type; a parameter shadows a constant."""
    out = {c["name"]: c["type"] for c in document["domain"].get("constants", [])}
    out.update(zip(skill["parameters"], skill["parameter_types"]))
    return out


def _literals(document: Mapping[str, Any], skill: Json, fluents: bool) -> List[Json]:
    names = _names(document, skill)
    return [{"name": p["name"], "args": list(args)} for p in document["domain"]["predicates"]
            if p.get("fluent", True) or not fluents
            for args in itertools.product(*([n for n, t in names.items() if t == want]
                                            for want in p["param_types"]))]


def alternatives(document: Mapping[str, Any], target: Element) -> List[Tuple[Element, Json]]:
    """Every other candidate element of the target's kind on its node, put in its place in the
    document: another atom in every case that tests the target's, with the same signs and with
    the opposite ones; another effect of the skill, whose node is its outcome list: any outcome,
    either sign, any literal. An effect of a literal that its outcome already holds, of either
    sign, is not put there a second time."""
    out: List[Tuple[Element, Json]] = []
    skill_name = target[1].split("/")[0]
    k = next(i for i, s in enumerate(document["domain"]["skills"]) if s["name"] == skill_name)
    skill = document["domain"]["skills"][k]
    if target[0] == "effect":
        gone = {"predicate": _literal_of(target[4]), "positive": target[3] == "+"}
        without = copy.deepcopy(dict(document))
        lists = _effect_lists(without["domain"]["skills"][k])
        at = lists[target[2]].index(gone)
        del lists[target[2]][at]
        held = {label: {_literal(e["predicate"]) for e in effects}
                for label, effects in lists.items()}
        for label, literal, positive in itertools.product(
                lists, _literals(document, skill, True), (True, False)):
            element = ("effect", skill_name, label, "+" if positive else "-", _literal(literal))
            if element == target or _literal(literal) in held[label]:
                continue
            doc = copy.deepcopy(without)
            effects = _effect_lists(doc["domain"]["skills"][k])[label]
            effects.insert(at if label == target[2] else len(effects),
                           {"predicate": literal, "positive": positive})
            out.append((element, doc))
        return out
    atoms: List[Json] = [{"literal": x} for x in _literals(document, skill, False)]
    atoms += [{"equals": [x, c["name"]]} for x, t in zip(skill["parameters"],
                                                         skill["parameter_types"])
              for c in document["domain"].get("constants", []) if c["type"] == t]
    for atom, flip in itertools.product(atoms, (False, True)):
        if _atom(atom) == target[2]:
            continue
        doc = copy.deepcopy(dict(document))
        possible = True
        for c in _case_lists(doc)[target[1]]:
            for i, a in enumerate(c["when"]):
                if _atom(a) == target[2]:
                    positive = a.get("positive", True) != flip
                    possible &= positive or "literal" in atom     # `not x = c` is not an atom
                    c["when"][i] = (dict(atom, positive=positive) if "literal" in atom
                                    else dict(atom))
        if possible:
            out.append((("dependency", target[1], _atom(atom)), doc))
    return out


def _literal_of(text: str) -> Json:
    name, _, rest = text.partition("(")
    return {"name": name, "args": [a for a in rest[:-1].split(",") if a]}


@dataclass(frozen=True)
class HeldOut:
    """A fitted model on a test set: the records it gives probability 0, with multiplicities, and
    the log-likelihood of the others, rounded to 6 decimals."""
    contradicted: int
    log_likelihood: float

    def no_worse_than(self, other: "HeldOut") -> bool:
        """Fewer contradicted records, or as many and a log-likelihood at least as high."""
        return (self.contradicted < other.contradicted
                or (self.contradicted == other.contradicted
                    and self.log_likelihood >= other.log_likelihood))


DECIMALS = 6
_FIT = ModelVersion(0, "t13-evaluation")


class Truth:
    """A true model: its written document and the values of its parameters."""

    def __init__(self, document: Mapping[str, Any], values: Mapping[str, Fraction]) -> None:
        self.document, self.values = dict(document), dict(values)
        self.elements = elements(document)
        self.model = RecordModel(document)
        self._alternatives: Dict[Element, List[Tuple[Element, RecordModel]]] = {}
        self._classes: Dict[Tuple[Element, FrozenSet[Record]], Tuple[Element, ...]] = {}
        self._families: Dict[str, FamilyComparison] = {}

    def equivalents(self, target: Element, records: FrozenSet[Record]) -> Tuple[Element, ...]:
        """The class of a target on an evidence set (decision 11): the target and every other
        candidate element of its kind on its node that, put in its place in the true document,
        gives a model evidence-equivalent to the true one: the same contradicted records and one
        matching of the parameters, with their priors, under which every record has the same
        probability. Alone: the target is identifiable on this evidence."""
        key = (target, records)
        if key not in self._classes:
            if target not in self._alternatives:
                self._alternatives[target] = [(e, RecordModel(d)) for e, d in
                                              alternatives(self.document, target)]
            skill = f"{target[1].split('/')[0]}("
            changed = [r for r in records if r[0] == "step" and r[2].startswith(skill)]
            mine: Optional[FamilyTable] = None
            found = {target}
            for element, model in self._alternatives[target]:
                if element in found:
                    continue
                if all(model(r) == self.model(r) for r in changed):
                    found.add(element)
                    continue
                if any((model(r) is None) != (self.model(r) is None) for r in changed):
                    continue
                mine = mine or on_records(self.model, records)
                same = compare_tables(mine, on_records(model, records))
                if same.family and same.priors:
                    found.add(element)
            self._classes[key] = tuple(sorted(found))
        return self._classes[key]

    def family(self, document: Mapping[str, Any]) -> FamilyComparison:
        key = digest(document)
        if key not in self._families:
            self._families[key] = compare_families(self.document, document)
        return self._families[key]

    def error(self, comparison: FamilyComparison, fitted: Mapping[str, Fraction]) -> float:
        """The largest difference between a fitted posterior mean and the matched true value."""
        assert comparison.matching is not None
        return round(float(max((abs((1 - fitted[q] if reverse else fitted[q]) - self.values[p])
                                for p, q, reverse in comparison.matching),
                               default=Fraction(0))), DECIMALS)

    def tabular(self, episodes: Sequence[Episode], test: Mapping[Record, int]) -> HeldOut:
        """The tabular baseline of the ADR's table (`pomdp.tabular`) on the test set: the
        probability of a step is the product of its transition and its observation entry, that of
        an initial state its frequency."""
        structure, rule = self._tables
        t = tabular_tables(structure, rule, episodes, label="t13")
        state = {n: i for i, n in enumerate(t.states)}
        action = {n: i for i, n in enumerate(t.actions)}
        observation = {n: i for i, n in enumerate(t.observations)}
        m = self.model._m
        channels = [c.name for c in m.channels]
        start = dict(t.b0)

        def probability(r: Record) -> Any:
            if r[0] == "initial":
                return start.get(state[state_text(r[1])], 0)
            _, pre, call, post, symbols = r
            a, sp = action[call], state[state_text(post)]
            seen = observation[observation_text(m.visible(post), symbols, channels)]
            return (dict(t.T[a][state[state_text(pre)]]).get(sp, 0)
                    * dict(t.Z[a][sp]).get(seen, 0))
        return _held_out((n, probability(r)) for r, n in test.items())

    @functools.cached_property
    def _tables(self) -> Any:
        return (compile_tables(self.model.domain, self.model.problem), reward_rule(self.model._g))


def _held_out(rows: Iterable[Tuple[int, Any]]) -> HeldOut:
    zero, logs = 0, []
    for n, p in rows:
        if p:
            logs.append(n * math.log(p))
        else:
            zero += n
    return HeldOut(zero, round(math.fsum(logs), DECIMALS))


def fitted_values(document: Mapping[str, Any], episodes: Sequence[Episode]) -> Dict[str, Fraction]:
    """The posterior means of a document's parameters (`pomdp.fit.fit_parameters`)."""
    domain, problem = accept(document, LOAD_STAMP)
    fit = fit_parameters(domain, problem, episodes, version=_FIT)
    return {p.name: p.value for p in fit.parameters}


def held_out(document: Mapping[str, Any], values: Mapping[str, Fraction],
             test: Mapping[Record, int]) -> HeldOut:
    """A document with these values on a test set."""
    model = RecordModel(document)

    def probability(r: Record) -> Any:
        monomial = model(r)
        if monomial is None:
            return 0
        return math.prod((values[n] ** u * (1 - values[n]) ** v for n, u, v in monomial),
                         start=Fraction(1))
    return _held_out((n, probability(r)) for r, n in test.items())


# ── the facts of a run ──────────────────────────────────────────────────────────────────────
NEW, KNOWN, NULL = "new", "known", "null"
#: The learner's labels as the raw files write them, by what they mean for item 8.
SUPPORTED, DISTINCT, CONTRADICTED = "S", "D", "C"


@dataclass(frozen=True)
class Start:
    """A start document: `role` is `new` (a gated injection), `known` or `null`; `target` the
    removed element (None for the true document); `overlap`: a known case removes the element
    together with others; `group`: the generated model it belongs to."""
    id: str
    role: str
    target: Optional[Element]
    overlap: bool = False
    group: str = ""


@dataclass(frozen=True)
class Facts:
    """What the evaluation finds of one run. `start`, `unit`, `evidence` (the stream,
    or the model with its training seed), `size` and `arm` name it. For an injection: whether the target is written back, its class on the run's evidence (more than
    one member: not identifiable), whether the final document writes a member of the class, whether
    it wrote one that the start document lacks, and whether the learner's report lists a class
    that holds the target (None without a report). `added`, `added_true`: the elements the
    run added and those of them the true document writes; `removed_true`: elements of the
    true document that the start holds and the final does not. `labels`: (right, all) of
    the labels "supported" and "not distinguishable", then of "contradicted"."""
    start: str
    unit: str
    evidence: str
    size: int
    arm: str
    changed: bool
    written_back: Optional[bool]
    members: Tuple[Element, ...]
    in_class: Optional[bool]
    new_in_class: Optional[bool]
    said: Optional[bool]
    added: int
    added_true: int
    removed_true: int
    family: bool
    priors: bool
    error: Optional[float]
    held: HeldOut
    start_held: HeldOut
    labels: Optional[Tuple[Tuple[int, int], Tuple[int, int]]]

    @property
    def identifiable(self) -> bool:
        return len(self.members) == 1

    @property
    def no_worse(self) -> bool:
        return self.held.no_worse_than(self.start_held)


#: What a report said: element -> (code, members of its class).
Said = Mapping[Element, Tuple[str, Tuple[Element, ...]]]


def label_counts(said: Said, true: FrozenSet[Element]
                 ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Item 8 on one report. "Supported" is right for an element of the true document, "not
    distinguishable" when its class holds one, "contradicted" for an element the true document
    does not write."""
    right, wrong = Counter[str](), Counter[str]()
    for element, (code, members) in said.items():
        if code in (SUPPORTED, DISTINCT):
            ok = element in true if code == SUPPORTED else bool(true & set(members))
            (right if ok else wrong)["yes"] += 1
        elif code == CONTRADICTED:
            (wrong if element in true else right)["no"] += 1
    return ((right["yes"], right["yes"] + wrong["yes"]), (right["no"], right["no"] + wrong["no"]))


def facts(truth: Truth, start: Start, start_document: Json, final: Json, *, unit: str, evidence: str,
          size: int, arm: str, records: FrozenSet[Record], fit: Callable[[Json], Dict[str, Fraction]],
          measure: Callable[[Json], HeldOut], said: Optional[Said]) -> Facts:
    """The facts of a run, from its start and final documents and the distinct records of its
    evidence. `fit` and `measure` give a document's fitted values on the run's evidence and its
    held-out measure (the caller remembers them: starts and arms share evidence)."""
    before, after = elements(start_document), elements(final)
    family = truth.family(final)
    members: Tuple[Element, ...] = ()
    if start.target is not None:
        members = truth.equivalents(start.target, records)
    target = start.target
    return Facts(
        start=start.id, unit=unit, evidence=evidence, size=size, arm=arm,
        changed=final != start_document,
        written_back=None if target is None else target in after, members=members,
        in_class=None if target is None else bool(after & set(members)),
        new_in_class=None if target is None else bool((after - before) & set(members)),
        said=None if target is None or said is None else any(
            code == DISTINCT and target in listed for code, listed in said.values()),
        added=len(after - before), added_true=len((after - before) & truth.elements),
        removed_true=len((truth.elements & before) - after),
        family=family.family, priors=family.priors,
        error=truth.error(family, fit(final)) if family.family else None,
        held=measure(final), start_held=measure(start_document),
        labels=None if said is None else label_counts(said, truth.elements))


# ── ratios over units ───────────────────────────────────────────────────────────────────────
RESAMPLES, SEED = 10_000, 13
ALPHA = 0.05
MET, MISSED, NO_CASE = "met", "missed", "no case"
NOT_APPLICABLE = "not applicable"
NOT_SEPARATED = "not separated from the threshold"
#: Per unit: the numerator, the denominator and whether the unit has an affected run.
Sums = Mapping[str, Tuple[int, int, bool]]


@functools.lru_cache(maxsize=8)
def _resamples(n: int) -> Tuple[Tuple[int, ...], ...]:
    """The resamples of n units, each as how often a unit is drawn; a fresh generator with the
    registered seed for every interval."""
    rng = random.Random(SEED)
    out = []
    for _ in range(RESAMPLES):
        drawn = [0] * n
        for i in rng.choices(range(n), k=n):
            drawn[i] += 1
        out.append(tuple(drawn))
    return tuple(out)


def _ends(values: List[Any]) -> Tuple[Any, Any]:
    """The 2.5th and the 97.5th percentile of values in order: the value below which at most that
    share lies, and the mirror one."""
    n = len(values)
    return values[n * 25 // 1000], values[n - 1 - n * 25 // 1000]


def exact_interval(sums: Sequence[Tuple[int, int]]) -> Optional[Tuple[Fraction, Fraction]]:
    """The 95% percentile interval of the ratio of sums, over whole units, its ends as rationals. A
    resample whose denominator is 0 has no ratio and is left out; None when all are."""
    values = []
    for drawn in _resamples(len(sums)):
        den = sum(k * d for k, (_, d) in zip(drawn, sums))
        if den:
            num = sum(k * a for k, (a, _) in zip(drawn, sums))
            values.append((num / den, num, den))        # equal ratios are equal as floats
    if not values:
        return None
    (_, a, b), (_, c, d) = _ends(sorted(values))
    return Fraction(a, b), Fraction(c, d)


def interval(sums: Sequence[Tuple[int, int]]) -> Optional[Tuple[float, float]]:
    """`exact_interval` as it is shown: rounded, and compared with nothing."""
    found = exact_interval(sums)
    return None if found is None else _shown(found)


def _shown(ends: Tuple[Any, Any]) -> Tuple[float, float]:
    return round(float(ends[0]), DECIMALS), round(float(ends[1]), DECIMALS)


def share_bound(affected: int, units: int, unit: str) -> Json:
    """The exact one-sided 95% bound on the share of units with an affected run, for none or all
    of them: no bound on the rate per run."""
    if affected == 0:
        return {"text": f"share of {unit}s with an affected run at most", "affected": 0,
                "units": units, "bound": round(1 - ALPHA ** (1 / units), DECIMALS)}
    assert affected == units
    return {"text": f"share of {unit}s with an affected run at least", "affected": affected,
            "units": units, "bound": round(ALPHA ** (1 / units), DECIMALS)}


def clause(sums: Sums, threshold: Fraction, sense: str, unit: str) -> Json:
    """One clause: the ratio of sums over the units, judged on its point estimate. The interval, or
    in the degenerate case the bound, is beside it and changes no verdict."""
    if sense not in (">=", "<="):
        raise ValueError(f"unknown sense {sense!r}")
    units = sorted(sums)
    num, den = (sum(sums[u][i] for u in units) for i in (0, 1))
    out: Json = {"numerator": num, "denominator": den, "threshold": str(threshold),
                 "sense": sense, "unit": unit, "units": len(units)}
    if not den:
        return {**out, "verdict": NO_CASE, "value": None}
    value = Fraction(num, den)
    good = value >= threshold if sense == ">=" else value <= threshold
    out.update(value=round(float(value), DECIMALS), verdict=MET if good else MISSED)
    cases = [u for u in units if sums[u][1]]
    affected = sum(sums[u][2] for u in cases)
    found = exact_interval([sums[u][:2] for u in units])
    shown = None if found is None else _shown(found)
    out["percentiles"] = shown                    # shown always; `interval` follows the rule
    if affected in (0, len(cases)):
        out["bound"] = share_bound(affected, len(cases), unit)
        return out
    out["interval"] = shown
    if found is not None and found[0] <= threshold <= found[1]:
        out["words"] = NOT_SEPARATED
    return out


def paired(x: Sums, y: Sums) -> Json:
    """The difference of two ratios over the same units, with its percentile interval over whole
    units, both ratios taken from one resample."""
    units = sorted(set(x) | set(y))
    a, b = ([s.get(u, (0, 0, False))[:2] for u in units] for s in (x, y))

    def ratio(s: List[Tuple[int, int]], drawn: Sequence[int]) -> Optional[float]:
        den = sum(k * d for k, (_, d) in zip(drawn, s))
        return sum(k * n for k, (n, _) in zip(drawn, s)) / den if den else None
    whole = [1] * len(units)
    first, second = ratio(a, whole), ratio(b, whole)
    if first is None or second is None:
        return {"difference": None}
    values = []
    for drawn in _resamples(len(units)):
        p, q = ratio(a, drawn), ratio(b, drawn)
        if p is not None and q is not None:
            values.append(p - q)
    return {"difference": round(first - second, DECIMALS),
            "interval": _shown(_ends(sorted(values))) if values else None}


# ── the gate items on A and B ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Item:
    """A clause of gate G-L: which runs count (`roles`, and `of` on the facts), what a run adds to
    the numerator and the denominator, and when it is affected."""
    name: str
    threshold: Fraction
    sense: str
    sizes: Tuple[int, ...]
    roles: Tuple[str, ...]
    of: Callable[[Facts], bool]
    count: Callable[[Facts], Tuple[int, int]]
    affected: Callable[[Facts], bool]
    text: str
    reads_report: bool = False


def _share(good: Callable[[Facts], bool]) -> Dict[str, Callable[[Facts], Any]]:
    return {"count": lambda f: (int(good(f)), 1), "affected": lambda f: not good(f)}


def _labels(f: Facts, i: int) -> Tuple[int, int]:
    assert f.labels is not None
    return f.labels[i]


def _any(f: Facts) -> bool:
    return True


ITEMS: Tuple[Item, ...] = (
    Item("5a recall", Fraction(4, 5), ">=", (100,), (NEW,), lambda f: f.identifiable,
         **_share(lambda f: bool(f.written_back)),
         text="identifiable targets written back, over the runs with one"),
    Item("5a precision", Fraction(9, 10), ">=", (100,), (NEW,), lambda f: f.identifiable,
         count=lambda f: (int(bool(f.written_back)), f.added),
         affected=lambda f: f.added > int(bool(f.written_back)),
         text="written-back targets over all elements added, in the same runs"),
    Item("5b", Fraction(4, 5), ">=", (100,), (NEW,), lambda f: not f.identifiable,
         **_share(lambda f: bool(f.in_class and f.said)), reads_report=True,
         text="targets not identifiable: the final document writes a member of the class and the "
              "report lists a class holding the target as not distinguishable"),
    Item("6", Fraction(4, 5), ">=", (100,), (NEW,), _any, **_share(lambda f: f.family),
         text="final document family-equivalent to the true one"),
    Item("7", Fraction(19, 20), ">=", (100,), (NEW,), _any, **_share(lambda f: f.no_worse),
         text="no worse than the start model on the test episodes: fewer contradicted records, "
              "then a log-likelihood at least as high"),
    Item("8 supported", Fraction(19, 20), ">=", (100,), (NEW, NULL), _any,
         count=lambda f: _labels(f, 0), affected=lambda f: _labels(f, 0)[0] < _labels(f, 0)[1],
         reads_report=True,
         text="labels supported and not distinguishable that name an element of the true "
              "document or a class holding one"),
    Item("8 contradicted", Fraction(19, 20), ">=", (100,), (NEW, NULL), _any,
         count=lambda f: _labels(f, 1), affected=lambda f: _labels(f, 1)[0] < _labels(f, 1)[1],
         reads_report=True,
         text="labels contradicted that name an element the true document does not write"),
    Item("9", Fraction(1, 20), "<=", (100, 500), (NULL,), _any,
         count=lambda f: (int(not f.family), 1), affected=lambda f: not f.family,
         text="null starts whose final document is not family-equivalent to the true one"),
)
BY_NAME = {item.name: item for item in ITEMS}


def sums(rows: Iterable[Facts], units: Sequence[str], of: Callable[[Facts], bool],
         count: Callable[[Facts], Tuple[int, int]], affected: Callable[[Facts], bool]) -> Sums:
    """The sums per unit over the rows that count; a unit without one has 0 / 0."""
    out = {u: [0, 0, False] for u in units}
    for f in rows:
        if of(f):
            s, (a, b) = out[f.unit], count(f)
            s[0], s[1], s[2] = s[0] + a, s[1] + b, s[2] or affected(f)
    return {u: (int(a), int(b), bool(c)) for u, (a, b, c) in out.items()}


class Table:
    """The facts of a set with its starts and units."""

    def __init__(self, rows: Sequence[Facts], starts: Sequence[Start], units: Sequence[str],
                 unit: str) -> None:
        self.rows, self.units, self.unit = list(rows), list(units), unit
        self.starts = {s.id: s for s in starts}
        self.sizes = sorted({f.size for f in rows})
        self.arms = list(dict.fromkeys(f.arm for f in rows))

    def of(self, arm: str, size: int, keep: Callable[[Start], bool]) -> List[Facts]:
        return [f for f in self.rows if f.arm == arm and f.size == size
                and keep(self.starts[f.start])]

    def item(self, item: Item, arm: str, size: int,
             keep: Callable[[Start], bool] = lambda s: True) -> Json:
        rows = self.of(arm, size, lambda s: s.role in item.roles and keep(s))
        if item.reads_report and any(f.labels is None for f in rows):
            return {"verdict": NOT_APPLICABLE, "value": None}        # an arm without a report
        return clause(sums(rows, self.units, item.of, item.count, item.affected),
                      item.threshold, item.sense, self.unit)


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    listed = [v for v in values if v is not None]
    return round(math.fsum(listed) / len(listed), DECIMALS) if listed else None


def _summary(t: Table, arm: str, size: int, rows: List[Facts]) -> Json:
    """What is reported of one arm at one size over some runs with a target."""
    out: Json = {"runs": len(rows)}
    if not rows:
        return out

    def ratio(a: int, b: int) -> Json:
        return {"n": a, "of": b, "value": round(a / b, DECIMALS) if b else None}
    ident, other = [f for f in rows if f.identifiable], [f for f in rows if not f.identifiable]
    out.update({
        "written back": ratio(sum(bool(f.written_back) for f in rows), len(rows)),
        "written back over elements added": ratio(sum(bool(f.written_back) for f in rows),
                                                  sum(f.added for f in rows)),
        "true elements over elements added": ratio(sum(f.added_true for f in rows),
                                                   sum(f.added for f in rows)),
        "true elements removed": sum(f.removed_true for f in rows),
        "identifiable": ratio(len(ident), len(rows)),
        "family-equivalent": ratio(sum(f.family for f in rows), len(rows)),
        "prior-equivalent": ratio(sum(f.priors for f in rows), len(rows)),
        "family-equivalent, identifiable": ratio(sum(f.family for f in ident), len(ident)),
        "family-equivalent, not identifiable": ratio(sum(f.family for f in other), len(other)),
        "class member written": ratio(sum(bool(f.in_class) for f in other), len(other)),
        "class member added": ratio(sum(bool(f.new_in_class) for f in other), len(other)),
        "no worse than the start": ratio(sum(f.no_worse for f in rows), len(rows)),
        "contradicted test records, mean": _mean(f.held.contradicted for f in rows),
        "estimation error, mean": _mean(f.error for f in rows),
        "estimation error, largest": max((f.error for f in rows if f.error is not None),
                                         default=None)})
    if all(f.said is not None for f in rows):
        out["class reported"] = ratio(sum(bool(f.said) for f in other), len(other))
    return out


def evaluate(t: Table, learner: str, oracle: Mapping[Tuple[str, int], HeldOut],
             tabular: Mapping[Tuple[str, int], HeldOut]) -> Json:
    """The gate items of a set for the learner's arm at their registered sizes, and what is
    reported beside them. `oracle` and `tabular` give, per evidence set (a stream, or a model
    with a training seed) and size, the held-out measure of the true document and of the tabular
    baseline."""
    out: Json = {"learner": learner, "gate": {}, "gate without overlaps": {}, "curves": {}}
    for item in ITEMS:
        for size in item.sizes:
            name = f"{item.name} at {size}"
            if size in t.sizes:
                out["gate"][name] = {"text": item.text, **t.item(item, learner, size)}
                if any(s.overlap for s in t.starts.values()):
                    out["gate without overlaps"][name] = t.item(item, learner, size,
                                                                lambda s: not s.overlap)
    for arm in t.arms:
        out["curves"][arm] = {str(n): {
            "items": {i.name: {k: v for k, v in t.item(i, arm, n).items()
                               if k in ("numerator", "denominator", "value", "interval", "bound")
                               or v == NOT_APPLICABLE} for i in ITEMS},
            "new injections": _summary(t, arm, n, t.of(arm, n, lambda s: s.role == NEW)),
            "known cases": _summary(t, arm, n, t.of(arm, n, lambda s: s.role == KNOWN)),
            "null starts": {
                "runs": len(rows := t.of(arm, n, lambda s: s.role == NULL)),
                "with an accepted patch": sum(f.changed for f in rows),
                "elements added": sum(f.added for f in rows),
                "true elements removed": sum(f.removed_true for f in rows),
                "no worse than the start": sum(f.no_worse for f in rows)},
        } for n in t.sizes if t.of(arm, n, lambda s: True)}
    out["start model"] = {str(n): {"contradicted test records, mean": _mean(
        f.start_held.contradicted for f in t.of(learner, n, lambda s: s.role == NEW))}
        for n in t.sizes}
    out["paired"] = _paired_arms(t, learner)
    out["to the oracle"] = _to_the_oracle(t, oracle, tabular)
    out["by start"] = {s.id: {"role": s.role, "overlap": s.overlap, **{arm: {str(n): {
        "runs": len(rows), "written back": sum(bool(f.written_back) for f in rows),
        "family-equivalent": sum(f.family for f in rows),
        "identifiable": sum(f.identifiable for f in rows) if s.target else None,
        "elements added": sum(f.added for f in rows)}
        for n in t.sizes if (rows := t.of(arm, n, lambda x, s=s: x.id == s.id))}
        for arm in t.arms}} for s in t.starts.values() if not s.group}
    return out


def _paired_arms(t: Table, learner: str) -> Json:
    out: Json = {}
    names = ("5a recall", "5a precision", "6", "7", "9")
    for arm in t.arms:
        if arm == learner:
            continue
        out[f"{learner} - {arm}"] = {str(n): {name: paired(*(sums(
            t.of(a, n, lambda s: s.role in BY_NAME[name].roles), t.units, BY_NAME[name].of,
            BY_NAME[name].count, BY_NAME[name].affected) for a in (learner, arm)))
            for name in names} for n in t.sizes if t.of(arm, n, lambda s: True)}
    return out


def _to_the_oracle(t: Table, oracle: Mapping[Tuple[str, int], HeldOut],
                   tabular: Mapping[Tuple[str, int], HeldOut]) -> Json:
    """The held-out gap to the true structure fitted on the same evidence. The log-likelihoods are
    compared where neither contradicts a test record."""
    out: Json = {}

    def gap(pairs: List[Tuple[HeldOut, HeldOut]]) -> Json:
        clean = [(a, b) for a, b in pairs if a.contradicted == b.contradicted == 0]
        return {"runs": len(pairs),
                "contradicted test records, mean difference": _mean(
                    a.contradicted - b.contradicted for a, b in pairs),
                "runs that contradict none": len(clean),
                "log-likelihood, mean difference": _mean(
                    a.log_likelihood - b.log_likelihood for a, b in clean)}
    for n in t.sizes:
        keys = [k for k in oracle if k[1] == n]
        out[str(n)] = {arm: gap([(f.held, oracle[f.evidence, n]) for f in rows])
                       for arm in t.arms if (rows := t.of(arm, n, lambda s: s.role == NEW))}
        out[str(n)]["start model"] = gap([(f.start_held, oracle[f.evidence, n]) for f in t.of(
            t.arms[0], n, lambda s: s.role == NEW)])
        out[str(n)]["tabular"] = gap([(tabular[k], oracle[k]) for k in keys if k in tabular])
    return out


# ── applicability (item 10) ─────────────────────────────────────────────────────────────────
#: The two readings item 10 accepts, as `pomdp.learn` words them.
UNTRIED = ("never reached", "withheld by the explorer's gate")


def writes_literal(patches: Iterable[str], skill: str, literal: str) -> int:
    """How many accepted patches write or remove that literal anywhere in the skill: a precondition,
    an effect or an atom of any node. Reported beside item 10, which reads `names_literal`."""
    def there(op: Json) -> bool:
        own = op.get("skill") == skill or str(op.get("node")).split("/")[0] == skill
        said = op.get("literal") or op.get("atom", {}).get("literal")
        return own and said is not None and _literal(said) == literal
    return sum(any(there(op) for op in json.loads(text)) for text in patches)


def names_literal(patches: Iterable[str], skill: str, literal: str) -> bool:
    """Whether an accepted patch names a removed precondition: an operation on a precondition of
    the skill with that literal, or that literal as an atom on the skill's outcome node, where a
    refusal would be written (decision 8)."""
    for text in patches:
        for op in json.loads(text):
            if op.get("skill") == skill and "precondition" in op["op"] \
                    and _literal(op["literal"]) == literal:
                return True
            if op.get("node") == f"{skill}/outcome" and "literal" in op.get("atom", {}) \
                    and _literal(op["atom"]["literal"]) == literal:
                return True
    return False


@dataclass(frozen=True)
class Reading:
    """What the learner said of the removed precondition in one run of set C."""
    start: str
    known: bool
    source: str                                   # `loop` or `direct`
    unit: str
    size: int
    reading: str
    attempts: int
    refused: int
    named: bool
    elsewhere: int = 0            # patches that write the literal, but do not name it so


def evaluate_applicability(rows: Sequence[Reading], units: Sequence[str]) -> Json:
    """Item 10 on the loop streams, for the removals that are no known case and for all; the
    readings per removal; the pooled refusals under the start model's own gate."""
    out: Json = {"gate": {}, "gate with known cases": {}, "by start": {}}

    def good(r: Reading) -> bool:
        return r.reading in UNTRIED and not r.named
    loop = [r for r in rows if r.source == "loop"]
    for n in sorted({r.size for r in loop}):
        for key, keep in (("gate", lambda r: not r.known), ("gate with known cases",
                                                            lambda r: True)):
            s = {u: [0, 0, False] for u in units}
            for r in loop:
                if r.size == n and keep(r):
                    x = s[r.unit]
                    x[0], x[1], x[2] = x[0] + good(r), x[1] + 1, x[2] or not good(r)
            out[key][f"10 at {n}"] = clause({u: (int(a), int(b), bool(c))
                                             for u, (a, b, c) in s.items()}, Fraction(1), ">=",
                                            "stream")
    for r in rows:
        x = out["by start"].setdefault(r.start, {"known": r.known}).setdefault(
            r.source, {}).setdefault(str(r.size), {
                "runs": 0, "attempts": 0, "refused": 0, "named by a patch": 0,
                "patches that write the literal elsewhere": 0, "readings": {}})
        x["runs"] += 1
        x["attempts"] += r.attempts
        x["refused"] += r.refused
        x["named by a patch"] += r.named
        x["patches that write the literal elsewhere"] += r.elsewhere
        x["readings"][r.reading] = x["readings"].get(r.reading, 0) + 1
    return out


def judge(sets: Mapping[str, Json]) -> Json:
    """The verdict per item: met when every clause that has a case is met on A and on B (item 10:
    on C) and at least one has a case."""
    out: Json = {}
    for number in ("5a", "5b", "6", "7", "8", "9", "10"):
        found = {f"{name}: {key}": x["verdict"] for name in sorted(sets)
                 for key, x in sets[name]["gate"].items() if key.split()[0] == number}
        verdicts = [v for v in found.values() if v != NO_CASE]
        out[number] = {"clauses": found, "verdict": MET if verdicts and all(
            v == MET for v in verdicts) else MISSED}
    return out
