"""Compile a declared-domain IR and its problem into exact POMDP tables (ADR T1 decision 5).

The tables are the input of POMDPTools' `SparseTabularPOMDP` (`julia/compile_tabular.jl` reads
the JSON form): `T[a][s] -> {s': p}`, `Z[a][s'] -> {o: p}`, `R[s][a] = E[r | s, a]`, an initial
belief, terminal states and the discount. Every number is an exact `Fraction`.

The NO-OP BIT (owner decision 2026-12-04, recorded as an amendment to ADR T1): a compiled state
is a pair (literal state, no-op). The IR's observation rule depends on whether the action
was applicable in the PRE-state (a rejected call, or any call in an absorbing goal state, reports
default symbols), while a `SparseTabularPOMDP` conditions observations on the action and the POST
state only. The bit records "the last call did nothing", which makes the rule a function of the
post state: `Z[a][(s', no-op)]` is all-defaults, and `Z[a][(s', executed)]` is the skill's
observation cases evaluated on s'. Transitions and rewards ignore the bit.

Indices are stable under refits: states, actions and observations are enumerated from the
STRUCTURAL support (every branch a distribution's form allows), which does not depend on
parameter values, and each list is sorted.

This module shares no evaluation code with `pomdp.reference`: it grounds every action once into
literal sets and works on those, while the reference interprets the lifted IR per query.
"""
from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Tuple, Union

from shared.skill_ir import (
    WILDCARD,
    Bernoulli,
    Deterministic,
    Distribution,
    DomainIR,
    LiftedLiteral,
    ParameterEquals,
    ProblemIR,
)

from pomdp.ground import (
    GroundAction,
    GroundLiteral,
    Grounding,
    State,
    literal_text,
    resolve,
    sorted_states,
    state_text,
)

FORMAT = "maaos-pomdp-tables/1"
NO_OP_SUFFIX = " [no-op]"

#: A probability in a table: exact when compiled, a float when read from a Julia export.
Number = Union[Fraction, float]
#: A sparse row: (column index, probability) pairs in increasing index order.
Row = Tuple[Tuple[int, Number], ...]


@dataclass(frozen=True)
class Tables:
    """A tabular POMDP over named, ordered states, actions and observations."""
    model: Mapping[str, str]                 # provenance of the tables (IR digests or a source)
    states: Tuple[str, ...]
    actions: Tuple[str, ...]
    observations: Tuple[str, ...]
    T: Tuple[Tuple[Row, ...], ...]           # T[a][s]
    Z: Tuple[Tuple[Row, ...], ...]           # Z[a][s']
    R: Tuple[Tuple[Number, ...], ...]        # R[s][a]
    b0: Row
    terminals: Tuple[int, ...]
    discount: Number

    def to_json(self) -> Dict[str, Any]:
        """The JSON form `julia/compile_tabular.jl` reads (probabilities as floats)."""
        S, A, Obs = self.states, self.actions, self.observations
        return {
            "format": FORMAT,
            "model": dict(self.model),
            "states": list(S),
            "actions": list(A),
            "observations": list(Obs),
            "T": [{"s": S[s], "a": A[a], "sp": S[sp], "p": float(p)}
                  for a, rows in enumerate(self.T) for s, row in enumerate(rows) for sp, p in row],
            "Z": [{"a": A[a], "sp": S[sp], "o": Obs[o], "p": float(p)}
                  for a, rows in enumerate(self.Z) for sp, row in enumerate(rows) for o, p in row],
            "R": [{"s": S[s], "a": A[a], "r": float(r)}
                  for s, row in enumerate(self.R) for a, r in enumerate(row)],
            "b0": [{"s": S[s], "p": float(p)} for s, p in self.b0],
            "terminals": [S[s] for s in self.terminals],
            "discount": float(self.discount),
        }

    def dumps(self) -> str:
        """Byte-stable serialization for committed artifacts."""
        return json.dumps(self.to_json(), indent=1, ensure_ascii=True) + "\n"

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Tables":
        """Read the JSON form (probabilities become floats)."""
        if data.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} document")
        S, A, Obs = (tuple(data[k]) for k in ("states", "actions", "observations"))
        si, ai, oi = ({n: i for i, n in enumerate(v)} for v in (S, A, Obs))
        T: List[List[Dict[int, float]]] = [[{} for _ in S] for _ in A]
        Z: List[List[Dict[int, float]]] = [[{} for _ in S] for _ in A]
        R = [[0.0 for _ in A] for _ in S]
        for t in data["T"]:
            T[ai[t["a"]]][si[t["s"]]][si[t["sp"]]] = float(t["p"])
        for z in data["Z"]:
            Z[ai[z["a"]]][si[z["sp"]]][oi[z["o"]]] = float(z["p"])
        for r in data["R"]:
            R[si[r["s"]]][ai[r["a"]]] = float(r["r"])
        return cls(
            model=dict(data["model"]),
            states=S, actions=A, observations=Obs,
            T=tuple(tuple(_row(d) for d in rows) for rows in T),
            Z=tuple(tuple(_row(d) for d in rows) for rows in Z),
            R=tuple(tuple(row) for row in R),
            b0=_row({si[b["s"]]: float(b["p"]) for b in data["b0"]}),
            terminals=tuple(sorted(si[s] for s in data["terminals"])),
            discount=float(data["discount"]),
        )


def _row(entries: Mapping[int, Any]) -> Row:
    return tuple(sorted((i, p) for i, p in entries.items() if p != 0))


def problem_digest(problem: ProblemIR) -> str:
    blob = json.dumps(problem.canonical(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ── grounded actions (the compiler's own representation) ────────────────────────────

#: A grounded condition: ("lit", (name, args), positive) or ("const", value)
_Cond = Tuple[Any, ...]


@dataclass(frozen=True)
class _Compiled:
    action: GroundAction
    pre_true: Tuple[GroundLiteral, ...]                 # must hold
    pre_false: Tuple[Tuple[str, Tuple[str, ...]], ...]  # no grounding may match (wildcards ok)
    outcome_cases: Tuple[Tuple[Tuple[_Cond, ...], Tuple[Tuple[str, Fraction], ...]], ...]
    effects: Mapping[str, Tuple[FrozenSet[GroundLiteral], FrozenSet[GroundLiteral]]]
    channels: Tuple[Tuple[Tuple[Tuple[_Cond, ...], Tuple[Tuple[str, Fraction], ...]], ...], ...]


class _Compiler:
    def __init__(self, grounding: Grounding) -> None:
        self.g = grounding
        self.channels = grounding.domain.observation_channels
        self.defaults = tuple(ch.default for ch in self.channels)
        self.compiled = [self._compile(a) for a in grounding.actions]

    def _dist(self, distribution: Distribution) -> Tuple[Tuple[str, Fraction], ...]:
        if isinstance(distribution, Deterministic):
            return ((distribution.label, Fraction(1)),)
        assert isinstance(distribution, Bernoulli)
        p = self.g.probability(distribution.p)
        return ((distribution.then_label, p), (distribution.else_label, 1 - p))

    def _conds(self, when, binding) -> Tuple[_Cond, ...]:
        out: List[_Cond] = []
        for atom in when:
            if isinstance(atom, ParameterEquals):        # decided by the grounding alone
                out.append(("const", binding[atom.parameter] == atom.constant))
            else:
                assert isinstance(atom, LiftedLiteral)
                literal = (str(atom.predicate.name), resolve(atom.predicate, binding))
                out.append(("lit", literal, atom.positive))
        return tuple(out)

    def _compile(self, action: GroundAction) -> _Compiled:
        skill = self.g.skill_of(action)
        binding = self.g.binding(action)
        pre_true = tuple((str(p.name), resolve(p, binding)) for p in skill.preconditions)
        pre_false = tuple((str(p.name), resolve(p, binding)) for p in skill.negative_preconditions)
        if skill.outcomes:
            groups = [(o.label, o.effects) for o in skill.outcomes]
        else:
            groups = [(skill.outcome_label, skill.effects)]
        effects = {}
        for label, effs in groups:
            deletes: set = set()
            adds: set = set()
            for e in effs:
                name, pattern = str(e.predicate.name), resolve(e.predicate, binding)
                if e.positive:
                    adds.add((name, pattern))
                else:
                    deletes.update(self.g.all_groundings(name, pattern))
            effects[label] = (frozenset(deletes), frozenset(adds))
        if len(groups) >= 2:
            cases = tuple((self._conds(c.when, binding), self._dist(c.distribution))
                          for c in skill.outcome_cases)
        else:
            cases = (((), ((groups[0][0], Fraction(1)),)),)
        listed = {co.channel: co for co in skill.observation_cases}
        channels: List[Tuple[Tuple[Tuple[_Cond, ...], Tuple[Tuple[str, Fraction], ...]], ...]] = []
        for ch in self.channels:
            co = listed.get(ch.name)
            if co is None:
                channels.append((((), ((ch.default, Fraction(1)),)),))
            else:
                channels.append(tuple((self._conds(c.when, binding), self._dist(c.distribution))
                                      for c in co.cases))
        return _Compiled(action, pre_true, pre_false, cases, effects, tuple(channels))

    # ── evaluation over the grounded form ─────────────────────────────────────────

    def _holds(self, state: State, cond: _Cond) -> bool:
        if cond[0] == "const":
            return bool(cond[1])
        _, literal, positive = cond
        return self.g.holds(state, literal) == positive

    def _first(self, state: State, cases) -> Tuple[Tuple[str, Fraction], ...]:
        for conds, dist in cases:
            if all(self._holds(state, c) for c in conds):
                return dist
        raise AssertionError("decision lists end in an unconditional case")

    def applicable(self, state: State, c: _Compiled) -> bool:
        return (all(self.g.holds(state, lit) for lit in c.pre_true)
                and not any(self._matches(state, name, pattern) for name, pattern in c.pre_false))

    def _matches(self, state: State, name: str, pattern: Tuple[str, ...]) -> bool:
        if WILDCARD not in pattern:
            return self.g.holds(state, (name, pattern))
        return self.g.any_holds(state, name, pattern)

    def successors(self, state: State, c: _Compiled) -> List[Tuple[State, Fraction]]:
        """Post states of an applicable action, structural support kept (p is never 0 or 1
        except for Deterministic)."""
        out = []
        for label, p in self._first(state, c.outcome_cases):
            deletes, adds = c.effects[label]
            out.append(((state - deletes) | adds, p))
        return out

    def observation(self, c: _Compiled, post: State, no_op: bool
                    ) -> List[Tuple[Tuple[FrozenSet[GroundLiteral], Tuple[str, ...]], Fraction]]:
        visible = frozenset(lit for lit in post
                            if self.g.is_observable(lit[0]) and self.g.predicates[lit[0]].fluent)
        if no_op:
            return [((visible, self.defaults), Fraction(1))]
        combos: List[Tuple[Tuple[str, ...], Fraction]] = [((), Fraction(1))]
        for cases in c.channels:
            combos = [(syms + (s,), p * q) for syms, p in combos
                      for s, q in self._first(post, cases)]
        return [((visible, syms), p) for syms, p in combos]


def observation_text(visible: FrozenSet[GroundLiteral], symbols: Sequence[str],
                     channels: Sequence[str]) -> str:
    seen = " ".join(sorted(literal_text(lit) for lit in visible)) or "{}"
    heard = " ".join(f"{c}={s}" for c, s in zip(channels, symbols))
    return f"{seen} | {heard}" if heard else seen


def compile_tables(domain: DomainIR, problem: ProblemIR) -> Tables:
    """Exact tables for (domain, problem), with the no-op bit in every compiled state."""
    g = Grounding(domain, problem)
    c = _Compiler(g)
    CState = Tuple[State, bool]

    # Structural support: initial assignments, then everything reachable.
    initial = g.initial_support()
    start: List[CState] = [(s, False) for s, _ in initial]
    seen = set(start)
    queue = deque(start)
    transitions: Dict[Tuple[CState, int], List[Tuple[CState, Fraction]]] = {}
    while queue:
        cs = queue.popleft()
        state = cs[0]
        for ai, comp in enumerate(c.compiled):
            if g.is_goal(state) or not c.applicable(state, comp):
                nxt: List[Tuple[CState, Fraction]] = [((state, True), Fraction(1))]
            else:
                nxt = [((post, False), p) for post, p in c.successors(state, comp)]
            transitions[(cs, ai)] = nxt
            for ns, _ in nxt:
                if ns not in seen:
                    seen.add(ns)
                    queue.append(ns)

    literal_order = sorted_states(list({s for s, _ in seen}))
    rank = {s: i for i, s in enumerate(literal_order)}
    cstates = sorted(seen, key=lambda cs: (rank[cs[0]], cs[1]))
    si = {cs: i for i, cs in enumerate(cstates)}
    names = tuple(state_text(s) + (NO_OP_SUFFIX if no_op else "") for s, no_op in cstates)

    # Observation rows: Z[a][(s', bit)] for every action and every compiled state.
    channel_names = [ch.name for ch in g.domain.observation_channels]
    z_rows: Dict[Tuple[int, int], List[Tuple[str, Fraction]]] = {}
    for ai, comp in enumerate(c.compiled):
        for (post, no_op) in cstates:
            z_rows[(ai, si[(post, no_op)])] = [
                (observation_text(vis, syms, channel_names), p)
                for (vis, syms), p in c.observation(comp, post, no_op)
            ]
    observations = tuple(sorted({o for row in z_rows.values() for o, _ in row}))
    oi = {o: i for i, o in enumerate(observations)}

    rewards = problem.rewards
    T, Z, R = [], [], []
    for ai, comp in enumerate(c.compiled):
        T.append(tuple(_merge((si[ns], p) for ns, p in transitions[(cs, ai)]) for cs in cstates))
        Z.append(tuple(_merge((oi[o], p) for o, p in z_rows[(ai, s)]) for s in range(len(cstates))))
    for (state, _) in cstates:
        row = []
        for comp in c.compiled:
            if g.is_goal(state):
                row.append(Fraction(0))
            elif not c.applicable(state, comp):
                row.append(rewards.step)
            else:
                arrive = sum((p for post, p in c.successors(state, comp) if g.is_goal(post)),
                             Fraction(0))
                row.append(rewards.step + rewards.skill_reward(comp.action.skill)
                           + rewards.goal * arrive)
        R.append(tuple(row))

    return Tables(
        model={"domain": domain.name, "domain_digest": domain.digest(),
               "problem": problem.name, "problem_digest": problem_digest(problem)},
        states=names,
        actions=tuple(a.name for a in g.actions),
        observations=observations,
        T=tuple(T), Z=tuple(Z), R=tuple(R),
        b0=_merge((si[(s, False)], p) for s, p in initial),
        terminals=tuple(i for i, (s, _) in enumerate(cstates) if g.is_goal(s)),
        discount=problem.discount,
    )


def _merge(entries) -> Row:
    total: Dict[int, Fraction] = {}
    for i, p in entries:
        total[i] = total.get(i, Fraction(0)) + p
    return tuple(sorted((i, p) for i, p in total.items() if p != 0))


def fully_observable(tables: Tables) -> Tables:
    """The MDP relaxation of `tables`: the same T, R, b0, terminals and discount, and an
    observation that names the post state itself (Z deterministic). Its solved value bounds
    the POMDP's from above at every belief."""
    model = dict(tables.model)
    model["relaxation"] = "fully_observable"
    identity = tuple(((sp, Fraction(1)),) for sp in range(len(tables.states)))
    return Tables(model=model, states=tables.states, actions=tables.actions,
                  observations=tables.states, T=tables.T, Z=tuple(identity for _ in tables.actions),
                  R=tables.R, b0=tables.b0, terminals=tables.terminals, discount=tables.discount)
