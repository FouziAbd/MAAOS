"""Structured skill IR (SUPERVISOR_P0_P4_CONTRACT.md:72, :182; ADR T1_PROBABILISTIC_SKILL_IR).

A `DomainIR` is one of two kinds (ADR T1, decision 1):

- A **registry domain** (V1, BoxPush). Every skill's signature is the frozen `REGISTRY`'s
  `SkillSignature` object. It is deterministic and fully observable, uses none of the fields the
  T1 extension added, and its canonical form and digest are exactly the V1 ones. Everything below
  this list about V1 describes this kind.
- A **declared domain** (thesis domains). Every skill's signature is an `ActionSignature`; the
  domain declares its own types, constants, named probability parameters, observation channels and
  hidden predicates, and a skill may have several named outcomes chosen by a decision list of
  normalized distributions, plus per-channel observation decision lists. This module holds that
  model as validated data and its canonical JSON exchange form. It does not evaluate it: the table
  compiler and reference evaluator that implement the semantics in ADR T1 decision 5 belong to the
  thesis `pomdp/` package. `ProblemIR` states one problem over a declared domain. A declared
  skill may declare the predicate patterns it reads in the optional `depends_on` (ADR T12,
  decision 6); the free-text `dependencies` field is unchanged and unrelated to it.

V1 (registry domain) per the project symbolic-model rule: typed signature, declarative
preconditions, explicit dependencies, one deterministic success outcome, deterministic effects,
implicit frame conditions for unmentioned variables, observations, cost (default 1), and
provenance/version metadata.

This module is env-agnostic. The frozen BoxPush V1 domain instance lives in `domain/box_push_v1.py`.

CRITICAL (P0_V1_DECISIONS Decision 6 / supervisor :55): PRECONDITIONS are DECLARATIVE symbolic
predicates only. Applicability and planning may never consult backend reachability, BFS,
occupancy, collision, feasibility predicates or procedural simulation. The IR is intentionally
optimistic; a skill may be symbolically applicable and still fail in the authoritative backend,
and that is an ExecutionDiscrepancy, not a modelling bug. In a declared domain the deterministic
relaxation keeps only each skill's nominal outcome (`outcome_label`), which is the same optimistic
twin, and hidden predicates may not appear in preconditions at all.

The prohibition is scoped to applicability/planning, NOT to effects (Decision 13). A deterministic
skill may declare the world effects its own success semantics imply — see
`SkillIR.predicted_world_effects` — and a P2 predictor may ground them arithmetically. Predicting
where success puts an agent is not the same act as deciding whether it can get there.

Frame conditions are IMPLICIT: any state variable not named in an effect is unchanged.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from shared.skills import (
    REGISTRY,
    GroundedSkillCall,
    OutsideSymbolicModel,
    ParameterType,
    SkillName,
    SkillSignature,
)
from shared.versioning import ModelVersion, Provenance


@dataclass(frozen=True, order=True, slots=True)
class PredicateName:
    value: str

    def __post_init__(self) -> None:
        if not self.value or not self.value.replace("_", "").isalnum():
            raise ValueError(f"invalid predicate name {self.value!r}")

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class Predicate:
    """A LIFTED predicate: `args` are skill parameter names, not concrete identities.

    e.g. Predicate("in_pose", ("agent", "box")) inside GotoPushPose's effects.
    For the two-agent skill, parameter names are "agent1"/"agent2" (positions within the pair).
    In a declared domain an argument may also name a domain constant, or be `WILDCARD` where the
    T1 rules allow it (and in any position of a `depends_on` pattern, ADR T12 decision 6); a
    ground literal of a `ProblemIR` uses the same shape with object names.
    """
    name: PredicateName
    args: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if isinstance(self.name, str):
            object.__setattr__(self, "name", PredicateName(self.name))
        object.__setattr__(self, "args", tuple(self.args))

    @property
    def arity(self) -> int:
        return len(self.args)

    def canonical(self) -> Dict[str, Any]:
        return {"name": str(self.name), "args": list(self.args)}

    def __str__(self) -> str:
        return f"{self.name}({', '.join(self.args)})" if self.args else str(self.name)


@dataclass(frozen=True, slots=True)
class Effect:
    """A deterministic add (positive) or delete (negative) effect."""
    predicate: Predicate
    positive: bool = True

    def canonical(self) -> Dict[str, Any]:
        return {"predicate": self.predicate.canonical(), "positive": self.positive}

    def __str__(self) -> str:
        return f"{'' if self.positive else 'not '}{self.predicate}"


@dataclass(frozen=True, slots=True)
class PredicateDecl:
    """Declaration of a predicate in the domain, with its parameter kinds.

    `observable=False` marks a HIDDEN predicate (declared domains only, ADR T1 decision 2): it
    lives only in the backend and in a belief, and may not appear in a precondition.
    """
    name: PredicateName
    param_types: Tuple[str, ...]     # e.g. ("box",) or ("agent", "box")
    fluent: bool = True
    description: str = ""
    observable: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.name, str):
            object.__setattr__(self, "name", PredicateName(self.name))
        object.__setattr__(self, "param_types", tuple(self.param_types))

    @property
    def arity(self) -> int:
        return len(self.param_types)


#: The V1 object/type universe (SUPERVISOR_P0_P4_CONTRACT.md:64 "objects/types").
#: Every lifted planning variable and every predicate argument carries one of these.
TYPE_AGENT = "agent"
TYPE_BOX = "box"
TYPE_ZONE = "zone"
TYPE_UNIVERSE: Tuple[str, ...] = (TYPE_AGENT, TYPE_BOX, TYPE_ZONE)

#: Call-facing parameter type -> lifted planning type(s).
_SIGNATURE_TO_IR_TYPES = {
    ParameterType.AGENT: (TYPE_AGENT,),
    ParameterType.AGENT_PAIR: (TYPE_AGENT, TYPE_AGENT),
    ParameterType.BOX: (TYPE_BOX,),
    ParameterType.ZONE: (TYPE_ZONE,),
}


# ── Declared-domain vocabulary (ADR T1, decisions 1-4) ─────────────────────────────

#: An argument that ranges over every object of the declared argument type. Allowed only in a
#: negative precondition ("no grounding holds") and a negative effect ("delete every grounding"),
#: and in any position of a `depends_on` pattern (ADR T12, decision 6).
WILDCARD = "*"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\Z")


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str) or not _NAME.match(value):
        raise ValueError(f"invalid {what} name {value!r}")


def _check_rational(value: object, what: str) -> Fraction:
    # bool is an int subclass; a float is inexact. Only exact rationals are accepted.
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{what} must be a Fraction or an int, not {type(value).__name__}")
    return Fraction(value)


def _check_open_unit(value: Fraction, what: str) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{what} must lie strictly between 0 and 1, got {value}")


#: A probability reference: the name of a declared `ParameterDecl`, or a rational constant
#: strictly between 0 and 1.
Probability = Union[str, Fraction]


def _check_probability(p: object, what: str) -> None:
    if isinstance(p, str):
        _check_name(p, f"{what} parameter")
    elif isinstance(p, Fraction):
        _check_open_unit(p, what)
    else:
        raise TypeError(f"{what} must be a parameter name or a Fraction, not {type(p).__name__}")


def _probability_canonical(p: Probability) -> Dict[str, str]:
    return {"parameter": p} if isinstance(p, str) else {"value": str(p)}


@dataclass(frozen=True, slots=True)
class ActionSignature:
    """The signature of a declared-domain skill: its name and cost.

    Its parameters are stated once, in `SkillIR.parameters` / `SkillIR.parameter_types`.
    """
    name: str
    cost: int = 1

    def __post_init__(self) -> None:
        _check_name(self.name, "skill")
        if isinstance(self.cost, bool) or not isinstance(self.cost, int) or self.cost < 0:
            raise ValueError(f"{self.name}: cost must be a non-negative int")


@dataclass(frozen=True, slots=True)
class ObjectDecl:
    """A named object of a declared type (a domain constant or a problem object)."""
    name: str
    type: str

    def __post_init__(self) -> None:
        _check_name(self.name, "object")
        _check_name(self.type, "type")

    def canonical(self) -> Dict[str, Any]:
        return {"name": self.name, "type": self.type}


@dataclass(frozen=True, slots=True)
class BetaPrior:
    """A Beta(a, b) prior over a probability parameter; a and b are positive rationals."""
    a: Fraction
    b: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", _check_rational(self.a, "BetaPrior.a"))
        object.__setattr__(self, "b", _check_rational(self.b, "BetaPrior.b"))
        if self.a <= 0 or self.b <= 0:
            raise ValueError(f"BetaPrior parameters must be positive, got ({self.a}, {self.b})")

    @property
    def mean(self) -> Fraction:
        return self.a / (self.a + self.b)

    def canonical(self) -> Dict[str, Any]:
        return {"beta": [str(self.a), str(self.b)]}


@dataclass(frozen=True, slots=True)
class ParameterDecl:
    """A named probability parameter with a prior and an optional given or fitted value.

    `value` lies strictly between 0 and 1; a certainty is written as a `Deterministic`
    distribution, not as a parameter. Without a value, consumers use the prior mean.
    """
    name: str
    prior: BetaPrior
    value: Optional[Fraction] = None
    note: str = ""

    def __post_init__(self) -> None:
        _check_name(self.name, "parameter")
        if self.value is not None:
            object.__setattr__(
                self, "value", _check_rational(self.value, f"parameter {self.name} value")
            )
            assert self.value is not None
            _check_open_unit(self.value, f"parameter {self.name} value")

    @property
    def effective_value(self) -> Fraction:
        return self.value if self.value is not None else self.prior.mean

    def canonical(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name, "prior": self.prior.canonical()}
        if self.value is not None:
            out["value"] = str(self.value)
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True, slots=True)
class ObservationChannelDecl:
    """A discrete observation channel. The first symbol is its default: it is reported when no
    observation case of the executed skill applies and when the action is inapplicable."""
    name: str
    symbols: Tuple[str, ...]

    def __post_init__(self) -> None:
        _check_name(self.name, "channel")
        object.__setattr__(self, "symbols", tuple(self.symbols))
        for s in self.symbols:
            _check_name(s, f"channel {self.name} symbol")
        if len(self.symbols) < 2 or len(set(self.symbols)) != len(self.symbols):
            raise ValueError(f"channel {self.name}: needs two or more distinct symbols")

    @property
    def default(self) -> str:
        return self.symbols[0]

    def canonical(self) -> Dict[str, Any]:
        return {"name": self.name, "symbols": list(self.symbols)}


@dataclass(frozen=True, slots=True)
class LiftedLiteral:
    """A possibly negated lifted predicate, used as a case-condition atom."""
    predicate: Predicate
    positive: bool = True

    def canonical(self) -> Dict[str, Any]:
        return {"literal": self.predicate.canonical(), "positive": self.positive}


@dataclass(frozen=True, slots=True)
class ParameterEquals:
    """`parameter = constant`, a case-condition atom (allowed only inside a case)."""
    parameter: str
    constant: str

    def __post_init__(self) -> None:
        _check_name(self.parameter, "parameter")
        _check_name(self.constant, "constant")

    def canonical(self) -> Dict[str, Any]:
        return {"equals": [self.parameter, self.constant]}


Atom = Union[LiftedLiteral, ParameterEquals]


@dataclass(frozen=True, slots=True)
class Deterministic:
    """A distribution putting all mass on one label."""
    label: str

    def __post_init__(self) -> None:
        _check_name(self.label, "label")

    @property
    def labels(self) -> Tuple[str, ...]:
        return (self.label,)

    def canonical(self) -> Dict[str, Any]:
        return {"deterministic": self.label}


@dataclass(frozen=True, slots=True)
class Bernoulli:
    """`then_label` with probability `p`, else `else_label`. Normalized by construction."""
    p: Probability
    then_label: str
    else_label: str

    def __post_init__(self) -> None:
        _check_probability(self.p, "Bernoulli p")
        _check_name(self.then_label, "label")
        _check_name(self.else_label, "label")
        if self.then_label == self.else_label:
            raise ValueError(f"Bernoulli labels must differ, got {self.then_label!r} twice")

    @property
    def labels(self) -> Tuple[str, ...]:
        return (self.then_label, self.else_label)

    def canonical(self) -> Dict[str, Any]:
        return {"bernoulli": {"p": _probability_canonical(self.p),
                              "then": self.then_label, "else": self.else_label}}


Distribution = Union[Deterministic, Bernoulli]


@dataclass(frozen=True, slots=True)
class Outcome:
    """A named outcome of a skill with its effects (deletes apply before adds)."""
    label: str
    effects: Tuple[Effect, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _check_name(self.label, "outcome")
        object.__setattr__(self, "effects", tuple(self.effects))

    def canonical(self) -> Dict[str, Any]:
        return {"label": self.label, "effects": [e.canonical() for e in self.effects]}


def _check_atoms(when: Tuple[Any, ...], where: str) -> None:
    for atom in when:
        if isinstance(atom, LiftedLiteral):
            if WILDCARD in atom.predicate.args:
                raise ValueError(f"{where}: wildcard not allowed in a case condition")
        elif not isinstance(atom, ParameterEquals):
            raise ValueError(f"{where}: case atom must be a LiftedLiteral or ParameterEquals")


def _check_distribution(distribution: object, where: str) -> None:
    if not isinstance(distribution, (Deterministic, Bernoulli)):
        raise ValueError(f"{where}: distribution must be Deterministic or Bernoulli")


@dataclass(frozen=True, slots=True)
class OutcomeCase:
    """One entry of a skill's outcome decision list, evaluated on the PRE-state."""
    when: Tuple[Atom, ...]
    distribution: Distribution

    def __post_init__(self) -> None:
        object.__setattr__(self, "when", tuple(self.when))
        _check_atoms(self.when, "outcome case")
        _check_distribution(self.distribution, "outcome case")

    def canonical(self) -> Dict[str, Any]:
        return {"when": [a.canonical() for a in self.when],
                "distribution": self.distribution.canonical()}


@dataclass(frozen=True, slots=True)
class ObservationCase:
    """One entry of a channel's observation decision list, evaluated on the POST-state and the
    bound parameters only (POMDPs.jl `observation(m, a, sp)`)."""
    when: Tuple[Atom, ...]
    distribution: Distribution

    def __post_init__(self) -> None:
        object.__setattr__(self, "when", tuple(self.when))
        _check_atoms(self.when, "observation case")
        _check_distribution(self.distribution, "observation case")

    def canonical(self) -> Dict[str, Any]:
        return {"when": [a.canonical() for a in self.when],
                "distribution": self.distribution.canonical()}


def _check_decision_list(cases: Tuple[Any, ...], where: str) -> None:
    if not cases:
        raise ValueError(f"{where}: a decision list needs at least one case")
    if cases[-1].when:
        raise ValueError(f"{where}: the last case must be unconditional (empty 'when')")


@dataclass(frozen=True, slots=True)
class ChannelObservations:
    """A skill's observation decision list for one channel."""
    channel: str
    cases: Tuple[ObservationCase, ...]

    def __post_init__(self) -> None:
        _check_name(self.channel, "channel")
        object.__setattr__(self, "cases", tuple(self.cases))
        for case in self.cases:
            if not isinstance(case, ObservationCase):
                raise ValueError(f"channel {self.channel}: cases must be ObservationCase")
        _check_decision_list(self.cases, f"channel {self.channel}")

    def canonical(self) -> Dict[str, Any]:
        # Not "channel": that key is the evidence-channel discriminator of the contract types.
        return {"observation_channel": self.channel,
                "cases": [c.canonical() for c in self.cases]}


@dataclass(frozen=True, slots=True)
class SkillIR:
    """One executive skill's model.

    With a registry `SkillSignature` this is the deterministic V1 model and the T1 fields must
    stay empty and `depends_on` absent (`None`). With an `ActionSignature` it is a declared-domain skill (ADR T1 decision 3).
    """
    signature: Union[SkillSignature, ActionSignature]
    parameters: Tuple[str, ...]              # lifted variable names, e.g. ("agent", "box", "zone")
    parameter_types: Tuple[str, ...]         # parallel to `parameters`, drawn from TYPE_UNIVERSE
    preconditions: Tuple[Predicate, ...]
    effects: Tuple[Effect, ...]
    provenance: Provenance
    dependencies: Tuple[str, ...] = field(default_factory=tuple)
    observations: Tuple[str, ...] = field(default_factory=tuple)
    outcome_label: str = "success"           # V1: the one outcome; declared: the NOMINAL outcome
    #: Deterministic WORLD effects that belong to this skill's declared success semantics, written
    #: over the lifted parameters (P0_V1_DECISIONS Decision 13.2). These are what a P2 predictor
    #: may ground and hand to the monitor as `ExecutionDiscrepancy.predicted_world_key` evidence.
    #: They are ARITHMETIC on declared success semantics, never a feasibility query: declaring
    #: "the agent ends on the pose cell" says where success puts it, not whether it can get there.
    #: P2 must ground these WITHOUT BFS, reachability, occupancy, collision or backend simulation.
    predicted_world_effects: Tuple[str, ...] = field(default_factory=tuple)
    # ── declared-domain fields (ADR T1 decision 3); empty for every registry skill ──
    negative_preconditions: Tuple[Predicate, ...] = field(default_factory=tuple)
    outcomes: Tuple[Outcome, ...] = field(default_factory=tuple)
    outcome_cases: Tuple[OutcomeCase, ...] = field(default_factory=tuple)
    observation_cases: Tuple[ChannelObservations, ...] = field(default_factory=tuple)
    #: ADR T12 decision 6: the lifted predicate patterns the skill's local models read. `None` =
    #: not declared, `()` = declared, none. Declared skills only. Unrelated to `dependencies`.
    depends_on: Optional[Tuple[Predicate, ...]] = None

    def __post_init__(self) -> None:
        for name in ("negative_preconditions", "outcomes", "outcome_cases", "observation_cases"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.depends_on is not None:
            object.__setattr__(self, "depends_on", tuple(self.depends_on))
        if isinstance(self.signature, ActionSignature):
            self._check_declared()
            return
        used = [name for name in ("negative_preconditions", "outcomes", "outcome_cases",
                                  "observation_cases") if getattr(self, name)]
        # Present, not non-empty: a registry skill with `depends_on=()` is refused too.
        if self.depends_on is not None:
            used.append("depends_on")
        if used:
            raise ValueError(
                f"{self.name}: a registry skill may not use the declared-domain fields {used}"
            )

        if len(self.parameters) != len(self.parameter_types):
            raise ValueError(f"{self.name}: parameters and parameter_types must be parallel")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"{self.name}: duplicate lifted parameter names")
        bad = [t for t in self.parameter_types if t not in TYPE_UNIVERSE]
        if bad:
            raise ValueError(f"{self.name}: unknown parameter types {bad}")

        # Cross-layer arity: the IR must expand the call-facing signature exactly (Decision 11).
        if len(self.parameters) != self.signature.expanded_arity:
            raise ValueError(
                f"{self.name}: IR declares {len(self.parameters)} lifted parameters but the "
                f"registry signature expands to {self.signature.expanded_arity}"
            )
        expected: list[str] = []
        for p in self.signature.parameters:
            expected.extend(_SIGNATURE_TO_IR_TYPES[p.type])
        if list(self.parameter_types) != expected:
            raise ValueError(
                f"{self.name}: IR parameter types {list(self.parameter_types)} do not match the "
                f"registry signature expansion {expected}"
            )

        declared = set(self.parameters)
        for precondition in self.preconditions:
            unknown = set(precondition.args) - declared
            if unknown:
                raise ValueError(
                    f"{self.name}: precondition {precondition} references undeclared "
                    f"parameters {sorted(unknown)}"
                )
        for e in self.effects:
            unknown = set(e.predicate.args) - declared
            if unknown:
                raise ValueError(
                    f"{self.name}: effect {e} references undeclared parameters {sorted(unknown)}"
                )

    def _check_declared(self) -> None:
        """The domain-independent T1 rules for a declared skill. Rules that need the domain's
        declarations (types, constants, predicates, parameters, channels) are checked by
        `DomainIR`."""
        n = self.name
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "parameter_types", tuple(self.parameter_types))
        if len(self.parameters) != len(self.parameter_types):
            raise ValueError(f"{n}: parameters and parameter_types must be parallel")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"{n}: duplicate lifted parameter names")
        for p in self.parameters:
            _check_name(p, f"{n} parameter")
        for t in self.parameter_types:
            _check_name(t, f"{n} parameter type")
        _check_name(self.outcome_label, f"{n} outcome")

        for kind, literals, wildcard_ok in (("precondition", self.preconditions, False),
                                            ("negative precondition",
                                             self.negative_preconditions, True)):
            for lit in literals:
                if not isinstance(lit, Predicate):
                    raise ValueError(f"{n}: a {kind} must be a Predicate, got {lit!r}")
                if not wildcard_ok and WILDCARD in lit.args:
                    raise ValueError(f"{n}: wildcard not allowed in a {kind}")
        if self.depends_on is not None:
            for pattern in self.depends_on:
                if not isinstance(pattern, Predicate):
                    raise ValueError(f"{n}: a depends_on pattern must be a Predicate, "
                                     f"got {pattern!r}")
            if len(set(self.depends_on)) != len(self.depends_on):
                raise ValueError(f"{n}: a depends_on pattern is listed twice")
        for where, effects in self._effect_groups():
            for e in effects:
                if not isinstance(e, Effect):
                    raise ValueError(f"{n}: {where} must hold Effects, got {e!r}")
                if e.positive and WILDCARD in e.predicate.args:
                    raise ValueError(f"{n}: wildcard not allowed in a positive effect ({where})")

        labels = [o.label for o in self.outcomes]
        if self.outcomes:
            if self.effects:
                raise ValueError(f"{n}: outcomes declared together with plain effects")
            if len(set(labels)) != len(labels):
                raise ValueError(f"{n}: duplicate outcome labels {labels}")
            if self.outcome_label not in labels:
                raise ValueError(
                    f"{n}: nominal outcome_label {self.outcome_label!r} is not one of {labels}"
                )
            if len(self.outcomes) >= 2 and not self.outcome_cases:
                raise ValueError(f"{n}: two or more outcomes need outcome_cases")
            if len(self.outcomes) == 1 and self.outcome_cases:
                raise ValueError(f"{n}: a single outcome always applies and takes no cases")
        elif self.outcome_cases:
            raise ValueError(f"{n}: outcome_cases without outcomes")
        if self.outcome_cases:
            for case in self.outcome_cases:
                if not isinstance(case, OutcomeCase):
                    raise ValueError(f"{n}: outcome_cases must hold OutcomeCase, got {case!r}")
                unknown = set(case.distribution.labels) - set(labels)
                if unknown:
                    raise ValueError(f"{n}: outcome case names unknown outcomes {sorted(unknown)}")
            _check_decision_list(self.outcome_cases, f"{n} outcome_cases")

        channels = []
        for co in self.observation_cases:
            if not isinstance(co, ChannelObservations):
                raise ValueError(f"{n}: observation_cases must hold ChannelObservations")
            channels.append(co.channel)
        if len(set(channels)) != len(channels):
            raise ValueError(f"{n}: a channel appears more than once in observation_cases")

    def _effect_groups(self) -> Tuple[Tuple[str, Tuple[Effect, ...]], ...]:
        return (("effects", self.effects),) + tuple(
            (f"outcome {o.label}", o.effects) for o in self.outcomes
        )

    @property
    def is_declared(self) -> bool:
        """True for a declared-domain skill (an `ActionSignature`)."""
        return isinstance(self.signature, ActionSignature)

    def type_of(self, parameter: str) -> str:
        try:
            return self.parameter_types[self.parameters.index(parameter)]
        except ValueError:
            raise KeyError(f"{self.name}: no lifted parameter {parameter!r}") from None

    @property
    def name(self) -> Union[SkillName, str]:
        return self.signature.name

    @property
    def cost(self) -> int:
        return self.signature.cost

    def bind_values(self, values: Sequence[str]) -> Dict[str, str]:
        """Bind a value tuple to this skill's lifted parameters, positionally.

        This is how a declared domain binds: each domain package maps its own call type to the
        value tuple."""
        values = tuple(values)
        if len(values) != len(self.parameters):
            raise ValueError(
                f"{self.name}: cannot bind {len(values)} values to {len(self.parameters)} parameters"
            )
        return dict(zip(self.parameters, values))

    def bind(self, call: "GroundedSkillCall") -> Dict[str, str]:
        """Bind a grounded call's identities to this skill's lifted planning variables.

        The single place where the call-facing agent PAIR is expanded into two planning
        variables. Order within the pair is canonical (ascending AgentId), so binding is
        deterministic. Everything else maps positionally. Registry skills only; a declared skill
        binds with `bind_values`.
        """
        if isinstance(self.signature, ActionSignature):
            raise TypeError(f"{self.name} is a declared-domain skill; use bind_values()")
        if call.skill is not self.name:
            raise ValueError(f"cannot bind a {call.skill} call to the {self.name} IR")
        values: list[str] = [a.value for a in call.agents]
        if call.box is not None:
            values.append(str(call.box))
        if call.zone is not None:
            values.append(call.zone.value)
        if len(values) != len(self.parameters):
            raise ValueError(
                f"{self.name}: cannot bind {len(values)} values to {len(self.parameters)} parameters"
            )
        return dict(zip(self.parameters, values))

    def unbind(self, binding: Mapping[str, str]) -> "GroundedSkillCall":
        """Inverse of `bind()`: lifted variable binding -> grounded call.

        A planner emits lifted actions, so P2 needs this direction. Round-tripping through
        `bind`/`unbind` re-canonicalizes the agent pair, which matters because the symbolic
        `different(?a1,?a2)` predicate is symmetric: a classical planner grounds both
        `(a0,a1)` and `(a1,a0)`, and both must collapse to the same `GroundedSkillCall`.
        Registry skills only.
        """
        from shared.ids import AgentId, BoxId, ZoneId

        if isinstance(self.signature, ActionSignature):
            raise TypeError(f"{self.name} is a declared-domain skill; it has no GroundedSkillCall")
        missing = set(self.parameters) - set(binding)
        if missing:
            raise ValueError(f"{self.name}: binding is missing {sorted(missing)}")
        agents, box, zone = [], None, None
        for name, kind in zip(self.parameters, self.parameter_types):
            value = binding[name]
            if kind == TYPE_AGENT:
                agents.append(AgentId(value))
            elif kind == TYPE_BOX:
                box = BoxId.parse(value)
            else:
                zone = ZoneId(value)
        return GroundedSkillCall(self.signature.name, tuple(agents), box, zone)

    def canonical(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": str(self.name),
            "parameters": list(self.parameters),
            "parameter_types": list(self.parameter_types),
            "preconditions": [p.canonical() for p in self.preconditions],
            "effects": [e.canonical() for e in self.effects],
            "cost": self.cost,
            "outcome_label": self.outcome_label,
            "dependencies": list(self.dependencies),
            "observations": list(self.observations),
            "predicted_world_effects": list(self.predicted_world_effects),
            "provenance": _provenance_canonical(self.provenance),
        }
        # ADR T1 decision 6: a new key appears only when it differs from its empty default, so
        # every registry skill serializes exactly as in V1.
        if self.negative_preconditions:
            out["negative_preconditions"] = [p.canonical() for p in self.negative_preconditions]
        if self.outcomes:
            out["outcomes"] = [o.canonical() for o in self.outcomes]
        if self.outcome_cases:
            out["outcome_cases"] = [c.canonical() for c in self.outcome_cases]
        if self.observation_cases:
            out["observation_cases"] = {
                co.channel: [c.canonical() for c in co.cases] for co in self.observation_cases
            }
        # ADR T12 decision 6: written when present, so "declared, none" writes `[]`.
        if self.depends_on is not None:
            out["depends_on"] = [p.canonical() for p in self.depends_on]
        return out


def _provenance_canonical(provenance: Provenance) -> Dict[str, str]:
    return {"source": provenance.source, "model_version": str(provenance.model_version)}


@dataclass(frozen=True, slots=True)
class DomainIR:
    """A frozen domain: declared predicates + the symbolic action set.

    A registry domain (every skill on a `REGISTRY` signature) keeps the V1 checks unchanged and
    may not use any declared-domain field. A declared domain (every skill on an
    `ActionSignature`) owns its type universe and declares its constants, parameters and
    observation channels. A domain with no skills is a registry domain. Mixing raises.
    """
    name: str
    model_version: ModelVersion
    predicates: Tuple[PredicateDecl, ...]
    skills: Tuple[SkillIR, ...]
    provenance: Provenance
    types: Tuple[str, ...] = TYPE_UNIVERSE      # :64 objects/types
    # ── declared-domain declarations (ADR T1 decision 2); empty for a registry domain ──
    constants: Tuple[ObjectDecl, ...] = field(default_factory=tuple)
    parameters: Tuple[ParameterDecl, ...] = field(default_factory=tuple)
    observation_channels: Tuple[ObservationChannelDecl, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ("types", "constants", "parameters", "observation_channels"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        decl = {str(p.name): p for p in self.predicates}
        if len(decl) != len(self.predicates):
            raise ValueError("duplicate predicate declarations")
        if len({s.name for s in self.skills}) != len(self.skills):
            raise ValueError("duplicate skills in domain")
        kinds = {s.is_declared for s in self.skills}
        if kinds == {True, False}:
            raise ValueError(
                f"domain {self.name} mixes registry skills and declared-domain skills"
            )
        if kinds == {True}:
            self._check_declared(decl)
            return

        used = [name for name in ("constants", "parameters", "observation_channels")
                if getattr(self, name)]
        if any(not p.observable for p in self.predicates):
            used.append("hidden predicates")
        if used:
            raise ValueError(
                f"domain {self.name}: a registry domain may not use the declared-domain "
                f"features {used}"
            )
        if self.types != TYPE_UNIVERSE:
            raise ValueError(
                f"domain {self.name}: a registry domain's types must be {TYPE_UNIVERSE}"
            )
        # The IR must use the REGISTRY's signature object itself, not a look-alike. A hand-built
        # SkillSignature would let the IR drift from the call-facing contract undetected.
        for s in self.skills:
            if (not isinstance(s.signature, SkillSignature)
                    or s.signature is not REGISTRY.get(s.signature.name)):
                raise ValueError(
                    f"{s.name}: IR signature is not the frozen registry signature object"
                )
        bad_types = [t for p in self.predicates for t in p.param_types if t not in TYPE_UNIVERSE]
        if bad_types:
            raise ValueError(f"predicate declarations use unknown types {sorted(set(bad_types))}")

        # Every predicate used by a skill must be declared, with matching arity AND argument TYPES.
        # The type check is what catches a swapped-argument bug such as in_pose(box, agent),
        # which an arity-only check accepts silently.
        for s in self.skills:
            for p in list(s.preconditions) + [e.predicate for e in s.effects]:
                d = decl.get(str(p.name))
                if d is None:
                    raise ValueError(f"{s.name}: undeclared predicate {p.name}")
                if d.arity != p.arity:
                    raise ValueError(
                        f"{s.name}: predicate {p.name} used with arity {p.arity}, declared {d.arity}"
                    )
                actual = tuple(s.type_of(arg) for arg in p.args)
                if actual != d.param_types:
                    raise ValueError(
                        f"{s.name}: predicate {p.name} applied to types {actual}, "
                        f"declared {d.param_types}"
                    )

    def _check_declared(self, decl: Mapping[str, PredicateDecl]) -> None:
        """The T1 rules that need the domain's declarations (ADR T1 decisions 1-3)."""
        if not self.types or len(set(self.types)) != len(self.types):
            raise ValueError(f"domain {self.name}: types must be non-empty and distinct")
        for t in self.types:
            _check_name(t, "type")
        types = set(self.types)
        constants: Dict[str, str] = {}
        for c in self.constants:
            if c.name in constants:
                raise ValueError(f"domain {self.name}: duplicate constant {c.name}")
            if c.type not in types:
                raise ValueError(f"constant {c.name}: undeclared type {c.type}")
            constants[c.name] = c.type
        parameters = [p.name for p in self.parameters]
        if len(set(parameters)) != len(parameters):
            raise ValueError(f"domain {self.name}: duplicate parameter declarations")
        channels = {ch.name: ch for ch in self.observation_channels}
        if len(channels) != len(self.observation_channels):
            raise ValueError(f"domain {self.name}: duplicate observation channel declarations")
        for p in self.predicates:
            unknown = [t for t in p.param_types if t not in types]
            if unknown:
                raise ValueError(f"predicate {p.name}: undeclared types {unknown}")
        for s in self.skills:
            self._check_declared_skill(s, decl, constants, set(parameters), channels)

    def _check_declared_skill(
        self,
        s: SkillIR,
        decl: Mapping[str, PredicateDecl],
        constants: Mapping[str, str],
        parameters: set[str],
        channels: Mapping[str, ObservationChannelDecl],
    ) -> None:
        n = s.name
        unknown_types = [t for t in s.parameter_types if t not in self.types]
        if unknown_types:
            raise ValueError(f"{n}: undeclared parameter types {unknown_types}")
        ptypes = dict(zip(s.parameters, s.parameter_types))

        def literal(where: str, pred: Predicate) -> PredicateDecl:
            d = decl.get(str(pred.name))
            if d is None:
                raise ValueError(f"{n} {where}: undeclared predicate {pred.name}")
            if d.arity != pred.arity:
                raise ValueError(
                    f"{n} {where}: {pred.name} used with arity {pred.arity}, declared {d.arity}"
                )
            for arg, want in zip(pred.args, d.param_types):
                if arg == WILDCARD:      # placement is checked by SkillIR; it takes `want`
                    continue
                # A skill parameter shadows a constant of the same name.
                got = ptypes.get(arg, constants.get(arg))
                if got is None:
                    raise ValueError(
                        f"{n} {where}: {pred.name} argument {arg!r} is neither a parameter nor "
                        f"a declared constant"
                    )
                if got != want:
                    raise ValueError(
                        f"{n} {where}: {pred.name} argument {arg!r} has type {got}, "
                        f"declared {want}"
                    )
            return d

        def atoms(where: str, when: Tuple[Atom, ...]) -> None:
            for atom in when:
                if isinstance(atom, LiftedLiteral):
                    literal(where, atom.predicate)
                    continue
                if atom.parameter not in ptypes:
                    raise ValueError(f"{n} {where}: {atom.parameter!r} is not a skill parameter")
                if atom.constant not in constants:
                    raise ValueError(f"{n} {where}: {atom.constant!r} is not a declared constant")
                if constants[atom.constant] != ptypes[atom.parameter]:
                    raise ValueError(
                        f"{n} {where}: {atom.parameter} = {atom.constant} compares different types"
                    )

        def probability(where: str, distribution: Distribution) -> None:
            if isinstance(distribution, Bernoulli) and isinstance(distribution.p, str):
                if distribution.p not in parameters:
                    raise ValueError(f"{n} {where}: undeclared parameter {distribution.p}")

        for kind, literals in (("precondition", s.preconditions),
                               ("negative precondition", s.negative_preconditions)):
            for pred in literals:
                if not literal(kind, pred).observable:
                    raise ValueError(f"{n}: hidden predicate {pred.name} in a {kind}")
        # ADR T12 decision 6: form only. A hidden or static predicate is allowed; whether the
        # declaration covers the written atoms is decided by `pomdp/graph.py`.
        for pred in s.depends_on or ():
            literal("depends_on", pred)
        for where, effects in s._effect_groups():
            for e in effects:
                if not literal(where, e.predicate).fluent:
                    raise ValueError(f"{n}: {where} changes static predicate {e.predicate.name}")
        for i, case in enumerate(s.outcome_cases):
            atoms(f"outcome case {i}", case.when)
            probability(f"outcome case {i}", case.distribution)
        order = [ch.name for ch in self.observation_channels]
        positions = []
        for co in s.observation_cases:
            channel = channels.get(co.channel)
            if channel is None:
                raise ValueError(f"{n}: undeclared observation channel {co.channel}")
            positions.append(order.index(co.channel))
            for i, ocase in enumerate(co.cases):
                where = f"channel {co.channel} case {i}"
                atoms(where, ocase.when)
                probability(where, ocase.distribution)
                unknown = set(ocase.distribution.labels) - set(channel.symbols)
                if unknown:
                    raise ValueError(f"{n} {where}: unknown channel symbols {sorted(unknown)}")
        if positions != sorted(positions):
            raise ValueError(
                f"{n}: observation_cases must follow the domain's channel declaration order"
            )

    @property
    def is_registry_domain(self) -> bool:
        """True unless the domain's skills are declared-domain skills."""
        return not any(s.is_declared for s in self.skills)

    def skill(self, name: Union[SkillName, str]) -> SkillIR:
        """The IR for a skill in the symbolic action set. Raises otherwise — use `resolve()` when
        the name may legitimately be a registry-only skill."""
        for s in self.skills:
            if s.name == name:
                return s
        raise KeyError(f"skill {name} is not in the symbolic action set")

    def resolve(self, name: Union[SkillName, str]) -> "SkillIR | OutsideSymbolicModel":
        """Look up a skill, returning a TYPED result for the registry-only case.

        `Explore` and `Wait` are registry-valid and backend-mapped but deliberately absent from
        the V1 symbolic model (Decision 5). A bare `KeyError` forces the caller to invent a
        meaning for that, and the natural inventions are both wrong: `SymbolicallyInapplicable`
        asserts a precondition verdict the model cannot support, and `InfrastructureFault`
        short-circuits the cycle over a skill that is working exactly as designed.

        A declared domain never consults the registry: it returns its skill or raises `KeyError`.
        """
        for s in self.skills:
            if s.name == name:
                return s
        if self.is_registry_domain and name in REGISTRY:
            return OutsideSymbolicModel(
                reason=(
                    f"{name} is registry-valid but is not in the V1 symbolic action set; the "
                    f"symbolic track holds no model for it and predicts no effects"
                ),
                skill=SkillName(name),
            )
        raise KeyError(f"unknown skill {name}")

    def has_skill(self, name: Union[SkillName, str]) -> bool:
        return any(s.name == name for s in self.skills)

    def action_set(self) -> Tuple[Union[SkillName, str], ...]:
        return tuple(s.name for s in self.skills)

    def canonical(self) -> Dict[str, Any]:
        predicates: List[Dict[str, Any]] = []
        for p in self.predicates:
            entry: Dict[str, Any] = {
                "name": str(p.name), "param_types": list(p.param_types), "fluent": p.fluent,
            }
            if not p.observable:
                entry["observable"] = False
            predicates.append(entry)
        out: Dict[str, Any] = {
            "name": self.name,
            "model_version": str(self.model_version),
            "types": list(self.types),
            "predicates": predicates,
            "skills": [s.canonical() for s in self.skills],
        }
        # ADR T1 decision 6: new keys only when non-default; a registry domain's canonical form,
        # and therefore its digest, is the V1 one. A declared domain carries its own provenance.
        if self.constants:
            out["constants"] = [c.canonical() for c in self.constants]
        if self.parameters:
            out["parameters"] = [p.canonical() for p in self.parameters]
        if self.observation_channels:
            out["observation_channels"] = [ch.canonical() for ch in self.observation_channels]
        if not self.is_registry_domain:
            out["provenance"] = _provenance_canonical(self.provenance)
        return out

    def digest(self) -> str:
        import hashlib
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def from_canonical(
        cls, data: Mapping[str, Any], *, provenance: Optional[Provenance] = None
    ) -> "DomainIR":
        """Rebuild a domain from its canonical JSON form (ADR T1 decision 6).

        A canonical form with a `"provenance"` key is a declared domain; passing `provenance`
        then raises. One without it is a registry domain: skill signatures are looked up in
        `REGISTRY` by name, and the caller must pass `provenance`. In a declared domain a skill
        may omit `cost` (1), `effects`, `dependencies`, `observations`, `predicted_world_effects`
        (empty), `provenance` (the domain's) and `depends_on` (not declared; a registry skill
        that carries it raises). Unknown keys raise. The result is equal to the source by
        digest: `PredicateDecl.description` and `Provenance.note` are not canonical.
        """
        _keys(data, "domain", ("name", "model_version", "types", "predicates", "skills"),
              ("constants", "parameters", "observation_channels", "provenance"))
        declared = "provenance" in data
        if declared and provenance is not None:
            raise ValueError("a declared domain carries its own provenance; do not pass one")
        if not declared and provenance is None:
            raise ValueError(
                "a registry domain's canonical form has no provenance; pass provenance=..."
            )
        own = _parse_provenance(data["provenance"], "domain.provenance") if declared else None
        domain_provenance = own if own is not None else provenance
        assert domain_provenance is not None
        channel_order = [_str(ch.get("name"), "channel name") if isinstance(ch, dict) else ""
                         for ch in _list(data.get("observation_channels", []), "channels")]
        skills = tuple(
            _parse_skill(s, declared=declared, default_provenance=domain_provenance,
                         channel_order=channel_order)
            for s in _list(data["skills"], "domain.skills")
        )
        return cls(
            name=_str(data["name"], "domain.name"),
            model_version=_parse_version(data["model_version"], "domain.model_version"),
            predicates=tuple(_parse_predicate_decl(p)
                             for p in _list(data["predicates"], "domain.predicates")),
            skills=skills,
            provenance=domain_provenance,
            types=tuple(_str(t, "type") for t in _list(data["types"], "domain.types")),
            constants=tuple(_parse_object(c, "constant")
                            for c in _list(data.get("constants", []), "domain.constants")),
            parameters=tuple(_parse_parameter(p)
                             for p in _list(data.get("parameters", []), "domain.parameters")),
            observation_channels=tuple(
                _parse_channel(ch)
                for ch in _list(data.get("observation_channels", []), "domain.channels")
            ),
        )


# ── Problem records (ADR T1 decision 4) ────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class HiddenPrior:
    """`literal` (a ground hidden literal) is true at reset with probability `p`, independently
    of every other hidden literal."""
    literal: Predicate
    p: Probability

    def __post_init__(self) -> None:
        if not isinstance(self.literal, Predicate):
            raise ValueError(f"hidden prior literal must be a Predicate, got {self.literal!r}")
        if WILDCARD in self.literal.args:
            raise ValueError("a hidden prior literal must be ground")
        _check_probability(self.p, f"hidden prior of {self.literal}")

    def canonical(self) -> Dict[str, Any]:
        return {"literal": self.literal.canonical(), "p": _probability_canonical(self.p)}


@dataclass(frozen=True, slots=True)
class RewardModel:
    """Rational rewards: `step` per cycle, an extra amount per skill name, `goal` on arrival."""
    step: Fraction
    skills: Tuple[Tuple[str, Fraction], ...] = field(default_factory=tuple)
    goal: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "step", _check_rational(self.step, "reward step"))
        object.__setattr__(self, "goal", _check_rational(self.goal, "reward goal"))
        pairs = tuple((name, _check_rational(value, f"reward of {name}"))
                      for name, value in self.skills)
        names = [name for name, _ in pairs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate skill rewards {names}")
        for name in names:
            _check_name(name, "skill")
        object.__setattr__(self, "skills", tuple(sorted(pairs)))

    def skill_reward(self, name: str) -> Fraction:
        return dict(self.skills).get(name, Fraction(0))

    def canonical(self) -> Dict[str, Any]:
        return {"step": str(self.step), "goal": str(self.goal),
                "skills": {name: str(value) for name, value in self.skills}}


@dataclass(frozen=True, slots=True, kw_only=True)
class ProblemIR:
    """One problem over a declared domain (ADR T1 decision 4).

    `init` holds the OBSERVABLE ground literals true at reset (static ones included);
    `hidden_prior` the independent Bernoulli priors of hidden ground literals (a hidden literal
    with no entry is false at reset); `goal` a conjunction of ground literals. Construction
    checks what the record alone determines; `validate(domain)` checks it against its domain.
    """
    name: str
    domain: str
    objects: Tuple[ObjectDecl, ...] = field(default_factory=tuple)
    init: Tuple[Predicate, ...] = field(default_factory=tuple)
    hidden_prior: Tuple[HiddenPrior, ...] = field(default_factory=tuple)
    goal: Tuple[Predicate, ...]
    rewards: RewardModel
    discount: Fraction

    def __post_init__(self) -> None:
        for name in ("goal", "objects", "init", "hidden_prior"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.name or not self.domain:
            raise ValueError("a problem needs a name and a domain name")
        object.__setattr__(self, "discount", _check_rational(self.discount, "discount"))
        _check_open_unit(self.discount, "discount")
        if not self.goal:
            raise ValueError(f"problem {self.name}: the goal is empty")
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError(f"problem {self.name}: duplicate objects")
        for lit in self.init + self.goal:
            if not isinstance(lit, Predicate) or WILDCARD in lit.args:
                raise ValueError(f"problem {self.name}: {lit!r} is not a ground literal")
        literals = [h.literal for h in self.hidden_prior]
        if len(set(literals)) != len(literals):
            raise ValueError(f"problem {self.name}: a hidden prior literal is listed twice")

    def validate(self, domain: DomainIR) -> None:
        """Raise `ValueError` unless this problem is well formed over `domain`."""
        if domain.name != self.domain:
            raise ValueError(f"problem {self.name} is for {self.domain}, not {domain.name}")
        objects = {c.name: c.type for c in domain.constants}
        for o in self.objects:
            if o.name in objects:
                raise ValueError(f"problem {self.name}: object {o.name} redeclares a constant")
            if o.type not in domain.types:
                raise ValueError(f"problem {self.name}: object {o.name} has undeclared type")
            objects[o.name] = o.type
        decl = {str(p.name): p for p in domain.predicates}

        def ground(where: str, lit: Predicate) -> PredicateDecl:
            d = decl.get(str(lit.name))
            if d is None:
                raise ValueError(f"problem {self.name} {where}: undeclared predicate {lit.name}")
            if d.arity != lit.arity:
                raise ValueError(f"problem {self.name} {where}: arity mismatch in {lit}")
            for arg, want in zip(lit.args, d.param_types):
                if arg not in objects:
                    raise ValueError(f"problem {self.name} {where}: unknown object {arg!r}")
                if objects[arg] != want:
                    raise ValueError(
                        f"problem {self.name} {where}: {arg} has type {objects[arg]}, needs {want}"
                    )
            return d

        for lit in self.init:
            if not ground("init", lit).observable:
                raise ValueError(f"problem {self.name}: hidden literal {lit} in init")
        parameters = {p.name for p in domain.parameters}
        for h in self.hidden_prior:
            if ground("hidden_prior", h.literal).observable:
                raise ValueError(
                    f"problem {self.name}: hidden_prior names observable literal {h.literal}"
                )
            if isinstance(h.p, str) and h.p not in parameters:
                raise ValueError(f"problem {self.name}: undeclared parameter {h.p}")
        for lit in self.goal:
            ground("goal", lit)
        skills = {str(s.name) for s in domain.skills}
        for name, _ in self.rewards.skills:
            if name not in skills:
                raise ValueError(f"problem {self.name}: reward for unknown skill {name}")

    def canonical(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain,
            "objects": [o.canonical() for o in self.objects],
            "init": [lit.canonical() for lit in self.init],
            "hidden_prior": [h.canonical() for h in self.hidden_prior],
            "goal": [lit.canonical() for lit in self.goal],
            "rewards": self.rewards.canonical(),
            "discount": str(self.discount),
        }

    @classmethod
    def from_canonical(cls, data: Mapping[str, Any]) -> "ProblemIR":
        """Rebuild a problem from its canonical JSON form. Unknown keys raise."""
        _keys(data, "problem", ("name", "domain", "goal", "rewards", "discount"),
              ("objects", "init", "hidden_prior"))
        rewards = data["rewards"]
        _keys(rewards, "problem.rewards", ("step", "goal"), ("skills",))
        skills = rewards.get("skills", {})
        if not isinstance(skills, dict):
            raise ValueError("problem.rewards.skills must be an object")
        hidden = []
        for h in _list(data.get("hidden_prior", []), "problem.hidden_prior"):
            _keys(h, "hidden prior", ("literal", "p"))
            hidden.append(HiddenPrior(_parse_predicate(h["literal"], "hidden prior"),
                                      _parse_probability(h["p"], "hidden prior")))
        return cls(
            name=_str(data["name"], "problem.name"),
            domain=_str(data["domain"], "problem.domain"),
            goal=tuple(_parse_predicate(g, "goal") for g in _list(data["goal"], "problem.goal")),
            rewards=RewardModel(
                step=_parse_rational(rewards["step"], "rewards.step"),
                goal=_parse_rational(rewards["goal"], "rewards.goal"),
                skills=tuple((_str(k, "reward skill"), _parse_rational(v, f"rewards.{k}"))
                             for k, v in skills.items()),
            ),
            discount=_parse_rational(data["discount"], "problem.discount"),
            objects=tuple(_parse_object(o, "object")
                          for o in _list(data.get("objects", []), "problem.objects")),
            init=tuple(_parse_predicate(i, "init")
                       for i in _list(data.get("init", []), "problem.init")),
            hidden_prior=tuple(hidden),
        )


# ── Canonical-form readers (strict: wrong shapes and unknown keys raise ValueError) ──

def _keys(data: Any, where: str, required: Sequence[str], optional: Sequence[str] = ()) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected an object, got {type(data).__name__}")
    missing = [k for k in required if k not in data]
    unknown = sorted(set(data) - set(required) - set(optional))
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _list(value: Any, where: str) -> List[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list, got {type(value).__name__}")
    return value


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where}: expected a string, got {value!r}")
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{where}: expected true or false, got {value!r}")
    return value


def _parse_rational(value: Any, where: str) -> Fraction:
    if not isinstance(value, str):
        raise ValueError(f"{where}: a rational is written as a string, got {value!r}")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"{where}: bad rational {value!r}") from e


def _parse_version(value: Any, where: str) -> ModelVersion:
    label, sep, revision = _str(value, where).rpartition(".r")
    if not sep or not label or not revision.isdigit():
        raise ValueError(f"{where}: expected '<label>.r<revision>', got {value!r}")
    return ModelVersion(revision=int(revision), label=label)


def _parse_provenance(data: Any, where: str) -> Provenance:
    _keys(data, where, ("source", "model_version"))
    return Provenance(source=_str(data["source"], f"{where}.source"),
                      model_version=_parse_version(data["model_version"], where))


def _parse_predicate(data: Any, where: str) -> Predicate:
    _keys(data, where, ("name",), ("args",))
    return Predicate(PredicateName(_str(data["name"], f"{where} predicate name")),
                     tuple(_str(a, f"{where} argument") for a in _list(data.get("args", []),
                                                                       f"{where} args")))


def _parse_effect(data: Any, where: str) -> Effect:
    _keys(data, where, ("predicate", "positive"))
    return Effect(_parse_predicate(data["predicate"], where),
                  _bool(data["positive"], f"{where}.positive"))


def _parse_predicate_decl(data: Any) -> PredicateDecl:
    _keys(data, "predicate declaration", ("name", "param_types"), ("fluent", "observable"))
    return PredicateDecl(
        PredicateName(_str(data["name"], "predicate name")),
        tuple(_str(t, "predicate type") for t in _list(data["param_types"], "param_types")),
        fluent=_bool(data.get("fluent", True), "fluent"),
        observable=_bool(data.get("observable", True), "observable"),
    )


def _parse_object(data: Any, where: str) -> ObjectDecl:
    _keys(data, where, ("name", "type"))
    return ObjectDecl(_str(data["name"], f"{where} name"), _str(data["type"], f"{where} type"))


def _parse_parameter(data: Any) -> ParameterDecl:
    _keys(data, "parameter", ("name", "prior"), ("value", "note"))
    _keys(data["prior"], "parameter prior", ("beta",))
    beta = _list(data["prior"]["beta"], "beta prior")
    if len(beta) != 2:
        raise ValueError(f"beta prior needs two numbers, got {beta!r}")
    value = data.get("value")
    return ParameterDecl(
        name=_str(data["name"], "parameter name"),
        prior=BetaPrior(_parse_rational(beta[0], "beta a"), _parse_rational(beta[1], "beta b")),
        value=None if value is None else _parse_rational(value, "parameter value"),
        note=_str(data.get("note", ""), "parameter note"),
    )


def _parse_channel(data: Any) -> ObservationChannelDecl:
    _keys(data, "observation channel", ("name", "symbols"))
    return ObservationChannelDecl(
        _str(data["name"], "channel name"),
        tuple(_str(s, "channel symbol") for s in _list(data["symbols"], "channel symbols")),
    )


def _parse_probability(data: Any, where: str) -> Probability:
    if isinstance(data, dict) and set(data) == {"parameter"}:
        return _str(data["parameter"], f"{where} parameter")
    if isinstance(data, dict) and set(data) == {"value"}:
        return _parse_rational(data["value"], f"{where} value")
    raise ValueError(f"{where}: p must be {{'parameter': name}} or {{'value': rational}}")


def _parse_distribution(data: Any, where: str) -> Distribution:
    if isinstance(data, dict) and set(data) == {"deterministic"}:
        return Deterministic(_str(data["deterministic"], f"{where} label"))
    if isinstance(data, dict) and set(data) == {"bernoulli"}:
        b = data["bernoulli"]
        _keys(b, f"{where} bernoulli", ("p", "then", "else"))
        return Bernoulli(_parse_probability(b["p"], where), _str(b["then"], f"{where} then"),
                         _str(b["else"], f"{where} else"))
    raise ValueError(f"{where}: unknown distribution form {data!r}")


def _parse_atom(data: Any, where: str) -> Atom:
    if isinstance(data, dict) and set(data) == {"equals"}:
        pair = _list(data["equals"], f"{where} equals")
        if len(pair) != 2:
            raise ValueError(f"{where}: equals takes [parameter, constant], got {pair!r}")
        return ParameterEquals(_str(pair[0], where), _str(pair[1], where))
    _keys(data, where, ("literal", "positive"))
    return LiftedLiteral(_parse_predicate(data["literal"], where),
                         _bool(data["positive"], f"{where}.positive"))


def _parse_case(data: Any, where: str) -> Tuple[Tuple[Atom, ...], Distribution]:
    _keys(data, where, ("when", "distribution"))
    return (tuple(_parse_atom(a, where) for a in _list(data["when"], f"{where}.when")),
            _parse_distribution(data["distribution"], where))


_V1_SKILL_KEYS = ("name", "parameters", "parameter_types", "preconditions", "effects", "cost",
                  "outcome_label", "dependencies", "observations", "predicted_world_effects",
                  "provenance")
_T1_SKILL_KEYS = ("negative_preconditions", "outcomes", "outcome_cases", "observation_cases")
#: ADR T12 decision 6: optional on a declared skill; a registry skill that carries it is refused.
_T12_SKILL_KEYS = ("depends_on",)


def _parse_skill(
    data: Any, *, declared: bool, default_provenance: Provenance, channel_order: Sequence[str]
) -> SkillIR:
    if declared:
        required: Tuple[str, ...] = ("name", "parameters", "parameter_types", "preconditions",
                                     "outcome_label")
    else:
        required = _V1_SKILL_KEYS
    optional = tuple(k for k in _V1_SKILL_KEYS + _T1_SKILL_KEYS if k not in required)
    if declared:
        optional += _T12_SKILL_KEYS
    _keys(data, "skill", required, optional)
    name = _str(data["name"], "skill name")
    # By presence of the key: absent is "not declared", `[]` is "declared, none".
    depends_on = (tuple(_parse_predicate(p, f"{name} depends_on")
                        for p in _list(data["depends_on"], f"{name}.depends_on"))
                  if "depends_on" in data else None)
    signature: Union[SkillSignature, ActionSignature]
    if declared:
        cost = data.get("cost", 1)
        if isinstance(cost, bool) or not isinstance(cost, int):
            raise ValueError(f"{name}: cost must be an integer, got {cost!r}")
        signature = ActionSignature(name, cost)
    else:
        try:
            signature = REGISTRY.get(SkillName(name))
        except ValueError:
            raise ValueError(f"{name}: not a registry skill") from None
        if data["cost"] != signature.cost:
            raise ValueError(f"{name}: canonical cost {data['cost']!r} differs from the registry")
    own = data.get("provenance")
    obs = data.get("observation_cases", {})
    if not isinstance(obs, dict):
        raise ValueError(f"{name}: observation_cases must be an object keyed by channel")

    def rank(channel: str) -> int:
        return channel_order.index(channel) if channel in channel_order else len(channel_order)

    observation_cases = tuple(
        ChannelObservations(channel, tuple(
            ObservationCase(*_parse_case(c, f"{name} channel {channel}"))
            for c in _list(cases, f"{name} channel {channel}")
        ))
        for channel, cases in sorted(obs.items(), key=lambda item: rank(item[0]))
    )
    return SkillIR(
        signature=signature,
        parameters=tuple(_str(p, f"{name} parameter")
                         for p in _list(data["parameters"], f"{name}.parameters")),
        parameter_types=tuple(_str(t, f"{name} parameter type")
                              for t in _list(data["parameter_types"], f"{name}.parameter_types")),
        preconditions=tuple(_parse_predicate(p, f"{name} precondition")
                            for p in _list(data["preconditions"], f"{name}.preconditions")),
        effects=tuple(_parse_effect(e, f"{name} effect")
                      for e in _list(data.get("effects", []), f"{name}.effects")),
        provenance=(_parse_provenance(own, f"{name}.provenance") if own is not None
                    else default_provenance),
        dependencies=tuple(_str(d, f"{name} dependency")
                           for d in _list(data.get("dependencies", []), f"{name}.dependencies")),
        observations=tuple(_str(o, f"{name} observation")
                           for o in _list(data.get("observations", []), f"{name}.observations")),
        outcome_label=_str(data["outcome_label"], f"{name}.outcome_label"),
        predicted_world_effects=tuple(
            _str(w, f"{name} predicted world effect")
            for w in _list(data.get("predicted_world_effects", []), f"{name}.predicted")
        ),
        negative_preconditions=tuple(
            _parse_predicate(p, f"{name} negative precondition")
            for p in _list(data.get("negative_preconditions", []), f"{name}.negative")
        ),
        outcomes=tuple(_parse_outcome(o, name)
                       for o in _list(data.get("outcomes", []), f"{name}.outcomes")),
        outcome_cases=tuple(OutcomeCase(*_parse_case(c, f"{name} outcome case"))
                            for c in _list(data.get("outcome_cases", []), f"{name}.cases")),
        observation_cases=observation_cases,
        depends_on=depends_on,
    )


def _parse_outcome(data: Any, skill: str) -> Outcome:
    _keys(data, f"{skill} outcome", ("label", "effects"))
    return Outcome(_str(data["label"], f"{skill} outcome label"),
                   tuple(_parse_effect(e, f"{skill} outcome effect")
                         for e in _list(data["effects"], f"{skill} outcome effects")))
