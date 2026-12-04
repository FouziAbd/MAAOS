"""The CoopGrid-Jam-PO true model (ADR T1 decision 7) built with the typed T3 constructors.

`tests/test_t3_skill_ir.py` checks that this is the same model, by digest, as the committed JSON
document the G0 study used (`docs/thesis/spikes/g0_structure/coopgrid_jam_po_true.json`), so the
typed constructors and the canonical reader cannot drift apart. The pomdp compiler phase (T4) is
meant to reuse it.
"""
from __future__ import annotations

from fractions import Fraction

from shared.skill_ir import (
    WILDCARD,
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
from shared.versioning import ModelVersion, Provenance

MODEL_VERSION = ModelVersion(revision=1, label="coopgrid-jam-po")
PROVENANCE = Provenance(
    source="docs/decisions/T1_PROBABILISTIC_SKILL_IR.md (true model)",
    model_version=MODEL_VERSION,
)


def _p(name: str, *args: str) -> Predicate:
    return Predicate(name, args)


def _when(name: str, *args: str) -> LiftedLiteral:
    return LiftedLiteral(_p(name, *args))


def _status(*cases: ObservationCase) -> ChannelObservations:
    return ChannelObservations("status", cases)


_ALWAYS_OK = ObservationCase((), Deterministic("ok"))


def _skill(name: str, parameters: tuple, types: tuple, **fields) -> SkillIR:
    return SkillIR(
        signature=ActionSignature(name),
        parameters=parameters,
        parameter_types=types,
        effects=(),
        provenance=PROVENANCE,
        **fields,
    )


GOTO = _skill(
    "Goto", ("agent", "place"), ("agent", "place"),
    preconditions=(_p("handle", "place"),),
    negative_preconditions=(_p("at", WILDCARD, "place"),),
    outcome_label="arrived",
    outcomes=(
        Outcome("arrived", (Effect(_p("at", "agent", WILDCARD), positive=False),
                            Effect(_p("at", "agent", "place")))),
        Outcome("refused"),
    ),
    outcome_cases=(
        OutcomeCase((ParameterEquals("agent", "A"), ParameterEquals("place", "handle_right"),
                     _when("at", "B", "handle_left")), Deterministic("refused")),
        OutcomeCase((ParameterEquals("agent", "B"), ParameterEquals("place", "handle_left"),
                     _when("at", "A", "handle_right")), Deterministic("refused")),
        OutcomeCase((), Deterministic("arrived")),
    ),
    observation_cases=(_status(ObservationCase((_when("at", "agent", "place"),),
                                               Deterministic("ok")),
                               ObservationCase((), Deterministic("fail"))),),
)

ENTER = _skill(
    "Enter", ("agent", "door"), ("agent", "door"),
    preconditions=(_p("open", "door"),),
    negative_preconditions=(_p("at", "agent", "goal"),),
    outcome_label="arrived",
    outcomes=(Outcome("arrived", (Effect(_p("at", "agent", WILDCARD), positive=False),
                                  Effect(_p("at", "agent", "goal")))),),
    observation_cases=(_status(_ALWAYS_OK),),
)

COOPERATE_OPEN = _skill(
    "CooperateOpen", ("agent", "door", "partner"), ("agent", "door", "agent"),
    preconditions=(_p("at", "agent", "handle_left"), _p("at", "partner", "handle_right")),
    negative_preconditions=(_p("open", "door"),),
    outcome_label="opened",
    outcomes=(Outcome("opened", (Effect(_p("open", "door")),)), Outcome("stuck")),
    outcome_cases=(
        OutcomeCase((_when("jammed", "door"),), Deterministic("stuck")),
        OutcomeCase((), Bernoulli("pull_success", "opened", "stuck")),
    ),
    observation_cases=(_status(ObservationCase((_when("open", "door"),), Deterministic("ok")),
                               ObservationCase((), Deterministic("fail"))),),
)

CLEAR_JAM = _skill(
    "ClearJam", ("agent", "place", "door"), ("agent", "place", "door"),
    preconditions=(_p("at", "agent", "place"), _p("handle", "place")),
    negative_preconditions=(_p("open", "door"),),
    outcome_label="freed",
    outcomes=(Outcome("freed", (Effect(_p("jammed", "door"), positive=False),)),
              Outcome("unchanged")),
    outcome_cases=(
        OutcomeCase((_when("jammed", "door"),), Bernoulli("shake_success", "freed", "unchanged")),
        OutcomeCase((), Deterministic("unchanged")),
    ),
    observation_cases=(
        _status(_ALWAYS_OK),
        ChannelObservations("rattle", (
            ObservationCase((_when("jammed", "door"),),
                            Bernoulli("rattle_accuracy", "rattle_jam", "rattle_free")),
            ObservationCase((), Bernoulli("rattle_accuracy", "rattle_free", "rattle_jam")),
        )),
    ),
)


def _parameter(name: str, value: Fraction) -> ParameterDecl:
    return ParameterDecl(name, BetaPrior(Fraction(1), Fraction(1)), value)


DOMAIN = DomainIR(
    name="cooperative-grid-jam-po",
    model_version=MODEL_VERSION,
    types=("agent", "place", "door"),
    constants=(ObjectDecl("A", "agent"), ObjectDecl("B", "agent"),
               ObjectDecl("handle_left", "place"), ObjectDecl("handle_right", "place"),
               ObjectDecl("goal", "place"), ObjectDecl("door", "door")),
    parameters=(_parameter("jam_prior", Fraction(1, 2)),
                _parameter("pull_success", Fraction(9, 10)),
                _parameter("shake_success", Fraction(7, 10)),
                _parameter("rattle_accuracy", Fraction(17, 20))),
    observation_channels=(ObservationChannelDecl("status", ("none", "ok", "fail")),
                          ObservationChannelDecl("rattle", ("none", "rattle_jam", "rattle_free"))),
    predicates=(PredicateDecl("at", ("agent", "place")),
                PredicateDecl("handle", ("place",), fluent=False),
                PredicateDecl("open", ("door",)),
                PredicateDecl("jammed", ("door",), observable=False)),
    skills=(GOTO, ENTER, COOPERATE_OPEN, CLEAR_JAM),
    provenance=PROVENANCE,
)

PROBLEM = ProblemIR(
    name="both-reach-goal",
    domain="cooperative-grid-jam-po",
    init=(_p("handle", "handle_left"), _p("handle", "handle_right")),
    hidden_prior=(HiddenPrior(_p("jammed", "door"), "jam_prior"),),
    goal=(_p("at", "A", "goal"), _p("at", "B", "goal")),
    rewards=RewardModel(step=Fraction(-1, 50), skills=(("ClearJam", Fraction(-1, 20)),),
                        goal=Fraction(2)),
    discount=Fraction(19, 20),
)
