"""The CoopGrid-Wedge-PO true model (thesis phase T7) built with the typed constructors.

A harder door than CoopGrid-Jam-PO r2 (`tests/t5_artifacts.true_model_r2`): same grid, agents,
places, goal and walking (`Goto` and `Enter` are r2's, re-stamped), with

- two hidden facts: `jammed(door)` (drawn with `jam_prior`) and `wedged(door)` (wedged implies
  jammed);
- `CooperateOpen` on a jammed door WEDGES it (status `fail`); on a free door it opens with
  `pull_success`;
- `ClearJam` frees a wedged door with `wedged_shake_success`, a jammed one with `shake_success`,
  and gives no reading;
- `Inspect(agent, door)`, only from the hall with the door closed: no effect, a reading on the
  channel `indicator` that is right with `inspect_accuracy`.

`build(...)` makes the variants of the T7 design grid (`tests/t7_design.py`); the module-level
`DOMAIN`/`PROBLEM` are the chosen configuration, and `UNTRAINED` is the same IR with every
parameter value removed (consumers use the prior means).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, Optional, Tuple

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
    Predicate,
    PredicateDecl,
    ProblemIR,
    RewardModel,
    SkillIR,
)
from shared.versioning import ModelVersion, Provenance
from tests.t5_artifacts import _replace, true_model_r2

MODEL_VERSION = ModelVersion(revision=1, label="coopgrid-wedge-po")
UNTRAINED_VERSION = ModelVersion(revision=1, label="coopgrid-wedge-po-untrained")
DOMAIN_NAME = "cooperative-grid-wedge-po"

#: The chosen configuration (the T7 design rule; `tests/t7_design.py`).
PARAMETERS: Dict[str, Fraction] = {
    "jam_prior": Fraction(1, 2),
    "pull_success": Fraction(9, 10),
    "shake_success": Fraction(7, 10),
    "wedged_shake_success": Fraction(1, 10),
    "inspect_accuracy": Fraction(17, 20),
}
DISCOUNT = Fraction(49, 50)
SHAKE_COST = Fraction(-3, 20)


def _p(name: str, *args: str) -> Predicate:
    return Predicate(name, args)


def _when(name: str, *args: str) -> LiftedLiteral:
    return LiftedLiteral(_p(name, *args))


def _status(*cases: ObservationCase) -> ChannelObservations:
    return ChannelObservations("status", cases)


_ALWAYS_OK = ObservationCase((), Deterministic("ok"))


def _skill(name: str, parameters: tuple, types: tuple, provenance: Provenance,
           **fields) -> SkillIR:
    fields.setdefault("preconditions", ())
    return SkillIR(signature=ActionSignature(name), parameters=parameters,
                   parameter_types=types, effects=(), provenance=provenance, **fields)


def _skills(provenance: Provenance) -> Tuple[SkillIR, ...]:
    r2 = {str(s.name): s for s in true_model_r2().skills}
    goto = _replace(r2["Goto"], provenance=provenance)
    enter = _replace(r2["Enter"], provenance=provenance)
    cooperate_open = _skill(
        "CooperateOpen", ("agent", "door", "partner"), ("agent", "door", "agent"), provenance,
        preconditions=(_p("at", "agent", "handle_left"), _p("at", "partner", "handle_right")),
        negative_preconditions=(_p("open", "door"),),
        outcome_label="opened",
        outcomes=(Outcome("opened", (Effect(_p("open", "door")),)),
                  Outcome("stuck"),
                  Outcome("wedge", (Effect(_p("wedged", "door")),))),
        outcome_cases=(
            OutcomeCase((_when("jammed", "door"),), Deterministic("wedge")),
            OutcomeCase((), Bernoulli("pull_success", "opened", "stuck")),
        ),
        observation_cases=(_status(ObservationCase((_when("open", "door"),),
                                                   Deterministic("ok")),
                                   ObservationCase((), Deterministic("fail"))),),
    )
    clear_jam = _skill(
        "ClearJam", ("agent", "place", "door"), ("agent", "place", "door"), provenance,
        preconditions=(_p("at", "agent", "place"), _p("handle", "place")),
        negative_preconditions=(_p("open", "door"),),
        outcome_label="freed",
        outcomes=(Outcome("freed", (Effect(_p("jammed", "door"), positive=False),
                                    Effect(_p("wedged", "door"), positive=False))),
                  Outcome("unchanged")),
        outcome_cases=(
            OutcomeCase((_when("wedged", "door"),),
                        Bernoulli("wedged_shake_success", "freed", "unchanged")),
            OutcomeCase((_when("jammed", "door"),),
                        Bernoulli("shake_success", "freed", "unchanged")),
            OutcomeCase((), Deterministic("unchanged")),
        ),
        observation_cases=(_status(_ALWAYS_OK),),
    )
    inspect = _skill(
        "Inspect", ("agent", "door"), ("agent", "door"), provenance,
        negative_preconditions=(_p("at", "agent", WILDCARD), _p("open", "door")),
        outcome_label="seen",
        outcomes=(Outcome("seen"),),
        observation_cases=(
            _status(_ALWAYS_OK),
            ChannelObservations("indicator", (
                ObservationCase((_when("jammed", "door"),),
                                Bernoulli("inspect_accuracy", "shows_jam", "shows_free")),
                ObservationCase((), Bernoulli("inspect_accuracy", "shows_free", "shows_jam")),
            )),
        ),
    )
    return (goto, enter, cooperate_open, clear_jam, inspect)


def build(*, wedged_shake_success: Fraction = PARAMETERS["wedged_shake_success"],
          inspect_accuracy: Fraction = PARAMETERS["inspect_accuracy"],
          discount: Fraction = DISCOUNT, shake_cost: Fraction = SHAKE_COST,
          untrained: bool = False,
          model_version: Optional[ModelVersion] = None) -> Tuple[DomainIR, ProblemIR]:
    """The domain and problem of one configuration. `untrained` drops every parameter value
    (prior means) and stamps the untrained model version."""
    version = model_version or (UNTRAINED_VERSION if untrained else MODEL_VERSION)
    provenance = Provenance(source="docs/decisions/T7_COOPGRID_WEDGE_PO.md (true model)"
                            if not untrained else
                            "docs/decisions/T7_COOPGRID_WEDGE_PO.md (untrained: prior means)",
                            model_version=version)
    values = dict(PARAMETERS, wedged_shake_success=wedged_shake_success,
                  inspect_accuracy=inspect_accuracy)
    parameters = tuple(
        ParameterDecl(name, BetaPrior(Fraction(1), Fraction(1)), None if untrained else value)
        for name, value in values.items())
    domain = DomainIR(
        name=DOMAIN_NAME,
        model_version=version,
        types=("agent", "place", "door"),
        constants=(ObjectDecl("A", "agent"), ObjectDecl("B", "agent"),
                   ObjectDecl("handle_left", "place"), ObjectDecl("handle_right", "place"),
                   ObjectDecl("goal", "place"), ObjectDecl("door", "door")),
        parameters=parameters,
        observation_channels=(ObservationChannelDecl("status", ("none", "ok", "fail")),
                              ObservationChannelDecl("indicator",
                                                     ("none", "shows_jam", "shows_free"))),
        predicates=(PredicateDecl("at", ("agent", "place")),
                    PredicateDecl("handle", ("place",), fluent=False),
                    PredicateDecl("open", ("door",)),
                    PredicateDecl("jammed", ("door",), observable=False),
                    PredicateDecl("wedged", ("door",), observable=False)),
        skills=_skills(provenance),
        provenance=provenance,
    )
    problem = ProblemIR(
        name="both-reach-goal",
        domain=DOMAIN_NAME,
        init=(_p("handle", "handle_left"), _p("handle", "handle_right")),
        hidden_prior=(HiddenPrior(_p("jammed", "door"), "jam_prior"),),
        goal=(_p("at", "A", "goal"), _p("at", "B", "goal")),
        rewards=RewardModel(step=Fraction(-1, 50), skills=(("ClearJam", shake_cost),),
                            goal=Fraction(2)),
        discount=discount,
    )
    return domain, problem


DOMAIN, PROBLEM = build()
UNTRAINED, _ = build(untrained=True)
