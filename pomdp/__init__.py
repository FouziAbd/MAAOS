"""Thesis POMDP layer over the declared-domain skill IR (ADR T1; phase T4).

Stdlib and `shared` only (the import guard discovers this package and bans numpy and every
backend). Nothing here is used by the V1 runtime or by any V1 domain.

- `pomdp.ground`     the object universe, ground actions and initial-state support;
- `pomdp.reference`  the slow, exact reference evaluator of the IR semantics;
- `pomdp.compile`    the exact table compiler (`Tables`, the JSON form Julia reads);
- `pomdp.belief`     the exact Bayes belief update;
- `pomdp.policy`     replay of an alpha-vector policy solved offline in Julia;
- `pomdp.dbn`        the derived DBN view and its checks.
"""
from pomdp.belief import ObservationOutsideModel, initial_belief, update
from pomdp.compile import Tables, compile_tables, fully_observable, problem_digest
from pomdp.dbn import SkillDBN, check_dbn, dbn_view
from pomdp.ground import GroundAction, Grounding
from pomdp.policy import AlphaVectorPolicy, PolicyMismatch
from pomdp.reference import ReferenceModel

__all__ = [
    "ObservationOutsideModel", "initial_belief", "update",
    "Tables", "compile_tables", "fully_observable", "problem_digest",
    "SkillDBN", "check_dbn", "dbn_view",
    "GroundAction", "Grounding",
    "AlphaVectorPolicy", "PolicyMismatch",
    "ReferenceModel",
]
