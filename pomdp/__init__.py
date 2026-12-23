"""Thesis POMDP layer over the declared-domain skill IR (ADR T1; phase T4).

Stdlib and `shared` only (the import guard discovers this package and bans numpy and every
backend). Nothing here is used by the V1 runtime or by any V1 domain.

- `pomdp.ground`     the object universe, ground actions and initial-state support;
- `pomdp.reference`  the slow, exact reference evaluator of the IR semantics;
- `pomdp.compile`    the exact table compiler (`Tables`, the JSON form Julia reads);
- `pomdp.belief`     the exact Bayes belief update;
- `pomdp.policy`     replay of an alpha-vector policy solved offline in Julia;
- `pomdp.qmdp`       the QMDP baseline: value iteration on the tables, applied to a belief (T6);
- `pomdp.dbn`        the derived DBN view and its checks;
- `pomdp.binding`    a domain's calls and public observations bound to table indices (T6);
- `pomdp.track`      the belief-holding symbolic track, `BeliefTrack` (T6);
- `pomdp.services`   the POMDP domain services, `PomdpServices` (T6);
- `pomdp.fit`        the parameter fitter: counts from privileged execution records (T8);
- `pomdp.tabular`    the tabular baseline: a sparse count model in the tables format (T8);
- `pomdp.simulate`   the policy audit: a belief planner simulated on its own tables (T8);
- `pomdp.generation` model generation: the interface, the prompt instructions, the writer seam
                     and the recorded writer, the checks, acceptance, `generate` (T9);
- `pomdp.repair`     model repair: the typed patch, the evidence, the repair requests, the
                     held-out commit rule, the loop `pomdp.repair.repair` (T10; the loop is
                     not re-exported here, its name is the module's);
- `pomdp.structure`  the structure view: the edge set of a model from its meaning, its scores
                     against the true model, the selection among an injection's repairs, and
                     the written view (the DBN view's parent sets as edges) beside it (T11).
- `pomdp.graph`      the canonical graph: nodes, edges and local models, a function of the IR
                     pair alone, its written projections, its evaluation by nodes, the
                     activity of a case, the cases equal in meaning on an instance, the
                     coverage of `depends_on` and the parents it lists for a target of the edge
                     view (T12;
                     its record types `Edge`, `Node`, `Case`, `Dependency`, `Coverage`, ... and
                     the functions `dependencies` and `coverage` are imported from the module,
                     `pomdp.Edge` would be read as `pomdp.structure.Edge`).
- `pomdp.patch`      the patch frame: the written document and its `structure` digest, the
                     lineage of case ids with its log, `apply` with validation and typed
                     refusals, the nine operations on a decision list, the operations on a
                     skill and on the model, `replace_skill`, the `nominal` digest, the cases
                     equal in meaning on an instance and the `ModelPatch` record of an entry (T12;
                     `apply`, `commit` and `entry_id` are imported from the module).
- `pomdp.bundle`     the model bundle: the `declarations`, `support` and `planning` digests, the
                     bundle record, its check and its manifest, the four properties of a policy,
                     and the derived twin's applicability and nominal successor (T12; `digests`,
                     `manifest`, `compatibility`, `executability`, `validity` and `quality` are
                     imported from the module).
- `pomdp.score`      the exact marginal likelihood of a model and the order between models (T13);
- `pomdp.candidates` the well-typed atoms and the patches a structure learner may propose (T13);
- `pomdp.learn`      the structure learner: the search and its evidence report (T13);
- `pomdp.hybrid`     the proposals of a language model, and the search over both proposers (T14);
- `pomdp.hybrid_r1`  the search after the correction of ADR T14, Amendment 6: for later phases.

The T6 modules implement `shared.contracts` (the runtime seams of the thesis exception (c)); a
domain's composition module wires them, and the runtime itself never imports this package.
"""
from pomdp.belief import ObservationOutsideModel, initial_belief, observation_likelihood, update
from pomdp.binding import ObservationEncoder, TableBinding
from pomdp.bundle import (
    Bundle,
    BundleRefused,
    BundleReport,
    Digests,
    ManifestRefused,
    PolicyMember,
    PolicyProperties,
    TwinError,
    check_bundle,
    check_manifest,
    declarations_digest,
    derived_applicable,
    derived_successor,
    observable_state,
    planning_digest,
    policy_properties,
    support_digest,
)
from pomdp.compile import Tables, compile_tables, fully_observable, problem_digest
from pomdp.dbn import SkillDBN, check_dbn, dbn_view
from pomdp.fit import (
    Episode,
    FitResult,
    ParameterFit,
    Transition,
    Uncounted,
    fit_parameters,
    fitted_domain,
    posterior_mean,
)
from pomdp.generation import (
    INSTRUCTIONS,
    ExtractError,
    Generation,
    ModelWriter,
    RecordedWriter,
    ReviseRequest,
    Round,
    Stamp,
    UnrecordedRequestError,
    WriteRequest,
    accept,
    check_answer,
    check_document,
    extract,
    feedback_text,
    generate,
    generation_problems,
    interface_of,
    interface_problems,
    messages_of,
    model_slug,
    rule_problems,
    stamp_for,
    write_request,
)
from pomdp.graph import (
    CARRIED,
    MAPPED,
    NODE_KINDS,
    Evaluation,
    Graph,
    GraphError,
    build_graph,
    case_activity,
    case_status,
    check_coverage,
    check_graph,
    equivalent_cases,
    evaluate,
    initial,
    listed_parents,
    node_value,
    same_structure,
    selected_case,
    written_edge_triples,
    written_view,
)
from pomdp.ground import GroundAction, Grounding
from pomdp.repair import (
    REPAIR_INSTRUCTIONS,
    Evidence,
    HeldOut,
    PatchCheck,
    Repair,
    RepairRequest,
    RepairReviseRequest,
    RepairRound,
    RepairWriter,
    apply_patch,
    check_patch_answer,
    commit,
    evidence_for,
    held_out,
    render_evidence,
    repair_messages_of,
    repair_prompt_hash,
    repaired,
    split_scores,
)
from pomdp.patch import (
    AddCase,
    AddEffect,
    AddOutcome,
    AddParameter,
    AddPrecondition,
    Applied,
    DeclareDependency,
    Lineage,
    MergeCases,
    MoveCase,
    NarrowCase,
    PatchRefused,
    PatchStamp,
    RemoveCase,
    RemoveEffect,
    RemoveOutcome,
    RemoveParameter,
    RemovePrecondition,
    ReplaceSkill,
    RestoreCase,
    SetDistribution,
    SetHiddenPrior,
    SetNominalOutcome,
    SplitCase,
    UndeclareDependency,
    WidenCase,
    decompose,
    equivalent_on_instance,
    lineage_from_json,
    lineage_to_json,
    model_patch_record,
    nominal_digest,
    operations_from_t10,
    open_lineage,
    record_refit,
    structure_digest,
    written_document,
)
from pomdp.policy import AlphaVectorPolicy, PolicyMismatch
from pomdp.qmdp import QmdpPolicy, q_values
from pomdp.reference import ReferenceModel
from pomdp.services import BeliefPlanner, PomdpServices
from pomdp.simulate import AuditResult, SimulationResult, audit_policy, simulate_policy
from pomdp.structure import (
    Scores,
    TrajectoryScores,
    edge_set,
    scores,
    select,
    trajectory_scores,
    written_edges,
)
from pomdp.tabular import RewardRule, episodes_digest, reward_rule, tabular_tables
from pomdp.track import BeliefState, BeliefStep, BeliefTrack

__all__ = [
    "ObservationOutsideModel", "initial_belief", "observation_likelihood", "update",
    "ObservationEncoder", "TableBinding",
    "Tables", "compile_tables", "fully_observable", "problem_digest",
    "SkillDBN", "check_dbn", "dbn_view",
    "Episode", "FitResult", "ParameterFit", "Transition", "Uncounted", "fit_parameters",
    "fitted_domain",
    "posterior_mean",
    "INSTRUCTIONS", "ExtractError", "Generation", "ModelWriter", "RecordedWriter",
    "ReviseRequest", "Round", "Stamp", "UnrecordedRequestError", "WriteRequest", "accept",
    "check_answer", "check_document", "extract", "feedback_text", "generate",
    "generation_problems", "interface_of", "interface_problems", "messages_of", "model_slug",
    "rule_problems", "stamp_for", "write_request",
    "CARRIED", "MAPPED", "NODE_KINDS", "Evaluation", "Graph", "GraphError", "build_graph",
    "check_graph", "evaluate", "initial", "node_value", "same_structure", "selected_case",
    "written_edge_triples", "written_view", "case_activity", "case_status", "check_coverage",
    "listed_parents", "equivalent_cases",
    "AddCase", "Applied", "Lineage", "MergeCases", "MoveCase", "NarrowCase", "PatchRefused",
    "PatchStamp", "RemoveCase", "RestoreCase", "SetDistribution", "SplitCase", "WidenCase",
    "lineage_from_json", "lineage_to_json", "open_lineage", "record_refit", "structure_digest",
    "written_document",
    "AddEffect", "AddOutcome", "AddParameter", "AddPrecondition", "DeclareDependency",
    "RemoveEffect", "RemoveOutcome", "RemoveParameter", "RemovePrecondition", "ReplaceSkill",
    "SetHiddenPrior", "SetNominalOutcome", "UndeclareDependency", "nominal_digest",
    "operations_from_t10", "equivalent_on_instance", "model_patch_record", "decompose",
    "Bundle", "BundleRefused", "BundleReport", "Digests", "ManifestRefused", "PolicyMember",
    "PolicyProperties", "TwinError", "check_bundle", "check_manifest", "declarations_digest",
    "derived_applicable", "derived_successor", "observable_state", "planning_digest",
    "policy_properties", "support_digest",
    "GroundAction", "Grounding",
    "REPAIR_INSTRUCTIONS", "Evidence", "HeldOut", "PatchCheck", "Repair", "RepairRequest",
    "RepairReviseRequest", "RepairRound", "RepairWriter", "apply_patch", "check_patch_answer",
    "commit", "evidence_for", "held_out", "render_evidence", "repair_messages_of",
    "repair_prompt_hash", "repaired", "split_scores",
    "AlphaVectorPolicy", "PolicyMismatch",
    "QmdpPolicy", "q_values",
    "ReferenceModel",
    "BeliefPlanner", "PomdpServices",
    "Scores", "TrajectoryScores", "edge_set", "scores", "select", "trajectory_scores",
    "written_edges",
    "AuditResult", "SimulationResult", "audit_policy", "simulate_policy",
    "RewardRule", "episodes_digest", "reward_rule", "tabular_tables",
    "BeliefState", "BeliefStep", "BeliefTrack",
]
