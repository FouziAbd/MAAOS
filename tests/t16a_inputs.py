"""The protocol of T16A: its loader and its validator (ADR T16A, 2.4, step 1).

`load` reads `docs/thesis/results/t16a/protocol.json` and returns it only when it has the registered
shape and is consistent in itself: closed keys at every level, counts that follow from their
factors, inputs with an identity, two separate lists of input and output paths, the required fields
of every deliverable, a reason for every unknown field, the operation kinds of `pomdp/patch.py`, and
passes that read only what an earlier pass wrote. It opens no other file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Set, Tuple

from pomdp.patch import OPERATIONS
from tests.t14_integrity import PUBLISHED
from tests.t15_integrity import manifest_name

Json = Dict[str, Any]
RESULTS = "docs/thesis/results/"
FOLDER = RESULTS + "t16a/"
LOGS = FOLDER + "logs/"
PROTOCOL = Path(__file__).resolve().parents[1] / FOLDER / "protocol.json"
FORMAT = "maaos-t16a-protocol/1"

#: The Scope section of the ADR: the result files a pass may write, and the code that writes.
RESULT_FILES = tuple(FOLDER + n for n in (
    "schema.json", "d1_final.json", "d2_t14.json", "d3_trace.json", "d4_traces.json",
    "d8_rescore.json"))
AUDIT = "tests/t16a_audit.py"
SCRIPTS = ("tests/t16a_inputs.py", "tests/t16a_t14.py", "tests/t16a_t15.py",
           "tests/t16a_rescore.py", AUDIT)
#: What each of them holds: the report of the preflight, or the output of one deliverable.
HOLDS: Mapping[str, str] = dict(zip(("preflight", "D1", "D2", "D3", "D4", "D8"), RESULT_FILES))
#: The input files that decision 2.3 and term B authorise: two of T14, and of a T15 set the sealed
#: members, by the names under which they are stored, and the manifests.
T14_FILES = ("final_wedge.json", "protocol.json")
T15_SETS = ("validation", "final")
MEMBERS: Mapping[str, Tuple[str, ...]] = {
    "protocol": ("protocol.json", "implementation.json", "source.json.gz"),
    "raw": ("texts.jsonl.gz", "records.jsonl.gz", "unit_arms.jsonl.gz", "requests.jsonl.gz",
            "held_out.jsonl.gz", "open_loop.jsonl.gz"),
    "deployments": ("deployments.jsonl.gz", "policies.jsonl.gz"),
    "metrics": ("metrics.jsonl", "held_out_metrics.jsonl", "results.json")}

MANDATORY = ("D1", "D2", "D3", "D4", "D7")
#: The fields that ADR 2.5 and 2.10 require, by deliverable.
REQUIRED: Mapping[str, Tuple[str, ...]] = {
    "D1": ("start", "stream", "stratum", "look_ends", "recovered_at_look", "i", "k", "at_risk",
           "exposure_episodes", "exposure_looks", "exposure_looks_on_schedule",
           "exposure_looks_off_schedule", "look_of_loss_on_schedule",
           "failed_looks_in_the_stretch", "failed_looks_on_schedule",
           "failed_looks_off_schedule", "failed_looks_that_had_decided", "opportunities",
           "recovered_episodes", "losses", "returns", "status_at_the_horizon",
           "routes_open_at_a_look", "scheduled_look_also_triggered_by_an_event", "counts_by_arm",
           "counts_by_arm_and_start", "reconciliation", "coverage"),
    "D2": ("applied_patches", "document_digests", "digests_checked", "start_status",
           "status_after_every_patch", "end_status", "first_status", "panel_a",
           "panel_a_first_model_is_start", "identity", "first_acquisition", "number_of_losses",
           "number_of_gains", "returned_after_a_loss", "proposers_of_each_patch",
           "kinds_at_every_gain_and_loss", "derived_kinds_at_every_gain_and_loss",
           "further_edits", "end_reason", "incomplete", "reconciliation", "coverage"),
    "D3": ("which_case", "population", "breaking_patch_of_every_run", "matches_of_step_1",
           "frequency_of_kinds", "chosen_kind", "selected_run", "chain_of_documents",
           "applied_patches", "status_after_every_patch", "breaking_patch",
           "kinds_and_derived_kinds", "earlier_crossings", "tied", "one_class", "tie_group",
           "applied_member", "pool_size", "preference", "proposers", "end_reason",
           "scores_of_the_step", "rank_among_the_candidates", "coverage"),
    "D4": ("start_and_streams", "start_head", "looks", "on_schedule", "status", "changes",
           "entries_ties_and_class_of_a_tested_change",
           "explained_and_tied_repairs_of_a_forced_change", "statuses_and_withdrawals",
           "deployments_and_lineage", "attempted_decision", "documents_from_the_events",
           "links_checked", "family_status", "structure_digest", "aligned_rows",
           "carried_forward", "first_difference_in_structure",
           "first_difference_in_family_status", "first_difference_in_recorded_change",
           "first_recorded_alternative", "labels_at_each_use_before", "labels_at_each_use_after",
           "labels_pooled_over_uses", "contradicted_records",
           "margin_to_rivals_outside_the_ties_and_the_class", "course_after_another_choice",
           "coverage"),
    "D8": ("i_and_k", "first_losses", "units_at_risk", "number_of_steps", "crossings",
           "selected_step", "more_than_one_crossing", "contradicted_before_and_after_on_ALL",
           "order_on_ALL", "price_before_and_after", "contradicted_before_and_after_on_POST",
           "order_on_POST", "condition_that_decided", "class_on_POST", "first_crossing_on_POST",
           "records_in_ALL_and_POST", "trials_at_each_use_in_ALL_and_POST", "empty_factor",
           "step_another_rule_would_have_taken", "coverage")}
#: What a pass of each kind leaves beside the run log, the resource log and the completion record.
RECORDS: Mapping[str, Tuple[str, ...]] = {
    "pass": (), "regeneration": ("comparison",), "audit": ("output",), "check": ("check",)}
GAPS = ("G1", "G2", "G3")
D8_STATUS = "conditional; not released"


def _finished(key: str) -> Tuple[str, ...]:
    return (f"{key}_regeneration_1", f"{key}_regeneration_2", f"{key}_audit")


#: The dependencies of the passes: what each needs to be finished before it, and the outputs of
#: earlier passes that it reads. The regenerations and the audit of a pass need the pass, and read
#: what it read and what it wrote.
NEEDS: Mapping[str, Tuple[str, ...]] = {
    "identity": (), "preflight": ("identity",), "d1": _finished("preflight"),
    "d2": _finished("d1"), "d3": _finished("d2"), "d4": _finished("d3"),
    "d8_readiness": _finished("d1"), "d8": (*_finished("d4"), "d8_readiness")}
READS: Mapping[str, Tuple[str, ...]] = {
    "identity": (), "preflight": (), "d1": ("preflight",), "d2": ("preflight",),
    "d3": ("preflight", "D2"), "d4": ("preflight",), "d8_readiness": ("D1",), "d8": ("D1",)}
WRITES: Mapping[str, str] = {
    "preflight": "preflight", "d1": "D1", "d2": "D2", "d3": "D3", "d4": "D4", "d8": "D8"}


class Refused(RuntimeError):
    """The protocol is not the registered one in shape, or contradicts itself."""


def require(holds: bool, reason: str) -> None:
    if not holds:
        raise Refused(reason)


# ── the shape ───────────────────────────────────────────────────────────────────────────────
# str, int, bool: a non-empty text, an integer, a boolean. None: null. [x]: a non-empty list of x.
# {key: x}: an object with exactly these keys. (x, y): one of them.
def texts(keys: str) -> Dict[str, Any]:
    """An object with these keys, separated by "|", and a text at each."""
    return {k.strip(): str for k in keys.split("|")}


def lists(keys: str) -> Dict[str, Any]:
    """An object with these keys, separated by "|", and a list of texts at each."""
    return {k.strip(): [str] for k in keys.split("|")}


_MAYBE = (str, None)
_FACTORS = {"S0": int, "S0-100": int, "S0-1000": int, "S0-10000": int}
_PARENT = {"parent": _MAYBE, "parent_expected": (int, None)}
_DELIVERABLE = {
    "analysis": str, "mandatory": bool, "output": str,
    "rows": [{"per": str, "key": ([str], [])}],
    "fields": [{"field": str, "type": str, "class": str, "requirement": str, "per": str,
                "na_when": _MAYBE, "reason": ({"gap": str, "why": str}, None)}],
    "denominators": [str], "checks": [str],
    "tables": [{"id": str, "title": str, "rows": str, "columns": [str], "over": [str],
                "sentences": [str]}],
    "permitted": str}

SHAPE: Mapping[str, Any] = {
    "format": str,
    "adr": {**texts("path|commit|gate|profile"), "amendments": [str]},
    "baselines": texts("data|planning_edition|main"),
    "classes": texts("V|R|S|H|U|n/a"),
    "inputs": [{"key": str, "path": str, "blob": str, "size": int, "member_of": _MAYBE,
                "role": str, "permissions": ([str], []), "published_sha256": _MAYBE}],
    "permissions": [{"key": str, "status": str, "set": str, "for": [str], "purpose": str,
                     "rows": Mapping, "routing": ([str], []), "not_opened": str}],
    "joins": texts("D1|D2|D4|D8|true_document|true_states|start_documents|no_other_payload"),
    "outputs": {
        "results": [{"path": str, "holds": str, "schema_version": str, "conditional": bool}],
        "logs": str,
        "layout": {**texts("top_level|header_changes|body_of_the_preflight|values"),
                   "header": texts("schema_version|protocol_sha256|inputs|commit|tools"),
                   "body_of_a_deliverable": texts("rows|tables|coverage|checks")}},
    "populations": {
        "D1": {"set": str, "rule": str, "key": [str], "factors": {"units": int, "arms": int},
               "expected": int, "arms": [str], "starts": int, **_PARENT},
        "D2": {"set": str, "rule": str, "key": [str],
               "factors": {"injections": int, "streams": int, "arms": int}, "expected": int,
               "arms": [str], "injections": [str], "streams": [int], **_PARENT},
        "D3": {"set": str, "rule": str, "key": [str], "factors": None, "expected": None,
               **_PARENT},
        "D4": {"set": str, "rule": str, "key": [str], "factors": {"units": int, "arms": int},
               "expected": int, "arms": [str], "units": [int], **_PARENT},
        "D8": {"set": str, "rule": str, "key": [str], "factors": None, "expected": None,
               "arms": [str], **_PARENT}},
    "stored_fields": [{"deliverable": str, "file": str, "permission": str, "checked_by": str,
                       "fields": [{"field": str, "type": str, "writer": str, "nature": str,
                                   "needed_for": [str]}]}],
    "definitions": {
        "use": texts("a_use|name|list|trial|sum"),
        "D1": texts("looks|deployment_at_a_look|i|k|acquisition|at_risk|exposure_episodes|"
                    "exposure_looks|failed_looks_in_the_stretch|schedule|bins|"
                    "recovered_episodes|losses|returns|status_at_the_horizon|opportunities|over"),
        "D2": texts("start_status|status_after|first_status|end_status|panel_a|endpoint_loss|"
                    "endpoint_gain|identity|gain|loss|first_acquisition|returned_after_a_loss|"
                    "further_edits|trajectory_loss|limits"),
        "D4": texts("rows|carried_forward|head|link|look_body|attempted_decision|"
                    "difference_structure|difference_family|difference_change|no_difference|"
                    "relaxed_case|block_before|block_after|reference_documents|use|"
                    "labels_at_a_use|contradicted|first_recorded_alternative"),
        "D8": texts("i_and_k|entry_document|transaction|steps|crossing|selected_step|"
                    "first_crossing|ALL|POST|PREFIX|partition|factor")},
    "operation_kinds": {
        "source": str, "closed_list": [str], "group": str, "count_of_a_kind": str,
        "derived": texts("one_label_conversion|parameter_tying|tying_at_no_cost"),
        "derived_standing": str, "unknown": str},
    "selection_D3": {
        "decided": str, "breaking_patch": str, "order_of_runs": str,
        "step_1_match": {"injections": [str], "node": str, "operations": [str],
                         "distribution": str, "rule": str},
        "step_2_fallback": {
            **texts("when|population|unit_of_frequency|competing|tie|no_competing_kind|run|said"),
            "not_competing": [str]},
        "step_3_empty": str, "step_4_missing": texts("rule|could_change_the_selection"),
        "which_case": [str], "standing": str},
    "deliverables": {d: _DELIVERABLE for d in REQUIRED},
    "D7": {"analysis": str, "mandatory": bool, "data": str, "delivered_when": str,
           "must_hold": [str], "review_status": str, "sentence": str},
    "reconciliation": {
        "rule": str,
        "T14": {"class": str, "quantity": str, "values": {"S": int, "LS": int, "H": int}},
        "G": {"class": str, "quantity": [str], "values": {"S": [int], "LS": [int], "H": [int]}},
        "T15_final": {"class": str, "quantity": [str],
                      "values": {"S1": [int], "S0": [int], "S0-100": [int],
                                 "S0-1000": [(int, None)], "S0-10000": [(int, None)]},
                      "recovered_at_the_horizon": {"S1": int}, "units": int,
                      "registered_table": str}},
    "statistics": {**texts("option|between_arms|counts_of_hypotheses|shared_streams|unplanned"),
                   "comparisons_added": int},
    "coverage": {
        **texts("expected_first|original|observed|usable|a_gap_stays_local|not_a_gap|files|"
                "unexpected_rows|not_applicable|no_case|effect_of_a_gap|counted_twice|one_reason|"
                "absent|structural_check"),
        "first_file": texts("D1|D2|D3|D4|D8"), "order": [str],
        "reasons": texts("G1|G2|G3|row absent|row twice|join missing|"
                         "field absent against the writer|wrong type")},
    "states": texts("Delivered|Not evaluable (defined gap)|Not evaluable (no case)|"
                    "Not delivered"),
    "verdict": {"mandatory": [str], "apart": [str], "integrity_items": texts("I1|I2|I3|I4|I5|I6"),
                "ordered_rule": [str], "D8_apart": str},
    "passes": [{"key": str, "kind": str, "script": str, "records_by": str, "needs": ([str], []),
                "permissions": ([str], []), "reads_outputs": ([str], []), "writes": _MAYBE,
                "conditional": bool, "records": Mapping}],
    "records": {**lists("run|resources|completion|comparison|output|check"),
                **texts("where|completion_rule|records_preflight|failed_attempts|privacy|"
                        "limit_sentence")},
    "preflight": {**texts("checks|reads_no|may_report_types|invariance|D3_and_D8|audit"),
                  "may_report": lists("populations|fields|unexpected_rows")},
    "limits": {**texts("scratch|large_files|above_the_cap|budget"), "processes": int,
               "address_space_kib": int},
    "stops": texts("STOP 1|STOP 2|STOP 3|STOP 4|STOP 5|STOP 6|STOP 7|regeneration_differs|"
                   "history_missing|rule_undetermined"),
    "versioning": texts("form|tree|commit_first|regenerations|correction|label"),
    "offline_cases": {"rule": str, **lists(
        "every_audit|preflight|preflight_refusals|identity|records|D1|D1_refusals|D2|"
        "D2_refusals|D3|D3_refusals|D4|D4_refusals|D8|D8_refusals")},
    "release_D8": {
        "status": str, "factors": _FACTORS,
        "arithmetic": texts("record|contradicted|trials|marginal_likelihood|price|weight|order|"
                            "condition_that_decided"),
        "two_computations": texts("primary|audit|site_counts|interface"),
        "classes": texts("qualifies on POST|does not, by contradicted records|"
                         "does not, by weight|indeterminate"),
        "failures": texts("technical_gap|failed_test|mismatch"),
        **lists("steps|release_reads|release_never_reads|readiness_record_holds"),
        "if_deferred": str}}


def _fits(value: Any, shape: Any, where: str) -> None:
    if isinstance(shape, tuple):
        kinds = [s for s in shape if _kind(value) == _kind_of(s)]
        require(bool(kinds), f"{where}: {_kind(value)} is not allowed")
        _fits(value, [] if value == [] and [] in kinds else kinds[0], where)
    elif shape is Mapping:                       # its keys are checked against the other parts
        require(isinstance(value, dict), f"{where}: not an object")
        for k, v in value.items():
            _fits(v, str, f"{where}.{k}")
    elif isinstance(shape, Mapping):
        require(isinstance(value, dict), f"{where}: not an object")
        require(not set(value) - set(shape), f"{where}: unknown {sorted(set(value) - set(shape))}")
        require(not set(shape) - set(value), f"{where}: missing {sorted(set(shape) - set(value))}")
        for k, v in value.items():
            _fits(v, shape[k], f"{where}.{k}")
    elif isinstance(shape, list):
        require(isinstance(value, list), f"{where}: not a list")
        require(bool(value) == bool(shape), f"{where}: an empty list")
        for n, v in enumerate(value):
            _fits(v, shape[0], f"{where}[{n}]")
    else:
        require(_kind(value) == _kind_of(shape), f"{where}: {_kind(value)} is not allowed")
        require(value != "", f"{where}: an empty text")


def _kind(value: Any) -> str:
    return type(value).__name__


def _kind_of(shape: Any) -> str:
    if shape is None:
        return "NoneType"
    return shape.__name__ if isinstance(shape, type) else type(shape).__name__


# ── the parts against each other ────────────────────────────────────────────────────────────
def _once(names: Sequence[str], what: str) -> Set[str]:
    require(len(set(names)) == len(names), f"{what}: one is given twice")
    return set(names)


def authorised(path: str) -> bool:
    """Whether the path is, to the letter, an input that decision 2.3 of the ADR authorises."""
    return path in _T14 or any(path in _set_files(s) for s in T15_SETS)


_T14 = frozenset(f"{RESULTS}t14/{n}" for n in T14_FILES)


def _set_files(name: str) -> FrozenSet[str]:
    """The sealed members of a T15 set and its manifests, by path."""
    names = [n for kind in MEMBERS for n in (*MEMBERS[kind], manifest_name(kind))]
    return frozenset(f"{RESULTS}t15/{name}/{n}" for n in names)


def _inputs(p: Json) -> Dict[str, Json]:
    made = {x["path"] for x in p["outputs"]["results"]}
    permissions = {x["key"]: x for x in p["permissions"]}
    _once([x["key"] for x in p["permissions"]], "permissions")
    _once([x["path"] for x in p["inputs"]], "the input paths")
    _once([x["key"] for x in p["inputs"]], "the input keys")
    for x in p["inputs"]:
        path, name = x["path"], x["path"].removeprefix(RESULTS).removeprefix("t15/")
        require(path not in made and not path.startswith(FOLDER), f"{path}: an output as an input")
        require(authorised(path), f"{path}: not an authorised input")
        require(x["key"] == name, f"{path}: the key {x['key']}")
        require(re.fullmatch("[0-9a-f]{40}", x["blob"]) is not None and x["size"] >= 0,
                f"{path}: no identity")
        require(x["published_sha256"] == (PUBLISHED[name.removeprefix("t14/")]
                                          if name.startswith("t14/") else None),
                f"{path}: not the published sha256")
        kind = next((k for k, names in MEMBERS.items() if not name.startswith("t14/") and
                     Path(name).name in names), None)
        require(x["member_of"] == kind, f"{path}: not a member of {x['member_of']}")
        used = [permissions[k]["status"] for k in x["permissions"] if k in permissions]
        require(len(used) == len(x["permissions"]), f"{path}: an unknown permission")
        role = ("manifest" if kind is None and not name.startswith("t14/") else
                "hashed" if not used else "parsed" if "granted" in used else "conditional")
        require(x["role"] == role, f"{path}: its role is {role}")
    inputs = {x["key"]: x for x in p["inputs"]}
    listed = {x["path"] for x in p["inputs"]}
    for name, due in (("t14", _T14), *((s, _set_files(s)) for s in T15_SETS)):
        require(due <= listed, f"{name}: an authorised input is missing: {sorted(due - listed)}")
    for key, x in permissions.items():
        opened = {k for k, i in inputs.items() if key in i["permissions"]}
        require(set(x["rows"]) == opened, f"permission {key}: its files and the inputs differ")
        require(x["status"] in ("granted", "conditional"), f"permission {key}: {x['status']}")
        require(x["status"] == ("conditional" if x["for"] == ["D8"] else "granted"),
                f"permission {key}: only D8 is conditional, and D8 always is")
    return inputs


def _outputs(p: Json) -> None:
    results = [x["path"] for x in p["outputs"]["results"]]
    for path in results:
        require(not authorised(path), f"{path}: an input as an output")
        require(path in RESULT_FILES, f"{path}: outside the Scope of the ADR")
    _once(results, "the output paths")
    require(set(results) == set(RESULT_FILES), "an output of the Scope is missing")
    require(p["outputs"]["logs"] == LOGS, "the logs are outside the Scope of the ADR")
    for x in p["outputs"]["results"]:
        require(x["conditional"] == (x["path"] == FOLDER + "d8_rescore.json"),
                f"{x['path']}: conditional")
        require(HOLDS.get(x["holds"]) == x["path"], f"{x['path']}: it does not hold {x['holds']}")
    _once([x["schema_version"] for x in p["outputs"]["results"]], "the schema versions")


def _populations(p: Json) -> None:
    for d, x in p["populations"].items():
        if x["factors"] is None:
            continue
        product = 1
        for n in x["factors"].values():
            product *= n
        require(x["expected"] == product, f"{d}: {x['expected']} keys, its rule gives {product}")
        for name, n in x["factors"].items():
            if name in x:                        # a factor that is listed has its members
                _once([str(m) for m in x[name]], f"{d}: {name}")
                require(len(x[name]) == n, f"{d}: {len(x[name])} {name}, the factor is {n}")
        require(x["parent"] is None and x["parent_expected"] is None, f"{d}: it needs no parent")
    one, two, eight = (p["populations"][d] for d in ("D1", "D2", "D8"))
    _once(eight["arms"], "D8: arms")
    require(eight["arms"] == [a for a in one["arms"] if a != "S1"]
            == list(p["release_D8"]["factors"]), "D8: its arms")
    for d, n in (("D3", two["factors"]["injections"] * two["factors"]["streams"]),
                 ("D8", one["factors"]["units"] * len(eight["arms"]))):
        x = p["populations"][d]
        require(x["parent"] is not None and x["parent_expected"] == n,
                f"{d}: {x['parent_expected']} parent keys, the rule gives {n}")
    require(p["reconciliation"]["T15_final"]["units"] == one["factors"]["units"],
            "the reconciliation has another number of units")


def _deliverables(p: Json) -> None:
    for d, x in p["deliverables"].items():
        require(not authorised(x["output"]), f"{d}: an input as its output")
        require(x["output"] in RESULT_FILES, f"{d}: its output is outside the Scope of the ADR")
        require(x["output"] == HOLDS[d], f"{d}: {x['output']} is not its output")
        names = [f["field"] for f in x["fields"]]
        _once(names, f"{d}: fields")
        absent, more = set(REQUIRED[d]) - set(names), set(names) - set(REQUIRED[d])
        require(not absent, f"{d}: without its required fields {sorted(absent)}")
        require(not more, f"{d}: fields that are not registered {sorted(more)}")
        for f in x["fields"]:
            require(f["class"] in ("R", "S", "U"), f"{d}.{f['field']}: class {f['class']}")
            require((f["class"] == "U") == (f["reason"] is not None),
                    f"{d}.{f['field']}: class U has a reason, and no other class has one")
            require(f["reason"] is None or f["reason"]["gap"] in GAPS,
                    f"{d}.{f['field']}: a reason outside the closed list")
        require(x["mandatory"] == (d in MANDATORY), f"{d}: mandatory")
        require(any(t["title"] == "coverage" for t in x["tables"]), f"{d}: no coverage table")
    _once([t["id"] for x in p["deliverables"].values() for t in x["tables"]], "tables")
    require(p["D7"]["mandatory"], "D7: mandatory")
    require(tuple(p["verdict"]["mandatory"]) == MANDATORY and p["verdict"]["apart"] == ["D8"],
            "the verdict is over D1, D2, D3, D4 and D7, with D8 apart")
    require(p["release_D8"]["status"] == D8_STATUS, f"D8 is {D8_STATUS}")


def _stored_fields(p: Json, inputs: Mapping[str, Json]) -> None:
    permissions = {x["key"]: x for x in p["permissions"]}
    _once([f"{x['deliverable']} {x['file']}" for x in p["stored_fields"]], "stored_fields")
    for x in p["stored_fields"]:
        d, key = x["deliverable"], x["permission"]
        where = f"stored_fields {d}, {x['file']}"
        require(d in p["deliverables"], f"{where}: an unknown deliverable")
        require(x["file"] in inputs, f"{where}: not an input")
        require(key in inputs[x["file"]]["permissions"], f"{where}: {key} does not open it")
        require(d in permissions[key]["for"], f"{where}: {key} is not for {d}")
        conditional = permissions[key]["status"] == "conditional"
        require(x["checked_by"] == ("d8_readiness" if conditional else "preflight"),
                f"{where}: checked by {x['checked_by']}")
        _once([f["field"] for f in x["fields"]], where)
        known = {f["requirement"] for f in p["deliverables"][d]["fields"]}
        for f in x["fields"]:
            require(f["nature"] in ("structural", "outcome"), f"{where}: {f['field']}")
            require(set(f["needed_for"]) <= known | {"joins"},
                    f"{where}: {f['field']} is needed for nothing that is registered")
    for d in p["deliverables"]:
        require(any(x["deliverable"] == d for x in p["stored_fields"]), f"{d}: no stored field")
    for key, x in permissions.items():
        for name in x["rows"]:
            require(any(s["permission"] == key and s["file"] == name for s in p["stored_fields"]),
                    f"permission {key} opens {name}, and no field of it is needed")


def _kinds(p: Json) -> None:
    kinds: List[str] = [c.NAME for c in OPERATIONS]
    require(p["operation_kinds"]["closed_list"] == kinds,
            "the operation kinds are not those of pomdp/patch.py, in their order")
    match, two = p["selection_D3"]["step_1_match"], p["populations"]["D2"]
    apart = p["selection_D3"]["step_2_fallback"]["not_competing"]
    require(set(match["operations"]) | set(apart) <= set(kinds),
            "selection_D3: an unknown operation kind")
    require([i for i in two["injections"] if i in match["injections"]] == match["injections"],
            "selection_D3: injections outside D2, or in another order")


def _passes(p: Json) -> None:
    permissions = {x["key"]: x for x in p["permissions"]}
    conditional = {x["path"]: x["conditional"] for x in p["outputs"]["results"]}
    before: Dict[str, Json] = {}
    written: Dict[str, str] = {}
    logs: List[str] = []
    for x in p["passes"]:
        key = x["key"]
        require(key not in before, f"pass {key}: given twice")
        require(x["kind"] in RECORDS, f"pass {key}: kind {x['kind']}")
        require(set(x["records"]) == {"run", "resources", "completion", *RECORDS[x["kind"]]},
                f"pass {key}: its records are not those of a {x['kind']}")
        logs += x["records"].values()
        require(x["script"] in SCRIPTS and x["records_by"] in SCRIPTS,
                f"pass {key}: a script outside the Scope of the ADR")
        require((x["kind"] == "audit") == (x["script"] == AUDIT) == (x["records_by"] == AUDIT),
                f"pass {key}: an audit is made and recorded by {AUDIT}, and nothing else is")
        require(set(x["needs"]) <= set(before), f"pass {key}: it needs a pass that is not before it")
        require(set(x["permissions"]) <= set(permissions), f"pass {key}: an unknown permission")
        require(x["conditional"] or not any(
            permissions[k]["status"] == "conditional" for k in x["permissions"])
            and not any(before[k]["conditional"] for k in x["needs"]),
            f"pass {key}: it uses what is not released")
        for path in x["reads_outputs"]:
            require(path in written, f"pass {key}: {path} is the output of no earlier pass")
        if x["writes"] is not None:
            require(x["writes"] in conditional, f"pass {key}: {x['writes']} is not an output")
            require(x["kind"] == "pass" and x["writes"] not in written,
                    f"pass {key}: {x['writes']} is written once, by a pass")
            require(conditional[x["writes"]] == x["conditional"], f"pass {key}: conditional")
            written[x["writes"]] = key
        before[key] = x
    require(set(written) == set(conditional), "an output is written by no pass")
    for path, key in written.items():
        kinds = [x["kind"] for x in p["passes"] if key in x["needs"] and path in x["reads_outputs"]
                 and x["permissions"] == before[key]["permissions"]]
        require(kinds.count("regeneration") == 2 and kinds.count("audit") == 1,
                f"pass {key}: two regenerations and one audit")
    for key, x in before.items():
        of = next((k for k in WRITES if key in _finished(k)), None)      # a repeat, or the audit
        needs = NEEDS.get(key) if of is None else (of,)
        require(needs is not None, f"pass {key}: not a registered pass")
        reads = READS[key] if of is None else (*READS[of], WRITES[of])
        require(tuple(x["needs"]) == needs and
                tuple(x["reads_outputs"]) == tuple(HOLDS[h] for h in reads) and
                x["writes"] == (HOLDS[WRITES[key]] if key in WRITES else None),
                f"pass {key}: not its registered dependencies")
    require(len(before) == len(NEEDS) + 3 * len(WRITES), "a registered pass is missing")
    _once(logs, "the names of the records")
    for name in logs:
        require(re.fullmatch(r"[a-z0-9_]+\.[a-z]+\.json", name) is not None, f"record {name}")


def validated(protocol: Any) -> Json:
    """The protocol, when it has the registered shape and its parts agree; otherwise `Refused`."""
    _fits(protocol, SHAPE, "protocol")
    p: Json = protocol
    require(p["format"] == FORMAT, f"format {p['format']}")
    for name, commit in (("adr.commit", p["adr"]["commit"]), *p["baselines"].items()):
        require(re.fullmatch("[0-9a-f]{40}", commit) is not None, f"{name}: not a commit")
    _outputs(p)
    inputs = _inputs(p)
    _populations(p)
    _deliverables(p)
    _stored_fields(p, inputs)
    _kinds(p)
    _passes(p)
    return p


def _object(pairs: Sequence[Tuple[str, Any]]) -> Json:
    _once([k for k, _ in pairs], "the keys of an object")
    return dict(pairs)


def _constant(text: str) -> Any:
    raise Refused(f"{text} is not a value")


def parsed(text: str) -> Json:
    try:
        value = json.loads(text, object_pairs_hook=_object, parse_constant=_constant)
    except ValueError as error:
        raise Refused(f"not JSON: {error}") from error
    return validated(value)


def load(path: Path = PROTOCOL) -> Json:
    """The committed protocol, validated."""
    return parsed(path.read_text(encoding="utf-8"))
