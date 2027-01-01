"""T16A: the protocol with its validator (ADR T16A, 2.4, step 1), and the run of a pass (2.9).

`load` reads `docs/thesis/results/t16a/protocol.json` and returns it only when it has the registered
shape and is consistent in itself: closed keys at every level, counts that follow from their
factors, inputs with an identity, two separate lists of input and output paths, the required fields
of every deliverable, a reason for every unknown field, the operation kinds of `pomdp/patch.py`, and
passes that read only what an earlier pass wrote. It opens no other file.

`main` makes one pass or regeneration of the protocol, and is the only way to make one:

    python -B -m tests.<script> <pass> --scratch <folder>

It checks what must hold before the pass, makes the pass on a constructed input (the records
preflight, `--constructed`), and leaves the records that `records` and `passes` name, the
completion record last. `finished` and `gate` read and check those records. The process becomes the
records preflight and then the pass, so that a regeneration has one other process and no third.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import filecmp
import functools
import getpass
import gzip
import hashlib
import json
import operator
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any, Callable, Dict, FrozenSet, Iterator, List, Mapping, NoReturn, Optional, Sequence, Set,
    Tuple)

from pomdp.deployment import _DEPLOYMENT_KEYS
from pomdp.patch import OPERATIONS
from tests.t14_integrity import PUBLISHED
from tests.t14_runs import RUN_COLUMNS, STAGES
from tests.t15_integrity import Rows, check_seals, manifest_name, seal

Json = Dict[str, Any]
RESULTS = "docs/thesis/results/"
FOLDER = RESULTS + "t16a/"
LOGS = FOLDER + "logs/"
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / FOLDER / "protocol.json"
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


# ── what is written ─────────────────────────────────────────────────────────────────────────
#: Fields of the records, by their registered texts.
CLEAN, INPUTS, CODE = "clean tree", "input paths with their digests", "exit code"
COMMAND = "command, relative to the root of the repository"
EXHAUSTED = "MemoryError: the pass needs more than the cap"
REASON = "the reason of a failure, with the omissions that caused it"
SHOWN = "the records preflight that was passed"
FILES = "every other file of the pass with its size and sha256"
FAILURES = "every failure with its key and kind"


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for k, v in value.items():
            require(isinstance(k, str), f"{k!r}: a key that is not a text")
            yield k
            yield from _leaves(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _leaves(v)
    else:
        yield value


def _private(text: str) -> bool:
    """Whether the text holds an absolute path, an address, or the name of the user or the host."""
    host = socket.gethostname()
    names = {getpass.getuser(), Path.home().name, host, host.split(".")[0]} - {"", "root"}
    return (re.search(r"(?<![\w.)])/+\w|[A-Za-z]:\\|\\\\\w|\w@\w", text) is not None or any(
        re.search(rf"(?<![^\W_]){re.escape(n)}(?![^\W_])", text, re.IGNORECASE) for n in names))


def canonical(value: Any) -> bytes:
    """The bytes of a result or a record. A float, a set or a name of the machine is refused."""
    for text in {x for x in _leaves(value) if x is not None and not isinstance(x, int)}:
        require(isinstance(text, str), f"a value of type {_kind(text)}")
        require(not _private(text), "a text names a path, a user, a host or an address")
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def _put(path: Path, value: Any, again: bool = False) -> None:
    """Write a whole file or none. Only a record that this pass began is written `again`."""
    data = canonical(value)
    require(again or not path.exists(), f"{path.name}: it exists and is not overwritten")
    part = path.with_name(path.name + ".part")
    with part.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(part, path)


def _record(p: Json, x: Json, root: Path, kind: str, value: Json, again: bool = False) -> None:
    _fields(p, kind, value)
    _put(root / LOGS / x["records"][kind], value, again)


def _fields(p: Json, kind: str, value: Json) -> None:
    require(set(value) == set(p["records"][kind]), f"not the fields of a {kind} record")


# ── what is read and checked ────────────────────────────────────────────────────────────────
def hashes(path: Path) -> Tuple[str, str, int]:
    """The sha256, the blob identity of git and the size of a file, read as a stream."""
    size = path.stat().st_size
    sha, blob = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size)
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            sha.update(chunk)
            blob.update(chunk)
    return sha.hexdigest(), blob.hexdigest(), size


def opened(path: Path) -> Json:
    """A record or a result, when it is there, is not empty and can be read."""
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise Refused(f"{path.name}: missing, empty or unreadable") from error
    require(isinstance(value, dict) and bool(value), f"{path.name}: empty")
    return dict(value)


def _pass(p: Json, key: str) -> Json:
    found = [x for x in p["passes"] if x["key"] == key]
    require(bool(found), f"{key}: not a registered pass")
    return dict(found[0])


def _files(x: Json) -> List[str]:
    """Every file that a pass leaves beside its completion record."""
    return sorted([LOGS + n for kind, n in x["records"].items() if kind != "completion"]
                  + ([x["writes"]] if x["writes"] else []))


def _listed(root: Path, paths: Sequence[str]) -> List[Json]:
    found = []
    for path in paths:
        require((root / path).is_file(), f"{path}: missing")
        sha, _, size = hashes(root / path)
        found.append({"path": path, "size": size, "sha256": sha})
    return found


#: What amendment M2 of the ADR says of D8: how the decision on the readiness check opens, and the
#: sentence on the historical scores.
RELEASE = ("Released for **readiness**: ",
           ". Historical scores under P6 only after that check has passed and the passes of D2, D3 "
           "and D4 are made. ")


def _released(p: Json, key: str) -> bool:
    """Whether the committed ADR releases a pass of D8, by the one row of amendment M2 on it. What
    a scoring pass needs beside that text is made and committed before it: `needs`, which `gate`
    checks. Whatever a later amendment, or a text after M2, says of D8 closes every pass of D8: this
    code does not read it."""
    try:
        text = _git("show", f"HEAD:{p['adr']['path']}")
    except Refused:                              # no such file in the commit
        return False
    parts = re.split(r"^(?=#+ )", text, flags=re.MULTILINE)
    mine = [n for n, part in enumerate(parts) if re.match(r"#+ M2\b", part)]
    if len(mine) != 1 or any(
            re.search(r"\b(D8|A6)\b", part) for n, part in enumerate(parts) if n > mine[0]
            or re.match(r"#+ M(?![12]\b)\d", part)):
        return False
    rows = [x for x in parts[mine[0]].splitlines() if re.match(r"\s*\|[^|]*\b(D8|A6)\b", x)]
    cells = rows[0].split("|") if len(rows) == 1 else []
    return len(cells) == 5 and cells[2].strip().startswith(RELEASE[0]) and (
        key == "d8_readiness" or RELEASE[1] in cells[2])


def _no_difference(p: Json, key: str, root: Path) -> None:
    """Refuse when a regeneration of the pass, or the pass as one, differed: the session stopped."""
    for x in p["passes"]:
        if x["kind"] == "regeneration" and (x["key"] == key or key in x["needs"]):
            for file in sorted((root / LOGS).glob(f"failed-*.{x['records']['comparison']}")):
                require(opened(file)["equal or not"] is True,
                        f"{key}: stopped, a regeneration differed: {file.name}")


def finished(p: Json, key: str, root: Path = ROOT, constructed: bool = False) -> Json:
    """The completion record of a pass, once it was read and every file it lists was opened."""
    x = _pass(p, key)
    _no_difference(p, key, root)
    done = opened(root / LOGS / x["records"]["completion"])
    _fields(p, "completion", done)
    require(done[FILES] == _listed(root, _files(x)), f"{key}: not the files of its completion")
    records = {kind: opened(root / LOGS / name) for kind, name in x["records"].items()}
    for kind, record in records.items():
        _fields(p, kind, record)
    if x["writes"]:
        opened(root / x["writes"])
    run = records["run"]
    require(run[CODE] == 0 and run["pass"] == done["pass"] == key
            and run["attempt"] == done["attempt"], f"{key}: its run record and its completion")
    require((run["commit"] == "constructed") is constructed and run[CLEAN] is (not constructed),
            f"{key}: {'not ' if constructed else ''}a constructed run, or its tree was not clean")
    return done


def _git(*arguments: str) -> str:
    done = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)
    require(done.returncode == 0, f"git {arguments[0]}: {done.stderr.strip()}")
    return done.stdout.strip()


def gate(p: Json, key: str) -> None:
    """Refuse unless every pass that this one needs, also through another, is finished and
    committed."""
    tree = set(_git("ls-tree", "-r", "--name-only", "HEAD", "--", FOLDER).splitlines())
    due = list(_pass(p, key)["needs"])
    for k in due:
        finished(p, k, ROOT)
        x = _pass(p, k)
        for path in (*_files(x), LOGS + x["records"]["completion"]):
            require(path in tree, f"{path}: not committed")
        due += [n for n in x["needs"] if n not in due]


# ── one pass ────────────────────────────────────────────────────────────────────────────────
class Failed(Refused):
    """A pass that cannot be finished, with the omissions that caused it."""

    def __init__(self, reason: str, omissions: Sequence[Json] = ()) -> None:
        super().__init__(reason)
        self.omissions = list(omissions)


class Run:
    """What a computation is given: the protocol and the files that its pass may read."""

    def __init__(self, protocol: Json, key: str, root: Path, files: Mapping[str, Optional[str]],
                 ) -> None:
        self.protocol, self.key, self.root = protocol, key, root
        self.files = files                       # path -> sha256, None for an absent file
        self.used: Set[str] = set()

    def read(self, path: str) -> Path:
        """Where the file stands. The header of the result names every file asked for here."""
        require(path in self.files, f"{path}: not a file of pass {self.key}")
        self.used.add(path)
        return self.root / path


@dataclass(frozen=True)
class Work:
    """The code of a pass. `compute` gives the body of the result file, or the check record of a
    check; `construct` writes constructed files below a folder, at the paths that the pass reads."""
    compute: Callable[[Run], Json]
    construct: Callable[[Path], None]
    budget: str


def _inputs_of(p: Json, x: Json, root: Path, constructed: bool) -> Dict[str, Optional[str]]:
    """The files of the pass with their digests: registered data, or constructed, never mixed.

    The identity pass lists every input and reports itself what differs or is absent."""
    found: Dict[str, Optional[str]] = {}
    check = x["key"] == "identity"
    for i in p["inputs"]:
        if check or set(i["permissions"]) & set(x["permissions"]):
            there = (root / i["path"]).is_file()
            require(there or check, f"{i['path']}: absent")
            sha, blob, _ = hashes(root / i["path"]) if there else (None, None, 0)
            require(not constructed or blob != i["blob"], f"{i['path']}: registered data")
            require(constructed or check or blob == i["blob"],
                    f"{i['path']}: not the registered data")
            found[i["path"]] = sha
    for path in [r["path"] for r in p["outputs"]["results"] if r["path"] in x["reads_outputs"]]:
        found[path] = _listed(root, [path])[0]["sha256"]
    return found


#: The Python processes of this pass that are alive, this one and those that wait for it, and the
#: most there were. `_child` alone starts another, and none is started above the limit.
_ALIVE = dict.fromkeys(("now", "most"), int(os.environ.get("T16A_ALIVE", "1")))


def _python(x: Json, scratch: Path, *options: str) -> List[str]:
    """The command of a pass."""
    return [sys.executable, "-B", "-m", f"tests.{Path(x['script']).stem}", x["key"],
            "--scratch", str(scratch), *options]


def _become(x: Json, scratch: Path, back: Path, *options: str) -> NoReturn:
    """Go on as another run of the same pass, in this process. `back` is told to that run alone."""
    sys.stderr.flush()
    os.chdir(ROOT)
    os.execve(sys.executable, _python(x, scratch, *options),
              {**os.environ, "T16A_BACK": str(back)})


def _child(where: Path, x: Json, scratch: Path, *options: str, seed: str = "random") -> None:
    """The command of a pass in a process of its own, with the code that stands in `where`."""
    alive = _ALIVE["now"] + 1
    require(alive <= load()["limits"]["processes"], f"{x['key']}: one process too many")
    _ALIVE["most"] = max(_ALIVE["most"], alive)
    done = subprocess.run(
        _python(x, scratch, *options), cwd=where, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONHASHSEED": seed, "T16A_ALIVE": str(alive)})
    said = (done.stderr.strip().splitlines() or ["nothing said"])[-1]
    require(done.returncode == 0, f"{x['key']}, in scratch: exit code {done.returncode}: {said}")


def _regenerate(p: Json, x: Json, root: Path, scratch: Path, constructed: bool) -> None:
    """Make the needed pass again from the revision that its result names, and compare the bytes."""
    first = _pass(p, x["needs"][0])
    path = first["writes"]
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        copy, inner = Path(folder) / "copy", Path(folder) / "scratch"
        inner.mkdir()
        if constructed:
            copy.mkdir()
            _child(ROOT, first, copy, "--constructed", seed=x["key"][-1])
        else:
            _git("clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(copy))
            _git("-C", str(copy), "checkout", "--quiet", "--detach",
                 opened(root / path)["header"]["commit"])
            _child(copy, first, inner, seed=x["key"][-1])
        (old,), (new,) = _listed(root, [path]), _listed(copy, [path])
        equal = filecmp.cmp(root / path, copy / path, shallow=False)
        _record(p, x, root, "comparison", {
            "the committed path": path, "its sha256 and size": [old["sha256"], old["size"]],
            "the sha256 and size of the regenerated file": [new["sha256"], new["size"]],
            "equal or not": equal})
        if not equal:
            shutil.copyfile(copy / path, root / LOGS / f"{x['key']}.regenerated.json")
        require(equal, "the regeneration differs: everything is kept and the session stops")


def _make(p: Json, x: Json, run: Run, work: Work, commit: str) -> None:
    made = work.compute(run)
    if x["kind"] == "check":
        _record(p, x, run.root, "check", made)
        if made[FAILURES]:
            raise Failed("the check found failures", made[FAILURES])
        return
    result = next(r for r in p["outputs"]["results"] if r["path"] == x["writes"])
    layout = (p["preflight"]["may_report"] if result["holds"] == "preflight"
              else p["outputs"]["layout"]["body_of_a_deliverable"])
    require(set(made) == set(layout), f"{x['key']}: the body is not that of outputs.layout")
    _put(run.root / x["writes"], {"body": made, "header": {
        "schema_version": result["schema_version"], "protocol_sha256": hashes(PROTOCOL)[0],
        "inputs": [{"path": f, "sha256": sha} for f, sha in run.files.items() if f in run.used],
        "commit": commit, "tools": {"python": platform.python_version()}}})


def _told(reason: str, omissions: Sequence[Any], *folders: Path) -> Json:
    """What a record can say of a failure: a text that names the machine is withheld."""
    for folder in folders:
        reason = reason.replace(f"{folder}/", "")
    for told in ({"reason": reason, "omissions": list(omissions)},
                 {"reason": reason, "omissions": "withheld"}):
        try:
            canonical(told)
            return told
        except (Refused, TypeError, ValueError):
            continue
    return {"reason": reason.split(":")[0] if reason.split(":")[0].isidentifier() else "withheld",
            "omissions": "withheld"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _measures(began: Optional[Tuple[float, ...]]) -> Json:
    """The time since `began`, and the most memory and processes so far; no time at the start."""
    processes = {"most Python processes alive": _ALIVE["most"]}
    if began is None:
        return {"wall time": None, "processor time": None, "peak memory": None,
                "processes": processes}
    now = tuple(os.times())
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    kib = {k: int(v) for k, v in re.findall(r"^(Vm\w+):\s+(\d+) kB", status, re.MULTILINE)}
    return {
        "processes": processes, "wall time": {"ms": round(1000 * (now[4] - began[4]))},
        "processor time": {"ms": round(1000 * (sum(now[:4]) - sum(began[:4])))},
        "peak memory": {
            "address_space_kib": kib["VmPeak"], "resident_kib": kib["VmHWM"],
            "largest_child_resident_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}}


def _left(x: Json, root: Path) -> List[str]:
    """What stands of a pass, the run record last, so that a move that is cut off can go on."""
    run = LOGS + x["records"]["run"]
    names = [*(f for f in _files(x) if f != run), LOGS + x["records"]["completion"],
             f"{LOGS}{x['key']}.regenerated.json", run]
    return [n for name in names for n in (name + ".part", name) if (root / n).exists()]


def _set_aside(x: Json, root: Path, attempt: int) -> None:
    for name in _left(x, root):
        to = root / LOGS / f"failed-{attempt}.{Path(name).name}"
        require(not to.exists(), f"{to.name}: it exists and is not overwritten")
        os.rename(root / name, to)


def _attempt(x: Json, root: Path) -> int:
    form = re.compile(rf"failed-(\d+)\.{x['key']}\..+")
    made = (form.fullmatch(f.name) for f in (root / LOGS).iterdir())
    return 1 + max((int(m[1]) for m in made if m), default=0)


def _nothing_stands(p: Json, x: Json) -> None:
    """Refuse when the pass was made. What a killed pass left is set aside first, with a reason."""
    left, run = _left(x, ROOT), LOGS + x["records"]["run"]
    if not left:
        return
    require(LOGS + x["records"]["completion"] not in left, f"{x['key']}: it is finished")
    require(not _git("ls-files", "--", *left),
            f"{x['key']}: files of it without a completion record are in the index of git")
    record = opened(ROOT / run) if run in left else {
        **dict.fromkeys(p["records"]["run"]), "pass": x["key"], "attempt": _attempt(x, ROOT)}
    record[REASON] = _told("interrupted: the pass ended without a word", [])
    _record(p, x, ROOT, "run", record, again=True)
    _set_aside(x, ROOT, record["attempt"])
    raise Refused(f"{x['key']}: attempt {record['attempt']} was interrupted; its files are set "
                  "aside. Commit them and start again")


def _not_stopped(p: Json, x: Json) -> None:
    """Refuse another attempt after a difference or an exhausted cap: the owner decides."""
    _no_difference(p, x["key"], ROOT)
    for file in sorted((ROOT / LOGS).glob(f"failed-*.{x['records']['run']}")):
        require("MemoryError" not in str(opened(file)[REASON]),
                f"{x['key']}: stopped, the cap was exhausted: {file.name}")


def _exhausted(error: Optional[BaseException]) -> bool:
    """Whether the error is, or comes from, memory that could not be had."""
    while error is not None:
        if isinstance(error, MemoryError) or getattr(error, "errno", None) == errno.ENOMEM:
            return True
        error = error.__cause__ or error.__context__
    return False


def _watch(run: Run, constructed: bool) -> None:
    """From here on, whatever opens a file: one that the pass may read is listed as read, and any
    other of T14 and T15 is refused. A constructed run opens none of them, and no file of T16A."""
    shut = [ROOT / RESULTS / n for n in ("t14", "t15", *(["t16a"] if constructed else []))]

    def hook(event: str, arguments: Tuple[Any, ...]) -> None:
        if event == "open" and isinstance(arguments[0], (str, bytes, os.PathLike)):
            path = Path(os.path.realpath(os.fsdecode(arguments[0])))
            name = str(path.relative_to(run.root)) if path.is_relative_to(run.root) else ""
            if name in run.files:
                run.used.add(name)
            else:
                require(path == PROTOCOL or not any(path.is_relative_to(f) for f in shut),
                        f"{run.key}: it opens registered data that it may not read: {path.name}")
    sys.addaudithook(hook)


def main(works: Mapping[str, Work], script: str) -> None:
    """Make one pass: `works` holds the passes of the script, whose `__file__` is `script`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--constructed", action="store_true")
    a, back = parser.parse_args(), os.environ.pop("T16A_BACK", None)
    p, scratch, constructed = load(), Path(a.scratch).resolve(), bool(a.constructed)
    x = _pass(p, a.key)
    again = x["kind"] == "regeneration"
    first = _pass(p, x["needs"][0]) if again else x
    require(Path(script).resolve() == ROOT / x["script"] and first["key"] in works,
            f"{a.key}: not a pass of this script")
    require(not x["conditional"] or _released(p, a.key), f"{a.key}: {D8_STATUS}")
    work, cap = works[first["key"]], p["limits"]["address_space_kib"]
    require(resource.getrlimit(resource.RLIMIT_AS) == (cap * 1024, cap * 1024),
            f"the address space is not limited to the registered cap: ulimit -v {cap}")
    require(scratch.is_dir() and not any(
        scratch.is_relative_to(f) for f in (ROOT, Path("/tmp").resolve())),
        "the scratch folder stands outside the repository and outside /tmp")

    root = scratch if constructed else ROOT
    if constructed:
        require(not any(root.iterdir()), "a constructed run starts in an empty folder")
        _watch(Run(p, a.key, root, {}), constructed)
        if again:
            _child(ROOT, first, root, "--constructed")
        else:
            work.construct(root)
    (root / LOGS).mkdir(parents=True, exist_ok=True)
    lock = os.open(root / LOGS, os.O_RDONLY)     # held until the process ends
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise Refused("another pass is running") from error
    commit, copy, shown = "constructed", 0, None
    if not constructed:
        _nothing_stands(p, x)
        require(not _git("status", "--porcelain", "--untracked-files=all"), "the tree is not clean")
        commit = _git("rev-parse", "HEAD")
        _not_stopped(p, x)
        gate(p, a.key)
        copy = sum(int(size) for size in re.findall(
            r"^\S+ blob \S+ +(\d+)\t", _git("ls-tree", "-r", "-l", "HEAD"), re.MULTILINE))
    files = _inputs_of(p, x, root, constructed)
    if not constructed:
        mine = f"records-preflight-{os.getpid()}-"
        if back is None:                         # become the records preflight, which comes back
            _become(x, Path(tempfile.mkdtemp(dir=scratch, prefix=mine)), scratch, "--constructed")
        folder = Path(back)
        require(folder.parent == scratch and folder.name.startswith(mine),
                "the records preflight was not made by this process")
        shown = finished(p, a.key, folder, constructed=True)[FILES]
        shutil.rmtree(folder)

    attempt, began, free = _attempt(x, root), tuple(os.times()), shutil.disk_usage(scratch).free
    command = " ".join(["python", *sys.orig_argv[1:]]).replace(a.scratch, "SCRATCH")
    record: Json = {
        "pass": a.key, "attempt": attempt, COMMAND: command, "commit": commit,
        CLEAN: not constructed, "sha256 of the protocol": hashes(PROTOCOL)[0],
        INPUTS: [{"path": f, "sha256": sha} for f, sha in files.items()],
        "start": _now(), "end": None, CODE: None, REASON: None, SHOWN: shown}
    used: Json = {
        **_measures(None),
        "the cap": {"address_space_kib": cap},
        "total memory": {"bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")},
        "free storage and the margin after two scratch copies": {
            "free_bytes": free, "margin_bytes": free - 2 * copy},
        "the budget recorded before the pass": work.budget}
    _record(p, x, root, "run", record)
    _record(p, x, root, "resources", used)
    why: Optional[Json] = None
    try:
        if again:
            _regenerate(p, x, root, scratch, constructed)
        else:
            run = Run(p, a.key, root, files)
            _watch(run, constructed)
            _make(p, x, run, work, commit)
    except MemoryError:                          # nothing is printed: the memory is not free yet
        why = {"reason": EXHAUSTED, "omissions": []}
    except BaseException as error:
        if _exhausted(error):
            why = {"reason": EXHAUSTED, "omissions": []}
        else:
            traceback.print_exc()
            why = _told(f"{_kind(error)}: {error}", getattr(error, "omissions", ()), ROOT, scratch)
    record.update({"end": _now(), CODE: 0 if why is None else 1, REASON: why})
    _record(p, x, root, "resources", {**used, **_measures(began)}, again=True)
    _record(p, x, root, "run", record, again=True)
    if why is not None:
        _set_aside(x, root, attempt)
        raise Refused(f"{a.key}: attempt {attempt} failed: {why['reason']}")
    _record(p, x, root, "completion", {
        "pass": a.key, "attempt": attempt, FILES: _listed(root, _files(x))})
    if constructed and back is not None:
        _become(x, Path(back), scratch)


# ── the identity of the inputs (I1) ─────────────────────────────────────────────────────────
def identity_of(root: Path, inputs: Sequence[Json]) -> Json:
    """The check record: every input below `root` against its blob, its size and its published
    sha256, and the chain of the manifests of both T15 sets. Only the manifests are interpreted.
    That the bytes are the registered ones is all it shows; the production verification of T15 is
    cited from its record and not repeated."""
    failures: List[Json] = []
    checked = [i["key"] for i in inputs]
    for i in inputs:
        if not (root / i["path"]).is_file():
            failures.append({"key": i["key"], "kind": "absent"})
            continue
        sha, blob, size = hashes(root / i["path"])
        for kind, holds in (("blob", blob == i["blob"]), ("size", size == i["size"]),
                            ("published sha256", i["published_sha256"] in (None, sha))):
            if not holds:
                failures.append({"key": i["key"], "kind": kind})
    for name in T15_SETS:
        for kind in MEMBERS:
            checked.append(f"{name}: seal {kind}")
            try:
                check_seals(root / RESULTS / "t15" / name, (kind,))
            except MemoryError:
                raise
            except Exception as error:           # whatever a damaged manifest leads to
                said = str(error)
                failures.append({"key": f"{name}/{manifest_name(kind)}", "kind": "seal",
                                 "said": _kind(error) if _private(said) else said})
    return {"what was checked": "blob, size and published sha256 of every registered input, and "
                                "the chain of the four manifests of each T15 set (check_seals)",
            "the keys checked": checked, FAILURES: failures}


def constructed_inputs(folder: Path) -> None:
    """A small file at the path of every input, sealed by the delivered code."""
    for i in load()["inputs"]:
        path = folder / i["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if i["role"] != "manifest":
            path.write_text(f"constructed {i['key']}", encoding="utf-8")
    for name in T15_SETS:
        for kind in MEMBERS:
            seal(folder / RESULTS / "t15" / name, kind)


def _expected(run: Run) -> List[Json]:
    """The registered identities in the repository; anywhere else, those of the constructed files,
    from a second construction. No registered file has one of these."""
    inputs: List[Json] = run.protocol["inputs"]
    if run.root == ROOT:
        return inputs
    with tempfile.TemporaryDirectory(dir=run.root) as folder:
        constructed_inputs(Path(folder))
        found = {i["key"]: hashes(Path(folder) / i["path"]) for i in inputs}
    return [{**i, "blob": found[i["key"]][1], "size": found[i["key"]][2],
             "published_sha256": i["published_sha256"] and found[i["key"]][0]} for i in inputs]


# ── the structural preflight ────────────────────────────────────────────────────────────────
# Of a field of nature 'outcome' the code looks at its presence and at its registered type, and at
# nothing else: no message, no count and no reason is made from its value.
METRICS, UNIT_ARMS, RESULTS_T15 = (f"final/{n}" for n in (
    "metrics.jsonl", "unit_arms.jsonl.gz", "results.json"))
WEDGE, STARTS = "t14/final_wedge.json", "t14/protocol.json"
LINE = "the whole line, an array without keys"
_ABSENT, _BROKEN = object(), object()            # no such key; a container of another type
_MISSING, _THERE, _WRONG = 1, 2, 4               # seen of a field, over all its places in a row

Holds = Callable[[Any], bool]


def _is(kind: type) -> Holds:
    return lambda v: type(v) is kind


def _or_null(of: Holds) -> Holds:
    return lambda v: v is None or of(v)


def _list(of: Holds) -> Holds:
    return lambda v: type(v) is list and all(map(of, v))


def _row(*of: Holds) -> Holds:
    return lambda v: type(v) is list and len(v) == len(of) and all(h(x) for h, x in zip(of, v))


def _digest(v: Any) -> bool:
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


_text, _integer, _dict = _is(str), _is(int), _is(dict)
_state = _list(_row(_text, _list(_text)))
_initial, _step = _row(_text, _state), _row(_text, _state, _text, _state, _list(_text))
#: A test for every type of `stored_fields`. Positions are integers here; `_type_holds` and
#: `_by_position` look them up.
TYPES: Mapping[str, Holds] = {
    "text": _text, "integer": _integer, "boolean": _is(bool), "digest": _digest, "object": _dict,
    "list": _is(list), "list of texts": _list(_text), "list of integers": _list(_integer),
    "list of digests": _list(_digest), "list of objects": _list(_dict),
    "list of triples": _list(lambda v: type(v) is list and len(v) == 3),
    "text or null": _or_null(_text), "integer or null": _or_null(_integer),
    "digest or null": _or_null(_digest), "object or null": _or_null(_dict),
    "list of [end, stage, number of changes]": _list(_row(_integer, _text, _integer)),
    "list [stage, start, evidence, size, sample, episodes]": _row(
        _text, _text, _text, _integer, _integer, _integer),
    "list of texts equal to RUN_COLUMNS": lambda v: v == list(RUN_COLUMNS),
    "list of positions in raw.texts": _list(_integer),
    "list of positions in raw.texts, each a patch in its replay form (joins.D2)": _list(_integer),
    "list of positions in raw.documents, as long as 'patches'": _list(_integer),
    "object (head, events, documents) or null": _or_null(
        lambda v: _dict(v) and {"head", "events", "documents"} <= set(v)),
    "list of [record number, count] per look": _row(_integer, _integer),
    "object with the keys of pomdp/deployment.py::Deployment.to_json, document and lineage as "
    "digests": lambda v: (_dict(v) and set(v) == set(_DEPLOYMENT_KEYS)
                          and _digest(v["document"]) and _digest(v["lineage"])),
    "object for an event, digest for the record of the look": lambda v: _dict(v) or _digest(v),
    "['initial', state] or ['step', pre, call, post, symbols]": lambda v: (
        _initial(v) and v[0] == "initial" or _step(v) and v[0] == "step")}


def _at(value: Any, *path: str) -> Any:
    """What stands there, or None."""
    for name in path:
        value = value.get(name) if isinstance(value, dict) else None
    return value


def _items(value: Any, *path: str) -> List[Any]:
    found = _at(value, *path)
    return found if isinstance(found, list) else []


def _values(value: Any, path: Sequence[str]) -> Iterator[Any]:
    """Every value of a field: `name[]` stands for the items of a list, `name{id}` for the values of
    an object. A body that is a digest has no fields, and a unit under an arm has a look."""
    if not path:
        yield value
        return
    name = path[0].rstrip("[]").removesuffix("{id}")
    if not isinstance(value, dict) or name not in value:
        yield _ABSENT if isinstance(value, dict) else _BROKEN
        return
    found, marks = [value[name]], path[0][len(name):]
    for kind in [dict] if marks == "{id}" else [list] * (len(marks) // 2):
        if not all(type(v) is kind for v in found):
            yield _BROKEN
            return
        found = [x for v in found for x in (v.values() if isinstance(v, dict) else v)]
    if path[0] == "looks[]" and not found:
        yield _ABSENT
    for v in found:
        if not (path[0] == "bodies[]" and path[1:] and isinstance(v, str)):
            yield from _values(v, path[1:])


def _type_holds(kind: str, value: Any, root: Any) -> bool:
    if not TYPES[kind](value):
        return False
    if not kind.startswith("list of positions in raw.texts"):
        return True
    texts = _items(root, "raw", "texts")
    return all(0 <= i < len(texts) and ("patch" not in kind or _patch(texts[i])) for i in value)


def _patch(text: Any) -> bool:
    """Whether the text is the JSON of a list of operations. None is read."""
    try:
        operations = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return False
    return bool(operations) and _list(_dict)(operations)


def _unexplained(name: str, root: Any) -> bool:
    """Whether a structural field has a null or an empty list where its writer, by the row, gives a
    value. Of an outcome field a null is never compared with another field."""
    if name in ("receipt.previous_receipt", "bodies[]"):
        receipt = _at(root, "receipt")
        return _at(receipt, "sequence") not in (1, None) and (
            _at(root, "bodies") == [] if name == "bodies[]" else
            isinstance(receipt, dict) and receipt.get("previous_receipt", "") is None)
    if name in ("bodies[].refers", "bodies[].head", "bodies[].entry", "bodies[].id_map"):
        key = name.removeprefix("bodies[].")
        return any(b.get(key, "") is None and (b.get("kind") == "change") == (key != "refers")
                   for b in _items(root, "bodies") if isinstance(b, dict))
    return False


#: The keys that only one form of the details of a change has.
_TELLS = {"tested": {"ledger", "entries", "groups_needed", "equivalent"},
          "forced": {"before", "after", "explains"}}


def _details(body: Any, form: str) -> int:
    """What is seen of `details of a <form>: <keys>` in one body. The form of a change is told by
    the keys that stand there, since 'category' is an outcome. With no such key it lacks both."""
    what, _, listed = form.partition(": ")
    if _at(body, "kind") != what.split()[-1]:
        return 0
    details = body.get("details")
    if not isinstance(details, dict):
        return _WRONG if "details" in body else _MISSING
    forms = {x for x, keys in _TELLS.items() if keys & set(details)}
    if body["kind"] == "change" and forms and what.split()[0] not in forms:
        return 0
    seen = 0
    for name, _, inner in re.findall(r"(\w+)(\[\] \(([^)]*)\))?", listed):
        seen |= _THERE if name in details else _MISSING
        if name in details and inner:
            if not _list(_dict)(details[name]):
                seen |= _WRONG
            elif not all(set(inner.split(", ")) <= set(x) for x in details[name]):
                seen |= _MISSING
    return seen


def _seen(field: Json, root: Any) -> int:
    """What is seen of a stored field in one row. 0: nothing is due, which counts as there."""
    name, _, form = field["field"].partition(" of a ")
    if form:
        return functools.reduce(
            operator.or_, (_details(b, form) for b in _items(root, "bodies")), 0)
    seen = _WRONG if field["nature"] == "structural" and _unexplained(name, root) else 0
    for value in [root] if name == LINE else _values(root, name.split(".")):
        if value is _ABSENT:
            seen |= _MISSING
        else:
            holds = value is not _BROKEN and _type_holds(field["type"], value, root)
            seen |= _THERE if holds else _WRONG
    return seen


def _permitted(writer: str) -> bool:
    """Whether the writer leaves the key out in some rows of the population. The one absence that
    `stored_fields` names is of a rule 'which arm S does not use', in fields of arm S alone."""
    return "absent only" in writer and "which arm S does not use" not in writer


class Census:
    """The expected keys of a population, and what was found of each."""

    def __init__(self, p: Json, name: str, keys: Sequence[Any], *once: str) -> None:
        self.p, self.name, self.keys, self.known = p, name, list(keys), set(keys)
        self.first = p["coverage"]["first_file"][name]
        self.once = (self.first, *once)          # the files with one row for each key
        self.fields = [(x["file"], f) for x in p["stored_fields"] if x["deliverable"] == name
                       and x["checked_by"] == "preflight" for f in x["fields"]]
        self.rows: Counter[Tuple[Any, str]] = Counter()
        self.seen: Counter[Tuple[Any, int]] = Counter()      # (key, number of the field) -> bits
        self.lost: Set[Any] = set()
        self.twice: Set[Any] = set()

    def add(self, key: Any, file: str, root: Any) -> None:
        self.rows[key, file] += 1
        for n, (of, field) in enumerate(self.fields):
            if of == file:
                self.seen[key, n] |= _seen(field, root)

    def _of_the_row(self, key: Any) -> Optional[str]:
        found = [self.rows[key, f] for f in self.once]
        return ("row absent" if not found[0] else
                "row twice" if max(found) > 1 or key in self.twice else
                "join missing" if not min(found) or key in self.lost else None)

    def report(self) -> Tuple[Json, List[Json]]:
        """Its entry in 'populations', and the entries of its fields."""
        order = self.p["coverage"]["order"]
        needs = list(dict.fromkeys([
            *(f["requirement"] for f in self.p["deliverables"][self.name]["fields"]),
            *(r for _, f in self.fields for r in f["needed_for"])]))
        rows = {k: self._of_the_row(k) for k in self.keys}
        there = [k for k in self.keys if rows[k] is None]
        found: Dict[Any, List[Tuple[int, int]]] = {k: [] for k in there}
        fields = []
        for n, (file, field) in enumerate(self.fields):
            seen = {k: self.seen[k, n] for k in there}
            missing = [k for k in there if seen[k] & _MISSING]
            wrong = {k for k in there if seen[k] & _WRONG}
            gap = (None if not missing else
                   "G2" if all(s == _MISSING for s in seen.values()) else
                   "G3" if _permitted(field["writer"]) else None)
            for k in missing:
                found[k].append((order.index(gap or "field absent against the writer"), n))
            for k in wrong:
                found[k].append((order.index("wrong type"), n))
            fields.append({"deliverable": self.name, "file": file, "field": field["field"],
                           "present": len(there) - len(missing),
                           "type_holds": len(there) - len(wrong | set(missing)), "gap": gap})
        omissions, usable = [], dict.fromkeys(needs, 0)
        for k in self.keys:
            for need in needs:
                own = [x for x in found.get(k, ()) if need in self.fields[x[1]][1]["needed_for"]]
                reason = rows[k] or (order[min(own)[0]] if own else None)
                if reason is None:
                    usable[need] += 1
                else:
                    omissions.append({
                        "key": list(k), "requirement": need, "reason": reason,
                        "field": None if rows[k] else self.fields[min(own)[1]][1]["field"]})
        return {"population": self.name, "parent": self.p["populations"][self.name]["parent"],
                "original": len(self.keys), "observed": len(there),
                "usable": usable if self.fields else {}, "omissions": omissions}, fields


def _whole(run: Run, file: str) -> Any:
    """The value of a file that holds one."""
    path = run.read(_path(run, file))
    try:
        return json.loads(path.read_bytes(), parse_constant=_constant)
    except (Refused, ValueError, RecursionError):
        raise Refused(f"{file}: not valid JSON") from None


def _lines(run: Run, file: str) -> Iterator[Any]:
    """The rows of a file, one in memory."""
    path = run.read(_path(run, file))
    try:
        yield from Rows(path.parent, path.name.removesuffix(".gz"))
    except (Refused, MemoryError):
        raise
    except Exception:                            # its text can quote the file
        raise Refused(f"{file}: not whole lines of valid JSON") from None


def _path(run: Run, file: str) -> str:
    found = [str(i["path"]) for i in run.protocol["inputs"] if i["key"] == file]
    require(bool(found), f"{file}: not an input")
    return found[0]


def _unit_arm(row: Any) -> Optional[Tuple[int, str]]:
    unit, arm = _at(row, "unit"), _at(row, "arm")
    return (unit, arm) if _integer(unit) and _text(arm) else None


def _unit_of(c: Census, keys: Sequence[Any], unit: Json, protocol: Json, file: str) -> None:
    """Add what the protocol of a T15 set says of a unit: its entry and its start."""
    start, arms = _at(unit, "start"), _at(unit, "arms")
    listed = _at(protocol, "starts", start) if _text(start) else None
    for key in keys:
        c.add(key, file, {**protocol, "units": [unit], "starts": {"": listed or {}}})
        if listed is None or isinstance(arms, list) and key[1] not in arms:
            c.lost.add(key)


def _ends(row: Any) -> Optional[List[int]]:
    """The ends of the looks, when they can be compared."""
    ends = [_at(x, "end") for x in _items(row, "looks")]
    return ends if ends and all(map(_integer, ends)) else None


def _final(run: Run, other: Counter[str]) -> Tuple[Census, Census]:
    """D1 in the files of P5a and O8, and the parent keys of D8 in those of P5a."""
    p, file = run.protocol, "final/protocol.json"
    rule, protocol = p["populations"]["D1"], _whole(run, file)
    units = [u for u in _items(protocol, "units") if _text(_at(u, "start"))
             and _at(protocol, "starts", u["start"], "stratum") == "E"]
    keys = [(_at(u, "unit"), a) for u in units for a in rule["arms"]]
    require(all(_integer(k[0]) for k in keys) and len(set(keys)) == len(keys) == rule["expected"]
            and len({u["start"] for u in units}) == rule["starts"],
            "D1: the protocol of the set does not give the registered number of keys and starts")
    one = Census(p, "D1", keys, UNIT_ARMS, file)
    eight = Census(p, "D8", [k for k in keys if k[1] in p["populations"]["D8"]["arms"]])
    other[file] = len(_items(protocol, "units")) - len(units)
    for n, u in enumerate(units):                # its keys stand together, in this order
        _unit_of(one, keys[n * len(rule["arms"]):][:len(rule["arms"])], u, protocol, file)
    eight.lost |= one.lost & eight.known
    ends: Dict[Any, Optional[List[int]]] = {}
    for name in (METRICS, UNIT_ARMS):
        other[name] = 0
        for row in _lines(run, name):
            at = _unit_arm(row)
            if at not in one.known:
                other[name] += 1
                continue
            one.add(at, name, row)
            if name == METRICS:
                ends[at] = _ends(row)
                continue
            if at in eight.known:
                eight.add(at, name, row)
            here, there = _ends(row), ends.get(at)
            if here is not None and there is not None and here != there:
                one.lost.add(at)
    arms, other[RESULTS_T15] = Counter[str](), 0
    for row in _items(_whole(run, RESULTS_T15), "recovery"):
        if _at(row, "stratum") != "E" or _at(row, "arm") not in rule["arms"]:
            other[RESULTS_T15] += 1
            continue
        arms[row["arm"]] += 1
        for key in (k for k in keys if k[1] == row["arm"]):
            one.add(key, RESULTS_T15, {"recovery": [row]})
    for key in keys:                             # an arm without a row lacks its fields
        if not arms[key[1]]:
            one.add(key, RESULTS_T15, {"recovery": [{}]})
        elif arms[key[1]] > 1:
            one.twice.add(key)
    return one, eight


def _by_position(raw: Any, run: Json) -> bool:
    """Whether the patches, the documents and the steps of a run are found by position."""
    patches, documents, steps = (run.get(n) for n in ("patches", "documents", "steps"))
    for at, table in ((patches, "texts"), (documents, "documents")):
        if at and _list(_integer)(at) and not all(0 <= i < len(_items(raw, table)) for i in at):
            return False
    return len({len(x) for x in (patches, documents, steps) if isinstance(x, list)}) < 2


def _t14(run: Run, other: Counter[str]) -> Tuple[Census, Census]:
    """D2, and the parent keys of D3, in the files of P1."""
    p = run.protocol
    rule = p["populations"]["D2"]
    two = Census(p, "D2", [(i, s, a) for i in rule["injections"] for s in rule["streams"]
                           for a in rule["arms"]], STARTS)
    three = Census(p, "D3", [k[:2] for k in two.keys if k[2] == "S"], STARTS)
    data = _whole(run, WEDGE)
    raw = _at(data, "raw")
    columns, rows, other[WEDGE] = _items(raw, "run columns"), _items(raw, "rows"), 0
    for values in _items(raw, "runs"):
        own = (dict(zip(columns, values)) if _list(_text)(columns) and isinstance(values, list)
               else {})
        n, arm = own.get("row"), own.get("arm")
        row = rows[n] if isinstance(n, int) and 0 <= n < len(rows) else None
        if not isinstance(row, list) or len(row) < 5 or row[0] != STAGES[1]:
            row = [None] * 5                     # a row of no key
        key = (str(row[1]), row[4] if _integer(row[4]) else None, str(arm))
        if key not in two.known:
            other[WEDGE] += 1
            continue
        small = {**{k: data[k] for k in ("format", "set") if k in data},
                 "raw": {**raw, "rows": [row], "runs": [own]}}
        for c, at in ((two, key), *(((three, key[:2]),) if arm == "S" else ())):
            c.add(at, WEDGE, small)
            if row[2] != f"stream {row[4]}" or not _by_position(raw, own):
                c.lost.add(at)
    other[STARTS] = 0
    for x in _items(_whole(run, STARTS), "starts", "A"):
        mine = [(c, k) for c in (two, three) for k in c.keys if k[0] == _at(x, "id")]
        other[STARTS] += not mine
        for c, k in mine:
            c.add(k, STARTS, {"starts": {"A": [x]}})
    return two, three


def _validation(run: Run, other: Counter[str]) -> Census:
    """D4 in the files of P4a. Every look names the deployment that is in force after it, a failed
    one too, so that the join by sequence asks of no look whether it failed."""
    p, rule = run.protocol, run.protocol["populations"]["D4"]
    names = [f"validation/{n}" for n in ("protocol.json", *(f"{x}.jsonl.gz" for x in (
        "unit_arms", "deployments", "texts", "records")))]
    file, unit_arms, deployments, texts, records = names
    c = Census(p, "D4", [(u, a) for u in rule["units"] for a in rule["arms"]], file)
    other.update(dict.fromkeys(names, 0))
    protocol = _whole(run, file)
    digests: Dict[Any, Set[Any]] = {k: {_at(protocol, "true")} for k in c.keys}
    numbers: Dict[Any, Set[int]] = {k: set() for k in c.keys}
    after: Dict[Any, List[Any]] = {k: [] for k in c.keys}
    made: Dict[Any, List[Any]] = {k: [] for k in c.keys}
    for u in _items(protocol, "units"):
        mine = [k for k in c.keys if _integer(_at(u, "unit")) and k[0] == u["unit"]]
        other[file] += not mine
        _unit_of(c, mine, u, protocol, file)
        for k in mine if _text(_at(u, "start")) else ():
            digests[k].add(_at(protocol, "starts", u["start"], "document"))
    for name in (unit_arms, deployments):
        for row in _lines(run, name):
            at = _unit_arm(row)
            if at not in c.known:
                other[name] += 1
                continue
            c.add(at, name, row)
            if name == unit_arms:
                windows, looks = _items(row, "evidence"), _items(row, "looks")
                after[at] = [_at(x, "sequence") for x in looks]
                numbers[at] |= {x[0] for w in windows if isinstance(w, list) for x in w
                                if _row(_integer, _integer)(x)}
                if len(windows) != len(looks) and isinstance(_at(row, "evidence"), list):
                    c.lost.add(at)
            else:
                made[at].append(_at(row, "receipt", "sequence"))
                digests[at] |= {_at(row, "record", x) for x in ("document", "lineage")}
    times: Counter[str] = Counter()
    for row in _lines(run, texts):
        digest = _at(row, "digest")
        mine = [k for k in c.keys if _text(digest) and digest in digests[k]]
        other[texts] += not mine
        for k in mine:
            c.add(k, texts, row)
        times[digest if mine else ""] += 1
    lines = 0
    for lines, row in enumerate(_lines(run, records), 1):
        mine = [k for k in c.keys if lines - 1 in numbers[k]]
        other[records] += not mine
        for k in mine:
            c.add(k, records, row)
    for k in c.keys:
        due, named = {d for d in digests[k] if _text(d)}, list(filter(_integer, made[k]))
        if len(set(named)) < len(named) or any(times[d] > 1 for d in due):
            c.twice.add(k)
        if (not made[k] or not all(times[d] for d in due)
                or not all(0 <= n < lines for n in numbers[k])
                or all(map(_integer, after[k])) and len(named) == len(made[k])
                and {1, *after[k]} != set(named)):
            c.lost.add(k)
    return c


def preflight_of(run: Run) -> Json:
    """The body of schema.json. Whatever else goes wrong is told by its type and its place in this
    code alone, since the text of an exception can quote a value."""
    other: Counter[str] = Counter()
    try:
        one, eight = _final(run, other)
        two, three = _t14(run, other)
        reports = [c.report() for c in (one, two, three, _validation(run, other), eight)]
    except (Refused, MemoryError):
        raise
    except Exception as error:
        place = [f.lineno for f in traceback.extract_tb(error.__traceback__)
                 if f.filename == __file__][-1]
        raise Failed(f"preflight: {_kind(error)} at line {place}") from None
    return {"populations": [r for r, _ in reports], "fields": [f for _, x in reports for f in x],
            "unexpected_rows": [{"file": i["key"], "count": other[i["key"]]}
                                for i in run.protocol["inputs"] if i["key"] in other]}


def constructed_set() -> Json:
    """A value for every file of the preflight, by its key: one, or the list of its lines. They are
    written here by hand, with the registered number of keys and some rows outside them."""
    p = load()
    one, two, four = (p["populations"][d] for d in ("D1", "D2", "D4"))
    a, b, c, true = (x * 64 for x in "abcd")
    state = [["at", ["A", "x"]]]
    units = [{"unit": n, "start": f"s{n % one['starts']}", "stream": n, "arms": one["arms"]}
             for n in range(one["factors"]["units"])]
    final = {"format": "constructed", "set": "final", "looks": [20, 40],
             "units": [*units, {"unit": 740, "start": "n", "stream": 0, "arms": ["S1"]}],
             "starts": {**{u["start"]: {"stratum": "E"} for u in units}, "n": {"stratum": "N"}}}
    keys = [(u["unit"], u["start"], u["stream"], arm) for u in units for arm in one["arms"]]
    keys.append((740, "n", 0, "S1"))
    looks: List[Json] = [{"end": 20, "failed": "no", "stage": "fit"},
                         {"end": 40, "failed": None, "stage": None}]
    metrics = [{"unit": u, "arm": arm, "start": s, "stream": n, "complete": True,
                "looks": [{"end": 20, "recovered": False}, {"end": 40, "recovered": True}],
                "recovered": True, "first_recovery": 40, "follow_up": 0, "at_risk": False,
                "relapses": [], "failed_looks": 1, "event_looks": 0,
                "failed_decisions": [[20, "fit", 1]]} for u, s, n, arm in keys]
    table = {"units": 740, "recovered at the horizon": 740, "recovered at some look": 740,
             "first recovery": [40], "follow-up": [0], "at risk": 0, "relapsed": 0,
             "looks of relapses": []}
    step = {"proposers": ["sweep"], "pool": 3, "preference": "one", "tied": 2, "one class": False,
            "applied": 0, "group": [0, 1]}
    run = {"patches": [0], "documents": [0], "steps": [step], "rounds": [], "end": "no candidate",
           "flagged at the end": False, "incomplete": None, "said": 0}
    rows = [[stage, i, f"stream {s}", 20, s, 20] for stage in STAGES[1:3] for i in two["injections"]
            for s in two["streams"]]
    wedge = {"format": "constructed", "set": "a", "evaluation": {}, "raw": {
        "rows": rows, "run columns": list(RUN_COLUMNS), "documents": [a],
        "texts": ['[{"op":"one"}]', '[{"op":"two"}]'],
        "runs": [[{**run, "row": n, "arm": arm}[x] for x in RUN_COLUMNS]
                 for n in range(len(rows)) for arm in (*two["arms"], "L")]}}
    event = {"previous_deployment": a, "previous_root": a, "number": 0, "kind": "change", "look": 1,
             "boundary": 0, "refers": None, "status": None, "category": "T",
             "operations": [{"op": "one"}], "head": "h", "entry": "e", "id_map": {}, "names": [],
             "labels": []}
    tested = {"ledger": a, "groups_needed": [], "tied": [], "document": b, "entries": [
        {"weight": "1/3", "start": 0, "source": "sweep", "slot": None, "log_ratio": "3.0"}],
        "equivalent": [{"operations": "[]", "document": b, "qualifies": True, "planning": None}]}
    forced = {"before": 2, "after": 0, "explains": [], "tied": [], "document": b}
    taken = {"document": a, "before": b, "status_before": "permanent", "warranted_by": [],
             "explained_by_rest": True}
    later: Json = {"head": None, "entry": None, "id_map": None, "operations": []}
    bodies = [{**event, "details": tested},
              {**event, "number": 1, "category": "F1", "labels": [["p", "x", "y"]],
               "details": forced},
              {**event, **later, "number": 2, "kind": "withdrawal", "refers": 1, "category": "W",
               "details": taken},
              {**event, **later, "number": 3, "kind": "status", "refers": 0, "category": None,
               "status": "permanent", "details": {}}, c]
    record = {**dict.fromkeys(_DEPLOYMENT_KEYS, c), "parent": None, "document": a, "lineage": c}
    deployments = [{"unit": u, "arm": "S1", "record": record, "bodies": bodies if n > 1 else [],
                    "receipt": {"sequence": n, "previous_receipt": a if n > 1 else None,
                                "previous_root": a, "root": b, "events": [], "deployment": c}}
                   for u in (34, *four["units"]) for n in (1, 2)]
    decided = {"head": a, "events": [], "documents": []}
    arms = [{"unit": u, "arm": "S1", "evidence": [[[0, 2], [1, 3]], [[1, 1]]], "looks": [
        {**looks[0], "status": "consistent", "sequence": 1, "decided": decided},
        {**looks[1], "status": "consistent", "sequence": 2, "decided": None}]}
        for u in (34, *four["units"])]
    return {
        "final/protocol.json": final, METRICS: metrics,
        UNIT_ARMS: [{"unit": u, "arm": arm, "looks": looks} for u, _, _, arm in keys],
        RESULTS_T15: {"recovery": [{"arm": arm, "stratum": s, **table}
                                   for arm in one["arms"] for s in "EN"]},
        WEDGE: wedge, STARTS: {"starts": {"A": [
            {"id": i, "role": "R", "sha256": a} for i in ("true", *two["injections"])]}},
        "validation/protocol.json": {
            "format": "constructed", "set": "validation", "looks": [20, 40], "true": true,
            "units": [{"unit": u, "start": "s", "stream": u, "arms": ["S1"]}
                      for u in (34, *four["units"])],
            "starts": {"s": {"stratum": "E", "document": a}}},
        "validation/unit_arms.jsonl.gz": arms, "validation/deployments.jsonl.gz": deployments,
        "validation/texts.jsonl.gz": [{"digest": d, "text": {}} for d in (a, b, c, true)],
        "validation/records.jsonl.gz": [["initial", state], ["step", state, "go", state, ["s"]],
                                        ["initial", state]]}


def write_constructed(folder: Path, files: Optional[Json] = None) -> None:
    files = files or constructed_set()
    for i in load()["inputs"]:
        value = files.get(i["key"])
        if value is not None:
            rows = value if isinstance(value, list) else [value]
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            (folder / i["path"]).parent.mkdir(parents=True, exist_ok=True)
            (folder / i["path"]).write_bytes(
                gzip.compress(data, mtime=0) if i["path"].endswith(".gz") else data)


WORKS: Mapping[str, Work] = {
    "identity": Work(lambda run: identity_of(run.root, _expected(run)), constructed_inputs,
                     "ten minutes"),
    "preflight": Work(preflight_of, write_constructed, "thirty minutes")}

if __name__ == "__main__":
    main(WORKS, __file__)
