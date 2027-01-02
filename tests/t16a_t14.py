"""T16A, deliverables D2 and D3: the trajectories of T14's stored runs, and the trace of a correct
repair that was lost (ADR T16A, 2.5 A1 and A2 at tier T0, amendment M1; `protocol.json`,
`definitions.D2`, `selection_D3`, `deliverables.D2` and `deliverables.D3`).

    python -B -m tests.t16a_t14 d2 --scratch <folder>
    python -B -m tests.t16a_t14 d3 --scratch <folder>

A count with its denominator, inside one arm: no difference between arms is computed. The document
after every applied patch is made again from the stored patches. The true document, a privileged
input, serves the family comparison and nothing else. A pass ends without a result when a key is not
whole, when a stored value is not reproduced, or when a verified count is not the registered one;
what is raised names the check and the keys. A difference from the figures of [G] is a result.
"""
from __future__ import annotations

import functools
import json
import re
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pomdp.candidates import written_elements
from pomdp.generation import accept, canonical_key
from pomdp.hybrid_r1 import (
    INCOMPLETE, NO_REPAIR, NOTHING_BETTER, PATCH_LIMIT, ROUNDS_USED, TESTS_QUIET)
from pomdp.patch import (
    LOAD_STAMP, AddCase, AddParameter, Applied, Lineage, PatchStamp, SetDistribution, SplitCase,
    _step, _Work, apply, commit, open_lineage, operation_from_json)
from shared.skill_ir import Bernoulli, Deterministic
from tests import t13_eval as E
from tests import t16a_inputs as I
from tests.t12_corpus import base_document
from tests.t13_runs import door_injections
from tests.t14_runs import LLM_ARMS, S_ARM, STAGES
from tests.t16a_inputs import Failed, Json, Run, Work, require

NA = "n/a"
#: The ends of a T14 run, in the order of `ENDS` of the search; revision 1 offers the six names only.
ENDS = (INCOMPLETE, PATCH_LIMIT, NOTHING_BETTER, NO_REPAIR, TESTS_QUIET, ROUNDS_USED)
EQUIVALENT, OTHER, NO_PATCH = "equivalent", "not equivalent", "no applied patch"
AT_END = {True: "equivalent at the end", False: "not equivalent at the end"}
ONE_LABEL, TYING, NO_COST = "one_label_conversion", "parameter_tying", "tying_at_no_cost"
#: `definitions.D2.limits`: the patches and the rounds that a run of the arm may have.
LIMITS: Mapping[str, Tuple[int, int]] = {"S": (12, 0), "LS": (3, 3), "H": (12, 3)}
Key = Tuple[Any, ...]
#: The statements of a check, each with the key it is about.
Held = List[Tuple[Key, bool]]


# ── one run: the documents after its patches ────────────────────────────────────────────────
@functools.lru_cache(maxsize=None)
def start_of(injection: str) -> str:
    """The injected start document, as its canonical text."""
    return canonical_key(next(x.document for x in door_injections("wedge")
                              if x.start.id == injection))


@functools.lru_cache(maxsize=None)
def equivalent(text: str) -> bool:
    """The family status of a document. Nothing else here reads the true document."""
    return E.compare_families(base_document("wedge"), json.loads(text)).family


def _cases(document: Json, live: Mapping[str, Sequence[str]]) -> Dict[str, Json]:
    """The cases of every decision list by their ids."""
    return {name: case for node, cases in E._case_lists(document).items()
            for name, case in zip(live[node], cases, strict=True)}


def _parameter(probability: Any) -> Any:
    return probability.get("parameter") if isinstance(probability, dict) else None


def derived_kinds(start: str, before: Lineage, applied: Applied, after: Lineage) -> List[str]:
    """The derived kinds of `operation_kinds.derived` that hold for a patch. Its operations are
    made one by one, as `pomdp.patch` makes them, since the first asks for the distribution of a
    case just before an operation."""
    work, document = _Work(before, applied.entry), after.document()
    added = {op.name for op in applied.operations if isinstance(op, AddParameter)}
    named = {name: _parameter(case["distribution"].get("bernoulli", {}).get("p"))
             for name, case in _cases(document, dict(after.live)).items()}
    priors = {_parameter(x["p"]) for x in document["problem"].get("hidden_prior") or ()}
    conversion = tying = False
    for i, op in enumerate(applied.operations):
        own = ""
        if isinstance(op, SetDistribution):
            own = work.resolve(i, op.case)
            old = _cases(work.doc, work.live)[own]["distribution"]
            conversion |= isinstance(op.distribution, Deterministic) and "bernoulli" in old
        _step(work, i, op)
        if isinstance(op, (SplitCase, SetDistribution, AddCase)) and isinstance(
                op.distribution, Bernoulli):
            name = op.distribution.p
            tying |= isinstance(name, str) and name not in added and (name in priors or any(
                p == name for case, p in named.items() if case != (own or work.created[i])))

    def elements(text: str) -> Any:
        return written_elements(accept(json.loads(text), LOAD_STAMP)[0])
    free = tying and elements(after.text) <= elements(before.text) | elements(start)
    return [name for name, holds in ((ONE_LABEL, conversion), (TYING, tying), (NO_COST, free))
            if holds]


@functools.lru_cache(maxsize=None)
def after(start: str, patches: Tuple[str, ...]) -> Tuple[Lineage, Tuple[str, ...]]:
    """The lineage after stored patches, as `tests/t13_eval.py::rebuild` makes it, and the derived
    kinds of the last patch."""
    if not patches:
        return open_lineage(json.loads(start)), ()
    before, _ = after(start, patches[:-1])
    text = re.sub(r"@(\d+)\.", lambda m: f"{before.entries[int(m[1])].id}.", patches[-1])
    applied = apply(before, [operation_from_json(x) for x in json.loads(text)])
    made = commit(before, applied, PatchStamp("replay", "tests.t16a_t14"))
    return made, tuple(derived_kinds(start, before, applied, made))


def history(start: str, patches: Sequence[str]) -> List[Json]:
    """The start and every applied patch: the digest and the status of the document, the change of
    status with it, and the operations, the group of kinds and the derived kinds of the patch."""
    steps: List[Json] = []
    for n in range(len(patches) + 1):
        lineage, derived = after(start, tuple(patches[:n]))
        status = equivalent(lineage.text)
        was = steps[-1]["status"] if steps else status
        operations = json.loads(patches[n - 1]) if n else []
        steps.append({
            "digest": E.digest(lineage.document()), "status": status, "operations": operations,
            "change": None if status == was else "gain" if status else "loss",
            "group": [x["op"] for x in operations], "derived kinds": list(derived)})
    return steps


def run_fields(steps: Sequence[Json]) -> Json:
    """What the statuses of a run say, by `definitions.D2`."""
    status = [x["status"] for x in steps]
    gains, losses = ([n for n, x in enumerate(steps) if x["change"] == c] for c in ("gain", "loss"))
    first = status.index(True) if True in status else None
    return {
        "start_status": status[0], "status_after_every_patch": status[1:],
        "end_status": status[-1], "first_status": status[1] if len(status) > 1 else NA,
        "first_acquisition": NA if first is None else first, "number_of_losses": len(losses),
        "number_of_gains": len(gains),
        "returned_after_a_loss": gains[-1:] > losses[:1] if losses else NA,
        "further_edits": NA if first is None else len(status) - 1 - first}


def endpoint_loss(row: Json) -> bool:
    return row["first_status"] is True and not row["end_status"]


def endpoint_gain(row: Json) -> bool:
    return row["first_status"] is False and bool(row["end_status"])


# ── the stored runs ─────────────────────────────────────────────────────────────────────────
def _coverage(run: Run, name: str) -> Json:
    """The coverage of the population, when it is whole and that of the preflight report."""
    found = next(c for c in I._t14(run, Counter()) if c.name == name).report()[0]
    told = [x for x in I.opened(run.read(I.HOLDS["preflight"]))["body"]["populations"]
            if x["population"] == name]
    if found["omissions"] or told != [found]:
        raise Failed(f"{name}: the coverage is not whole, or not that of the preflight report",
                     found["omissions"])
    return {x: found[x] for x in ("original", "observed", "usable", "omissions")}


def _stored(run: Run, name: str, arms: Sequence[str]) -> Dict[Key, Json]:
    """The stored runs of these arms, in the order of the population, with their tables read out and
    their histories made again."""
    p = run.protocol
    rule, raw = p["populations"]["D2"], I._whole(run, I.WEDGE)["raw"]
    texts, documents, columns = raw["texts"], raw["documents"], raw["run columns"]
    found: Dict[Key, Json] = {}
    for values in raw["runs"]:
        require(isinstance(values, list) and len(values) == len(columns),
                f"{name}: a malformed row among the runs")
        own = dict(zip(columns, values))
        require(type(own["row"]) is int and 0 <= own["row"] < len(raw["rows"]),
                f"{name}: a run whose row is no position in raw.rows")
        stage, injection, _, _, stream, _ = raw["rows"][own["row"]]
        if stage != STAGES[1] or injection not in rule["injections"]:
            continue
        require(own["arm"] in (S_ARM, *LLM_ARMS), f"{name}: an unknown arm among the runs")
        if own["arm"] in arms:
            require((injection, stream, own["arm"]) not in found, f"{name}: a run found twice")
            require(own["end"] in ENDS, f"{name}: an unknown end of a run")
            found[injection, stream, own["arm"]] = {
                **own, "patches": [texts[x] for x in own["patches"]],
                "documents": [documents[x] for x in own["documents"]]}
    ordered = {k: found[k] for k in ((i, s, a) for i in rule["injections"]
                                     for s in rule["streams"] for a in arms)}
    unknown = [{"key": [*key, n]} for key, x in ordered.items() for n, t in enumerate(
        x["patches"], 1) if any(op.get("op") not in p["operation_kinds"]["closed_list"]
                                for op in json.loads(t))]
    if unknown:
        raise Failed(f"{name}: an operation outside the closed list", unknown)
    for key, x in ordered.items():
        try:
            x["history"] = history(start_of(key[0]), x["patches"])
        except ValueError as error:
            raise Failed(f"{name}: a history that cannot be made again: {type(error).__name__}",
                         [{"key": list(key)}]) from None
    return ordered


def _listed(run: Run) -> Dict[str, str]:
    return {x["id"]: x["sha256"] for x in I._whole(run, I.STARTS)["starts"]["A"]}


def _checks(p: Json, name: str, outcomes: Sequence[Held]) -> List[Json]:
    """The entries of `checks`, when everything holds."""
    made, bad = [], []
    for check, held in zip(p["deliverables"][name]["checks"], outcomes, strict=True):
        made.append({"check": check, "compared": len(held), "failed": 0})
        bad += [{"check": check, "key": list(key)} for key, holds in held if not holds]
    if bad:
        raise Failed(f"{name}: what does not hold: " + "; ".join(
            dict.fromkeys(x["check"] for x in bad)), bad)
    return made


def _told(name: str, compute: Callable[[Run], Json], run: Run) -> Json:
    """The body. Whatever else goes wrong is told by its type and its place in this code alone: the
    text of an exception can quote a value."""
    try:
        return compute(run)
    except (I.Refused, MemoryError):
        raise
    except Exception as error:
        place = [f.lineno for f in traceback.extract_tb(error.__traceback__)
                 if f.filename == __file__][-1]
        raise Failed(f"{name}: {type(error).__name__} at line {place}") from None


# ── D2: what an arm adds up to ──────────────────────────────────────────────────────────────
def arm_row(p: Json, arm: str, rows: Sequence[Json]) -> Json:
    """The identity of the arm under both conventions, and its counts beside the registered ones."""
    first = sum(r["first_status"] is True for r in rows)
    apart = sum(r["first_status"] == NA and r["start_status"] for r in rows)
    lost, gained = sum(map(endpoint_loss, rows)), sum(map(endpoint_gain, rows))
    end = sum(r["end_status"] for r in rows)
    computed = dict(zip(p["reconciliation"]["G"]["quantity"], (first, end, lost, gained)))
    pairs = [("verified count: end-equivalent", end, p["reconciliation"]["T14"]["values"][arm])]
    pairs += [(f"[G]: {name}", value, figure) for (name, value), figure in zip(
        computed.items(), p["reconciliation"]["G"]["values"][arm], strict=True)]
    return {"arm": arm, "identity": {
        convention: {"first-equivalent": a, "endpoint losses": lost, "endpoint gains": gained,
                     "equivalent runs with no applied patch": b, "end-equivalent": end,
                     "holds": a - lost + gained + b == end}
        for convention, a, b in (("after the first applied patch", first, apart),
                                 ("first model = start", first + apart, 0))},
        "reconciliation": [{"quantity": name, "computed": a, "registered": b, "equal": a == b}
                           for name, a, b in pairs]}


def coverage_cells(p: Json, over: str, coverage: Json) -> List[Json]:
    reasons = Counter(o["reason"] for o in coverage["omissions"])
    return [{"column": column, "over": over, "value": value, "denominator": coverage["original"]}
            for column, value in (
        ("original", coverage["original"]), ("observed", coverage["observed"]),
        *((f"usable: {name}", n) for name, n in coverage["usable"].items()),
        *((f"omissions: {reason}", reasons[reason]) for reason in p["coverage"]["order"]))]


def joined(names: Sequence[str]) -> str:
    return " + ".join(names) or "none"


def tables_d2(p: Json, rows: Sequence[Json], patches: Sequence[Json], arms: Sequence[Json],
              coverage: Json) -> Json:
    """The cells of T2.1 to T2.8. `patches`: every applied patch of `rows`, with its arm, whether it
    is a breaking patch, and its fields of `history`."""
    registered = p["deliverables"]["D2"]["tables"]
    over = {t["id"]: t["over"] for t in registered}
    made: Dict[str, List[Json]] = {name: [] for name in over}
    crossed = {True: EQUIVALENT, False: OTHER, NA: NO_PATCH}
    for arm_of in arms:
        arm = arm_of["arm"]
        mine = [r for r in rows if r["arm"] == arm]
        own = [x for x in patches if x["arm"] == arm]
        ever = [r for r in mine if r["first_acquisition"] != NA]

        def put(table: str, part: Json, value: int, of: Sequence[Json], name: str) -> None:
            made[table].append({"arm": arm, **part, "over": name, "value": value,
                                "denominator": len(of)})

        for table, first in (("T2.1", lambda r: crossed[r["first_status"]]),
                             ("T2.2", lambda r: crossed[r["start_status"] if r["first_status"] == NA
                                                        else r["first_status"]])):
            for row in (EQUIVALENT, OTHER, *([NO_PATCH] if table == "T2.1" else [])):
                here = [r["end_status"] for r in mine if first(r) == row]
                for column, n in ((AT_END[True], sum(here)), (AT_END[False], here.count(False)),
                                  ("sum", len(here))):
                    put(table, {"row": row, "column": column}, n, mine, over[table][0])

        states: Tuple[Callable[[Json], bool], ...] = (
            lambda r: r["first_status"] is True, lambda r: r["end_status"], endpoint_loss,
            endpoint_gain, lambda r: r["first_status"] == NA)
        for injection in p["populations"]["D2"]["injections"]:
            here = [r for r in mine if r["injection"] == injection]
            for column, holds in zip(registered[2]["columns"], states, strict=True):
                put("T2.3", {"injection": injection, "column": column}, sum(map(holds, here)), here,
                    over["T2.3"][0])

        for x in arm_of["reconciliation"][1:]:   # the figures of [G]
            for column, value in (("computed", x["computed"]), ("figure of [G]", x["registered"]),
                                  ("equal", int(x["equal"]))):
                put("T2.4", {"row": x["quantity"].removeprefix("[G]: "), "column": column}, value,
                    mine, over["T2.4"][0])

        flags: Tuple[Tuple[str, Callable[[Json], Any]], ...] = (
            ("step of first acquisition", lambda r: r["first_acquisition"]),
            ("number of losses", lambda r: r["number_of_losses"]),
            ("number of gains", lambda r: r["number_of_gains"]),
            ("returned after a loss", lambda r: r["returned_after_a_loss"]),
            ("equivalent at the end", lambda r: r["end_status"]),
            ("applied patches", lambda r: len(r["applied_patches"])),
            ("further edits", lambda r: r["further_edits"]))
        for name, flag in flags:
            said = [({True: "yes", False: "no"}[v] if isinstance(v, bool) else v, r)
                    for r in mine for v in [flag(r)]]
            for value in sorted({v for v, _ in said}, key=lambda v: (isinstance(v, str), v)):
                for what, some in zip(over["T2.5"], (mine, ever), strict=True):
                    put("T2.5", {"row": f"{name}: {value}", "column": "runs"},
                        sum(v == value and r in some for v, r in said), some, what)

        sets = [[x for x in own if x["change"] == c] for c in ("gain", "loss")]
        sets.append([x for x in own if x["breaking"]])
        coded: List[Tuple[str, Callable[[Json], bool]]] = [
            *((f"group: {g}", lambda x, g=g: joined(x["group"]) == g)
              for g in sorted({joined(x["group"]) for some in sets for x in some})),
            *((f"kind: {k}", lambda x, k=k: k in x["group"])
              for k in p["operation_kinds"]["closed_list"]),
            *((f"derived kind: {k}", lambda x, k=k: k in x["derived kinds"])
              for k in p["operation_kinds"]["derived"])]
        for row, holds in coded:
            for column, what, some in zip(registered[5]["columns"], over["T2.6"], sets,
                                          strict=True):
                put("T2.6", {"row": row, "column": column}, sum(map(holds, some)), some, what)

        for end in ENDS:
            put("T2.7", {"row": f"end: {end}", "column": "runs"},
                sum(r["end_reason"] == end for r in mine), mine, over["T2.7"][0])
        by = Counter(joined(sorted(set(x))) for r in mine if r["applied_patches"]
                     for x in r["proposers_of_each_patch"])
        for name in sorted(by):
            put("T2.7", {"row": f"proposers: {name}", "column": "applied patches"}, by[name], own,
                over["T2.7"][1])
        made["T2.7"] += [{"arm": arm, "row": f"at most: {what}", "column": "the limits of the arm",
                          "value": n} for what, n in zip(("patches", "rounds"), LIMITS[arm])]
    made["T2.8"] = coverage_cells(p, over["T2.8"][0], coverage)
    return made


def _d2(run: Run) -> Json:
    p = run.protocol
    coverage = _coverage(run, "D2")
    names = p["populations"]["D2"]["arms"]
    stored, listed = _stored(run, "D2", names), _listed(run)
    rows, patches, by_patch = [], [], []
    for key, x in stored.items():
        steps = x["history"]
        row = {**dict(zip(("injection", "stream", "arm"), key)),
               "applied_patches": [s["operations"] for s in steps[1:]],
               "document_digests": x["documents"],
               "digests_checked": sum(s["digest"] == d for s, d in zip(steps[1:], x["documents"])),
               **run_fields(steps),
               "proposers_of_each_patch": [s["proposers"] for s in x["steps"]] or NA,
               "end_reason": x["end"],
               "incomplete": NA if x["incomplete"] is None else x["incomplete"]}
        rows.append(row)
        last = max((n for n, s in enumerate(steps) if s["change"] == "loss"), default=None)
        for n, s in enumerate(steps[1:], 1):
            patches.append({**s, "arm": key[2], "breaking": endpoint_loss(row) and n == last})
            by_patch.append({
                **dict(zip(("injection", "stream", "arm"), key)), "step": n,
                "kinds_at_every_gain_and_loss":
                    {"change": s["change"], "group": s["group"]} if s["change"] else NA,
                "derived_kinds_at_every_gain_and_loss": s["derived kinds"] if s["change"] else NA})
    arms = [arm_row(p, arm, [r for r in rows if r["arm"] == arm]) for arm in names]
    closed = set(p["operation_kinds"]["closed_list"])
    checks = _checks(p, "D2", [
        [(key, x["history"][0]["digest"] == listed[key[0]]) for key, x in stored.items()],
        [((*key, n), s["digest"] == d) for key, x in stored.items()
         for n, (s, d) in enumerate(zip(x["history"][1:], x["documents"]), 1)],
        [(key, len(x["patches"]) == len(x["documents"]) == len(x["steps"]))
         for key, x in stored.items()],
        [((a["arm"],), all(c["holds"] for c in a["identity"].values())) for a in arms],
        [((a["arm"],), a["reconciliation"][0]["equal"]) for a in arms],
        [((*key, n), set(s["group"]) <= closed) for key, x in stored.items()
         for n, s in enumerate(x["history"][1:], 1)]])
    return {"rows": {"run": rows, "patch": by_patch, "arm": arms}, "coverage": coverage,
            "tables": tables_d2(p, rows, patches, arms, coverage), "checks": checks}


# ── D3: the selection ───────────────────────────────────────────────────────────────────────
def breaking_of(steps: Sequence[Json]) -> Optional[Json]:
    """The breaking patch of a run that is an endpoint loss, and None for any other run. A crossing
    is a loss, as in `definitions.D8`, and the breaking patch is the last one."""
    if not endpoint_loss(run_fields(steps)):
        return None
    *earlier, n = [n for n, x in enumerate(steps) if x["change"] == "loss"]
    return {"step": n, "earlier crossings": earlier,
            **{x: steps[n][x] for x in ("group", "derived kinds", "operations")},
            "statuses": [x["status"] for x in steps]}


def _matches(rule: Json, key: Key, patch: Json) -> bool:
    return key[0] in rule["injections"] and any(
        op["op"] in rule["operations"] and op["node"] == rule["node"]
        and rule["distribution"] in op["distribution"] for op in patch["operations"])


def selection(p: Json, parent: Mapping[Key, Optional[Sequence[Json]]]) -> Json:
    """`selection_D3` over every parent key, (injection, stream): its history, or None for a run
    without one. What the rule does not allow to be selected from is refused."""
    rule, two = p["selection_D3"], p["populations"]["D2"]
    order = [(i, s) for i in two["injections"] for s in two["streams"]]
    require(set(parent) == set(order), "D3: a selection over a reduced population")
    missing = [k for k in order if parent[k] is None]
    described, fallback, none, gap = rule["which_case"]
    found: Dict[Key, Json] = {}
    if len(missing) == len(order):
        return {"which_case": gap, "selected_run": NA}
    for k in order:
        steps = parent[k]
        patch = None if steps is None else breaking_of(steps)
        if patch is not None:
            found[k] = patch
    apart = set(rule["step_2_fallback"]["not_competing"])
    lone = [k for k, x in found.items() if set(x["group"]) <= apart]
    if lone:
        raise Failed("D3: a breaking patch that holds no competing kind", [
            {"key": list(k), **{x: found[k][x] for x in ("step", "operations", "statuses")}}
            for k in lone])
    matches = [k for k, x in found.items() if _matches(rule["step_1_match"], k, x)]
    if matches:
        missing = [k for k in missing if k[0] in rule["step_1_match"]["injections"]
                   and order.index(k) < order.index(matches[0])]
    if missing:
        raise Failed("D3: no selection: a run without its history could change it",
                     [{"key": list(k)} for k in missing])
    made: Json = {"which_case": none, "population": len(found),
                  "matches_of_step_1": [list(k) for k in matches], "frequency_of_kinds": NA,
                  "chosen_kind": NA, "selected_run": NA, "breaking": found}
    if matches:
        return {**made, "which_case": described, "selected_run": list(matches[0])}
    runs = {kind: sum(kind in x["group"] for x in found.values())
            for kind in p["operation_kinds"]["closed_list"]}
    made["frequency_of_kinds"] = {kind: {"runs": n, "competes": kind not in apart}
                                  for kind, n in runs.items()}
    if found:                                    # of equal counts, max gives the first of the list
        kind = max((k for k in runs if k not in apart), key=runs.__getitem__)
        made.update({"which_case": fallback, "chosen_kind": kind,
                     "selected_run": list(next(k for k, x in found.items() if kind in x["group"]))})
    return made


def tables_d3(p: Json, chosen: Json, trace: Sequence[Json], coverage: Json) -> Json:
    """The cells of T3.1 to T3.3. T3.2 lists rows and has no denominator."""
    over = {t["id"]: t["over"][0] for t in p["deliverables"]["D3"]["tables"]}
    breaking, cases = chosen["breaking"], p["selection_D3"]["which_case"]
    one: List[Json] = []

    def put(part: Json, **columns: Any) -> None:
        one.extend({**part, "column": column, "over": over["T3.1"], "value": int(value),
                    "denominator": len(breaking)} for column, value in columns.items())

    steps = (("step 1, match", len(chosen["matches_of_step_1"])),
             ("step 2, fallback", 0 if chosen["matches_of_step_1"] else len(breaking)),
             ("step 3, empty population", 0), ("step 4, missing histories", 0))
    for (row, runs), case in zip(steps, cases, strict=True):
        put({"row": row}, runs=runs, chosen=chosen["which_case"] == case)
    for (injection, stream), x in breaking.items():
        put({"injection": injection, "row": f"stream {stream}, patch {x['step']}"}, runs=1,
            competes=1, chosen=[injection, stream] == chosen["selected_run"])
    if chosen["frequency_of_kinds"] != NA:
        for kind, x in chosen["frequency_of_kinds"].items():
            put({"row": f"kind: {kind}"}, runs=x["runs"], competes=x["competes"],
                chosen=kind == chosen["chosen_kind"])
    two = [{"row": f"patch {n}" if n else "start", "column": column, "over": over["T3.2"],
            "value": value} for n, x in enumerate(trace) for column, value in (
        ("digest", x["digest"]), ("status", x["status"]),
        ("operations", len(x["operations"]) if n else NA),
        ("kinds", joined(x["group"]) if n else NA),
        ("derived kinds", joined(x["derived kinds"]) if n else NA),
        ("breaking", x["breaking"]))]
    return {"T3.1": one, "T3.2": two, "T3.3": coverage_cells(p, over["T3.3"], coverage)}


def _d3(run: Run) -> Json:
    p = run.protocol
    for key in ("d2", "d2_audit"):
        I.finished(p, key, run.root, constructed=run.root != I.ROOT)
    two = I.opened(run.read(I.HOLDS["D2"]))["body"]
    coverage = _coverage(run, "D3")
    stored = {k[:2]: x for k, x in _stored(run, "D3", (S_ARM,)).items()}
    chosen = selection(p, {k: x["history"] for k, x in stored.items()})
    breaking = chosen["breaking"]
    told = [(r["injection"], r["stream"]) for r in two["rows"]["run"]
            if r["arm"] == S_ARM and endpoint_loss(r)]
    cell = [c["value"] for c in two["tables"]["T2.1"] if (c["arm"], c["row"], c["column"]) == (
        S_ARM, EQUIVALENT, AT_END[False])]
    rows: Dict[str, List[Json]] = {
        "selection": [{k: v for k, v in chosen.items() if k != "breaking"}],
        "run of the population": [
            {"injection": i, "stream": s, "breaking_patch_of_every_run": {
                k: x[k] for k in ("step", "group", "derived kinds", "earlier crossings")}}
            for (i, s), x in breaking.items()],
        "step": [], "selected run": [], "breaking step": []}
    trace: List[Json] = []
    chain: Held = []
    if chosen["selected_run"] != NA:
        at = tuple(chosen["selected_run"])
        mine, patch = stored[at], breaking[at]
        trace = [{**x, "breaking": n == patch["step"]} for n, x in enumerate(mine["history"])]
        chain = [((*at, n), x["digest"] == d) for n, (x, d) in enumerate(
            zip(trace, [_listed(run)[at[0]], *mine["documents"]], strict=True))]
        rows["step"] = [{"step": n, "chain_of_documents": x["digest"],
                         "applied_patches": x["operations"] if n else NA,
                         "status_after_every_patch": x["status"]} for n, x in enumerate(trace)]
        rows["selected run"] = [{
            "injection": at[0], "stream": at[1], "breaking_patch": patch["step"],
            "kinds_and_derived_kinds": {k: patch[k] for k in ("group", "derived kinds")},
            "earlier_crossings": patch["earlier crossings"], "end_reason": mine["end"]}]
        texts, step = I._whole(run, I.WEDGE)["raw"]["texts"], mine["steps"][patch["step"] - 1]
        rows["breaking step"] = [{
            "step": patch["step"], "tied": step["tied"], "one_class": step["one class"],
            "tie_group": [json.loads(texts[x]) for x in step["group"]],
            "applied_member": step["applied"], "pool_size": step["pool"],
            "preference": step["preference"], "proposers": step["proposers"],
            "scores_of_the_step": "U", "rank_among_the_candidates": "U"}]
    apart = set(p["selection_D3"]["step_2_fallback"]["not_competing"])
    checks = _checks(p, "D3", [
        # `finished` refused before this line; then the population, by its runs and its number
        [(("d2_t14.json",), True), (("population",), told == list(breaking)
                                    and cell == [len(breaking)])],
        chain, [(k, not set(x["group"]) <= apart) for k, x in breaking.items()],
        []])                                     # d3_audit compares the two selections
    return {"rows": rows, "coverage": coverage, "tables": tables_d3(p, chosen, trace, coverage),
            "checks": checks}


d2_of, d3_of = (functools.partial(_told, name, of) for name, of in (("D2", _d2), ("D3", _d3)))


# ── the constructed input ───────────────────────────────────────────────────────────────────
OPEN = "CooperateOpen/outcome"


def literal(name: str, *arguments: str) -> Json:
    return {"name": name, "args": list(arguments)}


def atom(name: str, *arguments: str) -> Json:
    return {"literal": literal(name, *arguments), "positive": True}


def bernoulli(parameter: str, then: str = "opened", other: str = "stuck") -> Json:
    return {"bernoulli": {"p": {"parameter": parameter}, "then": then, "else": other}}


def certain(label: str) -> Json:
    return {"deterministic": label}


def distribution(case: str, value: Json) -> Json:
    """The operation on a case of the door's outcome; `#1` is the one that applies without a jam."""
    return {"op": "set_distribution", "node": OPEN, "case": case, "distribution": value}


def _narrow(case: int, at: int, test: Json) -> List[Json]:
    return [{"op": "narrow_case", "node": "Goto/outcome", "case": f"Goto/outcome#{case}",
             "atom": test, "at": at}]


def _effect(skill: str, outcome: str, positive: bool, name: str, *arguments: str) -> List[Json]:
    return [{"op": "add_effect", "skill": skill, "outcome": outcome, "positive": positive,
             "literal": literal(name, *arguments), "at": None}]


#: The correct repair of every injection of the population, in its order.
REPAIRS: Sequence[List[Json]] = (
    _narrow(0, 0, {"equals": ["agent", "A"]}), _narrow(0, 2, atom("at", "B", "handle_left")),
    _narrow(1, 0, {"equals": ["agent", "B"]}), _narrow(1, 2, atom("at", "A", "handle_right")),
    _effect("Goto", "arrived", True, "at", "agent", "place"),
    _effect("Enter", "arrived", True, "at", "agent", "goal"),
    _effect("CooperateOpen", "opened", True, "open", "door"),
    _effect("CooperateOpen", "wedge", True, "wedged", "door"),
    _effect("ClearJam", "freed", False, "jammed", "door"),
    _effect("ClearJam", "freed", False, "wedged", "door"))
BREAK = [distribution(f"{OPEN}#1", certain("opened"))]
BACK = [distribution(f"{OPEN}#1", bernoulli("pull_success"))]
TIE = [distribution(f"{OPEN}#1", bernoulli("jam_prior")),        # a kind that the patch repeats
       distribution(f"{OPEN}#1", bernoulli("shake_success")),
       {"op": "remove_parameter", "name": "pull_success", "drop_keys": []}]
#: The courses: their patches, None for the repair of the injection.
COURSES: Mapping[str, Sequence[Optional[List[Json]]]] = {
    "none": [], "kept": [None], "never": [BREAK], "gained": [BREAK, None, BACK],
    "lost": [None, BREAK], "returned": [None, BREAK, BACK], "twice": [None, BREAK, BACK, TIE]}
#: The courses of the runs of each arm, in their order: they give the verified end counts.
ARMS: Mapping[str, Mapping[str, int]] = {
    "S": {"none": 18, "twice": 4, "lost": 26, "never": 34, "gained": 5, "returned": 3, "kept": 110},
    "LS": {"never": 30, "none": 7, "gained": 13, "kept": 150}, "H": {"none": 82, "kept": 118}}


def raw_run(table: Dict[str, List[str]], injection: str, patches: Sequence[List[Json]]) -> Json:
    """What the raw block holds of a run, its texts and digests put into the tables. The digests are
    made by T13's own rebuild."""
    def at(name: str, value: str) -> int:
        if value not in table[name]:
            table[name].append(value)
        return table[name].index(value)
    texts = [canonical_key(x) for x in patches]
    return {
        "patches": [at("texts", x) for x in texts],
        "documents": [at("documents", E.digest(E.rebuild(json.loads(start_of(injection)), texts[:n])
                                               )) for n in range(1, len(texts) + 1)],
        "steps": [{"proposers": ["statistical"], "pool": 7, "preference": "order", "tied": 2,
                   "one class": False, "applied": 1, "group": [at("texts", "[]"), at("texts", x)]}
                  for x in texts],
        "rounds": [], "end": "nothing better", "flagged at the end": False, "incomplete": None,
        "said": 0}


def constructed_set() -> Json:
    """A value for every file of the two passes, by its key, and the D2 and D3 parts of a preflight
    report."""
    p = I.load()
    two, files = p["populations"]["D2"], I.constructed_set()
    wedge, table = files[I.WEDGE], dict[str, List[str]](texts=[], documents=[])
    raw = wedge["raw"]
    kinds: Dict[Tuple[int, str], Json] = {}
    courses = {arm: [c for c, n in of.items() for _ in range(n)] for arm, of in ARMS.items()}
    runs = []
    for n, (stage, injection, _, _, stream, _) in enumerate(raw["rows"]):
        k = two["injections"].index(injection)
        for arm in (*two["arms"], "L"):
            course = "none"
            if stage == STAGES[1] and arm in courses:
                course = courses[arm][k * len(two["streams"]) + stream]
            if (k, course) not in kinds:
                kinds[k, course] = raw_run(
                    table, injection, [x or REPAIRS[k] for x in COURSES[course]])
            own = {**kinds[k, course], "row": n, "arm": arm}
            if arm == "LS" and course == "none":
                own.update({"end": "incomplete", "incomplete": "no answer"})
            runs.append([own[x] for x in raw["run columns"]])
    starts = [{"id": i, "role": "new", "sha256": E.digest(json.loads(start_of(i)))}
              for i in two["injections"]]
    needs = {"D2": ("rebuilt_chain", "family_flags", "panel_a", "panel_b", "operation_kinds",
                    "further_edits", "end_reason", "reconciliation", "coverage"),
             "D3": ("which_case", "selection", "chain", "breaking_patch", "tie_facts", "coverage")}
    return {
        I.WEDGE: {**wedge, "raw": {**raw, **table, "runs": runs}},
        I.STARTS: {"starts": {"A": [{"id": "true", "role": "null", "sha256": "a" * 64}, *starts]}},
        "preflight": {"header": {}, "body": {"populations": [
            {"population": d, "parent": p["populations"][d]["parent"], "original": n, "observed": n,
             "usable": dict.fromkeys(needs[d], n), "omissions": []}
            for d, n in (("D2", 600), ("D3", 200))]}}}


def write_constructed(folder: Path, files: Any = None) -> None:
    files = files or constructed_set()
    I.write_constructed(folder, files)
    path = folder / I.HOLDS["preflight"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(I.canonical(files["preflight"]))


def write_constructed_d3(folder: Path, files: Any = None) -> None:
    """The same, with a finished pass d2 and a finished audit of it, as constructed runs leave
    them."""
    write_constructed(folder, files)
    p = I.load()
    x = I._pass(p, "d2")
    I._make(p, x, Run(p, "d2", folder, I._inputs_of(p, x, folder, True)), WORKS["d2"],
            "constructed")
    (folder / I.LOGS).mkdir()
    for key in ("d2", "d2_audit"):
        x = I._pass(p, key)
        for kind in x["records"]:
            if kind != "completion":
                I._record(p, x, folder, kind, {
                    **dict.fromkeys(p["records"][kind]), **({
                        "pass": key, "attempt": 1, "commit": "constructed", I.CLEAN: False,
                        I.CODE: 0} if kind == "run" else {})})
        I._record(p, x, folder, "completion", {
            "pass": key, "attempt": 1, I.FILES: I._listed(folder, I._files(x))})


WORKS: Mapping[str, Work] = {
    "d2": Work(d2_of, write_constructed, "thirty minutes"),
    "d3": Work(d3_of, write_constructed_d3, "thirty minutes")}

if __name__ == "__main__":
    I.main(WORKS, __file__)
