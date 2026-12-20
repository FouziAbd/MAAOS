"""Phase T11 harness: the injections, the rule for the gated list, and the runs (not a test
module).

ADR `docs/decisions/T11_STRUCTURE_LEARNING.md`, decisions 3, 4, 6 and 7 and Amendment 1; gate
G-S in `docs/thesis/THESIS_IMPLEMENTATION.md`. Standard library, `pomdp`, `shared` and
`tests.*`; no dspy (the live writers come from `tests.t9_live`, imported by `tests.t10_repair`
only on the live path).

    INJECTIONS      J1, J2 (CoopGrid-Jam-PO r2), W1-W9 (CoopGrid-Wedge-PO), and the two
                    precondition examples P1, P2 that are never run: the true model written as
                    the LLM writes it (`tests.t9_curves.written`, the interface's placeholder
                    version and provenance), with what its row of decision 3 names removed
    injection_document(id), inverse_patch(id)
                    the written injection; the typed patch (`pomdp.repair`'s operations) that
                    restores the true model
    injections()    `docs/thesis/results/t11/injections.json`: per candidate the rule of
                    decision 3 (valid, target edges, visible, new) and its outcome, and the
                    readings of decision 6 that need no LLM call; a pure function of committed
                    files (no timestamp, path or host name)
    PLANS           `t11dev1` (development, J1 and J2) and `t11test1` (the gated rows, then the
                    reported rows), run through `tests.t10_repair`'s loop and store with the
                    root `docs/thesis/results/t11/replies/`

Command line:

    python -B -m tests.t11_runs --injections [--out FILE]
    python -B -m tests.t11_runs --prepare t11dev1
    MAAOS_LIVE_LM=1 python -B -m tests.t11_runs --live t11dev1 [--max-calls N]
    python -B -m tests.t11_runs --replay t11dev1    offline: rebuilds repair.json from the stored
                                                    calls; refuses to overwrite a different one
    python -B -m tests.t11_runs --structure t11dev1 [--out FILE]
                                                    offline: the result file
                                                    docs/thesis/results/t11/structure_<run>.json
    python -B -m tests.t11_runs --report t11dev1    prints its Markdown table

`structure(run)` reads the run's `repair.json` (written by `--replay`), its call files,
`injections.json`, the fixtures and the data: per injection the target edges of both views,
per trajectory the edge view (decision 2), the written view (Amendment 4), the companion counts
(Amendment 1), the likelihood and score (decision 5), W3's own edge, and decision 6's readings
(the proposals without the commit rule, the rolled-back patches, the selection with smaller
held-out sets); per row the counts, the pooled added-edge shares and the selection; `pooled`
over the rows that are not incomplete; `stop_rule` (development) or `gate` (test run); `cost`.
Ratios are written as counted ("137/137"), not reduced.

`--live` (any run) and `--prepare t11test1` refuse while `stop_reason()` is not None (fewer
than `MIN_GATED` gated rows and no `OWNER_DECISION`; ADR T11, decision 7 and Amendment 2). The
decision is recorded: `OWNER_DECISION` names ADR T11, Amendment 4.

Rule 4 ("new") reads the stored T10 rounds twice: `replayed_rounds` replays every completed
repair sample through the real loop from the stored calls (as `tests.t10_repair.guard_reading`
does), and `reconstructed_rounds` walks the committed `repair.json` (the start document, each
round's stored patch, the model advanced on a committed round); `injections()` checks that both
give the same rounds. A round's patch is the patch of its last answer (`RepairRound.patch`); it
is read when it is not empty, `apply_patch` applies it to the round's CURRENT MODEL, `accept`
loads the result and the structure view reads it, whatever the round's verdict.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime
import functools
import hashlib
import json
import os
import pathlib
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from pomdp import repair as rp
from pomdp import structure as st
from pomdp.fit import Episode, fit_parameters
from pomdp.generation import (
    PLACEHOLDER_PROVENANCE,
    PLACEHOLDER_VERSION,
    check_document,
    extract,
    render,
)
from shared.versioning import ModelVersion
from tests import t8_data, t8_learning
from tests import t9_curves as t9
from tests import t10_repair as t10
from tests import t11_structure as s11

REPO = s11.REPO
RESULTS = s11.RESULTS
INJECTIONS_FILE = RESULTS / "injections.json"
REPLIES = RESULTS / "replies"
FORMAT = "maaos-t11-injections/1"
WEDGE, JAM = s11.WEDGE, s11.JAM

#: The roles of the candidates (ADR T11, decision 3).
CANDIDATE = "candidate"          # W1-W7: candidates for the gated list
REPORTED_ONLY = "reported_only"  # W8, W9: reported rows, never gated
DEVELOPMENT_ROLE = "development"  # J1, J2
PRECONDITION = "precondition"    # P1, P2: examples, never run

#: The outcomes of the rule.
GATED, REPORTED, DEVELOPMENT, LISTED = "gated", "reported", "development", "listed"

#: The T8 data sizes of decision 6's reading (`tests.t8_learning.NS`) and the streams.
SIZES: Tuple[int, ...] = t8_learning.NS
STREAMS: Tuple[int, ...] = t8_learning.DATASETS


# ── the documents ───────────────────────────────────────────────────────────────────────────
def true_document(key: str) -> Dict[str, Any]:
    """The true model written as the LLM writes it, with the interface's placeholder version
    and provenance (as `tests.t10_repair.control_document`)."""
    d = t9.written(*s11.true_model(key))
    d["domain"]["model_version"] = PLACEHOLDER_VERSION
    d["domain"]["provenance"] = dict(PLACEHOLDER_PROVENANCE)
    return d


def _skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _mentions(case: Mapping[str, Any], name: str) -> bool:
    return any(a.get("literal", {}).get("name") == name for a in case["when"])


def true_body(key: str, skill: str) -> Dict[str, Any]:
    """The written fields of a true skill: the body of the `replace_skill` that restores it."""
    sk = _skill(true_document(key), skill)
    return {k: copy.deepcopy(v) for k, v in sk.items() if k in rp.WRITTEN_FIELDS}


def _without_case(skill: str, channel: Optional[str], literal: str
                  ) -> Callable[[Dict[str, Any]], None]:
    """Remove the case of an outcome list (`channel` None) or an observation channel whose
    condition names `literal`; the cases left (the default) hold in every state."""
    def edit(doc: Dict[str, Any]) -> None:
        sk = _skill(doc, skill)
        if channel is None:
            sk["outcome_cases"] = [c for c in sk["outcome_cases"] if not _mentions(c, literal)]
        else:
            cases = sk["observation_cases"][channel]
            sk["observation_cases"][channel] = [c for c in cases if not _mentions(c, literal)]
    return edit


def _w3(doc: Dict[str, Any]) -> None:
    """Goto without its first refusal case (A to handle_right while B is at handle_left)."""
    sk = _skill(doc, "Goto")
    first = sk["outcome_cases"][0]
    assert {"equals": ["agent", "A"]} in first["when"], first
    sk["outcome_cases"] = sk["outcome_cases"][1:]


def _w4(doc: Dict[str, Any]) -> None:
    """Goto without `not at(agent, goal)` in both refusal cases (the r1 model)."""
    for case in _skill(doc, "Goto")["outcome_cases"]:
        case["when"] = [a for a in case["when"]
                        if not (a.get("literal") == {"name": "at", "args": ["agent", "goal"]}
                                and a.get("positive") is False)]


def _no_delete(skill: str) -> Callable[[Dict[str, Any]], None]:
    """The effect that deletes `at(agent, *)` removed from every outcome of `skill`."""
    def edit(doc: Dict[str, Any]) -> None:
        for o in _skill(doc, skill)["outcomes"]:
            o["effects"] = [e for e in o["effects"]
                            if not (e["predicate"] == {"name": "at", "args": ["agent", "*"]}
                                    and e["positive"] is False)]
    return edit


def _w8(doc: Dict[str, Any]) -> None:
    """No hidden prior for `jammed`. `jam_prior` stays declared: the list checker and the IR
    accept it unused, so the brief's rule (remove it only when the checker refuses) keeps it."""
    doc["problem"]["hidden_prior"] = []


def _w9(doc: Dict[str, Any]) -> None:
    """ClearJam without its `jammed` case, and without `shake_success` (decision 3)."""
    _without_case("ClearJam", None, "jammed")(doc)
    doc["domain"]["parameters"] = [q for q in doc["domain"]["parameters"]
                                   if q["name"] != "shake_success"]


def _p1(doc: Dict[str, Any]) -> None:
    sk = _skill(doc, "CooperateOpen")
    sk["preconditions"] = [p for p in sk["preconditions"]
                           if p != {"name": "at", "args": ["partner", "handle_right"]}]


def _p2(doc: Dict[str, Any]) -> None:
    sk = _skill(doc, "Goto")
    sk["negative_preconditions"] = [p for p in sk["negative_preconditions"]
                                    if p != {"name": "at", "args": ["*", "place"]}]


def _replace(key: str, skill: str) -> Callable[[], List[Dict[str, Any]]]:
    return lambda: [{"op": "replace_skill", "skill": skill, "body": true_body(key, skill)}]


def _w8_inverse() -> List[Dict[str, Any]]:
    return [{"op": "set_hidden_prior",
             "hidden_prior": copy.deepcopy(true_document(WEDGE)["problem"]["hidden_prior"])}]


def _w9_inverse() -> List[Dict[str, Any]]:
    return [{"op": "add_parameter", "name": "shake_success", "prior": {"beta": ["1", "1"]}},
            {"op": "replace_skill", "skill": "ClearJam", "body": true_body(WEDGE, "ClearJam")}]


@dataclass(frozen=True)
class Injection:
    """One row of decision 3's tables: the edit of the true document and the inverse patch."""
    id: str
    domain: str
    skill: str
    removed: str
    role: str
    edit: Callable[[Dict[str, Any]], None]
    inverse: Callable[[], List[Dict[str, Any]]]


INJECTIONS: Tuple[Injection, ...] = (
    Injection("J1", JAM, "ClearJam", "the jammed case of the rattle channel: one reading "
              "distribution in every state", DEVELOPMENT_ROLE,
              _without_case("ClearJam", "rattle", "jammed"), _replace(JAM, "ClearJam")),
    Injection("J2", JAM, "CooperateOpen", "the jammed outcome case: one pull probability in "
              "every state", DEVELOPMENT_ROLE,
              _without_case("CooperateOpen", None, "jammed"), _replace(JAM, "CooperateOpen")),
    Injection("W1", WEDGE, "Inspect", "the jammed case of the indicator channel", CANDIDATE,
              _without_case("Inspect", "indicator", "jammed"), _replace(WEDGE, "Inspect")),
    Injection("W2", WEDGE, "CooperateOpen", "the open(door) case of the status channel: the "
              "status is always fail", CANDIDATE,
              _without_case("CooperateOpen", "status", "open"),
              _replace(WEDGE, "CooperateOpen")),
    Injection("W3", WEDGE, "Goto", "the first refusal case (agent A to handle_right while B is "
              "at handle_left)", CANDIDATE, _w3, _replace(WEDGE, "Goto")),
    Injection("W4", WEDGE, "Goto", "the literal not at(agent, goal) in both refusal cases (the "
              "r1 model that T5 corrected)", CANDIDATE, _w4, _replace(WEDGE, "Goto")),
    Injection("W5", WEDGE, "Goto", "the at(agent, place) case of the status channel: the "
              "status is always fail", CANDIDATE, _without_case("Goto", "status", "at"),
              _replace(WEDGE, "Goto")),
    Injection("W6", WEDGE, "Enter", "the effect that deletes at(agent, *): the agent stays at "
              "its old place too", CANDIDATE, _no_delete("Enter"), _replace(WEDGE, "Enter")),
    Injection("W7", WEDGE, "Goto", "the effect that deletes at(agent, *)", CANDIDATE,
              _no_delete("Goto"), _replace(WEDGE, "Goto")),
    Injection("W8", WEDGE, "(problem)", "the hidden prior for jammed", REPORTED_ONLY, _w8,
              _w8_inverse),
    Injection("W9", WEDGE, "ClearJam", "the jammed case and the parameter shake_success",
              REPORTED_ONLY, _w9, _w9_inverse),
    Injection("P1", WEDGE, "CooperateOpen", "the precondition at(partner, handle_right)",
              PRECONDITION, _p1, _replace(WEDGE, "CooperateOpen")),
    Injection("P2", WEDGE, "Goto", "the negative precondition at(*, place)", PRECONDITION, _p2,
              _replace(WEDGE, "Goto")),
)
BY_ID: Dict[str, Injection] = {i.id: i for i in INJECTIONS}


def injection(ident: str) -> Injection:
    if ident not in BY_ID:
        raise KeyError(f"unknown injection {ident!r}; the injections are {sorted(BY_ID)}")
    return BY_ID[ident]


def injection_document(ident: str) -> Dict[str, Any]:
    inj = injection(ident)
    doc = true_document(inj.domain)
    inj.edit(doc)
    return doc


def inverse_answer(ident: str) -> Dict[str, Any]:
    """The inverse patch as a whole repair answer."""
    return {"diagnosis": [f"Restore {injection(ident).skill} as the data show it."],
            "patch": injection(ident).inverse()}


def inverse_patch(ident: str) -> List[Dict[str, Any]]:
    return injection(ident).inverse()


def sha(document: Any) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()


def setup_of(key: str) -> t10.RepairSetup:
    """T10's setup of the domain (its interface and its data split)."""
    return t10.SETUPS[s11.SETUP_OF[key]]


# ── the edges (memoized per written document) ───────────────────────────────────────────────
_EDGES: Dict[Tuple[str, str], st.EdgeSet] = {}


def document_edges(document: Mapping[str, Any], key: str) -> st.EdgeSet:
    """The edges of a written model over `U` and `A` of `key` (`tests.t11_structure`)."""
    ident = (key, hashlib.sha256(render(document).encode("utf-8")).hexdigest())
    if ident not in _EDGES:
        _EDGES[ident] = s11.edges_of(*s11.accepted(document), key)
    return _EDGES[ident]


@functools.lru_cache(maxsize=None)
def target_edges(ident: str) -> FrozenSet[st.Edge]:
    """The true edges the injection lacks (decision 2)."""
    inj = injection(ident)
    return frozenset(s11.true_edges(inj.domain) - document_edges(injection_document(ident),
                                                                 inj.domain))


def edge_list(edges: Sequence[st.Edge]) -> List[List[str]]:
    return [list(e) for e in sorted(edges)]


# ── rule 1, rule 2 and the inverse patch: no episode data ──────────────────────────────────
def static_record(ident: str) -> Dict[str, Any]:
    """The parts of a candidate's record that need no episode data: rule 1 (valid), rule 2
    (the scores, the target edges), and the inverse patch with the edges it gives."""
    inj = injection(ident)
    doc = injection_document(ident)
    out: Dict[str, Any] = {"id": ident, "domain": inj.domain, "skill": inj.skill,
                           "removed": inj.removed, "role": inj.role,
                           "document_sha256": sha(doc)}
    problems = check_document(doc, setup_of(inj.domain).interface())
    error = None
    try:
        s11.accepted(doc)
    except Exception as e:  # the IR is the authority, whatever it raises
        error = f"{type(e).__name__}: {e}"
    out["valid"] = {"problems": list(problems), "accept_error": error,
                    "valid": not problems and error is None}
    if not out["valid"]["valid"]:
        return out
    scores = st.scores(document_edges(doc, inj.domain), s11.true_edges(inj.domain))
    target = sorted(target_edges(ident))
    out["targets"] = {"count": len(target), "edges": edge_list(target),
                      "applicability": len(st.applicability_edges(target)),
                      "extra_count": len(scores.extra), "extra_edges": edge_list(scores.extra),
                      "precision": s11.fraction(scores.precision),
                      "recall": s11.fraction(scores.recall)}
    patched, errs = rp.apply_patch(doc, inverse_answer(ident))
    inverse: Dict[str, Any] = {"patch": inverse_patch(ident), "problems": list(errs)}
    if patched is not None:
        inverse["problems"] = list(check_document(patched, setup_of(inj.domain).interface()))
        inverse["recovers"] = document_edges(patched, inj.domain) == s11.true_edges(inj.domain)
    out["inverse"] = inverse
    return out


# ── rule 3: visible ─────────────────────────────────────────────────────────────────────────
def _pair_record(p: rp.SplitPair) -> Dict[str, Any]:
    return {"parameter": p.parameter, "literal": p.literal,
            "skills": sorted({site.skill for site in p.sites if site.skill}),
            "with_literal": [p.k1, p.n1], "without_literal": [p.k0, p.n0],
            "score": s11.number(p.score)}


def evidence_record(evidence: Optional[rp.Evidence]) -> Optional[Dict[str, Any]]:
    if evidence is None:
        return None
    if evidence.kind == rp.IMPOSSIBLE_STEPS:
        return {"kind": evidence.kind,
                "groups": [{"skill": c.skill or None, "reason": c.reason, "count": c.count}
                           for c in evidence.conditions]}
    return {"kind": evidence.kind, "pairs": [_pair_record(p) for p in evidence.pairs]}


def _skill_of(action: str) -> str:
    return action.split("(", 1)[0]


def names_target(evidence: Optional[rp.Evidence], targets: Sequence[st.Edge]
                 ) -> Dict[str, Any]:
    """Decision 6: whether the evidence alone names a target literal. Kind 2: a flagged pair
    names a target edge when one of the pair's sites is a skill of the edge's ground action
    (its name before the parenthesis) and the pair's ground literal is the edge's parent
    literal, as texts (every argument here is a constant, so the ground texts are compared
    directly; no lifting). Kind 1 is reported as its (skill, reason) groups, with no claim."""
    if evidence is None:
        return {"kind": None, "names_target": None}
    if evidence.kind != rp.SPLIT:
        return {"kind": evidence.kind, "names_target": None}
    matches = []
    for p in evidence.pairs:
        skills = {site.skill for site in p.sites if site.skill}
        hit = sorted(e for e in targets if _skill_of(e[0]) in skills and e[2] == p.literal)
        if hit:
            matches.append({"parameter": p.parameter, "literal": p.literal,
                            "edges": edge_list(hit)})
    return {"kind": evidence.kind, "names_target": bool(matches), "matches": matches}


def visible_record(ident: str, data: t10.Data) -> Dict[str, Any]:
    """Rule 3: (a) the evidence of the injection on the evidence episodes; (b) the pool
    verdict; (c) the inverse patch, both models fitted on the evidence episodes, their held-out
    numbers and `commit`."""
    inj = injection(ident)
    doc = injection_document(ident)
    domain, problem = s11.accepted(doc)
    evidence = rp.evidence_for(domain, problem, data.evidence)
    pool = rp.repaired(domain, problem, data.pool)
    patched, _ = rp.apply_patch(doc, inverse_answer(ident))
    assert patched is not None
    new_domain, new_problem = s11.accepted(patched)
    label = f"t11-{ident}"
    old_fit = fit_parameters(domain, problem, data.evidence,
                             version=ModelVersion(1, f"{label}-fit"))
    new_fit = fit_parameters(new_domain, new_problem, data.evidence,
                             version=ModelVersion(1, f"{label}-inverse-fit"))
    old = rp.held_out(old_fit.domain, problem, data.held_out)
    new = rp.held_out(new_fit.domain, new_problem, data.held_out)
    k_old, k_new = len(domain.parameters), len(new_domain.parameters)
    committed = rp.commit(old, new, k_old, k_new, old.transitions)
    out: Dict[str, Any] = {
        "evidence": evidence_record(evidence),
        "names_target": names_target(evidence, sorted(target_edges(ident))),
        "pool": {"episodes": pool["episodes"], "unexplained": pool["unexplained"],
                 "flagged_count": len(pool["flagged"]),
                 "flagged": [[f["parameter"], f["literal"]] for f in pool["flagged"]],
                 "repaired": pool["repaired"]},
        "inverse": {"u_old": old.unexplained, "u_new": new.unexplained,
                    "ll_old": s11.number(old.log_likelihood),
                    "ll_new": s11.number(new.log_likelihood), "k_old": k_old, "k_new": k_new,
                    "n": old.transitions,
                    "penalty": s11.number(rp.penalty(k_old, k_new, old.transitions)),
                    "committed": committed}}
    out["visible"] = evidence is not None and not pool["repaired"] and committed
    out["domain"] = inj.domain
    return out


# ── rule 4: new (the stored T10 rounds) ─────────────────────────────────────────────────────
#: The status of a stored round's patch.
READ, NO_PATCH, NOT_APPLIED, REFUSED, UNREADABLE = (
    "read", "no patch", "not applied", "refused by the IR", "unreadable by the view")


@dataclass(frozen=True)
class RoundRead:
    """One stored round: the edges its patch adds to the model before it (`added`, read on
    the run's own domain), or why it was not read (`status`)."""
    run: str
    row: str
    sample: int
    round: int
    verdict: str
    status: str
    added: FrozenSet[st.Edge]

    def key(self) -> Tuple[str, str, int, int]:
        return (self.run, self.row, self.sample, self.round)


def read_patch(before: Mapping[str, Any], patch: Sequence[Mapping[str, Any]], key: str
               ) -> Tuple[str, FrozenSet[st.Edge], Optional[Dict[str, Any]]]:
    """(status, edges added, the patched document) of a patch on the model before it."""
    if not patch:
        return NO_PATCH, frozenset(), None
    patched, errs = rp.apply_patch(before, {"diagnosis": [], "patch": list(patch)})
    if patched is None:
        return NOT_APPLIED, frozenset(), None
    try:
        s11.accepted(patched)
    except Exception:  # the IR is the authority, whatever it raises
        return REFUSED, frozenset(), patched
    try:
        edges = document_edges(patched, key)
    except ValueError:
        return UNREADABLE, frozenset(), patched
    return READ, frozenset(edges - document_edges(before, key)), patched


def _repair_rows(plan: t10.RunPlan) -> List[t10.RepairRow]:
    return [r for r in plan.rows if isinstance(r, t10.RepairRow)]


def replayed_rounds(run: str, root: pathlib.Path = t10.REPLIES
                    ) -> Tuple[List[RoundRead], List[RoundRead], int]:
    """Every completed repair sample of a T10 run replayed through the real loop from the
    stored calls (no LLM): per round the last answer's patch on the round's CURRENT MODEL, and
    (second list) the first answer's patch of every revised round. Returns also the number of
    samples skipped (no start model, not stored or not complete)."""
    plan = t10.plan_of(run)
    setup = t10.SETUPS[plan.setup]
    key = s11.domain_key(run)
    finals: List[RoundRead] = []
    firsts: List[RoundRead] = []
    skipped = 0
    for row in _repair_rows(plan):
        starts = t10.start_models(run, plan, setup, row.start, root)
        for sample in row.samples:
            path = t10.repair_path(run, row, sample, root)
            start = starts.get(sample)
            if start is None or not path.exists() \
                    or not json.loads(path.read_text(encoding="utf-8"))["complete"]:
                skipped += 1
                continue
            writer = t10._Seen(t10.CachingWriter(run, row, sample, root=root))
            result = t10.repair_sample(run, row, sample, start, setup,
                                       writer, plan.prompt)  # type: ignore[arg-type]
            seen = iter(writer.seen)
            for rnd in result.rounds:
                asked = [next(seen) for _ in rnd.answers]
                request = asked[0][0]
                assert isinstance(request, rp.RepairRequest)
                before = json.loads(request.model)
                status, added, _ = read_patch(before, rnd.patch, key)
                finals.append(RoundRead(run, row.name, sample, rnd.round, rnd.verdict, status,
                                        added))
                if len(asked) == 2:
                    status, added = _first_answer(before, asked[0][1], key)
                    firsts.append(RoundRead(run, row.name, sample, rnd.round, rnd.verdict,
                                            status, added))
            if next(seen, None) is not None:
                raise AssertionError(f"{run} {row.name} s{sample:02d}: a request outside the "
                                     f"rounds")
    return finals, firsts, skipped


def _first_answer(before: Mapping[str, Any], answer: str, key: str
                  ) -> Tuple[str, FrozenSet[st.Edge]]:
    try:
        data = extract(answer)
    except Exception:  # an answer that is not JSON has no patch
        return NO_PATCH, frozenset()
    patch = data.get("patch") if isinstance(data, dict) else None
    if not isinstance(patch, list):
        return NO_PATCH, frozenset()
    try:
        status, added, _ = read_patch(before, patch, key)
    except Exception:  # a malformed operation: `apply_patch` reports, a later step may raise
        return NOT_APPLIED, frozenset()
    return status, added


def reconstructed_rounds(run: str, root: pathlib.Path = t10.REPLIES
                         ) -> Tuple[List[RoundRead], int]:
    """The same rounds read from the committed `repair.json`, with no episode data: from each
    completed sample's start document, every round's stored patch on the current model, the
    model advanced on a committed round; the end must be the stored final document."""
    plan = t10.plan_of(run)
    setup = t10.SETUPS[plan.setup]
    key = s11.domain_key(run)
    summary = json.loads(t10.summary_path(run, root).read_text(encoding="utf-8"))
    out: List[RoundRead] = []
    skipped = 0
    for row in _repair_rows(plan):
        starts = t10.start_models(run, plan, setup, row.start, root)
        for x in summary["rows"][row.name]["samples"]:
            if x["state"] != t10.DONE:
                skipped += 1
                continue
            start = starts[x["sample"]]
            assert start is not None
            current: Dict[str, Any] = copy.deepcopy(start.document)
            for r in x["rounds"]:
                status, added, patched = read_patch(current, r["patch"], key)
                out.append(RoundRead(run, row.name, x["sample"], r["round"], r["verdict"],
                                     status, added))
                if r["verdict"] == rp.COMMITTED:
                    assert patched is not None
                    current = patched
            if current != x["document"]:
                raise AssertionError(f"{run} {row.name} s{x['sample']:02d}: the stored rounds "
                                     f"do not end at the stored document")
    return out, skipped


def round_counts(rounds: Sequence[RoundRead], skipped: int) -> Dict[str, Any]:
    by: Dict[str, int] = {}
    for r in rounds:
        by[r.status] = by.get(r.status, 0) + 1
    return {"samples_read": len({(r.row, r.sample) for r in rounds}),
            "samples_skipped": skipped, "rounds": len(rounds),
            "by_status": dict(sorted(by.items()))}


def hits(ident: str, rounds: Sequence[RoundRead]) -> List[Dict[str, Any]]:
    """Every read round that added a target edge of the injection (edges matched by name)."""
    targets = target_edges(ident)
    out = []
    for r in rounds:
        added = sorted(r.added & targets)
        if added:
            out.append({"run": r.run, "row": r.row, "sample": r.sample, "round": r.round,
                        "verdict": r.verdict, "edges": edge_list(added)})
    return out


def new_record(ident: str, finals: Sequence[RoundRead], firsts: Sequence[RoundRead]
               ) -> Dict[str, Any]:
    found = hits(ident, finals)
    return {"hits": found, "new": not found,
            "first_answer_hits": hits(ident, firsts)}


# ── decision 6: the data size at which a candidate has evidence ─────────────────────────────
@functools.lru_cache(maxsize=None)
def reading_streams(key: str) -> Tuple[Tuple[Episode, ...], ...]:
    """The 20 streams of 500 episodes of the reading: T8 stage A (`tests.t9_curves.streams`)
    on the wedge domain; on the jam domain T8's harness with its jam seeds
    (`tests.t8_data.JAM`, streams 0-19), which no committed T8 result uses."""
    if key == WEDGE:
        return t9.streams()
    return tuple(t8_data.stream(d, t8_data.EPISODES, t8_data.JAM) for d in STREAMS)


def size_reading(ident: str) -> Dict[str, Any]:
    """Per data size N, on how many of the 20 streams the first N episodes give evidence; the
    smallest N at which all 20 do (None: at no N); no monotonicity is assumed."""
    inj = injection(ident)
    domain, problem = s11.accepted(injection_document(ident))
    counts = []
    for n in SIZES:
        counts.append([n, sum(rp.evidence_for(domain, problem, stream[:n]) is not None
                              for stream in reading_streams(inj.domain))])
    every = [n for n, c in counts if c == len(STREAMS)]
    return {"streams": len(STREAMS), "by_size": counts,
            "smallest_size_all_streams": every[0] if every else None,
            "all_streams_from_then_on": bool(every) and all(
                c == len(STREAMS) for n, c in counts if n >= every[0])}


# ── the rule (decision 3) ───────────────────────────────────────────────────────────────────
def outcome(record: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    """The outcome of a candidate from its record: `gated`, `reported`, `development` or
    `listed` with the reason."""
    if not record["valid"]["valid"]:
        return LISTED, "rule 1: not a valid document"
    if record["targets"]["count"] == 0:
        return LISTED, "rule 2: no target edge"
    v = record["visible"]
    failed = ([] if v["evidence"] is not None else ["no evidence on the evidence episodes"]) \
        + (["the pool accepts it"] if v["pool"]["repaired"] else []) \
        + ([] if v["inverse"]["committed"] else ["the inverse patch is not committed"])
    rule_3 = ("rule 3: not visible (" + "; ".join(failed) + ")" if not v["visible"]
              else "rule 3: visible")
    if record["role"] == PRECONDITION:
        return LISTED, ("removes a precondition, never run: exploration data hold only "
                        "applicable calls (DEBT-T10-WEAK-PRECONDITION); " + rule_3)
    if not v["visible"]:
        return LISTED, rule_3
    if record["role"] == DEVELOPMENT_ROLE:
        return DEVELOPMENT, None
    if record["role"] == REPORTED_ONLY:
        return REPORTED, "a reported row, never gated (decision 3)"
    if record["new"]["new"]:
        return GATED, None
    return REPORTED, "rule 4: a stored T10 round added a target edge"


def injections() -> Dict[str, Any]:
    """The rule of decision 3 and the readings of decision 6 for every candidate."""
    finals: List[RoundRead] = []
    firsts: List[RoundRead] = []
    counts: Dict[str, Any] = {}
    for run in s11.T10_RUNS:
        f, first, skipped = replayed_rounds(run)
        again, skipped_again = reconstructed_rounds(run)
        if f != again or skipped != skipped_again:
            raise AssertionError(f"{run}: the replay and the stored summary give other rounds")
        finals += f
        firsts += first
        counts[run] = round_counts(f, skipped)
        counts[run]["revised_rounds_first_answers"] = round_counts(first, 0)["by_status"]
    data = {key: setup_of(key).data() for key in (JAM, WEDGE)}
    candidates: Dict[str, Any] = {}
    for inj in INJECTIONS:
        record = static_record(inj.id)
        if record["valid"]["valid"]:
            record["visible"] = visible_record(inj.id, data[inj.domain])
            record["new"] = new_record(inj.id, finals, firsts)
            record["data_size"] = size_reading(inj.id)
        record["outcome"], record["reason"] = outcome(record)
        if record["valid"]["valid"]:
            first_only = dict(record["new"], new=not (record["new"]["hits"]
                                                     or record["new"]["first_answer_hits"]))
            record["outcome_with_first_answers"] = outcome(dict(record, new=first_only))[0]
        candidates[inj.id] = record
    by = {o: [i for i, r in candidates.items() if r["outcome"] == o]
          for o in (GATED, REPORTED, DEVELOPMENT)}
    return {
        "format": FORMAT,
        "data": {"split": {key: t10.DATA_TEXT[s11.SETUP_OF[key]] for key in (JAM, WEDGE)},
                 "size_reading": {
                     WEDGE: "T8 stage-A streams 0-19 (tests.t9_curves.streams)",
                     JAM: "tests.t8_data streams 0-19 with the jam seeds (tests.t8_data.JAM)",
                     "sizes": list(SIZES)}},
        "universe": {key: {"states": len(s11.universe(key)[0]),
                           "actions": len(s11.universe(key)[1]),
                           "true_edges": len(s11.true_edges(key))} for key in (JAM, WEDGE)},
        "t10_rounds": counts,
        "candidates": candidates,
        "gated": by[GATED], "reported": by[REPORTED], "development": by[DEVELOPMENT],
        "listed": [{"id": i, "reason": r["reason"]} for i, r in candidates.items()
                   if r["outcome"] == LISTED]}


def static_part() -> Dict[str, Any]:
    """The parts of `injections()` that need no episode data (the default tests recompute
    them): per candidate the static record, and the hits of rule 4 from the stored summaries."""
    finals: List[RoundRead] = []
    counts: Dict[str, Any] = {}
    for run in s11.T10_RUNS:
        rounds, skipped = reconstructed_rounds(run)
        finals += rounds
        counts[run] = round_counts(rounds, skipped)
    out: Dict[str, Any] = {"t10_rounds": counts, "candidates": {}}
    for inj in INJECTIONS:
        record = static_record(inj.id)
        if record["valid"]["valid"]:
            record["hits"] = hits(inj.id, finals)
        out["candidates"][inj.id] = record
    return out


# ── the runs (ADR T11, decisions 4 and 7) ───────────────────────────────────────────────────
MODEL = t10.GATED
PROMPT = "v3"
DEV_SAMPLES: Tuple[int, ...] = tuple(range(1, 6))
TEST_SAMPLES: Tuple[int, ...] = tuple(range(1, 11))
DEV_ROWS: Tuple[str, ...] = ("J1", "J2")
#: The outcome of the rule in the committed injections.json (a default test checks both): the
#: gated list in id order, then the reported rows in id order.
GATED_ROWS: Tuple[str, ...] = ("W1", "W2", "W5")
REPORTED_ROWS: Tuple[str, ...] = ("W3", "W4", "W6", "W7", "W9")

#: The first stop rule of ADR T11 decision 7 as code: gate G-S item 3 asks for at least this
#: many gated injections; with fewer, no LLM call is made (the development run included) until
#: the project owner decides (ADR T11, Amendment 2).
MIN_GATED = 4
#: The name of the ADR amendment that records the owner's decision; set only by a recorded
#: change.
#: The owner's go for both runs with three gated rows (2026-12-20; gate G-S stays "not met").
OWNER_DECISION: Optional[str] = "ADR T11, Amendment 4"


def stop_reason() -> Optional[str]:
    """Why no run may make a call now (None: the runs may go on)."""
    if len(GATED_ROWS) < MIN_GATED and OWNER_DECISION is None:
        return (f"the rule gave {len(GATED_ROWS)} gated injections, fewer than the "
                f"{MIN_GATED} of gate G-S item 3, so no call is made until the project owner "
                f"decides (ADR T11, decision 7 and Amendment 2)")
    return None


def start_documents(key: str) -> Dict[str, Dict[str, Any]]:
    """The fixed start documents of a domain's runs: every injection of the domain but the
    precondition examples."""
    return {i.id: injection_document(i.id) for i in INJECTIONS
            if i.domain == key and i.role != PRECONDITION}


SETUPS: Dict[str, t10.RepairSetup] = {
    s11.SETUP_OF[key]: dataclasses.replace(setup_of(key),
                                           starts=functools.partial(start_documents, key))
    for key in (JAM, WEDGE)}


def _rows(ids: Sequence[str], samples: Tuple[int, ...], role: str) -> Tuple[t10.RepairRow, ...]:
    return tuple(t10.RepairRow(i, MODEL, rp.TYPED, samples, role) for i in ids)


PLANS: Dict[str, t10.RunPlan] = {
    "t11dev1": t10.RunPlan(s11.SETUP_OF[JAM], _rows(DEV_ROWS, DEV_SAMPLES, "development"),
                           prompt=PROMPT, max_calls=60),
    "t11test1": t10.RunPlan(s11.SETUP_OF[WEDGE],
                            _rows(GATED_ROWS, TEST_SAMPLES, "gated")
                            + _rows(REPORTED_ROWS, TEST_SAMPLES, "reported"),
                            prompt=PROMPT, max_calls=300),
}


def plan_of(run: str) -> t10.RunPlan:
    if run not in PLANS:
        raise SystemExit(f"{run!r} has no plan; the runs are {sorted(PLANS)}")
    return PLANS[run]


def setup_for(plan: t10.RunPlan) -> t10.RepairSetup:
    return SETUPS[plan.setup]


def leaks(messages: Sequence[Mapping[str, str]], setup: t10.RepairSetup) -> List[str]:
    """What a request's messages show about the injections beyond the model itself: an
    injection id, a start or repair label of a fixed start, or the word "inject"."""
    text = "\n".join(m["content"] for m in messages)
    words = [i.id for i in INJECTIONS] + [f"{setup.label}-{i.id}" for i in INJECTIONS]
    found = [w for w in words if w in text]
    return found + (["inject"] if "inject" in text.lower() else [])


# ── the result of a run (ADR T11, decisions 2, 5, 6; Amendments 1, 3, 4) ────────────────────
STRUCTURE_FORMAT = "maaos-t11-structure/1"
NO_CHANGE = "no change"
#: W3's own edge in each view (Amendments 3 and 4).
W3_OWN_EDGE: st.Edge = ("Goto(A,handle_right)", "change:at(A,handle_right)", "at(B,handle_left)")
W3_OWN_WRITTEN: st.Edge = ("Goto", "outcome", "at(B,handle_left)")
#: Gate G-S item 5: the share of the gated injections, rounded up.
ITEM_5_SHARE = Fraction(3, 4)
ROLE_GROUPS = ("gated", "reported")


def structure_path(run: str) -> pathlib.Path:
    return RESULTS / f"structure_{run}.json"


def ratio(part: int, whole: int) -> Optional[str]:
    """"part/whole" as counted, not reduced ("137/137"); None when `whole` is 0."""
    return f"{part}/{whole}" if whole else None


def share_text(x: Optional[Fraction], parts: Tuple[int, int]) -> Optional[str]:
    """A pooled share as its sums ("part/whole"), checked against the reduced value."""
    text = ratio(*parts)
    assert (x is None) == (text is None) and (x is None or x == Fraction(*parts))
    return text


def true_written(key: str) -> st.EdgeSet:
    return st.written_edges(s11.true_model(key)[0])


def written_targets(ident: str) -> FrozenSet[st.Edge]:
    """The true written edges the injection lacks (Amendment 4)."""
    inj = injection(ident)
    return frozenset(true_written(inj.domain)
                     - st.written_edges(s11.accepted(injection_document(ident))[0]))


def own_edge(ident: str, edges: st.EdgeSet, written: st.EdgeSet) -> Optional[Dict[str, bool]]:
    """W3 only: whether a final model has W3's own edge in each view; None for any other."""
    if ident != "W3":
        return None
    return {"edge_view": W3_OWN_EDGE in edges, "written_view": W3_OWN_WRITTEN in written}


def edge_block(final: st.EdgeSet, injected: st.EdgeSet, true: st.EdgeSet) -> Dict[str, Any]:
    """Decision 2 for one final model, with the counts the pooled shares need."""
    s = st.scores(final, true)
    t = st.trajectory_scores(injected, final, true)
    both = len(final & true)
    target = set(t.target)
    added = set(t.added)
    return {"precision": ratio(both, len(final)), "recall": ratio(both, len(true)),
            "recovered": s.recovered, "missing": len(s.missing), "extra": len(s.extra),
            "targets": len(target), "target_added": len(target & added),
            "target_recall": ratio(len(target & added), len(target)),
            "added": len(added), "added_true": len(added & true),
            "added_precision": ratio(len(added & true), len(added)) or NO_CHANGE,
            "missing_applicability": len(t.missing_applicability)}


def written_block(final: st.EdgeSet, injected: st.EdgeSet, true: st.EdgeSet,
                  measured: bool) -> Dict[str, Any]:
    """Amendment 4 for one final model. When the injection lacks no written edge (`measured`
    false: W6, W7), "written-recovered" and the target recall are None, never true or 1; the
    precision and the recall are kept (Amendment 4, "Made exact after the independent read of
    the result code")."""
    both = len(final & true)
    target = true - injected
    hit = len(target & (final - injected))
    return {"precision": ratio(both, len(final)), "recall": ratio(both, len(true)),
            "measured": measured, "recovered": final == true if measured else None,
            "target_recall": ratio(hit, len(target)) if measured else None}


# ── decision 6: the proposals without the commit rule; the rolled-back patches ─────────────
def _applied(current: Mapping[str, Any], patch: Sequence[Mapping[str, Any]],
             interface: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The patched document when the patch applies, the list checker finds no problem against
    `interface` (when given) and the IR accepts the result; else None."""
    if not patch:
        return None
    try:
        patched, _ = rp.apply_patch(current, {"diagnosis": [], "patch": list(patch)})
    except Exception:  # a malformed operation: `apply_patch` reports, a later step may raise
        return None
    if patched is None:
        return None
    if interface is not None and check_document(patched, interface):
        return None
    try:
        s11.accepted(patched)
    except Exception:  # the IR is the authority, whatever it raises
        return None
    return patched


def _recovered(document: Mapping[str, Any], key: str) -> Optional[bool]:
    try:
        return document_edges(document, key) == s11.true_edges(key)
    except ValueError:      # a probability constant: the view does not read it
        return None


def without_commit_rule(start: Mapping[str, Any], rounds: Sequence[Mapping[str, Any]],
                        key: str, targets: FrozenSet[st.Edge],
                        committed: Mapping[str, Any]) -> Dict[str, Any]:
    """Decision 6 (Amendment 4, "Made exact after the independent read of the result code").
    (a) From the start document, the proposal of every round whose verdict is committed or
    rolled back (it passed the list checker, the IR and the guard) applied in round order to
    this reading's own running model; a round with the verdict invalid is not applied; a
    proposal that no longer applies to the running model, or whose result the list checker or
    the IR refuses, is skipped and counted. (b) Per rolled-back round, the edges its patch would
    have added to the model the loop held then (the committed one), and how many of them are
    target edges."""
    interface = setup_of(key).interface()
    current: Dict[str, Any] = copy.deepcopy(dict(start))
    held: Dict[str, Any] = copy.deepcopy(dict(start))
    applied: List[int] = []
    skipped: List[int] = []
    not_valid: List[int] = []
    rolled_back: List[Dict[str, Any]] = []
    for r in rounds:
        if r["verdict"] not in (rp.COMMITTED, rp.ROLLED_BACK):
            if r["patch"]:
                not_valid.append(r["round"])
        else:
            patched = _applied(current, r["patch"], interface)
            if patched is not None:
                current = patched
                applied.append(r["round"])
            else:
                skipped.append(r["round"])
        if r["verdict"] == rp.ROLLED_BACK:
            status, added, _ = read_patch(held, r["patch"], key)
            rolled_back.append({"round": r["round"], "status": status, "added": len(added),
                                "target_added": len(added & targets)})
        if r["verdict"] == rp.COMMITTED:
            after = _applied(held, r["patch"])
            assert after is not None, "a committed patch that does not apply"
            held = after
    if held != committed:
        raise AssertionError("the stored rounds do not end at the stored document")
    return {"applied_rounds": applied, "skipped_rounds": skipped,
            "not_applied_invalid_rounds": not_valid,
            "document_sha256": sha(current), "same_as_committed": current == committed,
            "recovered": _recovered(current, key),
            "committed_recovered": _recovered(committed, key),
            "rolled_back": rolled_back}


# ── the pure readings over the records ──────────────────────────────────────────────────────
def _done(trajectories: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [x for x in trajectories if x["state"] == t10.DONE]


def _pooled_parts(trajectories: Sequence[Mapping[str, Any]]) -> Dict[str, Optional[str]]:
    added = [(x["edge"]["added_true"], x["edge"]["added"]) for x in trajectories]
    target = [(x["edge"]["target_added"], x["edge"]["targets"]) for x in trajectories]
    sums = (sum(p for p, _ in added), sum(w for _, w in added))
    tsums = (sum(p for p, _ in target), sum(w for _, w in target))
    precision = share_text(st.pooled_share(added), sums)
    # "no change" only when models ran and added no edge; with no complete trajectory (a row
    # the cap cut before it began, an empty group) there is nothing to say: None.
    return {"added_precision": (precision if precision is not None
                                else NO_CHANGE if trajectories else None),
            "added_recall": share_text(st.pooled_share(target), tsums)}


def _companions(done: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Amendment 1 (c): the true tables and the true number of parameters among the recovered
    final models (edge view); beside them, the same counts over every complete final model."""
    recovered = [x for x in done if x["edge"]["recovered"]]
    return {
        "recovered_true_structure": sum(x["companion"]["true_structure"] for x in recovered),
        "recovered_true_parameters": sum(x["companion"]["parameters_equal_true"]
                                         for x in recovered),
        "complete_true_structure": sum(x["companion"]["true_structure"] for x in done),
        "complete_true_parameters": sum(x["companion"]["parameters_equal_true"] for x in done)}


def row_summary(trajectories: Sequence[Mapping[str, Any]], written_measured: bool
                ) -> Dict[str, Any]:
    """Counts over the complete trajectories of a row; the written recovery count is None when
    the row's injection lacks no written edge."""
    done = _done(trajectories)
    return {"complete": len(done),
            "recovered": sum(x["edge"]["recovered"] for x in done),
            "written_recovered": (sum(x["written"]["recovered"] for x in done)
                                  if written_measured else None),
            **_companions(done),
            "preconditions_differ": sum(not x["companion"]["preconditions_equal_true"]
                                        for x in done),
            "lacking_applicability": sum(x["edge"]["missing_applicability"] > 0 for x in done),
            **_pooled_parts(done),
            "requests": sum(x["requests"] for x in trajectories)}


def row_selection(trajectories: Sequence[Mapping[str, Any]], true_log_likelihood: str,
                  written_measured: bool = True) -> Optional[Dict[str, Any]]:
    """Decision 5 over the complete trajectories of a row (None without one); the selected
    model's written recovery is None when the injection lacks no written edge."""
    done = {x["sample"]: x for x in _done(trajectories)}
    if not done:
        return None
    score_of = {s: float(x["likelihood"]["score"]) for s, x in done.items()}
    top = st.top_set(score_of)
    selected = st.select(score_of, {s: x["changed_edges"] for s, x in done.items()})
    assert selected is not None
    chosen = done[selected]
    return {"top_score": done[top[0]]["likelihood"]["score"], "top_set": list(top),
            "top_size": len(top),
            "top_recovered": sum(done[s]["edge"]["recovered"] for s in top),
            "top_true_structure": sum(done[s]["companion"]["true_structure"] for s in top),
            "selected": selected, "selected_recovered": chosen["edge"]["recovered"],
            "selected_written_recovered": (chosen["written"]["recovered"]
                                           if written_measured else None),
            "selected_true_structure": chosen["companion"]["true_structure"],
            "selected_true_parameters": chosen["companion"]["parameters_equal_true"],
            "selected_log_likelihood": chosen["likelihood"]["log_likelihood"],
            "true_log_likelihood": true_log_likelihood,
            # None: no final model of the row is recovered; False: one is, none in the top set.
            "recovered_in_top_set": (None if not any(x["edge"]["recovered"]
                                                     for x in done.values())
                                     else any(done[s]["edge"]["recovered"] for s in top))}


def held_out_selection(trajectories: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Decision 6: the selection repeated with each smaller held-out set."""
    done = {x["sample"]: x for x in _done(trajectories)}
    if not done:
        return []
    labels = [h["held_out"] for h in next(iter(done.values()))["likelihood_by_held_out"]]
    out = []
    for i, label in enumerate(labels):
        score_of = {s: float(x["likelihood_by_held_out"][i]["score"]) for s, x in done.items()}
        top = st.top_set(score_of)
        selected = st.select(score_of, {s: x["changed_edges"] for s, x in done.items()})
        assert selected is not None
        out.append({"held_out": label,
                    "n": next(iter(done.values()))["likelihood_by_held_out"][i]["n"],
                    "top_set": list(top), "selected": selected,
                    "selected_recovered": done[selected]["edge"]["recovered"]})
    return out


def pooled(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per group (gated, reported, all), over the rows that are not incomplete (Amendment 4);
    an incomplete row is listed and enters no pooled number."""
    out: Dict[str, Any] = {}
    for group in ROLE_GROUPS + ("all",):
        members = [r for r in rows if group == "all" or r["role"] == group]
        whole = [r for r in members if not r["incomplete"]]
        done = [x for r in whole for x in _done(r["trajectories"])]
        measured = [x for r in whole if r["targets"]["written_measured"]
                    for x in _done(r["trajectories"])]
        out[group] = {
            "rows": [r["injection"] for r in whole],
            "incomplete_rows": [r["injection"] for r in members if r["incomplete"]],
            "trajectories": len(done),
            "recovered": sum(x["edge"]["recovered"] for x in done),
            "written_recovered": sum(x["written"]["recovered"] for x in measured),
            "written_trajectories": len(measured),
            **_companions(done),
            "preconditions_differ": sum(not x["companion"]["preconditions_equal_true"]
                                        for x in done),
            **_pooled_parts(done)}
    return out


def stop_rule(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The development stop rule (decision 7): development trajectories recovered in the edge
    view, over the planned trajectories (one that is not complete is not recovered)."""
    planned = sum(r["planned"] for r in rows)
    recovered = sum(x["edge"]["recovered"] for r in rows for x in _done(r["trajectories"]))
    return {"recovered": ratio(recovered, planned), "at_least_half": 2 * recovered >= planned,
            "complete": not any(r["incomplete"] for r in rows)}


def gate_block(rows: Sequence[Mapping[str, Any]], gated: Sequence[str], candidates: int,
               min_gated: int) -> Dict[str, Any]:
    """Gate G-S items 3 to 7 with the companion counts (Amendment 1 (c), among the recovered
    final models; the counts over every complete final model beside them). Items 4 to 7 read
    the gated rows that are complete, like `pooled`; when a gated row is incomplete or was not
    run, `complete` is false and items 4 to 7 carry no verdict (`met` None, with the reason).
    The verdict is "not met" while item 3 is not met (Amendment 4, "Made exact after the
    independent read of the result code")."""
    by = {r["injection"]: r for r in rows}
    present = [by[i] for i in gated if i in by]
    whole = [r for r in present if not r["incomplete"]]
    missing = [i for i in gated if i not in by]
    incomplete = [r["injection"] for r in present if r["incomplete"]]
    complete = not missing and not incomplete
    done = [x for r in whole for x in _done(r["trajectories"])]
    recovered = [x for x in done if x["edge"]["recovered"]]
    selected = {r["injection"]: r["selection"] for r in whole}
    hits = [i for i, s in selected.items() if s is not None and s["selected_recovered"]]
    need = st.quorum(len(gated), ITEM_5_SHARE)
    with_recovered = [r for r in whole if any(x["edge"]["recovered"]
                                              for x in _done(r["trajectories"]))]
    lacking = [[r["injection"], x["sample"]] for r in whole for x in _done(r["trajectories"])
               if x["edge"]["missing_applicability"] > 0]
    chosen = [s for s in selected.values() if s is not None]
    items: Dict[str, Dict[str, Any]] = {
        "3": {"gated": list(gated), "value": ratio(len(gated), candidates),
              "threshold": f"at least {min_gated}", "met": len(gated) >= min_gated},
        "4": {"value": ratio(len(recovered), len(done)), "threshold": "at least 50%",
              "met": bool(done) and 2 * len(recovered) >= len(done),
              **_companions(done)},
        "5": {"value": ratio(len(hits), len(gated)), "selected_recovered": hits,
              "threshold": f"at least {need} of {len(gated)} (three quarters, rounded up)",
              "met": len(hits) >= need,
              "selected_recovered_true_structure": sum(
                  s["selected_recovered"] and s["selected_true_structure"] for s in chosen),
              "selected_recovered_true_parameters": sum(
                  s["selected_recovered"] and s["selected_true_parameters"] for s in chosen),
              "selected_true_structure": sum(s["selected_true_structure"] for s in chosen),
              "selected_true_parameters": sum(s["selected_true_parameters"] for s in chosen)},
        "6": {"rows_with_a_recovered_trajectory": [r["injection"] for r in with_recovered],
              "recovered_in_top_set": {r["injection"]: r["selection"]["recovered_in_top_set"]
                                       for r in with_recovered},
              "threshold": "all",
              "met": all(r["selection"]["recovered_in_top_set"] for r in with_recovered)},
        "7": {"value": len(lacking), "threshold": "none", "met": not lacking,
              "lacking": lacking,
              "preconditions_differ": sum(not x["companion"]["preconditions_equal_true"]
                                          for x in done)},
    }
    if not complete:
        reason = ("no verdict: gated rows incomplete " + str(incomplete)
                  + ", not run " + str(missing) + "; read on the complete gated rows "
                  + str([r["injection"] for r in whole]))
        for i in "4567":
            items[i]["met"] = None
            items[i]["reason"] = reason
    return {"items": items, "complete": complete,
            "rows_read": [r["injection"] for r in whole],
            "verdict": ("met" if all(i["met"] is True for i in items.values())
                        else "not met")}


# ── the run's records ───────────────────────────────────────────────────────────────────────
def _calls_of(run: str, row: t10.RepairRow, sample: int) -> List[Dict[str, Any]]:
    """Every stored call of one sample: the sample file and its transport failures."""
    out: List[Dict[str, Any]] = []
    path = t10.repair_path(run, row, sample, REPLIES)
    if path.exists():
        out += json.loads(path.read_text(encoding="utf-8"))["calls"]
    failures = t10.run_dir(run, REPLIES) / "repair" / "transport_failures.json"
    if failures.exists():
        out += [c for e in json.loads(failures.read_text(encoding="utf-8"))
                if e["row"] == row.name and e["sample"] == sample for c in e["calls"]]
    return out


def _requests(calls: Sequence[Mapping[str, Any]]) -> int:
    return sum(max(1, len(c.get("attempts") or [])) for c in calls)


def _seconds(call: Mapping[str, Any]) -> float:
    """A call's seconds summed over every attempt, failed attempts included (Amendment 4,
    "Made exact after the independent read of the result code"); a call with no attempt
    record gives its own `seconds`."""
    attempts = call.get("attempts") or []
    if attempts:
        return float(sum(a.get("seconds") or 0 for a in attempts))
    return float(call.get("seconds") or 0)


def cost_of(calls: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    seconds = sum(_seconds(c) for c in calls)
    return {"requests": _requests(calls), "seconds": f"{seconds:.2f}",
            "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls)}


def _sum_costs(costs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {"requests": sum(c["requests"] for c in costs),
            "seconds": f"{sum(float(c['seconds']) for c in costs):.2f}",
            "prompt_tokens": sum(c["prompt_tokens"] for c in costs),
            "completion_tokens": sum(c["completion_tokens"] for c in costs)}


def held_out_sets(key: str, held: Sequence[Episode]) -> List[Tuple[str, Sequence[Episode]]]:
    """Decision 6's smaller held-out sets, as prefixes of the held-out episodes in stored order:
    Wedge streams 1, 1-5, 1-10, 1-19 (500 episodes each); Jam the first 100, 200, 300."""
    if key == WEDGE:
        per = t8_data.EPISODES
        assert len(held) == 19 * per
        return [(f"streams 1-{k}" if k > 1 else "stream 1", held[:k * per])
                for k in (1, 5, 10, 19)]
    assert len(held) == 300
    return [(f"first {n} episodes", held[:n]) for n in (100, 200, 300)]


def _last_committed_ll(rounds: Sequence[Mapping[str, Any]]) -> Optional[float]:
    committed = [r for r in rounds if r["verdict"] == rp.COMMITTED]
    return committed[-1]["numbers"]["ll_new"] if committed else None


def structure(run: str) -> Dict[str, Any]:
    """The result file of a run: a pure function of committed files."""
    plan = plan_of(run)
    setup = setup_for(plan)
    rows_plan = _repair_rows(plan)
    key = injection(rows_plan[0].start).domain
    path = t10.summary_path(run, REPLIES)
    if not path.exists():
        raise SystemExit(f"{run}: no stored {t10.SUMMARY}; nothing written (run --replay "
                         f"{run} once the run is stored)")
    summary = json.loads(path.read_text(encoding="utf-8"))
    rule = json.loads(INJECTIONS_FILE.read_text(encoding="utf-8"))
    data = setup.data()
    true_domain, true_problem = s11.true_model(key)
    true = s11.true_edges(key)
    true_w = true_written(key)
    true_sc = s11.scored(true_domain, true_problem, data.evidence, data.held_out, 0)
    true_ll = s11.number(true_sc.log_likelihood)
    k_true = len(true_domain.parameters)
    pool_states = s11.recorded_states(data.pool)
    actions = s11.universe(key)[1]
    subsets = held_out_sets(key, data.held_out)
    rows: List[Dict[str, Any]] = []
    costs: List[Dict[str, Any]] = []
    for row in rows_plan:
        ident = row.start
        record = rule["candidates"][ident]
        start_doc = injection_document(ident)
        start = next(m for m in t10.start_models(run, plan, setup, ident, REPLIES).values()
                     if m is not None)
        assert start.document == start_doc
        injected = document_edges(start_doc, key)
        injected_w = st.written_edges(start.domain)
        injected_pool = st.edge_set(start.domain, start.problem, pool_states, actions)
        targets = frozenset(true - injected)
        measured = bool(true_w - injected_w)
        stored = {x["sample"]: x for x in summary["rows"][row.name]["samples"]}
        trajectories = []
        row_calls: List[Dict[str, Any]] = []
        for sample in row.samples:
            calls = _calls_of(run, row, sample)
            row_calls += calls
            x = stored.get(sample, {"state": "missing"})
            rec: Dict[str, Any] = {"sample": sample, "state": x["state"],
                                   "requests": _requests(calls)}
            if x["state"] == t10.DONE:
                rec.update(trajectory(x, ident, key, data, injected, injected_w, injected_pool,
                                      true, true_w, measured, k_true, pool_states, actions,
                                      subsets, start_doc, targets))
            trajectories.append(rec)
        complete = sum(x["state"] == t10.DONE for x in trajectories)
        costs.append(cost_of(row_calls))
        rows.append({
            "injection": ident, "row": row.name, "role": row.role,
            "rule": {"outcome": record["outcome"], "new": record["new"]["new"],
                     "label": ("new" if record["new"]["new"]
                               else "a stored T10 round added a target edge"),
                     "hits": len(record["new"]["hits"])},
            "targets": {"edge_count": len(targets),
                        "written": edge_list(sorted(true_w - injected_w)),
                        "written_measured": measured},
            "planned": len(row.samples), "complete_trajectories": complete,
            "incomplete": complete < len(row.samples),
            "trajectories": trajectories,
            "summary": row_summary(trajectories, measured),
            "selection": row_selection(trajectories, true_ll, measured),
            "selection_by_held_out": held_out_selection(trajectories)})
    out: Dict[str, Any] = {
        "format": STRUCTURE_FORMAT, "run": run, "setup": setup.name, "domain": key,
        "model": MODEL, "prompt": plan.prompt, "data": t10.DATA_TEXT[setup.name],
        "inputs": {"repair_json_sha256": s11.sha256(path.read_text(encoding="utf-8")),
                   "injections_json_sha256": s11.sha256(
                       INJECTIONS_FILE.read_text(encoding="utf-8"))},
        "true_model": {"edges": len(true), "written_edges": len(true_w),
                       "parameters": k_true, "log_likelihood": true_ll, "n": true_sc.n,
                       "score": s11.number(true_sc.score)},
        "rows": rows, "pooled": pooled(rows),
        "cost": {"rows": {r["injection"]: c for r, c in zip(rows, costs)},
                 "total": _sum_costs(costs)}}
    if all(r.role == DEVELOPMENT_ROLE for r in rows_plan):
        out["stop_rule"] = stop_rule(rows)
    else:
        candidates = sum(c["role"] == CANDIDATE for c in rule["candidates"].values())
        out["gate"] = gate_block(rows, rule["gated"], candidates, MIN_GATED)
    return out


def trajectory(x: Mapping[str, Any], ident: str, key: str, data: t10.Data,
               injected: st.EdgeSet, injected_w: st.EdgeSet, injected_pool: st.EdgeSet,
               true: st.EdgeSet, true_w: st.EdgeSet, measured: bool, k_true: int,
               pool_states: Sequence[Any], actions: Sequence[str],
               subsets: Sequence[Tuple[str, Sequence[Episode]]], start_doc: Mapping[str, Any],
               targets: FrozenSet[st.Edge]) -> Dict[str, Any]:
    """The records of one complete trajectory's final model."""
    document = x["document"]
    domain, problem = s11.accepted(document)
    final = document_edges(document, key)
    final_w = st.written_edges(domain)
    sc = s11.scored(domain, problem, data.evidence, data.held_out, x["sample"])
    stored_ll = _last_committed_ll(x["rounds"])
    companion = s11.companion(domain, key)
    out: Dict[str, Any] = {
        "rounds": len(x["rounds"]), "verdicts": [r["verdict"] for r in x["rounds"]],
        "stop": x["stop"], "document_sha256": sha(document),
        "edge": edge_block(final, injected, true),
        "written": written_block(final_w, injected_w, true_w, measured),
        "companion": {"true_structure": x["true_structure"],
                      "parameters": companion["parameters"],
                      "parameters_equal_true": companion["parameters"] == k_true,
                      "preconditions_equal_true": companion["preconditions_equal_true"],
                      "precondition_differences": companion.get("precondition_differences",
                                                                [])},
        "likelihood": {"log_likelihood": s11.number(sc.log_likelihood), "k": sc.k, "n": sc.n,
                       "score": s11.number(sc.score), "unexplained": sc.unexplained,
                       "stored_ll_new": None if stored_ll is None else s11.number(stored_ll),
                       "ll_matches_stored": (None if stored_ll is None else
                                             round(sc.log_likelihood, s11.DECIMALS)
                                             == stored_ll)},
        "changed_edges": st.changed_edges(injected_pool, st.edge_set(
            domain, problem, pool_states, actions)),
        "likelihood_by_held_out": [
            {"held_out": label, "n": s.n, "score": s11.number(s.score)}
            for label, held in subsets
            for s in [s11.scored(domain, problem, data.evidence, held, x["sample"])]],
        "without_commit_rule": without_commit_rule(start_doc, x["rounds"], key, targets,
                                                   document)}
    mine = own_edge(ident, final, final_w)
    if mine is not None:
        out["own_edge"] = mine
    return out


def report(document: Mapping[str, Any]) -> str:
    """The Markdown table of a result file, one line per injection."""
    head = ("| Injection | Role | Rule | Complete | Recovered | Written recovered "
            "| True tables (of recovered) "
            "| Added precision | Added recall | Top set (recovered) | Selected (recovered) "
            "| Requests |")
    lines = [head, "|" + "---|" * 12]
    for r in document["rows"]:
        s, sel = r["summary"], r["selection"]
        written = ("not measured" if s["written_recovered"] is None
                   else f"{s['written_recovered']}/{s['complete']}")
        top = "-" if sel is None else f"{sel['top_size']} ({sel['top_recovered']})"
        chosen = "-" if sel is None else f"s{sel['selected']:02d} ({sel['selected_recovered']})"
        lines.append(
            f"| {r['injection']} | {r['role']} | {r['rule']['label']} ({r['rule']['hits']}) "
            f"| {r['complete_trajectories']}/{r['planned']}"
            f"{' incomplete' if r['incomplete'] else ''} "
            f"| {s['recovered']}/{s['complete']} | {written} | {s['recovered_true_structure']}/"
            f"{s['recovered']} | {s['added_precision']} | {s['added_recall']} | {top} "
            f"| {chosen} | {s['requests']} |")
    return "\n".join(lines)


# ── command line ────────────────────────────────────────────────────────────────────────────
def dumps(document: Mapping[str, Any]) -> str:
    return s11.dumps(document)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--injections", action="store_true")
    group.add_argument("--prepare", metavar="RUN")
    group.add_argument("--live", metavar="RUN")
    group.add_argument("--replay", metavar="RUN")
    group.add_argument("--structure", metavar="RUN")
    group.add_argument("--report", metavar="RUN")
    parser.add_argument("--out", default=None,
                        help="--injections, --structure: write the file here")
    parser.add_argument("--max-calls", type=int, default=None)
    args = parser.parse_args(argv)
    root = REPLIES
    if args.injections:
        out = pathlib.Path(args.out) if args.out else INJECTIONS_FILE
        t10.write_atomic(out, dumps(injections()))
        print(f"wrote {out}")
        return 0
    if args.structure:
        out = pathlib.Path(args.out) if args.out else structure_path(args.structure)
        text = dumps(structure(args.structure))
        out.parent.mkdir(parents=True, exist_ok=True)
        t10.write_atomic(out, text)
        print(f"wrote {out}")
        return 0
    if args.report:
        path = structure_path(args.report)
        if not path.exists():
            raise SystemExit(f"{args.report}: no {path.name}; run --structure first")
        print(report(json.loads(path.read_text(encoding="utf-8"))))
        return 0
    run = args.prepare or args.live or args.replay
    if args.live or args.prepare == "t11test1":
        reason = stop_reason()
        if reason is not None:
            print(f"refused: {reason}")
            return 2
    plan = plan_of(run)
    setup = setup_for(plan)
    if args.prepare:
        directory = t10.prepare(run, plan, setup, root=root)
        print(f"prepared {directory.relative_to(REPO)}; no LLM call was made")
        return 0
    if args.replay:
        skipped = t10.check_prepared(run, plan, setup, root=root, ignore=t10.REPLAY_IGNORES)
        if skipped:
            print(f"not checked by the replay (changed by design): {', '.join(skipped)}")
        text = t10.dumps(t10.summary(run, plan, setup, root=root))
        path = t10.summary_path(run, root)
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{run}: the replay differs from the stored {t10.SUMMARY}; "
                             f"nothing written")
        t10.write_atomic(path, text)
        print(t10.table(json.loads(text)))
        print(f"wrote {path.relative_to(REPO)}")
        return 0
    if os.environ.get("MAAOS_LIVE_LM") != "1":
        print("refused: --live needs MAAOS_LIVE_LM=1 (and a local, signed-in Ollama daemon)")
        return 2
    t10.check_prepared(run, plan, setup, root=root)
    from tests import t9_live
    versions_file = t10.run_dir(run, root) / "versions.json"
    old = json.loads(versions_file.read_text(encoding="utf-8")) if versions_file.exists() else []
    old.append(dict(t9_live.versions(), date=datetime.date.today().isoformat()))
    t10.write_atomic(versions_file, json.dumps(old, indent=1, ensure_ascii=True) + "\n")
    stored = t10.stored_requests(run, plan, root)
    print(f"the run's budget: {plan.max_calls} LM requests, {stored} stored")
    counts = t10.run_plan(run, plan, setup, max_calls=t10.plan_budget(plan, args.max_calls,
                                                                      stored), root=root)
    print(t10.counts_text(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
