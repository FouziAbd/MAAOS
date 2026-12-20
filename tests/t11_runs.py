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
    parser.add_argument("--out", default=None, help="--injections: write the file here")
    parser.add_argument("--max-calls", type=int, default=None)
    args = parser.parse_args(argv)
    root = REPLIES
    if args.injections:
        out = pathlib.Path(args.out) if args.out else INJECTIONS_FILE
        t10.write_atomic(out, dumps(injections()))
        print(f"wrote {out}")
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
