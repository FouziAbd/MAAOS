"""Phase T11 harness: the structure view on stored models (not a test module).

ADR `docs/decisions/T11_STRUCTURE_LEARNING.md`, decisions 1, 2, 5 and 6 (the development
reading); gate G-S in `docs/thesis/THESIS_IMPLEMENTATION.md`. Standard library, `pomdp`,
`shared` and `tests.*`; no dspy.

    universe(key)       the true model's reachable literal states of "wedge" (CoopGrid-Wedge-PO)
                        or "jam" (CoopGrid-Jam-PO r2), and the action list: every typed
                        grounding of the domain's interface (ADR T11, Amendment 1 (b))
    precondition_differences(domain, true)
                        the written preconditions per skill, as sets, against the true model's
    rewrites(key)       the true model rewritten without a change of meaning
    known_cases()       the wedge models the edge view must find wrong (gate item 2)
    development()       the development reading, `docs/thesis/results/t11/development.json`:
                        a pure function of committed files (no timestamp, path or host name)

    python -B -m tests.t11_structure --development [--out FILE]
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import itertools
import json
import pathlib
import sys
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pomdp import repair as rp
from pomdp import structure as st
from pomdp.fit import Episode, fit_parameters
from pomdp.generation import Stamp, accept
from pomdp.ground import Grounding, State, sorted_states
from pomdp.reference import ReferenceModel
from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion
from tests import fixture_ir_coopgrid_jam_po as jam_fixture
from tests import fixture_ir_coopgrid_wedge_po as wedge_fixture
from tests import t5_artifacts
from tests import t9_curves as t9
from tests import t10_repair as t10

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "thesis" / "results" / "t11"
DEVELOPMENT = RESULTS / "development.json"
FORMAT = "maaos-t11-development/1"
DECIMALS = 6

WEDGE, JAM = "wedge", "jam"
#: The T10 runs, in report order, and the domain each was run on.
T10_RUNS = ("t10dev1", "t10dev2", "t10test1", "t10test2")
#: The T9 runs whose accepted candidates are read (`tests.t9_curves.llm_sets`).
T9_RUNS = ("test1", "test1b")
#: The control rows of `t10test1` read by the selection (gate items 4 to 6, development).
SELECTION_RUN = "t10test1"
CONTROL_ROWS = (f"{t10.CONTROL}/{rp.TYPED}", f"{t10.CONTROL}/{rp.PROSE}")
#: `t10test1`'s typed sample 4 of the gated model (gate item 2).
SAMPLE_4 = ("t10test1", f"{t10.GATED}/{rp.TYPED}", 4)

STAMP = Stamp(ModelVersion(0, "t11-structure"), "a model read by the T11 structure view")


# ── the true models and their universes ─────────────────────────────────────────────────────
def true_model(key: str) -> Tuple[DomainIR, ProblemIR]:
    if key == WEDGE:
        return wedge_fixture.DOMAIN, wedge_fixture.PROBLEM
    if key == JAM:
        return t5_artifacts.true_model_r2(), jam_fixture.PROBLEM
    raise ValueError(f"unknown domain {key!r}")


def reachable(domain: DomainIR, problem: ProblemIR) -> Tuple[Tuple[State, ...], Tuple[str, ...]]:
    """The model's literal states reachable from its initial support (goal states are not
    expanded) and its ground action names; `tests.t9_curves.true_universe`'s construction."""
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    start = [s for s, _ in g.initial_support()]
    seen = set(start)
    queue = deque(start)
    while queue:
        state = queue.popleft()
        if g.is_goal(state):
            continue
        for action in g.actions:
            if m.applicable(state, action):
                for label, _ in m.outcomes(state, action):
                    post = m.apply(state, action, label)
                    if post not in seen:
                        seen.add(post)
                        queue.append(post)
    return tuple(sorted_states(list(seen))), tuple(a.name for a in g.actions)


#: The T10 setup of each domain: its interface fixes the action list (ADR T11, Amendment 1 (b)).
SETUP_OF = {WEDGE: "wedge_incomplete", JAM: "jam_incomplete"}


def interface_actions(interface: Mapping[str, Any]) -> Tuple[str, ...]:
    """Every typed grounding of the interface's skills over its constants and objects, in skill
    order then argument order (no precondition is read)."""
    objects = interface["domain"]["constants"] + interface["problem"].get("objects", [])
    by_type: Dict[str, List[str]] = {}
    for o in objects:
        by_type.setdefault(o["type"], []).append(o["name"])
    out = []
    for skill in interface["domain"]["skills"]:
        pools = [sorted(by_type.get(t, [])) for t in skill["parameter_types"]]
        out += [f"{skill['name']}({','.join(args)})" for args in itertools.product(*pools)]
    return tuple(out)


@functools.lru_cache(maxsize=None)
def true_actions(key: str) -> Tuple[str, ...]:
    """The true model's ground actions (static preconditions applied); not the scoring list."""
    return reachable(*true_model(key))[1]


@functools.lru_cache(maxsize=None)
def universe(key: str) -> Tuple[Tuple[State, ...], Tuple[str, ...]]:
    """`U` and `A` of the scores and of the selection's count: the true model's reachable
    literal states, and every typed grounding of the domain's interface (Amendment 1 (b))."""
    states, _ = reachable(*true_model(key))
    return states, interface_actions(t10.SETUPS[SETUP_OF[key]].interface())


@functools.lru_cache(maxsize=None)
def true_edges(key: str) -> st.EdgeSet:
    return st.edge_set(*true_model(key), *universe(key))


def edges_of(domain: DomainIR, problem: ProblemIR, key: str) -> st.EdgeSet:
    return st.edge_set(domain, problem, *universe(key))


def accepted(document: Mapping[str, Any]) -> Tuple[DomainIR, ProblemIR]:
    return accept(document, STAMP)


def document_scores(document: Mapping[str, Any], key: str) -> st.Scores:
    return st.scores(edges_of(*accepted(document), key), true_edges(key))


# ── rewrites without a change of meaning (gate item 2) ──────────────────────────────────────
def _skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _rename_parameter(node: Any, old: str, new: str) -> Any:
    if isinstance(node, dict):
        if node == {"parameter": old}:
            return {"parameter": new}
        return {k: _rename_parameter(v, old, new) for k, v in node.items()}
    if isinstance(node, list):
        return [_rename_parameter(v, old, new) for v in node]
    return node


def rewrites(key: str) -> Dict[str, Dict[str, Any]]:
    """The true model, written as the LLM writes a model, three times rewritten:

    - `swapped_cases`: `Goto`'s two refusal cases swapped; they cannot both hold (one needs
      `agent = A`, the other `agent = B`);
    - `unused_outcome`: `CooperateOpen` declares an outcome `slip` (it deletes `at(agent, *)`)
      that no case reaches;
    - `renamed_parameter`: `pull_success` renamed `a_pull_success`, which moves it first in the
      sorted order and so changes every stand-in value."""
    true = t9.written(*true_model(key))
    swapped = copy.deepcopy(true)
    cases = _skill(swapped, "Goto")["outcome_cases"]
    cases[0], cases[1] = cases[1], cases[0]
    unused = copy.deepcopy(true)
    _skill(unused, "CooperateOpen")["outcomes"].append(
        {"label": "slip", "effects": [{"predicate": {"name": "at", "args": ["agent", "*"]},
                                       "positive": False}]})
    renamed = _rename_parameter(true, "pull_success", "a_pull_success")
    for q in renamed["domain"]["parameters"]:
        if q["name"] == "pull_success":
            q["name"] = "a_pull_success"
    return {"swapped_cases": swapped, "unused_outcome": unused, "renamed_parameter": renamed}


# ── the stored models ───────────────────────────────────────────────────────────────────────
def summary_of(run: str) -> Dict[str, Any]:
    return json.loads(t10.summary_path(run).read_text(encoding="utf-8"))


def domain_key(run: str) -> str:
    return WEDGE if t10.SETUPS[t10.plan_of(run).setup].generation.test_domain else JAM


def stored_document(run: str, row: str, sample: int) -> Dict[str, Any]:
    [rec] = [x for x in summary_of(run)["rows"][row]["samples"] if x["sample"] == sample]
    return rec["document"]


def known_cases() -> Dict[str, Dict[str, Any]]:
    """The wedge models that each lack at least one true edge (gate item 2), as documents."""
    docs = t9.stand_in_documents()
    return {"never_wedges": docs["never_wedges"], "one_shake": docs["one_shake"],
            "inspect_anywhere": docs["inspect_anywhere"],
            "inspect_at_handle": docs["inspect_at_handle"],
            "control": t10.control_document(),
            "t10test1_typed_s04": stored_document(*SAMPLE_4)}


# ── the records ─────────────────────────────────────────────────────────────────────────────
def fraction(x: Optional[Fraction]) -> Optional[str]:
    return None if x is None else f"{x.numerator}/{x.denominator}"


def number(x: float) -> str:
    return f"{x:.{DECIMALS}f}"


def edge_list(edges: Sequence[st.Edge]) -> List[List[str]]:
    return [list(e) for e in sorted(edges)]


def score_record(s: st.Scores, *, lists: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "edges": s.edges, "true_edges": s.true_edges, "precision": fraction(s.precision),
        "recall": fraction(s.recall), "recovered": s.recovered, "missing": len(s.missing),
        "extra": len(s.extra), "missing_applicability": edge_list(s.missing_applicability)}
    if lists:
        out["missing_edges"] = edge_list(s.missing)
        out["extra_edges"] = edge_list(s.extra)
    return out


def known_reading() -> Dict[str, Any]:
    """(a) the stand-in values, the rewrites of both true models, the known cases, and r1."""
    out: Dict[str, Any] = {
        "stand_in_values": {name: fraction(v) for name, v in st.stand_in_values(
            f"p{i:02d}" for i in range(12)).items()},
        "true_models": {}, "known_cases": {}}
    for key in (WEDGE, JAM):
        states, actions = universe(key)
        out["true_models"][key] = {
            "states": len(states), "actions": len(actions),
            "true_actions": len(true_actions(key)), "edges": len(true_edges(key)),
            "parameters": len(true_model(key)[0].parameters),
            "rewrites": {name: score_record(document_scores(doc, key), lists=True)
                         for name, doc in rewrites(key).items()}}
    for name, doc in known_cases().items():
        out["known_cases"][name] = score_record(document_scores(doc, WEDGE), lists=True)
    out["jam_r1"] = score_record(st.scores(edges_of(t5_artifacts.R1, jam_fixture.PROBLEM, JAM),
                                           true_edges(JAM)), lists=True)
    return out


def literal_text_of(predicate: Any) -> str:
    return f"{predicate.name}({','.join(predicate.args)})"


def precondition_differences(domain: DomainIR, true: DomainIR) -> List[Tuple[str, str, str, str]]:
    """The written preconditions, positive and negative, per skill, as sets, against the true
    model's (Amendment 1 (c)): every (skill, "positive"/"negative", literal, "removed"/"added"),
    sorted; empty when they are equal. A skill missing on one side has no preconditions there."""
    def sets(d: DomainIR) -> Dict[Tuple[str, str], frozenset]:
        out: Dict[Tuple[str, str], frozenset] = {}
        for s in d.skills:
            out[(str(s.name), "positive")] = frozenset(map(literal_text_of, s.preconditions))
            out[(str(s.name), "negative")] = frozenset(
                map(literal_text_of, s.negative_preconditions))
        return out
    mine, theirs = sets(domain), sets(true)
    diffs = []
    for skill, kind in sorted(set(mine) | set(theirs)):
        a, b = mine.get((skill, kind), frozenset()), theirs.get((skill, kind), frozenset())
        diffs += [(skill, kind, lit, "removed") for lit in sorted(b - a)]
        diffs += [(skill, kind, lit, "added") for lit in sorted(a - b)]
    return diffs


def _finals(run: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Every stored final model of a run's repair rows: (row, sample record), row order."""
    out = []
    for row, data in summary_of(run)["rows"].items():
        if data["row"]["kind"] != "repair":
            continue
        out += [(row, x) for x in data["samples"] if x.get("document") is not None]
    return out


def _repair_samples(run: str) -> int:
    return sum(len(d["samples"]) for d in summary_of(run)["rows"].values()
               if d["row"]["kind"] == "repair")


def companion(domain: DomainIR, key: str) -> Dict[str, Any]:
    """The number of parameters and the precondition comparison (Amendment 1 (c), (e))."""
    diffs = precondition_differences(domain, true_model(key)[0])
    out: Dict[str, Any] = {"parameters": len(domain.parameters),
                           "preconditions_equal_true": not diffs}
    if diffs:
        out["precondition_differences"] = [list(d) for d in diffs]
    return out


def finals_reading(run: str) -> Dict[str, Any]:
    """(b) the final models of a run, and (e) the agreement of recovered and true_structure,
    with the recovered-only models split by cause."""
    key = domain_key(run)
    k_true = len(true_model(key)[0].parameters)
    records: List[Dict[str, Any]] = []
    counts = {"recovered_and_true_structure": 0, "recovered_only": 0,
              "true_structure_only": 0, "neither": 0}
    causes = {"more_parameters_only": 0, "preconditions_differ_only": 0,
              "more_parameters_and_preconditions_differ": 0, "neither": 0}
    unexplained: List[Dict[str, Any]] = []
    disagreeing: List[Dict[str, Any]] = []
    for row, x in _finals(run):
        domain, problem = accepted(x["document"])
        s = st.scores(edges_of(domain, problem, key), true_edges(key))
        extra = companion(domain, key)
        rec = {"row": row, "sample": x["sample"], **score_record(s), **extra,
               "repaired": x["repaired"], "true_structure": x["true_structure"]}
        records.append(rec)
        same = x["true_structure"]
        counts["recovered_and_true_structure" if s.recovered and same else
               "recovered_only" if s.recovered else
               "true_structure_only" if same else "neither"] += 1
        if s.recovered != same:
            disagreeing.append({"row": row, "sample": x["sample"], "recovered": s.recovered,
                                "true_structure": same, **extra,
                                "missing_edges": edge_list(s.missing),
                                "extra_edges": edge_list(s.extra)})
        if s.recovered and not same:
            more = extra["parameters"] > k_true
            differ = not extra["preconditions_equal_true"]
            cause = ("more_parameters_and_preconditions_differ" if more and differ else
                     "more_parameters_only" if more else
                     "preconditions_differ_only" if differ else "neither")
            causes[cause] += 1
            if cause == "neither":
                unexplained.append({"row": row, "sample": x["sample"], **extra})
    samples = _repair_samples(run)
    return {"domain": key, "true_parameters": k_true, "samples": samples,
            "finals_count": len(records), "without_final_model": samples - len(records),
            "finals": records,
            "agreement": {"counts": counts, "recovered_only_by_cause": causes,
                          "recovered_only_unexplained": unexplained,
                          "disagreeing": disagreeing}}


def starts_reading(run: str) -> List[Dict[str, Any]]:
    """(c) the start models of a run's start rows, rebuilt as `tests.t10_repair` rebuilds them."""
    plan = t10.plan_of(run)
    setup = t10.SETUPS[plan.setup]
    key = domain_key(run)
    out = []
    for row in plan.start_rows:
        for sample, start in sorted(t10.start_models(run, plan, setup, row.row).items()):
            if start is None:
                out.append({"row": row.row, "sample": sample, "usable": False})
                continue
            s = st.scores(edges_of(start.domain, start.problem, key), true_edges(key))
            out.append({"row": row.row, "sample": sample, "usable": True,
                        "precision": fraction(s.precision), "recall": fraction(s.recall),
                        "recovered": s.recovered})
    return out


def t9_reading(run: str) -> List[Dict[str, Any]]:
    """(d) T9's accepted candidates of a run (`tests.t9_curves.llm_sets`)."""
    out = []
    for cset in t9.llm_sets(run):
        for c in cset.candidates:
            s = st.scores(edges_of(c.domain, c.problem, WEDGE), true_edges(WEDGE))
            out.append({"set": cset.name, "candidate": c.id, "precision": fraction(s.precision),
                        "recall": fraction(s.recall), "recovered": s.recovered})
    return out


# ── (f) the selection on the control rows; the mixed rows ───────────────────────────────────
def recorded_states(episodes: Sequence[Episode]) -> Tuple[State, ...]:
    """Every `initial`, `pre` and `post` state of the episodes, in the deterministic order."""
    seen = set()
    for e in episodes:
        seen.add(e.initial)
        for t in e.transitions:
            seen.add(t.pre)
            seen.add(t.post)
    return tuple(sorted_states(list(seen)))


@dataclass(frozen=True)
class Scored:
    sample: int
    log_likelihood: float
    unexplained: int
    k: int
    n: int
    score: float


def scored(domain: DomainIR, problem: ProblemIR, evidence: Sequence[Episode],
           held: Sequence[Episode], sample: int) -> Scored:
    """The held-out numbers of the model fitted on the evidence episodes (`pomdp.repair`)."""
    fit = fit_parameters(domain, problem, evidence, version=ModelVersion(1, "t11-selection-fit"))
    h = rp.held_out(fit.domain, problem, held)
    k = len(domain.parameters)
    return Scored(sample, h.log_likelihood, h.unexplained, k, h.transitions,
                  st.selection_score(h.log_likelihood, k, h.transitions))


def _last_committed_ll(rounds: Sequence[Mapping[str, Any]]) -> Optional[float]:
    committed = [r for r in rounds if r["verdict"] == rp.COMMITTED]
    return committed[-1]["numbers"]["ll_new"] if committed else None


def _scored_finals(run: str, row: str, data: t10.Data,
                   extra: Optional[Callable[[DomainIR, ProblemIR], Dict[str, Any]]] = None
                   ) -> Tuple[List[Dict[str, Any]], Dict[int, float]]:
    """Every stored final model of one row, scored as decision 5 scores it."""
    entries = []
    score_of: Dict[int, float] = {}
    for r, x in _finals(run):
        if r != row:
            continue
        domain, problem = accepted(x["document"])
        sc = scored(domain, problem, data.evidence, data.held_out, x["sample"])
        score_of[sc.sample] = sc.score
        stored = _last_committed_ll(x["rounds"])
        entry = {
            "sample": sc.sample, "log_likelihood": number(sc.log_likelihood),
            "unexplained": sc.unexplained, "k": sc.k, "n": sc.n, "score": number(sc.score),
            "recovered": st.scores(edges_of(domain, problem, WEDGE),
                                   true_edges(WEDGE)).recovered,
            "true_structure": x["true_structure"], "repaired": x["repaired"],
            **companion(domain, WEDGE),
            "stored_ll_new": None if stored is None else number(stored),
            "ll_matches_stored": (None if stored is None
                                  else round(sc.log_likelihood, DECIMALS) == stored)}
        if extra is not None:
            entry.update(extra(domain, problem))
        entries.append(entry)
    return entries, score_of


def _composition(entries: Sequence[Mapping[str, Any]], top: Sequence[int]) -> Dict[str, Any]:
    chosen = [e for e in entries if e["sample"] in top]
    return {"top_set": list(top), "top_size": len(top),
            "top_recovered": sum(e["recovered"] for e in chosen),
            "top_true_structure": sum(e["true_structure"] for e in chosen),
            "top_repaired": sum(e["repaired"] for e in chosen),
            "top_preconditions_equal_true": sum(e["preconditions_equal_true"] for e in chosen)}


def selection_reading() -> Dict[str, Any]:
    """(f) per control row of `t10test1`: every final model's score, the top set, the selected
    sample; and the cross-check of the held-out log-likelihood against the stored rounds."""
    setup = t10.SETUPS[t10.plan_of(SELECTION_RUN).setup]
    data = setup.data()
    pool_states = recorded_states(data.pool)
    states, actions = universe(WEDGE)
    injection_domain, injection_problem = accepted(t10.control_document())
    injection_scored = scored(injection_domain, injection_problem, data.evidence,
                              data.held_out, 0)
    injection_pool = st.edge_set(injection_domain, injection_problem, pool_states, actions)

    def changed(domain: DomainIR, problem: ProblemIR) -> Dict[str, Any]:
        return {"changed_edges": st.changed_edges(
            injection_pool, st.edge_set(domain, problem, pool_states, actions))}
    rows: Dict[str, Any] = {}
    for row in CONTROL_ROWS:
        entries, score_of = _scored_finals(SELECTION_RUN, row, data, changed)
        by = {e["sample"]: e for e in entries}
        top = st.top_set(score_of)
        selected = st.select(score_of, {s: e["changed_edges"] for s, e in by.items()})
        rows[row] = {
            "finals": entries, **_composition(entries, top),
            "selected": selected,
            "selected_recovered": None if selected is None else by[selected]["recovered"],
            "selected_true_structure": (None if selected is None
                                        else by[selected]["true_structure"]),
            "recovered": sum(e["recovered"] for e in entries), "finals_count": len(entries),
            "recovered_in_top_set": (None if not any(e["recovered"] for e in entries)
                                     else any(by[s]["recovered"] for s in top))}
    return {
        "run": SELECTION_RUN, "injection": "control_document()",
        "injection_log_likelihood": number(injection_scored.log_likelihood),
        "injection_score": number(injection_scored.score),
        "pool_states": len(pool_states), "interface_actions": len(actions),
        "pool_states_equal_true_reachable": set(pool_states) == set(states),
        "rows": rows}


#: The typed rows that start from LLM-written models (Amendment 1 (e)).
MIXED_ROWS = (("t10test1", f"{t10.GATED}/{rp.TYPED}"), ("t10test2", f"{t10.GATED}/{rp.TYPED}"))


def _best(entries: Sequence[Mapping[str, Any]], recovered: bool) -> Optional[str]:
    values = [float(e["score"]) for e in entries if e["recovered"] == recovered]
    return number(max(values)) if values else None


def mixed_reading() -> Dict[str, Any]:
    """Amendment 1 (e): the scores and top sets of the mixed typed rows. No selected model:
    their samples start from different models."""
    data = t10.SETUPS[SETUP_OF[WEDGE]].data()
    out: Dict[str, Any] = {}
    for run, row in MIXED_ROWS:
        entries, score_of = _scored_finals(run, row, data)
        out[f"{run}/{row}"] = {
            "finals": entries, "finals_count": len(entries),
            "recovered": sum(e["recovered"] for e in entries),
            **_composition(entries, st.top_set(score_of)),
            "best_recovered_score": _best(entries, True),
            "best_not_recovered_score": _best(entries, False)}
    return out


def forecasts(selection: Mapping[str, Any]) -> Dict[str, Any]:
    """(g) the gate's forecasts of items 4 to 6, recomputed with the edge view (development)."""
    typed = selection["rows"][CONTROL_ROWS[0]]
    return {
        "note": "development reading on T10's control rows; not the gated measurement",
        "item_4_typed_control_recovered": f"{typed['recovered']}/{typed['finals_count']}",
        "item_5_selected_recovered": {row: r["selected_recovered"]
                                      for row, r in selection["rows"].items()},
        "item_6_recovered_in_top_set": {row: r["recovered_in_top_set"]
                                        for row, r in selection["rows"].items()}}


# ── the document ────────────────────────────────────────────────────────────────────────────
def t10_reading() -> Dict[str, Any]:
    """(b), (c), (e) for every T10 run; no episode data."""
    return {run: {**finals_reading(run), "starts": starts_reading(run)} for run in T10_RUNS}


def t9_part() -> Dict[str, Any]:
    """(d) for every T9 run; no episode data."""
    return {run: t9_reading(run) for run in T9_RUNS}


def development() -> Dict[str, Any]:
    selection = selection_reading()
    return {"format": FORMAT,
            "known": known_reading(),
            "t10": t10_reading(),
            "t9": t9_part(),
            "selection": selection,
            "mixed": mixed_reading(),
            "forecasts": forecasts(selection)}


def dumps(document: Mapping[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: Optional[Sequence[str]] = None,
         build: Callable[[], Dict[str, Any]] = development) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--development", action="store_true", required=True,
                        help="write the development reading")
    parser.add_argument("--out", default=str(DEVELOPMENT))
    args = parser.parse_args(argv)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t10.write_atomic(out, dumps(build()))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
