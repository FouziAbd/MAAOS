"""Thesis phase T11, the cleanup of DEBT-T10-WEAK-PRECONDITION: the quiet reading of the T10
test runs (not a test module).

ADR `docs/decisions/T10_REPAIR.md`, Amendment 7. An offline reading over committed files only:
no model is fitted or solved, no LLM is called, no Julia. It changes no T10 decision, threshold
or stored verdict; the reading is post hoc (the majority rule was chosen after the T10 data were
seen) and is reported beside the stored G2 verdicts.

The unit is a repaired candidate of a run: a distinct final model (the candidate of
`tests/t10_curves.py`, one per written document) that is a member of an arm set, i.e. that
decision 6 calls repaired. At N = 100 it has 20 stream points of 40 windows of 50 evaluation
episodes each, 800 windows. A window is flagged as decision 7 and Amendment 2 say (`gap =
value_b0 - window mean > TAU[50]`, the stored constant; `tests.t10_curves.flagged_share`). A
candidate is QUIET when fewer than half of its windows are flagged (exactly half is not quiet);
a candidate with an unsolved point has no reading. The ringing rule is not used.

Read per run (`t10test1`, `t10test2`), from the committed files only:

    repair_curves.json      the sets, the index, the models, TAU, the curves' F and B, the gate
    alarm_windows.json      the window means at N = 100
    replies/<run>/repair.json   the arm rows' samples (which are repaired), their completeness
                                and the stored paired comparison

and written to `docs/thesis/results/t10/repaired_quiet.json`: every repaired candidate's
flagged share and reading; per arm the samples, repaired, repaired and quiet; gate items 3, 4
and 5 read again with "repaired and quiet" in place of "repaired" (the existing functions
`item_3`, `item_4`, `paired_table`, `start_curves`, `item_5`), beside the stored items. Item 6
is not read again (with quiet as a condition its false-alarm share has no meaning). Before a
re-read item is written, the same path with the stored sets must give the stored item exactly,
and the member-weighted flagged counts must give the stored per-set counts (else the harness
stops; for item 5 it writes "not computed" with the reason).

    python -B -m tests.t10_quiet [--out FILE]

The document has a fixed key order and no timestamp, path or host name; the same files give the
same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import statistics
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from tests import t10_curves as tc

FORMAT = "maaos-t10-repaired-quiet/1"
OUT_FILE = "repaired_quiet.json"
RUNS: Tuple[str, ...] = ("t10test1", "t10test2")
WINDOW = tc.GATE_WINDOW                     # 50 (ADR T10, Amendment 2)
STREAMS = len(tc.DATASETS)                  # 20
EVALUATION_EPISODES = 2000                  # seeds 0-1999 per point
WINDOWS_PER_POINT = EVALUATION_EPISODES // WINDOW
QUIET_RULE = ("a repaired candidate (a distinct final model that decision 6 calls repaired) is "
              "quiet when fewer than half of its windows of 50 episodes at N = 100 are flagged "
              "(2 * flagged < windows; exactly half is not quiet); flagged as decision 7 and "
              "Amendment 2 say (gap = value_b0 - window mean > TAU[50], strictly, TAU[50] the "
              "stored constant); a candidate with an unsolved point has no reading")
UNIT = ("a repaired candidate over its 20 stream points at N = 100, 40 windows of 50 "
        "evaluation episodes per point, 800 windows; its members are the (arm set, sample) "
        "pairs whose final model it is, and each member counts in the arm totals")
NOTE = ("Post hoc: the majority rule was chosen after the T10 data were seen, and the T10 models "
        "are the data it is read on (ADR T10, Amendment 7). The stored G2 verdicts of "
        "repair_curves.json stand; this reading replaces none of them. The ringing rule is not "
        "used. Item 6 is not read again.")
READINGS = ("quiet", "not quiet", "no reading")


def results_dir(run: str, results: pathlib.Path) -> pathlib.Path:
    """Where a run's repair_curves.json and alarm_windows.json are committed."""
    return results if run == "t10test1" else results / run


def repair_file(run: str, results: pathlib.Path) -> pathlib.Path:
    return results / "replies" / run / "repair.json"


# ── the rule (pure) ─────────────────────────────────────────────────────────────────────────
def reading_of(flagged: Optional[int], windows: int, unsolved: int) -> str:
    """"quiet", "not quiet" or "no reading" (an unsolved point, no window or no threshold)."""
    if unsolved or not windows or flagged is None:
        return "no reading"
    return "quiet" if 2 * flagged < windows else "not quiet"


def candidate_reading(keys: Sequence[Optional[str]], windows: Mapping[str, Mapping[str, Any]],
                      threshold: float) -> Dict[str, Any]:
    """The flagged windows of one candidate's points (`tc.flagged_share`) and its reading."""
    x = tc.flagged_share(keys, windows, WINDOW, threshold)
    reading = reading_of(x["flagged"], x["windows"], x["unsolved_points"])
    return {"points": x["points"], "unsolved_points": x["unsolved_points"],
            "flagged": x["flagged"], "windows": x["windows"],
            "share": x["share"] if reading != "no reading" else None,
            "reading": reading, "quiet": reading == "quiet"}


def share_summary(shares: Sequence[float]) -> Dict[str, Any]:
    return {"minimum": min(shares) if shares else None,
            "median": statistics.median(shares) if shares else None,
            "maximum": max(shares) if shares else None}


# ── one run (pure, on loaded documents) ─────────────────────────────────────────────────────
def _sample_number(label: str, arm: str) -> int:
    m = re.search(rf"-s(\d\d)-{arm}$", label)
    if m is None:
        raise RuntimeError(f"{label}: no sample number for arm {arm}")
    return int(m.group(1))


def _point_key(index: Mapping[Tuple[str, int, int], str], models: Mapping[str, Any],
               cid: str, d: int, n: int = tc.GATE_N) -> Optional[str]:
    """The point's model key, None when it has none (a status) or the model is not solved."""
    key = index.get((cid, d, n))
    return key if key is not None and "evaluation" in models.get(key, {}) else None


def _check_constants(doc: Mapping[str, Any], windows_doc: Mapping[str, Any], run: str) -> float:
    """The stored constants this reading assumes; returns TAU[50]."""
    problems = []
    if doc.get("format") != tc.FORMAT or windows_doc.get("format") != tc.WINDOWS_FORMAT:
        problems.append("format")
    if doc["settings"]["provenance"]["run"] != run:
        problems.append(f"provenance run {doc['settings']['provenance']['run']!r}")
    if windows_doc["n"] != tc.GATE_N or windows_doc["evaluation_seeds"] != [
            0, EVALUATION_EPISODES - 1] or WINDOW not in windows_doc["window_sizes"]:
        problems.append("the windows file's n, seeds or window sizes")
    if doc["alarm"]["gated_window"] != WINDOW:
        problems.append("gated window")
    if sorted({e["d"] for e in doc["index"]}) != list(tc.DATASETS):
        problems.append("streams")
    bad = [k for k, m in windows_doc["models"].items()
           if len(m["windows"][str(WINDOW)]) != WINDOWS_PER_POINT]
    if bad:
        problems.append(f"{len(bad)} models without {WINDOWS_PER_POINT} windows of {WINDOW}")
    if problems:
        raise RuntimeError(f"{run}: not the files this reading assumes: " + "; ".join(problems))
    return float(doc["alarm"]["tau"][str(WINDOW)])


def _arm_samples(spec: tc.SetSpec, quiet: Mapping[str, bool], row: Mapping[str, Any]
                 ) -> List[Dict[str, Any]]:
    """The row's samples with `repaired` replaced by "repaired and quiet" (`paired_table`'s
    input); checks that the set's members are the row's repaired samples."""
    by_n = {_sample_number(m.sample, spec.arm or ""): m.candidate for m in spec.members}
    stored = [x["sample"] for x in row["samples"] if x["repaired"]]
    if sorted(by_n) != sorted(stored):
        raise RuntimeError(f"{spec.name}: the set's members are not the row's repaired samples")
    return [{"sample": x["sample"],
             "repaired": bool(x["repaired"]) and quiet[by_n[x["sample"]]]}
            for x in row["samples"]]


def _item_4(summary: Mapping[str, Any], specs: Mapping[str, tc.SetSpec], start: str,
            quiet: Mapping[str, bool]) -> Dict[str, Any]:
    """Item 4 with `quiet` deciding which repaired samples count (all True: the stored path).
    A start without a stored comparison keeps the stored reason."""
    stored = summary.get("paired", {}).get(start)
    if stored is None or stored.get("comparison") is None:
        return tc.item_4(stored)
    rows = summary["rows"]
    typed, public = (tc.arm_set_name(start, a) for a in ("typed", "public_log"))
    table = tc.paired_table(_arm_samples(specs[typed], quiet, rows[typed]),
                            _arm_samples(specs[public], quiet, rows[public]))
    return tc.item_4({"comparison": {"typed_only": table["first_only"],
                                     "public_log_only": table["second_only"],
                                     "sign_test_p_exact": table["sign_test_p_exact"]},
                      "reason": None})


def _item_5(doc: Mapping[str, Any], specs: Mapping[str, tc.SetSpec], start: str,
            typed: Optional[tc.SetSpec], values: Mapping[tc.Point, tc.Value],
            incomplete: Sequence[str]) -> Dict[str, Any]:
    """Item 5 at N = 100 for the typed set `typed` (the harness's `start_curves` and
    `item_5`); F and B from the stored curve points."""
    start_spec = specs[tc.start_set_name(start)]
    points = doc["curves"][start]["points"]
    F = {(p["d"], p["n"]): p["F"] for p in points}
    B = {(p["d"], p["n"]): p["B"] for p in points}
    ns = (tc.GATE_N,)
    curves = tc.start_curves(start_spec, [typed] if typed is not None else [], values, F, B,
                             tc.DATASETS, ns)
    at = curves["curve"][0]
    typed_at = at["arms"].get("typed")
    return tc.item_5(tc._lower(typed_at["R_minus_F"]) if typed_at else None,
                     tc._lower(typed_at["R_minus_U"]) if typed_at else None,
                     unsolved_u=at["U_unsolved_points"],
                     unsolved_r=typed_at["unsolved_points"] if typed_at else 0,
                     fallbacks=typed_at["fallbacks"] if typed_at else None,
                     incomplete=incomplete, repaired=len(typed.members) if typed else 0)


def read_run(run: str, doc: Mapping[str, Any], windows_doc: Mapping[str, Any],
             summary: Mapping[str, Any], inputs: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """The reading of one run from its loaded files (`inputs`: their names and sha256)."""
    tau50 = _check_constants(doc, windows_doc, run)
    if summary.get("run") != run:
        raise RuntimeError(f"{run}: repair.json is the run {summary.get('run')!r}")
    windows = windows_doc["models"]
    models = {m["key"]: m for m in doc["models"]}
    index = {(e["candidate"], e["d"], e["n"]): e["model"] for e in doc["index"]}
    specs = {name: tc.SetSpec(name, s["start"], s["arm"],
                              tuple(tc.Member(m["sample"], m["candidate"])
                                    for m in s["members"]))
             for name, s in doc["sets"].items()}
    sets = tc.Sets((), tuple(specs.values()), ())

    # every repaired candidate (`tc.repaired_candidates`: sorted ids)
    members: Dict[str, List[Dict[str, str]]] = {}
    for spec in specs.values():
        if spec.arm is not None:
            for m in spec.members:
                members.setdefault(m.candidate, []).append({"set": spec.name,
                                                            "sample": m.sample})
    candidates: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for cid in tc.repaired_candidates(sets):
        keys = [_point_key(index, models, cid, d) for d in tc.DATASETS]
        rec = dict({"candidate": cid, "members": members[cid]},
                   **candidate_reading(keys, windows, tau50))
        candidates.append(rec)
        by_id[cid] = rec
    quiet = {cid: r["quiet"] for cid, r in by_id.items()}
    everyone = {cid: True for cid in by_id}

    # per arm; the member-weighted counts must be the stored per-set counts
    arms: Dict[str, Dict[str, Any]] = {}
    for spec in specs.values():
        if spec.arm is None:
            continue
        row = summary["rows"][spec.name]
        recs = [by_id[m.candidate] for m in spec.members]
        flagged = sum(r["flagged"] or 0 for r in recs)
        n_windows = sum(r["windows"] for r in recs)
        stored = doc["alarm"]["sets"][spec.name][str(WINDOW)]
        if (flagged, n_windows) != (stored["flagged"] or 0, stored["windows"]):
            raise RuntimeError(f"{run} {spec.name}: the candidates give {flagged}/{n_windows} "
                               f"flagged windows, the file {stored['flagged']}/"
                               f"{stored['windows']}")
        arms.setdefault(spec.start, {})[spec.arm] = {
            "complete": row["complete"], "samples": len(row["samples"]),
            "repaired": len(spec.members),
            "repaired_and_quiet": sum(r["reading"] == "quiet" for r in recs),
            "repaired_not_quiet": [m.sample for m, r in zip(spec.members, recs)
                                   if r["reading"] == "not quiet"],
            "repaired_no_reading": [m.sample for m, r in zip(spec.members, recs)
                                    if r["reading"] == "no reading"],
            "flagged": flagged, "windows": n_windows}

    # values of every point (the harness's `grid_values` on the file's index and models)
    values: Dict[tc.Point, tc.Value] = {}
    for (cid, d, n), key in index.items():
        model = models.get(key)
        values[(cid, d, n)] = (model["evaluation"]["mean_return"]
                               if model is not None and "evaluation" in model else tc.UNSOLVED)

    gate: Dict[str, Any] = {}
    for start, stored_gate in doc["gate"].items():
        typed_name = tc.arm_set_name(start, "typed")
        typed_spec = specs.get(typed_name)
        rows = summary["rows"]

        def incomplete(*names: str) -> List[str]:
            return [n for n in names if n not in rows or not rows[n]["complete"]]
        start_rows: Tuple[str, ...] = () if start == tc.CONTROL else (start,)
        def typed_count(counted: Mapping[str, bool]) -> Optional[int]:
            return (sum(1 for m in typed_spec.members if counted[m.candidate])
                    if typed_spec is not None else None)
        item_3 = {"stored": stored_gate["item_3"],
                  "quiet": tc.item_3(typed_count(quiet), incomplete=incomplete(typed_name))}
        again_3 = tc.item_3(typed_count(everyone), incomplete=incomplete(typed_name))
        again_4 = _item_4(summary, specs, start, everyone)
        for name, again in (("item_3", again_3), ("item_4", again_4)):
            if again != stored_gate[name]:
                raise RuntimeError(f"{run} {start}: the reading's path does not give the "
                                   f"stored {name}")
        item_4 = {"stored": stored_gate["item_4"],
                  "quiet": _item_4(summary, specs, start, quiet)}
        inc5 = incomplete(*start_rows, typed_name)
        again_5 = _item_5(doc, specs, start, typed_spec, values, inc5)
        if again_5 != stored_gate["item_5"]:
            item_5: Dict[str, Any] = {
                "stored": stored_gate["item_5"], "computed": False,
                "reason": "the harness's functions on the committed files do not give the "
                          "stored item 5 for the stored typed set"}
        else:
            quiet_spec = (tc.SetSpec(typed_spec.name, typed_spec.start, typed_spec.arm,
                                     tuple(m for m in typed_spec.members if quiet[m.candidate]))
                          if typed_spec is not None else None)
            item_5 = {"stored": stored_gate["item_5"], "computed": True,
                      "how": "tests.t10_curves.start_curves and item_5 at N = 100 on the typed "
                             "set's quiet members; U, F, B and the points' mean returns from "
                             "repair_curves.json (the same path gives the stored item 5)",
                      "quiet": _item_5(doc, specs, start, quiet_spec, values, inc5)}
        gate[start] = {"gated": stored_gate["gated"], "item_3": item_3, "item_4": item_4,
                       "item_5": item_5,
                       "item_6": "not read again (with quiet as a condition its false-alarm "
                                 "share has no meaning; ADR T10, Amendment 7)"}

    shares = [r["share"] for r in candidates if r["reading"] != "no reading"]
    counts = {k: sum(r["reading"] == k for r in candidates) for k in READINGS}
    return {
        "run": run,
        "inputs": list(inputs),
        "constants": {"window": WINDOW, "tau": tau50, "streams": STREAMS, "n": tc.GATE_N,
                      "windows_per_point": WINDOWS_PER_POINT,
                      "windows_per_candidate": STREAMS * WINDOWS_PER_POINT,
                      "rule": QUIET_RULE},
        "totals": {"candidates": len(candidates), "quiet": counts["quiet"],
                   "not_quiet": counts["not quiet"], "no_reading": counts["no reading"],
                   "shares": share_summary(shares),
                   "between_0_25_and_0_75": [r["candidate"] for r in candidates
                                             if r["share"] is not None
                                             and 0.25 <= r["share"] <= 0.75]},
        "candidates": candidates,
        "arms": arms,
        "gate": gate,
    }


# ── the document ────────────────────────────────────────────────────────────────────────────
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _name(path: pathlib.Path, results: pathlib.Path) -> str:
    """A repository-relative name (no local path)."""
    return "docs/thesis/results/t10/" + path.relative_to(results).as_posix()


def document(results: pathlib.Path = tc.RESULTS) -> Dict[str, Any]:
    runs = {}
    for run in RUNS:
        base = results_dir(run, results)
        files = [base / tc.RESULT_FILE, base / tc.WINDOWS_FILE, repair_file(run, results)]
        raw = [p.read_bytes() for p in files]
        inputs = [{"file": _name(p, results), "sha256": _sha(b)} for p, b in zip(files, raw)]
        doc, windows_doc, summary = (json.loads(b) for b in raw)
        runs[run] = read_run(run, doc, windows_doc, summary, inputs)
    return {"format": FORMAT, "amendment": "ADR T10, Amendment 7", "unit": UNIT,
            "rule": QUIET_RULE, "note": NOTE, "runs": runs}


def dumps(doc: Any) -> str:
    return tc.dumps(doc)


def report(doc: Mapping[str, Any]) -> List[str]:
    lines = []
    for run, r in doc["runs"].items():
        t = r["totals"]
        s = t["shares"]
        lines.append(f"{run}: {t['candidates']} repaired candidates, {t['quiet']} quiet, "
                     f"{t['not_quiet']} not quiet, {t['no_reading']} without a reading; "
                     f"flagged share min {s['minimum']}, median {s['median']}, max "
                     f"{s['maximum']}; between 0.25 and 0.75: {t['between_0_25_and_0_75']}")
        for start, arms in r["arms"].items():
            for arm, a in arms.items():
                lines.append(f"  {start}/{arm}: samples {a['samples']}, repaired "
                             f"{a['repaired']}, repaired and quiet {a['repaired_and_quiet']}")
        for start, g in r["gate"].items():
            i3, i4, i5 = g["item_3"], g["item_4"], g["item_5"]
            lines.append(f"  gate {start} (gated {g['gated']}): item 3 {i3['stored']['repaired']}"
                         f" -> {i3['quiet']['repaired']} (passes {i3['stored']['passes']} -> "
                         f"{i3['quiet']['passes']}); item 4 difference "
                         f"{i4['stored']['difference']} p {i4['stored']['p']} -> "
                         f"{i4['quiet']['difference']} p {i4['quiet']['p']} (passes "
                         f"{i4['stored']['passes']} -> {i4['quiet']['passes']})")
            if i5["computed"]:
                lines.append(f"    item 5 lower R-F {i5['stored']['lower_bound_r_minus_f']} -> "
                             f"{i5['quiet']['lower_bound_r_minus_f']}, R-U "
                             f"{i5['stored']['lower_bound_r_minus_u']} -> "
                             f"{i5['quiet']['lower_bound_r_minus_u']} (passes "
                             f"{i5['stored']['passes']} -> {i5['quiet']['passes']})")
            else:
                lines.append(f"    item 5 not computed: {i5['reason']}")
    return lines


def main(argv: Optional[Sequence[str]] = None, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(tc.RESULTS / OUT_FILE),
                        help="the file to write (default: the committed result file)")
    args = parser.parse_args(argv)
    doc = document()
    pathlib.Path(args.out).write_text(dumps(doc), encoding="utf-8")
    for line in report(doc):
        out(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
