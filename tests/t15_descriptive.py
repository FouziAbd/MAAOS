"""ADR T15, A.21, 3: the three descriptive analyses of the final run.

    python -B -m tests.t15_descriptive --run DIR --out FILE [--fixture]

They were fixed before any final outcome. They have no test, no threshold and no place in the family of
seven, and no gate reads them. This module is outside of the runner, the evaluator and the verifier, and
none of them imports it. It reads the committed files of the original pass and nothing else:

  h1-s1      H1 less S1 on the live injected units: horizon return, and on stratum E the episodes to the
             first semantic recovery, restricted at the horizon
  by-stop    S1 less P on the units of item 4, in the three groups `GROUPS` that the validation run gave
  training   the return without discount of the learning episodes: of every arm, and S1 less P, S1 less S0
             and H1 less S1

What holds for all: pairs of the same unit; a unit that is incomplete in one of the two arms leaves both; a
start keeps equal weight. A start without a pair is not dropped and its weight does not go to the others:
the estimate is then not available. A start with one pair leaves the interval undefined, and the estimate
stands alone. The interval is the one of 13.2 at 95 percent, unadjusted and not calibrated for these
contrasts, from the stream `t15|descriptive|<name>|<group>`."""
import argparse
import collections
import json
import math
import platform
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from tests import t15_data as D, t15_eval as V, t15_integrity as I, t15_loop as L, t15_stats as T
from tests.t15_runs import stated_by

Json = Dict[str, Any]
FORMAT = "maaos-t15-descriptive/1"
WHAT = ("descriptive: no test, no threshold, no gate; the intervals are those of 13.2 at 95 percent, "
        "unadjusted and not calibrated for these contrasts")
INJECTED = ("E", "B", "O")
OPEN, JAMMED, WEDGED = ("R3:CooperateOpen:opened:+:open(door)", "R3:ClearJam:freed:-:jammed(door)",
                        "R3:ClearJam:freed:-:wedged(door)")
GOTO, ENTER, WEDGE = ("R3:Goto:arrived:+:at(agent,place)", "R3:Enter:arrived:+:at(agent,goal)",
                      "R3:CooperateOpen:wedge:+:wedged(door)")
A, B, LEFT, RIGHT = (f"R1:Goto/outcome:{x}" for x in (
    "agent=A", "agent=B", "at(B,handle_left)", "at(A,handle_right)"))
#: How P ended its evaluation episodes at the horizon on validation, by start (A.21, 3 (b)). F: a recorded
#: fault of the planner. N: all halted without a plan, and the cause is not stored. G: neither of the two.
#: Fixed from the validation run; not formed again from another run.
GROUPS: Dict[str, Tuple[str, ...]] = {
    "F": (ENTER, OPEN, f"{A} & {LEFT}", f"{A} & {OPEN}", f"{A} & {ENTER}", f"{B} & {OPEN}", f"{B} & {ENTER}",
          f"{JAMMED} & {OPEN}", f"{WEDGED} & {OPEN}", f"{WEDGED} & {ENTER}", f"{OPEN} & {WEDGE}"),
    "N": (GOTO, f"{RIGHT} & {GOTO}", f"{OPEN} & {GOTO}", f"{ENTER} & {GOTO}"),
    "G": (WEDGE, JAMMED, f"{A} & {WEDGE}", f"{B} & {JAMMED}", f"{RIGHT} & {JAMMED}", f"{RIGHT} & {WEDGE}",
          f"{LEFT} & {JAMMED}")}
#: What is reported of them: the split 11 to 11 by recorded planner fault is F against N and G.
SHOWN = {"F": ("F",), "N and G": ("N", "G"), "N": ("N",), "G": ("G",)}
LEARNERS = ("P", "S0", "S1", "S1h", "L", "H0", "H1")
NO_PAIR = "a start has no complete pair"
CLEAR_JAM = "ClearJam"


class Range(NamedTuple):
    """A value that is known to lie between two: the same twice when it is known."""
    least: Fraction
    most: Fraction


# ── 1. a contrast ───────────────────────────────────────────────────────────────────────────
def units_of(protocol: Json, arms: Iterable[str], strata: Sequence[str],
             starts: Optional[Iterable[str]] = None) -> Dict[str, List[int]]:
    """The units that run all these arms, by start in the order of the identifiers: gated injected starts
    of these strata, or of them the given ones."""
    wanted, chosen = set(arms), None if starts is None else set(starts)
    out: Dict[str, List[int]] = {
        s: [] for s, x in sorted(protocol["starts"].items()) if x["gated"] and not x["null"]
        and x["stratum"] in strata and (chosen is None or s in chosen)}
    for u in protocol["units"]:
        if u["start"] in out and wanted <= set(u["arms"]):
            out[u["start"]].append(u["unit"])
    return {s: units for s, units in out.items() if units}


def cause(row: Optional[Json], lost: Iterable[Json]) -> Optional[str]:
    """Why a unit is incomplete under an arm, None when it is complete."""
    if row is None:
        return "no result"
    if row["complete"]:
        return None
    first = next(iter(lost), None)
    return "incomplete, and no request without an answer" if first is None else (
        f"no answer to a {first['kind']} at {first['end']} episodes, round {first['round']}")


def sample_of(values: Sequence[Sequence[Fraction]], parts: Optional[int]) -> T.Sample:
    """The differences as the evaluator rounds them, to 10^-9; or without rounding, when every one is a
    whole number of `1/parts`: totals of many episodes are too large for the first."""
    if parts is None:
        return T.sample_of(values)
    flat = [x * parts for listed in values for x in listed]
    if any(x.denominator != 1 for x in flat):
        raise ValueError(f"a value is no multiple of 1/{parts}")
    return T.Sample(np.array([int(x) for x in flat], np.int64), tuple(map(len, values)), parts)


def summed(values: Sequence[Sequence[Fraction]], label: Tuple[str, str], parts: Optional[int] = None
           ) -> Json:
    """The estimate and its interval, every start with equal weight."""
    out: Json = {"estimate": None, "interval": None, "interval not available": None}
    if not values or not all(values):
        return {**out, "estimate not available": NO_PAIR, "interval not available": NO_PAIR}
    out["estimate"] = float(sum((sum(v, Fraction(0)) / len(v) for v in values), Fraction(0)) / len(values))
    outcome = T.analyse(sample_of(values, parts), T.Endpoint("descriptive", T.ZERO, T.TWO, holm=True),
                        T.generator("descriptive", *label), T.B_REGISTERED)
    if outcome.reference is None:
        return {**out, "interval not available": outcome.not_evaluable}
    # An infinite quantile leaves an end open.
    return {**out, "interval": [None if math.isinf(x) else x for x in outcome.interval()]}


def a_range(values: Sequence[Sequence[Range]], label: Tuple[str, str], parts: Optional[int] = None,
            episodes: Optional[int] = None) -> Json:
    """`summed`, and at both ends when a value is known as a range. `episodes`: of so many the values are
    totals, and the estimate for one of them is given too."""
    def of(end: int) -> Json:
        made = summed([[r[end] for r in listed] for listed in values], label, parts)
        return made if episodes is None or made["estimate"] is None else {
            **made, "estimate for one episode": made["estimate"] / episodes}
    if all(r.least == r.most for listed in values for r in listed):
        return of(0)
    return {"a value is known as a range": {"at the least": of(0), "at the most": of(1)}}


def contrast(protocol: Json, rows: Mapping[Tuple[int, str], Json], requests: Sequence[Json], first: str,
             second: str, value: Mapping[Tuple[int, str], Range], label: Tuple[str, str],
             strata: Sequence[str], starts: Optional[Iterable[str]] = None, parts: Optional[int] = None,
             episodes: Optional[int] = None) -> Json:
    """`first` less `second` on the units that run both. `value`: of a unit under an arm."""
    of = units_of(protocol, (first, second), strata, starts)
    lost: Dict[Tuple[int, str], List[Json]] = collections.defaultdict(list)
    for r in requests:
        if r["answer"] is None:
            lost[r["unit"], r["arm"]].append(r)
    out: Dict[str, List[Range]] = {s: [] for s in of}
    missing: Dict[str, Dict[str, "collections.Counter[str]"]] = {
        arm: collections.defaultdict(collections.Counter) for arm in (first, second)}
    affected = 0
    for start, units in of.items():
        for u in units:
            why = {arm: cause(rows.get((u, arm)), lost.get((u, arm), ())) for arm in (first, second)}
            for arm, found in why.items():
                if found is not None:
                    missing[arm][start][found] += 1
            if any(found is not None for found in why.values()):
                continue
            affected += any(rows[u, arm]["fault_affected"] for arm in (first, second))
            x, y = value[u, first], value[u, second]
            out[start].append(Range(x.least - y.most, x.most - y.least))
    return {
        "contrast": f"{first} - {second}", "stream": "t15|descriptive|" + "|".join(label),
        "starts": len(of), "registered units": sum(map(len, of.values())),
        "pairs": sum(map(len, out.values())), "pairs of each start": {s: len(v) for s, v in out.items()},
        "incomplete": {arm: {s: dict(sorted(n.items())) for s, n in sorted(by.items())}
                       for arm, by in missing.items()},
        "pairs with a fault": affected, **a_range(list(out.values()), label, parts, episodes)}


def of_rows(rows: Mapping[Tuple[int, str], Json], name: str) -> Dict[Tuple[int, str], Range]:
    """A measure of the evaluator, of every unit-arm that has it."""
    return {key: Range(*[Fraction(r[name])] * 2) for key, r in rows.items() if r[name] is not None}


# ── 2. the return of the learning episodes ──────────────────────────────────────────────────
def training_return(rules: V.Rules, tally: Json, records: Mapping[Any, int]) -> Range:
    """The sum without discount over the learning episodes of a unit-arm, as decision 11 counts a return:
    the goal's reward for each episode that reached it; the step's for every attempt, and for the whole
    budget in an episode without the goal; the skill's for every attempt that the backend accepted.
    `ClearJam` is the one skill with a reward, and an accepted one always succeeds: its status is `ok`.

    An attempt without a record, by a fault of class B, has its step, and it may have been a `ClearJam`;
    whether it reached the goal is not known either, and an arrival that no record shows is not counted.
    An episode whose fault came after a complete attempt can have reached the goal, and only the number of
    all arrivals says how many did: what these episodes cost is then between two values too."""
    lines, stops = [L.line_of(w) for w in L.words_of(tally)], {s["episode"]: s for s in tally["stops"]}
    total, unknown, maybe = Fraction(0), 0, []
    arrived = sum(n for r, n in records.items()
                  if r[0] == "step" and rules.is_goal(r[3]) and not rules.is_goal(r[1]))
    for i, line in enumerate(lines):
        if line is None:
            raise ValueError(f"episode {i}: a line that no episode has")
        goal = line.end == L.LETTERS[V.GOAL]
        total += rules.step * (line.attempts if goal else rules.budget)
        unknown += line.attempts - line.complete
        arrived -= goal
        total += rules.goal * goal
        if i in stops and L.arrived_before(line, stops[i]):
            maybe.append(-rules.step * (rules.budget - line.attempts))
    if not 0 <= arrived <= len(maybe):
        raise ValueError(f"{arrived} further arrivals in {len(maybe)} episodes that can have one")
    total += arrived * rules.goal
    for name, reward in rules.skills.items():
        if name != CLEAR_JAM and reward:
            raise ValueError(f"{name} has a reward, and its accepted attempts are not told apart here")
    jam = rules.skills.get(CLEAR_JAM, Fraction(0))
    total += jam * sum(n for r, n in records.items()
                       if r[0] == "step" and r[2].split("(")[0] == CLEAR_JAM and r[4][0] == "ok")
    maybe.sort()
    return Range(total + sum(maybe[:arrived]) + min(jam, Fraction(0)) * unknown,
                 total + sum(maybe[len(maybe) - arrived:]) + max(jam, Fraction(0)) * unknown)


def trained(run: V.RawRun, rules: V.Rules) -> Tuple[Dict[Tuple[int, str], Range], Dict[str, int]]:
    """Of every unit-arm of an arm that learns; and by arm the attempts of all its units that have no
    record. One unit is in memory at a time."""
    episodes, out, lost = run.protocol["looks"][-1], {}, dict.fromkeys(LEARNERS, 0)
    for x in run.unit_arms:
        if x["arm"] in LEARNERS:
            if x["tally"]["episodes"] != episodes:
                raise ValueError(f"unit {x['unit']}, {x['arm']}: not its {episodes} learning episodes")
            out[x["unit"], x["arm"]] = training_return(rules, x["tally"], run.evidence(x))
            lost[x["arm"]] += sum(line.attempts - line.complete for line in map(
                L.line_of, L.words_of(x["tally"])) if line is not None)
    return out, lost


def level(protocol: Json, rows: Mapping[Tuple[int, str], Json], value: Mapping[Tuple[int, str], Range],
          arm: str, episodes: int, parts: int) -> Json:
    """The mean of one arm over its complete gated injected units, every start with equal weight."""
    of = units_of(protocol, (arm,), INJECTED)
    found = [[value[u, arm] for u in units if (u, arm) in rows and rows[u, arm]["complete"]]
             for units in of.values()]
    return {"starts": len(of), "registered units": sum(map(len, of.values())),
            "complete units": sum(map(len, found)), "stream": f"t15|descriptive|training|{arm}",
            **a_range(found, ("training", arm), parts, episodes)}


# ── 3. the three together ───────────────────────────────────────────────────────────────────
def analysed(run: V.RawRun, metrics: Sequence[Json], rules: V.Rules) -> Json:
    p, rows = run.protocol, {(r["unit"], r["arm"]): r for r in metrics}
    if len(rows) != len(metrics):
        raise ValueError("a unit-arm with two rows")
    horizon, requests = p["looks"][-1], run.requests
    returned, recovery = of_rows(rows, "horizon_return"), of_rows(rows, "restricted_time")
    learned, lost = trained(run, rules)

    def of(first: str, second: str, value: Mapping[Tuple[int, str], Range], label: Tuple[str, str],
           strata: Sequence[str], starts: Optional[Iterable[str]] = None, *totals: int) -> Json:
        return contrast(p, rows, requests, first, second, value, label, strata, starts, *totals)
    parts = math.lcm(*(x.denominator for x in (rules.step, rules.goal, *rules.skills.values())))
    return {
        "h1-s1": {"horizon return": of("H1", "S1", returned, ("h1-s1", "horizon return"), INJECTED),
                  "episodes to the first recovery, stratum E": of(
                      "H1", "S1", recovery, ("h1-s1", "first recovery"), ("E",))},
        "by-stop": {name: {"groups": {g: list(GROUPS[g]) for g in groups}, **of(
            "S1", "P", returned, ("by-stop", name), ("E",), [s for g in groups for s in GROUPS[g]])}
            for name, groups in SHOWN.items()},
        "training": {
            "what": f"totals of {horizon} learning episodes without discount. An attempt without a record is "
                    "counted with its step; what a ClearJam would cost makes a range; whether it reached the "
                    "goal is not known and not counted",
            "attempts without a record": lost,
            "arms": {arm: level(p, rows, learned, arm, horizon, parts) for arm in LEARNERS},
            "contrasts": {
                "S1 - P": of("S1", "P", learned, ("training", "S1 - P"), INJECTED, None, parts, horizon),
                "S1 - S0": of("S1", "S0", learned, ("training", "S1 - S0"), INJECTED, None, parts, horizon),
                "H1 - S1": of("H1", "S1", learned, ("training", "H1 - S1"), INJECTED, None, parts, horizon)}}}


def read(folder: Path, fixture: bool) -> Tuple[V.RawRun, List[Json]]:
    """The files of an evaluated run, each the one that its manifests name."""
    I.check_files(folder)
    sealed = {I.manifest_name(kind): (folder / I.manifest_name(kind)).read_bytes() for kind in I.MANIFESTS}
    run = V.RawRun.load(folder, stated_by(sealed))
    if (run.protocol["set"] == D.FINAL) is fixture:
        raise ValueError(f"a run on {run.protocol['set']} data is not read like this")
    if not fixture:
        found = {s for listed in GROUPS.values() for s in listed}
        due = {s for s, x in run.protocol["starts"].items() if x["relevant"] and x["stratum"] == "E"}
        if found != due or len(found) != sum(map(len, GROUPS.values())):
            raise ValueError("the groups are not the planning-relevant starts of stratum E")
    metrics = [json.loads(x) for x in (folder / "metrics.jsonl").read_text("utf-8").splitlines()]
    return run, metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t15_descriptive")
    parser.add_argument("--run", type=Path, required=True, metavar="DIR")
    parser.add_argument("--out", type=Path, required=True, metavar="FILE")
    parser.add_argument("--fixture", action="store_true", help="a run that is not on final data")
    given = parser.parse_args(argv)
    run, metrics = read(given.run, given.fixture)
    rules = V.Rules.of(run.texts[run.protocol["true"]], run.protocol["budget"])
    made = {"format": FORMAT, "what": WHAT, "set": run.protocol["set"], "resamples": T.B_REGISTERED,
            "python": platform.python_version(), "numpy": np.__version__,
            "read": {I.manifest_name(kind): D.sha256((given.run / I.manifest_name(kind)).read_bytes())
                     for kind in I.MANIFESTS}, **analysed(run, metrics, rules)}
    D.write_once(given.out, json.dumps(made, indent=1, sort_keys=True, allow_nan=False).encode() + b"\n")


if __name__ == "__main__":
    main()
