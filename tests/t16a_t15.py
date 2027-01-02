"""T16A, deliverable D1: acquisition, exposure and loss in each arm, on the stored units of T15's
final set (ADR T16A, 2.5 A5; `protocol.json`, `definitions.D1` and `deliverables.D1`).

    python -B -m tests.t16a_t15 d1 --scratch <folder>

A count with its denominator, inside one arm: no difference between arms is computed. The pass ends
without a result when a key is not whole, when a stored value is not reproduced, or when a count is
not the registered one. What is raised names the check, and no value.

Deliverable D4, below it: the trace of a wrong repair that was kept, in the validation units 35 and
36 of arm S1 (2.5 A3, tiers E and C; `definitions.D4`, `deliverables.D4`).

    python -B -m tests.t16a_t15 d4 --scratch <folder>

The document after every look is made again from the recorded events and compared with the stored
digests; one link that does not hold stops the pass. Two inputs are privileged: the true document,
read for the family status alone, and the true states of the records, read in tier C alone. What
another choice would have led to is not said.
"""
from __future__ import annotations

import functools
import json
import re
import traceback
from collections import Counter
from pathlib import Path
from typing import (
    Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple)

from pomdp import changes as H
from pomdp.admissible import F1, F2, TESTED, WITHDRAWAL, operations_key
from pomdp.candidates import NEW_PRIOR
from pomdp.deployment import _DEPLOYMENT_KEYS, EMPTY_ROOT, canonical, sha256
from pomdp.generation import canonical_key
from pomdp.patch import (
    AddParameter, Operation, SetDistribution, SplitCase, apply, structure_digest)
from shared.skill_ir import Bernoulli, Deterministic, LiftedLiteral, Predicate, PredicateName
from tests import t13_eval as E
from tests import t16a_inputs as I
from tests.t15_integrity import RAW_FORMAT, Model, check_chain, state_of, trials
from tests.t16a_inputs import Failed, Json, Run, Work, require
from tests.t16a_t14 import coverage_cells, joined

HORIZON = 640
NA = "n/a"
KEPT, NEVER = "recovered and never lost", "never recovered"
RETURNED, LOST = "recovered after a return", "lost and not returned"
STATUSES = (NEVER, KEPT, RETURNED, LOST)
#: What is taken of a row of `metrics.jsonl` beside its looks.
STORED = ("complete", "recovered", "first_recovery", "follow_up", "at_risk", "relapses",
          "failed_looks", "event_looks", "failed_decisions")
Key = Tuple[int, str]


# ── one unit under one arm ──────────────────────────────────────────────────────────────────
def unit_arm(stored: Json, failed: Set[int], schedule: Sequence[int]) -> Tuple[Json, List[bool]]:
    """The fields of a unit-arm, and whether each of the first six checks holds. `failed`: the ends
    of its failed looks."""
    ends = [x["end"] for x in stored["looks"]]
    recovered = [x["recovered"] for x in stored["looks"]]
    require(ends[-1:] == [HORIZON] and all(a < b for a, b in zip(ends, ends[1:])),
            "D1: look ends that do not increase to the horizon")
    steps = list(zip(ends, [False, *recovered], recovered))      # end, in force before, and after
    require(not any(e in failed and before != after for e, before, after in steps),
            "D1: a failed look after which another status is in force")
    i = next((e for e, x in zip(ends, recovered) if x), None)
    losses = [e for e, before, after in steps if before and not after]
    k = losses[0] if losses else None
    returns = [e for e, before, after in steps if after and not before and e != i]
    row: Json = {
        "look_ends": ends, "recovered_at_look": recovered, "i": NA if i is None else i,
        "k": NA if k is None else k, "at_risk": stored["at_risk"],
        "look_of_loss_on_schedule": NA if k is None else k in schedule,
        "recovered_episodes": sum(b - a for a, b, x in zip(ends, ends[1:], recovered) if x),
        "losses": losses, "returns": returns,
        "status_at_the_horizon": (NEVER if i is None else KEPT if k is None else
                                  RETURNED if recovered[-1] else LOST)}
    exposure: Json = dict.fromkeys((
        "exposure_episodes", "exposure_looks", "exposure_looks_on_schedule",
        "exposure_looks_off_schedule", "failed_looks_in_the_stretch", "failed_looks_on_schedule",
        "failed_looks_off_schedule", "failed_looks_that_had_decided", "opportunities"), NA)
    sums = True
    if i is not None:
        stretch = [e for e in ends if i < e and (k is None or e < k)]
        good = [e for e in stretch if e not in failed]
        bad = [e for e in stretch if e in failed]
        decided = {end for end, _, _ in stored["failed_decisions"]}
        exposure = {
            "exposure_episodes": (HORIZON if k is None else k) - i, "exposure_looks": len(good),
            "exposure_looks_on_schedule": sum(e in schedule for e in good),
            "exposure_looks_off_schedule": sum(e not in schedule for e in good),
            "failed_looks_in_the_stretch": bad,
            "failed_looks_on_schedule": sum(e in schedule for e in bad),
            "failed_looks_off_schedule": sum(e not in schedule for e in bad),
            "failed_looks_that_had_decided": [e for e in bad if e in decided],
            "opportunities": sum(before and e not in failed and not any(x < e for x in losses)
                                 for e, before, _ in steps)}
        sums = (exposure["exposure_looks_on_schedule"] + exposure["exposure_looks_off_schedule"]
                == len(good) and exposure["failed_looks_on_schedule"]
                + exposure["failed_looks_off_schedule"] == len(bad))
    return {**row, **exposure}, [
        i == stored["first_recovery"] and losses == stored["relapses"],
        any(recovered[:-1]) == stored["at_risk"] and recovered[-1] == stored["recovered"],
        stored["follow_up"] == (None if i is None else HORIZON - i),
        len(failed) == stored["failed_looks"]
        and sum(e not in schedule for e in ends) == stored["event_looks"],
        all(end in failed for end, _, _ in stored["failed_decisions"]), sums]


# ── what an arm adds up to ──────────────────────────────────────────────────────────────────
def _sum(rows: Sequence[Json], field: str) -> int:
    """The sum of a field, or of the lengths of its lists. What is n/a adds nothing."""
    return sum(len(r[field]) if isinstance(r[field], list) else r[field]
               for r in rows if r[field] != NA)


def reconciled(p: Json, arm: str, rows: Sequence[Json], registered: Json) -> List[Json]:
    """The quantities of the arm against its row of results.json and against the verified counts.
    `rows`: its complete units, which are those of the registered table."""
    first = sorted(r["i"] for r in rows if r["i"] != NA)
    risk = [r for r in rows if r["at_risk"]]
    computed = {
        "units": len(rows),
        "recovered at the horizon": sum(r["recovered_at_look"][-1] for r in rows),
        "recovered at some look": len(first), "first recovery": first,
        "follow-up": sorted(HORIZON - i for i in first), "at risk": len(risk),
        "relapsed": sum(r["k"] != NA for r in risk),
        "looks of relapses": sorted(e for r in risk for e in r["losses"])}
    verified = p["reconciliation"]["T15_final"]
    at_risk, lost = verified["values"][arm]
    pairs = [(f"results.json: {name}", value, registered[name]) for name, value in computed.items()]
    pairs += [(f"verified count: {name}", computed[own], value) for name, own, value in (
        ("units", "units", verified["units"]), ("at-risk units", "at risk", at_risk),
        ("of them with a first loss", "relapsed", lost),
        ("recovered at the horizon", "recovered at the horizon",
         verified["recovered_at_the_horizon"].get(arm))) if value is not None]
    return [{"quantity": name, "computed": a, "registered": b, "equal": a == b}
            for name, a, b in pairs]


def tables(p: Json, rows: Sequence[Json], arms: Sequence[Json], coverage: Json,
           schedule: Sequence[int]) -> Json:
    """The cells of T1.1 to T1.9. `rows`: the unit-arms; `arms`: the rows of the arms."""
    over = {t["id"]: t["over"] for t in p["deliverables"]["D1"]["tables"]}
    made: Dict[str, List[Json]] = {name: [] for name in over}
    ends = (("with a first loss", True), ("without a first loss", False))
    bins: Tuple[Tuple[str, Callable[[int], bool]], ...] = (
        ("0", lambda n: n == 0), ("1", lambda n: n == 1), ("2 or more", lambda n: n >= 2))

    def decided(r: Json, on: bool) -> int:
        found = r["failed_looks_that_had_decided"]
        return 0 if found == NA else sum((e in schedule) is on for e in found)

    for arm in p["populations"]["D1"]["arms"]:
        mine = [r for r in rows if r["arm"] == arm]
        risk = [r for r in mine if r["at_risk"]]

        def put(table: str, part: Json, count: Callable[[List[Json]], int],
                sets: Sequence[List[Json]] = (mine, risk)) -> None:
            made[table] += [{"arm": arm, **part, "over": name, "value": count(some),
                             "denominator": len(some)} for name, some in zip(over[table], sets)]

        def units(table: str, row: str, holds: Callable[[Json], bool]) -> None:
            put(table, {"row": row, "column": "units"}, lambda some: sum(map(holds, some)))

        def occur(field: str) -> List[int]:
            return sorted({r[field] for r in mine if r[field] != NA})

        for i in occur("i"):
            units("T1.1", str(i), lambda r: r["i"] == i)
        units("T1.1", "never", lambda r: r["i"] == NA)

        for n in occur("exposure_episodes"):
            for name, lost in ends:
                units("T1.2", f"{n}, {name}",
                      lambda r: r["exposure_episodes"] == n and (r["k"] != NA) is lost)
        units("T1.2", NEVER, lambda r: r["i"] == NA)

        for label, holds in bins:
            for name, lost in ends:
                units("T1.3", f"bin {label}, {name}", lambda r: (
                    r["i"] != NA and holds(r["exposure_looks"]) and (r["k"] != NA) is lost))
        units("T1.3", "recovered at the horizon alone", lambda r: r["i"] == HORIZON)
        units("T1.3", NEVER, lambda r: r["i"] == NA)
        for n in occur("exposure_looks"):
            for name, lost in ends:
                units("T1.3", f"value {n}, {name}",
                      lambda r: r["exposure_looks"] == n and (r["k"] != NA) is lost)

        put("T1.4", {"column": "first losses"}, lambda some: sum(r["k"] != NA for r in some))
        for column, field in (("exposure looks", "exposure_looks"),
                              ("opportunities", "opportunities")):
            put("T1.4", {"column": column}, lambda some: _sum(some, field))

        kinds: Tuple[Tuple[str, Callable[[Json], int]], ...] = (
            ("successful and on the schedule", lambda r: _sum([r], "exposure_looks_on_schedule")),
            ("successful and off it", lambda r: _sum([r], "exposure_looks_off_schedule")),
            ("failed and on the schedule", lambda r: _sum([r], "failed_looks_on_schedule")),
            ("failed and off it", lambda r: _sum([r], "failed_looks_off_schedule")),
            ("failed and had decided a structural change, on the schedule",
             lambda r: decided(r, True)),
            ("failed and had decided a structural change, off the schedule",
             lambda r: decided(r, False)),
            ("the look of the loss, on the schedule",
             lambda r: int(r["look_of_loss_on_schedule"] is True)),
            ("the look of the loss, off the schedule",
             lambda r: int(r["look_of_loss_on_schedule"] is False)))
        for name, number in kinds:
            put("T1.5", {"row": name, "column": "looks"}, lambda some: sum(map(number, some)))
            put("T1.5", {"row": name, "column": "units with one"},
                lambda some: sum(number(r) > 0 for r in some))

        for status in STATUSES:
            units("T1.6", status, lambda r: r["status_at_the_horizon"] == status)
        for field in ("losses", "returns"):
            for n in sorted({len(r[field]) for r in mine}):
                units("T1.6", f"{field}: {n}", lambda r: len(r[field]) == n)
        for n in occur("recovered_episodes"):
            units("T1.6", f"recovered_episodes: {n}", lambda r: r["recovered_episodes"] == n)

        for start in dict.fromkeys(r["start"] for r in mine):    # in the order of protocol.units
            here = [[r for r in some if r["start"] == start] for some in (mine, risk)]
            columns: List[Tuple[str, Callable[[List[Json]], int]]] = [
                ("units", len),
                ("recovered at some look", lambda some: sum(r["i"] != NA for r in some)),
                ("at-risk units", lambda some: sum(r["at_risk"] for r in some)),
                ("first losses", lambda some: sum(r["k"] != NA for r in some)),
                *((s, lambda some, s=s: sum(r["status_at_the_horizon"] == s for r in some))
                  for s in STATUSES),
                ("opportunities", lambda some: _sum(some, "opportunities"))]
            for column, count in columns:
                put("T1.7", {"start": start, "column": column}, count, here)
            for label, holds in bins:            # over the at-risk units alone
                made["T1.7"].append({
                    "arm": arm, "start": start, "column": f"exposure looks, bin {label}",
                    "over": over["T1.7"][1], "denominator": len(here[1]),
                    "value": sum(r["i"] != NA and holds(r["exposure_looks"]) for r in here[1])})

    made["T1.8"] = [{"arm": a["arm"], "row": x["quantity"], "column": column, "value": x[column],
                     "over": over["T1.8"][0],
                     "denominator": p["populations"]["D1"]["factors"]["units"]}
                    for a in arms for x in a["reconciliation"]   # a list stands there alone
                    if not isinstance(x["computed"], list)
                    for column in ("computed", "registered")]
    reasons = Counter(o["reason"] for o in coverage["omissions"])
    made["T1.9"] = [{"column": column, "over": over["T1.9"][0], "value": value,
                     "denominator": coverage["original"]} for column, value in (
        ("original", coverage["original"]), ("observed", coverage["observed"]),
        *((f"usable: {name}", n) for name, n in coverage["usable"].items()),
        *((f"omissions: {reason}", reasons[reason]) for reason in p["coverage"]["order"]))]
    return made


# ── the pass ────────────────────────────────────────────────────────────────────────────────
def body_of(run: Run) -> Json:
    """The body of d1_final.json, with every check as it came out. Whatever else goes wrong is told
    by its type and its place in this code alone: the text of an exception can quote a value."""
    try:
        return _body(run)
    except (I.Refused, MemoryError):
        raise
    except Exception as error:
        place = [f.lineno for f in traceback.extract_tb(error.__traceback__)
                 if f.filename == __file__][-1]
        raise Failed(f"D1: {type(error).__name__} at line {place}") from None


def _body(run: Run) -> Json:
    p = run.protocol
    found = I._final(run, Counter())[0].report()[0]
    coverage = {x: found[x] for x in ("original", "observed", "usable", "omissions")}
    told = [x for x in I.opened(run.read(I.HOLDS["preflight"]))["body"]["populations"]
            if x["population"] == "D1"]
    if coverage["omissions"] or told != [found]:
        raise Failed("D1: the coverage is not whole, or not that of the preflight report",
                     coverage["omissions"])

    protocol = I._whole(run, "final/protocol.json")
    units = {u["unit"]: u for u in protocol["units"]
             if protocol["starts"][u["start"]]["stratum"] == "E"}
    names = p["populations"]["D1"]["arms"]
    stored: Dict[Key, Json] = {}
    failed: Dict[Key, Set[int]] = {}
    for file in (I.METRICS, I.UNIT_ARMS):
        for raw in I._lines(run, file):
            at = I._unit_arm(raw)
            if at is None or at[0] not in units:
                continue
            require(at[1] in units[at[0]]["arms"], f"D1: an unknown arm in {file}")
            if at[1] not in names:
                continue
            if file == I.METRICS:
                stored[at] = {x: raw[x] for x in STORED}
                stored[at]["looks"] = [{x: k[x] for x in ("end", "recovered")}
                                       for k in raw["looks"]]
            else:
                failed[at] = {k["end"] for k in raw["looks"] if k["failed"] is not None}

    rows, held = [], []
    for unit, u in units.items():
        for arm in names:
            row, holds = unit_arm(stored[unit, arm], failed[unit, arm], protocol["looks"])
            rows.append({"unit": unit, "arm": arm, "start": u["start"], "stream": u["stream"],
                         "stratum": "E", **row, "scheduled_look_also_triggered_by_an_event": "U",
                         "routes_open_at_a_look": "U" if arm == "S1" else NA})
            held.append(holds)
    registered = {x["arm"]: x for x in I._whole(run, I.RESULTS_T15)["recovery"]
                  if x["stratum"] == "E" and x["arm"] in names}
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in names}
    arms = [{"arm": arm, "reconciliation": reconciled(
        p, arm, [r for r in mine if stored[r["unit"], arm]["complete"]], registered[arm])}
        for arm, mine in by_arm.items()]
    outcomes: List[List[bool]] = [
        *map(list, zip(*held)),
        [sum(r["status_at_the_horizon"] in STATUSES for r in mine)
         == p["populations"]["D1"]["factors"]["units"] for mine in by_arm.values()],
        [_sum(mine, "opportunities") == _sum(mine, "exposure_looks")
         + sum(r["k"] != NA for r in mine) for mine in by_arm.values()],
        [len({r["start"] for r in rows}) == p["populations"]["D1"]["starts"],
         *(x["complete"] for x in stored.values())]]
    return {
        "rows": {"unit-arm": rows, "arm": arms}, "coverage": coverage,
        "tables": tables(p, rows, arms, coverage, protocol["looks"]),
        "checks": [{"check": check, "compared": len(x), "failed": x.count(False)}
                   for check, x in zip(p["deliverables"]["D1"]["checks"], outcomes, strict=True)]}


def d1_of(run: Run) -> Json:
    """The body, when every check and every reconciliation holds."""
    body = body_of(run)
    bad = [c["check"] for c in body["checks"] if c["failed"]]
    bad += [f"reconciliation of {a['arm']}, {x['quantity']}" for a in body["rows"]["arm"]
            for x in a["reconciliation"] if not x["equal"]]
    if bad:
        raise Failed("D1: what does not hold: " + "; ".join(bad))
    return body


# ── the constructed input ───────────────────────────────────────────────────────────────────
#: A course by hand: its looks, its first recovery and its losses. A look is its end and the status
#: in force after it, + or -; f: it failed; d: it failed and had decided a change.
COURSES: Mapping[str, Tuple[str, Any, List[int]]] = {
    "never": ("10- 20- 40- 80- 160- 320- 640-", None, []),
    "horizon": ("10- 20- 40- 80- 160- 320- 640+", 640, []),
    "kept": ("10- 20- 40- 80- 160- 320+ 640+", 320, []),
    "lost": ("10- 20+ 40- 80- 160- 320- 640-", 20, [40]),
    "failed": ("10+ 20+f 40+ 50+d 55+ 60+f 80+d 160- 320- 640-", 10, [160]),
    "off": ("10+ 20+ 30- 40- 80- 160- 320- 640-", 10, [30]),
    "returned": ("10+ 20- 40+ 80+ 160+ 320+ 640+", 10, [20]),
    "twice": ("10+ 20+ 40- 80+ 160- 320- 640-", 10, [40, 160])}
SCHEDULE = [10, 20, 40, 80, 160, 320, 640]
#: The courses of the units of each arm, in their order: they give the verified counts.
ARMS: Mapping[str, Mapping[str, int]] = {
    "S1": {"kept": 568, "horizon": 11, "never": 161},
    "S0": {"failed": 1, "off": 1, "returned": 1, "twice": 1, "lost": 187, "kept": 482, "never": 67},
    "S0-100": {"lost": 17, "kept": 686, "never": 37},
    "S0-1000": {"kept": 700, "horizon": 40},
    "S0-10000": {"horizon": 1, "never": 739}}
#: The row of results.json of each arm, by hand, in the order of `TABLE`.
TABLE = ("units", "recovered at the horizon", "recovered at some look", "first recovery",
         "follow-up", "at risk", "relapsed", "looks of relapses")
RECOVERY: Mapping[str, Tuple[Any, ...]] = {
    "S1": (740, 579, 579, [320] * 568 + [640] * 11, [0] * 11 + [320] * 568, 568, 0, []),
    "S0": (740, 483, 673, [10] * 4 + [20] * 187 + [320] * 482,
           [320] * 482 + [620] * 187 + [630] * 4, 673, 191, [20, 30] + [40] * 188 + [160, 160]),
    "S0-100": (740, 686, 703, [20] * 17 + [320] * 686, [320] * 686 + [620] * 17, 703, 17,
               [40] * 17),
    "S0-1000": (740, 740, 740, [320] * 700 + [640] * 40, [0] * 40 + [320] * 700, 700, 0, []),
    "S0-10000": (740, 1, 1, [640], [0], 0, 0, [])}


def written(text: str, first: Any, losses: List[int]) -> Tuple[Json, List[Json]]:
    """What metrics.jsonl and unit_arms.jsonl.gz hold of a course."""
    looks = [(int(x.rstrip("+-fd")), "+" in x, x[-1]) for x in text.split()]
    return {
        "complete": True, "looks": [{"end": e, "recovered": on} for e, on, _ in looks],
        "recovered": looks[-1][1], "first_recovery": first, "relapses": losses,
        "follow_up": None if first is None else HORIZON - first,
        "at_risk": first not in (None, HORIZON),
        "failed_looks": sum(mark in "fd" for _, _, mark in looks),
        "event_looks": sum(e not in SCHEDULE for e, _, _ in looks),
        "failed_decisions": [[e, "solve", 1] for e, _, mark in looks if mark == "d"]}, [
        {"end": e, "failed": "no" if mark in "fd" else None,
         "stage": "solve" if mark in "fd" else None} for e, _, mark in looks]


def constructed_set() -> Json:
    """A value for every file of the pass, by its key, and the D1 part of a preflight report."""
    p = I.load()
    final = I.constructed_set()["final/protocol.json"]
    final["looks"] = SCHEDULE
    courses = {arm: [c for c, n in of.items() for _ in range(n)] for arm, of in ARMS.items()}
    metrics, arms = [], []
    for u in final["units"]:
        for arm in u["arms"]:
            inside = u["unit"] < 740             # the last unit is of another stratum
            row, looks = written(*COURSES[courses[arm][u["unit"]] if inside else "never"])
            metrics.append({"unit": u["unit"], "arm": arm, "start": u["start"],
                            "stream": u["stream"], **row})
            arms.append({"unit": u["unit"], "arm": arm, "looks": looks})
    needs = ("joins", "acquisition", "losses_returns_status", "counts", "exposure",
             "recovered_time", "arm_start", "reconciliation", "coverage")
    return {
        "final/protocol.json": final, I.METRICS: metrics, I.UNIT_ARMS: arms,
        I.RESULTS_T15: {"recovery": [{"arm": a, "stratum": "E", **dict(zip(TABLE, x))}
                                     for a, x in RECOVERY.items()]},
        "preflight": {"header": {}, "body": {"populations": [{
            "population": "D1", "parent": None, "original": p["populations"]["D1"]["expected"],
            "observed": 3700, "usable": dict.fromkeys(needs, 3700), "omissions": []}]}}}


def write_constructed(folder: Path, files: Any = None) -> None:
    files = files or constructed_set()
    I.write_constructed(folder, files)
    path = folder / I.HOLDS["preflight"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(I.canonical(files["preflight"]))


# ── D4: the recorded events and their links (tier E) ────────────────────────────────────────
#: The files of the pass, by their keys.
PROTOCOL4, ARMS4, MADE4, TEXTS4, RECORDS4 = (f"validation/{n}" for n in (
    "protocol.json", "unit_arms.jsonl.gz", "deployments.jsonl.gz", "texts.jsonl.gz",
    "records.jsonl.gz"))
#: The unit whose block after the repair ends at its recovery; that of the other one does not.
RECOVERS = 35
NEVER_DIFFER = "none up to the horizon"
SUCCESSFUL, FAILED, NONE = "successful", "failed", "none"
TESTED_FIELDS = ("ledger", "entries", "groups_needed", "tied", "equivalent", "document")
ENTRY_FIELDS = ("weight", "start", "source", "slot", "log_ratio")
FORCED_FIELDS = ("before", "after", "explains", "tied", "document")
#: An absolute path or an address, as `I._private` has them.
PLACE = re.compile(r"(?<![\w.)])/+\w|[A-Za-z]:\\|\\\\\w|\w@\w")
#: A statement, the key it is about, and whether it holds.
Held = Tuple[str, Tuple[int, ...], bool]


def stop_unless(held: Sequence[Held]) -> None:
    bad = [{"check": what, "key": list(key)} for what, key, holds in held if not holds]
    if bad:
        raise Failed("D4: what does not hold: " + "; ".join(
            dict.fromkeys(str(x["check"]) for x in bad)), bad)


def links_of(p: Json) -> List[str]:
    """The seven links, in the words of `definitions.D4.link`."""
    links: List[str] = p["definitions"]["D4"]["link"].split("; ")
    require(len(links) == 7, "D4: another number of links than this code checks")
    return links


def chain_held(links: Sequence[str], unit: int, chain: Sequence[Json], texts: Mapping[str, Json],
               start: str) -> List[Held]:
    """The links 4 to 7 of the transactions of a unit. The body of a look is a digest and enters the
    root as that."""
    held: List[Held] = []
    before, root = (None, EMPTY_ROOT), EMPTY_ROOT
    for n, row in enumerate(chain, 1):
        receipt, record, bodies = row["receipt"], row["record"], row["bodies"]
        require(not bodies if n == 1 else bool(bodies) and type(bodies[-1]) is str
                and all(type(b) is dict for b in bodies[:-1]),
                "D4: a transaction that has not the events of a look and then its record")
        named = [b if type(b) is str else sha256(canonical(b)) for b in bodies]
        for digest in receipt["events"]:
            root = sha256(bytes.fromhex(root) + bytes.fromhex(digest))
        held += [
            (links[3], (unit, n), named == receipt["events"] and all(
                (b["previous_deployment"], b["previous_root"]) == before for b in bodies[:-1])),
            (links[4], (unit, n), receipt["deployment"] == sha256(canonical(
                {**record, **{x: texts[record[x]] for x in ("document", "lineage")}}))),
            (links[5], (unit, n), (receipt["previous_root"], receipt["root"]) == (before[1], root))]
        before = receipt["deployment"], receipt["root"]
    return [*held, (links[6], (unit, 1), chain[0]["record"]["document"] == start)]


def event_of(body: Json, log: H.Log, look: int, end: int) -> H.Event:
    """The event of a body, when it stands in its place and names only events before it."""
    def earlier(n: Any) -> bool:
        return type(n) is int and 0 <= n < len(log) and log[n].kind != H.STATUS
    # the boundary counts the episodes whose reset was read, and the end of a look counts them all
    require(type(body["number"]) is int and (body["number"], body["look"]) == (len(log), look)
            and type(body["boundary"]) is int
            and (log[-1].boundary if log else 0) <= body["boundary"] <= end,
            "D4: an event out of its place")
    kind, category, of = body["kind"], body["category"], body["refers"]
    require((kind, category) in {(H.CHANGE, F1), (H.CHANGE, F2), (H.CHANGE, TESTED),
                                 (H.WITHDRAW, WITHDRAWAL), (H.STATUS, None)},
            "D4: an event of an unknown kind or category")
    require(of is None if kind == H.CHANGE else earlier(of) and (
        kind == H.STATUS or log[of].category == F1), "D4: an event that refers to no earlier one")
    for _, event, position in body["names"]:
        made = log[event].id_map if earlier(event) else None
        require(made is not None and type(position) is int and 0 <= position < len(made.created),
                "D4: an identifier of no earlier event")
    return H.Event.from_json(body)


class Step(NamedTuple):
    """A look, the bodies of its events, published or attempted, and what is in force after it."""
    look: Json
    events: Sequence[Json]
    log: H.Log
    head: H.Projection

    @property
    def end(self) -> int:
        end: int = self.look["end"]
        return end

    @property
    def failed(self) -> bool:
        return self.look["failed"] is not None

    @property
    def changes(self) -> List[Json]:
        """The changes that the look published."""
        return [] if self.failed else [b for b in self.events if b["kind"] == H.CHANGE]


def walk(links: Sequence[str], unit: int, looks: Sequence[Json], chain: Sequence[Json],
         bench: H.Bench) -> Tuple[List[Step], List[Held]]:
    """The looks of a unit with the head after each, and the links 1 and 2."""
    steps: List[Step] = []
    held: List[Held] = []
    log: H.Log = ()
    for number, k in enumerate(looks):
        decided, here = k["decided"], chain[k["sequence"] - 1]
        require((k["failed"] is None) == (decided is None),
                "D4: a failed look without what it had decided, or a successful one with it")
        events = here["bodies"][:-1] if decided is None else decided["events"]
        after, documents = log, [bench.project(log).sha256]
        for body in events:
            after += (event_of(body, after, number, k["end"]),)
            documents.append(bench.project(after).sha256)
        if decided is None:
            log = after
            held.append((links[0], (unit, k["end"]), documents[-1] == here["record"]["document"]))
        else:
            held.append((links[1], (unit, k["end"]),
                         [decided["head"], *decided["documents"]] == documents))
        steps.append(Step(k, events, log, bench.project(log)))
    return steps, held


def rivals(body: Json) -> Set[str]:
    """The recorded alternatives of a change: another member tied, another qualifying member of its
    class, or another tied repair."""
    own, details = canonical_key(body["operations"]), body["details"]
    tied, known = set(details["tied"]), details.get("equivalent", [])
    require((not tied or own in tied) and (
        body["category"] != TESTED or own in {m["operations"] for m in known}),
        "D4: ties or a class without the change itself")
    return (tied | {m["operations"] for m in known if m["qualifies"]}) - {own}


def shown(text: Optional[str]) -> Optional[str]:
    """A stored text that can end in the message of any exception: as stored, or, when it holds a
    path or an address, its first part and that the rest is withheld. This does not depend on the
    machine; a text that names the machine is left to `I.canonical`, which stops the pass."""
    if text is None or PLACE.search(text) is None:
        return text
    return text.split(": ")[0] + ": withheld"


def event_row(unit: int, step: Step, body: Json) -> Json:
    change, details = body["kind"] == H.CHANGE, body["details"]
    tested = change and body["category"] == TESTED
    if tested:
        details = {**details, "equivalent": [{**m, "planning": shown(m["planning"])}
                                             for m in details["equivalent"]]}
    return {
        "unit": unit, "end": step.end, "attempted": step.failed, "number": body["number"],
        "changes": {x: body[x] for x in ("kind", "category", "operations")},
        "entries_ties_and_class_of_a_tested_change": {
            **{x: details[x] for x in TESTED_FIELDS},
            "entries": [{x: e[x] for x in ENTRY_FIELDS} for e in details["entries"]]}
        if tested else NA,
        "explained_and_tied_repairs_of_a_forced_change":
            {x: details[x] for x in FORCED_FIELDS} if change and not tested else NA,
        "statuses_and_withdrawals": {
            "refers": body["refers"], "status": body["status"], "details": details},
        "margin_to_rivals_outside_the_ties_and_the_class": "U" if tested else NA}


# ── D4: the counts of each label on a relaxed case (tier C) ─────────────────────────────────
COUNTS = ("kept label alone", "added label alone", "both", "neither")
REFERENCES = ("right after the forced repair", "head at the end of the block")
BEFORE, TO_RECOVERY = "block before", "block after, to the recovery"
TO_HORIZON = "block after, to the horizon"
WITHOUT = "block after, to the horizon without a recovery"
#: The end of a look and its records: the number of each and how often it stands there.
Window = Tuple[int, Mapping[int, int]]


class Use(NamedTuple):
    """A site of a parameter: its name, its skill, the position of its channel (None for the
    outcome), its list, its position there, and the labels (kept, added)."""
    name: str
    skill: str
    channel: Optional[int]
    cases: Sequence[Any]
    at: int
    labels: Tuple[str, str]

    def column(self, model: Model, record: Sequence[Any]) -> Optional[str]:
        """The count that a record enters here, None when it does not select the case."""
        if record[0] == "initial":
            return None
        pre, post = state_of(record[1]), state_of(record[3])
        action = model.allowed(pre, record[2])
        if action is None or action.skill != self.skill or model.g.is_goal(pre):
            return None
        found = model.m.first_case(pre if self.channel is None else post, self.cases,
                                   model.g.binding(action))
        if found is not self.cases[self.at]:
            return None
        kept, added = (model.m.apply(pre, action, x) == post if self.channel is None
                       else record[4][self.channel] == x for x in self.labels)
        return COUNTS[2 if kept and added else 0 if kept else 1 if added else 3]


def uses_of(model: Model, parameter: str, kept_is_then: bool) -> List[Use]:
    """The sites (1) and (2) of `definitions.use`, in its order."""
    out = []
    for s in model.domain.skills:
        lists: List[Tuple[str, Optional[int], Sequence[Any]]] = [("outcome", None, s.outcome_cases)]
        lists += [(f"obs:{c.name}", n, x.cases) for n, c in enumerate(model.m.channels)
                  for x in s.observation_cases if x.channel == c.name]
        for kind, channel, cases in lists:
            for n, d in enumerate(case.distribution for case in cases):
                if isinstance(d, Bernoulli) and d.p == parameter:
                    labels = (d.then_label, d.else_label)
                    out.append(Use(f"{s.name}/{kind}[{n}]", str(s.name), channel, cases, n,
                                   labels if kept_is_then else labels[::-1]))
    return out


class Relaxed(NamedTuple):
    """A relaxed case of a unit: the event, its position in 'labels', the side of the kept label,
    and the blocks: a name, the windows, and the two reference heads."""
    unit: int
    event: H.Event
    at: int
    kept_is_then: bool
    blocks: Sequence[Tuple[str, Sequence[Window], Sequence[H.Projection]]]


def relaxed_cases(unit: int, steps: Sequence[Step], equivalent: Callable[[Step], bool],
                  windows: Sequence[Window], bench: H.Bench) -> List[Relaxed]:
    out = []
    for i, step in enumerate(steps):
        for body in step.changes:
            if body["category"] != F1:
                continue
            last, name = len(steps) - 1, TO_HORIZON
            if unit == RECOVERS:
                found = [j for j in range(i, len(steps)) if equivalent(steps[j])]
                last, name = (found[0], TO_RECOVERY) if found else (last, WITHOUT)
            event = step.log[body["number"]]
            right = bench.project(step.log[:event.number + 1])
            made = [op.distribution for op in event.operations if isinstance(op, SetDistribution)]
            require(len(made) == len(event.labels), "D4: labels of another number of cases")
            for at, (d, (parameter, *labels)) in enumerate(zip(made, event.labels)):
                require(isinstance(d, Bernoulli) and d.p == parameter
                        and sorted(labels) == sorted((d.then_label, d.else_label)),
                        "D4: labels that are not those of the relaxed case")
                assert isinstance(d, Bernoulli)
                out.append(Relaxed(unit, event, at, labels[0] == d.then_label, [
                    (BEFORE, windows[:i + 1], (right, step.head)),
                    (name, windows[i + 1:last + 1], (right, steps[last].head))]))
    return out


def parameter_in(head: H.Projection, x: Relaxed) -> Optional[str]:
    """The name there of the parameter of a relaxed case; None when the change is not in effect or
    the document does not have it."""
    for number, operations in head.members:
        if number == x.event.number:
            made = [op.distribution for op in operations if isinstance(op, SetDistribution)]
            d = made[x.at]
            assert isinstance(d, Bernoulli)
            if d.p in {q["name"] for q in head.document()["domain"].get("parameters") or ()}:
                return str(d.p)
    return None


def tier_c(x: Relaxed, records: Mapping[int, Any], model_of: Callable[[str], Model]) -> Json:
    """The row of a relaxed case."""
    row: Json = {"unit": x.unit, "number": x.event.number, "position in labels": x.at,
                 "labels_at_each_use_before": {}, "labels_at_each_use_after": {},
                 "labels_pooled_over_uses": {r: {} for r in REFERENCES},
                 "contradicted_records": {r: {} for r in REFERENCES}}
    for (name, windows, heads), field in zip(x.blocks, (
            "labels_at_each_use_before", "labels_at_each_use_after"), strict=True):
        for reference, head in zip(REFERENCES, heads, strict=True):
            model, parameter = model_of(head.text), parameter_in(head, x)

            def counted(of: Callable[[Any], Any]) -> Dict[str, Counter[Any]]:
                """How many records `of` gives each value, in every window and in the block."""
                found: Dict[str, Counter[Any]] = {name: Counter()}
                for end, window in windows:
                    mine = found[f"window to {end}"] = Counter[Any]()
                    for i, n in window.items():
                        mine[of(records[i])] += n
                    found[name].update(mine)
                return found
            row["contradicted_records"][reference].update({
                w: n[True] for w, n in counted(lambda r: trials(model, r) is None).items()})
            if parameter is None:
                row[field][reference] = row["labels_pooled_over_uses"][reference][name] = NA
                continue
            uses = {use.name: {
                w: {c: n[c] for c in COUNTS}
                for w, n in counted(functools.partial(use.column, model)).items()}
                for use in uses_of(model, parameter, x.kept_is_then)}
            row[field][reference] = uses
            row["labels_pooled_over_uses"][reference][name] = {
                c: sum(u[name][c] for u in uses.values()) for c in COUNTS}
    return row


# ── D4: the alignment, the differences and the tables ───────────────────────────────────────
def aligned(traces: Mapping[int, Sequence[Step]], start: H.Projection,
            told: Callable[[H.Projection], Json]) -> Tuple[List[Json], Json]:
    """The rows of the union of the look ends, after the row 0, and the first differences. What is
    compared is the head in force and the ordered list of the published changes up to the row."""
    rows = []
    # the head in force, and the changes so far
    now: Dict[int, Tuple[H.Projection, Tuple[str, ...]]] = {u: (start, ()) for u in traces}
    first: Json = dict.fromkeys(("structure", "family", "change"), NEVER_DIFFER)
    for end in sorted({0, *(s.end for steps in traces.values() for s in steps)}):
        row: Json = {"end": end, "aligned_rows": {}, "carried_forward": {}}
        for u, steps in traces.items():
            step = next((s for s in steps if s.end == end), None)
            made = step.changes if step else []
            if step:
                now[u] = step.head, (*now[u][1], *(canonical_key(b["operations"]) for b in made))
            look = NONE if step is None else FAILED if step.failed else SUCCESSFUL
            row["aligned_rows"][str(u)] = {
                "look": look, "document": now[u][0].sha256,
                "family status": told(now[u][0])["family"], "changes": [b["number"] for b in made]}
            row["carried_forward"][str(u)] = look != SUCCESSFUL
        one, two = ({**told(head), "change": changes} for head, changes in now.values())
        for what, found in first.items():
            if found == NEVER_DIFFER and one[what] != two[what]:
                first[what] = end
        rows.append(row)
    return rows, first


def tables_d4(p: Json, traces: Mapping[int, Sequence[Step]], rows: Json, first: Json,
              relaxed: Sequence[Relaxed], coverage: Json,
              told: Callable[[H.Projection], Json], start: H.Projection) -> Json:
    """The cells of T4.1 to T4.5. T4.1 to T4.3 list rows and have no denominator."""
    spec = {t["id"]: t for t in p["deliverables"]["D4"]["tables"]}
    made: Dict[str, List[Json]] = {name: [] for name in spec}

    def put(table: str, part: Json, columns: Mapping[str, Any], **more: int) -> None:
        made[table] += [{**part, "column": c, "over": spec[table]["over"][0], "value": v, **more}
                        for c, v in columns.items()]

    for row in rows["row"]:
        for u, steps in traces.items():
            mine = row["aligned_rows"][str(u)]
            step = next((s for s in steps if s.end == row["end"]), None)
            put("T4.1", {"unit": u, "row": str(row["end"])}, {
                "look": mine["look"], "carried forward": row["carried_forward"][str(u)],
                "status": step.look["status"] if step else NA,
                "changes": joined([b["category"] for b in step.changes] if step else []),
                "family status": mine["family status"], "document": mine["document"]})

    for name, what in zip(spec["T4.2"]["rows"].split("; "), first, strict=True):
        cells: Json = {"episode": first[what]}
        for u, steps in traces.items():
            if first[what] == NEVER_DIFFER:
                cells[f"unit {u}"] = NA
                continue
            past = [s for s in steps if s.end <= first[what]]
            cells[f"unit {u}"] = (joined([
                canonical_key(b["operations"]) for s in past if s.end == first[what]
                for b in s.changes]) if what == "change"
                else told(past[-1].head if past else start)[what])
        put("T4.2", {"row": name}, cells)

    for u, steps in traces.items():
        published = [b for s in steps if not s.failed for b in s.events]
        for s in steps:
            for b in (b for b in s.events if b["kind"] == H.CHANGE):
                d, tested = b["details"], b["category"] == TESTED
                later = s.events if s.failed else published
                # {n} of the sentence follows from 'tied' and 'equivalent' of the event row
                state = "attempted" if s.failed else "published"
                put("T4.3", {"unit": u, "row": f"look at {s.end}, event {b['number']}, {state}"}, {
                    "look": s.end, "operations": joined([op["op"] for op in b["operations"]]),
                    "entries": joined([
                        f"weight {e['weight']}, start {e['start']}, {e['source']}, log ratio "
                        f"{e['log_ratio']}" for e in d["entries"]]) if tested else NA,
                    "ties": len(d["tied"]), "class": len(d["equivalent"]) if tested else NA,
                    "explains": NA if tested else len(d["explains"]),
                    "status events": joined([
                        e["status"] or e["kind"] for e in later if e["refers"] == b["number"]])})

    for x, row in zip(relaxed, rows["relaxed case"], strict=True):
        for (block, windows, _), field in zip(x.blocks, (
                "labels_at_each_use_before", "labels_at_each_use_after"), strict=True):
            total = sum(n for _, window in windows for n in window.values())
            parts = [*(f"window to {end}" for end, _ in windows), block]
            for reference in REFERENCES:
                def rest(part: str, use: str, columns: Mapping[str, Any]) -> None:
                    where = "whole block" if part == block else part
                    put("T4.4", {"unit": x.unit, "row": "; ".join((
                        f"event {x.event.number}, label {x.at}", block, reference, where, use))},
                        columns, denominator=total)
                uses = row[field][reference]
                for part in parts:
                    for use in () if uses == NA else uses:
                        rest(part, use, uses[use][part])
                    rest(part, "all records", {
                        "contradicted records": row["contradicted_records"][reference][part]})
                pooled = row["labels_pooled_over_uses"][reference][block]
                rest(block, "pooled", dict.fromkeys(COUNTS, NA) if pooled == NA else pooled)
    made["T4.5"] = coverage_cells(p, spec["T4.5"]["over"][0], coverage)
    return made


# ── D4: the pass ────────────────────────────────────────────────────────────────────────────
def _d4(run: Run) -> Json:
    p = run.protocol
    units, checks = p["populations"]["D4"]["units"], p["deliverables"]["D4"]["checks"]
    arm, = p["populations"]["D4"]["arms"]
    found = I._validation(run, Counter()).report()[0]
    coverage = {x: found[x] for x in ("original", "observed", "usable", "omissions")}
    if coverage["omissions"] or [found] != [
            x for x in I.opened(run.read(I.HOLDS["preflight"]))["body"]["populations"]
            if x["population"] == "D4"]:
        raise Failed("D4: the coverage is not whole, or not that of the preflight report",
                     coverage["omissions"])

    protocol = I._whole(run, PROTOCOL4)
    require((protocol["format"], protocol["set"]) == (RAW_FORMAT, I.T15_SETS[0]),
            "D4: another format or another set")
    entries = {u["unit"]: u for u in protocol["units"] if u["unit"] in units}
    starts = {u["start"] for u in entries.values()}
    compared: List[Held] = [(checks[0], (), sorted(entries) == units and len(starts) == 1 and {
        protocol["starts"][s]["stratum"] for s in starts} == {"E"}
        and len({u["stream"] for u in entries.values()}) == 2)]
    stop_unless(compared)
    start = protocol["starts"][starts.pop()]["document"]

    def mine(file: str) -> List[Json]:
        return [r for r in I._lines(run, file) if I._unit_arm(r) in {(u, arm) for u in units}]
    arms = {r["unit"]: r for r in mine(ARMS4)}
    chains: Dict[int, List[Json]] = {u: [] for u in units}
    for r in mine(MADE4):
        chains[r["unit"]].append(r)
    for u in units:
        looks, ends = arms[u]["looks"], [k["end"] for k in arms[u]["looks"]]
        require(ends[-1:] == [HORIZON] and all(a < b for a, b in zip([0, *ends], ends)),
                "D4: look ends that do not increase to the horizon")
        good = [k["failed"] is None for k in looks]
        compared += [
            (checks[2], (u,), [r["receipt"]["sequence"] for r in chains[u]]
             == list(range(1, sum(good) + 2))
             and [k["sequence"] for k in looks] == [1 + sum(good[:n]) for n in range(
                 1, len(good) + 1)]),
            (checks[3], (u,), len(arms[u]["evidence"]) == len(looks))]
    stop_unless(compared)

    wanted = {protocol["true"], start, *(r["record"][x] for c in chains.values() for r in c
                                         for x in ("document", "lineage"))}
    texts = {r["digest"]: r["text"] for r in I._lines(run, TEXTS4) if r["digest"] in wanted}
    links = links_of(p)
    stop_unless([(links[2], (), sha256(canonical(t)) == d) for d, t in texts.items()])
    for u in units:
        stop_unless(chain_held(links, u, chains[u], texts, start))
        check_chain(chains[u], texts, f"unit {u}")       # the receipts and the parents beside it
    bench = H.Bench(texts[start])
    traces: Dict[int, List[Step]] = {}
    for u in units:
        traces[u], held = walk(links, u, arms[u]["looks"], chains[u], bench)
        stop_unless(held)

    @functools.lru_cache(maxsize=None)
    def told_of(text: str) -> Json:
        document = json.loads(text)
        return {"structure": structure_digest(document),
                "family": E.compare_families(texts[protocol["true"]], document).family}

    def told(head: H.Projection) -> Json:
        return told_of(head.text)
    relaxed: List[Relaxed] = []
    for u, steps in traces.items():
        windows: List[Window] = []
        for step, listed in zip(steps, arms[u]["evidence"], strict=True):
            window = Counter[int]()
            for number, n in listed:
                require(n > 0, "D4: a count that is not positive")
                window[number] += n
            windows.append((step.end, window))
        relaxed += relaxed_cases(u, steps, lambda s: bool(told(s.head)["family"]), windows, bench)
    numbers = {i for x in relaxed for _, windows, _ in x.blocks for _, w in windows for i in w}
    records = {i: r for i, r in enumerate(I._lines(run, RECORDS4) if numbers else ())
               if i in numbers}
    model_of = functools.lru_cache(maxsize=None)(lambda text: Model(json.loads(text)))

    head = bench.project(())
    first = {u: next((s.end for s in steps if any(map(rivals, s.changes))), NA)
             for u, steps in traces.items()}
    rows: Json = {
        "unit": [{"unit": u, "start_and_streams": {x: entries[u][x] for x in ("start", "stream")},
                  "start_head": head.sha256, "first_recorded_alternative": first[u],
                  "course_after_another_choice": "U"} for u in units],
        "look": [{
            "unit": u, "end": s.end, "looks": {
                "failed": shown(s.look["failed"]), "stage": s.look["stage"],
                "sequence": s.look["sequence"]},
            "on_schedule": s.end in protocol["looks"], "status": s.look["status"],
            "attempted_decision": {x: s.look["decided"][x] for x in ("head", "documents")}
            if s.failed else NA,
            "documents_from_the_events": s.head.sha256,
            # one link speaks of successful looks alone, and one of failed ones
            "links_checked": {link: NA if n == (0 if s.failed else 1) else True
                              for n, link in enumerate(links)},
            "family_status": told(s.head)["family"], "structure_digest": told(s.head)["structure"]}
            for u, steps in traces.items() for s in steps],
        "event": [event_row(u, s, b) for u, steps in traces.items() for s in steps
                  for b in s.events],
        "transaction": [{"unit": u, "sequence": r["receipt"]["sequence"],
                         "deployments_and_lineage": {"receipt": r["receipt"], **{
                             x: r["record"][x] for x in (
                                 "document", "lineage", "status", "parent", "restores")}}}
                        for u in units for r in chains[u]]}
    rows["row"], differences = aligned(traces, head, told)
    rows["pair"] = [{f"first_difference_in_{name}": differences[what] for name, what in (
        ("structure", "structure"), ("family_status", "family"), ("recorded_change", "change"))}]
    rows["relaxed case"] = [tier_c(x, records, model_of) for x in relaxed]
    compared += [(checks[1], (u,), True) for u in units]       # a link that failed stopped above
    compared += [(checks[4], (r["unit"], r["end"], r["number"]), all(
        re.fullmatch(r"-?(\d+\.\d{9}|inf)", e["log_ratio"]) for e in x["entries"]))
        for r in rows["event"] for x in (r["entries_ties_and_class_of_a_tested_change"],)
        if x != NA]
    stop_unless(compared)
    return {"rows": rows, "coverage": coverage, "checks": [
        {"check": c, "compared": sum(what == c for what, _, _ in compared), "failed": 0}
        for c in checks],
        "tables": tables_d4(p, traces, rows, differences, relaxed, coverage, told, head)}


def d4_of(run: Run) -> Json:
    """The body of d4_traces.json. Whatever else goes wrong is told by its type and its place in this
    code alone: the text of an exception can quote a value."""
    try:
        return _d4(run)
    except (I.Refused, MemoryError):
        raise
    except Exception as error:
        place = [f.lineno for f in traceback.extract_tb(error.__traceback__)
                 if f.filename == __file__][-1]
        raise Failed(f"D4: {type(error).__name__} at line {place}") from None


# ── D4: the constructed input ───────────────────────────────────────────────────────────────
PRESS, SIGNAL = "Press/outcome", "Press/observation/signal"
SOFT = LiftedLiteral(Predicate(PredicateName("soft"), ("x",)))
#: The records, by number: 'Press(i)' lights the item i or not, which is soft or not.
_LIT, _LIT_J, _SOFT = ["lit", ["i"]], ["lit", ["j"]], ["soft", ["i"]]
RECORDS: Sequence[List[Any]] = (
    ["initial", []], ["initial", [_SOFT]],
    ["step", [], "Press(i)", [_LIT], ["lo"]], ["step", [], "Press(i)", [], ["lo"]],       # 2, 3
    ["step", [_SOFT], "Press(i)", [_LIT, _SOFT], ["lo"]],                                 # 4
    ["step", [_SOFT], "Press(i)", [_SOFT], ["lo"]],                                       # 5
    ["step", [], "Press(i)", [_LIT], ["hi"]], ["step", [], "Press(i)", [_LIT_J], ["lo"]],  # 6, 7
    ["step", [_LIT], "Press(i)", [_LIT], ["lo"]],                                         # 8
    ["step", [_LIT, _LIT_J], "Press(i)", [_LIT, _LIT_J], ["lo"]],        # 9, from a goal state
    ["step", [], "Press(j)", [_LIT_J], ["lo"]])                                           # 10
#: An event to record: its kind or category, what it refers to or its operations at the head, and
#: for a status its text; then what differs in its details.
Spec = Tuple[Any, ...]
RELAX: Spec = (F1, lambda head: (AddParameter("learned_1", NEW_PRIOR), SetDistribution(
    PRESS, head.lineage.ids(PRESS)[-1], Bernoulli("learned_1", "up", "down"))))


def split(node: str, value: Any, **details: Any) -> Spec:
    """A tested split of the last case of a list, on whether the item is soft."""
    return (TESTED, lambda head: (SplitCase(node, head.lineage.ids(node)[-1], SOFT, value),),
            details)


UP, TIED = split(PRESS, Deterministic("up")), split(
    PRESS, Bernoulli("learned_1", "down", "up"), rivals=1)
#: The looks of the units: the end, its events, its records with their counts; a failed one ends in
#: its stage. Soft items light: the unit 35 relaxes the one case and then learns what explains it.
COURSES4: Mapping[int, Sequence[Tuple[Any, ...]]] = {
    35: ((10, [], [[0, 10], [2, 4]]), (20, [RELAX], [[0, 10], [3, 2], [4, 5]]),
         (30, [UP], [[3, 1], [4, 6]], "solve"), (40, [UP], [[4, 1], [6, 1]]),
         (80, [(H.STATUS, 1, H.PERMANENT)], [[3, 7]]), (160, [], []), (320, [], [[2, 1]]),
         (640, [], [[3, 1]])),
    36: ((10, [], [[1, 10], [2, 2]]), (20, [RELAX], [[3, 3], [2, 4]]),
         (40, [TIED], [[4, 5], [5, 2], [2, 3], [3, 1], [7, 1], [8, 2], [9, 1], [10, 1]]),
         (50, [(H.STATUS, 1, H.ROLLED_BACK)], [[5, 1]]), (80, [], []),
         (160, [(H.WITHDRAW, 0)], [[2, 3]]), (320, [(H.STATUS, 3, H.ROLLED_BACK)], [[3, 2]]),
         (640, [], [[4, 2]]))}


def recorded(unit: int, course: Sequence[Tuple[Any, ...]], document: Json,
             texts: Dict[str, Json]) -> Tuple[Json, List[Json]]:
    """What the writer stores of a course: the row of the unit, and its transactions."""
    bench = H.Bench(document)
    made: List[Json] = []
    looks: List[Json] = []
    log: H.Log = ()

    def text(value: Json) -> str:
        digest = sha256(canonical(value))
        texts[digest] = value
        return digest

    def event(spec: Spec, log: H.Log, look: int, end: int) -> H.Event:
        kind, of, *more = spec
        place = len(log), H.STATUS if kind == H.STATUS else H.WITHDRAW, look, end
        if kind == H.STATUS:
            return H.Event(*place, refers=of, status=more[0])
        if kind == H.WITHDRAW:
            return H.Event(*place, refers=of, category=WITHDRAWAL, details=canonical_key({
                "document": "", "before": "", "status_before": H.PROVISIONAL, "warranted_by": [],
                "explained_by_rest": True}))
        head = bench.project(log)
        operations: Tuple[Operation, ...] = of(head)
        applied = apply(head.lineage, operations)
        given = H.stated(head, kind, operations, applied)
        more = more[0] if more else {}
        digest = sha256(applied.text.encode())
        member = {"operations": operations_key(operations), "document": digest, "qualifies": True, "planning": None}
        others = [{**member, "operations": f"rival {n}"} for n in range(more.get("rivals", 0))]
        details = {"before": 2, "after": 0, "explains": ["a record"], "tied": []} \
            if kind != TESTED else {
                "ledger": structure_digest(head.document()), "groups_needed": [], "tied": [],
                "entries": [{"weight": "1/7", "start": 0, "source": "sweep", "slot": None,
                             "log_ratio": "4.500000000"}],
                "equivalent": [member, *others, {**member, "operations": "no rival",
                                                 "qualifies": False}]}
        return H.Event(len(log), H.CHANGE, look, end, details=canonical_key(
            {**details, "document": digest}), **given)

    def deploy(bodies: List[Any]) -> None:
        head, last = bench.project(log), made[-1]["receipt"] if made else None
        root = last["root"] if last else EMPTY_ROOT
        named = [x if type(x) is str else sha256(canonical(x)) for x in bodies]
        after = root
        for digest in named:
            after = sha256(bytes.fromhex(after) + bytes.fromhex(digest))
        record: Json = {**dict.fromkeys(_DEPLOYMENT_KEYS, "constructed"), "document": head.document(),
                  "lineage": head.to_json(), "log_root": after, "status": H.CONSISTENT,
                  "parent": last and last["deployment"], "restores": None}
        made.append({"unit": unit, "arm": "S1", "bodies": bodies, "receipt": {
            "sequence": len(made) + 1, "previous_receipt": last and sha256(canonical(last)),
            "previous_root": root, "root": after, "events": named,
            "deployment": sha256(canonical(record))}, "record": {
                **record, **{x: text(record[x]) for x in ("document", "lineage")}}})

    deploy([])
    for number, (end, events, _, *stage) in enumerate(course):
        after, documents = log, [bench.project(log).sha256]
        for spec in events:
            after += (event(spec, after, number, end),)
            documents.append(bench.project(after).sha256)
        bodies = [e.to_json() for e in after[len(log):]]
        if not stage:
            last, log = made[-1]["receipt"], after
            deploy([*({**b, "previous_deployment": last["deployment"],
                       "previous_root": last["root"]} for b in bodies),
                    sha256(f"the look at {end}".encode())])
        looks.append({
            "end": end, "failed": f"{stage[0]}: no" if stage else None,
            "stage": stage[0] if stage else None, "status": H.CONSISTENT, "sequence": len(made),
            "decided": {"head": documents[0], "events": bodies, "documents": documents[1:]}
            if stage else None})
    return {"unit": unit, "arm": "S1", "looks": looks, "evidence": [x[2] for x in course]}, made


def constructed_d4(courses: Mapping[int, Sequence[Tuple[Any, ...]]] = COURSES4) -> Json:
    """A value for every file of the pass, by its key, and the D4 part of a preflight report. The
    toy is that of T13: 'Press(x)' lights an item or not, and the channel says 'lo'."""
    from tests.test_t13_score import atom, one, toy, two
    nothing: List[Json] = []
    lo, prior = [(nothing, one("lo"))], {"h": ("1", "1")}
    start = toy([([], one("up"))], lo, prior, "h")
    true = toy([([atom("soft", "x")], one("up")), ([], two("p", "up", "down"))], lo,
               {**prior, "p": ("1", "1")}, "h")
    texts = {sha256(canonical(x)): x for x in (start, true)}
    first, second = texts
    made = [recorded(u, course, start, texts) for u, course in courses.items()]
    other = {"unit": 34, "arm": "S1"}                      # a row that is not read beyond its key
    needs = ("joins", "trace", "alignment", "first_differences", "tier_c", "coverage")
    return {
        PROTOCOL4: {
            "format": RAW_FORMAT, "set": I.T15_SETS[0], "looks": SCHEDULE, "true": second,
            "units": [{"unit": 34, "start": "other"}, *({
                "unit": u, "start": "s", "stream": u % 5, "arms": ["P", "S1"]} for u in courses)],
            "starts": {"s": {"stratum": "E", "document": first}}},
        ARMS4: [other, *(row for row, _ in made)], MADE4: [other, *(r for _, x in made for r in x)],
        TEXTS4: [{"digest": "0" * 64}, *({"digest": d, "text": t} for d, t in texts.items())],
        RECORDS4: [*RECORDS, None],
        "preflight": {"header": {}, "body": {"populations": [{
            "population": "D4", "parent": None, "original": 2, "observed": 2,
            "usable": dict.fromkeys(needs, 2), "omissions": []}]}}}


def write_constructed_d4(folder: Path, files: Any = None) -> None:
    write_constructed(folder, files or constructed_d4())


WORKS: Mapping[str, Work] = {
    "d1": Work(d1_of, write_constructed, "thirty minutes"),
    "d4": Work(d4_of, write_constructed_d4, "thirty minutes")}

if __name__ == "__main__":
    I.main(WORKS, __file__)
