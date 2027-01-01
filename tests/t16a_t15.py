"""T16A, deliverable D1: acquisition, exposure and loss in each arm, on the stored units of T15's
final set (ADR T16A, 2.5 A5; `protocol.json`, `definitions.D1` and `deliverables.D1`).

    python -B -m tests.t16a_t15 d1 --scratch <folder>

A count with its denominator, inside one arm: no difference between arms is computed. The pass ends
without a result when a key is not whole, when a stored value is not reproduced, or when a count is
not the registered one. What is raised names the check, and no value.
"""
from __future__ import annotations

import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Set, Tuple

from tests import t16a_inputs as I
from tests.t16a_inputs import Failed, Json, Run, Work, require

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


WORKS: Mapping[str, Work] = {"d1": Work(d1_of, write_constructed, "thirty minutes")}

if __name__ == "__main__":
    I.main(WORKS, __file__)
