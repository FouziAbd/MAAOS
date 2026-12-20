"""Thesis phase T10: the committed results of the second test run `t10test2` (ADR
`docs/decisions/T10_REPAIR.md`, Amendment 6: protocol v3 with the precondition guard, the gated
model only, samples 21-40, a whole-run budget of 400 requests).

The checks are those of `tests/test_t10_results.py` (t10test1), imported from it and run on
this run's files (`RunFiles`); only the state block below and the checks of this run's own shape
(one start, three arms, the guard) are written here. The files:

    docs/thesis/results/t10/replies/t10test2/      manifest, request, raw replies, repair.json
    docs/thesis/results/t10/t10test2/              repair_curves.json, alarm_windows.json,
                                                   policies/  (regenerated, opt-in Julia, by
    python -B -m tests.t10_curves --regenerate WORKDIR --run t10test2 \\
        --out docs/thesis/results/t10/t10test2)

The result files are committed with these tests: a missing file FAILS (nothing skips but the
`MAAOS_T10_FULL=1` opt-ins). `MAAOS_T10_RESULTS` and `MAAOS_T10_FULL=1` act as in the first
module.
"""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from pomdp import repair as rp
from tests import t10_curves as tc
from tests import t10_repair as h
from tests.test_t10_results import (
    ALARM,
    FULL,
    REPLIES,
    RESULTS,
    RunFiles,
    base_points,
    check_alarm_file,
    check_alarm_windows,
    check_bounds,
    check_every_arm,
    check_every_candidate,
    check_fits,
    check_flagged_shares,
    check_full_replay,
    check_gated_items,
    check_gated_numbers,
    check_manifest,
    check_members_and_documents,
    check_missing_list,
    check_no_personal_detail,
    check_policies,
    check_policy_files,
    check_provenance,
    check_rebuilt,
    check_repair_replay,
    check_repaired_explain,
    check_ringing,
    check_row_totals,
    check_sign_test,
    check_tables_row_for_row,
    expected_members,
    rounds_sha,
)

# ═══ THE STATE OF THE COMMITTED FILES ══════════════════════════════════════════════════════════
# The only literals of this run; everything outside this block is computed from the files.
#
# repair.json (committed)
EXPECTED_SUMMARY_COMPLETE = True
EXPECTED_MISSING = 0
#: Per repair row: (repaired, true structure); the start row: (usable, repaired as written).
EXPECTED_ROWS: Dict[str, Tuple[int, int]] = {
    "gemma4:31b-cloud": (20, 0),
    "gemma4:31b-cloud/typed": (18, 7),
    "gemma4:31b-cloud/prose": (19, 5),
    "gemma4:31b-cloud/public_log": (0, 0),
}
#: The paired comparison typed against public log (the numbers `check_sign_test` reads).
SUMMARY_NUMBERS: Dict[str, Any] = {"repaired_typed": 18, "repaired_public_log": 0,
                                   "difference": 18, "p": "1/262144"}
#: The rounds whose stored problems hold a guard line, per repair row.
EXPECTED_GUARD_ROUNDS: Dict[str, int] = {
    "gemma4:31b-cloud/typed": 0, "gemma4:31b-cloud/prose": 2,
    "gemma4:31b-cloud/public_log": 27}
#: The guard lines stored in the rounds' problems, per repair row (all positive preconditions of
#: CooperateOpen), recomputed by the guard reading in `TestTheGuardInTheStoredRounds`.
EXPECTED_GUARD_LINES: Dict[str, int] = {
    "gemma4:31b-cloud/typed": 0, "gemma4:31b-cloud/prose": 2,
    "gemma4:31b-cloud/public_log": 55}
#: sha256 of the JSON of the sorted (row, sample, round, answer index, line) of those lines.
EXPECTED_GUARD_LINES_SHA = "ef43de4bb849d1b0625db3575ec54c8823daa1416d5e471e1e7e6ee9e1f0670b"
#: sha256 of the JSON of the sorted (row, sample, round, the round's whole stored content) of
#: every stored round of repair.json (`tests.test_t10_results.stored_rounds`;
#: DEBT-T10-ROUND-VERDICTS, ADR T10 Amendment 7): 254 rounds.
EXPECTED_ROUNDS_SHA = "a9a66738b48ba707b23a086d07945b31e3a92bab823fee2a55c4ca6acdbd600d"
#: sha256 of the committed repair.json file itself (every byte: the content outside the rounds,
#: the order of the stored lists; the full replay, `TestTheFullReplay`, gives these bytes).
EXPECTED_REPAIR_SHA = "a298db6c6f9ca181356dfe7277519a0f2823da2466681470c5d1dac2096c1af0"
#: LM requests the run recorded (every attempt; the commit: 363 requests, 363 answers).
EXPECTED_REQUESTS = 363
#
# The result files (docs/thesis/results/t10/t10test2/; two Julia regenerations, byte-identical)
#: Gate G2 on the gated start (items 2-7 and the complete summary).
EXPECTED_GATE_PASSES: Dict[str, bool] = {
    "item_2": True, "item_3": True, "item_4": True, "item_5": True, "item_6": True,
    "item_7": True, "overall": True}
#: The gated start's numbers.
GATED_NUMBERS: Dict[str, Any] = {
    "usable": 20, "rejected": 20,                                  # item 2
    "lower_bound_f_minus_u": 0.5690761763031567,
    "repaired_typed": 18, "repaired_public_log": 0,                # items 3 and 4
    "difference": 18, "p": "1/262144",                             # item 4
    "lower_bound_r_minus_f": -0.005953851183221004,                # item 5
    "lower_bound_r_minus_u": 0.567309631773403,
    "detection": 0.893, "false_alarms": 0.055,                     # item 6, W = 50
    "item_7_models": 1820, "item_7_points": 5040, "item_7_faults": 0,       # item 7
}
#: Item 6 over the repaired models of every arm (reported, not gated): flagged, windows.
EXPECTED_EVERY_ARM: Tuple[int, int] = (1660, 29600)
#: The fixed sample of refitted points: (at their model's first point, at a later point).
EXPECTED_FIT_POINTS: Tuple[int, int] = (20, 1)
# ═══ end of the state block ════════════════════════════════════════════════════════════════════

RUN = "t10test2"
GATED = "gemma4:31b-cloud"
T2 = RunFiles(RUN, RESULTS / RUN, REPLIES, ALARM)
SAMPLES = list(range(21, 41))
ROWS = (GATED, f"{GATED}/typed", f"{GATED}/prose", f"{GATED}/public_log")


def guard_line(line: str) -> bool:
    """`line` is one of the guard's two sentences (`pomdp.repair.GUARD_POSITIVE`, `..._NEGATIVE`)
    with a skill name and a literal filled in."""
    m = re.match(r"skill (\w+): the patch removes the (negative )?precondition (.+?), and the "
                 r"data hold", line)
    if m is None:
        return False
    template = rp.GUARD_NEGATIVE if m.group(2) else rp.GUARD_POSITIVE
    return line == template.format(S=m.group(1), L=m.group(3))


def repair_rounds(row: str) -> List[Tuple[int, Dict[str, Any]]]:
    return [(x["sample"], r) for x in T2.summary()["rows"][row]["samples"]
            for r in x.get("rounds", [])]


def stored_guard_lines() -> List[Tuple[str, int, int, int, str]]:
    """Every guard line stored in repair.json: (row, sample, round, answer index, line), sorted
    (answer index 0 = the first answer, 1 = the revised one)."""
    return sorted((row, n, r["round"], i, p) for row in ROWS[1:] for n, r in repair_rounds(row)
                  for i, answer in enumerate(r["problems"]) for p in answer if guard_line(p))


def first_guarded(row: str) -> int:
    """The first sample of `row` with a guard line in its stored problems."""
    return next(n for n, r in repair_rounds(row)
                if any(guard_line(p) for answer in r["problems"] for p in answer))


# ── the replies, the manifest and repair.json (committed) ──────────────────────────────────
class TestTheManifest(unittest.TestCase):
    def test_prepare_writes_it(self):
        check_manifest(self, RUN)

    def test_the_protocol_and_the_samples(self):
        m = json.loads((REPLIES / RUN / "manifest.json").read_text(encoding="utf-8"))
        first = json.loads((REPLIES / "t10test1" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["run"], m["setup"], m["prompt"], m["constants"]["ROUNDS"]),
                         (RUN, "wedge_incomplete", "v3", 6))
        self.assertEqual((m["guard"]["version"], m["guard"]["positive"], m["guard"]["negative"]),
                         ("v3", rp.GUARD_POSITIVE, rp.GUARD_NEGATIVE))
        self.assertEqual(m["hashes"]["repair_instructions"],
                         first["hashes"]["repair_instructions"])
        self.assertEqual(m["hashes"]["repair_instructions"], hashlib.sha256(
            rp.REPAIR_INSTRUCTIONS_V2.encode("utf-8")).hexdigest())
        self.assertEqual([r.get("row") or f"{r['start']}/{r['arm']}" for r in m["plan"]["rows"]],
                         list(ROWS))
        self.assertTrue(all(r["samples"] == SAMPLES for r in m["plan"]["rows"]))
        self.assertEqual(m["models"], [GATED])

    def test_the_requests_are_inside_the_budget(self):
        """Every recorded request is counted (no transport failure file) and the run stayed
        inside its budget of 400 (Amendment 6, point 4)."""
        self.assertEqual(sorted(p.name for p in (REPLIES / RUN).rglob("transport_failures.json")),
                         [])
        used = h.stored_requests(RUN, h.plan_of(RUN), REPLIES)
        self.assertEqual(used, EXPECTED_REQUESTS)
        self.assertLessEqual(used, h.plan_of(RUN).max_calls or 0)


class TestTheSummary(unittest.TestCase):
    def test_the_state(self):
        s = T2.summary()
        self.assertEqual((s["run"], s["complete"], len(s["missing"]), s["harness_errors"]),
                         (RUN, EXPECTED_SUMMARY_COMPLETE, EXPECTED_MISSING, []))
        self.assertEqual(sorted(s["rows"]), sorted(ROWS))        # stored with sorted keys
        for name, row in s["rows"].items():
            with self.subTest(row=name):
                self.assertTrue(row["complete"])
                self.assertEqual([x["sample"] for x in row["samples"]], SAMPLES)
                if name == GATED:
                    got = (sum(1 for x in row["samples"] if x["verdict"] == "usable"),
                           sum(1 for x in row["samples"] if x["pool"]["repaired"]))
                else:
                    got = (sum(1 for x in row["samples"] if x["repaired"]),
                           sum(1 for x in row["samples"] if x["true_structure"]))
                self.assertEqual(got, EXPECTED_ROWS[name])

    def test_the_sign_test(self):
        check_sign_test(self, T2, GATED, SUMMARY_NUMBERS)
        self.assertEqual(Fraction(SUMMARY_NUMBERS["p"]), Fraction(1, 2 ** 18))

    def test_the_row_totals(self):
        check_row_totals(self, T2)

    def test_every_stored_round_is_the_state(self):
        """The content of every stored round (verdicts, numbers, patches, problems), also of
        the samples the default suite does not replay (DEBT-T10-ROUND-VERDICTS)."""
        self.assertEqual(rounds_sha(T2), EXPECTED_ROUNDS_SHA)

    def test_the_repair_file_is_the_state(self):
        """Every byte of repair.json, independently of the result file's provenance tie."""
        self.assertEqual(hashlib.sha256(h.summary_path(RUN, REPLIES).read_bytes()).hexdigest(),
                         EXPECTED_REPAIR_SHA)

    def test_the_missing_list_is_the_pending_samples(self):
        check_missing_list(self, T2)


class TestTheGuardInTheStoredRounds(unittest.TestCase):
    """Every stored round whose problems hold a guard line agrees with the loop: the guard runs
    only on an answer the other checks accept (its lines are the answer's only problems); a
    refused first answer has a revised one; a refused revised answer makes the round invalid.

    The lines themselves: the default run pins their number per row and a sha256 over the
    sorted (row, sample, round, answer index, line). It does not recompute them: the guard
    reading of the run (`tests.t10_repair.guard_reading`: about 100 s, of which about 70 s
    after the data are loaded) is over the default budget. Two opt-ins tie them to the guard's
    code: the guard reading below (`MAAOS_T10_FULL=1`), which recomputes exactly this set, and
    the full replay of repair.json (`TestTheFullReplay`), which recomputes every round's
    problems through the loop."""

    def test_every_round_agrees_with_the_loop(self):
        counts: Dict[str, int] = {}
        for row in ROWS[1:]:
            counts[row] = 0
            for n, r in repair_rounds(row):
                with self.subTest(row=row, sample=n, round=r["round"]):
                    problems = r["problems"]
                    self.assertIn(len(problems), (1, 2))
                    self.assertEqual(len(problems) == 2, bool(problems[0]))
                    self.assertEqual(r["verdict"] == "invalid", bool(problems[-1]))
                    guarded = [any(guard_line(p) for p in answer) for answer in problems]
                    for answer, g in zip(problems, guarded):
                        if g:
                            self.assertTrue(all(guard_line(p) for p in answer), answer)
                    if guarded[0]:
                        self.assertEqual(len(problems), 2)
                    if guarded[-1]:
                        self.assertEqual(r["verdict"], "invalid")
                    counts[row] += any(guarded)
        self.assertEqual(counts, EXPECTED_GUARD_ROUNDS)

    def test_the_stored_lines_are_the_state(self):
        lines = stored_guard_lines()
        self.assertEqual({row: sum(1 for x in lines if x[0] == row) for row in ROWS[1:]},
                         EXPECTED_GUARD_LINES)
        self.assertEqual(hashlib.sha256(json.dumps(lines).encode("utf-8")).hexdigest(),
                         EXPECTED_GUARD_LINES_SHA)

    @unittest.skipUnless(FULL, "MAAOS_T10_FULL=1: the guard reading of the run (about 100 s)")
    def test_the_guard_reading_gives_exactly_the_stored_lines(self):
        """Under v3 the other checks accept a guard-refused answer, so the reading, which runs
        the guard on every accepted answer of the stored rounds, gives exactly the stored lines."""
        reading = h.guard_reading(RUN, h.plan_of(RUN), h.SETUPS["wedge_incomplete"], REPLIES)
        index = {"first": 0, "revised": 1}
        again = sorted((f["row"], f["sample"], f["round"], index[f["answer"]],
                        (rp.GUARD_NEGATIVE if f["kind"] == "negative" else rp.GUARD_POSITIVE)
                        .format(S=f["skill"], L=f["literal"])) for f in reading["findings"])
        self.assertEqual(again, stored_guard_lines())

    def test_the_sentences_are_recognized(self):
        line = rp.GUARD_POSITIVE.format(S="CooperateOpen", L="at(partner, handle_right)")
        self.assertTrue(guard_line(line))
        self.assertTrue(guard_line(rp.GUARD_NEGATIVE.format(S="Goto", L="at(*, place)")))
        self.assertFalse(guard_line(line.replace("Keep", "Kept")))
        self.assertFalse(guard_line("skill: missing keys ['preconditions'], unknown keys []"))


class TestTheRepairReplay(unittest.TestCase):
    """Gate item 1, first half, on this run: the first repaired typed sample (the replay
    candidate of the policy tests), and the first sample of
    the prose arm (its first answer refused by the guard, the revised one committed) and of the
    public-log arm (a revised answer refused, the round invalid) with a guard refusal, through
    the real loop."""

    def test_a_fixed_sample(self):
        typed = next(x["sample"] for x in T2.summary()["rows"][f"{GATED}/typed"]["samples"]
                     if x["repaired"])
        samples = [(f"{GATED}/typed", typed),
                   (f"{GATED}/prose", first_guarded(f"{GATED}/prose")),
                   (f"{GATED}/public_log", first_guarded(f"{GATED}/public_log"))]
        self.assertEqual(samples, [(f"{GATED}/typed", 22), (f"{GATED}/prose", 32),
                                   (f"{GATED}/public_log", 21)])
        check_repair_replay(self, T2, samples)


class TestNoPersonalDetail(unittest.TestCase):
    def test_no_file_of_the_run_carries_one(self):
        base = REPLIES / RUN
        files = [p for p in base.rglob("*") if p.is_file()]
        self.assertGreater(len(files), 100)
        check_no_personal_detail(self, files, base)
        out = [p for p in T2.out.rglob("*") if p.is_file()]
        self.assertGreater(len(out), 2)
        check_no_personal_detail(self, out, T2.out)


@unittest.skipUnless(FULL, "MAAOS_T10_FULL=1: the full replay of t10test2")
class TestTheFullReplay(unittest.TestCase):
    def test_repair_json_byte_for_byte(self):
        check_full_replay(self, T2)


# ── the result files (committed) ───────────────────────────────────────────────────────────
class TestTheResultFiles(unittest.TestCase):
    def test_the_committed_files_exist(self):
        for path in (T2.curves, T2.windows_file, T2.policies, ALARM):
            self.assertTrue(path.exists(), f"{path} is not committed")

    def test_the_provenance_names_the_current_files(self):
        check_provenance(self, T2, {
            "repair": f"docs/thesis/results/t10/replies/{RUN}/repair.json",
            "alarm_t9": "docs/thesis/results/t10/alarm_t9.json",
            "t9_reference": "docs/thesis/results/t9/generation_curves.json",
            "t8_reference": "docs/thesis/results/t8/learning_curves.json"})

    def test_the_alarm_file_loads_and_is_the_documents(self):
        check_alarm_file(self, T2)

    def test_the_alarm_windows_belong_to_the_document(self):
        check_alarm_windows(self, T2)

    def test_the_policies_are_the_replay_points(self):
        check_policy_files(self, T2)


class TestTheCandidates(unittest.TestCase):
    def test_the_members_and_the_distinct_documents(self):
        check_members_and_documents(self, T2, (GATED,))

    def test_every_candidate_recomputed(self):
        check_every_candidate(self, T2)

    def test_a_repaired_candidate_explains_every_transition_at_every_point(self):
        check_repaired_explain(self, T2)


class TestTheGate(unittest.TestCase):
    def test_the_harness_rebuilds_the_document(self):
        check_rebuilt(self, T2)

    def test_items_2_and_5_bounds_recomputed(self):
        check_bounds(self, T2, GATED)

    def test_the_flagged_shares_recomputed(self):
        check_flagged_shares(self, T2)

    def test_the_ringing_numbers_recomputed(self):
        check_ringing(self, T2)

    def test_the_gated_items_recomputed(self):
        check_gated_items(self, T2, GATED)

    def test_the_every_arm_share_is_in_the_file_and_recomputed(self):
        self.assertIn("false_alarms_every_arm", T2.doc()["gate"][GATED]["item_6"])
        check_every_arm(self, T2, GATED)

    def test_the_gate_is_the_state(self):
        g = T2.doc()["gate"]
        self.assertEqual(sorted(g), [GATED])
        got = {k: g[GATED][k]["passes"] for k in g[GATED] if k.startswith("item_")}
        self.assertEqual(dict(got, overall=g[GATED]["passes"]), EXPECTED_GATE_PASSES)
        self.assertEqual((g[GATED]["gated"], g[GATED]["summary_complete"]),
                         (True, EXPECTED_SUMMARY_COMPLETE))
        check_gated_numbers(self, T2, GATED, GATED_NUMBERS)
        self.assertEqual(g[GATED]["item_2"]["lower_bound_f_minus_u"],
                         GATED_NUMBERS["lower_bound_f_minus_u"])
        self.assertEqual(g[GATED]["item_5"]["repaired_models"], GATED_NUMBERS["repaired_typed"])
        public_log = T2.summary()["rows"][f"{GATED}/public_log"]["samples"]
        self.assertEqual(sum(1 for x in public_log if x["repaired"]),
                         GATED_NUMBERS["repaired_public_log"])
        self.assertEqual(g[GATED]["item_4"]["public_log_only"],
                         GATED_NUMBERS["repaired_public_log"])
        self.assertEqual((g[GATED]["item_7"]["incomplete_rows"],
                          g[GATED]["item_7"]["audits_failed"]), ([], []))
        every = g[GATED]["item_6"]["false_alarms_every_arm"]
        self.assertEqual((every["flagged"], every["windows"]), EXPECTED_EVERY_ARM)


def own_first_point(cid: str) -> bool:
    """The candidate's (d = 0, N = 100) model is first seen at its own point (so the stored
    `tables_sha256`, which is the first point's, is this candidate's tables)."""
    e = T2.index().get((cid, 0, tc.GATE_N))
    return e is not None and T2.models()[e["model"]]["first"] == {"candidate": cid, "d": 0,
                                                                  "n": tc.GATE_N}


def tables_candidates() -> List[str]:
    """By rule, from the files: the replay candidate (the first repaired typed sample); the
    first repaired prose candidate whose model is first seen at its own point; the first
    repaired typed sample that needed four rounds and satisfies the same rule."""
    members = T2.doc()["sets"]
    rounds = {x["sample"]: len(x["rounds"])
              for x in T2.summary()["rows"][f"{GATED}/typed"]["samples"] if "rounds" in x}
    replay = expected_members(T2)[f"{GATED}/typed"][0]
    prose = next(m["candidate"] for m in members[f"{GATED}/prose"]["members"]
                 if m["candidate"] == m["sample"] and own_first_point(m["candidate"]))
    four = next(m["candidate"] for m in members[f"{GATED}/typed"]["members"]
                if rounds[int(m["sample"].split("-s")[-1][:2])] == 4
                and own_first_point(m["candidate"]))
    return [replay, prose, four]


class TestPatchedTablesEqualTheReferenceEvaluator(unittest.TestCase):
    """Gate item 1, second half, on this run's models (as the first module for t10test1): a
    patched model's tables equal the reference evaluator row for row at d = 0, N = 100, and
    the tables' sha256 is the stored one. The candidates are chosen by rule
    (`tables_candidates`): the replay candidate (s22-typed); the first repaired prose candidate
    whose model is first seen at its own point (s26-prose: s21-s25 share an earlier
    candidate's model); the first repaired typed sample that needed four rounds and satisfies
    the same rule (s34-typed, four committed rounds; s31-typed, the first with four rounds,
    shares an earlier model)."""

    def test_row_for_row(self):
        candidates = tables_candidates()
        self.assertEqual(candidates, ["gemma4-31b-cloud-s22-typed", "gemma4-31b-cloud-s26-prose",
                                      "gemma4-31b-cloud-s34-typed"])
        check_tables_row_for_row(self, T2, candidates)


def fit_points() -> List[Tuple[str, int, int]]:
    """The first typed candidate and the first start model (stream 0 at every N, N = 100 on
    streams 1-3), and the first prose candidate at (0, 100)."""
    prose = T2.doc()["sets"][f"{GATED}/prose"]["members"][0]["candidate"]
    return base_points(T2, GATED) + [(prose, 0, tc.GATE_N)]


class TestTheFits(unittest.TestCase):
    def test_a_fixed_sample_of_points(self):
        points = fit_points()
        first, later = check_fits(self, T2, points)
        self.assertEqual((first, later), EXPECTED_FIT_POINTS)
        self.assertEqual(first + later, len(points))

    @unittest.skipUnless(FULL, "MAAOS_T10_FULL=1: every point of the index")
    def test_every_point(self):
        check_fits(self, T2, [(e["candidate"], e["d"], e["n"]) for e in T2.doc()["index"]])


class TestThePolicies(unittest.TestCase):
    def test_the_seven_policies(self):
        """The replay candidate is the rule's (`REPLAY_RULE`): the first repaired typed sample
        of the gated start, from repair.json."""
        check_policies(self, T2, expected_members(T2)[f"{GATED}/typed"][0])


if __name__ == "__main__":
    unittest.main()
