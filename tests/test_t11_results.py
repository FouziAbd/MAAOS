"""Thesis phase T11: the committed development reading `docs/thesis/results/t11/development.json`
(ADR `docs/decisions/T11_STRUCTURE_LEARNING.md`, decision 6; written by
`python -B -m tests.t11_structure --development`).

Default checks (no episode data): the file's sha256 is the state below, its parts `known`
(the rewrites, the known cases, r1; well under a second), `t10` and `t9` (the stored summaries
and the start and T9 replays; a few seconds) are recomputed and equal, and the numbers of the
state block below are read from the file. The parts `selection` and `mixed` need the T8
stage-A streams (about 35 s of data generation, about 50 s in all), so they are opt-in:
`MAAOS_T11_FULL=1` regenerates the whole file and compares it byte for byte. A missing file FAILS.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any, Dict, Tuple

from tests import t11_structure as h

FULL = os.environ.get("MAAOS_T11_FULL") == "1"

# ═══ THE STATE OF THE COMMITTED FILES ══════════════════════════════════════════════════════════
# The only literals of this module; everything outside this block is computed from the files.
#
#: sha256 of docs/thesis/results/t11/development.json
EXPECTED_SHA256 = "cd013312b922bb1aba703dae20cb728779797399b26a3db73462291058f37a7a"
#: Per T10 run: (recovered and true structure, recovered only, true structure only, neither).
EXPECTED_AGREEMENT: Dict[str, Tuple[int, int, int, int]] = {
    "t10dev1": (9, 0, 0, 21),
    "t10dev2": (9, 0, 0, 21),
    "t10test1": (61, 30, 0, 70),
    "t10test2": (12, 6, 0, 42),
}
#: Per T10 run: (repair samples, stored final models, samples without a final model).
EXPECTED_FINALS: Dict[str, Tuple[int, int, int]] = {
    "t10dev1": (30, 30, 0), "t10dev2": (30, 30, 0),
    "t10test1": (180, 161, 19), "t10test2": (60, 60, 0),
}
#: Per T10 run, the recovered-only models by cause (Amendment 1 (e)): (more parameters only,
#: preconditions differ only, both, neither).
EXPECTED_CAUSES: Dict[str, Tuple[int, int, int, int]] = {
    "t10dev1": (0, 0, 0, 0), "t10dev2": (0, 0, 0, 0),
    "t10test1": (29, 1, 0, 0), "t10test2": (4, 0, 2, 0),
}
#: The mixed typed rows (Amendment 1 (e)): (finals, recovered, top set, top recovered,
#: top true structure, top repaired, top preconditions equal, best recovered score, best other).
EXPECTED_MIXED: Dict[str, Tuple[Any, ...]] = {
    "t10test1/gemma4:31b-cloud/typed": (18, 5, [2, 3, 4, 5, 7, 10, 11, 13, 14, 19, 20], 4, 4,
                                        11, 4, "-28077.656646", "-28077.656646"),
    "t10test2/gemma4:31b-cloud/typed": (20, 9, [22, 24, 26, 27, 28, 30, 31, 33, 34, 36, 39, 40],
                                        7, 7, 12, 5, "-28077.656646", "-28077.656646"),
}
#: Gate G-S forecasts of items 4 to 6 on T10's control rows (development reading).
EXPECTED_FORECASTS: Dict[str, Any] = {
    "item_4_typed_control_recovered": "20/20",
    "item_5_selected_recovered": {"control/prose": True, "control/typed": True},
    "item_6_recovered_in_top_set": {"control/prose": True, "control/typed": True},
}
#: Per control row: (top set size, selected sample).
EXPECTED_SELECTION: Dict[str, Tuple[int, int]] = {"control/typed": (13, 2),
                                                  "control/prose": (12, 2)}
# ═══ end of the state block ════════════════════════════════════════════════════════════════════


def committed_text() -> str:
    return h.DEVELOPMENT.read_text(encoding="utf-8")


def committed() -> Dict[str, Any]:
    return json.loads(committed_text())


class TestTheCommittedReading(unittest.TestCase):
    def test_the_file_is_the_state(self):
        self.assertEqual(hashlib.sha256(committed_text().encode("utf-8")).hexdigest(),
                         EXPECTED_SHA256)

    def test_the_format(self):
        self.assertEqual(committed()["format"], h.FORMAT)

    def test_the_known_part_recomputed(self):
        recomputed = json.loads(h.dumps({"known": h.known_reading()}))["known"]
        self.assertEqual(committed()["known"], recomputed)

    def test_the_t10_and_t9_parts_recomputed(self):
        # No episode data: the stored summaries, the start replays and T9's replays.
        recomputed = json.loads(h.dumps({"t10": h.t10_reading(), "t9": h.t9_part()}))
        self.assertEqual(committed()["t10"], recomputed["t10"])
        self.assertEqual(committed()["t9"], recomputed["t9"])

    def test_the_agreement_counts(self):
        for run, counts in EXPECTED_AGREEMENT.items():
            c = committed()["t10"][run]["agreement"]["counts"]
            with self.subTest(run=run):
                self.assertEqual((c["recovered_and_true_structure"], c["recovered_only"],
                                  c["true_structure_only"], c["neither"]), counts)

    def test_the_finals_reconcile(self):
        for run, (samples, finals, without) in EXPECTED_FINALS.items():
            r = committed()["t10"][run]
            with self.subTest(run=run):
                self.assertEqual((r["samples"], r["finals_count"], r["without_final_model"]),
                                 (samples, finals, without))
                self.assertEqual(samples, finals + without)
                self.assertEqual(len(r["finals"]), finals)

    def test_the_recovered_only_causes(self):
        for run, causes in EXPECTED_CAUSES.items():
            a = committed()["t10"][run]["agreement"]
            c = a["recovered_only_by_cause"]
            with self.subTest(run=run):
                self.assertEqual((c["more_parameters_only"], c["preconditions_differ_only"],
                                  c["more_parameters_and_preconditions_differ"], c["neither"]),
                                 causes)
                self.assertEqual(sum(causes), a["counts"]["recovered_only"])

    def test_the_mixed_rows(self):
        for name, expected in EXPECTED_MIXED.items():
            r = committed()["mixed"][name]
            with self.subTest(row=name):
                self.assertEqual((r["finals_count"], r["recovered"], r["top_set"],
                                  r["top_recovered"], r["top_true_structure"], r["top_repaired"],
                                  r["top_preconditions_equal_true"], r["best_recovered_score"],
                                  r["best_not_recovered_score"]), expected)

    def test_the_forecasts(self):
        f = committed()["forecasts"]
        self.assertEqual({k: f[k] for k in EXPECTED_FORECASTS}, EXPECTED_FORECASTS)

    def test_the_selection(self):
        rows = committed()["selection"]["rows"]
        for row, (size, selected) in EXPECTED_SELECTION.items():
            with self.subTest(row=row):
                self.assertEqual((rows[row]["top_size"], rows[row]["selected"]), (size, selected))
                self.assertEqual(rows[row]["top_set"], sorted(rows[row]["top_set"]))

    def test_the_held_out_log_likelihoods_match_the_stored_rounds(self):
        rows = list(committed()["selection"]["rows"].items()) + list(committed()["mixed"].items())
        for row, r in rows:
            for f in r["finals"]:
                with self.subTest(row=row, sample=f["sample"]):
                    # None: a final without a committed round has no stored number.
                    self.assertIsNot(f["ll_matches_stored"], False)

    def test_no_path_or_host_name(self):
        text = committed_text()
        self.assertNotIn(str(h.REPO), text)
        for marker in ("/home/", "/tmp/", "\\Users", "/Users/"):
            self.assertNotIn(marker, text)
        host = os.uname().nodename
        if len(host) >= 8:      # a short host name can be an ordinary word of the file
            self.assertNotIn(host, text)


@unittest.skipUnless(FULL, "MAAOS_T11_FULL=1: regenerates the development reading (about 50 s)")
class TestTheFullRegeneration(unittest.TestCase):
    def test_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "development.json"
            h.main(["--development", "--out", str(out)])
            self.assertEqual(out.read_text(encoding="utf-8"), committed_text())


if __name__ == "__main__":
    unittest.main()
