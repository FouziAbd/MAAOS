"""Thesis phase T12: the committed results file of gate G-C, `docs/thesis/results/t12/gate.json`
(ADR `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`, decision 11; written by
`python -B -m tests.t12_gate --regenerate WORK --full`, then copied into the results directory).

Checks, on the file alone (well under a second; no T12 module is run): its sha256 is the state
below; it has the format tag, both modes, every T12 test module in each and every outcome `OK`;
and the default-mode numbers of the state block are read from it. A missing file FAILS.
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from typing import Any, Dict

from tests import t12_gate as gate

COMMITTED = Path(__file__).resolve().parent.parent / "docs/thesis/results/t12" / gate.GATE_FILE

# ═══ THE STATE OF THE COMMITTED FILE ═══════════════════════════════════════════════════════════
# The only literals of this module; everything outside this block is read from the file.
#
#: sha256 of docs/thesis/results/t12/gate.json (the `--full` run of 2026-12-22, made twice with
#: equal bytes).
EXPECTED_SHA256 = "5f8e168b23f032dcc59cbf3f6975fd6ee74bd0ad0bc1b64e1a7adc86a25eccb6"
#: Default mode: the tests each module ran (the implementer's default run, 2026-12-22).
EXPECTED_DEFAULT_TESTS: Dict[str, int] = {
    "test_t12_adapter": 19, "test_t12_bundle": 57, "test_t12_corpus": 34,
    "test_t12_decompose": 5, "test_t12_depends_on": 33, "test_t12_graph": 41,
    "test_t12_labels": 69, "test_t12_operations": 83, "test_t12_patch": 86,
}
#: Default mode: numbers of the module reports, by (module, report key).
EXPECTED_DEFAULT_REPORTS: Dict[str, Any] = {
    "test_t12_decompose/decomposer totals": {"rounds": 265, "replace_skill": 294,
                                             "rewritten": 168},
    "test_t12_operations/stored round patches per run": {
        "t10dev1": [54, 53, 53, 1, 53], "t10dev2": [64, 64, 64, 1, 64],
        "t11dev1": [10, 10, 10, 6, 10], "t11test1": [140, 138, 138, 3, 138]},
    "test_t12_operations/replace with ids on tombstones": {"lineages": 53, "good accepted": 53,
                                                           "bad": 18},
    "test_t12_bundle/item 13: hand-written twin pairs": {"jam": 266, "wedge": 320},
    "test_t12_corpus/stored documents": {"count": 1010, "split": {"object": 291, "string": 297,
                                                                  "scan": 422}},
    "test_t12_adapter/records of the seq-all walks": 208,
}
# ═══ end of the state block ════════════════════════════════════════════════════════════════════


def committed_text() -> str:
    if not COMMITTED.exists():
        raise AssertionError(f"{COMMITTED} is missing: run python -B -m tests.t12_gate "
                             "--regenerate WORK --full and commit WORK/gate.json there")
    return COMMITTED.read_text(encoding="utf-8")


class TestTheCommittedGateFile(unittest.TestCase):

    def test_the_file_is_the_state(self) -> None:
        self.assertEqual(hashlib.sha256(committed_text().encode("utf-8")).hexdigest(),
                         EXPECTED_SHA256)

    def test_format_modes_modules_and_outcomes(self) -> None:
        text = committed_text()
        data = json.loads(text)
        self.assertEqual(gate.dumps(data), text)                    # canonical
        self.assertEqual(data["format"], gate.FORMAT)
        self.assertEqual(sorted(data), sorted(("format",) + gate.MODES))
        for mode in gate.MODES:
            with self.subTest(mode=mode):
                self.assertEqual(sorted(data[mode]), gate.modules())
                for name, entry in data[mode].items():
                    self.assertEqual(entry["outcome"], "OK", (mode, name))
                    self.assertGreater(entry["tests"], 0, (mode, name))

    def test_the_default_numbers(self) -> None:
        default = json.loads(committed_text())["default"]
        self.assertEqual({name: entry["tests"] for name, entry in default.items()},
                         EXPECTED_DEFAULT_TESTS)
        for key, expected in EXPECTED_DEFAULT_REPORTS.items():
            module, part = key.split("/", 1)
            with self.subTest(key=key):
                self.assertEqual(default[module]["report"][part], expected)


if __name__ == "__main__":
    unittest.main()
