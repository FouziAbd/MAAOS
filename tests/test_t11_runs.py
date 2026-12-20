"""Thesis phase T11, subtask S2a: the injections, the rule for the gated list and the run harness
`tests/t11_runs.py` (ADR `docs/decisions/T11_STRUCTURE_LEARNING.md`, decisions 3, 4, 6 and 7,
Amendment 1).

Offline: no LLM, no dspy, no Julia. The scripted runs use the development domain's data (T10's
400 pilot episodes, a few seconds to generate); the request-text check on the test rows uses
stream 0's first 100 episodes only. The committed `docs/thesis/results/t11/injections.json` is
pinned by its sha256 in the state block below; its parts that need no episode data (rules 1 and
2, the inverse patches, the hits of rule 4 from the stored T10 summaries) are recomputed by
default, and `MAAOS_T11_FULL=1` regenerates the whole file (the replay of every stored T10 round
through the real loop, the pool verdicts and the 20-stream readings) and compares it byte for
byte. A missing file FAILS.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

from pomdp import repair as rp
from pomdp import structure as st
from pomdp.fit import OUTCOME_SITE, Site
from pomdp.generation import PLACEHOLDER_VERSION, render
from tests import t8_data
from tests import t9_curves as t9
from tests import t10_repair as t10
from tests import t11_runs as h
from tests import t11_structure as s11
from tests.t9_live import CallRecord

FULL = os.environ.get("MAAOS_T11_FULL") == "1"

# ═══ THE STATE OF THE COMMITTED FILES ══════════════════════════════════════════════════════════
# The literals of this module that describe committed files; everything else is computed.
#
#: sha256 of docs/thesis/results/t11/injections.json
EXPECTED_SHA256 = "9b178ad1558001a4dbf51ef57e011be95df11f6f8ed1994e4b784b082388d9d1"
# ═══ end of the state block ════════════════════════════════════════════════════════════════════

#: The target edges of every injection (the true edges it lacks), written out. Hand-derived
#: from the table of ADR T11 decision 3 and the true written model of each domain
#: (`tests.t9_curves.written`); rebuilt by the independent reviewer with its own evaluator on
#: 2026-12-20: equal. Not computed by the code under test.
EXPECTED_TARGETS: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
    "J1": (
        ("ClearJam(A,handle_left,door)", "obs:rattle", "jammed(door)"),
        ("ClearJam(A,handle_right,door)", "obs:rattle", "jammed(door)"),
        ("ClearJam(B,handle_left,door)", "obs:rattle", "jammed(door)"),
        ("ClearJam(B,handle_right,door)", "obs:rattle", "jammed(door)"),
    ),
    "J2": (
        ("CooperateOpen(A,door,B)", "change:open(door)", "jammed(door)"),
    ),
    "W1": (
        ("Inspect(A,door)", "obs:indicator", "jammed(door)"),
        ("Inspect(B,door)", "obs:indicator", "jammed(door)"),
    ),
    "W2": (
        ("CooperateOpen(A,door,A)", "obs:status", "open(door)"),
        ("CooperateOpen(A,door,B)", "obs:status", "open(door)"),
        ("CooperateOpen(B,door,A)", "obs:status", "open(door)"),
        ("CooperateOpen(B,door,B)", "obs:status", "open(door)"),
    ),
    "W3": (
        ("Goto(A,handle_right)", "change:at(A,handle_right)", "at(A,goal)"),
        ("Goto(A,handle_right)", "change:at(A,handle_right)", "at(B,handle_left)"),
        ("Goto(A,handle_right)", "change:at(A,handle_right)", "open(door)"),
    ),
    "W4": (
        ("Goto(A,handle_right)", "change:at(A,handle_right)", "at(A,goal)"),
        ("Goto(A,handle_right)", "change:at(A,handle_right)", "open(door)"),
        ("Goto(B,handle_left)", "change:at(B,handle_left)", "at(B,goal)"),
        ("Goto(B,handle_left)", "change:at(B,handle_left)", "open(door)"),
    ),
    "W5": (
        ("Goto(A,handle_left)", "obs:status", "at(A,handle_left)"),
        ("Goto(A,handle_right)", "obs:status", "at(A,handle_right)"),
        ("Goto(B,handle_left)", "obs:status", "at(B,handle_left)"),
        ("Goto(B,handle_right)", "obs:status", "at(B,handle_right)"),
    ),
    "W6": (
        ("Enter(A,door)", "change:at(A,handle_left)", "at(A,goal)"),
        ("Enter(A,door)", "change:at(A,handle_left)", "at(A,handle_left)"),
        ("Enter(A,door)", "change:at(A,handle_left)", "at(A,handle_right)"),
        ("Enter(A,door)", "change:at(A,handle_left)", "open(door)"),
        ("Enter(A,door)", "change:at(A,handle_right)", "at(A,goal)"),
        ("Enter(A,door)", "change:at(A,handle_right)", "at(A,handle_left)"),
        ("Enter(A,door)", "change:at(A,handle_right)", "at(A,handle_right)"),
        ("Enter(A,door)", "change:at(A,handle_right)", "at(B,goal)"),
        ("Enter(A,door)", "change:at(A,handle_right)", "at(B,handle_left)"),
        ("Enter(A,door)", "change:at(A,handle_right)", "open(door)"),
        ("Enter(B,door)", "change:at(B,handle_left)", "at(A,goal)"),
        ("Enter(B,door)", "change:at(B,handle_left)", "at(A,handle_right)"),
        ("Enter(B,door)", "change:at(B,handle_left)", "at(B,goal)"),
        ("Enter(B,door)", "change:at(B,handle_left)", "at(B,handle_left)"),
        ("Enter(B,door)", "change:at(B,handle_left)", "at(B,handle_right)"),
        ("Enter(B,door)", "change:at(B,handle_left)", "open(door)"),
        ("Enter(B,door)", "change:at(B,handle_right)", "at(B,goal)"),
        ("Enter(B,door)", "change:at(B,handle_right)", "at(B,handle_left)"),
        ("Enter(B,door)", "change:at(B,handle_right)", "at(B,handle_right)"),
        ("Enter(B,door)", "change:at(B,handle_right)", "open(door)"),
    ),
    "W7": (
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(A,goal)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(A,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(A,handle_right)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(B,goal)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(B,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(B,handle_right)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "open(door)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "at(A,handle_right)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "at(B,goal)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "at(B,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "open(door)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(A,goal)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(A,handle_left)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(A,handle_right)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(B,goal)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(B,handle_left)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(B,handle_right)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "open(door)"),
        ("Goto(A,handle_right)", "change:at(A,handle_left)", "at(A,handle_left)"),
        ("Goto(A,handle_right)", "change:at(A,handle_left)", "at(B,handle_right)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(A,goal)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(A,handle_left)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(A,handle_right)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(B,goal)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(B,handle_left)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(B,handle_right)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "open(door)"),
        ("Goto(B,handle_left)", "change:at(B,handle_right)", "at(A,handle_left)"),
        ("Goto(B,handle_left)", "change:at(B,handle_right)", "at(B,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(A,goal)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(A,handle_left)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(A,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(B,goal)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(B,handle_left)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(B,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "open(door)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "at(A,goal)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "at(A,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "at(B,handle_left)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "open(door)"),
    ),
    "W8": (),
    "W9": (
        ("ClearJam(A,handle_left,door)", "change:jammed(door)", "at(A,handle_left)"),
        ("ClearJam(A,handle_left,door)", "change:jammed(door)", "jammed(door)"),
        ("ClearJam(A,handle_right,door)", "change:jammed(door)", "at(A,handle_right)"),
        ("ClearJam(A,handle_right,door)", "change:jammed(door)", "jammed(door)"),
        ("ClearJam(B,handle_left,door)", "change:jammed(door)", "at(B,handle_left)"),
        ("ClearJam(B,handle_left,door)", "change:jammed(door)", "jammed(door)"),
        ("ClearJam(B,handle_right,door)", "change:jammed(door)", "at(B,handle_right)"),
        ("ClearJam(B,handle_right,door)", "change:jammed(door)", "jammed(door)"),
    ),
    "P1": (
        ("CooperateOpen(A,door,B)", "applicable", "at(B,handle_right)"),
        ("CooperateOpen(A,door,B)", "change:open(door)", "at(B,handle_right)"),
        ("CooperateOpen(A,door,B)", "change:wedged(door)", "at(B,handle_right)"),
    ),
    "P2": (
        ("Goto(A,handle_left)", "applicable", "at(A,handle_left)"),
        ("Goto(A,handle_left)", "applicable", "at(B,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(B,goal)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(B,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,goal)", "at(B,handle_right)"),
        ("Goto(A,handle_left)", "change:at(A,handle_left)", "at(B,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "at(B,goal)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "at(B,handle_left)"),
        ("Goto(A,handle_left)", "change:at(A,handle_right)", "open(door)"),
        ("Goto(A,handle_right)", "applicable", "at(A,handle_right)"),
        ("Goto(A,handle_right)", "applicable", "at(B,handle_right)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(B,goal)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(B,handle_left)"),
        ("Goto(A,handle_right)", "change:at(A,goal)", "at(B,handle_right)"),
        ("Goto(A,handle_right)", "change:at(A,handle_left)", "at(B,handle_right)"),
        ("Goto(A,handle_right)", "change:at(A,handle_right)", "at(B,handle_right)"),
        ("Goto(B,handle_left)", "applicable", "at(A,handle_left)"),
        ("Goto(B,handle_left)", "applicable", "at(B,handle_left)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(A,goal)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(A,handle_left)"),
        ("Goto(B,handle_left)", "change:at(B,goal)", "at(A,handle_right)"),
        ("Goto(B,handle_left)", "change:at(B,handle_left)", "at(A,handle_left)"),
        ("Goto(B,handle_left)", "change:at(B,handle_right)", "at(A,handle_left)"),
        ("Goto(B,handle_right)", "applicable", "at(A,handle_right)"),
        ("Goto(B,handle_right)", "applicable", "at(B,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(A,goal)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(A,handle_left)"),
        ("Goto(B,handle_right)", "change:at(B,goal)", "at(A,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "at(A,goal)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "at(A,handle_right)"),
        ("Goto(B,handle_right)", "change:at(B,handle_left)", "open(door)"),
        ("Goto(B,handle_right)", "change:at(B,handle_right)", "at(A,handle_right)"),
    ),
}

#: Where each injection differs from the true document: the paths its table row names.
PARTS: Dict[str, Tuple[Tuple[Any, ...], ...]] = {
    "J1": (("skill", "ClearJam", "observation_cases", "rattle"),),
    "J2": (("skill", "CooperateOpen", "outcome_cases"),),
    "W1": (("skill", "Inspect", "observation_cases", "indicator"),),
    "W2": (("skill", "CooperateOpen", "observation_cases", "status"),),
    "W3": (("skill", "Goto", "outcome_cases"),),
    "W4": (("skill", "Goto", "outcome_cases"),),
    "W5": (("skill", "Goto", "observation_cases", "status"),),
    "W6": (("skill", "Enter", "outcomes"),),
    "W7": (("skill", "Goto", "outcomes"),),
    "W8": (("problem", "hidden_prior"),),
    "W9": (("skill", "ClearJam", "outcome_cases"), ("domain", "parameters")),
    "P1": (("skill", "CooperateOpen", "preconditions"),),
    "P2": (("skill", "Goto", "negative_preconditions"),),
}
GATED = t10.GATED


def _locate(doc: Dict[str, Any], path: Tuple[Any, ...]) -> Tuple[Dict[str, Any], str]:
    """The container and key of a part path."""
    if path[0] == "skill":
        node: Dict[str, Any] = next(s for s in doc["domain"]["skills"] if s["name"] == path[1])
        rest = path[2:]
    else:
        node, rest = doc[path[0]], path[1:]
    for k in rest[:-1]:
        node = node[k]
    return node, rest[-1]


def blanked(doc: Dict[str, Any], paths: Tuple[Tuple[Any, ...], ...]) -> Dict[str, Any]:
    out = copy.deepcopy(doc)
    for path in paths:
        node, key = _locate(out, path)
        node[key] = "<blank>"
    return out


def committed_text() -> str:
    return h.INJECTIONS_FILE.read_text(encoding="utf-8")


def committed() -> Dict[str, Any]:
    return json.loads(committed_text())


# ── the injections ──────────────────────────────────────────────────────────────────────────
class TestInjections(unittest.TestCase):
    def test_the_table_of_decision_3(self):
        self.assertEqual([i.id for i in h.INJECTIONS],
                         ["J1", "J2"] + [f"W{k}" for k in range(1, 10)] + ["P1", "P2"])
        roles = {i.id: i.role for i in h.INJECTIONS}
        self.assertEqual({i for i, r in roles.items() if r == h.CANDIDATE},
                         {f"W{k}" for k in range(1, 8)})
        self.assertEqual({i for i, r in roles.items() if r == h.REPORTED_ONLY}, {"W8", "W9"})
        self.assertEqual({i.id for i in h.INJECTIONS if i.domain == s11.JAM}, {"J1", "J2"})

    def test_every_injection_is_valid(self):
        for i in h.INJECTIONS:
            with self.subTest(injection=i.id):
                record = h.static_record(i.id)
                self.assertEqual(record["valid"],
                                 {"problems": [], "accept_error": None, "valid": True})

    def test_the_interface_placeholders(self):
        for i in h.INJECTIONS:
            doc = h.injection_document(i.id)
            with self.subTest(injection=i.id):
                self.assertEqual(doc["domain"]["model_version"], PLACEHOLDER_VERSION)
                self.assertEqual(doc["domain"]["provenance"]["source"], "generated")

    def test_equal_to_the_true_document_outside_the_named_part(self):
        for i in h.INJECTIONS:
            doc, true = h.injection_document(i.id), h.true_document(i.domain)
            with self.subTest(injection=i.id):
                self.assertNotEqual(doc, true)
                self.assertEqual(blanked(doc, PARTS[i.id]), blanked(true, PARTS[i.id]))
                for path in PARTS[i.id]:
                    a, k = _locate(doc, path)
                    b, _ = _locate(true, path)
                    self.assertNotEqual(a[k], b[k], path)

    def test_what_each_removal_leaves(self):
        doc = h.injection_document
        rattle = h._skill(doc("J1"), "ClearJam")["observation_cases"]["rattle"]
        self.assertEqual([c["when"] for c in rattle], [[]])
        self.assertEqual([c["when"] for c in h._skill(doc("J2"), "CooperateOpen")
                          ["outcome_cases"]], [[]])
        self.assertEqual(h._skill(doc("W1"), "Inspect")["observation_cases"]["indicator"],
                         [{"when": [], "distribution": {"bernoulli": {
                             "p": {"parameter": "inspect_accuracy"},
                             "then": "shows_free", "else": "shows_jam"}}}])
        self.assertEqual(h._skill(doc("W2"), "CooperateOpen")["observation_cases"]["status"],
                         [{"when": [], "distribution": {"deterministic": "fail"}}])
        self.assertEqual(h._skill(doc("W5"), "Goto")["observation_cases"]["status"],
                         [{"when": [], "distribution": {"deterministic": "fail"}}])
        goto3 = h._skill(doc("W3"), "Goto")["outcome_cases"]
        self.assertEqual(len(goto3), 2)
        self.assertIn({"equals": ["agent", "B"]}, goto3[0]["when"])
        goto4 = h._skill(doc("W4"), "Goto")["outcome_cases"]
        self.assertEqual([len(c["when"]) for c in goto4], [3, 3, 0])
        self.assertEqual(h._skill(doc("W6"), "Enter")["outcomes"][0]["effects"],
                         [{"predicate": {"name": "at", "args": ["agent", "goal"]},
                           "positive": True}])
        self.assertEqual(len(h._skill(doc("W7"), "Goto")["outcomes"][0]["effects"]), 1)
        self.assertEqual(doc("W8")["problem"]["hidden_prior"], [])
        # W8 keeps jam_prior declared: the checker and the IR accept it unused.
        self.assertIn("jam_prior", [q["name"] for q in doc("W8")["domain"]["parameters"]])
        self.assertNotIn("shake_success", [q["name"] for q in doc("W9")["domain"]["parameters"]])
        self.assertEqual(len(h._skill(doc("W9"), "ClearJam")["outcome_cases"]), 2)
        self.assertEqual(h._skill(doc("P1"), "CooperateOpen")["preconditions"],
                         [{"name": "at", "args": ["agent", "handle_left"]}])
        self.assertEqual(h._skill(doc("P2"), "Goto")["negative_preconditions"], [])

    def test_the_exact_target_edges(self):
        self.assertEqual(sorted(EXPECTED_TARGETS), sorted(h.BY_ID))
        for i in h.INJECTIONS:
            with self.subTest(injection=i.id):
                self.assertEqual(sorted(h.target_edges(i.id)), list(EXPECTED_TARGETS[i.id]))
        self.assertEqual(EXPECTED_TARGETS["W8"], ())       # Amendment 1: no target edge

    def test_the_inverse_patch_gives_the_true_edges(self):
        for i in h.INJECTIONS:
            with self.subTest(injection=i.id):
                inverse = h.static_record(i.id)["inverse"]
                self.assertEqual(inverse["problems"], [])
                self.assertTrue(inverse["recovers"])
                ops = {op["op"] for op in h.inverse_patch(i.id)}
                self.assertLessEqual(ops, set(rp.OPERATIONS))
        self.assertEqual([op["op"] for op in h.inverse_patch("W9")],
                         ["add_parameter", "replace_skill"])
        self.assertEqual([op["op"] for op in h.inverse_patch("W8")], ["set_hidden_prior"])

    def test_the_precondition_examples_have_applicability_targets(self):
        """P1 and P2 lack true applicability edges (and also `change:` edges of the same
        groundings); no other injection lacks an applicability edge."""
        for i in h.INJECTIONS:
            target = sorted(h.target_edges(i.id))
            with self.subTest(injection=i.id):
                if i.role == h.PRECONDITION:
                    self.assertTrue(st.applicability_edges(target))
                else:
                    self.assertEqual(st.applicability_edges(target), [])
        self.assertEqual(st.applicability_edges(h.target_edges("P1")),
                         [("CooperateOpen(A,door,B)", "applicable", "at(B,handle_right)")])
        self.assertEqual(len(st.applicability_edges(h.target_edges("P2"))), 8)

    def test_names_target_matches_skill_and_literal(self):
        pair = rp.SplitPair("p", (Site(OUTCOME_SITE, "CooperateOpen", "", 1),),
                            "jammed(door)", 1, 10, 9, 10, 5.0)
        evidence = rp.Evidence(rp.SPLIT, (), (pair,), ())
        edge = ("CooperateOpen(A,door,B)", "change:open(door)", "jammed(door)")
        other = ("Goto(A,goal)", "change:open(door)", "jammed(door)")
        got = h.names_target(evidence, [edge, other])
        self.assertTrue(got["names_target"])
        self.assertEqual(got["matches"][0]["edges"], [list(edge)])
        self.assertFalse(h.names_target(evidence, [other])["names_target"])
        kind1 = rp.Evidence(rp.IMPOSSIBLE_STEPS, (), (), ())
        self.assertIsNone(h.names_target(kind1, [edge])["names_target"])
        self.assertIsNone(h.names_target(None, [edge])["names_target"])


# ── the rule (decision 3) on a record ───────────────────────────────────────────────────────
def _record(role: str, *, targets: int = 1, evidence: bool = True, pool: bool = False,
            committed_: bool = True, new: bool = True) -> Dict[str, Any]:
    return {"role": role, "valid": {"valid": True}, "targets": {"count": targets},
            "visible": {"evidence": {"kind": "split"} if evidence else None,
                        "pool": {"repaired": pool}, "inverse": {"committed": committed_},
                        "visible": evidence and not pool and committed_},
            "new": {"new": new}}


class TestTheRule(unittest.TestCase):
    def test_each_outcome(self):
        self.assertEqual(h.outcome(_record(h.CANDIDATE)), (h.GATED, None))
        self.assertEqual(h.outcome(_record(h.CANDIDATE, new=False))[0], h.REPORTED)
        self.assertEqual(h.outcome(_record(h.REPORTED_ONLY))[0], h.REPORTED)
        self.assertEqual(h.outcome(_record(h.DEVELOPMENT_ROLE, new=False)),
                         (h.DEVELOPMENT, None))
        self.assertEqual(h.outcome(_record(h.CANDIDATE, targets=0)),
                         (h.LISTED, "rule 2: no target edge"))
        self.assertEqual(h.outcome(_record(h.REPORTED_ONLY, targets=0))[0], h.LISTED)
        self.assertEqual(h.outcome(_record(h.PRECONDITION))[0], h.LISTED)
        for kwargs in ({"evidence": False}, {"pool": True}, {"committed_": False}):
            with self.subTest(**kwargs):
                got = h.outcome(_record(h.CANDIDATE, **kwargs))
                self.assertEqual(got[0], h.LISTED)
                self.assertTrue(got[1].startswith("rule 3"))
        invalid = dict(_record(h.CANDIDATE), valid={"valid": False})
        self.assertEqual(h.outcome(invalid), (h.LISTED, "rule 1: not a valid document"))


# ── rule 4's reader on known inputs (expected values are the literals above) ────────────────
#: Every injection with an inverse patch and a target edge that is not a precondition example.
READ_ROWS = ("J1", "J2", "W1", "W2", "W3", "W4", "W5", "W6", "W7", "W9")
W1_EDGE = ("Inspect(A,door)", "obs:indicator", "jammed(door)")
OTHER_EDGE = ("Inspect(A,door)", "obs:status", "at(A,goal)")


def _round(run: str, verdict: str, *added: Tuple[str, str, str], row: str = "R/typed",
           sample: int = 3, rnd: int = 2) -> Any:
    return h.RoundRead(run, row, sample, rnd, verdict, h.READ, frozenset(added))


class TestTheRule4Reader(unittest.TestCase):
    def test_the_inverse_patch_reads_as_the_target_edges(self):
        self.assertEqual(sorted(READ_ROWS),
                         sorted(i for i, t in EXPECTED_TARGETS.items()
                                if t and h.injection(i).role != h.PRECONDITION))
        for ident in READ_ROWS:
            with self.subTest(injection=ident):
                status, added, patched = h.read_patch(h.injection_document(ident),
                                                      h.inverse_patch(ident),
                                                      h.injection(ident).domain)
                self.assertEqual(status, h.READ)
                self.assertEqual(added, frozenset(EXPECTED_TARGETS[ident]))
                self.assertEqual(added, h.target_edges(ident))
                self.assertIsNotNone(patched)

    def test_a_patch_that_changes_nothing_reads_no_edge(self):
        doc = h.injection_document("W1")
        body = {k: copy.deepcopy(v) for k, v in h._skill(doc, "Inspect").items()
                if k in rp.WRITTEN_FIELDS}
        status, added, patched = h.read_patch(
            doc, [{"op": "replace_skill", "skill": "Inspect", "body": body}], s11.WEDGE)
        self.assertEqual((status, added), (h.READ, frozenset()))
        self.assertIsNotNone(patched)

    def test_a_patch_that_does_not_apply_and_no_patch(self):
        doc = h.true_document(s11.WEDGE)
        bad = [{"op": "replace_skill", "skill": "NoSuchSkill",
                "body": h.true_body(s11.WEDGE, "Inspect")}]
        self.assertEqual(h.read_patch(doc, bad, s11.WEDGE), (h.NOT_APPLIED, frozenset(), None))
        self.assertEqual(h.read_patch(doc, [], s11.WEDGE), (h.NO_PATCH, frozenset(), None))

    def test_hits_on_known_rounds(self):
        self.assertIn(W1_EDGE, EXPECTED_TARGETS["W1"])
        self.assertNotIn(OTHER_EDGE, EXPECTED_TARGETS["W1"])
        one = _round("t10test1", rp.COMMITTED, W1_EDGE, OTHER_EDGE)
        self.assertEqual(h.hits("W1", [one]),
                         [{"run": "t10test1", "row": "R/typed", "sample": 3, "round": 2,
                           "verdict": rp.COMMITTED, "edges": [list(W1_EDGE)]}])
        rolled = _round("t10test2", rp.ROLLED_BACK, W1_EDGE, row="S/typed", sample=4, rnd=1)
        self.assertEqual(h.hits("W1", [rolled]),
                         [{"run": "t10test2", "row": "S/typed", "sample": 4, "round": 1,
                           "verdict": rp.ROLLED_BACK, "edges": [list(W1_EDGE)]}])
        self.assertEqual(h.hits("W1", [_round("t10test1", rp.COMMITTED, OTHER_EDGE),
                                       _round("t10test1", rp.COMMITTED)]), [])
        # A round of a jam run whose edge has the same three names counts (matched by name).
        self.assertEqual(s11.domain_key("t10dev1"), s11.JAM)
        jam = _round("t10dev1", rp.INVALID, W1_EDGE)
        self.assertEqual([x["run"] for x in h.hits("W1", [one, jam, rolled])],
                         ["t10test1", "t10dev1", "t10test2"])

    def test_new_record(self):
        hit = _round("t10test1", rp.COMMITTED, W1_EDGE)
        miss = _round("t10test1", rp.COMMITTED, OTHER_EDGE)
        got = h.new_record("W1", [miss, hit], [])
        self.assertFalse(got["new"])
        self.assertEqual(len(got["hits"]), 1)
        got = h.new_record("W1", [miss], [hit])
        self.assertTrue(got["new"])
        self.assertEqual(got["hits"], [])
        self.assertEqual([x["edges"] for x in got["first_answer_hits"]], [[list(W1_EDGE)]])


# ── the committed injections.json ───────────────────────────────────────────────────────────
STATIC_KEYS = ("id", "domain", "skill", "removed", "role", "document_sha256", "valid",
               "targets", "inverse")


class TestTheCommittedInjections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.static = json.loads(h.dumps(h.static_part()))

    def test_the_file_is_the_state(self):
        self.assertEqual(hashlib.sha256(committed_text().encode("utf-8")).hexdigest(),
                         EXPECTED_SHA256)

    def test_the_format_and_the_candidates(self):
        c = committed()
        self.assertEqual(c["format"], h.FORMAT)
        self.assertEqual(list(c["candidates"]), sorted(i.id for i in h.INJECTIONS))

    def test_the_static_parts_recomputed(self):
        for ident, record in committed()["candidates"].items():
            mine = self.static["candidates"][ident]
            with self.subTest(injection=ident):
                self.assertEqual({k: record.get(k) for k in STATIC_KEYS},
                                 {k: mine.get(k) for k in STATIC_KEYS})

    def test_the_hits_of_rule_4_from_the_stored_summaries(self):
        for ident, record in committed()["candidates"].items():
            with self.subTest(injection=ident):
                self.assertEqual(record["new"]["hits"], self.static["candidates"][ident]["hits"])
                self.assertEqual(record["new"]["new"], not record["new"]["hits"])
        for run, counts in committed()["t10_rounds"].items():
            with self.subTest(run=run):
                mine = self.static["t10_rounds"][run]
                self.assertEqual({k: v for k, v in counts.items()
                                  if k != "revised_rounds_first_answers"}, mine)

    def test_the_outcomes_follow_from_the_records(self):
        c = committed()
        for ident, record in c["candidates"].items():
            with self.subTest(injection=ident):
                self.assertEqual(h.outcome(record), (record["outcome"], record["reason"]))
        order = [i.id for i in h.INJECTIONS]
        for o in (h.GATED, h.REPORTED, h.DEVELOPMENT):
            self.assertEqual(c[o], [i for i in order if c["candidates"][i]["outcome"] == o])
        self.assertEqual([x["id"] for x in c["listed"]],
                         [i for i in order if c["candidates"][i]["outcome"] == h.LISTED])

    def test_the_first_answers_do_not_change_an_outcome(self):
        for ident, record in committed()["candidates"].items():
            with self.subTest(injection=ident):
                self.assertEqual(record["outcome_with_first_answers"], record["outcome"])

    def test_the_universe(self):
        u = committed()["universe"]
        for key in (s11.JAM, s11.WEDGE):
            states, actions = s11.universe(key)
            self.assertEqual(u[key], {"states": len(states), "actions": len(actions),
                                      "true_edges": len(s11.true_edges(key))})

    def test_no_path_or_host_name(self):
        text = committed_text()
        self.assertNotIn(str(h.REPO), text)
        for marker in ("/home/", "/tmp/", "\\Users", "/Users/"):
            self.assertNotIn(marker, text)
        host = os.uname().nodename
        if len(host) >= 8:
            self.assertNotIn(host, text)


@unittest.skipUnless(FULL, "MAAOS_T11_FULL=1: regenerates injections.json (about 8 minutes)")
class TestTheFullRegeneration(unittest.TestCase):
    def test_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "injections.json"
            with mock.patch("builtins.print", lambda *a, **k: None):
                h.main(["--injections", "--out", str(out)])
            self.assertEqual(out.read_text(encoding="utf-8"), committed_text())


# ── the plans ───────────────────────────────────────────────────────────────────────────────
class TestPlans(unittest.TestCase):
    def test_the_development_run(self):
        plan = h.plan_of("t11dev1")
        self.assertEqual((plan.setup, plan.prompt, plan.max_calls), ("jam_incomplete", "v3", 60))
        self.assertEqual([r.name for r in plan.rows], ["J1/typed", "J2/typed"])
        for r in plan.rows:
            assert isinstance(r, t10.RepairRow)
            self.assertEqual((r.model, r.arm, r.samples, r.temperature),
                             (GATED, rp.TYPED, (1, 2, 3, 4, 5), 0.7))

    def test_the_test_run(self):
        plan = h.plan_of("t11test1")
        self.assertEqual((plan.setup, plan.prompt, plan.max_calls),
                         ("wedge_incomplete", "v3", 300))
        self.assertEqual([r.name for r in plan.rows],
                         [f"{i}/typed" for i in h.GATED_ROWS + h.REPORTED_ROWS])
        self.assertEqual(list(h.GATED_ROWS), sorted(h.GATED_ROWS))
        for r in plan.rows:
            assert isinstance(r, t10.RepairRow)
            self.assertEqual((r.model, r.arm, r.samples, r.temperature),
                             (GATED, rp.TYPED, tuple(range(1, 11)), 0.7))
            self.assertEqual(r.role, "gated" if r.start in h.GATED_ROWS else "reported")

    def test_the_order_and_budget_of_the_test_run(self):
        # ADR T11, Amendment 4: ten samples per row, the cap of 300, the cap cuts the last rows.
        plan = h.plan_of("t11test1")
        self.assertEqual([r.name for r in plan.rows],
                         ["W1/typed", "W2/typed", "W5/typed", "W3/typed", "W4/typed",
                          "W6/typed", "W7/typed", "W9/typed"])
        self.assertEqual({r.samples for r in plan.rows if isinstance(r, t10.RepairRow)},
                         {(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)})
        self.assertEqual(plan.max_calls, 300)

    def test_the_rows_are_the_committed_outcome(self):
        c = committed()
        self.assertEqual(list(h.GATED_ROWS), c["gated"])
        self.assertEqual(list(h.REPORTED_ROWS), c["reported"])
        self.assertEqual(list(h.DEV_ROWS), c["development"])

    def test_the_setups_are_t10s_with_the_starts(self):
        for name, setup in h.SETUPS.items():
            with self.subTest(setup=name):
                self.assertEqual(dataclasses.replace(setup, starts=None), t10.SETUPS[name])
                self.assertIsNone(t10.SETUPS[name].starts)
                assert setup.starts is not None
                self.assertNotIn("P1", setup.starts())
        assert h.SETUPS["jam_incomplete"].starts is not None
        self.assertEqual(sorted(h.SETUPS["jam_incomplete"].starts()), ["J1", "J2"])

    def test_a_fixed_start_is_repaired_under_its_own_label(self):
        setup = h.SETUPS["jam_incomplete"]
        row = t10.RepairRow("J2", GATED, rp.TYPED, (1, 2), "development")
        plan = t10.RunPlan("jam_incomplete", (row,), prompt="v3")
        starts = t10.start_models("x", plan, setup, "J2")
        self.assertEqual(sorted(starts), [1, 2])
        model = starts[1]
        assert model is not None
        self.assertEqual(model.document, h.injection_document("J2"))
        self.assertEqual(model.version, "coopgrid-jam-po-inc-J2.r0")
        self.assertEqual(t10.repair_label(setup, row), "coopgrid-jam-po-inc-J2")
        # A T10 setup has no fixed start: its labels are unchanged.
        self.assertEqual(t10.repair_label(t10.SETUPS["jam_incomplete"], row),
                         "coopgrid-jam-po-inc")


# ── the request text ────────────────────────────────────────────────────────────────────────
class TestTheRequestText(unittest.TestCase):
    """Round 1's request of every row of both plans shows nothing about the injection beyond
    the model: no injection id, no fixed-start label, not the word "inject"; its CURRENT MODEL
    is the injection with the interface's placeholders."""

    def check_rows(self, run: str, evidence: Any) -> None:
        plan = h.plan_of(run)
        setup = h.setup_for(plan)
        for row in plan.rows:
            assert isinstance(row, t10.RepairRow)
            document = h.injection_document(row.start)
            request = t10.first_request(setup, document, row.arm, plan.prompt, evidence)
            messages = rp.repair_messages_of(request)
            with self.subTest(run=run, row=row.name):
                self.assertEqual(h.leaks(messages, setup), [])
                self.assertEqual(request.model, render(document))
                self.assertIn(rp.MODEL_HEADING + "\n" + render(document),
                              messages[0]["content"])
                true = t9.written(*s11.true_model(h.injection(row.start).domain))["domain"]
                self.assertNotIn(true["model_version"], messages[0]["content"])
                self.assertNotIn(true["provenance"]["source"], messages[0]["content"])

    def test_the_development_rows(self):
        self.check_rows("t11dev1", None)

    def test_the_test_rows(self):
        # T10's evidence episodes of the test domain: stream 0, episodes 0-99.
        self.check_rows("t11test1", t8_data.stream(0, 100))

    def test_the_leak_check_can_fail(self):
        setup = h.SETUPS["jam_incomplete"]
        for text, found in (("model J1", ["J1"]), ("an Injected fault", ["inject"]),
                            ("coopgrid-jam-po-inc-W3", ["W3", "coopgrid-jam-po-inc-W3"])):
            self.assertEqual(h.leaks([{"role": "user", "content": text}], setup), found)

    def test_the_first_request_is_the_loops(self):
        setup = h.SETUPS["jam_incomplete"]
        plan = h.plan_of("t11dev1")
        row = plan.rows[0]
        assert isinstance(row, t10.RepairRow)
        start = t10.start_models("t11dev1", plan, setup, row.start)[1]
        assert start is not None
        sent: List[Any] = []

        class Once:
            def complete(self, request: Any, sample: int, /) -> str:
                sent.append(request)
                return '{"diagnosis": [], "patch": []}'
        data = setup.data()
        rp.repair(Once(), start.domain, start.problem, start.document, arm=row.arm, sample=1,
                  model=row.model, domain_label=t10.repair_label(setup, row),
                  interface=setup.interface(), evidence_episodes=data.evidence,
                  held_out_episodes=data.held_out, prompt=plan.prompt, rounds=1)
        self.assertEqual(sent[0], t10.first_request(setup, start.document, row.arm, plan.prompt))


# ── the prepared development run ────────────────────────────────────────────────────────────
class TestThePreparedRun(unittest.TestCase):
    def test_t11dev1_is_what_prepare_writes_now(self):
        plan = h.plan_of("t11dev1")
        self.assertEqual(t10.check_prepared("t11dev1", plan, h.setup_for(plan),
                                            root=h.REPLIES), [])

    def test_the_pins(self):
        manifest = json.loads((h.REPLIES / "t11dev1" / "manifest.json").read_text(
            encoding="utf-8"))
        self.assertEqual(manifest["prompt"], "v3")
        self.assertEqual(manifest["hashes"]["starts"],
                         {i: h.sha(h.injection_document(i)) for i in ("J1", "J2")})
        self.assertEqual(sorted(manifest["hashes"]["first_requests"]), ["J1/typed", "J2/typed"])
        self.assertEqual(manifest["hashes"]["sources"], t10.source_hashes())
        self.assertEqual(manifest["options"]["J1/typed"],
                         t10.row_options(t10.RepairRow("x", GATED, rp.TYPED, (1,), "x")))
        self.assertEqual(manifest["guard"]["version"], "v3")
        # The two prepared files exist (before and after a live run, which adds its own).
        names = {p.name for p in (h.REPLIES / "t11dev1").iterdir()}
        self.assertLessEqual({"manifest.json", "request.json"}, names)

    def test_a_t10_manifest_has_no_start_pins(self):
        plan = t10.plan_of("t10dev2")
        manifest = t10.manifest_of("t10dev2", plan, t10.SETUPS[plan.setup])
        self.assertNotIn("starts", manifest["hashes"])
        self.assertNotIn("first_requests", manifest["hashes"])


# ── a scripted trajectory through the real run loop ─────────────────────────────────────────
def _record_call(request: Any, sample: int, model: str, answer: str) -> CallRecord:
    kind = "repair_revise" if isinstance(request, rp.RepairReviseRequest) else "repair"
    return CallRecord(hashlib.sha256(request.key().encode("utf-8")).hexdigest(), kind, sample,
                      model, {}, problems=getattr(request, "problems", None),
                      attempts=[{"attempt": 0, "seconds": 1.0, "error": None}],
                      messages=rp.repair_messages_of(request), raw_completion=answer,
                      answer=answer, thinking_chars=0, seconds=1.0, prompt_tokens=10,
                      completion_tokens=5, cut=False)


def removal_answer() -> str:
    """A patch that removes CooperateOpen's true precondition at(partner, handle_right)."""
    body = h.true_body(s11.JAM, "CooperateOpen")
    body["preconditions"] = [p for p in body["preconditions"]
                             if p != {"name": "at", "args": ["partner", "handle_right"]}]
    return json.dumps({"diagnosis": ["The partner need not be at the right handle."],
                       "patch": [{"op": "replace_skill", "skill": "CooperateOpen",
                                  "body": body}]})


class Scripted:
    """J2 answers its inverse patch; J1 answers the precondition removal every time. Every
    request key it is asked is kept, across invocations."""

    def __init__(self, row: Any, asked: List[Tuple[str, int, str]]) -> None:
        self.row = row
        self.asked = asked
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        self.asked.append((self.row.name, sample, request.key()))
        answer = (json.dumps(h.inverse_answer("J2")) if self.row.start == "J2"
                  else removal_answer())
        self.records.append(_record_call(request, sample, self.row.model, answer))
        return answer


class Refusing:
    def __init__(self, *_: Any) -> None:
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        raise AssertionError(f"asked again: sample {sample}")


RUN = "t11script"
SETUP = h.SETUPS["jam_incomplete"]
PLAN = t10.RunPlan("jam_incomplete", (
    t10.RepairRow("J2", GATED, rp.TYPED, (1,), "development"),
    t10.RepairRow("J1", GATED, rp.TYPED, (1, 2), "development"),
), prompt="v3")


def run_script(root: pathlib.Path, asked: List[Tuple[str, int, str]],
               max_calls: Optional[int] = None) -> t10.RunCounts:
    return t10.run_plan(RUN, PLAN, SETUP, repair_writer=lambda row: Scripted(row, asked),
                        root=root, max_calls=max_calls, log=lambda s: None)


class TestScriptedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        cls.asked: List[Tuple[str, int, str]] = []
        t10.prepare(RUN, PLAN, SETUP, root=cls.root)
        cls.counts = run_script(cls.root, cls.asked)
        cls.summary = t10.summary(RUN, PLAN, SETUP, root=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_inverse_patch_is_committed_and_recovers(self):
        s = self.summary["rows"]["J2/typed"]["samples"][0]
        self.assertEqual([r["verdict"] for r in s["rounds"]], [rp.COMMITTED])
        self.assertEqual(s["stop"], rp.NO_EVIDENCE)
        self.assertEqual(s["rounds"][0]["patch"], h.inverse_patch("J2"))
        self.assertTrue(s["repaired"])
        self.assertEqual(h.document_edges(s["document"], s11.JAM), s11.true_edges(s11.JAM))
        self.assertEqual(s["version"],
                         "coopgrid-jam-po-inc-J2-rep-gemma4-31b-cloud-s01-typed-r1.r0")
        self.assertEqual(s["start"], "coopgrid-jam-po-inc-J2.r0")

    def test_the_guard_refuses_the_precondition_removal(self):
        s = self.summary["rows"]["J1/typed"]["samples"][0]
        rounds = s["rounds"]
        self.assertEqual([r["verdict"] for r in rounds], [rp.INVALID] * rp.ROUNDS_V2)
        line = rp.GUARD_POSITIVE.format(S="CooperateOpen", L="at(partner, handle_right)")
        self.assertEqual(rounds[0]["problems"], [[line], [line]])
        self.assertEqual(s["document"], h.injection_document("J1"))
        self.assertFalse(s["repaired"])
        self.assertEqual(self.counts, t10.RunCounts(1 + 2 * 2 * rp.ROUNDS_V2,
                                                    1 + 2 * 2 * rp.ROUNDS_V2, 0))

    def test_resume_asks_nothing(self):
        self.assertEqual(t10.run_plan(RUN, PLAN, SETUP, repair_writer=Refusing, root=self.root,
                                      log=lambda s: None), t10.RunCounts(0, 0, 0))

    def test_the_replay_command(self):
        out: List[str] = []
        with mock.patch.object(h, "REPLIES", self.root), \
                mock.patch.dict(h.PLANS, {RUN: PLAN}), \
                mock.patch.object(h, "REPO", self.root.parent), \
                mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            self.assertEqual(h.main(["--replay", RUN]), 0)
            path = t10.summary_path(RUN, self.root)
            self.assertEqual(path.read_text(encoding="utf-8"), t10.dumps(self.summary))
            self.assertEqual(h.main(["--replay", RUN]), 0)          # equal: kept
            path.write_text(path.read_text(encoding="utf-8").replace('"stop"', '"stop" '),
                            encoding="utf-8")
            changed = path.read_text(encoding="utf-8")
            with self.assertRaises(SystemExit):
                h.main(["--replay", RUN])
            self.assertEqual(path.read_text(encoding="utf-8"), changed)
            path.unlink()

    def test_live_refuses_without_the_opt_in(self):
        # With the stop rule lifted, the opt-in check is what refuses.
        out: List[str] = []
        with mock.patch.dict(os.environ, {"MAAOS_LIVE_LM": "0"}), \
                mock.patch.object(h, "OWNER_DECISION", "a test decision"), \
                mock.patch.object(t10, "check_prepared", _never), \
                mock.patch.object(t10, "run_plan", _never), \
                mock.patch.object(t10, "write_atomic", _never), \
                mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            self.assertEqual(h.main(["--live", "t11dev1"]), 2)
        self.assertEqual(len(out), 1)
        self.assertIn("MAAOS_LIVE_LM=1", out[0])


def _never(*_: Any, **__: Any) -> Any:
    raise AssertionError("the refused command went on")


def replies_state() -> Tuple[List[str], Dict[str, bytes]]:
    files = sorted(str(p.relative_to(h.REPLIES)) for p in h.REPLIES.rglob("*"))
    prepared = {n: (h.REPLIES / "t11dev1" / n).read_bytes()
                for n in ("manifest.json", "request.json")}
    return files, prepared


class TestTheStopRule(unittest.TestCase):
    """ADR T11 decision 7, first stop rule, and Amendment 2: fewer than four gated rows and no
    owner decision: no call. The decision is recorded (Amendment 4); the stop is tested with
    `OWNER_DECISION` patched back to None."""

    def test_the_reason_without_the_decision(self):
        self.assertEqual(h.MIN_GATED, 4)
        with mock.patch.object(h, "OWNER_DECISION", None):
            reason = h.stop_reason()
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("Amendment 2", reason)

    def test_without_the_decision_live_and_the_test_run_are_refused(self):
        before = replies_state()
        for env in ({"MAAOS_LIVE_LM": "1"}, {}):
            for argv in (["--live", "t11dev1"], ["--live", "t11test1"],
                         ["--prepare", "t11test1"]):
                out: List[str] = []
                with self.subTest(env=env, argv=argv), \
                        mock.patch.object(h, "OWNER_DECISION", None), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.object(t10, "prepare", _never), \
                        mock.patch.object(t10, "check_prepared", _never), \
                        mock.patch.object(t10, "run_plan", _never), \
                        mock.patch.object(t10, "write_atomic", _never), \
                        mock.patch("builtins.print",
                                   lambda *a, **k: out.append(" ".join(map(str, a)))):
                    if not env:
                        os.environ.pop("MAAOS_LIVE_LM", None)
                    self.assertEqual(h.main(argv), 2)
                    self.assertEqual(out, [f"refused: {h.stop_reason()}"])
                    self.assertIn("Amendment 2", out[0])
        self.assertEqual(replies_state(), before)

    def test_the_decision_today(self):
        # ADR T11, Amendment 4: the stop is lifted, so --live goes on to the opt-in check, which
        # refuses without MAAOS_LIVE_LM=1 and writes nothing.
        self.assertEqual(h.OWNER_DECISION, "ADR T11, Amendment 4")
        self.assertIsNone(h.stop_reason())
        before = replies_state()
        out: List[str] = []
        with mock.patch.dict(os.environ, {}), \
                mock.patch.object(t10, "prepare", _never), \
                mock.patch.object(t10, "check_prepared", _never), \
                mock.patch.object(t10, "run_plan", _never), \
                mock.patch.object(t10, "write_atomic", _never), \
                mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            os.environ.pop("MAAOS_LIVE_LM", None)
            self.assertEqual(h.main(["--live", "t11dev1"]), 2)
        self.assertEqual(len(out), 1)
        self.assertIn("MAAOS_LIVE_LM=1", out[0])
        self.assertEqual(replies_state(), before)

    def test_the_development_prepare_is_not_stopped(self):
        called: List[str] = []

        def prepare(run: str, *_: Any, **__: Any) -> pathlib.Path:
            called.append(run)
            return h.REPLIES / run
        with mock.patch.object(h, "OWNER_DECISION", None), \
                mock.patch.object(t10, "prepare", prepare), \
                mock.patch("builtins.print", lambda *a, **k: None):
            self.assertEqual(h.main(["--prepare", "t11dev1"]), 0)
        self.assertEqual(called, ["t11dev1"])

    def test_an_owner_decision_lifts_the_stop(self):
        with mock.patch.object(h, "OWNER_DECISION", "ADR T11, Amendment N"):
            self.assertIsNone(h.stop_reason())
        with mock.patch.object(h, "OWNER_DECISION", None):
            with mock.patch.object(h, "GATED_ROWS", ("W1", "W2", "W5", "W9")):
                self.assertIsNone(h.stop_reason())
            self.assertIsNotNone(h.stop_reason())
        self.assertIsNone(h.stop_reason())


class TestBudget(unittest.TestCase):
    def test_the_budget_stops_and_a_resume_asks_nothing_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            t10.prepare(RUN, PLAN, SETUP, root=root)
            asked: List[Tuple[str, int, str]] = []
            # A call starts only with 3 requests left: J2 1 (5 left); J1 s01 round 1 and its
            # revise (3 left), round 2 (2 left), then its revise cannot start.
            counts = run_script(root, asked, max_calls=6)
            self.assertEqual(counts, t10.RunCounts(4, 4, 0))
            j1 = json.loads(t10.repair_path(RUN, PLAN.rows[1], 1, root).read_text(
                encoding="utf-8"))
            self.assertEqual((len(j1["calls"]), j1["complete"]), (3, False))
            counts = run_script(root, asked)
            self.assertEqual(counts.requests, 1 + 2 * 2 * rp.ROUNDS_V2 - 4)
            self.assertEqual(len(asked), len(set(asked)))
            self.assertEqual(len(asked), 1 + 2 * 2 * rp.ROUNDS_V2)
            summary = t10.summary(RUN, PLAN, SETUP, root=root)
            self.assertTrue(summary["complete"])


# ── the T10 harness change ──────────────────────────────────────────────────────────────────
class TestTheT10Seam(unittest.TestCase):
    def test_t10_setups_and_plans_take_no_fixed_start(self):
        for name, setup in t10.SETUPS.items():
            self.assertIsNone(setup.starts, name)
            self.assertIsNone(t10.fixed_start(setup, "J1"))
        self.assertIsNone(t10.fixed_start(h.SETUPS["wedge_incomplete"], t10.CONTROL))


# ── imports ─────────────────────────────────────────────────────────────────────────────────
class TestImports(unittest.TestCase):
    def test_the_harness_imports_only_stdlib_pomdp_shared_and_tests(self):
        tree = ast.parse((h.REPO / "tests" / "t11_runs.py").read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                assert node.module is not None and node.level == 0
                roots.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__", "pomdp", "shared", "tests"}
        self.assertLessEqual(roots, allowed, roots - allowed)
        self.assertNotIn("dspy", roots)

    def test_importing_the_harness_loads_no_dspy(self):
        code = "import sys, tests.t11_runs; print('dspy' in sys.modules)"
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=h.REPO,
                             capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
