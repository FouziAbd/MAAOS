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

Subtask S2b, the result of a run (`--structure`, ADR T11 decisions 2, 5, 6, Amendments 1, 3,
4): the pure readings (row summary, selection, pooled numbers, stop rule, gate block, W3's own
edge, the written target recall, the proposals without the commit rule) on hand-made records
and on a scripted trajectory through the real loop; the committed
`docs/thesis/results/t11/structure_t11dev1.json` pinned by sha256 with the development numbers as
literals, recomputed byte for byte by default (about 3 s), and the run's `repair.json` pinned
and replayed in memory (about 5 s).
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
from fractions import Fraction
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
#: sha256 of docs/thesis/results/t11/structure_t11dev1.json (`--structure t11dev1`)
STRUCTURE_T11DEV1_SHA256 = "13aa5bc57b7acc2f59499c11520080bbad3ab3ac432c5445808dedb6e082a067"
#: sha256 of docs/thesis/results/t11/replies/t11dev1/repair.json (`--replay t11dev1`)
REPAIR_T11DEV1_SHA256 = "8f0f3440bd6a055957c769af22961d841ae299aa577eb71f272296a78ceb59b6"
#: sha256 of docs/thesis/results/t11/structure_t11test1.json (`--structure t11test1`, 2efffcf)
STRUCTURE_T11TEST1_SHA256 = "a38b07cbd2ca2f01c44e8ade441ede5c5cc8284ccba7717a40437769bc310213"
#: sha256 of docs/thesis/results/t11/replies/t11test1/repair.json (`--replay t11test1`)
REPAIR_T11TEST1_SHA256 = "bb48ea359ce2c7619e40aef6ab98e8de5dae655e2e391e6edad81ae88dd04e91"
#: sha256 of docs/thesis/results/t11/replies/t11test1/manifest.json (prepared at 6ee62b7)
MANIFEST_T11TEST1_SHA256 = "1c5efaae0cf3a720cabe69c41a7f8adac68771053a521a562f412f8159a021b3"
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


# ── the result of a run (subtask S2b): the pure readings on hand-made records ────────────────
def _traj(sample: int, *, recovered: bool = True, written: bool = True,
          true_structure: bool = False, params_equal: bool = False, pre_equal: bool = True,
          lacking: int = 0, added: Tuple[int, int] = (1, 1), target: Tuple[int, int] = (1, 1),
          score: str = "-1.000000", changed: int = 1, state: str = t10.DONE,
          requests: int = 1) -> Dict[str, Any]:
    """A trajectory record with only the fields the pure readings read."""
    if state != t10.DONE:
        return {"sample": sample, "state": state, "requests": requests}
    return {"sample": sample, "state": state, "requests": requests,
            "edge": {"recovered": recovered, "missing_applicability": lacking,
                     "added_true": added[0], "added": added[1], "target_added": target[0],
                     "targets": target[1]},
            "written": {"recovered": written},
            "companion": {"true_structure": true_structure,
                          "parameters_equal_true": params_equal,
                          "preconditions_equal_true": pre_equal},
            "likelihood": {"score": score, "log_likelihood": score},
            "changed_edges": changed}


def _row(ident: str, role: str, trajectories: List[Dict[str, Any]], *, planned: int = 0,
         measured: bool = True) -> Dict[str, Any]:
    planned = planned or len(trajectories)
    complete = sum(x["state"] == t10.DONE for x in trajectories)
    return {"injection": ident, "role": role, "planned": planned,
            "incomplete": complete < planned, "trajectories": trajectories,
            "targets": {"written_measured": measured},
            "selection": h.row_selection(trajectories, "-0.500000", measured)}


def _gated_rows(ids: Tuple[str, ...]) -> List[Dict[str, Any]]:
    """Every gated row: two trajectories, the first recovered and on top."""
    return [_row(i, "gated", [_traj(1, score="-1.000000"),
                              _traj(2, recovered=False, score="-2.000000")]) for i in ids]


class TestTheResultArithmetic(unittest.TestCase):
    def test_ratios_are_written_as_counted(self):
        self.assertEqual(h.ratio(137, 137), "137/137")
        self.assertEqual(h.ratio(2, 4), "2/4")
        self.assertIsNone(h.ratio(0, 0))

    def test_quorum_and_pooled_share(self):
        self.assertEqual([st.quorum(n, Fraction(3, 4)) for n in (0, 1, 2, 3, 4, 5, 7)],
                         [0, 1, 2, 3, 3, 4, 6])
        self.assertEqual(st.pooled_share([(1, 2), (3, 4)]), Fraction(4, 6))
        self.assertIsNone(st.pooled_share([(0, 0)]))
        self.assertIsNone(st.pooled_share([]))

    def test_the_row_summary(self):
        rows = [_traj(1, added=(1, 2), target=(1, 1)),
                _traj(2, recovered=False, written=False, lacking=2, pre_equal=False,
                      added=(0, 0), target=(0, 1)),
                _traj(3, state="incomplete", requests=4)]
        s = h.row_summary(rows, True)
        self.assertEqual((s["complete"], s["recovered"], s["written_recovered"],
                          s["lacking_applicability"], s["preconditions_differ"], s["requests"]),
                         (2, 1, 1, 1, 1, 6))
        self.assertEqual((s["added_precision"], s["added_recall"]), ("1/2", "1/2"))
        self.assertIsNone(h.row_summary(rows, False)["written_recovered"])
        nothing = h.row_summary([_traj(1, added=(0, 0), target=(0, 0))], True)
        self.assertEqual((nothing["added_precision"], nothing["added_recall"]),
                         ("no change", None))

    def test_pooled_leaves_out_an_incomplete_row(self):
        rows = [_row("W1", "gated", [_traj(1, added=(1, 1), target=(1, 2)),
                                     _traj(2, recovered=False, added=(0, 2), target=(0, 2))]),
                _row("W2", "gated", [_traj(1, added=(5, 5), target=(5, 5))], planned=2),
                _row("W6", "reported", [_traj(1, added=(1, 1), target=(1, 1))],
                     measured=False)]
        p = h.pooled(rows)
        self.assertEqual(p["gated"], {
            "rows": ["W1"], "incomplete_rows": ["W2"], "trajectories": 2, "recovered": 1,
            "written_recovered": 2, "written_trajectories": 2,
            "recovered_true_structure": 0, "recovered_true_parameters": 0,
            "complete_true_structure": 0, "complete_true_parameters": 0,
            "preconditions_differ": 0, "added_precision": "1/3", "added_recall": "1/4"})
        self.assertEqual((p["all"]["rows"], p["all"]["trajectories"], p["all"]["recovered"]),
                         (["W1", "W6"], 3, 2))
        # W6 lacks no written edge: its trajectory enters no written count.
        self.assertEqual((p["all"]["written_recovered"], p["all"]["written_trajectories"]),
                         (2, 2))
        self.assertEqual((p["all"]["added_precision"], p["all"]["added_recall"]),
                         ("2/4", "2/5"))
        self.assertEqual(p["reported"]["rows"], ["W6"])
        # Not measured in the written view: the selected model's written recovery is null.
        self.assertIsNone(rows[2]["selection"]["selected_written_recovered"])
        self.assertTrue(rows[0]["selection"]["selected_written_recovered"])

    def test_item_3_fixes_the_verdict(self):
        g = h.gate_block(_gated_rows(("W1", "W2", "W5")), ("W1", "W2", "W5"), 7, 4)
        items = g["items"]
        self.assertEqual((items["3"]["value"], items["3"]["met"]), ("3/7", False))
        self.assertEqual([items[i]["met"] for i in "4567"], [True, True, True, True])
        self.assertEqual(items["4"]["value"], "3/6")
        self.assertEqual(items["5"]["threshold"], "at least 3 of 3 (three quarters, rounded up)")
        self.assertEqual(items["5"]["value"], "3/3")
        self.assertEqual((g["verdict"], g["complete"]), ("not met", True))
        four = ("W1", "W2", "W3", "W5")
        self.assertEqual(h.gate_block(_gated_rows(four), four, 7, 4)["verdict"], "met")

    def test_item_5_needs_three_of_three(self):
        rows = _gated_rows(("W1", "W2"))
        rows.append(_row("W5", "gated", [_traj(1, recovered=False, score="-1.000000"),
                                         _traj(2, score="-2.000000")]))
        items = h.gate_block(rows, ("W1", "W2", "W5"), 7, 4)["items"]
        self.assertEqual((items["5"]["value"], items["5"]["met"]), ("2/3", False))
        # W5 has a recovered trajectory outside its top set: item 6 fails too.
        self.assertEqual(items["6"]["recovered_in_top_set"],
                         {"W1": True, "W2": True, "W5": False})
        self.assertFalse(items["6"]["met"])

    def test_item_7_and_its_companion(self):
        rows = _gated_rows(("W1", "W2"))
        rows.append(_row("W5", "gated", [_traj(1), _traj(2, recovered=False, lacking=1,
                                                         pre_equal=False)]))
        items = h.gate_block(rows, ("W1", "W2", "W5"), 7, 4)["items"]
        self.assertEqual((items["7"]["value"], items["7"]["met"], items["7"]["lacking"],
                          items["7"]["preconditions_differ"]), (1, False, [["W5", 2]], 1))

    def test_an_incomplete_or_missing_gated_row(self):
        rows = _gated_rows(("W1", "W2"))
        rows.append(_row("W5", "gated", [_traj(1, recovered=False)], planned=10))
        for g in (h.gate_block(rows, ("W1", "W2", "W5"), 7, 4),
                  h.gate_block(_gated_rows(("W1", "W2")), ("W1", "W2", "W5"), 7, 4)):
            self.assertFalse(g["complete"])
            self.assertEqual(g["rows_read"], ["W1", "W2"])
            self.assertEqual([g["items"][i]["met"] for i in "34567"],
                             [False, None, None, None, None])
            self.assertIn("no verdict", g["items"]["4"]["reason"])
            self.assertEqual(g["verdict"], "not met")
            # Items 4 to 7 read the complete gated rows only, like the pooled numbers.
            self.assertEqual(g["items"]["4"]["value"], "2/4")

    def test_the_stop_rule(self):
        rows = [_row("J1", "development", [_traj(s, recovered=s < 3) for s in range(1, 6)]),
                _row("J2", "development", [_traj(s, recovered=s < 3) for s in range(1, 5)],
                     planned=5)]
        self.assertEqual(h.stop_rule(rows),
                         {"recovered": "4/10", "at_least_half": False, "complete": False})
        rows[0]["trajectories"][3]["edge"]["recovered"] = True
        self.assertTrue(h.stop_rule(rows)["at_least_half"])

    def test_a_selection_tie(self):
        rows = [_traj(1, score="-2.000000", changed=0),
                _traj(2, recovered=False, score="-1.000000", changed=3),
                _traj(3, score="-1.000000", changed=1),
                _traj(4, recovered=False, true_structure=True, score="-1.000000", changed=1),
                _traj(5, state="incomplete")]
        sel = h.row_selection(rows, "-0.900000")
        assert sel is not None
        self.assertEqual((sel["top_set"], sel["top_recovered"], sel["top_true_structure"],
                          sel["selected"], sel["selected_recovered"]),
                         ([2, 3, 4], 1, 1, 3, True))
        self.assertEqual((sel["top_score"], sel["true_log_likelihood"]),
                         ("-1.000000", "-0.900000"))
        self.assertIsNone(h.row_selection([_traj(1, state="missing")], "-1.000000"))

    def test_the_selection_by_held_out(self):
        rows = [_traj(1), _traj(2, recovered=False)]
        for x, scores in zip(rows, (("-3.000000", "-1.000000"), ("-2.000000", "-2.000000"))):
            x["likelihood_by_held_out"] = [{"held_out": label, "n": n, "score": s}
                                           for label, n, s in zip(("small", "all"), (10, 30),
                                                                  scores)]
        self.assertEqual(
            [(r["held_out"], r["n"], r["selected"], r["selected_recovered"])
             for r in h.held_out_selection(rows)],
            [("small", 10, 2, False), ("all", 30, 1, True)])


class TestTheResultRules(unittest.TestCase):
    """Amendment 4, "Made exact after the independent read of the result code"."""

    def test_companions_are_counted_among_the_recovered_models(self):
        rows = [_traj(1, true_structure=True, params_equal=True),
                _traj(2, recovered=False, params_equal=True),
                _traj(3, params_equal=True)]
        s = h.row_summary(rows, True)
        self.assertEqual((s["recovered_true_structure"], s["recovered_true_parameters"],
                          s["complete_true_structure"], s["complete_true_parameters"]),
                         (1, 2, 1, 3))
        g = h.gate_block([_row("W1", "gated", rows)], ("W1",), 7, 4)["items"]["4"]
        self.assertEqual((g["recovered_true_structure"], g["recovered_true_parameters"],
                          g["complete_true_parameters"]), (1, 2, 3))

    def test_an_empty_row_and_an_empty_group(self):
        # A row the cap cut before its first trajectory: nothing to say, not "no change".
        empty = h.row_summary([_traj(1, state="missing"), _traj(2, state="missing")], True)
        self.assertEqual((empty["added_precision"], empty["added_recall"]), (None, None))
        p = h.pooled([_row("W1", "gated", [_traj(1, added=(0, 0), target=(0, 1))])])
        self.assertEqual((p["gated"]["added_precision"], p["gated"]["added_recall"]),
                         ("no change", "0/1"))
        self.assertEqual((p["reported"]["trajectories"], p["reported"]["added_precision"],
                          p["reported"]["added_recall"]), (0, None, None))

    def test_recovered_in_top_set_null_and_false(self):
        none = h.row_selection([_traj(1, recovered=False), _traj(2, recovered=False)], "-1")
        assert none is not None
        self.assertIsNone(none["recovered_in_top_set"])   # no recovered model exists
        out = h.row_selection([_traj(1, recovered=False, score="-1.000000"),
                               _traj(2, score="-2.000000")], "-1")
        assert out is not None
        self.assertIs(out["recovered_in_top_set"], False)  # one exists, not in the top set

    def test_cost_counts_every_attempt(self):
        calls = [{"attempts": [{"attempt": 0, "seconds": 2.5, "error": "timeout"},
                               {"attempt": 1, "seconds": 3.0, "error": None}],
                  "seconds": 3.0, "prompt_tokens": 10, "completion_tokens": 4},
                 {"attempts": [], "seconds": 1.25, "prompt_tokens": None,
                  "completion_tokens": None}]
        self.assertEqual(h.cost_of(calls), {"requests": 3, "seconds": "6.75",
                                            "prompt_tokens": 10, "completion_tokens": 4})


class TestTheResultViews(unittest.TestCase):
    """Both views from the injection and true documents alone (no episode data)."""

    def test_own_edge_only_for_w3(self):
        true = s11.true_edges(s11.WEDGE), h.true_written(s11.WEDGE)
        self.assertEqual(h.own_edge("W3", *true), {"edge_view": True, "written_view": True})
        doc = h.injection_document("W3")
        injected = h.document_edges(doc, s11.WEDGE), st.written_edges(s11.accepted(doc)[0])
        self.assertEqual(h.own_edge("W3", *injected),
                         {"edge_view": False, "written_view": False})
        for ident in ("W1", "W2", "W4", "W5", "W6", "W7", "W9", "J1"):
            self.assertIsNone(h.own_edge(ident, *true), ident)

    def test_written_target_recall_is_null_when_not_measured(self):
        true_w = h.true_written(s11.WEDGE)
        for ident in ("W6", "W7"):
            self.assertEqual(h.written_targets(ident), frozenset(), ident)
            injected = st.written_edges(s11.accepted(h.injection_document(ident))[0])
            block = h.written_block(true_w, injected, true_w, False)
            self.assertEqual(block, {"precision": "27/27", "recall": "27/27", "measured": False,
                                     "recovered": None, "target_recall": None})
        injected = st.written_edges(s11.accepted(h.injection_document("W1"))[0])
        self.assertEqual(h.written_block(true_w, injected, true_w, True)["target_recall"],
                         "1/1")
        self.assertEqual(h.written_block(injected, injected, true_w, True),
                         {"precision": "26/26", "recall": "26/27", "measured": True,
                          "recovered": False, "target_recall": "0/1"})

    def test_the_edge_block(self):
        true = s11.true_edges(s11.JAM)
        injected = h.document_edges(h.injection_document("J1"), s11.JAM)
        b = h.edge_block(true, injected, true)
        self.assertEqual((b["precision"], b["recall"], b["recovered"], b["target_recall"],
                          b["added_precision"], b["missing_applicability"]),
                         ("137/137", "137/137", True, "4/4", "4/4", 0))
        same = h.edge_block(injected, injected, true)
        self.assertEqual((same["recall"], same["target_recall"], same["added_precision"]),
                         ("133/137", "0/4", "no change"))


# ── decision 6: the proposals without the commit rule ───────────────────────────────────────
def wrong_jam_patch() -> List[Dict[str, Any]]:
    """J2's restoring patch with the jammed case written as "opened": it adds the target edge
    and contradicts the data (a jammed door never opens)."""
    body = h.true_body(s11.JAM, "CooperateOpen")
    assert body["outcome_cases"][0]["distribution"] == {"deterministic": "stuck"}
    body["outcome_cases"][0]["distribution"] = {"deterministic": "opened"}
    return [{"op": "replace_skill", "skill": "CooperateOpen", "body": body}]


def _stored_round(n: int, verdict: str, patch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"round": n, "verdict": verdict, "patch": patch}


class TestWithoutTheCommitRule(unittest.TestCase):
    START = staticmethod(lambda: h.injection_document("J2"))

    def committed_of(self, *patches: List[Dict[str, Any]]) -> Dict[str, Any]:
        doc = self.START()
        for patch in patches:
            doc, errs = rp.apply_patch(doc, {"diagnosis": [], "patch": patch})
            assert doc is not None, errs
        return doc

    def injected_body_patch(self) -> List[Dict[str, Any]]:
        """`replace_skill` back to the injection's CooperateOpen (the jammed case gone)."""
        body = {k: v for k, v in t9.skill_of(self.START(), "CooperateOpen").items()
                if k in rp.WRITTEN_FIELDS}
        return [{"op": "replace_skill", "skill": "CooperateOpen", "body": body}]

    def run_rounds(self, *rounds: Dict[str, Any]) -> Dict[str, Any]:
        return h.without_commit_rule(self.START(), list(rounds), s11.JAM, h.target_edges("J2"),
                                     self.committed_of(h.inverse_patch("J2")))

    def test_a_rolled_back_round_and_one_that_does_not_apply(self):
        r = self.run_rounds(
            _stored_round(1, rp.ROLLED_BACK, wrong_jam_patch()),
            _stored_round(2, rp.ROLLED_BACK, [{"op": "remove_parameter", "name": "no_such"}]),
            _stored_round(3, rp.COMMITTED, h.inverse_patch("J2")))
        self.assertEqual((r["applied_rounds"], r["skipped_rounds"],
                          r["not_applied_invalid_rounds"], r["same_as_committed"],
                          r["recovered"], r["committed_recovered"]),
                         ([1, 3], [2], [], True, True, True))
        self.assertEqual(r["rolled_back"],
                         [{"round": 1, "status": "read", "added": 1, "target_added": 1},
                          {"round": 2, "status": "not applied", "added": 0,
                           "target_added": 0}])

    def test_a_rolled_back_patch_is_applied_an_invalid_one_is_not(self):
        # Rolled back: it passed the checks and reached the statistical test, so it is applied.
        # The result differs from the committed model and is not recovered.
        r = self.run_rounds(_stored_round(1, rp.COMMITTED, h.inverse_patch("J2")),
                            _stored_round(2, rp.ROLLED_BACK, self.injected_body_patch()))
        self.assertEqual((r["applied_rounds"], r["not_applied_invalid_rounds"],
                          r["same_as_committed"], r["recovered"], r["committed_recovered"]),
                         ([1, 2], [], False, False, True))
        # Invalid (say, guard-refused): the same patch is not applied.
        r = self.run_rounds(_stored_round(1, rp.COMMITTED, h.inverse_patch("J2")),
                            _stored_round(2, rp.INVALID, self.injected_body_patch()))
        self.assertEqual((r["applied_rounds"], r["not_applied_invalid_rounds"],
                          r["skipped_rounds"], r["same_as_committed"], r["recovered"]),
                         ([1], [2], [], True, True))

    def test_a_value_the_views_do_not_see(self):
        # "opened" in place of "stuck" changes a value, not a parent: the result differs from
        # the committed model and is still recovered (Amendment 4, "Made exact ...").
        r = self.run_rounds(_stored_round(1, rp.COMMITTED, h.inverse_patch("J2")),
                            _stored_round(2, rp.ROLLED_BACK, wrong_jam_patch()))
        self.assertEqual((r["applied_rounds"], r["same_as_committed"], r["recovered"],
                          r["rolled_back"]),
                         ([1, 2], False, True,
                          [{"round": 2, "status": "read", "added": 0, "target_added": 0}]))

    def test_the_stored_rounds_must_end_at_the_stored_document(self):
        rounds = [_stored_round(1, rp.ROLLED_BACK, h.inverse_patch("J2"))]
        with self.assertRaises(AssertionError):
            h.without_commit_rule(self.START(), rounds, s11.JAM, h.target_edges("J2"),
                                  self.committed_of(h.inverse_patch("J2")))


class ByRound:
    """Answers the n-th request of a sample with the n-th answer."""

    def __init__(self, row: Any, answers: List[str]) -> None:
        self.row = row
        self.answers = answers
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        answer = self.answers[len(self.records)]
        self.records.append(_record_call(request, sample, self.row.model, answer))
        return answer


class TestAScriptedRolledBackRound(unittest.TestCase):
    """The real loop: round 1 answers the wrong patch (rolled back), round 2 the inverse patch
    (committed); decision 6's reading of the stored sample."""

    def test_the_trajectory(self):
        run = "t11script2"
        plan = t10.RunPlan("jam_incomplete",
                           (t10.RepairRow("J2", GATED, rp.TYPED, (1,), "development"),),
                           prompt="v3")
        answers = [json.dumps({"diagnosis": ["A jammed door opens."],
                               "patch": wrong_jam_patch()}),
                   json.dumps(h.inverse_answer("J2"))]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            t10.prepare(run, plan, SETUP, root=root)
            t10.run_plan(run, plan, SETUP, repair_writer=lambda row: ByRound(row, answers),
                         root=root, log=lambda s: None)
            x = t10.summary(run, plan, SETUP, root=root)["rows"]["J2/typed"]["samples"][0]
        self.assertEqual([r["verdict"] for r in x["rounds"]], [rp.ROLLED_BACK, rp.COMMITTED])
        r = h.without_commit_rule(h.injection_document("J2"), x["rounds"], s11.JAM,
                                  h.target_edges("J2"), x["document"])
        self.assertEqual((r["applied_rounds"], r["skipped_rounds"], r["same_as_committed"],
                          r["recovered"], r["committed_recovered"]),
                         ([1, 2], [], True, True, True))
        self.assertEqual(r["rolled_back"],
                         [{"round": 1, "status": "read", "added": 1, "target_added": 1}])


class InverseOrNothing:
    """Sample 1 answers the inverse patch (W6: nothing); every other sample an empty patch, so
    its trajectory spends its rounds and ends with the injection unrepaired."""

    def __init__(self, row: Any) -> None:
        self.row = row
        self.records: List[CallRecord] = []

    def complete(self, request: Any, sample: int, /) -> str:
        restore = sample == 1 and self.row.start != "W6"
        answer = json.dumps(h.inverse_answer(self.row.start) if restore
                            else {"diagnosis": ["Nothing to change."], "patch": []})
        self.records.append(_record_call(request, sample, self.row.model, answer))
        return answer


def _wedge_plan(w5: Tuple[int, ...]) -> t10.RunPlan:
    return t10.RunPlan("wedge_incomplete", (
        t10.RepairRow("W1", GATED, rp.TYPED, (1, 2), "gated"),
        t10.RepairRow("W2", GATED, rp.TYPED, (1, 2), "gated"),
        t10.RepairRow("W5", GATED, rp.TYPED, w5, "gated"),
        t10.RepairRow("W3", GATED, rp.TYPED, (1, 2), "reported"),
        t10.RepairRow("W6", GATED, rp.TYPED, (1,), "reported")), prompt="v3")


class TestAScriptedWedgeRun(unittest.TestCase):
    """The real `structure()` on a scripted Wedge run in a temporary root, through the real
    loop: W1 and W2 complete (sample 1 restored by the inverse patch, sample 2 unrepaired), W5
    with sample 1 restored and sample 2 missing (incomplete), then the same with W5 planned for
    sample 1 only (complete); W3 restored once and not once; W6 unrepaired. About 75 s: the
    Wedge data (T8 stage-A streams, about 34 s) and the summary's pool verdicts (about 30 s)."""

    RUN = "t11wedgescript"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.tmp.name)
        setup = h.SETUPS["wedge_incomplete"]
        ran = _wedge_plan((1,))
        t10.prepare(cls.RUN, ran, setup, root=root)
        t10.run_plan(cls.RUN, ran, setup, repair_writer=InverseOrNothing, root=root,
                     log=lambda s: None)
        # One summary (its pool verdicts take most of the time) serves both plans: `structure`
        # reads only the samples its plan names.
        t10.write_atomic(t10.summary_path(cls.RUN, root), t10.dumps(
            t10.summary(cls.RUN, _wedge_plan((1, 2)), setup, root=root)))
        cls.docs: Dict[str, Dict[str, Any]] = {}
        for name, plan in (("w5_incomplete", _wedge_plan((1, 2))), ("w5_complete", ran)):
            with mock.patch.object(h, "REPLIES", root), \
                    mock.patch.dict(h.PLANS, {cls.RUN: plan}):
                cls.docs[name] = h.structure(cls.RUN)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self, name: str) -> Dict[str, Dict[str, Any]]:
        return {r["injection"]: r for r in self.docs[name]["rows"]}

    def test_the_gate_with_w5_incomplete(self):
        g = self.docs["w5_incomplete"]["gate"]
        self.assertEqual((g["complete"], g["rows_read"], g["verdict"]),
                         (False, ["W1", "W2"], "not met"))
        self.assertEqual((g["items"]["3"]["value"], g["items"]["3"]["met"]), ("3/7", False))
        self.assertEqual([g["items"][i]["met"] for i in "4567"], [None] * 4)
        self.assertEqual(g["items"]["4"]["value"], "2/4")

    def test_the_gate_with_w5_complete(self):
        g = self.docs["w5_complete"]["gate"]
        self.assertEqual((g["complete"], g["rows_read"], g["verdict"]),
                         (True, ["W1", "W2", "W5"], "not met"))
        items = g["items"]
        self.assertEqual((items["4"]["value"], items["4"]["met"]), ("3/5", True))
        self.assertEqual((items["5"]["value"], items["5"]["met"],
                          items["5"]["selected_recovered"]), ("3/3", True, ["W1", "W2", "W5"]))
        self.assertEqual((items["6"]["recovered_in_top_set"], items["6"]["met"]),
                         ({"W1": True, "W2": True, "W5": True}, True))
        self.assertEqual((items["7"]["value"], items["7"]["met"],
                          items["7"]["preconditions_differ"]), (0, True, 0))

    def test_pooled_gated_leaves_w5_out(self):
        p = self.docs["w5_incomplete"]["pooled"]["gated"]
        self.assertEqual((p["rows"], p["incomplete_rows"], p["trajectories"], p["recovered"]),
                         (["W1", "W2"], ["W5"], 4, 2))

    def test_the_companions_are_among_the_recovered_models(self):
        # The unrepaired W1 and W2 keep the true number of parameters: counted over the complete
        # models, never among the recovered ones.
        for name, row in self.rows("w5_incomplete").items():
            if name in ("W1", "W2"):
                s = row["summary"]
                self.assertEqual((s["recovered"], s["recovered_true_structure"],
                                  s["recovered_true_parameters"], s["complete_true_parameters"]),
                                 (1, 1, 1, 2), name)
        p = self.docs["w5_incomplete"]["pooled"]["gated"]
        self.assertEqual((p["recovered_true_parameters"], p["complete_true_parameters"]), (2, 4))
        g = self.docs["w5_incomplete"]["gate"]["items"]["4"]
        self.assertEqual((g["recovered_true_parameters"], g["complete_true_parameters"]), (2, 4))

    def test_w3_own_edge(self):
        w3 = self.rows("w5_incomplete")["W3"]["trajectories"]
        self.assertEqual([x["own_edge"] for x in w3],
                         [{"edge_view": True, "written_view": True},
                          {"edge_view": False, "written_view": False}])
        for name, row in self.rows("w5_incomplete").items():
            if name != "W3":
                for x in row["trajectories"]:
                    self.assertNotIn("own_edge", x)

    def test_w6_is_not_measured_in_the_written_view(self):
        w6 = self.rows("w5_incomplete")["W6"]
        self.assertFalse(w6["targets"]["written_measured"])
        [x] = w6["trajectories"]
        self.assertEqual((x["written"]["measured"], x["written"]["recovered"],
                          x["written"]["precision"], x["written"]["recall"]),
                         (False, None, "27/27", "27/27"))
        self.assertEqual((x["edge"]["recovered"], w6["summary"]["written_recovered"]),
                         (False, None))

    def test_the_rule_labels(self):
        self.assertEqual({i: (r["rule"]["outcome"], r["rule"]["label"])
                          for i, r in self.rows("w5_incomplete").items()}, {
            "W1": ("gated", "new"), "W2": ("gated", "new"), "W5": ("gated", "new"),
            "W3": ("reported", "a stored T10 round added a target edge"),
            "W6": ("reported", "a stored T10 round added a target edge")})

    def test_the_held_out_sets(self):
        w1 = self.rows("w5_incomplete")["W1"]
        self.assertEqual([(s["held_out"], s["n"]) for s in w1["selection_by_held_out"]],
                         [("stream 1", 10446), ("streams 1-5", 52894),
                          ("streams 1-10", 104896), ("streams 1-19", 199717)])
        self.assertEqual(self.rows("w5_incomplete")["W5"]["incomplete"], True)


# ── the committed result of the development run ─────────────────────────────────────────────
def structure_text() -> str:
    return h.structure_path("t11dev1").read_text(encoding="utf-8")


class TestTheDevelopmentResult(unittest.TestCase):
    """`docs/thesis/results/t11/structure_t11dev1.json`. The numbers below were read by the
    main session from the stored run with its own scratch code."""

    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(structure_text())

    def test_the_file_is_the_state(self):
        self.assertEqual(hashlib.sha256(structure_text().encode("utf-8")).hexdigest(),
                         STRUCTURE_T11DEV1_SHA256)
        self.assertEqual(self.doc["inputs"], {"repair_json_sha256": REPAIR_T11DEV1_SHA256,
                                              "injections_json_sha256": EXPECTED_SHA256})

    def test_the_development_numbers(self):
        d = self.doc
        self.assertEqual((d["format"], d["run"], d["domain"], d["model"], d["prompt"]),
                         ("maaos-t11-structure/1", "t11dev1", "jam", GATED, "v3"))
        self.assertEqual(d["true_model"]["parameters"], 4)
        self.assertEqual([r["injection"] for r in d["rows"]], ["J1", "J2"])
        for r, target in zip(d["rows"], ("4/4", "1/1")):
            self.assertEqual((r["planned"], r["complete_trajectories"], r["incomplete"]),
                             (5, 5, False))
            self.assertEqual(r["summary"]["recovered"], 5)
            self.assertEqual(r["summary"]["written_recovered"], 5)
            for x in r["trajectories"]:
                with self.subTest(row=r["injection"], sample=x["sample"]):
                    self.assertEqual((x["state"], x["rounds"], x["verdicts"], x["stop"],
                                      x["requests"]),
                                     ("done", 1, ["committed"], "no_evidence", 1))
                    self.assertEqual((x["edge"]["precision"], x["edge"]["recall"],
                                      x["edge"]["recovered"], x["edge"]["target_recall"]),
                                     ("137/137", "137/137", True, target))
                    self.assertEqual((x["written"]["recovered"], x["written"]["target_recall"]),
                                     (True, "1/1"))
                    self.assertEqual((x["companion"]["true_structure"],
                                      x["companion"]["parameters"]), (False, 5))
                    self.assertTrue(x["likelihood"]["ll_matches_stored"])
        self.assertEqual((d["cost"]["total"]["requests"], d["cost"]["total"]["seconds"]),
                         (10, "95.98"))
        for r in d["rows"]:
            self.assertEqual((r["summary"]["recovered_true_structure"],
                              r["summary"]["recovered_true_parameters"]), (0, 0))
        self.assertEqual((d["pooled"]["gated"]["added_precision"],
                          d["pooled"]["reported"]["added_precision"]), (None, None))
        self.assertEqual(d["stop_rule"], {"recovered": "10/10", "at_least_half": True,
                                          "complete": True})
        self.assertEqual((d["pooled"]["all"]["trajectories"], d["pooled"]["all"]["recovered"]),
                         (10, 10))
        self.assertNotIn("gate", d)

    def test_recomputed_byte_for_byte(self):
        # About 3 s: the Jam data and 10 final models.
        self.assertEqual(h.dumps(h.structure("t11dev1")), structure_text())

    def test_the_replay_gives_the_stored_repair_json(self):
        path = t10.summary_path("t11dev1", h.REPLIES)
        text = path.read_text(encoding="utf-8")
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(),
                         REPAIR_T11DEV1_SHA256)
        plan = h.plan_of("t11dev1")
        self.assertEqual(t10.dumps(t10.summary("t11dev1", plan, h.setup_for(plan),
                                               root=h.REPLIES)), text)

    def test_no_path_or_host_name(self):
        text = structure_text()
        self.assertNotIn(str(h.REPO), text)
        self.assertNotIn("/home/", text)
        host = os.uname().nodename
        if len(host) >= 8:
            self.assertNotIn(host, text)

    def test_the_command_line(self):
        out: List[str] = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            target = pathlib.Path(tmp) / "s.json"
            self.assertEqual(h.main(["--structure", "t11dev1", "--out", str(target)]), 0)
            self.assertEqual(target.read_text(encoding="utf-8"), structure_text())
            self.assertEqual(h.main(["--report", "t11dev1"]), 0)
        table = out[-1].splitlines()
        self.assertEqual(len(table), 4)
        self.assertTrue(table[2].startswith("| J1 | development | new (0) | 5/5 | 5/5 | 5/5 |"))
        # A run with no stored repair.json: refused before any data is read, nothing written.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(h, "REPLIES", pathlib.Path(tmp)), \
                mock.patch.object(t10, "write_atomic", _never):
            with self.assertRaisesRegex(SystemExit, "no stored repair.json"):
                h.main(["--structure", "t11dev1", "--out", str(pathlib.Path(tmp) / "x")])
            self.assertEqual(list(pathlib.Path(tmp).iterdir()), [])


# ── the second review's gaps: hand-made records and a half-stored scripted run ──────────────
class TestTheSecondReviewGaps(unittest.TestCase):
    def test_the_selection_reads_the_score_not_the_log_likelihood(self):
        # Sample 1 has the higher log-likelihood, sample 2 the higher score (fewer parameters).
        one, two = _traj(1, recovered=False), _traj(2)
        one["likelihood"] = {"log_likelihood": "-5.000000", "score": "-10.000000"}
        two["likelihood"] = {"log_likelihood": "-9.000000", "score": "-8.000000"}
        sel = h.row_selection([one, two], "-1.000000")
        assert sel is not None
        self.assertEqual((sel["top_set"], sel["selected"], sel["selected_recovered"],
                          sel["top_score"], sel["selected_log_likelihood"]),
                         ([2], 2, True, "-8.000000", "-9.000000"))

    def _incomplete_gate(self) -> Dict[str, Any]:
        """W1 and W2 complete and clean; W5 incomplete with what would change items 5 to 7 if it
        were read: a recovered selected model (item 5 would read 3/3), a recovered trajectory
        (item 6 would list W5), a model that lacks an applicability edge (item 7 would read 1)."""
        rows = _gated_rows(("W1", "W2"))
        rows.append(_row("W5", "gated", [
            _traj(1, score="-1.000000"),
            _traj(2, recovered=False, lacking=1, pre_equal=False, score="-2.000000")],
            planned=3))
        return h.gate_block(rows, ("W1", "W2", "W5"), 7, 4)["items"]

    def test_items_5_to_7_read_only_the_complete_gated_rows(self):
        items = self._incomplete_gate()
        self.assertEqual((items["5"]["value"], items["5"]["selected_recovered"]),
                         ("2/3", ["W1", "W2"]))
        self.assertEqual((items["6"]["rows_with_a_recovered_trajectory"],
                          items["6"]["recovered_in_top_set"]),
                         (["W1", "W2"], {"W1": True, "W2": True}))
        self.assertEqual((items["7"]["value"], items["7"]["lacking"],
                          items["7"]["preconditions_differ"]), (0, [], 0))
        self.assertEqual([items[i]["met"] for i in "4567"], [None] * 4)

    def test_item_5_companions_count_only_recovered_selected_models(self):
        rows = _gated_rows(("W1", "W2"))
        rows.append(_row("W5", "gated", [
            _traj(1, recovered=False, true_structure=True, params_equal=True,
                  score="-1.000000"),
            _traj(2, score="-2.000000")]))
        item = h.gate_block(rows, ("W1", "W2", "W5"), 7, 4)["items"]["5"]
        self.assertEqual((item["selected_recovered_true_structure"],
                          item["selected_recovered_true_parameters"],
                          item["selected_true_structure"], item["selected_true_parameters"]),
                         (0, 0, 1, 1))


class TestAHalfStoredRun(unittest.TestCase):
    """`structure()` on the scripted Jam run cut by the budget (as `TestBudget`): J2 sample 1
    complete; J1 sample 1 stored half (file present, `complete` false), sample 2 never started;
    plus a transport-failures record for J2 sample 1 (one failed attempt of 7.5 s)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.tmp.name)
        t10.prepare(RUN, PLAN, SETUP, root=root)
        run_script(root, [], max_calls=6)
        failures = t10.run_dir(RUN, root) / "repair" / "transport_failures.json"
        failures.write_text(json.dumps([{"row": "J2/typed", "sample": 1, "calls": [{
            "attempts": [{"attempt": 0, "seconds": 7.5, "error": "timeout"}], "answer": None,
            "seconds": None, "prompt_tokens": None, "completion_tokens": None}]}]),
            encoding="utf-8")
        t10.write_atomic(t10.summary_path(RUN, root),
                         t10.dumps(t10.summary(RUN, PLAN, SETUP, root=root)))
        with mock.patch.object(h, "REPLIES", root), mock.patch.dict(h.PLANS, {RUN: PLAN}):
            cls.doc = h.structure(RUN)
        cls.rows = {r["injection"]: r for r in cls.doc["rows"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_half_stored_sample_is_not_complete(self):
        j1 = self.rows["J1"]
        self.assertEqual([(x["sample"], x["state"], x["requests"]) for x in j1["trajectories"]],
                         [(1, "incomplete", 3), (2, "missing", 0)])
        self.assertEqual((j1["complete_trajectories"], j1["incomplete"],
                          j1["summary"]["complete"], j1["selection"]), (0, True, 0, None))
        self.assertEqual(self.doc["stop_rule"],
                         {"recovered": "1/3", "at_least_half": False, "complete": False})
        self.assertEqual(self.doc["pooled"]["all"]["rows"], ["J2"])

    def test_the_cost_reads_the_transport_failures(self):
        self.assertEqual(self.rows["J2"]["trajectories"][0]["requests"], 2)
        self.assertEqual(self.doc["cost"]["rows"],
                         {"J2": {"requests": 2, "seconds": "8.50", "prompt_tokens": 10,
                                 "completion_tokens": 5},
                          "J1": {"requests": 3, "seconds": "3.00", "prompt_tokens": 30,
                                 "completion_tokens": 15}})
        self.assertEqual(self.doc["cost"]["total"]["requests"], 5)


# ── the test run t11test1 (committed at 2efffcf with the result code frozen at 255c126) ─────
T11TEST1 = h.REPLIES / "t11test1"


def t11test1_structure_text() -> str:
    return h.structure_path("t11test1").read_text(encoding="utf-8")


class TestTheTestRunState(unittest.TestCase):
    def test_the_files_are_the_state(self):
        for path, sha in ((h.structure_path("t11test1"), STRUCTURE_T11TEST1_SHA256),
                          (T11TEST1 / "repair.json", REPAIR_T11TEST1_SHA256),
                          (T11TEST1 / "manifest.json", MANIFEST_T11TEST1_SHA256)):
            with self.subTest(path=path.name):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha)
        self.assertEqual(json.loads(t11test1_structure_text())["inputs"],
                         {"repair_json_sha256": REPAIR_T11TEST1_SHA256,
                          "injections_json_sha256": EXPECTED_SHA256})

    def test_the_run_is_complete(self):
        files = sorted(T11TEST1.glob("repair/*/typed/s*.json"))
        self.assertEqual(len(files), 80)
        self.assertTrue(all(json.loads(f.read_text(encoding="utf-8"))["complete"]
                            for f in files))
        failures = T11TEST1 / "repair" / "transport_failures.json"
        self.assertTrue(not failures.exists()
                        or json.loads(failures.read_text(encoding="utf-8")) == [])
        summary = json.loads((T11TEST1 / "repair.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["complete"], summary["missing"], summary["harness_errors"]),
                         (True, [], []))
        self.assertEqual(t10.stored_requests("t11test1", h.plan_of("t11test1"), h.REPLIES), 173)


class TestTheTestRunResult(unittest.TestCase):
    """`structure_t11test1.json` as literals: the numbers the main session read from the file;
    the W4 verdict counts counted by the implementer from the file. Nothing is recomputed."""

    ORDER = ["W1", "W2", "W5", "W3", "W4", "W6", "W7", "W9"]

    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(t11test1_structure_text())
        cls.rows = {r["injection"]: r for r in cls.doc["rows"]}

    def per_row(self, read: Any) -> List[Any]:
        return [read(r) for r in self.doc["rows"]]

    def test_the_rows_and_the_requests(self):
        d = self.doc
        self.assertEqual((d["run"], d["domain"], d["model"], d["prompt"]),
                         ("t11test1", "wedge", GATED, "v3"))
        self.assertEqual(self.per_row(lambda r: r["injection"]), self.ORDER)
        self.assertEqual(self.per_row(lambda r: r["role"]), ["gated"] * 3 + ["reported"] * 5)
        self.assertEqual(self.per_row(lambda r: (r["complete_trajectories"], r["planned"],
                                                 r["incomplete"])), [(10, 10, False)] * 8)
        self.assertEqual([d["cost"]["rows"][i]["requests"] for i in self.ORDER],
                         [10, 10, 22, 10, 87, 10, 10, 14])
        self.assertEqual((d["cost"]["total"]["requests"], d["cost"]["total"]["seconds"]),
                         (173, "2076.63"))
        self.assertEqual(self.per_row(lambda r: r["summary"]["requests"]),
                         [10, 10, 22, 10, 87, 10, 10, 14])

    def test_recovered_in_both_views(self):
        self.assertEqual(self.per_row(lambda r: r["summary"]["recovered"]),
                         [10, 10, 10, 10, 0, 10, 10, 10])
        self.assertEqual(self.per_row(lambda r: r["summary"]["written_recovered"]),
                         [10, 10, 10, 10, 0, None, None, 9])
        p = self.doc["pooled"]
        self.assertEqual([(p[g]["recovered"], p[g]["trajectories"])
                          for g in ("all", "gated", "reported")], [(70, 80), (30, 30), (40, 50)])
        self.assertEqual([(p[g]["written_recovered"], p[g]["written_trajectories"])
                          for g in ("all", "gated", "reported")], [(49, 60), (30, 30), (19, 30)])

    def test_the_true_tables_among_the_recovered(self):
        self.assertEqual(self.per_row(lambda r: r["summary"]["recovered_true_structure"]),
                         [0, 10, 10, 10, 0, 10, 10, 10])
        self.assertEqual([x["companion"]["parameters"] for x in self.rows["W1"]["trajectories"]],
                         [6] * 10)
        self.assertEqual(self.doc["true_model"]["parameters"], 5)

    def test_the_added_edges(self):
        self.assertEqual(self.per_row(lambda r: (r["summary"]["added_precision"],
                                                 r["summary"]["added_recall"])),
                         [("20/20", "20/20"), ("40/40", "40/40"), ("40/40", "40/40"),
                          ("30/30", "30/30"), ("4/16", "4/40"), ("200/200", "200/200"),
                          ("400/400", "400/400"), ("80/80", "80/80")])
        p = self.doc["pooled"]["all"]
        self.assertEqual((p["added_precision"], p["added_recall"]), ("814/826", "814/850"))

    def test_the_selection(self):
        for ident, r in self.rows.items():
            s = r["selection"]
            with self.subTest(row=ident):
                if ident == "W4":
                    self.assertEqual((s["selected"], s["selected_recovered"], s["top_set"],
                                      s["recovered_in_top_set"], s["selected_log_likelihood"]),
                                     (4, False, [4], None, "-36295.394285"))
                else:
                    self.assertEqual((s["selected"], s["selected_recovered"], s["top_set"]),
                                     (1, True, list(range(1, 11))))

    def test_the_gate(self):
        g = self.doc["gate"]
        items = g["items"]
        self.assertEqual((items["3"]["value"], items["3"]["met"]), ("3/7", False))
        self.assertEqual((items["4"]["value"], items["4"]["met"]), ("30/30", True))
        self.assertEqual((items["5"]["value"], items["5"]["met"]), ("3/3", True))
        self.assertTrue(items["6"]["met"])
        self.assertEqual((items["7"]["value"], items["7"]["met"]), (0, True))
        self.assertEqual((g["complete"], g["verdict"]), (True, "not met"))
        self.assertNotIn("stop_rule", self.doc)

    def test_the_likelihoods(self):
        t = self.doc["true_model"]
        self.assertEqual((t["edges"], t["written_edges"], t["log_likelihood"], t["n"]),
                         (151, 27, "-28047.145005", 199717))
        self.assertEqual({x["likelihood"]["log_likelihood"]
                          for x in self.rows["W1"]["trajectories"]}, {"-28250.246210"})

    def test_w3_and_w9(self):
        self.assertEqual([x["own_edge"] for x in self.rows["W3"]["trajectories"]],
                         [{"edge_view": True, "written_view": True}] * 10)
        [s8] = [x for x in self.rows["W9"]["trajectories"] if x["sample"] == 8]
        self.assertEqual((s8["edge"]["recovered"], s8["written"]["recall"],
                          s8["written"]["recovered"]), (True, "26/27", False))

    def test_w4_rounds(self):
        w4 = self.rows["W4"]["trajectories"]
        verdicts = [v for x in w4 for v in x["verdicts"]]
        self.assertEqual(sum(x["rounds"] for x in w4), 60)
        self.assertEqual({v: verdicts.count(v) for v in set(verdicts)},
                         {rp.ROLLED_BACK: 55, rp.COMMITTED: 3, rp.INVALID: 2})
        rolled = [e for x in w4 for e in x["without_commit_rule"]["rolled_back"]]
        self.assertEqual(len(rolled), 55)
        self.assertEqual({e["added"] for e in rolled}, {0})


@unittest.skipUnless(FULL, "MAAOS_T11_FULL=1: replays t11test1 and recomputes its result "
                           "(the Wedge data and 80 trajectories)")
class TestTheTestRunFull(unittest.TestCase):
    def test_the_replay_gives_the_stored_repair_json(self):
        plan = h.plan_of("t11test1")
        setup = h.setup_for(plan)
        self.assertEqual(t10.check_prepared("t11test1", plan, setup, root=h.REPLIES,
                                            ignore=t10.REPLAY_IGNORES), [])
        self.assertEqual(t10.dumps(t10.summary("t11test1", plan, setup, root=h.REPLIES)),
                         (T11TEST1 / "repair.json").read_text(encoding="utf-8"))

    def test_the_result_byte_for_byte(self):
        self.assertEqual(h.dumps(h.structure("t11test1")), t11test1_structure_text())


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
