"""T12 S2a: the patch frame (ADR `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`, decisions 1,
2, 5, 7 and 8; gate items 6, 7, 8, 9 and 10 for the nine operations on a decision list).

The expected values come from the other side: a literal, or a computation in this file that
imports nothing from `pomdp.patch` (the independent JSON edit `_edit`, the restated digests
`_structure`, `_entry_id`), or the old side (`pomdp.generation.check_document` and `accept`, T10's
validation; `pomdp.structure.written_edges`). Offline and deterministic; the opt-in sizes run with
`MAAOS_T12_FULL=1`.
"""
from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import hashlib
import json
import pathlib
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

from pomdp import patch as P
from pomdp.generation import Stamp, accept, check_document, interface_of
from pomdp.graph import build_graph, case_activity, check_graph
from pomdp.structure import written_edges
from shared.skill_ir import Bernoulli, Deterministic, LiftedLiteral, ParameterEquals, Predicate
from shared.versioning import ModelVersion
from tests import t12_corpus as C

ROOT = pathlib.Path(__file__).resolve().parents[1]
T10_STAMP = Stamp(ModelVersion(0, "t12-patch-test"), "the T12 patch test")
STAMP = P.PatchStamp("t12-test", "the T12 patch test")


# ── the other side ──────────────────────────────────────────────────────────────────────────
def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _structure(doc: Dict[str, Any]) -> str:
    """ADR T12 decision 2, restated: the domain without its version and provenance stamps (the
    domain's and the skills') and without parameter values, and the problem's hidden prior."""
    domain = {k: v for k, v in doc["domain"].items() if k not in ("model_version", "provenance")}
    domain["skills"] = [{k: v for k, v in s.items() if k != "provenance"}
                        for s in domain["skills"]]
    if "parameters" in domain:                       # decision 2: "No parameter value"
        domain["parameters"] = [{k: v for k, v in q.items() if k != "value"}
                                for q in domain["parameters"]]
    return _sha(_key({"domain": domain, "hidden_prior": doc["problem"].get("hidden_prior")}))


def _entry_id(head: str, ops_json: List[Dict[str, Any]]) -> str:
    return _sha(_key([head, ops_json]))


def _lit(name: str, *args: str, positive: bool = True) -> LiftedLiteral:
    return LiftedLiteral(Predicate(name, tuple(args)), positive)


def _skill(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def _where(doc: Dict[str, Any], node: str) -> Tuple[Dict[str, Any], Optional[str]]:
    parts = node.split("/")
    return _skill(doc, parts[0]), (None if parts[1] == "outcome" else parts[2])


def _list(skill: Dict[str, Any], channel: Optional[str]) -> Optional[List[Any]]:
    if channel is None:
        return skill.get("outcome_cases")
    return (skill.get("observation_cases") or {}).get(channel)


class Tracker:
    """An independent model of a lineage, written from decision 5's table and decision 7's
    definitions, using nothing of `pomdp.patch` (operations arrive as their JSON): per node the
    ordered ids; the retired ids with their content, follower, `merged_into`, retiring entry and
    dropped keys; `split_from`; the history of each id; the head by the test's own formula."""

    def __init__(self, doc: Dict[str, Any]) -> None:
        self.doc = copy.deepcopy(doc)
        self.head = _structure(doc)
        channels = [c["name"] for c in doc["domain"].get("observation_channels", []) or []]
        self.channels = channels
        self.nodes: List[str] = []
        for s in doc["domain"]["skills"]:
            self.nodes.append(f"{s['name']}/outcome")
            self.nodes += [f"{s['name']}/observation/{c}" for c in channels]
        self.ids = {n: [f"{n}#{k}" for k in range(len(_list(*_where(self.doc, n)) or []))]
                    for n in self.nodes}
        self.retired: Dict[str, Tuple[Any, ...]] = {}
        self.split_from: Dict[str, str] = {}
        self.history: Dict[str, Tuple[str, ...]] = {}
        self.created: List[str] = []
        self.retired_now: List[str] = []
        self.restored: List[str] = []
        self.touched: List[str] = []

    def copy(self) -> "Tracker":
        return copy.deepcopy(self)

    def step(self, ops: List[Dict[str, Any]]) -> bool:
        """Apply one patch (operations as JSON); False when an operation names nothing or its
        own condition fails (the tracker is then spent)."""
        eid = _entry_id(self.head, ops)
        made: Dict[int, str] = {}
        self.created, self.retired_now, self.restored, self.touched = [], [], [], []
        for i, j in enumerate(ops):
            if not self._one(eid, i, j, made):
                return False
        self.created = [made[i] for i in sorted(made)]
        for c in self.touched:
            self.history[c] = self.history.get(c, ()) + (eid,)
        self.head = eid
        return True

    def _one(self, eid: str, i: int, j: Dict[str, Any], made: Dict[int, str]) -> bool:
        # noqa: C901 - one branch per operation, as decision 7 lists them
        if j["node"] not in self.ids:
            return False
        node = j["node"]
        skill, ch = _where(self.doc, node)
        cases = _list(skill, ch)
        ids = self.ids[node]

        def ref(r: Any) -> Any:
            if isinstance(r, str) and r.startswith("new:") and r[4:].isdigit() \
                    and (r[4:] == "0" or not r[4:].startswith("0")):
                return made.get(int(r[4:]))
            return r

        def idx(r: Any) -> Optional[int]:
            r = ref(r)
            return ids.index(r) if r in ids else None

        def pos(at: Any, high: int) -> Optional[int]:
            return at if type(at) is int and 0 <= at <= high else None

        def touch(c: str) -> None:
            if c not in self.touched:
                self.touched.append(c)

        def ensure() -> List[Any]:
            if ch is None:
                return skill.setdefault("outcome_cases", [])
            obs = skill.setdefault("observation_cases", {})
            obs.setdefault(ch, [])
            skill["observation_cases"] = {c: obs[c] for c in self.channels if c in obs}
            return skill["observation_cases"][ch]  # type: ignore[no-any-return]

        op = j["op"]
        if op == "split_case":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            new = f"{eid}.{i}"
            cases.insert(k, {"when": cases[k]["when"] + [j["atom"]],
                             "distribution": j["distribution"]})
            self.split_from[new] = ids[k]
            ids.insert(k, new)
            made[i] = new
            touch(new)
        elif op == "merge_cases":
            k, d = idx(j["keep"]), idx(j["drop"])
            if k is None or d is None or d + 1 != k:
                return False
            assert cases is not None
            if any(a not in cases[d]["when"] for a in cases[k]["when"]):
                return False
            drop = ids.pop(d)
            self.retired[drop] = (node, cases.pop(d), ids[d], ids[d], eid, ())
            self.retired_now.append(drop)
            touch(drop)
        elif op == "narrow_case":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            when = cases[k]["when"]
            at = len(when) if j["at"] is None else pos(j["at"], len(when))
            if at is None:
                return False
            when.insert(at, j["atom"])
            touch(ids[k])
        elif op == "widen_case":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            if j["atom"] not in cases[k]["when"]:
                return False
            cases[k]["when"].remove(j["atom"])
            touch(ids[k])
        elif op == "set_distribution":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            cases[k]["distribution"] = j["distribution"]
            touch(ids[k])
        elif op == "add_case":
            at = len(ids) if j["at"] is None else pos(j["at"], len(ids))
            if at is None:
                return False
            ensure().insert(at, {"when": j["atoms"], "distribution": j["distribution"]})
            new = f"{eid}.{i}"
            ids.insert(at, new)
            made[i] = new
            touch(new)
        elif op == "remove_case":
            k = idx(j["case"])
            keys = j["drop_keys"]
            if k is None or len(set(keys)) != len(keys):
                return False
            assert cases is not None
            content = cases.pop(k)
            case = ids.pop(k)
            follower = ids[k] if k < len(ids) else None
            for key in keys:
                if key == "outcome_cases" and ch is None and not cases:
                    del skill["outcome_cases"]
                elif ch is not None and key == f"observation_cases.{ch}" and not cases:
                    del skill["observation_cases"][ch]
                elif ch is not None and key == "observation_cases" \
                        and f"observation_cases.{ch}" in keys and not skill.get(
                            "observation_cases"):
                    skill.pop("observation_cases", None)
                else:
                    return False
            self.retired[case] = (node, content, follower, None, eid, tuple(keys))
            self.retired_now.append(case)
            touch(case)
        elif op == "restore_case":
            case = ref(j["id"])
            stone = self.retired.get(case)
            if stone is None or stone[0] != node:
                return False
            follower = stone[2]
            if follower is not None and follower not in ids:
                return False
            at = len(ids) if follower is None else ids.index(follower)
            ensure().insert(at, copy.deepcopy(stone[1]))
            ids.insert(at, case)
            del self.retired[case]
            self.restored.append(case)
            touch(case)
        elif op == "move_case":
            k = idx(j["case"])
            at = pos(j["at"], len(ids) - 1)
            if k is None or at is None:
                return False
            assert cases is not None
            cases.insert(at, cases.pop(k))
            ids.insert(at, ids.pop(k))
            touch(ids[at])
        else:
            raise AssertionError(op)
        return True


def _edit(doc: Dict[str, Any], j: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The document a one-operation patch, as JSON, gives at the origin by the definitions of
    decision 7 (the tracker's); None when it names nothing (an unknown address, an id that is not
    retired) or when the operation's own condition fails (a merge whose `drop` is not directly
    before `keep` or does not hold every atom of `keep`; a `drop_keys` naming a key twice or a
    key the removal does not empty; a position out of range)."""
    tracker = Tracker(doc)
    return tracker.doc if tracker.step([j]) else None


def _t10_accepts(doc: Dict[str, Any], interface: Dict[str, Any]) -> bool:
    """T10's validation (the old side): `check_document`, then `accept`."""
    doc = copy.deepcopy(doc)
    for s in doc["domain"]["skills"]:
        s.pop("depends_on", None)
    if check_document(doc, interface):
        return False
    try:
        accept(doc, T10_STAMP)
    except Exception:  # noqa: BLE001 - any refusal of the IR is T10's verdict
        return False
    return True


def _model(doc: Dict[str, Any]) -> Tuple[Any, Any]:
    return accept(doc, T10_STAMP)


def _origin(base: str) -> P.Lineage:
    return P.open_lineage(C.base_document(base))


def _without_list(doc: Dict[str, Any], node: str) -> Dict[str, Any]:
    doc = copy.deepcopy(doc)
    skill, ch = _where(doc, node)
    if ch is None:
        skill.pop("outcome_cases", None)
    else:
        (skill.get("observation_cases") or {}).pop(ch, None)
        if not skill.get("observation_cases"):
            skill.pop("observation_cases", None)
    return doc


# ── the samples, computed once per base model ───────────────────────────────────────────────
_SAMPLES: Dict[str, Dict[str, Tuple[List[Any], List[Any], int, int]]] = {}


def samples(base: str) -> Dict[str, Tuple[List[Any], List[Any], int, int]]:
    """Per kind: accepted, refused, looked at, candidates."""
    if base not in _SAMPLES:
        lineage = _origin(base)
        out = {}
        for kind in C.LIST_KINDS:
            good, bad, looked = C.sample_operations(lineage, base, kind, *C.sample_budget())
            out[kind] = (good, bad, looked,
                         C.candidate_count(C.candidate_operations(lineage, base, kind)))
        _SAMPLES[base] = out
    return _SAMPLES[base]


# ── the written document (decision 2) ──────────────────────────────────────────────────────
class TestWrittenDocument(unittest.TestCase):

    def test_written_document_is_t9s_written_projection_with_the_placeholders(self) -> None:
        from tests.t9_curves import written
        checked = 0
        for base in C.FULL_BASES:
            with self.subTest(base=base):
                domain, problem = C.base_model(base)
                want = written(domain, problem)
                want["domain"]["model_version"] = "generated.r0"
                want["domain"]["provenance"] = {"source": "generated",
                                                "model_version": "generated.r0"}
                self.assertEqual(_key(P.written_document(domain, problem)), _key(want))
                # and it is the base document itself
                self.assertEqual(_key(P.written_document(domain, problem)),
                                 _key(C.base_document(base)))
                checked += 1
        self.assertEqual(checked, 14)

    def test_written_size_and_free_parameters(self) -> None:
        doc = C.base_document("G8")
        self.assertEqual(P.written_size(doc), (4, 2, 3))
        self.assertEqual(P.free_parameters(doc), 3)
        self.assertEqual(P.written_size(C.base_document("jam")), (15, 13, 6))

    def test_structure_digest_is_decision_2(self) -> None:
        for base in C.FULL_BASES:
            doc = C.base_document(base)
            self.assertEqual(P.structure_digest(doc), _structure(doc))
        doc = C.base_document("G8")
        self.assertEqual(P.structure_digest(doc)[:16], "808c8eb7bcb75314")
        stamped = copy.deepcopy(doc)
        stamped["domain"]["model_version"] = "other.r7"
        stamped["domain"]["provenance"] = {"source": "x"}
        _skill(stamped, "Peek")["provenance"] = {"source": "y"}
        self.assertEqual(P.structure_digest(stamped), P.structure_digest(doc))
        moved = copy.deepcopy(doc)
        cases = _skill(moved, "Nudge")["outcome_cases"]
        cases.reverse()                               # list order is kept
        self.assertNotEqual(P.structure_digest(moved), P.structure_digest(doc))
        prior = copy.deepcopy(doc)
        prior["problem"]["hidden_prior"][0]["p"] = {"parameter": "kappa"}
        self.assertNotEqual(P.structure_digest(prior), P.structure_digest(doc))
        goal = copy.deepcopy(doc)
        goal["problem"]["goal"] = []                  # outside the digest by decision 2
        self.assertEqual(P.structure_digest(goal), P.structure_digest(doc))


# ── item 6: identity (decision 5) ───────────────────────────────────────────────────────────
#: One committed entry of G8, its canonical JSON as a literal (a split of the default case).
PINNED_ENTRY = (
    '{"head":"808c8eb7bcb7531447efb5d4ce50bb9a629146ce4b07404aa4137649b72ce95c",'
    '"id":"18ce9852a161f63e2e2cadfc6e38fc49df8d16cb07dd38b5b7fc40a3390cae02",'
    '"id_map":{"created":["18ce9852a161f63e2e2cadfc6e38fc49df8d16cb07dd38b5b7fc40a3390cae02.0"],'
    '"kept":["Nudge/outcome#0","Nudge/outcome#1","Nudge/observation/chime#0",'
    '"Nudge/observation/chime#1"],"restored":[],"retired":[]},'
    '"operations":[{"atom":{"literal":{"args":["w"],"name":"tusk"},"positive":true},'
    '"case":"Nudge/outcome#1","distribution":{"deterministic":"slid"},"node":"Nudge/outcome",'
    '"op":"split_case"}],'
    '"stamp":{"evidence":"","source":"test","status":"committed","validation":[],'
    '"version":"v1"}}')
G8_SPLIT = P.SplitCase("Nudge/outcome", "Nudge/outcome#1", _lit("tusk", "w"),
                       Deterministic("slid"))


class TestIdentity(unittest.TestCase):

    def test_origin_ids_and_head(self) -> None:
        lineage = _origin("G8")
        self.assertEqual(lineage.ids("Nudge/outcome"), ("Nudge/outcome#0", "Nudge/outcome#1"))
        self.assertEqual(lineage.ids("Nudge/observation/chime"),
                         ("Nudge/observation/chime#0", "Nudge/observation/chime#1"))
        self.assertEqual(lineage.ids("Swap/outcome"), ())
        self.assertEqual(lineage.head, _structure(C.base_document("G8")))
        self.assertEqual(lineage.origin_duplicates, ())

    def test_key_order_does_not_change_ids(self) -> None:
        doc = C.base_document("jam")

        def reverse(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: reverse(value[k]) for k in reversed(list(value))}
            if isinstance(value, list):
                return [reverse(v) for v in value]
            return value
        a, b = P.open_lineage(doc), P.open_lineage(reverse(doc))
        self.assertEqual(a.head, b.head)
        self.assertEqual(a.live, b.live)
        op = P.NarrowCase("ClearJam/outcome", "ClearJam/outcome#0", _lit("open", "door"))
        self.assertEqual(P.apply(a, (op,)).entry, P.apply(b, (op,)).entry)
        self.assertEqual(P.apply(a, (op,)).text, P.apply(b, (op,)).text)

    def test_entry_id_and_created_id_depend_on_head_and_operations_only(self) -> None:
        lineage = _origin("G8")
        applied = P.apply(lineage, (G8_SPLIT,))
        ops_json = [{"op": "split_case", "node": "Nudge/outcome", "case": "Nudge/outcome#1",
                     "atom": {"literal": {"name": "tusk", "args": ["w"]}, "positive": True},
                     "distribution": {"deterministic": "slid"}}]
        want = _entry_id(lineage.head, ops_json)
        self.assertEqual(applied.entry, want)
        self.assertEqual(applied.id_map.created, (want + ".0",))
        # a stamp, a refit or the evidence is not part of it
        refitted = P.record_refit(lineage, P.PatchStamp("refit", "x", evidence="e"))
        self.assertEqual(P.apply(refitted, (G8_SPLIT,)).entry, want)
        c1 = P.commit(lineage, applied, P.PatchStamp("a", "s1", evidence="e1"))
        c2 = P.commit(lineage, applied, P.PatchStamp("b", "s2", evidence="e2"))
        self.assertEqual(c1.head, c2.head)
        self.assertEqual(c1.live, c2.live)
        # another head, the same operations: another id
        other = P.commit(lineage, P.apply(lineage, (P.SetDistribution(
            "Nudge/outcome", "Nudge/outcome#1", Deterministic("slid")),)), STAMP)
        self.assertNotEqual(P.apply(other, (G8_SPLIT,)).entry, want)

    def test_events_table(self) -> None:
        """Decision 5's table, one row per event: what each operation does to ids."""
        lineage = _origin("G8")
        o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
        rows = {
            # event: operation, ids after, created, retired, the element whose history gets it
            "split": (G8_SPLIT, (o0, "new", o1), "new", None, "new"),
            "merge": (P.MergeCases("Nudge/outcome", o1, o0), (o1,), None, o0, o0),
            "narrow": (P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w"), 0), (o0, o1),
                       None, None, o0),
            "widen": (P.WidenCase("Nudge/outcome", o0, _lit("vey", "w", "zel1")), (o0, o1),
                      None, None, o0),
            "set": (P.SetDistribution("Nudge/outcome", o1, Deterministic("slid")), (o0, o1),
                    None, None, o1),
            "add": (P.AddCase("Nudge/outcome", (_lit("tusk", "w"),), Deterministic("slid"), 1),
                    (o0, "new", o1), "new", None, "new"),
            "remove": (P.RemoveCase("Nudge/outcome", o0), (o1,), None, o0, o0),
            "move": (P.MoveCase("Nudge/outcome", o0, 0), (o0, o1), None, None, o0),
        }
        for row, (op, ids, created, retired, history) in rows.items():
            with self.subTest(row=row):
                applied = P.apply(lineage, (op,))
                new = applied.entry + ".0"
                committed = P.commit(lineage, applied, STAMP)
                got = committed.ids("Nudge/outcome")
                self.assertEqual(got, tuple(new if i == "new" else i for i in ids))
                self.assertEqual(dict(committed.history),
                                 {new if history == "new" else history: (applied.entry,)})
                self.assertEqual(applied.id_map.created, (new,) if created else ())
                self.assertEqual(applied.id_map.retired, (retired,) if retired else ())
                self.assertEqual(applied.id_map.restored, ())
                self.assertEqual(applied.id_map.kept, tuple(
                    i for i in (o0, o1, "Nudge/observation/chime#0", "Nudge/observation/chime#1")
                    if i != retired))
        # restore: the retired id comes back, at its logged place
        removed = P.commit(lineage, P.apply(lineage, (rows["remove"][0],)), STAMP)
        restored = P.apply(removed, (P.RestoreCase("Nudge/outcome", o0),))
        self.assertEqual(restored.id_map.restored, (o0,))
        self.assertEqual(P.commit(removed, restored, STAMP).ids("Nudge/outcome"), (o0, o1))
        self.assertEqual(removed.tombstone(o0).followed_by, o1)
        merged = P.commit(lineage, P.apply(lineage, (rows["merge"][0],)), STAMP)
        self.assertEqual(merged.tombstone(o0).merged_into, o1)
        self.assertIsNone(removed.tombstone(o0).merged_into)
        # a split records the case it was split from
        split = P.commit(lineage, P.apply(lineage, (G8_SPLIT,)), STAMP)
        self.assertEqual(split.split_origin(split.ids("Nudge/outcome")[1]), o1)

    def test_local_references(self) -> None:
        lineage = _origin("G8")
        ops = (P.AddCase("Swap/outcome", (), Deterministic("shifted")),
               P.SetDistribution("Nudge/outcome", "Nudge/outcome#1", Deterministic("slid")),
               P.NarrowCase("Nudge/observation/chime", "Nudge/observation/chime#0",
                            _lit("tusk", "w")))
        # Swap has one outcome, so a case list on it is refused by the existing checks
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(lineage, ops)
        self.assertEqual(e.exception.reason, P.EXISTING_CHECK)
        ops = (P.SplitCase("Nudge/outcome", "Nudge/outcome#1", _lit("tusk", "w"),
                           Deterministic("slid")),
               P.SetDistribution("Nudge/outcome", "new:0", Deterministic("took")),
               P.MoveCase("Nudge/outcome", "new:0", 0))
        applied = P.apply(lineage, ops)
        new = applied.entry + ".0"
        self.assertEqual(P.commit(lineage, applied, STAMP).ids("Nudge/outcome"),
                         (new, "Nudge/outcome#0", "Nudge/outcome#1"))
        self.assertEqual(_list(*_where(applied.document(), "Nudge/outcome"))[0],
                         {"when": [{"literal": {"name": "tusk", "args": ["w"]},
                                    "positive": True}],
                          "distribution": {"deterministic": "took"}})
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(lineage, (P.SetDistribution("Nudge/outcome", "new:0",
                                                Deterministic("took")),))
        self.assertEqual((e.exception.reason, e.exception.index), (P.MISSING_ADDRESS, 0))

    def test_json_round_trip_and_pinned_entry(self) -> None:
        lineage = _origin("G8")
        one = P.commit(lineage, P.apply(lineage, (G8_SPLIT,)), P.PatchStamp("v1", "test"))
        self.assertEqual(_key(one.entries[0].to_json()), PINNED_ENTRY)
        self.assertEqual(_entry_id(one.entries[0].head,
                                   json.loads(PINNED_ENTRY)["operations"]),
                         json.loads(PINNED_ENTRY)["id"])
        two = P.commit(one, P.apply(one, (P.RemoveCase("Nudge/observation/chime",
                                                       "Nudge/observation/chime#0"),)), STAMP)
        two = P.record_refit(two, P.PatchStamp("refit-1", "fitter", validation=(("ll", "-3"),)))
        text = json.dumps(P.lineage_to_json(two))
        back = P.lineage_from_json(C.base_document("G8"), json.loads(text))
        self.assertEqual(back, dataclasses.replace(two, stamp=P.LOAD_STAMP))
        self.assertEqual(json.loads(text)["format"], "maaos-t12-patch-log/1")

    def test_log_refusals(self) -> None:
        lineage = _origin("G8")
        one = P.commit(lineage, P.apply(lineage, (G8_SPLIT,)), STAMP)
        data = P.lineage_to_json(one)
        origin = C.base_document("G8")
        cases = {
            "format": (lambda d: d.update(format="other/1"), P.UNKNOWN_FORMAT),
            "operation": (lambda d: d["entries"][0]["operations"][0].update(op="rename_case"),
                          P.UNKNOWN_OPERATION),
            "id": (lambda d: d["entries"][0].update(id="0" * 64), P.LOG_MISMATCH),
            "id_map": (lambda d: d["entries"][0]["id_map"]["kept"].reverse(), P.LOG_MISMATCH),
            "origin": (lambda d: d.update(origin="1" * 64), P.LOG_MISMATCH),
        }
        for name, (spoil, reason) in cases.items():
            with self.subTest(case=name):
                bad = copy.deepcopy(data)
                spoil(bad)
                with self.assertRaises(P.PatchRefused) as e:
                    P.lineage_from_json(origin, bad)
                self.assertEqual(e.exception.reason, reason)

    def test_provisional_id_is_the_committed_id(self) -> None:
        lineage = _origin("jam")
        good, _, _, _ = samples("jam")["split_case"]
        self.assertTrue(good)
        for _, applied in good:
            committed = P.commit(lineage, applied, STAMP)
            self.assertEqual(committed.head, applied.entry)
            self.assertEqual(committed.entries[-1].id, applied.entry)
            self.assertEqual(committed.entries[-1].stamp.status, "committed")

    def test_commit_refuses_a_stale_head_and_a_record_not_from_apply(self) -> None:
        lineage = _origin("G8")
        applied = P.apply(lineage, (G8_SPLIT,))
        moved = P.commit(lineage, applied, STAMP)
        with self.assertRaises(P.PatchRefused) as e:
            P.commit(moved, applied, STAMP)
        self.assertEqual(e.exception.reason, P.STALE_HEAD)
        forged = dataclasses.replace(applied, id_map=dataclasses.replace(
            applied.id_map, created=("x",)))
        with self.assertRaises(P.PatchRefused) as e:
            P.commit(lineage, forged, STAMP)
        self.assertEqual(e.exception.reason, P.LOG_MISMATCH)

    def test_equal_document_different_head(self) -> None:
        """A built pair, and the pairs found in the generated sequences."""
        lineage = _origin("G8")
        split = P.apply(lineage, (G8_SPLIT,))
        one = P.commit(lineage, split, STAMP)
        back = P.commit(one, P.apply(one, split.inverse), STAMP)
        self.assertEqual(back.text, lineage.text)
        self.assertNotEqual(back.head, lineage.head)
        # Gate item 6, last clause: two points of different sequences of entries with equal
        # content have different heads; within a walk and over all sequences of a base.
        within = across = sequences = 0
        for base in C.bases():
            points: Dict[str, Dict[Tuple[str, ...], str]] = {}
            for _, _, walk in [w for w in _sequences() if w[0] == base]:
                sequences += 1
                state = _origin(base)
                path: Tuple[str, ...] = ()
                visited = {state.text: state.head}
                points.setdefault(state.text, {})[path] = state.head
                for entry in walk.entries:
                    state = P.commit(state, P.apply(state, entry.operations), STAMP)
                    path += (state.head,)
                    if state.text in visited:
                        self.assertNotEqual(visited[state.text], state.head)
                        within += 1
                    visited.setdefault(state.text, state.head)
                    points.setdefault(state.text, {})[path] = state.head
                self.assertEqual(state.text, walk.text)
            for by_path in points.values():
                items = sorted(by_path.items())
                for n, (path_a, head_a) in enumerate(items):
                    for path_b, head_b in items[n + 1:]:
                        self.assertNotEqual(head_a, head_b, (base, path_a, path_b))
                        across += 1
        self.assertGreater(sequences, 0)
        self.assertGreater(within, 0)
        _REPORT["sequences"] = sequences
        _REPORT["equal-content pairs within a walk"] = within
        _REPORT["equal-content pairs across the sequences of a base"] = across
        if not C.full_run():
            self.assertEqual((within, across), EQUAL_CONTENT_PAIRS)


# ── item 7: patches (decisions 1, 7) ─────────────────────────────────────────────────────────
class TestPatches(unittest.TestCase):

    def _accepted(self) -> List[Tuple[str, Any, Any]]:
        out = [(b, op, res) for b in C.bases() for k in C.LIST_KINDS
               for op, res in samples(b)[k][0]]
        self.assertTrue(out)
        return out

    def test_result_is_valid_and_its_bytes_are_the_independent_edit(self) -> None:
        for base, op, res in self._accepted():
            with self.subTest(base=base, op=op):
                doc = C.base_document(base)
                want = _edit(doc, P.operation_to_json(op))
                self.assertIsNotNone(want)
                assert want is not None
                self.assertEqual(res.text, _key(want))
                self.assertTrue(_t10_accepts(want, interface_of(*_model(doc))))
                check_graph(build_graph(*_model(want)))

    def test_parents_size_and_structure_by_recount(self) -> None:
        for base, op, res in self._accepted():
            with self.subTest(base=base, op=op):
                doc = C.base_document(base)
                after = json.loads(res.text)
                before_edges, after_edges = (written_edges(_model(doc)[0]),
                                             written_edges(_model(after)[0]))
                self.assertEqual(res.parents_added, after_edges - before_edges)
                self.assertEqual(res.parents_removed, before_edges - after_edges)

                def size(d: Dict[str, Any]) -> Tuple[int, int, int]:
                    lists = [c for s in d["domain"]["skills"]
                             for c in [s.get("outcome_cases") or []]
                             + list((s.get("observation_cases") or {}).values())]
                    effects = sum(len(s.get("effects") or []) + sum(
                        len(o.get("effects") or []) for o in s.get("outcomes") or [])
                        for s in d["domain"]["skills"])
                    return (sum(len(x) for x in lists),
                            sum(len(c["when"]) for x in lists for c in x), effects)
                self.assertEqual(dataclasses.astuple(res.size),
                                 tuple(a - b for a, b in zip(size(after), size(doc))))
                self.assertEqual(res.changes_structure, _structure(after) != _structure(doc))
                self.assertEqual(_without_list(after, op.node), _without_list(doc, op.node))

    def test_rollback_leaves_the_lineage_as_it_was(self) -> None:
        lineage = _origin("wedge")
        frozen = copy.deepcopy(lineage)
        applied = 0
        for _, op, _res in [x for x in self._accepted() if x[0] == "wedge"]:
            res = P.apply(lineage, (op,))
            res.document()["domain"]["skills"].clear()      # a returned copy is not the value
            self.assertEqual(lineage, frozen)
            applied += 1
        self.assertGreater(applied, 0)
        self.assertEqual(lineage.entries, ())
        self.assertEqual(lineage.text, _key(C.base_document("wedge")))

    def test_committed_inverse(self) -> None:
        compared = 0
        for base, op, res in self._accepted():
            with self.subTest(base=base, op=op):
                lineage = _origin(base)
                one = P.commit(lineage, res, STAMP)
                undo = P.apply(one, res.inverse)
                two = P.commit(one, undo, STAMP)
                self.assertEqual(two.text, _key(C.base_document(base)))
                self.assertEqual(build_graph(*_model(two.document())).to_json(),
                                 build_graph(*_model(C.base_document(base))).to_json())
                self.assertEqual(two.live, lineage.live)
                self.assertEqual(len(two.entries), 2)
                self.assertEqual(two.entries[0], one.entries[0])
                self.assertNotEqual(two.head, lineage.head)
                for created in res.id_map.created:
                    self.assertIsNotNone(two.tombstone(created))
                compared += 1
        self.assertGreater(compared, 0)

    def test_restore_after_a_committed_removal(self) -> None:
        """At the origin nothing is retired, so every restore candidate is refused; after each
        accepted removal is committed, the restore candidates are sampled again and every
        accepted one gives the origin's bytes back."""
        restored = 0
        for base in C.bases():
            lineage = _origin(base)
            for op, res in samples(base)["remove_case"][0]:
                one = P.commit(lineage, res, STAMP)
                good, _, _ = C.sample_operations(one, base, "restore_case", 12, 0, 200)
                self.assertEqual([g.id for g, _ in good], [op.case], (base, op))
                for _, back in good:
                    self.assertEqual(back.text, _key(C.base_document(base)))
                    restored += 1
        self.assertGreater(restored, 0)
        _REPORT["restores after a removal"] = restored

    def test_the_graph_is_the_same_whatever_the_log(self) -> None:
        lineage = _origin("G8")
        a = P.commit(lineage, P.apply(lineage, (G8_SPLIT,)), STAMP)
        b = P.commit(lineage, P.apply(lineage, (P.AddCase(
            "Nudge/outcome", (_lit("tusk", "w"),), Deterministic("slid"), 1),)), STAMP)
        self.assertEqual(a.text, b.text)
        self.assertNotEqual(a.head, b.head)
        self.assertEqual(build_graph(*_model(a.document())).to_json(),
                         build_graph(*_model(b.document())).to_json())


# ── the nine operations, one built accepted example and its inverse each ────────────────────
G8_OUT = [{"when": [{"literal": {"name": "vey", "args": ["w", "zel1"]}, "positive": True}],
           "distribution": {"bernoulli": {"p": {"parameter": "kappa"}, "then": "slid",
                                          "else": "took"}}},
          {"when": [], "distribution": {"deterministic": "took"}}]
TUSK = {"literal": {"name": "tusk", "args": ["w"]}, "positive": True}
VEY = G8_OUT[0]["when"][0]


class TestNineKinds(unittest.TestCase):

    def _check(self, lineage: P.Lineage, op: Any, node: str, listed: Any, inverse: Any,
               origin: str) -> P.Applied:
        applied = P.apply(lineage, (op,))
        skill, ch = _where(applied.document(), node)
        self.assertEqual(_list(skill, ch), listed)
        self.assertEqual(applied.inverse, inverse)
        one = P.commit(lineage, applied, STAMP)
        back = P.apply(one, applied.inverse)
        self.assertEqual(back.text, origin)
        return applied

    def test_split_case(self) -> None:
        lineage = _origin("G8")
        new = P.apply(lineage, (G8_SPLIT,)).entry + ".0"
        self._check(lineage, G8_SPLIT, "Nudge/outcome",
                    [G8_OUT[0], {"when": [TUSK], "distribution": {"deterministic": "slid"}},
                     G8_OUT[1]],
                    (P.MergeCases("Nudge/outcome", "Nudge/outcome#1", new),), lineage.text)

    def test_merge_cases(self) -> None:
        lineage = _origin("G8")
        op = P.MergeCases("Nudge/outcome", "Nudge/outcome#1", "Nudge/outcome#0")
        self._check(lineage, op, "Nudge/outcome", [G8_OUT[1]],
                    (P.RestoreCase("Nudge/outcome", "Nudge/outcome#0"),), lineage.text)

    def test_narrow_case(self) -> None:
        lineage = _origin("G8")
        op = P.NarrowCase("Nudge/outcome", "Nudge/outcome#0", _lit("tusk", "w"), 0)
        self._check(lineage, op, "Nudge/outcome",
                    [{"when": [TUSK, VEY], "distribution": G8_OUT[0]["distribution"]},
                     G8_OUT[1]],
                    (P.WidenCase("Nudge/outcome", "Nudge/outcome#0", _lit("tusk", "w")),),
                    lineage.text)

    def test_widen_case(self) -> None:
        lineage = _origin("G8")
        op = P.WidenCase("Nudge/outcome", "Nudge/outcome#0", _lit("vey", "w", "zel1"))
        applied = self._check(
            lineage, op, "Nudge/outcome",
            [{"when": [], "distribution": G8_OUT[0]["distribution"]}, G8_OUT[1]],
            (P.NarrowCase("Nudge/outcome", "Nudge/outcome#0", _lit("vey", "w", "zel1"), 0),),
            lineage.text)
        # the result is valid and reported: the default case is now shadowed
        self.assertEqual(applied.inactive, (("Nudge/outcome", "Nudge/outcome#1", "shadowed"),))

    def test_set_distribution(self) -> None:
        lineage = _origin("G8")
        op = P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                               Bernoulli("zeta", "took", "slid"))
        self._check(lineage, op, "Nudge/outcome",
                    [G8_OUT[0], {"when": [], "distribution": {"bernoulli": {
                        "p": {"parameter": "zeta"}, "then": "took", "else": "slid"}}}],
                    (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                       Deterministic("took")),), lineage.text)

    def test_add_case_into_an_absent_list(self) -> None:
        lineage = _origin("G8")
        op = P.AddCase("Swap/observation/chime", (), Deterministic("quiet"))
        applied = P.apply(lineage, (op,))
        self._check(lineage, op, "Swap/observation/chime",
                    [{"when": [], "distribution": {"deterministic": "quiet"}}],
                    (P.RemoveCase("Swap/observation/chime", applied.entry + ".0",
                                  ("observation_cases.chime", "observation_cases")),),
                    lineage.text)

    def test_remove_case(self) -> None:
        lineage = _origin("G8")
        op = P.RemoveCase("Nudge/observation/chime", "Nudge/observation/chime#0")
        self._check(lineage, op, "Nudge/observation/chime",
                    [{"when": [], "distribution": {"deterministic": "blip"}}],
                    (P.RestoreCase("Nudge/observation/chime", "Nudge/observation/chime#0"),),
                    lineage.text)

    def test_restore_case(self) -> None:
        lineage = _origin("G8")
        node = "Nudge/observation/chime"
        removed = P.commit(lineage, P.apply(lineage, (
            P.RemoveCase(node, f"{node}#0"),)), STAMP)
        self._check(removed, P.RestoreCase(node, f"{node}#0"), node,
                    _list(*_where(lineage.document(), node)),
                    (P.RemoveCase(node, f"{node}#0"),), removed.text)
        # emptied and dropped, then restored: the keys come back and the inverse drops them
        both = P.commit(lineage, P.apply(lineage, (
            P.RemoveCase(node, f"{node}#0"),
            P.RemoveCase(node, f"{node}#1", ("observation_cases.chime", "observation_cases")))),
            STAMP)
        self.assertNotIn("observation_cases", _skill(both.document(), "Nudge"))
        last = P.apply(both, (P.RestoreCase(node, f"{node}#1"),))
        self.assertEqual(last.inverse, (P.RemoveCase(node, f"{node}#1", (
            "observation_cases.chime", "observation_cases")),))
        # a merged case restored stands before the case it was merged into: inverse is a merge
        merged = P.commit(lineage, P.apply(lineage, (
            P.MergeCases("Nudge/outcome", "Nudge/outcome#1", "Nudge/outcome#0"),)), STAMP)
        self.assertEqual(P.apply(merged, (P.RestoreCase("Nudge/outcome", "Nudge/outcome#0"),))
                         .inverse,
                         (P.MergeCases("Nudge/outcome", "Nudge/outcome#1", "Nudge/outcome#0"),))

    def test_move_case(self) -> None:
        lineage = _origin("G1")
        coax = _list(*_where(lineage.document(), "Coax/outcome"))
        assert coax is not None
        op = P.MoveCase("Coax/outcome", "Coax/outcome#1", 0)
        self._check(lineage, op, "Coax/outcome", [coax[1], coax[0], coax[2]],
                    (P.MoveCase("Coax/outcome", "Coax/outcome#1", 1),), lineage.text)


# ── item 8: typed refusals (decision 7) ─────────────────────────────────────────────────────
def _jam_declared() -> Dict[str, Any]:
    """jam with ClearJam (the fourth skill) declaring exactly what it writes."""
    doc = C.base_document("jam")
    _skill(doc, "ClearJam")["depends_on"] = [
        {"name": "at", "args": ["agent", "place"]}, {"name": "handle", "args": ["place"]},
        {"name": "open", "args": ["door"]}, {"name": "jammed", "args": ["door"]}]
    return doc


class TestRefusals(unittest.TestCase):

    def _refused(self, lineage: P.Lineage, ops: Tuple[Any, ...], reason: str,
                 index: Optional[int]) -> None:
        frozen = copy.deepcopy(lineage)
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(lineage, ops)
        self.assertEqual((e.exception.reason, e.exception.index), (reason, index),
                         str(e.exception))
        self.assertEqual(lineage, frozen)

    def test_one_built_example_per_class(self) -> None:
        g8 = _origin("G8")
        o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
        rows = [
            ((P.SetDistribution("Nudge/outcome", "Nudge/outcome#9", Deterministic("took")),),
             P.MISSING_ADDRESS, 0),
            ((P.SetDistribution("Swap/outcome", o0, Deterministic("took")),),
             P.MISSING_ADDRESS, 0),
            ((P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "zel1")),), P.BAD_ATOM, 0),
            ((P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w", "w")),), P.BAD_ATOM, 0),
            ((P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "r")),), P.BAD_ATOM, 0),
            ((P.NarrowCase("Nudge/outcome", o0, ParameterEquals("w", "zel1")),),
             P.BAD_ATOM, 0),
            ((P.NarrowCase("Nudge/outcome", o0, _lit("gone", "w")),), P.UNKNOWN_NAME, 0),
            ((P.SetDistribution("Nudge/outcome", o0, Deterministic("lost")),),
             P.UNKNOWN_NAME, 0),
            ((P.SetDistribution("Nudge/outcome", o0, Bernoulli("omega", "slid", "took")),),
             P.UNKNOWN_NAME, 0),
            ((P.AddCase("Nudge/observation/ping", (), Deterministic("blip")),),
             P.MISSING_ADDRESS, 0),
            ((P.SetDistribution("Nudge/observation/chime", "Nudge/observation/chime#1",
                                Deterministic("ring")),), P.UNKNOWN_NAME, 0),
            ((P.NarrowCase("Nudge/outcome", o0, _lit("vey", "w", "zel1")),), P.DUPLICATE, 0),
            ((P.SplitCase("Nudge/outcome", o0, _lit("vey", "w", "zel1"),
                          Deterministic("took")),), P.DUPLICATE, 0),
            ((P.AddCase("Nudge/outcome", (_lit("tusk", "w"), _lit("tusk", "w")),
                        Deterministic("took"), 0),), P.DUPLICATE, 0),
            ((P.NarrowCase("Nudge/outcome", o1, _lit("tusk", "w")),),
             P.LAST_CASE_CONDITIONAL, 0),
            ((P.MergeCases("Nudge/outcome", o0, o1),), P.MERGE_CONDITION, 0),
            ((P.SetDistribution("Nudge/outcome", o0, Deterministic("took")),
              P.MergeCases("Nudge/outcome", o0, o0)), P.MERGE_CONDITION, 1),
            ((P.RestoreCase("Nudge/outcome", o0),), P.NOT_RETIRED, 0),
            ((P.RemoveCase("Nudge/outcome", o0, ("outcome_cases",)),), P.DROP_KEYS, 0),
            ((P.RemoveCase("Nudge/outcome", o0, ("observation_cases",)),), P.DROP_KEYS, 0),
            ((P.RemoveCase("Nudge/outcome", o0),
              P.RemoveCase("Nudge/outcome", o1)), P.EXISTING_CHECK, None),
            ((P.AddCase("Swap/outcome", (), Deterministic("shifted")),),
             P.EXISTING_CHECK, None),
            ((P.NarrowCase("Nudge/outcome", o0, _lit("rask", "*")),), P.EXISTING_CHECK, None),
            # a probability constant: T10's generation rule G3 refuses it, `accept` does not
            ((P.SetDistribution("Nudge/outcome", o0, Bernoulli(Fraction(1, 2), "slid",
                                                               "took")),),
             P.EXISTING_CHECK, None),
        ]
        for ops, reason, index in rows:
            with self.subTest(ops=ops):
                self._refused(g8, ops, reason, index)
        # an unknown operation name
        with self.assertRaises(P.PatchRefused) as e:
            P.operation_from_json({"op": "rename_case", "node": "x"})
        self.assertEqual(e.exception.reason, P.UNKNOWN_OPERATION)
        # a merge whose `keep` holds an atom `drop` lacks
        split = P.commit(g8, P.apply(g8, (G8_SPLIT,)), STAMP)
        self._refused(split, (P.MergeCases("Nudge/outcome", split.ids("Nudge/outcome")[1],
                                           o0),), P.MERGE_CONDITION, 0)
        # a restore whose follower is retired names a case that is not live
        gone = P.commit(g8, P.apply(g8, (P.RemoveCase("Nudge/outcome", o0),)), STAMP)
        gone = P.commit(gone, P.apply(gone, (P.AddCase("Nudge/outcome", (),
                                                       Deterministic("slid")),
                                             P.RemoveCase("Nudge/outcome", o1))), STAMP)
        self._refused(gone, (P.RestoreCase("Nudge/outcome", o0),), P.MISSING_ADDRESS, 0)
        # a retired id is not an address of a live case
        self._refused(gone, (P.SetDistribution("Nudge/outcome", o0, Deterministic("took")),),
                      P.MISSING_ADDRESS, 0)

    def test_the_last_case_rule_reads_the_final_document(self) -> None:
        g8 = _origin("G8")
        ops = (P.NarrowCase("Nudge/outcome", "Nudge/outcome#1", _lit("tusk", "w")),
               P.AddCase("Nudge/outcome", (), Deterministic("took")))
        self.assertEqual(P.apply(g8, ops).size, P.SizeChange(1, 1, 0))

    def test_interface_change(self) -> None:
        g8 = _origin("G8")
        forged = dataclasses.replace(g8, interface_text=g8.interface_text.replace(
            '"Peek"', '"Look"'))
        self.assertNotEqual(forged.interface_text, g8.interface_text)
        self._refused(forged, (G8_SPLIT,), P.INTERFACE_CHANGE, None)

    def test_coverage_refusals_on_a_skill_that_is_not_the_first(self) -> None:
        declared = P.open_lineage(_jam_declared())
        self.assertEqual(declared.document()["domain"]["skills"][3]["name"], "ClearJam")
        rows = [
            # an observable static atom
            (P.NarrowCase("ClearJam/outcome", "ClearJam/outcome#0", _lit("handle", "goal")),
             "handle(goal)"),
            # in a case of the second channel
            (P.NarrowCase("ClearJam/observation/rattle", "ClearJam/observation/rattle#0",
                          _lit("at", "agent", "goal")), "at(agent,goal)"),
            (P.AddCase("ClearJam/observation/rattle", (_lit("open", "*", positive=False),),
                       Deterministic("none"), 0), None),
        ]
        built = 0
        for op, name in rows:
            with self.subTest(op=op):
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(declared, (op,))
                if name is None:       # a wildcard in a case: `check_document` refuses it
                    self.assertEqual((e.exception.reason, e.exception.index),
                                     (P.EXISTING_CHECK, None))
                    self.assertIn("wildcard not allowed here", e.exception.message)
                else:
                    self.assertEqual((e.exception.reason, e.exception.index),
                                     (P.UNDECLARED_DEPENDENCY, 0))
                    self.assertIn(name, e.exception.message)
                    self.assertIn("ClearJam", e.exception.message)
                built += 1
        # covered atoms pass; the same narrow without a declaration passes
        P.apply(declared, (P.NarrowCase("ClearJam/observation/rattle",
                                        "ClearJam/observation/rattle#0", _lit("open", "door")),))
        P.apply(_origin("jam"), (rows[0][0],))
        # a malformed declaration is refused by T12's form rule
        bad = _jam_declared()
        lineage = P.open_lineage(bad)
        forged = dataclasses.replace(lineage, text=lineage.text.replace(
            '"depends_on":[{"args":["agent","place"],"name":"at"}',
            '"depends_on":[{"args":["agent","place"],"name":"at","sign":1}'))
        self.assertNotEqual(forged.text, lineage.text)
        self._refused(forged, (P.SetDistribution("ClearJam/outcome", "ClearJam/outcome#1",
                                                 Deterministic("freed")),),
                      P.BAD_DEPENDENCY_FORM, None)
        _REPORT["built documents with depends_on"] = built + 2

    def test_t10_refuses_implies_t12_refuses_on_every_sample(self) -> None:
        """Every sampled candidate (none carries `depends_on`): T10's verdict on the document
        the operation would give (`_edit`) implies T12's, and when T12 refuses alone the
        reason is its duplicate rule. Counted per reason."""
        reasons: collections.Counter = collections.Counter()
        alone: collections.Counter = collections.Counter()
        undefined: collections.Counter = collections.Counter()
        looked = at_accept = 0
        for base in C.bases():
            doc = C.base_document(base)
            interface = interface_of(*_model(doc))
            for kind in C.LIST_KINDS:
                good, bad, _, _ = samples(base)[kind]
                for op, _res in good:
                    want = _edit(doc, P.operation_to_json(op))
                    self.assertTrue(want is not None and _t10_accepts(want, interface), op)
                    looked += 1
                for op, err in bad:
                    reasons[err.reason] += 1
                    want = _edit(doc, P.operation_to_json(op))
                    looked += 1
                    if want is None:
                        undefined[err.reason] += 1
                    elif _t10_accepts(want, interface):
                        alone[err.reason] += 1
                    elif err.reason == P.EXISTING_CHECK and not check_document(want, interface):
                        at_accept += 1          # refused by `accept`, not by `check_document`
        self.assertGreater(looked, 0)
        self.assertEqual(set(alone) - {P.DUPLICATE}, set(), alone)
        self.assertEqual(set(undefined) - {P.MERGE_CONDITION, P.NOT_RETIRED, P.DROP_KEYS,
                                           P.MISSING_ADDRESS}, set(), undefined)
        _REPORT["refusals per reason"] = dict(sorted(reasons.items()))
        _REPORT["refused by T12 alone"] = dict(alone)
        _REPORT["refused with no document"] = dict(undefined)
        _REPORT["existing_check refusals made by accept"] = at_accept

    def test_counts_per_base_and_kind(self) -> None:
        table = []
        for base in C.bases():
            for kind in C.LIST_KINDS:
                good, bad, looked, total = samples(base)[kind]
                table.append((base, kind, total, looked, len(good), len(bad),
                              dict(collections.Counter(e.reason for _, e in bad))))
                if kind != "restore_case":
                    self.assertGreater(len(good), 0, (base, kind))
                else:          # nothing is retired at the origin
                    self.assertEqual(len(good), 0)
        self.assertTrue(table)
        _REPORT["per base and kind"] = table


# ── item 9: atomicity ──────────────────────────────────────────────────────────────────────
class TestAtomicity(unittest.TestCase):

    def test_a_failing_operation_at_each_position(self) -> None:
        g8 = _origin("G8")
        frozen = copy.deepcopy(g8)
        good = [G8_SPLIT,
                P.SetDistribution("Nudge/outcome", "Nudge/outcome#0", Deterministic("slid")),
                P.MoveCase("Nudge/observation/chime", "Nudge/observation/chime#0", 0)]
        fail = P.SetDistribution("Nudge/outcome", "Nudge/outcome#9", Deterministic("slid"))
        for position in range(len(good) + 1):
            with self.subTest(position=position):
                ops = tuple(good[:position]) + (fail,) + tuple(good[position:])
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, ops)
                self.assertEqual(e.exception.index, position)
                self.assertEqual(g8, frozen)
        self.assertEqual(P.apply(g8, tuple(good)).size.cases, 1)


# ── item 10: provenance (decision 8) ────────────────────────────────────────────────────────
class TestProvenance(unittest.TestCase):

    def test_history_stamps_refits_and_sites(self) -> None:
        g8 = _origin("G8")
        a = P.apply(g8, (G8_SPLIT,))
        one = P.commit(g8, a, P.PatchStamp("r1", "repair", evidence="trace-3",
                                           validation=(("held_out_ll", "-12/5"),)))
        new = a.entry + ".0"
        b = P.apply(one, (P.SetDistribution("Nudge/outcome", new, Deterministic("took")),
                          P.SetDistribution("Nudge/outcome", "Nudge/outcome#0",
                                            Deterministic("took"))))
        two = P.commit(one, b, P.PatchStamp("r2", "repair"))
        self.assertEqual(two.history_of(new), (a.entry, b.entry))
        self.assertEqual(two.history_of("Nudge/outcome#0"), (b.entry,))
        self.assertEqual(two.history_of("Nudge/outcome#1"), ())
        self.assertEqual(two.entries[0].stamp,
                         P.PatchStamp("r1", "repair", "committed", "trace-3",
                                      (("held_out_ll", "-12/5"),)))
        refit = P.record_refit(two, P.PatchStamp("fit-1", "fitter"))
        self.assertEqual(refit.head, two.head)
        self.assertEqual(refit.refits[0].head, two.head)
        self.assertEqual(refit.text, two.text)
        from pomdp.fit import Site
        self.assertEqual(P.site_of(two, new), Site("outcome", "Nudge", "", 1))
        self.assertEqual(P.site_of(two, "Nudge/observation/chime#1"),
                         Site("observation", "Nudge", "chime", 1))
        self.assertEqual(P.case_at(two, Site("outcome", "Nudge", "", 2)), "Nudge/outcome#1")
        with self.assertRaises(P.PatchRefused):
            P.site_of(two, "Nudge/outcome#7")
        for case in (3, -1):
            with self.assertRaises(P.PatchRefused) as e:
                P.case_at(two, Site("outcome", "Nudge", "", case))
            self.assertEqual(e.exception.reason, P.MISSING_ADDRESS)
        with self.assertRaises(P.PatchRefused):
            P.case_at(two, Site("hidden_prior", "", "", 0))


# ── meaning on the results of accepted operations (Addendum 2) ──────────────────────────────
class TestMeaning(unittest.TestCase):

    def test_meaning_and_tables_after_accepted_operations(self) -> None:
        pairs: Dict[str, int] = {}
        largest = 0
        status: collections.Counter = collections.Counter()
        for base in C.bases():
            count = (500 if base in C.DOORS else 100) if C.full_run() else 20
            tables = (50 if base in C.DOORS else 10) if C.full_run() else 3
            lineage = _origin(base)
            done = C.mixed_operations(lineage, base, count, C.sample_budget()[2])
            self.assertEqual(len(done), count, base)
            pairs[base] = 0
            for n, (op, res) in enumerate(done):
                with self.subTest(base=base, op=op):
                    domain, problem = _model(res.document())
                    pairs[base] += C.compare_meaning(domain, problem)
                    if n < tables:
                        largest = max(largest, C.compare_tables(domain, problem))
                    graph, g = C.grounded(C.stand_in_domain(domain), problem)
                    states = C.reference_closure(C.stand_in_domain(domain), problem)
                    for node, cases in res.statuses:
                        if not cases:
                            continue
                        for _, s in cases:
                            status[s] += 1
                        for a in case_activity(graph, g, node, states):
                            status[f"activity:{a}"] += 1
        self.assertTrue(pairs)
        _REPORT["meaning pairs per base"] = pairs
        _REPORT["largest compiled table states"] = largest
        _REPORT["statuses of touched nodes"] = dict(sorted(status.items()))


# ── round two: built cases of the defects found by the review, and what was untested ────────
def _doubled() -> Dict[str, Any]:
    """G8 with `Nudge/outcome#0` holding `vey(w,zel1)` twice and `tusk(w)` between (decision 5
    allows an origin duplicate)."""
    doc = C.base_document("G8")
    case = _skill(doc, "Nudge")["outcome_cases"][0]
    case["when"] = [VEY, TUSK, VEY]
    return doc


def _commit_all(lineage: P.Lineage, *patches: Tuple[Any, ...]) -> P.Lineage:
    for ops in patches:
        lineage = P.commit(lineage, P.apply(lineage, ops), STAMP)
    return lineage


class TestRestoreOfAMergedCase(unittest.TestCase):
    """A1: the inverse of a restore is a merge only when the whole merge condition holds after
    the restore; every inverse is accepted at the head its patch's commit gives."""

    def _inverse_gives_back(self, lineage: P.Lineage, op: Any) -> Any:
        applied = P.apply(lineage, (op,))
        one = P.commit(lineage, applied, STAMP)
        back = P.apply(one, applied.inverse)
        self.assertEqual(back.text, lineage.text)
        self.assertEqual(P.commit(one, back, STAMP).live, lineage.live)
        return applied.inverse

    def test_g8_kept_case_narrowed_since(self) -> None:
        o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
        lineage = _commit_all(_origin("G8"),
                              (P.MergeCases("Nudge/outcome", o1, o0),),
                              (P.AddCase("Nudge/outcome", (), Deterministic("took")),),
                              (P.NarrowCase("Nudge/outcome", o1, _lit("tusk", "w")),))
        inverse = self._inverse_gives_back(lineage, P.RestoreCase("Nudge/outcome", o0))
        self.assertEqual(inverse, (P.RemoveCase("Nudge/outcome", o0),))

    def test_jam_both_ways(self) -> None:
        node = "Goto/outcome"
        c1, c2 = f"{node}#1", f"{node}#2"
        merged = _commit_all(_origin("jam"), (P.MergeCases(node, c2, c1),),
                             (P.AddCase(node, (), Deterministic("arrived")),))
        # the kept case narrowed by an atom the restored case does not hold (the sign differs)
        apart = _commit_all(merged, (P.NarrowCase(node, c2, _lit("at", "agent", "goal")),))
        self.assertEqual(self._inverse_gives_back(apart, P.RestoreCase(node, c1)),
                         (P.RemoveCase(node, c1),))
        # narrowed by an atom the restored case holds: the merge condition holds, a merge
        held = _commit_all(merged, (P.NarrowCase(node, c2, ParameterEquals("agent", "B")),))
        self.assertEqual(self._inverse_gives_back(held, P.RestoreCase(node, c1)),
                         (P.MergeCases(node, c2, c1),))


class TestOriginDuplicates(unittest.TestCase):
    """A2: the duplicate rule reads the atom an operation adds."""

    def test_doubled_atom_at_the_origin(self) -> None:
        lineage = P.open_lineage(_doubled())
        self.assertEqual(lineage.origin_duplicates, (
            'Nudge: Nudge/outcome#0 holds {"literal":{"args":["w","zel1"],"name":"vey"},'
            '"positive":true} twice',))
        o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
        rhey = _lit("vey", "w", "zel1", positive=False)
        accepted = [
            (P.NarrowCase("Nudge/outcome", o0, rhey, 1),),
            (P.SplitCase("Nudge/outcome", o0, rhey, Deterministic("took")),),
            (P.WidenCase("Nudge/outcome", o0, _lit("tusk", "w")),),
            (P.SetDistribution("Nudge/outcome", o0, Deterministic("took")),),
            (P.RemoveCase("Nudge/outcome", o0),),
            (P.AddCase("Nudge/outcome", (), Deterministic("took")),
             P.MoveCase("Nudge/outcome", o0, 1)),
        ]
        for ops in accepted:
            with self.subTest(ops=ops):
                applied = P.apply(lineage, ops)
                one = P.commit(lineage, applied, STAMP)
                self.assertEqual(P.apply(one, applied.inverse).text, lineage.text)
        split = P.apply(lineage, accepted[1])
        self.assertEqual(_list(*_where(split.document(), "Nudge/outcome"))[0]["when"],
                         [VEY, TUSK, VEY, rhey.canonical()])
        removed = _commit_all(lineage, (P.RemoveCase("Nudge/outcome", o0),))
        self.assertEqual(P.apply(removed, (P.RestoreCase("Nudge/outcome", o0),)).text,
                         lineage.text)
        for ops in [(P.WidenCase("Nudge/outcome", o0, _lit("vey", "w", "zel1")),),
                    (P.NarrowCase("Nudge/outcome", o0, _lit("vey", "w", "zel1")),),
                    (P.SplitCase("Nudge/outcome", o0, _lit("tusk", "w"),
                                 Deterministic("took")),)]:
            with self.subTest(ops=ops):
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(lineage, ops)
                self.assertEqual((e.exception.reason, e.exception.index), (P.DUPLICATE, 0))
        self.assertEqual(P.apply(lineage, (P.MoveCase("Nudge/outcome", o1, 1),)).text,
                         lineage.text)


class TestCallerValues(unittest.TestCase):
    """A3: a committed entry cannot be rewritten through a list the caller still holds; a
    forged record is refused or gives exactly the honest result."""

    def test_lists_held_by_the_caller(self) -> None:
        lineage = _origin("G8")
        atoms = [_lit("tusk", "w")]
        keys = ["observation_cases.chime", "observation_cases"]
        validation = [["held_out", "-1"]]
        add = P.AddCase("Nudge/outcome", atoms, Deterministic("slid"), 1)  # type: ignore[arg-type]
        removes = (P.RemoveCase("Swap/observation/chime", "new:0", keys),  # type: ignore[arg-type]
                   )
        one = _commit_all(lineage, (add,))
        stamp = P.PatchStamp("v", "s", validation=validation)  # type: ignore[arg-type]
        added = P.apply(one, (P.AddCase("Swap/observation/chime", (), Deterministic("blip")),)
                        + removes)
        two = P.commit(one, added, stamp)
        saved = json.dumps(P.lineage_to_json(two))
        atoms.append(_lit("vey", "w", "zel1"))
        keys.reverse()
        validation[0][1] = "0"
        validation.append(["x", "y"])
        self.assertEqual(json.dumps(P.lineage_to_json(two)), saved)
        for entry in two.entries:
            self.assertEqual(entry.id, _entry_id(
                entry.head, [P.operation_to_json(op) for op in entry.operations]))
        self.assertEqual(P.lineage_from_json(C.base_document("G8"), json.loads(saved)), two)

    def test_a_forged_record(self) -> None:
        lineage = _origin("G8")
        applied = P.apply(lineage, (G8_SPLIT,))
        honest = P.commit(lineage, applied, STAMP)
        other = _commit_all(lineage, (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                        Deterministic("slid")),))
        forged_next = dataclasses.replace(applied, _next=other)
        self.assertEqual(P.commit(lineage, forged_next, STAMP), honest)
        for forged in (dataclasses.replace(applied, id_map=dataclasses.replace(
                           applied.id_map, kept=())),
                       dataclasses.replace(applied, text=lineage.text),
                       dataclasses.replace(applied, inverse=())):
            with self.assertRaises(P.PatchRefused) as e:
                P.commit(lineage, forged, STAMP)
            self.assertEqual(e.exception.reason, P.LOG_MISMATCH)


#: A4: the stored documents refused at open, by the rule `_open_kind` (24 whose rewards are
#: not written as the interface's text, 2 canonical artifacts, 1 with a parameter value).
STORED_REFUSED = {"rewards": 24, "canonical-only skill keys": 2, "parameter value": 1}


def _open_kind(doc: Dict[str, Any]) -> str:
    if any(k in s for s in doc["domain"]["skills"] for k in
           ("cost", "dependencies", "observations", "predicted_world_effects", "provenance")):
        return "canonical-only skill keys"
    if any("value" in q for q in doc["domain"].get("parameters", []) or []):
        return "parameter value"
    return "rewards"


class TestOpening(unittest.TestCase):
    """A4: an origin passes the final checks against its own interface, so every lineage that
    opens accepts the empty patch."""

    def test_stored_documents(self) -> None:
        refused: collections.Counter = collections.Counter()
        opened = 0
        for name, doc in C.stored_documents():
            with self.subTest(document=name):
                try:
                    lineage = P.open_lineage(doc)
                except P.PatchRefused as e:
                    self.assertEqual((e.reason, e.index), (P.EXISTING_CHECK, None))
                    refused[_open_kind(doc)] += 1
                    if _open_kind(doc) == "rewards":
                        self.assertIn("problem.rewards differs from the INTERFACE", e.message)
                    lineage = P.open_lineage(P.written_document(*accept(doc, T10_STAMP)))
                    self.assertEqual(P.apply(lineage, ()).text, lineage.text)
                    continue
                self.assertEqual(P.apply(lineage, ()).text, lineage.text)
                opened += 1
        self.assertEqual(dict(refused), STORED_REFUSED)
        self.assertEqual(opened, 983)

    def test_base_models_accept_the_empty_patch(self) -> None:
        for base in C.FULL_BASES:
            lineage = _origin(base)
            empty = P.apply(lineage, ())
            self.assertEqual(empty.text, lineage.text)
            self.assertEqual(empty.entry, _entry_id(lineage.head, []))
            one = P.commit(lineage, empty, STAMP)        # chosen: the head moves
            self.assertNotEqual(one.head, lineage.head)
            self.assertEqual(one.live, lineage.live)

    def test_an_origin_that_does_not_cover(self) -> None:
        doc = _jam_declared()
        _skill(doc, "ClearJam")["depends_on"].pop()      # jammed(door) no longer declared
        with self.assertRaises(P.PatchRefused) as e:
            P.open_lineage(doc)
        self.assertEqual((e.exception.reason, e.exception.index), (P.UNDECLARED_DEPENDENCY, None))
        self.assertIn("jammed(door)", e.exception.message)
        # a well-formed declaration of an undeclared predicate: only `accept` refuses it (the
        # existing checks read the copy without `depends_on`); this reaches the `accept` step
        unknown = _jam_declared()
        _skill(unknown, "ClearJam")["depends_on"].append({"name": "nosuch", "args": ["door"]})
        with self.assertRaises(P.PatchRefused) as e:
            P.open_lineage(unknown)
        self.assertEqual((e.exception.reason, e.exception.index, e.exception.message),
                         (P.EXISTING_CHECK, None,
                          "ValueError: ClearJam depends_on: undeclared predicate nosuch"))
        bad = _jam_declared()
        _skill(bad, "ClearJam")["depends_on"][0]["sign"] = 1
        with self.assertRaises(P.PatchRefused) as e:
            P.open_lineage(bad)
        self.assertEqual(e.exception.reason, P.BAD_DEPENDENCY_FORM)


class TestMalformedLogs(unittest.TestCase):
    """A5: every malformed log is refused with `PatchRefused`."""

    def test_one_case_each(self) -> None:
        lineage = _commit_all(_origin("G8"), (G8_SPLIT,))
        lineage = P.record_refit(lineage, P.PatchStamp("r", "fit"))
        data = P.lineage_to_json(lineage)
        origin = C.base_document("G8")
        op = lambda d: d["entries"][0]["operations"][0]          # noqa: E731
        cases = {
            "no entries": (lambda d: d.pop("entries"), P.LOG_MISMATCH),
            "entries not a list": (lambda d: d.update(entries={}), P.LOG_MISMATCH),
            "unknown key in the log": (lambda d: d.update(note="x"), P.LOG_MISMATCH),
            "no format": (lambda d: d.pop("format"), P.UNKNOWN_FORMAT),
            "the log not an object": (lambda d: d.clear(), P.UNKNOWN_FORMAT),
            "unknown key in an entry": (lambda d: d["entries"][0].update(x=1), P.LOG_MISMATCH),
            "unknown key in a stamp": (lambda d: d["entries"][0]["stamp"].update(x=1),
                                       P.LOG_MISMATCH),
            "validation not pairs": (lambda d: d["entries"][0]["stamp"].update(
                validation=[["a"]]), P.LOG_MISMATCH),
            "an operation without a field": (lambda d: op(d).pop("distribution"),
                                             P.LOG_MISMATCH),
            "an operation with an unknown field": (lambda d: op(d).update(extra=1),
                                                   P.LOG_MISMATCH),
            "an atom without positive": (lambda d: op(d)["atom"].pop("positive"),
                                         P.LOG_MISMATCH),
            "a bernoulli without p": (lambda d: op(d).update(distribution={"bernoulli": {
                "then": "slid", "else": "took"}}), P.LOG_MISMATCH),
            "operations not a list": (lambda d: d["entries"][0].update(operations={}),
                                      P.LOG_MISMATCH),
            "a refit at an unknown head": (lambda d: d["refits"][0].update(head="0" * 64),
                                           P.LOG_MISMATCH),
            "a refit without a stamp": (lambda d: d["refits"][0].pop("stamp"), P.LOG_MISMATCH),
            "a stored head that does not replay": (lambda d: d["entries"][0].update(
                head="1" * 64), P.LOG_MISMATCH),
            "an operation the replay refuses": (lambda d: op(d).update(case="Nudge/outcome#7"),
                                                P.LOG_MISMATCH),
            "an unknown operation": (lambda d: op(d).update(op="rename_case"),
                                     P.UNKNOWN_OPERATION),
        }
        for entry_key in ("operations", "id_map", "stamp", "id", "head"):
            cases[f"an entry without {entry_key}"] = (
                lambda d, k=entry_key: d["entries"][0].pop(k), P.LOG_MISMATCH)
        for name, (spoil, reason) in cases.items():
            with self.subTest(case=name):
                bad = copy.deepcopy(data)
                spoil(bad)
                with self.assertRaises(P.PatchRefused) as e:
                    P.lineage_from_json(origin, bad)
                self.assertEqual(e.exception.reason, reason)
        self.assertEqual(len(cases), 23)


class TestSmallRules(unittest.TestCase):
    """A6 to A8 and the untested names of B6."""

    def test_local_references_are_strict(self) -> None:
        g8 = _origin("G8")
        add = P.AddCase("Nudge/outcome", (_lit("tusk", "w"),), Deterministic("slid"), 0)
        for ref in ("new:00", "new:-0", "new: 0", "new:+0", "new:1", "new:0 ", "NEW:0"):
            with self.subTest(ref=ref):
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, (add, P.SetDistribution("Nudge/outcome", ref,
                                                        Deterministic("took"))))
                self.assertEqual((e.exception.reason, e.exception.index), (P.MISSING_ADDRESS, 1))
        sets = tuple(P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                       Deterministic("took")) for _ in range(12))
        twelve = P.apply(g8, sets + (add, P.SetDistribution("Nudge/outcome", "new:12",
                                                             Deterministic("took"))))
        self.assertEqual(twelve.id_map.created, (twelve.entry + ".12",))
        # a local reference names a case of its own node only
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(g8, (add, P.SetDistribution("Nudge/observation/chime", "new:0",
                                                Deterministic("quiet"))))
        self.assertEqual((e.exception.reason, e.exception.index), (P.MISSING_ADDRESS, 1))

    def test_drop_keys_twice_and_positions_that_are_not_int(self) -> None:
        g8 = _origin("G8")
        node = "Nudge/observation/chime"
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(g8, (P.RemoveCase(node, f"{node}#0"), P.RemoveCase(
                node, f"{node}#1", ("observation_cases.chime", "observation_cases.chime"))))
        self.assertEqual((e.exception.reason, e.exception.index), (P.DROP_KEYS, 1))
        o0 = "Nudge/outcome#0"
        bad: List[Any] = [
            P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w"), True),  # type: ignore[arg-type]
            P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w"), 1.0),   # type: ignore[arg-type]
            P.AddCase("Nudge/outcome", (), Deterministic("took"), False),  # type: ignore[arg-type]
            P.MoveCase("Nudge/outcome", o0, 0.0),                         # type: ignore[arg-type]
            P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w"), -1),
            P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w"), 2),
            P.AddCase("Nudge/outcome", (), Deterministic("took"), -1),
            P.AddCase("Nudge/outcome", (), Deterministic("took"), 3),
            P.MoveCase("Nudge/outcome", o0, -1),
            P.MoveCase("Nudge/outcome", o0, 2),
        ]
        for op in bad:
            for form in ("direct", "json"):
                with self.subTest(op=op, form=form):
                    if form == "json":
                        op = P.operation_from_json(json.loads(json.dumps(
                            P.operation_to_json(op))))
                    with self.assertRaises(P.PatchRefused) as e:
                        P.apply(g8, (op,))
                    self.assertEqual((e.exception.reason, e.exception.index),
                                     (P.MISSING_ADDRESS, 0))
        # in range at both ends
        P.apply(g8, (P.NarrowCase("Nudge/outcome", o0, _lit("tusk", "w"), 1),))
        P.apply(g8, (P.AddCase("Nudge/outcome", (), Deterministic("took"), 2),))

    def test_one_content_digest(self) -> None:
        compared = 0
        for base in C.FULL_BASES:
            doc = C.base_document(base)
            graph = build_graph(*_model(doc))
            for node in graph.nodes:
                cases = getattr(node.model, "cases", None)
                if not cases:
                    continue
                written = _list(*_where(doc, node.id))
                assert written is not None
                for case, w in zip(cases, written):
                    self.assertEqual(P.case_digest(w), case.digest)
                    compared += 1
        self.assertGreater(compared, 0)

    def test_structure_digest_has_no_parameter_value(self) -> None:
        doc = C.base_document("G8")
        valued = copy.deepcopy(doc)
        for q in valued["domain"]["parameters"]:
            q["value"] = "1/3"
        self.assertEqual(P.structure_digest(valued), P.structure_digest(doc))
        self.assertEqual(P.structure_digest(valued), _structure(doc))

    def test_duplicate_of_and_a_new_id_for_old_content(self) -> None:
        g8 = _origin("G8")
        one = _commit_all(g8, (P.AddCase("Nudge/outcome", (), Deterministic("took")),))
        new = one.ids("Nudge/outcome")[2]
        self.assertEqual(P.duplicate_of(one), {new: "Nudge/outcome#1"})
        self.assertEqual(P.duplicate_of(g8), {})
        content = _list(*_where(g8.document(), "Nudge/outcome"))[0]
        removed = _commit_all(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0"),))
        again = P.apply(removed, (P.AddCase("Nudge/outcome", (_lit("vey", "w", "zel1"),),
                                            Bernoulli("kappa", "slid", "took"), 0),))
        self.assertEqual(again.text, g8.text)
        self.assertEqual(again.id_map.created, (again.entry + ".0",))
        self.assertIsNotNone(P.commit(removed, again, STAMP).tombstone("Nudge/outcome#0"))
        self.assertEqual(_list(*_where(again.document(), "Nudge/outcome"))[0], content)

    def test_free_parameters(self) -> None:
        doc = C.base_document("G8")
        doc["domain"]["parameters"].append({"name": "omega", "prior": {"beta": ["1", "1"]}})
        self.assertEqual(P.free_parameters(doc), 3)       # used, not declared
        lineage = P.open_lineage(doc)
        o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
        rows = [(P.SetDistribution("Nudge/outcome", o1, Bernoulli("omega", "took", "slid")), 1),
                (P.SetDistribution("Nudge/outcome", o0, Deterministic("took")), -1),
                (P.SetDistribution("Nudge/outcome", o1, Bernoulli("kappa", "took", "slid")), 0)]
        for op, change in rows:
            with self.subTest(op=op):
                self.assertEqual(P.apply(lineage, (op,)).free_parameters, change)

    def test_inactive_statuses_and_unchecked(self) -> None:
        g8 = _origin("G8")
        o0 = "Nudge/outcome#0"
        contradictory = P.apply(g8, (P.NarrowCase("Nudge/outcome", o0, _lit(
            "vey", "w", "zel1", positive=False)),))
        self.assertEqual(contradictory.inactive, (("Nudge/outcome", o0, "contradictory"),))
        two = P.apply(g8, (P.SetDistribution("Nudge/observation/chime",
                                             "Nudge/observation/chime#1", Deterministic("quiet")),
                           P.SetDistribution("Nudge/outcome", o0, Deterministic("took"))))
        self.assertEqual(two.statuses, (
            ("Nudge/outcome", ((o0, "possible"), ("Nudge/outcome#1", "possible"))),
            ("Nudge/observation/chime", (("Nudge/observation/chime#0", "possible"),
                                         ("Nudge/observation/chime#1", "possible")))))
        jam = _origin("jam")
        many = tuple(_lit("at", a, p) for a in ("agent", "A", "B")
                     for p in ("place", "handle_left", "handle_right", "goal")) + tuple(
            _lit("handle", p) for p in ("place", "handle_left", "handle_right", "goal")) + (
            _lit("open", "door"),)
        self.assertEqual(len(many), 17)
        big = P.apply(jam, (P.AddCase("Goto/outcome", many, Deterministic("arrived"), 0),))
        statuses = dict(big.statuses)["Goto/outcome"]
        self.assertEqual({s for _, s in statuses}, {"unchecked"})
        self.assertEqual(big.inactive, ())

    def test_created_order_typed_rules_and_merge_direction(self) -> None:
        g8 = _origin("G8")
        o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
        both = P.apply(g8, (P.AddCase("Nudge/outcome", (_lit("tusk", "w"),),
                                      Deterministic("took"), 0),
                            P.SplitCase("Nudge/outcome", o1, _lit("vey", "w", "zel1",
                                                                  positive=False),
                                        Deterministic("slid")),
                            P.SetDistribution("Nudge/outcome", "new:1",
                                              Deterministic("took"))))
        self.assertEqual(both.id_map.created, (both.entry + ".0", both.entry + ".1"))
        listed = _list(*_where(both.document(), "Nudge/outcome"))
        assert listed is not None
        self.assertEqual(listed[2]["distribution"], {"deterministic": "took"})
        self.assertEqual(listed[0]["when"], [TUSK])
        self.assertEqual(P.commit(g8, both, STAMP).ids("Nudge/outcome"),
                         (both.entry + ".0", o0, both.entry + ".1", o1))
        for ops, reason in [
                ((P.NarrowCase("Nudge/observation/chime", "Nudge/observation/chime#1",
                               _lit("tusk", "w")),), P.LAST_CASE_CONDITIONAL),
                ((P.AddCase("Nudge/outcome", (), Deterministic("took"), 0),
                  P.MergeCases("Nudge/outcome", "new:0", o0)), P.MERGE_CONDITION),
                ((P.AddCase("Nudge/outcome", (_lit("tusk", "zel1"),), Deterministic("took"), 0),),
                 P.BAD_ATOM)]:
            with self.subTest(ops=ops):
                frozen = copy.deepcopy(g8)
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, ops)
                self.assertEqual((e.exception.reason, e.exception.index),
                                 (reason, len(ops) - 1))
                self.assertEqual(g8, frozen)


#: B7: the JSON of each of the nine operations, as literals.
OPERATION_JSON = [
    (G8_SPLIT, {"op": "split_case", "node": "Nudge/outcome", "case": "Nudge/outcome#1",
                "atom": TUSK, "distribution": {"deterministic": "slid"}}),
    (P.MergeCases("Nudge/outcome", "Nudge/outcome#1", "Nudge/outcome#0"),
     {"op": "merge_cases", "node": "Nudge/outcome", "keep": "Nudge/outcome#1",
      "drop": "Nudge/outcome#0"}),
    (P.NarrowCase("Nudge/outcome", "Nudge/outcome#0", _lit("tusk", "w"), 0),
     {"op": "narrow_case", "node": "Nudge/outcome", "case": "Nudge/outcome#0", "atom": TUSK,
      "at": 0}),
    (P.WidenCase("Nudge/outcome", "Nudge/outcome#0", ParameterEquals("w", "mor1")),
     {"op": "widen_case", "node": "Nudge/outcome", "case": "Nudge/outcome#0",
      "atom": {"equals": ["w", "mor1"]}}),
    (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1", Bernoulli("zeta", "took", "slid")),
     {"op": "set_distribution", "node": "Nudge/outcome", "case": "Nudge/outcome#1",
      "distribution": {"bernoulli": {"p": {"parameter": "zeta"}, "then": "took",
                                     "else": "slid"}}}),
    (P.AddCase("Swap/observation/chime", (TUSK_ATOM := _lit("tusk", "w"),),
               Deterministic("quiet")),
     {"op": "add_case", "node": "Swap/observation/chime", "atoms": [TUSK],
      "distribution": {"deterministic": "quiet"}, "at": None}),
    (P.RemoveCase("Nudge/observation/chime", "Nudge/observation/chime#0",
                  ("observation_cases.chime",)),
     {"op": "remove_case", "node": "Nudge/observation/chime",
      "case": "Nudge/observation/chime#0", "drop_keys": ["observation_cases.chime"]}),
    (P.RestoreCase("Nudge/outcome", "Nudge/outcome#0"),
     {"op": "restore_case", "node": "Nudge/outcome", "id": "Nudge/outcome#0"}),
    (P.MoveCase("Nudge/outcome", "Nudge/outcome#1", 0),
     {"op": "move_case", "node": "Nudge/outcome", "case": "Nudge/outcome#1", "at": 0}),
]


class TestOperationJson(unittest.TestCase):

    def test_each_of_the_nine(self) -> None:
        self.assertEqual(sorted(j["op"] for _, j in OPERATION_JSON), sorted(C.LIST_KINDS))
        for op, literal in OPERATION_JSON:
            with self.subTest(op=literal["op"]):
                self.assertEqual(P.operation_to_json(op), literal)
                self.assertEqual(P.operation_from_json(literal), op)


# ── B8: the harness of decision 11, pinned ───────────────────────────────────────────────────
CANDIDATE_COUNTS = {
    "jam": (16978, 16, 1658, 13, 286, 1851193, 38, 15, 31),
    "wedge": (27384, 20, 1962, 14, 435, 3273532, 43, 17, 37),
    "G0": (2176, 10, 462, 5, 56, 123440, 18, 7, 17),
    "G1": (864, 12, 198, 5, 48, 26000, 15, 6, 18),
    "G2": (1380, 10, 360, 4, 42, 72066, 18, 7, 17),
    "G3": (2400, 12, 500, 4, 48, 192080, 15, 6, 18),
    "G4": (1200, 6, 300, 3, 36, 66660, 16, 6, 12),
    "G5": (896, 10, 176, 4, 56, 22616, 18, 7, 17),
    "G6": (2160, 12, 490, 5, 48, 156880, 15, 6, 18),
    "G7": (3040, 14, 660, 6, 64, 217696, 21, 8, 22),
    "G8": (704, 4, 132, 2, 32, 34368, 10, 4, 8),
    "G9": (1440, 8, 288, 3, 40, 98504, 13, 5, 13),
    "G10": (960, 2, 220, 1, 18, 103242, 8, 3, 5),
    "G11": (1280, 8, 256, 3, 40, 73800, 12, 5, 13),
}
SAMPLE_DIGESTS = {"jam": "b0921e452470db8736ff436ad3aa0315158e90fb0b3091d27d528d8e31944a57",
                  "G0": "38b14b43c9324ef5b3ffdb7170854e0fb0d36446725d60121b67114adc0903d2"}
G0_SEQUENCES = [
    ["widen_case", "add_case", "add_case", "merge_cases"],
    ["remove_case", "narrow_case", "set_distribution", "merge_cases"],
    ["merge_cases", "move_case"],
    ["remove_case", "set_distribution", "widen_case", "restore_case", "widen_case"],
    ["move_case", "set_distribution", "remove_case"],
    ["add_case", "narrow_case", "widen_case", "remove_case", "restore_case"],
    ["split_case", "merge_cases", "split_case"],
    ["split_case", "widen_case"],
    ["add_case", "move_case", "split_case", "remove_case", "remove_case"],
    ["narrow_case", "move_case", "remove_case", "split_case", "add_case"],
]
#: The first eight kinds `mixed_operations` takes turns in (the twenty repeat them).
MIXED_ORDER = {
    "jam": ["move_case", "merge_cases", "set_distribution", "remove_case", "narrow_case",
            "split_case", "widen_case", "add_case"],
    "wedge": ["split_case", "set_distribution", "move_case", "widen_case", "remove_case",
              "add_case", "narrow_case", "merge_cases"],
    "G0": ["set_distribution", "widen_case", "narrow_case", "add_case", "split_case",
           "remove_case", "move_case", "merge_cases"],
    "G1": ["widen_case", "split_case", "set_distribution", "add_case", "move_case",
           "narrow_case", "remove_case", "merge_cases"],
    "G2": ["add_case", "split_case", "remove_case", "merge_cases", "move_case", "widen_case",
           "set_distribution", "narrow_case"],
    "G3": ["widen_case", "narrow_case", "set_distribution", "move_case", "add_case",
           "merge_cases", "remove_case", "split_case"],
}
#: (pairs of `compare_meaning`, states of `compare_tables`) on each base model.
CHECKER_COUNTS = {"jam": (266, 38), "wedge": (320, 40), "G0": (60, 24), "G1": (240, 80),
                  "G2": (192, 40), "G3": (144, 48), "G4": (136, 27), "G5": (120, 40),
                  "G6": (384, 96), "G7": (120, 40), "G8": (192, 64), "G9": (192, 48),
                  "G10": (168, 40), "G11": (288, 96)}


class TestHarness(unittest.TestCase):

    def test_candidate_counts(self) -> None:
        for base in C.bases():
            lineage = _origin(base)
            self.assertEqual(tuple(C.candidate_count(C.candidate_operations(lineage, base, k))
                                   for k in C.LIST_KINDS), CANDIDATE_COUNTS[base], base)

    def test_default_samples_digest(self) -> None:
        for base, digest in SAMPLE_DIGESTS.items():
            lineage = _origin(base)
            out = []
            for kind in C.LIST_KINDS:
                good, bad, looked = C.sample_operations(lineage, base, kind, *C.SAMPLE_DEFAULT)
                out.append([kind, [P.operation_to_json(o) for o, _ in good],
                            [[P.operation_to_json(o), e.reason] for o, e in bad], looked])
            self.assertEqual(_sha(_key(out)), digest, base)

    def test_g0_sequences_and_mixed_order(self) -> None:
        got = []
        for index in range(10):
            length = 2 + C.seed_for("G0", "seq-length", index) % 4
            walk = C.sequence("G0", index, length)
            got.append([op.NAME for e in walk.entries for op in e.operations])
        self.assertEqual(got, G0_SEQUENCES)
        for base, order in MIXED_ORDER.items():
            kinds = [op.NAME for op, _ in C.mixed_operations(_origin(base), base, 20)]
            self.assertEqual(kinds, (order * 3)[:20], base)

    def test_checker_counts(self) -> None:
        for base in C.bases():
            self.assertEqual((C.compare_meaning(*C.base_model(base)),
                              C.compare_tables(*C.base_model(base))), CHECKER_COUNTS[base])

    def test_checkers_raise_on_another_model(self) -> None:
        for base, op in [("G8", P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                  Deterministic("slid"))),
                         ("jam", P.SetDistribution("ClearJam/observation/rattle",
                                                   "ClearJam/observation/rattle#1",
                                                   Deterministic("rattle_free")))]:
            with self.subTest(base=base):
                domain, problem = C.base_model(base)
                other = _model(P.apply(_origin(base), (op,)).document())[0]
                with self.assertRaises(AssertionError):
                    C.compare_meaning(domain, problem, other)
                with self.assertRaises(AssertionError):
                    C.compare_tables(domain, problem, other)
                self.assertGreater(C.compare_meaning(domain, problem, domain), 0)


# ── round three ─────────────────────────────────────────────────────────────────────────────
def _flagged(form: str) -> Dict[str, Any]:
    """G8 with a declared zero-arity predicate `flag` and a first `Nudge/outcome` case
    `flag() -> slid`, its atom written with `"args": []` or without the key."""
    doc = C.base_document("G8")
    doc["domain"]["predicates"].append({"name": "flag", "param_types": [], "fluent": True})
    literal: Dict[str, Any] = {"name": "flag"} if form == "no args" else {"name": "flag",
                                                                          "args": []}
    _skill(doc, "Nudge")["outcome_cases"].insert(0, {
        "when": [{"literal": literal, "positive": True}],
        "distribution": {"deterministic": "slid"}})
    return doc


class TestWrittenForm(unittest.TestCase):
    """R1: an origin must be in the written form."""

    def _refused(self, doc: Any, reason: str) -> P.PatchRefused:
        with self.assertRaises(P.PatchRefused) as e:
            P.open_lineage(doc)
        self.assertEqual((e.exception.reason, e.exception.index), (reason, None),
                         e.exception.message)
        return e.exception

    def test_not_in_the_written_form(self) -> None:
        e = self._refused(_flagged("no args"), P.NOT_CANONICAL)
        self.assertIn("Nudge/outcome#0", e.message)
        self.assertIn("written_document(*accept(document))", e.message)
        # a case with a third key: the IR's loader refuses it first (so the case-key clause of
        # the written-form rule is reached by no document the existing checks pass)
        third = C.base_document("G8")
        _skill(third, "Nudge")["outcome_cases"][1]["note"] = "x"
        self.assertIn("unknown keys ['note']", self._refused(third, P.EXISTING_CHECK).message)
        top = C.base_document("G8")
        top["extra"] = {}
        self._refused(top, P.NOT_CANONICAL)
        # the existing checks come first: a document the IR refuses is existing_check
        both = _flagged("no args")
        _skill(both, "Nudge")["outcome_cases"][-1]["when"] = [TUSK]
        self._refused(both, P.EXISTING_CHECK)
        # also one only `check_document` refuses (`accept` loads a parameter value)
        valued = _flagged("no args")
        valued["domain"]["parameters"][0]["value"] = "1/2"
        self.assertIn("kappa", self._refused(valued, P.EXISTING_CHECK).message)
        # and it opens through the written form
        lineage = P.open_lineage(P.written_document(*accept(_flagged("no args"), T10_STAMP)))
        self.assertEqual(lineage.text, P.open_lineage(_flagged("with args")).text)

    def test_the_nine_on_the_written_form(self) -> None:
        lineage = P.open_lineage(_flagged("with args"))
        n, c0, c1 = "Nudge/outcome", "Nudge/outcome#0", "Nudge/outcome#1"
        flag, tusk = _lit("flag"), _lit("tusk", "w")
        patches = [
            (P.SplitCase(n, c0, tusk, Deterministic("took")),),
            (P.AddCase(n, (flag,), Deterministic("took"), 0), P.MergeCases(n, c0, "new:0")),
            (P.NarrowCase(n, c0, tusk),),
            (P.WidenCase(n, c0, flag),),
            (P.SetDistribution(n, c0, Deterministic("took")),),
            (P.AddCase(n, (flag, tusk), Deterministic("took"), 1),),
            (P.RemoveCase(n, c0),),
            (P.MoveCase(n, c0, 1),),
            (P.RemoveCase(n, c1), P.AddCase(n, (), Deterministic("took")),
             P.RestoreCase(n, c1)),
        ]
        self.assertEqual(sorted({op.NAME for ops in patches for op in ops}),
                         sorted(C.LIST_KINDS))
        for ops in patches:
            with self.subTest(ops=ops):
                applied = P.apply(lineage, ops)
                one = P.commit(lineage, applied, STAMP)
                back = P.apply(one, applied.inverse)
                self.assertEqual(back.text, lineage.text)
                self.assertEqual(P.commit(one, back, STAMP).live, lineage.live)
        for ops in [(P.NarrowCase(n, c0, flag),), (P.SplitCase(n, c0, flag, Deterministic(
                "took")),)]:
            with self.assertRaises(P.PatchRefused) as e:
                P.apply(lineage, ops)
            self.assertEqual(e.exception.reason, P.DUPLICATE)

    def test_every_case_of_the_data_is_in_the_written_form(self) -> None:
        """By rule over the data: every document has the top-level keys `domain` and `problem`
        and every case the keys `when` and `distribution`, each part equal to the canonical
        JSON of its parse (so R1 refuses none; `TestOpening` gives the reasons)."""
        cases = 0
        docs = [d for _, d in C.stored_documents()] + [C.base_document(b) for b in
                                                       C.FULL_BASES]
        for doc in docs:
            self.assertEqual(set(doc), {"domain", "problem"})
            for s in doc["domain"]["skills"]:
                for listed in [s.get("outcome_cases") or []] + list(
                        (s.get("observation_cases") or {}).values()):
                    for case in listed:
                        self.assertEqual(set(case), {"when", "distribution"})
                        for a in case["when"]:
                            self.assertEqual(P.atom_from_json(a).canonical(), a)
                        self.assertEqual(P.distribution_from_json(
                            case["distribution"]).canonical(), case["distribution"])
                        cases += 1
        self.assertEqual((len(docs), cases), (1024, 14657))


class TestTypedInput(unittest.TestCase):
    """R2: malformed input is refused typed, never another exception."""

    def test_parsers_raise_value_error_only(self) -> None:
        bad_atoms = [5, None, [], {"equals": ["w", []]}, {"equals": [1, 2]},
                     {"literal": {"name": "tusk", "args": "w"}, "positive": True},
                     {"literal": {"name": "tusk", "args": [1]}, "positive": True},
                     {"literal": {"name": []}, "positive": True},
                     {"literal": {"name": "tusk", "args": ["w"], "x": 1}, "positive": True},
                     {"literal": {"name": "tusk", "args": ["w"]}, "positive": 1}]
        for a in bad_atoms:
            with self.subTest(atom=a):
                with self.assertRaises(ValueError) as e:
                    P.atom_from_json(a)
                self.assertNotIsInstance(e.exception, P.PatchRefused)
        bad_distributions = [
            5, {"deterministic": 5}, {"deterministic": []},
            {"bernoulli": {"p": {"value": "1/0"}, "then": "slid", "else": "took"}},
            {"bernoulli": {"p": {"value": "x"}, "then": "slid", "else": "took"}},
            {"bernoulli": {"p": {"parameter": 3}, "then": "slid", "else": "took"}},
            {"bernoulli": {"p": {"parameter": "kappa"}, "then": "slid", "else": "took", "x": 1}},
            {"bernoulli": {"p": {"parameter": "kappa"}, "then": 1, "else": "took"}}]
        for d in bad_distributions:
            with self.subTest(distribution=d):
                with self.assertRaises(ValueError):
                    P.distribution_from_json(d)
        good = P.operation_to_json(P.AddCase("Nudge/outcome", (), Deterministic("took")))
        for field, value in [("atoms", 5), ("node", []), ("node", {"x": 1}),
                             ("distribution", {"deterministic": 5})]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError) as e:
                    P.operation_from_json({**good, field: value})
                self.assertNotIsInstance(e.exception, P.PatchRefused)
        # an unknown field: a known operation written wrongly, ValueError (not unknown_operation)
        with self.assertRaises(ValueError) as e:
            P.operation_from_json({**good, "extra": 1})
        self.assertNotIsInstance(e.exception, P.PatchRefused)
        with self.assertRaises(P.PatchRefused) as e:
            P.operation_from_json({**good, "op": "rename_case"})
        self.assertEqual(e.exception.reason, P.UNKNOWN_OPERATION)

    def test_open_lineage(self) -> None:
        domain_list = C.base_document("G8")
        domain_list["domain"] = []
        skills_five = C.base_document("G8")
        skills_five["domain"]["skills"] = 5
        last_conditional = C.base_document("G8")
        _skill(last_conditional, "Nudge")["outcome_cases"][-1]["when"] = [TUSK]
        for doc in (None, "x", 5, [], domain_list, skills_five, last_conditional):
            with self.subTest(doc=str(doc)[:40]):
                with self.assertRaises(P.PatchRefused) as e:
                    P.open_lineage(doc)  # type: ignore[arg-type]
                self.assertEqual((e.exception.reason, e.exception.index),
                                 (P.EXISTING_CHECK, None))
        for args in (None, 5, "door"):
            doc = _jam_declared()
            _skill(doc, "ClearJam")["depends_on"][0]["args"] = args
            with self.subTest(args=args):
                with self.assertRaises(P.PatchRefused) as e:
                    P.open_lineage(doc)
                self.assertEqual(e.exception.reason, P.BAD_DEPENDENCY_FORM)

    def test_apply(self) -> None:
        g8 = _origin("G8")
        rows = [(("x",), P.UNKNOWN_OPERATION),
                ((P.SetDistribution(["Nudge/outcome"], "Nudge/outcome#1",  # type: ignore[arg-type]
                                    Deterministic("took")),), P.MISSING_ADDRESS),
                ((P.SetDistribution("Nudge/outcome", 5, Deterministic("took")),),  # type: ignore[arg-type]
                 P.MISSING_ADDRESS),
                ((P.SetDistribution("Nudge/outcome", ["Nudge/outcome#1"],  # type: ignore[arg-type]
                                    Deterministic("took")),), P.MISSING_ADDRESS),
                ((P.NarrowCase("Nudge/outcome", "Nudge/outcome#0", "tusk"),),  # type: ignore[arg-type]
                 P.BAD_ATOM),
                ((P.SetDistribution("Nudge/outcome", "Nudge/outcome#1", "took"),),  # type: ignore[arg-type]
                 P.UNKNOWN_NAME),
                ((P.SplitCase("Nudge/outcome", "Nudge/outcome#1", _lit("tusk", "w"),
                              Deterministic("lost")),), P.UNKNOWN_NAME)]
        for ops, reason in rows:
            with self.subTest(ops=ops):
                frozen = copy.deepcopy(g8)
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, ops)  # type: ignore[arg-type]
                self.assertEqual((e.exception.reason, e.exception.index), (reason, 0))
                self.assertEqual(g8, frozen)


def _fuzz_log() -> Tuple[P.Lineage, Dict[str, Any]]:
    """A valid log of G8: three entries of several kinds and two refits (one at the origin)."""
    o0, o1 = "Nudge/outcome#0", "Nudge/outcome#1"
    lineage = P.record_refit(_origin("G8"), P.PatchStamp("r0", "fit"))
    lineage = _commit_all(lineage, (
        P.SplitCase("Nudge/outcome", o1, _lit("tusk", "w"), Bernoulli("kappa", "slid", "took")),
        P.NarrowCase("Nudge/outcome", "new:0", ParameterEquals("w", "mor1"), 0)))
    lineage = _commit_all(lineage, (
        P.AddCase("Swap/observation/chime", (), Deterministic("quiet")),
        P.RemoveCase("Swap/observation/chime", "new:0", ("observation_cases.chime",
                                                        "observation_cases")),
        P.MoveCase("Nudge/outcome", o0, 1),
        P.WidenCase("Nudge/outcome", o0, _lit("vey", "w", "zel1")),
        P.SetDistribution("Nudge/outcome", o0, Deterministic("took"))))
    lineage = _commit_all(lineage, (P.MergeCases("Nudge/outcome", o1, o0),
                                    P.RestoreCase("Nudge/outcome", o0)))
    lineage = P.record_refit(lineage, P.PatchStamp("r1", "fit", validation=(("a", "b"),)))
    return lineage, json.loads(json.dumps(P.lineage_to_json(lineage)))


#: The wrong values every path of the fuzzed log takes (cut from the reviewer's list of 32 to
#: keep the default time small; the paths are not cut).
FUZZ_VALUES: List[Any] = [None, True, "1/0", [], {}, json.loads('"\\ud800"')]
FUZZ_LOGS = 2088
#: The fuzz's split by reason ("read": a lineage came back).
FUZZ_SPLIT = {"unknown_format": 20, "log_mismatch": 1910, "unknown_operation": 27,
              "read": 131}


def _paths(value: Any, at: Tuple[Any, ...] = ()) -> List[Tuple[Any, ...]]:
    out = [at]
    if isinstance(value, dict):
        for k in value:
            out += _paths(value[k], at + (k,))
    elif isinstance(value, list):
        for i, x in enumerate(value):
            out += _paths(x, at + (i,))
    return out


def _recompute_ids(data: Any) -> bool:
    """Recompute every entry's head and id from its stored operations by the test's formula
    (and rename the old ids everywhere), so that a spoiled operation reaches the replay; False
    when the log is too broken for that."""
    try:
        head = data["origin"]
        for n in range(len(data["entries"])):
            entry = data["entries"][n]
            old = entry["id"]
            new = _entry_id(head, entry["operations"])
            text = json.dumps(data).replace(old, new)
            data.clear()
            data.update(json.loads(text))
            data["entries"][n]["head"] = head
            head = new
        return True
    except Exception:  # noqa: BLE001 - a log this broken is tried as stored only
        return False


class TestLogFuzz(unittest.TestCase):
    """R2: every spoiled log gives a `PatchRefused` or a lineage, never another exception."""

    def test_every_path_and_value(self) -> None:
        lineage, data = _fuzz_log()
        origin = C.base_document("G8")
        self.assertEqual(P.lineage_from_json(origin, data), lineage)
        outcomes: collections.Counter = collections.Counter()
        logs = 0
        for path in _paths(data):
            spoiled: List[Any] = []
            if path:
                d = copy.deepcopy(data)
                parent = d
                for k in path[:-1]:
                    parent = parent[k]
                del parent[path[-1]]
                spoiled.append(d)
            for value in FUZZ_VALUES:
                if not path:
                    spoiled.append(copy.deepcopy(value))
                    continue
                d = copy.deepcopy(data)
                parent = d
                for k in path[:-1]:
                    parent = parent[k]
                parent[path[-1]] = copy.deepcopy(value)
                spoiled.append(d)
            for d in spoiled:
                for recompute in (False, True):
                    trial = copy.deepcopy(d)
                    if recompute and (not isinstance(trial, dict) or not _recompute_ids(trial)):
                        continue
                    logs += 1
                    try:
                        got = P.lineage_from_json(origin, trial)
                    except P.PatchRefused as e:
                        outcomes[e.reason] += 1
                    else:
                        self.assertIsInstance(got, P.Lineage)
                        outcomes["read"] += 1
        self.assertEqual(logs, FUZZ_LOGS)
        self.assertEqual(dict(outcomes), FUZZ_SPLIT)
        _REPORT["log fuzz"] = dict(outcomes)

    def test_named_cases(self) -> None:
        lineage, data = _fuzz_log()
        origin = C.base_document("G8")
        op = lambda d: d["entries"][0]["operations"][0]          # noqa: E731
        stamp = lambda d: d["entries"][0]["stamp"]                # noqa: E731
        cases: Dict[str, Tuple[Any, bool, str]] = {
            "a list": (lambda d: [d], False, P.UNKNOWN_FORMAT),
            "None": (lambda d: None, False, P.UNKNOWN_FORMAT),
            "a string": (lambda d: "log", False, P.UNKNOWN_FORMAT),
            "a refit head that is a list": (lambda d: d["refits"][0].update(head=[]) or d,
                                            False, P.LOG_MISMATCH),
            "a refit head that is an object": (lambda d: d["refits"][0].update(head={}) or d,
                                               False, P.LOG_MISMATCH),
            "a node that is a list": (lambda d: op(d).update(node=["Nudge/outcome"]) or d,
                                      True, P.LOG_MISMATCH),
            "a node that is an object": (lambda d: op(d).update(node={"n": 1}) or d, True,
                                         P.LOG_MISMATCH),
            "a version that is null": (lambda d: stamp(d).update(version=None) or d, False,
                                       P.LOG_MISMATCH),
            "a source that is a number": (lambda d: stamp(d).update(source=1) or d, False,
                                          P.LOG_MISMATCH),
            "an evidence that is a list": (lambda d: stamp(d).update(evidence=[]) or d, False,
                                           P.LOG_MISMATCH),
            "an entry stamp provisional": (lambda d: stamp(d).update(status="provisional")
                                           or d, False, P.LOG_MISMATCH),
            "a refit status unknown": (lambda d: d["refits"][1]["stamp"].update(status="x")
                                       or d, False, P.LOG_MISMATCH),
            "a refit with an unknown key": (lambda d: d["refits"][0].update(note="x") or d,
                                            False, P.LOG_MISMATCH),
            "validation pairs of numbers": (lambda d: stamp(d).update(validation=[[1, 2]])
                                            or d, False, P.LOG_MISMATCH),
            "operations that are a string": (lambda d: d["entries"][0].update(
                operations="split_case") or d, False, P.LOG_MISMATCH),
            "entries an object, no refits": (lambda d: d.update(entries={}, refits=[]) or d,
                                             False, P.LOG_MISMATCH),
            "refits an object": (lambda d: d.update(refits={}) or d, False, P.LOG_MISMATCH),
            "a replay refused, ids agreeing": (lambda d: op(d).update(
                case="Nudge/outcome#7") or d, True, P.LOG_MISMATCH),
        }
        for name, (spoil, recompute, reason) in cases.items():
            with self.subTest(case=name):
                bad = spoil(copy.deepcopy(data))
                if recompute:
                    self.assertTrue(_recompute_ids(bad))
                with self.assertRaises(P.PatchRefused) as e:
                    P.lineage_from_json(origin, bad)
                self.assertEqual(e.exception.reason, reason, e.exception.message)
                if name == "a replay refused, ids agreeing":
                    self.assertIn("the replay refuses it", e.exception.message)
                if name == "a node that is a list":
                    self.assertIn("node is not a text", e.exception.message)
        # a refit at the origin's digest is read back
        self.assertEqual(lineage.refits[0].head, lineage.origin_digest)
        self.assertEqual(P.lineage_from_json(origin, data).refits, lineage.refits)


class TestRoundFour(unittest.TestCase):
    """Q1 to Q4 of S2a's round four."""

    def _round_trip(self, lineage: P.Lineage) -> None:
        back = P.lineage_from_json(C.base_document("G8"),
                                   json.loads(json.dumps(P.lineage_to_json(lineage))))
        self.assertEqual(back, dataclasses.replace(lineage, stamp=P.LOAD_STAMP))

    def test_every_lineage_the_api_builds_loads_again(self) -> None:
        """Q1: refits of both statuses, with evidence and validation pairs, at the origin and
        after entries; an entry whose stamp the caller wrote with any of the three statuses."""
        g8 = _origin("G8")
        stamps = [P.PatchStamp("r", "fit", status, evidence, validation)
                  for status in (P.PROVISIONAL, P.COMMITTED)
                  for evidence in ("", "run 3")
                  for validation in ((), (("nll", "-1/3"), ("n", "40")))]
        after = _commit_all(g8, (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                   Deterministic("took")),))
        for at in (g8, after):
            for stamp in stamps:
                with self.subTest(head=at.head[:8], stamp=stamp):
                    self._round_trip(P.record_refit(at, stamp))
        applied = P.apply(g8, (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                 Deterministic("took")),))
        for status in P.STATUSES:
            with self.subTest(entry_status=status):
                one = P.commit(g8, applied, P.PatchStamp("v", "s", status, "e", (("a", "b"),)))
                self.assertEqual(one.entries[-1].stamp.status, P.COMMITTED)
                self._round_trip(one)
        self.assertEqual(P.STATUSES, ("provisional", "committed", "rolled back"))

    def test_refused_stamps_and_calls(self) -> None:
        """Q1: what the reader refuses, the writer refuses first, at the call."""
        bad = [dict(version=1, source="s"), dict(version="v", source=None),
               dict(version="v", source="s", evidence=None), dict(version="v", source="s",
                                                                    evidence=[]),
               dict(version="v", source="s", status="accepted"),
               dict(version="v", source="s", status=None),
               dict(version="v", source="s", validation=((1, 2),)),
               dict(version="v", source="s", validation=(("nll", 0.25),)),
               dict(version="v", source="s", validation=(("a", "b", "c"),)),
               dict(version="v", source="s", validation="ab"),
               dict(version="v", source="s", validation=None)]
        for kwargs in bad:
            with self.subTest(stamp=kwargs):
                with self.assertRaises(ValueError):
                    P.PatchStamp(**kwargs)  # type: ignore[arg-type]
        self.assertEqual(P.PatchStamp("v", "s", validation=[["a", "b"]]).validation,
                         (("a", "b"),))
        g8 = _origin("G8")
        applied = P.apply(g8, (P.SetDistribution("Nudge/outcome", "Nudge/outcome#1",
                                                 Deterministic("took")),))
        for stamp in (None, "stamp", {"version": "v", "source": "s"}):
            with self.subTest(stamp=stamp):
                with self.assertRaisesRegex(TypeError, "commit takes a PatchStamp"):
                    P.commit(g8, applied, stamp)  # type: ignore[arg-type]
                with self.assertRaisesRegex(TypeError, "record_refit takes a PatchStamp"):
                    P.record_refit(g8, stamp)  # type: ignore[arg-type]
        with self.assertRaises(ValueError) as e:
            P.record_refit(g8, P.PatchStamp("r", "fit", P.ROLLED_BACK))
        self.assertIn("rolled-back", str(e.exception))

    def test_apply_types_every_field_first(self) -> None:
        """Q2: the reviewer's values (`p_typed.py`, S2 and N7), each refused with its reason
        before the entry id is computed, the lineage unchanged."""
        g8 = _origin("G8")
        n, c0, c1 = "Nudge/outcome", "Nudge/outcome#0", "Nudge/outcome#1"
        d, tusk = Deterministic("took"), _lit("tusk", "w")
        rows: List[Tuple[str, Any, Optional[int], str]] = [
            ("None", None, None, P.UNKNOWN_OPERATION),
            ("5", 5, None, P.UNKNOWN_OPERATION),
            ("a text", "x", None, P.UNKNOWN_OPERATION),
            ("one operation", P.SetDistribution(n, c1, d), None, P.UNKNOWN_OPERATION),
            ("a generator", (o for o in [P.SetDistribution(n, c1, d)]), None,
             P.UNKNOWN_OPERATION),
            ("(None,)", (None,), 0, P.UNKNOWN_OPERATION),
            ("node a set", (P.SetDistribution({n}, c1, d),), 0, P.MISSING_ADDRESS),
            ("node None", (P.SetDistribution(None, c1, d),), 0, P.MISSING_ADDRESS),
            ("node bytes", (P.SetDistribution(n.encode(), c1, d),), 0, P.MISSING_ADDRESS),
            ("case a set", (P.SetDistribution(n, {c1}, d),), 0, P.MISSING_ADDRESS),
            ("case bytes", (P.SetDistribution(n, b"x", d),), 0, P.MISSING_ADDRESS),
            ("keep None", (P.MergeCases(n, None, c0),), 0, P.MISSING_ADDRESS),
            ("drop bytes", (P.MergeCases(n, c1, b"x"),), 0, P.MISSING_ADDRESS),
            ("id a set", (P.RestoreCase(n, {c0}),), 0, P.MISSING_ADDRESS),
            ("at a set", (P.MoveCase(n, c0, {1}),), 0, P.MISSING_ADDRESS),
            ("at an object", (P.MoveCase(n, c0, object()),), 0, P.MISSING_ADDRESS),
            ("at nan", (P.MoveCase(n, c0, float("nan")),), 0, P.MISSING_ADDRESS),
            ("at a Fraction", (P.MoveCase(n, c0, Fraction(1)),), 0, P.MISSING_ADDRESS),
            ("at True", (P.MoveCase(n, c0, True),), 0, P.MISSING_ADDRESS),
            ("move at None", (P.MoveCase(n, c0, None),), 0, P.MISSING_ADDRESS),
            ("narrow at a set", (P.NarrowCase(n, c0, tusk, {0}),), 0, P.MISSING_ADDRESS),
            ("add at 1.0", (P.AddCase(n, (), d, 1.0),), 0, P.MISSING_ADDRESS),
            ("atom a JSON dict", (P.NarrowCase(n, c0, tusk.canonical()),), 0, P.BAD_ATOM),
            ("atom with an int arg", (P.NarrowCase(n, c0, LiftedLiteral(
                Predicate("tusk", (1,)), True)),), 0, P.BAD_ATOM),
            ("atom with a set arg", (P.NarrowCase(n, c0, LiftedLiteral(
                Predicate("tusk", ({1},)), True)),), 0, P.BAD_ATOM),
            ("atom with name 5", (P.NarrowCase(n, c0, LiftedLiteral(Predicate(5, ()), True)),),
             0, P.BAD_ATOM),
            ("atom positive 1", (P.NarrowCase(n, c0, LiftedLiteral(
                Predicate("tusk", ("w",)), 1)),), 0, P.BAD_ATOM),
            ("atom positive None", (P.WidenCase(n, c0, LiftedLiteral(
                Predicate("tusk", ("w",)), None)),), 0, P.BAD_ATOM),
            ("add atoms (None,)", (P.AddCase(n, (None,), d),), 0, P.BAD_ATOM),
            ("split atom a text", (P.SplitCase(n, c1, "tusk", d),), 0, P.BAD_ATOM),
            ("distribution a text", (P.SetDistribution(n, c1, "took"),), 0, P.UNKNOWN_NAME),
            ("add distribution None", (P.AddCase(n, (), None),), 0, P.UNKNOWN_NAME),
            ("drop_keys (5,)", (P.RemoveCase(n, c0, (5,)),), 0, P.DROP_KEYS),
            ("drop_keys ({1},)", (P.RemoveCase(n, c0, ({1},)),), 0, P.DROP_KEYS),
            ("second operation", (P.MoveCase(n, c0, 1), P.MoveCase(n, c0, {1})), 1,
             P.MISSING_ADDRESS),
        ]
        for name, ops, index, reason in rows:
            with self.subTest(case=name):
                frozen = copy.deepcopy(g8)
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, ops)
                self.assertEqual((e.exception.reason, e.exception.index), (reason, index),
                                 e.exception.message)
                if reason == P.DROP_KEYS:
                    self.assertIn("not a text", e.exception.message)
                self.assertEqual(g8, frozen)

    def test_open_lineage_any_value(self) -> None:
        """Q2: a nested mapping that cannot be copied, a key that is not a text, a tuple:
        `existing_check`, never another exception."""
        import types
        proxy = C.base_document("G8")
        proxy["domain"] = types.MappingProxyType(proxy["domain"])
        int_key = C.base_document("G8")
        int_key[5] = 1
        nested_key = C.base_document("G8")
        nested_key["domain"]["skills"][0][(1, 2)] = 1
        a_tuple = C.base_document("G8")
        a_tuple["domain"]["skills"][0]["preconditions"] = tuple(
            a_tuple["domain"]["skills"][0].get("preconditions") or [])
        a_set = C.base_document("G8")
        a_set["problem"]["x"] = {1}
        for name, doc in [("mappingproxy", proxy), ("an int key", int_key),
                          ("a tuple key", nested_key), ("a tuple", a_tuple), ("a set", a_set)]:
            with self.subTest(case=name):
                with self.assertRaises(P.PatchRefused) as e:
                    P.open_lineage(doc)
                self.assertEqual((e.exception.reason, e.exception.index),
                                 (P.EXISTING_CHECK, None))

    def test_operation_without_a_name(self) -> None:
        """Q3: no `op`, or an `op` that is not a text, is malformed (`ValueError`, in a log
        `log_mismatch`); a text that is not one of the nine is `unknown_operation`."""
        for data in (5, None, [], {}, {"op": 5}, {"op": None}, {"op": []}):
            with self.subTest(data=data):
                with self.assertRaises(ValueError) as e:
                    P.operation_from_json(data)  # type: ignore[arg-type]
                self.assertNotIsInstance(e.exception, P.PatchRefused)
        lineage, data = _fuzz_log()
        for value, reason in ((5, P.LOG_MISMATCH), ({}, P.LOG_MISMATCH),
                              ({"op": 5}, P.LOG_MISMATCH), ({"op": "rename_case"},
                                                            P.UNKNOWN_OPERATION)):
            with self.subTest(value=value):
                bad = copy.deepcopy(data)
                bad["entries"][0]["operations"][0] = value
                with self.assertRaises(P.PatchRefused) as e:
                    P.lineage_from_json(C.base_document("G8"), bad)
                self.assertEqual(e.exception.reason, reason)

    def test_stored_operation_in_the_written_form(self) -> None:
        """Q3: an atom stored without `args` reads to the same operation, but it is not the
        written form: `log_mismatch` (it would be written back in other bytes)."""
        flagged = P.open_lineage(_flagged("with args"))
        add = (P.AddCase("Nudge/outcome", (_lit("flag"),), Deterministic("took"), 1),)
        one = P.commit(flagged, P.apply(flagged, add), STAMP)
        log = json.loads(json.dumps(P.lineage_to_json(one)))
        self.assertEqual(P.lineage_from_json(_flagged("with args"), log), dataclasses.replace(
            one, stamp=P.LOAD_STAMP))
        del log["entries"][0]["operations"][0]["atoms"][0]["literal"]["args"]
        self.assertEqual(P.operation_from_json(log["entries"][0]["operations"][0]), add[0])
        with self.assertRaises(P.PatchRefused) as e:
            P.lineage_from_json(_flagged("with args"), log)
        self.assertEqual(e.exception.reason, P.LOG_MISMATCH)
        self.assertIn("written form", e.exception.message)

    def test_four_mutations(self) -> None:
        """Q4: the written form read on observation lists too; a probability that is not a
        text; a key of `drop_keys` that is not a text, in the parser and in `apply`."""
        doc = _flagged("with args")
        doc["domain"]["skills"][0]["observation_cases"]["chime"].insert(0, {
            "when": [{"literal": {"name": "flag"}, "positive": True}],
            "distribution": {"deterministic": "blip"}})
        with self.assertRaises(P.PatchRefused) as e:
            P.open_lineage(doc)
        self.assertEqual(e.exception.reason, P.NOT_CANONICAL)
        self.assertIn("Nudge/observation/chime#0", e.exception.message)
        for value in (0.5, 1, None):
            with self.subTest(p=value):
                with self.assertRaises(ValueError):
                    P.distribution_from_json({"bernoulli": {"p": {"value": value},
                                                            "then": "slid", "else": "took"}})
        good = P.operation_to_json(P.RemoveCase("Nudge/outcome", "Nudge/outcome#0", ()))
        with self.assertRaises(ValueError) as e2:
            P.operation_from_json({**good, "drop_keys": [5]})
        self.assertNotIsInstance(e2.exception, P.PatchRefused)
        g8 = _origin("G8")
        with self.assertRaises(P.PatchRefused) as e:
            P.apply(g8, (P.RemoveCase("Nudge/outcome", "Nudge/outcome#0", (5,)),))
        self.assertEqual((e.exception.reason, e.exception.index), (P.DROP_KEYS, 0))
        self.assertIn("not a text", e.exception.message)


#: A text that does not encode in UTF-8 (`json.loads` accepts the JSON text "\ud800").
SURROGATE = json.loads('"\\ud800"')


def _forced(obj: Any, name: str, value: Any) -> Any:
    """`obj` with the field `name` set to `value` behind its constructor's check (a value only
    a caller that bypasses the IR's checks can give)."""
    obj = copy.copy(obj)
    object.__setattr__(obj, name, value)
    return obj


class TestRoundFive(unittest.TestCase):
    """P1 to P3 of S2a's round five."""

    def test_apply_refuses_a_text_that_does_not_encode(self) -> None:
        """P1: every text `_operand_types` types, with its reason, index 0 (index 1 for the
        second operation), the lineage unchanged."""
        g8 = _origin("G8")
        n, c0, c1, s = "Nudge/outcome", "Nudge/outcome#0", "Nudge/outcome#1", SURROGATE
        d, tusk = Deterministic("took"), _lit("tusk", "w")
        name = _forced(tusk.predicate.name, "value", s)
        rows: List[Tuple[str, Any, int, str]] = [
            ("node", (P.SetDistribution(s, c1, d),), 0, P.MISSING_ADDRESS),
            ("case", (P.SetDistribution(n, s, d),), 0, P.MISSING_ADDRESS),
            ("keep", (P.MergeCases(n, s, c0),), 0, P.MISSING_ADDRESS),
            ("drop", (P.MergeCases(n, c1, s),), 0, P.MISSING_ADDRESS),
            ("id", (P.RestoreCase(n, s),), 0, P.MISSING_ADDRESS),
            ("a drop key", (P.RemoveCase(n, c0, (s,)),), 0, P.DROP_KEYS),
            ("an argument", (P.NarrowCase(n, c0, _lit("tusk", s)),), 0, P.BAD_ATOM),
            ("an argument of an added atom", (P.AddCase(n, (_lit("tusk", s),), d),), 0,
             P.BAD_ATOM),
            ("a predicate's name", (P.WidenCase(n, c0, LiftedLiteral(_forced(
                tusk.predicate, "name", name), True)),), 0, P.BAD_ATOM),
            ("an equality's parameter", (P.NarrowCase(n, c0, _forced(
                ParameterEquals("w", "mor1"), "parameter", s)),), 0, P.BAD_ATOM),
            ("an equality's constant", (P.SplitCase(n, c1, _forced(
                ParameterEquals("w", "mor1"), "constant", s), d),), 0, P.BAD_ATOM),
            ("a label", (P.SetDistribution(n, c1, _forced(d, "label", s)),), 0,
             P.UNKNOWN_NAME),
            ("a then label", (P.AddCase(n, (), _forced(Bernoulli("kappa", "slid", "took"),
                                                       "then_label", s)),), 0, P.UNKNOWN_NAME),
            ("an else label", (P.SetDistribution(n, c1, _forced(
                Bernoulli("kappa", "slid", "took"), "else_label", s)),), 0, P.UNKNOWN_NAME),
            ("a parameter name", (P.SetDistribution(n, c1, _forced(
                Bernoulli("kappa", "slid", "took"), "p", s)),), 0, P.UNKNOWN_NAME),
            ("the second operation", (P.MoveCase(n, c0, 1), P.MoveCase(n, s, 0)), 1,
             P.MISSING_ADDRESS),
        ]
        for what, ops, index, reason in rows:
            with self.subTest(place=what):
                frozen = copy.deepcopy(g8)
                with self.assertRaises(P.PatchRefused) as e:
                    P.apply(g8, ops)
                self.assertEqual((e.exception.reason, e.exception.index), (reason, index),
                                 e.exception.message)
                self.assertEqual(g8, frozen)

    def test_a_stored_log_with_a_text_that_does_not_encode(self) -> None:
        """P1: the reader types the operations before it computes the id: `log_mismatch`."""
        _, data = _fuzz_log()
        for path in (("node",), ("case",), ("atom", "literal", "args", 0)):
            with self.subTest(path=path):
                bad = copy.deepcopy(data)
                place = bad["entries"][0]["operations"][0]
                for k in path[:-1]:
                    place = place[k]
                place[path[-1]] = SURROGATE
                with self.assertRaises(P.PatchRefused) as e:
                    P.lineage_from_json(C.base_document("G8"), bad)
                self.assertEqual(e.exception.reason, P.LOG_MISMATCH)
                self.assertIn("not of its type", e.exception.message)

    def test_open_lineage_three_values(self) -> None:
        """P1 and P2: a text that does not encode, a skill named `state` or `problem`, a
        container that holds itself: `existing_check`, index None."""
        note = C.base_document("G8")
        note["domain"]["parameters"][0]["note"] = SURROGATE
        key = C.base_document("G8")
        key["problem"][SURROGATE] = 1
        named = {}
        for scope in ("state", "problem"):
            named[scope] = C.base_document("G8")
            named[scope]["domain"]["skills"][2]["name"] = scope
        a_list = C.base_document("G8")
        loop: List[Any] = []
        loop.append(loop)
        a_list["problem"]["x"] = loop
        a_dict = C.base_document("G8")
        inner: Dict[str, Any] = {}
        inner["self"] = inner
        a_dict["domain"]["skills"][0]["y"] = inner
        shared = C.base_document("G8")           # held twice, not by itself: not refused so
        twice: List[Any] = ["a"]
        shared["problem"]["x"] = [twice, twice]
        rows = [("a note", note, "not a document"), ("a key", key, "not a document"),
                ("skill state", named["state"], "reserved"),
                ("skill problem", named["problem"], "reserved"),
                ("a list", a_list, "not a document"), ("a dict", a_dict, "not a document"),
                ("held twice", shared, "")]
        for what, doc, message in rows:
            with self.subTest(case=what):
                with self.assertRaises(P.PatchRefused) as e:
                    P.open_lineage(doc)
                self.assertEqual((e.exception.reason, e.exception.index),
                                 (P.EXISTING_CHECK, None))
                self.assertIn(message, e.exception.message)
                if what == "held twice":
                    self.assertNotIn("not a document", e.exception.message)

    def test_a_rolled_back_refit_in_a_log(self) -> None:
        """P3: the reader refuses a refit stamp with the status `rolled back`."""
        _, data = _fuzz_log()
        bad = copy.deepcopy(data)
        bad["refits"][0]["stamp"]["status"] = P.ROLLED_BACK
        with self.assertRaises(P.PatchRefused) as e:
            P.lineage_from_json(C.base_document("G8"), bad)
        self.assertEqual(e.exception.reason, P.LOG_MISMATCH)
        self.assertIn("rolled back", e.exception.message)


class TestStructureDigestKeys(unittest.TestCase):
    """R3: an absent `parameters` key stays absent."""

    def test_absent_and_empty_differ(self) -> None:
        absent = C.base_document("G8")
        del absent["domain"]["parameters"]
        empty = C.base_document("G8")
        empty["domain"]["parameters"] = []
        self.assertNotEqual(P.structure_digest(absent), P.structure_digest(empty))
        self.assertEqual(P.structure_digest(absent), _structure(absent))
        self.assertEqual(P.structure_digest(empty), _structure(empty))


class TestCheckersCatch(unittest.TestCase):
    """R4: each comparison of `compare_meaning` and `compare_tables` fails on a wrong graph
    side (a graph function replaced by one that returns a wrong value)."""

    def _wrong(self, name: str, wrap: Any, check: Any) -> None:
        import pomdp.graph as graph_module
        from unittest import mock
        real = getattr(graph_module, name)
        with mock.patch.object(graph_module, name, wrap(real)):
            with self.assertRaises(AssertionError):
                check(*C.base_model("jam"))

    def test_compare_meaning(self) -> None:
        def flip_applicable(real: Any) -> Any:
            return lambda *a: dataclasses.replace(real(*a), applicable=not real(*a).applicable)

        def wrong_outcome_case(real: Any) -> Any:
            def f(*a: Any) -> Any:
                found = real(*a)
                if found.outcome_case is None:
                    return found
                return dataclasses.replace(found, outcome_case=found.outcome_case + 1)
            return f

        def wrong_channel_case(real: Any) -> Any:
            return lambda *a: real(*a) + 1

        def wrong_initial(real: Any) -> Any:
            return lambda *a: tuple(real(*a))[:-1]
        self._wrong("evaluate", flip_applicable, C.compare_meaning)
        self._wrong("evaluate", wrong_outcome_case, C.compare_meaning)
        self._wrong("selected_case", wrong_channel_case, C.compare_meaning)
        self._wrong("initial", wrong_initial, C.compare_meaning)

    def test_compare_tables(self) -> None:
        def wrong_initial(real: Any) -> Any:
            return lambda *a: tuple(real(*a))[:-1]
        self._wrong("initial", wrong_initial, C.compare_tables)
        from unittest import mock
        real = C.reference_closure
        with mock.patch.object(C, "reference_closure",
                               lambda *a: list(real(*a)) + [frozenset({("open", ("nowhere",))})]):
            with self.assertRaises(AssertionError):
                C.compare_tables(*C.base_model("jam"))


# ── items 6, 7, 9 and 10 on every step of every sequence (decision 11) ─────────────────────
def _same_as_tracker(case: unittest.TestCase, lineage: P.Lineage, t: Tracker) -> None:
    case.assertEqual(lineage.head, t.head)
    case.assertEqual(lineage.text, _key(t.doc))
    case.assertEqual(lineage.live, tuple((n, tuple(t.ids[n])) for n in t.nodes))
    case.assertEqual({s.id: (s.node, json.loads(s.content), s.followed_by, s.merged_into,
                             s.entry, s.dropped) for s in lineage.retired},
                     {k: (v[0], v[1], v[2], v[3], v[4], v[5]) for k, v in t.retired.items()})
    case.assertEqual(dict(lineage.split_from), t.split_from)
    case.assertEqual(dict(lineage.history), t.history)


def _recount(case: unittest.TestCase, before: Dict[str, Any], after: Dict[str, Any],
             res: Any, nodes: List[str]) -> None:
    """Item 7 by recount: the written parents, the size, `changes_structure`, the other lists."""
    before_edges, after_edges = written_edges(_model(before)[0]), written_edges(_model(after)[0])
    case.assertEqual(res.parents_added, after_edges - before_edges)
    case.assertEqual(res.parents_removed, before_edges - after_edges)

    def size(d: Dict[str, Any]) -> Tuple[int, int, int]:
        lists = [c for s in d["domain"]["skills"] for c in [s.get("outcome_cases") or []]
                 + list((s.get("observation_cases") or {}).values())]
        effects = sum(len(s.get("effects") or []) + sum(
            len(o.get("effects") or []) for o in s.get("outcomes") or [])
            for s in d["domain"]["skills"])
        return (sum(len(x) for x in lists), sum(len(c["when"]) for x in lists for c in x),
                effects)
    case.assertEqual(dataclasses.astuple(res.size),
                     tuple(a - b for a, b in zip(size(after), size(before))))
    case.assertEqual(res.changes_structure, _structure(after) != _structure(before))
    a, b = after, before
    for node in nodes:
        a, b = _without_list(a, node), _without_list(b, node)
    case.assertEqual(a, b)


_SEQ: Dict[str, Any] = {}


def _sequences() -> List[Tuple[str, int, Any]]:
    """The sequences of the budget: per base model `C.sequence_count()`, lengths 2 to 5 drawn
    from `seed_for(base, "seq-length", index)`."""
    if "all" not in _SEQ:
        out = []
        for base in C.bases():
            for index in range(C.sequence_count()):
                length = 2 + C.seed_for(base, "seq-length", index) % 4
                out.append((base, index, C.sequence(base, index, length)))
        _SEQ["all"] = out
    return _SEQ["all"]  # type: ignore[no-any-return]


class TestSequences(unittest.TestCase):
    """Gate items 6, 7, 9 and 10 on every step of every generated sequence, against the
    tracker; then every sequence stated as one patch."""

    def test_every_step_against_the_tracker(self) -> None:
        counts: collections.Counter = collections.Counter()
        for base, index, walk in _sequences():
            origin = C.base_document(base)
            interface = interface_of(*_model(origin))
            lineage, tracker = _origin(base), Tracker(origin)
            _same_as_tracker(self, lineage, tracker)
            seen = {lineage.text: lineage.head}
            for entry in walk.entries:
                with self.subTest(base=base, index=index, entry=entry.id[:12]):
                    ops_json = [P.operation_to_json(op) for op in entry.operations]
                    frozen = copy.deepcopy(lineage)
                    before = lineage.document()
                    res = P.apply(lineage, entry.operations)
                    self.assertEqual(lineage, frozen)
                    stones = dict(tracker.retired)
                    following = tracker.copy()
                    self.assertTrue(following.step(ops_json))
                    # item 7
                    self.assertEqual(res.text, _key(following.doc))
                    self.assertTrue(_t10_accepts(following.doc, interface))
                    _recount(self, before, following.doc, res, [j["node"] for j in ops_json])
                    # item 6
                    self.assertEqual(res.entry, following.head)
                    self.assertEqual(res.id_map.created, tuple(following.created))
                    self.assertEqual(res.id_map.retired, tuple(following.retired_now))
                    self.assertEqual(res.id_map.restored, tuple(following.restored))
                    one = P.commit(lineage, res, STAMP)
                    _same_as_tracker(self, one, following)
                    # item 10: a restored id
                    for c in res.id_map.restored:
                        self.assertIn(c, dict(one.live)[stones[c][0]])
                        self.assertIsNone(one.tombstone(c))
                        h = one.history_of(c)
                        self.assertEqual(h[-1], res.entry)
                        self.assertIn(stones[c][4], h[:-1])
                        counts["restores"] += 1
                        counts["restores of a merged case"] += stones[c][3] is not None
                    # the inverse, committed on a branch
                    undo = P.apply(one, res.inverse)
                    two = P.commit(one, undo, STAMP)
                    self.assertEqual(two.text, _key(before))
                    self.assertEqual(build_graph(*_model(two.document())).to_json(),
                                     build_graph(*_model(before)).to_json())
                    self.assertEqual(two.live, lineage.live)
                    self.assertEqual(len(two.entries), len(lineage.entries) + 2)
                    self.assertEqual(two.entries[-2], one.entries[-1])
                    self.assertNotEqual(two.head, lineage.head)
                    for c in res.id_map.created:
                        self.assertIsNotNone(two.tombstone(c))
                    for c in following.touched:
                        self.assertEqual(two.history_of(c)[-2:], (res.entry, undo.entry))
                    back = following.copy()
                    self.assertTrue(back.step([P.operation_to_json(op) for op in res.inverse]))
                    _same_as_tracker(self, two, back)
                    counts["steps"] += 1
                    counts["inverses"] += 1
                    # equal content, different heads
                    if one.text in seen:
                        self.assertNotEqual(seen[one.text], one.head)
                        counts["equal-document pairs"] += 1
                    seen.setdefault(one.text, one.head)
                    lineage, tracker = one, following
            data = json.loads(json.dumps(P.lineage_to_json(lineage)))
            self.assertEqual(P.lineage_from_json(origin, data), lineage)
            self.assertEqual(lineage.text, walk.text)
            counts["sequences"] += 1
        self.assertGreater(counts["sequences"], 0)
        self.assertGreater(counts["equal-document pairs"], 0)
        _REPORT["sequence walk"] = dict(counts)
        if not C.full_run():
            self.assertEqual(dict(counts), SEQUENCE_COUNTS)

    def test_every_sequence_as_one_patch(self) -> None:
        counts: collections.Counter = collections.Counter()
        for base, index, walk in _sequences():
            with self.subTest(base=base, index=index):
                origin = _origin(base)
                rename: Dict[str, str] = {}
                ops_json: List[Dict[str, Any]] = []
                for entry in walk.entries:
                    for i, op in enumerate(entry.operations):
                        j = P.operation_to_json(op)
                        for field in ("case", "keep", "drop", "id"):
                            if field in j and j[field] in rename:
                                j[field] = rename[j[field]]
                        rename[f"{entry.id}.{i}"] = f"new:{len(ops_json)}"
                        ops_json.append(j)
                ops = tuple(P.operation_from_json(j) for j in ops_json)
                res = P.apply(origin, ops)
                self.assertEqual(res.text, walk.text)
                tracker = Tracker(C.base_document(base))
                self.assertTrue(tracker.step(ops_json))
                one = P.commit(origin, res, STAMP)
                _same_as_tracker(self, one, tracker)
                ids = {c: f"{res.entry}.{n[4:]}" for c, n in rename.items()}
                self.assertEqual(one.live, tuple((n, tuple(ids.get(c, c) for c in cs))
                                                 for n, cs in walk.live))
                two = P.commit(one, P.apply(one, res.inverse), STAMP)
                self.assertEqual(two.text, origin.text)
                self.assertEqual(two.live, origin.live)
                counts["one-patch sequences"] += 1
                # item 9: a refused operation inserted at each position. The sample's refused
                # merge is refused at the origin, but another operation of the patch can make
                # it valid; so the strict assertion is made with an operation refused in every
                # context (an address no patch can create), and the sample's operation is
                # checked wherever it is refused.
                frozen = copy.deepcopy(origin)
                never = P.SetDistribution(ops[0].node, ops[0].node + "#999",
                                          Deterministic("x"))
                sample = _ATOMICITY_OP(base)
                for position in range(len(ops) + 1):
                    with self.assertRaises(P.PatchRefused) as e:
                        P.apply(origin, ops[:position] + (never,) + ops[position:])
                    self.assertEqual((e.exception.reason, e.exception.index),
                                     (P.MISSING_ADDRESS, position))
                    self.assertEqual(origin, frozen)
                    counts["atomicity insertions"] += 1
                    try:
                        P.apply(origin, ops[:position] + (sample,) + ops[position:])
                        counts["sample merge accepted in context"] += 1
                    except P.PatchRefused:
                        counts["sample merge refused in context"] += 1
                    self.assertEqual(origin, frozen)
                self.assertEqual(P.apply(origin, ops).entry, res.entry)
        self.assertGreater(counts["one-patch sequences"], 0)
        _REPORT["one patch"] = dict(counts)
        if not C.full_run():
            self.assertEqual(dict(counts), ONE_PATCH_COUNTS)


def _ATOMICITY_OP(base: str) -> Any:
    """The refused operation inserted for item 9: the first refused candidate of the base's
    `merge_cases` sample (a merge whose `drop` does not stand directly before `keep`)."""
    return samples(base)["merge_cases"][1][0][0]


#: The default run's counts (the opt-in run is reported, not pinned).
SEQUENCE_COUNTS = {"steps": 206, "inverses": 206, "sequences": 60, "restores": 6,
                   "restores of a merged case": 3, "equal-document pairs": 23}
ONE_PATCH_COUNTS = {"one-patch sequences": 60, "atomicity insertions": 266,
                    "sample merge refused in context": 261,
                    "sample merge accepted in context": 5}


# ── imports ─────────────────────────────────────────────────────────────────────────────────
class TestImports(unittest.TestCase):

    def test_patch_imports(self) -> None:
        tree = ast.parse((ROOT / "pomdp" / "patch.py").read_text(encoding="utf-8"))
        roots = set()
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module or "")
        roots = {n.split(".")[0] for n in names}
        self.assertEqual(roots - {"__future__", "copy", "dataclasses", "hashlib", "json", "re",
                                  "fractions", "typing", "shared", "pomdp"}, set())
        pomdp = {n for n in names if n.startswith("pomdp")}
        self.assertEqual(pomdp - {"pomdp.fit", "pomdp.generation", "pomdp.graph",
                                  "pomdp.ground"}, set(), pomdp)
        fit = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
               and n.module == "pomdp.fit"]
        self.assertEqual([a.name for n in fit for a in n.names], ["Site"])

    def test_exports(self) -> None:
        import pomdp
        import pomdp.repair
        for name in ("Lineage", "Applied", "PatchRefused", "PatchStamp", "SplitCase",
                     "MergeCases", "NarrowCase", "WidenCase", "SetDistribution", "AddCase",
                     "RemoveCase", "RestoreCase", "MoveCase", "open_lineage",
                     "written_document", "structure_digest", "lineage_to_json",
                     "lineage_from_json", "record_refit"):
            self.assertIs(getattr(pomdp, name), getattr(P, name))
        self.assertNotIn("apply", pomdp.__all__)
        self.assertIs(pomdp.commit, pomdp.repair.commit)


#: The default run's (pairs within a walk, pairs across the sequences of a base).
EQUAL_CONTENT_PAIRS = (23, 52)
_REPORT: Dict[str, Any] = {}


def tearDownModule() -> None:
    import os
    path = os.environ.get("MAAOS_T12_REPORT")
    if path:
        pathlib.Path(path).write_text(json.dumps(_REPORT, indent=1, default=str),
                                      encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
