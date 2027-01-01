"""The protocol of T16A (`tests/t16a_inputs.py`): it loads, and every alteration is refused.

Nothing here opens a file under `docs/thesis/results/t14` or `docs/thesis/results/t15`: the
identities are compared with the tree of git, which holds them by name.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

from pomdp.patch import OPERATIONS
from tests import t16a_inputs as I
from tests.t13_runs import door_injections
from tests.t15_integrity import MANIFESTS

ROOT = Path(__file__).resolve().parents[1]
#: The protocol is never edited after its commit: a correction is a new file beside it.
SHA256 = "912051eba2b76c8b022ccc9a6e71f5145a84052585acf89cd111c7a49d49b3b2"


def objects(value: Any, where: Tuple[Any, ...] = ()) -> Iterator[Tuple[Any, ...]]:
    """The place of every object in the value."""
    if isinstance(value, dict):
        yield where
        for k, v in value.items():
            yield from objects(v, (*where, k))
    elif isinstance(value, list):
        for n, v in enumerate(value):
            yield from objects(v, (*where, n))


def at(value: Any, where: Tuple[Any, ...]) -> Any:
    for k in where:
        value = value[k]
    return value


class ProtocolTest(unittest.TestCase):
    protocol: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = I.load()

    def refused(self, alter: Callable[[Dict[str, Any]], Any], reason: str) -> None:
        protocol = copy.deepcopy(self.protocol)
        alter(protocol)
        self.assertNotEqual(protocol, self.protocol)
        with self.assertRaisesRegex(I.Refused, reason):
            I.validated(protocol)

    def field(self, p: Dict[str, Any], deliverable: str, name: str) -> Dict[str, Any]:
        return next(f for f in p["deliverables"][deliverable]["fields"] if f["field"] == name)


class TheCommittedFile(ProtocolTest):
    def test_it_loads_and_validates(self) -> None:
        self.assertEqual(self.protocol["format"], I.FORMAT)
        self.assertEqual([self.protocol["populations"][d]["expected"] for d in ("D1", "D2", "D4")],
                         [3700, 600, 2])
        self.assertEqual(self.protocol["release_D8"]["status"], "conditional; not released")

    def test_its_sha256_is_pinned(self) -> None:
        self.assertEqual(hashlib.sha256(I.PROTOCOL.read_bytes()).hexdigest(), SHA256)

    def test_the_blobs_and_sizes_are_those_of_the_committed_tree(self) -> None:
        out = subprocess.run(
            ["git", "ls-tree", "-r", "-l", "HEAD", I.RESULTS + "t14", I.RESULTS + "t15"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
        tree = {path: meta.split()[2:] for meta, path in
                (line.split("\t") for line in out.splitlines())}
        for x in self.protocol["inputs"]:
            with self.subTest(x["key"]):
                self.assertEqual([x["blob"], str(x["size"])], tree[x["path"]])

    def test_the_gated_injections_are_the_new_ones_of_the_harness(self) -> None:
        new = [i.start.id for i in door_injections("wedge") if i.start.role == "new"]
        self.assertEqual(self.protocol["populations"]["D2"]["injections"], new)

    def test_the_sealed_members_are_those_of_the_manifests(self) -> None:
        self.assertEqual({k: tuple(n.removesuffix(".gz") for n in v) for k, v in I.MEMBERS.items()},
                         {k: tuple(n.removesuffix(".gz") for n in v) for k, v in MANIFESTS.items()})

    def test_every_field_has_the_key_of_its_row(self) -> None:
        for d, x in self.protocol["deliverables"].items():
            with self.subTest(d):
                self.assertEqual({r["per"] for r in x["rows"]}, {f["per"] for f in x["fields"]})

    def test_no_path_of_a_machine_and_no_address(self) -> None:
        text = I.PROTOCOL.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"/home/|/Users/|[A-Za-z]:\\|\w@\w", text))


class Refusals(ProtocolTest):
    def test_an_unknown_key_at_any_level(self) -> None:
        places = list(objects(self.protocol))
        self.assertGreater(len(places), 400)
        protocol = copy.deepcopy(self.protocol)
        for where in places:
            at(protocol, where)["another key"] = "x"
            with self.subTest(where), self.assertRaises(I.Refused):
                I.validated(protocol)
            del at(protocol, where)["another key"]
        I.validated(protocol)

    def test_a_missing_part(self) -> None:
        for part in self.protocol:
            with self.subTest(part):
                self.refused(lambda p: p.pop(part), "missing")

    def test_a_missing_key_at_any_level(self) -> None:
        protocol = copy.deepcopy(self.protocol)
        for where in objects(self.protocol):
            for key in at(self.protocol, where):
                found = at(protocol, where)
                value = found.pop(key)
                with self.subTest((*where, key)), self.assertRaises(I.Refused):
                    I.validated(protocol)
                found[key] = value
        self.assertEqual(I.validated(protocol), self.protocol)

    def test_a_count_that_does_not_follow_from_its_rule(self) -> None:
        for d in ("D1", "D2", "D4"):
            with self.subTest(d):
                self.refused(lambda p: p["populations"][d].update(
                    expected=p["populations"][d]["expected"] - 1), "its rule gives")
        for d in ("D3", "D8"):
            with self.subTest(d):
                self.refused(lambda p: p["populations"][d].update(parent_expected=199),
                             "parent keys, the rule gives")
        self.refused(lambda p: p["populations"]["D2"]["streams"].pop(), "the factor is 20")
        self.refused(lambda p: p["populations"]["D4"]["units"].pop(), "the factor is 2")

    def test_an_input_without_an_identity(self) -> None:
        self.refused(lambda p: p["inputs"][0].pop("blob"), "missing")
        self.refused(lambda p: p["inputs"][0].update(blob="02aa"), "no identity")
        self.refused(lambda p: p["inputs"][0].update(published_sha256=None), "published sha256")

    def test_a_deliverable_without_its_required_fields(self) -> None:
        for d, names in I.REQUIRED.items():
            for name in names:
                with self.subTest((d, name)):
                    self.refused(lambda p: p["deliverables"][d]["fields"].remove(
                        self.field(p, d, name)), "without its required fields")

    def test_an_output_outside_the_scope(self) -> None:
        for path in (I.FOLDER + "d9.json", "docs/thesis/results/d1_final.json"):
            with self.subTest(path):
                self.refused(lambda p: p["outputs"]["results"][1].update(path=path),
                             "outside the Scope")
        self.refused(lambda p: p["outputs"].update(logs="docs/thesis/logs/"), "outside the Scope")

    def test_an_input_that_is_not_authorised(self) -> None:
        for path in ("t14/final_door.json", "t15/final/times_raw.json", "t13/final.json"):
            with self.subTest(path):
                self.refused(lambda p: p["inputs"][0].update(path=I.RESULTS + path),
                             "not an authorised input")

    def test_an_authorised_input_that_is_not_listed(self) -> None:
        for n in range(len(self.protocol["inputs"])):
            with self.subTest(n):
                self.refused(lambda p: p["inputs"].pop(n), "an authorised input is missing|files and")

    def test_a_member_replaced_by_a_path_with_another_suffix(self) -> None:
        for key in ("final/held_out.jsonl.gz", "validation/results.json"):
            name = key[:-3] if key.endswith(".gz") else key + ".gz"

            def alter(p: Dict[str, Any]) -> None:
                x = next(x for x in p["inputs"] if x["key"] == key)
                x.update(key=name, path=f"{I.RESULTS}t15/{name}")
            with self.subTest(key):
                self.refused(alter, "not an authorised input")

    def test_an_output_given_as_an_input(self) -> None:
        self.refused(lambda p: p["inputs"][0].update(path=I.FOLDER + "d1_final.json"),
                     "an output as an input")

    def test_an_input_given_as_an_output(self) -> None:
        self.refused(lambda p: p["outputs"]["results"][0].update(path=p["inputs"][0]["path"]),
                     "an input as an output")

    def test_the_output_of_a_deliverable(self) -> None:
        for path, reason in ((self.protocol["inputs"][0]["path"], "an input as its output"),
                             (I.FOLDER + "d1_other.json", "outside the Scope"),
                             (I.FOLDER + "d2_t14.json", "is not its output")):
            with self.subTest(path):
                self.refused(lambda p: p["deliverables"]["D1"].update(output=path), reason)
        self.refused(lambda p: p["outputs"]["results"][1].update(holds="D2"), "does not hold D2")

    def test_another_status_of_D8(self) -> None:
        self.refused(lambda p: p["release_D8"].update(status="released"), "D8 is conditional")

    def test_passes_against_their_dependencies(self) -> None:
        def one(p: Dict[str, Any], key: str) -> Dict[str, Any]:
            return next(x for x in p["passes"] if x["key"] == key)
        for alter in (lambda p: one(p, "d1").update(needs=["identity"]),
                      lambda p: one(p, "d2").update(needs=["preflight"]),
                      lambda p: one(p, "d8")["needs"].remove("d8_readiness"),
                      lambda p: one(p, "d3")["reads_outputs"].pop(),
                      lambda p: one(p, "d8_readiness")["needs"].pop()):
            self.refused(alter, "not its registered dependencies")

    def test_unknown_without_a_reason(self) -> None:
        for d, x in self.protocol["deliverables"].items():
            for f in x["fields"]:
                if f["class"] == "U":
                    with self.subTest((d, f["field"])):
                        self.refused(lambda p: self.field(p, d, f["field"]).update(reason=None),
                                     "class U has a reason")
        self.refused(lambda p: self.field(p, "D1", "i").update({"class": "U"}),
                     "class U has a reason")
        self.refused(lambda p: self.field(p, "D1", "routes_open_at_a_look")["reason"].update(
            gap="no time"), "closed list")

    def test_operation_kinds_that_differ_from_the_source(self) -> None:
        kinds: List[str] = [c.NAME for c in OPERATIONS]
        for other in (kinds[:-1], [*kinds, "tying"], [kinds[1], kinds[0], *kinds[2:]]):
            with self.subTest(other[:2]):
                self.refused(lambda p: p["operation_kinds"].update(closed_list=other),
                             "the operation kinds are not those")

    def test_a_stored_field_that_no_permission_opens(self) -> None:
        self.refused(lambda p: p["stored_fields"][0].update(file="final/held_out.jsonl.gz"),
                     "does not open it")
        self.refused(lambda p: p["stored_fields"][0].update(permission="P5b"), "is not for D1")

    def test_passes_out_of_order_or_without_their_records(self) -> None:
        self.refused(lambda p: p["passes"].append(p["passes"].pop(1)), "not before it")
        self.refused(lambda p: p["passes"][1]["records"].pop("completion"), "its records")
        self.refused(lambda p: p["passes"][2]["records"].update(run="preflight.run.json"),
                     "the names of the records")
        self.refused(lambda p: p["passes"].remove(next(
            x for x in p["passes"] if x["key"] == "d8_audit")), "one audit")
        self.refused(lambda p: p["passes"][5]["permissions"].append("P5b"), "not released")

    def test_text_that_is_not_strict_json(self) -> None:
        for text in ("", "[]", '{"format": 1, "format": 2}', '{"format": NaN}'):
            with self.subTest(text), self.assertRaises(I.Refused):
                I.parsed(text)
        self.assertEqual(I.parsed(json.dumps(self.protocol)), self.protocol)


if __name__ == "__main__":
    unittest.main()
