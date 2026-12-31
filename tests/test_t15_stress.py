"""T15, amendment A.19: the made-up run of `tests.t15_stress` at a small size, with every kind of row.

`MAAOS_T15_FULL=1` makes the small set, and takes it through the steps as processes of their own, with
the kills.
The set at the size of the final run is only made by the commands of `tests.t15_stress`."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest import mock

from pomdp import changes as H
from pomdp import deployment as DP
from pomdp import patch as P
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_stats as T
from tests import t15_stress as S
from tests import test_t15_integrity as X

Json = Dict[str, Any]
LOOKS = [10, 20, 40]
#: The starts of the small set, by the first letter that `X.benchmark_of` reads, and their streams.
#: What `e0` makes impossible another effect allows, and what `b0` does a relaxation.
STARTS = {"n0": ("null", "true", 2), "e0": ("E", "R3:CooperateOpen:opened:+:open(door)", 1),
          "b0": ("B", "R1:Goto/outcome:agent=B", 2)}
OFFLINE = ["START", "P", "S0", "S1", "S1h"]


def protocol() -> Json:
    """A final run of five units in the form of the registered one: a null start with twelve arms and
    with ten, a start of stratum E with fourteen, one of stratum B with twelve and with nine."""
    documents = {s.id: s.sha256 for s in D.starts()}
    units: List[Json] = []
    for name, (stratum, _, streams) in STARTS.items():
        for k in range(streams):
            asks = ["L", "H0", "H1"] if k == 0 else ["H1"] if stratum == "null" else []
            units.append({"unit": len(units), "start": name, "stream": k, "arms": [
                *OFFLINE, *asks, "T", *(D.CONTRAST if stratum == "E" else ()), *D.FACTORS]})
    return {
        "format": V.RAW_FORMAT, "sources": I.sources(), "set": D.FINAL, "budget": D.BUDGET,
        "true": documents["true"], "looks": LOOKS, "evaluation": {"10": 5, "20": 5, "40": 20},
        "held_out": 25, "units": units, "open_loop": 20, "settings": D.settings().digest(),
        "open_loop_arms": ["S1"], "uncalibrated": {},
        "starts": {name: {"stratum": stratum, "gated": stratum != "null", "null": stratum == "null",
                          "relevant": stratum != "null", "document": documents[id_]}
                   for name, (stratum, id_, _) in STARTS.items()},
        "selection": {"starts": 1, "units": 1, "confirmatory": False}}


def small(folder: Path, scale: S.Scale = S.SMALL) -> S.Place:
    """The small set with a manifest that asks for it."""
    p = protocol()
    small_: Dict[str, List[str]] = {}
    for cell in T.secondary_cells(V.designs(p)):
        if T.every_time(cell) is not None:
            small_.setdefault(cell.item, []).append(cell.null)
    p["uncalibrated"] = {item: f"no evaluable replication under {', '.join(nulls)}"
                         for item, nulls in small_.items()}
    b = X.benchmark_of(p)
    b["seeds"]["evaluation indices by look"] = {"10": [0, 4], "20": [100, 104], "40": [1_000, 1_019]}
    b["refitting"]["scheduled looks"], b["held-out"]["episodes"] = LOOKS, p["held_out"]
    b["units"]["final"]["stream options of a planning-relevant start"] = [1, 30, 40]
    b["reference policy"]["sha256"] = DP.sha256((D.PROTOCOL / D.REFERENCE).read_bytes())
    text = DP.canonical({"manifest": b, "protocol": p}).decode()
    for name, (_, id_, _) in STARTS.items():
        text = text.replace(json.dumps(name), json.dumps(id_))
    both = json.loads(text)
    manifest = DP.canonical(both["manifest"]) + b"\n"
    return S.build(folder, manifest, {**both["protocol"], "benchmark": DP.sha256(manifest)}, scale)


def fired(*_: Any, **__: Any) -> Any:
    raise AssertionError("a registered seed was asked for")


#: The doors to the seeds and the streams of the registered sets.
REGISTERED = ((D, "_seed"), (D, "seed_label"), (I, "label_seed"), (T, "analysis_stream"),
              (I, "registered_stream"), (D, "generated_episodes"), (D, "generated_model"))
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
EVERY = {name: 1 for name in S.EVERY_KIND}


@unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
class TestTheSmallSet(unittest.TestCase):
    """Built, assembled, evaluated and verified once, with every door to a registered seed shut."""
    place: S.Place
    said: Json

    @classmethod
    def setUpClass(cls) -> None:
        folder = Path(tempfile.mkdtemp(prefix="t15-stress-"))
        cls.addClassCleanup(shutil.rmtree, folder)
        for module, name in REGISTERED:
            cls.enterClassContext(mock.patch.object(module, name, fired))
        cls.place = small(folder / "set")
        S.assemble(cls.place)
        cls.said = S.evaluate(cls.place)

    def test_the_verifier_accepts_it_to_its_last_check(self) -> None:
        """Its report is made after the last check, and nothing of the run is left out of it."""
        report, protocol = self.said["report"], self.place.protocol()
        due = sum(len(u["arms"]) for u in protocol["units"])
        self.assertEqual((report["set"], report["mode"]), (D.FINAL, "production"))
        self.assertEqual((report["unit arms"], report["policy files read"]), (due, report["policies"]))
        self.assertEqual(set(report["gates"]), {"G-CP", "G-CN"})
        self.assertIn(I.manifest_name("metrics"), self.said["files"])

    def test_it_has_every_kind_of_row(self) -> None:
        found = S.properties(self.place, EVERY, {
            "unit-arms": 57, "unit-arms out of the order of the protocol": 0, "incomplete units": 4,
            "learning episodes of an arm that learns, at least": LOOKS[-1],
            "looks of an arm that learns, at least": len(LOOKS)})
        self.assertGreater(found["deployed models"], len(STARTS) + 1)

    def test_no_registered_seed_can_be_asked_for(self) -> None:
        """The doors that `setUpClass` shut are those that the seeds come through."""
        for ask in (lambda: D.learning_seed(D.FINAL, 0, 0, D.FINAL), lambda: D.held_out_seed(
                D.FINAL, 0, 0, D.FINAL), lambda: D.evaluation_seed(D.VALIDATION, 0, 0, D.VALIDATION),
                    lambda: D.generated_seed(D.GENERATED[D.FINAL].models[0], 0, D.FINAL)):
            with self.assertRaisesRegex(AssertionError, "registered seed"):
                ask()

    def without(self, name: str, keep: Callable[[Json], Optional[Json]]) -> S.Place:
        """The set again with other lines in one raw file; the policies are the same files."""
        out = S.Place(Path(tempfile.mkdtemp(prefix="t15-stress-")))
        self.addCleanup(shutil.rmtree, out.folder)
        shutil.copytree(self.place.raw, out.raw)
        shutil.copytree(self.place.live, out.live)
        (out.run / "blobs").symlink_to(self.place.run / "blobs")
        path = I.stored(out.raw, name)
        kept = [y for _, x in S.rows(out.raw, name) if (y := keep(x)) is not None]
        self.assertEqual(path.suffix, ".gz")
        path.write_bytes(gzip.compress(b"".join(DP.canonical(x) + b"\n" for x in kept)))
        return out

    def test_a_set_that_lacks_a_kind_is_refused(self) -> None:
        """Counted from the raw files: what is taken out of them is missed by its name."""
        def no_failed_look(x: Json) -> Json:
            return {**x, "looks": [k for k in x["looks"] if k["failed"] is None]} if (
                x["arm"] == "P-nx") else x

        def no_class_b(x: Json) -> Json:
            return {**x, "faults": [f for f in x["faults"] if f[1] != "B"]} if x["arm"] == "S1-nx" else x

        def no_withdrawal(x: Json) -> Json:
            return {**x, "bodies": [b for b in x["bodies"] if not isinstance(b, dict)
                                    or b.get("category") != "W"]}
        for name, keep, missed in (
                ("unit_arms.jsonl", no_failed_look, "failed looks, P-nx: 0, at least 1"),
                ("unit_arms.jsonl", no_class_b, "faults of class B, S1-nx: 0, at least 1"),
                ("unit_arms.jsonl", lambda x: {**x, "complete": True}, "incomplete units, H1 alone: 0"),
                ("deployments.jsonl", no_withdrawal, "events, W: 0, at least 1"),
                ("open_loop.jsonl", lambda x: x if x["refused"] is None else None,
                 "units of the open loop of a refused model: 0")):
            with self.subTest(missed), self.assertRaisesRegex(S.StressError, missed):
                S.properties(self.without(name, keep), EVERY)

    def test_a_unit_out_of_its_order_or_missing_is_refused(self) -> None:
        exactly = {"unit-arms": 57, "unit-arms out of the order of the protocol": 0}
        lacks = self.without("unit_arms.jsonl", lambda x: None if (
            x["unit"], x["arm"]) == (1, "S1") else x)
        with self.assertRaisesRegex(S.StressError, "unit-arms: 56, not 57; unit-arms out of the order"):
            S.properties(lacks, {}, exactly)
        other = {"S1": "S1h", "S1h": "S1"}
        swapped = self.without("unit_arms.jsonl", lambda x: {**x, "arm": other.get(x["arm"], x["arm"])})
        with self.assertRaisesRegex(S.StressError, "of the protocol: 10, not 0"):
            S.properties(swapped, {}, exactly)

    def test_the_full_set_asks_for_what_the_small_one_lacks(self) -> None:
        with self.assertRaises(S.StressError) as refused:
            S.properties(self.place, S.AT_LEAST, S.EXACTLY)
        for lacks in ("deployments: ", "texts: ", "deployed models: ", "policies: ", "units: 5, not 1103",
                      "bytes of the largest unit: ", "units that are not registered: 110"):
            self.assertIn(lacks, str(refused.exception))


class TestTheChoices(unittest.TestCase):
    def test_an_added_effect_is_no_tested_change(self) -> None:
        """What undoes the removal of most starts is an added effect. An arm that tests takes it when a
        record forces it, and never as a tested change; a historical arm may choose it."""
        start = next(s for s in D.starts() if s.id == STARTS["e0"][1])
        effect, = D.direct_witness(start)[0]
        self.assertEqual({type(op) for op in effect}, {P.AddEffect})
        made = S.Start(S.World(S.SMALL), start.id, start.document, 4)
        head = made.bench.project(())
        self.assertEqual((made.repair, made.tested_repair), ([effect], []))
        self.assertIsNone(made.admitted(head, H.TESTED, effect))
        self.assertIsNotNone(made.admitted(head, "historical", effect))
        self.assertIsNotNone(made.admitted(head, H.TESTED, made.firm[0]))
        for arm, due in (("S0", [effect]), ("S1", [])):
            self.assertEqual(S.Learner(arm, made, 1).first, due)


class TestTheFullSet(unittest.TestCase):
    def test_its_incomplete_units_are_twelve_of_every_kind(self) -> None:
        relevant = json.loads((D.DESIGN / D.STUDY_INPUT).read_bytes())["starts"]
        units = {u["unit"]: u for u in (x.to_json() for x in D.with_added(
            D.final_units([s["start"] for s in relevant], 30)))}
        starts = {s.id: {"null": s.group == D.NULL} for s in D.starts()}
        lost = S.lost_arms(list(units.values()), starts)
        self.assertEqual(len(lost), S.EXACTLY["incomplete units"])
        together = [len(units[u]["arms"]) for u, (arms, _) in lost.items() if len(arms) > 1]
        self.assertEqual(sorted(together), [12, 14])
        self.assertEqual({arms for arms, _ in lost.values() if len(arms) == 1},
                         {("H1",), ("L",), ("H0",)})
        self.assertEqual({(len(units[u]["arms"]), starts[units[u]["start"]]["null"]) for u in lost},
                         {(10, True), (12, True), (12, False), (14, False)})
        for unit, (arms, at) in lost.items():
            self.assertTrue(set(arms) <= set(units[unit]["arms"]) and at < I.ROUNDS)


@unittest.skipUnless(FULL, "opt-in: MAAOS_T15_FULL=1")
class TestTheProcesses(unittest.TestCase):
    def test_the_steps_are_watched_and_a_killed_one_gives_the_same_files(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="t15-stress-"))
        self.addCleanup(shutil.rmtree, folder)
        place = small(folder / "set")
        for step in ("assemble", "evaluate"):
            measured = S.told(place, step, S.watched(place, step))
            self.assertGreater(measured["most address space"], measured["most resident"])
            self.assertTrue(measured["within 2 GiB resident"])
        said = S.told(place, "kill", S.kills(place))
        self.assertEqual([x["exit"] for x in said["cuts"]], [-9, -9, -9])
        self.assertEqual(said["files"], S.hashes(place.raw))
        self.assertEqual(set(S.report(place)["steps"]), {"assemble", "evaluate", "kill"})
