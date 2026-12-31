"""T15, amendment A.19: the raw files of a run are written and read unit by unit, with the same bytes.

The digests at the top are those that the code before the amendment gave for the same input. The
small runs are made up or are the committed development runs. An interruption is tried before the first
and the last call of every kind, with `MAAOS_T15_FULL=1` before each. The stored validation run is
opt-in."""
from __future__ import annotations

import collections
import contextlib
import gzip
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import tempfile
import time
import types
import unittest
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_runs as R
from tests import test_t15_integrity as made_up
from tests import test_t15_runs as runs
from tests.test_t15_integrity import evaluated
from tests.test_t15_runs import files, small

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
#: The folder of the stored validation run: `parts/`, `open/` and the rest. It is only read.
STORED = os.environ.get("MAAOS_T15_RUN", "")
MADE = I.MANIFESTS["metrics"]
LINED = tuple(name for name, lines in V.RAW_FILES.items() if lines)

#: What the code before A.19 gave: the evaluation of the two committed development runs and of a
#: made-up one, and their raw files made again from their rows, compressed and not.
BEFORE: Dict[str, Dict[str, str]] = {
    D.JAM: {
        "metrics.jsonl": "cbcc4fde04c35a2aa8d39450c5ee25036522fa1d13c346b6f3b404fc7f139f68",
        "held_out_metrics.jsonl": "c179566b211f99b814e2c31b444c458fe19f4b87ce264e2c5b4d37ba1686b6fb",
        "results.json": "f0dd1361a4bf5aecf309fc45a96087afaeff7446a4c23f5a16ae4240b34a4c1f",
        "deployments.jsonl": "486673dc7f72c5bcaf01fb4d39b20b61e9e257e2bb73907f9198e98694ebf651",
        "deployments.jsonl.gz": "ce41809995b2b4dd282e7580d2cbf98f98dbdefffc18fd0cd4ddf26998126d7d",
        "held_out.jsonl": "68958711d791a9b905d87fef703cefd4bd6ecee7c118bfdc1089793f7fbeb2f5",
        "held_out.jsonl.gz": "4dfbbbef70dde85b93a70ac08d5357f447a3f73a2df1b8bfba015f58f2bca71c",
        "open_loop.jsonl": "a99e34d55b482753e714d5f7861b62908c6e8594e7601de777a5e7f78858d74b",
        "open_loop.jsonl.gz": "50737fd08990395fd0c0ccff229cec4c24ba48e159c01a6386359a4ed467e875",
        "policies.jsonl": "e4dc699eb32b3707704a07abd0974ffc362dcafab88e78cafd7dd64aec4e1f1a",
        "policies.jsonl.gz": "de8417557d2dcc796215e89b65b5fa7a4fab99fd9b544c999706f16367a2c549",
        "protocol.json": "079495dc832e1c2c9bef3a2a0f314853badc0f6e53f9507fb93b697582d37c7e",
        "records.jsonl": "3a36612c53e7dbd8d16af209c360b80c5984b55761bce29d5fbf7cd22707071d",
        "records.jsonl.gz": "cb3eedd41615629124781c53c501645639848db63634f151c965832fb13f1ef7",
        "requests.jsonl": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "requests.jsonl.gz": "f61f27bd17de546264aa58f40f3aafaac7021e0ef69c17f6b1b4cd7664a037ec",
        "texts.jsonl": "13a8122da1e5a52e852460cbbb2b6d156cde4ae59f232a2484fb40cb01931535",
        "texts.jsonl.gz": "ff349dd958091ea2d60b53d58188fc442c42408a3f8e19f0251f51235636c8b0",
        "unit_arms.jsonl": "931de9f6b71c252eb0873c9ee14a2bbb3bb6b41520a4b793a6382b34b48f7bc9",
        "unit_arms.jsonl.gz": "1235efcfaa55ed660ad3f29e2b69a740855c9fab564814fce61e0bd94b110dd3",
    },
    D.WEDGE: {
        "metrics.jsonl": "42770bf0f2265064cad6056aa52d32b5628c109d8bd1e1478c29c761fc1d3c92",
        "held_out_metrics.jsonl": "e470d3503441a0bf5aace4e67f8adbc82d336c0a712f992fe07e8eb50a554399",
        "results.json": "8b2ea67c973bff840acfb392685cbae6b410b8bb77b0f55d06efd0bdb32d7b76",
        "deployments.jsonl": "cd52d68d5a8cdd7e030c43aa3103f388895ff2a013aa6c5fc00bffe78985f796",
        "deployments.jsonl.gz": "d8ab50f3784b332e6f417ce2a4bcae07c7acc8cd105bb6c1b27de0a7316d4279",
        "held_out.jsonl": "a149c08a62ac138ad8f3c746a0e6c760ee2099259232fff92e98762e38be1e07",
        "held_out.jsonl.gz": "e3da8a6a1b69683e531affb4a5ce05468b265332756f0efb9153cf96f0fd34d1",
        "open_loop.jsonl": "a99e34d55b482753e714d5f7861b62908c6e8594e7601de777a5e7f78858d74b",
        "open_loop.jsonl.gz": "50737fd08990395fd0c0ccff229cec4c24ba48e159c01a6386359a4ed467e875",
        "policies.jsonl": "a899b2e9d549608a28291d4bf96b3a51d2f7da0d0785711777208d399a4ca235",
        "policies.jsonl.gz": "7cf60a24fbde4a759305b9d556647f7e14e852dac2e520ec856c7d3b423d392e",
        "protocol.json": "7c0a1bcd4c40de0262d3347f1f0445c906610f0dbdc9d6c4b7419c875250183d",
        "records.jsonl": "ee3f7f0b326babb0fb7a1ee38a785ffa68b6dd9a906223493baa0cacfc12c752",
        "records.jsonl.gz": "8d03d133fd6f9a3f86bdc6fe55db409c454c25101893e36e80b3f06079480c9f",
        "requests.jsonl": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "requests.jsonl.gz": "f61f27bd17de546264aa58f40f3aafaac7021e0ef69c17f6b1b4cd7664a037ec",
        "texts.jsonl": "12ed06eab60a9bb026715daea31bce8492c2b1942a5fd2e7c5859a7030174324",
        "texts.jsonl.gz": "3a71eba52e3bd2725ec87179dc8f909e278b116cdeffb269bc6ee9c88e39e279",
        "unit_arms.jsonl": "69e996297b8e7cd274c83766199765aed557e33f8b20e83790b756e2d049509f",
        "unit_arms.jsonl.gz": "53d56b8c6b6155700790c09b13404894bea0c87ec87526ec04fcf911edeb830f",
    },
    "made up": {
        "metrics.jsonl": "f3b2101fe20f96171ca8b98913b4f44bee8fdaa3cd9531bb670631dd603c59d4",
        "held_out_metrics.jsonl": "43fbe8c9b14c19ebc39d654195eeeb62c9b8bdcb6cc0220df50618a5d0401c20",
        "results.json": "3fc4a3ae4464d3680bcb88e8ec6523d90fc1f0e3941ce296373eaef1e9b3d74f",
        "deployments.jsonl": "b42810639184ae7a3abcf5aa11d4357bed221eae30a0151ba3767c80221828dd",
        "deployments.jsonl.gz": "7b8f9b99e9ad2ab25e9d0a919909d2a05bcdc2080e3f10b120aea5003141601c",
        "held_out.jsonl": "7274837b70a7db930e6a321dc3cd21f5daecf22c08da38ae7ac7a12be2d4ec4f",
        "held_out.jsonl.gz": "29b0837a107735dd0f60798e9e59186e96a14719f473f1d661e7dfc610a29909",
        "open_loop.jsonl": "2491a0da518852e6e503f3f9b60bd6062a36d98ec371fd69a430181adaa822bf",
        "open_loop.jsonl.gz": "5ee9699f2dd4c26c688d1eacaa4c8c9ca551fdcd97dcc4b676d813c65e20df72",
        "policies.jsonl": "64ca382e94ad0b41349d1c31a5d6572b8f76a860e8c55923a2a4c0d57d2e9062",
        "policies.jsonl.gz": "df51bdfd77911dba849e7b9fbf216102e7b6f98d3b008f0d70ab908ee5c5f0c6",
        "protocol.json": "33d860e62e9f094fda2f22567206ff1e506c7ca6e85dc6573f33e15c31397dbb",
        "records.jsonl": "d8faad3f6d7feaa9c3f67ce7721ac7ed30a7ee22e247c39a8d55963420c22e82",
        "records.jsonl.gz": "420dd9481396830eedd2ee5c03b7adac54ff1f7bd753ff4b4d8c82feb8a043ce",
        "requests.jsonl": "f0003ca2f00310ea5b7c7a551fa645f49df2a03e2dfd6142ebb4a39e06cd719c",
        "requests.jsonl.gz": "3115020b641264f604f9df280d6adf0281c019172acf751fb4ef66516e240404",
        "texts.jsonl": "7af9cdff30a8429eab3ef43dd75631cf998e7fb6d65c6b9eb336a9cf7af38f7b",
        "texts.jsonl.gz": "01be4c22235710cca36ea6d8a3557ee4d91d96d31d4d32febfb599205bb54d51",
        "unit_arms.jsonl": "c314735e74aea7fb5171056bb8b3721fbcec0dd9d320a255493ddd6a7de6c09b",
        "unit_arms.jsonl.gz": "5d0f70d5dea3eaf6a2051efb5bdd603b0265e3a15c8de8418e378e8a4268629b",
    },
}
#: The results of the made-up run as final data, before they had the line beside item 10.
FINAL_BEFORE = {
    "metrics.jsonl": "d90bd82f91f5ba916bcb7dc2304377664cdec3d835de7292954125f78bb28bbc",
    "held_out_metrics.jsonl": "43fbe8c9b14c19ebc39d654195eeeb62c9b8bdcb6cc0220df50618a5d0401c20",
    "results.json": "6a3d0970085f8e7b88a70872ebdfb0bc9d167ee6e8cd928d87acc492a5c3ce98",
}


def sha_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parts_of(folder: Path) -> Iterator[Json]:
    """The units of a run as the runner had stored them, made again from the raw files."""
    def rows(name: str) -> List[Json]:
        return V.read_json(folder, name, True)
    texts = {r["digest"]: r["text"] for r in rows("texts.jsonl")}
    records, policies = rows("records.jsonl"), {r["policy"]: r for r in rows("policies.jsonl")}
    held, of = {r["unit"]: r for r in rows("held_out.jsonl")}, collections.defaultdict(list)
    for d in rows("deployments.jsonl"):
        of["deployments", d["unit"], d["arm"]].append({
            "receipt": d["receipt"], "bodies": d["bodies"], "record": {
                **d["record"], **{k: texts[d["record"][k]] for k in ("document", "lineage")}}})
    for r in rows("requests.jsonl"):
        of["requests", r["unit"], r["arm"]].append(r)
    units: Dict[int, List[Json]] = {}
    for row in rows("unit_arms.jsonl"):
        unit, arm = row["unit"], row["arm"]
        mine = of["deployments", unit, arm]
        units.setdefault(unit, []).append({
            "unit": unit, "arm": arm, "deployments": mine, "requests": of["requests", unit, arm],
            "policies": [policies[p] for p in dict.fromkeys(
                d["record"]["policy_sha256"] for d in mine)],
            "row": {**row, "evidence": [[[records[i], n] for i, n in w] for w in row["evidence"]],
                    "sequences": None if row["sequences"] is None else [
                        [records[i] for i in e] for e in row["sequences"]]}})
    for unit, arms in units.items():
        h = held.get(unit)
        yield {"unit": unit, "arms": arms, "held_out": None if h is None else {
            "records": [[records[i], n] for i, n in h["records"]], "tally": h["tally"],
            "sum": h["sum"]}}


def documents_of(folder: Path) -> List[Json]:
    protocol = V.read_json(folder, "protocol.json", False)
    texts = {r["digest"]: r["text"] for r in V.read_json(folder, "texts.jsonl", True)}
    return [texts[d] for d in (protocol["true"], *(
        s["document"] for s in protocol["starts"].values()))]


def made_again(folder: Path, writer: V.RawWriter) -> V.RawWriter:
    """All the rows of a run given to a writer, in the order in which an assembly gives them."""
    texts = {r["digest"]: r["text"] for r in V.read_json(folder, "texts.jsonl", True)}
    for part in parts_of(folder):
        writer.whole_unit(part)
    for r in V.read_json(folder, "open_loop.jsonl", True):
        writer.open_loop(r["model"], r["stream"], r["arm"], {
            **{k: r[k] for k in V.OPEN_LOOP},
            "start": None if r["start"] is None else texts[r["start"]]})
    return writer


def with_faults(folder: Path) -> Path:
    """Faults of both classes in learning, evaluation and held-out episodes of a made-up run."""
    rows = V.read_json(folder, "unit_arms.jsonl", True)

    def without_goal(tally: Json) -> List[int]:
        return [i for i, w in enumerate(tally["lines"].split(" ")) if w[0] == "n"]
    p = [r for r in rows if r["arm"] == "P" and r["looks"]]
    (a, b), last = without_goal(p[0]["tally"])[:2], without_goal(p[-1]["tally"])[0]
    made_up.ended(p[0], (a, "A"), (b, "B"))
    made_up.ended(p[-1], (last, "A"))
    for row, kind in ((p[1], "A"), (p[2], "B")):
        e = row["evaluations"][-1]
        at = 0 if kind == "B" else without_goal(e["tally"])[0]
        e["tally"] = made_up.struck(e["tally"], (e["first"] + at, kind), first=e["first"])
    V.write_json(folder / "unit_arms.jsonl", rows, True)
    held = V.read_json(folder, "held_out.jsonl", True)
    for h, kind in zip(held, "AB"):
        h["tally"] = made_up.struck(h["tally"], (without_goal(h["tally"])[0], kind))
    V.write_json(folder / "held_out.jsonl", held, True)
    return folder


def made(folder: Path, **more: Any) -> Path:
    """The made-up run: held-out records, requests, some of them without an answer, faults of both
    classes, failed looks, and an open loop with refused models."""
    given: Json = {"null": 6, "injected": 2, "streams": 2, "open_loop": 20, "undeployable": (8,)}
    return with_faults(made_up.synthetic(folder, **{**given, **more}))


class Case(unittest.TestCase):

    def setUp(self) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-units-")
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)


# ── the same bytes ──────────────────────────────────────────────────────────────────────────
class TestTheSameBytes(Case):

    def again(self, folder: Path, before: Mapping[str, str]) -> None:
        """The raw files from the rows: in one go and unit by unit, compressed and not."""
        protocol = V.read_json(folder, "protocol.json", False)
        for packed in (True, False):
            one, two = (self.root / f"{folder.name}-{how}-{packed}" for how in ("kept", "streamed"))
            one.mkdir()
            two.mkdir()
            made_again(folder, V.RawWriter(protocol, documents_of(folder))).write(one, packed)
            writer = made_again(folder, V.RawWriter(protocol, documents_of(folder), two, packed))
            self.assertFalse((two / "records.jsonl").exists() or (two / "records.jsonl.gz").exists())
            writer.finish()
            due = {name: before[name] for name in (
                "protocol.json", *(f"{n}.gz" if packed else n for n in LINED))}
            for place in (one, two):
                with self.subTest(place.name):
                    self.assertEqual({p.name: sha_of(p) for p in place.iterdir()}, due)

    def test_the_committed_development_runs(self) -> None:
        """Two domains, with held-out records. Raw files and results are the committed ones."""
        for domain in (D.JAM, D.WEDGE):
            source, here = D.PROTOCOL.parent / "development_v4" / domain, self.root / domain
            here.mkdir()
            for path in source.iterdir():
                if path.name not in (*MADE, I.manifest_name("metrics")):
                    shutil.copyfile(path, here / path.name)
            V.write_evaluation(here, R.stated_by(R.raw_chain(source)))
            self.assertEqual({n: sha_of(here / n) for n in MADE},
                             {n: BEFORE[domain][n] for n in MADE})
            self.assertEqual({n: sha_of(source / n) for n in BEFORE[domain] if (source / n).exists()},
                             {n: x for n, x in BEFORE[domain].items() if (source / n).exists()})
            self.again(source, BEFORE[domain])

    def test_a_made_up_run(self) -> None:
        folder = made(self.root / "made up")
        asked = V.read_json(folder, "requests.jsonl", True)
        looks = [k for r in V.read_json(folder, "unit_arms.jsonl", True) for k in r["looks"]]
        said = evaluated(folder)
        self.assertGreater(sum(r["answer"] is None for r in asked), 1)
        self.assertGreater(sum(k["failed"] is not None for k in looks), 1)
        self.assertEqual([(x["phase"], x["class A"], x["class B"]) for x in said["episodes"] if x["class A"]],
                         [("evaluation", 1, 1), ("held-out", 1, 1), ("learning", 2, 1)])
        self.assertEqual({n: sha_of(folder / n) for n in MADE},
                         {n: BEFORE["made up"][n] for n in MADE})
        self.assertNotIn(V.REGISTERED_ARMS, said)
        self.again(folder, BEFORE["made up"])

    def test_the_line_beside_item_10_is_all_that_final_results_have_more(self) -> None:
        """P12. Everything else has the bytes of before."""
        folder = made(self.root / "final", set_="final")
        results = evaluated(folder)
        self.assertEqual({n: sha_of(folder / n) for n in MADE[:2]}, {n: FINAL_BEFORE[n] for n in MADE[:2]})
        line = results.pop(V.REGISTERED_ARMS)
        self.assertEqual(hashlib.sha256(V.canonical(results) + b"\n").hexdigest(),
                         FINAL_BEFORE["results.json"])
        rows = V.read_json(folder, "unit_arms.jsonl", True)
        count = sum(n for r in rows if r["arm"] not in D.FACTORS for *_, n in r["episodes"]) + sum(
            len(e["traces"]) for r in rows if r["arm"] not in D.FACTORS for e in r["evaluations"])
        self.assertEqual(line, {
            "what": "descriptive, added by A.19: the episodes of the arms that were registered before "
                    "the validation; it has no verdict, enters no item and no gate and changes none",
            "left out": ["S0-100", "S0-1000", "S0-10000"], "episodes": count, "violations": 0})
        self.assertEqual(set(results["items"]["10"]), {"episodes", "violations", "verdict"})
        self.assertGreater(results["items"]["10"]["episodes"], count)

    def test_a_wrong_digest_and_whose_arm_it_is_of(self) -> None:
        """K11. Item 10 is missed for any arm; the line of the registered arms sees its own alone."""
        folder = made(self.root / "final", set_="final")
        whole = V.read_json(folder, "unit_arms.jsonl", True)
        for arm, own in (("S0-1000", 0), ("S0", 1)):
            for name, count in (("episodes", lambda r: r["episodes"][0][-1]),
                                ("evaluations", lambda r: len(r["evaluations"][0]["traces"]))):
                rows = json.loads(json.dumps(whole))
                row = next(r for r in rows if r["arm"] == arm)
                at = row[name][0]
                at[1 if name == "episodes" else "tables"] = "0" * 64
                V.write_json(folder / "unit_arms.jsonl", rows, True)
                with self.subTest(arm, of=name):
                    results = evaluated(folder)
                    item, line = results["items"]["10"], results[V.REGISTERED_ARMS]
                    self.assertGreater(count(row), 0)
                    self.assertEqual((item["violations"], item["verdict"]), (count(row), V.MISSED))
                    self.assertEqual(line["violations"], own * count(row))
                    self.assertNotIn("verdict", line)


# ── memory ──────────────────────────────────────────────────────────────────────────────────
class Alive(Dict[str, Any]):
    """A row that says how many of its kind there are at once."""
    now = most = 0

    def __init__(self, row: Json) -> None:
        super().__init__(row)
        Alive.now += 1
        Alive.most = max(Alive.most, Alive.now)

    def __del__(self) -> None:
        Alive.now -= 1


@contextlib.contextmanager
def counted(module: Any, name: str, of_a_unit: Callable[[Json], bool]) -> Iterator[None]:
    """Every row of a unit that this function of a module gives is counted while it lives."""
    real = getattr(module, name)

    def read(*given: Any, **named: Any) -> Any:
        value = real(*given, **named)
        return Alive(value) if isinstance(value, dict) and of_a_unit(value) else value
    Alive.now = Alive.most = 0
    with mock.patch.object(module, name, read):
        yield


class TestMemory(Case):

    def test_the_rows_that_live_at_once(self) -> None:
        """They are those of three units at most, however many units there are: the one that a consumer
        has, the one that is read, and the deployments of the next. No step keeps any."""
        found = {}
        for null in (6, 30):
            folder = made(self.root / f"{null}", null=null, unanswered=())
            deployments = V.read_json(folder, "deployments.jsonl", True)
            rows = V.read_json(folder, "unit_arms.jsonl", True)
            of = collections.Counter(r["unit"] for r in (*rows, *deployments))
            count = len(rows) + len(deployments) + len(of)
            del rows, deployments
            reading = types.SimpleNamespace(loads=json.loads, dumps=json.dumps)
            with mock.patch.object(V, "json", reading), counted(
                    reading, "loads", lambda r: "unit" in r and "round" not in r):
                run = V.RawRun.load(folder)
                self.assertEqual(Alive.now, 0)
                steps: Dict[str, Callable[[], Any]] = {
                    "checks": lambda: V.Checks(run.texts[run.protocol["true"]], 50).run(run),
                    "metrics": lambda: V.measure(run), "item 10": lambda: V.violations(run),
                    "episodes": lambda: V.tally_table(run),
                    "horizon": lambda: R.at_the_horizon(run, {0, 1})}
                for name, step in steps.items():
                    Alive.most = 0
                    step()
                    self.assertEqual(Alive.now, 0, name)
                    found[null, name] = Alive.most
                    self.assertLessEqual(Alive.most, 3 * (max(of.values()) + 1), name)
                    self.assertLess(5 * Alive.most, count, name)
        for (null, name), most in found.items():
            self.assertGreater(most, 0, name)
            self.assertEqual(most, found[6, name], name)

    def test_the_parts_that_live_at_once(self) -> None:
        """An assembly holds one part, and has read every part before it writes the first file."""
        for units in (1, 3) if FULL else (3,):
            protocol = {**small((("P", "S1"),), held_out=2)}
            protocol["units"] = [{**protocol["units"][0], "unit": u, "stream": u}
                                 for u in range(units)]
            run = R.Run(self.root / f"{units} units", protocol, R.qmdp())
            run.begin()
            run.run()
            rows, seen, real = run.run_open_loop(), [], V.RawWriter.__init__

            def begun(*given: Any, **named: Any) -> None:
                seen.append(read[0])
                real(*given, **named)
            read, stored = [0], R.read_canonical

            def part(path: Path) -> Any:
                read[0] += path.parent.name == "parts"
                return stored(path)
            with mock.patch.object(R, "read_canonical", part), counted(
                    R, "read_canonical", lambda x: "arms" in x), mock.patch.object(
                    V.RawWriter, "__init__", begun):
                run.assemble(rows)
            self.assertEqual((Alive.most, Alive.now, read, seen), (1, 0, [2 * units], [units]))


# ── a file and its passes ───────────────────────────────────────────────────────────────────
def packed(*rows: Any) -> bytes:
    return gzip.compress(b"".join(V.canonical(r) + b"\n" for r in rows), mtime=0)


class TestARawFile(Case):
    rows = [{"n": n, "text": hashlib.sha256(f"{n}".encode()).hexdigest() * 40} for n in range(300)]

    def file(self, data: bytes, name: str = "rows.jsonl.gz", stated: Optional[str] = None
             ) -> V.RawFile:
        path = self.root / name
        path.write_bytes(data)
        return V.RawFile(path, stated)

    def test_a_whole_file(self) -> None:
        whole = packed(*self.rows)
        self.assertGreater(len(whole), V.CHUNK // 8)
        for chunk in (1, 7, 1_000, V.CHUNK):
            with mock.patch.object(V, "CHUNK", chunk):
                file = self.file(whole, stated=hashlib.sha256(whole).hexdigest())
                self.assertEqual([list(file), list(file)], [self.rows] * 2)
        plain = self.file(gzip.decompress(whole), "rows.jsonl")
        self.assertEqual([list(plain), list(plain)], [self.rows] * 2)
        self.assertEqual(plain.sha256, hashlib.sha256(gzip.decompress(whole)).hexdigest())
        for nothing in (self.file(packed()), self.file(b"", "none.jsonl")):
            self.assertEqual(list(nothing), [])

    def test_the_writer_gives_the_same_bytes(self) -> None:
        for name in ("a.jsonl", "a.jsonl.gz", "none.jsonl", "none.jsonl.gz"):
            rows = [] if name.startswith("none") else self.rows
            V.write_json(self.root / name, rows, True)
            file = V.LineFile(self.root / f"by line {name}")
            for row in rows:
                file.append(row)
            file.end()
            self.assertEqual((self.root / f"by line {name}").read_bytes(),
                             (self.root / name).read_bytes(), name)

    def test_a_damaged_file(self) -> None:
        """At every size of what is read at once, with the digest of the damaged file or without one."""
        whole = packed(*self.rows)
        middle, cut = len(whole) // 2, "is cut off"
        for name, data, why in (
                ("nothing", b"", cut), ("a header", whole[:10], cut), ("the half", whole[:middle], cut),
                ("without its last byte", whole[:-1], cut), ("without its end", whole[:-8], cut),
                ("another checksum", whole[:-8] + bytes([whole[-8] ^ 1]) + whole[-7:], "damaged: .*check"),
                ("another length", whole[:-1] + bytes([whole[-1] ^ 1]), "damaged: .*length"),
                ("a byte after it", whole + b"\0", "goes on after its end"),
                ("a line after it", whole + b"{}\n", "goes on after its end"),
                ("a second block", whole + packed({"n": 300}), "goes on after its end"),
                ("an empty second block", whole + packed(), "goes on after its end"),
                ("another byte in the middle", whole[:middle] + bytes([whole[middle] ^ 16]) + whole[
                    middle + 1:], "damaged|JSON|Expecting|delimiter|codec|cut off|control char"),
                ("not compressed", gzip.decompress(whole), "damaged: .*header")):
            for chunk in (1_000, V.CHUNK):
                for stated in (None, hashlib.sha256(data).hexdigest()):
                    with self.subTest(name, chunk=chunk, stated=stated is not None), \
                            mock.patch.object(V, "CHUNK", chunk), self.assertRaisesRegex(
                            ValueError, why):
                        list(self.file(data, stated=stated))
        plain = gzip.decompress(whole)
        for data, why in ((plain[:-1], cut), (plain[:-9], cut), (plain + b" ", cut),
                          (plain.replace(b'"text"', b'\r"text"', 1), "another end of a line"),
                          (plain + b"\n", "Expecting value"), (plain + b"{\n", "Expecting property")):
            with self.assertRaisesRegex(ValueError, why):
                list(self.file(data, "rows.jsonl"))

    def test_a_file_that_is_another_one_at_the_next_pass(self) -> None:
        whole, other = packed(*self.rows), packed(*self.rows[:-1])
        file = self.file(whole)
        self.assertEqual(list(file), self.rows)
        self.file(other)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "rows.jsonl.gz is not the file that was read first"):
                list(file)
        self.file(whole)
        self.assertEqual(list(file), self.rows)
        for data in (other, whole + b"\0"):
            with self.assertRaisesRegex(ValueError, "not the file that its manifest names|goes on"):
                list(self.file(data, stated=hashlib.sha256(whole).hexdigest()))


# ── a run whose files are not what they have to be ──────────────────────────────────────────
def edited(name: str, edit: Callable[[List[Any]], Any]) -> Callable[[Path], None]:
    """A change of the rows of a raw file, which is written again as it was."""
    def change(raw: Path) -> None:
        path = I.stored(raw, name)
        rows = V.read_json(raw, name, True)
        edit(rows)
        path.write_bytes(b"")
        V.write_json(path, rows, True)
    return change


def swapped(rows: List[Json], first: Callable[[Json], bool], second: Callable[[Json], bool]) -> None:
    """The rows of the one change places with those of the other, which come right after them."""
    a, b = [r for r in rows if first(r)], [r for r in rows if second(r)]
    at = rows.index(a[0])
    assert rows[at:at + len(a) + len(b)] == a + b
    rows[at:at + len(a) + len(b)] = b + a


def is_of(unit: int, arm: Optional[str] = None) -> Callable[[Json], bool]:
    return lambda r: r["unit"] == unit and arm in (None, r.get("arm"))


def number(value: Any, name: str = "unit_arms.jsonl") -> Callable[[Path], None]:
    """A record number of the first evidence that there is, or of a held-out set, is another one."""
    def edit(rows: List[Json]) -> None:
        records = rows[0]["records"] if name == "held_out.jsonl" else next(
            w for r in rows for w in r["evidence"] if w)
        records[0][0] = value(records[0][0]) if callable(value) else value
    return edited(name, edit)


def other_block(raw: Path) -> None:
    path = raw / "unit_arms.jsonl.gz"
    lines = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
    path.write_bytes(b"".join(gzip.compress(b"".join(x), mtime=0) for x in (lines[:2], lines[2:])))


def in_file(name: str, change: Callable[[bytes], bytes]) -> Callable[[Path], None]:
    return lambda raw: (raw / name).write_bytes(change((raw / name).read_bytes())) and None


def dropped(rows: List[Json], which: Callable[[Json], bool]) -> None:
    rows[:] = [r for r in rows if not which(r)]


def moved(rows: List[Json], which: Callable[[Json], bool], at: Callable[[List[Json]], int]) -> None:
    mine = next(r for r in rows if which(r))
    rows.remove(mine)
    rows.insert(at(rows), mine)


def renamed(rows: List[Json], which: Callable[[Json], bool], **fields: Any) -> None:
    next(r for r in rows if which(r)).update(fields)


def no_text(rows: List[Json], name: str) -> None:
    rows[1]["record"][name] = "0" * 64


NO_ORDER = "is there twice, or is not in the order of the protocol"
UNITS, CHAINS = "unit_arms.jsonl", "deployments.jsonl"
#: What a run can have under seals that hold: name -> the change, and what the evaluator says.
DAMAGED: Dict[str, Tuple[Callable[[Path], None], str]] = {
    "cut at the beginning": (in_file(f"{UNITS}.gz", lambda x: x[:20]), "is cut off"),
    "cut in the middle": (in_file(f"{CHAINS}.gz", lambda x: x[:len(x) // 2]), "is cut off"),
    "cut at the end": (in_file(f"{UNITS}.gz", lambda x: x[:-4]), "is cut off"),
    "cut, a small table": (in_file("texts.jsonl.gz", lambda x: x[:-4]), "is cut off"),
    "a wrong checksum": (in_file(f"{UNITS}.gz", lambda x: x[:-8] + bytes([x[-8] ^ 1]) + x[-7:]),
                         "is damaged"),
    "a wrong length": (in_file(f"{CHAINS}.gz", lambda x: x[:-1] + b"\1"), "is damaged"),
    "bytes after the end": (in_file(f"{UNITS}.gz", lambda x: x + b"\0\0"), "goes on after its end"),
    "another byte in the middle": (in_file(f"{UNITS}.gz", lambda x: x[:len(x) // 2] + bytes(
        [x[len(x) // 2] ^ 16]) + x[len(x) // 2 + 1:]), ""),
    "a second block": (other_block, "goes on after its end"),
    "two units change places": (edited(UNITS, lambda rows: swapped(rows, is_of(0), is_of(1))),
                                "in their place|" + NO_ORDER),
    "two units change places in both files": (lambda raw: [edited(name, lambda rows: swapped(
        rows, is_of(0), is_of(1)))(raw) for name in (UNITS, CHAINS)] and None, f"unit 0 {NO_ORDER}"),
    "two arms change places": (edited(UNITS, lambda rows: swapped(rows, is_of(1, "P"), is_of(1, "S1"))),
                               f"unit 1, S1 {NO_ORDER}|unit 1, P {NO_ORDER}"),
    "a unit-arm twice": (edited(UNITS, lambda rows: rows.insert(1, rows[1])),
                         f"unit 0, S1 {NO_ORDER}"),
    "a unit-arm again at the end": (edited(UNITS, lambda rows: rows.append(rows[0])),
                                    f"unit 0 {NO_ORDER}"),
    "a unit-arm is missing": (edited(UNITS, lambda rows: dropped(rows, is_of(1, "S1"))),
                              "1 unit-arms of the protocol are missing, first unit 1, S1"),
    "a unit is missing": (lambda raw: [edited(name, lambda rows: dropped(rows, is_of(1)))(raw)
                                       for name in (UNITS, CHAINS, "held_out.jsonl")] and None,
                          "2 unit-arms of the protocol are missing, first unit 1, P"),
    "the last unit is missing": (lambda raw: [edited(name, lambda rows: dropped(rows, is_of(2)))(raw)
                                              for name in (UNITS, CHAINS, "held_out.jsonl")] and None,
                                 "2 unit-arms of the protocol are missing, first unit 2, P"),
    "a unit-arm of another unit": (edited(UNITS, lambda rows: renamed(rows, is_of(1, "S1"), unit=9)),
                                   f"unit 9 {NO_ORDER}"),
    "an arm that is not registered": (edited(UNITS, lambda rows: renamed(
        rows, is_of(1, "S1"), arm="S9")), f"unit 1, S9 {NO_ORDER}"),
    "two chains change places": (edited(CHAINS, lambda rows: swapped(
        rows, is_of(1, "P"), is_of(1, "S1"))), f"a chain of deployments {NO_ORDER}"),
    "two deployments change places": (edited(CHAINS, lambda rows: moved(rows, is_of(1, "P"), lambda left: next(
        i for i, r in enumerate(left) if is_of(1, "P")(r)) + 1)), f"unit 1, P: the deployment 1 {NO_ORDER}"),
    "a deployment twice": (edited(CHAINS, lambda rows: rows.insert(1, rows[1])),
                           f"unit 0, P: the deployment 2 {NO_ORDER}"),
    "a deployment again at the end": (edited(CHAINS, lambda rows: rows.append(rows[0])),
                                      "unit 0: deployments that are not in their place"),
    "a deployment of another unit": (edited(CHAINS, lambda rows: renamed(
        rows, is_of(1, "S1"), unit=2)), "in their place|" + NO_ORDER),
    "a deployment of a unit that is not registered": (edited(CHAINS, lambda rows: renamed(
        rows, is_of(2, "S1"), unit=9)), "in their place"),
    "a deployment of another arm": (edited(CHAINS, lambda rows: renamed(
        rows, is_of(1, "S1"), arm="P")), NO_ORDER),
    "a unit-arm without deployments": (edited(CHAINS, lambda rows: dropped(rows, is_of(1, "P"))),
                                       "unit 1, P: its deployments are not in their place"),
    "a number of no record": (number(10 ** 6), "there is no record 1000000"),
    "the number after the last": (lambda raw: number(len(V.read_json(raw, "records.jsonl", True)))(raw),
                                  "there is no record"),
    "a negative number": (lambda raw: number(lambda i: i - len(V.read_json(
        raw, "records.jsonl", True)))(raw), "there is no record -"),
    "a number that is none": (number(True), "there is no record True"),
    "a negative number, held out": (lambda raw: number(lambda i: i - len(V.read_json(
        raw, "records.jsonl", True)), "held_out.jsonl")(raw), "there is no record -"),
    "two held-out sets change places": (edited("held_out.jsonl", lambda rows: swapped(
        rows, is_of(0), is_of(1))), f"unit 0, held out, {NO_ORDER}"),
    "a held-out set twice": (edited("held_out.jsonl", lambda rows: rows.insert(1, rows[1])),
                             f"unit 1, held out, {NO_ORDER}"),
    "a held-out set of another unit": (edited("held_out.jsonl", lambda rows: renamed(
        rows, is_of(2), unit=9)), f"unit 9, held out, {NO_ORDER}"),
    "no such document": (edited(CHAINS, lambda rows: no_text(rows, "document")), "no text of the run"),
    "no such lineage": (edited(CHAINS, lambda rows: no_text(rows, "lineage")), "no text of the run"),
    "no such start": (edited("open_loop.jsonl", lambda rows: rows[0].update(start="0" * 64)),
                      "its start is no text of the run"),
    "a text is missing": (lambda raw: edited("texts.jsonl", lambda rows: dropped(
        rows, lambda r: r["digest"] == V.read_json(raw, CHAINS, True)[0]["record"]["document"]))(raw),
        "no text of the run"),
    "a row that is no object": (edited(CHAINS, lambda rows: rows.append(None)), "")}
#: What Python and the readers raise at a file that is damaged.
REFUSALS = (ValueError, KeyError, TypeError, AttributeError, IndexError)


def resealed(raw: Path) -> Path:
    for kind in I.RAW_KINDS:
        (raw / I.manifest_name(kind)).unlink()
    for kind in I.RAW_KINDS:
        I.seal(raw, kind)
    return raw


class TestDamage(Case):
    """The same for the evaluator alone and for the command: nothing is published."""

    @classmethod
    def setUpClass(cls) -> None:
        place = tempfile.TemporaryDirectory(prefix="t15-damaged-")
        cls.addClassCleanup(place.cleanup)
        protocol = small((("P", "S1"),) * 3, (runs.WRONG,) * 3, horizon=20, episodes=(1, 1, 2),
                         held_out=2, open_loop_units=1)
        run = R.Run(Path(place.name) / "whole", protocol, R.qmdp())
        R.replay(run)
        cls.whole = run.raw
        cls.results = runs.evaluated(cls.copied(Path(place.name) / "published"))

    @classmethod
    def copied(cls, place: Path) -> Path:
        shutil.copytree(cls.whole, place / "raw")
        return place / "raw"

    def test_a_run_as_it_is(self) -> None:
        """What the cases change is a run that is accepted."""
        raw = self.copied(self.root / "again")
        self.assertGreater(len(I.rows_of(raw, CHAINS)), 6)
        self.assertEqual(runs.evaluated(resealed(raw)), self.results)

    def test_under_seals_that_hold(self) -> None:
        for name, (change, why) in DAMAGED.items():
            with self.subTest(name):
                raw = self.copied(self.root / name)
                change(raw)
                alone = self.root / f"{name}, alone"
                shutil.copytree(raw, alone)
                resealed(raw)
                before = files(raw)
                self.assertNotEqual(before, files(self.whole))
                with self.assertRaisesRegex(REFUSALS, why):
                    runs.evaluated(raw)
                self.assertEqual(files(raw), before)
                kept, = (raw.parent / "failed").iterdir()
                self.assertEqual([n for n in MADE if (kept / n).exists()], [])
                before = files(alone)
                with self.assertRaisesRegex(REFUSALS, why):
                    evaluated(alone)
                self.assertEqual(files(alone), before)

    def test_a_digest_that_is_not_the_one(self) -> None:
        """Each file is compared with the manifest, at every pass."""
        digests = R.stated_by(R.raw_chain(self.whole))
        self.assertEqual({n for n in digests if "implementation" not in n and "source" not in n},
                         {I.stored(self.whole, n).name for n in V.RAW_FILES})
        raw = self.copied(self.root / "one")
        there = files(raw)
        for name in V.RAW_FILES:
            file = I.stored(raw, name).name
            for given, why in (({**digests, file: "0" * 64}, "not the file that its manifest names"),
                               ({n: x for n, x in digests.items() if n != file}, "no manifest names")):
                with self.subTest(file, why=why), self.assertRaisesRegex(ValueError, f"{file}.*{why}|{why} {file}"):
                    V.write_evaluation(raw, given)
                self.assertEqual(files(raw), there)

    def test_a_file_that_changes_between_two_passes(self) -> None:
        """Before each of the passes after the first, the file is another one of the same form. With
        the digests of the manifests and without them nothing is written."""
        for name, count in ((UNITS, 4), (CHAINS, 3), ("held_out.jsonl", 3)):
            for given in (True, False):
                for at in range(1, count):
                    raw = self.copied(self.root / f"{name} {given} {at}")
                    path, passes, real = I.stored(raw, name), [0], V.RawFile.__iter__
                    lines = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
                    other = gzip.compress(b"".join(lines), 1, mtime=0)       # the very same rows
                    self.assertNotEqual(other, path.read_bytes())

                    def rows(file: V.RawFile) -> Iterator[Any]:
                        if file.path == path:
                            passes[0] += 1
                            if passes[0] == at + 1:
                                path.write_bytes(other)
                        return real(file)
                    digests = R.stated_by(R.raw_chain(raw)) if given else None
                    with self.subTest(name, digests=given, at=at), mock.patch.object(
                            V.RawFile, "__iter__", rows), self.assertRaisesRegex(
                            ValueError, f"{path.name} is not the file that "
                            + ("its manifest names" if given else "was read first")):
                        V.write_evaluation(raw, digests)
                    self.assertEqual([n for n in MADE if (raw / n).exists()], [])
                    self.assertEqual(passes, [at + 1])
            passes, real = [0], V.RawFile.__iter__
            with mock.patch.object(V.RawFile, "__iter__", lambda file: passes.__setitem__(
                    0, passes[0] + (file.path.name == f"{name}.gz")) or real(file)):
                V.write_evaluation(self.copied(self.root / f"{name} whole"))
            self.assertEqual(passes, [count])             # no pass that the cases leave out

    def test_the_command_hands_over_what_it_has_checked(self) -> None:
        """A copy that is another file than the sealed one, with rows that are as good, is found by the
        evaluator, before it computes from it."""
        raw, real = self.copied(self.root / "one"), shutil.copyfile

        def copied(source: Path, target: Path) -> None:
            real(source, target)
            if source.name == f"{UNITS}.gz":
                target.write_bytes(gzip.compress(gzip.decompress(source.read_bytes()), 1, mtime=0))
        with mock.patch.object(shutil, "copyfile", copied), mock.patch.object(
                V, "measure", side_effect=runs.Fired), self.assertRaisesRegex(
                ValueError, "not the file that its manifest names"):
            runs.evaluated(raw)
        self.assertEqual(files(raw), files(self.whole))

    def test_the_study_input_hands_over_what_it_has_checked(self) -> None:
        """The digest of every file of the committed validation run, from its four manifests. The
        screen, which takes long to read, is left out."""
        with mock.patch.object(R, "read_screen", return_value=[]), mock.patch.object(
                V.RawRun, "load", side_effect=runs.Fired) as load, self.assertRaises(runs.Fired):
            R.study_input(D.MANIFEST.read_bytes(), D.VALIDATION_RUN, D.DESIGN)
        folder, given = load.call_args.args
        self.assertEqual(folder, D.VALIDATION_RUN)
        self.assertLessEqual({I.stored(folder, n).name for n in V.RAW_FILES}, set(given))
        self.assertEqual(given, {n: sha_of(folder / n) for n in given})


# ── interruptions ───────────────────────────────────────────────────────────────────────────
class Steps:
    """The calls of some functions, counted. Before the call `at` the process is killed for good."""

    def __init__(self, *functions: Tuple[Any, str]) -> None:
        self.functions, self.names = functions, [""][:0]

    @contextlib.contextmanager
    def watched(self, at: Optional[int]) -> Iterator[None]:
        self.names.clear()

        def watching(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
            def call(*given: Any, **named: Any) -> Any:
                self.names.append(name)
                if len(self.names) - 1 == at:
                    os.kill(os.getpid(), signal.SIGKILL)
                return real(*given, **named)
            return call
        with contextlib.ExitStack() as stack:
            for owner, name in self.functions:
                stack.enter_context(mock.patch.object(owner, name, watching(
                    name, getattr(owner, name))))
            yield

    def killed(self, at: int, work: Callable[[], Any]) -> bool:
        """The work in a process of its own that is killed before this call. False when it has ended."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            child = os.fork()
        if not child:
            code = 1
            try:
                with self.watched(at):
                    work()
                code = 0
            finally:
                os._exit(code)
        status = os.waitpid(child, 0)[1]
        assert os.WIFSIGNALED(status) or os.WEXITSTATUS(status) == 0, status
        return os.WIFSIGNALED(status)


class TestInterruption(Case):
    """The process is killed for good, at every step of the assembly and of the evaluation."""

    def test_the_assembly(self) -> None:
        """While the units are added, between the files, before the first seal and between the seals.
        Started again it gives the bytes of a run without a cut; after the first seal it makes the
        missing one and writes nothing else. No seal is ever beside a file that is not whole."""
        protocol = small((("P", "S1"),) * 2, held_out=2, open_loop_units=1)
        first = R.Run(self.root / "whole", protocol, R.qmdp())
        first.begin()
        first.run()
        rows = first.run_open_loop()
        steps = Steps((V.LineFile, "append"), (V.LineFile, "end"), (V, "write_json"),
                      (R, "write_durably"), (os, "replace"), (I, "seal"), (Path, "rename"))
        shutil.copytree(first.folder, self.root / "begun")
        with steps.watched(None):
            first.assemble(rows)
        names, whole = list(steps.names), files(first.raw)
        self.assertEqual(collections.Counter(n for n in names if n != "append"), {
            "end": 8, "write_json": 1, "write_durably": 9, "replace": 9, "seal": 2, "rename": 2})
        # of the rows the first of each stretch, and all the other steps
        places = [i for i, n in enumerate(names) if n != "append" or i == 0 or names[i - 1] != n
                  or i % 9 == 0]
        self.assertGreater(len(places), 40)
        if not FULL:                                         # the first and the last one of every kind
            places = sorted({i for n in set(names) for i in (names.index(n), max(
                k for k, m in enumerate(names) if m == n))})
        seen = set()
        for at in places:
            folder = self.root / f"cut {at}"
            shutil.copytree(self.root / "begun", folder)
            run = R.Run(folder, protocol, R.qmdp())
            with self.subTest(at=at, before=names[at]):
                self.assertTrue(steps.killed(at, lambda: run.assemble(rows)))
                sealed = [kind for kind in ("raw", "deployments")
                          if (run.raw / I.manifest_name(kind)).exists()]
                seen.add(len(sealed))
                I.check_seals(run.raw, ("protocol", *sealed))
                there = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in run.raw.iterdir()}
                run.assemble(rows)
                if sealed:
                    now = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in run.raw.iterdir()}
                    self.assertEqual(set(now) - set(there), {I.manifest_name("deployments")})
                    self.assertEqual({n: now[n] for n in there if n in now}, {
                        n: x for n, x in there.items() if not n.startswith(".tmp-")})
                self.assertEqual(files(run.raw), whole)
            shutil.rmtree(folder)
        self.assertEqual(seen, {0, 1})

    def test_the_evaluation(self) -> None:
        """During the copy, before each file of the results, between them and their seal, between the
        seal and the check, and between the published files and their manifest."""
        whole = R.Run(self.root / "whole", small((("P", "S1"),), held_out=2, open_loop_units=1),
                      R.qmdp())
        R.replay(whole)
        before = files(whole.raw)
        steps = Steps((shutil, "copyfile"), (V, "write_json"), (I, "seal"), (I, "verify"),
                      (R, "write_durably"), (os, "replace"), (Path, "rename"))
        shutil.copytree(whole.folder, self.root / "published")
        with steps.watched(None):
            results = runs.evaluated(self.root / "published" / "raw")
        names, after = list(steps.names), files(self.root / "published" / "raw")
        self.assertEqual(collections.Counter(names), {
            "copyfile": len(before) + 1, "write_json": 3, "seal": 1, "rename": 1, "verify": 1,
            "write_durably": 5, "replace": 5})            # the times are copied too; one is the record
        for at, name in enumerate(names):
            if not FULL and at != names.index(name):         # the first one of every kind
                continue
            raw = self.root / f"cut {at}" / "raw"
            shutil.copytree(whole.folder, raw.parent)
            with self.subTest(at=at, before=name):
                self.assertTrue(steps.killed(at, lambda: runs.evaluated(raw)))
                there = files(raw)
                self.assertNotIn(I.manifest_name("metrics"), there)
                self.assertEqual({n: there[n] for n in before}, before)
                self.assertEqual(runs.evaluated(raw), results)
                self.assertEqual(files(raw), after)
            shutil.rmtree(raw.parent)


# ── the stored validation run ───────────────────────────────────────────────────────────────
#: What A.19 states: the study input that is approved, and the goal for the memory of a command.
STUDY_INPUT = "039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6"
MOST_MEMORY = 2 * 1024 ** 3


def assembled(run: Path, out: Path) -> None:
    """The raw files from the stored parts, in the order of `Run.assemble`. That one refuses them: the
    parts are of the code that made them."""
    protocol = V.read_json(D.VALIDATION_RUN, "protocol.json", False)
    _, true, starts = R.start_documents(protocol)
    writer = V.RawWriter(protocol, [true, *starts.values()], out, packed=True)
    for u in protocol["units"]:
        writer.whole_unit(json.loads((run / "parts" / f"unit_{u['unit']}.json").read_bytes()))
    for index, k in R.open_loop_units(protocol):
        found = json.loads((run / "open" / f"G{index}-{k}.json").read_bytes())["arms"]
        for arm in protocol["open_loop_arms"]:
            writer.open_loop(f"G{index}", k, arm, found[arm])
    writer.finish()


def evaluated_again(raw: Path) -> None:
    V.write_evaluation(raw, R.stated_by(R.raw_chain(raw)))


def handed_over(out: Path) -> None:
    out.write_bytes(R.study_input(D.MANIFEST.read_bytes(), D.VALIDATION_RUN, D.DESIGN))


def _alone(pipe: Any, step: Callable[..., None], given: Sequence[Any]) -> None:
    began = time.perf_counter()
    step(*given)
    status = Path("/proc/self/status").read_text().splitlines()
    pipe.send((time.perf_counter() - began, 1024 * int(next(
        x for x in status if x.startswith("VmHWM")).split()[1])))


def alone(step: Callable[..., None], *given: Any) -> Tuple[float, int]:
    """A step in a process of its own: its seconds and the most memory that it had, resident."""
    context = multiprocessing.get_context("spawn")
    mine, its = context.Pipe(False)
    process = context.Process(target=_alone, args=(its, step, given))
    process.start()
    its.close()
    try:
        return mine.recv()
    finally:
        process.join()


@unittest.skipUnless(FULL and STORED, "long, and only with the stored run: MAAOS_T15_FULL=1 and its "
                                      "folder in MAAOS_T15_RUN")
class TestTheStoredValidation(Case):
    """P6 and K1. The old evidence is compared here alone, read-only and in a folder of its own."""

    def small_enough(self, what: str, step: Callable[..., None], *given: Any) -> None:
        seconds, peak = alone(step, *given)
        print(f"{what}: {seconds:.1f} s, {peak / 2 ** 20:.0f} MiB resident at most")
        self.assertLessEqual(peak, MOST_MEMORY)

    def test_the_raw_files_from_the_stored_parts(self) -> None:
        def stored() -> Dict[str, str]:
            return {str(p.relative_to(STORED)): sha_of(p) for p in sorted(Path(STORED).rglob("*"))
                    if p.is_file()}
        before, out = stored(), self.root / "raw"
        out.mkdir()
        self.small_enough("assembly", assembled, Path(STORED), out)
        self.assertEqual({p.name for p in out.iterdir()},
                         {"protocol.json", *(f"{n}.gz" for n in LINED)})
        for path in out.iterdir():
            one, two = path.read_bytes(), (D.VALIDATION_RUN / path.name).read_bytes()
            self.assertEqual(one, two, path.name)
            if path.suffix == ".gz":
                self.assertEqual(gzip.decompress(one), gzip.decompress(two), path.name)
        self.assertEqual(stored(), before)
        with self.assertRaisesRegex(R.Refused, "the raw files are not sealed"):
            R.evaluate(out)
        with self.assertRaisesRegex(I.IntegrityError, "the folder and its manifests differ"):
            I.verify(out, fixture=True)

    def test_the_evaluation_of_the_committed_raw_files(self) -> None:
        raw = self.root / "raw"
        raw.mkdir()
        for path in D.VALIDATION_RUN.iterdir():
            if path.name not in (*MADE, I.manifest_name("metrics")):
                shutil.copyfile(path, raw / path.name)
        there = files(raw)
        with self.assertRaisesRegex(R.Refused, "the run was made by other code"):
            R.evaluate(raw)
        self.assertEqual(files(raw), there)
        self.small_enough("evaluation", evaluated_again, raw)
        for name in MADE:
            self.assertEqual((raw / name).read_bytes(), (D.VALIDATION_RUN / name).read_bytes(), name)

    def test_the_study_input(self) -> None:
        out = self.root / D.STUDY_INPUT
        self.small_enough("study input", handed_over, out)
        self.assertEqual(sha_of(out), STUDY_INPUT)
        self.assertEqual(out.read_bytes(), (D.DESIGN / D.STUDY_INPUT).read_bytes())


if __name__ == "__main__":
    unittest.main()
