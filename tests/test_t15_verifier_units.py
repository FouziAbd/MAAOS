"""T15, A.19: the verifier (`tests.t15_integrity`) reads a run unit by unit, with a reader of its own.

What is asked here: a file that is damaged, or another one at a later reading, is refused; so is one
with the right digest that is not in the order of the protocol, or names a record or a text that is not
there; the rows that are held at once do not grow with the units; two errors of a run are told in the
order of the verifier before A.19, whose messages stand here; the second line of item 10; the limits of
the command; and that the verifier shares no reading with the runner or the evaluator.

The default run takes some cases of every kind, `MAAOS_T15_FULL=1` all of them. With it and the folder of
the stored validation run in `MAAOS_T15_RUN` (its policies are in `blobs`), the committed validation run
and the evidence of stage 2 are verified as in production."""
from __future__ import annotations

import ast
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import weakref
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Sequence, Tuple
from unittest import mock

from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_runs as R
from tests import test_t15_screen as S
from tests.test_t15_integrity import (Case, attempts, evaluated, generator, sealed, stream,
                                      synthetic, verify)

Json = Dict[str, Any]
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "thesis" / "results" / "t15"
FULL = os.environ.get("MAAOS_T15_FULL") == "1" and "MAAOS_T15_RUN" in os.environ
#: Every case of a list; without it some of every kind.
LONG = os.environ.get("MAAOS_T15_FULL") == "1"
LARGE = ("unit_arms.jsonl", "deployments.jsonl", "held_out.jsonl")
ANOTHER = "is not the file of the manifest any more"


def packed(folder: Path) -> Path:
    """The raw files of a made-up run as a real one has them, compressed."""
    for name in (n for n in I.RAW if n.endswith("l")):
        path = folder / name
        if path.exists():
            (folder / f"{name}.gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))
            path.unlink()
    return folder


def small(folder: Path) -> Path:
    """The run of most tests here, whose evidence the fixed messages below are of."""
    synthetic(folder, null=3, injected=1, streams=4, open_loop=10, undeployable=(5, 21),
              unanswered=(1, 3))
    evaluated(folder)
    return sealed(packed(folder))


def final(folder: Path) -> Path:
    synthetic(folder, null=2, injected=1, streams=2, open_loop=20, set_="final")
    evaluated(folder)
    return sealed(folder)


# ── the reader ──────────────────────────────────────────────────────────────────────────────
LINES = [{"n": n, "text": "abc" * (n % 40) + str(n * 7919)} for n in range(900)]
CONTENT = b"".join(I.canonical(x) + b"\n" for x in LINES)
WHOLE = gzip.compress(CONTENT, mtime=0)


def damaged() -> Iterator[Tuple[str, bytes, str]]:
    """What a compressed file can be instead: its bytes, and what is said of it."""
    cut = "EOFError|form"
    for at in (0, 1, 5, 9, 10, 11, len(WHOLE) // 3, len(WHOLE) // 2, len(WHOLE) - 9, len(WHOLE) - 8,
               len(WHOLE) - 5, len(WHOLE) - 1):
        yield f"cut at {at}", WHOLE[:at], cut
    yield "another checksum", WHOLE[:-8] + bytes(4) + WHOLE[-4:], "CRC check failed"
    yield "another length", WHOLE[:-4] + bytes(4), "Incorrect length"
    for more in (b"\0", b"\0" * 600, b"x", WHOLE[:12]):
        yield f"{len(more)} bytes after the end", WHOLE + more, "more than one block, or something"
    yield "a second block", WHOLE + gzip.compress(I.canonical(LINES[0]) + b"\n", mtime=0), "than one"
    yield "a second block without content", WHOLE + gzip.compress(b"", mtime=0), "than one"
    for at in (0, 2, 12, len(WHOLE) // 2, len(WHOLE) - 20):
        other = bytearray(WHOLE)
        other[at] ^= 0x15
        yield f"another byte at {at}", bytes(other), "form|JSON"
    yield "not compressed", CONTENT, "Not a gzipped file"
    yield "a line that is torn", gzip.compress(CONTENT[:-1], mtime=0), "in the middle of a line"
    yield "a line that is no JSON", gzip.compress(CONTENT + b"{\n", mtime=0), "a file is no JSON"
    yield "both", gzip.compress(CONTENT[:9] + b"\n" + CONTENT[9:-1], mtime=0), "the middle of a line"


class TestTheReader(Case):

    def put(self, data: bytes, name: str = "rows.jsonl.gz") -> Dict[str, str]:
        (self.root / name).write_bytes(data)
        return {name: I.sha(data)}

    def test_a_whole_file(self) -> None:
        """Compressed or not, with lines over the pieces in which it is read, and with the fields
        that the header of a compressed file can have."""
        header = WHOLE[:3] + bytes([2 + 4 + 8 + 16]) + WHOLE[4:10]
        named = header + b"\3\0abc" + b"rows\0" + b"a remark\0" + b"xx" + WHOLE[10:]
        for name, data in (("rows.jsonl.gz", WHOLE), ("rows.jsonl.gz", named), ("more.jsonl", CONTENT)):
            digests = self.put(data, name)
            for part in (7, 100, I.PART):
                with mock.patch.object(I, "PART", part):
                    rows = I.Rows(self.root, name.removesuffix(".gz"), digests)
                    self.assertEqual([list(rows), list(rows)], [LINES, LINES])
                    self.assertEqual((rows.begun, rows.ended, rows.found), (2, 2, I.sha(data)))
        self.put(gzip.compress(b"", mtime=0))
        self.assertEqual(I.rows_of(self.root, "rows.jsonl"), [])

    def test_a_damaged_file(self) -> None:
        """Whatever its digest says; and whatever a reader does with the rows that come before the
        damage, a reading of it does not end."""
        for name, data, reason in damaged():
            with self.subTest(name):
                right = self.put(data)
                for digests in (None, right):
                    rows = I.Rows(self.root, "rows.jsonl", digests)
                    with self.assertRaisesRegex(I.IntegrityError, reason), I.well_formed():
                        for _ in rows:
                            pass
                    self.assertEqual((rows.begun, rows.ended, rows.found), (1, 0, None))
                rows = I.Rows(self.root, "rows.jsonl", {"rows.jsonl.gz": I.sha(WHOLE)})
                with self.assertRaisesRegex(I.IntegrityError, ANOTHER), I.well_formed():
                    list(rows)

    def test_a_file_that_changes(self) -> None:
        """Every reading looks at the bytes that it reads, also when they are a whole other file."""
        rows = I.Rows(self.root, "rows.jsonl", self.put(WHOLE))
        self.assertEqual(list(rows), LINES)
        other = gzip.compress(CONTENT.replace(b"7919", b"7920"), mtime=0)
        for data in (other, WHOLE[:-3], WHOLE + b"\0", b""):
            self.put(data)
            with self.assertRaisesRegex(I.IntegrityError, ANOTHER):
                list(rows)
        self.put(WHOLE)
        self.assertEqual(list(rows), LINES)
        self.assertEqual((rows.begun, rows.ended), (6, 2))

    def test_a_table(self) -> None:
        """A file in the place of a dictionary: the same keys, items and values, the errors of a row
        without a key when it is asked for them, and one row in the place of another."""
        listed = [{"unit": u, "arm": a, "n": n} for u in range(3) for a in "ab" for n in range(u + 1)]
        self.put(b"".join(I.canonical(x) + b"\n" for x in listed), "rows.jsonl")
        whole: Dict[Tuple[int, str], List[Json]] = {}
        for x in listed:
            whole.setdefault((x["unit"], x["arm"]), []).append(x)
        table = I.Table(self.root, "rows.jsonl", several=True).named()
        self.assertEqual((list(table), len(table)), (list(whole), 6))
        self.assertEqual((dict(table.items()), list(table.values())), (whole, list(whole.values())))
        self.assertEqual(table[1, "b"], whole[1, "b"])
        with self.assertRaises(KeyError):
            table[9, "a"]
        table[1, "b"] = []
        self.assertEqual(dict(table.items()), {**whole, (1, "b"): []})
        self.assertTrue(table.whole())
        next(table.items())
        self.assertFalse(table.whole())
        each = I.Table(self.root, "rows.jsonl")              # every row for itself
        self.assertEqual((len(each), len(set(each))), (len(listed), 6))
        self.put(b'{"unit":1}\n{"arm":"a"}\n', "rows.jsonl")
        nameless = I.Table(self.root, "rows.jsonl")
        with self.assertRaisesRegex(KeyError, "arm"):
            nameless.named()

    def test_a_table_beside_another(self) -> None:
        items = [(k, str(k)) for k in (1, 2, 5, 7)]
        beside = I.Along(items, None)
        self.assertEqual([beside[k] for k in (0, 1, 1, 2, 3, 4, 7)],
                         [None, "1", "1", "2", None, None, None])     # 5 was not asked for
        strict = I.Along(items)
        self.assertEqual([strict[k] for k in (1, 2, 5, 7, 7)], ["1", "2", "5", "7", "7"])
        with self.assertRaises(KeyError):
            strict[8]


# ── a run ───────────────────────────────────────────────────────────────────────────────────
def pick(rows: Sequence[Json], arm: str, late: bool = False,
         such: Callable[[Json], bool] = lambda r: True) -> Json:
    """The first row of an arm on a start that is not a null one, or the last."""
    found = [r for r in rows if r["arm"] == arm and r["unit"] > 2 and such(r)]
    return found[-1 if late else 0]


def twins(rows: List[Json], late: bool) -> None:
    for r in reversed(rows) if late else rows:
        for x in rows:
            for e, f in zip(r["evaluations"], x["evaluations"]):
                if r is not x and x["unit"] == r["unit"] > 2 and all(
                        e[k] == f[k] for k in ("first", "tables", "policy", "traces")):
                    attempts(e, (0, "ddddddd"))
                    return


def without(rows: List[Json], arm: str, late: bool) -> None:
    x = pick(rows, arm, late)
    rows[:] = [r for r in rows if (r["unit"], r["arm"]) != (x["unit"], x["arm"])]


Change = Callable[[List[Any], bool], Any]
#: An error by its name: the file, and what is done to its rows, at an early unit or at a late one.
ERRORS: Dict[str, Tuple[str, Change]] = {
    "count": ("unit_arms.jsonl", lambda rows, late: pick(rows, "S0", late)["evidence"][-1][-1]
              .__setitem__(1, 99)),
    "index": ("unit_arms.jsonl", lambda rows, late: pick(rows, "S0", late)["evidence"][-1][-1]
              .__setitem__(0, 10 ** 6)),
    "trace": ("unit_arms.jsonl", lambda rows, late: pick(rows, "S1", late)["evaluations"][-1]["traces"]
              .__setitem__(0, "ddddddd")),
    "twins": ("unit_arms.jsonl", twins),
    "dropped": ("unit_arms.jsonl", lambda rows, late: without(rows, "S1", late)),
    "doubled": ("unit_arms.jsonl", lambda rows, late: rows.append(pick(rows, "S1", late))),
    "fields": ("unit_arms.jsonl", lambda rows, late: pick(rows, "S1", late)["looks"][0].update(more=1)),
    "triggers": ("unit_arms.jsonl", lambda rows, late: pick(rows, "H1", late)["deviations"].append(1)),
    "decided": ("unit_arms.jsonl", lambda rows, late: pick(rows, "S1", late, lambda r: any(
        k["failed"] for k in r["looks"]))["looks"][0]["decided"].update(head="0" * 64)),
    "held out": ("held_out.jsonl", lambda rows, late: rows[-late].update(sum="0" * 64)),
    "held index": ("held_out.jsonl", lambda rows, late: rows[-late]["records"][0].__setitem__(0, 10 ** 6)),
    "value": ("deployments.jsonl", lambda rows, late: pick(rows, "S1", late)["record"]["values"][
        "parameters"][0].update(value="1/7")),
    "nameless": ("deployments.jsonl", lambda rows, late: pick(rows, "S1", late).pop("unit")),
    "no chain": ("deployments.jsonl", lambda rows, late: without(rows, "P", late)),
    "kind": ("requests.jsonl", lambda rows, late: rows[-late].update(kind="another")),
    "attempts": ("requests.jsonl", lambda rows, late: [r for r in rows if not r["reused"]][-late]
                 .update(attempts=0)),
    "policy": ("policies.jsonl", lambda rows, late: rows[-late].update(kind="test-qmdp")),
    "text": ("texts.jsonl", lambda rows, late: rows[-late]["text"].update(more=1)),
    "distance": ("metrics.jsonl", lambda rows, late: pick(rows, "S1", late)["looks"][-1].update(
        distance=99)),
    "follow-up": ("metrics.jsonl", lambda rows, late: pick(rows, "S0", late).update(follow_up=99)),
    "better": ("held_out_metrics.jsonl", lambda rows, late: rows[-late].update(better=5)),
    "item 10": ("results.json", lambda rows, late: rows[0]["items"]["10"].update(episodes=99)),
    "recovery": ("results.json", lambda rows, late: rows[0]["recovery"][0].update(units=99)),
    "episodes": ("results.json", lambda rows, late: rows[0]["episodes"][0].update(episodes=1))}
#: Two errors of one run, of which "late" ones stand at the last unit and the others at the first, and
#: what the verifier said of the run before A.19 (at the commit `9b56758`).
SAID: Tuple[Tuple[str, str, str], ...] = (
    ("count, late", "trace", "unit 22, S0, the look at 20: 148 steps, and its episodes completed 50"),
    ("trace, late", "twins", "unit 22, S1, the evaluation at 20, episode 1000, 'ddddddd': 8 attempts in its line"),
    ("twins, late", "held out",
     "the episode at 0: another one in unit 22, S1, the evaluation at 10 than in unit 22, H1, the evaluation "
     "at 10, with the same model, policy and seeds: two outcomes"),
    ("held out, late", "value", "unit 22, held out: other records than its episodes had"),
    ("nameless, late", "trace", "a file does not have its form: KeyError('unit')"),
    ("value, late", "triggers", "unit 22, S1, deployment 3: the record is not the one received"),
    ("fields", "value, late", "unit 3, S1: the failure of the look at 10"),
    ("fields, late", "value", "unit 3, S1, deployment 1: the record is not the one received"),
    ("triggers, late", "attempts", "unit 22, H1: the episodes that give a trigger"),
    ("kind, late", "attempts", "unit 22, H1: other rounds than registered"),
    ("attempts, late", "policy", "unit 22, request 6716d96a: 0 attempts"),
    ("policy, late", "decided", "the policy f2ec3458: its kind"),
    ("policy", "policy, late", "the policy f2ec3458: its kind"),
    ("decided, late", "distance", "unit 21, S1, the look at 10: what it decided"),
    ("distance, late", "better", "(22, 'S1'): the measures at the looks differ"),
    ("distance", "follow-up, late", "(3, 'S1'): the measures at the looks differ"),
    ("follow-up", "distance, late", "(3, 'S0'): another follow-up"),
    ("better, late", "item 10", "unit 22: another held-out comparison"),
    ("item 10", "episodes", "item 10 is not what the raw files give"),
    ("recovery", "episodes", "the recovery table, H1 on B"),
    ("text, late", "count",
     "the text f43af1db04eca6f3ca0d7c89109085e9b2a9482e25c9f8731f924712e1a8a943 is another one"),
    ("index, late", "twins", "a file does not have its form: IndexError('list index out of range')"),
    ("held index", "no chain", "a file does not have its form: IndexError('list index out of range')"),
    ("dropped", "doubled", "a unit is there twice, or a policy"),
    ("doubled, late", "text", "a unit is there twice, or a policy"),
    ("dropped, late", "count", "units or arms differ from the protocol: [(22, 'S1')]"),
    ("no chain, late", "count", "unit 3, S0, the look at 20: 148 steps, and its episodes completed 50"),
    ("no chain", "trace, late", "a file does not have its form: KeyError((3, 'P'))"),
    ("no chain, late", "trace",
     "unit 3, S1, the evaluation at 20, episode 1000, 'ddddddd': the goal, and an end that is another one, or "
     "the reverse"),
    ("held index, late", "doubled", "a file does not have its form: IndexError('list index out of range')"),
    ("episodes", "distance, late", "(22, 'S1'): the measures at the looks differ"),)


class TestAWholeRun(Case):
    whole: Path

    @classmethod
    def setUpClass(cls) -> None:
        holder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(holder.cleanup)
        cls.whole = small(Path(holder.name) / "run")

    def copy(self) -> Path:
        folder = self.root / f"run {len(list(self.root.iterdir()))}"
        shutil.copytree(self.whole, folder)
        return folder

    def changed(self, *errors: Tuple[str, Callable[[List[Any]], Any]]) -> Path:
        """The run with changed files under seals of their own."""
        folder = self.copy()
        for name, change in errors:
            lines = name.endswith("l")
            rows = V.read_json(folder, name, lines)
            rows = rows if lines else [rows]
            change(rows)
            V.write_json(I.stored(folder, name), rows if lines else rows[0], lines)
        return sealed(folder)

    def refused(self, folder: Path, reason: str) -> None:
        with self.assertRaisesRegex(I.IntegrityError, reason):
            verify(folder)

    def test_the_run_is_accepted(self) -> None:
        """Compressed; and every file was read, each time to its end."""
        real, tables = I.Rows.__iter__, []

        def noted(rows: I.Rows) -> Iterator[Any]:
            tables.append(rows)
            return real(rows)
        with mock.patch.object(I.Rows, "__iter__", noted):
            report = verify(self.copy())
        self.assertEqual((report["unit arms"], report["deployments"]), (129, 342))
        self.assertEqual({r.name for r in tables}, set(I.RAW + I.EVALUATED))
        self.assertTrue(all(r.begun == r.ended for r in tables))
        self.assertTrue(all(r.sealed is not None for r in tables if r.name != "results.json"))
        for name in LARGE:
            self.assertGreater(sum(r.name == name for r in tables), 3)

    def test_two_errors(self) -> None:
        """The one that is told is that of the verifier before A.19, word for word."""
        self.assertGreater(len(SAID), 20)
        for first, second, said in SAID if LONG else SAID[::3]:
            with self.subTest(first=first, second=second):
                folder = self.changed(*((name, lambda rows, change=change, late=late: change(rows, late))
                                        for name, change, late in (
                                            (*ERRORS[x.removesuffix(", late")], x.endswith(", late"))
                                            for x in (first, second))))
                with self.assertRaises(I.IntegrityError) as told:
                    verify(folder)
                self.assertEqual(str(told.exception), said)

    def test_a_damaged_raw_file(self) -> None:
        """By its seal; and where the seals were written after the damage, by the reader."""
        for name in LARGE:
            data = (self.whole / f"{name}.gz").read_bytes()
            for n, (what, reason) in enumerate((
                    (data[:len(data) // 2], "EOFError"), (data[:-1], "EOFError"),
                    (data[:-8] + bytes(8), "CRC check failed"),
                    (data[:-4] + bytes(4), "Incorrect length"), (data + b"\0", "more than one block"),
                    (data + gzip.compress(b"", mtime=0), "more than one block"),
                    (gzip.compress(gzip.decompress(data)[:-1], mtime=0), "middle of a line"))):
                with self.subTest(name=name, n=n):
                    folder = self.copy()
                    (folder / f"{name}.gz").write_bytes(what)
                    self.refused(folder, f"{name}.gz is not the file of the manifest")
                    self.refused(sealed(folder), reason)
            folder, other = self.copy(), bytearray(data)
            other[len(data) // 2] ^= 1                       # what it does to the content is open
            (folder / f"{name}.gz").write_bytes(other)
            self.refused(folder, f"{name}.gz is not the file of the manifest")
            self.refused(sealed(folder), "")

    def test_a_file_that_changes_between_two_readings(self) -> None:
        """At every step of the verifier, each file that is read after it: another content, under
        which nothing else would be found, and a file that is damaged."""
        steps = ("check_texts", "check_deployments", "check_requests", "measured", "predicted")

        def at(step: str, name: str, data: bytes) -> None:
            folder = self.copy()
            real = getattr(I.Verifier, step)

            def first(verifier: I.Verifier, *given: Any) -> Any:
                I.stored(folder, name).write_bytes(data)
                return real(verifier, *given)
            with mock.patch.object(I.Verifier, step, first), self.subTest(step=step, name=name):
                self.refused(folder, ANOTHER)
        for name in LARGE:
            data = (self.whole / f"{name}.gz").read_bytes()
            again = gzip.compress(gzip.decompress(data), 1, mtime=0)
            self.assertNotEqual(again, data)
            for step in (steps if LONG else steps[3:4]) if name != "held_out.jsonl" else (
                    "check_texts", "predicted"):
                at(step, name, again)                        # the same rows, in other bytes
            at("measured" if name != "held_out.jsonl" else "predicted", name, data[:-20])
        for name in ("metrics.jsonl", "held_out_metrics.jsonl"):
            at("measured", name, (self.whole / name).read_bytes().replace(b"1", b"1 ", 1))
        # the results are read twice, and the first time it is noted what was judged
        results = (self.whole / "results.json").read_bytes()
        at("check_open_loop", "results.json", results.replace(b":", b": ", 1))

    def test_a_reading_that_was_left(self) -> None:
        """A check that stops within a file has not compared it: the last word is refused."""
        real = I.Verifier.check_requests
        for name in ("rows", "chains", "held"):
            def left(verifier: I.Verifier, name: str = name) -> None:
                next(iter(getattr(verifier, name).items()))
                real(verifier)
            with mock.patch.object(I.Verifier, "check_requests", left):
                self.refused(self.copy(), "a file was not read to its end")

    def test_another_order(self) -> None:
        """Under correct seals, and with the metrics in the same order."""
        def units(rows: List[Json]) -> None:
            mine = [[r for r in rows if r["unit"] == u] for u in dict.fromkeys(r["unit"] for r in rows)]
            rows[:] = [r for part in (mine[1], mine[0], *mine[2:]) for r in part]

        def last_units(rows: List[Json]) -> None:
            rows.sort(key=lambda r: {22: 21, 21: 22}.get(r["unit"], r["unit"]))

        def arms(rows: List[Json]) -> None:
            rows.sort(key=lambda r: (r["unit"], "" if r["unit"] == 7 and r["arm"] == "S1" else "x"))

        def apart(rows: List[Json]) -> None:                 # one after the arms of the next unit
            rows.insert(12, rows.pop(1))

        def number(rows: List[Json]) -> None:
            i = next(i for i, r in enumerate(rows) if r["receipt"]["sequence"] == 2)
            rows[i], rows[i - 1] = rows[i - 1], rows[i]
        both, all_ = ("unit_arms.jsonl", "metrics.jsonl"), (
            "unit_arms.jsonl", "metrics.jsonl", "deployments.jsonl")
        for names, change, reason in (
                (both, units, "the units are in another order"),
                (all_, units, "the units are in another order"),
                (all_, last_units, "the units are in another order"),
                (("deployments.jsonl",), units, "the deployments are in another order"),
                (("deployments.jsonl",), last_units, "the deployments are in another order"),
                (all_, arms, "the arms of a unit are in another order"),
                (both, arms, "the deployments are in another order"),
                (("deployments.jsonl",), arms, "the deployments are in another order"),
                (both, apart, "the units are in another order"),
                (("deployments.jsonl",), apart, "the deployments are in another order"),
                (("deployments.jsonl",), number, "does not follow"),
                (("held_out.jsonl",), units, "the held-out sets are in another order"),
                (("held_out.jsonl",), list.reverse, "the held-out sets are in another order")):
            with self.subTest(names=names, change=change.__name__):
                self.refused(self.changed(*((name, change) for name in names)), reason)

    def test_what_is_missing_or_there_twice(self) -> None:
        def first(rows: List[Json]) -> None:
            rows.insert(0, rows[0])

        def of_no_unit(rows: List[Json]) -> None:
            rows.append(dict(rows[-1], unit=99))

        def of_no_arm(rows: List[Json]) -> None:
            rows.append(dict(rows[-1], arm="L"))

        def of_another(rows: List[Json]) -> None:            # in the chain of the arm before it
            i = next(i for i, r in enumerate(rows) if r["unit"] == 5)
            rows[i].update(unit=rows[i - 1]["unit"], arm=rows[i - 1]["arm"])
        a, d, h = LARGE
        for name, change, reason in (
                (a, first, "there twice"), (a, lambda rows: rows.append(rows[0]), "there twice"),
                (a, lambda rows: rows.pop(), "units or arms differ"),
                (a, lambda rows: rows.pop(40), "units or arms differ"),
                (a, of_no_unit, "units or arms differ"), (a, of_no_arm, "units or arms differ"),
                (d, of_no_unit, "is of another unit or arm"), (d, of_no_arm, "is of another unit or arm"),
                (d, of_another, "of a deployment that is not there|does not follow|KeyError"),
                (d, first, "does not follow"), (d, lambda rows: rows.pop(5), "deployment"),
                (h, first, "there twice"), (h, lambda rows: rows.pop(3), "missing or too many"),
                (h, of_no_unit, "missing or too many")):
            with self.subTest(name=name, reason=reason):
                self.refused(self.changed((name, change)), reason)

    def test_a_record_or_a_text_that_is_not_there(self) -> None:
        """A number below 0 was read from the end of the list."""
        number = len(V.read_json(self.whole, "records.jsonl", True))

        def record(at: Any, late: bool = False) -> Callable[[List[Json]], None]:
            return lambda rows: pick(rows, "S1", late)["evidence"][-1][0].__setitem__(0, at)

        def same(rows: List[Json]) -> None:                  # the record itself, named from the end
            part = pick(rows, "S1")["evidence"][-1][0]
            part[0] -= number

        def episode(rows: List[Json]) -> None:
            pick(rows, "H1")["sequences"][3][0] -= number

        def held(at: Any) -> Callable[[List[Json]], None]:
            return lambda rows: rows[-1]["records"][0].__setitem__(0, at)
        a, d, h = LARGE
        for name, change, reason in (
                (a, record(number), "list index out of range"),
                (a, record(number, True), "list index out of range"),
                (a, record(-1), "-1 is the number of no record"),
                (a, record(True), "True is the number of no record"),
                (a, record("0"), "'0' is the number of no record"),
                (a, same, "is the number of no record"), (a, episode, "is the number of no record"),
                (h, held(number), "list index out of range"),
                (h, held(-number), "is the number of no record"),
                (d, lambda rows: pick(rows, "S1")["record"].update(document="0" * 64), "KeyError"),
                (d, lambda rows: pick(rows, "S1", True)["record"].update(lineage="0" * 64), "KeyError"),
                ("texts.jsonl", lambda rows: rows.pop(), "KeyError"),
                (a, lambda rows: pick(rows, "S1")["evaluations"][-1].update(policy="0" * 64), "item 10"),
                (d, lambda rows: pick(rows, "S1")["receipt"].update(deployment="0" * 64),
                 "not the one received")):
            with self.subTest(name=name, reason=reason):
                self.refused(self.changed((name, change)), reason)

    def test_the_rows_that_are_held_at_once(self) -> None:
        """Whatever the number of units: those of one unit, and the next one that is read ahead."""
        real = I.loaded
        most: Dict[str, List[int]] = {}

        class Row(dict):                                     # which, other than `dict`, can be watched
            pass

        def watched(run: Path) -> Dict[str, int]:
            now, peak = {"rows": 0, "deployments": 0}, {"rows": 0, "deployments": 0}

            def gone(of: str) -> None:
                now[of] -= 1

            def loaded(data: Any) -> Any:
                value = real(data)
                of = "rows" if isinstance(value, dict) and "sequences" in value else \
                    "deployments" if isinstance(value, dict) and "receipt" in value else ""
                if not of:
                    return value
                value = Row(value)
                now[of] += 1
                peak[of] = max(peak[of], now[of])
                weakref.finalize(value, gone, of)
                return value
            with mock.patch.object(I, "loaded", loaded):
                verify(run)
            self.assertEqual(now, {"rows": 0, "deployments": 0})
            return peak
        few = synthetic(self.root / "few", null=2, injected=1, streams=1, open_loop=0)
        evaluated(few)
        for run in (sealed(few), self.whole):
            for of, n in watched(run).items():
                most.setdefault(of, []).append(n)
        self.assertEqual({r["unit"] for r in V.read_json(few, "unit_arms.jsonl", True)}, set(range(7)))
        for of, name, all_ in (("rows", "unit_arms.jsonl", 129), ("deployments", "deployments.jsonl", 342)):
            of_unit = Counter(r["unit"] for r in V.read_json(self.whole, name, True))
            with self.subTest(of):
                self.assertEqual(sum(of_unit.values()), all_)
                self.assertEqual(*most[of])
                self.assertLessEqual(most[of][1], max(of_unit.values()) + 1)

    def test_a_table_in_memory(self) -> None:
        """The checks say the same of dictionaries as of the files."""
        verifier = I.Verifier(self.copy(), stream, True, generator=generator)
        verifier.verify()
        mine, better = verifier.measured(), verifier.predicted()
        held, whole, total = dict(verifier.held.items()), dict(verifier.rows.items()), verifier.in_force()
        first = verifier.chains[5, "S1"]                     # a changed one, after all was counted
        verifier.chains[5, "S1"] = [{**d, "record": {**d["record"], "policy_sha256": ""}} for d in first]
        self.assertGreater(verifier.in_force()[1], total[1])
        verifier.chains[5, "S1"] = first
        verifier.chains, verifier.held = dict(verifier.chains.items()), held
        verifier.rows = whole
        for check in ("check_coverage", "check_deployments", "check_requests", "check_policies",
                      "check_changes"):
            getattr(verifier, check)()
        verifier.undeployed.clear()
        verifier.check_changes()
        self.assertEqual((verifier.measured(), verifier.predicted(), verifier.in_force()),
                         (mine, better, total))
        verifier.check_results(mine, better)
        whole[5, "S1"]["fault_affected"] = True              # and it is seen that one has changed
        with self.assertRaisesRegex(I.IntegrityError, "the measures of the unit differ"):
            verifier.check_metrics(mine)


class TestTheStudyInput(Case):
    """The verifier reads the validation run for the input of the study in the same way."""

    def test_a_run_that_is_damaged_or_changes(self) -> None:
        benchmark, digest = json.loads(D.MANIFEST.read_bytes()), I.sha(D.MANIFEST.read_bytes())
        rows = S.whole_rows(S.RELEVANT)
        design = S.put(self.root / "design", rows)
        whole = S.write_run(self.root / "run", benchmark, digest, lambda made: None)

        def made(run: Path) -> Json:
            with I.well_formed():
                return I.study_input(benchmark, digest, run, design, rows)

        def changed(name: str, change: Callable[[List[Json]], Any], *more: str) -> Path:
            run = self.root / f"run {len(list(self.root.iterdir()))}"
            shutil.copytree(whole, run)
            for file in (name, *more):
                listed = V.read_json(run, file, True)
                change(listed)
                V.write_json(run / f"{file}.gz", listed, True)
            return sealed(run)
        right = made(whole)
        self.assertGreater(len(right["starts"]), 1)
        needed = right["starts"][0]["S1"][0]["unit"]
        u, d = "unit_arms.jsonl", "deployments.jsonl"
        for name, change, more, reason in (
                (u, list.reverse, (d,), "the units are in another order"),
                (u, lambda rows: rows.append(rows.pop(0)), (), "the units are in another order"),
                (d, list.reverse, (), "the deployments are in another order"),
                (d, lambda rows: rows.append(rows.pop(0)), (), "the deployments are in another order"),
                (u, lambda rows: rows.append(rows[0]), (), "there twice"),
                (d, lambda rows: rows.insert(0, rows[0]), (), "there twice"),
                (u, lambda rows: rows.remove(next(r for r in rows if r["unit"] == needed)), (),
                 f"KeyError\\(\\({needed}, "),
                (d, lambda rows: rows.append({**rows[-1], "unit": 10 ** 6}), (),
                 "a deployment is of another unit or arm than the rows"))[::1 if LONG else 2]:
            with self.subTest(reason=reason, name=name), self.assertRaisesRegex(
                    I.IntegrityError, reason):
                made(changed(name, change, *more))
        real = I.check_evaluations
        for name in (u, d):                                  # between the first reading and the second
            run = changed(name, lambda rows: None)
            path = run / f"{name}.gz"

            def later(*given: Any, path: Path = path) -> None:
                path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()), 1, mtime=0))
                real(*given)
            with mock.patch.object(I, "check_evaluations", later), self.subTest(name), \
                    self.assertRaisesRegex(I.IntegrityError, ANOTHER):
                made(run)
        self.assertEqual(made(whole), right)


class TestItemTen(Case):
    """The second line of item 10, on final data alone (A.19)."""

    def test_a_wrong_digest_in_an_added_arm_and_in_a_registered_one(self) -> None:
        """K11. In an arm that was added after the validation it is a violation of item 10 and not of
        the line; in one that was registered before, of both. Item 10 is missed either way."""
        whole = final(self.root / "run")
        report = verify(whole)
        self.assertEqual(report["gate"]["10"], "met")
        for arm, there in (("S0-100", 0), ("S1", 1), *(
                (("S0-1000", 0), ("S0-10000", 0), ("S0", 1)) if LONG else ())):
            folder = self.root / arm
            shutil.copytree(whole, folder)
            for what in ("benchmark", "approved"):
                shutil.copy(self.root / f"run-{what}.json", self.root / f"{arm}-{what}.json")
            shutil.copytree(self.root / "run-live", self.root / f"{arm}-live")
            rows = V.read_json(folder, "unit_arms.jsonl", True)
            row = next(r for r in rows if r["arm"] == arm)
            row["episodes"][1][1] = "0" * 64
            V.write_json(folder / "unit_arms.jsonl", rows, True)
            evaluated(folder)
            results = V.read_json(folder, "results.json", False)
            n = row["episodes"][1][3]
            with self.subTest(arm):
                self.assertEqual((results["items"]["10"]["violations"], results["items"]["10"]["verdict"]),
                                 (n, "missed"))
                line = results[I.REGISTERED_ARMS]
                self.assertEqual(line["violations"], n * there)
                self.assertLess(line["episodes"], results["items"]["10"]["episodes"])
                self.assertEqual(verify(sealed(folder))["gate"]["10"], "missed")
                V.write_json(folder / "results.json", {**results, I.REGISTERED_ARMS: {
                    **line, "violations": n * (1 - there)}}, False)
                with self.assertRaisesRegex(I.IntegrityError, "arms: not what the raw files give"):
                    verify(sealed(folder))

    def test_its_form(self) -> None:
        """Every value of it, final results without it, and results of another set that have it."""
        whole = final(self.root / "run")
        results = V.read_json(whole, "results.json", False)
        line = results[I.REGISTERED_ARMS]
        self.assertEqual(set(line), {"what", "left out", "episodes", "violations"})
        added = {**line, "verdict": "met"}
        for other in ({**line, "episodes": line["episodes"] + 1}, {**line, "violations": 1},
                      {**line, "violations": False}, {**line, "left out": line["left out"][:2]},
                      {**line, "what": "x"}, added, {}, None)[:None if LONG else 3]:
            V.write_json(whole / "results.json", {**results, I.REGISTERED_ARMS: other}, False)
            with self.subTest(other=other), self.assertRaisesRegex(
                    I.IntegrityError, "arms: not what the raw files give"):
                verify(sealed(whole))
        V.write_json(whole / "results.json", {k: x for k, x in results.items()
                                              if k != I.REGISTERED_ARMS}, False)
        with self.assertRaisesRegex(I.IntegrityError, "other results than registered"):
            verify(sealed(whole))
        for set_ in ("validation", "synthetic")[:2 if LONG else 1]:
            folder = synthetic(self.root / set_, null=2, injected=1, streams=2, open_loop=20, set_=set_)
            evaluated(folder)
            verify(sealed(folder))
            stated = V.read_json(folder, "results.json", False)
            self.assertNotIn(I.REGISTERED_ARMS, stated)
            V.write_json(folder / "results.json", {**stated, I.REGISTERED_ARMS: line}, False)
            with self.assertRaisesRegex(I.IntegrityError, "other results than registered"):
                verify(sealed(folder))


# ── the module and its command ──────────────────────────────────────────────────────────────
class TestTheModule(unittest.TestCase):

    def test_it_imports_nothing_of_what_it_verifies(self) -> None:
        """K12: no reading, evaluating or counting code, in no function and by no other module."""
        path = Path(I.__file__)
        named = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                named |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                named |= {node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names)}
        self.assertNotRegex(path.read_text(), r"__import__|importlib")
        mine = {name.split(".")[1] for name in named if name.startswith("tests.")}
        self.assertEqual(mine, {"t12_corpus", "t13_data"})   # the generator and the sampler (A.8, 2)
        loaded = subprocess.run(
            [sys.executable, "-B", "-c", "import sys, tests.t15_integrity, tests.t12_corpus, "
             "tests.t13_data; print(*sorted(m for m in sys.modules if m.startswith('tests.t15')))"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(loaded, ["tests.t15_integrity"])

    def test_the_limits_of_the_machine(self) -> None:
        """Each limit by itself: at it nothing is said, and one byte beyond it something is."""
        fine = {"MemTotal": 16 << 30, "MemAvailable": 7 << 30, "SwapTotal": 4 << 30,
                "SwapFree": (4 << 30) - (256 << 20)}
        self.assertIsNone(I.passed_limit(8 << 30, fine))
        self.assertIsNone(I.passed_limit(0, {**fine, "MemTotal": 13 << 30, "MemAvailable": 4 << 30}))
        for held, machine, what in (
                ((8 << 30) + 1, {}, "8.00 GiB held by this command"),
                (0, {"MemTotal": 8 << 30, "MemAvailable": (4 << 30) - 1}, "available on the machine"),
                (0, {"MemAvailable": (7 << 30) - 1}, "in use on the machine"),
                (0, {"SwapFree": (4 << 30) - (256 << 20) - 1}, "swapped out")):
            with self.subTest(what):
                self.assertIn(what, str(I.passed_limit(held, {**fine, **machine})))
        held, now = I.memory()
        self.assertTrue(0 < held < now["MemTotal"] and set(fine) <= set(now))

    def test_the_limits_of_the_command(self) -> None:
        """4,000,000 KiB of address space, unless there is a lower limit; and the guard ends it."""
        def said(code: str) -> "subprocess.CompletedProcess[str]":
            return subprocess.run([sys.executable, "-B", "-c", "import resource, runpy, sys, time\n"
                                   "from tests import t15_integrity as I\n" + code], cwd=ROOT,
                                  capture_output=True, text=True)
        due = 4_000_000 * 1024
        # what the command itself sets, whatever limit this process was started under
        for there, after in (((-1, -1), due), ((due * 2, -1), due), ((due // 2, -1), due // 2),
                             ((due // 2, due // 4), due // 4)):
            done = said(f"resource.getrlimit = lambda what: {there}\n"
                        "resource.setrlimit = lambda what, limits: print(what == resource.RLIMIT_AS, "
                        "*limits)\nsys.argv = ['x', 'nowhere']\n"
                        "try:\n    runpy.run_module('tests.t15_integrity', run_name='__main__')\n"
                        "except Exception as e:\n    print(type(e).__name__)")
            self.assertEqual(done.stdout.split(), ["True", str(after), str(after), "IntegrityError"],
                             done.stderr)
        lower = said(f"resource.setrlimit(resource.RLIMIT_AS, ({due // 2}, {due // 2}))\n"
                     "I.under_limits()\nprint(*resource.getrlimit(resource.RLIMIT_AS))")
        self.assertEqual(lower.stdout.split(), [str(due // 2)] * 2, lower.stderr)
        begun = time.monotonic()
        ended_ = said("I.HELD = 1\nI.under_limits()\ntime.sleep(60)\nprint('not ended')")
        self.assertEqual((ended_.returncode, ended_.stdout), (1, ""))
        self.assertRegex(ended_.stderr, "stopped by its guard: .* held by this command, and the limit")
        self.assertLess(time.monotonic() - begun, 30)
        blind = said("real, looks = I.memory, []\n"
                     "def memory():\n    looks.append(1)\n    if len(looks) == 2:\n"
                     "        raise MemoryError\n    return real()\n"
                     "I.memory = memory\nI.under_limits()\ntime.sleep(60)\nprint('not ended')")
        self.assertEqual((blind.returncode, blind.stdout), (1, ""))
        self.assertRegex(blind.stderr, "stopped by its guard: it cannot look at the memory .MemoryError.")


# ── the stored validation run (opt-in) ──────────────────────────────────────────────────────
@unittest.skipUnless(FULL, "MAAOS_T15_FULL=1 and MAAOS_T15_RUN: the stored validation run")
class TestTheValidationRun(unittest.TestCase):
    """The committed evidence as production verifies it, with the policy files of the stored run."""
    BENCHMARK = RESULTS / "protocol" / "benchmark_v2.json"

    def test_the_run(self) -> None:
        """The command, in a process of its own under its own limits: the report of the verifier before
        A.19, and at most 2 GiB."""
        begun = time.monotonic()
        code = ("import resource, runpy, sys; runpy.run_module('tests.t15_integrity', run_name='__main__')"
                "; print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, file=sys.stderr)")
        done = subprocess.run(
            [sys.executable, "-B", "-c", code, str(I.VALIDATION_RUN), "--benchmark", str(self.BENCHMARK),
             "--policies", str(Path(os.environ["MAAOS_T15_RUN"]) / "blobs")],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        peak = int(done.stderr.split()[-1]) / 1024
        print(f"\nthe validation run: {time.monotonic() - begun:.0f} s, {peak:.0f} MiB at most")
        self.assertLess(peak, 2_048)
        report = json.loads(done.stdout)
        self.assertEqual({k: report[k] for k in (
            "set", "mode", "live", "policies", "policy files read", "gate", "review required", "files",
            "unit arms", "deployments", "documents", "episodes")}, {
                "set": "validation", "mode": "production", "live": None, "policies": 6_621,
                "policy files read": 6_621, "gate": None, "review required": [], "files": 14,
                "unit arms": 2_240, "deployments": 18_926, "documents": 892, "episodes": 3_897_600})

    def test_the_screen_and_the_study(self) -> None:
        """The screen, the input of the study with the approved digest, the evidence of the three
        passes with both records, and the manifest after the screen, which is made in memory and not
        written; and a copy of that evidence with one changed count is refused."""
        benchmark, design = json.loads(self.BENCHMARK.read_bytes()), I.DESIGN
        stated = (design / I.STUDY_INPUT).read_bytes()
        with I.well_formed():
            digest = I.sha(I.before_the_screen(benchmark))
            _, files = I.validation_run(benchmark, digest, I.VALIDATION_RUN)
            rows = I.check_screen(benchmark, digest, design, I.documents_of(I.VALIDATION_RUN, files))
            made = I.canonical(I.study_input(benchmark, digest, I.VALIDATION_RUN, design, rows)) + b"\n"
            self.assertEqual((made, I.sha(made)), (
                stated, "039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6"))
            I.check_study_input(json.loads(stated), benchmark, I.VALIDATION_RUN, design)
            I.check_passes(design, I.APPROVED)
            manifest = R.designed(
                self.BENCHMARK.read_bytes(), design, stated, (design / I.STUDY_EVIDENCE).read_bytes(),
                R.check_approved(I.APPROVED, I.STUDY_APPROVED, I.sha(stated)))
            self.assertEqual(I.sha(manifest),
                             "b22b860004ed1a6cc302b1cbe70fda8115d4ccdfe63bd57490622776c546e948")
            I.check_handoff(json.loads(manifest), design, I.VALIDATION_RUN)
            evidence = json.loads((design / I.STUDY_EVIDENCE).read_bytes())
            starts = len(evidence["input"]["differences"])
            I.selected(evidence, starts)
            row = evidence["candidates"][0]["cells"][0]
            row["rejections"]["upper"] += 1
            with self.assertRaises(I.IntegrityError):
                I.selected(evidence, starts)
            with tempfile.TemporaryDirectory() as root:
                copy = Path(root) / "design"
                shutil.copytree(design, copy)
                path = copy / "study_evidence_regeneration_1.json"
                changed = json.loads(path.read_bytes())
                changed["candidates"][0]["cells"][0]["rejections"]["upper"] += 1
                path.write_bytes(I.canonical(changed) + b"\n")
                with self.assertRaises(I.IntegrityError):
                    I.check_passes(copy, I.APPROVED)
                with self.assertRaises(I.IntegrityError):
                    I.check_handoff(json.loads(manifest), copy, I.VALIDATION_RUN)


if __name__ == "__main__":
    unittest.main()
