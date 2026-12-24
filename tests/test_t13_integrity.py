"""T13, the verified path to gate G-L (`tests.t13_integrity`; ADR T13, Amendment 3).

The published files are read as they are committed. Every corruption is made in memory on a copy
that shares what it does not change, and every test says which check refuses it, on which file and
record. Where nothing else is said the published bytes are left out, so that it is the comparison of
the records that refuses.

By default one corruption is tried for each check that the gate needs, and the generated clauses
that reach every shape once. `MAAOS_T13_FULL=1` tries every corruption and every generated clause.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import functools
import gc
import hashlib
import io
import json
import os
import pathlib
import random
import sys
import tempfile
import unittest
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple
from unittest import mock

from tests import t13_eval as E
from tests import t13_integrity as I

FULL = os.environ.get("MAAOS_T13_FULL") == "1"
Json = Dict[str, Any]
A, B, C = (I.FILES[x] for x in "ABC")
P = I.PROTOCOL
RUN = {c: k for k, c in enumerate(I.RUN_COLUMNS)}
RUN_C = {c: k for k, c in enumerate(I.RUN_COLUMNS_C)}
FACT = {c: k for k, c in enumerate(I.FACT_COLUMNS)}

#: The recorded gate, and the recorded sums of its clauses.
RECORDED = {"5a": "met", "5b": "missed", "6": "missed", "7": "met", "8": "met", "9": "missed",
            "10": "met"}
SUMS = {
    "A": {"5a recall at 100": (140, 140), "5a precision at 100": (140, 140), "5b at 100": (20, 60),
          "6 at 100": (200, 200), "7 at 100": (200, 200), "8 supported at 100": (4300, 4300),
          "8 contradicted at 100": (50609, 50609), "9 at 100": (0, 60), "9 at 500": (12, 60)},
    "B": {"5a recall at 100": (2077, 2248), "5a precision at 100": (2077, 2204),
          "5b at 100": (259, 352), "6 at 100": (2040, 2600), "7 at 100": (2587, 2600),
          "8 supported at 100": (19617, 19724), "8 contradicted at 100": (99256, 99284),
          "9 at 100": (17, 480), "9 at 500": (20, 480)},
    "C": {"10 at 100": (160, 160), "10 at 500": (160, 160)}}

#: The published files as the command parses them, and what it returns and prints on them.
FILES: Dict[str, Json] = {}
COMMAND: Dict[str, Any] = {}


def setUpModule() -> None:
    """The command, once for the module. An interval is kept once it is computed. The parsed files
    hold many objects and no cycle: the collector finds nothing in them and takes its time."""
    if gc.isenabled():
        gc.disable()
        unittest.addModuleCleanup(gc.enable)
    kept = mock.patch.object(I, "percentiles", functools.lru_cache(maxsize=None)(I.percentiles))
    kept.start()
    unittest.addModuleCleanup(kept.stop)
    unittest.addModuleCleanup(FILES.clear)
    unittest.addModuleCleanup(COMMAND.clear)
    parsed = I.parsed

    def keep(contents: Mapping[str, bytes]) -> Dict[str, Json]:
        FILES.update(parsed(contents))
        return dict(FILES)
    with mock.patch.object(I, "parsed", side_effect=keep):
        COMMAND.update(zip(("status", "out", "err"), command([])))


def command(argv: Sequence[str]) -> Tuple[int, str, str]:
    with contextlib.redirect_stdout(io.StringIO()) as out, \
            contextlib.redirect_stderr(io.StringIO()) as err:
        status = I.main(argv)
    return status, out.getvalue(), err.getvalue()


def changed(x: Any, path: Tuple[Any, ...], act: Callable[[Any], Any]) -> Any:
    """`x` with `act` of what stands at the path; a copy of what is on the path, and the rest
    shared."""
    if not path:
        return act(x)
    out = copy.copy(x)
    out[path[0]] = changed(x[path[0]], path[1:], act)
    return out


def without(key: Any) -> Callable[[Any], Any]:
    def act(x: Any) -> Any:
        out = copy.copy(x)
        del out[key]
        return out
    return act


def value(new: Any) -> Callable[[Any], Any]:
    return lambda _: new


def run_at(file: str, start: str, evidence: str, size: int, arm: str = I.GATED) -> int:
    """The place of a run on set A or B."""
    raw = FILES[file]["raw"]
    s = [x["id"] for x in raw["starts"]].index(start)
    a = [x["name"] for x in raw["arms"]].index(arm)
    return next(k for k, r in enumerate(raw["runs"])
                if (r[0], r[1], r[2], r[3]) == (s, evidence, size, a))


class TestPublished(unittest.TestCase):
    """The files as they are committed."""
    result: Json

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = json.loads(COMMAND["out"])

    def test_the_bytes(self) -> None:
        self.assertEqual(sorted(I.PUBLISHED), sorted(p.name for p in I.PLACE.iterdir()))
        for name, sha256 in I.PUBLISHED.items():
            self.assertEqual(hashlib.sha256((I.PLACE / name).read_bytes()).hexdigest(), sha256)

    def test_what_was_compared(self) -> None:
        nine = {"gate": 9, "gate without overlaps": 9}
        self.assertEqual(self.result["compared"], {
            "published files": 6,
            "set A": {"starts": 22, "runs": 9240, "facts": 9240, "units": 20, "clauses": nine},
            "set B": {"starts": 308, "runs": 27720, "facts": 27720, "units": 40,
                      "clauses": {**nine, "gate without overlaps": 0}},
            "set C": {"starts": 10, "runs": 700, "facts": 0, "units": 20,
                      "clauses": {"gate": 2, "gate with known cases": 2}}})

    def test_the_gate(self) -> None:
        """The recorded verdicts and sums, and what the frozen code reads from the stored ones."""
        found = self.result["gate"]
        self.assertEqual({k: x["verdict"] for k, x in found.items()}, RECORDED)
        self.assertEqual({k for x in found.values() for k, v in x["clauses"].items()
                          if v != I.MET}, {"A: 5b at 100", "B: 5b at 100", "B: 6 at 100",
                                           "A: 9 at 500"})
        stored = {which: FILES[file]["evaluation"] for which, file in I.FILES.items()}
        self.assertEqual(found, E.judge(stored))
        for which, sums in SUMS.items():
            self.assertEqual({k: (x["numerator"], x["denominator"])
                              for k, x in stored[which]["gate"].items()}, sums)

    def test_the_constants_are_the_frozen_ones(self) -> None:
        self.assertEqual([(c.name, c.threshold, c.sense, c.sizes, c.roles) for c in I.CLAUSES],
                         [(i.name, i.threshold, i.sense, i.sizes, i.roles) for i in E.ITEMS])
        self.assertEqual((I.RESAMPLES, I.SEED, I.ALPHA, I.DECIMALS, I.UNTRIED),
                         (E.RESAMPLES, E.SEED, E.ALPHA, E.DECIMALS, E.UNTRIED))

    def test_the_command(self) -> None:
        """Accepted on the published files, and refused on a directory with a changed one."""
        self.assertEqual((COMMAND["status"], COMMAND["err"]), (0, ""))
        self.assertEqual(sorted(self.result), ["compared", "gate"])
        with tempfile.TemporaryDirectory() as work:
            (pathlib.Path(work) / C).write_bytes((I.PLACE / C).read_bytes() + b"\n")
            self.command_refused(work, C, "sha256")

    def command_refused(self, work: str, file: str, record: str) -> None:
        status, out, err = command(["--place", work])
        self.assertEqual((status, out), (1, ""))
        self.assertTrue(err.startswith(f"refused: {file}: published bytes: {record}: "), err)

    @unittest.skipUnless(FULL, "the command on the last file is behind MAAOS_T13_FULL=1")
    def test_the_command_on_the_last_file(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            place = copied(work)
            (place / P).write_bytes((I.PLACE / P).read_bytes() + b"\n")
            self.command_refused(work, P, "sha256")
            (place / P).unlink()
            self.command_refused(work, P, "the file")


def copied(work: str) -> pathlib.Path:
    place = pathlib.Path(work)
    for name in I.PUBLISHED:
        (place / name).write_bytes((I.PLACE / name).read_bytes())
    return place


class Corrupted(unittest.TestCase):
    def refused(self, files: Mapping[str, Json], check: str, file: str, record: str
                ) -> I.Inconsistent:
        with self.assertRaises(I.Inconsistent) as e:
            I.recomputed(files)
        self.assertEqual((e.exception.check, e.exception.file), (check, file), str(e.exception))
        self.assertRegex(e.exception.record, record)
        return e.exception

    def one(self, path: Tuple[Any, ...], act: Callable[[Any], Any], check: str, record: str
            ) -> I.Inconsistent:
        """One change at a path that begins with the file."""
        return self.refused(changed(FILES, path, act), check, path[0], record)


class TestTheAuditsCases(Corrupted):
    """Finding D1-01: the frozen gate reads the stored verdicts."""

    @staticmethod
    def verdicts_rewritten() -> Dict[str, Json]:
        files = dict(FILES)
        for file in (A, B):
            for name, x in FILES[file]["evaluation"]["gate"].items():
                if x["verdict"] == I.MISSED:
                    files = changed(files, (file, "evaluation", "gate", name, "verdict"),
                                    value(I.MET))
        return files

    def test_the_verdicts_alone(self) -> None:
        files = self.verdicts_rewritten()
        read = E.judge({which: files[file]["evaluation"] for which, file in I.FILES.items()})
        self.assertEqual({x["verdict"] for x in read.values()}, {E.MET})       # why this path is
        with mock.patch.object(I, "spread", side_effect=AssertionError("an interval")):
            e = self.refused(files, "a clause", A, "^gate > 5b at 100 > verdict$")
            self.assertEqual((e.found, e.wanted), (I.MET, I.MISSED))
        self.refused({**files, A: FILES[A]}, "a clause", B, "^gate > 5b at 100 > verdict$")

    def test_the_facts_and_the_counts_as_well(self) -> None:
        """The stated limit: files that agree with themselves pass every check but the published
        bytes, which refuse them."""
        files = dict(FILES)
        for which, file in (("A", A), ("B", B)):
            data = files[file]
            raw, found = data["raw"], data["evaluation"]
            alone = {k for k, x in enumerate(found["fact classes"]) if len(x) == 1}
            facts = []
            for run, fact in zip(raw["runs"], found["facts"]):
                role = raw["starts"][run[0]]["role"]
                if run[3] == 0 and (role, run[2]) in (("new", 100), ("null", 100), ("null", 500)):
                    fact = list(fact)
                    fact[FACT["family"]] = True
                    if role == "new" and fact[FACT["class"]] not in alone:
                        fact[FACT["class member written"]] = fact[FACT["class reported"]] = True
                facts.append(fact)
            files[file] = changed(data, ("evaluation", "facts"), value(facts))
            files[file] = self.with_its_clauses(which, files)
        out = I.recomputed(files)
        self.assertEqual({x["verdict"] for x in out["gate"].values()}, {I.MET})
        self.the_bytes_refuse(files, B, A)

    @staticmethod
    def with_its_clauses(which: str, files: Mapping[str, Json]) -> Json:
        """Set A or B with the stored clauses rewritten to what its rows and facts give."""
        data = files[I.FILES[which]]
        for block, own in I.blocks_of_facts(which, data, files[P]).items():
            stored = data["evaluation"][block]
            data = changed(data, ("evaluation", block), value({name: {
                **{k: x for k, x in stored[name].items() if k == "text"},
                **I.clause(*sums, I.UNITS[which])} for name, sums in own.items()}))
        return data

    def the_bytes_refuse(self, files: Mapping[str, Json], *names: str) -> None:
        """Each of the changed files by itself, beside the published others."""
        with tempfile.TemporaryDirectory() as work:
            place = copied(work)
            for file in names:
                (place / file).write_text(json.dumps(files[file]), encoding="utf-8")
                with self.assertRaises(I.Inconsistent) as e:
                    I.gate(place)
                self.assertEqual((e.exception.check, e.exception.file, e.exception.record),
                                 ("published bytes", file, "sha256"))
                (place / file).write_bytes((I.PLACE / file).read_bytes())
            self.assertEqual(sorted(I.check_published(place)), sorted(I.PUBLISHED))

    @unittest.skipUnless(FULL, "the limit on the starts is behind MAAOS_T13_FULL=1")
    def test_the_roles_of_the_starts_as_well(self) -> None:
        """The stated limit on the start documents: the null starts of A made known cases in the
        protocol, in the raw part and in the stored clauses. Item 9 has then no case on A."""
        files = dict(FILES)
        null = [k for k, s in enumerate(FILES[A]["raw"]["starts"]) if s["role"] == I.NULL]
        self.assertEqual(len(null), 3)
        for k in null:
            files = changed(files, (A, "raw", "starts", k, "role"), value(I.KNOWN))
            files = changed(files, (P, "starts", "a", k, "role"), value(I.KNOWN))
        self.refused(files, "a clause", A, "^gate > ")             # the stored clauses not yet
        files[A] = self.with_its_clauses("A", files)
        nine = I.recomputed(files)["gate"]["9"]
        self.assertEqual(nine, {"verdict": I.MET, "clauses": {
            "A: 9 at 100": I.NO_CASE, "A: 9 at 500": I.NO_CASE,
            "B: 9 at 100": I.MET, "B: 9 at 500": I.MET}})
        self.the_bytes_refuse(files, A, P)


class TestClauses(Corrupted):
    """A stored clause that its facts, or the constants of the ADR, do not give."""

    def parts(self, *cases: Tuple[str, str, str, str, Callable[[Any], Any]]) -> None:
        for file, block, name, key, act in cases:
            with self.subTest(file=file, name=name, key=key):
                self.one((file, "evaluation", block, name, key), act, "a clause",
                         f"^{block} > {name} > {key}$")

    def test_a_part_of_a_clause(self) -> None:
        self.parts((A, "gate", "5b at 100", "numerator", value(60)),
                   (B, "gate", "6 at 100", "threshold", value("3/4")),
                   (C, "gate", "10 at 500", "verdict", value(I.MISSED)))

    @unittest.skipUnless(FULL, "every part of a clause is behind MAAOS_T13_FULL=1")
    def test_every_part_of_a_clause(self) -> None:
        def add(x: Any) -> Any:
            return x + 1
        self.parts(
                (B, "gate", "6 at 100", "denominator", value(2040)),
                (A, "gate", "9 at 500", "sense", value(">=")),
                (B, "gate", "5a recall at 100", "value", value(0.95)),
                (A, "gate", "9 at 100", "units", add),
                (A, "gate", "9 at 100", "unit", value("model")),
                (B, "gate", "7 at 100", "text", value("another text")),
                (B, "gate", "7 at 100", "numerator", value(2587.0)),
                (A, "gate without overlaps", "5b at 100", "numerator", value(40)),
                (A, "gate without overlaps", "5b at 100", "verdict", value(I.MET)),
                (C, "gate", "10 at 500", "numerator", value(159)),
                (C, "gate with known cases", "10 at 100", "denominator", value(160)))

    def beside(self, *cases: Tuple[Tuple[Any, ...], Callable[[Any], Any], str]) -> None:
        for (file, *path), act, record in cases:
            with self.subTest(file=file, path=path, record=record):
                self.one((file, "evaluation", "gate", *path), act, "beside a verdict",
                         f"^gate > {record}$")

    def test_beside_a_verdict(self) -> None:
        self.beside(
            ((B, "6 at 100", "interval", 0), value(0.800001), "6 at 100 > interval"),
            ((A, "5b at 100", "bound", "bound"), value(0.139108), "5b at 100 > bound"))

    @unittest.skipUnless(FULL, "everything beside a verdict is behind MAAOS_T13_FULL=1")
    def test_everything_beside_a_verdict(self) -> None:
        self.beside(
                ((B, "6 at 100", "interval", 1), value(0.799999), "6 at 100 > interval"),
                ((B, "6 at 100", "percentiles", 1), value(0.9), "6 at 100 > percentiles"),
                ((B, "6 at 100"), without("words"), "6 at 100 > words"),
                ((B, "7 at 100"), lambda x: {**x, "words": I.NOT_SEPARATED},
                 "7 at 100 > words"),
                ((A, "9 at 100", "bound", "affected"), value(1), "9 at 100 > bound"),
                ((A, "9 at 100"), without("bound"), "9 at 100 > bound"),
                ((C, "10 at 100", "bound", "units"), value(200), "10 at 100 > bound"),
                ((A, "9 at 500"), lambda x: {**x, "note": ""}, "9 at 500 > note"),
                # a value that reads like the word for an absent one
                ((A, "9 at 500"), lambda x: {**x, "note": "nothing"}, "9 at 500 > note"),
                ((B, "7 at 100"), lambda x: {**x, "words": "nothing"}, "7 at 100 > words"),
                ((B, "6 at 100"), lambda x: {**x, "bound": "nothing"}, "6 at 100 > bound"))

    def test_a_deleted_clause(self) -> None:
        self.one((A, "evaluation", "gate"), without("9 at 500"), "the names of the clauses",
                 "^gate$")

    @unittest.skipUnless(FULL, "every name of a clause is behind MAAOS_T13_FULL=1")
    def test_the_names_of_the_clauses(self) -> None:
        for file, block, act in (
                (B, "gate", without("6 at 100")),
                (B, "gate", lambda x: {**x, "9 at 20": x["9 at 100"]}),
                (A, "gate without overlaps", value({})), (C, "gate", without("10 at 500")),
                (B, "gate without overlaps", lambda x: FILES[B]["evaluation"]["gate"])):
            with self.subTest(file=file, block=block):
                self.one((file, "evaluation", block), act, "the names of the clauses",
                         f"^{block}$")

    @unittest.skipUnless(FULL, "the clauses with the known cases is behind MAAOS_T13_FULL=1")
    def test_a_known_case_counted_as_new(self) -> None:
        """The clauses with the known cases in the place of the gated ones."""
        every = FILES[C]["evaluation"]["gate with known cases"]
        e = self.one((C, "evaluation", "gate"), value(every), "a clause",
                     "^gate > 10 at 100 > numerator$")
        self.assertEqual((e.found, e.wanted), (200, 160))


class TestRecords(Corrupted):
    """Facts, runs, starts and the protocol that do not fit together."""

    def facts(self, *cases: Tuple[str, int, str, Callable[[Any], Any], str]) -> None:
        for file, k, column, act, record in cases:
            with self.subTest(file=file, column=column, record=record):
                self.one((file, "evaluation", "facts", k, FACT[column]), act, "a clause",
                         f"^gate > {record}$")

    def test_a_fact(self) -> None:
        self.facts((A, run_at(A, "true", "stream 0", 500), "family", lambda x: not x,
                    "9 at 500 > numerator"))

    @unittest.skipUnless(FULL, "a fact of every clause is behind MAAOS_T13_FULL=1")
    def test_a_fact_of_every_clause(self) -> None:
        b = run_at(B, "G200:R1:Tweak/observation/chime:rask(u,tav1)", "G200 seed 0", 100)
        self.facts(
                (B, b, "family", lambda x: not x, "6 at 100 > numerator"),
                (B, b, "written back", lambda x: not x, "5a recall at 100 > numerator"),
                (B, b, "elements added", lambda x: x + 1, "5a precision at 100 > denominator"),
                (B, b, "no worse than the start", lambda x: not x, "7 at 100 > numerator"),
                (B, b, "labels", lambda x: [[x[0][0] + 1, x[0][1] + 1], x[1]],
                 "8 supported at 100 > numerator"),
                (B, b, "labels", lambda x: [x[0], [x[1][0], x[1][1] + 1]],
                 "8 contradicted at 100 > denominator"))

    def test_a_row_too_few(self) -> None:
        self.one((A, "evaluation", "facts"), without(7), "facts and runs",
                 "^the number of facts$")

    @unittest.skipUnless(FULL, "every row too few or too many is behind MAAOS_T13_FULL=1")
    def test_a_row_too_few_or_too_many(self) -> None:
        k = 200
        for file in (A, B):
            for act, record in ((without(k), f"^run {k}$"),
                                (without(-1), f"^run {len(FILES[file]['raw']['runs']) - 1}$"),
                                (lambda x: [*x[:k], x[k - 1], *x[k:]], f"^run {k}$"),
                                (lambda x: [*x[:k], x[k - 1], *x[k + 1:]], f"^run {k}$"),
                                (lambda x: [*x, x[-1]],
                                 f"^run {len(FILES[file]['raw']['runs'])}$")):
                files = changed(FILES, (file, "raw", "runs"), act)
                files = changed(files, (file, "evaluation", "facts"), act)
                self.refused(files, "the design", file, record)
        self.one((C, "raw", "runs"), without(3), "the design", "^run 3$")
        self.one((C, "raw", "runs"), lambda x: [*x, x[0]], "the design", "^run 700$")

    def test_a_run_labelled_anew(self) -> None:
        k = run_at(A, "true", "stream 0", 500)
        self.one((A, "raw", "runs", k, RUN["size"]), value(200), "the design", f"^run {k}$")

    @unittest.skipUnless(FULL, "every label of a run is behind MAAOS_T13_FULL=1")
    def test_every_label_of_a_run(self) -> None:
        k = run_at(A, "true", "stream 0", 500)
        for path, new in (((A, "raw", "runs", k, RUN["arm"]), 1),
                          ((A, "raw", "runs", k, RUN["start"]), 1),
                          ((A, "raw", "runs", k, RUN["evidence"]), "stream 1"),
                          ((B, "raw", "runs", k, RUN["evidence"]), "G239 seed 0"),
                          ((C, "raw", "runs", k, RUN_C["source"]), "direct"),
                          ((C, "raw", "runs", k, RUN_C["stream"]), 11)):
            with self.subTest(path):
                self.one(path, value(new), "the design", f"^run {k}$")

        def exchange(runs: List[Any]) -> List[Any]:
            """Two runs under each other's names: every run of the design is there once."""
            out = list(runs)
            for i, j in ((k, k + 3), (k + 3, k)):
                out[i] = [*runs[j][:4], *runs[i][4:]]
            return out
        self.one((A, "raw", "runs"), exchange, "the design", f"^run {k}$")
        # equal in Python, and another value in the file
        a = run_at(A, "true", "stream 0", 100)
        c = next(k for k, r in enumerate(FILES[C]["raw"]["runs"])
                 if (r[RUN_C["source"]], r[RUN_C["stream"]]) == ("direct", 1))
        for file, k, column, new in ((A, a, RUN["size"], 100.0), (C, c, RUN_C["stream"], True)):
            self.assertEqual(FILES[file]["raw"]["runs"][k][column], new)
            self.one((file, "raw", "runs", k, column), value(new), "the design", f"^run {k}$")

    @unittest.skipUnless(FULL, "the indices of a run is behind MAAOS_T13_FULL=1")
    def test_an_index(self) -> None:
        for file, column, new in ((A, "start", -1), (A, "start", 22), (B, "arm", 3),
                                  (B, "arm", True), (A, "document", 10 ** 6), (B, "report", -2),
                                  (A, "patches", [-1])):
            with self.subTest(file=file, column=column, new=new):
                self.one((file, "raw", "runs", 5, RUN[column]), value(new), "an index of a run",
                         f"^{column} of run 5$")
        self.one((C, "raw", "runs", 5, RUN_C["patches"]), value([999]), "an index of a run",
                 "^patches of run 5$")
        self.one((A, "evaluation", "facts", 5, FACT["class"]), value(-1), "form",
                 "^the class of fact 5$")

    @unittest.skipUnless(FULL, "the starts and the arms is behind MAAOS_T13_FULL=1")
    def test_the_starts_and_the_arms(self) -> None:
        starts = FILES[A]["raw"]["starts"]
        k = next(k for k, s in enumerate(starts) if s["role"] == I.KNOWN)
        path: Tuple[Any, ...] = ("raw", "starts", k, "role")
        self.one((A, *path), value(I.NEW), "the starts", f"^start {k}$")
        # in the protocol as well: the runs it would count are not in the sums
        files = changed(FILES, (A, *path), value(I.NEW))
        files = changed(files, (P, "starts", "a", k, "role"), value(I.NEW))
        self.refused(files, "a clause", A, "^gate > ")
        c = next(k for k, s in enumerate(FILES[C]["raw"]["starts"]) if s["role"] == I.KNOWN)
        self.one((C, "raw", "starts", c, "role"), value(I.NEW), "the starts", f"^start {c}$")
        files = changed(FILES, (C, "raw", "starts", c, "role"), value(I.NEW))
        files = changed(files, (P, "starts", "c", c, "role"), value(I.NEW))
        e = self.refused(files, "a clause", C, "^gate > 10 at 100 > numerator$")
        self.assertEqual((e.found, e.wanted), (160, 180))
        self.one((B, "raw", "starts"), without(-1), "an index of a run", "^start of run ")
        self.one((B, "raw", "starts"), lambda x: [*x, x[-1]], "the starts",
                 "^the number of starts$")
        self.one((A, "raw", "arms", 0, "factor"), value(1), "the arms", "^arms$")
        self.one((A, "evaluation", "learner"), value("learner, BIC"), "the gated arm",
                 "^learner$")

    def test_an_item_of_the_protocol(self) -> None:
        self.one((P, "items", 3, "threshold"), value("3/4"), "the registered gate",
                 "^threshold of item 6$")

    @unittest.skipUnless(FULL, "the rest of the protocol is behind MAAOS_T13_FULL=1")
    def test_the_protocol(self) -> None:
        for path, new, record in (
                (("items", 7, "sense"), ">=", "sense of item 9"),
                (("items", 7, "sizes"), [100], "sizes of item 9"),
                (("items", 8, "starts"), ["new", "known"], "starts of item 10"),
                (("items", 0, "name"), "5a", "the names of the items"),
                (("bootstrap", "seed"), 14, "bootstrap"),
                (("bootstrap", "units", "b"), "seed", "bootstrap"),
                (("arms", 0, "name"), "learner, BIC", "the gated arm"),
                (("stand-in",), True, "stand-in")):
            with self.subTest(path):
                self.one((P, *path), value(new), "the registered gate", f"^{record}$")
        self.one((P, "items"), without(2), "the registered gate", "^the names of the items$")
        for which in "abc":
            self.one((P, "runs", which), lambda x: x - 1, "the number of runs",
                     f"^runs of set {which.upper()}$")
        files = changed(FILES, (P, "plans", "a", "train"), without(-1))
        self.refused(files, "the number of runs", P, "^runs of set A$")
        self.refused(changed(files, (P, "runs", "a"), value(8778)), "the design", A,
                     "^run 8778$")
        self.refused(changed(FILES, (P, "items", 3, "definition"), value("x")), "a clause", A,
                     "^gate > 6 at 100 > text$")

    @unittest.skipUnless(FULL, "every other form of a file is behind MAAOS_T13_FULL=1")
    def test_a_file_of_another_form(self) -> None:
        for path, act, record in (
                ((A, "format"), value("maaos-t13/2"), "^format$"),
                ((B, "set"), value("a"), "^set$"),
                ((B,), lambda x: {**x, "more": 0}, "^the parts of the file$"),
                ((C,), without("evaluation"), "^the parts of the file$"),
                ((A, "raw", "columns"), lambda x: [x[1], x[0], *x[2:]], "^columns$"),
                ((B, "evaluation", "fact columns"), without(3), "^fact columns$"),
                ((A, "raw", "runs", 4), without(-1), "^the number of values of run 4$"),
                ((A, "evaluation", "facts", 4), without(-1), "^the number of values of fact 4$"),
                ((P, "format"), value("x"), "^format$"),
                ((A, "raw"), without("documents"), "^the file$"),
                ((A, "raw"), value([]), "^the file$"),
                ((B, "evaluation"), without("fact classes"), "^the file$"),
                ((P,), without("bootstrap"), "^the protocol$"),
                ((P, "plans", "b"), without("seeds"), "^the protocol$"),
                ((C, "raw"), without("literals"), "^the clauses$"),
                ((B, "evaluation"), without("gate"), "^the clauses$"),
                ((B, "evaluation", "gate", "6 at 100"), value(None), "^the clauses$"),
                ((B, "evaluation", "facts", run_at(B, "G200:true", "G200 seed 0", 100),
                  FACT["family"]), value(1), "^the clauses$")):
            with self.subTest(path):
                self.one(path, act, "form", record)
        self.one((C, "raw", "starts", 0), without("target"), "the starts", "^start 0$")
        self.refused({k: x for k, x in FILES.items() if k != B}, "form", B, "^the file$")
        for text in (b"{", b"\xff", b"\"\"" + b"x"):
            with self.assertRaises(I.Inconsistent) as e:
                I.parsed({name: text for name in I.PUBLISHED})
            self.assertEqual((e.exception.check, e.exception.record), ("form", "the file"))


class TestSetC(Corrupted):
    """Item 10 is read from the raw rows alone."""

    WHAT = "the reading of the removed precondition"

    def loop_run(self) -> int:
        """The first run on a removal that is no known case."""
        raw = FILES[C]["raw"]
        k = next(k for k, r in enumerate(raw["runs"]) if raw["starts"][r[0]]["role"] == I.NEW)
        self.assertEqual(raw["runs"][k][RUN_C["source"]], "loop")
        return k

    def test_a_reading(self) -> None:
        k = self.loop_run()
        self.one((C, "raw", "runs", k, RUN_C["removed"], 0), value("no refusal"), self.WHAT,
                 f"^run {k}$")

    @unittest.skipUnless(FULL, "every part of a reading is behind MAAOS_T13_FULL=1")
    def test_every_part_of_a_reading(self) -> None:
        raw, k = FILES[C]["raw"], self.loop_run()
        run = raw["runs"][k]
        for column in (1, 2):
            self.one((C, "raw", "runs", k, RUN_C["removed"], column), lambda x: x + 1, self.WHAT,
                     f"^run {k}$")
        # in both places of the run
        _, *signed = raw["starts"][run[0]]["target"]
        files = changed(FILES, (C, "raw", "runs", k, RUN_C["removed"], 0), value("no refusal"))
        files = changed(files, (C, "raw", "runs", k, RUN_C["readings"],
                                raw["literals"].index(signed), 0),
                        value(raw["reading names"].index("no refusal")))
        e = self.refused(files, "a clause", C, "^gate > 10 at 100 > numerator$")
        self.assertEqual((e.found, e.wanted), (160, 159))

    @unittest.skipUnless(FULL, "a patch that names the precondition is behind MAAOS_T13_FULL=1")
    def test_a_patch_that_names_the_precondition(self) -> None:
        raw, k = FILES[C]["raw"], self.loop_run()
        _, skill, _, text = raw["starts"][raw["runs"][k][0]]["target"]
        literal = E._literal_of(text)
        other = {**literal, "name": f"not_{literal['name']}"}
        atom = {"literal": literal, "positive": False}
        for operation, named in (
                ({"op": "add_precondition", "skill": skill, "literal": literal}, True),
                ({"op": "split_case", "node": f"{skill}/outcome", "atom": atom}, True),
                ({"op": "add_precondition", "skill": skill, "literal": other}, False),
                ({"op": "add_precondition", "skill": "Other", "literal": literal}, False),
                ({"op": "add_effect", "skill": skill, "literal": literal}, False),
                ({"op": "split_case", "node": f"{skill}/observation/status", "atom": atom}, False),
                ({"op": "split_case", "node": f"{skill}/outcome",
                  "atom": {"equals": ["agent", "A"]}}, False)):
            with self.subTest(operation):
                self.assertEqual(I.names(operation, skill, text), named)
                self.assertEqual(E.names_literal([json.dumps([operation])], skill, text), named)
                at = {"patch fields": len(raw["patch fields"]), "patches": len(raw["patches"]),
                      "patch values": len(raw["patch values"])}
                keys = sorted(operation)
                own = [at["patch fields"], *range(at["patch values"],
                                                  at["patch values"] + len(keys))]
                files = dict(FILES)
                for table, more in (("patch fields", [keys]), ("patches", [[own]]),
                                    ("patch values", [operation[x] for x in keys])):
                    files = changed(files, (C, "raw", table), lambda x, m=more: [*x, *m])
                files = changed(files, (C, "raw", "runs", k, RUN_C["patches"]),
                                lambda x: [*x, at["patches"]])
                if named:
                    self.refused(files, "a clause", C, "^gate > 10 at 100 > numerator$")
                else:
                    self.assertEqual(I.recomputed(files)["gate"]["10"]["verdict"], I.MET)


class TestGenerated(unittest.TestCase):
    """The clause and the item rule on generated cases, against the frozen code."""

    @staticmethod
    def table(rng: random.Random, kind: str) -> Dict[str, Tuple[int, int, bool]]:
        out = {}
        for k in rng.sample(range(30), rng.randint(1, 7)):
            den = 0 if kind == "no case" or rng.random() < 0.2 else rng.randint(1, 9)
            num = den if kind == "none affected" else rng.randint(0, den)
            hit = {"none affected": False, "all affected": True}.get(kind, num < den)
            out[f"stream {k}"] = (num, den, hit)
        return out

    def test_the_clauses(self) -> None:
        """The last twelve of the generated clauses: they reach every shape, and every kind of
        table with both senses."""
        self.clauses(range(36, 48))

    @unittest.skipUnless(FULL, "the whole list of generated clauses is behind MAAOS_T13_FULL=1")
    def test_all_the_clauses(self) -> None:
        self.clauses(range(48))

    def clauses(self, chosen: Sequence[int]) -> None:
        """These of the 48 generated clauses, which reach every verdict, sense and form."""
        rng = random.Random(1310)
        seen = set()
        kinds = ("any", "any", "no case", "none affected", "all affected", "on the threshold")
        for k in range(48):
            kind, sense = kinds[k % len(kinds)], (">=", "<=")[k // len(kinds) % 2]
            sums = self.table(rng, kind)
            num, den = (sum(x[i] for x in sums.values()) for i in (0, 1))
            threshold = (Fraction(num, den) if kind == "on the threshold" and den
                         else Fraction(rng.randint(0, 20), 20))
            if k not in chosen:
                continue
            with self.subTest(k, kind=kind, sense=sense):
                found = I.clause(sums, threshold, sense, "stream")
                wanted = json.loads(json.dumps(E.clause(sums, threshold, sense, "stream")))
                self.assertEqual(found, wanted)
                if kind == "on the threshold" and den:
                    self.assertEqual(found["verdict"], I.MET)
                bound = found.get("bound", {"affected": None})["affected"]
                seen |= {found["verdict"], sense, "words" if "words" in found else "no words",
                         "interval" if "interval" in found else "bound: none" if bound == 0
                         else "bound: all" if bound else "nothing"}
        self.assertEqual(seen, {I.MET, I.MISSED, I.NO_CASE, ">=", "<=", "words", "no words",
                                "interval", "bound: none", "bound: all", "nothing"})

    def test_an_interval_end_on_the_threshold(self) -> None:
        """The ends are compared as rationals: 1/3 is in the interval that ends there."""
        sums = {"stream 0": (1, 3, True), "stream 1": (3, 3, False)}
        for threshold, words in ((Fraction(1, 3), True), (Fraction(333333, 10 ** 6), False)):
            found = I.clause(sums, threshold, ">=", "stream")
            self.assertEqual((found["interval"][0], "words" in found), (0.333333, words))
            self.assertEqual(found, json.loads(json.dumps(E.clause(sums, threshold, ">=",
                                                                   "stream"))))

    def test_an_invalid_sense(self) -> None:
        for sense in (">", "", None):
            with self.assertRaises(I.Inconsistent) as e:
                I.clause({"stream 0": (1, 1, False)}, Fraction(1, 2), sense, "stream")
            self.assertEqual(e.exception.record, "sense")

    def test_the_items(self) -> None:
        rng = random.Random(1311)
        words = (I.MET, I.MET, I.MISSED, I.NO_CASE)
        seen = set()

        def both(verdicts: Dict[str, Dict[str, str]]) -> Json:
            found = I.items(verdicts)
            self.assertEqual(found, E.judge({which: {"gate": {
                name: {"verdict": v} for name, v in own.items()}}
                for which, own in verdicts.items()}))
            return found
        for _ in range(300):
            verdicts = {which: {name: rng.choice(words) for item, own in I.ITEMS.items()
                                if which in I.sets_of(item) for name in own} for which in "ABC"}
            seen |= {(frozenset(x["clauses"].values()), x["verdict"])
                     for x in both(verdicts).values()}
        self.assertEqual({s for s, v in seen if v == I.MET},
                         {frozenset({I.MET}), frozenset({I.MET, I.NO_CASE})})
        self.assertIn((frozenset({I.NO_CASE}), I.MISSED), seen)
        # no case on one set, and on all
        verdicts = {which: dict.fromkeys(own, I.NO_CASE if which == "A" else I.MET)
                    for which, own in SUMS.items()}
        self.assertEqual({x["verdict"] for x in both(verdicts).values()}, {I.MET})
        verdicts = {which: dict.fromkeys(own, I.NO_CASE) for which, own in SUMS.items()}
        self.assertEqual({x["verdict"] for x in both(verdicts).values()}, {I.MISSED})
        for wrong in ({}, {**verdicts, "B": {}},
                      {**verdicts, "C": dict.fromkeys(SUMS["C"], "Met")}):
            with self.assertRaises(I.Inconsistent) as e:
                I.items(wrong)
            self.assertEqual(e.exception.check, "the items")


class TestIndependence(unittest.TestCase):
    def test_the_module_imports_the_standard_library_only(self) -> None:
        source = pathlib.Path(I.__file__).read_text(encoding="utf-8")
        roots, called = set(), set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add(str(node.module).split(".")[0])
            elif isinstance(node, ast.Name):
                called.add(node.id)
        self.assertGreater(len(roots), 5)
        self.assertEqual(roots - set(sys.stdlib_module_names), set())
        self.assertEqual((roots | called) & {"importlib", "__import__", "exec", "eval"}, set())


if __name__ == "__main__":
    unittest.main()
