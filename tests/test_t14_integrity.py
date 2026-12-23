"""T14, corrections after the independent review: the verified path to gate G-H
(`tests.t14_integrity`; ADR T14, Amendment 6, defects D1 and D2).

The published files are read as they are committed: no stand-in and no skip. Every corruption is
made in memory on a copy, and every test says which check refuses it, on which record. Where nothing
else is said the bytes of the files are left out, so that it is the comparison of the records that
refuses.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import gc
import hashlib
import io
import json
import os
import pickle
import sys
import unittest
from collections import Counter
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Mapping, Sequence, Tuple
from unittest import mock

from tests import t13_data as D
from tests import t13_eval as E
from tests import t13_injections as J
from tests import t13_runs as T13
from tests import t14_data as X
from tests import t14_eval as T
from tests import t14_integrity as I
from tests import t14_runs as R

Json = Dict[str, Any]
H_PATCH_LIMIT = "patch limit"
GIVEN = {i: T.MET for i in T.GIVEN}
N = len(T.ARMS)
FULL = os.environ.get("MAAOS_T14_FULL") == "1"
WORKERS = 6
#: The review's exchanges: two rows of set B with one start, at 20 and at 500 episodes.
BLOCKS = ((201, 402), (352, 421))
A_FILE, B_FILE = R.RAW["a"], R.RAW["b"]
REPLY_FILE = f"{R.REPLIES}/final{R.REPLY}"


DOOR = R.opened_for


@functools.lru_cache(maxsize=1)
def opened() -> Tuple[R.Plan, FrozenSet[str], Json]:
    """What the door gives for the published files, once for the module."""
    return DOOR("replay", R.Place())


@functools.lru_cache(maxsize=1)
def stored() -> R.Stored:
    plan, sets, protocol = opened()
    return R.stored_for(R.Place(), "final", plan, sets, protocol["modules"])


def forget() -> None:
    """Empties every memo of the harnesses of T13 and T14 and of this module. The two modules that
    open the final sets end with it, whether their tests pass or not: what stays in a memo is given
    to a later module of the same process without asking the door (`tests.t14_data.check_open`).
    The memos that hold nothing of a closed set go too: to fill them again takes half a second.
    `tests.t14_data` and `tests.t14_integrity` have none of their own."""
    for module in (*map(vars, (D, E, J, T13, T, R)), globals()):
        for memo in module.values():
            if hasattr(memo, "cache_clear"):
                memo.cache_clear()
    R._REPLAYED.clear()


tearDownModule = forget


def asked(task: Tuple[Any, ...]) -> Any:
    """A question to `tests.t14_runs`, for a process of a pool too."""
    name, *given = task
    return getattr(R, name)(*given)


@dataclasses.dataclass(frozen=True)
class Changed(R.Place):
    """The published files with the text of some of them changed."""
    changes: Mapping[str, Callable[[str], str]] = dataclasses.field(default_factory=dict)

    def text(self, name: str) -> str:
        return self.changes.get(name, str)(super().text(name))


def changed(name: str, change: Callable[[Json], Any]) -> Changed:
    def act(text: str) -> str:
        data = json.loads(text)
        change(data)
        return json.dumps(data)
    return Changed(changes={name: act})


def exchange(runs: List[Any], a: int, b: int) -> None:
    """All arms of two rows."""
    i, j = a * N, b * N
    runs[i:i + N], runs[j:j + N] = runs[j:j + N], runs[i:i + N]


def rows_of(name: str) -> List[R.Row]:
    plan, _, protocol = opened()
    return [r for r in R.rows_of(plan, protocol["starts"]) if r.set == name]


def sample() -> I.Only:
    """Some evidence sets of A and of B, on which the order is asked again; all with
    `MAAOS_T14_FULL=1` (a minute of one process)."""
    if FULL:
        return None
    return {x for name, first, step in (("A", 3, 13), ("B", 0, 10))
            for x in sorted({(r.evidence, r.size) for r in rows_of(name)})[first::step]}


@functools.lru_cache(maxsize=1)
def facts_of_a() -> R.Judged:
    data = R.Place().read(A_FILE)
    return I.check_facts(rows_of("A"), opened()[2]["starts"]["A"], data["raw"],
                         data["evaluation"]["facts"])


@contextlib.contextmanager
def a_as_published() -> Iterator[None]:
    """A corruption of set B alone goes through `verified` without the records of set A, which are
    the published ones, compared again."""
    raw, facts, known = I.check_raw, I.check_facts, facts_of_a()

    def check_raw(rows: Any, *others: Any) -> None:
        if rows[0].set != "A":
            raw(rows, *others)

    def check_facts(rows: Any, *others: Any) -> R.Judged:
        return known if rows[0].set == "A" else facts(rows, *others)
    with mock.patch.multiple(I, check_raw=check_raw, check_facts=check_facts):
        yield


def lost_decisions(data: Json) -> None:
    assert len(data["evaluation"]["facts"]["decisions"]) == 1135
    data["evaluation"]["facts"]["decisions"] = []


def without_the_collector(cls: Any) -> None:
    """The copies of the published files hold many objects and no cycle: while a class reads them
    the collector finds nothing and takes a fifth of the time."""
    if gc.isenabled():
        gc.disable()
        cls.addClassCleanup(gc.enable)


class TestPublished(unittest.TestCase):
    """Closing-read questions 2 and 3, on the files as they are."""
    counts: Json
    files: Dict[str, Json]
    result: Json

    @classmethod
    def setUpClass(cls) -> None:
        without_the_collector(cls)
        answers = I.check_answers                     # all of them, and a sample of the order
        with mock.patch.object(R, "opened_for", side_effect=lambda *given: opened()
                               ) as door, mock.patch.object(
                I, "check_answers", side_effect=lambda *given: answers(*given[:-1])):
            checked = I.verified(R.Place(), WORKERS, only=sample())
            door.assert_called_once_with("replay", R.Place())
        with mock.patch.object(I, "verified", return_value=checked) as verified:
            cls.result = I.gate(R.Place(), GIVEN, WORKERS)
            verified.assert_called_once_with(R.Place(), WORKERS, True, None)
        cls.counts = checked.counts                            # and not the facts: they are large
        cls.files = {name: raw["live run"]["files"] for name, raw in checked.raw.items()}

    def test_the_bytes(self) -> None:
        self.assertEqual(sorted(I.PUBLISHED), ["development.json", A_FILE.replace(
            "wedge", "generated"), A_FILE, "protocol.json", "validation.json"])
        for name, sha256 in I.PUBLISHED.items():
            found = hashlib.sha256((R.ROOT / R.RESULTS / name).read_bytes()).hexdigest()
            self.assertEqual(found, sha256, name)

    def test_the_frozen_modules(self) -> None:
        modules = opened()[2]["modules"]
        self.assertEqual(len(modules), 25)
        for name, sha256 in modules.items():
            self.assertEqual(hashlib.sha256((R.ROOT / name).read_bytes()).hexdigest(), sha256, name)

    def test_the_replies(self) -> None:
        own = {name: hashlib.sha256((R.ROOT / R.RESULTS / name).read_bytes()).hexdigest()
               for name in R.names_of("final")}
        self.assertEqual(len(own), 4)
        for name in ("A", "B"):
            self.assertEqual(self.files[name], own)

    def test_what_was_compared(self) -> None:
        counts = self.counts
        self.assertEqual({k: v for k, v in counts.items() if not k.startswith("set")}, {
            "published files": 5, "frozen modules": 25, "files of the live run": 4,
            "requests of the live run": 1385, "runs of the live run": 4 * (625 + 427)})
        of = {name: tuple(counts[f"set {name}"][k] for k in ("rows", "runs", "decisions",
                                                            "requests")) for name in ("A", "B")}
        self.assertEqual(of, {"A": (625, 3125, 2401, 901), "B": (427, 2135, 1135, 484)})
        self.assertEqual(901 + 484, 1385)
        self.assertEqual([counts[f"set {name}"]["answers read again"] for name in ("A", "B")],
                         [3210, 2021])
        asked = {name: counts[f"set {name}"]["verdicts of the order asked again"]
                 for name in ("A", "B")}
        if FULL:
            self.assertEqual(asked, {"A": 4626, "B": 2227})
        self.assertGreater(min(asked.values()), 100)
        self.assertEqual(self.result["compared"], counts)

    def test_the_gate_is_missed(self) -> None:
        table = self.result["gate"]
        self.assertEqual(table["verdict"], T.MISSED)
        self.assertEqual({k: x["verdict"] for k, x in table["items"].items()}, {
            **GIVEN, "5": T.MET, "6": T.MET, "8": T.MISSED, "11": T.MISSED})
        ratios = {(item, name): (c["numerator"], c["denominator"], c["verdict"])
                  for item in ("5", "6", "11") for name, c in
                  table["items"][item]["clauses"].items()}
        self.assertEqual(ratios, {
            ("5", "A"): (791, 810, T.MET), ("5", "B"): (434, 459, T.MET),
            ("6", "A"): (262, 263, T.MET), ("6", "B"): (150, 152, T.MET),
            ("11", "A"): (24, 120, T.MISSED), ("11", "B"): (9, 150, T.MISSED)})
        paired = {name: (c["difference of counts"], c["runs"], c["p"])
                  for name, c in table["items"]["8"]["clauses"].items()}
        self.assertEqual(paired, {"A": (0, 400, 1.0), "B": (2, 252, 0.75)})
        self.assertEqual(table["incomplete mandatory runs"]["count"], 0)

    def test_the_command(self) -> None:
        """The table, or status 1 with the text of the check; the published bytes are not an
        option."""
        given = ["--workers", "3", "--given", *(f"{k}=met" for k in T.GIVEN)]
        with mock.patch.object(I, "gate", return_value=self.result) as gate, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(I.main(given), 0)
        self.assertEqual(json.loads(out.getvalue()), self.result)
        gate.assert_called_once_with(R.Place(), GIVEN, 3)
        for error in (I.Inconsistent("a check", "a file", "a record", 1, 2), ValueError("no")):
            with mock.patch.object(I, "gate", side_effect=error), \
                    contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(I.main(given), 1)
            self.assertEqual((out.getvalue(), err.getvalue()), ("", f"refused: {error}\n"))
        self.assertEqual(str(I.Inconsistent("a check", "a file", "a record", 1, 2)),
                         "a file: a check: a record: 1, not 2")
        again = pickle.loads(pickle.dumps(I.Inconsistent("a check", "a file", "a record", 1, 2)))
        self.assertEqual((again.check, again.file, again.record, again.found, again.wanted),
                         ("a check", "a file", "a record", 1, 2))
        for kind in (KeyError, StopIteration, ValueError):
            with self.assertRaises(I.Inconsistent):          # a block that does not read
                I._read("a file", "a record", mock.Mock(side_effect=kind))
        with contextlib.redirect_stderr(io.StringIO()):
            for wrong in ([], ["--given", "1=met"], [*given, "--no-bytes"], [*given, "--only", "x"],
                          ["--workers", "0", *given[2:]]):
                with self.assertRaises(SystemExit):
                    I.main(wrong)


class Corrupted(unittest.TestCase):
    """The parts of set B, and what a check says of a changed copy."""
    starts: List[Json]
    rows: List[R.Row]
    text: str

    @classmethod
    def setUpClass(cls) -> None:
        without_the_collector(cls)
        cls.starts = opened()[2]["starts"]["B"]
        cls.rows = rows_of("B")
        cls.text = R.Place().text(B_FILE)

    def refused(self, act: Callable[[], Any], check: str, record: str) -> I.Inconsistent:
        with self.assertRaises(I.Inconsistent) as e:
            act()
        self.assertEqual((e.exception.check, e.exception.file), (check, B_FILE), str(e.exception))
        self.assertRegex(e.exception.record, record)
        return e.exception

    def raw(self, change: Callable[[Json], Any], check: str, record: str) -> I.Inconsistent:
        data = json.loads(self.text)["raw"]
        change(data)
        return self.refused(lambda: I.check_raw(self.rows, self.starts, data, stored()), check,
                            record)

    def facts(self, change: Callable[[Json], Any], check: str, record: str) -> I.Inconsistent:
        data = json.loads(self.text)
        change(data["evaluation"]["facts"])
        return self.refused(lambda: I.check_facts(self.rows, self.starts, data["raw"],
                                                  data["evaluation"]["facts"]), check, record)


class TestRawBlock(Corrupted):
    """Defect D1; closing-read questions 1 and 6."""

    def test_the_reviews_exchange(self) -> None:
        def change(data: Json) -> None:
            for a, b in BLOCKS:
                self.assertEqual((self.rows[a].start, self.rows[a].size, self.rows[b].size),
                                 (self.rows[b].start, 20, 500))
                exchange(data["raw"]["runs"], a, b)
        plan, sets, protocol = opened()
        data = json.loads(self.text)
        change(data)
        with mock.patch.object(R, "judged_set") as judge, mock.patch.object(
                I, "check_answers") as answers, mock.patch.object(I, "check_order") as order:
            e = self.refused(lambda: I.judged_set(data["raw"], stored(), self.starts, plan, "B",
                                                  self.rows, sets, 1), "the order of the runs",
                             f"the row and the arm of run {201 * N}$")
            judge.assert_not_called()
            self.assertEqual((e.found, e.wanted), ((402, "S"), (201, "S")))
            raw = json.loads(self.text)["raw"]
            I.judged_set(raw, stored(), self.starts, plan, "B", self.rows, sets, 3)
            judge.assert_called_once_with(raw, plan, "B", self.rows, sets, 3)
            answers.assert_called_once_with(self.rows, raw, stored(), plan, sets, 3)
            order.assert_called_once_with(self.rows, raw, plan, sets, 3)
        with mock.patch.object(R, "opened_for", return_value=opened()), a_as_published():
            self.refused(lambda: I.verified(changed(B_FILE, change), published=False),
                         "the order of the runs", f"run {201 * N}$")

    def test_the_exchange_with_the_row_numbers_made_to_fit(self) -> None:
        """The rows differ in what H applied; L and LS asked the same on both."""
        for a, b in BLOCKS:
            def change(raw: Json) -> None:
                exchange(raw["runs"], a, b)
                for k in (*range(a * N, a * N + N), *range(b * N, b * N + N)):
                    raw["runs"][k][0] = k // N
            e = self.raw(change, "a run and its live run", "^patches of arm H on ")
            self.assertIn(str(self.rows[a].key), e.record)

    def test_the_sequence_of_the_runs(self) -> None:
        def arms(raw: Json) -> None:
            raw["runs"][6], raw["runs"][7] = raw["runs"][7], raw["runs"][6]
        for change, place, found, wanted in (
                (lambda raw: raw["runs"].pop(7), 7, (1, "H"), (1, "LS")),
                (lambda raw: raw["runs"].pop(), 2134, I.NOTHING, (426, "HT")),
                (lambda raw: raw["runs"].insert(7, raw["runs"][7]), 8, (1, "LS"), (1, "H")),
                (lambda raw: raw["runs"].append(raw["runs"][-1]), 2135, (426, "HT"), I.NOTHING),
                (arms, 6, (1, "LS"), (1, "L")),
                (lambda raw: raw["runs"].reverse(), 0, (426, "HT"), (0, "S"))):
            e = self.raw(change, "the order of the runs", f"run {place}$")
            self.assertEqual((e.found, e.wanted), (found, wanted))

    def test_two_arms_with_the_names_made_to_fit(self) -> None:
        """L and LS of a row on which only the pool or the preference tells them apart."""
        runs = R.read_raw(json.loads(self.text)["raw"])
        k = next(k for k in range(1, len(runs), N) if runs[k]["patches"] == runs[k + 1]["patches"]
                 and runs[k]["patches"] and len(runs[k]["rounds"]) == len(runs[k + 1]["rounds"]))

        def change(raw: Json) -> None:
            x, y = raw["runs"][k], raw["runs"][k + 1]
            raw["runs"][k:k + 2] = [[x[0], "L", *y[2:]], [x[0], "LS", *x[2:]]]
        self.raw(change, "preference", "what chose patch 0 of arm L ")

    def test_the_rows(self) -> None:
        def size(raw: Json) -> None:
            raw["rows"][201][3] = 500
        e = self.raw(size, "rows", "^row 201$")
        self.assertEqual((e.found[3], e.wanted[3]), (500, 20))
        self.raw(lambda raw: raw["rows"].pop(3), "rows", "^row 3$")
        self.raw(lambda raw: raw["rows"].append("nothing"), "rows", "^row 427$")

    def test_the_requests(self) -> None:
        def tokens(raw: Json) -> None:
            raw["requests"][4][R.REQUEST_COLUMNS.index("completion_tokens")] += 1

        def unused(raw: Json) -> None:
            """The one round that uses a request names another one of the same row's unit."""
            for r in raw["rounds"]:
                r["requests"] = [0 if q == 1 else q for q in r["requests"]]
        def of_another_row(raw: Json) -> None:
            self.assertNotEqual(raw["requests"][0][1], raw["requests"][-1][1])
            raw["rounds"][0]["requests"] = [len(raw["requests"]) - 1]
        for change, record in ((lambda raw: raw["requests"].pop(4), "^request 4$"),
                               (lambda raw: raw["requests"].pop(), "^request 483$"),
                               (lambda raw: raw["requests"].append(raw["requests"][4]),
                                "^request 484$"), (tokens, "^request 4$"),
                               (unused, "^the runs that use request "),
                               (of_another_row, "^the sample number of a request of arm ")):
            self.raw(change, "requests", record)

    def test_the_proposers(self) -> None:
        """Every step's proposers and the alternative it names are what the rounds give."""
        runs = R.read_raw(json.loads(self.text)["raw"])

        def step(arm: str, *who: str) -> Tuple[int, int]:
            return next((k, j) for k, run in enumerate(runs) if run["arm"] == arm
                        for j, s in enumerate(run["steps"]) if s["proposers"] == list(who))

        def put(at: Tuple[int, int], **values: Any) -> Callable[[Json], None]:
            def change(raw: Json) -> None:
                raw["runs"][at[0]][R.RUN_COLUMNS.index("steps")][at[1]].update(values)
            return change
        both, own = step("H", "statistical", "LLM"), step("H", "statistical")
        for change, record in (
                (put(step("S", "statistical"), proposers=["LLM"]),
                 r"^patch \d+ of arm S on \(.*\)$"),
                (put(step("L", "LLM"), proposers=["statistical"]),
                 r"^patch \d+ of arm L on \(.*\)$"),
                (put(both, proposers=["statistical"]), "names an alternative$"),
                (put(own, proposers=["statistical", "LLM"]), "names an alternative$"),
                (put(both, proposers=["statistical"], alternative=None), "that a round names$"),
                (put(own, proposers=["statistical", "LLM"], alternative=[1, 0]),
                 "that a round names$")):
            self.raw(change, "proposers", record)

        def not_accepted(raw: Json) -> None:
            for r in raw["rounds"]:
                for a in r["alternatives"]:
                    a[3] = False
        self.raw(not_accepted, "proposers", "^the order accepts alternative ")

        def other_document(raw: Json) -> None:
            for r in raw["rounds"]:
                if r["applied"] is not None:
                    next(a for a in r["alternatives"] if a[0] == r["applied"])[2] = 0
        self.raw(other_document, "proposers", "^the document of patch ")

        def unnamed(raw: Json) -> None:
            """The round and the step forget the alternative together."""
            run = raw["runs"][both[0]]
            s = run[R.RUN_COLUMNS.index("steps")][both[1]]
            number = s["alternative"][0]
            rounds = run[R.RUN_COLUMNS.index("rounds")]
            raw["rounds"].append({**raw["rounds"][rounds[number - 1]], "applied": None})
            rounds[number - 1] = len(raw["rounds"]) - 1
            s.update(proposers=["statistical"], alternative=None)
        self.raw(unnamed, "proposers", "that no alternative gives its document$")

    def test_a_run_with_itself(self) -> None:
        """What a run says twice, and what the runs of one row say of one lineage."""
        runs = R.read_raw(json.loads(self.text)["raw"])
        at = {c: k for k, c in enumerate(R.RUN_COLUMNS)}
        ls = next(k for k, run in enumerate(runs) if run["arm"] == "LS" and run["steps"])
        both = next(k for k, run in enumerate(runs) if run["arm"] == "H" and any(
            len(s["group"]) > 1 for s in run["steps"]))

        def run(k: int, column: str, value: Callable[[Any], Any]) -> Callable[[Json], None]:
            def change(raw: Json) -> None:
                raw["runs"][k][at[column]] = value(raw["runs"][k][at[column]])
            return change

        def rounds(field: str, value: Callable[[Any], Any]) -> Callable[[Json], None]:
            def change(raw: Json) -> None:
                for r in raw["rounds"]:
                    r[field] = value(r[field])
            return change

        def kinds(raw: Json) -> None:
            """The live run says it too, so the request of a round is one of the other kind."""
            columns = [R.REQUEST_COLUMNS.index(c) for c in ("kind", "request_sha256")]
            revised = {x[columns[1]]: k for k, x in enumerate(raw["requests"])
                       if x[columns[0]] == I.KINDS[1]}
            r = next(r for r in raw["rounds"] if len(r["requests"]) == 2)
            self.assertIn(r["requests"][1], revised.values())
            r["requests"].reverse()

        def split(raw: Json) -> None:
            """A round with its revise request, as two rounds."""
            k = next(k for k, x in enumerate(runs) if any(len(r["requests"]) == 2
                                                          for r in x["rounds"]))
            own = raw["runs"][k][at["rounds"]]
            i = next(i for i, x in enumerate(own) if len(raw["rounds"][x]["requests"]) == 2)
            r = raw["rounds"][own[i]]
            raw["rounds"] += [{**r, "requests": r["requests"][:1], "readings": r["readings"][:1],
                               "alternatives": [], "applied": None},
                              {**r, "requests": r["requests"][1:], "readings": r["readings"][1:]}]
            own[i:i + 1] = [len(raw["rounds"]) - 2, len(raw["rounds"]) - 1]

        def reading(raw: Json) -> None:
            """The reading of a round, given to the next one."""
            k = next(k for k, x in enumerate(runs) if len(x["rounds"]) > 1)
            own = raw["runs"][k][at["rounds"]]
            r, then = (raw["rounds"][x] for x in own[:2])
            raw["rounds"] += [{**r, "readings": r["readings"][:-1]},
                              {**then, "readings": [r["readings"][-1], *then["readings"]]}]
            own[:2] = [len(raw["rounds"]) - 2, len(raw["rounds"]) - 1]

        def pool(raw: Json) -> None:
            raw["runs"][ls][at["steps"]][0]["pool"] += 1

        def applied(raw: Json) -> None:
            s = next(s for s in raw["runs"][both][at["steps"]] if len(s["group"]) > 1)
            s["applied"] = 1
        for change, check, record in (
                (run(0, "end", lambda x: H_PATCH_LIMIT), "rounds", "^what a run without an LLM "),
                (run(0, "rounds", lambda x: [0]), "rounds", "^what a run without an LLM "),
                (run(ls, "steps", lambda x: x[1:]), "patches", "^the documents and the steps of "),
                (rounds("alternatives", lambda x: x[1:]), "rounds", "^the valid alternatives of "),
                (rounds("readings", lambda x: x[:-1]), "a run and its live run",
                 "^number of readings of arm L "),
                (rounds("patches before", lambda x: x + 13), "rounds", "^the patches before "),
                (kinds, "a run and its live run", "^requests of arm "),
                (split, "rounds", r"^the kinds of the requests of round \d of arm "),
                (reading, "rounds", r"^the readings of round 1 of arm "),
                (pool, "pool", "^the pool of patch 0 of arm LS "),
                (applied, "preference", "^the applied member of the tie group of patch "),
                (run(1, "said", lambda x: x + 1), "one lineage, one report", "^the report of "),
                (run(1, "flagged at the end", lambda x: not x), "one lineage, one report",
                 "^the tests of "),
                (run(ls, "end", lambda x: "x"), "a run and its live run", "^end of arm LS "),
                (run(ls, "incomplete", lambda x: "x"), "a run and its live run",
                 "^incomplete of arm LS ")):
            self.raw(change, check, record)

    def test_a_block_of_another_form(self) -> None:
        def columns(raw: Json) -> None:
            raw["run columns"][:2] = ["arm", "row"]
        self.raw(columns, "columns", "^run columns$")
        self.raw(lambda raw: raw["runs"][3].append(0), "columns", "^the values of run 3$")
        self.raw(lambda raw: raw["texts"].clear(), "form", "^the raw block$")

    def test_the_stored_replies(self) -> None:
        """A changed reply line changes the digest; with the digest made to fit, the request."""
        plan, sets, protocol = opened()

        def line(text: str) -> str:
            lines = text.split("\n")
            at = next(k for k, x in enumerate(lines) if x and json.loads(x)["set"] == "B")
            x = json.loads(lines[at])
            x["completion_tokens"] += 1
            lines[at] = json.dumps(x, sort_keys=True, separators=(",", ":"))
            return "\n".join(lines)
        other = R.stored_for(Changed(changes={REPLY_FILE: line}), "final", plan, sets,
                             protocol["modules"])
        self.assertNotEqual(other.sha256[REPLY_FILE], stored().sha256[REPLY_FILE])
        raw = json.loads(self.text)["raw"]
        e = self.refused(lambda: I.check_raw(self.rows, self.starts, raw, other),
                         "the live run of the raw block", "^live run$")
        self.assertEqual({k for k in e.found if e.found[k] != e.wanted[k]}, {"files"})
        raw["live run"]["files"] = dict(other.sha256)
        self.refused(lambda: I.check_raw(self.rows, self.starts, raw, other), "requests",
                     "^request 0$")

        def digest(raw: Json) -> None:
            raw["live run"]["files"][REPLY_FILE] = "0" * 64
        self.raw(digest, "the live run of the raw block", "^live run$")

    def test_the_lines_of_the_live_run(self) -> None:
        plan, _, protocol = opened()
        every = R.rows_of(plan, protocol["starts"])
        I.check_live(every, stored())
        lines = stored().runs
        other = {**lines[5], "answers": ["0" * 64]}
        for runs, finished, record in (
                (lines[1:], True, "^line 0$"), (lines[:-1], True, "^line 4207$"),
                ((*lines, lines[-1]), True, "^line 4208$"), (lines, False, "^finished$"),
                ((*lines[:5], other, *lines[6:]), True, "^the answers of LS on ")):
            with self.assertRaises(I.Inconsistent) as e:
                I.check_live(every, dataclasses.replace(stored(), runs=runs, finished=finished))
            self.assertEqual(e.exception.check, "the live run")
            self.assertRegex(e.exception.record, record)
        # and a set with a line too few, where the count of the raw block is made to fit
        short = dataclasses.replace(stored(), runs=lines[:-1])
        raw = json.loads(self.text)["raw"]
        raw["live run"]["runs made"] -= 1
        last = lines[-1]["set"]
        self.assertEqual(last, "A")
        rows = rows_of(last)
        raw_a = json.loads(R.Place().text(A_FILE))["raw"]
        raw_a["live run"]["runs made"] -= 1
        with self.assertRaises(I.Inconsistent) as e:
            I.check_raw(rows, protocol["starts"][last], raw_a, short)
        self.assertEqual(e.exception.record, "the number of lines of the set")


class TestFacts(Corrupted):
    """Defect D2; closing-read questions 1 and 6."""

    #: The places of the parts of a run and of the fields of its first part.
    AT: Dict[str, int] = {f.name: k for k, f in enumerate(dataclasses.fields(E.Facts))}

    def test_the_runs(self) -> None:
        def role(facts: Json) -> None:
            self.assertEqual(facts["runs"][5][1][1], E.NEW)
            facts["runs"][5][1][1] = E.NULL

        def proposer(facts: Json) -> None:
            run = next(r for r in facts["runs"] if r[2] and r[0][self.AT["arm"]] == "H")
            run[2][0][0] = ["LLM"] if run[2][0][0] == ["statistical"] else ["statistical"]
        for change, record in ((lambda facts: facts["runs"].reverse(), "^run 0$"),
                               (lambda facts: facts["runs"].pop(9), "^run 9$"),
                               (lambda facts: facts["runs"].insert(9, facts["runs"][9]),
                                "^run 10$"),
                               (lambda facts: exchange(facts["runs"], *BLOCKS[0]),
                                f"^run {201 * N}$"),
                               (role, "^run 5$"), (proposer, "^run ")):
            self.facts(change, "the facts of the runs", record)

    def results(self, a: int, b: int) -> Callable[[Json], None]:
        """The results of two rows exchanged in all arms, each under the other's labels."""
        labels = [self.AT[x] for x in ("start", "unit", "evidence", "size", "arm")]

        def change(facts: Json) -> None:
            runs = facts["runs"]
            before = [[list(r[0]), r[1]] for r in runs]
            exchange(runs, a, b)
            for k in (*range(a * N, a * N + N), *range(b * N, b * N + N)):
                runs[k][1] = before[k][1]
                for i in labels:
                    runs[k][0][i] = before[k][0][i]
        return change

    def test_the_results_of_two_rows(self) -> None:
        self.facts(self.results(*BLOCKS[0]), "the facts of the runs", f"^run {201 * N}")
        # two null rows on which nothing was applied: every field the raw block gives is the same
        runs = R.read_raw(json.loads(self.text)["raw"])
        quiet = [k for k, r in enumerate(self.rows) if r.start == "G400:true" and not any(
            x["patches"] for x in runs[k * N:k * N + N])]
        e = self.facts(self.results(*quiet[:2]), "one document, one fact", "^the measure of ")
        self.assertIn(self.rows[quiet[0]].evidence, e.record)

    def test_the_decisions(self) -> None:
        listed = json.loads(self.text)["evaluation"]["facts"]["decisions"]
        two = next(k for k in range(len(listed)) if listed[k][:7] != listed[k + 1][:7])
        first = next(k for k, d in enumerate(listed) if d[3] == 100)

        def swap(facts: Json) -> None:
            d = facts["decisions"]
            d[two], d[two + 1] = d[two + 1], d[two]

        def without_100(facts: Json) -> None:
            facts["decisions"] = [d for d in facts["decisions"] if d[3] != 100]

        def put(field: int, value: Callable[[Any], Any]) -> Callable[[Json], None]:
            def change(facts: Json) -> None:
                facts["decisions"][8][field] = value(facts["decisions"][8][field])
            return change
        for change, place in (
                (lambda facts: facts["decisions"].clear(), 0), (without_100, first),
                (lambda facts: facts["decisions"].pop(), 1134),
                (lambda facts: facts["decisions"].append(facts["decisions"][-1]), 1135),
                (swap, two), (put(6, lambda x: not x), 8), (put(5, lambda x: "0" * 64), 8),
                (put(4, lambda x: "0" * 64), 8), (put(0, lambda x: E.KNOWN), 8)):
            self.facts(change, "the facts of the decisions", f"^decision {place}$")

        def verdict(facts: Json) -> None:
            """One of two rows of a decision, on a document whose measure no run gives."""
            seen = [tuple(d[2:6]) for d in facts["decisions"]]
            k = next(k for k, x in enumerate(seen) if seen.index(x) < k)
            facts["decisions"][k][7] = not facts["decisions"][k][7]
        self.facts(verdict, "one document, one fact", "^the test verdict of ")

    def test_the_requests_the_first_patches_and_the_ties(self) -> None:
        def tokens(facts: Json) -> None:
            facts["requests"][3][-2] += 1

        def written(facts: Json) -> None:
            facts["first_patches"][0][6] = True

        def family(facts: Json) -> None:
            """The answer was "no repair": it has no document, so none of the true family."""
            for first in facts["first_patches"][:4]:
                first[5] = True

        def place(facts: Json) -> None:
            facts["ties"][2][7] += 1

        def oracle(facts: Json) -> None:
            facts["oracle"][0][2][1] += 1.0
        for change, check, record in (
                (lambda facts: facts["requests"].pop(3), "the facts of the requests",
                 "^request 3$"),
                (tokens, "the facts of the requests", "^request 3$"),
                (lambda facts: facts["first_patches"].pop(), "the facts of the first patches",
                 "^first patch 1707$"),
                (written, "one document, one fact", "^the first patch of "),
                (family, "one document, one fact", "^the family of the first patch of arm L "),
                (lambda facts: facts["ties"].pop(0), "the facts of the tie groups", "^tie group "),
                (place, "the facts of the tie groups", "^tie group 2$"),
                (lambda facts: facts["oracle"].pop(), "the facts of the true documents",
                 "^evidence set 139$"),
                (oracle, "one document, one fact", "^the measure of "),
                (lambda facts: facts.pop("ties"), "form", "^the parts of the facts$"),
                (lambda facts: facts["ties"][0].pop(), "form", "^the facts$")):
            self.facts(change, check, record)

    def test_one_document_one_fact(self) -> None:
        """What two records say of one document, evidence set and size."""
        data = json.loads(self.text)
        runs, decisions = R.read_raw(data["raw"]), data["evaluation"]["facts"]["decisions"]
        true = {s["sha256"] for s in self.starts if s["role"] == E.NULL}
        k = next(k for k, r in enumerate(runs) if r["arm"] == "H" and r["patches"]
                 and r["documents"][-1] not in true
                 and runs[k + 1]["documents"][-1:] == r["documents"][-1:])      # H and HT end alike
        sha256 = {s["id"]: s["sha256"] for s in self.starts}
        measured = {(row.evidence, row.size, x) for r in runs for row in [self.rows[r["row"]]]
                    for x in (sha256[row.start], *r["documents"][-1:])}
        known = next(tuple(d[2:6]) for d in decisions if all((d[2], d[3], x) in measured
                                                             for x in d[4:6]))

        def put(name: str, value: Callable[[Any], Any]) -> Callable[[Json], None]:
            def change(facts: Json) -> None:
                facts["runs"][k][0][self.AT[name]] = value(facts["runs"][k][0][self.AT[name]])
            return change

        def of_the_truth(facts: Json) -> None:
            for run, r in zip(runs, facts["runs"]):
                if r[0][self.AT["unit"]] == "G400" and (
                        run["documents"][-1:] or [sha256[r[1][0]]])[0] in true:
                    r[0][self.AT["family"]] = False

        def verdict(facts: Json) -> None:
            """Every row of a decision on two documents whose measures runs give."""
            for d in facts["decisions"]:
                if tuple(d[2:6]) == known:
                    d[7] = not d[7]

        def group(facts: Json) -> None:
            facts["runs"][5][1][4] = "G0"
        for change, record in (
                (put("held", lambda x: [x[0], x[1] + 1.0]), "^the measure of "),
                (put("start_held", lambda x: [x[0], x[1] + 1.0]), "^the measure of "),
                (put("added", lambda x: x + 1), "^the facts of "),
                (of_the_truth, r"^the family of \('G400', "), (group, "^the start of "),
                (verdict, "^the test verdict of .* by the measures$")):
            with self.subTest(record):
                self.facts(change, "one document, one fact", record)
        with mock.patch.object(R, "guaranteed", side_effect=R.Refused("by `guaranteed`")):
            with self.assertRaisesRegex(R.Refused, "by `guaranteed`"):
                I.check_facts(self.rows, self.starts, data["raw"], data["evaluation"]["facts"])

    def test_what_only_the_published_bytes_protect(self) -> None:
        """The family flag of a document, changed in every place that holds it."""
        runs = R.read_raw(json.loads(self.text)["raw"])
        true = {s["sha256"] for s in self.starts if s["role"] == E.NULL}
        k, final = next((k, run["documents"][-1]) for k, run in enumerate(runs) if run["documents"]
                        and run["documents"][-1] not in true)
        unit = self.rows[runs[k]["row"]].unit

        def change(data: Json) -> None:
            facts, hit = data["evaluation"]["facts"], 0
            for run, r in zip(runs, facts["runs"]):
                if run["documents"][-1:] == [final] and self.rows[run["row"]].unit == unit:
                    r[0][self.AT["family"]] = not r[0][self.AT["family"]]
                    hit += 1
            self.assertGreater(hit, 0)
        place = changed(B_FILE, change)
        data = place.read(B_FILE)
        I.check_facts(self.rows, self.starts, data["raw"], data["evaluation"]["facts"])
        for act in (I.check_published, I.verified):
            e = self.refused(functools.partial(act, place), "published bytes", "^sha256$")
            self.assertEqual(e.wanted, I.PUBLISHED[B_FILE])
        I.check_published(R.Place())

        def one(facts: Json) -> None:                 # in one place alone the records refuse it
            at = next(i for i in range(len(runs)) if runs[i]["documents"][-1:] == [final])
            facts["runs"][at][0][self.AT["family"]] ^= True
        self.assertGreater(sum(r["documents"][-1:] == [final] for r in runs), 1)
        self.facts(one, "one document, one fact", "^the family of ")


class TestTheWholePath(Corrupted):
    """Closing-read question 2: no verdict before every check, and "no case" only without one."""

    def setUp(self) -> None:
        patch = mock.patch.object(R, "opened_for", return_value=opened())
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_frozen_gate_accepts_lost_decisions(self) -> None:
        """Why this path exists: the frozen gate reads the lost decisions as "no case"."""
        place = changed(B_FILE, lost_decisions)
        item = R.gate(place, GIVEN)["items"]["6"]
        self.assertEqual((item["verdict"], item["clauses"]["B"]["verdict"]), (T.MET, T.NO_CASE))
        with mock.patch.object(T, "gate") as gate, a_as_published():
            self.refused(lambda: I.gate(place, GIVEN, published=False),
                         "the facts of the decisions", "^decision 0$")
            self.refused(lambda: I.gate(place, GIVEN), "published bytes", "^sha256$")
            gate.assert_not_called()

    def test_the_parts_of_a_file_and_the_live_run(self) -> None:
        def other_set(data: Json) -> None:
            data["set"] = "b"

        def more(data: Json) -> None:
            data["more"] = 0
        for change, record in ((other_set, "format and set"), (more, "the parts of the file")):
            with self.assertRaises(I.Inconsistent) as e:
                I.verified(changed(A_FILE, change), published=False)
            self.assertEqual((e.exception.check, e.exception.record), ("form", record))
        x = stored().requests[0]
        for live, check, record in (
                (dataclasses.replace(stored(), runs=stored().runs[1:]), "the live run", "line 0"),
                (dataclasses.replace(stored(), requests=(*stored().requests, {
                    **x, "sample": 9999, "set": "C"})), "requests",
                 "the requests of the two sets together")):
            with mock.patch.object(R, "stored_for", return_value=live), a_as_published():
                with self.assertRaises(I.Inconsistent) as e:
                    I.verified(R.Place(), published=False)
            self.assertEqual((e.exception.check, e.exception.record), (check, record))

    def test_a_number_of_the_report(self) -> None:
        """Refused after both sets are compared, and before the gate is judged."""
        def change(data: Json) -> None:
            data["evaluation"]["reported"]["usage"]["H"]["rounds"] += 1
        # `TestPublished` computes the two reports; here they are the published ones
        reports = {n: R.Place().read(f)["evaluation"]["reported"]
                   for n, f in (("A", A_FILE), ("B", B_FILE))}
        with a_as_published(), mock.patch.object(T, "gate") as gate, mock.patch.object(
                I, "check_answers", return_value=0) as answers, mock.patch.object(
                I, "check_order", return_value=0) as order, mock.patch.object(
                T, "report", side_effect=lambda found: reports[found.name]):
            e = self.refused(lambda: I.gate(changed(B_FILE, change), GIVEN, published=False),
                             "the report", "^reported > usage > H > rounds$")
            gate.assert_not_called()
            for check in (answers, order):                 # both sets, and no evidence set left out
                self.assertEqual([(x.args[0][0].set, x.args[-1]) for x in check.call_args_list],
                                 [("A", None), ("B", None)])
        self.assertEqual(e.found, e.wanted + 1)

    def test_no_case(self) -> None:
        plan, _, _ = opened()
        data = json.loads(self.text)
        raw, facts = data["raw"], data["evaluation"]["facts"]
        accepted = [r["alternatives"] for r in raw["rounds"]]
        x: R.Judged = R.decoded(R.Judged, facts)
        without = dataclasses.replace(x, decisions=tuple(
            dataclasses.replace(d, accepted=False) for d in x.decisions))
        found = R.found_of(without, plan, "B", self.starts, self.rows)
        clause = T.item_6(found)
        self.assertEqual(clause["verdict"], T.NO_CASE)
        # beside a raw block that has a case, through the check and through the gate
        self.refused(lambda: I.check_no_case(self.rows, raw, clause), "no case",
                     "^accepted alternatives of arm ")
        a = R.Place().read(A_FILE)
        rows_a = rows_of("A")
        given = I.Verified(
            {"A": R.found_of(facts_of_a(), plan, "A", opened()[2]["starts"]["A"], rows_a),
             "B": found},
            {"A": rows_a, "B": self.rows}, {"A": a["raw"], "B": raw}, {})
        with mock.patch.object(I, "verified", return_value=given):
            self.refused(lambda: I.gate(R.Place(), GIVEN), "no case", "^accepted alternatives of ")
            # beside one that has none the set is a "no case", and the other set decides
            for alternatives in accepted:
                for y in alternatives:
                    y[3] = False
            I.check_no_case(self.rows, raw, clause)
            item = I.gate(R.Place(), GIVEN)["gate"]["items"]["6"]
            self.assertEqual((item["verdict"], item["clauses"]["B"]["verdict"]),
                             (T.MET, T.NO_CASE))
        # an incomplete run at 100 episodes is a case; at 20 episodes it is none
        for size in (100, 20):
            k = next(k for k, r in enumerate(self.rows) if r.size == size) * N + 1
            raw["runs"][k][R.RUN_COLUMNS.index("incomplete")] = "x"
            if size == 100:
                self.refused(lambda: I.check_no_case(self.rows, raw, clause), "no case",
                             "^why arm L on .* is incomplete$")
                raw["runs"][k][R.RUN_COLUMNS.index("incomplete")] = None
        I.check_no_case(self.rows, raw, clause)
        # another verdict says nothing about "no case"
        I.check_no_case(self.rows, json.loads(self.text)["raw"], {"verdict": T.MET})


class TestAskedAgain(Corrupted):
    """The cases of the closing read: what a stored answer or the order contradicts when it is asked
    again, changed in the raw block and in the facts alike, so that no comparison of records sees
    it."""
    runs: List[Json]
    place: Dict[Tuple[int, int, int], int]
    asked: Dict[Tuple[int, int, int], int]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.runs = R.read_raw(json.loads(cls.text)["raw"])
        groups: Dict[Any, List[int]] = {}
        for k, row in enumerate(cls.rows):
            groups.setdefault((row.evidence, row.size), []).append(k)
        # the place of an alternative among the decisions, and of a request among the requests
        cls.place, cls.asked = {}, {}
        for x in (k * N + j for own in groups.values() for k in own for j in range(N)):
            for i, r in enumerate(cls.runs[x]["rounds"]):
                for a in range(len(r["alternatives"])):
                    cls.place[x, i, a] = len(cls.place)
                for a in range(len(r["requests"])):
                    cls.asked[x, i, a] = len(cls.asked)

    def of(self, arm: str, good: Callable[[int, int, Json], bool], size: int = 100
           ) -> Tuple[int, int]:
        """The first round of an arm at a size with a property: its run and its place."""
        return next((x, i) for x, run in enumerate(self.runs) if run["arm"] == arm
                    and self.rows[x // N].size == size and self.rows[x // N].role == E.NEW
                    for i, r in enumerate(run["rounds"]) if good(x, i, r))

    @staticmethod
    def round(data: Json, x: int, i: int) -> Json:
        """A round of a run, as a copy that no other run shares."""
        raw = data["raw"]
        own = raw["runs"][x][R.RUN_COLUMNS.index("rounds")]
        raw["rounds"].append(copy.deepcopy(raw["rounds"][own[i]]))
        own[i] = len(raw["rounds"]) - 1
        made: Json = raw["rounds"][-1]
        return made

    def both(self, x: int, change: Callable[[Json], Any], check: str, record: str) -> None:
        """Refused by the checks before an evaluation and by `verified` without the bytes, on the
        evidence set of the run concerned."""
        plan, sets, _ = opened()
        row = self.rows[x // N]
        only = {(row.evidence, row.size)}
        data = json.loads(self.text)
        change(data)
        raw, text = data["raw"], json.dumps(data)
        place = Changed(changes={B_FILE: lambda _: text})

        def again() -> None:                               # `verified` runs `check_raw` before it
            I.check_answers(self.rows, raw, stored(), plan, sets, 1, only)
            I.check_order(self.rows, raw, plan, sets, 1, only)
        with mock.patch.object(R, "opened_for", return_value=opened()), a_as_published():
            for act in (again, lambda: I.verified(place, published=False, only=only)):
                e = self.refused(act, check, record)
                self.assertIn(str(row.key), e.record)

    def test_the_verdict_of_the_order(self) -> None:
        """One refused alternative made an accepted one, in arm L alone and in the four arms."""
        x, i = self.of("L", lambda x, i, r: i == 0 and any(not a[3] for a in r["alternatives"]))
        a = next(k for k, y in enumerate(self.runs[x]["rounds"][0]["alternatives"]) if not y[3])

        def flip(arms: int) -> Callable[[Json], None]:
            def change(data: Json) -> None:
                for j in range(arms):
                    self.round(data, x + j, 0)["alternatives"][a][3] = True
                    decision = data["evaluation"]["facts"]["decisions"][self.place[x + j, 0, a]]
                    self.assertIs(decision[6], False)
                    decision[6] = True
            return change
        for arms in (1, 4):
            self.both(x, flip(arms), "order", "^whether the order accepts alternative . of round 1 "
                                              "of arm L ")

    def test_the_order_before_an_evaluation(self) -> None:
        """`judged_set` as it is called, on an alternative of the first evidence set."""
        x, i = self.of("H", lambda x, i, r: bool(r["alternatives"]) and r["applied"] is None)
        self.assertEqual(self.rows[x // N].evidence, "G400 seed 0")
        data = json.loads(self.text)
        self.round(data, x, i)["alternatives"][0][3] ^= True
        plan, sets, _ = opened()
        with mock.patch.object(R, "judged_set") as judge, mock.patch.object(I, "check_answers"):
            self.refused(lambda: I.judged_set(data["raw"], stored(), self.starts, plan, "B",
                                              self.rows, sets, WORKERS), "order", " of arm H on ")
            judge.assert_not_called()

    def test_the_model_a_round_was_asked_on(self) -> None:
        """`patches before` of a round, moved with the `before` of its decisions."""
        def movable(x: int, i: int, r: Json) -> bool:
            run = self.runs[x]
            after = [*(y["patches before"] for y in run["rounds"]), len(run["patches"])]
            return (r["applied"] is None and bool(r["alternatives"])
                    and after[i + 1] > r["patches before"])

        def move(x: int, i: int) -> Callable[[Json], None]:
            def change(data: Json) -> None:
                r = self.round(data, x, i)
                r["patches before"] += 1
                before = self.runs[x]["documents"][r["patches before"] - 1]
                for a in range(len(r["alternatives"])):
                    data["evaluation"]["facts"]["decisions"][self.place[x, i, a]][4] = before
            return change
        x, i = self.of("H", lambda x, i, r: i == 0 and movable(x, i, r))
        self.both(x, move(x, i), "answers", "^the patches before round 1 of arm H ")
        # a later round that another arm shares: one request, two models
        asked = Counter(q["request_sha256"] for run in self.runs for r in run["rounds"]
                        for q in r["requests"][:1])
        x, i = self.of("HT", lambda x, i, r: i > 0 and movable(x, i, r) and asked[
            r["requests"][0]["request_sha256"]] > 1)
        self.both(x, move(x, i), "answers", f"^the model of a request of round {i + 1} of arm HT ")

    def test_no_repair(self) -> None:
        """What every arm of a row was answered, said to be something else."""
        x, _ = self.of("L", lambda x, i, r: i == 0 and r["readings"][-1][1])

        def key(q: Json) -> Tuple[str, int]:
            return q["request_sha256"], q["sample"]
        asked = {key(q) for r in self.runs[x]["rounds"] for q in r["requests"]}

        def change(data: Json) -> None:
            for y, run in enumerate(self.runs):
                for i, r in enumerate(run["rounds"]):
                    for j, reading in enumerate(r["readings"]):
                        if reading[1] and key(r["requests"][j]) in asked:
                            self.round(data, y, i)["readings"][j][1] = False
                            request = data["evaluation"]["facts"]["requests"][self.asked[y, i, j]]
                            self.assertIs(request[12], True)
                            request[12] = False
        self.both(x, change, "answers", "^the readings of round 1 of arm L ")

    def test_the_alternatives(self) -> None:
        """One dropped, doubled, and two reordered, in one arm and in the four, with their decisions
        and the pools they count in."""
        x, _ = self.of("L", lambda x, i, r: i == 0 and len(r["alternatives"]) > 1 and all(
            run["rounds"][0]["applied"] not in (r["alternatives"][1][0], None if run["arm"] in (
                "L", "LS") else -1) and run["rounds"][0]["alternatives"][0][3]
            == run["rounds"][0]["alternatives"][1][3] for run in self.runs[x:x + 4]))

        def change(how: str, arms: Sequence[int]) -> Callable[[Json], None]:
            def act(data: Json) -> None:
                decisions = data["evaluation"]["facts"]["decisions"]
                for y in sorted((x + j for j in arms), reverse=True):
                    r, at = self.round(data, y, 0), self.place[y, 0, 0]
                    for own in (r["alternatives"], decisions):
                        k = 0 if own is r["alternatives"] else at
                        own[k:k + 2] = {"dropped": own[k:k + 1], "reordered": [own[k + 1], own[k]],
                                        "doubled": [own[k], own[k + 1], own[k + 1]]}[how]
                    r["readings"][-1][0] = len(r["alternatives"])
                    for s in data["raw"]["runs"][y][R.RUN_COLUMNS.index("steps")]:
                        if T.ARMS[y % N] in ("L", "LS") and s["alternative"][0] == 1:
                            s["pool"] = len({a[0] for a in r["alternatives"]})
            return act
        for how, what in (("dropped", "readings"), ("doubled", "readings"),
                          ("reordered", "alternatives")):
            for arms in ((3,), (0, 1, 2, 3)):
                arm = "HT" if len(arms) == 1 else "L"
                with self.subTest(how=how, arm=arm):
                    self.both(x, change(how, arms), "answers",
                              f"^the {what} of round 1 of arm {arm} ")

    def test_a_document_and_a_patch_of_arm_s(self) -> None:
        """No live run holds arm S; its patches give its documents, and the order accepts them."""
        plan, sets, _ = opened()
        columns = {c: k for k, c in enumerate(R.RUN_COLUMNS)}
        x = next(x for x, run in enumerate(self.runs)
                 if run["arm"] == "S" and len(run["patches"]) > 1)
        only = {(self.rows[x // N].evidence, self.rows[x // N].size)}
        raw = json.loads(self.text)["raw"]
        own = raw["runs"][x]
        own[columns["documents"]][0] = own[columns["documents"]][1]
        self.refused(lambda: I.check_answers(self.rows, raw, stored(), plan, sets, 1, only),
                     "documents", "^the documents that the patches of arm S on ")
        # a patch that the order refuses for the start model, as the last one
        raw = json.loads(self.text)["raw"]
        refused, _ = self.of("L", lambda x, i, r: i == 0 and any(not a[3] for a in
                                                                 r["alternatives"]))
        a = next(a for a in raw["rounds"][raw["runs"][refused][columns["rounds"]][0]][
            "alternatives"] if not a[3])
        own = raw["runs"][refused - 1]
        only = {(self.rows[refused // N].evidence, self.rows[refused // N].size)}
        own[columns["patches"]], own[columns["documents"]] = [a[1]], [a[2]]
        I.check_answers(self.rows, raw, stored(), plan, sets, 1, only)
        self.refused(lambda: I.check_order(self.rows, raw, plan, sets, 1, only), "order",
                     "^whether the order accepts patch 0 of arm S on ")


class TestTheProtocol(unittest.TestCase):
    """The frozen modules, through `tests.t14_runs.opened_for`, which stands before every check."""

    def refused(self, place: R.Place, name: str) -> None:
        with mock.patch.object(I, "check_raw") as raw, mock.patch.object(R, "stored_for") as read:
            with self.assertRaises(R.Refused) as e:
                I.verified(place, published=False)
            raw.assert_not_called()
            read.assert_not_called()
        self.assertEqual(str(e.exception), f"changed since the protocol: ['{name}']")

    def test_a_hash_of_the_protocol(self) -> None:
        def change(data: Json) -> None:
            data["modules"]["pomdp/hybrid.py"] = "0" * 64
        self.refused(changed(R.PROTOCOL_FILE, change), "pomdp/hybrid.py")

    def test_the_bytes_of_a_frozen_module(self) -> None:
        here = R._here

        def read(path: Any) -> bytes:
            return here(path) + (b"\n" if path.as_posix() == "tests/t14_eval.py" else b"")
        with mock.patch.object(R, "_here", side_effect=read):
            self.refused(R.Place(), "tests/t14_eval.py")


class TestWhatStays(unittest.TestCase):
    """The last class of the module, for `forget` empties what the others share."""

    @staticmethod
    def filled() -> Dict[str, List[str]]:
        """The filled memos of every module that this one shares with a later one."""
        return {name: [k for k, x in vars(module).items()
                       if hasattr(x, "cache_info") and x.cache_info().currsize]
                for name, module in sorted(sys.modules.items())
                if name.startswith(("tests.t13_", "tests.t14_")) or name == __name__}

    def test_the_door_is_asked_again(self) -> None:
        """The start documents and the training episodes of each final set; and the truth and the
        test records behind the same door, filled here with those of a development model."""
        opened(), stored(), E._resamples(2), T._resamples(2)
        R._REPLAYED["of this test"] = stored()
        questions: List[Tuple[Any, ...]] = []
        for name, source in R.FINAL.sources:
            unit = R.FINAL.units(name)[0]
            questions += [("starts_of", source, unit, source.data),
                          ("episodes_of", source, unit, 0, 1, source.data)]
        self.assertEqual([q[1].data for q in questions[::2]], [X.FINAL_A, X.FINAL_B])
        behind = [(what, *questions[-1][1:3], X.FINAL_B) for what in ("_truth", "_model_test")]
        for q in questions:
            self.assertTrue(asked(q))
        with mock.patch.multiple(X, generated_model=lambda *given: D.generated_model(8),
                                 generated_test=lambda *given: D.generated_test(8, 1)):
            for q in behind:
                self.assertTrue(asked(q))
        with_memos = {name for name, module in sys.modules.items() if name in self.filled()
                      and any(hasattr(x, "cache_info") for x in vars(module).values())}
        self.assertEqual({name for name, memos in self.filled().items() if memos}, with_memos)

        forget()
        self.assertEqual({k: v for k, v in self.filled().items() if v}, {})
        self.assertEqual(len(R._REPLAYED), 0)
        with mock.patch.object(X, "check_open", side_effect=AssertionError("opened")):
            for q in (*questions, *behind):
                for workers in (1, 2):
                    with self.subTest(q[0], set=q[1].data, workers=workers), \
                            self.assertRaisesRegex(AssertionError, "^opened$"):
                        list(R.in_order(asked, [q], workers))


if __name__ == "__main__":
    unittest.main()
