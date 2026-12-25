"""T15: the screen, the input of the study and the manifest after them (ADR T15, 15.3, 13.7 and
A.10, rows 4 to 8), against both readers.

Every episode here is made up: the attempts are written by hand and the policies are digests of
nothing. No seed of a set is drawn, no environment is built and nothing is solved. A case changes one
thing in the files of a screen and writes the digests again after it, so that the files agree with
each other, and asks the runner's reader (`tests.t15_data`) and the verifier (`tests.t15_integrity`)
apart.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import gzip
import hashlib
import io
import itertools
import json
import os
import tempfile
import unittest
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from unittest import mock

from pomdp import deployment as DP
from pomdp import patch as P
from pomdp.compile import observation_text
from pomdp.fit import Episode, Transition
from pomdp.generation import accept
from pomdp.ground import Grounding
from pomdp.reference import ReferenceModel
from tests import t15_data as D
from tests import t15_eval as V
from tests import t15_integrity as I
from tests import t15_loop as L
from tests import t15_runs as R
from tests import t15_stats as T
from tests.test_t15_stats import evidence_with, validation

Json = Dict[str, Any]
#: The attempts of an episode of the first model and of the second on one seed, and how often.
Pairs = Sequence[Tuple[Tuple[str, str], int]]
COMMIT = "a" * 40
#: Two pairs whose returns differ by 149/2500 and by 3/20.
LATE, DEAR = ("c*", "Ac*"), ("Ac*", "ac*")
#: A stream with a gap of exactly 1/20, and the nearest below and above that these pairs give.
EXACT: Pairs = ((LATE, 125), (DEAR, 117))
BELOW: Pairs = ((LATE, 276), (DEAR, 57))
ABOVE: Pairs = ((LATE, 349), (DEAR, 28))


# ── a made-up screen ────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def true_model() -> ReferenceModel:
    return ReferenceModel(Grounding(*accept(D.true_start().document, D.LOAD_STAMP)))


@lru_cache(maxsize=None)
def initial_states() -> Tuple[Any, ...]:
    return tuple(sorted((s for s, _ in true_model().g.initial_support()), key=sorted))


#: How an accepted call leaves an initial state as it was, by the true model.
@lru_cache(maxsize=None)
def idle() -> Any:
    m = true_model()
    pre = initial_states()[0]
    for action in m.g.actions:
        for label, p in m.outcomes(pre, action) if m.applicable(pre, action) else ():
            if p and m.apply(pre, action, label) == pre:
                return ("step", pre, action.name, pre, tuple(next(
                    s for s, q in given if q) for given in m.symbols(action, pre)))
    raise AssertionError("every call moves something")


#: A step after which three things are other than any model says: no two repairs explain it.
def beyond() -> Any:
    return ("step", initial_states()[0], "Goto(A,handle_left)", frozenset({
        ("open", ("door",)), ("wedged", ("door",)), ("at", ("B", "handle_right"))}),
        ("none", "none"))


@lru_cache(maxsize=None)
def refuting(name: str) -> Tuple[Any, ...]:
    """The steps of an episode of the true model, of which the last contradicts the start and none
    before it does, and that one repair or two explain."""
    m, start = true_model(), next(s for s in D.starts() if s.id == name)
    prediction, waiting = V.Prediction(start.document, {}), list(initial_states())
    before: Dict[Any, Tuple[Any, ...]] = {s: () for s in waiting}
    for pre in waiting:
        for action in m.g.actions:
            if not m.applicable(pre, action) or m.g.is_goal(pre):
                continue
            for label, _ in m.outcomes(pre, action):
                post = m.apply(pre, action, label)
                symbols = tuple(next(s for s, p in given if p) for given in m.symbols(action, post))
                record = ("step", pre, action.name, post, symbols)
                if prediction.impossible(record):
                    if D.screen_repairs(start.document, D.rebuilt(D.true_start().document, {
                            ("initial", initial_states()[0]): 1, record: 1})):
                        return (*before[pre], record)
                elif post not in before:
                    before[post] = (*before[pre], record)
                    waiting.append(post)
    raise AssertionError(f"no step contradicts {name}")


@lru_cache(maxsize=None)
def deployed(document: bytes, extra: Tuple[Any, ...]) -> Json:
    """What the runner deploys on 500 episodes with these steps, by the functions of the runner."""
    m, a, b = true_model(), *initial_states()
    steps = tuple(Transition(pre, call, post, observation_text(m.visible(post), symbols, [
        c.name for c in m.channels])) for _, pre, call, post, symbols in extra)
    begun = [a] * 250 + [b] * 250
    first = begun.index(extra[0][1]) if extra and extra[0][1] in begun else 0
    values = DP.fitted_values(json.loads(document), [
        Episode(s, steps if i == first else ()) for i, s in enumerate(begun)])
    tables = DP.sha256(DP.solver_input(DP.deployment_tables(json.loads(document), values)))
    return {"values": [[v.name, str(v.value)] for v in values.parameters], "tables": tables,
            "policy": DP.sha256(b"a policy of " + tables.encode())}


def deployed_on(document: Json, begun: Dict[Any, int]) -> Json:
    """What the runner deploys on so many episodes from every initial state, with no step."""
    values = DP.fitted_values(document, [Episode(frozenset(s), ()) for s, n in begun.items()
                                         for _ in range(n)])
    tables = DP.sha256(DP.solver_input(DP.deployment_tables(document, values)))
    return {"values": [[v.name, str(v.value)] for v in values.parameters], "tables": tables,
            "policy": DP.sha256(b"a policy of " + tables.encode())}


@lru_cache(maxsize=None)
def line(text: str) -> str:
    """The line of an episode with these attempts that no fault ended, with a primitive step for
    every accepted one."""
    made = text.rstrip("*")
    end = "g" if text.endswith("*") else "b" if len(made) == D.BUDGET else "n"
    return f"{end}{len(made)}.{len(made)}.{max(sum(c.islower() for c in made), int(end == 'g'))}"


def lined(lines: Sequence[str], *stops: Json, **fields: Any) -> Json:
    """The tally of episodes with these lines."""
    return {"episodes": len(lines), "most": max((int(x.split(".")[2]) for x in lines), default=0),
            "stops": list(stops), "lines": " ".join(lines), **fields}


def line_of_stop(stop: Json) -> str:
    """A line that an episode with this stop can have."""
    if not stop["began"]:
        return f"f0.0.{stop['primitive']}"
    letter = L.LETTERS.get(stop["end"], "f")
    return f"{letter}12.{12 - (stop['class'] == L.CLASS_B)}.{stop['primitive']}"


def with_stops(said: Json, *stops: Json, first: int = 0, **fields: Any) -> Json:
    """The same episodes but for these, which ended so."""
    words = said["lines"].split(" ")
    for s in stops:
        if type(s["episode"]) is int and 0 <= s["episode"] - first < len(words):
            words[s["episode"] - first] = line_of_stop(s)
    return {**lined(words, *stops), **fields}


def tally(count: int, *stops: Json, **fields: Any) -> Json:
    """Episodes of three steps each, but for these stops."""
    return with_stops(lined(["n3.3.3"] * count), *stops, **fields)


def total(records: Any) -> str:
    """The sum of the digests of stored records, by the verifier's text of a record."""
    return f"{sum(int(I.sha(I.canonical(r)), 16) * n for r, n in records) % 2 ** 256:064x}"


def stopped(episode: int, **fields: Any) -> Json:
    return {"episode": episode, "end": L.FAULTED, "reason": "x", "primitive": 3, "limit": False,
            "hidden": False, "began": True, "class": L.CLASS_A, **fields}


def stream(start: D.Start, pairs: Pairs, extra: Tuple[Any, ...]) -> Json:
    """The evidence of one stream: 500 initial states, these steps, and 500 evaluation episodes of
    each model with these attempts, the rest of them alike."""
    records = V.ordered(collections.Counter({("initial", s): 250 for s in initial_states()})
                        + collections.Counter(extra))
    traces = [pair for pair, n in pairs for _ in range(n)]
    traces += [("c*", "c*")] * (500 - len(traces))
    return {"records": records, "sum": total(records), **{side: {
        **deployed(DP.canonical(document), extra), "traces": [t[i] for t in traces]}
        for i, (side, document) in enumerate((("true", D.true_start().document),
                                              ("start", start.document)))}}


def gap_of(streamed: Json) -> F:
    rules = V.Rules.of(D.true_start().document, D.BUDGET)
    means = [sum((V.episode_return(rules, V.decode(rules, t)) for t in streamed[side]["traces"]),
                 F(0)) / 500 for side in D.SIDES]
    return means[0] - means[1]


@lru_cache(maxsize=None)
def code() -> Json:
    return D.screen_code()


def made_row(manifest: bytes, place: int, start: D.Start, pairs: Sequence[Pairs] = ((),) * 5,
             kind: Optional[str] = None, extra: Tuple[Any, ...] = ()) -> Json:
    """A stored row of a start: `kind` B or O puts one with an R2 component there by the steps of
    one episode. `extra`: other steps, which are an episode too."""
    extra = extra if kind is None else (refuting(start.id) if kind == D.B else (beyond(),))
    streams = [stream(start, p, extra) for p in pairs]
    repairs = D.screen_repairs(start.document, D.rebuilt(D.true_start().document, {
        ("initial", s): 1 for s in initial_states()} | {r: 1 for r in extra}))
    n = len(extra)
    collected = lined([f"n{n}.{n}.{n}"] + ["n0.0.0"] * 499)
    made = D.Screened(
        start.id, start.stratum if start.stratum != D.WITH_R2 else D.O if repairs is None else D.B,
        tuple(map(gap_of, streams)),
        {"collection": [collected] * 5, "evaluation": [
            lined(list(map(line, x[side]["traces"]))) for x in streams for side in D.SIDES]}, streams,
        D.repairs_json(repairs) if start.stratum == D.WITH_R2 else None)
    of = D.screen_identity(DP.sha256(manifest), place, start, (
        DP.JULIA_BOUND, D.settings().digest()), code=code())
    return dict(json.loads(DP.canonical({"of": of, **made.to_json()})))


@lru_cache(maxsize=None)
def whole(relevant: int) -> Tuple[bytes, ...]:
    """The rows of a screen of every start: the first starts of E are planning-relevant and one
    regression start too; every start with an R2 component is in B but the first, which is in O."""
    manifest, starts = D.MANIFEST.read_bytes(), D.starts()
    chosen = {*[s.id for s in starts if s.stratum == D.E][:relevant], D.regression()[0].id}
    first = next(s.id for s in starts if s.stratum == D.WITH_R2)
    return tuple(DP.canonical(made_row(
        manifest, place, s, ((EXACT if s.id in chosen else ()),) * 5,
        D.O if s.id == first else None)) for place, s in enumerate(starts))


def whole_rows(relevant: int) -> List[Json]:
    return [json.loads(r) for r in whole(relevant)]


def documents() -> Dict[str, Json]:
    return {s.sha256: s.document for s in (D.true_start(), *D.starts())}


def files_of(patterns: Sequence[str]) -> Dict[str, str]:
    return {p.relative_to(D.ROOT).as_posix(): p.read_bytes().decode()
            for files in patterns for p in D.ROOT.glob(files)}


def git_object(kind: str, data: bytes) -> str:
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def snapshot(files: Dict[str, str], commit: Optional[str] = COMMIT, more: Sequence[str] = (),
             patterns: Sequence[str] = D.RUN_CODE) -> Json:
    """The source of a made-up commit: these files, and beside them the paths of `more`, which are in
    its trees and not in the snapshot."""
    trees: Dict[str, Dict[str, List[str]]] = {"": {}}
    for path, data in (*files.items(), *((path, "another file") for path in more)):
        folder, _, name = path.rpartition("/")
        trees.setdefault(folder, {})[name] = ["100644", name, git_object("blob", data.encode())]
        while folder:
            above, _, name = folder.rpartition("/")
            trees.setdefault(above, {})[name] = ["40000", name, ""]
            folder = above
    rows: Dict[str, List[List[str]]] = {}
    for folder in sorted(trees, key=lambda f: -len(f)):
        rows[folder] = sorted(trees[folder].values(), key=lambda r: r[1] + "/" * (r[0] == "40000"))
        name = git_object("tree", b"".join(f"{mode} {entry}\0".encode() + bytes.fromhex(x)
                                           for mode, entry, x in rows[folder]))
        if folder:
            above, _, entry = folder.rpartition("/")
            trees[above][entry][2] = name
    return {"format": D.SOURCE_FORMAT, "commit": commit, "tree": None if commit is None else name,
            "trees": {} if commit is None else {
                f: x for f, x in rows.items() if any(D.could_hold(f, p) for p in patterns)},
            "files": files}


@lru_cache(maxsize=None)
def source_now(patterns: Tuple[str, ...] = D.SCREEN_CODE) -> Json:
    """The files as they are now, in a commit that no repository has. It is not changed."""
    return snapshot(files_of(patterns), patterns=patterns)


@lru_cache(maxsize=None)
def implementation_now() -> Tuple[bytes, bytes]:
    return implementation(source_now(D.RUN_CODE))


def implementation(source: Json) -> Tuple[bytes, bytes]:
    """The two files as `Run.begin` writes them, from a source."""
    data = DP.canonical(source) + b"\n"
    return gzip.compress(data, mtime=0), DP.canonical({
        "format": I.IMPLEMENTATION_FORMAT, "commit": source["commit"], "tree": source["tree"],
        "source": DP.sha256(data), **R.LOADED,
        "code": D.code_of_source(source, D.RUN_CODE)}) + b"\n"


def coded(folder: Path, source: Optional[Json] = None) -> Path:
    """Give a made-up run the implementation of now, or this one, with its source."""
    packed, stated = implementation_now() if source is None else implementation(source)
    (folder / f"{I.SOURCE}.gz").write_bytes(packed)
    (folder / I.IMPLEMENTATION).write_bytes(stated)
    return folder


def put(folder: Path, rows: Sequence[Json], source: Optional[Json] = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in D.screen_files(rows, source or source_now()).items():
        (folder / name).write_bytes(data)
    return folder


# ── one start of each kind ──────────────────────────────────────────────────────────────────
class TestEvidence(unittest.TestCase):
    """Five starts: the true model, one of E, two with an R2 component, one of them in B with a
    repair and one in O, and another of E."""

    @classmethod
    def setUpClass(cls) -> None:
        starts = D.starts()
        e, two = ([s for s in starts if s.stratum == x] for x in (D.E, D.WITH_R2))
        cls.starts = (next(s for s in starts if s.sha256 == D.true_start().sha256), e[0],
                      next(s for s in two if s.id.startswith("R1")), two[0], e[1])
        cut = json.loads(D.MANIFEST.read_bytes())
        names = [s.id for s in cls.starts]
        cut["populations"]["starts"] = [r for name in names for r in cut["populations"]["starts"]
                                        if r["id"] == name]
        cut["strata before the screen"] = {name: cut["strata before the screen"][name]
                                           for name in names}
        cls.benchmark = cut
        cls.manifest = DP.canonical(cut) + b"\n"
        cls.rows: List[Json] = [made_row(cls.manifest, place, s, (EXACT, EXACT, BELOW, ABOVE, EXACT) if place in (
            1, 4) else ((),) * 5, {2: D.B, 3: D.O}.get(place)) for place, s in enumerate(cls.starts)]

    def setUp(self) -> None:
        there = mock.patch.object(D, "starts", lambda: self.starts)
        there.start()
        self.addCleanup(there.stop)
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)

    def read(self, folder: Path) -> List[D.Screened]:
        return D.read_screen(folder, self.manifest)[1]

    def checked(self, folder: Path) -> List[Json]:
        with I.well_formed():
            return I.check_screen(self.benchmark, DP.sha256(self.manifest), folder, documents())

    def refused(self, folder: Path, mine: str, theirs: str) -> None:
        with self.assertRaisesRegex((ValueError, OSError, KeyError), mine):
            self.read(folder)
        with self.assertRaisesRegex((I.IntegrityError, OSError), theirs):
            self.checked(folder)

    def test_a_whole_screen(self) -> None:
        folder = put(self.root, self.rows)
        found = self.read(folder)
        self.assertEqual([r.start for r in found], [s.id for s in self.starts])
        self.assertEqual([r.stratum for r in found], [self.starts[0].stratum, "E", "B", "O", "E"])
        self.assertEqual([None if r.repairs is None else len(r.repairs) for r in found],
                         [None, None, 1, None, None])
        self.assertEqual(found[0].gaps, (0,) * 5)
        self.assertEqual(found[1].gaps, (F(1, 20), F(1, 20), F(1, 20) - F(1, 1_250_000), F(1, 20)
                                         + F(1, 1_250_000), F(1, 20)))
        self.assertEqual(self.checked(folder), [r.to_json() | {"of": x["of"]} for r, x in zip(
            found, self.rows)])
        header = json.loads((folder / D.SCREEN_HEADER).read_bytes())
        self.assertEqual(header["planning-relevant"], [self.starts[1].id, self.starts[4].id])

    def test_the_threshold_on_the_evidence(self) -> None:
        """The mean of the five gaps just below 1/20, equal to it and just above it."""
        for pairs, mean, relevant in (
                ((EXACT,) * 4 + (BELOW,), F(1, 20) - F(1, 6_250_000), False),
                ((EXACT,) * 5, F(1, 20), True),
                ((EXACT,) * 4 + (ABOVE,), F(1, 20) + F(1, 6_250_000), True)):
            rows = [*self.rows[:1], made_row(self.manifest, 1, self.starts[1], pairs),
                    *self.rows[2:]]
            self.assertEqual((rows[1]["mean"], rows[1]["relevant"]), (str(mean), relevant))
            folder = put(self.root, rows)
            self.assertEqual(D.planning_relevant(self.read(folder)[1].gaps), relevant)
            self.checked(folder)
            rows[1]["relevant"] = not relevant
            self.refused(put(self.root, rows), "a mean or a relevance", "a mean or a relevance")

    def test_one_thing_changed(self) -> None:
        """Every invariant of a row alone: `change` works on the rows, whose digests are written
        again after it."""
        e, stored = 1, DP.canonical(self.rows)                  # the place of the start of E

        def at(place: int, *path: Any) -> Callable[[List[Json]], Tuple[Any, Any]]:
            def find(rows: List[Json]) -> Tuple[Any, Any]:
                here: Any = rows[place]
                for key in path[:-1]:
                    here = here[key]
                return here, path[-1]
            return find

        def to(value: Any, place: int, *path: Any) -> Callable[[List[Json]], None]:
            def change(rows: List[Json]) -> None:
                here, key = at(place, *path)(rows)
                here[key] = value(here[key]) if callable(value) else value
            return change

        def gaps(*found: str) -> Callable[[List[Json]], None]:
            mean = sum(map(F, found), F(0)) / 5
            return lambda rows: rows[e].update(gaps=list(found), mean=str(mean),
                                               relevant=mean >= F(1, 20))

        def both(*changes: Callable[[List[Json]], None]) -> Callable[[List[Json]], None]:
            def change(rows: List[Json]) -> None:
                for one in changes:
                    one(rows)
            return change

        def swapped(rows: List[Json]) -> None:
            r = rows[e]
            r["gaps"][2:4] = r["gaps"][3:1:-1]
        first = (e, "streams", 0)
        zero = "0" * 64
        goal = stopped(3, end="goal_reached", limit=True, primitive=200, **{"class": None})

        def lines(phase: str, at: int, *words: str, k: int = 0, place: int = e
                  ) -> Callable[[List[Json]], None]:
            """Other lines for the episodes from `at` on."""
            def change(rows: List[Json]) -> None:
                said = rows[place]["tally"][phase]
                every = said[k]["lines"].split(" ")
                every[at:at + len(words)] = words
                said[k] = lined(every, *said[k]["stops"])
            return change

        def stops(phase: str, *those: Json) -> Callable[[List[Json]], None]:
            def change(rows: List[Json]) -> None:
                rows[e]["tally"][phase][0] = with_stops(rows[e]["tally"][phase][0], *those)
            return change

        def summed(rows: List[Json]) -> None:
            """The sum of the first stream again, from the records as they are stored now."""
            here = rows[e]["streams"][0]
            here["sum"] = total(here["records"])
        unread = stopped(3, began=False, primitive=0, hidden=True, **{"class": "B"})
        repair = self.rows[2]["repairs"][0]
        split = {"operations": [{"op": "split_case"}]}
        for name, change, mine, theirs in (
            # the gaps
            ("a gap of 999", gaps(*["999"] * 5), "beyond the range", "beyond the range"),
            ("a gap of -999", gaps("-999", *["1/20"] * 4), "beyond the range", "beyond the range"),
            ("a gap just beyond", gaps(str(self.width() + F(1, 10 ** 30)), *["0"] * 4),
             "beyond the range", "beyond the range"),
            ("the greatest gap", gaps(str(self.width()), *["0"] * 4), "does not give",
             "does not give"),
            ("another gap", gaps("1/19", *["1/20"] * 4), "does not give", "does not give"),
            ("two gaps change places", swapped, "does not give", "does not give"),
            ("another mean", to("1/19", e, "mean"), "a mean or a rel", "a mean or a rel"),
            ("relevant as a number", to(1, e, "relevant"), "a mean or a rel", "a mean or a rel"),
            # the attempts of the evaluation
            ("one episode", both(to("Ac*", *first, "true", "traces", 499), lines(
                "evaluation", 499, "g2.2.1")), "does not give", "does not give"),
            ("a trace after the goal", to("c*c", *first, "true", "traces", 0), "'c\\*c'",
             "not a trace"),
            ("two arrivals", to("c*c*", *first, "true", "traces", 0), "c\\*c\\*", "not a trace"),
            ("a refused arrival", to("C*", *first, "true", "traces", 0), "'C\\*'", "not a trace"),
            ("51 attempts", to("b" * 51, *first, "true", "traces", 0), "bbb", "not a trace"),
            ("no such skill", to("f", *first, "true", "traces", 0), "form|'f'", "not a trace"),
            ("an episode less", to(lambda x: x[1:], *first, "true", "traces"), "other episodes",
             "other episodes"),
            ("the true start against itself", both(
                to("Ac*", 0, "streams", 0, "true", "traces", 0),
                lines("evaluation", 0, "g2.2.1", place=0),
                lambda rows: rows[0].update(gaps=[str(-F(149, 1_250_000)), *["0"] * 4],
                                            mean=str(-F(149, 6_250_000)))),
             "two outcomes", "two outcomes"),
            # the deployments
            ("another value", to("1/3", *first, "start", "values", 0, 1), "other values",
             "other values"),
            ("a value less", to(lambda x: x[1:], *first, "start", "values"), "other values",
             "other values"),
            ("other tables", to(zero, *first, "start", "tables"), "tables of other",
             "tables of other"),
            ("no digest of a policy", to("x", *first, "start", "policy"), "policies",
             "no digest of a policy"),
            ("no digest of a policy in any stream", lambda rows: [s["start"].update(
                policy="x") for s in rows[e]["streams"]], "policies", "no digest of a policy"),
            ("the attempts as one text", to("c" * 500, *first, "start", "traces"),
             "other episodes", "other episodes"),
            ("two policies in a start", to(zero, *first, "start", "policy"), "two policies",
             "two policies"),
            ("two policies in two starts", lambda rows: [s["true"].update(policy=zero) for s in
                                                         rows[4]["streams"]], "two policies",
             "two policies"),
            # the records
            ("another count", both(to(251, *first, "records", 0, 1), to(249, *first, "records", 1, 1),
                                   summed), "other values", "other values"),
            ("another count, and the sum", both(to(251, *first, "records", 0, 1), to(
                249, *first, "records", 1, 1)), "other records than", "other records than"),
            ("an episode less in the records", to(249, *first, "records", 0, 1), "other episodes",
             "is of 499 episodes"),
            ("a count of zero", to(0, *first, "records", 0, 1), "a count that is none",
             "a count that is not positive"),
            ("a count that is true", to(True, *first, "records", 0, 1), "a count that is none",
             "a count that is not positive"),
            ("a record twice", to(lambda x: [[x[0][0], 125], [x[0][0], 125], x[1]], *first,
                                  "records"), "not in their form", "its records"),
            ("the records in another order", to(lambda x: x[::-1], *first, "records"),
             "not in their form", "in another order"),
            ("a sum that is none", to(7, *first, "sum"), "other records than", "other records than"),
            ("a sum in capitals", to(str.upper, *first, "sum"), "other records than",
             "other records than"),
            ("more steps than the budget has", to(lambda x: [*x, [
                ["step", *x[0][0][1:], "Goto(A,goal)", x[0][0][1], ["ok", "none"]], 25_001]],
                *first, "records"), "other steps than the 0", "its episodes completed 0"),
            ("another field of a stream", to(1, *first, "more"), "other fields", "other fields"),
            ("another field of a deployment", to(1, *first, "true", "more"), "other fields",
             "other fields"),
            ("a stream less", to(lambda x: x[1:], e, "streams"), "every stream", "every stream"),
            # the tallies
            *((f"{phase}: {said}", to(wrong, e, "tally", phase, 0), why, where)
              for phase, where in (("collection", "stream 0, collection|have its form"),
                                   ("evaluation", "stream 0, true, evaluation|have its form"))
              for said, wrong, why in (
                  ("499 episodes", tally(499), "other episodes"),
                  ("499 lines", tally(499, episodes=500), "499 lines|other episodes"),
                  ("a number of episodes that is none", tally(500, episodes=500.0),
                   "other episodes"),
                  ("-1 primitive steps", tally(500, most=-1), "primitive"),
                  ("201 primitive steps", tally(500, most=201), "primitive"),
                  ("a truth for a number", tally(500, most=True), "primitive"),
                  ("the limit, and no episode", tally(500, most=200), "not named"),
                  ("a stop that is none", {**tally(500), "stops": [7]}, "form"),
                  ("a stop outside", tally(500, stopped(500)), "no episode"),
                  ("a stop below 0", tally(500, stopped(-1)), "no episode"),
                  ("a stop at 3.0", tally(500, stopped(3.0)), "not in its form"),   # type: ignore
                  ("3.0 primitive steps of a stop", tally(500, stopped(3, primitive=3.0)),
                   "not in its form"),
                  ("a stop twice", tally(500, stopped(3), stopped(3)), "twice"),
                  ("stops out of order", tally(500, stopped(4), stopped(3)), "twice"),
                  ("no fault and no limit", tally(500, stopped(3, **{"class": None})), "stop of"),
                  ("a class that is none", tally(500, stopped(3, **{"class": "C"})), "stop of"),
                  ("hidden in class A", tally(500, stopped(3, hidden=True)), "stop of"),
                  ("more steps than the most", tally(500, stopped(3, primitive=10), most=9),
                   "stop of"),
                  ("a limit that is none", tally(500, stopped(3, limit=True)), "stop of"),
                  ("no start in class A", tally(500, stopped(3, began=False)), "stop of"),
                  ("an end that is none", tally(500, stopped(
                      3, end="banana", limit=True, primitive=200, **{"class": None}), most=200),
                   "stop of"),
                  ("a reason that is no text", tally(500, stopped(3, reason=None)), "form"),
                  ("another field", {**tally(500), "more": 1}, "other fields"))),
            ("an episode without a start, and its record", stops("collection", unread),
             "other episodes", "is of 500 episodes"),
            ("a goal that the attempts do not reach", both(stops("evaluation", goal), to(
                "d" * 12, *first, "true", "traces", 3)), "the goal, and an end", "the goal, and an end"),
            ("attempts before a start", stops("evaluation", unread), "1 attempts, and its line has 0",
             "0 attempts in its line"),
            ("a tally less", to(lambda x: x[1:], e, "tally", "evaluation"), "episodes",
             "every stream"),
            ("a third collection", to([], e, "tally", "more"), "other episodes", "every stream"),
            ("a collection less", to(lambda x: x[1:], e, "tally", "collection"), "other episodes",
             "every stream"),
            ("the collections as a list", to(["collection", "evaluation"], e, "tally"),
             "other episodes", "form|every stream"),
            # the stratum
            ("O for B", lambda rows: rows[2].update(stratum="O", repairs=None), "does not give",
             "repairs that explain"),
            ("B for O", lambda rows: rows[3].update(stratum="B", repairs=[]), "does not give",
             "a record that the repairs leave"),
            ("B without its repair", lambda rows: rows[2].update(repairs=[]), "does not give",
             "a record that the repairs leave"),
            ("B with no list", lambda rows: rows[2].update(repairs=None), "does not give",
             "without its repairs"),
            ("O with repairs", lambda rows: rows[3].update(repairs=[repair]), "does not give",
             "stratum O"),
            ("a repair too many", lambda rows: rows[2].update(repairs=[repair] * 2),
             "does not give", "a repair too many"),
            ("three repairs", lambda rows: rows[2].update(repairs=[repair] * 3), "does not give",
             "without its repairs"),
            ("a repair of another form", lambda rows: rows[2].update(repairs=[split]),
             "does not give", "does not permit there"),
            ("a repair of nothing", lambda rows: rows[2].update(repairs=[{"operations": []}]),
             "does not give", "does not permit there"),
            ("a repair with another field", lambda rows: rows[2].update(repairs=[
                {**repair, "more": 1}]), "does not give", "does not permit there"),
            ("repairs of a start of E", lambda rows: rows[e].update(repairs=[]), "does not give",
             "its stratum"),
            ("another stratum of E", lambda rows: rows[e].update(stratum="null"), "stratum",
             "its stratum"),
            ("a start before the screen", lambda rows: rows[2].update(stratum="R2"), "stratum",
             "stratum 'R2'"),
            # the identity
            *((f"identity: {key}", to(value, e, "of", key), f"another {key}|another bench|another set|"
               "solver|other code", "of another screen|header")
              for key, value in (("benchmark", zero), ("place", 2), ("document", zero),
                                 ("true", zero), ("set", "final"), ("streams", 4),
                                 ("episodes", [500, 499]), ("policy kind", "test-qmdp"),
                                 ("settings", zero), ("code", {}))),
            ("the seeds of another place", lambda rows: rows[e]["of"].update(
                collection=rows[4]["of"]["collection"]), "another collection", "of another screen"),
            ("the seeds of the collection", lambda rows: rows[e]["of"].update(
                evaluation=rows[e]["of"]["collection"]), "another evaluation", "of another screen"),
            ("another field of the identity", to(1, e, "of", "more"), "another more",
             "of another screen"),
            ("another field of the row", to(1, e, "more"), "other fields", "other fields"),
            # the rows
            ("a row less", lambda rows: rows.pop(), "in their order", "in their order"),
            ("a row twice", lambda rows: rows.append(copy.deepcopy(rows[0])), "in their order",
             "in their order"),
            ("two rows change places", lambda rows: rows.insert(1, rows.pop(2)), "in their order",
             "in their order")):
            rows = json.loads(stored)
            change(rows)
            with self.subTest(name):
                self.assertNotEqual(DP.canonical(rows), stored)
                self.refused(put(self.root, rows), mine, theirs)

    def test_evidence_that_is_not_whole(self) -> None:
        """A.11, 1 to 3: records that were lost, counted wrongly or that no episode of the problem
        has. Everything that follows from the records, that is the values, the tables, the gaps, the
        stratum and the repairs, is made again from what is left, as a defect of the writer would,
        and so are the digests. A legitimate row of each kind next to it is accepted."""
        m, a = true_model(), initial_states()[0]
        place = 3                                       # the start with an R2 component, in O
        start = self.starts[place]
        at = frozenset({("at", ("A", "handle_left"))}) | a
        refused = ("step", a, "Enter(A,door)", a, ("none", "none"))
        walk = ("step", a, "Goto(A,handle_left)", at, ("ok", "none"))
        self.assertIn(refused[2], {c.name for c in V.E.typed_calls(m.g)})
        told: Dict[int, str] = {}

        def of(steps: Tuple[Any, ...], word: str, *stops: Json, kept: Optional[Tuple[Any, ...]] = None,
               summed: bool = False, change: Callable[[Json], Any] = lambda row: None) -> Json:
            """A row whose collected streams have one episode with these steps and this line, of
            which the file kept the steps `kept`. `summed`: the sum is of those that are left."""
            row = made_row(self.manifest, place, start, extra=steps if kept is None else kept)
            for k, x in enumerate(row["streams"]):
                rest = ["n0.0.0"] * 499
                row["tally"]["collection"][k] = lined([word, *rest], *stops)
                if kept is not None and not summed:
                    x["sum"] = made_row(self.manifest, place, start, extra=steps)["streams"][k]["sum"]
            change(row)
            told[len(told)] = row["stratum"]
            return row

        def initial(*facts: Any, summed: bool = True) -> Callable[[Json], None]:
            """Other facts beside those of the initial states."""
            def change(row: Json) -> None:
                for x in row["streams"]:
                    for record, _ in x["records"]:
                        record[1] = sorted([*record[1], *facts])
                    x["records"].sort(key=lambda r: DP.canonical(r[0]))
                    if summed:
                        x["sum"] = total(x["records"])
            return change

        def other(field: int, value: Any) -> Callable[[Json], None]:
            """Another call or other symbols in every step."""
            def change(row: Json) -> None:
                for x in row["streams"]:
                    for record, _ in x["records"]:
                        if record[0] == "step":
                            record[field] = value
                    x["sum"] = total(x["records"])
            return change

        def without(row: Json) -> None:
            """The first episode was not read: a record of its initial state less."""
            first = V.record_json(("initial", a))
            for x in row["streams"]:
                next(r for r in x["records"] if r[0] == first)[1] -= 1
                x["sum"] = total(x["records"])
                for side, document in (("true", D.true_start().document), ("start", start.document)):
                    n = {tuple(map(tuple, map(lambda f: (f[0], tuple(f[1])), r[0][1]))): r[1]
                         for r in x["records"]}
                    x[side].update(deployed_on(document, n))
        gone = ("other steps than", "its episodes completed")
        whole, short = (walk, refused, beyond()), (walk, refused)
        unread = stopped(0, began=False, primitive=0, hidden=True, **{"class": "B"})
        cut = stopped(0, primitive=7, hidden=True, **{"class": "B"})
        fault = stopped(0, primitive=3)
        path, won = ((walk,), "n1.1.4"), self.arrival()
        back = ("step", at, "Goto(A,handle_right)", a - {("at", ("A", "handle_left"))}
                | {("at", ("A", "handle_right"))}, ("ok", "none"))
        for name, row, mine, theirs in (
                # what an episode can be
                ("a contradiction of the start", of((beyond(),), "n1.1.6"), None, None),
                ("a refused attempt alone", of((refused,), "n1.1.0"), None, None),
                ("a walk and a refused attempt", of(short, "n2.2.5"), None, None),
                ("no attempt at all", of((), "n0.0.0"), None, None),
                ("a fault before the initial state", of((), "f0.0.0", unread, change=without), None,
                 None),
                ("a walk that a fault hid", of((), "f1.0.7", cut), None, None),
                ("a walk, and one that a fault hid", of((walk,), "f2.1.7", cut), None, None),
                ("a fault that left whole attempts", of((walk,), "f1.1.3", fault), None, None),
                # what was lost
                ("the counterexample: every step is lost", of((beyond(),), "n1.1.6", kept=()), *gone),
                ("every step, and the sum follows", of((beyond(),), "n1.1.6", kept=(), summed=True),
                 *gone),
                ("one step of three, and the sum follows", of(whole, "n3.3.9", kept=short,
                                                              summed=True), *gone),
                ("a step in the place of another", of((walk, refused), "n2.2.5", kept=(walk, back)),
                 "other records than", "other records than"),
                ("the lines without the lost steps", of((beyond(),), "n0.0.6", kept=()),
                 "primitive steps that its attempts", "more primitive steps than its attempts"),
                ("the lost steps as an attempt without a result", of((beyond(),), "n1.0.6", kept=()),
                 "attempts that no episode has", "attempts that this end does not have"),
                ("one step of a walk that a fault hid", of((walk,), "f2.1.7", cut, kept=(),
                                                          summed=True), *gone),
                # what is not in the records of any episode
                ("a predicate that is none", of(*path, change=initial(["zzunknown", ["unavailable"]])),
                 "none of this problem", "this problem cannot have"),
                ("another arity", of(*path, change=initial(["wedged", ["door", "door"]])),
                 "none of this problem", "this problem cannot have"),
                ("an object that is none", of(*path, change=initial(["at", ["C", "handle_left"]])),
                 "none of this problem", "this problem cannot have"),
                ("an object of another type", of(*path, change=initial(["at", ["door", "A"]])),
                 "none of this problem", "this problem cannot have"),
                ("a hidden state with a fact of no initial state", of(*path, change=initial(
                    ["at", ["A", "handle_left"]])), "none of this problem",
                 "this problem cannot have"),
                ("a step from where no episode was", of((back,), "n1.1.4"), "from where no episode",
                 "from a state where no episode"),
                ("a walk that nobody walked", of((walk,), "n1.1.0"), "more changes of the state",
                 "more changes of the state"),
                ("a call that is none", of((refused,), "n1.1.0", change=other(2, "Goto(A,A)")),
                 "none of this problem", "this problem cannot have"),
                ("a symbol of no channel", of((refused,), "n1.1.0", change=other(4, [
                    "none", "zz"])), "none of this problem",
                 "this problem cannot have"),
                ("a goal that no episode ended at", of(won, f"n{len(won)}.{len(won)}.{len(won) + 5}"),
                 "other arrivals",
                 "arrivals at the goal"),
                ("a goal, and a fault that hid nothing", of(
                    won, f"f{len(won)}.{len(won)}.{len(won) + 5}", stopped(0, primitive=len(won) + 5)),
                 "other arrivals", "arrivals at the goal"),
                ("a step after the goal", of(
                    (*won, ("step", won[-1][3], "Goto(A,handle_right)", won[-1][1], ("ok", "none"))),
                    f"g{len(won) + 1}.{len(won) + 1}.{len(won) + 5}"), "a step after the goal",
                 "a step after the goal"),
                ("an episode without an initial state, and no fault", of((), "n0.0.0", change=without),
                 "the records of other episodes", "its evidence is of 499 episodes")):
            rows = json.loads(DP.canonical(self.rows))
            rows[place] = row
            folder = put(self.root, rows)
            with self.subTest(name):
                if mine is None:
                    self.assertEqual(self.read(folder)[place].stratum, row["stratum"])
                    self.checked(folder)
                else:
                    self.refused(folder, mine, theirs)
        self.assertEqual((told[0], told[8]), ("O", "B"))        # what the loss had changed

    def arrival(self) -> Tuple[Any, ...]:
        """The steps of an episode of the true model that ends at the goal."""
        m = true_model()
        before: Dict[Any, Tuple[Any, ...]] = {s: () for s in initial_states()}
        for pre in (waiting := list(before)):
            for action in m.g.actions:
                for label, p in m.outcomes(pre, action) if m.applicable(pre, action) else ():
                    post = m.apply(pre, action, label)
                    if not p or post in before:
                        continue
                    before[post] = (*before[pre], ("step", pre, action.name, post, tuple(next(
                        s for s, q in given if q) for given in m.symbols(action, post))))
                    waiting.append(post)
                    if m.g.is_goal(post):
                        return before[post]
        raise AssertionError("no way to the goal")

    def test_an_evaluation_and_its_lines(self) -> None:
        """A.11, 4 and 5, in the screen: the attempts of an episode against its line and its stop.
        The gaps are made again from the attempts, so that nothing else is wrong."""
        def of(changes: Sequence[Tuple[int, str, str, str]], *stops: Json) -> Json:
            """The start of E with other episodes at these indices: under the true model and under
            its own one, and the line under the true model."""
            pairs = [("c*", "c*")] * 500
            words = {}
            for i, one, two, word in changes:
                pairs[i], words[i] = (one, two), word
            row = made_row(self.manifest, 1, self.starts[1], [[(p, 1) for p in pairs]] * 5)
            for k in range(5):
                said = row["tally"]["evaluation"][2 * k]
                every = said["lines"].split(" ")
                for i, word in words.items():
                    every[i] = word
                row["tally"]["evaluation"][2 * k] = lined(every, *stops)
            return row
        unread = stopped(499, began=False, primitive=0, hidden=True, **{"class": "B"})
        late = stopped(499, primitive=4, hidden=True, **{"class": "B"})
        whole = stopped(499, primitive=4)
        full = stopped(499, end="budget_exhausted", primitive=200, limit=True, **{"class": None})
        halt = {**full, "end": "halted_no_plan"}
        won = {**full, "end": L.GOAL}
        far, count, goal, moves = "d" * 11, ("attempts, and its line has", "attempts in its line"), (
            "the goal, and an end", "the goal, and an end"), ("steps that these attempts", "do not make")
        for name, row, mine, theirs in (
                ("a fault before the start", of([(499, "", "c*", "f0.0.0")], unread), None, None),
                ("no plan at once", of([(499, "", "c*", "n0.0.0")]), None, None),
                ("no plan after two attempts", of([(499, "dA", "c*", "n2.2.7")]), None, None),
                ("a walk of no step", of([(499, "d", "c*", "n1.1.0")]), None, None),
                ("the budget", of([(499, "D" * 50, "c*", "b50.50.0")]), None, None),
                ("a fault that left whole attempts", of([(499, "dd", "c*", "f2.2.4")], whole), None,
                 None),
                ("a fault that hid the last attempt", of([(499, "dd", "c*", "f2.1.4")], late), None,
                 None),
                ("a fault after the goal was seen", of([(499, "dc*", "c*", "f2.2.4")], late), None,
                 None),
                ("a hidden attempt that arrived", of([(499, "dc*", "c*", "f2.1.4")], late), None, None),
                ("no plan at the limit", of([(499, far, "c*", "n11.11.200")], halt), None, None),
                ("the goal at the limit", of([(499, far + "c*", "c*", "g12.12.200")], won), None,
                 None),
                ("the budget at the limit", of([(499, "d" * 50, "c*", "b50.50.200")], full), None,
                 None),
                ("a fault before the start, and a goal", of([(499, "c*", "c*", "f0.0.0")], unread),
                 *count),
                ("no attempt, and a line with some", of([(499, "", "c*", "g3.3.7")]), *count),
                ("one attempt less", of([(499, "dc*", "c*", "g3.3.7")]), *count),
                ("no plan, and the goal", of([(499, "dc*", "c*", "n2.2.7")]), *goal),
                ("no plan at the limit, and the goal", of([(499, far + "c*", "c*", "n12.12.200")],
                                                          halt), *goal),
                ("the goal, and no arrival", of([(499, "dc", "c*", "g2.2.7")]), *goal),
                ("the budget, and the goal", of([(499, "d" * 49 + "c*", "c*", "b50.50.60")]), *goal),
                ("a fault with whole attempts after the goal", of([(499, "dc*", "c*", "f2.2.4")],
                                                                  whole), *goal),
                ("steps, and every attempt refused", of([(499, "DD", "c*", "n2.2.7")]), *moves),
                ("two inspections of seven steps", of([(499, "ee", "c*", "n2.2.7")]), *moves),
                ("two inspections of one step", of([(499, "ee", "c*", "n2.2.1")]), *moves),
                ("50 attempts, and no plan", of([(499, "d" * 50, "c*", "n50.50.60")]),
                 "an end that this number", "this end does not have"),
                ("49 attempts, and the budget", of([(499, "d" * 49, "c*", "b49.49.60")]),
                 "an end that this number", "this end does not have"),
                ("the goal without an attempt", of([(499, "", "c*", "g0.0.0")]),
                 "steps that its attempts cannot make", "this end does not have"),
                ("a fault that no stop names", of([(499, "dd", "c*", "f2.2.4")]), "and no stop",
                 "a stop that is not named"),
                ("a stop that no line has", of([(499, "dd", "c*", "n2.2.4")], late), "and no stop",
                 "a stop that is not named"),
                ("other steps than the stop", of([(499, "dd", "c*", "f2.2.5")], late),
                 "than its stop|stop of episode", "than its stop|the episode 499"),
                ("a word that is none", of([(499, "dd", "c*", "n2.2.04")]), "not in its form",
                 "is no line")):
            rows = json.loads(DP.canonical(self.rows))
            rows[1] = row
            folder = put(self.root, rows)
            with self.subTest(name):
                if mine is None:
                    self.read(folder)
                    self.checked(folder)
                else:
                    self.refused(folder, mine, theirs)

    def test_a_row_alone(self) -> None:
        """What the reader of a file says of one row that is read before the others are there."""
        of, start = self.rows[1]["of"], self.starts[1]
        self.assertEqual(D.read_screened(self.rows[1], of, start).stratum, "E")
        wrong = json.loads(DP.canonical(self.rows[1]))
        wrong["streams"][0]["start"]["policy"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "two policies for the same tables"):
            D.read_screened(wrong, of, start)

    def test_what_a_screen_is_checked_against(self) -> None:
        """The verifier takes no document by its name, and no sizes but the registered ones."""
        folder, digest = put(self.root, self.rows), DP.sha256(self.manifest)

        def check(benchmark: Json, texts: Json) -> None:
            I.check_screen(benchmark, digest, folder, texts)
        check(self.benchmark, documents())
        for name in (D.true_start().sha256, self.starts[1].sha256):
            wrong = documents()
            wrong[name] = json.loads(DP.canonical(wrong[name]))
            wrong[name]["domain"]["description"] = "another one"
            with self.assertRaisesRegex(I.IntegrityError, f"the document {name[:8]} is another"):
                check(self.benchmark, wrong)
        for key in ("episodes", "evaluation episodes", "streams"):
            other = json.loads(DP.canonical(self.benchmark))
            other["screen"][key] -= 1
            with self.assertRaisesRegex(I.IntegrityError, "the sizes of the screen"):
                check(other, documents())

    def test_three_repairs_in_one(self) -> None:
        """Three steps with an observation that no model gives, each in another case. Every one has a
        repair, and no two explain all three. The three written as one repair are none: both readers
        refuse them, and take the stratum O (the counterexample of a review of the correction). With
        two of the steps the start is in B with two repairs, and not in O or with one."""
        at, start = frozenset({("at", ("A", "handle_left"))}), self.starts[3]
        none, a = ("none", "none"), next(s for s in initial_states() if not s)
        steps = (("step", a, "Inspect(A,door)", a, ("none", "shows_jam")),
                 ("step", a, "Goto(A,handle_left)", at, none),
                 ("step", at, "ClearJam(A,handle_left,door)", at, none))
        begun = {("initial", s): 1 for s in initial_states()}
        operations: List[Json] = []
        for i, step in enumerate(steps, 1):
            alone = D.screen_repairs(start.document, D.rebuilt(D.true_start().document,
                                                               {**begun, step: 1}))
            assert alone is not None
            one, = D.repairs_json(alone) or ()
            operations += json.loads(json.dumps(one["operations"]).replace(
                '"learned_1"', f'"learned_{i}"'))
        self.assertEqual([op["op"] for op in operations], ["add_parameter", "set_distribution"] * 3)
        self.assertIsNone(D.screen_repairs(start.document, D.rebuilt(
            D.true_start().document, begun | {step: 1 for step in steps})))
        lineage = P.open_lineage(start.document)
        lineage = P.commit(lineage, P.apply(lineage, tuple(map(
            P.operation_from_json, operations))), P.PatchStamp("0", "test"))
        self.assertTrue(all(I.trials(I.Model(lineage.document()), I.fixed(V.record_json(step)))
                            is not None for step in steps))         # they do explain the steps
        streams = [stream(start, (), steps)] * 5
        for stratum, repairs in ((D.O, None), (D.B, [{"operations": operations}]),
                                 (D.B, [{"operations": operations[i:i + 2]} for i in (0, 2, 4)])):
            rows = json.loads(DP.canonical(self.rows))
            n = len(streams[0]["records"]) - 2
            rows[3].update(stratum=stratum, repairs=repairs, streams=streams,
                           gaps=[str(gap_of(streams[0]))] * 5)
            rows[3]["tally"]["collection"] = [lined([f"n{n}.{n}.{n}"] + ["n0.0.0"] * 499)] * 5
            folder = put(self.root, rows)
            with self.subTest(stratum, repairs=repairs and len(repairs)):
                if stratum == D.O:
                    self.assertEqual(self.read(folder)[3].stratum, D.O)
                    self.checked(folder)
                else:
                    self.refused(folder, "does not give",
                                 "does not permit there|without its repairs")
        two = D.repairs_json(D.screen_repairs(start.document, D.rebuilt(
            D.true_start().document, begun | {step: 1 for step in steps[:2]}))) or []
        self.assertEqual(len(two), 2)
        streams = [stream(start, (), steps[:2])] * 5
        for stratum, repairs, theirs in ((D.B, two, None), (D.O, None, "repairs that explain"),
                                         (D.B, two[:1], "a record that the repairs leave")):
            rows = json.loads(DP.canonical(self.rows))
            n = len(streams[0]["records"]) - 2
            rows[3].update(stratum=stratum, repairs=repairs, streams=streams,
                           gaps=[str(gap_of(streams[0]))] * 5)
            rows[3]["tally"]["collection"] = [lined([f"n{n}.{n}.{n}"] + ["n0.0.0"] * 499)] * 5
            folder = put(self.root, rows)
            with self.subTest("two repairs", stratum=stratum):
                if theirs is None:
                    self.assertEqual(self.read(folder)[3].stratum, D.B)
                    self.checked(folder)
                else:
                    self.refused(folder, "does not give", theirs)

    def width(self) -> F:
        least, most = V.return_range(V.Rules.of(D.true_start().document, D.BUDGET))
        return most - least

    def test_the_range_of_a_return(self) -> None:
        """Both readers, and against returns that are added up here; no trace of one letter or of two
        is outside of it."""
        rules = V.Rules.of(D.true_start().document, D.BUDGET)
        reward = I.Reward(I.Model(D.true_start().document), D.BUDGET)
        dear = sum((F(49, 50) ** t * F(-17, 100) for t in range(50)), F(0))
        self.assertEqual(V.return_range(rules), (dear, F(99, 50)))
        self.assertEqual(I.range_of(reward), (dear, F(99, 50)))
        letters = "abcdeABCDE"
        for x, y in itertools.product(letters, repeat=2):
            for text in (x, x * 50, x + y * 49, x + y, x * 25 + y * 25, x * 49 + "c*"):
                self.assertTrue(dear <= reward(text) <= F(99, 50), text)
        for field in (dict(step=F(0)), dict(goal=F(0)), dict(skills={"Enter": F(1, 100)})):
            with self.assertRaisesRegex(ValueError, "another reward rule"):
                V.return_range(dataclasses.replace(rules, **field))

    def test_the_header(self) -> None:
        """The header and the packed rows: what one of them says alone."""
        put(self.root, self.rows)
        path, packed = self.root / D.SCREEN_HEADER, self.root / D.SCREEN_ROWS
        header, rows = json.loads(path.read_bytes()), packed.read_bytes()

        def changed(data: Json, mine: str, theirs: str) -> None:
            path.write_bytes(DP.canonical(data) + b"\n")
            self.refused(self.root, mine, theirs)
        zero = "0" * 64
        for field, value, mine, theirs in (
                ("planning-relevant", header["planning-relevant"][:1], "header", "header"),
                ("planning-relevant", header["planning-relevant"][::-1], "header", "header"),
                ("rows", header["rows"][::-1], "header", "header"),
                ("rows", [{**r, "sha256": zero} for r in header["rows"]], "header", "header"),
                ("benchmark", zero, "another benchmark", "header"),
                ("set", "final", "another benchmark or set", "header"),
                ("policy kind", "test-qmdp", "another solver", "header"),
                ("settings", zero, "another solver", "header"),
                ("format", "maaos-t15-screen/1", "header", "header"),
                ("code", {**header["code"], "pomdp/*.py": zero}, "another code", "not that of its source"),
                ("source", zero, "", "another source"), ("commit", "b" * 40, "", "another source"),
                ("commit", None, "", "another source"), ("more", 1, "header", "header")):
            with self.subTest(field):
                changed({**header, field: value}, mine, theirs)
        packed_source = self.root / D.SCREEN_SOURCE
        source_ = packed_source.read_bytes()                        # the same value in another form
        packed_source.write_bytes(gzip.compress(json.dumps(json.loads(
            gzip.decompress(source_)), indent=1).encode() + b"\n", mtime=0))
        changed(header, "", "another source")
        packed_source.write_bytes(source_)
        for field in header:
            with self.subTest(less=field):
                changed({k: v for k, v in header.items() if k != field}, "", "")
        path.write_bytes(DP.canonical(header))                      # no end of the line
        self.refused(self.root, "header", "form")
        path.write_bytes(DP.canonical(header) + b"\n")
        self.checked(self.root)
        other = files_of(D.SCREEN_CODE)
        other["pomdp/session.py"] += "# changed\n"
        for source in (snapshot(other, patterns=D.SCREEN_CODE), {**source_now(), "commit": None, "tree": None, "trees": {}}):
            put(self.root, self.rows, source)
            self.refused(self.root, "other code than that of the commit",
                         "not that of its source|another source")
        put(self.root, self.rows)
        # a whole screen of another benchmark, set or solver, whose rows say the same
        for field, value, mine in (("benchmark", zero, "another benchmark"),
                                   ("set", "final", "another benchmark or set"),
                                   ("policy kind", "test-qmdp", "another solver"),
                                   ("settings", zero, "another solver")):
            other = self.root / f"other {field}"
            put(other, [{**r, "of": {**r["of"], field: value}} for r in self.rows])
            with self.subTest(whole=field):
                self.refused(other, mine, "")
        lines = gzip.decompress(rows)
        for data in (lines[:-1], lines.replace(b'"relevant":true', b'"relevant": true', 1),
                     lines + b"\n"):
            packed.write_bytes(gzip.compress(data, mtime=0))
            self.refused(self.root, "", "")
        # a row in another form, whose digest the header has
        data = lines.replace(b'"relevant":true', b'"relevant": true', 1)
        packed.write_bytes(gzip.compress(data, mtime=0))
        changed({**header, "rows": [{**r, "sha256": DP.sha256(line)} for r, line in zip(
            header["rows"], data.split(b"\n"))]}, "header", "the form of the screen")
        path.write_bytes(DP.canonical(header) + b"\n")
        packed.unlink()
        self.refused(self.root, "No such file", "No such file")

    def test_the_policy_files(self) -> None:
        """With the files of the policies the verifier reads of each one what it was solved from."""
        put(self.root, self.rows)
        policies, rows = self.root / "policies", copy.deepcopy(self.rows)
        policies.mkdir()
        named: Dict[str, str] = {}
        for r, s in zip(rows, self.starts):
            for made in r["streams"]:
                for side, document in (("true", D.true_start().document), ("start", s.document)):
                    here = made[side]
                    if here["tables"] not in named:
                        tables, planning = I.compiled(I.canonical(document), I.canonical(
                            dict(here["values"])))
                        data = DP.canonical({"bound": {
                            "tables_sha256": tables, "planning_digest": planning,
                            "settings_sha256": D.settings().digest()}})
                        named[tables] = DP.sha256(data)
                        (policies / named[tables]).write_bytes(data)
                    here["policy"] = named[here["tables"]]
        put(self.root, rows)
        check = functools.partial(I.check_screen, self.benchmark, DP.sha256(self.manifest), self.root,
                                  documents(), policies)
        check()
        for place, side in ((1, "start"), (2, "start"), (4, "true")):
            path = policies / rows[place]["streams"][0][side]["policy"]
            data = path.read_bytes()
            other = next(p for p in sorted(policies.iterdir()) if p != path)
            for bytes_ in (other.read_bytes(), data + b"\n"):      # the same policy, in other bytes
                path.write_bytes(bytes_)
                with self.assertRaisesRegex(I.IntegrityError, "its file says something else"):
                    check()
            # its name follows its bytes, and it was solved from other tables
            wrong = json.loads(data)
            wrong["bound"]["tables_sha256"] = "0" * 64
            moved = DP.canonical(wrong)
            (policies / DP.sha256(moved)).write_bytes(moved)
            again = json.loads(DP.canonical(rows).replace(path.name.encode(), DP.sha256(
                moved).encode()))
            put(self.root, again)
            path.write_bytes(data)
            with self.assertRaisesRegex(I.IntegrityError, "its file says something else"):
                check()
            put(self.root, rows)


class TestRepairs(unittest.TestCase):

    def test_the_repairs_of_every_start_with_an_r2_component(self) -> None:
        """For every such start that a step of the true model contradicts, the verifier takes the
        repairs that the runner finds, one or two, relaxations and effects; and neither O, nor the
        repairs without the last one."""
        kinds, first = set(), ("initial", initial_states()[0])
        for start in (s for s in D.starts() if s.stratum == D.WITH_R2):
            try:
                step = refuting(start.id)[-1]
            except AssertionError:
                continue                                 # only a precondition is missing
            repairs = D.repairs_json(D.screen_repairs(start.document, D.rebuilt(
                D.true_start().document, {first: 1, step: 1})))
            assert repairs
            kinds.add(tuple(tuple(op["op"] for op in p["operations"]) for p in repairs))
            records = [I.fixed(json.loads(DP.canonical(V.record_json(r)))) for r in (first, step)]
            with self.subTest(start.id):
                I.check_repairs(start.document, D.B, repairs, records, start.id)
                for stratum, wrong, what in ((D.O, None, "repairs that explain the evidence"),
                                             (D.B, repairs[:-1], "that the repairs leave")):
                    with self.assertRaisesRegex(I.IntegrityError, what):
                        I.check_repairs(start.document, stratum, wrong, records, start.id)
        relaxed, effect = ("add_parameter", "set_distribution"), ("add_effect",)
        self.assertEqual(kinds, {(relaxed,), (effect,), (effect, relaxed)})


# ── the validation run, the study input and the manifest ────────────────────────────────────
RELEVANT = 17


def differing(unit: int) -> Pairs:
    """The attempts of S1 and of P in a unit: none differs in the units of every third start, and
    in the last stream of every other one S1 is the worse."""
    start, k = divmod(unit, 5)
    if start % 3 == 0:
        return ()
    a, b = LATE
    return (((b, a), 40),) if k == 4 else ((LATE, 7 * start + k), (("c*", ""), k))


def attempted(traces: Any) -> Json:
    """The attempts of evaluation episodes that no fault ended, and their tally."""
    return {"traces": traces, "tally": lined(list(map(line, traces)))}


def looked(*looks: Tuple[int, int]) -> Json:
    """The learning episodes up to these looks, of which none has an attempt."""
    ends = [end for end, _ in looks]
    since = [b - a for a, b in zip([0, *ends], ends)]
    begun = V.record_json(("initial", initial_states()[0]))
    return {"looks": [{"end": end, "sequence": n} for end, n in looks],
            "tally": lined(["n0.0.0"] * ends[-1]), "evidence": [[[0, n]] for n in since],
            "sums": [total([[begun, n]]) for n in since]}


def write_run(folder: Path, benchmark: Json, digest: str, change: Callable[[Json], None],
              source: Optional[Json] = None) -> Path:
    """The files of a validation run, with the rows of S1 and P that the study reads. `change` works
    on them before the manifests are written. `source`: another code than that of now."""
    units = benchmark["units"]["validation"]["rows"]
    arms, chains = [], []
    for u in (x["unit"] for x in units):
        pairs = [p for p, n in differing(u) for _ in range(n)]
        pairs += [("Ac*", "Ac*")] * (500 - len(pairs))
        for i, arm in enumerate(("S1", "P")):
            last = 5 - i
            for n in range(1, last + 1):
                named = [hashlib.sha256(f"{u}/{arm}/{n}/{x}".encode()).hexdigest()
                         for x in ("tables", "policy")]
                chains.append({"unit": u, "arm": arm, "receipt": {"sequence": n}, "record": {
                    "tables_sha256": named[0], "policy_sha256": named[1],
                    "document": D.true_start().sha256}})
            arms.append({"unit": u, "arm": arm, "sequences": None, **looked(
                (480, last - 1), (640, last)), "evaluations": [
                    {"end": 320, "sequence": 1, "first": 500, **attempted(["c*"] * 100),
                     "tables": "", "policy": ""},
                    {"end": 640, "sequence": last, "first": 1_000, "tables": named[0],
                     "policy": named[1], **attempted([p[i] for p in pairs])}]})
    made = {"protocol.json": {"format": V.RAW_FORMAT, "set": "validation", "benchmark": digest,
                              "units": units},
            "texts.jsonl": [{"digest": d, "text": text} for d, text in documents().items()],
            "records.jsonl": [V.record_json(("initial", initial_states()[0]))],
            "unit_arms.jsonl": arms, "deployments.jsonl": chains}
    change(made)
    folder.mkdir(parents=True)
    for files in I.MANIFESTS.values():
        for name in files:
            lines = name.endswith("l")
            V.write_json(folder / f"{name}.gz", made.get(name, [] if lines else {}), lines)
    for name in (I.IMPLEMENTATION, I.SOURCE):
        (folder / f"{name}.gz").unlink()
    coded(folder, source)
    for kind in I.MANIFESTS:
        I.seal(folder, kind)
    return folder


class TestHandoff(unittest.TestCase):
    """From the validation run and the screen to the input of the study and to the manifest of the
    final run. No job of a study is computed, and no file of a run exists: all of it is made up. The
    account of the study is in a temporary folder."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = D.MANIFEST.read_bytes()
        cls.benchmark: Json = json.loads(cls.manifest)
        cls.digest = DP.sha256(cls.manifest)
        holder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(holder.cleanup)
        cls.root = Path(holder.name)
        cls.rows = whole_rows(RELEVANT)
        cls.design = put(cls.root / "design", cls.rows)
        cls.run_ = write_run(cls.root / "run", cls.benchmark, cls.digest, lambda made: None)
        there = mock.patch.object(R, "committed", lambda paths: None)
        there.start()
        cls.addClassCleanup(there.stop)
        cls.input = R.study_input(cls.manifest, cls.run_, cls.design)
        (cls.design / D.STUDY_INPUT).write_bytes(cls.input)
        cls.evidence = cls.evidence_of(json.loads(cls.input)["input"])
        (cls.design / D.STUDY_EVIDENCE).write_bytes(DP.canonical(cls.evidence) + b"\n")
        cls.final = R.designed(cls.manifest, cls.design, cls.input, DP.canonical(cls.evidence) + b"\n")

    @classmethod
    def evidence_of(cls, given: Json) -> Json:
        strata = cls.benchmark["strata before the screen"]
        after = {"planning-relevant": [r["start"] for r in cls.rows if r["relevant"]],
                 "strata": {r["start"]: r["stratum"] for r in cls.rows
                            if strata[r["start"]] == D.WITH_R2}}
        return dict(json.loads(DP.canonical(evidence_with(
            RELEVANT, [(40, (), 400)], R.designs_at(cls.benchmark, after), input=given,
            prepared=DP.sha256(cls.input)))))

    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.here = Path(holder.name)
        self.account = self.here / "state" / "account.jsonl"          # never the one of the user
        there = mock.patch.object(T, "ACCOUNT", self.account)
        there.start()
        self.addCleanup(there.stop)

    def screen(self, rows: Optional[Sequence[Json]] = None, name: str = "design") -> Path:
        folder = put(self.here / name, self.rows if rows is None else rows)
        (folder / D.STUDY_INPUT).write_bytes(self.input)
        return folder

    def regenerated(self, folder: Path) -> List[Path]:
        """The evidence of both regenerations in a folder: the original, with what the account says
        at the end of each."""
        out = []
        for k in (1, 2):
            out.append(folder / f"study_evidence_regeneration_{k}.json")
            out[-1].write_bytes(DP.canonical({
                **self.evidence, "processor-hours": self.evidence["processor-hours"] + k}) + b"\n")
        return out

    def test_the_input_by_hand(self) -> None:
        """The differences and the floors again from the pairs, in floats and in fractions."""
        stated = json.loads(self.input)
        strata = self.benchmark["strata before the screen"]
        names = [s["id"] for s in self.benchmark["populations"]["starts"]]
        relevant = [n for n in names if strata[n] == "E"][:RELEVANT]
        self.assertEqual([s["start"] for s in stated["starts"]], relevant)
        self.assertEqual(R.primary(relevant), relevant)
        self.assertEqual(I.primary(self.benchmark, relevant), relevant)
        nothing = -sum(F(1, 50) * F(49, 50) ** t for t in range(50))
        late, soon = F(4801, 2500), F(99, 50)
        differences, floors = [], []
        for n in relevant:
            place, found, lost = names.index(n), [], []
            for k in range(5):
                a, b = (0, 0) if place % 3 == 0 else (-40, 0) if k == 4 else (7 * place + k, k)
                found.append((a * (soon - late) + b * (soon - nothing)) / 500)
                lost.append(late + (40 * (soon - late) if k == 4 and place % 3 else
                                    b * (nothing - late)) / 500)
            differences.append(found)
            floors.append(sum(lost) / 5 - nothing)
        self.assertEqual(stated["input"], {
            "differences": [[str(F(round(x * 10 ** 9), 10 ** 9)) for x in d] for d in differences],
            "floors": [str(x) for x in floors],
            "largest": str(F(99, 50) + F(17, 100) * sum(F(49, 50) ** t for t in range(50)))})
        self.assertIn(["0"] * 5, stated["input"]["differences"])        # an exact zero stays one
        self.assertTrue(any(F(x) < 0 for d in stated["input"]["differences"] for x in d))
        self.assertTrue(any(F(x).denominator == 10 ** 9 for d in stated["input"]["differences"]
                            for x in d))
        self.assertEqual(T.input_json(T.input_of(stated["input"])), stated["input"])
        # what the explorer's data gave is another thing
        self.assertNotIn(["1/20"] * 5, stated["input"]["differences"])
        with I.well_formed():
            rows = I.check_study_input(stated, self.benchmark, self.run_, self.design)
        self.assertEqual(len(rows), 64)

    def test_a_floor_that_is_not_positive(self) -> None:
        """P never reaches the goal: every floor is below 0, and it is handed over as it is."""
        def change(made: Json) -> None:
            for r in made["unit_arms.jsonl"]:
                if r["arm"] == "P":
                    r["evaluations"][1].update(attempted(
                        ([""] if r["unit"] % 2 else ["a" * 50]) * 500))
        run = write_run(self.here / "run", self.benchmark, self.digest, change)
        stated = json.loads(R.study_input(self.manifest, run, self.design))
        self.assertTrue(all(F(x) < 0 for x in stated["input"]["floors"]))
        with I.well_formed():
            I.check_study_input(stated, self.benchmark, run, self.design)

    def test_a_validation_run_that_is_not_the_one(self) -> None:
        """Every fault of the run is refused by the command and, whatever input is stated, by the
        verifier. `unit` is of the first planning-relevant start of E."""
        start = json.loads(self.input)["starts"][0]
        unit, other = start["S1"][2]["unit"], start["S1"][3]["unit"]
        # the screen is the same in every case: it is read once by each
        read, checked = R.read_screen(self.design, self.manifest), I.check_screen(
            self.benchmark, self.digest, self.design, documents())
        for module, name, rows in ((R, "read_screen", read), (I, "check_screen", checked)):
            there = mock.patch.object(module, name, return_value=rows)
            there.start()
            self.addCleanup(there.stop)

        def row(made: Json, arm: str, u: int = unit) -> Json:
            return next(r for r in made["unit_arms.jsonl"] if (r["unit"], r["arm"]) == (u, arm))

        def horizon(arm: str, **fields: Any) -> Callable[[Json], None]:
            told = attempted(fields["traces"]) if "traces" in fields else {}
            return lambda made: row(made, arm)["evaluations"][1].update(told, **fields)

        def older(made: Json) -> None:                         # the deployment of the look before
            at = row(made, "S1")["evaluations"][1]
            record = next(d["record"] for d in made["deployments.jsonl"] if (
                d["unit"], d["arm"], d["receipt"]["sequence"]) == (unit, "S1", 4))
            at.update(sequence=4, tables=record["tables_sha256"], policy=record["policy_sha256"])

        def another(sequence: int, last: bool = False) -> Callable[[Json], None]:
            """One more deployment of the unit, like its last one, which the evaluation is of or not."""
            def change(made: Json) -> None:
                old = [d for d in made["deployments.jsonl"] if (d["unit"], d["arm"]) == (unit, "S1")][-1]
                new = json.loads(DP.canonical(old))
                new["receipt"]["sequence"] = sequence
                made["deployments.jsonl"].insert(
                    made["deployments.jsonl"].index(old) + (not last), new)
            return change
        units = self.benchmark["units"]["validation"]["rows"]
        unread = stopped(1_499, began=False, primitive=0, hidden=True, reason="reset",
                         **{"class": "B"})

        def told(arm: str, change: Callable[[Json], Any]) -> Callable[[Json], None]:
            return lambda made: change(row(made, arm)["evaluations"][1]) and None

        def goal_after_reset(e: Json) -> None:          # the last episode reached the goal
            words = e["tally"]["lines"].split(" ")
            e["tally"] = lined([*words[:-1], "f0.0.0"], unread)
        for name, change, mine, theirs in (
                # what is said of the episodes, and their attempts (A.11, 4 and 5)
                ("a goal after a failed reset", told("S1", goal_after_reset),
                 "2 attempts, and its line has 0", "0 attempts in its line"),
                ("a failed reset beside the line of a goal", told("S1", lambda e: e["tally"].update(
                    stops=[unread])), "and no stop, or the reverse", "one of no stopped episode"),
                ("no attempt in any episode", told("P", lambda e: e.update(traces=[""] * 500)),
                 "0 attempts, and its line has 2", "2 attempts in its line"),
                ("one goal less", told("S1", lambda e: e["traces"].__setitem__(499, "")),
                 "0 attempts, and its line has 2", "2 attempts in its line"),
                ("an episode less in the evidence of a look", lambda made: row(made, "S1")[
                    "evidence"][0][0].__setitem__(1, 479), "the records of other episodes", None),
                ("a refused attempt that arrives", horizon("S1", traces=["A*"] + ["c*"] * 499),
                 "no episode has the attempts 'A\\*'", "not a trace"),
                ("an attempt after the goal", horizon("S1", traces=["c*a"] + ["c*"] * 499),
                 "no episode has the attempts 'c\\*a'", "not a trace"),
                ("two arrivals", horizon("S1", traces=["c**"] + ["c*"] * 499),
                 "no episode has the attempts", "not a trace"),
                ("an arrival of nothing", horizon("P", traces=["*c"] + ["c*"] * 499),
                 "no episode has the attempts", "not a trace"),
                ("no such skill", horizon("P", traces=["z*"] + ["c*"] * 499),
                 "no episode has the attempts", "not a trace"),
                ("the attempts as one text", horizon("S1", traces="c" * 500), "other episodes",
                 "other episodes"),
                ("another number of the last look", lambda made: row(made, "S1")["looks"][-1].update(
                    sequence=4), "at the horizon", "at the horizon"),
                ("another number of the evaluation", horizon("S1", sequence=4), "at the horizon",
                 "at the horizon"),
                ("a last look before the horizon", lambda made: row(made, "S1").update(looked(
                    (480, 4), (630, 5))), "at the horizon", "at the horizon"),
                ("a deployment after the last look", another(6), "at the horizon", "at the horizon"),
                ("a deployment twice", another(5), "there twice", "there twice"),
                ("a deployment twice, the second first", another(5, True), "there twice",
                 "there twice"),
                ("a stream is missing", lambda made: made["unit_arms.jsonl"].remove(row(made, "P")),
                 "not in the run", "KeyError"),
                ("a stream twice", lambda made: made["unit_arms.jsonl"].append(row(made, "P")),
                 "there twice", "there twice"),
                ("a unit less", lambda made: made["protocol.json"].update(units=[
                    u for u in units if u["unit"] != unit]), "other units", "other units"),
                ("the stream of another", lambda made: made["protocol.json"].update(units=[
                    {**u, "stream": 3} if u["unit"] == unit else u for u in units]), "other units",
                 "other units"),
                ("another set", lambda made: made["protocol.json"].update(set="development"),
                 "not the validation run", "not the validation run"),
                ("another benchmark", lambda made: made["protocol.json"].update(benchmark="0" * 64),
                 "not the validation run", "not the validation run"),
                ("another format", lambda made: made["protocol.json"].update(
                    format="maaos-t15-raw/2"), "another format", "not the validation run"),
                ("other evaluation seeds", horizon("P", first=500), "other evaluation", "seeds"),
                ("seeds that S1 has alone", horizon("S1", first=1_001), "other evaluation", "seeds"),
                ("an episode less, at the first seed", horizon(
                    "S1", first=1_001, traces=["c*"] * 499), "other evaluation", "seeds"),
                ("an episode less", horizon("S1", traces=["c*"] * 499), "other evaluation", "seeds"),
                ("an evaluation that is not at the horizon", horizon("S1", end=480),
                 "not one evaluation", "ValueError"),
                ("the evaluation of the look before", older, "at the horizon", "at the horizon"),
                ("other tables", horizon("S1", tables="0" * 64), "at the horizon", "at the horizon"),
                ("another policy", horizon("P", policy="0" * 64), "at the horizon",
                 "at the horizon"),
                ("a run that ended early", lambda made: row(made, "S1").update(looked((480, 4))),
                 "not one evaluation|at the horizon", "at the horizon")):
            with self.subTest(name):
                run = write_run(self.here / name, self.benchmark, self.digest, change)
                with self.assertRaisesRegex(R.Refused, mine):
                    R.study_input(self.manifest, run, self.design)
                if theirs is None:              # the verifier reads it in the check of the whole run
                    continue
                with self.assertRaisesRegex(I.IntegrityError, theirs):
                    I.check_study_input(json.loads(self.input), self.benchmark, run, self.design)
        # whole runs, which this input is not of: a trace is another, or two streams change places
        def swap(made: Json) -> None:
            a, b = (row(made, "S1", u)["evaluations"][1] for u in (unit, other))
            for key in ("traces", "tally"):
                a[key], b[key] = b[key], a[key]

        def another_trace(made: Json) -> None:
            here = row(made, "S1")["evaluations"][1]
            here.update(attempted(["aac*", *here["traces"][1:]]))
        for name, change in (("another trace", another_trace), ("two streams", swap)):
            run = write_run(self.here / name, self.benchmark, self.digest, change)
            made = R.study_input(self.manifest, run, self.design)
            self.assertNotEqual(json.loads(made)["input"], json.loads(self.input)["input"])
            with self.assertRaisesRegex(I.IntegrityError, "'input' is not what"):
                I.check_study_input(json.loads(self.input) | {"run": json.loads(made)["run"], "starts":
                                                              json.loads(made)["starts"]},
                                    self.benchmark, run, self.design)
        # the code of a validation run is that of a commit
        run = write_run(self.here / "no commit", self.benchmark, self.digest, lambda made: None,
                        snapshot(files_of(D.RUN_CODE), commit=None))
        with self.assertRaisesRegex(I.IntegrityError, "the code of the run is of no commit"):
            I.check_study_input(json.loads(self.input), self.benchmark, run, self.design)
        path = next((self.here / name).glob("unit_arms*"))
        path.write_bytes(path.read_bytes() + b" ")                   # not the file of its manifest
        with self.assertRaisesRegex(I.IntegrityError, "not the file of the manifest"):
            I.check_study_input(json.loads(self.input), self.benchmark, self.here / name, self.design)

    def test_a_stated_input_that_is_not_the_one(self) -> None:
        stated = json.loads(self.input)

        def edited(change: Callable[[Json], Any]) -> Json:
            out = json.loads(self.input)
            change(out)
            return dict(out)

        def reverse(x: Json) -> None:
            x["input"]["differences"] = [[str(-F(v)) for v in d] for d in x["input"]["differences"]]
        gaps = [r["gaps"] for r in self.rows if r["start"] in [s["start"] for s in stated["starts"]]]
        for name, change, what in (
                ("P less S1", reverse, "input"),
                ("two starts change places", lambda x: x["input"]["differences"].reverse(), "input"),
                ("two starts change places in the rows", lambda x: x["starts"].reverse(), "starts"),
                ("a value by hand", lambda x: x["input"]["differences"][1].__setitem__(0, "1/10"),
                 "input"),
                ("the gaps of the screen", lambda x: x["input"].update(differences=gaps), "input"),
                ("a floor", lambda x: x["input"]["floors"].__setitem__(0, "1"), "input"),
                ("the largest loss", lambda x: x["input"].update(largest="7"), "input"),
                ("a return", lambda x: x["starts"][0]["P"][0].update({"return": "1"}), "starts"),
                ("a policy", lambda x: x["starts"][0]["P"][0].update(policy="0" * 64), "starts"),
                ("another run", lambda x: x["run"].update(raw="0" * 64), "run"),
                ("another screen", lambda x: x.update(screen="0" * 64), "screen"),
                ("another benchmark", lambda x: x.update(benchmark="0" * 64), "benchmark"),
                ("other seeds", lambda x: x.update({"evaluation seeds of a stream": [0, 499]}),
                 "evaluation seeds of a stream"),
                ("another field", lambda x: x.update(more=1), "more"),
                ("a field less", lambda x: x.pop("run"), "run")):
            wrong = edited(change)
            with self.subTest(name), self.assertRaisesRegex(I.IntegrityError, f"'{what}' is not"):
                I.check_study_input(wrong, self.benchmark, self.run_, self.design)

    def test_the_manifest_of_the_final_run(self) -> None:
        """It is the approved one with the result of the screen, the evidence and three digests; the
        runner and the verifier read it, and read the files behind it."""
        final = json.loads(self.final)
        self.assertEqual({k for k in final if final[k] != self.benchmark.get(k)},
                         {"after the screen", R.HANDED_OVER})
        self.assertEqual(final[R.HANDED_OVER], {
            "screen": DP.sha256((self.design / D.SCREEN_HEADER).read_bytes()),
            "study input": DP.sha256(self.input),
            "study evidence": DP.sha256(DP.canonical(self.evidence) + b"\n")})
        self.assertEqual(I.before_the_screen(final), self.manifest)
        after = final["after the screen"]
        self.assertEqual((len(after["planning-relevant"]), after[R.STREAMS]), (RELEVANT + 1, 40))
        self.assertEqual(R.protocol_of(self.final, D.FINAL), {
            **I.expected(final, D.FINAL), "set": D.FINAL, "benchmark": DP.sha256(self.final)})
        R.handed_over(self.final, self.design, self.run_)
        I.check_handoff(final, self.design, self.run_)

    def test_a_run_whose_files_are_not_the_sealed_ones(self) -> None:
        """A raw file that was changed after the seal of the run: both readers refuse the run."""
        run = write_run(self.here / "run", self.benchmark, self.digest, lambda made: None)
        self.assertEqual(R.study_input(self.manifest, run, self.design), self.input)
        rows = V.read_json(run, "unit_arms.jsonl", True)
        rows[0]["evaluations"][1]["traces"][0] = ""
        (run / "unit_arms.jsonl.gz").unlink()
        V.write_json(run / "unit_arms.jsonl.gz", rows, True)
        what = "unit_arms.jsonl.gz is not the file of the manifest"
        with self.assertRaisesRegex(R.Refused, what):
            R.study_input(self.manifest, run, self.design)
        with self.assertRaisesRegex(I.IntegrityError, what):
            I.check_study_input(json.loads(self.input), self.benchmark, run, self.design)

    def test_a_manifest_that_the_files_do_not_give(self) -> None:
        name = next(r["start"] for r in self.rows if r["stratum"] == "E")
        two = next(r["start"] for r in self.rows if r["stratum"] == "O")

        def after(key: str, change: Callable[[Any], Any]) -> Callable[[Json], None]:
            def edit(b: Json) -> None:
                b["after the screen"][key] = change(b["after the screen"][key])
            return edit

        def fewer(evidence: Json) -> Json:
            """The same study with a sample less rejected in a draw of the sensitivity: it decides
            nothing, and the evidence is another one."""
            out = json.loads(DP.canonical(evidence))
            study = next(c["power"] for c in out["candidates"][::-1] if c.get("power"))
            counts = study["constructions"]["sparse"]["rejections"]
            at = max(range(len(counts)), key=counts.__getitem__)
            counts[at] -= 1
            return dict(out)
        for label, edit, theirs in (
                ("a gap", after("gaps", lambda x: {**x, name: ["1/10"] * 5}), "'gaps' is not"),
                ("a stratum", after("strata", lambda x: {**x, two: "B"}), "'strata' is not"),
                ("a start less", after("planning-relevant", lambda x: x[1:]), "'planning-rel"),
                ("another order", after("planning-relevant", lambda x: x[::-1]), "'planning-rel"),
                ("the episodes", after("episodes", lambda x: {}), "'episodes' is not"),
                ("evidence of another input", after("calibration", lambda x: {
                    **x, "input": T.input_json(validation(RELEVANT))}), "other evidence of the"),
                ("evidence of another file", after("calibration", lambda x: {
                    **x, "prepared": "0" * 64}), "other evidence of the"),
                ("other rejections than the file has", after("calibration", fewer),
                 "other evidence of the"),
                ("another entry after the screen", lambda b: b["after the screen"].update(more=1),
                 "other entries after"),
                ("another screen", lambda b: b[R.HANDED_OVER].update(screen="0" * 64),
                 "another screen"),
                ("another study input", lambda b: b[R.HANDED_OVER].update({"study input": "0" * 64}),
                 "another screen, another study input"),
                ("evidence of another digest", lambda b: b[R.HANDED_OVER].update(
                    {"study evidence": "0" * 64}), "or other evidence"),
                ("a digest more", lambda b: b[R.HANDED_OVER].update(more="0" * 64), "another screen"),
                ("no digests", lambda b: b.pop(R.HANDED_OVER), "handed over"),
                ("another entry", lambda b: b["screen"].update(streams=6), "not the validation run")):
            wrong = json.loads(self.final)
            edit(wrong)
            with self.subTest(label):
                with self.assertRaises(R.Refused):
                    R.handed_over(DP.canonical(wrong) + b"\n", self.design, self.run_)
                with self.assertRaisesRegex(I.IntegrityError, theirs):
                    I.check_handoff(wrong, self.design, self.run_)
        # files that another screen gave, and the digests of them in the manifest
        rows = whole_rows(RELEVANT + 1)
        design = self.screen(rows)
        (design / D.STUDY_EVIDENCE).write_bytes(DP.canonical(self.evidence) + b"\n")
        for both in (False, True):
            wrong = json.loads(self.final)
            if both:
                wrong[R.HANDED_OVER]["screen"] = DP.sha256((design / D.SCREEN_HEADER).read_bytes())
            with self.assertRaises(R.Refused):
                R.handed_over(DP.canonical(wrong) + b"\n", design, self.run_)
            with self.assertRaisesRegex(I.IntegrityError, "study input|another screen"):
                I.check_handoff(wrong, design, self.run_)
        evidence = DP.canonical(self.evidence) + b"\n"
        for found, what in ((self.evidence_of(T.input_json(validation(RELEVANT))), "of another input"),
                            ({**self.evidence, "prepared": "0" * 64}, "of another input")):
            with self.assertRaisesRegex(R.Refused, what):
                R.designed(self.manifest, self.design, self.input, DP.canonical(found) + b"\n")
        with self.assertRaisesRegex(R.Refused, "not in its form"):
            R.designed(self.manifest, self.design, self.input, evidence[:-1])
        with self.assertRaisesRegex(R.Refused, "of another input"):
            R.designed(self.manifest, self.design, self.input, b"[]\n")
        for screened in ({R.HANDED_OVER: {}}, {"after the screen": {
                **self.benchmark["after the screen"], "planning-relevant": []}}):
            with self.assertRaisesRegex(R.Refused, "the manifest has the result of a screen"):
                R.screened(DP.canonical({**self.benchmark, **screened}) + b"\n",
                           D.read_screen(self.design, self.manifest)[1], self.evidence, {})
        # evidence of this input whose file is another than the one that the manifest was made from
        design = self.screen(name="with other evidence")
        other = DP.canonical(fewer(self.evidence)) + b"\n"
        (design / D.STUDY_EVIDENCE).write_bytes(other)
        for digest in (DP.sha256(evidence), DP.sha256(other)):
            wrong = json.loads(self.final)
            wrong[R.HANDED_OVER]["study evidence"] = digest
            with self.assertRaisesRegex(R.Refused, "the manifest is not what"):
                R.handed_over(DP.canonical(wrong) + b"\n", design, self.run_)
            with self.assertRaisesRegex(I.IntegrityError, "or other evidence|other evidence of the"):
                I.check_handoff(wrong, design, self.run_)
        # an input that the run does not give, with evidence of it, both with their digests
        stated = json.loads(self.input)
        stated["starts"][0]["S1"][0]["return"] = "1"
        given = DP.canonical(stated) + b"\n"
        found = {**self.evidence, "prepared": DP.sha256(given)}
        (design / D.STUDY_INPUT).write_bytes(given)
        (design / D.STUDY_EVIDENCE).write_bytes(DP.canonical(found) + b"\n")
        whole = R.designed(self.manifest, design, given, DP.canonical(found) + b"\n")
        with self.assertRaisesRegex(R.Refused, "the study input is not what the validation run"):
            R.handed_over(whole, design, self.run_)
        with self.assertRaisesRegex(I.IntegrityError, "the study input: 'starts' is not what"):
            I.check_handoff(json.loads(whole), design, self.run_)
        # the input of the run, written in another form, with its digests
        given = json.dumps(json.loads(self.input), indent=1).encode()
        found = {**self.evidence, "prepared": DP.sha256(given)}
        (design / D.STUDY_INPUT).write_bytes(given)
        (design / D.STUDY_EVIDENCE).write_bytes(DP.canonical(found) + b"\n")
        whole = R.designed(self.manifest, design, given, DP.canonical(found) + b"\n")
        with self.assertRaisesRegex(R.Refused, "the study input is not what the validation run"):
            R.handed_over(whole, design, self.run_)
        with self.assertRaisesRegex(I.IntegrityError, "another screen, another study input"):
            I.check_handoff(json.loads(whole), design, self.run_)
        (design / D.STUDY_INPUT).write_bytes(self.input)
        # evidence of another input, in the file and in the manifest with its digest
        for found in (self.evidence_of(T.input_json(validation(RELEVANT))),
                      {**self.evidence, "prepared": "0" * 64}):
            (design / D.STUDY_EVIDENCE).write_bytes(DP.canonical(found) + b"\n")
            wrong = json.loads(self.final)
            wrong["after the screen"]["calibration"] = found
            wrong[R.HANDED_OVER]["study evidence"] = DP.sha256(DP.canonical(found) + b"\n")
            with self.assertRaisesRegex(R.Refused, "the evidence of the design is of another input"):
                R.handed_over(DP.canonical(wrong) + b"\n", design, self.run_)
            with self.assertRaisesRegex(I.IntegrityError, "of the design is of another input"):
                I.check_handoff(wrong, design, self.run_)
        with self.assertRaisesRegex(R.Refused, "not that of the commit it names"), \
                mock.patch.object(R, "tree_of", lambda commit: "b" * 40):
            R.designed(self.manifest, self.design, self.input, evidence)

    def test_the_commands(self) -> None:
        """`study-input` and `design` from committed files under the approval for validation. They
        open no set, need no token, solve nothing and write one file."""
        design, evidence = self.screen(), DP.canonical(self.evidence) + b"\n"
        (design / D.STUDY_INPUT).unlink()
        approval, out = self.here / "approved.json", self.here / "out"
        common = ["--design", str(design), "--run", str(self.run_), "--out", str(out)]
        first = ["study-input", *common, "--policies", str(self.here)]
        second = ["design", *common]

        def never(*_: Any, **__: Any) -> Any:
            raise AssertionError("it opens a set, runs or solves something")
        said: List[Json] = []
        with contextlib.ExitStack() as stack:
            for target, name in ((D, "_seed"), (D, "run_episode"), (R, "solve_batch"),
                                 (R, "permit"), (T, "power_study"), (T, "outer_draw")):
                if hasattr(target, name):
                    stack.enter_context(mock.patch.object(target, name, never))
            stack.enter_context(mock.patch.object(R, "APPROVED", approval))
            verified = stack.enter_context(mock.patch.object(I, "verify"))
            stack.enter_context(mock.patch("builtins.print", lambda text: said.append(
                json.loads(text))))
            for argv in (first, second):
                with self.assertRaisesRegex(R.Refused, "no approval"):
                    R.main(argv)
            approval.write_bytes(DP.canonical({"format": R.APPROVED_FORMAT,
                                               D.VALIDATION: "0" * 64}) + b"\n")
            with self.assertRaisesRegex(R.Refused, "another manifest"):
                R.main(first)
            approval.write_bytes(DP.canonical({"format": R.APPROVED_FORMAT,
                                               D.VALIDATION: self.digest}) + b"\n")
            with mock.patch.object(R, "committed", side_effect=R.Refused("it is not committed")):
                for argv in (first, second):
                    with self.assertRaisesRegex(R.Refused, "not committed"):
                        R.main(argv)
            self.assertFalse(out.exists())
            verified.side_effect = I.IntegrityError("the run is another one")
            with self.assertRaisesRegex(I.IntegrityError, "another one"):
                R.main(first)
            self.assertFalse(out.exists())
            verified.side_effect = None

            def reset(made: Json) -> None:
                """An evaluation of S1 whose resets all failed, with the attempts as they were."""
                e = next(r for r in made["unit_arms.jsonl"] if r["arm"] == "S1")["evaluations"][1]
                e["tally"] = lined(["f0.0.0"] * 500, *(stopped(
                    1_000 + i, began=False, primitive=0, hidden=True, **{"class": "B"})
                    for i in range(500)))
            wrong = write_run(self.here / "all reset", self.benchmark, self.digest, reset)
            with self.assertRaisesRegex(R.Refused, "attempts, and its line has 0"):
                R.main([*first[:4], str(wrong), *first[5:]])
            self.assertFalse(out.exists())
            with mock.patch.object(I, "check_study_input", side_effect=I.IntegrityError("no")), \
                    self.assertRaises(I.IntegrityError):
                R.main(first)
            self.assertFalse(out.exists())
            R.main(first)
            verified.assert_called_with(self.run_, benchmark=D.MANIFEST, policies=self.here)
            self.assertEqual((out / D.STUDY_INPUT).read_bytes(), self.input)
            with self.assertRaisesRegex(FileNotFoundError, D.STUDY_INPUT):
                R.main(second)
            (design / D.STUDY_INPUT).write_bytes(self.input)
            for more, what in (({}, "no study input is approved"),
                               ({"study": self.digest}, "another study input is approved"),
                               ({"study": DP.sha256(self.input)}, None)):
                approval.write_bytes(DP.canonical({
                    "format": R.APPROVED_FORMAT, D.VALIDATION: self.digest, **more}) + b"\n")
                if what is not None:
                    with self.assertRaisesRegex(R.Refused, what):
                        R.main(second)
            with self.assertRaisesRegex(FileNotFoundError, D.STUDY_EVIDENCE):
                R.main(second)
            (design / D.STUDY_EVIDENCE).write_bytes(evidence)
            first_again, second_again = self.regenerated(design)
            whole = first_again.read_bytes(), second_again.read_bytes()
            for path in (first_again, second_again):            # both have to be there and to agree
                path.unlink()
                with self.assertRaisesRegex(FileNotFoundError, path.name):
                    R.main(second)
                for wrong, what in (
                        ({**self.evidence, "processor-hours": 9.9, "secondary": []},
                         "differ at 1 places, the first of them 'secondary'"),
                        (self.evidence, "no later pass of the same account")):
                    path.write_bytes(DP.canonical(wrong) + b"\n")
                    with self.assertRaisesRegex(I.IntegrityError, f"{path.name} .*{what}"):
                        R.main(second)
                first_again.write_bytes(whole[0])
                second_again.write_bytes(whole[1])
            second_again.write_bytes(whole[0])
            with self.assertRaisesRegex(R.Refused, "one regeneration is there under two names"):
                R.main(second)
            second_again.write_bytes(whole[1])
            with mock.patch.object(I, "check_handoff", side_effect=I.IntegrityError("no")), \
                    self.assertRaises(I.IntegrityError):
                R.main(second)
            self.assertEqual([p.name for p in out.iterdir()], [D.STUDY_INPUT])
            # a manifest that is approved and that this code does not make
            other = self.here / "benchmark_other.json"
            other.write_bytes(DP.canonical({**self.benchmark, "more": 1}) + b"\n")
            approved = approval.read_bytes()
            approval.write_bytes(DP.canonical({"format": R.APPROVED_FORMAT, D.VALIDATION: DP.sha256(
                other.read_bytes())}) + b"\n")
            for argv in (first, second):
                with self.assertRaisesRegex(R.Refused, "not the one that this code makes"):
                    R.main([*argv, "--benchmark", str(other)])
            approval.write_bytes(approved)
            R.main(second)
            self.assertEqual((out / "benchmark_screened.json").read_bytes(), self.final)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["benchmark_screened.json", D.STUDY_INPUT])
        self.assertEqual(said[0]["study input"], DP.sha256(self.input))
        # the price of the study is told, from an account that nobody opened, and is in no file
        rate = T.rate_of(json.loads((T.RESULTS / "benchmark.json").read_bytes())["rows"])
        largest = {item: tuple(d) for item, d in self.evidence["designs"].items()}    # at 40 units
        self.assertEqual(said[0]["processor-hours of the study"], T.prices(
            rate, RELEVANT, lambda units: largest, 1.807))
        self.assertFalse(self.account.parent.exists())
        self.assertEqual(said[1]["manifest"], DP.sha256(self.final))
        for argv in (first, second):
            for more in (["--open", "validation"], ["--set", "validation"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    R.main([*argv, *more])

    def test_which_files_have_to_be_committed(self) -> None:
        """Of the run all its raw files, and in the folder of the screen what the step reads."""
        design, approval = self.screen(), self.here / "approved.json"
        evidence = DP.canonical(self.evidence) + b"\n"
        (design / D.STUDY_EVIDENCE).write_bytes(evidence)
        again = self.regenerated(design)
        approval.write_bytes(DP.canonical({
            "format": R.APPROVED_FORMAT, D.VALIDATION: self.digest,
            "study": DP.sha256(self.input), "study regenerations": {
                "input": DP.sha256(self.input), "evidence": DP.sha256(evidence),
                "passes": ["regeneration 2"]}}) + b"\n")
        asked: List[Path] = []
        rows, run = {design / name for name in D.SCREEN_FILES}, set(R.raw_files(self.run_))
        self.assertEqual({p.name.replace(".gz", "") for p in run}, {
            n for kind, files in I.MANIFESTS.items() for n in (*files, I.manifest_name(kind))})
        given, found = design / D.STUDY_INPUT, design / D.STUDY_EVIDENCE
        timing, code_ = T.RESULTS / "benchmark.json", {Path(str(m.__file__)) for m in (T, I)}
        argv = ["--design", str(design), "--run", str(self.run_), "--out", str(self.here / "out")]
        with mock.patch.object(R, "committed", asked.extend), mock.patch.object(I, "verify"), \
                mock.patch.object(R, "APPROVED", approval), mock.patch("builtins.print"), \
                mock.patch.object(R, "source_of", lambda _: asked.append(Path("the code"))), \
                mock.patch.object(T, "study", lambda *_: self.evidence):
            for step, due in (
                    (lambda: R.handed_over(self.final, design, self.run_),
                     {*rows, given, found, *run}),
                    (lambda: R.main(["study-input", *argv, "--policies", str(self.here)]),
                     {D.MANIFEST, approval, *rows, timing, *run}),
                    (lambda: R.main(["design", *argv]),
                     {D.MANIFEST, approval, *rows, given, found, *again, *run}),
                    (lambda: (again[1].unlink(), R.main([
                        "study-regeneration", "--pass", "2", *argv])),
                     {D.MANIFEST, approval, *rows, given, found, timing, *code_, Path("the code"),
                      *run})):
                asked.clear()
                step()
                self.assertEqual(set(asked), due)

    def test_the_command_of_the_study(self) -> None:
        """`study` on made-up files, with a study that does nothing in the place of the real one. It
        begins only under the approval that names this input, from committed files that give this
        input, with committed code; it uses the one account; and it writes the evidence once."""
        design, out, approval = self.screen(), self.here / "out", self.here / "approved.json"
        argv = ["study", "--design", str(design), "--run", str(self.run_), "--out", str(out),
                "--workers", "2"]
        said: List[Json] = []
        asked: List[Any] = []
        held: List[Path] = []

        def study(given: T.Validation, designs: T.Designs, account: T.Account, rate: T.Rate,
                  prepared: str, workers: int) -> Json:
            asked.append((T.input_json(given), designs(40), account.path, rate((30,) * 17, 9_999),
                          prepared, workers))
            return self.evidence

        def approve(**entries: str) -> None:
            approval.write_bytes(DP.canonical({"format": R.APPROVED_FORMAT, **entries}) + b"\n")
        digest = DP.sha256(self.input)
        with contextlib.ExitStack() as stack:
            for target, name, value in (
                    (R, "APPROVED", approval), (T, "study", study), (R, "committed", lambda paths: held.extend(paths)),
                    (R, "source_of", lambda patterns: held.append(Path("the code")))):
                stack.enter_context(mock.patch.object(target, name, value))
            stack.enter_context(mock.patch("builtins.print", lambda text: said.append(
                json.loads(text))))
            for entries, what in (({}, "no manifest is approved for validation"),
                                  ({D.VALIDATION: self.digest}, "no study input is approved"),
                                  ({D.VALIDATION: self.digest, "study": self.digest},
                                   "another study input is approved"),
                                  ({D.VALIDATION: digest, "study": digest}, "another manifest")):
                approve(**entries)
                with self.subTest(entries), self.assertRaisesRegex(R.Refused, what):
                    R.main(argv)
            approve(validation=self.digest, study=digest)
            with mock.patch.object(R, "committed", side_effect=R.Refused("it is not committed")), \
                    self.assertRaisesRegex(R.Refused, "not committed"):
                R.main(argv)
            with mock.patch.object(R, "source_of", side_effect=R.Refused("other code")), \
                    self.assertRaisesRegex(R.Refused, "other code"):
                R.main(argv)
            wrong = json.loads(self.input)                       # approved, and made by hand
            wrong["input"]["differences"][0][0] = "1/2"
            (design / D.STUDY_INPUT).write_bytes(DP.canonical(wrong) + b"\n")
            approve(validation=self.digest, study=DP.sha256((design / D.STUDY_INPUT).read_bytes()))
            with self.assertRaisesRegex(R.Refused, "not what the committed run and screen give"):
                R.main(argv)
            (design / D.STUDY_INPUT).write_bytes(self.input)
            approve(validation=self.digest, study=digest)
            with mock.patch.object(I, "check_study_input", side_effect=I.IntegrityError("no")), \
                    self.assertRaises(I.IntegrityError):
                R.main(argv)
            self.assertEqual((asked, out.exists()), ([], False))
            held.clear()
            R.main(argv)
            after = {r["start"]: r["stratum"] for r in self.rows}
            self.assertEqual(len(asked), 1)
            given, others, account, rate, prepared, workers = asked[0]
            self.assertEqual((given, account, prepared, workers), (
                json.loads(self.input)["input"], T.ACCOUNT, digest, 2))
            self.assertEqual({k: len(d) for k, d in others.items()},
                             {k: len(d) for k, d in self.evidence["designs"].items()})
            self.assertEqual(len(after), 64)
            self.assertGreater(rate, 0)
            self.assertEqual((out / D.STUDY_EVIDENCE).read_bytes(),
                             DP.canonical(self.evidence) + b"\n")
            self.assertLessEqual({"t15_stats.py", "t15_integrity.py", "the code",
                                  "benchmark.json", D.STUDY_INPUT, D.SCREEN_HEADER,
                                  D.SCREEN_ROWS, "unit_arms.jsonl.gz", "manifest_raw.json"},
                                 {p.name for p in held})
            with self.assertRaisesRegex(R.Refused, "the study is over"):
                R.main(argv)
            os.replace(out / D.STUDY_EVIDENCE, design / D.STUDY_EVIDENCE)     # committed already
            with self.assertRaisesRegex(R.Refused, "the study is over"):
                R.main(argv)
            (design / D.STUDY_EVIDENCE).unlink()
            with mock.patch.object(T, "study", lambda *_: {**self.evidence, "source": "0" * 64}), \
                    self.assertRaisesRegex(R.Refused, "the evidence of the design"):
                R.main(argv)
            self.assertEqual(list(out.iterdir()), [])
        self.assertEqual((said[0]["units of a start"], said[0]["confirmatory"],
                          said[0]["processor-hours"]), (40, True, self.evidence["processor-hours"]))
        self.assertFalse(D.PROTOCOL.joinpath("approved.json").exists())

    def test_the_approval_of_a_regeneration(self) -> None:
        """An entry beside that of the study: its input, the digest of the original evidence and
        some of the two passes, in their order. The entry of the study keeps its form and gives
        none."""
        path, one, two = self.here / "approved.json", "a" * 64, "b" * 64
        entry = {"input": one, "evidence": two, "passes": ["regeneration 1", "regeneration 2"]}
        both = {D.VALIDATION: two, "study": one}

        def approval(**entries: Any) -> Json:
            stated = {"format": R.APPROVED_FORMAT, **entries}
            path.write_bytes(DP.canonical(stated) + b"\n")
            return R.check_approved(path, "study", one)
        self.assertEqual(I.REGENERATIONS_APPROVED, "study regenerations")
        self.assertNotIn("study regenerations", approval(**both))
        for passes in (["regeneration 1"], ["regeneration 2"], entry["passes"]):
            good = {"study regenerations": {**entry, "passes": passes}}
            stated = approval(**both, **good)
            self.assertEqual({k: stated[k] for k in good}, good)
        form, order = "are not in their form", "each once and in this order"
        for wrong, what in (
                (None, form), ([], form), (one, form), ({}, form), ({**entry, "note": "x"}, form),
                ({k: v for k, v in entry.items() if k != "input"}, form),
                ({k: v for k, v in entry.items() if k != "evidence"}, form),
                ({k: v for k, v in entry.items() if k != "passes"}, form),
                ({**entry, "evidence": two[1:]}, form), ({**entry, "evidence": None}, form),
                ({**entry, "evidence": two.upper()}, form),
                ({**entry, "passes": []}, order),
                ({**entry, "passes": entry["passes"][::-1]}, order),
                ({**entry, "passes": ["regeneration 1"] * 2}, order),
                ({**entry, "passes": ["original"]}, order),
                ({**entry, "passes": ["original", "regeneration 1"]}, order),
                ({**entry, "passes": ["regeneration 3"]}, order),
                ({**entry, "passes": "regeneration 1"}, order), ({**entry, "passes": [1]}, order),
                ({**entry, "passes": 1}, order), ({**entry, "passes": None}, order),
                ({**entry, "passes": {"regeneration 1": 1}}, order),
                ({**entry, "input": two}, "whose input is not the approved one"),
                ({**entry, "input": None}, "whose input is not the approved one")):
            with self.subTest(str(wrong)[:90]), self.assertRaisesRegex(R.Refused, what):
                approval(**both, **{"study regenerations": wrong})
        with self.assertRaisesRegex(R.Refused, "whose input is not the approved one"):
            approval(**{D.VALIDATION: two, "study regenerations": entry})
        for name in ("study regeneration", "regeneration 1"):
            with self.assertRaisesRegex(R.Refused, f"not {R.APPROVED_FORMAT}"):
                approval(**both, **{name: entry})
        for form in ("maaos-t15-approved/0", None):
            with self.assertRaisesRegex(R.Refused, f"not {R.APPROVED_FORMAT}"):
                approval(**both, **{"format": form})

    @contextlib.contextmanager
    def commands(self, study: Optional[Callable[..., Json]], said: List[Json]) -> Iterator[None]:
        """The commands on made-up files, with this function in the place of the study."""
        with contextlib.ExitStack() as stack:
            for target, name, value in (
                    (R, "APPROVED", self.here / "approved.json"),
                    (R, "source_of", lambda patterns: source_now(patterns)),
                    *(((T, "study", study),) if study else ())):
                stack.enter_context(mock.patch.object(target, name, value))
            stack.enter_context(mock.patch("builtins.print", lambda text: said.append(
                json.loads(text))))
            yield

    def approve(self, evidence: Optional[bytes], passes: Sequence[int] = (1, 2), **more: Any
                ) -> None:
        """Validation, the study input, and these regenerations of this evidence."""
        entry = {} if evidence is None else {"study regenerations": {
            "input": DP.sha256(self.input), "evidence": DP.sha256(evidence),
            "passes": [f"regeneration {k}" for k in passes]}}
        (self.here / "approved.json").write_bytes(DP.canonical({
            "format": R.APPROVED_FORMAT, D.VALIDATION: self.digest, "study": DP.sha256(self.input),
            **entry, **more}) + b"\n")

    def test_the_command_of_a_regeneration(self) -> None:
        """`study-regeneration` on made-up files, with a study that does nothing in the place of the
        real one. What is missing or changed is refused before the study is called, and the account
        is not touched. Then each pass runs once, for itself, and writes two files of its own."""
        design, out = self.screen(), self.here / "out"
        evidence = DP.canonical(self.evidence) + b"\n"
        original = design / D.STUDY_EVIDENCE
        original.write_bytes(evidence)
        asked: List[Any] = []
        said: List[Json] = []

        def study(given: T.Validation, designs: T.Designs, account: T.Account, rate: T.Rate,
                  prepared: str, workers: int) -> Json:
            asked.append((T.input_json(given), account.which, account.path, prepared, workers))
            return {**self.evidence, "processor-hours": 7.64 + len(asked)}

        def argv(which: int, out: Path = out) -> List[str]:
            return ["study-regeneration", "--pass", str(which), "--design", str(design), "--run",
                    str(self.run_), "--out", str(out), "--workers", "2"]

        def refused(what: str, which: int = 1, error: Any = R.Refused) -> None:
            with self.subTest(what), self.assertRaisesRegex(error, what):
                R.main(argv(which))
            self.assertEqual((asked, self.account.parent.exists(), out.exists()),
                             ([], False, False))

        def not_there(name: str) -> Callable[[Iterable[Path]], None]:
            def committed(paths: Iterable[Path]) -> None:
                R.require(name not in [p.name for p in paths], f"{name} is not committed")
            return committed
        with self.commands(study, said):
            # the approval: none, none of a regeneration, of the other pass, of other evidence
            refused("no approval")
            self.approve(None)
            refused("no regeneration of the study is approved")
            self.approve(evidence, [2])
            refused("regeneration 1 of the study is not approved")
            self.approve(evidence, [1])
            refused("regeneration 2 of the study is not approved", 2)
            self.approve(evidence + b" ")
            refused("approved for other evidence of the original pass")
            self.approve(evidence, study="0" * 64)
            refused("whose input is not the approved one")
            # files and code that are not committed
            self.approve(evidence)
            for name in (D.STUDY_EVIDENCE, D.STUDY_INPUT, "t15_stats.py"):
                with mock.patch.object(R, "committed", not_there(name)):
                    refused(f"{name} is not committed")
            with mock.patch.object(R, "source_of", side_effect=R.Refused("other code")):
                refused("other code")
            # another procedure and other versions than those of the original pass
            with mock.patch.object(T, "source", lambda: "0" * 64):
                refused("evidence of another procedure than this one")
            for name in ("python", "numpy"):
                with mock.patch.object(T, "environment", lambda: {
                        **self.evidence["environment"], name: "9.9.9"}):
                    refused("the original pass was made with .*, and this is .*9.9.9")
            # an input that was changed by hand, under an approval of its own
            wrong = json.loads(self.input)
            wrong["input"]["differences"][0][0] = "1/2"
            (design / D.STUDY_INPUT).write_bytes(DP.canonical(wrong) + b"\n")
            refused("another study input is approved")
            digest = DP.sha256((design / D.STUDY_INPUT).read_bytes())
            self.approve(None, study=digest, **{"study regenerations": {
                "input": digest, "evidence": DP.sha256(evidence), "passes": ["regeneration 1"]}})
            refused("not what the committed run and screen give")
            (design / D.STUDY_INPUT).write_bytes(self.input)
            # original evidence that is approved and is not whole, or of another input
            for found, what in (
                    ({**self.evidence, "prepared": "0" * 64},
                     "of the original pass is of another input"),
                    ({**self.evidence, "processor-hours": 10.5}, "and the ceiling is 10"),
                    ({**self.evidence, "secondary": self.evidence["secondary"][1:]}, "rows for")):
                original.write_bytes(DP.canonical(found) + b"\n")
                self.approve(original.read_bytes())
                refused(what)
            original.write_bytes(evidence)
            self.approve(evidence)
            # a file of this pass that is there, in the folder of the committed files
            for name in ("study_evidence_regeneration_1.json",
                         "study_comparison_regeneration_1.json"):
                (design / name).write_bytes(b"{}")
                refused(f"{name} is there: this pass of the study is over")
                (design / name).unlink()

            R.main(argv(1))
            self.assertEqual(asked, [(json.loads(self.input)["input"], "regeneration 1",
                                      self.account, DP.sha256(self.input), 2)])
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            made = DP.canonical({**self.evidence, "processor-hours": 8.64}) + b"\n"
            self.assertEqual(set(first), {"study_evidence_regeneration_1.json",
                                          "study_comparison_regeneration_1.json"})
            self.assertEqual(first["study_evidence_regeneration_1.json"], made)
            told = json.loads(first["study_comparison_regeneration_1.json"])
            self.assertEqual(told, {
                "format": "maaos-t15-study-comparison/1", "pass": "regeneration 1",
                "original": DP.sha256(evidence), "regeneration": DP.sha256(made),
                "equal": dict.fromkeys(T.parts_of(self.evidence), True),
                "left out": ["processor-hours"]})
            for folder in (out, design):                 # it is over, also once it is committed
                if folder == design:
                    os.replace(out / "study_evidence_regeneration_1.json",
                               design / "study_evidence_regeneration_1.json")
                with self.assertRaisesRegex(R.Refused, "this pass of the study is over"):
                    R.main(argv(1, out if folder == out else self.here / "another"))
            self.assertEqual((len(asked), (self.here / "another").exists()), (1, False))
            R.main(argv(2))
            self.assertEqual([x[1] for x in asked], ["regeneration 1", "regeneration 2"])
            self.assertEqual((design / "study_evidence_regeneration_1.json").read_bytes(), made)
            self.assertEqual((out / "study_comparison_regeneration_1.json").read_bytes(),
                             first["study_comparison_regeneration_1.json"])
            self.assertEqual(original.read_bytes(), evidence)
        self.assertEqual([x["processor-hours"] for x in said], [8.64, 9.64])
        self.assertEqual(said[0]["evidence"], DP.sha256(made))
        for wrong_ in (["--pass", "3"], ["--pass", "0"], ["--pass", "original"], ["--pass"], []):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                R.parsed(["study-regeneration", "--out", "x", *wrong_])
        for more in (["--open", "validation"], ["--set", "validation"]):          # it opens no set
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                R.parsed(["study-regeneration", "--out", "x", "--pass", "1", *more])
        self.assertFalse(D.PROTOCOL.joinpath("approved.json").exists())

    def test_a_regeneration_that_differs(self) -> None:
        """One value of every part that is compared: both files are written and say it, the command
        fails, the manifest of the final run is not made from it, and it is not done again."""
        design = self.screen()
        evidence = DP.canonical(self.evidence) + b"\n"
        (design / D.STUDY_EVIDENCE).write_bytes(evidence)
        self.regenerated(design)[0].unlink()
        self.approve(evidence)
        again: Json = {}
        first, power = ("candidates", 0), ("candidates", 0, "power")
        parts = list(T.parts_of(self.evidence))
        cases: Sequence[Tuple[str, Tuple[Any, ...], Any]] = (
            ("the cells of stage 2", (*first, "cells", 4, "rejections", "upper"), 0),
            ("the kinds of the outer draws", (*power, "constructions", T.RULE, "draws"),
             {"x": 200}),
            ("the simulated rejections", (*power, "constructions", T.RULE, "rejections", 7), 399),
            ("the agreement with 9,999 resamples", (*power, "agreement", "differ"), 3),
            ("the selection of the design", (*power, "meets the power rule"), False),
            ("the designs of the secondary endpoints", ("designs", "5", 0), 10),
            ("the cells of the secondary endpoints", ("secondary", 0, "rejections"), {}),
            ("input", ("input", "largest"), "1"), ("prepared", ("prepared",), "0" * 64),
            ("source", ("source",), "0" * 64), ("environment", ("environment", "numpy"), "9.9"),
            ("format", ("format",), "maaos-t15-calibration/2"),
            ("all but what is left out", (*power, "constructions", T.RULE, "median"), "0"))
        self.assertEqual([part for part, *_ in cases], parts)
        with self.commands(lambda *_: again, []), mock.patch.object(          # read in other tests
                R, "study_input", lambda *_: self.input), mock.patch.object(I, "check_study_input"):
            for k, (part, path, value) in enumerate(cases):
                again = json.loads(DP.canonical({**self.evidence, "processor-hours": 9.0}))
                at = again
                for key in path[:-1]:
                    at = at[key]
                at[path[-1]] = value
                out = self.here / f"out {k}"
                argv = ["study-regeneration", "--pass", "1", "--design", str(design), "--run",
                        str(self.run_), "--out", str(out)]
                named = [p for p in parts if p in (part, parts[-1])]
                with self.subTest(part):
                    with self.assertRaisesRegex(
                            R.Refused, f"^regeneration 1 differs from the original pass in "
                                       f"{'; '.join(named)}$"):
                        R.main(argv)
                    written = out / "study_evidence_regeneration_1.json"
                    told = json.loads((out / "study_comparison_regeneration_1.json").read_bytes())
                    self.assertEqual(written.read_bytes(), DP.canonical(again) + b"\n")
                    self.assertEqual(told["equal"], {p: p not in named for p in parts})
                    self.assertEqual(told["regeneration"], DP.sha256(written.read_bytes()))
                    with self.assertRaisesRegex(R.Refused, "this pass of the study is over"):
                        R.main(argv)
                    os.replace(written, design / written.name)
                    with self.assertRaisesRegex(I.IntegrityError,
                                                f"{written.name} and .* differ at"):
                        R.main(["design", "--design", str(design), "--run", str(self.run_), "--out",
                                str(out)])
                    self.assertFalse((out / "benchmark_screened.json").exists())
                    (design / written.name).unlink()
        self.assertEqual((design / D.STUDY_EVIDENCE).read_bytes(), evidence)

    def test_the_three_passes_by_their_commands(self) -> None:
        """From the approved input to the manifest of the final run by the commands, with the study
        itself and one account; only the jobs are made up, here in the place of a worker. A
        regeneration that is cut goes on from its own work, in another folder of output too, and a
        breach in the second one ends the study."""
        design, out, clock = self.screen(), self.here / "out", [0.0]
        done: List[Any] = []
        cut: List[int] = []

        def job_is_done(job: Any, seconds: float = 1.0) -> None:
            if cut and len(done) == cut[0]:
                cut.pop()
                raise KeyboardInterrupt
            done.append(job)
            clock[0] += seconds

        def block(job: T.Job) -> "collections.Counter[str]":
            job_is_done(job)
            return collections.Counter({"replications": T.BLOCK})

        def draw(job: T.PowerJob) -> "collections.Counter[str]":
            job_is_done((job.name, job.draw))
            kind = T.kinds_of(job.given, job.plan, job.name)[job.draw]
            return collections.Counter({
                f"kind {kind}": 1, "checked": job.checked,
                "rejections": 0 if kind in (T.ALL_ZERO, T.INFEASIBLE) else job.samples})

        def command(name: str, *more: str, out: Path = out) -> None:
            R.main([name, "--design", str(design), "--run", str(self.run_), "--out", str(out),
                    *more])

        def hand_in(name: str) -> bytes:
            os.replace(out / name, design / name)
            return (design / name).read_bytes()
        said: List[Json] = []
        with self.commands(None, said), contextlib.ExitStack() as stack:
            for target, name, value in (
                    (T, "run_block", block), (T, "power_draw", draw),
                    (T, "consumed", lambda: clock[0]), (T.os, "fsync", lambda place: None),
                    (T.Account, "_watched", lambda account, what, work, jobs, count: [
                        work(job) for job in jobs])):
                stack.enter_context(mock.patch.object(target, name, value))
            self.approve(None)
            command("study")
            every, evidence = list(done), hand_in(D.STUDY_EVIDENCE)
            self.approve(evidence, [1])
            done.clear()
            cut.append(1_450)                               # in the middle of a batch
            with self.assertRaises(KeyboardInterrupt):
                command("study-regeneration", "--pass", "1")
            self.assertEqual(done, every[:1_450])
            again = list(done)
            with self.assertRaisesRegex(R.Refused, "regeneration 2 of the study is not approved"):
                command("study-regeneration", "--pass", "2")
            done.clear()
            command("study-regeneration", "--pass", "1", out=self.here / "another")
            batch = max(len(json.loads(p.read_bytes())["gave"]) for p in self.account.parent.rglob(
                "batches/*/*.json"))
            self.assertTrue(0 < len(again) + len(done) - len(every) <= batch)     # that was cut
            self.assertEqual(done, every[len(every) - len(done):])
            os.replace(self.here / "another" / "study_evidence_regeneration_1.json",
                       out / "study_evidence_regeneration_1.json")
            hand_in("study_evidence_regeneration_1.json")
            self.approve(evidence)
            done.clear()
            kept = {p: p.read_bytes() for p in self.account.parent.rglob("*")
                    if p.is_file() and p != self.account}
            ledger = self.account.read_bytes()
            command("study-regeneration", "--pass", "2")
            self.assertEqual(done, every)
            hand_in("study_evidence_regeneration_2.json")
            hours = [json.loads((design / name).read_bytes())["processor-hours"] for name in (
                D.STUDY_EVIDENCE, *(f"study_evidence_regeneration_{k}.json" for k in (1, 2)))]
            self.assertEqual(hours, sorted(set(hours)))
            self.assertAlmostEqual(hours[0], 1.807 + len(every) / 3600)
            self.assertAlmostEqual(hours[2] - hours[1], len(every) / 3600)
            self.assertEqual(T.Account().used(), hours[2])
            self.assertTrue(self.account.read_bytes().startswith(ledger))          # only added to
            self.assertEqual({p: p.read_bytes() for p in kept}, kept)
            self.assertEqual((design / D.STUDY_EVIDENCE).read_bytes(), evidence)
            command("design")
            final = json.loads((out / "benchmark_screened.json").read_bytes())
            self.assertEqual(final[R.HANDED_OVER]["study evidence"], DP.sha256(evidence))
            # the same three passes with a breach in the first regeneration
            (design / "study_evidence_regeneration_1.json").unlink()
            (design / "study_evidence_regeneration_2.json").unlink()
            with mock.patch.object(T, "ACCOUNT", self.here / "elsewhere" / "account.jsonl"):
                with mock.patch.object(T, "run_block", lambda job: (job_is_done(
                        job, 9 * 3600), collections.Counter({"replications": 100}))[1]), \
                        self.assertRaisesRegex(T.OverBudget, "the study is over"):
                    command("study-regeneration", "--pass", "1", out=self.here / "third")
                done.clear()
                for which in ("2", "1"):
                    with self.assertRaisesRegex(T.OverBudget, "the study is over"):
                        command("study-regeneration", "--pass", which, out=self.here / "third")
            self.assertEqual((done, (self.here / "third").exists()), ([], False))


class TestTheSource(unittest.TestCase):
    """The text of the code that made some evidence (A.11, 8), read by both readers."""

    def both(self, source: Json, patterns: Sequence[str] = D.SCREEN_CODE,
             stated: Optional[Json] = None) -> Json:
        mine = D.code_of_source(source, patterns)
        self.assertEqual(list(mine), list(patterns))
        said = I.check_source(source, patterns, mine if stated is None else stated)
        self.assertEqual(said["commit"], source["commit"])
        return mine

    def refused(self, source: Json, patterns: Sequence[str] = D.SCREEN_CODE,
                theirs: str = "source|tree|commit|code") -> None:
        """By both. The verifier is given the digests that the files have."""
        with self.assertRaisesRegex((ValueError, KeyError), "source|tree|''|'pomdp'"):
            D.code_of_source(source, patterns)
        digests = {p: DP.sha256(DP.canonical([
            [path, DP.sha256(source["files"][path].encode())] for path in sorted(
                source.get("files", {}), key=lambda path: path.split("/"))
            if D.in_code(path, [p])])) for p in patterns}
        with I.well_formed(), self.assertRaisesRegex(I.IntegrityError, theirs):
            with I.well_formed():
                I.check_source(source, patterns, digests)

    def test_the_lists_and_the_digests_of_the_files(self) -> None:
        self.assertEqual((D.SCREEN_CODE, D.RUN_CODE), (I.SCREEN_CODE, I.RUN_CODE))
        for patterns in (D.SCREEN_CODE, D.RUN_CODE):
            self.assertEqual(self.both(source_now(patterns), patterns),
                             {p: D.code_sha256(p) for p in patterns})
            self.assertTrue(all(any(D.fits(path.split("/"), p.split("/"))
                                    for path in files_of(patterns)) for p in patterns))

    def test_a_commit_of_this_repository(self) -> None:
        """The runner takes the trees of the commit that is checked out, and both readers find the
        same tree again. A tree that is not committed gives a snapshot of no commit, and for a
        registered set none at all."""
        head = R.git("rev-parse", "HEAD").decode().strip()
        texts = {path: R.git("show", f"{head}:{path}").decode() for path in R.git(
            "ls-tree", "-r", "--name-only", head).decode().splitlines()
            if D.in_code(path, D.SCREEN_CODE)}
        self.assertEqual(set(texts) - set(files_of(D.SCREEN_CODE)), set())
        with tempfile.TemporaryDirectory() as place:
            for path, text in texts.items():
                there = Path(place) / path
                there.parent.mkdir(parents=True, exist_ok=True)
                there.write_text(text, encoding="utf-8")
            here, real, tree = D.ROOT, R.git, R.tree_of(head)

            def git(*words: str) -> bytes:
                with mock.patch.object(D, "ROOT", here):
                    return real(*words)
            with mock.patch.object(D, "ROOT", Path(place)), mock.patch.object(R, "git", git), \
                    mock.patch.object(R, "tree_of", lambda _: tree):
                source = R.source_of(D.SCREEN_CODE)
                (Path(place) / "pomdp" / "session.py").write_text("changed")
                with self.assertRaisesRegex(R.Refused, "not committed as it is"):
                    R.source_of(D.SCREEN_CODE)
                other = R.source_of(D.SCREEN_CODE, False)
        self.assertEqual((source["commit"], source["files"]), (head, texts))
        self.both(source)
        self.assertTrue(I.check_source(source, D.SCREEN_CODE, D.code_of_source(
            source, D.SCREEN_CODE))["at hand"])
        self.assertTrue(R.in_history(source))
        self.assertEqual((other["commit"], other["tree"], other["trees"]), (None, None, {}))
        self.both(other)
        # no name, address or message of anybody is in it
        self.assertEqual(set(source), {"format", "commit", "tree", "trees", "files"})
        self.assertNotIn(R.git("log", "-1", "--format=%ae", head).decode().strip(),
                         json.dumps(source))

    def test_a_commit_that_is_not_there(self) -> None:
        """After a squash, or in a shallow clone: the reader says that the commit was not at hand. A
        commit that is there and has another tree is refused."""
        source = source_now()
        self.assertEqual(I.check_source(source, D.SCREEN_CODE, code()),
                         {"commit": COMMIT, "at hand": False})
        self.assertFalse(R.in_history(source))
        head = R.git("rev-parse", "HEAD").decode().strip()
        wrong = {**source, "commit": head}
        with self.assertRaisesRegex(I.IntegrityError, "not that of the commit it names"):
            I.check_source(wrong, D.SCREEN_CODE, code())
        with self.assertRaisesRegex(R.Refused, "not that of the commit it names"):
            R.in_history(wrong)
        for name in ("HEAD", "", head[:8], head.upper()):
            with self.assertRaisesRegex(R.Refused, "names no commit"):
                R.tree_of(name)
            with self.assertRaisesRegex(I.IntegrityError, "names no commit"):
                I.git_tree(name)

    def test_a_source_that_is_not_whole(self) -> None:
        """A changed text, a file too few or too many, a tree of another content, one that is left
        out or added, and the same of a commit that has more files of the patterns."""
        files, patterns = files_of(D.SCREEN_CODE), D.SCREEN_CODE
        more = ("README.md", "tests/other.py", "docs/a/b.md", "pomdp/x.txt",
                "domains/box_push/environment.py", "shared/contracts/a.txt")
        good = snapshot(files, patterns=patterns, more=more)
        self.assertEqual(self.both(good), code())
        docs = snapshot(files, patterns=("docs/*",), more=more)["trees"]["docs"]

        def changed(change: Callable[[Json], None]) -> Json:
            made = copy.deepcopy(good)
            change(made)
            return made
        for name, change in {
                "a text": lambda s: s["files"].update({"pomdp/session.py": "x"}),
                "a file less": lambda s: s["files"].pop("pomdp/session.py"),
                "a file more": lambda s: s["files"].update({"pomdp/more.py": "x"}),
                "a file of no pattern": lambda s: s["files"].update({"README.md": "another file"}),
                "a blob": lambda s: s["trees"]["pomdp"][0].__setitem__(2, "0" * 40),
                "a tree less": lambda s: s["trees"].pop("pomdp"),
                "a tree more": lambda s: s["trees"].update({"docs": []}),
                "a tree more, as it is": lambda s: s["trees"].update({"docs": docs}),
                "a folder less, with its files": lambda s: (s["trees"].pop("pomdp"), s.update(
                    files={k: x for k, x in s["files"].items() if not k.startswith("pomdp/")})),
                "the root less": lambda s: s["trees"].pop(""),
                "a row less": lambda s: s["trees"]["pomdp"].pop(),
                "another root": lambda s: s.update(tree="0" * 40),
                "no trees": lambda s: s.update(trees={}),
                "a commit without its tree": lambda s: s.update(tree=None),
                "a tree without its commit": lambda s: s.update(commit=None),
                "another form": lambda s: s.update(format="maaos-t15-source/0"),
                "more": lambda s: s.update(more=1)}.items():
            with self.subTest(name):
                self.refused(changed(change), patterns)
        # of code that is not committed: the files alone, which are all of the code and no more
        loose = snapshot(files, None, patterns=patterns)
        self.assertEqual(self.both(loose), code())
        for name, fields in {
                "a file of no pattern": {"files": {**files, "README.md": "x"}},
                "a tree of no commit": {"tree": good["tree"]},
                "trees of no commit": {"trees": good["trees"]},
                "one tree of no commit": {"trees": {"docs": docs}}}.items():
            with self.subTest(loose=name):
                self.refused({**loose, **fields}, patterns)
        for path in ("pomdp", "shared", "tests", "", "pomdp/store.py/x"):     # no file of the code
            self.assertFalse(D.in_code(path, patterns), path)
        # a commit that has a file which its snapshot leaves out, with trees that are right
        for path in ("pomdp/more.py", "shared/deep/er/x.py", "domains/cooperative_grid_new_po/x.py",
                     "tests/t15_runs.py"):
            fewer = {p: text for p, text in files.items() if p != path}
            with self.subTest(path):
                self.refused(snapshot(fewer, more=(path,), patterns=patterns), patterns)
        # the digests of another code
        with self.assertRaisesRegex(I.IntegrityError, "not that of its source"):
            I.check_source(good, patterns, {**code(), "pomdp/*.py": "0" * 64})
        with self.assertRaisesRegex(I.IntegrityError, "not that of its source"):
            I.check_source(good, patterns, {p: x for p, x in code().items() if p != "app/*.py"})


if __name__ == "__main__":
    unittest.main()
