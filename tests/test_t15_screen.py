"""T15: the screen, the input of the study and the manifest after them (ADR T15, 15.3, 13.7 and
A.10, rows 4 to 8), against both readers.

Every episode here is made up: the attempts are written by hand and the policies are digests of
nothing. No seed of a set is drawn, no environment is built and nothing is solved. A case changes one
thing in the files of a screen and writes the digests again after it, so that the files agree with
each other, and asks the runner's reader (`tests.t15_data`) and the verifier (`tests.t15_integrity`)
apart.
"""
from __future__ import annotations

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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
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


#: A step after which three things are other than any model says: no two repairs explain it.
def beyond() -> Any:
    return ("step", initial_states()[0], "Goto(A,handle_left)", frozenset({
        ("open", ("door",)), ("wedged", ("door",)), ("at", ("B", "handle_right"))}),
        ("none", "none"))


@lru_cache(maxsize=None)
def refuting(name: str) -> Any:
    """A step of the true model that contradicts the start and that one repair or two explain."""
    m, start = true_model(), next(s for s in D.starts() if s.id == name)
    prediction, waiting = V.Prediction(start.document, {}), list(initial_states())
    seen = set(waiting)
    for pre in waiting:
        for action in m.g.actions:
            if not m.applicable(pre, action) or m.g.is_goal(pre):
                continue
            for label, _ in m.outcomes(pre, action):
                post = m.apply(pre, action, label)
                symbols = tuple(next(s for s, p in given if p) for given in m.symbols(action, post))
                record = ("step", pre, action.name, post, symbols)
                if prediction.impossible(record) and D.screen_repairs(start.document, D.rebuilt(
                        D.true_start().document, {("initial", initial_states()[0]): 1, record: 1})):
                    return record
                if post not in seen:
                    seen.add(post)
                    waiting.append(post)
    raise AssertionError(f"no step contradicts {name}")


@lru_cache(maxsize=None)
def deployed(document: bytes, extra: Tuple[Any, ...]) -> Json:
    """What the runner deploys on 500 episodes with these steps, by the functions of the runner."""
    m, a, b = true_model(), *initial_states()
    steps = tuple(Transition(pre, call, post, observation_text(m.visible(post), symbols, [
        c.name for c in m.channels])) for _, pre, call, post, symbols in extra)
    values = DP.fitted_values(json.loads(document), [
        Episode(s, steps if i == 0 else ()) for i, s in enumerate([a] * 250 + [b] * 250)])
    tables = DP.sha256(DP.solver_input(DP.deployment_tables(json.loads(document), values)))
    return {"values": [[v.name, str(v.value)] for v in values.parameters], "tables": tables,
            "policy": DP.sha256(b"a policy of " + tables.encode())}


def tally(episodes: int, *stops: Json, most: int = 9) -> Json:
    return {"episodes": episodes, "most": most, "stops": list(stops)}


def stopped(episode: int, **fields: Any) -> Json:
    return {"episode": episode, "end": L.FAULTED, "reason": "x", "primitive": 3, "limit": False,
            "hidden": False, "began": True, "class": L.CLASS_A, **fields}


def stream(start: D.Start, pairs: Pairs, extra: Tuple[Any, ...]) -> Json:
    """The evidence of one stream: 500 initial states, these steps, and 500 evaluation episodes of
    each model with these attempts, the rest of them alike."""
    records = {("initial", s): 250 for s in initial_states()}
    records.update((r, 1) for r in extra)
    traces = [pair for pair, n in pairs for _ in range(n)]
    traces += [("c*", "c*")] * (500 - len(traces))
    return {"records": V.ordered(records), **{side: {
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
             kind: Optional[str] = None) -> Json:
    """A stored row of a start: `kind` B or O puts one with an R2 component there by a step."""
    extra = () if kind is None else (refuting(start.id) if kind == D.B else beyond(),)
    streams = [stream(start, p, extra) for p in pairs]
    repairs = D.screen_repairs(start.document, D.rebuilt(D.true_start().document, {
        ("initial", s): 1 for s in initial_states()} | {r: 1 for r in extra}))
    made = D.Screened(
        start.id, start.stratum if start.stratum != D.WITH_R2 else D.O if repairs is None else D.B,
        tuple(map(gap_of, streams)),
        {"collection": [tally(500)] * 5, "evaluation": [tally(500)] * 10}, streams,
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


def put(folder: Path, rows: Sequence[Json], commit: str = COMMIT) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in D.screen_files(rows, commit).items():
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

    def checked(self, folder: Path, commit: Optional[Json] = None) -> List[Json]:
        with I.well_formed():
            return I.check_screen(self.benchmark, DP.sha256(self.manifest), folder, documents(),
                                  code=lambda name: code() if commit is None else commit)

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
        limits = tally(500, goal, most=200)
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
            ("one episode", to("Ac*", *first, "true", "traces", 499), "does not give",
             "does not give"),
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
            ("another count", both(to(251, *first, "records", 0, 1), to(249, *first, "records", 1, 1)),
             "other values", "other values"),
            ("an episode less in the records", to(249, *first, "records", 0, 1), "other episodes",
             "other episodes"),
            ("a count of zero", to(0, *first, "records", 0, 1), "not in their form", "its records"),
            ("a count that is true", to(True, *first, "records", 0, 1), "not in their form",
             "its records"),
            ("a record twice", to(lambda x: [[x[0][0], 125], [x[0][0], 125], x[1]], *first,
                                  "records"), "not in their form|other episodes", "its records"),
            ("the records in another order", to(lambda x: x[::-1], *first, "records"),
             "not in their form", "in another order"),
            ("more steps than the budget has", to(lambda x: [*x, [
                ["step", *x[0][0][1:], "Goto(A,goal)", x[0][0][1], ["ok", "none"]], 25_001]],
                *first, "records"), "not in their form", "more steps"),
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
                  ("a number of episodes that is none", tally(500.0), "other episodes"),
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
                  ("more steps than the most", tally(500, stopped(3, primitive=10)), "stop of"),
                  ("a limit that is none", tally(500, stopped(3, limit=True)), "stop of"),
                  ("no start in class A", tally(500, stopped(3, began=False)), "stop of"),
                  ("an end that is none", tally(500, stopped(
                      3, end="banana", limit=True, primitive=200, **{"class": None}), most=200),
                   "stop of"),
                  ("a reason that is no text", tally(500, stopped(3, reason=None)), "form"),
                  ("another field", {**tally(500), "more": 1}, "other fields"))),
            ("an episode without a start, and its record", to(tally(500, stopped(
                3, began=False, primitive=0, hidden=True, **{"class": "B"})), e, "tally",
                "collection", 0), "other episodes", "other episodes"),
            ("a goal that the attempts do not reach", both(
                to(limits, e, "tally", "evaluation", 0), to("", *first, "true", "traces", 3)),
             "another end", "another end"),
            ("attempts before a start", to(tally(500, stopped(
                3, began=False, primitive=0, hidden=True, **{"class": "B"})), e, "tally",
                "evaluation", 0), "another end", "another end"),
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
            I.check_screen(benchmark, digest, folder, texts, code=lambda _: code())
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
        steps = (("step", a, "Goto(A,handle_left)", at, none),
                 ("step", a, "Inspect(A,door)", a, ("none", "shows_jam")),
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
            rows[3].update(stratum=stratum, repairs=repairs, streams=streams,
                           gaps=[str(gap_of(streams[0]))] * 5)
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
            rows[3].update(stratum=stratum, repairs=repairs, streams=streams,
                           gaps=[str(gap_of(streams[0]))] * 5)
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
                ("code", {**header["code"], "pomdp/*.py": zero}, "another code", "other code"),
                ("more", 1, "header", "header")):
            with self.subTest(field):
                changed({**header, field: value}, mine, theirs)
        for field in set(header) - {"commit"}:
            with self.subTest(less=field):
                changed({k: v for k, v in header.items() if k != field}, "", "")
        path.write_bytes(DP.canonical(header))                      # no end of the line
        self.refused(self.root, "header", "form")
        path.write_bytes(DP.canonical(header) + b"\n")
        self.checked(self.root)
        with self.assertRaisesRegex(I.IntegrityError, "other code than that of the commit"):
            self.checked(self.root, {**code(), "pomdp/*.py": zero})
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
                                  documents(), policies, code=lambda _: code())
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
                step = refuting(start.id)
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


def write_run(folder: Path, benchmark: Json, digest: str, change: Callable[[Json], None]) -> Path:
    """The files of a validation run, with the rows of S1 and P that the study reads. `change` works
    on them before the manifests are written."""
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
                    "tables_sha256": named[0], "policy_sha256": named[1]}})
            arms.append({"unit": u, "arm": arm, "looks": [
                {"end": 480, "sequence": last - 1}, {"end": 640, "sequence": last}],
                "evaluations": [
                    {"end": 320, "sequence": 1, "first": 500, "traces": ["c*"] * 100,
                     "tables": "", "policy": ""},
                    {"end": 640, "sequence": last, "first": 1_000, "tables": named[0],
                     "policy": named[1], "traces": [p[i] for p in pairs]}]})
    made = {"protocol.json": {"format": V.RAW_FORMAT, "set": "validation", "benchmark": digest,
                              "units": units},
            "texts.jsonl": [{"digest": d, "text": text} for d, text in documents().items()],
            "unit_arms.jsonl": arms, "deployments.jsonl": chains}
    change(made)
    folder.mkdir(parents=True)
    for files in I.MANIFESTS.values():
        for name in files:
            lines = name.endswith("l")
            V.write_json(folder / f"{name}.gz", made.get(name, [] if lines else {}), lines)
    for kind in I.MANIFESTS:
        I.seal(folder, kind)
    return folder


class TestHandoff(unittest.TestCase):
    """From the validation run and the screen to the input of the study and to the manifest of the
    final run. Nothing of it runs a study, and no file of a run exists: all of it is made up."""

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
        for there in (mock.patch.object(R, "code_of", lambda commit: code()),
                      mock.patch.object(R, "committed", lambda paths: None)):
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

    def screen(self, rows: Optional[Sequence[Json]] = None, name: str = "design") -> Path:
        folder = put(self.here / name, self.rows if rows is None else rows)
        (folder / D.STUDY_INPUT).write_bytes(self.input)
        return folder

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
            rows = I.check_study_input(stated, self.benchmark, self.run_, self.design,
                                       code=lambda _: code())
        self.assertEqual(len(rows), 64)

    def test_a_floor_that_is_not_positive(self) -> None:
        """P never reaches the goal: every floor is below 0, and it is handed over as it is."""
        def change(made: Json) -> None:
            for r in made["unit_arms.jsonl"]:
                if r["arm"] == "P":
                    r["evaluations"][1]["traces"] = [""] * 500 if r["unit"] % 2 else ["a" * 50] * 500
        run = write_run(self.here / "run", self.benchmark, self.digest, change)
        stated = json.loads(R.study_input(self.manifest, run, self.design))
        self.assertTrue(all(F(x) < 0 for x in stated["input"]["floors"]))
        with I.well_formed():
            I.check_study_input(stated, self.benchmark, run, self.design, code=lambda _: code())

    def test_a_validation_run_that_is_not_the_one(self) -> None:
        """Every fault of the run is refused by the command and, whatever input is stated, by the
        verifier. `unit` is of the first planning-relevant start of E."""
        start = json.loads(self.input)["starts"][0]
        unit, other = start["S1"][2]["unit"], start["S1"][3]["unit"]

        def row(made: Json, arm: str, u: int = unit) -> Json:
            return next(r for r in made["unit_arms.jsonl"] if (r["unit"], r["arm"]) == (u, arm))

        def horizon(arm: str, **fields: Any) -> Callable[[Json], None]:
            return lambda made: row(made, arm)["evaluations"][1].update(fields)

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
        for name, change, mine, theirs in (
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
                ("the attempts as one text", horizon("S1", traces="c" * 500), "other evaluation",
                 "seeds"),
                ("another number of the last look", lambda made: row(made, "S1")["looks"][-1].update(
                    sequence=4), "at the horizon", "at the horizon"),
                ("another number of the evaluation", horizon("S1", sequence=4), "at the horizon",
                 "at the horizon"),
                ("a last look before the horizon", lambda made: row(made, "S1")["looks"][-1].update(
                    end=480), "at the horizon", "at the horizon"),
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
                ("a run that ended early", lambda made: row(made, "S1")["looks"].pop(),
                 "not one evaluation|at the horizon", "at the horizon")):
            with self.subTest(name):
                run = write_run(self.here / name, self.benchmark, self.digest, change)
                with self.assertRaisesRegex(R.Refused, mine):
                    R.study_input(self.manifest, run, self.design)
                with self.assertRaisesRegex(I.IntegrityError, theirs):
                    I.check_study_input(json.loads(self.input), self.benchmark, run, self.design,
                                        code=lambda _: code())
        # whole runs, which this input is not of: a trace is another, or two streams change places
        def swap(made: Json) -> None:
            a, b = (row(made, "S1", u)["evaluations"][1] for u in (unit, other))
            a["traces"], b["traces"] = b["traces"], a["traces"]
        for name, change in (("another trace", lambda made: row(made, "S1")["evaluations"][1][
                "traces"].__setitem__(0, "aac*")), ("two streams", swap)):
            run = write_run(self.here / name, self.benchmark, self.digest, change)
            made = R.study_input(self.manifest, run, self.design)
            self.assertNotEqual(json.loads(made)["input"], json.loads(self.input)["input"])
            with self.assertRaisesRegex(I.IntegrityError, "'input' is not what"):
                I.check_study_input(json.loads(self.input) | {"run": json.loads(made)["run"], "starts":
                                                              json.loads(made)["starts"]},
                                    self.benchmark, run, self.design, code=lambda _: code())
        path = next((self.here / name).glob("unit_arms*"))
        path.write_bytes(path.read_bytes() + b" ")                   # not the file of its manifest
        with self.assertRaisesRegex(I.IntegrityError, "not the file of the manifest"):
            I.check_study_input(json.loads(self.input), self.benchmark, self.here / name, self.design,
                                code=lambda _: code())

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
                I.check_study_input(wrong, self.benchmark, self.run_, self.design,
                                    code=lambda _: code())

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
        I.check_handoff(final, self.design, self.run_, code=lambda _: code())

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
            I.check_study_input(json.loads(self.input), self.benchmark, run, self.design,
                                code=lambda _: code())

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
                    I.check_handoff(wrong, self.design, self.run_, code=lambda _: code())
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
                I.check_handoff(wrong, design, self.run_, code=lambda _: code())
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
                I.check_handoff(wrong, design, self.run_, code=lambda _: code())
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
            I.check_handoff(json.loads(whole), design, self.run_, code=lambda _: code())
        # the input of the run, written in another form, with its digests
        given = json.dumps(json.loads(self.input), indent=1).encode()
        found = {**self.evidence, "prepared": DP.sha256(given)}
        (design / D.STUDY_INPUT).write_bytes(given)
        (design / D.STUDY_EVIDENCE).write_bytes(DP.canonical(found) + b"\n")
        whole = R.designed(self.manifest, design, given, DP.canonical(found) + b"\n")
        with self.assertRaisesRegex(R.Refused, "the study input is not what the validation run"):
            R.handed_over(whole, design, self.run_)
        with self.assertRaisesRegex(I.IntegrityError, "another screen, another study input"):
            I.check_handoff(json.loads(whole), design, self.run_, code=lambda _: code())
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
                I.check_handoff(wrong, design, self.run_, code=lambda _: code())
        with self.assertRaisesRegex(R.Refused, "other code than that of the commit"), \
                mock.patch.object(R, "code_of", lambda commit: {}):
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
            stack.enter_context(mock.patch.object(I, "code_of", lambda commit: code()))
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
        approval.write_bytes(DP.canonical({
            "format": R.APPROVED_FORMAT, D.VALIDATION: self.digest,
            "study": DP.sha256(self.input)}) + b"\n")
        asked: List[Path] = []
        rows, run = {design / D.SCREEN_HEADER, design / D.SCREEN_ROWS}, set(R.raw_files(self.run_))
        self.assertEqual({p.name.replace(".gz", "") for p in run}, {
            n for kind, files in I.MANIFESTS.items() for n in (*files, I.manifest_name(kind))})
        given, found = design / D.STUDY_INPUT, design / D.STUDY_EVIDENCE
        argv = ["--design", str(design), "--run", str(self.run_), "--out", str(self.here / "out")]
        with mock.patch.object(R, "committed", asked.extend), mock.patch.object(I, "verify"), \
                mock.patch.object(R, "APPROVED", approval), mock.patch("builtins.print"), \
                mock.patch.object(I, "code_of", lambda commit: code()):
            for step, due in (
                    (lambda: R.handed_over(self.final, design, self.run_),
                     {*rows, given, found, *run}),
                    (lambda: R.main(["study-input", *argv, "--policies", str(self.here)]),
                     {D.MANIFEST, approval, *rows, *run}),
                    (lambda: R.main(["design", *argv]), {D.MANIFEST, approval, *rows, given, found, *run})):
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
                    (R, "APPROVED", approval), (I, "code_of", lambda commit: code()),
                    (T, "study", study), (R, "committed", lambda paths: held.extend(paths)),
                    (R, "commit_of_code", lambda: held.append(Path("the code")))):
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
            with mock.patch.object(R, "commit_of_code", side_effect=R.Refused("other code")), \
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


class TestTheCodeOfACommit(unittest.TestCase):

    def test_both_readers_give_the_digests_of_the_files(self) -> None:
        """On a commit of this repository: the digests of the two are the same, and those of the
        working tree when the files of the pattern are as they are committed."""
        commit = R.git("rev-parse", "HEAD").decode().strip()
        mine, theirs = R.code_of(commit), I.code_of(commit)
        self.assertEqual(mine, theirs)
        self.assertEqual(tuple(mine), tuple(D.SCREEN_CODE))
        self.assertEqual(tuple(D.SCREEN_CODE), I.SCREEN_CODE)
        changed = R.git("status", "--porcelain").decode()
        same = [f for f in D.SCREEN_CODE if f.split("*")[0].split("/")[0] not in changed]
        self.assertGreater(len(same), 3)
        now = D.screen_code()
        self.assertEqual([mine[f] for f in same], [now[f] for f in same])
        for name in ("HEAD", "0" * 40, "", commit[:8], commit.upper()):
            with self.assertRaises(R.Refused):
                R.code_of(name)
            with self.assertRaises(I.IntegrityError):
                I.code_of(name)
        with mock.patch.object(D, "screen_code", lambda *folder: mine if folder else theirs):
            self.assertEqual(R.commit_of_code(), commit)
        with mock.patch.object(D, "screen_code", lambda *folder: mine if folder else {}), \
                self.assertRaisesRegex(R.Refused, "the code of the harness is not committed"):
            R.commit_of_code()


if __name__ == "__main__":
    unittest.main()
