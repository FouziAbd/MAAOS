"""T15 S8: `tests.t15_data`, the benchmark (ADR T15, decision 15; subtask S8, criteria 1 to 4 and 7
to 9).

Development data, toy documents and the arithmetic of the layout only. `setUpModule` puts a guard
under the whole module: a closed seed, a closed generated model or an environment on a closed seed
raises `Fired`, whichever way it is asked for (`TestTheGuard`). `MAAOS_T15_FULL=1` adds the search
of a start through the whole pool.
"""
from __future__ import annotations

import ast
import bisect
import collections
import contextlib
import copy
import dataclasses
import hashlib
import io
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from unittest import mock

from functional_layer.custom_env.cooperative_grid.grid_env import CooperativeGridEnv
from pomdp import admissible as M
from pomdp import deployment as DP
from pomdp import patch as P
from pomdp import score as S
from pomdp.fit import Episode, Transition
from pomdp.generation import accept, check_document, interface_of
from tests import t12_corpus as C
from tests import t15_data as D
from tests import t15_loop as L
from tests import t15_stats as T
from tests.t13_data import SetClosed
from tests.t13_eval import compare_families
from tests.t13_injections import elements, removals
from tests.t8_data import SETUPS
from tests.test_t15_integrity import refusals
from tests.test_t15_screen import beyond, idle, lined, made_row, stopped
from tests.test_t13_score import FIRM, LIT, SOFT, atom, lit, one, press, toy

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T15_FULL") == "1"
OFFLINE = ("START", "P", "S0", "S1", "S1h", "T")
LIVE = ("L", "H0", "H1")
CONTRAST = ("P-nx", "S1-nx")


# ── the guard ───────────────────────────────────────────────────────────────────────────────
class Fired(AssertionError):
    """Something of a closed set was about to be used; `value` is the seed or the model."""

    def __init__(self, value: int) -> None:
        super().__init__(f"closed: {value}")
        self.value = value


def closed_seed(seed: int) -> bool:
    """In a block of validation or of Final A, the explorer's offset included."""
    return seed < 200_000_000 and 30_000_000 <= seed % 100_000_000 < 80_000_000


def closed_model(index: int) -> bool:
    return 500 <= index < 540 or 600 <= index < 700


def refusing(function: Callable[..., Any], reads: Callable[..., int],
             closed: Callable[[int], bool], after: bool = False) -> Callable[..., Any]:
    """The function, refusing what is closed: before it runs, or on what it gives."""
    def guarded(*given: Any, **named: Any) -> Any:
        if after:
            found = function(*given, **named)
            if closed(reads(*given, **named)):
                raise Fired(found)
            return found
        value = reads(*given, **named)
        if closed(value):
            raise Fired(value)
        return function(*given, **named)
    return guarded


def bounded(search: Callable[..., Any], pool: Callable[..., Any]) -> Callable[..., Any]:
    """The search, refusing the whole pool on the real clock: no start needs it, and one whose
    direct witness broke would take the registered 600 s, start after start."""
    def guarded(true: Json, start: Json, **named: Any) -> Any:
        clock, moves = named.get("clock", time.monotonic), named.get("moves", pool)
        if clock is time.monotonic and moves is pool:
            raise AssertionError("a direct witness failed: the search over the whole pool")
        return search(true, start, **named)
    return guarded


def setUpModule() -> None:
    def put(target: Any, name: str, reads: Callable[..., int], closed: Callable[[int], bool],
            after: bool = False) -> None:
        patched = mock.patch.object(target, name, refusing(getattr(target, name), reads, closed,
                                                           after))
        patched.start()
        unittest.addModuleCleanup(patched.stop)
    seeds = D._seed
    put(D, "_seed", lambda *given: seeds(*given), closed_seed, after=True)
    put(D, "generated_seed", lambda index, k, allow=None: index, closed_model, after=True)
    put(D, "generated_document", lambda index, beyond=False: index, closed_model)
    for module in (D, L):
        put(module, "run_episode", lambda *given, **named: named["seed"], closed_seed)
    for setup in SETUPS.values():
        put(setup.package, "make_environment", lambda *given, **named: named["seed"], closed_seed)
    if not FULL:
        patched = mock.patch.object(D, "search", bounded(D.search, D.moves))
        patched.start()
        unittest.addModuleCleanup(patched.stop)


#: Every function that gives a seed or a datum of a closed set, with one of each set.
CLOSED: Dict[str, Tuple[Tuple[str, Callable[[Optional[str]], Any]], ...]] = {
    "validation": (
        ("learning", lambda t: D.learning_seed("validation", 1, 2, t)),
        ("explorer", lambda t: D.exploration_seed("validation", 1, 2, t)),
        ("evaluation", lambda t: D.evaluation_seed("validation", 1, 2, t)),
        ("screen", lambda t: D.screen_seed("validation", 1, 2, 3, t)),
        ("sampler", lambda t: D.generated_seed(500, 1, t)),
        ("model", lambda t: D.generated_model(539, t)),
        ("episodes", lambda t: D.generated_episodes(520, 0, 1, t))),
    "final": (
        ("learning", lambda t: D.learning_seed("final", 1, 2, t)),
        ("explorer", lambda t: D.exploration_seed("final", 1, 2, t)),
        ("evaluation", lambda t: D.evaluation_seed("final", 1, 2, t)),
        ("held-out", lambda t: D.held_out_seed("final", 1, 2, t)),
        ("sampler", lambda t: D.generated_seed(600, 1, t)),
        ("model", lambda t: D.generated_model(699, t)),
        ("episodes", lambda t: D.generated_episodes(650, 0, 1, t)))}
#: The seeds those calls stand for, from the numbers of 15.5.
MEANT = {("validation", "learning"): 30_010_002, ("validation", "evaluation"): 36_002_002,
         ("validation", "screen"): 38_007_003, ("final", "learning"): 40_010_002,
         ("final", "evaluation"): 60_002_002, ("final", "held-out"): 70_001_002}


class TestTheGuard(unittest.TestCase):

    def test_every_closed_function_needs_the_token_of_its_set(self) -> None:
        for name, listed in CLOSED.items():
            other = "final" if name == "validation" else "validation"
            for what, call in listed:
                for token in (None, other, "development", "", "final_b"):
                    with self.subTest(set=name, what=what, token=token), \
                            self.assertRaises(SetClosed):
                        call(token)

    def test_the_guard_fires_behind_the_token(self) -> None:
        """The positive control: with its token a call gets through to the seed that 15.5 gives,
        and there the guard of this module stops it."""
        for name, listed in CLOSED.items():
            for what, call in listed:
                with self.subTest(set=name, what=what), self.assertRaises(Fired) as caught:
                    call(name)
                if (name, what) in MEANT:
                    self.assertEqual(caught.exception.value, MEANT[name, what])

    def test_the_guard_fires_at_an_episode_and_at_an_environment(self) -> None:
        setup, start = SETUPS["jam"], D.jam_starts()[0]
        for seed in (30_000_000, 36_000_000, 38_000_500, 40_000_000, 60_000_000, 70_000_000,
                     130_000_000, 170_000_499):
            with self.assertRaises(Fired):
                D.collect_screen(setup, start, [seed])
            for package in (SETUPS["wedge"].package, setup.package):
                with self.assertRaises(Fired):
                    package.make_environment(seed=seed)
        self.assertEqual(len(D.collect_screen(setup, start, [20_000_000]).episodes), 1)

    def test_an_unknown_set_is_no_set(self) -> None:
        for call in (lambda: D.learning_seed("final_b", 0, 0, "final_b"),
                     lambda: D.check_open("Final", "Final"),
                     lambda: D.generated_model(540), lambda: D.generated_model(700, "final"),
                     lambda: D.generated_seed(40, 0)):
            with self.assertRaises(ValueError):
                call()


# ── 1. the populations (criterion 1) ────────────────────────────────────────────────────────
def draw(names: Iterable[str], stratum: str, count: int) -> List[str]:
    """The registered draw, written again."""
    seed = int.from_bytes(hashlib.sha256(b"t15|doubles|" + stratum.encode()).digest()[:8], "big")
    return random.Random(seed).sample(sorted(names), count)


class TestPopulations(unittest.TestCase):

    def test_the_counts_of_the_adr(self) -> None:
        kept, refused = removals(C.base_document("wedge"), "wedge")
        self.assertEqual((len(kept), refused), (33, ()))
        found = collections.Counter((r.rule, r.changing, r.known) for r in kept)
        self.assertEqual(found, {("R1", True, False): 4, ("R2", True, False): 8,
                                 ("R3", True, False): 6, ("R1", True, True): 7,
                                 ("R2", True, True): 2, ("R3", True, True): 2,
                                 ("R1", False, False): 2, ("R2", False, False): 2})
        changing = [r.id for r in kept if r.changing]
        self.assertEqual(len(list(itertools.combinations(changing, 2))), 406)
        self.assertEqual(len(D.pairs()), 153)
        self.assertEqual([len(D.pairs_of(x)) for x in ("E", "mixed")], [45, 108])

    def test_the_starts_are_the_removals_of_the_rule(self) -> None:
        kept, _ = removals(C.base_document("wedge"), "wedge")
        self.assertEqual([s.id for s in D.null_starts()],
                         ["true"] + [r.id for r in kept if not r.changing])
        self.assertEqual([s.id for s in D.singles()],
                         [r.id for r in kept if r.changing and not r.known])
        self.assertEqual([s.id for s in D.regression()], [r.id for r in kept if r.known])
        by_id = {r.id: r for r in kept}
        for s in D.null_starts()[1:] + D.singles() + D.regression():
            self.assertEqual(s.document, DP.written_form(by_id[s.id].document), s.id)
            self.assertEqual((s.rules, s.removals), ((by_id[s.id].rule,), (s.id,)))
        self.assertEqual(D.null_starts()[0].document, C.base_document("wedge"))
        self.assertEqual([s.id for s in D.starts()], [s.id for s in (
            *D.null_starts(), *D.singles(), *D.doubles(), *D.regression())])
        self.assertEqual([len(D.starts()), len({s.id for s in D.starts()}),
                          len({s.sha256 for s in D.starts()})], [64, 64, 64])

    def test_the_doubles_are_the_seeded_draw(self) -> None:
        names = sorted(s.id for s in D.singles())
        pairs = [f"{a} & {b}" for a, b in itertools.combinations(names, 2)]
        without = [p for p in pairs if "R2:" not in p]
        expected = {*draw(without, "E", 20), *draw(set(pairs) - set(without), "mixed", 10)}
        self.assertEqual({s.id for s in D.doubles()}, expected)
        self.assertEqual(len(D.doubles()), 30)
        self.assertEqual([s.with_r2 for s in D.doubles()], [False] * 20 + [True] * 10)

    def test_a_pair_is_two_removals_in_either_order(self) -> None:
        true = C.base_document("wedge")
        gone = {r.id: r.element for r in removals(true, "wedge")[0]}
        for s in D.pairs():
            a, b = s.removals
            self.assertEqual(s.document, D.removed("wedge", (b, a)), s.id)
            self.assertEqual(elements(true) - elements(s.document), {gone[a], gone[b]}, s.id)
            self.assertLessEqual(elements(s.document), elements(true))

    def test_every_start_passes_the_document_check_and_has_its_meaning(self) -> None:
        true = C.base_document("wedge")
        interface = interface_of(*accept(true, P.LOAD_STAMP))
        for s in D.starts() + D.pairs():
            self.assertEqual(check_document(s.document, interface), [], s.id)
        for s in D.starts():
            self.assertEqual(compare_families(true, s.document).family, s.group == "null", s.id)

    def test_a_document_that_the_check_refuses_is_no_start(self) -> None:
        with mock.patch.object(D, "check_document", return_value=["a problem"]), \
                self.assertRaisesRegex(ValueError, "a problem"):
            D.removed("wedge", [s.id for s in D.singles()[:2]])
        with self.assertRaises(ValueError):
            D.pairs_of("R2")

    def test_the_strata_before_the_witnesses_and_the_gated_starts(self) -> None:
        by = {s.id: s for s in D.starts()}
        self.assertEqual(collections.Counter(s.stratum for s in by.values()),
                         {"null": 5, "E": 30, "R2": 18, "regression": 11})
        for s in by.values():
            self.assertEqual(s.with_r2, "R2:" in s.id)
            self.assertEqual(s.gated, s not in D.regression())
            if s.stratum in ("E", "R2"):
                self.assertEqual(s.stratum == "R2", "R2:" in s.id)

    def test_the_development_starts_are_those_of_jam(self) -> None:
        found = D.jam_starts()
        self.assertEqual((len(found), found[0].id, {s.domain for s in found}),
                         (29, "true", {"jam"}))
        self.assertEqual([s.id for s in found[1:]],
                         [r.id for r in removals(C.base_document("jam"), "jam")[0]])


# ── 2. the witnesses (criterion 2) ──────────────────────────────────────────────────────────
def start_of(name: str) -> D.Start:
    return next(s for s in D.starts() + D.pairs() if s.id == name)


AGENT, PLACE = "R1:Goto/outcome:agent=A", "R3:Goto:arrived:+:at(agent,place)"
PAIR = "R1:Goto/outcome:agent=A & R1:Goto/outcome:at(B,handle_left)"
MIXED = "R1:Goto/outcome:agent=A & R3:Goto:arrived:+:at(agent,place)"
Moves = Callable[[P.Lineage], Iterator[Any]]


def only(*kinds: type, names: Sequence[str] = ("",)) -> Moves:
    """The moves of one operation of these kinds, in whose text one of `names` occurs."""
    def moves(lineage: P.Lineage) -> Iterator[Any]:
        for patch in D.moves(lineage):
            if len(patch) == 1 and isinstance(patch[0], kinds) and any(
                    x in str(patch[0]) for x in names):
                yield patch
    return moves


def ticking(at: Optional[int]) -> Callable[[], float]:
    """A clock that passes the registered limit at its call number `at`; None: never."""
    calls = itertools.count()
    return lambda: 0.0 if at is None or next(calls) < at else 600.001


class TestWitnesses(unittest.TestCase):

    def test_every_start_without_an_r2_component_has_one(self) -> None:
        """All 10 singles and all 45 pairs, replayed here on the lineage of the start: `apply`
        takes every step, the table admits it, the pair goes back over the first removal alone,
        and the result has the meaning of the true document."""
        true, by = C.base_document("wedge"), {w.start: w for w in D.witnesses()}
        starts = [s for s in D.singles() + D.pairs() if "R2:" not in s.id]
        self.assertEqual(list(by), [s.id for s in starts])
        self.assertEqual(len(starts), 55)
        for s in starts:
            w = by[s.id]
            self.assertEqual((w.disposition, w.reason), ("passed", ""), s.id)
            self.assertEqual(len(w.steps), len(s.removals))
            lineage = P.open_lineage(s.document)
            for step, name in zip(w.steps, reversed(s.removals)):
                self.assertEqual([type(op) for op in step],
                                 [P.NarrowCase if name.startswith("R1") else P.AddEffect])
                self.assertIsNotNone(getattr(step[0], "at"))
                self.assertNotIsInstance(M.admit(lineage, step), M.Refusal)
                lineage = P.commit(lineage, P.apply(lineage, step), P.PatchStamp("0", "test"))
                if step is not w.steps[-1]:
                    self.assertEqual(lineage.document(), start_of(s.removals[0]).document)
            self.assertTrue(compare_families(true, lineage.document()).family, s.id)

    def test_the_table_and_the_comparison_decide(self) -> None:
        start, true = start_of(PAIR), D.true_start().document
        with mock.patch.object(D, "admit", wraps=D.admit) as table, \
                mock.patch.object(D, "compare_families", wraps=D.compare_families) as compared:
            self.assertEqual(D.direct_witness(start)[1], "")
        self.assertEqual((table.call_count, compared.call_count), (2, 1))
        self.assertEqual(compared.call_args.args[0], true)
        refusal = M.Refusal(M.RESTRICTION, 0, "not here")
        with mock.patch.object(D, "admit", return_value=refusal):
            self.assertIn("restriction: not here", D.direct_witness(start)[1])
        unequal = compare_families(true, start.document)
        with mock.patch.object(D, "compare_families", return_value=unequal):
            self.assertIn("not equal in meaning", D.direct_witness(start)[1])

    def test_the_inverse_of_a_precondition_is_refused_by_the_table(self) -> None:
        for s in D.singles():
            if s.with_r2:
                steps, reason = D.direct_witness(s)
                self.assertIsInstance(steps[0][0], P.AddPrecondition)
                self.assertIn("restriction", reason)

    def test_an_altered_witness_does_not_pass(self) -> None:
        """Another operation, position, case, sign or literal, a step less, more or in another
        order."""
        narrow, = D.direct_witness(start_of(AGENT))[0]
        put, = D.direct_witness(start_of(PLACE))[0]
        one_, two = D.direct_witness(start_of(PAIR))[0]
        case = P.open_lineage(start_of(AGENT).document).ids("Goto/outcome")
        n, e = narrow[0], put[0]
        assert isinstance(n, P.NarrowCase) and isinstance(e, P.AddEffect)
        narrowed: Dict[str, Json] = {
            "position": {"at": 1}, "the end": {"at": None}, "case": {"case": case[1]},
            "literal": {"atom": P.atom_from_json({"equals": ["agent", "B"]})}}
        added: Dict[str, Json] = {
            "position": {"at": 0}, "sign": {"positive": False}, "outcome": {"outcome": "refused"},
            "literal": {"literal": dataclasses.replace(e.literal, args=("agent", "goal"))}}
        self.assertEqual(D.replay(start_of(AGENT), [narrow]), "")
        self.assertEqual(D.replay(start_of(PLACE), [put]), "")
        for name, change in narrowed.items():
            self.assertNotEqual(D.replay(start_of(AGENT), [(dataclasses.replace(n, **change),)]),
                                "", name)
        for name, change in added.items():
            self.assertNotEqual(D.replay(start_of(PLACE), [(dataclasses.replace(e, **change),)]),
                                "", name)
        split = P.SplitCase("Goto/outcome", case[0], n.atom, P.Deterministic("refused"))
        self.assertNotEqual(D.replay(start_of(AGENT), [(split,)]), "")
        self.assertEqual(D.replay(start_of(PAIR), [one_, two]), "")
        for steps in ([], [one_], [two, one_], [one_, one_], [one_, two, two]):
            self.assertNotEqual(D.replay(start_of(PAIR), steps), "", steps)
        self.assertNotEqual(D.replay(start_of(PLACE), [narrow]), "")

    def test_an_atom_of_two_cases_or_a_case_that_is_gone_has_no_direct_inverse(self) -> None:
        for name, says in (("R1:Goto/outcome:at(agent,goal)", "in 2 cases"),
                           ("R1:CooperateOpen/outcome:jammed(door)", "1 of 2 cases are left")):
            self.assertIn(says, D.direct_witness(start_of(name))[1])

    def test_a_failed_witness_that_the_search_replaces(self) -> None:
        """Found by search: at one step, and at two when one is not enough."""
        true = C.base_document("wedge")
        with mock.patch.object(D, "inverse", side_effect=D.NoInverse("broken here")):
            w = D.witness(start_of(AGENT), moves=only(P.NarrowCase))
            pair = D.witness(start_of(MIXED), moves=only(
                P.NarrowCase, P.AddEffect, names=("constant='A'", "'agent', 'place'")))
        self.assertEqual((w.disposition, len(w.steps)), ("found by search", 1))
        self.assertIn("broken here", w.reason)
        self.assertEqual((pair.disposition, len(pair.steps)), ("found by search", 2))
        for found in (w, pair):
            lineage = P.open_lineage(start_of(found.start).document)
            for step in found.steps:
                self.assertNotIsInstance(M.admit(lineage, step), M.Refusal)
                lineage = P.commit(lineage, P.apply(lineage, step), P.PatchStamp("0", "test"))
            self.assertTrue(compare_families(true, lineage.document()).family)

    def test_the_search_goes_two_steps_deep_and_no_deeper(self) -> None:
        """Three effects that no other effect replaces: two are found again, three are not."""
        names = ("R3:Goto:arrived:+:at(agent,place)", "R3:CooperateOpen:opened:+:open(door)",
                 "R3:ClearJam:freed:-:jammed(door)")
        wanted = {str(getattr(D.direct_witness(start_of(x))[0][0][0], "literal")) for x in names}

        def moves(lineage: P.Lineage) -> Iterator[Any]:
            return (p for p in only(P.AddEffect)(lineage) if str(p[0].literal) in wanted
                    and p[0].outcome in ("arrived", "opened", "freed"))
        true = C.base_document("wedge")
        found, steps = D.search(true, D.removed("wedge", names[:2]), moves=moves)
        self.assertEqual((found, len(steps)), ("found by search", 2))
        self.assertEqual(D.search(true, D.removed("wedge", names), moves=moves),
                         ("not expressible", ()))

    def test_a_restoring_patch_that_the_table_refuses_is_not_found(self) -> None:
        """The search asks the table: the removed precondition, offered as a move, is refused."""
        start = next(s for s in D.singles() if s.with_r2)
        steps, _ = D.direct_witness(start)
        applied = P.apply(P.open_lineage(start.document), steps[0])
        self.assertTrue(compare_families(C.base_document("wedge"), applied.document()).family)
        self.assertEqual(D.witness(start, moves=lambda _: [steps[0]]).disposition,
                         "not expressible")

    def test_a_search_that_ends_without_one_and_a_search_that_is_ended(self) -> None:
        """The whole pool of a small document whose start lost a precondition: the search that
        completes says not expressible. Ended by the clock at any of its calls it says unverified;
        at the limit itself it goes on."""
        start = DP.written_form(toy([([], one("up"))], prior="p", parameters={"p": ("1", "1")}))
        true = copy.deepcopy(start)
        true["domain"]["skills"][0]["negative_preconditions"] = [lit("lit", "x")]
        self.assertEqual(D.search(true, start, clock=ticking(None)), ("not expressible", ()))
        few = list(itertools.islice(D.moves(P.open_lineage(start)), 3))
        with mock.patch.object(D, "admit", wraps=D.admit) as asked:
            D.search(true, start, clock=ticking(None), moves=lambda _: few)
        self.assertGreater(asked.call_count, 6)          # the second step as well as the first
        clock = mock.Mock(return_value=0.0)
        self.assertEqual(D.search(true, start, clock=clock, moves=lambda _: few)[0],
                         "not expressible")
        for at in range(1, clock.call_count):
            self.assertEqual(D.search(true, start, clock=ticking(at), moves=lambda _: few),
                             ("unverified", ()), at)
        self.assertEqual(D.search(true, start, clock=ticking(clock.call_count),
                                  moves=lambda _: few)[0], "not expressible")
        times = iter([0.0] + [600.0] * 100)
        self.assertEqual(D.search(true, start, clock=lambda: next(times), moves=lambda _: few)[0],
                         "not expressible")

    def test_a_timeout_of_a_start_is_unverified(self) -> None:
        start = next(s for s in D.singles() if s.with_r2)
        self.assertEqual((D.SEARCH_SECONDS, D.SEARCH_DEPTH), (600, 2))
        w = D.witness(start, clock=ticking(5),
                      moves=lambda lineage: itertools.islice(D.moves(lineage), 10))
        self.assertEqual((w.disposition, w.steps), ("unverified", ()))
        self.assertIn("restriction", w.reason)
        self.assertEqual(D.witness(start, moves=lambda _: ()).disposition, "not expressible")

    @unittest.skipIf(FULL, "MAAOS_T15_FULL=1")
    def test_a_direct_witness_that_broke_fails_at_once(self) -> None:
        with mock.patch.object(D, "inverse", side_effect=D.NoInverse("broken here")), \
                self.assertRaisesRegex(AssertionError, "the whole pool"):
            D.witness(start_of(AGENT))

    def test_what_a_disposition_does_to_the_stratum(self) -> None:
        names = [s.id for s in D.starts() if s.stratum == "E"][:4]
        changed = dict(zip(names, ("passed", "found by search", "not expressible", "unverified")))
        listed = tuple(dataclasses.replace(w, disposition=changed.get(w.start, w.disposition))
                       for w in D.witnesses())
        self.assertEqual(collections.Counter(D.strata().values()),
                         {"null": 5, "E": 30, "R2": 18, "regression": 11})
        with mock.patch.object(D, "witnesses", return_value=listed):
            found = D.strata()
        self.assertEqual([found[x] for x in names], ["E", "E", "O", "unverified"])
        self.assertEqual(list(found), [s.id for s in D.starts()])

    @unittest.skipUnless(FULL, "MAAOS_T15_FULL=1")
    def test_the_search_over_the_whole_pool_of_a_start(self) -> None:
        for name in (AGENT, PLACE):
            found, steps = D.search(C.base_document("wedge"), start_of(name).document)
            self.assertEqual((found, len(steps)), ("found by search", 1))


# ── 3. the seeds (criterion 3) ──────────────────────────────────────────────────────────────
Block = Tuple[str, str, int, int]                    # the set, the use, the first and the last seed


def by_hand(final_units: int) -> List[Block]:
    """Every run of consecutive seeds, from the numbers of 15.5 and nothing of the module."""
    out: List[Block] = []

    def add(name: str, use: str, first: int, count: int, explored: bool = False) -> None:
        out.append((name, use, first, first + count - 1))
        if explored:
            out.append((name, use + ", explorer", 100_000_000 + first,
                        100_000_000 + first + count - 1))
    for name, units, learning, evaluation, held in (
            ("development", 500, 20_000_000, 26_000_000, 25_000_000),
            ("validation", 64 * 5, 30_000_000, 36_000_000, None),
            ("final", final_units, 40_000_000, 60_000_000, 70_000_000)):
        for u in range(units):
            add(name, "learning", learning + 10_000 * u, 640, True)
            add(name, "evaluation", evaluation + 2_000 * u, 600)
            add(name, "evaluation", evaluation + 2_000 * u + 1_000, 500)
            if held is not None:
                add(name, "held-out", held + 1_000 * u, 500, True)
    for name, base in (("development", 25_500_000), ("validation", 38_000_000)):
        for start, stream in itertools.product(range(64), range(5)):
            first = base + 1_000 * (5 * start + stream)
            add(name, "screen, collection", first, 500, True)
            add(name, "screen, evaluation", first + 500, 500)
    return out


def common(blocks: Iterable[Block]) -> List[Tuple[Block, Block]]:
    """The neighbours, by first seed, that share a seed; none when no two of all do."""
    ordered = sorted(blocks, key=lambda b: b[2:])
    return [(a, b) for a, b in zip(ordered, ordered[1:]) if b[2] <= a[3]]


def generated_by_hand() -> Dict[str, int]:
    """Every seed of a generated model, by its text."""
    texts = [f"t15|{name}|G{i}|{k}" for name, models, streams in (
        ("development", range(40), 10), ("validation", range(500, 540), 5),
        ("final_b", range(600, 700), 10)) for i in models for k in ("values", *range(streams))]
    return {t: int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big") for t in texts}


class TestSeeds(unittest.TestCase):

    def test_no_two_uses_share_a_seed_at_any_option(self) -> None:
        relevant = [s.id for s in D.expressible()]
        for count, streams in itertools.product(range(31), (10, 30, 40)):
            units = D.final_units(relevant[:count], streams)
            self.assertEqual([u.unit for u in units], list(range(663 + count * (streams - 10))))
            self.assertEqual(common(by_hand(len(units))), [], (count, streams))
        self.assertEqual(len(D.final_units(relevant, 40)), 1_563)

    def test_the_check_finds_a_common_seed(self) -> None:
        """The layout that 15.5 names, 1,000 seeds for a unit's 1,100 episodes, and a neighbour."""
        earlier = [("x", "evaluation", 60_000_000 + 1_000 * u, 60_001_099 + 1_000 * u)
                   for u in range(5)]
        self.assertEqual(len(common(earlier)), 4)
        self.assertEqual(len(common(by_hand(663) + [("x", "x", 40_000_639, 40_000_700)])), 1)
        self.assertEqual(common([("x", "x", 1, 2), ("x", "x", 3, 4)]), [])

    def test_the_layout_of_the_module_is_that_of_the_adr(self) -> None:
        for name, units in (("development", 500), ("validation", 320), ("final", 1_563)):
            expected: Dict[str, List[List[int]]] = {}
            for _, use, first, last in (b for b in by_hand(1_563) if b[0] == name):
                expected.setdefault(use, []).append([first, last])
            self.assertEqual(D.seed_ranges(name, units), expected)
        with self.assertRaises(ValueError):
            D.seed_ranges("final", 1_564)

    def test_the_seeds_of_the_generated_models(self) -> None:
        seeds = generated_by_hand()
        self.assertEqual(len(seeds), 40 * 11 + 40 * 6 + 100 * 11)
        self.assertEqual(len(set(seeds.values())), len(seeds))
        ordered = sorted((b[2], b[3]) for b in by_hand(1_563))
        for text, seed in seeds.items():
            at = bisect.bisect_right(ordered, (seed, 1 << 64)) - 1
            self.assertFalse(at >= 0 and ordered[at][0] <= seed <= ordered[at][1], text)
        for i, k in ((0, 0), (3, 2), (39, 9)):
            self.assertEqual(D.generated_seed(i, k), seeds[f"t15|development|G{i}|{k}"])
        self.assertEqual(D.seed_label(600, 3), "t15|final_b|G600|3")
        self.assertEqual(D.seed_label(500, "values"), "t15|validation|G500|values")

    def test_the_seed_functions_on_development(self) -> None:
        name = "development"
        self.assertEqual(D.learning_seed(name, 3, 639), 20_030_639)
        self.assertEqual(D.exploration_seed(name, 3, 639), 120_030_639)
        self.assertEqual(D.evaluation_seed(name, 3, 1_499), 26_007_499)
        self.assertEqual(D.held_out_seed(name, 3, 499), 25_003_499)
        self.assertEqual(D.screen_seed(name, 63, 4, 999), 25_819_999)

    def test_what_is_not_registered_is_refused(self) -> None:
        for call in (lambda: D.learning_seed("development", 0, 640),
                     lambda: D.learning_seed("development", 500, 0),
                     lambda: D.learning_seed("development", -1, 0),
                     lambda: D.learning_seed("development", 0, -1),
                     lambda: D.learning_seed("validation", 320, 0, "validation"),
                     lambda: D.learning_seed("final", 1_563, 0, "final"),
                     lambda: D.evaluation_seed("development", 0, 600),
                     lambda: D.evaluation_seed("development", 0, 999),
                     lambda: D.evaluation_seed("development", 0, 1_500),
                     lambda: D.held_out_seed("development", 0, 500),
                     lambda: D.held_out_seed("validation", 0, 0, "validation"),
                     lambda: D.screen_seed("development", 0, 5, 0),
                     lambda: D.screen_seed("development", 64, 0, 0),
                     lambda: D.screen_seed("development", 0, 0, 1_000),
                     lambda: D.screen_seed("final", 0, 0, 0, "final"),
                     lambda: D.generated_seed(0, 10),
                     lambda: D.generated_seed(500, 5, "validation")):
            with self.assertRaises(ValueError):
                call()

    def test_the_evaluation_episodes_of_a_look(self) -> None:
        self.assertEqual({end: (r[0], r[-1]) for end, r in D.EVALUATED.items()}, {
            10: (0, 99), 20: (100, 199), 40: (200, 299), 80: (300, 399), 160: (400, 499),
            320: (500, 599), 640: (1_000, 1_499)})

    def test_the_episode_runs_on_the_explorer_seed_of_the_layout(self) -> None:
        start = D.jam_starts()[0]
        here = D.in_force(start.document, DP.prior_values(start.document), solve)
        ran = D.run_episode(SETUPS["jam"], here, position=0, kind="exploration",
                            seed=D.learning_seed("development", 7, 5))
        self.assertEqual(ran.recorded.exploration_seed, D.exploration_seed("development", 7, 5))


# ── 4. the units and their arms (criterion 4) ───────────────────────────────────────────────
#: kind -> (starts, streams, the streams of a live arm: L and H0, H1; those of the contrast).
KINDS = {"null": (5, 40, 12, 40, 0), "E": (30, 10, 4, 4, 4), "R2 single": (8, 10, 4, 4, 0),
         "mixed double": (10, 5, 4, 4, 0), "regression": (11, 3, 0, 0, 0)}


def kind_of(name: str, known: Dict[str, Tuple[bool, bool]]) -> str:
    """From the identifier and T13's flags alone: whether a removal changes the meaning and is a
    known case."""
    if name == "true" or " & " not in name and not known[name][0]:
        return "null"
    if " & " not in name and known[name][1]:
        return "regression"
    if "R2:" not in name:
        return "E"
    return "mixed double" if " & " in name else "R2 single"


@lru_cache(maxsize=None)
def kinds() -> Dict[str, str]:
    known = {r.id: (r.changing, r.known) for r in removals(C.base_document("wedge"), "wedge")[0]}
    return {s.id: kind_of(s.id, known) for s in D.starts()}


def arms_by_hand(kind: str, stream: int) -> Tuple[str, ...]:
    _, _, live, h1, contrast = KINDS[kind]
    held = {*OFFLINE, *(("L", "H0") if stream < live else ()), *(("H1",) if stream < h1 else ()),
            *(CONTRAST if stream < contrast else ())}
    order = ("START", "P", "S0", "S1", "S1h", "L", "H0", "H1", "T", *CONTRAST)
    return tuple(a for a in order if a in held)


class TestUnits(unittest.TestCase):

    def test_every_kind_of_unit_has_its_arms(self) -> None:
        rows: Dict[str, Dict[str, List[int]]] = {}
        for u in D.final_units():
            kind = kinds()[u.start]
            self.assertEqual(u.arms, arms_by_hand(kind, u.stream), (u.start, u.stream))
            rows.setdefault(kind, {}).setdefault(u.start, []).append(u.stream)
        self.assertEqual(list(rows), list(KINDS))         # the order of the blocks
        for kind, (starts, streams, *_) in KINDS.items():
            self.assertEqual(len(rows[kind]), starts, kind)
            self.assertTrue(all(x == list(range(streams)) for x in rows[kind].values()), kind)

    def test_the_totals_of_the_adr(self) -> None:
        units = D.final_units()
        count = collections.Counter(a for u in units for a in u.arms)
        self.assertEqual(len(units), 663)
        self.assertEqual([u.unit for u in units], list(range(663)))
        self.assertEqual({a: count[a] for a in OFFLINE}, dict.fromkeys(OFFLINE, 663))
        self.assertEqual({a: count[a] for a in LIVE}, {"L": 252, "H0": 252, "H1": 392})
        self.assertEqual(sum(count[a] for a in LIVE), 896)
        self.assertEqual({a: count[a] for a in CONTRAST}, {"P-nx": 120, "S1-nx": 120})
        null = [u for u in units if kinds()[u.start] == "null"]
        self.assertEqual([sum(a in u.arms for u in null) for a in LIVE], [60, 60, 200])
        injected = {u.start for u in units if "H1" in u.arms} - {u.start for u in null}
        self.assertEqual(len(injected), 48)

    def test_the_options_of_the_workload_table(self) -> None:
        """Units and scheduled solves; the solves counted here as the ADR counts them."""
        relevant, base = [s.id for s in D.expressible()], D.final_units()
        for count, streams, units, solves in ((0, 10, 663, 26_581), (30, 10, 663, 26_581),
                                              (22, 30, 1_103, 38_901), (17, 40, 1_173, 40_861),
                                              (30, 30, 1_263, 43_381), (30, 40, 1_563, 51_781)):
            found = D.final_units(relevant[:count], streams)
            learning = sum(a not in ("START", "T") for u in found for a in u.arms)
            self.assertEqual((len(found), 64 + 1 + 7 * learning), (units, solves))
            self.assertEqual(D.scheduled_solves(found), solves)
            self.assertEqual(found[:663], base)
            self.assertEqual({u.arms for u in found[663:]}, {OFFLINE} if units > 663 else set())
            self.assertEqual([(u.start, u.stream) for u in found[663:]],
                             [(s, k) for s in relevant[:count] for k in range(10, streams)])

    def test_the_relevant_starts_are_starts_of_e_in_the_registered_order(self) -> None:
        names = [s.id for s in D.expressible()]
        self.assertEqual([kinds()[x] for x in names], ["E"] * 30)
        self.assertEqual(D.final_units([names[5], names[2]], 30),
                         D.final_units([names[2], names[5]], 30))
        other = next(x for x, kind in kinds().items() if kind == "R2 single")
        for relevant, streams in (([other], 30), (["true"], 30), (["no start"], 30),
                                  ([names[0], names[0]], 30), ([names[0]], 20), ([], 9)):
            with self.assertRaises(ValueError):
                D.final_units(relevant, streams)

    def test_the_units_of_validation(self) -> None:
        units = D.validation_units()
        self.assertEqual([u.unit for u in units], list(range(320)))
        self.assertEqual([(u.start, u.stream) for u in units],
                         [(s.id, k) for s in D.starts() for k in range(5)])
        self.assertEqual({u.arms for u in units}, {
            ("P", "S1", "S1h", "S0", "S0-100", "S0-1000", "S0-10000")})       # neither START nor T
        self.assertEqual(D.FACTORS, {"S0-100": 100, "S0-1000": 1_000, "S0-10000": 10_000})


# ── 5. the screen (criterion 7) ─────────────────────────────────────────────────────────────
def solve(tables: Any) -> Tuple[bytes, str]:
    return DP.qmdp_policy(tables), DP.TEST_QMDP


def evidence(*steps: Transition, initial: frozenset = FIRM) -> List[Episode]:
    return [Episode(initial, tuple(steps))]


def screened(name: str, count: int = 60, first: int = 0) -> Tuple[Episode, ...]:
    start = next(s for s in D.jam_starts() if s.id == name)
    return D.collect_screen(SETUPS["jam"], start, [D.screen_seed("development", 0, 0, i)
                                                   for i in range(first, first + count)]).episodes


def contradictions(document: Json, episodes: Sequence[Episode]) -> int:
    start = S.start_model(document)
    return S.score_document(start, S.Evidence(start, episodes), document).contradictions


class TestTheClassOfAStart(unittest.TestCase):

    def test_no_contradiction_one_repair_two_repairs_and_three(self) -> None:
        """Three contradicted sites, one repair each. With at most two repairs three are too
        many."""
        document = toy([([atom("soft", "x")], one("up")), ([], one("up"))], [([], one("lo"))],
                       prior="p", parameters={"p": ("1", "1")})
        fine = [press(FIRM, True), press(SOFT, True)]
        wrong = [press(FIRM, False), press(SOFT, False), press(FIRM, True, "hi")]
        for sites, expected in ((0, "B"), (1, "B"), (2, "B"), (3, "O")):
            for chosen in itertools.combinations(wrong, sites):
                steps = evidence(*fine, *chosen)
                self.assertEqual(contradictions(document, steps), sites)
                self.assertEqual(D.screen_class(document, steps), expected, chosen)
        self.assertEqual(D.screen_class(document, []), "B")

    def test_repairs_that_stage_f_would_not_take_first(self) -> None:
        """`up` lost its effect. A relaxation explains one record and goes first in stage F, and
        what is left then needs two more repairs; the effect, then the relaxation of the signal,
        leave nothing. The search finds that sequence."""
        document = toy([([], one("up"))], [([], one("lo"))], prior="p",
                       parameters={"p": ("1", "1")})
        up, down = document["domain"]["skills"][0]["outcomes"]
        down["effects"] = up["effects"] + [{"predicate": lit("soft", "x"), "positive": False}]
        up["effects"] = []
        both = SOFT | {LIT}
        steps = evidence(press(FIRM, True), *(
            Transition(SOFT, "Press(i)", both, f"lit(i) | signal={x}") for x in ("lo", "hi")))
        start = S.start_model(document)
        records, lineage = S.Evidence(start, steps), P.open_lineage(document)
        taken = []
        for _ in range(2):
            repair = M.forced_repair(start, records, lineage)
            assert repair is not None
            taken.append((repair.category, repair.after))
            lineage = P.commit(lineage, repair.applied, P.PatchStamp("0", "test"))
        self.assertEqual(taken, [("F1", 2), ("F2", 1)])
        self.assertEqual(D.screen_class(document, steps), "B")

    def test_what_no_repair_explains_is_outside_the_language(self) -> None:
        document = toy([([], one("up"))])
        self.assertEqual(D.screen_class(document, evidence(initial=frozenset({LIT}))), "O")
        self.assertEqual(D.screen_class(document, evidence(press(FIRM, True, "hi"))), "O")

    def test_a_repair_that_the_table_refuses_does_not_count(self) -> None:
        document = toy([([], one("up"))])
        steps = evidence(press(FIRM, False))
        self.assertEqual(D.screen_class(document, steps), "B")
        with mock.patch.object(D, "admit", return_value=M.Refusal(M.RESTRICTION, 0, "no")):
            self.assertEqual(D.screen_class(document, steps), "O")

    def test_a_development_start_on_which_the_order_of_stage_f_fails(self) -> None:
        """A Jam pair: the two repairs that stage F takes leave a contradiction, two others do
        not."""
        name = "R2:CooperateOpen:-:open(door) & R3:Enter:arrived:-:at(agent,*)"
        start = next(p for p in D.pairs("jam") if p.id == name)
        episodes = D.collect_screen(SETUPS["jam"], start, [
            D.screen_seed("development", 0, 0, i) for i in range(60)]).episodes
        model = S.start_model(start.document)
        records, lineage = S.Evidence(model, episodes), P.open_lineage(start.document)
        for _ in range(2):
            repair = M.forced_repair(model, records, lineage)
            if repair is None:
                break
            lineage = P.commit(lineage, repair.applied, P.PatchStamp("0", "test"))
        self.assertGreater(contradictions(lineage.document(), episodes), 0)
        self.assertEqual(D.screen_class(start.document, episodes), "B")

    def test_development_starts_of_every_kind(self) -> None:
        """Jam starts that lost a precondition, on their own evidence."""
        by = {s.id: s for s in D.jam_starts()}
        for name, wrong, expected in (("R2:Goto:+:handle(place)", True, "B"),
                                      ("R2:Enter:+:open(door)", True, "O"),
                                      ("R2:ClearJam:-:open(door)", True, "O"),
                                      ("R2:CooperateOpen:-:open(door)", False, "B")):
            episodes = screened(name)
            document = by[name].document
            self.assertEqual(contradictions(document, episodes) > 0, wrong, name)
            self.assertEqual(D.screen_class(document, episodes), expected, name)


class TestTheEpisodesThatDoNotEnd(unittest.TestCase):
    """A.8, 3: the backend's limit of 200 primitive steps. No development episode met it, so the
    tests lower it."""
    SEEDS = range(20_000_000, 20_000_012)

    def short(self, limit: int) -> Any:
        """Every environment that is made gets this limit."""
        real = CooperativeGridEnv.__init__

        def init(env: Any, *given: Any, **named: Any) -> None:
            real(env, *given, **{**named, "max_steps": limit})
        return mock.patch.object(CooperativeGridEnv, "__init__", init)

    def test_collection_and_evaluation_report_them(self) -> None:
        start = D.jam_starts()[0]
        whole = D.collect_screen(SETUPS["jam"], start, self.SEEDS)
        self.assertEqual((whole.ends.episodes, whole.ends.stops), (12, []))
        self.assertGreater(whole.ends.most, 12)
        with self.short(12), mock.patch.object(L, "BACKEND_STEPS", 12):
            cut = D.collect_screen(SETUPS["jam"], start, self.SEEDS)
            tallies: List[L.Tally] = []
            D.evaluator(SETUPS["jam"], self.SEEDS, solve, tallies)(
                start.document, DP.prior_values(start.document))
        for ends in (cut.ends, *tallies):
            self.assertEqual((ends.episodes, len(tallies)), (12, 1))
            self.assertTrue(ends.stops)
            for s in ends.stops:
                self.assertTrue(s["limit"] and s["primitive"] >= 12 and s["class"] in ("A", "B"))
                self.assertEqual(s["hidden"], s["class"] == "B")
        # each episode is a prefix of the whole one: nothing is made up after the stop
        for short, long in zip(cut.episodes, whole.episodes):
            self.assertEqual(short.transitions, long.transitions[:len(short.transitions)])

    def test_an_evaluation_that_is_told_in_two_ways(self) -> None:
        """The attempts by the record and by the trace of an episode are the same, or it is not
        evaluated."""
        start, real = D.jam_starts()[0], D.attempts_of
        with mock.patch.object(D, "attempts_of", lambda *given: real(*given)[1:]):
            with self.assertRaisesRegex(L.HarnessError, "episode 0: the record and the trace differ"):
                D.evaluator(SETUPS["jam"], self.SEEDS[:2], solve)(
                    start.document, DP.prior_values(start.document))

    def test_the_explorer_has_no_policy(self) -> None:
        """A.8, 11: no evidence names a policy, and no episode can ask the stand-in for a call."""
        start, seen = D.jam_starts()[0], []

        def run(setup: Any, here: Any, **named: Any) -> Any:
            seen.append((here, named["kind"]))
            return L.run_episode(setup, here, **named)
        with mock.patch.object(D, "run_episode", run):
            D.collect_screen(SETUPS["jam"], start, [20_000_000])
        (here, kind), = seen
        self.assertEqual((kind, here.policy_sha256), ("exploration", ""))
        self.assertIsInstance(here.policy, L.NoPolicy)
        with self.assertRaises(L.HarnessError):
            here.policy.best_action({})
        with self.assertRaises(L.HarnessError):
            L.run_episode(SETUPS["jam"], here, position=0, kind="greedy", seed=20_000_000)


class TestTheScreensEvidence(unittest.TestCase):

    def test_it_is_collected_under_the_gate_of_the_start(self) -> None:
        """A start without the precondition of `Goto` attempts it on places that have no handle;
        the true document does not. One episode per seed, in order."""
        def places(episodes: Iterable[Episode]) -> set:
            return {t.action.split(",")[1][:-1] for e in episodes for t in e.transitions
                    if t.action.startswith("Goto(")}
        handles = {"handle_left", "handle_right"}
        found = screened("R2:Goto:+:handle(place)")
        self.assertGreater(places(found), handles)
        self.assertEqual(places(screened("true")), handles)
        self.assertEqual(len(found), 60)
        self.assertEqual(screened("R2:Goto:+:handle(place)", 3, 20), found[20:23])

    def test_the_values_of_the_document_do_not_change_it(self) -> None:
        start = D.jam_starts()[0]
        other = DP.fitted_values(start.document, screened("true"))
        self.assertNotEqual(other.by_name(), DP.prior_values(start.document).by_name())
        with mock.patch.object(D, "prior_values", return_value=other):
            again = screened("true")
        self.assertEqual(again, screened("true"))

    def test_a_start_of_another_domain_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            D.collect_screen(SETUPS["wedge"], D.jam_starts()[0], [20_000_000])


def slow_return(document: Json, steps: Sequence[Any]) -> F:
    """The return rule of decision 11 written again for a door domain: forwards, each of the 50
    steps on its own."""
    problem = document["problem"]
    rewards, discount = problem["rewards"], F(problem["discount"])
    goal = {("at", ("A", "goal")), ("at", ("B", "goal"))}
    total = F(0)
    for i in range(50):
        if i < len(steps):
            s = steps[i]
            total += discount ** i * F(rewards["step"])
            if s.failure != "rejected_before_transition":
                total += discount ** i * F(rewards["skills"].get(s.call.split("(")[0], "0"))
                if goal <= s.post and not goal <= s.pre:
                    total += discount ** i * F(rewards["goal"])
                    return total
        else:
            total += discount ** i * F(rewards["step"])
    return total


class TestPlanningRelevance(unittest.TestCase):

    def test_both_structures_are_fitted_on_the_same_evidence(self) -> None:
        true, start = D.jam_starts()[0].document, D.jam_starts()[1].document
        episodes, asked = screened("true", 20), []

        def evaluate(document: Json, values: DP.Values) -> F:
            asked.append((document, values))
            return F(3) if document == true else F(1, 7)
        self.assertEqual(D.planning_gap(true, start, episodes, evaluate), F(20, 7))
        self.assertEqual(asked, [(d, DP.fitted_values(d, episodes)) for d in (true, start)])

    def test_the_gap_on_development_episodes(self) -> None:
        """The mean return over greedy episodes on the given seeds, recomputed step by step; the
        true document against itself has a gap of exactly 0."""
        name = "R1:CooperateOpen/outcome:jammed(door)"
        true = D.jam_starts()[0].document
        start = next(s for s in D.jam_starts() if s.id == name).document
        episodes = screened(name, 40)
        seeds = [D.screen_seed("development", 0, 0, i) for i in range(500, 530)]
        ran: List[Tuple[str, int, Any]] = []
        real = D.run_episode

        def run(*given: Any, **named: Any) -> Any:
            found = real(*given, **named)
            ran.append((named["kind"], named["seed"], found.recorded))
            return found
        with mock.patch.object(D, "run_episode", run):
            gap = D.planning_gap(true, start, episodes, D.evaluator(SETUPS["jam"], seeds, solve))
        self.assertEqual([x[:2] for x in ran], [("greedy", s) for s in seeds] * 2)
        returns = [slow_return(true, r.steps) for _, _, r in ran]
        self.assertTrue(all(r.end in ("goal_reached", "budget_exhausted", "halted_no_plan")
                            for _, _, r in ran))
        self.assertEqual(gap, (sum(returns[:30]) - sum(returns[30:])) / 30)
        self.assertNotEqual(gap, 0)
        self.assertEqual(D.planning_gap(true, true, episodes, D.evaluator(
            SETUPS["jam"], seeds[:5], solve)), 0)

    def test_the_threshold_is_exact(self) -> None:
        at, below = [F(1, 20)] * 5, [F(1, 20)] * 4 + [F(1, 20) - F(1, 10 ** 30)]
        self.assertTrue(D.planning_relevant(at))
        self.assertFalse(D.planning_relevant(below))
        self.assertTrue(D.planning_relevant([F(1), F(-3, 4), F(0), F(0), F(0)]))
        wrong: List[Any] = [at[:4], at + at[:1], [0.05] * 5, []]
        for gaps in wrong:
            with self.assertRaises(ValueError):
                D.planning_relevant(gaps)

    def test_the_five_values_are_kept(self) -> None:
        row = D.Screened("x", "B", (F(1, 3), F(0), F(-1, 10), F(1, 60), F(0)), {
            "collection": ({"episodes": 1},), "evaluation": []}, ({"records": []},), []).to_json()
        self.assertEqual(row, {"start": "x", "stratum": "B", "mean": "1/20", "relevant": True,
                               "gaps": ["1/3", "0", "-1/10", "1/60", "0"], "tally": {
                                   "collection": [{"episodes": 1}], "evaluation": []},
                               "streams": [{"records": []}], "repairs": []})
        self.assertIsNone(D.Screened("x", "E", (F(0),) * 5).to_json()["repairs"])

    def test_a_stored_row_is_whole_and_of_its_screen(self) -> None:
        """A.8, 9. Every field of the identity and of the row, changed alone. What the evidence of a
        row says is in `tests.test_t15_screen`."""
        starts, solver = D.starts(), ("julia-bound", "s")
        two = next(i for i, s in enumerate(starts) if s.stratum == D.WITH_R2)
        walks, same = "d" * D.BUDGET, idle()

        def limited(said: Json, episode: int) -> Json:
            """The same episodes, of which this one met the limit of the backend in its last call."""
            words = said["lines"].split(" ")
            self.assertRegex(words[episode], r"^b50\.50\.")
            words[episode] = "b50.50.200"
            return lined(words, stopped(episode, end="budget_exhausted", reason="", primitive=200,
                                        limit=True, **{"class": None}))
        one = next(i for i, s in enumerate(starts) if s.stratum == D.E)
        for place in (one, two):
            start = starts[place]
            of = D.screen_identity("b", place, start, solver)
            both = ((walks, walks), 1)                      # one that ends at the limit in both
            row = made_row(b"", place, start, ((both, (("c*", "Ac*"), 125)),) + ((both,),) * 4,
                           extra=(same,) * D.BUDGET + (() if place == one else (beyond(),)))
            row.update(of=of)
            if place == two:                 # 50 steps that change nothing, and then an episode more
                for said in (tallies := row["tally"]["collection"]):
                    said.update(lined(["b50.50.50", "n1.1.6", *["n0.0.0"] * 498]))
            else:
                tallies = row["tally"]["collection"]
                for said in tallies:
                    said.update(lined(["b50.50.50", *["n0.0.0"] * 499]))
            row["tally"] = {"collection": [limited(x, 0) for x in tallies],
                            "evaluation": [limited(x, 0) for x in row["tally"]["evaluation"]]}
            made = D.read_screened(row, of, start)
            self.assertEqual((made.stratum, made.gaps), (
                "O" if place == two else start.stratum, (F(149, 10_000), 0, 0, 0, 0)))
            self.assertEqual(json.loads(DP.canonical({"of": of, **made.to_json()})), row)
            others = {
                "benchmark": D.screen_identity("c", place, start, solver),
                "place": D.screen_identity("b", place + 1, start, solver),
                "start": D.screen_identity("b", place, starts[place + 1], solver),
                "settings": D.screen_identity("b", place, start, ("julia-bound", "t")),
                "policy kind": D.screen_identity("b", place, start, ("test-qmdp", "s")),
                "collection": D.screen_identity("b", place, start, solver, range(501)),
                "evaluation": D.screen_identity("b", place, start, solver,
                                                evaluated=range(500, 999))}
            with mock.patch.dict(D.SCREEN, {D.VALIDATION: dataclasses.replace(
                    D.SCREEN[D.VALIDATION], base=1)}):
                others["collection, evaluation"] = D.screen_identity("b", place, start, solver)
            with mock.patch.object(D, "screen_code", return_value={}):
                others["code"] = D.screen_identity("b", place, start, solver)
            for name, other in others.items():
                with self.subTest(name), self.assertRaisesRegex(ValueError, f"another .*{name}"):
                    D.read_screened(row, other, start)
            self.assertEqual({k for other in others.values() for k in of if other[k] != of[k]},
                             set(of) - {"format", "set", "true", "streams"})

            def put(**fields: Any) -> Json:
                return {**json.loads(json.dumps(row)), **fields}
            gaps = row["gaps"]
            for wrong in (
                    None, [], {}, put(more=1), {k: v for k, v in row.items() if k != "mean"},
                    put(of=None), put(of={}), put(of={**of, "more": 1}), put(start=starts[0].id),
                    put(stratum="Z"), put(stratum=D.WITH_R2), put(stratum="B" if place == one else "E"),
                    put(gaps=gaps[:3]), put(gaps=[*gaps, "0"]), put(gaps=None), put(gaps="11111"),
                    put(gaps=[1 / 3, *gaps[1:]]), put(gaps=[None, *gaps[1:]]),
                    put(gaps=["2/6", *gaps[1:]]), put(gaps=["1/0", *gaps[1:]]),
                    put(gaps=["nan", *gaps[1:]]), put(gaps=["1/2", *gaps[1:]]),
                    put(streams=None), put(streams=[]), put(streams=row["streams"][:4]),
                    put(streams=[None] * 5), put(streams=[{}] * 5), put(repairs=[None]),
                    put(mean="1/20"), put(relevant=not row["relevant"]), put(relevant=1),
                    put(tally={}), put(tally={"collection": row["tally"]["collection"]}),
                    put(tally={**row["tally"], "evaluation": row["tally"]["evaluation"][:9]}),
                    put(tally={**row["tally"], "collection": [
                        lined(["n0.0.0"] * 499)] * 5}),
                    put(streams=[{**s, "sum": "0" * 64} for s in row["streams"]]),
                    put(streams=[{k: v for k, v in s.items() if k != "sum"}
                                 for s in row["streams"]]),
                    put(tally={**row["tally"], "collection": [{"episodes": 500}] * 5}),
                    put(tally={**row["tally"], "collection": None}), put(tally={
                        **row["tally"], "collection": [None] * 5})):
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    D.read_screened(wrong, of, start)
        self.assertEqual(D.screen_totals([made, made]), {
            "collection": {"episodes": 5_000, "most primitive steps": 200, "at the limit": 10,
                           "at the limit without a fault": 10, "class A": 0, "class B": 0},
            "evaluation": {"episodes": 10_000, "most primitive steps": 200, "at the limit": 20,
                           "at the limit without a fault": 20, "class A": 0, "class B": 0}})

    def test_the_code_of_a_screen_is_all_that_makes_a_row(self) -> None:
        """Two rows of the screen on development seeds, one of each domain. Every file of the
        repository of which a function runs belongs to the code, and so does every module of a
        package that is loaded. A file that is changed, added or renamed gives another digest."""
        script = """
import json, sys, tempfile
from pathlib import Path
from tests import t15_data as D, t15_runs as R
ran = set()
with tempfile.TemporaryDirectory() as folder:
    policies = R.Policies(R.qmdp(), Path(folder))
    for start in (D.jam_starts()[0], D.regression()[0]):
        sys.setprofile(lambda frame, *_: ran.add(frame.f_code.co_filename))
        R.screen_start(start, 0, policies, D.DEVELOPMENT, collected=range(2), evaluated_on=range(2))
        sys.setprofile(None)
print(json.dumps([sorted(ran), [m.__file__ for m in sys.modules.values()
                                if getattr(m, "__file__", None)]]))
"""
        made = subprocess.run([sys.executable, "-B", "-c", script], cwd=D.ROOT, capture_output=True,
                              text=True, check=True)
        code = {p for files in D.SCREEN_CODE for p in D.ROOT.glob(files)}
        ran, modules = json.loads(made.stdout)
        used = {Path(f) for f in ran if D.ROOT in Path(f).parents and ".venv" not in f}
        self.assertGreater(len(used), 40)
        self.assertEqual(used - code, set())
        packages = [D.ROOT / name for name in (
            "pomdp", "shared", "runtime", "kit", "app", "domains", "domain", "nl", "symbolic",
            "functional_layer")]
        loaded = {Path(f) for f in modules}
        mine = {p for p in loaded if any(at in p.parents for at in packages)}
        self.assertGreater(len(mine), 60)
        self.assertEqual(mine - code, set())
        self.assertTrue(all(list(D.ROOT.glob(files)) for files in D.SCREEN_CODE))
        with tempfile.TemporaryDirectory() as root, mock.patch.object(D, "ROOT", Path(root)):
            seen = [D.code_sha256("*.py")]
            for name, text in (("a.py", "1"), ("a.py", "2"), ("b.py", "2")):
                (Path(root) / name).write_text(text)
                seen.append(D.code_sha256("*.py"))
            (Path(root) / "b.py").rename(Path(root) / "c.py")
            self.assertEqual(len({*seen, D.code_sha256("*.py")}), 5)
            now = D.code_sha256("*.py")
        self.assertNotEqual(D.code_sha256("*.py"), now)
        with tempfile.TemporaryDirectory() as root:                 # of a copy, by its own names
            for name in ("a.py", "c.py"):
                (Path(root) / name).write_text("2")
            self.assertEqual(D.code_sha256("*.py", Path(root)), now)

    def test_a_policy_of_other_tables_is_refused(self) -> None:
        document = D.jam_starts()[0].document
        prior = DP.prior_values(document)
        other = DP.deployment_tables(document, DP.fitted_values(document, screened("true", 20)))
        with self.assertRaisesRegex(ValueError, "other tables"):
            D.in_force(document, prior, lambda _: solve(other))
        self.assertEqual(D.in_force(document, prior, solve).tables,
                         DP.deployment_tables(document, prior))


class TestNoLearner(unittest.TestCase):
    LEARNERS = ("learn", "hybrid", "hybrid_r1", "changes", "order_c", "repair", "anytime")

    def test_the_module_imports_none(self) -> None:
        """Of the session it takes the constants of the looks and the type of a deployment, of
        `admissible` the table and the lists of the repairs, and no function that decides."""
        taken: Dict[str, set] = {}
        for node in ast.walk(ast.parse(Path(D.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                taken.update({a.name: set() for a in node.names})
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                taken.setdefault(node.module or "", set()).update(a.name for a in node.names)
        for name in self.LEARNERS:
            self.assertNotIn(f"pomdp.{name}", taken)
        self.assertNotIn("pomdp", taken)
        self.assertEqual(taken["pomdp.session"], {"GRID", "HORIZON", "SCHEDULED", "InForce"})
        self.assertEqual(taken["pomdp.admissible"],
                         {"Reader", "Refusal", "admit", "effects", "relaxations"})
        self.assertFalse({"t15_runs", "t14_runs", "t13_runs"} & taken.get("tests", set()))

    def test_the_screen_runs_when_every_learner_raises(self) -> None:
        from pomdp import changes, learn, order_c, session
        true, start = D.jam_starts()[0].document, D.jam_starts()[1].document

        def never(*_: Any, **__: Any) -> Any:
            raise AssertionError("a learner was called")
        with contextlib.ExitStack() as patches:
            for target, name in ((changes, "look"), (session, "refit_only"), (learn, "learn"),
                                 (session.Session, "__init__"), (M, "forced_repair"), (M, "pool"),
                                 (changes.Bench, "__init__"), (order_c, order_c.__all__[0])):
                patches.enter_context(mock.patch.object(target, name, never))
            with self.assertRaisesRegex(AssertionError, "a learner"):
                changes.Bench(true)
            episodes = screened(D.jam_starts()[1].id, 20)
            self.assertEqual(D.screen_class(start, episodes), "B")
            D.planning_gap(true, start, episodes, D.evaluator(SETUPS["jam"], [25_500_500], solve))


# ── 6. the generated models ─────────────────────────────────────────────────────────────────
class TestGeneratedModels(unittest.TestCase):

    def test_the_values_are_drawn_as_t13_draws_them(self) -> None:
        for index in (0, 3, 17):
            seed = int.from_bytes(hashlib.sha256(
                f"t15|development|G{index}|values".encode()).digest()[:8], "big")
            rng, model = random.Random(seed), D.generated_model(index)
            self.assertEqual([p.value for p in model.domain.parameters],
                             [F(rng.randint(2, 18), 20) for _ in model.domain.parameters])
            self.assertEqual(model.document, C.generated_document(index, beyond=True))

    def test_a_stream_is_its_seed_and_a_prefix(self) -> None:
        whole = D.generated_episodes(3, 2, 30)
        self.assertEqual(D.generated_episodes(3, 2, 12), whole[:12])
        self.assertNotEqual(D.generated_episodes(3, 1, 30), whole)
        self.assertEqual(contradictions(D.generated_model(3).document, whole), 0)
        with self.assertRaises(ValueError):
            D.generated_episodes(3, 2, 641)

    def test_a_model_that_the_check_refuses_is_named_and_not_replaced(self) -> None:
        broken = C.generated_document(3)
        broken["domain"]["parameters"][0]["value"] = "1/2"
        with mock.patch.object(D, "generated_document", return_value=broken), \
                self.assertRaisesRegex(D.ModelRefused, r"has a value.*\(G1\)"):
            D.generated_model(3)

    def test_only_a_named_rule_refuses_a_model(self) -> None:
        """A.8, 2. An exception that is no refusal stops the draw of the units."""
        refusals(self, D.refusal)
        for error in (RuntimeError("x"), MemoryError(), KeyError("x"), ValueError("x")):
            for name in ("accept", "_rule_problems", "_generation_problems", "generated_document"):
                with mock.patch.object(D, name, side_effect=error), \
                        self.assertRaises((type(error), D.CheckFailed)) as caught:
                    D.generated_model(3)
                self.assertNotIsInstance(caught.exception, D.ModelRefused)
        self.assertFalse(issubclass(D.CheckFailed, D.ModelRefused))


# ── 7. the manifest (criterion 9) ───────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def built() -> bytes:
    return D.manifest_bytes()


def manifest() -> Json:
    return json.loads(built())


class TestTheManifest(unittest.TestCase):

    def test_the_committed_file_is_what_the_code_gives(self) -> None:
        self.assertEqual(D.MANIFEST.read_bytes(), built())

    def test_the_bytes_that_were_approved(self) -> None:
        """A.16 changes nothing of the manifest that the validation run and the study input name, nor
        the input itself."""
        digest = "031d08febba4e24a2e6241ff65c9688e4d555ca4eb4e8486a115eaa5251ccd65"
        self.assertEqual(hashlib.sha256(built()).hexdigest(), digest)
        given = (D.DESIGN / D.STUDY_INPUT).read_bytes()
        self.assertEqual(hashlib.sha256(given).hexdigest(),
                         "039117f1da81a30e20c8e5ce7758b6ecc3c60907eb78a2ab37eb50a7f1f8b4d6")
        self.assertEqual(json.loads(given)["benchmark"], digest)
        self.assertNotIn(D.ADDED, manifest())
        self.assertNotIn("S0-", json.dumps(manifest()["units"]["final"]))

    def test_what_is_added_after_the_validation(self) -> None:
        """The part of A.16, 4 word for word, and the arms that it gives the units of the final run:
        the counts are those of the table of its costs."""
        table = (("recovered", "7", ["E"], "+", "-1/10", 10),
                 ("horizon_return", "5", ["E", "B"], "+", "-1/20", 0),
                 ("ever_introduced", "8", ["E", "B", "O"], "-", None, 10))
        self.assertEqual(D.ADDED, "added after the validation")
        self.assertEqual(json.loads(D.canonical(D.added())), {
            "arms": ["S0-100", "S0-1000", "S0-10000"], "on every unit with": "S0",
            "comparisons": [{
                "first": "S1", "second": arm, "outcome": outcome, "as item": item, "strata": strata,
                "good for S1": good, "margin": margin, "discordant units at least": least}
                for arm in ("S0-100", "S0-1000", "S0-10000")
                for outcome, item, strata, good, margin, least in table],
            "level of the family": "1/20", "level of a comparison": "1/180"})
        relevant = [s.id for s in D.expressible()][:22]
        for streams, count, arms, more in ((30, 1_103, 7_754, 11_063), (40, 1_323, 9_074, 13_043)):
            units = D.final_units(relevant, streams)
            got = D.with_added(units)
            self.assertEqual((len(units), sum(len(u.arms) for u in units),
                              sum(len(u.arms) for u in got)), (count, arms, more))
            self.assertEqual([(u.unit, u.start, u.stream) for u in got],
                             [(u.unit, u.start, u.stream) for u in units])
            self.assertEqual({v.arms[len(u.arms):] for u, v in zip(units, got)}, {tuple(D.FACTORS)})
            self.assertTrue(all(v.arms[:len(u.arms)] == u.arms for u, v in zip(units, got)))
        other = D.Unit(3, "x", 1, ("P", "S1"))
        self.assertEqual(D.with_added([other]), (other,))

    def test_the_revision_changes_what_it_says_and_nothing_else(self) -> None:
        """The first manifest is there as it was committed. Every entry of the two is compared: the
        ones that differ are those that the second one lists, none is gone, and what the owner asked
        to be left alone is written out below."""
        data = (D.PROTOCOL / "benchmark.json").read_bytes()
        said = D.REVISES
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "c51d74f4c9cfc66ddd93bdc8959c9e8efe08bb006aebc3fd6e02c7e226fd8b86")
        self.assertEqual((said["file"], said["sha256"]),
                         ("benchmark.json", hashlib.sha256(data).hexdigest()))
        old, new = json.loads(data), manifest()
        self.assertEqual((old["format"], new["format"]), (said["format"], D.FORMAT))

        def differing(x: Any, y: Any, path: Tuple[str, ...] = ()) -> Iterator[str]:
            if isinstance(x, dict) and isinstance(y, dict):
                self.assertLessEqual(set(x), set(y), path)
                for k in y:
                    yield from differing(x[k], y[k], (*path, k)) if k in x else ["/".join((*path, k))]
            elif json.dumps(x) != json.dumps(y):
                yield "/".join(path)
        self.assertEqual(sorted(differing(old, new)), said["entries that differ"])
        for name in ("populations", "draw of the doubles", "witnesses", "strata before the screen",
                     "screen", "contrast without exploration", "what a run is computed with",
                     "units", "seeds", "held-out", "operating characteristics",
                     "intentional pairings", "refitting"):
            self.assertEqual(json.dumps(old[name]), json.dumps(new[name]), name)
        for name in ("arms", "count", "count allowed at all units", "episodes of a stream",
                     "generator", "models", "sampler", "sampler streams of a model", "seed rule",
                     "seed text", "structural event", "units", "validation"):
            self.assertEqual(old["final B"][name], new["final B"][name], name)

    def test_the_first_manifest_is_refused(self) -> None:
        """No reader falls back to it, and none takes a manifest without a format."""
        for data in ((D.PROTOCOL / "benchmark.json").read_bytes(), b"{}", b"[]"):
            self.assertRaisesRegex(ValueError, "maaos-t15-benchmark/2", D.read_manifest, data)
        self.assertEqual(D.read_manifest(built()), manifest())

    def test_the_reference_policy_and_the_live_pass(self) -> None:
        got = manifest()
        policy = got["reference policy"]
        self.assertEqual(policy["sha256"],
                         "c3f44b2e030ca1b22ce0d7dbca809b0df547673cef1f2e74d998b24b1ad513ba")
        for name, digest in ((policy["file"], policy["sha256"]),
                             (policy["comparison"], policy["comparison sha256"])):
            self.assertEqual(hashlib.sha256((D.PROTOCOL / name).read_bytes()).hexdigest(), digest)
        live = got["live"]
        self.assertEqual((live["set"], live["folder"]),
                         ("final", "docs/thesis/results/t15/live/final"))
        asking = sum(len({"H1", "L", "H0"} & set(u["arms"])) for u in got["units"]["final"]["rows"])
        self.assertEqual(live["logical requests at most"], asking * 3 * 2)
        self.assertEqual(live["provider attempts at most"], asking * 6 * 3 + 3 * 3)
        self.assertEqual(live["pauses at most"], 3)

    def test_it_is_canonical_and_names_no_path(self) -> None:
        value = manifest()
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.assertEqual(built(), text.encode() + b"\n")
        for word in (str(D.ROOT), "/home/", "/tmp", "seconds since"):
            self.assertNotIn(word, text)
        self.assertEqual(set(value), {
            "after the screen", "contrast without exploration", "draw of the doubles", "final B",
            "format", "held-out", "intentional pairings", "live", "operating characteristics",
            "populations", "reference policy", "refitting", "revises", "screen", "seeds", "strata before the screen", "units",
            "what a run is computed with", "witnesses"})

    def test_what_a_run_is_computed_with(self) -> None:
        """The step budget of the executive, the pinned solver with the lock file of its project,
        and the values of arm T from the committed true document."""
        got = manifest()["what a run is computed with"]
        self.assertEqual((got["budget"], D.BUDGET), (50, 50))
        lock = hashlib.sha256((D.ROOT / "julia" / "Manifest.toml").read_bytes()).hexdigest()
        self.assertEqual(got["solver settings"], DP.SolverSettings(lock).canonical())
        self.assertEqual(got["settings sha256"], DP.SolverSettings(lock).digest())
        self.assertEqual(got["solver settings"]["solver"], {"name": "NativeSARSOP",
                                                            "version": "0.1.4"})
        self.assertEqual(got["true values"], {
            "jam_prior": "1/2", "pull_success": "9/10", "shake_success": "7/10",
            "wedged_shake_success": "1/10", "inspect_accuracy": "17/20"})

    def test_the_same_bytes_from_two_processes(self) -> None:
        """With other hash seeds, so in another order of every set."""
        code = "import sys; from tests import t15_data as D; " \
               "sys.stdout.write(D.sha256(D.manifest_bytes()))"
        for seed in ("1", "271828"):
            ran = subprocess.run([sys.executable, "-B", "-c", code], cwd=D.ROOT, check=True,
                                 capture_output=True, text=True, timeout=60,
                                 env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(ran.stdout, hashlib.sha256(built()).hexdigest())

    def test_the_command_writes_once(self) -> None:
        with tempfile.TemporaryDirectory() as held:
            path = Path(held) / "deep" / "benchmark_v2.json"
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                for _ in range(2):
                    D.main(["--protocol", "--out", str(path.parent)])
            self.assertEqual(path.read_bytes(), built())
            self.assertIn(hashlib.sha256(built()).hexdigest(), said.getvalue())
            path.write_bytes(built()[:-1])
            with self.assertRaises(FileExistsError):
                D.main(["--protocol", "--out", str(path.parent)])
            self.assertEqual(path.read_bytes(), built()[:-1])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            D.main([])

    def test_a_write_that_is_cut_off_leaves_no_file(self) -> None:
        """Else the half of it would be refused as another content for ever."""
        with tempfile.TemporaryDirectory() as held:
            path = Path(held) / "file.json"
            with mock.patch.object(os, "link", side_effect=OSError(28, "no space")), \
                    self.assertRaises(OSError):
                D.write_once(path, b"whole")
            self.assertFalse(path.exists())
            D.write_once(path, b"whole")
            D.write_once(path, b"whole")
            self.assertEqual({p.name: p.read_bytes() for p in Path(held).iterdir()},
                             {"file.json": b"whole"})

    def test_the_populations_with_every_document(self) -> None:
        got = manifest()["populations"]
        self.assertEqual((got["removals"], got["pairs of meaning-changing removals"]), (33, 406))
        self.assertEqual(got["pairs of singles"], {"all": 153, "E": 45, "mixed": 108})
        self.assertEqual(got["by rule"], {
            rule: {"meaning-changing, not a known case": a, "meaning-changing, a known case": b,
                   "meaning-preserving": c}
            for rule, a, b, c in (("R1", 4, 7, 2), ("R2", 8, 2, 2), ("R3", 6, 2, 0))})
        self.assertEqual([len(got[x]) for x in ("null", "singles", "doubles", "regression",
                                                "starts", "development")], [5, 18, 30, 11, 64, 29])
        for rows, starts in ((got["starts"], D.starts()), (got["development"], D.jam_starts())):
            self.assertEqual([(r["id"], r["document"]) for r in rows], [
                (s.id, hashlib.sha256(json.dumps(
                    s.document, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
                for s in starts])
        self.assertEqual(got["true document"], got["starts"][0]["document"])

    def test_the_witnesses_replay_from_the_file(self) -> None:
        got, by = manifest()["witnesses"], {s.id: s for s in D.singles() + D.pairs()}
        self.assertEqual(got["counts"], {"passed": 55, "found by search": 0, "not expressible": 0,
                                         "unverified": 0})
        self.assertEqual(got["after a failure"], {
            "search depth": 2, "limit in seconds": 600, "stratum by disposition": {
                "passed": "E", "found by search": "E", "not expressible": "O",
                "unverified": "unverified"}})
        self.assertEqual({r["start"] for r in got["rows"]},
                         {x for x in by if "R2:" not in x})
        self.assertEqual(len(got["rows"]), 55)
        for row in got["rows"]:
            steps = [tuple(P.operation_from_json(op) for op in step) for step in row["steps"]]
            self.assertEqual((row["disposition"], row["reason"]), ("passed", ""))
            self.assertEqual(D.replay(by[row["start"]], steps), "", row["start"])

    def test_the_draw_of_the_doubles(self) -> None:
        got = manifest()["draw of the doubles"]
        self.assertEqual(set(got), {"E", "mixed"})
        chosen: List[str] = []
        for x, size, count in (("E", 45, 20), ("mixed", 108, 10)):
            row = got[x]
            self.assertEqual((row["seed text"], len(row["population"]), row["count"]),
                             (f"t15|doubles|{x}", size, count))
            self.assertEqual(row["drawn, in the order drawn"], draw(row["population"], x, count))
            self.assertEqual(random.Random(row["seed"]).sample(row["population"], count),
                             row["drawn, in the order drawn"])
            chosen += row["drawn, in the order drawn"]
        self.assertEqual(set(chosen), set(manifest()["populations"]["doubles"]))

    def test_the_contrast_has_its_starts_and_streams(self) -> None:
        got = manifest()["contrast without exploration"]
        self.assertEqual(got["starts"], [x for x, kind in kinds().items() if kind == "E"])
        self.assertEqual((got["arms"], got["streams"], got["units"]),
                         (["P-nx", "S1-nx"], [0, 1, 2, 3], 120))
        rows = manifest()["units"]["final"]["rows"]
        self.assertEqual({(r["start"], r["stream"]) for r in rows if "P-nx" in r["arms"]},
                         set(itertools.product(got["starts"], got["streams"])))

    def test_the_units(self) -> None:
        got = manifest()["units"]
        self.assertEqual(got["validation"]["rows"], [u.to_json() for u in D.validation_units()])
        final = got["final"]
        self.assertEqual(final["rows"], [u.to_json() for u in D.final_units()])
        self.assertEqual((final["count"], final["scheduled solves"], final["most units"]),
                         (663, 26_581, 1_563))
        self.assertEqual(final["live unit-arms"], {"H1": 392, "L": 252, "H0": 252, "all": 896})
        self.assertEqual(final["stream options of a planning-relevant start"], [10, 30, 40])
        self.assertEqual(final["arms of an added unit"], list(OFFLINE))

    def test_every_seed_range_is_that_of_the_hand_written_layout(self) -> None:
        got = manifest()["seeds"]
        found = [(name, use, first, last) for name, uses in got["ranges"].items()
                 for use, runs in uses.items() for first, last in runs]
        self.assertEqual(sorted(found), sorted(by_hand(1_563)))
        self.assertEqual(common(found), [])
        for name in ("development", "validation"):
            self.assertLessEqual({"screen, collection", "screen, evaluation"},
                                 set(got["ranges"][name]))
        self.assertEqual(got["evaluation indices by look"], {
            "10": [0, 99], "20": [100, 199], "40": [200, 299], "80": [300, 399],
            "160": [400, 499], "320": [500, 599], "640": [1_000, 1_499]})
        seeds = generated_by_hand()
        self.assertEqual({name: len(x) for name, x in got["generated models"].items()},
                         {"validation": 40, "final": 100})
        for name, label, streams in (("validation", "validation", 5), ("final", "final_b", 10)):
            for model, row in got["generated models"][name].items():
                self.assertEqual(row, {
                    "values": seeds[f"t15|{label}|{model}|values"],
                    "streams": [seeds[f"t15|{label}|{model}|{k}"] for k in range(streams)]})

    def test_the_overlap_check_and_the_pairings(self) -> None:
        got = manifest()
        module, name = got["seeds"]["overlap check"].split(":")[0].rsplit(".", 1)
        self.assertEqual((module, name), ("tests.test_t15_data", TestSeeds.__name__))
        self.assertIn("the arms of a unit share its learning, explorer, evaluation and held-out "
                      "seeds", got["intentional pairings"])
        self.assertEqual(len(got["intentional pairings"]), 6)

    def test_the_held_out_collection(self) -> None:
        got = manifest()["held-out"]
        self.assertEqual((got["episodes"], got["sets"]), (500, ["final"]))
        self.assertIn("the true document", got["procedure"])
        self.assertIn("100000000", got["explorer"])

    def test_final_b(self) -> None:
        got = manifest()["final B"]
        self.assertEqual((got["models"], got["count"], got["sampler streams of a model"],
                          got["episodes of a stream"], got["units"]),
                         (["G600", "G699"], 100, 10, 640, 1_000))
        for key in ("sampler", "generator"):
            path = D.ROOT / got[key]["module"]
            self.assertEqual(got[key]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(got["sampler"]["module"], "tests/t13_data.py")
        self.assertEqual(D._Sampler.__module__, "tests.t13_data")
        self.assertIn("is not replaced", got["invalid model"])
        self.assertIn("leave the denominator", got["invalid model"])
        self.assertEqual(got["count allowed at all units"], 38)
        self.assertEqual(T.largest_count(1_000, F(1, 20)), 38)
        for word in ("forced or tested", "provisional or rolled back included", "no deployment"):
            self.assertIn(word, got["structural event"])
        self.assertTrue(got["seed text"].startswith("t15|final_b|G<i>|<k>"))
        self.assertEqual(got["validation"], {
            "models": ["G500", "G539"], "sampler streams of a model": 5,
            "arms": ["S1", "S0", "S0-100", "S0-1000", "S0-10000"],
            "use": got["validation"]["use"], "seed text": "t15|validation|G<i>|<k>"})
        self.assertEqual(got["arms"], ["S1"])
        for word in ("diagnostic", "no rule, factor, weight, threshold or horizon is chosen"):
            self.assertIn(word, got["validation"]["use"])

    def test_the_denominators(self) -> None:
        got = manifest()["operating characteristics"]
        validation = ("P", "S1", "S1h", "S0", "S0-100", "S0-1000", "S0-10000")
        self.assertEqual(got["units by stratum and arm"]["validation"], {
            x: dict.fromkeys(validation, n)
            for x, n in (("null", 25), ("E", 150), ("R2", 90), ("regression", 55))})
        self.assertEqual(got["units by stratum and arm"]["final"], {
            "null": {**dict.fromkeys(OFFLINE, 200), "L": 60, "H0": 60, "H1": 200},
            "E": {**dict.fromkeys(OFFLINE, 300), **dict.fromkeys((*LIVE, *CONTRAST), 120)},
            "R2": {**dict.fromkeys(OFFLINE, 130), **dict.fromkeys(LIVE, 72)},
            "regression": dict.fromkeys(OFFLINE, 33)})
        self.assertEqual(got["open loop"]["units"], {
            "validation": dict.fromkeys(("S1", "S0", "S0-100", "S0-1000", "S0-10000"), 200),
            "final": {"S1": 1_000}})
        self.assertIn("not refused", got["open loop"]["denominator"])
        rows = {r["characteristic"]: r for r in got["rows"]}
        self.assertEqual(sum("item 8" in name for name in rows), 1)
        self.assertEqual(rows["an incorrect edge of the start is left at the horizon"][
            "denominator"], "the units whose start has one")
        self.assertEqual(rows["the initial model, which is correct, is changed"]["strata"],
                         ["null"])
        self.assertEqual(rows["relapse after a recovery"]["denominator"],
                         "the units recovered at a look before the last")
        for r in rows.values():
            self.assertLessEqual(set(r["strata"]), {"null", "E", "R2", "regression"})
            self.assertTrue(r["denominator"])

    def test_the_rule_of_refitting(self) -> None:
        got = manifest()["refitting"]
        self.assertEqual((got["scheduled looks"], got["horizon"]),
                         ([10, 20, 40, 80, 160, 320, 640], 640))
        self.assertEqual(got["grid"], [10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640])
        self.assertIn("the same number of its own episodes", got["rule"])
        self.assertIn("reported per arm and unit", got["looks after an event"])
        self.assertIn("labelled", got["looks after an event"])

    def test_the_screen_and_the_places_it_fills(self) -> None:
        got = manifest()
        self.assertEqual({k: v for k, v in got["screen"].items() if isinstance(v, int)}, {
            "streams": 5, "episodes": 500, "evaluation episodes": 500, "repairs at most": 2})
        self.assertIn("at least 1/20", got["screen"]["planning-relevant"])
        before, after = got["strata before the screen"], got["after the screen"]
        self.assertEqual({x: before[x] for x in before}, {
            x: {"null": "null", "E": "E", "regression": "regression"}.get(kind, "R2")
            for x, kind in kinds().items()})
        self.assertEqual(after["strata"], dict.fromkeys(
            x for x, stratum in before.items() if stratum == "R2"))
        self.assertEqual(after["gaps"], dict.fromkeys(before))
        self.assertIsNone(after["planning-relevant"])
        self.assertIsNone(after["streams of a planning-relevant start"])


if __name__ == "__main__":
    unittest.main()
