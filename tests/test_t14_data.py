"""T14 S3a: the validation and the final sets (`tests.t14_data`; ADR T14, "Data, arms and budgets").

No test opens a validation or a final set. The refusals are tested with every source made to raise.
The machinery is tested with the registered tables replaced by development ones (`Development`), so
that a token opens T13's development bases and models. Of the real tables only the numbers are
read."""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import random
import unittest
from fractions import Fraction
from typing import Any, Callable, Iterator, List, Tuple
from unittest import mock

from pomdp import score as S
from tests import t8_data
from tests import t12_corpus as C
from tests import t13_data as D
from tests import t13_eval as E
from tests import t14_data as T
from tests.t13_runs import door_injections

TOKENS = (None, "", D.DEVELOPMENT, D.FINAL_C, *T.SETS)
Ask = Callable[[Any], Any]


def patched(test: unittest.TestCase, target: Any, name: str, value: Any) -> None:
    patcher = mock.patch.object(target, name, value)
    patcher.start()
    test.addCleanup(patcher.stop)


def unreachable(test: unittest.TestCase) -> None:
    """Every source raises: a test that drew anything would fail."""
    def drawn(*_: object, **__: object) -> None:
        raise AssertionError("a source was reached")
    patched(test, t8_data, "loop", drawn)
    for name in ("generated_document", "door_injections", "injections"):
        patched(test, T, name, drawn)


#: Development data under the names of the sets: jam's and wedge's stored streams, G0 to G11.
LOOPS = {(T.VALIDATION, "jam"): D.DoorSet(t8_data.JAM.backend_base, 1, 100),
         (T.FINAL_A, "wedge"): D.DoorSet(t8_data.WEDGE.backend_base, 20, 500)}
MODELS = {T.VALIDATION: T.GeneratedSet(range(0, 3), 1, 100, 0),
          T.FINAL_B: T.GeneratedSet(range(4, 12), 3, 500, 500)}


class Development(unittest.TestCase):
    """The machinery on development data."""

    def setUp(self) -> None:
        patched(self, T, "LOOP_SETS", LOOPS)
        patched(self, T, "GENERATED_SETS", MODELS)


class TestClosedSets(unittest.TestCase):

    def setUp(self) -> None:
        unreachable(self)

    def test_a_set_needs_its_own_token(self) -> None:
        asked: List[Tuple[str, Ask]] = [
            (T.VALIDATION, lambda a: T.stream_episode(T.VALIDATION, "jam", 0, 0, a)),
            (T.VALIDATION, lambda a: T.stream(T.VALIDATION, "jam", 0, 5, a)),
            (T.VALIDATION, lambda a: T.stream(T.VALIDATION, "jam", 0, 0, a)),
            (T.VALIDATION, lambda a: T.door_starts(T.VALIDATION, "jam", a)),
            (T.FINAL_A, lambda a: T.stream_episode(T.FINAL_A, "wedge", 20, 499, a)),
            (T.FINAL_A, lambda a: T.stream(T.FINAL_A, "wedge", 0, 20, a)),
            (T.FINAL_A, lambda a: T.stream(T.FINAL_A, "wedge", 29, 0, a)),
            (T.FINAL_A, lambda a: T.door_starts(T.FINAL_A, "wedge", a))]
        for own, first, last in ((T.VALIDATION, 300, 302), (T.FINAL_B, 400, 419)):
            asked += [(own, lambda a, i=first: T.generated_model(i, a)),
                      (own, lambda a, i=last: T.generated_training(i, 0, 20, a)),
                      (own, lambda a, i=last: T.generated_training(i, 0, 0, a)),
                      (own, lambda a, i=first: T.generated_test(i, 0, a)),
                      (own, lambda a, i=last: T.model_starts(i, a))]
        for own, ask in asked:
            for token in TOKENS:
                if token != own:
                    with self.subTest(set=own, token=token), self.assertRaises(T.SetClosed):
                        ask(token)
        for name in T.SETS:
            T.check_open(name, name)

    def test_no_argument_opens_a_set_by_default(self) -> None:
        for ask in (lambda: T.stream(T.VALIDATION, "jam", 0, 0),
                    lambda: T.door_starts(T.FINAL_A, "wedge"), lambda: T.generated_model(400),
                    lambda: T.generated_training(300, 0, 0), lambda: T.generated_test(400, 0),
                    lambda: T.model_starts(419)):
            with self.assertRaises(T.SetClosed):
                ask()


class TestUnregistered(Development):

    def setUp(self) -> None:
        super().setUp()
        unreachable(self)

    def test_what_is_not_registered(self) -> None:
        """With the right token too, and before anything is drawn."""
        V, A, B = T.VALIDATION, T.FINAL_A, T.FINAL_B
        asked: List[Callable[[], Any]] = [
            lambda: T.stream("development", "jam", 0, 0, "development"),
            lambda: T.check_open("final_c", "final_c"),
            lambda: T.stream(V, "wedge", 0, 0, V), lambda: T.stream(A, "jam", 0, 0, A),
            lambda: T.stream(B, "wedge", 0, 0, B), lambda: T.door_starts(V, "wedge", V),
            lambda: T.stream(V, "jam", 1, 0, V), lambda: T.stream(V, "jam", 0, 101, V),
            lambda: T.stream(A, "wedge", 20, 5, A), lambda: T.stream(A, "wedge", -1, 5, A),
            lambda: T.stream(A, "wedge", 0, 501, A), lambda: T.stream(A, "wedge", 0, -1, A),
            lambda: T.stream_episode(A, "wedge", 0, 500, A),
            lambda: T.stream_episode(V, "jam", 1, 0, V),
            lambda: T.generated_model(3, V), lambda: T.generated_model(12, B),
            lambda: T.generated_training(0, 1, 5, V), lambda: T.generated_training(0, 0, 101, V),
            lambda: T.generated_training(4, 3, 5, B), lambda: T.generated_training(4, -1, 5, B),
            lambda: T.generated_training(4, 0, 501, B), lambda: T.generated_test(0, 1, V),
            lambda: T.generated_test(4, 501, B), lambda: T.model_starts(3, B),
            lambda: T.model_seed(3, "train", 0)]
        for i, ask in enumerate(asked):
            with self.subTest(i=i), self.assertRaises(ValueError):
                ask()


class TestRegisteredNumbers(unittest.TestCase):
    """The ADR's table, read without a draw."""

    def test_the_sets(self) -> None:
        self.assertEqual(T.SETS, ("validation", "final_a", "final_b"))
        self.assertEqual({k: (s.base, s.streams, s.episodes) for k, s in T.LOOP_SETS.items()}, {
            ("validation", "jam"): (12_000_000, 1, 100),
            ("final_a", "wedge"): (14_000_000, 30, 500)})
        self.assertEqual({k: dataclasses.astuple(s) for k, s in T.GENERATED_SETS.items()}, {
            "validation": (range(300, 303), 1, 100, 0),
            "final_b": (range(400, 420), 3, 500, 500)})
        self.assertEqual(T.LOOP_SETS["final_a", "wedge"].seed(29, 499), 14_290_499)
        self.assertEqual((*T.TRAINING_STREAMS, *T.TEST_STREAMS), tuple(range(30)))
        self.assertEqual(T.TEST_STREAMS[0], 20)

    def test_the_seed_text(self) -> None:
        for text, found in (("t14|validation|G302|values|0", T.model_seed(302, "values", 0)),
                            ("t14|final_b|G400|train|2", T.model_seed(400, "train", 2)),
                            ("t14|final_b|G419|test|0", T.model_seed(419, "test", 0))):
            self.assertEqual(found, int(hashlib.sha256(text.encode()).hexdigest()[:16], 16))

    def test_no_seed_and_no_model_of_an_earlier_phase(self) -> None:
        """Every range of backend, planner and explorer seeds of T8, T13 and T14, stream by
        stream."""
        def ranges(who: str, s: Any) -> Iterator[Tuple[int, int, str]]:
            for d in range(s.streams):
                for offset in (0, 1_000_000):
                    yield s.seed(d, 0) + offset, s.seed(d, s.episodes - 1) + offset, who
        mine = [x for s in T.LOOP_SETS.values() for x in ranges("t14", s)]
        self.assertEqual(len(mine), 62)
        earlier = [x for table in (D.LOOP_SETS, D.DIRECT_SETS) for s in table.values()
                   for x in ranges("t13", s)]
        earlier += [(setup.backend_seed(d, 0) + offset, setup.backend_seed(d, 499) + offset, "t8")
                    for setup in t8_data.SETUPS.values() for d in range(t8_data.STREAMS)
                    for offset in (0, t8_data.PLANNER_OFFSET)]
        self.assertEqual((t8_data.PLANNER_OFFSET, D.SEED_OFFSET), (1_000_000, 1_000_000))
        self.assertGreater(len(earlier), 200)
        for low, high, _ in mine:
            for a, b, who in earlier:
                self.assertTrue(high < a or b < low, (low, high, a, b, who))
        ordered = sorted(mine)
        self.assertTrue(all(x[1] < y[0] for x, y in zip(ordered, ordered[1:])))
        used = {i for r in D.GENERATED_SETS.values() for i in r}
        models = [i for s in T.GENERATED_SETS.values() for i in s.models]
        self.assertEqual((len(models), len(set(models))), (23, 23))
        self.assertFalse(used & set(models))


class TestMachinery(Development):

    def test_a_stream_is_what_t13_records(self) -> None:
        """On the development bases the episodes are T13's: states, calls, observations, offers and
        flags; the seeds come from the set's base."""
        for name, domain, d in ((T.VALIDATION, "jam", 0), (T.FINAL_A, "wedge", 3)):
            mine = T.stream(name, domain, d, 12, name)
            self.assertEqual(mine, D.stream(D.DEVELOPMENT, domain, d, 12))
            self.assertTrue(all(isinstance(e, S.AttemptEpisode) for e in mine))
            self.assertEqual(T.stream(name, domain, d, 5, name), mine[:5])
            self.assertEqual(T.stream_episode(name, domain, d, 11, name), mine[11])

    def test_the_base_moves_the_seeds(self) -> None:
        """The backend and the planner are seeded from the registered base."""
        seen = []

        def loop(setup: Any, d: int, e: int) -> None:
            seen.append((setup.backend_seed(d, e), setup.planner_seed(d, e)))
            raise LookupError
        moved = {(T.FINAL_A, "wedge"): D.DoorSet(77_000_000, 30, 500)}
        with mock.patch.object(T, "LOOP_SETS", moved), mock.patch.object(t8_data, "loop", loop):
            with self.assertRaises(LookupError):
                T.stream_episode(T.FINAL_A, "wedge", 21, 7, T.FINAL_A)
        self.assertEqual(seen, [(77_210_007, 78_210_007)])

    def test_a_generated_model(self) -> None:
        """The document of its index, and values by a draw written out here."""
        seen = set()
        for index, name in ((0, T.VALIDATION), (2, T.VALIDATION), (4, T.FINAL_B), (7, T.FINAL_B)):
            model = T.generated_model(index, name)
            self.assertEqual(model.document, C.generated_document(index, beyond=True))
            text = f"t14|{name}|G{index}|values|0"
            rng = random.Random(int(hashlib.sha256(text.encode()).hexdigest()[:16], 16))
            self.assertEqual([p.value for p in model.domain.parameters],
                             [Fraction(rng.randint(2, 18), 20) for _ in model.domain.parameters])
            self.assertNotEqual(model.domain.parameters, D.generated_model(index).domain.parameters)
            seen |= {p.value for p in model.domain.parameters}
        self.assertGreater(len(seen), 4)

    def test_the_generated_episodes(self) -> None:
        """T13's sampler on this phase's seeds; a smaller size is a prefix; the training seeds and
        the test set differ; the true document explains every record."""
        for index in (4, 7):
            model = T.generated_model(index, T.FINAL_B)
            drawn = {k: T.generated_training(index, k, 25, T.FINAL_B) for k in range(3)}
            drawn[3] = T.generated_test(index, 25, T.FINAL_B)
            for k, episodes in drawn.items():
                purpose, number = ("test", 0) if k == 3 else ("train", k)
                rng = random.Random(T.model_seed(index, purpose, number))
                sampler = D._Sampler(model)
                self.assertEqual(episodes, tuple(sampler.episode(rng) for _ in range(25)))
                self.assertLessEqual(max(len(e.transitions) for e in episodes), D.MAX_STEPS)
                start = S.start_model(model.document)
                self.assertEqual(S.score_document(start, S.Evidence(start, episodes),
                                                  model.document).contradictions, 0)
            self.assertEqual(len(set(drawn.values())), 4)
            self.assertEqual(T.generated_training(index, 1, 9, T.FINAL_B), drawn[1][:9])
            self.assertEqual(T.generated_test(index, 9, T.FINAL_B), drawn[3][:9])

    def test_the_starts(self) -> None:
        """Jam: the true document and its sixteen meaning-changing removals; Wedge: ten gated, nine
        known and three null starts; a generated model the same way, in its group."""
        def roles(starts: Any) -> collections.Counter:
            return collections.Counter(i.start.role for i in starts)
        jam = T.door_starts(T.VALIDATION, "jam", T.VALIDATION)
        self.assertEqual((len(jam), roles(jam)[E.NULL], jam[0].start.id), (17, 1, "true"))
        wedge = T.door_starts(T.FINAL_A, "wedge", T.FINAL_A)
        self.assertEqual(wedge, door_injections("wedge"))
        self.assertEqual(roles(wedge), {E.NEW: 10, E.KNOWN: 9, E.NULL: 3})
        for index, name, null in ((0, T.VALIDATION, 1), (1, T.VALIDATION, 1), (4, T.FINAL_B, 1),
                                  (11, T.FINAL_B, 2)):
            starts = T.model_starts(index, name)
            self.assertEqual({(i.start.group, i.start.id.split(":")[0]) for i in starts},
                             {(f"G{index}", f"G{index}")})
            self.assertEqual(starts[0].document, C.generated_document(index, beyond=True))
            self.assertGreater(roles(starts)[E.NEW], 3)
            self.assertEqual(roles(starts)[E.NULL], null)
        validation = {T.VALIDATION: T.GeneratedSet(range(11, 12), 1, 100, 0)}
        with mock.patch.object(T, "GENERATED_SETS", validation):
            starts = T.model_starts(11, T.VALIDATION)
        self.assertEqual([i.start.id for i in starts if i.start.role == E.NULL], ["G11:true"])


if __name__ == "__main__":
    unittest.main()
