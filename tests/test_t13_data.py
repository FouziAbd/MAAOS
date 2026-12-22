"""T13 S2: the evidence sets (`tests.t13_data`) and the generator beyond G11 (ADR T13, decisions 1,
9 and 12, "Data, arms and budgets"). Development data only: no test draws a validation or a final
episode or document, and the tests of the closed sets make every source raise."""
from __future__ import annotations

import dataclasses
import hashlib
import random
import unittest
from collections import Counter
from fractions import Fraction
from unittest import mock

from pomdp import score as S
from pomdp.fit import Transition
from pomdp.generation import accept, canonical_key, check_document, interface_of
from pomdp.ground import Grounding
from pomdp.patch import LOAD_STAMP
from pomdp.reference import ReferenceModel
from shared.execution import FailureStateClass
from tests import t8_data
from tests import t12_corpus as C
from tests import t13_data as D
from tests.t13_injections import R1, R2, R3, removals

#: sha256 of the canonical JSON of the list of G12 to G39: a change of the generator shows here.
BEYOND_SHA256 = "aa1d1ae03f53576681943f279aa199c66e1fedd4306a97dd8d036bbfbb4aa618"
EPISODES = 25


class TestGenerator(unittest.TestCase):

    def test_the_pinned_twelve_and_the_refusals(self) -> None:
        for i in range(12):
            self.assertEqual(canonical_key(C.generated_document(i, beyond=True)),
                             canonical_key(C.generated_document(i)))
        for index in (-1, -5, True, 1.0):
            with self.assertRaisesRegex(ValueError, "0 and above"):
                C.generated_document(index, beyond=True)  # type: ignore[arg-type]
        for index in (12, 39, -1):
            with self.assertRaisesRegex(ValueError, "0 to 11"):
                C.generated_document(index)

    def test_the_development_models_beyond_them(self) -> None:
        """G12 to G39: every one passes the checks and `accept`, is inside the learner's grammar
        and has a written dependency."""
        documents = [C.generated_document(i, beyond=True) for i in range(12, 40)]
        for i, doc in enumerate(documents, start=12):
            interface = interface_of(*accept(doc, LOAD_STAMP))
            self.assertEqual(check_document(doc, interface), [], i)
            elements = S.start_model(doc).elements
            self.assertTrue(any(isinstance(e, S.DependencyElement) for e in elements), i)
        self.assertEqual(len({canonical_key(d) for d in documents}), 28)
        self.assertEqual(hashlib.sha256(canonical_key(documents).encode()).hexdigest(),
                         BEYOND_SHA256)


class TestClosedSets(unittest.TestCase):

    def setUp(self) -> None:
        """No source can be reached: a test that opened a closed set would fail here."""
        def drawn(*_: object, **__: object) -> None:
            raise AssertionError("a source was reached")
        for target in ("tests.t13_data.t8_data.loop", "tests.t13_data.generated_document",
                       "domains.cooperative_grid_wedge_po.make_environment",
                       "domains.cooperative_grid_po.make_environment"):
            patcher = mock.patch(target, side_effect=drawn)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_closed_set_needs_its_own_token(self) -> None:
        gate = D.StartGate(C.base_document("wedge"))
        asked = [
            (D.VALIDATION, lambda a: D.stream_episode(D.VALIDATION, "jam", 0, 0, a)),
            (D.VALIDATION, lambda a: D.stream(D.VALIDATION, "jam", 0, 5, a)),
            (D.VALIDATION, lambda a: D.stream(D.VALIDATION, "jam", 0, 0, a)),
            (D.FINAL_C, lambda a: D.direct_stream(D.FINAL_C, "wedge", gate, 0, 0, a)),
            (D.FINAL_A, lambda a: D.stream(D.FINAL_A, "wedge", 20, 5, a)),
            (D.FINAL_C, lambda a: D.direct_episode(D.FINAL_C, "wedge", gate, 0, 0, a)),
            (D.FINAL_C, lambda a: D.direct_stream(D.FINAL_C, "wedge", gate, 0, 2, a)),
            (D.VALIDATION, lambda a: D.generated_model(100, a)),
            (D.VALIDATION, lambda a: D.generated_training(119, 0, 2, a)),
            (D.FINAL_B, lambda a: D.generated_model(200, a)),
            (D.FINAL_B, lambda a: D.generated_training(239, 0, 2, a)),
            (D.FINAL_B, lambda a: D.generated_test(200, 2, a))]
        for own, ask in asked:
            for token in (None, "", D.DEVELOPMENT, *(s for s in D.SETS if s != own)):
                with self.subTest(set=own, token=token), self.assertRaises(D.SetClosed):
                    ask(token)
        for name in D.SETS:
            D.check_open(name, name)
        D.check_open(D.DEVELOPMENT, None)

    def test_what_is_not_registered(self) -> None:
        gate = D.StartGate(C.base_document("wedge"))
        self.assertEqual(D.stream(D.DEVELOPMENT, "wedge", 0, 0), ())
        for ask in (lambda: D.stream_episode("test", "wedge", 0, 0),
                    lambda: D.stream("test", "wedge", 0, 0),
                    lambda: D.direct_stream(D.DEVELOPMENT, "box", gate, 0, 0),
                    lambda: D.stream_episode(D.VALIDATION, "wedge", 0, 0, D.VALIDATION),
                    lambda: D.stream_episode(D.DEVELOPMENT, "box", 0, 0),
                    lambda: D.stream_episode(D.DEVELOPMENT, "wedge", 20, 0),
                    lambda: D.stream_episode(D.DEVELOPMENT, "wedge", 0, 500),
                    lambda: D.direct_episode(D.DEVELOPMENT, "wedge", gate, 0, -1),
                    lambda: D.direct_episode(D.FINAL_A, "wedge", gate, 0, 0, D.FINAL_A),
                    lambda: D.generated_model(40), lambda: D.generated_model(-1),
                    lambda: D.generated_model(120, D.VALIDATION)):
            with self.assertRaises(ValueError):
                ask()

    def test_the_registered_seeds(self) -> None:
        """The ADR's bases and sizes; no seed of one set is a seed of another."""
        A, V = D.LOOP_SETS[D.FINAL_A, "wedge"], D.LOOP_SETS[D.VALIDATION, "jam"]
        self.assertEqual((A.base, A.streams, A.episodes), (4_000_000, 30, 500))
        self.assertEqual((V.base, V.streams, V.episodes), (2_000_000, 10, 100))
        final_c = D.DIRECT_SETS[D.FINAL_C, "wedge"]
        self.assertEqual((final_c.base, final_c.streams, final_c.episodes), (6_000_000, 10, 200))
        self.assertEqual(A.seed(29, 499), 4_290_499)
        self.assertEqual((D.SEED_OFFSET, t8_data.PLANNER_OFFSET), (1_000_000, 1_000_000))
        used = Counter()
        for (name, _), s in [*D.LOOP_SETS.items(), *D.DIRECT_SETS.items()]:
            last = s.seed(s.streams - 1, s.episodes - 1)
            # the half-million blocks of the backend's and of the policy's seeds
            for block in {x // 500_000 for x in (s.base, last, s.base + 1_000_000,
                                                 last + 1_000_000)}:
                used[block, name] += 1
        self.assertEqual(len({b for b, _ in used}), len(used))


class TestLoopStreams(unittest.TestCase):

    def test_the_records_are_t8s(self) -> None:
        for domain, setup in t8_data.SETUPS.items():
            mine = D.stream(D.DEVELOPMENT, domain, 3, EPISODES)
            self.assertEqual([(e.initial, e.transitions) for e in mine],
                             [(e.initial, e.transitions)
                              for e in t8_data.stream(3, EPISODES, setup)])

    def test_the_offers_are_what_the_planner_drew_from(self) -> None:
        """T8's `RandomPlanner` is asked once per executed call; what it is given is the
        recorded offer, and the call is its choice."""
        original = t8_data.RandomPlanner.best_action
        for domain in t8_data.SETUPS:
            asked = []

            def best_action(self, belief, allowed=None):  # type: ignore[no-untyped-def]
                chosen = original(self, belief, allowed)
                asked.append((tuple(self.actions[i] for i in sorted(allowed)),
                              self.actions[chosen]))
                return chosen
            with mock.patch.object(t8_data.RandomPlanner, "best_action", best_action):
                episodes = D.stream(D.DEVELOPMENT, domain, 1, EPISODES)
            self.assertEqual(asked, [(offered, t.action) for e in episodes
                                     for t, offered in zip(e.transitions, e.offered)])
            self.assertGreater(len({len(offered) for offered, _ in asked}), 2)

    def test_the_flag(self) -> None:
        """It is the one failure class; a refused call changes nothing."""
        for domain, setup in t8_data.SETUPS.items():
            flags = []
            for e in range(EPISODES):
                built, _ = t8_data.loop(setup, 0, e)
                flags.append(tuple(
                    x.execution.failure_class is FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION
                    for x in built.run().history.entries if x.execution is not None))
            episodes = D.stream(D.DEVELOPMENT, domain, 0, EPISODES)
            self.assertEqual([e.refused for e in episodes], flags)
            found = [t for e in episodes for t, r in zip(e.transitions, e.refused) if r]
            self.assertTrue(found)
            self.assertTrue(all(t.pre == t.post for t in found))
            failed = [t for e in episodes for t, r in zip(e.transitions, e.refused)
                      if not r and "status=fail" in t.observation]
            self.assertTrue(failed)                    # a slip fails and is no refusal

    def test_every_other_class_is_no_refusal(self) -> None:
        for failure in (None, *FailureStateClass):
            result = mock.Mock(failure_class=failure)
            self.assertEqual(D.refused(result),
                             failure is FailureStateClass.BACKEND_REJECTED_BEFORE_TRANSITION)


class TestDirectExplorer(unittest.TestCase):

    def test_an_attempt_is_recorded_as_t8_records_it(self) -> None:
        """The calls of T8's episodes, given to the adapter directly on the same backend seed,
        give the same records and flags."""
        for domain, setup in t8_data.SETUPS.items():
            channels = tuple(c.name for c in setup.true_domain.observation_channels)
            for e, episode in enumerate(D.stream(D.DEVELOPMENT, domain, 2, EPISODES)):
                env = setup.package.make_environment(seed=setup.backend_seed(2, e))
                state = setup.literal_state(env.reset())
                self.assertEqual(state, episode.initial)
                for t, flag in zip(episode.transitions, episode.refused):
                    found = D.attempt(env, setup, channels, state, t.action)
                    self.assertEqual(found, (t, flag))
                    state = found[0].post
                env.close()

    def test_the_explorer(self) -> None:
        """On the true document and on every removed precondition of both door models: each call
        is the seeded uniform choice among the calls the start document's preconditions allow;
        refused attempts are recorded; at most fifty attempts."""
        refusals = Counter()
        for domain in t8_data.SETUPS:
            true = C.base_document(domain)
            starts = [true] + [r.document for r in removals(true)[0] if r.rule == R2]
            for n, doc in enumerate(starts):
                gate = D.StartGate(doc)
                g = Grounding(*accept(doc, LOAD_STAMP))
                m = ReferenceModel(g)
                episodes = D.direct_stream(D.DEVELOPMENT, domain, gate, 1, 8)
                for e, x in enumerate(episodes):
                    rng = random.Random(8_000_000 + 10_000 + e + 1_000_000)
                    self.assertLessEqual(len(x.transitions), 50)
                    state = x.initial
                    for t, offered, flag in zip(x.transitions, x.offered, x.refused):
                        self.assertEqual(offered, tuple(a.name for a in g.actions
                                                        if m.applicable(t.pre, a)))
                        self.assertEqual((t.pre, t.action), (state, rng.choice(offered)))
                        self.assertTrue(t.pre == t.post or not flag)
                        refusals[domain, n, flag] += 1
                        state = t.post
                S.Evidence(S.start_model(doc), episodes)        # one interface with the learner
        self.assertGreater(max(refusals[k] for k in refusals if k[2]), 30)
        self.assertEqual(len({k[:2] for k in refusals if k[2]}), len({k[:2] for k in refusals}))

    def test_it_reads_no_true_model(self) -> None:
        """With the true model and the tables taken away the episodes are the same."""
        gate = D.StartGate(C.base_document("wedge"))
        before = D.direct_stream(D.DEVELOPMENT, "wedge", gate, 0, 5)

        def tables() -> None:
            raise AssertionError("the tables were read")
        blind = dataclasses.replace(t8_data.WEDGE, true_domain=None, problem=None,  # type: ignore
                                    untrained_tables=tables)  # type: ignore[arg-type]
        with mock.patch.dict(t8_data.SETUPS, {"wedge": blind}), \
                mock.patch("domains.cooperative_grid_wedge_po.true_model", tables), \
                mock.patch("domains.cooperative_grid_wedge_po.twin_services", tables):
            self.assertEqual(D.direct_stream(D.DEVELOPMENT, "wedge", gate, 0, 5), before)
        self.assertEqual(D.direct_stream(D.DEVELOPMENT, "wedge", gate, 0, 3), before[:3])

    def test_only_the_flag_leaves_the_result(self) -> None:
        """An episode has no field for a status, a failure class or a detail text, and no text of
        the backend's result is in it."""
        gate = D.StartGate(next(r.document for r in removals(C.base_document("wedge"))[0]
                                if r.id == "R2:Inspect:-:at(agent,*)"))
        episodes = D.direct_stream(D.DEVELOPMENT, "wedge", gate, 0, 10)
        self.assertEqual({f.name for f in dataclasses.fields(episodes[0])},
                         {"initial", "transitions", "offered", "refused"})
        self.assertEqual({f.name for f in dataclasses.fields(Transition)},
                         {"pre", "action", "post", "observation"})
        self.assertTrue(any(t.action.startswith("Inspect") and r for e in episodes
                            for t, r in zip(e.transitions, e.refused)))
        text = repr(episodes).lower()
        for word in ("rejected", "unchanged", "partial", "free path", "hall", "did not"):
            self.assertNotIn(word, text)


class TestGeneratedSets(unittest.TestCase):

    def test_the_seed(self) -> None:
        digest = hashlib.sha256(b"t13|development|G7|train|3").digest()
        self.assertEqual(D.model_seed(7, "train", 3), int.from_bytes(digest[:8], "big"))
        self.assertEqual([D.set_of_model(i) for i in (0, 39)], [D.DEVELOPMENT] * 2)

    def test_the_values(self) -> None:
        """2/20 to 18/20; both ends and most of the range occur over the development models."""
        seen = Counter()
        for i in range(40):
            model = D.generated_model(i)
            self.assertEqual(model.document, C.generated_document(i, beyond=True))
            seen.update(p.value for p in model.domain.parameters)
        self.assertLessEqual(set(seen), {Fraction(k, 20) for k in range(2, 19)})
        self.assertGreater(len(seen), 14)

    def test_the_draw_is_exact(self) -> None:
        """Over every integer the generator may give, each value comes as often as its probability
        says."""
        row = [("a", Fraction(1, 6)), ("b", Fraction(3, 4)), ("c", Fraction(1, 12))]
        drawn = Counter(D._Sampler._draw(mock.Mock(randrange=lambda size, x=x: x), row)
                        for x in range(12))
        self.assertEqual(drawn, {"a": 2, "b": 9, "c": 1})

    def test_the_episodes(self) -> None:
        """Walks of the true model behind its own preconditions: at most thirty steps, ending at
        the goal, when nothing is allowed, or at the limit; a smaller size is a prefix; the true
        document explains every record; another seed and the test set differ."""
        ends = Counter()
        for i in (*range(0, 12), 20, 39):
            model = D.generated_model(i)
            g = Grounding(model.domain, model.problem)
            m = ReferenceModel(g)
            episodes = D.generated_training(i, 1, 40)
            for x in episodes:
                state = x.initial
                for t, offered in zip(x.transitions, x.offered):
                    self.assertFalse(g.is_goal(state))
                    self.assertEqual(t.pre, state)
                    self.assertEqual(offered, tuple(a.name for a in g.actions
                                                    if m.applicable(state, a)))
                    self.assertIn(t.action, offered)
                    state = t.post
                allowed = any(m.applicable(state, a) for a in g.actions)
                end = ("goal" if g.is_goal(state) else "none" if not allowed else "limit")
                self.assertEqual(len(x.transitions) == 30 or end != "limit", True)
                self.assertLessEqual(len(x.transitions), 30)
                self.assertFalse(any(x.refused))
                ends[end] += 1
            self.assertEqual(D.generated_training(i, 1, 15), episodes[:15])
            self.assertNotEqual(D.generated_training(i, 2, 40), episodes)
            self.assertNotEqual(D.generated_test(i, 40), episodes)
            start = S.start_model(model.document)
            score = S.score_document(start, S.Evidence(start, episodes), model.document)
            self.assertEqual(score.contradictions, 0)
        self.assertGreater(min(ends["goal"], ends["limit"]), 20)

    def test_one_training_set_serves_the_injections_of_a_model(self) -> None:
        """R1 and R3 leave every precondition as it is, so the calls allowed are the same."""
        def written(doc: dict) -> list:
            return [(s["preconditions"], s.get("negative_preconditions"))
                    for s in doc["domain"]["skills"]]
        for i in range(12):
            true = C.generated_document(i)
            for r in removals(true)[0]:
                if r.rule in (R1, R3):
                    self.assertEqual(written(r.document), written(true))


if __name__ == "__main__":
    unittest.main()
