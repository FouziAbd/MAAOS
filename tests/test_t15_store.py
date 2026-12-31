"""T15 S5a: `pomdp.store` (ADR T15, decision 9.2; subtask S5, acceptance criteria 1 and 2).

The boundary is tested on the serialised view and on the object a learner is given: what differs
between two episodes only in hidden states, seeds or replay metadata leaves the view's bytes as
they are, and nothing that is reachable from the view is a path, a store or a hidden state.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any, List, Set, Tuple
from unittest import mock

from pomdp import store as S
from pomdp.binding import TableBinding
from pomdp.fit import Episode, Transition
from pomdp.ground import literal_text
from runtime.loop import EpisodeOutcome
from tests import t12_corpus as C
from tests import t13_data as D

HANDLE, GOAL = ("at", ("A", "handle_left")), ("at", ("A", "goal"))
OPEN, JAMMED = ("open", ("door",)), ("jammed", ("door",))
FREE: frozenset = frozenset()
HIDDEN: frozenset = frozenset({JAMMED})
CALLS = ("Goto(A,handle_left)", "Goto(A,goal)")


def step(pre: frozenset, call: str, post: frozenset, visible: frozenset, status: str = "success",
         **more: Any) -> S.RecordedStep:
    ok = "ok" if status == "success" else "fail"
    return S.RecordedStep(CALLS, call, pre, post, visible, (("status", ok), ("indicator", "none")),
                          status, (), **more)


def episode(hidden: frozenset = FREE, position: int = 0, **more: Any) -> S.RecordedEpisode:
    """Two calls with the public history fixed; `hidden` is in every full state."""
    first, second = hidden | {HANDLE}, hidden | {GOAL}
    given = dict(
        position=position, kind=S.EXPLORATION, model=0, initial=hidden,
        steps=(step(hidden, CALLS[0], first, frozenset({HANDLE})),
               step(first, CALLS[1], second, frozenset({GOAL}))),
        end="budget_exhausted", unit="wedge/u0", stream=0, start="start-7", backend_seed=8_000_017,
        exploration_seed=9_000_017, deployment="ab" * 32, path="units/u0/current.json",
        reason="the budget is spent", returned=Fraction(-1, 25), seconds=0.25)
    return S.RecordedEpisode(**{**given, **more})  # type: ignore[arg-type]


def faulted(position: int = 0) -> S.RecordedEpisode:
    """The second call reached the backend and its outcome could not be read."""
    e = episode(position=position)
    return dataclasses.replace(e, steps=e.steps[:1], end=S.FAULTED, censored=S.Censored(
        CALLS[1], e.steps[0].post, None, "backend_api_exception", "execute", "socket closed"))


class TestTheRefusalOfALostAttempt(unittest.TestCase):

    def test_it_is_kept_on_disk(self) -> None:
        """What the backend said of a censored attempt, or that nothing is known, is what a new
        process reads."""
        for said in (True, False, None):
            e = faulted()
            assert e.censored is not None
            kept = dataclasses.replace(e.censored, refused=said)
            self.assertIs(kept.to_json()["refused"], said)
            again = S.Censored.from_json(json.loads(json.dumps(kept.to_json())))
            self.assertEqual(again, kept)
            self.assertIs(again.refused, said)


def view_of(*episodes: S.RecordedEpisode) -> S.ObservationView:
    return S.ObservationView(tuple(S.separate(e)[0] for e in episodes))


# ── criterion 2: the information boundary ───────────────────────────────────────────────────
class TestBoundary(unittest.TestCase):

    def test_the_same_public_history_gives_the_same_bytes(self) -> None:
        plain = episode()
        other = episode(HIDDEN, unit="wedge/u9", stream=3, start="start-1", backend_seed=1,
                        exploration_seed=None, deployment=None, path="elsewhere",
                        reason="another reason", returned=Fraction(2), seconds=9.0)
        other = dataclasses.replace(other, steps=tuple(dataclasses.replace(
            s, failure="state_changed", messages=("the door is jammed",)) for s in other.steps))
        self.assertEqual(view_of(plain).dumps(), view_of(other).dumps())
        self.assertNotEqual(S.separate(plain)[1], S.separate(other)[1])
        self.assertNotEqual(S.separate(plain)[2], S.separate(other)[2])

    def test_a_censored_attempt_shows_only_as_the_end_code(self) -> None:
        """What was attempted and what could be read of it differ; the view does not."""
        first = faulted()
        assert first.censored is not None
        second = dataclasses.replace(first, censored=dataclasses.replace(
            first.censored, call=CALLS[0], post=HIDDEN, message="something else"))
        self.assertEqual(view_of(first).dumps(), view_of(second).dumps())
        self.assertEqual(view_of(first).episodes[0].end, S.FAULTED)
        self.assertEqual(len(view_of(first).episodes[0].steps), 1)

    def test_different_visible_positions_give_different_views(self) -> None:
        """The channel symbols are the same; the visible literals and the door are public."""
        seen = [frozenset({HANDLE}), FREE, frozenset({HANDLE, OPEN})]
        views = set()
        for visible in seen:
            e = episode()
            e = dataclasses.replace(e, steps=(dataclasses.replace(e.steps[0], visible=visible),
                                              e.steps[1]))
            self.assertEqual(e.steps[0].symbols, episode().steps[0].symbols)
            views.add(view_of(e).dumps())
        self.assertEqual(len(views), len(seen))

    def test_the_canonical_name_round_trips(self) -> None:
        """Every observation of 40 development episodes of each door domain, through the domain's
        own encoder and binding, the view, its text and back: the name is the one the learner's
        records had before."""
        for domain in ("wedge", "jam"):
            names = 0
            setup = D.t8_data.SETUPS[domain]
            binding = setup.package.binding(setup.untrained_tables())
            self.assertIsInstance(binding, TableBinding)
            gate = D.StartGate(C.base_document(domain))
            for e in D.direct_stream("development", domain, gate, 0, 40):
                for t in e.transitions:
                    s = self.observed(t.observation)
                    again = S.ObservedStep.from_json(json.loads(json.dumps(s.to_json())))
                    self.assertEqual(again.observation, t.observation)
                    self.assertEqual(tuple(c for c, _ in s.symbols), binding.channels)
                    names += 1
            self.assertGreater(names, 100)

    @staticmethod
    def observed(name: str) -> S.ObservedStep:
        """An observation name taken apart by this test."""
        seen, heard = name.split(" | ")
        literals = []
        for word in seen.split() if seen != "{}" else ():
            predicate, _, rest = word[:-1].partition("(")
            literals.append((predicate, tuple(rest.split(","))))
        assert sorted(literal_text(x) for x in literals) == seen.split() or seen == "{}"
        symbols = tuple((p.split("=")[0], p.split("=")[1]) for p in heard.split())
        return S.ObservedStep(("Goto(A,goal)",), "Goto(A,goal)", tuple(sorted(literals)), symbols,
                              "success", ())

    def test_nothing_reachable_from_the_view_is_hidden(self) -> None:
        """Walk every attribute of the object a learner is given: only the view's own classes,
        words, counts and tuples; and none of the values that the other two stores hold."""
        with tempfile.TemporaryDirectory() as root:
            store = S.EvidenceStore(Path(root) / "learner")
            recorded = [episode(HIDDEN, 0), dataclasses.replace(faulted(1), initial=FREE)]
            for e in recorded:
                store.append(*S.separate(e)[:2])
            view = store.view()
        reached: List[Any] = []
        waiting: List[Any] = [view]
        seen: Set[int] = set()
        while waiting:
            x = waiting.pop()
            if id(x) in seen:
                continue
            seen.add(id(x))
            reached.append(x)
            if isinstance(x, tuple):
                waiting += list(x)
            elif dataclasses.is_dataclass(x):
                self.assertIn(type(x), (S.ObservationView, S.ObservedEpisode, S.ObservedStep))
                self.assertEqual(set(vars(x)), {f.name for f in dataclasses.fields(x)})
                waiting += list(vars(x).values())
            else:
                self.assertIn(type(x), (str, int))
        words = {x for x in reached if isinstance(x, str)}
        numbers = {x for x in reached if isinstance(x, int)}
        self.assertEqual(numbers, {0, 1})                       # positions and model ordinals
        self.assertFalse({"jammed", "wedge/u0", "start-7", "socket closed"} & words)
        self.assertFalse([w for w in words if "/" in w or "\\" in w or w.isdigit()])

    def test_the_fields_of_the_view_are_a_closed_list(self) -> None:
        """A new field of the view is a decision, not a side effect."""
        self.assertEqual([f.name for f in dataclasses.fields(S.ObservedStep)],
                         ["offered", "call", "visible", "symbols", "status", "discrepancies"])
        self.assertEqual([f.name for f in dataclasses.fields(S.ObservedEpisode)],
                         ["position", "kind", "model", "steps", "end"])
        self.assertEqual([f.name for f in dataclasses.fields(S.ObservationView)], ["episodes"])

    def test_free_text_does_not_pass(self) -> None:
        good = S.separate(episode())[0].steps[0]
        for change in ({"status": "the door is jammed"}, {"discrepancies": ("it failed",)},
                       {"symbols": (("status", "ok because"),)}, {"symbols": (("a b", "ok"),)},
                       {"visible": (("at", ("A", "seed 17")),)}, {"visible": (HANDLE, GOAL)},
                       {"call": "Goto(A, goal)", "offered": ("Goto(A, goal)",)},
                       {"call": "Enter(A)"}, {"offered": (CALLS[0], CALLS[0])},
                       {"symbols": (("status", "ok"), ("status", "ok"))}):
            with self.assertRaises(S.StoreError, msg=str(change)):
                dataclasses.replace(good, **change)  # type: ignore[arg-type]
        for change in ({"end": "stopped at seed 17"}, {"kind": "u0"}, {"position": -1},
                       {"model": True}):
            with self.assertRaises(S.StoreError, msg=str(change)):
                dataclasses.replace(S.separate(episode())[0], **change)  # type: ignore[arg-type]
        data = S.separate(episode())[0].to_json()
        with self.assertRaises(S.StoreError):
            S.ObservedEpisode.from_json({**data, "seed": 1})
        with self.assertRaises(S.StoreError):
            S.ObservedStep.from_json({**data["steps"][0], "message": "x"})

    def test_the_end_codes_are_those_of_the_loop(self) -> None:
        self.assertEqual(S.ENDS, tuple(str(x.value) for x in EpisodeOutcome))


# ── criterion 1: the records ────────────────────────────────────────────────────────────────
class TestRecords(unittest.TestCase):

    def test_a_state_follows_from_the_one_before(self) -> None:
        states = S.separate(episode())[1]
        broken = dataclasses.replace(states.steps[1], pre=HIDDEN)
        for change in ({"steps": (states.steps[0], broken)}, {"initial": HIDDEN},
                       {"initial": None}):
            with self.assertRaises(S.StoreError):
                dataclasses.replace(states, **change)  # type: ignore[arg-type]

    def test_the_complete_flag(self) -> None:
        _, states, replay = S.separate(faulted())
        self.assertEqual([s.complete for s in states.steps], [True, False])
        self.assertIsNone(states.steps[1].post)
        self.assertEqual(len(states.complete), 1)
        self.assertEqual([c.fault for c in replay.censored], ["backend_api_exception"])
        with self.assertRaises(S.StoreError):                   # nothing follows the fault
            dataclasses.replace(states, steps=(states.steps[1], states.steps[0]))
        with self.assertRaises(S.StoreError):
            dataclasses.replace(states.steps[0], complete=False)
        with self.assertRaises(S.StoreError):
            dataclasses.replace(states.steps[1], complete=True)

    def test_every_record_is_read_back(self) -> None:
        for e in (episode(), episode(HIDDEN), faulted()):
            view, states, replay = S.separate(e)
            for x in (view, states, replay):
                again = type(x).from_json(json.loads(json.dumps(x.to_json())))
                self.assertEqual(again, x)

    def test_the_episode_of_the_harness_is_read_back(self) -> None:
        """Through the bytes of a file (A.13, 1): the same episode, so the same three records. A field
        that is missing or too many is refused, in the episode and in a step."""
        for e in (episode(), episode(HIDDEN), faulted(), episode(returned=None, initial=None, steps=())):
            data = json.loads(json.dumps(e.to_json()))
            again = S.RecordedEpisode.from_json(data)
            self.assertEqual((again, S.separate(again)), (e, S.separate(e)))
            self.assertEqual(again.to_json(), e.to_json())
            for part, read in ((data, S.RecordedEpisode), *((s, S.RecordedStep) for s in data["steps"])):
                for wrong in (*({k: v for k, v in part.items() if k != name} for name in part),
                              {**part, "more": 1}):
                    with self.assertRaises(S.StoreError):
                        read.from_json(wrong)

    def test_the_evidence_of_the_learner(self) -> None:
        """The complete records, with the observation names of the view; the incomplete attempt
        apart; an episode whose reset was not read is no evidence and shifts the places."""
        lost = dataclasses.replace(episode(position=0), initial=None, steps=(), end=S.FAULTED)
        parts = [S.separate(e) for e in (lost, episode(HIDDEN, 1), faulted(2))]
        view = S.ObservationView(tuple(p[0] for p in parts))
        states = [p[1] for p in parts]
        first, second = S.learning_episodes(view, states)
        at_handle = "at(A,handle_left) | status=ok indicator=none"
        self.assertEqual(first, Episode(HIDDEN, (
            Transition(HIDDEN, CALLS[0], HIDDEN | {HANDLE}, at_handle),
            Transition(HIDDEN | {HANDLE}, CALLS[1], HIDDEN | {GOAL},
                       "at(A,goal) | status=ok indicator=none"))))
        self.assertEqual(second, Episode(FREE, (
            Transition(FREE, CALLS[0], frozenset({HANDLE}), at_handle),)))
        self.assertEqual(S.missing_attempts(states), ((1, frozenset({HANDLE}), CALLS[1]),))

    def test_the_two_stores_must_agree(self) -> None:
        view, states, _ = S.separate(episode())
        fewer = dataclasses.replace(view, steps=view.steps[:1])
        elsewhere = dataclasses.replace(states, position=1)
        ended = dataclasses.replace(S.separate(faulted())[0], end="goal_reached")
        for v, p in ((fewer, states), (view, elsewhere), (ended, S.separate(faulted())[1])):
            with self.assertRaises(S.StoreError):
                S.learning_episodes(S.ObservationView((v,)), [p])
        with self.assertRaises(S.StoreError):
            S.learning_episodes(S.ObservationView((view,)), [])

    def test_it_gives_the_records_of_a_real_stream(self) -> None:
        """Ten development episodes through the stores are the evidence they were."""
        given = D.direct_stream("development", "wedge", D.StartGate(C.base_document("wedge")), 0,
                                10)
        view, states = [], []
        for i, e in enumerate(given):
            view.append(S.ObservedEpisode(i, S.EXPLORATION, 0, tuple(dataclasses.replace(
                TestBoundary.observed(t.observation), call=t.action, offered=(t.action,))
                for t in e.transitions), "budget_exhausted"))
            states.append(S.PrivilegedEpisode(i, e.initial, tuple(
                S.PrivilegedStep(t.action, t.pre, t.post, True) for t in e.transitions)))
        found = S.learning_episodes(S.ObservationView(tuple(view)), states)
        self.assertEqual([(e.initial, e.transitions) for e in found],
                         [(e.initial, tuple(Transition(t.pre, t.action, t.post, t.observation)
                                            for t in e.transitions)) for e in given])


# ── on disk ─────────────────────────────────────────────────────────────────────────────────
class TestOnDisk(unittest.TestCase):

    def setUp(self) -> None:
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.root = Path(held.name)
        self.store = S.EvidenceStore(self.root / "learner")

    def add(self, *episodes: S.RecordedEpisode) -> None:
        for e in episodes:
            self.store.append(*S.separate(e)[:2])

    def test_append_and_read(self) -> None:
        self.assertEqual((len(self.store), self.store.view().episodes, self.store.states()),
                         (0, (), ()))
        given = [episode(FREE, 0), episode(HIDDEN, 1), faulted(2)]
        self.add(*given)
        again = S.EvidenceStore(self.root / "learner")
        self.assertEqual(len(again), 3)
        self.assertEqual(again.view(), view_of(*given))
        self.assertEqual(again.states(), tuple(S.separate(e)[1] for e in given))

    def test_it_is_append_only(self) -> None:
        self.add(episode())
        before = (self.root / "learner" / "observations.jsonl").read_bytes()
        for position in (0, 2):
            with self.assertRaises(S.StoreError):
                self.add(episode(position=position))
        self.add(episode(HIDDEN, 1))
        after = (self.root / "learner" / "observations.jsonl").read_bytes()
        self.assertTrue(after.startswith(before))
        self.assertFalse([n for n in dir(S.EvidenceStore) if not n.startswith("_") and n not in (
            "append", "mark", "marks", "states", "verify", "view")])

    def test_an_interrupted_append(self) -> None:
        """At every byte of the two writes: the store has the episodes it had, and the same
        append then completes it."""
        self.add(episode())
        folder = self.root / "learner"
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        self.add(episode(HIDDEN, 1))
        after = {p.name: p.read_bytes() for p in folder.iterdir()}
        order = ("states.jsonl", "observations.jsonl")
        for k, name in enumerate(order):
            new = after[name][len(before[name]):]
            for cut in {0, 1, len(new) // 2, len(new) - 1}:
                for other in order:
                    done = order.index(other) < k
                    (folder / other).write_bytes((after if done else before)[other])
                (folder / name).write_bytes(before[name] + new[:cut])
                store = S.EvidenceStore(folder)
                self.assertEqual((len(store), store.view()), (1, view_of(episode())))
                self.assertEqual(len(store.states()), 1)
                store.append(*S.separate(episode(HIDDEN, 1))[:2])
                self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, after)

    def test_an_append_that_is_not_durable(self) -> None:
        """Another reader sees it at once. It is on the disk with the next durable one, or with
        `settle`; a journal without a file has nothing to settle."""
        journal, synced = S.Journal(self.root / "j.jsonl"), []
        journal.settle()
        self.assertFalse(journal.path.exists())
        journal.append({"n": 0})
        with mock.patch("os.fsync", synced.append):
            journal.append({"n": 1}, durable=False)
            self.assertEqual((len(synced), S.Journal(journal.path).read()),
                             (0, ({"n": 0}, {"n": 1})))
            journal.settle()
            self.assertEqual(len(synced), 1)
            journal.append({"n": 2})
            self.assertEqual(len(synced), 2)
        self.assertEqual(len(S.Journal(journal.path)), 3)

    def test_an_interrupted_append_is_not_completed_by_another_episode(self) -> None:
        folder = self.root / "learner"
        self.add(episode())
        first = (folder / "observations.jsonl").read_bytes()
        self.add(episode(HIDDEN, 1))
        (folder / "observations.jsonl").write_bytes(first)
        with self.assertRaises(S.StoreError):
            self.add(episode(FREE, 1))

    def test_the_digest_at_each_look(self) -> None:
        self.add(episode())
        first = self.store.mark(0)
        self.assertEqual(first, self.store.mark(0))             # the look is decided again
        self.assertEqual(first.observations, S.hashlib.sha256(view_of(
            episode()).dumps()).hexdigest())
        self.add(episode(HIDDEN, 1))
        second = self.store.mark(1)
        self.assertEqual((first.episodes, second.episodes), (1, 2))
        self.assertEqual(self.store.marks(), (first, second))
        with self.assertRaises(S.StoreError):                   # the evidence moved on
            self.store.mark(0)
        with self.assertRaises(S.StoreError):
            S.EvidenceStore(self.root / "learner").mark(0)
        self.store.verify()

    def test_a_change_of_the_past_is_found(self) -> None:
        self.add(episode(), episode(HIDDEN, 1))
        self.store.mark(0)
        for name in ("observations.jsonl", "states.jsonl"):
            path = self.root / "learner" / name
            kept = path.read_bytes()
            path.write_bytes(kept.replace(b"handle_left", b"handle_lefT", 1))
            with self.assertRaises(S.StoreError):
                self.store.verify()
            path.write_bytes(kept)
        self.store.verify()

    def test_a_line_that_is_not_canonical_is_refused(self) -> None:
        journal = S.Journal(self.root / "x.jsonl")
        journal.append({"b": 1, "a": [1, 2]})
        self.assertEqual(journal.read(), ({"a": [1, 2], "b": 1},))
        (self.root / "x.jsonl").write_bytes(b'{"b": 1, "a": [1, 2]}\n')
        with self.assertRaises(S.StoreError):
            journal.read()
        with self.assertRaises(S.StoreError):
            journal.digest(2)

    def test_the_replay_store_is_apart(self) -> None:
        """No attribute of the learner's store leads to it, and it is not in its folder."""
        replay = S.ReplayStore(self.root / "replay")
        for e in (episode(), faulted(1)):
            view, states, record = S.separate(e)
            self.store.append(view, states)
            replay.append(record)
        self.assertEqual(S.ReplayStore(self.root / "replay").records(),
                         tuple(S.separate(e)[2] for e in (episode(), faulted(1))))
        self.assertEqual(len(replay.digest()), 64)
        named = {str(j.path) for j in vars(self.store).values()}
        self.assertEqual({Path(p).parent for p in named}, {self.root / "learner"})
        held = b"".join(p.read_bytes() for p in (self.root / "learner").iterdir())
        for word in (b"8000017", b"9000017", b"start-7", b"socket closed", b"wedge/u0", b"-1/25"):
            self.assertNotIn(word, held)


class TestModule(unittest.TestCase):

    def test_it_imports_only_the_standard_library_shared_and_pomdp(self) -> None:
        source = Path(S.__file__).read_text(encoding="utf-8")
        roots: Tuple[str, ...] = ()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots += tuple(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots += ((node.module or "").split(".")[0],)
        self.assertLessEqual(set(roots), set(sys.stdlib_module_names) | {"shared", "pomdp"})
        self.assertFalse({"time", "datetime", "random", "importlib"} & set(roots))


if __name__ == "__main__":
    unittest.main()
