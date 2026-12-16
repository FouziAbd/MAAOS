"""Thesis phase T8, subtask S2: the tabular baseline (`pomdp/tabular.py`).

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 5.

- A hand-built micro-dataset on CoopGrid-Wedge-PO with hand-computed T, Z, b0 and R rows (the
  goal-arrival term included); the no-op rows are the structure's; the `model` block binds the
  data.
- The defaults: an unvisited (state, action) stays put; an unvisited (action, post-state) reads
  uniformly over all observations.
- On the exploration data: the lists, terminals and discount are the structure's, every row sums
  to exactly 1, every number is a `Fraction`, the JSON form round-trips.
- The structure's numbers are not read: the true and the untrained structure give equal tables.
- It converges: on the pooled 20 x 500 wedge episodes every well-visited row is within the T7
  tolerance of the true tables (and the check rejects the untrained tables).
- The loud errors; the real loop (QMDP over the tabular tables, seeds 0-19, 0 faults).
- Opt-in (MAAOS_JULIA=1): the Julia reader accepts a tabular tables file.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import tempfile
import types
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Dict, List, Tuple

from app.assembly import assemble_loop
from domains import cooperative_grid_wedge_po as wedge
from domains.cooperative_grid_wedge_po.model import MODEL
from pomdp import (
    BeliefTrack,
    Grounding,
    PomdpServices,
    QmdpPolicy,
    Tables,
    compile_tables,
)
from pomdp.compile import NO_OP_SUFFIX, observation_text
from pomdp.fit import Episode, Transition
from pomdp.tabular import BASELINE, RewardRule, episodes_digest, reward_rule, tabular_tables
from runtime.policies import BeliefAwarePolicy
from shared.versioning import ModelVersion
from tests import t8_data
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED

REPO = pathlib.Path(__file__).resolve().parent.parent
STRUCTURE = compile_tables(DOMAIN, PROBLEM)
RULE = reward_rule(Grounding(DOMAIN, PROBLEM))
STEP, GOAL = Fraction(-1, 50), Fraction(2)
MIN_VISITS = 100

# ── literals and names of the wedge domain, for hand-built records ──────────────────────────
JAM = ("jammed", ("door",))
WEDGE = ("wedged", ("door",))
OPEN = ("open", ("door",))


def at(agent: str, place: str) -> Tuple[str, Tuple[str, ...]]:
    return ("at", (agent, place))


HANDLES = frozenset({at("A", "handle_left"), at("B", "handle_right")})
JAMMED = HANDLES | {JAM}
WEDGED = JAMMED | {WEDGE}
OPENED = HANDLES | {OPEN}
BEFORE = frozenset({at("A", "goal"), at("B", "handle_right"), OPEN})   # B one step from the goal
GOAL_STATE = frozenset({at("A", "goal"), at("B", "goal"), OPEN})
PULL = "CooperateOpen(A,door,B)"
ENTER_B = "Enter(B,door)"
GOTO_A = "Goto(A,handle_left)"
SHAKE = "ClearJam(A,handle_left,door)"


def obs(post: frozenset, status: str, indicator: str = "none") -> str:
    visible = frozenset(lit for lit in post if lit[0] in ("at", "open"))
    return observation_text(visible, (status, indicator), ("status", "indicator"))


def name(state: frozenset) -> str:
    return " ".join(sorted(f"{n}({','.join(a)})" for n, a in state)) or "{}"


S = {n: i for i, n in enumerate(STRUCTURE.states)}
A = {n: i for i, n in enumerate(STRUCTURE.actions)}
OB = {n: i for i, n in enumerate(STRUCTURE.observations)}

MICRO = (
    Episode(initial=frozenset(), transitions=(
        Transition(JAMMED, PULL, WEDGED, obs(WEDGED, "fail")),
        Transition(JAMMED, PULL, WEDGED, obs(WEDGED, "fail")),
    )),
    Episode(initial=frozenset({JAM}), transitions=(
        Transition(JAMMED, PULL, OPENED, obs(OPENED, "ok")),
        Transition(BEFORE, ENTER_B, GOAL_STATE, obs(GOAL_STATE, "ok")),
        Transition(BEFORE, ENTER_B, GOAL_STATE, obs(GOAL_STATE, "ok")),
        Transition(BEFORE, ENTER_B, BEFORE, obs(BEFORE, "fail")),
    )),
    Episode(initial=frozenset(), transitions=()),
)


def tabular(episodes, structure: Tables = STRUCTURE, label: str = "micro") -> Tables:
    return tabular_tables(structure, RULE, list(episodes), label=label)


def noop_row(tables: Tables, a: int, s: int) -> bool:
    return any(tables.states[sp].endswith(NO_OP_SUFFIX) for sp, _ in tables.T[a][s])


def executable_pairs(tables: Tables) -> List[Tuple[int, int]]:
    """(executed-copy state, action) pairs whose row executes the call."""
    return [(s, a) for s, n in enumerate(tables.states) if not n.endswith(NO_OP_SUFFIX)
            for a in range(len(tables.actions)) if not noop_row(tables, a, s)]


def joint(tables: Tables, s: int, a: int) -> Dict[Tuple[int, int], Fraction]:
    out: Dict[Tuple[int, int], Fraction] = defaultdict(Fraction)
    for sp, p in tables.T[a][s]:
        for o, q in tables.Z[a][sp]:
            out[(sp, o)] += Fraction(p) * Fraction(q)
    return out


def pooled() -> Tuple[Episode, ...]:
    return tuple(e for d in range(t8_data.STREAMS) for e in t8_data.stream(d, t8_data.EPISODES))


def outside(tables: Tables, truth: Tables, episodes) -> Tuple[int, List[tuple]]:
    """The T7 `_verdict` tolerance: rows with >= MIN_VISITS visits, learned joint P(s', o | s, a)
    of `tables` against `truth`'s, within 4 sqrt(p(1-p)/n) + 0.01 (p the true probability)."""
    visits: Counter = Counter((S[name(t.pre)], A[t.action]) for e in episodes
                              for t in e.transitions)
    checked, bad = 0, []
    for (s, a), n in visits.items():
        if n < MIN_VISITS:
            continue
        checked += 1
        learned, true = joint(tables, s, a), joint(truth, s, a)
        for event in set(learned) | set(true):
            p = float(true.get(event, 0))
            if abs(float(learned.get(event, 0)) - p) > 4 * math.sqrt(p * (1 - p) / n) + 0.01:
                bad.append((tables.states[s], tables.actions[a], event))
    return checked, bad


# ── the reward rule ─────────────────────────────────────────────────────────────────────────
class TestTheRewardRule(unittest.TestCase):
    def test_it_is_read_from_the_typed_problem(self):
        self.assertEqual(RULE.actions, STRUCTURE.actions)
        self.assertEqual((RULE.step, RULE.goal), (STEP, GOAL))
        shake_cost = dict(PROBLEM.rewards.skills)["ClearJam"]
        self.assertNotEqual(shake_cost, 0)
        for action, amount in zip(RULE.actions, RULE.amounts):
            with self.subTest(action=action):
                self.assertEqual(amount, shake_cost if action.startswith("ClearJam(") else 0)

    def test_a_rule_over_other_actions_is_refused(self):
        other = RewardRule(step=STEP, goal=GOAL, actions=RULE.actions[:-1],
                           amounts=RULE.amounts[:-1])
        with self.assertRaises(ValueError):
            tabular_tables(STRUCTURE, other, list(MICRO), label="x")


# ── 1. the micro-dataset, by hand ───────────────────────────────────────────────────────────
class TestTheMicroDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tabular(MICRO)

    def test_the_learned_transition_rows(self):
        t = self.t
        pull, enter = A[PULL], A[ENTER_B]
        expected_pull = ((S[name(OPENED)], Fraction(1, 3)), (S[name(WEDGED)], Fraction(2, 3)))
        self.assertEqual(t.T[pull][S[name(JAMMED)]], tuple(sorted(expected_pull)))
        # the no-op copy of the pre-state shares the row
        self.assertEqual(t.T[pull][S[name(JAMMED) + NO_OP_SUFFIX]], tuple(sorted(expected_pull)))
        expected_enter = ((S[name(GOAL_STATE)], Fraction(2, 3)), (S[name(BEFORE)], Fraction(1, 3)))
        self.assertEqual(t.T[enter][S[name(BEFORE)]], tuple(sorted(expected_enter)))

    def test_the_learned_observation_rows(self):
        t = self.t
        pull, enter = A[PULL], A[ENTER_B]
        self.assertEqual(t.Z[pull][S[name(WEDGED)]], ((OB[obs(WEDGED, "fail")], Fraction(1)),))
        self.assertEqual(t.Z[pull][S[name(OPENED)]], ((OB[obs(OPENED, "ok")], Fraction(1)),))
        self.assertEqual(t.Z[enter][S[name(GOAL_STATE)]], ((OB[obs(GOAL_STATE, "ok")], Fraction(1)),))
        self.assertEqual(t.Z[enter][S[name(BEFORE)]], ((OB[obs(BEFORE, "fail")], Fraction(1)),))

    def test_the_initial_distribution(self):
        self.assertEqual(self.t.b0, ((S["{}"], Fraction(2, 3)), (S["jammed(door)"], Fraction(1, 3))))

    def test_the_rewards_follow_the_compilers_rule_with_the_learned_arrival(self):
        t = self.t
        self.assertEqual(t.R[S[name(BEFORE)]][A[ENTER_B]], STEP + GOAL * Fraction(2, 3))
        self.assertEqual(t.R[S[name(BEFORE) + NO_OP_SUFFIX]][A[ENTER_B]],
                         STEP + GOAL * Fraction(2, 3))
        self.assertEqual(STRUCTURE.R[S[name(BEFORE)]][A[ENTER_B]], STEP + GOAL)   # the truth: 1
        self.assertEqual(t.R[S[name(JAMMED)]][A[PULL]], STEP)
        shake_cost = dict(PROBLEM.rewards.skills)["ClearJam"]
        self.assertEqual(t.R[S[name(JAMMED)]][A[SHAKE]], STEP + shake_cost)    # unvisited

    def test_the_no_op_rows_are_the_structures(self):
        t, checked = self.t, 0
        for a in range(len(t.actions)):
            for s in range(len(t.states)):
                if noop_row(STRUCTURE, a, s):
                    checked += 1
                    self.assertEqual(t.T[a][s], STRUCTURE.T[a][s])
                    self.assertEqual(t.R[s][a], STRUCTURE.R[s][a])
                if t.states[s].endswith(NO_OP_SUFFIX):
                    self.assertEqual(t.Z[a][s], STRUCTURE.Z[a][s])
        self.assertGreater(checked, 0)
        self.assertEqual(t.terminals, STRUCTURE.terminals)
        self.assertEqual(t.discount, STRUCTURE.discount)

    def test_the_model_block(self):
        self.assertEqual(dict(self.t.model), {
            "baseline": BASELINE, "label": "micro", "episodes": "3",
            "episodes_digest": episodes_digest(MICRO), "rewards": RULE.canonical()})
        self.assertEqual(len(self.t.model["episodes_digest"]), 64)

    def test_the_digest_changes_with_the_data(self):
        base = episodes_digest(MICRO)
        self.assertEqual(base, episodes_digest(list(MICRO)))
        changed = (MICRO[0], MICRO[1], Episode(initial=frozenset({JAM}), transitions=()))
        self.assertNotEqual(base, episodes_digest(changed))
        self.assertNotEqual(base, episodes_digest(MICRO[:2]))
        self.assertNotEqual(base, episodes_digest((MICRO[1], MICRO[0], MICRO[2])))
        self.assertNotEqual(tabular(MICRO).model, tabular(changed).model)
        self.assertNotEqual(tabular(MICRO).model, tabular(MICRO, label="other").model)


# ── 2. the defaults ─────────────────────────────────────────────────────────────────────────
class TestTheDefaults(unittest.TestCase):
    def test_an_unvisited_state_action_stays_put(self):
        t = tabular(MICRO)
        goto = A[GOTO_A]
        self.assertEqual(t.T[goto][S["{}"]], ((S["{}"], Fraction(1)),))
        self.assertEqual(t.T[goto][S["{} [no-op]"]], ((S["{}"], Fraction(1)),))
        self.assertEqual(STRUCTURE.T[goto][S["{}"]], ((S["at(A,handle_left)"], Fraction(1)),))

    def test_an_unvisited_post_state_reads_uniformly(self):
        t = tabular(MICRO)
        uniform = tuple((o, Fraction(1, len(t.observations))) for o in range(len(t.observations)))
        self.assertEqual(t.Z[A[GOTO_A]][S["at(A,handle_left)"]], uniform)
        self.assertEqual(t.Z[A[PULL]][S[name(JAMMED)]], uniform)

    def test_every_unvisited_executable_pair_stays_put(self):
        t = tabular(MICRO)
        visited = {(S[name(tr.pre)], A[tr.action]) for e in MICRO for tr in e.transitions}
        unvisited = [(s, a) for s, a in executable_pairs(t) if (s, a) not in visited]
        self.assertEqual(len(unvisited), len(executable_pairs(t)) - 2)
        for s, a in unvisited:
            self.assertEqual(t.T[a][s], ((s, Fraction(1)),))
            self.assertEqual(t.T[a][S[t.states[s] + NO_OP_SUFFIX]], ((s, Fraction(1)),))

    def test_no_episodes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one episode"):
            tabular(())


# ── 3. on the exploration data ──────────────────────────────────────────────────────────────
class TestOnTheExplorationData(unittest.TestCase):
    def test_well_formed_and_exact(self):
        for n in (5, 500):
            with self.subTest(n=n):
                t = tabular(t8_data.stream(0, n), label=f"d00-n{n}")
                for what in ("states", "actions", "observations", "terminals", "discount"):
                    self.assertEqual(getattr(t, what), getattr(STRUCTURE, what))
                rows = [row for rows in t.T for row in rows] + [row for rows in t.Z for row in rows]
                for row in rows + [t.b0]:
                    self.assertTrue(all(isinstance(p, Fraction) and p > 0 for _, p in row))
                    self.assertEqual(sum(p for _, p in row), 1)
                self.assertTrue(all(isinstance(r, Fraction) for row in t.R for r in row))
                self.assertIsInstance(t.discount, Fraction)
                back = Tables.from_json(json.loads(t.dumps()))
                self.assertEqual(back.dumps(), t.dumps())
                self.assertEqual((back.states, back.actions, back.observations),
                                 (t.states, t.actions, t.observations))
                self.assertEqual(back.model, t.model)

    def test_coverage_of_the_executable_pairs(self):
        """Measured: 43, 69 and 69 of the 69 executable (state, action) pairs are visited at
        N = 5, 100 and 500 of stream 0."""
        pairs = set(executable_pairs(STRUCTURE))
        self.assertEqual(len(pairs), 69)
        for n, expected in ((5, 43), (100, 69), (500, 69)):
            visited = {(S[name(t.pre)], A[t.action]) for e in t8_data.stream(0, n)
                       for t in e.transitions}
            self.assertLessEqual(visited, pairs)
            self.assertEqual(len(visited), expected, n)


# ── 4. the structure's numbers are not read ────────────────────────────────────────────────
class TestTheStructuresNumbersAreNotRead(unittest.TestCase):
    def test_the_true_and_the_untrained_structure_give_equal_tables(self):
        untrained = compile_tables(UNTRAINED, PROBLEM)
        self.assertNotEqual(untrained.T, STRUCTURE.T)
        self.assertNotEqual(untrained.model, STRUCTURE.model)
        for episodes in (MICRO, t8_data.stream(0, 100)):
            self.assertEqual(tabular(episodes, untrained), tabular(episodes, STRUCTURE))

    def test_a_structure_read_from_json_is_refused_as_inexact(self):
        with self.assertRaises(ValueError):
            tabular(MICRO, wedge.true_tables())


# ── 5. it converges ─────────────────────────────────────────────────────────────────────────
class TestItConverges(unittest.TestCase):
    def test_every_well_visited_row_is_within_the_t7_tolerance(self):
        episodes = pooled()
        t = tabular(episodes, label="pooled")
        checked, bad = outside(t, STRUCTURE, episodes)
        self.assertEqual(bad, [])
        self.assertGreaterEqual(checked, 60)
        # the check has power: the untrained tables are outside it
        _, wrong = outside(compile_tables(UNTRAINED, PROBLEM), STRUCTURE, episodes)
        self.assertGreater(len(wrong), 0)


# ── 6. the loud errors ──────────────────────────────────────────────────────────────────────
class TestTheLoudErrors(unittest.TestCase):
    def assertRefused(self, *transitions: Transition, initial: frozenset = frozenset(),
                      message: str):
        with self.assertRaisesRegex(ValueError, message):
            tabular([Episode(initial=initial, transitions=tuple(transitions))])

    def test_unknown_names(self):
        self.assertRefused(Transition(JAMMED, "Fly(A)", WEDGED, obs(WEDGED, "fail")),
                           message="action")
        self.assertRefused(Transition(JAMMED, PULL, WEDGED, "a sound"), message="observation")
        self.assertRefused(Transition(JAMMED | {("broken", ("door",))}, PULL, WEDGED,
                                      obs(WEDGED, "fail")), message="state")
        self.assertRefused(Transition(JAMMED, PULL, WEDGED | {OPEN}, obs(WEDGED, "fail")),
                           message="state")
        self.assertRefused(initial=frozenset({WEDGE}), message="state")

    def test_a_transition_on_a_no_op_row(self):
        # nobody holds a handle: the pull is rejected
        self.assertRefused(Transition(frozenset(), PULL, frozenset(), obs(frozenset(), "fail")),
                           message="no-op row")
        # a goal row
        self.assertRefused(Transition(GOAL_STATE, ENTER_B, GOAL_STATE, obs(GOAL_STATE, "ok")),
                           message="no-op row")


# ── 7. through the real loop ────────────────────────────────────────────────────────────────
class TestThroughTheRealLoop(unittest.TestCase):
    def test_qmdp_over_the_tabular_tables_of_500_episodes(self):
        """Measured on seeds 0-19: 19 goal_reached, 1 budget_exhausted, 0 halted; 0 faults,
        0 discrepancies."""
        t = tabular(t8_data.stream(0, 500), label="d00-n500")
        planner = QmdpPolicy.solve(t)
        outcomes: Counter = Counter()
        faults = discrepancies = 0
        for seed in range(20):
            bound = wedge.binding(t)
            services = PomdpServices(wedge.twin_services(), bound, planner,
                                     model_version=ModelVersion(1, "t8-tabular-d00-n500"))
            loop = assemble_loop(wedge.DOMAIN, policy=BeliefAwarePolicy(),
                                 environment=wedge.make_environment(seed=seed),
                                 domain=services, symbolic_track=BeliefTrack(bound, MODEL.project))
            result = loop.run()
            outcomes[result.outcome.value] += 1
            faults += sum(len(entry.faults) for entry in result.history.entries)
            discrepancies += len(result.discrepancies)
        self.assertEqual(faults, 0)
        self.assertEqual(discrepancies, 0)
        self.assertEqual(outcomes, Counter({"goal_reached": 19, "budget_exhausted": 1}))


# ── 13. the module name ─────────────────────────────────────────────────────────────────────
class TestTheModuleName(unittest.TestCase):
    def test_pomdp_tabular_is_the_module(self):
        import pomdp
        import pomdp.tabular as module
        self.assertIsInstance(module, types.ModuleType)
        self.assertIs(pomdp.tabular, module)
        self.assertIs(module.tabular_tables, pomdp.tabular_tables)
        self.assertIs(module.reward_rule, pomdp.reward_rule)


# ── 14. opt-in: the Julia reader ────────────────────────────────────────────────────────────
@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to read with Julia")
class TestTheJuliaReaderAcceptsTabularTables(unittest.TestCase):
    def test_compile_tabular_reads_it(self):
        julia = os.environ.get("MAAOS_JULIA_BIN", "julia")
        t = tabular(t8_data.stream(0, 5), label="d00-n5")
        with tempfile.TemporaryDirectory() as scratch:
            path = pathlib.Path(scratch) / "tabular.tables.json"
            path.write_text(t.dumps(), encoding="utf-8")
            done = subprocess.run(
                [julia, "--project=julia", "-e",
                 'include("julia/compile_tabular.jl"); m, (S, A, O), _ = compile_tabular(ARGS[1]);'
                 ' println(length(S), " ", length(A), " ", length(O))', str(path)],
                cwd=REPO, capture_output=True, text=True, timeout=1800)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(),
                         [str(len(t.states)), str(len(t.actions)), str(len(t.observations))])


if __name__ == "__main__":
    unittest.main()
