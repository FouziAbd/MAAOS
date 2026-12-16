"""Thesis phase T8, subtask S1: the parameter fitter (`pomdp/fit.py`) and the exploration data
(`tests/t8_data.py`); gate G-F items 1 and 2 (`docs/thesis/THESIS_IMPLEMENTATION.md`).

ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decisions 1-4 and 10 (stage A).

- Hand-built micro-datasets on CoopGrid-Wedge-PO with hand-computed counts and exact values.
- THE ORACLE: a hand-written, domain-specific counter (plain literal checks on the records; it
  uses nothing of `pomdp.fit` but the record types) equals the fitter's counts for every
  parameter, stream d in 0..19 and N in {5, 10, 20, 50, 100, 200, 500} on the wedge domain, and
  on CoopGrid-Jam-PO for 2 streams at N in {20, 200}, with 0 unexplained samples; a wrong counter
  and a perturbed dataset are detected.
- A fitted IR differs from the true IR only in parameter values and version stamps; its tables
  have the true tables' states, actions and observations and equal the reference evaluator.
- The value rule and its flags; unidentified, unexplained and constant-probability samples.
- The recorder: an episode recorded through the loop is what the trace and the log say; a
  misaligned log raises.
- GATE ITEM 2: on the pooled 20 x 500 wedge exploration episodes every value is within 0.02 of
  the true value.
"""
from __future__ import annotations

import dataclasses
import types
import unittest
from fractions import Fraction
from typing import Dict, Iterable, List, Tuple

from pomdp import compile_tables
from pomdp.compile import observation_text
from pomdp.fit import Episode, Transition, fit_parameters
from shared.skill_ir import (
    ActionSignature,
    ChannelObservations,
    Bernoulli,
    BetaPrior,
    DomainIR,
    Effect,
    HiddenPrior,
    ObjectDecl,
    ObservationCase,
    ObservationChannelDecl,
    Outcome,
    OutcomeCase,
    ParameterDecl,
    Predicate,
    PredicateDecl,
    ProblemIR,
    RewardModel,
    SkillIR,
)
from shared.versioning import ModelVersion, Provenance
from tests import t8_data
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PARAMETERS, PROBLEM

NS = (5, 10, 20, 50, 100, 200, 500)
VERSION = ModelVersion(revision=1, label="coopgrid-wedge-po-fit-u-d00-n100")
WEDGE_CHANNELS = ("status", "indicator")

# ── literals of the wedge domain, for hand-built records ───────────────────────────────────
JAM = ("jammed", ("door",))
WEDGE = ("wedged", ("door",))
OPEN = ("open", ("door",))


def at(agent: str, place: str) -> Tuple[str, Tuple[str, ...]]:
    return ("at", (agent, place))


HANDLES = frozenset({at("A", "handle_left"), at("B", "handle_right")})
PULL = "CooperateOpen(A,door,B)"
SHAKE = "ClearJam(A,handle_left,door)"
INSPECT = "Inspect(B,door)"
AT_LEFT = frozenset({at("A", "handle_left")})       # B in the hall, may inspect


def obs(post: frozenset, status: str, indicator: str = "none") -> str:
    visible = frozenset(lit for lit in post if lit[0] in ("at", "open"))
    return observation_text(visible, (status, indicator), WEDGE_CHANNELS)


def pull(pre: frozenset, post: frozenset) -> Transition:
    return Transition(pre, PULL, post, obs(post, "ok" if OPEN in post else "fail"))


def shake(pre: frozenset, post: frozenset) -> Transition:
    return Transition(pre, SHAKE, post, obs(post, "ok"))


def inspect(state: frozenset, reading: str) -> Transition:
    return Transition(state, INSPECT, state, obs(state, "ok", reading))


def one(*transitions: Transition, initial: frozenset = frozenset()) -> List[Episode]:
    return [Episode(initial=initial, transitions=tuple(transitions))]


def fitted(episodes: Iterable[Episode], domain: DomainIR = DOMAIN, problem: ProblemIR = PROBLEM):
    return fit_parameters(domain, problem, list(episodes), version=VERSION)


# ── the oracles: hand-written, domain-specific, no pomdp.fit logic ──────────────────────────
def wedge_oracle(episodes: Iterable[Episode]) -> Dict[str, Tuple[int, int]]:
    c = {name: [0, 0] for name in PARAMETERS}

    def tick(name: str, success: bool) -> None:
        c[name][0] += success
        c[name][1] += 1

    for ep in episodes:
        tick("jam_prior", JAM in ep.initial)
        for t in ep.transitions:
            if t.action.startswith("CooperateOpen(") and JAM not in t.pre:
                tick("pull_success", OPEN in t.post)
            elif t.action.startswith("ClearJam(") and WEDGE in t.pre:
                tick("wedged_shake_success", JAM not in t.post)
            elif t.action.startswith("ClearJam(") and JAM in t.pre:
                tick("shake_success", JAM not in t.post)
            elif t.action.startswith("Inspect("):
                shows_jam = t.observation.endswith("indicator=shows_jam")
                assert shows_jam or t.observation.endswith("indicator=shows_free")
                tick("inspect_accuracy", shows_jam == (JAM in t.post))
    return {name: (k, n) for name, (k, n) in c.items()}


def jam_oracle(episodes: Iterable[Episode]) -> Dict[str, Tuple[int, int]]:
    c = {name: [0, 0] for name in ("jam_prior", "pull_success", "shake_success",
                                   "rattle_accuracy")}

    def tick(name: str, success: bool) -> None:
        c[name][0] += success
        c[name][1] += 1

    for ep in episodes:
        tick("jam_prior", JAM in ep.initial)
        for t in ep.transitions:
            if t.action.startswith("CooperateOpen(") and JAM not in t.pre:
                tick("pull_success", OPEN in t.post)
            elif t.action.startswith("ClearJam("):
                if JAM in t.pre:
                    tick("shake_success", JAM not in t.post)
                rattle_jam = t.observation.endswith("rattle=rattle_jam")
                assert rattle_jam or t.observation.endswith("rattle=rattle_free")
                tick("rattle_accuracy", rattle_jam == (JAM in t.post))
    return {name: (k, n) for name, (k, n) in c.items()}


# ── 1. micro-datasets ────────────────────────────────────────────────────────────────────────
class TestMicroDatasets(unittest.TestCase):
    def test_the_jam_prior_counts_the_initial_states(self):
        episodes = [Episode(frozenset({JAM}), ()), Episode(frozenset(), ()),
                    Episode(frozenset({JAM}), ())]
        result = fitted(episodes)
        self.assertEqual(result.counts["jam_prior"], (2, 3))
        self.assertEqual(result.parameter("jam_prior").value, Fraction(3, 5))
        self.assertEqual(result.unexplained, 0)

    def test_pull_success_counts_free_pulls_only(self):
        result = fitted(one(
            pull(HANDLES, HANDLES | {OPEN}),                 # free, opened: success
            pull(HANDLES, HANDLES),                          # free, stuck: failure
            pull(HANDLES | {JAM}, HANDLES | {JAM, WEDGE}),   # jammed: deterministic wedge
        ))
        self.assertEqual(result.counts["pull_success"], (1, 2))
        self.assertEqual(result.parameter("pull_success").value, Fraction(2, 4))
        self.assertEqual(result.unexplained, 0)

    def test_shake_success_and_wedged_shake_success_are_separate_cases(self):
        result = fitted(one(
            shake(HANDLES | {JAM}, HANDLES),                       # jammed, freed
            shake(HANDLES | {JAM}, HANDLES | {JAM}),               # jammed, unchanged
            shake(HANDLES | {JAM}, HANDLES),                       # jammed, freed
            shake(HANDLES | {JAM, WEDGE}, HANDLES | {JAM, WEDGE}),  # wedged, unchanged
            shake(HANDLES | {JAM, WEDGE}, HANDLES),                # wedged, freed
            shake(HANDLES | {JAM, WEDGE}, HANDLES | {JAM, WEDGE}),  # wedged, unchanged
            shake(HANDLES, HANDLES),                               # free: deterministic
        ))
        self.assertEqual(result.counts["shake_success"], (2, 3))
        self.assertEqual(result.counts["wedged_shake_success"], (1, 3))
        self.assertEqual(result.parameter("shake_success").value, Fraction(3, 5))
        self.assertEqual(result.parameter("wedged_shake_success").value, Fraction(2, 5))
        self.assertEqual(result.unexplained, 0)

    def test_inspect_accuracy_pools_its_two_cases(self):
        result = fitted(one(
            inspect(AT_LEFT | {JAM}, "shows_jam"),     # right
            inspect(AT_LEFT | {JAM}, "shows_free"),    # wrong
            inspect(AT_LEFT, "shows_free"),            # right
            inspect(AT_LEFT, "shows_jam"),             # wrong
            inspect(AT_LEFT, "shows_free"),            # right
        ))
        self.assertEqual(result.counts["inspect_accuracy"], (3, 5))
        self.assertEqual(result.parameter("inspect_accuracy").value, Fraction(4, 7))
        self.assertEqual(result.unexplained, 0)

    def test_a_whole_micro_episode(self):
        """Walk, pull a jammed door (wedge), shake twice, pull, enter: every rule at once."""
        hall = frozenset({JAM})
        left = frozenset({at("A", "handle_left"), JAM})
        both = HANDLES | {JAM}
        wedged = both | {WEDGE}
        opened = HANDLES | {OPEN}
        episode = Episode(initial=hall, transitions=(
            Transition(hall, "Inspect(A,door)", hall, obs(hall, "ok", "shows_jam")),
            Transition(hall, "Goto(A,handle_left)", left, obs(left, "ok")),
            Transition(left, "Goto(B,handle_right)", both, obs(both, "ok")),
            pull(both, wedged),
            shake(wedged, wedged),
            shake(wedged, HANDLES),
            pull(HANDLES, opened),
        ))
        result = fitted([episode])
        self.assertEqual(result.counts, {
            "jam_prior": (1, 1), "pull_success": (1, 1), "shake_success": (0, 0),
            "wedged_shake_success": (1, 2), "inspect_accuracy": (1, 1)})
        self.assertEqual(result.counts, wedge_oracle([episode]))
        self.assertEqual((result.unexplained, result.unidentified), (0, 0))


# ── 2. the oracle (gate item 1) ──────────────────────────────────────────────────────────────
class TestTheFitterEqualsTheHandWrittenCounter(unittest.TestCase):
    def test_wedge_every_stream_and_every_n(self):
        for d in range(t8_data.STREAMS):
            for n in NS:
                episodes = t8_data.stream(d, n)
                result = fitted(episodes)
                with self.subTest(d=d, n=n):
                    self.assertEqual(result.counts, wedge_oracle(episodes))
                    self.assertEqual((result.unexplained, result.unidentified), (0, 0))

    def test_jam_two_streams(self):
        setup = t8_data.JAM
        for d in range(2):
            for n in (20, 200):
                episodes = t8_data.stream(d, n, setup)
                result = fit_parameters(setup.true_domain, setup.problem, episodes, version=VERSION)
                with self.subTest(d=d, n=n):
                    self.assertEqual(result.counts, jam_oracle(episodes))
                    self.assertEqual((result.unexplained, result.unidentified), (0, 0))

    def test_the_comparison_can_fail(self):
        episodes = t8_data.stream(0, 100)
        result = fitted(episodes)

        def wrong_oracle(eps):
            """Counts every pull, jammed ones included (the mistake the first case prevents)."""
            out = wedge_oracle(eps)
            jammed = sum(1 for ep in eps for t in ep.transitions
                         if t.action.startswith("CooperateOpen(") and JAM in t.pre)
            k, n = out["pull_success"]
            out["pull_success"] = (k, n + jammed)
            return out

        self.assertNotEqual(result.counts, wrong_oracle(episodes))

        # a perturbed dataset: flip one Inspect reading; the fitter moves by exactly one
        e, i = next((e, i) for e, ep in enumerate(episodes)
                    for i, t in enumerate(ep.transitions) if t.action.startswith("Inspect("))
        t = episodes[e].transitions[i]
        flipped = (t.observation.replace("shows_jam", "shows_FREE").replace("shows_free",
                                                                            "shows_jam")
                   .replace("shows_FREE", "shows_free"))
        perturbed = list(episodes)
        steps = list(episodes[e].transitions)
        steps[i] = dataclasses.replace(t, observation=flipped)
        perturbed[e] = Episode(episodes[e].initial, tuple(steps))
        after = fitted(perturbed)
        self.assertNotEqual(after.counts, result.counts)
        self.assertEqual(after.counts, wedge_oracle(perturbed))
        (k0, n0), (k1, n1) = result.counts["inspect_accuracy"], after.counts["inspect_accuracy"]
        self.assertEqual((n1, abs(k1 - k0)), (n0, 1))


# ── 3-4. the fitted model ────────────────────────────────────────────────────────────────────
def _masked(domain: DomainIR) -> dict:
    canon = domain.canonical()
    canon["model_version"] = "*"
    canon["provenance"]["model_version"] = "*"
    for skill in canon["skills"]:
        skill["provenance"]["model_version"] = "*"
    for parameter in canon["parameters"]:
        parameter["value"] = "*"
    return canon


class TestTheFittedModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = fitted(t8_data.stream(0, 100))
        cls.domain = cls.result.domain

    def test_it_differs_from_the_true_ir_only_in_values_and_versions(self):
        self.assertEqual(_masked(self.domain), _masked(DOMAIN))
        self.assertNotEqual(self.domain.canonical(), DOMAIN.canonical())
        self.assertEqual(self.domain.model_version, VERSION)
        self.assertEqual(self.domain.provenance.model_version, VERSION)
        self.assertEqual(self.domain.provenance.source, DOMAIN.provenance.source)
        self.assertTrue(all(s.provenance.model_version == VERSION for s in self.domain.skills))
        self.assertEqual({p.name: p.value for p in self.domain.parameters},
                         {f.name: f.value for f in self.result.parameters})
        self.assertEqual([p.prior for p in self.domain.parameters],
                         [p.prior for p in DOMAIN.parameters])

    def test_its_tables_have_the_true_tables_lists(self):
        fitted_tables = compile_tables(self.domain, PROBLEM)
        true_tables = compile_tables(DOMAIN, PROBLEM)
        self.assertEqual(fitted_tables.states, true_tables.states)
        self.assertEqual(fitted_tables.actions, true_tables.actions)
        self.assertEqual(fitted_tables.observations, true_tables.observations)
        self.assertNotEqual(fitted_tables.T, true_tables.T)

    def test_its_tables_equal_the_reference_evaluator_on_every_row(self):
        from tests.test_t4_pomdp import TestTheCompiledTablesEqualTheReferenceEvaluator as Gate
        tables = Gate()._check(self.domain, PROBLEM)
        self.assertEqual((len(tables.states), len(tables.actions), len(tables.observations)),
                         (40, 16, 65))


# ── 5. the value rule and the flags ──────────────────────────────────────────────────────────
class TestTheValueRule(unittest.TestCase):
    def test_no_data_gives_the_prior_mean(self):
        result = fitted([])
        for p in result.parameters:
            with self.subTest(parameter=p.name):
                self.assertEqual((p.successes, p.trials, p.value), (0, 0, Fraction(1, 2)))
                self.assertEqual(p.flags, ("no_data",))
                self.assertTrue(p.no_data)
                self.assertFalse(p.boundary)
        self.assertTrue(all(p.value == Fraction(1, 2) for p in result.domain.parameters))

    def test_boundary(self):
        result = fitted(one(pull(HANDLES, HANDLES | {OPEN}), pull(HANDLES, HANDLES | {OPEN}),
                            shake(HANDLES | {JAM}, HANDLES | {JAM})))
        pull_fit, shake_fit = result.parameter("pull_success"), result.parameter("shake_success")
        self.assertEqual((pull_fit.successes, pull_fit.trials, pull_fit.value),
                         (2, 2, Fraction(3, 4)))
        self.assertEqual((shake_fit.successes, shake_fit.trials, shake_fit.value),
                         (0, 1, Fraction(1, 3)))
        self.assertEqual(pull_fit.flags, ("boundary",))
        self.assertEqual(shake_fit.flags, ("boundary",))
        self.assertEqual(result.parameter("inspect_accuracy").flags, ("no_data",))
        self.assertEqual(result.parameter("jam_prior").flags, ("boundary",))   # 0 of 1

    def test_every_value_is_strictly_inside_the_unit_interval(self):
        for n in (5, 500):
            result = fitted(t8_data.stream(0, n))
            for p in result.parameters:
                with self.subTest(n=n, parameter=p.name):
                    self.assertTrue(0 < p.value < 1)
                    self.assertEqual(p.value, Fraction(1 + p.successes, 2 + p.trials))
                    self.assertGreater(p.trials, 0)
                    self.assertEqual(p.flags, ("boundary",) if p.successes in (0, p.trials)
                                     else ())
        self.assertIn("boundary", {flag for p in fitted(t8_data.stream(0, 5)).parameters
                                   for flag in p.flags})     # small data does hit the boundary

    def test_a_non_uniform_prior(self):
        a, b = Fraction(3, 2), Fraction(1, 2)
        domain = dataclasses.replace(DOMAIN, parameters=tuple(
            dataclasses.replace(p, prior=BetaPrior(a, b)) for p in DOMAIN.parameters))
        result = fitted(one(pull(HANDLES, HANDLES | {OPEN}), pull(HANDLES, HANDLES),
                            pull(HANDLES, HANDLES | {OPEN})), domain=domain)
        self.assertEqual(result.parameter("pull_success").value, (a + 2) / (a + b + 3))
        self.assertEqual(result.parameter("pull_success").value, Fraction(7, 10))
        self.assertEqual(result.parameter("shake_success").value, Fraction(3, 4))  # prior mean
        self.assertEqual(result.parameter("jam_prior").value, (a + 0) / (a + b + 1))


# ── 6-8. unidentified, unexplained and constant samples (a small synthetic IR) ───────────────
SYNTH_VERSION = ModelVersion(revision=1, label="t8-synthetic")
SYNTH_PROVENANCE = Provenance(source="tests/test_t8_fitter.py", model_version=SYNTH_VERSION)


def _synthetic_skill(name: str, p, then_effects, else_effects, **fields) -> SkillIR:
    return SkillIR(
        signature=ActionSignature(name), parameters=("t",), parameter_types=("thing",),
        preconditions=(), effects=(), provenance=SYNTH_PROVENANCE,
        negative_preconditions=(Predicate("done", ("t",)),),
        outcome_label="yes",
        outcomes=(Outcome("yes", then_effects), Outcome("no", else_effects)),
        outcome_cases=(OutcomeCase((), Bernoulli(p, "yes", "no")),),
        **fields,
    )


SYNTH = DomainIR(
    name="t8-synthetic", model_version=SYNTH_VERSION, types=("thing",),
    constants=(ObjectDecl("x", "thing"),),
    parameters=(ParameterDecl("p", BetaPrior(Fraction(1), Fraction(1))),
                ParameterDecl("q", BetaPrior(Fraction(1), Fraction(1))),
                ParameterDecl("r", BetaPrior(Fraction(1), Fraction(1)))),
    observation_channels=(ObservationChannelDecl("light", ("none", "on", "off")),),
    predicates=(PredicateDecl("done", ("thing",)), PredicateDecl("dusty", ("thing",)),
                PredicateDecl("hidden", ("thing",), observable=False)),
    skills=(
        _synthetic_skill("Idle", "p", (), ()),                                # unidentified
        _synthetic_skill("Do", "q", (Effect(Predicate("done", ("t",))),), ()),
        _synthetic_skill("Flip", Fraction(1, 3), (Effect(Predicate("dusty", ("t",))),),
                         (Effect(Predicate("dusty", ("t",)), positive=False),)),
        # unidentified outcome (both branches do nothing), a named Bernoulli on the channel
        _synthetic_skill("Peek", "p", (), (), observation_cases=(
            ChannelObservations("light", (ObservationCase((), Bernoulli("r", "on", "off")),)),)),
    ),
    provenance=SYNTH_PROVENANCE,
)
SYNTH_PROBLEM = ProblemIR(
    name="do-it", domain="t8-synthetic",
    hidden_prior=(HiddenPrior(Predicate("hidden", ("x",)), Fraction(1, 4)),),
    goal=(Predicate("done", ("x",)),), rewards=RewardModel(step=Fraction(-1)),
    discount=Fraction(9, 10))
EMPTY: frozenset = frozenset()
DONE = frozenset({("done", ("x",))})
DUSTY = frozenset({("dusty", ("x",))})


def _seen(state: frozenset, light: str = "none") -> str:
    return observation_text(frozenset(lit for lit in state if lit[0] != "hidden"), (light,),
                            ("light",))


class TestUncountedSamples(unittest.TestCase):
    def test_unidentified_samples_are_reported_and_not_counted(self):
        episodes = one(Transition(EMPTY, "Idle(x)", EMPTY, _seen(EMPTY)),
                       Transition(EMPTY, "Idle(x)", EMPTY, _seen(EMPTY)),
                       Transition(EMPTY, "Do(x)", DONE, _seen(DONE)))
        result = fit_parameters(SYNTH, SYNTH_PROBLEM, episodes, version=SYNTH_VERSION)
        self.assertEqual(result.counts, {"p": (0, 0), "q": (1, 1), "r": (0, 0)})
        self.assertEqual((result.unidentified, result.unexplained), (2, 0))
        self.assertEqual([(u.episode, u.transition) for u in result.unidentified_examples],
                         [(0, 0), (0, 1)])
        self.assertIn("same post-state", result.unidentified_examples[0].reason)
        self.assertEqual(result.parameter("p").flags, ("no_data",))

    def test_an_unidentified_outcome_still_counts_its_observation_samples(self):
        episodes = one(Transition(EMPTY, "Peek(x)", EMPTY, _seen(EMPTY, "on")),
                       Transition(EMPTY, "Peek(x)", EMPTY, _seen(EMPTY, "off")),
                       Transition(EMPTY, "Peek(x)", EMPTY, _seen(EMPTY, "on")))
        result = fit_parameters(SYNTH, SYNTH_PROBLEM, episodes, version=SYNTH_VERSION)
        self.assertEqual(result.counts, {"p": (0, 0), "q": (0, 0), "r": (2, 3)})
        self.assertEqual((result.unidentified, result.unexplained), (3, 0))

    def test_a_constant_probability_counts_nothing(self):
        episodes = one(Transition(EMPTY, "Flip(x)", DUSTY, _seen(DUSTY)),
                       Transition(DUSTY, "Flip(x)", EMPTY, _seen(EMPTY)),
                       initial=frozenset({("hidden", ("x",))}))
        result = fit_parameters(SYNTH, SYNTH_PROBLEM, episodes, version=SYNTH_VERSION)
        self.assertEqual(result.counts, {"p": (0, 0), "q": (0, 0), "r": (0, 0)})
        self.assertEqual((result.unidentified, result.unexplained), (0, 0))

    def test_unexplained_samples_are_reported_and_never_counted(self):
        closed = HANDLES
        episodes = one(
            # an inapplicable call: nobody at the handles
            Transition(frozenset(), PULL, frozenset({OPEN}), obs(frozenset({OPEN}), "ok")),
            # an impossible post-state: a free door does not wedge
            pull(closed, closed | {WEDGE}),
            # an impossible observation name: Inspect always reads the indicator
            Transition(AT_LEFT, INSPECT, AT_LEFT, obs(AT_LEFT, "ok", "none")),
            # an action the model does not have
            Transition(AT_LEFT, "Teleport(A)", AT_LEFT, obs(AT_LEFT, "ok")),
            initial=frozenset({JAM}),
        )
        result = fitted(episodes)
        self.assertEqual(result.unexplained, 4)
        self.assertEqual([u.transition for u in result.unexplained_examples], [0, 1, 2, 3])
        reasons = [u.reason for u in result.unexplained_examples]
        self.assertIn("not applicable", reasons[0])
        self.assertIn("post-state", reasons[1])
        self.assertIn("observation", reasons[2])
        self.assertIn("not an action", reasons[3])
        counts = result.counts
        self.assertEqual(counts.pop("jam_prior"), (1, 1))    # the initial state is fine
        self.assertEqual(set(counts.values()), {(0, 0)})

    def test_a_call_in_a_goal_state_is_unexplained(self):
        goal = frozenset({at("A", "goal"), at("B", "goal"), OPEN})
        result = fitted(one(Transition(goal, "Goto(A,handle_left)", goal, obs(goal, "none"))))
        self.assertEqual(result.unexplained, 1)
        self.assertIn("goal state", result.unexplained_examples[0].reason)
        counts = result.counts
        counts.pop("jam_prior")
        self.assertEqual(set(counts.values()), {(0, 0)})

    def test_an_impossible_observation_counts_nothing_not_even_the_outcome(self):
        opened = HANDLES | {OPEN}
        good = pull(HANDLES, opened)
        self.assertEqual(fitted(one(good)).counts["pull_success"], (1, 1))     # the control
        wrong = dataclasses.replace(good, observation=obs(opened, "fail"))     # opened, "fail"
        result = fitted(one(wrong))
        self.assertEqual(result.counts["pull_success"], (0, 0))
        self.assertEqual(result.unexplained, 1)
        self.assertIn("observation", result.unexplained_examples[0].reason)

    def test_an_initial_state_outside_the_support_is_unexplained(self):
        result = fitted([Episode(frozenset({WEDGE}), ())])
        self.assertEqual(result.unexplained, 1)
        self.assertIsNone(result.unexplained_examples[0].transition)
        self.assertEqual(result.counts["jam_prior"], (0, 0))

    def test_the_examples_are_capped_and_the_count_is_not(self):
        bad = Transition(AT_LEFT, "Teleport(A)", AT_LEFT, obs(AT_LEFT, "ok"))
        result = fitted(one(*([bad] * 9)))
        self.assertEqual(result.unexplained, 9)
        self.assertEqual(len(result.unexplained_examples), 5)


# ── 9. the recorder ──────────────────────────────────────────────────────────────────────────
class TestTheRecorder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup = t8_data.WEDGE
        cls.loop, cls.track = t8_data.loop(setup, 0, 0)
        cls.result = cls.loop.run()
        cls.episode = t8_data.record(cls.result, cls.track, setup.literal_state,
                                     setup.package.ENCODER.action_name)

    def test_it_is_what_the_trace_and_the_log_say(self):
        literal = t8_data.WEDGE.literal_state
        encoder = t8_data.WEDGE.package.ENCODER
        executed = [e for e in self.result.history.entries if e.execution is not None]
        self.assertGreater(len(executed), 0)
        self.assertEqual(len(self.episode.transitions), len(executed))
        self.assertEqual(len(self.episode.transitions), len(self.track.log))
        self.assertEqual(self.episode.initial,
                         literal(self.result.history.entries[0].pre_state))
        for t, entry, step in zip(self.episode.transitions, executed, self.track.log):
            self.assertEqual(t.pre, literal(entry.pre_state))
            self.assertEqual(t.post, literal(entry.execution.post_state))
            self.assertEqual(t.action, encoder.action_name(entry.selected_call))
            self.assertEqual((t.action, t.observation), (step.action, step.observation))
        for before, after in zip(self.episode.transitions, self.episode.transitions[1:]):
            self.assertEqual(before.post, after.pre)

    def test_it_is_the_streams_episode_and_regenerates_alone(self):
        self.assertEqual(self.episode, t8_data.stream(0, 1)[0])
        self.assertEqual(t8_data.episode(t8_data.WEDGE, 3, 7), t8_data.stream(3, 8)[7])
        self.assertNotEqual(t8_data.stream(0, 2)[1], self.episode)

    def test_a_misaligned_log_raises(self):
        setup = t8_data.WEDGE
        name = setup.package.ENCODER.action_name
        short = types.SimpleNamespace(log=self.track.log[:-1])
        with self.assertRaises(t8_data.RecordMismatch):
            t8_data.record(self.result, short, setup.literal_state, name)
        renamed = list(self.track.log)
        renamed[0] = dataclasses.replace(renamed[0], action="Teleport(A)")
        with self.assertRaises(t8_data.RecordMismatch):
            t8_data.record(self.result, types.SimpleNamespace(log=renamed),
                           setup.literal_state, name)

    def test_the_seeds_are_disjoint_from_evaluation_and_t7(self):
        setup = t8_data.WEDGE
        backend = {setup.backend_seed(d, e) for d in range(t8_data.STREAMS)
                   for e in range(t8_data.EPISODES)}
        planner = {setup.planner_seed(d, e) for d in range(t8_data.STREAMS)
                   for e in range(t8_data.EPISODES)}
        self.assertEqual(len(backend), t8_data.STREAMS * t8_data.EPISODES)
        self.assertEqual(len(planner), len(backend))
        self.assertFalse(backend & (set(range(2000)) | set(range(10_000, 12_000))))
        self.assertFalse(backend & planner)


class TestTheModuleName(unittest.TestCase):
    def test_pomdp_fit_is_the_module(self):
        import pomdp
        import pomdp.fit as module
        self.assertIsInstance(module, types.ModuleType)
        self.assertIs(pomdp.fit, module)
        self.assertIs(module.Transition, pomdp.Transition)
        self.assertIs(module.fit_parameters, pomdp.fit_parameters)


class TestTheExplorationDataIsPinned(unittest.TestCase):
    def test_the_20_x_500_wedge_runs(self):
        runs = [r for d in range(t8_data.STREAMS) for r in t8_data.runs(d, t8_data.EPISODES)]
        self.assertEqual(len(runs), 10_000)
        self.assertEqual(sum(r.faults for r in runs), 0)
        self.assertEqual(sum(r.discrepancies for r in runs), 0)
        self.assertEqual({r.outcome for r in runs}, {"goal_reached", "budget_exhausted"})
        self.assertEqual(sum(r.outcome == "goal_reached" for r in runs), 9719)
        self.assertEqual(sum(r.outcome == "budget_exhausted" for r in runs), 281)
        self.assertEqual(sum(len(r.episode.transitions) for r in runs), 210_130)


# ── 10. gate item 2 ──────────────────────────────────────────────────────────────────────────
class TestTheFitterIsConsistent(unittest.TestCase):
    def test_gate_item_2_pooled_values_are_within_0_02_of_the_truth(self):
        pooled = [ep for d in range(t8_data.STREAMS)
                  for ep in t8_data.stream(d, t8_data.EPISODES)]
        self.assertEqual(len(pooled), 10_000)
        result = fitted(pooled)
        self.assertEqual((result.unexplained, result.unidentified), (0, 0))
        for p in result.parameters:
            with self.subTest(parameter=p.name, value=float(p.value)):
                self.assertLessEqual(abs(p.value - PARAMETERS[p.name]), Fraction(1, 50))


if __name__ == "__main__":
    unittest.main()
