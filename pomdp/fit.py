"""The parameter fitter (thesis phase T8; ADR `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`,
decisions 1-4).

It reads execution records with PRIVILEGED states (hidden literals included) and estimates every
named probability parameter of a declared-domain IR by counting, then writes the posterior mean.
It is generic over the IR: what counts is read from the IR's semantics (`pomdp.reference`), never
from domain vocabulary.

The record (decision 1):

    Transition(pre, action, post, observation)   one EXECUTED call: the true states before and
                                                  after, the table action name and the table
                                                  observation name
    Episode(initial, transitions)                 the true state at reset and the executed calls

The counting rules (decision 2). Every `Bernoulli` whose `p` names a parameter is a rule; a
`Bernoulli` with a rational constant and a `Deterministic` count nothing.

    HiddenPrior(literal, p)   a trial per episode; a success when `literal` holds in `initial`
    an OutcomeCase            a trial per transition of the skill whose FIRST matching outcome
                              case on `pre` is this one; a success when `post` is the `then`
                              branch's post-state
    an ObservationCase        a trial per transition of the skill whose first matching case of
                              the channel on `post` is this one; a success when the channel's
                              symbol in the recorded observation is the `then` label

Counts are pooled per parameter name. An outcome sample whose two branches give the same
post-state is UNIDENTIFIED: it says nothing about `p`, is not counted and is reported. A sample
the model gives probability 0 is UNEXPLAINED: never counted, never dropped silently. A transition
is unexplained when its action is not an action of the model, its `pre` is a goal state (absorbing,
so no call executes there), the call is not applicable in `pre`, no outcome of the matching case
produces `post`, or no combination of the channels' symbols on `post` produces the recorded
observation name; nothing of an unexplained transition is counted. An episode whose `initial` is
outside the initial-state support is unexplained too, and its hidden priors are not counted. The
channel symbols are identified by matching the recorded observation NAME against the names the
model can produce on `post`, not by parsing it.

The value rule (decision 3): with prior Beta(a, b), k successes in n trials, the value is the
exact posterior mean (a + k) / (a + b + n), strictly inside (0, 1). `no_data` flags n = 0 (the
value is the prior mean); `boundary` flags n > 0 with k in {0, n}.

The fitted IR (decision 4) is the input IR with every parameter value replaced and every version
stamp (the domain's, its provenance's, each skill's provenance's) set to the caller's `version`.
Nothing else changes, so its compiled tables have the input's states, actions and observations.
"""
from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from shared.skill_ir import (
    Bernoulli,
    BetaPrior,
    ChannelObservations,
    Deterministic,
    DomainIR,
    ProblemIR,
)
from shared.versioning import ModelVersion

from pomdp.compile import observation_text
from pomdp.ground import GroundAction, Grounding, State
from pomdp.reference import ReferenceModel

#: How many uncounted samples of each kind a `FitResult` keeps as examples.
EXAMPLES = 5


# ── the record (decision 1) ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Transition:
    """One executed call: privileged pre- and post-states, the table action name
    (`GroundAction.name`) and the table observation name (`pomdp.compile.observation_text`)."""
    pre: State
    action: str
    post: State
    observation: str


@dataclass(frozen=True)
class Episode:
    """The privileged state at reset and the executed calls, in order."""
    initial: State
    transitions: Tuple[Transition, ...]


# ── the report (decision 3) ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ParameterFit:
    """One parameter: its prior, the pooled counts and the fitted value."""
    name: str
    prior: BetaPrior
    successes: int
    trials: int
    value: Fraction

    @property
    def no_data(self) -> bool:
        return self.trials == 0

    @property
    def boundary(self) -> bool:
        return self.trials > 0 and self.successes in (0, self.trials)

    @property
    def flags(self) -> Tuple[str, ...]:
        return tuple(flag for flag, on in (("no_data", self.no_data),
                                           ("boundary", self.boundary)) if on)


@dataclass(frozen=True)
class Uncounted:
    """A sample that was not counted: the episode index, the transition index (None for the
    episode's initial state) and why."""
    episode: int
    transition: Optional[int]
    reason: str


@dataclass(frozen=True)
class FitResult:
    """The fitted IR and the report."""
    domain: DomainIR
    parameters: Tuple[ParameterFit, ...]          # in the IR's declaration order
    unidentified: int
    unidentified_examples: Tuple[Uncounted, ...]  # the first `EXAMPLES`
    unexplained: int
    unexplained_examples: Tuple[Uncounted, ...]   # the first `EXAMPLES`

    def parameter(self, name: str) -> ParameterFit:
        for fitted in self.parameters:
            if fitted.name == name:
                return fitted
        raise KeyError(name)

    @property
    def counts(self) -> Dict[str, Tuple[int, int]]:
        """Parameter name -> (successes, trials)."""
        return {p.name: (p.successes, p.trials) for p in self.parameters}


def posterior_mean(prior: BetaPrior, successes: int, trials: int) -> Fraction:
    """The value rule: (a + k) / (a + b + n), exact."""
    if not 0 <= successes <= trials:
        raise ValueError(f"need 0 <= successes <= trials, got {successes}/{trials}")
    return (prior.a + successes) / (prior.a + prior.b + trials)


# ── counting ────────────────────────────────────────────────────────────────────────────────
#: The kinds of an unexplained sample (the reasons of the module docstring, in its order).
UNKNOWN_ACTION = "unknown_action"
GOAL_STATE = "goal_state"
NOT_APPLICABLE = "not_applicable"
NO_OUTCOME = "no_outcome"
NO_OBSERVATION = "no_observation"
INITIAL_STATE = "initial_state"
REASON_KINDS = (UNKNOWN_ACTION, GOAL_STATE, NOT_APPLICABLE, NO_OUTCOME, NO_OBSERVATION,
                INITIAL_STATE)

#: The kinds of a counting site.
OUTCOME_SITE = "outcome"
OBSERVATION_SITE = "observation"
HIDDEN_PRIOR_SITE = "hidden_prior"


@dataclass(frozen=True)
class Site:
    """Where a counted sample comes from: an outcome case of a skill, an observation case of a
    skill's channel, or an entry of the problem's hidden prior. `case` is the index in that
    decision list (or in `hidden_prior`); `skill` and `channel` are "" where they do not apply."""
    kind: str
    skill: str
    channel: str
    case: int


@dataclass(frozen=True)
class Sample:
    """One counted sample: the parameter, the success, the site, and the state the site's case
    was matched on (`pre` for an outcome case, `post` for an observation case, the episode's
    `initial` for a hidden prior)."""
    parameter: str
    success: bool
    site: Site
    state: State


@dataclass(frozen=True)
class InitialCheck:
    """The verdict on an episode's initial state: its samples, or why it is unexplained."""
    samples: Tuple[Sample, ...]
    reason: Optional[str]
    kind: Optional[str]


@dataclass(frozen=True)
class TransitionCheck:
    """The verdict on one transition: the counted samples, whether the outcome sample was
    unidentified, and, when unexplained, why (`reason`, the fitter's text) and the reason kind.
    `allowed` lists the post-states the model allows (set when the kind is `no_outcome`);
    `symbols` are the channel symbols identified from the observation name (set when the
    transition is explained)."""
    samples: Tuple[Sample, ...]
    unidentified: bool
    reason: Optional[str]
    kind: Optional[str]
    allowed: Tuple[State, ...] = ()
    symbols: Optional[Tuple[str, ...]] = None


def _index(cases: Sequence[object], case: object) -> int:
    return next(i for i, c in enumerate(cases) if c is case)


class SampleChecker:
    """The fitter's per-sample rules over one (domain, problem): which samples an initial state
    or a transition yields, or why it is unexplained. `fit_parameters` tallies these; the repair
    core (`pomdp.repair`) reads the details."""

    def __init__(self, domain: DomainIR, problem: ProblemIR) -> None:
        self.g = Grounding(domain, problem)
        self.ref = ReferenceModel(self.g)
        self.problem = problem
        self.actions: Dict[str, GroundAction] = {a.name: a for a in self.g.actions}
        self.channel_names: Tuple[str, ...] = tuple(ch.name for ch in domain.observation_channels)
        self.support = frozenset(state for state, _ in self.g.initial_support())

    def _possible(self, p: Union[str, Fraction], branch_then: bool) -> bool:
        """Whether a Bernoulli branch has positive probability (a named parameter always has)."""
        if isinstance(p, str):
            return True
        return (p if branch_then else 1 - p) != 0

    def check_initial(self, initial: State) -> InitialCheck:
        if initial not in self.support:
            return InitialCheck((), "the initial state is outside the initial-state support",
                                INITIAL_STATE)
        return InitialCheck(tuple(
            Sample(h.p, self.g.holds(initial, (str(h.literal.name), tuple(h.literal.args))),
                   Site(HIDDEN_PRIOR_SITE, "", "", i), initial)
            for i, h in enumerate(self.problem.hidden_prior) if isinstance(h.p, str)),
            None, None)

    def check_transition(self, t: Transition) -> TransitionCheck:
        action = self.actions.get(t.action)
        if action is None:
            return TransitionCheck((), False, f"{t.action!r} is not an action of the model",
                                   UNKNOWN_ACTION)
        if self.g.is_goal(t.pre):
            return TransitionCheck((), False, "the pre-state is a goal state (absorbing)",
                                   GOAL_STATE)
        if not self.ref.applicable(t.pre, action):
            return TransitionCheck((), False, f"{t.action} is not applicable in the pre-state",
                                   NOT_APPLICABLE)
        samples: List[Sample] = []
        no_outcome = f"no outcome of {t.action} produces the post-state"

        # the outcome rule, on `pre`
        skill = self.g.skill_of(action)
        binding = self.g.binding(action)
        name = str(skill.name)
        unidentified = False
        case_index = 0
        if len(skill.outcomes) >= 2:
            case = self.ref.first_case(t.pre, skill.outcome_cases, binding)
            case_index = _index(skill.outcome_cases, case)
            distribution = case.distribution
        else:
            label = skill.outcomes[0].label if skill.outcomes else skill.outcome_label
            distribution = Deterministic(label)
        if isinstance(distribution, Deterministic):
            post = self.ref.apply(t.pre, action, distribution.label)
            if t.post != post:
                return TransitionCheck((), False, no_outcome, NO_OUTCOME, (post,))
        else:
            assert isinstance(distribution, Bernoulli)
            then_post = self.ref.apply(t.pre, action, distribution.then_label)
            else_post = self.ref.apply(t.pre, action, distribution.else_label)
            possible = [post for post, branch in ((then_post, True), (else_post, False))
                        if self._possible(distribution.p, branch)]
            if t.post not in possible:
                return TransitionCheck((), False, no_outcome, NO_OUTCOME,
                                       tuple(dict.fromkeys(possible)))
            if isinstance(distribution.p, str):
                if then_post == else_post:
                    unidentified = True
                else:
                    samples.append(Sample(distribution.p, t.post == then_post,
                                          Site(OUTCOME_SITE, name, "", case_index), t.pre))

        # the observation rules, on `post`
        symbols = self._symbols(action, t.post, t.observation)
        if symbols is None:
            return TransitionCheck((), False, (
                f"no combination of the channels' symbols after {t.action} "
                f"produces the observation {t.observation!r}"), NO_OBSERVATION)
        listed: Dict[str, ChannelObservations] = {co.channel: co
                                                  for co in skill.observation_cases}
        for channel, symbol in zip(self.channel_names, symbols):
            co = listed.get(channel)
            if co is None:
                continue
            ocase = self.ref.first_case(t.post, co.cases, binding)
            dist = ocase.distribution
            if isinstance(dist, Bernoulli) and isinstance(dist.p, str):
                samples.append(Sample(dist.p, symbol == dist.then_label,
                                      Site(OBSERVATION_SITE, name, channel,
                                           _index(co.cases, ocase)), t.post))
        return TransitionCheck(tuple(samples), unidentified, None, None, (), symbols)

    def _symbols(self, action: GroundAction, post: State, name: str
                 ) -> Optional[Tuple[str, ...]]:
        """The channel symbols whose observation name, on `post`, is `name`; None if none."""
        visible = self.ref.visible(post)
        options = [[s for s, q in channel if q != 0] for channel in self.ref.symbols(action, post)]
        for combo in itertools.product(*options):
            if observation_text(visible, combo, self.channel_names) == name:
                return tuple(combo)
        return None


def fit_parameters(domain: DomainIR, problem: ProblemIR, episodes: Iterable[Episode], *,
        version: ModelVersion) -> FitResult:
    """Count every named Bernoulli over `episodes` and return the fitted IR and the report."""
    checker = SampleChecker(domain, problem)
    tally: Dict[str, List[int]] = {p.name: [0, 0] for p in domain.parameters}
    unidentified: List[Uncounted] = []
    unexplained: List[Uncounted] = []
    n_unidentified = n_unexplained = 0

    def add(samples: Sequence[Sample]) -> None:
        for sample in samples:
            tally[sample.parameter][0] += sample.success
            tally[sample.parameter][1] += 1

    for ei, episode in enumerate(episodes):
        start = checker.check_initial(episode.initial)
        if start.reason is not None:
            n_unexplained += 1
            if len(unexplained) < EXAMPLES:
                unexplained.append(Uncounted(ei, None, start.reason))
        add(start.samples)
        for ti, transition in enumerate(episode.transitions):
            checked = checker.check_transition(transition)
            if checked.reason is not None:
                n_unexplained += 1
                if len(unexplained) < EXAMPLES:
                    unexplained.append(Uncounted(ei, ti, checked.reason))
                continue
            if checked.unidentified:
                n_unidentified += 1
                if len(unidentified) < EXAMPLES:
                    unidentified.append(Uncounted(
                        ei, ti, f"both branches of {transition.action} give the same post-state"))
            add(checked.samples)

    fits = tuple(
        ParameterFit(p.name, p.prior, tally[p.name][0], tally[p.name][1],
                     posterior_mean(p.prior, tally[p.name][0], tally[p.name][1]))
        for p in domain.parameters)
    return FitResult(
        domain=fitted_domain(domain, {f.name: f.value for f in fits}, version),
        parameters=fits,
        unidentified=n_unidentified, unidentified_examples=tuple(unidentified),
        unexplained=n_unexplained, unexplained_examples=tuple(unexplained),
    )


def fitted_domain(domain: DomainIR, values: Mapping[str, Fraction],
                  version: ModelVersion) -> DomainIR:
    """`domain` with every parameter value taken from `values` and every version stamp set to
    `version` (decision 4). Every parameter must be given a value."""
    missing = sorted({p.name for p in domain.parameters} - set(values))
    if missing:
        raise ValueError(f"no value for the parameter(s) {missing}")
    return dataclasses.replace(
        domain,
        model_version=version,
        provenance=dataclasses.replace(domain.provenance, model_version=version),
        parameters=tuple(dataclasses.replace(p, value=values[p.name])
                         for p in domain.parameters),
        skills=tuple(dataclasses.replace(
            s, provenance=dataclasses.replace(s.provenance, model_version=version))
            for s in domain.skills),
    )


__all__ = ["EXAMPLES", "Episode", "FitResult", "GOAL_STATE", "HIDDEN_PRIOR_SITE", "INITIAL_STATE",
           "InitialCheck", "NOT_APPLICABLE", "NO_OBSERVATION", "NO_OUTCOME", "OBSERVATION_SITE",
           "OUTCOME_SITE", "ParameterFit", "REASON_KINDS", "Sample", "SampleChecker", "Site",
           "Transition", "TransitionCheck", "UNKNOWN_ACTION", "Uncounted", "fit_parameters",
           "fitted_domain", "posterior_mean"]
