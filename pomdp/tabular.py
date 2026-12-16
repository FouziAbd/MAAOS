"""The tabular baseline: a sparse count model in the tables format (thesis phase T8; ADR
`docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 5).

`tabular_tables(structure, rule, episodes, *, label)` learns the numbers of a POMDP from the same
privileged execution records the parameter fitter reads (`pomdp.fit.Episode`), as empirical
frequencies, with exact `Fraction`s. It is not told that outcomes factor through parameters.

GIVEN, from `structure` (exact compiled tables of the IR; their probabilities are NOT read):

    the state, action and observation lists, the terminal states and the discount;
    the NO-OP ROWS: the (state, action) rows whose successor is a no-op state (rejected calls
    and goal rows), kept exactly, with their reward; the observation rows of the no-op states,
    kept exactly.

GIVEN, from the problem (`RewardRule`, built by `reward_rule(grounding)` from typed data):
the step reward, each action's skill amount, the goal reward on arrival.

LEARNED, from the episodes:

    T[a][s]    for every executable (state, action) row: the frequency of each successor among
               the executed calls of `a` in the literal state of `s`; the executed copy and the
               no-op copy of a state share the row (transitions ignore the no-op bit) and
               successors are executed copies;
    Z[a][s']   for every executed post-state s' reached by `a`: the frequency of each observation;
    b0         the frequency of each initial state (executed copies).

DEFAULTS for what was never seen: an unvisited executable (state, action) stays where it is
(probability 1 to the executed copy of the same state); an unvisited (action, executed
post-state) reads uniformly over all observations. b0 is always learned: the count model needs
at least one episode, and an empty dataset is refused (`ValueError`).

REWARD: R[s][a] of an executable row is the compiler's rule (`pomdp.compile.compile_tables`)
with the LEARNED arrival probability: step + the skill's amount + goal * P(s' terminal | s, a).
No-op rows keep the structure's value.

The `model` block names the baseline, the label, the number of episodes, the sha256 of the
episodes in a canonical serialization and the reward rule, so `AlphaVectorPolicy.check` binds a
policy to its data.

Generic over the IR: no domain vocabulary here.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Sequence, Tuple

from pomdp.compile import NO_OP_SUFFIX, Row, Tables
from pomdp.fit import Episode
from pomdp.ground import Grounding, state_text

BASELINE = "maaos-tabular-count/1"


@dataclass(frozen=True)
class RewardRule:
    """The problem's reward rule over the table actions: `step` per call, `amounts[i]` the skill
    amount of action i (in the tables' action order, named by `actions`), `goal` on arrival."""
    step: Fraction
    goal: Fraction
    actions: Tuple[str, ...]
    amounts: Tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.actions) != len(self.amounts):
            raise ValueError("one amount per action is required")

    def canonical(self) -> str:
        return json.dumps({"step": str(self.step), "goal": str(self.goal),
                           "amounts": {a: str(x) for a, x in zip(self.actions, self.amounts)}},
                          sort_keys=True, separators=(",", ":"))


def reward_rule(grounding: Grounding) -> RewardRule:
    """The reward rule of a grounded problem: each ground action's amount is its skill's
    (`GroundAction.skill`, `ProblemIR.rewards`), never parsed from an action name."""
    rewards = grounding.problem.rewards
    return RewardRule(step=rewards.step, goal=rewards.goal,
                      actions=tuple(a.name for a in grounding.actions),
                      amounts=tuple(rewards.skill_reward(a.skill) for a in grounding.actions))


def episodes_digest(episodes: Sequence[Episode]) -> str:
    """sha256 of the episodes in a canonical JSON serialization (states as `state_text`)."""
    blob = json.dumps(
        [{"initial": state_text(e.initial),
          "transitions": [[state_text(t.pre), t.action, state_text(t.post), t.observation]
                          for t in e.transitions]}
         for e in episodes],
        separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _exact(value: object, what: str) -> Fraction:
    if not isinstance(value, Fraction):
        raise ValueError(f"the structure must be exact compiled tables: {what} is {value!r}")
    return value


def _frequencies(counts: Mapping[int, int]) -> Row:
    total = sum(counts.values())
    return tuple(sorted((i, Fraction(k, total)) for i, k in counts.items() if k))


def tabular_tables(structure: Tables, rule: RewardRule, episodes: Sequence[Episode], *,
                   label: str) -> Tables:
    """The sparse count model of `episodes` over the states, actions, observations, no-op rows,
    terminals and discount of `structure` (decision 5). Raises `ValueError` on a state, action
    or observation name the lists do not contain, on a transition recorded on a no-op row, on
    an empty dataset and on a structure that is not exact."""
    if not episodes:
        raise ValueError("the count model needs at least one episode: b0 is learned")
    states, actions, observations = structure.states, structure.actions, structure.observations
    if rule.actions != actions:
        raise ValueError("the reward rule's actions differ from the structure's")
    si = {name: i for i, name in enumerate(states)}
    ai = {name: i for i, name in enumerate(actions)}
    oi = {name: i for i, name in enumerate(observations)}
    no_op = [name.endswith(NO_OP_SUFFIX) for name in states]
    executed: List[int] = []                    # the executed copy of each state
    for name in states:
        base = name[:-len(NO_OP_SUFFIX)] if name.endswith(NO_OP_SUFFIX) else name
        if base not in si or no_op[si[base]]:
            raise ValueError(f"the no-op state {name!r} has no executed copy")
        executed.append(si[base])
    terminal = frozenset(structure.terminals)
    # A no-op row: the structure sends the call to a no-op state (rejected, or a goal row).
    noop_row = [[any(no_op[sp] for sp, _ in structure.T[a][s]) for s in range(len(states))]
                for a in range(len(actions))]

    # ── count ──
    t_counts: Dict[Tuple[int, int], Counter] = {}   # (a, executed copy of s) -> successor counts
    z_counts: Dict[Tuple[int, int], Counter] = {}   # (a, executed post-state) -> obs counts
    b_counts: Counter = Counter()

    def state(name: str) -> int:
        if name not in si:
            raise ValueError(f"state {name!r} is not a state of the structure")
        return si[name]

    for episode in episodes:
        b_counts[state(state_text(episode.initial))] += 1
        for t in episode.transitions:
            pre, post = state(state_text(t.pre)), state(state_text(t.post))
            if t.action not in ai:
                raise ValueError(f"action {t.action!r} is not an action of the structure")
            if t.observation not in oi:
                raise ValueError(f"observation {t.observation!r} is not an observation of "
                                 f"the structure")
            a = ai[t.action]
            if noop_row[a][pre]:
                raise ValueError(f"a transition is recorded on the no-op row "
                                 f"({states[pre]!r}, {t.action!r})")
            t_counts.setdefault((a, pre), Counter())[post] += 1
            z_counts.setdefault((a, post), Counter())[oi[t.observation]] += 1

    # ── tables ──
    uniform: Row = tuple((o, Fraction(1, len(observations))) for o in range(len(observations)))
    T: List[Tuple[Row, ...]] = []
    Z: List[Tuple[Row, ...]] = []
    for a in range(len(actions)):
        t_rows: List[Row] = []
        z_rows: List[Row] = []
        for s in range(len(states)):
            if noop_row[a][s]:
                t_rows.append(tuple((sp, _exact(p, "a no-op T entry"))
                                    for sp, p in structure.T[a][s]))
            else:
                seen = t_counts.get((a, executed[s]))
                t_rows.append(_frequencies(seen) if seen else ((executed[s], Fraction(1)),))
            if no_op[s]:
                z_rows.append(tuple((o, _exact(p, "a no-op Z entry"))
                                    for o, p in structure.Z[a][s]))
            else:
                heard = z_counts.get((a, s))
                z_rows.append(_frequencies(heard) if heard else uniform)
        T.append(tuple(t_rows))
        Z.append(tuple(z_rows))

    R: List[Tuple[Fraction, ...]] = []
    for s in range(len(states)):
        row: List[Fraction] = []
        for a in range(len(actions)):
            if noop_row[a][s]:
                row.append(_exact(structure.R[s][a], "a no-op reward"))
            else:
                arrive = sum((_exact(p, "a learned T entry") for sp, p in T[a][s] if sp in terminal),
                             Fraction(0))
                row.append(rule.step + rule.amounts[a] + rule.goal * arrive)
        R.append(tuple(row))

    b0 = _frequencies(b_counts)

    model = {
        "baseline": BASELINE,
        "label": label,
        "episodes": str(len(episodes)),
        "episodes_digest": episodes_digest(episodes),
        "rewards": rule.canonical(),
    }
    return Tables(model=model, states=states, actions=actions, observations=observations,
                  T=tuple(T), Z=tuple(Z), R=tuple(R), b0=b0, terminals=structure.terminals,
                  discount=_exact(structure.discount, "the discount"))


__all__ = ["BASELINE", "RewardRule", "episodes_digest", "reward_rule", "tabular_tables"]
