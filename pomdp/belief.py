"""Exact Bayes belief update over compiled tables.

    b'(s') ∝ Z[a][s'][o] · Σ_s T[a][s][s'] · b(s)

With exact tables (`pomdp.compile`) and an exact belief the update is exact (`Fraction`); with
tables read from JSON it is in floats. An observation the model gives probability zero raises
`ObservationOutsideModel`, which the runtime surfaces as typed discrepancy evidence (phase T6:
`pomdp.services.PomdpServices.monitor_observation` and `pomdp.track.BeliefTrack`).

`observation_likelihood` is the normalizer of the update, P(o | b, a): the probability the model
gave the observation before seeing it.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

from pomdp.compile import Number, Tables

Belief = Tuple[Number, ...]


class ObservationOutsideModel(ValueError):
    """The observation has probability zero under the model after this action."""

    def __init__(self, action: str, observation: str) -> None:
        super().__init__(f"observation {observation!r} after {action!r} has probability zero "
                         f"under the model")
        self.action = action
        self.observation = observation


def initial_belief(tables: Tables) -> Belief:
    dense: list = [0] * len(tables.states)
    for s, p in tables.b0:
        dense[s] = p
    return tuple(dense)


def _predicted(tables: Tables, belief: Sequence[Number], action: int) -> Dict[int, Number]:
    """Σ_s T[a][s][s'] · b(s), over the successor states s' with positive mass."""
    if len(belief) != len(tables.states):
        raise ValueError("belief length does not match the tables")
    predicted: Dict[int, Number] = {}
    for s, weight in enumerate(belief):
        if weight == 0:
            continue
        for sp, p in tables.T[action][s]:
            predicted[sp] = predicted.get(sp, 0) + p * weight
    return predicted


def observation_likelihood(tables: Tables, belief: Sequence[Number], action: int,
                           observation: int) -> Number:
    """P(o | b, a) = Σ_s' Z[a][s'][o] · Σ_s T[a][s][s'] · b(s), the normalizer of `update`."""
    total: Number = 0
    for sp, weight in _predicted(tables, belief, action).items():
        likelihood = dict(tables.Z[action][sp]).get(observation, 0)
        if likelihood != 0:
            total += likelihood * weight
    return total


def update(tables: Tables, belief: Sequence[Number], action: int, observation: int) -> Belief:
    predicted = _predicted(tables, belief, action)
    posterior: Dict[int, Number] = {}
    for sp, weight in predicted.items():
        likelihood = dict(tables.Z[action][sp]).get(observation, 0)
        if likelihood != 0:
            posterior[sp] = likelihood * weight
    total = sum(posterior.values())
    if total == 0:
        raise ObservationOutsideModel(tables.actions[action], tables.observations[observation])
    dense: list = [0] * len(tables.states)
    for sp, weight in posterior.items():
        dense[sp] = weight / total
    return tuple(dense)
