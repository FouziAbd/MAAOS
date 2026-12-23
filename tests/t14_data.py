"""Phase T14 data harness: the validation and the final sets (not a test module).

ADR `docs/decisions/T14_HYBRID_PROPOSALS.md`, "Data, arms and budgets". Development data are T13's
(`tests/t13_data.py`); this module offers none. Every source gives `pomdp.score.AttemptEpisode`.

    stream_episode, stream   a door domain through T8's collector, recorded as T13 records it
    generated_model, generated_training, generated_test
                             a generated model with its true values, and episodes sampled exactly
                             from it by T13's sampler
    door_starts, model_starts
                             the start documents of a set, with their roles

    set           door domain, backend base, streams      generated models, training seeds, episodes
    validation    jam    12,000,000    1 of 100           G300 to G302    1    100
    final_a       wedge  14,000,000   30 of 500
    final_b                                               G400 to G419    3    500 (test: 500)

Every set is closed: a function that returns anything of it raises `SetClosed` unless its caller
passes `allow` with the set's own name; only the runner does, after the commit that opens the set.
What the ADR does not register (a set, a domain, a stream, an episode, a model, a training seed, a
size) raises `ValueError`, and does so before anything is drawn.

Seeds. Stream d, episode e of a door set: base + 10,000 d + e for the backend, + 1,000,000 for the
planner. A generated set: the first eight bytes, big-endian, of `sha256("t14|<set>|G<i>|<purpose>|
<k>")`; the purposes are `values` (k = 0), `train` (k the training seed) and `test` (k = 0). Streams
0 to 19 of `final_a` are for training and 20 to 29 for the test.
"""
from __future__ import annotations

import dataclasses
import hashlib
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Optional, Tuple

from pomdp.fit import fitted_domain
from pomdp.generation import accept
from pomdp.patch import LOAD_STAMP
from pomdp.score import AttemptEpisode
from shared.versioning import ModelVersion
from tests import t8_data
from tests.t12_corpus import generated_document
# `_Sampler` is private to T13's harness. It is imported and not copied: T14's episodes are drawn by
# the same code, from other seeds.
from tests.t13_data import DoorSet, GeneratedModel, SetClosed, _Sampler, refused, twin_offers
from tests.t13_runs import Injection, door_injections, injections

VALIDATION, FINAL_A, FINAL_B = "validation", "final_a", "final_b"
SETS = (VALIDATION, FINAL_A, FINAL_B)
TRAINING_STREAMS, TEST_STREAMS = range(20), range(20, 30)              # of `final_a`
GENERATED_VERSION = ModelVersion(0, "t14-generated")


# ── the sets ────────────────────────────────────────────────────────────────────────────────
def check_open(name: str, allow: Optional[str]) -> None:
    """Refuse a set without its own token."""
    if name not in SETS:
        raise ValueError(f"unknown set {name!r}; the sets are {SETS}")
    if allow != name:
        raise SetClosed(f"{name} is closed: pass allow={name!r}, which the runner gives after the "
                        f"commit that opens it (got {allow!r})")


@dataclass(frozen=True)
class GeneratedSet:
    """The registered models of a set, its training seeds per model, and the most episodes of a
    training seed and of the test."""
    models: range
    seeds: int
    episodes: int
    test_episodes: int


#: (set, domain) -> the episodes of the executive loop.
LOOP_SETS: Mapping[Tuple[str, str], DoorSet] = {
    (VALIDATION, "jam"): DoorSet(12_000_000, 1, 100),
    (FINAL_A, "wedge"): DoorSet(14_000_000, 30, 500),
}
#: set -> the generated models.
GENERATED_SETS: Mapping[str, GeneratedSet] = {
    VALIDATION: GeneratedSet(range(300, 303), 1, 100, 0),
    FINAL_B: GeneratedSet(range(400, 420), 3, 500, 500),
}


def _within(what: str, n: int, most: int) -> None:
    if not 0 <= n <= most:
        raise ValueError(f"{what} {n}: the set has {what} 0 to {most}")


# ── the door domains ────────────────────────────────────────────────────────────────────────
def _door(name: str, domain: str, allow: Optional[str]) -> DoorSet:
    check_open(name, allow)
    if (name, domain) not in LOOP_SETS:
        raise ValueError(f"no such episodes of {domain!r} are registered in {name}")
    return LOOP_SETS[name, domain]


def stream_episode(name: str, domain: str, d: int, e: int, allow: Optional[str] = None
                   ) -> AttemptEpisode:
    """Episode e of stream d, through the real loop: the record of `tests.t13_data.stream_episode`
    on the seeds of this phase."""
    registered = _door(name, domain, allow)
    registered.seed(d, e)                                     # the range
    setup = dataclasses.replace(t8_data.SETUPS[domain], backend_base=registered.base)
    built, track = t8_data.loop(setup, d, e)
    result = built.run()
    episode = t8_data.record(result, track, setup.literal_state,
                             setup.package.ENCODER.action_name)
    executed = [entry for entry in result.history.entries
                if entry.execution is not None and entry.selected_call is not None]
    return AttemptEpisode(episode.initial, episode.transitions,
                          tuple(twin_offers(domain, entry.pre_state) for entry in executed),
                          tuple(refused(entry.execution) for entry in executed))


def stream(name: str, domain: str, d: int, n: int, allow: Optional[str] = None
           ) -> Tuple[AttemptEpisode, ...]:
    """The first n episodes of stream d of a set."""
    registered = _door(name, domain, allow)
    _within("stream", d, registered.streams - 1)
    _within("size", n, registered.episodes)
    return tuple(stream_episode(name, domain, d, e, allow) for e in range(n))


def door_starts(name: str, domain: str, allow: Optional[str] = None) -> Tuple[Injection, ...]:
    """The starts of a door set. Validation has no null start but the true document."""
    _door(name, domain, allow)
    return door_injections(domain, preserving=name != VALIDATION)


# ── the generated models ────────────────────────────────────────────────────────────────────
def set_of_model(index: int) -> str:
    """The set a generated model belongs to."""
    for name, registered in GENERATED_SETS.items():
        if index in registered.models:
            return name
    raise ValueError(f"G{index} belongs to no registered set")


def _generated(index: int, allow: Optional[str]) -> GeneratedSet:
    name = set_of_model(index)
    check_open(name, allow)
    return GENERATED_SETS[name]


def model_seed(index: int, purpose: str, k: int) -> int:
    text = f"t14|{set_of_model(index)}|G{index}|{purpose}|{k}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def generated_model(index: int, allow: Optional[str] = None) -> GeneratedModel:
    """G<index> with its true values, drawn as T13 draws them: uniformly from 2/20, 3/20, ...,
    18/20, independently per parameter in declaration order."""
    _generated(index, allow)
    document = generated_document(index, beyond=True)
    domain, problem = accept(document, LOAD_STAMP)
    rng = random.Random(model_seed(index, "values", 0))
    values = {p.name: Fraction(rng.randint(2, 18), 20) for p in domain.parameters}
    return GeneratedModel(index, document, fitted_domain(domain, values, GENERATED_VERSION),
                          problem)


def _sampled(index: int, purpose: str, k: int, n: int, allow: Optional[str]
             ) -> Tuple[AttemptEpisode, ...]:
    sampler = _Sampler(generated_model(index, allow))
    rng = random.Random(model_seed(index, purpose, k))
    return tuple(sampler.episode(rng) for _ in range(n))


def generated_training(index: int, k: int, n: int, allow: Optional[str] = None
                       ) -> Tuple[AttemptEpisode, ...]:
    """The first n episodes of training seed k of G<index>: a smaller size is a prefix."""
    registered = _generated(index, allow)
    _within("training seed", k, registered.seeds - 1)
    _within("size", n, registered.episodes)
    return _sampled(index, "train", k, n, allow)


def generated_test(index: int, n: int, allow: Optional[str] = None) -> Tuple[AttemptEpisode, ...]:
    """The first n test episodes of G<index>."""
    _within("size", n, _generated(index, allow).test_episodes)
    return _sampled(index, "test", 0, n, allow)


def model_starts(index: int, allow: Optional[str] = None) -> Tuple[Injection, ...]:
    """The starts of a generated model, in the group `G<index>`. Validation has no null start but
    the true document."""
    return injections(generated_model(index, allow).document, None, f"G{index}",
                      preserving=set_of_model(index) != VALIDATION)
