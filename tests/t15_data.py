"""Phase T15: the benchmark. Its starts, their witnesses, the screen, the units, the seeds and the
manifest (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 15, subtask S8. From the
repository root:

    python -B -m tests.t15_data --protocol [--out DIR]     writes benchmark.json

    learning_seed, exploration_seed, evaluation_seed, held_out_seed, screen_seed, generated_seed
                            15.5: the registered seeds; `seed_ranges` their layout
    null_starts, singles, doubles, regression, starts, jam_starts
                            15.1: the starts by T13's rules (`tests.t13_injections`)
    witnesses, replay, search
                            15.2: the inverse of a removal through the validator and the table
                            of 6.2, and the search after one that fails
    collect_screen, screen_class, planning_gap, planning_relevant
                            15.3: the screen. No learner is in it
    final_units, validation_units, scheduled_solves
                            15.4 and 15.5: the units with their arms
    generated_model, generated_episodes
                            the models and the episodes of the open loop
    manifest                15.6

Every set but development is closed. A function that gives a seed or a datum of a closed set raises
`SetClosed` unless its caller passes `allow` with the name of the set, which only the runner does,
after the commit that opens it. What the ADR does not register raises `ValueError`. The layout
(`seed_ranges`, the units, the manifest) draws nothing and needs no token.

Readings, where the text leaves a choice (the owner sees them before the protocol freeze).

    15.1  the strata of the draw of the doubles are named `E` (no R2 component) and `mixed`
    15.2  a direct witness has to give back the written document its element was removed from, so
          that an operation at another position is not one; the operations of the search are T13's
          candidates that the table admits
    15.3  the search is exhaustive (project owner, 2026-12-25): every admissible F1 and F2 repair at
          each of its two steps, also an F2 repair where an F1 repair lowers the contradictions,
          whatever stage F would take first; only the 18 gated starts with an R2 component become
          B or O; the evidence is collected at prior means
    15.4  a contrast arm is one more arm of a unit that is there; on validation the open loop has
          S1 and the four historical factors (project owner, 2026-12-25), in Final B S1 alone
    15.5  the list of Final A is null, stratum E, R2 singles, mixed doubles, regression, each start
          by start, and then the added streams; the first look has k = 0; L and H0 have the null
          streams 0 to 11; the explorer of the screen has the offset of the others
          a seed is the first eight bytes, big-endian, of its sha256, as in T13 and T14; the values
          of a generated model have the label `values` in the place of the stream; its null start is
          its own document alone; G500 to G539 have five streams and the label `validation`
          development has no block for held-out episodes and for the screen: they take the upper
          part of its learning block, above unit 499
    15.6  the generator's own check is that of `pomdp.score.start_model`: the rules of
          `pomdp.generation` and that the document loads

Privileged inputs. The witnesses, the relevance of a start and the populations read the true
document. They describe the benchmark; no learner reads them.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import random
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from pomdp.admissible import Reader, Refusal, admit, effects, relaxations
from pomdp.candidates import candidates
from pomdp.compile import Tables
from pomdp.deployment import (
    Values,
    canonical,
    deployment_tables,
    fitted_values,
    load_policy,
    prior_values,
    qmdp_policy,
    read_binding,
    sha256,
    solver_input,
    true_values,
    written_form,
    TEST_QMDP,
    SolverSettings,
)
from pomdp.fit import Episode, fitted_domain
from pomdp.generation import accept, check_document, interface_of
from pomdp.patch import (
    LOAD_STAMP,
    AddEffect,
    AddPrecondition,
    Lineage,
    NarrowCase,
    Operation,
    PatchStamp,
    atom_from_json,
    commit,
    open_lineage,
    operation_to_json,
)
from pomdp.score import AttemptEpisode, Evidence, GrammarRefused, score_document, start_model
from pomdp.session import GRID, HORIZON, SCHEDULED, InForce
from pomdp.store import EXPLORATION, GREEDY, ObservationView, learning_episodes, separate
from shared.orchestration_config import OrchestrationConfig
from shared.skill_ir import Predicate
from shared.versioning import ModelVersion
from tests.t12_corpus import base_document, generated_document
from tests.t13_data import GeneratedModel, SetClosed, _Sampler
from tests.t13_eval import compare_families
# The rule of a removal is T13's. Its parts are private to that harness; they are imported and not
# written again, so that a pair is two removals by one rule.
from tests.t13_injections import (
    R1,
    R2,
    R3,
    Element,
    Removal,
    _bare,
    _effect_groups,
    _lists,
    _removals,
    _sign,
    _text,
    removals,
)
from tests.t15_eval import Rules, attempts_of, episode_return
from tests.t15_loop import EXPLORATION_OFFSET, run_episode
from tests.t15_stats import largest_count
from tests.t8_data import SETUPS, DomainSetup

Json = Dict[str, Any]
ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = ROOT / "docs" / "thesis" / "results" / "t15" / "protocol"
FORMAT = "maaos-t15-benchmark/1"
VERSION = ModelVersion(1, "t15-screen")
STAMP = PatchStamp("0", "tests.t15_data")
BUDGET = OrchestrationConfig().executive_step_budget
#: The committed model of a door domain with its true values.
TRUE_MODEL = {"jam": ROOT / "domains" / "cooperative_grid_po" / "artifacts" / "true_model.json",
              "wedge": ROOT / "domains" / "cooperative_grid_wedge_po" / "artifacts" / "true_model.json"}


# ── 1. the sets and their seeds (15.5) ──────────────────────────────────────────────────────
DEVELOPMENT, VALIDATION, FINAL = "development", "validation", "final"
SETS = (DEVELOPMENT, VALIDATION, FINAL)


def check_open(name: str, allow: Optional[str]) -> None:
    """Refuse a closed set: `allow` must be its name."""
    if name not in SETS:
        raise ValueError(f"unknown set {name!r}; the sets are {SETS}")
    if name != DEVELOPMENT and allow != name:
        raise SetClosed(f"{name} is closed: pass allow={name!r}, which the runner gives after the "
                        f"commit that opens it (got {allow!r})")


@dataclass(frozen=True)
class Block:
    """The seeds of one use in one set: `base + stride * place + index`, for the places there are
    and the registered indices."""
    base: int
    stride: int
    places: int
    indices: Tuple[range, ...]

    def seed(self, place: int, index: int) -> int:
        if not 0 <= place < self.places or not any(index in r for r in self.indices):
            raise ValueError(f"place {place}, index {index}: the block has {self.places} places "
                             f"and the indices {[[r[0], r[-1]] for r in self.indices]}")
        return self.base + self.stride * place + index

    def ranges(self, place: int, offset: int = 0) -> List[List[int]]:
        """The first and the last seed of every run of indices of a place."""
        return [[offset + self.seed(place, r[0]), offset + self.seed(place, r[-1])]
                for r in self.indices]


#: Units: 64 starts x 5 streams on validation; at most 663 + 30 x 30 on Final A (30 starts x 40).
VALIDATION_STREAMS, STREAM_OPTIONS = 5, (10, 30, 40)
MOST_UNITS = {DEVELOPMENT: 500, VALIDATION: 320, FINAL: 1_563}
EPISODES = (range(HORIZON),)
#: 100 episodes at each scheduled look before the horizon and 500 at it, by the look's end.
EVALUATED: Mapping[int, range] = {
    **{end: range(100 * k, 100 * k + 100) for k, end in enumerate(SCHEDULED[:-1])},
    HORIZON: range(1_000, 1_500)}
#: The indices 0 to 599 without a gap, and those of the horizon.
EVALUATION_INDICES = (range(100 * len(SCHEDULED[:-1])), EVALUATED[HORIZON])
HELD_OUT = range(500)
COLLECTED, SCREENED = range(500), range(500, 1_000)

LEARNING: Mapping[str, Block] = {
    DEVELOPMENT: Block(20_000_000, 10_000, MOST_UNITS[DEVELOPMENT], EPISODES),
    VALIDATION: Block(30_000_000, 10_000, MOST_UNITS[VALIDATION], EPISODES),
    FINAL: Block(40_000_000, 10_000, MOST_UNITS[FINAL], EPISODES)}
EVALUATION: Mapping[str, Block] = {
    DEVELOPMENT: Block(26_000_000, 2_000, MOST_UNITS[DEVELOPMENT], EVALUATION_INDICES),
    VALIDATION: Block(36_000_000, 2_000, MOST_UNITS[VALIDATION], EVALUATION_INDICES),
    FINAL: Block(60_000_000, 2_000, MOST_UNITS[FINAL], EVALUATION_INDICES)}
HELD: Mapping[str, Block] = {
    DEVELOPMENT: Block(25_000_000, 1_000, MOST_UNITS[DEVELOPMENT], (HELD_OUT,)),
    FINAL: Block(70_000_000, 1_000, MOST_UNITS[FINAL], (HELD_OUT,))}
#: The place of a screen block is 5 * start + stream, the start by its place in `starts()`.
SCREEN: Mapping[str, Block] = {
    DEVELOPMENT: Block(25_500_000, 1_000, MOST_UNITS[VALIDATION], (COLLECTED, SCREENED)),
    VALIDATION: Block(38_000_000, 1_000, MOST_UNITS[VALIDATION], (COLLECTED, SCREENED))}


def _seed(blocks: Mapping[str, Block], name: str, place: int, index: int, allow: Optional[str]
          ) -> int:
    check_open(name, allow)
    if name not in blocks:
        raise ValueError(f"no such seeds are registered in {name}")
    return blocks[name].seed(place, index)


def learning_seed(name: str, u: int, e: int, allow: Optional[str] = None) -> int:
    """The backend's seed of episode e of unit u."""
    return _seed(LEARNING, name, u, e, allow)


def exploration_seed(name: str, u: int, e: int, allow: Optional[str] = None) -> int:
    """The explorer's seed of episode e of unit u, which `run_episode` takes by itself."""
    return learning_seed(name, u, e, allow) + EXPLORATION_OFFSET


def evaluation_seed(name: str, u: int, i: int, allow: Optional[str] = None) -> int:
    """The backend's seed of evaluation episode i of unit u; `EVALUATED` has the i of a look."""
    return _seed(EVALUATION, name, u, i, allow)


def held_out_seed(name: str, u: int, i: int, allow: Optional[str] = None) -> int:
    """The backend's seed of held-out episode i of unit u."""
    return _seed(HELD, name, u, i, allow)


def screen_seed(name: str, start: int, stream: int, i: int, allow: Optional[str] = None) -> int:
    """The backend's seed i of the screen of a start, by its place in `starts()`, on a stream:
    the indices `COLLECTED` for the evidence and `SCREENED` for the evaluation."""
    if not 0 <= stream < VALIDATION_STREAMS:
        raise ValueError(f"stream {stream}: the screen has {VALIDATION_STREAMS}")
    return _seed(SCREEN, name, VALIDATION_STREAMS * start + stream, i, allow)


def seed_ranges(name: str, units: int) -> Dict[str, List[List[int]]]:
    """use -> the first and the last seed of every run of consecutive seeds, for the units 0 to
    `units` - 1 of a set, place by place."""
    if not 0 <= units <= MOST_UNITS[name]:
        raise ValueError(f"{units} units: {name} has at most {MOST_UNITS[name]}")

    def of(block: Block, places: int, offset: int = 0) -> List[List[int]]:
        return [r for p in range(places) for r in block.ranges(p, offset)]
    out = {"learning": of(LEARNING[name], units),
           "learning, explorer": of(LEARNING[name], units, EXPLORATION_OFFSET),
           "evaluation": of(EVALUATION[name], units)}
    if name in HELD:
        out["held-out"] = of(HELD[name], units)
        out["held-out, explorer"] = of(HELD[name], units, EXPLORATION_OFFSET)
    if name in SCREEN:
        block = SCREEN[name]
        both = [block.ranges(p) for p in range(block.places)]
        out["screen, collection"] = [first for first, _ in both]
        out["screen, collection, explorer"] = [[EXPLORATION_OFFSET + x for x in first]
                                               for first, _ in both]
        out["screen, evaluation"] = [second for _, second in both]
    return out


# ── 2. the starts (15.1) ────────────────────────────────────────────────────────────────────
WEDGE, JAM = "wedge", "jam"
NULL, SINGLE, DOUBLE, REGRESSION = "null", "single", "double", "regression"
TRUE = "true"
#: The strata: before the screen a start with an R2 component is in `WITH_R2`; the screen puts it
#: in B or in O.
E, B, O, WITH_R2, UNVERIFIED_START = "E", "B", "O", "R2", "unverified"  # noqa: E741
#: The strata of the draw of the doubles, with how many are drawn from each.
DRAWN = {"E": 20, "mixed": 10}


@dataclass(frozen=True)
class Start:
    """A start: its removals and the written form of its document."""
    id: str
    domain: str
    group: str
    rules: Tuple[str, ...]
    removals: Tuple[str, ...]
    document: Json

    @property
    def sha256(self) -> str:
        """The digest of the canonical document, as `tests.t15_eval` names it."""
        return sha256(canonical(self.document))

    @property
    def with_r2(self) -> bool:
        return R2 in self.rules

    @property
    def stratum(self) -> str:
        """By the rules of its removals alone: before the witnesses and the screen."""
        if self.group in (NULL, REGRESSION):
            return self.group
        return WITH_R2 if self.with_r2 else E

    @property
    def gated(self) -> bool:
        """In the population of a gate item."""
        return self.group != REGRESSION


@functools.lru_cache(maxsize=None)
def true_start(domain: str = WEDGE) -> Start:
    """The true document as a start."""
    return Start(TRUE, domain, NULL, (), (), written_form(base_document(domain)))


@functools.lru_cache(maxsize=None)
def _kept(domain: str) -> Tuple[Removal, ...]:
    return removals(base_document(domain), domain)[0]


def _group(r: Removal) -> str:
    return NULL if not r.changing else REGRESSION if r.known else SINGLE


@functools.lru_cache(maxsize=None)
def _single_removals(domain: str) -> Tuple[Start, ...]:
    """The true document and every removal of a domain, in T13's order."""
    return (true_start(domain),) + tuple(
        Start(r.id, domain, _group(r), (r.rule,), (r.id,), written_form(r.document))
        for r in _kept(domain))


def _of(group: str) -> Tuple[Start, ...]:
    return tuple(s for s in _single_removals(WEDGE) if s.group == group)


def null_starts() -> Tuple[Start, ...]:
    """The true document and the removals that keep its meaning."""
    return _of(NULL)


def singles() -> Tuple[Start, ...]:
    """The removals that change the meaning and are no known case."""
    return _of(SINGLE)


def regression() -> Tuple[Start, ...]:
    """The known cases. In no gated number."""
    return _of(REGRESSION)


def jam_starts() -> Tuple[Start, ...]:
    """The development starts: the true document of Jam and its removals."""
    return _single_removals(JAM)


Removed = Tuple[Element, Json]


@functools.lru_cache(maxsize=None)
def _by_id(domain: str, done: Tuple[str, ...]) -> Dict[str, Removed]:
    """The removals from a document, by id: the removed element and the document after it. `done`
    are the removals that led to the document."""
    before = base_document(domain)
    for i, name in enumerate(done):
        before = _by_id(domain, done[:i])[name][1]
    return {f"{rule}:{':'.join(element[1:])}": (element, doc)
            for rule, element, doc in _removals(before)}


def removed(domain: str, names: Sequence[str]) -> Json:
    """The document after the named removals, one after the other, each by T13's rule on what the
    one before it left. It passes T13's document check, or `ValueError`."""
    document = base_document(domain)
    for i, name in enumerate(names):
        document = _by_id(domain, tuple(names[:i]))[name][1]
    problems = check_document(document, interface_of(*accept(base_document(domain), LOAD_STAMP)))
    if problems:
        raise ValueError(f"{' & '.join(names)}: {problems[0]}")
    return written_form(document)


@functools.lru_cache(maxsize=None)
def pairs(domain: str = WEDGE) -> Tuple[Start, ...]:
    """Every pair of two singles, by sorted id."""
    rule = {s.id: s.rules[0] for s in _single_removals(domain) if s.group == SINGLE}
    return tuple(Start(" & ".join(two), domain, DOUBLE, tuple(rule[x] for x in two), two,
                       removed(domain, two))
                 for two in itertools.combinations(sorted(rule), 2))


def draw_seed(stratum: str) -> int:
    """The first eight bytes, big-endian, of the sha256 of `t15|doubles|<stratum>`."""
    return _digest_seed(f"t15|doubles|{stratum}")


def _digest_seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")


def drawn(population: Iterable[str], stratum: str) -> Tuple[str, ...]:
    """The registered draw without replacement from the sorted identifiers, in the order drawn."""
    return tuple(random.Random(draw_seed(stratum)).sample(sorted(population), DRAWN[stratum]))


def pairs_of(stratum: str) -> Tuple[Start, ...]:
    """The pairs of a stratum of the draw."""
    if stratum not in DRAWN:
        raise ValueError(f"unknown stratum {stratum!r}; the strata are {tuple(DRAWN)}")
    return tuple(p for p in pairs() if p.with_r2 == (stratum == "mixed"))


def doubles() -> Tuple[Start, ...]:
    """The 30 drawn pairs: those of E, then the mixed ones, each by id."""
    chosen = {x for stratum in DRAWN
              for x in drawn((p.id for p in pairs_of(stratum)), stratum)}
    return tuple(p for stratum in DRAWN for p in pairs_of(stratum) if p.id in chosen)


def starts() -> Tuple[Start, ...]:
    """The 64 starts of validation and of Final A: null, singles, doubles, regression."""
    return null_starts() + singles() + doubles() + regression()


# ── 3. the inverse witnesses (15.2) ─────────────────────────────────────────────────────────
PASSED, FOUND = "passed", "found by search"
NOT_EXPRESSIBLE, UNVERIFIED = "not expressible", "unverified"
DISPOSITIONS = (PASSED, FOUND, NOT_EXPRESSIBLE, UNVERIFIED)
#: The registered bounds of the search after a direct witness that failed.
SEARCH_DEPTH, SEARCH_SECONDS = 2, 600
#: Where a disposition puts a start that is made of R1 and R3 removals.
STRATUM_OF = {PASSED: E, FOUND: E, NOT_EXPRESSIBLE: O, UNVERIFIED: UNVERIFIED_START}

Patch = Tuple[Operation, ...]


@dataclass(frozen=True)
class Witness:
    """The patches, applied one after the other to a start, that lead to a document equal in
    meaning to the true one; `reason` says why the direct inverse is not one."""
    start: str
    steps: Tuple[Patch, ...]
    disposition: str
    reason: str

    def to_json(self) -> Json:
        return {"start": self.start, "disposition": self.disposition, "reason": self.reason,
                "steps": [[operation_to_json(op) for op in step] for step in self.steps]}


class NoInverse(ValueError):
    """A removal that one operation does not put back."""


def inverse(before: Json, element: Element, lineage: Lineage) -> Operation:
    """The operation that puts a removed element back where `before`, the document it was removed
    from, has it; the identifiers are those of the lineage."""
    kind, where, *rest = element
    if kind == "dependency":
        cases = next(cases for node, _, _, cases in _lists(before) if node == where)
        held = [(i, at, atom) for i, c in enumerate(cases) for at, atom in enumerate(c["when"])
                if _bare(atom) == rest[0]]
        ids = lineage.ids(where)
        if len(held) != 1 or len(ids) != len(cases):
            raise NoInverse(f"{rest[0]} was in {len(held)} cases of {where}, and {len(ids)} of "
                            f"{len(cases)} cases are left")
        (i, at, atom), = held
        return NarrowCase(where, ids[i], atom_from_json(atom), at)
    skill = next(s for s in before["domain"]["skills"] if s["name"] == where)
    if kind == "effect":
        label, sign, text = rest
        listed = dict(_effect_groups(skill))[label]
        at = next(i for i, e in enumerate(listed)
                  if (_sign(e["positive"]), _text(e["predicate"])) == (sign, text))
        return AddEffect(where, label, sign == "+", _literal(listed[at]["predicate"]), at)
    sign, text = rest
    listed = skill["preconditions" if sign == "+" else "negative_preconditions"]
    at = next(i for i, p in enumerate(listed) if _text(p) == text)
    return AddPrecondition(where, sign == "+", _literal(listed[at]), at)


def _literal(data: Mapping[str, Any]) -> Predicate:
    return Predicate(data["name"], tuple(data.get("args", [])))


def _before(start: Start, k: int) -> Json:
    """The document that removal k of a start was made from."""
    earlier = start.removals[:k]
    return (_by_id(start.domain, earlier[:-1])[earlier[-1]][1] if earlier
            else base_document(start.domain))


def replay(start: Start, steps: Sequence[Patch]) -> str:
    """Why the patches are not the direct inverse of the removals of a start, the last removal
    first; empty when they are. Each has to pass the table of 6.2 on the document it applies to
    and to give back the written document its element was removed from, so at its original
    position; the last document has to be equal in meaning to the true one."""
    if len(steps) != len(start.removals):
        return f"{len(steps)} steps for {len(start.removals)} removals"
    lineage = open_lineage(start.document)
    for k, patch in zip(reversed(range(len(steps))), steps):
        applied = admit(lineage, patch)
        if isinstance(applied, Refusal):
            return f"{start.removals[k]}: {applied.kind}: {applied.message}"
        lineage = commit(lineage, applied, STAMP)
        if lineage.document() != written_form(_before(start, k)):
            return f"{start.removals[k]}: not what was removed, or not where it was"
    found = compare_families(true_start(start.domain).document, lineage.document())
    return "" if found.family else f"not equal in meaning: {found.difference}"


def direct_witness(start: Start) -> Tuple[Tuple[Patch, ...], str]:
    """The inverses of a start's removals, the last removal first, and why they are no witness,
    empty when they are one. An inverse creates and deletes no case, so the identifiers of the
    start's lineage serve every step."""
    lineage, steps = open_lineage(start.document), []
    for k in reversed(range(len(start.removals))):
        element = _by_id(start.domain, start.removals[:k])[start.removals[k]][0]
        try:
            steps.append((inverse(_before(start, k), element, lineage),))
        except NoInverse as x:
            return tuple(steps), f"{start.removals[k]}: {x}"
    return tuple(steps), replay(start, steps)


def moves(lineage: Lineage) -> Iterator[Patch]:
    """The patches of one step of the search: T13's candidates, which `admit` then judges. T13
    proposes no patch after which a case or a test is newly inactive."""
    return (c.operations for c in candidates(lineage))


def search(true: Json, start: Json, *, limit: float = SEARCH_SECONDS,
           clock: Callable[[], float] = time.monotonic,
           moves: Callable[[Lineage], Iterable[Patch]] = moves
           ) -> Tuple[str, Tuple[Patch, ...]]:
    """Every sequence of at most `SEARCH_DEPTH` admissible patches, the shorter ones first, until
    one gives a document equal in meaning to the true one. A search that the limit ends says
    nothing of the start: it is unverified."""
    began, origin = clock(), open_lineage(start)
    seen: Set[str] = {sha256(origin.text.encode("utf-8"))}
    level: List[Tuple[Lineage, Tuple[Patch, ...]]] = [(origin, ())]
    for depth in range(1, SEARCH_DEPTH + 1):
        after: List[Tuple[Lineage, Tuple[Patch, ...]]] = []
        for lineage, steps in level:
            if steps:                                    # stated at the step before, committed here
                lineage = _committed(lineage, steps[-1])
            for patch in moves(lineage):
                if clock() - began > limit:
                    return UNVERIFIED, ()
                applied = admit(lineage, patch)
                if isinstance(applied, Refusal):
                    continue
                key = sha256(applied.text.encode("utf-8"))
                if key in seen:
                    continue
                seen.add(key)
                if compare_families(true, applied.document()).family:
                    return FOUND, (*steps, patch)
                if depth < SEARCH_DEPTH:
                    after.append((lineage, (*steps, patch)))
        level = after
    return NOT_EXPRESSIBLE, ()


def _committed(lineage: Lineage, patch: Patch) -> Lineage:
    applied = admit(lineage, patch)
    if isinstance(applied, Refusal):
        raise ValueError(f"not admissible: {applied.message}")
    return commit(lineage, applied, STAMP)


def witness(start: Start, *, limit: float = SEARCH_SECONDS,
            clock: Callable[[], float] = time.monotonic,
            moves: Callable[[Lineage], Iterable[Patch]] = moves) -> Witness:
    """The direct inverse, or what one exhaustive search says when it fails."""
    steps, reason = direct_witness(start)
    if not reason:
        return Witness(start.id, steps, PASSED, "")
    disposition, steps = search(true_start(start.domain).document, start.document, limit=limit,
                                clock=clock, moves=moves)
    return Witness(start.id, steps, disposition, reason)


@functools.lru_cache(maxsize=None)
def witnesses() -> Tuple[Witness, ...]:
    """Of the 10 singles and of all 45 pairs without an R2 component, drawn or not."""
    return tuple(witness(s) for s in singles() + pairs() if not s.with_r2)


def strata() -> Dict[str, str]:
    """The stratum of every start before the screen, with what the witnesses say."""
    found = {w.start: STRATUM_OF[w.disposition] for w in witnesses()}
    return {s.id: found[s.id] if s.stratum == E else s.stratum for s in starts()}


# ── 4. the screen (15.3) ────────────────────────────────────────────────────────────────────
#: The bytes of a policy for the tables, and its kind.
Solve = Callable[[Tables], Tuple[bytes, str]]
#: The mean return of a document at its values.
Evaluate = Callable[[Json, Values], Fraction]
#: A planning-relevant start has a mean gap of at least this.
RELEVANT_GAP = Fraction(1, 20)
SCREEN_REPAIRS = 2


def in_force(document: Json, values: Values, solve: Solve) -> InForce:
    """A document at its values with its policy, for episodes outside a unit. A policy that was
    solved from other tables is refused. No transaction stands behind it."""
    tables = deployment_tables(document, values)
    policy, kind = solve(tables)
    digest = sha256(solver_input(tables))
    if read_binding(policy, kind).tables_sha256 != digest:
        raise ValueError("the policy was solved from other tables")
    return InForce(1, "", document, values, tables, load_policy(policy, kind), VERSION, digest,
                   sha256(policy))


def explore(setup: DomainSetup, document: Json, seeds: Sequence[int]) -> Tuple[Episode, ...]:
    """The evidence of one explorer episode per seed, uniform over what the derived gate of the
    document offers, at its prior means. The explorer does not ask the policy, and which episodes
    it gives does not depend on the values: the belief only ends an episode, at an observation that
    has probability 0 at every value between 0 and 1."""
    here = in_force(document, prior_values(document), lambda t: (qmdp_policy(t), TEST_QMDP))
    parts = [separate(run_episode(setup, here, position=i, kind=EXPLORATION, seed=seed).recorded)
             for i, seed in enumerate(seeds)]
    return learning_episodes(ObservationView(tuple(view for view, _, _ in parts)),
                             [states for _, states, _ in parts])


def collect_screen(setup: DomainSetup, start: Start, seeds: Sequence[int]) -> Tuple[Episode, ...]:
    """The screening evidence of a start on one stream, under the start's own derived gate."""
    if SETUPS[start.domain] is not setup:
        raise ValueError(f"{start.id} is a start of {start.domain}, not of {setup.name}")
    return explore(setup, start.document, seeds)


def screen_class(start_document: Json, evidence: Sequence[Episode]) -> str:
    """B when no record contradicts the start, or when some sequence of at most two stage-F repairs
    leaves none; else O. Every repair of either form that the table admits is tried at every step,
    also one that stage F would not take first."""
    start = start_model(start_document)
    records = Evidence(start, evidence)
    failed: Set[Tuple[str, int]] = set()

    def explained(lineage: Lineage, left: int) -> bool:
        score = score_document(start, records, lineage.document())
        if not score.contradictions:
            return True
        if not left or (lineage.text, left) in failed:
            return False
        reader = Reader(lineage)
        for patch in (*relaxations(reader, score), *effects(reader, score)):
            applied = admit(lineage, patch)
            if not isinstance(applied, Refusal) and explained(commit(lineage, applied, STAMP),
                                                              left - 1):
                return True
        failed.add((lineage.text, left))
        return False
    return B if explained(open_lineage(start_document), SCREEN_REPAIRS) else O


def screen_models(true: Json, start: Json, evidence: Sequence[Episode]
                  ) -> Tuple[Tuple[Json, Values], Tuple[Json, Values]]:
    """The true document and the start, each at the values fitted on the same evidence."""
    return (true, fitted_values(true, evidence)), (start, fitted_values(start, evidence))


def planning_gap(true: Json, start: Json, evidence: Sequence[Episode], evaluate: Evaluate
                 ) -> Fraction:
    """On one stream: the return of the true document less that of the start's structure, both
    fitted on the start's explorer evidence."""
    first, second = screen_models(true, start, evidence)
    return evaluate(*first) - evaluate(*second)


def planning_relevant(gaps: Sequence[Fraction]) -> bool:
    """Whether the mean gap of the five streams reaches the threshold, in exact fractions."""
    return mean_gap(gaps) >= RELEVANT_GAP


def mean_gap(gaps: Sequence[Fraction]) -> Fraction:
    if len(gaps) != VALIDATION_STREAMS or not all(isinstance(g, Fraction) for g in gaps):
        raise ValueError(f"the screen has {VALIDATION_STREAMS} gaps, each a Fraction")
    return sum(gaps, Fraction(0)) / len(gaps)


@dataclass(frozen=True)
class Screened:
    """What the screen says of a start: its stratum, and the gap of every stream."""
    start: str
    stratum: str
    gaps: Tuple[Fraction, ...]

    def to_json(self) -> Json:
        return {"start": self.start, "stratum": self.stratum, "gaps": [str(g) for g in self.gaps],
                "mean": str(mean_gap(self.gaps)), "relevant": planning_relevant(self.gaps)}


def evaluator(setup: DomainSetup, seeds: Sequence[int], solve: Solve) -> Evaluate:
    """The mean return over one greedy episode per seed, by the return rule of decision 11."""
    def evaluate(document: Json, values: Values) -> Fraction:
        here, rules = in_force(document, values, solve), Rules.of(document, BUDGET)
        total = Fraction(0)
        for i, seed in enumerate(seeds):
            ran = run_episode(setup, here, position=i, kind=GREEDY, seed=seed)
            total += episode_return(rules, attempts_of(rules, ran.recorded))
        return total / len(seeds)
    return evaluate


# ── 5. the units and their arms (15.4, 15.5) ────────────────────────────────────────────────
ARMS = ("START", "P", "S0", "S1", "S1h", "L", "H0", "H1", "T")
#: P and S1 without exploration.
CONTRAST = ("P-nx", "S1-nx")
#: The historical order at the other factors.
FACTORS = {"S0-100": 100, "S0-1000": 1_000, "S0-10000": 10_000}
OFFLINE = frozenset({"START", "P", "S0", "S1", "S1h", "T"})
#: 15.5 and 15.4: neither START nor T runs on validation.
VALIDATION_ARMS = ("P", "S1", "S1h", "S0", *FACTORS)
#: Final A: streams per start.
NULL_STREAMS, E_STREAMS, R2_STREAMS, MIXED_STREAMS, REGRESSION_STREAMS = 40, 10, 10, 5, 3
#: The streams with a live arm, and those of the contrast.
LIVE_STREAMS, LIVE_NULL_STREAMS, CONTRAST_STREAMS = 4, 12, 4


@dataclass(frozen=True)
class Unit:
    """A unit: its position in the registered list, its start, its stream and its arms."""
    unit: int
    start: str
    stream: int
    arms: Tuple[str, ...]

    def to_json(self) -> Json:
        return {"unit": self.unit, "start": self.start, "stream": self.stream,
                "arms": list(self.arms)}


def expressible() -> Tuple[Start, ...]:
    """The 30 starts of Final A that are made of R1 and R3 removals only."""
    return tuple(s for s in starts() if s.stratum == E)


def arms_of(start: Start, stream: int) -> Tuple[str, ...]:
    """The arms of a unit of Final A, in the order of 15.4 and then the contrast."""
    held = set(OFFLINE)
    injected = start.group in (SINGLE, DOUBLE) and stream < LIVE_STREAMS
    if start.group == NULL or injected:
        held.add("H1")
    if start.group == NULL and stream < LIVE_NULL_STREAMS or injected:
        held |= {"L", "H0"}
    if start.stratum == E and stream < CONTRAST_STREAMS:
        held |= set(CONTRAST)
    return tuple(a for a in ARMS + CONTRAST if a in held)


def _base_streams(start: Start) -> int:
    if start.group == NULL:
        return NULL_STREAMS
    if start.group == REGRESSION:
        return REGRESSION_STREAMS
    if start.stratum == E:
        return E_STREAMS
    return R2_STREAMS if start.group == SINGLE else MIXED_STREAMS


def final_units(relevant: Sequence[str] = (), streams: int = E_STREAMS) -> Tuple[Unit, ...]:
    """The units of Final A when the `relevant` starts of stratum E have `streams` streams. The 663
    units that every option has come first: null, stratum E, R2 singles, mixed doubles, regression,
    start by start. So the position of a unit, and with it its seeds, depends on the option only
    for the streams the option adds."""
    order = null_starts() + expressible() + tuple(
        s for s in singles() + doubles() if s.with_r2) + regression()
    known = [s.id for s in expressible()]
    if streams not in STREAM_OPTIONS:
        raise ValueError(f"{streams} streams: the options are {STREAM_OPTIONS}")
    if len(set(relevant)) != len(relevant) or not set(relevant) <= set(known):
        raise ValueError("the planning-relevant starts are distinct starts of stratum E")
    listed = [(s, k) for s in order for k in range(_base_streams(s))]
    listed += [(s, k) for s in expressible() if s.id in relevant
               for k in range(E_STREAMS, streams)]
    return tuple(Unit(u, s.id, k, arms_of(s, k)) for u, (s, k) in enumerate(listed))


def validation_units() -> Tuple[Unit, ...]:
    """Every start on five streams."""
    return tuple(Unit(u, s.id, k, VALIDATION_ARMS) for u, (s, k) in enumerate(
        (s, k) for s in starts() for k in range(VALIDATION_STREAMS)))


def scheduled_solves(units: Sequence[Unit]) -> int:
    """By the ADR's counting: START once for a start, T once, and every arm that learns once at
    each scheduled look of a unit."""
    fixed = {(a, u.start if a == "START" else TRUE) for u in units for a in u.arms
             if a in ("START", "T")}
    return len(fixed) + len(SCHEDULED) * sum(a not in ("START", "T") for u in units for a in u.arms)


# ── 6. the generated models of the open loop ────────────────────────────────────────────────
@dataclass(frozen=True)
class Generated:
    """The registered models of a set, the sampler streams of a model, the label of its seeds, and
    the arms, which see the same episodes of a stream."""
    label: str
    models: range
    streams: int
    arms: Tuple[str, ...]


#: The rule of the phase and the historical order at its four factors, for the operating
#: characteristics on correct models. Item 3 is of S1 alone.
OPEN_LOOP_ARMS = ("S1", "S0", *FACTORS)
GENERATED: Mapping[str, Generated] = {
    DEVELOPMENT: Generated("development", range(0, 40), 10, OPEN_LOOP_ARMS),
    VALIDATION: Generated("validation", range(500, 540), VALIDATION_STREAMS, OPEN_LOOP_ARMS),
    FINAL: Generated("final_b", range(600, 700), 10, ("S1",))}
VALUES_LABEL = "values"


class ModelRefused(ValueError):
    """A generated model that the check of the generator refuses. It is reported and it leaves the
    denominator; no other index takes its place."""


def set_of_model(index: int) -> str:
    """The set a generated model belongs to."""
    for name, registered in GENERATED.items():
        if index in registered.models:
            return name
    raise ValueError(f"G{index} belongs to no registered set")


def seed_label(index: int, k: Any) -> str:
    """`t15|<set>|G<i>|<k>`, k the sampler stream or `values`."""
    return f"t15|{GENERATED[set_of_model(index)].label}|G{index}|{k}"


def generated_seed(index: int, k: int, allow: Optional[str] = None) -> int:
    """The seed of sampler stream k of G<index>."""
    name = set_of_model(index)
    check_open(name, allow)
    if not 0 <= k < GENERATED[name].streams:
        raise ValueError(f"stream {k}: a model of {name} has {GENERATED[name].streams}")
    return _digest_seed(seed_label(index, k))


def generated_model(index: int, allow: Optional[str] = None) -> GeneratedModel:
    """G<index> with its true values, drawn as T13 draws them: uniformly from 2/20, 3/20, ...,
    18/20, independently for each parameter in declaration order. `ModelRefused` when the document
    does not hold the rules of `pomdp.generation` or does not load."""
    check_open(set_of_model(index), allow)
    document = generated_document(index, beyond=True)
    try:
        start_model(document)
    except GrammarRefused as error:
        raise ModelRefused(f"G{index}: {error}") from error
    domain, problem = accept(document, LOAD_STAMP)
    rng = random.Random(_digest_seed(seed_label(index, VALUES_LABEL)))
    values = {p.name: Fraction(rng.randint(2, 18), 20) for p in domain.parameters}
    return GeneratedModel(index, document, fitted_domain(domain, values, VERSION), problem)


def generated_episodes(index: int, k: int, n: int = HORIZON, allow: Optional[str] = None
                       ) -> Tuple[AttemptEpisode, ...]:
    """The first n episodes of sampler stream k of G<index>, by T13's exact sampler: uniform among
    the calls that the preconditions of the model allow."""
    seed = generated_seed(index, k, allow)
    if not 0 <= n <= HORIZON:
        raise ValueError(f"{n} episodes: a stream has {HORIZON}")
    sampler, rng = _Sampler(generated_model(index, allow)), random.Random(seed)
    return tuple(sampler.episode(rng) for _ in range(n))


# ── 7. the manifest (15.6) ──────────────────────────────────────────────────────────────────
def _module_sha256(module: str) -> str:
    return sha256((ROOT / "tests" / f"{module}.py").read_bytes())


def _start_row(s: Start) -> Json:
    return {"id": s.id, "group": s.group, "rules": list(s.rules), "removals": list(s.removals),
            "document": s.sha256}


def _populations() -> Json:
    kept = _kept(WEDGE)
    changing = sum(r.changing for r in kept)
    table = {rule: {name: sum(r.rule == rule and _group(r) == group for r in kept) for name, group
                    in (("meaning-changing, not a known case", SINGLE),
                        ("meaning-changing, a known case", REGRESSION),
                        ("meaning-preserving", NULL))} for rule in (R1, R2, R3)}
    return {"true document": true_start().sha256,
            "rule": "tests.t13_injections.removals on the committed true document",
            "removals": len(kept), "by rule": table,
            "pairs of meaning-changing removals": changing * (changing - 1) // 2,
            "pairs of singles": {"all": len(pairs()), **{x: len(pairs_of(x)) for x in DRAWN}},
            "null": [s.id for s in null_starts()], "singles": [s.id for s in singles()],
            "doubles": [s.id for s in doubles()], "regression": [s.id for s in regression()],
            "starts": [_start_row(s) for s in starts()],
            "development": [_start_row(s) for s in jam_starts()]}


def _doubles_drawn() -> Json:
    return {x: {"seed text": f"t15|doubles|{x}", "seed": draw_seed(x),
                "seed rule": "the first 8 bytes, big-endian, of the sha256 of the seed text",
                "draw": "random.Random(seed).sample(population, count)",
                "population": sorted(p.id for p in pairs_of(x)), "count": count,
                "drawn, in the order drawn": list(drawn((p.id for p in pairs_of(x)), x))}
            for x, count in DRAWN.items()}


def _witnesses() -> Json:
    rows = witnesses()
    return {"rule": "the direct inverse, the last removal first: every step passes "
                    "pomdp.admissible.admit on the start's lineage and gives back the document its "
                    "element was removed from; then tests.t13_eval.compare_families(true, result)",
            "after a failure": {"search depth": SEARCH_DEPTH, "limit in seconds": SEARCH_SECONDS,
                                "stratum by disposition": dict(STRATUM_OF)},
            "counts": {d: sum(w.disposition == d for w in rows) for d in DISPOSITIONS},
            "rows": [w.to_json() for w in rows]}


def _contrast(units: Sequence[Unit]) -> Json:
    mine = [u for u in units if set(CONTRAST) <= set(u.arms)]
    return {"arms": list(CONTRAST), "units": len(mine),
            "starts": list(dict.fromkeys(u.start for u in mine)),
            "streams": sorted({u.stream for u in mine}),
            "what differs": "the arm makes no exploration episode; everything else is that of P "
                            "and of S1"}


def _final_units(units: Sequence[Unit]) -> Json:
    live = {arm: sum(arm in u.arms for u in units) for arm in ("H1", "L", "H0")}
    return {"rows": [u.to_json() for u in units], "count": len(units),
            "live unit-arms": {**live, "all": sum(live.values())},
            "scheduled solves": scheduled_solves(units),
            "stream options of a planning-relevant start": list(STREAM_OPTIONS),
            "added units": "after these rows, start by start in the order of stratum E, the "
                           "streams 10 to n - 1 of every planning-relevant start",
            "arms of an added unit": list(arms_of(expressible()[0], E_STREAMS)),
            "most units": MOST_UNITS[FINAL]}


def _seeds() -> Json:
    generated = {name: {f"G{i}": {VALUES_LABEL: _digest_seed(seed_label(i, VALUES_LABEL)),
                                  "streams": [_digest_seed(seed_label(i, k))
                                              for k in range(GENERATED[name].streams)]}
                        for i in GENERATED[name].models} for name in (VALIDATION, FINAL)}
    return {"form": "[first, last] of consecutive seeds, place by place; a place is a unit u, and "
                    "for the screen 5 * start + stream, the start by its place in "
                    "populations.starts",
            "evaluation indices by look": {str(end): [r[0], r[-1]] for end, r in EVALUATED.items()},
            "places": {**MOST_UNITS, "note": "the most units of a set at any stream option; of "
                                             "development, whose list is not registered, room"},
            "overlap check": "tests.test_t15_data.TestSeeds: the blocks are laid out again from "
                             "the numbers of 15.5 written by hand, compared with these ranges and "
                             "searched for a common seed at every stream option",
            "ranges": {name: seed_ranges(name, MOST_UNITS[name]) for name in SETS},
            "generated models": generated}


def _final_b() -> Json:
    mine = GENERATED[FINAL]
    return {
        "models": [f"G{mine.models[0]}", f"G{mine.models[-1]}"], "count": len(mine.models),
        "sampler streams of a model": mine.streams, "episodes of a stream": HORIZON,
        "units": len(mine.models) * mine.streams, "arms": list(mine.arms),
        "procedure": "tests.t12_corpus.generated_document(i, beyond=True) writes the model; its "
                     "values are drawn from 2/20 to 18/20, one draw per parameter in declaration "
                     "order; tests.t13_data._Sampler draws the episodes, uniform among the calls "
                     "the preconditions allow; the start is the model's own document",
        "seed text": "t15|final_b|G<i>|<k>, k the sampler stream; the values take the text with "
                     "'values' in the place of k",
        "seed rule": "the first 8 bytes, big-endian, of the sha256 of the seed text",
        "sampler": {"module": "tests/t13_data.py", "sha256": _module_sha256("t13_data")},
        "generator": {"module": "tests/t12_corpus.py", "sha256": _module_sha256("t12_corpus")},
        "invalid model": "a model that pomdp.score.start_model refuses is not replaced: it is "
                         "reported and its units leave the denominator; the count allowed is then "
                         "the largest whose exact one-sided 95 percent upper bound is below 0.05 "
                         "at the number of units left (tests.t15_stats.largest_count)",
        "count allowed at all units": largest_count(len(mine.models) * mine.streams,
                                                    Fraction(1, 20)),
        "structural event": "any structural change that the look transaction would deploy, forced "
                            "or tested, provisional or rolled back included; there is no "
                            "deployment into a loop",
        "validation": {"models": [f"G{GENERATED[VALIDATION].models[0]}",
                                  f"G{GENERATED[VALIDATION].models[-1]}"],
                       "sampler streams of a model": GENERATED[VALIDATION].streams,
                       "arms": list(GENERATED[VALIDATION].arms),
                       "use": "diagnostic: the shares of units with a structural event are set "
                              "beside each other; no rule, factor, weight, threshold or horizon is "
                              "chosen from them",
                       "seed text": "t15|validation|G<i>|<k>"}}


#: characteristic -> the strata it is read on and the units of them that it is a share of.
CHARACTERISTICS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("the initial model, which is correct, is changed", (NULL,), "every complete unit"),
    ("an incorrect edge that the start does not have is deployed at some look (item 8)",
     (E, WITH_R2, REGRESSION), "every complete unit"),
    ("an incorrect edge, of the start or not, is deployed at some look", (E, WITH_R2, REGRESSION),
     "every complete unit"),
    ("an incorrect edge of the start is left at the horizon", (E, WITH_R2, REGRESSION),
     "the units whose start has one"),
    ("semantically recovered at the horizon", (E, WITH_R2, REGRESSION), "every complete unit"),
    ("partial structural progress at the horizon", (E, WITH_R2, REGRESSION), "every complete unit"),
    ("relapse after a recovery", (E, WITH_R2, REGRESSION),
     "the units recovered at a look before the last"),
    ("the head in force at the horizon contradicts a record", (NULL, E, WITH_R2, REGRESSION),
     "every complete unit"),
    ("affected by a class-B fault", (NULL, E, WITH_R2, REGRESSION), "every complete unit"),
    ("a look that failed", (NULL, E, WITH_R2, REGRESSION), "every complete unit"),
)


def _characteristics(final: Sequence[Unit]) -> Json:
    stratum = {s.id: s.stratum for s in starts()}

    def units(listed: Sequence[Unit]) -> Json:
        return {x: {a: n for a in dict.fromkeys(a for u in listed for a in u.arms)
                    if (n := sum(a in u.arms and stratum[u.start] == x for u in listed))}
                for x in (NULL, E, WITH_R2, REGRESSION)}
    return {
        "units by stratum and arm": {VALIDATION: units(validation_units()), FINAL: units(final)},
        "units with an R2 component": "divided into B and O after the screen",
        "rows": [{"characteristic": name, "strata": list(where), "denominator": of}
                 for name, where, of in CHARACTERISTICS],
        "open loop": {"characteristic": "a structural event",
                      "denominator": "for each arm every unit whose model was not refused",
                      "units": {name: {a: len(GENERATED[name].models) * GENERATED[name].streams
                                       for a in GENERATED[name].arms}
                                for name in (VALIDATION, FINAL)}}}


def settings() -> SolverSettings:
    """The pinned solver settings of every policy of a run on validation or final data."""
    return SolverSettings(sha256((ROOT / "julia" / "Manifest.toml").read_bytes()))


def true_bytes(domain: str = WEDGE) -> bytes:
    """The committed true document of a domain with its values, for arm T and for no learner."""
    return TRUE_MODEL[domain].read_bytes()


PAIRINGS = (
    "the arms of a unit share its learning, explorer, evaluation and held-out seeds",
    "the contrast arms P-nx and S1-nx share the learning, evaluation and held-out seeds of their "
    "unit; they make no exploration episode",
    "the historical order at its four factors shares the seeds of its validation unit",
    "on a stream of the screen the true document and the start are fitted on the same evidence and "
    "evaluated on the same seeds",
    "the sampler streams of a generated model share its document and its values",
    "the arms of the open loop see the same episodes of a sampler stream",
)


def manifest() -> Json:
    """The benchmark before validation: every entry of 15.6. Nothing in it was measured by a run."""
    units, r2 = final_units(), [s.id for s in starts() if s.stratum == WITH_R2]
    return {
        "format": FORMAT,
        "populations": _populations(),
        "draw of the doubles": _doubles_drawn(),
        "witnesses": _witnesses(),
        "strata before the screen": strata(),
        "screen": {
            "streams": VALIDATION_STREAMS, "episodes": len(COLLECTED),
            "evaluation episodes": len(SCREENED), "repairs at most": SCREEN_REPAIRS,
            "gate": "the start's own derived gate, uniform exploration",
            "search": "exhaustive over the sequences of at most two repairs of the forms F1 and F2 "
                      "that the table of 6.2 admits; the order in which stage F chooses is not "
                      "asked",
            "classes": "on the pooled evidence of the five streams, for the 18 singles and doubles "
                       "with an R2 component",
            "gap": "on a stream, the mean return of the true document less that of the start's "
                   "structure, both fitted on the stream's evidence",
            "planning-relevant": f"the mean of the five gaps is at least {RELEVANT_GAP}"},
        "after the screen": {"strata": {x: None for x in r2}, "gaps": {
            s.id: None for s in starts()}, "planning-relevant": None,
            "streams of a planning-relevant start": None},
        "contrast without exploration": _contrast(units),
        "what a run is computed with": {
            "budget": BUDGET, "budget rule": "the executive's step budget; an episode that ends "
                                             "without the goal is charged for the steps left of it "
                                             "(decision 11)",
            "true values": {v.name: str(v.value) for v in true_values(true_bytes()).parameters},
            "solver settings": settings().canonical(), "settings sha256": settings().digest()},
        "units": {VALIDATION: {"rows": [u.to_json() for u in validation_units()],
                               "count": len(validation_units())}, FINAL: _final_units(units)},
        "seeds": _seeds(),
        "held-out": {
            "episodes": len(HELD_OUT), "sets": [FINAL],
            "procedure": "explorer episodes on the backend, uniform over what the derived gate of "
                         "the true document offers (tests.t15_data.explore)",
            "explorer": f"the seed of the episode plus {EXPLORATION_OFFSET}"},
        "final B": _final_b(),
        "operating characteristics": _characteristics(units),
        "intentional pairings": list(PAIRINGS),
        "refitting": {
            "rule": "at every scheduled look each arm of a unit refits on the same number of its "
                    "own episodes, and at the horizon on all of them",
            "scheduled looks": list(SCHEDULED), "horizon": HORIZON, "grid": list(GRID),
            "looks after an event": "they give an adaptive arm deployments that P does not have; "
                                    "their number is reported per arm and unit, and an interim "
                                    "return they affect is labelled",
            "arms without a look": ["START", "T"]}}


# ── 8. the command ──────────────────────────────────────────────────────────────────────────
def manifest_bytes() -> bytes:
    """Canonical JSON and a line end."""
    return canonical(manifest()) + b"\n"


def write_once(path: Path, data: bytes) -> None:
    """Write a file, or leave the one that already has these bytes. Another content is refused."""
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path} is there with other bytes")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t15_data")
    parser.add_argument("--protocol", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=PROTOCOL, metavar="DIR")
    path = parser.parse_args(argv).out / "benchmark.json"
    data = manifest_bytes()
    write_once(path, data)
    print(f"{sha256(data)}  {path}")


if __name__ == "__main__":
    main()
