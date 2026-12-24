"""Phase T15: the verifier of a run (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 14 and subtask S7b. `verify`
reads the raw files of a run and says whether they hold together and whether the metrics and the
results beside them are what they give. It shares no code with the evaluator (`tests.t15_eval`), the
statistics (`tests.t15_stats`), the structure view, the fitter or a learner, and reads no verdict of
one: of the package it uses the loader, the grounding and the slow reference evaluator, which are
the meaning of a document. What it computes, it computes another way where there is one:

    returns       backwards, step by step, the idle steps included
    equivalence   the parameters of the deployed document are solved for from the true model's
                  numbers, and the document is then evaluated at the solution
    structure     minimal difference sets on bit masks
    prediction    exponents counted record by record; Beta functions by products
    statistics    floating point on whole numbers, with the resamples of the registered stream; a
                  statistic within a rounding error of the observed one is compared in fractions
    provenance    the digests of every record, body and text, and the chain of the receipts; every
                  policy one of the pinned solver

A run whose policies are those of the tests is a fixture. It is verified as one when the caller says
so (`fixture=True`), never on validation or final data. The report gives the verdicts of the gate for
final-evaluation data alone. What a run says of its own set, strata, counts and selection is checked against the
benchmark manifest from subtask S8 on, not here.

    python -B -m tests.t15_integrity FOLDER [--fixture]
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import gzip
import hashlib
import itertools
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

from pomdp.generation import accept
from pomdp.ground import GroundAction, Grounding, State
from pomdp.patch import LOAD_STAMP
from pomdp.reference import ReferenceModel
from shared.skill_ir import WILDCARD, Bernoulli

Json = Dict[str, Any]
MANIFEST = "manifest.json"
RAW = ("protocol.json", "texts.jsonl", "records.jsonl", "unit_arms.jsonl", "deployments.jsonl",
       "held_out.jsonl", "open_loop.jsonl")
EVALUATED = ("metrics.jsonl", "held_out_metrics.jsonl", "results.json")
GRID = (10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640)
RESAMPLES = 9_999
NEAR = 1e-9
#: The arms that never learn. Every other one takes its looks and runs its episodes.
STATIC = ("START", "T")
#: The policy kind of the pinned solver, and the sets a fixture can be of (decision 8).
BOUND_POLICY = "julia-bound"
FIXTURES = ("development", "synthetic")
#: The gate is judged on final-evaluation data: the report on any other set has no verdict of it.
JUDGED = "final"


class IntegrityError(AssertionError):
    """What a run states and what its files give do not agree."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise IntegrityError(message)


@contextlib.contextmanager
def well_formed() -> Iterator[None]:
    """A file without the form it should have is refused like one with another content."""
    try:
        yield
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:
        raise IntegrityError(f"a file does not have its form: {e!r}") from e


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ── files ───────────────────────────────────────────────────────────────────────────────────
def stored(folder: Path, name: str) -> Path:
    packed = folder / f"{name}.gz"
    return packed if packed.exists() else folder / name


def seal(folder: Path, names: Sequence[str]) -> None:
    """Write the manifest of the named files. A manifest that is there keeps its entries."""
    path = folder / MANIFEST
    files = json.loads(path.read_bytes())["files"] if path.exists() else {}
    files.update({p.name: sha(p.read_bytes()) for p in (stored(folder, n) for n in names)})
    path.write_bytes(canonical({"files": files}) + b"\n")


def check_files(folder: Path) -> None:
    files = json.loads((folder / MANIFEST).read_bytes())["files"]
    found = {p.name for p in folder.iterdir() if p.is_file()} - {MANIFEST}
    require(found == set(files), f"the folder and its manifest differ in "
                                 f"{sorted(found ^ set(files))}")
    for name, digest in sorted(files.items()):
        require(sha((folder / name).read_bytes()) == digest, f"{name} is not the file of the "
                                                             f"manifest")


def rows_of(folder: Path, name: str) -> List[Any]:
    path = stored(folder, name)
    data = path.read_bytes()
    lines = (gzip.decompress(data) if path.suffix == ".gz" else data).split(b"\n")
    require(lines.pop() == b"", f"{name} ends in the middle of a line")
    return [json.loads(line) for line in lines]


# ── the meaning of a document ───────────────────────────────────────────────────────────────
def stand_ins(count: int) -> List[Fraction]:
    """1/3, 1/5, 1/7, 1/11, ...: no two are equal or sum to 1."""
    primes: List[int] = []
    n = 3
    while len(primes) < count:
        if all(n % p for p in primes):
            primes.append(n)
        n += 2
    return [Fraction(1, p) for p in primes]


class Model:
    """A document at given values of its parameters, or at stand-ins."""

    def __init__(self, document: Mapping[str, Any],
                 values: Optional[Mapping[str, Fraction]] = None) -> None:
        self.document = document
        domain, self.problem = accept(document, LOAD_STAMP)
        names = sorted(p.name for p in domain.parameters)
        self.priors = {p.name: (Fraction(p.prior.a), Fraction(p.prior.b))
                       for p in domain.parameters}
        self.values = dict(zip(names, stand_ins(len(names)))) if values is None else dict(values)
        self.domain = dataclasses.replace(domain, parameters=tuple(
            dataclasses.replace(p, value=self.values[p.name]) for p in domain.parameters))
        self.g = Grounding(self.domain, self.problem)
        self.m = ReferenceModel(self.g)
        self.actions = {a.name: a for a in self.g.actions}
        self.told: Dict[str, Optional[List[Tuple[str, bool]]]] = {}

    def reachable(self) -> Tuple[State, ...]:
        seen = {s for s, _ in self.g.initial_support()}
        waiting = list(seen)
        while waiting:
            state = waiting.pop()
            for action in self.g.actions:
                for post, _ in self.m.step(state, action):
                    if post not in seen:
                        seen.add(post)
                        waiting.append(post)
        return tuple(sorted(seen, key=sorted))

    def allowed(self, state: State, call: str) -> Optional[GroundAction]:
        action = self.actions.get(call)
        return action if action is not None and self.m.applicable(state, action) else None

    def outcome(self, state: State, action: GroundAction
                ) -> Tuple[Optional[str], List[State]]:
        """The parameter of the outcome with the two states it chooses between, the first at its
        value; or None with the one state there is."""
        skill = self.g.skill_of(action)
        if skill.outcome_cases:
            chosen = self.m.first_case(state, skill.outcome_cases,
                                       self.g.binding(action)).distribution
            if isinstance(chosen, Bernoulli):
                assert isinstance(chosen.p, str)
                pair = [self.m.apply(state, action, label)
                        for label in (chosen.then_label, chosen.else_label)]
                return (chosen.p, pair) if pair[0] != pair[1] else (None, pair[:1])
            return None, [self.m.apply(state, action, chosen.label)]
        (label, _), = self.m.outcomes(state, action)
        return None, [self.m.apply(state, action, label)]

    def symbol(self, action: GroundAction, post: State, channel: int
               ) -> Tuple[Optional[str], List[str]]:
        """The same for a channel of the observation."""
        declared = self.m.channels[channel]
        for listed in self.g.skill_of(action).observation_cases:
            if listed.channel == declared.name:
                chosen = self.m.first_case(post, listed.cases,
                                           self.g.binding(action)).distribution
                if isinstance(chosen, Bernoulli):
                    assert isinstance(chosen.p, str)
                    if chosen.then_label != chosen.else_label:
                        return chosen.p, [chosen.then_label, chosen.else_label]
                    return None, [chosen.then_label]
                return None, [chosen.label]
        return None, [declared.default]


def all_calls(model: Model) -> Tuple[str, ...]:
    """Every ground call that is well typed, the statically impossible ones included."""
    domain, problem = model.domain, model.problem
    typed = collections.defaultdict(list)
    for o in tuple(domain.constants) + tuple(problem.objects):
        typed[o.type].append(o.name)
    out = []
    for s in domain.skills:
        for given in itertools.product(*(typed[t] for t in s.parameter_types)):
            out.append(f"{s.name}({','.join(given)})")
    return tuple(out)


def equal_in_meaning(true: Model, other: Model, states: Sequence[State], calls: Sequence[str]
                     ) -> Optional[Set[str]]:
    """The parameters of `other` that are used, when the two documents are equal in meaning: the
    same applicability and, with one parameter of `other` for one of the true document, the same
    initial, transition and observation probabilities on `states`. None when they are not."""
    found: Dict[str, Fraction] = {}

    def says(name: str, value: Fraction) -> bool:
        return found.setdefault(name, value) == value
    prior = {(str(h.literal.name), tuple(h.literal.args)): true.g.probability(h.p)
             for h in true.problem.hidden_prior}
    for h in other.problem.hidden_prior:
        assert isinstance(h.p, str)
        if not says(h.p, prior[str(h.literal.name), tuple(h.literal.args)]):
            return None
    for state in states:
        for call in calls:
            mine, theirs = true.allowed(state, call), other.allowed(state, call)
            if (mine is None) != (theirs is None):
                return None
            if mine is None or theirs is None or true.g.is_goal(state):
                continue
            after: Dict[State, Fraction] = collections.defaultdict(Fraction)
            for label, p in true.m.outcomes(state, mine):
                after[true.m.apply(state, mine, label)] += p
            name, posts = other.outcome(state, theirs)
            if set(posts) != set(after) or (name is not None
                                            and not says(name, after[posts[0]])):
                return None
            for post in posts:
                for channel, options in enumerate(true.m.symbols(mine, post)):
                    seen: Dict[str, Fraction] = collections.defaultdict(Fraction)
                    for symbol, p in options:
                        seen[symbol] += p
                    name, symbols = other.symbol(theirs, post, channel)
                    if set(symbols) != set(seen) or (name is not None
                                                     and not says(name, seen[symbols[0]])):
                        return None
    base = {v: n for n, v in true.values.items()}
    owners = [base.get(v, base.get(1 - v)) for v in found.values()]
    if None in owners or len(set(owners)) != len(owners):
        return None                               # two parameters where the true model has one
    solved = Model(other.document, {n: found.get(n, Fraction(1, 2)) for n in other.values})
    for state in states:
        if not true.g.is_goal(state):
            for call in calls:
                a, b = true.allowed(state, call), solved.allowed(state, call)
                if a is not None and b is not None:
                    require(dict(true.m.step(state, a)) == dict(solved.m.step(state, b)),
                            f"the solution for {call} does not give the true probabilities")
    return set(found)


def structure(model: Model, states: Sequence[State], calls: Sequence[str]
              ) -> FrozenSet[Tuple[str, str, Any]]:
    """The edges (call, target, literal) of ADR T11, decision 1."""
    literals = sorted({x for s in states for x in s})
    index = {x: i for i, x in enumerate(literals)}
    masks = [sum(1 << index[x] for x in s) for s in states]
    fluent = sorted({x for d in model.domain.predicates if d.fluent for x in
                     model.g.all_groundings(str(d.name), (WILDCARD,) * len(d.param_types))})
    out = set()
    for call in calls:
        targets: Dict[Any, List[Any]] = collections.defaultdict(list)
        action = model.actions.get(call)
        for state in states:
            allowed = model.allowed(state, call)
            targets["applicable"].append(allowed is not None)
            change: Dict[Any, Fraction] = collections.defaultdict(Fraction)
            if allowed is not None:
                for label, p in model.m.outcomes(state, allowed):
                    for x in state ^ model.m.apply(state, allowed, label):
                        change[x] += p
            for x in fluent:
                targets[x].append(change.get(x, Fraction(0)))
            for i, c in enumerate(model.m.channels):
                seen: Dict[str, Fraction] = collections.defaultdict(Fraction)
                if action is not None:
                    for symbol, p in model.m.symbols(action, state)[i]:
                        seen[symbol] += p
                targets["obs:" + c.name].append(frozenset((s, p) for s, p in seen.items() if p))
        for target, values in targets.items():
            apart = {masks[i] ^ masks[j] for i in range(len(states)) for j in range(i)
                     if values[i] != values[j]}
            least = [d for d in apart if not any(e != d and e & d == e for e in apart)]
            joined = 0
            for d in least:
                joined |= d
            out |= {(call, str(target), literals[i]) for i in range(len(literals))
                    if joined >> i & 1}
    return frozenset(out)


# ── records ─────────────────────────────────────────────────────────────────────────────────
def state_of(data: Iterable[Sequence[Any]]) -> State:
    return frozenset((name, tuple(args)) for name, args in data)


def trials(model: Model, record: Sequence[Any]) -> Optional[List[Tuple[str, bool]]]:
    """The parameters a record tells of, each with the side that was seen; None for a record the
    document makes impossible. Kept for each record: a run repeats few of them many times."""
    key = json.dumps(record)
    if key not in model.told:
        model.told[key] = _trials(model, record)
    return model.told[key]


def _trials(model: Model, record: Sequence[Any]) -> Optional[List[Tuple[str, bool]]]:
    if record[0] == "initial":
        state, out = set(state_of(record[1])), []
        for h in model.problem.hidden_prior:
            literal = (str(h.literal.name), tuple(h.literal.args))
            assert isinstance(h.p, str)
            out.append((h.p, literal in state))
            state.discard(literal)
        return out if state == set(model.g.init_fluents) else None
    pre, call, post, symbols = state_of(record[1]), record[2], state_of(record[3]), record[4]
    action = model.allowed(pre, call)
    if action is None or model.g.is_goal(pre):
        return None
    out = []
    name, posts = model.outcome(pre, action)
    if post not in posts:
        return None
    if name is not None:
        out.append((name, post == posts[0]))
    for channel, symbol in enumerate(symbols):
        name, options = model.symbol(action, post, channel)
        if symbol not in options:
            return None
        if name is not None:
            out.append((name, symbol == options[0]))
    return out


def tally(model: Model, records: Iterable[Tuple[Sequence[Any], int]]
          ) -> Tuple[Dict[str, List[int]], int]:
    counts: Dict[str, List[int]] = {n: [0, 0] for n in model.priors}
    impossible = 0
    for record, n in records:
        found = trials(model, record)
        if found is None:
            impossible += n
        for name, side in found or ():
            counts[name][0 if side else 1] += n
    return counts, impossible


def rising(base: Fraction, count: int) -> Fraction:
    """base·(base + 1)···(base + count - 1), multiplied in halves."""
    if count < 8:
        return math.prod((base + i for i in range(count)), start=Fraction(1))
    half = count // 2
    return rising(base, half) * rising(base + half, count - half)


def predictive(priors: Mapping[str, Tuple[Fraction, Fraction]],
               learned: Mapping[str, Sequence[int]], held: Mapping[str, Sequence[int]]
               ) -> Fraction:
    p = Fraction(1)
    for name, (u, v) in held.items():
        a, b = (x + n for x, n in zip(priors[name], learned[name]))
        p *= rising(a, u) * rising(b, v) / rising(a + b, u + v)
    return p


# ── returns ─────────────────────────────────────────────────────────────────────────────────
class Reward:
    """The reward rule, on the text of the attempts of an episode."""

    def __init__(self, model: Model, budget: int) -> None:
        r = model.problem.rewards
        self.step, self.goal, self.extra = r.step, r.goal, dict(r.skills)
        self.discount, self.budget = model.problem.discount, budget
        self.skills = sorted(str(s.name) for s in model.domain.skills)
        self._seen: Dict[str, Fraction] = {}

    def __call__(self, text: str) -> Fraction:
        if text not in self._seen:
            require(re.fullmatch(r"([A-Za-z]\*?)*", text) is not None, f"not a trace: {text!r}")
            attempts = re.findall(r"([A-Za-z])(\*?)", text)
            require(len(attempts) <= self.budget and all(
                ord(c.lower()) - 97 < len(self.skills) for c, _ in attempts)
                and "*" not in text[:-1] and not re.search(r"[A-Z]\*", text),
                f"not a trace: {text!r}")
            value = Fraction(0)
            if "*" not in text:
                for _ in range(self.budget - len(attempts)):
                    value = self.step + self.discount * value
            for letter, star in reversed(attempts):
                now = self.step
                if letter.islower():
                    now += self.extra.get(self.skills[ord(letter) - 97], 0)
                now += self.goal if star else 0
                value = now + self.discount * value
            self._seen[text] = value
        return self._seen[text]


# ── provenance ──────────────────────────────────────────────────────────────────────────────
def check_chain(rows: Sequence[Json], texts: Mapping[str, Any], who: str) -> None:
    """The receipts of a unit under one arm, from the first, with every digest computed again."""
    root, previous, parent = sha(b""), None, None
    for i, row in enumerate(rows, 1):
        receipt, record, bodies = row["receipt"], dict(row["record"]), row["bodies"]
        for part in ("document", "lineage"):
            record[part] = texts[record[part]]
        where = f"{who}, deployment {i}"
        digest = sha(canonical(record))
        require(receipt["sequence"] == i and receipt["previous_receipt"] == previous
                and receipt["previous_root"] == root, f"{where}: the receipt does not follow")
        require(receipt["deployment"] == digest, f"{where}: the record is not the one received")
        require(record["parent"] == parent, f"{where}: the record names another parent")
        require(all(isinstance(b, dict) for b in bodies[:-1]) and all(
            isinstance(b, dict) or i > 1 for b in bodies), f"{where}: an event given by its "
                                                           f"digest")
        named = [sha(canonical(b)) if isinstance(b, dict) else b for b in bodies]
        require(named == receipt["events"], f"{where}: other events than the receipt's")
        for d in named:
            root = hashlib.sha256(bytes.fromhex(root) + bytes.fromhex(d)).hexdigest()
        require(receipt["root"] == root == record["log_root"], f"{where}: another root")
        previous, parent = sha(canonical(receipt)), digest


# ── the statistical procedure ───────────────────────────────────────────────────────────────
Item = Tuple[str, str, str, str, bool, Fraction, str, int, bool]
#: item: first arm, second arm, value, strata, planning-relevant only, null value, direction,
#: discordant units needed, live (decision 14.3).
ITEMS: Dict[str, Item] = {
    "4": ("S1", "P", "return", "E", True, Fraction(0), "upper", 0, False),
    "5": ("S1", "S0", "return", "EB", False, Fraction(-1, 20), "upper", 0, False),
    "6": ("S1", "START", "return", "EBO", False, Fraction(0), "upper", 0, False),
    "7": ("S1", "S0", "recovered", "E", False, Fraction(-1, 10), "upper", 10, False),
    "8": ("S1", "S0", "incorrect", "EBO", False, Fraction(0), "lower", 10, False),
    "9": ("S1", "P", "better", "EBO", False, Fraction(0), "upper", 0, False),
    "11a": ("H1", "S1h", "return", "EBO", False, Fraction(0), "two-sided", 0, True),
    "11b": ("H1", "S1h", "time", "E", False, Fraction(0), "two-sided", 0, True),
    "12": ("S1", "P", "return", "B", True, Fraction(0), "upper", 0, False),
}
FAMILY = ("5", "7", "8", "9", "11a", "11b", "12")
DESIGNS = {s: (30, 40) if s > 21 else (40,) for s in range(17, 31)}    # 13.6: starts and units
FEW_PAIRS = "a start has fewer than two complete pairs"
USUAL = "unadjusted 95 percent interval"
WIDE = ("Bonferroni interval at level 1 - 0.05/7, simultaneous over the seven endpoints; it need "
        "not agree with the Holm decision")


def registered_stream(item: str) -> Tuple[np.random.Generator, int]:
    seed = hashlib.sha256(f"t15|analysis|item={item}|use=resample-{RESAMPLES}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(seed[:16], "big"))), RESAMPLES


@dataclasses.dataclass(frozen=True)
class Tested:
    """An endpoint computed again: why it is not evaluable, or None; p, and the one-sided p of each
    side of the test; the ends of the interval at 0.05 and at 0.05/7."""
    refused: Optional[str]
    estimate: Optional[Fraction] = None
    t: float = 0.0
    p: Fraction = Fraction(1)
    sides: Tuple[Tuple[str, Fraction], ...] = ()
    ends: Tuple[float, float] = (0.0, 0.0)
    wide: Tuple[float, float] = (0.0, 0.0)


def signed_square(shift: Fraction, spread: Fraction) -> Union[Fraction, float]:
    """The square of shift / sqrt(spread) with its sign; without a spread, 0 or infinite."""
    if spread == 0 or shift == 0:
        return Fraction(0) if shift == 0 else math.copysign(math.inf, shift)
    return shift * abs(shift) / spread


def spread_of(values: Sequence[int]) -> Fraction:
    """The variance of the mean of a start: s^2 / n."""
    n = len(values)
    return Fraction(n * sum(x * x for x in values) - sum(values) ** 2, n * n * (n - 1))


def tested(starts: Sequence[Sequence[Fraction]], item: str, incomplete: int,
           rng: np.random.Generator, count: int) -> Tested:
    _, _, _, _, _, null, direction, discordant, live = ITEMS[item]
    values = [[round(x * 10 ** 9) for x in s] for s in starts]
    pairs = sum(map(len, values))
    if not values or min(map(len, values)) < 2:
        return Tested(FEW_PAIRS)
    if sum(x != 0 for s in values for x in s) < discordant:
        return Tested("fewer than 10 discordant units")
    if live and 20 * incomplete > pairs + incomplete:
        return Tested("more than 5 percent of the units are incomplete")
    if all(len(set(s)) == 1 for s in values):
        return Tested("the variance is zero")
    # the shift of a resample is a whole number of 1 / (whole * 10^9): its sign is exact
    whole, spreads, equal = math.lcm(*map(len, values)), [], np.ones(count, bool)
    require(8 * whole * sum(abs(x) for s in values for x in s) < 2 ** 63, "values out of range")
    shift, picks = np.zeros(count, np.int64), []
    for s in values:
        n, plain = len(s), np.array(s, np.int64)
        picks.append(rng.integers(0, n, size=(count, n), dtype=np.uint16))
        drawn = plain[picks[-1]]
        shift += (drawn.sum(axis=1) - sum(s)) * (whole // n)
        # from the least value of each resample: a common offset would cost the digits of a spread
        spreads.append(((drawn - drawn.min(axis=1, keepdims=True)) / 10 ** 9).var(axis=1, ddof=1)
                       / n)
        equal &= drawn.max(axis=1) == drawn.min(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        star = np.where(equal, np.where(shift == 0, 0.0, np.copysign(math.inf, shift)),
                        shift / whole / 10 ** 9 / np.sqrt(np.sum(spreads, axis=0)))
    total = sum((Fraction(sum(s), len(s)) for s in values), Fraction(0))
    estimate = total / len(values) / 10 ** 9
    spread = sum(map(spread_of, values), Fraction(0))
    away = total - null * len(values) * 10 ** 9
    t, root = float(away) / math.sqrt(spread), math.sqrt(spread) / len(values) / 10 ** 9
    observed = signed_square(away, spread)
    above, below = star > t, star < t
    for j in np.flatnonzero(np.abs(star - t) <= NEAR * max(1.0, abs(t))):
        again = signed_square(Fraction(int(shift[j]), whole), sum((spread_of(
            [s[i] for i in map(int, p[j])]) for s, p in zip(values, picks)), Fraction(0)))
        above[j], below[j] = again > observed, again < observed
    star.sort()

    def share(low: bool) -> Fraction:
        return Fraction(1 + count - int((above if low else below).sum()), count + 1)
    sides = tuple((name, share(name == "lower"))
                  for name in (("upper", "lower") if direction == "two-sided" else (direction,)))
    p = min(s[1] for s in sides)
    p = min(Fraction(1), 2 * p) if direction == "two-sided" else p

    def ends(level: Fraction) -> Tuple[float, float]:
        rank = math.floor(level / 2 * (count + 1))
        return (float(null) + root * (t - float(star[count - rank])),
                float(null) + root * (t - float(star[rank - 1])))
    usual = ends(Fraction(1, 20))
    unbounded = item not in FAMILY and usual[0] == -math.inf
    return Tested("the quantile of the test is infinite" if unbounded else None, estimate, t,
                  p, () if unbounded else sides, usual,
                  ends(Fraction(1, 140)) if item in FAMILY else usual)


def of_a_share(k: int, n: int, ends: Sequence[float]) -> bool:
    """Whether these are the ends of the exact 95 percent interval of k in n: at each end what was
    seen, or more of it, has probability 0.025."""
    def at_least(j: int, p: float) -> float:
        return math.fsum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(j, n + 1))
    low, high = ends
    return (low == 0.0 if k == 0 else math.isclose(at_least(k, low), 0.025, abs_tol=NEAR)) and (
        high == 1.0 if k == n else math.isclose(1 - at_least(k + 1, high), 0.025, abs_tol=NEAR))


def same_ends(stated: Sequence[Optional[float]], found: Sequence[float]) -> bool:
    """An unbounded end is stated as null."""
    return len(stated) == 2 and all(math.isinf(b) if a is None else math.isclose(
        a, b, rel_tol=1e-6, abs_tol=NEAR) for a, b in zip(stated, found))


# ── a run ───────────────────────────────────────────────────────────────────────────────────
class Verifier:
    """Reads a folder once; every `check_` raises `IntegrityError` or passes."""

    def __init__(self, folder: Path, stream: Any = registered_stream, fixture: bool = False
                 ) -> None:
        self.folder, self.stream, self.fixture = folder, stream, fixture
        check_files(folder)
        raw = {name: rows_of(folder, name) for name in RAW}
        self.protocol, = raw["protocol.json"]
        require(not fixture or self.protocol["set"] in FIXTURES,
                f"a run on {self.protocol['set']!r} data is not a fixture")
        self.records, self.open_loop = raw["records.jsonl"], raw["open_loop.jsonl"]
        self.texts = {r["digest"]: r["text"] for r in raw["texts.jsonl"]}
        self.rows = {(r["unit"], r["arm"]): r for r in raw["unit_arms.jsonl"]}
        self.held = {r["unit"]: [(self.records[i], n) for i, n in r["records"]]
                     for r in raw["held_out.jsonl"]}
        self.chains: Dict[Tuple[int, str], List[Json]] = collections.defaultdict(list)
        for d in raw["deployments.jsonl"]:
            self.chains[d["unit"], d["arm"]].append(d)
        self.units = {u["unit"]: u for u in self.protocol["units"]}
        require(len(self.rows) == len(raw["unit_arms.jsonl"])
                and len(self.units) == len(self.protocol["units"]), "a unit is there twice")
        self.true = Model(self.texts[self.protocol["true"]])
        self.states = self.true.reachable()
        self.calls = all_calls(self.true)
        self.horizon = self.protocol["looks"][-1]
        self.reward = Reward(self.true, self.protocol["budget"])
        self._models: Dict[str, Model] = {}
        self._edges: Dict[str, FrozenSet[Any]] = {}
        self._used: Dict[str, Optional[Set[str]]] = {}

    def model(self, digest: str) -> Model:
        if digest not in self._models:
            self._models[digest] = Model(self.texts[digest])
        return self._models[digest]

    def edges(self, digest: str) -> FrozenSet[Any]:
        if digest not in self._edges:
            self._edges[digest] = structure(self.model(digest), self.states, self.calls)
        return self._edges[digest]

    def used(self, digest: str) -> Optional[Set[str]]:
        if digest not in self._used:
            self._used[digest] = equal_in_meaning(self.true, self.model(digest), self.states,
                                                  self.calls)
        return self._used[digest]

    def looks(self, row: Json) -> List[Json]:
        """The looks of an arm; for one that never learns, the start at the scheduled ones."""
        return row["looks"] or [{"end": e, "sequence": 1, "failed": None}
                                for e in self.protocol["looks"]]

    def document(self, row: Json, sequence: int) -> str:
        digest: str = self.chains[row["unit"], row["arm"]][sequence - 1]["record"]["document"]
        return digest

    # the raw files hold together
    def check_texts(self) -> None:
        for digest, text in self.texts.items():
            require(sha(canonical(text)) == digest, f"the text {digest} is another one")

    def check_coverage(self) -> None:
        """Every registered unit and arm once; a complete one has its looks, its episodes and its
        evaluations with the registered seeds."""
        due = {(u["unit"], a) for u in self.units.values() for a in u["arms"]}
        require(set(self.rows) == due, f"units or arms differ from the protocol: "
                                       f"{sorted(set(self.rows) ^ due)[:5]}")
        scheduled = {int(e): n for e, n in self.protocol["evaluation"].items()}
        for (unit, arm), row in self.rows.items():
            who, ends = f"unit {unit}, {arm}", [k["end"] for k in row["looks"]]
            require(ends == sorted(set(ends)) and set(ends) <= set(GRID), f"{who}: looks {ends}")
            require(all(type(n) is int and n > 0 for *_, n in row["episodes"] + row["evidence"]),
                    f"{who}: a count that is not positive")
            if not row["complete"]:
                continue
            learns = arm not in STATIC
            require(set(self.protocol["looks"] if learns else ()) <= set(ends)
                    and (learns or not ends), f"{who}: a scheduled look is missing, or one is taken "
                                              f"by an arm that never learns")
            episodes = sum(n for *_, n in row["episodes"])
            require(episodes == (self.horizon if learns else 0), f"{who}: {episodes} episodes")
            starts = sum(n for i, n in row["evidence"] if self.records[i][0] == "initial")
            require(starts <= episodes and (row["fault_affected"] or starts == episodes),
                    f"{who}: {starts} records of a start in {episodes} episodes")
            got = {e["end"]: e for e in row["evaluations"]}
            require(len(got) == len(row["evaluations"]) and {
                e: len(x["traces"]) for e, x in got.items()} == scheduled,
                f"{who}: other evaluation episodes than registered")
            for k, end in enumerate(sorted(scheduled)):
                require(got[end]["first"] == (1_000 if end == self.horizon else 100 * k),
                        f"{who}: the evaluation at {end} has other seeds")
        held = {u for u in self.units if {"S1", "P"} <= set(self.units[u]["arms"])}
        require(set(self.held) == held, "a held-out set is missing or too many")
        for unit, records in self.held.items():
            n = sum(n for r, n in records if r[0] == "initial")
            require(n == self.protocol["held_out"], f"unit {unit}: {n} held-out episodes")
        require(len(self.open_loop) == self.protocol["open_loop"] == len(
            {(r["model"], r["stream"]) for r in self.open_loop}), "the open-loop units differ")

    def check_deployments(self) -> None:
        """The chain of every unit and arm; each look published one deployment or none; the start
        deployed the start; the last values are the posterior means of the evidence."""
        for (unit, arm), row in self.rows.items():
            who, chain = f"unit {unit}, {arm}", self.chains.get((unit, arm), [])
            check_chain(chain, self.texts, who)
            for d in chain:
                kind = d["record"]["policy_kind"]
                require(self.fixture or kind == BOUND_POLICY, f"{who}: a policy of the kind "
                                                              f"{kind!r}, not {BOUND_POLICY!r}")
            sequence = 1
            for k in row["looks"]:
                sequence += k["failed"] is None
                require(k["sequence"] == sequence, f"{who}: the look at {k['end']} names the "
                                                   f"deployment {k['sequence']}")
            require(len(chain) == sequence or not row["complete"], f"{who}: {len(chain)} "
                                                                   f"deployments")
            if not chain:
                continue
            start = self.protocol["starts"][self.units[unit]["start"]]["document"]
            first = self.protocol["true"] if arm == "T" else start
            require(chain[0]["record"]["document"] == first, f"{who}: another start")
            last = row["looks"][-1] if row["looks"] else None
            if last is not None and last["failed"] is None and last["end"] == self.horizon:
                record = chain[-1]["record"]
                model = self.model(record["document"])
                counts, _ = tally(model, ((self.records[i], n) for i, n in row["evidence"]))
                for p in record["values"]["parameters"]:
                    (a, b), (u, v) = model.priors[p["name"]], counts[p["name"]]
                    require(Fraction(p["value"]) == (a + u) / (a + b + u + v),
                            f"{who}: {p['name']} is not the posterior mean of the evidence")

    def in_force(self) -> Tuple[int, int]:
        """Item 10: the episodes, and those that did not run under the deployment in force."""
        total = bad = 0
        for key, row in self.rows.items():
            chain = {d["receipt"]["sequence"]: d["record"] for d in self.chains[key]}
            begins = {0: 1, **{k["end"]: k["sequence"] for k in row["looks"]}}
            seen, position = [], 0
            for sequence, tables, policy, n in row["episodes"]:
                seen += [(position + i, sequence, tables, policy, 1) for i in range(n)]
                position += n
            seen += [(e["end"], e["sequence"], e["tables"], e["policy"], len(e["traces"]))
                     for e in row["evaluations"]]
            for at, sequence, tables, policy, n in seen:
                record = chain.get(sequence)
                now = begins[max(b for b in begins if b <= at)]
                total += n
                if record is None or now != sequence or (
                        record["tables_sha256"], record["policy_sha256"]) != (tables, policy):
                    bad += n
        return total, bad

    # the metrics
    def measured(self) -> Dict[Tuple[int, str], Json]:
        """What the raw files say of every unit and arm."""
        out = {}
        for key, row in self.rows.items():
            start = self.protocol["starts"][self.units[key[0]]["start"]]["document"]
            true, before = self.edges(self.protocol["true"]), self.edges(start)
            looks = []
            returned = {e["end"]: sum(map(self.reward, e["traces"])) / Fraction(len(e["traces"]))
                        for e in row["evaluations"]}
            for k in self.looks(row):
                digest = self.document(row, k["sequence"])
                edges, used = self.edges(digest), self.used(digest)
                missing = len(true - edges) + len(edges - true)
                looks.append({
                    "end": k["end"], "recovered": used is not None,
                    "incorrect": len(edges - true), "introduced": len(edges - true - before),
                    "distance": missing, "progress": used is None and missing < (
                        len(true - before) + len(before - true)),
                    "extra": None if used is None else len(self.model(digest).priors) - len(used),
                    "return": returned.get(k["end"])})
            right = [k["end"] for k in looks if k["recovered"]]
            out[key] = {
                "looks": looks, "return": returned.get(self.horizon),
                "recovered": looks[-1]["recovered"], "first": right[0] if right else None,
                "time": min(right + [looks[-1]["end"]]),
                "incorrect": any(k["incorrect"] for k in looks),
                "introduced": any(k["introduced"] for k in looks),
                "relapses": [b["end"] for a, b in zip(looks, looks[1:])
                             if a["recovered"] > b["recovered"]],
                "risk": any(k["recovered"] for k in looks[:-1]),
                "changed": any(isinstance(b, dict) and b["kind"] != "look"
                               for d in self.chains[key] for b in d["bodies"])}
            moved = any(d["record"]["document"] != self.chains[key][0]["record"]["document"]
                        for d in self.chains[key])
            require(out[key]["changed"] or not moved, f"{key}: a document changed without an "
                                                      f"event")
        return out

    def check_metrics(self, mine: Mapping[Tuple[int, str], Json]) -> None:
        stated = rows_of(self.folder, "metrics.jsonl")
        require([(r["unit"], r["arm"]) for r in stated] == list(self.rows), "other rows of metrics")
        for r in stated:
            key = (r["unit"], r["arm"])
            x, unit, row = mine[key], self.units[r["unit"]], self.rows[key]
            looks = [{**k, "return": None if k["return"] is None else Fraction(k["return"])}
                     for k in r["looks"]]
            require(looks == x["looks"], f"{key}: the measures at the looks differ")
            require({k: r[k] for k in (
                "start", "stream", "complete", "fault_affected", "changed", "recovered",
                "first_recovery", "restricted_time", "at_risk", "relapses", "ever_incorrect",
                "ever_introduced")} == {
                "start": unit["start"], "stream": unit["stream"], "complete": row["complete"],
                "fault_affected": row["fault_affected"], "changed": x["changed"],
                "recovered": x["recovered"], "first_recovery": x["first"],
                "restricted_time": x["time"], "at_risk": x["risk"], "relapses": x["relapses"],
                "ever_incorrect": x["incorrect"], "ever_introduced": x["introduced"]},
                f"{key}: the measures of the unit differ")
            require(r["horizon_return"] == (None if x["return"] is None else str(x["return"])),
                    f"{key}: another return at the horizon")
            require(r["follow_up"] == (None if x["first"] is None
                                       else x["looks"][-1]["end"] - x["first"]),
                    f"{key}: another follow-up")

    def predicted(self) -> Dict[int, Tuple[int, List[int], List[Optional[float]]]]:
        out = {}
        for unit, held in self.held.items():
            scores, lost, models = [], [], []
            for arm in ("S1", "P"):
                row = self.rows[unit, arm]
                model = self.model(self.document(row, self.looks(row)[-1]["sequence"]))
                learned, _ = tally(model, ((self.records[i], n) for i, n in row["evidence"]))
                counts, impossible = tally(model, held)
                scores.append(Fraction(0) if impossible
                              else predictive(model.priors, learned, counts))
                lost.append(impossible)
                models.append((model, learned))
            shared = [(r, n) for r, n in held if all(trials(m, r) is not None for m, _ in models)]
            size, means = sum(n for _, n in shared), []
            for model, learned in models:
                p = predictive(model.priors, learned, tally(model, shared)[0])
                means.append((math.log(p.numerator) - math.log(p.denominator)) / size
                             if size else None)
            out[unit] = (int(scores[0] > scores[1]) - int(scores[0] < scores[1]), lost, means)
        return out

    def check_predictions(self, mine: Mapping[int, Tuple[int, List[int], List[Optional[float]]]]
                          ) -> None:
        stated = {r["unit"]: r for r in rows_of(self.folder, "held_out_metrics.jsonl")}
        require(set(stated) == set(mine), "other units with a held-out comparison")
        for unit, (better, lost, means) in mine.items():
            r = stated[unit]
            require((r["better"], r["impossible"]) == (better, lost)
                    and all((x is None) == (y is None) and (x is None or y is None or math.isclose(
                        x, y, rel_tol=NEAR, abs_tol=NEAR))
                        for x, y in zip(r["log_mean"], means)),
                    f"unit {unit}: another held-out comparison")

    # the items
    def values_of(self, item: str, mine: Mapping[Tuple[int, str], Json],
                  better: Mapping[int, Tuple[int, Any, Any]]
                  ) -> Tuple[List[str], List[List[Fraction]], int]:
        first, second, name, strata, relevant, *_ = ITEMS[item]
        out: Dict[str, List[Fraction]] = {}
        incomplete = 0
        for unit in sorted(self.units):
            u = self.units[unit]
            s = self.protocol["starts"][u["start"]]
            if not s["gated"] or s["stratum"] not in strata or (relevant and not s["relevant"]) \
                    or first not in u["arms"] or second not in u["arms"]:
                continue
            mine_here = out.setdefault(u["start"], [])
            if not (self.rows[unit, first]["complete"] and self.rows[unit, second]["complete"]):
                incomplete += 1
            elif name == "better":
                mine_here.append(Fraction(better[unit][0]))
            else:
                x, y = (Fraction(mine[unit, arm][name]) for arm in (first, second))
                mine_here.append(x - y)
        starts = sorted(out)
        return starts, [out[s] for s in starts], incomplete

    def check_results(self, mine: Mapping[Tuple[int, str], Json],
                      better: Mapping[int, Tuple[int, Any, Any]]) -> None:
        results, = rows_of(self.folder, "results.json")
        items = results["items"]
        require(set(results) == {"set", "items", "recovery"}
                and results["set"] == self.protocol["set"], "other results than registered")
        require(set(items) == {"1", "2", "3", "10", *ITEMS}, "other items than registered")
        for item, arm in (("1", "S1"), ("2", "H1")):
            null = [u for u in self.units if arm in self.units[u]["arms"]
                    and self.protocol["starts"][self.units[u]["start"]]["null"]]
            lost = {u for u in null if not self.rows[u, arm]["complete"]}
            departed = {u for u in null if mine[u, arm]["changed"]}
            count = len(lost | departed)
            verdict = "not evaluable" if len(null) != 200 else "met" if count <= 4 else "missed"
            require(items[item] == {
                "units": len(null), "departures": len(departed), "incomplete": len(lost),
                "both": len(departed) + len(lost) - count, "events": count, "limit": 4,
                "departures_at_most": count, "verdict": verdict},
                f"item {item} is not what the raw files give")
        kept = [r for r in self.open_loop if not r["refused"]]
        count = sum(bool(r["changes"]) for r in kept)
        limit = 38 if len(kept) in (0, 1_000) else self.allowed(len(kept))
        whole = self.protocol["open_loop"] == 1_000 and kept
        require(items["3"] == {
            "units": len(kept), "refused": len(self.open_loop) - len(kept), "events": count,
            "limit": limit, "verdict": "not evaluable" if not whole
            else "met" if count <= limit else "missed"}, "item 3 is not what the raw files give")
        total, bad = self.in_force()
        require(items["10"] == {"episodes": total, "violations": bad,
                                "verdict": "missed" if bad else "met"},
                "item 10 is not what the raw files give")
        entered = {}
        for item in ITEMS:
            starts, values, incomplete = self.values_of(item, mine, better)
            x = items[item]
            require(set(x) - {"intervals"} == {
                "starts", "units", "incomplete", "not_evaluable", "tails", "estimate", "t", "p",
                "verdict", *(["entered_p", "threshold"] if item in FAMILY else [])},
                f"item {item}: other fields")
            require((x["starts"], x["units"], x["incomplete"]) == (
                starts, [len(v) for v in values], incomplete), f"item {item}: other units")
            found = tested(values, item, incomplete, *self.stream(item))
            design = self.protocol["selection"]
            if item == "4" and found.refused != FEW_PAIRS and not (
                    design["confirmatory"] and x["units"] == [design["units"]] * design["starts"]
                    and design["units"] in DESIGNS.get(design["starts"], ())):
                found = Tested("the sample does not have a design selected under 13.6")
            require(x["not_evaluable"] == found.refused, f"item {item}: {x['not_evaluable']!r}")
            if found.estimate is None:
                require((x["estimate"], x["t"], x["p"], x["tails"], "intervals" in x)
                        == (None, None, None, [], False), f"item {item}: no numbers")
            else:
                p = Fraction(x["p"])
                require(Fraction(x["estimate"]) == found.estimate, f"item {item}: the estimate")
                require(math.isclose(x["t"], found.t, rel_tol=1e-6, abs_tol=NEAR),
                        f"item {item}: the statistic")
                require(p == found.p, f"item {item}: the p-value {p} is not {found.p}")
                require(x["tails"] == [name for name, side in found.sides
                                       if side <= Fraction(1, 40)], f"item {item}: the sides")
                stated = x["intervals"]
                require(set(stated) == {USUAL, *([WIDE] if item in FAMILY else [])}
                        and same_ends(stated[USUAL], found.ends)
                        and same_ends(stated.get(WIDE, stated[USUAL]), found.wide),
                        f"item {item}: the interval")
            p = Fraction(1) if x["not_evaluable"] else Fraction(x["p"])
            if item in FAMILY:
                entered[item] = p if ITEMS[item][6] == "two-sided" else min(Fraction(1), 2 * p)
            else:
                require(x["verdict"] == ("not evaluable" if x["not_evaluable"] else "met"
                                         if p <= Fraction(1, 40) else "missed"),
                        f"item {item}: the verdict")
        going = True
        for k, item in enumerate(sorted(FAMILY, key=lambda i: (entered[i], FAMILY.index(i)))):
            level = Fraction(1, 20) / (7 - k)
            going = going and entered[item] <= level
            x = items[item]
            require((Fraction(x["entered_p"]), Fraction(x["threshold"]), x["verdict"]) == (
                entered[item], level, "not evaluable" if x["not_evaluable"]
                else "met" if going else "missed"), f"item {item}: the decision of the family")
        self.check_table(results["recovery"], mine)

    def check_table(self, table: Sequence[Json], mine: Mapping[Tuple[int, str], Json]) -> None:
        groups: Dict[Tuple[str, str], List[Json]] = collections.defaultdict(list)
        for (unit, arm), x in mine.items():
            if self.rows[unit, arm]["complete"]:
                stratum = self.protocol["starts"][self.units[unit]["start"]]["stratum"]
                groups[arm, stratum].append(x)
        require([(r["arm"], r["stratum"]) for r in table] == sorted(groups), "the recovery table")
        for r in table:
            xs = groups[r["arm"], r["stratum"]]
            risk = [x for x in xs if x["risk"]]
            again = [x for x in risk if x["relapses"]]
            came = [x["first"] for x in xs if x["first"] is not None]
            where = f"the recovery table, {r['arm']} on {r['stratum']}"
            require({k: v for k, v in r.items() if k != "share relapsed"} == {
                "arm": r["arm"], "stratum": r["stratum"], "units": len(xs),
                "recovered at the horizon": sum(x["recovered"] for x in xs),
                "recovered at some look": len(came), "first recovery": sorted(came),
                "partial progress at the horizon": sum(x["looks"][-1]["progress"] for x in xs),
                "follow-up": sorted(self.horizon - e for e in came),
                "at risk": len(risk), "relapsed": len(again),
                "looks of relapses": sorted(sum((x["relapses"] for x in again), [])),
                "ever an incorrect dependency or effect": sum(x["incorrect"] for x in xs),
                "ever one the start does not have": sum(x["introduced"] for x in xs),
                "extra parameters at the horizon": sorted(
                    x["looks"][-1]["extra"] for x in xs if x["looks"][-1]["extra"])}, where)
            require(r["share relapsed"] is None if not risk
                    else r["share relapsed"] is not None
                    and of_a_share(len(again), len(risk), r["share relapsed"]), where)

    @staticmethod
    def allowed(units: int) -> int:
        """The largest count whose exact one-sided 95 percent upper bound is below 0.05: the
        largest k at which k events or fewer have probability below 0.05 at the rate 0.05."""
        rate, total, k = Fraction(1, 20), Fraction(0), -1
        while True:
            total += math.comb(units, k + 1) * rate ** (k + 1) * (1 - rate) ** (units - k - 1)
            if total >= rate:
                return k
            k += 1

    def verify(self) -> Json:
        self.check_texts()
        self.check_coverage()
        self.check_deployments()
        mine = self.measured()
        self.check_metrics(mine)
        better = self.predicted()
        self.check_predictions(better)
        self.check_results(mine, better)
        results, = rows_of(self.folder, "results.json")
        return {"set": self.protocol["set"], "fixture": self.fixture,
                "gate": None if self.protocol["set"] != JUDGED else {
                    item: x["verdict"] for item, x in results["items"].items()},
                "files": len(RAW) + len(EVALUATED), "unit arms": len(self.rows),
                "deployments": sum(map(len, self.chains.values())),
                "documents": len(self._models), "episodes": self.in_force()[0]}


def verify(folder: Path, stream: Any = registered_stream, fixture: bool = False) -> Json:
    """Every check on a folder with raw files, metrics, results and a manifest. The first thing
    that does not agree is raised as an `IntegrityError`. `fixture` admits the policies of the
    tests, on development and synthetic data only."""
    with well_formed():
        return Verifier(folder, stream, fixture).verify()


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), fixture="--fixture" in sys.argv[2:]), indent=1))
