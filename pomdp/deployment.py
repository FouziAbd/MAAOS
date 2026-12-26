"""A deployment as one checked record, and the transaction that puts it in force (thesis phase T15;
ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 8).

**The solver's input.** `solver_tables` replaces the `model` block of the tables by the planning
digest alone, so the bytes of the tables file (`solver_input`) are the planning content and
nothing else: no stamp, no version, no name. The planning digest does not cover the `model`
block, so the block does not refer to itself. `SolverSettings` is the other file the solver
reads. `julia/solve_bound.jl` hashes the bytes of both and writes the hashes into the policy
file, in the block `bound`. No function here writes that block, and `check_deployment` refuses a
`julia-bound` policy without it.

**The record.** `Deployment` binds the document, the root of the event log, the lineage, the
problem, the values with their mode, the tables file, the settings, the policy file, the version
label, the parent, the restored deployment and the status. Its digest is the sha256 of its
canonical JSON. It does not hold its own digest, the receipt or the pointer.

**Canonical bytes.** Everywhere here: JSON with sorted keys, no spaces and no NaN, in UTF-8,
without a final newline. The tables file is the one exception: it is `Tables.dumps()`.

**The root of the event log.** With body_1 .. body_n the canonical bytes of the event bodies,

    root_0 = EMPTY_ROOT = sha256 of the empty byte string
    root_k = sha256(root_(k-1) || sha256(body_k))

where both operands are the 32 raw bytes of the digest (64 bytes are hashed at each step). Roots
are written as 64 lowercase hexadecimal characters. A look without an event leaves the root as
it was.

**The transaction** (`DeploymentStore`), in six steps:

    1  the canonical event bodies of the look are written; each names the deployment in force
       (`previous_deployment`) and the root of the committed log (`previous_root`). The bodies
       of one look name the same two values. Both are null when nothing is committed yet
    2  the new root is computed
    3  the record is bound to it; the tables, settings and policy files are written as blobs
    4  the deployment digest is computed and the record is written under it
    5  the receipt is written: sequence number, previous receipt, previous root, new root, the
       digests of the bodies, the deployment digest
    6  the pointer to the receipt is replaced (`os.replace`)

A body is hashed into the root, the root is in the record and the record's digest is in the
receipt, so nothing refers to itself; that a body does not hold the digest of a deployment that
follows it is also checked by search. Every file is written to a temporary name, fsynced and
renamed, so the files of steps 1 to 5 are durable before the pointer moves. A transaction is
committed when the pointer names its receipt, and not before. One process writes a store.

**`check_deployment`** reads everything again from the stored bytes, computes each digest again
and refuses the first thing that does not fit, by name (`DeploymentRefused.member`). It is
given a receipt digest: a committed one, or one staged on the transaction in force.
`DeploymentStore.publish` refuses a transaction that this store object has not seen pass.

What the check does not show. The solver is not run again: that the alpha vectors are the
solver's for these tables rests on the block the solver wrote and on the two regenerations. A
store rewritten as a whole, pointer included, is a consistent store; what then differs is seen
only against something outside it (the evidence, the true document, `replay`). For a `test-qmdp`
policy the solution is computed again, since that takes milliseconds.

Imports: the standard library, `shared` (the types of a loaded pair) and `pomdp`; no solver, no
domain package and no harness.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from shared.skill_ir import DomainIR, ProblemIR

from pomdp.belief import Belief, initial_belief, observation_likelihood, update
from pomdp.bundle import compatibility, planning_digest
from pomdp.compile import Number, Tables, compile_tables, problem_digest
from pomdp.fit import Episode, fit_parameters, fitted_domain
from pomdp.ground import State
from pomdp.patch import LOAD_STAMP, accept, written_document
from pomdp.policy import AlphaVectorPolicy, PolicyMismatch
from pomdp.qmdp import QmdpPolicy

SETTINGS_FORMAT = "maaos-t15-solver-settings/1"
DEPLOYMENT_FORMAT = "maaos-t15-deployment/1"
RECEIPT_FORMAT = "maaos-t15-receipt/1"
POINTER_FORMAT = "maaos-t15-pointer/1"
QMDP_FORMAT = "maaos-t15-qmdp-policy/1"
CACHE_FORMAT = "maaos-t15-policy-cache-entry/1"

# The value modes.
PRIOR_MEANS = "prior means"
TRUE_VALUES = "true values"
FITTED = "fitted"
MODES = (PRIOR_MEANS, TRUE_VALUES, FITTED)

# The policy kinds.
JULIA_BOUND = "julia-bound"
TEST_QMDP = "test-qmdp"
POLICY_KINDS = (JULIA_BOUND, TEST_QMDP)

# The keys under which an event body names what was in force before its look.
PREVIOUS_DEPLOYMENT = "previous_deployment"
PREVIOUS_ROOT = "previous_root"

# What `DeploymentRefused.member` can name.
POINTER = "pointer"                    # the pointer file
CHAIN = "chain"                        # the links between receipts
RECEIPT = "receipt"                    # a receipt's own bytes
EVENT_BODY = "event_body"              # an event body, or what it names
LOG_ROOT = "log_root"                  # a root that is not the root of the bodies
DEPLOYMENT = "deployment"              # a record's own bytes
PARENT = "parent"
RESTORES = "restores"
DOCUMENT = "document"
PROBLEM = "problem"
LINEAGE = "lineage"
REPLAY = "replay"                      # the log does not give the record's document or lineage
VALUES = "values"
EVIDENCE = "evidence"
TRUE_DOCUMENT = "true_document"
PLANNING = "planning"
TABLES = "tables"
SETTINGS = "settings"
POLICY_KIND = "policy_kind"
POLICY = "policy"                      # the policy file's bytes
BOUND = "bound"                        # what the solver wrote about the files it read
SOLVER = "solver"                      # the policy's own solver block
POLICY_CHECK = "policy_check"          # `AlphaVectorPolicy.check`, or the lists of a QMDP policy

Json = Dict[str, Any]
Policy = Union[AlphaVectorPolicy, QmdpPolicy]
#: Takes the event bodies of the log in order; gives the document and the lineage they stand for.
Replay = Callable[[Sequence[Json]], Tuple[Mapping[str, Any], Mapping[str, Any]]]


class DeploymentRefused(ValueError):
    """A deployment, a transaction or one of their files that is not what it states: `member`
    is one of the names above."""

    def __init__(self, member: str, message: str) -> None:
        super().__init__(f"{member}: {message}")
        self.member = member
        self.message = message


# ── canonical bytes ─────────────────────────────────────────────────────────────────────────
def canonical(data: Any) -> bytes:
    """The canonical bytes of a JSON value (module docstring)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text(data: Any) -> str:
    return canonical(data).decode("utf-8")


def _is_digest(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a JSON number")


def _parse(data: bytes, member: str) -> Json:
    """The JSON object in `data`; `member` is refused when there is none."""
    try:
        value = json.loads(data.decode("utf-8"), parse_constant=_no_constant)
    except ValueError as error:
        raise DeploymentRefused(member, f"not JSON: {error}") from error
    if not isinstance(value, dict):
        raise DeploymentRefused(member, f"a JSON object is required, not {type(value).__name__}")
    return value


def _parse_canonical(data: bytes, member: str) -> Json:
    value = _parse(data, member)
    if canonical(value) != data:
        raise DeploymentRefused(member, "the bytes are not in the canonical form")
    return value


def _keys(data: Any, expected: Sequence[str], member: str, what: str) -> None:
    if not isinstance(data, Mapping):
        raise DeploymentRefused(member, f"{what} is a JSON object, not {type(data).__name__}")
    unknown, missing = sorted(set(data) - set(expected)), sorted(set(expected) - set(data))
    if unknown or missing:
        raise DeploymentRefused(member, f"{what}: unknown keys {unknown}, missing keys {missing}")


def _require(ok: bool, member: str, message: str) -> None:
    if not ok:
        raise DeploymentRefused(member, message)


def _digest_or_none(value: Any) -> bool:
    return value is None or _is_digest(value)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# ── 1. the solver's two input files ─────────────────────────────────────────────────────────
def solver_tables(tables: Tables) -> Tables:
    """`tables` with the `model` block replaced by their planning digest and nothing else. These
    are the tables a solved policy is checked against and that the loop runs on."""
    return Tables(model={"planning_digest": planning_digest(tables)}, states=tables.states,
                  actions=tables.actions, observations=tables.observations, T=tables.T,
                  Z=tables.Z, R=tables.R, b0=tables.b0, terminals=tables.terminals,
                  discount=tables.discount)


def solver_input(tables: Tables) -> bytes:
    """The bytes of the tables file the solver reads."""
    return solver_tables(tables).dumps().encode("utf-8")


@dataclass(frozen=True)
class SolverSettings:
    """The settings block. The defaults are the settings of `julia/solve_many.jl` and the pinned
    versions; the sha256 of `julia/Manifest.toml` has none."""
    manifest_sha256: str
    solver: str = "NativeSARSOP"
    solver_version: str = "0.1.4"
    max_steps: int = 500
    precision: float = 1e-6
    prune_threshold: str = "Inf"
    stopping_rule: str = "live_beliefs"
    stopping_limit: int = 2000
    julia: str = "1.10.13"

    def canonical(self) -> Json:
        return {"format": SETTINGS_FORMAT,
                "solver": {"name": self.solver, "version": self.solver_version},
                "max_steps": self.max_steps, "precision": self.precision,
                "prune_threshold": self.prune_threshold,
                "stopping_rule": {"name": self.stopping_rule, "limit": self.stopping_limit},
                "julia": self.julia, "manifest_sha256": self.manifest_sha256}

    def dumps(self) -> bytes:
        """The bytes of the settings file."""
        return canonical(self.canonical())

    def digest(self) -> str:
        """The solver configuration digest: the sha256 of the settings file."""
        return sha256(self.dumps())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "SolverSettings":
        _keys(data, ("format", "solver", "max_steps", "precision", "prune_threshold",
                     "stopping_rule", "julia", "manifest_sha256"), SETTINGS, "the settings")
        _require(data["format"] == SETTINGS_FORMAT, SETTINGS, f"not a {SETTINGS_FORMAT} document")
        _keys(data["solver"], ("name", "version"), SETTINGS, "solver")
        _keys(data["stopping_rule"], ("name", "limit"), SETTINGS, "stopping_rule")
        texts = (data["solver"]["name"], data["solver"]["version"], data["prune_threshold"],
                 data["stopping_rule"]["name"], data["julia"], data["manifest_sha256"])
        _require(all(isinstance(t, str) for t in texts), SETTINGS, "a name is not a text")
        _require(_count(data["max_steps"]) and _count(data["stopping_rule"]["limit"]), SETTINGS,
                 "max_steps and the limit are integers")
        _require(isinstance(data["precision"], float), SETTINGS, "the precision is a float")
        return cls(manifest_sha256=data["manifest_sha256"], solver=data["solver"]["name"],
                   solver_version=data["solver"]["version"], max_steps=data["max_steps"],
                   precision=data["precision"], prune_threshold=data["prune_threshold"],
                   stopping_rule=data["stopping_rule"]["name"],
                   stopping_limit=data["stopping_rule"]["limit"], julia=data["julia"])

    def solver_block(self) -> Json:
        """The `solver` block a policy solved under these settings carries."""
        return {"name": self.solver, "version": self.solver_version,
                "max_steps": self.max_steps, "precision": self.precision,
                "prunethresh": self.prune_threshold, "julia": self.julia}


#: The settings of a `test-qmdp` policy: `pomdp.qmdp.q_values` with its defaults. They keep a
#: test policy out of the cache namespace of every solver configuration.
QMDP_SETTINGS = SolverSettings(manifest_sha256="", solver="pomdp.qmdp", solver_version="",
                               max_steps=100_000, precision=1e-12, prune_threshold="",
                               stopping_rule="", stopping_limit=0, julia="")


# ── 2. the evidence ─────────────────────────────────────────────────────────────────────────
def _state(state: State) -> List[Any]:
    return sorted([name, list(args)] for name, args in state)


def episode_digest(episode: Episode) -> str:
    """The sha256 of the canonical content of an episode: the initial state and the transitions
    in order, a state as the sorted list of its literals `[name, [arguments]]`. A subclass of
    `Episode` is digested by the same fields; what it adds is not evidence."""
    return sha256(canonical({
        "initial": _state(episode.initial),
        "transitions": [{"pre": _state(t.pre), "action": t.action, "post": _state(t.post),
                         "observation": t.observation} for t in episode.transitions]}))


def evidence_digest(episodes: Sequence[Episode]) -> str:
    """The sha256 of the episodes' digests (32 raw bytes each), in the order given."""
    return sha256(b"".join(bytes.fromhex(episode_digest(e)) for e in episodes))


# ── 3. the document and the values ──────────────────────────────────────────────────────────
def _load(document: Mapping[str, Any], member: str) -> Tuple[DomainIR, ProblemIR]:
    try:
        return accept(document, LOAD_STAMP)
    except Exception as error:               # the IR is the authority, whatever it raises
        raise DeploymentRefused(member, f"does not load: {type(error).__name__}: {error}"
                                ) from error


def written_form(document: Mapping[str, Any]) -> Json:
    """The canonical written form of a document: what `pomdp.patch.written_document` gives for
    the pair it loads to. It holds no parameter value. A record holds its document in it."""
    return written_document(*_load(document, DOCUMENT))


@dataclass(frozen=True)
class ParameterValue:
    """The value of one parameter; the counts are None in the two modes without counts."""
    name: str
    value: Fraction
    successes: Optional[int] = None
    trials: Optional[int] = None


@dataclass(frozen=True)
class Values:
    """The values of a deployment and where they come from: one entry per declared parameter, in
    declaration order; the digest of the evidence a `FITTED` one was counted on; the sha256 of
    the committed true document a `TRUE_VALUES` one was read from."""
    mode: str
    parameters: Tuple[ParameterValue, ...]
    evidence_digest: Optional[str] = None
    true_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        _require(self.mode in MODES, VALUES, f"unknown mode {self.mode!r}")
        fitted = self.mode == FITTED
        for p in self.parameters:
            counted = _count(p.successes) and _count(p.trials)
            _require(counted if fitted else p.successes is None and p.trials is None, VALUES,
                     f"{p.name}: the mode {self.mode!r} has "
                     f"{'counts' if fitted else 'no counts'}")
        _require(_is_digest(self.evidence_digest) if fitted else self.evidence_digest is None,
                 VALUES, f"an evidence digest belongs to the mode {FITTED!r} and to no other")
        _require(_is_digest(self.true_sha256) if self.mode == TRUE_VALUES
                 else self.true_sha256 is None, VALUES,
                 f"the sha256 of a true document belongs to the mode {TRUE_VALUES!r} and to no "
                 f"other")

    def by_name(self) -> Dict[str, Fraction]:
        return {p.name: p.value for p in self.parameters}

    def to_json(self) -> Json:
        return {"mode": self.mode, "evidence_digest": self.evidence_digest,
                "true_sha256": self.true_sha256,
                "parameters": [{"name": p.name, "value": str(p.value), "successes": p.successes,
                                "trials": p.trials} for p in self.parameters]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Values":
        _keys(data, ("mode", "parameters", "evidence_digest", "true_sha256"), VALUES,
              "the values")
        _require(isinstance(data["parameters"], list), VALUES, "parameters is a list")
        found = []
        for p in data["parameters"]:
            _keys(p, ("name", "value", "successes", "trials"), VALUES, "a parameter")
            _require(isinstance(p["name"], str) and isinstance(p["value"], str), VALUES,
                     "a name and a value are texts")
            try:
                value = Fraction(p["value"])
            except (ValueError, ZeroDivisionError) as error:
                raise DeploymentRefused(VALUES, f"{p['name']}: {error}") from error
            _require(str(value) == p["value"], VALUES,
                     f"{p['name']}: {p['value']!r} is not a fraction in lowest terms")
            found.append(ParameterValue(p["name"], value, p["successes"], p["trials"]))
        return cls(data["mode"], tuple(found), data["evidence_digest"], data["true_sha256"])


def prior_values(document: Mapping[str, Any]) -> Values:
    """The declared prior means of `document`."""
    domain, _ = _load(document, DOCUMENT)
    return Values(PRIOR_MEANS, tuple(ParameterValue(p.name, p.prior.mean)
                                     for p in domain.parameters))


def _true_pair(true_document: bytes) -> Tuple[DomainIR, ProblemIR]:
    data = _parse(true_document, TRUE_DOCUMENT)
    try:
        return DomainIR.from_canonical(data["domain"]), ProblemIR.from_canonical(data["problem"])
    except Exception as error:               # the IR is the authority, whatever it raises
        raise DeploymentRefused(TRUE_DOCUMENT, f"does not load: {type(error).__name__}: {error}"
                                ) from error


def true_values(true_document: bytes) -> Values:
    """The values the committed true document states, with the sha256 of its bytes. For the arm
    that deploys the true model, and for no learner."""
    domain, _ = _true_pair(true_document)
    found = []
    for p in domain.parameters:
        if p.value is None:
            raise DeploymentRefused(TRUE_DOCUMENT, f"it states no value for {p.name}")
        found.append(ParameterValue(p.name, p.value))
    return Values(TRUE_VALUES, tuple(found), true_sha256=sha256(true_document))


def fitted_values(document: Mapping[str, Any], evidence: Sequence[Episode]) -> Values:
    """`pomdp.fit.fit_parameters` on all of `evidence` under the structure of `document`: the
    posterior means with their counts. Nothing is read from an earlier model."""
    domain, problem = _load(document, DOCUMENT)
    fits = fit_parameters(domain, problem, evidence, version=LOAD_STAMP.version).parameters
    return Values(FITTED, tuple(ParameterValue(f.name, f.value, f.successes, f.trials)
                                for f in fits), evidence_digest=evidence_digest(evidence))


def deployment_tables(document: Mapping[str, Any], values: Values) -> Tables:
    """The tables of `document` at `values`, compiled exactly, as `solver_tables` gives them."""
    domain, problem = _load(document, DOCUMENT)
    declared = [p.name for p in domain.parameters]
    _require([p.name for p in values.parameters] == declared, VALUES,
             f"the document declares {declared}")
    return solver_tables(compile_tables(
        fitted_domain(domain, values.by_name(), LOAD_STAMP.version), problem))


# ── 4. the policy files ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Binding:
    """What a policy file says of the files it was solved from. `settings_sha256` is None for a
    `test-qmdp` policy, which reads no settings file."""
    tables_sha256: str
    planning_digest: str
    settings_sha256: Optional[str]


def read_binding(data: bytes, kind: str) -> Binding:
    """The binding a policy file carries. For a `julia-bound` policy it is the block `bound`,
    which `julia/solve_bound.jl` writes; a policy without it is refused."""
    raw = _parse(data, POLICY)
    if kind == JULIA_BOUND:
        _require("bound" in raw, BOUND, "the policy file has no block written by the solver")
        block = raw["bound"]
        _keys(block, ("tables_sha256", "planning_digest", "settings_sha256"), BOUND, "bound")
        _require(all(_is_digest(v) for v in block.values()), BOUND, "an entry is not a sha256")
        return Binding(block["tables_sha256"], block["planning_digest"],
                       block["settings_sha256"])
    load_policy(data, kind)
    _require(_is_digest(raw["tables_sha256"]) and _is_digest(raw["planning_digest"]), POLICY,
             "an entry is not a sha256")
    return Binding(raw["tables_sha256"], raw["planning_digest"], None)


def _qmdp(raw: Mapping[str, Any]) -> QmdpPolicy:
    _keys(raw, ("format", "states", "actions", "q", "tables_sha256", "planning_digest"), POLICY,
          "a QMDP policy")
    _require(raw["format"] == QMDP_FORMAT, POLICY, f"not a {QMDP_FORMAT} document")
    return QmdpPolicy(states=tuple(raw["states"]), actions=tuple(raw["actions"]),
                      q=tuple(tuple(float(x) for x in row) for row in raw["q"]))


def qmdp_policy(tables: Tables) -> bytes:
    """A `test-qmdp` policy file for `tables`, for default tests. It carries no solver block: a
    run on validation or final data refuses it (`check_deployment(final=True)`)."""
    policy = QmdpPolicy.solve(tables)
    return canonical({"format": QMDP_FORMAT, "states": list(policy.states),
                      "actions": list(policy.actions), "q": [list(row) for row in policy.q],
                      "tables_sha256": sha256(solver_input(tables)),
                      "planning_digest": planning_digest(tables)})


def load_policy(data: bytes, kind: str) -> Policy:
    """The policy object of a policy file."""
    _require(kind in POLICY_KINDS, POLICY_KIND, f"unknown policy kind {kind!r}")
    raw = _parse(data, POLICY)
    try:
        return AlphaVectorPolicy.from_json(raw) if kind == JULIA_BOUND else _qmdp(raw)
    except DeploymentRefused:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise DeploymentRefused(POLICY, f"does not load: {type(error).__name__}: {error}"
                                ) from error


# ── 5. files by content ─────────────────────────────────────────────────────────────────────
class BlobRefused(ValueError):
    """A content-addressed file that is absent or does not hold what its name says."""


def _write_durably(path: Path, data: bytes) -> None:
    """Write to a temporary name in the same directory, fsync, rename, fsync the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class BlobStore:
    """Files named by the sha256 of their bytes, in one directory. Equal content is one file."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def put(self, data: bytes) -> str:
        digest = sha256(data)
        if self.has(digest):
            self.get(digest)                    # a file that is already there is what it says
        else:
            _write_durably(self.root / digest, data)
        return digest

    def get(self, digest: str) -> bytes:
        if not self.has(digest):
            raise BlobRefused(f"no file {digest!r}")
        data = (self.root / digest).read_bytes()
        found = sha256(data)
        if found != digest:
            raise BlobRefused(f"the file {digest} holds bytes of sha256 {found}")
        return data

    def has(self, digest: str) -> bool:
        return _is_digest(digest) and (self.root / digest).is_file()

    def digests(self) -> Tuple[str, ...]:
        """Every digest held, sorted. Temporary files are not listed."""
        if not self.root.is_dir():
            return ()
        return tuple(sorted(p.name for p in self.root.iterdir() if _is_digest(p.name)))


def _read(blobs: BlobStore, digest: str, member: str) -> bytes:
    try:
        return blobs.get(digest)
    except BlobRefused as error:
        raise DeploymentRefused(member, str(error)) from error


# ── 6. the policy cache ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CachedPolicy:
    """A policy from the cache: its sha256 and kind, what first produced it (the caller's text: a
    solve or a deployment), and whether this is a reuse of that solve."""
    policy_sha256: str
    policy_kind: str
    first: str
    reused: bool


class PolicyCache:
    """Solved policies addressed by (solver configuration digest, sha256 of the exact tables
    file). The planning digest is not the key. One file per entry; the policies are blobs."""

    def __init__(self, root: Path, blobs: BlobStore) -> None:
        self.root = Path(root)
        self.blobs = blobs

    def _path(self, settings_digest: str, tables_sha256: str) -> Path:
        _require(_is_digest(settings_digest) and _is_digest(tables_sha256), POLICY,
                 "a cache key is two sha256 digests")
        return self.root / f"{settings_digest}-{tables_sha256}.json"

    def lookup(self, settings_digest: str, tables_sha256: str) -> Optional[CachedPolicy]:
        """The entry of the key as a reuse, or None. The policy file is read and hashed again."""
        path = self._path(settings_digest, tables_sha256)
        if not path.is_file():
            return None
        entry = _parse_canonical(path.read_bytes(), POLICY)
        _keys(entry, ("format", "settings_digest", "tables_sha256", "policy_sha256",
                      "policy_kind", "first"), POLICY, "a cache entry")
        _require((entry["format"], entry["settings_digest"], entry["tables_sha256"])
                 == (CACHE_FORMAT, settings_digest, tables_sha256), POLICY,
                 "the cache entry is of another key")
        found = CachedPolicy(entry["policy_sha256"], entry["policy_kind"], entry["first"], True)
        self._check(settings_digest, tables_sha256, found.policy_kind,
                    _read(self.blobs, found.policy_sha256, POLICY))
        return found

    def store(self, settings_digest: str, tables_sha256: str, policy: bytes, kind: str,
              first: str) -> CachedPolicy:
        """Enter a solved policy. A policy solved from another tables file or under other
        settings is refused, and so is a second, different policy for a key that has one; the
        same policy again is reported as a reuse and the entry keeps its first provenance."""
        self._check(settings_digest, tables_sha256, kind, policy)
        path = self._path(settings_digest, tables_sha256)
        known = self.lookup(settings_digest, tables_sha256)
        if known is not None:
            _require((known.policy_sha256, known.policy_kind) == (sha256(policy), kind), POLICY,
                     f"the key already has the policy {known.policy_sha256} of {known.first!r}: "
                     f"two solves of one input differ")
            return known
        digest = self.blobs.put(policy)
        _write_durably(path, canonical({
            "format": CACHE_FORMAT, "settings_digest": settings_digest,
            "tables_sha256": tables_sha256, "policy_sha256": digest, "policy_kind": kind,
            "first": first}))
        return CachedPolicy(digest, kind, first, False)

    @staticmethod
    def _check(settings_digest: str, tables_sha256: str, kind: str, policy: bytes) -> None:
        bound = read_binding(policy, kind)
        settings = QMDP_SETTINGS.digest() if kind == TEST_QMDP else bound.settings_sha256
        _require(bound.tables_sha256 == tables_sha256, BOUND,
                 f"the policy was solved from the tables file {bound.tables_sha256}")
        _require(settings == settings_digest, BOUND,
                 f"the policy was solved under the settings {settings}")


# ── 7. the record, the receipt and the pointer ──────────────────────────────────────────────
_DEPLOYMENT_KEYS = ("format", "document", "log_root", "lineage", "lineage_digest",
                    "problem_digest", "values", "planning_digest", "tables_sha256",
                    "settings_digest", "policy_sha256", "policy_kind", "version", "parent",
                    "restores", "status")


@dataclass(frozen=True)
class Deployment:
    """The record of one deployment. `document` and `lineage` are held as canonical JSON text."""
    document: str
    log_root: str
    lineage: str
    lineage_digest: str
    problem_digest: str
    values: Values
    planning_digest: str
    tables_sha256: str
    settings_digest: str
    policy_sha256: str
    policy_kind: str
    version: str
    parent: Optional[str]
    restores: Optional[str]
    status: str

    def written(self) -> Json:
        """The document as a JSON object (a fresh one)."""
        data: Json = json.loads(self.document)
        return data

    def lineage_json(self) -> Json:
        data: Json = json.loads(self.lineage)
        return data

    def to_json(self) -> Json:
        return {"format": DEPLOYMENT_FORMAT, "document": self.written(),
                "log_root": self.log_root, "lineage": self.lineage_json(),
                "lineage_digest": self.lineage_digest, "problem_digest": self.problem_digest,
                "values": self.values.to_json(), "planning_digest": self.planning_digest,
                "tables_sha256": self.tables_sha256, "settings_digest": self.settings_digest,
                "policy_sha256": self.policy_sha256, "policy_kind": self.policy_kind,
                "version": self.version, "parent": self.parent, "restores": self.restores,
                "status": self.status}

    def dumps(self) -> bytes:
        return canonical(self.to_json())

    def digest(self) -> str:
        return sha256(self.dumps())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Deployment":
        _keys(data, _DEPLOYMENT_KEYS, DEPLOYMENT, "a deployment")
        _require(data["format"] == DEPLOYMENT_FORMAT, DEPLOYMENT,
                 f"not a {DEPLOYMENT_FORMAT} document")
        _require(isinstance(data["document"], dict) and isinstance(data["lineage"], dict),
                 DEPLOYMENT, "the document and the lineage are JSON objects")
        for key in ("log_root", "lineage_digest", "problem_digest", "planning_digest",
                    "tables_sha256", "settings_digest", "policy_sha256"):
            _require(_is_digest(data[key]), DEPLOYMENT, f"{key} is not a sha256")
        for key in ("parent", "restores"):
            _require(_digest_or_none(data[key]), DEPLOYMENT, f"{key} is not a sha256 or null")
        for key in ("version", "status"):
            _require(isinstance(data[key], str) and bool(data[key]), DEPLOYMENT,
                     f"{key} is not a text")
        _require(data["policy_kind"] in POLICY_KINDS, DEPLOYMENT,
                 f"unknown policy kind {data['policy_kind']!r}")
        return cls(document=_text(data["document"]), log_root=data["log_root"],
                   lineage=_text(data["lineage"]), lineage_digest=data["lineage_digest"],
                   problem_digest=data["problem_digest"], values=Values.from_json(data["values"]),
                   planning_digest=data["planning_digest"], tables_sha256=data["tables_sha256"],
                   settings_digest=data["settings_digest"], policy_sha256=data["policy_sha256"],
                   policy_kind=data["policy_kind"], version=data["version"],
                   parent=data["parent"], restores=data["restores"], status=data["status"])


@dataclass(frozen=True)
class Receipt:
    """What binds a root to the deployment it led to. The first receipt has the sequence number
    1 and no previous receipt; its previous root is `EMPTY_ROOT`."""
    sequence: int
    previous_receipt: Optional[str]
    previous_root: str
    root: str
    events: Tuple[str, ...]
    deployment: str

    def to_json(self) -> Json:
        return {"format": RECEIPT_FORMAT, "sequence": self.sequence,
                "previous_receipt": self.previous_receipt, "previous_root": self.previous_root,
                "root": self.root, "events": list(self.events), "deployment": self.deployment}

    def dumps(self) -> bytes:
        return canonical(self.to_json())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Receipt":
        _keys(data, ("format", "sequence", "previous_receipt", "previous_root", "root", "events",
                     "deployment"), RECEIPT, "a receipt")
        _require(data["format"] == RECEIPT_FORMAT, RECEIPT, f"not a {RECEIPT_FORMAT} document")
        _require(_count(data["sequence"]) and data["sequence"] >= 1, RECEIPT,
                 "the sequence number is a positive integer")
        _require(_digest_or_none(data["previous_receipt"])
                 and all(_is_digest(data[k]) for k in ("previous_root", "root", "deployment"))
                 and isinstance(data["events"], list)
                 and all(_is_digest(e) for e in data["events"]), RECEIPT,
                 "an entry is not a sha256")
        return cls(data["sequence"], data["previous_receipt"], data["previous_root"],
                   data["root"], tuple(data["events"]), data["deployment"])


# ── 8. the event log ────────────────────────────────────────────────────────────────────────
#: The root of the empty log.
EMPTY_ROOT = sha256(b"")


def extend_root(root: str, bodies: Sequence[bytes]) -> str:
    """The root after `bodies`, from the root before them (module docstring)."""
    for body in bodies:
        root = sha256(bytes.fromhex(root) + hashlib.sha256(body).digest())
    return root


def refuse_forward_reference(bodies: Sequence[bytes], deployment: str) -> None:
    """Refuse a body whose text holds the digest of the deployment that follows it."""
    for i, body in enumerate(bodies):
        _require(deployment.encode("ascii") not in body, EVENT_BODY,
                 f"body {i} holds the digest of the deployment that follows it")


# ── 9. the store ────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Transaction:
    """One transaction as read back from its files: committed when the pointer reaches it,
    staged otherwise."""
    receipt_digest: str
    receipt: Receipt
    deployment: Deployment
    bodies: Tuple[bytes, ...]                # the canonical event bodies of its look

    @property
    def deployment_digest(self) -> str:
        return self.receipt.deployment

    def events(self) -> Tuple[Json, ...]:
        """The event bodies as JSON objects (fresh ones)."""
        return tuple(json.loads(b) for b in self.bodies)


@dataclass(frozen=True)
class Recovery:
    """What a store holds after an interruption: the transaction in force, and the digests of the
    receipts, records and event bodies that the pointer does not reach. The latter are listed
    and otherwise ignored."""
    current: Optional[Transaction]
    unnamed_receipts: Tuple[str, ...]
    unnamed_deployments: Tuple[str, ...]
    unnamed_events: Tuple[str, ...]


def _nothing(step: int) -> None:
    """The default of `DeploymentStore(on_step=...)`."""


class DeploymentStore:
    """The deployments of one unit and arm: `events/`, `deployments/` and `receipts/` under
    `root`, each named by content, and the pointer `current.json`. Tables, settings and policies
    are in `blobs`, which many stores can share. `on_step` is called with 1 to 6 right after
    each step of a transaction."""

    def __init__(self, root: Path, blobs: BlobStore,
                 on_step: Callable[[int], None] = _nothing) -> None:
        self.root = Path(root)
        self.blobs = blobs
        self.on_step = on_step
        self.events = BlobStore(self.root / "events")
        self.deployments = BlobStore(self.root / "deployments")
        self.receipts = BlobStore(self.root / "receipts")
        self.pointer = self.root / "current.json"
        self._passed: Set[str] = set()       # receipts that `check_deployment` passed here

    # reading
    def pointed(self) -> Optional[str]:
        """The receipt digest the pointer names; None when nothing was published."""
        if not self.pointer.is_file():
            return None
        data = _parse_canonical(self.pointer.read_bytes(), POINTER)
        _keys(data, ("format", "receipt"), POINTER, "the pointer")
        _require(data["format"] == POINTER_FORMAT and _is_digest(data["receipt"]), POINTER,
                 f"not a {POINTER_FORMAT} document")
        receipt: str = data["receipt"]
        return receipt

    def chain(self, receipt_digest: Optional[str]) -> Tuple[Transaction, ...]:
        """The transactions from the first to the one named, read from their files, with every
        hash, link and root checked."""
        links: List[Tuple[str, Receipt]] = []
        digest = receipt_digest
        while digest is not None:
            receipt = Receipt.from_json(
                _parse_canonical(_read(self.receipts, digest, RECEIPT), RECEIPT))
            if links:
                _require(receipt.sequence == links[-1][1].sequence - 1, CHAIN,
                         f"receipt {digest} has the sequence number {receipt.sequence}")
            _require((receipt.sequence == 1) == (receipt.previous_receipt is None), CHAIN,
                     "the first receipt, and no other, has no previous receipt")
            links.append((digest, receipt))
            digest = receipt.previous_receipt
        found: List[Transaction] = []
        for name, receipt in reversed(links):
            bodies = tuple(_read(self.events, e, EVENT_BODY) for e in receipt.events)
            record = Deployment.from_json(_parse_canonical(
                _read(self.deployments, receipt.deployment, DEPLOYMENT), DEPLOYMENT))
            step = Transaction(name, receipt, record, bodies)
            _check_step(step, found)
            found.append(step)
        return tuple(found)

    def history(self) -> Tuple[Transaction, ...]:
        """The committed transactions, first to last."""
        return self.chain(self.pointed())

    def current(self) -> Optional[Transaction]:
        """The transaction in force; None before the first."""
        committed = self.history()
        return committed[-1] if committed else None

    def recover(self) -> Recovery:
        """What the pointer names, and what it does not reach."""
        committed = self.history()
        return Recovery(
            committed[-1] if committed else None,
            _others(self.receipts, [t.receipt_digest for t in committed]),
            _others(self.deployments, [t.deployment_digest for t in committed]),
            _others(self.events, [e for t in committed for e in t.receipt.events]))

    def in_force(self) -> Dict[str, Optional[str]]:
        """The two entries every event body of the next look carries: the deployment in force and
        the root of the committed log."""
        return _in_force(self.current())

    # writing
    def stage(self, bodies: Sequence[Mapping[str, Any]], *, document: Mapping[str, Any],
              lineage: Mapping[str, Any], values: Values, tables: Tables,
              settings: SolverSettings, policy: bytes, policy_kind: str, version: str,
              status: str, restores: Optional[str] = None) -> Transaction:
        """Steps 1 to 5: write a transaction on the one in force, without publishing it. The
        parent and the root are the store's; everything else is the caller's and is checked by
        `check_deployment`."""
        before = self.current()
        staged = tuple(canonical(b) for b in bodies)
        _check_bodies(staged, before)
        events = tuple(self.events.put(b) for b in staged)
        self.on_step(1)

        previous_root = EMPTY_ROOT if before is None else before.receipt.root
        root = extend_root(previous_root, staged)
        self.on_step(2)

        _, problem = _load(document, DOCUMENT)
        record = Deployment(
            document=_text(document), log_root=root, lineage=_text(lineage),
            lineage_digest=sha256(canonical(lineage)), problem_digest=problem_digest(problem),
            values=values, planning_digest=planning_digest(tables),
            tables_sha256=self.blobs.put(solver_input(tables)),
            settings_digest=self.blobs.put(settings.dumps()),
            policy_sha256=self.blobs.put(policy), policy_kind=policy_kind, version=version,
            parent=None if before is None else before.deployment_digest, restores=restores,
            status=status)
        Deployment.from_json(record.to_json())            # the types of every member
        self.on_step(3)

        digest = record.digest()
        refuse_forward_reference(staged, digest)
        self.deployments.put(record.dumps())
        self.on_step(4)

        receipt = Receipt(sequence=1 if before is None else before.receipt.sequence + 1,
                          previous_receipt=None if before is None else before.receipt_digest,
                          previous_root=previous_root, root=root, events=events,
                          deployment=digest)
        name = self.receipts.put(receipt.dumps())
        self.on_step(5)
        return Transaction(name, receipt, record, staged)

    def publish(self, staged: Transaction) -> None:
        """Step 6: move the pointer. Refused when the transaction is not a step on the one in
        force, or when `check_deployment` has not passed it on this store object."""
        name = staged.receipt_digest
        _require(name in self._passed, RECEIPT,
                 f"check_deployment has not passed the transaction {name}")
        _require(staged.receipt.previous_receipt == self.pointed(), CHAIN,
                 "the transaction is not a step on the one in force")
        _write_durably(self.pointer, canonical({"format": POINTER_FORMAT, "receipt": name}))
        self.on_step(6)


def _others(blobs: BlobStore, named: Sequence[str]) -> Tuple[str, ...]:
    return tuple(d for d in blobs.digests() if d not in set(named))


def _in_force(before: Optional[Transaction]) -> Dict[str, Optional[str]]:
    return {PREVIOUS_DEPLOYMENT: None if before is None else before.deployment_digest,
            PREVIOUS_ROOT: None if before is None else before.receipt.root}


def _check_bodies(bodies: Sequence[bytes], before: Optional[Transaction]) -> None:
    """Each body is a canonical JSON object that names what was in force before its look."""
    want = _in_force(before)
    for i, body in enumerate(bodies):
        data = _parse_canonical(body, EVENT_BODY)
        for key, value in want.items():
            _require(key in data, EVENT_BODY, f"body {i} does not name its {key}")
            _require(data[key] == value, EVENT_BODY,
                     f"body {i} names the {key} {data[key]!r}; it is {value!r}")


def _check_step(step: Transaction, earlier: Sequence[Transaction]) -> None:
    """One transaction against those before it: its bodies, its root, its record's links."""
    before = earlier[-1] if earlier else None
    receipt, record = step.receipt, step.deployment
    start = EMPTY_ROOT if before is None else before.receipt.root
    _require(receipt.previous_root == start, CHAIN,
             f"receipt {receipt.sequence} starts at the root {receipt.previous_root}; the log is "
             f"at {start}")
    _check_bodies(step.bodies, before)
    root = extend_root(start, step.bodies)
    _require(receipt.root == root, LOG_ROOT,
             f"receipt {receipt.sequence} states {receipt.root}; its bodies give {root}")
    _require(record.log_root == root, LOG_ROOT,
             f"the record states {record.log_root}; the log gives {root}")
    refuse_forward_reference([b for t in earlier for b in t.bodies] + list(step.bodies),
                             step.deployment_digest)
    parent = None if before is None else before.deployment_digest
    _require(record.parent == parent, PARENT, f"the record names {record.parent}; the "
                                              f"deployment before it is {parent}")
    _require(record.restores is None
             or record.restores in {t.deployment_digest for t in earlier}, RESTORES,
             f"no earlier deployment is {record.restores}")


# ── 10. the check ───────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CheckReport:
    """What `check_deployment` passed, and what the caller chose not to have checked."""
    receipt: str
    deployment: str
    sequence: int
    committed: bool
    mode: str
    policy_kind: str
    replayed: bool                       # False: the log was not replayed against the record
    final: bool                          # False: a `test-qmdp` policy would have passed


def check_deployment(store: DeploymentStore, receipt_digest: str, *,
                     evidence: Optional[Sequence[Episode]], true_document: Optional[bytes],
                     replay: Optional[Replay], final: bool) -> CheckReport:
    """Check one transaction from its files, or raise `DeploymentRefused` naming the member.

    `evidence` is all the evidence of a `FITTED` deployment and None for the other modes;
    `true_document` the bytes of the committed true document for `TRUE_VALUES` and None for the
    others. `replay` gives the document and the lineage that the event log stands for, which
    must be the record's; None leaves that out. `final` refuses a policy kind other than
    `julia-bound`, as a run on validation or final data requires. None of the four has a
    default, so a caller states what it leaves out."""
    committed = store.history()
    chain = store.chain(receipt_digest)
    is_committed = receipt_digest in {t.receipt_digest for t in committed}
    _require(is_committed or chain[:-1] == committed, CHAIN,
             "neither a committed transaction nor a step on the one in force")
    target = chain[-1]
    record = target.deployment

    # the document, the problem and the lineage
    document = record.written()
    _require(written_form(document) == document, DOCUMENT, "it is not in the written form")
    _, problem = _load(document, DOCUMENT)
    found = problem_digest(problem)
    _require(record.problem_digest == found, PROBLEM,
             f"the record states {record.problem_digest}; the document gives {found}")
    lineage = sha256(record.lineage.encode("utf-8"))
    _require(record.lineage_digest == lineage, LINEAGE,
             f"the record states {record.lineage_digest}; its lineage gives {lineage}")
    if replay is not None:
        got_document, got_lineage = replay([e for t in chain for e in t.events()])
        _require(_text(got_document) == record.document, REPLAY,
                 "the event log gives another document")
        _require(_text(got_lineage) == record.lineage, REPLAY,
                 "the event log gives another lineage")

    _check_values(record, document, evidence, true_document)
    tables = _check_tables(store, record, document)
    _check_policy(store, record, tables, final)
    store._passed.add(receipt_digest)
    return CheckReport(receipt_digest, target.deployment_digest, target.receipt.sequence,
                       is_committed, record.values.mode, record.policy_kind, replay is not None,
                       final)


def _check_values(record: Deployment, document: Json, evidence: Optional[Sequence[Episode]],
                  true_document: Optional[bytes]) -> None:
    """The values computed again by their mode and compared exactly, counts included."""
    stated = record.values
    if stated.mode != FITTED:
        _require(evidence is None, EVIDENCE, f"the mode {stated.mode!r} has no evidence")
    if stated.mode != TRUE_VALUES:
        _require(true_document is None, TRUE_DOCUMENT,
                 f"the mode {stated.mode!r} has no true document")
    if stated.mode == PRIOR_MEANS:
        want = prior_values(document)
    elif stated.mode == FITTED:
        if evidence is None:
            raise DeploymentRefused(EVIDENCE, "a fitted deployment is checked on its evidence")
        found = evidence_digest(evidence)
        _require(stated.evidence_digest == found, EVIDENCE,
                 f"the record names {stated.evidence_digest}; this evidence is {found}")
        want = fitted_values(document, evidence)
    else:
        if true_document is None:
            raise DeploymentRefused(TRUE_DOCUMENT, "true values are checked on their document")
        found = sha256(true_document)
        _require(stated.true_sha256 == found, TRUE_DOCUMENT,
                 f"the record names {stated.true_sha256}; this file is {found}")
        # a value is true of the true model only: the structure must be that model's as well
        _require(written_document(*_true_pair(true_document)) == document, DOCUMENT,
                 "the document is not the true one, whose values the record states")
        want = true_values(true_document)
    differ = [f"{a.name} is {_entry(a)}, not {_entry(b)}"
              for a, b in zip(stated.parameters, want.parameters) if a != b]
    _require(stated == want, VALUES, "; ".join(differ) or "other parameters than the document's")


def _entry(p: ParameterValue) -> str:
    return str(p.value) if p.trials is None else f"{p.value} ({p.successes}/{p.trials})"


def _check_tables(store: DeploymentStore, record: Deployment, document: Json) -> Tables:
    """The tables compiled again from the document at the record's values, against the stored
    file and the two digests."""
    tables = deployment_tables(document, record.values)
    data, digest = solver_input(tables), planning_digest(tables)
    _require(record.planning_digest == digest, PLANNING,
             f"the record states {record.planning_digest}; the model gives {digest}")
    _require(record.tables_sha256 == sha256(data), TABLES,
             f"the record names the file {record.tables_sha256}; the model gives {sha256(data)}")
    _require(_read(store.blobs, record.tables_sha256, TABLES) == data, TABLES,
             "the stored file is not the model's")
    return tables


def _check_policy(store: DeploymentStore, record: Deployment, tables: Tables,
                  final: bool) -> None:
    kind = record.policy_kind
    _require(not final or kind == JULIA_BOUND, POLICY_KIND,
             f"a run on validation or final data needs a {JULIA_BOUND!r} policy, not {kind!r}")
    settings_bytes = _read(store.blobs, record.settings_digest, SETTINGS)
    settings = SolverSettings.from_json(_parse_canonical(settings_bytes, SETTINGS))
    data = _read(store.blobs, record.policy_sha256, POLICY)
    bound = read_binding(data, kind)
    for what, stated, want in (
            ("tables file", bound.tables_sha256, record.tables_sha256),
            ("planning digest", bound.planning_digest, record.planning_digest)):
        _require(stated == want, BOUND, f"the policy was solved from the {what} {stated}; the "
                                        f"deployment has {want}")
    policy = load_policy(data, kind)
    if isinstance(policy, AlphaVectorPolicy):
        _require(bound.settings_sha256 == record.settings_digest, BOUND,
                 f"the policy was solved under the settings {bound.settings_sha256}; the "
                 f"deployment has {record.settings_digest}")
        _require(dict(policy.solver) == settings.solver_block(), SOLVER,
                 f"the policy's solver block is {dict(policy.solver)}; the settings give "
                 f"{settings.solver_block()}")
        stopped = _parse(data, POLICY).get("stopped")
        if stopped is not None:
            rule = {k: stopped.get(k) for k in ("rule", "limit")}
            _require(rule == {"rule": settings.stopping_rule, "limit": settings.stopping_limit},
                     SOLVER, f"the solve was stopped by {rule}")
        try:
            policy.check(tables)
        except PolicyMismatch as error:
            raise DeploymentRefused(POLICY_CHECK, str(error)) from error
    else:
        _require(settings == QMDP_SETTINGS, SETTINGS,
                 f"a {TEST_QMDP!r} policy has the settings QMDP_SETTINGS")
        _require(data == qmdp_policy(tables), POLICY_CHECK,
                 "the file is not the QMDP solution of the deployment's tables")


# ── 11. two policies of one model ───────────────────────────────────────────────────────────
def _float_tables(tables: Tables) -> Tables:
    """The tables as the solver read them (floats)."""
    return Tables.from_json(tables.to_json())


def registered_beliefs(tables: Tables) -> Tuple[Tuple[str, Belief], ...]:
    """The registered set of beliefs on which two policies of one model are compared, a function
    of the tables alone, in floats: the initial belief; the uniform belief over the states that
    are not terminal; each of those states for certain, in table order; and the belief after one
    action and one observation of positive probability from the initial belief, by action and
    then by observation in table order."""
    t = _float_tables(tables)
    n = len(t.states)
    live = [s for s in range(n) if s not in set(t.terminals)]
    start = initial_belief(t)
    out: List[Tuple[str, Belief]] = [
        ("initial", start),
        ("uniform", tuple(1.0 / len(live) if s in set(live) else 0.0 for s in range(n)))]
    out += [(f"state {t.states[s]}", tuple(1.0 if i == s else 0.0 for i in range(n)))
            for s in live]
    out += [(f"after {t.actions[a]} -> {t.observations[o]}", update(t, start, a, o))
            for a in range(len(t.actions)) for o in range(len(t.observations))
            if observation_likelihood(t, start, a, o) > 0]
    return tuple(out)


@dataclass(frozen=True)
class PolicyComparison:
    """Two policies of one model side by side; a pair is (first, second). `value_b0` is computed
    from the alpha vectors at the tables' initial belief, `recorded_value_b0` is what the solver
    wrote. An action is the unrestricted greedy one."""
    solver: Tuple[Mapping[str, Any], Mapping[str, Any]]
    alpha_vectors: Tuple[int, int]
    value_b0: Tuple[float, float]
    recorded_value_b0: Tuple[float, float]
    actions: Tuple[Tuple[str, str, str], ...]          # belief, first's action, second's action

    @property
    def solver_differences(self) -> Tuple[str, ...]:
        first, second = self.solver
        return tuple(k for k in sorted(set(first) | set(second))
                     if k not in first or k not in second or first[k] != second[k])

    @property
    def action_differences(self) -> Tuple[Tuple[str, str, str], ...]:
        return tuple(row for row in self.actions if row[1] != row[2])

    def to_json(self) -> Json:
        return {"solver": [dict(s) for s in self.solver],
                "solver_differences": list(self.solver_differences),
                "alpha_vectors": list(self.alpha_vectors), "value_b0": list(self.value_b0),
                "recorded_value_b0": list(self.recorded_value_b0),
                "value_b0_difference": self.value_b0[1] - self.value_b0[0],
                "beliefs": len(self.actions),
                "actions": [list(row) for row in self.actions],
                "action_differences": [list(row) for row in self.action_differences]}


def compare_policies(first: AlphaVectorPolicy, second: AlphaVectorPolicy, tables: Tables,
                     beliefs: Sequence[Tuple[str, Sequence[Number]]]) -> PolicyComparison:
    """Compare two alpha-vector policies of the model of `tables` on labelled `beliefs` (the
    registered ones: `registered_beliefs`). It reports and does not judge. Both policies must
    have the lists of the tables; their `model` blocks may differ, since a policy solved before
    this phase names its tables in another way."""
    for policy in (first, second):
        found = compatibility(policy, tables)
        _require(found.compatible, POLICY_CHECK, found.reason)
    start = initial_belief(_float_tables(tables))
    names = tables.actions
    return PolicyComparison(
        solver=(dict(first.solver), dict(second.solver)),
        alpha_vectors=(len(first.alphas), len(second.alphas)),
        value_b0=(first.value(start), second.value(start)),
        recorded_value_b0=(first.value_b0, second.value_b0),
        actions=tuple((label, names[first.best_action(b)], names[second.best_action(b)])
                      for label, b in beliefs))


__all__ = [
    "BOUND", "CHAIN", "DEPLOYMENT", "DOCUMENT", "EMPTY_ROOT", "EVENT_BODY", "EVIDENCE", "FITTED",
    "JULIA_BOUND", "LINEAGE", "LOG_ROOT", "MODES", "PARENT", "PLANNING", "POINTER", "POLICY",
    "POLICY_CHECK", "POLICY_KIND", "POLICY_KINDS", "PREVIOUS_DEPLOYMENT", "PREVIOUS_ROOT",
    "PRIOR_MEANS", "PROBLEM", "QMDP_SETTINGS", "RECEIPT", "REPLAY", "RESTORES", "SETTINGS",
    "SOLVER", "TABLES", "TEST_QMDP", "TRUE_DOCUMENT", "TRUE_VALUES", "VALUES",
    "Binding", "BlobRefused", "BlobStore", "CachedPolicy", "CheckReport", "Deployment",
    "DeploymentRefused", "DeploymentStore", "ParameterValue", "PolicyCache", "PolicyComparison",
    "Receipt", "Recovery", "SolverSettings", "Transaction", "Values",
    "canonical", "check_deployment", "compare_policies", "deployment_tables", "episode_digest",
    "evidence_digest", "extend_root", "fitted_values", "load_policy", "prior_values",
    "qmdp_policy", "read_binding", "refuse_forward_reference", "registered_beliefs", "sha256",
    "solver_input", "solver_tables", "true_values", "written_form",
]
