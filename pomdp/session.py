"""The session of a unit and arm (thesis phase T15; ADR
`docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decisions 9.1 and 9.3, with 7.5, 7.7 and 8).

The session sits above the executive. It says what it needs next and is given it:

    next()       EpisodeWanted   the next episode, of a kind, under the deployment in force
                 PolicyWanted    a policy for a tables file and a settings file
                 None            the horizon is reached, or no first deployment could be made
    receive(r)   an episode as the harness separated it (`EpisodeReport`)
    deploy(p, k) the policy file that was asked for and its kind
    failed(why)  there is no policy: the look is aborted

So it calls no solver, starts no loop and holds no environment. It holds no seed: what regenerates
an episode is the harness's. It names no evaluation data. The head changes in `deploy` only, that
is between two episodes.

A look (`_look`) is the transaction of 7.5: the rule of the arm decides on the evidence so far,
the document it leads to is refitted on all of it and compiled, and one deployment is staged,
checked and published. A failure at any of these stages aborts the look and is recorded with its
stage. An error of the rule itself is a defect and is raised.

What survives an interruption, and in which order it is written:

    1  the evidence, episode by episode (`pomdp.store.EvidenceStore`)
    2  the journal of the unit: what the unit is, when it is opened; a fault with its class,
       before the episode is stored; a round, before it is asked; what the look registered,
       before its deployment is staged; a failure
    3  the transaction, by the pointer of `pomdp.deployment.DeploymentStore`

The log, the statuses, the boundary and the closures are read from the committed transactions
alone, and the ledgers, the registrations, the rounds and the failures from the journal. A new
session on the same stores continues from both: a look that was not published is decided again
from the same evidence. A round that was asked for it stays spent and is not asked again, unless
the answers are stored: then the look has the same round again (`stored_answers`).

A session continues its own unit or none. On stores that are not empty it raises, before an
episode, a policy or a round is asked for, when they are not what an interruption leaves
(`_check_stores`): the start document, the arm, its weights, the settings, the mode or the horizon
are others than the unit was opened with; the journal is missing, or a record of it that something
else tells of; the evidence is not what the looks read, or ran under other deployments than the
log has; a scheduled look was passed; or the deployment in force does not pass `check_deployment`
in the mode of this session. What nothing else tells of is not found: the stores as a whole of
another unit with the same start document and arm; an episode after the last look that was
exchanged for another or left out of both files; the end of the journal when nothing was written
after it; a failed look that is not a scheduled one, when journal and marks both went back to
before it; or the content of a journal record edited in its place. A rule is told from another by
its name, a proposer by whether there is one.

Every transaction ends with one body that is no change: the record of the look, with what it read
and what it leaves. Standard library, `shared` and `pomdp` only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
)

from shared.versioning import ModelVersion

from pomdp import changes as H
from pomdp.anytime import (
    ROUNDS,
    Entry,
    FirstAdoption,
    History,
    Ledger,
    Ledgers,
    Provenance,
    Shares,
    Slot,
)
from pomdp.bundle import planning_digest
from pomdp.compile import Tables
from pomdp.deployment import (
    FITTED,
    TRUE_VALUES,
    BlobStore,
    DeploymentStore,
    Policy,
    SolverSettings,
    Transaction,
    Values,
    canonical,
    check_deployment,
    deployment_tables,
    fitted_values,
    load_policy,
    prior_values,
    sha256,
    solver_input,
    written_form,
)
from pomdp.patch import Lineage, structure_digest
from pomdp.score import Evidence
from pomdp.store import (
    EXPLORATION,
    FAULTED,
    GREEDY,
    EvidenceStore,
    Journal,
    ObservationView,
    ObservedEpisode,
    PrivilegedEpisode,
    StoreError,
    learning_episodes,
    missing_attempts,
)

#: The horizon of a unit, the scheduled looks and the points where an event can bring one.
HORIZON = 640
SCHEDULED = (10, 20, 40, 80, 160, 320, 640)
GRID = (10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640)
#: The label of every version of the phase; the revision is the sequence number of the receipt.
LABEL = "t15"
#: The classes of a fault (decision 4).
CLASS_A, CLASS_B = "A", "B"
#: The stages at which a look can fail.
FIT, COMPILE, SOLVE, STAGE, CHECK, PUBLISH = (
    "fit", "compile", "solve", "stage", "check", "publish")
GOAL = "goal_reached"
LOOK = "look"


class SessionError(RuntimeError):
    """The session was given something it did not ask for, an episode that did not run under the
    deployment in force, or stores that are not those of its unit."""


def _agree(ok: bool, message: str) -> None:
    if not ok:
        raise SessionError(f"these are not the stores the unit left: {message}")


def kind_of(episode: int, explore: bool = True) -> str:
    """The kind of episode e, counted from 0: exploration when e is odd below 80 and when e mod 4
    is 1 from 80 on. A function of the position alone."""
    chosen = episode % 2 == 1 if episode < 80 else episode % 4 == 1
    return EXPLORATION if explore and chosen else GREEDY


# ── 1. what is asked and what is given ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class EpisodeWanted:
    position: int
    kind: str


@dataclass(frozen=True)
class PolicyWanted:
    """The two files a solver reads, as bytes."""
    tables: bytes
    settings: bytes


@dataclass(frozen=True)
class EpisodeReport:
    """An episode as the harness gives it: the public history and the privileged records, and
    what the loop ran under, that is the version label of every trace entry and the digests of
    the deployed tables and policy. `fault` is the class of the fault that ended it."""
    view: ObservedEpisode
    states: PrivilegedEpisode
    versions: Tuple[str, ...]
    tables_sha256: str
    policy_sha256: str
    fault: Optional[str] = None


@dataclass(frozen=True)
class InForce:
    """The deployment that the next episode runs under."""
    sequence: int
    digest: str
    document: Dict[str, Any]
    values: Values
    tables: Tables
    policy: Policy
    version: ModelVersion
    tables_sha256: str
    policy_sha256: str


class LookRule(Protocol):
    """What decides the structure at a look: `pomdp.changes.look`, `refit_only`, or a historical
    rule that the harness gives in the same form."""

    def __call__(self, bench: H.Bench, unit: H.Unit, history: History, number: int, *,
                 propose: Optional[H.Proposer] = None, missing: Sequence[H.Missing] = (),
                 planning: Optional[Callable[[str], str]] = None) -> H.Transaction: ...


def refit_only(bench: H.Bench, unit: H.Unit, history: History, number: int, *,
               propose: Optional[H.Proposer] = None, missing: Sequence[H.Missing] = (),
               planning: Optional[Callable[[str], str]] = None) -> H.Transaction:
    """The rule of the arm that learns values only: no change, and the status of the document."""
    head, end = bench.project(unit.log), history.end
    wrong = bench.score(head.text, history.segment(0, end)).contradictions
    return H.Transaction(unit, number, end, (), unit.closures, unit.ledgers, unit.registrations,
                         head, unit.boundary, False, H.UNRESOLVED if wrong else H.CONSISTENT, "{}")


@dataclass(frozen=True)
class Arm:
    """How a unit learns. `rule` None: nothing is learned and no look is taken. `event_looks`:
    whether a contradicted head, a rollback or a restoration brings a look between the scheduled
    ones."""
    name: str
    shares: Shares
    rule: Optional[LookRule]
    event_looks: bool
    explore: bool = True


# ── 2. what is written down ─────────────────────────────────────────────────────────────────
def ledgers_to_json(x: Ledgers) -> Dict[str, Any]:
    return {"shares": [str(x.shares.sweep), str(x.shares.proposals)], "rounds": x.rounds,
            "closed": x.closed, "ledgers": [{
                "head": y.head, "pool": y.pool, "spent": [list(s) for s in y.spent],
                "entries": [{"document": e.document, "weight": str(e.weight), "start": e.start,
                             "source": e.provenance.source, "look": e.provenance.look,
                             "slot": None if e.provenance.slot is None else list(e.provenance.slot),
                             "groups": list(e.provenance.groups)} for e in y.entries]}
                for y in x.ledgers]}


def ledgers_from_json(data: Mapping[str, Any]) -> Ledgers:
    shares = Shares(*(Fraction(s) for s in data["shares"]))
    return Ledgers(shares, tuple(Ledger(
        y["head"], shares, y["pool"], tuple(Entry(
            e["document"], Fraction(e["weight"]), e["start"], Provenance(
                e["source"], e["look"], None if e["slot"] is None else Slot(*e["slot"]),
                tuple(e["groups"]))) for e in y["entries"]),
        tuple(Slot(*s) for s in y["spent"])) for y in data["ledgers"]),
        data["rounds"], data["closed"])


def _first_from_json(data: Optional[Mapping[str, Any]]) -> Optional[FirstAdoption]:
    if data is None:
        return None
    return FirstAdoption(data["head"], tuple(data["changes"]), data["tested"], data["boundary"],
                         restarted=data["restarted"], retried=data["retried"],
                         confirmed=data["confirmed"])


def log_of(bodies: Sequence[Mapping[str, Any]]) -> H.Log:
    """The event log that the bodies of the committed transactions hold."""
    return tuple(H.Event.from_json(b) for b in bodies if b["kind"] != LOOK)


def deployed(t: Transaction, blobs: BlobStore) -> InForce:
    """What a loop needs of a committed transaction, read from its checked record."""
    d = t.deployment
    document = d.written()
    return InForce(t.receipt.sequence, t.deployment_digest, document, d.values,
                   deployment_tables(document, d.values),
                   load_policy(blobs.get(d.policy_sha256), d.policy_kind),
                   ModelVersion(t.receipt.sequence, LABEL), d.tables_sha256, d.policy_sha256)


# ── 3. a look under way ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class _Pending:
    """A deployment that waits for its policy. `transaction` is None for the first one."""
    transaction: Optional[H.Transaction]
    projection: H.Projection
    document: Dict[str, Any]
    values: Values
    tables: Tables
    status: str
    details: Dict[str, Any]


class Session:
    """One unit under one arm. The stores are given empty, or as an earlier session of the same
    unit and arm left them. `final` is passed to `check_deployment`: a run on validation or final
    data takes no policy but one the pinned solver bound. `propose` answers a round of an arm
    with an LLM reserve. `stored_answers`: whether it gives the answer of a request that was made
    before again and does not ask anew. Then a look that an interruption took before it was over is
    decided again as the same look, with the round that it had asked, and what the journal has of
    it has to come again (A.13, 3); without it that round is spent. `plan_classes`: whether an
    adoption records the planning digest of each document that the evidence does not separate from
    the adopted one."""

    def __init__(self, document: Mapping[str, Any], arm: Arm, evidence: EvidenceStore,
                 deployments: DeploymentStore, journal: Journal, settings: SolverSettings, *,
                 final: bool, first: Optional[Values] = None,
                 true_document: Optional[bytes] = None,
                 propose: Optional[H.Proposer] = None, stored_answers: bool = False,
                 horizon: int = HORIZON, plan_classes: bool = True) -> None:
        self.document = written_form(document)
        self.arm, self.horizon = arm, horizon
        self.evidence, self.deployments, self.journal = evidence, deployments, journal
        self.settings, self.final = settings, final
        self._first = prior_values(self.document) if first is None else first
        self._true_document, self._propose = true_document, propose
        self._stored_answers, self._plan_classes = stored_answers, plan_classes
        self.bench = H.Bench(self.document)
        self._pending: Optional[_Pending] = None
        self._in_force: Optional[InForce] = None
        self._recover()

    # recovery
    def _identity(self) -> Dict[str, Any]:
        """What the unit is: everything a session is given that is not a store."""
        arm, rule = self.arm, self.arm.rule
        return {
            "start": sha256(canonical(self.document)), "arm": arm.name,
            "shares": [str(arm.shares.sweep), str(arm.shares.proposals)],
            "rule": None if rule is None else getattr(rule, "__qualname__", type(rule).__name__),
            "event_looks": arm.event_looks, "explore": arm.explore, "horizon": self.horizon,
            "first": sha256(canonical(self._first.to_json())),
            "true_document": None if self._true_document is None else sha256(self._true_document),
            "settings": sha256(self.settings.dumps()), "final": self.final,
            "proposals": self._propose is not None, "stored_answers": self._stored_answers,
            "plan_classes": self._plan_classes}

    def _write(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """A record of the journal, with its place in it. Returns what a recovery reads of it."""
        self.journal.append({"n": len(self.journal), **record})
        return json.loads(canonical(record))

    def _decided(self, record: Dict[str, Any]) -> None:
        """Write what a look decided. Of a look that is decided again it is there, and is the same."""
        if not self._again:
            self._write(record)
        elif canonical(self._again.pop(0)) != canonical(record):
            raise SessionError(f"the look {record['look']} is decided again, and what it "
                               f"{record['kind']} is not the same")

    def _opened(self) -> Tuple[Dict[str, Any], ...]:
        """The journal after its first record, which says whose it is."""
        mine = {"kind": "opened", **self._identity()}
        if len(self.journal) == 0:
            _agree(len(self.evidence) == 0 and self.deployments.pointed() is None,
                   "the journal is missing")
            self._write(mine)
        records = self.journal.read()
        _agree([r.pop("n", None) for r in records] == list(range(len(records))),
               "a record of the journal is missing")
        differ = sorted(k for k in {*records[0], *mine} if records[0].get(k) != mine.get(k))
        _agree(not differ, f"the unit was opened with another {', '.join(differ)}")
        return records[1:]

    def _recover(self) -> None:
        """The unit as the committed transactions and the journal have it."""
        records = self._opened()
        try:
            self.evidence.verify()
            self._episodes = list(learning_episodes(self.evidence.view(), self.evidence.states()))
        except StoreError as error:
            _agree(False, str(error))
        self._committed = list(self.deployments.history())
        unit = H.Unit.opened(self.arm.shares)
        bodies = [b for t in self._committed for b in t.events()]
        self._looks = [b for b in bodies if b["kind"] == LOOK]
        if self._looks:
            last = self._looks[-1]
            unit = replace(unit, log=log_of(bodies), boundary=last["boundary"],
                           closures=tuple(H.Closure(**c) for c in last["closures"]),
                           status=last["status"], first=_first_from_json(last["first"]))
        self._failures: List[Dict[str, Any]] = []
        self._asked: List[Dict[str, Any]] = []
        self._faults: Dict[int, str] = {}
        self._registered: Set[int] = set()
        self._again: List[Dict[str, Any]] = []            # of a look that is to be decided again
        if self._stored_answers:
            over = {b["number"] for b in self._looks} | {
                r["look"] for r in records if r["kind"] == "failed"}
            self._again = [r for r in records if r["kind"] in ("asked", "registered")
                           and r["look"] not in over]
            before = len(records) - len(self._again)
            _agree(list(records[before:]) == self._again, "something follows a look that is not over")
            records = records[:before]
        for r in records:
            if r["kind"] == "registered":
                self._registered.add(r["look"])
                unit = replace(unit, ledgers=ledgers_from_json(r["ledgers"]), registrations=tuple(
                    H.Registration.from_json(x) for x in r["registrations"]))
            elif r["kind"] == "asked":
                self._asked.append(r)
                unit = replace(unit, ledgers=replace(
                    unit.ledgers, rounds=max(unit.ledgers.rounds, r["round"] + 1)))
            elif r["kind"] == "fault":
                self._faults[r["episode"]] = r["class"]
                unit = unit.close() if r["class"] == CLASS_B else unit
            elif r["kind"] == "failed":
                self._failures.append(r)
                if r["look"] is not None:
                    unit = replace(unit, failures=unit.failures + (H.Failure(
                        r["look"], r["reason"], r["changes"]),))
        self.unit = unit
        self._check_stores()

    def _check_stores(self) -> None:
        """Each of the stores against what the others tell of it (module docstring)."""
        n = len(self.evidence)
        published = [b["number"] for b in self._looks]
        over = published + [f["look"] for f in self._failures if f["look"] is not None]
        _agree(sorted(over) == list(range(len(over))), f"the looks {sorted(over)} are recorded")
        marks = {m.look: m for m in self.evidence.marks()}
        _agree(set(over) <= set(marks) and all(b["mark"] == marks[b["number"]].to_json()
                                               for b in self._looks), "a mark is another one")
        asked = [a["look"] for a in self._asked]
        again = {r["look"] for r in self._again}
        _agree({*asked, *again, *self._registered} <= set(marks), "a look of the journal has no mark")
        _agree(all(m.episodes == n for look, m in marks.items() if look not in over),
               "episodes follow a look whose end is not recorded")
        _agree(self.arm.rule is None or {end for end in SCHEDULED if end < n} <= {*self._taken()},
               "episodes follow a scheduled look that was not taken")
        _agree(n == 0 or bool(self._committed), "episodes and no deployment")
        ends = [b["end"] for b in self._looks]
        _agree(all(v.model == self._committed[sum(end <= v.position for end in ends)]
                   .receipt.sequence for v in self.evidence.view().episodes),
               "an episode ran under another deployment than the log has in force there")
        _agree(all(ROUNDS - b["rounds_left"] == sum(look <= b["number"] for look in asked)
                   for b in self._looks), "the rounds are not those the looks spent")
        _agree(set(asked) & set(over) <= self._registered, "a round without its registrations")
        for view, states in zip(self.evidence.view().episodes, self.evidence.states()):
            hidden = states.initial is None or len(states.complete) != len(states.steps)
            _agree(view.end != FAULTED or self._faults.get(view.position) in (
                (CLASS_B,) if hidden else (CLASS_A, CLASS_B)),
                f"the fault of episode {view.position} is not recorded")
        _agree(self.unit.closed or not any(b["closed_unit"] for b in self._looks),
               "the fault that closed the unit is not recorded")
        if self._committed:
            here = self._committed[-1]
            mode = here.deployment.values.mode
            check_deployment(
                self.deployments, here.receipt_digest,
                evidence=self._episodes[:self._looks[-1]["episodes"]] if mode == FITTED else None,
                true_document=self._true_document if mode == TRUE_VALUES else None,
                replay=self._replay, final=self.final)

    # reading
    def in_force(self) -> InForce:
        """The deployment in force, read from its checked record."""
        if not self._committed:
            raise SessionError("no deployment is in force")
        t = self._committed[-1]
        if self._in_force is None or self._in_force.digest != t.deployment_digest:
            self._in_force = deployed(t, self.deployments.blobs)
        return self._in_force

    @property
    def looks(self) -> Tuple[Dict[str, Any], ...]:
        """The records of the published looks."""
        return tuple(self._looks)

    @property
    def failures(self) -> Tuple[Dict[str, Any], ...]:
        """The records of the failed ones, a failed first deployment included."""
        return tuple(self._failures)

    @property
    def fault_affected(self) -> bool:
        return self.unit.closed

    @property
    def faults(self) -> Dict[int, str]:
        """The class of every recorded fault, by the place of its episode."""
        return dict(self._faults)

    @property
    def cut_round(self) -> Optional[int]:
        """The round of a look that an interruption took before it was over, while it is to be asked
        again."""
        return next((int(r["round"]) for r in self._again if r["kind"] == "asked"), None)

    def _taken(self) -> List[int]:
        """The numbers of episodes at which a look was taken, published or not."""
        return [b["end"] for b in self._looks] + [
            f["end"] for f in self._failures if f["look"] is not None]

    # what is needed next
    def next(self) -> Union[EpisodeWanted, PolicyWanted, None]:
        if self._pending is None:
            if not self._committed:
                if self._failures:
                    return None
                self._open()
            elif self._due():
                self._look()
        if self._pending is not None:
            return PolicyWanted(solver_input(self._pending.tables), self.settings.dumps())
        if not self._committed:
            return None
        position = len(self.evidence)
        if position >= self.horizon:
            return None
        return EpisodeWanted(position, kind_of(position, self.arm.explore))

    def _due(self) -> bool:
        n = len(self.evidence)
        if self.arm.rule is None or n in self._taken():
            return False
        if n in SCHEDULED:
            return True
        if n not in GRID or not self.arm.event_looks:
            return False
        if self._looks and self._looks[-1]["rolled_back"]:
            return True
        head = self.bench.project(self.unit.log)
        return bool(self.bench.score(head.text, self._history().segment(0)).contradictions)

    def _history(self) -> History:
        return History(self.bench.start, self._episodes)

    # episodes
    def receive(self, report: EpisodeReport) -> None:
        """Take the next episode. It must have run under the deployment in force and nothing
        else (gate item 10)."""
        wanted, here = self.next(), self.in_force()
        view, states = report.view, report.states
        if not isinstance(wanted, EpisodeWanted) or (view.position, view.kind) != (
                wanted.position, wanted.kind):
            raise SessionError(f"asked for {wanted}, given episode {view.position} ({view.kind})")
        found = {*report.versions, str(here.version)}
        if len(report.versions) < len(states.complete):
            raise SessionError(f"{len(states.complete)} steps and {len(report.versions)} versions")
        if found != {str(here.version)} or view.model != here.sequence:
            raise SessionError(f"the trace carries the versions {sorted(found)} and the view "
                               f"model {view.model}; {here.version} is in force")
        if (report.tables_sha256, report.policy_sha256) != (here.tables_sha256,
                                                            here.policy_sha256):
            raise SessionError("the episode ran under other tables or another policy")
        hidden = states.initial is None or len(states.complete) != len(states.steps)
        if report.fault not in (None, CLASS_A, CLASS_B) or (hidden and report.fault != CLASS_B) \
                or (report.fault is not None) != (view.end == FAULTED):
            raise SessionError(f"a fault of class {report.fault!r} with the end {view.end!r} and "
                               f"{'an incomplete' if hidden else 'a complete'} record")
        if report.fault is not None and self._faults.get(view.position) not in (
                CLASS_B, report.fault):
            self._write({"kind": "fault", "class": report.fault, "episode": view.position})
            self._faults[view.position] = report.fault
        if report.fault == CLASS_B:
            self.unit = self.unit.close()
        self.evidence.append(view, states)
        if states.initial is not None:
            self._episodes += learning_episodes(ObservationView((view,)), [states])

    def _triggered(self) -> bool:
        """The trigger of a round: since the last look, an episode with a discrepancy, or a
        greedy one that ended without the goal."""
        since = max([n for n in self._taken() if n < len(self.evidence)], default=0)
        return any(e.kind == GREEDY and e.end != GOAL or any(s.discrepancies for s in e.steps)
                   for e in self.evidence.view().episodes[since:])

    # looks
    def _open(self) -> None:
        """The first deployment: the start document at its declared prior means, or at the values
        the caller gives (the arm that deploys the true model)."""
        head = self.bench.project(())
        self._prepare(None, head, lambda _: self._first, H.CONSISTENT, {})

    def _look(self) -> None:
        """Steps 1 to 8 of 7.5: decide, write down what is durable, refit and compile."""
        rule, end = self.arm.rule, len(self.evidence)
        assert rule is not None
        number = len(self._taken())
        mark = self.evidence.mark(number)
        history, triggered = self._history(), self._triggered()
        asks = triggered and self._propose is not None and all(
            a["look"] != number for a in self._asked)
        evidence = history.segment(0)

        def planning(text: str) -> str:
            document = json.loads(text)
            try:
                return planning_digest(deployment_tables(
                    document, fitted_values(document, self._episodes)))
            except Exception as error:           # a record only: it stops no look
                return f"refused: {type(error).__name__}: {error}"
        t = rule(self.bench, self.unit, history, number,
                 propose=self._asking(number) if asks else None,
                 missing=[H.Missing(*m) for m in missing_attempts(self.evidence.states())],
                 planning=planning if self._plan_classes else None)
        asked = any(a["look"] == number for a in self._asked)
        if t.ledgers != self.unit.ledgers or t.registrations != self.unit.registrations \
                or asked and number not in self._registered:
            self._registered.add(number)
            self._decided({
                "kind": "registered", "look": number, "ledgers": ledgers_to_json(t.ledgers),
                "registrations": [r.to_json() for r in t.registrations]})
        if self._again:
            raise SessionError(f"the look {number} is decided again without the "
                               f"{self._again[0]['kind']} of before")
        now = H.statuses(t.log)
        rolled = [e.refers for e in t.events if e.status == H.ROLLED_BACK]
        details = {
            "number": number, "end": end, "episodes": len(self._episodes),
            "mark": mark.to_json(), "triggered": triggered,
            "asked": asked, "rounds_left": ROUNDS - t.ledgers.rounds,
            "segment_closed": t.segment_closed, "rolled_back": bool(rolled),
            "closed_unit": self.unit.closed,
            "statuses": {str(n): s for n, s in sorted(now.items())},
            "contradicted": self.bench.score(t.projection.text, evidence).contradictions,
            "restored": [n for n in rolled if n is not None
                         and t.log[n].kind == H.WITHDRAW], "audit": json.loads(t.audit)}
        self._prepare(t, t.projection, lambda d: fitted_values(d, self._episodes), t.status,
                      details)

    def _asking(self, number: int) -> H.Proposer:
        propose = self._propose
        assert propose is not None

        def ask(lineage: Lineage, evidence: Evidence, round_: int
                ) -> Sequence[Optional[Sequence[Any]]]:
            record = {"kind": "asked", "look": number, "round": round_,
                      "rounds_left": ROUNDS - round_ - 1,
                      "head": structure_digest(lineage.document())}
            self._decided(record)
            self._asked.append(record)
            return propose(lineage, evidence, round_)
        return ask

    def _prepare(self, t: Optional[H.Transaction], head: H.Projection,
                 values: Callable[[Dict[str, Any]], Values], status: str,
                 details: Dict[str, Any]) -> None:
        document, stage = head.document(), FIT
        try:
            fitted = values(document)
            stage = COMPILE
            tables = deployment_tables(document, fitted)
        except Exception as error:               # whatever it is, the look is aborted with it
            self._abort(t, stage, error)
            return
        self._pending = _Pending(t, head, document, fitted, tables, status, details)

    # deployment
    def failed(self, reason: str) -> None:
        """The solver gave no policy."""
        self._abort(self._waiting().transaction, SOLVE, reason)

    def _waiting(self) -> _Pending:
        if self._pending is None:
            raise SessionError("no policy was asked for")
        return self._pending

    def _abort(self, t: Optional[H.Transaction], stage: str, error: Union[str, Exception]) -> None:
        """7.7: the look is over, and the unit is what it was with the durable state kept. The
        journal keeps what the look had decided (A.10, 2)."""
        reason = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        record: Dict[str, Any] = {"kind": "failed", "look": None, "end": len(self.evidence),
                                  "stage": stage, "reason": f"{stage}: {reason}", "changes": 0,
                                  "status": None, "decided": None}
        if t is not None:
            self.unit = H.abort(self.unit, t, record["reason"])
            last = self.unit.failures[-1]
            record.update(look=last.look, changes=last.changes, status=t.status,
                          decided=H.decided(self.bench, t))
        self._failures.append(self._write(record))
        self._pending = None

    def deploy(self, policy: bytes, kind: str) -> bool:
        """Step 9: stage the transaction, check it from its files, and move the pointer. Whether
        it is in force; a failure is recorded and leaves the deployment before it."""
        p = self._waiting()
        t, unit, stage = p.transaction, self.unit, STAGE
        staged: Optional[Transaction] = None
        try:
            before = self.deployments.in_force()
            bodies: List[Dict[str, Any]] = []
            restores = None
            if t is not None:
                unit = H.publish(self.bench, self.unit, t)
                record = {"kind": LOOK, **p.details, "boundary": unit.boundary,
                          "status": unit.status,
                          "closures": [c.to_json() for c in unit.closures],
                          "first": None if unit.first is None else unit.first.to_json()}
                bodies = [{**b, **before} for b in (*(e.to_json() for e in t.events), record)]
                restores = self._restores(t, p.details["restored"])
            staged = self.deployments.stage(
                bodies, document=p.document, lineage=p.projection.to_json(), values=p.values,
                tables=p.tables, settings=self.settings, policy=policy, policy_kind=kind,
                version=str(ModelVersion(len(self._committed) + 1, LABEL)), status=p.status,
                restores=restores)
            stage = CHECK
            check_deployment(
                self.deployments, staged.receipt_digest,
                evidence=None if t is None else self._episodes,
                true_document=self._true_document if t is None else None, replay=self._replay,
                final=self.final)
            stage = PUBLISH
            self.deployments.publish(staged)
        except Exception as error:
            if staged is None or self.deployments.pointed() != staged.receipt_digest:
                self._abort(t, stage, error)
                return False
        assert staged is not None
        self._committed.append(staged)
        self._looks += [b for b in staged.events() if b["kind"] == LOOK]
        self.unit, self._pending = unit, None
        return True

    def _replay(self, bodies: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any],
                                                                    Dict[str, Any]]:
        """The document and the lineage that the bodies of the log stand for, computed from the
        start document and from nothing this session holds."""
        found = H.Bench(self.document).project(log_of(bodies))
        return found.document(), found.to_json()

    def _restores(self, t: H.Transaction, withdrawals: Sequence[int]) -> Optional[str]:
        """For a look that takes a withdrawal back: the deployment that was in force when the
        withdrawal opened, which its event names. When no other change came after it, the document
        is again the one the withdrawal replaced (7.6, by sha256)."""
        for earlier in self._committed:
            for b in earlier.events():
                if b["kind"] == H.WITHDRAW and b["number"] in withdrawals:
                    others = any(e.kind != H.STATUS and e.number > b["number"] for e in t.log)
                    if not others and t.projection.sha256 != b["details"]["before"]:
                        raise SessionError(f"the withdrawal {b['number']} is taken back, and the "
                                           f"document is not the one it replaced")
                    named: Optional[str] = b["previous_deployment"]
                    return named
        return None


__all__ = [
    "Arm", "CLASS_A", "CLASS_B", "EpisodeReport", "EpisodeWanted", "GRID", "HORIZON", "InForce",
    "LABEL", "LOOK", "LookRule", "PolicyWanted", "SCHEDULED", "Session", "SessionError",
    "deployed", "kind_of", "ledgers_from_json", "ledgers_to_json", "log_of",
    "refit_only",
]
