"""Phase T14, the verified path to gate G-H (not a test module). ADR
`docs/decisions/T14_HYBRID_PROPOSALS.md`, Amendment 6, defects D1 and D2.

    python -B -m tests.t14_integrity --given 1=met 2=met 3=met 4=met

prints what was compared and then the gate, or the first check that fails and exits with status 1.
The gate of T14 is read here. `tests.t14_runs --gate` reads the stored facts as they are and stays
for the replay of the frozen protocol.

    verified(place)          every check below on the two result files: their facts and the counts
    gate(place, given)       `verified`, then `tests.t14_eval.gate`, then `check_no_case`
    judged_set(...)          `check_raw`, `check_answers` and `check_order`, then
                             `tests.t14_runs.judged_set`: for an evaluation

What is compared, record by record and in order; the first difference is an `Inconsistent`, which
names the check, the file, the record and the two values.

    `tests.t14_runs.opened_for`, `stored_for`   the hashes of the frozen modules, the protocol, the
                      start documents, the stored replies and their header
    `check_published`  the bytes of the five result files with those committed at `eefeed4`
    `check_live`      the lines of the live run with the rows of the plan, their answers with the
                      stored requests
    `check_raw`       the raw block of a set with the protocol's rows and with the live run: every
                      row, run, request and applied patch
    `check_answers`   the readings and the alternatives of every round with the stored answers, read
                      again on the model the round names; the documents of a run with its patches
    `check_order`     whether the order accepts an alternative with its answer on the training
                      evidence of the run, asked again; and so for the patches of every arm but L
    `check_facts`     the facts of the evaluation with the raw block: every run, decision, request,
                      first patch and tie group
    `check_report`    the stored report with the one computed from the facts
    `check_no_case`   "no case" in item 6 with the raw alternatives

What this does not prove. The checks replay no run and open neither the true model nor a test
episode. Nothing but the published sha256 protects these values, when each is changed the same way
in every place that holds it:

- what needs the truth or a test episode. Of a run: the family and prior flags, the held-out
  measures, the elements added and removed, `written_back`, the class of the target and its members,
  `error`; the group of its start; the sharing flag of a patch. Of a first patch: `written_back`. Of
  a tie group: `recovers` and `before`. Of a decision: its test verdict, unless both documents have
  a measure from a run or the oracle;
- what needs the statistical sweep. Of a step: whether the statistical proposer offers a patch that
  the LLM offers, the pool of an arm with that proposer, `tied`, `one class`, and which patches tie
  with the applied one. Of arm S, which the live run does not hold: that its patches are the ones
  the learner chooses, and that it stops where the learner stops. That the order accepts them and
  that they give its documents is checked;
- what needs the learner's report: `said` and the labels;
- what needs T10's tests: whether they flag the last model of a run;
- what needs the prompt: which part of the evidence a round was asked with (`evidence`); and the
  model of a later round without alternatives, where the run has other patches around it and no
  other run asked the same request (the published files hold no such round).

That the runs replay from the stored answers and that the facts follow from the truth is shown by
the regeneration (`tests.t14_runs --raw`, `--evaluate` with `--out`), not here.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import re
import sys
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pomdp import hybrid as H
from pomdp import patch as P
from pomdp import score as S
from pomdp.generation import canonical_key
from tests import t13_eval as E
from tests import t13_runs as T13
from tests import t14_eval as T
from tests import t14_runs as R

Json = Dict[str, Any]

#: The result files as committed at `eefeed4`: the sha256 of their bytes.
PUBLISHED: Mapping[str, str] = {
    "development.json": "e4e20b53fb2903021f5cf5eac221a37273fe9f27bf987e33be62ff38f66582a5",
    "final_generated.json": "d24fa2bf1abc7a8b8ad3339aeea37ce00b2fad192fe86b58ebc800cf3663af36",
    "final_wedge.json": "46435d541a80fcc1518636954ecac230a6e9366bd28dc5380f04894c802709a2",
    "protocol.json": "7d07cc73e5e56ab8e7516d8e8e9080f058708252ae9cdb130df5602b4b8b1b31",
    "validation.json": "099d4119801bc402ba66bd42b3e6e0dd9ef259db08a2a749b0e1ea5175aeb4ca"}



class _Nothing:
    """Stands for a record that is not there, and equals no value a file can hold."""

    def __repr__(self) -> str:
        return "nothing"


NOTHING = _Nothing()
#: The evidence sets, each at a size, that a recomputation is restricted to; None: all.
Only = Optional[AbstractSet[Tuple[str, int]]]
#: The arms and who may propose what they apply.
PROPOSERS: Mapping[str, Tuple[Tuple[str, ...], ...]] = {
    "S": ((H.STATISTICAL,),), "L": ((H.LLM,),), "LS": ((H.LLM,),),
    **{arm: ((H.STATISTICAL,), (H.LLM,), (H.STATISTICAL, H.LLM)) for arm in ("H", "HT")}}
#: The kinds of a round's requests, in order, and what names a row in a line of the live run.
KINDS = ["repair", "repair_revise"]
NAMED = ("stage", "set", "start", "evidence", "size")


class Inconsistent(R.Refused):
    """Two values that must be one are not: the check, the file, the record and both values."""

    def __init__(self, check: str, file: str, record: str, found: Any, wanted: Any) -> None:
        def cut(x: Any) -> str:
            text = repr(x)
            return text if len(text) <= 300 else f"{text[:300]}..."
        super().__init__(f"{file}: {check}: {record}: {cut(found)}, not {cut(wanted)}")
        self.check, self.file, self.record = check, file, record
        self.found, self.wanted = found, wanted

    def __reduce__(self) -> Any:                           # it comes back from another process
        return Inconsistent, (self.check, self.file, self.record, self.found, self.wanted)


def _same(check: str, file: str, record: str, found: Any, wanted: Any) -> None:
    if found != wanted:
        raise Inconsistent(check, file, record, found, wanted)


def _sequence(check: str, file: str, what: str, found: Iterable[Any], wanted: Iterable[Any]
              ) -> None:
    """Two sequences are equal: as long, and the same record in every place."""
    for k, (x, y) in enumerate(itertools.zip_longest(found, wanted, fillvalue=NOTHING)):
        _same(check, file, f"{what} {k}", x, y)


def _read(file: str, what: str, act: Callable[[], Any]) -> Any:
    """What `act` reads, or the refusal of a block that has not the form it reads."""
    try:
        return act()
    except (IndexError, KeyError, StopIteration, TypeError, ValueError) as e:
        raise Inconsistent("form", file, what, f"{type(e).__name__}: {e}",
                           "as `tests.t14_runs` writes it") from None


def _file(rows: Sequence[R.Row]) -> str:
    return R.RAW[rows[0].set.lower()]


def _named(run: Json, row: R.Row) -> str:
    return f"arm {run['arm']} on {row.key}"


def _final(run: Json, start: str) -> str:
    """The sha256 of the document a run ends with."""
    return run["documents"][-1] if run["documents"] else start


# ── the live run ────────────────────────────────────────────────────────────────────────────
def check_live(rows: Sequence[R.Row], stored: R.Stored) -> None:
    """`rows`: those of the whole plan. The run finished, its lines are every row in every LLM arm
    in the plan's order, and the answers of a line are the stored answers of its requests."""
    file = f"{R.REPLIES}/{stored.name}{R.RUNS}"
    _same("the live run", file, "finished", stored.finished, True)
    _sequence("the live run", file, "line",
              [{k: x[k] for k in (*NAMED, "arm")} for x in stored.runs],
              [{**r.named(), "arm": arm} for r in rows for arm in R.LLM_ARMS])
    said = {k: R.text_sha(x["answer"]) for k, x in stored.by_key.items() if x["answer"] is not None}
    for row, line in zip((r for r in rows for _ in R.LLM_ARMS), stored.runs):
        _same("the live run", file, f"the answers of {line['arm']} on {row.key}", line["answers"],
              [said[q, row.sample] for q in line["requests"] if (q, row.sample) in said])


# ── the raw block ───────────────────────────────────────────────────────────────────────────
def check_raw(rows: Sequence[R.Row], starts: Sequence[Json], raw: Json, stored: R.Stored) -> None:
    """The raw block of a set. `rows` are the protocol's rows of the set in its order, `starts` its
    list of the set's start documents, `stored` the live run."""
    file = _file(rows)
    _same("the live run of the raw block", file, "live run", raw["live run"], {
        "finished": stored.finished, "stopped": stored.stopped, "runs made": len(stored.runs),
        "calls": stored.calls, "files": dict(stored.sha256), "versions": stored.header["versions"]})
    _sequence("rows", file, "row", raw["rows"],
              [[r.stage, *r.key, r.sample, r.size] for r in rows])
    for name, columns in (("request", R.REQUEST_COLUMNS), ("run", R.RUN_COLUMNS)):
        _same("columns", file, f"{name} columns", raw[f"{name} columns"], list(columns))
        for k, x in enumerate(raw[f"{name}s"]):
            _same("columns", file, f"the values of {name} {k}", len(x), len(columns))
    _sequence("requests", file, "request", raw["requests"],         # in the order they were sent
              [[{**x, "seconds": R.spent(x)}.get(c) for c in R.REQUEST_COLUMNS]
               for x in stored.requests if x["set"] == rows[0].set])
    runs: List[Json] = _read(file, "the raw block", lambda: R.read_raw(raw))
    _sequence("the order of the runs", file, "the row and the arm of run",
              ((x["row"], x["arm"]) for x in runs),
              ((k, arm) for k in range(len(rows)) for arm in T.ARMS))
    _check_use(file, rows, raw, runs)
    sha256 = {s["id"]: s["sha256"] for s in starts}
    listed = [x for x in stored.runs if x["set"] == rows[0].set]
    _same("a run and its live run", file, "the number of lines of the set", len(listed),
          len(rows) * len(R.LLM_ARMS))
    lines = iter(listed)
    said: Dict[Any, Any] = {}
    for run in runs:
        row, patches = rows[run["row"]], tuple(run["patches"])
        if run["arm"] != R.S_ARM:
            _check_line(file, row, run, next(lines), sha256[row.start])
        _check_steps(file, row, run)
        for what, key, value in (
                ("documents", (row.start, patches), run["documents"]),
                ("report", (*row.key, patches), run["said"]),
                ("tests", (*row.key, patches, run["arm"] == R.S_ARM), run["flagged at the end"])):
            _same("one lineage, one report", file, f"the {what} of {_named(run, row)}", value,
                  said.setdefault((what, key), value))


def _check_use(file: str, rows: Sequence[R.Row], raw: Json, runs: Sequence[Json]) -> None:
    """Every request is used by a run, and every run uses the sample number of its row."""
    used = set()
    for run in runs:
        for r in run["rounds"]:
            for q in r["requests"]:
                _same("requests", file, f"the sample number of a request of "
                                        f"{_named(run, rows[run['row']])}", q["sample"],
                      rows[run["row"]].sample)
                used.add((q["request_sha256"], q["sample"]))
    for x in raw["requests"]:
        if (x[0], x[1]) not in used:
            raise Inconsistent("requests", file, f"the runs that use request {x[0][:16]}, sample "
                                                 f"{x[1]}", NOTHING, "a run")


def _check_line(file: str, row: R.Row, run: Json, line: Json, start: str) -> None:
    """A run of an LLM arm with its line of the live run."""
    check, who = "a run and its live run", _named(run, row)
    asked = [q for r in run["rounds"] for q in r["requests"]]
    for name, found, wanted in (
            ("row and arm", {**row.named(), "arm": run["arm"]},
             {k: line[k] for k in (*NAMED, "arm")}),
            ("requests", [q["request_sha256"] for q in asked], line["requests"]),
            ("number of readings", sum(len(r["readings"]) for r in run["rounds"]),
             len(line["answers"])),
            ("patches", run["patches"], [R.localized(canonical_key(x), line["entries"][:k])
                                         for k, x in enumerate(line["operations"])]),
            ("final document", _final(run, start), line["document"]),
            ("end", run["end"], line["end"]), ("incomplete", run["incomplete"],
                                                line["incomplete"])):
        _same(check, file, f"{name} of {who}", found, wanted)


def _check_steps(file: str, row: R.Row, run: Json) -> None:
    """The rounds and the applied patches of a run, with each other."""
    check, arm, who = "proposers", run["arm"], _named(run, row)
    n = len(run["patches"])
    _same("patches", file, f"the documents and the steps of {who}",
          (len(run["documents"]), len(run["steps"])), (n, n))
    applied: Dict[int, List[int]] = {}
    at = 0
    for k, r in enumerate(run["rounds"], 1):
        _same("rounds", file, f"the kinds of the requests of round {k} of {who}",
              [q["kind"] for q in r["requests"]], KINDS[:len(r["requests"])])
        _same("rounds", file, f"the readings of round {k} of {who}", len(r["readings"]),
              sum(q["no answer"] is None for q in r["requests"]))
        _same("rounds", file, f"the valid alternatives of round {k} of {who}",
              len(r["alternatives"]), r["readings"][-1][0] if r["readings"] else 0)
        if not at <= r["patches before"] <= n:
            raise Inconsistent("rounds", file, f"the patches before round {k} of {who}",
                               r["patches before"], f"{at} to {n}")
        at = r["patches before"]
        if r["applied"] is not None:
            applied[at] = [k, r["applied"]]
            at += 1
    if arm == R.S_ARM:
        _same("rounds", file, f"what a run without an LLM says, {who}",
              (run["rounds"], run["flagged at the end"], run["incomplete"], run["end"]),
              ([], None, None, H.PATCH_LIMIT if n >= H.PATCHES else H.NOTHING_BETTER))
    _same(check, file, f"the patches of {who} that a round names", applied,
          {k: s["alternative"] for k, s in enumerate(run["steps"]) if s["alternative"] is not None})
    for k, (s, document) in enumerate(zip(run["steps"], run["documents"])):
        what, who_may = f"patch {k} of {who}", PROPOSERS[arm]
        if tuple(s["proposers"]) not in who_may:
            raise Inconsistent(check, file, what, s["proposers"], who_may)
        _same(check, file, f"{what}, proposed by {s['proposers']}, names an alternative",
              s["alternative"] is not None, H.LLM in s["proposers"])
        valid = {(number, a[0]): a for number, r in enumerate(run["rounds"], 1)
                 if r["patches before"] == k for a in r["alternatives"]}
        if s["alternative"] is None:
            _same(check, file, f"{what}, that no alternative gives its document",
                  [list(x) for x, a in valid.items() if a[2] == document], [])
        else:
            a = valid.get(tuple(s["alternative"]), (None, None, None, None))
            if arm in ("L", "LS"):
                _same("pool", file, f"the pool of {what}", s["pool"],
                      sum(number == s["alternative"][0] for number, _ in valid))
            _same(check, file, f"the document of {what} by alternative {s['alternative']}", a[2],
                  document)
            if arm != "L":
                _same(check, file, f"the order accepts alternative {s['alternative']}, {what}",
                      a[3], True)
        by = (None if arm == "L" else H.NO_PREFERENCE if len(s["group"]) == 1 else
              H.LLM if arm == "HT" and H.LLM in s["proposers"] else H.CANONICAL_JSON)
        _same("preference", file, f"what chose {what}", s["preference"], by)
        if arm != "L":
            _same("preference", file, f"the applied member of the tie group of {what}",
                  s["group"][s["applied"]:][:1], [run["patches"][k]])


# ── the answers read again, and the order asked again ───────────────────────────────────────
class _Lineages:
    """The lineages of one start document by the patches applied to it, each made once."""

    def __init__(self, document: Json) -> None:
        self._made: Dict[Tuple[str, ...], P.Lineage] = {(): P.open_lineage(document)}

    def __call__(self, patches: Tuple[str, ...]) -> P.Lineage:
        if patches not in self._made:
            before = self(patches[:-1])
            self._made[patches] = P.commit(before, self.applied(patches[:-1], patches[-1]),
                                           P.PatchStamp("check", "tests.t14_integrity"))
        return self._made[patches]

    def applied(self, patches: Tuple[str, ...], operations: str) -> P.Applied:
        """Stored operations on the model after `patches`; `@k.` stands for the id of patch k."""
        before = self(patches)
        ids = [e.id for e in before.entries]
        text = re.sub(r"@(\d+)\.", lambda m: f"{ids[int(m[1])]}.", operations)
        return P.apply(before, [P.operation_from_json(op) for op in json.loads(text)])


@dataclasses.dataclass(frozen=True)
class _Task:
    """Runs to look at again, with their rows: from one start document for `_read_again`, on one
    evidence set at one size for `_judge_again`; `answers` by request and sample number."""
    file: str
    source: R.Source
    allow: Optional[str]
    runs: Tuple[Tuple[R.Row, Json], ...]
    answers: Mapping[Tuple[str, int], str] = dataclasses.field(default_factory=dict)

    def document(self, row: R.Row) -> Json:
        return next(i.document for i in R.starts_of(self.source, row.unit_number, self.allow)
                    if i.start.id == row.start)


def _tasks(rows: Sequence[R.Row], raw: Json, plan: R.Plan, opened: FrozenSet[str], only: Only,
           key: Callable[[R.Row], Any]) -> List[_Task]:
    source = plan.source(rows[0].set)
    groups: Dict[Any, List[Tuple[R.Row, Json]]] = {}
    for run in R.read_raw(raw):
        row = rows[run["row"]]
        if only is None or (row.evidence, row.size) in only:
            groups.setdefault(key(row), []).append((row, run))
    return [_Task(_file(rows), source, R.token(source, opened), tuple(own))
            for own in groups.values()]


def check_answers(rows: Sequence[R.Row], raw: Json, stored: R.Stored, plan: R.Plan,
                  opened: FrozenSet[str], workers: int, only: Only = None) -> int:
    """Every stored answer, read again by `pomdp.hybrid.read_answer` on the model its round names,
    gives the readings and the alternatives of the raw block; and the patches of every run, arm S
    included, give its documents from its start document. It needs neither the truth nor an episode.
    How many readings were compared; `only`: some evidence sets, for a test."""
    tasks = _tasks(rows, raw, plan, opened, only, lambda row: row.start)
    models: Dict[Any, Any] = {}
    for task in tasks:
        for row, run in task.runs:
            path = [("the start", row.start), *run["documents"]]
            for number, r in enumerate(run["rounds"], 1):
                if number == 1:
                    _same("answers", task.file, f"the patches before round 1 of {_named(run, row)}",
                          r["patches before"], 0)
                for q in r["requests"]:
                    model = path[r["patches before"]]
                    _same("answers", task.file, f"the model of a request of round {number} of "
                                                f"{_named(run, row)}", model,
                          models.setdefault((q["request_sha256"], q["sample"]), model))
    said = {k: x["answer"] for k, x in stored.by_key.items() if x["answer"] is not None}
    tasks = [dataclasses.replace(t, answers={
        k: said[k] for _, run in t.runs for r in run["rounds"] for q in r["requests"]
        for k in [(q["request_sha256"], q["sample"])] if k in said}) for t in tasks]
    return sum(R.in_order(_read_again, tasks, workers))


def _read_again(task: _Task) -> int:
    made = _Lineages(task.document(task.runs[0][0]))
    read: Dict[Any, H.Reading] = {}
    count = 0
    for row, run in task.runs:
        who, patches = _named(run, row), tuple(run["patches"])
        path = _read(task.file, f"the patches of {who}",
                     lambda: [made(patches[:k]) for k in range(len(patches) + 1)])
        _same("documents", task.file, f"the documents that the patches of {who} give",
              run["documents"], [R.text_sha(x.text) for x in path[1:]])
        for number, r in enumerate(run["rounds"], 1):
            at, own = r["patches before"], []
            for q in r["requests"][:len(r["readings"])]:
                answer = task.answers[q["request_sha256"], q["sample"]]
                if (answer, patches[:at]) not in read:
                    read[answer, patches[:at]] = H.read_answer(answer, path[at])
                own.append(read[answer, patches[:at]])
            _same("answers", task.file, f"the readings of round {number} of {who}", r["readings"], [
                [len(x.valid), x.no_repair, [y.kind for y in (
                    x.refusal, *(a.refusal for a in x.alternatives)) if y is not None]]
                for x in own])
            _same("answers", task.file, f"the alternatives of round {number} of {who}",
                  [a[:3] for a in r["alternatives"]],
                  [[a.position, R.localized(a.key, [e.id for e in path[at].entries]),
                    R.text_sha(a.document or "")] for x in own[-1:] for a in x.valid])
            count += len(own)
    return count


def check_order(rows: Sequence[R.Row], raw: Json, plan: R.Plan, opened: FrozenSet[str],
                workers: int, only: Only = None) -> int:
    """Whether the order accepts an alternative, asked again for every alternative of every arm: on
    the training evidence of its run, against the run's own start model, as the search asks it. The
    applied patches of the arms that score, S among them, are ones the order accepts. It needs
    neither the truth nor a test episode. How many verdicts were compared; `only`: some evidence
    sets, for a test."""
    return sum(R.in_order(_judge_again, _tasks(
        rows, raw, plan, opened, only, lambda row: (row.evidence, row.size)), workers))


def _judge_again(task: _Task) -> int:
    if not any(r["alternatives"] for _, run in task.runs for r in run["rounds"]) and not any(
            run["patches"] for _, run in task.runs):
        return 0
    first = task.runs[0][0]
    episodes = R.episodes_of(task.source, first.unit_number, first.seed, first.size, task.allow)
    evidence: Optional[S.Evidence] = None
    count = 0
    for row, own in itertools.groupby(task.runs, key=lambda x: x[0]):
        document = task.document(row)
        if evidence is None:                      # it serves every model of the interface
            evidence = S.Evidence(S.start_model(document), episodes)
        bench, made = H.Bench(document, evidence), _Lineages(document)
        verdicts: Dict[Any, bool] = {}

        def accepts(patches: Tuple[str, ...], operations: str) -> bool:
            if (patches, operations) not in verdicts:
                verdicts[patches, operations] = S.better(
                    bench.score(made.applied(patches, operations).text),
                    bench.score(made(patches).text), R.FACTOR)
            return verdicts[patches, operations]
        for _, run in own:
            who, patches = _named(run, row), tuple(run["patches"])
            for number, r in enumerate(run["rounds"], 1):
                for position, operations, _, accepted in r["alternatives"]:
                    _same("order", task.file, f"whether the order accepts alternative {position} "
                                              f"of round {number} of {who}", accepted,
                          accepts(patches[:r["patches before"]], operations))
                    count += 1
            for k, operations in enumerate(patches if run["arm"] != "L" else ()):
                _same("order", task.file, f"whether the order accepts patch {k} of {who}", True,
                      accepts(patches[:k], operations))
                count += 1
    return count


# ── the facts of the evaluation ─────────────────────────────────────────────────────────────
def check_facts(rows: Sequence[R.Row], starts: Sequence[Json], raw: Json, facts: Json) -> R.Judged:
    """The facts of a set with its raw block, in the order the evaluation writes them: the runs by
    row and arm, everything else by evidence set and size, then by row, arm and round. The facts as
    read."""
    file = _file(rows)
    _same("form", file, "the parts of the facts", sorted(facts),
          sorted(f.name for f in dataclasses.fields(R.Judged)))
    x: R.Judged = _read(file, "the facts", lambda: R.decoded(R.Judged, facts))
    runs, listed = R.read_raw(raw), {s["id"]: s for s in starts}
    n = len(T.ARMS)
    groups: Dict[Tuple[str, int], List[Tuple[R.Row, List[Json]]]] = {}
    for k, row in enumerate(rows):
        groups.setdefault((row.evidence, row.size), []).append((row, runs[k * n:k * n + n]))
    own = [(row, run) for group in groups.values() for row, of in group for run in of]

    _sequence("the facts of the runs", file, "run", map(_run_of_facts, x.runs),
              (_run_of_raw(rows[r["row"]], r, listed) for r in runs))
    _sequence("the facts of the requests", file, "request", x.requests,
              (q for row, run in own for q in _requests_of_raw(row, run)))
    _sequence("the facts of the decisions", file, "decision", (
        (d.role, d.unit, d.evidence, d.size, d.before, d.after, d.accepted) for d in x.decisions),
        (d for row, run in own for d in _decisions_of_raw(row, run, listed[row.start]["sha256"])))
    _sequence("the facts of the first patches", file, "first patch",
              ((f.start, f.role, f.unit, f.evidence, f.size) for f in x.first_patches),
              ((row.start, row.role, row.unit, row.evidence, row.size) for row, run in own
               for r in run["rounds"][:1] if len(r["readings"]) == len(r["requests"])))
    _sequence("the facts of the tie groups", file, "tie group", (
        (t.start, t.role, t.unit, t.evidence, t.size, t.holds_llm, len(t.recovers), t.applied)
        for t in x.ties), (
        (row.start, row.role, row.unit, row.evidence, row.size, s["preference"] == H.LLM,
         len(s["group"]), s["applied"]) for row, run in own if run["arm"] == "HT"
        for s in run["steps"] if len(s["group"]) > 1))
    _sequence("the facts of the true documents", file, "evidence set", (o[:2] for o in x.oracle),
              groups)
    _check_documents(file, rows, runs, own, listed, x)
    R.guaranteed(rows, raw, runs, x)
    return x


def _run_of_facts(r: T.Run) -> Any:
    f, s = r.facts, r.start
    return ((f.start, f.unit, f.evidence, f.size, f.arm), (s.id, s.role, s.target, s.overlap),
            f.changed, f.said, f.labels is None,
            tuple((p.proposers, p.preference) for p in r.patches), r.rounds, r.end, r.quiet_at_end,
            r.incomplete)


def _run_of_raw(row: R.Row, run: Json, listed: Mapping[str, Json]) -> Any:
    s, quiet = listed[row.start], run["flagged at the end"]
    target = None if s["target"] is None else tuple(s["target"])
    return ((row.start, row.unit, row.evidence, row.size, run["arm"]),
            (row.start, row.role, target, s["overlap"]), _final(run, s["sha256"]) != s["sha256"],
            None if target is None else any(code == E.DISTINCT and target in members
                                            for code, members in run["said"].values()), False,
            tuple((tuple(p["proposers"]), p["preference"]) for p in run["steps"]),
            len(run["rounds"]), run["end"], None if quiet is None else not quiet, run["incomplete"])


def _requests_of_raw(row: R.Row, run: Json) -> Iterable[T.Request]:
    for number, r in enumerate(run["rounds"], 1):
        for place, q in enumerate(r["requests"]):
            answered = place < len(r["readings"])
            valid, declined, refused = r["readings"][place] if answered else (0, False, ())
            yield T.Request(
                arm=run["arm"], start=row.start, role=row.role, unit=row.unit,
                evidence=row.evidence, size=row.size, round=number, revise=q["kind"] == KINDS[1],
                sha256=q["request_sha256"], sample=q["sample"], answered=answered, valid=valid > 0,
                no_repair=declined, refusals=tuple(refused), calls=q["calls"],
                tokens_in=q["prompt_tokens"] or 0, tokens_out=q["completion_tokens"] or 0,
                seconds=q["seconds"])


def _decisions_of_raw(row: R.Row, run: Json, start: str) -> Iterable[Any]:
    path = [start, *run["documents"]]
    for r in run["rounds"]:
        for _, _, after, accepted in r["alternatives"]:
            yield (row.role, row.unit, row.evidence, row.size, path[r["patches before"]], after,
                   accepted)


def _check_documents(file: str, rows: Sequence[R.Row], runs: Sequence[Json],
                     own: Sequence[Tuple[R.Row, Json]], listed: Mapping[str, Json], x: R.Judged
                     ) -> None:
    """What the facts say of a document they say once: its family under the truth of a unit, its
    held-out measure on an evidence set at a size, every fact of a run that depends on its row and
    its final document alone, and the test verdict of a decision."""
    said: Dict[Any, Any] = {}

    def once(what: str, key: Any, value: Any) -> None:
        _same("one document, one fact", file, f"the {what} of {key}",
              value, said.setdefault((what, key), value))
    for r, run in zip(x.runs, runs):
        row, f = rows[run["row"]], r.facts
        start = listed[row.start]["sha256"]
        final = _final(run, start)
        once("start", row.start, r.start)
        once("family", (row.unit, final), (f.family, f.priors))
        once("measure", (row.evidence, row.size, final), f.held)
        once("measure", (row.evidence, row.size, start), f.start_held)
        # the report reads the ids of the cases too, and two lineages of one document can differ
        once("facts", (*row.key, final),
             dataclasses.replace(f, arm="", said=None, labels=None))
    for row in rows:
        if row.role == E.NULL:                                # its start is the true document
            once("family", (row.unit, listed[row.start]["sha256"]), (True, True))
    for evidence, size, value in x.oracle:
        for row in rows:
            if row.role == E.NULL and (row.evidence, row.size) == (evidence, size):
                once("measure", (evidence, size, listed[row.start]["sha256"]), value)
    held = {key: value for (what, key), value in said.items() if what == "measure"}
    for d in x.decisions:
        once("test verdict", d.id, d.no_worse)
        before, after = (held.get((d.evidence, d.size, y)) for y in (d.before, d.after))
        if before is not None and after is not None:
            _same("one document, one fact", file, f"the test verdict of {d.id} by the measures",
                  d.no_worse, after.no_worse_than(before))
    firsts = iter(x.first_patches)
    for row, run in own:
        for r in run["rounds"][:1]:
            if len(r["readings"]) == len(r["requests"]):
                first = next(firsts)
                document = r["alternatives"][0][2] if r["alternatives"] else None
                once("first patch", (*row.key, document), first)
                family, _ = (False, False) if document is None else said.get(
                    ("family", (row.unit, document)), (first.family, None))
                _same("one document, one fact", file,
                      f"the family of the first patch of {_named(run, row)}", first.family, family)


# ── the report and "no case" ────────────────────────────────────────────────────────────────
def _difference(found: Any, wanted: Any, path: str) -> Optional[Tuple[str, Any, Any]]:
    """The first place where two JSON values differ."""
    if isinstance(found, dict) and isinstance(wanted, dict):
        for k in sorted({*found, *wanted}):
            hit = _difference(found.get(k, NOTHING), wanted.get(k, NOTHING), f"{path} > {k}")
            if hit is not None:
                return hit
        return None
    return None if found == wanted else (path, found, wanted)


def check_report(name: str, found: T.Found, reported: Json) -> None:
    """The stored report of a set with the one its facts give."""
    hit = _difference(reported, json.loads(json.dumps(T.report(found))), "reported")
    if hit is not None:
        raise Inconsistent("the report", R.RAW[name.lower()], *hit)


def _report(task: Tuple[str, T.Found, Json]) -> None:
    check_report(*task)


def check_no_case(rows: Sequence[R.Row], raw: Json, clause: Json) -> None:
    """`clause`: item 6 on the set. It reads "no case" only when the raw block holds none: no
    alternative that the order accepts in a run at 100 episodes on a new injection or a null start,
    and no incomplete run there."""
    if clause["verdict"] != T.NO_CASE:
        return
    for run in R.read_raw(raw):
        row = rows[run["row"]]
        if row.size == 100 and row.role in (E.NEW, E.NULL):
            who = _named(run, row)
            cases = [a[2] for r in run["rounds"] for a in r["alternatives"] if a[3]]
            _same("no case", _file(rows), f"accepted alternatives of {who}", cases, [])
            _same("no case", _file(rows), f"why {who} is incomplete", run["incomplete"], None)


# ── the verified path ───────────────────────────────────────────────────────────────────────
def judged_set(raw: Json, stored: R.Stored, starts: Sequence[Json], plan: R.Plan, name: str,
               rows: Sequence[R.Row], opened: FrozenSet[str], workers: int) -> R.Judged:
    """`tests.t14_runs.judged_set` on a raw block that is the live run's and the protocol's, and
    that says of every answer and of the order what they say when they are asked again."""
    check_raw(rows, starts, raw, stored)
    check_answers(rows, raw, stored, plan, opened, workers)
    check_order(rows, raw, plan, opened, workers)
    return R.judged_set(raw, plan, name, rows, opened, workers)


def check_published(place: R.Place) -> None:
    for name, sha256 in PUBLISHED.items():
        _same("published bytes", name, "sha256",
              hashlib.sha256(place.text(name).encode("utf-8")).hexdigest(), sha256)


@dataclasses.dataclass(frozen=True)
class Verified:
    """The facts of the two sets after every check, with the rows and the raw block of each, and how
    many records were compared."""
    found: Mapping[str, T.Found]
    rows: Mapping[str, Sequence[R.Row]]
    raw: Mapping[str, Json]
    counts: Json


def verified(place: R.Place, workers: int = 1, published: bool = True, only: Only = None
             ) -> Verified:
    """Every check, on both sets, before anything is returned. For a stand-in and for the tests of
    the checks, and not for a report: `published=False` leaves the bytes of the result files out,
    and `only` restricts what is recomputed to some evidence sets."""
    if published:
        check_published(place)
    plan, opened, protocol = R.opened_for("replay", place)
    stored = R.stored_for(place, "final", plan, opened, protocol["modules"])
    every = R.rows_of(plan, protocol["starts"])
    check_live(every, stored)
    found: Dict[str, T.Found] = {}
    rows, raw, reported = {}, {}, {}
    counts: Json = {"published files": len(PUBLISHED) if published else 0,
                    "frozen modules": len(protocol["modules"]), "files of the live run":
                    len(stored.sha256), "requests of the live run": len(stored.requests),
                    "runs of the live run": len(stored.runs)}
    for name, file in sorted((which.upper(), file) for which, file in R.RAW.items()):
        data, starts = place.read(file), protocol["starts"][name]
        _same("form", file, "the parts of the file", sorted(data),
              ["evaluation", "format", "raw", "set"])
        _same("form", file, "format and set", (data["format"], data["set"]),
              (R.FORMAT, name.lower()))
        rows[name], raw[name] = [r for r in every if r.set == name], data["raw"]
        reported[name] = data["evaluation"]["reported"]
        check_raw(rows[name], starts, raw[name], stored)
        x = check_facts(rows[name], starts, raw[name], data["evaluation"]["facts"])
        found[name] = R.found_of(x, plan, name, starts, rows[name])
        counts[f"set {name}"] = {
            "rows": len(rows[name]), "requests": len(raw[name]["requests"]), "runs": len(x.runs),
            "decisions": len(x.decisions), "requests, one for each run": len(x.requests),
            "first patches": len(x.first_patches), "tie groups": len(x.ties)}
    _same("requests", ", ".join(sorted(R.RAW.values())), "the requests of the two sets together",
          sum(len(x["requests"]) for x in raw.values()), len(stored.requests))
    for name in sorted(found):
        source = frozenset(opened & {plan.source(name).data})
        counts[f"set {name}"].update({
            "answers read again": check_answers(rows[name], raw[name], stored, plan, source,
                                                workers, only),
            "verdicts of the order asked again": check_order(rows[name], raw[name], plan, source,
                                                             workers, only)})
    for _ in R.in_order(_report, [(n, found[n], reported[n]) for n in sorted(found)], workers):
        pass
    return Verified(found, rows, raw, counts)


def gate(place: R.Place, given: Mapping[str, str], workers: int = 1, published: bool = True,
         only: Only = None) -> Json:
    """Gate G-H on verified facts, with what was compared; the arguments are those of `verified`."""
    x = verified(place, workers, published, only)
    table = T.gate(x.found, given)
    for name, clause in table["items"]["6"]["clauses"].items():
        check_no_case(x.rows[name], x.raw[name], clause)
    return {"compared": x.counts, "gate": table}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t14_integrity")
    parser.add_argument("--given", nargs="+", required=True, metavar="ITEM=met|missed",
                        help="the verdicts of items 1 to 4")
    parser.add_argument("--workers", default="auto", help="a number of processes, or auto")
    args = parser.parse_args(argv)
    if args.workers != "auto" and not (args.workers.isdecimal() and int(args.workers)):
        parser.error("--workers is a positive number or auto")
    given = dict(x.partition("=")[::2] for x in args.given)
    if set(given) != set(T.GIVEN) or not set(given.values()) <= {T.MET, T.MISSED}:
        parser.error(f"--given needs {T.MET} or {T.MISSED} for {' '.join(T.GIVEN)}")
    try:
        print(json.dumps(gate(R.Place(), given, T13.workers_of(args.workers)[0]), indent=1))
    except (R.Refused, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
