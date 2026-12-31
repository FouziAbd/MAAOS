"""Phase T15: the verifier of a run (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 14 and subtask S7b. `verify`
reads the raw files of a run and says whether they hold together and whether the metrics and the
results beside them are what they give. It shares no code with the evaluator (`tests.t15_eval`), the
statistics (`tests.t15_stats`), the structure view, the fitter or a learner, and reads no verdict of
one: of the package it uses the loader, the grounding and the slow reference evaluator, which are
the meaning of a document, and the application of a patch. What it computes, it computes another way
where there is one:

    returns       backwards, step by step, the idle steps included
    equivalence   the parameters of the deployed document are solved for from the true model's
                  numbers, and the document is then evaluated at the solution
    structure     minimal difference sets on bit masks
    prediction    exponents counted record by record; Beta functions by products
    statistics    floating point on whole numbers, with the resamples of the registered stream; a
                  statistic within a rounding error of the observed one is compared in fractions
    provenance    the digests of every record, body and text, and the chain of the receipts; every
                  policy one of the pinned solver, with the block the solver wrote into it; that
                  of arm T is the registered reference. The values of every deployment are the
                  posterior means of the evidence up to its look, and its tables file is compiled
                  again from its document and values, by the compiler of the run. That a policy is
                  what the solver gives for its tables a regeneration shows, not this module
    changes       the events an arm can make, and those a class-B fault closes; the answered
                  requests of an arm with a language model; the changes in effect in the log,
                  applied again to the start, give every deployed document. What a look decided that
                  then failed is applied to the same log, and gives the documents that it names
    looks         what each says of its head: whether a record up to it contradicts the document
    live pass     the committed ledger, event by event against 16.4 and the approved budget, and the
                  stored answers; every request of the raw rows is in it, as it was made, and none
                  that they do not name; and an arm asked at the looks that the triggers and the
                  rounds give. The episodes that gave a trigger are found from their records: a
                  greedy one that did not reach the goal, and one with an observation that no state
                  of the belief allows under the model in force
    open loop     every unit drawn again from the registered generator and sampler: which models
                  break a rule of the generator and which, the seed, the true values, the number
                  of episodes, and the digest of the evidence at every look; the head after every
                  look beside the log. That the rule of the arm was applied at every look is not
                  established here: `tests.t15_runs evaluate` makes every row again by the code of
                  the run, and the control with known errors shows what the rule finds (A.10, 15)
    episodes      the ones that met the backend's limit or were ended by a fault, by phase and arm;
                  the line of every episode against what the executive can do, against the records
                  of its look or set, whose digests have to add up to the sum that the harness
                  counted, and against the attempts of an evaluation; two evaluations of a unit
                  with one model, policy and seeds. That the harness counted the backend's own
                  steps, and left no episode out as a whole, a run made again shows
    screen        every start with the values, the tables, the returns, the gaps and the stratum that
                  its stored evidence gives; whether the attempts of an episode are what the backend
                  gave for its seed, a regeneration shows
    design        the input of the study again from the validation run and the screen, and what the
                  manifest of the final run holds of them
    benchmark     what a run says of its set, starts, strata, units, streams, arms, counts and
                  selection against the committed manifest (ADR T15, 15.6), and the seed blocks of
                  that manifest against each other

Two modes, and the caller chooses (ADR T15, decision 8 as amended on 2026-12-25). Production, the
default, is for runs on validation and final data. It needs the benchmark, which has to be the one
that the file `approved.json`, committed as it is, names for the set, and the policy files, which are
opened and compared with what the run says of them; every policy is one of the pinned solver. It
reads the live pass in the one folder that the benchmark names. The report on final-evaluation data
gives the verdicts of the gate. Fixture mode is for runs on development and
synthetic data. It admits the policies of the tests, does not ask for a live pass, and its report has
no verdict. A run says
nothing of the mode; one that names another set than its own is refused in production, because no
benchmark is approved for that set.

What it does share with the runner (ADR T15, A.13): `tests.t15_runs` calls three things of this
module. They are the reader of `approved.json`, the seals of the raw files (`seal`, `check_files` and
`check_raw`), and the names and formats of the files. An error in one of them is in both programs, and
neither shows it. Tests of their own hold them; a second copy would not make them right. What reads
the files is not among them: `Rows` and `Table` are of this module alone (A.19).

The files of a run are too large to be held. Each of the three large ones is read from its start by
every check that goes over it, one unit and arm at a time, and every reading has to find the sha256
that the sealed manifest has. The last word of `verify` comes after the last reading. The command
has limits of its own: 4,000,000 KiB of address space, and a guard that looks at the memory of the
process and of the machine once a second.

Four manifests are sealed one after the other, each with the digests of its files and of the
manifests before it: the protocol, the raw collection, the deployments, the evaluated metrics. Times
and paths are in `times_<name>.json` beside them, which no manifest holds and nothing compares.

    python -B -m tests.t15_integrity FOLDER [--benchmark FILE] [--policies DIR] [--fixture]
"""
from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import dataclasses
import dis
import gzip
import hashlib
import functools
import itertools
import json
import math
import os
import random
import re
import resource
import subprocess
import sys
import threading
import time
import zlib
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

from pomdp.generation import accept
from pomdp.ground import GroundAction, Grounding, State
from pomdp.patch import (
    LOAD_STAMP,
    PatchRefused,
    PatchStamp,
    apply,
    commit,
    open_lineage,
    operation_from_json,
    operation_to_json,
)
from pomdp.reference import ReferenceModel
from shared.skill_ir import WILDCARD, Bernoulli

Json = Dict[str, Any]
EVALUATED = ("metrics.jsonl", "held_out_metrics.jsonl", "results.json")
#: The four manifests in the order they are sealed, with their files.
IMPLEMENTATION, SOURCE = "implementation.json", "source.json"
MANIFESTS: Dict[str, Tuple[str, ...]] = {
    "protocol": ("protocol.json", IMPLEMENTATION, SOURCE),
    "raw": ("texts.jsonl", "records.jsonl", "unit_arms.jsonl", "requests.jsonl", "held_out.jsonl",
            "open_loop.jsonl"),
    "deployments": ("deployments.jsonl", "policies.jsonl"),
    "metrics": EVALUATED}
RAW_KINDS = ("protocol", "raw", "deployments")
RAW = tuple(n for kind in RAW_KINDS for n in MANIFESTS[kind])
GRID = (10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640)
RESAMPLES = 9_999
NEAR = 1e-9
#: The arms that never learn. Every other one takes its looks and runs its episodes.
STATIC = ("START", "T")
#: The arms that refit values and change nothing, the arms of a historical rule, the arms that ask
#: a language model; every other arm learns by R-AV.
REFIT = ("P", "P-nx")
HISTORICAL = ("S0", "S0-100", "S0-1000", "S0-10000", "L", "H0")
LIVE = ("H1", "L", "H0")
#: category -> the operations a change of it can hold; a tested change is a split or a narrowing
#: (project owner, 2026-12-24).
FORMS = {"T": {"add_parameter", "split_case", "narrow_case"},
         "F1": {"add_parameter", "set_distribution"},
         "F2": {"add_effect"}}
FORCED = ("F1", "F2")
#: Where a look can fail once it has decided (7.7).
STAGES = ("fit", "compile", "solve", "stage", "check", "publish")
#: The informative trials that make a withdrawal permanent (7.6), and the most changes of a look.
TRIALS, MOST_CHANGES = 59, 12
#: What a look can say of its head: "repair pending" when it made all the changes that a look can
#: hold and its head is still contradicted.
STATUSES = ("consistent", "repair pending", "refuted-unresolved")
#: The fields of a logical request in the raw rows.
ROW = {"unit", "arm", "end", "round", "kind", "request", "reused", "answer", "usable", "attempts"}
#: The live protocol (decision 16.4).
ROUNDS, CYCLE, SECOND_CYCLES = 3, 3, 3
MOST_REQUESTS, MOST_ATTEMPTS = 5_376, 16_137
#: The policy kind of the pinned solver, and the sets a fixture can be of (decision 8).
BOUND_POLICY = "julia-bound"
FIXTURES = ("development", "synthetic")
#: The sets that are verified against the benchmark, and the file that names the sha256 of the
#: benchmark the project owner has approved for each. It is committed with the approval; a run
#: cannot bring another.
REGISTERED = ("validation", "final")
#: The entry of the approval file for stage 2 and the power study: the sha256 of their committed input
#: (A.10, 13). It is none of the sets, and a set or a live budget does not imply it.
STUDY_APPROVED = "study"
#: The entry for the passes that make the study again, and their names (A.11, 10). The entry of the
#: study allows the original pass alone.
REGENERATIONS_APPROVED = "study regenerations"
REGENERATIONS = ("regeneration 1", "regeneration 2")
#: The first pass of the study, which its evidence names like the others (A.12, 5), and what the
#: evidence of two passes can differ in.
ORIGINAL, PASS_ALONE = "original", ("pass", "processor-hours")
#: The format of the record of a regeneration, and the parts that it says are equal.
RECORD_FORMAT = "maaos-t15-study-comparison/2"
STUDY_PARTS = ("the cells of stage 2", "the kinds of the outer draws", "the simulated rejections",
               "the agreement with 9,999 resamples", "the selection of the design",
               "the designs of the secondary endpoints", "the cells of the secondary endpoints",
               "input", "prepared", "source", "environment", "format", "all but what is left out")
ROOT = Path(__file__).resolve().parent.parent
APPROVED = ROOT / "docs" / "thesis" / "results" / "t15" / "protocol" / "approved.json"
#: The format of the one manifest that a run is verified against. The first one, `benchmark.json`, had
#: another and is refused (A.8).
BENCHMARK_FORMAT = "maaos-t15-benchmark/2"
APPROVED_FORMAT = "maaos-t15-approved/1"
RAW_FORMAT = "maaos-t15-raw/4"
#: The backend's limit on the primitive steps of an episode (A.8, 3).
BACKEND_STEPS = 200
#: What a run says of itself, and nothing else.
STATED = {"format", "set", "benchmark", "true", "budget", "settings", "looks", "evaluation", "held_out",
          "starts", "units", "selection", "uncalibrated", "open_loop", "open_loop_arms", "sources"}
#: The gate is judged on final-evaluation data: the report on any other set has no verdict of it.
JUDGED = "final"


class IntegrityError(AssertionError):
    """What a run states and what its files give do not agree."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise IntegrityError(message)


@contextlib.contextmanager
def well_formed() -> Iterator[None]:
    """A file without the form it should have is refused like one with another content, and so is one
    that is not there or cannot be unpacked."""
    try:
        yield
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, ArithmeticError,
            RecursionError, OSError, EOFError, zlib.error) as e:
        raise IntegrityError(f"a file does not have its form: {e!r}") from e


def canonical(value: Any) -> bytes:
    """The one text of a JSON value, in which 1, 1.0, true and "1" are four. No file of a run has a
    number that is not finite: an end of an interval that is not is `null`."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode()
    except ValueError as error:
        raise IntegrityError(f"no value of a file: {error}") from error


def loaded(data: Union[bytes, str]) -> Any:
    """A JSON value of a file. `NaN` and `Infinity` are no JSON, and a number that is too large to be
    one is refused with them (A.13, 6)."""
    def number(text: str) -> float:
        if not math.isfinite(float(text)):
            raise IntegrityError(f"the number {text} is not finite")
        return float(text)
    try:
        return json.loads(data, parse_float=number, parse_constant=number)
    except (ValueError, RecursionError) as error:
        raise IntegrityError(f"a file is no JSON: {error}") from error


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def committed(path: Path) -> None:
    """Refuse a file that git does not have, or has with another content."""
    for question in (["ls-files", "--error-unmatch"], ["diff", "--quiet", "HEAD"]):
        done = subprocess.run(["git", "-C", str(path.parent), *question, "--", path.name],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        require(done.returncode == 0, f"{path.name} is not committed as it is")


#: What the approval of a live budget says (A.8, 14 and 15; A.10, 9): its name, the protocol and the
#: folder it is for, the ceilings, the limit in money and the prices behind it, and what the
#: template of the provider adds to the messages at most.
BUDGET = {"approval": str, "protocol": str, "folder": str, "logical requests": int,
          "provider attempts": int, "pauses": int, "US dollars at most": str,
          "US dollars for a million prompt tokens": str,
          "US dollars for a million completion tokens": str,
          "prompt tokens of an attempt at most": int,
          "completion tokens of an attempt at most": int,
          "template tokens of an attempt at most": int}


def budget_of(entry: Any) -> None:
    """The approval of a live budget in its one form. The attempts follow from the requests, so that
    no other number of them is approved by mistake."""
    require(isinstance(entry, dict) and set(entry) == set(BUDGET)
            and all(type(entry[k]) is kind for k, kind in BUDGET.items()),
            "the approval of a live budget has other entries")
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,63}", entry["approval"]) is not None
            and re.fullmatch("[0-9a-f]{64}", entry["protocol"]) is not None,
            "the name or the protocol of a live budget")
    require(all(re.fullmatch(r"[0-9]{1,6}(\.[0-9]{1,6})?", entry[k]) and Fraction(entry[k]) > 0
                for k in BUDGET if k.startswith("US dollars")), "an amount of money that is none")
    n = entry["logical requests"]
    require(0 < n <= MOST_REQUESTS and entry["pauses"] == SECOND_CYCLES
            and entry["provider attempts"] == CYCLE * (n + SECOND_CYCLES)
            and all(entry[f"{k} tokens of an attempt at most"] > 0 for k in ("prompt",
                                                                             "completion"))
            and 0 < entry["template tokens of an attempt at most"] < entry[
                "prompt tokens of an attempt at most"],
            "the ceilings of a live budget are not those of 16.4")


def approval_of(path: Path) -> Json:
    """The approval file: one canonical JSON value and a line end, which refuses a key that is
    written twice, with the digest of a manifest for each set it names, the digest of the input of the
    study, the regenerations of that study with the digest of its original evidence, the live
    budgets by set, and nothing unknown."""
    require(path.is_file(), f"no benchmark was approved: {path.name} is not there")
    data = path.read_bytes()
    stated: Json = loaded(data)
    require(isinstance(stated, dict) and canonical(stated) + b"\n" == data,
            f"{path.name} is not in canonical form")
    named = (*REGISTERED, STUDY_APPROVED)
    require(stated.get("format") == APPROVED_FORMAT and set(stated) <= {
        "format", "live", REGENERATIONS_APPROVED, *named}
            and all(isinstance(stated[s], str) and re.fullmatch("[0-9a-f]{64}", stated[s])
                    for s in named if s in stated), f"{path.name}: not {APPROVED_FORMAT}")
    require(STUDY_APPROVED not in stated or "validation" in stated,
            f"{path.name}: a study without an approved manifest for validation")
    if REGENERATIONS_APPROVED in stated:
        again = stated[REGENERATIONS_APPROVED]
        require(isinstance(again, dict) and set(again) == {"input", "evidence", "passes"}
                and type(again["evidence"]) is str
                and re.fullmatch("[0-9a-f]{64}", again["evidence"]) is not None,
                f"{path.name}: the regenerations of the study are not in their form")
        passes = again["passes"]
        require(type(passes) is list and bool(passes)
                and passes == [name for name in REGENERATIONS if name in passes],
                f"{path.name}: the passes of the regenerations are not some of "
                f"{', '.join(REGENERATIONS)}, each once and in this order")
        require(STUDY_APPROVED in stated and again["input"] == stated[STUDY_APPROVED],
                f"{path.name}: regenerations of a study whose input is not the approved one")
    live = stated.get("live", {})
    require(isinstance(live, dict) and set(live) <= set(stated) & set(REGISTERED),
            f"{path.name}: a live budget of a set without an approved manifest")
    for entry in live.values():
        budget_of(entry)
    return stated


# ── files ───────────────────────────────────────────────────────────────────────────────────
def stored(folder: Path, name: str) -> Path:
    packed = folder / f"{name}.gz"
    return packed if packed.exists() else folder / name


def manifest_name(kind: str) -> str:
    return f"manifest_{kind}.json"


def lines_of(path: Path) -> List[Json]:
    """The lines of a file that is only appended to, each whole and in canonical form."""
    data = path.read_bytes()
    rows = [loaded(line) for line in data.splitlines()]
    require(b"".join(canonical(r) + b"\n" for r in rows) == data, f"{path.name}: a line that is torn "
                                                                  f"or not in canonical form")
    return rows


def digest_of(path: Path) -> str:
    """The sha256 of a file, which is not held for it."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _sealed(folder: Path, kind: str) -> bytes:
    """What the manifest of a kind says of the files as they are."""
    before = list(MANIFESTS)[:list(MANIFESTS).index(kind)]
    return canonical({
        "manifest": kind,
        "files": {p.name: digest_of(p) for p in (stored(folder, n) for n in MANIFESTS[kind])},
        "after": {k: sha((folder / manifest_name(k)).read_bytes()) for k in before}}) + b"\n"


def seal(folder: Path, kind: str) -> None:
    """Write a manifest, once: after the manifests before it, and before any of a later kind."""
    later = list(MANIFESTS)[list(MANIFESTS).index(kind):]
    there = [k for k in later if (folder / manifest_name(k)).exists()]
    if there:
        raise FileExistsError(f"the manifest of {there[0]} is there")
    temporary = folder / f".tmp-{manifest_name(kind)}"
    temporary.write_bytes(_sealed(folder, kind))
    temporary.rename(folder / manifest_name(kind))         # whole, or not there


def check_files(folder: Path, kinds: Sequence[str] = tuple(MANIFESTS)) -> Dict[str, str]:
    """The folder has the files of these kinds with their manifests, and no other but the times.
    Returns the sha256 of every file by its name, as `check_seals` does."""
    found = {p.name for p in folder.iterdir()} - {f"times_{kind}.json" for kind in MANIFESTS}
    due = {stored(folder, n).name for kind in kinds for n in MANIFESTS[kind]} | {
        manifest_name(kind) for kind in kinds}
    require(found == due, f"the folder and its manifests differ in {sorted(found ^ due)}")
    return check_seals(folder, kinds)


def cut_off(folder: Path) -> List[Path]:
    """What a publication that was cut off can have left beside the raw files, where the manifest of
    the metrics is not there: some of its files, and one that was being written."""
    names = {name for n in MANIFESTS["metrics"] for name in (n, f"{n}.gz")}
    names |= {f".tmp-{name}" for name in (*names, manifest_name("metrics"))}
    return sorted(p for p in folder.iterdir() if p.name in names)


def check_raw(folder: Path) -> Dict[str, str]:
    """The raw files of a run before their evaluation: the whole chain of their seals, and nothing
    beside them but what a publication that was cut off can have left. Returns what `check_seals`
    does."""
    found = {p.name for p in folder.iterdir()} - {f"times_{kind}.json" for kind in MANIFESTS} - {
        p.name for p in cut_off(folder)}
    due = {stored(folder, n).name for n in RAW} | {manifest_name(kind) for kind in RAW_KINDS}
    require(found == due, f"the folder and its manifests differ in {sorted(found ^ due)}")
    return check_seals(folder, RAW_KINDS)


def check_seals(folder: Path, kinds: Sequence[str]) -> Dict[str, str]:
    """Each manifest is what the files give, and follows from the ones before it. Returns the sha256
    that these manifests have of every file, by its name: whoever reads a file afterwards can say
    whether it is still that one."""
    found: Dict[str, str] = {}
    for kind in kinds:
        stated, now = (folder / manifest_name(kind)).read_bytes(), _sealed(folder, kind)
        if stated != now:
            files, mine = loaded(stated)["files"], loaded(now)["files"]
            name = next((n for n in sorted(mine) if files.get(n) != mine[n]), None)
            require(False, f"{name} is not the file of the manifest" if name else
                    f"the manifest of {kind} does not follow from the ones before it")
        found.update(loaded(now)["files"])
    return found


# ── reading (A.19) ──────────────────────────────────────────────────────────────────────────
#: How many bytes of a file are read at once.
PART = 1 << 17
CUT_SHORT = "Compressed file ended before the end-of-stream marker was reached"


def unpacked(read: Callable[[int], bytes]) -> Iterator[bytes]:
    """The content of a compressed file, which `read` gives from its start, piece by piece. The frame
    of the file is read here by RFC 1952: a header, one block, its checksum and its length, both
    computed again, and nothing after them."""
    start = read(10)
    if start[:2] != b"\x1f\x8b":
        raise gzip.BadGzipFile(f"Not a gzipped file ({start[:2]!r})")
    if start[2:3] != b"\x08":
        raise gzip.BadGzipFile("Unknown compression method")
    if len(start) < 10:
        raise EOFError(CUT_SHORT)
    if start[3] & 4:                                      # more fields, a name, a remark, a checksum
        read(int.from_bytes(read(2), "little"))
    for text in (8, 16):
        while start[3] & text and read(1) not in (b"\0", b""):
            pass
    if start[3] & 2:
        read(2)
    block, checksum, length = zlib.decompressobj(-zlib.MAX_WBITS), 0, 0
    while not block.eof:
        data = read(PART)
        if not data:
            raise EOFError(CUT_SHORT)
        part = block.decompress(data)
        checksum, length = zlib.crc32(part, checksum), length + len(part)
        yield part
    end = block.unused_data
    end += read(8 - len(end)) if len(end) < 8 else b""
    if len(end) < 8:
        raise EOFError(CUT_SHORT)
    if int.from_bytes(end[:4], "little") != checksum:
        raise gzip.BadGzipFile("CRC check failed")
    if int.from_bytes(end[4:8], "little") != length % 2 ** 32:
        raise gzip.BadGzipFile("Incorrect length of data produced")
    require(len(end) == 8 and not read(1), "a compressed file has more than one block, or something "
                                           "after it")


class Rows:
    """The rows of a file of a run. Whoever goes over them reads the file from its start, and has one
    row at a time. Every reading computes the sha256 of the bytes that it gives the rows of; with a
    `sealed` one, that of a manifest which was checked, a reading of any other file is refused.

    What is wrong with a line is said when the file was read to its end, so that a file which is
    damaged, or another one by now, is refused as that. `begun` and `ended` count the readings: one
    that was left before its end has compared nothing."""

    def __init__(self, folder: Path, name: str, sealed: Optional[Mapping[str, str]] = None) -> None:
        self.path, self.name = stored(folder, name), name
        self.sealed = None if sealed is None else sealed[self.path.name]
        self.found: Optional[str] = None                   # of the last reading that ended
        self.begun = self.ended = 0

    def __iter__(self) -> Iterator[Any]:
        self.begun += 1
        digest, rest, fault = hashlib.sha256(), b"", None
        with self.path.open("rb") as file:
            def read(count: int) -> bytes:
                data = file.read(count)
                digest.update(data)
                return data

            def same() -> None:
                require(self.sealed in (None, digest.hexdigest()),
                        f"{self.path.name} is not the file of the manifest any more: it changed "
                        f"after it was checked")
            try:
                for part in unpacked(read) if self.path.suffix == ".gz" else iter(
                        lambda: read(PART), b""):
                    *lines, rest = (rest + part).split(b"\n")
                    for line in lines if fault is None else ():
                        try:
                            row = loaded(line)
                        except IntegrityError as error:
                            fault = error
                            break
                        yield row
                require(rest == b"", f"{self.name} ends in the middle of a line")
                if fault is not None:
                    raise fault
            except Exception:
                while read(PART):
                    pass
                same()
                raise
            same()
        self.found = digest.hexdigest()
        self.ended += 1


def rows_of(folder: Path, name: str, sealed: Optional[Mapping[str, str]] = None) -> List[Any]:
    """All rows of a small file."""
    return list(Rows(folder, name, sealed))


def unit_and_arm(row: Json) -> Tuple[int, str]:
    return row["unit"], row["arm"]


class Table:
    """A large file of a run in the place of a dictionary: by the unit and arm of its rows, or
    another `key`, what `value` makes of the rows that follow each other with the same key. With
    `several` there can be more than one of them, and otherwise every row stands for itself.

    Only the keys are kept, in the order of the file. Everything else is read again by whoever asks
    for it: `items` and `values` go over the file once, and so does every single key. The first
    reading is made here. What is said of a row without a key waits for `named`."""

    def __init__(self, folder: Path, name: str, sealed: Optional[Mapping[str, str]] = None,
                 key: Callable[[Json], Any] = unit_and_arm, several: bool = False,
                 value: Optional[Callable[[List[Json]], Any]] = None) -> None:
        self.rows, self.key, self.several = Rows(folder, name, sealed), key, several
        self.value = value or ((lambda rows: rows) if several else (lambda rows: rows[0]))
        self.order: List[Any] = []
        self.unnamed: Optional[Exception] = None
        self.instead: Dict[Any, Any] = {}
        for row in self.rows:
            try:
                k = key(row)
                hash(k)
            except (KeyError, IndexError, TypeError) as error:
                self.unnamed = self.unnamed or error
                continue
            if not (several and self.order and self.order[-1] == k):
                self.order.append(k)

    def named(self) -> "Table":
        """The table, every row of which has a key."""
        if self.unnamed is not None:
            raise self.unnamed
        return self

    def items(self) -> Iterator[Tuple[Any, Any]]:
        groups: Iterable[Tuple[Any, Iterable[Json]]] = itertools.groupby(self.rows, self.key) \
            if self.several else ((self.key(row), (row,)) for row in self.rows)
        for key, rows in groups:
            yield key, self.instead[key] if key in self.instead else self.value(list(rows))

    def values(self) -> Iterator[Any]:
        return (value for _, value in self.items())

    def __iter__(self) -> Iterator[Any]:
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, key: Any) -> Any:
        found = [value for k, value in self.items() if k == key]
        if not found:
            raise KeyError(key)
        return found[0]

    def __setitem__(self, key: Any, value: Any) -> None:
        """For a test that asks what a check says of another value: it stands in the place of the one
        of the file."""
        self.instead[key] = value

    def whole(self) -> bool:
        """Whether every reading of the file went on to its end, and so compared its digest."""
        return self.rows.begun == self.rows.ended


class Along:
    """What a second table has for the keys of a first one, while one goes over the first: both are in
    the same order, so the second is gone over once too. A key can be asked for again until the next
    one is. For a key that the second table does not have, `otherwise`, or a `KeyError`."""

    def __init__(self, items: Iterable[Tuple[Any, Any]], *otherwise: Any) -> None:
        self.items, self.otherwise = iter(items), otherwise
        self.now: Optional[Tuple[Any, Any]] = None
        self.ahead = next(self.items, None)

    def __getitem__(self, key: Any) -> Any:
        if self.ahead is not None and self.ahead[0] == key:
            self.now, self.ahead = self.ahead, next(self.items, None)
        if self.now is not None and self.now[0] == key:
            return self.now[1]
        if not self.otherwise:
            raise KeyError(key)
        return self.otherwise[0]


class Texts:
    """The texts of a run by their digest: documents and lineages, which differ in little and are many.
    Each is kept as its canonical bytes, a tenth of what its values take, and read when it is asked
    for."""

    def __init__(self, rows: Iterable[Json]) -> None:
        self.written: Dict[str, bytes] = {r["digest"]: canonical(r["text"]) for r in rows}
        self._read = functools.lru_cache(maxsize=64)(lambda digest: loaded(self.written[digest]))

    def __getitem__(self, digest: str) -> Json:
        text: Json = self._read(digest)
        return text

    def __contains__(self, digest: object) -> bool:
        return digest in self.written

    def items(self) -> Iterator[Tuple[str, Json]]:
        return ((digest, loaded(text)) for digest, text in self.written.items())


def check_order(rows: Iterable[Tuple[int, str]], deployments: Iterable[Tuple[int, str]],
                units: Sequence[Json]) -> None:
    """The units of a run stand in the order of its protocol, each with its arms together, and the
    deployments in the order of the units and arms that they are of, and of no other one (A.19). So
    both files can be gone over side by side."""
    listed, place = list(rows), {u["unit"]: i for i, u in enumerate(units)}
    at = [place.get(unit, -1) for unit, _ in listed]
    require(-1 not in at and at == sorted(at), "the units are in another order than the protocol has")
    found = list(deployments)
    there = set(found)
    require(found == [key for key in listed if key in there], "the deployments are in another order "
            "than the units and arms, or one is of another unit or arm")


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
        self._written = canonical(document)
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
        self.told: Dict[Any, Optional[List[Tuple[str, bool]]]] = {}
        self._next: Dict[Tuple[State, str], List[Tuple[State, Any]]] = {}

    @property
    def document(self) -> Json:
        document: Json = loaded(self._written)
        return document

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


    def surprised(self, steps: Iterable[Sequence[Any]]) -> bool:
        """Whether an observation of an episode has probability 0 under the belief that the ones
        before it leave: no state that is still possible can give it."""
        belief = {s for s, _ in self.g.initial_support()}
        for _, _, call, post, symbols in steps:
            seen, action = (self.m.visible(state_of(post)), tuple(symbols)), self.actions[call]
            now: Set[State] = set()
            for s in belief:
                if (s, call) not in self._next:
                    self._next[s, call] = list(self.m.step(s, action))
                now |= {after for after, given in self._next[s, call] if given == seen}
            if not now:
                return True
            belief = now
        return False


@functools.lru_cache(maxsize=1 << 14)
def compiled(document: bytes, values: bytes) -> Tuple[str, str]:
    """The sha256 of the tables file that the solver reads for a document at these values, and its
    planning digest. The one place where the verifier runs code of what it verifies: the compiler and
    the form of the file, on a document and values that it has checked itself."""
    from pomdp.bundle import planning_digest
    from pomdp.compile import compile_tables
    from pomdp.deployment import solver_input
    model = Model(loaded(document), {n: Fraction(v) for n, v in loaded(values).items()})
    tables = compile_tables(model.domain, model.problem)
    return sha(solver_input(tables)), planning_digest(tables)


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
def fixed(x: Any) -> Any:
    """A record of the raw files with tuples for its lists, so that it can be looked up."""
    return tuple(map(fixed, x)) if isinstance(x, (list, tuple)) else x


def state_of(data: Iterable[Sequence[Any]]) -> State:
    return frozenset((name, tuple(args)) for name, args in data)


def trials(model: Model, record: Sequence[Any]) -> Optional[List[Tuple[str, bool]]]:
    """The parameters a record tells of, each with the side that was seen; None for a record the
    document makes impossible. Kept for each record: a run repeats few of them many times."""
    key = fixed(record) if isinstance(record, list) else record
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
def check_chain(rows: Sequence[Json], texts: Union[Texts, Mapping[str, Any]], who: str) -> None:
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
    "8": ("S1", "S0", "introduced", "EBO", False, Fraction(0), "lower", 10, False),
    "9": ("S1", "P", "better", "EBO", False, Fraction(0), "upper", 0, False),
    "11a": ("H1", "S1h", "return", "EBO", False, Fraction(0), "two-sided", 0, True),
    "11b": ("H1", "S1h", "time", "E", False, Fraction(0), "two-sided", 0, True),
    "12": ("S1", "P", "return", "B", True, Fraction(0), "upper", 0, False),
}
FAMILY = ("5", "7", "8", "9", "11a", "11b", "12")
#: A.16, 4, by hand. By the outcome of a unit as the results name it: the item with the same outcome,
#: the value as it is computed here, the strata, the sign that is good for S1, the margin and the
#: discordant units needed. Each is asked of S0 at every stricter factor, in this order.
STRICTER = ("S0-100", "S0-1000", "S0-10000")
#: The second line of item 10 on final data (A.19): over the arms that were registered before the
#: validation.
REGISTERED_ARMS = "item 10 on the originally registered arms"
REGISTERED_ARMS_SAID = ("descriptive, added by A.19: the episodes of the arms that were registered "
                        "before the validation; it has no verdict, enters no item and no gate and "
                        "changes none")
ASKED: Dict[str, Tuple[str, str, str, str, Optional[Fraction], int]] = {
    "recovered": ("7", "recovered", "E", "+", Fraction(-1, 10), 10),
    "horizon_return": ("5", "return", "EB", "+", Fraction(-1, 20), 0),
    "ever_introduced": ("8", "introduced", "EBO", "-", None, 10),
}
NINE = [(arm, outcome) for arm in STRICTER for outcome in ASKED]
#: Their rules as `ITEMS` has one for an item, by the label of their stream: on both sides of 0.
SECONDARY: Dict[str, Item] = {
    f"additional, {arm}, {outcome}": ("S1", arm, ASKED[outcome][1], ASKED[outcome][2], False,
                                      Fraction(0), "two-sided", ASKED[outcome][5], False)
    for arm, outcome in NINE}
#: The level of an interval that is simultaneous over its family of seven, or of nine.
SHARE = {**dict.fromkeys(FAMILY, Fraction(1, 140)), **dict.fromkeys(SECONDARY, Fraction(1, 180))}
NINTH = ("Bonferroni interval at level 1 - 0.05/9, simultaneous over the nine additional comparisons "
         "and over nothing else")
SAID = ("secondary comparisons, added after the validation (A.16, 4): they enter no item, no gate and "
        "not the family of seven, and the coverage of their intervals was not calibrated")
DESIGNS = {s: (30, 40) if s > 21 else (40,) for s in range(17, 31)}    # 13.6: starts and units
FEW_PAIRS = "a start has fewer than two complete pairs"
USUAL = "unadjusted 95 percent interval"
WIDE = ("Bonferroni interval at level 1 - 0.05/7, simultaneous over the seven endpoints; it need "
        "not agree with the Holm decision")


def registered_stream(item: str, data: str = "final") -> Tuple[np.random.Generator, int]:
    """The stream of the final analysis; that of other data has their name in it."""
    of = "" if data == "final" else f"data={data}|"
    text = f"t15|analysis|item={item}|{of}use=resample-{RESAMPLES}"
    seed = hashlib.sha256(text.encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(seed[:16], "big"))), RESAMPLES


@dataclasses.dataclass(frozen=True)
class Tested:
    """An endpoint computed again: why it is not evaluable, or None; p, and the one-sided p of each
    side of the test; the ends of the interval at 0.05 and at 0.05/7, or at 0.05/9 for one of the
    nine additional comparisons."""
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
           rng: np.random.Generator, count: int, margin: Optional[Fraction] = None) -> Tested:
    """An item, or an additional comparison by its label; with a `margin` in the place of its null
    value."""
    _, _, _, _, _, null, direction, discordant, live = {**ITEMS, **SECONDARY}[item]
    null = null if margin is None else margin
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
    unbounded = item not in SHARE and usual[0] == -math.inf
    return Tested("the quantile of the test is infinite" if unbounded else None, estimate, t,
                  p, () if unbounded else sides, usual,
                  ends(SHARE[item]) if item in SHARE else usual)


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


# ── the benchmark (15.5, 15.6) ──────────────────────────────────────────────────────────────
EXPLORER = 100_000_000
_EVALUATED = ((0, 599), (1_000, 1_499))
#: set -> use -> the first seed, the step from place to place, and the seeds of a place. Written
#: from the table of 15.5, and not taken from the code that lays the seeds out.
LAYOUT: Dict[str, Dict[str, Tuple[int, int, Tuple[Tuple[int, int], ...]]]] = {
    name: {"learning": (first, 10_000, ((0, 639),)),
           "learning, explorer": (first + EXPLORER, 10_000, ((0, 639),)),
           "evaluation": (evaluation, 2_000, _EVALUATED)}
    for name, first, evaluation in (("development", 20_000_000, 26_000_000),
                                    ("validation", 30_000_000, 36_000_000),
                                    ("final", 40_000_000, 60_000_000))}
LAYOUT["validation"].update({
    "screen, collection": (38_000_000, 1_000, ((0, 499),)),
    "screen, collection, explorer": (38_000_000 + EXPLORER, 1_000, ((0, 499),)),
    "screen, evaluation": (38_000_000, 1_000, ((500, 999),))})
LAYOUT["final"].update({
    "held-out": (70_000_000, 1_000, ((0, 499),)),
    "held-out, explorer": (70_000_000 + EXPLORER, 1_000, ((0, 499),))})


def check_seeds(benchmark: Json) -> None:
    """The seed ranges of a manifest are those of 15.5, and no two of them share a seed: over all
    sets, uses and places together. The seeds of the generated models are distinct and in no
    range. Development alone may have more uses than 15.5 lists."""
    ranges = benchmark["seeds"]["ranges"]
    require(set(ranges) == set(LAYOUT), f"other sets than registered: {sorted(ranges)}")
    every = []
    for name, uses in LAYOUT.items():
        require(set(uses) <= set(ranges[name]) and (
            name == "development" or set(uses) == set(ranges[name])), f"{name}: a use without its "
                                                                      f"seeds, or one too many")
        of_units = {len(ranges[name][use]) // len(runs) for use, (_, _, runs) in uses.items()
                    if not use.startswith("screen")}
        require(len(of_units) == 1 and all(ranges[name].values()), f"{name}: a unit without seeds")
        for use, found in ranges[name].items():
            if use in uses:
                first, step, runs = uses[use]
                places = len(found) // len(runs)
                require(found == [[first + step * p + a, first + step * p + b]
                                  for p in range(places) for a, b in runs],
                        f"{name}, {use}: other seeds than registered")
            every += [(a, b, f"{name}, {use}") for a, b in found]
    every.sort()
    require(all(a <= b for a, b, _ in every), "a range that ends before it begins")
    for (_, last, one), (first, _, other) in zip(every, every[1:]):
        require(last < first, f"{one} and {other} share the seed {first}")
    drawn = [seed for models in benchmark["seeds"]["generated models"].values()
             for x in models.values() for seed in (x["values"], *x["streams"])]
    require(len(set(drawn)) == len(drawn), "two generated streams share a seed")
    firsts = [a for a, _, _ in every]
    for seed in drawn:
        at = bisect.bisect_right(firsts, seed) - 1
        require(at < 0 or every[at][1] < seed, f"a generated stream has the seed {seed} of "
                                               f"{every[at][2]}")


def open_loop_units(benchmark: Json, set_: str) -> Tuple[List[Tuple[int, int]], List[str]]:
    """The generated models with their sampler streams, and the arms, of a set."""
    b = benchmark["final B"] if set_ == "final" else benchmark["final B"]["validation"]
    first, last = (int(name[1:]) for name in b["models"])
    return ([(i, k) for i in range(first, last + 1)
             for k in range(b["sampler streams of a model"])], b["arms"])


#: set -> the label of its generated seeds and its first and last model (15.5), by hand.
GENERATED = {"development": ("development", 0, 39), "validation": ("validation", 500, 539),
             "final": ("final_b", 600, 699)}
#: The files that make the units of the open loop.
SOURCES = {"generator": "t12_corpus.py", "sampler": "t13_data.py"}


def sources() -> Json:
    return {name: sha((Path(__file__).resolve().parent / file).read_bytes())
            for name, file in SOURCES.items()}


def label_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


@dataclasses.dataclass(frozen=True)
class Drawn:
    """A unit of the open loop, made again: the rule that its model breaks, or the digests of its
    document and of its true values, the seed of its stream, and for some numbers of episodes the
    digest of the first so many."""
    refused: Optional[str]
    start: Optional[str] = None
    values: Optional[str] = None
    seed: Optional[int] = None
    evidence: Mapping[int, str] = dataclasses.field(default_factory=dict)


def broken_rule(document: Json) -> Optional[str]:
    """The rule of the generator that a document breaks (A.8, 2), or None. The rule lists are called
    in the form that lets an exception through. A refusal of the loader is a plain `ValueError` whose
    last line of execution is a `raise` of the typed representation, with no other exception behind
    it. Whatever else is raised says nothing of the model and stops the verification."""
    from pomdp import dbn, generation
    from shared import skill_ir
    said = generation._rule_problems(document) + generation._generation_problems(document)
    if said:
        return "; ".join(said)
    try:
        accept(document, LOAD_STAMP)
    except ValueError as error:
        last = error.__traceback__
        assert last is not None
        while last.tb_next is not None:
            last = last.tb_next
        code = last.tb_frame.f_code
        at = {step.offset: step.opname for step in dis.get_instructions(code)}[last.tb_lasti]
        if (type(error) is not ValueError or at != "RAISE_VARARGS"
                or code.co_filename not in (skill_ir.__file__, dbn.__file__)
                or error.__cause__ or error.__context__):
            raise RuntimeError("the loader failed on a generated model") from error
        return f"ValueError: {error}"
    return None


@functools.lru_cache(maxsize=None)
def registered_model(set_: str, name: str) -> Tuple[Drawn, Any]:
    """A generated model without its stream, and its sampler. They are made by the registered
    generator and sampler, whose files the manifest names, and not read from the run."""
    from tests.t12_corpus import generated_document
    from tests.t13_data import GeneratedModel, _Sampler
    label, first, last = GENERATED[set_]
    require(re.fullmatch("G(0|[1-9][0-9]*)", name) is not None and first <= int(name[1:]) <= last,
            f"{name} is not a model of {set_} data")
    document = generated_document(int(name[1:]), beyond=True)
    reason = broken_rule(document)
    if reason is not None:
        return Drawn(reason), None
    draw = random.Random(label_seed(f"t15|{label}|{name}|values"))
    values = {p["name"]: Fraction(draw.randint(2, 18), 20)
              for p in document["domain"]["parameters"]}
    whole = {**document, "domain": {**document["domain"], "parameters": [
        {**p, "value": str(values[p["name"]])} for p in document["domain"]["parameters"]]}}
    return (Drawn(None, sha(canonical(document)),
                  sha(canonical({n: str(v) for n, v in values.items()}))),
            _Sampler(GeneratedModel(int(name[1:]), document, *accept(whole, LOAD_STAMP))))


def registered_unit(set_: str, name: str, stream: int, ends: Sequence[int]) -> Drawn:
    """A unit of the open loop with the digests of its first `ends` episodes."""
    model, sampler = registered_model(set_, name)
    if sampler is None:
        return model
    seed = label_seed(f"t15|{GENERATED[set_][0]}|{name}|{stream}")
    draw, digest, out = random.Random(seed), hashlib.sha256(), {}
    for n in range(1, max(ends) + 1):
        digest.update(line_of(sampler.episode(draw)))
        if n in ends:
            out[n] = digest.hexdigest()
    return dataclasses.replace(model, seed=seed, evidence=out)


def line_of(episode: Any) -> bytes:
    """An episode of the open loop as its evidence digest reads it."""
    def state(s: State) -> List[Any]:
        return [[name, list(args)] for name, args in sorted(s)]
    steps = [[state(t.pre), t.action, state(t.post), t.observation, list(episode.offered[i]),
              episode.refused[i]] for i, t in enumerate(episode.transitions)]
    return canonical([state(episode.initial), steps]) + b"\n"


# ── the evidence of the selected design (13.5 to 13.7; A.8, 5 and 6) ────────────────────────
#: The nulls of stage 2 for item 4 and for each secondary endpoint, by hand from 13.5 and 14.3.
NULLS = {"4": tuple(f"C{k}" for k in range(1, 10)), "5": ("C1", "C4"), "6": ("C1", "C4"),
         "7": ("M10",), "8": ("P05", "P25"), "9": ("P05", "P25"), "11a": ("C1", "C4"),
         "11b": ("TIME",), "12": ("C1", "C4")}
REPLICATIONS = 10_000
STAGE_2: Json = {"stage": "standard", "replications": REPLICATIONS, "resamples": 9_999}
#: The outer draws, the samples of a draw under the rule's construction, and the rejections that the
#: 100th and the 20th smallest draw need: 0.80 and 0.50 of the samples (13.7).
DRAWS, SAMPLES, MEDIAN, LOW = 200, 400, 320, 200
#: Every construction of a power study with the samples of a draw, its resamples, the samples of the
#: rule on which they are compared with the registered number, and the kinds of a draw that gives no
#: population and so no sample.
STUDY = {"a*": SAMPLES, **{name: 200 for name in (
    "sparse", "null check", *(f"rare loss q={q} L={size}" for q in ("0.005", "0.01", "0.02")
                              for size in ("L_floor", "L_max")))}}
STUDY_RESAMPLES, COMPARED = 999, 2_000
#: The processor-hours that were used before the account of the study was kept, and its ceiling
#: (A.8, 4; A.9, 5; A.10, 10; A.16, 1; first 8, then 10).
STUDY_USED, STUDY_CEILING = 1.807, 20
NO_POPULATION = ("only zeros", "infeasible")


@functools.lru_cache(maxsize=None)
def most_rejections(n: int = REPLICATIONS, rate: float = 0.0375) -> int:
    """The most rejections with an exact one-sided 95 percent upper bound of at most `rate`: the
    largest k at which so many or fewer have probability at most 0.05 at that rate."""
    total, k = 0.0, 0
    while True:
        total += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                          + k * math.log(rate) + (n - k) * math.log1p(-rate))
        if total > 0.05:
            return k - 1
        k += 1


def whole_number(x: Any, most: int, where: str) -> int:
    require(type(x) is int and 0 <= x <= most, f"{where}: {x!r} is no count up to {most}")
    return int(x)


#: Why a sample of the calibration can be not evaluable, as its rows say it.
FEW_NONZERO, CONSTANT, UNBOUNDED = ("fewer than 10 discordant units", "the variance is zero",
                                    "the quantile of the test is infinite")
#: The nulls with a rare large loss, and the one with a single value besides it, of which a sample
#: without a loss is made up entirely.
WITH_LOSS, ONE_OTHER = ("C2", "C3", "C4", "C5", "C6"), ("C2",)
#: Decided at the fixed level, and so not evaluable with an infinite quantile.
FIXED_LEVEL = ("4", "6")


def bounded(stated: Any, k: int, n: int) -> bool:
    """Whether this is, to six decimals, the exact one-sided 95 percent upper bound of a probability
    after k events in n trials: the p at which so few or fewer have the probability 0.05."""
    if type(stated) is not float or not 0 < stated <= 1 or round(stated, 6) != stated:
        return False
    if k == n:
        return stated == 1

    def as_few(p: float) -> float:
        if not 0 < p < 1:
            return float(p <= 0)
        a, b, whole = math.log(p), math.log1p(-p), math.lgamma(n + 1)
        return math.fsum(math.exp(whole - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                  + i * a + (n - i) * b) for i in range(k + 1))
    half = 0.5e-6                                         # of the last decimal; no root is so near
    return as_few(stated - half) >= 0.05 >= as_few(stated + half)


@well_formed()
def cell_counts(row: Json, item: str, null: str, design: Sequence[int]) -> Dict[str, int]:
    """The rejections of a cell of stage 2 by side, and under "idle" the replications that were not
    evaluable. The row has to be of this cell at the registered size, and every value of it the one
    that its counts give (A.13, 6). The counts have to be such that a run can give them (A.13, 5):
    of the causes, those of this item and design; for each side of the test the replications
    that reject on it, on one side each; and the rejections with and without an infinite quantile, and
    with and without a loss, each among the evaluable replications of their kind. A constant sample is
    a cause under every null: the units are held as whole numbers of 10^-9, so also under C8 some
    value has a positive probability, and all the units of a start can have it (A.16, 3)."""
    test, member = ITEMS[item][6], item in FAMILY
    sides = {"upper": ["upper"], "lower": ["lower"], "two-sided": ["lower", "upper"]}[test]
    name = "+".join(f"{len(list(g))}x{n}" for n, g in itertools.groupby(design))
    where = f"the calibration, item {item}, {null}, {name}"

    def count(x: Any, most: int, what: str) -> int:
        return whole_number(x, most, f"{where}: {what}")
    causes = {str(k): count(x, REPLICATIONS, str(k)) for k, x in row["not evaluable"].items()}
    idle = sum(causes.values())
    require(idle <= REPLICATIONS and 0 not in causes.values(), f"{where}: the causes {causes}")
    small = min(design) < 2
    require(set(causes) <= ({FEW_PAIRS} if small else {
        CONSTANT, *([UNBOUNDED] if item in FIXED_LEVEL else []),
        *([FEW_NONZERO] if ITEMS[item][7] else [])}), f"{where}: the causes {sorted(causes)}")
    for cause, always in ((FEW_PAIRS, small), (FEW_NONZERO, not small
                                               and sum(design) < ITEMS[item][7])):
        require(not always or causes.get(cause) == REPLICATIONS, f"{where}: {cause}, always")
    left = REPLICATIONS - idle
    require(sorted(row["rejections"]) == sides, f"{where}: the sides {sorted(row['rejections'])}")
    counts = {s: count(row["rejections"][s], left, f"rejections on the {s} side") for s in sides}
    rejected = sum(counts.values())
    require(rejected <= left, f"{where}: a replication that rejects on both sides")
    due: Json = {
        "item": item, "null": null, "design": name, "units": sum(design), **STAGE_2,
        "rejections": counts, "rate": {s: k / REPLICATIONS for s, k in counts.items()},
        "at most 0.0375": all(k <= most_rejections() for k in counts.values()),
        "very conservative": all(k <= most_rejections(rate=0.0125) for k in counts.values()),
        "not evaluable": causes}
    if member:
        what, both = "infinite in its direction", "infinite in its direction, rejected"
        there = due[what] = count(row[what], left, what)
        of_these = due[both] = count(row[both], min(there, rejected), both)
        require(rejected - of_these <= left - there and (test == "two-sided" or not of_these),
                f"{where}: {of_these} of {rejected} rejections with an infinite quantile")
    if null in WITH_LOSS:
        what, both = "without a loss", "without a loss, rejected"
        there = due[what] = count(row[what], REPLICATIONS, what)
        of_these = due[both] = count(row[both], min(there, rejected), both)
        evaluable = max(of_these, there - idle)           # at least so many of them
        require(rejected - of_these <= left - evaluable,
                f"{where}: {of_these} of {rejected} rejections without a loss")
        require(null not in ONE_OTHER or of_these == 0
                and there <= idle - causes.get(UNBOUNDED, 0),
                f"{where}: a sample of one value that varies")
    bounds = row["upper bound"]
    require(isinstance(bounds, dict) and sorted(bounds) == sides and all(
        bounded(bounds[s], k, REPLICATIONS) for s, k in counts.items()),
        f"{where}: the upper bounds {bounds!r}")
    other = sorted(k for k in {*row, *due} if k != "upper bound" and (
        k not in row or k not in due or canonical(row[k]) != canonical(due[k])))
    require(not other, f"{where}: other results than its counts give, in {', '.join(other)}")
    return {**counts, "idle": idle}


def failures(rows: Sequence[Json], cells: Sequence[Tuple[str, str, Sequence[int]]]
             ) -> Dict[str, str]:
    """By item why its cells do not meet the standard, from one row for each cell in their order:
    a side that rejects too often, or a null under which nothing was evaluable."""
    require(type(rows) is list and len(rows) == len(cells),
            f"{len(rows)} rows of the calibration, and {len(cells)} cells")
    over: Dict[str, List[str]] = collections.defaultdict(list)
    idle: Dict[str, List[str]] = collections.defaultdict(list)
    for row, (item, null, design) in zip(rows, cells):
        counts = cell_counts(row, item, null, design)
        idle[item] += [null] if counts.pop("idle") == REPLICATIONS else []
        over[item] += [f"{null} {side}: {k} of {REPLICATIONS}" for side, k in counts.items()
                       if k > most_rejections()]
    return {**{item: f"no evaluable replication under {', '.join(x)}"
               for item, x in idle.items() if x},
            **{item: f"the calibration does not meet the standard ({'; '.join(x)})"
               for item, x in over.items() if x}}


Fives = Tuple[Tuple[Fraction, ...], ...]                  # five values of each start


def moved(drawn: Fives, by: Callable[[Fraction], Fraction], limit: Fraction) -> Optional[Fives]:
    """The nonzero values moved, or None when one of them leaves the range. A zero stays one."""
    out = tuple(tuple(by(x) if x else x for x in d) for d in drawn)
    return out if all(-limit <= x <= limit for d in out for x in d) else None


def adjusted(drawn: Fives, target: Fraction, limit: Fraction, least: Optional[Fraction]
             ) -> Tuple[str, Fives]:
    """A draw whose nonzero values are brought to an equal-weight mean of `target` (13.7): scaled when
    its own mean is positive and at least `least` and none leaves the range, else shifted; without a
    `least` always shifted. The kind, and the values if there are any. A shift can move a value to
    exactly 0."""
    count = sum(map(len, drawn))
    total, nonzero = sum(map(sum, drawn), Fraction(0)), sum(x != 0 for d in drawn for x in d)
    if not nonzero:
        return "only zeros", ()
    if least is not None and total > 0 and total >= least * count:
        found = moved(drawn, lambda x: x * target * count / total, limit)
        if found is not None:
            return "scale", found
    found = moved(drawn, lambda x: x + (target * count - total) / nonzero, limit)
    return ("infeasible", ()) if found is None else ("shift", found)


def one_value(starts: Iterable[Iterable[Fraction]]) -> bool:
    """Whether every start can give one value alone, as the samples hold it, in units of 10^-9: then
    no sample of the draw has a variance, so none is evaluable (A.13, 5 (f))."""
    return all(len({round(x * 10 ** 9) for x in d}) == 1 for d in starts)


def kind_of(name: str, drawn: Fives, floors: Sequence[Fraction], limit: Fraction
            ) -> Tuple[str, bool]:
    """What an outer draw is under a construction of 13.7, and whether it has `one_value`. The `least` of 0.005 is that of the rule
    alone: the sparse one is scaled from every positive mean. Under rare losses the values are those
    of the rule, so one that it moved to 0 is a zero, and a start takes a loss when it has a nonzero
    value left and the size of its loss is positive (A.11)."""
    target = Fraction(1, 20)
    if name == "null check":                     # a mean of 0 is reached by a shift alone
        kind, values = adjusted(drawn, Fraction(0), limit, None)
        return kind, bool(values) and one_value(values)
    if name == "sparse":
        some = [i for i, d in enumerate(drawn) if any(d)]
        some.sort(key=lambda i: sum(drawn[i]), reverse=True)            # equal ones stay in order
        kept = set(some[:math.ceil(len(some) / 4)])
        kind, values = adjusted(tuple(d if i in kept else (Fraction(0),) * len(d) for i, d in
                                      enumerate(drawn)), target, limit, Fraction(0))
        return kind, bool(values) and one_value(values)
    kind, values = adjusted(drawn, target, limit, Fraction(1, 200))
    if name == "a*" or not values:
        return kind, bool(values) and one_value(values)
    said = re.fullmatch(r"rare loss q=(0\.\d+) L=(L_floor|L_max)", name)
    assert said is not None
    rate, gain, loss = Fraction(said[1]), Fraction(0), Fraction(0)
    sizes = floors if said[2] == "L_floor" else [limit] * len(drawn)
    for d, size in zip(values, sizes):
        some_ = [x for x in d if x]
        taken = rate if some_ and size > 0 else Fraction(0)
        loss += taken * size
        gain += (Fraction(len(some_), len(d)) - taken) * sum(some_) / len(some_) if some_ else 0
        if taken and size > limit:
            return "infeasible", False
    need = target * len(drawn) + loss
    if gain <= 0 or need <= 0 or any(abs(x) * need > limit * gain for d in values for x in d):
        return "infeasible", False
    return "mixture", one_value([x * need / gain for x in d] + (
        [-size] if any(d) and size > 0 else []) for d, size in zip(values, sizes))


@functools.lru_cache(maxsize=None)
def kinds_of(given: bytes) -> Dict[str, Tuple[Tuple[str, bool], ...]]:
    """Under every construction what `kind_of` says of each of the 200 outer draws of an input of the study
    (A.10, 7). The draws are made again from their registered seeds: five of the five values of each
    start with replacement. The samples of a draw are not."""
    stated = loaded(given)
    values = [[Fraction(x) for x in d] for d in stated["differences"]]
    floors, limit = [Fraction(x) for x in stated["floors"]], Fraction(stated["largest"])
    drawn: List[Fives] = []
    for k in range(DRAWS):
        seed = hashlib.sha256(f"t15|power|plan=registered|starts={len(values)}|draw={k}|use=outer"
                              .encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed[:16], "big")))
        drawn.append(tuple(tuple(d[i] for i in rng.integers(0, 5, 5).tolist()) for d in values))
    return {name: tuple(kind_of(name, d, floors, limit) for d in drawn) for name in STUDY}


@well_formed()
def powered(row: Json, starts: int, units: int, given: Json) -> bool:
    """The rule of 13.7 on the rejections of the 200 outer draws of a stored power study of the input
    `given`. It has to be whole: every construction with every draw, a draw without a population with
    no rejection at its place, the kinds, the percentiles, and the comparison with the registered
    number of resamples."""
    where, made = f"the power study of {starts}x{units}", row["constructions"]
    require(set(row) == {"design", "plan", "target", "resamples", "starts without a loss at L_floor",
                         "constructions", "agreement", "meets the power rule"}
            and set(row["agreement"]) == {"compared", "differ", "computed again at 9,999"} and all(
                set(x) == {"samples of a draw", "10th percentile", "median", "90th percentile",
                           "draws", "not evaluable samples", "rejections"} for x in made.values()),
            f"{where}: other fields")
    require(canonical([row["design"], row["plan"], row["target"], row["resamples"], {
        name: x["samples of a draw"] for name, x in made.items()}]) == canonical([
            f"{starts}x{units}", "registered", "1/20", STUDY_RESAMPLES, STUDY]),
            f"{where}: another study")
    require(whole_number(row["starts without a loss at L_floor"], starts, where)
            == sum(Fraction(x) <= 0 for x in given["floors"]), f"{where}: other loss sizes")
    ranked = {}
    for name, x in made.items():
        listed = [whole_number(k, STUDY[name], where) for k in x["rejections"]]
        require(len(listed) == DRAWS, f"{where}: {len(listed)} draws")
        kinds, still = zip(*kinds_of(canonical(given))[name])
        require(not any(k for k, one in zip(listed, still) if one),
                f"{where}: {name}, a rejection of a draw without a variance")
        require(not any(k for k, kind in zip(listed, kinds) if kind in NO_POPULATION),
                f"{where}: {name}, a rejection of a draw without a population")
        require(canonical(x["draws"]) == canonical(collections.Counter(kinds)),
                f"{where}: {name}, other kinds of its draws")
        counts, empty = sorted(listed), sum(kind in NO_POPULATION for kind in kinds)
        idle = whole_number(x["not evaluable samples"],
                            (DRAWS - empty) * STUDY[name] - sum(counts), where)
        require(idle >= STUDY[name] * sum(still), f"{where}: {name}, too few samples that are not "
                                                  f"evaluable for its draws without a variance")
        if name == "a*":
            seen, differ = (whole_number(row["agreement"][k], COMPARED, where)
                            for k in ("compared", "differ"))
            require(seen == min(COMPARED, (DRAWS - empty) * SAMPLES) and differ <= seen
                    and row["agreement"]["computed again at 9,999"] is (100 * differ > seen),
                    f"{where}: the comparison with 9,999 resamples")
            # one sample of every draw with a population in turn, until there are enough of them
            turn = [one for kind, one in zip(kinds, still) if kind not in NO_POPULATION]
            sure = sum(turn[i % len(turn)] for i in range(seen))
            require(differ <= seen - sure, f"{where}: a sample without a variance that the comparison "
                                           f"decided in two ways")
        require([x[of] for of in ("10th percentile", "median", "90th percentile")]
                == [str(Fraction(counts[DRAWS * at // 10 - 1], STUDY[name])) for at in (1, 5, 9)],
                f"{where}: another result than its draws give")
        ranked[name] = counts
    rule = ranked["a*"]
    meets = rule[DRAWS // 2 - 1] >= MEDIAN and rule[DRAWS // 10 - 1] >= LOW
    require(row["meets the power rule"] is meets, f"{where}: another result than its draws give")
    return meets


def hours_of(evidence: Json) -> float:
    """What the account of the study said at the end of a pass."""
    hours = evidence["processor-hours"]
    require(type(hours) is float and STUDY_USED <= hours <= STUDY_CEILING,
            f"the study used {hours!r} processor-hours, of {STUDY_USED} to {STUDY_CEILING}")
    return float(hours)


@well_formed()
def selected(evidence: Json, starts: int) -> Tuple[int, bool]:
    """The first candidate, in ascending units, whose nine cells meet the standard and whose power
    study meets its rule, from the evidence of every candidate tried and of no other; 0 units and
    False when none does."""
    require(set(evidence) == {"format", "pass", "source", "environment", "input", "prepared",
                              "candidates", "designs", "secondary", "processor-hours"}
            and type(evidence["candidates"]) is list and all(
        set(c) == {"units", "cells", "power"} for c in evidence["candidates"]),
        "the evidence of the design has other fields")
    require(evidence["format"] == "maaos-t15-calibration/4" and evidence["source"] == sha(
        (Path(__file__).resolve().parent / "t15_stats.py").read_bytes()),
        "the evidence of the design is of another procedure")
    require(evidence["pass"] == ORIGINAL, f"the evidence of the design is of the pass "
                                          f"{evidence['pass']!r}, and not of the original one")
    made_with = evidence["environment"]
    require(type(made_with) is dict and sorted(made_with) == ["numpy", "python"] and all(
        type(x) is str and re.fullmatch(r"[0-9]+([.][0-9a-zA-Z+]+)+", x)
        for x in made_with.values()),
        f"the evidence was made with {made_with!r}, which names no version of Python and of numpy")
    hours_of(evidence)
    prepared = evidence["prepared"]
    require(type(prepared) is str and re.fullmatch("[0-9a-f]{64}", prepared) is not None,
            "the evidence does not name the file of its input")
    given = evidence["input"]
    require(set(given) == {"differences", "floors", "largest"},
            "the validation input of the evidence has other fields")
    require(type(given["differences"]) is type(given["floors"]) is list
            and len(given["differences"]) == len(given["floors"]) == starts
            and all(type(x) is list and len(x) == 5 for x in given["differences"]),
            f"the evidence of the design is not of {starts} starts")
    require(all(type(x) is str and str(Fraction(x)) == x for x in itertools.chain(
        *given["differences"], given["floors"], [given["largest"]]))
        and all(10 ** 9 % Fraction(x).denominator == 0 for d in given["differences"] for x in d),
        "the validation input of the evidence is not in its form")
    tried = list(evidence["candidates"])
    for units in DESIGNS.get(starts, ()):
        require(bool(tried) and type(tried[0]["units"]) is int and tried[0]["units"] == units,
                f"no evidence for the candidate of {units} units")
        now = tried.pop(0)
        failed = failures(now["cells"], [("4", null, (units,) * starts) for null in NULLS["4"]])
        require(not failed or now["power"] is None, f"a power study of {units} units, which failed")
        if not failed and powered(now["power"], starts, units, given):
            require(not tried, "evidence for a candidate after the selected one")
            return units, True
    require(not tried, "evidence for a design that is no candidate")
    return 0, False


@well_formed()
def exploratory(evidence: Json, units: Sequence[Json], starts: Mapping[str, Json]
                ) -> Dict[str, str]:
    """Every secondary endpoint without a calibration that met the standard, with the reason, at the
    units that this run gives it."""
    designs: Dict[str, Tuple[int, ...]] = {}
    for item in NULLS:
        first, second, _, strata, relevant, *_ = ITEMS[item]
        found = collections.Counter(
            u["start"] for u in units if {first, second} <= set(u["arms"])
            and starts[u["start"]]["gated"] and starts[u["start"]]["stratum"] in strata
            and (starts[u["start"]]["relevant"] or not relevant))
        designs[item] = tuple(found[s] for s in sorted(found))
    del designs["4"]
    require(canonical(evidence["designs"]) == canonical({i: list(d) for i, d in designs.items()}),
            "the secondary endpoints were calibrated at other designs")
    return {**{item: "no start is in its population" for item, d in designs.items() if not d},
            **failures(evidence["secondary"], [
                (item, null, d) for item, d in designs.items() if d for null in NULLS[item]])}


def differences(a: Any, b: Any, at: Tuple[Union[str, int], ...] = ()
                ) -> Iterator[Tuple[Union[str, int], ...]]:
    """The places at which two JSON values differ, each by the keys that lead to it."""
    if type(a) is type(b) is dict:
        for key in sorted({*a, *b}):
            if key in a and key in b:
                yield from differences(a[key], b[key], (*at, key))
            else:
                yield *at, key
    elif type(a) is type(b) is list and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, (*at, i))
    elif canonical(a) != canonical(b):
        yield at


def check_regeneration(original: Path, again: Path, which: str) -> float:
    """The evidence of this regeneration of the study agrees with that of the original pass (A.11,
    10; A.12, 5): each names its pass, and every other value of the one is at its place in the other,
    but for the processor-hours. Those are what the one account said, so that the later pass has more
    of them, which a copy of the original has not. They are given back. Whether the original is whole,
    `selected` says."""
    with well_formed():
        stated = []
        for path in (original, again):
            data = path.read_bytes()
            stated.append(loaded(data))
            require(canonical(stated[-1]) + b"\n" == data, f"{path.name} is not in its form")
        for path, evidence, named in zip((original, again), stated, (ORIGINAL, which)):
            require(evidence["pass"] == named, f"{path.name} is of the pass {evidence['pass']!r}, "
                                               f"and not of {named!r}")
        differ = ["/".join(map(str, at)) for at in differences(*stated)
                  if at not in {(name,) for name in PASS_ALONE}]
        require(not differ, f"{again.name} and {original.name} differ at {len(differ)} places, "
                            f"the first of them {''.join(differ[:1])!r}")
        first, second = map(hours_of, stated)
        require(first < second, f"{again.name} states {second} processor-hours and {original.name} "
                                f"{first}: it is no later pass of the same account")
        return second


def regeneration_files(which: str) -> Tuple[str, str]:
    """The names of the evidence and of the record of a regeneration of the study."""
    k = which.removeprefix("regeneration ")
    return f"study_evidence_regeneration_{k}.json", f"study_comparison_regeneration_{k}.json"


@well_formed()
def check_passes(design: Path, approved: Path) -> Json:
    """Both regenerations of the study beside the study input and the original evidence (A.12, 5):
    the owner approved each of them for this input and this evidence; its evidence names it and
    agrees with the original one, compared here; and its record says of what it is what the files
    give. Returns the digests that the manifest of the final run has of them."""
    entry = approval_of(approved).get(REGENERATIONS_APPROVED)
    require(entry is not None, "no regeneration of the study is approved")
    first, original = (design / name for name in (STUDY_INPUT, STUDY_EVIDENCE))
    named = {"input": sha(first.read_bytes()), "evidence": sha(original.read_bytes())}
    require({k: entry[k] for k in named} == named,
            "the regenerations are approved for another input or for other evidence of the study")
    out, hours, of = {}, [], loaded(original.read_bytes())
    for which in REGENERATIONS:
        require(which in entry["passes"], f"{which} of the study is not approved")
        evidence, record = (design / name for name in regeneration_files(which))
        for path in (evidence, record):
            require(path.is_file(), f"{which} of the study: {path.name} is not there")
        hours.append(check_regeneration(original, evidence, which))
        data = record.read_bytes()
        told = loaded(data)
        require(canonical(told) + b"\n" == data, f"{record.name} is not in its form")
        ran = told["approval"]["passes"]
        require(ran == [x for x in REGENERATIONS if x in ran] and which in ran,
                f"{record.name}: {which} ran without its approval")
        due = {"format": RECORD_FORMAT, "pass": which, "original": named["evidence"],
               "regeneration": sha(evidence.read_bytes()), "study input": named["input"],
               "source": of["source"], "environment": of["environment"],
               "approval": {**named, "passes": ran}, "equal": dict.fromkeys(STUDY_PARTS, True),
               "left out": list(PASS_ALONE)}
        for name in sorted({*told, *due}):
            require(name in told and name in due and canonical(told[name]) == canonical(due[name]),
                    f"{record.name}: {name!r} is not what the files give")
        out[which] = {"evidence": due["regeneration"], "comparison": sha(data)}
    require(len(set(hours)) == len(hours), "two regenerations with the same processor-hours, which "
                                           "are the total of one account")
    return out


#: The part of the manifest of the final run that A.16, 4 adds to it.
ADDED = "added after the validation"


def check_added(benchmark: Json) -> None:
    """The arms and the nine comparisons that A.16, 4 adds, whole and nothing else, written out from
    the constants of this file."""
    due = {"arms": ["S0-100", "S0-1000", "S0-10000"], "on every unit with": "S0", "comparisons": [{
        "first": "S1", "second": arm, "outcome": outcome, "as item": item, "strata": list(strata),
        "good for S1": good, "margin": margin and str(margin), "discordant units at least": least}
        for arm, outcome in NINE for item, _, strata, good, margin, least in [ASKED[outcome]]],
        "level of the family": "1/20", "level of a comparison": "1/180"}
    require(ADDED in benchmark and canonical(benchmark[ADDED]) == canonical(due),
            f"the part {ADDED!r} of the manifest is not that of A.16")


def expected(benchmark: Json, set_: str) -> Json:
    """The protocol that a manifest asks of a run on validation or final data. On final data the
    screen has filled the strata, the gaps, the planning-relevant starts and their streams, and the
    stricter factors of S0 run on every unit that has S0 (A.16, 4)."""
    b, after = benchmark, benchmark["after the screen"]
    require(set_ == "final" or ADDED not in b, f"a part {ADDED!r} on {set_} data")
    stratum = dict(b["strata before the screen"])
    listed = [dict(r) for r in b["units"][set_]["rows"]]
    relevant: List[str] = []
    selection: Json = {"starts": 0, "units": 0, "confirmatory": False}
    without: Dict[str, str] = {}
    if set_ == "final":
        require(set(after["strata"]) == {s for s, x in stratum.items() if x == "R2"}
                and set(after["strata"].values()) <= {"B", "O"}, "a start that was not screened")
        stratum.update(after["strata"])
        gaps = {s: [Fraction(g) for g in x] for s, x in after["gaps"].items()}
        require(set(gaps) == set(stratum) and all(len(x) == b["screen"]["streams"]
                                                  for x in gaps.values()), "a gap is missing")
        relevant = [s for s in stratum if sum(gaps[s]) >= Fraction(1, 20) * len(gaps[s])]
        require(sorted(after["planning-relevant"]) == sorted(relevant),
                "other planning-relevant starts than the gaps give")
        mine = [r["id"] for r in b["populations"]["starts"] if r["id"] in relevant
                and r["group"] in ("single", "double") and stratum[r["id"]] == "E"]
        streams = after["streams of a planning-relevant start"]
        require(streams in b["units"]["final"]["stream options of a planning-relevant start"],
                f"{streams} streams")
        base = 1 + max(r["stream"] for r in listed if stratum[r["start"]] == "E")
        listed += [{"unit": len(listed) + i, "start": s, "stream": k,
                    "arms": b["units"]["final"]["arms of an added unit"]}
                   for i, (s, k) in enumerate((s, k) for s in mine for k in range(base, streams))]
        chosen, passed = selected(after["calibration"], len(mine))
        # Without a design the planning-relevant starts keep the units of every start of E.
        require(streams == (chosen if passed else base), f"{streams} streams, which the evidence of "
                                                         f"the design does not give")
        selection = {"starts": len(mine), "units": streams, "confirmatory": passed}
        check_added(b)
        for row in listed:
            row["arms"] = [*row["arms"], *(STRICTER if "S0" in row["arms"] else ())]
    look, used = b["seeds"]["evaluation indices by look"], b["what a run is computed with"]
    require(used["settings sha256"] == sha(canonical(used["solver settings"])),
            "the solver settings of the benchmark have another digest")
    loop, loop_arms = open_loop_units(b, set_)
    group = {r["id"]: r["group"] for r in b["populations"]["starts"]}
    starts = {r["id"]: {
        "stratum": stratum[r["id"]], "gated": group[r["id"]] in ("single", "double"),
        "relevant": r["id"] in relevant, "null": group[r["id"]] == "null",
        "document": r["document"]} for r in b["populations"]["starts"]}
    if set_ == "final":
        without = exploratory(after["calibration"], listed, starts)
    return {
        "true": b["populations"]["true document"], "budget": used["budget"],
        "settings": used["settings sha256"], "looks": b["refitting"]["scheduled looks"],
        "evaluation": {end: b_ - a + 1 for end, (a, b_) in look.items()},
        "held_out": b["held-out"]["episodes"] if set_ in b["held-out"]["sets"] else 0,
        "starts": starts, "units": listed, "selection": selection,
        "uncalibrated": without, "open_loop": len(loop),
        "open_loop_arms": loop_arms, "format": RAW_FORMAT,
        "sources": {name: b["final B"][name]["sha256"] for name in SOURCES}}


# ── the live pass (16.4, 16.5; A.8, 13 to 15) ───────────────────────────────────────────────
#: What a stored line holds, and the ends of a completion that is not whole.
ANSWER = {"unit", "arm", "end", "round", "kind", "request", "sample", "model", "completion", "answer",
          "attempts", "cycles", "tokens", "finish", "cut"}
CUT = ("length", "content_filter")
#: A logical request (its unit and digest), and one time that it was made: arm, look, round, kind.
Asked = Tuple[int, str]
Use = Tuple[str, int, int, str]


@dataclasses.dataclass
class Fate:
    """What the ledger says of a logical request: its cycles, the times that it was made, the one
    that was sent last, and whether a pause gave it a second cycle."""
    cycles: List[Json] = dataclasses.field(default_factory=list)
    uses: List[Use] = dataclasses.field(default_factory=list)
    sent: Optional[Use] = None
    again: bool = False

    @property
    def answered(self) -> bool:
        return any(c["ok"] for c in self.cycles)

    @property
    def over(self) -> bool:
        return len(self.cycles) == 2 or bool(self.cycles) and (self.answered or not self.again)


def usage(stated: Any) -> Tuple[Optional[int], Optional[int]]:
    """The tokens of the prompt and of the completion of a cycle, each a whole number that is not
    negative, or None when it is not known. Anything else is no usage and is refused."""
    require(type(stated) is list and [type(n) in (int, type(None)) for n in stated] == [True, True]
            and min(n or 0 for n in stated) >= 0, f"{stated!r} is no usage of tokens")
    return stated[0], stated[1]


def spending(lines: Sequence[Json], run: str, budget: Json) -> Tuple[Dict[Asked, Fate], Json, Json]:
    """The ledger of a pass that ended, event by event against 16.4 and the approved budget: what
    became of every logical request, the event of the end, and what was spent. The first event that
    its past does not give is refused, and so is the first cycle after which the tokens or the money
    are above the approval, and any stop."""
    each = [Fraction(budget[f"US dollars for a million {k} tokens"]) / 10 ** 6
            for k in ("prompt", "completion")]
    most = [budget[f"{k} tokens of an attempt at most"] for k in ("prompt", "completion")]
    limit, largest = Fraction(budget["US dollars at most"]), sum(
        (n * x for n, x in zip(most, each)), Fraction(0))
    template, size = budget["template tokens of an attempt at most"], 0
    fates: Dict[Asked, Fate] = {}
    flight: Optional[Asked] = None                        # sent, and its cycle not over
    owed: Optional[Asked] = None                          # failed, and has to be given a pause
    paused: Optional[Asked] = None
    attempts, pauses, cost, ended = 0, 0, Fraction(0), None
    for n, e in enumerate(lines):
        what, key, where = e["event"], (e.get("unit", -1), e.get("request", "")), f"ledger, line {n}"
        require(e["n"] == n and ended is None, f"{where}: a line is missing, or one after the end")
        require(owed is None or what == "pause", f"{where}: a failed cycle without its pause")
        fate = fates.get(key, Fate())
        if what == "sent":
            fates[key] = fate
            left = {"rounds": ROUNDS - 1 - e["round"],
                    "requests": budget["logical requests"] - len(fates),
                    "attempts": budget["provider attempts"] - attempts - CYCLE,
                    "US dollars": str(limit - cost - CYCLE * largest)}
            require(flight is None and paused is None and e["run"] == run
                    and e["sample"] == e["unit"] and e["cycle"] == len(fate.cycles) + 1
                    and (not fate.cycles or not fate.over), f"{where}: a request that 16.4 does "
                                                            f"not give")
            require(e["left"] == left and all(Fraction(x) >= 0 for x in left.values()),
                    f"{where}: other budgets than {left}")
            size = e.get("bytes", 0)
            require(type(size) is int and 0 < size <= most[0] - template,
                    f"{where}: {size!r} bytes, which can be more tokens than approved")
            fate.sent, flight = (e["arm"], e["end"], e["round"], e["kind"]), key
            fate.uses += [fate.sent] if fate.sent not in fate.uses else []
        elif what == "cycle":
            require(key == flight and e["cycle"] == len(fate.cycles) + 1
                    and type(e["attempts"]) is int and 1 <= e["attempts"] <= CYCLE
                    and e["attempts"] == (CYCLE if e["interrupted"] else len(e["log"])),
                    f"{where}: the end of another cycle")
            used = usage(e.get("tokens"))
            known = e["ok"] and not e["interrupted"] and None not in used
            cost += (e["attempts"] - known) * largest + (
                sum((t * x for t, x in zip(e["tokens"], each)), Fraction(0)) if known else 0)
            over = [name for name, n, m in (
                ("prompt tokens", used[0], most[0]), ("completion tokens", used[1], most[1]),
                ("tokens of the bytes", used[0], size + template), ("US dollars", cost, limit))
                if n is not None and n > m]
            require(not over, f"{where}: above the approval in {' and '.join(over)}")
            attempts, flight = attempts + e["attempts"], None
            fate.cycles.append(e)
            if not e["ok"] and len(fate.cycles) == 1 and pauses < SECOND_CYCLES:
                owed = key
        elif what == "pause":
            require(key == owed and e["pause"] == pauses + 1 and fate.sent is not None
                    and e["arm"] == fate.sent[0], f"{where}: a pause that 16.4 does not give")
            owed, paused, pauses, fate.again = None, key, pauses + 1, True
        elif what == "resumed":
            require(paused is not None, f"{where}: the end of no pause")
            paused = None
        elif what == "shared":
            use = (e["arm"], e["end"], e["round"], e["kind"])
            require(fate.over and key not in (flight, paused) and use not in fate.uses
                    and fate.sent is not None and use[3] == fate.sent[3],
                    f"{where}: a request that is not made again")
            fate.uses.append(use)
        elif what == "ended":
            require(flight is None and paused is None and all(f.over for f in fates.values()),
                    f"{where}: the end of a pass with a request that is not over")
            ended = e
        else:
            require(False, f"{where}: {what!r}, {e.get('reason')!r}: a pass that was stopped is "
                           f"not evaluated")
    require(ended is not None, "the live pass has not ended")
    assert ended is not None
    return fates, ended, {"logical requests": len(fates), "provider attempts": attempts,
                          "pauses": pauses, "US dollars at most": round(float(cost), 6)}


# ── the event log ───────────────────────────────────────────────────────────────────────────
IN_EFFECT = ("provisional", "permanent")


def statuses(log: Sequence[Json]) -> Dict[int, str]:
    """The last status written for every change and withdrawal of a log."""
    out: Dict[int, str] = {}
    for e in log:
        if e["kind"] == "status":
            out[e["refers"]] = e["status"]
        else:
            out[e["number"]] = IN_EFFECT[0]
    return out


def in_effect(log: Sequence[Json]) -> List[Json]:
    """The changes in effect after a log, in its order: the ones that were not rolled back and
    that no withdrawal in effect takes away."""
    live = {n for n, status in statuses(log).items() if status in IN_EFFECT}
    away = {e["refers"] for e in log if e["kind"] == "withdrawal" and e["number"] in live}
    return [e for e in log if e["kind"] == "change" and e["number"] in live - away]


#: After the changes in effect of a log: the document, its entries, and the changes left out because
#: they do not apply there, since they rest on one that is gone.
Head = Tuple[str, List[Json], FrozenSet[int]]


def active(log: Sequence[Json]) -> Dict[int, str]:
    """The status of the changes and of the withdrawals in effect."""
    now, changes = statuses(log), {e["number"] for e in in_effect(log)}
    return {e["number"]: now[e["number"]] for e in log if e["number"] in changes
            or e["kind"] == "withdrawal" and now[e["number"]] in IN_EFFECT}


def told(text: str) -> List[Any]:
    """A record as the raw files have it, from the text that a rollback gives of it."""
    x = loaded(text)

    def state(said: str) -> List[Any]:
        return [[name, args.split(",") if args else []]
                for name, args in re.findall(r"(\w+)\(([^)]*)\)", said)]
    if "initial" in x:
        return ["initial", state(x["initial"])]
    heard = x["seen"].partition(" | ")[2]
    return ["step", state(x["pre"]), x["call"], state(x["post"]),
            [c.partition("=")[2] for c in heard.split()]]


class Events:
    """Judges the events of a unit and arm one by one, each after those before it: is it one that
    the rule of the arm can make there. `head` gives the document after a log, `possible` whether a
    document allows a record, and `records` are the evidence of the unit, None where the raw files
    have none (the open loop). What the event says of its reason is not taken: the reason is
    computed again. Two reasons are read and not computed: a ratio of likelihoods and the counts of
    a withdrawal's trials. `records` are those up to the look whose events are judged."""

    def __init__(self, arm: str, head: Callable[[Sequence[Json]], Head],
                 possible: Callable[[str, Sequence[Any]], bool],
                 records: Optional[Sequence[Sequence[Any]]], unit: int = -1) -> None:
        self.arm, self.head, self.possible, self.records = arm, head, possible, records
        self.unit = unit
        self.log: List[Json] = []

    def add(self, e: Json, closed: bool, where: str) -> None:
        """After a class-B fault (`closed`) nothing is tested, confirmed forward, reversed or
        withdrawn; R1 and the forced repairs go on (decision 4)."""
        kind = e["kind"]
        require(self.arm not in STATIC + REFIT, f"{where}: an event of an arm that changes nothing")
        require(e["number"] == len(self.log),
                f"{where}: event {e['number']} in the place of {len(self.log)}")
        require(kind in ("change", "withdrawal", "status"), f"{where}: an event of the kind {kind!r}")
        {"change": self._change, "withdrawal": self._withdrawal, "status": self._status}[kind](
            e, closed, where)
        self.log.append(e)

    def now(self, where: str) -> Tuple[str, List[Json]]:
        """The document after the events so far, and its entries."""
        document, entries, out = self.head(self.log)
        require(not out, f"{where}: a change in effect rests on one that is gone")
        require(self.arm not in HISTORICAL or set(active(self.log).values()) <= {IN_EFFECT[1]},
                f"{where}: a historical change without its status")
        return document, entries

    def _change(self, e: Json, closed: bool, where: str) -> None:
        made, category = {op["op"] for op in e["operations"]}, e["category"]
        require(category == "historical" if self.arm in HISTORICAL else
                category in FORMS and bool(made) and made <= FORMS[category],
                f"{where}: {sorted(made)} as a change {category!r}")
        require(not closed or category != "T", f"{where}: tested after a fault")
        mine = [x for x in self.log if x["kind"] == "change" and x["look"] == e["look"]]
        require(len(mine) < MOST_CHANGES, f"{where}: more than {MOST_CHANGES} changes")
        if category in FORCED and self.records is not None:
            now = self.head(self.log)[0]
            require(not all(self.possible(now, r) for r in self.records),
                    f"{where}: a repair that no record asks for")

    def _withdrawal(self, e: Json, closed: bool, where: str) -> None:
        now = active(self.log)
        of = self.log[e["refers"]] if e["refers"] in now else {}
        require(self.arm not in HISTORICAL and of.get("category") == "F1",
                f"{where}: a withdrawal of no relaxation in effect")
        require(not closed, f"{where}: withdrawn after a fault")
        require(all(x == IN_EFFECT[1] for n, x in now.items() if n != e["refers"]),
                f"{where}: withdrawn while another change is provisional")

    def _status(self, e: Json, closed: bool, where: str) -> None:
        status, details, now = e["status"], e["details"], active(self.log)
        require(e["refers"] in now, f"{where}: the status of an event not in effect")
        if self.arm in HISTORICAL:
            require(status == IN_EFFECT[1] and e["refers"] == e["number"] - 1
                    and self.log[-1]["look"] == e["look"],
                    f"{where}: the status {status!r}")
            return
        of = self.log[e["refers"]]
        if status == "withdrawn with another":
            cause = [i for i, x in enumerate(self.log) if x["kind"] == "status" and (
                x["status"], x["refers"], x["look"]) == ("rolled back", details["with"], e["look"])]
            require(bool(cause) and e["refers"] in self.head(self.log[:cause[0] + 1])[2],
                    f"{where}: withdrawn with a change that it does not rest on")
            return
        require(now[e["refers"]] == IN_EFFECT[0], f"{where}: the event is not provisional")
        require(of["look"] < e["look"], f"{where}: judged in the look that made it")
        if status == IN_EFFECT[1]:
            require(not closed, f"{where}: confirmed after a fault")
            require(set(details) == {"forward"} if of["kind"] == "change" else
                    bool(details["trials"]) and all(t["identified"] >= TRIALS and not t["excluded"]
                                                    for t in details["trials"]),
                    f"{where}: confirmed without its reason")
            return
        require(status == "rolled back" and details["rule"] in ("R1", "R2"),
                f"{where}: the status {status!r}")
        if details["rule"] == "R2":
            require(not closed, f"{where}: reversed after a fault")
            require(of["kind"] == "change" and of["category"] == "T",
                    f"{where}: the reverse test of a change that was not tested")
            return
        before, after = self.head(self.log)[0], self.head([*self.log, e])[0]
        against = [fixed(told(x)) for x in details["against"]]
        require(bool(against) and all(
            not self.possible(before, r) and self.possible(after, r) for r in against),
            f"{where}: rolled back by R1 with no record against it")
        require(self.records is None or set(against) <= set(map(fixed, self.records)),
                f"{where}: rolled back by a record that the unit does not have")


def structural(events: Sequence[Json], documents: Sequence[str]) -> int:
    """How many structural changes these events are, with the document before the first and after
    each (A.10, 2): every adoption and every withdrawal, and a status only when the document after it
    is another one."""
    return sum(e["kind"] in ("change", "withdrawal") or documents[i] != documents[i + 1]
               for i, e in enumerate(events))


def greedy(episode: int) -> bool:
    """Whether a learning episode follows the policy: below 80 every even one, from 80 on all but
    those that leave 1 when divided by 4 (16.4)."""
    return episode % (2 if episode < 80 else 4) != 1


def replayed(start: Json, events: Sequence[Json]) -> Tuple[Json, List[Json], FrozenSet[int]]:
    """The changes in effect applied one after the other to the start: the document, every change as
    it is stated there, and those that do not apply. A case that an event made has the identifier it
    gets here, and a new parameter whose name is taken the next free one."""
    lineage, entries, out = open_lineage(start), [], set()
    made: Dict[Tuple[int, int], str] = {}
    for e in events:
        if any((event, i) not in made for _, event, i in e["names"]):
            out.add(e["number"])
            continue
        of = {case: made[event, i] for case, event, i in e["names"]}
        taken = {p["name"] for p in lineage.document()["domain"].get("parameters") or []}
        for op in e["operations"]:
            if op["op"] == "add_parameter":
                name, n = op["name"], 0
                while name in taken:
                    name, n = f"learned_{n + 1}", n + 1
                taken.add(name)
                of[op["name"]] = name

        def named(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: named(v) for k, v in x.items()}
            return [named(v) for v in x] if isinstance(x, list) else (
                of.get(x, x) if isinstance(x, str) else x)
        operations = named(e["operations"])
        try:
            lineage = commit(lineage, apply(lineage, tuple(
                operation_from_json(op) for op in operations)), PatchStamp("0", "t15"))
        except PatchRefused:
            out.add(e["number"])
            continue
        made.update({(e["number"], i): case
                     for i, case in enumerate(lineage.entries[-1].id_map.created)})
        entries.append({"event": e["number"], "operations": operations})
    return lineage.document(), entries, frozenset(out)


# ── a run ───────────────────────────────────────────────────────────────────────────────────
#: item -> the random stream of its analysis with its number of resamples.
Stream = Callable[[str], Tuple[np.random.Generator, int]]
#: The set, a generated model, a sampler stream and some numbers of episodes -> the unit.
Generator = Callable[[str, str, int, Sequence[int]], Drawn]


#: How an episode of the executive can end, by the letter that its line begins with. The policy of
#: this composition does not halt after repeated failures.
ENDS = {"g": "goal_reached", "n": "halted_no_plan", "b": "budget_exhausted", "f": "faulted"}
#: The accepted attempts that are one primitive step, and the longest of the others: 22 cells of the
#: grid are no wall, and a walk visits none of them twice.
SHORT, WALK = ("ClearJam", "CooperateOpen", "Inspect"), 21
#: The executive's budget of attempts (15.6).
ATTEMPTS = 50


class Told(NamedTuple):
    """The line of an episode (A.11, 1): how it ended, how many attempts the executive made, how many
    of them have a result and an observation, and the primitive steps of the backend."""
    end: str
    made: int
    whole: int
    steps: int


def read_lines(tally: Json, who: str) -> List[Told]:
    """The lines of a tally, each in its one form."""
    require(type(tally["lines"]) is str, f"{who}: its lines")
    out, seen = [], {}
    for word in tally["lines"].split():
        if word not in seen:
            parts = word[1:].split(".")
            require(word[0] in ENDS and len(parts) == 3 and all(
                p.isascii() and p.isdigit() and str(int(p)) == p for p in parts),
                f"{who}: {word!r} is no line of an episode")
            seen[word] = Told(word[0], *map(int, parts))
        out.append(seen[word])
    require(" ".join(f"{x.end}{x.made}.{x.whole}.{x.steps}" for x in out) == tally["lines"],
            f"{who}: its lines")
    return out


def check_line(x: Told, stop: Optional[Json], budget: int, where: str) -> None:
    """An episode that the executive can have. The goal is tested before the budget, and the budget
    before a plan is asked for; a fault that drew nothing leaves whole attempts behind it."""
    require((x.end == "f" or x.steps >= BACKEND_STEPS) == (stop is not None),
            f"{where}: a stop that is not named, or one of no stopped episode")
    kind = stop["class"] if stop is not None else None
    if stop is not None:
        require((stop["end"], stop["primitive"]) == (ENDS[x.end], x.steps),
                f"{where}: another end than its stop")
    if kind == "B":
        assert stop is not None
        possible = (x.whole in (x.made, x.made - 1) and 0 <= x.whole and x.made <= budget
                    if stop["began"] else x.made == x.whole == x.steps == 0)
    else:
        possible = x.whole == x.made and {
            "g": 0 < x.made <= budget and x.steps > 0, "b": x.made == budget}.get(
                x.end, x.made < budget)
    require(possible, f"{where}: attempts that this end does not have")
    require(x.steps <= WALK * x.made, f"{where}: more primitive steps than its attempts can make")


def check_tally(tally: Json, episodes: int, who: str, first: int = 0, budget: int = ATTEMPTS
                ) -> None:
    """What is said of the episodes of one collection (A.8, 3; A.11, 1), numbered from `first`: how
    many, each that met the backend's limit or was ended by a fault, once, and a line for every
    one. An episode whose initial state was not recorded made no step, and its fault is of class B."""
    stops = tally["stops"]
    require(set(tally) == {"episodes", "most", "stops", "lines"} and type(tally["episodes"]) is int
            and tally["episodes"] == episodes and type(tally["most"]) is int and 0 <= tally["most"] <= BACKEND_STEPS,
            f"{who}: the count of episodes")
    at = [s["episode"] for s in stops]
    require(all(type(e) is int for e in at) and at == sorted(set(at))
            and all(first <= e < first + episodes for e in at),
            f"{who}: an episode that is not of it")
    for s in stops:
        require(set(s) == {"episode", "end", "reason", "primitive", "limit", "hidden", "began",
                           "class"}
                and s["end"] in ENDS.values() and type(s["reason"]) is str
                and s["class"] in ("A", "B", None) and s["hidden"] is (s["class"] == "B")
                and (s["end"] == "faulted") == (s["class"] is not None)
                and type(s["primitive"]) is int and 0 <= s["primitive"] <= tally["most"]
                and s["limit"] is (s["primitive"] >= BACKEND_STEPS)
                and (s["limit"] or s["class"] is not None) and (s["began"] is True or (
                    s["began"] is False and (s["class"], s["primitive"]) == ("B", 0))),
                f"{who}: the episode {s['episode']}")
    require(tally["most"] < BACKEND_STEPS or any(s["limit"] for s in stops),
            f"{who}: an episode at the limit that is not named")
    lines, by = read_lines(tally, who), {s["episode"]: s for s in stops}
    require(len(lines) == episodes, f"{who}: {len(lines)} lines for {episodes} episodes")
    checked = set()
    for e, x in enumerate(lines, first):
        if e in by or x not in checked:
            check_line(x, by.get(e), budget, f"{who}, episode {e}")
        if e not in by:
            checked.add(x)
    require(tally["most"] == max((x.steps for x in lines), default=0),
            f"{who}: another greatest number of primitive steps than its lines have")


def faulted_at_goal(x: Told, stop: Json) -> bool:
    """An episode whose line does not say that it reached the goal, and whose records can (A.12, 2): a
    fault of class B ended it after a whole attempt that moved something. An attempt that is not whole
    was asked for after the goal had been tested, so that the episode was not there."""
    return (stop["class"], stop["began"]) == ("B", True) and x.whole == x.made >= 1 and x.steps >= 1


def check_attempts(reward: Reward, traces: Any, tally: Json, who: str, first: int = 0) -> None:
    """The attempts of evaluation episodes against the lines of their tally, which `check_tally` has
    read (A.11, 4): as many; the goal at the last one, when the episode ended there or a fault of
    class B came after it; and primitive steps that they can have made."""
    lines, by = read_lines(tally, who), {s["episode"]: s["class"] for s in tally["stops"]}
    require(type(traces) is list and len(traces) == len(lines), f"{who}: other episodes")
    checked = set()
    for e, (text, x) in enumerate(zip(traces, lines), first):
        key = text, x, by.get(e)
        if key in checked:
            continue
        checked.add(key)
        where = f"{who}, episode {e}, {text!r}"
        reward(text)                                      # which refuses what is no trace
        letters = text.rstrip("*")
        require(len(letters) == x.made, f"{where}: {x.made} attempts in its line")
        goal = text.endswith("*")
        require(goal is (x.end == "g") or goal and key[2] == "B",
                f"{where}: the goal, and an end that is another one, or the reverse")
        least = most = 0
        for at, c in enumerate(letters):
            if c.isupper():
                continue                                  # refused: the backend did not move
            short = reward.skills[ord(c) - 97] in SHORT
            most += 1 if short else WALK
            if at < x.whole and short or goal and at == len(letters) - 1:
                least += 1
        require(least <= x.steps <= most, f"{where}: {x.steps} primitive steps, which these "
                                          f"attempts do not make")


class Words:
    """The states, the calls and the symbols that a record of a problem can have, by its true
    document (A.11, 3). What a model allows is not asked."""

    def __init__(self, true: Model) -> None:
        self.true, self.starts = true, {s for s, _ in true.g.initial_support()}
        objects = collections.defaultdict(list)
        for o in (*true.domain.constants, *true.problem.objects):
            objects[o.type].append(o.name)
        self.facts = {(str(p.name), given) for p in true.domain.predicates
                      if p.fluent or not p.observable
                      for given in itertools.product(*(objects[t] for t in p.param_types))}
        self.calls, self.symbols = set(all_calls(true)), [c.symbols for c in true.m.channels]
        self._read: Dict[Any, Tuple[int, State, State]] = {}

    def read(self, record: Any, who: str) -> Tuple[int, State, State]:
        """The digest of a record as a number, and the states before and after it."""
        if record not in self._read:
            if record[0] == "initial":
                before = after = state_of(record[1])
                fine = len(record) == 2 and after in self.starts
            else:
                kind, first, call, last, symbols = record
                before, after = state_of(first), state_of(last)
                fine = (kind == "step" and before <= self.facts and after <= self.facts
                        and call in self.calls and len(symbols) == len(self.symbols)
                        and all(s in some for s, some in zip(symbols, self.symbols)))
            require(fine, f"{who}: a record that this problem cannot have: {record!r:.200}")
            self._read[record] = int(sha(canonical(record)), 16), before, after
        return self._read[record]

    def check(self, records: Iterable[Tuple[Any, int]], lines: Sequence[Told],
              stops: Sequence[Json], total: Any, who: str, first: int = 0) -> None:
        """The records of some episodes with their counts against the lines of these episodes, which
        begin with the episode `first`, the stops among them and the sum that the harness counted
        (A.11, 2 and 3)."""
        begun = steps = moved = goals = added = 0
        reached: Dict[State, int] = collections.defaultdict(int)
        left: Dict[State, int] = collections.defaultdict(int)
        for record, n in records:
            number, before, after = self.read(record, who)
            require(type(n) is int and n > 0, f"{who}: a count that is not positive")
            added += number * n
            reached[after] += n
            if record[0] == "initial":
                begun += n
                continue
            steps, moved = steps + n, moved + n * (before != after)
            left[before] += n
            goals += n * self.true.g.is_goal(after)
            require(not self.true.g.is_goal(before), f"{who}: a step after the goal")
        require(begun == len(lines) - sum(not s["began"] for s in stops),
                f"{who}: its evidence is of {begun} episodes")
        whole = sum(x.whole for x in lines)
        require(steps == whole, f"{who}: {steps} steps, and its episodes completed {whole}")
        require(total == format(added % 2 ** 256, "064x"),
                f"{who}: other records than its episodes had")
        require(all(n <= reached[state] for state, n in left.items()),
                f"{who}: a step from a state where no episode was")
        came = sum(x.end == "g" for x in lines)
        more = sum(faulted_at_goal(lines[s["episode"] - first], s) for s in stops)
        require(came <= goals <= came + more,
                f"{who}: {goals} arrivals at the goal, {came} episodes that ended there and {more} "
                f"that a fault can have ended there")
        require(moved <= sum(x.steps for x in lines),
                f"{who}: more changes of the state than primitive steps")


def check_twins(evaluations: Iterable[Tuple[str, Any, Json]]) -> None:
    """Evaluations with the same key, which says the model, the policy and the seeds, have the same
    episodes (A.11, 5). All of a key are read side by side, index by index: those that no fault ended
    there are one and the same, whatever the others are (A.12, 1)."""
    groups: Dict[Any, List[Tuple[str, Json]]] = collections.defaultdict(list)
    for where, key, e in evaluations:
        groups[key].append((where, e))
    for group in groups.values():
        if len(group) < 2:
            continue
        columns = zip(*(zip(e["tally"]["lines"].split(), e["traces"], strict=True)
                        for _, e in group), strict=True)
        for at, told in enumerate(columns):
            seen = {episode: where for episode, (where, _) in zip(told, group)
                    if not episode[0].startswith("f")}
            require(len(seen) < 2, f"the episode at {at}: another one in {' than in '.join(seen.values())}"
                                   f", with the same model, policy and seeds: two outcomes")


# ── the screen, the input of the study and the manifest after them (15.3, 13.7; A.10, 4 to 8) ──
SCREEN_FORMAT, STUDY_FORMAT = "maaos-t15-screen/3", "maaos-t15-study-input/1"
SCREEN_FILES = ("screen.json", "screen_rows.jsonl.gz", "screen_source.json.gz")
STUDY_INPUT, STUDY_EVIDENCE = "study_input.json", "study_evidence.json"
#: Where the files are committed that the manifest of the final run follows from.
DESIGN = APPROVED.parent.parent / "design"
VALIDATION_RUN = APPROVED.parent.parent / "validation"
FILLED, HANDED_OVER, HANDED_PASSES = "after the screen", "handed over", "study regenerations"
SIDES = ("true", "start")
RELEVANT, STREAMS, REPAIRS = Fraction(1, 20), 5, 2
#: The files that make a row of the screen, by hand from A.8, 9.
SCREEN_CODE = ("tests/t6_evaluation.py", "tests/t7_evaluation.py", "tests/t8_data.py",
               "tests/t13_eval.py", "tests/t15_data.py", "tests/t15_eval.py",
               "tests/t15_loop.py", "tests/t15_runs.py",
               "pomdp/*.py", "shared/**/*.py", "runtime/*.py", "kit/*.py", "app/*.py",
               "domains/__init__.py", "domains/cooperative_grid_*po/*.py",
               "functional_layer/custom_env/cooperative_grid/*.py", "julia/*.jl")


#: The other files that a run loads, by hand from A.11, 7.
RUN_CODE = (*SCREEN_CODE, "tests/__init__.py", "tests/fixture_ir_coopgrid_jam_po.py",
            "tests/fixture_ir_coopgrid_wedge_po.py", "tests/t5_artifacts.py", "tests/t8_learning.py",
            "tests/t9_curves.py", "tests/t9_generation.py", "tests/t9_live.py",
            "tests/t10_repair.py", "tests/t11_runs.py", "tests/t11_structure.py",
            "tests/t12_corpus.py", "tests/t13_data.py", "tests/t13_injections.py",
            "tests/t13_runs.py", "tests/t14_data.py", "tests/t14_eval.py", "tests/t14_runs.py",
            "tests/t15_stats.py", "julia/*.toml")
SOURCE_FORMAT, IMPLEMENTATION_FORMAT = "maaos-t15-source/1", "maaos-t15-implementation/1"


def wildcard(text: str) -> str:
    return re.escape(text).replace(r"\*", "[^/]*")


def git_tree(commit: str) -> Optional[str]:
    """The root tree of a commit; None when this repository does not have the commit."""
    require(re.fullmatch("[0-9a-f]{40}", commit) is not None, f"{commit!r} names no commit")
    done = subprocess.run(["git", "-C", str(ROOT), "cat-file", "--batch"], capture_output=True,
                          input=commit.encode() + b"\n")
    if done.returncode or not done.stdout.startswith(f"{commit} commit ".encode()):
        return None
    return done.stdout.split(b"\n", 2)[1].removeprefix(b"tree ").decode()


def check_source(source: Json, patterns: Sequence[str], stated: Json) -> Json:
    """The text of the code that made some evidence (A.11, 8): it has the stated digests, and it is
    every file of these patterns in the git tree that it names, from the root down, each tree with
    the name that its content gives. Where the repository has the commit, the tree is that of the
    commit. Returns the commit, and whether it was at hand."""
    require(set(source) == {"format", "commit", "tree", "trees", "files"}
            and source["format"] == SOURCE_FORMAT, "the source is in another form")
    files = {path: text.encode() for path, text in source["files"].items()}
    forms = {p: re.compile(wildcard(p.replace("**/", "\0")).replace("\0", "(?:[^/]+/)*"))
             for p in patterns}
    require(all(any(form.fullmatch(path) for form in forms.values()) for path in files),
            "the source has a file that is not of the code")
    require(stated == {p: sha(canonical([[path, sha(files[path])] for path in sorted(
        files, key=lambda path: path.split("/")) if form.fullmatch(path)]))
        for p, form in forms.items()}, "the code is not that of its source")
    commit, trees = source["commit"], source["trees"]
    if commit is None:
        require(source["tree"] is None and trees == {}, "a tree of no commit")
        return {"commit": None, "at hand": False}
    above = [re.compile(wildcard("/".join(parts[:n])).replace(r"/[^/]*[^/]*", "(?:/[^/]+)*"))
             for p in patterns for parts in [p.split("/")[:-1]] for n in range(1, len(parts) + 1)]
    named, blobs, folders = {"": source["tree"]}, {}, set()
    for folder in sorted(trees):                            # a folder comes after the ones above it
        rows = trees[folder]
        body = b"".join(b"%s %s\0%s" % (mode.encode(), name.encode(), bytes.fromhex(x))
                        for mode, name, x in rows)
        require(folder in named and hashlib.sha1(
            b"tree %d\0" % len(body) + body, usedforsecurity=False).hexdigest() == named[folder],
            f"the tree of {folder or 'the root'} is another one than its parent has")
        for mode, name, x in rows:
            path = f"{folder}/{name}".lstrip("/")
            if mode == "40000":
                named[path] = x
                folders |= {path} if any(form.fullmatch(path) for form in above) else set()
            elif any(form.fullmatch(path) for form in forms.values()):
                blobs[path] = x
    require(set(trees) == folders | {""}, "the source has not the trees above its files")
    require(blobs == {path: hashlib.sha1(b"blob %d\0" % len(data) + data,
                                         usedforsecurity=False).hexdigest()
                      for path, data in files.items()}, "the source has other files than its tree")
    tree = git_tree(commit)
    require(tree in (None, source["tree"]), "the source is not that of the commit it names")
    return {"commit": commit, "at hand": tree is not None}


def implementation_of(run: Path, sealed: Mapping[str, str]) -> Tuple[Json, Json]:
    """What a run says of the code that made it (A.11, 7), checked against its source, and what
    `check_source` says of the commit."""
    stated, = rows_of(run, IMPLEMENTATION, sealed)
    source, = rows_of(run, SOURCE, sealed)
    require(set(stated) == {"format", "commit", "tree", "source", "code", "python", "numpy"}
            and stated["format"] == IMPLEMENTATION_FORMAT and all(
                type(stated[k]) is str and stated[k] for k in ("python", "numpy")),
            "the implementation is in another form")
    require((stated["source"], stated["commit"], stated["tree"]) == (
        sha(canonical(source) + b"\n"), source["commit"], source["tree"]),
        "the implementation names another source")
    return stated, check_source(source, RUN_CODE, stated["code"])


def code_name(stated: Json) -> str:
    """By what the parts of a run, its live pass and its replay name their implementation."""
    return sha(canonical({k: stated[k] for k in ("code", "python", "numpy")}))


def before_the_screen(benchmark: Json) -> bytes:
    """The bytes of the manifest that was approved for validation, from the one after the screen."""
    b = {k: v for k, v in benchmark.items() if k not in (HANDED_OVER, ADDED)}
    first = b["strata before the screen"]
    b[FILLED] = {"strata": {s: None for s, x in first.items() if x == "R2"},
                 "gaps": {r["id"]: None for r in b["populations"]["starts"]},
                 "planning-relevant": None, "episodes": None, "calibration": None,
                 "streams of a planning-relevant start": None}
    return canonical(b) + b"\n"


def range_of(reward: Reward) -> Tuple[Fraction, Fraction]:
    """The least and the greatest return of an episode, over the traces that repeat one letter: what
    an attempt gives does not depend on the ones before it."""
    letters = [chr(97 + i) for i in range(len(reward.skills))]
    return (min(reward(x * reward.budget) for x in (*letters, "A")),
            max(reward(x + "*") for x in letters))


def mean(reward: Reward, traces: Sequence[str]) -> Fraction:
    """The mean return of these episodes; a text that is there often is read once."""
    return sum((reward(t) * n for t, n in collections.Counter(traces).items()),
               Fraction(0)) / len(traces)


def repaired(lineage: Any, records: Iterable[Any]) -> Optional[Iterator[Tuple[Json, Any]]]:
    """None when no record contradicts the document of this lineage. Otherwise every single repair
    that stage F permits there, written out, with the lineage after it. Which records contradict it
    is judged here; which repairs there are is asked of the lists of stage F (`pomdp.admissible`)."""
    from types import SimpleNamespace

    from pomdp.admissible import Reader, Refusal, admit, effects, relaxations
    from pomdp.compile import observation_text
    from pomdp.fit import Transition
    model = Model(lineage.document())
    against = [r for r in records if trials(model, r) is None]
    if not against:
        return None
    names = [c.name for c in model.m.channels]
    typed = [Transition(state_of(r[1]), r[2], state_of(r[3]), observation_text(
        model.m.visible(state_of(r[3])), r[4], names)) if r[0] == "step" else state_of(r[1])
        for r in against]
    score = SimpleNamespace(evidence=SimpleNamespace(records=typed), contradicted_records=lambda: [
        (i, None, None) for i in range(len(typed))])

    def permitted() -> Iterator[Tuple[Json, Any]]:
        reader = Reader(lineage)
        for patch in (*relaxations(reader, score), *effects(reader, score)):    # type: ignore[arg-type]
            applied = admit(lineage, patch)
            if not isinstance(applied, Refusal):
                yield ({"operations": [operation_to_json(op) for op in patch]},
                       commit(lineage, applied, PatchStamp("0", "t15")))
    return permitted()


@functools.lru_cache(maxsize=None)
def no_two_repairs(document: bytes, records: Tuple[Any, ...]) -> bool:
    """Whether every sequence of at most two repairs leaves a record that contradicts the document."""
    def after(lineage: Any, left: int) -> bool:
        found = repaired(lineage, records)
        return found is not None and (not left or all(after(x, left - 1) for _, x in found))
    return after(open_lineage(loaded(document)), REPAIRS)


def check_repairs(document: Json, stratum: str, repairs: Any, records: Sequence[Any], who: str
                  ) -> None:
    """The stratum of a start with an R2 component: B with at most two repairs after which no record
    contradicts it, each of them one that stage F permits at its place; or O."""
    if stratum == "O":
        require(repairs is None and no_two_repairs(canonical(document), tuple(records)),
                f"{who}: the stratum O, and repairs that explain the evidence")
        return
    require(stratum == "B" and isinstance(repairs, list) and len(repairs) <= REPAIRS,
            f"{who}: the stratum {stratum!r} without its repairs")
    lineage = open_lineage(document)
    for patch in repairs:
        permitted = repaired(lineage, records)
        require(permitted is not None, f"{who}: a repair too many")
        assert permitted is not None
        lineage = next((x for made, x in permitted if canonical(made) == canonical(patch)), None)
        require(lineage is not None, f"{who}: a repair that stage F does not permit there")
    require(repaired(lineage, records) is None, f"{who}: a record that the repairs leave")


def check_screen(benchmark: Json, digest: str, design: Path, documents: Union[Texts, Mapping[str, Json]],
                 policies: Optional[Path] = None) -> List[Json]:
    """The files of a finished screen against the manifest that was approved for validation, with
    the sha256 `digest`: every start once and in order, with the registered seeds, the pinned solver
    and the code of the commit that the header names; and for each stream the values, the tables, the
    returns and the gap that its evidence gives. `documents`: the starts and the true document by
    their digest. `policies`: the directory of the policy files, which are then opened. Returns the
    rows."""
    data = [(design / name).read_bytes() for name in SCREEN_FILES]
    header, lines = loaded(data[0]), gzip.decompress(data[1]).split(b"\n")
    require(lines.pop() == b"" and canonical(header) + b"\n" == data[0], "the form of the screen")
    rows: List[Json] = [loaded(line) for line in lines]
    require(all(canonical(r) == line for r, line in zip(rows, lines)), "the form of the screen")
    listed, used = benchmark["populations"]["starts"], benchmark["what a run is computed with"]
    require([r["start"] for r in rows] == [s["id"] for s in listed],
            "the screen is not of the starts of the benchmark in their order")
    source = loaded(gzip.decompress(data[2]))
    code = canonical(source) + b"\n"
    require(code == gzip.decompress(data[2]) and header["source"] == sha(code)
            and source["commit"] is not None and header["commit"] == source["commit"],
            "the screen names another source")
    check_source(source, SCREEN_CODE, header["code"])
    truth = benchmark["populations"]["true document"]
    for name in (truth, *(s["document"] for s in listed)):
        require(sha(canonical(documents[name])) == name, f"the document {name[:8]} is another one")
    models = {name: Model(documents[name]) for name in (truth, *(s["document"] for s in listed))}
    reward, words = Reward(models[truth], used["budget"]), Words(models[truth])
    solved: Dict[str, Tuple[str, str]] = {}
    least, most = range_of(reward)
    collected, evaluated = (LAYOUT["validation"][f"screen, {x}"] for x in ("collection", "evaluation"))
    sizes = [b - a + 1 for _, _, ((a, b),) in (collected, evaluated)]
    require(sizes == [benchmark["screen"][x] for x in ("episodes", "evaluation episodes")]
            and benchmark["screen"]["streams"] == STREAMS, "the sizes of the screen")
    for place, (row, s) in enumerate(zip(rows, listed)):
        who = f"the screen of {s['id']}"
        require(set(row) == {"of", "start", "stratum", "gaps", "mean", "relevant", "tally",
                             "streams", "repairs"}, f"{who}: other fields")
        seeds = [[[first + step * (STREAMS * place + k) + at for at in run] for k in range(STREAMS)]
                 for first, step, (run,) in (collected, evaluated)]
        require(canonical(row["of"]) == canonical({
            "format": SCREEN_FORMAT, "benchmark": digest, "set": "validation", "place": place,
            "start": s["id"], "document": s["document"], "true": truth, "streams": STREAMS,
            "collection": seeds[0], "evaluation": seeds[1], "episodes": sizes,
            "policy kind": BOUND_POLICY, "settings": used["settings sha256"],
            "code": header["code"]}), f"{who}: a row of another screen")
        tallies = row["tally"]
        require(set(tallies) == {"collection", "evaluation"} and [
            len(tallies[x]) for x in ("collection", "evaluation")] == [STREAMS, 2 * STREAMS]
            and len(row["streams"]) == STREAMS, f"{who}: not every stream")
        require(len(row["gaps"]) == STREAMS and all(
            abs(Fraction(g)) <= most - least for g in row["gaps"]),
            f"{who}: a gap beyond the range of a return")
        gaps, pooled = [], []
        for k, stream in enumerate(row["streams"]):
            where = f"{who}, stream {k}"
            require(set(stream) == {"records", "sum", *SIDES}, f"{where}: other fields")
            check_tally(tallies["collection"][k], sizes[0], f"{where}, collection",
                        budget=used["budget"])
            records = [(fixed(r), n) for r, n in stream["records"]]
            require(stream["records"] == sorted(stream["records"], key=lambda x: json.dumps(x[0])),
                    f"{where}: its records in another order")
            require(len({r for r, _ in records}) == len(records), f"{where}: its records")
            words.check(records, read_lines(tallies["collection"][k], where),
                        tallies["collection"][k]["stops"], stream["sum"], where)
            pooled += [r for r, _ in records]
            found = {}
            for i, side in enumerate(SIDES):
                name, here = truth if side == "true" else s["document"], stream[side]
                at, stated = f"{where}, {side}", tallies["evaluation"][2 * k + i]
                require(set(here) == {"values", "tables", "policy", "traces"}, f"{at}: other fields")
                model = models[name]
                counts, _ = tally(model, records)
                due = [[p.name, str((model.priors[p.name][0] + counts[p.name][0]) / (
                    sum(model.priors[p.name]) + sum(counts[p.name])))] for p in model.domain.parameters]
                require(canonical(here["values"]) == canonical(due),
                        f"{at}: other values than the posterior means of its records")
                tables, planning = compiled(canonical(documents[name]), canonical(dict(due)))
                require(here["tables"] == tables, f"{at}: the tables of other values")
                require(re.fullmatch("[0-9a-f]{64}", here["policy"]) is not None,
                        f"{at}: no digest of a policy")
                require(solved.setdefault(tables, (here["policy"], planning))[0] == here["policy"],
                        f"{at}: two policies for the same tables")
                check_tally(stated, sizes[1], f"{at}, evaluation", budget=used["budget"])
                check_attempts(reward, here["traces"], stated, at)
                found[side] = ((tables, here["policy"]), {"traces": here["traces"], "tally": stated},
                               mean(reward, here["traces"]))
            check_twins((f"{where}, {side}", *found[side][:2]) for side in SIDES)
            gaps.append(found["true"][2] - found["start"][2])
        require(row["gaps"] == [str(g) for g in gaps] and row["mean"] == str(sum(gaps) / STREAMS)
                and row["relevant"] is (sum(gaps) >= RELEVANT * STREAMS),
                f"{who}: gaps, a mean or a relevance that its evidence does not give")
        before = benchmark["strata before the screen"][s["id"]]
        if before == "R2":
            check_repairs(documents[s["document"]], row["stratum"], row["repairs"],
                          sorted(set(pooled), key=repr), who)
        else:
            require((row["stratum"], row["repairs"]) == (before, None), f"{who}: its stratum")
    require(canonical(header) == canonical({
        "format": SCREEN_FORMAT, "benchmark": digest, "set": "validation",
        "policy kind": BOUND_POLICY, "settings": used["settings sha256"], "code": header["code"],
        "commit": header["commit"], "source": header["source"], "rows": [{"start": r["start"], "sha256": sha(line)}
                                             for r, line in zip(rows, lines)],
        "planning-relevant": [r["start"] for r in rows if r["relevant"]]}),
        "the header of the screen is not the one that its rows give")
    for tables, (policy, planning) in solved.items() if policies is not None else ():
        assert policies is not None
        content = (policies / policy).read_bytes()
        require(sha(content) == policy and loaded(content).get("bound") == {
            "tables_sha256": tables, "planning_digest": planning,
            "settings_sha256": used["settings sha256"]}, f"the policy {policy[:8]} of the screen: its "
                                                         f"file says something else")
    return rows


def primary(benchmark: Json, relevant: Iterable[str]) -> List[str]:
    """The planning-relevant starts of stratum E among the gated ones, in their order."""
    chosen, strata = set(relevant), benchmark["strata before the screen"]
    return [r["id"] for r in benchmark["populations"]["starts"] if r["id"] in chosen
            and r["group"] in ("single", "double") and strata[r["id"]] == "E"]


def documents_of(run: Path, sealed: Mapping[str, str]) -> Texts:
    return Texts(Rows(run, "texts.jsonl", sealed))


def validation_run(benchmark: Json, digest: str, run: Path) -> Tuple[Json, Dict[str, str]]:
    """The protocol of the validation run of this benchmark, whose files are those of its manifests
    and which code of a commit made, and the sha256 of these files."""
    sealed = check_files(run)
    require(implementation_of(run, sealed)[1]["commit"] is not None,
            "the code of the run is of no commit")
    protocol: Json
    protocol, = rows_of(run, "protocol.json", sealed)
    require((protocol["format"], protocol["set"], protocol["benchmark"]) == (
        RAW_FORMAT, "validation", digest), "the run is not the validation run of this benchmark")
    require(protocol["units"] == benchmark["units"]["validation"]["rows"],
            "the run has other units than registered")
    return protocol, sealed


def check_evaluations(rows: Iterable[Json], chains: Union[Along, Mapping[
        Tuple[int, str], Mapping[int, Json]]], reward: Reward) -> None:
    """Every evaluation of these rows: its tally, its attempts, and the ones that have to be equal.
    `chains`: the records of the deployments of a unit and arm by their number. The rows of a unit
    follow each other: only evaluations of one unit have to be equal, so that they are compared unit
    by unit. What that finds is said after everything that is said of a single evaluation."""
    late: Optional[Exception] = None
    before: Set[int] = set()
    for unit, group in itertools.groupby(rows, key=lambda row: row.get("unit")):
        require(unit not in before, f"unit {unit}: its rows do not follow each other")
        before.add(unit)
        made = []
        for row in group:
            for e in row["evaluations"]:
                who = f"unit {row['unit']}, {row['arm']}, the evaluation at {e['end']}"
                check_tally(e["tally"], len(e["traces"]), who, e["first"], reward.budget)
                check_attempts(reward, e["traces"], e["tally"], who, e["first"])
                record = chains[row["unit"], row["arm"]].get(e["sequence"])
                require(record is not None, f"{who}: of a deployment that is not there")
                assert record is not None
                made.append((who, (row["unit"], e["first"], len(e["traces"]), record["document"],
                                   e["tables"], e["policy"]), e))
        if late is None:
            try:
                check_twins(made)
            except Exception as error:
                late = error
    if late is not None:
        raise late


def numbered(deployments: Iterable[Json]) -> Dict[int, Json]:
    """The records of the deployments of a unit and arm by their number."""
    chain: Dict[int, Json] = {}
    for d in deployments:
        sequence = d["receipt"]["sequence"]
        require(sequence not in chain, "a deployment is there twice")
        chain[sequence] = d["record"]
    return chain


def study_input(benchmark: Json, digest: str, run: Path, design: Path, rows: Sequence[Json]) -> Json:
    """The input of the study, made here from the raw files of the validation run and the rows of the
    screen, which `check_screen` has read: S1 less P at the horizon, on the shared evaluation seeds."""
    protocol, sealed = validation_run(benchmark, digest, run)
    reward = Reward(Model(documents_of(run, sealed)[benchmark["populations"]["true document"]]),
                    benchmark["what a run is computed with"]["budget"])
    raw = Table(run, "unit_arms.jsonl", sealed).named()
    require(len(set(raw)) == len(raw), "a unit and arm is there twice")
    made = Table(run, "deployments.jsonl", sealed, several=True, value=numbered)
    for _ in made.values():                               # each has a number of its own and a record
        pass
    # deployments without a row are told last: before them, that a row is not there which is needed
    there = set(raw)
    check_order(raw, [key for key in made if key in there], protocol["units"])

    def beside() -> Along:
        return Along((item for item in made.items() if item[0] in there), {})
    check_evaluations(raw.values(), beside(), reward)
    horizon = benchmark["refitting"]["horizon"]
    first, last = benchmark["seeds"]["evaluation indices by look"][str(horizon)]
    out, differences, floors = [], [], []
    starts = primary(benchmark, (r["start"] for r in rows if r["relevant"]))
    # what is asked below of the two arms that the study compares
    asked = {(u["unit"], arm) for u in protocol["units"] if u["start"] in starts for arm in ("S1", "P")}
    arms, chains, deployed = {}, {}, beside()
    for key, row in raw.items():
        chain = deployed[key]
        if key in asked:
            chains[key] = chain
            arms[key] = {k: row[k] for k in ("looks",) if k in row} | {
                "evaluations": [e for e in row["evaluations"] if e["end"] == horizon]}
    for name in starts:
        units = {u["stream"]: u["unit"] for u in protocol["units"] if u["start"] == name}
        require(sorted(units) == list(range(STREAMS)), f"{name}: not the five streams")
        found: Dict[str, List[Json]] = {"S1": [], "P": []}
        for k in range(STREAMS):
            for arm, listed in found.items():
                row, chain = arms[units[k], arm], chains[units[k], arm]
                at, = (e for e in row["evaluations"] if e["end"] == horizon)
                record = chain[max(chain)]
                require(row["looks"][-1]["end"] == horizon and at["sequence"] == max(chain)
                        == row["looks"][-1]["sequence"] and (at["tables"], at["policy"]) == (
                            record["tables_sha256"], record["policy_sha256"]),
                    f"{name}, stream {k}, {arm}: not the deployment at the horizon")
                require(type(at["traces"]) is list
                        and (at["first"], at["first"] + len(at["traces"]) - 1) == (first, last),
                        f"{name}, stream {k}, {arm}: other evaluation seeds")
                listed.append({
                    "unit": units[k], "sequence": at["sequence"], "tables": at["tables"],
                    "policy": at["policy"], "return": str(mean(reward, at["traces"]))})
        s1, p = ([Fraction(x["return"]) for x in found[arm]] for arm in ("S1", "P"))
        differences.append([str(Fraction(round((a - b) * 10 ** 9), 10 ** 9)) for a, b in zip(s1, p)])
        floors.append(str(sum(p) / STREAMS - reward("")))
        out.append({"start": name, **found})
    require(set(made) <= there, "a deployment is of another unit or arm than the rows")
    require(raw.whole() and made.whole(), "a file of the validation run was not read to its end")
    least, most = range_of(reward)
    return {"format": STUDY_FORMAT, "benchmark": digest,
            "screen": sha((design / SCREEN_FILES[0]).read_bytes()),
            "run": {kind: sha((run / manifest_name(kind)).read_bytes()) for kind in MANIFESTS},
            "evaluation seeds of a stream": [first, last], "return without the goal": str(reward("")),
            "range of a return": [str(least), str(most)], "starts": out,
            "input": {"differences": differences, "floors": floors, "largest": str(most - least)}}


def check_study_input(stated: Json, benchmark: Json, run: Path, design: Path) -> List[Json]:
    """A stated input of the study is the one that the files give. Returns the rows of the screen."""
    with well_formed():
        digest = sha(before_the_screen(benchmark))
        _, sealed = validation_run(benchmark, digest, run)
        rows = check_screen(benchmark, digest, design, documents_of(run, sealed))
        made = study_input(benchmark, digest, run, design, rows)
        for name in sorted({*made, *stated}):
            require(name in stated and name in made
                    and canonical(stated[name]) == canonical(made[name]),
                    f"the study input: {name!r} is not what the validation run and the screen give")
        return rows


def check_handoff(benchmark: Json, design: Path, run: Path, approved: Path = APPROVED) -> None:
    """What the manifest of the final run holds of the screen and of the study, with both of its
    regenerations, is what the files behind its digests give (A.10, 6; A.12, 5): they are of the
    manifest that was approved for validation, which is this one without them and without what was
    added after it."""
    with well_formed():
        check_added(benchmark)
        data, evidence = ((design / name).read_bytes() for name in (STUDY_INPUT, STUDY_EVIDENCE))
        stated, after = loaded(data), benchmark[FILLED]
        handed = {"screen": sha((design / SCREEN_FILES[0]).read_bytes()), "study input": sha(data),
                  "study evidence": sha(evidence)}
        require({k: v for k, v in benchmark[HANDED_OVER].items() if k != HANDED_PASSES} == handed
                and canonical(stated) + b"\n" == data,
                "the manifest names another screen, another study input or other evidence")
        require(benchmark[HANDED_OVER].get(HANDED_PASSES) == check_passes(design, approved),
                "the manifest names other regenerations of the study than the files")
        require(canonical(after["calibration"]) + b"\n" == evidence,
                "the manifest has other evidence of the design than the file")
        require(set(after) == set(loaded(before_the_screen(benchmark))[FILLED]),
                "the manifest has other entries after the screen")
        rows = check_study_input(stated, benchmark, run, design)
        require(canonical(after["calibration"]["input"]) == canonical(stated["input"])
                and after["calibration"]["prepared"] == sha(data),
                "the evidence of the design is of another input")
        first = benchmark["strata before the screen"]
        totals = {}
        for phase in ("collection", "evaluation"):
            found = [t for r in rows for t in r["tally"][phase]]
            stops = [s for t in found for s in t["stops"]]
            totals[phase] = {
                "episodes": sum(t["episodes"] for t in found),
                "most primitive steps": max(t["most"] for t in found),
                "at the limit": sum(s["limit"] for s in stops),
                "at the limit without a fault": sum(s["limit"] and s["class"] is None for s in stops),
                "class A": sum(s["class"] == "A" for s in stops),
                "class B": sum(s["class"] == "B" for s in stops)}
        for name, due in (("strata", {r["start"]: r["stratum"] for r in rows
                                      if first[r["start"]] == "R2"}),
                          ("gaps", {r["start"]: r["gaps"] for r in rows}),
                          ("planning-relevant", [r["start"] for r in rows if r["relevant"]]),
                          ("episodes", totals)):
            require(canonical(after[name]) == canonical(due),
                    f"the manifest: {name!r} is not what the screen gives")


class Verifier:
    """Every `check_` raises `IntegrityError` or passes. The three large files, the rows of the units
    and arms, their deployments and the held-out sets, are read again from their start by every check
    that goes over them, one unit and arm at a time (A.19); what is kept of them is small. `rows`,
    `chains` and `held` can also be dictionaries, which a test makes up."""

    def __init__(self, folder: Path, stream: Optional[Stream] = None, fixture: bool = False,
                 benchmark: Optional[Path] = None, policies: Optional[Path] = None,
                 approved: Path = APPROVED, generator: Generator = registered_unit,
                 committed: Callable[[Path], None] = committed,
                 live: Optional[Path] = None, design: Path = DESIGN,
                 validation: Path = VALIDATION_RUN) -> None:
        self.folder, self.fixture, self.generator = folder, fixture, generator
        self.committed, self.live, self.design = committed, live, (design, validation)
        self.approved = approved
        self.budget: Optional[Json] = None                # the approved one, with its set
        #: The sha256 of every file, which each reading of it has to find again.
        self.sealed = check_files(folder)
        kept: Dict[str, Callable[[str], Any]] = {
            "texts.jsonl": lambda name: [canonical(r) for r in Rows(folder, name, self.sealed)],
            "unit_arms.jsonl": lambda name: Table(folder, name, self.sealed),
            "held_out.jsonl": lambda name: Table(folder, name, self.sealed, lambda r: r["unit"],
                                                 value=lambda rows: self.counts(rows[0])),
            "deployments.jsonl": lambda name: Table(folder, name, self.sealed, several=True)}
        # every file is read once, and has its form, before anything is said of what is in one
        raw = {name: kept.get(name, lambda name: rows_of(folder, name, self.sealed))(name)
               for name in RAW}
        self.protocol, = raw["protocol.json"]
        self.implementation, self.code = implementation_of(folder, self.sealed)
        require(fixture or self.code["commit"] is not None, "the code of the run is of no commit")
        require(set(self.protocol) == STATED and self.protocol["format"] == RAW_FORMAT,
                "the protocol has other entries than registered")
        name, named = self.protocol["set"], self.protocol["benchmark"]
        self.stream: Stream = stream or (lambda item: registered_stream(item, name))
        self.benchmark: Optional[Json] = None
        if fixture:
            require(name in FIXTURES and named is None and benchmark is None,
                    f"a run on {name!r} data is not a fixture")
        else:
            require(name in REGISTERED, f"a run on {name!r} data is verified as a fixture only")
            require(benchmark is not None and policies is not None,
                    f"a run on {name!r} data is verified with its benchmark and its policy files")
            assert benchmark is not None
            data = benchmark.read_bytes()
            require(sha(data) == named, f"the run names the benchmark {named}, not this one")
            allowed = approval_of(approved)
            require(allowed.get(name) == named,
                    f"the benchmark is not the one approved for {name!r} data")
            committed(approved)
            committed(benchmark)
            self.benchmark = loaded(data)
            require(self.benchmark["format"] == BENCHMARK_FORMAT,
                    f"the benchmark is not in the format {BENCHMARK_FORMAT}")
            if name in allowed.get("live", {}):
                self.budget = {**allowed["live"][name], "set": name, "benchmark": named}
        self.files, self.policies = policies, {r["policy"]: r for r in raw["policies.jsonl"]}
        self.requests: Dict[Tuple[int, str], List[Json]] = collections.defaultdict(list)
        for r in raw["requests.jsonl"]:
            self.requests[r["unit"], r["arm"]].append(r)
        self.records: List[Any] = [fixed(r) for r in raw["records.jsonl"]]
        self.open_loop = raw["open_loop.jsonl"]
        self.texts = Texts(map(loaded, raw["texts.jsonl"]))
        self.rows = raw["unit_arms.jsonl"].named()
        self.held = raw["held_out.jsonl"]
        for r in self.held.rows:
            self.held.key(r)
            self.counts(r)
        self.held_tallies = {r["unit"]: r["tally"] for r in self.held.rows}
        self.held_sums = {r["unit"]: r["sum"] for r in self.held.rows}
        require(len(set(self.held)) == len(self.held), "a held-out set is there twice")
        self.chains = raw["deployments.jsonl"].named()
        self.units = {u["unit"]: u for u in self.protocol["units"]}
        require(len(set(self.rows)) == len(self.rows)
                and len(self.units) == len(self.protocol["units"])
                and len(self.policies) == len(raw["policies.jsonl"]), "a unit is there twice, or a "
                                                                      "policy")
        self.true = Model(self.texts[self.protocol["true"]])
        self.states = self.true.reachable()
        self.calls = all_calls(self.true)
        self.horizon = self.protocol["looks"][-1]
        self.reward, self.words = Reward(self.true, self.protocol["budget"]), Words(self.true)
        #: Of every unit and arm the failed looks that had decided a structural change: the end, the
        #: stage and how many. `check_changes` finds them.
        self.undeployed: Dict[Tuple[int, str], List[List[Any]]] = collections.defaultdict(list)
        self._models: Dict[str, Model] = {}
        self._replayed: Dict[Tuple[str, str], Head] = {}
        self._documents: Dict[str, bytes] = {}            # of the heads that `texts` does not have
        self._edges: Dict[str, FrozenSet[Any]] = {}
        self._edge: Dict[Any, Any] = {}                   # one object for an edge of many documents
        self._used: Dict[str, Optional[Set[str]]] = {}
        self._once: Dict[str, Any] = {}

    def record(self, number: Any) -> Any:
        """A record of the run by its number, which is from 0 to the last one."""
        require(type(number) is int and number >= 0, f"{number!r} is the number of no record")
        return self.records[number]

    def counts(self, row: Json) -> List[Tuple[Any, int]]:
        """The records of a held-out set with their counts."""
        return [(self.record(i), n) for i, n in row["records"]]

    def once(self, name: str, make: Callable[[], Any]) -> Any:
        """Something small that a pass over the files gives. It is made once: the files stay the same,
        or the next reading of them is refused. Rows that a test has made up, for all of the three or
        for one, can be changed, so there it is made each time."""
        tables = [vars(self).get(n) for n in ("rows", "chains", "held")]
        if not all(isinstance(table, Table) and not table.instead for table in tables):
            return make()
        if name not in self._once:
            self._once[name] = make()
        return self._once[name]

    def flags(self) -> Dict[Tuple[int, str], Tuple[bool, bool]]:
        """Whether each unit and arm is complete, and whether a fault of class B affected it."""
        found: Dict[Tuple[int, str], Tuple[bool, bool]] = self.once("flags", lambda: {
            key: (row["complete"], row["fault_affected"]) for key, row in self.rows.items()})
        return found

    def model(self, digest: str) -> Model:
        if digest not in self._models:
            self._models[digest] = Model(self.texts[digest] if digest in self.texts
                                         else loaded(self._documents[digest]))
        return self._models[digest]

    def edges(self, digest: str) -> FrozenSet[Any]:
        if digest not in self._edges:
            self._edges[digest] = frozenset(self._edge.setdefault(e, e) for e in structure(
                self.model(digest), self.states, self.calls))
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

    def evidence(self, row: Json, looks: Optional[int] = None) -> Dict[int, int]:
        """The records of a unit under one arm with their counts: up to the look of this number, or
        all."""
        out: Dict[int, int] = {}
        for part in row["evidence"][:None if looks is None else looks + 1]:
            for i, n in part:
                out[i] = out.get(i, 0) + n
        return out

    def counted(self, row: Json) -> List[Tuple[Any, int]]:
        return [(self.record(i), n) for i, n in self.evidence(row).items()]

    def document(self, row: Json, sequence: int) -> str:
        """The digest of the document of a deployment of this unit and arm."""
        deployed: Dict[Tuple[int, str], List[str]] = self.once("documents", lambda: {
            key: [d["record"]["document"] for d in chain] for key, chain in self.chains.items()})
        return deployed.get((row["unit"], row["arm"]), [])[sequence - 1]

    # the raw files hold together
    def check_texts(self) -> None:
        for digest, text in self.texts.items():
            require(sha(canonical(text)) == digest, f"the text {digest} is another one")

    def check_coverage(self) -> None:
        """Every registered unit and arm once, with its looks, its episodes and its evaluations
        with the registered seeds. One with an unanswered request ran on to the horizon too."""
        due = {(u["unit"], a) for u in self.units.values() for a in u["arms"]}
        require(set(self.rows) == due, f"units or arms differ from the protocol: "
                                       f"{sorted(set(self.rows) ^ due)[:5]}")
        check_order(self.rows, self.chains, list(self.units.values()))
        require(list(self.rows) == [(u["unit"], a) for u in self.units.values() for a in u["arms"]],
                "the arms of a unit are in another order than the protocol has")
        scheduled = {int(e): n for e, n in self.protocol["evaluation"].items()}
        for (unit, arm), row in self.rows.items():
            who, ends = f"unit {unit}, {arm}", [k["end"] for k in row["looks"]]
            require(ends == sorted(set(ends)) and set(ends) <= {e for e in GRID
                                                                if e <= self.horizon},
                    f"{who}: looks {ends}")
            require(all(type(n) is int and n > 0 for *_, n in itertools.chain(
                row["episodes"], *row["evidence"])), f"{who}: a count that is not positive")
            learns = arm not in STATIC
            require(set(self.protocol["looks"] if learns else ()) <= set(ends)
                    and (learns or not ends), f"{who}: a scheduled look is missing, or one is taken "
                                              f"by an arm that never learns")
            require(arm not in REFIT or ends == list(self.protocol["looks"]),
                    f"{who}: a look between the scheduled ones")
            episodes = sum(n for *_, n in row["episodes"])
            require(episodes == (self.horizon if learns else 0), f"{who}: {episodes} episodes")
            faults = row["faults"]
            check_tally(row["tally"], episodes, who, budget=self.reward.budget)
            lines, stops = read_lines(row["tally"], who), row["tally"]["stops"]
            require(len(row["evidence"]) == len(row["sums"]) == len(ends),
                    f"{who}: the evidence of other looks")
            for before, end, part, total in zip([0, *ends], ends, row["evidence"], row["sums"]):
                self.words.check([(self.record(i), n) for i, n in part], lines[before:end],
                                 [s for s in stops if before <= s["episode"] < end], total,
                                 f"{who}, the look at {end}", before)
            self.check_sequences(arm, row, {s["episode"] for s in stops if not s["began"]}, who)
            require(faults == [[s["episode"], s["class"]] for s in row["tally"]["stops"]
                               if s["class"] is not None], f"{who}: other faults than its episodes")
            require([e for e, _ in faults] == sorted({e for e, _ in faults if 0 <= e < episodes})
                    and {c for _, c in faults} <= {"A", "B"}
                    and row["fault_affected"] == any(c == "B" for _, c in faults),
                    f"{who}: the faults {faults}")
            got = {e["end"]: e for e in row["evaluations"]}
            require(len(got) == len(row["evaluations"]) and {
                e: len(x["traces"]) for e, x in got.items()} == scheduled,
                f"{who}: other evaluation episodes than registered")
            for k, end in enumerate(sorted(scheduled)):
                require(got[end]["first"] == (1_000 if end == self.horizon else 100 * k),
                        f"{who}: the evaluation at {end} has other seeds")
        def by_number() -> Iterator[Tuple[Tuple[int, str], Dict[int, Json]]]:
            return ((key, {d["receipt"]["sequence"]: d["record"] for d in chain})
                    for key, chain in self.chains.items())
        for _ in by_number():                   # every deployment has a number and a record
            pass
        check_evaluations(self.rows.values(), Along(by_number()), self.reward)
        held = {u for u in self.units if {"S1", "P"} <= set(self.units[u]["arms"])
                and self.protocol["held_out"]}
        require(set(self.held) == held, "a held-out set is missing or too many")
        require(list(self.held) == [u for u in self.units if u in held],
                "the held-out sets are in another order than the units of the protocol")
        for unit, records in self.held.items():
            tally, who = self.held_tallies[unit], f"unit {unit}, held out"
            check_tally(tally, self.protocol["held_out"], who, budget=self.reward.budget)
            self.words.check(records, read_lines(tally, who), tally["stops"], self.held_sums[unit], who)
        of = collections.Counter(r["arm"] for r in self.open_loop)
        once = {(r["model"], r["stream"], r["arm"]) for r in self.open_loop}
        require(len(once) == len(self.open_loop) and set(of) <= set(self.protocol["open_loop_arms"])
                and {of[a] for a in self.protocol["open_loop_arms"]} <= {self.protocol["open_loop"]},
                "the open-loop units differ")

    def check_sequences(self, arm: str, row: Json, unread: Set[int], who: str) -> None:
        """The records of the episodes of an arm that asks: each begins with its initial state, goes
        on from where it stood and not after the goal, and has at most the calls of the budget;
        together they are the evidence of the looks."""
        found = row["sequences"]
        require((found is not None) == (arm in LIVE), f"{who}: the records of its episodes")
        if found is None:
            return
        require(len(found) == self.horizon and {i for i, e in enumerate(found) if not e} == unread,
                f"{who}: the records of other episodes")
        for position, episode in enumerate(found):
            records = [self.record(i) for i in episode]
            require([r[0] for r in records] == (["initial"] + ["step"] * (len(records) - 1))[
                :len(records)] and len(records) <= 1 + self.protocol["budget"],
                f"{who}, episode {position}: its records")
            at = [state_of(r[1] if r[0] == "initial" else r[3]) for r in records]
            require(all(state_of(r[1]) == before and not self.true.g.is_goal(before)
                        for before, r in zip(at, records[1:])),
                    f"{who}, episode {position}: a record that does not follow the one before it")
        by = {s["episode"]: s for s in row["tally"]["stops"]}
        for position, (episode, x) in enumerate(zip(found, read_lines(row["tally"], who))):
            steps = [self.record(i) for i in episode[1:]]
            goal = bool(steps) and self.true.g.is_goal(state_of(steps[-1][3]))
            require(len(steps) == x.whole and (goal is (x.end == "g") or goal and position in by
                                               and faulted_at_goal(x, by[position]))
                    and sum(state_of(r[1]) != state_of(r[3]) for r in steps) <= x.steps,
                    f"{who}, episode {position}: its records and its line tell two episodes")
        for before, k, part in zip([0, *(k["end"] for k in row["looks"])], row["looks"],
                                   row["evidence"]):
            require(collections.Counter(i for e in found[before:k["end"]] for i in e)
                    == {i: n for i, n in part},
                    f"{who}: the evidence of the look at {k['end']} is not that of its episodes")

    def triggers(self, row: Json) -> List[int]:
        """The episodes that give a look its trigger (16.4), from their records: a greedy one that did
        not end at the goal, and one that surprised the model in force."""
        ended = {e for e, _ in row["faults"]}
        models = [self.document(row, sequence) for sequence, _, _, n in row["episodes"]
                  for _ in range(n)]
        out = []
        for e, (episode, model) in enumerate(zip(row["sequences"], models)):
            records = [self.record(i) for i in episode]
            last = records[-1] if records else None
            arrived = last is not None and e not in ended and self.true.g.is_goal(
                state_of(last[1] if last[0] == "initial" else last[3]))
            if greedy(e) and not arrived or self.model(model).surprised(records[1:]):
                out.append(e)
        return out

    def check_requests(self) -> None:
        """Decision 16.4 on the logical requests: who asks, in which rounds, at which looks; one
        request of a unit is answered once; and a unit and arm is complete when each of its own
        has an answer."""
        require(set(self.requests) <= set(self.rows), "a request of no unit and arm")
        attempts = logical = second = short = 0
        shared: Dict[Tuple[int, str], List[Json]] = collections.defaultdict(list)
        for (unit, arm), row in self.rows.items():
            who, mine = f"unit {unit}, {arm}", self.requests.get((unit, arm), [])
            require(arm in LIVE or not mine, f"{who}: a request of an arm that asks nothing")
            require(row["complete"] == all(r["answer"] is not None for r in mine),
                    f"{who}: complete is {row['complete']}")
            require(all(r["answer"] is not None for r in mine[:-1]),
                    f"{who}: a request after one without an answer")
            require(all(set(r) == ROW and (r["usable"] is False or r["usable"] is True
                                           and r["answer"] is not None) for r in mine),
                    f"{who}: the form of a request")
            rounds = [list(g) for _, g in itertools.groupby(mine, key=lambda r: r["round"])]
            ends = [g[0]["end"] for g in rounds]
            require([g[0]["round"] for g in rounds] == list(range(len(rounds)))
                    and len(rounds) <= ROUNDS and ends == sorted(set(ends))
                    and set(ends) <= {k["end"] for k in row["looks"]}
                    and all([r["kind"] for r in g] in (["request"], ["request", "revise"])
                            and len({r["end"] for r in g}) == 1 for g in rounds),
                    f"{who}: other rounds than registered")
            require(all(len(g) == 2 for g in rounds if g[0]["answer"] is not None
                        and not g[0]["usable"]), f"{who}: an answer without a valid content, and no "
                                                 f"revision")
            require(arm != "H1" or all(e <= self.closed_at(row) for e in ends),
                    f"{who}: a proposal asked for after a fault")
            due = self.due(arm, row)
            require(ends == (due if row["complete"] else due[:len(ends)]),
                    f"{who}: asks at the looks {ends}, and the triggers and rounds give {due}")
            for r in mine:
                shared[unit, r["request"]].append(r)
        for (unit, request), same in shared.items():
            where, sent = f"unit {unit}, request {request[:8]}", [r for r in same
                                                                  if not r["reused"]]
            # Which of them was sent is not to be read from the order of the arms or the looks:
            # `check_live` compares it with the ledger.
            require(len(sent) == 1 and len({(r["answer"], r["usable"], r["kind"])
                                            for r in same}) == 1
                    and all(r["attempts"] == 0 for r in same if r["reused"]),
                    f"{where}: not one request with one answer")
            n = sent[0]["attempts"]
            require(1 <= n <= 2 * CYCLE if sent[0]["answer"] is not None
                    else n in (CYCLE, 2 * CYCLE), f"{where}: {n} attempts")
            attempts, logical, second = attempts + n, logical + 1, second + (n > CYCLE)
            short += sent[0]["answer"] is None and n == CYCLE
        require(logical <= MOST_REQUESTS and attempts <= MOST_ATTEMPTS and second <= SECOND_CYCLES,
                f"{logical} requests, {attempts} attempts and {second} second cycles")
        require(not short or second == SECOND_CYCLES, f"{short} requests were given up after one "
                                                      f"cycle with a pause left")

    def due(self, arm: str, row: Json) -> List[int]:
        """The looks at which an arm has to ask (16.4): an episode since the look before it gave the
        trigger, and the arm has a round left. H1 also needs a head that no record contradicts and
        no fault that closed its tests; L and H0 ask at every such look."""
        given = row["deviations"]
        require((given is not None) == (arm in LIVE), f"the triggers of {arm}")
        if given is None:
            return []
        require(given == self.triggers(row),
                f"unit {row['unit']}, {arm}: the episodes that give a trigger")
        out: List[int] = []
        since = 0
        for k in row["looks"]:
            if any(since <= d < k["end"] for d in given) and len(out) < ROUNDS and (
                    arm != "H1" or k["status"] == "consistent" and k["end"] <= self.closed_at(row)):
                out.append(k["end"])
            since = k["end"]
        return out

    def check_live(self) -> Optional[Json]:
        """The live pass of a registered set, from its own committed files (A.8, 13): the header is
        of this protocol and of the approved budget; the ledger ended and is one that 16.4 gives;
        the answers are those of its end; and every request that the raw rows name is in it, as it
        was made, and none is in it that they do not name."""
        if self.fixture or not any(arm in LIVE for _, arm in self.rows):
            return None
        assert self.benchmark is not None
        registered, budget = self.benchmark["live"], self.budget
        require(budget is not None and registered["set"] == self.protocol["set"],
                f"no live budget is approved for {self.protocol['set']} data")
        assert budget is not None
        protocol = sha((self.folder / "protocol.json").read_bytes())
        require(budget["protocol"] == protocol and budget["folder"] == registered["folder"]
                and all(budget[k] <= registered[f"{k} at most"] for k in (
                    "logical requests", "provider attempts", "pauses")),
                "the live budget is approved for another protocol or folder, or for more than the "
                "manifest allows")
        folder = self.live or ROOT / registered["folder"]
        require((folder / "header.json").is_file() and (folder / "ledger.jsonl").is_file(),
                f"the live pass is not in {folder.name}")
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            self.committed(path)
        data = (folder / "header.json").read_bytes()
        header = loaded(data)
        require(canonical(header) == data and set(header) == {"protocol", "code", "asked with",
                                                              "ceilings", "authorization"}
                and (header["protocol"], header["authorization"]) == (protocol, budget)
                and header["code"] == code_name(self.implementation)
                and header["ceilings"] == {k: budget[k] for k in (
                    "logical requests", "provider attempts", "pauses")},
                "the header of the live pass is of another run, other code or another budget")
        fates, ended, spent = spending(lines_of(folder / "ledger.jsonl"), sha(data), budget)
        found: Dict[Asked, Json] = {}
        files = {f"unit_{unit}.jsonl" for unit, _ in fates}
        require({p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == {
            "header.json", "ledger.jsonl", *(f"answers/{name}" for name in files)},
            "other files than the answers of the ledger")
        require(ended["answers"] == {name[5:-6]: sha((folder / "answers" / name).read_bytes())
                                     for name in files}, "an answer is not what it was at the end "
                                                         "of the live pass")
        for name in files:
            for line in lines_of(folder / "answers" / name):
                key = (int(name[5:-6]), line["request"])
                require(set(line) == ANSWER and line["unit"] == line["sample"] == key[0]
                        and key not in found and line["model"] == header["asked with"]["model"],
                        f"{name}: a line that is not of this unit and run, or is there twice")
                found[key] = line
        require(set(found) == set(fates), "the answers and the ledger are not of the same requests")
        mine: Dict[Asked, Dict[Use, Json]] = collections.defaultdict(dict)
        for (unit, arm), rows in self.requests.items():
            for r in rows:
                mine[unit, r["request"]][arm, r["end"], r["round"], r["kind"]] = r
        for key in sorted(set(fates) | set(mine)):
            where = f"unit {key[0]}, request {key[1][:8]}"
            require(key in fates, f"{where}: the ledger does not have it")
            fate, line = fates[key], found[key]
            require(sorted(mine[key]) == sorted(fate.uses), f"{where}: made as {sorted(fate.uses)}, "
                                                            f"and the rows have {sorted(mine[key])}")
            last = fate.cycles[-1]
            require((line["arm"], line["end"], line["round"], line["kind"]) == fate.sent
                    and (line["answer"] is not None) == fate.answered == last["ok"]
                    and line["cycles"] == len(fate.cycles)
                    and usage(line["tokens"]) == usage(last["tokens"])
                    and line["attempts"] == [a for c in fate.cycles for a in c["log"]],
                    f"{where}: the ledger and the answer differ")
            text = line["answer"]
            whole = text is not None and line["cut"] is False and line["finish"] not in CUT \
                and bool(text.strip())
            n = CYCLE * (len(fate.cycles) - 1) + (CYCLE if text is None else len(last["log"]))
            for use, r in mine[key].items():
                require((r["answer"], r["usable"], r["reused"], r["attempts"]) == (
                    None if text is None else sha(text.encode("utf-8")), whole, use != fate.sent,
                    n if use == fate.sent else 0), f"{where}, {use[0]} at {use[1]}: another "
                                                   f"outcome than the ledger and the answer give")
        return spent

    def check_policies(self) -> None:
        """What the solver wrote into every distinct policy is what the deployments of it say;
        with the policy files, it is read from them."""
        used: Dict[str, List[Json]] = collections.defaultdict(list)
        for chain in self.chains.values():
            for d in chain:                               # what is compared here, each once
                record, named = d["record"], used[d["record"]["policy_sha256"]]
                said = {k: record[k] for k in ("policy_kind", "tables_sha256", "planning_digest",
                                               "settings_digest")}
                named += [said] if said not in named else []
        require(set(used) == set(self.policies), "other policies than the deployments name")
        for digest, records in used.items():
            row = self.policies[digest]
            bound, where = row["bound"], f"the policy {digest[:8]}"
            require({r["policy_kind"] for r in records} == {row["kind"]}, f"{where}: its kind")
            require(row["kind"] != BOUND_POLICY or all(bound == {
                "tables_sha256": r["tables_sha256"], "planning_digest": r["planning_digest"],
                "settings_sha256": r["settings_digest"]} for r in records),
                f"{where}: it was solved from other files than its deployment names")
            if self.files is not None:
                data = (self.files / digest).read_bytes()
                require(sha(data) == digest and loaded(data).get("bound") == bound,
                        f"{where}: its file says something else")

    def closed_at(self, row: Json) -> int:
        """The episode of the first class-B fault: the looks after it test nothing."""
        return min([e for e, c in row["faults"] if c == "B"], default=self.horizon)

    def check_changes(self) -> None:
        """The events of an arm are those its rule can make; a change of a language model stands
        beside an answer; and the document of every deployment is the one that the changes in
        effect in the log give, applied again to the start of the unit. The events of a look that
        failed are judged as the others are, after the same log, and are not added to it."""
        chains = Along(self.chains.items(), [])
        for (unit, arm), row in self.rows.items():
            who, chain = f"unit {unit}, {arm}", chains[unit, arm]
            head = self.head_of(chain[0]["record"]["document"])
            events = Events(arm, head, self.possible, [], unit)
            require(not chain[0]["bodies"], f"{who}: an event before the first episode")
            self.check_document(events, chain[0]["record"], who)
            for number, k in enumerate(row["looks"]):
                where = f"{who}, the look at {k['end']}"
                events.records = [self.record(i) for i in self.evidence(row, number)]
                if k["failed"] is None:
                    d = chain[k["sequence"] - 1]
                    self.judge(events, row, [b for b in d["bodies"] if isinstance(b, dict)
                                             and b["kind"] != "look"], number, k["end"], where)
                    self.check_document(events, d["record"], where)
                    after = events
                else:
                    after = Events(arm, head, self.possible, events.records, unit)
                    after.log, given = list(events.log), k["decided"]
                    require(set(given) == {"head", "events", "documents"}
                            and given["head"] == events.now(where)[0], f"{where}: what it decided")
                    self.judge(after, row, given["events"], number, k["end"], where)
                    require(given["documents"] == [
                        head(after.log[:len(events.log) + i + 1])[0]
                        for i in range(len(given["events"]))],
                        f"{where}: its events give other documents")
                    n = structural(given["events"], [given["head"], *given["documents"]])
                    if n:
                        self.undeployed[unit, arm].append([k["end"], k["stage"], n])
                self.check_status(after, k, where, sum(
                    e["kind"] == "change" for e in after.log if e["look"] == number))

    def judge(self, events: Events, row: Json, given: Sequence[Json], number: int, end: int,
              where: str) -> None:
        """The events of one look of this row, after those before it."""
        unit, arm = events.unit, events.arm
        answered = {r["end"] for r in self.requests.get((unit, arm), []) if r["usable"]}
        for e in given:
            require(e["look"] == number, f"{where}: an event of the look {e['look']}")
            events.add(e, end > self.closed_at(row), where)
            if e["kind"] == "change":
                source = {x["source"] for x in e["details"].get("entries", ())}
                require(arm != "L" or end in answered, f"{where}: a change without an answer")
                require("proposal" not in source or arm == "H1"
                        and any(x <= end for x in answered),
                        f"{where}: a change that nobody proposed")

    def check_status(self, events: Events, look: Json, where: str, changes: int) -> None:
        """What a look says of its head: it is consistent when no record up to the look contradicts
        the document, and has a repair pending only after as many changes as a look can make."""
        document = events.now(where)[0]
        against = not all(self.possible(document, r) for r in events.records or ())
        require(look["status"] in STATUSES and (look["status"] != STATUSES[0]) == against
                and (look["status"] != STATUSES[1] or changes == MOST_CHANGES),
                f"{where}: the status {look['status']!r}")

    def check_document(self, events: Events, record: Json, where: str) -> None:
        """A deployed document, and the lineage recorded beside it, are what the changes in effect
        give."""
        document, entries = events.now(where)
        lineage = self.texts[record["lineage"]]
        require(record["document"] == lineage["document"] == document,
                f"{where}: the changes of the log give another document")
        require(lineage["entries"] == entries, f"{where}: the lineage holds other changes than the "
                                               f"log")

    def head_of(self, start: str) -> Callable[[Sequence[Json]], Head]:
        """The head after a log of a unit that began with this document."""
        def head(log: Sequence[Json]) -> Head:
            events = in_effect(log)
            key = (start, sha(canonical([[e["number"], e["operations"], e["names"]]
                                         for e in events])))
            if key not in self._replayed:
                document, entries, out = replayed(self.texts[start], events)
                written = canonical(document)
                digest = sha(written)
                if digest not in self.texts:
                    self._documents.setdefault(digest, written)
                self._replayed[key] = digest, entries, out
            return self._replayed[key]
        return head

    def possible(self, digest: str, record: Sequence[Any]) -> bool:
        """Whether the document of a head allows a record."""
        return trials(self.model(digest), record) is not None

    def check_open_loop(self) -> None:
        """Every unit is drawn again. It was refused for the rule of the generator that its model
        breaks, or it began with that model, and it had the whole registered evidence: the seed, the
        values, all episodes, and at every look the first ones up to it. Its events are those its arm
        can make, and the head after every look is the document that the changes in effect give."""
        require(not self.open_loop or self.protocol["sources"] == sources(),
                "the generator or the sampler is not the one of the run")
        made: Dict[Tuple[str, int], Drawn] = {}
        for r in self.open_loop:
            who = f"{r['model']}, stream {r['stream']}, {r['arm']}"
            require(set(r) == {"model", "stream", "arm", "refused", "start", "seed", "values",
                               "episodes", "heads", "changes"}, f"{who}: other fields")
            unit = (r["model"], r["stream"])
            if unit not in made:
                made[unit] = self.generator(self.protocol["set"], *unit, [
                    e for e in GRID if e <= self.horizon])
            due = made[unit]
            require((r["start"], r["refused"]) == (due.start, due.refused),
                    f"{who}: the generator gives another model, or another check of it")
            if r["refused"] is not None:
                require((r["heads"], r["changes"], r["seed"], r["values"], r["episodes"])
                        == ([], [], None, None, 0), f"{who}: a unit of a model that was refused")
                continue
            require((r["seed"], r["values"]) == (due.seed, due.values),
                    f"{who}: another seed or other true values than registered")
            require(r["episodes"] == self.horizon, f"{who}: {r['episodes']} episodes")
            require(all(digest == due.evidence.get(e) for e, _, digest in r["heads"]),
                    f"{who}: a look on other evidence than the sampler gives")
            ends = [e for e, *_ in r["heads"]]
            require(ends == sorted(set(ends)) and set(self.protocol["looks"]) <= set(ends) <= {
                e for e in GRID if e <= self.horizon}, f"{who}: looks {ends}")
            require([b["look"] for b in r["changes"]] == sorted(b["look"] for b in r["changes"])
                    and {b["look"] for b in r["changes"]} <= set(range(len(ends))),
                    f"{who}: an event of no look")
            events = Events(r["arm"], self.head_of(r["start"]), self.possible, None)
            for look, (end, head, _) in enumerate(r["heads"]):
                for e in (b for b in r["changes"] if b["look"] == look):
                    events.add(e, False, f"{who}, the look at {end}")
                require(head == events.now(f"{who}, the look at {end}")[0],
                        f"{who}: the changes up to {end} give another document")

    def check_benchmark(self) -> None:
        """What the run says of itself is what the committed manifest says (15.6)."""
        if self.benchmark is None:
            return
        check_seeds(self.benchmark)
        due, p = expected(self.benchmark, self.protocol["set"]), self.protocol
        for name, value in due.items():
            require(p[name] == value, f"the {name} of the protocol are not those of the benchmark")
        loop, arms = open_loop_units(self.benchmark, p["set"])
        require({(r["model"], r["stream"], r["arm"]) for r in self.open_loop} == {
            (f"G{i}", k, a) for i, k in loop for a in arms},
            "the open-loop units are not those of the benchmark")
        places = len(self.benchmark["seeds"]["ranges"][p["set"]]["learning"])
        require(max(self.units, default=-1) < places, f"a unit beyond the {places} with seeds")

    def check_design(self) -> None:
        """On final data the manifest follows from committed files: the screen, the validation run,
        the input of the study, its evidence, and that of both regenerations with their records
        (A.10, 6; A.12, 5)."""
        if self.benchmark is None or self.protocol["set"] != JUDGED:
            return
        design, run = self.design
        for path in (*(design / n for n in (*SCREEN_FILES, STUDY_INPUT, STUDY_EVIDENCE)), *(
                design / n for which in REGENERATIONS for n in regeneration_files(which)), *(
                run / manifest_name(kind) for kind in MANIFESTS), *(
                    stored(run, n) for files in MANIFESTS.values() for n in files)):
            self.committed(path)
        check_handoff(self.benchmark, design, run, self.approved)

    def check_deployments(self) -> None:
        """The chain of every unit and arm; each look published one deployment or none; the start
        deployed the start; the values of each look are the posterior means of the evidence up to
        it; and the tables of every deployment are those of its document and values."""
        chains = Along(self.chains.items(), [])
        for (unit, arm), row in self.rows.items():
            who, chain = f"unit {unit}, {arm}", chains[unit, arm]
            check_chain(chain, self.texts, who)
            for d in chain:
                kind = d["record"]["policy_kind"]
                require(self.fixture or kind == BOUND_POLICY, f"{who}: a policy of the kind "
                                                              f"{kind!r}, not {BOUND_POLICY!r}")
                require(d["record"]["settings_digest"] == self.protocol["settings"],
                        f"{who}: other solver settings than the run's")
            sequence = 1
            require(len(chain) == 1 + sum(k["failed"] is None for k in row["looks"]),
                    f"{who}: {len(chain)} deployments")
            for k in row["looks"]:
                sequence += k["failed"] is None
                require(k["sequence"] == sequence, f"{who}: the look at {k['end']} names the "
                                                   f"deployment {k['sequence']}")
                require(k["failed"] is not None
                        or k["status"] == chain[k["sequence"] - 1]["record"]["status"],
                        f"{who}: the status at the look at {k['end']}")
                require(set(k) == {"end", "failed", "stage", "sequence", "decided", "status"} and (
                            (k["stage"], k["decided"]) == (None, None) if k["failed"] is None else
                            k["stage"] in STAGES and k["failed"].startswith(f"{k['stage']}: ")
                            and isinstance(k["decided"], dict)),
                        f"{who}: the failure of the look at {k['end']}")
            start = self.protocol["starts"][self.units[unit]["start"]]["document"]
            first = self.protocol["true"] if arm == "T" else start
            require(chain[0]["record"]["document"] == first, f"{who}: another start")
            self.check_modes(arm, chain, who)
            for number, k in enumerate(row["looks"]):
                if k["failed"] is None:
                    self.check_values(chain[k["sequence"] - 1]["record"], self.evidence(
                        row, number), f"{who}, the look at {k['end']}")
            for d in chain:
                record = d["record"]
                require(compiled(self.texts.written[record["document"]], canonical({
                    p["name"]: p["value"] for p in record["values"]["parameters"]})) == (
                        record["tables_sha256"], record["planning_digest"]),
                        f"{who}, deployment {d['receipt']['sequence']}: the tables of another "
                        f"document or of other values")

    def check_values(self, record: Json, evidence: Mapping[int, int], where: str) -> None:
        """The values of a deployment are the posterior means of these records."""
        model = self.model(record["document"])
        counts, _ = tally(model, ((self.record(i), n) for i, n in evidence.items()))
        stated = record["values"]["parameters"]
        require([p["name"] for p in stated] == [p.name for p in model.domain.parameters],
                f"{where}: other parameters than the document's")
        for p in stated:
            (a, b), (u, v) = model.priors[p["name"]], counts[p["name"]]
            require((Fraction(p["value"]), p["successes"], p["trials"]) == (
                (a + u) / (a + b + u + v), u, u + v),
                f"{where}: {p['name']} is not the posterior mean of the evidence")

    def check_modes(self, arm: str, chain: Sequence[Json], who: str) -> None:
        """Decision 8: arm T has the true values and, on registered data, the reference policy that
        the benchmark names (A.8, 10); every other arm begins at the prior means, and what is
        deployed later is fitted."""
        first = chain[0]["record"]["values"]
        stated = {p["name"]: Fraction(p["value"]) for p in first["parameters"]}
        priors = self.model(chain[0]["record"]["document"]).priors
        if arm == "T":
            due = stated if self.benchmark is None else {n: Fraction(v) for n, v in self.benchmark[
                "what a run is computed with"]["true values"].items()}
        else:
            due = {n: a / (a + b) for n, (a, b) in priors.items()}
        require(first["mode"] == ("true values" if arm == "T" else "prior means")
                and stated == due and {d["record"]["values"]["mode"] for d in chain[1:]}
                <= {"fitted"}, f"{who}: values of another mode than registered")
        require(arm != "T" or self.benchmark is None or {
            d["record"]["policy_sha256"] for d in chain} == {
                self.benchmark["reference policy"]["sha256"]},
            f"{who}: another policy than the registered reference")

    def in_force(self, without: Sequence[str] = ()) -> Tuple[int, int]:
        """Item 10: the episodes, and those that did not run under the deployment in force; over all
        arms, or `without` some."""
        found: Dict[Tuple[int, str], Tuple[int, int]] = self.once("in force", lambda: dict(
            self._in_force()))
        each = [n for (_, arm), n in found.items() if arm not in without]
        return sum(total for total, _ in each), sum(bad for _, bad in each)

    def _in_force(self) -> Iterator[Tuple[Tuple[int, str], Tuple[int, int]]]:
        chains = Along(self.chains.items(), [])
        for key, row in self.rows.items():
            total = bad = 0
            chain = {d["receipt"]["sequence"]: d["record"] for d in chains[key]}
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
            yield key, (total, bad)

    # the metrics
    def measured(self) -> Dict[Tuple[int, str], Json]:
        """What the raw files say of every unit and arm."""
        out, chains = {}, Along(self.chains.items(), [])
        for key, row in self.rows.items():
            start = self.protocol["starts"][self.units[key[0]]["start"]]["document"]
            true, before = self.edges(self.protocol["true"]), self.edges(start)
            looks: List[Json] = []
            between = [k["end"] for k in self.looks(row)
                       if k["end"] not in self.protocol["looks"]]
            returned = {e["end"]: sum(map(self.reward, e["traces"])) / Fraction(len(e["traces"]))
                        for e in row["evaluations"]}
            for k in self.looks(row):
                digest = self.document(row, k["sequence"])
                edges, used = self.edges(digest), self.used(digest)
                missing = len(true - edges) + len(edges - true)
                looks.append({
                    "end": k["end"], "recovered": used is not None,
                    "incorrect": len(edges - true), "introduced": len(edges - true - before),
                    "inherited": len((edges & before) - true),
                    "distance": missing, "progress": used is None and missing < (
                        len(true - before) + len(before - true)),
                    "extra": None if used is None else len(self.model(digest).priors) - len(used),
                    "return": returned.get(k["end"]),
                    "after_event_look": bool(between) and min(between) < k["end"]})
            _, against = tally(self.model(self.document(row, self.looks(row)[-1]["sequence"])),
                               self.counted(row))
            right = [k["end"] for k in looks if k["recovered"]]
            out[key] = {
                "looks": looks, "return": returned.get(self.horizon),
                "event looks": len(between), "contradicted": against,
                "recovered": looks[-1]["recovered"], "first": right[0] if right else None,
                "time": min(right + [looks[-1]["end"]]),
                "incorrect": any(k["incorrect"] for k in looks),
                "introduced": any(k["introduced"] for k in looks),
                "own": len(before - true), "cleared": min(
                    [k["end"] for k in looks if not k["inherited"] and before - true], default=None),
                "failed": sum(k["failed"] is not None for k in row["looks"]),
                "undeployed": self.undeployed[key],
                "published": sum(k["failed"] is None for k in row["looks"]
                                 if k["end"] in self.protocol["looks"]),
                "relapses": [b["end"] for a, b in zip(looks, looks[1:])
                             if a["recovered"] > b["recovered"]],
                "risk": any(k["recovered"] for k in looks[:-1]),
                "changed": any(isinstance(b, dict) and b["kind"] != "look"
                               for d in chains[key] for b in d["bodies"])}
        return out

    def check_metrics(self, mine: Mapping[Tuple[int, str], Json]) -> None:
        stated = Table(self.folder, "metrics.jsonl", self.sealed).named()
        require(list(stated) == list(self.rows), "other rows of metrics")
        flags = self.flags()
        for key, r in stated.items():
            x, unit, (complete, affected) = mine[key], self.units[r["unit"]], flags[key]
            looks = [{**k, "return": None if k["return"] is None else Fraction(k["return"])}
                     for k in r["looks"]]
            require(looks == x["looks"], f"{key}: the measures at the looks differ")
            require({k: r[k] for k in (
                "start", "stream", "complete", "fault_affected", "changed", "recovered",
                "first_recovery", "restricted_time", "at_risk", "relapses", "ever_incorrect",
                "ever_introduced", "event_looks", "contradicted", "start_incorrect", "cleared",
                "failed_looks", "failed_decisions", "published_looks")} == {
                "failed_decisions": x["undeployed"], "published_looks": x["published"],
                "start_incorrect": x["own"], "cleared": x["cleared"], "failed_looks": x["failed"],
                "event_looks": x["event looks"], "contradicted": x["contradicted"],
                "start": unit["start"], "stream": unit["stream"], "complete": complete,
                "fault_affected": affected, "changed": x["changed"],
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
        out, sets, there = {}, Along(self.held.items()), set(self.held)
        for unit, group in itertools.groupby(self.rows.items(), key=lambda item: item[0][0]):
            rows = {arm: row for (_, arm), row in group if arm in ("S1", "P")}
            if unit not in there:
                continue
            held = sets[unit]
            scores, lost, models = [], [], []
            for arm in ("S1", "P"):
                row = rows[arm]
                model = self.model(self.document(row, self.looks(row)[-1]["sequence"]))
                learned, _ = tally(model, self.counted(row))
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
        rows = rows_of(self.folder, "held_out_metrics.jsonl", self.sealed)
        require([r["unit"] for r in rows] == sorted(mine),
                "other units with a held-out comparison, or one twice")
        for r in rows:
            unit = r["unit"]
            better, lost, means = mine[unit]
            require(set(r) == {"unit", "better", "impossible", "log_mean"}
                    and len(r["log_mean"]) == len(means) == 2
                    and (r["better"], r["impossible"]) == (better, lost)
                    and all((x is None) == (y is None) and (x is None or y is None or math.isclose(
                        x, y, rel_tol=NEAR, abs_tol=NEAR))
                        for x, y in zip(r["log_mean"], means)),
                    f"unit {unit}: another held-out comparison")

    # the items
    def values_of(self, item: str, mine: Mapping[Tuple[int, str], Json],
                  better: Mapping[int, Tuple[int, Any, Any]]
                  ) -> Tuple[List[str], List[List[Fraction]], int, Json]:
        first, second, name, strata, relevant, *_ = {**ITEMS, **SECONDARY}[item]
        out: Dict[str, List[Fraction]] = {}
        flags = self.flags()
        incomplete = affected = count = 0
        for unit in sorted(self.units):
            u = self.units[unit]
            s = self.protocol["starts"][u["start"]]
            if not s["gated"] or s["stratum"] not in strata or (relevant and not s["relevant"]) \
                    or first not in u["arms"] or second not in u["arms"]:
                continue
            mine_here = out.setdefault(u["start"], [])
            count += 1
            affected += flags[unit, first][1] or flags[unit, second][1]
            if not (flags[unit, first][0] and flags[unit, second][0]):
                incomplete += 1
            elif name == "better":
                if self.held:
                    mine_here.append(Fraction(better[unit][0]))
            else:
                x, y = (Fraction(mine[unit, arm][name]) for arm in (first, second))
                mine_here.append(x - y)
        starts = sorted(out)
        return starts, [out[s] for s in starts], incomplete, self.faulted(count, affected)

    def missing(self, item: str, mine: Mapping[Tuple[int, str], Json]) -> Optional[Json]:
        """What the incomplete pairs of a live item could change (A.10, 11). An estimate is a plain sum
        over the registered units, each with one over the units of its start and the starts."""
        first, second, name, strata, *_ = ITEMS[item]
        flags = self.flags()
        by: Dict[str, List[int]] = collections.defaultdict(list)
        for unit, u in sorted(self.units.items()):
            s = self.protocol["starts"][u["start"]]
            if s["gated"] and s["stratum"] in strata and {first, second} <= set(u["arms"]):
                by[u["start"]].append(unit)
        if not by:
            return None
        gone = {u for units in by.values() for u in units
                if not all(flags[u, arm][0] for arm in (first, second))}
        gap = {u: Fraction(mine[u, first][name]) - Fraction(mine[u, second][name])
               for units in by.values() for u in units}
        calm = {u: Fraction(mine[u, second][name]) for u in gap}
        weight = {u: Fraction(1, len(units) * len(by)) for units in by.values() for u in units}
        base = sum((gap[u] * weight[u] for u in gap if u not in gone), Fraction(0))
        share = sum((weight[u] for u in gone), Fraction(0))
        least, most = range_of(self.reward)
        ends = self.protocol["looks"]
        end = (most - least if name == "return" else ends[-1] - ends[0]) * share

        def average(values: Iterable[Fraction]) -> Optional[Fraction]:
            listed = list(values)
            return Fraction(sum(listed)) / len(listed) if listed else None

        def text(x: Optional[Fraction]) -> Optional[str]:
            return x if x is None else str(x)
        whole = {s: [u for u in units if u not in gone] for s, units in by.items()}
        both = [s for s in by if whole[s] and len(whole[s]) < len(by[s])]
        return {
            "complete and registered pairs by start": {
                s: [len(whole[s]), len(units)] for s, units in by.items()},
            "incomplete units": [{
                "unit": u, "start": self.units[u]["start"], "as it ran": str(gap[u]),
                second: str(calm[u]), "without an answer": [
                    [r["end"], r["round"], r["kind"]] for r in self.requests.get((u, first), [])
                    if r["answer"] is None]} for u in sorted(gone)],
            "estimate": {
                "of the complete pairs": text(average(
                    Fraction(sum(gap[u] for u in units)) / len(units) for units in whole.values())
                    if all(whole.values()) else None),
                "with the others as they ran": str(sum(gap[u] * weight[u] for u in gap)),
                "least": str(base - end), "greatest": str(base + end)},
            "difference of every missing pair at an estimate of 0":
                str(-base / share) if gone else None,
            f"{second} on the complete units": text(average(
                calm[u] for u in calm if u not in gone)),
            f"{second} on the incomplete units": text(average(calm[u] for u in gone)),
            f"{second}, incomplete less complete within a start": text(average(
                Fraction(sum(calm[u] for u in by[s] if u in gone), len(by[s]) - len(whole[s]))
                - Fraction(sum(calm[u] for u in whole[s]), len(whole[s])) for s in both))}

    @staticmethod
    def faulted(units: int, affected: int) -> Json:
        """Above 1 percent an item needs the owner's review (decision 4)."""
        return {"fault_affected": affected, "fault_units": units,
                "needs_review": Fraction(affected, units or 1) > Fraction(1, 100)}

    def check_results(self, mine: Mapping[Tuple[int, str], Json],
                      better: Mapping[int, Tuple[int, Any, Any]]) -> None:
        file = Rows(self.folder, "results.json")
        results, = file
        self.judged = file.found                           # `verify` compares it with the sealed one
        items, flags = results["items"], self.flags()
        require(set(results) == {"set", "items", "gates", "review_required", "recovery", "open loop", "incomplete",
                                 "missing pairs", "episodes", *(
                                     ["additional comparisons", REGISTERED_ARMS]
                                     if self.protocol["set"] == JUDGED else [])}
                and results["set"] == self.protocol["set"], "other results than registered")
        require(set(items) == {"1", "2", "3", "10", *ITEMS}, "other items than registered")
        for item, arm in (("1", "S1"), ("2", "H1")):
            null = [u for u in self.units if arm in self.units[u]["arms"]
                    and self.protocol["starts"][self.units[u]["start"]]["null"]]
            lost = {u for u in null if not flags[u, arm][0]}
            departed = {u for u in null if mine[u, arm]["changed"]}
            count = len(lost | departed)
            verdict = "not evaluable" if len(null) != 200 else "met" if count <= 4 else "missed"
            by_start = collections.Counter(self.units[u]["start"] for u in lost | departed)
            deployed = sum(mine[u, arm]["published"] for u in null)
            idle = sorted(u for u in null if not mine[u, arm]["published"])
            gone = [{"unit": u, "end": end, "stage": stage, "structural changes": n}
                    for u in sorted(null) for end, stage, n in mine[u, arm]["undeployed"]]
            adequate = "not evaluable" if len(null) != 200 else "met" if not idle and not gone \
                else "missed"
            require(items[item] == {
                "units": len(null), "departures": len(departed), "incomplete": len(lost),
                "both": len(departed) + len(lost) - count, "events": count, "limit": 4,
                "departures_at_most": count, "verdict": verdict, "events by start": by_start,
                "units with a failed look": sum(mine[u, arm]["failed"] > 0 for u in null),
                "implementation adequacy": {
                    "scheduled looks that deployed": deployed,
                    "scheduled looks that failed": len(null) * len(self.protocol["looks"])
                    - deployed, "units without a scheduled deployment": idle,
                    "looks that failed after a structural decision": gone, "verdict": adequate},
                "qualified": verdict == "met" and adequate == "missed",
                **self.faulted(len(null), sum(flags[u, arm][1] for u in null))},
                f"item {item} is not what the raw files give")
        asked = [r for r in self.open_loop if r["arm"] == "S1"]
        kept = [r for r in asked if r["refused"] is None]
        count = sum(bool(r["changes"]) for r in kept)
        limit = 38 if len(kept) in (0, 1_000) else self.allowed(len(kept))
        whole = self.protocol["open_loop"] == 1_000 and bool(kept)
        reason = "not the registered units" if not whole else None if count <= limit else (
            "more events than the limit" if len(kept) >= 59 else
            "at so few units no number of events meets the criterion")
        require(items["3"] == {
            "units": len(kept), "refused": len(asked) - len(kept), "events": count,
            "excluded models": {r["model"]: r["refused"] for r in asked
                                if r["refused"] is not None},
            "limit": limit, "reason": reason, "verdict": "not evaluable" if not whole
            else "met" if count <= limit else "missed"}, "item 3 is not what the raw files give")
        total, bad = self.in_force()
        require(items["10"] == {"episodes": total, "violations": bad,
                                "verdict": "missed" if bad else "met"},
                "item 10 is not what the raw files give")
        if self.protocol["set"] == JUDGED:
            total, bad = self.in_force(without=STRICTER)
            require(canonical(results[REGISTERED_ARMS]) == canonical({
                "what": REGISTERED_ARMS_SAID, "left out": list(STRICTER), "episodes": total,
                "violations": bad}), f"{REGISTERED_ARMS}: not what the raw files give")
        entered = {}
        for item in ITEMS:
            starts, values, incomplete, faults = self.values_of(item, mine, better)
            x = items[item]
            require({k: x.get(k) for k in faults} == faults, f"item {item}: its faults")
            require(set(x) - {"intervals"} == {
                "starts", "units", "incomplete", "not_evaluable", "tails", "estimate", "t", "p",
                "not_calibrated", "verdict", *faults, *(["entered_p", "threshold"] if item in FAMILY else [])},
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
            # `check_benchmark` judged the calibration; the item has to say what it found.
            why = self.protocol["uncalibrated"].get(item)
            require(x["not_calibrated"] == why and why != "", f"item {item}: its calibration")
            out = bool(x["not_evaluable"] or why)
            p = Fraction(1) if out else Fraction(x["p"])
            if item in FAMILY:
                entered[item] = p if ITEMS[item][6] == "two-sided" else min(Fraction(1), 2 * p)
            else:
                require(x["verdict"] == ("not evaluable" if out else "met"
                                         if p <= Fraction(1, 40) else "missed"),
                        f"item {item}: the verdict")
        going = True
        for k, item in enumerate(sorted(FAMILY, key=lambda i: (entered[i], FAMILY.index(i)))):
            level = Fraction(1, 20) / (7 - k)
            going = going and entered[item] <= level
            x = items[item]
            require((Fraction(x["entered_p"]), Fraction(x["threshold"]), x["verdict"]) == (
                entered[item], level, "not evaluable"
                if x["not_evaluable"] or x["not_calibrated"] is not None
                else "met" if going else "missed"), f"item {item}: the decision of the family")
        for gate, of in (("G-CN", ("1", "2", "3")), ("G-CP", ("4", "6"))):
            said = {items[item]["verdict"] for item in of}
            verdict = "met" if said == {"met"} else "missed" if "missed" in said else "not evaluable"
            qualified = verdict == "met" and gate == "G-CN" and (
                items["1"]["qualified"] or items["2"]["qualified"])
            asked = [item for item in of if items[item].get("needs_review")]
            require(results["gates"][gate] == {
                "verdict": verdict, "qualified": qualified, "review_required": asked,
                "unconditional": verdict == "met" and not qualified and not asked},
                f"the verdict of {gate}")
        order = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11a", "11b", "12")
        due = [{"item": item, "fault_affected": items[item]["fault_affected"],
                "units": items[item]["fault_units"]} for item in order
               if items.get(item, {}).get("needs_review")]
        require(results["review_required"] == due and len(due) == sum(
            bool(x.get("needs_review")) for x in items.values()),
            "the items that need the owner's review")
        require(set(results["gates"]) == {"G-CN", "G-CP"}, "other gates than registered")
        self.check_table(results["recovery"], mine)
        self.check_open_loop_table(results["open loop"])
        self.check_episodes(results["episodes"])
        without = [key for key, (complete, _) in flags.items() if not complete]
        twice = collections.Counter(unit for unit, _ in without)
        require(results["incomplete"] == {
            "by arm": collections.Counter(arm for _, arm in without),
            "units with more than one": sorted(u for u, n in twice.items() if n > 1)},
            "the incomplete units")
        require(results["missing pairs"] == {item: self.missing(item, mine)
                                             for item in ITEMS if ITEMS[item][-1]},
                "what the missing pairs could change")
        if self.protocol["set"] == JUDGED:
            self.check_additional(results["additional comparisons"], mine)

    def check_additional(self, stated: Json, mine: Mapping[Tuple[int, str], Json]) -> None:
        """The nine comparisons of S1 with S0 at the stricter factors (A.16, 4). A reading is that of
        the shares of the resamples beyond the estimate, which are counted exactly, at the tail of
        the Bonferroni interval: an end of it is on one side of a value when at most 1/360 of them
        are."""
        require(set(stated) == {"what", "comparisons"} and stated["what"] == SAID
                and [(x["arm"], x["outcome"]) for x in stated["comparisons"]] == NINE,
                "other additional comparisons than registered")
        tail = Fraction(1, 360)
        for x, (label, rule) in zip(stated["comparisons"], SECONDARY.items()):
            item, _, _, good, margin, _ = ASKED[x["outcome"]]
            starts, values, incomplete, faults = self.values_of(label, mine, {})
            found = tested(values, label, incomplete, *self.stream(label))
            side = dict(found.sides)
            above, below = (side.get(name, Fraction(1)) <= tail for name in ("upper", "lower"))
            due = {
                "arm": rule[1], "outcome": x["outcome"], "starts": starts,
                "units": [len(v) for v in values], "incomplete": incomplete,
                "fault_affected": faults["fault_affected"], "fault_units": faults["fault_units"],
                "not_evaluable": found.refused, "not_calibrated": self.protocol["uncalibrated"].get(item),
                "estimate": None if found.estimate is None else str(found.estimate),
                "reading": "not decided" if not (above or below) else "better"
                if above is (good == "+") else "worse",
                "not worse than the margin": None if found.refused or margin is None else dict(
                    tested(values, label, incomplete, *self.stream(label), margin).sides)[
                        "upper"] <= tail}
            require(canonical({k: v for k, v in x.items() if k != "intervals"}) == canonical(due),
                    f"{label}: not what the raw files give")
            require(("intervals" in x) is (found.refused is None) and (
                "intervals" not in x or set(x["intervals"]) == {USUAL, NINTH}
                and same_ends(x["intervals"][USUAL], found.ends)
                and same_ends(x["intervals"][NINTH], found.wide)), f"{label}: the intervals")

    def check_episodes(self, table: Sequence[Json]) -> None:
        """The table of the episodes at the limit or ended by a fault, counted again."""
        Count = Tuple[int, int, "collections.Counter[Tuple[Optional[str], bool]]"]

        def counted() -> Dict[Tuple[str, Optional[str]], Count]:
            found: Dict[Tuple[str, Optional[str]], Count] = {}

            def add(phase: str, arm: Optional[str], tally: Json) -> None:
                episodes, most, kinds = found.get((phase, arm), (0, 0, collections.Counter()))
                kinds.update((s["class"], s["limit"]) for s in tally["stops"])
                found[phase, arm] = episodes + tally["episodes"], max(most, tally["most"]), kinds
            for (_, arm), row in self.rows.items():
                if arm not in STATIC:
                    add("learning", arm, row["tally"])
                for e in row["evaluations"]:
                    add("evaluation", arm, e["tally"])
            for tally in self.held_tallies.values():
                add("held-out", None, tally)
            return found
        found = self.once("episodes", counted)
        keys = [(r["phase"], r["arm"]) for r in table]
        require(keys == sorted(found, key=lambda k: (k[0], k[1] or "")), "the table of episodes")
        for r in table:
            episodes, most, kinds = found[r["phase"], r["arm"]]
            require(r == {
                "phase": r["phase"], "arm": r["arm"],
                "episodes": episodes,
                "most primitive steps": most,
                "at the limit": sum(n for (_, limit), n in kinds.items() if limit),
                "at the limit without a fault": kinds[None, True],
                "class A": kinds["A", True] + kinds["A", False],
                "class B": kinds["B", True] + kinds["B", False]},
                f"the table of episodes, {r['phase']}, {r['arm']}")

    def check_open_loop_table(self, table: Sequence[Json]) -> None:
        """The operating characteristics on generated models, with the interval over the models."""
        require([r["arm"] for r in table] == self.protocol["open_loop_arms"], "the open-loop table")
        for r in table:
            mine = [x for x in self.open_loop if x["arm"] == r["arm"]]
            events: Dict[str, int] = {}
            for x in mine:
                if x["refused"] is None:
                    events[x["model"]] = events.get(x["model"], 0) + (len(x["changes"]) > 0)
            units, ends = sum(x["refused"] is None for x in mine), None
            if units:
                rng, size = self.stream(f"open loop, {r['arm']}")
                each, m = np.array(list(events.values())), len(events)
                sums = np.sort(each[rng.integers(0, m, (size, m))].sum(axis=1))
                cut = (size + 1) // 40
                ends = [str(Fraction(int(sums[cut - 1]), units)),
                        str(Fraction(int(sums[-cut]), units))]
            require(r == {"arm": r["arm"], "units": units, "refused": len(mine) - units,
                          "events": sum(events.values()),
                          "events by model": {m: n for m, n in events.items() if n},
                          "interval over models": ends}, f"the open-loop table, {r['arm']}")

    def check_table(self, table: Sequence[Json], mine: Mapping[Tuple[int, str], Json]) -> None:
        groups: Dict[Tuple[str, str], List[Json]] = collections.defaultdict(list)
        flags = self.flags()
        for (unit, arm), x in mine.items():
            complete, affected = flags[unit, arm]
            if complete:
                stratum = self.protocol["starts"][self.units[unit]["start"]]["stratum"]
                groups[arm, stratum].append({**x, "faulted": affected})
        require([(r["arm"], r["stratum"]) for r in table] == sorted(groups), "the recovery table")
        for r in table:
            xs = groups[r["arm"], r["stratum"]]
            risk = [x for x in xs if x["risk"]]
            again = [x for x in risk if x["relapses"]]
            came = [x["first"] for x in xs if x["first"] is not None]
            where = f"the recovery table, {r['arm']} on {r['stratum']}"
            require({k: v for k, v in r.items() if k != "share relapsed"} == {
                "arm": r["arm"], "stratum": r["stratum"], "units": len(xs),
                "changed": sum(x["changed"] for x in xs),
                "contradicted at the horizon": sum(x["contradicted"] != 0 for x in xs),
                "fault-affected": sum(x["faulted"] for x in xs),
                "with a failed look": sum(x["failed"] > 0 for x in xs),
                "looks after an event": sum(x["event looks"] for x in xs),
                "recovered at the horizon": sum(x["recovered"] for x in xs),
                "recovered at some look": len(came), "first recovery": sorted(came),
                "partial progress at the horizon": sum(x["looks"][-1]["progress"] for x in xs),
                "follow-up": sorted(self.horizon - e for e in came),
                "at risk": len(risk), "relapsed": len(again),
                "looks of relapses": sorted(sum((x["relapses"] for x in again), [])),
                "ever an incorrect edge": sum(x["incorrect"] for x in xs),
                "ever an introduced one": sum(x["introduced"] for x in xs),
                "an introduced one at the horizon": sum(
                    x["looks"][-1]["introduced"] > 0 for x in xs),
                "start has an incorrect edge": sum(x["own"] > 0 for x in xs),
                "one of the start left at the horizon": sum(
                    x["looks"][-1]["inherited"] > 0 for x in xs),
                "none of the start left, first at": sorted(
                    x["cleared"] for x in xs if x["cleared"] is not None),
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
        self.check_benchmark()
        self.check_design()
        self.check_texts()
        self.check_coverage()
        self.check_deployments()
        self.check_requests()
        live = self.check_live()
        self.check_policies()
        self.check_changes()
        self.check_open_loop()
        mine = self.measured()
        self.check_metrics(mine)
        better = self.predicted()
        self.check_predictions(better)
        self.check_results(mine, better)
        results, = rows_of(self.folder, "results.json", self.sealed)
        said = {"set": self.protocol["set"], "mode": "fixture" if self.fixture else "production",
                "benchmark": self.protocol["benchmark"], "live": live,
                "policies": len(self.policies),
                "policy files read": 0 if self.files is None else len(self.policies),
                "gate": None if self.fixture or self.protocol["set"] != JUDGED else {
                    item: x["verdict"] + ", qualified" * x.get("qualified", False)
                    + ", the owner reviews it" * x.get("needs_review", False)
                    for item, x in results["items"].items()},
                "gates": None if self.fixture or self.protocol["set"] != JUDGED
                else results["gates"],
                "review required": results["review_required"], "code": self.code,
                "files": sum(map(len, MANIFESTS.values())), "unit arms": len(self.rows),
                "deployments": sum(map(len, self.chains.values())),
                "documents": len(self._models), "episodes": self.in_force()[0]}
        # the last word: every reading of a file went on to its end, and found the sealed one
        require(self.judged == self.sealed[stored(self.folder, "results.json").name] and all(
            table.whole() for table in (self.rows, self.chains, self.held)),
            "a file was not read to its end, or is not that of the manifest any more")
        return said


def verify(folder: Path, stream: Optional[Stream] = None, fixture: bool = False,
           benchmark: Optional[Path] = None, policies: Optional[Path] = None,
           approved: Path = APPROVED, generator: Generator = registered_unit,
           committed: Callable[[Path], None] = committed, live: Optional[Path] = None,
           design: Path = DESIGN, validation: Path = VALIDATION_RUN) -> Json:
    """Every check on a folder with raw files, metrics, results and their manifests. The first
    thing that does not agree is raised as an `IntegrityError`.

    In production, the default, the run is on validation or final data, `benchmark` is the manifest
    of 15.6 that `approved` names for it, `policies` is the directory with the policy files, each
    named by its sha256, and every policy is `julia-bound`. The caller says `fixture` for a run on
    development or synthetic data; it admits the policies of the tests and gives no verdict of the
    gate. Nothing in the run chooses the mode: one that names another set is refused in both. When an
    arm asks a language model, the live pass is read from the one folder that the benchmark names.

    `stream`, `approved`, `generator`, `committed`, `live`, `design` and `validation` are for tests,
    which make up a run on final data without a registered seed and without a commit. The command
    gives none of them."""
    with well_formed():
        return Verifier(folder, stream, fixture, benchmark, policies, approved, generator,
                        committed, live, design, validation).verify()


# ── the command (A.19) ──────────────────────────────────────────────────────────────────────
#: The address space of the command, and the limits that end it, in bytes: what it holds at most, what
#: has to be left on the machine, what may be in use on it, and what may be swapped out.
ADDRESSES = 4_000_000 * 1024
HELD, LEFT, IN_USE, SWAPPED = 8 << 30, 4 << 30, 9 << 30, 256 << 20


def passed_limit(held: int, machine: Mapping[str, int]) -> Optional[str]:
    """What is above or below its limit, or None: `held` bytes resident, and what the machine says of
    its memory, in bytes."""
    left = machine["MemAvailable"]
    for what, value, bad, limit in (
            ("held by this command", held, held > HELD, HELD),
            ("available on the machine", left, left < LEFT, LEFT),
            ("in use on the machine", machine["MemTotal"] - left,
             machine["MemTotal"] - left > IN_USE, IN_USE),
            ("swapped out", machine["SwapTotal"] - machine["SwapFree"],
             machine["SwapTotal"] - machine["SwapFree"] > SWAPPED, SWAPPED)):
        if bad:
            return f"{value / 2 ** 30:.2f} GiB {what}, and the limit is {limit / 2 ** 30:.2f}"
    return None


def memory() -> Tuple[int, Dict[str, int]]:
    """The two arguments of `passed_limit`, as they are now."""
    lines = (line.split() for line in Path("/proc/meminfo").read_text().splitlines())
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * resource.getpagesize(), {x[0].rstrip(":"): int(x[1]) * 1024 for x in lines}


def guard(every: float = 1.0) -> None:
    """Look at the memory once a second, and end the process when a limit is passed or when it cannot
    look: memory that is not seen is not watched. Nothing is lost: the command writes no file, and says
    something only when all of it was found."""
    while True:
        try:
            reason = passed_limit(*memory())
        except Exception as error:
            reason = f"it cannot look at the memory ({type(error).__name__})"
        if reason is not None:
            print(f"t15_integrity: stopped by its guard: {reason}", file=sys.stderr, flush=True)
            os._exit(1)
        time.sleep(every)


def under_limits() -> None:
    """The limits of the command, for its own process: the address space, where a lower limit that is
    there already stays, and the guard."""
    stated = [x for x in resource.getrlimit(resource.RLIMIT_AS) if x != resource.RLIM_INFINITY]
    lowest = min([ADDRESSES, *stated])
    resource.setrlimit(resource.RLIMIT_AS, (lowest, lowest))
    threading.Thread(target=guard, daemon=True).start()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t15_integrity")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--policies", type=Path)
    parser.add_argument("--fixture", action="store_true")
    given = parser.parse_args(argv)
    print(json.dumps(verify(given.folder, fixture=given.fixture, benchmark=given.benchmark,
                            policies=given.policies), indent=1))


if __name__ == "__main__":
    under_limits()
    main()
