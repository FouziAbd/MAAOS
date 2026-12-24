"""Phase T15, S4: the deployment record, the value verification, the solver-side provenance, the
policy cache and the transaction (`pomdp/deployment.py`, `julia/solve_bound.jl`; ADR
`docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, decision 8). A class names the acceptance
items of S4 it holds.

The fixture (`tests/t15_fixtures/`) is a policy solved once by `julia/solve_bound.jl`. Its model
is development data and not the true Wedge document: CoopGrid-Jam-PO without the atom
`at(B,handle_left)` in the outcome cases of `Goto` (the removal
`R1:Goto/outcome:at(B,handle_left)` of `tests/t13_injections.py`), every parameter at its prior
mean. The evidence of the fitted deployments is Jam development data of T15 (backend seeds
20,000,000 + e), collected by `tests.t8_data`.

The default tests replay the fixture in Python and start no other process. Opt-in
(`MAAOS_JULIA=1`, `MAAOS_JULIA_BIN`, by default the pinned Julia 1.10.13): the fixture is solved
again and compared byte for byte, one Julia process at a time, stopped above 4 GiB resident.
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time
import unittest
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

from pomdp import bundle as B
from pomdp import deployment as D
from pomdp.belief import initial_belief
from pomdp.compile import Tables, compile_tables
from pomdp.fit import Episode, Transition, fitted_domain
from pomdp.generation import accept
from pomdp.patch import LOAD_STAMP
from pomdp.policy import AlphaVectorPolicy, PolicyMismatch
from pomdp.score import AttemptEpisode
from shared.versioning import ModelVersion
from tests import t8_data, t11_runs, t13_injections

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "t15_fixtures"
TABLES, POLICY = "jam_removal.tables.json", "jam_removal.policy.json"
SETTINGS = "settings.json"
REMOVAL = "R1:Goto/outcome:at(B,handle_left)"
JAM_ARTIFACTS = ROOT / "domains" / "cooperative_grid_po" / "artifacts"
WEDGE_ARTIFACTS = ROOT / "domains" / "cooperative_grid_wedge_po" / "artifacts"
JULIA = os.environ.get("MAAOS_JULIA_BIN",
                       str(pathlib.Path.home() / ".local/opt/julia-1.10.13/bin/julia"))
JULIA_MEMORY = 4 * 2 ** 30

PINS = {
    "julia/Project.toml": "24937641d8913bc068e14df762988c38bd6354d010edd02f9ed5780fc8d300d6",
    "julia/Manifest.toml": "0f848dac9c6000f944780e00ab28cadc5628650cc155d8ff98aaa5d73ce46255",
    "julia/solve_many.jl": "7aa36b30f83b0fcb021273240d27e95c7d579534a6d814c3b178be949891c659",
    "julia/compile_tabular.jl":
        "264bf91adc21a2874f3599fd0c26275a5bddc66e8c4b8b2bd4b42541fbd1c064",
    "domains/cooperative_grid_wedge_po/artifacts/pomdp_policy.json":
        "9495ebdddfa8cae41f810411d4ca65e63dfe647d5f47f7a80671cc755c583cce",
    "tests/t15_fixtures/" + TABLES:
        "1ab0539a73cba075e8df628ef681eee9bd948b9f23bf85f15f9c4296d57836ad",
    "tests/t15_fixtures/" + POLICY:
        "5d0aeeafe5e86bd6af56fc5b2edd414ad5af7a72aaa2c4fe36fb53f490a37720",
    "tests/t15_fixtures/" + SETTINGS:
        "4e9b690858e8a2a3815239a6acdf5d365c54bf5ba3b294d053b00b3e9725134c",
}

CONSISTENT = "consistent"
OTHER = "ab" * 32                                       # a sha256 of nothing here


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@functools.lru_cache(maxsize=None)
def _removal_text() -> str:
    kept, _ = t13_injections.removals(t11_runs.true_document(t11_runs.JAM), t11_runs.JAM)
    (found,) = [r for r in kept if r.id == REMOVAL]
    return json.dumps(D.written_form(found.document))


def removal() -> Dict[str, Any]:
    """The document of the fixture's model, in the written form."""
    data: Dict[str, Any] = json.loads(_removal_text())
    return data


def true_bytes() -> bytes:
    return (JAM_ARTIFACTS / "true_model.json").read_bytes()


def true_document() -> Dict[str, Any]:
    return D.written_form(t11_runs.true_document(t11_runs.JAM))


def settings() -> D.SolverSettings:
    return D.SolverSettings(
        manifest_sha256=sha((ROOT / "julia" / "Manifest.toml").read_bytes()))


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


@functools.lru_cache(maxsize=None)
def evidence(n: int = 10) -> Tuple[Episode, ...]:
    """The first n episodes of T15's Jam development stream 0."""
    setup = dataclasses.replace(t8_data.JAM, backend_base=20_000_000)
    return tuple(t8_data.episode(setup, 0, e) for e in range(n))


# ── the opt-in solve ────────────────────────────────────────────────────────────────────────
def solve_bound(settings_path: pathlib.Path, directory: pathlib.Path
                ) -> "subprocess.CompletedProcess[str]":
    """One Julia process of `solve_bound.jl`, stopped above `JULIA_MEMORY` resident."""
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen([JULIA, "--project=julia", "julia/solve_bound.jl",
                                 str(settings_path), str(directory)], cwd=ROOT, stdout=out,
                                stderr=err)
        while proc.poll() is None:
            status = pathlib.Path(f"/proc/{proc.pid}/status")
            try:
                lines = status.read_text().splitlines()
            except OSError:
                lines = []
            resident = sum(int(x.split()[1]) * 1024 for x in lines if x.startswith("VmRSS:"))
            if resident > JULIA_MEMORY:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"julia stopped at {resident / 2 ** 30:.2f} GiB resident")
            time.sleep(0.2)
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(proc.args, proc.returncode, out.read(), err.read())


def write_inputs(directory: pathlib.Path) -> None:
    """The two files the solver reads, made from the removal's document."""
    document = removal()
    tables = D.deployment_tables(document, D.prior_values(document))
    (directory / TABLES).write_bytes(D.solver_input(tables))
    (directory / SETTINGS).write_bytes(settings().dumps())


def regenerate(directory: pathlib.Path = FIXTURES) -> None:
    """Write the three fixture files again. Opt-in."""
    if os.environ.get("MAAOS_JULIA") != "1":
        raise RuntimeError("opt-in: set MAAOS_JULIA=1")
    write_inputs(directory)
    done = solve_bound(directory / SETTINGS, directory)
    if done.returncode != 0:
        raise RuntimeError(done.stderr)
    print(done.stdout, end="")


# ── the store under test ────────────────────────────────────────────────────────────────────
class StoreCase(unittest.TestCase):
    """A store in a temporary directory, with helpers that stage, check and forge."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        self.blobs = D.BlobStore(self.root / "blobs")
        self.store = D.DeploymentStore(self.root / "unit", self.blobs)

    def bodies(self, count: int) -> List[Dict[str, Any]]:
        return [{"kind": "tested", "look": 1, "operations": [["note", i]], **self.store.in_force()}
                for i in range(count)]

    def stage(self, bodies: Sequence[Dict[str, Any]] = (), *,
              document: Optional[Dict[str, Any]] = None, values: Optional[D.Values] = None,
              tables: Optional[Tables] = None, policy: Optional[bytes] = None,
              **changes: Any) -> D.Transaction:
        """A `test-qmdp` deployment of `document` at `values` unless something else is given."""
        document = removal() if document is None else document
        values = D.prior_values(document) if values is None else values
        tables = D.deployment_tables(document, values) if tables is None else tables
        parts: Dict[str, Any] = {
            "lineage": {"active": []}, "settings": D.QMDP_SETTINGS, "policy_kind": D.TEST_QMDP,
            "version": str(ModelVersion(0, "t15-dev")), "status": CONSISTENT, **changes}
        return self.store.stage(bodies, document=document, values=values, tables=tables,
                                policy=D.qmdp_policy(tables) if policy is None else policy,
                                **parts)

    def stage_bound(self, **changes: Any) -> D.Transaction:
        """The fixture: the solver's policy at prior means."""
        return self.stage(**{"settings": settings(), "policy": fixture(POLICY),
                             "policy_kind": D.JULIA_BOUND, **changes})

    def check(self, name: str, *, evidence: Optional[Sequence[Episode]] = None,
              true_document: Optional[bytes] = None, replay: Optional[D.Replay] = None,
              final: bool = False) -> D.CheckReport:
        return D.check_deployment(self.store, name, evidence=evidence,
                                  true_document=true_document, replay=replay, final=final)

    def publish(self, staged: D.Transaction, **given: Any) -> D.Transaction:
        self.check(staged.receipt_digest, **given)
        self.store.publish(staged)
        return staged

    def two(self) -> Tuple[D.Transaction, D.Transaction]:
        """The fixture in force, then a fitted deployment of a look with two events."""
        first = self.publish(self.stage_bound())
        values = D.fitted_values(removal(), evidence())
        second = self.publish(self.stage(self.bodies(2), values=values,
                                         version=str(ModelVersion(1, "t15-dev"))),
                              evidence=evidence())
        return first, second

    def refused(self, member: str, call: Callable[[], Any], *, says: str = "") -> None:
        with self.assertRaises(D.DeploymentRefused) as caught:
            call()
        self.assertEqual(caught.exception.member, member, str(caught.exception))
        self.assertIn(says, str(caught.exception))

    def forge(self, base: D.Transaction, record: Optional[D.Deployment] = None,
              **receipt: Any) -> str:
        """The transaction with another record or receipt, every digest above the change made
        again: what a change looks like to somebody who also repairs the hashes."""
        if record is not None:
            receipt["deployment"] = self.store.deployments.put(record.dumps())
        return self.store.receipts.put(dataclasses.replace(base.receipt, **receipt).dumps())


# ── items 1, 2, 3, 6 and 9 ──────────────────────────────────────────────────────────────────
class TestTheFixture(StoreCase):
    """Items 3, 6 and 9: the committed solver policy, replayed in Python."""

    def test_the_bound_policy_passes_as_a_final_deployment(self) -> None:
        staged = self.stage_bound()
        report = self.check(staged.receipt_digest, final=True)
        self.assertEqual((report.committed, report.policy_kind, report.mode, report.replayed,
                          report.final), (False, "julia-bound", "prior means", False, True))
        self.store.publish(staged)
        self.assertTrue(self.check(staged.receipt_digest, final=True).committed)

    def test_the_files_are_what_the_policy_says_the_solver_read(self) -> None:
        bound = json.loads(fixture(POLICY))["bound"]
        self.assertEqual(bound, {"tables_sha256": sha(fixture(TABLES)),
                                 "settings_sha256": sha(fixture(SETTINGS)),
                                 "planning_digest": B.planning_digest(
                                     Tables.from_json(json.loads(fixture(TABLES))))})

    def test_the_policy_replays_on_the_tables_of_the_model(self) -> None:
        policy = D.load_policy(fixture(POLICY), D.JULIA_BOUND)
        tables = D.deployment_tables(removal(), D.prior_values(removal()))
        assert isinstance(policy, AlphaVectorPolicy)
        policy.check(tables)
        start = initial_belief(tables)
        self.assertAlmostEqual(policy.value(start), policy.value_b0, places=12)
        self.assertIn(tables.actions[policy.best_action(start)], tables.actions)

    def edited(self, change: Callable[[Dict[str, Any]], Any]) -> bytes:
        data = json.loads(fixture(POLICY))
        change(data)
        return json.dumps(data).encode("utf-8")

    def refuses_policy(self, member: str, policy: bytes, says: str = "") -> None:
        staged = self.stage_bound(policy=policy)
        self.refused(member, lambda: self.check(staged.receipt_digest), says=says)
        self.refused(D.RECEIPT, lambda: self.store.publish(staged))
        self.assertIsNone(self.store.current())

    def test_a_policy_without_the_solvers_block_is_refused(self) -> None:
        self.refuses_policy(D.BOUND, self.edited(lambda p: p.pop("bound")), "no block")
        for key in ("tables_sha256", "planning_digest", "settings_sha256"):
            with self.subTest(missing=key):
                self.refuses_policy(D.BOUND, self.edited(lambda p: p["bound"].pop(key)), key)

    def test_a_policy_solved_from_other_files_is_refused(self) -> None:
        for key, says in (("tables_sha256", "tables file"),
                          ("planning_digest", "planning digest"),
                          ("settings_sha256", "settings")):
            with self.subTest(other=key):
                self.refuses_policy(D.BOUND,
                                    self.edited(lambda p: p["bound"].update({key: OTHER})), says)

    def test_a_digest_of_parsed_content_is_not_the_digest_of_the_file(self) -> None:
        compact = sha(json.dumps(json.loads(fixture(TABLES))).encode("utf-8"))
        self.assertNotEqual(compact, sha(fixture(TABLES)))
        self.refuses_policy(D.BOUND,
                            self.edited(lambda p: p["bound"].update(tables_sha256=compact)))

    def test_the_provenance_refuses_where_the_older_check_passes(self) -> None:
        """Item 9, one side: the lists and the model block are right, the file is another."""
        policy = self.edited(lambda p: p["bound"].update(tables_sha256=OTHER))
        loaded = D.load_policy(policy, D.JULIA_BOUND)
        assert isinstance(loaded, AlphaVectorPolicy)
        loaded.check(D.deployment_tables(removal(), D.prior_values(removal())))
        self.refuses_policy(D.BOUND, policy)

    def test_the_older_check_refuses_where_the_provenance_passes(self) -> None:
        """Item 9, the other side: the solver's block is right, a list or the model block is not
        the tables'."""
        def swap(p: Dict[str, Any]) -> None:
            p["states"][0], p["states"][1] = p["states"][1], p["states"][0]
        for change in (swap, lambda p: p.update(model={"planning_digest": OTHER})):
            self.refuses_policy(D.POLICY_CHECK, self.edited(change), "differ from the tables'")

    def test_the_policys_solver_block_is_that_of_the_settings(self) -> None:
        for key, value in (("max_steps", 400), ("precision", 1e-5), ("prunethresh", "0.1"),
                           ("version", "0.1.5"), ("julia", "1.10.12"), ("name", "SARSOP")):
            with self.subTest(key=key):
                self.refuses_policy(D.SOLVER,
                                    self.edited(lambda p: p["solver"].update({key: value})))
        stopped = {"rule": "live_beliefs", "limit": 1000, "live_beliefs": 1001}
        self.refuses_policy(D.SOLVER, self.edited(lambda p: p.update(stopped=stopped)))

    def test_the_kind_does_not_open_another_door(self) -> None:
        """The solver's file as a test policy, and a test policy as the solver's."""
        staged = self.stage_bound(policy_kind=D.TEST_QMDP)
        self.refused(D.POLICY, lambda: self.check(staged.receipt_digest))
        tables = D.deployment_tables(removal(), D.prior_values(removal()))
        self.refuses_policy(D.BOUND, D.qmdp_policy(tables), "no block")


class TestValuesAreRefitted(StoreCase):
    """Items 1 and 2: a deployment is refused on its evidence, whatever its policy says."""

    def altered(self) -> D.Values:
        """The fitted values with one count and its value changed together."""
        good = D.fitted_values(removal(), evidence())
        i = next(i for i, p in enumerate(good.parameters) if p.trials)
        p = good.parameters[i]
        assert p.trials is not None and p.successes is not None
        k = p.successes - 1 if p.successes else 1
        prior = accept(removal(), LOAD_STAMP)[0].parameters[i].prior
        other = D.ParameterValue(p.name, (prior.a + k) / (prior.a + prior.b + p.trials), k,
                                 p.trials)
        return dataclasses.replace(good, parameters=good.parameters[:i] + (other,)
                                   + good.parameters[i + 1:])

    def test_integration_2_other_values_under_a_correct_policy_digest(self) -> None:
        """The tables and the policy are those of the right values, and their digests are
        right; only the record's values are not."""
        good = D.fitted_values(removal(), evidence())
        self.publish(self.stage_bound())
        tables = D.deployment_tables(removal(), good)
        right = self.stage(self.bodies(1), values=good)
        wrong = self.stage(self.bodies(1), values=self.altered(), tables=tables)
        self.assertEqual(wrong.deployment.policy_sha256, right.deployment.policy_sha256)
        self.check(right.receipt_digest, evidence=evidence())
        self.refused(D.VALUES, lambda: self.check(wrong.receipt_digest, evidence=evidence()))

    def test_other_values_with_their_own_tables_and_policy(self) -> None:
        """Everything in the record agrees with everything else, and not with the evidence."""
        staged = self.stage(values=self.altered())
        self.refused(D.VALUES, lambda: self.check(staged.receipt_digest, evidence=evidence()))

    def test_a_count_alone_is_compared(self) -> None:
        good = D.fitted_values(removal(), evidence())
        unseen = next(i for i, p in enumerate(good.parameters) if p.trials)
        p = good.parameters[unseen]
        assert p.trials is not None and p.successes is not None
        scaled = dataclasses.replace(p, trials=p.trials + 1)
        staged = self.stage(values=dataclasses.replace(
            good, parameters=good.parameters[:unseen] + (scaled,)
            + good.parameters[unseen + 1:]))
        self.refused(D.VALUES, lambda: self.check(staged.receipt_digest, evidence=evidence()))

    def test_other_evidence_is_refused(self) -> None:
        staged = self.stage(values=D.fitted_values(removal(), evidence()))
        given = evidence()
        first = given[0].transitions[0]
        edited = dataclasses.replace(given[0], transitions=(
            dataclasses.replace(first, observation=first.observation + "x"),
            *given[0].transitions[1:]))
        for what, other in (("one missing", given[:-1]), ("two exchanged", (
                given[1], given[0], *given[2:])), ("one observation", (edited, *given[1:]))):
            with self.subTest(what=what):
                self.refused(D.EVIDENCE,
                             lambda: self.check(staged.receipt_digest, evidence=other))
        self.check(staged.receipt_digest, evidence=given)

    def test_a_parameter_without_a_trial_is_at_its_prior_mean(self) -> None:
        """A value carried from another model is refused where the evidence says nothing."""
        none = D.fitted_values(removal(), ())
        priors = D.prior_values(removal())
        self.assertEqual(none.by_name(), priors.by_name())
        self.assertEqual({(p.successes, p.trials) for p in none.parameters}, {(0, 0)})
        carried = dataclasses.replace(none, parameters=(
            dataclasses.replace(none.parameters[0], value=Fraction(3, 7)),
            *none.parameters[1:]))
        staged = self.stage(values=carried)
        self.refused(D.VALUES, lambda: self.check(staged.receipt_digest, evidence=()))

    def test_c1_02_a_policy_of_the_true_tables_in_another_models_deployment(self) -> None:
        """The audit's scenario: the committed Jam policy, solved from the true tables, in a
        bundle of a model with every parameter at 1/2 and stated as solved from that model's
        tables. `check_bundle` reports it valid on that statement; here it is refused."""
        committed = (JAM_ARTIFACTS / "pomdp_policy.json").read_bytes()
        policy = AlphaVectorPolicy.from_json(json.loads(committed))
        domain, problem = accept(true_document(), LOAD_STAMP)
        halves = fitted_domain(domain, {p.name: Fraction(1, 2) for p in domain.parameters},
                               LOAD_STAMP.version)
        tables = compile_tables(halves, problem)
        stated = B.PolicyMember(policy, solved_from=B.planning_digest(tables))
        self.assertEqual(B.check_bundle(B.Bundle.of(halves, problem, tables, policy=stated)
                                        ).policy, B.VALID_POLICY)
        values = D.prior_values(true_document())             # the priors' means are 1/2 as well
        self.assertEqual(set(values.by_name().values()), {Fraction(1, 2)})
        staged = self.stage(document=true_document(), values=values, settings=settings(),
                            policy=committed, policy_kind=D.JULIA_BOUND)
        self.assertEqual(staged.deployment.planning_digest, stated.solved_from)
        self.refused(D.BOUND, lambda: self.check(staged.receipt_digest), says="no block")

    def test_the_solvers_policy_of_one_model_in_a_deployment_of_another(self) -> None:
        """The same scenario with a policy that does carry the solver's block: the deployment
        has the same structure at other values."""
        staged = self.stage_bound(values=D.fitted_values(removal(), evidence()))
        self.refused(D.BOUND, lambda: self.check(staged.receipt_digest, evidence=evidence()),
                     says="tables file")


class TestValueModes(StoreCase):
    """Item 8: three modes, on the true Jam document, whose three sets of values differ."""

    def setUp(self) -> None:
        super().setUp()
        self.document = true_document()
        self.values = {D.PRIOR_MEANS: D.prior_values(self.document),
                       D.TRUE_VALUES: D.true_values(true_bytes()),
                       D.FITTED: D.fitted_values(self.document, evidence())}
        self.given: Dict[str, Dict[str, Any]] = {
            D.PRIOR_MEANS: {}, D.TRUE_VALUES: {"true_document": true_bytes()},
            D.FITTED: {"evidence": evidence()}}

    def test_each_mode_passes(self) -> None:
        for mode in D.MODES:
            staged = self.stage(document=self.document, values=self.values[mode])
            self.assertEqual(self.check(staged.receipt_digest, **self.given[mode]).mode, mode)

    def test_no_mode_passes_with_the_values_of_another(self) -> None:
        for mode in D.MODES:
            for other in D.MODES:
                if other == mode:
                    continue
                mine = self.values[mode]
                mixed = dataclasses.replace(mine, parameters=tuple(
                    dataclasses.replace(p, value=q.value)
                    for p, q in zip(mine.parameters, self.values[other].parameters)))
                with self.subTest(mode=mode, values=other):
                    staged = self.stage(document=self.document, values=mixed)
                    self.refused(D.VALUES,
                                 lambda: self.check(staged.receipt_digest, **self.given[mode]))

    def test_a_mode_has_its_own_members_and_no_others(self) -> None:
        prior, true, fitted = (self.values[m] for m in D.MODES)
        for values, change in (
                (prior, {"evidence_digest": OTHER}), (prior, {"true_sha256": OTHER}),
                (prior, {"parameters": fitted.parameters}), (prior, {"mode": "carried"}),
                (true, {"true_sha256": None}), (true, {"evidence_digest": OTHER}),
                (fitted, {"evidence_digest": None}), (fitted, {"mode": D.PRIOR_MEANS}),
                (fitted, {"parameters": prior.parameters})):
            with self.subTest(mode=values.mode, change=sorted(change)):
                self.refused(D.VALUES, lambda: dataclasses.replace(values, **change))

    def test_the_caller_gives_what_the_mode_needs_and_nothing_else(self) -> None:
        staged = {m: self.stage(document=self.document, values=self.values[m]).receipt_digest
                  for m in D.MODES}
        self.refused(D.EVIDENCE, lambda: self.check(staged[D.PRIOR_MEANS], evidence=evidence()))
        self.refused(D.EVIDENCE, lambda: self.check(staged[D.FITTED]))
        self.refused(D.TRUE_DOCUMENT, lambda: self.check(staged[D.TRUE_VALUES]))
        self.refused(D.TRUE_DOCUMENT,
                     lambda: self.check(staged[D.PRIOR_MEANS], true_document=true_bytes()))
        self.refused(D.TRUE_DOCUMENT, lambda: self.check(
            staged[D.TRUE_VALUES], true_document=true_bytes() + b"\n"))
        self.refused(D.TRUE_DOCUMENT, lambda: D.true_values(
            json.dumps(self.document).encode("utf-8")), says="no value")

    def test_true_values_belong_to_the_true_structure(self) -> None:
        staged = self.stage(values=self.values[D.TRUE_VALUES])          # the removal's document
        self.refused(D.DOCUMENT, lambda: self.check(staged.receipt_digest,
                                                    true_document=true_bytes()))

    def test_no_argument_of_the_check_has_a_default(self) -> None:
        name = self.stage().receipt_digest
        given = {"evidence": None, "true_document": None, "replay": None, "final": False}
        D.check_deployment(self.store, name, **given)                   # type: ignore[arg-type]
        for left_out in given:
            with self.assertRaises(TypeError):
                D.check_deployment(self.store, name, **{                # type: ignore[arg-type]
                    k: v for k, v in given.items() if k != left_out})


# ── items 4 and 10 ──────────────────────────────────────────────────────────────────────────
class TestSolverInputAndCache(StoreCase):

    def setUp(self) -> None:
        super().setUp()
        self.cache = D.PolicyCache(self.root / "cache", self.blobs)
        self.key = (settings().digest(), sha(fixture(TABLES)))

    def test_the_schema_of_the_two_files(self) -> None:
        """Item 10."""
        self.assertEqual(settings().dumps(), fixture(SETTINGS))
        self.assertEqual(settings().digest(), PINS["tests/t15_fixtures/" + SETTINGS])
        self.assertEqual(json.loads(settings().dumps()), {
            "format": "maaos-t15-solver-settings/1",
            "solver": {"name": "NativeSARSOP", "version": "0.1.4"}, "max_steps": 500,
            "precision": 1e-06, "prune_threshold": "Inf",
            "stopping_rule": {"name": "live_beliefs", "limit": 2000}, "julia": "1.10.13",
            "manifest_sha256": PINS["julia/Manifest.toml"]})
        with tempfile.TemporaryDirectory() as directory:
            write_inputs(pathlib.Path(directory))
            for name in (TABLES, SETTINGS):
                self.assertEqual((pathlib.Path(directory) / name).read_bytes(), fixture(name))
        tables = json.loads(fixture(TABLES))
        self.assertEqual(sorted(tables), ["R", "T", "Z", "actions", "b0", "discount", "format",
                                          "model", "observations", "states", "terminals"])
        self.assertEqual(tables["model"], {"planning_digest": B.planning_digest(
            Tables.from_json(tables))})

    def test_the_settings_are_those_of_the_earlier_solver_script(self) -> None:
        text = (ROOT / "julia" / "solve_many.jl").read_text(encoding="utf-8")
        ours = (ROOT / "julia" / "solve_bound.jl").read_text(encoding="utf-8")
        s = settings()
        for line in (f"const MAX_STEPS = {s.max_steps}\n", "const PRECISION = 1e-6\n",
                     f"const PRUNETHRESH = {s.prune_threshold}\n",
                     f"const MAX_LIVE_BELIEFS = {s.stopping_limit}\n",
                     f'rule="{s.stopping_rule}"', f'version="{s.solver_version}"'):
            self.assertIn(line, text)
        self.assertEqual(s.precision, 1e-6)
        for line in ("init_lower=NativeSARSOP.BlindLowerBound(; bel_res=1e-2, max_iter=10_000, "
                     "max_time=Inf),",
                     "init_upper=NativeSARSOP.FastInformedBound(; bel_res=1e-2, "
                     "max_iter=10_000, max_time=Inf))"):
            self.assertIn(line, text)
            self.assertIn(line, ours)

    def test_the_bytes_are_the_planning_content_and_nothing_else(self) -> None:
        """Two stamps of one model give one file; the ordinary tables do not."""
        domain, problem = accept(removal(), LOAD_STAMP)
        values = {p.name: p.prior.mean for p in domain.parameters}
        a, b = (compile_tables(fitted_domain(domain, values, ModelVersion(r, "x")), problem)
                for r in (1, 2))
        self.assertNotEqual(a.dumps(), b.dumps())
        self.assertEqual(D.solver_input(a), D.solver_input(b))
        self.assertEqual(D.solver_input(a), fixture(TABLES))
        self.assertEqual(D.solver_tables(D.solver_tables(a)), D.solver_tables(a))
        self.assertEqual(D.solver_input(Tables.from_json(json.loads(D.solver_input(a)))),
                         D.solver_input(a))

    def test_every_setting_moves_the_configuration_digest(self) -> None:
        """Item 10: other settings or versions do not share a cached policy."""
        base = settings()
        self.cache.store(*self.key, fixture(POLICY), D.JULIA_BOUND, "solve 1")
        seen = {base.digest()}
        for f in dataclasses.fields(D.SolverSettings):
            value = getattr(base, f.name)
            other = dataclasses.replace(base, **{
                f.name: value + "x" if isinstance(value, str) else value * 2})
            self.assertEqual(D.SolverSettings.from_json(json.loads(other.dumps())), other)
            self.assertNotIn(other.digest(), seen)
            seen.add(other.digest())
            self.assertIsNone(self.cache.lookup(other.digest(), self.key[1]), f.name)
        self.assertNotIn(D.QMDP_SETTINGS.digest(), seen)

    def test_settings_with_other_keys_are_refused(self) -> None:
        good = json.loads(settings().dumps())
        for change in ({"seed": 1}, {"max_steps": True}, {"max_steps": 1.5}, {"precision": 1},
                       {"format": "other"}, {"solver": {"name": "NativeSARSOP"}}):
            self.refused(D.SETTINGS, lambda: D.SolverSettings.from_json({**good, **change}))
        self.refused(D.SETTINGS, lambda: D.SolverSettings.from_json(
            {k: v for k, v in good.items() if k != "julia"}))

    def test_a_reused_policy_keeps_the_provenance_of_its_solve(self) -> None:
        """Item 4."""
        self.assertIsNone(self.cache.lookup(*self.key))
        made = self.cache.store(*self.key, fixture(POLICY), D.JULIA_BOUND, "solve 1")
        self.assertEqual((made.first, made.reused), ("solve 1", False))
        used = D.PolicyCache(self.root / "cache", self.blobs).lookup(*self.key)
        assert used is not None
        self.assertEqual(used, dataclasses.replace(made, reused=True))
        self.assertEqual(self.blobs.get(used.policy_sha256), fixture(POLICY))
        again = self.cache.store(*self.key, fixture(POLICY), D.JULIA_BOUND, "solve 2")
        self.assertEqual((again.first, again.reused), ("solve 1", True))

    def test_equal_planning_digests_do_not_share_a_policy(self) -> None:
        """Item 4: the ordinary tables of the model have its planning digest and other bytes."""
        domain, problem = accept(removal(), LOAD_STAMP)
        ordinary = compile_tables(domain, problem)
        data = ordinary.dumps().encode("utf-8")
        self.assertEqual(B.planning_digest(ordinary),
                         json.loads(fixture(TABLES))["model"]["planning_digest"])
        self.assertNotEqual(sha(data), sha(fixture(TABLES)))
        self.cache.store(*self.key, fixture(POLICY), D.JULIA_BOUND, "solve 1")
        self.assertIsNone(self.cache.lookup(self.key[0], sha(data)))
        self.refused(D.BOUND, lambda: self.cache.store(
            self.key[0], sha(data), fixture(POLICY), D.JULIA_BOUND, "solve 1"))

    def test_what_the_cache_refuses_to_enter_or_to_give(self) -> None:
        """A policy of other settings, a test policy under the solver's key, a second policy of
        one key, a file that changed."""
        self.refused(D.BOUND, lambda: self.cache.store(
            D.QMDP_SETTINGS.digest(), self.key[1], fixture(POLICY), D.JULIA_BOUND, "x"))
        qmdp = D.qmdp_policy(D.deployment_tables(removal(), D.prior_values(removal())))
        self.refused(D.BOUND, lambda: self.cache.store(*self.key, qmdp, D.TEST_QMDP, "x"))
        self.assertFalse(self.cache.store(D.QMDP_SETTINGS.digest(), self.key[1], qmdp,
                                          D.TEST_QMDP, "x").reused)
        entry = self.cache.store(*self.key, fixture(POLICY), D.JULIA_BOUND, "solve 1")
        data = json.loads(fixture(POLICY))
        data["alphas"][0][0] += 1.0
        self.refused(D.POLICY, lambda: self.cache.store(
            *self.key, json.dumps(data).encode("utf-8"), D.JULIA_BOUND, "solve 2"),
            says="two solves of one input differ")
        (self.blobs.root / entry.policy_sha256).write_bytes(json.dumps(data).encode("utf-8"))
        self.refused(D.POLICY, lambda: self.cache.lookup(*self.key))

    def test_two_settings_do_not_share_a_deployment(self) -> None:
        """Item 10, at the check: the record names other settings than the solver read."""
        staged = self.stage_bound(settings=dataclasses.replace(settings(), max_steps=400))
        self.refused(D.BOUND, lambda: self.check(staged.receipt_digest), says="settings")


class TestTestPolicies(StoreCase):
    """Item 11."""

    def test_a_test_policy_is_refused_in_a_final_run(self) -> None:
        staged = self.stage()
        self.assertEqual(self.check(staged.receipt_digest).policy_kind, "test-qmdp")
        self.refused(D.POLICY_KIND, lambda: self.check(staged.receipt_digest, final=True))

    def test_it_is_the_solution_of_the_deployments_tables(self) -> None:
        tables = D.deployment_tables(removal(), D.prior_values(removal()))
        good = json.loads(D.qmdp_policy(tables))
        policy = D.load_policy(D.qmdp_policy(tables), D.TEST_QMDP)
        self.assertEqual(policy, D.load_policy(D.canonical(good), D.TEST_QMDP))
        good["q"][0][0] += 1.0
        staged = self.stage(policy=D.canonical(good))
        self.refused(D.POLICY_CHECK, lambda: self.check(staged.receipt_digest))
        other = D.deployment_tables(removal(), D.fitted_values(removal(), evidence()))
        staged = self.stage(policy=D.qmdp_policy(other))
        self.refused(D.BOUND, lambda: self.check(staged.receipt_digest))
        staged = self.stage(settings=settings())
        self.refused(D.SETTINGS, lambda: self.check(staged.receipt_digest))


# ── item 13 ─────────────────────────────────────────────────────────────────────────────────
def own_root(bodies_by_look: Sequence[Sequence[Any]]) -> str:
    """The root of the log from the bodies alone, written here apart from the module."""
    root = hashlib.sha256(b"").digest()
    for bodies in bodies_by_look:
        for body in bodies:
            text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            root = hashlib.sha256(root + hashlib.sha256(text.encode("utf-8")).digest()).digest()
    return root.hex()


class TestTheTransaction(StoreCase):

    def test_the_chain_is_recomputed_from_the_bodies_alone(self) -> None:
        _, second = self.two()
        third = self.publish(self.stage(self.bodies(3)))
        looks = [t.events() for t in self.store.history()]
        self.assertEqual([len(b) for b in looks], [0, 2, 3])
        for n, t in enumerate(self.store.history(), start=1):
            self.assertEqual(t.receipt.sequence, n)
            self.assertEqual(t.receipt.previous_root, own_root(looks[:n - 1]))
            self.assertEqual(t.receipt.root, own_root(looks[:n]))
            self.assertEqual(t.deployment.log_root, own_root(looks[:n]))
        self.assertEqual(self.store.current(), third)
        self.assertEqual(third.receipt.previous_receipt, second.receipt_digest)
        self.assertEqual(third.deployment.parent, second.deployment_digest)

    def test_a_look_without_an_event_leaves_the_root(self) -> None:
        first = self.publish(self.stage())
        second = self.publish(self.stage(version="t15-dev.r1"))
        self.assertEqual(first.receipt.root, D.EMPTY_ROOT)
        self.assertEqual(second.receipt.root, D.EMPTY_ROOT)
        self.assertNotEqual(first.deployment_digest, second.deployment_digest)

    def test_no_body_holds_the_digest_of_a_deployment_that_follows_it(self) -> None:
        self.two()
        self.publish(self.stage(self.bodies(1)))
        history = self.store.history()
        for k, t in enumerate(history):
            for later in history[k:]:
                for body in t.bodies:
                    self.assertNotIn(later.deployment_digest, body.decode("utf-8"))
        named = history[1].events()[0]["previous_deployment"]
        self.assertEqual(named, history[0].deployment_digest)
        # the search itself: a body with the digest anywhere in its text is refused
        body = D.canonical({"note": {"see": ["x" + OTHER]}})
        D.refuse_forward_reference([body], sha(b"another"))
        self.refused(D.EVENT_BODY, lambda: D.refuse_forward_reference([body], OTHER))

    def test_the_search_is_made_when_staging_and_when_checking(self) -> None:
        """A real digest cannot be foreseen in a body, so the digest is fixed here."""
        with mock.patch.object(D.Deployment, "digest", lambda record: OTHER):
            self.refused(D.EVENT_BODY, lambda: self.stage(
                [{"next": OTHER, **self.store.in_force()}]), says="follows it")
        self.two()
        third = self.stage(self.bodies(1))
        with mock.patch.object(D, "refuse_forward_reference") as search:
            chain = self.store.chain(third.receipt_digest)
        made = [([bytes(b) for b in c.args[0]], c.args[1]) for c in search.call_args_list]
        self.assertEqual(made, [([b for t in chain[:n] for b in t.bodies],
                                 chain[n - 1].deployment_digest) for n in (1, 2, 3)])

    def test_a_body_names_the_deployment_and_the_root_before_it(self) -> None:
        self.assertEqual(self.store.in_force(),
                         {"previous_deployment": None, "previous_root": None})
        self.publish(self.stage(self.bodies(1)))
        good = self.bodies(1)[0]
        self.assertTrue(all(isinstance(v, str) for v in self.store.in_force().values()))
        for change in ({"previous_deployment": OTHER}, {"previous_root": OTHER},
                       {"previous_deployment": None}, {"previous_root": None}):
            self.refused(D.EVENT_BODY, lambda: self.stage([good, {**good, **change}]))
        for key in ("previous_deployment", "previous_root"):
            self.refused(D.EVENT_BODY,
                         lambda: self.stage([{k: v for k, v in good.items() if k != key}]))
        self.assertEqual(self.store.recover().unnamed_receipts, ())

    # each file changed in place
    def changed_in_place(self, path: pathlib.Path, old: bytes, new: bytes) -> None:
        data = path.read_bytes()
        self.assertIn(old, data)
        path.write_bytes(data.replace(old, new, 1))

    def refused_after(self, member: str, path: pathlib.Path, old: bytes, new: bytes) -> None:
        _, second = self.two()
        self.check(second.receipt_digest, evidence=evidence())
        self.changed_in_place(path, old, new)
        self.refused(member, lambda: self.check(second.receipt_digest, evidence=evidence()))

    def paths(self) -> Dict[str, pathlib.Path]:
        """The files of the second transaction, which do not depend on the test."""
        probe = StoreCase()
        probe.setUp()
        try:
            _, t = probe.two()
        finally:
            probe.doCleanups()
        s, r = self.store, t.deployment
        return {"body": s.events.root / t.receipt.events[1],
                "receipt": s.receipts.root / t.receipt_digest,
                "record": s.deployments.root / t.deployment_digest,
                "tables": self.blobs.root / r.tables_sha256,
                "settings": self.blobs.root / r.settings_digest,
                "policy": self.blobs.root / r.policy_sha256, "pointer": s.pointer}

    def test_a_changed_event_body_is_refused(self) -> None:
        self.refused_after(D.EVENT_BODY, self.paths()["body"], b"tested", b"forced")

    def test_a_changed_receipt_is_refused(self) -> None:
        self.refused_after(D.RECEIPT, self.paths()["receipt"], b'"sequence":2', b'"sequence":3')

    def test_a_changed_status_is_refused(self) -> None:
        self.refused_after(D.DEPLOYMENT, self.paths()["record"], b"consistent", b"unresolved")

    def test_a_changed_value_is_refused(self) -> None:
        self.refused_after(D.DEPLOYMENT, self.paths()["record"], b'"trials":', b'"trials":1')

    def test_a_changed_policy_is_refused(self) -> None:
        self.refused_after(D.POLICY, self.paths()["policy"], b'"q":[[', b'"q":[[1')

    def test_a_changed_tables_file_is_refused(self) -> None:
        self.refused_after(D.TABLES, self.paths()["tables"], b'"discount"', b'"discount" ')

    def test_a_changed_settings_file_is_refused(self) -> None:
        self.refused_after(D.SETTINGS, self.paths()["settings"], b"100000", b"100001")

    def test_a_changed_pointer_is_refused(self) -> None:
        name = self.paths()["receipt"].name.encode("ascii")
        self.refused_after(D.RECEIPT, self.store.pointer, name, OTHER.encode("ascii"))

    def test_any_changed_byte_of_any_file_is_refused(self) -> None:
        """Generated: one byte of one file of the chain, at seeded random places."""
        _, second = self.two()
        rng = random.Random(1504)
        files = list(self.paths().values())
        files += [b.root / n for b in (self.store.events, self.store.deployments,
                                       self.store.receipts) for n in b.digests()]
        for path in files:
            data = path.read_bytes()
            for _ in range(3):
                i = rng.randrange(len(data))
                byte = rng.choice([b for b in range(256) if b != data[i]])
                path.write_bytes(data[:i] + bytes([byte]) + data[i + 1:])
                with self.subTest(file=path.name, at=i, byte=byte):
                    with self.assertRaises(D.DeploymentRefused):
                        self.check(second.receipt_digest, evidence=evidence())
            path.write_bytes(data)
        self.check(second.receipt_digest, evidence=evidence())

    # the same changes with the hashes above them repaired
    def staged_second(self) -> D.Transaction:
        self.publish(self.stage_bound())
        return self.stage(self.bodies(2), values=D.fitted_values(removal(), evidence()))

    def test_a_changed_member_of_the_record_is_refused_with_its_name(self) -> None:
        """Item 1: every member that is recomputed, in a record whose own digest and receipt are
        made again."""
        staged = self.staged_second()
        record = staged.deployment
        earlier = self.store.history()[0].deployment
        with_value = record.written()
        with_value["domain"]["parameters"][0]["value"] = "1/2"
        cases: List[Tuple[str, Dict[str, Any]]] = [
            (D.LOG_ROOT, {"log_root": OTHER}), (D.PARENT, {"parent": None}),
            (D.PARENT, {"parent": OTHER}), (D.RESTORES, {"restores": OTHER}),
            (D.DOCUMENT, {"document": D.canonical(with_value).decode("utf-8")}),
            (D.PROBLEM, {"problem_digest": OTHER}), (D.LINEAGE, {"lineage_digest": OTHER}),
            (D.LINEAGE, {"lineage": '{"active":["x"]}'}),
            # values of another mode, consistent in themselves: the tables are not theirs
            (D.PLANNING, {"values": earlier.values}),
            # another structure, on which this evidence gives the same values
            (D.PLANNING, {"document": D.canonical(true_document()).decode("utf-8")}),
            (D.PLANNING, {"planning_digest": OTHER}), (D.TABLES, {"tables_sha256": OTHER}),
            (D.SETTINGS, {"settings_digest": OTHER}), (D.POLICY, {"policy_sha256": OTHER}),
            (D.SETTINGS, {"settings_digest": earlier.settings_digest}),
            (D.BOUND, {"policy_sha256": earlier.policy_sha256,
                       "policy_kind": D.JULIA_BOUND}),
        ]
        self.check(staged.receipt_digest, evidence=evidence())
        for member, change in cases:
            with self.subTest(change=sorted(change)):
                forged = self.forge(staged, dataclasses.replace(record, **change))
                given = None if "values" in change else evidence()
                self.refused(member, lambda: self.check(forged, evidence=given))
        for restored in (None, self.store.history()[0].deployment_digest):
            forged = self.forge(staged, dataclasses.replace(record, restores=restored))
            self.check(forged, evidence=evidence())

    def test_a_changed_link_of_the_receipt_is_refused_with_its_name(self) -> None:
        staged = self.staged_second()
        first = self.store.history()[0]
        body = self.store.events.put(D.canonical({**staged.events()[0], "kind": "forced"}))
        swapped = tuple(reversed(staged.receipt.events))
        for member, change in (
                (D.LOG_ROOT, {"root": OTHER}), (D.CHAIN, {"previous_root": OTHER}),
                (D.CHAIN, {"sequence": 3}), (D.CHAIN, {"sequence": 1}),
                (D.CHAIN, {"previous_receipt": None}), (D.RECEIPT, {"previous_receipt": OTHER}),
                (D.LOG_ROOT, {"events": swapped}), (D.LOG_ROOT, {"events": ()}),
                (D.LOG_ROOT, {"events": (body, staged.receipt.events[1])}),
                (D.EVENT_BODY, {"events": (OTHER,)}),
                (D.LOG_ROOT, {"deployment": first.deployment_digest}),
                (D.DEPLOYMENT, {"deployment": OTHER})):
            with self.subTest(change=change):
                forged = self.forge(staged, **change)
                self.refused(member, lambda: self.check(forged, evidence=evidence()))
        # a changed body with the root of the receipt repaired as well: the record holds it
        bodies = [D.canonical({**staged.events()[0], "kind": "forced"}), staged.bodies[1]]
        root = D.extend_root(staged.receipt.previous_root, bodies)
        forged = self.forge(staged, events=(body, staged.receipt.events[1]), root=root)
        self.refused(D.LOG_ROOT, lambda: self.check(forged, evidence=evidence()),
                     says="the record states")

    def test_the_log_gives_the_document_and_the_lineage(self) -> None:
        self.publish(self.stage(self.bodies(1)))
        staged = self.stage(self.bodies(2))
        record, seen = staged.deployment, []

        def replay(events: Sequence[Dict[str, Any]]) -> Any:
            seen.append([e["operations"] for e in events])
            return record.written(), record.lineage_json()
        self.assertTrue(self.check(staged.receipt_digest, replay=replay).replayed)
        self.assertEqual(seen, [[[["note", 0]], [["note", 0]], [["note", 1]]]])
        self.refused(D.REPLAY, lambda: self.check(staged.receipt_digest, replay=lambda e: (
            true_document(), record.lineage_json())), says="another document")
        self.refused(D.REPLAY, lambda: self.check(staged.receipt_digest, replay=lambda e: (
            record.written(), {"active": ["x"]})), says="another lineage")

    def test_only_a_passed_step_on_the_one_in_force_is_published(self) -> None:
        a, b = self.stage(), self.stage(version="t15-dev.r9")
        self.refused(D.RECEIPT, lambda: self.store.publish(a), says="has not passed")
        self.check(b.receipt_digest)
        self.publish(a)
        self.refused(D.CHAIN, lambda: self.store.publish(b))
        self.refused(D.CHAIN, lambda: self.check(b.receipt_digest))
        again = D.DeploymentStore(self.store.root, self.blobs)
        self.assertEqual(again.current(), a)
        c = self.stage(version="t15-dev.r2")
        self.refused(D.RECEIPT, lambda: again.publish(c), says="has not passed")

    def test_an_interruption_at_each_step(self) -> None:
        """The steps are called 1 to 6 in order; before step 6 the deployment in force stays,
        and what was written is listed and not read."""
        first = self.publish(self.stage())
        steps: List[int] = []

        class Stop(Exception):
            pass

        def attempt(last: int) -> None:
            def on_step(step: int) -> None:
                steps.append(step)
                if step == last:
                    raise Stop
            self.store = D.DeploymentStore(self.store.root, self.blobs, on_step)
            with self.assertRaises(Stop):
                self.publish(self.stage(self.bodies(1)))
        listed = {1: (0, 0, 1), 2: (0, 0, 1), 3: (0, 0, 1), 4: (0, 1, 1), 5: (1, 1, 1)}
        for last, counts in listed.items():
            steps.clear()
            attempt(last)
            self.assertEqual(steps, list(range(1, last + 1)))
            found = D.DeploymentStore(self.store.root, self.blobs).recover()
            self.assertEqual(found.current, first)
            self.assertEqual((len(found.unnamed_receipts), len(found.unnamed_deployments),
                              len(found.unnamed_events)), counts)
        steps.clear()
        attempt(6)
        self.assertEqual(steps, [1, 2, 3, 4, 5, 6])
        found = D.DeploymentStore(self.store.root, self.blobs).recover()
        assert found.current is not None
        self.assertEqual(found.current.deployment.parent, first.deployment_digest)
        self.assertEqual(found.unnamed_receipts + found.unnamed_deployments
                         + found.unnamed_events, ())

    def test_a_record_and_its_text(self) -> None:
        """A round trip, unknown and missing keys, and a pin of the canonical bytes."""
        staged = self.stage_bound()
        record = staged.deployment
        data = json.loads(record.dumps())
        self.assertEqual(D.Deployment.from_json(data), record)
        self.assertEqual(record.digest(), sha(json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")))
        self.assertEqual(record.digest(), RECORD_PIN)
        for name in (staged.receipt_digest, staged.deployment_digest):
            self.assertNotIn(name, record.dumps().decode("utf-8"))
        self.refused(D.DEPLOYMENT, lambda: D.Deployment.from_json({**data, "receipt": OTHER}))
        for key in data:
            with self.subTest(missing=key):
                self.refused(D.DEPLOYMENT, lambda: D.Deployment.from_json(
                    {k: v for k, v in data.items() if k != key}))
        for change in ({"parent": "x"}, {"status": ""}, {"policy_kind": "other"},
                       {"log_root": None}, {"lineage": []}, {"format": "x"}):
            self.refused(D.DEPLOYMENT, lambda: D.Deployment.from_json({**data, **change}))
        bad = json.loads(record.dumps())
        bad["values"]["parameters"][0]["value"] = "2/4"
        self.refused(D.VALUES, lambda: D.Deployment.from_json(bad))


class TestBlobs(StoreCase):

    def test_content_addressing(self) -> None:
        digest = self.blobs.put(b"one")
        self.assertEqual((digest, self.blobs.put(b"one")), (sha(b"one"), sha(b"one")))
        self.assertEqual((self.blobs.digests(), self.blobs.get(digest)), ((digest,), b"one"))
        (self.blobs.root / digest).write_bytes(b"two")
        for call in (lambda: self.blobs.get(digest), lambda: self.blobs.put(b"one"),
                     lambda: self.blobs.get(OTHER), lambda: self.blobs.get("../" + digest)):
            with self.assertRaises(D.BlobRefused):
                call()
        self.assertEqual([p.name for p in self.blobs.root.iterdir()], [digest])


class TestEvidenceDigest(unittest.TestCase):

    EPISODE = Episode(
        initial=frozenset({("at", ("A", "hall")), ("jammed", ("door",))}),
        transitions=(Transition(pre=frozenset({("at", ("A", "hall")), ("jammed", ("door",))}),
                                action="Pull(A)", post=frozenset({("open", ("door",))}),
                                observation="open(door) | status=ok"),))

    def test_the_canonical_content(self) -> None:
        """Written out here; the pin is the same in a process with other hash seeds."""
        text = ('{"initial":[["at",["A","hall"]],["jammed",["door"]]],"transitions":[{"action":'
                '"Pull(A)","observation":"open(door) | status=ok","post":[["open",["door"]]],'
                '"pre":[["at",["A","hall"]],["jammed",["door"]]]}]}')
        self.assertEqual(D.episode_digest(self.EPISODE), sha(text.encode("utf-8")))
        self.assertEqual(D.evidence_digest((self.EPISODE, self.EPISODE)),
                         sha(hashlib.sha256(text.encode("utf-8")).digest() * 2))

    def test_an_attempt_episode_is_digested_by_its_evidence(self) -> None:
        e = self.EPISODE
        rich = AttemptEpisode(e.initial, e.transitions, offered=(("Pull(A)",),), refused=(True,))
        self.assertEqual(D.episode_digest(rich), D.episode_digest(e))

    def test_every_part_and_the_order_count(self) -> None:
        e, t = self.EPISODE, self.EPISODE.transitions[0]
        others = [dataclasses.replace(e, initial=t.post), dataclasses.replace(e, transitions=())]
        others += [dataclasses.replace(e, transitions=(dataclasses.replace(t, **change),))
                   for change in ({"pre": t.post}, {"post": t.pre}, {"action": "Pull(B)"},
                                  {"observation": "x"})]
        self.assertEqual(len({D.episode_digest(x) for x in [e, *others]}), 7)
        a, b = others[0], others[1]
        self.assertNotEqual(D.evidence_digest((a, b)), D.evidence_digest((b, a)))
        self.assertNotEqual(D.evidence_digest((a,)), D.evidence_digest((a, a)))


# ── item 12 ─────────────────────────────────────────────────────────────────────────────────
class TestComparison(unittest.TestCase):

    def setUp(self) -> None:
        self.tables = Tables.from_json(json.loads(fixture(TABLES)))
        policy = D.load_policy(fixture(POLICY), D.JULIA_BOUND)
        assert isinstance(policy, AlphaVectorPolicy)
        self.policy = policy
        self.beliefs = D.registered_beliefs(self.tables)

    def test_the_registered_beliefs(self) -> None:
        t, labels = self.tables, [label for label, _ in self.beliefs]
        live = [s for i, s in enumerate(t.states) if i not in t.terminals]
        self.assertEqual(labels[:2], ["initial", "uniform"])
        self.assertEqual(labels[2:2 + len(live)], [f"state {s}" for s in live])
        after = labels[2 + len(live):]
        self.assertTrue(after and all(x.startswith("after ") for x in after))
        self.assertEqual(len(set(labels)), len(labels))
        reached = {(t.actions[a], t.observations[o]) for a in range(len(t.actions))
                   for s, w in t.b0 for sp, p in t.T[a][s] for o, q in t.Z[a][sp] if w * p * q}
        self.assertEqual({tuple(x[len("after "):].split(" -> ")) for x in after}, reached)
        for label, belief in self.beliefs:
            self.assertAlmostEqual(sum(belief), 1.0, places=12, msg=label)
            self.assertEqual(sum(belief[s] for s in t.terminals), 0, label)
        exact = D.deployment_tables(removal(), D.prior_values(removal()))
        self.assertEqual(D.registered_beliefs(exact), self.beliefs)

    def test_a_policy_against_itself(self) -> None:
        got = D.compare_policies(self.policy, self.policy, self.tables, self.beliefs)
        self.assertEqual((got.solver_differences, got.action_differences), ((), ()))
        self.assertEqual(got.alpha_vectors, (13, 13))
        self.assertEqual(got.value_b0[0], got.value_b0[1])
        self.assertAlmostEqual(got.value_b0[0], self.policy.value_b0, places=12)
        self.assertEqual(len(got.actions), len(self.beliefs))

    def test_the_differences_are_reported(self) -> None:
        """Against the fixture cut to the vectors of one action, under another solver block."""
        keep = [i for i, a in enumerate(self.policy.alpha_actions)
                if a == self.policy.alpha_actions[0]]
        other = dataclasses.replace(
            self.policy, model={"source": "an earlier format"}, value_b0=0.5,
            alphas=tuple(self.policy.alphas[i] for i in keep),
            alpha_actions=tuple(self.policy.alpha_actions[i] for i in keep),
            solver={k: v for k, v in self.policy.solver.items() if k != "prunethresh"})
        got = D.compare_policies(self.policy, other, self.tables, self.beliefs)
        self.assertEqual(got.solver_differences, ("prunethresh",))
        self.assertEqual(got.alpha_vectors, (13, len(keep)))
        self.assertEqual(got.recorded_value_b0, (self.policy.value_b0, 0.5))
        self.assertLessEqual(got.value_b0[1], got.value_b0[0])
        only = self.tables.actions[other.alpha_actions[0]]
        want = []
        for label, belief in self.beliefs:
            mine = self.tables.actions[self.policy.best_action(belief)]
            if mine != only:
                want.append((label, mine, only))
        self.assertTrue(want)
        self.assertEqual(got.action_differences, tuple(want))
        data = json.loads(json.dumps(got.to_json()))
        self.assertEqual(data["beliefs"], len(self.beliefs))
        self.assertEqual(len(data["action_differences"]), len(want))

    def test_a_policy_of_other_lists_is_refused(self) -> None:
        other = dataclasses.replace(self.policy, states=tuple(reversed(self.policy.states)))
        with self.assertRaises(PolicyMismatch):
            other.check(self.tables)
        with self.assertRaises(D.DeploymentRefused):
            D.compare_policies(self.policy, other, self.tables, self.beliefs)


# ── item 7, the imports, and item 5 ─────────────────────────────────────────────────────────
class TestFilesAndImports(unittest.TestCase):

    def test_the_pinned_files(self) -> None:
        """Item 7 and the frozen Wedge asset of item 12: neither the Julia project nor
        `solve_many.jl` nor an earlier artifact changed."""
        for name, pin in PINS.items():
            self.assertEqual(sha((ROOT / name).read_bytes()), pin, name)

    def test_the_module_imports_only_the_standard_library_shared_and_pomdp(self) -> None:
        source = (ROOT / "pomdp" / "deployment.py").read_text(encoding="utf-8")
        roots = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add((node.module or "").split(".")[0])
        self.assertLessEqual(roots, set(sys.stdlib_module_names) | {"shared", "pomdp"})
        self.assertFalse(roots & {"time", "datetime", "random", "subprocess"})
        for word in ("door", "agent", "wedge", "jam", "handle_", "shake"):
            self.assertNotIn(word, source.lower())

    def test_no_function_of_the_module_writes_the_solvers_block(self) -> None:
        """The block's name is read in `read_binding` and nowhere built into a file."""
        tree = ast.parse((ROOT / "pomdp" / "deployment.py").read_text(encoding="utf-8"))
        keys = [k.value for node in ast.walk(tree) if isinstance(node, ast.Dict)
                for k in node.keys if isinstance(k, ast.Constant)]
        self.assertNotIn("bound", keys)
        self.assertNotIn("settings_sha256", keys)

    def test_the_exports(self) -> None:
        self.assertEqual(len(set(D.__all__)), len(D.__all__))
        for name in D.__all__:
            self.assertTrue(hasattr(D, name), name)


@unittest.skipUnless(os.environ.get("MAAOS_JULIA") == "1",
                     "opt-in: set MAAOS_JULIA=1 (and MAAOS_JULIA_BIN) to solve with Julia")
class TestJulia(unittest.TestCase):
    """Item 5: the environment, one solve, and what the script refuses."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = pathlib.Path(directory.name)
        write_inputs(self.dir)

    def test_the_fixture_is_solved_again_byte_for_byte(self) -> None:
        done = solve_bound(self.dir / SETTINGS, self.dir)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.dir / POLICY).read_bytes(), fixture(POLICY))

    def test_sha_is_a_standard_library_and_the_project_does_not_name_it(self) -> None:
        done = subprocess.run([JULIA, "--project=julia", "-e",
                               "using SHA, TOML; print(pathof(SHA))"], cwd=ROOT,
                              capture_output=True, text=True, check=True)
        self.assertIn("/stdlib/v1.10/SHA/", done.stdout)
        self.assertNotIn("SHA", (ROOT / "julia" / "Project.toml").read_text(encoding="utf-8"))

    def test_the_settings_are_read_from_the_file(self) -> None:
        other = dataclasses.replace(settings(), max_steps=2, stopping_limit=5)
        (self.dir / SETTINGS).write_bytes(other.dumps())
        done = solve_bound(self.dir / SETTINGS, self.dir)
        self.assertEqual(done.returncode, 0, done.stderr)
        policy = json.loads((self.dir / POLICY).read_bytes())
        self.assertEqual(policy["solver"], other.solver_block())
        self.assertEqual(policy["bound"], {
            "tables_sha256": sha(fixture(TABLES)), "settings_sha256": other.digest(),
            "planning_digest": json.loads(fixture(TABLES))["model"]["planning_digest"]})
        self.assertEqual((policy["stopped"]["rule"], policy["stopped"]["limit"]),
                         ("live_beliefs", 5))
        self.assertGreater(policy["stopped"]["live_beliefs"], 5)

    def test_another_environment_or_schema_is_refused(self) -> None:
        for change, says in (({"julia": "1.10.12"}, "Julia version"),
                             ({"solver_version": "0.1.5"}, "solver version"),
                             ({"manifest_sha256": OTHER}, "Manifest sha256"),
                             ({"stopping_rule": "none"}, "names the rule")):
            (self.dir / SETTINGS).write_bytes(dataclasses.replace(settings(), **change).dumps())
            done = solve_bound(self.dir / SETTINGS, self.dir)
            with self.subTest(change=change):
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(says, done.stderr)
                self.assertFalse((self.dir / POLICY).exists())


#: The digest of the first deployment of the fixture at this format of the record.
RECORD_PIN = "0c775d11fca9462f2fba1cc2a0149bc3a95195a7e17afce7038b3ad06032751b"


if __name__ == "__main__":
    unittest.main()
