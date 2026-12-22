"""T12 S3 (ADR T12, decisions 2 and 3; gate items 12, 13 and 15): the model bundle and the
derived deterministic twin.

- Item 12: the five digests, the cost table of decision 2 ("What a change costs") one test per
  row on the committed jam model and, classified by the test's own reading of each row's
  condition, on the results of the sampled operations of every base model; the bundle check
  per member; the four policy properties; the committed artifacts; the manifest.
- Item 13: the derived applicability and nominal successor equal each hand-written twin on
  every reachable literal state and ground action of the two door models, and the reference
  evaluator (`ReferenceModel.applicable`, `ReferenceModel.apply` with the nominal label,
  projected to the observable literals; the old side, called here only) on the results of the
  sampled operations; they read no hidden literal; the witnesses of five wrong twins.
- Item 15: `pomdp/bundle.py` imports only what the brief allows, and not `pomdp.reference`.

The expected values are literals, or come from the other side of an equality.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import pathlib
import unittest
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pomdp import bundle as B
from pomdp import patch as P
from pomdp.belief import initial_belief
from pomdp.compile import Tables, compile_tables, fully_observable, problem_digest
from pomdp.generation import Stamp, accept
from pomdp.graph import build_graph, node_id
from pomdp.ground import GroundAction, Grounding, State, resolve, state_text
from pomdp.policy import AlphaVectorPolicy, PolicyMismatch
from pomdp.qmdp import QmdpPolicy
from pomdp.reference import ReferenceModel
from shared.skill_ir import (
    Bernoulli,
    Deterministic,
    DomainIR,
    LiftedLiteral,
    Predicate,
    ProblemIR,
)
from shared.skills import ValidatedCall
from shared.versioning import ModelVersion, Provenance
from tests import t12_corpus as C

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIRS = {"jam": ROOT / "domains" / "cooperative_grid_po" / "artifacts",
        "wedge": ROOT / "domains" / "cooperative_grid_wedge_po" / "artifacts"}
STAMP = Stamp(ModelVersion(0, "t12-bundle-test"), "the T12 bundle test")
EXPERIMENT = "t12-s3: a stale policy on purpose"

#: The `nominal` digests of the two true models: the digests the hand-written twins
#: (`domains/cooperative_grid_po/model.py`, `domains/cooperative_grid_wedge_po/model.py`) are
#: accepted for (decision 2, "Symbolic twin"), checked on every reachable literal state and
#: ground action by `TestHandWrittenTwins`.
TWIN_NOMINAL = {
    "jam": "3c510a5b7d7164807590cde4eab87fc829a4a71c07886ecbcb8cae69e7d882b1",
    "wedge": "ed254374208f30e354449366b540cf0fb8c0d8feeab7885a6d5aeabbe758af2e",
}

_REPORT: Dict[str, Any] = {}
_BEFORE: Dict[str, str] = {}


def _artifact_hashes() -> Dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for d in DIRS.values() for p in sorted(d.rglob("*")) if p.is_file()}


def setUpModule() -> None:
    _BEFORE.update(_artifact_hashes())


def tearDownModule() -> None:
    import os
    path = os.environ.get("MAAOS_T12_REPORT")
    if path and _REPORT:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_REPORT, f, indent=1, sort_keys=True, default=str)
    # no committed artifact is rewritten (gate item 12, last clause)
    after = _artifact_hashes()
    if not _BEFORE or after != _BEFORE:
        raise AssertionError(f"the artifacts changed during the bundle tests: "
                             f"{sorted(set(after.items()) ^ set(_BEFORE.items()))}")


# ── helpers ──────────────────────────────────────────────────────────────────────────────────
def _json(key: str, name: str) -> Dict[str, Any]:
    data: Dict[str, Any] = json.loads((DIRS[key] / name).read_text(encoding="utf-8"))
    return data


def _file_sha(key: str, name: str) -> str:
    return hashlib.sha256((DIRS[key] / name).read_bytes()).hexdigest()


def true_pair(key: str) -> Tuple[DomainIR, ProblemIR]:
    data = _json(key, "true_model.json")
    return DomainIR.from_canonical(data["domain"]), ProblemIR.from_canonical(data["problem"])


def stored_tables(key: str, name: str = "tables.json") -> Tables:
    return Tables.from_json(_json(key, name))


def stored_policy(key: str, name: str = "pomdp_policy.json") -> AlphaVectorPolicy:
    return AlphaVectorPolicy.from_json(_json(key, name))


def valued(domain: DomainIR, values: Mapping[str, Optional[Fraction]]) -> DomainIR:
    """`domain` with each parameter's value taken from `values` by name (None, the prior mean,
    for a name `values` does not hold); the stamps are kept."""
    return dataclasses.replace(domain, parameters=tuple(
        dataclasses.replace(p, value=values.get(p.name)) for p in domain.parameters))


def values_of(domain: DomainIR) -> Dict[str, Optional[Fraction]]:
    return {p.name: p.value for p in domain.parameters}


def loaded(document: Mapping[str, Any], values: Mapping[str, Optional[Fraction]]
           ) -> Tuple[DomainIR, ProblemIR]:
    domain, problem = accept(dict(document), STAMP)
    return valued(domain, values), problem


def pred(name: str, *args: str) -> Predicate:
    return Predicate(name, tuple(args))


def lit(name: str, *args: str, positive: bool = True) -> LiftedLiteral:
    return LiftedLiteral(pred(name, *args), positive)


_TABLES: Dict[Tuple[str, str], Tables] = {}


def fresh_tables(domain: DomainIR, problem: ProblemIR) -> Tables:
    """`compile_tables(domain, problem)`, kept per pair (keyed by the canonical JSON of both,
    which is all a compilation reads) so that the classes that compile one result's pair share
    one compilation (cleanup point 12 added a check of every result)."""
    key = (json.dumps(domain.canonical(), sort_keys=True),
           json.dumps(problem.canonical(), sort_keys=True))
    if key not in _TABLES:
        _TABLES[key] = compile_tables(domain, problem)
    return _TABLES[key]


@dataclasses.dataclass(frozen=True)
class Model:
    """One model of a cost-table comparison: its IR pair, written document and fresh tables."""
    domain: DomainIR
    problem: ProblemIR
    document: Dict[str, Any]
    tables: Tables

    @classmethod
    def of(cls, domain: DomainIR, problem: ProblemIR,
           document: Optional[Mapping[str, Any]] = None) -> "Model":
        doc = P.written_document(domain, problem) if document is None else dict(document)
        return cls(domain, problem, doc, fresh_tables(domain, problem))


def columns(before: Model, after: Model, policy: Any) -> Dict[str, str]:
    """The seven columns of decision 2's cost table, measured: four digests, the twin (a
    hand-written twin accepted for `before`'s `nominal` digest, checked by `check_bundle` on
    `after`), and the compatibility and validity of `policy`, solved from `before`'s tables."""
    def moved(f: Callable[[Model], str]) -> str:
        return "same" if f(before) == f(after) else "new"
    try:
        B.check_bundle(B.Bundle.of(after.domain, after.problem, after.tables,
                                   document=after.document,
                                   twin_nominal=P.nominal_digest(before.domain, before.problem)))
        twin = "same"
    except B.BundleRefused as refused:
        if refused.member != "twin":
            raise
        twin = "new"
    props = B.policy_properties(policy, after.tables, B.planning_digest(before.tables))
    return {
        "nominal": moved(lambda m: P.nominal_digest(m.domain, m.problem)),
        "structure": moved(lambda m: P.structure_digest(m.document)),
        "support": moved(lambda m: B.support_digest(m.tables)),
        "planning": moved(lambda m: B.planning_digest(m.tables)),
        "twin": twin,
        "compatible": "yes" if props.compatibility.compatible else "no",
        "valid": "yes" if props.validity.valid else "no",
    }


NO_CHANGE_ROW = "no change"
#: A rewrite that keeps the meaning on the instance and changes the observation the reference
#: evaluator gives for some action in some listed state: the rows of `Z` no step reaches (the
#: finding of S3, ADR Amendment 9). Not a row of decision 2's table.
ROW6_UNREACHED_ROW = "row 6, unreached rows"
#: Decision 2's table "What a change costs", copied. None: the table says "same or new" (the
#: entry is reported). "by support" / "by planning": compatible exactly when `support` is the
#: same, valid exactly when `planning` is the same.
COST_TABLE: Dict[str, Tuple[Any, ...]] = {
    "stamp": ("same", "same", "same", "same", "same", "yes", "yes"),
    "refit": ("same", "same", "same", "new", "same", "yes", "no"),
    "reward or discount": ("same", "same", "same", "new", "same", "yes", "no"),
    "hidden prior or observation parameter": ("same", "same", "same", "new", "same", "yes", "no"),
    "meaning changes, lists do not": ("same", "new", "same", "new", "same", "yes", "no"),
    "rewrite keeping the meaning": ("same", "new", "same", "same", "same", "yes", "yes"),
    "lists change": (None, "new", "new", "new", None, "no", "no"),
    "precondition or nominal effect": ("new", "new", None, None, "new", "by support",
                                       "by planning"),
    "nominal label moved": ("new", "new", "same", "same", "new", "yes", "yes"),
}
COST_TABLE[NO_CHANGE_ROW] = ("same",) * 5 + ("yes", "yes")
COLUMNS = ("nominal", "structure", "support", "planning", "twin", "compatible", "valid")


def lists_record(tables: Tables) -> AlphaVectorPolicy:
    """An alpha-vector policy record over `tables`' three lists with one zero vector: what a
    solver's output for these tables lists, without a solve. Compatibility reads the lists
    only (decision 2, property 1); the generated base models have no solved policy."""
    return AlphaVectorPolicy(model={}, states=tables.states, actions=tables.actions,
                             observations=tables.observations,
                             alphas=((0.0,) * len(tables.states),), alpha_actions=(0,),
                             value_b0=0.0, solver={})


def assert_row(case: unittest.TestCase, row: str, found: Dict[str, str], where: str) -> None:
    for column, want in zip(COLUMNS, COST_TABLE[row]):
        if want is None:
            continue
        if want == "by support":
            want = "yes" if found["support"] == "same" else "no"
        elif want == "by planning":
            want = "yes" if found["planning"] == "same" else "no"
        case.assertEqual(found[column], want, f"{where}: row {row!r}, column {column}: {found}")
    # the twin column is the `nominal` column: the hand-written twin is accepted by `nominal`
    case.assertEqual(found["twin"], found["nominal"], f"{where}: {found}")


class Jam:
    """The committed jam model (true model r2), its tables and its solved policy."""
    domain, problem = true_pair("jam")
    values = values_of(domain)
    document = P.written_document(domain, problem)
    before = Model(domain, problem, document, stored_tables("jam"))
    policy = stored_policy("jam")

    @classmethod
    def patched(cls, ops: Sequence[Any]) -> Model:
        res = P.apply(P.open_lineage(cls.document), tuple(ops))
        domain, problem = loaded(res.document(), cls.values)
        return Model.of(domain, problem, res.document())


# ── item 12: the digests ─────────────────────────────────────────────────────────────────────
class TestDigests(unittest.TestCase):

    def test_restated_projections(self) -> None:
        """Each new digest is the sha256 of the projection the brief lists, written here."""
        d, p = Jam.domain, Jam.problem
        decl = {"types": ["agent", "place", "door"],
                "constants": [{"name": n, "type": t} for n, t in (
                    ("A", "agent"), ("B", "agent"), ("handle_left", "place"),
                    ("handle_right", "place"), ("goal", "place"), ("door", "door"))],
                "predicates": [
                    {"name": "at", "param_types": ["agent", "place"], "fluent": True,
                     "observable": True},
                    {"name": "handle", "param_types": ["place"], "fluent": False,
                     "observable": True},
                    {"name": "open", "param_types": ["door"], "fluent": True, "observable": True},
                    {"name": "jammed", "param_types": ["door"], "fluent": True,
                     "observable": False}],
                "channels": [{"name": "status", "symbols": ["none", "ok", "fail"]},
                             {"name": "rattle", "symbols": ["none", "rattle_jam",
                                                            "rattle_free"]}],
                "skills": [{"name": s.name, "parameters": list(s.parameters),
                            "parameter_types": list(s.parameter_types)} for s in d.skills],
                "objects": []}
        self.assertEqual(B.declarations_digest(d, p), C.sha_text(C.json_key(decl)))
        t = Jam.before.tables.to_json()
        self.assertEqual(B.support_digest(Jam.before.tables), C.sha_text(C.json_key(
            {k: t[k] for k in ("states", "actions", "observations")})))
        self.assertEqual(B.planning_digest(Jam.before.tables), C.sha_text(C.json_key(
            {k: v for k, v in t.items() if k not in ("format", "model")})))
        self.assertEqual(sorted(set(t) - set(B.PLANNING_KEYS)), ["format", "model"])
        both = B.digests(d, p, Jam.document, Jam.before.tables)
        self.assertEqual(both.nominal, P.nominal_digest(d, p))
        self.assertEqual(both.structure, P.structure_digest(Jam.document))
        self.assertEqual(sorted(both.to_json()), ["declarations", "nominal", "planning",
                                                  "structure", "support"])

    def _declaration_changes(self) -> Dict[str, Tuple[DomainIR, ProblemIR]]:
        doc = copy_of(Jam.document)
        out = {}
        a = copy_of(doc)
        a["domain"]["predicates"].append({"name": "lamp", "param_types": ["place"],
                                          "fluent": True})
        out["a predicate declared"] = loaded(a, Jam.values)
        b = copy_of(doc)
        b["problem"]["objects"] = [{"name": "spare", "type": "place"}]
        out["a problem object"] = loaded(b, Jam.values)
        c = copy_of(doc)
        c["domain"]["observation_channels"][1]["symbols"].append("rattle_odd")
        out["a channel symbol"] = loaded(c, Jam.values)
        e = copy_of(doc)
        e["domain"]["constants"].append({"name": "hatch", "type": "door"})
        out["a constant"] = loaded(e, Jam.values)
        return out

    def test_an_observable_flag(self) -> None:
        """G0's `brim` made hidden (and dropped from `init`, where a hidden literal may not
        stand): `declarations` and `nominal` move."""
        doc = C.base_document("G0")
        flipped = copy_of(doc)
        for q in flipped["domain"]["predicates"]:
            if q["name"] == "brim":
                q["observable"] = False
        flipped["problem"]["init"] = [x for x in flipped["problem"]["init"]
                                      if x["name"] != "brim"]
        dropped = copy_of(doc)                 # undo row: the `init` change alone
        dropped["problem"]["init"] = flipped["problem"]["init"]
        base, flip, drop = (accept(x, STAMP) for x in (doc, flipped, dropped))
        self.assertNotEqual(B.declarations_digest(*flip), B.declarations_digest(*base))
        self.assertNotEqual(P.nominal_digest(*flip), P.nominal_digest(*base))
        self.assertEqual(B.declarations_digest(*drop), B.declarations_digest(*base))

    def test_what_moves_declarations(self) -> None:
        base = B.declarations_digest(Jam.domain, Jam.problem)
        nominal = P.nominal_digest(Jam.domain, Jam.problem)
        changes = self._declaration_changes()
        self.assertEqual(len(changes), 4)
        for name, (d, p) in changes.items():
            with self.subTest(change=name):
                self.assertNotEqual(B.declarations_digest(d, p), base)
                # every change that moves `declarations` moves `nominal` (on the projections
                # as built: `nominal_digest` holds the declarations)
                self.assertNotEqual(P.nominal_digest(d, p), nominal)

    def test_what_leaves_declarations(self) -> None:
        base = B.declarations_digest(Jam.domain, Jam.problem)
        leave = {
            "a precondition": Jam.patched((P.AddPrecondition("Enter", True,
                                                             pred("at", "agent", "handle_left")),)),
            "an effect": Jam.patched((P.AddEffect("Goto", "arrived", True, pred("open", "door")),)),
            "a case": Jam.patched((P.SetDistribution(
                "CooperateOpen/outcome", "CooperateOpen/outcome#1",
                Bernoulli("shake_success", "opened", "stuck")),)),
            "the nominal label": Jam.patched((P.SetNominalOutcome("CooperateOpen", "stuck"),)),
        }
        for name, m in leave.items():
            with self.subTest(change=name):
                self.assertEqual(B.declarations_digest(m.domain, m.problem), base)
        problem = dataclasses.replace(Jam.problem, discount=Fraction(9, 10),
                                      goal=(pred("at", "A", "goal"),),
                                      init=Jam.problem.init[:1])
        self.assertEqual(B.declarations_digest(Jam.domain, problem), base)
        self.assertEqual(B.declarations_digest(valued(Jam.domain, {}), Jam.problem), base)
        self.assertEqual(B.declarations_digest(_restamped(Jam.domain), Jam.problem), base)
        # undo row: an `init` change moves `nominal` and not `declarations`
        self.assertNotEqual(P.nominal_digest(Jam.domain, problem),
                            P.nominal_digest(Jam.domain, Jam.problem))

    def test_support(self) -> None:
        listed = Jam.patched((P.AddEffect("CooperateOpen", "stuck", True,
                                          pred("at", "agent", "goal")),))
        self.assertNotEqual(B.support_digest(listed.tables), B.support_digest(Jam.before.tables))
        refit = compile_tables(valued(Jam.domain, {**Jam.values, "pull_success": Fraction(4, 5)}),
                               Jam.problem)
        self.assertEqual(B.support_digest(refit), B.support_digest(Jam.before.tables))
        self.assertEqual(B.support_digest(dataclasses.replace(refit, model={"x": "y"})),
                         B.support_digest(Jam.before.tables))

    def test_planning(self) -> None:
        tables = Jam.before.tables
        refit = compile_tables(valued(Jam.domain, {**Jam.values, "pull_success": Fraction(4, 5)}),
                               Jam.problem)
        self.assertNotEqual(B.planning_digest(refit), B.planning_digest(tables))
        # not covered: the `model` block
        self.assertEqual(B.planning_digest(dataclasses.replace(tables, model={"x": "y"})),
                         B.planning_digest(tables))
        # covered: each planning key alone
        for key, change in (("terminals", dict(terminals=tables.terminals[:1])),
                            ("discount", dict(discount=0.5)),
                            ("b0", dict(b0=((0, 1.0),))),
                            ("R", dict(R=(tuple(0.0 for _ in tables.actions),) + tables.R[1:]))):
            with self.subTest(key=key):
                self.assertNotEqual(B.planning_digest(dataclasses.replace(tables, **change)),
                                    B.planning_digest(tables))

    def test_loaded_equals_fresh(self) -> None:
        for key in DIRS:
            d, p = true_pair(key)
            fresh = compile_tables(d, p)
            for tables in (stored_tables(key), Tables.from_json(json.loads(fresh.dumps()))):
                with self.subTest(key=key):
                    self.assertEqual(B.planning_digest(tables), B.planning_digest(fresh))
                    self.assertEqual(B.support_digest(tables), B.support_digest(fresh))


def copy_of(doc: Mapping[str, Any]) -> Dict[str, Any]:
    data: Dict[str, Any] = json.loads(json.dumps(doc))
    return data


def _restamped(domain: DomainIR) -> DomainIR:
    """A stamp-only change: another version label and another provenance source."""
    version = ModelVersion(domain.model_version.revision + 5, "relabelled")
    return dataclasses.replace(domain, model_version=version,
                               provenance=Provenance("elsewhere", version))


# ── item 12: the cost table, one test per row ────────────────────────────────────────────────
class TestCostTableOnJam(unittest.TestCase):
    """Each row on the committed jam model, with its committed policy (solved from the
    committed tables)."""

    def check(self, row: str, after: Model) -> Dict[str, str]:
        found = columns(Jam.before, after, Jam.policy)
        assert_row(self, row, found, "jam")
        _REPORT.setdefault("cost table on jam", {})[row] = found
        return found

    def test_baseline(self) -> None:
        """Undo row: the written document loaded and valued again is the committed model."""
        again = Jam.patched(())
        self.assertEqual(columns(Jam.before, again, Jam.policy),
                         dict(zip(COLUMNS, ("same", "same", "same", "same", "same", "yes",
                                            "yes"))))

    def test_stamp(self) -> None:
        domain = _restamped(Jam.domain)
        document = copy_of(Jam.document)
        document["domain"]["model_version"] = str(domain.model_version)
        document["domain"]["provenance"] = {"source": "elsewhere",
                                            "model_version": str(domain.model_version)}
        after = Model.of(domain, Jam.problem, document)
        self.check("stamp", after)
        # characterization (decision 2, "Gaps of today's code"): today's check refuses it
        with self.assertRaises(PolicyMismatch):
            Jam.policy.check(after.tables)
        Jam.policy.check(Jam.before.tables)

    def test_refit(self) -> None:
        self.check("refit", Model.of(valued(Jam.domain, {**Jam.values,
                                                         "pull_success": Fraction(4, 5)}),
                                     Jam.problem, Jam.document))

    def test_reward_and_discount(self) -> None:
        rewards = dataclasses.replace(Jam.problem.rewards, goal=Fraction(3))
        for problem in (dataclasses.replace(Jam.problem, rewards=rewards),
                        dataclasses.replace(Jam.problem, discount=Fraction(9, 10))):
            with self.subTest(problem=problem.rewards.goal):
                self.check("reward or discount", Model.of(Jam.domain, problem))

    def test_hidden_prior_and_observation_parameter(self) -> None:
        for name, value in (("jam_prior", Fraction(1, 3)), ("rattle_accuracy", Fraction(3, 4))):
            with self.subTest(parameter=name):
                self.check("hidden prior or observation parameter",
                           Model.of(valued(Jam.domain, {**Jam.values, name: value}),
                                    Jam.problem, Jam.document))

    def test_meaning_changes_lists_do_not(self) -> None:
        self.check("meaning changes, lists do not", Jam.patched((P.SetDistribution(
            "CooperateOpen/outcome", "CooperateOpen/outcome#1",
            Bernoulli("shake_success", "opened", "stuck")),)))

    def test_rewrite_keeping_the_meaning(self) -> None:
        self.check("rewrite keeping the meaning", Jam.patched((P.SplitCase(
            "CooperateOpen/outcome", "CooperateOpen/outcome#1", lit("at", "partner", "handle_right"),
            Bernoulli("pull_success", "opened", "stuck")),)))

    def test_rewrite_keeping_the_meaning_on_an_observation_list(self) -> None:
        """The cost table's row "a rewrite that keeps the meaning" does not hold for this case:
        the meaning is kept and `planning` moves, through rows of `Z` that no step reaches. It
        is recorded as a finding of S3 (ADR Amendment 9)."""
        after = Jam.patched((P.SplitCase(
            "CooperateOpen/observation/status", "CooperateOpen/observation/status#0",
            lit("at", "partner", "handle_right", positive=False), Deterministic("none")),))
        found = columns(Jam.before, after, Jam.policy)
        self.assertEqual(found, {"nominal": "same", "structure": "new", "support": "same",
                                 "planning": "new", "twin": "same", "compatible": "yes",
                                 "valid": "no"})
        _REPORT["cost table on jam, row 6 on an observation list"] = found
        # the cause, on the old side: the reference joint is equal on every reachable state and
        # ground action, and the tables differ only in rows of Z that no step reaches
        self.assertTrue(same_meaning(Jam.before, after))
        self.assertFalse(same_observations(Jam.before, after))
        rows = unreached_z_rows(self, compile_tables(Jam.domain, Jam.problem), after.tables)
        self.assertGreater(rows, 0)
        _REPORT["cost table on jam, row 6 on an observation list: differing Z rows"] = rows

    def test_lists_change(self) -> None:
        found = self.check("lists change", Jam.patched((P.AddEffect(
            "CooperateOpen", "stuck", True, pred("at", "agent", "goal")),)))
        self.assertEqual((found["nominal"], found["twin"]), ("same", "same"))   # reported

    def test_precondition_and_nominal_effect(self) -> None:
        cases = {
            "a precondition": (P.AddPrecondition("Enter", True, pred("at", "agent", "handle_left")),),
            "a negative precondition": (P.AddPrecondition("Goto", False, pred("open", "door")),),
            "a nominal effect": (P.AddEffect("Goto", "arrived", True, pred("open", "door")),),
        }
        seen = {}
        for name, ops in cases.items():
            with self.subTest(change=name):
                seen[name] = self.check("precondition or nominal effect", Jam.patched(ops))
        _REPORT["cost table on jam, row 8"] = seen
        # the entries the table leaves open, as measured
        self.assertEqual({k: (v["support"], v["planning"]) for k, v in seen.items()},
                         {"a precondition": ("same", "new"),
                          "a negative precondition": ("new", "new"),
                          "a nominal effect": ("new", "new")})

    def test_nominal_label_moved(self) -> None:
        self.check("nominal label moved", Jam.patched((P.SetNominalOutcome("CooperateOpen",
                                                                           "stuck"),)))


def same_meaning(before: Model, after: Model) -> bool:
    """The test's reading of "the meaning": equal initial support, equal rewards and equal
    `ReferenceModel.step` on every state the before model reaches and every ground action."""
    g0, g1 = Grounding(before.domain, before.problem), Grounding(after.domain, after.problem)
    if g0.actions != g1.actions or before.problem.rewards != after.problem.rewards \
            or before.problem.discount != after.problem.discount:
        return False
    if dict(g0.initial_support()) != dict(g1.initial_support()):
        return False
    r0, r1 = ReferenceModel(g0), ReferenceModel(g1)
    for s in C.reference_closure(before.domain, before.problem):
        for a in g0.actions:
            if r0.step(s, a) != r1.step(s, a) or r0.reward(s, a) != r1.reward(s, a):
                return False
    return True


def same_observations(before: Model, after: Model) -> bool:
    """Whether the reference evaluator gives the same observation (`ReferenceModel.symbols`
    and what is visible) in both models, for every ground action and every listed state (each
    state the before model reaches, taken as the next state)."""
    g0, g1 = Grounding(before.domain, before.problem), Grounding(after.domain, after.problem)
    r0, r1 = ReferenceModel(g0), ReferenceModel(g1)
    for s in C.reference_closure(before.domain, before.problem):
        if r0.visible(s) != r1.visible(s):
            return False
        for a in g0.actions:
            if r0.symbols(a, s) != r1.symbols(a, s):
                return False
    return True


def unreached_z_rows(case: unittest.TestCase, before: Tables, after: Tables) -> int:
    """Assert that two tables differ in nothing but rows of `Z` that no step reaches: equal
    states, actions, `T`, `R`, `b0`, terminals and discount; each (action, next state) row of
    `Z` that differs, compared by observation name, has no entry of `T` with that action and
    that next state and a positive probability. Returns the number of differing rows."""
    case.assertEqual((after.states, after.actions), (before.states, before.actions))
    for key in ("T", "R", "b0", "terminals", "discount"):
        case.assertEqual(getattr(after, key), getattr(before, key), key)
    rows = 0
    for a in range(len(before.actions)):
        for sp in range(len(before.states)):
            old = {before.observations[o]: p for o, p in before.Z[a][sp]}
            new = {after.observations[o]: p for o, p in after.Z[a][sp]}
            if old == new:
                continue
            rows += 1
            reached = [before.states[s] for s in range(len(before.states))
                       if any(j == sp and p > 0 for j, p in before.T[a][s])]
            case.assertEqual(reached, [], (before.actions[a], before.states[sp]))
    return rows


def classify(op: Any, res: Any, before: Model, after: Model) -> str:
    """The row of the cost table a patch result falls under, by the row's condition as the
    test reads it (not by the digests the row predicts). An accepted operation that leaves the
    written document as it was (a move to the same place, the nominal label set to itself) is
    no change, like the empty patch."""
    if res.text == C.json_key(before.document):
        return NO_CHANGE_ROW
    if res.changes_nominal:
        if isinstance(op, P.SetNominalOutcome):
            return "nominal label moved"
        return "precondition or nominal effect"
    if same_meaning(before, after):
        if same_observations(before, after):
            return "rewrite keeping the meaning"
        return ROW6_UNREACHED_ROW
    lists = (before.tables.states, before.tables.actions, before.tables.observations)
    if (after.tables.states, after.tables.actions, after.tables.observations) == lists:
        return "meaning changes, lists do not"
    return "lists change"


_RESULTS: Dict[Tuple[str, str], List[Tuple[Any, Any]]] = {}


def meaning_count(base: str) -> int:
    """The budget row of decision 11, "Meaning on the results of accepted operations"."""
    if C.full_run():
        return 500 if base in C.DOORS else 100
    return 20


def results(base: str, which: str) -> List[Tuple[Any, Any]]:
    """(operation, `Applied`) at the origin of a base model: `meaning` and `meaning-ops`, the
    mixed results of S2a's and S2b's meaning tests (the same seeds and budget), or `nominal`,
    the sampled accepted single operations of the five kinds that can move `nominal`, taken as
    `tests/test_t12_operations.py` takes them (`C.sample_operations`, the same seeds and
    budget)."""
    if (base, which) not in _RESULTS:
        lineage = P.open_lineage(C.base_document(base))
        if which == "meaning":
            out = C.mixed_operations(lineage, base, meaning_count(base), C.sample_budget()[2])
        elif which == "meaning-ops":
            out = C.mixed_operations(lineage, base, meaning_count(base), C.sample_budget()[2],
                                     C.ELEMENT_KINDS, "meaning-ops")
        else:
            out = []
            for kind in NOMINAL_KINDS:
                out += C.sample_operations(lineage, base, kind, *C.sample_budget())[0]
        _RESULTS[(base, which)] = out
    return _RESULTS[(base, which)]


#: The five operation kinds that can move `nominal` (the brief, item 13).
NOMINAL_KINDS = ("add_precondition", "remove_precondition", "add_effect", "remove_effect",
                 "set_nominal_outcome")


class TestCostTableOnResults(unittest.TestCase):
    """The patch rows on the mixed results of S2a's and S2b's meaning tests of every base
    model, each result put under the row its condition names (`classify`). The policy is an
    alpha-vector record over the base model's tables (`lists_record`); a QMDP policy solved
    from the same tables is compatible by states and actions only, and is reported apart."""

    def test_rows(self) -> None:
        counts: Dict[str, Dict[str, int]] = {}
        open_entries: Dict[str, Dict[str, int]] = {}
        qmdp_kept: Dict[str, int] = {}
        unreached = {base: 0 for base in C.bases()}
        unreached_support = {base: 0 for base in C.bases()}
        for base in C.bases():
            domain, problem = C.base_model(base)
            before = Model.of(domain, problem, C.base_document(base))
            policy = lists_record(before.tables)
            qmdp = QmdpPolicy.solve(before.tables)
            counts[base] = {}
            for which in ("meaning", "meaning-ops"):
                for op, res in results(base, which):
                    after = Model.of(*loaded(res.document(), values_of(domain)),
                                     res.document())
                    row = classify(op, res, before, after)
                    found = columns(before, after, policy)
                    with self.subTest(base=base, op=op):
                        if row == ROW6_UNREACHED_ROW:
                            self.assert_unreached(found, before, after)
                            unreached[base] += 1
                            unreached_support[base] += found["support"] == "new"
                        else:
                            assert_row(self, row, found, base)
                        self.assertEqual(found["nominal"] == "new", res.changes_nominal)
                        self.assertEqual(found["structure"] == "new", res.changes_structure)
                        self.assertEqual(
                            B.compatibility(qmdp, after.tables).compatible,
                            (before.tables.states, before.tables.actions)
                            == (after.tables.states, after.tables.actions))
                    counts[base][row] = counts[base].get(row, 0) + 1
                    if row == "lists change" and B.compatibility(qmdp, after.tables).compatible:
                        qmdp_kept[base] = qmdp_kept.get(base, 0) + 1
                    for column, want in zip(COLUMNS, COST_TABLE.get(row, ())):
                        if want is None:
                            key = f"{row}: {column} {found[column]}"
                            open_entries.setdefault(base, {})
                            open_entries[base][key] = open_entries[base].get(key, 0) + 1
        _REPORT["cost table rows on results, per base"] = counts
        _REPORT["cost table entries left open, per base"] = open_entries
        _REPORT["lists change, a QMDP policy still compatible (observations only), per base"] = \
            qmdp_kept
        _REPORT["row 6, unreached rows: results per base"] = unreached
        _REPORT["row 6, unreached rows: of them with support new, per base"] = unreached_support
        if not C.full_run():
            self.assertEqual(unreached, ROW6_UNREACHED)
            self.assertEqual(unreached_support, ROW6_UNREACHED_SUPPORT_NEW)
        # every patch row is met on some base model (measured, not assumed)
        met = {row for c in counts.values() for row in c}
        self.assertEqual(met - {NO_CHANGE_ROW, ROW6_UNREACHED_ROW}, {
            "meaning changes, lists do not", "rewrite keeping the meaning", "lists change",
            "precondition or nominal effect", "nominal label moved"})

    def assert_unreached(self, found: Dict[str, str], before: Model, after: Model) -> None:
        """A result of "row 6, unreached rows": `planning` new and valid no; nothing differs
        but rows of `Z` no step reaches; `support` same, or new with the observation list as the
        only list that differs, and then the alpha-vector policy is not compatible."""
        self.assertEqual((found["nominal"], found["structure"], found["planning"],
                          found["twin"], found["valid"]), ("same", "new", "new", "same", "no"))
        self.assertGreater(unreached_z_rows(self, before.tables, after.tables), 0)
        if found["support"] == "same":
            self.assertEqual(found["compatible"], "yes")
        else:
            self.assertNotEqual(after.tables.observations, before.tables.observations)
            self.assertEqual(found["compatible"], "no")

    def test_row6_with_support_new(self) -> None:
        """Cleanup point 13: one built case of "row 6, unreached rows" with `support` new (the
        review's, on the jam model), through the assertions of the generated class: a case
        added in front of ClearJam's status list whose symbol, `fail`, no step emits (ClearJam
        requires `at(agent, place)`)."""
        op = P.AddCase("ClearJam/observation/status", (lit("at", "agent", "place",
                                                           positive=False),),
                       Deterministic("fail"), 0)
        res = P.apply(P.open_lineage(Jam.document), (op,))
        before = Model.of(Jam.domain, Jam.problem, Jam.document)
        after = Model.of(*loaded(res.document(), Jam.values), res.document())
        self.assertEqual(classify(op, res, before, after), ROW6_UNREACHED_ROW)
        found = columns(before, after, lists_record(before.tables))
        self.assertEqual(found["support"], "new")
        self.assert_unreached(found, before, after)

    def test_value_rows_on_every_base(self) -> None:
        for base in C.bases():
            domain, problem = C.base_model(base)
            before = Model.of(domain, problem, C.base_document(base))
            policy = QmdpPolicy.solve(before.tables)
            with self.subTest(base=base):
                assert_row(self, "stamp", columns(before, Model.of(
                    _restamped(domain), problem, before.document), policy), base)
                first = domain.parameters[0].name
                assert_row(self, "refit", columns(before, Model.of(
                    valued(domain, {**values_of(domain), first: Fraction(2, 3)}), problem,
                    before.document), policy), base)
                # the document given is the pair's own: the base document with its problem
                # part replaced by the changed problem (the domain part untouched)
                halved = dataclasses.replace(problem, discount=Fraction(1, 2))
                assert_row(self, "reward or discount", columns(before, Model.of(
                    domain, halved, {**copy_of(before.document),
                                     "problem": halved.canonical()}), policy), base)


# ── item 12: the check, member by member ─────────────────────────────────────────────────────
def jam_bundle(**changes: Any) -> B.Bundle:
    fields: Dict[str, Any] = dict(
        twin_nominal=TWIN_NOMINAL["jam"],
        policy=B.PolicyMember(Jam.policy, B.planning_digest(Jam.before.tables),
                              _file_sha("jam", "pomdp_policy.json")),
        version=Jam.domain.model_version)
    fields.update(changes)
    domain = fields.pop("domain", Jam.domain)
    tables = fields.pop("tables", Jam.before.tables)
    return B.Bundle.of(domain, Jam.problem, tables, **fields)


class TestCheck(unittest.TestCase):

    def test_consistent(self) -> None:
        report = B.check_bundle(jam_bundle())
        self.assertEqual((report.tables, report.twin, report.policy, report.consistent,
                          report.experiment), (B.CURRENT, B.CURRENT, B.VALID_POLICY, True, None))
        self.assertEqual(report.digests, B.digests(Jam.domain, Jam.problem, Jam.document,
                                                   Jam.before.tables))
        # an experiment named on a consistent bundle changes nothing
        self.assertEqual(B.check_bundle(jam_bundle(), EXPERIMENT), report)
        bare = B.check_bundle(jam_bundle(twin_nominal=None, policy=None))
        self.assertEqual((bare.twin, bare.policy, bare.properties, bare.consistent),
                         (B.ABSENT, B.ABSENT, None, True))

    def refused(self, bundle: B.Bundle, member: str, experiment: Optional[str] = None
                ) -> B.BundleRefused:
        with self.assertRaises(B.BundleRefused) as caught:
            B.check_bundle(bundle, experiment)
        self.assertEqual(caught.exception.member, member)
        self.assertIn(f"stale {member}", str(caught.exception))
        self.assertNotEqual(caught.exception.stated, caught.exception.current)
        return caught.exception

    def test_stale_tables(self) -> None:
        refit = valued(Jam.domain, {**Jam.values, "pull_success": Fraction(4, 5)})
        bundle = jam_bundle(domain=refit)
        e = self.refused(bundle, "tables")
        self.assertEqual((e.stated, e.current), (B.planning_digest(Jam.before.tables),
                                                 B.planning_digest(compile_tables(refit,
                                                                                  Jam.problem))))
        self.refused(bundle, "tables", EXPERIMENT)
        # undo row: the same IR with fresh tables passes the tables rule
        self.refused(jam_bundle(domain=refit, tables=compile_tables(refit, Jam.problem)),
                     "policy")

    def test_stale_twin(self) -> None:
        bundle = jam_bundle(twin_nominal=TWIN_NOMINAL["wedge"])
        e = self.refused(bundle, "twin")
        self.assertEqual((e.stated, e.current), (TWIN_NOMINAL["wedge"], TWIN_NOMINAL["jam"]))
        self.refused(bundle, "twin", EXPERIMENT)

    def test_policy_not_compatible(self) -> None:
        for policy in (stored_policy("wedge"), stored_policy("jam", "mdp_policy.json")):
            bundle = jam_bundle(policy=B.PolicyMember(policy,
                                                      B.planning_digest(Jam.before.tables)))
            with self.subTest(policy=policy.model.get("relaxation", policy.model["domain"])):
                e = self.refused(bundle, "policy")
                self.assertIn("not compatible", e.message)
                self.refused(bundle, "policy", EXPERIMENT)

    def test_cleanup_point_13(self) -> None:
        """Rows a wrong function would pass: an unknown policy type is not compatible and the
        check refuses it as the member `policy`; the refusal of an incompatible policy states
        the policy's lists digest and then the tables' (restated here)."""
        found = B.compatibility(object(), Jam.before.tables)
        self.assertFalse(found.compatible)
        e = self.refused(jam_bundle(policy=B.PolicyMember(object(),  # type: ignore[arg-type]
                                                          B.planning_digest(Jam.before.tables))),
                         "policy")
        self.assertIn("not compatible", e.message)
        wedge = stored_policy("wedge")

        def lists(x: Any) -> str:
            return hashlib.sha256(json.dumps(
                {"states": list(x.states), "actions": list(x.actions),
                 "observations": list(x.observations)},
                sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        e = self.refused(jam_bundle(policy=B.PolicyMember(wedge, B.planning_digest(
            Jam.before.tables))), "policy")
        self.assertEqual((e.stated, e.current), (lists(wedge), lists(Jam.before.tables)))

    def test_policy_not_valid(self) -> None:
        other = B.planning_digest(compile_tables(
            valued(Jam.domain, {**Jam.values, "pull_success": Fraction(4, 5)}), Jam.problem))
        for solved_from in (other, None):
            bundle = jam_bundle(policy=B.PolicyMember(Jam.policy, solved_from))
            with self.subTest(solved_from=solved_from):
                e = self.refused(bundle, "policy")
                self.assertEqual((e.stated, e.current),
                                 (solved_from or B.UNKNOWN, B.planning_digest(Jam.before.tables)))
                for empty in (None, "", "   "):
                    self.refused(bundle, "policy", empty)
                report = B.check_bundle(bundle, EXPERIMENT)
                self.assertEqual((report.policy, report.experiment, report.consistent),
                                 (B.STALE_POLICY, EXPERIMENT, False))
                assert report.properties is not None
                self.assertTrue(report.properties.compatibility.compatible)
                self.assertEqual(report.properties.validity.state,
                                 B.NOT_VALID if solved_from else B.UNKNOWN)
                self.assertFalse(report.properties.quality.known)
                self.assertIsNone(report.properties.quality.value_b0)
        with self.assertRaises(TypeError):
            B.check_bundle(jam_bundle(), 7)  # type: ignore[arg-type]


# ── cleanup point 12: the member `document` (the decision of 2026-12-22, rows a to e) ─────────
#: Per default base model: the results of the three lists (`meaning`, `meaning-ops`,
#: `nominal`) and the origin whose document is not the written form of its own loaded pair
#: (the origins: none; each of the 16 differs by an empty list where the written form has no key).
DOCUMENT_NOT_WRITTEN_FORM = {"jam": 5, "wedge": 5, "G0": 2, "G1": 0, "G2": 2, "G3": 2}


def _written_structure(domain: DomainIR, problem: ProblemIR) -> str:
    return P.structure_digest(P.written_document(domain, problem))


def _empty_value_keys(a: Any, b: Any, path: str = "") -> Optional[List[Tuple[str, str]]]:
    """The keys (path, side) where one side holds an empty list or an empty object and the other
    no key, `side` naming the side that holds it (`document` for `a`, `written form` for `b`),
    when that is the only difference of `a` and `b`; None when they differ otherwise. Other
    values are compared by canonical JSON text (`[true]` is not `[1]`)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[Tuple[str, str]] = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                side, value = ("document", a[k]) if k in a else ("written form", b[k])
                if not (isinstance(value, (list, dict)) and not value):
                    return None
                out.append((f"{path}/{k}", side))
                continue
            sub = _empty_value_keys(a[k], b[k], f"{path}/{k}")
            if sub is None:
                return None
            out += sub
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            sub = _empty_value_keys(x, y, f"{path}/{i}")
            if sub is None:
                return None
            out += sub
        return out
    return [] if C.json_key(a) == C.json_key(b) else None


class TestDocumentMember(unittest.TestCase):

    def refused(self, bundle: B.Bundle, experiment: Optional[str] = None) -> B.BundleRefused:
        with self.assertRaises(B.BundleRefused) as caught:
            B.check_bundle(bundle, experiment)
        self.assertEqual(caught.exception.member, "document")
        return caught.exception

    def test_members(self) -> None:
        self.assertEqual(B.MEMBERS, ("document", "tables", "twin", "policy"))

    def test_a_another_models_document(self) -> None:
        domain, problem = true_pair("wedge")
        bundle = B.Bundle.of(domain, problem, stored_tables("wedge"), document=Jam.document)
        for experiment in (None, EXPERIMENT):
            e = self.refused(bundle, experiment)
            self.assertEqual((e.stated, e.current),
                             (P.structure_digest(Jam.document),
                              _written_structure(domain, problem)))

    def test_b_no_document_given(self) -> None:
        for base in C.bases():
            domain, problem = C.base_model(base)
            with self.subTest(base=base):
                report = B.check_bundle(B.Bundle.of(domain, problem,
                                                    compile_tables(domain, problem)))
                self.assertEqual((report.document, report.consistent), (B.CURRENT, True))

    def test_c_origins_and_results(self) -> None:
        found: Dict[str, int] = {}
        seen: Dict[str, int] = {}
        kinds: Dict[str, int] = {}
        for base in C.bases():
            domain, problem = C.base_model(base)
            values = values_of(domain)
            documents = [P.open_lineage(C.base_document(base)).document()]
            documents += [res.document() for which in ("meaning", "meaning-ops", "nominal")
                          for _, res in results(base, which)]
            found[base] = seen[base] = 0
            checked = set()
            for document in documents:
                pair = loaded(document, values)
                seen[base] += 1
                with self.subTest(base=base, n=seen[base]):
                    text = json.dumps(document, sort_keys=True)
                    if text not in checked:            # equal documents are checked once
                        checked.add(text)
                        report = B.check_bundle(B.Bundle.of(*pair, fresh_tables(*pair),
                                                            document=document))
                        self.assertEqual(report.document, B.CURRENT)
                        self.assertEqual(report.digests.structure,
                                         P.structure_digest(document))
                    written = P.written_document(*pair)
                    if P.structure_digest(written) != P.structure_digest(document):
                        found[base] += 1
                        plain = json.loads(json.dumps(document))
                        keys = _empty_value_keys(plain, written)
                        self.assertTrue(keys, keys)
                        for path, side in keys or ():
                            value: Any = plain if side == "document" else written
                            for part in path.strip("/").split("/"):
                                value = value[int(part)] if isinstance(value, list) else value[part]
                            kind = "list" if isinstance(value, list) else "object"
                            name = f"{path.rsplit('/', 1)[1]} ({kind}, {side})"
                            kinds[name] = kinds.get(name, 0) + 1
        _REPORT["document member: documents checked, per base"] = seen
        _REPORT["document member: not the written form of their pair, per base"] = found
        _REPORT["document member: empty keys one side lacks, by key, kind and side"] = kinds
        if not C.full_run():
            self.assertEqual(found, DOCUMENT_NOT_WRITTEN_FORM)

    def test_the_helper(self) -> None:
        """Rows of the helper of test (c): values equal in Python and different in JSON differ;
        an empty value on either side is named with its side."""
        self.assertIsNone(_empty_value_keys({"pre": [True], "neg": []}, {"pre": [1]}))
        self.assertEqual(_empty_value_keys({"pre": [1], "neg": []}, {"pre": [1]}),
                         [("/neg", "document")])
        self.assertEqual(_empty_value_keys({"pre": [1]}, {"pre": [1], "obs": {}}),
                         [("/obs", "written form")])
        self.assertIsNone(_empty_value_keys({"pre": [1], "neg": [2]}, {"pre": [1]}))
        self.assertEqual(_empty_value_keys({"pre": [1]}, {"pre": [1]}), [])

    def test_checked_first(self) -> None:
        """The member `document` is checked before the tables: the wedge pair with the jam
        tables and the jam document is refused naming `document`, not `tables`."""
        domain, problem = true_pair("wedge")
        self.refused(B.Bundle.of(domain, problem, Jam.before.tables, document=Jam.document))

    def test_f_the_problem(self) -> None:
        """The problem of the document is compared by `problem_digest`: another discount, a
        shortened goal, one init literal removed and another problem name, each alone, on every
        default base model whose problem has the part."""
        done: Dict[str, List[str]] = {}
        for base in C.bases():
            domain, problem = C.base_model(base)
            tables = fresh_tables(domain, problem)
            origin = P.written_document(domain, problem)
            self.assertEqual(B.check_bundle(B.Bundle.of(domain, problem, tables,
                                                        document=origin)).document, B.CURRENT)
            rows: Dict[str, Any] = {
                "discount": lambda q: q.update(
                    discount="1/2" if q["discount"] != "1/2" else "1/3"),
                "name": lambda q: q.update(name=q["name"] + "-other"),
            }
            if len(origin["problem"]["goal"]) > 1:
                rows["goal"] = lambda q: q.update(goal=q["goal"][:-1])
            if origin["problem"].get("init"):
                rows["init"] = lambda q: q.update(init=q["init"][1:])
            done[base] = sorted(rows)
            for part, edit in rows.items():
                document = copy_of(origin)
                edit(document["problem"])
                stated = problem_digest(accept(copy_of(document), STAMP)[1])
                with self.subTest(base=base, part=part):
                    self.assertNotEqual(stated, problem_digest(problem))
                    for experiment in (None, EXPERIMENT):
                        e = self.refused(B.Bundle.of(domain, problem, tables, document=document),
                                         experiment)
                        self.assertEqual((e.stated, e.current), (stated, problem_digest(problem)))
        self.assertIn("goal", done["jam"])
        self.assertIn("init", done["jam"])

    def test_d_a_result_with_the_base_pair(self) -> None:
        for base in C.bases():
            domain, problem = C.base_model(base)
            want = _written_structure(domain, problem)
            tables = compile_tables(domain, problem)
            for op, res in results(base, "meaning"):
                got = _written_structure(*loaded(res.document(), values_of(domain)))
                if got != want:
                    break
            else:
                self.fail(f"{base}: no result changes the written form's structure digest")
            with self.subTest(base=base, op=op):
                e = self.refused(B.Bundle.of(domain, problem, tables, document=res.document()))
                self.assertEqual((e.stated, e.current), (got, want))

    def test_e_a_document_that_does_not_load(self) -> None:
        document = copy_of(Jam.document)
        document["domain"]["skills"][0]["preconditions"].append(
            {"name": "no_such_predicate", "args": []})
        for experiment in (None, EXPERIMENT):
            e = self.refused(jam_bundle(document=document), experiment)
            self.assertEqual((e.stated, e.current),
                             (B.NOT_LOADABLE, _written_structure(Jam.domain, Jam.problem)))
        self.assertTrue(e.message)


# ── item 12: the four properties ─────────────────────────────────────────────────────────────
class TestPolicyProperties(unittest.TestCase):

    def test_refit_keeps_compatibility_and_ends_validity(self) -> None:
        refit = compile_tables(valued(Jam.domain, {**Jam.values, "pull_success": Fraction(4, 5)}),
                               Jam.problem)
        props = B.policy_properties(Jam.policy, refit, B.planning_digest(Jam.before.tables))
        self.assertTrue(props.compatibility.compatible)
        self.assertEqual(props.validity.state, B.NOT_VALID)
        self.assertEqual((props.quality.known, props.quality.value_b0, props.quality.solver),
                         (False, None, ()))
        valid = B.policy_properties(Jam.policy, Jam.before.tables,
                                    B.planning_digest(Jam.before.tables))
        self.assertEqual((valid.validity.state, valid.quality.known, valid.quality.value_b0),
                         (B.VALID, True, 1.362001304173912))
        self.assertEqual(dict(valid.quality.solver)["name"], '"NativeSARSOP"')

    def test_stamp_and_rewrite_keep_validity(self) -> None:
        solved = B.planning_digest(Jam.before.tables)
        stamp = compile_tables(_restamped(Jam.domain), Jam.problem)
        rewrite = Jam.patched((P.SplitCase(
            "CooperateOpen/outcome", "CooperateOpen/outcome#1",
            lit("at", "partner", "handle_right"), Bernoulli("pull_success", "opened", "stuck")),))
        for tables in (stamp, rewrite.tables):
            props = B.policy_properties(Jam.policy, tables, solved)
            self.assertEqual((props.compatibility.compatible, props.validity.state),
                             (True, B.VALID))

    def test_qmdp_is_compatible_by_states_and_actions(self) -> None:
        q = QmdpPolicy.solve(Jam.before.tables)
        relaxed = fully_observable(Jam.before.tables)
        self.assertNotEqual(relaxed.observations, Jam.before.tables.observations)
        self.assertTrue(B.compatibility(q, relaxed).compatible)
        self.assertFalse(B.compatibility(Jam.policy, relaxed).compatible)
        self.assertIn("observations", B.compatibility(Jam.policy, relaxed).reason)
        other = dataclasses.replace(Jam.before.tables, actions=Jam.before.tables.actions[::-1])
        self.assertFalse(B.compatibility(q, other).compatible)
        self.assertEqual(B.compatibility(object(), relaxed).reason, "unknown policy format object")
        props = B.policy_properties(q, Jam.before.tables, B.planning_digest(Jam.before.tables))
        self.assertEqual((props.quality.known, props.quality.solver, props.quality.value_b0),
                         (True, (), None))

    def test_executability(self) -> None:
        tables = Jam.before.tables
        belief = initial_belief(tables)
        found = B.executability(Jam.policy, tables, belief, None)
        self.assertEqual((found.executable, found.action),
                         (True, Jam.policy.best_action(belief, None)))
        without = sorted(set(range(len(tables.actions))) - set(Jam.policy.alpha_actions))
        self.assertTrue(without)
        none = B.executability(Jam.policy, tables, belief, without)
        self.assertEqual((none.executable, none.action), (False, None))
        self.assertIn("no alpha vector", none.reason)
        q = QmdpPolicy.solve(tables)
        self.assertTrue(B.executability(q, tables, belief, [without[0]]).executable)
        self.assertFalse(B.executability(q, tables, belief, []).executable)
        bad = B.executability(stored_policy("wedge"), tables, belief, None)
        self.assertEqual(bad.executable, False)
        self.assertIn("not compatible", bad.reason)

    def test_validity_unknown(self) -> None:
        found = B.validity(Jam.before.tables, None)
        self.assertEqual((found.state, found.valid), (B.UNKNOWN, False))
        self.assertFalse(B.policy_properties(Jam.policy, Jam.before.tables,
                                             None).quality.known)

    def test_the_two_gaps_of_todays_code(self) -> None:
        """Characterization with literals (decision 2, "Gaps of today's code"): a stamp-only
        change keeps validity and `AlphaVectorPolicy.check` refuses it; `QmdpPolicy` records no
        model block."""
        stamp = compile_tables(_restamped(Jam.domain), Jam.problem)
        self.assertEqual(B.validity(stamp, B.planning_digest(Jam.before.tables)).state, "valid")
        self.assertEqual(stamp.model["domain_digest"] == Jam.policy.model["domain_digest"], False)
        with self.assertRaises(PolicyMismatch):
            Jam.policy.check(stamp)
        self.assertEqual([f.name for f in dataclasses.fields(QmdpPolicy)],
                         ["states", "actions", "q"])
        self.assertFalse(hasattr(QmdpPolicy.solve(Jam.before.tables), "model"))


# ── item 12: the committed artifacts ─────────────────────────────────────────────────────────
class TestCommittedArtifacts(unittest.TestCase):
    """Each artifact is read as it was made (`tests/t5_artifacts.py`, `tests/t7_artifacts.py`):
    `tables.json` is the true model compiled, `mdp_tables.json` its fully observable relaxation,
    `untrained_tables.json` the wedge IR with every value removed; each policy was solved from
    the tables file named beside it."""

    def test_true_models(self) -> None:
        for key in DIRS:
            domain, problem = true_pair(key)
            tables = stored_tables(key)
            fresh = compile_tables(domain, problem)
            with self.subTest(key=key):
                self.assertEqual(B.planning_digest(tables), B.planning_digest(fresh))
                self.assertEqual(P.nominal_digest(domain, problem), TWIN_NOMINAL[key])
                bundle = B.Bundle.of(domain, problem, tables, twin_nominal=TWIN_NOMINAL[key],
                                     policy=B.PolicyMember(
                                         stored_policy(key), B.planning_digest(tables),
                                         _file_sha(key, "pomdp_policy.json")),
                                     version=domain.model_version)
                report = B.check_bundle(bundle)
                self.assertEqual((report.policy, report.consistent), (B.VALID_POLICY, True))

    def test_relaxation_of_jam(self) -> None:
        domain, problem = true_pair("jam")
        mdp = stored_tables("jam", "mdp_tables.json")
        self.assertEqual(B.planning_digest(mdp),
                         B.planning_digest(fully_observable(compile_tables(domain, problem))))
        policy = stored_policy("jam", "mdp_policy.json")
        props = B.policy_properties(policy, mdp, B.planning_digest(mdp))
        self.assertEqual((props.compatibility.compatible, props.validity.state), (True, B.VALID))
        # against the POMDP tables: other observations, so not compatible
        self.assertFalse(B.compatibility(policy, stored_tables("jam")).compatible)
        _REPORT["mdp_policy.json against tables.json"] = B.compatibility(
            policy, stored_tables("jam")).reason

    def test_untrained_wedge(self) -> None:
        from tests.fixture_ir_coopgrid_wedge_po import PROBLEM, UNTRAINED
        untrained = stored_tables("wedge", "untrained_tables.json")
        fresh = compile_tables(UNTRAINED, PROBLEM)
        self.assertEqual(B.planning_digest(untrained), B.planning_digest(fresh))
        domain, problem = true_pair("wedge")
        self.assertEqual(B.planning_digest(compile_tables(valued(domain, {}), problem)),
                         B.planning_digest(untrained))
        policy = stored_policy("wedge", "untrained_pomdp_policy.json")
        mine = B.policy_properties(policy, untrained, B.planning_digest(untrained))
        self.assertEqual((mine.compatibility.compatible, mine.validity.state), (True, B.VALID))
        report = B.check_bundle(B.Bundle.of(UNTRAINED, PROBLEM, untrained, policy=B.PolicyMember(
            policy, B.planning_digest(untrained),
            _file_sha("wedge", "untrained_pomdp_policy.json"))))
        self.assertTrue(report.consistent)
        # the untrained policy on the true tables: the same lists, another planning content
        true = B.policy_properties(policy, stored_tables("wedge"), B.planning_digest(untrained))
        self.assertEqual((true.compatibility.compatible, true.validity.state),
                         (True, B.NOT_VALID))
        _REPORT["untrained_pomdp_policy.json on tables.json"] = "compatible, not valid"


# ── item 12: the manifest ────────────────────────────────────────────────────────────────────
#: The manifest of the committed jam bundle (true model r2, `tables.json`, `pomdp_policy.json`
#: solved from it, the hand-written twin), pinned.
JAM_MANIFEST = {
    "format": "maaos-t12-bundle-manifest/1",
    "digests": {
        "declarations": "e4a20a764c2cf081ae100c24ebf7d4e9ad79dfac7ab1b001db54725c997ddf1b",
        "nominal": "3c510a5b7d7164807590cde4eab87fc829a4a71c07886ecbcb8cae69e7d882b1",
        "structure": "71c659767b24bc923a09732212c66177ad1db8663d946ba7a1c4085d06a53070",
        "support": "b65ccc1f1126eac270f2f715166b6478b26b9b01836c76adf9b8cf2e9d24998b",
        "planning": "6ce556234585a3d03388cbd44ecf8b35cd27223f6d2787f07055d3baf5459467",
    },
    "domain_digest": "d84deacd5964f07580de365ffc768644e450068ad6ca103f75a8a29ed77eb3fa",
    "problem_digest": "4e44f376249aac2d442d60e3e1a15d4b526f1ab206af6ca351daa5fbc6bca4bf",
    "version": {"revision": 2, "label": "coopgrid-jam-po"},
    "twin_nominal": "3c510a5b7d7164807590cde4eab87fc829a4a71c07886ecbcb8cae69e7d882b1",
    "policy": {"sha256": "8accd19b46d4281593e7c9008ae13f0d604f79c2593cf47c02551b7029168dfd", "solved_from": "6ce556234585a3d03388cbd44ecf8b35cd27223f6d2787f07055d3baf5459467"},
}


class TestManifest(unittest.TestCase):

    def test_pinned(self) -> None:
        self.assertEqual(B.manifest(jam_bundle()), JAM_MANIFEST)

    def test_round_trip(self) -> None:
        data = json.loads(json.dumps(B.manifest(jam_bundle())))
        B.check_manifest(data, jam_bundle())
        # a manifest is not the bundle of another model, policy or twin
        for name, other in (("digests", jam_bundle(domain=valued(Jam.domain, {}),
                                                   tables=compile_tables(valued(Jam.domain, {}),
                                                                         Jam.problem))),
                            ("policy", jam_bundle(policy=None)),
                            ("twin_nominal", jam_bundle(twin_nominal=None)),
                            ("version", jam_bundle(version=None))):
            with self.subTest(differs=name):
                with self.assertRaises(B.ManifestRefused) as caught:
                    B.check_manifest(data, other)
                self.assertEqual(caught.exception.key, name)

    def test_cleanup_point_13(self) -> None:
        """A manifest with a wrong format tag and another wrong key is refused naming
        `format`; a manifest with an extra key is refused naming that key."""
        data = B.manifest(jam_bundle())
        with self.assertRaises(B.ManifestRefused) as caught:
            B.check_manifest({**data, "format": "maaos-t12-bundle-manifest/2", "version": None},
                             jam_bundle())
        self.assertEqual(caught.exception.key, "format")
        # a wrong key that sorts before `format`: only the format check up front names `format`
        with self.assertRaises(B.ManifestRefused) as caught:
            B.check_manifest({**data, "format": "maaos-t12-bundle-manifest/2", "digests": None},
                             jam_bundle())
        self.assertEqual(caught.exception.key, "format")
        with self.assertRaises(B.ManifestRefused) as caught:
            B.check_manifest({**data, "extra": 1}, jam_bundle())
        self.assertEqual(caught.exception.key, "extra")

    def test_unknown_format(self) -> None:
        data = B.manifest(jam_bundle())
        for tag in ("maaos-t12-bundle-manifest/2", None):
            with self.subTest(tag=tag):
                with self.assertRaises(B.ManifestRefused) as caught:
                    B.check_manifest({**data, "format": tag}, jam_bundle())
                self.assertEqual(caught.exception.key, "format")
                self.assertIn(repr(tag), str(caught.exception))
        missing = dict(data)
        del missing["version"]
        with self.assertRaises(B.ManifestRefused) as caught:
            B.check_manifest(missing, jam_bundle())
        self.assertEqual(caught.exception.key, "version")


# ── item 13: the derived twin against the hand-written twins ────────────────────────────────
def _hand_written(key: str) -> Tuple[Any, Any, Callable[[Any], Any]]:
    """The hand-written twin of a door domain, its encoder and the function from a literal
    state to a world, restated from `TestTheTwinIsTheNominalRelaxation` of
    `tests/test_t5_coopgrid_po.py` and `tests/test_t7_coopgrid_wedge_po.py`."""
    if key == "jam":
        from domains.cooperative_grid_po import types as T
        from domains.cooperative_grid_po.environment import make_environment
        from domains.cooperative_grid_po.model import MODEL
        from domains.cooperative_grid_po.observation import ENCODER
    else:
        from domains.cooperative_grid_wedge_po import types as T  # type: ignore[no-redef]
        from domains.cooperative_grid_wedge_po.environment import (  # type: ignore[no-redef]
            make_environment,
        )
        from domains.cooperative_grid_wedge_po.model import MODEL  # type: ignore[no-redef]
        from domains.cooperative_grid_wedge_po.observation import (  # type: ignore[no-redef]
            ENCODER,
        )
    template = make_environment().reset()
    starts = {a.name: a.cell for a in template.agents}
    goal_cells = template.cells_of(T.GOAL)

    def world(lits: State) -> Any:
        agents, used_goal = [], 0
        for name in ("A", "B"):
            place = next((args[1] for p, args in lits if p == "at" and args[0] == name), T.HALL)
            if place == T.GOAL:
                cell, used_goal = goal_cells[used_goal], used_goal + 1
            elif place == T.HALL:
                cell = starts[name]
            else:
                cell = template.cells_of(place)[0]
            agents.append(T.AgentPose(name, *cell))
        d = template.door
        flags = [("open", ("door",)) in lits, ("jammed", ("door",)) in lits]
        if key == "wedge":
            flags.append(("wedged", ("door",)) in lits)
        return T.State(tuple(agents), T.Door(T.DOOR, d.x, d.y, *flags), template.places)
    return MODEL, ENCODER, world


class TestHandWrittenTwins(unittest.TestCase):

    def test_equal_on_every_state_and_action(self) -> None:
        pairs = {}
        for key in DIRS:
            domain, problem = true_pair(key)
            graph, g = build_graph(domain, problem), Grounding(domain, problem)
            model, encoder, world = _hand_written(key)
            states = C.reference_closure(domain, problem)
            pairs[key] = 0
            for s in states:
                sym = model.project(world(s))
                for a in g.actions:
                    call = encoder.call_of(a.name)
                    with self.subTest(key=key, state=state_text(s), action=a.name):
                        applicable = B.derived_applicable(graph, g, s, a)
                        self.assertEqual(applicable,
                                         isinstance(model.applicable(sym, call), ValidatedCall))
                        if applicable:
                            self.assertEqual(model.apply(sym, call), model.project(
                                world(B.derived_successor(graph, g, s, a))))
                    pairs[key] += 1
        self.assertEqual(pairs, {"jam": 19 * 14, "wedge": 20 * 16})
        _REPORT["item 13: hand-written twin pairs"] = pairs

    def test_undo_a_patched_model_differs(self) -> None:
        """Undo row: the derived twin of a model with one more precondition differs from the
        hand-written twin on some pair, and its `nominal` digest is not the pinned one."""
        after = Jam.patched((P.AddPrecondition("Enter", True, pred("at", "agent",
                                                                   "handle_left")),))
        self.assertNotEqual(P.nominal_digest(after.domain, after.problem), TWIN_NOMINAL["jam"])
        graph, g = build_graph(after.domain, after.problem), Grounding(after.domain,
                                                                       after.problem)
        model, encoder, world = _hand_written("jam")
        differ = sum(B.derived_applicable(graph, g, s, a)
                     != isinstance(model.applicable(model.project(world(s)),
                                                    encoder.call_of(a.name)), ValidatedCall)
                     for s in C.reference_closure(*true_pair("jam")) for a in g.actions)
        self.assertGreater(differ, 0)


# ── item 13: the derived twin against the reference evaluator, on patched models ────────────
def hidden_literals(g: Grounding) -> State:
    return frozenset(lit_ for name, p in g.predicates.items() if not p.observable
                     for lit_ in g.all_groundings(name, ("*",) * len(p.param_types)))


def _nominal_effects(skill: Any) -> Tuple[Any, ...]:
    if skill.outcomes:
        return next(o.effects for o in skill.outcomes if o.label == skill.outcome_label)
    return tuple(skill.effects)


#: Five wrong twins, each restated on the old side; a witness is a pair where one differs from
#: the derived twin.
def _first_listed(g: Grounding, ref: ReferenceModel, s: State, a: GroundAction) -> State:
    skill = g.skill_of(a)
    label = skill.outcomes[0].label if skill.outcomes else skill.outcome_label
    return B.observable_state(g, ref.apply(s, a, label))


def _adds_first(g: Grounding, ref: ReferenceModel, s: State, a: GroundAction) -> State:
    skill, binding = g.skill_of(a), g.binding(a)
    result = set(B.observable_state(g, s))
    effects = _nominal_effects(skill)
    for e in effects:
        if e.positive:
            result.add((str(e.predicate.name), resolve(e.predicate, binding)))
    for e in effects:
        if not e.positive:
            result -= set(g.all_groundings(str(e.predicate.name), resolve(e.predicate, binding)))
    return B.observable_state(g, frozenset(result))


def _case_read(g: Grounding, ref: ReferenceModel, s: State, a: GroundAction) -> State:
    options = ref.outcomes(s, a)
    best = max(p for _, p in options)
    label = next(label for label, p in options if p == best)
    return B.observable_state(g, ref.apply(s, a, label))


def _hidden_kept(g: Grounding, ref: ReferenceModel, s: State, a: GroundAction) -> State:
    return ref.apply(B.observable_state(g, s), a, g.skill_of(a).outcome_label)


def _negative_ignored(g: Grounding, s: State, a: GroundAction) -> bool:
    skill, binding = g.skill_of(a), g.binding(a)
    return all(g.any_holds(s, str(p.name), resolve(p, binding)) for p in skill.preconditions)


WRONG_SUCCESSORS = {"the first listed outcome": _first_listed,
                    "adds before deletes": _adds_first,
                    "an outcome case read": _case_read,
                    "a hidden effect kept": _hidden_kept}


def compare_twin(domain: DomainIR, problem: ProblemIR,
                 witnesses: Optional[Dict[str, int]] = None) -> int:
    """Item 13 on one model: on every reachable state and ground action, the derived
    applicability equals `ReferenceModel.applicable` and the derived successor equals
    `ReferenceModel.apply` with the nominal label projected to the observable literals; the
    answers are the same for the state with and without its hidden literals (and with every
    hidden literal added); an inapplicable action has no successor. Counts the pairs where
    each wrong twin differs into `witnesses`. Returns the number of pairs compared."""
    graph, g = build_graph(domain, problem), Grounding(domain, problem)
    ref = ReferenceModel(g)
    hidden = hidden_literals(g)
    pairs = 0
    for s in C.reference_closure(domain, problem):
        bare, full = s - hidden, s | hidden
        for a in g.actions:
            applicable = B.derived_applicable(graph, g, s, a)
            if applicable != ref.applicable(s, a):
                raise AssertionError(f"applicable differs at {state_text(s)} {a.name}")
            for other in (bare, full):
                if B.derived_applicable(graph, g, other, a) != applicable:
                    raise AssertionError(f"a hidden literal read at {state_text(s)} {a.name}")
            if witnesses is not None and _negative_ignored(g, s, a) != applicable:
                witnesses["a negative precondition ignored"] += 1
            pairs += 1
            if not applicable:
                try:
                    B.derived_successor(graph, g, s, a)
                except B.TwinError:
                    continue
                raise AssertionError(f"a successor of an inapplicable {a.name}")
            found = B.derived_successor(graph, g, s, a)
            want = B.observable_state(g, ref.apply(s, a, g.skill_of(a).outcome_label))
            if found != want:
                raise AssertionError(f"successor differs at {state_text(s)} {a.name}")
            for other in (bare, full):
                if B.derived_successor(graph, g, other, a) != found:
                    raise AssertionError(f"a hidden literal read at {state_text(s)} {a.name}")
            if witnesses is not None:
                for name, wrong in WRONG_SUCCESSORS.items():
                    if wrong(g, ref, s, a) != found:
                        witnesses[name] += 1
    return pairs


WITNESS_NAMES = tuple(WRONG_SUCCESSORS) + ("a negative precondition ignored",)


class TestAgainstTheReference(unittest.TestCase):

    def test_base_models_and_witnesses(self) -> None:
        """On every base model; the witnesses of the five wrong twins, measured per base."""
        table: Dict[str, Dict[str, int]] = {}
        for base in C.bases():
            witnesses = {name: 0 for name in WITNESS_NAMES}
            # cleanup point 14: at least one pair compared on every base model, in either run
            self.assertGreater(compare_twin(*C.base_model(base), witnesses), 0, base)
            table[base] = witnesses
        _REPORT["item 13: witnesses per base model (pairs)"] = table
        told = {name: sorted(b for b in table if table[b][name]) for name in WITNESS_NAMES}
        _REPORT["item 13: base models that tell each wrong twin apart"] = told
        if not C.full_run():
            self.assertEqual(told, WITNESSES)

    def test_patched_models(self) -> None:
        counts: Dict[str, Dict[str, int]] = {}
        told_on: Dict[str, Dict[str, int]] = {}
        for base in C.bases():
            domain, problem = C.base_model(base)
            nominal = P.nominal_digest(domain, problem)
            values = values_of(domain)
            row = {"results": 0, "pairs": 0, "moved nominal": 0}
            witnesses = {name: 0 for name in WITNESS_NAMES}
            done = results(base, "nominal") + results(base, "meaning-ops")
            for op, res in done:
                after_d, after_p = loaded(res.document(), values)
                with self.subTest(base=base, op=op):
                    row["pairs"] += compare_twin(after_d, after_p, witnesses)
                    moved = P.nominal_digest(after_d, after_p) != nominal
                    self.assertEqual(moved, res.changes_nominal)
                    bundle = B.Bundle.of(after_d, after_p, fresh_tables(after_d, after_p),
                                         document=res.document(), twin_nominal=nominal)
                    if moved:
                        with self.assertRaises(B.BundleRefused) as caught:
                            B.check_bundle(bundle)
                        self.assertEqual(caught.exception.member, "twin")
                    else:
                        self.assertEqual(B.check_bundle(bundle).twin, B.CURRENT)
                row["results"] += 1
                row["moved nominal"] += moved
            counts[base] = row
            told_on[base] = witnesses
        _REPORT["item 13: per base model"] = counts
        _REPORT["item 13: witnesses on the patched results (pairs)"] = told_on
        on_results = {name: sorted(b for b in told_on if told_on[b][name])
                      for name in WITNESS_NAMES}
        # undo rows: each wrong twin is told apart from the derived twin, on the base models
        # (`test_base_models_and_witnesses`) or on the patched results
        for name in WITNESS_NAMES:
            self.assertTrue(on_results[name], name)
        if not C.full_run():
            self.assertEqual(on_results, RESULT_WITNESSES)
        for base in C.bases():
            self.assertGreater(counts[base]["moved nominal"], 0, base)
        if not C.full_run():
            self.assertEqual(counts, ITEM13_COUNTS)

    def test_parents_it_supplies(self) -> None:
        """The nodes the twin evaluates have no current node of a hidden predicate among the
        parents it supplies, on every base model; restated from the graph's edges."""
        seen = 0
        for base in C.bases():
            graph = build_graph(*C.base_model(base))
            hidden = {node_id("state", "current", p.name) for p in graph.predicates
                      if not p.observable}
            # cleanup point 14: nor a static node of a hidden predicate
            hidden |= {node_id("state", "static", p.name) for p in graph.predicates
                       if not p.observable}
            for skill in graph.skills:
                supplied = B.derived_parents(graph, skill.name)
                restated = {e.parent for e in graph.parents(node_id(skill.name, "applicable"))}
                for p in graph.predicates:
                    if p.fluent and p.observable:
                        restated |= {e.parent for e in graph.parents(
                            node_id(skill.name, "next", p.name))}
                self.assertEqual(supplied, restated)
                self.assertEqual(supplied & hidden, set())
                seen += 1
        self.assertGreater(seen, 0)

    def test_refusals(self) -> None:
        domain, problem = true_pair("jam")
        graph, g = build_graph(domain, problem), Grounding(domain, problem)
        start = g.init_fluents
        enter = GroundAction("Enter", ("A", "door"))
        self.assertFalse(B.derived_applicable(graph, g, start, enter))
        with self.assertRaises(B.TwinError) as caught:
            B.derived_successor(graph, g, start, enter)
        self.assertIn("not applicable", str(caught.exception))
        other = Grounding(*true_pair("wedge"))
        with self.assertRaises(B.TwinError):
            B.derived_applicable(graph, other, start, enter)
        # cleanup point 13: a graph built without a problem
        for twin in (B.derived_applicable, B.derived_successor):
            with self.assertRaises(B.TwinError):
                twin(build_graph(domain), g, start, enter)
        self.assertEqual(B.observable_state(graph, frozenset({("jammed", ("door",)),
                                                              ("open", ("door",))})),
                         frozenset({("open", ("door",))}))


#: Default run, measured: per base model, the results of "row 6, unreached rows" (a rewrite
#: that keeps the meaning and moves `planning` through rows of `Z` no step reaches; the finding
#: of S3, ADR Amendment 9), and how many of them also move `support`.
ROW6_UNREACHED = {"jam": 1, "wedge": 0, "G0": 1, "G1": 1, "G2": 1, "G3": 0}
ROW6_UNREACHED_SUPPORT_NEW = {"jam": 0, "wedge": 0, "G0": 0, "G1": 0, "G2": 0, "G3": 0}
#: Default run, measured: which base models tell each wrong twin from the derived one.
WITNESSES: Dict[str, List[str]] = {
    "the first listed outcome": ["G1", "G2", "G3"],
    "adds before deletes": ["G0", "G1", "G2", "jam", "wedge"],
    "an outcome case read": ["G0", "G1", "G2", "G3", "jam", "wedge"],
    "a hidden effect kept": [],
    "a negative precondition ignored": ["G0", "G2", "G3", "jam", "wedge"],
}
#: Default run, measured: which base models' patched results tell each wrong twin apart.
RESULT_WITNESSES: Dict[str, List[str]] = {
    "the first listed outcome": ["G0", "G1", "G2", "G3", "jam", "wedge"],
    "adds before deletes": ["G0", "G1", "G2", "G3", "jam", "wedge"],
    "an outcome case read": ["G0", "G1", "G2", "G3", "jam", "wedge"],
    "a hidden effect kept": ["G0", "G3", "wedge"],
    "a negative precondition ignored": ["G0", "G1", "G2", "G3", "jam", "wedge"],
}
#: Default run, measured: per base model the results, the pairs compared and the results that
#: moved `nominal`.
ITEM13_COUNTS: Dict[str, Dict[str, int]] = {
    "jam": {"results": 69, "pairs": 17744, "moved nominal": 47},
    "wedge": {"results": 73, "pairs": 24334, "moved nominal": 51},
    "G0": {"results": 54, "pairs": 2854, "moved nominal": 34},
    "G1": {"results": 54, "pairs": 11832, "moved nominal": 34},
    "G2": {"results": 56, "pairs": 8640, "moved nominal": 40},
    "G3": {"results": 57, "pairs": 7234, "moved nominal": 39},
}


# ── item 15: imports ─────────────────────────────────────────────────────────────────────────
class TestImports(unittest.TestCase):

    def test_bundle_imports(self) -> None:
        tree = ast.parse((ROOT / "pomdp" / "bundle.py").read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module or "")
        self.assertEqual({n.split(".")[0] for n in names}
                         - {"__future__", "dataclasses", "hashlib", "json", "typing", "shared",
                            "pomdp"}, set())
        self.assertEqual({n for n in names if n.startswith("shared")},
                         {"shared.skill_ir", "shared.versioning"})
        self.assertEqual({n for n in names if n.startswith("pomdp")}
                         - {"pomdp.ground", "pomdp.graph", "pomdp.patch", "pomdp.compile",
                            "pomdp.policy", "pomdp.qmdp"}, set())
        self.assertNotIn("pomdp.reference", names)

    def test_exports(self) -> None:
        import pomdp
        for name in EXPORTS:
            self.assertIs(getattr(pomdp, name), getattr(B, name))
            self.assertIn(name, pomdp.__all__)
            self.assertIn(name, B.__all__)


EXPORTS = ("Bundle", "BundleRefused", "BundleReport", "Digests", "ManifestRefused",
           "PolicyMember", "PolicyProperties", "TwinError", "check_bundle", "check_manifest",
           "declarations_digest", "derived_applicable", "derived_successor",
           "observable_state", "planning_digest", "policy_properties", "support_digest")


if __name__ == "__main__":
    unittest.main()
