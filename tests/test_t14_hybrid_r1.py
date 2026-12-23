"""T14, corrections after the independent review: revision 1 of the search (`pomdp.hybrid_r1`) and
of the sharing patch (`tests.t14_eval_r1`). ADR T14, Amendment 6, defects D3 and D4.

Two of the cases are the review's: a wildcard deletion of a skill without a well-typed effect, and a
document that declares no parameter. The scripted answers are those of `tests/test_t14_search.py`.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import itertools
import json
import subprocess
import sys
import unittest
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from shared.skill_ir import Predicate, PredicateName

from pomdp import hybrid as H
from pomdp import hybrid_r1 as H1
from pomdp import patch as P
from pomdp import score as S
from pomdp.candidates import DependencyElement, EffectElement
from tests import t12_corpus as C
from tests import t13_eval as E
from tests import t14_eval as T
from tests import t14_eval_r1 as T1
from tests import t14_runs as R
from tests import test_t14_search as B
from tests.test_t13_learn import evidence_of
from tests.test_t13_score import lit, one, toy, two
from tests.test_t14_integrity import forget, opened
from tests.test_t14_proposals import DOMAIN_WORDS, as_text

Json = Dict[str, Any]
#: What a run of revision 1 has in common with one of the frozen search.
FIELDS = tuple(f.name for f in dataclasses.fields(H.HybridRun))
tearDownModule = forget                                    # `opened` opens the final sets


def shared(run: H.HybridRun) -> Json:
    return {name: getattr(run, name) for name in FIELDS}


def deletion(skill: str, outcome: str) -> Json:
    """The LLM's operation that takes `lit` from every object."""
    return {"op": "add_effect", "skill": skill, "outcome": outcome, "positive": False,
            "literal": lit("lit", "*")}


def with_reset() -> Json:
    """The review's model: `Press` on the items i, j and k, and `Reset` without a parameter. The
    items are objects and no constants, so `Reset` has no well-typed effect."""
    doc = toy([([], one("down"))], [([], one("lo"))])
    doc["problem"]["objects"] = [*doc["domain"]["constants"], {"name": "k", "type": "item"}]
    doc["domain"]["constants"] = []
    doc["domain"]["skills"].append({
        "name": "Reset", "parameters": [], "parameter_types": [], "preconditions": [],
        "effects": [], "outcome_label": "done",
        "observation_cases": {"signal": [{"when": [], "distribution": one("lo")}]}})
    return doc


def all_go_out(document: Json, times: int = 12) -> S.Evidence:
    """Records in which `Press(i)` takes `lit` from two other items at once."""
    before = frozenset({("lit", ("j",)), ("lit", ("k",))})
    step = dataclasses.replace(B.seen(frozenset(), "lo", "i"), pre=before)
    return evidence_of(document, [step] * times)


class TestPrice(unittest.TestCase):
    """Closing-read questions 4 and 5."""

    def runs(self, bench: H.Bench, answer: str, search: Any = H1.search) -> Dict[str, Any]:
        return {arm: search(bench, "x", rule=rule, statistical=statistical, sample=0,
                            writer=B.Writer(B.always(answer)))
                for arm, (rule, statistical) in B.ARMS.items()}

    def test_a_wildcard_deletion_without_a_price_is_refused_where_it_would_be_scored(self) -> None:
        doc = with_reset()
        bench = H.Bench(doc, S.Evidence(S.start_model(doc), []))
        self.assertEqual((bench.start.effects["Reset"], bench.start.atoms["Reset"]), (0, 0))
        answer = as_text([[deletion("Reset", "done")]])
        reading = H.read_answer(answer, bench.lineage)
        self.assertEqual(len(reading.valid), 1)
        element = EffectElement("Reset", "done", False, Predicate(PredicateName("lit"), ("*",)))
        document = reading.valid[0].document
        assert document is not None
        self.assertEqual(H1.unpriced(bench.start, json.loads(document)), (element,))
        found = self.runs(bench, answer)
        for arm in ("LS", "H", "HT"):
            run = found[arm]
            self.assertEqual((run.steps, run.end, run.lineage), ((), H.TESTS_QUIET, bench.lineage))
            self.assertEqual([(x.round, x.position, x.refusal.kind) for x in run.refused],
                             [(1, 0, "undefined-price")])
            self.assertIsInstance(run.refused[0].refusal, H.Refusal)
            self.assertIn("Reset", run.refused[0].refusal.message)
            rule, statistical = B.ARMS[arm]
            with self.assertRaises((ValueError, ZeroDivisionError)):          # the defect is real
                H.search(bench, "x", rule=rule, statistical=statistical, sample=0,
                         writer=B.Writer(B.always(answer)))
        frozen = H.search(bench, "x", rule=H.FIRST_VALID, statistical=False, sample=0,
                          writer=B.Writer(B.always(answer)))
        self.assertEqual(shared(found["L"]), shared(frozen))
        self.assertEqual(found["L"].refused, ())
        self.assertEqual([s.key for s in found["L"].steps], [reading.valid[0].key])
        R.run_facts(bench, "L", found["L"], False)
        with self.assertRaises((ValueError, ZeroDivisionError)):   # it would score the refused one
            R.run_facts(bench, "L", found["L"], True)

    def test_the_next_alternative_of_the_answer_is_applied(self) -> None:
        """What is refused leaves the pool and nothing else: positions and requests stay."""
        doc = with_reset()
        bench = H.Bench(doc, all_go_out(doc))
        answer = as_text([[deletion("Reset", "done")], [deletion("Press", "down")]])
        alone = as_text([[deletion("Press", "down")]])
        for arm, run in self.runs(bench, answer).items():
            if arm == "L":
                self.assertEqual((run.steps[0].alternative, run.refused), ((1, 0), ()))
                continue
            self.assertEqual([(x.round, x.position) for x in run.refused], [(1, 0)])
            self.assertEqual(run.steps[0].alternative, (1, 1))
            self.assertEqual(run.rounds[0].applied, 1)
            self.assertEqual(run.lineage.text, self.runs(bench, alone)[arm].lineage.text)
        other = as_text([[deletion("Press", "down")], [deletion("Reset", "done")]])
        run = self.runs(bench, other)["HT"]
        self.assertEqual([(x.round, x.position) for x in run.refused], [(1, 1)])
        self.assertEqual(run.steps[0].alternative, (1, 0))

    def test_a_wildcard_deletion_with_a_price_is_as_before(self) -> None:
        doc = with_reset()
        bench = H.Bench(doc, all_go_out(doc))
        answer = as_text([[deletion("Press", "down")]])
        document = H.read_answer(answer, bench.lineage).valid[0].document
        assert document is not None
        price = bench.start.effects["Press"]
        self.assertGreater(price, 0)
        self.assertEqual(H1.unpriced(bench.start, json.loads(document)), ())
        score = H1.score_or_refusal(bench, document)
        assert isinstance(score, S.Score)
        self.assertIs(score, bench.score(document))
        self.assertEqual(score.cost, price)
        frozen = self.runs(bench, answer, H.search)
        for arm, run in self.runs(bench, answer).items():
            self.assertEqual(shared(run), shared(frozen[arm]), arm)
            self.assertEqual(run.refused, (), arm)
            self.assertEqual(run.steps[0].alternative, (1, 0), arm)

    def test_a_dependency_without_a_price(self) -> None:
        """No answer reaches it in this grammar; the counts of the start model decide."""
        doc = toy([([], one("down"))], [([], one("lo"))])
        start = S.start_model(doc)
        after = copy.deepcopy(doc)
        after["domain"]["skills"][0]["outcome_cases"].insert(
            0, {"when": [{"literal": lit("lit", "x"), "positive": True}],
                "distribution": one("up")})
        self.assertEqual(H1.unpriced(start, after), ())
        none = dataclasses.replace(start, atoms={"Press": 0})
        found = H1.unpriced(none, after)
        self.assertEqual([type(e) for e in found], [DependencyElement])
        self.assertEqual(H1.unpriced(dataclasses.replace(start, effects={"Press": 0}), after), ())
        self.assertEqual(H1.unpriced(none, doc), ())                  # nothing is added

    def test_a_refusal_has_the_one_new_kind(self) -> None:
        self.assertNotIn(H1.UNDEFINED_PRICE, H.REFUSALS)
        with self.assertRaises(ValueError):
            H1.PriceRefusal(H.NO_CHANGE, None, "")


class TestEqualToTheFrozenSearch(unittest.TestCase):
    """Closing-read question 4."""

    def compare(self, document: Json, evidence: S.Evidence, true: Optional[Json],
                seeds: Sequence[int]) -> List[H1.HybridRunR1]:
        bench = H.Bench(document, evidence)
        first = B.Drawn(evidence, document, true)
        out = []
        for seed, (rule, statistical) in itertools.product(
                seeds, (*B.ARMS.values(), (H.PREFERENCE, False))):
            drawn = copy.copy(first)
            drawn.seed = seed
            one_, other = B.Writer(drawn), B.Writer(drawn)
            options: Json = {"rule": rule, "statistical": statistical, "sample": 7}
            run = H1.search(bench, "x", writer=one_, **options)
            self.assertEqual(shared(run), shared(H.search(bench, "x", writer=other, **options)))
            self.assertEqual([q.key() for q in one_.asked], [q.key() for q in other.asked])
            self.assertEqual(run.refused, ())
            out.append(run)
        alone: Json = {"rule": H.ORDER, "statistical": True, "sample": 7, "writer": None}
        run = H1.search(bench, "x", **alone)
        self.assertEqual(shared(run), shared(H.search(bench, "x", **alone)))
        return [*out, run]

    def test_scripted_answers(self) -> None:
        runs = []
        for index in (7, 1043, 1234):
            runs += self.compare(*B.toy_start(index), None, range(B.SEED, B.SEED + 3))
        base = "G1"
        document = [*B.injections(base).values()][4]
        runs += self.compare(document, B.evidence_on(base, 20), C.base_document(base), (B.SEED,))
        ends = {r.end for r in runs}
        self.assertLessEqual({H.NO_REPAIR, H.TESTS_QUIET, H.ROUNDS_USED, H.NOTHING_BETTER}, ends)
        self.assertLessEqual({("LLM",), ("statistical",), ("statistical", "LLM")},
                             {s.proposers for r in runs for s in r.steps})
        self.assertGreater(sum(len(r.steps) for r in runs), 30)

    def test_no_answer_the_limit_and_refused_options(self) -> None:
        document, evidence = B.toy_start(1043)
        bench = H.Bench(document, evidence)

        class Silent:
            def complete(self, request: Any, sample: int, /) -> str:
                raise H.NoAnswer("x")
        for options in ({"writer": Silent()}, {"writer": None, "limit": 1},
                        {"writer": B.Writer(B.always(B.NO)), "rounds": 1, "factor": 1}):
            given: Json = {"rule": H.ORDER, "statistical": True, "sample": 0, **options}
            self.assertEqual(shared(H1.search(bench, "x", **given)),
                             shared(H.search(bench, "x", **given)))
        for wrong in ({"rule": "best"}, {"rule": H.FIRST_VALID, "statistical": True},
                      {"factor": 2}, {"limit": -1}):
            given = {"rule": H.ORDER, "statistical": False, "writer": None, "sample": 0, **wrong}
            said = []
            for search in (H.search, H1.search):
                with self.assertRaises(ValueError) as e:
                    search(bench, "x", **given)                       # type: ignore[operator]
                said.append(str(e.exception))
            self.assertEqual(*said)

    def test_every_price_of_the_final_sets_is_positive(self) -> None:
        """So on every registered row the two searches are one function."""
        plan, sets, protocol = opened()
        documents = 0
        for name, source in plan.sources:
            for unit in plan.units(name)[:None if source.domain is None else 1]:
                counts = set()
                for i in R.starts_of(source, unit, R.token(source, sets)):
                    x = S.start_model(i.document)
                    counts.add(json.dumps([x.atoms, x.effects], sort_keys=True))
                    documents += 1
                self.assertEqual(len(counts), 1)            # A is a function of the interface
                atoms, effects = json.loads(counts.pop())
                self.assertGreater(min(*atoms.values(), *effects.values()), 0, (name, unit))
        self.assertEqual(documents, sum(map(len, protocol["starts"].values())))


class TestSharingPatch(unittest.TestCase):

    def test_a_document_without_parameters(self) -> None:
        """The review's case, through `read_answer`."""
        doc = toy([([], one("down"))], [([], one("lo"))])
        del doc["domain"]["parameters"], doc["problem"]["hidden_prior"]
        answer = as_text([[{"op": "remove_effect", "skill": "Press", "outcome": "up",
                            "positive": True, "literal": lit("lit", "x")}]])
        valid = H.read_answer(answer, P.open_lineage(doc)).valid
        self.assertEqual(len(valid), 1)
        after = json.loads(valid[0].document or "")
        self.assertNotIn("parameters", doc["domain"])
        self.assertIs(T1.sharing_patch(doc, after), False)
        with self.assertRaises(KeyError):                                     # the defect is real
            T.sharing_patch(doc, after)
        declares = toy([([], two("p", "up", "down"))], [([], one("lo"))])
        self.assertIs(T1.sharing_patch(doc, declares), False)
        doc["domain"]["parameters"] = []
        self.assertIs(T1.sharing_patch(doc, after), False)

    def test_equal_where_the_key_is_there(self) -> None:
        found = []
        for index in (7, 1043, 1234):
            document, _ = B.toy_start(index)
            lineage = P.open_lineage(document)
            for candidate in B.K.candidates(lineage):
                after = json.loads(P.apply(lineage, candidate.operations).text)
                for x, y in ((document, after), (after, document)):
                    found.append(T.sharing_patch(x, y))
                    self.assertIs(T1.sharing_patch(x, y), found[-1])
        self.assertEqual(set(found), {False, True})

    def test_the_facts_of_a_run(self) -> None:
        """`run_of` gives the frozen one's facts, and reads a lineage that declares no parameter."""
        given = R.D.generated_model(0)
        true = dict(given.document)
        lineage = P.open_lineage(true)
        shares = next(x for c in B.K.candidates(lineage) for x in [json.loads(
            P.apply(lineage, c.operations).text)] if T.sharing_patch(true, x))
        self.assertFalse(T.sharing_patch(shares, true))
        truth = E.Truth(true, {p.name: p.effective_value for p in given.domain.parameters})
        episodes = R.D.generated_training(0, 0, 20)
        measure = T.Measure(episodes, E.records_of(true, R.D.generated_test(0, 20)))
        options: Json = {"unit": "G0", "evidence": "G0 seed 0", "size": 20, "arm": "L",
                         "records": frozenset(E.records_of(true, episodes)), "measure": measure,
                         "proposed": [(("LLM",), None)], "rounds": 1, "end": "tests quiet",
                         "quiet_at_end": True}
        start = E.Start("G0:x", E.NEW, None)
        run = T1.run_of(truth, start, [true, shares], **options)
        self.assertEqual(run, T.run_of(truth, start, [true, shares], **options))
        self.assertEqual(run.patches, (T.Patch(("LLM",), None, True),))
        with self.assertRaises(ValueError):
            T1.run_of(truth, start, [true], **options)

        doc = toy([([], one("down"))], [([], one("lo"))])
        del doc["domain"]["parameters"], doc["problem"]["hidden_prior"]
        after = copy.deepcopy(doc)
        after["domain"]["skills"][0]["outcome_cases"][0]["distribution"] = one("up")
        options.update(records=frozenset(), measure=T.Measure([], {}))
        run = T1.run_of(E.Truth(after, {}), start, [doc, after], **options)
        self.assertEqual(run.patches, (T.Patch(("LLM",), None, False),))
        with self.assertRaises(KeyError):
            T.run_of(E.Truth(after, {}), start, [doc, after], **options)


class TestWhoUsesTheFrozenVersions(unittest.TestCase):
    """A later phase goes through revision 1."""

    #: T14's own files, and the module that is built on the frozen one.
    HYBRID = {"pomdp/hybrid_r1.py", "tests/t14_integrity.py", "tests/t14_runs.py",
              "tests/test_t14_eval.py", "tests/test_t14_hybrid_r1.py",
              "tests/test_t14_proposals.py", "tests/test_t14_runs.py",
              "tests/test_t14_search.py"}
    FACTS = {"tests/t14_eval_r1.py", "tests/t14_runs.py", "tests/test_t14_eval.py",
             "tests/test_t14_hybrid_r1.py"}

    @staticmethod
    def uses(source: str, module: str) -> Set[str]:
        """The names a file takes from a module: by `from`, or as an attribute of what it calls the
        module; `""` for the module itself."""
        package, _, last = module.rpartition(".")
        out: Set[str] = set()
        called: Set[str] = set()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                called |= {a.asname or a.name for a in node.names if a.name == module}
            elif isinstance(node, ast.ImportFrom):
                if node.module == module:
                    out |= {"", *(a.name for a in node.names)}
                elif node.module == package:
                    called |= {a.asname or a.name for a in node.names if a.name == last}
        out |= {""} if called else set()
        return out | {n.attr for n in ast.walk(tree)
                      if isinstance(n, ast.Attribute) and ast.unparse(n.value) in called}

    def files(self, word: str) -> List[Tuple[str, str]]:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"], cwd=C.ROOT,
            capture_output=True, text=True, check=True).stdout.split("\n")
        texts = [(f, (C.ROOT / f).read_text(encoding="utf-8")) for f in sorted(set(listed))
                 if f and (C.ROOT / f).is_file()]
        self.assertGreater(len(texts), 100)
        return [(f, text) for f, text in texts if word in text]

    def test_the_search(self) -> None:
        found = {f for f, text in self.files("hybrid") if self.uses(text, "pomdp.hybrid")}
        self.assertEqual(found, self.HYBRID)

    def test_the_facts(self) -> None:
        found = {f for f, text in self.files("t14_eval")
                 if self.uses(text, "tests.t14_eval") & {"sharing_patch", "run_of", "*"}}
        self.assertEqual(found, self.FACTS)
        # `run_facts` scores every alternative and knows no refusal: the module's own, and the test
        # that it raises
        found = {f for f, text in self.files("run_facts")
                 if self.uses(text, "tests.t14_runs") & {"run_facts", "*"}}
        self.assertEqual(found, {"tests/test_t14_hybrid_r1.py"})

    def test_the_reader(self) -> None:
        for source, names in (("from pomdp.hybrid import search as s", {"", "search"}),
                              ("import pomdp.hybrid\npomdp.hybrid.search()", {"", "search"}),
                              ("from pomdp import hybrid as Q\nQ.search", {"", "search"}),
                              ("def f():\n    from pomdp import hybrid", {""}),
                              ("from pomdp import hybrid_r1\nhybrid_r1.search", set())):
            self.assertEqual(self.uses(source, "pomdp.hybrid"), names, source)

    def test_the_module_imports_only_the_standard_library_shared_and_pomdp(self) -> None:
        source = (C.ROOT / "pomdp" / "hybrid_r1.py").read_text(encoding="utf-8")
        roots = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add((node.module or "").split(".")[0])
        self.assertLessEqual(roots, set(sys.stdlib_module_names) | {"shared", "pomdp"})
        self.assertFalse(roots & {"time", "datetime", "random", "os"})
        for word in DOMAIN_WORDS:
            self.assertNotIn(word, source.lower())


if __name__ == "__main__":
    unittest.main()
