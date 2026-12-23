"""T14 S1: the LLM's proposal in `pomdp.hybrid` (ADR T14, decisions 2 and 3; gate item 2).

The answers are generated: valid ones from the candidates of the statistical proposer, written the
way an LLM would write them, and invalid ones by one change of a valid one. The independent sides:
`pomdp.patch.apply` on the candidate for what a single change gives; `edited`, which writes the
result of a longer patch into the document by position; and `same_model`, which compares every valid
alternative with what `apply` gives for the patch as written. Development data only.
"""
from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import os
import random
import re
import subprocess
import sys
import unittest
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple
from unittest import mock

from pomdp import candidates as K
from pomdp import hybrid as H
from pomdp import patch as P
from pomdp import score as S
from pomdp.generation import canonical_key, extract, render
from pomdp.repair import (
    IMPOSSIBLE_STEPS,
    SPLIT,
    TYPED,
    render_evidence,
    repair_messages_of,
    repair_prompt_hash,
)
from tests import t12_corpus as C
from tests import t13_data as D
from tests.t13_eval import compare_families
from tests.t13_injections import removals
from tests.test_t13_candidates import brute_atoms, lists_of, named

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T14_FULL") == "1"         # more repetitions of the generated cases
BASES = ("G0", "G1", "G2", "G3", "jam")
PROMPT_SHA256 = "1c0bd10c64cbea2f4edd6ef1cb51eea3c6ace64be30f76060b32761186503c1f"
#: The words no module of the learner holds (`tests.test_t13_learn.TestImports`).
DOMAIN_WORDS = ("door", "agent", "wedge", "jam", "handle", "shake")
STAMP = P.PatchStamp("v", "a test")


def rng_for(base: str, purpose: str, index: int = 0) -> random.Random:
    return random.Random(C.seed_for(base, f"t14:{purpose}", index))


def commit(lineage: P.Lineage, operations: Tuple[P.Operation, ...]) -> P.Lineage:
    return P.commit(lineage, P.apply(lineage, operations), STAMP)


def lineages(base: str) -> Tuple[P.Lineage, P.Lineage]:
    """The base model, and the same after one committed split with a new parameter, so that a
    live id is a digest and the origin ids behind it stand one position later."""
    first = P.open_lineage(C.base_document(base))
    splits = [c for c in K.candidates(first) if len(c.operations) == 2
              and isinstance(c.operations[1], P.SplitCase)]
    return first, commit(first, rng_for(base, "split").choice(splits).operations)


def alias_of(lineage: P.Lineage, node: str, case: str) -> str:
    return f"{node}#{lineage.ids(node).index(case)}"


def kind_of(c: K.Candidate) -> str:
    """The family of a candidate and what its distribution names."""
    main = next(op for op in c.operations
                if not isinstance(op, (P.AddParameter, P.RemoveParameter)))
    fresh = isinstance(c.operations[0], P.AddParameter)
    gone = isinstance(c.operations[-1], P.RemoveParameter)
    return f"{main.NAME}{' +' if fresh else ''}{' -' if gone else ''}"


def as_written(c: K.Candidate, lineage: P.Lineage, rng: random.Random) -> List[Json]:
    """The operations of a candidate as an LLM would write them: aliases, an own name for the new
    parameter, now and then its two labels exchanged, the default fields mostly left out."""
    declared = {q["name"] for q in lineage.document()["domain"]["parameters"]}
    fresh = next((op.name for op in c.operations if isinstance(op, P.AddParameter)), None)
    own = rng.choice([n for n in ("p_new", "learned_1", "learned_2", "learned_9", "q")
                      if n not in declared])
    exchange = rng.random() < 0.5
    out = []
    for op in c.operations:
        data = P.operation_to_json(op)
        if fresh is not None and data.get("name") == fresh:
            data["name"] = own
        for field in ("case", "keep", "drop"):
            if field in data:
                data[field] = alias_of(lineage, data["node"], data[field])
        b = data.get("distribution", {}).get("bernoulli")
        if b and b["p"] == {"parameter": fresh}:
            b["p"] = {"parameter": own}
            if exchange:
                b["then"], b["else"] = b["else"], b["then"]
        for field in ("at", "drop_keys", "note", "prior"):
            if field in data and rng.random() < 0.8:
                del data[field]
        out.append(data)
    return out


def as_text(patches: Any, rng: Optional[random.Random] = None) -> str:
    """An answer; with a generator sometimes in a code fence with text around it."""
    answer = {"diagnosis": ["One sentence."], "patches": patches}
    if rng is None:
        return json.dumps(answer)
    style = rng.randrange(3)
    if style == 0:
        return "Here it is.\n```json\n" + json.dumps(answer, indent=1) + "\n```\nThat is all."
    return ("The answer: " if style == 1 else "") + json.dumps(answer)


def sampled(lineage: P.Lineage, rng: random.Random, each: int) -> List[K.Candidate]:
    """Up to `each` candidates of every kind that occurs."""
    kinds: Dict[str, List[K.Candidate]] = {}
    for c in K.candidates(lineage):
        kinds.setdefault(kind_of(c), []).append(c)
    return [c for name in sorted(kinds) for c in
            rng.sample(kinds[name], min(each, len(kinds[name])))]


# ── what a patch must give, by hand on the document ─────────────────────────────────────────
def cases_of(doc: Json, node: str) -> List[Json]:
    return next(cases for n, _, _, cases in lists_of(doc) if n == node)


def edited(lineage: P.Lineage, node: str, change: Callable[[List[Json]], None],
           parameters: Tuple[str, ...] = ()) -> str:
    """The lineage's document with the cases of a node changed in place, parameters added, and
    without those that had a use and have none now."""
    doc = lineage.document()
    before = named(doc)
    change(cases_of(doc, node))
    after = named(doc)
    doc["domain"]["parameters"] = [q for q in doc["domain"]["parameters"] if after[q["name"]]
                                   or not before[q["name"]]] + [
        {"name": n, "prior": {"beta": ["1", "1"]}} for n in parameters]
    return canonical_key(doc)


def bernoulli(p: str, then: str, other: str) -> Json:
    return {"bernoulli": {"p": {"parameter": p}, "then": then, "else": other}}


def split(node: str, position: int, atom: Json, distribution: Json) -> Json:
    return {"op": "split_case", "node": node, "case": f"{node}#{position}", "atom": atom,
            "distribution": distribution}


def set_to(node: str, position: int, distribution: Json) -> Json:
    return {"op": "set_distribution", "node": node, "case": f"{node}#{position}",
            "distribution": distribution}


def add(name: str) -> Json:
    return {"op": "add_parameter", "name": name}


def as_t12(op: Json, lineage: P.Lineage) -> P.Operation:
    """The operation as T12 reads it, nothing renamed or moved: its defaults filled in and its
    aliases looked up here."""
    fields = next({f.name for f in dataclasses.fields(cls)} for cls in P.OPERATIONS
                  if cls.NAME == op["op"])
    full = {k: v for k, v in (("at", None), ("note", ""), ("prior", {"beta": ["1", "1"]}),
                              ("drop_keys", [])) if k in fields}
    full.update(op)
    for field in ("case", "keep", "drop"):
        if field in op and not op[field].startswith("new:"):
            node, position = op[field].rsplit("#", 1)
            full[field] = lineage.ids(node)[int(position)]
    return P.operation_from_json(full)


def added(operations: Tuple[P.Operation, ...]) -> FrozenSet[str]:
    return frozenset(op.name for op in operations if isinstance(op, P.AddParameter))


def same_model(one: str, other: str, new_one: FrozenSet[str], new_other: FrozenSet[str],
               any_order: bool = False) -> bool:
    """Whether two documents are written alike, case by case, but for three things: the names of
    the parameters each of them calls new (one to one); the two labels of such a parameter,
    exchanged in all its uses or in none; and the declaration of parameters without a use. With
    `any_order` also but for the order of the atoms of a case and of the effects of a list."""
    def ordered(listed: List[Json]) -> List[Json]:
        return sorted(listed, key=canonical_key) if any_order else listed
    docs = json.loads(one), json.loads(other)
    lists, twins = [[(node, cases) for node, _, _, cases in lists_of(doc)] for doc in docs]
    if [(node, len(cases)) for node, cases in lists] != [(node, len(c)) for node, c in twins]:
        return False
    names: Dict[str, Tuple[str, bool]] = {}
    for (_, cases), (_, others) in zip(lists, twins):
        for a, b in zip(cases, others):
            if ordered(a["when"]) != ordered(b["when"]):
                return False
            x, y = a["distribution"].get("bernoulli"), b["distribution"].get("bernoulli")
            p, q = x and x["p"]["parameter"], y and y["p"]["parameter"]
            if p in new_one and q in new_other:
                labels, turned = (x["then"], x["else"]), (y["else"], y["then"])
                if labels not in (turned, turned[::-1]) \
                        or names.setdefault(p, (q, labels == turned)) != (q, labels == turned):
                    return False
            elif a != {**b, "when": a["when"]} or p in new_one or q in new_other:
                return False
    if len({q for q, _ in names.values()}) != len(names):
        return False
    rest = []
    for doc, new in zip(docs, (new_one, new_other)):
        uses = named(doc)
        used = [q for q in doc["domain"].pop("parameters", []) if uses[q["name"]]]
        for _, _, _, cases in lists_of(doc):
            cases.clear()
        for skill in doc["domain"]["skills"]:
            for part in (skill, *skill.get("outcomes", [])):
                part["effects"] = ordered(part["effects"]) if "effects" in part else None
        rest.append(([q for q in used if q["name"] not in new], doc,
                     {q["name"]: q["prior"] for q in used if q["name"] in new}))
    return rest[0][:2] == rest[1][:2] and all(rest[0][2][p] == rest[1][2][q]
                                              for p, (q, _) in names.items())


def state_of(lineage: P.Lineage) -> str:
    return canonical_key([lineage.text, lineage.head, lineage.live, P.lineage_to_json(lineage)])


class Checks(unittest.TestCase):
    """What holds of every reading."""

    def read(self, text: str, lineage: P.Lineage) -> H.Reading:
        before = state_of(lineage)
        reading = H.read_answer(text, lineage)
        self.assertEqual(state_of(lineage), before)
        self.assertEqual([a.position for a in reading.alternatives],
                         list(range(len(reading.alternatives))))
        for refusal in (reading.refusal, *(a.refusal for a in reading.alternatives)):
            if refusal is not None:
                self.assertIn(refusal.kind, H.REFUSALS)
                self.assertNotEqual(refusal.kind, H.NORMAL_FORM)
                for digest in re.findall("[0-9a-f]{64}", refusal.message):
                    self.assertIn(digest, text)          # only what the answer itself wrote
        for said in (*reading.diagnosis, H.problems_text(reading),
                     H.history_text([H.earlier_round(1, reading, None)])):
            said.encode("utf-8")
        for a in reading.valid:
            assert a.document is not None
            self.meaning(a, extract(text)["patches"][a.position], lineage)
            self.assertEqual(P.apply(lineage, a.operations).text, a.document)
            self.assertLessEqual({type(op) for op in a.operations}, set(H.FAMILIES))
            start = S.start_model(json.loads(a.document))
            self.assertEqual(start.interface, lineage.interface_text)
            self.assertNotEqual(a.document, lineage.text)
            self.one_form(a, lineage)
        return reading

    def meaning(self, a: H.Alternative, patch: List[Json], lineage: P.Lineage) -> None:
        """The document is what `apply` gives for the patch as written, by `same_model`."""
        assert a.document is not None
        written = tuple(as_t12(op, lineage) for op in patch)
        if written == a.operations:              # `read` has applied them
            return
        self.assertTrue(same_model(
            P.apply(lineage, written).text, a.document, added(written), added(a.operations),
            any(getattr(op, "at", None) is not None for op in written)), patch)

    def one_form(self, a: H.Alternative, lineage: P.Lineage) -> None:
        """Amendment 1 on a valid alternative: no position; the removals of parameters last; and
        a parameter without a use only where the current document has the same."""
        assert a.document is not None
        self.assertEqual({getattr(op, "at", None) for op in a.operations}, {None})
        last = [isinstance(op, P.RemoveParameter) for op in a.operations]
        self.assertEqual(last, sorted(last))
        before, after = lineage.document(), json.loads(a.document)
        idle = {q["name"] for q in before["domain"].get("parameters", [])} - set(named(before))
        self.assertLessEqual({q["name"] for q in after["domain"].get("parameters", [])}
                             - set(named(after)), idle)

    def only(self, lineage: P.Lineage, patch: List[Json], rng: Optional[random.Random] = None
             ) -> H.Alternative:
        """The one alternative of an answer, which is valid."""
        reading = self.read(as_text([patch], rng), lineage)
        self.assertEqual((reading.refusal, reading.no_repair), (None, False))
        self.assertEqual(len(reading.alternatives), 1)
        self.assertIsNone(reading.alternatives[0].refusal, patch)
        return reading.alternatives[0]

    def refused(self, lineage: P.Lineage, text: str, kind: str, operation: Optional[int] = None,
                whole: bool = False) -> str:
        """An answer refused as a whole, or in its one alternative; the message."""
        reading = self.read(text, lineage)
        refusal = reading.refusal if whole else reading.alternatives[0].refusal
        assert refusal is not None, text[:500]
        self.assertEqual((refusal.kind, refusal.operation), (kind, operation), text[:500])
        self.assertEqual(len(reading.alternatives), 0 if whole else 1)
        self.assertEqual((reading.no_repair, reading.valid), (False, ()))
        self.assertTrue(H.needs_revision(reading))
        return refusal.message


class TestValidAnswers(Checks):

    def test_a_candidate_as_an_llm_writes_it_reads_as_the_candidate(self) -> None:
        """Byte for byte, with the same operations and the same key, of every kind that occurs,
        before and after a committed patch."""
        seen: collections.Counter = collections.Counter()
        for base in BASES:
            for index, lineage in enumerate(lineages(base)):
                rng = rng_for(base, "valid", index)
                for c in sampled(lineage, rng, 5 if FULL else 2):
                    found = self.only(lineage, as_written(c, lineage, rng), rng)
                    self.assertEqual(found.document, P.apply(lineage, c.operations).text)
                    self.assertEqual((found.operations, found.key), (c.operations, c.key))
                    seen[kind_of(c)] += 1
        self.assertLessEqual({"split_case", "split_case +", "narrow_case", "widen_case",
                              "remove_case", "remove_case -", "set_distribution",
                              "set_distribution +", "set_distribution + -", "add_effect",
                              "remove_effect", "remove_precondition"}, set(seen))

    def test_a_merge_gives_the_document_of_the_removal(self) -> None:
        """The one family the statistical proposer never writes: it gives the merge as its
        removal."""
        merged = 0
        for base in BASES:
            for lineage in lineages(base):
                for c in K.candidates(lineage):
                    if not isinstance(c.operations[0], P.RemoveCase):
                        continue
                    node, case = c.operations[0].node, c.operations[0].case
                    k = lineage.ids(node).index(case)
                    cases = cases_of(lineage.document(), node)
                    if k + 1 == len(cases) or not all(a in cases[k]["when"]
                                                      for a in cases[k + 1]["when"]):
                        continue
                    patch = as_written(c, lineage, rng_for(base, "merge"))
                    patch[0] = {"op": "merge_cases", "node": node, "keep": f"{node}#{k + 1}",
                                "drop": f"{node}#{k}"}
                    self.assertEqual(self.only(lineage, patch).document,
                                     P.apply(lineage, c.operations).text)
                    merged += 1
        self.assertGreater(merged, 10)

    def test_longer_patches_on_a_list_an_earlier_patch_changed(self) -> None:
        """Two to four operations with `new:<k>`, against the document written by hand: the
        aliases are positions in the list as shown, also after the patch has moved the cases."""
        done: collections.Counter = collections.Counter()
        for base in BASES:
            lineage = lineages(base)[1]
            doc, rng = lineage.document(), rng_for(base, "longer")
            fresh = K.new_parameter(P.accept(doc, P.LOAD_STAMP)[0])
            for node, skill, labels, cases in lists_of(doc):
                for k in range(len(cases)):
                    free = [a for a in brute_atoms(doc, skill) if canonical_key(a) not in {
                        canonical_key({q: v for q, v in b.items() if q != "positive"})
                        for b in cases[k]["when"]}]
                    one, two = ({**a, "positive": rng.random() < 0.5} if "literal" in a else a
                                for a in rng.sample(free, 2))
                    x, y = sorted(rng.sample(labels, 2), key=labels.index)

                    def narrow(made: int) -> Json:
                        return {"op": "narrow_case", "node": node, "case": f"new:{made}",
                                "atom": two}

                    def refine(distribution: Json) -> Callable[[List[Json]], None]:
                        return lambda listed: listed.insert(k, {
                            "when": cases[k]["when"] + [one, two], "distribution": distribution})
                    patch = [split(node, k, one, {"deterministic": y}), narrow(0)]
                    self.assertEqual(self.only(lineage, patch, rng).document,
                                     edited(lineage, node, refine({"deterministic": y})))
                    patch = [add("p_own"), split(node, k, one, bernoulli("p_own", y, x)), narrow(1)]
                    self.assertEqual(self.only(lineage, patch, rng).document,
                                     edited(lineage, node, refine(bernoulli(fresh, x, y)), (fresh,)))
                    j = rng.randrange(len(cases))

                    def both(listed: List[Json]) -> None:
                        listed[j]["distribution"] = bernoulli(fresh, x, y)
                        refine(bernoulli(fresh, y, x))(listed)
                    # the first use names the labels against declaration order, the second along it
                    patch = [add("p_own"), set_to(node, j, bernoulli("p_own", y, x)),
                             split(node, k, one, bernoulli("p_own", x, y)), narrow(2)]
                    self.assertEqual(self.only(lineage, patch, rng).document,
                                     edited(lineage, node, both, (fresh,)))
                    done["digest" if re.fullmatch(r"[0-9a-f]{64}\.\d+", lineage.ids(node)[k])
                         else "origin id"] += 1
        self.assertGreater(done["origin id"], 10)
        self.assertGreaterEqual(done["digest"], len(BASES))

    def test_an_alias_is_a_position_also_when_its_text_is_a_live_id(self) -> None:
        """By hand on G0: after a split before case 1 the text `Tweak/outcome#1` is the id of the
        case at position 2, and the alias of the new one."""
        node, taken = "Tweak/outcome", {"deterministic": "took"}
        lineage = P.open_lineage(C.base_document("G0"))
        doc = lineage.document()
        skill = next(s for n, s, _, _ in lists_of(doc) if n == node)
        atom = next({**a, "positive": True} for a in brute_atoms(doc, skill) if "literal" in a
                    and canonical_key(a["literal"]) not in canonical_key(cases_of(doc, node)))
        lineage = commit(lineage, (P.SplitCase(node, f"{node}#1", P.atom_from_json(atom),
                                               P.Bernoulli("kappa", "took", "slid")),))
        self.assertEqual(lineage.ids(node).index(f"{node}#1"), 2)
        for position in (1, 2):
            found = self.only(lineage, [set_to(node, position, taken)])

            def change(listed: List[Json]) -> None:
                listed[position]["distribution"] = taken
            self.assertEqual(found.document, edited(lineage, node, change))
        # and a refusal of `apply` about that case names its position, not its id
        widen = {"op": "widen_case", "node": node, "case": f"{node}#2", "atom": atom}
        self.assertEqual(self.refused(lineage, as_text([[widen]]), "apply:missing_address", 0),
                         f"{node}#2 has no such atom")

    def test_the_names_and_the_labels_of_the_new_parameters(self) -> None:
        """By hand on G0 (labels in declaration order; `kappa` in two outcome cases)."""
        node = "Tweak/outcome"
        lineage = P.open_lineage(C.base_document("G0"))
        x, y = next(labels for n, _, labels, _ in lists_of(lineage.document()) if n == node)

        def give(k: int, p: str, then: str, other: str) -> Json:
            return set_to(node, k, bernoulli(p, then, other))

        def written(patch: List[Json]) -> List[Any]:
            out: List[Any] = []
            for op in self.only(lineage, patch).operations:
                d = getattr(op, "distribution", None)
                out.append((d.p, *d.labels) if d else (op.NAME, op.name))
            return out
        a, b = "learned_1", "learned_2"
        plus, minus = "add_parameter", "remove_parameter"
        kappa = (minus, "kappa")                 # no use of it is left, and nobody removed it
        for name, patch, expected in (
                ("crossed names, one of them reversed",
                 [add(b), add(a), give(0, b, x, y), give(1, a, y, x), give(2, b, y, x)],
                 [(plus, a), (plus, b), (a, x, y), (b, x, y), (a, y, x), kappa]),
                ("a new parameter that loses its use: the one that stays has the first name",
                 [add("p"), add("q"), give(0, "p", y, x), give(0, "q", x, y)],
                 [(plus, b), (plus, a), (b, x, y), (a, x, y), (minus, b)]),
                ("the same, removed by the answer",
                 [add("p"), add("q"), give(0, "p", y, x), give(0, "q", x, y),
                  {"op": minus, "name": "p"}],
                 [(plus, b), (plus, a), (b, x, y), (a, x, y), (minus, b)]),
                ("a name declared again",
                 [add("p"), {"op": minus, "name": "p"}, add("p"), give(0, "p", x, y)],
                 [(plus, b), (plus, a), (a, x, y), (minus, b)]),
                ("a parameter of the model removed and its name declared again",
                 [give(0, "sigma", y, x), give(1, "sigma", y, x), give(2, "sigma", y, x),
                  {"op": minus, "name": "kappa"}, add("kappa"), give(1, "kappa", y, x)],
                 [("sigma", y, x)] * 3 + [(plus, a), (a, x, y), kappa]),
                ("a declared parameter keeps its name and its order",
                 [add("p"), give(0, "p", y, x), give(1, "sigma", y, x)],
                 [(plus, a), (a, x, y), ("sigma", y, x)])):
            with self.subTest(case=name):
                self.assertEqual(written(patch), expected)

    def test_a_parameter_the_hidden_prior_names_has_a_use(self) -> None:
        """By hand on G0, whose hidden prior names `zeta`: a case takes it up and gives it back."""
        node, zeta = "Tweak/outcome", P.Bernoulli("zeta", "took", "slid")
        lineage = P.open_lineage(C.base_document("G0"))
        lineage = commit(lineage, (P.SetDistribution(node, f"{node}#0", zeta),))
        found = self.only(lineage, [set_to(node, 0, {"deterministic": "took"})])
        self.assertEqual([op.NAME for op in found.operations], ["set_distribution"])

    def test_a_written_position_gives_the_bytes_of_the_plain_patch(self) -> None:
        """Amendment 1, item 1: every position `apply` takes, of an atom, an effect and a new
        parameter; one out of range is still refused by `apply`."""
        done: collections.Counter = collections.Counter()
        for base in BASES:
            lineage = lineages(base)[1]
            rng = rng_for(base, "position")
            for c in sampled(lineage, rng, 2):
                patch = [{k: v for k, v in op.items() if k != "at"}
                         for op in as_written(c, lineage, rng)]
                plain = self.only(lineage, patch)
                for i, op in enumerate(patch):
                    if op["op"] not in ("narrow_case", "add_effect", "add_parameter"):
                        continue
                    for at in range(9):
                        text = as_text([[{**o, "at": at} if o is op else o for o in patch]])
                        found = self.read(text, lineage).alternatives[0]
                        if found.refusal is not None:
                            self.assertGreater(at, 0)
                            self.assertEqual((found.refusal.kind, found.refusal.operation),
                                             ("apply:missing_address", i))
                            break
                        self.assertEqual((found.document, found.key), (plain.document, plain.key))
                        done[op["op"], at > 0] += 1
                    else:
                        self.fail("every position was taken")
        self.assertEqual(len(done), 6)
        self.assertGreater(min(done.values()), 5)

    def test_a_forgotten_or_an_early_removal_of_a_parameter(self) -> None:
        """Amendment 1, item 2: the statistical candidate's document and key when its
        `remove_parameter` is left out; and beside a further operation one document and one key
        whether the removal is left out, written as early as `apply` takes it, or written last."""
        done: collections.Counter = collections.Counter()
        for base in BASES:
            for lineage in lineages(base):
                rng = rng_for(base, "removal")
                listed = list(K.candidates(lineage))
                last = [c for c in listed if isinstance(c.operations[-1], P.RemoveParameter)]
                more = [c for c in listed if isinstance(c.operations[0], P.AddEffect)]
                for c in rng.sample(last, min(8 if FULL else 4, len(last))):
                    patch = as_written(c, lineage, rng)
                    self.assertEqual((patch[-1]["op"], len(patch) > 1), ("remove_parameter", True))
                    found = self.only(lineage, patch[:-1])
                    self.assertEqual((found.document, found.key),
                                     (P.apply(lineage, c.operations).text, c.key))
                    other = rng.choice(more)
                    extra = as_written(other, lineage, rng)
                    forms = [self.only(lineage, [*patch[:-1], *extra]),
                             self.only(lineage, [*patch, *extra]),
                             self.only(lineage, [*patch[:-1], *extra, patch[-1]])]
                    self.assertEqual({(f.document, f.key) for f in forms}, {(P.apply(lineage, (
                        *c.operations, *other.operations)).text, canonical_key(
                            [P.operation_to_json(op) for op in (
                                *c.operations[:-1], *other.operations, c.operations[-1])]))})
                    done[kind_of(c)] += 1
        self.assertLessEqual({"set_distribution -", "set_distribution + -", "remove_case -"},
                             set(done))
        self.assertGreater(sum(done.values()), 20)

    def test_a_new_parameter_without_a_use(self) -> None:
        """Beside a new parameter that is used, before it or after it, the document is the
        candidate's; alone, whatever is declared and removed, nothing changes; and so on a document
        without the key `parameters`."""
        for base in BASES:
            lineage = lineages(base)[1]
            rng = rng_for(base, "idle")
            fresh = [c for c in K.candidates(lineage) if isinstance(c.operations[0], P.AddParameter)]
            for c in rng.sample(fresh, 6):
                patch = as_written(c, lineage, rng)
                expected = P.apply(lineage, c.operations).text
                for changed in ([add("p_idle"), *patch], [patch[0], add("p_idle"), *patch[1:]],
                                [*patch, add("p_idle")]):
                    self.assertEqual(self.only(lineage, changed).document, expected)
        doc = C.base_document("G0")
        for skill in doc["domain"]["skills"]:
            for cases in (skill.get("outcome_cases", []),
                          *skill.get("observation_cases", {}).values()):
                for case in cases:
                    b = case["distribution"].get("bernoulli")
                    if b:
                        case["distribution"] = {"deterministic": b["then"]}
        doc["problem"]["hidden_prior"] = []
        del doc["domain"]["parameters"]
        bare = P.open_lineage(doc)
        for lineage in (lineages("G1")[1], bare):
            for patch in ([add("p")], [add("p"), add("q")], [add("learned_2")],
                          [add("p"), {"op": "remove_parameter", "name": "p"}],
                          [add("p"), {"op": "remove_parameter", "name": "p"}, add("p")]):
                self.refused(lineage, as_text([patch]), H.NO_CHANGE)
        self.assertNotIn("parameters", json.loads(bare.text)["domain"])

    def test_an_already_idle_parameter_is_left_alone(self) -> None:
        """Declared and without a use in the current document: a patch elsewhere keeps it, also one
        that uses it for a moment; only its own `remove_parameter` takes it away."""
        doc = C.base_document("G0")
        doc["domain"]["parameters"].append({"name": "idle", "prior": {"beta": ["1", "1"]}})
        lineage = P.open_lineage(doc)
        node = "Tweak/outcome"
        x, y = next(labels for n, _, labels, _ in lists_of(doc) if n == node)

        def declared(patch: List[Json]) -> List[str]:
            document = self.only(lineage, patch).document
            assert document is not None
            return [q["name"] for q in json.loads(document)["domain"]["parameters"]]
        before = [q["name"] for q in doc["domain"]["parameters"]]
        change = set_to(node, 0, bernoulli("sigma", x, y))
        self.assertEqual(declared([change]), before)
        self.assertEqual(declared([set_to(node, 0, bernoulli("idle", x, y)), change]), before)
        self.assertEqual(declared([{"op": "remove_parameter", "name": "idle"}]), before[:-1])
        self.assertEqual(self.only(lineage, [{"op": "remove_parameter", "name": "idle"},
                                             change]).operations[-1], P.RemoveParameter("idle"))

    def test_a_reference_to_a_new_case_behind_a_removal(self) -> None:
        """By hand: `new:<k>` counts the operations as written, also a removal that the one form
        moves behind it. With two splits the uncounted removal would narrow the other one."""
        def atoms(lineage: P.Lineage, node: str) -> List[Json]:
            doc = lineage.document()
            held = canonical_key(cases_of(doc, node))
            skill = next(s for n, s, _, _ in lists_of(doc) if n == node)
            return [{**a, "positive": True} for a in brute_atoms(doc, skill) if "literal" in a
                    and canonical_key(a["literal"]) not in held]

        def narrow(node: str, made: int, atom: Json) -> Json:
            return {"op": "narrow_case", "node": node, "case": f"new:{made}", "atom": atom}

        # (a) on G0: the two cases of `kappa` freed, `kappa` removed, one split or two
        node, took, slid = "Tweak/outcome", {"deterministic": "took"}, {"deterministic": "slid"}
        lineage = P.open_lineage(C.base_document("G0"))
        one, two, three = atoms(lineage, node)[:3]
        start = [set_to(node, 0, took), set_to(node, 2, took),
                 {"op": "remove_parameter", "name": "kappa"}, split(node, 0, one, took)]
        for patch, second in (([*start, narrow(node, 3, three)], False),
                              ([*start, split(node, 2, two, slid), narrow(node, 3, three)], True)):
            def change(cases: List[Json]) -> None:
                cases[0]["distribution"] = cases[2]["distribution"] = took
                if second:
                    cases.insert(2, {"when": [two], "distribution": slid})
                cases.insert(0, {"when": [*cases[0]["when"], one, three], "distribution": took})
            found = self.only(lineage, patch)
            self.assertEqual(found.document, edited(lineage, node, change))
            self.assertEqual([getattr(op, "case", None) for op in found.operations][-2:],
                             ["new:2", None])
        # the check of the meaning sees the reference left as it was, and so does the family
        wrong = [dataclasses.replace(op, case="new:3") if getattr(op, "case", None) == "new:2" else op
                 for op in found.operations]
        raw = P.apply(lineage, tuple(as_t12(op, lineage) for op in patch)).text
        for operations, same in ((found.operations, True), (tuple(wrong), False)):
            text = P.apply(lineage, operations).text
            self.assertEqual(same_model(raw, text, frozenset(), frozenset()), same)
            self.assertEqual(compare_families(json.loads(raw), json.loads(text)).family, same)
        # (b) a case and its parameter removed, a new parameter for the split that replaces it
        for base, node, k in (("G3", "Swap/observation/signal", 1), ("jam", "ClearJam/outcome", 0)):
            lineage = P.open_lineage(C.base_document(base))
            doc = lineage.document()
            fresh = K.new_parameter(P.accept(doc, P.LOAD_STAMP)[0])
            x, y = next(labels for n, _, labels, _ in lists_of(doc) if n == node)[:2]
            last = len(cases_of(doc, node)) - 1
            one, two = [{**a, "positive": True} for a in brute_atoms(
                doc, next(s for n, s, _, _ in lists_of(doc) if n == node)) if "literal" in a][:2]
            gone = cases_of(doc, node)[k]["distribution"]["bernoulli"]["p"]["parameter"]

            def replaced_case(cases: List[Json]) -> None:
                cases.insert(last, {"when": [*cases[last]["when"], one, two],
                                    "distribution": bernoulli(fresh, x, y)})
                del cases[k]
            self.assertEqual(self.only(lineage, [
                {"op": "remove_case", "node": node, "case": f"{node}#{k}"},
                {"op": "remove_parameter", "name": gone}, add("p"),
                split(node, last, one, bernoulli("p", y, x)), narrow(node, 3, two)]).document,
                edited(lineage, node, replaced_case, (fresh,)))

    def test_the_check_of_the_meaning_against_the_families(self) -> None:
        """`same_model`, which `Checks.read` asks of every valid alternative, on a sample: where it
        says one model, the two documents are one family over the reachable states; across two
        patches it says no wherever the families differ. The sample holds patches that use a new
        parameter twice, in either label order, and the linked patches."""
        seen: collections.Counter = collections.Counter()
        for base in ("G0", "G1", "G3", "jam"):
            lineage = P.open_lineage(C.base_document(base))
            rng = rng_for(base, "meaning")
            speaker, patches = Speaker(lineage, rng), []
            for node, _, labels, cases in lists_of(lineage.document()):
                for _ in range(3 if len(cases) > 1 else 0):
                    pairs = [rng.sample(labels, 2) for _ in range(2)]
                    patches.append([add("p_own")] + [set_to(node, k, bernoulli("p_own", x, y))
                                                     for k, (x, y) in enumerate(pairs)])
                    seen["turned" if labels.index(pairs[0][0]) > labels.index(pairs[0][1])
                         else "along"] += 1
            patches += [speaker.linked() for _ in range(25 if FULL else 18)]
            before: Optional[Tuple[str, FrozenSet[str]]] = None
            for patch in patches:
                a = self.read(as_text([patch]), lineage).alternatives[0]
                if a.document is None:
                    continue
                written = tuple(as_t12(op, lineage) for op in patch)
                raw = P.apply(lineage, written).text
                for name, (text, new) in (("itself", (a.document, added(a.operations))),
                                          ("another", before or (lineage.text, frozenset()))):
                    same = same_model(raw, text, added(written), new)
                    family = compare_families(json.loads(raw), json.loads(text)).family
                    self.assertLessEqual(same, family, patch)
                    seen[name, same, family] += 1
                before = a.document, added(a.operations)
        self.assertGreater(min(seen["turned"], seen["along"]), 3)
        self.assertEqual((seen["itself", False, True], seen["itself", False, False]), (0, 0))
        self.assertGreater(min(seen["itself", True, True], seen["another", False, False]), 40)


# ── invalid answers ─────────────────────────────────────────────────────────────────────────
def bases_for(base: str, purpose: str, each: int) -> Tuple[P.Lineage, List[List[Json]]]:
    """The changed lineage of a base and valid patches on it, as an LLM writes them."""
    lineage, rng = lineages(base)[1], rng_for(base, purpose)
    return lineage, [as_written(c, lineage, rng) for c in sampled(lineage, rng, each)]


#: One change of a valid patch: what it does to the operation that has the field, and the kind.
Change = Tuple[str, Callable[[Json], None], str]


def setting(field: str, value: Any) -> Callable[[Json], None]:
    return lambda op: op.update({field: value})


def in_literal(name: Optional[str] = None, args: Optional[List[Any]] = None
               ) -> Callable[[Json], None]:
    def change(op: Json) -> None:
        op["literal"].update({k: v for k, v in (("name", name), ("args", args)) if v is not None})
    return change


def without(field: str) -> Callable[[Json], None]:
    return lambda op: op.pop(field)


CHANGES: Tuple[Change, ...] = (
    *(("op", setting("op", name), H.FAMILY) for name in (
        *(cls.NAME for cls in P.OPERATIONS if cls not in H.FAMILIES), "", "Split_case", "split",
        None, 3, ["split_case"], {})),
    ("op", without("op"), H.FAMILY),
    *(("case", setting("case", x), H.ALIAS) for x in (
        "", "0", "#0", "nosuch#0", "new:", "new:01", "new:-1", "new:0 ", "\ud800")),
    ("case", lambda op: op.update(case=f"{op['node']}#99"), H.ALIAS),
    ("case", lambda op: op.update(case=f"{op['node']}#00"), H.ALIAS),
    ("case", lambda op: op.update(case=op["case"] + " "), H.ALIAS),
    ("case", setting("node", "nosuch/outcome"), H.ALIAS),
    ("case", setting("case", "new:5"), "apply:missing_address"),
    ("case", setting("case", "new:" + "9" * 5000), H.APPLY_ERROR),
    *((field, setting(field, value), H.FORM) for field in (
        "node", "case", "atom", "distribution", "skill", "outcome", "literal", "positive", "name")
      for value in (None, 3, [], {}, [[]])),
    *((field, without(field), H.FORM) for field in (
        "node", "case", "atom", "distribution", "skill", "outcome", "literal", "positive",
        "name")),
    *(("op", setting(field, None), H.FORM) for field in ("because", "Case", "\ud800")),
    ("atom", setting("atom", "wet(x)"), H.FORM),
    *((op, setting("atom", {"literal": {"name": "nosuch", "args": []}, "positive": True}), kind)
      for op, kind in (("split_case", "apply:unknown_name"), ("narrow_case", "apply:unknown_name"),
                       ("widen_case", "apply:missing_address"))),
    *((op, setting("atom", {"equals": ["nosuch", "nosuch"]}), "apply:bad_atom")
      for op in ("split_case", "narrow_case")),
    ("literal", in_literal(name="\ud800"), H.FORM),
    ("literal", in_literal(args=["\ud800"]), "apply:bad_atom"),
    ("add_effect", in_literal(name="nosuch"), "apply:unknown_name"),
    ("add_effect", in_literal(args=["nosuch"] * 9), "apply:bad_atom"),
    ("remove_effect", in_literal(name="nosuch"), "apply:missing_address"),
    ("remove_precondition", in_literal(args=["nosuch"]), "apply:missing_address"),
    ("distribution", setting("distribution", {"deterministic": "nosuch"}), "apply:unknown_name"),
    ("distribution", setting("distribution", {"deterministic": "\udfff"}), H.FORM),
    ("distribution", setting("distribution", bernoulli("nosuch", "a", "b")),
     "apply:unknown_name"),
    ("distribution", setting("distribution", bernoulli("nosuch", "a", "a")), H.FORM),
    ("distribution", setting("distribution", {"bernoulli": {
        "p": {"value": "1e999999999"}, "then": "a", "else": "b"}}), H.FORM),
    ("skill", setting("skill", "nosuch"), "apply:missing_address"),
    ("outcome", setting("outcome", "nosuch"), "apply:unknown_name"),
    ("add_parameter", setting("prior", {"beta": ["1/2", "1/2"]}), H.PRIOR),
    ("add_parameter", setting("prior", {"beta": ["1", "2"]}), H.PRIOR),
    ("add_parameter", setting("prior", {"beta": ["1e999999999", "1"]}), H.FORM),
    ("add_parameter", setting("prior", {"beta": [1, 1]}), H.FORM),
    ("add_parameter", setting("prior", None), H.FORM),
    ("add_parameter", setting("note", "the rate when it is wet"), H.NOTE),
    ("add_parameter", setting("note", 0), H.FORM),
    ("add_parameter", setting("at", True), "apply:missing_address"),
    ("add_parameter", setting("at", 10 ** 4000), "apply:missing_address"),
    ("add_parameter", setting("at", float("nan")), "apply:missing_address"),
)


class TestInvalidAnswers(Checks):

    def test_one_change_of_a_valid_answer_gives_its_kind_of_refusal(self) -> None:
        """Every change of the table on every generated patch it fits, at the operation it is made
        in. The checks of a later kind come after those of an earlier one on every operation, so
        the change is made alone."""
        seen: collections.Counter = collections.Counter()
        for base in BASES:
            lineage, patches = bases_for(base, "invalid", 2 if FULL else 1)
            for patch in patches:
                for index, (field, change, kind) in enumerate(CHANGES):
                    at = next((i for i, op in enumerate(patch) if field in op
                               or field == op["op"]), None)
                    if at is None:
                        continue
                    changed = copy.deepcopy(patch)
                    change(changed[at])
                    whole = kind == H.APPLY_ERROR        # `apply` does not say which operation
                    message = self.refused(lineage, as_text([changed]), kind,
                                           None if whole else at)
                    self.assertTrue(message)
                    seen[index] += 1
        self.assertEqual(set(seen), set(range(len(CHANGES))))
        self.assertGreater(sum(seen.values()), 2000)

    def test_the_answer_as_a_whole(self) -> None:
        for base in BASES:
            lineage, patches = bases_for(base, "whole", 1)
            a, b, c = patches[:3]
            for text, kind in (
                    ("", H.NO_OBJECT), ("I propose no change.", H.NO_OBJECT), ("[]", H.NO_OBJECT),
                    ("null", H.NO_OBJECT), ("3", H.NO_OBJECT), ('"patches"', H.NO_OBJECT),
                    ("}{", H.NO_OBJECT), ("\ud800", H.NO_OBJECT), ('{"patches": [', H.NO_OBJECT),
                    (as_text([a])[:-1], H.NO_OBJECT), (as_text([a]) + as_text([b]), H.NO_OBJECT),
                    ('{"patches": ' + "[" * 200000, H.NO_OBJECT),
                    ('{"patches": ' + "[" * 200000 + "]" * 200000 + "}", H.NO_OBJECT),
                    ('{"patches": ' + "9" * 5000 + "}", H.NO_OBJECT),
                    ("{}", H.SHAPE), ('{"patch": []}', H.SHAPE), ('{"patches": null}', H.SHAPE),
                    ('{"patches": {}}', H.SHAPE), ('{"patches": "none"}', H.SHAPE),
                    (as_text(a), H.SHAPE), (as_text(a * 5), H.SHAPE), (as_text([a, None]), H.SHAPE),
                    (as_text([a, b, c, a]), H.TOO_MANY_ALTERNATIVES),
                    (as_text([[]] * 4), H.TOO_MANY_ALTERNATIVES)):
                self.refused(lineage, text, kind, whole=True)
            for patch, kind, at in (
                    ([], H.OPERATION_COUNT, None), ([a[0]] * 7, H.OPERATION_COUNT, None),
                    ([None], H.SHAPE, 0), ([a[0], "split_case"], H.SHAPE, 1),
                    ([a[0], a], H.SHAPE, 1)):
                self.refused(lineage, as_text([patch]), kind, at)
            deep = as_text([[split("@", 0, {}, {})]]).replace('"atom": {}', '"atom": '
                                                              + "[" * 5000 + "]" * 5000)
            self.refused(lineage, deep, H.FORM, 0)

    def test_an_operation_apply_would_accept_is_refused_by_its_family(self) -> None:
        """By hand: `apply` takes each of these on G0, and a proposal may not hold it."""
        lineage = P.open_lineage(C.base_document("G0"))
        doc = lineage.document()
        skill = doc["domain"]["skills"][1]
        body = {k: v for k, v in skill.items() if k in P.WRITTEN_FIELDS}
        node, cases = f"{skill['name']}/observation/chime", skill["observation_cases"]["chime"]
        literal = next(a["literal"] for a in brute_atoms(doc, skill) if "literal" in a
                       and a["literal"] not in skill["preconditions"]
                       and all(p.get("observable", True) for p in doc["domain"]["predicates"]
                               if p["name"] == a["literal"]["name"]))
        for op in ({"op": "replace_skill", "skill": skill["name"], "body": body},
                   {"op": "add_precondition", "skill": skill["name"], "positive": True,
                    "literal": literal, "at": None},
                   {"op": "set_hidden_prior", "hidden_prior": doc["problem"]["hidden_prior"]},
                   {"op": "add_case", "node": node, "atoms": cases[0]["when"],
                    "distribution": cases[0]["distribution"], "at": 0}):
            P.apply(lineage, (P.operation_from_json(op),))
            self.refused(lineage, as_text([[op]]), H.FAMILY, 0)

    def test_a_stale_alias_and_a_lineage_id(self) -> None:
        """The aliases of a list a patch made shorter, and the ids themselves."""
        checked = 0
        for base in BASES:
            lineage = P.open_lineage(C.base_document(base))
            removal = next(c for c in K.candidates(lineage)
                           if isinstance(c.operations[0], P.RemoveCase))
            node = removal.node
            assert node is not None
            last = len(lineage.ids(node)) - 1
            distribution = cases_of(lineage.document(), node)[last]["distribution"]
            for kept, text in ((commit(lineage, removal.operations), f"{node}#{last}"),
                               *((lineages(base)[1], case) for _, ids in lineages(base)[1].live
                                 for case in ids if "/" not in case)):
                at = node if "/" in text else next(n for n, ids in kept.live if text in ids)
                self.refused(kept, as_text([[{"op": "set_distribution", "node": at, "case": text,
                                              "distribution": distribution}]]), H.ALIAS, 0)
                checked += 1
        self.assertEqual(checked, 2 * len(BASES))

    def test_no_change_and_a_repetition(self) -> None:
        for base in BASES:
            lineage, patches = bases_for(base, "same", 2 if FULL else 1)
            for node, _, _, cases in lists_of(lineage.document()):
                same = set_to(node, 0, cases[0]["distribution"])
                self.refused(lineage, as_text([[same]]), H.NO_CHANGE)
            for patch in patches:
                reading = self.read(as_text([patch, [same], patch]), lineage)
                self.assertEqual([a.refusal and a.refusal.kind for a in reading.alternatives],
                                 [None, H.NO_CHANGE, H.REPEATED])
                self.assertTrue(reading.alternatives[2].operations)
                self.assertFalse(H.needs_revision(reading))

    def test_a_result_outside_the_grammar_or_the_interface(self) -> None:
        """`apply` lets neither through; the two checks behind it are typed all the same."""
        lineage, patches = bases_for("G1", "grammar", 1)
        start = S.start_model(lineage.document())
        with mock.patch.object(H, "start_model", side_effect=S.GrammarRefused(["a rule"])):
            self.refused(lineage, as_text([patches[0]]), H.GRAMMAR)
        other = mock.Mock(interface=start.interface + " ")
        with mock.patch.object(H, "start_model", return_value=other):
            self.refused(lineage, as_text([patches[0]]), H.INTERFACE)

    def test_the_valid_alternatives_stand_and_the_revision(self) -> None:
        for base in BASES:
            lineage, patches = bases_for(base, "revision", 1)
            bad: List[Json] = [dict(patches[0][0], op="replace_skill")]
            for order in ([patches[0], bad, []], [bad, patches[0], []], [[], bad, patches[0]]):
                reading = self.read(as_text(order), lineage)
                self.assertEqual([a.position for a in reading.valid], [order.index(patches[0])])
                self.assertFalse(H.needs_revision(reading))
            reading = self.read(as_text([bad, [], bad]), lineage)
            self.assertEqual((reading.valid, H.needs_revision(reading)), ((), True))
            reading = self.read(as_text([]), lineage)
            self.assertEqual((reading.no_repair, reading.refusal, reading.alternatives,
                              H.needs_revision(reading)), (True, None, (), False))

    def test_a_malformed_diagnosis_refuses_nothing(self) -> None:
        lineage = P.open_lineage(C.base_document("G1"))
        for diagnosis, expected in ((["a", "b"], ("a", "b")), ([], ()), ("a", ()), (None, ()),
                                    (["a", 3], ()), ({"a": 1}, ())):
            reading = self.read(json.dumps({"diagnosis": diagnosis, "patches": []}), lineage)
            self.assertEqual((reading.diagnosis, reading.no_repair), (expected, True))
        self.assertEqual(self.read('{"patches": []}', lineage).diagnosis, ())


# ── any answer ──────────────────────────────────────────────────────────────────────────────
def random_json(rng: random.Random, depth: int = 0) -> Any:
    """A JSON value: scalars, texts of every kind, small lists and objects."""
    kind = rng.randrange(9 if depth < 3 else 7)
    if kind < 2:
        return rng.choice([None, True, False, 0, 1, -1, 10 ** 30, 0.5, float("inf")])
    if kind < 7:
        return rng.choice(["", " ", "*", "new:0", "new:1", "new:7", "op", "\ud800", "\U0001f600",
                           "\x00", "x" * 5000, "learned_1", "kappa", "Tweak", "1", "1/0", "1e5",
                           "split_case", "add_parameter", "Tweak/outcome", "Tweak/outcome#0"])
    if kind == 7:
        return [random_json(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {rng.choice(["op", "node", "case", "name", "args", "literal", "positive", "p", "",
                        "deterministic", "bernoulli", "equals"]): random_json(rng, depth + 1)
            for _ in range(rng.randrange(4))}


def places(value: Any, path: Tuple[Any, ...] = ()) -> List[Tuple[Any, ...]]:
    """The paths of a JSON value, itself included."""
    inner = (value.items() if isinstance(value, dict) else enumerate(value)
             if isinstance(value, list) else ())
    return [path] + [q for k, v in inner for q in places(v, (*path, k))]


def replaced(value: Any, path: Tuple[Any, ...], new: Any) -> Any:
    if not path:
        return new
    out = copy.copy(value)
    out[path[0]] = replaced(value[path[0]], path[1:], new)
    return out


class Speaker:
    """Patches of known names put together at random: most are refused by `apply`, for every
    reason it has, and some are long and valid."""

    def __init__(self, lineage: P.Lineage, rng: random.Random) -> None:
        doc, self.rng = lineage.document(), rng
        self.lists = lists_of(doc)
        self.skills = doc["domain"]["skills"]
        self.atoms = {s["name"]: brute_atoms(doc, s) for s in self.skills}
        self.parameters = [q["name"] for q in doc["domain"]["parameters"]] + [
            "learned_1", "learned_2", "learned_3", "p_new"]
        prior = {h["p"]["parameter"] for h in doc["problem"].get("hidden_prior", [])}
        #: The parameters that at most two cases name, and nothing else, with these cases.
        self.removable: List[Tuple[str, List[Tuple[str, int, Tuple[str, ...]]]]] = []
        for q in doc["domain"]["parameters"]:
            uses = [(node, k, labels) for node, _, labels, cases in self.lists
                    for k, c in enumerate(cases)
                    if c["distribution"].get("bernoulli", {}).get("p") == {"parameter": q["name"]}]
            if q["name"] not in prior and len(uses) <= 2:
                self.removable.append((q["name"], uses))

    def patch(self) -> List[Json]:
        out = [add(self.rng.choice(self.parameters[-4:]))] if self.rng.random() < 0.6 else []
        out += [self.operation(len(out) + k) for k in range(self.rng.randint(1, 4))]
        for op in out:
            if op["op"] in ("add_parameter", "add_effect", "narrow_case") \
                    and self.rng.random() < 0.2:
                op["at"] = self.rng.randrange(3)
        return out

    def linked(self) -> List[Json]:
        """One or two splits with later operations on the cases they make (now and then on one of
        the two only), beside a parameter that is removed and now and then declared again. The
        order is random but for what an operation needs before it, so that the removal stands in
        any position; in half of the patches the operations on the parameter come first."""
        rng = self.rng
        steps: List[Tuple[Json, Tuple[int, ...]]] = []       # an operation, the steps it needs

        def step(op: Json, *needs: int) -> int:
            steps.append((op, needs))
            return len(steps) - 1
        if rng.random() < 0.6:
            name, uses = rng.choice(self.removable)
            free = [step(set_to(node, k, {"deterministic": rng.choice(labels)}))
                    for node, k, labels in uses]
        else:
            name, free = "p_own", [step(add("p_own"))]
        gone = step({"op": "remove_parameter", "name": name}, *free)
        again = step(add(name), gone) if rng.random() < 0.5 else None
        node, skill, labels, cases = rng.choice(self.lists)
        about, both = len(steps), rng.random() < 0.5
        room = H.MAX_OPERATIONS - about
        splits = 2 if room >= (4 if both else 3) and rng.random() < 0.8 else 1
        for number in range(splits):
            k = rng.randrange(len(cases))
            one, two = ({**a, "positive": rng.random() < 0.6} if "literal" in a else a
                        for a in rng.sample(self.atoms[skill["name"]], 2))
            x, y = rng.sample(labels, 2)
            fresh = again is not None and rng.random() < 0.7
            # a number for a case is the step that makes it, until the order is known
            made = step(split(node, k, one, bernoulli(name, x, y) if fresh else
                              {"deterministic": x}), *([again] if fresh else []))
            if splits == 2 and number == 0 and not both:
                continue
            on = {"node": node, "case": made}
            op = rng.choice([
                {"op": "narrow_case", **on, "atom": two}, {"op": "widen_case", **on, "atom": one},
                {"op": "set_distribution", **on, "distribution": {"deterministic": y}},
                {"op": "merge_cases", "node": node, "keep": f"{node}#{k}", "drop": made},
                {"op": "remove_case", **on}, {**split(node, 0, two, {"deterministic": y}), **on}])
            last = step(op, made)
            if op["op"] == "split_case" and splits == 1 and len(steps) < H.MAX_OPERATIONS:
                step({"op": "merge_cases", "node": node, "keep": made, "drop": last}, last)
        order: List[int] = list(range(about)) if rng.random() < 0.5 else []
        while len(order) < len(steps):
            order.append(rng.choice([s for s, (_, needs) in enumerate(steps)
                                     if s not in order and set(needs) <= set(order)]))
        return [{key: f"new:{order.index(v)}" if key in ("case", "keep", "drop")
                 and isinstance(v, int) else v for key, v in steps[s][0].items()} for s in order]

    def operation(self, position: int) -> Json:
        rng = self.rng
        cls = rng.choice([*H.FAMILIES, P.SplitCase, P.SetDistribution, P.SetDistribution])
        if cls in (P.AddParameter, P.RemoveParameter):
            return {"op": cls.NAME, "name": rng.choice(self.parameters)}
        if cls in (P.AddEffect, P.RemoveEffect, P.RemovePrecondition):
            skill = rng.choice(self.skills)
            literal = rng.choice([a["literal"] for a in self.atoms[skill["name"]]
                                  if "literal" in a])
            if rng.random() < 0.1:
                literal = {**literal, "args": ["*"] * len(literal["args"])}
            op = {"op": cls.NAME, "skill": skill["name"], "positive": rng.random() < 0.5,
                  "literal": literal}
            if cls is not P.RemovePrecondition:
                op["outcome"] = rng.choice([o["label"] for o in skill.get("outcomes", [])]
                                           or [skill["outcome_label"]])
            return op
        node, skill, labels, cases = rng.choice(self.lists)

        def case(k: Optional[int] = None) -> str:
            k = rng.randrange(len(cases)) if k is None else k
            return f"new:{rng.randrange(position)}" if position and rng.random() < 0.3 \
                else f"{node}#{k}"
        op = {"op": cls.NAME, "node": node}
        if cls is P.MergeCases:
            k = rng.randrange(len(cases))
            return {**op, "drop": case(k), "keep": case(k + 1)}
        op["case"] = case()
        if cls in (P.SplitCase, P.NarrowCase, P.WidenCase):
            owner = skill if rng.random() < 0.9 else rng.choice(self.skills)
            atom = rng.choice(self.atoms[owner["name"]] + [
                a for c in cases for a in c["when"]] * 5)
            op["atom"] = {**atom, "positive": rng.random() < 0.6} if "literal" in atom else atom
        if cls in (P.SplitCase, P.SetDistribution):
            x, y = rng.sample(labels, 2)
            op["distribution"] = (bernoulli(rng.choice(self.parameters), x, y)
                                  if rng.random() < 0.7 else {"deterministic": x})
        return op


def links(patch: List[Json]) -> Set[str]:
    """What a patch has of removals of a parameter and of references to the cases it makes. A
    reference is lost when the removals before it are moved and it is not renumbered: it names no
    split then, or another one, and where all of them name a split of their node the patch still
    reads, as another model."""
    found, aims, left = set(), set(), set()
    gone = [i for i, op in enumerate(patch) if op["op"] == "remove_parameter"]
    stay = [i for i in range(len(patch)) if i not in gone]
    for j, op in enumerate(patch):
        for field in ("case", "keep", "drop"):
            if op.get(field, "").startswith("new:"):
                k = int(op[field][4:])
                aims.add(k)
                if op["op"] == "merge_cases":
                    found.add(f"merge, {field}")
                found.update("removal before the split" if i < k else "removal after the split"
                             for i in gone if i < j)
                other = stay[k] if k < len(stay) else j      # what stands at k without the removals
                left.add("same" if other == k else "another" if other < j and (
                    patch[other]["op"], patch[other].get("node")) == ("split_case", op["node"])
                    else "none")
    if len(aims) > 1:
        found.add("two splits with a reference to each")
    if "another" in left and "none" not in left:
        found.add("lost to another split")
    if any(patch[i]["name"] == op.get("name") and op["op"] == "add_parameter"
           for i in gone for op in patch[i + 1:]):
        found.add("removed and declared again")
    return found


class TestAnyAnswer(Checks):

    def test_a_random_value_in_any_place(self) -> None:
        """Whatever stands in any place of an answer, it reads or is refused."""
        seen: collections.Counter = collections.Counter()
        for base in BASES:
            lineage, patches = bases_for(base, "places", 2 if FULL else 1)
            rng = rng_for(base, "values")
            for patch in patches:
                answer = json.loads(as_text([patch]))
                for path in places(answer):
                    reading = self.read(json.dumps(replaced(answer, path, random_json(rng))),
                                        lineage)
                    found = [reading.refusal, *(a.refusal for a in reading.alternatives)]
                    seen.update(r.kind for r in found if r is not None)
                    seen["valid"] += len(reading.valid)
        for kind in (H.NO_OBJECT, H.SHAPE, H.FAMILY, H.FORM, H.ALIAS, "apply:unknown_name",
                     "apply:bad_atom", "apply:missing_address", "valid"):
            self.assertGreater(seen[kind], 5, kind)
        self.assertEqual(seen[H.APPLY_ERROR], 0)

    def test_random_patches_of_known_names(self) -> None:
        """Refused by a typed reason of `apply` or valid (`Checks.read` then applies the
        normalized operations again); a patch `apply` takes as written is never refused in the one
        form."""
        seen: collections.Counter = collections.Counter()
        lengths: collections.Counter = collections.Counter()
        for base in BASES:
            lineage = lineages(base)[1]
            speaker = Speaker(lineage, rng_for(base, "speaker"))
            for _ in range(500 if FULL else 300):
                patch = speaker.patch()
                reading = self.read(as_text([patch]), lineage)
                alternative = reading.alternatives[0]
                kind = "valid" if alternative.refusal is None else alternative.refusal.kind
                seen[kind] += 1
                if kind == "valid":
                    lengths[len(patch)] += 1
        for kind in ("missing_address", "bad_atom", "unknown_name", "duplicate", "wildcard",
                     "last_case_conditional", "merge_condition", "static_effect",
                     "added_and_deleted", "parameter_in_use"):
            self.assertGreater(seen[H.APPLY + kind], 0, kind)
        self.assertEqual(seen[H.APPLY_ERROR], 0)
        self.assertGreater(min(lengths[1], lengths[2], lengths[3]), 20)

    def test_random_patches_whose_operations_refer_to_each_other(self) -> None:
        """A removal of a parameter in any position beside references to new cases: `Checks.read`
        compares every valid one with the patch as written. The counts are of valid ones."""
        seen: collections.Counter = collections.Counter()
        for base in BASES:
            lineage = lineages(base)[1]
            speaker = Speaker(lineage, rng_for(base, "linked"))
            for _ in range(100 if FULL else 70):
                patch = speaker.linked()
                self.assertLessEqual(len(patch), H.MAX_OPERATIONS)
                valid = bool(self.read(as_text([patch]), lineage).valid)
                seen.update([f"valid={valid}", *(links(patch) if valid else ())])
        for shape in ("removal before the split", "removal after the split",
                      "two splits with a reference to each", "lost to another split",
                      "merge, keep", "merge, drop", "removed and declared again"):
            self.assertGreater(seen[shape], 15, seen)


# ── the request (decision 3) ────────────────────────────────────────────────────────────────
def injected(base: int, episodes: int) -> List[Tuple[Any, P.Lineage, S.Evidence]]:
    """The meaning-changing R1 and R3 removals of G<base>: each with its lineage and the training
    evidence, which is one for all of them."""
    records = D.generated_training(base, 0, episodes)
    kept, _ = removals(C.generated_document(base))
    return [(r, P.open_lineage(r.document), S.Evidence(S.start_model(r.document), records))
            for r in kept if r.changing and r.rule in ("R1", "R3")]


#: A request on an injected start one committed patch later, with a history, and the revise request
#: after an answer; printed by a fresh process.
STABLE = """
from pomdp import hybrid as H
from pomdp.repair import repair_prompt_hash
from tests import test_t14_proposals as T
removal, lineage, evidence = T.injected(1, 20)[0]
c = T.sampled(lineage, T.rng_for('G1', 'stable'), 1)[0]
answer = T.as_text([T.as_written(c, lineage, T.rng_for('G1', 'stable'))])
history = [H.earlier_round(1, H.read_answer(answer, lineage), 0)]
lineage = T.commit(lineage, c.operations)
request = H.proposal_request(lineage, evidence, history, H.flagged(lineage, evidence))
bad = '{"patches": [[], [3], [{"op": "replace_skill"}]]}'
print(repair_prompt_hash(request))
print(repair_prompt_hash(H.revise_request(request, bad, H.read_answer(bad, lineage))))
"""


class TestLoneSurrogates(Checks):

    def test_a_lone_surrogate_in_any_text_of_an_answer(self) -> None:
        """JSON can write one ("\\ud800") and UTF-8 cannot. In place of every text and every key, or
        behind it: the reading, the problems, the history and the hash of the revise request and
        of the next request; what is taken over holds the escape."""
        seen: collections.Counter = collections.Counter()
        _, lineage, evidence = injected(1, 5)[0]
        request = H.proposal_request(lineage, evidence, (), None)
        rng = rng_for("G1", "surrogate")
        nexts: Dict[str, str] = {}
        for c in sampled(lineage, rng, 1):
            answer = json.loads(as_text([as_written(c, lineage, rng)]))
            changed = []
            for path in places(answer):
                value = functools.reduce(lambda v, k: v[k], path, answer)
                if isinstance(value, str):
                    changed += [replaced(answer, path, x) for x in ("\ud800", value + "\udfff")]
                elif isinstance(value, dict):
                    changed += [replaced(answer, path, {(k + "\udc00" if k == key else k): v
                                                        for k, v in value.items()}) for key in value]
            for data in changed:
                text = json.dumps(data)
                text.encode("ascii")
                reading = self.read(text, lineage)
                H.problems_text(reading).encode("utf-8")
                self.assertEqual(len(repair_prompt_hash(H.revise_request(request, text, reading))),
                                 64)
                history = [H.earlier_round(1, reading, None)]
                said = H.history_text(history)
                if said not in nexts:
                    nexts[said] = repair_prompt_hash(H.proposal_request(lineage, evidence, history,
                                                                        None))
                seen["valid" if reading.valid else "refused"] += 1
                if reading.diagnosis not in ((), ("One sentence.",)):
                    self.assertIn(reading.diagnosis, (("\\ud800",), ("One sentence.\\udfff",)))
                    seen["diagnosis"] += 1
        self.assertGreater(min(seen["valid"], seen["diagnosis"]), 10)
        self.assertGreater(len(nexts), 5)        # "nothing valid", and the valid patches
        self.assertGreater(seen["refused"], 100)
        # texts that UTF-8 can write stay as they are
        whole = ["\u00e9 \U0001f600 \x00 \\ud800"]
        self.assertEqual(self.read(json.dumps({"diagnosis": whole, "patches": []}),
                                   lineage).diagnosis, tuple(whole))

    def test_a_message_of_another_module_with_a_lone_surrogate(self) -> None:
        """T9's and T12's messages quote an answer; whichever of them holds one, and also when the
        escape makes a message too long."""
        lineage, patches = bases_for("G1", "message", 1)
        text = as_text([patches[0]])
        for name, error, whole in (
                ("extract", ValueError("a \ud800"), True),
                ("operation_from_json", ValueError("a \ud800"), False),
                ("apply", P.PatchRefused(P.BAD_ATOM, 0, "a \ud800"), False),
                ("start_model", S.GrammarRefused(["a \ud800"]), False),
                ("apply", P.PatchRefused(P.BAD_ATOM, 0, "\ud800" * 500), False)):
            with mock.patch.object(H, name, side_effect=error):
                reading = H.read_answer(text, lineage)
            refusal = reading.refusal if whole else reading.alternatives[0].refusal
            assert refusal is not None
            refusal.message.encode("utf-8")
            self.assertIn("\\ud800", refusal.message)
            self.assertLessEqual(len(refusal.message), H.MESSAGE_LIMIT + len(" ..."))


class TestRequests(Checks):

    def test_the_parts_on_flagged_and_on_quiet_models(self) -> None:
        """Every block, on injected starts that T10's tests flag either way and on the true
        documents, which they do not."""
        kinds: collections.Counter = collections.Counter()
        for base in range(4):
            true = C.generated_document(base)
            starts = injected(base, 20)
            starts.append((None, P.open_lineage(true),
                           S.Evidence(S.start_model(true), D.generated_training(base, 0, 20))))
            for removal, lineage, evidence in starts:
                found = H.flagged(lineage, evidence)
                kinds["quiet" if found is None else found.kind] += 1
                request = H.proposal_request(lineage, evidence, (), found)
                self.assertEqual(request.evidence, H.QUIET if found is None
                                 else render_evidence(found, TYPED))
                self.assertEqual((request.instructions, request.arm, request.history),
                                 (H.INSTRUCTIONS_H1, TYPED, ""))
                self.assertEqual(json.loads(request.interface), lineage.interface())
                self.assertEqual([line.split(":")[0] for line in request.fit_report.splitlines()],
                                 [q["name"] for q in lineage.document()["domain"]["parameters"]])
                if removal is None:
                    self.assertIsNone(found)
        self.assertGreater(min(kinds[k] for k in (IMPOSSIBLE_STEPS, SPLIT, "quiet")), 2)

    def test_the_model_is_shown_with_an_alias_first_on_every_case(self) -> None:
        for base in BASES:
            for lineage in lineages(base):
                text = H.shown_model(lineage)
                shown = json.loads(text)
                self.assertEqual(text, render(shown))
                for node, _, _, cases in lists_of(shown):
                    self.assertEqual([next(iter(c.items())) for c in cases],
                                     [("case", f"{node}#{k}") for k in range(len(cases))])
                    for c in cases:
                        del c["case"]
                self.assertEqual(shown, lineage.document())
                self.assertNotRegex(text, "[0-9a-f]{64}")

    def test_the_keys_of_the_shown_model_stand_in_reading_order(self) -> None:
        """Every object of every kind, against the order written here by hand."""
        orders = [order.split() for order in (
            "domain problem",
            "name model_version provenance types constants parameters observation_channels "
            "predicates skills",
            "name domain objects init hidden_prior goal rewards discount",
            "name parameters parameter_types preconditions negative_preconditions effects "
            "outcome_label outcomes outcome_cases observation_cases",
            "label effects", "case when distribution", "literal positive", "predicate positive",
            "name args", "p then else", "literal p", "name prior", "name type", "name symbols",
            "name param_types fluent observable", "source model_version", "step goal skills",
            "equals", "deterministic", "bernoulli", "parameter", "beta")]
        used = set()

        def check(value: Any, keyed: bool = False) -> None:
            if isinstance(value, dict):
                keys = list(value)
                if keyed:                        # the keys are names: by their text
                    self.assertEqual(keys, sorted(keys))
                else:
                    fits = [k for k, order in enumerate(orders) if set(keys) <= set(order)]
                    self.assertTrue(any(keys == [x for x in orders[k] if x in value]
                                        for k in fits), keys)
                    used.update(fits[:1])
                for key, inner in value.items():
                    check(inner, key == "observation_cases" or (key == "skills"
                                                                and isinstance(inner, dict)))
            elif isinstance(value, list):
                for inner in value:
                    check(inner)
        for base in BASES:
            for lineage in lineages(base):
                check(json.loads(H.shown_model(lineage)))
        self.assertGreaterEqual(len(used), len(orders) - 2)
        # the order `interface_of` writes: the shown model reads like the INTERFACE above it
        _, lineage, evidence = injected(1, 5)[0]
        request = H.proposal_request(lineage, evidence, (), None)
        for part in ("domain", "problem"):
            shown = list(json.loads(request.model)[part])
            fixed = list(json.loads(request.interface)[part])
            self.assertEqual([k for k in shown if k in fixed], fixed)

    def test_the_bytes_do_not_depend_on_the_process(self) -> None:
        found = [subprocess.run([sys.executable, "-B", "-c", STABLE], cwd=C.ROOT, text=True,
                                env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                capture_output=True).stdout.split() for seed in ("0", "77")]
        self.assertEqual([len(x) for x in found[0]], [64, 64])
        self.assertNotEqual(*found[0])
        self.assertEqual(found[0], found[1])

    def test_one_message_and_the_revision(self) -> None:
        """The layout T9's binding sends takes both requests."""
        _, lineage, evidence = injected(1, 20)[0]
        request = H.proposal_request(lineage, evidence, [H.EarlierRound(1, no_repair=True)],
                                     H.flagged(lineage, evidence))
        text = repair_messages_of(request)[0]["content"]
        self.assertTrue(text.startswith(H.INSTRUCTIONS_H1 + "\n\nINTERFACE\n"))
        self.assertTrue(text.endswith("HISTORY\nRound 1\n" + H.NO_REPAIR_LINE))
        node = lineage.live[0][0]
        answer = as_text([[], [add("p"), {"op": "remove_case", "node": node, "case": "x"}],
                          [{"op": "remove_parameter", "name": "nosuch"}]])
        revise = H.revise_request(request, answer, self.read(answer, lineage))
        self.assertEqual((revise.request, revise.previous_answer), (request, answer))
        lines = revise.problems.splitlines()
        self.assertEqual([x.split(": ")[0] for x in lines if x.startswith("- ")],
                         ["- patches[0]", "- patches[1][1]", "- patches[2][0]"])
        self.assertEqual(lines[-1], 'Output ONLY the corrected JSON object '
                                    '{"diagnosis": [...], "patches": [[...], ...]}.')
        self.assertTrue(repair_messages_of(revise)[0]["content"].endswith(revise.problems))
        self.assertNotEqual(repair_prompt_hash(revise), repair_prompt_hash(request))
        self.assertIn("- the answer: ", H.problems_text(H.read_answer("no", lineage)))
        many = H.Reading(alternatives=tuple(H.Alternative(
            k, (), None, H.Refusal(H.SHAPE, None, "bad")) for k in range(15)))
        self.assertEqual(H.problems_text(many).count("- patches["), 12)
        self.assertIn("\n- ... and 3 more\n", H.problems_text(many))

    def test_the_history(self) -> None:
        """The four cases, by hand, and every family in words, without a position or an id."""
        lineage = P.open_lineage(C.base_document("G0"))
        node = "Tweak/outcome"
        first = [add("p_new"), split(node, 0, {"equals": ["u", "mor1"]},
                                     bernoulli("p_new", "slid", "took"))]
        doc = lineage.document()
        first[1]["atom"] = next(a for a in brute_atoms(doc, doc["domain"]["skills"][0])
                                if "equals" in a)
        second = [set_to(node, 1, {"deterministic": "took"})]
        both = self.read(as_text([first, [], second]), lineage)
        nothing = self.read(as_text([[]]), lineage)
        history = [H.earlier_round(1, both, 2), H.earlier_round(2, both, None),
                   H.earlier_round(3, nothing, None),
                   H.earlier_round(4, self.read(as_text([]), lineage), None)]
        parameter, constant = first[1]["atom"]["equals"]
        one = (f"add the parameter learned_1; split a case of {node} on {parameter} = {constant}: "
               f"took with probability learned_1, otherwise slid")
        two = f"let a case of {node} give took"
        self.assertEqual(H.history_text(history).split("\n\n"), [
            f"Round 1\nnot applied: {one}\napplied: {two}",
            f"Round 2\nnot applied: {one}\nnot applied: {two}",
            f"Round 3\n{H.NOTHING_VALID_LINE}", f"Round 4\n{H.NO_REPAIR_LINE}"])
        self.assertEqual(H.history_text([]), "")
        words = collections.Counter()
        for base in BASES:
            for changed in lineages(base):
                for c in sampled(changed, rng_for(base, "summary"), 3):
                    text = H.summary(c.operations)
                    self.assertNotRegex(text, r"#|new:|[0-9a-f]{64}")
                    self.assertEqual(text.count("; "), len(c.operations) - 1)
                    words[" ".join(re.sub("the negative", "the", text).split()[:2])] += 1
        self.assertEqual(H.summary([P.MergeCases(node, "a", "b")]), f"merge two cases of {node}")
        self.assertLessEqual({"add the", "split a", "remove a", "let a", "remove the"},
                             set(words))

    def test_nothing_privileged(self) -> None:
        """The inputs cannot carry the truth, the request is made without the statistical
        proposer, and no text names the injection or how a patch is judged."""
        self.assertEqual(list(inspect.signature(H.proposal_request).parameters),
                         ["lineage", "evidence", "history", "found"])
        self.assertEqual(list(inspect.signature(H.flagged).parameters), ["lineage", "evidence"])
        for removal, lineage, evidence in injected(3, 20):
            with mock.patch.object(K, "candidates", side_effect=AssertionError):
                request = H.proposal_request(lineage, evidence, (), H.flagged(lineage, evidence))
            text = repair_messages_of(request)[0]["content"]
            for secret in (removal.id, removal.sha256, removal.rule + ":", "inject"):
                self.assertNotIn(secret, text)
        fixed = (H.INSTRUCTIONS_H1 + H.QUIET + H.NO_REPAIR_LINE + H.NOTHING_VALID_LINE
                 + H.problems_text(H.Reading()) + " applied: not applied: ").lower()
        for word in ("score", "weight", "likelihood", "held-out", "judge", "reject", "statistic",
                     "candidate", "learner", "true model", "inject", "removed from"):
            self.assertNotIn(word, fixed)

    def test_one_fit_and_one_test_a_request(self) -> None:
        _, lineage, evidence = injected(1, 5)[0]
        with mock.patch.object(H, "fit_parameters", wraps=H.fit_parameters) as fit, \
                mock.patch.object(H, "evidence_for", wraps=H.evidence_for) as tests:
            H.proposal_request(lineage, evidence, (), H.flagged(lineage, evidence))
        self.assertEqual((fit.call_count, tests.call_count), (1, 1))


def names_of(doc: Json) -> List[str]:
    """Every name a document declares."""
    domain, problem = doc["domain"], doc["problem"]
    out = [domain["name"], problem["name"], *domain["types"]]
    for key in ("constants", "parameters", "observation_channels", "predicates", "skills"):
        out += [x["name"] for x in domain.get(key, [])]
    out += [x for c in domain.get("observation_channels", []) for x in c["symbols"]]
    out += [x for s in domain["skills"] for x in (
        *s["parameters"], s["outcome_label"], *(o["label"] for o in s.get("outcomes", [])))]
    return out + [o["name"] for o in problem.get("objects", [])]


class TestPrompt(unittest.TestCase):

    def test_the_prompt_is_pinned(self) -> None:
        self.assertEqual(H.PROMPT, "h1")
        self.assertEqual(hashlib.sha256(H.INSTRUCTIONS_H1.encode("utf-8")).hexdigest(),
                         PROMPT_SHA256)

    def test_it_holds_no_word_of_a_domain(self) -> None:
        """Neither the words of the import tests nor a name of the door models or of G0 to G59
        (`at` and `A` are English words here)."""
        for word in DOMAIN_WORDS:
            self.assertNotIn(word, H.INSTRUCTIONS_H1.lower())
        documents = [C.base_document(d) for d in C.DOORS]
        documents += [C.generated_document(i, beyond=True) for i in range(60)]
        names = {n for doc in documents for n in names_of(doc)} - {"at", "A"}
        self.assertGreater(len(names), 100)
        words = set(re.findall(r"[A-Za-z0-9_]+", H.INSTRUCTIONS_H1))
        self.assertEqual(names & words, set())

    def test_it_names_the_operations_and_their_fields(self) -> None:
        """Each operation line of the text reads as an operation of its family, and no other
        operation is named."""
        found = re.findall(r'\{"op": "(\w+)"', H.INSTRUCTIONS_H1)
        self.assertEqual(set(found), {cls.NAME for cls in H.FAMILIES})
        self.assertIn(f"at most {H.MAX_ALTERNATIVES} ALTERNATIVE", H.INSTRUCTIONS_H1)
        self.assertIn(f"1 to {H.MAX_OPERATIONS} operations", H.INSTRUCTIONS_H1)
        example = H.INSTRUCTIONS_H1[H.INSTRUCTIONS_H1.rindex('{"diagnosis"'):]
        reading = H.read_answer(example, P.open_lineage(C.base_document("G0")))
        self.assertEqual([(a.refusal and a.refusal.kind, a.refusal and a.refusal.operation)
                          for a in reading.alternatives], [(H.ALIAS, 1)])


class TestImports(unittest.TestCase):

    def test_the_module_imports_only_the_standard_library_shared_and_pomdp(self) -> None:
        source = (C.ROOT / "pomdp" / "hybrid.py").read_text(encoding="utf-8")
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
