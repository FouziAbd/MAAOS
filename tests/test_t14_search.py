"""T14 S2: the search in `pomdp.hybrid` (ADR T14, decisions 4 and 5 and "Asking"; gate item 1).

The independent sides: `pomdp.learn.learn` for the statistical proposer alone, and `Plain`, a
second reading of the ADR's text: it applies every patch of a pool, scores every resulting document
with `score_document`, compares the weights as fractions, and keeps its own account of when the LLM
is asked and how a run ends. The answers come from `Drawn`, a scripted LLM whose answer is a
function of the request alone, or are written by hand. Development data only.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import unittest
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

from pomdp import candidates as K
from pomdp import hybrid as H
from pomdp import learn as L
from pomdp import patch as P
from pomdp import score as S
from pomdp.generation import accept, canonical_key
from pomdp.repair import (
    RepairRequest,
    RepairReviseRequest,
    evidence_for,
    repair_messages_of,
    repair_prompt_hash,
)
from tests import t12_corpus as C
from tests import t13_data as D
from tests.t13_eval import compare_families
from tests.t13_injections import removals
from tests.test_t13_candidates import lists_of
from tests.test_t13_learn import evidence_of, seen, watcher
from tests.test_t13_score import FIRM, SOFT, atom, one, sampled_records, two
from tests.test_t14_proposals import (
    Speaker,
    add,
    alias_of,
    as_text,
    as_written,
    kind_of,
    rng_for,
    set_to,
    split,
)

Json = Dict[str, Any]
FULL = os.environ.get("MAAOS_T14_FULL") == "1"
SEED = 21      # the first seed of the scripted answers: they depend on the prompt's text
OTHER = frozenset({("lit", ("j",))})
S_ARM = (H.ORDER, True)
#: The LLM arms of decision 5.
ARMS = {"L": (H.FIRST_VALID, False), "LS": (H.ORDER, False), "H": (H.ORDER, True),
        "HT": (H.PREFERENCE, True)}
GARBAGE, NO = "I do not know.", as_text([])


# ── starts ──────────────────────────────────────────────────────────────────────────────────
def stream(base: str, episodes: int) -> Sequence[Any]:
    if base in ("wedge", "jam"):
        return D.stream(D.DEVELOPMENT, base, 0, episodes)
    return D.generated_training(int(base[1:]), 0, episodes)


def injections(base: str) -> Dict[str, Json]:
    """The documents of the meaning-changing R1 and R3 removals of a base, by the removal's id."""
    door = base if base in ("wedge", "jam") else None
    return {r.id: r.document for r in removals(C.base_document(base), door)[0]
            if r.changing and r.rule in ("R1", "R3")}


def evidence_on(base: str, episodes: int) -> S.Evidence:
    return S.Evidence(S.start_model(C.base_document(base)), stream(base, episodes))


def noisy(base: str, index: int) -> Tuple[Json, S.Evidence]:
    """A base and records of no model: more patches a run, and ties."""
    document = C.base_document(base)
    return document, S.Evidence(S.start_model(document), sampled_records(base, index))


def toy_start(index: int) -> Tuple[Json, S.Evidence]:
    """A toy model and records of another one: small sweeps with many exact ties. In half of them
    every state has one symbol and as many records, so that ties by coincidence occur."""
    rng = rng_for("G0", "search:toy", index)
    doc = rng.choice([
        watcher([([], two("p", "hi", "lo"))]), watcher([([], one("lo"))]),
        watcher([([atom("soft", "x")], one("hi")), ([], two("p", "hi", "lo"))]),
        watcher([([atom("lit", "x")], two("p", "hi", "lo")), ([], two("p", "lo", "hi"))])])
    states = [FIRM, SOFT] if rng.random() < 0.3 else [FIRM, SOFT, OTHER, SOFT | OTHER]
    items = ("i",) if rng.random() < 0.5 else ("i", "j")
    if rng.random() < 0.5:
        each = rng.choice((4, 12))
        return doc, evidence_of(doc, [x for s in states for x in
                                      [seen(s, rng.choice(("hi", "lo")))] * each])
    rate = {s: rng.choice((0.0, 0.1, 0.9, 1.0)) for s in states}
    lights = rng.choice((0.0, 0.0, 0.3))
    steps = []
    for _ in range(rng.choice((0, 8, 20, 60))):
        pre = rng.choice(states)
        steps.append(seen(pre, "hi" if rng.random() < rate[pre] else "lo", rng.choice(items),
                          rng.random() < lights))
    return doc, evidence_of(doc, steps)


# ── writers ─────────────────────────────────────────────────────────────────────────────────
def base_of(request: Any) -> RepairRequest:
    return request.request if isinstance(request, RepairReviseRequest) else request


def document_of(request: Any) -> Json:
    """The model a request shows, without the aliases."""
    doc = json.loads(base_of(request).model)
    for _, _, _, cases in lists_of(doc):
        for case in cases:
            del case["case"]
    return doc


class Writer:
    """Answers by `say` and keeps what it was asked."""

    def __init__(self, say: Callable[[Any], str]) -> None:
        self.say = say
        self.asked: List[Any] = []
        self.samples: List[int] = []

    def complete(self, request: Any, sample: int, /) -> str:
        self.asked.append(request)
        self.samples.append(sample)
        return self.say(request)


def always(*answers: str) -> Callable[[Any], str]:
    """The answers one after the other, the last one for ever."""
    left = list(answers)
    return lambda request: left.pop(0) if len(left) > 1 else left[0]


def written_back(true: Json, doc: Json) -> Optional[List[Json]]:
    """The patch that undoes a removal: an effect again; an atom again in every case that lost it;
    a case that went, as a split of every case behind it (None when there is none)."""
    held = {q["name"] for q in doc["domain"]["parameters"]}
    out = [add(q["name"]) for q in true["domain"]["parameters"] if q["name"] not in held]
    for s, t in zip(doc["domain"]["skills"], true["domain"]["skills"]):
        def groups(skill: Json) -> List[Tuple[str, List[Json]]]:
            return [(skill["outcome_label"], skill["effects"])] + [
                (o["label"], o["effects"]) for o in skill.get("outcomes", [])]
        for (label, now), (_, before) in zip(groups(s), groups(t)):
            out += [{"op": "add_effect", "skill": s["name"], "outcome": label,
                     "positive": e["positive"], "literal": e["predicate"]}
                    for e in before if e not in now]
    for (node, _, _, now), (_, _, _, before) in zip(lists_of(doc), lists_of(true)):
        k = 0
        for case in before:
            if k == len(now):
                return None
            lost = [a for a in case["when"] if a not in now[k]["when"]]
            if case == now[k]:
                k += 1
            elif len(lost) == 1 and dict(case, when=[a for a in case["when"] if a not in lost]
                                         ) == now[k]:
                out.append({"op": "narrow_case", "node": node, "case": f"{node}#{k}",
                            "atom": lost[0]})
                k += 1
            else:
                out += [split(node, j, case["when"][0], case["distribution"])
                        for j in range(k, len(now))]
    return out


def one_after_the_other(lineage: P.Lineage, first: P.Applied, then: Sequence[P.Operation]
                        ) -> List[Json]:
    """Two patches as one, with the aliases of the lineage's document."""
    out = []
    for op in (*first.operations, *then):
        data = P.operation_to_json(op)
        for field in ("case", "keep", "drop"):
            if field in data:
                entry, _, made = data[field].partition(".")
                data[field] = (f"new:{made}" if entry == first.entry
                               else alias_of(lineage, data["node"], data[field]))
        out.append({k: v for k, v in data.items() if k not in ("at", "drop_keys", "note")})
    return out


class Drawn:
    """A scripted LLM. Its answer is a function of the request: no answer, a refused one, "no
    repair", or up to three alternatives, each of them one of the best statistical candidates, one
    of the next ones, any one, two in one patch, the two that a greedy search applies one after the
    other, the inverse of the injection, or a patch of known names at random."""

    def __init__(self, evidence: S.Evidence, start: Json, true: Optional[Json] = None,
                 seed: int = 0) -> None:
        self.start, self.evidence, self.seed = S.start_model(start), evidence, seed
        self.document = P.open_lineage(start).text
        self.back = None if true is None else written_back(true, start)
        self._ranked: Dict[str, List[List[K.Candidate]]] = {}

    def ranked(self, lineage: P.Lineage) -> List[List[K.Candidate]]:
        """The candidates in groups of one score, the best first, of a document as opened."""
        if lineage.text not in self._ranked:
            scorer = S.Scorer(self.start, self.evidence, lineage)
            groups: Dict[Any, List[K.Candidate]] = {}
            for c in K.candidates(lineage):
                x = scorer.score(c.operations)
                groups.setdefault((x.contradictions, -x.weight), []).append(c)
            self._ranked[lineage.text] = [groups[k] for k in sorted(groups)]
        return self._ranked[lineage.text]

    def __call__(self, request: Any) -> str:
        text = f"{self.seed}|{request.key()}"
        rng = random.Random(int(hashlib.sha256(text.encode()).hexdigest(), 16))
        lineage = P.open_lineage(document_of(request))
        style = rng.random()
        if style < 0.12:
            return rng.choice((GARBAGE, as_text([[{"op": "replace_skill"}]])))
        if style < 0.2:
            return NO
        return as_text([self.alternative(lineage, rng)
                        for _ in range(rng.randint(1, H.MAX_ALTERNATIVES))], rng)

    def alternative(self, lineage: P.Lineage, rng: random.Random) -> List[Json]:
        ranked = self.ranked(lineage)
        best, good = rng.choice(ranked[0]), rng.choice(rng.choice(ranked[:5]))
        some = rng.choice(rng.choice(ranked))
        kind = rng.choice(("best", "best", "best", "good", "any", "two", "chain", "back", "random"))
        if kind == "back" and self.back and lineage.text == self.document:
            return self.back
        if kind == "random":
            return Speaker(lineage, rng).patch()
        if kind == "chain":
            first = P.apply(lineage, best.operations)
            after = P.open_lineage(json.loads(first.text))
            then = min(self.ranked(after)[0], key=lambda c: c.key)
            names = {i: x for (_, own), (_, ids) in zip(after.live, P.commit(
                lineage, first, P.PatchStamp("v", "a test")).live) for i, x in zip(own, ids)}
            return one_after_the_other(lineage, first, [dataclasses.replace(op, **{
                f: names[getattr(op, f)] for f in ("case", "keep", "drop") if hasattr(op, f)})
                for op in then.operations])
        out = as_written({"best": best, "good": good}.get(kind, some), lineage, rng)
        return out + as_written(best, lineage, rng) if kind == "two" else out


# ── the ADR's text, read again ──────────────────────────────────────────────────────────────
@dataclasses.dataclass
class Member:
    """A candidate of a pool: one resulting document."""
    operations: Tuple[P.Operation, ...]
    text: str
    statistical: bool
    position: Optional[int] = None

    @property
    def key(self) -> str:
        return canonical_key([P.operation_to_json(op) for op in self.operations])


@dataclasses.dataclass
class Chosen:
    member: Member
    pool: int
    tied: List[Member]
    group: List[Member]
    preference: Tuple[str, Optional[int]]


class Plain:
    """Decision 4 and "Asking", with every document built and scored."""

    def __init__(self, document: Json, evidence: S.Evidence) -> None:
        self.document, self.evidence = document, evidence
        self.start = S.start_model(document)
        self._scores: Dict[str, S.Score] = {}
        self._listed: Dict[Any, List[Member]] = {}

    def score(self, text: str) -> S.Score:
        if text not in self._scores:
            self._scores[text] = S.score_document(self.start, self.evidence, json.loads(text))
        return self._scores[text]

    def order(self, text: str) -> Tuple[int, Any]:
        x = self.score(text)
        return x.contradictions, -x.marginal_likelihood / x.cost

    def better(self, text: str, current: str, factor: int) -> bool:
        (n, w), (now, v) = self.order(text), self.order(current)
        return n < now or n == now and -w > factor * -v

    def flags(self, lineage: P.Lineage) -> bool:
        return evidence_for(*accept(lineage.document(), lineage.stamp),
                            self.evidence.episodes) is not None

    def pool(self, lineage: P.Lineage, valid: Sequence[H.Alternative], statistical: bool
             ) -> List[Member]:
        if statistical and (lineage.text, lineage.live) not in self._listed:
            self._listed[lineage.text, lineage.live] = [
                Member(c.operations, P.apply(lineage, c.operations).text, True)
                for c in K.candidates(lineage)]
        members = {m.text: dataclasses.replace(m) for m in
                   self._listed.get((lineage.text, lineage.live), []) if statistical}
        for a in valid:
            text = P.apply(lineage, a.operations).text
            members.setdefault(text, Member(a.operations, text, False)).position = a.position
        return list(members.values())

    def choice(self, lineage: P.Lineage, valid: Sequence[H.Alternative], statistical: bool,
               preference: bool, factor: int = 19) -> Optional[Chosen]:
        pool = self.pool(lineage, valid, statistical)
        good = [m for m in pool if self.better(m.text, lineage.text, factor)]
        if not good:
            return None
        first = min(self.order(m.text) for m in good)
        tied = sorted((m for m in good if self.order(m.text) == first), key=lambda m: m.key)

        def same_evidence(m: Member) -> Tuple[Any, Any]:
            x = self.score(m.text)
            return x.contradicted, x.signatures()
        group = [m for m in tied if same_evidence(m) == same_evidence(tied[0])]
        said = sorted((m for m in group if m.position is not None), key=lambda m: m.position or 0)
        if len(group) == 1:
            return Chosen(tied[0], len(pool), tied, group, ("none", None))
        if preference and said:
            return Chosen(said[0], len(pool), tied, group, ("LLM", said[0].position))
        return Chosen(tied[0], len(pool), tied, group, ("canonical JSON", None))

    def run(self, rule: str, statistical: bool, writer: Optional[Writer], factor: int = 19,
            limit: int = 12, rounds: int = 3) -> Json:
        lineage = P.open_lineage(self.document)
        steps: List[Json] = []
        asked: List[Json] = []
        declined = set()
        end = None

        def why() -> Optional[str]:
            """Why the LLM is not asked on the model after the first sweep."""
            if writer is None:
                return "nothing better"
            if lineage.text in declined:
                return "no repair"
            if not self.flags(lineage):
                return "tests quiet"
            return "rounds used" if len(asked) == rounds else None
        first = True
        while end is None:
            if len(steps) == limit:
                end = "patch limit"
                break
            valid: Sequence[H.Alternative] = ()
            if writer is not None and (rounds > 0 if first else why() is None):
                request: Any = H.proposal_request(
                    lineage, self.evidence,
                    [H.earlier_round(i + 1, a["reading"], a["applied"])
                     for i, a in enumerate(asked)], H.flagged(lineage, self.evidence))
                requests, answers = [request], [writer.complete(request, 7)]
                reading = H.read_answer(answers[0], lineage)
                if not reading.valid and not reading.no_repair:
                    requests.append(H.revise_request(request, answers[0], reading))
                    answers.append(writer.complete(requests[1], 7))
                    reading = H.read_answer(answers[1], lineage)
                valid = reading.valid
                asked.append({"document": lineage.text, "flagged": self.flags(lineage),
                              "requests": requests, "answers": answers, "reading": reading,
                              "applied": None})
                if reading.no_repair:
                    declined.add(lineage.text)
            first = False
            chosen: Optional[Chosen]
            if rule == H.FIRST_VALID:
                chosen = None if not valid else Chosen(
                    Member(valid[0].operations, "", False, valid[0].position), len(valid), [], [],
                    ("not scored", None))
            else:
                chosen = self.choice(lineage, valid, statistical, rule == H.PREFERENCE, factor)
            if chosen is None:
                end = why()
                continue
            m = chosen.member
            if m.position is not None:
                asked[-1]["applied"] = m.position
            applied = P.apply(lineage, m.operations)
            steps.append({"before": lineage, "valid": valid, "chosen": chosen,
                          "round": len(asked), "entry": applied.entry})
            lineage = P.commit(lineage, applied, P.PatchStamp("v", "a test"))
        return {"lineage": lineage, "steps": steps, "rounds": asked, "end": end,
                "flagged": None if writer is None else self.flags(lineage)}


def ids(lineage: P.Lineage) -> Any:
    """A lineage without its stamps."""
    return (lineage.origin_text, lineage.text, lineage.head, lineage.live, lineage.retired,
            [(e.id, e.head, e.operations, e.id_map) for e in lineage.entries])


class Checks(unittest.TestCase):

    def same(self, run: H.HybridRun, plain: Json) -> None:
        """A run against the second reading's."""
        self.assertEqual(ids(run.lineage), ids(plain["lineage"]))
        self.assertEqual((run.end, run.flagged_at_end, run.incomplete),
                         (plain["end"], plain["flagged"], None))
        self.assertEqual([(r.number, r.document, r.evidence is not None, r.requests, r.answers,
                           r.readings[-1], r.applied) for r in run.rounds],
                         [(i + 1, a["document"], a["flagged"],
                           tuple(repair_prompt_hash(q) for q in a["requests"]),
                           tuple(a["answers"]), a["reading"], a["applied"])
                          for i, a in enumerate(plain["rounds"])])
        self.assertEqual(len(run.steps), len(plain["steps"]))
        for step, expected in zip(run.steps, plain["steps"]):
            chosen: Chosen = expected["chosen"]
            m = chosen.member
            by = (("statistical",) if m.statistical else ()) + (
                ("LLM",) if m.position is not None else ())
            self.assertEqual(
                (step.operations, step.key, step.entry, step.proposers, step.alternative,
                 step.pool),
                (m.operations, m.key, expected["entry"], by,
                 None if m.position is None else (expected["round"], m.position), chosen.pool))
            if run.rule == H.FIRST_VALID:
                self.assertEqual((step.identification, step.preference), (None, None))
                continue
            self.assertEqual(step.identification, H.Identification(
                len(chosen.tied), tuple(x.key for x in chosen.group),
                len(chosen.group) == len(chosen.tied)))
            self.assertEqual(step.preference, H.Preference(*chosen.preference))


# ── the statistical proposer alone ──────────────────────────────────────────────────────────
class TestEqualToLearn(Checks):
    """Closing-read question 1."""

    def equal(self, document: Json, evidence: S.Evidence, found: collections.Counter, **options: Any
              ) -> None:
        a = L.learn(document, evidence, "development", **{"factor": 19, **options})
        b = H.search(H.Bench(document, evidence), "development", rule=H.ORDER, statistical=True,
                     writer=None, sample=0, **options)
        self.assertEqual(ids(b.lineage), ids(a.lineage))
        self.assertEqual(b.lineage.document(), a.document)
        self.assertEqual([e.stamp.validation[:2] for e in b.lineage.entries],
                         [e.stamp.validation for e in a.lineage.entries])
        self.assertEqual([(s.entry, s.operations, s.key, s.pool, s.proposers, s.alternative)
                          for s in b.steps],
                         [(s.entry, s.patch.operations, s.patch.key, s.candidates,
                           (H.STATISTICAL,), None) for s in a.steps])
        for s, t in zip(b.steps, a.steps):
            i = s.identification
            assert i is not None and s.preference is not None
            if t.tie is None:
                self.assertEqual((i.tied, i.group, i.one_class), (1, (s.key,), True))
            else:
                self.assertEqual((i.tied, i.one_class), (len(t.tie.candidates), t.tie.one_class))
                self.assertEqual([set(i.group)], [set(c) for c in t.tie.classes if s.key in c])
                self.assertEqual(i.group[0], s.key)
                found["class" if i.one_class else "coincidence"] += 1
            self.assertEqual(s.preference, H.Preference(
                H.NO_PREFERENCE if len(i.group) == 1 else H.CANONICAL_JSON))
        self.assertEqual((b.end, b.rounds, b.flagged_at_end, b.incomplete), (
            H.PATCH_LIMIT if a.limit_reached else H.NOTHING_BETTER, (), None, None))
        found[f"{min(len(b.steps), 2)} steps"] += 1

    def test_injected_and_null_starts(self) -> None:
        found: collections.Counter = collections.Counter()
        bases = ("G0", "G1", "G2", "G3", "jam", "wedge")
        for base in bases:
            door = base in ("jam", "wedge")
            starts = [("true", C.base_document(base)), *injections(base).items()]
            for episodes in (20,) if door and not FULL else (5, 20, 100):
                evidence = evidence_on(base, episodes)
                every = 1 if FULL else 9 if door else 7
                for name, document in starts[:1] + starts[1 + (episodes % 7) % every::every]:
                    self.equal(document, evidence, found)
                    found[base, name.split(":")[0]] += 1
        self.assertTrue(all(found[k] for k in ("0 steps", "1 steps", "2 steps", "class")), found)
        for base, rule in itertools.product(bases, ("true", "R1", "R3")):
            self.assertGreater(found[base, rule], 0, (base, rule, found))

    def test_noisy_records_and_toys(self) -> None:
        """Records of no model, with more steps and with ties; both factors; a limit."""
        found: collections.Counter = collections.Counter()
        for base in ("G0", "G1", "G2", "G3"):
            for index in range(8 if FULL else 2):
                document, evidence = noisy(base, index)
                self.equal(document, evidence, found)
                self.equal(document, evidence, found, factor=1, limit=index)
        for index in range(400 if FULL else 50):
            self.equal(*toy_start(index), found)
        self.assertGreater(min(found["class"], found["coincidence"], found["2 steps"]), 5, found)


# ── the rules against brute force ───────────────────────────────────────────────────────────
class TestRules(Checks):
    """Closing-read question 2."""

    def runs(self, document: Json, evidence: S.Evidence, true: Optional[Json], seeds: int,
             found: collections.Counter, rules: Sequence[Tuple[str, bool]] = (
                 *ARMS.values(), (H.PREFERENCE, False)), limit: int = 12) -> None:
        """Every rule with and without the statistical proposer and several scripted LLMs, on one
        bench, against `Plain`."""
        bench, plain = H.Bench(document, evidence), Plain(document, evidence)
        first = Drawn(evidence, document, true)
        for seed, (rule, statistical) in itertools.product(range(SEED, SEED + seeds), rules):
            drawn = copy.copy(first)               # with what it has ranked
            drawn.seed = seed
            writer, again = Writer(drawn), Writer(drawn)
            run = H.search(bench, "x", rule=rule, statistical=statistical, writer=writer, sample=7,
                           limit=limit)
            expected = plain.run(rule, statistical, again, limit=limit)
            self.same(run, expected)
            self.assertEqual([q.key() for q in writer.asked], [q.key() for q in again.asked])
            self.assertEqual(set(writer.samples), {7})
            found[run.end] += 1
            found["revised answer in a history"] += any(len(r.answers) == 2 for r in run.rounds[:-1])
            for step, e in zip(run.steps, expected["steps"]):
                self.properties(plain, rule, statistical, step, e, found)

    def properties(self, plain: Plain, rule: str, statistical: bool, step: H.HybridStep, e: Json,
                   found: collections.Counter) -> None:
        """The gate item's sentences, for one applied patch."""
        before: P.Lineage = e["before"]
        after = P.apply(before, step.operations).text
        if rule == H.FIRST_VALID:
            found["first valid"] += 1
            found["first valid, not better"] += not plain.better(after, before.text, 19)
            return
        self.assertTrue(plain.better(after, before.text, 19))
        order = plain.choice(before, e["valid"], statistical, False)
        assert order is not None and step.identification is not None
        found[" and ".join(step.proposers)] += 1
        found["coincidence"] += not step.identification.one_class
        if rule != H.PREFERENCE:
            return
        x, b = plain.score(after), plain.score(order.member.text)
        self.assertIn(after, [m.text for m in order.tied])
        self.assertEqual(plain.order(after), plain.order(order.member.text))
        self.assertTrue(S.evidence_equivalent(x, b))
        said = [m for m in order.group if m.position is not None]
        if not said:
            self.assertEqual(after, order.member.text)
        found["preferred to b"] += after != order.member.text
        found["two of the LLM in the group"] += len(said) > 1
        found["LLM in T, outside the group"] += any(
            m.position is not None and m not in order.group for m in order.tied)

    def test_scripted_answers(self) -> None:
        found: collections.Counter = collections.Counter()
        starts = {7, 1043, 1234}               # together they hold every case that is counted below
        if FULL:
            tied = [i for i in range(1000, 1300) if any(s.tie for s in L.learn(
                *toy_start(i), "x", factor=19, limit=1).steps)]
            starts |= {*range(30), *tied[:40]}
        for index in sorted(starts):
            self.runs(*toy_start(index), None, 8 if FULL else 4, found)
        for base, episodes, places in (
                (("G0", 20, slice(0, None, 4)), ("G1", 20, slice(0, None, 2)),
                 ("G1", 100, slice(0, None, 4)), ("G2", 20, slice(0, None, 3)),
                 ("G3", 20, slice(0, None, 3))) if FULL else (("G1", 20, slice(4, 5)),)):
            evidence = evidence_on(base, episodes)
            for document in [*injections(base).values()][places]:
                self.runs(document, evidence, C.base_document(base), 2 if FULL else 1, found)
        for name in (H.NO_REPAIR, H.TESTS_QUIET, H.ROUNDS_USED, "first valid, not better",
                     "statistical", "LLM", "statistical and LLM", "coincidence", "preferred to b",
                     "two of the LLM in the group", "LLM in T, outside the group",
                     "revised answer in a history"):
            self.assertGreater(found[name], 1, (name, found))

    @unittest.skipUnless(FULL, "MAAOS_T14_FULL=1: the door models, about four minutes")
    def test_scripted_answers_on_the_door_models(self) -> None:
        """Jam and Wedge at 5 and 20 episodes. `Plain` builds and scores every candidate, more than
        12,000 on Jam and 18,000 on Wedge, in a minute or two: so one start of each, for the first
        patch of every rule. The rules without the statistical proposer build no sweep: more starts,
        to their end."""
        found: collections.Counter = collections.Counter()
        for base, episodes in (("jam", 20), ("wedge", 5)):
            evidence = evidence_on(base, episodes)
            document = next(d for d in injections(base).values() if any(
                s.tie for s in L.learn(d, evidence, "x", factor=19, limit=1).steps))
            own: collections.Counter = collections.Counter()
            self.runs(document, evidence, C.base_document(base), 8, own, limit=1)
            for name in (H.PATCH_LIMIT, "statistical", "LLM", "statistical and LLM"):
                self.assertGreater(own[name], 0, (base, name, own))
            found += own
        unswept = [(r, s) for r, s in (*ARMS.values(), (H.PREFERENCE, False)) if not s]
        for base, episodes in itertools.product(("jam", "wedge"), (5, 20)):
            evidence = evidence_on(base, episodes)
            for document in [*injections(base).values()][episodes % 3::3]:
                self.runs(document, evidence, C.base_document(base), 1, found, unswept)
        for name in (H.NO_REPAIR, H.TESTS_QUIET, H.ROUNDS_USED, "first valid, not better", "LLM",
                     "preferred to b", "two of the LLM in the group"):
            self.assertGreater(found[name], 1, (name, found))

    def test_the_inverse_of_an_injection(self) -> None:
        """As the only alternative it is applied under every rule and gives the true family."""
        found: collections.Counter = collections.Counter()
        for base in ("G0", "G1", "G2", "G3"):
            true, evidence = C.base_document(base), evidence_on(base, 100)
            for name, document in [*injections(base).items()][:None if FULL else 7]:
                back = written_back(true, document)
                if back is None:
                    continue
                bench = H.Bench(document, evidence)
                for arm, (rule, statistical) in ARMS.items():
                    run = H.search(bench, "x", rule=rule, statistical=statistical, sample=0,
                                   writer=Writer(always(as_text([back]))), limit=1)
                    family = bool(run.steps) and compare_families(
                        true, run.lineage.document()).family
                    if arm == "L":
                        self.assertTrue(family, (base, name))
                    found[arm] += family
                found["starts"] += 1
        self.assertGreater(found["starts"], 25)
        self.assertGreater(min(found[a] for a in ("LS", "H", "HT")), 20, found)

    def test_the_choice_does_not_depend_on_the_order_of_the_pool(self) -> None:
        rng = rng_for("G0", "search:pool")
        for index in range(20):
            document, evidence = toy_start(index)
            bench = H.Bench(document, evidence)
            pool = [dataclasses.replace(x, position=i if rng.random() < 0.3 else None)
                    for i, x in enumerate(bench.sweep(bench.lineage))]
            current = bench.score(bench.lineage.text)
            for rule in (H.ORDER, H.PREFERENCE):
                expected = H.choose(current, pool, 19, rule)
                for _ in range(3):
                    rng.shuffle(pool)
                    self.assertEqual(H.choose(current, pool, 19, rule), expected)
        self.assertIsNone(H.choose(current, [], 19, H.ORDER))


class TestTies(Checks):
    """Ties by hand, on the two models of `tests.test_t13_learn`."""

    def setUp(self) -> None:
        self.use(watcher([([], two("p", "hi", "lo"))]))
        #: Only `Press(i)` occurs: `soft(x)` and `soft(i)` select the same records.
        self.one_class = evidence_of(self.document, [seen(SOFT, "hi")] * 20
                                     + [seen(FIRM, "lo")] * 14)
        #: A soft item or the other item lit: equal weights, different records.
        self.coincidence = evidence_of(self.document, [
            seen(SOFT, "hi"), seen(OTHER, "hi"), seen(FIRM, "lo"), seen(FIRM, "lo")] * 15)

    def use(self, document: Json) -> None:
        self.document, self.lineage = document, P.open_lineage(document)
        self.named = {c.key: c for c in K.candidates(self.lineage)}

    def first(self, evidence: S.Evidence, patches: Sequence[Sequence[Json]], rule: str,
              statistical: bool = True) -> H.HybridStep:
        run = H.search(H.Bench(self.document, evidence), "x", rule=rule, statistical=statistical,
                       writer=Writer(always(as_text(patches))), sample=0, limit=1)
        self.assertEqual((run.end, len(run.rounds)), (H.PATCH_LIMIT, 1))
        return run.steps[0]

    def written(self, key: str) -> List[Json]:
        return as_written(self.named[key], self.lineage, random.Random(0))

    def tie(self, evidence: S.Evidence) -> L.Tie:
        tie = L.learn(self.document, evidence, "x", factor=19).steps[0].tie
        assert tie is not None
        return tie

    def test_an_alternative_that_is_not_the_smallest_key(self) -> None:
        tie = self.tie(self.one_class)
        self.assertTrue(tie.one_class)
        useless = [set_to("Press/observation/signal", 0, {"deterministic": "lo"})]
        for position, key in enumerate(tie.candidates):
            patches = [useless] * (position > 0) + [self.written(key)]
            a = self.first(self.one_class, patches, H.PREFERENCE)
            self.assertEqual((a.key, a.preference, a.proposers, a.alternative), (
                key, H.Preference(H.LLM, len(patches) - 1), (H.STATISTICAL, H.LLM),
                (1, len(patches) - 1)))
            b = self.first(self.one_class, patches, H.ORDER)
            self.assertEqual((b.key, b.preference), (tie.candidates[0],
                                                     H.Preference(H.CANONICAL_JSON)))
            self.assertEqual(b.alternative, None if position else (1, 0))
            self.assertEqual(a.identification, b.identification)
            self.assertEqual(a.identification, H.Identification(
                len(tie.candidates), tie.candidates, True))

    def test_the_first_of_two_in_the_answers_order(self) -> None:
        document, evidence = toy_start(322)
        self.use(document)
        tie = self.tie(evidence)
        self.assertEqual((len(tie.candidates), tie.one_class), (4, True))
        last, second = tie.candidates[3], tie.candidates[1]
        for statistical in (True, False):
            patches = [self.written(last), self.written(second)]
            step = self.first(evidence, patches, H.PREFERENCE, statistical)
            self.assertEqual((step.key, step.preference), (last, H.Preference(H.LLM, 0)))
            step = self.first(evidence, patches, H.ORDER, statistical)
            self.assertEqual(step.preference, H.Preference(H.CANONICAL_JSON))
            self.assertEqual(step.alternative, None if statistical else (1, 1))

    def test_a_tie_by_coincidence_is_not_broken(self) -> None:
        tie = self.tie(self.coincidence)
        self.assertFalse(tie.one_class)
        own = next(c for c in tie.classes if tie.candidates[0] in c)
        for others in tie.classes:
            if others == own:
                continue
            for key in others:
                step = self.first(self.coincidence, [self.written(key)], H.PREFERENCE)
                self.assertEqual((step.key, step.alternative), (tie.candidates[0], None))
                self.assertEqual(step.identification, H.Identification(
                    len(tie.candidates), tuple(sorted(own)), False))
                self.assertNotEqual(step.preference and step.preference.by, H.LLM)
            if len(own) > 1:                       # a later one inside the group is preferred
                step = self.first(self.coincidence, [self.written(others[0]),
                                                     self.written(sorted(own)[1])], H.PREFERENCE)
                self.assertEqual((step.key, step.preference),
                                 (sorted(own)[1], H.Preference(H.LLM, 1)))

    def test_an_equivalent_one_with_a_lower_weight_is_not_applied(self) -> None:
        """b with one more test that changes no probability: the same signatures, a higher cost."""
        b = self.tie(self.one_class).candidates[0]
        longer = self.written(b) + [split("Press/outcome", 0, atom("lit", "j"),
                                          {"deterministic": "down"})]
        a, = H.read_answer(as_text([longer]), self.lineage).valid
        start = S.start_model(self.document)
        x, y = (S.score_document(start, self.one_class, json.loads(t)) for t in (
            a.document or "", P.apply(self.lineage, self.named[b].operations).text))
        self.assertTrue(S.evidence_equivalent(x, y))
        self.assertLess(x.weight, y.weight)
        for rule in (H.ORDER, H.PREFERENCE):
            step = self.first(self.one_class, [longer], rule)
            self.assertEqual((step.key, step.alternative), (b, None))
            self.assertNotIn(a.key, step.identification.group if step.identification else ())
            step = self.first(self.one_class, [longer], rule, statistical=False)
            self.assertEqual((step.key, step.preference), (a.key, H.Preference(H.NO_PREFERENCE)))


# ── arm L ───────────────────────────────────────────────────────────────────────────────────
class TestNoScore(Checks):
    """Closing-read question 3."""

    def test_the_first_valid_alternative_reads_no_score(self) -> None:
        steps = 0
        for index in range(6):
            document, evidence = toy_start(index) if index % 2 else noisy("G1", index)
            answers: Dict[str, str] = {}
            drawn = Drawn(evidence, document)

            def say(request: Any) -> str:
                return answers.setdefault(request.key(), drawn(request))
            bench = H.Bench(document, evidence)
            for rule, statistical in reversed(ARMS.values()):      # a bench full of scores
                expected = H.search(bench, "x", rule=rule, statistical=statistical,
                                    writer=Writer(say), sample=0)
            self.assertEqual(expected.rule, H.FIRST_VALID)
            names = ("Scorer", "score_document", "better", "weight_order", "evidence_equivalent")
            with contextlib.ExitStack() as closed:
                for module, name in [*itertools.product((H, S), names), (H, "candidates")]:
                    closed.enter_context(mock.patch.object(module, name,
                                                           side_effect=AssertionError))
                run = H.search(H.Bench(document, evidence), "x", rule=H.FIRST_VALID,
                               statistical=False, writer=Writer(lambda r: answers[r.key()]),
                               sample=0)
                with self.assertRaises(AssertionError):
                    H.search(H.Bench(document, evidence), "x", rule=H.ORDER, statistical=False,
                             writer=Writer(always(as_text([[add("p_new")]]), NO)), sample=0)
            self.assertEqual(run, expected)
            steps += len(run.steps)
            for e in run.lineage.entries:
                self.assertEqual(e.stamp.validation, (("selection", "not scored"),))
        self.assertGreater(steps, 5)


# ── when the LLM is asked ───────────────────────────────────────────────────────────────────
class TestAsking(Checks):
    """Closing-read question 4: the exact requests of scripted runs."""

    #: Two patches are needed; T10's tests flag the start and the model between, not the last one.
    BETWEEN = ("G0", 20, "R3:Flip:shifted:-:brim(*,r)")
    #: Two patches again; the tests flag all three models.
    FLAGGED = ("G1", 20, "R3:Swap:shifted:-:tusk(*)")

    def start(self, case: Tuple[str, int, str]) -> Tuple[H.Bench, List[P.Lineage]]:
        """A bench, and the lineages the statistical proposer goes through."""
        base, episodes, name = case
        bench = H.Bench(injections(base)[name], evidence_on(base, episodes))
        steps = self.search(bench, S_ARM, None).steps
        lineages = [bench.lineage]
        for s in steps:
            lineages.append(P.commit(lineages[-1], P.apply(lineages[-1], s.operations),
                                     P.PatchStamp("v", "a test")))
        return bench, lineages

    @staticmethod
    def search(bench: H.Bench, arm: Tuple[str, bool], writer: Optional[Writer], **options: Any
               ) -> H.HybridRun:
        return H.search(bench, "x", rule=arm[0], statistical=arm[1], writer=writer, sample=3,
                        **options)

    def asked(self, bench: H.Bench, arm: str, *answers: str) -> Tuple[H.HybridRun, List[Any]]:
        writer = Writer(always(*answers))
        run = self.search(bench, ARMS[arm], writer)
        self.assertEqual([h for r in run.rounds for h in r.requests],
                         [repair_prompt_hash(q) for q in writer.asked])
        self.assertEqual([a for r in run.rounds for a in r.answers],
                         [*answers, *[answers[-1]] * len(writer.asked)][:len(writer.asked)])
        return run, writer.asked

    def shows(self, asked: Sequence[Any], models: Sequence[P.Lineage]) -> None:
        self.assertEqual([base_of(q).model for q in asked], [H.shown_model(m) for m in models])

    def bad(self, bench: H.Bench, lineages: Sequence[P.Lineage]) -> List[K.Candidate]:
        """Per lineage a statistical candidate that is not better than its model."""
        out = []
        for x in lineages:
            sweep, now = bench.sweep(x), bench.score(x.text)
            out.append(next(p.patch for p in sweep if not S.better(p.score, now)
                            and p.score.contradictions > now.contradictions))
        return out

    def test_the_first_request_of_the_four_arms_is_the_same(self) -> None:
        for base in ("G0", "G1", "G2", "G3"):
            for document in (C.base_document(base), [*injections(base).values()][0]):
                bench = H.Bench(document, evidence_on(base, 20))
                first = [self.asked(bench, arm, NO)[1][0] for arm in ARMS]
                self.assertEqual(len({q.key() for q in first}), 1)
                self.assertEqual(len({json.dumps(repair_messages_of(q)) for q in first}), 1)
                self.assertEqual(first[0], H.proposal_request(
                    bench.lineage, bench.evidence, (), H.flagged(bench.lineage, bench.evidence)))

    def test_a_quiet_null_start_is_asked_once(self) -> None:
        for base in ("G0", "G2", "G3"):
            bench = H.Bench(C.base_document(base), evidence_on(base, 20))
            self.assertIsNone(H.flagged(bench.lineage, bench.evidence))
            bad = as_text([as_written(self.bad(bench, [bench.lineage])[0], bench.lineage,
                                      random.Random(0))])
            for arm in ("LS", "H", "HT"):
                run, asked = self.asked(bench, arm, bad)
                self.shows(asked, [bench.lineage])
                self.assertEqual(asked[0].evidence, H.QUIET)
                self.assertEqual((run.end, run.steps, run.flagged_at_end, run.rounds[0].evidence),
                                 (H.TESTS_QUIET, (), False, None))
            for arm in ARMS:                       # "no repair" is said before the tests' silence
                run, asked = self.asked(bench, arm, NO)
                self.assertEqual((run.end, len(asked), run.steps), (H.NO_REPAIR, 1, ()))
            for arm in ARMS:                       # a round without an answer, and not a second
                run, asked = self.asked(bench, arm, GARBAGE)
                self.assertEqual((run.end, len(asked), run.steps), (H.TESTS_QUIET, 2, ()))

    def test_no_repair_ends_the_asking_for_a_model(self) -> None:
        bench, models = self.start(self.BETWEEN)
        self.assertEqual([H.flagged(m, bench.evidence) is None for m in models],
                         [False, False, True])
        for arm in ("L", "LS"):
            run, asked = self.asked(bench, arm, NO)
            self.shows(asked, models[:1])
            self.assertEqual((run.end, run.steps, run.flagged_at_end), (H.NO_REPAIR, (), True))
        for arm in ("H", "HT"):                    # a statistical patch, a flagged model: again
            run, asked = self.asked(bench, arm, NO)
            self.shows(asked, models[:2])
            self.assertEqual([q.history for q in asked], ["", f"Round 1\n{H.NO_REPAIR_LINE}"])
            self.assertEqual((run.end, len(run.steps), run.flagged_at_end),
                             (H.TESTS_QUIET, 2, False))
            self.assertEqual(run.lineage.text, models[2].text)
        bench, models = self.start(self.FLAGGED)
        self.assertTrue(all(H.flagged(m, bench.evidence) for m in models))
        run, asked = self.asked(bench, "H", NO)
        self.shows(asked, models)
        self.assertEqual((run.end, len(run.steps), run.flagged_at_end), (H.NO_REPAIR, 2, True))
        # the rounds are used and "no repair" holds: "no repair" comes first
        self.assertEqual(len(run.rounds), 3)

    def test_three_rounds(self) -> None:
        """Alternatives that no order rule applies, on a model that the tests keep flagging."""
        bench, models = self.start(self.FLAGGED)
        bad = self.bad(bench, models)
        said = [as_text([as_written(c, m, random.Random(0))]) for c, m in zip(bad, models)]
        line = "Round {}\nnot applied: " + H.summary(bad[0].operations)
        run, asked = self.asked(bench, "LS", said[0])
        self.shows(asked, [models[0]] * 3)
        self.assertEqual([q.history for q in asked], [
            "", line.format(1), line.format(1) + "\n\n" + line.format(2)])
        self.assertEqual((run.end, run.steps, [r.applied for r in run.rounds]),
                         (H.ROUNDS_USED, (), [None] * 3))
        for arm in ("H", "HT"):
            run, asked = self.asked(bench, arm, *said)
            self.shows(asked, models)
            self.assertEqual([q.history for q in asked], ["", line.format(1), line.format(1)
                             + "\n\nRound 2\nnot applied: " + H.summary(bad[1].operations)])
            self.assertEqual((run.end, len(run.steps), run.flagged_at_end),
                             (H.ROUNDS_USED, 2, True))
        for rounds in (0, 1, 2):                   # the limit is the option's
            writer = Writer(always(said[0]))
            run = self.search(bench, ARMS["LS"], writer, rounds=rounds)
            self.assertEqual((len(writer.asked), run.end), (rounds, H.ROUNDS_USED))

    def test_the_first_valid_rule_goes_on_from_what_it_applied(self) -> None:
        """L applies a bad patch, is asked on its result, and never takes one back."""
        bench, models = self.start(self.FLAGGED)
        c = self.bad(bench, models)[0]
        answer = as_text([[{"op": "replace_skill"}], as_written(c, models[0], random.Random(0))])
        writer = Writer(always(answer, NO))
        run = self.search(bench, ARMS["L"], writer)
        after = P.commit(models[0], P.apply(models[0], c.operations), P.PatchStamp("v", "a test"))
        self.assertIsNotNone(H.flagged(after, bench.evidence))
        self.shows(writer.asked, [models[0], after])
        self.assertIn("\napplied: " + H.summary(c.operations), writer.asked[1].history)
        self.assertEqual((run.end, run.lineage.text, len(run.steps)), (H.NO_REPAIR, after.text, 1))
        step = run.steps[0]
        self.assertEqual((step.alternative, step.proposers, step.pool, step.identification,
                          step.preference), ((1, 1), (H.LLM,), 1, None, None))

    def test_one_revise_request_a_round(self) -> None:
        bench, models = self.start(self.BETWEEN)
        good = as_text([as_written(bench.sweep(models[0])[0].patch, models[0], random.Random(0))])
        for arm in ("L", "LS"):
            run, asked = self.asked(bench, arm, GARBAGE)
            self.shows(asked, [models[0]] * 6)
            self.assertEqual([isinstance(q, RepairReviseRequest) for q in asked],
                             [False, True] * 3)
            for first, again in zip(asked[::2], asked[1::2]):
                self.assertEqual(again, H.revise_request(first, GARBAGE,
                                                         H.read_answer(GARBAGE, models[0])))
            self.assertEqual(asked[4].history, f"Round 1\n{H.NOTHING_VALID_LINE}\n\n"
                                               f"Round 2\n{H.NOTHING_VALID_LINE}")
            self.assertEqual((run.end, run.steps), (H.ROUNDS_USED, ()))
            run, asked = self.asked(bench, arm, GARBAGE, NO)     # the revised answer counts
            self.assertEqual((run.end, len(asked), len(run.rounds)), (H.NO_REPAIR, 2, 1))
        run, asked = self.asked(bench, "L", GARBAGE, good, NO)
        self.assertEqual((len(run.steps), run.steps[0].alternative), (1, (1, 0)))
        self.assertEqual([len(r.requests) for r in run.rounds], [2, 1])

    def test_an_applied_answer_is_followed_by_one_on_its_result(self) -> None:
        """The LLM says the statistical patches: LS and H walk the same models, and stop asking
        when the tests are quiet."""
        bench, models = self.start(self.BETWEEN)
        steps = self.search(bench, S_ARM, None).steps
        said = [as_text([as_written(K.Candidate(s.operations), m, random.Random(1))])
                for s, m in zip(steps, models)]
        for arm in ARMS:
            run, asked = self.asked(bench, arm, *said)
            self.shows(asked, models[:2])
            self.assertEqual(asked[1].history,
                             f"Round 1\napplied: {H.summary(steps[0].operations)}")
            self.assertEqual((run.end, run.lineage.text, [r.applied for r in run.rounds]),
                             (H.TESTS_QUIET, models[2].text, [0, 0]))
            self.assertEqual([s.proposers for s in run.steps],
                             [(H.STATISTICAL, H.LLM) if ARMS[arm][1] else (H.LLM,)] * 2)


# ── no answer, limits, stamps ───────────────────────────────────────────────────────────────
class TestEnds(Checks):

    def test_no_answer(self) -> None:
        """Closing-read question 6: at the first request, at a revise request and in the second
        round, after a patch or without one."""
        bench, models = TestAsking().start(TestAsking.BETWEEN)
        steps = TestAsking.search(bench, S_ARM, None).steps
        good = as_text([as_written(K.Candidate(steps[0].operations), models[0],
                                   random.Random(1))])
        for arm, (rule, statistical) in ARMS.items():
            for answers, requests, patches in (
                    ([], [1], 0), ([GARBAGE], [2], 0), ([good], [1, 1], 1),
                    ([good, GARBAGE], [1, 2], 1), ([GARBAGE, GARBAGE], [2, 1], int(statistical))):
                left = list(answers)

                def say(request: Any) -> str:
                    if not left:
                        raise H.NoAnswer("the cap is reached")
                    return left.pop(0)
                writer = Writer(say)
                run = H.search(bench, "x", rule=rule, statistical=statistical, writer=writer,
                               sample=0)
                self.assertEqual((run.end, run.incomplete), (H.INCOMPLETE, "the cap is reached"))
                self.assertEqual([len(r.requests) for r in run.rounds], requests)
                self.assertEqual(len(writer.asked), sum(requests))
                self.assertEqual([a for r in run.rounds for a in r.answers], answers)
                self.assertEqual(len(run.rounds[-1].readings), requests[-1] - 1)
                self.assertIsNone(run.rounds[-1].applied)
                self.assertEqual((len(run.steps), run.lineage.text, run.flagged_at_end),
                                 (patches, models[patches].text, True))
                self.assertEqual(len(run.lineage.entries), patches)

    def test_no_other_exception_is_caught(self) -> None:
        def say(request: Any) -> str:
            raise RuntimeError("a defect")
        document, evidence = toy_start(0)
        with self.assertRaisesRegex(RuntimeError, "a defect"):
            H.search(H.Bench(document, evidence), "x", rule=H.ORDER, statistical=False,
                     writer=Writer(say), sample=0)

    def test_the_limit_of_patches(self) -> None:
        """Records that call for thirteen patches at factor 1."""
        document, evidence = noisy("G3", 0)
        bench = H.Bench(document, evidence)
        whole = H.search(bench, "x", rule=H.ORDER, statistical=True, writer=None, sample=0,
                         factor=1, limit=99)
        self.assertEqual((len(whole.steps), whole.end), (13, H.NOTHING_BETTER))
        cut = H.search(bench, "x", rule=H.ORDER, statistical=True, writer=None, sample=0, factor=1)
        self.assertEqual((cut.steps, cut.end), (whole.steps[:12], H.PATCH_LIMIT))
        self.assertEqual(cut.lineage.entries, whole.lineage.entries[:12])
        writer = Writer(always(NO))
        run = H.search(bench, "x", rule=H.PREFERENCE, statistical=True, writer=writer, sample=0,
                       factor=1)
        self.assertEqual((run.end, len(run.steps)), (H.PATCH_LIMIT, 12))
        self.assertLessEqual(len(writer.asked), 3)
        writer = Writer(always(NO))
        run = H.search(bench, "x", rule=H.ORDER, statistical=True, writer=writer, sample=0, limit=0)
        self.assertEqual((run.end, run.steps, writer.asked), (H.PATCH_LIMIT, (), []))

    def test_the_stamps(self) -> None:
        bench, models = TestAsking().start(TestAsking.BETWEEN)
        steps = TestAsking.search(bench, S_ARM, None).steps
        good = as_text([[{"op": "replace_skill"}], as_written(
            K.Candidate(steps[0].operations), models[0], random.Random(1))])
        before, after = (bench.score(m.text) for m in models[:2])
        weights = tuple((k, f"contradicted {x.contradictions}; ln weight {x.log_weight()[0]:.6f}")
                        for k, x in (("before", before), ("after", after)))
        for arm, (rule, statistical) in ARMS.items():
            run = H.search(bench, "set 7", rule=rule, statistical=statistical,
                           writer=Writer(always(good, NO)), sample=0)
            stamp = run.lineage.entries[0].stamp
            who = "statistical and LLM" if statistical else "LLM"
            self.assertEqual((stamp.source, stamp.evidence, stamp.status), (
                f"pomdp.hybrid, rule {rule}, factor 19, proposed by {who} (round 1, patches[1])",
                "set 7", P.COMMITTED))
            if arm == "L":
                self.assertEqual(stamp.validation, (("selection", "not scored"),))
                continue
            i, p = run.steps[0].identification, run.steps[0].preference
            assert i is not None and p is not None
            chose = p.by + (", patches[1]" if p.by == H.LLM else "")
            self.assertEqual(stamp.validation, weights + (
                ("tie", f"{i.tied} tied, {len(i.group)} in the tie group, "
                        f"{'one class' if i.one_class else 'not one class'}"),
                ("preference", chose)))
            self.assertEqual(len({e.stamp.version for e in run.lineage.entries}), len(run.steps))

    def test_a_prior_too_small_for_a_float(self) -> None:
        """The stamp of a model whose Beta prior is below the smallest float."""
        document = watcher([([], two("p", "hi", "lo"))], parameters={
            "p": (f"1/1{'0' * 400}", "1"), "q": ("1", "1")})
        evidence = evidence_of(document, [seen(SOFT, "hi")] * 20 + [seen(FIRM, "lo")] * 20)
        bench = H.Bench(document, evidence)
        self.assertEqual(bench.score(bench.lineage.text).log_weight()[1], math.inf)
        run = H.search(bench, "x", rule=H.ORDER, statistical=True, writer=None, sample=0, limit=1)
        weight = bench.score(bench.lineage.text).weight
        self.assertEqual(run.lineage.entries[0].stamp.validation[0], (
            "before", f"contradicted 0; ln weight "
                      f"{math.log(weight.numerator) - math.log(weight.denominator):.6f}"))

    def test_refused_options(self) -> None:
        document, evidence = toy_start(0)
        bench = H.Bench(document, evidence)
        plain: Json = {"rule": H.ORDER, "statistical": True, "writer": None, "sample": 0}
        for changed in ({"rule": "best"}, {"rule": H.FIRST_VALID}, {"factor": 2}, {"limit": -1}):
            with self.assertRaises(ValueError):
                H.search(bench, "x", **{**plain, **changed})
        with self.assertRaises(S.InterfaceMismatch):
            H.Bench(C.base_document("G0"), evidence)
        with self.assertRaises(S.GrammarRefused):
            H.Bench({}, evidence)


# ── what the runs share ─────────────────────────────────────────────────────────────────────
#: The runs of the arms on two starts, printed by a fresh process.
STABLE = """
import hashlib
from tests import test_t14_search as T
runs = []
for document, evidence in (T.toy_start(1003), T.noisy('G1', 0)):
    runs += T.all_arms(T.H.Bench(document, evidence), T.Drawn(evidence, document), T.ARMS)
text = '\\n'.join(T.printed(r) for r in runs)
print(sum(len(r.steps) for r in runs), hashlib.sha256(text.encode()).hexdigest())
"""


def printed(run: H.HybridRun) -> str:
    """Every record of a run. `Lineage.triples` is a set, whose own text has no fixed order."""
    lineage = dataclasses.replace(run.lineage, triples=frozenset())
    return repr((dataclasses.replace(run, lineage=lineage), sorted(run.lineage.triples)))


def all_arms(bench: H.Bench, say: Callable[[Any], str], names: Sequence[str]
             ) -> List[H.HybridRun]:
    return [H.search(bench, "x", rule=ARMS[a][0], statistical=ARMS[a][1], writer=Writer(say),
                     sample=0) for a in names]


class TestSharing(Checks):
    """Closing-read question 5."""

    def test_a_shared_bench_changes_nothing(self) -> None:
        """The arms on one bench, in some orders (every order on the first start in the FULL run),
        against a fresh bench for each run."""
        steps = 0
        starts = [toy_start(1000 + i) for i in range(8 if FULL else 5)] + [noisy("G1", 0)] + [
            (d, evidence_on("G1", 20)) for d in [*injections("G1").values()][::9 if FULL else 99]]
        orders = [*itertools.permutations(ARMS)]
        self.assertEqual(len(orders), 24)
        for number, (document, evidence) in enumerate(starts):
            drawn = Drawn(evidence, document, None)
            fresh = {a: all_arms(H.Bench(document, evidence), drawn, [a])[0] for a in ARMS}
            alone = H.search(H.Bench(document, evidence), "x", rule=H.ORDER, statistical=True,
                             writer=None, sample=0)
            for order in orders if FULL and number == 0 else orders[::8]:
                bench = H.Bench(document, evidence)
                self.assertEqual(all_arms(bench, drawn, order), [fresh[a] for a in order])
                self.assertEqual(H.search(bench, "x", rule=H.ORDER, statistical=True, writer=None,
                                          sample=0), alone)
            steps += sum(len(r.steps) for r in fresh.values())
        self.assertGreater(steps, 30)

    def test_one_text_with_other_case_ids(self) -> None:
        """One document, reached by two patches and by one: the sweep of each lineage names its
        own cases, and the request and the scores are the same."""
        found = 0
        for document in [*injections("G1").values()][:6]:
            evidence = evidence_on("G1", 20)
            bench = H.Bench(document, evidence)
            steps = H.search(bench, "x", rule=H.ORDER, statistical=True, writer=None, sample=0
                             ).steps
            if len(steps) < 2:
                continue
            first = P.apply(bench.lineage, steps[0].operations)
            one_by_one = P.commit(bench.lineage, first, P.PatchStamp("v", "a test"))
            one_by_one = P.commit(one_by_one, P.apply(one_by_one, steps[1].operations),
                                  P.PatchStamp("v", "a test"))
            patch = one_after_the_other(bench.lineage, first, steps[1].operations)
            a, = H.read_answer(as_text([patch]), bench.lineage).valid
            at_once = P.commit(bench.lineage, P.apply(bench.lineage, a.operations),
                               P.PatchStamp("v", "a test"))
            self.assertEqual(one_by_one.text, at_once.text)
            self.assertEqual(bench.request(one_by_one, ()), bench.request(at_once, ()))
            self.assertEqual(H.proposal_request(one_by_one, evidence, (), None),
                             H.proposal_request(at_once, evidence, (), None))
            found += one_by_one.live != at_once.live
            for lineage in (one_by_one, at_once):
                own = H.Bench(document, evidence).sweep(lineage)
                self.assertEqual([x.patch for x in bench.sweep(lineage)], [x.patch for x in own])
                for x in own[::25]:
                    P.apply(lineage, x.patch.operations)
            # H takes the two at once and goes on from there, beside the run that took them singly
            for shared in (bench, H.Bench(document, evidence)):
                run = H.search(shared, "x", rule=H.ORDER, statistical=True, sample=0,
                               writer=Writer(always(as_text([patch]))))
                self.assertEqual(run.steps[0].key, a.key)
        self.assertGreater(found, 0)

    def test_a_candidate_of_both_proposers_is_one(self) -> None:
        """Also when the LLM writes the same document with other operations: the operations and the
        key are the statistical candidate's; against the documents of the whole sweep."""
        found: collections.Counter = collections.Counter()
        for index in range(13 if FULL else 7):
            document, evidence = toy_start(2000 + index) if index else noisy("G1", 0)
            bench = H.Bench(document, evidence)
            sweep = bench.sweep(bench.lineage)
            place = {P.apply(bench.lineage, x.patch.operations).text: i
                     for i, x in enumerate(sweep)}
            self.assertEqual(len(place), len(sweep))
            rng = rng_for("G0", "search:both", index)
            node, _, labels, cases = lists_of(document)[-1]
            kinds: Dict[str, List[H.Proposal]] = {}
            for x in sweep:
                kinds.setdefault(kind_of(x.patch), []).append(x)
            for kind, x in [(k, x) for k in sorted(kinds)
                            for x in rng.sample(kinds[k], min(2, len(kinds[k])))]:
                written = as_written(x.patch, bench.lineage, rng)
                there_and_back = [set_to(node, 0, {"deterministic": rng.choice(labels)}),
                                  set_to(node, 0, cases[0]["distribution"]), *written]
                for patch in (written, there_and_back, there_and_back[:1] + written):
                    for a in H.read_answer(as_text([patch]), bench.lineage).valid:
                        pool = H._pool(bench, bench.lineage, True, [a])
                        i = place.get(a.document or "")
                        if i is None:
                            self.assertEqual(pool[:-1], list(sweep))
                            self.assertEqual((pool[-1].patch.operations, pool[-1].statistical,
                                              pool[-1].position), (a.operations, False, 0))
                            found["new"] += 1
                            continue
                        self.assertEqual(len(pool), len(sweep))
                        self.assertEqual(pool[i], dataclasses.replace(sweep[i], position=0))
                        if a.operations != sweep[i].patch.operations:
                            found[f"other operations, {kind.split()[0]}"] += 1
        for name in ("split_case", "set_distribution", "remove_case", "add_effect",
                     "remove_effect", "remove_precondition"):
            self.assertGreater(found[f"other operations, {name}"], 0, found)
        self.assertGreater(found["new"], 5)

    def test_no_result_depends_on_the_hash_seed(self) -> None:
        found = [subprocess.run([sys.executable, "-B", "-c", STABLE], cwd=C.ROOT, text=True,
                                env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                capture_output=True).stdout.split() for seed in ("0", "1", "77")]
        self.assertGreater(int(found[0][0]), 12)
        self.assertEqual(found, [found[0]] * 3)


if __name__ == "__main__":
    unittest.main()
