"""The T12 test corpus: the base models and the stored models (ADR T12, decision 11, "The
generated test space"; gate item 2, "every stored model that loads through `accept`").

Standard library and the repository only. Not a test file. One generator and one walker:

    seed_for(base, purpose, index)   the seed of every random choice of T12's harness
    generated_document(index)        the written document of the small model G<index>, 0 to 11
    base_document(name)              a fresh copy of a base model's written document
    base_model(name)                 the base model loaded by `accept`, every parameter given its
                                     stand-in value (ADR T11, decision 1)
    DEFAULT_BASES, FULL_BASES,       the base models of the default suite and of the opt-in run
    full_run(), bases()              (`MAAOS_T12_FULL=1`)
    stored_documents()               every model object that `accept` loads in the JSON files under
                                     the results of T9 to T11, the spikes and the artifacts, read
                                     from the working tree, not the git index (see its docstring)
    stored_models()                  each of those documents loaded by `accept` (a helper of the T12
                                     tests; one load per document, kept for the process)
    edge_kinds(domain, problem, states)  the edges of `pomdp.structure.edge_set` classified as
                                     written, implicit or confounded (ADR T12 decision 6's report)
    minimal_difference_sets(...),    gate item 11b on one model: the minimal difference sets of
    unexplained_sets(...)            the edge view, and those that hold no listed parent

The twelve generated documents are frozen: their sha256 are pinned in
`tests/test_t12_corpus.py`. A later change of the generator is a recorded deviation.
"""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from shared.skill_ir import DomainIR, ProblemIR
from shared.versioning import ModelVersion

from pomdp.generation import (
    PLACEHOLDER_PROVENANCE,
    PLACEHOLDER_VERSION,
    Stamp,
    accept,
    canonical_key,
)
from pomdp.structure import stand_in_domain
from tests.t11_runs import true_document

ROOT = Path(__file__).resolve().parent.parent
GENERATED = tuple(f"G{i}" for i in range(12))
DOORS = ("jam", "wedge")
DEFAULT_BASES: Tuple[str, ...] = DOORS + GENERATED[:4]
FULL_BASES: Tuple[str, ...] = DOORS + GENERATED
FULL_ENV = "MAAOS_T12_FULL"


def seed_for(base: str, purpose: str, index: int) -> int:
    """The first eight bytes, big-endian, of the sha256 of `t12|<base>|<purpose>|<index>`."""
    digest = hashlib.sha256(f"t12|{base}|{purpose}|{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def full_run() -> bool:
    return os.environ.get(FULL_ENV) == "1"


def bases() -> Tuple[str, ...]:
    return FULL_BASES if full_run() else DEFAULT_BASES


# ── the generator ───────────────────────────────────────────────────────────────────────────
#: The constructs a model MUST have, per index (the design table). It holds only what the
#: variety list needs: each construct of the list in at least two of the twelve, the
#: (D) constructs and the state-dependent outcome in the default bases. Everything a row does not
#: require is drawn from the seed. Codes:
#:   hidden   a hidden fluent predicate        hstatic  a hidden static predicate
#:   types2   a second type                    spre     a static precondition of the driver
#:   sid      a static predicate true of one   link     a static binary predicate over one type
#:            object, read by a case                    (with `pair`)
#:   pair     the mover takes two parameters of the first type
#:   equals   a `parameter = constant` atom    obseq    ... in an observation case
#:   negpre   a negative precondition          wild     a wildcard argument
#:   twocases two conditional outcome cases    twoatoms a case with two atoms
#:   negatom  a negative literal atom          f2case   an outcome case on the observable fluent
#:   outhid   an outcome case on the hidden    obshid   an observation case on the hidden
#:   badeff   the non-nominal outcome has an effect     badfirst the nominal label is not first
#:   gooddel  the nominal outcome deletes (two effects)  hidadd   an effect adds a hidden literal
#:   detbad   a deterministic case to the non-nominal label
#:   bernbad  a Bernoulli whose `then` is the non-nominal label
#:   detcase  a deterministic conditional outcome case
#:   detlast  a deterministic last outcome case after a conditional Bernoulli case
#:   shared   a named parameter in two cases   twopos   a skill with two positive preconditions
#:   twoobs   two skills with observation cases
#:   obswrite the driver's observation case tests the literal its nominal outcome adds
_REQUIRED: Tuple[FrozenSet[str], ...] = tuple(frozenset(row.split()) for row in (
    "hidden equals twocases twoatoms negatom f2case outhid badeff hidadd detbad obswrite",
    "hstatic equals twocases twoatoms f2case outhid obshid gooddel badfirst wild",
    "types2 sid twocases f2case negatom badeff detlast bernbad twoobs negpre",
    "hidden link twocases f2case shared obshid obseq twopos detcase hidadd",
    "types2 spre wild negpre detbad twoobs f2case obswrite",
    "hstatic f2case outhid gooddel badfirst detlast bernbad twopos",
    "hidden sid f2case obshid shared pair",
    "types2 hidden link f2case obseq obswrite",
    "", "", "", "",
))

# Neutral made-up names; no word of them occurs in the door models (a test checks it).
_TYPES = ("kib", "mor", "tav", "zel")
_PREDICATES = ("lum", "rask", "vey", "quell", "brim", "tusk", "fen", "nib")
_DRIVERS = ("Tweak", "Nudge", "Coax")
_MOVERS = ("Spin", "Swap", "Flip")
_LOOKERS = ("Peek", "Scan", "Sniff")
_CHANNELS = ("signal", "chime")
_SYMBOLS = (("quiet", "blip"), ("hush", "ping"))
_GOOD = ("took", "landed", "held")
_BAD = ("slid", "missed", "skipped")


def _lit(name: str, *args: str) -> Dict[str, Any]:
    return {"name": name, "args": list(args)}


def _eff(name: str, args: Tuple[str, ...], positive: bool) -> Dict[str, Any]:
    return {"predicate": _lit(name, *args), "positive": positive}


def _pick(rng: random.Random, pool: Tuple[str, ...], k: int) -> List[str]:
    """`k` distinct names of `pool`, in a seeded order (no set iteration)."""
    names = list(pool)
    rng.shuffle(names)
    return names[:k]


def _coin(rng: random.Random, required: bool = False, weight: int = 2) -> bool:
    """True when required, else with probability 1/weight (one draw either way)."""
    drawn = rng.randrange(weight) == 0
    return required or drawn


def _split(rng: random.Random, features: List[str], n: int, extra: bool) -> List[List[str]]:
    """`n` conditions over pairwise disjoint features, one atom each, and a second atom on the
    first condition when `extra` and a feature is left. Disjoint conditions never contradict each
    other (so two of them can hold together) and none implies another (so none is shadowed)."""
    order = list(features)
    rng.shuffle(order)
    groups = [[order[i]] for i in range(n)]
    if extra and n < len(order):
        groups[0].append(order[n])
    rng.shuffle(groups)
    return groups


def _distributions(rng: random.Random, pool: List[str], finals: List[str], n: int,
                   cond_need: List[str], any_need: List[str], final_fixed: Optional[str]
                   ) -> Tuple[List[str], str]:
    """`n` conditional distributions and a final one, pairwise different, holding the needs."""
    conds: List[str] = []
    for d in cond_need:
        if d not in conds:
            conds.append(d)
    final = final_fixed
    for d in any_need:
        if d in conds or d == final:
            continue
        if final is None and d in finals:
            final = d
        else:
            conds.append(d)
    if final is None:
        final = rng.choice(tuple(f for f in finals if f not in conds))
    rest = [d for d in pool if d not in conds and d != final]
    rng.shuffle(rest)
    conds += rest[:n - len(conds)]
    if len(conds) != n:
        raise AssertionError("design table asks for more distributions than the list holds")
    rng.shuffle(conds)
    return conds, final


def generated_document(index: int, beyond: bool = False) -> Dict[str, Any]:  # noqa: C901
    """The written document of `G<index>`, in the form `tests.t9_curves.written` gives.

    One `random.Random(seed_for(f"G{index}", "model", 0))`; no build-test-redraw loop and no
    other seed. The design table `_REQUIRED` forces the constructs of its row; every choice it
    does not force is drawn: the names; a second type and its use; whether there is a hidden
    predicate and of which kind and type; the static predicate's role; the identity test
    (`equals` or a static atom); the parameters of the mover and the number of skills; the
    preconditions; the number of conditional cases, which features they test, their signs, one
    or two atoms; the distributions and the form of the last case; the order of the outcomes;
    the effects of both outcomes; whether the driver observes what it writes; which skills
    carry observation cases and their cases; `init`,
    the rewards and the discount.

    Roles. `F1` over the first type holds the goal `F1(g)` and is written by the driver `A(x)`;
    `F2` (over the first type, or with the second type's one object) is written by the mover
    `B` and read by the cases; the third state predicate is the hidden `H` or an observable
    `F3`; the static predicate `S` is a precondition, an identity test or a binary `link` that
    the mover requires. The optional looker `C(x)` has no effect.

    Valid by construction: every choice is among options the rules of `shared.skill_ir` and of
    `pomdp.generation` (rules, G1 to G3) allow. Bounded by construction: the first type has two
    objects (`g`, `c`), the second one (`k`); at most three state predicates of at most two
    ground literals each, so at most six ground state literals and 2^6 = 64 literal states.

    Live by construction (the design argument; the tests check it on the twelve):
    - The case features (`F2`, `H`, the identity test) vary independently over the states
      where a skill applies: `B` sets `F2` for either object without reading `H`, every hidden
      ground literal has a prior, `x` ranges over both objects. A feature a skill writes, or
      fixes by a precondition, is not used in that skill's ordinary observation cases (after
      the step its value depends on the outcome, so a combination with another feature may
      never occur and its case would be dead); nor is the identity test in a skill that
      requires `F1(x)` (a goal state is not executed, so such a skill runs on `c` only).
    - The one exception keeps that property: when the driver observes what it writes
      (`obswrite`, required by the table or drawn), its observation list is exactly one
      condition, the single atom `F1(x)` of either sign, then the default case. Nothing can
      shadow it; `F1(x)` is false before some step and true after the nominal outcome, so the
      selected case differs between the two slices; and the driver's list then always holds a
      Bernoulli case, so the channel symbols depend on the drawn outcome (the joint of successor
      and symbols is not a product of its marginals).
    - The conditions of one list use pairwise disjoint features: each can hold, none implies
      another, two can hold together (the order decides), and the default case is reached.
    - The distributions of one list are pairwise different, so every selected case changes
      the step; a case on `H` makes the hidden predicate matter.
    - Every distribution of the driver gives its nominal outcome positive probability when the
      looker requires `F1(x)`, so `F1(x)` is reachable with every feature value.
    - `B` applies at reset and changes the state; the goal literal is absent from `init`.

    With `beyond` (ADR T13, decision 12) an index above 11 is accepted too, with an empty design
    row: everything is drawn from its seed. The pinned twelve do not depend on it. This function
    returns a document only and knows no data set: which indices belong to a validation or a final
    set, and the token that opens one, are checked in `tests/t13_data.py` (`generated_model`).
    """
    if not isinstance(index, int) or isinstance(index, bool) or index < 0 \
            or (index >= len(_REQUIRED) and not beyond):
        raise ValueError(f"no generated model G{index}; the indices are "
                         f"{'0 and above' if beyond else '0 to 11'}")
    req = _REQUIRED[index] if index < len(_REQUIRED) else frozenset()
    rng = random.Random(seed_for(f"G{index}", "model", 0))

    # Names.
    t1, t2 = _pick(rng, _TYPES, 2)
    g, c = (f"{t1}{n}" for n in _pick(rng, ("1", "2"), 2))
    k = f"{t2}1"
    f1, f2, third, s = _pick(rng, _PREDICATES, 4)
    channel = rng.choice(_CHANNELS)
    quiet, loud = rng.choice(_SYMBOLS)
    driver, mover, looker = rng.choice(_DRIVERS), rng.choice(_MOVERS), rng.choice(_LOOKERS)
    good, bad = rng.choice(_GOOD), rng.choice(_BAD)
    x = rng.choice(("u", "w"))
    y, r = "v", "r"
    q_out, q_obs, q_prior = "kappa", "sigma", "zeta"

    # Structure.
    types2 = _coin(rng, "types2" in req)
    if "hstatic" in req:
        hidden: Optional[str] = "static"
    elif req & {"hidden", "hidadd"}:
        hidden = "fluent"
    else:
        free_static = not req & {"spre", "sid", "link"}
        kinds = ("fluent", "static") if free_static else ("fluent",)
        drawn = rng.choice(kinds + (None,))
        hidden = rng.choice(kinds) if req & {"outhid", "obshid"} else drawn
    if "link" in req:
        srole: Optional[str] = "link"
    elif "sid" in req:
        srole = "id"
    elif "spre" in req:
        srole = "pre"
    else:
        srole = None if hidden == "static" else rng.choice((None, "pre", "id", "link"))
    if req & {"equals", "obseq"}:
        ident: Optional[str] = "equals"
    elif srole == "id":
        ident = "sid"
    else:
        ident = rng.choice((None, "equals"))
    if ident == "equals" and srole == "id":
        srole = None
    pair = srole == "link" or _coin(rng, "pair" in req, 3)
    b_t2 = types2 and not pair and _coin(rng)
    h_on_t2 = hidden is not None and types2 and _coin(rng)
    n_skills = 3 if req & {"twopos", "twoobs"} or _coin(rng) else 2
    obswrite = _coin(rng, "obswrite" in req, 3)

    def f2a(arg: str) -> Tuple[str, ...]:
        return (arg, k) if types2 else (arg,)

    h_args = (k,) if h_on_t2 else (x,)
    s_true = (g, c) if srole == "pre" else ((rng.choice((g, c)),) if srole == "id" else ())

    def atom(feature: str, positive: bool) -> Dict[str, Any]:
        if feature == "ID" and ident == "equals":
            return {"equals": [x, c]}
        name, args = {"F2": (f2, f2a(x)), "H": (third, h_args), "ID": (s, (x,))}[feature]
        return {"literal": _lit(name, *args), "positive": positive}

    # The looker's preconditions come first: they decide whether the driver may fail for sure.
    c_pre: List[Dict[str, Any]] = []
    if n_skills == 3:
        options: List[List[Dict[str, Any]]] = [[]]
        if "detbad" not in req:
            options += [[_lit(f1, x)], [_lit(f1, x), _lit(f2, *f2a(x))]]
        if srole == "pre":
            options.append([_lit(s, x)])
        c_pre = (options[2] if "twopos" in req else rng.choice(tuple(options)))
    c_reads_f1 = any(p["name"] == f1 for p in c_pre)

    # The driver A(x): conditions.
    features = ["F2"] + (["H"] if hidden else []) + (["ID"] if ident else [])
    need = [f for f, code in (("F2", "f2case"), ("H", "outhid"), ("ID", "equals"))
            if code in req and f in features and not (f == "ID" and "obseq" in req)]
    least = max(1 if need or req & {"detbad", "detlast", "detcase", "shared"} else 0,
                min(len(need), 2))
    n = 2 if "twocases" in req else max(least, rng.choice((0, 1, 1, 2)))
    n = min(n, len(features))
    extra_a = n < len(features) and n >= 1 and (_coin(rng, "twoatoms" in req) or len(need) > n)
    chosen = need + [f for f in features if f not in need]
    groups = _split(rng, chosen[:n + (1 if extra_a else 0)], n, extra_a)
    conditions = [[atom(f, _coin(rng)) for f in grp] for grp in groups]
    if "negatom" in req and not any(not a.get("positive", True) for cond in conditions
                                    for a in cond if "literal" in a):
        first = next(a for cond in conditions for a in cond if "literal" in a)
        first["positive"] = False

    # The driver: distributions.
    det_good, det_bad, bern_gb, bern_bg = "det_good", "det_bad", "bern_gb", "bern_bg"
    pool = [det_good, bern_gb, bern_bg] + ([] if c_reads_f1 else [det_bad])
    cond_need: List[str] = []
    any_need: List[str] = []
    final_fixed = None
    if "detbad" in req:
        cond_need.append(det_bad)
    if "detlast" in req:
        final_fixed = det_good
        cond_need.append(bern_bg if "bernbad" in req else rng.choice((bern_gb, bern_bg)))
    if "detcase" in req:
        cond_need.append(rng.choice((det_good, det_bad) if det_bad in pool else (det_good,)))
    if "bernbad" in req:
        any_need.append(bern_bg)
    if "shared" in req:
        any_need += [bern_gb, bern_bg]
    has_bern = any(d in (bern_gb, bern_bg) for d in cond_need + any_need)
    finals = ([det_good, bern_gb, bern_bg] if n and (has_bern or not obswrite)
              else [bern_gb, bern_bg])
    conds, final = _distributions(rng, pool, finals, n, cond_need, any_need, final_fixed)
    form = {det_good: {"deterministic": good}, det_bad: {"deterministic": bad},
            bern_gb: {"bernoulli": {"p": {"parameter": q_out}, "then": good, "else": bad}},
            bern_bg: {"bernoulli": {"p": {"parameter": q_out}, "then": bad, "else": good}}}
    outcome_cases = [{"when": cond, "distribution": form[d]} for cond, d in zip(conditions, conds)]
    outcome_cases.append({"when": [], "distribution": form[final]})

    # The driver: effects, preconditions.
    obs_needs_a = "twoobs" in req and not (hidden or ident)
    good_effects = [_eff(f1, (x,), True)]
    if _coin(rng, "gooddel" in req, 3) and not obs_needs_a:
        good_effects.append(_eff(f2, f2a(x), False))
    bad_options = [[]]
    if hidden == "fluent":
        bad_options.append([_eff(third, h_args, True)])
    if not obs_needs_a:
        bad_options.append([_eff(f2, f2a(x), False)])
    if not hidden:
        bad_options.append([_eff(third, (x,), True)])
    if "hidadd" in req:
        bad_effects = bad_options[1]
    elif "badeff" in req:
        bad_effects = rng.choice(tuple(bad_options[1:]))
    else:
        bad_effects = rng.choice(tuple(bad_options))
    outcomes = [{"label": good, "effects": good_effects}, {"label": bad, "effects": bad_effects}]
    if _coin(rng, "badfirst" in req):
        outcomes.reverse()
    wild_on_a = _coin(rng) if "wild" in req else _coin(rng, False, 4)
    a_neg: List[Dict[str, Any]] = []
    if wild_on_a:
        a_neg = [_lit(f1, "*")]
    elif _coin(rng, "negpre" in req):
        a_neg = [_lit(f1, x)]
    skill_a: Dict[str, Any] = {"name": driver, "parameters": [x], "parameter_types": [t1],
                               "preconditions": [_lit(s, x)] if srole == "pre" else [],
                               "effects": [], "outcome_label": good}
    if a_neg:
        skill_a["negative_preconditions"] = a_neg
    skill_a["outcomes"] = outcomes
    skill_a["outcome_cases"] = outcome_cases

    # The mover B: sets F2 for either object, never reads or writes H.
    if pair:
        b_params, b_types, target = [x, y], [t1, t1], y
    elif b_t2:
        b_params, b_types, target = [x, r], [t1, t2], x
    else:
        b_params, b_types, target = [x], [t1], x
    f2_target = (x, r) if b_t2 else f2a(target)
    wild_on_b = ("wild" in req and not wild_on_a) or _coin(rng, False, 4)
    b_effects = []
    if wild_on_b:
        b_effects.append(_eff(f2, ("*",) + f2_target[1:], False))
    elif pair:
        b_effects.append(_eff(f2, f2a(x), False))
    b_effects.append(_eff(f2, f2_target, True))
    if not hidden and _coin(rng):
        b_effects.append(_eff(third, (x,), False))
    if srole == "link":
        b_pre = [_lit(s, x, y)]
    elif srole == "pre" and _coin(rng):
        b_pre = [_lit(s, x)]
    else:
        b_pre = []
    skill_b: Dict[str, Any] = {"name": mover, "parameters": b_params, "parameter_types": b_types,
                               "preconditions": b_pre, "effects": b_effects,
                               "outcome_label": "shifted"}

    skills = [skill_a, skill_b]
    if n_skills == 3:
        skills.append({"name": looker, "parameters": [x], "parameter_types": [t1],
                       "preconditions": c_pre, "effects": [], "outcome_label": "looked"})

    # Observation cases: features a skill neither writes nor fixes by a precondition.
    def writes(skill: Dict[str, Any], name: str) -> bool:
        effects = list(skill["effects"]) + [e for o in skill.get("outcomes", [])
                                            for e in o["effects"]]
        return any(e["predicate"]["name"] == name for e in effects)

    def obs_features(skill: Dict[str, Any]) -> List[str]:
        fixed = {p["name"] for p in skill["preconditions"]}
        out = []
        if not writes(skill, f2) and f2 not in fixed:
            out.append("F2")
        if hidden and not writes(skill, third):
            out.append("H")
        if ident and f1 not in fixed:     # F1(g) is the goal: a skill requiring F1(x) runs on c only
            out.append("ID")
        return out

    forms_all = [{"deterministic": loud}, {"deterministic": quiet},
                 {"bernoulli": {"p": {"parameter": q_obs}, "then": loud, "else": quiet}},
                 {"bernoulli": {"p": {"parameter": q_obs}, "then": quiet, "else": loud}}]
    obs_params_used = False
    if obswrite:
        # The driver reports on the literal its nominal outcome adds, read after the step: the
        # case it selects on the successor differs from the one on the state before, and with
        # the Bernoulli its list holds, the observation depends on the outcome. A single
        # condition before the default case, so no other condition can shadow it.
        forms = list(forms_all)
        rng.shuffle(forms)
        written_case = [{"when": [{"literal": _lit(f1, x), "positive": _coin(rng)}],
                         "distribution": forms[0]},
                        {"when": [], "distribution": forms[1]}]
        obs_params_used = any("bernoulli" in case["distribution"] for case in written_case)
        skill_a["observation_cases"] = {channel: written_case}
    capable = [sk for sk in skills if obs_features(sk) and not (obswrite and sk is skill_a)]
    if "obshid" in req or (hidden and not any("H" in grp for grp in groups)):
        must_h = True
    else:
        must_h = False
    wanted = 2 if "twoobs" in req else rng.choice((1, 1, 2))
    if obswrite:
        wanted = max(wanted - 1, 1 if must_h or "obseq" in req else 0)
    order = list(capable)
    rng.shuffle(order)
    order.sort(key=lambda sk: (must_h and "H" not in obs_features(sk),
                               "obseq" in req and "ID" not in obs_features(sk)))
    lookers = order[:min(wanted, len(order))]
    if "twoobs" in req and len(lookers) + (1 if obswrite else 0) < 2:
        raise AssertionError("design table asks for two observing skills the model cannot have")
    twoatoms_left = "twoatoms" in req and not extra_a
    for j, sk in enumerate(lookers):
        feats = obs_features(sk)
        need_o = [f for f, flag in (("H", must_h and j == 0), ("ID", "obseq" in req and j == 0))
                  if flag and f in feats]
        m = max(len(need_o), rng.choice(tuple(range(1, min(2, len(feats)) + 1))))
        extra_o = m < len(feats) and _coin(rng, twoatoms_left and j == 0, 3)
        chosen_o = need_o + [f for f in feats if f not in need_o]
        conds_o = [[atom(f, _coin(rng)) for f in grp]
                   for grp in _split(rng, chosen_o[:m + (1 if extra_o else 0)], m, extra_o)]
        forms = list(forms_all)
        rng.shuffle(forms)
        listed = [{"when": cond, "distribution": forms[i]} for i, cond in enumerate(conds_o)]
        listed.append({"when": [], "distribution": forms[len(conds_o)]})
        obs_params_used = obs_params_used or any("bernoulli" in case["distribution"]
                                                 for case in listed)
        sk["observation_cases"] = {channel: listed}

    # Predicates, in a drawn order.
    predicates = [{"name": f1, "param_types": [t1], "fluent": True},
                  {"name": f2, "param_types": [t1, t2] if types2 else [t1], "fluent": True}]
    if hidden:
        predicates.append({"name": third, "param_types": [t2] if h_on_t2 else [t1],
                           "fluent": hidden == "fluent", "observable": False})
    else:
        predicates.append({"name": third, "param_types": [t1], "fluent": True})
    if srole:
        predicates.append({"name": s, "param_types": [t1, t1] if srole == "link" else [t1],
                           "fluent": False})
    rng.shuffle(predicates)

    # The problem.
    init = [_lit(s, o) for o in s_true]
    if srole == "link":
        links = [(c, g), (g, c)] + [pr for pr in ((g, g), (c, c)) if _coin(rng)]
        init = [_lit(s, *pr) for pr in links]
    if not hidden:
        init += [_lit(third, o) for o in (g, c) if _coin(rng)]
    hidden_prior = []
    if hidden:
        for target_obj in ((k,) if h_on_t2 else (g, c)):
            hidden_prior.append({"literal": _lit(third, target_obj),
                                 "p": {"parameter": q_prior}})
    uses_q_out = any("bernoulli" in case["distribution"] for case in outcome_cases)
    parameters = sorted([q for q, used in ((q_out, uses_q_out), (q_obs, obs_params_used),
                                           (q_prior, bool(hidden))) if used])
    constant = {g: _coin(rng), c: ident == "equals" or _coin(rng), k: True}
    objects = sorted([(g, t1), (c, t1)] + ([(k, t2)] if types2 else []))

    domain: Dict[str, Any] = {"name": f"t12-g{index}", "model_version": PLACEHOLDER_VERSION,
                              "types": [t1, t2] if types2 else [t1],
                              "predicates": predicates, "skills": skills}
    consts = [{"name": o, "type": t} for o, t in objects if constant[o]]
    if consts:
        domain["constants"] = consts
    if parameters:
        domain["parameters"] = [{"name": q, "prior": {"beta": ["1", "1"]}} for q in parameters]
    domain["observation_channels"] = [{"name": channel, "symbols": [quiet, loud]}]
    domain["provenance"] = dict(PLACEHOLDER_PROVENANCE)
    problem = {
        "name": f"t12-g{index}-task",
        "domain": domain["name"],
        "objects": [{"name": o, "type": t} for o, t in objects if not constant[o]],
        "init": init,
        "hidden_prior": hidden_prior,
        "goal": [_lit(f1, g)],
        "rewards": {"step": rng.choice(("-1/20", "-1/25")), "goal": "1",
                    "skills": {driver: "-1/50"} if _coin(rng) else {}},
        "discount": rng.choice(("19/20", "9/10")),
    }
    return {"domain": domain, "problem": problem}


# ── the base models ─────────────────────────────────────────────────────────────────────────
def base_document(name: str) -> Dict[str, Any]:
    """A fresh copy of the written document of a base model: a door model or `G0` to `G11`."""
    if name in DOORS:
        return true_document(name)
    if name in GENERATED:
        return generated_document(int(name[1:]))
    raise ValueError(f"unknown base model {name!r}")


def _stamp(name: str) -> Stamp:
    return Stamp(ModelVersion(0, f"t12-{name}"), f"the T12 base model {name}")


def base_model(name: str) -> Tuple[DomainIR, ProblemIR]:
    """The base model loaded by `accept`, every parameter given its stand-in value."""
    domain, problem = accept(base_document(name), _stamp(name))
    return stand_in_domain(domain), problem


# ── the stored models ───────────────────────────────────────────────────────────────────────
#: A closed list of roots. The three results directories hold the outputs of phases T9 to T11,
#: which are closed, so no later phase moves their part of the count; the spikes and the
#: artifact directories are not closed by that argument (a later phase that adds a model file
#: under one of them moves the count, and the pin with it).
STORED_ROOTS = ("docs/thesis/results/t9", "docs/thesis/results/t10", "docs/thesis/results/t11",
                "docs/thesis/spikes", "domains/*/artifacts", "tests/pomdp_artifacts")
_STORED_STAMP = Stamp(ModelVersion(0, "t12-stored"), "a stored model read by the T12 corpus")

#: How a stored candidate was first found: an object of the file, an object inside a string
#: value that is whole JSON, or an object found by scanning a string value that is not.
OBJECT, STRING, SCAN = "object", "string", "scan"
_DECODER = json.JSONDecoder()


def is_walked(path: str) -> bool:
    """Whether a repository-relative POSIX path is read by the stored-model walk: a `.json` or
    `.jsonl` file below one of `STORED_ROOTS`."""
    if not path.endswith((".json", ".jsonl")):
        return False
    parts = path.split("/")
    for root in STORED_ROOTS:
        steps = root.split("/")
        if len(parts) > len(steps) and all(fnmatch.fnmatchcase(part, step)
                                           for part, step in zip(parts, steps)):
            return True
    return False


def _stored_paths() -> List[str]:
    paths = []
    for pattern in STORED_ROOTS:
        for root in sorted(ROOT.glob(pattern)):
            for path in root.rglob("*"):
                relative = path.relative_to(ROOT).as_posix()
                if path.is_file() and is_walked(relative):
                    paths.append(relative)
    return sorted(set(paths))


def _candidates(value: Any, out: List[Tuple[str, Dict[str, Any]]], kind: str = OBJECT) -> None:
    """Every object with object-valued `domain` and `problem`, at any depth, and the same inside
    string values: a string that is whole JSON is parsed; any other string is scanned for every
    JSON object it holds (`raw_decode` at each `{`, continuing after the end of a decoded one)."""
    if isinstance(value, dict):
        if isinstance(value.get("domain"), dict) and isinstance(value.get("problem"), dict):
            out.append((kind, value))
        for v in value.values():
            _candidates(v, out, kind)
    elif isinstance(value, list):
        for v in value:
            _candidates(v, out, kind)
    elif isinstance(value, str) and "{" in value:
        try:
            whole = json.loads(value)
        except ValueError:
            start = value.find("{")
            while start >= 0:
                try:
                    found, end = _DECODER.raw_decode(value, start)
                except ValueError:
                    start = value.find("{", start + 1)
                    continue
                _candidates(found, out, SCAN if kind == OBJECT else kind)
                start = value.find("{", end)
        else:
            _candidates(whole, out, STRING if kind == OBJECT else kind)


@lru_cache(maxsize=1)
def _stored() -> Tuple[Tuple[str, str, str], ...]:
    seen = set()
    kept: List[Tuple[str, str, str]] = []
    for path in _stored_paths():
        text = (ROOT / path).read_text(encoding="utf-8")
        values = ([json.loads(line) for line in text.splitlines() if line.strip()]
                  if path.endswith(".jsonl") else [json.loads(text)])
        found: List[Tuple[str, Dict[str, Any]]] = []
        for value in values:
            _candidates(value, found)
        for number, (kind, candidate) in enumerate(found):
            key = canonical_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            try:
                accept(candidate, _STORED_STAMP)
            except Exception:  # noqa: BLE001 - whatever the loader refuses is not a model
                continue
            kept.append((f"{path}#{number}", key, kind))
    return tuple(kept)


def stored_documents() -> List[Tuple[str, Dict[str, Any]]]:
    """The stored models of the phases before T12 (gate item 2). Exactly: every JSON object with
    object-valued `domain` and `problem`, found directly or inside a string value (whole JSON, or
    scanned for the JSON objects it holds) of a `.json` / `.jsonl` file under `STORED_ROOTS`,
    that `pomdp.generation.accept` loads, de-duplicated by bytes (`canonical_key`), in sorted
    path order, named `<relative path>#<position among the file's candidates>`. The walk reads
    the working tree, not the git index: today the tracked files give the same list, but an
    untracked or modified JSON file under a root would change the list and the count on that
    machine. Not included: models held in Python sources, and models that would be rebuilt by
    applying stored patches. Read-only; fresh copies."""
    return [(name, json.loads(key)) for name, key, _ in _stored()]


#: The stamp the stored models are loaded with; `accept` stamps every document it loads.
STORED_STAMP = Stamp(ModelVersion(0, "t12-stored"), "a stored model loaded for the T12 tests")


@lru_cache(maxsize=1)
def _stored_models() -> Tuple[Tuple[str, DomainIR, ProblemIR], ...]:
    return tuple((name, *accept(document, STORED_STAMP)) for name, document in stored_documents())


def stored_models() -> List[Tuple[str, DomainIR, ProblemIR]]:
    """`stored_documents()`, each loaded by `accept` with `STORED_STAMP`, in the same order. The
    IR records are frozen, so the list is shared and the loads are made once per process."""
    return list(_stored_models())


def edge_kinds(domain: DomainIR, problem: ProblemIR,
               states: List[Any]) -> Dict[str, List[Tuple[str, str, str]]]:
    """The edges of `pomdp.structure.edge_set` over `states` and every ground action, by kind
    (ADR T12, decision 6; a report, not a threshold): `written`, a grounding of a written atom
    of the target (the precondition patterns for `applicable`; those and the outcome cases'
    atoms for `change:<literal>`; the channel's case atoms for `obs:<channel>`); `implicit`, the
    changed literal itself; `confounded`, neither. Read from the IR, not from `pomdp.graph`."""
    from pomdp.ground import Grounding, literal_text, resolve
    from pomdp.structure import APPLICABLE, CHANGE, OBSERVATION, edge_set
    from shared.skill_ir import LiftedLiteral

    valued = stand_in_domain(domain)
    g = Grounding(valued, problem)
    actions = {a.name: a for a in g.actions}
    edges = edge_set(valued, problem, states, sorted(actions))

    def grounded(pattern: Any, binding: Dict[str, str]) -> set:
        return {literal_text(lit) for lit in g.all_groundings(str(pattern.name),
                                                              resolve(pattern, binding))}

    def written(name: str, target: str) -> set:
        action = actions[name]
        skill, binding = g.skill_of(action), g.binding(action)
        pre = set().union(*(grounded(p, binding) for p in tuple(skill.preconditions)
                            + tuple(skill.negative_preconditions)))
        if target == APPLICABLE:
            return pre
        if target.startswith(CHANGE):
            return pre.union(*(grounded(a.predicate, binding) for c in skill.outcome_cases
                               for a in c.when if isinstance(a, LiftedLiteral)))
        channel = target[len(OBSERVATION):]
        return set().union(*(grounded(a.predicate, binding) for co in skill.observation_cases
                             if co.channel == channel for c in co.cases for a in c.when
                             if isinstance(a, LiftedLiteral)))

    out: Dict[str, List[Tuple[str, str, str]]] = {"written": [], "implicit": [],
                                                  "confounded": []}
    for edge in sorted(edges):
        name, target, parent = edge
        if parent in written(name, target):
            out["written"].append(edge)
        elif target == CHANGE + parent:
            out["implicit"].append(edge)
        else:
            out["confounded"].append(edge)
    return out


# ── item 11b: the listed parents against the edge view (moved from `tests/test_t12_labels.py`) ─
def minimal_difference_sets(domain: DomainIR, problem: ProblemIR, states: List[Any]
                            ) -> Dict[Tuple[str, str], Tuple[FrozenSet[str], ...]]:
    """Per (ground action name, target): the minimal difference sets of the edge view, as
    `pomdp.structure.edge_set` computes them (`_View` values, `minimal_sets`), on `states`,
    each set as literal texts. The old side of gate item 11b; reads no `pomdp.graph`."""
    from pomdp.ground import literal_text
    from pomdp.structure import _View, minimal_sets
    view = _View(domain, problem)
    texts = [frozenset(literal_text(lit) for lit in s) for s in states]
    out: Dict[Tuple[str, str], Tuple[FrozenSet[str], ...]] = {}
    for a in view.g.actions:
        rows = [view.values(s, a.name) for s in states]
        for target in view.targets():
            values = [r[target] for r in rows]
            differences = {texts[i] ^ texts[j] for i in range(len(values))
                           for j in range(i + 1, len(values)) if values[i] != values[j]}
            out[(a.name, target)] = tuple(minimal_sets(differences))
    return out


def unexplained_sets(domain: DomainIR, problem: ProblemIR,
                     minimal: Dict[Tuple[str, str], Tuple[FrozenSet[str], ...]],
                     empty: Optional[Tuple[str, str]] = None) -> List[Tuple[str, str]]:
    """The (ground action name, target) of every minimal set of `minimal` that holds no parent
    `pomdp.graph.listed_parents` lists for the target, one entry per such set; with `empty`,
    the list of that one key is taken as empty (the negative control)."""
    from pomdp.graph import build_graph, listed_parents
    from pomdp.ground import Grounding, literal_text
    graph = build_graph(domain, problem)
    g = Grounding(domain, problem)
    actions = {a.name: a for a in g.actions}
    out: List[Tuple[str, str]] = []
    for (action, target), sets in minimal.items():
        listed = (frozenset() if (action, target) == empty
                  else frozenset(literal_text(lit) for lit in
                                 listed_parents(graph, g, actions[action], target)))
        out += [(action, target) for s in sets if not s & listed]
    return out


# ── S2a: the generated operations (ADR T12 decision 11, "Candidates", "Sequences") ──────────
#: The nine operation kinds on a decision list, in the order of decision 7's table.
LIST_KINDS = ("split_case", "merge_cases", "narrow_case", "widen_case", "set_distribution",
              "add_case", "remove_case", "restore_case", "move_case")
#: Default and opt-in budgets of decision 11: accepted, refused, candidates looked at.
SAMPLE_DEFAULT = (12, 4, 200)
SAMPLE_FULL = (400, 40, 20_000)
SEQUENCES_DEFAULT = 10
SEQUENCES_FULL = 200
#: The stamp of every patch the harness commits.
HARNESS_STAMP_SOURCE = "the T12 harness"


def sample_budget() -> Tuple[int, int, int]:
    return SAMPLE_FULL if full_run() else SAMPLE_DEFAULT


def sequence_count() -> int:
    return SEQUENCES_FULL if full_run() else SEQUENCES_DEFAULT


def grounded(domain: DomainIR, problem: ProblemIR) -> Tuple[Any, Any]:
    """The graph and the grounding of ONE loaded pair (ADR T12, Amendment 4: the evaluation
    checks only the two names, which a candidate shares with its base)."""
    from pomdp.graph import build_graph
    from pomdp.ground import Grounding
    return build_graph(domain, problem), Grounding(domain, problem)


@lru_cache(maxsize=None)
def candidate_literals(base: str, skill: str) -> Tuple[Any, ...]:
    """Every declared predicate with each argument drawn from the skill's parameters of the
    right type, the declared constants of the right type and the wildcard, in both signs; in
    declaration order, then argument order, then positive before negative."""
    import itertools
    from shared.skill_ir import LiftedLiteral, Predicate
    d = base_document(base)["domain"]
    s = next(x for x in d["skills"] if x["name"] == skill)
    params = list(zip(s["parameters"], s["parameter_types"]))
    consts = [(c["name"], c["type"]) for c in d.get("constants", []) or []]
    out = []
    for p in d["predicates"]:
        choices = [[n for n, t in params if t == want] + [n for n, t in consts if t == want]
                   + ["*"] for want in p["param_types"]]
        for args in itertools.product(*choices):
            for positive in (True, False):
                out.append(LiftedLiteral(Predicate(p["name"], tuple(args)), positive))
    return tuple(out)


def _node_table(document: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Optional[str]]]:
    from pomdp.graph import node_id
    channels = [c["name"] for c in document["domain"].get("observation_channels", []) or []]
    out: List[Tuple[str, Dict[str, Any], Optional[str]]] = []
    for s in document["domain"]["skills"]:
        out.append((node_id(s["name"], "outcome"), s, None))
        out += [(node_id(s["name"], "observation", ch), s, ch) for ch in channels]
    return out


@lru_cache(maxsize=None)
def candidate_distributions(base: str, node: str) -> Tuple[Any, ...]:
    """Each single declared label (or symbol), then each ordered pair of two declared ones with
    each declared parameter."""
    from shared.skill_ir import Bernoulli, Deterministic
    doc = base_document(base)
    skill, channel = next((s, ch) for n, s, ch in _node_table(doc) if n == node)
    if channel is None:
        labels = [o["label"] for o in skill.get("outcomes", []) or []]
    else:
        labels = next(c["symbols"] for c in doc["domain"]["observation_channels"]
                      if c["name"] == channel)
    params = [q["name"] for q in doc["domain"].get("parameters", []) or []]
    out: List[Any] = [Deterministic(x) for x in labels]
    out += [Bernoulli(q, a, b) for a in labels for b in labels if a != b for q in params]
    return tuple(out)


def _atom(data: Dict[str, Any]) -> Any:
    from shared.skill_ir import LiftedLiteral, ParameterEquals, Predicate
    if "equals" in data:
        return ParameterEquals(*data["equals"])
    lit = data["literal"]
    return LiftedLiteral(Predicate(lit["name"], tuple(lit.get("args", []))), data["positive"])


Block = Tuple[int, Any]          # (number of candidates, index -> operation)


def candidate_operations(lineage: Any, base: str, kind: str) -> List[Block]:
    """The candidates of one kind at every address of the lineage's current document, as blocks
    of a fixed order (a block is a count and the function giving its i-th operation, so that
    the two-atom `add_case` candidates are not materialized)."""
    from pomdp import patch as P
    if kind in ELEMENT_KINDS:                        # S2b
        return element_candidates(lineage, base, kind)
    doc = lineage.document()
    blocks: List[Block] = []

    def fixed(ops: List[Any]) -> None:
        if ops:
            blocks.append((len(ops), ops.__getitem__))
    for node, skill, channel in _node_table(doc):
        ids = lineage.ids(node)
        listed = (skill.get("outcome_cases") if channel is None
                  else (skill.get("observation_cases") or {}).get(channel)) or []
        lits = candidate_literals(base, skill["name"])
        dists = candidate_distributions(base, node)
        L, D = len(lits), len(dists)
        if kind == "split_case":
            for case in ids:
                blocks.append((L * D, lambda j, n=node, c=case, lits=lits, dists=dists, D=D:
                               P.SplitCase(n, c, lits[j // D], dists[j % D])))
        elif kind == "merge_cases":
            fixed([P.MergeCases(node, k, d) for k in ids for d in ids if k != d])
        elif kind == "narrow_case":
            for case, c in zip(ids, listed):
                for at in range(len(c["when"]) + 1):
                    blocks.append((L, lambda j, n=node, c=case, at=at, lits=lits:
                                   P.NarrowCase(n, c, lits[j], at)))
        elif kind == "widen_case":
            fixed([P.WidenCase(node, case, _atom(a)) for case, c in zip(ids, listed)
                   for a in c["when"]])
        elif kind == "set_distribution":
            fixed([P.SetDistribution(node, case, d) for case in ids for d in dists])
        elif kind == "add_case":
            for at in range(len(ids) + 1):
                fixed([P.AddCase(node, (), d, at) for d in dists])
                blocks.append((L * D, lambda j, n=node, at=at, lits=lits, dists=dists, D=D:
                               P.AddCase(n, (lits[j // D],), dists[j % D], at)))
                if L > 1:
                    blocks.append((L * (L - 1) * D, lambda j, n=node, at=at, lits=lits,
                                   dists=dists, D=D, L=L: _two_atoms(P, n, at, lits, dists, D,
                                                                     L, j)))
        elif kind == "remove_case":
            keys: List[Tuple[str, ...]] = [()]
            keys += ([("outcome_cases",)] if channel is None else
                     [(f"observation_cases.{channel}",),
                      (f"observation_cases.{channel}", "observation_cases")])
            fixed([P.RemoveCase(node, case, k) for case in ids for k in keys])
        elif kind == "restore_case":
            known = list(ids) + [t.id for t in lineage.retired]
            fixed([P.RestoreCase(node, c) for c in known])
        elif kind == "move_case":
            fixed([P.MoveCase(node, case, at) for case in ids for at in range(len(ids))])
        else:
            raise ValueError(f"unknown kind {kind!r}")
    return blocks


def _two_atoms(P: Any, node: str, at: int, lits: Tuple[Any, ...], dists: Tuple[Any, ...],
               D: int, L: int, j: int) -> Any:
    d, r = j % D, j // D
    a, b = divmod(r, L - 1)
    return P.AddCase(node, (lits[a], lits[b if b < a else b + 1]), dists[d], at)


def candidate_count(blocks: List[Block]) -> int:
    return sum(n for n, _ in blocks)


def candidate_at(blocks: List[Block], index: int) -> Any:
    for n, op in blocks:
        if index < n:
            return op(index)
        index -= n
    raise IndexError(index)


def seeded_candidates(blocks: List[Block], seed: int, limit: int) -> List[Any]:
    """The first `limit` candidates of a seeded permutation of the blocks' order."""
    total = candidate_count(blocks)
    rng = random.Random(seed)
    return [candidate_at(blocks, i) for i in rng.sample(range(total), min(limit, total))]


def sample_operations(lineage: Any, base: str, kind: str, accepted: int, refused: int,
                      limit: int) -> Tuple[List[Tuple[Any, Any]], List[Tuple[Any, Any]], int]:
    """Walk the seeded order of one kind's candidates (seed `ops:<kind>`, index 0), apply each
    as a one-operation patch, and return the first `accepted` accepted (operation, `Applied`),
    the first `refused` refused (operation, `PatchRefused`) and the number looked at."""
    from pomdp import patch as P
    blocks = candidate_operations(lineage, base, kind)
    good: List[Tuple[Any, Any]] = []
    bad: List[Tuple[Any, Any]] = []
    looked = 0
    for op in seeded_candidates(blocks, seed_for(base, f"ops:{kind}", 0), limit):
        if len(good) >= accepted and len(bad) >= refused:
            break
        looked += 1
        try:
            result = P.apply(lineage, (op,))
        except P.PatchRefused as e:
            if len(bad) < refused:
                bad.append((op, e))
            continue
        if len(good) < accepted:
            good.append((op, result))
    return good, bad, looked


def harness_stamp(label: str) -> Any:
    from pomdp.patch import PatchStamp
    return PatchStamp(label, HARNESS_STAMP_SOURCE)


def sequence(base: str, index: int, length: int, limit: int = 200) -> Any:
    """A seeded walk from the base model (seed `seq`, `index`): at each step a kind is drawn,
    then the first accepted operation of that kind in a seeded order of its candidates is
    committed (the next kind in the drawn order when none of `limit` is accepted)."""
    from pomdp import patch as P
    lineage = P.open_lineage(base_document(base))
    rng = random.Random(seed_for(base, "seq", index))
    for step in range(length):
        for kind in rng.sample(LIST_KINDS, len(LIST_KINDS)):
            blocks = candidate_operations(lineage, base, kind)
            done = False
            for op in seeded_candidates(blocks, rng.randrange(2 ** 63), limit):
                try:
                    result = P.apply(lineage, (op,))
                except P.PatchRefused:
                    continue
                lineage = P.commit(lineage, result, harness_stamp(f"{base}-seq{index}-{step}"))
                done = True
                break
            if done:
                break
    return lineage


# ── S2a: meaning on the results of accepted operations (Addendum 2 of the S2a brief) ─────────
def reference_closure(domain: DomainIR, problem: ProblemIR) -> List[Any]:
    """The reachable literal states by `ReferenceModel.step` from `initial_support`, every state
    expanded with every ground action; in discovery order."""
    from collections import deque
    from pomdp.ground import Grounding
    from pomdp.reference import ReferenceModel
    g = Grounding(domain, problem)
    m = ReferenceModel(g)
    seen = [s for s, _ in g.initial_support()]
    known = set(seen)
    queue = deque(seen)
    while queue:
        s = queue.popleft()
        for a in g.actions:
            for (post, _), _p in m.step(s, a).items():
                if post not in known:
                    known.add(post)
                    seen.append(post)
                    queue.append(post)
    return seen


def compare_meaning(domain: DomainIR, problem: ProblemIR,
                    graph_domain: Optional[DomainIR] = None) -> int:
    """Items 3 and 5 on one model: on every reachable state and ground action the graph's joint
    equals `ReferenceModel.step`, `applicable` equals `ReferenceModel.applicable`, and on an
    executed step the selected case of the outcome list and of each channel's list (on the next
    states) equals `first_case`; `initial` equals `initial_support`. Every parameter gets its
    stand-in value first. Returns the number of (state, action) pairs compared. `graph_domain`
    (a test of the checker) builds the graph side from another domain over the same problem."""
    from pomdp.graph import evaluate, initial, selected_case
    from pomdp.ground import Grounding
    from pomdp.reference import ReferenceModel
    domain = stand_in_domain(domain)
    graph, g = grounded(stand_in_domain(graph_domain) if graph_domain else domain, problem)
    m = ReferenceModel(Grounding(domain, problem))
    if dict(initial(graph, g)) != dict(g.initial_support()):
        raise AssertionError("initial differs from initial_support")
    pairs = 0
    for s in reference_closure(domain, problem):
        for a in g.actions:
            found = evaluate(graph, g, s, a)
            pairs += 1
            if found.joint != m.step(s, a):
                raise AssertionError(f"joint differs at {sorted(s)} {a.name}")
            if found.applicable != m.applicable(s, a):
                raise AssertionError(f"applicable differs at {sorted(s)} {a.name}")
            if not found.executed:
                continue
            skill, binding = g.skill_of(a), g.binding(a)
            if len(skill.outcomes) >= 2 and skill.outcome_cases:
                chosen = m.first_case(s, skill.outcome_cases, binding)
                want = next(i for i, c in enumerate(skill.outcome_cases) if c is chosen)
                if found.outcome_case != want:
                    raise AssertionError(f"outcome case differs at {sorted(s)} {a.name}")
            posts = {post for (post, _), p in m.step(s, a).items() if p > 0}
            for co in skill.observation_cases:
                node = f"{a.skill}/observation/{co.channel}"
                for post in posts:
                    chosen = m.first_case(post, co.cases, binding)
                    want = next(i for i, c in enumerate(co.cases) if c is chosen)
                    if selected_case(graph, g, node, a, post) != want:
                        raise AssertionError(f"{node} case differs at {sorted(post)} {a.name}")
    return pairs


def compare_tables(domain: DomainIR, problem: ProblemIR,
                   graph_domain: Optional[DomainIR] = None) -> int:
    """Item 5's second half on one model, restated from `tests/test_t12_graph.py`
    `test_compiled_tables`: the compiled tables equal the graph's evaluation on every state and
    action, and the initial belief equals `initial`. Returns the number of states compared.
    `graph_domain` (a test of the checker) builds the graph side from another domain."""
    from fractions import Fraction
    from pomdp.compile import NO_OP_SUFFIX, compile_tables, observation_text
    from pomdp.graph import evaluate, initial
    from pomdp.ground import state_text
    domain = stand_in_domain(domain)
    graph, g = grounded(stand_in_domain(graph_domain) if graph_domain else domain, problem)
    tables = compile_tables(domain, problem)
    channels = [c.name for c in domain.observation_channels]
    literal = {state_text(s): s for s in reference_closure(domain, problem)}

    def base(text: str) -> str:
        return text[:-len(NO_OP_SUFFIX)] if text.endswith(NO_OP_SUFFIX) else text
    if {base(n) for n in tables.states} != set(literal):
        raise AssertionError("the tables' states differ from the reachable states")
    if tables.actions != tuple(a.name for a in g.actions):
        raise AssertionError("the tables' actions differ")
    for i, state_name in enumerate(tables.states):
        s = literal[base(state_name)]
        for ai, a in enumerate(g.actions):
            found = evaluate(graph, g, s, a)
            joint: Dict[Tuple[str, str], Fraction] = {}
            for j, p in tables.T[ai][i]:
                target = tables.states[j]
                if target.endswith(NO_OP_SUFFIX) != (not found.executed):
                    raise AssertionError(f"no-op state differs at {state_name} {a.name}")
                for o, q in tables.Z[ai][j]:
                    key = (base(target), tables.observations[o])
                    joint[key] = joint.get(key, Fraction(0)) + p * q
            expected = {(state_text(sp), observation_text(vis, syms, channels)): p
                        for (sp, (vis, syms)), p in found.joint.items()}
            if joint != expected:
                raise AssertionError(f"tables differ at {state_name} {a.name}")
    if {tables.states[i]: p for i, p in tables.b0} != {state_text(s): p
                                                       for s, p in initial(graph, g)}:
        raise AssertionError("b0 differs from initial")
    return len(tables.states)


def mixed_operations(lineage: Any, base: str, count: int, limit: int = 200,
                     kinds_of: Tuple[str, ...] = LIST_KINDS,
                     purpose: str = "meaning") -> List[Tuple[Any, Any]]:
    """The first `count` accepted single operations of a fixed seeded order over the kinds
    `kinds_of` mixed (seed `purpose`, index 0; the nine list kinds and `meaning` by default,
    S2a's; S2b's twelve element kinds with `meaning-ops`): the kinds take turns in a seeded
    order, each walking its own seeded order of candidates (at most `limit` per kind), until
    `count` are accepted or every kind is spent."""
    from pomdp import patch as P
    rng = random.Random(seed_for(base, purpose, 0))
    kinds = rng.sample(kinds_of, len(kinds_of))
    walks = {k: iter(seeded_candidates(candidate_operations(lineage, base, k),
                                       rng.randrange(2 ** 63), limit)) for k in kinds}
    out: List[Tuple[Any, Any]] = []
    while len(out) < count and walks:
        for kind in list(kinds):
            if kind not in walks or len(out) >= count:
                continue
            for op in walks[kind]:
                try:
                    out.append((op, P.apply(lineage, (op,))))
                    break
                except P.PatchRefused:
                    continue
            else:
                del walks[kind]
    return out


# ── S2a/S2b: the other side of the patch tests (moved from `tests/test_t12_patch.py`) ───────
# Nothing here imports `pomdp.patch`: operations arrive as their JSON, and the digests and the
# entry id are restated from decisions 2 and 5.
_T10_STAMP = Stamp(ModelVersion(0, "t12-patch-test"), "the T12 patch test")


def json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def restated_structure(doc: Dict[str, Any]) -> str:
    """ADR T12 decision 2, restated: the domain without its version and provenance stamps (the
    domain's and the skills') and without parameter values, and the problem's hidden prior."""
    domain = {k: v for k, v in doc["domain"].items() if k not in ("model_version", "provenance")}
    domain["skills"] = [{k: v for k, v in s.items() if k != "provenance"}
                        for s in domain["skills"]]
    if "parameters" in domain:                       # decision 2: "No parameter value"
        domain["parameters"] = [{k: v for k, v in q.items() if k != "value"}
                                for q in domain["parameters"]]
    return sha_text(json_key({"domain": domain,
                              "hidden_prior": doc["problem"].get("hidden_prior")}))


def restated_entry_id(head: str, ops_json: List[Dict[str, Any]]) -> str:
    return sha_text(json_key([head, ops_json]))


def skill_named(doc: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next(s for s in doc["domain"]["skills"] if s["name"] == name)


def node_place(doc: Dict[str, Any], node: str) -> Tuple[Dict[str, Any], Optional[str]]:
    parts = node.split("/")
    return skill_named(doc, parts[0]), (None if parts[1] == "outcome" else parts[2])


def node_list(skill: Dict[str, Any], channel: Optional[str]) -> Optional[List[Any]]:
    if channel is None:
        return skill.get("outcome_cases")
    return (skill.get("observation_cases") or {}).get(channel)


def _lit_text(lit: Dict[str, Any]) -> str:
    return f"{lit['name']}({','.join(lit.get('args', []))})"


def address_of(kind: str, skill: str = "", label: str = "", positive: bool = True,
               literal: Optional[Dict[str, Any]] = None, name: str = "") -> str:
    """The history address of a named element, restated from the S2b brief's convention
    (decision 5: a named element is identified by its content in its skill)."""
    sign = "+" if positive else "-"
    return {"precondition": lambda: f"{skill}/precondition/{sign}{_lit_text(literal or {})}",
            "effect": lambda: f"{skill}/effect/{label}/{sign}{_lit_text(literal or {})}",
            "outcome": lambda: f"{skill}/outcomes/{label}",
            "nominal": lambda: f"{skill}/outcome_label",
            "pattern": lambda: f"{skill}/depends_on/{_lit_text(literal or {})}",
            "parameter": lambda: f"domain/parameter/{name}",
            "hidden_prior": lambda: "problem/hidden_prior"}[kind]()


def skill_addresses(s: Dict[str, Any]) -> List[str]:
    """Every element address of a skill: preconditions of both signs, effects per group,
    outcomes, the nominal label, declared patterns."""
    n = s["name"]
    out = [address_of("precondition", n, positive=True, literal=p)
           for p in s.get("preconditions") or []]
    out += [address_of("precondition", n, positive=False, literal=p)
            for p in s.get("negative_preconditions") or []]
    for o in s.get("outcomes") or []:
        out.append(address_of("outcome", n, o["label"]))
        out += [address_of("effect", n, o["label"], e["positive"], e["predicate"])
                for e in o["effects"]]
    out += [address_of("effect", n, s["outcome_label"], e["positive"], e["predicate"])
            for e in s.get("effects") or []]
    out.append(address_of("nominal", n))
    out += [address_of("pattern", n, literal=p) for p in s.get("depends_on") or []]
    return out


#: T10's written fields of a skill (`pomdp.repair.WRITTEN_FIELDS`, restated).
T10_WRITTEN_FIELDS = ("preconditions", "negative_preconditions", "effects", "outcomes",
                      "outcome_label", "outcome_cases", "observation_cases")


class Tracker:
    """An independent model of a lineage, written from decision 5's table and decision 7's
    definitions (and, for S2b, from the brief's Addendum 3), using nothing of `pomdp.patch`
    (operations arrive as their JSON): per node the ordered ids; the retired ids with their
    content, follower, `merged_into`, retiring entry and dropped keys; `split_from`; the history
    of each id and of each named element's address; the head by the test's own formula."""

    def __init__(self, doc: Dict[str, Any]) -> None:
        self.doc = copy.deepcopy(doc)
        self.head = restated_structure(doc)
        channels = [c["name"] for c in doc["domain"].get("observation_channels", []) or []]
        self.channels = channels
        self.nodes: List[str] = []
        for s in doc["domain"]["skills"]:
            self.nodes.append(f"{s['name']}/outcome")
            self.nodes += [f"{s['name']}/observation/{c}" for c in channels]
        self.ids = {n: [f"{n}#{k}" for k in range(len(node_list(*node_place(self.doc, n))
                                                      or []))]
                    for n in self.nodes}
        self.retired: Dict[str, Tuple[Any, ...]] = {}
        self.split_from: Dict[str, str] = {}
        self.history: Dict[str, Tuple[str, ...]] = {}
        self.created: List[str] = []
        self.retired_now: List[str] = []
        self.restored: List[str] = []
        self.touched: List[str] = []

    def copy(self) -> "Tracker":
        return copy.deepcopy(self)

    def step(self, ops: List[Dict[str, Any]]) -> bool:
        """Apply one patch (operations as JSON); False when an operation names nothing or its
        own condition fails (the tracker is then spent)."""
        eid = restated_entry_id(self.head, ops)
        made: Dict[int, str] = {}
        many: Dict[int, List[str]] = {}
        self.created, self.retired_now, self.restored, self.touched = [], [], [], []
        for i, j in enumerate(ops):
            if j["op"] in LIST_KINDS:
                if not self._one(eid, i, j, made):
                    return False
            elif not self._element(eid, i, j, many):
                return False
        self.created = []
        for i in sorted(set(made) | set(many)):
            self.created += [made[i]] if i in made else many[i]
        for c in self.touched:
            self.history[c] = self.history.get(c, ()) + (eid,)
        self.head = eid
        return True

    def _touch(self, c: str) -> None:
        if c not in self.touched:
            self.touched.append(c)

    def _one(self, eid: str, i: int, j: Dict[str, Any], made: Dict[int, str]) -> bool:
        # noqa: C901 - one branch per operation, as decision 7 lists them
        if j["node"] not in self.ids:
            return False
        node = j["node"]
        skill, ch = node_place(self.doc, node)
        cases = node_list(skill, ch)
        ids = self.ids[node]

        def ref(r: Any) -> Any:
            if isinstance(r, str) and r.startswith("new:") and r[4:].isdigit() \
                    and (r[4:] == "0" or not r[4:].startswith("0")):
                return made.get(int(r[4:]))
            return r

        def idx(r: Any) -> Optional[int]:
            r = ref(r)
            return ids.index(r) if r in ids else None

        def pos(at: Any, high: int) -> Optional[int]:
            return at if type(at) is int and 0 <= at <= high else None

        touch = self._touch

        def ensure() -> List[Any]:
            if ch is None:
                return skill.setdefault("outcome_cases", [])  # type: ignore[no-any-return]
            obs = skill.setdefault("observation_cases", {})
            obs.setdefault(ch, [])
            skill["observation_cases"] = {c: obs[c] for c in self.channels if c in obs}
            return skill["observation_cases"][ch]  # type: ignore[no-any-return]

        op = j["op"]
        if op == "split_case":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            new = f"{eid}.{i}"
            cases.insert(k, {"when": cases[k]["when"] + [j["atom"]],
                             "distribution": j["distribution"]})
            self.split_from[new] = ids[k]
            ids.insert(k, new)
            made[i] = new
            touch(new)
        elif op == "merge_cases":
            k, d = idx(j["keep"]), idx(j["drop"])
            if k is None or d is None or d + 1 != k:
                return False
            assert cases is not None
            if any(a not in cases[d]["when"] for a in cases[k]["when"]):
                return False
            drop = ids.pop(d)
            self.retired[drop] = (node, cases.pop(d), ids[d], ids[d], eid, ())
            self.retired_now.append(drop)
            touch(drop)
        elif op == "narrow_case":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            when = cases[k]["when"]
            at = len(when) if j["at"] is None else pos(j["at"], len(when))
            if at is None:
                return False
            when.insert(at, j["atom"])
            touch(ids[k])
        elif op == "widen_case":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            if j["atom"] not in cases[k]["when"]:
                return False
            cases[k]["when"].remove(j["atom"])
            touch(ids[k])
        elif op == "set_distribution":
            k = idx(j["case"])
            if k is None:
                return False
            assert cases is not None
            cases[k]["distribution"] = j["distribution"]
            touch(ids[k])
        elif op == "add_case":
            at = len(ids) if j["at"] is None else pos(j["at"], len(ids))
            if at is None:
                return False
            ensure().insert(at, {"when": j["atoms"], "distribution": j["distribution"]})
            new = f"{eid}.{i}"
            ids.insert(at, new)
            made[i] = new
            touch(new)
        elif op == "remove_case":
            k = idx(j["case"])
            keys = j["drop_keys"]
            if k is None or len(set(keys)) != len(keys):
                return False
            assert cases is not None
            content = cases.pop(k)
            case = ids.pop(k)
            follower = ids[k] if k < len(ids) else None
            for key in keys:
                if key == "outcome_cases" and ch is None and not cases:
                    del skill["outcome_cases"]
                elif ch is not None and key == f"observation_cases.{ch}" and not cases:
                    del skill["observation_cases"][ch]
                elif ch is not None and key == "observation_cases" \
                        and f"observation_cases.{ch}" in keys and not skill.get(
                            "observation_cases"):
                    skill.pop("observation_cases", None)
                else:
                    return False
            self.retired[case] = (node, content, follower, None, eid, tuple(keys))
            self.retired_now.append(case)
            touch(case)
        elif op == "restore_case":
            case = ref(j["id"])
            stone = self.retired.get(case)
            if stone is None or stone[0] != node:
                return False
            follower = stone[2]
            if follower is not None and follower not in ids:
                return False
            at = len(ids) if follower is None else ids.index(follower)
            ensure().insert(at, copy.deepcopy(stone[1]))
            ids.insert(at, case)
            del self.retired[case]
            self.restored.append(case)
            touch(case)
        elif op == "move_case":
            k = idx(j["case"])
            at = pos(j["at"], len(ids) - 1)
            if k is None or at is None:
                return False
            assert cases is not None
            cases.insert(at, cases.pop(k))
            ids.insert(at, ids.pop(k))
            touch(ids[at])
        else:
            raise AssertionError(op)
        return True

    # S2b: the operations on a skill and on the model, from decision 7's tables
    def _element(self, eid: str, i: int, j: Dict[str, Any],  # noqa: C901 - one per kind
                 many: Dict[int, List[str]]) -> bool:
        op = j["op"]
        domain, problem = self.doc["domain"], self.doc["problem"]

        def insert(container: Dict[str, Any], key: str, at: Any, element: Any) -> bool:
            listed = container.get(key)
            size = 0 if listed is None else len(listed)
            if at is None:
                at = size
            if type(at) is not int or not 0 <= at <= size:
                return False
            container.setdefault(key, []).insert(at, element)
            return True

        def remove(container: Dict[str, Any], key: str, element_is: Any,
                   keys: List[str]) -> bool:
            listed = container.get(key) or []
            found = [m for m, x in enumerate(listed) if element_is(x)]
            if not found or len(set(keys)) != len(keys):
                return False
            del listed[found[0]]
            for k in keys:
                if k != key or container[key] or k == "preconditions":   # C6: required key
                    return False
                del container[key]
            return True

        if op == "add_parameter":
            q = {"name": j["name"], "prior": j["prior"]}
            if j["note"]:
                q["note"] = j["note"]
            ok = insert(domain, "parameters", j["at"], q)
            self._touch(address_of("parameter", name=j["name"]))
            return ok
        if op == "remove_parameter":
            ok = remove(domain, "parameters", lambda x: x["name"] == j["name"], j["drop_keys"])
            self._touch(address_of("parameter", name=j["name"]))
            return ok
        if op == "set_hidden_prior":
            if j["hidden_prior"] is None:
                problem.pop("hidden_prior", None)
            else:
                problem["hidden_prior"] = copy.deepcopy(j["hidden_prior"])
            self._touch(address_of("hidden_prior"))
            return True
        names = [s["name"] for s in domain["skills"]]
        if j["skill"] not in names:
            return False
        s = skill_named(self.doc, j["skill"])
        n = s["name"]
        if op == "replace_skill":
            return self._replace(eid, i, j, s, many)
        if op in ("add_precondition", "remove_precondition"):
            key = "preconditions" if j["positive"] else "negative_preconditions"
            self._touch(address_of("precondition", n, positive=j["positive"],
                                   literal=j["literal"]))
            if op == "add_precondition":
                return insert(s, key, j["at"], j["literal"])
            return remove(s, key, lambda x: x == j["literal"], j["drop_keys"])
        if op == "add_outcome":
            self._touch(address_of("outcome", n, j["label"]))
            return insert(s, "outcomes", j["at"], {"label": j["label"],
                                                   "effects": j["effects"]})
        if op == "remove_outcome":
            self._touch(address_of("outcome", n, j["label"]))
            return remove(s, "outcomes", lambda o: o["label"] == j["label"], j["drop_keys"])
        if op in ("add_effect", "remove_effect"):
            outcomes = s.get("outcomes") or []
            if outcomes:
                group = next((o for o in outcomes if o["label"] == j["outcome"]), None)
                if group is None:
                    return False
                container, plain = group, False
            elif j["outcome"] == s["outcome_label"]:
                container, plain = s, True
            else:
                return False
            effect = {"predicate": j["literal"], "positive": j["positive"]}
            self._touch(address_of("effect", n, j["outcome"], j["positive"], j["literal"]))
            if op == "add_effect":
                return insert(container, "effects", j["at"], effect)
            if not plain and j["drop_keys"]:
                return False
            return remove(container, "effects", lambda x: x == effect, j["drop_keys"])
        if op == "set_nominal_outcome":
            labels = [o["label"] for o in s.get("outcomes") or []] or [s["outcome_label"]]
            if j["label"] not in labels:
                return False
            s["outcome_label"] = j["label"]
            self._touch(address_of("nominal", n))
            return True
        if op == "declare_dependency":
            self._touch(address_of("pattern", n, literal=j["pattern"]))
            return insert(s, "depends_on", j["at"], j["pattern"])
        if op == "undeclare_dependency":
            self._touch(address_of("pattern", n, literal=j["pattern"]))
            return remove(s, "depends_on", lambda x: x == j["pattern"], j["drop_keys"])
        raise AssertionError(op)

    def _replace(self, eid: str, i: int, j: Dict[str, Any], s: Dict[str, Any],
                 many: Dict[int, List[str]]) -> bool:
        """T10's rewrite; every live case of the skill's nodes retired (a tombstone as a
        deletion gives it), the new cases given `<entry>.<i>.<k>` or, with `ids`, their old ids
        back (each retired before the operation, of that node, named once, of that content)."""
        body = j["body"]
        if any(k not in T10_WRITTEN_FIELDS for k in body):
            return False
        new = {k: (copy.deepcopy(body[k]) if k in T10_WRITTEN_FIELDS else v)
               for k, v in s.items() if k not in T10_WRITTEN_FIELDS or k in body}
        new.update({k: copy.deepcopy(body[k]) for k in T10_WRITTEN_FIELDS
                    if k in body and k not in new})
        nodes = [n for n in self.nodes if n.split("/")[0] == s["name"]]
        lists = {n: node_list(new, None if n.endswith("/outcome") else n.split("/")[2]) or []
                 for n in nodes}
        ids_given = j.get("ids")
        if ids_given is not None:
            if set(ids_given) - set(nodes):
                return False
            seen: List[str] = []
            for n in nodes:
                given = ids_given.get(n, [])
                if len(given) != len(lists[n]):
                    return False
                for c, content in zip(given, lists[n]):
                    stone = self.retired.get(c)
                    if c in seen or stone is None or stone[0] != n or stone[1] != content:
                        return False
                    seen.append(c)
        before = skill_addresses(s)
        for n in nodes:
            old = node_list(s, None if n.endswith("/outcome") else n.split("/")[2]) or []
            ids = self.ids[n]
            for m, c in enumerate(ids):
                self.retired[c] = (n, copy.deepcopy(old[m]),
                                   ids[m + 1] if m + 1 < len(ids) else None, None, eid, ())
                self.retired_now.append(c)
                self._touch(c)
        k = 0
        for n in nodes:
            if ids_given is None:
                ids = [f"{eid}.{i}.{k + m}" for m in range(len(lists[n]))]
                k += len(ids)
                many.setdefault(i, []).extend(ids)
            else:
                ids = list(ids_given.get(n, []))
                for c in ids:
                    del self.retired[c]
                    self.restored.append(c)
            for c in ids:
                self._touch(c)
            self.ids[n] = ids
        where = self.doc["domain"]["skills"].index(s)
        self.doc["domain"]["skills"][where] = new
        for address in before + skill_addresses(new):
            self._touch(address)
        return True


def tracker_edit(doc: Dict[str, Any], j: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The document a one-operation patch, as JSON, gives at the origin by the definitions of
    decision 7 (the tracker's); None when it names nothing (an unknown address, an id that is not
    retired) or when the operation's own condition fails (a merge whose `drop` is not directly
    before `keep` or does not hold every atom of `keep`; a `drop_keys` naming a key twice or a
    key the removal does not empty; a position out of range)."""
    tracker = Tracker(doc)
    return tracker.doc if tracker.step([j]) else None


def t10_accepts(doc: Dict[str, Any], interface: Dict[str, Any]) -> bool:
    """T10's validation (the old side): `check_document`, then `accept`."""
    from pomdp.generation import check_document
    doc = copy.deepcopy(doc)
    for s in doc["domain"]["skills"]:
        s.pop("depends_on", None)
    if check_document(doc, interface):
        return False
    try:
        accept(doc, _T10_STAMP)
    except Exception:  # noqa: BLE001 - any refusal of the IR is T10's verdict
        return False
    return True


def same_as_tracker(case: Any, lineage: Any, t: Tracker) -> None:
    """The lineage equals the tracker: head, bytes, live ids, tombstones, `split_from`,
    history (of case ids and of element addresses)."""
    case.assertEqual(lineage.head, t.head)
    case.assertEqual(lineage.text, json_key(t.doc))
    case.assertEqual(lineage.live, tuple((n, tuple(t.ids[n])) for n in t.nodes))
    case.assertEqual({s.id: (s.node, json.loads(s.content), s.followed_by, s.merged_into,
                             s.entry, s.dropped) for s in lineage.retired},
                     {k: (v[0], v[1], v[2], v[3], v[4], v[5]) for k, v in t.retired.items()})
    case.assertEqual(dict(lineage.split_from), t.split_from)
    case.assertEqual(dict(lineage.history), t.history)



# ── S2b: the generated operations on a skill and on the model (decision 11, the brief's
# section 4) ─────────────────────────────────────────────────────────────────────────────────
#: The twelve operation kinds on a skill and on the model, in the order of decision 7's tables.
#: `replace_skill` has no candidate rule (stored answers and built examples only).
ELEMENT_KINDS = ("add_precondition", "remove_precondition", "add_outcome", "remove_outcome",
                 "add_effect", "remove_effect", "set_nominal_outcome", "add_parameter",
                 "remove_parameter", "set_hidden_prior", "declare_dependency",
                 "undeclare_dependency")
ALL_KINDS = LIST_KINDS + ELEMENT_KINDS
#: The fixed new outcome labels and parameter names of the candidates (no word of any base).
NEW_LABELS = ("fresh", "other")
NEW_PARAMETERS = ("novel_p", "novel_q")


def _hidden_ground(doc: Dict[str, Any]) -> List[Any]:
    """Every ground literal of a hidden predicate over the problem's objects and the declared
    constants, in declaration order."""
    import itertools
    from shared.skill_ir import Predicate
    d = doc["domain"]
    things = [(c["name"], c["type"]) for c in d.get("constants", []) or []]
    things += [(o["name"], o["type"]) for o in doc["problem"].get("objects", []) or []]
    out = []
    for p in d["predicates"]:
        if p.get("observable", True):
            continue
        choices = [[n for n, t in things if t == want] for want in p["param_types"]]
        out += [Predicate(p["name"], tuple(args)) for args in itertools.product(*choices)]
    return out


def element_candidates(lineage: Any, base: str, kind: str) -> List[Block]:
    """The candidates of one element kind on the lineage's current document, by the rule of
    decision 11: preconditions and effects over `candidate_literals` in both signs; outcomes
    over `NEW_LABELS` with no effect or one; the nominal label over the declared labels;
    parameters over `NEW_PARAMETERS` and each declared one for removal; the hidden prior over
    the hidden ground literals with each declared parameter (the current list with that
    literal's entry set or appended); patterns over the candidate literals' unsigned patterns
    and each declared one for removal. Every removal also with `drop_keys` of its list."""
    from shared.skill_ir import BetaPrior, Effect, HiddenPrior
    from fractions import Fraction
    from pomdp import patch as P
    from shared.skill_ir import Predicate
    doc = lineage.document()

    def hidden_entry(h: Dict[str, Any]) -> Any:
        """A stored hidden prior entry built with the IR's constructors (C7: no private name
        of `pomdp.patch`); the probability read as a Bernoulli's."""
        p = P.distribution_from_json({"bernoulli": {"p": h["p"], "then": "a", "else": "b"}}).p
        return HiddenPrior(Predicate(h["literal"]["name"], tuple(h["literal"].get("args", []))),
                           p)
    blocks: List[Block] = []

    def fixed(ops: List[Any]) -> None:
        if ops:
            blocks.append((len(ops), ops.__getitem__))

    def lifted(data: Dict[str, Any]) -> Any:
        from shared.skill_ir import Predicate
        return Predicate(data["name"], tuple(data.get("args", [])))
    one = BetaPrior(Fraction(1), Fraction(1))
    if kind == "add_parameter":
        size = len(doc["domain"].get("parameters") or [])
        fixed([P.AddParameter(n, one, at) for n in NEW_PARAMETERS for at in range(size + 1)])
        return blocks
    if kind == "remove_parameter":
        fixed([P.RemoveParameter(q["name"], keys)
               for q in doc["domain"].get("parameters") or []
               for keys in ((), ("parameters",))])
        return blocks
    if kind == "set_hidden_prior":
        current = [hidden_entry(h) for h in doc["problem"].get("hidden_prior") or []]
        ops = []
        for literal in _hidden_ground(doc):
            for q in doc["domain"].get("parameters") or []:
                entry = HiddenPrior(literal, q["name"])
                listed = [entry if h.literal == literal else h for h in current]
                if entry not in listed:
                    listed.append(entry)
                ops.append(P.SetHiddenPrior(tuple(listed)))
        fixed(ops)
        return blocks
    for skill in doc["domain"]["skills"]:
        name = skill["name"]
        lits = candidate_literals(base, name)
        positive = tuple(x for x in lits if x.positive)
        negative = tuple(x for x in lits if not x.positive)
        outcomes = skill.get("outcomes") or []
        labels = [o["label"] for o in outcomes] or [skill["outcome_label"]]
        if kind == "add_precondition":
            for sign, pool, key in ((True, positive, "preconditions"),
                                    (False, negative, "negative_preconditions")):
                for at in range(len(skill.get(key) or []) + 1):
                    blocks.append((len(pool), lambda j, n=name, s=sign, pool=pool, at=at:
                                   P.AddPrecondition(n, s, pool[j].predicate, at)))
        elif kind == "remove_precondition":
            fixed([P.RemovePrecondition(name, sign, lifted(x), keys)
                   for sign, key in ((True, "preconditions"),
                                     (False, "negative_preconditions"))
                   for x in skill.get(key) or [] for keys in ((), (key,))])
        elif kind == "add_outcome":
            effects = [()] + [(Effect(x.predicate, x.positive),) for x in lits]
            fixed([P.AddOutcome(name, label, e, at) for label in NEW_LABELS
                   for at in range(len(outcomes) + 1) for e in effects])
        elif kind == "remove_outcome":
            fixed([P.RemoveOutcome(name, o["label"], keys) for o in outcomes
                   for keys in ((), ("outcomes",))])
        elif kind == "add_effect":
            for label in labels:
                group = (next(o["effects"] for o in outcomes if o["label"] == label)
                         if outcomes else skill.get("effects") or [])
                for at in range(len(group) + 1):
                    blocks.append((len(lits), lambda j, n=name, label=label, at=at, lits=lits:
                                   P.AddEffect(n, label, lits[j].positive, lits[j].predicate,
                                               at)))
        elif kind == "remove_effect":
            ops = []
            for label in labels:
                plain = not outcomes
                group = (skill.get("effects") or [] if plain else
                         next(o["effects"] for o in outcomes if o["label"] == label))
                keys_of = ((), ("effects",)) if plain else ((),)
                ops += [P.RemoveEffect(name, label, e["positive"], lifted(e["predicate"]), keys)
                        for e in group for keys in keys_of]
            fixed(ops)
        elif kind == "set_nominal_outcome":
            fixed([P.SetNominalOutcome(name, label) for label in labels])
        elif kind == "declare_dependency":
            patterns = list(dict.fromkeys(x.predicate for x in positive))
            for at in range(len(skill.get("depends_on") or []) + 1):
                fixed([P.DeclareDependency(name, p, at) for p in patterns])
        elif kind == "undeclare_dependency":
            fixed([P.UndeclareDependency(name, lifted(p), keys)
                   for p in skill.get("depends_on") or []
                   for keys in ((), ("depends_on",))])
        else:
            raise ValueError(f"unknown kind {kind!r}")
    return blocks


def sequence_all(base: str, index: int, length: int, limit: int = 200) -> Any:
    """S2b's second set of sequences (purpose `seq-all`): as `sequence`, the kind drawn from
    the nine list kinds and the twelve element kinds together."""
    from pomdp import patch as P
    lineage = P.open_lineage(base_document(base))
    rng = random.Random(seed_for(base, "seq-all", index))
    for step in range(length):
        for kind in rng.sample(ALL_KINDS, len(ALL_KINDS)):
            blocks = candidate_operations(lineage, base, kind)
            done = False
            for op in seeded_candidates(blocks, rng.randrange(2 ** 63), limit):
                try:
                    result = P.apply(lineage, (op,))
                except P.PatchRefused:
                    continue
                lineage = P.commit(lineage, result, harness_stamp(f"{base}-all{index}-{step}"))
                done = True
                break
            if done:
                break
    return lineage


# ── round five, R4: the operation that takes a candidate's document back ───────────────────
#: The element kinds on a skill whose candidates R4 mixes with a `replace_skill`.
MEND_KINDS = ("add_precondition", "remove_precondition", "add_outcome", "remove_outcome",
              "add_effect", "remove_effect", "set_nominal_outcome", "declare_dependency",
              "undeclare_dependency")


def mend_operation(origin: Dict[str, Any], j: Dict[str, Any]) -> Any:
    """The operation that takes the document candidate `j` (operation JSON) gives back to
    `origin`, built by rule from `j` and the origin document (not from the module's inverse): an
    addition is undone by the removal, which drops the key when the origin lacks it; a removal
    by the addition at the place the origin holds the element; the nominal label by setting the
    origin's. None when the origin does not hold what a removal names."""
    from shared.skill_ir import Effect, Predicate
    from pomdp import patch as P
    op, name = j["op"], j["skill"]
    s = skill_named(origin, name)

    def lit(x: Dict[str, Any]) -> Any:
        return Predicate(x["name"], tuple(x.get("args", [])))

    def keys(key: str, container: Dict[str, Any]) -> Tuple[str, ...]:
        return () if key in container else (key,)
    if op in ("add_precondition", "remove_precondition"):
        key = "preconditions" if j["positive"] else "negative_preconditions"
        if op == "add_precondition":
            return P.RemovePrecondition(name, j["positive"], lit(j["literal"]), keys(key, s))
        listed = s.get(key) or []
        return (P.AddPrecondition(name, j["positive"], lit(j["literal"]),
                                  listed.index(j["literal"]))
                if j["literal"] in listed else None)
    if op in ("add_effect", "remove_effect"):
        outcomes = s.get("outcomes") or []
        group, container, key = None, s, "effects"
        for o in outcomes:
            if o["label"] == j["outcome"]:
                group, container = o["effects"], o
        if group is None:
            group = s.get("effects") or []
        effect = {"predicate": j["literal"], "positive": j["positive"]}
        if op == "add_effect":
            return P.RemoveEffect(name, j["outcome"], j["positive"], lit(j["literal"]),
                                  keys(key, container) if container is s else ())
        return (P.AddEffect(name, j["outcome"], j["positive"], lit(j["literal"]),
                            group.index(effect)) if effect in group else None)
    if op in ("add_outcome", "remove_outcome"):
        labels = [o["label"] for o in s.get("outcomes") or []]
        if op == "add_outcome":
            return P.RemoveOutcome(name, j["label"], keys("outcomes", s))
        if j["label"] not in labels:
            return None
        o = s["outcomes"][labels.index(j["label"])]
        return P.AddOutcome(name, j["label"], tuple(Effect(lit(e["predicate"]), e["positive"])
                                                    for e in o["effects"]),
                            labels.index(j["label"]))
    if op == "set_nominal_outcome":
        return P.SetNominalOutcome(name, s["outcome_label"])
    if op == "declare_dependency":
        return P.UndeclareDependency(name, lit(j["pattern"]), keys("depends_on", s))
    if op == "undeclare_dependency":
        listed = s.get("depends_on") or []
        return (P.DeclareDependency(name, lit(j["pattern"]), listed.index(j["pattern"]))
                if j["pattern"] in listed else None)
    raise AssertionError(op)
