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

The twelve generated documents are frozen: their sha256 are pinned in
`tests/test_t12_corpus.py`. A later change of the generator is a recorded deviation.
"""
from __future__ import annotations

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


def generated_document(index: int) -> Dict[str, Any]:  # noqa: C901 - one flat construction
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
    """
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < 12:
        raise ValueError(f"no generated model G{index}; the indices are 0 to 11")
    req = _REQUIRED[index]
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
