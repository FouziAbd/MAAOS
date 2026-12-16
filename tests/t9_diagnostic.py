"""Phase T9 diagnostic run `diag1` (not a test module; the live part is opt-in, MAAOS_LIVE_LM=1).

Why gemma4:31b-cloud's pilot models (`replies/pilot1`) contradict the Jam-PO data while the same
model's T2e spike models did not. Gated model only, development domain only, first answers
only (no revise), 5 samples (seeds 1-5) per arm:

    spike                 the T2 spike prompt (`g0_structure/prompt.md` with the lamp example in
                          compact JSON and `g0_structure/description.md`), one user message,
                          posted directly to Ollama's /api/chat with the spike's body; checked in
                          rules-only mode
    one_message           pilot1's five parts as stored (`replies/pilot1/request.json`) in one
                          user message, no system message, through the dspy LM of
                          `tests/t9_live.py` with pilot1's options and no adapter
    compact               pilot1's DSPy path unchanged, the three JSON parts as compact JSON
    one_message_compact   the `one_message` layout with the three JSON parts compact

Nothing of `INSTRUCTIONS`, the descriptions or `pilot1` changes. Storage,
`docs/thesis/results/t9/replies/diag1/`: `manifest.json`, `prompts.json` (each arm's messages
once), `<arm>/sNN.json`, and `summary.json`, which `summary()` recomputes from the stored
answers. A sample with a stored answer is never asked again.

    MAAOS_LIVE_LM=1 python -B -m tests.t9_diagnostic --live
    python -B -m tests.t9_diagnostic --summary [--write]

Diagnostic run `diag2` (ADR T9 Amendment 5): development domain, `gemma4:31b-cloud`, seeds 1-10,
the pipeline of `pilot2` (`generate` with one feedback round, the 400-episode data check), three
arms, each one difference from pilot2:

    think   the model's thinking on (`reasoning_effort` on the LM; Ollama `think: true`)
    cot     `dspy.ChainOfThought`; the block `ANSWER_FORMAT` is the last block of the first user
            message; the answer is the text after the last line that is exactly `MODEL`
    demo    one DSPy demo (`choose_demo`: corpus item `lift-24`) between the lamp example and
            `INTERFACE`, under the three `SECOND EXAMPLE` heading lines

The arms' layouts are `diag2_messages(request, arm)` here; `pomdp/` is unchanged. Each arm is a
generation run of `tests/t9_generation.py`, `diag2/<arm>`, stored and replayed as pilot2 is;
`diag2/manifest.json` records the arms, the block, the demo; `diag2/summary.json` is
`diag2_summary()`.

    MAAOS_LIVE_LM=1 python -B -m tests.t9_diagnostic --diag2 --live [--arms think cot demo]
    python -B -m tests.t9_diagnostic --diag2 --summary [--write]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from pomdp.generation import (
    DESCRIPTION_HEADING,
    EXAMPLE_INTERFACE_HEADING,
    EXAMPLE_MODEL_HEADING,
    INTERFACE_HEADING,
    Generation,
    Request,
    ReviseRequest,
    WriteRequest,
    check_answer,
    interface_of,
    messages_of,
    render,
    stamp_for,
)
from shared.skill_ir import DomainIR, ProblemIR
from tests import t9_generation as harness
from tests.t9_generation import marker_counts, structure_markers

RUN = "diag1"
MODEL = "gemma4:31b-cloud"
SAMPLES = (1, 2, 3, 4, 5)
ARMS = ("spike", "one_message", "compact", "one_message_compact")
ROOT = harness.REPLIES / RUN
SPIKE = harness.REPO / "docs" / "thesis" / "spikes" / "g0_structure"
SPIKE_URL = "http://localhost:11434/api/chat"
SPIKE_OPTIONS = {"temperature": 0.7, "num_ctx": 16384, "num_predict": 8192}

ARM_TEXT = {
    "spike": "the T2 spike prompt (prompt.md, lamp example compact, description.md), one user "
             "message, direct POST to /api/chat with the spike's body; rules-only check",
    "one_message": "pilot1's five parts as stored, one user message, no system message, the "
                   "dspy LM of tests/t9_live.py with pilot1's options, no adapter",
    "compact": "pilot1's DSPy path unchanged, the three JSON parts as compact JSON",
    "one_message_compact": "the one_message layout with the three JSON parts as compact JSON",
}


# ── the prompts ─────────────────────────────────────────────────────────────────────────────
def spike_prompt() -> str:
    """`run_spike.py::build_prompt`, rebuilt from the files."""
    template = (SPIKE / "prompt.md").read_text()
    example = json.dumps(json.loads((SPIKE / "example_lamp.json").read_text()),
                         separators=(",", ":"))
    return template.replace("{{EXAMPLE}}", example).replace(
        "{{DESCRIPTION}}", (SPIKE / "description.md").read_text())


def _compact(text: str) -> str:
    return json.dumps(json.loads(text), separators=(",", ":"))


def pilot_request(compact: bool = False) -> WriteRequest:
    request = harness.load_request("pilot1")
    if not compact:
        return request
    return WriteRequest(instructions=request.instructions,
                        example_interface=_compact(request.example_interface),
                        example_model=_compact(request.example_model),
                        interface=_compact(request.interface), description=request.description)


def one_message(request: WriteRequest) -> List[Dict[str, str]]:
    """The one-user-message layout: `pomdp.generation.messages_of` (ADR T9 Amendment 3), which
    took it over from this arm."""
    return messages_of(request)


def _sha(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def _dump(data: Any) -> str:
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sample_path(arm: str, sample: int, root: pathlib.Path = ROOT) -> pathlib.Path:
    return root / arm / f"s{sample:02d}.json"


# ── the check (recomputed by `summary`) ─────────────────────────────────────────────────────
def check(arm: str, sample: int, answer: str, prompt_sha256: str) -> Dict[str, Any]:
    """The first-answer check; for the arms with an interface, the data check when usable."""
    setup = harness.SETUPS["jam"]
    stamp = stamp_for(setup.label, MODEL, sample, prompt_sha256)
    interface = None if arm == "spike" else setup.interface()
    checked = check_answer(answer, stamp, interface)
    out: Dict[str, Any] = {"mode": "rules only" if interface is None else "interface",
                           "problems": list(checked.problems),
                           "disagreement": checked.disagreement,
                           "usable": checked.domain is not None, "data_check": None}
    if checked.domain is not None and interface is not None:
        g = Generation(sample=sample, stamp=stamp, rounds=(), domain=checked.domain,
                       problem=checked.problem)
        out["data_check"] = harness.data_check(g, "jam")
    return out


# ── the live run ────────────────────────────────────────────────────────────────────────────
def _post_spike(prompt: str, sample: int) -> Dict[str, Any]:
    body = {"model": MODEL, "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"seed": sample, **SPIKE_OPTIONS}}
    request = urllib.request.Request(SPIKE_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(request, timeout=3600) as resp:
        reply = json.load(resp)
    message = reply.get("message", {})
    thinking = message.get("thinking")
    return {"raw_completion": message.get("content", ""),
            "answer": message.get("content", ""),
            "thinking_chars": len(thinking) if thinking else 0,
            "prompt_tokens": reply.get("prompt_eval_count"),
            "completion_tokens": reply.get("eval_count"),
            "done_reason": reply.get("done_reason"),
            "seconds": round(time.time() - start, 2), "error": None}


def _record(record: Any) -> Dict[str, Any]:
    return {"raw_completion": record.raw_completion, "answer": record.answer,
            "thinking_chars": record.thinking_chars, "prompt_tokens": record.prompt_tokens,
            "completion_tokens": record.completion_tokens, "cut": record.cut,
            "parse_error": getattr(record, "parse_error", None),
            "attempts": record.attempts, "seconds": record.seconds, "error": record.error}


def run_live(root: pathlib.Path = ROOT) -> None:
    if os.environ.get("MAAOS_LIVE_LM") != "1":
        raise SystemExit("opt-in only: set MAAOS_LIVE_LM=1")
    from tests import t9_live
    # The `compact` arm was made with pilot1's layout (DSPy's ChatAdapter) and pilot1's options;
    # the current writer keeps that layout as `layout="chat"` (its options are Amendment 3's).
    writer = t9_live.build_writer(MODEL, layout="chat")
    compact_request = pilot_request(compact=True)
    messages = {
        "spike": [{"role": "user", "content": spike_prompt()}],
        "one_message": one_message(pilot_request()),
        "compact": writer.messages(compact_request),
        "one_message_compact": one_message(compact_request),
    }
    live_options = {"spike": dict(SPIKE_OPTIONS, seed="the sample number",
                                  transport="direct POST to /api/chat, no format key"),
                    "one_message": dict(t9_live.options(), adapter="none"),
                    "compact": t9_live.options("chat"),
                    "one_message_compact": dict(t9_live.options(), adapter="none")}
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "manifest.json").exists():
        (root / "prompts.json").write_text(_dump(messages), encoding="utf-8")
        (root / "manifest.json").write_text(_dump({
            "run": RUN, "domain": "jam", "model": MODEL, "samples": list(SAMPLES),
            "arms": {arm: {"what": ARM_TEXT[arm], "messages_sha256": _sha(messages[arm]),
                           "options": live_options[arm]} for arm in ARMS},
            "first answers only": True, "versions": t9_live.versions(),
            "date": datetime.date.today().isoformat()}), encoding="utf-8")
    elif _read(root / "prompts.json") != messages:
        raise SystemExit(f"{RUN}: the stored prompts differ from the current ones")
    for arm in ARMS:
        (root / arm).mkdir(exist_ok=True)
        for sample in SAMPLES:
            path = sample_path(arm, sample, root)
            if path.exists():
                continue
            try:
                if arm == "spike":
                    call = _post_spike(messages[arm][0]["content"], sample)
                elif arm == "compact":
                    writer.complete(compact_request, sample)
                    record = writer.records[-1]
                    if record.messages != messages[arm]:
                        raise AssertionError("the DSPy messages differ from prompts.json")
                    call = _record(record)
                else:
                    call = _record(writer.complete_messages(messages[arm], sample))
            except (t9_live.TransportError, OSError) as e:
                print(f"{arm} s{sample:02d}: transport failure, not stored: {e}", flush=True)
                continue
            data = {"arm": arm, "sample": sample, "model": MODEL, **call,
                    "check": check(arm, sample, call["answer"], _sha(messages[arm]))}
            path.write_text(_dump(data), encoding="utf-8")
            c = data["check"]
            dc = c["data_check"]
            print(f"{arm} s{sample:02d}: {len(c['problems'])} problems, usable {c['usable']}, "
                  f"unexplained {dc['unexplained'] if dc else '-'}", flush=True)


# ── structure markers (offline; the functions live in `tests.t9_generation`) ────────────────
def pilot_markers(run: str = "pilot1") -> Dict[str, List[Dict[str, Any]]]:
    """The markers of every final answer of a stored generation run, per model."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for model in harness.manifest(run)["models"]:
        out[model] = [dict(sample=s["sample"], **structure_markers(s["calls"][-1]["answer"]))
                      for s in harness.stored_samples(run, model)]
    return out


# ── the summary (offline) ───────────────────────────────────────────────────────────────────
def _mean(values: Sequence[float]) -> Optional[float]:
    return round(sum(values) / len(values), 1) if values else None


def summary(root: pathlib.Path = ROOT) -> Dict[str, Any]:
    """Every check recomputed from the stored answers."""
    manifest = _read(root / "manifest.json")
    out: Dict[str, Any] = {"run": RUN, "model": MODEL, "arms": {}}
    for arm in ARMS:
        prompt_sha = manifest["arms"][arm]["messages_sha256"]
        rows = []
        for path in sorted((root / arm).glob("s[0-9][0-9].json")):
            data = _read(path)
            c = check(arm, data["sample"], data["answer"], prompt_sha)
            rows.append({"sample": data["sample"], "check": c,
                         "markers": structure_markers(data["answer"]),
                         "prompt_tokens": data["prompt_tokens"],
                         "completion_tokens": data["completion_tokens"],
                         "seconds": data["seconds"], "thinking_chars": data["thinking_chars"]})
        out["arms"][arm] = {
            "samples": rows,
            "totals": {
                "samples": len(rows),
                "usable_first": sum(1 for r in rows if r["check"]["usable"]),
                "consistent": sum(1 for r in rows if r["check"]["data_check"] is not None
                                  and r["check"]["data_check"]["unexplained"] == 0),
                "unexplained": [r["check"]["data_check"]["unexplained"]
                                if r["check"]["data_check"] else None for r in rows],
                "markers": marker_counts([r["markers"] for r in rows]),
                "mean_prompt_tokens": _mean([r["prompt_tokens"] or 0 for r in rows]),
                "mean_completion_tokens": _mean([r["completion_tokens"] or 0 for r in rows]),
                "mean_seconds": _mean([r["seconds"] or 0 for r in rows]),
                "mean_thinking_chars": _mean([r["thinking_chars"] or 0 for r in rows]),
            },
        }
    return out


# ── diag2 (ADR T9 Amendment 5) ──────────────────────────────────────────────────────────────
DIAG2 = "diag2"
DIAG2_ROOT = harness.REPLIES / DIAG2
DIAG2_ARMS = ("think", "cot", "demo")
DIAG2_SAMPLES = tuple(range(1, 11))
CORPUS = harness.REPO / "docs" / "thesis" / "spikes" / "g0_dspy" / "corpus.json"
DEMO_ID = "lift-24"
EXCLUDED_FAMILY = "rooms"

#: The block of the arm `cot`, word for word from the ADR.
ANSWER_FORMAT = """ANSWER FORMAT
Answer in two parts. First write the line REASONING and, under it, think step by step in order
to write the model. Then write the line MODEL and, under it, the JSON object and nothing else."""
REASONING_LINE = "REASONING"
MODEL_LINE = "MODEL"
SECOND_INTERFACE_HEADING = "SECOND EXAMPLE INTERFACE (another domain)"
SECOND_DESCRIPTION_HEADING = "SECOND EXAMPLE ENVIRONMENT DESCRIPTION"
SECOND_MODEL_HEADING = ("SECOND EXAMPLE MODEL (written for the second example's INTERFACE and "
                        "DESCRIPTION)")

DIAG2_TEXT = {
    "think": "pilot2's configuration with the model's thinking on (reasoning_effort on the "
             "dspy LM; LiteLLM sends Ollama think: true)",
    "cot": "pilot2's configuration with dspy.ChainOfThought; the ANSWER FORMAT block is the "
           "last block of the first user message; the answer is the text after the last line "
           "MODEL",
    "demo": "pilot2's configuration with one DSPy demo (lift-24) between the lamp example and "
            "INTERFACE",
}


def _deletes_with_wildcard(model: Dict[str, Any]) -> bool:
    for skill in model["domain"]["skills"]:
        groups = [skill.get("effects") or []] + [o["effects"] for o in skill.get("outcomes") or []]
        if any(not e["positive"] and "*" in e["predicate"]["args"] for g in groups for e in g):
            return True
    return False


def choose_demo(corpus: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The ADR's rule: the first item of the file in the training split, outside the `rooms`
    family, with a skill that deletes a position with `*`."""
    for item in corpus:
        if (item["split"] == "train" and item["family"] != EXCLUDED_FAMILY
                and _deletes_with_wildcard(item["model"])):
            return item
    raise LookupError("no corpus item satisfies the demo rule")


def corpus() -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = _read(CORPUS)
    return data


def demo_parts(item: Dict[str, Any]) -> Dict[str, str]:
    """The demo's three parts: its interface (`render(interface_of(...))` of its own model), its
    description, its model (`render`)."""
    model = item["model"]
    domain = DomainIR.from_canonical(model["domain"])
    problem = ProblemIR.from_canonical(model["problem"])
    return {"interface": render(interface_of(domain, problem)),
            "description": item["description"], "model": render(model)}


def the_demo() -> Dict[str, str]:
    item = choose_demo(corpus())
    if item["id"] != DEMO_ID:
        raise AssertionError(f"the demo rule gives {item['id']}, the ADR names {DEMO_ID}")
    return demo_parts(item)


def _blocks(write: WriteRequest, *, cot: bool,
            demo: Optional[Dict[str, str]]) -> List[str]:
    blocks = [write.instructions,
              EXAMPLE_INTERFACE_HEADING + "\n" + write.example_interface,
              EXAMPLE_MODEL_HEADING + "\n" + write.example_model]
    if demo is not None:
        blocks += [SECOND_INTERFACE_HEADING + "\n" + demo["interface"],
                   SECOND_DESCRIPTION_HEADING + "\n" + demo["description"],
                   SECOND_MODEL_HEADING + "\n" + demo["model"]]
    blocks += [INTERFACE_HEADING + "\n" + write.interface,
               DESCRIPTION_HEADING + "\n" + write.description]
    if cot:
        blocks.append(ANSWER_FORMAT)
    return blocks


def layout(request: Request, *, cot: bool = False,
           demo: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    """`messages_of` with the arm's blocks added (one user message; a revise request adds the
    previous answer and the problems text)."""
    write = request.write if isinstance(request, ReviseRequest) else request
    first = {"role": "user", "content": "\n\n".join(_blocks(write, cot=cot, demo=demo))}
    if isinstance(request, ReviseRequest):
        return [first, {"role": "assistant", "content": request.previous_answer},
                {"role": "user", "content": request.problems}]
    return [first]


def diag2_messages(request: Request, arm: str) -> List[Dict[str, str]]:
    """The messages of an arm of `diag2` (pure)."""
    if arm == "think":
        return messages_of(request)
    if arm == "cot":
        return layout(request, cot=True)
    if arm == "demo":
        return layout(request, demo=the_demo())
    raise ValueError(f"no arm {arm!r} in diag2; known: {DIAG2_ARMS}")


def split_answer(completion: str) -> Dict[str, Any]:
    """The arm `cot`'s parse: `model` is the text after the last line that is exactly `MODEL`,
    or the whole completion when there is none; `reasoning` is the text before that line (a
    first line `REASONING` dropped), or None."""
    lines = completion.split("\n")
    marks = [i for i, line in enumerate(lines) if line == MODEL_LINE]
    if not marks:
        return {"reasoning": None, "model": completion, "model_line": False}
    i = marks[-1]
    before = lines[:i]
    if before and before[0] == REASONING_LINE:
        before = before[1:]
    return {"reasoning": "\n".join(before), "model": "\n".join(lines[i + 1:]),
            "model_line": True}


def diag2_arm(arm: str) -> Any:
    """The `tests.t9_live.Arm` of an arm (no dspy import here)."""
    from tests import t9_live
    if arm == "think":
        return t9_live.Arm("think", think=True, expected=messages_of)
    if arm == "cot":
        return t9_live.Arm("cot", module="chain_of_thought",
                           render=lambda r, demos: _no_demos(layout(r, cot=True), demos),
                           split=split_answer, expected=lambda r: layout(r, cot=True))
    if arm == "demo":
        demo = the_demo()
        return t9_live.Arm("demo", demo_id=DEMO_ID, demo=demo,
                           render=lambda r, demos: layout(r, demo=_one_demo(demos)),
                           expected=lambda r: layout(r, demo=demo))
    raise ValueError(f"no arm {arm!r} in diag2; known: {DIAG2_ARMS}")


def _no_demos(messages: List[Dict[str, str]], demos: Sequence[Any]) -> List[Dict[str, str]]:
    if demos:
        raise ValueError("the arm has no demos")
    return messages


def _one_demo(demos: Sequence[Dict[str, str]]) -> Dict[str, str]:
    if len(demos) != 1:
        raise ValueError(f"the arm demo has one demo, dspy handed over {len(demos)}")
    return dict(demos[0])


def diag2_run(arm: str) -> str:
    return f"{DIAG2}/{arm}"


def diag2_manifest() -> Dict[str, Any]:
    """The fixed part of `diag2/manifest.json` (no date, no versions)."""
    demo = the_demo()
    return {"run": DIAG2, "domain": "jam", "model": MODEL, "samples": list(DIAG2_SAMPLES),
            "arms": {arm: {"what": DIAG2_TEXT[arm], "run": diag2_run(arm)}
                     for arm in DIAG2_ARMS},
            "answer_format_block": ANSWER_FORMAT,
            "demo": {"id": DEMO_ID, "rule": "the first item of the corpus file in the training "
                                            "split, outside the rooms family, with a skill that "
                                            "deletes a position with *",
                     "sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest()
                                for k, v in demo.items()},
                     "headings": [SECOND_INTERFACE_HEADING, SECOND_DESCRIPTION_HEADING,
                                  SECOND_MODEL_HEADING]}}


def run_diag2(arms: Sequence[str] = DIAG2_ARMS, root: pathlib.Path = DIAG2_ROOT) -> None:
    if os.environ.get("MAAOS_LIVE_LM") != "1":
        raise SystemExit("opt-in only: set MAAOS_LIVE_LM=1")
    from tests import t9_live
    root.mkdir(parents=True, exist_ok=True)
    fixed = diag2_manifest()
    path = root / "manifest.json"
    if path.exists():
        stored = _read(path)
        if {k: stored[k] for k in fixed} != fixed:
            raise SystemExit(f"{DIAG2}: the stored manifest differs from the current arms")
    else:
        path.write_text(_dump(dict(fixed, options={
            arm: t9_live.options(arm=diag2_arm(arm)) for arm in DIAG2_ARMS},
            versions=t9_live.versions(), date=datetime.date.today().isoformat())),
            encoding="utf-8")
    for arm in arms:
        a = diag2_arm(arm)
        harness.run_live(diag2_run(arm), harness.SETUPS["jam"], [MODEL], DIAG2_SAMPLES,
                         lambda m, a=a: t9_live.build_writer(m, arm=a),
                         live_options=t9_live.options(arm=a), versions=t9_live.versions(),
                         log=lambda s, arm=arm: print(f"{arm}: {s}", flush=True))


def diag2_summary() -> Dict[str, Any]:
    """Per arm: pilot2's summary of the arm's run, and the reasoning part of its calls."""
    out: Dict[str, Any] = {"run": DIAG2, "model": MODEL, "arms": {}}
    for arm in DIAG2_ARMS:
        run = diag2_run(arm)
        if not (harness.run_dir(run) / "manifest.json").exists():
            continue
        s = harness.summary(run)
        calls = [c for data in harness.stored_samples(run, MODEL) for c in data["calls"]]
        s["reasoning"] = {
            "calls": len(calls),
            "model_line": sum(1 for c in calls if c.get("model_line")),
            "mean_reasoning_chars": _mean([len(c.get("reasoning") or "") for c in calls]),
        }
        out["arms"][arm] = s
    return out


def diag2_table(s: Dict[str, Any]) -> str:
    lines = []
    for arm, a in s["arms"].items():
        lines.append(f"arm {arm}: model-line {a['reasoning']['model_line']} of "
                     f"{a['reasoning']['calls']} calls, mean reasoning chars "
                     f"{a['reasoning']['mean_reasoning_chars']}")
        lines.append(harness.table(a))
    return "\n".join(lines)


def table(s: Dict[str, Any]) -> str:
    lines = ["| arm | samples | usable first | consistent | unexplained | prompt tok | "
             "completion tok | s | thinking chars |", "|---|" + "---|" * 8]
    for arm, a in s["arms"].items():
        t = a["totals"]
        lines.append(f"| {arm} | {t['samples']} | {t['usable_first']} | {t['consistent']} | "
                     f"{t['unexplained']} | {t['mean_prompt_tokens']} | "
                     f"{t['mean_completion_tokens']} | {t['mean_seconds']} | "
                     f"{t['mean_thinking_chars']} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--diag2", action="store_true", help="the run diag2 (Amendment 5)")
    parser.add_argument("--arms", nargs="+", default=list(DIAG2_ARMS), choices=DIAG2_ARMS)
    args = parser.parse_args(argv)
    if args.diag2:
        if args.live:
            run_diag2(args.arms)
        s2 = diag2_summary()
        print(diag2_table(s2))
        if args.write or args.live:
            (DIAG2_ROOT / "summary.json").write_text(_dump(s2), encoding="utf-8")
        return 0
    if args.live:
        run_live()
    s = summary()
    print(table(s))
    if args.write or args.live:
        (ROOT / "summary.json").write_text(_dump(s), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
