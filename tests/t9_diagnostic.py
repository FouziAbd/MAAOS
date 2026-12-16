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

from pomdp.generation import Generation, WriteRequest, check_answer, extract, stamp_for
from tests import t9_generation as harness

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
    blocks = [request.instructions,
              "EXAMPLE INTERFACE (a different domain)\n" + request.example_interface,
              "EXAMPLE MODEL (written for the example's INTERFACE)\n" + request.example_model,
              "INTERFACE\n" + request.interface,
              "ENVIRONMENT DESCRIPTION\n" + request.description]
    return [{"role": "user", "content": "\n\n".join(blocks)}]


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
    writer = t9_live.build_writer(MODEL)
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
                    "compact": t9_live.options(),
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


# ── structure markers (offline) ─────────────────────────────────────────────────────────────
def _skill(doc: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for s in doc["domain"]["skills"]:
        if isinstance(s, dict) and str(s.get("name", "")).lower() == name.lower():
            return s
    return None


def _groups(skill: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    """The effect lists of a skill: one per outcome, or the plain effects."""
    if skill.get("outcomes"):
        return [list(o.get("effects") or []) for o in skill["outcomes"]]
    return [list(skill.get("effects") or [])]


def _deletes_old_place(skill: Dict[str, Any]) -> bool:
    first = skill["parameters"][0]
    for effects in _groups(skill):
        adds = any(e["positive"] and e["predicate"]["name"] == "at"
                   and e["predicate"]["args"][:1] == [first] for e in effects)
        deletes = any(not e["positive"] and e["predicate"]["name"] == "at"
                      and e["predicate"]["args"] == [first, "*"] for e in effects)
        if adds and not deletes:
            return False
    return True


def _corridor_right(goto: Dict[str, Any]) -> bool:
    p1, p2 = goto["parameters"][0], goto["parameters"][1]
    refusing = {o["label"] for o in goto.get("outcomes") or []
                if not any(e["positive"] for e in o.get("effects") or [])}
    cases = [c for c in goto.get("outcome_cases") or []
             if c["distribution"].get("deterministic") in refusing and c["when"]]

    def has(case: Dict[str, Any], agent: str, place: str, other: str, other_place: str) -> bool:
        when = case["when"]
        return ({"equals": [p1, agent]} in when and {"equals": [p2, place]} in when
                and {"literal": {"name": "at", "args": [other, other_place]},
                     "positive": True} in when)

    a = [c for c in cases if has(c, "A", "handle_right", "B", "handle_left")]
    b = [c for c in cases if has(c, "B", "handle_left", "A", "handle_right")]
    return len(a) == 1 and len(b) == 1 and len(cases) == 2


def structure_markers(answer: str) -> Dict[str, Optional[bool]]:
    """`old_place_deleted` (Goto and Enter: every outcome that adds at(<first parameter>, ...)
    also deletes at(<first parameter>, *)) and `corridor_right` (Goto: exactly the two refusing
    cases with a non-empty `when`, each with the agent, the target handle and the blocker);
    None when the answer has no JSON object, lacks a skill or is malformed there."""
    out: Dict[str, Optional[bool]] = {"old_place_deleted": None, "corridor_right": None}
    try:
        doc = extract(answer)
        goto, enter = _skill(doc, "Goto"), _skill(doc, "Enter")
    except Exception:
        return out
    try:
        if goto is not None and enter is not None:
            out["old_place_deleted"] = _deletes_old_place(goto) and _deletes_old_place(enter)
    except Exception:
        pass
    try:
        if goto is not None:
            out["corridor_right"] = _corridor_right(goto)
    except Exception:
        pass
    return out


def pilot_markers(run: str = "pilot1") -> Dict[str, List[Dict[str, Any]]]:
    """The markers of every final answer of a stored generation run, per model."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for model in harness.manifest(run)["models"]:
        out[model] = [dict(sample=s["sample"], **structure_markers(s["calls"][-1]["answer"]))
                      for s in harness.stored_samples(run, model)]
    return out


def marker_counts(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {k: sum(1 for r in rows if r[k]) for k in ("old_place_deleted", "corridor_right")}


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
    args = parser.parse_args(argv)
    if args.live:
        run_live()
    s = summary()
    print(table(s))
    if args.write or args.live:
        (ROOT / "summary.json").write_text(_dump(s), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
