"""Validator-feedback rounds for the G0 replies (thesis phase T2e). OPT-IN: MAAOS_LIVE_LM=1.

Takes the stored first replies of a model from ../g0_structure/results/<model dir>/ and, for each
reply that is not valid against the T1 rules, sends back the original prompt, the model's own reply
and the checker's exact error list, asking it to fix only those problems. Up to --rounds rounds per
seed, same seed, same temperature, same mode (ollama JSON mode or free text) as the first reply.

    MAAOS_LIVE_LM=1 python feedback_round.py --model gemma4:31b-cloud --rounds 3
    MAAOS_LIVE_LM=1 python feedback_round.py --model gemma4:31b-cloud --rounds 3 --free-text
    python feedback_round.py --summary
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
G0 = HERE.parent / "g0_structure"
sys.path.insert(0, str(G0))
import score  # noqa: E402  (12-point rubric and reply extraction)
import validate  # noqa: E402  (the T1 rules)
from run_spike import OLLAMA, build_prompt  # noqa: E402

OUT = HERE / "results"


def check(reply: str):
    """(valid, rubric points, list of problems to report back)."""
    try:
        doc = score._extract(reply)
    except (ValueError, json.JSONDecodeError) as e:
        return False, 0, [f"the reply is not valid JSON: {e}"]
    checks, errs = score.score(doc)
    return not errs, sum(checks.values()), errs


def feedback_text(problems) -> str:
    lines = "\n".join(f"- {p}" for p in problems[:12])
    more = f"\n- ... and {len(problems) - 12} more" if len(problems) > 12 else ""
    return ("A deterministic checker of the MAAOS skill-IR rules found these problems in your JSON:\n"
            f"{lines}{more}\n\n"
            "Fix exactly these problems and change nothing else. Remember: a decision list's LAST case "
            "must have \"when\": [] (an unconditional catch-all); \"equals\" is an atom "
            "{\"equals\": [parameter, constant]}, not a predicate; \"*\" is allowed only in a negative "
            "precondition or a negative effect. Output the complete corrected JSON object only.")


def ask(model, messages, seed, json_mode):
    body = {"model": model, "stream": False, "messages": messages,
            "options": {"seed": seed, "temperature": 0.7, "num_ctx": 16384, "num_predict": 8192}}
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.load(resp).get("message", {}).get("content", "")


def run(model: str, rounds: int, free_text: bool) -> None:
    src = G0 / "results" / (model.replace(":", "_").replace("/", "_") + ("_free" if free_text else ""))
    dst = OUT / src.name
    dst.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt()
    for meta_path in sorted(src.glob("seed*.meta.json")):
        seed = json.load(open(meta_path))["seed"]
        out_path = dst / f"seed{seed:02d}.json"
        if out_path.exists():
            continue
        reply = meta_path.with_name(meta_path.name.replace(".meta.json", ".txt")).read_text()
        valid, points, problems = check(reply)
        history = [{"round": 0, "valid": valid, "rubric": points, "n_problems": len(problems),
                    "problems": problems[:12], "seconds": None, "reply": reply}]
        r = 0
        while not valid and r < rounds:
            r += 1
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply},
                        {"role": "user", "content": feedback_text(problems)}]
            t = time.time()
            try:
                reply = ask(model, messages, seed, json_mode=not free_text)
            except Exception as e:  # recorded; the seed keeps its last reply
                history.append({"round": r, "error": repr(e)[:200]})
                break
            valid, points, problems = check(reply)
            history.append({"round": r, "valid": valid, "rubric": points, "n_problems": len(problems),
                            "problems": problems[:12], "seconds": round(time.time() - t, 1), "reply": reply})
        out_path.write_text(json.dumps({"model": model, "mode": "free text" if free_text else "JSON mode",
                                        "seed": seed, "history": history}, indent=1) + "\n")
        print(f"{src.name} seed {seed}: " + " -> ".join(
            f"r{h['round']}:{'valid' if h.get('valid') else h.get('n_problems', 'err')}" for h in history), flush=True)


def summary(rounds: int = 3) -> str:
    lines = ["| model and mode | seeds | " + " | ".join(f"valid after round {k}" for k in range(rounds + 1))
             + " | mean rubric, round 0 | mean rubric, final |",
             "|---|---|" + "---|" * (rounds + 1) + "---|---|"]
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        runs = [json.load(open(f)) for f in sorted(d.glob("seed*.json"))]
        if not runs:
            continue
        cells = []
        for k in range(rounds + 1):
            cells.append(str(sum(any(h.get("valid") for h in x["history"] if h["round"] <= k) for x in runs)))
        last = [next(h for h in reversed(x["history"]) if "rubric" in h) for x in runs]
        lines.append(f"| {runs[0]['model']}, {runs[0]['mode']} | {len(runs)} | " + " | ".join(cells)
                     + f" | {sum(x['history'][0]['rubric'] for x in runs) / len(runs):.1f}"
                     + f" | {sum(h['rubric'] for h in last) / len(last):.1f} |")
    out = "\n".join(lines)
    (OUT / "table.md").write_text(out + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma4:31b-cloud")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--free-text", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(summary(a.rounds))
        return
    if os.environ.get("MAAOS_LIVE_LM") != "1":
        sys.exit("opt-in only: set MAAOS_LIVE_LM=1")
    run(a.model, a.rounds, a.free_text)


if __name__ == "__main__":
    main()
