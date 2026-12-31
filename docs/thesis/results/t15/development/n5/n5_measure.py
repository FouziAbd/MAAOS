"""T15, N5: what the sample measured, and what it means for the limit of the final live pass (A.21).

    python3 -B docs/thesis/results/t15/development/n5/n5_measure.py [--diagnostics FILE] [--out FILE]

It reads the committed ledger and answers of `live/` beside it and the stored replies of T14, and sends
nothing. The diagnostic file is not committed (A.20); without it that part is left out. The last part
plays the ledger of the final live pass with the runner's own prices: answers cost what an answer of the
named set cost, drawn with replacement, and each attempt fails with the same probability, alone."""
import argparse
import collections
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from tests import t15_data as D, t15_diagnostics as X, t15_runs as R  # noqa: E402

HERE = Path(__file__).resolve().parent
REPLIES = D.ROOT / "docs/thesis/results/t14/replies"
FINAL_REQUESTS, FINAL_ATTEMPTS = 5_376, 16_137            # the ceilings of 16.4
FAILED = (0.0, 0.01, 0.05, 0.10)                          # the share of failed attempts
PLAYS = 400


def spread(values):
    v = sorted(values)
    return {"number": len(v), "mean": round(statistics.fmean(v), 6), "median": round(statistics.median(v), 6),
            "95 of 100 at most": v[max(0, -(-95 * len(v) // 100) - 1)], "largest": v[-1]} if v else None


def measured(live):
    header = json.loads((live / "header.json").read_bytes())
    lines = [json.loads(x) for x in (live / "ledger.jsonl").read_text().splitlines()]
    answers = [json.loads(x) for f in sorted((live / "answers").iterdir()) for x in f.read_text().splitlines()]
    prices = R.Prices(header["authorization"])
    sent = [x for x in lines if x["event"] == "sent" and x["cycle"] == 1]
    cycles = [x for x in lines if x["event"] == "cycle"]
    log = [a for x in cycles for a in x["log"]]
    known, aside = (sum(x) for x in zip((0, 0), *map(prices.cost, cycles)))
    good = [a for a in answers if a["answer"] is not None]
    tokens = [a["tokens"] for a in good if None not in a["tokens"]]
    return prices, answers, tokens, {
        "how it ended": lines[-1]["event"], "logical requests": len(sent),
        "by arm": dict(sorted(collections.Counter(x["arm"] for x in sent).items())),
        "by kind": dict(sorted(collections.Counter(x["kind"] for x in sent).items())),
        "attempts at the provider": sum(x["attempts"] for x in cycles),
        "failed attempts": sum(a["error"] is not None for a in log),
        "pauses": sum(x["event"] == "pause" for x in lines),
        "answers": {"stored": len(answers), "without an answer": len(answers) - len(good),
                    "usable": sum(R.usable(a) for a in good), "cut": sum(bool(a["cut"]) for a in good),
                    "without a token count": len(good) - len(tokens),
                    "finish": dict(collections.Counter(str(a["finish"]) for a in good))},
        "bytes of a request": spread([x["bytes"] for x in sent]),
        "prompt tokens": spread([t[0] for t in tokens]),
        "completion tokens, thinking included": spread([t[1] for t in tokens]),
        "seconds of an answered attempt": spread([a["seconds"] for a in log if a["error"] is None]),
        "US dollars": {"known": round(float(known), 6), "set aside": round(float(aside), 6),
                       "of an answer": spread([round(float(prices.of(t)), 6) for t in tokens])}}


def compared(path, answers):
    """The counts that the provider said against those that the ledger charged, request by request."""
    data = path.read_bytes()
    said = X.read(path)["attempts"]
    charged = {a["request"]: a["tokens"] for a in answers if a["answer"] is not None}
    ended = collections.Counter(a["status"] for a in said)
    last = {a["request"]: a for a in said if a["status"] == "answered"}
    pairs = [((last[r].get("provider") or {}), t) for r, t in charged.items() if r in last]
    both = [([p.get("input tokens"), p.get("output tokens")], t) for p, t in pairs]
    return {
        "sha256": hashlib.sha256(data).hexdigest(), "attempts by status": dict(ended),
        "answers in both": len(both), "answers in the ledger alone": len(charged) - len(both),
        "equal counts": sum(p == t for p, t in both),
        "the provider gave no count, the library filled it": sum(None in p for p, _ in both),
        "different counts": sum(None not in p and p != t for p, t in both),
        "thinking length": spread([p["thinking length"] for p, _ in pairs if p.get("thinking length") is not None]),
        "thinking length not given": sum(p.get("thinking length") is None for p, _ in pairs),
        "done reasons": dict(collections.Counter(str(p.get("done reason")) for p, _ in pairs)),
        "models": dict(collections.Counter(str(p.get("model")) for p, _ in pairs))}


def played(costs, share, largest, label):
    """The limits that `PLAYS` passes with all requests would have needed, the three free attempts of
    the last request with them, and what their answers alone cost."""
    rng = random.Random(f"t15|n5|budget|{label}|{share}")
    needed, alone = [], []
    for _ in range(PLAYS):
        total, bill, pauses = 0.0, 0.0, 0
        for _ in range(FINAL_REQUESTS):
            for cycle in (1, 2):
                failed = 0
                while failed < R.CYCLE and rng.random() < share:
                    failed += 1
                total += failed * largest
                if failed < R.CYCLE:
                    cost = rng.choice(costs)
                    total, bill = total + cost, bill + cost
                    break
                if cycle == 1 and pauses == R.PAUSES:
                    break
                pauses += cycle == 1
        needed.append(total + R.CYCLE * largest)
        alone.append(bill)
    needed.sort()
    return {"limit needed, mean": round(statistics.fmean(needed), 2),
            "limit needed, 99 of 100": round(needed[-(-99 * PLAYS // 100) - 1], 2),
            "answers alone, mean": round(statistics.fmean(alone), 2)}


def budget(prices, tokens):
    def of(name):
        rows = map(json.loads, (REPLIES / f"{name}.jsonl").read_text().splitlines())
        return [(r["prompt_tokens"], r["completion_tokens"]) for r in rows if r["answer"] is not None]
    sets = {"T14 final (Wedge)": of("final"), "T14 validation": of("validation"), "this sample (Jam)": tokens}
    costs = {name: [float(prices.of(t)) for t in listed] for name, listed in sets.items() if listed}
    largest, top = float(prices.largest), max(max(c) for c in costs.values())
    return {
        "largest cost of one attempt": largest, "of three attempts": R.CYCLE * largest,
        "of every attempt of the ceiling": round(FINAL_ATTEMPTS * largest, 2),
        "mean cost of an answer": {name: round(statistics.fmean(c), 6) for name, c in costs.items()},
        "largest cost of an answer": round(top, 6),
        f"{FINAL_REQUESTS} requests": {name: {f"{share:.0%} of the attempts fail": played(c, share, largest, name)
                                              for share in FAILED} for name, c in costs.items()},
        "limit needed when every answer costs the largest one": round(
            FINAL_REQUESTS * top + R.CYCLE * largest, 2),
        "limit needed when every answer has the longest length": round(
            FINAL_REQUESTS * float(prices.of((max(t[0] for listed in sets.values() for t in listed),
                                              prices.most[1]))) + R.CYCLE * largest, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", type=Path, default=HERE / "live")
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--out", type=Path)
    said = parser.parse_args()
    prices, answers, tokens, found = measured(said.live)
    if said.diagnostics:
        found["diagnostic file, not committed"] = compared(said.diagnostics, answers)
    found["the final live pass"] = budget(prices, tokens)
    text = json.dumps(found, indent=1) + "\n"
    said.out.write_text(text) if said.out else print(text)


if __name__ == "__main__":
    main()
