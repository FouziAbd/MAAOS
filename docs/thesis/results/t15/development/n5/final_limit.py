"""T15, A.21: the runner's own ledger under proposed limits of the final live pass, with invented passes.

    python3 -B docs/thesis/results/t15/development/n5/final_limit.py CASE LIMIT      one row, as JSON

Nothing is sent. Every event goes through `Ledger` of `tests/t15_runs.py`, which refuses a request when the
price of three attempts of the largest size is not left. An answer costs what one of T14's validation cost,
drawn with replacement; that is the dearest of the three sets that `n5_measure.py` compares."""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from tests import t15_data as D, t15_runs as R  # noqa: E402

REQUESTS, DEAREST, LONGEST = 5_376, (5_035, 14_013), (8_269, 32_768)
#: By the number of the request: the share of its attempts that fail, and the tokens of every answer.
CASES = {
    "no attempt fails": (lambda n: 0.0, None),
    "1 percent of the attempts fail": (lambda n: 0.01, None),
    "5 percent of the attempts fail": (lambda n: 0.05, None),
    "10 percent of the attempts fail": (lambda n: 0.10, None),
    "1 percent, and 200 requests in a row have no answer": (lambda n: 1.0 if 2_000 <= n < 2_200 else 0.01, None),
    "every answer as dear as the dearest of T14": (lambda n: 0.0, DEAREST),
    "every answer of the longest length": (lambda n: 0.0, LONGEST)}


class Account:
    """The account of the runner, in memory."""

    def __init__(self, limit):
        self.authorization = {**json.loads((Path(__file__).parent / "protocol.json").read_bytes())["authorization"],
                              "US dollars at most": limit}
        self.lines = []

    def events(self):
        return tuple(self.lines)

    def append(self, line):
        self.lines.append(line)


def played(case, limit, folder):
    share, always = CASES[case]
    rows = map(json.loads, (D.ROOT / "docs/thesis/results/t14/replies/validation.jsonl").read_text().splitlines())
    drawn = [(r["prompt_tokens"], r["completion_tokens"]) for r in rows]
    rng, ledger = random.Random(f"t15|final limit|{case}"), R.Ledger(Path(folder) / "l", REQUESTS, "", Account(limit))
    most, stopped = 0, False
    for n in range(REQUESTS):
        key = (n, f"{n:064x}")
        for cycle in (1, 2):
            left = ledger.left(key, 0)
            stopped = not R.enough(left)                  # the runner writes its stop here, and nothing follows
            if stopped:
                break
            ledger.write("sent", unit=n, arm="H1", end=10, round=0, request=key[1], cycle=cycle, kind="request",
                         sample=n, bytes=22_000, left=left, run="")
            most = max(most, sum(ledger.cost()))
            failed = 0
            while failed < R.CYCLE and rng.random() < share(n):
                failed += 1
            ok = failed < R.CYCLE
            log = [{"cycle": cycle, "attempt": i, "seconds": 0.0, "error": "x"} for i in range(failed + ok)]
            ledger.write("cycle", unit=n, request=key[1], cycle=cycle, attempts=len(log), log=log, ok=ok, billed=ok,
                         interrupted=False, tokens=list(always or rng.choice(drawn)) if ok else [None, None])
            if ok or cycle == 2 or ledger.pauses == R.PAUSES:
                break
            ledger.write("pause", unit=n, arm="H1", request=key[1], pause=ledger.pauses + 1)
            ledger.write("resumed", unit=n, request=key[1])
        if stopped:
            break
    known, aside = ledger.cost()
    return {"limit": float(limit), "case": case, "requests sent": len(ledger.sent),
            "stopped by the limit": stopped, "without an answer": sum(not ledger.answered(k) for k in ledger.sent),
            "USD of the answers": round(float(known), 2), "USD set aside": round(float(aside), 2),
            "most at any moment, USD": round(float(most), 2), "within the limit": most <= R.Fraction(limit)}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        print(json.dumps(played(sys.argv[1], sys.argv[2], scratch)))
