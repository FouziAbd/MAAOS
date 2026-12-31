"""T15, N5: a small sample of the live request path on Jam development data (ADR T15, A.21).

    python3 -B docs/thesis/results/t15/development/n5/n5_pilot.py COMMAND

    protocol          writes `protocol.json`: units, limits, client. No request is sent
    rehearse CASE     the same code against a server of this script, which invents the answers
    live              the sample, once (needs MAAOS_LIVE_LM=1 and MAAOS_JULIA=1)
    replay            the stored answers through the learners again, offline

It runs from the root of the repository and changes nothing of the harness. The pass is `collect` of
`tests/t15_runs.py` with the client, the ledger, the account and the diagnostic file of the final live
pass. The working files go to the folder that N5_PLACE names, outside of the repository.

Four limits hold together, and the first that is reached ends the sample:
  1. the ledger: 60 logical requests and USD 0.50. Before every request the price of three attempts of
     the largest size has to be left;
  2. `Guard`: a request is sent only when all three of its attempts still fit under 60;
  3. `counted`, where HTTP leaves the program: attempt 61 is refused, and so is another address;
  4. the units: nine starts of Jam under the arms L, H0 and H1, 40 episodes each.
A sample that was stopped or interrupted is not continued."""
import argparse
import collections
import dataclasses
import http.server
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

LIBRARY = Path(importlib.util.find_spec("litellm").origin).parent
# Both are set for this process alone, before anything of the client is loaded: the token table and the
# table of prices that the library brings with it, instead of a download.
os.environ["TIKTOKEN_CACHE_DIR"] = str(LIBRARY / "litellm_core_utils" / "tokenizers")
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
sys.path.insert(0, str(Path.cwd()))

from tests import t9_live, t15_data as D, t15_diagnostics as X, t15_loop as L, t15_runs as R  # noqa: E402

FOLDER = "docs/thesis/results/t15/development/n5"
MODEL = "gemma4:31b-cloud"
MOST_REQUESTS, MOST_ATTEMPTS, MOST_DOLLARS = 60, 60, "0.50"
ARMS, EPISODES = ("L", "H0", "H1"), 40
STARTS = (
    "R1:Goto/outcome:agent=A", "R1:Goto/outcome:at(B,handle_left)", "R1:Goto/outcome:at(agent,goal)",
    "R1:Goto/observation/status:at(agent,place)", "R1:CooperateOpen/outcome:jammed(door)",
    "R1:CooperateOpen/observation/status:open(door)", "R1:ClearJam/outcome:jammed(door)",
    "R2:Goto:+:handle(place)", "R2:Goto:-:at(*,place)")
ARRANGEMENT = {"workers": 3, "team": 2}                   # arrangement 4 of A.19


def given_for(solver):
    return R.development(D.JAM, STARTS, ARMS, horizon=EPISODES, episodes=(1, 2), settings=solver.settings)


def approval(run, folder):
    return {
        "approval": "N5", "set": D.DEVELOPMENT, "benchmark": None, "protocol": run.sha256, "folder": folder,
        "logical requests": MOST_REQUESTS, "provider attempts": MOST_ATTEMPTS, "pauses": R.PAUSES,
        "US dollars at most": MOST_DOLLARS,
        "US dollars for a million prompt tokens": "0.14",
        "US dollars for a million completion tokens": "0.40",
        "prompt tokens of an attempt at most": 40_000,
        "completion tokens of an attempt at most": 32_768,
        "template tokens of an attempt at most": 500}


class Guard:
    """Limit 2. A request counts for all its attempts before it is sent."""

    def __init__(self, writer, most):
        self.writer, self.lm, self.most = writer, writer.lm, most       # the diagnostic file needs `lm`

    @property
    def records(self):
        return self.writer.records

    def complete(self, request, sample, /):
        if sum(len(r.attempts) for r in self.records) + R.CYCLE > self.most:
            raise RuntimeError(f"fewer than {R.CYCLE} of {self.most} attempts are left")
        return self.writer.complete(request, sample)


def counted(allowed, seen):
    """Limit 3. What the HTTP client sends to a model is counted, and goes to one address alone."""
    import httpx
    real = httpx.Client.send

    def send(self, request, *given, **named):
        if request.url.path == "/api/chat":
            if f"{request.url.scheme}://{request.url.host}:{request.url.port}" != allowed:
                raise RuntimeError("another address")
            if len(seen) >= MOST_ATTEMPTS:
                raise RuntimeError(f"{MOST_ATTEMPTS} attempts are made")
            seen.append(time.time())
        return real(self, request, *given, **named)
    return mock.patch.object(httpx.Client, "send", send)


def collected(root, live, folder, address, solver, versions, *, allowed=None, guard=MOST_ATTEMPTS, made=0,
              **clock):
    """The pass, to its end or to the limit that stopped it."""
    given, seen, ended, said = given_for(solver), [0.0] * made, "by itself", None
    run, watch = R.Run(root / "work", given, solver, live=True), L.Watchdog(log=root / "machine.jsonl")
    with counted(allowed or address, seen), watch.looking(), X.Observed(
            Guard(t9_live.build_repair_writer(MODEL, api_base=address), guard),
            X.Diary(root / "diagnostics.jsonl", R.CYCLE)) as writer:
        try:
            said = R.collect(run, R.Live(live), writer, versions, requests=MOST_REQUESTS,
                             authorization=approval(run, folder), watch=watch.check,
                             **(ARRANGEMENT if solver.kind == R.julia().kind else {}), **clock)
        except (R.Refused, R.Defect) as error:
            ended = f"{type(error).__name__}: {str(error)[-100:]}"
    return {"ended": ended, "said": said, "attempts at HTTP": len(seen) - made, "memory": watch.peaks()}


# ── the rehearsal ───────────────────────────────────────────────────────────────────────────
class Clock:
    """The pauses of 30 minutes are not waited for."""
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


NOTHING, BROKEN = '{"diagnosis": [], "patches": []}', "no JSON"
MEAN = (6_421, 3_150)                                     # tokens of the final answers of T14
#: The text and the tokens of every answer, which attempts fail, and what else is different.
CASES = {
    "normal": (NOTHING, MEAN, lambda n: False, {}),
    "malformed": (BROKEN, MEAN, lambda n: False, {}),
    "longest": (NOTHING, (8_269, 32_768), lambda n: False, {}),
    "flaky": (NOTHING, MEAN, lambda n: n % 3 < 2, {}),
    "down": (NOTHING, MEAN, lambda n: True, {}),
    "without the guard": (BROKEN, MEAN, lambda n: False, {"guard": 1_000}),
    "after 60 attempts": (NOTHING, MEAN, lambda n: False, {"guard": 1_000, "made": MOST_ATTEMPTS}),
    "another address": (NOTHING, MEAN, lambda n: False, {"allowed": "http://127.0.0.1:1"})}


def server(case):
    text, (prompt, completion), fails, _ = CASES[case]
    posts = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status, body = 200, "{}"
            if self.path == "/api/chat":
                posts.append(self.path)
                status, body = (500, '{"error": "made up"}') if fails(len(posts) - 1) else (200, json.dumps({
                    "model": MODEL, "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                    "prompt_eval_count": prompt, "eval_count": completion,
                    "message": {"role": "assistant", "content": text, "thinking": "made up"}}))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass
    served = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=served.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{served.server_address[1]}", posts


def spent(live, allowed):
    """Of the ledger: its requests, its attempts, and the dollars that are known and set aside."""
    lines = [json.loads(x) for x in (live / "ledger.jsonl").read_text().splitlines()]
    cycles, first = [x for x in lines if x["event"] == "cycle"], [
        x for x in lines if x["event"] == "sent" and x["cycle"] == 1]
    prices = R.Prices(allowed)
    known, aside = (sum(x) for x in zip((0, 0), *map(prices.cost, cycles)))
    return {"requests": len(first), "by arm": dict(collections.Counter(x["arm"] for x in first)),
            "revisions": sum(x["kind"] == "revise" for x in first),
            "attempts": sum(x["attempts"] for x in cycles), "pauses": sum(x["event"] == "pause" for x in lines),
            "largest request, bytes": max(x["bytes"] for x in first),
            "USD known": round(float(known), 6), "USD set aside": round(float(aside), 6)}


def rehearse(case, julia):
    os.environ[t9_live.LIVE_ENV] = "1"                    # the real client; its server is the one of this script
    root = Path(tempfile.mkdtemp(prefix="n5-", dir=place()))
    began, solver, clock = time.time(), R.julia() if julia else R.qmdp(), Clock()
    address, posts = server(case)
    os.environ["OLLAMA_API_BASE"] = address
    live = root / "live"

    def once():
        return collected(root, live, str(live), address, solver, {"rehearsal": "1"}, clock=clock,
                         sleep=clock.sleep, **CASES[case][3])
    with mock.patch.object(R, "ACCOUNTS", root / "accounts"):
        found, before = once(), len(posts)
        ledger = spent(live, approval(R.Run(root / "work", given_for(solver), solver, live=True), str(live)))
        again = once()["ended"]
    diary = X.read(root / "diagnostics.jsonl")["attempts"]
    out = {
        "case": case, "solver": solver.kind, "ended": found["ended"], "attempts at the server": before,
        "ledger": ledger, "within the limits": before <= MOST_ATTEMPTS and ledger["requests"] <= MOST_REQUESTS
        and ledger["USD known"] + ledger["USD set aside"] <= float(MOST_DOLLARS),
        "started again": again, "attempts of the second start": len(posts) - before,
        "diagnostic file": dict(collections.Counter(a["status"] for a in diary))}
    if found["ended"] == "by itself":
        R.replay(R.Run(root / "replay", given_for(solver), solver), R.Live(live))
        out["replayed offline"], out["attempts of the replay"] = True, len(posts) - before
    print(json.dumps({**out, "seconds": round(time.time() - began)}), flush=True)
    shutil.rmtree(root)


# ── the sample ──────────────────────────────────────────────────────────────────────────────
def place():
    root = Path(os.environ["N5_PLACE"])
    R.require(D.ROOT not in root.resolve().parents, "the working files stay outside of the repository")
    root.mkdir(parents=True, exist_ok=True)
    return root


def stated():
    """What is committed before the first request."""
    solver = R.julia()
    with tempfile.TemporaryDirectory(dir=place()) as scratch:
        run = R.Run(Path(scratch) / "work", given_for(solver), solver, live=True)
        client = R.asked_with(versions())
        R.require(client["model"] == MODEL, "the client of T14 has another model")
        return {"authorization": approval(run, f"{FOLDER}/live"), "asked with": client, "code": run.job.code,
                "units": len(given_for(solver)["units"]), "starts": list(STARTS), "arms": list(ARMS),
                "episodes": EPISODES, "streams": 1, "solver": [solver.kind, dataclasses.asdict(solver.settings)],
                "script": R.DP.sha256(Path(__file__).read_bytes())}


def versions():
    return {**t9_live.versions(), **{n: importlib.metadata.version(n) for n in ("litellm", "tiktoken")}}


def sample():
    root, folder = place() / "sample", D.ROOT / FOLDER
    R.require(json.loads((folder / "protocol.json").read_bytes()) == json.loads(json.dumps(stated())),
              "the committed protocol is of another script, client, code or solver")
    R.require(not root.exists() and not (folder / "live").exists(), "the sample is made once")
    root.mkdir()
    began = time.time()
    out = collected(root, folder / "live", f"{FOLDER}/live", t9_live.OLLAMA, R.julia(), versions())
    (root / "end.json").write_text(json.dumps({**out, "seconds": time.time() - began}, indent=1) + "\n")
    print(json.dumps(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("protocol", "rehearse", "live", "replay"))
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("--julia", action="store_true", help="the pinned solver in a rehearsal")
    said = parser.parse_args()
    if said.command == "rehearse":
        rehearse(said.case, said.julia)
    elif said.command == "live":
        sample()
    elif said.command == "protocol":
        os.environ[t9_live.LIVE_ENV] = "1"                # to ask for the versions
        (D.ROOT / FOLDER / "protocol.json").write_text(json.dumps(stated(), indent=1, sort_keys=True) + "\n")
    else:
        solver = R.julia()
        with tempfile.TemporaryDirectory(dir=place()) as scratch:
            R.replay(R.Run(Path(scratch) / "work", given_for(solver), solver), R.Live(D.ROOT / FOLDER / "live"))
        print(json.dumps({"replayed": f"{FOLDER}/live"}))


if __name__ == "__main__":
    main()
