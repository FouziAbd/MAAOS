"""The results file of T12's gate G-C (ADR `docs/decisions/T12_CANONICAL_DBN_AND_PATCHES.md`,
decision 11 and "Implementation, after acceptance", row S4):

    python -B -m tests.t12_gate --regenerate WORK [--full] [--jobs N]

runs each T12 test module (every `tests/test_t12_*.py` but `tests/test_t12_results.py`, which
reads the file this command writes) alone in a subprocess, with `MAAOS_T12_REPORT` set to a fresh
path outside WORK, in the default mode and, with `--full`, also with `MAAOS_T12_FULL=1`; and
writes `WORK/gate.json`: canonical JSON (sorted keys, indent 1, a final newline) with the format
tag and, per mode and module, the number of tests run, the number skipped, the outcome (`OK`, or
the failure line unittest prints) and the module's report as it wrote it (None when it wrote
none). Without `--full` the `full` part is absent. No time, path or host name enters the file;
the times are printed. `--jobs N` runs N modules at a time; the file does not depend on N. The
exit code is 1 when a module failed, and the file is written all the same. Nothing else is
written into WORK. Not a test module; the default suite does not run it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
FORMAT = "maaos-t12-gate/1"
GATE_FILE = "gate.json"
#: The module that reads the committed file; it is not a module of the gate.
RESULTS_MODULE = "test_t12_results"
MODES = ("default", "full")
FULL_ENV = "MAAOS_T12_FULL"
REPORT_ENV = "MAAOS_T12_REPORT"


def modules() -> List[str]:
    """The T12 test modules, sorted by name."""
    return sorted(p.stem for p in (ROOT / "tests").glob("test_t12_*.py")
                  if p.stem != RESULTS_MODULE)


def _outcome(returncode: int, output: str) -> Tuple[int, int, str]:
    """(tests run, tests skipped, outcome) from unittest's own lines."""
    ran = re.findall(r"^Ran (\d+) tests? in ", output, re.MULTILINE)
    skipped = re.findall(r"skipped=(\d+)", output)
    lines = [line for line in output.splitlines() if line.strip()]
    if returncode == 0 and lines and lines[-1].startswith("OK"):
        outcome = "OK"
    else:
        outcome = next((line.strip() for line in reversed(lines)
                        if line.startswith("FAILED")), f"exit code {returncode}")
    return (int(ran[-1]) if ran else 0, int(skipped[-1]) if skipped else 0, outcome)


def run_module(module: str, mode: str) -> Tuple[Dict[str, Any], float]:
    """One module alone in a subprocess: its entry of the file, and its time in seconds."""
    with tempfile.TemporaryDirectory(prefix="t12-gate-") as scratch:
        report = Path(scratch) / "report.json"
        env = dict(os.environ)
        env[REPORT_ENV] = str(report)
        env.pop(FULL_ENV, None)
        if mode == "full":
            env[FULL_ENV] = "1"
        start = time.monotonic()
        done = subprocess.run([sys.executable, "-B", "-m", "unittest", f"tests.{module}"],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        seconds = time.monotonic() - start
        ran, skipped, outcome = _outcome(done.returncode, done.stderr + done.stdout)
        written: Optional[Any] = (json.loads(report.read_text(encoding="utf-8"))
                                  if report.exists() else None)
    return {"tests": ran, "skipped": skipped, "outcome": outcome, "report": written}, seconds


def dumps(data: Any) -> str:
    """The canonical text of the file: sorted keys, indent 1, a final newline."""
    return json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def regenerate(work: Path, full: bool, jobs: int) -> int:
    names = modules()
    modes = MODES if full else MODES[:1]
    tasks = [(mode, name) for mode in modes for name in names]
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        found = list(pool.map(lambda task: run_module(task[1], task[0]), tasks))
    data: Dict[str, Any] = {"format": FORMAT}
    failed = 0
    for (mode, name), (entry, seconds) in zip(tasks, found):
        data.setdefault(mode, {})[name] = entry
        failed += entry["outcome"] != "OK"
        print(f"{mode:8} {name:24} {entry['tests']:4} tests  {seconds:7.1f} s  "
              f"{entry['outcome']}")
    work.mkdir(parents=True, exist_ok=True)
    (work / GATE_FILE).write_text(dumps(data), encoding="utf-8")
    print(f"wrote {work / GATE_FILE}; {failed} module(s) failed")
    return 1 if failed else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m tests.t12_gate")
    parser.add_argument("--regenerate", metavar="WORK", required=True, type=Path,
                        help="the directory that receives gate.json")
    parser.add_argument("--full", action="store_true",
                        help=f"also run every module with {FULL_ENV}=1")
    parser.add_argument("--jobs", type=int, default=1, help="modules run at a time")
    args = parser.parse_args(argv)
    return regenerate(args.regenerate, args.full, args.jobs)


if __name__ == "__main__":
    sys.exit(main())
