#!/usr/bin/env python3
"""Claude Code PreToolUse hook (Bash) for MAAOS.

Asks the user before a shell command that starts a live language-model run:

- `MAAOS_LIVE_LM=1` set for a command or exported (the opt-in of the live tests and of
  `tests/t9_live.py`; the code compares with the string "1", so other values do not ask);
- `ollama run ...`;
- `--nl live` on any command line (the permission rule in `.claude/settings.json` only
  matches it as the first argument of the runner).

It never denies: an owner-approved run stays possible with one confirmation. For a
`MAAOS_LIVE_LM=1` run the question also says whether the working tree is clean, because a
live run is prepared and committed before its first call.

It reads the command text only. A live call made from inside a script that sets the
variable itself is not seen.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

# A command starts at the beginning of the text or after a separator. Words that may stand
# before the command itself: other VAR=value assignments and a few wrappers.
START = r"(?:^|[\n;&|(){}]|\$\()\s*"
PREFIX = r"(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S*|env|export|sudo|time|nohup|exec|command)\s+)*"

LIVE_FLAG = re.compile(START + PREFIX + r"MAAOS_LIVE_LM=(?:1|'1'|\"1\")(?=[\s;&|)]|$)")
OLLAMA_RUN = re.compile(START + PREFIX + r"ollama\s+run(?=\s|$)")
NL_LIVE = re.compile(r"(?:^|\s)--nl(?:=|\s+)live(?=[\s;&|)]|$)")


def triggers(command: str) -> List[str]:
    found: List[str] = []
    if LIVE_FLAG.search(command):
        found.append("it sets MAAOS_LIVE_LM=1")
    if OLLAMA_RUN.search(command):
        found.append("it calls `ollama run`")
    if NL_LIVE.search(command):
        found.append("it passes `--nl live`")
    return found


def uncommitted(project: Path) -> Optional[int]:
    """Number of changed or untracked paths, or None when git cannot say."""
    try:
        done = subprocess.run(["git", "status", "--porcelain"], cwd=project, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5)
    except Exception:
        return None
    if done.returncode != 0:
        return None
    return len([line for line in done.stdout.splitlines() if line.strip()])


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0
    command = (payload.get("tool_input") or {}).get("command")
    if not isinstance(command, str):
        return 0
    try:
        found = triggers(command)
    except Exception:
        return 0                                      # a broken hook must not block work
    if not found:
        return 0
    reason = ("This command starts a live language-model run: " + "; ".join(found) + ". "
              "Live runs are opt-in (CLAUDE.md). Confirm to allow this one command.")
    if "it sets MAAOS_LIVE_LM=1" in found:
        project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd")
                       or os.getcwd()).resolve()
        count = uncommitted(project)
        if count == 0:
            reason += " The working tree is clean."
        elif count is not None:
            reason += (f" The working tree has {count} uncommitted path(s): the preparation "
                       "of this run is not fully committed.")
    json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                      "permissionDecision": "ask",
                                      "permissionDecisionReason": reason}}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
