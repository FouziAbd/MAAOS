#!/usr/bin/env python3
"""Claude Code PreToolUse hook (Bash) for MAAOS.

Denies a shell loop that waits on `pgrep -f PATTERN`. The loop's own command line contains
PATTERN, so `pgrep -f` always finds it and the loop never ends (three such loops ran for
about three hours on 2026-12-16). The denial names the alternatives.
"""

from __future__ import annotations

import json
import re
import sys

LOOP = re.compile(r"(?:^|[\s;&|(])(?:until|while)\s")
PGREP_FULL = re.compile(r"\bpgrep\b[^|;&\n]*?\s(?:-[A-Za-z]*f[A-Za-z]*|--full)(?=\s|$)")

REASON = ("This loop waits on `pgrep -f`, which also matches the loop's own command line, so "
          "it never ends. Wait by process id (`tail --pid=$PID -f /dev/null`, or "
          "`while kill -0 $PID 2>/dev/null; do sleep 5; done`), or start the command with "
          "run_in_background and wait for its completion notice.")


def waits_on_itself(command: str) -> bool:
    return bool(LOOP.search(command)) and bool(PGREP_FULL.search(command))


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0
    command = (payload.get("tool_input") or {}).get("command")
    if not isinstance(command, str) or not waits_on_itself(command):
        return 0
    json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                      "permissionDecision": "deny",
                                      "permissionDecisionReason": REASON}}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
