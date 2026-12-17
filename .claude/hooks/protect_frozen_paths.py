#!/usr/bin/env python3
"""Claude Code PreToolUse hook (Edit | Write | NotebookEdit) for MAAOS.

Asks the user before a file tool changes a frozen path (`.claude/hooks/frozen_paths.txt`):
frozen V1 code always, committed evidence when the file is already in HEAD. It never denies:
an owner-requested fix stays possible with one confirmation.

It does not see changes made through shell commands; the standing check for those is
`.claude/skills/thesis-gates/gates.sh` (frozen paths against the merge base).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_rules(list_file: Path) -> Dict[str, List[str]]:
    rules: Dict[str, List[str]] = {"code": [], "evidence": []}
    section: Optional[str] = None
    for raw in list_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section in rules:
            rules[section].append(line)
    return rules


def match(relative: str, entries: List[str]) -> Optional[str]:
    for entry in entries:
        if entry.endswith("/"):
            if relative.startswith(entry):
                return entry
        elif relative == entry:
            return entry
    return None


def committed(project: Path, relative: str) -> bool:
    done = subprocess.run(["git", "cat-file", "-e", f"HEAD:{relative}"], cwd=project,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return done.returncode == 0


def verdict(project: Path, target: str) -> Optional[Tuple[str, str]]:
    """(kind, matched entry) when the target is frozen, else None."""
    path = Path(target)
    if not path.is_absolute():
        path = project / path
    try:
        relative = path.resolve().relative_to(project).as_posix()
    except ValueError:
        return None                                   # outside the repository
    rules = load_rules(project / ".claude" / "hooks" / "frozen_paths.txt")
    entry = match(relative, rules["code"])
    if entry is not None:
        return "frozen V1 code", entry
    entry = match(relative, rules["evidence"])
    if entry is not None and committed(project, relative):
        return "committed evidence", entry
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0
    tool_input = payload.get("tool_input") or {}
    target = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not target:
        return 0
    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd")
                   or os.getcwd()).resolve()
    try:
        found = verdict(project, str(target))
    except Exception:
        return 0                                      # a broken hook must not block work
    if found is None:
        return 0
    kind, entry = found
    reason = (f"{target} is {kind} (`{entry}` in .claude/hooks/frozen_paths.txt). "
              "CLAUDE.md and .claude/rules/v1-scope.md allow a change here only on an "
              "explicit owner request. Confirm to allow this one edit.")
    json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                      "permissionDecision": "ask",
                                      "permissionDecisionReason": reason}}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
