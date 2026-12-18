#!/usr/bin/env python3
"""Claude Code PostToolUse hook (Bash) for MAAOS.

After a shell command it looks at the frozen paths (`.claude/hooks/frozen_paths.txt`) in the
working tree and the index, and reports the ones that differ from HEAD: frozen V1 code when
changed, deleted or new; committed evidence when changed or deleted (a new evidence file is
free). `protect_frozen_paths.py` covers the file tools only; this covers the shell.

It runs after the command, so it cannot prevent the change and it does not undo it. It
reports a given state once per session: the next report comes when the set of changed frozen
paths, or one of those files, changes again. A change that is already committed is not seen
here; `.claude/skills/thesis-gates/gates.sh` checks the frozen paths against the merge base.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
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


def status(project: Path, entries: List[str]) -> List[Tuple[str, str]]:
    """(two-letter status, path) for every changed or untracked path under the entries."""
    if not entries:
        return []
    done = subprocess.run(["git", "status", "--porcelain", "-z", "--untracked-files=all",
                           "--"] + entries, cwd=project, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=8)
    if done.returncode != 0:
        return []
    found: List[Tuple[str, str]] = []
    parts = done.stdout.split("\0")
    index = 0
    while index < len(parts):
        part = parts[index]
        index += 1
        if len(part) < 4:
            continue
        code, path = part[:2], part[3:]
        if code[0] in "RC":                           # a rename or copy: the old path follows
            index += 1
        found.append((code, path))
    return found


def changed(project: Path) -> List[Tuple[str, str, str]]:
    """(kind, status, path) for the frozen paths that differ from HEAD."""
    rules = load_rules(project / ".claude" / "hooks" / "frozen_paths.txt")
    found = [("frozen V1 code", code, path) for code, path in status(project, rules["code"])]
    found += [("committed evidence", code, path)
              for code, path in status(project, rules["evidence"]) if code != "??"]
    return sorted(found, key=lambda item: item[2])


def fingerprint(project: Path, found: List[Tuple[str, str, str]]) -> str:
    digest = hashlib.sha256()
    for kind, code, path in found:
        try:
            stamp = str((project / path).stat().st_mtime_ns)
        except OSError:
            stamp = "absent"
        digest.update(f"{kind}\0{code}\0{path}\0{stamp}\n".encode("utf-8"))
    return digest.hexdigest()


def state_file(project: Path, session: str) -> Path:
    key = hashlib.sha256(f"{project}\0{session}".encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^A-Za-z0-9_-]", "", session)[:40] or "nosession"
    return Path(tempfile.gettempdir()) / f"maaos-frozen-{safe}-{key}.txt"


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0
    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd")
                   or os.getcwd()).resolve()
    try:
        found = changed(project)
        seen = state_file(project, str(payload.get("session_id") or ""))
        mark = fingerprint(project, found) if found else ""
        try:
            previous = seen.read_text(encoding="utf-8")
        except OSError:
            previous = ""
        if mark == previous:
            return 0
        seen.write_text(mark, encoding="utf-8")
    except Exception:
        return 0                                      # a broken hook must not block work
    if not found:
        return 0                                      # the frozen paths are back at HEAD
    shown = [f"{code.strip() or '?'} {path} ({kind})" for kind, code, path in found[:20]]
    if len(found) > 20:
        shown.append(f"and {len(found) - 20} more")
    message = ("Frozen paths differ from HEAD after a shell command "
               "(.claude/hooks/frozen_paths.txt): " + "; ".join(shown) + ". "
               "CLAUDE.md and .claude/rules/v1-scope.md allow a change here only on an explicit "
               "owner request. If this was not requested, stop and tell the owner; do not "
               "revert it without asking.")
    json.dump({"systemMessage": message,
               "hookSpecificOutput": {"hookEventName": "PostToolUse",
                                      "additionalContext": message}}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
