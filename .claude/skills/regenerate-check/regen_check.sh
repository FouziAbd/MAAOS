#!/usr/bin/env bash
# Regenerate a committed result file independently and compare the bytes.
#
# Usage: bash .claude/skills/regenerate-check/regen_check.sh [--runs N] COMMITTED_FILE -- COMMAND...
#   COMMITTED_FILE  the committed result file, relative to the repository root
#   COMMAND...      the regeneration command; every "{WORK}" in it is replaced by a fresh,
#                   empty scratch directory, and the command must write a file with the
#                   same name as COMMITTED_FILE somewhere below that directory
#   --runs N        number of independent regenerations (default 2)
#
# The command runs from the repository root, once per run, one after another. Nothing is
# written into the repository: the script checks `git status` before and after. The scratch
# directories and the logs are kept and their place is printed.
# Scratch base: $MAAOS_REGEN_SCRATCH, else $TMPDIR, else /tmp.
#
# Exit status: 0 when every row passed, 1 when one failed, 2 on a usage error.
# The command decides what it needs (Julia, a worker count, a memory watchdog); this script
# sets no opt-in variable and never calls a live LLM by itself.

set -u

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "not inside a git repository"; exit 2; }
cd "$ROOT" || exit 2

RUNS=2
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) shift; RUNS="${1:?--runs needs a number}"; shift ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;;
    --) echo "the committed file is missing before --"; exit 2 ;;
    -*) echo "unknown argument: $1"; exit 2 ;;
    *) break ;;
  esac
done
case "$RUNS" in ''|*[!0-9]*|0) echo "--runs needs a positive number"; exit 2 ;; esac

COMMITTED="${1:-}"
[ -n "$COMMITTED" ] || { sed -n 2,17p "$0"; exit 2; }
shift
[ "${1:-}" = "--" ] || { echo "expected -- before the command"; exit 2; }
shift
[ $# -gt 0 ] || { echo "no regeneration command given"; exit 2; }
[ -f "$COMMITTED" ] || { echo "$COMMITTED is not a file (path relative to $ROOT)"; exit 2; }
git cat-file -e "HEAD:$COMMITTED" 2>/dev/null || { echo "$COMMITTED is not committed in HEAD"; exit 2; }
case " $* " in *"{WORK}"*) ;; *) echo "the command has no {WORK} placeholder"; exit 2 ;; esac

sha() { sha256sum "$1" | cut -d' ' -f1; }

NAME="$(basename "$COMMITTED")"
HEAD_SHA="$(git show "HEAD:$COMMITTED" | sha256sum | cut -d' ' -f1)"
TREE_SHA="$(sha "$COMMITTED")"
BASE="$(mktemp -d "${MAAOS_REGEN_SCRATCH:-${TMPDIR:-/tmp}}/maaos-regen-XXXXXX")" || exit 2
BEFORE="$(git status --porcelain)"

FAILED=0
ROWS=()
row() {                                   # check, PASS|FAIL, detail
  ROWS+=("| $1 | $2 | $3 |")
  if [ "$2" = "FAIL" ]; then FAILED=1; fi
}

if [ "$TREE_SHA" = "$HEAD_SHA" ]; then
  row "Committed file" PASS "sha256 ${HEAD_SHA:0:12}, working copy equals HEAD"
else
  row "Committed file" FAIL "working copy ${TREE_SHA:0:12} differs from HEAD ${HEAD_SHA:0:12}"
fi

SHAS=()
for i in $(seq 1 "$RUNS"); do
  WORK="$BASE/run$i"
  mkdir "$WORK" || exit 2
  CMD=()
  for arg in "$@"; do CMD+=("${arg//\{WORK\}/$WORK}"); done
  START=$(date +%s)
  "${CMD[@]}" > "$BASE/run$i.log" 2>&1; rc=$?
  SECONDS_TAKEN=$(( $(date +%s) - START ))
  if [ $rc -ne 0 ]; then
    row "Run $i" FAIL "the command exited $rc after ${SECONDS_TAKEN}s; log: $BASE/run$i.log"
    SHAS+=("failed$i")
    continue
  fi
  mapfile -t FOUND < <(find "$WORK" -type f -name "$NAME" | sort)
  if [ "${#FOUND[@]}" -ne 1 ]; then
    row "Run $i" FAIL "${#FOUND[@]} files named $NAME below $WORK (exactly one expected)"
    SHAS+=("failed$i")
    continue
  fi
  got="$(sha "${FOUND[0]}")"
  SHAS+=("$got")
  if [ "$got" = "$HEAD_SHA" ]; then
    row "Run $i" PASS "sha256 ${got:0:12}, equal to the committed file (${SECONDS_TAKEN}s)"
  else
    row "Run $i" FAIL "sha256 ${got:0:12}, committed ${HEAD_SHA:0:12} (${SECONDS_TAKEN}s); diff ${FOUND[0]} $COMMITTED"
  fi
done

if [ "$RUNS" -gt 1 ]; then
  same=1
  for s in "${SHAS[@]}"; do [ "$s" = "${SHAS[0]}" ] || same=0; done
  case "${SHAS[0]}" in failed*) same=0 ;; esac
  if [ $same = 1 ]; then
    row "Runs agree" PASS "$RUNS runs, one sha256"
  else
    row "Runs agree" FAIL "the runs did not all produce the same bytes"
  fi
fi

AFTER="$(git status --porcelain)"
if [ "$BEFORE" = "$AFTER" ]; then
  row "Repository untouched" PASS "git status is the same before and after"
else
  row "Repository untouched" FAIL "git status changed; compare with: git status --porcelain"
fi

echo "| Check | Result | Detail |"
echo "|---|---|---|"
printf '%s\n' "${ROWS[@]}"
echo
echo "File: $COMMITTED"
echo "Command: $*"
echo "Scratch (kept): $BASE"
echo "Branch $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)"
exit $FAILED
