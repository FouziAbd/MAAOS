#!/usr/bin/env bash
# The standing gates of the MAAOS thesis work. Read-only: it runs checks and prints one table.
#
# Usage: bash .claude/skills/thesis-gates/gates.sh [--no-suite] [--base REF]
#   --no-suite   skip the offline suite (about two minutes); every other gate still runs
#   --base REF   the branch the frozen paths are compared with (default: origin/main)
#
# Exit status: 0 when no gate failed, 1 when one failed, 2 on a usage error.
# Not covered (opt-in, run them by their own commands): MAAOS_T*_FULL re-checks, the Julia
# regeneration of result files, anything that calls a live LLM.

set -u

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "not inside a git repository"; exit 2; }
cd "$ROOT" || exit 2

BASE_REF="origin/main"
RUN_SUITE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-suite) RUN_SUITE=0 ;;
    --base) shift; BASE_REF="${1:?--base needs a ref}" ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done

FAILED=0
ROWS=()
NOTES=()
row() {                                   # gate, PASS|FAIL|SKIPPED, detail
  ROWS+=("| $1 | $2 | $3 |")
  if [ "$2" = "FAIL" ]; then FAILED=1; fi
}

# 1. The offline suite (it also checks the suite-count pin and the golden domain digest).
if [ "$RUN_SUITE" = 1 ]; then
  out="$(python -B -m unittest discover -s tests -t . 2>&1)"; rc=$?
  ran="$(printf '%s\n' "$out" | grep -E '^Ran [0-9]+ tests' | tail -1)"
  end="$(printf '%s\n' "$out" | grep -E '^(OK|FAILED)' | tail -1)"
  pin="$(grep -oE '[0-9]+ tests, deterministic and offline' docs/refactor/REFACTOR_STATUS.md | head -1)"
  if [ $rc -eq 0 ]; then
    row "Offline suite" PASS "${ran:-no count}; ${end:-no verdict}; pin: ${pin:-not found}"
  else
    row "Offline suite" FAIL "${ran:-did not run}; ${end:-no verdict}"
    NOTES+=("$(printf '%s\n' "$out" | grep -E '^(FAIL|ERROR):' | head -20)")
  fi
else
  row "Offline suite" SKIPPED "--no-suite"
fi

# 2. and 3. The static gates of CI.
out="$(ruff check shared runtime app kit domains maaos pomdp 2>&1)"; rc=$?
last="$(printf '%s\n' "$out" | tail -1)"
if [ $rc -eq 0 ]; then row "ruff (CI scope)" PASS "$last"; else row "ruff (CI scope)" FAIL "$last"; NOTES+=("$out"); fi

out="$(mypy 2>&1)"; rc=$?
last="$(printf '%s\n' "$out" | tail -1)"
if [ $rc -eq 0 ]; then row "mypy" PASS "$last"; else row "mypy" FAIL "$last"; NOTES+=("$out"); fi

# 4. Both V1 demos, headless, byte for byte against the recorded baselines.
demo() {                                  # label, extra runner arguments, baseline file
  local baseline="$ROOT/docs/refactor/baseline/$3"
  if (cd functional_layer/custom_env/box_push/env \
        && SDL_VIDEODRIVER=dummy python box_push_v1_run.py --headless $2 2>/dev/null) \
       | cmp -s - "$baseline"; then
    row "$1" PASS "byte-identical to docs/refactor/baseline/$3"
  else
    row "$1" FAIL "differs from docs/refactor/baseline/$3"
  fi
}
demo "V1 demo, default policy" "" "demo_advisory_two_track.txt"
demo "V1 demo, symbolic_primary" "--policy symbolic_primary" "demo_symbolic_primary.txt"

# 5. Every registered domain validates.
domains="$(python -m maaos list-domains 2>/dev/null | grep -E '^[a-z_][a-z0-9_]*$')"
if [ -z "$domains" ]; then
  row "validate-domain" FAIL "python -m maaos list-domains printed no domain"
else
  for d in $domains; do
    out="$(python -m maaos validate-domain "$d" 2>&1)"; rc=$?
    last="$(printf '%s\n' "$out" | tail -1)"
    if [ $rc -eq 0 ] && printf '%s' "$last" | grep -q ' 0 FAIL'; then
      row "validate-domain $d" PASS "$last"
    else
      row "validate-domain $d" FAIL "$last"
    fi
  done
fi

# 6. The frozen paths (.claude/hooks/frozen_paths.txt) against the merge base with BASE_REF:
#    frozen code must have no change and no new file; committed evidence must have no
#    modified, deleted or renamed file (new evidence files are what a phase adds).
LIST="$ROOT/.claude/hooks/frozen_paths.txt"
base="$(git merge-base HEAD "$BASE_REF" 2>/dev/null)"
if [ ! -f "$LIST" ]; then
  row "Frozen paths" FAIL ".claude/hooks/frozen_paths.txt is missing"
elif [ -z "$base" ]; then
  row "Frozen paths" SKIPPED "no merge base with $BASE_REF (run git fetch, or pass --base)"
else
  code=(); evidence=(); section=""
  while IFS= read -r line; do
    line="${line%%#*}"; line="$(printf '%s' "$line" | tr -d '[:space:]')"
    [ -z "$line" ] && continue
    case "$line" in
      "[code]") section="code" ;;
      "[evidence]") section="evidence" ;;
      *) if [ "$section" = "code" ]; then code+=("$line"); elif [ "$section" = "evidence" ]; then evidence+=("$line"); fi ;;
    esac
  done < "$LIST"
  changed="$( { git diff --name-only "$base" -- "${code[@]}"
               git ls-files --others --exclude-standard -- "${code[@]}"
               git diff --name-only --diff-filter=MDRT "$base" -- "${evidence[@]}"; } | sort -u)"
  if [ -z "$changed" ]; then
    row "Frozen paths" PASS "no change against ${base:0:7} (merge base with $BASE_REF); ${#code[@]} code and ${#evidence[@]} evidence entries"
  else
    row "Frozen paths" FAIL "$(printf '%s\n' "$changed" | wc -l | tr -d ' ') file(s) changed against ${base:0:7}"
    NOTES+=("Frozen paths changed:"$'\n'"$changed")
  fi
fi

echo "| Gate | Result | Detail |"
echo "|---|---|---|"
printf '%s\n' "${ROWS[@]}"
echo
if [ $FAILED -eq 0 ]; then
  echo "All gates passed on $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)$( [ -n "$(git status --porcelain)" ] && echo ' (working tree has uncommitted changes)')."
else
  echo "AT LEAST ONE GATE FAILED on $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)."
  for note in "${NOTES[@]}"; do [ -n "$note" ] && { echo; printf '%s\n' "$note"; }; done
fi
exit $FAILED
