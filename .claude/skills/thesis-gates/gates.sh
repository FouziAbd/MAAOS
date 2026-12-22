#!/usr/bin/env bash
# The standing gates of the MAAOS thesis work. Read-only: it runs checks and prints one table.
#
# Usage: bash .claude/skills/thesis-gates/gates.sh [--focused MODULE ...] [--no-suite] [--base REF]
#   (no option)         the full offline suite and every other gate: the integration
#                       checkpoint (CLAUDE.md, "Verification")
#   --focused MODULE... in place of the full suite: the guard tests (the backend-import guard,
#                       the composition root and the probe, the legacy boundary, the golden
#                       domain digest, the V1 acceptance scenario, the PDDL artifacts, the
#                       suite-count pin, the CI and document pins) and the named test modules
#                       (tests.test_t13_x or tests/test_t13_x.py). For the commit of a change
#                       that is not a checkpoint
#   --no-suite          in place of the full suite: the guard tests only
#   --base REF          the branch the frozen paths are compared with (default: origin/main)
#
# Exit status: 0 when no gate failed, 1 when one failed, 2 on a usage error.
# A gate that cannot be evaluated fails: with no merge base the frozen paths are not compared.
# Not covered (opt-in, run them by their own commands): MAAOS_T*_FULL re-checks, the Julia
# regeneration of result files, anything that calls a live LLM.

set -u

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "not inside a git repository"; exit 2; }
cd "$ROOT" || exit 2

BASE_REF="origin/main"
MODE="full"                               # full | focused | guards
FOCUS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --no-suite) [ "$MODE" = "full" ] && MODE="guards" ;;
    --focused)
      MODE="focused"
      while [ $# -gt 1 ] && [ "${2#-}" = "$2" ]; do
        module="${2%.py}"; FOCUS+=("${module//\//.}"); shift
      done
      [ ${#FOCUS[@]} -gt 0 ] || { echo "--focused needs at least one test module"; exit 2; } ;;
    --base) shift; BASE_REF="${1:?--base needs a ref}" ;;
    -h|--help) sed -n 2,19p "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done

# The guard tests: fast structural tests that protect V1 and the architecture whatever a
# subtask touches. They run whenever the full suite does not (a few seconds together).
GUARDS=(tests.test_no_backend_imports tests.test_r4_composition tests.test_r5_probe
        tests.test_r6_legacy_boundary tests.test_r6_tooling tests.test_contract_invariants
        tests.test_v1_acceptance tests.test_p2_pddl tests.test_domain_freeze
        tests.test_dk5_docs)

FAILED=0
ROWS=()
NOTES=()
row() {                                   # gate, PASS|FAIL|SKIPPED, detail
  ROWS+=("| $1 | $2 | $3 |")
  if [ "$2" = "FAIL" ]; then FAILED=1; fi
}

run_tests() {                             # row label, test modules...: one unittest run
  local label="$1"; shift
  local out rc ran end
  out="$(python -B -m unittest "$@" 2>&1)"; rc=$?
  ran="$(printf '%s\n' "$out" | grep -E '^Ran [0-9]+ tests?' | tail -1)"
  end="$(printf '%s\n' "$out" | grep -E '^(OK|FAILED)' | tail -1)"
  if [ $rc -eq 0 ]; then
    row "$label" PASS "${ran:-no count}; ${end:-no verdict}"
  else
    row "$label" FAIL "${ran:-did not run}; ${end:-no verdict}"
    NOTES+=("$label:"$'\n'"$(printf '%s\n' "$out" | grep -E '^(FAIL|ERROR):' | head -20)")
  fi
}

# 1. The offline suite (it also checks the suite-count pin and the golden domain digest), or,
#    when this run is not an integration checkpoint, the guard tests and the named modules.
pin="$(grep -oE '[0-9]+ tests, deterministic and offline' docs/refactor/REFACTOR_STATUS.md | head -1)"
if [ "$MODE" = "full" ]; then
  out="$(python -B -m unittest discover -s tests -t . 2>&1)"; rc=$?
  ran="$(printf '%s\n' "$out" | grep -E '^Ran [0-9]+ tests' | tail -1)"
  end="$(printf '%s\n' "$out" | grep -E '^(OK|FAILED)' | tail -1)"
  if [ $rc -eq 0 ]; then
    row "Offline suite" PASS "${ran:-no count}; ${end:-no verdict}; pin: ${pin:-not found}"
  else
    row "Offline suite" FAIL "${ran:-did not run}; ${end:-no verdict}"
    NOTES+=("$(printf '%s\n' "$out" | grep -E '^(FAIL|ERROR):' | head -20)")
  fi
else
  row "Offline suite" SKIPPED "not an integration checkpoint; pin as written: ${pin:-not found}"
  run_tests "Guard tests (${#GUARDS[@]} modules)" "${GUARDS[@]}"
  if [ "$MODE" = "focused" ]; then
    run_tests "Focused tests (${FOCUS[*]})" "${FOCUS[@]}"
  fi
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
  # Fail closed: a comparison that was not made is not a pass and not a skip.
  row "Frozen paths" FAIL "no merge base with $BASE_REF: the frozen paths were NOT compared"
  NOTES+=("Frozen paths: 'git merge-base HEAD $BASE_REF' found no commit, so nothing was compared. Run 'git fetch origin', or name the base with --base REF.")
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
if [ $FAILED -eq 0 ] && [ "$MODE" != "full" ]; then
  echo "The gates that ran passed; THE FULL OFFLINE SUITE WAS NOT RUN. On $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)$( [ -n "$(git status --porcelain)" ] && echo ' (working tree has uncommitted changes)')."
elif [ $FAILED -eq 0 ]; then
  echo "All gates passed on $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)$( [ -n "$(git status --porcelain)" ] && echo ' (working tree has uncommitted changes)')."
else
  echo "AT LEAST ONE GATE FAILED on $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)."
  for note in "${NOTES[@]}"; do [ -n "$note" ] && { echo; printf '%s\n' "$note"; }; done
fi
exit $FAILED
