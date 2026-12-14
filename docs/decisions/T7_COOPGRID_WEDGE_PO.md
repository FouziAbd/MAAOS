# ADR-T7 — CoopGrid-Wedge-PO: a second, harder door domain

- Status: Proposed (accepted when the T7 pull request is merged)
- Date: 2026-12-14
- Scope: thesis phase T7, gate G-D (`docs/thesis/THESIS_IMPLEMENTATION.md`). Covered by the
  "Thesis exception" (b) in `.claude/rules/v1-scope.md`, which the project owner extended on
  2026-12-14 to name the new package `domains/cooperative_grid_wedge_po/`.

## Context

T6 put the POMDP inside the executive loop on CoopGrid-Jam-PO. Two measurements then showed that
this domain is too easy for the comparisons the thesis needs:

- **Planning does not matter there.** QMDP (`pomdp/qmdp.py`) makes the POMDP policy's calls on
  every seed 0-1999; the paired difference in return is 0 (T6 review fixes).
- **Numbers do not matter there.** The correct structure with every parameter at its prior mean
  earns 1.333 against 1.337 for the true model (T7 planning prototype, 2026-12-14, not committed).

The reason is the same in both cases. The rattle comes with the shake that also repairs the jam,
and a failed pull costs only a step. No call exists whose only use is information, and no blind
call is expensive when it is wrong.

The owner decided (2026-12-14) to build a harder version of the door domain beside the current
one, before the fitter and the generated model.

## Decisions

### 1. A new domain package; the first door domain is not changed

`domains/cooperative_grid_wedge_po/` is a self-contained sibling of `domains/cooperative_grid_po/`
with the same module roles. `cooperative_grid_po`, its backend wrapper `grid_env_po.py`, its
artifacts and its T5/T6 tests have no diff. The registry (`domains/registry.py`) and the
backend-door list of `tests/test_no_backend_imports.py` each gain one entry.

No change was needed in `runtime/`, `shared/`, `pomdp/`, `kit/` or `app/`: the T6 seams carried
the new domain as they are.

### 2. The mechanics (true model `coopgrid-wedge-po.r1`)

Same grid, agents, places, goal, `Goto` and `Enter` as CoopGrid-Jam-PO r2. The differences:

| Skill | Behaviour |
|---|---|
| `CooperateOpen(agent, door, partner)` | On a jammed door: outcome `wedge`, the door stays shut and becomes wedged; status `fail`. On a free door: `opened` with `pull_success`, else `stuck`. |
| `ClearJam(agent, place, door)` | Wedged door: `freed` with `wedged_shake_success`. Jammed door: `freed` with `shake_success`. Free door: `unchanged`. `freed` removes both the jam and the wedge. No reading. |
| `Inspect(agent, door)` (new) | Applicable only while the agent is at no named place (the hall) and the door is closed. No effect. A reading on the channel `indicator` (`shows_jam` / `shows_free`), right with `inspect_accuracy`. |

- Hidden facts: `jammed(door)` (drawn at the start with `jam_prior`) and `wedged(door)`. Wedged
  implies jammed.
- Channels: `status` (`none`, `ok`, `fail`) and `indicator` (`none`, `shows_jam`, `shows_free`).
- Parameters, each with the prior Beta(1,1): `jam_prior` 1/2, `pull_success` 9/10,
  `shake_success` 7/10, `wedged_shake_success` 1/10, `inspect_accuracy` 17/20.
- Rewards: step -1/50, goal 2, `ClearJam` -3/20; discount 49/50.
- Size: 40 states, 16 actions, 65 observations.

The typed model is `tests/fixture_ir_coopgrid_wedge_po.py`; the committed copy is
`domains/cooperative_grid_wedge_po/artifacts/true_model.json`.

### 3. Why the reading is available only from the hall

The design was checked with NativeSARSOP before the phase started (throwaway runs on compiled
tables, 2000 paired seeds). Three alternatives were tried and dropped:

- **A listen action at the handle.** QMDP also listens there, because listening is its cheapest
  way to wait when both a pull and a shake look risky. POMDP − QMDP was +0.024.
- **A shake that can jam a free door.** QMDP then shakes for the whole episode and never reaches
  the goal (return −1.19). That is a degenerate baseline. It would also need the wrapper to write
  a private field of the frozen `grid_env.py`.
- **The Jam-PO discount (19/20) and shake cost (−1/20).** A step then costs 5% of the future, so
  every difference shrinks: POMDP − QMDP was at most +0.032.

With the reading in the hall only, a planner has to decide to gather information before both
agents have walked to the door. QMDP assumes the hidden state will be known after the next step,
so it never does.

### 4. The backend wraps the frozen backend

`functional_layer/custom_env/cooperative_grid/grid_env_wedge.py::CooperativeGridWedgeEnv` wraps
`CooperativeGridEnv` as `grid_env_po.py` does. `grid_env.py` and `grid_env_po.py` are not edited,
and no private attribute of the wrapped environment is written.

- The jam stays the wrapped backend's own flag: set through the public `jammed_at_start` before
  the reset, cleared by passing `SHAKE` through. A failed shake becomes `NOOP`.
- The wrapper holds one state of its own, `wedged`.
- An eighth primitive, `INSPECT`, is `NOOP` for the wrapped backend. It gives a reading only when
  the agent stands on no handle cell and no goal cell and the door is closed; the reading
  describes the jam after the step.
- `door_wedged` is privileged: it is read by the adapter into the authoritative `State`, where it
  is hidden from the public observation in the same way as the jam.

### 5. The numbers come from a fixed grid and a rule fixed in advance

`tests/t7_design.py` (opt-in, needs Julia, writes nothing into the repository) solves twelve
configurations: (`wedged_shake_success`, `inspect_accuracy`) in {(1/10, 17/20), (3/20, 17/20),
(3/20, 9/10)} × discount in {19/20, 49/50} × shake cost in {−1/20, −3/20}. For each it simulates
the POMDP policy, QMDP and the untrained model's policy on the tables.

Rule: among the configurations where QMDP reaches the goal in at least 95% of episodes, take the
largest POMDP − QMDP. It selects (1/10, 17/20, 49/50, −3/20). The full table is in the running
record.

The domain is therefore **designed** so that information has value and wrong numbers cost
return. A result on it shows that the runtime's planner uses information when it has value, and
that the fitter has something to gain. It does not show how common such domains are.

### 6. The untrained model is a committed baseline

The "untrained" model is the same IR with every parameter value removed, so each probability is
its prior mean 1/2 (`coopgrid-wedge-po-untrained.r1`). Its tables and its own NativeSARSOP policy
are committed (`untrained_tables.json`, `untrained_pomdp_policy.json`), so the comparison "true
numbers against untrained numbers" runs offline. The condition uses the untrained tables for the
policy **and** for the belief update. `composition("untrained")` returns the services and the
track together, bound to the same tables; `pomdp_services("untrained")` alone is refused (review
fix, 2026-12-14: with the declared track it ran the untrained policy on the true model's belief,
and nothing reported it).

This is the zero-data end of the learning curves of the next phase.

## Limits

- **Seed counts.** A wedged door is a rare, expensive event, so returns have heavy tails. The
  95% half-width of POMDP − QMDP through the real loop is ±0.023 at 2000 paired seeds and would be
  about ±0.16 at 40.
  Conditions without an LLM use 2000 seeds. The seed count for LLM conditions is not decided.
- **QMDP cannot plan for a learned model here.** It never inspects. Learning curves on this
  domain need a POMDP solve per fitted model (NativeSARSOP, about 5 s each, opt-in).
- **The step budget.** With the default budget of 50 executive calls, 13 of 2000 POMDP episodes
  end `BUDGET_EXHAUSTED` (a wedge that needs many shakes). The return counts what was earned up
  to the budget, for every condition alike.
- **The twin + `advisory_two_track` baseline is timed by the hidden state. It is not a blind
  heuristic** (found in review, 2026-12-14). The V1 loop counts failures per (pre-state world
  key, call), and the world key is `State.canonical()`, which holds the jam and the wedge.
  - After three failed pulls on the wedged door the loop asks `recover`, which advises a shake.
    While the door stays wedged the key is unchanged, the count stays at three, and the loop
    shakes again. When a shake frees the door the key changes, the count is zero, and the loop
    pulls.
  - Measured on seeds 0-1999: all 9840 of its shakes met a jammed door, and all 1103 pulls made
    after the first shake met a free door. QMDP, which is blind, shook a jammed door in 2000 of
    4706 shakes.
  - So gate item 3 compares the POMDP planner with the V1 runtime's own rule plus scripted
    advice, where the true state times the shakes. It does **not** show a margin over a blind
    hand-written script; none was run through the loop in this phase.
  - Hiding the jam and the wedge from the world key does not give a fair blind baseline with the
    V1 rule: the count then never resets, and the loop shakes until the budget ends (throwaway
    check, seeds 0-199: all 83 episodes that start jammed end `BUDGET_EXHAUSTED`). A blind
    baseline needs a script of its own, for example "after a failed pull, shake k times, then
    pull". That is proposed for T8.
  - The same counter times the twin + advisory condition on CoopGrid-Jam-PO (T5, T6): there all
    1115 pulls made after the first shake met a free door (seeds 0-1999, throwaway check).
- **Other privileged result data in the twin baselines, as in T5.** A pull that wedges the door
  is a failure with a changed world (`PARTIAL_EXECUTION`, which the kit requires when the world
  changed), and `symbolic_primary` halts after four failed pulls, not three, because the first
  pull changes the pre-state key.
- **The belief path reads none of this.** The belief track receives only the call, the typed
  outcome and the public observation (gate item 6).
- **`Inspect` from the hall only** is a property of this designed domain, not a claim about doors.
- **The V1 policies on the declared POMDP composition** (what `validate-domain` DK070 runs) keep
  their three-strike rule, as recorded for T6.

## Consequences

- Phase order after T7 (owner, 2026-12-14): T8 fitter, tabular baseline and learning curves; T9
  generation; T10 repair and gate G2. One phase more than the plan's weeks 6-8 row.
- CoopGrid-Wedge-PO is also the "CoopGrid variants" fallback that the plan names for weeks 9-11.
- Five artifacts are committed, not the four of the approved plan: `julia/solve_tables.jl` reads a
  tables file, so the untrained tables are a file too.

## Evidence

Gate G-D passed on 2026-12-14; the measured numbers and commands are in
`docs/thesis/THESIS_IMPLEMENTATION.md`, "Phase T7". Tests:
`tests/test_t7_coopgrid_wedge_po.py`, `tests/test_domain_cooperative_grid_wedge_po.py`.
