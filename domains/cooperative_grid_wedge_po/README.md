# Domain `cooperative_grid_wedge_po` — CoopGrid-Wedge-PO (thesis phase T7)

A harder version of `cooperative_grid_po`, beside it (that domain is unchanged). Same grid,
agents, places, goal and walking. Two agents must pull a heavy door open together and walk into
the goal room. The door starts jammed with probability 1/2, which is hidden. A pull on a jammed
door does not open it and WEDGES it, which is also hidden. A shake frees a wedged door with
probability 1/10 and a merely jammed one with 7/10, and gives no reading. A pull on a free door
opens it with probability 9/10. The only reading is `Inspect(agent, door)`, allowed from the hall
(at no named place) while the door is closed: it says `shows_jam` or `shows_free` and is right
17 times in 20.

| File | Role |
|---|---|
| `types.py` | `State` (the hidden jam and wedge inside `canonical()`; the `reading` outside it), `Call` with the true model's call vocabulary (including `Inspect`), `Task`; `Observation` and `public_observation` (places, door open, reading; no jam or wedge) |
| `model.py` | The optimistic twin: exactly the nominal relaxation of the true model (checked in `tests/test_t7_coopgrid_wedge_po.py`); `Inspect` only from the hall with the door closed, no symbolic effect |
| `observation.py` | The encoder between calls/observations and the compiled tables' action and observation names; the `indicator` channel is read only after a successful `Inspect` |
| `environment.py` | The adapter over the seeded backend `functional_layer/custom_env/cooperative_grid/grid_env_wedge.py`; the only backend door; `observe()` returns the public `Observation` |
| `__init__.py` | `DOMAIN` (belief track + POMDP planner over the true model), `composition(planner)` (the services and the track of one condition, bound to the same tables), `composition_for(tables, planner, version)` (the same for any one model, T8) and `blind_script(k)` (the blind script baseline, T8), the twin factories, and recovery advice that shakes the door after a failed pull (used by the twin baseline) |
| `artifacts/` | The true model `coopgrid-wedge-po.r1` (`true_model.json`), its compiled tables, the tables of the untrained model (every parameter at its Beta(1,1) prior mean, `coopgrid-wedge-po-untrained.r1`), and the NativeSARSOP policies of both |

The declared runtime is the POMDP one, as in `cooperative_grid_po`. The model is the TRUE model.
Inject the belief-aware policy:

```python
from app.assembly import assemble_loop
from runtime.policies import BeliefAwarePolicy
from domains.cooperative_grid_wedge_po import (DOMAIN, composition, twin_services,
                                                twin_track)

assemble_loop(DOMAIN, policy=BeliefAwarePolicy())                                  # POMDP
assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **composition("qmdp"))           # QMDP
assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **composition("untrained"))      # untrained
assemble_loop(DOMAIN, domain=twin_services(), symbolic_track=twin_track())          # the twin
assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **composition_for(t, p, v))     # any one model
assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), **blind_script(2))              # blind script
```

- `composition(planner)` returns the services and the track together, because a policy and its
  belief update must read the same tables. Call it once per loop: a track holds one episode's
  belief. `pomdp_services("untrained")` alone is refused.
- The twin under `advisory_two_track` is **not a blind baseline**. The V1 loop counts failures
  per (authoritative state, call), and that state holds the hidden jam and wedge, so the loop
  shakes exactly until the door is free and then pulls (ADR T7, "Limits").

The paired baselines: `python -B -m tests.t7_evaluation --seeds 2000`.

The numbers were chosen from a fixed grid by a rule fixed in advance (opt-in, needs Julia;
writes nothing into the repository):

```bash
MAAOS_JULIA_BIN=~/.local/opt/julia-1.10.13/bin/julia python -B -m tests.t7_design
```

To regenerate the artifacts, run from the repository root. Python writes the model and both
tables; Julia, which is optional, solves the policies:

```bash
python -B -m tests.t7_artifacts --julia ~/.local/opt/julia-1.10.13/bin/julia
```

Check with `python -m maaos validate-domain cooperative_grid_wedge_po` and
`python -B -m unittest tests.test_domain_cooperative_grid_wedge_po tests.test_t7_coopgrid_wedge_po`.
