# Domain `cooperative_grid_po` — CoopGrid-Jam-PO (thesis phases T5-T6)

The partially observable, stochastic version of `cooperative_grid` (ADR
`docs/decisions/T1_PROBABILISTIC_SKILL_IR.md`, decision 7 and Amendment 2). Two agents must pull a
heavy door open together and walk into the goal room. The door starts jammed with probability 1/2,
which is hidden. The joint pull slips with probability 1/10. A shake frees a jam with probability
7/10, and the shaking agent hears a rattle that is right 17 times in 20.

| File | Role |
|---|---|
| `types.py` | `State` (the hidden jam inside `canonical()`; the `rattle` reading outside it), `Call` with the true model's call vocabulary, `Task`; `Observation` and `public_observation` (places, door open, rattle; no jam) |
| `model.py` | The optimistic twin: exactly the nominal relaxation of the true model (checked in `tests/test_t5_coopgrid_po.py`) |
| `observation.py` | The encoder between calls/observations and the compiled tables' action and observation names |
| `environment.py` | The adapter over the seeded backend `functional_layer/custom_env/cooperative_grid/grid_env_po.py`; the only backend door; `observe()` returns the public `Observation` |
| `__init__.py` | `DOMAIN` (belief track + POMDP planner over the true model), the baseline factories, and recovery advice that shakes the door after repeated failed pulls (used by the twin baseline) |
| `artifacts/` | The true model r2 (`true_model.json`), its compiled tables, the tables of the MDP relaxation, and both NativeSARSOP policies |

Since T6 (ADR `docs/decisions/T6_BELIEF_RUNTIME_SEAMS.md`) the declared runtime is the POMDP one:
`pomdp.BeliefTrack` keeps an exact belief updated from `env.observe()` only, and
`pomdp.PomdpServices` plans with the committed NativeSARSOP policy and reports an observation of
probability 0 as `UNEXPECTED_OUTCOME`. The model is the TRUE model, the reference upper bound until
weeks 6-8 supply a generated one. Inject the belief-aware policy:

```python
from app.assembly import assemble_loop
from runtime.policies import BeliefAwarePolicy
from domains.cooperative_grid_po import DOMAIN, pomdp_services, twin_services, twin_track

assemble_loop(DOMAIN, policy=BeliefAwarePolicy())                          # POMDP
assemble_loop(DOMAIN, policy=BeliefAwarePolicy(), domain=pomdp_services("qmdp"))   # QMDP
assemble_loop(DOMAIN, domain=twin_services(), symbolic_track=twin_track())  # the T5 twin
```

The paired baselines: `python -B -m tests.t6_evaluation --seeds 40`.

To regenerate the artifacts, run from the repository root. Python writes the model and the tables;
Julia, which is optional, solves the policies:

```bash
python -B -m tests.t5_artifacts --julia ~/.local/opt/julia-1.10.13/bin/julia
```

Check with `python -m maaos validate-domain cooperative_grid_po` and
`python -B -m unittest tests.test_domain_cooperative_grid_po tests.test_t5_coopgrid_po tests.test_t6_coopgrid_pomdp`.
