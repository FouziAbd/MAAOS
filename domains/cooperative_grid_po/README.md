# Domain `cooperative_grid_po` — CoopGrid-Jam-PO (thesis phase T5)

The partially observable, stochastic version of `cooperative_grid` (ADR
`docs/decisions/T1_PROBABILISTIC_SKILL_IR.md`, decision 7 and Amendment 2). Two agents must pull a
heavy door open together and walk into the goal room. The door starts jammed with probability 1/2,
which is hidden. The joint pull slips with probability 1/10. A shake frees a jam with probability
7/10, and the shaking agent hears a rattle that is right 17 times in 20.

| File | Role |
|---|---|
| `types.py` | `State` (the hidden jam inside `canonical()`; the `rattle` reading outside it), `Call` with the true model's call vocabulary, `Task` |
| `model.py` | The optimistic twin: exactly the nominal relaxation of the true model (checked in `tests/test_t5_coopgrid_po.py`) |
| `environment.py` | The adapter over the seeded backend `functional_layer/custom_env/cooperative_grid/grid_env_po.py`; the only backend door |
| `__init__.py` | `DOMAIN`, with recovery advice that shakes the door after repeated failed pulls |
| `artifacts/` | The true model r2 (`true_model.json`), its compiled tables, the tables of the MDP relaxation, and both NativeSARSOP policies |

In this phase the runtime still plans with the twin (`ProjectionTrack` + `kit.bfs_plan`). The
belief track and the POMDP planner seam come in weeks 4-5.

To regenerate the artifacts, run from the repository root. Python writes the model and the tables;
Julia, which is optional, solves the policies:

```bash
python -B -m tests.t5_artifacts --julia ~/.local/opt/julia-1.10.13/bin/julia
```

Check with `python -m maaos validate-domain cooperative_grid_po` and
`python -B -m unittest tests.test_domain_cooperative_grid_po tests.test_t5_coopgrid_po`.
