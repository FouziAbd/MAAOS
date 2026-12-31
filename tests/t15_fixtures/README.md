# The bound fixture policy of phase T15 (S4)

Development data: not the true Wedge document and not a final-evaluation model. The model is
CoopGrid-Jam-PO with one written dependency removed, `R1:Goto/outcome:at(B,handle_left)` of
`tests/t13_injections.py` (the atom `at(B,handle_left)` is gone from the outcome cases of
`Goto`), every parameter at its declared prior mean.

- `settings.json`: the solver settings (`pomdp.deployment.SolverSettings`)
- `jam_removal.tables.json`: the tables file the solver read (`pomdp.deployment.solver_input`)
- `jam_removal.policy.json`: written by `julia/solve_bound.jl`, with its block `bound`

The default tests replay the policy in Python. To make the three files again:

```bash
MAAOS_JULIA=1 python -B -c "from tests.test_t15_deployment import regenerate; regenerate()"
```
