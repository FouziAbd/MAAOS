# julia/ — pinned Julia project for the thesis POMDP work

Outside the guarded Python packages and never used by the default offline suite
(`.claude/rules/v1-scope.md` "Thesis exception"). Solved policies reach the Python side only as
committed artifacts (from phase T4); regeneration is opt-in.

- Julia **1.10.13** (LTS), exactly. `Project.toml` pins `julia = "1.10"` and the committed
  `Manifest.toml` pins every package version: POMDPs 1.0.0, POMDPTools 1.1.0, NativeSARSOP 0.1.4,
  POMDPModels 0.4.22, JSON3 1.14.4, StableRNGs 1.1.0. Do not upgrade across Julia 1.13 (its
  hash change can reorder `Dict` iteration and so break byte-identical artifacts).
- Install used on the owner's machine (no PATH or shell-profile change):

  ```bash
  mkdir -p ~/.local/opt && cd ~/.local/opt
  curl -fsSLO https://julialang-s3.julialang.org/bin/linux/x64/1.10/julia-1.10.13-linux-x86_64.tar.gz
  echo "f2bfa080db29b50a9bf250f69e9acdcfd8b7c49409dee5e55588f986706fb8bd  julia-1.10.13-linux-x86_64.tar.gz" | sha256sum -c -
  tar -xzf julia-1.10.13-linux-x86_64.tar.gz
  ~/.local/opt/julia-1.10.13/bin/julia --project=julia -e 'using Pkg; Pkg.instantiate()'
  ```

- `tiger.jl` — the T2 toolchain check: NativeSARSOP on Tiger with iteration budgets and no
  wall-clock cap, solved twice (alpha vectors must be identical) and once via its
  `SparseTabularPOMDP` conversion (same value). Run from the repository root:

  ```bash
  ~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/tiger.jl
  ```

## T4: the offline solve path

The Python side compiles a declared-domain IR into tables (`pomdp.compile.Tables.dumps()`, format
`maaos-pomdp-tables/1`). Julia solves the tables offline, and the policy comes back as a JSON
artifact (`maaos-alpha-policy/1`) that `pomdp.policy.AlphaVectorPolicy` replays in pure Python.
The default suite never starts Julia.

- `compile_tabular.jl` reads a tables document into a `SparseTabularPOMDP`. It rejects rows that do
  not sum to 1, and an initial belief that does not.
- `solve_tables.jl TABLES.json POLICY.json` runs NativeSARSOP with an iteration budget (500 steps,
  precision 1e-6, no wall-clock cap). It solves twice and stops with an error if the two solves
  differ. It writes the alpha vectors, the action of each vector, the value at the initial belief,
  the three ordered lists and the tables' `model` block. The `model` block lets replay refuse
  tables that differ from the ones the policy was solved on.
- `export_tiger.jl OUT.json` exports `POMDPModels.TigerPOMDP` as tables. It is the table-level
  fixture: Tiger's rewards depend on the hidden state, and the T1 IR cannot express that.

To regenerate the committed fixtures (`tests/pomdp_artifacts/`), run from the repository root:

```bash
J=~/.local/opt/julia-1.10.13/bin/julia
$J --project=julia julia/export_tiger.jl tests/pomdp_artifacts/tiger.tables.json
$J --project=julia julia/solve_tables.jl tests/pomdp_artifacts/tiger.tables.json tests/pomdp_artifacts/tiger.policy.json
```

The opt-in test runs both scripts and checks the output byte for byte against the committed
fixtures. It also solves and replays the CoopGrid-Jam-PO tables:

```bash
MAAOS_JULIA=1 MAAOS_JULIA_BIN=~/.local/opt/julia-1.10.13/bin/julia \
  python -B -m unittest tests.test_t4_pomdp.TestJuliaRegeneratesTheArtifacts
```

The CoopGrid-Jam-PO artifacts of phase T5 (`domains/cooperative_grid_po/artifacts/`) are written by
`python -B -m tests.t5_artifacts --julia ~/.local/opt/julia-1.10.13/bin/julia`. Python writes the
true model and both tables; Julia solves the POMDP and its fully observable MDP relaxation. Their
opt-in check is `MAAOS_JULIA=1 ... python -B -m unittest tests.test_t5_coopgrid_po`.


## T8: the batch solve without alpha pruning

- `solve_many.jl DIR` solves every `*.tables.json` of `DIR` (in name order) in one Julia process
  and writes `NAME.policy.json` beside each, in the unchanged `maaos-alpha-policy/1` format. The
  settings are those of `solve_tables.jl` plus `prunethresh=Inf`, which switches off
  NativeSARSOP's `prune_alpha!` (strict-dominance pruning stays on); ADR
  `docs/decisions/T8_FITTER_AND_TABULAR_BASELINE.md`, decision 6. Each model is solved twice and
  the script stops with an error if the two solves differ. The policy's `solver` block records
  `"prunethresh": "Inf"` (JSON has no `Inf`). `solve_tables.jl` and the committed T5-T7
  artifacts are not changed (DEBT-T8-PRUNING).

```bash
~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/solve_many.jl DIR
```

The T8 learning curves (`docs/thesis/results/t8/`) are written by
`python -B -m tests.t8_learning --regenerate WORKDIR --julia ~/.local/opt/julia-1.10.13/bin/julia`
(one `solve_many.jl` call over the 280 models). Their opt-in checks are
`MAAOS_JULIA=1 ... python -B -m unittest tests.test_t8_learning_curves` (the 14 dataset-0
policies re-solved byte for byte) and, with `MAAOS_T8_FULL=1` as well, the whole regeneration
byte for byte.
