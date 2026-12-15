# Solve every *.tables.json document (maaos-pomdp-tables/1) of a directory in ONE Julia process,
# in name order, and write NAME.policy.json beside each (maaos-alpha-policy/1, unchanged format).
# The settings are those of solve_tables.jl plus prunethresh=Inf, which switches off
# NativeSARSOP's prune_alpha! (ADR T8, decision 6); strict-dominance pruning stays on. Each model
# is solved twice and the script errors if the two solves differ. The policy's `solver` block
# records the setting (as the string "Inf": JSON has no Inf).
# Run from the repository root:
#   ~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/solve_many.jl DIR
using POMDPs, POMDPTools, NativeSARSOP, JSON3
include(joinpath(@__DIR__, "compile_tabular.jl"))

const MAX_STEPS = 500
const PRECISION = 1e-6
const PRUNETHRESH = Inf
const SUFFIX = ".tables.json"

budgeted_solver() = NativeSARSOP.SARSOPSolver(;
    max_time=Inf, max_steps=MAX_STEPS, precision=PRECISION, verbose=false,
    prunethresh=PRUNETHRESH,
    init_lower=NativeSARSOP.BlindLowerBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf),
    init_upper=NativeSARSOP.FastInformedBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf))

function solve_one(tables_path, policy_path)
    m, (S, A, O), J = compile_tabular(tables_path)
    p1 = solve(budgeted_solver(), m)
    p2 = solve(budgeted_solver(), m)
    (p1.alphas == p2.alphas && p1.action_map == p2.action_map) ||
        error("two NativeSARSOP solves of $tables_path differ")
    out = (format="maaos-alpha-policy/1", model=J.model, states=S, actions=A, observations=O,
           alphas=p1.alphas, alpha_actions=[A[a] for a in p1.action_map],
           value_b0=value(p1, initialstate(m)),
           solver=(name="NativeSARSOP", version="0.1.4", max_steps=MAX_STEPS,
                   precision=PRECISION, prunethresh=string(PRUNETHRESH), julia=string(VERSION)))
    open(policy_path, "w") do io
        JSON3.write(io, out)
        println(io)
    end
    println(basename(tables_path), ": value(b0) = ", out.value_b0,
            "; alpha vectors = ", length(p1.alphas))
end

function main(dir)
    names = sort(filter(n -> endswith(n, SUFFIX), readdir(dir)))
    isempty(names) && error("no *$SUFFIX file in $dir")
    for name in names
        stem = name[1:end - length(SUFFIX)]
        solve_one(joinpath(dir, name), joinpath(dir, stem * ".policy.json"))
    end
end

main(ARGS[1])
