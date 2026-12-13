# Solve a maaos-pomdp-tables/1 document with NativeSARSOP under iteration budgets (no wall-clock
# cap), twice, and write the alpha-vector policy as maaos-alpha-policy/1 JSON for pure-Python
# replay (`pomdp.policy.AlphaVectorPolicy`). Errors if the two solves differ.
# Run from the repository root:
#   ~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/solve_tables.jl TABLES.json POLICY.json
using POMDPs, POMDPTools, NativeSARSOP, JSON3
include(joinpath(@__DIR__, "compile_tabular.jl"))

const MAX_STEPS = 500
const PRECISION = 1e-6

budgeted_solver() = NativeSARSOP.SARSOPSolver(;
    max_time=Inf, max_steps=MAX_STEPS, precision=PRECISION, verbose=false,
    init_lower=NativeSARSOP.BlindLowerBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf),
    init_upper=NativeSARSOP.FastInformedBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf))

function main(tables_path, policy_path)
    m, (S, A, O), J = compile_tabular(tables_path)
    p1 = solve(budgeted_solver(), m)
    p2 = solve(budgeted_solver(), m)
    (p1.alphas == p2.alphas && p1.action_map == p2.action_map) ||
        error("two NativeSARSOP solves of the same tables differ")
    out = (format="maaos-alpha-policy/1", model=J.model, states=S, actions=A, observations=O,
           alphas=p1.alphas, alpha_actions=[A[a] for a in p1.action_map],
           value_b0=value(p1, initialstate(m)),
           solver=(name="NativeSARSOP", version="0.1.4", max_steps=MAX_STEPS,
                   precision=PRECISION, julia=string(VERSION)))
    open(policy_path, "w") do io
        JSON3.write(io, out)
        println(io)
    end
    println("value(b0) = ", out.value_b0, "; alpha vectors = ", length(p1.alphas))
end

main(ARGS[1], ARGS[2])
