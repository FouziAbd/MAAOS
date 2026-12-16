# Solve every *.tables.json document (maaos-pomdp-tables/1) of a directory in ONE Julia process,
# in name order, and write NAME.policy.json beside each (maaos-alpha-policy/1, unchanged format).
# The settings are those of solve_tables.jl plus prunethresh=Inf, which switches off
# NativeSARSOP's prune_alpha! (ADR T8, decision 6); strict-dominance pruning stays on. Each model
# is solved twice and the script errors if the two solves differ. The policy's `solver` block
# records the setting (as the string "Inf": JSON has no Inf).
#
# The stopping rule (ADR T8, decision 6, amendment 1): NativeSARSOP's own iteration of
# `POMDPTools.solve_info` (sample!, backup!, prune!) is written out here, without the wall-clock
# condition (max_time is Inf) and without the verbose output, with one more condition: the loop
# stops before an iteration when the search tree holds more than MAX_LIVE_BELIEFS live (unpruned)
# belief nodes, the "# Beliefs" count of the solver's own log. The policy is built from the tree
# as solve_info builds it. A solve counts as stopped only when the rule ended the loop: the step
# cap and the precision condition still held and the tree was above the limit. Only a solve
# the rule stopped gets one more top-level key after `solver`: `stopped` = (rule, limit,
# live_beliefs, iterations, lower, upper); every other policy is byte for byte what the script
# wrote before the rule. The loop calls functions NativeSARSOP 0.1.4 does not export
# (SARSOPTree, root_diff, sample!, backup!, prune!) and reads tree.b_pruned, tree.Γ,
# tree.V_lower and tree.V_upper (DEBT-T8-SOLVER-LOOP).
# Run from the repository root:
#   ~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/solve_many.jl DIR
using POMDPs, POMDPTools, NativeSARSOP, JSON3
include(joinpath(@__DIR__, "compile_tabular.jl"))

const MAX_STEPS = 500
const PRECISION = 1e-6
const PRUNETHRESH = Inf
const MAX_LIVE_BELIEFS = 2000
const SUFFIX = ".tables.json"

budgeted_solver() = NativeSARSOP.SARSOPSolver(;
    max_time=Inf, max_steps=MAX_STEPS, precision=PRECISION, verbose=false,
    prunethresh=PRUNETHRESH,
    init_lower=NativeSARSOP.BlindLowerBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf),
    init_upper=NativeSARSOP.FastInformedBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf))

# The live (unpruned) belief nodes of the search tree.
live(tree) = length(tree.b_pruned) - sum(tree.b_pruned)

# NativeSARSOP's solve_info loop with the live-belief rule; returns (policy, stop record or
# nothing).
function solve_with_rule(solver, m)
    tree = NativeSARSOP.SARSOPTree(solver, m)
    iter = 0
    while iter <= solver.max_steps && NativeSARSOP.root_diff(tree) > solver.precision &&
          live(tree) <= MAX_LIVE_BELIEFS
        NativeSARSOP.sample!(solver, tree)
        NativeSARSOP.backup!(tree)
        NativeSARSOP.prune!(solver, tree)
        iter += 1
    end
    pol = AlphaVectorPolicy(m, getproperty.(tree.Γ, :alpha),
                            ordered_actions(m)[getproperty.(tree.Γ, :action)])
    # The record says the rule ended the loop: the other two conditions still held.
    stopped = iter <= solver.max_steps && NativeSARSOP.root_diff(tree) > solver.precision &&
              live(tree) > MAX_LIVE_BELIEFS
    stop = stopped ?
        (rule="live_beliefs", limit=MAX_LIVE_BELIEFS, live_beliefs=live(tree), iterations=iter,
         lower=tree.V_lower[1], upper=tree.V_upper[1]) : nothing
    return pol, stop
end

function solve_one(tables_path, policy_path)
    m, (S, A, O), J = compile_tabular(tables_path)
    p1, stop1 = solve_with_rule(budgeted_solver(), m)
    p2, stop2 = solve_with_rule(budgeted_solver(), m)
    (p1.alphas == p2.alphas && p1.action_map == p2.action_map && isequal(stop1, stop2)) ||
        error("two NativeSARSOP solves of $tables_path differ")
    out = (format="maaos-alpha-policy/1", model=J.model, states=S, actions=A, observations=O,
           alphas=p1.alphas, alpha_actions=[A[a] for a in p1.action_map],
           value_b0=value(p1, initialstate(m)),
           solver=(name="NativeSARSOP", version="0.1.4", max_steps=MAX_STEPS,
                   precision=PRECISION, prunethresh=string(PRUNETHRESH), julia=string(VERSION)))
    if stop1 !== nothing
        out = merge(out, (stopped=stop1,))
    end
    open(policy_path, "w") do io
        JSON3.write(io, out)
        println(io)
    end
    suffix = stop1 === nothing ? "" :
        "; stopped by the live-belief rule at iteration $(stop1.iterations) " *
        "($(stop1.live_beliefs) live beliefs, gap $(stop1.upper - stop1.lower))"
    println(basename(tables_path), ": value(b0) = ", out.value_b0,
            "; alpha vectors = ", length(p1.alphas), suffix)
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
