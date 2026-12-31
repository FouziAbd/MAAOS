# Solve every *.tables.json document (maaos-pomdp-tables/1) of a directory in ONE Julia process,
# in name order, under one settings file, and write NAME.policy.json beside each: the format of
# solve_many.jl (maaos-alpha-policy/1) with one more top-level key, `bound` (ADR T15, decision 8):
#
#     tables_sha256     sha256 of the tables file's bytes, taken from the very bytes that are then
#                       parsed and solved (the file is read once)
#     planning_digest   the planning digest that file carries in its `model` block, as it stands
#     settings_sha256   sha256 of the settings file's bytes
#
# The script compares none of the three with anything Python says; `pomdp.deployment` does that.
#
# The settings file is the canonical settings block of `pomdp.deployment.SolverSettings`. Every
# setting comes from it. The script stops with an error when the file has another set of keys,
# when it names another solver or stopping rule, or when its Julia version, its solver version or
# its Manifest sha256 is not that of the running environment. The resolution and the iteration
# limits of the two initial bounds are those of solve_many.jl; they are constants of this script
# and not settings (`tests/test_t15_deployment.py` pins the lines).
#
# One solve per model; determinism is checked by solving again in a later run. The loop below is
# solve_many.jl's: NativeSARSOP's own iteration of `POMDPTools.solve_info` written out, without
# the wall-clock condition, with the live-belief rule and the same `stopped` record. It calls
# functions NativeSARSOP 0.1.4 does not export and reads fields of its tree (DEBT-T8-SOLVER-LOOP).
#
# SHA and TOML are standard libraries of Julia; julia/Project.toml does not change for them.
# Run from the repository root:
#   ~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/solve_bound.jl SETTINGS.json DIR
using POMDPs, POMDPTools, NativeSARSOP, JSON3, SHA, TOML
include(joinpath(@__DIR__, "compile_tabular.jl"))

const SETTINGS_FORMAT = "maaos-t15-solver-settings/1"
const SETTINGS_KEYS = ["format", "julia", "manifest_sha256", "max_steps", "precision",
                       "prune_threshold", "solver", "stopping_rule"]
const SUFFIX = ".tables.json"

hexdigest(bytes) = bytes2hex(sha256(bytes))
names_of(object) = sort([string(k) for k in keys(object)])

# The settings of the file, refused when they are not those of the running environment.
function read_settings(path)
    bytes = read(path)
    J = JSON3.read(IOBuffer(bytes))
    names_of(J) == SETTINGS_KEYS || error("$path: the keys are $(names_of(J))")
    names_of(J.solver) == ["name", "version"] || error("$path: solver has other keys")
    names_of(J.stopping_rule) == ["limit", "name"] || error("$path: stopping_rule has other keys")
    J.format == SETTINGS_FORMAT || error("$path is not a $SETTINGS_FORMAT document")
    J.solver.name == "NativeSARSOP" || error("$path names the solver $(J.solver.name)")
    J.stopping_rule.name == "live_beliefs" || error("$path names the rule $(J.stopping_rule.name)")
    manifest = read(joinpath(dirname(Base.active_project()), "Manifest.toml"))
    pinned = TOML.parse(String(copy(manifest)))["deps"]["NativeSARSOP"][1]["version"]
    for (what, stated, running) in (
            ("Julia version", J.julia, string(VERSION)),
            ("solver version (Manifest)", J.solver.version, pinned),
            ("solver version (loaded)", J.solver.version, string(pkgversion(NativeSARSOP))),
            ("Manifest sha256", J.manifest_sha256, hexdigest(manifest)))
        stated == running || error("$path: the $what is $stated, the environment's is $running")
    end
    return (sha256=hexdigest(bytes), name=String(J.solver.name), version=String(J.solver.version),
            julia=String(J.julia), max_steps=Int(J.max_steps), precision=Float64(J.precision),
            prunethresh=parse(Float64, J.prune_threshold), rule=String(J.stopping_rule.name),
            limit=Int(J.stopping_rule.limit))
end

solver_of(s) = NativeSARSOP.SARSOPSolver(;
    max_time=Inf, max_steps=s.max_steps, precision=s.precision, verbose=false,
    prunethresh=s.prunethresh,
    init_lower=NativeSARSOP.BlindLowerBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf),
    init_upper=NativeSARSOP.FastInformedBound(; bel_res=1e-2, max_iter=10_000, max_time=Inf))

# The live (unpruned) belief nodes of the search tree.
live(tree) = length(tree.b_pruned) - sum(tree.b_pruned)

# NativeSARSOP's solve_info loop with the live-belief rule; returns (policy, stop record or
# nothing). The loop of solve_many.jl, with the settings' limit.
function solve_with_rule(s, m)
    solver = solver_of(s)
    tree = NativeSARSOP.SARSOPTree(solver, m)
    iter = 0
    while iter <= solver.max_steps && NativeSARSOP.root_diff(tree) > solver.precision &&
          live(tree) <= s.limit
        NativeSARSOP.sample!(solver, tree)
        NativeSARSOP.backup!(tree)
        NativeSARSOP.prune!(solver, tree)
        iter += 1
    end
    pol = AlphaVectorPolicy(m, getproperty.(tree.Γ, :alpha),
                            ordered_actions(m)[getproperty.(tree.Γ, :action)])
    # The record says the rule ended the loop: the other two conditions still held.
    stopped = iter <= solver.max_steps && NativeSARSOP.root_diff(tree) > solver.precision &&
              live(tree) > s.limit
    stop = stopped ?
        (rule=s.rule, limit=s.limit, live_beliefs=live(tree), iterations=iter,
         lower=tree.V_lower[1], upper=tree.V_upper[1]) : nothing
    return pol, stop
end

function solve_one(s, tables_path, policy_path)
    bytes = read(tables_path)                       # read once: hashed and parsed below
    tables_sha256 = hexdigest(bytes)
    m, (S, A, O), J = compile_tabular(IOBuffer(bytes))
    names_of(J.model) == ["planning_digest"] ||
        error("$tables_path: the model block is not the planning digest alone")
    p, stop = solve_with_rule(s, m)
    out = (format="maaos-alpha-policy/1", model=J.model, states=S, actions=A, observations=O,
           alphas=p.alphas, alpha_actions=[A[a] for a in p.action_map],
           value_b0=value(p, initialstate(m)),
           solver=(name=s.name, version=s.version, max_steps=s.max_steps, precision=s.precision,
                   prunethresh=string(s.prunethresh), julia=s.julia),
           bound=(tables_sha256=tables_sha256, planning_digest=String(J.model.planning_digest),
                  settings_sha256=s.sha256))
    if stop !== nothing
        out = merge(out, (stopped=stop,))
    end
    open(policy_path, "w") do io
        JSON3.write(io, out)
        println(io)
    end
    suffix = stop === nothing ? "" :
        "; stopped by the live-belief rule at iteration $(stop.iterations) " *
        "($(stop.live_beliefs) live beliefs, gap $(stop.upper - stop.lower))"
    println(basename(tables_path), ": value(b0) = ", out.value_b0,
            "; alpha vectors = ", length(p.alphas), suffix)
end

function main(settings_path, dir)
    s = read_settings(settings_path)
    names = sort(filter(n -> endswith(n, SUFFIX), readdir(dir)))
    isempty(names) && error("no *$SUFFIX file in $dir")
    for name in names
        stem = name[1:end - length(SUFFIX)]
        solve_one(s, joinpath(dir, name), joinpath(dir, stem * ".policy.json"))
    end
end

length(ARGS) == 2 || error("usage: solve_bound.jl SETTINGS.json DIR")
main(ARGS[1], ARGS[2])
