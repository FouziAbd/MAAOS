# Export POMDPModels.TigerPOMDP as maaos-pomdp-tables/1 JSON: the T4 table-level fixture (Tiger's
# rewards depend on the hidden state, which the T1 IR does not express). State `false` is the
# tiger behind the left door; actions 0/1/2 are listen / open left / open right.
#   ~/.local/opt/julia-1.10.13/bin/julia --project=julia julia/export_tiger.jl OUT.json
using POMDPs, POMDPTools, POMDPModels, JSON3, SparseArrays

function main(path)
    t = SparseTabularPOMDP(TigerPOMDP())
    S = ["tiger_left", "tiger_right"]
    A = ["listen", "open_left", "open_right"]
    O = ["hear_left", "hear_right"]
    Ts = [(s=S[s], a=A[a], sp=S[sp], p=p) for a in 1:3 for s in 1:2
          for (sp, p) in zip(findnz(t.T[a][s, :])...)]
    Zs = [(a=A[a], sp=S[sp], o=O[o], p=p) for a in 1:3 for sp in 1:2
          for (o, p) in zip(findnz(t.O[a][sp, :])...)]
    Rs = [(s=S[s], a=A[a], r=t.R[s, a]) for s in 1:2 for a in 1:3]
    b0 = [(s=S[s], p=p) for (s, p) in zip(findnz(t.initial_probs)...)]
    out = (format="maaos-pomdp-tables/1",
           model=(source="POMDPModels.TigerPOMDP() via SparseTabularPOMDP (POMDPModels 0.4.22)",),
           states=S, actions=A, observations=O, T=Ts, Z=Zs, R=Rs, b0=b0,
           terminals=String[S[s] for s in sort(collect(t.terminal_states))], discount=t.discount)
    open(path, "w") do io
        JSON3.write(io, out)
        println(io)
    end
end

main(ARGS[1])
