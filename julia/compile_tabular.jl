# Read a maaos-pomdp-tables/1 JSON document (written by `pomdp.compile.Tables.dumps`) into a
# POMDPTools SparseTabularPOMDP. Malformed tables are rejected loudly. Julia indices are 1-based
# and follow the order of the document's lists.
using JSON3, SparseArrays, POMDPs, POMDPTools

function compile_tabular(path; atol=1e-9)
    J = JSON3.read(read(path, String))
    J.format == "maaos-pomdp-tables/1" || error("$path is not a maaos-pomdp-tables/1 document")
    S, A, O = String.(J.states), String.(J.actions), String.(J.observations)
    si, ai, oi = (Dict(x => i for (i, x) in enumerate(v)) for v in (S, A, O))
    nS, nA, nO = length(S), length(A), length(O)
    T = [spzeros(nS, nS) for _ in 1:nA]            # T[a][s, sp]
    Z = [spzeros(nS, nO) for _ in 1:nA]            # Z[a][sp, o]
    R = zeros(nS, nA)                              # R[s, a] = E[r | s, a] (POMDPTools reads p.R[s, a])
    for t in J.T; T[ai[t.a]][si[t.s], si[t.sp]] += t.p; end
    for z in J.Z; Z[ai[z.a]][si[z.sp], oi[z.o]] += z.p; end
    for r in J.R; R[si[r.s], ai[r.a]] = r.r; end
    for a in 1:nA, s in 1:nS
        abs(sum(T[a][s, :]) - 1) < atol || error("T row (s=$(S[s]), a=$(A[a])) sums to $(sum(T[a][s, :]))")
        abs(sum(Z[a][s, :]) - 1) < atol || error("Z row (sp=$(S[s]), a=$(A[a])) sums to $(sum(Z[a][s, :]))")
    end
    b0 = sparsevec([si[x.s] for x in J.b0], [Float64(x.p) for x in J.b0], nS)
    abs(sum(b0) - 1) < atol || error("b0 sums to $(sum(b0))")
    term = Set{Int}(si[s] for s in J.terminals)
    return SparseTabularPOMDP(T, R, Z, b0, term, Float64(J.discount)), (S, A, O), J
end
