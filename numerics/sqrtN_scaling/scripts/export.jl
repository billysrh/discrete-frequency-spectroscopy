using DiscreteFrequencySpectroscopy, JLD2, Printf
dir = joinpath(pwd(), "results", "pts")
out = ARGS[1]
t2s(p) = isinf(p.T2) ? "Inf" : @sprintf("%g", p.T2 * 1e3)
points = Set((r[3], parse(Int, r[4])) for r in split.(readlines(joinpath(@__DIR__, "../points.txt"))))
files = sort([f for f in readdir(dir) if endswith(f, ".jld2") && !occursin("ckpt", f) && !occursin("_e2e", f) && !occursin(".tmp", f)])
open(joinpath(out, "sqrtN_T.csv"), "w") do io
    println(io, "protocol,T2_ms,N,T_s,T_std_s,tau_s,M,R,capped")
    for f in files
        d = load(joinpath(dir, f))
        p, b, c = d["p"], d["ours"], d["conv"]
        (t2s(p), p.N) in points || continue
        @printf(io, "ours,%s,%d,%.10g,%.10g,%.10g,%d,%d,%d\n", t2s(p), p.N, b.Tbest, Tstd(b), b.τ, b.M, b.R, d["ours_capped"])
        c === nothing || @printf(io, "conv,%s,%d,%.10g,%.10g,%.10g,%d,1,0\n", t2s(p), p.N, c.T_sig, sqrt(c.T_sig_var), c.τ, c.M)
    end
end
open(joinpath(out, "sqrtN_fn.csv"), "w") do io
    println(io, "protocol,T2_ms,N,index,rate")
    for f in sort([f for f in readdir(dir) if endswith(f, "_e2e1000.jld2")])
        d = load(joinpath(dir, f))
        p, e, cv = d["p"], d["e2e"], d["conv"]
        p.N >= 13 && t2s(p) in ("Inf","4.3","2","1","0.5","0.2") && (t2s(p), p.N) in points || continue
        for (i, r) in enumerate(e.fn); @printf(io, "ours,%s,%d,%d,%.6g\n", t2s(p), p.N, i, r); end
        cv === nothing && continue
        for (i, r) in enumerate(cv.fn); i == 1 && continue; @printf(io, "conv,%s,%d,%d,%.6g\n", t2s(p), p.N, i - 1, r); end
    end
end
