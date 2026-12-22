using DiscreteFrequencySpectroscopy, KernelAbstractions, JLD2, Printf
emin = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 17.0
dir, out = joinpath(pwd(), "results", "pts"), joinpath(pwd(), "results", "conv_grid")
mkpath(out)
ets = [0.6 * 1.06^j for j in 0:21]
Ms = 6:30
i0, n0 = length(ARGS) >= 3 ? (parse(Int, ARGS[2]), parse(Int, ARGS[3])) : (1, 1)      # optional: every n0-th file from the i0-th
for f in sort([f for f in readdir(dir) if endswith(f, ".jld2") && !occursin("ckpt", f) && !occursin("_e2e", f) && !occursin(".tmp", f)])[i0:n0:end]
    isfile(joinpath(out, f)) && continue
    d = load(joinpath(dir, f)); p = d["p"]; D = Δ(p)
    p.ε / D >= emin || continue
    res = Dict{Tuple{Float64, Int}, NamedTuple}()
    for M in Ms, e in ets
        τ = e / p.ε
        fr, mt, vt, Tstar = conv_montecarlo(p, τ, M; backend = CPU(), ArrayType = Array)
        i = argmax(mt[2:end]) + 1
        res[(τ, M)] = (τ = τ, M = M, Tstar = Tstar, worst = maximum(fr[2:end]), fp = fr[1], T_sig = mt[i], T_sig_var = vt[i],
                       T_H0 = 2p.N * M * τ, pass = maximum(fr[2:end]) <= p.δ)
    end
    b = argmin(r -> r.T_sig, [r for r in values(res) if r.pass])
    atedge = b.M in (first(Ms), last(Ms)) || p.ε * b.τ < 1.01 * ets[1] || p.ε * b.τ > ets[end] / 1.01
    old = d["conv"]
    line = @sprintf("%s: Δ/2π = %g Hz, ε/Δ = %g | grid: ετ %.3f, M %d, TΔ %.4g%s | design_conv_edge: ετ %.3f, M %d, TΔ %.4g | ratio %.3f",
                    replace(f, ".jld2" => ""), D / 2π, p.ε / D, p.ε * b.τ, b.M, b.T_sig * D, atedge ? " (AT THE EDGE OF THE GRID)" : "",
                    p.ε * old.τ, old.M, old.T_sig * D, b.T_sig / old.T_sig)
    println(line)
    open(io -> println(io, line), joinpath(out, "points.log"), "a")
    save_atomic(joinpath(out, f); p, conv = b, conv_results = res, atedge)
end
println("ALL DONE")
