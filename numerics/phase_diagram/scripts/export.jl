using DiscreteFrequencySpectroscopy, JLD2, Printf
dir = joinpath(pwd(), "results", "pts")
out = ARGS[1]
g(x) = @sprintf("%.6g", x)
key(p) = (Δ(p) / 2π, p.ε / Δ(p))
files = [f for f in readdir(dir) if endswith(f, ".jld2") && !occursin("ckpt", f) && !occursin("_e2e", f) && !occursin(".tmp", f)]

function merged(f)
    d = Dict{String, Any}(load(joinpath(dir, f)))
    for tag in ("pts_short", "pts_mid")
        g = joinpath(pwd(), "results", tag, f)
        isfile(g) || continue
        o = load(g)["ours"]
        o !== nothing && (d["ours"] === nothing || o.Tbest < d["ours"].Tbest) && (d["ours"] = o; d["ours_capped"] = load(g)["ours_capped"])
    end
    sb = joinpath(pwd(), "results", "short_branch")      # single windows τ scanned with M ≤ ⌊T_known/τ⌋ (scripts/short_branch.jl)
    for h in (isdir(sb) ? readdir(sb) : String[])
        startswith(h, replace(f, ".jld2" => "") * "_tau=") && endswith(h, ".jld2") || continue
        o = load(joinpath(sb, h))["scan"]
        o.M > 0 && (d["ours"] === nothing || o.Tbest < d["ours"].Tbest) && (d["ours"] = o; d["ours_capped"] = false)
    end
    g = joinpath(pwd(), "results", "conv_grid", f)
    if isfile(g)
        c = load(g)["conv"]
        (d["conv"] === nothing || c.T_sig < d["conv"].T_sig) && (d["conv"] = c)
    end
    return d
end
pts = sort([(f, merged(f)) for f in files]; by = x -> (-key(x[2]["p"])[1], key(x[2]["p"])[2]))
open(joinpath(out, "phase_T.csv"), "w") do io
    println(io, "Delta_Hz,eps_over_Delta,ours_tauD,ours_M,ours_R,ours_TD,ours_TD_std,conv_tauD,conv_M,conv_TD,conv_TD_std,ours_capped")
    for (f, d) in pts
        p, b, c = d["p"], d["ours"], d["conv"]; D = Δ(p); (Dh, e) = key(p)
        cv = c === nothing ? ("NaN", 0, "NaN", "NaN") : (g(c.τ * D), c.M, g(c.T_sig * D), g(sqrt(c.T_sig_var) * D))
        ou = b === nothing ? ("NaN", 0, 0, "NaN", "NaN") : (g(b.τ * D), b.M, b.R, g(b.Tbest * D), g(Tstd(b) * D))   # conv only
        println(io, join([g(round(Dh; digits = 6)), g(e), ou..., cv..., Int(d["ours_capped"])], ","))
    end
end
