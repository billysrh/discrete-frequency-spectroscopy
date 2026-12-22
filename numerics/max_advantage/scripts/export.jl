using DiscreteFrequencySpectroscopy, JLD2, Printf

# Export all designs at the eight coherence times in the paper. The plotting scripts select the maximum per T2.
out = only(ARGS)
mkpath(out)
rows = String[]
for t in (135, 270, 540, 1080, 2160, 4320, 8640, 17280)
    dir = joinpath(@__DIR__, "..", "results", "sweep2", "T2=$(t)us")
    before = length(rows)
    for f in readdir(dir)
        m = match(r"T2=(\d+)us_N=(\d+)_e=([\d.]+)\.jld2$", f)
        m === nothing && continue
        x = load(joinpath(dir, f))
        a, c = x["ours"], x["conv"]
        push!(rows, @sprintf("%s,%s,%s,%.6g,%.6g,%.6g,%.6g,%d,%d,%d",
            m[1], m[2], m[3], a.Tbest * 1e3, c.T_sig * 1e3,
            a.τ * 1e6, c.τ * 1e6, a.M, a.R, c.M))
    end
    length(rows) > before || error("No completed design for T2=$(t)us")
end
open(joinpath(out, "maxadv_sweep2.csv"), "w") do io
    println(io, "T2_us,N,eps_over_Delta,T_ours_ms,T_conv_ms,tau_ours_us,tau_conv_us,M,R,M0")
    foreach(row -> println(io, row), rows)
end
