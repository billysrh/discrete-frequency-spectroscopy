using DiscreteFrequencySpectroscopy, Printf
tag = ARGS[1]
flo, fhi, T2, N, eD = parse(Float64, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4]) * 1e-3, parse(Int, ARGS[5]), parse(Float64, ARGS[6])
if get(ARGS, 7, "") == "gpu"
    using CUDA
    const backend, ArrayType = CUDABackend(), CuArray
else
    using KernelAbstractions
    const backend, ArrayType = CPU(), Array
end
W = 2π * (fhi - flo) * 1e6
p = Params(; N, ω0 = 2π * flo * 1e6, W, ε = eD * W / N, T2)
name = @sprintf("band=%g-%gMHz_T2=%gus_N=%d_e=%g", flo, fhi, T2 * 1e6, N, eD)
out = joinpath(dirname(@__DIR__), "results", tag)
mkpath(out)
isfile(joinpath(out, name * ".jld2")) && (println("$name: already computed"); exit())
log = make_logger(joinpath(out, name * ".log"))
check(p)
if length(ARGS) >= 12
    τo, Mg, Rg, τc, M0 = parse(Float64, ARGS[8]) * 1e-6, parse(Int, ARGS[9]), parse(Int, ARGS[10]), parse(Float64, ARGS[11]) * 1e-6, parse(Int, ARGS[12])
else
    Δ0, ε0 = 2π * 2e6 / 282, 3 * 2π * 2e6 / 282
    τo, Mg, Rg, τc, M0 = 133.08e-6 * Δ0 / Δ(p), 19, 3, 7.474e-6 * ε0 / p.ε, 20
end
log(@sprintf("=== %s: Δ/2π = %.4g Hz, ε/2π = %.4g Hz, pulse density %.3f; guesses ours τ = %.4g μs, M = %d, R = %d; conv τ = %.4g μs, M₀ = %d",
             name, Δ(p) / 2π, p.ε / 2π, gridstep(p) * ω(p, p.N) / 2π, τo * 1e6, Mg, Rg, τc * 1e6, M0))
to = @elapsed o = design_ours(p, τo, Mg, Rg; backend, ArrayType, log, ckpt = joinpath(out, name * "_ckpt.jld2"))
tc = @elapsed c = design_conv_edge(p; backend, ArrayType, log, ckpt = joinpath(out, name * "_convckpt.jld2"))
b, cb = o.best, c.best
line = @sprintf("%s: adv %.3f | ours T %.4f ms (τ %.4g μs, Δτ %.2f, M %d, R %d, max fn %.4f, H₀ %.4f ms, %.0f s) | conv T %.4f ms (τ %.4g μs, ετ %.2f, %.1f periods of ω₁, M₀ %d, %.0f s)",
                name, cb.T_sig / b.Tbest, b.Tbest * 1e3, b.τ * 1e6, Δ(p) * b.τ, b.M, b.R, maximum(b.fn), b.R * b.M * b.τ * 1e3, to,
                cb.T_sig * 1e3, cb.τ * 1e6, p.ε * cb.τ, cb.τ * ω(p, 1) / 2π, cb.M, tc)
log(line)
open(io -> println(io, line), joinpath(out, "points.log"), "a")
save_atomic(joinpath(out, name * ".jld2"); p, ours = b, ours_scans = o.scans, conv = cb, conv_results = c.results, t_ours = to, t_conv = tc)
rm(joinpath(out, name * "_ckpt.jld2"); force = true)
rm(joinpath(out, name * "_convckpt.jld2"); force = true)
