using DiscreteFrequencySpectroscopy, Printf
tag = ARGS[1]
flo, fhi = round(parse(Float64, ARGS[2]) * 1e6; digits = 3), round(parse(Float64, ARGS[3]) * 1e6; digits = 3)
T2, N, eD = parse(Float64, ARGS[4]) * 1e-3, parse(Int, ARGS[5]), parse(Float64, ARGS[6])
if ARGS[7] == "gpu"
    using CUDA
    const backend, ArrayType = CUDABackend(), CuArray
else
    using KernelAbstractions
    const backend, ArrayType = CPU(), Array
end
kw = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS[8:end])
W = 2π * (fhi - flo)
p = Params(; N, ω0 = 2π * flo, W, ε = eD * W / N, T2)
name = @sprintf("band=%g-%gMHz_T2=%s_N=%d_e=%g", flo / 1e6, fhi / 1e6, isinf(T2) ? "Inf" : @sprintf("%gus", T2 * 1e6), N, eD)
out = joinpath(pwd(), "results", tag)
mkpath(out)
isfile(joinpath(out, name * ".jld2")) && (println("$name: already computed"); exit())
log = make_logger(joinpath(out, name * ".log"))
check(p)
if haskey(kw, "ours")
    g = split(kw["ours"], r"[,/]")         # '/': sbatch --export splits at commas
    τo, Mg, Rg = parse(Float64, g[1]) * 1e-6, parse(Int, g[2]), parse(Int, g[3])
else
    τo, Mg, Rg = 133.08e-6 * (2π * 2e6 / 282) / Δ(p), 19, 3
end
convM = haskey(kw, "convM") ? parse(Int, kw["convM"]) : nothing
τlist = haskey(kw, "two_windows") ? [τo / 1.5, τo] :
        haskey(kw, "tauT2") ? [parse(Float64, x) * p.T2 for x in split(kw["tauT2"], r"[,/]")] :   # fractions of T₂
        haskey(kw, "norefine") ? [τo / 1.5, τo, 1.5τo] : nothing
τextra = haskey(kw, "periods") ? [k * period(p) for k in UnitRange(parse.(Int, split(kw["periods"], ":"))...)] : Float64[]
Kcap = haskey(kw, "Kcap") ? parse(Int, kw["Kcap"]) : 100_000
log(@sprintf("=== %s: Δ/2π = %.4g Hz, ε/2π = %.4g Hz, pulse density %.3f; guesses ours τ = %.4g μs, M = %d, R = %d; conv M %s; %d whole-period windows; Kcap %d",
             name, Δ(p) / 2π, p.ε / 2π, gridstep(p) * ω(p, p.N) / 2π, τo * 1e6, Mg, Rg, convM === nothing ? "14 … 26" : string(convM), length(τextra), Kcap))
convonly = haskey(kw, "convonly")
to = convonly ? 0.0 : @elapsed o = design_ours(p, τo, Mg, Rg; τextra, τlist, near = haskey(kw, "near"), extend = !haskey(kw, "noextend"), Kcap, samples = false, backend, ArrayType, log, ckpt = joinpath(out, name * "_ckpt.jld2"))
tc = @elapsed c = design_conv_edge(p; Mg = convM, backend, ArrayType, log, ckpt = joinpath(out, name * "_convckpt.jld2"))
cb = c.best
line = convonly ? @sprintf("%s: conv only | ", name) : @sprintf("%s: adv %.4f | ours T %.5g ms ± %.3g (τ %.4g μs, Δτ %.2f, M %d, R %d, max fn %.4f, H₀ %.4g ms%s, %.0f s) | ",
                name, cb === nothing ? NaN : cb.T_sig / o.best.Tbest, o.best.Tbest * 1e3, Tstd(o.best) * 1e3, o.best.τ * 1e6, Δ(p) * o.best.τ, o.best.M, o.best.R,
                maximum(o.best.fn), o.best.R * o.best.M * o.best.τ * 1e3, o.capped ? ", CAPPED" : "", to)
line *=
       (cb === nothing ? @sprintf("conv: no design (%.0f s)", tc) :
        @sprintf("conv T %.5g ms ± %.3g (τ %.4g μs, ετ %.2f, M₀ %d, %.0f s)", cb.T_sig * 1e3, sqrt(cb.T_sig_var) * 1e3, cb.τ * 1e6, p.ε * cb.τ, cb.M, tc))
log(line)
open(io -> println(io, line), joinpath(out, "points.log"), "a")
save_atomic(joinpath(out, name * ".jld2"); p, ours = convonly ? nothing : o.best, ours_scans = convonly ? nothing : o.scans,
            ours_capped = convonly ? false : o.capped, conv = cb, conv_results = c.results,
            t_ours = to, t_conv = tc)
rm(joinpath(out, name * "_ckpt.jld2"); force = true)
rm(joinpath(out, name * "_convckpt.jld2"); force = true)
