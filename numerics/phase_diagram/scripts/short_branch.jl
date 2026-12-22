using DiscreteFrequencySpectroscopy, Printf
flo, fhi = round(parse(Float64, ARGS[1]) * 1e6; digits = 3), round(parse(Float64, ARGS[2]) * 1e6; digits = 3)
T2, N, eD, Tk = parse(Float64, ARGS[3]) * 1e-3, parse(Int, ARGS[4]), parse(Float64, ARGS[5]), parse(Float64, ARGS[6]) * 1e-3
if ARGS[8] == "gpu"
    using CUDA
    const backend, ArrayType = CUDABackend(), CuArray
else
    using KernelAbstractions
    const backend, ArrayType = CPU(), Array
end
Rm = length(ARGS) >= 9 ? parse(Int, ARGS[9]) : 10
W = 2π * (fhi - flo)
p = Params(; N, ω0 = 2π * flo, W, ε = eD * W / N, T2)
g = gridstep(p)
τ = max(1, round(Int, parse(Float64, ARGS[7]) * 1e-6 / g)) * g
Mlim = floor(Int, Tk / τ)
name = @sprintf("band=%g-%gMHz_T2=%gus_N=%d_e=%g_tau=%.4g", flo / 1e6, fhi / 1e6, T2 * 1e6, N, eD, τ * 1e6)
out = joinpath(pwd(), "results", "short_branch")
mkpath(out)
PQ = pq_table(build_pulse_table(p))
t0 = time()
y = design_samples(p, PQ, τ, 0:min(Mlim * Rm, 100_000) - 1; backend, ArrayType)
sc = scan_tau(p, y, τ, Mlim)
while sc.M > 0 && sc.R == sc.K ÷ sc.M && 2Rm * Mlim <= 100_000
    global Rm *= 2
    global y = cat(y, design_samples(p, PQ, τ, size(y, 2):Mlim * Rm - 1; backend, ArrayType); dims = 2)
    global sc = scan_tau(p, y, τ, Mlim)
end
line = @sprintf("%s: Δ/2π = %g Hz, ε/Δ = %g, τ = %.4g μs (ετ %.3f, τΔ %.4f), M ≤ %d, R ≤ %d, known TΔ %.4g | ", name, Δ(p) / 2π, eD, τ * 1e6, p.ε * τ, Δ(p) * τ, Mlim, Rm, Tk * Δ(p)) *
       (sc.M > 0 ? @sprintf("M = %d, R = %d, TΔ = %.4g, max fn %.4f%s", sc.M, sc.R, sc.Tbest * Δ(p), maximum(sc.fn), sc.R == sc.K ÷ sc.M ? " (R AT THE EDGE)" : "") : "nothing passes") *
       @sprintf(" (%.0f s)", time() - t0)
println(line)
open(io -> println(io, line), joinpath(out, "points.log"), "a")
save_atomic(joinpath(out, name * ".jld2"); p, scan = sc, Mlim)
