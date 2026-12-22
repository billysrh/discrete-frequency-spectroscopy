using DiscreteFrequencySpectroscopy, Printf, JLD2, Statistics
tag, name = ARGS[1], ARGS[2]
if ARGS[3] == "gpu"
    using CUDA
    const backend, ArrayType = CUDABackend(), CuArray
else
    using KernelAbstractions
    const backend, ArrayType = CPU(), Array
end
out = joinpath(pwd(), "results", tag)
d = load(joinpath(out, name * ".jld2"))
p = Params(d["p"]; e2e_trials = parse(Int, get(ARGS, 4, "1000")))
dst = joinpath(out, @sprintf("%s_e2e%d.jld2", name, p.e2e_trials))
isfile(dst) && (println("$dst: already computed"); exit())
log = make_logger(joinpath(out, @sprintf("%s_e2e%d.log", name, p.e2e_trials)))
b = d["ours"]
τ, M, R = b.τ, b.M, b.R
sfull = round(Int, b.Sstar * M^2)
log(@sprintf("=== %s: end-to-end at τ = %.4g μs, M = %d, R = %d, M² S* = %d, design T = %.5g ms; %d trials", name, τ * 1e6, M, R, sfull, b.Tbest * 1e3, p.e2e_trials))
PQ = pq_table(build_pulse_table(p))
nb = clamp(4 * 2^30 ÷ (p.Nφ * M * R * p.NY * 8), 1, p.N)
t = @elapsed refs = [begin
    y = design_samples(p, PQ, τ, 0:M * R - 1; ns = collect(n0:min(n0 + nb - 1, p.N)), backend, ArrayType)
    design_reference(p, y, τ, M, R)
end for n0 in 1:nb:p.N]
ref = (fn = reduce(vcat, [r.fn for r in refs]), T = reduce(vcat, [r.T for r in refs]), σfn = reduce(vcat, [r.σfn for r in refs]),
       σT = reduce(vcat, [r.σT for r in refs]))
log(@sprintf("design values of all %d candidates and the jackknife in %.0f s: fn %.4f–%.4f, T %.5g–%.5g ms", p.N * p.Nφ, t,
             minimum(ref.fn), maximum(ref.fn), minimum(ref.T) * 1e3, maximum(ref.T) * 1e3))
t = @elapsed e = e2e_ours(p, PQ, τ, M, R, sfull; backend, ArrayType, log)
z = e2e_z(p, e, ref)
log(@sprintf("ours (%.0f s): fn mean %.4f (design %.4f), worst %.4f; T mean %.5g ms (design %.5g), worst %.5g ms (design %.5g); fp %.4f; z fn %+.3f ± %.3f, T %+.3f ± %.3f, %s",
             t, mean(e.fn), mean(ref.fn), maximum(e.fn), mean(e.Tmean) * 1e3, mean(ref.T) * 1e3, maximum(e.Tmean) * 1e3, maximum(ref.T) * 1e3,
             e.fp, mean(z.zfn), std(z.zfn), mean(z.zT), std(z.zT), z.pass ? "PASS" : "FAIL"))
c = d["conv"]
cv = nothing
if c !== nothing
    t = @elapsed (f, mt, vt, _) = conv_montecarlo(p, c.τ, c.M; ns = collect(1:p.N), trials = p.e2e_trials,
                                                    seed = hash((p.seed, row(p), p.ε, p.T2, :e2e_conv)) % UInt64, backend, ArrayType)
    cv = (fn = f, Tmean = mt, Tvar = vt)
    log(@sprintf("conv (%.0f s) at τ = %.4g μs, M = %d: fn worst %.4f mean %.4f, fp %.4f; T_sig worst %.5g ms (design %.5g), mean %.5g ms",
                 t, c.τ * 1e6, c.M, maximum(f[2:end]), mean(f[2:end]), f[1], maximum(mt[2:end]) * 1e3, c.T_sig * 1e3, mean(mt[2:end]) * 1e3))
end
line = @sprintf("%s e2e%d: ours fn worst %.4f, T worst %.5g ms (design %.5g), z %s; conv %s", name, p.e2e_trials, maximum(e.fn),
                maximum(e.Tmean) * 1e3, b.Tbest * 1e3, z.pass ? "PASS" : "FAIL",
                cv === nothing ? "none" : @sprintf("fn worst %.4f, T worst %.5g ms (design %.5g)", maximum(cv.fn[2:end]), maximum(cv.Tmean[2:end]) * 1e3, c.T_sig * 1e3))
open(io -> println(io, line), joinpath(out, "e2e.log"), "a")
save_atomic(dst; p, ref, e2e = e, z, conv = cv)
