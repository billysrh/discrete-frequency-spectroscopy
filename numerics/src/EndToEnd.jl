"""
    e2e_ours(p, PQ, τ, M, R, sfull; backend, ArrayType, maxpulses = 5×10⁷, log)

`p.e2e_trials` trials of our protocol for every candidate c = j + Nφ (n − 1), (n, φ_j), n = 1 … N, φ_j on the grid:
every trial draws R fresh modulations, compiles modulation r on the windows (r − 1)M … rM − 1 of the global clock,
propagates the full dynamics, draws the outcomes, and stops at the first r with S_r > S* (`sfull` = M² S*).
Returns per candidate the false negative fraction and the mean and variance of the stopping time, and the H₀ false positive
fraction from coin flips.
"""
function e2e_ours(p::Params, PQ::Array{ComplexF64, 3}, τ::Float64, M::Int, R::Int, sfull::Int;
                  backend = CPU(), ArrayType = Array, maxpulses::Int = 50_000_000, log = println)
    nc, trials = p.N * p.Nφ, p.e2e_trials
    seed = hash((p.seed, row(p), p.ε, p.T2, :e2e)) % UInt64
    a = decay(p, τ)
    tstart = collect((0:R * M - 1) .* τ)
    jobs(t) = [(modulation(p, (:e2e, t, r)), (r - 1) * M:r * M - 1) for r in 1:R]
    npt = length(compile_set(p, jobs(1), τ).times)
    chunk = clamp(fld(maxpulses, ceil(Int, 1.2 * npt) + 1), 1, trials)
    fail = zeros(Int, nc); t1 = zeros(nc); t2 = zeros(nc)
    for c0 in 1:chunk:trials
        tr = c0:min(c0 + chunk - 1, trials)
        tc = time()
        ss = compile_set(p, reduce(vcat, jobs.(tr)), τ)
        y = run_dynamics(p, ss, tstart, length(tr), PQ, τ; backend, ArrayType)
        Threads.@threads for c in 1:nc
            for (tl, t) in enumerate(tr)
                S = 0; rstop = R; hit = false
                for r in 1:R
                    K = 0
                    for k in (r - 1) * M + 1:r * M
                        K += u01(seed, t, k, c) < (1 + a * y[c, k, tl]) / 2
                    end
                    S += (2K - M)^2
                    if S > sfull
                        hit = true; rstop = r
                        break
                    end
                end
                fail[c] += !hit
                T = rstop * M * τ
                t1[c] += T; t2[c] += T^2
            end
        end
        log(@sprintf("e2e ours: trials %d–%d (%d pulses) in %.1f s, worst fn so far %.4f", first(tr), last(tr), length(ss.times), time() - tc, maximum(fail) / last(tr)))
    end
    fp = count(1:trials) do t
        S = 0
        for r in 1:R
            K = count(k -> u01(seed, t, k, 0) < 0.5, (r - 1) * M + 1:r * M)
            S += (2K - M)^2
        end
        S > sfull
    end
    m = t1 ./ trials
    return (fn = fail ./ trials, Tmean = m, Tvar = max.(t2 ./ trials .- m .^ 2, 0.0), fp = fp / trials)
end

"""
    design_reference(p, y, τ, M, R; nb = 10)

The design values the end-to-end run is compared with, for every candidate (the rows of y): fn and the expected
stopping time, and their jackknife standard deviations from `nb` interleaved blocks of the design modulations.
"""
function design_reference(p::Params, y::Array{Float64, 3}, τ::Float64, M::Int, R::Int; nb::Int = 10)
    fn, E, _, _, _ = evaluate_design(p, y, τ, M, R)
    NY = size(y, 3)
    fj = zeros(size(y, 1), nb); Ej = zeros(size(y, 1), nb)
    for b in 1:nb
        fj[:, b], Ej[:, b], _, _, _ = evaluate_design(p, y, τ, M, R; mods = setdiff(1:NY, b:nb:NY))
    end
    jk(x) = sqrt.((nb - 1) / nb .* vec(sum((x .- mean(x; dims = 2)) .^ 2; dims = 2)))
    return (fn = fn, T = E .* M .* τ, σfn = jk(fj), σT = jk(Ej) .* M .* τ)
end

"""
    e2e_z(p, e2e, ref)

z of fn and of the mean stopping time per candidate, (end-to-end − design)/√(σ_e2e² + σ_design²), σ_e2e binomial at
the design fn and the sample standard error of the stopping time; the run passes when |mean z| ≤ 1.5 and
|std z − 1| ≤ 0.5 for both.
"""
function e2e_z(p::Params, e2e, ref)
    tr = p.e2e_trials
    zf = (e2e.fn .- ref.fn) ./ sqrt.(ref.fn .* (1 .- ref.fn) ./ tr .+ ref.σfn .^ 2)
    zT = (e2e.Tmean .- ref.T) ./ sqrt.(e2e.Tvar ./ tr .+ ref.σT .^ 2)
    ok(z) = abs(mean(z)) <= 1.5 && abs(std(z) - 1) <= 0.5
    return (zfn = zf, zT = zT, pass = ok(zf) && ok(zT))
end
