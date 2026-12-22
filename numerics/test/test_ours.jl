@testset "design of ours" begin
    p = P0
    τ = round(140e-6 / gridstep(p)) * gridstep(p)
    M, R = 12, 4
    PQ = pq_table(build_pulse_table(p))
    y = design_samples(p, PQ, τ, 0:M * R - 1; backend, ArrayType)
    fn, E, E2, Sstar, fp = evaluate_design(p, y, τ, M, R)

    @testset "4. curtailed recursion vs Monte Carlo" begin
        sfull, _ = h0_thresholds(M, R, p.δ)
        P = (1 .+ decay(p, τ) .* y) ./ 2
        rng = Xoshiro(4)
        ntr = 200_000
        zmax = 0.0
        for c in (argmax(E), argmin(E), argmax(fn))
            stops = zeros(Int, R + 1)                       # stops[r] at modulation r, stops[R + 1] never (fn)
            for _ in 1:ntr
                S = 0; r = 1
                while r <= R
                    i = rand(rng, 1:p.NY)
                    K = count(k -> rand(rng) < P[c, k, i], (r - 1) * M + 1:r * M)
                    S += (2K - M)^2
                    S > sfull[R] && break
                    r += 1
                end
                stops[r] += 1
            end

            qs = [term_pmf(k_pmf(view(P, c, :, :), (r - 1) * M + 1:r * M), M) for r in 1:R]
            alive = [curtailed(qs[1:r], r, sfull[R], M)[1] for r in 1:R]
            pr = [1 - alive[1]; [alive[r - 1] - alive[r] for r in 2:R]; alive[R]]
            z = (stops ./ ntr .- pr) ./ sqrt.(pr .* (1 .- pr) ./ ntr)
            Emc = sum(min.(1:R + 1, R) .* stops) / ntr
            E2mc = sum(min.(1:R + 1, R) .^ 2 .* stops) / ntr
            @printf("  test 4: candidate %2d: fn %.4f (MC %.4f), E %.4f (MC %.4f), E² %.4f (MC %.4f), stop distribution max |z| = %.2f\n",
                    c, fn[c], stops[end] / ntr, E[c], Emc, E2[c], E2mc, maximum(abs.(z)))
            @test pr[end] ≈ fn[c] rtol = 1e-12
            @test sum(min.(1:R + 1, R) .* pr) ≈ E[c] rtol = 1e-12
            @test sum(min.(1:R + 1, R) .^ 2 .* pr) ≈ E2[c] rtol = 1e-12
            zmax = max(zmax, maximum(abs.(z)))
        end
        @test zmax < 4
    end

    @testset "5. φ dependence" begin
        p24 = Params(p; Nφ = 24)
        y24 = design_samples(p24, PQ, τ, 0:M * R - 1; backend, ArrayType)
        fn24, E24, _, _, _ = evaluate_design(p24, y24, τ, M, R)
        sub = [j + 24 * (i - 1) for i in eachindex(design_ns(p)) for j in 1:4:24]   # φ = 0, π/6, … are φ_j, j = 1, 5, …
        @test fn24[sub] ≈ fn && E24[sub] ≈ E
        for (i, n) in enumerate(design_ns(p))
            rows = 24 * (i - 1) + 1:24i
            @printf("  test 5: n = %3d: fn over 24 φ %.4f–%.4f (6-point max %.4f), E %.4f–%.4f (6-point max %.4f)\n",
                    n, minimum(fn24[rows]), maximum(fn24[rows]), maximum(fn[6(i - 1) + 1:6i]),
                    minimum(E24[rows]), maximum(E24[rows]), maximum(E[6(i - 1) + 1:6i]))
        end
        @printf("  test 5: worst over 24 φ: fn %.4f, E %.4f; over the 6-point grid: fn %.4f, E %.4f\n", maximum(fn24), maximum(E24), maximum(fn), maximum(E))
    end

    @testset "6. single point vs scan" begin

        yK = design_samples(p, PQ, τ, 0:4M * R - 1; backend, ArrayType)
        sc = scan_tau(p, yK, τ, 2M)
        y1 = design_samples(p, PQ, τ, 0:sc.M * sc.R - 1; backend, ArrayType, maxpulses = 2_000_000)
        fn1, E1, _, S1, _ = evaluate_design(p, y1, τ, sc.M, sc.R)
        @printf("  test 6: scan optimum M = %d, R = %d, T = %.6f ms; single point T = %.6f ms, max fn %.6f (scan %.6f)\n",
                sc.M, sc.R, sc.Tbest * 1e3, maximum(E1) * sc.M * τ * 1e3, maximum(fn1), maximum(sc.fn))
        @test y1 == yK[:, 1:sc.M * sc.R, :]
        @test maximum(E1) * sc.M * τ == sc.Tbest
        @test fn1 == sc.fn && S1 == sc.Sstar

        npm = length(compile_set(p, [(modulation(p, (:design, 1)), 0:4M * R - 1)], τ).times)
        yb = design_samples(p, PQ, τ, 0:4M * R - 1; backend, ArrayType, maxpulses = npm ÷ 3)
        @printf("  test 6: %d pulses per modulation, maxpulses %d: blocks of windows reproduce the samples\n", npm, npm ÷ 3)
        @test yb == yK
    end
end
