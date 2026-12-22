@testset "1. dynamics vs Vern9" begin
    g = gridstep(P0)
    τ = 1000g

    ok = true
    for (εD, j, k0) in ((3.0, 2, 7), (25.0, 4, 31), (25.0, 6, 123))
        p = Params(P0; ε = εD * Δ(P0))
        @assert p.ε * p.tπ < 1e-2 && 2p.ε / ω(p, 1) <= 0.1      # the dynamics bounds of `check`
        PQ = pq_table(build_pulse_table(p))
        ss = compile_set(p, [(modulation(p, (:test, 1)), k0:k0)], τ)
        n = design_ns(p)[2]
        y = run_dynamics(p, ss, [k0 * τ], 1, PQ, τ; ns = [n], backend, ArrayType)
        yv = ss.sign[1] * vern9_y(p, pulses(ss, 1), n, mod(ω(p, n) * k0 * τ, 2π) + φgrid(p)[j], τ)
        d = abs(y[j, 1, 1] - yv)
        @printf("  test 1: ε/Δ = %g, φ = %.3f, %d pulses, y = %.12f, |kernel − Vern9| = %.2e\n", εD, φgrid(p)[j], length(pulses(ss, 1)), yv, d)
        ok &= d < 1e-9 + length(pulses(ss, 1)) * 2 * (p.ε * p.tπ)^4 / 24
    end
    @test ok
end

@testset "2. kernel vs CPU reference" begin
    p = P0
    PQ = pq_table(build_pulse_table(p))
    τ = round(140e-6 / gridstep(p)) * gridstep(p)
    nwin, ntr = 8, 40
    jobs = [(modulation(p, (:test2, i)), 0:nwin - 1) for i in 1:ntr]
    ss = compile_set(p, jobs, τ)
    tstart = [(k - 1) * τ for k in 1:nwin]
    ns = design_ns(p)
    t = @elapsed y = run_dynamics(p, ss, tstart, ntr, PQ, τ; ns, backend, ArrayType)
    d = 0.0
    for tl in 1:ntr, k in 1:nwin, (i, n) in enumerate(ns), (j, φ) in enumerate(φgrid(p))
        s = k + nwin * (tl - 1)
        yr = window_y(p, PQ, pulses(ss, s), ss.sign[s], n, mod(ω(p, n) * tstart[k], 2π) + φ, τ)
        d = max(d, abs(y[j + p.Nφ * (i - 1), k, tl] - yr))
    end
    @printf("  test 2 (%s): %d windows × %d candidates, %d pulses, max |kernel − reference| = %.2e (kernel %.2f s)\n",
            GPU ? "GPU" : "CPU", nwin * ntr, length(ns) * p.Nφ, length(ss.times), d, t)
    @test d <= 1e-12
end
