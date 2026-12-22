@testset "3. grid compilation" begin

    g = 12e-9
    ω1 = 2π / (8g)
    p1 = Params(N = 1, ω0 = ω1 / 2, W = ω1 / 2, tπ = 1e-11, τmin = g - 1e-11, ε = 1e6)
    c = [cis(-π / 8)]
    ss = compile_set(p1, [(c, 0:3)], 4g)

    @test [collect(pulses(ss, s)) for s in 1:4] ≈ [[2.5g], [2.5g], [2.5g], [2.5g]]
    @test ss.sign == Int8[-1, 1, -1, 1]

    tab = build_pulse_table(p1)
    PQ = pq_table(tab)
    for (s, φ) in zip(1:4, (0.3, 1.1, 2.0, 2.9))
        k = s - 1
        t0, t1 = k * 4g, (k + 1) * 4g
        Y(t) = real(c[1] * cis(ω1 * t))
        edges = [t0; t0 .+ collect(pulses(ss, s)); t1]
        θ = 0.0
        for q in 1:length(edges) - 1
            h = sign(Y((edges[q] + edges[q + 1]) / 2))
            θ += 2 * p1.ε * h * (sin(ω1 * edges[q + 1] + φ) - sin(ω1 * edges[q] + φ)) / ω1
        end
        y = window_y(p1, PQ, pulses(ss, s), ss.sign[s], 1, mod(ω1 * t0, 2π) + φ, 4g)
        @test abs(y - sin(θ)) < 1e-6 * abs(θ)
    end

    p = P0
    g = gridstep(p)
    τ = 1000g
    ωs = ωvec(p)
    nbad = 0; nodd = 0; nneg = 0; minsp = Inf
    for i in 1:4
        cm = modulation(p, (:test, i))
        ks = 20i:20i + 4
        ss = compile_set(p, [(cm, ks)], τ)
        for (j, k) in enumerate(ks)
            Yd = [sum(real(cm[n] * cis(ωs[n] * (k * τ + q * g))) for n in 1:p.N) for q in 0:1000]
            expect = [(q - 0.5) * g for q in 1:1000 if (Yd[q] < 0) != (Yd[q + 1] < 0)]
            pl = collect(pulses(ss, j))
            nbad += length(pl) != length(expect) || maximum(abs.(pl .- expect); init = 0.0) > 1e-15
            minsp = min(minsp, minimum(diff(pl); init = Inf))
            nbad += ss.sign[j] != (Yd[end] < 0 ? -1 : 1)
            nodd += isodd(length(pl)); nneg += Yd[1] < 0
        end
    end
    @printf("  test 3: 20 windows of %d grid steps, %d with an odd pulse count, %d starting at Y < 0; min spacing %.4g ns\n", 1000, nodd, nneg, minsp * 1e9)
    @test nbad == 0
    @test minsp >= g * (1 - 1e-12)
end
