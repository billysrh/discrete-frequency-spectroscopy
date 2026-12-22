"""
    pq_table(tab)

Real-form coefficients `PQ[:, m + 1, n]`, m = 0 … Mharm: u11(θ) = PQ[1, 1, n] + Σ_{m ≥ 1} PQ[1, m+1, n] cos mθ +
PQ[2, m+1, n] sin mθ, rows 3 and 4 the same for u21.
"""
function pq_table(tab::PulseTable)
    Mh = tab.Mharm
    C = tab.C
    PQ = zeros(ComplexF64, 4, Mh + 1, size(C, 3))
    for n in axes(C, 3)
        PQ[1, 1, n] = C[1, Mh + 1, n]
        PQ[3, 1, n] = C[2, Mh + 1, n]
        for m in 1:Mh
            PQ[1, m + 1, n] = C[1, Mh + 1 + m, n] + C[1, Mh + 1 - m, n]
            PQ[2, m + 1, n] = im * (C[1, Mh + 1 + m, n] - C[1, Mh + 1 - m, n])
            PQ[3, m + 1, n] = C[2, Mh + 1 + m, n] + C[2, Mh + 1 - m, n]
            PQ[4, m + 1, n] = im * (C[2, Mh + 1 + m, n] - C[2, Mh + 1 - m, n])
        end
    end
    return PQ
end

@inline function sincos_small(Φ::Float64)
    Φ2 = Φ * Φ
    s = Φ * (1 - Φ2 * (1 / 6) * (1 - Φ2 * (1 / 20) * (1 - Φ2 * (1 / 42) * (1 - Φ2 * (1 / 72)))))
    c = 1 - Φ2 * (1 / 2) * (1 - Φ2 * (1 / 12) * (1 - Φ2 * (1 / 30) * (1 - Φ2 * (1 / 56) * (1 - Φ2 * (1 / 90)))))
    return s, c
end

@inline function free_step(a, b, s1, s2, εoverω)
    sΦ, cΦ = sincos_small(εoverω * (s2 - s1))
    e = complex(cΦ, -sΦ)
    return a * e, b * conj(e)
end

@generated function pulse_step(a, b, cθ, sθ, P::NTuple{4, NTuple{L, ComplexF64}}) where L
    body = quote
        u11 = P[1][1]
        u21 = P[3][1]
        cm1 = 1.0; sm1 = 0.0
        cm = cθ; sm = sθ
    end
    for m in 1:L - 1
        push!(body.args, quote
            u11 += P[1][$m + 1] * cm + P[2][$m + 1] * sm
            u21 += P[3][$m + 1] * cm + P[4][$m + 1] * sm
            cn = 2 * cθ * cm - cm1
            sn = 2 * cθ * sm - sm1
            cm1 = cm; sm1 = sm; cm = cn; sm = sn
        end)
    end
    push!(body.args, :(return u11 * a - conj(u21) * b, u21 * a + conj(u11) * b))
    pushfirst!(body.args, Expr(:meta, :inline))
    return body
end

@generated function pq_registers(PQ, n, ::Val{L}) where L
    ex = Expr(:tuple)
    for i in 1:4
        push!(ex.args, Expr(:tuple, (:(@inbounds PQ[$i, $m, n]) for m in 1:L)...))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

@generated function pulse_all(st::NTuple{G, Tuple{ComplexF64, ComplexF64, Float64}}, sc::NTuple{G, Tuple{Float64, Float64}},
                              sα, cα, stπ, ctπ, εoverω, P) where G
    ex = Expr(:tuple)
    for j in 1:G
        push!(ex.args, quote
            let (a, b, sprev) = st[$j], (sψ, cψ) = sc[$j]
                sloc = sα * cψ + cα * sψ
                cloc = cα * cψ - sα * sψ
                a, b = free_step(a, b, sprev, sloc, εoverω)
                a, b = pulse_step(a, b, cloc, sloc, P)
                (a, b, sloc * ctπ + cloc * stπ)
            end
        end)
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

@generated function sincos_all(base, φs, j0, ::Val{G}) where G
    ex = Expr(:tuple, (:(@inbounds sincos(base + φs[j0 + $j])) for j in 1:G)...)
    return Expr(:block, Expr(:meta, :inline), ex)
end

@generated function initial_all(sc::NTuple{G, Tuple{Float64, Float64}}) where G
    ex = Expr(:tuple, (:((complex(1 / sqrt(2.0), 0.0), complex(1 / sqrt(2.0), 0.0), sc[$j][1])) for j in 1:G)...)
    return Expr(:block, Expr(:meta, :inline), ex)
end

@kernel function dynamics_kernel!(y, @Const(times), @Const(offsets), @Const(sgn), @Const(tstart), @Const(ωs), @Const(φs), @Const(PQ),
                                  ε::Float64, tπ::Float64, τ::Float64, Nsel::Int, Nφ::Int, nwin::Int, ::Val{G}, ::Val{L}) where {G, L}
    idx = @index(Global, Linear)
    ngr = Nφ ÷ G
    i = (idx - 1) % (Nsel * ngr) ÷ ngr + 1
    g = (idx - 1) % ngr + 1
    r = (idx - 1) ÷ (Nsel * ngr)
    k = r % nwin + 1
    tl = r ÷ nwin + 1
    @inbounds begin
        w = ωs[i]
        base = mod(w * tstart[k], 2π)
        j0 = (g - 1) * G
        sc = sincos_all(base, φs, j0, Val(G))
        εoverω = ε / w
        stπ, ctπ = sincos(w * tπ)
        P = pq_registers(PQ, i, Val(L))
        st = initial_all(sc)
        s = k + nwin * (tl - 1)
        for q in offsets[s]:offsets[s + 1] - 1
            sα, cα = sincos(w * (times[q] - tπ / 2))
            st = pulse_all(st, sc, sα, cα, stπ, ctπ, εoverω, P)
        end
        for j in 1:G
            a, b, sprev = st[j]
            a, b = free_step(a, b, sprev, sin(w * τ + base + φs[j0 + j]), εoverω)
            y[j0 + j + Nφ * (i - 1), k, tl] = sgn[s] * 2 * imag(conj(a) * b)
        end
    end
end

"""
    run_dynamics(p, ss, tstart, ntrial, PQ, τ; ns = 1:p.N, backend = CPU(), ArrayType = Array)

y[c, k, tl] = (outcome sign) × ⟨Y⟩ of candidate c = j + Nφ (i − 1), i.e. (ns[i], φ_j), for window k = 1 … nwin of
trial tl, where sequence k + nwin (tl − 1) of `ss` starts at the absolute time tstart[k] (signal phase ω_n tstart[k] + φ).
One thread carries G phases of one frequency, G the largest divisor of Nφ that still leaves 2¹⁶ threads (the choice
depends only on the sizes).
`PQ = pq_table(tab)`.
"""
function run_dynamics(p::Params, ss::SequenceSet, tstart::Vector{Float64}, ntrial::Int, PQ::Array{ComplexF64, 3}, τ::Float64;
                      ns = 1:p.N, backend = CPU(), ArrayType = Array)
    nwin = length(tstart)
    nseq(ss) == nwin * ntrial || error("run_dynamics: $(nseq(ss)) sequences for $nwin windows × $ntrial trials")
    nsel = collect(ns)
    Nsel = length(nsel)
    G = 1
    for d in p.Nφ:-1:1
        if p.Nφ % d == 0 && Nsel * (p.Nφ ÷ d) * nwin * ntrial >= 65536
            G = d
            break
        end
    end
    y = KernelAbstractions.zeros(backend, Float64, Nsel * p.Nφ, nwin, ntrial)
    args = (ArrayType(ss.times), ArrayType(ss.offsets), ArrayType(ss.sign), ArrayType(tstart), ArrayType(ωvec(p)[nsel]),
            ArrayType(φgrid(p)), ArrayType(PQ[:, :, nsel]))
    dynamics_kernel!(backend, 256)(y, args..., p.ε, p.tπ, τ, Nsel, p.Nφ, nwin, Val(G), Val(size(PQ, 2));
                                   ndrange = Nsel * (p.Nφ ÷ G) * nwin * ntrial)
    KernelAbstractions.synchronize(backend)
    return Array(y)
end

"""
    window_y(p, PQ, pulses, sgn, n, ψ, τ)

CPU reference of one trajectory: frequency n, signal phase ψ at the window start, the same arithmetic as the kernel.
"""
function window_y(p::Params, PQ::Array{ComplexF64, 3}, pulses::AbstractVector{Float64}, sgn::Integer, n::Integer, ψ::Float64, τ::Float64)
    w = ω(p, n)
    sψ, cψ = sincos(ψ)
    εoverω = p.ε / w
    stπ, ctπ = sincos(w * p.tπ)
    P = pq_registers(PQ, n, Val(size(PQ, 2)))
    a = b = complex(1 / sqrt(2.0), 0.0)
    sprev = sψ
    for pc in pulses
        sα, cα = sincos(w * (pc - p.tπ / 2))
        sloc = sα * cψ + cα * sψ
        cloc = cα * cψ - sα * sψ
        a, b = free_step(a, b, sprev, sloc, εoverω)
        a, b = pulse_step(a, b, cloc, sloc, P)
        sprev = sloc * ctπ + cloc * stπ
    end
    a, b = free_step(a, b, sprev, sin(w * τ + ψ), εoverω)
    return sgn * 2 * imag(conj(a) * b)
end

"""
    vern9_y(p, pulses, n, ψ, τ; tol = 1e-13)

Independent reference: the Schrödinger equation over the window by Vern9, the drive (Ω/2) X on inside every pulse
[pc − tπ/2, pc + tπ/2]; returns ⟨Y⟩ (without the outcome sign).
"""
function vern9_y(p::Params, pulses::AbstractVector{Float64}, n::Integer, ψ::Real, τ::Real; tol = 1e-13)
    e, w, Ωh = p.ε, ω(p, n), Ω(p) / 2
    edges = sort(vcat(pulses .- p.tπ / 2, pulses .+ p.tπ / 2))
    function rhs!(du, u, prm, t)
        f = e * cos(w * t + ψ)
        x = isodd(searchsortedlast(edges, t)) ? Ωh : 0.0
        du[1] = -im * (f * u[1] + x * u[2])
        du[2] = -im * (x * u[1] - f * u[2])
        return nothing
    end
    prob = ODEProblem(rhs!, ComplexF64[1 / sqrt(2), 1 / sqrt(2)], (0.0, float(τ)))
    u = solve(prob, Vern9(); abstol = tol, reltol = tol, save_everystep = false, tstops = edges, d_discontinuities = edges, maxiters = 10^8).u[end]
    return 2 * imag(conj(u[1]) * u[2])
end
