Base.@kwdef struct Params
    N::Int = 282                    # number of candidate frequencies
    ω0::Float64 = 2π * 8e6          # lower band edge (must be a multiple of Δ)
    W::Float64 = 2π * 2e6           # band width
    ε::Float64 = 3 * 2π * 2e6 / 282 # signal amplitude, H = ε cos(ω_n t + φ) Z
    tπ::Float64 = 8e-9              # π pulse duration
    τmin::Float64 = 4e-9            # minimum gap between pulses
    T2::Float64 = 0.54e-3           # coherence time
    δ::Float64 = 0.1                # target failure rate (fp and fn)
    Nφ::Int = 6                     # design signal phases φ_j = π (j − 1)/Nφ
    NY::Int = 1000                  # design modulations per τ
    conv_trials::Int = 10_000       # Monte Carlo trials of the conventional design
    e2e_trials::Int = 1000          # end-to-end trials
    seed::UInt64 = 0x5eed_0000_0000_0002
    Mharm::Int = 3                  # harmonics of the pulse propagator table
    Lpulse::Int = 16                # local phases sampled to build the table
end

Params(p::Params; kw...) = Params(; (k => get(kw, k, getfield(p, k)) for k in fieldnames(Params))...)

Δ(p::Params) = p.W / p.N
ω(p::Params, n::Integer) = p.ω0 + n * Δ(p)
ωvec(p::Params) = [ω(p, n) for n in 1:p.N]
Ω(p::Params) = π / p.tπ
gridstep(p::Params) = p.tπ + p.τmin                 # grid spacing
period(p::Params) = 2π / Δ(p)
decay(p::Params, τ::Real) = exp(-τ / p.T2)
φgrid(p::Params) = [π * (j - 1) / p.Nφ for j in 1:p.Nφ]

"Design frequencies n = 1, N/4, N/2, 3N/4, N."
design_ns(p::Params) = sort(unique([1, cld(p.N, 4), cld(p.N, 2), cld(3p.N, 4), p.N]))

"The row of a parameter point (band and N): every τ and ε of a row shares the modulation seeds."
row(p::Params) = (p.N, p.ω0, p.W)

"""
    check(p; io = stdout)

Print the start-up checks  and throw if one fails.
"""
function check(p::Params; io = stdout)
    e, D = p.ε, Δ(p)
    q = p.ω0 / D

    tests = [("(tπ + τmin) ω_N / 2π", gridstep(p) * ω(p, p.N) / 2π, "(printed only)", true),
             ("T₂ Δ", p.T2 * D, "≥ 10", p.T2 * D >= 10),
             ("ε tπ", e * p.tπ, "< 1e-2", e * p.tπ < 1e-2),
             ("2ε / ω₁", 2e / ω(p, 1), "≤ 0.7", 2e / ω(p, 1) <= 0.7),
             ("ω₀ / Δ", q, "an integer", abs(q - round(q)) <= 1e-9 * max(q, 1.0))]
    @printf(io, "checks: N = %d, band %.4g–%.4g MHz, ε/Δ = %.3g, T₂ = %.3g ms, tπ = %.3g ns, τmin = %.3g ns\n",
            p.N, p.ω0 / 2π / 1e6, (p.ω0 + p.W) / 2π / 1e6, e / D, p.T2 * 1e3, p.tπ * 1e9, p.τmin * 1e9)
    for (name, v, req, ok) in tests
        @printf(io, "  %-30s %-12.4g %-20s %s\n", name, v, req, ok ? "ok" : "FAIL")
    end
    all(last, tests) || error("parameter checks failed")
    return true
end
