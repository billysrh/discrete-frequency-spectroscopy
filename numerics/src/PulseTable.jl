"""
Fourier coefficients `C[:, m + Mharm + 1, n]` of the pulse propagator of frequency n,
U_n(ψ) = Σ_{|m| ≤ Mharm} C_{n,m} e^{imψ}.
"""
struct PulseTable
    C::Array{ComplexF64, 3}     # (4, 2 Mharm + 1, N)
    Mharm::Int
end

function pulse_rhs!(du, u, prm, t)
    Ωh, e, w, ψ = prm
    f = e * cos(w * t + ψ)
    @inbounds begin
        du[1] = -im * (f * u[1] + Ωh * u[2])
        du[2] = -im * (Ωh * u[1] - f * u[2])
        du[3] = -im * (f * u[3] + Ωh * u[4])
        du[4] = -im * (Ωh * u[3] - f * u[4])
    end
    return nothing
end

"Pulse propagator of frequency n at local phase ψ by Vern9, as a 2×2 matrix."
function pulse_propagator(p::Params, n::Integer, ψ::Real; tol = 1e-14)
    prob = ODEProblem(pulse_rhs!, ComplexF64[1, 0, 0, 1], (0.0, p.tπ), (Ω(p) / 2, p.ε, ω(p, n), float(ψ)))
    u = solve(prob, Vern9(); abstol = tol, reltol = tol, save_everystep = false, maxiters = 10^7).u[end]
    return [u[1] u[3]; u[2] u[4]]
end

"The table of every frequency from `p.Lpulse` equally spaced local phases."
function build_pulse_table(p::Params)
    L, Mh = p.Lpulse, p.Mharm
    C = zeros(ComplexF64, 4, 2Mh + 1, p.N)
    Threads.@threads for n in 1:p.N
        U = [pulse_propagator(p, n, 2π * (l - 1) / L) for l in 1:L]
        for m in -Mh:Mh
            C[:, m + Mh + 1, n] .= vec(sum(U[l] .* cis(-2π * m * (l - 1) / L) for l in 1:L)) ./ L
        end
    end
    return PulseTable(C, Mh)
end

"Pulse propagator of frequency n at local phase ψ from the table."
evaluate(tab::PulseTable, n::Integer, ψ::Real) =
    reshape(sum(tab.C[:, m + tab.Mharm + 1, n] .* cis(m * ψ) for m in -tab.Mharm:tab.Mharm), 2, 2)
