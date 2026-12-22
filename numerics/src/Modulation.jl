"""
    modulation(p, idx)

Coefficients c_n of one random modulation, a pure function of (p.seed, row(p), idx): the phases ϕ_n are
independent and uniform on [0, 2π).
"""
function modulation(p::Params, idx)
    rng = Xoshiro(hash((p.seed, row(p), idx)))
    return cis.(-2π .* rand(rng, p.N))
end

"""
    Sampler(p, B, h)

Y at the B equally spaced times t₀ + j h, j = 0 … B − 1, of a modulation by the chirp z transform (Bluestein): with
a_n = c_n e^{iω_n t₀}, β = Δh and nj = (n² + j² − (j − n)²)/2,
Y_j = Re[e^{iω₀ j h + iβj²/2} Σ_n (a_n e^{iβn²/2}) e^{−iβ(j − n)²/2}], the sum a convolution done by FFTs of length
M ≥ B + N.  Agrees with the direct sum to about 2e-10 at the acceptance point (|Y| ≈ 12).  The plans are made once
(single-threaded FFTW) and executed concurrently on per-thread buffers.
"""
struct Sampler{TP, TPi}
    B::Int
    h::Float64
    M::Int
    pre::Vector{ComplexF64}      # e^{iβn²/2}, n = 1 … N
    Vhat::Vector{ComplexF64}     # FFT of e^{−iβm²/2}, m = −N … B − 2, stored at m mod M
    post::Vector{ComplexF64}     # e^{iω₀ j h + iβj²/2}/M, j = 0 … B − 1 (the 1/M of the unnormalised inverse FFT)
    P::TP
    Pi::TPi
end

function Sampler(p::Params, B::Int, h::Float64)
    N, β = p.N, Δ(p) * h
    M = nextprod([2, 3, 5, 7], B + N)
    P, Pi = FFTW.set_num_threads(1) do
        plan_fft!(zeros(ComplexF64, M)), plan_bfft!(zeros(ComplexF64, M))
    end
    v = zeros(ComplexF64, M)
    for m in -N:B - 2
        v[mod(m, M) + 1] = cis(-rem2pi(β * (m^2 / 2), RoundNearest))
    end
    pre = [cis(rem2pi(β * (n^2 / 2), RoundNearest)) for n in 1:N]
    post = [cis(rem2pi(p.ω0 * (j * h), RoundNearest) + rem2pi(β * (j^2 / 2), RoundNearest)) / M for j in 0:B - 1]
    return Sampler(B, h, M, pre, P * v, post, P, Pi)
end

"Y of the modulation c at the times t₀ + j h of the sampler s; w is a work buffer of length s.M."
function samples!(y::Vector{Float64}, w::Vector{ComplexF64}, s::Sampler, c::Vector{ComplexF64}, ωs::Vector{Float64}, t0::Float64)
    fill!(w, 0)
    for n in eachindex(c)
        w[n] = c[n] * cis(ωs[n] * t0) * s.pre[n]
    end
    s.P * w
    w .*= s.Vhat
    s.Pi * w
    @inbounds for j in 0:s.B - 1
        y[j + 1] = real(s.post[j + 1] * w[mod(j - 1, s.M) + 1])
    end
    return y
end

"""
    compile_window(p, s, c, ωs, k, τ, buf, w)

Pulse centres (relative to the window start) and the outcome sign of window k of the modulation c.
Grid compilation: Y is sampled at the grid points of the window, a π pulse goes midway between
two neighbouring samples of opposite sign.  Every such pulse lies inside the window since g ≥ tπ.  Without end
pulses the toggling function is s₀ sgn Y with s₀ = sgn Y(kτ), so the measured ⟨Y⟩ is (−1)^{#pulses} s₀ sin θ and
the outcome is multiplied by the sign of Y at the last grid point, (−1)^{#pulses} s₀.
"""
function compile_window(p::Params, s::Sampler, c::Vector{ComplexF64}, ωs::Vector{Float64}, k::Int, τ::Float64, buf::Vector{Float64},
                        w::Vector{ComplexF64})
    samples!(buf, w, s, c, ωs, k * τ)
    ts = Float64[]
    for j in 1:s.B - 1
        (buf[j] < 0) != (buf[j + 1] < 0) && push!(ts, (j - 0.5) * s.h)
    end
    sgn = (buf[s.B] < 0) ? Int8(-1) : Int8(1)
    return ts, sgn
end

"""
Flat storage of pulse sequences for the dynamics kernel: sequence s has the pulse centres
`times[offsets[s] : offsets[s + 1] − 1]` and the outcome sign `sign[s]`.
"""
struct SequenceSet
    times::Vector{Float64}
    offsets::Vector{Int32}
    sign::Vector{Int8}
end
nseq(ss::SequenceSet) = length(ss.sign)
pulses(ss::SequenceSet, s) = view(ss.times, ss.offsets[s]:ss.offsets[s + 1] - 1)

"""
    compile_set(p, jobs, τ)

One SequenceSet of the windows of every job (c, ks), modulation c on its windows ks, in the order of the jobs and
of the windows within a job.
"""
function compile_set(p::Params, jobs::Vector{Tuple{Vector{ComplexF64}, UnitRange{Int}}}, τ::Float64)
    g = gridstep(p)
    Lw = round(Int, τ / g)
    abs(Lw * g - τ) <= 1e-9 * τ || error("τ = $τ is not a multiple of the grid step $g")
    s = Sampler(p, Lw + 1, g)
    ωs = ωvec(p)
    first_seq = cumsum([1; [length(ks) for (_, ks) in jobs]])
    seqs = Vector{Vector{Float64}}(undef, first_seq[end] - 1)
    sgn = Vector{Int8}(undef, length(seqs))
    Threads.@threads for i in eachindex(jobs)
        c, ks = jobs[i]
        buf = Vector{Float64}(undef, s.B); w = Vector{ComplexF64}(undef, s.M)
        for (j, k) in enumerate(ks)
            seqs[first_seq[i] + j - 1], sgn[first_seq[i] + j - 1] = compile_window(p, s, c, ωs, k, τ, buf, w)
        end
    end
    offsets = Vector{Int32}(undef, length(seqs) + 1)
    offsets[1] = 1
    total = 1 + sum(length, seqs; init = 0)
    total < typemax(Int32) || error("compile_set: $total pulses overflow the Int32 offsets; compile fewer jobs per set")
    for i in eachindex(seqs)
        offsets[i + 1] = offsets[i] + length(seqs[i])
    end
    times = Vector{Float64}(undef, total - 1)
    for i in eachindex(seqs)
        times[offsets[i]:offsets[i + 1] - 1] .= seqs[i]
    end
    return SequenceSet(times, offsets, sgn)
end
