"""
    design_samples(p, PQ, τ, ks; ns = design_ns(p), backend, ArrayType, maxpulses = 2×10⁸)

y[c, k, i] of the candidates c = j + Nφ (l − 1), (ns[l], φ_j), for the windows `ks` (window k = [kτ, (k + 1)τ]) of the design modulations
i = 1 … NY (seeded by (seed, row, i), independent of τ and ε: common random numbers).  The
modulations are compiled and propagated in chunks of at most about `maxpulses` pulses; the chunking does not change
the values.  Round r of a test with M rounds per modulation uses the windows (r − 1)M … rM − 1 (the true position).
"""
function design_samples(p::Params, PQ::Array{ComplexF64, 3}, τ::Float64, ks::UnitRange{Int}; ns = design_ns(p),
                        backend = CPU(), ArrayType = Array, maxpulses::Int = 200_000_000)
    y = zeros(length(ns) * p.Nφ, length(ks), p.NY)
    tstart = collect(ks .* τ)
    nsub = min(length(ks), 256)   # pulses per modulation estimated from its first windows (all of them can overflow Int32)
    npm = cld(length(compile_set(p, [(modulation(p, (:design, 1)), ks[1:nsub])], τ).times) * length(ks), nsub)

    nb = cld(ceil(Int, 1.2 * npm), maxpulses)
    nk = cld(length(ks), nb)
    chunk = clamp(fld(maxpulses, ceil(Int, 1.2 * npm / nb) + 1), 1, p.NY)
    for j0 in 1:nk:length(ks)
        j1 = min(j0 + nk - 1, length(ks))
        for i0 in 1:chunk:p.NY
            i1 = min(i0 + chunk - 1, p.NY)
            ss = compile_set(p, [(modulation(p, (:design, i)), ks[j0:j1]) for i in i0:i1], τ)
            y[:, j0:j1, i0:i1] .= run_dynamics(p, ss, tstart[j0:j1], i1 - i0 + 1, PQ, τ; ns, backend, ArrayType)
        end
    end
    return y
end

"""
    term_lattice(M)

(g, v₀) with (2K − M)² = g v + v₀ for an integer v ≥ 0: (4, 0) for even M, (8, 1) for odd M (an odd square is 1 mod 8).
"""
term_lattice(M::Int) = iseven(M) ? (4, 0) : (8, 1)

"The single-term distribution as (v, probability) pairs on the lattice of `term_lattice`, from the pmf of K."
function term_pmf(kp::Vector{Float64}, M::Int)
    gl, v0 = term_lattice(M)

    out = Tuple{Int, Float64}[]
    for k in M ÷ 2:-1:0
        q = 2k == M ? kp[k + 1] : kp[k + 1] + kp[M - k + 1]
        q > 0 && push!(out, (((M - 2k)^2 - v0) ÷ gl, q))
    end
    return out
end

"""
    k_pmf(P, ks)
    k_pmf(y, a, c, ks; mods)

The distribution of K = Σ_{k ∈ ks} Bernoulli(P[k, i]) averaged over the modulations i (Poisson binomial recursion).  The
second form takes P[k, i] = (1 + a y[c, k, mods[i]])/2 from the design samples without copying them.
"""
k_pmf(P::AbstractMatrix{Float64}, ks::UnitRange{Int}) = k_pmf((k, i) -> P[k, i], size(P, 2), ks)
k_pmf(y::Array{Float64, 3}, a::Float64, c::Int, ks::UnitRange{Int}; mods = axes(y, 3)) =
    k_pmf((k, i) -> (1 + a * y[c, k, mods[i]]) / 2, length(mods), ks)

function k_pmf(prob::F, nmod::Int, ks::UnitRange{Int}) where {F <: Function}
    M = length(ks)
    acc = zeros(M + 1)
    f = zeros(M + 1)
    @inbounds for i in 1:nmod
        fill!(f, 0.0)
        f[1] = 1.0
        for (m, k) in enumerate(ks)
            pk = prob(k, i)
            qk = 1 - pk
            for j in m:-1:1
                f[j + 1] = qk * f[j + 1] + pk * f[j]
            end
            f[1] *= qk
        end
        acc .+= f
        GC.safepoint()   # the loop above allocates nothing: without this a GC requested by another thread waits for the whole call
    end
    return acc ./ nmod
end

"""
    h0_thresholds(M, Rmax, δ)

For R = 1 … Rmax the threshold S*_R in units of (2K − M)², the smallest lattice point with Pr[S_R > S*_R | H₀] ≤ δ
(S* = S*_R / M²), and that probability; the R-fold sum of Binomial(M, 1/2) terms by direct convolution.  The values of R
do not depend on Rmax, so they are cached per (M, δ) and shared by every τ; the convolution alternates between two
buffers instead of allocating one per R (the allocations of large M made the threads of scan_tau wait for the GC).
The two buffers take 16 Rmax M²/4 bytes (5.8 GB at M = 14436, K = 10⁵), and the threads of scan_tau reach the slow H₀
tasks of many M at once (0.06 ms N = 100: 129 GB, OOM), so the buffers in use are capped at ENV["PV2_H0_GB"] (default 40)
GB: a call waits until its buffers fit, or until no other call holds any, and is freed by a GC before the next one starts.
The order of the calls changes nothing in the values.
"""
const H0CACHE = Dict{Tuple{Int, Float64}, Tuple{Vector{Int}, Vector{Float64}}}()
const H0LOCK = ReentrantLock()
const H0MEM = Threads.Condition()
const H0USED = Ref(0)
function h0_thresholds(M::Int, Rmax::Int, δ::Float64)
    c = lock(() -> get(H0CACHE, (M, δ), nothing), H0LOCK)
    c !== nothing && length(c[1]) >= Rmax && return c[1][1:Rmax], c[2][1:Rmax]
    gl, v0 = term_lattice(M)
    need = 16 * (1 + Rmax * ((M^2 - v0) ÷ gl))
    budget = round(Int, parse(Float64, get(ENV, "PV2_H0_GB", "40")) * 2^30)
    lock(H0MEM) do
        while H0USED[] > 0 && H0USED[] + need > budget
            wait(H0MEM)
        end
        H0USED[] += need
    end
    local sfull, fp
    try
        sfull, fp = h0_thresholds_direct(M, Rmax, δ)
    finally
        need > 2^30 && GC.gc()           # the buffers of this call, before another call takes their place
        lock(H0MEM) do
            H0USED[] -= need
            notify(H0MEM)
        end
    end
    lock(H0LOCK) do
        c = get(H0CACHE, (M, δ), nothing)
        (c === nothing || length(c[1]) < Rmax) && (H0CACHE[(M, δ)] = (copy(sfull), copy(fp)))
    end
    return sfull, fp
end

function h0_thresholds_direct(M::Int, Rmax::Int, δ::Float64)
    gl, v0 = term_lattice(M)
    q0 = term_pmf([binomial(big(M), k) / big(2)^M for k in 0:M] .|> Float64, M)
    w = (M^2 - v0) ÷ gl
    dist = zeros(1 + Rmax * w); new = zeros(1 + Rmax * w)
    dist[1] = 1.0
    n = 1                                    # dist[1:n] is the distribution of S_{R−1}
    sfull = zeros(Int, Rmax)
    fp = zeros(Rmax)
    for R in 1:Rmax
        fill!(view(new, 1:n + w), 0.0)
        @inbounds for s in 1:n
            f = dist[s]
            for (v, q) in q0
                new[s + v] += f * q
            end
            GC.safepoint()               # nothing is allocated here either (as in k_pmf)
        end
        dist, new = new, dist
        n += w
        tail = 0.0
        s = n                                # lattice index s − 1
        while s > 1 && tail + dist[s] <= δ
            tail += dist[s]
            s -= 1
        end
        sfull[R] = gl * (s - 1) + R * v0
        fp[R] = tail
    end
    return sfull, fp
end

"""
    curtailed(qs, R, sfull, M)

The curtailed test with threshold `sfull` (units of (2K − M)²) and the single-term distributions qs[r] of the
rounds r = 1 … R: the partial sum S_r is computed after each modulation and the test stops at the first r with
S_r > sfull.  Returns (fn, E[number of modulations], E[(number of modulations)²]): fn = Pr[S_R ≤ sfull], the
mass that never stops, which runs all R modulations.
"""
function curtailed(qs::Vector{Vector{Tuple{Int, Float64}}}, R::Int, sfull::Int, M::Int)
    gl, v0 = term_lattice(M)
    F = [1.0]
    E = E2 = 0.0
    for r in 1:R
        t = fld(sfull - r * v0, gl)          # S_r = gl s + r v₀ > sfull ⟺ s > t
        new = zeros(max(t + 1, 0))
        stop = 0.0
        for (s, f) in enumerate(F)
            for (v, q) in qs[r]
                j = s + v
                if j <= t + 1
                    new[j] += f * q
                else
                    stop += f * q
                end
            end
            GC.safepoint()
        end
        E += r * stop
        E2 += r^2 * stop
        F = new
    end
    fn = sum(F)
    return fn, E + R * fn, E2 + R^2 * fn
end

"""
Result of the scan at one τ: T[i, j] the design time at (Ms[i], Rs[j]) (∞ where some candidate has fn > δ or R > K ÷ M),
and the optimum.  The design time is the worst candidate's expected stopping time E M τ.
"""
struct TauScan
    τ::Float64
    K::Int                           # windows per design modulation
    Ms::Vector{Int}
    Rs::Vector{Int}
    T::Matrix{Float64}
    M::Int                           # optimum (0 = nothing passes)
    R::Int
    Tbest::Float64
    Sstar::Float64
    fp::Float64
    fn::Vector{Float64}              # per design candidate at the optimum
    E::Vector{Float64}               # expected number of modulations per design candidate at the optimum
    E2::Vector{Float64}              # its second moment
end

"The standard deviation of the stopping time of the candidate with the largest expected stopping time."
function Tstd(sc::TauScan)
    c = argmax(sc.E)
    return sc.M * sc.τ * sqrt(max(sc.E2[c] - sc.E[c]^2, 0.0))
end

"""
    evaluate_design(p, y, τ, M, R; mods = all)

fn, E and E² of the number of modulations of every candidate (row of y), S* and fp at one (M, R) from the design
samples y of the modulations `mods`.
"""
function evaluate_design(p::Params, y::Array{Float64, 3}, τ::Float64, M::Int, R::Int; mods = axes(y, 3))
    a = decay(p, τ)
    sfull, fp = h0_thresholds(M, R, p.δ)
    nc = size(y, 1)
    fn = zeros(nc); E = zeros(nc); E2 = zeros(nc)
    Threads.@threads for c in 1:nc
        qs = [term_pmf(k_pmf(y, a, c, (r - 1) * M + 1:r * M; mods), M) for r in 1:R]
        fn[c], E[c], E2[c] = curtailed(qs, R, sfull[R], M)
    end
    return fn, E, E2, sfull[R] / M^2, fp[R]
end

"The M of the scan up to Mmax: every M ≤ 100, above that a geometric grid of ratio 1.1, and Mmax."
mgrid(Mmax::Int) = sort(unique([collect(1:min(Mmax, 100)); [round(Int, 100 * 1.1^k) for k in 1:60 if round(Int, 100 * 1.1^k) < Mmax]; Mmax]))

"The R of the scan up to Rm: every R ≤ 20, above that a geometric grid of ratio 1.05, and Rm."
rgrid(Rm::Int) = sort(unique([collect(1:min(Rm, 20)); [round(Int, 20 * 1.05^k) for k in 1:300 if round(Int, 20 * 1.05^k) < Rm]; Rm]))

"""
    scan_tau(p, y, τ, Mmax)

The design time T(M, R) for M on `mgrid(Mmax)` and R on `rgrid(K ÷ M)` (K = size(y, 2) windows per design modulation), and
the optimum.  When the optimum has M > 100, the M within a factor 1.1 of it are added with the step ⌈M/100⌉.
"""
function scan_tau(p::Params, y::Array{Float64, 3}, τ::Float64, Mmax::Int)
    K = size(y, 2)
    a = decay(p, τ)
    nc = size(y, 1)
    rows = Dict{Int, Vector{Tuple{Int, Float64}}}()
    lk = ReentrantLock()

    function scan!(Ms)
        Ms = sort(Ms; rev = true)
        nM = length(Ms)
        H = Vector{Vector{Int}}(undef, nM)
        Q = [Vector{Vector{Vector{Tuple{Int, Float64}}}}(undef, nc) for _ in 1:nM]
        left = [Threads.Atomic{Int}(nc + 1) for _ in 1:nM]
        Threads.@threads :greedy for t in 1:nM * (nc + 1)
            local i = (t - 1) ÷ (nc + 1) + 1
            local c = (t - 1) % (nc + 1)
            local M = Ms[i]
            local Rm = K ÷ M
            if c == 0
                H[i] = h0_thresholds(M, Rm, p.δ)[1]
            else
                Q[i][c] = [term_pmf(k_pmf(y, a, c, (r - 1) * M + 1:r * M), M) for r in 1:Rm]
            end
            if Threads.atomic_sub!(left[i], 1) == 1
                local qs, sfull = Q[i], H[i]
                local row = Tuple{Int, Float64}[]
                for R in rgrid(Rm)
                    local worstE = 0.0
                    local pass = true
                    for cc in 1:nc
                        local fn, E = curtailed(qs[cc], R, sfull[R], M)
                        fn > p.δ && (pass = false; break)
                        worstE = max(worstE, E)
                    end
                    push!(row, (R, pass ? worstE * M * τ : Inf))
                end
                lock(() -> (rows[M] = row), lk)
                Q[i] = similar(qs, 0)
            end
        end
    end
    best() = minimum(((T, M, R) for (M, row) in rows for (R, T) in row); init = (Inf, 0, 0))
    scan!(mgrid(Mmax))
    Mb = best()[2]
    if Mb > 100
        d = cld(Mb, 100)
        scan!([M for M in max(1, floor(Int, Mb / 1.1)):d:min(Mmax, ceil(Int, 1.1Mb)) if !haskey(rows, M)])
    end
    Ms = sort(collect(keys(rows)))
    Rs = sort(unique(R for row in values(rows) for (R, _) in row))
    T = fill(Inf, length(Ms), length(Rs))
    for (i, M) in enumerate(Ms), (R, t) in rows[M]
        T[i, searchsortedfirst(Rs, R)] = t
    end
    Tb, Mb, Rb = best()
    isfinite(Tb) || return TauScan(τ, K, Ms, Rs, T, 0, 0, Inf, NaN, NaN, Float64[], Float64[], Float64[])
    fnb, Eb, E2b, Sstar, fp = evaluate_design(p, y, τ, Mb, Rb)
    return TauScan(τ, K, Ms, Rs, T, Mb, Rb, Tb, Sstar, fp, fnb, Eb, E2b)
end

"""
    design_ours(p, τg, Mg, Rg; τextra = [], τlist = nothing, near = false, extend = true, Kcap = 10⁵, samples = true, backend, ArrayType, log, ckpt)

Window selection: a bracket search on log τ (τ a multiple of the grid step) from τg/1.5, τg, 1.5τg,
widened by factors 1.5 while the optimum sits at an end, then refined on both sides of the optimum with the ratios
1.5^{1/2}, 1.5^{1/4}, 1.5^{1/8}.  The windows `τextra` (snapped to the grid) are evaluated as well and compete with the
bracket (whole-period windows).  Every τ propagates K = Mmax Rmax windows of the NY design
modulations, Mmax = 2Mg, Rmax = 2Rg; when the optimum of a τ sits at M = Mmax or R = K ÷ M, that limit is doubled and the
τ rescanned on the extended windows, as long as K ≤ Kcap; a τ whose optimum would need more is marked capped.  Returns (best = TauScan of the optimum, scans = all TauScans by τ, y = the samples of the
optimum, Mmax, Rmax, capped = whether the optimum's τ is capped).  `ckpt` (a path) stores the scans after every τ, bound to
`ckpt_key(p)`.  With `samples = false` the samples of the optimum are not recomputed when they are not in memory
(y = nothing).  With `near = true` only the
two windows of `τextra` around the optimum τ_b of the other windows are evaluated, from M ≤ 2 M_b τ_b/τ and R ≤ 2 R_b,
both extended at their edges.  With `extend = false` the τ are not extended outwards when the
optimum sits at an end.
"""
function design_ours(p::Params, τg::Float64, Mg::Int, Rg::Int; τextra = Float64[], τlist = nothing, near::Bool = false, extend::Bool = true, Kcap::Int = 100_000, samples::Bool = true, backend = CPU(),
                     ArrayType = Array, log = println, ckpt = nothing)
    g = gridstep(p)
    snap(τ) = max(1, round(Int, τ / g)) * g
    PQ = pq_table(build_pulse_table(p))
    Mmax, Rmax = 2Mg, 2Rg
    scans = Dict{Float64, TauScan}()
    capped = Set{Float64}()
    if ckpt !== nothing && isfile(ckpt)
        d = load(ckpt)
        if d["key"] == ckpt_key(p)
            merge!(scans, d["scans"]); Mmax, Rmax = d["Mmax"], d["Rmax"]
            union!(capped, get(d, "capped", Float64[]))
            log("design: resumed $(length(scans)) τ from $ckpt")
        end
    end
    best = Ref{Any}(nothing)                 # (τ, y) of the current optimum, y kept only when small
    function evaluate(τ; Mlim = 0, Rlim = 20, Mext = false)
        τ = snap(τ)

        haskey(scans, τ) && (scans[τ].M > 0 || τ in capped) && return scans[τ]

        own = Mlim > 0
        Mm, Rm = own ? (Mlim, Rlim) : (Mmax, Rmax)
        t0 = time()
        y = design_samples(p, PQ, τ, 0:min(Mm * Rm, Kcap) - 1; backend, ArrayType)
        tdyn = time() - t0
        sc = scan_tau(p, y, τ, Mm)

        while sc.M == 0 || sc.M == Mm || sc.R == sc.K ÷ sc.M
            own && !Mext && (sc.M == 0 || sc.R != sc.K ÷ sc.M) && break
            M2 = (!own || Mext) && (sc.M == 0 || sc.M == Mm) ? 2Mm : Mm
            R2 = sc.M > 0 && sc.R == sc.K ÷ sc.M ? 2Rm : Rm
            if M2 * R2 > Kcap
                push!(capped, τ)
                log(@sprintf("design: τ = %.4g μs, optimum at the edge or none (M = %d, R = %d), not extended: K would exceed %d", τ * 1e6, sc.M, sc.R, Kcap))
                break
            end
            Mm, Rm = M2, R2
            own || ((Mmax, Rmax) = (Mm, Rm))
            log(@sprintf("design: τ = %.4g μs, optimum at the edge or none (M = %d, R = %d), extended to Mmax = %d, Rmax = %d", τ * 1e6, sc.M, sc.R, Mm, Rm))
            t1 = time()
            y = cat(y, design_samples(p, PQ, τ, size(y, 2):Mm * Rm - 1; backend, ArrayType); dims = 2)
            tdyn += time() - t1
            sc = scan_tau(p, y, τ, Mm)
        end
        scans[τ] = sc
        if sc.M > 0 && (best[] === nothing || sc.Tbest < scans[best[][1]].Tbest)
            best[] = (τ, sizeof(y) <= 4 * 2^30 ? y : nothing)
        end
        log(@sprintf("design: τ = %.4g μs (%d windows × %d modulations, dynamics %.1f s, total %.1f s): ", τ * 1e6, sc.K, p.NY, tdyn, time() - t0) *
            (sc.M > 0 ? @sprintf("M = %d, R = %d, T = %.4g ms, max fn = %.4f", sc.M, sc.R, sc.Tbest * 1e3, maximum(sc.fn)) : "nothing passes"))
        ckpt === nothing || save_atomic(ckpt; key = ckpt_key(p), scans = scans, Mmax = Mmax, Rmax = Rmax, capped = collect(capped))
        return sc
    end
    T(τ) = scans[τ].Tbest

    foreach(evaluate, τlist === nothing ? (τg / 1.5, τg, 1.5τg) : τlist)

    if near   # only the two whole-period windows around the optimum
        τb = argmin(T, collect(keys(scans))); b = scans[τb]
        ws = sort(unique(snap.(τextra)))
        for i in unique(filter(!isnothing, [findlast(<=(τb), ws), findfirst(>=(τb), ws)]))
            evaluate(ws[i]; Mlim = max(1, round(Int, 2b.M * τb / ws[i])), Rlim = 2b.R, Mext = true)
        end
    end
    Tprev = Inf
    for τ in (near ? Float64[] : sort(τextra))
        τ >= minimum(T, keys(scans)) && break   # a design with window τ takes at least τ
        Tb = minimum(T, keys(scans))
        Tk = evaluate(τ; Mlim = isfinite(Tb) ? max(1, floor(Int, Tb / snap(τ))) : 0).Tbest
        Tk >= Tprev && Tk > 2 * minimum(T, keys(scans)) && break
        Tprev = Tk
    end
    for _ in 1:(extend ? 20 : 0)
        τs = sort(collect(keys(scans)))
        Ts = [scans[τ].Tbest for τ in τs]
        all(isinf, Ts) && error("design_ours: nothing passes at τ = $(τs .* 1e6) μs")
        ib = argmin(Ts)
        f = τlist === nothing ? 1.5 : 1.25
        ib == 1 ? evaluate(τs[1] / f) : ib == length(τs) ? evaluate(τs[end] * f) : break
    end
    τlist === nothing && for s in (1.5^(1 / 2), 1.5^(1 / 4), 1.5^(1 / 8))
        τb = argmin(T, collect(keys(scans)))
        evaluate(τb / s); evaluate(τb * s)
    end
    τb = argmin(T, collect(keys(scans)))
    if !samples && (best[] === nothing || best[][1] != τb)
        y = nothing
    elseif best[] === nothing || best[][1] != τb || best[][2] === nothing || size(best[][2], 2) < scans[τb].K
        y = design_samples(p, PQ, τb, 0:scans[τb].K - 1; backend, ArrayType)   # resumed from a checkpoint, or not kept
    else
        y = best[][2]
    end
    τb in capped && log(@sprintf("design: the optimum τ = %.4g μs is capped (K ≤ %d)", τb * 1e6, Kcap))
    return (best = scans[τb], scans = scans, y = y, Mmax = Mmax, Rmax = Rmax, capped = τb in capped)
end
