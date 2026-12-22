@inline function splitmix64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

@inline function u01(seed::UInt64, t::Integer, q::Integer, stream::Integer)
    h = splitmix64(seed ⊻ splitmix64((t % UInt64) ⊻ splitmix64((q % UInt64) ⊻ splitmix64(stream % UInt64))))
    return (h >> 11) * (1.0 / 9007199254740992.0)
end

"The seed of the conventional Monte Carlo of one point, shared by every (τ, M) (common random numbers)."
conv_seed(p::Params) = hash((p.seed, row(p), p.ε, p.T2, :conv)) % UInt64

"""
    conv_threshold(M, δ, N)

T*, the smallest point of the support of (M I)² + (M Q)² with Pr[(M I)² + (M Q)² > T* | H₀] ≤ δ/N (two independent
Binomial(M, 1/2)), and that probability.
"""
function conv_threshold(M::Int, δ::Float64, N::Int)
    b = [Float64(binomial(big(M), k) / big(2)^M) for k in 0:M]
    vals = Dict{Int, Float64}()
    for k in 0:M, l in 0:M
        v = (2k - M)^2 + (2l - M)^2
        vals[v] = get(vals, v, 0.0) + b[k + 1] * b[l + 1]
    end
    support = sort!(collect(keys(vals)))
    tail = 0.0
    i = length(support)
    while i > 1 && tail + vals[support[i]] <= δ / N
        tail += vals[support[i]]
        i -= 1
    end
    return support[i], tail
end

@inline function comb_constants(w::Float64, wp::Float64)
    α = rem2pi(w * π / wp + π, RoundNearest)
    resonant = abs(α) < 1e-12
    return α, resonant, resonant ? zero(ComplexF64) : 1 / (1 - cis(α))
end

@inline function comb_geometry(w::Float64, wp::Float64, t0::Float64, τ::Float64, iscos::Bool, α::Float64, resonant::Bool, invden::ComplexF64)
    off = iscos ? π / 2 : 0.0
    k1 = ceil(Int, (wp * t0 - off) / π)
    k2 = floor(Int, (wp * (t0 + τ) - off) / π)
    (k1 * π + off) / wp <= t0 && (k1 += 1)
    (k2 * π + off) / wp >= t0 + τ && (k2 -= 1)
    gstart = iseven(iscos ? k1 : k1 - 1) ? 1.0 : -1.0
    k2 < k1 && return gstart, gstart, false, one(ComplexF64), one(ComplexF64)
    J = k2 - k1
    gend = isodd(J) ? gstart : -gstart
    tk1 = (k1 * π + off) / wp
    if resonant
        geo = complex(J + 1.0, 0.0)
    elseif abs(α) >= 1e-3
        geo = (1 - cis((J + 1) * α)) * invden
    else
        sJ, cJ = sincos(J * α / 2)
        geo = complex(cJ, sJ) * (sin((J + 1) * α / 2) / sin(α / 2))
    end
    sd, cd = sincos(w * (tk1 - t0))
    return gstart, gend, true, complex(cd, sd), geo
end

@inline function comb_value(gstart, gend, interior, cdph, geo, E0::ComplexF64, E1::ComplexF64, w::Float64)
    F0 = imag(E0) / w
    F1 = imag(E1) / w
    interior || return gstart * (F1 - F0)
    return gend * F1 - gstart * F0 + 2 * gstart * imag(E0 * cdph * geo) / w
end

@generated function phasor_all(w, t0, φs, ::Val{K}) where K
    ex = Expr(:tuple, (:(let (s0, c0) = (@inbounds sincos(w * t0 + φs[$j])); complex(c0, s0); end) for j in 1:K)...)
    return Expr(:block, Expr(:meta, :inline), ex)
end
@generated advance_all(E::NTuple{K, ComplexF64}, step) where K = Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(E[$j] * step) for j in 1:K)...))
@generated function anyactive(active::NTuple{K, Bool}) where K
    ex = :(active[1])
    for j in 2:K
        ex = :($ex | active[$j])
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
@generated fill_all(x, ::Val{K}) where K = Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:x for _ in 1:K)...))
@generated hit_all(active::NTuple{K, Bool}, MI::NTuple{K, Int}, MQ::NTuple{K, Int}, Tstar) where K =
    Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(active[$j] && MI[$j] * MI[$j] + MQ[$j] * MQ[$j] > Tstar) for j in 1:K)...))
@generated stop_all(rstop::NTuple{K, Int}, hit::NTuple{K, Bool}, r) where K =
    Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(hit[$j] ? r : rstop[$j]) for j in 1:K)...))
@generated still_all(active::NTuple{K, Bool}, hit::NTuple{K, Bool}) where K =
    Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(active[$j] && !hit[$j]) for j in 1:K)...))
@generated load_all(A, idx, ::Val{K}) where K = Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(A[$j, idx]) for j in 1:K)...))
@generated function store_state!(A, idx, x::NTuple{K}) where K
    return Expr(:block, Expr(:meta, :inline), (:(A[$j, idx] = x[$j]) for j in 1:K)..., :(return nothing))
end
@generated function store_all!(tab, n, ql, wpi, rr, E::NTuple{K, ComplexF64}, step, geom, w, e, a) where K
    body = Expr(:block, (quote
        let E1 = E[$j] * step
            tab[n, $j, ql, wpi, rr] = (1 + a * sin(2 * e * comb_value(geom..., E[$j], E1, w))) / 2
        end
    end for j in 1:K)...)
    return Expr(:block, Expr(:meta, :inline), body, :(return nothing))
end

@generated function window_lookup(MI::NTuple{K, Int}, MQ::NTuple{K, Int}, active::NTuple{K, Bool}, tab, n, ql, wpi, rr, u, iscos, h0::Bool) where K
    ys = Expr(:tuple, (:(active[$j] ? (u < (h0 ? 0.5 : tab[n, $j, ql, wpi, rr]) ? 1 : -1) : 0) for j in 1:K)...)
    addI = Expr(:tuple, (:(MI[$j] + ys[$j]) for j in 1:K)...)
    addQ = Expr(:tuple, (:(MQ[$j] + ys[$j]) for j in 1:K)...)
    return quote
        $(Expr(:meta, :inline))
        ys = $ys
        iscos ? ($addI, MQ) : (MI, $addQ)
    end
end

@kernel function perm_kernel!(perm, seed::UInt64, N::Int)
    t = @index(Global, Linear)
    @inbounds begin
        for i in 1:N
            perm[i, t] = i
        end
        for i in N:-1:2
            j = min(1 + floor(Int, i * u01(seed, t, i, 1)), i)
            perm[i, t], perm[j, t] = perm[j, t], perm[i, t]
        end
    end
end

@kernel function conv_table_kernel!(tab, @Const(ωs), @Const(ns), @Const(φs), N::Int, Nn::Int, M::Int, τ::Float64, ε::Float64, a::Float64, r0::Int, ::Val{Nφ}) where Nφ
    idx = @index(Global, Linear)
    ni = (idx - 1) % Nn + 1
    wpi = ((idx - 1) ÷ Nn) % N + 1
    hh = ((idx - 1) ÷ (Nn * N)) % 2
    rr = (idx - 1) ÷ (2 * Nn * N) + 1
    @inbounds begin
        r = r0 + rr - 1
        w = ωs[ns[ni]]
        wp = ωs[wpi]
        sτ, cτ = sincos(w * τ)
        step = complex(cτ, sτ)
        α, resonant, invden = comb_constants(w, wp)
        qa = 2 * (r - 1) * M + hh * M + 1
        E = phasor_all(w, (qa - 1) * τ, φs, Val(Nφ))
        for q in qa:qa + M - 1
            geom = comb_geometry(w, wp, (q - 1) * τ, τ, hh == 0, α, resonant, invden)
            store_all!(tab, ni, q - 2 * (r - 1) * M, wpi, rr, E, step, geom, w, ε, a)
            E = advance_all(E, step)
        end
    end
end

@kernel function conv_kernel!(fail, tsum, active, rstop, @Const(perm), @Const(tab), seed::UInt64, N::Int, Nn::Int, M::Int,
                              τ::Float64, Tstar::Int, r0::Int, nr::Int, ::Val{Nφ}) where Nφ
    idx = @index(Global, Linear)
    n0 = (idx - 1) % (Nn + 1)
    t = (idx - 1) ÷ (Nn + 1) + 1
    @inbounds begin
        n = n0 == 0 ? 1 : n0
        h0 = n0 == 0
        act = load_all(active, idx, Val(Nφ))
        rst = load_all(rstop, idx, Val(Nφ))
        for rr in 1:nr
            anyactive(act) || break
            r = r0 + rr - 1
            wpi = perm[r, t]
            MI = fill_all(0, Val(Nφ))
            MQ = fill_all(0, Val(Nφ))
            for q in 2 * (r - 1) * M + 1:2 * r * M
                ql = q - 2 * (r - 1) * M
                MI, MQ = window_lookup(MI, MQ, act, tab, n, ql, wpi, rr, u01(seed, t, q, 2), ql <= M, h0)
            end
            hit = hit_all(act, MI, MQ, Tstar)
            rst = stop_all(rst, hit, r)
            act = still_all(act, hit)
        end
        store_state!(active, idx, act)
        store_state!(rstop, idx, rst)
        if h0
            fail[1, t] = act[1] ? 0 : 1
            tsum[1, t] = 2 * rst[1] * M * τ
        else
            for j in 1:Nφ
                fail[j + Nφ * (n0 - 1) + 1, t] = act[j] ? 1 : 0
                tsum[j + Nφ * (n0 - 1) + 1, t] = 2 * rst[j] * M * τ
            end
        end
    end
end

"""
    conv_montecarlo(p, τ, M; ns = design_ns(p), trials = p.conv_trials, seed = conv_seed(p), backend, ArrayType, table_bytes = 2³⁰)

`trials` trials of the conventional protocol for H₀ (c = 0) and the candidates (ns[i], φ_j), c = j + Nφ (i − 1).  The probability table of a block of tests is built once and serves every trial; the blocks hold
at most `table_bytes`.  The permutations and the uniforms depend on (seed, trial, index) only.  Returns the
failure fraction, the mean and the variance of the stopping time, as vectors over c = 0 … length(ns) Nφ, and T*.
"""
function conv_montecarlo(p::Params, τ::Float64, M::Int; ns = design_ns(p), trials::Int = p.conv_trials, seed::UInt64 = conv_seed(p),
                         backend = CPU(), ArrayType = Array, table_bytes::Int = 1 << 30)
    Nn = length(ns)
    nc = Nn * p.Nφ + 1
    Tstar, _ = conv_threshold(M, p.δ, p.N)
    ωd, nsd, φd = ArrayType(ωvec(p)), ArrayType(Int32.(ns)), ArrayType(φgrid(p))
    nr = clamp(table_bytes ÷ (Nn * p.Nφ * 2M * p.N * sizeof(Float64)), 1, p.N)
    tab = KernelAbstractions.allocate(backend, Float64, Nn, p.Nφ, 2M, p.N, nr)
    perm = KernelAbstractions.zeros(backend, Int32, p.N, trials)
    perm_kernel!(backend, 256)(perm, seed, p.N; ndrange = trials)
    nthr = (Nn + 1) * trials
    active = KernelAbstractions.allocate(backend, Bool, p.Nφ, nthr)
    rstop = KernelAbstractions.allocate(backend, Int, p.Nφ, nthr)
    fill!(active, true)
    fill!(rstop, p.N)
    fail = KernelAbstractions.zeros(backend, Int32, nc, trials)
    tim = KernelAbstractions.zeros(backend, Float64, nc, trials)
    for r0 in 1:nr:p.N
        nrb = min(nr, p.N - r0 + 1)
        conv_table_kernel!(backend, 256)(tab, ωd, nsd, φd, p.N, Nn, M, τ, p.ε, decay(p, τ), r0, Val(p.Nφ); ndrange = 2Nn * p.N * nrb)
        conv_kernel!(backend, 256)(fail, tim, active, rstop, perm, tab, seed, p.N, Nn, M, τ, Tstar, r0, nrb, Val(p.Nφ); ndrange = nthr)
    end
    KernelAbstractions.synchronize(backend)
    f, th = Array(fail), Array(tim)
    m = vec(sum(th; dims = 2)) ./ trials
    return vec(sum(f; dims = 2)) ./ trials, m, max.(vec(sum(th .^ 2; dims = 2)) ./ trials .- m .^ 2, 0.0), Tstar
end

"""
    design_conv(p, τg, Mg; backend, ArrayType, log)

Local exhaustive search: the windows τg ρ^k (ρ = 1.5^{1/8}, the finest step of ours; k = −2 … 2) and every M in
[0.75, 1.3] Mg, the Monte Carlo of `conv_montecarlo` at each; the optimum is the passing (τ, M) (every design candidate
fails at most δ) with the smallest mean stopping time of the worst candidate.  While the optimum sits at an end of the k
or M range, that range is extended (k by 1, M by ⌈0.1 Mg⌉).  τ has no lower bound.  Returns
(best, results); best has τ, M, T*, T_sig, its variance, the worst fn, fp and the H₀ time 2NMτ.
"""
function design_conv(p::Params, τg::Float64, Mg::Int; backend = CPU(), ArrayType = Array, log = println)
    ρ = 1.5^(1 / 8)
    res = Dict{Tuple{Int, Int}, NamedTuple}()
    klo, khi = -2, 2
    Mlo, Mhi = max(1, floor(Int, 0.75Mg)), ceil(Int, 1.3Mg)
    dM = ceil(Int, 0.1Mg)
    τof(k) = τg * ρ^k
    while true
        for k in klo:khi, M in Mlo:Mhi
            haskey(res, (k, M)) && continue
            τ = τof(k)
            t0 = time()
            f, mt, vt, Tstar = conv_montecarlo(p, τ, M; backend, ArrayType)
            i = argmax(mt[2:end]) + 1
            res[(k, M)] = (τ = τ, M = M, Tstar = Tstar, worst = maximum(f[2:end]), fp = f[1], T_sig = mt[i], T_sig_var = vt[i],
                           T_H0 = 2p.N * M * τ, pass = maximum(f[2:end]) <= p.δ)
            r = res[(k, M)]
            log(@sprintf("conv: τ = %.4g μs, M = %d: worst fn %.4f, fp %.4f, T_sig %.4g ms%s (%.1f s)", τ * 1e6, M, r.worst, r.fp, r.T_sig * 1e3, r.pass ? "" : " (fails)", time() - t0))
        end
        passing = [kM for (kM, r) in res if r.pass]
        if isempty(passing)
            Mhi += dM
            continue
        end
        kb, Mb = argmin(kM -> res[kM].T_sig, passing)
        grow = false
        kb == klo && (klo -= 1; grow = true)
        kb == khi && (khi += 1; grow = true)
        Mb == Mlo && Mlo > 1 && (Mlo = max(1, Mlo - dM); grow = true)
        Mb == Mhi && (Mhi += dM; grow = true)
        grow || return (best = res[(kb, Mb)], results = res)
        log(@sprintf("conv: optimum at τ = %.4g μs, M = %d on the edge of the range, extended to k = %d … %d, M = %d … %d", τof(kb) * 1e6, Mb, klo, khi, Mlo, Mhi))
    end
end

"The grid of M of `design_conv_edge`: every M ≤ 100, above that steps of ⌈M/100⌉."
const CONV_MGRID = let g = [1]
    while g[end] < 20_000
        push!(g, g[end] + cld(g[end], 100))
    end
    g
end

"""
    design_conv_edge(p; Mg, Mlo = 14, Mhi = 26, ετ0 = 0.8, step = 1.1, tol = 0.01, Mcap = 10⁴, backend, ArrayType, log)

The design of the conventional protocol without initial guess of τ.  At fixed M the worst failure rate
falls with τ up to its minimum, and among the passing τ the mean stopping time grows with τ, so the best τ of each M is
its smallest passing τ, the edge.  The edge is bracketed by steps of `step` in τ, from τ = min(ετ0/ε, T₂/2) for the first M
and from the edge of the neighbouring M after that, and bisected in log τ to the relative width `tol`; an M whose failure
rate stops falling (two steps without decrease, ετ > 3 or τ > 2T₂) before it passes is infeasible.  Where the stopping
time at an edge is within 10 % of the best, τ is stepped up by 3 tol while the stopping time falls.  M runs over the grid
`CONV_MGRID` (every M ≤ 100, steps of ⌈M/100⌉ above) from Mlo to Mhi, or from 0.75 Mg to 1.3 Mg when the guess Mg is
given, from the middle up and then down, extended by two grid points while the optimum sits at an end; downwards it stops at
the first infeasible M, since fewer repetitions only raise the failure rate.  While no M passes, Mhi is
extended by two grid points up to 100 and by a factor 1.3 above, and the M between the old and the new Mhi are then done
downwards from the new one; beyond `Mcap` the search gives up and returns best = nothing.  Returns (best, results) as
`design_conv`, results keyed by (τ, M).  `ckpt` (a path) stores the results after every Monte Carlo run, bound to
`ckpt_key(p)` and the number of trials; the search is deterministic, so a resumed run replays the stored runs and continues.
"""
function design_conv_edge(p::Params; Mg = nothing, Mlo::Int = 14, Mhi::Int = 26, ετ0::Float64 = 0.8, step::Float64 = 1.1,
                          tol::Float64 = 0.01, Mcap::Int = 10_000, backend = CPU(), ArrayType = Array, log = println, ckpt = nothing)
    G = CONV_MGRID
    snapM(M) = G[searchsortedlast(G, max(M, 1))]
    up(M, k = 1) = G[searchsortedfirst(G, M) + k]
    dn(M, k = 1) = G[max(searchsortedfirst(G, M) - k, 1)]
    gridrange(a, b) = G[searchsortedfirst(G, a):searchsortedlast(G, b)]
    Mg === nothing || ((Mlo, Mhi) = (snapM(floor(Int, 0.75Mg)), snapM(ceil(Int, 1.3Mg))))
    res = Dict{Tuple{Float64, Int}, NamedTuple}()
    key = (ckpt_key(p), p.conv_trials, :conv_edge)
    if ckpt !== nothing && isfile(ckpt)
        d = load(ckpt)
        d["key"] == key && (merge!(res, d["res"]); log("conv: resumed $(length(res)) Monte Carlo runs from $ckpt"))
    end
    function run(τ, M)
        haskey(res, (τ, M)) && return res[(τ, M)]
        t0 = time()
        f, mt, vt, Tstar = conv_montecarlo(p, τ, M; backend, ArrayType)
        i = argmax(mt[2:end]) + 1
        r = (τ = τ, M = M, Tstar = Tstar, worst = maximum(f[2:end]), fp = f[1], T_sig = mt[i], T_sig_var = vt[i],
             T_H0 = 2p.N * M * τ, pass = maximum(f[2:end]) <= p.δ)
        res[(τ, M)] = r
        ckpt === nothing || save_atomic(ckpt; key, res)
        log(@sprintf("conv: τ = %.4g μs (ετ %.3f), M = %d: worst fn %.4f, fp %.4f, T_sig %.4g ms%s (%.1f s)", τ * 1e6, p.ε * τ, M,
                     r.worst, r.fp, r.T_sig * 1e3, r.pass ? "" : " (fails)", time() - t0))
        return r
    end

    function find_edge(M, τs)
        lo = hi = run(τs, M)
        if hi.pass
            while true
                lo = run(hi.τ / step, M)
                lo.pass || break
                hi = lo
            end
        else
            flat = 0
            while true
                hi = run(lo.τ * step, M)
                hi.pass && break
                flat = hi.worst >= lo.worst ? flat + 1 : 0
                (flat >= 2 || p.ε * hi.τ > 3 || hi.τ > 2p.T2) && return nothing
                lo = hi
            end
        end
        while hi.τ / lo.τ > 1 + tol
            m = run(sqrt(lo.τ * hi.τ), M)
            m.pass ? (hi = m) : (lo = m)
        end
        return hi
    end
    edge = Dict{Int, Any}()
    function edges!(Ms)
        for M in Ms
            haskey(edge, M) && continue
            nb = [edge[m] for m in (dn(M), up(M)) if get(edge, m, nothing) !== nothing]
            edge[M] = find_edge(M, isempty(nb) ? min(ετ0 / p.ε, p.T2 / 2) : first(nb).τ)
            log(edge[M] === nothing ? @sprintf("conv: M = %d infeasible", M) :
                @sprintf("conv: M = %d, edge τ = %.4g μs (ετ %.3f), T_sig %.4g ms", M, edge[M].τ * 1e6, p.ε * edge[M].τ, edge[M].T_sig * 1e3))
        end
    end

    function down!(from, to)
        for M in reverse(gridrange(to, from))
            edges!(M:M)
            edge[M] === nothing && return M
        end
        return to
    end
    bestof() = (pas = [r for r in values(res) if r.pass]; isempty(pas) ? nothing : argmin(r -> r.T_sig, pas))
    Mc = snapM((Mlo + Mhi) ÷ 2)
    edges!(gridrange(Mc, Mhi))
    Mlo = edge[Mc] === nothing ? Mc : down!(dn(Mc), Mlo)
    while true
        b = bestof()
        if b === nothing
            if Mhi >= Mcap
                log(@sprintf("conv: nothing passes up to M = %d, no design", Mhi))
                return (best = nothing, results = res)
            end
            old = Mhi
            Mhi = Mhi < 100 ? up(Mhi, 2) : snapM(ceil(Int, 1.3Mhi))
            log(@sprintf("conv: nothing passes up to M = %d, extended to M = %d", old, Mhi))
            edges!([dn(Mhi), Mhi])
            edge[Mhi] === nothing || down!(dn(Mhi, 2), up(old))
            continue
        end

        for (M, e) in edge
            (e === nothing || e.T_sig > 1.1b.T_sig) && continue
            r = e
            while true
                u = run(r.τ * (1 + 3tol), M)
                (u.pass && u.T_sig < r.T_sig) || break
                r = u
            end
        end
        b = bestof()
        grow = false
        b.M == Mlo && Mlo > 1 && (Mlo = down!(dn(Mlo), dn(Mlo, 2)); grow = true)
        b.M == Mhi && (Mhi = up(Mhi, 2); edges!([dn(Mhi), Mhi]); grow = true)
        grow && (log(@sprintf("conv: optimum at M = %d on the edge of the range, extended to M = %d … %d", b.M, Mlo, Mhi)); continue)
        log(@sprintf("conv: optimum τ = %.4g μs (ετ %.3f), M = %d, T_sig %.4g ms, %d Monte Carlo runs", b.τ * 1e6, p.ε * b.τ, b.M, b.T_sig * 1e3, length(res)))
        return (best = b, results = res)
    end
end
