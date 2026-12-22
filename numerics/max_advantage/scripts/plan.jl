using DiscreteFrequencySpectroscopy, JLD2, Printf
tag = ARGS[1]
flo, fhi, T2 = parse(Float64, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4]) * 1e-3
N0, e0, nmult = parse(Float64, ARGS[5]), parse(Float64, ARGS[6]), parse(Int, ARGS[7])
W = 2π * (fhi - flo) * 1e6
out = joinpath(dirname(@__DIR__), "results", tag)
point(i, j) = (max(nmult, nmult * round(Int, 10^(log10(N0) + 0.05i) / nmult)), round(10^(log10(e0) + 0.05j); sigdigits = 4))
name(N, eD) = @sprintf("band=%g-%gMHz_T2=%gus_N=%d_e=%g", flo, fhi, T2 * 1e6, N, eD)
valid(N, eD) = try check(Params(; N, ω0 = 2π * flo * 1e6, W, ε = eD * W / N, T2); io = devnull) catch; false end
function result(N, eD)
    valid(N, eD) || return (adv = 0.0,)
    f = joinpath(out, name(N, eD) * ".jld2")
    isfile(f) || return nothing
    d = load(f)
    return (adv = d["conv"].T_sig / d["ours"].Tbest, ours = d["ours"], conv = d["conv"])
end
done = Dict{Tuple{Int, Int}, Any}()
for i in -40:40, j in -40:40
    r = result(point(i, j)...)
    r === nothing || (done[(i, j)] = r)
end
function guess(i, j)
    known = [k for (k, r) in done if haskey(r, :ours)]
    isempty(known) && return ""
    k = argmin(k -> (k[1] - i)^2 + (k[2] - j)^2, known)
    (Nr, er), (N, eD), r = point(k...), point(i, j), done[k]
    return @sprintf("%.4f %d %d %.4f %d", r.ours.τ * 1e6 * N / Nr, r.ours.M, r.ours.R, r.conv.τ * 1e6 * (er / Nr) / (eD / N), r.conv.M)
end
function stage(c, s)
    while true
        S = [(c[1] + s * a, c[2] + s * b) for a in -1:1 for b in -1:1]
        need = [k for k in S if !haskey(done, k)]
        isempty(need) || return need, c
        b = argmax(k -> done[k].adv, S)
        b == c && return Tuple{Int, Int}[], c
        c = b
    end
end
need, cc = stage((0, 0), 2)
isempty(need) && ((need, _) = stage(cc, 1))
if isempty(need)
    b = argmax(k -> done[k].adv, collect(keys(done)))
    println("DONE ", join(point(b...), " "), @sprintf(" %.4f", done[b].adv))
else
    for k in need
        println(join(point(k...), " "), " ", guess(k...))
    end
end
