"`jldsave` through a temporary file and a rename, so that a killed job never leaves a truncated file."
function save_atomic(path::AbstractString; kw...)
    tmp = path * ".tmp$(getpid()).jld2"
    jldsave(tmp; kw...)
    mv(tmp, path; force = true)
end

"A logger that prints time-stamped lines to stdout and appends them to `path` (nothing: stdout only)."
function make_logger(path = nothing)
    return function (msg)
        line = "[$(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))] $msg"
        println(line)
        path === nothing || open(io -> println(io, line), path, "a")
        flush(stdout)
    end
end

"The key a design checkpoint is bound to: everything that changes the design samples or their evaluation."
ckpt_key(p::Params) = (p.seed, row(p), p.ε, p.tπ, p.τmin, p.T2, p.δ, p.Nφ, p.NY, p.Mharm, p.Lpulse)
