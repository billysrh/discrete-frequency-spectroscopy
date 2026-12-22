using DiscreteFrequencySpectroscopy, Test, Printf, Random
const GPU = get(ARGS, 1, "") == "gpu"
if GPU
    using CUDA
    const backend, ArrayType = CUDABackend(), CuArray
else
    using KernelAbstractions: CPU
    const backend, ArrayType = CPU(), Array
end

const P0 = Params()

@testset "DiscreteFrequencySpectroscopy" begin
    include("test_modulation.jl")
    include("test_dynamics.jl")
    include("test_ours.jl")
end
