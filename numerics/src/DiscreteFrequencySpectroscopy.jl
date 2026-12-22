module DiscreteFrequencySpectroscopy

using Dates
using FFTW
using KernelAbstractions
using JLD2
using LinearAlgebra
using OrdinaryDiffEqVerner
using Printf
using Random
using Statistics

export Params, Δ, ω, ωvec, Ω, gridstep, period, decay, φgrid, design_ns, row, check
export modulation, Sampler, samples!, compile_window, SequenceSet, nseq, pulses, compile_set
export PulseTable, build_pulse_table, pulse_propagator, evaluate
export pq_table, run_dynamics, window_y, vern9_y
export save_atomic, make_logger, ckpt_key
export e2e_ours, design_reference, e2e_z
export u01, conv_seed, conv_threshold, conv_montecarlo, design_conv, design_conv_edge
export design_samples, term_lattice, term_pmf, k_pmf, h0_thresholds, curtailed, TauScan, Tstd, evaluate_design, mgrid, rgrid, scan_tau, design_ours

include("Params.jl")
include("Modulation.jl")
include("PulseTable.jl")
include("Dynamics.jl")
include("IO.jl")
include("RandomModulation.jl")
include("CPMG.jl")
include("EndToEnd.jl")

end
