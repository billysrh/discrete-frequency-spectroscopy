# discrete-frequency-spectroscopy

This repository contains the numerical implementation of the single-qubit sensing protocol described in [*Optimal Quantum Sensing Algorithms for Discrete-Frequency Spectroscopy*](https://arxiv.org/abs/2611.21560), together with the data and scripts used to generate the numerical figures.

## Single-qubit protocol

The implementation is in `numerics/src/`.

| File | Description |
|---|---|
| `Params.jl` | Physical and numerical parameters |
| `Modulation.jl` | Random modulation and pulse sequence generation |
| `PulseTable.jl`, `Dynamics.jl` | Qubit dynamics with finite-duration pulses |
| `RandomModulation.jl` | Detection statistics, decision thresholds, and protocol optimization |
| `CPMG.jl` | Conventional CPMG spectroscopy |
| `EndToEnd.jl` | Monte Carlo verification |

Install the dependencies and start Julia (tested with Julia 1.11.5).

```sh
julia --project=numerics -e 'using Pkg; Pkg.instantiate()'
julia --project=numerics
```

Example of generating a pulse sequence for one interrogation window:

```julia
using DiscreteFrequencySpectroscopy

p = Params()
τ = 1000 * gridstep(p)
c = modulation(p, 1)
seq = compile_set(p, [(c, 0:0)], τ)

centers = pulses(seq, 1)  # Pulse centers in seconds
outcome_sign = seq.sign[1]  # Measurement sign correction
```

## Numerical simulations

The three numerical studies are organized under `numerics/` in `sqrtN_scaling/`, `phase_diagram/`, and `max_advantage/`.

To run a single parameter point:

```sh
cd numerics/sqrtN_scaling
julia -t auto --project=.. ../scripts/point.jl pts 9.48 10 4.3 13 0.05 cpu ours=279.8/9/6 convM=12
```

Results are saved in `results/pts/`. Full parameter scans can be computationally intensive.

For NVIDIA GPU execution, install CUDA.jl from the repository root and replace `cpu` with `gpu` in the command above.

```sh
julia --project=numerics -e 'using Pkg; Pkg.add(name="CUDA", version="6.4.2")'
```

## Reproducing the figures

The plotting scripts use the data provided in `figures/data/`. No numerical simulation is required.

Python 3.11 or later and a LaTeX installation (e.g., full TeX Live) are required.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

| Figure | Script |
|---|---|
| 2 | `figures/main_numerics_1col.py` |
| 4 | `figures/sqrtN_scaling.py` |
| 5 | `figures/sqrtN_T2.py` |
| 6 | `figures/phase_scan.py` |
| 7 | `figures/maxadv.py` |
| 8 | `figures/fig_qg_sm.py` |
| 9 | `figures/fig_qg_t2.py` |
