# Quantum Caustics — MLP Simulation

A Julia implementation of the stochastic quantum trajectory and most-likely path (MLP) simulation from:

> M. Naghiloo, D. Tan, P. M. Harrington, P. Lewalle, A. N. Jordan, and K. W. Murch,  
> **"Quantum caustics in resonance-fluorescence trajectories"**,  
> *Phys. Rev. A* **96**, 053807 (2017).  
> DOI: [10.1103/PhysRevA.96.053807](https://doi.org/10.1103/PhysRevA.96.053807)

---

## Physical Background

A superconducting transmon qubit (realized as a two-level system inside a 3D aluminum cavity) is driven resonantly at its Rabi frequency Ω and continuously monitored via homodyne detection of its fluorescence. The combination of unitary drive and measurement backaction causes the qubit's quantum state to follow a stochastic trajectory on the Bloch sphere.

By pre- and post-selecting on specific initial and final states, one can identify the **most-likely path (MLP)**: the trajectory extremizing the stochastic action, analogous to the shortest optical path in ray optics. Under certain driving conditions, multiple MLPs can connect the same boundary conditions — a quantum analog of **optical caustics**, arising from fold catastrophes in the Lagrange manifold of the MLP phase space.

This code simulates the stochastic trajectories, identifies the experimental MLP from an ensemble, and computes the theoretical MLP by integrating Hamilton's equations derived from the stochastic Hamiltonian (Appendix A of the paper). It also sweeps the Lagrange manifold to locate caustic regions.

---

## Code Structure

All code lives in a single file, `quantum_caustics.jl`, organized into clearly marked sections:

| Section | Contents |
|---|---|
| `§1 Params` | Parameter struct — all physical and numerical settings in one place |
| `§2 trajectory_sme` | Simulate a single stochastic quantum trajectory (Bayesian/SME update) |
| `§3 postselect` | Run an ensemble and retain trajectories meeting boundary conditions |
| `§4 euclidean_dist / avg_euclidean / extract_mlp` | Rank trajectories by proximity to MLP density peak |
| `§5 fvec / rk4_step / rk4` | Theoretical MLP via Hamilton's equations + RK4 integrator |
| `§6 bisect_momentum` | Find the initial momentum p₀ matching a desired final state |
| `§7 stochastic_H` | Compute H(t) along a trajectory — conservation law diagnostic |
| `§8 run_mlp` | Master pipeline combining all of the above |
| `§9 lagrange_manifold / find_caustics` | Sweep p₀ to map the Lagrange manifold and locate caustics |
| `§10 main` | Entry point: runs the pipeline and prints a summary |

---

## Requirements

- Julia ≥ 1.9
- No external packages are required. Only Julia standard library modules are used:
  - `Statistics` (for `mean`, `std`)
  - `LinearAlgebra` (for `norm`)
  - `Random` (for `randn`, `rand`)
  - `Printf` (for formatted output)

---

## Quickstart

### Run the default simulation

```bash
julia quantum_caustics.jl
```

This runs the full pipeline with the default parameters from the paper (Ω/2π = 0.9 MHz, γ = 1.42 μs⁻¹, η = 1, T = 2 μs) and prints:
- The experimental and theoretical MLP at selected time steps
- A conservation-law check on the stochastic Hamiltonian
- Caustic locations in the Lagrange manifold sweep

### Use interactively in the Julia REPL

```julia
include("quantum_caustics.jl")
using .QuantumCaustics

# Build parameters (all keyword arguments optional)
params = Params(
    Ω         = 0.9 * 2π,    # Rabi frequency (μs⁻¹) — paper value
    η         = 1.0,          # Quantum efficiency (1.0 = pure-state limit)
    γ         = 1.42,         # Fluorescence rate (μs⁻¹) — paper value
    θ_i       = π,            # Initial state: excited (z = −1)
    θ_f       = π - asin(0.3), # Final state: z ≈ −0.3, x ≈ −0.6
    num_steps = 100,
    dt        = 0.02,         # Total time T = 2.0 μs
    snr       = 0.05,
    end_tol   = 0.1,
    num_sims  = 20_000,
)

# Run the full pipeline
result = run_mlp(params)

# Access results
result.mlp_x     # Experimental MLP, x-component
result.mlp_z     # Experimental MLP, z-component
result.theory_x  # Theoretical MLP (RK4), x-component
result.theory_z  # Theoretical MLP (RK4), z-component
result.H_t       # Stochastic Hamiltonian along experimental MLP (should be ≈ const)
result.p0_used   # Initial momentum used for the theoretical MLP
```

---

## Plotting (requires Plots.jl or Makie.jl)

The code returns all data structures needed for reproducing Figs. 2–5 of the paper. Here is an example using [Plots.jl](https://docs.juliaplots.org/):

```julia
using Plots

time_axis = range(0, step=params.dt, length=params.num_steps)

# --- Fig. 2 analog: Experimental vs. theoretical MLP ---
p1 = plot(time_axis, result.mlp_z,    label="Exp. MLP z",    lw=2, ls=:dash)
plot!(p1, time_axis, result.theory_z, label="Theory MLP z",  lw=2)
xlabel!(p1, "Time (μs)");  ylabel!(p1, "z (Bloch vector)")
title!(p1, "Most-Likely Path — z component")

p2 = plot(time_axis, result.mlp_x,    label="Exp. MLP x",    lw=2, ls=:dash)
plot!(p2, time_axis, result.theory_x, label="Theory MLP x",  lw=2)
xlabel!(p2, "Time (μs)");  ylabel!(p2, "x (Bloch vector)")

plot(p1, p2, layout=(1,2), size=(900,400))
savefig("mlp_comparison.pdf")

# --- Background ensemble of postselected trajectories ---
p3 = plot(title="Post-selected trajectories + MLP")
for i in 1:size(result.zs, 1)
    plot!(p3, time_axis, result.zs[i,:], alpha=0.05, color=:gray, label="")
end
plot!(p3, time_axis, result.mlp_z,    lw=2.5, color=:black, label="Exp. MLP")
plot!(p3, time_axis, result.theory_z, lw=2.5, color=:red,   label="Theory", ls=:dash)
xlabel!(p3, "Time (μs)");  ylabel!(p3, "z")
savefig("trajectories.pdf")

# --- Hamiltonian conservation check ---
p4 = plot(time_axis, result.H_t, label="H(t) along exp. MLP",
          xlabel="Time (μs)", ylabel="Stochastic energy E",
          title="H conservation (→ flat for true MLP)")
hline!(p4, [mean(result.H_t)], ls=:dash, label="Mean H")
savefig("hamiltonian.pdf")

# --- Fig. 4 analog: Lagrange manifold ---
result, lm = main()   # lm contains the manifold sweep
p5 = plot(lm.θ_f, lm.p0, xlabel="θ_f (final angle, rad)", ylabel="p₀",
          title="Lagrange manifold — caustic sweep", legend=false, lw=1)
vline!(p5, lm.θ_f[lm.caustics], ls=:dash, color=:red, label="Caustics")
savefig("lagrange_manifold.pdf")
```

---

## Key Parameters and Their Physical Meaning

| Parameter | Symbol | Default | Description |
|---|---|---|---|
| `Ω` | Ω | `0.9·2π` μs⁻¹ | Rabi frequency of the resonant drive |
| `η` | η | `1.0` | Quantum efficiency of homodyne detection (experiment: 0.45) |
| `γ` | γ | `1.42` μs⁻¹ | Fluorescence / decay rate; also sets measurement strength |
| `τ` | τ | derived | Measurement collapse timescale: `1/(4η·k_m)` |
| `θ_i` | θ₀ | `π` | Initial Bloch-sphere polar angle (θ=π → z=−1, excited state) |
| `θ_f` | θ_f | see code | Final polar angle (postselection target) |
| `num_steps` | N | `100` | Number of discrete time steps |
| `dt` | Δt | `0.02` μs | Time step; total evolution T = N·Δt |
| `snr` | — | `0.05` | Signal-to-noise ratio; sets homodyne noise amplitude |
| `end_tol` | — | `0.1` | Half-width of postselection window in both x and z |
| `num_sims` | M | `20,000` | Number of Monte-Carlo trajectories to generate |

**Note on η**: Setting `η = 1` activates the pure-state, 2D (θ,p) reduction from Appendix A of the paper. At `η < 1` the purity-decay factor `exp(−γ_t·dt)` attenuates the x-component at each step, but the theoretical MLP integrator (`rk4`) currently implements only the η=1 Hamiltonian. To simulate the η=0.45 experimental case fully, the 4D equations of motion (Eq. 8 of the paper) would need to be added.

---

## Bugs Fixed Relative to the Original Igor Code

1. **RK4 coefficients** (original: `(2r1 + 4r2 + 2r3 + r4)/6`): corrected to the standard `(k1 + 2k2 + 2k3 + k4)/6`. The original coefficients doubled every term, producing the wrong step update at each iteration.

2. **Euclidean distance bug** in `aveeucd`: the original code duplicated `allxtrajs` into `trajzj` when computing the z-distance contribution, mixing x- and z-data for one trajectory in each pair. The Julia implementation correctly uses z-data for the z-distance term.

3. **Measurement axis comment conflict**: the original code applied a z-measurement update but labelled the result as "x-direction measurement." The Julia `trajectory_sme` follows the SME convention from Eq. (3)/(4) of the paper, where the homodyne signal is sensitive to σ_x (the qubit's x-dipole), but the Bayesian collapse is applied to the z-axis density matrix element — consistent with the paper's rotating-frame convention.

---

## Relationship to the Chaos Paper

A closely related theoretical paper by Lewalle, Steinmetz, and Jordan,

> **"Chaos in Continuously Monitored Quantum Systems: An Optimal Path Approach"**,  
> *arXiv:1803.07615* (2018)

extends the MLP framework to show that continuously measured qubits can exhibit chaos. That paper's system — a qubit simultaneously measured along σ_x and σ_z with periodically modulated measurement strength — is **not** implemented here. This code targets only the single homodyne measurement system of the Naghiloo et al. experiment. Key differences:

| Feature | This code | Lewalle et al. |
|---|---|---|
| Measurements | 1 (homodyne z) | 2 (simultaneous x and z) |
| Drive | Rabi (constant Ω) | No drive; modulated measurement strength |
| Phase space | 2D (θ, p) | 2D (θ, p), same form but different H* |
| Chaos | Not targeted | Yes — kicked-rotor analog |
| Lagrange manifold | Caustic sweep | Full chaos / Lyapunov exponent analysis |

---

## Citation

If you use this code, please cite the original experimental paper:

```bibtex
@article{Naghiloo2017,
  title     = {Quantum caustics in resonance-fluorescence trajectories},
  author    = {Naghiloo, M. and Tan, D. and Harrington, P. M. and
               Lewalle, P. and Jordan, A. N. and Murch, K. W.},
  journal   = {Physical Review A},
  volume    = {96},
  pages     = {053807},
  year      = {2017},
  publisher = {American Physical Society},
  doi       = {10.1103/PhysRevA.96.053807}
}
```

---

## License

MIT License. See `LICENSE` for details.
