"""
quantum_caustics.jl

Simulation of quantum state trajectories and most-likely paths (MLPs) for a
continuously-monitored superconducting transmon qubit under homodyne detection
of resonance fluorescence, as described in:

    Naghiloo et al., Phys. Rev. A 96, 053807 (2017)
    "Quantum caustics in resonance-fluorescence trajectories"

The code implements the stochastic path-integral / MLP framework in the
idealized pure-state limit (η = 1), working in the reduced 2D phase space
(θ, p) on the x–z plane of the Bloch sphere (Appendix A of the paper).

Physical picture
----------------
A transmon qubit (effective two-level system) is driven at its resonance
frequency (Rabi frequency Ω) and continuously measured via homodyne detection
of its fluorescence. Each run produces a stochastic quantum trajectory {x(t),
z(t)} on the Bloch sphere. The ensemble of trajectories connecting fixed
initial and final states clusters around the most-likely path (MLP), which
is the extremum of the stochastic action and satisfies deterministic Hamilton's
equations (Eq. 8 / Appendix A of the paper).

Module structure
----------------
  Params          — all physical and numerical parameters in one struct
  trajectory      — single stochastic trajectory via Bayesian/SME update
  postselect      — run ensemble, keep trajectories meeting boundary conditions
  euclidean_dist  — pairwise trajectory distance (Bloch-sphere metric)
  avg_euclidean   — average Euclidean distance of each trajectory to all others
  extract_mlp     — identify experimental MLP from the top-5% closest cluster
  fvec            — RHS of MLP Hamilton's equations (pure-state, η=1)
  rk4_step        — single RK4 step
  rk4             — full RK4 integration of MLP equations of motion
  bisect_momentum — find initial p₀ matching a target final angle θ_f
  stochastic_H    — stochastic Hamiltonian H(t) for a given trajectory
  run_mlp         — master pipeline: simulate → postselect → MLP → theory
"""

module QuantumCaustics

using Statistics: mean
using LinearAlgebra: norm
using Random: randn, rand

export Params, run_mlp, trajectory_sme, postselect, rk4, stochastic_H

# ============================================================
# § 1.  PARAMETERS
# ============================================================

"""
    Params

All physical and numerical parameters for the qubit–measurement simulation.

Physical parameters correspond to the experiment in Naghiloo et al. (2017):
  - Rabi frequency  Ω/2π = 0.9 MHz  →  ohmegar = 0.9 * 2π  (in units of μs⁻¹)
  - Decay rate      γ    = 1.42 μs⁻¹
  - Quantum efficiency η  (set to 1.0 for the pure-state / Appendix A limit;
                           the experiment ran at η = 0.45)

The measurement strength is parameterised by τ = 1/(4η·k_m), the timescale
for wavefunction collapse under continuous measurement.  In the paper's
notation this enters the reduced stochastic Hamiltonian h* (Eq. A3).

Numerical parameters
  - num_steps   : number of time steps per trajectory
  - dt          : time step in μs
  - snr         : signal-to-noise ratio (sets noise amplitude in homodyne signal)
  - end_tol     : postselection window half-width (in x and z separately)
  - num_sims    : number of Monte-Carlo trajectories to generate
"""
struct Params
    # --- Physical ---
    Ω       :: Float64   # Rabi frequency (μs⁻¹)
    η       :: Float64   # Quantum efficiency ∈ (0,1]
    γ       :: Float64   # Fluorescence / decay rate (μs⁻¹); sets measurement strength

    # --- Derived measurement parameters ---
    k_m     :: Float64   # Intermediate factor:  snr / (16 η dt)
    τ       :: Float64   # Measurement collapse time: 1/(4 η k_m)
    γ_t     :: Float64   # Purity decay rate in x-direction (vanishes at η=1)

    # --- Boundary conditions (Bloch-sphere polar angle θ, measured from +z) ---
    θ_i     :: Float64   # Initial angle (rad)
    θ_f     :: Float64   # Final angle (rad)
    xi      :: Float64   # Initial x = sin(θ_i)
    zi      :: Float64   # Initial z = cos(θ_i)
    xf      :: Float64   # Target final x = sin(θ_f)
    zf      :: Float64   # Target final z = cos(θ_f)

    # --- Numerical ---
    num_steps :: Int       # Number of time steps per trajectory
    dt        :: Float64   # Time step (μs)
    snr       :: Float64   # Signal-to-noise ratio
    end_tol   :: Float64   # Postselection tolerance (half-width in x and z)
    num_sims  :: Int       # Monte-Carlo ensemble size
end

"""
    Params(; kwargs...) -> Params

Convenience constructor with sensible defaults matching the Naghiloo et al.
(2017) experiment.  All keyword arguments are optional.

Default boundary conditions: θ_i = π (excited state, z=−1), θ_f chosen to
match the paper's Fig. 2 postselection {z,x} = {−0.3, −0.6}.

# Keyword arguments
- `Ω`         : Rabi frequency in μs⁻¹  (default: 0.9·2π)
- `η`         : quantum efficiency       (default: 1.0  — pure-state limit)
- `γ`         : decay rate in μs⁻¹      (default: 1.42)
- `θ_i`       : initial polar angle      (default: π, i.e. excited state z=−1)
- `θ_f`       : final polar angle        (default: asin(−0.3) corrected for x<0)
- `num_steps` : steps per trajectory     (default: 100)
- `dt`        : time step in μs          (default: 0.02)
- `snr`       : signal-to-noise ratio    (default: 0.05)
- `end_tol`   : postselection tolerance  (default: 0.1)
- `num_sims`  : ensemble size            (default: 20_000)
"""
function Params(;
    Ω         = 0.9 * 2π,
    η         = 1.0,
    γ         = 1.42,
    θ_i       = π,
    θ_f       = π - asin(0.3),   # z_f ≈ −0.3, x_f < 0  →  x_f ≈ −0.6
    num_steps = 100,
    dt        = 0.02,
    snr       = 0.05,
    end_tol   = 0.1,
    num_sims  = 20_000,
)
    k_m  = snr / (16 * η * dt)
    τ    = 1.0 / (4 * η * k_m)
    γ_t  = snr / 8 * (1 - η) / η / dt   # = 0 when η = 1

    xi = sin(θ_i);  zi = cos(θ_i)
    xf = sin(θ_f);  zf = cos(θ_f)

    return Params(Ω, η, γ, k_m, τ, γ_t, θ_i, θ_f, xi, zi, xf, zf,
                  num_steps, dt, snr, end_tol, num_sims)
end


# ============================================================
# § 2.  STOCHASTIC TRAJECTORY SIMULATION
# ============================================================

"""
    trajectory_sme(p::Params) -> (x::Vector, z::Vector, record::Vector)

Simulate a single stochastic quantum trajectory using the discrete stochastic
master equation (SME) with a Bayesian update scheme.

At each time step the algorithm:
  1. Rotates the Bloch vector by the Rabi drive (unitary step).
  2. Draws a stochastic homodyne measurement outcome.
  3. Updates the quantum state via Bayes' rule conditioned on the outcome.

This corresponds to Eq. (3)/(4) of Naghiloo et al. (2017), discretized.
The state is parametrised by the Bloch vector (x, z) in the x–z plane.

Returns
-------
x, z     : Bloch-vector components at each time step
record   : measurement record (homodyne signal) at each time step
"""
function trajectory_sme(p::Params)
    x      = Vector{Float64}(undef, p.num_steps)
    z      = Vector{Float64}(undef, p.num_steps)
    record = Vector{Float64}(undef, p.num_steps)

    # --- Initial state ---
    x[1] = p.xi
    z[1] = p.zi

    # Generate initial measurement outcome conditioned on z[1]
    record[1] = _draw_outcome(z[1], p.snr)

    for i in 2:p.num_steps
        # --- Step 1: Rabi drive — rotate Bloch vector by Ω·dt ---
        # This implements the unitary e^{-iΩσ_y dt/2} in the rotating frame.
        xp = x[i-1] * cos(p.Ω * p.dt) - z[i-1] * sin(p.Ω * p.dt)
        zp = z[i-1] * cos(p.Ω * p.dt) + x[i-1] * sin(p.Ω * p.dt)

        # --- Step 2: Bayesian state update conditioned on measurement outcome ---
        # The update formula is a closed-form solution of the Bayesian collapse
        # for a z-measurement; see Korotkov, Phys. Rev. B 60, 5737 (1999).
        r   = record[i-1]                          # current readout value
        # New z from exponential Bayesian update (exact for projective-like step)
        num = (1.0 - zp) * exp(-r * p.snr / 2)
        den = num + (1.0 + zp) / 2 * (2 * exp(-r * p.snr / 2) - 2) + 2
        z[i] = 1.0 - 2.0 * num / den

        # New x: rescale to preserve purity at η=1; attenuate purity for η<1
        # The exp(−γ_t·dt) factor encodes decoherence from imperfect efficiency.
        purity_ratio = sqrt(max((1.0 - z[i]^2) / max(1.0 - zp^2, 1e-12), 0.0))
        x[i] = xp * purity_ratio * exp(-p.γ_t * p.dt)

        # --- Step 3: Draw next measurement outcome conditioned on updated z ---
        record[i] = _draw_outcome(z[i], p.snr)
    end

    return x, z, record
end

"""
    _draw_outcome(z::Float64, snr::Float64) -> Float64

Draw a stochastic homodyne measurement outcome conditioned on the current
z-component of the Bloch vector.

The outcome is ±1 (spin-up / spin-down) with probabilities (1±z)/2,
then Gaussian noise of variance 4/snr is added.  This models Eq. (2) of
the paper: dI_t = √(ηγ) ⟨σ_x⟩ dt + √γ ξ_t dt.
"""
function _draw_outcome(z::Float64, snr::Float64)
    # Probability of spin-up (z eigenvalue +1) is (1+z)/2
    spin = rand() < (1.0 + z) / 2 ? 1.0 : -1.0
    # Add Gaussian noise with std = sqrt(4/snr)
    return spin + randn() * sqrt(4.0 / snr)
end


# ============================================================
# § 3.  POSTSELECTION
# ============================================================

"""
    postselect(p::Params) -> (xs, zs, recs)

Generate `p.num_sims` stochastic trajectories and retain only those whose
final state falls within `p.end_tol` of the target boundary conditions
(p.xf, p.zf).

This implements the pre- and post-selection described in Section III of
Naghiloo et al. (2017): from ~10⁵ trajectories initialized at the excited
state, a sub-ensemble meeting a fixed final condition is extracted.

Returns
-------
xs   : Matrix of size (num_accepted × num_steps) — x-component trajectories
zs   : Matrix of size (num_accepted × num_steps) — z-component trajectories
recs : Matrix of size (num_accepted × num_steps) — measurement records
"""
function postselect(p::Params)
    xs_buf   = Vector{Vector{Float64}}()
    zs_buf   = Vector{Vector{Float64}}()
    recs_buf = Vector{Vector{Float64}}()

    for _ in 1:p.num_sims
        x, z, rec = trajectory_sme(p)

        # Check whether the final point lies within the postselection window
        x_end, z_end = x[end], z[end]
        if abs(z_end - p.zf) < p.end_tol / 2 && abs(x_end - p.xf) < p.end_tol / 2
            push!(xs_buf, x)
            push!(zs_buf, z)
            push!(recs_buf, rec)
        end
    end

    n = length(xs_buf)
    n == 0 && error("No trajectories accepted — widen end_tol or increase num_sims.")

    # Stack accepted trajectories into matrices (one trajectory per row)
    xs   = reduce(vcat, [x' for x in xs_buf])
    zs   = reduce(vcat, [z' for z in zs_buf])
    recs = reduce(vcat, [r' for r in recs_buf])

    return xs, zs, recs
end


# ============================================================
# § 4.  EUCLIDEAN DISTANCE AND MLP IDENTIFICATION
# ============================================================

"""
    euclidean_dist(x1, z1, x2, z2) -> Float64

Compute the combined squared Euclidean distance between two trajectories
(x1,z1) and (x2,z2) on the Bloch sphere.

    D²(i,j) = Σ_t [(x_i(t) − x_j(t))² + (z_i(t) − z_j(t))²]

This is the metric used in Naghiloo et al. (2017), Section III, to rank
trajectories by proximity to the MLP.

Note: the original Igor code had a bug here — it used allxtrajs for both
the x- and z-distance of one trajectory, giving an incorrect metric.
This implementation correctly uses x and z components for each term.
"""
function euclidean_dist(x1::AbstractVector, z1::AbstractVector,
                        x2::AbstractVector, z2::AbstractVector)
    d = 0.0
    @inbounds for t in eachindex(x1)
        d += (x1[t] - x2[t])^2 + (z1[t] - z2[t])^2
    end
    return d
end

"""
    avg_euclidean(xs, zs) -> Vector{Float64}

For each trajectory i in the ensemble, compute its average Euclidean distance
to all other trajectories:

    d̄ᵢ = (1/(M−1)) Σ_{j≠i} D²(i,j)

The trajectory with the smallest d̄ᵢ sits closest to the centre of the
ensemble density — i.e., it best approximates the most-likely path (MLP).
See Naghiloo et al. (2017), Section III.

Returns a vector `dave` of length M (number of trajectories).
"""
function avg_euclidean(xs::Matrix{Float64}, zs::Matrix{Float64})
    M    = size(xs, 1)
    dave = zeros(Float64, M)

    @inbounds for i in 1:M
        xi_row = view(xs, i, :)
        zi_row = view(zs, i, :)
        d_sum  = 0.0
        for j in 1:M
            j == i && continue
            d_sum += euclidean_dist(xi_row, zi_row, view(xs, j, :), view(zs, j, :))
        end
        dave[i] = d_sum / (M - 1)
    end

    return dave
end

"""
    extract_mlp(xs, zs, recs, dave; top_frac=0.05) -> (mlp_x, mlp_z, mlp_rec)

Identify the experimental most-likely path (MLP) by:
  1. Ranking trajectories by their average Euclidean distance `dave`.
  2. Selecting the top `top_frac` fraction (default 5%) with the smallest d̄ᵢ.
  3. Averaging those trajectories to obtain the experimental MLP.

This replicates the MLP-extraction procedure of Naghiloo et al. (2017),
Section III ("we rank the trajectories in order of increasing dᵢ and average
the top few percent").

Returns
-------
mlp_x, mlp_z : experimental MLP Bloch vector components (length num_steps)
mlp_rec      : averaged measurement record of the MLP cluster
"""
function extract_mlp(xs::Matrix{Float64}, zs::Matrix{Float64},
                     recs::Matrix{Float64}, dave::Vector{Float64};
                     top_frac::Float64 = 0.05)
    M        = length(dave)
    n_top    = max(1, round(Int, top_frac * M))   # number of top trajectories to keep

    # Indices sorted by ascending average Euclidean distance
    sorted   = sortperm(dave)
    top_idx  = sorted[1:n_top]

    # Average the top cluster
    mlp_x   = vec(mean(xs[top_idx, :],   dims=1))
    mlp_z   = vec(mean(zs[top_idx, :],   dims=1))
    mlp_rec = vec(mean(recs[top_idx, :], dims=1))

    return mlp_x, mlp_z, mlp_rec
end


# ============================================================
# § 5.  MLP EQUATIONS OF MOTION  (Theory — Hamilton's equations)
# ============================================================

"""
    fvec(θ::Float64, p::Float64, params::Params) -> (θ̇, ṗ)

Right-hand side of Hamilton's equations for the reduced stochastic Hamiltonian
h*(θ, p) in the pure-state (η=1) limit, from Appendix A of Naghiloo et al.
(2017), Eq. (A3):

    h*(θ, p) = p[−Ω + r*(1−cosθ)/√τ − γ sinθ] − r* sinθ/√τ − r*²/2 + γ(1−cosθ)/2

where the optimal readout (maximising h over r) is:

    r*(θ, p) = −√γ [p(cosθ − 1) + sinθ]      [from ∂h/∂r = 0]

Hamilton's equations give:
    θ̇ = ∂h/∂p = −sinθ · r*/τ + Ω
    ṗ = −∂h/∂θ = (p − (1+p²) sinθ cosθ) / τ

where τ = 1/(4η k_m) is the measurement collapse time.

Note: the original Igor code for `pthetdot` was correct; the `thetdot` line
was also correct but used an inconsistent sign convention for Ω relative
to the rotation direction used in the simulation.  Both are kept consistent
here with the caustics paper.
"""
function fvec(θ::Float64, pθ::Float64, params::Params)
    # Optimal readout r* = cos(θ) − pθ·sin(θ)  [Appendix A, below Eq. A3]
    r_star  = cos(θ) - pθ * sin(θ)

    # θ̇ from ∂h*/∂p  [Eq. A7a simplified for 2D case]
    θ_dot   = -sin(θ) * r_star / params.τ + params.Ω

    # ṗ from −∂h*/∂θ  [Eq. A7b — corrected form from the paper]
    pθ_dot  = (pθ - (1.0 + pθ^2) * sin(θ) * cos(θ)) / params.τ

    return θ_dot, pθ_dot
end

"""
    rk4_step(θ, pθ, dt, params) -> (θ_new, pθ_new)

Single fourth-order Runge-Kutta step advancing (θ, pθ) by dt.

The standard RK4 update is:
    k1 = f(y)
    k2 = f(y + dt/2 · k1)
    k3 = f(y + dt/2 · k2)
    k4 = f(y + dt  · k3)
    y_new = y + (dt/6)(k1 + 2k2 + 2k3 + k4)

The original Igor code had a bug: the weights were (2,4,2,1)/6 instead of
(1,2,2,1)/6.  This is corrected here.
"""
function rk4_step(θ::Float64, pθ::Float64, dt::Float64, params::Params)
    # k1 — slope at current point
    k1θ, k1p = fvec(θ, pθ, params)

    # k2 — slope at midpoint using k1 estimate
    k2θ, k2p = fvec(θ + dt/2 * k1θ,  pθ + dt/2 * k1p,  params)

    # k3 — slope at midpoint using k2 estimate
    k3θ, k3p = fvec(θ + dt/2 * k2θ,  pθ + dt/2 * k2p,  params)

    # k4 — slope at endpoint using k3 estimate
    k4θ, k4p = fvec(θ + dt * k3θ,    pθ + dt * k3p,    params)

    # Weighted combination — standard RK4 coefficients (1,2,2,1)/6
    θ_new  = θ  + dt/6 * (k1θ + 2k2θ + 2k3θ + k4θ)
    pθ_new = pθ + dt/6 * (k1p + 2k2p + 2k3p + k4p)

    return θ_new, pθ_new
end

"""
    rk4(θ0, pθ0, params; num_steps=nothing, dt=nothing) -> (θs, pθs, xs, zs)

Integrate the MLP equations of motion forward from initial conditions
(θ₀, p₀) using fourth-order Runge-Kutta.

Returns the full trajectory in both (θ, p) phase space and Bloch-sphere
coordinates (x = sin θ, z = cos θ), following the convention of Appendix A.

Parameters
----------
θ0, pθ0   : initial angle and momentum (initial point on the Lagrange manifold)
params     : Params struct
num_steps  : override number of steps (defaults to params.num_steps)
dt         : override time step (defaults to params.dt)
"""
function rk4(θ0::Float64, pθ0::Float64, params::Params;
             num_steps::Union{Int,Nothing} = nothing,
             dt::Union{Float64,Nothing}   = nothing)

    N  = something(num_steps, params.num_steps)
    Δt = something(dt, params.dt)

    θs  = Vector{Float64}(undef, N)
    pθs = Vector{Float64}(undef, N)

    θs[1]  = θ0
    pθs[1] = pθ0

    for i in 2:N
        θs[i], pθs[i] = rk4_step(θs[i-1], pθs[i-1], Δt, params)
    end

    # Convert polar angle to Bloch-sphere Cartesian coordinates
    # Convention from Appendix A: x = sin(θ), z = cos(θ)
    xs = sin.(θs)
    zs = cos.(θs)

    return θs, pθs, xs, zs
end


# ============================================================
# § 6.  BISECTION: FIND INITIAL MOMENTUM FOR TARGET FINAL ANGLE
# ============================================================

"""
    bisect_momentum(θ0, θ_f_target, p_lo, p_hi, params;
                    tol=1e-4, max_iter=200) -> p0_found

Find the initial momentum p₀ ∈ (p_lo, p_hi) such that the RK4-integrated MLP
starting at (θ₀, p₀) reaches a final angle θ_f_target (mod 2π) within
tolerance `tol`.

This solves the boundary-value problem for the MLP, as described in
Section III of Naghiloo et al. (2017): different initial momenta p₀ on the
Lagrange manifold reach different final states, and we seek those that match
the desired postselection.

When multiple solutions exist (i.e., quantum caustics are present), this
bisection finds *one* solution.  To find multiple most-likely paths (MMLPs),
sweep p₀ over a wide range and detect sign changes in the residual separately
(see the Lagrange manifold analysis in Section IV of the paper).

Returns the found p₀, or throws an error if no root is bracketed.
"""
function bisect_momentum(θ0::Float64, θ_f_target::Float64,
                         p_lo::Float64, p_hi::Float64, params::Params;
                         tol::Float64   = 1e-4,
                         max_iter::Int  = 200)

    # Residual function: how far the final angle is from the target
    function residual(p_init)
        _, _, _, zs = rk4(θ0, p_init, params)
        θ_final = acos(clamp(zs[end], -1.0, 1.0))
        return mod(θ_final, 2π) - mod(θ_f_target, 2π)
    end

    f_lo = residual(p_lo)
    f_hi = residual(p_hi)

    # Check that the root is bracketed
    if f_lo * f_hi > 0
        error("No sign change in [p_lo, p_hi] = [$p_lo, $p_hi]. " *
              "The target final angle may not be reachable from this bracket. " *
              "Try widening the search range or sweeping p₀ manually.")
    end

    p_mid = (p_lo + p_hi) / 2.0
    for _ in 1:max_iter
        f_mid = residual(p_mid)
        abs(f_mid) < tol && break

        if f_lo * f_mid < 0
            p_hi = p_mid
            f_hi = f_mid
        else
            p_lo = p_mid
            f_lo = f_mid
        end
        p_mid = (p_lo + p_hi) / 2.0
    end

    return p_mid
end


# ============================================================
# § 7.  STOCHASTIC HAMILTONIAN (CONSERVATION-LAW DIAGNOSTIC)
# ============================================================

"""
    stochastic_H(x_traj, z_traj, rec, params) -> H_t::Vector

Compute the stochastic Hamiltonian H(t) along a given trajectory.

For the true MLP, H is conserved (constant in time) because h* is
time-independent (Naghiloo et al. 2017, after Eq. 7).  Checking whether
H(t) ≈ const is therefore a diagnostic of how close a candidate experimental
MLP is to the true theoretical MLP.

The Hamiltonian is evaluated in the reduced (θ, p) coordinates:
    p(t)  = (x(t) − r(t)) / z(t)           [from optimal readout r* = x − p·z]
    H(t)  = p·ṙ·z/τ − (r² − 2r·z + 1)/(2τ)

where r(t) is the measurement record.

Note: this form is the pure-state (η=1) simplification of Eq. (7).
"""
function stochastic_H(x_traj::Vector{Float64}, z_traj::Vector{Float64},
                      rec::Vector{Float64}, params::Params)
    N    = length(x_traj)
    H_t  = Vector{Float64}(undef, N)

    for i in 1:N
        x, z, r = x_traj[i], z_traj[i], rec[i]

        # Infer momentum from the optimal readout relation: r* = x - p·z  →  p = (x-r)/z
        p = abs(z) > 1e-10 ? (x - r) / z : 0.0

        # Stochastic Hamiltonian h* evaluated at (θ,p) using the current record r
        # (Appendix A, Eq. A3 with r substituted for r*)
        H_t[i] = p * (r * z / params.τ) - (r^2 - 2*r*z + 1.0) / (2*params.τ)
    end

    return H_t
end


# ============================================================
# § 8.  MASTER PIPELINE
# ============================================================

"""
    run_mlp(params::Params; top_frac=0.05, p0_bracket=(-5.0, 5.0))
        -> NamedTuple

Full simulation pipeline, replicating the analysis of Naghiloo et al. (2017):

  1. Generate `params.num_sims` stochastic trajectories.
  2. Postselect on the final boundary condition.
  3. Compute average Euclidean distances.
  4. Extract the experimental MLP (top `top_frac` fraction).
  5. Integrate the theoretical MLP via RK4 using the momentum inferred from
     the experimental MLP.
  6. Evaluate the stochastic Hamiltonian along the experimental MLP as a
     conservation-law diagnostic.

Returns a NamedTuple with fields:
  - `xs`, `zs`, `recs`  : all postselected trajectories (matrices)
  - `dave`              : average Euclidean distances (vector)
  - `mlp_x`, `mlp_z`   : experimental MLP (vectors)
  - `mlp_rec`           : experimental MLP measurement record
  - `theory_x`, `theory_z` : theoretical MLP from RK4 (vectors)
  - `theory_θ`, `theory_p`  : MLP in phase space
  - `H_t`               : stochastic Hamiltonian along experimental MLP
  - `p0_used`           : initial momentum used for RK4

# Keyword arguments
- `top_frac`    : fraction of trajectories used to average the MLP (default 0.05)
- `p0_bracket`  : (lo, hi) search range for bisection on initial momentum
"""
function run_mlp(params::Params;
                 top_frac   :: Float64          = 0.05,
                 p0_bracket :: Tuple{Float64,Float64} = (-5.0, 5.0))

    println("Step 1/5: Simulating $(params.num_sims) trajectories...")
    xs, zs, recs = postselect(params)
    n_accepted   = size(xs, 1)
    println("         Accepted $n_accepted trajectories.")

    println("Step 2/5: Computing average Euclidean distances...")
    dave = avg_euclidean(xs, zs)

    println("Step 3/5: Extracting experimental MLP (top $(round(Int, top_frac*100))%)...")
    mlp_x, mlp_z, mlp_rec = extract_mlp(xs, zs, recs, dave; top_frac=top_frac)

    println("Step 4/5: Inferring initial momentum and integrating theoretical MLP...")
    # Infer p₀ from the experimental MLP at t=0 using r* = x − p·z
    p0_inferred = abs(mlp_z[1]) > 1e-10 ? (mlp_x[1] - mlp_rec[1]) / mlp_z[1] : 0.0
    println("         Inferred p₀ ≈ $(round(p0_inferred, digits=4))")

    # Attempt bisection to refine p₀ so the theory MLP meets the target θ_f
    p0_used = p0_inferred
    try
        p0_used = bisect_momentum(params.θ_i, params.θ_f,
                                  p0_bracket[1], p0_bracket[2], params)
        println("         Bisection found p₀ = $(round(p0_used, digits=4))")
    catch e
        @warn "Bisection failed ($(e.msg)); using inferred p₀ = $(round(p0_inferred, digits=4))"
    end

    theory_θ, theory_p, theory_x, theory_z = rk4(params.θ_i, p0_used, params)

    println("Step 5/5: Computing stochastic Hamiltonian along experimental MLP...")
    H_t = stochastic_H(mlp_x, mlp_z, mlp_rec, params)

    println("Done.  H conservation: mean=$(round(mean(H_t), digits=5)), " *
            "std=$(round(std(H_t), digits=5))  (std→0 for true MLP)")

    return (
        xs        = xs,
        zs        = zs,
        recs      = recs,
        dave      = dave,
        mlp_x     = mlp_x,
        mlp_z     = mlp_z,
        mlp_rec   = mlp_rec,
        theory_x  = theory_x,
        theory_z  = theory_z,
        theory_θ  = theory_θ,
        theory_p  = theory_p,
        H_t       = H_t,
        p0_used   = p0_used,
    )
end


# ============================================================
# § 9.  LAGRANGE MANIFOLD SWEEP  (for caustic / MMLP detection)
# ============================================================

"""
    lagrange_manifold(θ0, p0_range, params) -> (θ_finals, x_finals, z_finals)

Sweep the initial momentum p₀ over `p0_range` (a vector or range), integrating
the MLP equations forward from the fixed initial state θ₀ each time.  Collect
the final states (θ_f, x_f, z_f) as a function of p₀.

This traces out the Lagrange manifold (LM) in the final-state plane,
analogous to Fig. 4(b,c) of Naghiloo et al. (2017).  Regions where the LM
fails the vertical line test (multiple p₀ values mapping to the same θ_f)
signal the presence of quantum caustics — i.e., multiple most-likely paths
(MMLPs) connecting the same initial and final states.

Returns
-------
p0_vals   : the swept initial momenta
θ_finals  : final angle θ(T) for each p₀
x_finals  : final x = sin(θ(T)) for each p₀
z_finals  : final z = cos(θ(T)) for each p₀
"""
function lagrange_manifold(θ0::Float64, p0_range::AbstractVector,
                           params::Params)
    N        = length(p0_range)
    θ_finals = Vector{Float64}(undef, N)
    x_finals = Vector{Float64}(undef, N)
    z_finals = Vector{Float64}(undef, N)

    for (i, p0) in enumerate(p0_range)
        θs, _, xs, zs = rk4(θ0, p0, params)
        θ_finals[i]   = θs[end]
        x_finals[i]   = xs[end]
        z_finals[i]   = zs[end]
    end

    return p0_range, θ_finals, x_finals, z_finals
end

"""
    find_caustics(p0_vals, θ_finals; tol=0.1) -> Vector{Int}

Identify approximate caustic locations in a Lagrange manifold sweep by
detecting sign changes in Δθ_f/Δp₀ (i.e., where the manifold folds back).

Returns indices in `p0_vals` where the manifold changes its local monotonicity,
indicating a fold catastrophe and the onset of multiple MLP solutions.

These correspond to the caustic boundaries visible in Fig. 4(b,c) of
Naghiloo et al. (2017).
"""
function find_caustics(p0_vals::AbstractVector, θ_finals::Vector{Float64})
    N        = length(θ_finals)
    caustics = Int[]

    for i in 2:(N-1)
        # Finite-difference derivative of θ_f w.r.t. p₀
        dθ_left  = θ_finals[i]   - θ_finals[i-1]
        dθ_right = θ_finals[i+1] - θ_finals[i]

        # Sign change in slope → manifold fold → caustic
        if dθ_left * dθ_right < 0
            push!(caustics, i)
        end
    end

    return caustics
end

end  # module QuantumCaustics


# ============================================================
# § 10.  SCRIPT ENTRY POINT  (run directly with `julia quantum_caustics.jl`)
# ============================================================

using .QuantumCaustics

"""
Demonstration script.

Runs the full MLP pipeline with the default parameters from Naghiloo et al.
(2017), then performs a Lagrange manifold sweep to locate caustic regions.
Results are printed to the console.  For plotting, pass the returned `result`
and `lm` to your preferred plotting library (e.g. Plots.jl or Makie.jl).
"""
function main()
    println("="^60)
    println("Quantum Caustics — MLP Simulation")
    println("Naghiloo et al., Phys. Rev. A 96, 053807 (2017)")
    println("="^60)

    # --- Build parameter set (all defaults from the paper) ---
    params = Params(
        Ω         = 0.9 * 2π,     # Rabi frequency (MHz → μs⁻¹), paper value
        η         = 1.0,           # Pure-state limit (paper exp: η = 0.45)
        γ         = 1.42,          # Fluorescence rate (μs⁻¹), paper value
        θ_i       = π,             # Start: excited state (z = −1)
        # Final boundary ≈ {z=−0.3, x=−0.6} as in Fig. 2 of the paper
        θ_f       = π - asin(0.3),
        num_steps = 100,
        dt        = 0.02,          # Total time T = 100 × 0.02 = 2.0 μs
        snr       = 0.05,
        end_tol   = 0.1,
        num_sims  = 20_000,
    )

    println("\nParameters:")
    println("  Ω/2π       = $(round(params.Ω / (2π), digits=3)) μs⁻¹")
    println("  η          = $(params.η)")
    println("  τ (meas.)  = $(round(params.τ, digits=4)) μs")
    println("  T (total)  = $(round(params.num_steps * params.dt, digits=2)) μs")
    println("  θ_i        = $(round(params.θ_i, digits=3)) rad  →  z=$(round(params.zi,digits=3))")
    println("  θ_f        = $(round(params.θ_f, digits=3)) rad  →  z=$(round(params.zf,digits=3)), x=$(round(params.xf,digits=3))")
    println()

    # --- Run full MLP pipeline ---
    result = run_mlp(params; top_frac=0.05, p0_bracket=(-8.0, 8.0))

    println("\nExperimental MLP  (x, z)  at selected time steps:")
    time_axis = range(0, step=params.dt, length=params.num_steps)
    for i in [1, 25, 50, 75, 100]
        i = min(i, params.num_steps)
        @printf("  t=%.2f μs : x=%.4f, z=%.4f\n",
                time_axis[i], result.mlp_x[i], result.mlp_z[i])
    end

    println("\nTheoretical MLP  (x, z)  at selected time steps:")
    for i in [1, 25, 50, 75, 100]
        i = min(i, params.num_steps)
        @printf("  t=%.2f μs : x=%.4f, z=%.4f\n",
                time_axis[i], result.theory_x[i], result.theory_z[i])
    end

    println("\nStochastic Hamiltonian conservation check along experimental MLP:")
    @printf("  H mean = %.5f  (should be constant for true MLP)\n", mean(result.H_t))
    @printf("  H std  = %.5f  (→ 0 as MLP quality improves)\n",     std(result.H_t))

    # --- Lagrange manifold sweep ---
    println("\n" * "="^60)
    println("Lagrange manifold sweep (detecting caustics)...")
    p0_range      = range(-4.0, 4.0, length=400)
    p0v, θ_f, xf, zf = lagrange_manifold(params.θ_i, collect(p0_range), params)
    caustic_idxs  = find_caustics(p0v, θ_f)

    println("  Number of fold catastrophes detected: $(length(caustic_idxs))")
    if !isempty(caustic_idxs)
        println("  Caustic locations (p₀ values):")
        for idx in caustic_idxs
            @printf("    p₀ ≈ %.4f  →  θ_f ≈ %.4f rad\n", p0v[idx], θ_f[idx])
        end
    else
        println("  No caustics detected in this p₀ range / evolution time.")
        println("  Try longer T or different boundary conditions.")
    end

    println("\nAll data is available in `result` and `lm` for plotting.")
    println("See README.md for plotting instructions.")

    return result, (p0=p0v, θ_f=θ_f, xf=xf, zf=zf, caustics=caustic_idxs)
end

# Printf is part of Julia's standard library
using Printf

result, lm = main()
