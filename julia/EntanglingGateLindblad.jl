module EntanglingGateLindblad

using LinearAlgebra
using Statistics
using OrdinaryDiffEq
using ProgressLogging
using Logging

const HAS_SENSITIVITY = try
    @eval using SciMLSensitivity
    @eval using Zygote
    true
catch
    false
end

const HAS_CUDA = try
    @eval using CUDA
    true
catch
    false
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Physical constants & unit shorthands
# ═══════════════════════════════════════════════════════════════════════════════
const i   = 1im
const ns  = 1e-9
const us  = 1e-6
const ms  = 1e-3
const MHz = 1 / us
const KHz = 1 / ms
const THz = 1e12
const Hz  = 1.0

const amu  = 1.6605390689252e-27
const hbar = 6.626e-34 / (2 * pi)
const nm   = 1e-9

const omega_c = 2 * pi * 1.801 * MHz
const default_omegas_m = Dict(:c => omega_c, :s => sqrt(3) * omega_c)

"""Lamb-Dicke parameter."""
function ld_param(omega_m::Real; n_ions::Int = 2)
    m   = 39.96259085022 * amu
    z0  = sqrt(hbar / (2 * n_ions * m * omega_m))
    wvl = 860 * nm
    kz  = (2 * pi / wvl) * sqrt(2)
    return z0 * kz
end

"""Dense annihilation operator."""
function destroy_dense(n::Int)
    a = zeros(ComplexF64, n, n)
    for k in 2:n
        a[k - 1, k] = sqrt(k - 1)
    end
    return a
end

"""Computational basis ket with 1-based index."""
function basis_dense(n::Int, idx::Int)
    v = zeros(ComplexF64, n)
    v[idx] = 1
    return v
end

# ═══════════════════════════════════════════════════════════════════════════════
#  EntanglingGate struct
# ═══════════════════════════════════════════════════════════════════════════════
mutable struct EntanglingGate
    t_gate::Float64
    m::Symbol
    spacing::Symbol
    N_int::Int
    n_cutoff::Int

    timescale::Float64
    fm::Bool
    RWA::Bool
    include_LS::Bool
    ld_order::Union{Int, Symbol}

    amp_profile::Function
    freq_profile::Function
    delta_omega_func::Function   # motional-frequency fluctuation δω(t) in rad/s (physical time)

    rabi::Union{Nothing, Float64}
    detuning::Union{Nothing, Float64}

    t0::Float64
    init_fock::Int
    Deltaphi::Float64
    initial_phase::Float64

    delta_z::Float64
    delta_m::Float64

    mJ0::Float64
    mJ1::Float64

    omegas_m::Dict{Symbol, Float64}
    etas::Dict{Symbol, Float64}
    sgn::Dict{Symbol, Int}

    ion_force_scale_1::Float64
    ion_force_scale_2::Float64

    use_gpu::Bool
end

function EntanglingGate(
    t_gate::Real,
    m::Symbol,
    spacing::Symbol,
    N_int::Integer,
    N_cutoff::Integer = 20;
    timescale::Real = us,
    initial_phase::Real = 0.0,
    ion_force_scale_1::Real = 1.0,
    ion_force_scale_2::Real = 1.0,
    use_gpu::Bool = false,
)
    eta_c = ld_param(default_omegas_m[:c])
    etas  = Dict(:c => eta_c, :s => eta_c * (3^(-0.25)))
    return EntanglingGate(
        float(t_gate), m, spacing, Int(N_int), Int(N_cutoff),
        float(timescale), false, false, false, :inf,
        t -> 1.0, t -> 1.0, t -> 0.0, nothing, nothing,
        0.0, 1, -pi / 2, float(initial_phase), 0.0, 0.0, 0.5, -0.5,
        copy(default_omegas_m), etas, Dict(:c => +1, :s => -1),
        float(ion_force_scale_1), float(ion_force_scale_2), use_gpu,
    )
end

function update_etas!(g::EntanglingGate, new_omega_m::Real)
    eta_c  = ld_param(new_omega_m)
    g.etas = Dict(:c => eta_c, :s => eta_c * (3^(-0.25)))
    return g
end

function _to_device(g::EntanglingGate, A)
    if g.use_gpu
        if !HAS_CUDA || !CUDA.functional()
            error("GPU requested but CUDA.jl is unavailable or no functional CUDA device was found.")
        end
        return CUDA.CuArray(A)
    end
    return A
end

function _dense_spin_ops(N_int::Int)
    j = (N_int - 1) / 2
    mvals = collect(j:-1:-j)

    Jp = zeros(ComplexF64, N_int, N_int)
    @inbounds for (idx, m) in enumerate(mvals)
        if idx > 1
            Jp[idx - 1, idx] = sqrt(j * (j + 1) - m * (m + 1))
        end
    end

    Jm = Jp'
    Jx = (Jp + Jm) / 2
    Jy = (Jp - Jm) / (2i)
    Jz = Matrix(Diagonal(ComplexF64.(mvals)))
    return Jx, Jy, Jz
end

function _logical_yplus_state(N_int::Int)
    j = (N_int - 1) / 2
    _, Jy, _ = _dense_spin_ops(N_int)
    eig = eigen(Hermitian(Jy))
    idx = argmax(real.(eig.values))
    v = ComplexF64.(eig.vectors[:, idx])

    # Fix global phase for deterministic output.
    k = argmax(abs.(v))
    v .*= exp(-i * angle(v[k]))
    return v / norm(v)
end

function _logical_internal_initial_state(g::EntanglingGate)
    if g.N_int != 6
        error("Logical initial state helper is only defined for N_int = 6.")
    end
    yplus = _logical_yplus_state(g.N_int)
    return kron(yplus, yplus)
end

function _logical_internal_ideal_state(g::EntanglingGate)
    if g.N_int != 6
        error("Logical ideal state helper is only defined for N_int = 6.")
    end
    _, _, Jz = _dense_spin_ops(g.N_int)
    Iint = Matrix{ComplexF64}(I, g.N_int, g.N_int)
    A = kron(Jz, Iint) + kron(Iint, Jz)
    Uzz = exp((-i * pi / 2) .* (A * A))
    psi0_int = _logical_internal_initial_state(g)
    psi_int = Uzz * psi0_int
    return psi_int / norm(psi_int)
end

function logical_initial_state(g::EntanglingGate)
    psi_int = _logical_internal_initial_state(g)
    psi_mot = basis_dense(g.n_cutoff, g.init_fock)
    psi = kron(psi_int, psi_mot)
    return psi / norm(psi)
end

function logical_ideal_final_state(g::EntanglingGate)
    psi_int = _logical_internal_ideal_state(g)
    psi_mot = basis_dense(g.n_cutoff, g.init_fock)
    psi = kron(psi_int, psi_mot)
    return psi / norm(psi)
end

function _default_psi0(g::EntanglingGate; logical::Bool = false)
    if logical && g.N_int == 6
        return logical_initial_state(g)
    end

    psi_int = zeros(ComplexF64, g.N_int)
    psi_int .= 1 / sqrt(g.N_int)
    psi_mot = basis_dense(g.n_cutoff, g.init_fock)
    psi     = kron(kron(psi_int, psi_int), psi_mot)
    return psi / norm(psi)
end

function _base_scales(g::EntanglingGate)
    t_gate = g.t_gate / g.timescale
    eta    = g.etas[g.m]
    J      = (g.N_int - 1) / 2
    Omega  = isnothing(g.rabi)     ? 2 * pi / (eta * t_gate) * sqrt(2 / (2 * J + 1)) : g.rabi     * g.timescale
    delta_g = isnothing(g.detuning) ? (2 * pi / t_gate)                                 : g.detuning * g.timescale
    return Omega, delta_g
end

"""
Build a fast lookup for

    ∫₀ᵗ freq_profile(τ) dτ

using a uniform-grid cumulative trapezoidal rule with O(1) linear interpolation.
The returned closure is allocation-free and intended for tight RHS loops.
"""
function _build_freq_phase_integral(
    g::EntanglingGate,
    t_start::Real,
    t_stop::Real;
    n_samples::Int = 40970,
)
    t_lo = min(0.0, float(t_start))
    t_hi = max(0.0, float(t_stop))
    if t_hi <= t_lo
        return t -> 0.0
    end

    n_grid = max(n_samples, 2)
    dt = (t_hi - t_lo) / (n_grid - 1)

    vals  = zeros(Float64, n_grid)
    integ = zeros(Float64, n_grid)
    @inbounds for k in 1:n_grid
        tk = t_lo + (k - 1) * dt
        vals[k] = float(g.freq_profile(tk * g.timescale))
    end
    @inbounds for k in 2:n_grid
        integ[k] = integ[k - 1] + 0.5 * (vals[k - 1] + vals[k]) * dt
    end

    x0 = (0.0 - t_lo) / dt + 1
    i0 = clamp(floor(Int, x0), 1, n_grid - 1)
    f0 = x0 - i0
    int0 = integ[i0] + f0 * (integ[i0 + 1] - integ[i0])

    function phase_int(t::Real)
        tt = clamp(float(t), t_lo, t_hi)
        x = (tt - t_lo) / dt + 1
        i = clamp(floor(Int, x), 1, n_grid - 1)
        f = x - i
        int_t = integ[i] + f * (integ[i + 1] - integ[i])
        return int_t - int0
    end

    return phase_int
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Displacement operator
# ═══════════════════════════════════════════════════════════════════════════════
function _compute_disp(g::EntanglingGate, cache, t, omega_m, eta)
    motional_phase = omega_m * t
    alpha = i * eta * exp(i * motional_phase)
    if g.ld_order == :inf
        error("ld_order = :inf requires exact displacement support; set finite ld_order.")
    elseif g.ld_order == 1
        disp = @. alpha * cache.adag - conj(alpha) * cache.a
        if g.include_LS
            disp .+= cache.Imot
        end
        return disp
    else
        ld   = g.ld_order::Int
        X    = @. alpha * cache.adag - conj(alpha) * cache.a
        out  = g.include_LS ? copy(cache.Imot) : zero(cache.Imot)
        Xpow = copy(cache.Imot)
        inv_fact = 1.0
        for n in 1:ld
            Xpow = Xpow * X
            inv_fact /= n
            out .+= inv_fact .* Xpow
        end
        return out
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Build cache (shared by pure-state & Lindblad solvers)
# ═══════════════════════════════════════════════════════════════════════════════
function _build_cache(
    g::EntanglingGate,
    t_start::Real,
    t_stop::Real;
    freq_phase_samples::Int = 4097,
)
    N = g.N_int
    n = g.n_cutoff
    J = (N - 1) / 2

    Iint = Matrix{ComplexF64}(I, N * N, N * N)
    Imot = Matrix{ComplexF64}(I, n, n)
    a    = destroy_dense(n)
    adag = a'
    # Diagonal of n̂ = a†a in the Fock basis: n̂|k⟩ = k|k⟩
    n_op_diag = ComplexF64.(0:n - 1)

    varphi2 = g.spacing == :full ? 2 * pi : pi
    coeffs  = ComplexF64[]
    for z1 in 0:(N - 1)
        for z2 in 0:(N - 1)
            coeff = g.ion_force_scale_1 * (J - z1) +
                    g.ion_force_scale_2 * g.sgn[g.m] * (J - z2) * exp(i * varphi2)
            push!(coeffs, ComplexF64(coeff))
        end
    end

    Iint = _to_device(g, Iint)
    Imot = _to_device(g, Imot)
    a    = _to_device(g, a)
    adag = _to_device(g, adag)
    freq_phase_integral = _build_freq_phase_integral(g, t_start, t_stop; n_samples = freq_phase_samples)

    return (
        N         = N,
        n         = n,
        Iint      = Iint,
        Imot      = Imot,
        a         = a,
        adag      = adag,
        coeffs    = coeffs,
        n_op_diag = _to_device(g, n_op_diag),
        freq_phase_integral = freq_phase_integral,
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
#  H|ψ⟩  (pure-state, unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
function _Hpsi(g::EntanglingGate, cache, psi::AbstractVector, t, p::AbstractVector)
    Omega0, delta_g0 = _base_scales(g)
    Omega   = Omega0 * p[1]
    delta_g = delta_g0 * p[2]

    omega_m = (g.omegas_m[g.m] + g.delta_m) * g.timescale
    eta     = g.etas[g.m]
    int_phase = delta_g * cache.freq_phase_integral(t)
    phase   = g.Deltaphi + g.initial_phase - (omega_m * t + int_phase)
    amp     = g.amp_profile(t * g.timescale)

    pref_scalar = amp * (Omega / 2) * exp(i * phase)
    pref_vec    = _to_device(g, pref_scalar .* cache.coeffs)

    N2  = cache.N * cache.N
    Psi = reshape(psi, cache.n, N2)

    disp = _compute_disp(g, cache, t, omega_m, eta)

    disp_Psi  = disp  * Psi
    dispd_Psi = disp' * Psi

    result_mat = disp_Psi  .* transpose(pref_vec) .+
                 dispd_Psi .* transpose(conj.(pref_vec))

    # Motional frequency fluctuation: δω(t) · (I_int ⊗ n̂) |ψ⟩
    # g.delta_omega_func takes physical time (s) and returns rad/s.
    # Multiply by g.timescale to convert to simulation time units.
    delta_omega_sim = g.delta_omega_func(t * g.timescale) * g.timescale
    result_mat .+= delta_omega_sim .* (cache.n_op_diag .* Psi)

    return vec(result_mat)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Batched  H·ρ  and  -i[H, ρ]   (for the Lindblad solver)
#
#  Instead of calling _Hpsi d times per column, we reshape ρ to
#  (n, N²·d) and do TWO n×(N²·d) matmuls, then scale by prefactors.
#  This gives H·ρ in one shot.  ρ·H = (H·ρ†)†  (H Hermitian).
# ═══════════════════════════════════════════════════════════════════════════════

"""
Compute  H · M  where M is a d×d matrix, using the same displacement /
prefactor structure as _Hpsi but batched over all d columns at once.

M_in:  (d, d) matrix    →    H_M_out:  (d, d) matrix
"""
function _H_times_mat!(
    H_M::AbstractMatrix,        # output, d×d, overwritten
    g::EntanglingGate,
    cache,
    M::AbstractMatrix,          # input,  d×d
    t::Real,
    p::AbstractVector,
    disp_M_buf::AbstractMatrix,
    dispd_M_buf::AbstractMatrix,
)
    Omega0, delta_g0 = _base_scales(g)
    Omega   = Omega0 * p[1]
    delta_g = delta_g0 * p[2]

    omega_m = (g.omegas_m[g.m] + g.delta_m) * g.timescale
    eta     = g.etas[g.m]
    int_phase = delta_g * cache.freq_phase_integral(t)
    phase   = g.Deltaphi + g.initial_phase - (omega_m * t + int_phase)
    amp     = g.amp_profile(t * g.timescale)

    pref_scalar = amp * (Omega / 2) * exp(i * phase)
    pref_vec    = _to_device(g, pref_scalar .* cache.coeffs)  # length N²

    N2 = cache.N * cache.N
    n  = cache.n
    d  = N2 * n

    disp = _compute_disp(g, cache, t, omega_m, eta)
    disp_dag = disp'

    return _H_times_mat_precomputed!(
        H_M,
        cache,
        M,
        pref_vec,
        disp,
        disp_dag,
        disp_M_buf,
        dispd_M_buf,
    )
end

function _H_times_mat_precomputed!(
    H_M::AbstractMatrix,
    cache,
    M::AbstractMatrix,
    pref_vec::AbstractVector,
    disp::AbstractMatrix,
    disp_dag,
    disp_M_buf::AbstractMatrix,
    dispd_M_buf::AbstractMatrix,
)
    N2 = cache.N * cache.N
    n  = cache.n
    d  = N2 * n

    # Reshape M (d, d) → (n, N²·d): treat all d columns as extra "batch" columns
    # grouped into N² internal blocks.
    # Layout of a d-vector:  index = mot + n*(int-1),  mot ∈ 1:n, int ∈ 1:N²
    # So each column of M, reshaped to (n, N²), has the same structure as _Hpsi.
    # Stacking d columns gives (n, N²*d).
    M_3d   = reshape(M, n, N2, d)           # (n, N², d)
    M_flat = reshape(M_3d, n, N2 * d)       # (n, N²·d)

    mul!(disp_M_buf, disp, M_flat)         # (n, N²·d)
    mul!(dispd_M_buf, disp_dag, M_flat)    # (n, N²·d)

    # Reshape back to (n, N², d) to apply per-internal-index prefactors
    disp_M_3d  = reshape(disp_M_buf,  n, N2, d)
    dispd_M_3d = reshape(dispd_M_buf, n, N2, d)

    # Scale internal index k by pref_vec[k] (forward) and conj(pref_vec[k]) (adjoint)
    # and sum the two contributions.
    out_3d = reshape(H_M, n, N2, d)
    @inbounds for k in 1:N2
        pk  = pref_vec[k]
        pkc = conj(pk)
        for j in 1:d
            @simd for m in 1:n
                out_3d[m, k, j] = pk * disp_M_3d[m, k, j] + pkc * dispd_M_3d[m, k, j]
            end
        end
    end

    return H_M
end

"""
Compute  -i [H, ρ]  =  -i (H·ρ  -  ρ·H)   in-place into `out`.
"""
function _commutator_rhs!(
    out::AbstractMatrix,      # d×d, overwritten with -i[H,ρ]
    g::EntanglingGate,
    cache,
    rho::AbstractMatrix,      # d×d
    t::Real,
    p::AbstractVector,
    H_rho_buf::AbstractMatrix,  # d×d workspace
    rhoH_buf::AbstractMatrix,   # d×d workspace (stores H·ρ†)
    rho_dag_buf::AbstractMatrix, # d×d workspace (stores ρ†)
    disp_Hrho_buf::AbstractMatrix,
    dispd_Hrho_buf::AbstractMatrix,
    disp_rhoH_buf::AbstractMatrix,
    dispd_rhoH_buf::AbstractMatrix,
)
    Omega0, delta_g0 = _base_scales(g)
    Omega   = Omega0 * p[1]
    delta_g = delta_g0 * p[2]

    omega_m = (g.omegas_m[g.m] + g.delta_m) * g.timescale
    eta     = g.etas[g.m]
    int_phase = delta_g * cache.freq_phase_integral(t)
    phase   = g.Deltaphi + g.initial_phase - (omega_m * t + int_phase)
    amp     = g.amp_profile(t * g.timescale)

    pref_scalar = amp * (Omega / 2) * exp(i * phase)
    pref_vec    = _to_device(g, pref_scalar .* cache.coeffs)
    disp        = _compute_disp(g, cache, t, omega_m, eta)
    disp_dag    = disp'

    # Batched matmul path for both H·ρ and H·ρ†.
    _H_times_mat_precomputed!(
        H_rho_buf,
        cache,
        rho,
        pref_vec,
        disp,
        disp_dag,
        disp_Hrho_buf,
        dispd_Hrho_buf,
    )
    rho_dag_buf .= rho'
    _H_times_mat_precomputed!(
        rhoH_buf,
        cache,
        rho_dag_buf,
        pref_vec,
        disp,
        disp_dag,
        disp_rhoH_buf,
        dispd_rhoH_buf,
    )

    d = size(rho, 1)
    @inbounds for j in 1:d
        for k in 1:d
            out[k, j] = (-i) * (H_rho_buf[k, j] - conj(rhoH_buf[j, k]))
        end
    end
    return out
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Motional dephasing dissipator   D[√γ n̂] ρ
#
#  For L = √γ · (I_int ⊗ n̂),  where n̂ = a†a :
#
#    D[L]ρ = γ ( n̂ ρ n̂  -  ½ { n̂², ρ } )
#
#  n̂ is diagonal in the Fock basis with entries 0, 1, …, n-1.
#  Working block-by-block  (blocks are n×n, labelled by internal indices):
#
#    D_block[i,j]  =  γ · block[i,j] · [ nᵢ nⱼ  -  ½(nᵢ² + nⱼ²) ]
#                  =  -γ/2 · (nᵢ - nⱼ)² · block[i,j]
#
#  This is a pure element-wise scaling —  O(d²) per step, no matmuls.
# ═══════════════════════════════════════════════════════════════════════════════

"""
Precompute the n×n element-wise dephasing-rate matrix

    rates[i,j] = -γ_sim / 2 · (i-1 - (j-1))²

so that the dissipator on each n×n motional block is  rates .* block.
`gamma_sim` is γ already converted to simulation time units.
"""
function _motional_dephasing_rates(n_cutoff::Int, gamma_sim::Float64)
    ns = collect(0:n_cutoff - 1)                        # 0-based Fock indices
    diff2 = (ns .- ns') .^ 2                            # (nᵢ - nⱼ)²
    return ComplexF64.(-gamma_sim / 2 .* diff2)          # n×n
end

"""
Precompute heating-rate helper matrices for

    D[√γ a†]ρ = γ(a†ρa - 1/2{aa†, ρ})

on an n×n motional block. `gamma_sim` is γ already converted to simulation
time units.
"""
function _motional_heating_helpers(n_cutoff::Int, gamma_sim::Float64)
    gain = zeros(ComplexF64, n_cutoff, n_cutoff)
    loss = zeros(ComplexF64, n_cutoff, n_cutoff)
    @inbounds for j in 1:n_cutoff
        for i in 1:n_cutoff
            # 1-based i,j correspond to Fock numbers (i-1),(j-1)
            loss[i, j] = gamma_sim * (i + j) / 2
            if i > 1 && j > 1
                gain[i, j] = gamma_sim * sqrt((i - 1) * (j - 1))
            end
        end
    end
    return gain, loss
end

"""
Apply the dephasing dissipator in-place:

    drho  +=  D[√γ n̂] ρ

using the precomputed element-wise rate matrix.  Runs in O(d²).
"""
function _apply_dephasing_dissipator!(
    drho::AbstractMatrix,       # d×d, accumulated in-place
    rho::AbstractMatrix,        # d×d
    deph_rates::AbstractMatrix, # n×n precomputed rates
    N2::Int,
    n::Int,
)
    @inbounds for b in 1:N2
        c_start = (b - 1) * n
        for a in 1:N2
            r_start = (a - 1) * n
            for j in 1:n
                cj = c_start + j
                for ii in 1:n
                    ri = r_start + ii
                    drho[ri, cj] += deph_rates[ii, j] * rho[ri, cj]
                end
            end
        end
    end
    return drho
end

"""
Apply the motional heating dissipator in-place:

    drho  +=  D[√γ a†]ρ

using precomputed gain/loss helper matrices. Runs in O(d²).
"""
function _apply_heating_dissipator!(
    drho::AbstractMatrix,
    rho::AbstractMatrix,
    heat_gain::AbstractMatrix,
    heat_loss::AbstractMatrix,
    N2::Int,
    n::Int,
)
    @inbounds for b in 1:N2
        c_start = (b - 1) * n
        for a in 1:N2
            r_start = (a - 1) * n
            for j in 1:n
                cj = c_start + j
                for ii in 1:n
                    ri = r_start + ii
                    drho[ri, cj] -= heat_loss[ii, j] * rho[ri, cj]
                    if ii > 1 && j > 1
                        drho[ri, cj] += heat_gain[ii, j] * rho[ri - 1, cj - 1]
                    end
                end
            end
        end
    end
    return drho
end

"""
Apply the classical motional-frequency fluctuation commutator in-place:

    drho += -i [δω(t) n̂, ρ]

where n̂ is diagonal in the Fock basis and δω(t) is already in simulation-time
units. This is an element-wise O(d²) update over motional blocks.
"""
function _apply_classical_freq_noise_commutator!(
    drho::AbstractMatrix,
    rho::AbstractMatrix,
    n_op_diag::AbstractVector,
    N2::Int,
    n::Int,
    delta_omega_sim,
)
    @inbounds for b in 1:N2
        c_start = (b - 1) * n
        for a in 1:N2
            r_start = (a - 1) * n
            for j in 1:n
                nj = n_op_diag[j]
                cj = c_start + j
                for ii in 1:n
                    ri = r_start + ii
                    drho[ri, cj] += (-i) * delta_omega_sim * (n_op_diag[ii] - nj) * rho[ri, cj]
                end
            end
        end
    end
    return drho
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Partial traces
# ═══════════════════════════════════════════════════════════════════════════════

"""Trace over motional DOF from a pure-state vector (existing, unchanged)."""
function _reduced_internal_density(psi::AbstractVector, N_int::Int, n_cutoff::Int)
    Psi = reshape(psi, n_cutoff, N_int * N_int)
    return Psi' * Psi
end

"""Trace over motional DOF from a full density matrix ρ (d×d → N²×N²)."""
function _reduced_internal_density_from_rho(
    rho::AbstractMatrix,
    N_int::Int,
    n_cutoff::Int,
)
    N2 = N_int^2
    n  = n_cutoff
    rho_int = zeros(eltype(rho), N2, N2)
    @inbounds for b in 1:N2
        c0 = (b - 1) * n
        for a in 1:N2
            r0 = (a - 1) * n
            s  = zero(eltype(rho))
            for k in 1:n
                # With rho = |psi><psi| in column-major vec convention, this
                # index ordering reproduces Psi' * Psi from the pure-state path.
                s += rho[c0 + k, r0 + k]
            end
            rho_int[a, b] = s
        end
    end
    return rho_int
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Pure-state Schrödinger solver (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
function compute_final_state(
    g::EntanglingGate;
    p::AbstractVector = [1.0, 1.0],
    psi0 = nothing,
    logical::Bool = false,
    n_save::Int     = 2000,
    freq_phase_samples::Int = 4097,
    reltol::Float64 = 1e-7,
    abstol::Float64 = 1e-7,
    solver = Tsit5(),
    progress::Bool = false,
)
    t0 = g.t0 / g.timescale
    t1 = t0 + g.t_gate / g.timescale
    cache = _build_cache(g, t0, t1; freq_phase_samples = freq_phase_samples)
    tlist = collect(range(t0, t1; length = n_save))

    psi_init_raw = isnothing(psi0) ? _default_psi0(g; logical = logical) : psi0
    arr = try psi_init_raw.data catch; psi_init_raw end
    psi_vec      = ComplexF64.(arr)
    psi_vec    .= psi_vec ./ norm(psi_vec)
    psi_init     = _to_device(g, psi_vec)

    f(psi, pars, t) = (-i) * _Hpsi(g, cache, psi, t, pars)
    f_ode = ODEFunction{false, SciMLBase.FullSpecialize}(f)
    prob = ODEProblem(f_ode, psi_init, (t0, t1), p)

    # sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP())
    sol = try
        solve(
            prob, solver;
            saveat   = tlist,
            reltol   = reltol,
            abstol   = abstol,
            # sensealg = sensealg,
            progress = progress,
        )
    catch err
        if @isdefined(FieldError) && err isa FieldError && err.fld == :autodiff
            error(
                "Selected solver is incompatible with current OrdinaryDiffEqDifferentiation version (missing :autodiff field). " *
                "Try VCABM() or Tsit5(), or update SciML packages."
            )
        end
        rethrow()
    end
    return sol
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Lindblad master-equation solver
#
#  Supports motional dephasing  L = √γ · n̂  via the O(d²)
#  element-wise dissipator.  Additional collapse operators of the same
#  form (diagonal in Fock basis, identity on internal) can be added by
#  extending the `deph_rates` matrix.
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_final_state_lindblad(g; gamma_dephasing, p, psi0, n_save, reltol, abstol)

Solve the Lindblad master equation

    dρ/dt = -i[H, ρ] + D[√γ_deph n̂]ρ + D[√γ_heat a†]ρ + D[√S₀ H(t)]ρ

where the motional collapse operator is  L = √γ · (I_int ⊗ n̂)  and the laser
amplitude-noise (RIN) collapse operator is  L = √S₀ · H(t).  The latter models
fractional drive fluctuations  H_tot = H(t) + ε(t) H(t)  whose one-sided power
spectral density is flat near DC with value S₀ = S(0).  Because the full drive
Hamiltonian H(t) is used, this automatically captures amplitude ramps and the
different coupling strengths of different transitions in higher-dimensional
internal manifolds.  `gamma_dephasing` and `gamma_heating` are in **physical
units** (Hz, i.e. 1/s); `S0_amp_noise` is in **1/Hz** (seconds).

Returns an `ODESolution` whose snapshots `sol.u[k]` are length-d²
vectors representing the vectorised density matrix at each saved time.

# Keyword arguments
- `gamma_dephasing` : dephasing rate γ in Hz  (default `1 / (40e-3)` = 25 Hz).
- `gamma_heating`   : motional heating rate (quanta/s) in Hz units (default `0.0`).
- `S0_amp_noise`    : laser amplitude-noise PSD S(0) in 1/Hz (default `0.0`).
- `p`               : `[Omega_scale, detuning_scale]`.
- `psi0`            : initial pure state (density matrix built as |ψ₀⟩⟨ψ₀|).
- `n_save`, `reltol`, `abstol` : ODE solver options.
"""
function compute_final_state_lindblad(
    g::EntanglingGate;
    gamma_dephasing::Float64 = 1.0 / (40e-3),   # Hz  (physical)
    gamma_heating::Float64   = 0.0,             # quanta/s (physical)
    S0_amp_noise::Float64    = 0.0,             # laser amplitude-noise PSD S(0) in 1/Hz (physical)
    p::AbstractVector        = [1.0, 1.0],
    psi0                     = nothing,
    rho0                     = nothing,
    logical::Bool            = false,
    n_save::Int              = 2000,
    freq_phase_samples::Int  = 4097,
    reltol::Float64          = 1e-7,
    abstol::Float64          = 1e-7,
    alg                       = Tsit5(),
    progress::Bool           = true,
    use_sensealg::Bool       = false,
)
    t0 = g.t0 / g.timescale
    t1 = t0 + g.t_gate / g.timescale
    cache = _build_cache(g, t0, t1; freq_phase_samples = freq_phase_samples)
    tlist = collect(range(t0, t1; length = n_save))

    N2 = cache.N * cache.N
    n  = cache.n
    d  = N2 * n

    # ── Initial density matrix ρ₀ ──
    if !isnothing(rho0)
        rho_init_raw = try rho0.data catch; rho0 end
        rho_init = ComplexF64.(rho_init_raw)
        rho_init = ndims(rho_init) == 2 ? rho_init : reshape(rho_init, d, d)
        tr_rho = real(tr(rho_init))
        if isfinite(tr_rho) && abs(tr_rho) > 0
            rho_init ./= tr_rho
        end
        rho0_vec = _to_device(g, vec(rho_init))
    else
        psi_init_raw = isnothing(psi0) ? _default_psi0(g; logical = logical) : psi0
        arr = try psi_init_raw.data catch; psi_init_raw end
        psi_vec      = ComplexF64.(arr)
        psi_vec    .= psi_vec ./ norm(psi_vec)

        rho_init = psi_vec * psi_vec'          # d×d
        rho0_vec = _to_device(g, vec(rho_init))    # length d²
    end

    # ── Precompute dephasing rate matrix (converted to simulation time units) ──
    gamma_sim  = gamma_dephasing * g.timescale   # dimensionless in sim time
    deph_rates = _to_device(g, _motional_dephasing_rates(n, gamma_sim))

    # ── Precompute heating helper matrices (converted to simulation time units) ──
    gamma_heat_sim = gamma_heating * g.timescale
    heat_gain_cpu, heat_loss_cpu = _motional_heating_helpers(n, gamma_heat_sim)
    heat_gain = _to_device(g, heat_gain_cpu)
    heat_loss = _to_device(g, heat_loss_cpu)

    # ── Preallocate workspace for the commutator (avoids per-step allocs) ──
    H_rho_buf = _to_device(g, zeros(ComplexF64, d, d))
    rhoH_buf  = _to_device(g, zeros(ComplexF64, d, d))
    rho_dag_buf = _to_device(g, zeros(ComplexF64, d, d))
    drho_comm2_buf = S0_amp_noise > 0 ? _to_device(g, zeros(ComplexF64, d, d)) : H_rho_buf # alias to save memory if unused

    # Buffers for batched n×(N²·d) matmuls used by H·ρ and H·ρ†.
    batch_cols = N2 * d
    disp_Hrho_buf  = _to_device(g, zeros(ComplexF64, n, batch_cols))
    dispd_Hrho_buf = _to_device(g, zeros(ComplexF64, n, batch_cols))
    disp_rhoH_buf  = _to_device(g, zeros(ComplexF64, n, batch_cols))
    dispd_rhoH_buf = _to_device(g, zeros(ComplexF64, n, batch_cols))

    function f_lindblad!(drho_v, rho_v, pars, t)
        rho  = reshape(rho_v, d, d)
        drho = reshape(drho_v, d, d)

        # -i [H, ρ]
        _commutator_rhs!(
            drho,
            g,
            cache,
            rho,
            t,
            pars,
            H_rho_buf,
            rhoH_buf,
            rho_dag_buf,
            disp_Hrho_buf,
            dispd_Hrho_buf,
            disp_rhoH_buf,
            dispd_rhoH_buf,
        )

        # Classical motional frequency fluctuation: -i[δω(t) n̂, ρ]
        # g.delta_omega_func takes physical time (s) and returns rad/s.
        delta_omega_sim = g.delta_omega_func(t * g.timescale) * g.timescale
        _apply_classical_freq_noise_commutator!(drho, rho, cache.n_op_diag, N2, n, delta_omega_sim)

        # Laser amplitude-noise (RIN) dissipator with collapse operator
        # L = √S₀ H(t):  D[√S₀ H]ρ = - (S₀/2) [H, [H, ρ]].
        if S0_amp_noise > 0
            # Compute second commutator using drho (which holds -i[H, ρ]) as input
            # out = -i[H, drho] = -i[H, -i[H, ρ]] = -[H, [H, ρ]]
            _commutator_rhs!(
                drho_comm2_buf,
                g,
                cache,
                drho,
                t,
                pars,
                H_rho_buf,
                rhoH_buf,
                rho_dag_buf,
                disp_Hrho_buf,
                dispd_Hrho_buf,
                disp_rhoH_buf,
                dispd_rhoH_buf,
            )
            # S₀ has units of 1/Hz (s); convert to simulation time units.
            S0_sim = S0_amp_noise / g.timescale
            drho .+= (S0_sim / 2) .* drho_comm2_buf
        end

        # D[√γ n̂] ρ   (element-wise, O(d²))
        _apply_dephasing_dissipator!(drho, rho, deph_rates, N2, n)

        # D[√γ a†] ρ   (motional heating)
        if gamma_heating > 0
            _apply_heating_dissipator!(drho, rho, heat_gain, heat_loss, N2, n)
        end

        return nothing
    end

    prob = ODEProblem(f_lindblad!, rho0_vec, (t0, t1), p)

    solve_kwargs = (
        saveat = tlist,
        reltol = reltol,
        abstol = abstol,
        progress = progress,
    )
    if use_sensealg
        sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP())
        sol = solve(prob, alg; solve_kwargs..., sensealg = sensealg)
    else
        sol = solve(prob, alg; solve_kwargs...)
    end
    return sol
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Ideal state helpers
# ═══════════════════════════════════════════════════════════════════════════════
function _ideal_ket_qubit(g::EntanglingGate)
    ket00 = kron(basis_dense(2, 1), basis_dense(2, 1))
    ket01 = kron(basis_dense(2, 1), basis_dense(2, 2))
    ket10 = kron(basis_dense(2, 2), basis_dense(2, 1))
    ket11 = kron(basis_dense(2, 2), basis_dense(2, 2))

    beta   = 1 / abs(g.mJ0 - g.mJ1)
    phi12  = pi / 2

    phase00 = exp(i * (2 * g.mJ0)^2           * phi12 * beta^2)
    phase01 = exp(i * (g.mJ0 + g.mJ1)^2       * phi12 * beta^2)
    phase10 = exp(i * (g.mJ0 + g.mJ1)^2       * phi12 * beta^2)
    phase11 = exp(i * (2 * g.mJ1)^2           * phi12 * beta^2)

    ket = 0.5 * (phase00 * ket00 + phase01 * ket01 + phase10 * ket10 + phase11 * ket11)
    return ket / norm(ket)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Infidelity  (updated — backwards-compatible)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_infidelity(g, sol; ideal_ket=nothing, is_density_matrix=false)

Compute infidelity  1 - ⟨ideal|ρ_int|ideal⟩.

- If `is_density_matrix = false` (default) the solution is treated as a
  pure-state trajectory  (existing behaviour).
- If `is_density_matrix = true` the solution snapshots are interpreted as
  vectorised density matrices and the motional DOF are traced out.
"""
function compute_infidelity(
    g::EntanglingGate,
    sol;
    ideal_ket = nothing,
    is_density_matrix::Bool = false,
    logical::Bool = false,
    spin_echo::Bool = false,
)
    d = g.N_int^2 * g.n_cutoff

    if isnothing(ideal_ket)
        if g.N_int == 2
            ideal_ket = _to_device(g, _ideal_ket_qubit(g))
        elseif g.N_int == 6 && logical
            ideal_ket = _to_device(g, _logical_internal_ideal_state(g))
        else
            error("Provide ideal_ket explicitly for this configuration (or set logical=true for N_int=6).")
        end

        if spin_echo
            # Conjugate
            ideal_ket = conj.(ideal_ket)
        end
    else
        ideal_ket = _to_device(g, ideal_ket)
    end

    if is_density_matrix
        rho_final = reshape(Array(sol.u[end]), d, d)
        rho_int   = _reduced_internal_density_from_rho(rho_final, g.N_int, g.n_cutoff)
    else
        psi_final = sol.u[end]
        rho_int   = _reduced_internal_density(psi_final, g.N_int, g.n_cutoff)
    end

    fid      = real((ideal_ket' * rho_int * ideal_ket)[1])
    fid_clip = clamp(fid, 0.0, 1.0)
    return 1.0 - fid_clip
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Convenience wrappers
# ═══════════════════════════════════════════════════════════════════════════════

"""
Infidelity as a differentiable scalar function of p  (pure-state, unchanged).
"""
function infidelity_from_params(
    g::EntanglingGate,
    p::AbstractVector;
    logical::Bool = false,
    kwargs...,
)
    sol = compute_final_state(g; p = p, logical = logical, kwargs...)
    return compute_infidelity(g, sol; logical = logical)
end

"""
Infidelity via Lindblad master equation as a differentiable scalar of p.
"""
function infidelity_from_params_lindblad(
    g::EntanglingGate,
    p::AbstractVector;
    gamma_dephasing::Float64 = 1.0 / (40e-3),
    logical::Bool = false,
    kwargs...,
)
    sol = compute_final_state_lindblad(g; p = p, gamma_dephasing = gamma_dephasing, logical = logical, kwargs...)
    return compute_infidelity(g, sol; is_density_matrix = true, logical = logical)
end

"""Gradient of pure-state infidelity w.r.t. p."""
function infidelity_gradient(
    g::EntanglingGate,
    p0::AbstractVector;
    logical::Bool = false,
    kwargs...,
)
    f = p -> infidelity_from_params(g, p; logical = logical, kwargs...)
    return Zygote.gradient(f, p0)[1]
end

"""Gradient of Lindblad infidelity w.r.t. p."""
function infidelity_gradient_lindblad(
    g::EntanglingGate,
    p0::AbstractVector;
    gamma_dephasing::Float64 = 1.0 / (40e-3),
    logical::Bool = false,
    kwargs...,
)
    f = p -> infidelity_from_params_lindblad(g, p; gamma_dephasing = gamma_dephasing, logical = logical, kwargs...)
    return Zygote.gradient(f, p0)[1]
end

function set_gpu!(g::EntanglingGate, flag::Bool)
    g.use_gpu = flag
    if flag && (!HAS_CUDA || !CUDA.functional())
        error("set_gpu!(..., true) requested but CUDA is not ready.")
    end
    return g
end

function gate_time_to_rabi(g::EntanglingGate, t_gate::Real; logical::Bool = false)
    eta   = g.etas[g.m]
    Omega = 2 * pi / (eta * t_gate) / sqrt(3)
    if logical && g.N_int == 6;  Omega *= sqrt(3); end
    if g.N_int == 2;             Omega *= sqrt(3)
    elseif g.N_int != 6;        error("Only N_int = 2, 6 supported.")
    end
    return Omega
end

function rabi_to_gate_time(g::EntanglingGate, Omega::Real; logical::Bool = false)
    eta    = g.etas[g.m]
    t_gate = 2 * pi / (eta * Omega) / sqrt(3)
    if logical && g.N_int == 6;  t_gate *= 3; end
    if g.N_int == 2;             t_gate *= sqrt(3)
    elseif g.N_int != 6;        error("Only N_int = 2, 6 supported.")
    end
    return t_gate
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Phase-space trajectories & visualization  (unchanged except minor cleanup)
# ═══════════════════════════════════════════════════════════════════════════════
function _load_plots()
    try
        Base.invokelatest(() -> (@eval import Plots))
    catch
        error("Plotting requires Plots.jl. Install with: using Pkg; Pkg.add(\"Plots\")")
    end
    return Base.invokelatest(() -> getfield(@__MODULE__, :Plots))
end

function _zlabels(N_int::Int)
    if N_int == 2
        return Dict(0 => "|+1/2>", 1 => "|-1/2>")
    elseif N_int == 6
        return Dict(0 => "|+5/2>", 1 => "|+3/2>", 2 => "|+1/2>",
                     3 => "|-1/2>", 4 => "|-3/2>", 5 => "|-5/2>")
    else
        return Dict(k => "|$k>" for k in 0:(N_int - 1))
    end
end

function generate_trajectories(
    g::EntanglingGate, sol;
    plot::Bool = false,
    only_diagonal_for_qudit::Bool = true,
    title::String = "",
)
    N  = g.N_int;  n = g.n_cutoff;  N2 = N * N;  nt = length(sol.u)

    a    = destroy_dense(n)
    adag = a'
    xop  = a + adag
    pop  = i * (adag - a)

    plot_data = Dict{Tuple{Int,Int}, Dict{Symbol, Vector{Float64}}}()
    labels    = _zlabels(N)

    for z1 in 0:(N-1), z2 in 0:(N-1)
        idx = z1 * N + z2 + 1
        x = zeros(Float64, nt);  p = zeros(Float64, nt)
        for t_idx in 1:nt
            psi_t = Array(sol.u[t_idx])
            Psi   = reshape(psi_t, n, N2)
            chi   = vec(Psi[:, idx])
            prob  = real(sum(abs2, chi))
            if prob > 1e-14
                x[t_idx] = real((chi' * (xop * chi))[1]) / prob
                p[t_idx] = real((chi' * (pop * chi))[1]) / prob
            end
        end
        x .= ifelse.(abs.(x) .< 1e-15, 0.0, x)
        p .= ifelse.(abs.(p) .< 1e-15, 0.0, p)
        plot_data[(z1, z2)] = Dict(:x => x, :p => p)
    end

    if plot
        plt = _load_plots()
        fig = Base.invokelatest(plt.plot; xlabel="<x>", ylabel="<p>",
                                aspect_ratio=:equal, title=title, legend=:best)
        for z1 in 0:(N-1), z2 in 0:(N-1)
            N > 2 && only_diagonal_for_qudit && z1 != z2 && continue
            tr = plot_data[(z1, z2)]
            all(iszero, tr[:x]) && all(iszero, tr[:p]) && continue
            lbl = string(labels[z1], " ⊗ ", labels[z2])
            Base.invokelatest(plt.plot!, fig, tr[:x], tr[:p]; label=lbl)
        end
        Base.invokelatest(display, fig)
    end
    return plot_data
end

function vis_disp(g::EntanglingGate, sol; plot::Bool = false)
    N  = g.N_int
    n  = g.n_cutoff
    N2 = N * N

    a    = destroy_dense(n)
    adag = a'
    xop  = a + adag
    pop  = i * (adag - a)
    x2op = xop * xop
    p2op = pop * pop

    # Extract final state and verify dimensions
    psi_final = Array(sol.u[end])
    expected_len = N2 * n
    actual_len = length(psi_final)
    
    if actual_len != expected_len
        error("Dimension mismatch: expected state vector of length $expected_len (N_int=$N, n_cutoff=$n), got $actual_len. " *
              "Ensure the solution was computed with the same gate configuration.")
    end
    
    Psi = reshape(psi_final, n, N2)

    xf = Float64[]
    pf = Float64[]
    sigma_xf = Float64[]
    sigma_pf = Float64[]
    sigma_area = Float64[]

    for z1 in 0:(N - 1)
        for z2 in 0:(N - 1)
            idx = z1 * N + z2 + 1
            chi = vec(Psi[:, idx])
            prob = real(sum(abs2, chi))

            if prob > 1e-14
                x_mean = real((chi' * (xop * chi))[1]) / prob
                p_mean = real((chi' * (pop * chi))[1]) / prob
                x2_mean = real((chi' * (x2op * chi))[1]) / prob
                p2_mean = real((chi' * (p2op * chi))[1]) / prob

                var_x = max(x2_mean - x_mean^2, 0.0)
                var_p = max(p2_mean - p_mean^2, 0.0)
                sig_x = sqrt(var_x)
                sig_p = sqrt(var_p)

                push!(xf, x_mean)
                push!(pf, p_mean)
                push!(sigma_xf, sig_x)
                push!(sigma_pf, sig_p)
                push!(sigma_area, sig_x * sig_p)
            else
                push!(xf, 0.0)
                push!(pf, 0.0)
                push!(sigma_xf, 0.0)
                push!(sigma_pf, 0.0)
                push!(sigma_area, 0.0)
            end
        end
    end

    if plot
        plt = _load_plots()

        # Plots.jl marker sizes are isotropic. Use σx·σp as a scalar spread proxy.
        marker_sizes = fill(7.0, length(sigma_area))
        sigma_min = minimum(sigma_area)
        sigma_max = maximum(sigma_area)
        if sigma_max > sigma_min + 1e-15
            marker_sizes .= 5 .+ 13 .* ((sigma_area .- sigma_min) ./ (sigma_max - sigma_min))
        end

        fig = Base.invokelatest(
            plt.scatter,
            xf,
            pf;
            xlabel = "<x>",
            ylabel = "<p>",
            aspect_ratio = :equal,
            label = "",
            title = "Final phase-space points (marker size ∝ σx·σp)",
            markersize = marker_sizes,
        )
        Base.invokelatest(plt.hline!, fig, [0.0]; color=:black, linestyle=:dash, label="")
        Base.invokelatest(plt.vline!, fig, [0.0]; color=:black, linestyle=:dash, label="")
        Base.invokelatest(display, fig)
    end
    return xf, pf
end

"""
Generate conditional motional phase-space trajectories from a Lindblad density matrix solution.

For each internal pair (z1, z2), extracts the reduced motional density matrix
and computes ⟨x⟩ = Tr(ρ_mot · x̂) and ⟨p⟩ = Tr(ρ_mot · p̂).
"""
function generate_trajectories_lindblad(
    g::EntanglingGate,
    sol;
    plot::Bool = false,
    only_diagonal_for_qudit::Bool = true,
    title::String = "",
)
    N  = g.N_int
    n  = g.n_cutoff
    N2 = N * N
    d  = N2 * n
    nt = length(sol.u)

    a    = destroy_dense(n)
    adag = a'
    xop  = a + adag
    pop  = i * (adag - a)

    plot_data = Dict{Tuple{Int,Int}, Dict{Symbol, Vector{Float64}}}()
    labels    = _zlabels(N)

    for z1 in 0:(N-1)
        for z2 in 0:(N-1)
            idx = z1 * N + z2 + 1  # internal pair index (1-based)
            x = zeros(Float64, nt)
            p = zeros(Float64, nt)

            for t_idx in 1:nt
                rho_vec = Array(sol.u[t_idx])
                rho     = reshape(rho_vec, d, d)

                # Extract the n×n motional block for this internal pair
                # Rows/cols for this internal index span (idx-1)*n+1 : idx*n
                r_start = (idx - 1) * n + 1
                r_end   = idx * n
                rho_mot = rho[r_start:r_end, r_start:r_end]  # n×n motional density matrix

                prob = real(tr(rho_mot))

                if prob > 1e-14
                    x[t_idx] = real(tr(rho_mot * xop)) / prob
                    p[t_idx] = real(tr(rho_mot * pop)) / prob
                end
            end

            x .= ifelse.(abs.(x) .< 1e-15, 0.0, x)
            p .= ifelse.(abs.(p) .< 1e-15, 0.0, p)

            plot_data[(z1, z2)] = Dict(:x => x, :p => p)
        end
    end

    if plot
        plt = _load_plots()
        fig = Base.invokelatest(
            plt.plot;
            xlabel = "<x>",
            ylabel = "<p>",
            aspect_ratio = :equal,
            title = title,
            legend = :best,
        )

        for z1 in 0:(N-1)
            for z2 in 0:(N-1)
                if N > 2 && only_diagonal_for_qudit && z1 != z2
                    continue
                end
                tr = plot_data[(z1, z2)]
                if all(iszero, tr[:x]) && all(iszero, tr[:p])
                    continue
                end
                lbl = string(labels[z1], " ⊗ ", labels[z2])
                Base.invokelatest(plt.plot!, fig, tr[:x], tr[:p]; label = lbl)
            end
        end

        Base.invokelatest(display, fig)
    end

    return plot_data
end

"""
Return final x/p points from Lindblad trajectories, and optionally plot them.
"""
function vis_disp_lindblad(g::EntanglingGate, sol; plot::Bool = false)
    N  = g.N_int
    n  = g.n_cutoff
    N2 = N * N
    d  = N2 * n

    a    = destroy_dense(n)
    adag = a'
    xop  = a + adag
    pop  = i * (adag - a)
    x2op = xop * xop
    p2op = pop * pop

    # Extract final density matrix and verify dimensions
    rho_vec_final = Array(sol.u[end])
    expected_len = d * d
    actual_len = length(rho_vec_final)
    
    if actual_len != expected_len
        error("Dimension mismatch: expected vectorized density matrix of length $(d*d) (N_int=$N, n_cutoff=$n, d=$d), got $actual_len. " *
              "Ensure the solution was computed with the same gate configuration.")
    end
    
    rho_final = reshape(rho_vec_final, d, d)

    xf_list = Float64[]
    pf_list = Float64[]
    sigma_xf = Float64[]
    sigma_pf = Float64[]
    sigma_area = Float64[]

    for z1 in 0:(N - 1)
        for z2 in 0:(N - 1)
            idx = z1 * N + z2 + 1
            r_start = (idx - 1) * n + 1
            r_end   = idx * n
            rho_mot = rho_final[r_start:r_end, r_start:r_end]

            prob = real(tr(rho_mot))
            if prob > 1e-14
                x_mean = real(tr(rho_mot * xop)) / prob
                p_mean = real(tr(rho_mot * pop)) / prob
                x2_mean = real(tr(rho_mot * x2op)) / prob
                p2_mean = real(tr(rho_mot * p2op)) / prob

                var_x = max(x2_mean - x_mean^2, 0.0)
                var_p = max(p2_mean - p_mean^2, 0.0)
                sig_x = sqrt(var_x)
                sig_p = sqrt(var_p)

                push!(xf_list, x_mean)
                push!(pf_list, p_mean)
                push!(sigma_xf, sig_x)
                push!(sigma_pf, sig_p)
                push!(sigma_area, sig_x * sig_p)
            else
                push!(xf_list, 0.0)
                push!(pf_list, 0.0)
                push!(sigma_xf, 0.0)
                push!(sigma_pf, 0.0)
                push!(sigma_area, 0.0)
            end
        end
    end

    if plot
        plt = _load_plots()

        # Plots.jl marker sizes are isotropic. Use σx·σp as a scalar spread proxy.
        marker_sizes = fill(7.0, length(sigma_area))
        sigma_min = minimum(sigma_area)
        sigma_max = maximum(sigma_area)
        if sigma_max > sigma_min + 1e-15
            marker_sizes .= 5 .+ 13 .* ((sigma_area .- sigma_min) ./ (sigma_max - sigma_min))
        end

        fig = Base.invokelatest(
            plt.scatter,
            xf_list,
            pf_list;
            xlabel = "<x>",
            ylabel = "<p>",
            aspect_ratio = :equal,
            label = "",
            title = "Final phase-space points (Lindblad, marker size ∝ σx·σp)",
            markersize = marker_sizes,
        )
        Base.invokelatest(plt.hline!, fig, [0.0]; color = :black, linestyle = :dash, label = "")
        Base.invokelatest(plt.vline!, fig, [0.0]; color = :black, linestyle = :dash, label = "")
        Base.invokelatest(display, fig)
    end

    return xf_list, pf_list
end

function spin_J_set(J::Real)
    N_int = Int(round(2 * J + 1))
    return _dense_spin_ops(N_int)
end

# ═══════════════════════════════════════════════════════════════════════════════
#  Exports
# ═══════════════════════════════════════════════════════════════════════════════
export EntanglingGate
export update_etas!
export compute_final_state
export compute_final_state_lindblad
export compute_infidelity
export infidelity_from_params
export infidelity_from_params_lindblad
export infidelity_gradient
export infidelity_gradient_lindblad
export set_gpu!
export gate_time_to_rabi, rabi_to_gate_time
export generate_trajectories, vis_disp
export ld_param, us, ms, MHz, KHz, default_omegas_m
export spin_J_set, basis_dense, destroy_dense
export _reduced_internal_density_from_rho
export _reduced_internal_density
export _motional_dephasing_rates
export generate_trajectories_lindblad, vis_disp_lindblad
export logical_initial_state, logical_ideal_final_state

end # module
