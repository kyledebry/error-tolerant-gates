module GateSimulation

include("EntanglingGateLindblad.jl")
using .EntanglingGateLindblad
using LinearAlgebra
using OrdinaryDiffEq
include("full_ld3.jl")
include("rid_oold.jl")
include("com_heating_channel.jl")

export simulate_phase_space_trajectories
export calibrate_rabi_frequency
export run_lindblad_simulation
export run_heating_sweep

"""
Compute pulse amplitude and detuning profiles for shaped and rectangular gates.
"""
function build_pulse_profiles(
    pulse_type::Symbol,
    t_gate::Real;
    frac_ramp::Real = 0.075,
    delta_g_max::Real = 15.0,
    delta_g_min::Real = 2.0,
)
    if pulse_type == :rect
        amp_prof = t -> 1.0
        freq_prof = t -> 1.0
        return amp_prof, freq_prof
    elseif pulse_type in (:shaped, :oxsmooth)
        # Sin^2 amplitude ramp
        amp_prof = t -> begin
            t_ramp = frac_ramp * t_gate
            if t < t_ramp
                return sinpi(t / (2 * t_ramp))^2
            elseif t > (t_gate - t_ramp)
                return sinpi((t_gate - t) / (2 * t_ramp))^2
            else
                return 1.0
            end
        end

        # Frequency profile with edge plateaus and cubic adiabatic middle
        freq_prof = t -> begin
            t_ramp = frac_ramp * t_gate
            middle_duration = t_gate - 2.0 * t_ramp
            if middle_duration <= 0
                return delta_g_max
            end
            tau_d = middle_duration / 2.0
            if t <= t_ramp || t >= (t_gate - t_ramp)
                return delta_g_max
            else
                t_mid = t - t_ramp
                t_eff = t_mid <= tau_d ? t_mid : (middle_duration - t_mid)
                t_clamped = clamp(t_eff, 0.0, tau_d)
                j = 3
                b = 1.0 / (delta_g_max^j)
                gterm = t_clamped / 2.0 - tau_d / (4.0 * pi) * sin(2.0 * pi * t_clamped / tau_d)
                c = (2.0 / tau_d) * (1.0 / (delta_g_min^j) - 1.0 / (delta_g_max^j))
                return (b + c * gterm)^(-1.0 / j)
            end
        end

        return amp_prof, freq_prof
    else
        error("Unsupported pulse_type: $pulse_type")
    end
end

"""
Simulate the 11 motional circular trajectories in (x, p) phase space
for two ions with J=5/2 (N_int=6) in 1st order Lamb-Dicke regime.
"""
function simulate_phase_space_trajectories(
    t_gate::Real,
    n_cutoff::Int;
    pulse_type::Symbol = :rect,
    ld_order = 1,
    n_save::Int = 500,
    frac_ramp::Real = 0.075,
    delta_g_max::Real = 15.0,
    delta_g_min::Real = 2.0,
)
    g = EntanglingGate(t_gate, :c, :full, 6, n_cutoff)
    g.ld_order = ld_order
    amp_prof, freq_prof = build_pulse_profiles(
        pulse_type,
        t_gate;
        frac_ramp = frac_ramp,
        delta_g_max = delta_g_max,
        delta_g_min = delta_g_min,
    )
    g.amp_profile = amp_prof
    g.freq_profile = freq_prof
    if pulse_type in (:shaped, :oxsmooth)
        cache_temp = EntanglingGateLindblad._build_cache(g, 0.0, t_gate / g.timescale; freq_phase_samples = 4097)
        tlist_temp = range(0.0, t_gate / g.timescale, length = 4097)
        dt_temp = step(tlist_temp)
        w_temp = [amp_prof(t * g.timescale) for t in tlist_temp]
        psi_temp = [cache_temp.freq_phase_integral(t) for t in tlist_temp]
        s1_temp = cumsum(w_temp .* cos.(psi_temp)) .* dt_temp
        s2_temp = cumsum(w_temp .* sin.(psi_temp)) .* dt_temp
        A_int = sum(w_temp .* sin.(psi_temp) .* s1_temp .- w_temp .* cos.(psi_temp) .* s2_temp) * dt_temp
        f0_sim = sqrt(pi / (4.0 * max(1e-12, A_int)))
        eta_c = g.etas[:c]
        g.rabi = 2.0 * f0_sim / (eta_c * g.timescale)
    else
        g.rabi = gate_time_to_rabi(g, g.t_gate; logical = true)
    end

    sol = compute_final_state(g; n_save = n_save)
    traj_dict = generate_trajectories(g, sol; plot = false)

    # Trajectories are grouped by M = (5/2 - z1) + (5/2 - z2) = 5 - (z1 + z2) in [-5, +5]
    grouped_trajectories = Dict{Int, Dict{String, Vector{Float64}}}()
    t_list = collect(range(0.0, t_gate; length = length(sol.u)))

    for z1 in 0:5, z2 in 0:5
        M = 5 - (z1 + z2)
        if !haskey(grouped_trajectories, M)
            tr = traj_dict[(z1, z2)]
            grouped_trajectories[M] = Dict(
                "x" => tr[:x],
                "p" => tr[:p],
                "t" => t_list,
            )
        end
    end

    return grouped_trajectories
end

"""
Calibrate Rabi frequency for a target gate duration and pulse shape in the zero-noise limit.
"""
function calibrate_rabi_frequency(
    t_gate::Real,
    n_cutoff::Int;
    pulse_type::Symbol = :rect,
    frac_ramp::Real = 0.075,
    delta_g_max::Real = 15.0,
    delta_g_min::Real = 2.0,
)
    g = EntanglingGate(t_gate, :c, :full, 6, n_cutoff)
    g.ld_order = 1
    amp_prof, freq_prof = build_pulse_profiles(
        pulse_type,
        t_gate;
        frac_ramp = frac_ramp,
        delta_g_max = delta_g_max,
        delta_g_min = delta_g_min,
    )
    g.amp_profile = amp_prof
    g.freq_profile = freq_prof
    g.rabi = gate_time_to_rabi(g, g.t_gate; logical = true)

    sol = compute_final_state(g; logical = true, n_save = 2)
    infid = compute_infidelity(g, sol; logical = true)
    return g.rabi, 1.0 - infid
end

"""
Run a single Lindblad simulation with arbitrary dissipative / decoherence channels.
Returns the reduced internal density matrix (36x36 ComplexF64).
"""
function run_lindblad_simulation(
    t_gate::Real,
    n_cutoff::Int;
    gamma_heating::Real = 0.0,
    gamma_dephasing::Real = 0.0,
    S0_amp_noise::Real = 0.0,
    pulse_type::Symbol = :rect,
    ld_order = 1,
    n_save::Int = 200,
    reltol::Real = 1e-7,
    abstol::Real = 1e-7,
)
    g = EntanglingGate(t_gate, :c, :full, 6, n_cutoff)
    g.ld_order = ld_order
    amp_prof, freq_prof = build_pulse_profiles(pulse_type, t_gate)
    g.amp_profile = amp_prof
    g.freq_profile = freq_prof
    g.rabi = gate_time_to_rabi(g, g.t_gate; logical = true)

    sol = compute_final_state_lindblad(
        g;
        gamma_heating = Float64(gamma_heating),
        gamma_dephasing = Float64(gamma_dephasing),
        S0_amp_noise = Float64(S0_amp_noise),
        logical = true,
        n_save = n_save,
        reltol = Float64(reltol),
        abstol = Float64(abstol),
        progress = false,
    )

    d = 36 * n_cutoff
    rho_final = reshape(Array(sol.u[end]), d, d)
    rho_int = _reduced_internal_density_from_rho(rho_final, 6, n_cutoff)
    return rho_int
end

"""
Sweep over an array of heating rates (quanta/s) and return the resulting reduced internal density matrices.
"""
function run_heating_sweep(
    t_gate::Real,
    n_cutoff::Int,
    heating_rates::Vector{Float64};
    gamma_dephasing::Real = 0.0,
    S0_amp_noise::Real = 0.0,
    pulse_type::Symbol = :rect,
    ld_order = 1,
    reltol::Real = 1e-7,
    abstol::Real = 1e-7,
)
    n_samples = length(heating_rates)
    rhos = Array{ComplexF64, 3}(undef, 36, 36, n_samples)
    for (idx, gamma_h) in enumerate(heating_rates)
        rho_int = run_lindblad_simulation(
            t_gate,
            n_cutoff;
            gamma_heating = gamma_h,
            gamma_dephasing = gamma_dephasing,
            S0_amp_noise = S0_amp_noise,
            pulse_type = pulse_type,
            ld_order = ld_order,
            n_save = 2,
            reltol = reltol,
            abstol = abstol,
        )
        rhos[:, :, idx] = rho_int
    end
    return rhos
end

"""
Simulate two-loop echoed phase space trajectories for all 11 collective spin states
M in {-5, ..., +5} to arbitrary Lamb-Dicke expansion order (e.g. ld_order=1 or ld_order=3).
Returns a Dict mapping M -> Dict("x" => x, "p" => p, "t" => t).
"""
function simulate_oold_trajectories(
    t_pulse::Real = 4.724e-5,
    n_cutoff::Int = 25;
    ld_order::Int = 3,
    n_pts::Int = 500,
    frac_ramp::Real = 0.05,
    delta_g_max::Real = 9.0,
    delta_g_min::Real = 1.2,
)
    timescale = 1e-6
    t_sim = t_pulse / timescale

    amp_prof, freq_prof = build_pulse_profiles(
        :oxsmooth,
        t_pulse;
        frac_ramp = frac_ramp,
        delta_g_max = delta_g_max,
        delta_g_min = delta_g_min,
    )

    tlist = range(0.0, t_sim, length = 4097)
    dt = step(tlist)
    delta_g_func = t -> freq_prof(t * timescale)
    delta_vals = [delta_g_func(t) for t in tlist]
    delta_g0 = 2.0 * pi / t_sim
    psi_vals = delta_g0 .* cumsum(delta_vals) .* dt
    w_vals = [amp_prof(t * timescale) for t in tlist]
    s1 = cumsum(w_vals .* cos.(psi_vals)) .* dt
    s2 = cumsum(w_vals .* sin.(psi_vals)) .* dt
    A_int = sum(w_vals .* sin.(psi_vals) .* s1 .- w_vals .* cos.(psi_vals) .* s2) * dt
    f0_sim = sqrt(pi / (4.0 * max(1e-12, A_int)))

    eta_c = EntanglingGateLindblad.ld_param(EntanglingGateLindblad.default_omegas_m[:c])

    a = EntanglingGateLindblad.destroy_dense(n_cutoff)
    adag = a'
    xop = a + adag
    pop = im * (adag - a)

    t_save = range(0.0, t_sim, length = n_pts)
    total_pts = 2 * n_pts - 1
    t_real_total = range(0.0, 2.0 * t_pulse, length = total_pts)

    trajs = Dict{Int, Dict{String, Vector{Float64}}}()

    for M in -5:5
        if M == 0
            trajs[0] = Dict(
                "x" => zeros(Float64, total_pts),
                "p" => zeros(Float64, total_pts),
                "t" => collect(t_real_total),
            )
            continue
        end

        function get_H(t, sign_val)
            idx = clamp(floor(Int, t / dt) + 1, 1, length(tlist) - 1)
            frac = (t - tlist[idx]) / dt
            psi_t = psi_vals[idx] + frac * (psi_vals[idx + 1] - psi_vals[idx])
            w_t = amp_prof(t * timescale)

            A_op = exp(-im * psi_t) * adag - exp(im * psi_t) * a
            X = im * eta_c * A_op

            if ld_order == 1
                op = -X / eta_c
            else
                error("Use the full LD3 propagator for higher-order evolution")
            end

            return sign_val * M * f0_sim * w_t * op
        end

        if ld_order == 3
            phase_at = t -> begin
                idx = clamp(floor(Int, t/dt)+1, 1, length(tlist)-1)
                frac = (t-tlist[idx])/dt
                psi_vals[idx] + frac*(psi_vals[idx+1]-psi_vals[idx])
            end
            sol1, sol2 = full_ld3_loops(n_cutoff, eta_c,
                EntanglingGateLindblad.default_omegas_m[:c]*timescale,
                2*f0_sim/eta_c, t -> amp_prof(t*timescale), phase_at, t_sim, M;
                n_pts=n_pts)
        else
            f_loop1(psi, pars, t) = (-im) * (get_H(t, +1.0) * psi)
            psi0 = zeros(ComplexF64, n_cutoff)
            psi0[1] = 1.0
            prob1 = OrdinaryDiffEq.ODEProblem(f_loop1, psi0, (0.0, t_sim))
            sol1 = OrdinaryDiffEq.solve(prob1, OrdinaryDiffEq.Tsit5(); saveat = t_save, reltol = 1e-8, abstol = 1e-8)

            f_loop2(psi, pars, t) = (-im) * (get_H(t, -1.0) * psi)
            prob2 = OrdinaryDiffEq.ODEProblem(f_loop2, sol1.u[end], (0.0, t_sim))
            sol2 = OrdinaryDiffEq.solve(prob2, OrdinaryDiffEq.Tsit5(); saveat = t_save, reltol = 1e-8, abstol = 1e-8)
        end

        x1 = [real((u' * (xop * u))[1]) for u in sol1.u]
        p1 = [real((u' * (pop * u))[1]) for u in sol1.u]
        x2 = [real((u' * (xop * u))[1]) for u in sol2.u[2:end]]
        p2 = [real((u' * (pop * u))[1]) for u in sol2.u[2:end]]

        trajs[M] = Dict(
            "x" => vcat(x1, x2),
            "p" => vcat(p1, p2),
            "t" => collect(t_real_total),
        )
    end

    return trajs
end

"""
Compute the logical gate fidelity at 1st order and 3rd order in the Lamb-Dicke expansion,
and return the fidelity drop (OOLD error).
For the two-loop echoed OxSmooth gate, compare the reduced spin state with
the ideal geometric-phase target, retaining both motional overlap and spin phase.
"""
function compute_oold_gate_fidelities(
    t_gate::Real = 4.724e-5,
    n_cutoff::Int = 80;
    pulse_type::Symbol = :oxsmooth,
    frac_ramp::Real = 0.05,
    delta_g_max::Real = 9.0,
    delta_g_min::Real = 1.2,
    com_frequency_hz::Real = EntanglingGateLindblad.default_omegas_m[:c] / (2pi),
)
    if pulse_type == :oxsmooth
        timescale = 1e-6
        t_pulse = t_gate <= 5e-5 ? t_gate : t_gate / 2.0
        t_sim = t_pulse / timescale

        amp_prof, freq_prof = build_pulse_profiles(
            :oxsmooth,
            t_pulse;
            frac_ramp = frac_ramp,
            delta_g_max = delta_g_max,
            delta_g_min = delta_g_min,
        )

        tlist = range(0.0, t_sim, length = 4097)
        dt = step(tlist)
        delta_g_func = t -> freq_prof(t * timescale)
        delta_vals = [delta_g_func(t) for t in tlist]
        delta_g0 = 2.0 * pi / t_sim
        psi_vals = delta_g0 .* cumsum(delta_vals) .* dt
        w_vals = [amp_prof(t * timescale) for t in tlist]
        s1 = cumsum(w_vals .* cos.(psi_vals)) .* dt
        s2 = cumsum(w_vals .* sin.(psi_vals)) .* dt
        A_int = sum(w_vals .* sin.(psi_vals) .* s1 .- w_vals .* cos.(psi_vals) .* s2) * dt
        f0_sim = sqrt(pi / (4.0 * max(1e-12, A_int)))
        eta_c = EntanglingGateLindblad.ld_param(2pi * com_frequency_hz)

        a = EntanglingGateLindblad.destroy_dense(n_cutoff)
        adag = a'

        function run_m(M, ld)
            if M == 0
                ket0 = zeros(ComplexF64, n_cutoff)
                ket0[1] = 1
                return ket0
            end
            if ld == 3
                phase_at = t -> begin
                    idx = clamp(floor(Int, t/dt)+1, 1, length(tlist)-1)
                    frac = (t-tlist[idx])/dt
                    psi_vals[idx] + frac*(psi_vals[idx+1]-psi_vals[idx])
                end
                _, final = full_ld3_loops(n_cutoff, eta_c,
                    2pi*com_frequency_hz*timescale, 2*f0_sim/eta_c,
                    t -> amp_prof(t*timescale), phase_at, t_sim, M)
                return final.u[end]
            end
            function get_H(t, sign_val)
                idx = clamp(floor(Int, t / dt) + 1, 1, length(tlist) - 1)
                frac = (t - tlist[idx]) / dt
                psi_t = psi_vals[idx] + frac * (psi_vals[idx + 1] - psi_vals[idx])
                w_t = amp_prof(t * timescale)
                A_op = exp(-im * psi_t) * adag - exp(im * psi_t) * a
                X = im * eta_c * A_op
                op = -X / eta_c  # Only the LD1 reference reaches this branch.
                return sign_val * M * f0_sim * w_t * op
            end
            f1(psi, pars, t) = (-im) * (get_H(t, +1.0) * psi)
            psi0 = zeros(ComplexF64, n_cutoff)
            psi0[1] = 1.0
            prob1 = OrdinaryDiffEq.ODEProblem(f1, psi0, (0.0, t_sim))
            sol1 = OrdinaryDiffEq.solve(prob1, OrdinaryDiffEq.Tsit5(); reltol = 1e-8, abstol = 1e-8)

            f2(psi, pars, t) = (-im) * (get_H(t, -1.0) * psi)
            prob2 = OrdinaryDiffEq.ODEProblem(f2, sol1.u[end], (0.0, t_sim))
            sol2 = OrdinaryDiffEq.solve(prob2, OrdinaryDiffEq.Tsit5(); reltol = 1e-8, abstol = 1e-8)
            return sol2.u[end]
        end

        # Binomial weights for the |00>_L state across collective projection M in {-5, ..., +5}
        probs = Dict{Int, Float64}()
        for z1 in 0:5, z2 in 0:5
            M = 5 - (z1 + z2)
            w = (binomial(5, z1) * binomial(5, z2)) / 1024.0
            probs[M] = get(probs, M, 0.0) + w
        end

        function spin_fidelity(ld)
            # Project onto exp(-iπ S²/2)|--⟩x, then trace the motion.
            projected_motion = zeros(ComplexF64, n_cutoff)
            for M in -5:5
                projected_motion .+= probs[M] * cis(pi / 2 * M^2) .* run_m(M, ld)
            end
            return clamp(real(dot(projected_motion, projected_motion)), 0.0, 1.0)
        end
        fid1 = spin_fidelity(1)
        fid3 = spin_fidelity(3)
        delta_fid = fid1 - fid3
        infid1 = 1.0 - fid1
        infid3 = 1.0 - fid3

        return (
            fid_ld1 = fid1,
            infid_ld1 = infid1,
            fid_ld3 = fid3,
            infid_ld3 = infid3,
            delta_fid = delta_fid,
        )
    else
        g1 = EntanglingGate(t_gate, :c, :full, 6, n_cutoff)
        g1.ld_order = 1
        g1.amp_profile, g1.freq_profile = build_pulse_profiles(pulse_type, t_gate)
        g1.rabi = gate_time_to_rabi(g1, t_gate; logical = true)
        sol1 = compute_final_state(g1; logical = true, n_save = 2)
        infid1 = compute_infidelity(g1, sol1; logical = true)
        fid1 = 1.0 - infid1

        g3 = EntanglingGate(t_gate, :c, :full, 6, n_cutoff)
        g3.ld_order = 3
        g3.amp_profile, g3.freq_profile = build_pulse_profiles(pulse_type, t_gate)
        g3.rabi = g1.rabi
        sol3 = compute_final_state(g3; logical = true, n_save = 2)
        infid3 = compute_infidelity(g3, sol3; logical = true)
        fid3 = 1.0 - infid3

        delta_fid = fid1 - fid3
        return (
            fid_ld1 = fid1,
            infid_ld1 = infid1,
            fid_ld3 = fid3,
            infid_ld3 = infid3,
            delta_fid = delta_fid,
        )
    end
end

end # module GateSimulation
