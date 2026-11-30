module DopplerSimulation

include("com_heating_simulation.jl")
using .COMHeatingSimulation: build_oxsmooth_profiles
using .COMHeatingSimulation.EntanglingGateLindblad: spin_J_set, ld_param, default_omegas_m
using LinearAlgebra
using OrdinaryDiffEq

export integrate_gate, calibrate_force, simulate_windows, cubic_value

function gate_profiles(t_pulse)
    _, oldfreq = build_oxsmooth_profiles(t_pulse)
    ramp = .05*t_pulse-200e-9
    amp(t) = sinpi(clamp(min(t,t_pulse-t)/ramp,0,1)/2)
    freq(t) = oldfreq(t)/.9
    return amp, freq
end


"""Evaluate SciPy CubicSpline coefficients without extrapolating."""
function cubic_value(t, times, coefficients)
    times[1] <= t <= times[end] || throw(DomainError(t, "outside displacement record"))
    k = clamp(searchsortedlast(times, t), 1, length(times) - 1)
    x = t - times[k]
    return ((coefficients[1, k] * x + coefficients[2, k]) * x + coefficients[3, k]) * x + coefficients[4, k]
end

"""
Exact driven-oscillator evolution in first-order LD and the motional RWA.
H/ℏ = S[h(t)a† + h*(t)a], S = Jz1 + Jz2. This is the force
Hamiltonian used by gate_simulation.jl's echoed trajectory solver, with
h = -i f w exp(-i ψ + i φ). The RF echo reverses S in loop 2.

The Magnus series terminates: U = R_y(π)⊗R_y(π) D(Sα) exp(i θ S²).
Integrate dα/dt = -i h and dθ/dt = Im(α* dα/dt). No Fock truncation.
Optical fields are off during the echo; φ uses wall time across its gap.
Nominal interaction-picture beat phase ψ resets between loops, as in the
existing trajectory simulations. The measured phase is never reset.
"""
function integrate_gate(phase; force_scale = 1.0, t_pulse = 47.24e-6,
                        t_echo = 60e-6, reltol = 1e-10, abstol = 1e-12,
                        max_step_s = 20e-9, single_loop = false)
    t_pulse > 0 && t_echo >= 0 && max_step_s > 0 || throw(ArgumentError("invalid timing"))
    amp, freq = gate_profiles(t_pulse)
    # Dimensionless local time u = t/T; force_scale = f_peak*T.
    state = zeros(4)  # Re α, Im α, θ, ψ
    for loop in 1:(single_loop ? 1 : 2)
        offset = (loop - 1) * (t_pulse + t_echo)
        sign = loop == 1 ? 1.0 : -1.0
        state[4] = 0.0
        function rhs!(du, u, p, local_time)
            elapsed = local_time * t_pulse
            dalpha = -sign * force_scale * amp(elapsed) * cis(-u[4] + phase(offset + elapsed))
            du[1] = real(dalpha)
            du[2] = imag(dalpha)
            du[3] = u[1] * imag(dalpha) - u[2] * real(dalpha)
            du[4] = 2pi * freq(elapsed)
            return nothing
        end
        sol = solve(ODEProblem(rhs!, state, (0.0, 1.0)), Tsit5();
                    reltol, abstol, dtmax = max_step_s / t_pulse,
                    save_everystep = false)
        sol.retcode == ReturnCode.Success || error("Doppler integration failed: $(sol.retcode)")
        state = copy(sol.u[end])
    end
    return complex(state[1], state[2]), state[3]
end

"""Calibrate once, without noise, to θ = -π/4 per half (total -π/2)."""
function calibrate_force(; t_pulse = 47.24e-6, max_step_s = 20e-9)
    _, theta = integrate_gate(t -> 0.0; t_pulse, max_step_s, single_loop = true)
    theta < 0 || error("Unexpected geometric-phase orientation")
    return sqrt((-pi / 4) / theta)
end

function internal_state(alpha, theta, psi0, projections, echo)
    amplitudes = psi0 .* cis.(theta .* projections.^2)
    overlap = exp.(-0.5 * abs2(alpha) .* (projections .- transpose(projections)).^2)
    rho = (amplitudes * amplitudes') .* overlap
    return echo * rho * echo'
end

"""Simulate a batch of windows from one common-displacement record."""
function simulate_windows(times, coefficients, starts;
                          wavelength = 859e-9 / sqrt(2), t_pulse = 47.24e-6,
                          t_echo = 60e-6, max_step_s = 20e-9)
    total = 2t_pulse + t_echo
    all(t -> times[1] <= t && t + total <= times[end], starts) ||
        throw(ArgumentError("a sampled gate window exceeds its record"))
    force = calibrate_force(; t_pulse, max_step_s)
    jx, jy, jz = spin_J_set(2.5)
    vectors = eigen(Hermitian(jx)).vectors
    psi0 = kron(vectors[:, 1], vectors[:, 1])
    single_echo = exp(-im * pi * jy)
    echo = kron(single_echo, single_echo)
    m = real.(diag(kron(jz, Matrix{ComplexF64}(I, 6, 6)) + kron(Matrix{ComplexF64}(I, 6, 6), jz)))
    alpha0, theta0 = integrate_gate(t -> 0.0; force_scale = force, t_pulse, t_echo, max_step_s)
    ideal = echo * (psi0 .* cis.(-pi / 2 .* m.^2))
    # Calibration defines the exact clean target. Use its analytic phase rather
    # than numerical θ0: a ~1e-10 phase error contaminates the much smaller
    # postselected error through coherences between code and flagged subspaces.
    reference = ideal / norm(ideal)
    clean_rho = internal_state(alpha0, theta0, psi0, m, echo)
    rhos = Array{ComplexF64}(undef, 36, 36, length(starts))
    alphas = ComplexF64[]
    thetas = Float64[]
    for (k, start) in enumerate(starts)
        x0 = cubic_value(start, times, coefficients)
        phase = t -> 2pi / wavelength * (cubic_value(start + t, times, coefficients) - x0)
        alpha, theta = integrate_gate(phase; force_scale = force, t_pulse, t_echo, max_step_s)
        rhos[:, :, k] = internal_state(alpha, theta, psi0, m, echo)
        push!(alphas, alpha)
        push!(thetas, theta)
    end
    # f_peak = η Ω_peak/2. Match the requested 859 nm also in η.
    eta = ld_param(default_omegas_m[:c]) * 860 / 859
    return rhos, reference, ideal, clean_rho, alphas, thetas, force, 2force / (t_pulse * eta), alpha0, theta0
end

end # module
