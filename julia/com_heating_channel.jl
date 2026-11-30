# Loaded inside GateSimulation, after rid_oold.jl.
# Linear spin-dependent force + electric-field diffusion is a Gaussian problem.
# Γ(D[a] + D[a†]) gives d⟨n⟩/dt = Γ, independently of the motional state.
# For a closed trajectory, tracing motion gives exp[-Γ I (M-N)^2],
# I = ∫|α(t)|²dt. The echo closes α exactly, including an open first loop.

function com_heating_geometry(t_pulse; t_echo=60e-6, phase_samples=160001,
        frac_ramp=.05, min_det=1.2, max_det=9., amplitude_advance_s=200e-9,
        detuning_sign=-1, com_frequency_hz=1.801e6)
    isodd(phase_samples) && phase_samples>=5 || throw(ArgumentError("Use an odd sample count ≥ 5"))
    amplitude, phase, _ = rid_oold_profiles(t_pulse;
        frac_ramp, min_det, max_det, amplitude_advance_s, phase_samples, detuning_sign)
    times = range(0., t_pulse/1e-6; length=phase_samples)
    dt = step(times)
    omega = 2pi*com_frequency_hz*1e-6
    # Full first-order LD force, including its counter-rotating component.
    drive = [-im*amplitude(t)*(cis(-phase(t))+cis(2omega*t+phase(t))) for t in times]
    alpha = zeros(ComplexF64, phase_samples)
    for k in 3:2:phase_samples
        alpha[k-1] = alpha[k-2]+dt/12*(5drive[k-2]+8drive[k-1]-drive[k])
        alpha[k] = alpha[k-2]+dt/3*(drive[k-2]+4drive[k-1]+drive[k])
    end
    simpson(values) = dt/3*(first(values)+last(values)+4sum(values[2:2:end-1])+2sum(values[3:2:end-2]))
    area = simpson(imag.(conj.(alpha).*drive))
    sign(area) == -detuning_sign || error("Unexpected geometric-phase orientation")
    force = sqrt(pi/(4abs(area)))
    alpha .*= force
    first_exposure = simpson(abs2.(alpha))*1e-6
    second_exposure = simpson(abs2.(alpha[end].-alpha))*1e-6
    echo_exposure = t_echo*abs2(alpha[end])
    eta = EntanglingGateLindblad.ld_param(2pi*com_frequency_hz)
    return Dict("force_per_us"=>force, "calibrated_rabi_rad_s"=>2force/(eta*1e-6),
        "geometric_phase_rad"=>2area*force^2,
        "first_loop_residual_displacement"=>abs(alpha[end]),
        "final_residual_displacement"=>0.,
        "max_displacement_per_unit_M"=>max(maximum(abs.(alpha)),maximum(abs.(alpha[end].-alpha))),
        "first_loop_exposure_s"=>first_exposure, "second_loop_exposure_s"=>second_exposure,
        "echo_exposure_s"=>echo_exposure,
        "dephasing_exposure_s"=>first_exposure+second_exposure+echo_exposure)
end

"""Independent finite-Fock master-equation check of an M,N motional block.

No Gaussian reduction is used here: integrate -i(H_M ρ-ρ H_N) and both
Lindblad dissipators, including their finite-cutoff boundary corrections.
"""
function com_heating_fock_check(t_pulse, gamma, force, M, N;
        t_echo=60e-6, n_cutoff=80, phase_samples=160001, tolerance=1e-11,
        frac_ramp=.05, min_det=1.2, max_det=9., amplitude_advance_s=200e-9,
        detuning_sign=-1, com_frequency_hz=1.801e6)
    amplitude, phase, _ = rid_oold_profiles(t_pulse;
        frac_ramp, min_det, max_det, amplitude_advance_s, phase_samples, detuning_sign)
    omega = 2pi*com_frequency_hz*1e-6
    gamma_sim = gamma*1e-6
    n = n_cutoff
    rho = zeros(ComplexF64,n,n)
    rho[1,1] = 1
    loss = [i-1+(i<n ? i : 0) for i in 1:n]
    function rhs!(du,u,loop,t)
        h = loop==0 ? 0im : loop*force*amplitude(t)*(cis(-phase(t))+cis(2omega*t+phase(t)))
        @inbounds for j in 1:n, i in 1:n
            value = -gamma_sim*(loss[i]+loss[j])/2*u[i,j]
            if i>1
                value -= im*M*h*sqrt(i-1)*u[i-1,j]
            end
            if i<n
                value -= im*M*conj(h)*sqrt(i)*u[i+1,j]
            end
            if j<n
                value += im*N*h*sqrt(j)*u[i,j+1]
            end
            if j>1
                value += im*N*conj(h)*sqrt(j-1)*u[i,j-1]
            end
            if i>1 && j>1
                value += gamma_sim*sqrt((i-1)*(j-1))*u[i-1,j-1]
            end
            if i<n && j<n
                value += gamma_sim*sqrt(i*j)*u[i+1,j+1]
            end
            du[i,j] = value
        end
        return nothing
    end
    for (loop,duration) in ((1,t_pulse),(0,t_echo),(-1,t_pulse))
        duration==0 && continue
        sol = solve(ODEProblem(rhs!,rho,(0.,duration/1e-6),loop),Tsit5();
            reltol=tolerance,abstol=tolerance/100,dtmax=pi/(8omega),
            save_everystep=false,dense=false)
        EntanglingGateLindblad.SciMLBase.successful_retcode(sol) || error("Fock check failed")
        rho = sol.u[end]
    end
    return Dict("coherence"=>tr(rho), "mean_n"=>sum((i-1)*rho[i,i] for i in 1:n),
                "top_population"=>rho[end,end])
end
