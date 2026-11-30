# Loaded within GateSimulation. Experimental detuning units refer to flat time.
function rid_oold_profiles(t_pulse; frac_ramp=.05, min_det=1.2, max_det=9.,
                           amplitude_advance_s=200e-9, phase_samples=160001,
                           detuning_sign=-1)
    duration = t_pulse/1e-6
    flat_fraction = 1-2frac_ramp
    _, freq = build_pulse_profiles(:oxsmooth, t_pulse; frac_ramp,
        delta_g_min=min_det/flat_fraction, delta_g_max=max_det/flat_fraction)
    ramp = frac_ramp*t_pulse-amplitude_advance_s
    ramp > 0 || throw(ArgumentError("Amplitude ramp must be positive"))
    # The inverse Jz² LUT makes the programmed sin² envelope a single-beam
    # intensity envelope. The cross-beam SDF scales as its square root.
    amplitude = t -> begin
        physical_t = t*1e-6
        physical_t < ramp ? sinpi(physical_t/(2ramp)) :
        physical_t > t_pulse-ramp ? sinpi((t_pulse-physical_t)/(2ramp)) : 1.
    end
    grid = range(0.,duration; length=phase_samples)
    dt = step(grid)
    values = freq.(grid .* 1e-6)
    phases = zeros(Float64, phase_samples)
    for k in 2:phase_samples
        # Experiment programs beat frequency ω_COM - δ(t).
        phases[k] = phases[k-1] + detuning_sign*pi/duration*(values[k-1]+values[k])*dt
    end
    phase = t -> begin
        index = clamp(floor(Int,t/dt)+1,1,phase_samples-1)
        fraction = (t-grid[index])/dt
        phases[index]+fraction*(phases[index+1]-phases[index])
    end
    alpha = 0im
    area = 0.
    previous = -im*amplitude(0.)*cis(-phases[1])
    for k in 2:phase_samples
        next = -im*amplitude(grid[k])*cis(-phases[k])
        increment = dt*(previous+next)/2
        area += imag(conj(alpha+increment/2)*increment)
        alpha += increment
        previous = next
    end
    unit_force = sqrt(pi/(4abs(area)))
    return amplitude, phase, unit_force
end

function simulate_rid_oold(t_pulse, rabi_rad_s; n_cutoff=80, n_pts=2001,
                          frac_ramp=.05, min_det=1.2, max_det=9.,
                          amplitude_advance_s=200e-9, phase_samples=160001,
                          tolerance=1e-10, com_frequency_hz=1.801e6, ld_orders=(1,3),
                          detuning_sign=-1, return_branches=false)
    amplitude, phase, _ = rid_oold_profiles(t_pulse;
        frac_ramp,min_det,max_det,amplitude_advance_s,phase_samples,detuning_sign)
    return propagate_oold(amplitude, phase, t_pulse/1e-6, rabi_rad_s; n_cutoff, n_pts,
        tolerance, com_frequency_hz, ld_orders, detuning_sign, return_branches)
end

order_label(order) = order isa Symbol ? String(order) : "ld$order"

"Recorded DMA waveform: times in µs, detunings in Hz (positive = below COM when ``detuning_sign`` = -1)."
function applied_drive(amp_times, amplitudes, slope_times, detuning_hz; detuning_sign=-1)
    return SampledDrive(amp_times, amplitudes, slope_times, detuning_sign * 2pi * 1e-6 .* collect(Float64, detuning_hz))
end

"Force that closes the first loop of the recorded waveform to the ideal geometric phase π/4 per unit ηΩ/2 (initial calibration guess)."
function applied_unit_force(drive::SampledDrive, duration; phase_samples=160001)
    amplitude, phase = sampled_lookup(drive)
    grid = range(0., duration; length=phase_samples)
    dt = step(grid)
    alpha, area = 0im, 0.
    previous = -im*amplitude(0.)*cis(-phase(0.))
    for k in 2:phase_samples
        next = -im*amplitude(grid[k])*cis(-phase(grid[k]))
        increment = dt*(previous+next)/2
        area += imag(conj(alpha+increment/2)*increment)
        alpha += increment
        previous = next
    end
    return sqrt(pi/(4abs(area)))
end

function simulate_applied_oold(rabi_rad_s, amp_times, amplitudes, slope_times, detuning_hz, duration;
                               detuning_sign=-1, kwargs...)
    drive = applied_drive(amp_times, amplitudes, slope_times, detuning_hz; detuning_sign)
    return propagate_oold(sampled_amplitude(drive), sampled_phase(drive), duration, rabi_rad_s;
        drive, detuning_sign, label=order_label, kwargs...)
end

function propagate_oold(amplitude, phase, duration, rabi_rad_s; n_cutoff=80, n_pts=2001,
                        tolerance=1e-10, com_frequency_hz=1.801e6, ld_orders=(1,3),
                        detuning_sign=-1, return_branches=false, drive=nothing,
                        label=identity, band_tolerance=1e-12, output_times=nothing)
    eta = EntanglingGateLindblad.ld_param(2pi*com_frequency_hz)
    grid = output_times === nothing ? range(0., duration; length=n_pts) : collect(Float64, output_times)
    a = EntanglingGateLindblad.destroy_dense(n_cutoff)
    xop, pop = a+a', im*(a'-a)
    trajectories = Dict{Any,Any}()
    metrics = Dict{Any,Any}()
    final_branches = Dict{Any,Matrix{ComplexF64}}()
    for order in ld_orders
        branches = zeros(ComplexF64,n_cutoff,11)
        norm_drift = 0.
        traces = Dict{Int,Any}()
        for M in -5:5
            first, second = full_ld3_loops(n_cutoff,eta,2pi*com_frequency_hz*1e-6,
                rabi_rad_s*1e-6,amplitude,phase,duration,-M;
                n_pts,tolerance,ld_order=order,drive,band_tolerance,output_times=grid)
            norm_drift = max(norm_drift,abs(sum(abs2,second.u[end])-1))
            branches[:,M+6] .= second.u[end]/norm(second.u[end])
            states = vcat(first.u,second.u[2:end])
            traces[-M] = Dict("x"=>[real(dot(u,xop*u))/sum(abs2,u) for u in states],
                "p"=>[real(dot(u,pop*u))/sum(abs2,u) for u in states],
                "t"=>1e-6 .* vcat(grid, duration .+ grid[2:end]))
        end
        weights = [binomial(10,j)/1024 for j in 0:10]
        projected = branches*(weights .* cis.(detuning_sign*pi/2 .* (-5:5).^2))
        fidelity = clamp(sum(abs2,projected),0.,1.)
        population = 0.
        for sign1 in (-1,1), sign2 in (-1,1)
            motion = zeros(ComplexF64,n_cutoff)
            for z1 in 0:5, z2 in 0:5
                motion .+= binomial(5,z1)*binomial(5,z2)/1024 * sign1^z1*sign2^z2 .* branches[:,11-z1-z2]
            end
            population += sum(abs2,motion)
        end
        population = clamp(population,0.,1.)
        metrics[label(order)] = Dict("fidelity"=>fidelity,"infidelity"=>1-fidelity,
            "erasure_probability"=>1-population,
            "postselected_infidelity"=>clamp(1-fidelity/population,0.,1.),
            "branch_norm_drift"=>norm_drift)
        trajectories[label(order)] = traces
        if return_branches
            final_branches[label(order)] = branches
        end
    end
    if return_branches
        return trajectories, metrics, final_branches
    end
    return trajectories, metrics
end
