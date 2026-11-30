"""
Band representation of the displacement operator in the interaction picture.

Orders 1 and 3 are the truncated expansions of X = iη(a† exp(iωt) + a exp(-iωt)),
expanded before combining it with the optical drive (cubing the Hermitian RWA force
instead changes the cubic sign/harmonics and loses the second-order terms; matches
logical-qubit-gates/optimize_detuning_gate_time.jl::CubicBands). ``ld_order=:exact``
uses every order: exp(X) = D(iη e^{iωt}) has band q equal to the time-independent
matrix element <r|D(iη)|r-q>, so only bands above ``band_tolerance`` are kept.
"""
function full_ld3_bands(n, eta; ld_order=3, band_tolerance=1e-12)
    ld_order == :exact && return exact_displacement_bands(n, eta; tolerance=band_tolerance)
    a = EntanglingGateLindblad.destroy_dense(n)
    A, B = im * eta * Matrix(a'), im * eta * a
    terms = (B^3/6, B^2/2, B+(B*B*A+B*A*B+A*B*B)/6,
             (A*B+B*A)/2, A+(A*A*B+A*B*A+B*A*A)/6, A^2/2, A^3/6)
    if ld_order == 1
        blank = zeros(ComplexF64, n, n)
        terms = (blank, blank, B, blank, A, blank, blank)
    elseif ld_order != 3
        throw(ArgumentError("Supported LD orders are 1 and 3"))
    end
    bands = zeros(ComplexF64, n, 7)
    for q in -3:3, r in max(1,1+q):min(n,n+q)
        bands[r,q+4] = terms[q+4][r,r-q]
    end
    return bands
end

function exact_displacement_bands(n, eta; tolerance=1e-12)
    pad = 60
    a = EntanglingGateLindblad.destroy_dense(n + pad)
    D = exp(im * eta * (a + a'))
    significant(q) = any(r -> abs(D[r, r-q]) > tolerance || abs(D[r-q, r]) > tolerance, q+1:n)
    reach = maximum(filter(significant, 0:n-1); init=0)
    bands = zeros(ComplexF64, n, 2reach + 1)
    for q in -reach:reach, r in max(1, 1+q):min(n, n+q)
        bands[r, q+reach+1] = D[r, r-q]
    end
    # The identity (carrier) term is excluded, as in the truncated orders.
    bands[:, reach+1] .-= 1
    return bands
end

function full_ld3_rhs!(du, u, p, t)
    bands, omega, rabi, amplitude, phase, force = p
    n = length(u)
    reach = (size(bands, 2) - 1) ÷ 2
    z = amplitude(t) * rabi/2 * cis(-pi/2-omega*t-phase(t))
    fill!(du, 0)
    @inbounds for q in -reach:reach
        prefactor = isodd(q) ? 2im*imag(z) : 2real(z)
        h = -im * force * prefactor * cis(q*omega*t)
        for r in max(1,1+q):min(n,n+q)
            du[r] += h * bands[r,q+reach+1] * u[r-q]
        end
    end
    return nothing
end

"""
Recorded piecewise waveform: amplitude is held from each amplitude start, and the
beat phase is piecewise linear in time between detuning starts (times in µs,
detuning slopes in rad/µs, already signed). The state is advanced by ``drive_callback``.
"""
mutable struct SampledDrive
    amp_times::Vector{Float64}
    amp_values::Vector{Float64}
    slope_times::Vector{Float64}
    slopes::Vector{Float64}
    events::Vector{Float64}
    amp::Float64
    phase0::Float64
    slope::Float64
    t0::Float64
    next::Int
end

function SampledDrive(amp_times, amp_values, slope_times, slopes)
    events = sort(unique(vcat(amp_times, slope_times)))
    return SampledDrive(collect(Float64, amp_times), collect(Float64, amp_values),
        collect(Float64, slope_times), collect(Float64, slopes), events, 0., 0., 0., 0., 1)
end

function advance!(d::SampledDrive, t)
    while d.next <= length(d.events) && d.events[d.next] <= t
        te = d.events[d.next]
        i = searchsortedlast(d.amp_times, te)
        i >= 1 && (d.amp = d.amp_values[i])
        j = searchsortedlast(d.slope_times, te)
        if j >= 1 && d.slope_times[j] == te
            d.phase0 += d.slope * (te - d.t0)
            d.t0, d.slope = te, d.slopes[j]
        end
        d.next += 1
    end
    return d
end

function reset!(d::SampledDrive)
    d.amp, d.phase0, d.slope, d.t0, d.next = 0., 0., 0., 0., 1
    return advance!(d, 0.)
end

sampled_amplitude(d::SampledDrive) = t -> d.amp
sampled_phase(d::SampledDrive) = t -> d.phase0 + d.slope * (t - d.t0)

function drive_callback(d::SampledDrive)
    affect! = integrator -> begin
        advance!(d, integrator.t)
        EntanglingGateLindblad.SciMLBase.u_modified!(integrator, true)
    end
    condition = (u, t, integrator) -> d.next <= length(d.events) && t >= d.events[d.next]
    return DiscreteCallback(condition, affect!; save_positions=(false, false))
end

"Time-independent lookup of the same waveform (for integrals; the solver uses the stateful form)."
function sampled_lookup(d::SampledDrive)
    cumulative = zeros(length(d.slope_times))
    for k in 2:length(cumulative)
        cumulative[k] = cumulative[k-1] + d.slopes[k-1] * (d.slope_times[k] - d.slope_times[k-1])
    end
    amplitude = t -> (i = searchsortedlast(d.amp_times, t); i >= 1 ? d.amp_values[i] : 0.)
    phase = t -> (j = searchsortedlast(d.slope_times, t); j >= 1 ? cumulative[j] + d.slopes[j] * (t - d.slope_times[j]) : 0.)
    return amplitude, phase
end

"Two pulses with loop-local optical phase reset and a force-sign echo."
function full_ld3_loops(n, eta, omega, rabi, amplitude, phase, duration, force;
                        n_pts=2, tolerance=1e-10, ld_order=3, drive=nothing,
                        band_tolerance=1e-12, output_times=nothing)
    bands = full_ld3_bands(n, eta; ld_order, band_tolerance)
    initial = zeros(ComplexF64, n)
    initial[1] = 1
    times = output_times === nothing ? range(0., duration; length=n_pts) : output_times
    function pulse(psi, signed_force)
        p = (bands, omega, rabi, amplitude, phase, signed_force)
        options = drive === nothing ? (;) :
            (; callback=drive_callback(reset!(drive)), tstops=drive.events)
        sol = solve(ODEProblem(full_ld3_rhs!, psi, (0., duration), p), Tsit5();
                    reltol=tolerance, abstol=tolerance, saveat=times,
                    save_everystep=false, dense=false, dtmax=pi/(8omega), options...)
        EntanglingGateLindblad.SciMLBase.successful_retcode(sol) ||
            error("Full LD3 propagation failed: $(sol.retcode)")
        return sol
    end
    first = pulse(initial, force)
    second = pulse(first.u[end], -force)
    return first, second
end
