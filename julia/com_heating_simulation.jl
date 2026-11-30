module COMHeatingSimulation

# Smooth-chirped (OxSmooth) gate profiles shared by the displacement-noise study
# (doppler_simulation.jl).

include("EntanglingGateLindblad.jl")
using .EntanglingGateLindblad

using LinearAlgebra
using OrdinaryDiffEq

export build_oxsmooth_profiles

"""
Build smooth-chirped (OxSmooth) amplitude and detuning profiles of the experimental gate waveform.
"""
function build_oxsmooth_profiles(
    t_gate::Real;
    frac_ramp::Real = 0.05,
    delta_g_max::Real = 9.0,
    delta_g_min::Real = 1.2,
)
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
end

end # module COMHeatingSimulation
