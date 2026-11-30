"""Reusable, compact logical-gate pulse-sequence panel."""

import cmasher as cmr
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties

from config.style import COLORS
from src.analysis.gate_sequence.smooth_gate_profiles import SmoothGateProfile


def draw_pulse_sequence(ax):
    """Draw the sequence into ``ax``; horizontal lengths are layout units.

    Raman 1 uses a dimensionless smooth-gate example. The wave depicts
    envelope * sin²(phase) with a display carrier. Erasure conversion is
    abstracted as its final 729 transfer and fluorescence detection, after
    parity analysis. Pulse widths adapt to label size and panel width; they
    are schematic rather than calibrated durations.
    """
    ink, muted, rule = "#283541", "#67727C", "#DCE1E5"
    rf = mcolors.to_hex(cmr.guppy(0.58))         # Purplish from guppy
    beam1 = mcolors.to_hex(cmr.guppy(0.80))      # Light bluish from guppy (Raman 1, shaped)
    beam2 = mcolors.to_hex(cmr.guppy(1.00))      # Max greenish from guppy (Raman 2, square)
    laser_729 = mcolors.to_hex(cmr.guppy(0.00))  # Min orange from guppy
    detect = COLORS["sky_blue"]
    lanes = {"RF": 2.34, "Raman 1": 1.56, "Raman 2": 0.78, "Optical": 0.0}
    h = 0.64
    gap = 0.15  # Pulse-to-pulse gap, including across different rows.
    section_gap = 0.28
    raman2_carrier = 2 * np.pi * 9 / 4.05  # Same displayed frequency in gate and correction.
    # Both E branches in the power/kick recovery archives use beam0_power=.4;
    # beam 1 remains at full power. Heights depict relative optical power.
    recovery_power = {"Raman 1": .4, "Raman 2": 1.0}
    pad = 0.08
    profile = SmoothGateProfile()
    pulse_fontsize = 6.8
    group_fontsize = 6.4
    half = r"$\pi/2$"

    # Measure label widths in physical points, then widen the schematic pulses.
    # Solve the axis scale jointly with those minimum widths so widening a pulse
    # cannot shrink its label again when the overall timeline is rescaled.
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    points_per_pixel = 72.0 / ax.figure.dpi
    available_points = ax.get_window_extent(renderer).width * points_per_pixel

    def text_width(text, size):
        width, _, _ = renderer.get_text_width_height_descent(
            text, FontProperties(size=size), ismath=text.startswith("$")
        )
        return width * points_per_pixel

    minimum = {text: text_width(text, pulse_fontsize) + 4.0
               for text in ("729", "Detect", half, r"$\pi$", r"$\phi_c$", r"$\hat{J}_z^2$")}
    lane_reserve = max(text_width(lane, 7) for lane in lanes) + 6.0

    def correction_width(scale):
        return max(2.0, (text_width("swap", pulse_fontsize) + 52.0)/scale + 3*gap)

    def layout(scale):
        w729 = max(0.54, minimum["729"] / scale)
        wdetect = max(0.92, minimum["Detect"] / scale)
        whalf = max(0.375, minimum[half] / scale)
        wecho = max(0.75, minimum[r"$\pi$"] / scale)
        wphase = max(0.375, minimum[r"$\phi_c$"] / scale)
        wtwist = max(0.95, minimum[r"$\hat{J}_z^2$"] / scale)
        wdecode = max(whalf, (text_width("Decode", group_fontsize) + 4.0) / scale)
        end = (0.10 + w729 + gap + whalf + section_gap
               + 8.10 + 3 * gap + wecho + wphase + section_gap
               + wdecode + section_gap)
        end += correction_width(scale) + section_gap
        end += 2 * whalf + wtwist + 2 * gap + section_gap
        end += w729 + gap + wdetect + section_gap
        end += pad
        left = -lane_reserve / scale
        right = end + 2.0 / scale
        return (w729, wdetect, whalf, wecho, wphase, wtwist, wdecode), left, right

    lo, hi = 1e-3, available_points
    if (layout(lo)[2] - layout(lo)[1]) * lo > available_points:
        raise ValueError("Pulse labels need a wider sequence panel at the chosen font size")
    for _ in range(60):
        mid = (lo + hi) / 2
        _, left, right = layout(mid)
        if (right - left) * mid > available_points:
            hi = mid
        else:
            lo = mid
    scale = lo
    (w729, wdetect, whalf, wecho, wphase, wtwist, wdecode), left, right = layout(scale)
    ax.set(xlim=(left, right), ylim=(-0.48, 3.58))

    def label(x, y, text, size=7, color=ink):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color)

    pulse_index = 0

    def block(start, width, lane, text, color, optional=False):
        nonlocal pulse_index
        y = lanes[lane]
        rectangle = Rectangle((start, y), width, h, facecolor=color,
                              edgecolor="none", alpha=0.18, zorder=2)
        rectangle.set_gid(f"pulse-block:{pulse_index}")
        ax.add_patch(rectangle)
        ax.plot([start, start, start + width, start + width],
                [y, y + h, y + h, y],
                color=color, lw=0.85, ls="--" if optional else "-", solid_capstyle="round", zorder=3)
        text_artist = ax.text(start + width / 2, y + h / 2, text,
                              ha="center", va="center", fontsize=pulse_fontsize, color=ink)
        text_artist.set_gid(f"pulse-label:{pulse_index}")
        pulse_index += 1

    def optical(start, end, lane, shaped):
        t = np.linspace(0, profile.duration, 10001)
        x = start + (end - start) * t / profile.duration
        y = lanes[lane]
        envelope = profile.amplitude(t) / profile.omega_max if shaped else np.ones_like(t)
        color = beam1 if shaped else beam2
        upper = y + h * envelope
        ax.fill_between(x, y, upper, color=color, alpha=0.19, linewidth=0)
        if shaped:
            ax.plot(x, upper, color=color, lw=1.05, solid_capstyle="round", zorder=3)
            phase = profile.phase(t, carrier_angular_frequency=0.0, samples=8193) * 110
        else:
            # Rounded upper corners; no colored bottom boundary.
            rounding = min((end - start) * 0.025, h * 0.05)
            rx, ry = rounding, rounding
            theta = np.linspace(0, np.pi / 2, 24)
            left_x = start + rx * (1 - np.cos(theta))
            top_left_y = y + h - ry + ry * np.sin(theta)
            ax.plot(np.r_[start, left_x, end - rx,
                          end - left_x[::-1] + start, end],
                    np.r_[y, top_left_y, y + h,
                          top_left_y[::-1], y],
                    color=color, lw=1.0, solid_capstyle="round", zorder=3)
            phase = raman2_carrier * (x - start)
        ax.plot(x, y + h * envelope * np.sin(phase) ** 2,
                color=color, alpha=0.72, lw=0.65, solid_capstyle="round", zorder=3)

    def group(start, end, text, optional=False):
        ax.plot([start, start, end, end], [3.09, 3.16, 3.16, 3.09],
                color=muted, lw=0.7)
        label((start + end) / 2, 3.35, text, size=group_fontsize)
        if optional:
            bottom = -0.1
            top = lanes["RF"] + h + pad
            ax.add_patch(Rectangle((start, bottom), end - start, top - bottom,
                                   facecolor="#F9FAFB", edgecolor="#D8DFE4",
                                   linestyle=(0, (3, 3)), lw=0.6, zorder=0))

    def optical_readout(start):
        block(start, w729, "Optical", "729", laser_729)
        block(start + w729 + gap, wdetect, "Optical", "Detect", detect)

    encode_start = 0.10
    encode_rf = encode_start + w729 + gap
    encode_end = encode_rf + whalf
    group(encode_start - pad, encode_end + pad, "Encode")
    block(encode_start, w729, "Optical", "729", laser_729)
    block(encode_rf, whalf, "RF", half, rf)

    gate_start = encode_end + section_gap
    first_end = gate_start + 4.05
    echo_start = first_end + gap
    second_start = echo_start + wecho + gap
    second_end = second_start + 4.05
    phase_c_start = second_end + gap
    gate_end = phase_c_start + wphase
    group(gate_start - pad, gate_end + pad, "Logical entangling gate")
    for start, end in [(gate_start, first_end), (second_start, second_end)]:
        optical(start, end, "Raman 1", True)
        optical(start, end, "Raman 2", False)
    block(echo_start, wecho, "RF", r"$\pi$", rf)
    block(phase_c_start, wphase, "Raman 1", r"$\phi_c$", beam1)

    decode_start = gate_end + section_gap
    group(decode_start - pad, decode_start + wdecode + pad, "Decode")
    block(decode_start + (wdecode - whalf) / 2, whalf, "RF", half, rf)
    cursor = decode_start + wdecode + section_gap
    width = correction_width(scale)
    group(cursor-pad, cursor+width+pad, "Correction", optional=True)
    ax.patches[-1].set_gid("optional-correction")
    swap_width = (text_width("swap", pulse_fontsize)+4)/scale
    block(cursor, swap_width, "RF", "swap", rf, optional=True)
    pulse_width = (width-swap_width-2*gap)/2
    for j in range(2):
        start = cursor+swap_width+gap+j*(pulse_width+gap)
        u = np.linspace(0, 1, 1601)
        env = np.minimum(1, np.minimum(np.sin(np.pi/2*np.minimum(u/.18, 1))**2,
                                      np.sin(np.pi/2*np.minimum((1-u)/.18, 1))**2))
        for lane, color in (("Raman 1", beam1), ("Raman 2", beam2)):
            x=start+pulse_width*u; y=lanes[lane]
            pulse_h = h * recovery_power[lane]
            shaped = env if lane=="Raman 1" else np.minimum(1, np.minimum(u/.035, (1-u)/.035))
            ax.fill_between(x,y,y+pulse_h*shaped,color=color,alpha=.18,lw=0,zorder=2)
            ax.plot(x,y+pulse_h*shaped,color=color,lw=.9,zorder=3)
            if lane=="Raman 1":
                # Full-height, slower carrier traces overlay within the envelope.
                for cycles in (2, 3):
                    ax.plot(x,y+pulse_h*env*np.sin(2*np.pi*cycles*u)**2,
                            color=color,alpha=.65,lw=.55,zorder=3)
            else:
                ax.plot(x,y+pulse_h*shaped*np.sin(raman2_carrier*(x-start))**2,
                        color=color,alpha=.72,lw=.55,zorder=3)
    cursor += width+section_gap
    twisting_start = cursor + whalf + gap
    final_rf_start = twisting_start + wtwist + gap
    analysis_end = final_rf_start + whalf
    group(cursor - pad, analysis_end + pad, "Parity", optional=True)
    block(cursor, whalf, "RF", half, rf)
    block(twisting_start, wtwist, "Raman 1", r"$\hat{J}_z^2$", beam1)
    block(final_rf_start, whalf, "RF", half, rf)
    cursor = analysis_end + section_gap
    erasure_end = cursor + w729 + gap + wdetect
    group(cursor - pad, erasure_end + pad, "Erasure", optional=True)
    optical_readout(cursor)
    cursor = erasure_end + section_gap
    end = cursor - section_gap + pad
    for lane, y in lanes.items():
        ax.hlines(y, 0, end, color=rule, lw=0.6, zorder=1)
        ax.text(-4.0 / scale, y + h / 2, lane,
                ha="right", va="center", fontsize=7, color=muted if lane == "Optical" else ink)
    time_y = -0.22
    ax.annotate("", xy=(end, time_y), xytext=(0, time_y),
                arrowprops={"arrowstyle": "->", "color": muted, "lw": 0.65})
    ax.text(end, time_y - 0.08, "Time", ha="right", va="top", fontsize=6.2, color=muted)
    ax.set_axis_off()
    return ax
