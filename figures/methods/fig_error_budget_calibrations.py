"""Independent calibrations for the SSB error budget.

November 7 single-ion and November 18 two-ion Raman noise scans; November 18
scattering rates; November 19 line-triggered Ramsey offsets;
November 18 spin echo; D5/2 lifetime (RID 106701);
November 14 COM thermometry; SSB-waveform motional trajectories.
"""

from pathlib import Path
import json
import sys
from typing import Optional
from types import SimpleNamespace
from scipy.optimize import curve_fit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import h5py

from config import EXPORTS_DIR, RESULTS_DIR
from src.analysis.calibrations.line_noise import (design as line_design, line_noise_calibration, pool_delay_points,
                                                 ramsey_feed_forward_hz)
from config.style import (
    FULL_WIDTH,
    add_break_marks,
    add_panel_label,
    apply_style,
    style_data_axes,
)
from figures.panels.beyond_lamb_dicke_trajectories import (
    build_lightness_line_collection,
    closure_fade_fraction,
    draw_smooth_zoomed_trajectories,
)
from figures.panels.phase_space_colors import M_VALUES, get_guppy_colors
from src.analysis.calibrations.d52_jz2_quadrupole import fit_spin_echo_pooled
from src.analysis.calibrations.jz2_rabi import pool_rabi_points
from src.analysis.calibrations.raman_intensity_noise import analyze_raman_intensity_noise, noise_model
from src.analysis.error_channels.ssb_phase_space_trajectories import ssb_waveform_trajectories
from src.analysis.error_channels.ssb_motion import com_heating
from src.analysis.calibrations.d52_lifetime import d52_lifetime
from src.analysis.calibrations.raman_scattering import compute_theoretical_scattering_rate
from src.analysis.calibrations.raman_scattering_sublevels import analyze_nov18_scattering, NOV18_RID_GROUPS
from src.data.loader import load_experiment

FIGURE_ID = "methods.fig_error_budget_calibrations"

# Single-beam J_z^2 oscillations, one and two ions ("Raman0"/"Raman1" in the ARTIQ naming).
RID_RAMAN1_ONE_ION, RID_RAMAN1_TWO_ION = 129089, 146168
RID_RAMAN2_ONE_ION, RID_RAMAN2_TWO_ION = 129090, 146180

# Raman beam colours match the main-text pulse sequences.
RAMAN1_COLOR = mcolors.to_hex(cmr.guppy(0.80))
RAMAN2_COLOR = mcolors.to_hex(cmr.guppy(1.00))
# COM colour matches fig_error_correction_sequence.
COM_COLOR = "#8066AF"
DATA_COLOR = "#0072B2"
THEORY_COLOR = "#444444"

# Signed m_J colours on the guppy colormap, binned by 2 m_J as in the supplement
# (fig_jz3_ramsey_clifford_impact): -5/2 ... +5/2 run across the map.
_M_SCALAR = cm.ScalarMappable(norm=mcolors.BoundaryNorm(np.arange(-5.5, 6.5, 1), cmr.guppy.N),
                              cmap=cmr.guppy)


def m_color(m_j: float) -> str:
    return mcolors.to_hex(_M_SCALAR.to_rgba(2 * m_j))


ERR_KW = dict(elinewidth=0.6, capsize=0.0, clip_on=True)


def _tint(color: str, amount: float) -> str:
    """Blend ``color`` towards white by ``amount`` (0 = unchanged, 1 = white)."""
    rgb = np.asarray(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb + (1.0 - rgb) * amount)


# Pulse-area windows (units of pi) shown at the start and end of each scan.
AREA_WINDOWS = ((0.0, 12.3), (37.7, 50.3))  # fits start at zero area


def raman_intensity_noise_analysis():
    # Two-ion scans: the pooled width-only fits of src.analysis.calibrations.raman_intensity_noise.
    saved = analyze_raman_intensity_noise(figure_id=FIGURE_ID)
    results = {}
    for rid in (RID_RAMAN1_ONE_ION, RID_RAMAN2_ONE_ION, RID_RAMAN1_TWO_ION, RID_RAMAN2_TWO_ION):
        run = load_experiment(rid, figure_id=FIGURE_ID, sort_by_axis=False)
        x, y, e, *_ = pool_rabi_points(run)
        e = np.maximum(e, .001)
        record = next((r for r in saved['fits'] if r['rid'] == rid), None)
        if record is None:
            fits = []
            for sigma in (.002, .01, .05, .15):
                v, c = curve_fit(noise_model, x, y, p0=[np.pi/6, sigma, 0, .98, .5],
                    sigma=e, absolute_sigma=True,
                    bounds=([np.pi/7, 0, -.2, .2, .1], [np.pi/5, .5, .2, 1.1, .9]), maxfev=10000)
                chi = np.sum(((y-noise_model(x, *v))/e)**2)/(len(x)-5)
                fits.append((chi, v, c))
            chi, v, c = min(fits, key=lambda f: f[0]); c *= max(1, chi)
        else:
            x, y, e = (np.asarray(record[key]) for key in ('x','y','error'))
            v, c = np.array(record['params']), np.array(record['cov'])
            chi = np.sum(((y-noise_model(x, *v))/e)**2)/(len(x)-5)
        beam = 0 if rid in (RID_RAMAN1_ONE_ION, RID_RAMAN1_TWO_ION) else 1
        with h5py.File(run.file_path) as h:
            pi_us = float(h['archive'][f'lines.raman{beam}.pi_time'][()])*1e6
        results[rid] = SimpleNamespace(rid=rid, fitted_pi_time_us=pi_us*np.pi/(6*v[0]),
            pulse_time_us=x*pi_us, p_mean=y, p_err=e, relative_rabi_noise=v[1],
            relative_rabi_noise_err=np.sqrt(c[1,1]), chi2_red=chi,
            eval=lambda t, unit='us', params=v, scale=pi_us: noise_model(np.asarray(t)/scale, *params))
    return SimpleNamespace(raman0_single=results[RID_RAMAN1_ONE_ION], raman1_single=results[RID_RAMAN2_ONE_ION],
        raman0=results[RID_RAMAN1_TWO_ION], raman1=results[RID_RAMAN2_TWO_ION])


def plot_pulse_area_noise(axes, analysis) -> None:
    """Panel a: one-ion and two-ion single-beam J_z^2 oscillations overlaid, per Raman beam.

    ``axes`` is a 2 x 2 grid: rows are Raman beams, columns are the first and last
    ``AREA_WINDOWS`` of the scan (broken axis). Pulse duration is in units of each run's
    fitted pi time, so the two runs' oscillations line up and the extra two-ion contrast
    decay shows directly at large pulse area. The dates differ, so the difference
    cannot uniquely separate temporal noise drift from unequal illumination.
    """
    rows = ((axes[0], analysis.raman0_single, analysis.raman0, "Raman 1", RAMAN1_COLOR),
            (axes[1], analysis.raman1_single, analysis.raman1, "Raman 2", RAMAN2_COLOR))
    for (ax_l, ax_r), one, two, name, col in rows:
        for res, c, mk, ls, lab, z in ((one, _tint(col, 0.55), "o", "--", "1 ion", 2),
                                       (two, col, "s", "-", "2 ions", 4)):
            pi_us = res.fitted_pi_time_us
            dense = np.linspace(0.0, (AREA_WINDOWS[-1][1] + 0.5) * pi_us, 6000)  # past the last window
            area = res.pulse_time_us / pi_us
            for ax, (lo, hi) in zip((ax_l, ax_r), AREA_WINDOWS):
                ax.plot(dense / pi_us, np.clip(res.eval(dense, unit="us"), 0.0, 1.0),
                        color=c, lw=0.7, ls=ls, zorder=z)
                keep = ((area > lo + 0.1) | (lo == 0.0)) & (area < hi - 0.1)  # nothing spills across the break; keep area 0
                ax.errorbar(area[keep], res.p_mean[keep], yerr=res.p_err[keep], fmt=mk, color=c,
                            ms=2.0, mew=0.0, zorder=z + 1, label=lab, **ERR_KW)
        for ax, lim in zip((ax_l, ax_r), AREA_WINDOWS):
            ax.set_xlim(*lim)
            ax.set_ylim(-0.06, 1.12)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.xaxis.set_major_locator(mticker.MultipleLocator(4))
            style_data_axes(ax)
        add_break_marks(ax_l, ax_r)
        ax_l.text(0.0, 1.02, name, transform=ax_l.transAxes, ha="left", va="bottom",
                  color=col, fontsize=6.0)
        if ax_l is axes[0][0]:  # one key for both strips: tint and marker mean the same in each
            handles = [Line2D([], [], color=c, marker=mk, ls=ls, lw=0.7, ms=2.0, mew=0.0)
                       for c, mk, ls in (("0.65", "o", "--"), ("0.25", "s", "-"))]
            ax_r.legend(handles, ["1 ion", "2 ions"], loc="lower right", bbox_to_anchor=(1.0, 1.035),
                        ncol=2, frameon=False, fontsize=5.5, handlelength=1.3, handletextpad=0.3,
                        columnspacing=0.6, borderaxespad=0.0, borderpad=0.0)
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    fig = axes[0][0].figure
    bottom = axes[1][0].get_position()
    fig.text(0.5 * (bottom.x0 + axes[1][1].get_position().x1), bottom.y0 - 0.048,
             r"Single-beam pulse area ($\pi$)", ha="center", va="top", fontsize=7.0)
    fig.text(
        axes[0][0].get_position().x0 - 0.045,
        0.5 * (axes[0][0].get_position().y1 + bottom.y0),
        r"Population in $|{-5/2}\rangle_x$", rotation=90, ha="center", va="center",
        fontsize=7.0,
    )


def plot_scattering_rates(ax, result) -> None:
    """Panel b: scattering rates across the full signed spin projection."""
    m_dense = np.linspace(-2.85, 2.85, 200)

    def theory(m):
        return compute_theoretical_scattering_rate(
            m,
            two_pi_time_s=result.two_pi_time_s,
            detuning_hz=result.detuning_hz,
            p32_lifetime_s=result.p32_lifetime_s,
            branching_ratio_detected=result.branching_ratio_detected,
        )[0]

    ax.plot(m_dense, [theory(m) for m in m_dense], color=THEORY_COLOR, ls="--",
            lw=0.8, zorder=2)
    for st in result.states.values():
        ax.errorbar(st.m_j, st.gamma_scat, yerr=st.gamma_scat_err,
                    fmt="o", color=m_color(st.m_j), ms=3.0, zorder=3, **ERR_KW)
    ax.set_xticks([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    ax.set_xticklabels([r"$-5/2$", r"$-3/2$", r"$-1/2$", r"$+1/2$", r"$+3/2$", r"$+5/2$"])
    ax.set_xlim(m_dense[0], m_dense[-1])
    ax.set_ylim(-0.4, 1.15 * max(theory(m_dense[-1]), max(
        st.gamma_scat + st.gamma_scat_err for st in result.states.values())))
    ax.set_xlabel(r"$m$")
    ax.set_ylabel(r"Scattering rate (s$^{-1}$)")
    handles = [
        Line2D([], [], color=THEORY_COLOR, ls="--", lw=0.8),
        Line2D([], [], color="0.35", marker="o", ls="none", ms=3.0),
    ]
    ax.legend(handles, ["Theory", "Measured"], loc="upper center", borderaxespad=0.3, fontsize=5.5)
    style_data_axes(ax)


def plot_line_noise(ax) -> None:
    """Panel c: lab-frame Zeeman frequency offsets reconstructed from the Ramsey scans."""
    data = line_noise_calibration()
    period = 1 / data["line_hz"]
    # The recorded centers are relative to the feed-forward-corrected RF frame.
    scans = data["points"]
    correction = ramsey_feed_forward_hz(
        [point["time_s"] for point in scans], data["feed_forward"], data["probe_s"])
    points = pool_delay_points([dict(point, offset_hz=point["offset_hz"] + shift)
                               for point, shift in zip(scans, correction)])
    times = np.array([point["time_s"] for point in points]) % period
    offsets = np.array([point["offset_hz"] for point in points])
    errors = np.array([point["error_hz"] for point in points])
    ax.errorbar(1e3 * times, offsets, yerr=errors, fmt="o", color="0.40",
                ms=2.1, zorder=2, **ERR_KW)
    low, high = np.min(offsets - errors), np.max(offsets + errors)
    grid = np.linspace(0, period, 500)
    restored = ramsey_feed_forward_hz(grid, data["feed_forward"], data["probe_s"])
    for key, color, linestyle, label in (
        ("fundamental", "#D55E00", "--", "60 Hz only"),
        ("harmonics", "#0072B2", "-", "60 + 120 + 180 Hz"),
    ):
        fit = data["fits"][key]
        estimate = line_design(grid, fit["harmonics"]) @ fit["coefficients_hz"] + restored
        low, high = min(low, estimate.min()), max(high, estimate.max())
        ax.plot(1e3 * grid, estimate, color=color, ls=linestyle, lw=1.1, label=label, zorder=3)
    ax.legend(loc="upper right", labelcolor="linecolor", frameon=False, fontsize=5.5,
              handlelength=1.5, borderaxespad=0.4)
    span = high - low
    ax.set(xlim=(-0.25, 1e3 * period + 0.25),
           ylim=(low - 0.06 * span, high + 0.23 * span), xticks=[0, 4, 8, 12, 16],
           xlabel="Time within line period (ms)", ylabel="Zeeman frequency offset (Hz)")
    style_data_axes(ax)


def plot_spin_echo(ax, res) -> None:
    """Panel d: spin-echo Ramsey with J_z^2 oscillation and J_z dephasing."""
    dense = np.linspace(0.0, float(np.max(res.times_s)) + 0.015, 1500)
    ax.plot(dense * 1e3, np.clip(res.eval(dense), 0.0, 1.0), color=DATA_COLOR,
            lw=0.8, zorder=2)
    ax.errorbar(res.times_s * 1e3, res.p_mean, yerr=res.p_err, fmt="o",
                color=DATA_COLOR, ms=1.8, zorder=3, **ERR_KW)
    ax.set_xlim(0.0, float(np.max(res.times_s)) * 1e3 + 10.0)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Spin-echo wait time (ms)")
    ax.set_ylabel(r"Population in $|{-5/2}\rangle_x$")
    ax.text(.94, .94, 'Dephasing rate\n'+rf"${res.gamma_s_inv:.2f}({res.gamma_err_s_inv*100:.0f})\,\mathrm{{s}}^{{-1}}$",
            transform=ax.transAxes, ha='right', va='top', fontsize=6)
    style_data_axes(ax)


def plot_lifetime(ax, res) -> None:
    """Panel e: D_5/2 decay with the asymptote fixed to one."""
    t_max = float(np.max(res.delays))
    dense = np.linspace(0.0, t_max * 1.06, 400)
    ax.plot(dense, np.clip(res.eval(dense, model="constrained"), 0.0, 1.0),
            color=DATA_COLOR, lw=0.8, zorder=2)
    ax.errorbar(res.delays, res.p_bright, yerr=res.p_bright_err, fmt="o",
                color=DATA_COLOR, ms=2.4, zorder=3, **ERR_KW)
    ax.set_xlim(0.0, t_max * 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Delay (s)")
    ax.set_ylabel(r"Decay probability from $D_{5/2}$")
    ax.text(.94, .08, 'Lifetime\n'+rf'${res.tau:.2f}({res.tau_err*100:.0f})\,\mathrm{{s}}$',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6)
    style_data_axes(ax)


def plot_heating(ax, meas) -> None:
    """Panel f: mean COM occupation versus delay with linear fit and 1-sigma band."""
    t = np.linspace(0.0, .042, 300)
    fit = meas.heating_rate * t + meas.intercept
    cov = meas.cov
    band = np.sqrt(cov[0, 0] * t**2 + cov[1, 1] + 2 * t * cov[0, 1])
    ax.fill_between(t * 1e3, fit - band, fit + band, color=COM_COLOR, alpha=0.3,
                    lw=0.0, zorder=1)
    ax.plot(t * 1e3, fit, color=COM_COLOR, lw=0.8, zorder=2)
    ax.errorbar(meas.delays_ms, meas.n_bar, yerr=meas.n_bar_err, fmt="o",
                color=COM_COLOR, ms=2.6, zorder=3, **ERR_KW)
    ax.set_xlim(0.0, 42.0)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel(r"COM occupation $\bar{n}$")
    ax.text(.06, .94, 'Heating rate\n'+rf'${meas.heating_rate:.1f}({meas.heating_rate_err*10:.0f})$ q/s',
            transform=ax.transAxes, ha='left', va='top', fontsize=6)
    style_data_axes(ax)


def plot_phase_space(ax: plt.Axes, cax: plt.Axes) -> None:
    """Panel g: exact phase-space trajectories with a zoom of the loop closure."""
    rotated = ssb_waveform_trajectories()
    colors = get_guppy_colors(M_VALUES)
    zoom = 0.30  # Encloses the final displacements (largest component is 0.203).
    fade = closure_fade_fraction(rotated["exact"], zoom)

    ax.add_collection(build_lightness_line_collection(rotated["exact"], colors, lw=0.7))
    for m, tr in rotated["exact"].items():
        ax.plot(tr["x"][-1], tr["p"][-1], "o", color=colors[m], ms=1.6, mec="black", mew=0.25,
                zorder=5)
    lim = 4.5
    ax.set_aspect("equal", "box")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    style_data_axes(ax)
    ax.set_xlabel(r"$\langle \hat x\rangle$", labelpad=1)
    ax.set_ylabel(r"$\langle \hat p\rangle$", labelpad=0)
    ax.add_patch(Rectangle((-zoom, -zoom), 2 * zoom, 2 * zoom, fill=False, ec="black", lw=0.5,
                           zorder=6))

    # The shared style draws the main spines at z-order 100.
    inset = ax.inset_axes([0.61, 0.79, 0.41, 0.41], facecolor="white", zorder=110)
    inset.patch.set_alpha(1)
    inset.set_aspect("equal", "box")
    inset.set(xlim=(-zoom, zoom), ylim=(-zoom, zoom))
    inset.plot(0, 0, "k+", ms=3.0, mew=0.5, alpha=0.5, zorder=1)
    draw_smooth_zoomed_trajectories(inset, rotated["exact"], colors, lw=0.6,
                                    ramp_frac=fade, endpoint_ms=2.4)
    for line in inset.lines:
        if line.get_marker() == "o":
            line.set_markeredgewidth(0.3)
    inset.set_xticks([-zoom, 0, zoom])
    inset.set_yticks([-zoom, 0, zoom])
    inset.tick_params(direction="in", length=1.5, width=0.5, labelleft=False, labelbottom=False,
                      top=True, right=True)
    for spine in inset.spines.values():
        spine.set_linewidth(0.6)
    for axes in (ax, inset):
        for artist in [*axes.collections, *axes.lines]:
            artist.set_rasterized(True)
    for x in (-zoom, zoom):
        ax.add_artist(ConnectionPatch(xyA=(x, zoom), coordsA=ax.transData,
                                      xyB=(x, -zoom), coordsB=inset.transData,
                                      ls="--", lw=0.45, color="#555555", zorder=7))

    bounds = np.arange(-5.5, 6.5, 1)
    cb = ax.figure.colorbar(cm.ScalarMappable(norm=mcolors.BoundaryNorm(bounds, cmr.guppy.N),
                                              cmap=cmr.guppy), cax=cax, ticks=[-5, 0, 5])
    cb.ax.set_yticklabels([r"$-5$", "0", r"$+5$"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(which="both", length=0, pad=1.5, labelsize=5.5)
    cb.ax.set_title(r"$\Delta M$", fontsize=6.5, pad=2)
    cb.outline.set_linewidth(0.5)


def build_figure(save: bool = True, output_dir: Optional[Path] = None) -> plt.Figure:
    """Build and export the error-budget calibration Methods figure."""
    apply_style()

    # --- Analyses (load_experiment registers each RID against this figure) ---
    noise = raman_intensity_noise_analysis()
    scattering = analyze_nov18_scattering(figure_id=FIGURE_ID)
    echo = fit_spin_echo_pooled(145979, figure_id=FIGURE_ID)
    life = d52_lifetime(FIGURE_ID)
    heating = com_heating()
    n0, n1 = heating['base']['nbar'], heating['delayed']['nbar']
    e0, e1 = heating['base']['error'], heating['delayed']['error']
    dt = heating['delay_s']
    cov = np.array([[(e0**2+e1**2)/dt**2, -e0**2/dt], [-e0**2/dt, e0**2]])
    heat_com = SimpleNamespace(heating_rate=(n1-n0)/dt, heating_rate_err=np.sqrt(cov[0,0]),
        intercept=n0, cov=cov, delays_ms=np.array([0, dt*1e3]), n_bar=np.array([n0,n1]), n_bar_err=np.array([e0,e1]))

    # Three calibration panels above, four below.
    fig_h = 3.9
    fig = plt.figure(figsize=(FULL_WIDTH, fig_h))
    left = 0.07
    gs = fig.add_gridspec(2, 3, left=left, right=0.98, top=0.955, bottom=0.095,
                          hspace=0.46, wspace=0.42, width_ratios=[1.15, 1, 1])
    gs_a = gs[0, 0].subgridspec(2, 2, hspace=0.22, wspace=0.07)
    ax_a = [[fig.add_subplot(gs_a[0, 0])], [fig.add_subplot(gs_a[1, 0])]]
    for row in range(2):
        ax_a[row].append(fig.add_subplot(gs_a[row, 1], sharey=ax_a[row][0]))
        ax_a[row][0].sharex(ax_a[0][0]) if row else None
        ax_a[row][1].sharex(ax_a[0][1]) if row else None
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    row = gs[1, 0].get_position(fig)
    y0, y1 = row.y0, row.y1
    narrow = 0.165
    trajectory_left = 0.748
    pitch = (trajectory_left - left) / 3
    ax_d, ax_e, ax_f = (fig.add_axes([left + i * pitch, y0, narrow, y1 - y0]) for i in range(3))
    trajectory_width = (y1 - y0) * fig_h / FULL_WIDTH
    ax_g = fig.add_axes([trajectory_left, y0, trajectory_width, y1 - y0])
    colorbar = fig.add_axes([0.970, y0 + 0.012, 0.008, y1 - y0 - 0.05])

    plot_pulse_area_noise(ax_a, noise)
    plot_scattering_rates(ax_b, scattering)
    plot_line_noise(ax_c)
    plot_spin_echo(ax_d, echo)
    plot_lifetime(ax_e, life)
    plot_heating(ax_f, heat_com)
    plot_phase_space(ax_g, colorbar)

    add_panel_label(ax_a[0][0], "a", x=-0.27, y=1.06)
    for ax, lab in zip((ax_b, ax_c, ax_d, ax_e, ax_f, ax_g), "bcdefg"):
        add_panel_label(ax, lab, x=-0.046 / ax.get_position().width, y=1.03)

    # --- Console summary of the calibrated numbers quoted in the Methods ---
    for res, name in ((noise.raman0_single, "Raman 1, 1 ion"), (noise.raman0, "Raman 1, 2 ions"),
                      (noise.raman1_single, "Raman 2, 1 ion"), (noise.raman1, "Raman 2, 2 ions")):
        print(f"{name} (RID {res.rid}): fractional Rabi spread = "
              f"{100 * res.relative_rabi_noise:.3f} +/- {100 * res.relative_rabi_noise_err:.3f} %, "
              f"pi time {res.fitted_pi_time_us:.3f} us, reduced chi2 {res.chi2_red:.2f}")
    for st in sorted(scattering.states.values(), key=lambda s: s.m_j):
        print(f"m_J = {st.m_j:+.1f}: Gamma_scat = {st.gamma_scat:.1f} +/- {st.gamma_scat_err:.1f} /s")
    print(f"Spin echo (RID {echo.rid}, pooled): Omega = {echo.Omega_rad_s:.3f} +/- {echo.Omega_err_rad_s:.3f} rad/s "
          f"(chi/2pi = {echo.chi_hz:.3f} Hz), tau = {echo.tau_ms:.0f} +/- {echo.tau_err_ms:.0f} ms, "
          f"gamma = {echo.gamma_s_inv:.3f} +/- {echo.gamma_err_s_inv:.3f} /s, A = {echo.A:.3f}, "
          f"reduced chi2 = {echo.chi2_red:.2f}")
    print(f"D5/2 lifetime: {life.tau:.3f} +/- {life.tau_err:.3f} s")
    print(f"COM heating: {heat_com.heating_rate:.1f} +/- {heat_com.heating_rate_err:.1f} quanta/s")

    if save:
        export_folder = Path(output_dir or (EXPORTS_DIR / "methods"))
        export_folder.mkdir(parents=True, exist_ok=True)
        pdf_path = export_folder / "fig_error_budget_calibrations.pdf"
        png_path = export_folder / "fig_error_budget_calibrations.png"
        fig.savefig(pdf_path)
        fig.savefig(png_path, dpi=300)
        (RESULTS_DIR / 'raman_scattering_sublevels_results.json').write_text(
            json.dumps(dict(scattering.to_dict(), source_rid_groups=NOV18_RID_GROUPS, date='2026-11-18'), indent=2)+'\n')
        print(f"Exported: {pdf_path}")
        print(f"Exported: {png_path}")

    return fig


if __name__ == "__main__":
    build_figure()
