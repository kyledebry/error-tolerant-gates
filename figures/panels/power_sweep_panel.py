"""Bell error vs laser intensity error: data, calibrated model, detected zoom and recovery sketch."""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import ConnectionPatch, FancyBboxPatch
import numpy as np

from config.style import (
    logical_curve_style, logical_errorbar_style, style_data_axes,
)
from figures.panels.sweep_marker_styles import STYLES
from src.analysis.error_injection.power_model import PowerModelResult
from src.analysis.error_injection.power_sweep import (
    DATA_RIDS, TREATMENTS, PowerSweepResult, aligned_parity_points, drift_counts, load_shots,
)
from src.data.loader import load_experiment
from figures.panels.bloch_sphere import COLORS
from figures.panels.triple_rail_panel import RECOVERY

X_MAX_PERCENT = 1.85


def plot_power_sweep_panel(ax: plt.Axes, result: PowerSweepResult, model: PowerModelResult) -> None:
    """Bell error vs intensity error (%): data, model curves and bootstrap bands."""
    for key, style in STYLES.items():
        x = 100 * model.delta
        ax.fill_between(x, 1 - model.upper[key], 1 - model.lower[key],
                        color=style["color"], alpha=0.16, linewidth=0, zorder=1)
        ax.plot(x, 1 - model.expected[key], **logical_curve_style(key), linewidth=1.0, zorder=2)
        ax.errorbar(100 * result.delta, 1 - result.fidelity[key],
                    yerr=result.fidelity_yerr(key, infidelity=True), markersize=3.2, zorder=3, clip_on=True, **style)
    ax.set_xlabel("Laser intensity error (%)")
    ax.set_ylabel("Logical Bell-state error")
    ax.set_xlim(0.0, X_MAX_PERCENT)
    ax.set_ylim(-.015, .47)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(.5))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(.1))
    style_data_axes(ax)


def draw_power_parity_inset(ax: plt.Axes, result: PowerSweepResult, *, figure_id: str):
    """Measured parity and joint-fit fringes at the point nearest 1.1% error."""
    index = int(np.argmin(abs(result.delta - .011)))
    delta = result.delta[index]
    runs = {detect: [load_shots(load_experiment(rid, figure_id=figure_id)) for rid in rids]
            for detect, rids in DATA_RIDS.items()}
    inset = ax.inset_axes([.13, .62, .37, .33], zorder=6)
    inset.set_gid("power-parity-inset")
    inset.parity_points = {}
    phase = np.linspace(-.30, 2 * np.pi + .30, 300)
    for key, (detect, recovery) in TREATMENTS.items():
        fit = result.fits[key]
        counts = drift_counts(runs[detect], result.delta, recovery)
        points = aligned_parity_points(counts, fit, index)
        x, parity, lower, upper, _ = points
        inset.parity_points[key] = points
        inset.plot(phase, fit.offset[index] + fit.amplitude[index] * np.cos(phase),
                   **logical_curve_style(key), lw=.8)
        inset.errorbar(x, parity, yerr=[lower, upper], **logical_errorbar_style(key),
                       markersize=2.2, elinewidth=.65, capsize=0, zorder=3)
    inset.set(xlim=(phase[0], phase[-1]), ylim=(-1.15, 1.15),
              xticks=[0, np.pi, 2*np.pi], xticklabels=['0', r'$\pi$', r'$2\pi$'], yticks=[-1,0,1])
    inset.set_xlabel("Phase (rad)", fontsize=5, labelpad=-.5)
    inset.set_ylabel("Parity", fontsize=5, labelpad=-2)
    inset.tick_params(labelsize=5, pad=1, length=2)
    style_data_axes(inset)
    # The inset shows a different observable, so link manually rather than zooming axes.
    lows = [1-result.fidelity[k][index]-result.fidelity_err_plus[k][index] for k in TREATMENTS]
    highs = [1-result.fidelity[k][index]+result.fidelity_err_minus[k][index] for k in TREATMENTS]
    x0, y0, y1 = 100*delta-.065, max(ax.get_ylim()[0]+.002, min(lows)-.008), max(highs)+.010
    aspect = (ax.bbox.width / np.ptp(ax.get_xlim())) / (ax.bbox.height / np.ptp(ax.get_ylim()))
    box = FancyBboxPatch((x0,y0), .13, y1-y0,
                    boxstyle='round,pad=0,rounding_size=.065', mutation_aspect=aspect,
                    fill=False, edgecolor='.35',
                    lw=.65, linestyle=(0,(3,2)), zorder=4, gid="power-parity-selection")
    ax.add_patch(box)
    for corner in (0, 1):
        link = ConnectionPatch((1, corner), (x0+.065, y1), coordsA=inset.transAxes, coordsB=ax.transData,
                               color='.35', lw=.65, linestyle=(0,(3,2)), zorder=5)
        ax.add_artist(link)
    inset.selected_delta = delta
    return inset


def color_power_parity_inset(inset):
    """Match the inset frame and typography to its gray selection box."""
    for spine in inset.spines.values():
        spine.set_color('.35')
    inset.tick_params(axis='both', colors='.35')
    inset.xaxis.label.set_color('.35')
    inset.yaxis.label.set_color('.35')


def draw_two_ion_recovery(ax):
    """Condensed ED3c electronic/sideband structure with main-text state colors."""
    from matplotlib.patches import FancyArrowPatch, PathPatch
    from matplotlib.path import Path
    ax.set(xlim=(-3.10, 3.10), ylim=(-1.30, 2.03)); ax.axis('off')
    slope = .13
    d_offset = -.40
    levels = ((-2.5,0,r'$|\mathbb{0}\rangle$'),(-1.5,1,r'$|\mathcal{E}_1\mathbb{0}\rangle$'),
              (-.5,2,r'$|\mathcal{E}_2\mathbb{0}\rangle$'),(.5,2,r'$|\mathcal{E}_2\mathbb{1}\rangle$'),
              (1.5,1,r'$|\mathcal{E}_1\mathbb{1}\rangle$'),(2.5,0,r'$|\mathbb{1}\rangle$'))
    for m,shell,text in levels:
        y=m*slope+d_offset
        ax.plot([m-.29,m+.29],[y,y],color=COLORS[shell],lw=1.4)
        ax.text(m,y-.10,text,ha='center',va='top',fontsize=6.2,color=COLORS[shell])
    for m in (-1.5,-.5,.5,1.5):
        y=1.56+.06*m
        ax.plot([m-.27,m+.27],[y,y],color='.28',lw=.85)
    ax.text(-2.7,1.55,r'$P_{3/2}$',fontsize=6.5,ha='center',va='center')
    ax.text(-2.8,.35+d_offset,r'$D_{5/2}$',fontsize=6.5,ha='center',va='center')
    for side in (-1,1):
        virtual_y=1.28+side*.07
        vx=side*1.5
        ax.plot([vx-.28,vx+.28],[virtual_y,virtual_y],ls='--',color='.55',lw=.6)
        ax.annotate('',xy=(vx,virtual_y),xytext=(side*.5,side*.5*slope+d_offset+.02),
                    arrowprops=dict(arrowstyle='->',color='.3',lw=.7,shrinkA=1,shrinkB=1,mutation_scale=5))
        for delta in (.10,.20):
            y=side*2.5*slope+d_offset+delta
            ax.plot([side*2.5-.28,side*2.5+.28],[y,y],ls=':',color=COLORS[0],lw=.8)
            ax.annotate('',xy=(side*(2.5+(.22 if delta==.20 else 0)),y),xytext=(vx,virtual_y),
                        arrowprops=dict(arrowstyle='->',color=RECOVERY,lw=.75,mutation_scale=5,shrinkA=1,shrinkB=1))
        start=(side*1.5,side*1.5*slope+d_offset+.04)
        end=(side*.6,side*.5*slope+d_offset+.04)
        curve=f'arc3,rad={side*.75}'
        # Separate shaft and head so only the optional RF shaft is dashed.
        # Extract a closed arrowhead polygon; it cannot inherit a dashed outline.
        geometry = FancyArrowPatch(start,end,connectionstyle=curve,arrowstyle='-|>',
                                    mutation_scale=5,color=COLORS[1],lw=.8)
        ax.add_patch(geometry)
        ax.figure.canvas.draw()  # Resolve point-sized arrow geometry at the figure DPI.
        path = geometry.get_path()
        head_start = np.flatnonzero(path.codes == Path.MOVETO)[-1]
        geometry.remove()
        ax.add_patch(PathPatch(Path(path.vertices[:head_start],path.codes[:head_start]),
                               fill=False,edgecolor=COLORS[1],lw=.8,ls='--',zorder=3))
        ax.add_patch(PathPatch(Path(path.vertices[head_start:],path.codes[head_start:]),
                               facecolor=COLORS[1],edgecolor='none',zorder=4,
                               gid='solid-swap-arrowhead'))
    ax.text(0,1.88,'Autonomous recovery',ha='center',fontsize=6.5)
    ax.text(0,-1.20,'Error entropy → motion',ha='center',fontsize=5.8,color='.25')
