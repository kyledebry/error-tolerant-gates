"""Shared reference-band legend and curve-scaling labels for protection plots."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.analysis.code_protection.codeword_resilience import scaling_exponent

ESTIMATE_COLOR = "#7A8590"
WORK_REFERENCE_LABEL = "This work"
# Position selected labels in the regions that exhibit the quoted scaling.
LABEL_X = {
    ("spec", "corrected"): -2.5,
    ("spec", "detected"): -2.65,
    ("temperature", "corrected"): -5.4,
    ("temperature", "detected"): -2.15,
    ("unequal", "detected"): -1.2,
    ("oold", "detected"): -4.55,
}

class _GateHandle:
    """Legend key for the estimate of this gate: shaded band, dashed line and open point."""


def _gate_handler():
    from matplotlib.legend_handler import HandlerBase

    class Handler(HandlerBase):
        def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
            cx = x0 + width / 2
            band = plt.Rectangle((cx - 0.22 * width, y0 - 0.7 * height), 0.44 * width, 2.4 * height,
                                 fc=ESTIMATE_COLOR, alpha=0.18, lw=0, transform=trans)
            line = Line2D([cx, cx], [y0 - 0.7 * height, y0 + 1.7 * height], color=ESTIMATE_COLOR,
                          ls=(0, (2, 1.5)), lw=0.6, transform=trans)
            dot = Line2D([cx], [y0 + height / 2], marker="o", ms=2.6, mfc="white", mec=ESTIMATE_COLOR,
                         mew=0.8, ls="none", transform=trans)
            return [band, line, dot]

    return Handler()


def _scaling_text(raw: np.ndarray, y: np.ndarray) -> str:
    """Small-p scaling of a residual error: "∝ p^n", or "≈ c p" when linear."""
    n = round(scaling_exponent(raw, y))
    if n != 1:
        return rf"$\propto p^{{{n}}}$"
    coef = float(np.median((y / raw)[raw < 1e-3]))
    exp10 = int(np.floor(np.log10(coef)))
    lead = round(coef / 10 ** exp10)
    if lead == 10:  # e.g. 9.6e-7 -> 1e-6
        lead, exp10 = 1, exp10 + 1
    tex = (f"{coef:.2g}" if exp10 >= -2 else rf"{lead}\times10^{{{exp10}}}" if lead != 1
           else rf"10^{{{exp10}}}")
    return rf"$\approx {tex}\,p$"


def _label_curve(ax, c, m, text, color, p_est, key=None) -> None:
    """Write ``text`` along curve ``m``, just above or below it, away from the estimate line.

    Call after the axis limits are set. Corrected labels sit above their curve when there is
    room under the raw curve, otherwise below; detected labels sit below.
    """
    raw, y = c["raw"], c[m]
    lx = np.log10(raw)
    ly = np.log10(np.where(y > 0, y, 1e-300))
    lo, hi = np.log10(ax.get_xlim()[0]), np.log10(ax.get_xlim()[1])
    # The p^6 curve only enters the plot near the lower right corner.
    unequal_detected = (key, m) == ("unequal", "detected")
    right_margin, bottom_margin = (0.15, 0.15) if unequal_detected else (0.5, 1.3)
    ok = ((lx > lo + 0.5) & (lx < hi - right_margin)
          & (ly > np.log10(ax.get_ylim()[0]) + bottom_margin) & (ly < -1.0))
    if not ok.any():
        return
    xs = lx[ok]
    target = xs.min() + 0.5 * (xs.max() - xs.min())
    le = np.log10(p_est)
    if abs(target - le) < 0.9:  # keep clear of the estimate line
        target = le + 1.0 if xs.max() - le > le - xs.min() else le - 1.0
    target = float(np.clip(LABEL_X.get((key, m), target), xs.min(), xs.max()))
    y0 = float(np.interp(target, lx, ly))
    gap_raw = float(np.interp(target, lx, np.log10(raw))) - y0
    below_gap = min((y0 - b for b in (
        np.interp(target, lx, np.log10(np.where(c[o] > 0, c[o], 1e-300)))
        for o in ("corrected", "detected") if o != m) if y0 - b > 0), default=99.0)
    on_raw = gap_raw < 0.6 and below_gap < 3.0  # no room below: write above the raw curve
    # The linear beyond-Lamb–Dicke detection curve is close to the lower axis.
    above = ((m == "corrected" and gap_raw >= 2.5) or on_raw
             or unequal_detected or (key, m) == ("oold", "detected"))
    # local direction of the curve on screen
    d = 0.25
    p0, p1 = (ax.transData.transform((10 ** (target + t), 10 ** float(np.interp(target + t, lx, ly))))
              for t in (-d, d))
    angle = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))
    normal = np.array([-np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    offset = normal * ((8.0 if on_raw else 6.2) if above else -6.2)  # half the text height plus a gap
    ax.annotate(text, xy=(10 ** target, 10 ** y0), xytext=tuple(offset), textcoords="offset points",
                ha="center", va="center", rotation=angle,
                rotation_mode="anchor", fontsize=5.5, color=color, zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.05, alpha=0.85))


def draw_work_reference(ax, estimate):
    """Grey calibration band and dashed line in raw-infidelity coordinates."""
    value, lower, upper = estimate
    if lower is not None:
        ax.axvspan(max(lower, ax.get_xlim()[0]), upper, color=ESTIMATE_COLOR, alpha=.18, lw=0, zorder=.3)
    ax.axvline(value, color=ESTIMATE_COLOR, ls=(0, (2, 1.5)), lw=.6, zorder=.5)
