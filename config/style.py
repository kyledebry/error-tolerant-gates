"""Central plotting style definitions, palettes, and dimension helpers."""

from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Tuple, Union
import cmasher as cmr
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

STYLE_FILE = Path(__file__).parent / "style.mplstyle"

PT_TO_INCHES: float = 1.0 / 72.0

# Canonical widths in points and inches
FULL_WIDTH_PT: float = 510.0
SINGLE_COL_WIDTH_PT: float = 246.0

FULL_WIDTH: float = (
    FULL_WIDTH_PT * PT_TO_INCHES
)  # 510.0 pt -> 7.0833 inches (~179.9 mm)
SINGLE_COL_WIDTH: float = (
    SINGLE_COL_WIDTH_PT * PT_TO_INCHES
)  # 246.0 pt -> 3.4167 inches (~86.8 mm)

COLORS = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#555555",
    "light_gray": "#AAAAAA",
}

# Semantic encodings for logical-gate performance, shared by all figure families.
# Subspace colors retain the main figure's guppy assignments.
LOGICAL_STYLES = {
    "logical": dict(color=mcolors.to_hex(cmr.guppy(0.00)), marker="s", linestyle="-"),
    "error_detected": dict(
        color=mcolors.to_hex(cmr.guppy(0.78)), marker="o", linestyle="--"
    ),
    "first_order": dict(
        color=mcolors.to_hex(cmr.guppy(0.13)), marker="^", linestyle="-"
    ),
    "second_order": dict(
        color=mcolors.to_hex(cmr.guppy(0.28)), marker="D", linestyle="-"
    ),
    "error_corrected": dict(
        color=mcolors.to_hex(cmr.guppy(0.62)), marker="v", linestyle="-"
    ),
}
LOGICAL_STYLE_ALIASES = {
    "raw": "logical",
    "detected": "error_detected",
    "post_selected": "error_detected",
    "corrected": "error_corrected",
}
ERROR_DETECTED_EDGE_WIDTH = 1.2


def logical_errorbar_style(category: str) -> Dict[str, Any]:
    """Return a fresh errorbar style; measured points have no connecting lines."""
    key = LOGICAL_STYLE_ALIASES.get(category, category)
    style = LOGICAL_STYLES[key]
    out = dict(
        fmt=style["marker"],
        color=style["color"],
        markerfacecolor="white" if key == "error_detected" else style["color"],
        markeredgecolor=style["color"],
    )
    if key == "error_detected":
        out["markeredgewidth"] = ERROR_DETECTED_EDGE_WIDTH
    return out


def logical_curve_style(category: str) -> Dict[str, Any]:
    """Color and line style for a fitted curve in the same semantic category."""
    key = LOGICAL_STYLE_ALIASES.get(category, category)
    style = LOGICAL_STYLES[key]
    return dict(color=style["color"], linestyle=style["linestyle"])


def logical_legend(ax, handles=None, labels=None, **kwargs):
    """Order comparison legends: detected, corrected, raw/logical, then subspaces."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    elif labels is None:
        labels = [handle.get_label() for handle in handles]

    def priority(label):
        text = label.lower()
        if "detected" in text or "post-selected" in text or text == "ed":
            return 0
        if "corrected" in text or "qec" in text or text == "ec":
            return 1
        if "raw" in text or "logical" in text or "total" in text:
            return 2
        return 3

    entries = sorted(zip(handles, labels), key=lambda entry: priority(entry[1]))
    return ax.legend(
        [entry[0] for entry in entries], [entry[1] for entry in entries], **kwargs
    )


COOLWARM_CMAP = mpl.colormaps["coolwarm"]


def _parse_state_value(val: Union[float, int, str]) -> float:
    """Convert numeric or string m / M state representation to float.

    Handles strings like '5/2', '+3/2', '-1/2', '5', '-5', or floats/ints.
    """
    if isinstance(val, str):
        s = val.strip().lstrip("+")
        return float(Fraction(s))
    return float(val)


def get_m_color(
    m: Union[float, int, str],
    positive_only: bool = False,
    as_hex: bool = True,
) -> Union[str, Tuple[float, float, float, float]]:
    """Get color from the coolwarm colormap for qudit sublevel m.

    Mapping rules:
    - Full range for m: [-5/2, +5/2] maps to [0.0, 1.0] via u = 0.5 + m / 5.0.
    - If only m > 0 or |m| is plotted (positive_only=True), only the positive
      part of the colormap is used: [0.5, 1.0] via u = 0.5 + |m| / 5.0.
    """
    val = _parse_state_value(m)
    if positive_only:
        val = abs(val)
        u = 0.5 + val / 5.0
    else:
        u = 0.5 + val / 5.0
    u_clamped = float(np.clip(u, 0.0, 1.0))
    rgba = COOLWARM_CMAP(u_clamped)
    return mcolors.to_hex(rgba) if as_hex else rgba


def _ensure_spines_on_top(ax: mpl.axes.Axes) -> None:
    """Ensure border spines and ticks are drawn above data curves, fills, and errorbars."""
    for spine in ax.spines.values():
        spine.set_zorder(100)
    ax.xaxis.set_tick_params(zorder=100)
    ax.yaxis.set_tick_params(zorder=100)


def apply_style():
    """Apply central plotting stylesheet and ensure spines/ticks render on top of curves."""
    plt.style.use(str(STYLE_FILE))

    ensure_dejavu_matched_delimiters()
    ensure_mathtext_centered_accents()
    ensure_svg_mathtext_accent_alignment()
    if not getattr(mpl.axes._base._AxesBase, "_spines_on_top_patched", False):
        orig_clear = mpl.axes._base._AxesBase.clear

        def _patched_clear(self, *args, **kwargs):
            orig_clear(self, *args, **kwargs)
            _ensure_spines_on_top(self)

        mpl.axes._base._AxesBase.clear = _patched_clear
        mpl.axes._base._AxesBase._spines_on_top_patched = True


def style_data_axes(ax: mpl.axes.Axes, *, top: bool = True) -> None:
    """Use a light, complete border and inward ticks for a data panel."""
    ax.grid(False, which="both")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    ax.tick_params(which="both", direction="in", top=top, right=True)
    ax.tick_params(which="major", length=2.5, width=0.6)
    ax.tick_params(which="minor", length=1.5, width=0.5)


def add_break_marks(ax_left: mpl.axes.Axes, ax_right: mpl.axes.Axes) -> None:
    """Hide the facing spines and draw // marks on the cut."""
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_left.tick_params(which="both", right=False)
    ax_right.tick_params(which="both", left=False, labelleft=False)
    for ax, x0 in ((ax_left, 1.0), (ax_right, 0.0)):
        w = 0.018 * ax_left.get_position().width / ax.get_position().width
        for y0 in (0.0, 1.0):
            ax.plot([x0 - w, x0 + w], [y0 - 0.04, y0 + 0.04], transform=ax.transAxes,
                    color="k", lw=0.6, clip_on=False)


def add_panel_label(target, label: str, x: float = -0.16, y: float = 1.05, **kwargs):
    """Add an upright, bold panel letter in axes or figure coordinates."""
    transform = target.transAxes if isinstance(target, mpl.axes.Axes) else target.transFigure
    options = dict(fontsize=8, fontweight="bold", fontstyle="normal",
                   color="black", ha="left", va="bottom", gid="panel-label")
    options.update(kwargs)
    return target.text(x, y, label, transform=transform, **options)


def style_figure_text(fig: mpl.figure.Figure, *, preserve_colors=()) -> None:
    """Harmonize composed panel text while preserving the panel-letter hierarchy."""
    for text in fig.findobj(match=mpl.text.Text):
        if text.get_gid() != "panel-label":
            text.set_fontsize(np.clip(text.get_fontsize(), 5.0, 7.0))
        # Invisible text can carry a separate background tile in diagrams.
        if text not in preserve_colors and mcolors.to_rgba(text.get_color())[3] > 0:
            text.set_color("black")


def pi_formatter(val, pos):
    """Format tick value in multiples of pi."""
    factor = val / np.pi
    factor = round(factor, 4)
    if np.isclose(factor, 0.0):
        return "0"
    elif np.isclose(factor, 1.0):
        return r"$\pi$"
    elif np.isclose(factor, -1.0):
        return r"$-\pi$"
    elif factor == int(factor):
        return rf"${int(factor)}\pi$"
    elif np.isclose(factor, 0.5):
        return r"$\pi/2$"
    elif np.isclose(factor, -0.5):
        return r"$-\pi/2$"
    elif np.isclose(factor, 1.5):
        return r"$3\pi/2$"
    elif np.isclose(factor, -1.5):
        return r"$-3\pi/2$"
    else:
        return rf"${factor:g}\pi$"


def set_pi_ticks(ax, axis="x", step=np.pi / 2, max_val=2 * np.pi):
    """Set tick positions and labels formatted with multiples of pi."""
    ticks = np.arange(0, max_val + step / 2, step)
    target_axis = ax.xaxis if axis == "x" else ax.yaxis
    target_axis.set_major_locator(ticker.FixedLocator(ticks))
    target_axis.set_major_formatter(ticker.FuncFormatter(pi_formatter))


def ensure_dejavu_matched_delimiters() -> None:
    """Ensure DejaVu Sans delimiters ('|', '\\rangle', '\\langle') have matched vertical geometry.

    In stock DejaVuSans.ttf, U+007C ('|') descends to yMin = -483, whereas U+27E9 ('\\rangle')
    and all standard delimiters descend to yMin = -270 (a 213-font-unit / 1.04-pt mismatch).
    Furthermore, Matplotlib's DejaVuSansFonts provides sized alternatives for '\\rangle' but
    only one for '|', causing AutoHeightChar to downscale '|' and offset it downward on single-line
    quantum states (such as \\mathbb{0}, 0_L).

    This helper:
    1. Ensures patched DejaVu Sans TTF files exist where '|' coordinates match '\\rangle' bounds:
       yMin = -270, yMax = 1554.
    2. Registers the matched fonts in DejaVuFonts fontmap.
    3. Scales the matched DejaVu glyphs for bars and angle brackets symmetrically,
       including around stacked fractions, without switching to STIX size fonts.
    """
    import matplotlib._mathtext as mmt
    from fontTools.ttLib import TTFont
    from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates

    if getattr(mmt.DejaVuSansFonts, "_matched_delimiters_active", False):
        return

    fonts_dir = Path(__file__).parent / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    reg_dest = fonts_dir / "DejaVuSans-Matched.ttf"
    bold_dest = fonts_dir / "DejaVuSans-Bold-Matched.ttf"

    if not reg_dest.exists():
        orig_reg = Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        tt = TTFont(str(orig_reg))
        gid_pipe = tt.getBestCmap()[ord("|")]
        g = tt["glyf"][gid_pipe]
        g.coordinates = GlyphCoordinates(
            [(430, 1554), (430, -270), (260, -270), (260, 1554)]
        )
        tt.save(str(reg_dest))

    if not bold_dest.exists():
        orig_bold = Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        tt = TTFont(str(orig_bold))
        gid_pipe = tt.getBestCmap()[ord("|")]
        g = tt["glyf"][gid_pipe]
        g.coordinates = GlyphCoordinates(
            [(487, 1554), (487, -270), (260, -270), (260, 1554)]
        )
        tt.save(str(bold_dest))

    orig_init = mmt.DejaVuFonts.__init__

    def _patched_init(self, default_font_prop, load_glyph_flags):
        orig_init(self, default_font_prop, load_glyph_flags)
        for k in ["rm", "sf", "0"]:
            self.fontmap[k] = str(reg_dest)
        for k in ["bf"]:
            self.fontmap[k] = str(bold_dest)

    mmt.DejaVuFonts.__init__ = _patched_init

    orig_get_sized = mmt.DejaVuSansFonts.get_sized_alternatives_for_symbol

    def _patched_get_sized(self, fontname, sym):
        if sym in ("|", r"\vert", r"\|"):
            return [("0", "|")]
        if sym in (r"\rangle", r"\langle", "⟩", "⟨"):
            return [("0", sym)]
        return orig_get_sized(self, fontname, sym)

    mmt.DejaVuSansFonts.get_sized_alternatives_for_symbol = _patched_get_sized
    mmt.DejaVuSansFonts._matched_delimiters_active = True


def ensure_mathtext_centered_accents() -> None:
    """Ensure mathtext accent placements (such as \\hat) are centered horizontally over symbols.

    Matplotlib's default parser inserts an artificial Hbox(sym.width / 4.0) offset designed
    for heavily-slanted Computer Modern italic math, which displaces accents noticeably to the
    right when using upright or sans-serif math fonts like DejaVu Sans.
    """
    import matplotlib._mathtext as mmt

    if getattr(mmt.Parser, "_centered_accents_patched", False):
        return

    def _patched_accent(self, toks):
        state = self.get_state()
        thickness = state.get_current_underline_thickness()
        accent = toks["accent"]
        sym = toks["sym"]
        if accent in self._wide_accents:
            accent_box = mmt.AutoWidthChar(
                "\\" + accent, sym.width, state, char_class=mmt.Accent
            )
            centered = mmt.HCentered([accent_box])
        else:
            accent_box = mmt.Accent(self._accent_map[accent], state)
            if accent == "mathring":
                accent_box.shrink()
                accent_box.shrink()
            centered = mmt.HCentered([mmt.Hbox(sym.width * 0.10), accent_box])
        centered.hpack(sym.width, "exactly")
        return mmt.Vlist([centered, mmt.Vbox(0.0, thickness * 2.0), mmt.Hlist([sym])])

    mmt.Parser.accent = _patched_accent
    mmt.Parser._centered_accents_patched = True


def ensure_svg_mathtext_accent_alignment() -> None:
    """Ensure SVG text export correctly positions math accents (such as \\hat).

    When exporting SVGs with `svg.fonttype = 'none'`, Matplotlib renders text as SVG
    <text> and <tspan> elements rather than vector paths. In `matplotlib._mathtext`,
    accent glyph positions (such as U+0302 for \\hat) are computed for FreeType/Type42
    font glyph outline placement by adding `-metrics.xmin`. Because combining accents in
    fonts like DejaVu Sans have negative glyph bounds (e.g. xmin = -831 font units),
    adding `-metrics.xmin` places the glyph origin to the right so that outline coordinates
    shift back over the base character.

    However, SVG viewers lay out characters at the specified <tspan> x position directly
    without applying the font's internal negative outline offset. This displaces accents
    substantially to the right (e.g., placing \\hat after \\rangle in $\\langle\\hat{x}\\rangle$).

    This helper patches `RendererSVG._draw_text_as_text` to adjust combining mark coordinates
    by `metrics.xmin` so that SVG <tspan> elements are positioned correctly over their target symbols.
    """
    import unicodedata
    import matplotlib.backends.backend_svg as bsvg

    if getattr(bsvg.RendererSVG, "_accent_alignment_patched", False):
        return

    orig_draw_text_as_text = bsvg.RendererSVG._draw_text_as_text

    def _patched_draw_text_as_text(self, gc, x, y, s, prop, angle, ismath, mtext=None):
        if not ismath:
            return orig_draw_text_as_text(self, gc, x, y, s, prop, angle, ismath, mtext)

        orig_parse = self._text2path.mathtext_parser.parse

        def _parse_with_fixed_accents(*args, **kwargs):
            width, height, descent, glyphs, rects = orig_parse(*args, **kwargs)
            fixed_glyphs = []
            for item in glyphs:
                if len(item) == 6:
                    font, fontsize, ccode, glyph_index, gx, gy = item
                    if ccode and unicodedata.combining(chr(ccode)):
                        font.set_size(fontsize, 72)
                        glyph = font.load_glyph(glyph_index)
                        xmin = glyph.bbox[0] / 64.0
                        gx = gx + xmin
                    fixed_glyphs.append((font, fontsize, ccode, glyph_index, gx, gy))
                elif len(item) == 5:
                    font, fontsize, ccode, gx, gy = item
                    if ccode and unicodedata.combining(chr(ccode)):
                        font.set_size(fontsize, 72)
                        glyph = font.load_char(ccode)
                        xmin = glyph.bbox[0] / 64.0
                        gx = gx + xmin
                    fixed_glyphs.append((font, fontsize, ccode, gx, gy))
                else:
                    fixed_glyphs.append(item)
            return width, height, descent, fixed_glyphs, rects

        self._text2path.mathtext_parser.parse = _parse_with_fixed_accents
        try:
            return orig_draw_text_as_text(self, gc, x, y, s, prop, angle, ismath, mtext)
        finally:
            self._text2path.mathtext_parser.parse = orig_parse

    bsvg.RendererSVG._draw_text_as_text = _patched_draw_text_as_text
    bsvg.RendererSVG._accent_alignment_patched = True


# Activate matched delimiters, centered accents, and SVG accent alignment on import
ensure_dejavu_matched_delimiters()
ensure_mathtext_centered_accents()
ensure_svg_mathtext_accent_alignment()
