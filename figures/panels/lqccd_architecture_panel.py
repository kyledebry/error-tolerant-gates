"""Self-contained operating-cycle artwork of the LQCCD (logical quantum charge-coupled device) for Figure 4.

Draws the grating geometry, finite-aperture beam envelopes, circular Stokes
projection, shared electrode edges and rounded channel routes of the LQCCD
concept. This compact layout depicts two data ions and two waiting check ions;
repeated data-ion markers show successive stages, not additional physical ions.
Dimensions and the polarization-fringe pitch are schematic.
"""

import cmasher as cmr  # Registers the guppy colormap with Matplotlib.
import matplotlib
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle, PathPatch, Wedge
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox
import numpy as np

from figures.panels.bloch_sphere import draw_bloch_icon
from figures.panels.triple_rail_panel import ERROR_COLORS, error_label_style, illustrative_states

# Bloch icon radii (glyph units) of the m = 5/2, 3/2, 1/2 shells.
ICON_RADII = (5.85, 5.07, 4.42)
ICON_SCALE = ICON_RADII[0]/4.5  # relative to the original icon size, for nearby offsets


def grating(ax, x, y, angle, t, scale=1, zorder=21):
    """Long, shallow-curvature annular sector, enlarged by the requested scale.

    Base: radius 27, same chord as radius 9/half-angle 28 deg, length 8.75.
    Architecture scale increases all dimensions by 30%.
    Shift the curvature center backwards so the emission face stays in place.
    """
    radius, length = 27*scale, 8.75*scale
    half_angle = np.rad2deg(np.arcsin(9*np.sin(np.deg2rad(28))/27))
    direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    center = np.array([x, y])-(radius-9*scale)*direction
    patch = Wedge(center, radius, angle-half_angle, angle+half_angle, width=length,
                 facecolor=t["guide"], edgecolor="none", linewidth=0,
                 zorder=zorder, alpha=1)
    ax.add_patch(patch)
    return patch


def grating_cutout(ax, x, y, angle, a, scale=1, margin=.4):
    """Electrode window around a grating, ``margin`` larger on every side.

    A margin of half the rim width puts the rim's inner edge on the grating edge.
    Its white face hides the electrode edges inside; its rim is drawn like an electrode edge.
    """
    radius, length = 27*scale, 8.75*scale
    half_angle = np.rad2deg(np.arcsin(9*np.sin(np.deg2rad(28))/27))
    pad_angle = np.rad2deg(margin/(radius - length/2))
    direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    center = np.array([x, y])-(radius-9*scale)*direction
    ax.add_patch(Wedge(center, radius + margin, angle-half_angle-pad_angle, angle+half_angle+pad_angle,
                       width=length + 2*margin, facecolor="white", edgecolor=a["electrode_outline"],
                       linewidth=a["electrode_linewidth"], joinstyle="round", zorder=2.2))


def global_rf(ax, xc, a, active, occluding_boxes=()):
    """Buried wire, optionally hidden by DC electrodes, with RF wavefronts."""
    xwire = xc+a["rf_wire_x"]
    low, high = grid_extent(a)
    covered = sorted((max(low, box.ymin), min(high, box.ymax))
                     for box in occluding_boxes
                     if box.xmin <= xwire <= box.xmax and box.ymax > low and box.ymin < high)
    cursor = low
    visible = []
    for start, end in covered:
        if start > cursor:
            visible.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < high:
        visible.append((cursor, high))
    for start, end in visible:
        ax.plot([xwire, xwire], [start, end], color="#a78558", lw=a["rf_wire_linewidth"],
                alpha=.85 if active else .30, solid_capstyle="butt", zorder=.5)
    if active:
        for y in a["zone_y"]:
            dx = a["left_zone_x"]-a["rf_wire_x"]
            source_y = y-dx
            distance = np.sqrt(2)*dx
            end = a["rf_fade_distance_fraction"]*distance
            for i, radius in enumerate(a["rf_arc_radii"]):
                taper = np.clip((radius-a["rf_arc_radii"][0])/(end-a["rf_arc_radii"][0]), 0, 1)
                ax.add_patch(Arc((xwire, source_y), 2*radius, 2*radius,
                            theta1=45-a["rf_arc_span_degrees"]/2,
                            theta2=45+a["rf_arc_span_degrees"]/2, color="#4689ad",
                            lw=a["rf_arc_linewidth"], alpha=np.cos(np.pi/2*taper)**2, zorder=3))


def gate_sources(xc, y, a):
    return [(xc+a["gate_coupler_dx"], y+a["gate_coupler_dy"]),
            (xc+a["gate_coupler_dx"], y-a["gate_coupler_dy"])]


def grid_extent(a):
    """(bottom, top) outer edges of the electrode lattice."""
    half = a["electrode_size"]/2
    return min(a["storage_y"])-half, max(a["storage_y"])+half


def grating_dimensions(a):
    scale = a["grating_scale"]
    return 27*scale, 8.75*scale, 9*scale, 9*np.sin(np.deg2rad(28))*scale


def launched_beam(xx, yy, source, target, a, *, expanding):
    """Finite grating aperture; unit launch intensity and a smooth downstream fade.

    The beam covers the annular grating and launches at its outer curved face.
    Expansion conserves transverse integrated intensity in this schematic 2D
    envelope. The downstream taper depicts the illuminated zone, not absorption.
    """
    source, target = np.asarray(source), np.asarray(target)
    direction = target-source
    outer_radius, grating_length, face_offset, half_aperture = grating_dimensions(a)
    distance = np.linalg.norm(direction)-face_offset
    direction /= np.linalg.norm(direction)
    face = source+face_offset*direction
    u = (xx-face[0])*direction[0]+(yy-face[1])*direction[1]
    v = -(xx-face[0])*direction[1]+(yy-face[1])*direction[0]
    advance = np.maximum(u, 0)
    slope = a["fan_expansion"] if expanding else 0
    radial_coordinate = u+outer_radius
    half_angle = np.arcsin(half_aperture/outer_radius)
    inside_width = np.maximum(radial_coordinate, 0)/outer_radius
    waist = a["launch_waist"]*np.minimum(inside_width, 1)+slope*advance
    waist = np.maximum(waist, 1e-8)
    aperture = half_aperture+(a["beam_support_expansion"]*slope)*advance
    aperture = np.where(u < 0, np.maximum(radial_coordinate, 0)*np.tan(half_angle), aperture)
    edge_width = np.maximum(a["beam_edge_taper"], a["beam_edge_taper_fraction"]*waist)
    edge = np.clip((aperture-abs(v))/edge_width, 0, 1)
    edge = (edge**3*(10-15*edge+6*edge**2))**2
    radius = np.hypot(radial_coordinate, v)
    on_grating = ((radius >= outer_radius-grating_length) & (radius <= outer_radius) & (radial_coordinate > 0)
                  & (abs(v) <= radial_coordinate*np.tan(half_angle)))
    outside = (radius >= outer_radius) & (radial_coordinate > 0) & (abs(v) <= aperture)
    launched = on_grating | outside
    fade_start = distance if expanding else distance-a["fade_before_ion"]
    fade_end = distance*(1+a["entangling_fade_fraction"]) if expanding else distance+a["fade_after_ion"]
    fade = np.cos(np.pi/2*np.clip((u-fade_start)/(fade_end-fade_start), 0, 1))**2
    fade = np.where(u >= fade_end, 0, fade)
    launch = np.sin(np.pi/2*np.clip((radius-(outer_radius-grating_length))/grating_length, 0, 1))**2
    intensity = a["launch_waist"]/(a["launch_waist"]+slope*advance)*np.exp(-2*(v/waist)**2)*edge*fade*launch
    return np.where(launched, intensity, 0)


def beam_clip_path(source, target, a, *, expanding):
    """Exact radial sides at the grating, followed by the widening beam support.

    Native PDF path clipping prevents gradient interpolation from leaking
    beyond the grating sides. Inner curvature is sampled densely for clipping.
    """
    source, target = np.asarray(source), np.asarray(target)
    direction = target-source
    outer, length, offset, aperture = grating_dimensions(a)
    distance = np.linalg.norm(direction)-offset
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    face = source+offset*direction
    half = np.arcsin(aperture/outer)
    theta = np.linspace(-half, half, 65)
    inner = outer-length
    coords = [(inner*np.cos(v)-outer, inner*np.sin(v)) for v in theta]
    uface, vface = outer*np.cos(half)-outer, outer*np.sin(half)
    end = distance*(1+a["entangling_fade_fraction"]) if expanding else distance+a["fade_after_ion"]
    width = vface+(a["beam_support_expansion"]*a["fan_expansion"]*end if expanding else 0)
    coords.extend([(uface, vface), (0, vface), (end, width),
                   (end, -width), (0, -vface), (uface, -vface), coords[0]])
    vertices = np.array([face+u*direction+v*normal for u, v in coords])
    return MplPath(vertices, [MplPath.MOVETO]+[MplPath.LINETO]*(len(vertices)-2)+[MplPath.CLOSEPOLY])


def zone_laser(ax, x, y, t, a, side):
    """Colormap midpoint beam with reduced, smoothly varying opacity."""
    sx, sy = x+side*a["zone_laser_dx"], y+a["zone_laser_offset"]
    support = beam_clip_path((sx, sy), (x, y), a, expanding=False)
    bounds = support.get_extents()
    xx, yy = np.meshgrid(np.linspace(bounds.xmin-1, bounds.xmax+1, 201),
                         np.linspace(bounds.ymin-1, bounds.ymax+1, 361))
    envelope = launched_beam(xx, yy, (sx, sy), (x, y), a, expanding=False)
    rgba = np.empty((*xx.shape, 4))
    rgba[..., :3] = matplotlib.colormaps[a["cmap"]](.5)[:3]
    rgba[..., 3] = a["non_entangling_peak_alpha"]*envelope/envelope.max()
    dx, dy = xx[0, 1]-xx[0, 0], yy[1, 0]-yy[0, 0]
    ax.imshow(rgba, origin="lower", interpolation="none", zorder=22,
              extent=(xx[0, 0]-dx/2, xx[0, -1]+dx/2,
                      yy[0, 0]-dy/2, yy[-1, 0]+dy/2))
    angle = np.rad2deg(np.arctan2(y-sy, x-sx))
    return grating(ax, sx, sy, angle, t, scale=a["grating_scale"])


def entangling_lasers(ax, xc, y, a, phase):
    """Two diverging linear beams; color is their normalized circular Stokes S3."""
    sources = gate_sources(xc, y, a)
    support = MplPath.make_compound_path(*[
        beam_clip_path(source, (xc, y), a, expanding=True) for source in sources])
    bounds = support.get_extents()
    raster = a.get("entangling_rendering", "raster") == "raster"
    samples_per_fringe = a["fringe_samples_per_period"]
    nx = a["mesh_nx"]
    if raster:
        inches_per_unit = ax.figure.get_figwidth()*ax.get_position(original=True).width/np.diff(ax.get_xlim())[0]
        pixels_per_unit = a["entangling_raster_dpi"]*inches_per_unit
        nx = max(nx, int(np.ceil((bounds.width+2)*pixels_per_unit))+1)
        samples_per_fringe = int(4*np.ceil(max(samples_per_fringe,
                                               a["fringe_pitch"]*pixels_per_unit)/4))
    dy = a["fringe_pitch"]/samples_per_fringe
    y_origin = y-phase*a["fringe_pitch"]/(2*np.pi)
    k0 = int(np.floor((bounds.ymin-1-y_origin)/dy))
    k1 = int(np.ceil((bounds.ymax+1-y_origin)/dy))
    xx, yy = np.meshgrid(np.linspace(bounds.xmin-1, bounds.xmax+1, nx),
                         y_origin+np.arange(k0, k1+1)*dy)
    i1, i2 = [launched_beam(xx, yy, source, (xc, y), a, expanding=True) for source in sources]
    theta = 2*np.pi*(yy-y)/a["fringe_pitch"]+phase
    directions = [(np.array([xc, y])-source)/np.linalg.norm(np.array([xc, y])-source)
                  for source in sources]
    s0, s3 = circular_stokes(i1, i2, theta, directions)
    low, high = a["cmap_range"]
    rgba = matplotlib.colormaps[a["cmap"]](low+(high-low)*(s3+1)/2)
    rgba[..., 3] = a["entangling_peak_alpha"]*(s0/s0.max())**a["entangling_opacity_power"]
    assert np.max(rgba[..., 3]) < 1
    if raster:
        dx = xx[0, 1]-xx[0, 0]
        layer = ax.imshow(rgba, origin="lower", interpolation="none", zorder=22,
                          extent=(xx[0, 0]-dx/2, xx[0, -1]+dx/2,
                                  yy[0, 0]-dy/2, yy[-1, 0]+dy/2))
    else:
        layer = ax.pcolormesh(xx, yy, rgba, shading="gouraud", rasterized=False, zorder=22)
        layer.set_clip_path(support, ax.transData)
    zero_crossings = (abs(np.sin(theta)) < 1e-12) & (s0 > .02*s0.max())
    midpoint = matplotlib.colormaps[a["cmap"]](low+(high-low)/2)[:3]
    midpoint_error = np.max(abs(rgba[..., :3][zero_crossings]-midpoint))
    assert midpoint_error == 0, "A phase-zero stripe missed the colormap midpoint"
    return dict(peak_alpha=float(rgba[..., 3].max()),
                rendering="raster" if raster else "vector",
                requested_raster_dpi=a.get("entangling_raster_dpi") if raster else None,
                samples_per_fringe=samples_per_fringe,
                grid_shape=list(xx.shape), alpha_at_or_above_one_count=int(np.sum(rgba[..., 3] >= 1)),
                zero_stripe_midpoint_rgb_error=float(midpoint_error))


def circular_stokes(i1, i2, phase, directions):
    """Project actual transverse linear polarizations onto the circular basis."""
    p1, p2 = [np.array([d[1], -d[0]]) for d in directions]
    a1, a2 = np.sqrt(i1), np.sqrt(i2)*np.exp(1j*phase)
    ex, ey = p1[0]*a1+p2[0]*a2, p1[1]*a1+p2[1]*a2
    plus, minus = -(ex-1j*ey)/np.sqrt(2), (ex+1j*ey)/np.sqrt(2)
    ip, im = abs(plus)**2, abs(minus)**2
    s0 = ip+im
    s3 = np.divide(ip-im, s0, out=np.zeros_like(s0), where=s0 > 1e-14)
    return s0, np.clip(s3, -1, 1)


def continuous_grid(ax, columns, rows, width, a, width_inches):
    """A joined lattice with square cells and each shared tile edge drawn once."""
    pitch, side = a["electrode_pitch"], a["electrode_size"]
    low, high = sorted(a["storage_y"])
    assert side == pitch
    positions = set()
    for xc in columns:
        for y in np.arange(low, high+pitch/2, pitch):
            if not any(np.isclose(y, row) for row in rows):
                positions.update([(float(xc-pitch), float(y)),
                                  (float(xc+pitch), float(y))])
    for y in rows:
        for x in np.arange(0, width+pitch/2, pitch):
            if not any(np.isclose(x, xc) for xc in columns):
                positions.update([(float(x), float(y-pitch)),
                                  (float(x), float(y+pitch))])
    edges, boxes = set(), []
    margin = .5*a["electrode_linewidth"]*width/(width_inches*72)
    for x, y in sorted(positions):
        corners = [(x-side/2, y-side/2), (x+side/2, y-side/2),
                   (x+side/2, y+side/2), (x-side/2, y+side/2)]
        edges.update(tuple(sorted((corners[i], corners[(i+1) % 4]))) for i in range(4))
        boxes.append(Bbox.from_extents(x-side/2-margin, y-side/2-margin,
                                      x+side/2+margin, y+side/2+margin))
    for start, end in sorted(edges):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=a["electrode_outline"],
                lw=a["electrode_linewidth"], solid_capstyle="projecting", zorder=2.1)
    return boxes, len(positions)


def rounded_channel_path(ax, points, color, linewidth, radius):
    """Round a Manhattan route without cutting diagonally across electrodes."""
    points = np.asarray(points, dtype=float)
    vertices, codes = [points[0]], [MplPath.MOVETO]
    samples = [points[0]]
    for i in range(1, len(points)-1):
        corner = points[i]
        incoming, outgoing = corner-points[i-1], points[i+1]-corner
        n_in, n_out = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        r = min(radius, n_in/2, n_out/2)
        before = corner-r*incoming/n_in
        after = corner+r*outgoing/n_out
        samples.extend(np.linspace(vertices[-1], before, 32))
        vertices.extend([before, corner, after])
        codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
        u = np.linspace(0, 1, 65)[:, None]
        samples.extend((1-u)**2*before+2*(1-u)*u*corner+u**2*after)
    samples.extend(np.linspace(vertices[-1], points[-1], 32))
    vertices.append(points[-1])
    codes.append(MplPath.LINETO)
    ax.add_patch(PathPatch(MplPath(vertices, codes), fill=False, edgecolor=color,
                           lw=linewidth, linestyle=(0, (.1, 2.8)),
                           capstyle="round", alpha=.62, zorder=25))
    return np.asarray(samples)


def ion(ax, xy, color, t, linewidth, radius):
    """Draw a solid circular ion marker."""
    ax.add_patch(Circle(xy, radius, facecolor=color, edgecolor=t["bg"],
                        linewidth=linewidth, zorder=30))


def draw_single_shell_ion_icon(ax, center, *, sector, state=None, branches=None, scale=1.0):
    """Draw a single-shell Bloch sphere icon for an ion at specified coordinate."""
    radii = tuple(r*scale for r in ICON_RADII)
    r = radii[sector]
    ax.add_patch(Circle(center, r, facecolor="white", edgecolor="none", zorder=28))
    n_lines = len(ax.lines)
    n_patches = len(ax.patches)
    n_images = len(ax.images)
    n_colls = len(ax.collections)
    draw_bloch_icon(ax, center, r, sector=sector, state=state, active=True, branches=branches, show_grid=False)
    for line in ax.lines[n_lines:]:
        line.set_zorder(line.get_zorder() + 28)
    for patch in ax.patches[n_patches:]:
        patch.set_zorder(patch.get_zorder() + 28)
    for img in ax.images[n_images:]:
        img.set_zorder(img.get_zorder() + 28)
    for coll in ax.collections[n_colls:]:
        coll.set_zorder(coll.get_zorder() + 28)


def draw_lightning_bolt(ax, tip_xy, color, *, flip_y=False, scale=1.0):
    """Draw a small sharp lightning bolt icon pointing toward tip_xy."""
    pts = np.array([
        [0.0, 0.0],      # E: sharp tip near ion
        [-0.2, 5.2],     # D: outer-right corner
        [-1.8, 4.6],     # F: inner-right notch
        [-2.5, 8.4],     # A1: top-right of upper shaft
        [-4.0, 7.6],     # A2: top-left of upper shaft
        [-3.2, 3.4],     # B: outer-left corner
        [-1.6, 3.8],     # C: inner-left notch
    ], dtype=float)
    if flip_y:
        pts[:, 1] *= -1.0
    pts = pts*scale + np.asarray(tip_xy, dtype=float)
    ax.add_patch(
        matplotlib.patches.Polygon(
            pts, closed=True, facecolor=color, edgecolor="white",
            linewidth=0.25, joinstyle="miter", zorder=35
        )
    )


def braided_entanglement_architecture(ax, x, upper_y, lower_y, scale=1.0):
    """Draw two tapered gradient strands with alternating depth for architecture panel."""
    t = np.linspace(0, 1, 1601)
    center_x = x + 0.45 * scale * np.sin(np.pi * t)
    y = upper_y + (lower_y - upper_y) * t
    widths = 0.35 + 1.25 * np.sin(np.pi * t)**0.75
    for phase in (1, -1):
        xx = center_x + phase * 2.2 * scale * np.sin(6 * np.pi * t)
        depth = phase * np.cos(6 * np.pi * t)
        points = np.column_stack([xx, y])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        color_pos = 0.6 + 0.4 * (t if phase == 1 else 1 - t)
        colors = cmr.guppy(color_pos)[:, :3]
        opacity = (0.05 + 0.45 * np.sin(np.pi * t)**0.7) * (0.92 + 0.08 * depth)
        front = (depth[:-1] + depth[1:]) > 0
        lw = (widths[:-1] + widths[1:]) / 2
        for mask, zorder in ((~front, 26), (front, 27)):
            for scale, strength in ((1.8, 0.15), (1.3, 0.35), (1.0, 1.0)):
                rgba = np.column_stack([
                    (colors[:-1] + colors[1:]) / 2,
                    strength * (opacity[:-1] + opacity[1:]) / 2,
                ])
                ax.add_collection(LineCollection(
                    segments[mask], colors=rgba[mask],
                    linewidths=scale * lw[mask], capstyle="butt", zorder=zorder,
                ))


# Column centres (data units): Encode, 1Q gates, Entangle, Error correction, Corrected.
STAGE_X = (45., 90., 153., 216., 278.)
XLIM, YLIM = (0, 300), (21, 166)
# Points per data unit at which glyph sizes were designed (300 x 169 pt panel).
REFERENCE_PT_PER_UNIT = 169/175


def draw_architecture_panel(ax: Axes) -> None:
    """Draw one two-data-ion operating cycle in a 300 by 175 point envelope.

    The 5 zones from left to right:
      1: Encode
      2: 1Q gates
      3: Entangle
      4: Error correction
      5: Corrected
    Data ions are depicted using single-shell Bloch sphere icons corresponding to
    the active m=5/2, 3/2, 1/2 subspace, tracking quantum state evolution and error recovery.
    Smaller axes shrink the electrode grid; ions, error markers and text keep their point size.
    """
    ax.set(xlim=XLIM, ylim=YLIM, aspect="equal")
    ax.set_axis_off()
    box = ax.get_position()
    pt_per_unit = min(ax.figure.get_figwidth()*box.width*72/np.diff(XLIM)[0],
                      ax.figure.get_figheight()*box.height*72/np.diff(YLIM)[0])
    glyph = REFERENCE_PT_PER_UNIT/pt_per_unit
    a = dict(
        electrode_pitch=9., electrode_size=9., electrode_linewidth=.65,
        electrode_outline="#c5ccd4", storage_y=[138., 30.],
        zone_y=[111., 57.], left_zone_x=-20.,
        rf_wire_x=-27., rf_wire_linewidth=.65, rf_arc_linewidth=.55,
        rf_arc_radii=[1.33, 4., 6.67, 9.33, 12.],
        rf_fade_distance_fraction=1.5, rf_arc_span_degrees=100.,
        grating_scale=1.3*2/3, launch_waist=2.8,
        fan_expansion=.2, beam_edge_taper=4/3,
        beam_edge_taper_fraction=.5, beam_support_expansion=3.,
        non_entangling_peak_alpha=.7, entangling_peak_alpha=.96,
        entangling_opacity_power=.65, entangling_fade_fraction=1.2,
        fade_before_ion=0., fade_after_ion=52/3,
        zone_laser_dx=8., zone_laser_offset=24.,
        gate_coupler_dx=74/3, gate_coupler_dy=19.5,
        cmap="cmr.guppy", cmap_range=[0., 1.], fringe_pitch=20/3,
        mesh_nx=181, entangling_rendering="raster",
        entangling_raster_dpi=900, fringe_samples_per_period=64,
    )
    theme = dict(bg="white", guide="#d0e4f2")
    data_color, check_color = "#c47a21", "#167d91"
    rows = np.asarray(a["zone_y"])

    # 5 zones: Encode, 1Q gates, Entangle, Error correction, Corrected
    stage_x = list(STAGE_X)
    entangle_xc = stage_x[2]

    # Grid columns at x=18 and entangling junction (x=153)
    boxes, _ = continuous_grid(
        ax, [18., entangle_xc], rows, 300., a,
        ax.figure.get_figwidth()*ax.get_position().width,
    )

    couplers = []
    # Zones 1, 2, and 4 have addressed lasers on both rows; Zones 1 and 4 also have global RF wires
    for x in [stage_x[0], stage_x[3]]:
        global_rf(ax, x-a["left_zone_x"], a, True, boxes)
        for y in rows:
            couplers.append(zone_laser(ax, x, y, theme, a, side=-1))

    # Zone 2: Addressed single-qubit laser operations on both rows
    for y in rows:
        couplers.append(zone_laser(ax, stage_x[1], y, theme, a, side=-1))

    # Zone 3: Bichromatic entangling lasers and grating couplers
    gate_y = 84.
    entangling_lasers(ax, entangle_xc, gate_y, a, -np.pi/2)
    # Closer rows put the gate's gratings inside the electrode lattice, in cut-out windows.
    for source in gate_sources(entangle_xc, gate_y, a):
        angle = np.rad2deg(np.arctan2(gate_y-source[1], entangle_xc-source[0]))
        grating_cutout(ax, *source, angle, a, scale=a["grating_scale"],
                       margin=.5*a["electrode_linewidth"]/pt_per_unit)
        grating(ax, *source, angle, theme, scale=a["grating_scale"], zorder=2.3)

    # Outer fade trims terminal tiles without breaking the grid, extended 3 units past bounds
    low, high = grid_extent(a)
    xx, yy = np.meshgrid(np.linspace(-3., 303., 919),
                         np.linspace(low-3., high+3., int(3*(high-low+6))+1))
    edge_distance = np.minimum.reduce([xx, 300.-xx, yy-low, high-yy])
    ramp = np.clip(edge_distance/a["electrode_pitch"], 0., 1.)
    rgba = np.ones((*xx.shape, 4))
    rgba[..., 3] = np.where(ramp >= 1., 0., np.cos(np.pi/2*ramp)**2)
    ax.imshow(rgba, origin="lower", interpolation="none", zorder=20,
              extent=(-3., 303., low-3., high+3.))

    # Open transport channels joining rows through entangling junction
    merged_y = [gate_y + 5.0*ICON_SCALE*glyph, gate_y - 5.0*ICON_SCALE*glyph]
    for row, my in zip(rows, merged_y):
        for route in [
            [(stage_x[0], row), (entangle_xc - 1.5, row), (entangle_xc - 1.5, my)],
            [(entangle_xc + 1.5, my), (entangle_xc + 1.5, row), (stage_x[4], row)],
        ]:
            rounded_channel_path(ax, route, data_color, .85, 2.7)

    # Quantum states matching Fig 1 triple-rail circuit
    initial, prepared, reduced = illustrative_states()
    dir1 = reduced[0] / np.linalg.norm(reduced[0])
    branches1 = (dir1, -dir1)
    dir2 = reduced[1] / np.linalg.norm(reduced[1])
    branches2 = (dir2, -dir2)

    # Stage 0: Encode (x = 45.)
    draw_single_shell_ion_icon(ax, (stage_x[0], rows[0]), sector=0, state=initial[0], scale=glyph)
    draw_single_shell_ion_icon(ax, (stage_x[0], rows[1]), sector=0, state=initial[1], scale=glyph)

    # Error on top ion before 1Q gate
    draw_lightning_bolt(ax, (67.5, rows[0] + .8*glyph), ERROR_COLORS[0], scale=glyph)
    ax.text(67.5, rows[0] + 7.5*glyph, r"$\hat{\mathcal{E}}$", fontsize=7.0, ha="center", va="bottom",
            zorder=35, **error_label_style(ERROR_COLORS[0]))

    # Stage 1: 1Q gates (x = 90.)
    draw_single_shell_ion_icon(ax, (stage_x[1], rows[0]), sector=1, state=prepared[0], scale=glyph)
    draw_single_shell_ion_icon(ax, (stage_x[1], rows[1]), sector=0, state=prepared[1], scale=glyph)

    # Stage 2: Entangle (x = 153.) with errors during the entangling gate
    draw_single_shell_ion_icon(ax, (entangle_xc, merged_y[0]), sector=2, branches=branches1, scale=glyph)
    draw_single_shell_ion_icon(ax, (entangle_xc, merged_y[1]), sector=1, branches=branches2, scale=glyph)
    s = ICON_SCALE*glyph
    for my, color, flip, sign in ((merged_y[0], ERROR_COLORS[1], False, 1),
                                  (merged_y[1], ERROR_COLORS[0], True, -1)):
        draw_lightning_bolt(ax, (entangle_xc - 3.8*s, my + sign*2.8*s), color,
                            flip_y=flip, scale=glyph)
        ax.text(entangle_xc - 3.8*s - 7.5*glyph, my + sign*(2.8*s + 5.5*glyph), r"$\hat{\mathcal{E}}$",
                fontsize=7.0, ha="center", va="center", zorder=35, **error_label_style(color))

    # Stage 3: Error correction (x = 216.)
    draw_single_shell_ion_icon(ax, (stage_x[3], rows[0]), sector=2, branches=branches1, scale=glyph)
    draw_single_shell_ion_icon(ax, (stage_x[3], rows[1]), sector=1, branches=branches2, scale=glyph)

    # Waiting coolant ions beside the data ions
    for row in rows:
        ion(ax, (stage_x[3] + 8.5*s, row), check_color, theme, .6, 2.25*glyph)

    # Stage 4: Corrected (x = 278.)
    draw_single_shell_ion_icon(ax, (stage_x[4], rows[0]), sector=0, branches=branches1, scale=glyph)
    draw_single_shell_ion_icon(ax, (stage_x[4], rows[1]), sector=0, branches=branches2, scale=glyph)

    # Braided entanglement helix connecting ions at Stage 3 (Error correction) and Stage 4 (Corrected)
    for x in stage_x[3:]:
        braided_entanglement_architecture(ax, x, rows[0] - ICON_RADII[0]*glyph, rows[1] + ICON_RADII[0]*glyph,
                                          scale=glyph)

    # Verify couplers do not overlap electrodes
    for coupler in couplers:
        bounds = coupler.get_path().transformed(coupler.get_patch_transform()).get_extents()
        assert not any(bounds.overlaps(box) for box in boxes), "Coupler overlaps electrode"

    # Zone labels along top, a fixed point distance above the grid
    labels = ["Encode", "1Q gates", "Entangle", "Error\ncorrection", "Corrected"]
    for x, label in zip(stage_x, labels):
        ax.text(x, grid_extent(a)[1] + 8.5*glyph, label, ha="center", va="center", fontsize=7.0,
                color="#192a3a", linespacing=1.15, zorder=35)
