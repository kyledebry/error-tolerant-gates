"""Shared shaded Bloch-sphere artwork and circular transition arrows."""

import cmasher as cmr
import colorspacious
from matplotlib.patches import Circle, Polygon
import numpy as np


ABS_M = np.array([2.5, 1.5, .5])
RADII = ABS_M / ABS_M[0]
SPHERE_GAP = .24
CENTERS = np.column_stack([np.r_[0., np.cumsum(RADII[:-1]+RADII[1:]+SPHERE_GAP)],
                           np.zeros(3)])
GUPPY_POSITIONS = .5 + ABS_M / 5
COLORS = cmr.guppy(GUPPY_POSITIONS)
# View from above the equatorial plane. Azimuth -75 degrees places the
# removed octant (+x, -y, +z) on the upper-right facing the camera.
AZIMUTH, ELEVATION = np.deg2rad([-75, 25])
VIEW = np.array([np.cos(ELEVATION)*np.cos(AZIMUTH),
                 np.cos(ELEVATION)*np.sin(AZIMUTH), np.sin(ELEVATION)])
RIGHT = np.array([-np.sin(AZIMUTH), np.cos(AZIMUTH), 0])
UP = np.cross(VIEW, RIGHT)
CAMERA = np.stack([RIGHT, UP, VIEW])


def get_state(theta_deg, phi_deg=-15):
    """Compute state vector on unit sphere and its tangent cutout basis."""
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    state = np.array([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
    u_vec = np.array([-np.sin(ph), np.cos(ph), 0.0])
    u_vec /= np.linalg.norm(u_vec)
    v_vec = np.cross(state, u_vec)
    tau_0 = np.arctan2(np.dot(v_vec, VIEW), np.dot(u_vec, VIEW))
    return state, u_vec, v_vec, tau_0


# State vector oriented at 45 degrees from vertical (+z), azimuth -15 degrees.
# This keeps the vector in the exact same camera perspective as before (az=45 at AZ=-30),
# placing it directly inside the removed octant where it is completely unoccluded.
STATE_INFO = get_state(45, -15)
STATES = [STATE_INFO] * len(RADII)


def darken_color(color, delta_j=14):
    """Decrease CAM02-UCS lightness by delta_j while keeping color in sRGB gamut."""
    jab = colorspacious.cspace_convert(color[:3], "sRGB1", "CAM02-UCS")
    jab[0] = max(10, jab[0] - delta_j)
    rgb = colorspacious.cspace_convert(jab, "CAM02-UCS", "sRGB1")
    return np.clip(rgb, 0, 1)


# Darken Bloch vectors for clear contrast against the lightened shells;
# teal (5/2) has a high initial lightness (J=75) so it gets extra darkening (delta_j=36).
ARROW_DELTAS = [36, 22, 16]
ARROW_COLORS = [darken_color(c, delta_j=dj) for c, dj in zip(COLORS, ARROW_DELTAS)]


def project(points, center, radius):
    camera = np.asarray(points) @ CAMERA.T
    return center + radius*camera[..., :2], camera[..., 2]


def in_cutout_octant(points):
    """Return boolean mask for points strictly inside the cut-out octant (+x, -y, +z)."""
    p = np.asarray(points)
    return (p[..., 0] > 1e-4) & (p[..., 1] < -1e-4) & (p[..., 2] > 1e-4)


def in_shell_cutout(X, Y, r_shell):
    """Check if screen point (X, Y) is inside shell cutout (+x, -y, +z)."""
    r2 = X**2 + Y**2
    zc = np.sqrt(np.maximum(0, r_shell**2 - r2))
    px = (X / r_shell) * RIGHT[0] + (Y / r_shell) * UP[0] + (zc / r_shell) * VIEW[0]
    py = (X / r_shell) * RIGHT[1] + (Y / r_shell) * UP[1] + (zc / r_shell) * VIEW[1]
    pz = (X / r_shell) * RIGHT[2] + (Y / r_shell) * UP[2] + (zc / r_shell) * VIEW[2]
    return (px > 1e-4) & (py < -1e-4) & (pz > 1e-4)


def is_visible_through_enclosing(X, Y, enclosing_radii):
    """Return mask of points visible through cutouts of all enclosing outer shells."""
    if not enclosing_radii:
        return np.ones_like(X, dtype=bool)
    vis = np.ones_like(X, dtype=bool)
    for r_shell in enclosing_radii:
        vis = vis & in_shell_cutout(X, Y, r_shell)
    return vis


def shade_sphere_inner_wall(ax, center, radius, color, *, enclosing_radii=None, zorder=-1):
    """Concave inside wall shading: opaque pastel tint, darker than the outside."""
    u = np.linspace(-1, 1, 600)
    xc, yc = np.meshgrid(u, u)
    r2 = xc*xc + yc*yc
    zc_front = np.sqrt(np.maximum(0, 1 - r2))

    px_f = xc * RIGHT[0] + yc * UP[0] + zc_front * VIEW[0]
    py_f = xc * RIGHT[1] + yc * UP[1] + zc_front * VIEW[1]
    pz_f = xc * RIGHT[2] + yc * UP[2] + zc_front * VIEW[2]
    cut_f = (px_f > 0) & (py_f < 0) & (pz_f > 0)

    light = np.array([-.40, .58, .71])
    light /= np.linalg.norm(light)
    lambert_b = np.clip(light[0]*(-xc) + light[1]*(-yc) + light[2]*zc_front, 0, 1)

    rgba = np.zeros(xc.shape + (4,))
    dark_rgb = darken_color(color, delta_j=22)
    # 50% lighter: halve the color tint towards white (from 0.55/0.45 to 0.275/0.725)
    base_tint = 0.275 * np.array(dark_rgb[:3]) + 0.725 * np.array([1.0, 1.0, 1.0])
    shaded_rgb = base_tint * (0.75 + 0.25 * lambert_b[..., None])
    rgba[..., :3] = np.clip(shaded_rgb, 0, 1)

    # 100% opaque where interior wall is exposed through front cutout
    alpha = np.where((r2 <= 1) & cut_f, 1.0, 0.0)

    if enclosing_radii:
        X = xc * radius
        Y = yc * radius
        vis = is_visible_through_enclosing(X, Y, enclosing_radii)
        alpha[~vis] = 0.0

    rgba[..., 3] = alpha
    artist = ax.imshow(rgba, origin="lower", interpolation="bicubic",
                       extent=(center[0]-radius, center[0]+radius,
                               center[1]-radius, center[1]+radius), zorder=zorder)
    artist.set_clip_path(Circle(center, radius, transform=ax.transData))


def shade_sphere_outer(ax, center, radius, color, *, enclosing_radii=None, zorder=0):
    """Convex outside surface shading: opaque pastel tint with cutout window removed."""
    u = np.linspace(-1, 1, 600)
    xc, yc = np.meshgrid(u, u)
    r2 = xc*xc + yc*yc
    zc = np.sqrt(np.maximum(0, 1 - r2))

    px = xc * RIGHT[0] + yc * UP[0] + zc * VIEW[0]
    py = xc * RIGHT[1] + yc * UP[1] + zc * VIEW[1]
    pz = xc * RIGHT[2] + yc * UP[2] + zc * VIEW[2]
    is_cutout = (px > 0) & (py < 0) & (pz > 0)

    light = np.array([-.40, .58, .71])
    light /= np.linalg.norm(light)
    lambert = np.clip(light[0]*xc + light[1]*yc + light[2]*zc, 0, 1)
    rgba = np.zeros(xc.shape + (4,))
    # 50% lighter: halve the color tint towards white (from 0.35/0.65 to 0.175/0.825)
    base_tint = 0.175 * np.array(color[:3]) + 0.825 * np.array([1.0, 1.0, 1.0])
    shaded_rgb = base_tint * (0.80 + 0.20 * lambert[..., None])
    rgba[..., :3] = np.clip(shaded_rgb, 0, 1)

    # 100% opaque where surface is present; transparent in cutout window
    alpha = np.where(r2 <= 1, 1.0, 0.0)
    alpha[is_cutout] = 0.0

    if enclosing_radii:
        X = xc * radius
        Y = yc * radius
        vis = is_visible_through_enclosing(X, Y, enclosing_radii)
        alpha[~vis] = 0.0

    rgba[..., 3] = alpha
    artist = ax.imshow(rgba, origin="lower", interpolation="bicubic",
                       extent=(center[0]-radius, center[0]+radius,
                               center[1]-radius, center[1]+radius), zorder=zorder)
    artist.set_clip_path(Circle(center, radius, transform=ax.transData))


def draw_grid_back(ax, center, radius, color, *, opacity=1, enclosing_radii=None, zorder=2):
    """Draw solid lines for visible back-wall contours on the concave interior."""
    t = np.linspace(0, 2*np.pi, 721)
    curves = []
    for latitude in (-np.pi/4, 0, np.pi/4):
        curves.append((latitude == 0, np.column_stack([np.cos(latitude)*np.cos(t),
                                                      np.cos(latitude)*np.sin(t),
                                                      np.full_like(t, np.sin(latitude))])))
    for longitude in (0, np.pi/2):
        curves.append((False, np.column_stack([np.cos(longitude)*np.sin(t),
                                              np.sin(longitude)*np.sin(t), np.cos(t)])))
    for equator, points in curves:
        xy, depth = project(points, center, radius)
        dx = xy[:, 0] - center[0]
        dy = xy[:, 1] - center[1]
        if enclosing_radii:
            vis_outer = is_visible_through_enclosing(dx, dy, enclosing_radii)
        else:
            vis_outer = np.ones(len(points), dtype=bool)

        r_norm2 = (dx**2 + dy**2) / (radius**2)
        zc_front = np.sqrt(np.maximum(0, 1 - r_norm2))
        px_f = (dx/radius) * RIGHT[0] + (dy/radius) * UP[0] + zc_front * VIEW[0]
        py_f = (dx/radius) * RIGHT[1] + (dy/radius) * UP[1] + zc_front * VIEW[1]
        pz_f = (dx/radius) * RIGHT[2] + (dy/radius) * UP[2] + zc_front * VIEW[2]
        front_was_cut = (px_f > 1e-4) & (py_f < -1e-4) & (pz_f > 1e-4)

        back_mask = (depth < 0) & front_was_cut & vis_outer
        back_pts = xy.copy()
        back_pts[~back_mask] = np.nan
        ax.plot(back_pts[:, 0], back_pts[:, 1], color=color,
                lw=.45 if equator else .30,
                alpha=opacity*(.65 if equator else .45),
                linestyle="-", zorder=zorder)


def draw_grid_front(ax, center, radius, color, *, opacity=1, enclosing_radii=None, zorder=10):
    """Draw solid lines for outer boundary silhouette, front contours, and cutout rims."""
    if not enclosing_radii:
        ax.add_patch(Circle(center, radius, facecolor="none",
                            edgecolor=(*color[:3], .75*opacity), lw=.60, zorder=zorder))
    else:
        t = np.linspace(0, 2*np.pi, 360)
        xc = radius * np.cos(t)
        yc = radius * np.sin(t)
        vis_outer = is_visible_through_enclosing(xc, yc, enclosing_radii)
        x_vis = center[0] + xc.copy()
        y_vis = center[1] + yc.copy()
        x_vis[~vis_outer] = np.nan
        ax.plot(x_vis, y_vis, color=color, lw=0.60, alpha=0.75*opacity, zorder=zorder)

    t = np.linspace(0, 2*np.pi, 721)
    curves = []
    for latitude in (-np.pi/4, 0, np.pi/4):
        curves.append((latitude == 0, np.column_stack([np.cos(latitude)*np.cos(t),
                                                      np.cos(latitude)*np.sin(t),
                                                      np.full_like(t, np.sin(latitude))])))
    for longitude in (0, np.pi/2):
        curves.append((False, np.column_stack([np.cos(longitude)*np.sin(t),
                                              np.sin(longitude)*np.sin(t), np.cos(t)])))
    for equator, points in curves:
        xy, depth = project(points, center, radius)
        in_cut = in_cutout_octant(points)
        dx = xy[:, 0] - center[0]
        dy = xy[:, 1] - center[1]
        if enclosing_radii:
            vis_outer = is_visible_through_enclosing(dx, dy, enclosing_radii)
        else:
            vis_outer = np.ones(len(points), dtype=bool)

        front_mask = (depth >= 0) & (~in_cut) & vis_outer
        front_pts = xy.copy()
        front_pts[~front_mask] = np.nan
        ax.plot(front_pts[:, 0], front_pts[:, 1], color=color,
                lw=.55 if equator else .35,
                alpha=opacity*(.75 if equator else .55),
                linestyle="-", zorder=zorder)

    # Cutout rims (3 boundary arcs: +x to -y, -y to +z, +z to +x)
    t_rim = np.linspace(0, np.pi/2, 181)
    arc_xy = np.column_stack([np.cos(t_rim), -np.sin(t_rim), np.zeros_like(t_rim)])
    arc_yz = np.column_stack([np.zeros_like(t_rim), -np.cos(t_rim), np.sin(t_rim)])
    arc_zx = np.column_stack([np.sin(t_rim), np.zeros_like(t_rim), np.cos(t_rim)])
    for arc in (arc_xy, arc_yz, arc_zx):
        xy, _ = project(arc, center, radius)
        if enclosing_radii:
            vis_outer = is_visible_through_enclosing(xy[:, 0] - center[0], xy[:, 1] - center[1], enclosing_radii)
            xy[~vis_outer] = np.nan
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=0.60, alpha=0.90*opacity, zorder=zorder)


def draw_axes(ax, center, radius, color, *, L_z=1.24, L_x=1.16, L_y=1.16):
    """Draw Cartesian axes observing occlusion from the shells, sticking out past the shell.

    Due to camera perspective (elevation 25 deg, azimuth -75 deg), the -Z and -X axes lie
    on the back hemisphere (depth < 0) and are occluded by the opaque sphere body.
    They exit the 2D projected sphere silhouette at:
      -Z: s_exit_z = 1 / cos(elevation) ~= 1.1034
      -X: s_exit_x = 1 / sqrt(1 - view_x^2) ~= 1.0287
    Their protruding tips start at s_exit (strictly on/outside the silhouette disk) and are
    drawn at zorder=0 (behind the outer shell and silhouette rim).
    The +Z, +X, and -Y axes lie along the cutout faces and are drawn at zorder=17.
    """
    s_exit_z = 1.0 / np.cos(ELEVATION)
    s_exit_x = 1.0 / np.sqrt(RIGHT[0]**2 + UP[0]**2)

    # Negative axes protruding tips (strictly outside the sphere silhouette, behind the shell)
    neg_segments = [
        np.array([[0.0, 0.0, -s_exit_z], [0.0, 0.0, -L_z]]),
        np.array([[-s_exit_x, 0.0, 0.0], [-L_x, 0.0, 0.0]]),
    ]
    for seg in neg_segments:
        xy, _ = project(seg, center, radius)
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=0.55, alpha=0.45, zorder=0)

    # Positive and -Y axes (visible on cutout faces and extending past shell)
    pos_segments = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, L_z]]),
        np.array([[0.0, 0.0, 0.0], [L_x, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.0, -L_y, 0.0]]),
    ]
    for seg in pos_segments:
        xy, _ = project(seg, center, radius)
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=0.55, alpha=0.45, zorder=17)


def draw_bloch(ax, center, radius, color, *, sector):
    state_info = STATES[sector]
    state, _, _, _ = state_info
    shell_indices = list(range(sector, len(RADII)))

    # Step 1: Draw interior back walls and back contours (outermost to innermost)
    for idx_num, idx in enumerate(shell_indices):
        r_sh = RADII[idx]
        c_sh = COLORS[idx]
        enc_sh = [RADII[k] for k in range(sector, idx)]
        z_wall = 1 + 2 * idx_num
        z_grid_b = 2 + 2 * idx_num
        shade_sphere_inner_wall(ax, center, r_sh, c_sh, enclosing_radii=enc_sh, zorder=z_wall)
        draw_grid_back(ax, center, r_sh, c_sh, opacity=.65 if idx > sector else 1.0,
                       enclosing_radii=enc_sh, zorder=z_grid_b)

    # Step 2: Draw front outer surfaces and front contours (innermost to outermost)
    for idx_num, idx in enumerate(reversed(shell_indices)):
        r_sh = RADII[idx]
        c_sh = COLORS[idx]
        enc_sh = [RADII[k] for k in range(sector, idx)]
        z_outer = 9 + 2 * idx_num
        z_grid_f = 10 + 2 * idx_num
        shade_sphere_outer(ax, center, r_sh, c_sh, enclosing_radii=enc_sh, zorder=z_outer)
        draw_grid_front(ax, center, r_sh, c_sh, opacity=.65 if idx > sector else 1.0,
                        enclosing_radii=enc_sh, zorder=z_grid_f)

    # Step 3: Cartesian axes observing occlusion and sticking out past the shell
    draw_axes(ax, center, radius, color)

    # Step 4: Drop-down dashed right triangle to equatorial plane
    equatorial = state.copy()
    equatorial[2] = 0
    foot, _ = project(equatorial, center, radius)
    endpoint, _ = project(state, center, radius)
    ax.plot([center[0], foot[0]], [center[1], foot[1]], color=color,
            lw=.55, alpha=.48, linestyle=(0, (3, 2)), zorder=16)
    ax.plot([foot[0], endpoint[0]], [foot[1], endpoint[1]], color=color,
            lw=.70, alpha=.65, linestyle=(0, (3, 2)), zorder=16)
    ax.plot(*foot, "o", mfc="white", mec=color, mew=.5, ms=1.8, alpha=.8, zorder=16)

    # Step 5: Bloch arrow (from origin to tip inside removed octant, unoccluded)
    arrow_color = ARROW_COLORS[sector]
    delta = endpoint - center
    length = np.linalg.norm(delta)
    tangent = delta / length
    normal = np.array([-tangent[1], tangent[0]])
    head_length = .110
    head_width = .056

    tip = endpoint
    base = tip - head_length * tangent
    shaft_end = tip - .7 * head_length * tangent

    ax.plot([center[0], shaft_end[0]], [center[1], shaft_end[1]],
            color=arrow_color, lw=1.6, solid_capstyle="round", zorder=18)
    ax.plot(*center, "o", color=arrow_color, ms=2.0, zorder=18)
    ax.plot(*endpoint, "o", mfc="white", mec=color, mew=.5, ms=1.8, alpha=.8, zorder=19)
    ax.add_patch(Polygon([tip, base + head_width * normal, base - head_width * normal],
                         closed=True, facecolor=arrow_color, edgecolor="none", zorder=20))


# The signed coordinate axis closest to the camera selects a grid-aligned
# hemisphere. In the current view this removes y < 0, with its rim in x-z.
ICON_CUT_AXIS = int(np.argmax(np.abs(VIEW)))
ICON_CUT_NORMAL = np.eye(3)[ICON_CUT_AXIS] * np.sign(VIEW[ICON_CUT_AXIS])


def draw_bloch_icon(ax, center, radius, *, sector, state=None, active=True,
                    branches=None, show_grid=True):
    """Draw a cutaway or pale outline, optionally with Schmidt-direction guides.

    The cut removes the coordinate hemisphere nearest the camera rather than
    the camera-facing half. Inactive glyphs contain no shell, grid, or axes;
    their colors are mixed with white instead of using alpha transparency.
    State-vector lengths may be less than one for reduced mixed states.
    If branches are supplied, draw those arrows alone in either icon style.
    """
    center = np.asarray(center)
    color = COLORS[sector]
    if state is None:
        state = STATES[sector][0]

    if active:
        u = np.linspace(-1, 1, 640)
        xc, yc = np.meshgrid(u, u)
        r2 = xc**2 + yc**2
        zc = np.sqrt(np.maximum(0, 1 - r2))
        nr, nu, nv = CAMERA @ ICON_CUT_NORMAL
        front_side = xc*nr + yc*nu + zc*nv
        back_side = xc*nr + yc*nu - zc*nv
        outside = (front_side <= 0) & (r2 <= 1)
        inside = (front_side > 0) & (back_side <= 0) & (r2 <= 1)

        # Retain both the exposed concave wall and a crescent of the convex
        # outside surface. Their different shading preserves 3D perspective.
        light = np.array([-.40, .58, .71])
        light /= np.linalg.norm(light)
        inner_light = np.clip(-light[0]*xc - light[1]*yc + light[2]*zc, 0, 1)
        outer_light = np.clip(light[0]*xc + light[1]*yc + light[2]*zc, 0, 1)
        inner_tint = .275 * darken_color(color, delta_j=22) + .725
        outer_tint = .175 * np.asarray(color[:3]) + .825
        rgba = np.zeros(xc.shape + (4,), dtype=np.float32)
        rgba[inside, :3] = (inner_tint * (.75 + .25*inner_light[..., None]))[inside]
        rgba[outside, :3] = (outer_tint * (.80 + .20*outer_light[..., None]))[outside]
        rgba[..., 3] = inside | outside
        shell = ax.imshow(rgba, origin="lower", interpolation="bicubic",
                          extent=(center[0]-radius, center[0]+radius,
                                  center[1]-radius, center[1]+radius), zorder=3)
        shell.set_clip_path(Circle(center, radius, transform=ax.transData))

        t = np.linspace(0, 2*np.pi, 1441)
        if show_grid:
            curves = []
            for latitude in (-np.pi/4, 0, np.pi/4):
                curves.append((latitude == 0, np.column_stack([
                    np.cos(latitude)*np.cos(t), np.cos(latitude)*np.sin(t),
                    np.full_like(t, np.sin(latitude))])))
            for longitude in (0, np.pi/2):
                curves.append((False, np.column_stack([
                    np.cos(longitude)*np.sin(t), np.sin(longitude)*np.sin(t),
                    np.cos(t)])))
            for index, (equator, points) in enumerate(curves):
                xy, depth = project(points, center, radius)
                side = points @ ICON_CUT_NORMAL
                # Back-wall contours are visible only through the removed front
                # surface; the remaining outer crescent occludes them.
                front_side = side + 2*np.maximum(-depth, 0)*nv
                visible = (side <= 1e-8) & ((depth >= 0) | (front_side > 0))
                xy[~visible] = np.nan
                ax.plot(xy[:, 0], xy[:, 1], color=color,
                        lw=.45 if equator else .30,
                        alpha=.75 if equator else .5, zorder=5)
                # Complete the equator and principal meridians across the open
                # half, retaining a light geometric frame around the state.
                if equator or index >= 3:
                    guide, _ = project(points, center, radius)
                    guide[side <= 1e-8] = np.nan
                    ax.plot(guide[:, 0], guide[:, 1], color=color,
                            lw=.35, alpha=.38, zorder=5)

        # The silhouette is only the retained half of the apparent circle.
        silhouette = np.cos(t)[:, None]*RIGHT + np.sin(t)[:, None]*UP
        xy, _ = project(silhouette, center, radius)
        xy[silhouette @ ICON_CUT_NORMAL > 0] = np.nan
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=.65, zorder=6)
        # Full great-circle rim lies on the selected coordinate grid plane.
        rim_axes = np.delete(np.eye(3), ICON_CUT_AXIS, axis=0)
        rim = np.cos(t)[:, None]*rim_axes[0] + np.sin(t)[:, None]*rim_axes[1]
        xy, _ = project(rim, center, radius)
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=.65, zorder=6)

        if show_grid:
            z_axis, _ = project(np.array([[0, 0, -1.10], [0, 0, 1.10]]), center, radius)
            ax.plot(z_axis[:, 0], z_axis[:, 1], color=color, lw=.4, alpha=.45, zorder=6)
        arrow_color = ARROW_COLORS[sector]
    else:
        pale_color = .38*np.asarray(color[:3]) + .62
        arrow_color = .38*np.asarray(ARROW_COLORS[sector]) + .62
        ax.add_patch(Circle(center, radius, facecolor="none",
                            edgecolor=pale_color, lw=.65, zorder=4))

    if branches is not None:
        tint = .82 if active else .26
        branch_color = tint*np.asarray(ARROW_COLORS[sector]) + 1 - tint
        for branch in branches:
            tip, _ = project(branch, center, radius)
            direction = tip - center
            direction /= np.linalg.norm(direction)
            normal = np.array([-direction[1], direction[0]])
            base = tip - .24*radius*direction
            ax.plot([center[0], base[0]], [center[1], base[1]],
                    color=branch_color, lw=1.0 if active else .65, zorder=7)
            ax.add_patch(Polygon([tip, base + .11*radius*normal,
                                 base - .11*radius*normal],
                                closed=True, facecolor=branch_color,
                                edgecolor="none", zorder=8))
        return

    endpoint, _ = project(state, center, radius)
    direction = endpoint - center
    length = np.linalg.norm(direction)
    if length < 1e-10:
        ax.plot(*center, "o", color=arrow_color, ms=1.5, zorder=7)
        return
    direction /= length
    normal = np.array([-direction[1], direction[0]])
    head_length, head_width = min(.30 * radius, .45*length), .15 * radius
    base = endpoint - head_length * direction
    ax.plot([center[0], base[0]], [center[1], base[1]],
            color=arrow_color, lw=1.05 if active else .85,
            solid_capstyle="round", zorder=7)
    if active:
        ax.plot(*center, "o", color=arrow_color, ms=1.3, zorder=7)
    ax.add_patch(Polygon([endpoint, base + head_width * normal,
                         base - head_width * normal],
                        closed=True, facecolor=arrow_color,
                        edgecolor="none", zorder=8))


def circular_arc(start, end, sagitta, *, samples=241):
    """Sample an exact minor circular arc on the left side of its chord."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    chord = end-start
    length = np.linalg.norm(chord)
    if not 0 < sagitta < length/2:
        raise ValueError("Minor-arc sagitta must lie between zero and half the chord")
    tangent = chord/length
    normal = np.array([-tangent[1], tangent[0]])
    radius = length*length/(8*sagitta)+sagitta/2
    offset = sagitta-radius
    center = (start+end)/2+offset*normal
    angle_start = np.arctan2(-offset, -length/2)
    angle_end = np.arctan2(-offset, length/2)
    angles = np.linspace(angle_start, angle_end, samples)
    return center+radius*(np.cos(angles)[:, None]*tangent
                          +np.sin(angles)[:, None]*normal)


def curved_arrow(ax, start, end, sagitta, color, *, width=1.1,
                 linestyle="-", head_length=0.100, head_width=0.056):
    """Draw a circular arc arrow with specified solid color and linestyle."""
    points = circular_arc(start, end, sagitta)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    tangent = points[-1] - points[-2]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    # The shaft stops inside the head to avoid a rounded cap extending past the tip.
    keep = distance <= distance[-1] - .7*head_length
    shaft = points[keep]
    ax.plot(shaft[:, 0], shaft[:, 1], color=color, linewidth=width,
            linestyle=linestyle, solid_capstyle="round", zorder=9)
    tip = points[-1]
    base = tip - head_length*tangent
    ax.add_patch(Polygon([tip, base+head_width*normal, base-head_width*normal],
                         closed=True, facecolor=color,
                         edgecolor="none", zorder=10))
    return points
